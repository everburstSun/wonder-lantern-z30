/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 everburstSun
 * https://github.com/WonderLantern/wonder-lantern-z30
 *
 * Runs the programs made by convert.py on a Cortex-A53 (AArch64, NEON without SDOT, L2 cache). engine.c in
 * ../segtrack_expeed6 runs the same programs and gives the same bytes. Tensors are kept as signed bytes (value - 128) while a net runs. */
#include <arm_neon.h>
#include <stddef.h>
#include "engine.h"
typedef uint8_t u8; typedef int8_t s8; typedef uint32_t u32; typedef int32_t s32; typedef int16_t s16; typedef uint64_t u64;
struct panel { s32 bias[4], m[4]; s16 zero, pad[7]; };
void kern4x2(const s8 *a, const s8 *b, const s8 *w, u64 blocks, const struct panel *p, s8 *oa, s8 *ob);

#define MAXOPS 100
struct ready { const s8 *w; const struct panel *p; const u8 *lut; int K; };
static struct prepared { const struct net *net; struct ready op[MAXOPS]; } nets[2];
#ifndef POOL
#define POOL (20 << 20)                                      /* rearranged weights of both nets; so much only for a53nets.py */
#endif
static u8 pool[POOL] __attribute__((aligned(64))); static u32 used;
static s8 pack[2 * 4608 + 64] __attribute__((aligned(64))), spare_out[16];
static s8 padrow[1536 + 16] __attribute__((aligned(64)));

void *memset(void *d, int v, size_t n) { u8 *p = d; for (; n >= 16; n -= 16, p += 16) vst1q_u8(p, vdupq_n_u8(v)); while (n--) { *p++ = v; __asm__("" : "+r"(p)); } return d; }
void *memcpy(void *d, const void *s, size_t n) { u8 *p = d; const u8 *q = s; for (; n >= 16; n -= 16, p += 16, q += 16) vst1q_u8(p, vld1q_u8(q)); while (n--) { *p++ = *q++; __asm__("" : "+r"(p)); } return d; }
static void *get(u32 n) { void *p = pool + used; used += (n + 63) & ~63u; if (used > sizeof pool) __builtin_trap(); return p; }

/* Depthwise weights by groups of 8 channels: bias[8], multiplier[8], then 8 bytes for every tap. */
struct dwgroup { s32 bias[8], m[8]; s8 w[]; };

void net_prepare(const struct net *n)
{
    struct prepared *q = nets[0].net ? &nets[1] : &nets[0]; const u8 *blob = (const u8 *)n + n->base; q->net = n;
    for (int i = 0; i < n->nops; i++) {
        const struct op *o = &n->ops[i]; struct ready *r = &q->op[i]; const s32 *bias = (const void *)(blob + o->b_off), *m = (const void *)(blob + o->m_off); const int c = o->c, k = o->k;
        if (o->lut_off) { const u8 *l = blob + o->lut_off - 1; u8 *t = get(256); for (int v = 0; v < 256; v++) t[v] = l[v ^ 128] ^ 128; r->lut = t; }
        if (o->type == CONV) {
            const s32 (*ch)[6] = (const void *)(blob + o->chunk_off); const int panels = (o->oc + 3) / 4, K = (k * k * c + 7) & ~7; s8 *w = get(panels * 4 * K); struct panel *p = get(panels * sizeof *p);
            for (int j = 0; j < panels * 4; j++) {
                s32 sum = 0;
                for (int x = 0; x < o->nchunk; x++) for (int e = 0; e < ch[x][1] * ch[x][3]; e++) {
                    const s8 v = ((const s8 *)blob + o->w_off + ch[x][5])[(j / 4) * ch[x][4] * 4 + e / 4 * 16 + j % 4 * 4 + e % 4];
                    int d = c & 3 && k == 3 ? e < 24 ? e / 8 * 9 + e % 8 : (e - 24) * 9 + 8 : (ch[x][0] + e / ch[x][3]) * c + ch[x][2] + e % ch[x][3];
                    w[(j / 4) * 4 * K + d / 8 * 32 + j % 4 * 8 + d % 8] = v; sum += v;
                }
                p[j / 4].bias[j % 4] = bias[j] + 128 * sum; p[j / 4].m[j % 4] = (u32)m[j] >> 1; p[j / 4].zero = o->zout - 128;
            }
            r->w = w; r->p = p; r->K = K;
        } else if (o->type == DW) {
            const int size = sizeof(struct dwgroup) + 8 * k * k; u8 *d = get((c + 7) / 8 * size); const s32 *w3 = (const void *)(blob + o->w_off); const s8 *w5 = (const s8 *)blob + o->w_off;
            for (int j = 0; j < c; j++) {
                struct dwgroup *g = (void *)(d + j / 8 * size); s32 sum = 0;
                for (int t = 0; t < k * k; t++) {
                    int v;
                    if (k == 5) v = w5[j * 25 + t];
                    else { const s32 *w = w3 + 8 * j; static const s8 word[9] = {0, 1, 2, 0, 1, 2, 3, 3, 4}, half[9] = {0, 0, 0, 1, 1, 1, 0, 1, 0}; v = (s16)(w[word[t]] >> 16 * half[t]); }
                    g->w[8 * t + j % 8] = v; sum += v;
                }
                g->bias[j % 8] = (k == 5 ? bias[j] : w3[8 * j + 5]) + 128 * sum; g->m[j % 8] = (u32)(k == 5 ? m[j] : w3[8 * j + 6]) >> 1;
            }
            r->w = (const s8 *)d; r->K = size;
        }
    }
}

/* n bytes and up to 15 more */
static inline void copy(s8 *d, const s8 *s, int n) { for (; n > 8; n -= 16, d += 16, s += 16) vst1q_s8(d, vld1q_s8(s)); if (n > 0) vst1_s8(d, vld1_s8(s)); }

static void lookup(s8 *q, int n, const u8 *t)
{
    const uint8x16x4_t a = vld1q_u8_x4(t), b = vld1q_u8_x4(t + 64), c = vld1q_u8_x4(t + 128), d = vld1q_u8_x4(t + 192); const uint8x16_t k = vdupq_n_u8(64); u8 *p = (u8 *)q;
    for (; n >= 32; n -= 32, p += 32) {
        uint8x16_t x = vld1q_u8(p), x2 = vld1q_u8(p + 16), y = vsubq_u8(x, k), y2 = vsubq_u8(x2, k), z = vsubq_u8(y, k), z2 = vsubq_u8(y2, k), u = vsubq_u8(z, k), u2 = vsubq_u8(z2, k), r = vqtbl4q_u8(a, x), r2 = vqtbl4q_u8(a, x2);
        r = vqtbx4q_u8(r, b, y); r2 = vqtbx4q_u8(r2, b, y2); r = vqtbx4q_u8(r, c, z); r2 = vqtbx4q_u8(r2, c, z2); r = vqtbx4q_u8(r, d, u); r2 = vqtbx4q_u8(r2, d, u2); vst1q_u8(p, r); vst1q_u8(p + 16, r2);
    }
    for (; n >= 16; n -= 16, p += 16) {
        uint8x16_t x = vld1q_u8(p), y = vsubq_u8(x, k), z = vsubq_u8(y, k), u = vsubq_u8(z, k), r = vqtbl4q_u8(a, x);
        r = vqtbx4q_u8(r, b, y); r = vqtbx4q_u8(r, c, z); r = vqtbx4q_u8(r, d, u); vst1q_u8(p, r);
    }
    for (; n; n--, p++) *p = t[*p];
}

static void conv(const struct op *o, const struct ready *r, const s8 *in, s8 *out)
{
    const int px = o->oh * o->ow, oc = o->oc, panels = (oc + 3) / 4, K = r->K, k = o->k, c = o->c, direct = k == 1 && o->s == 1 && !o->p; int mc = 12288 / K & ~1;
    if (!direct && mc * K > 4800) mc = K > 2400 ? 2 : 4800 / K & ~1;      /* small enough to stay in L1 with a panel of weights */
    if (mc < 2) mc = 2;
    s8 last[4];
    if (o->p) memset(padrow, o->zin - 128, c * k);
    for (int p0 = 0; p0 < px; p0 += mc) {
        const int n = px - p0 < mc ? px - p0 : mc;
        if (!direct) for (int i = 0; i < n; i++) {
            int y = (p0 + i) / o->ow * o->s - o->p, x = (p0 + i) % o->ow * o->s - o->p; s8 *d = pack + i * K;
            for (int a = 0; a < k; a++) {
                const int yy = y + a * o->d, ok = (unsigned)yy < (unsigned)o->h; const s8 *row = in + (yy * o->w + x) * c;
                if (ok && o->d == 1 && x >= 0 && x + k <= o->w) { copy(d, row, k * c); d += k * c; }
                else for (int b = 0; b < k; b++, d += c) copy(d, ok && (unsigned)(x + b * o->d) < (unsigned)o->w ? row + b * o->d * c : padrow, c);
            }
        }
        const s8 *base = direct ? in + p0 * c : pack; const int step = direct ? c : K;
        for (int j = 0; j < panels; j++) {
            const s8 *w = r->w + j * 4 * K; const struct panel *p = r->p + j; s8 *q = out + p0 * oc + 4 * j; const int part = oc - 4 * j;
            if (part >= 4) for (int i = 0; i < n; i += 2) kern4x2(base + i * step, base + (i + 1 < n ? i + 1 : i) * step, w, K / 8, p, q + i * oc, i + 1 < n ? q + (i + 1) * oc : spare_out);
            else for (int i = 0; i < n; i++) { kern4x2(base + i * step, base + i * step, w, K / 8, p, last, spare_out); for (int e = 0; e < part; e++) q[i * oc + e] = last[e]; }
        }
        if (r->lut) lookup(out + p0 * oc, n * oc, r->lut);
    }
}

struct sums { int32x4_t l, h; };
#define TWO(i) vmlal_s8(vmull_s8(vld1_s8(p[i] + ch), vld1_s8(g->w + 8 * (i))), vld1_s8(p[i + 1] + ch), vld1_s8(g->w + 8 * (i) + 8))
#define ONE(i) vmull_s8(vld1_s8(p[i] + ch), vld1_s8(g->w + 8 * (i)))
#define LOW(a, b) vaddl_s16(vget_low_s16(a), vget_low_s16(b))
static inline struct sums taps3(const s8 *const *p, int ch, const struct dwgroup *g)
{
    int16x8_t a = TWO(0), b = TWO(2), d = TWO(4), e = TWO(6), f = ONE(8);
    return (struct sums){vaddq_s32(vaddw_s16(LOW(a, b), vget_low_s16(f)), LOW(d, e)), vaddq_s32(vaddw_high_s16(vaddl_high_s16(a, b), f), vaddl_high_s16(d, e))};
}
static inline struct sums taps12(const s8 *const *p, int ch, const struct dwgroup *g, int i)
{
    int16x8_t a = TWO(i), b = TWO(i + 2), d = TWO(i + 4), e = TWO(i + 6), f = TWO(i + 8), u = TWO(i + 10);
    return (struct sums){vaddq_s32(vaddq_s32(LOW(a, b), LOW(d, e)), LOW(f, u)), vaddq_s32(vaddq_s32(vaddl_high_s16(a, b), vaddl_high_s16(d, e)), vaddl_high_s16(f, u))};
}
static inline struct sums taps5(const s8 *const *p, int ch, const struct dwgroup *g)
{
    struct sums x = taps12(p, ch, g, 0), y = taps12(p, ch, g, 12); int16x8_t z = ONE(24);
    return (struct sums){vaddw_s16(vaddq_s32(x.l, y.l), vget_low_s16(z)), vaddw_high_s16(vaddq_s32(x.h, y.h), z)};
}
static inline int16x8_t finish(const struct dwgroup *g, struct sums s, int16x8_t zero)
{
    int32x4_t a = vqrdmulhq_s32(vaddq_s32(s.l, vld1q_s32(g->bias)), vld1q_s32(g->m)), b = vqrdmulhq_s32(vaddq_s32(s.h, vld1q_s32(g->bias + 4)), vld1q_s32(g->m + 4));
    return vqaddq_s16(vcombine_s16(vqmovn_s32(a), vqmovn_s32(b)), zero);
}
static inline __attribute__((always_inline)) void pixel(const s8 *const *p, const s8 *w, int size, int c, s8 *q, int16x8_t zero, int k)
{
    int ch = 0;
    for (; c - ch >= 16; ch += 16, w += 2 * size) {
        const struct dwgroup *g = (const void *)w, *h = (const void *)(w + size); struct sums s = k == 3 ? taps3(p, ch, g) : taps5(p, ch, g), t = k == 3 ? taps3(p, ch + 8, h) : taps5(p, ch + 8, h);
        int16x8_t a = finish(g, s, zero), b = finish(h, t, zero); vst1q_s8(q + ch, vcombine_s8(vqmovn_s16(a), vqmovn_s16(b)));
    }
    for (; ch < c; ch += 8, w += size) {
        const struct dwgroup *g = (const void *)w; int8x8_t v = vqmovn_s16(finish(g, k == 3 ? taps3(p, ch, g) : taps5(p, ch, g), zero));
        if (c - ch >= 8) vst1_s8(q + ch, v); else { s8 t[8]; vst1_s8(t, v); for (int i = ch; i < c; i++) q[i] = t[i - ch]; }
    }
}
static void dw(const struct op *o, const struct ready *r, const s8 *in, s8 *out)
{
    const int k = o->k, c = o->c, W = o->w << o->up, H = o->h << o->up, span = (k - 1) * o->d; const int16x8_t zero = vdupq_n_s16(o->zout - 128);
    memset(padrow, o->zin - 128, c + 8);
    for (int y = 0; y < o->oh; y++) {
        const s8 *p[25], *line[5]; s8 *const row = out + y * o->ow * c, *q = row; int whole = 0;
        for (int a = 0; a < k; a++) { const int yy = y * o->s - o->p + a * o->d; line[a] = (unsigned)yy < (unsigned)H ? in + (yy >> o->up) * o->w * c : 0; }
        for (int x = 0; x < o->ow; x++, q += c) {
            const int x0 = x * o->s - o->p;
            if (whole && x0 + span < W) for (int i = 0; i < k * k; i++) p[i] += o->s * c;
            else {
                for (int b = 0; b < k; b++) { const int xx = x0 + b * o->d, ok = (unsigned)xx < (unsigned)W, at = (xx >> o->up) * c; for (int a = 0; a < k; a++) p[a * k + b] = ok && line[a] ? line[a] + at : padrow; }
                whole = !o->up && x0 >= 0 && line[0] && line[k - 1];
            }
            if (k == 3) pixel(p, r->w, r->K, c, q, zero, 3); else pixel(p, r->w, r->K, c, q, zero, 5);
        }
        if (r->lut) lookup(row, o->ow * c, r->lut);
    }
}

static void add(const struct op *o, const s8 *a, const s8 *b, s8 *out)
{
    const int16x4_t m = vdup_n_s16(o->m1), n = vdup_n_s16(o->m2); const int32x4_t k = vdupq_n_s32(((o->zout - 128) << 13) + 4096 - (o->zin - 128) * o->m1 - (o->zin2 - 128) * o->m2);
#define ADD8(e) ({ int16x8_t x = vmovl_s8(vld1_s8(a + e)), y = vmovl_s8(vld1_s8(b + e)); int32x4_t l = vmlal_s16(vmlal_s16(k, vget_low_s16(x), m), vget_low_s16(y), n), h = vmlal_s16(vmlal_s16(k, vget_high_s16(x), m), vget_high_s16(y), n); \
    vqmovn_s16(vcombine_s16(vqshrn_n_s32(l, 13), vqshrn_n_s32(h, 13))); })
    int i = o->h * o->w * o->c;
    for (; i >= 16; i -= 16, a += 16, b += 16, out += 16) { int8x8_t u = ADD8(0), v = ADD8(8); vst1_s8(out, u); vst1_s8(out + 8, v); }
    if (i) vst1_s8(out, ADD8(0));
}

static void gap(const struct op *o, const s8 *in, s8 *out)
{
    const int c = o->c, px = o->h * o->w;
    for (int ch = 0; ch < c; ch += 8) {
        int32x4_t l = vdupq_n_s32(128 * px), h = l; const s8 *p = in + ch; int n = px;
        for (; n >= 2; n -= 2, p += 2 * c) { int16x8_t s = vaddl_s8(vld1_s8(p), vld1_s8(p + c)); l = vaddw_s16(l, vget_low_s16(s)); h = vaddw_high_s16(h, s); }
        if (n) { int16x8_t s = vmovl_s8(vld1_s8(p)); l = vaddw_s16(l, vget_low_s16(s)); h = vaddw_high_s16(h, s); }
        u32 t[8]; vst1q_u32(t, vreinterpretq_u32_s32(l)); vst1q_u32(t + 4, vreinterpretq_u32_s32(h));
        for (int i = 0; i < 8 && ch + i < c; i++) out[ch + i] = (s8)((u8)(((u64)t[i] * (u32)o->m1 + 0x80000000u) >> 32) ^ 128);
    }
}

static void mul(const struct op *o, const struct ready *r, const s8 *in, const s8 *by, s8 *out)
{
    static s32 m[328], b[328]; const int c = o->c, px = o->h * o->w; const s8 *const start = out;
    for (int i = 0; i < c; i++) { m[i] = o->m1 * (by[i] + 128 - o->zin2); b[i] = ((o->zout - 128) << 20) + (1 << 19) - (o->zin - 128) * m[i]; }
#define MUL8(e) ({ int16x8_t x = vmovl_s8(vld1_s8(in + e)); int32x4_t l = vmlaq_s32(vld1q_s32(b + i + e), vmovl_s16(vget_low_s16(x)), vld1q_s32(m + i + e)), h = vmlaq_s32(vld1q_s32(b + i + e + 4), vmovl_high_s16(x), vld1q_s32(m + i + e + 4)); \
    vqmovn_s16(vcombine_s16(vqmovn_s32(vshrq_n_s32(l, 20)), vqmovn_s32(vshrq_n_s32(h, 20)))); })
    for (int n = px; n; n--) {
        int i = 0;
        for (; i + 16 <= c; i += 16, in += 16, out += 16) { int8x8_t u = MUL8(0), v = MUL8(8); vst1_s8(out, u); vst1_s8(out + 8, v); }
        for (; i < c; i += 8, in += 8, out += 8) vst1_s8(out, MUL8(0));
    }
    if (r->lut) lookup((s8 *)start, px * c, r->lut);
}

static void flip(u8 *p, int n) { for (; n > 0; n -= 16, p += 16) vst1q_u8(p, veorq_u8(vld1q_u8(p), vdupq_n_u8(128))); }

void net_run(const struct net *n, u8 *arena, void (*done)(int))
{
    const struct prepared *q = nets[0].net == n ? &nets[0] : &nets[1]; s8 *t = (s8 *)arena;
    flip(arena + n->input, n->ops[0].h * n->ops[0].w * n->ops[0].c);
    for (int i = 0; i < n->nops; i++) {
        const struct op *o = &n->ops[i]; const struct ready *r = &q->op[i]; const s8 *in = t + o->in; s8 *out = t + o->out;
        switch (o->type) {
        case CONV: conv(o, r, in, out); break;
        case DW: dw(o, r, in, out); break;
        case ADD: add(o, in, t + o->in2, out); break;
        case GAP: gap(o, in, out); break;
        case MUL: mul(o, r, in, t + o->in2, out); break;
        }
        if (done) done(i);
    }
    for (int e = 0; e < n->spare[5]; e++) for (int i = n->nops - 1; i >= 0; i--) if (n->ops[i].out == n->output[e]) {
        const struct op *o = &n->ops[i]; flip(arena + o->out, o->oh ? o->oh * o->ow * o->oc : o->h * o->w * o->c); break;
    }
}
