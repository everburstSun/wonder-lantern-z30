/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 everburstSun
 * https://github.com/WonderLantern/wonder-lantern-z30
 *
 * Runs the programs made by convert.py on a Cortex-A7 without NEON or VFP (integer + DSP
 * instructions only) and without an L2 cache: every loop works on pieces that stay in 32 KB. */
#include <arm_acle.h>
#include "engine.h"
typedef uint8_t u8; typedef int8_t s8; typedef uint32_t u32; typedef int32_t s32; typedef uint16_t u16; typedef int16_t s16;

struct job { const u32 *a; const s16 *w; u32 pairs; const s32 *bias; s32 *acc_in; const s32 *m; u8 *out; u32 oc; s32 zout; u32 first, last; s32 *acc_out; };
void gemm4x2(struct job *j); void unpack_w(const s8 *src, s16 *dst, u32 groups); u32 *pack_a(u32 *dst, const u8 *a, const u8 *b, u32 groups);

#ifndef ABYTES
#define ABYTES 10240
#endif
#ifndef OBYTES
#define OBYTES 8192
#endif
/* packed inputs of a block, one weight panel, partial sums, border bytes, rows of a depthwise strip */
static u32 abuf[ABYTES / 4 + 16] __attribute__((aligned(64)));
static u8 wspace[8192] __attribute__((aligned(4096)));
static s32 accbuf[OBYTES + 2048] __attribute__((aligned(64)));
static u8 padbuf[400] __attribute__((aligned(4)));
#ifndef DWBYTES
#define DWBYTES 12288
#endif
static u8 lines[17408] __attribute__((aligned(64)));

static inline s32 requant(s32 acc, s32 m, s32 z) { s32 r; __asm__("smmlar %0, %1, %2, %3" : "=r"(r) : "r"(acc), "r"(m), "r"(z)); return __usat(r, 8); }
static inline u32 ror8(u32 x) { return x >> 8 | x << 24; }
typedef u32 __attribute__((aligned(1))) u32u;                      /* keeps GCC from using ldrd / ldm */
static inline u32 rdu(const u8 *p) { return *(const volatile u32u *)p; }
static inline u32 rd32(const void *p) { return *(const u32 *)p; }
static void fill(u8 *d, int v, u32 n) { u32 x = v * 0x01010101u; while (n && (uintptr_t)d & 3) *d++ = v, n--; for (; n >= 4; n -= 4, d += 4) *(u32 *)d = x; while (n--) *d++ = v; }
static void copy(u8 *d, const u8 *s, u32 n)
{
    if (!(((uintptr_t)d | (uintptr_t)s) & 3)) {
        for (; n >= 16; n -= 16, d += 16, s += 16) { u32 a = rd32(s), b = rd32(s + 4), c = rd32(s + 8), e = rd32(s + 12); ((u32 *)d)[0] = a; ((u32 *)d)[1] = b; ((u32 *)d)[2] = c; ((u32 *)d)[3] = e; }
        for (; n >= 4; n -= 4, d += 4, s += 4) *(u32 *)d = rd32(s);
    }
    while (n--) *d++ = *s++;
}

static void conv(const struct op *o, const u8 *in, u8 *out, const u8 *blob)
{
    const s32 (*chunks)[6] = (const void *)(blob + o->chunk_off);
    const s8 *weights = (const s8 *)blob + o->w_off;
    const s32 *bias = (const void *)(blob + o->b_off), *m = (const void *)(blob + o->m_off);
    const u8 *lut = o->lut_off ? blob + o->lut_off - 1 : 0;
    int px = o->oh * o->ow, oc = o->oc, panels = (oc + 3) / 4, kmax = 0, c = o->c, k = o->k;
    for (int i = 0; i < o->nchunk; i++) if (chunks[i][4] > kmax) kmax = chunks[i][4];
    int mc = (ABYTES / (kmax * 2)) & ~1;
    if (mc > OBYTES / oc) mc = (OBYTES / oc) & ~1;
    if (mc < 8) mc = 8;
    if (k > 1 || o->p) fill(padbuf, o->zin, sizeof padbuf);
    for (int p0 = 0; p0 < px; p0 += mc) {
        int n = px - p0 < mc ? px - p0 : mc, pairs = (n + 1) / 2;
        for (int ch = 0; ch < o->nchunk; ch++) {
            const int q0 = chunks[ch][0], nq = chunks[ch][1], c0 = chunks[ch][2], nc = chunks[ch][3], K = chunks[ch][4];
            u32 *dst = abuf;
            if (k == 1 && !(c & 3)) {
                const u8 *a = in + p0 * c + c0;
                for (int i = 0; i < n; i += 2, a += 2 * c) dst = pack_a(dst, a, i + 1 < n ? a + c : a, K / 4);
            } else {
                int y = p0 / o->ow, x = p0 % o->ow;
                u32 tmp[2][12];
                const u8 *at[2][9];
                for (int i = 0; i < 2 * pairs; i++) {
                    int iy = y * o->s - o->p, ix = x * o->s - o->p;
                    for (int q = 0; q < nq; q++) {
                        int yy = iy + (q0 + q) / k * o->d, xx = ix + (q0 + q) % k * o->d;
                        at[i & 1][q] = i < n && (unsigned)yy < (unsigned)o->h && (unsigned)xx < (unsigned)o->w ? in + (yy * o->w + xx) * c + c0 : padbuf;
                    }
                    if (c & 3) {                                     /* RGB: gather the window's bytes */
                        u8 *t = (u8 *)tmp[i & 1];
                        if (k == 1) { const u8 *s = at[i & 1][0]; t[0] = s[0]; t[1] = s[1]; t[2] = s[2]; }
                        else { const u8 **s = at[i & 1]; int in3 = iy >= 0 && ix >= 0 && iy + 3 <= o->h && ix + 3 <= o->w;
                            if (in3) { const u8 *a = s[0], *b = s[3], *e = s[6]; tmp[i & 1][0] = rdu(a); tmp[i & 1][1] = rdu(a + 4); tmp[i & 1][2] = rdu(b); tmp[i & 1][3] = rdu(b + 4); tmp[i & 1][4] = rdu(e); tmp[i & 1][5] = rdu(e + 4); tmp[i & 1][6] = a[8] | b[8] << 8 | e[8] << 16; }
                            else for (int row = 0; row < 3; row++) { for (int q = 0; q < 8; q++) t[8 * row + q] = s[3 * row + q / 3][q % 3]; t[24 + row] = s[3 * row + 2][2]; } }
                        if (i & 1) dst = pack_a(dst, (u8 *)tmp[0], (u8 *)tmp[1], K / 4);
                    } else if (i & 1)
                        for (int q = 0; q < nq; q++) dst = pack_a(dst, at[0][q], at[1][q], nc / 4);
                    if (++x == o->ow) x = 0, y++;
                }
            }
            const s8 *w = weights + chunks[ch][5];
            s16 *wend = (s16 *)(wspace + 4096), *wp = wend - K * 4;
            struct job j = { .m = m, .oc = oc, .zout = o->zout, .first = ch == 0, .last = ch == o->nchunk - 1, .acc_in = accbuf, .acc_out = accbuf };
            for (int p = 0; p < panels; p++, w += K * 4) {
                unpack_w(w, wp, K / 4);
                j.a = abuf; j.w = wp; j.pairs = pairs; j.bias = bias + 4 * p; j.m = m + 4 * p; j.out = out + p0 * oc + 4 * p;
                gemm4x2(&j);
            }
        }
        if (lut) { u8 *q = out + p0 * oc, *e = q + n * oc; for (; q + 4 <= e; q += 4) { u32 a = lut[q[0]], b = lut[q[1]], c2 = lut[q[2]], d = lut[q[3]]; q[0] = a; q[1] = b; q[2] = c2; q[3] = d; } for (; q < e; q++) *q = lut[*q]; }
    }
}

/* Row `row` of the input columns x0 .. x0 + cols - 1, with the border filled in, kept in one of `span` slots. */
static const u8 *line(const struct op *o, const u8 *in, int row, int *tag, int span, int x0, int cols, int pitch)
{
    int slot = (row + 16 * span) % span, c = o->c, W = o->w << o->up;
    u8 *d = lines + slot * pitch, *const start = d;
    if (tag[slot] == row) return start;
    tag[slot] = row;
    if (row < 0 || row >= o->h << o->up) { fill(d, o->zin, cols * c); return start; }
    int left = x0 < 0 ? -x0 : 0, right = x0 + cols > W ? x0 + cols - W : 0, n = cols - left - right, x = x0 + left;
    const u8 *s = in + (row >> o->up) * o->w * c + (x >> o->up) * c;
    fill(d, o->zin, left * c); d += left * c;
    if (o->up) for (; n; n--, x++, d += c) { copy(d, s, c); if (x & 1) s += c; }
    else { copy(d, s, n * c); d += n * c; }
    fill(d, o->zin, right * c);
    return start;
}

/* Depthwise layers, in vertical strips so that the rows of one window stay in the L1 cache. */
struct dwjob { const u8 *p0, *p1, *p2; int c; const s32 *w; s32 *tmp; u8 *out; int n, z; };
void dw3_row(struct dwjob *j);
static inline u32 pair(int lo, int hi) { return (u16)lo | (u32)hi << 16; }
static void dw(const struct op *o, const u8 *in, u8 *out, const u8 *blob)
{
    static u8 tmp[1024] __attribute__((aligned(512)));
    const s32 *w3 = (const void *)(blob + o->w_off); const s8 *w5 = (const s8 *)blob + o->w_off;
    const s32 *bias = (const void *)(blob + o->b_off), *m = (const void *)(blob + o->m_off);
    const u8 *lut = o->lut_off ? blob + o->lut_off - 1 : 0;
    const int k = o->k, c = o->c, span = (k - 1) * o->d + 1, s = o->s, z = o->zout, fast = k == 3 && s == 1 && o->d == 1 && !(o->ow & 3);
    int ws = (DWBYTES / (span * c) - (span - 1)) / s & ~3;
    if (ws < 8) ws = 8;
    for (int x0 = 0; x0 < o->ow; x0 += ws) {
        int n = o->ow - x0 < ws ? o->ow - x0 : ws, cols = (n - 1) * s + span, pitch = (cols * c + 3) & ~3, tag[5] = {-99, -99, -99, -99, -99};
        for (int y = 0; y < o->oh; y++) {
            const u8 *r[5]; u8 *q = out + (y * o->ow + x0) * c;
            for (int i = 0; i < k; i++) r[i] = line(o, in, y * s - o->p + i * o->d, tag, span, x0 * s - o->p, cols, pitch);
            if (fast) {
                struct dwjob j = { r[0], r[1], r[2], c, w3, (s32 *)(tmp + 512) - n, q, n, z };
                for (int ch = 0; ch < c; ch++, j.p0++, j.p1++, j.p2++, j.out++, j.w += 8) dw3_row(&j);
            } else if (k == 3) {
                const int step = s * c, d1 = o->d * c, d2 = 2 * d1; const s32 *w = w3;
                for (int ch = 0; ch < c; ch++, w += 8) {
                    const u8 *p0 = r[0] + ch, *p1 = r[1] + ch, *p2 = r[2] + ch; u8 *t = q + ch; const u32 a01 = w[0], b01 = w[1], c01 = w[2], ab2 = w[3]; const s32 c2 = w[4], b = w[5], M = w[6];
                    for (int x = 0; x < n; x++, p0 += step, p1 += step, p2 += step, t += c) {
                        s32 A = __smlad(p0[0] | p1[0] << 16, a01, b); A = __smlad(p0[d1] | p1[d1] << 16, b01, A); A = __smlad(p0[d2] | p1[d2] << 16, c01, A);
                        A = __smlad(p2[0] | p2[d1] << 16, ab2, A); A = __smlabb(p2[d2], c2, A); *t = requant(A, M, z);
                    }
                }
            } else for (int ch = 0; ch < c; ch++) {                          /* 5x5: columns as pairs */
                const s8 *g = w5 + ch * 25; const s32 b = bias[ch], M = m[ch]; u32 w[15], col[3 * 32], *e = col; u8 *t = q + ch;
                const u8 *p0 = r[0] + ch, *p1 = r[1] + ch, *p2 = r[2] + ch, *p3 = r[3] + ch, *p4 = r[4] + ch;
                for (int j = 0; j < 5; j++) w[3 * j] = pair(g[j], g[5 + j]), w[3 * j + 1] = pair(g[10 + j], g[15 + j]), w[3 * j + 2] = g[20 + j];
                for (int x = cols; x; x--, p0 += c, p1 += c, p2 += c, p3 += c, p4 += c) { u32 a = *p0, a1 = *p1, a2 = *p2, a3 = *p3, a4 = *p4; e[0] = a | a1 << 16; e[1] = a2 | a3 << 16; e[2] = a4; e += 3; }
                const u32 *f = col;
                for (int x = 0; x < n; x++, f += 3 * s, t += c) {
                    s32 A = b;
#define C5(j) { u32 u = f[3 * j], v = f[3 * j + 1], wu = w[3 * j], wv = w[3 * j + 1]; A = __smlad(u, wu, A); u = f[3 * j + 2]; wu = w[3 * j + 2]; A = __smlad(v, wv, A); A = __smlabb(u, wu, A); }
                    C5(0) C5(1) C5(2) C5(3) C5(4)
                    *t = requant(A, M, z);
                }
            }
            if (lut) for (u8 *e = q + n * c; q < e; q++) *q = lut[*q];
        }
    }
}

static void add(const struct op *o, const u8 *a, const u8 *b, u8 *out)
{
    const u32 m = pair(o->m1, o->m2); const s32 k = (o->zout << 13) + 4096 - o->zin * o->m1 - o->zin2 * o->m2;
    for (int n = o->h * o->w * o->c / 4; n; n--, a += 4, b += 4, out += 4) {
        u32 x = rd32(a), y = rd32(b), x0 = __uxtb16(x), y0 = __uxtb16(y), x1 = __uxtb16(ror8(x)), y1 = __uxtb16(ror8(y));
        u32 e0 = __usat((s32)__smlad((x0 & 0xffff) | y0 << 16, m, k) >> 13, 8), e2 = __usat((s32)__smlad(x0 >> 16 | (y0 & 0xffff0000u), m, k) >> 13, 8);
        u32 e1 = __usat((s32)__smlad((x1 & 0xffff) | y1 << 16, m, k) >> 13, 8), e3 = __usat((s32)__smlad(x1 >> 16 | (y1 & 0xffff0000u), m, k) >> 13, 8);
        *(u32 *)out = e0 | e1 << 8 | e2 << 16 | e3 << 24;
    }
}

static void gap(const struct op *o, const u8 *in, u8 *out)
{
    int c = o->c, px = o->h * o->w; static u32 sum[324], part[324];
    for (int i = 0; i < c; i++) sum[i] = 0;
    for (int p0 = 0; p0 < px; p0 += 256) {
        int n = px - p0 < 256 ? px - p0 : 256;
        for (int i = 0; i < c / 2; i++) part[i] = 0;
        for (; n; n--) { u32 *q = part; for (int i = c / 4; i; i--, in += 4, q += 2) { u32 x = rd32(in), a = q[0], b = q[1]; q[0] = __uxtab16(a, x); q[1] = __uxtab16(b, ror8(x)); } }
        for (int i = 0; i < c / 4; i++) { u32 a = part[2 * i], b = part[2 * i + 1]; sum[4 * i] += a & 0xffff; sum[4 * i + 2] += a >> 16; sum[4 * i + 1] += b & 0xffff; sum[4 * i + 3] += b >> 16; }
    }
    for (int i = 0; i < c; i++) out[i] = (u32)(((uint64_t)sum[i] * (u32)o->m1 + 0x80000000u) >> 32);
}

static void mul(const struct op *o, const u8 *in, const u8 *by, u8 *out, const u8 *blob)
{
    static struct { s32 m, b; } t[324] __attribute__((aligned(8))); int c = o->c; const u8 *lut = o->lut_off ? blob + o->lut_off - 1 : 0;
    for (int i = 0; i < c; i++) { t[i].m = o->m1 * (by[i] - o->zin2); t[i].b = (o->zout << 20) + (1 << 19) - o->zin * t[i].m; }
    for (int px = o->h * o->w; px; px--) {
        if (lut) for (int i = 0; i < c; i++) { s32 m = t[i].m, b = t[i].b; *out++ = lut[__usat((*in++ * m + b) >> 20, 8)]; }
        else for (int i = 0; i < c; i++) { s32 m = t[i].m, b = t[i].b; *out++ = __usat((*in++ * m + b) >> 20, 8); }
    }
}

void net_prepare(const struct net *n) { (void)n; }
void net_run(const struct net *n, u8 *arena, void (*done)(int))
{
    const u8 *blob = (const u8 *)n + n->base;
    for (int i = 0; i < n->nops; i++) {
        const struct op *o = &n->ops[i]; const u8 *in = arena + o->in; u8 *out = arena + o->out;
        switch (o->type) {
        case CONV: conv(o, in, out, blob); break;
        case DW: dw(o, in, out, blob); break;
        case ADD: add(o, in, arena + o->in2, out); break;
        case GAP: gap(o, in, out); break;
        case MUL: mul(o, in, arena + o->in2, out, blob); break;
        }
        if (done) done(i);
    }
}
