/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 everburstSun
 * https://github.com/WonderLantern/wonder-lantern-z30
 *
 * One frame of segtrack.py's SegTracker (NanoTrack + PicoSAM3) on the bare CPU, all in integer
 * networks and soft-float glue: crops, networks, box choice, outline, colour check, box correction.
 * track.bin: header, then BGR frames. Differences to the desktop: the outline is measured at 96 x 96
 * instead of being scaled back to the crop first, and crops are always resized bilinearly. */
#ifdef __aarch64__
#define __smuad(a, b) ((int16_t)(a) * (int16_t)(b) + ((int32_t)(a) >> 16) * ((int32_t)(b) >> 16))
#else
#include <arm_acle.h>
#endif
#include "guest.h"
#include "engine.h"
typedef uint8_t u8; typedef uint32_t u32; typedef int32_t s32;
/* OpenCV compares the box size with the position (not with the old size); kept for the 255 picture only, where it is the reference. */
static float fabs_(float x) { return x < 0 ? -x : x; }
static float max_(float a, float b) { return a > b ? a : b; }
static float min_(float a, float b) { return a < b ? a : b; }
static float exp_(float x) { if (x < -80) return 0; int k = (int)(x * 1.4426950f + (x < 0 ? -.5f : .5f)); float r = x - k * .69314718f, p = 1 + r * (1 + r * (.5f + r * (.16666667f + r * (.041666667f + r * .0083333333f)))); union { float f; s32 i; } u = { p }; u.i += k << 23; return u.f; }
static float sqrt_(float x) { if (x <= 0) return 0; union { float f; s32 i; } u = { x }; u.i = (u.i >> 1) + 0x1fbd1df5; for (int i = 0; i < 3; i++) u.f = .5f * (u.f + x / u.f); return u.f; }
static float cosine(float t) { float s = 1, c = 1; for (int i = 1; i < 12; i++) { c *= -t * t / ((2 * i - 1) * (2 * i)); s += c; } return s; }

static struct { s32 w, h, n; float box[4]; } hd;
static u8 *frame, *work; static struct net *nano, *pico;
static float hann[16], pscore[511], ebox[256], size_x, size_y, pos_x, pos_y, score;
static u8 sharp_lut[256];

/* size x size pixels from (x0, y0), `to` pixels wide, bilinear, BGR in, RGB out; pad outside the picture. */
static void crop(u8 *d, int x0, int y0, int sw, int sh, int to)
{
    static struct { s32 off; s32 f; } xt[256]; const int W = hd.w, H = hd.h; u8 pad[3] = {0, 0, 0};
    if (x0 < 0 || y0 < 0 || x0 + sw > W || y0 + sh > H) {                     /* mean colour, every 4th row and column */
        u32 a = 0, b = 0, c = 0, n = 0; for (int y = 0; y < H; y += 4) { const u8 *p = frame + y * W * 3; for (int x = 0; x < W; x += 4, p += 12, n++) a += p[0], b += p[1], c += p[2]; }
        pad[0] = a / n; pad[1] = b / n; pad[2] = c / n;
    }
    for (int i = 0; i < to; i++) { s32 q = ((2 * i + 1) * sw * 256 / to - 256) / 2; if (q < 0) q = 0; if (q > (sw - 1) * 256) q = (sw - 1) * 256; xt[i].off = q >> 8; xt[i].f = q & 255; }
    for (int i = 0; i < to; i++) {
        s32 q = ((2 * i + 1) * sh * 256 / to - 256) / 2; if (q < 0) q = 0; if (q > (sh - 1) * 256) q = (sh - 1) * 256;
        const int fy = q & 255, ya = y0 + (q >> 8), yb = (q >> 8) + 1 < sh ? ya + 1 : ya; const u8 *ra = frame + ya * W * 3, *rb = frame + yb * W * 3; const int rows = ya >= 0 && yb < H;
        const u32 wy = (256 - fy) | fy << 16;
        for (int j = 0; j < to; j++, d += 3) {
            int xa = x0 + xt[j].off, fx = xt[j].f, st = fx ? 3 : 0;
            if (rows && xa >= 0 && xa + 1 < W) {
                const u8 *p = ra + xa * 3, *r = rb + xa * 3; const u32 wx = (256 - fx) | fx << 16;
                for (int k = 0; k < 3; k++) { u32 u = __smuad(p[k] | p[k + st] << 16, wx) >> 1, v = __smuad(r[k] | r[k + st] << 16, wx) >> 1; d[2 - k] = (__smuad(u | v << 16, wy) + 16384) >> 15; }
            } else for (int k = 0; k < 3; k++) {
                int xb = xa + (fx ? 1 : 0), v[4]; const int xs[4] = {xa, xb, xa, xb}, ys[4] = {ya, ya, yb, yb};
                for (int m = 0; m < 4; m++) v[m] = xs[m] < 0 || xs[m] >= W || ys[m] < 0 || ys[m] >= H ? pad[k] : frame[(ys[m] * W + xs[m]) * 3 + k];
                d[2 - k] = ((v[0] * (256 - fx) + v[1] * fx) * (256 - fy) + (v[2] * (256 - fx) + v[3] * fx) * fy + 32768) >> 16;
            }
        }
    }
}

static float extent(float w, float h) { float p = (w + h) * .5f; return sqrt_((w + p) * (h + p)); }
static void nano_update(float *box)
{
    int sum = (int)(size_x + size_y); float sz = sqrt_((size_x + .5f * sum) * (size_y + .5f * sum)), scale = 127 / sz, tw = size_x * scale, th = size_y * scale;
    int side = nano->spare[4], cells = (side + 1) / 16, sx = (int)(side == 255 ? sz * 2 : sz * side / 127), c = (sx + 1) / 2;
    crop(work + nano->input, (int)pos_x - c, (int)pos_y - c, sx, sx, side); mark(1);
    net_run(nano, work, 0); mark(2);
    const u8 *s = work + nano->output[0], *b = work + nano->output[1]; float ref = 1 / (side == 255 ? extent(pos_x, pos_y) : extent(tw, th)), ratio = tw / th, best = -1, bp = 0, bs = 0, bx = 0, by = 0, bw = 0, bh = 0;
    for (int y = 0; y < cells; y++) for (int x = 0; x < cells; x++, s += 2, b += 4) {
        float l = ebox[b[0]], t = ebox[b[1]], r = ebox[b[2]], d = ebox[b[3]], w = l + r, h = t + d, sc = extent(w, h) * ref, rc = ratio * h / w;
        sc = sc < 1 ? 1 / sc : sc; rc = rc < 1 ? 1 / rc : rc;
        float p = exp_((rc * sc - 1) * -.055f), v = pscore[s[1] - s[0] + 255], q = p * v * .545f + hann[x] * hann[y] * .455f;
        if (q > best) { best = q; bp = p; bs = v; bx = (x - cells * .5f) * 16 + (r - l) * .5f; by = (y - cells * .5f) * 16 + (d - t) * .5f; bw = w; bh = h; }
    }
    float lr = bp * bs * .37f; score = best;
    pos_x = max_(0, min_(hd.w, pos_x + bx / scale)); pos_y = max_(0, min_(hd.h, pos_y + by / scale));
    size_x = max_(10, min_(hd.w, bw / scale * lr + (1 - lr) * size_x)); size_y = max_(10, min_(hd.h, bh / scale * lr + (1 - lr) * size_y));
    box[0] = (int)(pos_x - size_x / 2); box[1] = (int)(pos_y - size_y / 2); box[2] = (int)size_x; box[3] = (int)size_y; mark(3);
}

static struct { int x0, y0, x1, y1; float box[4], fill, sharp; } seg;
static u8 mask[96 * 96], image[96 * 96 * 3];
static int root(uint16_t *p, int i) { while (p[i] != i) i = p[i] = p[p[i]]; return i; }
static int outline(const float *b)
{
    float w = b[2] * 1.2f, h = b[3] * 1.2f, size = max_(w, h), cx = b[0] + b[2] * .5f, cy = b[1] + b[3] * .5f;
    seg.x0 = max_(0, cx - size / 2); seg.y0 = max_(0, cy - size / 2); seg.x1 = min_(hd.w, cx - size / 2 + size); seg.y1 = min_(hd.h, cy - size / 2 + size);
    int rw = seg.x1 - seg.x0, rh = seg.y1 - seg.y0; if (rw < 8 || rh < 8) return 0;
    crop(image, seg.x0, seg.y0, rw, rh, 96); for (u32 i = 0; i < sizeof image; i++) work[pico->input + i] = image[i];
    mark(4); net_run(pico, work, 0); mark(5);
    const u8 *q = work + pico->output[0]; const int z = pico->spare[1]; u32 sh = 0;
    static uint16_t lab[97 * 98], par[4700]; static u32 area[4700]; int n = 1; par[0] = 0;
    for (int y = 0; y < 96; y++) for (int x = 0; x < 96; x++, q++) {                    /* 8-connected parts */
        uint16_t *l = &lab[(y + 1) * 97 + x + 1]; sh += sharp_lut[*q]; *l = 0; if (*q <= z) continue;
        int a = l[-1], c = l[-98], d = l[-97], e = x < 95 ? l[-96] : 0, r = d ? d : a ? a : c ? c : e;
        if (!r) { r = n; par[n] = n; area[n++] = 0; }
        else if (!d && e) { int u = root(par, r), v = root(par, e); if (u != v) par[u > v ? u : v] = u < v ? u : v; }
        *l = r; area[r]++;
    }
    if (n == 1) return 0;
    u32 big = 0; for (int i = n - 1; i; i--) { int r = root(par, i); if (r != i) area[r] += area[i]; } for (int i = 1; i < n; i++) if (par[i] == i && area[i] > big) big = area[i];
    int l = 96, t = 96, r = -1, d = -1; u32 cnt = 0;
    for (int i = 1; i < n; i++) par[i] = root(par, i);
    for (int y = 0; y < 96; y++) for (int x = 0; x < 96; x++) { int k = lab[(y + 1) * 97 + x + 1], on = k && area[par[k]] * 10 >= big; mask[y * 96 + x] = on; if (on) { cnt++; if (x < l) l = x; if (x > r) r = x; if (y < t) t = y; d = y; } }
    seg.fill = cnt * (1 / 9216.f); seg.sharp = sh * (1 / (9216.f * 255));
    float fx = rw * (1 / 96.f), fy = rh * (1 / 96.f), L = l ? seg.x0 + l * fx : b[0], T = t ? seg.y0 + t * fy : b[1], R = r < 95 ? seg.x0 + (r + 1) * fx : b[0] + b[2], D = d < 95 ? seg.y0 + (d + 1) * fy : b[1] + b[3];
    seg.box[0] = L; seg.box[1] = T; seg.box[2] = R - L; seg.box[3] = D - T; return 1;
}
static void colours(float *h)
{
    u32 bins[88] = {0}, n = 0;
    for (int i = 0; i < 9216; i++) if (mask[i]) {
        int r = image[3 * i], g = image[3 * i + 1], b = image[3 * i + 2], v = r > g ? r > b ? r : b : g > b ? g : b, m = r < g ? r < b ? r : b : g < b ? g : b, c = v - m, s = v ? (c * 255 + v / 2) / v : 0; n++;
        if (s >= 50 && v >= 50) { int H = v == r ? 30 * (g - b) / c : v == g ? 60 + 30 * (b - r) / c : 120 + 30 * (r - g) / c; if (H < 0) H += 180; if (H > 179) H = 179; bins[H / 10 * 4 + (s - 50) * 4 / 206]++; }
        else bins[72 + v / 16]++;
    }
    float k = 1 / (float)(n ? n : 1); for (int i = 0; i < 88; i++) h[i] = bins[i] * k;
}
static float distance(const float *a, const float *b) { float s = 0; for (int i = 0; i < 88; i++) s += sqrt_(a[i] * b[i]); return sqrt_(max_(0, 1 - s)); }

int main(void)
{
    u8 *h = (u8 *)(((uintptr_t)__heap + 63) & ~63u); int f; u32 n;
#define LOAD(p, name) f = file_open(name, 1); n = file_len(f); file_read(f, h, n); file_close(f); p = (void *)h; h += (n + 127) & ~63u;
    LOAD(nano, "nano.bin") LOAD(pico, "pico.bin")
    net_prepare(nano); net_prepare(pico);
    f = file_open("track.bin", 1); file_read(f, &hd, sizeof hd); frame = h; h += (hd.w * hd.h * 3 + 127) & ~63u; work = h;
    const int last_cell = (nano->spare[4] + 1) / 16 - 1; for (int i = 0; i <= last_cell; i++) hann[i] = .5f - .5f * cosine(6.2831853f * (2 * i <= last_cell ? i : last_cell - i) / last_cell);
    const float *q = (const float *)nano->spare, *pq = (const float *)pico->spare;
    for (int i = 0; i < 511; i++) pscore[i] = 1 / (1 + exp_(-(i - 255) * q[0]));
    for (int i = 0; i < 256; i++) { ebox[i] = exp_((i - nano->spare[3]) * q[2]); sharp_lut[i] = fabs_(2 / (1 + exp_(-(i - pico->spare[1]) * pq[0])) - 1) * 255 + .5f; }
    float ref[88], now[88], raw[4], off[4] = {0}, out[10]; int have = 0, last = -99, g = file_open("boxes.bin", 5);
    file_read(f, frame, hd.w * hd.h * 3);
    outline(hd.box); colours(ref); const float min_sharp = min_(.5f, .75f * seg.sharp);
    pos_x = hd.box[0] + hd.box[2] * .5f; pos_y = hd.box[1] + hd.box[3] * .5f; size_x = hd.box[2]; size_y = hd.box[3];
    for (int k = 1; k < hd.n; k++) {
        file_read(f, frame, hd.w * hd.h * 3); mark(0);
        nano_update(raw);
        int ok = outline(raw) && seg.fill >= .03f && seg.fill <= .97f && seg.sharp >= min_sharp; float dist = 9;
        if (ok) { colours(now); dist = distance(ref, now); ok = dist <= .75f; }
        if (ok) {
            float e[4] = {(seg.box[0] - raw[0]) / raw[2], (seg.box[1] - raw[1]) / raw[3], (seg.box[0] + seg.box[2] - raw[0] - raw[2]) / raw[2], (seg.box[1] + seg.box[3] - raw[1] - raw[3]) / raw[3]}, worst = 0;
            for (int i = 0; i < 4; i++) worst = max_(worst, fabs_(e[i]));
            if (worst <= .2f) { for (int i = 0; i < 4; i++) off[i] = have && k - last <= 5 ? .5f * e[i] + .5f * off[i] : e[i]; have = 1; last = k; if (dist < .35f) for (int i = 0; i < 88; i++) ref[i] = .95f * ref[i] + .05f * now[i]; }
        }
        for (int i = 0; i < 4; i++) out[i] = raw[i];
        if (have && k - last <= 5) { out[0] = raw[0] + off[0] * raw[2]; out[1] = raw[1] + off[1] * raw[3]; out[2] = raw[0] + raw[2] + off[2] * raw[2] - out[0]; out[3] = raw[1] + raw[3] + off[3] * raw[3] - out[1]; }
        mark(6);
        for (int i = 0; i < 4; i++) out[4 + i] = raw[i];
        out[8] = ok; out[9] = seg.sharp; file_write(g, out, sizeof out); mark(7);
    }
    file_close(g); file_close(f); return 0;
}
