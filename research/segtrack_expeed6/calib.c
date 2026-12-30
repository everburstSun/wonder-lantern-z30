/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 everburstSun
 * The camera benchmark's own kernels, one marked section each; see calib.py. */
#include "guest.h"
#include "bench_syms.h"
typedef uint32_t u32;
#define FN(off, type) ((type)(uintptr_t)(BENCH_BASE + (off) + 1))
static u32 rng = 0x2545f491u;
static u32 next_rand(void) { rng = rng * 1664525u + 1013904223u; return rng; }
static u32 ring(uint8_t *base, u32 lines, u32 *perm) {
    for (u32 i = 0; i < lines; i++) perm[i] = i;
    for (u32 i = lines - 1; i; i--) { u32 j = next_rand() % (i + 1), t = perm[i]; perm[i] = perm[j]; perm[j] = t; }
    for (u32 i = 0; i < lines; i++) *(u32 *)(base + perm[i] * 64 + 4) = (u32)(base + perm[(i + 1) % lines] * 64);
    return (u32)(base + perm[0] * 64);
}
volatile u32 sink;
int main(void)
{
    int f = file_open("bench.bin", 1); file_read(f, (void *)BENCH_BASE, file_len(f)); file_close(f);
    uint8_t *buf = (uint8_t *)(((u32)__heap + 0xFFFFF) & ~0xFFFFFu) + 0x100000;
    u32 it;
    u32 (*k1)(u32); void (*kr)(const void *, u32); void (*kc)(void *, const void *, u32); u32 (*ch)(u32, u32); u32 (*md)(void);
    for (int warm = 0; warm < 2; warm++) {
        k1 = FN(OFF_k_dep_add, u32 (*)(u32)); mark(0); k1(400); mark(1);
        k1 = FN(OFF_k_ind_add, u32 (*)(u32)); k1(400); mark(2);
        k1 = FN(OFF_k_dep_mul, u32 (*)(u32)); k1(400); mark(3);
        k1 = FN(OFF_k_ind_mul, u32 (*)(u32)); k1(400); mark(4);
        md = FN(OFF_mandel_tile, u32 (*)(void)); it = md(); mark(100); it = md(); mark(5);
        kr = FN(OFF_k_read, void (*)(const void *, u32)); kr(buf, 8192); mark(101); kr(buf, 8192); mark(6);
        kr(buf + 0x200000, 1 << 20); mark(7);
        kr = FN(OFF_k_write, void (*)(const void *, u32)); kr(buf + 0x400000, 1 << 20); mark(8);
        kc = FN(OFF_k_copy, void (*)(void *, const void *, u32)); kc(buf + 0x600000, buf + 0x800000, 1 << 20); mark(9);
        ch = FN(OFF_k_chase, u32 (*)(u32, u32));
        u32 p = ring(buf, 64, (u32 *)(buf + 0x100000)); p = ch(p, 100); mark(102); ch(p, 400); mark(10);
        p = ring(buf + 0x200000, 65536, (u32 *)(buf + 0x100000)); mark(103); ch(p, 2000); mark(11);
    }
    sink = it;
    char t[32] = "ITER ", *q = t + 5; for (int s = 28; s >= 0; s -= 4) *q++ = "0123456789abcdef"[(it >> s) & 15]; *q++ = '\n'; *q = 0; puts0(t);
    return 0;
}
