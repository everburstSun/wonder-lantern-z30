/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 everburstSun
 * Runs net.bin on every image in in.bin and writes the raw outputs to out.bin; marks each layer. */
#include "guest.h"
#include "engine.h"
static void done(int i) { mark(1000 + i); }
int main(void)
{
    uint8_t *h = (uint8_t *)(((uintptr_t)__heap + 63) & ~63u); struct net *n = (void *)h;
    int f = file_open("net.bin", 1); uint32_t len = file_len(f); file_read(f, h, len); file_close(f); h += (len + 127) & ~63u;
    net_prepare(n);
    uint8_t *arena = h; h += (n->arena + 127) & ~63u;
    struct { int32_t count, in, nout, out[4]; } hd; f = file_open("in.bin", 1); file_read(f, &hd, sizeof hd);
    int g = file_open("out.bin", 5);
    for (int i = 0; i < hd.count; i++) {
        file_read(f, arena + n->input, hd.in);
        mark(999); net_run(n, arena, done);
        for (int k = 0; k < hd.nout; k++) file_write(g, arena + n->output[k], hd.out[k]);
        mark(998);
    }
    file_close(g); file_close(f); return 0;
}
