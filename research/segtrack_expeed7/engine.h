/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 everburstSun
 * https://github.com/WonderLantern/wonder-lantern-z30 */
#ifndef ENGINE_H
#define ENGINE_H
#include <stdint.h>
struct op { int32_t type, in, in2, out, h, w, c, oh, ow, oc, k, s, p, d, up, zin, zin2, zout, w_off, b_off, m_off, lut_off, nchunk, chunk_off, npad, m1, m2, spare; };
struct net { char magic[4]; int32_t nops, base, arena, input, output[4], spare[7] /* scale and zero point of two outputs, input side, outputs */; struct op ops[]; };
enum { CONV = 1, DW, ADD, GAP, MUL };
void net_prepare(const struct net *n);                      /* once per net, before the first run; engine64.c rearranges the weights */
void net_run(const struct net *n, uint8_t *arena, void (*done)(int op));
#endif
