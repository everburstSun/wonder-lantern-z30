/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 everburstSun
 * What the unchanged float32 models would cost: a 1x1 convolution in software floating point. */
#include "guest.h"
static float a[16 * 96], w[16 * 96], o[16 * 16];
int main(void)
{
    uint32_t r = 12345; for (int i = 0; i < 16 * 96; i++) { r = r * 1664525 + 1013904223; a[i] = (int)(r >> 20) * (1 / 512.f); r = r * 1664525 + 1013904223; w[i] = ((int)(r >> 20) - 2048) * (1 / 4096.f); }
    for (int t = 0; t < 2; t++) { mark(0); for (int p = 0; p < 16; p++) for (int c = 0; c < 16; c++) { float s = 0; for (int k = 0; k < 96; k++) s += a[p * 96 + k] * w[c * 96 + k]; o[p * 16 + c] = s; } mark(1); }
    puts0(o[5] > 0 ? "+\n" : "-\n"); return 0;
}
