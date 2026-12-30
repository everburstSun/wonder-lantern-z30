/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 everburstSun
 * https://github.com/WonderLantern/wonder-lantern-z30
 *
 * void kern4x2(const s8 *a, const s8 *b, const s8 *w, u64 blocks, const struct panel *p, s8 *oa, s8 *ob)
 * Four outputs of two pixels: 8-bit products summed in pairs, for a Cortex-A53 (no SDOT). blocks: depth / 8;
 * w: blocks of 8 inputs x 4 outputs. Every 128-bit operation is paired with a 64-bit load or an address step:
 * 128 multiplications in 24 cycles. panel: bias[4], multiplier[4], zero point (s16). */
    .text
    .p2align 6
    .global kern4x2
    .type kern4x2, %function
kern4x2:
    stp d8, d9, [sp, #-32]!
    stp d10, d11, [sp, #16]
    movi v24.16b, #0
    ldr d0, [x2]
    movi v25.16b, #0
    ldr d1, [x2, #8]
    movi v26.16b, #0
    ldr d2, [x2, #16]
    movi v27.16b, #0
    ldr d3, [x2, #24]
    movi v28.16b, #0
    ldr d8, [x0]
    movi v29.16b, #0
    ldr d10, [x1]
    movi v30.16b, #0
    subs x3, x3, #2
    movi v31.16b, #0
    b.lt 2f
    .p2align 4
1:  smull v16.8h, v0.8b, v8.8b
    ldr d4, [x2, #32]
    smull v17.8h, v1.8b, v8.8b
    ldr d5, [x2, #40]
    smull v18.8h, v2.8b, v8.8b
    ldr d6, [x2, #48]
    smull v19.8h, v3.8b, v8.8b
    ldr d7, [x2, #56]
    smull v20.8h, v0.8b, v10.8b
    ldr d9, [x0, #8]
    smull v21.8h, v1.8b, v10.8b
    ldr d11, [x1, #8]
    smull v22.8h, v2.8b, v10.8b
    add x0, x0, #16
    smull v23.8h, v3.8b, v10.8b
    add x1, x1, #16
    smlal v16.8h, v4.8b, v9.8b
    ldr d0, [x2, #64]
    smlal v17.8h, v5.8b, v9.8b
    ldr d1, [x2, #72]
    smlal v18.8h, v6.8b, v9.8b
    ldr d2, [x2, #80]
    smlal v19.8h, v7.8b, v9.8b
    ldr d3, [x2, #88]
    smlal v20.8h, v4.8b, v11.8b
    ldr d8, [x0]
    smlal v21.8h, v5.8b, v11.8b
    ldr d10, [x1]
    smlal v22.8h, v6.8b, v11.8b
    add x2, x2, #64
    smlal v23.8h, v7.8b, v11.8b
    subs x3, x3, #2
    sadalp v24.4s, v16.8h
    sadalp v25.4s, v17.8h
    sadalp v26.4s, v18.8h
    sadalp v27.4s, v19.8h
    sadalp v28.4s, v20.8h
    sadalp v29.4s, v21.8h
    sadalp v30.4s, v22.8h
    sadalp v31.4s, v23.8h
    b.ge 1b
2:  tbz x3, #0, 3f                      /* one block of 8 left */
    smull v16.8h, v0.8b, v8.8b
    smull v17.8h, v1.8b, v8.8b
    smull v18.8h, v2.8b, v8.8b
    smull v19.8h, v3.8b, v8.8b
    smull v20.8h, v0.8b, v10.8b
    smull v21.8h, v1.8b, v10.8b
    smull v22.8h, v2.8b, v10.8b
    smull v23.8h, v3.8b, v10.8b
    sadalp v24.4s, v16.8h
    sadalp v25.4s, v17.8h
    sadalp v26.4s, v18.8h
    sadalp v27.4s, v19.8h
    sadalp v28.4s, v20.8h
    sadalp v29.4s, v21.8h
    sadalp v30.4s, v22.8h
    sadalp v31.4s, v23.8h
3:  ldp d10, d11, [sp, #16]
    addp v24.4s, v24.4s, v25.4s
    ldr d0, [x4]
    addp v26.4s, v26.4s, v27.4s
    ldr d1, [x4, #16]
    addp v28.4s, v28.4s, v29.4s
    ldr x7, [x4, #8]
    addp v30.4s, v30.4s, v31.4s
    ldr x8, [x4, #24]
    ins v0.d[1], x7
    add x9, x4, #32
    ld1r {v2.8h}, [x9]
    addp v24.4s, v24.4s, v26.4s
    ins v1.d[1], x8
    addp v28.4s, v28.4s, v30.4s
    ldp d8, d9, [sp], #32
    add v24.4s, v24.4s, v0.4s
    add v28.4s, v28.4s, v0.4s
    sqrdmulh v24.4s, v24.4s, v1.4s
    sqrdmulh v28.4s, v28.4s, v1.4s
    sqxtn v24.4h, v24.4s
    sqxtn2 v24.8h, v28.4s
    sqadd v24.8h, v24.8h, v2.8h
    sqxtn v24.8b, v24.8h
    str s24, [x5]
    st1 {v24.s}[1], [x6]
    ret
    .size kern4x2, .-kern4x2
