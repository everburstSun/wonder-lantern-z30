/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 everburstSun
 * https://github.com/WonderLantern/wonder-lantern-z30
 *
 * Inner loops for a Cortex-A7 without NEON: the DSP instructions multiply two 16-bit pairs a cycle. */
    .syntax unified
    .arch armv7ve
    .thumb
    .section .text.hot, "ax", %progbits
    .macro FUNC name
    .global \name
    .type \name, %function
    .thumb_func
    .p2align 4
\name:
    .endm

/* Two inputs further for 2 pixels x 4 outputs: 16 multiplications, 13 cycles.
 * r0-r3 sums of pixel 0, r4-r7 of pixel 1, r12 inputs, lr weights. */
    .macro STEP last=0
    ldrd r8, r9, [r12], #8
    ldrd r10, r11, [lr], #16
    .if \last
    tst lr, #0xff0                  /* the weights end on a 4 KiB boundary */
    .endif
    smlad r0, r8, r10, r0
    smlad r4, r9, r10, r4
    ldr r10, [lr, #-8]
    smlad r1, r8, r11, r1
    smlad r5, r9, r11, r5
    ldr r11, [lr, #-4]
    smlad r2, r8, r10, r2
    smlad r6, r9, r10, r6
    smlad r3, r8, r11, r3
    smlad r7, r9, r11, r7
    .endm

/* gemm4x2(job): see struct job in engine.c. */
FUNC gemm4x2
    push {r4-r11, lr}
    sub sp, sp, #4
    str r0, [sp]
    mov r8, r0
    ldr r12, [r8]
.Lpair:
    ldr r9, [r8, #36]
    ldr lr, [r8, #4]
    cmp r9, #0
    beq 2f
    ldr r9, [r8, #12]
    ldm r9, {r0-r3}
    ldm r9, {r4-r7}
    b 1f
2:  ldr r9, [r8, #16]
    ldm r9!, {r0-r7}
    str r9, [r8, #16]
    .p2align 3
1:  STEP
    STEP 1
    bne 1b
    ldr r8, [sp]
    ldr r9, [r8, #40]
    cmp r9, #0
    beq 3f
    ldr lr, [r8, #20]
    ldr r9, [r8, #32]
    ldrd r10, r11, [lr]
    smmlar r0, r0, r10, r9
    smmlar r4, r4, r10, r9
    smmlar r1, r1, r11, r9
    smmlar r5, r5, r11, r9
    ldrd r10, r11, [lr, #8]
    smmlar r2, r2, r10, r9
    smmlar r6, r6, r10, r9
    smmlar r3, r3, r11, r9
    smmlar r7, r7, r11, r9
    ldrd r10, r11, [r8, #24]
    usat r0, #8, r0
    usat r1, #8, r1
    add r9, r10, r11
    usat r2, #8, r2
    usat r3, #8, r3
    strb r0, [r10]
    strb r1, [r10, #1]
    usat r4, #8, r4
    strb r2, [r10, #2]
    usat r5, #8, r5
    strb r3, [r10, #3]
    usat r6, #8, r6
    strb r4, [r9]
    usat r7, #8, r7
    strb r5, [r9, #1]
    add r10, r9, r11
    strb r6, [r9, #2]
    strb r7, [r9, #3]
    str r10, [r8, #24]
    ldr r9, [r8, #8]
    subs r9, r9, #1
    str r9, [r8, #8]
    bne .Lpair
    b 4f
3:  ldr r9, [r8, #44]
    stm r9!, {r0-r7}
    str r9, [r8, #44]
    ldr r9, [r8, #8]
    subs r9, r9, #1
    str r9, [r8, #8]
    bne .Lpair
4:  add sp, sp, #4
    pop {r4-r11, pc}

/* unpack_w(src, dst, groups): 16 weights (4 outputs x 4 inputs) a group, 8 to 16 bits. */
FUNC unpack_w
    push {r4-r11, lr}
1:  ldm r0!, {r3-r6}
    sxtb16 r7, r3
    sxtb16 r8, r4
    sxtb16 r9, r5
    sxtb16 r10, r6
    sxtb16 r3, r3, ror #8
    stm r1!, {r7-r10}
    sxtb16 r4, r4, ror #8
    sxtb16 r5, r5, ror #8
    sxtb16 r6, r6, ror #8
    subs r2, r2, #1
    stm r1!, {r3-r6}
    bne 1b
    pop {r4-r11, pc}

/* pack_a(dst, a, b, groups): two pixels, 4 inputs a group, 8 to 16 bits, interleaved. */
FUNC pack_a
    push {r4-r8, lr}
1:  ldr r4, [r1], #4
    ldr r5, [r2], #4
    subs r3, r3, #1
    uxtb16 r6, r4
    uxtb16 r7, r5
    uxtb16 r8, r4, ror #8
    uxtb16 lr, r5, ror #8
    stm r0!, {r6-r8, lr}
    bne 1b
    pop {r4-r8, pc}

/* dw3_row(j): one row of one channel of a 3x3 depthwise layer, stride 1, an even number of outputs.
 * j: p0 p1 p2 (rows), c (step), w (a01 b01 c01 ab2 c2 bias mult), tmp (its end on a 512 byte boundary), out, n, z.
 * Every input column goes into the sums of the three windows it belongs to. ARM state for ldrb [p], step. */
    .arm
    .global dw3_row
    .type dw3_row, %function
    .p2align 4
    .macro COL
    ldrb r12, [r0], r3
    ldrb lr, [r1], r3
    orr r12, r12, lr, lsl #16
    ldrb lr, [r2], r3
    .endm
dw3_row:
    push {r0, r4-r11, lr}
    ldm r0, {r0-r3, r4, r9}
    ldm r4, {r4-r8}
    COL
    smuad r10, r12, r4
    smlabb r10, lr, r7, r10
    COL
    smlad r10, r12, r5, r10
    smlabt r10, lr, r7, r10
    smuad r11, r12, r4
    smlabb r11, lr, r7, r11
    .p2align 3
1:  .rept 2
    COL
    smlad r10, r12, r6, r10
    smlabb r10, lr, r8, r10
    str r10, [r9], #4
    smlad r10, r12, r5, r11
    smlabt r10, lr, r7, r10
    smuad r11, r12, r4
    smlabb r11, lr, r7, r11
    .endr
    tst r9, #0x1fc
    bne 1b
    ldr r0, [sp]
    ldr r3, [r0, #12]
    ldr r4, [r0, #16]
    ldr r1, [r0, #20]
    ldr r2, [r0, #24]
    ldr r9, [r0, #32]
    ldr r5, [r4, #20]
    ldr r4, [r4, #24]
2:  ldrd r6, r7, [r1], #8
    ldrd r10, r11, [r1], #8
    tst r1, #0x1fc
    add r6, r6, r5
    add r7, r7, r5
    add r10, r10, r5
    add r11, r11, r5
    smmlar r6, r6, r4, r9
    smmlar r7, r7, r4, r9
    smmlar r10, r10, r4, r9
    smmlar r11, r11, r4, r9
    usat r6, #8, r6
    usat r7, #8, r7
    usat r10, #8, r10
    usat r11, #8, r11
    strb r6, [r2], r3
    strb r7, [r2], r3
    strb r10, [r2], r3
    strb r11, [r2], r3
    bne 2b
    pop {r0, r4-r11, pc}
    .thumb
