/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 everburstSun
 * Bare start on the nikon-z30 machine: identity map with the caches on (1 MiB sections, like the
 * stock page table), stack, bss, main, then exit over semihosting. */
    .syntax unified
    .arch armv7-a
    .arm
    .section .text.start
    .global _start
_start:
    ldr sp, =__stack_top
    ldr r0, =__page_table
    mov r1, #0
    ldr r2, =0x00000C02         /* strongly ordered, full access */
    ldr r3, =0x00001C0E         /* normal, write-back write-allocate (TEX=1 C=1 B=1) */
1:  lsl r4, r1, #20
    cmp r1, #0xC10
    orrlo r4, r4, r2
    orrhs r4, r4, r3
    str r4, [r0, r1, lsl #2]
    add r1, r1, #1
    cmp r1, #4096
    blo 1b
    mcr p15, 0, r0, c2, c0, 0
    mov r1, #0
    mcr p15, 0, r1, c2, c0, 2
    mvn r1, #0
    mcr p15, 0, r1, c3, c0, 0
    mcr p15, 0, r1, c8, c7, 0
    dsb
    isb
    mrc p15, 0, r1, c1, c0, 0
    ldr r2, =0x1805
    orr r1, r1, r2
    bic r1, r1, #2
    mcr p15, 0, r1, c1, c0, 0
    isb
    ldr r0, =__bss_start
    ldr r1, =__bss_end
    mov r2, #0
2:  cmp r0, r1
    strlo r2, [r0], #4
    blo 2b
    blx main
    ldr r1, =0x20026
    mov r0, #0x18
    svc 0x123456
3:  b 3b
    .global semi
    .type semi, %function
semi:
    svc 0x123456
    bx lr
    .global memset
    .type memset, %function
memset:
    mov r12, r0
1:  subs r2, r2, #1
    strbhs r1, [r12], #1
    bhi 1b
    bx lr
    .global memcpy
    .type memcpy, %function
memcpy:
    mov r12, r0
1:  subs r2, r2, #1
    ldrbhs r3, [r1], #1
    strbhs r3, [r12], #1
    bhi 1b
    bx lr
