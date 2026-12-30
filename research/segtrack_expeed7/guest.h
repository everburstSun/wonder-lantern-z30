/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 everburstSun */
#ifndef GUEST_H
#define GUEST_H
#include <stdint.h>
#include <stddef.h>
#ifdef __aarch64__
#define MARK_ADDR 0xC8FF0000u          /* a53run.c */
static inline long semi(long op, const void *arg) { register long a __asm__("x0") = op; register const void *b __asm__("x1") = arg; __asm__ volatile("svc #0" : "+r"(a) : "r"(b) : "memory"); return a; }
#else
#define MARK_ADDR 0xC7FF0000u          /* a7time.c */
extern int semi(int op, const void *arg);
#endif
extern uint8_t __heap[];
static inline void mark(uint32_t id) { *(volatile uint32_t *)MARK_ADDR = id; }
static inline void puts0(const char *s) { semi(4, s); }
static inline int file_open(const char *p, int mode) { int n = 0; while (p[n]) n++; uintptr_t a[3] = {(uintptr_t)p, (uintptr_t)mode, (uintptr_t)n}; return semi(1, a); }
static inline int file_read(int f, void *d, uint32_t n) { uintptr_t a[3] = {(uintptr_t)f, (uintptr_t)d, n}; return semi(6, a); }
static inline int file_write(int f, const void *d, uint32_t n) { uintptr_t a[3] = {(uintptr_t)f, (uintptr_t)d, n}; return semi(5, a); }
static inline uint32_t file_len(int f) { uintptr_t a[1] = {(uintptr_t)f}; return (uint32_t)semi(12, a); }
static inline void file_close(int f) { uintptr_t a[1] = {(uintptr_t)f}; semi(2, a); }
#endif
