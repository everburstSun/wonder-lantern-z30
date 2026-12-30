/* SPDX-License-Identifier: GPL-2.0-or-later
 * Copyright (c) 2026 everburstSun
 * https://github.com/WonderLantern/wonder-lantern-z30
 *
 * Runs a bare A64 program in Unicorn and estimates its cycles on one Cortex-A53, the core of Nikon's EXPEED 7:
 *   a53run ELF [TABLE] [mhz=800 dram=130 bw=2000 l2=1024 l2lat=13 quad=1 tbl=2]
 * The pipeline is GCC's cortex-a53.md (two issue slots, two 64-bit vector pipes, one load / store unit) replayed for
 * every executed instruction. Caches: 32 KB L1, 4 ways, L2 of 16 ways, a stream prefetcher. No EXPEED 7 body was
 * measured: clock, L2 and DRAM figures are parameters. TABLE comes from decode64.py; without it nothing is timed.
 * dram: latency in ns; bw: MB/s of one core reading; quad=0: a 128-bit load goes out like a 64-bit one. */
#include <unicorn/unicorn.h>
#include <fcntl.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>
typedef uint64_t u64; typedef uint32_t u32; typedef uint8_t u8;
#define BASE 0xC1000000u
#define SIZE (112u << 20)
#define MARK 0xC8FF0000u
#define STOP 0xC8FE0000u
#define CHECK(x) do { uc_err e_ = (x); if (e_) { fprintf(stderr, "%s: %s\n", #x, uc_strerror(e_)); exit(1); } } while (0)

enum { OTHER, SHIFT, SHIFTR, ALU, ALUSH, MUL, DIV, BR, LD1, LD2, LD3, ST1, ST3, VLD, VLDQ, VST, VSTQ, V, VQ, VM, VMQ, FMAC, FDIV, FDIVD, R2F, CVT, F2R };
struct rec { u64 src, addr, shifted, acc, dst, wb; u8 cls, size, flags, x[5]; };
static struct rec *tab; static u32 tab_base, tab_n;
static double P_mhz = 800, P_dram = 130, P_bw = 2000; static int P_l2 = 1024, P_l2lat = 13, P_quad = 1, P_tbl = 2;

/* ---- issue: what each of the next 64 cycles has left ---- */
static struct cyc { u64 at; u8 s0, s1, agen, load, store, br, idiv, imul, haz, alu, mul, div; } ring[64];
static struct cyc *cy(u64 t) { struct cyc *c = &ring[t & 63]; if (c->at != t) { memset(c, 0, sizeof *c); c->at = t; } return c; }
static u64 now, insns, s_dep, s_mem, dual, l1miss, l2miss, brmiss, last_t = ~0ull;
static struct { u64 t, miss; u8 cls, wb; } reg[65];

static int lat(int p, int c, int role)                /* role: 0 data, 1 shifted operand, 2 address, 3 accumulator */
{
    const int alu = c == ALU, sh = c == SHIFT || c == SHIFTR || c == ALUSH, st = (c == ST1 || c == ST3) && !role;
    switch (p) {
    case SHIFT: case SHIFTR: return alu || st || c == BR || c == R2F ? 0 : sh ? 1 : 2;
    case ALU: case ALUSH: return st || c == BR || c == R2F ? 0 : alu ? 1 : c == ALUSH && role != 1 ? 1 : sh || c == CVT ? 2 : 3;
    case MUL: return c == MUL && role == 3 ? 1 : st || c == R2F ? 1 : alu ? 2 : sh || c == CVT ? 3 : 4;
    case DIV: return 8;
    case LD1: return st || c == R2F ? 1 : alu ? 2 : sh || c == CVT || role == 2 ? 3 : 4;
    case LD2: return st || c == R2F ? 1 : alu || c == CVT ? 3 : 4;
    case LD3: return st ? 1 : 6;
    case VLD: return c == FMAC && role == 3 ? 1 : 3;
    case VLDQ: return c == FMAC && role == 3 ? 1 : 4;
    case FMAC: return c == FMAC && role == 3 ? 4 : 8;
    case FDIV: return 14; case FDIVD: return 29;
    case R2F: return c == FMAC && role == 3 ? 1 : 2;
    case F2R: return 5;
    case V: case VQ: case VM: case VMQ: case CVT: return c == FMAC && role == 3 ? 1 : 4;
    }
    return 1;
}
static u64 need(u64 mask, int c, int role, u64 t, u64 *mem)
{
    for (; mask; mask &= mask - 1) {
        int i = __builtin_ctzll(mask); u64 a = reg[i].wb ? reg[i].t + 1 : reg[i].t + lat(reg[i].cls, c, role), b = a + reg[i].miss;
        if (b > t) { t = b; *mem = reg[i].miss ? b - a : 0; }
    }
    return t;
}
/* Can it go out in cycle t? Takes the units if so. */
static int fits(const struct rec *r, u64 t, int take)
{
    const int c = r->cls; struct cyc *a = cy(t), *b = cy(t + 1);
    const int single = c == OTHER || c == LD2 || c == LD3 || (c == VLDQ && P_quad), first = c == VQ || c == VMQ || c == DIV || c == FDIV || c == FDIVD, mem = c >= LD1 && c <= VSTQ;
    if (single ? a->s0 || a->s1 : first ? a->s0 : a->s0 && a->s1) return 0;
    if (mem && a->agen) return 0;
    if ((c == SHIFTR && a->haz) || (c == MUL && a->imul) || (c == BR && a->br) || (c == DIV && b->idiv)) return 0;
    int n = 0, isld = c == LD1 || c == LD2 || c == LD3 || c == VLD || c == VLDQ;
    if (mem) {
        n = c == LD2 || c == LD3 || c == VSTQ || c == ST3 || c == VLDQ ? 2 : 1; if (r->size > 16) n = (r->size + 7) / 8;
        for (int i = 1; i <= n; i++) { struct cyc *x = cy(t + i); if (isld ? x->load : x->store) return 0; if (i < n && x->s0) return 0; }
    }
    if ((c == V || c == R2F || c == CVT || c == F2R) && b->alu > 1) return 0;
    if (c == VQ && b->alu) return 0;
    if ((c == VM || c == FMAC || c == FDIV || c == FDIVD) && b->mul > 1) return 0;
    if (c == VMQ && b->mul) return 0;
    if ((c == FDIV || c == FDIVD) && cy(t + 2)->div) return 0;
    if (!take) return 1;
    if (single) a->s0 = a->s1 = 1; else if (!a->s0) a->s0 = 1; else a->s1 = 1;
    if (mem) {
        a->agen = 1; for (int i = 1; i <= n; i++) { struct cyc *x = cy(t + i); if (isld) x->load = 1; else x->store = 1; if (i < n && !(c == VLDQ && !P_quad)) x->s0 = 1; }
    }
    if (c == SHIFTR) a->haz = 1;
    if (c == MUL) a->imul = 1;
    if (c == BR) a->br = 1;
    if (c == DIV) b->idiv = cy(t + 2)->idiv = 1;
    if (c == V || c == R2F || c == CVT || c == F2R) b->alu++;
    if (c == VQ) { b->alu = 2; if (r->size > 1) for (int i = 1; i < P_tbl; i++) { cy(t + i)->s0 = 1; cy(t + 1 + i)->alu = 2; } }
    if (c == VM || c == FMAC) b->mul++;
    if (c == VMQ || c == FDIV || c == FDIVD) b->mul = 2;
    if (c == FDIV || c == FDIVD) for (int i = 2; i < 5; i++) cy(t + i)->div = 1;
    return 1;
}

/* ---- memory ---- */
static u32 l1[128][4], l2[4096][16]; static u64 l1at[128][4]; static u32 lfsr = 0xACE1u, l2sets;
static u32 rnd(void) { lfsr = (lfsr >> 1) ^ (-(lfsr & 1u) & 0xB400u); return lfsr; }
static struct { u32 next; u64 at; int run; } stream[8]; static int streamp; static u64 bus, fills[3];
static int in_l2(u32 line, int put) { u32 s = line & (l2sets - 1); for (int w = 0; w < 16; w++) if (l2[s][w] == line) return 1; if (put) l2[s][rnd() & 15] = line; return 0; }
static u64 from_below(u32 line, u64 t, int ahead)              /* when a line arrives in L1 */
{
    const double per = 64 * P_mhz / P_bw;
    if (in_l2(line, 1)) return t + (ahead ? 8 : P_l2lat);
    l2miss++; u64 go = bus > t ? bus : t; bus = go + (u64)per; return go + (ahead ? (u64)per : (u64)(P_dram * P_mhz / 1000));
}
static int l1way(u32 line) { for (int w = 0; w < 4; w++) if (l1[line & 127][w] == line) return w; return -1; }
static void l1put(u32 line, u64 at) { int s = line & 127, w = -1; for (int i = 0; i < 4; i++) if (!l1[s][i]) { w = i; break; } if (w < 0) w = rnd() & 3; l1[s][w] = line; l1at[s][w] = at; }
static u64 reach(u32 line, u64 t)
{
    int w = l1way(line), hit = -1; u64 at = t;
    for (int i = 0; i < 8; i++) if (stream[i].next && line + 1 >= stream[i].next - 1 && line <= stream[i].next + 1 && line + 2 >= stream[i].next) hit = i;
    if (w >= 0) at = l1at[line & 127][w] > t ? l1at[line & 127][w] : t;
    else {
        l1miss++; int f = 0; for (int i = 1; i < 3; i++) if (fills[i] < fills[f]) f = i;
        u64 go = fills[f] > t ? fills[f] : t; at = from_below(line, go, 0); fills[f] = at; l1put(line, at);
    }
    if (hit < 0) { if (w < 0) { stream[streamp].next = line + 1; stream[streamp].run = 1; streamp = (streamp + 1) & 7; } }
    else if (line >= stream[hit].next) {                          /* the stream moved on: fetch up to 3 lines ahead */
        stream[hit].next = line + 1;
        if (++stream[hit].run >= 3) for (u32 l = line + 1; l <= line + 3; l++) if (l1way(l) < 0) l1put(l, from_below(l, t, 1));
    }
    return at;
}
static struct { u32 a, n; int st; } mem[24]; static int nmem; static struct rec *prev; static u32 prev_pc; static u8 bht[4096];
static u64 store_end;

static void retire(u32 next)
{
    struct rec *r = prev; if (!r) return;
    u64 stall = 0, t = now, miss = 0; insns++;
    u64 t1 = need(r->src & ~r->shifted & ~r->acc, r->cls, 0, t, &stall); t1 = need(r->shifted, r->cls, 1, t1, &stall); t1 = need(r->acc, r->cls, 3, t1, &stall); t1 = need(r->addr, r->cls, 2, t1, &stall);
    if (r->flags & 1) { u64 f = reg[64].t + lat(reg[64].cls, r->cls, 0); if (f > t1) t1 = f; }
    s_mem += stall < t1 - t ? stall : t1 - t; s_dep += t1 - t - (stall < t1 - t ? stall : t1 - t); t = t1;
    while (!fits(r, t, 0)) t++;
    if (nmem) {
        u32 lo = ~0u, hi = 0; for (int i = 0; i < nmem; i++) { if (mem[i].a < lo) lo = mem[i].a; if (mem[i].a + mem[i].n > hi) hi = mem[i].a + mem[i].n; }
        u64 at = t; for (u32 l = lo >> 6; l <= (hi - 1) >> 6; l++) { u64 x = reach(l, t); if (x > at) at = x; }
        if (mem[0].st) { if (at > t) { if (store_end > t + 64) { s_mem += store_end - 64 - t; t = store_end - 64; while (!fits(r, t, 0)) t++; } store_end = at > store_end ? at : store_end; } }     /* store buffer */
        else miss = at - t;
    }
    fits(r, t, 1); if (t == last_t) dual++; last_t = now = t;
    for (u64 m = r->dst; m; m &= m - 1) { int i = __builtin_ctzll(m); reg[i].t = t; reg[i].miss = miss; reg[i].cls = r->cls; reg[i].wb = 0; }
    for (u64 m = r->wb; m; m &= m - 1) { int i = __builtin_ctzll(m); reg[i].t = t; reg[i].miss = 0; reg[i].cls = ALU; reg[i].wb = 1; }
    if (r->flags & 2) { reg[64].t = t; reg[64].cls = r->cls; }
    if (r->cls == BR) {
        int taken = next != prev_pc + 4, cond = r->flags & 1 || r->src; u8 *b = &bht[prev_pc >> 2 & 4095];
        if (cond && (*b >= 2) != taken) { brmiss++; now = t + 8; } else if (taken) now = t + 1;
        if (taken) { if (*b < 3) ++*b; } else if (*b) --*b;
    }
}

static u64 m_now, m_ins, m_dep, m_mem, m_dual, m_br, m_l1, m_l2; static u32 mark_id; static int mark_hit;
static void section(u32 id)
{
    printf("MARK %u cycles %" PRIu64 " insns %" PRIu64 " mem %" PRIu64 " dep %" PRIu64 " dual %" PRIu64 " bmiss %" PRIu64 " l1miss %" PRIu64 " l2miss %" PRIu64 "\n", id, now - m_now, insns - m_ins, s_mem - m_mem, s_dep - m_dep, dual - m_dual, brmiss - m_br, l1miss - m_l1, l2miss - m_l2);
    m_now = now; m_ins = insns; m_mem = s_mem; m_dep = s_dep; m_dual = dual; m_br = brmiss; m_l1 = l1miss; m_l2 = l2miss;
}
static void on_code(uc_engine *uc, uint64_t pc, uint32_t size, void *ud)
{
    retire((u32)pc); if (mark_hit) { mark_hit = 0; section(mark_id); }
    u32 i = ((u32)pc - tab_base) >> 2; prev = i < tab_n ? &tab[i] : 0; prev_pc = (u32)pc; nmem = 0;
}
static void on_mem(uc_engine *uc, uc_mem_type type, uint64_t a, int n, int64_t v, void *ud)
{
    if ((u32)a == MARK) { mark_hit = 1; mark_id = (u32)v; return; }
    if (nmem < 24) { mem[nmem].a = (u32)a; mem[nmem].n = n; mem[nmem++].st = type == UC_MEM_WRITE; }
}

/* ---- semihosting (svc) on the files of the current directory ---- */
static u8 *ram;
static void on_svc(uc_engine *uc, uint32_t no, void *ud)
{
    u64 op = 0, arg = 0, r = 0; uc_reg_read(uc, UC_ARM64_REG_X0, &op); uc_reg_read(uc, UC_ARM64_REG_X1, &arg); u64 a[3]; memcpy(a, ram + (arg - BASE), sizeof a);
    switch ((u32)op) {
    case 1: r = open((char *)ram + (a[0] - BASE), a[1] >= 4 ? O_RDWR | O_CREAT | O_TRUNC : O_RDONLY, 0644); break;
    case 2: r = close((int)a[0]); break;
    case 4: fputs((char *)ram + (arg - BASE), stdout); break;
    case 5: r = a[2] - write((int)a[0], ram + (a[1] - BASE), a[2]); break;
    case 6: r = a[2] - read((int)a[0], ram + (a[1] - BASE), a[2]); break;
    case 12: { struct stat s; r = fstat((int)a[0], &s) ? -1 : s.st_size; break; }
    }
    uc_reg_write(uc, UC_ARM64_REG_X0, &r);
}

int main(int argc, char **argv)
{
    const char *table = 0; struct { const char *n; double *d; int *i; } par[] = {{"mhz", &P_mhz, 0}, {"dram", &P_dram, 0}, {"bw", &P_bw, 0}, {"l2", 0, &P_l2}, {"l2lat", 0, &P_l2lat}, {"quad", 0, &P_quad}, {"tbl", 0, &P_tbl}};
    for (int i = 2; i < argc; i++) {
        char *e = strchr(argv[i], '='); if (!e) { table = argv[i]; continue; }
        *e = 0; for (unsigned k = 0; k < sizeof par / sizeof *par; k++) if (!strcmp(par[k].n, argv[i])) { if (par[k].d) *par[k].d = atof(e + 1); else *par[k].i = atoi(e + 1); }
    }
    l2sets = P_l2; if (l2sets & (l2sets - 1) || l2sets > 4096) return fprintf(stderr, "l2: a power of two up to 4096 KB\n"), 1;
    ram = calloc(1, SIZE); int f = open(argv[1], O_RDONLY); struct stat st; if (f < 0 || fstat(f, &st)) return perror(argv[1]), 1;
    u8 *elf = malloc(st.st_size); if (read(f, elf, st.st_size) != st.st_size) return 1;
    u64 phoff = *(u64 *)(elf + 32), entry = *(u64 *)(elf + 24); int phn = *(uint16_t *)(elf + 56);
    for (int i = 0; i < phn; i++) { u8 *p = elf + phoff + 56 * i; if (*(u32 *)p == 1) memcpy(ram + (*(u64 *)(p + 16) - BASE), elf + *(u64 *)(p + 8), *(u64 *)(p + 32)); }
    uc_engine *uc; uc_hook h[3]; CHECK(uc_open(UC_ARCH_ARM64, UC_MODE_ARM, &uc)); CHECK(uc_ctl_set_cpu_model(uc, UC_CPU_ARM64_A53));
    CHECK(uc_mem_map_ptr(uc, BASE, SIZE, UC_PROT_ALL, ram)); CHECK(uc_mem_map(uc, STOP, 0x20000, UC_PROT_ALL));
    u64 v = 0; CHECK(uc_reg_read(uc, UC_ARM64_REG_CPACR_EL1, &v)); v |= 3u << 20; CHECK(uc_reg_write(uc, UC_ARM64_REG_CPACR_EL1, &v));
    v = BASE + SIZE - 4096; CHECK(uc_reg_write(uc, UC_ARM64_REG_SP, &v)); v = STOP; CHECK(uc_reg_write(uc, UC_ARM64_REG_LR, &v));
    CHECK(uc_hook_add(uc, &h[0], UC_HOOK_INTR, (void *)on_svc, 0, 1, 0));
    if (table) {
        f = open(table, O_RDONLY); u32 head[2]; if (f < 0 || read(f, head, 8) != 8) return perror(table), 1;
        tab_base = head[0]; tab_n = head[1]; tab = malloc((size_t)tab_n * sizeof *tab); if (read(f, tab, (size_t)tab_n * sizeof *tab) != (ssize_t)(tab_n * sizeof *tab)) return 1;
        CHECK(uc_hook_add(uc, &h[1], UC_HOOK_CODE, (void *)on_code, 0, 1, 0)); CHECK(uc_hook_add(uc, &h[2], UC_HOOK_MEM_READ | UC_HOOK_MEM_WRITE, (void *)on_mem, 0, 1, 0));
    }
    uc_err e = uc_emu_start(uc, entry, STOP, 0, 0);
    if (e) { u64 pc; uc_reg_read(uc, UC_ARM64_REG_PC, &pc); fprintf(stderr, "stopped at %#" PRIx64 ": %s\n", pc, uc_strerror(e)); return 1; }
    if (table) printf("END mhz %g cycles %" PRIu64 " insns %" PRIu64 "\n", P_mhz, now, insns);
    return 0;
}
