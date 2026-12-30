/* SPDX-License-Identifier: GPL-2.0-or-later
 * Copyright (c) 2026 everburstSun
 * https://github.com/WonderLantern/wonder-lantern-z30
 *
 * QEMU TCG plugin: cycle estimate for the Z30's Cortex-A7 (r0p5, 400 MHz, 32 KB + 32 KB L1, no L2,
 * no NEON / VFP). QEMU itself has no notion of cycles; this replays every executed instruction
 * through an in-order, partly dual-issue pipeline and an L1 / DRAM model. The rules follow GCC's
 * cortex-a7.md; the numbers were set from the benchmark that ran on the camera (docs/bench.md on
 * the experimental branch). decode.py makes the table with each instruction's class and registers.
 *
 * Guest marks: a store to MARK_ADDR ends the running section and names it with the stored value.
 */
#include <glib.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <inttypes.h>
#include <qemu-plugin.h>
QEMU_PLUGIN_EXPORT int qemu_plugin_version = QEMU_PLUGIN_VERSION;

#define MARK_ADDR 0xC7FF0000u
enum { C_ALUI, C_ALU, C_ALUS, C_MUL, C_DIV, C_LD, C_ST, C_BR, C_OTHER, C_PLD };
struct rec { uint32_t addr; uint32_t src, early, dst; uint8_t size, cls, nreg, acc; };   /* masks: bit 16 = flags */
typedef uint64_t u64;

static struct rec *tab; static size_t ntab; static GHashTable *byaddr;
/* parameters */
static double P_fetch = 16.0 / 3;    /* instruction bytes a cycle: 4 independent 32-bit adds take 3 cycles */
static int P_miss = 133;             /* cycles a load miss adds to the first word */
static int P_beat = 4;               /* bytes a cycle after the first word */
static int P_wr = 2;                 /* bytes a cycle written to DRAM */
static int P_mispredict = 8, P_mul = 3, P_dual = 1;

static u64 cur, insns, last_issue, stall_mem, stall_ifetch, stall_dep, dual, bmiss, dmiss, dacc, smiss;
static double tokens; static u64 token_t;
static u64 rdy[17], rdye[17], rdya[17], rdym[17];   /* for the ALU, addresses and shifts, accumulators, multiplier inputs */
static int slot;                     /* the last instruction can take a younger partner */
static uint32_t slot_dst;
static struct rec *prev; static struct { uint32_t a; uint8_t n, st; } mem[64]; static int nmem;
static uint32_t mark_val; static int mark_hit;

/* ---- L1 ---- */
#define DSETS 128
#define DWAYS 4
static uint32_t dtag[DSETS][DWAYS]; static uint8_t dval[DSETS][DWAYS], ddirty[DSETS][DWAYS];
static uint32_t itag[512][2]; static uint8_t ival[512][2]; static uint32_t lfsr = 0xACE1u, ilast = ~0u;
static struct { uint32_t line, crit; u64 t; } fill[4]; static int fillp;
static u64 wb_free, sm_free; static uint32_t st_next; static int st_run;   /* store stream detector, bytes */

static int dfind(uint32_t line) { int s = line & (DSETS - 1); for (int w = 0; w < DWAYS; w++) if (dval[s][w] && dtag[s][w] == line) return w; return -1; }
static void dalloc(uint32_t line, int dirty)
{
    int s = line & (DSETS - 1), w = -1;
    for (int i = 0; i < DWAYS; i++) if (!dval[s][i]) { w = i; break; }
    if (w < 0) { lfsr = (lfsr >> 1) ^ (-(lfsr & 1u) & 0xB400u); w = lfsr & 3; }    /* pseudo-random replacement */
    if (dval[s][w] && ddirty[s][w]) { if (wb_free < cur) wb_free = cur; wb_free += 64 / P_wr; }
    dval[s][w] = 1; dtag[s][w] = line; ddirty[s][w] = dirty;
}
static u64 wait_fill(uint32_t a, u64 t)            /* word of a line that is still arriving */
{
    uint32_t line = a >> 6;
    for (int i = 0; i < 4; i++) if (fill[i].line == line && fill[i].t + 64 / P_beat > t) {
        u64 at = fill[i].t + ((a - fill[i].crit) & 63) / P_beat;
        if (at > t) return at;
    }
    return t;
}
/* Time the data of a load is there, given its issue time (hit: issue). */
static u64 load(uint32_t a, int n, u64 t)
{
    u64 end = t; uint32_t l0 = a >> 6, l1 = (a + n - 1) >> 6;
    for (uint32_t l = l0; l <= l1; l++) {
        uint32_t at = l == l0 ? a : l << 6;
        dacc++;
        if (dfind(l) < 0) {
            dmiss++;
            u64 go = end > sm_free ? end : (end + 0);
            u64 have = go + P_miss;
            dalloc(l, 0);
            fill[fillp].line = l; fill[fillp].crit = at & ~3u; fill[fillp].t = have; fillp = (fillp + 1) & 3;
            end = have;
            uint32_t lastw = (l == l1 ? a + n - 1 : (l << 6) + 63);
            u64 w = wait_fill(lastw & ~3u, end); if (w > end) end = w;
        } else {
            uint32_t lastw = (l == l1 ? a + n - 1 : (l << 6) + 63);
            u64 w = wait_fill(at & ~3u, end); if (w > end) end = w;
            w = wait_fill(lastw & ~3u, end); if (w > end) end = w;
        }
    }
    return end;
}
/* Time the pipeline can go on after a store. */
static u64 store(uint32_t a, int n, u64 t)
{
    u64 end = t; uint32_t l0 = a >> 6, l1 = (a + n - 1) >> 6;
    if (a == st_next) st_run += n; else st_run = n;
    st_next = a + n;
    for (uint32_t l = l0; l <= l1; l++) {
        int w = dfind(l); dacc++;
        uint32_t lo = l == l0 ? a : l << 6, hi = l == l1 ? a + n : (l + 1) << 6;
        if (w >= 0) { ddirty[l & (DSETS - 1)][w] = 1; continue; }
        smiss++;
        if (st_run >= 256) {                                   /* streaming: written past the cache */
            if (wb_free < end) wb_free = end;
            wb_free += (hi - lo) / P_wr;
            if (wb_free > end + 64) end = wb_free - 64;
        } else {                                               /* write-allocate, one fill in flight */
            if (sm_free > end) end = sm_free;
            sm_free = end + P_miss + 64 / P_beat;
            dalloc(l, 1);
        }
    }
    return end;
}

static uint8_t bht[4096];
static void retire(uint32_t next_addr)
{
    struct rec *r = prev; if (!r) return;
    insns++;
    u64 t = cur;
    uint32_t il = r->addr >> 5;
    if (il != ilast) {
        ilast = il; int s = il & 511;
        if (!(ival[s][0] && itag[s][0] == il) && !(ival[s][1] && itag[s][1] == il)) {
            lfsr = (lfsr >> 1) ^ (-(lfsr & 1u) & 0xB400u); int w = !ival[s][0] ? 0 : !ival[s][1] ? 1 : lfsr & 1;
            ival[s][w] = 1; itag[s][w] = il; t += P_miss; stall_ifetch += P_miss; slot = 0; tokens = 8;
        }
    }
    /* fetch supply */
    u64 now = slot ? last_issue : t;
    if (now > token_t) { tokens += P_fetch * (now - token_t); if (tokens > 16) tokens = 16; token_t = now; }
    /* operands */
    u64 need = 0;
    for (uint32_t m = r->src, i; m; m &= m - 1) { i = __builtin_ctz(m); u64 at = r->cls == C_MUL ? rdym[i] : rdy[i]; if (at > need) need = at; }
    for (uint32_t m = r->early, i; m; m &= m - 1) { i = __builtin_ctz(m); if (rdye[i] > need) need = rdye[i]; }
    if (r->acc < 16 && rdya[r->acc] > need) need = rdya[r->acc];
    int young = r->cls == C_ALUI || r->cls == C_BR;
    uint32_t uses = r->src | r->early | r->dst; if (r->cls == C_BR) uses &= ~(1u << 16);
    u64 issue;
    if (P_dual && slot && young && need <= last_issue && !(uses & slot_dst & 0x1FFFF) && tokens >= r->size && t == cur) {
        issue = last_issue; slot = 0; dual++;
        tokens -= r->size;
    } else {
        issue = t;
        if (need > issue) { stall_dep += need - issue; issue = need; }
        if (issue > token_t) { tokens += P_fetch * (issue - token_t); if (tokens > 16) tokens = 16; token_t = issue; }
        while (tokens < r->size) { issue++; tokens += P_fetch; token_t = issue; stall_ifetch++; }
        tokens -= r->size;
        slot = r->cls == C_ALUI || r->cls == C_ALU || r->cls == C_ALUS || r->cls == C_BR ||
               ((r->cls == C_LD || r->cls == C_ST) && r->nreg <= 1);
        slot_dst = r->dst;
        cur = issue + 1;
        last_issue = issue;
    }
    int lat = 1, occ = 1;
    switch (r->cls) {
    case C_MUL: lat = P_mul - 1; break;
    case C_DIV: lat = occ = 8; break;
    case C_LD: case C_ST: case C_PLD: {
        occ = r->nreg > 2 ? (r->nreg + 1) / 2 : 1;
        u64 done = issue;
        if (nmem) {
            /* one span per instruction (ldm / ldrd come in as several accesses) */
            uint32_t lo = mem[0].a, hi = mem[0].a + mem[0].n;
            for (int i = 1; i < nmem; i++) { if (mem[i].a < lo) lo = mem[i].a; if (mem[i].a + mem[i].n > hi) hi = mem[i].a + mem[i].n; }
            if (nmem == 1 && (lo & (mem[0].n - 1))) occ++;                       /* unaligned */
            done = r->cls == C_ST ? store(lo, hi - lo, issue) : load(lo, hi - lo, issue);
        }
        if (done > issue) { stall_mem += done - issue; slot = 0; }
        lat = 2 + (occ - 1) + (int)(done - issue);
        occ += (int)(done - issue);
        break; }
    }
    if (issue + occ > cur) cur = issue + occ;
    for (uint32_t m = r->dst, i; m; m &= m - 1) {
        i = __builtin_ctz(m);
        rdy[i] = issue + lat; rdye[i] = issue + lat + 1; rdym[i] = issue + lat + (r->cls == C_MUL);
        rdya[i] = r->cls == C_MUL ? issue + 1 : issue + lat;
        if (i == 16) rdy[i] = rdye[i] = rdym[i] = issue + 1;
    }
    if ((r->cls == C_LD || r->cls == C_ST) && r->early & r->dst) {                /* base write-back: like an ALU result */
        uint32_t wb = r->early & r->dst;
        if (r->cls == C_ST || __builtin_popcount(r->dst & 0xFFFF) > r->nreg)
            for (uint32_t m = wb, i; m; m &= m - 1) { i = __builtin_ctz(m); rdy[i] = issue + 1; rdye[i] = issue + 2; rdya[i] = rdym[i] = issue + 1; }
    }
    if (r->cls == C_BR || (r->dst & 0x8000)) {
        int taken = next_addr != r->addr + r->size;
        uint8_t *b = &bht[(r->addr >> 1) & 4095]; int guess = r->src & 0x10000 ? *b >= 2 : 1;
        if (r->cls == C_BR && guess != taken) { bmiss++; cur += P_mispredict; slot = 0; tokens = 8; token_t = cur; }
        if (taken) { if (*b < 3) (*b)++; } else if (*b) (*b)--;
    }
}

static u64 s_cur, s_ins, s_mem, s_dep, s_if, s_dual, s_bm, s_dm, s_sm;
static void section(uint32_t id)
{
    char b[256];
    snprintf(b, sizeof b, "MARK %u cycles %" PRIu64 " insns %" PRIu64 " mem %" PRIu64 " dep %" PRIu64 " fetch %" PRIu64
             " dual %" PRIu64 " bmiss %" PRIu64 " ldmiss %" PRIu64 " stmiss %" PRIu64 "\n", id, cur - s_cur, insns - s_ins, stall_mem - s_mem,
             stall_dep - s_dep, stall_ifetch - s_if, dual - s_dual, bmiss - s_bm, dmiss - s_dm, smiss - s_sm);
    qemu_plugin_outs(b);
    s_cur = cur; s_ins = insns; s_mem = stall_mem; s_dep = stall_dep; s_if = stall_ifetch; s_dual = dual; s_bm = bmiss; s_dm = dmiss; s_sm = smiss;
}

static void on_insn(unsigned int cpu, void *ud)
{
    struct rec *r = ud;
    retire(r->addr);
    if (mark_hit) { mark_hit = 0; section(mark_val); }
    prev = r; nmem = 0;
}
static void on_mem(unsigned int cpu, qemu_plugin_meminfo_t info, uint64_t va, void *ud)
{
    int st = qemu_plugin_mem_is_store(info), n = 1 << qemu_plugin_mem_size_shift(info);
    if ((uint32_t)va == MARK_ADDR) {
        if (st) { mark_hit = 1; mark_val = (uint32_t)qemu_plugin_mem_get_value(info).data.u32; }
        return;
    }
    if (nmem < 64) { mem[nmem].a = va; mem[nmem].n = n; mem[nmem++].st = st; }
}
static uint64_t unknown;
static void on_tb(qemu_plugin_id_t id, struct qemu_plugin_tb *tb)
{
    size_t n = qemu_plugin_tb_n_insns(tb);
    for (size_t i = 0; i < n; i++) {
        struct qemu_plugin_insn *in = qemu_plugin_tb_get_insn(tb, i);
        uint32_t va = qemu_plugin_insn_vaddr(in);
        struct rec *r = g_hash_table_lookup(byaddr, GUINT_TO_POINTER(va));
        if (!r) {
            r = g_new0(struct rec, 1); r->addr = va; r->size = qemu_plugin_insn_size(in); r->cls = C_OTHER; r->acc = 255;
            g_hash_table_insert(byaddr, GUINT_TO_POINTER(va), r); unknown++;
        }
        qemu_plugin_register_vcpu_insn_exec_cb(in, on_insn, QEMU_PLUGIN_CB_NO_REGS, r);
        qemu_plugin_register_vcpu_mem_cb(in, on_mem, QEMU_PLUGIN_CB_NO_REGS, QEMU_PLUGIN_MEM_RW, r);
    }
}
static void at_exit(qemu_plugin_id_t id, void *p)
{
    char b[96]; retire(0); section(0xFFFF);
    snprintf(b, sizeof b, "END cycles %" PRIu64 " insns %" PRIu64 " undecoded %" PRIu64 "\n", cur, insns, unknown); qemu_plugin_outs(b);
}
QEMU_PLUGIN_EXPORT int qemu_plugin_install(qemu_plugin_id_t id, const qemu_info_t *info, int argc, char **argv)
{
    const char *path = NULL;
    for (int i = 0; i < argc; i++) {
        char **kv = g_strsplit(argv[i], "=", 2);
        if (!strcmp(kv[0], "table")) path = g_strdup(kv[1]);
        else if (!strcmp(kv[0], "fetch")) P_fetch = atof(kv[1]);
        else if (!strcmp(kv[0], "miss")) P_miss = atoi(kv[1]);
        else if (!strcmp(kv[0], "dual")) P_dual = atoi(kv[1]);
        else if (!strcmp(kv[0], "mul")) P_mul = atoi(kv[1]);
        g_strfreev(kv);
    }
    gsize len; char *data;
    if (!path || !g_file_get_contents(path, &data, &len, NULL)) { fprintf(stderr, "a7time: table=FILE needed\n"); return -1; }
    tab = (struct rec *)data; ntab = len / sizeof *tab; byaddr = g_hash_table_new(g_direct_hash, g_direct_equal);
    for (size_t i = 0; i < ntab; i++) g_hash_table_insert(byaddr, GUINT_TO_POINTER(tab[i].addr), &tab[i]);
    qemu_plugin_register_vcpu_tb_trans_cb(id, on_tb);
    qemu_plugin_register_atexit_cb(id, at_exit, NULL);
    return 0;
}
