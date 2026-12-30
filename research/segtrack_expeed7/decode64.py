# SPDX-License-Identifier: MIT
# Copyright (c) 2026 everburstSun
# https://github.com/WonderLantern/wonder-lantern-z30
"""Pipeline class and registers of every A64 instruction in an ELF, for a53run: decode64.py ELF OUT

The classes are those of GCC's cortex-a53.md; what matters is the width of a vector operation, because the core has
two 64-bit vector pipes and a 128-bit operation takes both."""
import re, struct, sys
from capstone import Cs, CS_ARCH_ARM64, CS_MODE_ARM
from capstone import arm64_const as ac

CLASSES = 'OTHER SHIFT SHIFTR ALU ALUSH MUL DIV BR LD1 LD2 LD3 ST1 ST3 VLD VLDQ VST VSTQ V VQ VM VMQ FMAC FDIV FDIVD R2F CVT F2R'.split()
C = {n: i for i, n in enumerate(CLASSES)}
WIDE = {getattr(ac, 'ARM64_VAS_' + v) for v in ('16B', '8H', '4S', '2D', '1Q') if hasattr(ac, 'ARM64_VAS_' + v)}
VMUL = re.compile(r'^(s|u|sq|sqd|sqrd|p)?m(ul|la|ls)|^sqr?d?mul|^sqrdml|^sqdml|^[su]ml[as]l|^[su]mull')

def number(md, r):
    n = md.reg_name(r) or ''
    if n in ('sp', 'wsp'): return 31
    if n in ('fp', 'x29', 'w29'): return 29
    if n in ('lr', 'x30', 'w30'): return 30
    if n == 'nzcv': return 64
    m = re.match(r'^([xwbhsdqv])(\d+)$', n); return None if not m else int(m[2]) + (0 if m[1] in 'xw' else 32)

def record(md, i):
    m, ops = i.mnemonic, i.operands; num = lambda r: number(md, r); rd, wr = i.regs_access()
    src, dst = {num(r) for r in rd} - {None}, {num(r) for r in wr} - {None}; addr, shifted, acc, wb = set(), set(), set(), set()
    regs = [num(o.reg) for o in ops if o.type == ac.ARM64_OP_REG]; vec = [r for r in regs if r is not None and 32 <= r < 64]; gp = [r for r in regs if r is not None and r < 32]
    quad = any(o.type == ac.ARM64_OP_REG and (o.vas in WIDE or md.reg_name(o.reg)[0] == 'q') for o in ops); size = 0; name = [md.reg_name(o.reg)[0] for o in ops if o.type == ac.ARM64_OP_REG]
    if m.startswith(('ld', 'st', 'prf')) and any(o.type == ac.ARM64_OP_MEM for o in ops):
        for o in ops:
            if o.type == ac.ARM64_OP_MEM: addr |= {num(o.mem.base), num(o.mem.index)} - {None}
        if i.writeback or m.startswith(('ld1', 'ld2', 'ld3', 'ld4', 'st1', 'st2', 'st3', 'st4')) and ops[-1].type != ac.ARM64_OP_MEM: wb = {num(o.mem.base) for o in ops if o.type == ac.ARM64_OP_MEM}
        load = m.startswith('ld')
        if m.startswith('prf'): c = 'LD1'
        elif vec:
            lane = any(o.type == ac.ARM64_OP_REG and o.vector_index >= 0 for o in ops) or m == 'ld1r'
            size = 8 if lane else sum(16 if (o.vas in WIDE or md.reg_name(o.reg)[0] == 'q') else 8 for o in ops if o.type == ac.ARM64_OP_REG and num(o.reg) is not None and num(o.reg) >= 32)
            c = ('VLD' if size <= 8 else 'VLDQ') if load else ('VST' if size <= 8 else 'VSTQ')
        else:
            pair = m in ('ldp', 'stp', 'ldnp', 'stnp'); wide = name and name[0] == 'x' and not m.endswith(('b', 'h', 'sw'))
            size = (8 if wide else 4) * (2 if pair else 1); c = ('LD1' if size <= 4 else 'LD2' if size == 8 else 'LD3') if load else ('ST1' if size <= 8 else 'ST3')
        src = {64} & src if load else src - addr | {r for r in regs[:-1] if r in addr and r is not None and False}
        if load and vec and any(o.type == ac.ARM64_OP_REG and o.vector_index >= 0 for o in ops): src |= set(vec)
        dst -= wb
    elif m.startswith(('b.', 'cb', 'tb')) and m not in ('tbl', 'tbx') or m in ('b', 'bl', 'br', 'blr', 'ret'): c = 'BR'
    elif vec:
        sizes = 'd' in name
        if m in ('dup', 'ins', 'fmov', 'mov') and gp and vec[0] == regs[0]: c = 'R2F' if m == 'fmov' else 'CVT'
        elif m in ('scvtf', 'ucvtf') and gp: c = 'CVT'
        elif gp and regs[0] in gp: c = 'F2R'
        elif m in ('fdiv', 'fsqrt'): c = 'FDIVD' if sizes else 'FDIV'
        elif m in ('fmadd', 'fmsub', 'fnmadd', 'fnmsub', 'fmla', 'fmls'): c = 'FMAC'; acc = {regs[3]} if len(regs) > 3 else {regs[0]}
        elif m in ('fmul', 'fnmul') or VMUL.match(m): c = 'VMQ' if quad else 'VM'
        else: c = 'VQ' if quad else 'V'
        if m in ('tbl', 'tbx'): size = len(vec) - 2
    elif m in ('madd', 'msub', 'mul', 'mneg', 'smull', 'umull', 'smaddl', 'umaddl', 'smsubl', 'umsubl', 'smulh', 'umulh'): c = 'MUL'; acc = {regs[3]} if len(regs) > 3 else set()
    elif m in ('sdiv', 'udiv'): c = 'DIV'
    elif m in ('nop', 'movz', 'movn', 'movk', 'adr', 'adrp') or m == 'mov' and len(regs) == 1: c = 'SHIFT'
    elif m in ('lsl', 'lsr', 'asr', 'ror'): c = 'SHIFTR' if len(regs) == 3 else 'SHIFT'
    elif m in ('ubfm', 'sbfm', 'bfm', 'ubfx', 'sbfx', 'ubfiz', 'sbfiz', 'bfi', 'bfxil', 'sxtw', 'sxth', 'sxtb', 'uxtb', 'uxth', 'uxtw'): c = 'ALUSH'; shifted = set(src)
    elif m in ('svc', 'hlt', 'mrs', 'msr', 'isb', 'dsb', 'dmb', 'brk'): c = 'OTHER'
    else:
        o = [o for o in ops if o.type == ac.ARM64_OP_REG and (o.shift.type != ac.ARM64_SFT_INVALID and o.shift.value or o.ext != ac.ARM64_EXT_INVALID)]
        c = 'ALUSH' if o else 'ALU'; shifted = {num(x.reg) for x in o} - {None}
    mask = lambda s: sum(1 << r for r in s if r is not None and r < 64)
    flags = (1 if 64 in src else 0) | (2 if 64 in dst else 0)
    return struct.pack('<6Q4B4x', mask(src), mask(addr), mask(shifted), mask(acc), mask(dst), mask(wb), C[c], size, flags, 0)

if __name__ == '__main__':
    raw = open(sys.argv[1], 'rb').read(); shoff, = struct.unpack_from('<Q', raw, 40); shent, shnum = struct.unpack_from('<2H', raw, 58); out = []; n = 0; count = {}
    md = Cs(CS_ARCH_ARM64, CS_MODE_ARM); md.detail = True
    for k in range(shnum):
        _, typ, flags, addr, off, size = struct.unpack_from('<2I4Q', raw, shoff + k * shent)
        if typ != 1 or not flags & 4: continue
        code = raw[off:off + size]; recs = bytearray(size // 4 * 56); at = 0
        while at < size:                                          # constants between the functions don't decode
            for i in md.disasm(code[at:], addr + at):
                r = record(md, i); recs[at // 4 * 56:at // 4 * 56 + 56] = r; at += 4; n += 1; count[CLASSES[r[48]]] = count.get(CLASSES[r[48]], 0) + 1
            at += 4
        out.append(struct.pack('<2I', addr, size // 4) + bytes(recs))
    open(sys.argv[2], 'wb').write(b''.join(out)); print(n, 'instructions', count)
