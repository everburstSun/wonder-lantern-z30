# SPDX-License-Identifier: MIT
# Copyright (c) 2026 everburstSun
# https://github.com/WonderLantern/wonder-lantern-z30
"""Classes and registers of every instruction in an ELF, for the a7time plugin: decode.py ELF OUT [ELF BASE ...]"""
import re, struct, subprocess, sys
from capstone import Cs, CS_ARCH_ARM, CS_MODE_ARM, CS_MODE_THUMB
from capstone import arm_const as ac

ALUI, ALU, ALUS, MUL, DIV, LD, ST, BR, OTHER, PLD = range(10)
REG = {getattr(ac, f'ARM_REG_R{i}'): i for i in range(13)} | {ac.ARM_REG_SP: 13, ac.ARM_REG_LR: 14, ac.ARM_REG_PC: 15,
       ac.ARM_REG_R9: 9, ac.ARM_REG_R10: 10, ac.ARM_REG_R11: 11, ac.ARM_REG_R12: 12, ac.ARM_REG_CPSR: 16}
MULS = re.compile(r'^(mul|mla|mls|smul|smla|smls|smml|smmul|smuad|smusd|umull|umlal|umaal|smlal|smull)')
ACC = re.compile(r'^(mla|mls|smla[bdtw]|smlad|smlsd|smmla)')

def mask(regs):
    m = 0
    for r in regs:
        if r in REG: m |= 1 << REG[r]
    return m

def record(i, base):
    m, ops = i.mnemonic.split('.')[0], i.operands
    rd, wr = i.regs_access(); src, dst, early, acc, nreg, cls = mask(rd), mask(wr), 0, 255, 0, OTHER
    src &= ~(1 << 15)
    regs = [REG[o.reg] for o in ops if o.type == ac.ARM_OP_REG and o.reg in REG]
    if i.cc not in (ac.ARM_CC_AL, ac.ARM_CC_INVALID): src |= 1 << 16
    if m.startswith(('b', 'cb')) and not m.startswith(('bic', 'bfi', 'bfc', 'bkpt')) or m in ('tbb', 'tbh'):
        cls, dst = BR, dst & ~(1 << 15)
    elif m.startswith('pld'): cls = PLD
    elif m.startswith(('ldr', 'ldm', 'pop', 'str', 'stm', 'push')):
        cls = ST if m[0] == 's' or m.startswith('push') else LD
        multi = m.startswith(('ldm', 'pop', 'stm', 'push'))
        data = regs if m.startswith(('pop', 'push')) else regs[1:] if multi else regs[:2] if m[3:4] == 'd' and not m.startswith(('ldrdb',)) else regs[:1]
        nreg = len(data)
        if multi: early = 1 << (13 if m.startswith(('pop', 'push')) else regs[0])
        for o in ops:
            if o.type == ac.ARM_OP_MEM: early |= mask([o.mem.base, o.mem.index])
        early &= ~(1 << 15)
        src &= ~early
        if cls == LD: src &= 1 << 16
        if i.writeback or m.startswith(('pop', 'push')): dst |= early if multi or i.writeback else 0
        if i.writeback and not multi:                       # only the base is written back
            for o in ops:
                if o.type == ac.ARM_OP_MEM: dst |= mask([o.mem.base])
    elif MULS.match(m):
        cls = MUL
        if ACC.match(m) and len(regs) == 4:
            acc = regs[3]; src = (src & (1 << 16)) | 1 << regs[1] | 1 << regs[2]
    elif m.startswith(('udiv', 'sdiv')): cls = DIV
    elif m.startswith(('it', 'nop')): cls = ALUI
    else:
        shifted = any(o.type == ac.ARM_OP_REG and o.shift.type != ac.ARM_SFT_INVALID and o.shift.value for o in ops)
        imm = any(o.type == ac.ARM_OP_IMM for o in ops)
        isshift = m.startswith(('lsl', 'lsr', 'asr', 'ror', 'rrx'))
        if isshift: cls = ALU
        elif m.startswith(('ssat', 'usat')): cls = ALUS; early = src & 0xFFFF; src &= 1 << 16
        elif shifted:
            cls = ALUS
            o = [o for o in ops if o.type == ac.ARM_OP_REG and o.shift.type != ac.ARM_SFT_INVALID and o.shift.value][-1]
            early = mask([o.reg]); src &= ~early
        elif m in ('sxtb', 'sxth', 'uxtb', 'uxth') or m.startswith(('mov', 'mvn')) and not m.startswith('movt'): cls = ALUI
        elif imm and not m.startswith(('adc', 'sbc', 'bf', 'ubfx', 'sbfx')): cls = ALUI
        elif m.startswith(('svc', 'bkpt', 'mrc', 'mcr', 'dsb', 'isb', 'dmb', 'cps', 'msr')): cls = OTHER
        else: cls = ALU
    return struct.pack('<4I4B', i.address + base, src, early, dst, i.size, cls, nreg, acc)

def decode(path, base=0):
    names = subprocess.run(['arm-none-eabi-nm', '-n', '--special-syms', path], capture_output=True, text=True, check=True).stdout
    marks = [(int(a, 16), s[1]) for a, _, s in (l.split() for l in names.splitlines() if len(l.split()) == 3) if re.match(r'^\$[atd](\.|$)', s)]
    from io import BytesIO
    raw = open(path, 'rb').read()
    shoff, = struct.unpack_from('<I', raw, 32); shent, shnum = struct.unpack_from('<2H', raw, 46)
    out = []
    for k in range(shnum):
        _, typ, flags, addr, off, size = struct.unpack_from('<6I', raw, shoff + k * shent)
        if typ != 1 or not flags & 2: continue
        inside = [x for x in marks if addr <= x[0] < addr + size]
        for n, (a, kind) in enumerate(inside):
            end = inside[n + 1][0] if n + 1 < len(inside) else addr + size
            if kind == 'd' or end <= a: continue
            md = Cs(CS_ARCH_ARM, CS_MODE_THUMB if kind == 't' else CS_MODE_ARM); md.detail = True; md.skipdata = False
            code = raw[off + a - addr:off + end - addr]
            for i in md.disasm(code, a): out.append(record(i, base))
    return out

if __name__ == '__main__':
    recs = decode(sys.argv[1])
    for p, b in zip(sys.argv[3::2], sys.argv[4::2]): recs += decode(p, int(b, 0))
    open(sys.argv[2], 'wb').write(b''.join(recs)); print(len(recs), 'instructions')
