# SPDX-License-Identifier: MIT
# Copyright (c) 2026 everburstSun
"""Cycles per layer from the marks of the timing model (a7time.c for EXPEED 6, a53run.c for EXPEED 7): report.py DIR LOG [-v]"""
import pickle, re, sys, collections
def marks(path):
    for l in open(path):
        if l.startswith('MARK '):
            w = l.split(); yield int(w[1]), {w[i]: int(w[i + 1]) for i in range(2, len(w), 2)}
if __name__ == '__main__':
    d, log = sys.argv[1:3]; clock = [l.split()[2] for l in open(log) if l.startswith('END mhz')]; MHZ = float(clock[0]) if clock else 400      # a53run says, a7time is the Z30
    lab = pickle.load(open(f'{d}/ref.pkl', 'rb'))['labels']; kinds = {1: 'conv', 2: 'dw', 3: 'add', 4: 'gap', 5: 'mul'}
    tot = collections.defaultdict(lambda: collections.Counter())
    for i, m in marks(log):
        if not 1000 <= i < 1000 + len(lab): continue
        t, name, h, w, c, oh, ow, oc, k, s = lab[i - 1000]
        mac = oh * ow * oc * c * k * k if t == 1 else oh * ow * oc * k * k if t == 2 else 0
        key = kinds[t] + (f' {k}x{k}' if t < 3 else '')
        if '-v' in sys.argv: print(f"{i - 1000:3d} {key:9s} {h}x{w}x{c} -> {oh}x{ow}x{oc} s{s}  {m['cycles'] / MHZ / 1000:7.2f} ms  {mac / 1e6:6.2f} MMAC  {mac / m['cycles']:5.2f} MAC/cyc  {m['cycles'] / (oh * ow * oc):6.1f} cyc/out  mem {m['mem'] / m['cycles']:4.0%} dep {m['dep'] / m['cycles']:4.0%}")
        for g in (key, 'total'): tot[g].update(m | {'mac': mac, 'n': 1})
    for g, m in tot.items(): print(f"{g:9s} {m['n']:3d} layers {m['cycles'] / MHZ / 1000:8.1f} ms {m['mac'] / 1e6:7.1f} MMAC {m['mac'] / m['cycles']:5.2f} MAC/cyc  insns {m['insns'] / 1e6:7.1f} M  IPC {m['insns'] / m['cycles']:4.2f}  mem {m['mem'] / m['cycles']:4.0%} dep {m['dep'] / m['cycles']:4.0%}")
