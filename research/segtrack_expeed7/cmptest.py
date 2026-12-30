# SPDX-License-Identifier: MIT
# Copyright (c) 2026 everburstSun
"""Fixed-point outputs of the guest against the float networks: cmptest.py nano|pico DIR"""
import pickle, sys
import numpy as np
which, d = sys.argv[1:3]; r = pickle.load(open(f'{d}/ref.pkl', 'rb')); raw = np.fromfile(f'{d}/out.bin', np.uint8); at = 0
for n, ref in enumerate(r['ref']):
    got = []
    for h, w, c, s, z in r['outs']: got.append(((raw[at:at + h * w * c].astype(float) - z) * s).reshape(h, w, c).transpose(2, 0, 1)); at += h * w * c
    if which == 'nano':
        p = lambda a: np.exp(a[1]) / (np.exp(a[0]) + np.exp(a[1])); A, B = p(got[0]), p(ref[0][0]); ia, ib = np.unravel_index(A.argmax(), A.shape), np.unravel_index(B.argmax(), B.shape)
        ba, bb = np.exp(got[1])[(slice(None), *ib)], ref[1][0][(slice(None), *ib)]
        print(f'  image {n}: best cell int8 {tuple(map(int, ia))} float {tuple(map(int, ib))}, score {A.max():.3f} / {B.max():.3f}, box l t r b int8 {np.round(ba, 1)} float {np.round(bb, 1)}, score corr {np.corrcoef(A.ravel(), B.ravel())[0, 1]:.4f}')
    else:
        a, b = got[0][0], ref[0][0, 0]; A, B = a > 0, b > 0
        print(f'  image {n}: mask IoU int8 / float {(A & B).sum() / max((A | B).sum(), 1):.4f}, logit corr {np.corrcoef(a.ravel(), b.ravel())[0, 1]:.4f}, area {A.mean():.3f} / {B.mean():.3f}')
