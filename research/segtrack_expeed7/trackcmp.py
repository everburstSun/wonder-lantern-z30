# SPDX-License-Identifier: MIT
# Copyright (c) 2026 everburstSun
"""trackcmp.py make DIR FRAMES | trackcmp.py compare DIR: the guest's tracking against segtrack.SegTracker on the same video."""
import pickle, struct, sys
import numpy as np
from crops import *
cmd, d = sys.argv[1:3]; START, BOX = 100, (491, 128, 26, 70)
if cmd == 'make':
    n = int(sys.argv[3]); fs = frames(n, start=START); tr = segtrack.SegTracker(); tr.init(fs[0], BOX); box = tuple(int(round(v)) for v in tr.rect); h, w = fs[0].shape[:2]
    with open(f'{d}/track.bin', 'wb') as f: f.write(struct.pack('<3i4f', w, h, len(fs), *box)); [f.write(x.tobytes()) for x in fs]
    rows = []
    for x in fs[1:]: ok, r = tr.update(x); rows.append((*r, *tr.raw, ok, tr.seg.sharp if tr.seg else 0))
    pickle.dump(rows, open(f'{d}/desktop.pkl', 'wb')); print('frames', len(fs), 'box', box)
else:
    a = np.fromfile(f'{d}/boxes.bin', np.float32).reshape(-1, 10); b = np.array(pickle.load(open(f'{d}/desktop.pkl', 'rb')), float)[:len(a)]
    i = np.array([[segtrack.iou(p[:4], q[:4]), segtrack.iou(p[4:8], q[4:8])] for p, q in zip(a, b)])
    for k in list(range(0, len(a), max(1, len(a) // 6))): print(f'  frame {k + 1:3d} emulator {np.round(a[k][:4], 1)} ok {int(a[k][8])} | desktop {np.round(b[k][:4], 1)} ok {int(b[k][8])} | IoU {i[k, 0]:.3f}')
    c = lambda m: m[:, :2] + m[:, 2:4] / 2
    print(f'  {len(a)} frames: IoU of corrected boxes mean {i[:, 0].mean():.3f} min {i[:, 0].min():.3f}, NanoTrack boxes mean {i[:, 1].mean():.3f}; centre distance mean {np.linalg.norm(c(a) - c(b), axis=1).mean():.2f} px; lost: emulator {int((a[:, 8] == 0).sum())}, desktop {int((b[:, 8] == 0).sum())}')
