# SPDX-License-Identifier: MIT
# Copyright (c) 2026 everburstSun
"""Converts both networks and writes test images: maketest.py nano|pico DIR"""
import struct, sys, os, pickle
import numpy as np, cv2
from crops import *
import convert, segtrack
from netfloat import Graph, run
which, out = sys.argv[1:3]; os.makedirs(out, exist_ok=True)
START, BOX = 100, (491, 128, 26, 70)
fs = frames(120, start=START)
tr = segtrack.SegTracker(); tr.init(fs[0], BOX); start_box = tr.rect; boxes = [tr.rect]
prev = [tr.rect]; nano_in, pico_in = [], []
for f in fs[1:]:
    nano_in.append(search(f, prev[-1])); tr.update(f); prev.append(tr.raw); pico_in.append(pico_crop(f, tr.raw))
stills = [cv2.imread(os.path.join(DATA, n)) for n in ('lena.jpg', 'messi5.jpg', 'fruits.jpg', 'home.jpg', 'basketball1.png')]
def still(im, fn, rng): h, w = im.shape[:2]; s = min(h, w) * rng.uniform(.25, .6); return fn(im, (rng.uniform(0, w - s), rng.uniform(0, h - s), s * rng.uniform(.6, 1), s))
rng = np.random.default_rng(1)
if which == 'nano':
    tpl = template(fs[0], tuple(int(round(v)) for v in start_box))
    cal = nano_in[::12] + [still(i, search, rng) for i in stills]; test = nano_in[5::24]
    net, tf = convert.nano(tpl, cal); B, H = Graph('nanotrack_backbone_sim.onnx'), Graph('nanotrack_head_sim.onnx', (SEARCH + 1) // 16)
    ref = [run(H, {'input1': tf, 'input2': run(B, {B.inputs[0]: c.astype(np.float32).transpose(2, 0, 1)[None]})[0]}) for c in test]
else:
    cal = pico_in[::12] + [still(i, pico_crop, rng) for i in stills for _ in range(2)]; test = pico_in[5::24]
    net = convert.pico(cal); P = Graph('PicoSAM3_SAM3_student_best.onnx'); ref = [[convert.pico_float(P, c)[None, None]] for c in test]
blob = net.finish(); open(f'{out}/net.bin', 'wb').write(blob)
sizes = [t.size for t in net.outputs]
with open(f'{out}/in.bin', 'wb') as f:
    f.write(struct.pack('<7i', len(test), test[0].size, len(sizes), *(sizes + [0] * 4)[:4])); [f.write(c.tobytes()) for c in test]
pickle.dump(dict(ref=ref, outs=[(t.h, t.w, t.c, t.s, t.z) for t in net.outputs], labels=[(o['type'], n, o['h'], o['w'], o['c'], o.get('oh', o['h']), o.get('ow', o['w']), o.get('oc', o['c']), o.get('k', 0), o.get('s', 1)) for n, o in zip(net.labels, net.ops)], test=test), open(f'{out}/ref.pkl', 'wb'))
print(which, len(net.ops), 'layers, program', len(blob), 'bytes, activations', net.arena, 'bytes; start box', start_box)
