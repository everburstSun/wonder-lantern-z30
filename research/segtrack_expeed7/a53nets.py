# SPDX-License-Identifier: MIT
# Copyright (c) 2026 everburstSun
# https://github.com/WonderLantern/wonder-lantern-z30
"""Two well-known networks for a53run, to hold its times against boards somebody has measured: a53nets.py make DIR | compare DIR...

Random weights in the shapes of MobileNet v1 and of ResNet-50's bottlenecks (without its first layer; a block that repeats is run once;
in two halves, resnet50a and resnet50b, to run side by side).
Measured: ncnn's benchmark/README.md, int8, one thread, Raspberry Pi 3 Model B+ (Cortex-A53 at 1.4 GHz).
"""
import pickle, struct, sys
from pathlib import Path
import numpy as np
import convert
from report import marks
RNG = np.random.default_rng(1); MHZ = 1400; MEASURED = {'mobilenet': 181.91, 'resnet50': 893.83}

def conv(net, x, oc, k, s=1, g=1):
    y = net.tensor((x.h - 1) // s + 1, (x.w - 1) // s + 1, oc, 0, 1, u8=(x.s / 32, 0)); a = dict(strides=[s, s], pads=[k // 2] * 4, group=g)
    net.conv('', x, RNG.uniform(-1, 1, (oc, x.c // g, k, k)), None, a, y); return y
def mobilenet(net):                                                          # returns the output and how often each layer counts
    x = net.input = net.tensor(224, 224, 3, 0, 1, u8=(1.0, 0)); x = conv(net, x, 32, 3, 2)
    for oc, s in [(64, 1), (128, 2), (128, 1), (256, 2), (256, 1), (512, 2)] + [(512, 1)] * 5 + [(1024, 2), (1024, 1)]: x = conv(net, conv(net, x, x.c, 3, s, x.c), oc, 1)
    t = net.tensor(1, 1, 1024, 0, 1, u8=(x.s, 0)); net.op('', type=convert.GAP, in_=x, out=t, h=7, w=7, c=1024, m1=round(2 ** 32 / 49)); x = conv(net, t, 1000, 1)
    return x, [1] * len(net.ops)
def resnet50(net, side, depth, stages):
    x = net.input = net.tensor(side, side, depth, 0, 1, u8=(1.0, 0)); times = []
    for c, repeats, s in stages:
        for stride, n in (s, 1), (1, repeats):
            at = len(net.ops); y = conv(net, conv(net, conv(net, x, c, 1, stride), c, 3), 4 * c, 1); z = conv(net, x, 4 * c, 1, stride) if n == 1 else x
            t = net.tensor(y.h, y.w, y.c, 0, 1, u8=(y.s, 0)); net.op('', type=convert.ADD, in_=y, in2=z, out=t, h=y.h, w=y.w, c=y.c, m1=4096, m2=4096); x = t; times += [n] * (len(net.ops) - at)
    return x, times
def resnet50a(net): return resnet50(net, 56, 64, ((64, 2, 1), (128, 3, 2)))
def resnet50b(net): return resnet50(net, 28, 512, ((256, 5, 2), (512, 2, 2)))
def build(d): name = Path(d).name; net = convert.Net(name); x, times = globals()[name](net); net.outputs = [x]; return net, times

if __name__ == '__main__':
    cmd, *dirs = sys.argv[1:]
    if cmd == 'make':
        d = dirs[0]; net, _ = build(d); n, m = net.input.size, net.outputs[0].size; open(f'{d}/net.bin', 'wb').write(net.finish()); open(f'{d}/in.bin', 'wb').write(struct.pack('<7i', 1, n, 1, m, 0, 0, 0) + RNG.integers(0, 256, n, np.uint8).tobytes())
        pickle.dump(dict(labels=[(o['type'], '', o['h'], o['w'], o['c'], o.get('oh', o['h']), o.get('ow', o['w']), o.get('oc', o['c']), o.get('k', 0), o.get('s', 1)) for o in net.ops]), open(f'{d}/ref.pkl', 'wb'))
    else:
        c = mac = 0
        for d in dirs:
            net, times = build(d); m = dict(marks(f'{d}/log')); c += sum(m[1000 + i]['cycles'] * n for i, n in enumerate(times))
            mac += sum(n * o['oh'] * o['ow'] * o['oc'] * o['k'] ** 2 * (o['c'] if o['type'] == convert.CONV else 1) for o, n in zip(net.ops, times) if o['type'] <= convert.DW)
        name = Path(dirs[0]).name.removesuffix('a'); ms = c / MHZ / 1000
        print(f'{name:10s} {mac / 1e6:6.0f} M MAC  model {ms:6.1f} ms = {mac / c:.2f} MAC/cycle; ncnn on the board {MEASURED[name]:6.1f} ms = {mac / MEASURED[name] / MHZ / 1000:.2f}; model / board {ms / MEASURED[name]:.2f}')
