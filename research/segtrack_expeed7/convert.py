# SPDX-License-Identifier: MIT
# Copyright (c) 2026 everburstSun
# https://github.com/WonderLantern/wonder-lantern-z30
"""The two networks as 8-bit fixed-point programs for engine.c (EXPEED 6) and engine64.c (EXPEED 7).

Activations are uint8 with a zero point (HWC), weights int8 per output channel, requantisation one 32-bit
high multiply. Convolution weights are stored in the order the 2-pixel x 4-output kernel reads them.
"""
import os, struct
import numpy as np
from netfloat import Graph, run

CONV, DW, ADD, GAP, MUL = 1, 2, 3, 4, 5
KC = int(os.environ.get('KC', 192))                                    # inputs a pass of the kernel sums (chunk of the depth)
FIELDS = 'type in_ in2 out h w c oh ow oc k s p d up zin zin2 zout w_off b_off m_off lut_off nchunk chunk_off n_out_pad m1 m2 spare'.split()

class T:                                    # a quantised tensor
    def __init__(self, h, w, c, lo, hi, u8=None):
        self.h, self.w, self.c = h, w, c
        lo, hi = min(lo, 0.0), max(hi, 1e-6)
        self.s = (hi - lo) / 255; self.z = int(round(-lo / self.s)); self.off = None
        if u8: self.s, self.z = u8
    size = property(lambda t: t.h * t.w * t.c)

class Net:
    def __init__(self, name): self.name, self.ops, self.blob, self.tensors, self.labels = name, [], bytearray(), [], []
    def put(self, a, align=16):
        self.blob += b'\0' * (-len(self.blob) % align); o = len(self.blob); self.blob += np.ascontiguousarray(a).tobytes(); return o
    def tensor(self, *a, **k): t = T(*a, **k); self.tensors.append(t); return t
    def op(self, label, **k): self.ops.append(k); self.labels.append(label)

    def conv(self, label, x, w, b, a, y, lut=None, xs=None):
        """w: (oc, ic/g, k, k) float; xs: per-input-channel scale and offset folded into the weights (first layer only)."""
        oc, k = w.shape[0], w.shape[2]
        s, p, d, g = a.get('strides', [1, 1])[0], a.get('pads', [0] * 4)[0], a.get('dilations', [1, 1])[0], a.get('group', 1)
        b = np.zeros(oc, np.float64) if b is None else b.astype(np.float64)
        sw = np.maximum(np.abs(w).reshape(oc, -1).max(1), 1e-9) / 127
        q = np.clip(np.round(w / sw[:, None, None, None]), -127, 127).astype(np.int8)
        sx, zx = x.s, x.z
        if xs is not None: sx, zx = xs                                                # per-channel input scale (depthwise)
        bias = np.round(b / (sw * sx)) - np.asarray(zx) * q.reshape(oc, -1).astype(np.int64).sum(1)
        m = 2 * np.round(sw * sx / y.s * 2.0 ** 31); assert (m < 2 ** 31).all(), (label, m.max() / 2 ** 32)
        f = dict(in_=x, out=y, h=x.h, w=x.w, c=x.c, oh=y.h, ow=y.w, oc=oc, k=k, s=s, p=p, d=d, zin=x.z, zout=y.z)
        if g > 1:
            v = q.reshape(oc, -1).astype(np.int64); pr = lambda a, b: (v[:, a] & 0xffff) | (v[:, b] & 0xffff) << 16
            packed = np.stack([pr(0, 3), pr(1, 4), pr(2, 5), pr(6, 7), v[:, 8] & 0xffffffff, bias.astype(np.int64) & 0xffffffff, m.astype(np.int64), 0 * m.astype(np.int64)], 1).astype(np.uint32) if k == 3 else v.astype(np.int8)
            f |= dict(type=DW, w_off=self.put(packed, 32), b_off=self.put(bias.astype(np.int32)), m_off=self.put(m.astype(np.int32)))
        else:
            ic = w.shape[1]; pad = -oc % 4
            q = np.concatenate([q, np.zeros((pad, ic, k, k), np.int8)]); hw = q.transpose(0, 2, 3, 1).reshape(oc + pad, k * k, ic)
            if ic % 4: chunks = [(0, k * k, 0, ic)]; assert k * k * ic <= KC
            elif ic > KC // 2: n = -(-ic // KC); step = (-(-ic // n) + 3) // 4 * 4; chunks = [(q0, 1, c0, min(step, ic - c0)) for q0 in range(k * k) for c0 in range(0, ic, step)]
            else: n = min(KC // ic, k * k); chunks = [(q0, min(n, k * k - q0), 0, ic) for q0 in range(0, k * k, n)]
            if ic % 4 and k == 3: order = [9 * r + i for r in range(3) for i in range(8)] + [8, 17, 26]; hw = hw.reshape(oc + pad, 27)[:, order].reshape(oc + pad, 9, 3)
            out, table = [], []
            for q0, nq, c0, nc in chunks:
                part = hw[:, q0:q0 + nq, c0:c0 + nc].reshape(oc + pad, -1); K = -(-part.shape[1] // 4) * 4
                part = np.pad(part, ((0, 0), (0, K - part.shape[1])))
                table.append([q0, nq, c0, nc, K, sum(map(len, out))])
                out.append(part.reshape(-1, 4, K // 4, 4).transpose(0, 2, 1, 3).reshape(-1))          # panel, 4 inputs, output, input
            z = lambda v, t: np.concatenate([v, np.zeros(pad)]).astype(t)
            f |= dict(type=CONV, w_off=self.put(np.concatenate(out)), b_off=self.put(z(bias, np.int32)), m_off=self.put(z(m, np.int32)),
                      nchunk=len(chunks), chunk_off=self.put(np.array(table, np.int32)), n_out_pad=pad)
        if lut is not None: f['lut_off'] = self.put(lut.astype(np.uint8)) + 1
        self.op(label, **f)

    def finish(self):
        """Places the tensors (first fit over their life times) and packs the program."""
        ref = lambda o, k: o.get(k)
        life = {}
        for n, o in enumerate(self.ops):
            for k in ('in_', 'in2', 'out'):
                t = o.get(k)
                if isinstance(t, T): life.setdefault(id(t), [t, n, n])[2] = n
        for t in (self.input,): life[id(t)][1] = -1
        for t in self.outputs: life[id(t)][2] = len(self.ops)
        placed, self.arena = [], 0
        for t, a, b in sorted(life.values(), key=lambda v: v[1]):
            size = t.size + 2 * t.c + 64; at = 0
            for u, ua, ub, usize in sorted(placed, key=lambda v: v[0].off):
                if ub < a or ua > b: continue
                if at + size <= u.off: break
                at = max(at, u.off + usize)
            t.off = (at + 63) & ~63; placed.append((t, a, b, size)); self.arena = max(self.arena, t.off + size)
        body = b''.join(struct.pack(f'<{len(FIELDS)}i', *[(o[k].off if isinstance(o.get(k), T) else int(o.get(k, 0))) for k in FIELDS]) for o in self.ops)
        head = 16 * 4; base = head + len(body); base += -base % 64
        outs = [t.off for t in self.outputs] + [0] * (4 - len(self.outputs))
        h = struct.pack('<4s15i', b'A7N1', len(self.ops), base, self.arena, self.input.off, *outs, *([struct.unpack('<i', struct.pack('<f', v))[0] if i % 2 == 0 else v for i, v in enumerate([x for t in self.outputs for x in (t.s, t.z)])] + [0] * 4)[:4], self.input.h, len(self.outputs), 0)
        return (h + body).ljust(base, b'\0') + bytes(self.blob)

def span(vals, name, lo=None, hi=None):
    a = np.concatenate([np.percentile(v[name], [0.005, 99.995]) for v in vals])
    l, h = float(a.min()), float(a.max())
    return (l if lo is None else max(l, lo)), (h if hi is None else min(h, hi))

def lower(net, g, vals, bound, extra=None):
    """Appends graph g to net. bound: tensors that already exist; vals: float tensors of the calibration images; extra: what to use for MatMul."""
    users = {}
    for n in g.nodes:
        for i in n[1]: users.setdefault(i, []).append(n)
    q, done, act = dict(bound), set(), ('Relu', 'Clip', 'HardSwish', 'HardSigmoid', 'Sigmoid')
    shape = lambda name: (lambda s: (s[2], s[3], s[1]) if len(s) == 4 else (1, 1, s[1]))(vals[0][name].shape)
    def follow(o):                                              # the only user, looking through reshapes
        u = users.get(o, [])
        while len(u) == 1 and u[0][0] == 'Reshape': done.add(u[0][2]); q_alias[u[0][2]] = o; o = u[0][2]; u = users.get(o, [])
        return u[0] if len(u) == 1 else None
    q_alias = {}
    def wide(t, need):                                           # a requantisation multiplier has to stay below 1/2
        if t.s < need: lo = -t.z * t.s; t.s = need; t.z = int(round(-lo / need))
        return t
    def out_for(name, o_shape, need=0.0):
        """Fuses the activation behind tensor `name`: (final name, output tensor, lookup table)."""
        nx = follow(name)
        if nx is None or nx[0] not in act:
            return name, wide(net.tensor(*o_shape, *span(vals, name)), need), None
        done.add(nx[2])
        if nx[0] in ('Relu', 'Clip'): return nx[2], wide(net.tensor(*o_shape, 0.0, span(vals, nx[2])[1]), need), None
        if nx[0] == 'HardSwish': pre = T(1, 1, 1, *span(vals, name, lo=-3.0)); lo, hi = span(vals, nx[2]); fn = lambda v: v * np.clip(v / 6 + .5, 0, 1)
        elif nx[0] == 'HardSigmoid': pre = T(1, 1, 1, *span(vals, name, lo=-3.0, hi=3.0)); lo, hi = 0.0, 1.0; al = nx[3].get('alpha', .2); fn = lambda v: np.clip(v * al + .5, 0, 1)
        else: pre = T(1, 1, 1, *span(vals, name, lo=-8.0, hi=8.0)); lo, hi = 0.0, 1.0; fn = lambda v: 1 / (1 + np.exp(-v))
        wide(pre, need); t = net.tensor(*o_shape, lo, hi)
        lut = np.clip(np.round(fn((np.arange(256) - pre.z) * pre.s) / t.s) + t.z, 0, 255)
        final_z, t.pre = t.z, pre
        return nx[2], t, lut
    def look(n):
        while n not in q and n in q_alias: n = q_alias[n]
        return q[n]
    def emit(label, x, w, b, a, name, xs=None):
        s = shape(name); final, t, lut = out_for(name, s, 2.02 * float(np.abs(w).max()) / 127 * float(np.max(x.s if xs is None else xs[0])))
        y = t
        if lut is not None:                                     # requantise to the table's input scale
            y = t.pre; y.h, y.w, y.c = t.h, t.w, t.c
        net.conv(label, x, w, b, a, y, lut, xs)
        net.ops[-1]['out'] = t; q[final] = t; q[name] = t
    first = True
    for op, i, o, a in g.nodes:
        if o in done or o in q: continue
        if op == 'Resize': up = look(i[0]); q[o] = ('up', up); continue
        if op in ('Reshape', 'Transpose'): q[o] = look(i[0]) if op == 'Reshape' and i[0] in q else None; continue
        if op == 'Exp': q[o] = look(i[0]); continue
        if op == 'Conv':
            w, b = g.init[i[1]], g.init[i[2]] if len(i) > 2 else None
            x = look(i[0]); upx = isinstance(x, tuple); x = x[1] if upx else x
            if x is None: continue                                # template side: folded into the correlation
            emit(o, x, w, b, a, o, getattr(x, 'channel', None) if a.get('group', 1) > 1 else None)
            if upx: assert net.ops[-1]['type'] == DW; net.ops[-1]['up'] = 1
        elif op == 'Gemm': emit(o, look(i[0]), g.init[i[1]][:, :, None, None], g.init[i[2]], {}, o)
        elif op == 'MatMul':                                     # template cells x search cells: a 1x1 convolution with the template as weights
            tpl = extra(i[0])[0]                                  # 64 x 48
            nx = follow(o); name = [k for k, v in q_alias.items() if v == o or q_alias.get(v) == o]
            f4 = name[-1] if name else o
            x = look(i[1]); t = net.tensor(x.h, x.w, 64, *span(vals, o))
            net.conv(o, x, tpl[:, :, None, None], None, {}, t); q[o] = t
            for k in name: q[k] = t
            for n2 in users.get(o, []):
                if n2[0] == 'Reshape': q[n2[2]] = t
        elif op == 'GlobalAveragePool':
            x = look(i[0]); t = net.tensor(1, 1, x.c, 0, 1, u8=(x.s, x.z)); net.op(o, type=GAP, in_=x, out=t, h=x.h, w=x.w, c=x.c, zin=x.z, zout=x.z, m1=round(2 ** 32 / (x.h * x.w)) if x.h * x.w > 2 else 0); q[o] = t
        elif op == 'Mul':
            x, m = look(i[0]), look(i[1]); final, t, lut = out_for(o, (x.h, x.w, x.c)); y = t if lut is None else t.pre
            net.op(o, type=MUL, in_=x, in2=m, out=t, h=x.h, w=x.w, c=x.c, zin=x.z, zin2=m.z, zout=y.z, m1=round(x.s * m.s / y.s * 2 ** 20),
                   lut_off=0 if lut is None else net.put(lut.astype(np.uint8)) + 1); q[final] = q[o] = t
        elif op == 'Add':
            x, y = look(i[0]), look(i[1]); t = net.tensor(x.h, x.w, x.c, *span(vals, o)); sh = 13
            net.op(o, type=ADD, in_=x, in2=y, out=t, h=x.h, w=x.w, c=x.c, zin=x.z, zin2=y.z, zout=t.z, m1=round(x.s / t.s * 2 ** sh), m2=round(y.s / t.s * 2 ** sh)); q[o] = t
            assert max(net.ops[-1]['m1'], net.ops[-1]['m2']) < 32768
        else: raise NotImplementedError(op)
    return q

def nano(template, crops):
    """template: 127 x 127 x 3, crops: SEARCH x SEARCH x 3 (RGB uint8), 255 or 127 + 16 n."""
    side = len(crops[0]); B, H = Graph('nanotrack_backbone_sim.onnx'), Graph('nanotrack_head_sim.onnx', (side + 1) // 16)
    f = lambda im: im.astype(np.float32).transpose(2, 0, 1)[None]
    tf = run(B, {B.inputs[0]: f(template)})[0]
    vb, vh = [], []
    for c in crops:
        k = {}; x = run(B, {B.inputs[0]: f(c)}, k)[0]; vb.append(k); h = {}; run(H, {'input1': tf, 'input2': x}, h); vh.append(h)
    net = Net('nano'); net.input = net.tensor(side, side, 3, 0, 255, u8=(1.0, 0))
    q = lower(net, B, vb, {B.inputs[0]: net.input})
    q2 = lower(net, H, vh, {'input1': None, 'input2': q[B.outputs[0]]}, extra=lambda n: vh[0][n])
    exp_in = [n for n in H.nodes if n[0] == 'Exp'][0][1][0]
    net.outputs = [q2['output1'], q2[exp_in]]
    return net, tf

def pico(crops):
    """crops: 96 x 96 x 3 RGB uint8. The mean / std of the authors' preprocessing goes into the first layer's scales."""
    P = Graph('PicoSAM3_SAM3_student_best.onnx'); mean, std = np.array([.485, .456, .406]) * 255, np.array([.229, .224, .225]) * 255
    vals = []
    for c in crops: k = {}; run(P, {P.inputs[0]: ((c - mean) / std).astype(np.float32).transpose(2, 0, 1)[None]}, k); vals.append(k)
    net = Net('pico'); net.input = net.tensor(96, 96, 3, 0, 255, u8=(1.0, 0)); net.input.channel = (1 / std, mean)
    q = lower(net, P, vals, {P.inputs[0]: net.input})
    net.outputs = [q[P.outputs[0]]]
    return net

def pico_float(P, crop):
    mean, std = np.array([.485, .456, .406]) * 255, np.array([.229, .224, .225]) * 255
    return run(P, {P.inputs[0]: ((crop - mean) / std).astype(np.float32).transpose(2, 0, 1)[None]})[0][0, 0]
