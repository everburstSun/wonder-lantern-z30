# SPDX-License-Identifier: MIT
# Copyright (c) 2026 everburstSun
# https://github.com/WonderLantern/wonder-lantern-z30
"""NanoTrack v2 and PicoSAM3 in plain numpy (NCHW float32): the reference the fixed-point version is made from and compared with."""
import os
import numpy as np, onnx
from onnx import numpy_helper, helper

MODELS = os.path.join(os.environ['SEGTRACK'], 'models')

class Graph:
    def __init__(self, name, cells=16):
        """cells: side of the head's score map. The network is convolutional, only one reshape has the 16 written into it."""
        g = onnx.load(os.path.join(MODELS, name)).graph
        self.init = {t.name: numpy_helper.to_array(t) for t in g.initializer}
        self.init = {k: np.array([1, -1, cells, cells]) if v.dtype == np.int64 and v.tolist() == [1, -1, 16, 16] else v for k, v in self.init.items()}
        self.nodes = []
        for n in g.node:
            a = {x.name: helper.get_attribute_value(x) for x in n.attribute}
            if n.op_type == 'Constant': self.init[n.output[0]] = numpy_helper.to_array(a['value']); continue
            self.nodes.append((n.op_type, list(n.input), n.output[0], a))
        self.inputs = [i.name for i in g.input if i.name not in self.init]; self.outputs = [o.name for o in g.output]

def conv(x, w, b, a):
    s, p, d, g = a.get('strides', [1, 1])[0], a.get('pads', [0] * 4)[0], a.get('dilations', [1, 1])[0], a.get('group', 1)
    n, k = x.shape[1], w.shape[2]
    if p: x = np.pad(x, ((0, 0), (0, 0), (p, p), (p, p)))
    span = d * (k - 1) + 1
    if k == 1 and s == 1: v = x[0][:, :, :, None, None]
    else: v = np.lib.stride_tricks.sliding_window_view(x[0], (span, span), axis=(1, 2))[:, ::s, ::s, ::d, ::d]
    if g > 1: assert g == n == w.shape[0]; y = np.einsum('cyxij,cij->cyx', v, w[:, 0], optimize=True)
    else:
        c, h, l = v.shape[:3]
        y = (w.reshape(len(w), -1) @ v.transpose(0, 3, 4, 1, 2).reshape(c * k * k, h * l)).reshape(len(w), h, l)
    return (y + b[:, None, None])[None].astype(np.float32) if b is not None else y[None].astype(np.float32)

def run(g, feeds, keep=None):
    v = dict(g.init); v.update(feeds)
    for op, i, o, a in g.nodes:
        x = [v[n] if n else None for n in i]
        if op == 'Conv': y = conv(x[0], x[1], x[2] if len(x) > 2 else None, a)
        elif op == 'Relu': y = np.maximum(x[0], 0)
        elif op == 'Clip': y = np.clip(x[0], x[1], x[2])
        elif op == 'HardSwish': y = x[0] * np.clip(x[0] / 6 + 0.5, 0, 1)
        elif op == 'HardSigmoid': y = np.clip(x[0] * a.get('alpha', 0.2) + a.get('beta', 0.5), 0, 1)
        elif op == 'Sigmoid': y = 1 / (1 + np.exp(-x[0]))
        elif op == 'Exp': y = np.exp(x[0])
        elif op == 'GlobalAveragePool': y = x[0].mean(axis=(2, 3), keepdims=True)
        elif op == 'Reshape': s = [int(k) for k in x[1]]; y = x[0].reshape([x[0].shape[n] if k == 0 else k for n, k in enumerate(s)])
        elif op == 'Transpose': y = x[0].transpose(a['perm'])
        elif op == 'Gemm': y = x[0] @ (x[1].T if a.get('transB') else x[1]) + x[2]
        elif op == 'MatMul': y = x[0] @ x[1]
        elif op == 'Mul': y = x[0] * x[1]
        elif op == 'Add': y = x[0] + x[1]
        elif op == 'Resize': y = x[0].repeat(2, 2).repeat(2, 3)
        else: raise NotImplementedError(op)
        v[o] = y
    if keep is not None: keep.update({k: t for k, t in v.items() if k not in g.init})
    return [v[o] for o in g.outputs]
