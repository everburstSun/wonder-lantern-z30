# SPDX-License-Identifier: MIT
# Copyright (c) 2026 everburstSun
"""Compare the timing model with what the camera measured (docs/bench.md, bench-v2 / v3): calib.py LOG"""
import re, sys
log = open(sys.argv[1]).read(); it = int(re.search(r'ITER (\w+)', log)[1], 16)
sec = {}
for l in log.splitlines():
    if l.startswith('MARK '):
        w = l.split(); sec[int(w[1])] = int(w[3])          # the second (warm) pass wins
mb = lambda b, c: b * 400 / c
rows = [('加法依赖链 周期/条', sec[1] / 51200, 1.008), ('加法 4 链 条/周期', 51200 / sec[2], 1.32), ('乘法依赖链 周期/条', sec[3] / 25600, 3),
        ('乘法 4 链 条/周期', 25600 / sec[4], 1), ('Mandelbrot 周期/迭代', sec[5] / it, 20.8), ('L1 延迟 周期', sec[10] / 6400, 3),
        ('DRAM 随机延迟 周期', sec[11] / 32000, 136), ('DRAM 读 MB/s', mb(1 << 20, sec[7]), 172), ('DRAM 写 MB/s', mb(1 << 20, sec[8]), 800),
        ('DRAM 拷贝 MB/s', mb(1 << 20, sec[9]), 150)]
for n, a, b in rows: print(f'{n:22s} 模型 {a:8.3f}  真机 {b:8.3f}  {100 * (a / b - 1):+6.1f}%')
