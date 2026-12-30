# SPDX-License-Identifier: MIT
# Copyright (c) 2026 everburstSun
# https://github.com/WonderLantern/wonder-lantern-z30
"""NanoTrack + PicoSAM3 on one Cortex-A53, the CPU of EXPEED 7: bench.py [boards nets track] [--search 255] [--model mhz=1000,...]

boards  times two networks that somebody has timed on a Raspberry Pi 3B+ with ncnn, to see how far the timing model is off
nets    both networks on five pictures: against the float networks, then one picture timed layer by layer
track   60 frames of tracking against the desktop version, then one frame timed

The programs run in Unicorn and a53run.c counts the cycles. No firmware states the clock; 800 MHz is what Socionext's sister chip
M20V runs at. Nothing here was measured on a camera. NanoTrack looks at a 159 x 159 picture instead of the 255 x 255 it was
trained with (--search 255). Where ../segtrack_expeed6 was run before, the outputs have to equal its outputs byte for byte.

Needs numpy, cv2, onnx, capstone, unicorn, clang with lld in LLVM, and the zhiyun-crane-m project next to this repository (or
SEGTRACK). Results go to build/segtrack_expeed7.
"""
import argparse, os, shutil, subprocess, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent; REPO = HERE.parents[1]; WORK = REPO / 'build' / 'segtrack_expeed7'; OTHER = REPO / 'build' / 'segtrack_expeed6'
os.environ.setdefault('SEGTRACK', str(REPO.parent / 'zhiyun-crane-m')); os.environ['DATA'] = str(WORK / 'data'); LLVM = Path(os.environ.get('LLVM', '/opt/homebrew/opt/llvm/bin'))
FLAGS = '-target aarch64-none-elf -mcpu=cortex-a53 -O2 -std=gnu11 -Wall -Wextra -ffreestanding -ffp-contract=off -ffunction-sections -nostdlib -static -Wl,-e,main -Wl,--gc-sections'.split()
SAMPLES = 'https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/'

def sh(*a, **k): return subprocess.run([str(x) for x in a], check=True, capture_output=True, text=True, timeout=900, **k).stdout
def py(script, *a): return sh(sys.executable, HERE / script, *a)

def build():
    import unicorn
    u = Path(unicorn.__file__).parent; lib = next((u / 'lib').glob('libunicorn.*.dylib' if sys.platform == 'darwin' else 'libunicorn.so*'))
    sh('cc', '-O2', '-Wall', '-I', u / 'include', '-o', WORK / 'a53run', HERE / 'a53run.c', lib, f'-Wl,-rpath,{lib.parent}')
    for t in ('nettest', 'track'):
        sh(LLVM / 'clang', *FLAGS, f'--ld-path={LLVM}/ld.lld', '-T', HERE / 'guest.ld', '-o', WORK / f'{t}.elf', *[HERE / f for f in (f'{t}.c', 'engine64.c', 'kernels64.S')]); py('decode64.py', WORK / f'{t}.elf', WORK / f'{t}.tab')
def run(test, d, *model, timing=True):
    log = sh(WORK / 'a53run', WORK / f'{test}.elf', *([WORK / f'{test}.tab', *model] if timing else []), cwd=d); (d / 'log').write_text(log); return log.splitlines()
def same(name, inputs, out):
    """The EXPEED 6 version's output, where it was made from the same input."""
    a, b = WORK / name, OTHER / name
    if not all((b / f).exists() and (a / f).read_bytes() == (b / f).read_bytes() for f in inputs.split()) or not (b / out).exists(): return '  没有同样输入的 EXPEED 6 结果可比\n'
    if (a / out).read_bytes() != (b / out).read_bytes(): sys.exit(f'{a / out} differs from the EXPEED 6 version')
    return '  与 EXPEED 6 版逐字节相同\n'

def boards():
    def one(name): d = WORK / name; d.mkdir(exist_ok=True); py('a53nets.py', 'make', d); run('nettest', d, 'mhz=1400', 'l2=512')
    list(POOL.map(one, ('resnet50b', 'resnet50a', 'mobilenet')))
    return '时序模型与树莓派 3B+ 实测:\n' + py('a53nets.py', 'compare', WORK / 'resnet50a', WORK / 'resnet50b') + py('a53nets.py', 'compare', WORK / 'mobilenet')
def folder(which): return WORK / (f'nano-{ARGS.search}' if which == 'nano' else which)
def net(which):
    d = folder(which); one = Path(f'{d}-1'); one.mkdir(exist_ok=True); head = py('maketest.py', which, d)
    run('nettest', d, timing=False); b = bytearray((d / 'in.bin').read_bytes()); n = int.from_bytes(b[4:8], 'little'); b[:4] = (1).to_bytes(4, 'little'); (one / 'in.bin').write_bytes(b[:28 + n])
    for f in ('net.bin', 'ref.pkl'): shutil.copy(d / f, one)
    run('nettest', one, *MODEL); return head + py('cmptest.py', which, d) + same(d.name, 'net.bin in.bin', 'out.bin') + py('report.py', one, one / 'log')
def nets(): return '\n'.join(POOL.map(net, ('nano', 'pico')))
def track():
    def one(a):
        name, frames, timing = a; d = WORK / name; d.mkdir(exist_ok=True); py('trackcmp.py', 'make', d, frames)
        for w in ('nano', 'pico'): shutil.copy(folder(w) / 'net.bin', d / f'{w}.bin')
        return run('track', d, *MODEL, timing=timing)
    _, log = POOL.map(one, (('track', 60, False), ('track-1', 2, True)))
    c = {}; mhz = float(log[-1].split()[2])
    for l in log:
        w = l.split()
        if l.startswith('MARK '): c[int(w[1])] = int(w[3])                       # the last frame wins
    parts = [('NanoTrack 裁剪缩放', 1), ('NanoTrack 网络', 2), ('NanoTrack 后处理', 3), ('PicoSAM3 裁剪缩放', 4), ('PicoSAM3 网络', 5), ('轮廓、颜色、修正', 6)]
    ms = lambda ids: sum(c[i] for i in ids) / mhz / 1000
    return ('跟踪结果与桌面版:\n' + py('trackcmp.py', 'compare', WORK / 'track') + same('track', 'track.bin nano.bin pico.bin', 'boxes.bin')
            + f'一帧（单核 {mhz:g} MHz）:\n' + ''.join(f'  {n:14s} {ms([i]):8.1f} ms\n' for n, i in parts)
            + f'  只用 NanoTrack {ms([1, 2, 3]):.1f} ms = {1000 / ms([1, 2, 3]):.2f} fps；NanoTrack + PicoSAM3 {ms(range(1, 7)):.0f} ms = {1000 / ms(range(1, 7)):.2f} fps\n')

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); steps = dict(boards=boards, nets=nets, track=track)
    p.add_argument('steps', nargs='*', help='default: all'); p.add_argument('--search', type=int, default=159, help="side of NanoTrack's search picture: 127 + 16 n"); p.add_argument('--model', default='', help='a53run parameters, e.g. mhz=1000,l2=512')
    ARGS = p.parse_args(); MODEL = [x for x in ARGS.model.split(',') if x]; os.environ['SEARCH'] = str(ARGS.search); POOL = ThreadPoolExecutor(4)
    (WORK / 'data').mkdir(parents=True, exist_ok=True)
    for f in ('vtest.avi', 'lena.jpg', 'messi5.jpg', 'fruits.jpg', 'home.jpg', 'basketball1.png'):
        if not (WORK / 'data' / f).exists(): urllib.request.urlretrieve(SAMPLES + f, WORK / 'data' / f)
    try:
        build()
        for s in ARGS.steps or steps: print(steps[s](), flush=True)
    except subprocess.CalledProcessError as e: sys.exit(f'{e.cmd}\n{e.stdout}\n{e.stderr}')
