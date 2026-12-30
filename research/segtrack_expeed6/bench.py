# SPDX-License-Identifier: MIT
# Copyright (c) 2026 everburstSun
# https://github.com/WonderLantern/wonder-lantern-z30
"""NanoTrack + PicoSAM3 on the Z30's Cortex-A7, timed in the emulator: bench.py [calib nets track float] [--search 255] [--plugin miss=266,...]

NanoTrack looks at a 159 x 159 picture here instead of the 255 x 255 it was trained with (--search 255): 2.4 times as fast,
and on OpenCV's david, dudek and faceocc2 as accurate at the frame rate each reaches; 143 is worse, 127 useless.

Needs numpy, cv2, onnx, capstone, arm-none-eabi-gcc on PATH, a built z30-qemu and the zhiyun-crane-m project next to
this repository (or QEMU_ROOT, SEGTRACK), and glib's headers in the Python environment. Results go to build/segtrack_expeed6.
"""
import argparse, os, re, shutil, subprocess, sys, threading, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent; REPO = HERE.parents[1]; WORK = REPO / 'build' / 'segtrack_expeed6'; DEV = REPO.parent
QEMU = Path(os.environ.get('QEMU_ROOT', DEV / 'z30-qemu')); os.environ.setdefault('SEGTRACK', str(DEV / 'zhiyun-crane-m')); os.environ['DATA'] = str(WORK / 'data')
GCC = '-mthumb -mcpu=cortex-a7 -mfloat-abi=soft -O2 -std=gnu11 -Wall -Wextra -ffreestanding -ffunction-sections -nostartfiles -nostdlib -static -Wl,--build-id=none -Wl,--gc-sections -Wl,--no-warn-rwx-segments'.split()
SAMPLES = 'https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/'
MHZ, MMAC = 400, 408.2

def sh(*a, **k): return subprocess.run([str(x) for x in a], check=True, capture_output=True, text=True, **k).stdout
def py(script, *a): return sh(sys.executable, HERE / script, *a)

def plugin():
    env = Path(sys.prefix); out = WORK / 'a7time.dylib'
    sh('cc', '-O2', '-Wall', *(['-bundle', '-undefined', 'dynamic_lookup'] if sys.platform == 'darwin' else ['-shared', '-fPIC']), '-I', QEMU / '.build/qemu-10.2.4/include/qemu',
       '-I', env / 'include/glib-2.0', '-I', env / 'lib/glib-2.0/include', '-L', env / 'lib', '-lglib-2.0', f'-Wl,-rpath,{env}/lib', '-o', out, HERE / 'a7time.c')
def guest(name, *src, inc=(), table=()):
    elf = WORK / f'{name}.elf'; sh('arm-none-eabi-gcc', *GCC, *inc, '-T', HERE / 'guest.ld', '-o', elf, HERE / 'start.S', *[HERE / s for s in src], '-lgcc'); py('decode.py', elf, f'{elf}.tab', *table); return elf
def run(elf, cwd, timing=True, limit=300):
    """One A7 of the nikon-z30 machine. Stops at the limit, or when the guest touches an address the machine doesn't have."""
    a = [QEMU / '.build/build/qemu-system-arm', '-M', 'nikon-z30', '-cpu', 'cortex-a7', '-smp', '1', '-display', 'none', '-monitor', 'none', '-serial', 'none', '-accel', 'tcg,thread=single',
         '-semihosting-config', 'enable=on,target=native', '-device', f'loader,file={elf},cpu-num=0']
    if timing: a += ['-plugin', ','.join(filter(None, [f'{WORK}/a7time.dylib,table={elf}.tab', ARGS.plugin])), '-d', 'plugin']
    p = subprocess.Popen([str(x) for x in a], cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True); t = threading.Timer(limit, p.kill); t.start(); log = []
    for l in p.stdout:
        log.append(l)
        if 'Z30_UNMODELED' in l: p.kill()
    t.cancel(); (Path(cwd) / 'log').write_text(''.join(log))
    if p.wait(): sys.exit(f'{elf.name}: guest failed, see {cwd}/log')
    return log

def calib():
    d = WORK / 'calib'; d.mkdir(exist_ok=True); (d / 'src').mkdir(exist_ok=True)
    for f in ('bench.c', 'kernels.S', 'build.sh', 'module.ld'): (d / 'src' / f).write_text(sh('git', '-C', REPO, 'show', f'79efe0eafbb665cce78d3058e5492c239f300271:modules/bench/{f}'))
    sh('sh', d / 'src/build.sh', d / 'bench.bin', env=os.environ | {'KEEP_ELF': str(d / 'bench.elf')})
    s = {l.split()[2]: l.split()[0] for l in sh('arm-none-eabi-nm', d / 'bench.elf').splitlines()}
    (d / 'bench_syms.h').write_text('#define BENCH_BASE 0xC1800000u\n' + ''.join(f'#define OFF_{k} 0x{s[k]}u\n' for k in 'k_dep_add k_ind_add k_dep_mul k_ind_mul k_chase k_read k_write k_copy mandel_tile'.split()))
    run(guest('calib', 'calib.c', inc=['-I', d], table=[d / 'bench.elf', '0xC1800000']), d); return '时序模型与真机跑分（bench-v2 / v3）:\n' + py('calib.py', d / 'log')
def folder(which): return WORK / (f'nano-{ARGS.search}' if which == 'nano' else which)
def net(which, elf):
    d = folder(which); one = Path(f'{d}-1'); one.mkdir(exist_ok=True); head = py('maketest.py', which, d)
    run(elf, d, timing=False); b = bytearray((d / 'in.bin').read_bytes()); n = int.from_bytes(b[4:8], 'little'); b[:4] = (1).to_bytes(4, 'little'); (one / 'in.bin').write_bytes(b[:28 + n])
    for f in ('net.bin', 'ref.pkl'): shutil.copy(d / f, one)
    run(elf, one); return head + py('cmptest.py', which, d) + py('report.py', one, one / 'log')
def nets(): elf = guest('nettest', 'nettest.c', 'engine.c', 'kernels.S'); return '\n'.join(POOL.map(lambda w: net(w, elf), ('nano', 'pico')))
def track():
    elf = guest('track', 'track.c', 'engine.c', 'kernels.S'); out = {}
    def one(name, frames, timing):
        d = WORK / name; d.mkdir(exist_ok=True); py('trackcmp.py', 'make', d, frames)
        for w in ('nano', 'pico'): shutil.copy(folder(w) / 'net.bin', d / f'{w}.bin')
        out[name] = run(elf, d, timing)
    list(POOL.map(lambda a: one(*a), (('track', 60, False), ('track-1', 2, True))))
    return '跟踪结果与桌面版:\n' + py('trackcmp.py', 'compare', WORK / 'track') + frame(out['track-1'], MHZ)
def frame(log, mhz):
    c = {}
    for l in log:
        w = l.split()
        if l.startswith('MARK '): c[int(w[1])] = int(w[3])                       # the last frame wins
    parts = [('NanoTrack 裁剪缩放', 1), ('NanoTrack 网络', 2), ('NanoTrack 后处理', 3), ('PicoSAM3 裁剪缩放', 4), ('PicoSAM3 网络', 5), ('轮廓、颜色、修正', 6)]
    ms = lambda ids: sum(c[i] for i in ids) / mhz / 1000
    return (f'一帧（单核 {mhz:g} MHz）:\n' + ''.join(f'  {n:14s} {ms([i]):8.1f} ms\n' for n, i in parts)
            + f'  只用 NanoTrack {ms([1, 2, 3]):.1f} ms = {1000 / ms([1, 2, 3]):.2f} fps；NanoTrack + PicoSAM3 {ms(range(1, 7)):.0f} ms = {1000 / ms(range(1, 7)):.2f} fps\n')
def floating():
    d = WORK / 'float'; d.mkdir(exist_ok=True); log = run(guest('floatref', 'floatref.c'), d); c = [int(l.split()[3]) for l in log if l.startswith('MARK 1 ')][-1] / 24576
    return f'原样的 float32 模型（软件浮点）: {c:.1f} 周期/乘加，{MMAC:.0f} M 乘加一帧约 {c * MMAC / MHZ:.0f} 秒\n'

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); steps = dict(calib=calib, nets=nets, track=track, float=floating)
    p.add_argument('steps', nargs='*', help='default: all'); p.add_argument('--search', type=int, default=159, help="side of NanoTrack's search picture: 127 + 16 n"); p.add_argument('--plugin', default='', help='a7time parameters, e.g. miss=266,fetch=8'); ARGS = p.parse_args(); os.environ['SEARCH'] = str(ARGS.search); POOL = ThreadPoolExecutor(4)
    (WORK / 'data').mkdir(parents=True, exist_ok=True)
    for f in ('vtest.avi', 'lena.jpg', 'messi5.jpg', 'fruits.jpg', 'home.jpg', 'basketball1.png'):
        if not (WORK / 'data' / f).exists(): urllib.request.urlretrieve(SAMPLES + f, WORK / 'data' / f)
    plugin()
    try:
        for s in ARGS.steps or steps: print(steps[s](), flush=True)
    except subprocess.CalledProcessError as e: sys.exit(f'{e.cmd}\n{e.stdout}\n{e.stderr}')
