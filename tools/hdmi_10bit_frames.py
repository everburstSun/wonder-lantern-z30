# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Wonder Lantern Z30 contributors
# https://github.com/WonderLantern/wonder-lantern-z30
"""Read HDMI10-n.BIN, the live-view frames the HDMI 10-bit test saved (docs/hdmi-10bit.md).

  python tools/hdmi_10bit_frames.py HDMI10-2.BIN --out build/hdmi10-frames

Writes one PNG per frame, luma and chroma apart, and report.json: for every plane the runs of
lines that hold nothing but zero, or one value all along the line. A green band is either a run
in both planes (nothing was written there) or in the chroma plane only; its first line and the
distance to the next run tell which step lost it. With the lens correction on, a band in the HDMI
frames is bent and gives no run: there the share of zero samples shows it (a third in the chroma
of the first camera test, none in a good frame). Every region also goes to its own .bin file.

The frame layouts are the ones stock code describes at 1080p (tests/test_hdmi_10bit.py).
"""
import argparse
import json
import struct
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from z30_extensions.features.video import hdmi_10bit as h10
from z30_extensions.features.video import hdmi_10bit_dump as dump
from z30_extensions.features.video import hdmi_10bit_ui as ui

NAMES = ('sensor-0', 'sensor-1', 'hdmi-0', 'hdmi-1', 'screen', 'stage2', 'stage1', 'settings', 'memory', 'layers', 'quality')
# width, lines, stride and chroma offset; 10-bit: 4:2:2 in 12-bit words, 8-bit: 4:2:0.
SENSOR = {True: (1862, 1050, 2800, 0x2CDC60), False: (1862, 1050, 1872, 0x1DFE20)}
HDMI = {True: (1920, 1080, 2880, h10.CHROMA_10), False: (1920, 1080, 1920, 0x226500)}


def split(data):
    """The regions of a file, by name, and its STATUS words."""
    status_size = 4 * len(dump.STATUS)
    body = sum(size for _, size in dump.REGIONS)
    foot = dump.footer()
    if len(data) != body + len(foot) + status_size:
        raise SystemExit(f'{len(data)} bytes, expected {body + len(foot) + status_size}: not a complete file')
    if data[body:body + len(foot)] != foot:
        raise SystemExit('Footer does not match this version of the test feature')
    regions, at = {}, 0
    for name, (_, size) in zip(NAMES, dump.REGIONS, strict=True):
        regions[name] = data[at:at + size]
        at += size
    return regions, dict(zip(dump.STATUS, struct.unpack_from(f'<{len(dump.STATUS)}I', data, body + len(foot))))


def plane(data, width, lines, stride, packed, swapped=False):
    """lines x width samples; packed: two 12-bit samples in three bytes, low byte first unless swapped."""
    raw = np.frombuffer(data, np.uint8, stride * lines).reshape(lines, stride)
    if not packed:
        return raw[:, :width].astype(np.uint16)
    a, b, c = (raw[:, i:(width + 1) // 2 * 3:3].astype(np.uint16) for i in range(3))
    out = np.empty((lines, a.shape[1] * 2), np.uint16)
    if swapped:
        out[:, 0::2], out[:, 1::2] = a << 4 | b >> 4, (b & 15) << 8 | c
    else:
        out[:, 0::2], out[:, 1::2] = a | (b & 15) << 8, b >> 4 | c << 4
    return out[:, :width]


def roughness(samples):
    return float(np.abs(np.diff(samples.astype(np.int32), axis=1)).mean())


def runs(samples):
    """Runs of lines that are one value from end to end: (first line, lines, value)."""
    flat = np.flatnonzero((samples == samples[:, :1]).all(axis=1))
    found = []
    for line in flat:
        value = int(samples[line, 0])
        if found and found[-1][0] + found[-1][1] == line and found[-1][2] == value:
            found[-1][1] += 1
        else:
            found.append([int(line), 1, value])
    return found


def significant_bits(samples):
    """12 for true 12-bit samples; 8 when the low four bits are 0 in all of them."""
    used = int(np.bitwise_or.reduce(samples, axis=None))
    return 13 - (used & -used).bit_length() if used else 0


def quality(regions, status):
    """Output depth switches of the first stage, from the block its list points to; None without one."""
    if not status['quality']:
        return None
    lists = regions['stage1']
    at = dump.QUALITY - dump.QUALITY_NONE
    part = next(filter(None, (struct.unpack_from('<I', lists, at + step)[0] for step in (0, dump.QUALITY_NEXT))), 0)
    offset = part - status['quality']
    if not 0 <= offset <= len(regions['quality']) - 0xED:
        return None
    return dict(address=hex(part), switches=list(regions['quality'][offset + 0xEA:offset + 0xED]))


def icon_scale(regions):
    """(width, height) of the camera screen's icon layer are divided by 1 << these; 0, 0 at 8-bit."""
    start = dict(zip(NAMES, dump.REGIONS))['layers'][0]
    return list(regions['layers'][dump.ICON_SCALE - start:dump.ICON_SCALE - start + 2])


def frame(data, layout, packed):
    """(luma, chroma, swapped); the chroma lines hold Cb and Cr in turn."""
    width, lines, stride, offset = layout
    chroma_lines = lines if packed else lines // 2
    orders = (False, True) if packed else (False,)
    swapped = min(orders, key=lambda o: roughness(plane(data, width, lines, stride, packed, o)))
    return (plane(data, width, lines, stride, packed, swapped),
            plane(data[offset:], width // 2 * 2, chroma_lines, stride, packed, swapped), swapped)


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0], epilog=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('file', type=Path)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    regions, status = split(a.file.read_bytes())
    a.out.mkdir(parents=True, exist_ok=True)
    for name, data in regions.items():
        (a.out / f'{name}.bin').write_bytes(data)
    packed = status['choice'] == ui.FRAMES and status['frames_10bit'] > 0
    report = dict(status=status, ten_bit=packed, quality=quality(regions, status), icon_scale=icon_scale(regions), planes={})
    print('status:', status, '| 10-bit frames' if packed else '| 8-bit frames')
    print('first-stage quality block:', report['quality'], '| icon layer scale:', report['icon_scale'])
    if status['layout'] != h10.LAYOUT_1080:
        print(f"Memory layout is {status['layout']}, not {h10.LAYOUT_1080}: the menu may have reused the frames")
    for name in ('sensor-0', 'sensor-1', 'hdmi-0', 'hdmi-1'):
        if name == 'hdmi-1' and not packed:
            continue                                   # 8-bit frame 1 lies elsewhere
        luma, chroma, swapped = frame(regions[name], (SENSOR if name.startswith('sensor') else HDMI)[packed], packed)
        for kind, samples in (('luma', luma), ('chroma', chroma)):
            found = runs(samples)
            Image.fromarray((samples >> 4 if packed else samples).astype(np.uint8)).save(a.out / f'{name}-{kind}.png')
            report['planes'][f'{name}-{kind}'] = dict(
                range=[int(samples.min()), int(samples.max())], mean=round(float(samples.mean()), 1),
                zero_share=round(float((samples == 0).mean()), 4), swapped=swapped, flat_runs=found)
            if packed:
                report['planes'][f'{name}-{kind}']['significant_bits'] = significant_bits(samples)
            print(f'{name}-{kind}: {samples.min()}..{samples.max()}, mean {samples.mean():.0f}, zero {(samples == 0).mean():.1%}, '
                  + (f'{significant_bits(samples)} significant bits, ' if packed else '') + f'flat runs '
                  f'(first line, lines, value): {found[:12]}{" ..." if len(found) > 12 else ""}')
    (a.out / 'report.json').write_text(json.dumps(report, indent=1))
    print('Written to', a.out)


if __name__ == '__main__':
    main()
