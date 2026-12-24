# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Wonder Lantern Z30 contributors
# https://github.com/WonderLantern/wonder-lantern-z30
"""QEMU: the HDMI 10-bit page opens, its choices work and the stock setting is never written.

Opens the page from the Extensions root (through its category when there is one), checks
title, rows, marks and status values, chooses every row by touch and reads the setting
back through the stock API, with the stored value compared every time.

QEMU has no HDMI output. For the last part the tool writes "a display is connected, it
takes 10-bit, the camera is in movie mode with live view running" into the emulated RAM,
only to see the stock predicate 0x10463AFA and the status rows answer. The stock function
that sets the HDMI mode is called with the mode it already has, so the HDMI driver is not
run. This is not evidence about any HDMI signal, and the live-view code that makes the frames
does not run either (tests/test_hdmi_10bit.py covers it). There is no card and no frame
memory here, so saving the frames is replaced by its two results, to see the texts.
"""
import argparse
import hashlib
import json
import struct
import sys
from pathlib import Path

BACK = (675, 28)
SETTINGS_READ, PREDICATE = 0x10465984, 0x10463AFA
DEPTH_KEY, DEPTH_CELL = 0x146D, 0xC2536890
MOVIE_CELL, HDMI_CELL, SERVICE_PHASE = 0xC25018F0, 0xC2525260, 0xC181F6FC
HDMI_OBJECT, OBJECT_READY, DISPLAY_10BIT = 0xC1807F28, 0x2BC, 0xC1D4B1A8


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('qemu-root', 'image', 'report', 'output-dir'):
        p.add_argument('--' + key, type=Path, required=True)
    p.add_argument('--language', choices=('en', 'zh-Hans', 'zh-Hant'), default='zh-Hans')
    a = p.parse_args()
    sys.path.insert(0, str(a.qemu_root.resolve() / 'tools'))
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
    from display_session import Session, png_from_ppm
    from replay_image import write_unlisted
    from menu_path import enter_parent, wait_built
    from z30_extensions.features.menu.text import TRANSLATIONS
    from z30_extensions.features.video import hdmi_10bit_ui as ui
    from z30_extensions.features.video.hdmi_10bit import SET_OUTPUT
    report = json.loads(a.report.read_text()); image = a.image.read_bytes()
    menu = report['features']['menu_framework']; control = report['features']['hdmi_10bit_control']
    s = Session(str(a.output_dir.resolve())); checks = []
    s.audit.append({'candidate_sha256': hashlib.sha256(image).hexdigest(), 'selected_presets': report['selected_presets']})

    def write(address, data):
        for off in range(0, len(data), 1024):
            v = data[off:off + 1024]
            assert s.remote.command(f'M{address + off:x},{len(v):x}:' + v.hex()) == 'OK'
        assert s.remote.memory(address, len(data)) == data
    def word(address): return int.from_bytes(s.remote.memory(address, 4), 'little')
    def ask(function, *args): return int(s.input(function, list(args))['registers']['r0'], 16)
    def current(): return ask(0x1046109A)
    def touch(x, y):
        for contact in (1, 0):
            packet = bytearray(60); struct.pack_into('<I', packet, 0, 1)
            packet[8], packet[9] = contact, 1; struct.pack_into('<2H', packet, 0x12, x, y)
            s.input(0x103CE7E6, [('scratch', 0)], payload=packet); s.run_for(.5)
    def activate(page, ident, row, stays=False):
        wait_built(s, page, row)
        for _ in range(20):
            s.input(0x1045D54C, [page, ident]); s.run_for(.5)
            if sum(struct.unpack('<2H', s.remote.memory(page + 22, 4))) == row: break
        for _ in range(1 if stays else 3):
            touch(250, 86 + row * 52)
            if current() != page: break
    def frame(name):
        samples = []
        for _ in range(5):
            s.run_for(.25); raw = (s.graphics / 'gui-latest.ppm').read_bytes()
            pixels = raw.split(b'\n', 3)[3]
            white = sum(all(v >= 190 for v in pixels[j:j + 3]) for j in range(0, len(pixels), 3))
            samples.append((white, len(samples), raw))
        raw = max(samples, key=lambda x: x[:2])[2]
        (s.out / (name + '.png')).write_bytes(png_from_ppm(raw))
        assert max(x[0] for x in samples) > 500, name
        s.audit.append({'frame': name, 'white_pixels': max(x[0] for x in samples)})
    try:
        scatter = []
        for e in report['edits']:
            address = 0x10020000 + int(e['offset'], 16)
            old, new = bytes.fromhex(e['expected_hex']), bytes.fromhex(e['replacement_hex'])
            assert s.remote.memory(address, len(old)) == old
            write(address, new)
            if 0x11F81C94 <= address and address + len(old) <= 0x12079EEC:
                scatter.append((0xC1800000 + address - 0x11F81C94, new))
        write_unlisted(write, image, report)
        size = (a.qemu_root / '.local/firmware/eg2090_0120a0.bi').stat().st_size
        write(0x10020000 + size - 2, image[size - 2:])
        s.input(0x102355EE, [0xC182E688, 1]); s.run_for(2)
        for address, new in scatter: write(address, new)
        lang, font = {'en': (3, 1), 'zh-Hans': (26, 8), 'zh-Hant': (27, 9)}[a.language]
        s.input(0x10465990, [0x1400, lang]); s.input(0x10452CC0, [font])
        s.input(0x1045F732, [2, 397]); s.run_for(.5)
        s.input(int(menu['functions']['open'], 16) & ~1, []); s.run_for(1)
        state = word(int(menu['state_anchor'], 16)); assert state
        page, choice = state + control['page_offset'], state + control['state_offset']
        ids, slots = menu['control_identifiers'][str(control['page_index'])], control['text_slots']
        chinese = lang in (26, 27)
        def shown(slot):
            length, ptr, _ = struct.unpack('<3I', s.remote.memory(0xC2013368 + slot * 12, 12))
            data = s.remote.memory(ptr, length * (2 if chinese else 1)) if length else b''
            return data.decode('utf-16-le' if chinese else 'ascii')
        def local(text):
            pair = ui.TRANSLATIONS.get(text) or TRANSLATIONS.get(text)
            return pair[lang == 27] if chinese and pair else text
        def expect(name, chosen, values):
            """The page on screen, its marks and status, the setting read back and the stored value."""
            marks = ['*' if i == chosen else '' for i in range(ui.SUPPORT)] + [local(v) for v in values]
            assert current() == page, name
            assert [shown(slots['labels'] + i) for i in range(ui.ROWS)] == [local(t) for t in ui.LABELS], name
            assert [shown(slots['marks'] + i) for i in range(ui.ROWS)] == marks, (name, marks)
            setting, stored = ask(SETTINGS_READ, DEPTH_KEY), word(DEPTH_CELL)
            assert (word(choice), setting, stored) == (chosen, 1 if chosen == ui.OFF else 0, 1), (name, setting, stored)
            checks.append(dict(step=name, chosen=chosen, setting=setting, stored=stored, values=list(values)))
            frame(name)
        root = state + menu['page_offsets']['955']
        assert current() == root
        frame('01-root')
        parent, ident, row = enter_parent(menu, 'hdmi10', state, activate, s)
        wait_built(s, parent, row); frame('02-parent')
        assert shown(slots['root']) == ui.TITLE and shown(slots['current']) == local('OFF')
        activate(parent, ident, row); wait_built(s, page)
        assert shown(slots['title']) == ui.TITLE
        expect('03-page', ui.OFF, ('--', '--', 'No'))
        activate(page, ids[ui.OUTPUT_ONLY], ui.OUTPUT_ONLY, stays=True); wait_built(s, page)
        expect('04-chosen-output-only', ui.OUTPUT_ONLY, ('--', '--', 'No'))
        # What the camera would read with a 10-bit display in movie mode (written by this tool).
        obj = word(HDMI_OBJECT); assert 0xC1800000 <= obj < 0xC4000000, hex(obj)
        faked = [(HDMI_CELL, b'\1\0\0\0'), (MOVIE_CELL, b'\1\0\0\0'), (obj + OBJECT_READY, b'\1'), (DISPLAY_10BIT, b'\1'),
                 (SERVICE_PHASE, b'\1'), (ui.OUTPUT_STATE + 0x38, struct.pack('<2I', 0x10, 1)), (ui.OUTPUT_STATE + 0x50, bytes(4))]
        kept = [(address, s.remote.memory(address, len(v))) for address, v in faked]
        for address, v in faked: write(address, v)
        assert ask(PREDICATE, 0x10) == 1
        activate(page, ids[ui.OUTPUT], ui.OUTPUT, stays=True); wait_built(s, page)
        expect('05-faked-10bit-display', ui.OUTPUT_ONLY, ('Yes', '10-bit', 'No'))
        assert ask(SET_OUTPUT, 0x10, 1) == 0            # same mode again: counted, driver not called
        activate(page, ids[ui.OUTPUT], ui.OUTPUT, stays=True); wait_built(s, page)
        expect('05-faked-10bit-requested', ui.OUTPUT_ONLY, ('Yes', '10-bit', 'Output'))
        save = int(control['functions']['hdmi10_save'], 16) & ~1
        original = s.remote.memory(save, 4)
        for result, shows in ((0, 'Failed'), (1, 'Saved')):
            write(save, bytes((result, 0x20, 0x70, 0x47)))               # movs r0,#result; bx lr
            activate(page, ids[ui.REQUESTED], ui.REQUESTED, stays=True); wait_built(s, page)
            expect('05-faked-save-' + shows.lower(), ui.OUTPUT_ONLY, ('Yes', '10-bit', shows))
        write(save, original)
        write(DISPLAY_10BIT, b'\0'); assert ask(PREDICATE, 0x10) == 0
        write(DISPLAY_10BIT, b'\1'); assert ask(PREDICATE, 0x10) == 1
        for address, v in kept: write(address, v)
        assert ask(PREDICATE, 0x10) == 0
        activate(page, ids[ui.OFF], ui.OFF, stays=True); wait_built(s, page)
        expect('06-chosen-8bit', ui.OFF, ('--', '--', 'No'))
        activate(page, ids[ui.FRAMES], ui.FRAMES, stays=True); wait_built(s, page)
        expect('07-chosen-frames', ui.FRAMES, ('--', '--', 'No'))
        for _ in range(4):
            touch(*BACK)
            if current() == parent: break
        assert current() == parent, 'back from the page'
        wait_built(s, parent, row); assert shown(slots['current']) == '10-bit'
        frame('08-parent-10bit')
        activate(parent, ident, row); wait_built(s, page)
        expect('09-reopened', ui.FRAMES, ('--', '--', 'No'))
        activate(page, ids[ui.OFF], ui.OFF, stays=True); wait_built(s, page)
        expect('10-back-to-stock', ui.OFF, ('--', '--', 'No'))
        s.audit.append(dict(hdmi_10bit=checks, language=a.language, hdmi_signal_verified=False))
        s.write_audit()
        print('PASS HDMI 10-bit menu:', a.language, flush=True)
    finally:
        s.close()


if __name__ == '__main__':
    main()
