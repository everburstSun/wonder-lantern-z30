# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Wonder Lantern Z30 contributors
# https://github.com/WonderLantern/wonder-lantern-z30
"""QEMU: Output data depth is in the stock HDMI menu, works there and never writes 10-bit to the camera.

Goes from the setup menu to HDMI, Advanced and Output data depth by touch, opens the help,
chooses both options and checks after each step the page on screen, the focused option, the
choice, the setting as stock code reads it and the stored value. If the image has hdmi-nlog,
N-Log setting below it gets the same treatment, and its row must be grey at 8 bit. Then the
camera's function for the ISO limits of the automatic exposure is asked about made-up video
frames, with and without N-Log.

QEMU has no card and no HDMI output. Without a card a choice is not saved, which shows the
popup about that; to see the usual one after 10 bit, the function that writes the settings file
is replaced by its success result for that step. For the last part the tool writes "a display is
connected, it takes 10-bit, the camera is in movie mode with live view running" into the
emulated RAM, only to see the stock predicate 0x10463AFA answer. This is not evidence about any
HDMI signal, and the live-view code that makes the frames does not run either
(tests/test_hdmi_10bit.py and tests/test_hdmi_nlog.py cover it).
"""
import argparse
import hashlib
import json
import struct
import sys
from pathlib import Path

HELP, BACK = (32, 446), (675, 28)
KEY_DOWN, KEY_OK = 0x254, 0x256
SETTINGS_READ, PREDICATE, PAGE_GET, CURRENT = 0x10465984, 0x10463AFA, 0x104571FE, 0x1046109A
SETUP_PAGE, HDMI_PAGE, ADVANCED_PAGE, OPTION_PAGE, NLOG_PAGE, HELP_PAGE = 397, 0x1C7, 0x1C9, 0x1CC, 0x1CD, 6
ADVANCED_ROW = 0x1DF2
POPUP_OPEN = 0xC181E464 + 4
SAVED = bytes.fromhex('01207047')                # movs r0,#1; bx lr, over the function that writes the settings file
DEPTH_CELL, NLOG_CELL = 0xC2536890, 0xC2536894
MOVIE_CELL, HDMI_CELL, SERVICE_PHASE = 0xC25018F0, 0xC2525260, 0xC181F6FC
MADE_UP_FRAME = 0xEDE3B000                      # memory of live-view images, which QEMU does not make; put back afterwards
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
    from menu_path import wait_built
    from z30_extensions.features.video import hdmi_10bit_ui as ui, hdmi_nlog as nl
    report = json.loads(a.report.read_text()); image = a.image.read_bytes()
    menu = report['features']['menu_framework']; control = report['features']['hdmi_10bit_menu']
    nlog = report['features'].get('hdmi_nlog_menu')
    s = Session(str(a.output_dir.resolve())); checks = []
    s.audit.append({'candidate_sha256': hashlib.sha256(image).hexdigest(), 'selected_presets': report['selected_presets']})

    def write(address, data):
        for off in range(0, len(data), 1024):
            v = data[off:off + 1024]
            assert s.remote.command(f'M{address + off:x},{len(v):x}:' + v.hex()) == 'OK'
        assert s.remote.memory(address, len(data)) == data
    def word(address): return int.from_bytes(s.remote.memory(address, 4), 'little')
    def ask(function, *args): return int(s.input(function, list(args))['registers']['r0'], 16)
    def touch(x, y):
        for contact in (1, 0):
            packet = bytearray(60); struct.pack_into('<I', packet, 0, 1)
            packet[8], packet[9] = contact, 1; struct.pack_into('<2H', packet, 0x12, x, y)
            s.input(0x103CE7E6, [('scratch', 0)], payload=packet); s.run_for(.25)
    def go(row):
        """Direction keys until the row of the Advanced page has the focus, as on the camera."""
        for _ in range(8):
            if sum(cursor(objects[ADVANCED_PAGE])) == row: return
            s.input(0x103CE96E, [KEY_DOWN], seconds=15); s.run_for(.8)
        raise AssertionError(f'row {row} does not take the focus')
    def open_help(row, name):
        """The help of a row opens by touch and closes again."""
        go(row); touch(*HELP)
        for _ in range(12):
            if ask(CURRENT) == objects[HELP_PAGE]: break
            s.run_for(.25)
        assert ask(CURRENT) == objects[HELP_PAGE], name + ': the help does not open'
        wait_built(s, objects[HELP_PAGE]); frame(name); back_to_advanced()
    def cursor(page): return struct.unpack('<2H', s.remote.memory(page + 22, 4))      # line on screen, first row
    def activate(page, ident, opens=None):
        """Focus a row and touch it, until `opens` (a page number) is on screen."""
        for _ in range(20):
            s.input(0x1045D54C, [page, ident]); s.run_for(.5)
            line, first = cursor(page)
            if word(word(word(page + 40) + 12) + 28 * (line + first) + 24) == ident: break
        else:
            raise AssertionError(f'row {ident:#x} does not take the focus')
        left, top, right, bottom = struct.unpack('<4h', s.remote.memory(word(word(word(page + 40) + 4) + 4) + 8 * line, 8))
        for _ in range(3):
            touch((left + right) // 2, (top + bottom) // 2)
            if opens is None or ask(CURRENT) == objects[opens]: break
            s.run_for(.5)
        if opens is not None:
            assert ask(CURRENT) == objects[opens], f'{ident:#x} did not open page {opens:#x}'
            wait_built(s, objects[opens])
    def frame(name):
        samples = []
        for _ in range(4):
            s.run_for(.25); raw = (s.graphics / 'gui-latest.ppm').read_bytes()
            pixels = raw.split(b'\n', 3)[3]
            samples.append((sum(min(pixels[j:j + 3]) >= 190 for j in range(0, len(pixels), 3)), len(samples), raw))
        white, _, raw = max(samples, key=lambda x: x[:2])
        (s.out / (name + '.png')).write_bytes(png_from_ppm(raw))
        assert white > 500, name
        s.audit.append({'frame': name, 'white_pixels': white})
        return raw.split(b'\n', 3)[1:]
    def label(raw, page, line):
        """Shape of a row's text: pixels nearer its colour than the background, so the focus does not matter."""
        size, _, pixels = raw; width = int(size.split()[0])
        left, top, right, bottom = struct.unpack('<4h', s.remote.memory(word(word(word(page + 40) + 4) + 8) + 8 * line, 8))
        at = (top * width + right - 1) * 3; back = pixels[at:at + 3]
        away = [sum(abs(a - b) for a, b in zip(pixels[at:at + 3], back))
                for y in range(top, bottom) for at in range((y * width + left) * 3, (y * width + right) * 3, 3)]
        return [2 * d > max(away) for d in away]
    def different(raw, page, one, other):
        """Two rows must not show the same text (a text ID of ours drawn as the stock text it looks like).

        The same text gives 0, "10 bit" and " 8 bit" 0.3."""
        a, b = label(raw, page, one), label(raw, page, other)
        share = sum(x != y for x, y in zip(a, b)) / max(1, sum(x or y for x, y in zip(a, b)))
        s.audit.append(dict(rows=[one, other], different=round(share, 3)))
        assert share > .1, f'rows {one} and {other} show the same text'
    def expect(name, chosen):
        """The choice, the setting as stock reads it and the value the camera keeps."""
        block = word(int(menu['state_anchor'], 16))
        choice = word(block + control['state_offset']) if block and word(block + 56) == 0x5A33534E else ui.EIGHT
        setting, stored = ask(SETTINGS_READ, ui.DEPTH_KEY), word(DEPTH_CELL)
        assert (choice, setting, stored) == (chosen, 1 - chosen, 1), (name, choice, setting, stored)
        checks.append(dict(step=name, choice=choice, setting=setting, stored=stored))
    def expect_nlog(name, chosen, usable):
        """The same for N-Log, and whether its row can be used."""
        block = word(int(menu['state_anchor'], 16))
        choice = word(block + nlog['state_offset']) if block and word(block + 56) == 0x5A33534E else nl.OFF
        got = (choice, ask(SETTINGS_READ, nl.KEY), word(NLOG_CELL), ask(nl.ENABLED))
        assert got == (chosen, chosen, nl.OFF, usable), (name, got)
        checks.append(dict(step=name, nlog=choice, setting=got[1], stored=got[2], usable=got[3]))
    def back_to_advanced():
        for _ in range(3):
            if ask(CURRENT) == objects[ADVANCED_PAGE]: break
            touch(*BACK); s.run_for(1)
        assert ask(CURRENT) == objects[ADVANCED_PAGE], 'not back on the Advanced page'
        wait_built(s, objects[ADVANCED_PAGE], 2)
    def grey_row(name):
        """The N-Log row at 8 bit: neither OK nor touch opens its page, but its help opens."""
        different(frame(name), objects[ADVANCED_PAGE], 2, 3); go(nl.ROW)
        s.input(0x103CE96E, [KEY_OK], seconds=15); s.run_for(1); frame(name + '-ok')
        assert ask(CURRENT) == objects[ADVANCED_PAGE], 'OK opens the grey row'
        activate(objects[ADVANCED_PAGE], nl.ROW_ID); s.run_for(1); frame(name + '-touched')
        assert ask(CURRENT) == objects[ADVANCED_PAGE] and not word(POPUP_OPEN), 'touch opens the grey row'
        open_help(nl.ROW, name + '-help')
    def nlog_steps():
        """From the Advanced page at 10 bit, and back to it; N-Log stays on."""
        expect_nlog('20-nlog-off', nl.OFF, 1); different(frame('20-nlog-off'), objects[ADVANCED_PAGE], 2, 3)
        activate(objects[ADVANCED_PAGE], nl.ROW_ID, NLOG_PAGE)
        assert word(objects[NLOG_PAGE] + 40) == nl.OPTIONS and sum(cursor(objects[NLOG_PAGE])) == 1
        different(frame('21-nlog-options'), objects[NLOG_PAGE], 0, 1); back_to_advanced()
        open_help(nl.ROW, '22-nlog-help')
        activate(objects[ADVANCED_PAGE], nl.ROW_ID, NLOG_PAGE)
        write(save, SAVED); activate(objects[NLOG_PAGE], nl.OPTION_IDS[0]); s.run_for(1); write(save, original)
        assert not word(POPUP_OPEN), 'a popup after a saved choice'
        assert ask(CURRENT) == objects[ADVANCED_PAGE], 'after On'
        expect_nlog('23-nlog-on', nl.ON, 1); wait_built(s, objects[ADVANCED_PAGE], 2); frame('23-nlog-on')
        activate(objects[ADVANCED_PAGE], nl.ROW_ID, NLOG_PAGE); assert sum(cursor(objects[NLOG_PAGE])) == 0
        activate(objects[NLOG_PAGE], nl.OPTION_IDS[1]); popup('24-nlog-not-saved'); expect_nlog('24-nlog-not-saved', nl.OFF, 1)
        assert ask(CURRENT) == objects[ADVANCED_PAGE], 'after Off'
        wait_built(s, objects[ADVANCED_PAGE], 2); activate(objects[ADVANCED_PAGE], nl.ROW_ID, NLOG_PAGE)
        write(save, SAVED); activate(objects[NLOG_PAGE], nl.OPTION_IDS[0]); s.run_for(1); write(save, original)
        expect_nlog('25-nlog-on', nl.ON, 1); back_to_advanced()
    def iso_limits():
        """The lowest auto ISO is 800 with N-Log, 100 without."""
        context, listed, out = (MADE_UP_FRAME + at for at in (0x3000, 0x3040, 0x3100))
        parts = [(MADE_UP_FRAME + nl.FRAME_NLOG, 1), (MADE_UP_FRAME + nl.FRAME_AUTO_ISO, 0x20), (MADE_UP_FRAME + 0x2CB0, 8),
                 (context, 4), (listed + nl.EXPOSURE_FRAME, 8), (out, 8)]
        kept = [(address, s.remote.memory(address, size)) for address, size in parts]
        write(context, struct.pack('<I', listed)); write(listed + nl.EXPOSURE_FRAME, struct.pack('<2I', MADE_UP_FRAME, 0))
        for mode in (0x1D, 0x1E, 0x1F, 0x20):
            for in_nlog in (0, 1):
                for highest in (0x600, 0x9C0):                    # Maximum sensitivity 800 and 6400
                    fields = bytearray(0x20); fields[0] = 1; fields[nl.FRAME_MODE - nl.FRAME_AUTO_ISO] = mode
                    fields[nl.FRAME_MOVIE - nl.FRAME_AUTO_ISO] = 1
                    write(MADE_UP_FRAME + nl.FRAME_AUTO_ISO, bytes(fields)); write(MADE_UP_FRAME + nl.FRAME_NLOG, bytes((in_nlog,)))
                    write(MADE_UP_FRAME + 0x2CB0, struct.pack('<2I', 0xC0, highest)); write(out, bytes(8))
                    ask(nl.ISO_LIMITS, context, out)
                    got = struct.unpack('<2I', s.remote.memory(out, 8))
                    assert got == ((max(highest, nl.ISO_1600), nl.ISO_800) if in_nlog else (highest, 0x3C0)), (mode, in_nlog, got)
                    checks.append(dict(step='iso-limits', mode=mode, nlog=in_nlog, highest=got[0], lowest=got[1]))
        for address, data in kept: write(address, data)
    def popup(name):
        for _ in range(20):
            if word(POPUP_OPEN): break
            s.run_for(.25)
        else:
            raise AssertionError(name + ': no popup')
        frame(name)
        for _ in range(60):                                       # stock closes it by itself after ten seconds
            if not word(POPUP_OPEN): break
            s.run_for(.5)
        assert not word(POPUP_OPEN), name + ': the popup stays'
        s.run_for(1)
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
        objects = {index: ask(PAGE_GET, 2, index) for index in (SETUP_PAGE, HDMI_PAGE, ADVANCED_PAGE, OPTION_PAGE, NLOG_PAGE, HELP_PAGE)}
        s.input(0x1045F732, [2, SETUP_PAGE]); s.run_for(.5); wait_built(s, objects[SETUP_PAGE])
        rows = word(objects[SETUP_PAGE] + 40)
        hdmi = next(word(word(rows + 12) + 28 * i + 24) for i in range(word(rows + 20) & 0xFFFF)
                    if word(word(rows + 12) + 28 * i) == ui.HDMI)
        activate(objects[SETUP_PAGE], hdmi, HDMI_PAGE); frame('01-hdmi')
        activate(objects[HDMI_PAGE], ADVANCED_ROW, ADVANCED_PAGE); different(frame('02-advanced-8bit'), objects[ADVANCED_PAGE], 0, 2)
        expect('02-advanced-8bit', ui.EIGHT)
        if nlog: expect_nlog('02-advanced-8bit', nl.OFF, 0); grey_row('10-nlog-grey')
        activate(objects[ADVANCED_PAGE], ui.ROW_ID, OPTION_PAGE); different(frame('03-options'), objects[OPTION_PAGE], 0, 1)
        assert sum(cursor(objects[OPTION_PAGE])) == 0
        touch(*BACK); s.run_for(1); assert ask(CURRENT) == objects[ADVANCED_PAGE]
        wait_built(s, objects[ADVANCED_PAGE], 2)
        open_help(ui.ROW, '04-help')
        activate(objects[ADVANCED_PAGE], ui.ROW_ID, OPTION_PAGE)
        save = int(menu['functions']['cfg_write'], 16) & ~1
        original = s.remote.memory(save, 4)
        write(save, SAVED)
        activate(objects[OPTION_PAGE], ui.OPTION_IDS[1]); popup('05-popup-10bit')
        write(save, original)
        expect('05-popup-10bit', ui.TEN)
        assert ask(CURRENT) == objects[ADVANCED_PAGE], 'after the choice'
        wait_built(s, objects[ADVANCED_PAGE], 2); frame('06-advanced-10bit')
        if nlog: nlog_steps(); iso_limits()
        activate(objects[ADVANCED_PAGE], ui.ROW_ID, OPTION_PAGE); frame('07-options-10bit')
        assert sum(cursor(objects[OPTION_PAGE])) == 1
        # What the camera would read with a 10-bit display in movie mode (written by this tool).
        obj = word(HDMI_OBJECT); assert 0xC1800000 <= obj < 0xC4000000, hex(obj)
        faked = [(HDMI_CELL, b'\1\0\0\0'), (MOVIE_CELL, b'\1\0\0\0'), (obj + OBJECT_READY, b'\1'), (DISPLAY_10BIT, b'\1'),
                 (SERVICE_PHASE, b'\1')]
        kept = [(address, s.remote.memory(address, len(v))) for address, v in faked]
        for address, v in faked: write(address, v)
        assert ask(PREDICATE, 0x10) == 1
        write(DISPLAY_10BIT, b'\0'); assert ask(PREDICATE, 0x10) == 0
        for address, v in kept: write(address, v)
        assert ask(PREDICATE, 0x10) == 0
        activate(objects[OPTION_PAGE], ui.OPTION_IDS[0]); popup('08-popup-not-saved')
        expect('08-popup-not-saved', ui.EIGHT)
        assert ask(CURRENT) == objects[ADVANCED_PAGE], 'after the choice'
        wait_built(s, objects[ADVANCED_PAGE], 2); frame('09-advanced-8bit')
        if nlog: expect_nlog('09-advanced-8bit', nl.ON, 0); grey_row('26-nlog-on-grey')
        s.audit.append(dict(hdmi_10bit=checks, language=a.language, hdmi_signal_verified=False))
        s.write_audit()
        print('PASS HDMI output data depth' + (' and N-Log:' if nlog else ':'), a.language, flush=True)
    finally:
        s.close()


if __name__ == '__main__':
    main()
