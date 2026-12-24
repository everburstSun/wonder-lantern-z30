# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Wonder Lantern Z30 contributors
# https://github.com/WonderLantern/wonder-lantern-z30
"""HDMI 10-bit test feature (features/video/hdmi_10bit*.py, docs/hdmi-10bit.md).

The built images run under Unicorn with the stock settings read, the stock predicate
0x10463AFA, the stock HDMI mode code and the stock code that describes an HDMI frame; only
drawing, the menu page calls, the driver call 0x103C50E8(mode, depth), the lookup of a
frame's address and the card file calls are replaced and recorded.
"""
import struct
import sys
import tempfile
import unittest
from pathlib import Path

try:
    from unicorn import UC_ARCH_ARM, UC_HOOK_CODE, UC_MODE_THUMB, Uc
    from unicorn import arm_const as ac
except ImportError:                                   # pragma: no cover
    Uc = None

from z30_extensions.build import EXPERIMENTAL_FEATURES, build, resolve_presets
from z30_extensions.container import extract_eg
from z30_extensions.features.menu.layout import MAGIC, STATE_ANCHOR
from z30_extensions.features.research.nlog_trial import GETTER
from z30_extensions.features.menu import config_store as store
from z30_extensions.features.menu.layout import SUCCESS
from z30_extensions.features.video import hdmi_10bit as h10
from z30_extensions.features.video import hdmi_10bit_dump as dump
from z30_extensions.features.video import hdmi_10bit_ui as ui
from z30_extensions.platform.z30_120 import BASE, SCATTER

SOURCE = Path(__file__).resolve().parents[1] / 'Z_30_0120.bin'
SETTINGS_READ = 0x10465984
PREDICATE = 0x10463AFA
SELECT_MODE, SET_MODE = 0x10455442, 0x103C50E8        # () -> mode; (mode, depth): the HDMI driver
PAGE_OPEN, PAGE_FOCUS = 0x1045F732, 0x1045D54C
DEPTH_CELL, MOVIE_CELL, HDMI_CELL = 0xC2536890, 0xC25018F0, 0xC2525260   # stored settings
SERVICE_PHASE = 0xC181F6FC
DISPLAY_10BIT = 0xC1D4B128 + 0x80                     # what the connected display reported
HDMI_OBJECT = 0xC1807F10 + 0x18
RETURN, STACK, STATE, OBJECT = 0x10000010, 0xC30F0000, 0xC3010000, 0xC3030000
CONTROL, FRAME, TOKEN = 0xC3040000, 0xC3050000, 0xC3050100
DESCRIBE_NUMBERED, FRAME_ADDRESS = 0x10146174, 0x100CC842     # (control, number, frame, token); (pool, number, out)
POOL_ID = 0xC266488C + 0x30
STAGE = 0xC2346D5C                                    # the live-view stage block 0x1009A3C6 fills
LINE_DRIVER = (0x10204B7C, 0x1020182C, 0x10199ECA, 0x10199E0A)    # cache, table to the driver, event flags
BLOCK = 0xC2B00000                                    # a picture quality block for the save tests
NEXT_CLASS = h10.POOL + h10.POOL_FRAMES * h10.POOL_FRAME      # the camera screen's frames
SAVED = ('R4', 'R5', 'R6', 'R7', 'R8', 'R9', 'R10', 'R11')


class PresetTests(unittest.TestCase):
    def test_opt_in_only_and_not_with_net_priority(self):
        self.assertIn('hdmi-10bit', EXPERIMENTAL_FEATURES)
        self.assertNotIn('hdmi-10bit', resolve_presets('full')[1])
        self.assertEqual(resolve_presets('hdmi-10bit')[1], ['hdmi-10bit'])
        self.assertIn('hdmi-10bit', resolve_presets(['full', 'hdmi-10bit'])[1])
        with self.assertRaisesRegex(ValueError, 'choose one'):
            resolve_presets(['hdmi-10bit', 'net-priority'])

    def test_labels_are_short_enough_and_in_the_stock_fonts(self):
        from z30_extensions.features.menu.text import check_glyphs, utf16_label
        for english, (hans, hant) in ui.TRANSLATIONS.items():
            check_glyphs(english, hans, hant)
            utf16_label(hans), utf16_label(hant)
        self.assertLessEqual(max(map(len, ui.VALUES)), 6)     # longer ones are cut off on screen


class Camera:
    """One built image with the menu state block in place and the camera settings as RAM."""
    QUIET = (0x104B5E30, 0x103C521A, 0x10484BDC, 0x10484E28)      # drawing and colour range

    def __init__(self, image, report):
        self.control = report['features']['hdmi_10bit_control']
        self.fn = {k: int(v, 16) & ~1 for k, v in {**report['features']['menu_framework']['functions'],
                                                   **self.control['functions']}.items()}
        self.ids = report['features']['menu_framework']['control_identifiers'][str(ui.PAGE_INDEX)]
        u = self.u = Uc(UC_ARCH_ARM, UC_MODE_THUMB)
        u.mem_map(BASE, (len(image) + 0xFFFF) & ~0xFFFF)
        u.mem_write(BASE, image)
        u.mem_map(0xC1800000, 0x01400000)
        u.mem_map(0xC3000000, 0x00100000)
        self.put(STATE_ANCHOR + 16, STATE)
        self.put(STATE + 56, MAGIC)
        self.state = STATE + self.control['state_offset']
        self.page = STATE + self.control['page_offset']
        self.put(HDMI_OBJECT, OBJECT)
        self.put(DEPTH_CELL, h10.DEPTH_8)
        self.put(SERVICE_PHASE, 1)
        self.slots, self.calls, self.ready = {}, [], 1

        def stub(address, action):
            def run(uc, at, size, _):
                value = action(*(uc.reg_read(r) for r in (ac.UC_ARM_REG_R0, ac.UC_ARM_REG_R1, ac.UC_ARM_REG_R2)))
                uc.reg_write(ac.UC_ARM_REG_R0, value or 0)
                uc.reg_write(ac.UC_ARM_REG_PC, uc.reg_read(ac.UC_ARM_REG_LR))
            u.hook_add(UC_HOOK_CODE, run, begin=address, end=address)

        stub(self.fn['text'], lambda record, slot, _: self.slots.__setitem__(slot, self.string(record)))
        stub(PAGE_OPEN, lambda kind, index, _: self.calls.append(('page', kind, index)))
        stub(PAGE_FOCUS, lambda page, ident, _: self.calls.append(('focus', page, ident)))
        stub(ui.REDRAW, lambda check, a, b: self.calls.append(('redraw', check, a, b)))
        stub(ui.OUTPUT_READY, lambda *_: self.ready)
        stub(SELECT_MODE, lambda kind, *_: self.calls.append(('select', kind)) or 0x10)
        stub(SET_MODE, lambda mode, depth, _: self.calls.append(('driver', mode, depth)))
        self.frame_step, self.frame_base = h10.POOL_FRAME, h10.POOL
        stub(FRAME_ADDRESS, lambda _, number, out: self.u.mem_write(
            out, struct.pack('<2I', self.frame_base + number * self.frame_step, self.frame_step)) or 1)
        for quiet in self.QUIET:
            stub(quiet, lambda *_: OBJECT)
        self.files, self.cleaned, self.open_result, self.write_result, self.close_result = {}, [], SUCCESS, 0, SUCCESS
        self.writes_left = None                               # card full after this many writes
        stub(store.SET_PATH, lambda obj, path, _: setattr(self, 'path', bytes(u.mem_read(path, 32)).split(b'\0')[0].decode()))
        stub(store.OPEN, self.open_file)
        stub(store.CACHE_CLEAN, lambda address, size, _: self.cleaned.append((address, size)))
        stub(store.CLOSE, lambda *_: self.calls.append(('close',)) or self.close_result)
        stub(store.FD_WRITE, self.write_file)

    def open_file(self, obj, mode, _):
        self.calls.append(('open', self.path, mode))
        assert self.word(obj + 8) == 0xFFFFFFFF
        if self.open_result == SUCCESS:
            self.files[self.path] = bytearray()
            self.put(obj + 8, 7)
        return self.open_result

    def write_file(self, number, data, size):
        assert number == 7 and 0 < size <= dump.CHUNK
        if self.writes_left == 0:
            self.put(self.u.reg_read(ac.UC_ARM_REG_R3), size // 2)        # short, no error code
            return 0
        if self.writes_left is not None:
            self.writes_left -= 1
        self.files[self.path] += self.u.mem_read(data, size)
        self.put(self.u.reg_read(ac.UC_ARM_REG_R3), size)             # the count alone does not show an error code
        return self.write_result

    def put(self, address, value):
        self.u.mem_write(address, struct.pack('<I', value & 0xFFFFFFFF))

    def word(self, address):
        return struct.unpack('<I', self.u.mem_read(address, 4))[0]

    def string(self, record):
        return bytes(self.u.mem_read(self.word(record), 32)).split(b'\0')[0].decode('ascii')

    def display(self, connected, takes_10bit=0, movie=1):
        self.put(HDMI_CELL, connected)
        self.put(MOVIE_CELL, movie)
        self.u.mem_write(OBJECT + 0x2BC, bytes([connected]))
        self.u.mem_write(DISPLAY_10BIT, bytes([takes_10bit]))

    def live_view(self, movie=1, size=1, rate=2, hdmi=1, magnified=0, depth=0, rect=(0, 0, 1920, 1080), layout=None):
        """Fill the live-view control block as stock would for these camera settings."""
        block = bytearray(0x3000)
        block[h10.MOVIE], block[h10.MAGNIFIED], block[h10.OUTPUTS] = movie, magnified, 1 | hdmi << 2
        block[h10.FRAME_SIZE], block[h10.FRAME_RATE], block[h10.FRAME_DEPTH] = size, rate, depth
        struct.pack_into('<4h', block, h10.HDMI_RECT, *rect)
        self.u.mem_write(CONTROL, bytes(block))
        self.put(POOL_ID, 0x1D0000)
        self.put(h10.LAYOUT, (5 if size == 2 else 4) if layout is None else layout)
        self.frame_step = 0xC6CC00 if size == 2 else h10.POOL_FRAME

    def depth(self):
        return self.u.mem_read(CONTROL + h10.FRAME_DEPTH, 1)[0]

    def guard(self):
        """Inside 0x10191998: r4 the control block; stops where stock code goes on."""
        u = self.u
        u.mem_write(CONTROL + 0x3EC, b'\x21\x22\x23')              # what the displaced instructions load
        kept = {ac.UC_ARM_REG_R4: CONTROL, ac.UC_ARM_REG_SP: STACK, **{getattr(ac, f'UC_ARM_REG_R{i}'): 0xA0000000 + i
                for i in (5, 6, 7, 8, 9, 10, 11)}}
        for reg, value in kept.items():
            u.reg_write(reg, value)
        u.emu_start(h10.GUARD_SITE | 1, h10.GUARD_RESUME, count=10_000)
        assert u.reg_read(ac.UC_ARM_REG_PC) == h10.GUARD_RESUME
        assert all(u.reg_read(reg) == value for reg, value in kept.items())
        assert [u.reg_read(r) for r in (ac.UC_ARM_REG_R1, ac.UC_ARM_REG_R0, ac.UC_ARM_REG_R2)] == [0x21, 0x22, 0x23]
        return self.depth()

    def frame(self, number):
        """Describe HDMI frame `number`: the 0x68 stock bytes and the address kept for it."""
        self.u.mem_write(FRAME, bytes(0x100))
        self.u.mem_write(TOKEN, bytes(8))
        self.u.reg_write(ac.UC_ARM_REG_R3, TOKEN)
        self.call(DESCRIBE_NUMBERED, CONTROL, number, FRAME)
        return bytes(self.u.mem_read(FRAME, 0x68)), self.word(TOKEN)

    def call(self, address, *args):
        u = self.u
        for i, name in enumerate(SAVED):
            u.reg_write(getattr(ac, 'UC_ARM_REG_' + name), 0xA0000000 + i)
        for reg, value in zip((ac.UC_ARM_REG_R0, ac.UC_ARM_REG_R1, ac.UC_ARM_REG_R2), args):
            u.reg_write(reg, value)
        u.reg_write(ac.UC_ARM_REG_SP, STACK)
        u.reg_write(ac.UC_ARM_REG_LR, RETURN | 1)
        u.emu_start(address | 1, RETURN, count=200_000)
        assert u.reg_read(ac.UC_ARM_REG_PC) == RETURN, hex(u.reg_read(ac.UC_ARM_REG_PC))
        assert u.reg_read(ac.UC_ARM_REG_SP) == STACK
        for i, name in enumerate(SAVED):
            assert u.reg_read(getattr(ac, 'UC_ARM_REG_' + name)) == 0xA0000000 + i, name
        return u.reg_read(ac.UC_ARM_REG_R0)

    def choose(self, row):
        """OK on a row of the page."""
        self.calls = []
        self.u.mem_write(self.page + 22, struct.pack('<2H', row, 0))
        self.call(self.fn['hdmi10_action'], self.page, 0x27E)

    def rows(self):
        c = self.control['text_slots']
        return [(self.slots[c['labels'] + i], self.slots[c['marks'] + i]) for i in range(ui.ROWS)]


class LayerCamera(Camera):
    """With the stock table of display layers instead of its stub, and initialized data in place."""
    QUIET = Camera.QUIET[1:]

    def __init__(self, image, report):
        super().__init__(image, report)
        load_data(self, image)


def load_data(cam, image):
    source, destination, length, _ = SCATTER
    cam.u.mem_write(destination, image[source - BASE:source - BASE + length])
    cam.put(STATE_ANCHOR + 16, STATE)


@unittest.skipUnless(Uc and SOURCE.exists(), 'needs unicorn and Z_30_0120.bin')
class CodeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.stock = extract_eg(SOURCE.read_bytes())
        cls.solo = build(cls.stock, 'hdmi-10bit')
        cls.m900 = build(cls.stock, ['m900', 'hdmi-10bit'])

    def cameras(self):
        for name, built in (('alone', self.solo), ('with m900', self.m900)):
            with self.subTest(build=name):
                yield name, Camera(*built)

    def test_the_nine_edits(self):
        for _, report in (self.solo, self.m900):
            named = [e for e in report['edits'] if e['name'].startswith('hdmi-10bit')]
            self.assertEqual([int(e['offset'], 16) + BASE for e in named], sorted((
                GETTER, h10.LINES_SITE, h10.FRAME_HOOK, h10.GUARD_SITE, h10.SET_OUTPUT, h10.LIST_SITE, h10.REQUEST_SITE,
                h10.ICONS_SITE, h10.SETTINGS_SITE)))
            self.assertEqual(len([e for e in report['edits'] if int(e['offset'], 16) + BASE == GETTER]), 1)
        self.assertIsNone(self.solo[1]['features']['hdmi_10bit']['chained'])
        self.assertEqual(self.m900[1]['features']['hdmi_10bit']['chained'],
                         self.m900[1]['features']['m900']['read_hook'])

    def test_the_row_changes_one_key_and_never_the_stored_value(self):
        for name, cam in self.cameras():
            cam.display(1)
            before = bytes(cam.u.mem_read(0xC2500000, 0x40000))
            for on in (0, 1, 2, 0):
                cam.put(cam.state, on)
                self.assertEqual(cam.call(SETTINGS_READ, h10.DEPTH_KEY), h10.DEPTH_10 if on else h10.DEPTH_8)
                self.assertEqual(cam.call(SETTINGS_READ, 0x188C), 1)
                self.assertEqual(cam.call(SETTINGS_READ, 0x3500), 1)
                self.assertEqual(cam.call(SETTINGS_READ, 0x11A3), 1 if name == 'with m900' else 0)
            self.assertEqual(bytes(cam.u.mem_read(0xC2500000, 0x40000)), before)

    def test_before_the_menu_state_exists_the_read_is_stock(self):
        for _, cam in self.cameras():
            cam.put(cam.state, 1)
            cam.put(STATE_ANCHOR + 16, 0)
            self.assertEqual(cam.call(SETTINGS_READ, h10.DEPTH_KEY), h10.DEPTH_8)

    def test_a_damaged_state_word_reads_as_stock(self):
        cam = Camera(*self.solo)
        for value in (3, 0xFFFFFFFF):
            cam.put(cam.state, value)
            self.assertEqual(cam.call(SETTINGS_READ, h10.DEPTH_KEY), h10.DEPTH_8)

    def test_the_stock_predicate_needs_the_row_the_display_and_movie_mode(self):
        for _, cam in self.cameras():
            for on in (0, 1, 2):
                for takes in (0, 1):
                    for movie in (0, 1):
                        cam.put(cam.state, on)
                        cam.display(1, takes, movie)
                        self.assertEqual(cam.call(PREDICATE, 0x10), int(on != 0 and takes and movie), (on, takes, movie))

    def test_a_choice_sets_the_hdmi_mode_as_the_stock_rows_do(self):
        for _, cam in self.cameras():
            cam.display(1, takes_10bit=1)
            for row, depth in ((ui.OUTPUT_ONLY, 1), (ui.FRAMES, 1), (ui.OFF, 0)):
                cam.choose(row)
                self.assertEqual(cam.word(cam.state), row)
                driver = [] if row == ui.FRAMES else [('driver', 0x10, depth)]      # already at 10-bit
                self.assertEqual(cam.calls, [('select', 1), *driver,
                                             ('redraw', ui.REDRAW_CHECK, 3, 7), ('page', 2, ui.PAGE_INDEX),
                                             ('focus', cam.page, cam.ids[row])])
                self.assertEqual(cam.word(ui.OUTPUT_STATE + 0x3C), depth)
                self.assertEqual([v for _, v in cam.rows()[ui.OUTPUT:]], ['10-bit', 'Output'] if depth else ['8-bit', 'No'])

    def test_an_8bit_display_stays_at_8bit(self):
        cam = Camera(*self.solo)
        cam.display(1, takes_10bit=0)
        cam.choose(ui.OUTPUT_ONLY)
        self.assertIn(('driver', 0x10, 0), cam.calls)
        self.assertEqual([v for _, v in cam.rows()], ['', '*', '', 'No', '8-bit', 'No'])

    def test_without_a_display_no_hdmi_code_runs(self):
        cam = Camera(*self.solo)
        cam.display(0)
        cam.ready = 0
        for row in (ui.FRAMES, ui.OUTPUT_ONLY, ui.OFF):
            cam.choose(row)
            self.assertEqual(cam.word(cam.state), row)
            self.assertEqual([c[0] for c in cam.calls], ['page', 'focus'])
            self.assertEqual([v for _, v in cam.rows()[ui.SUPPORT:]], ['--', '--', 'No'])

    def test_the_same_choice_and_the_status_rows_only_read_again(self):
        cam = Camera(*self.solo)
        cam.display(1, takes_10bit=1)
        cam.choose(ui.FRAMES)
        for row in (ui.FRAMES, ui.SUPPORT, ui.OUTPUT):
            cam.choose(row)
            self.assertEqual(cam.word(cam.state), ui.FRAMES)
            self.assertEqual(cam.calls, [('page', 2, ui.PAGE_INDEX), ('focus', cam.page, cam.ids[row])])
        cam.choose(ui.ROWS)
        self.assertEqual(cam.calls, [])

    def test_opening_shows_the_page_and_the_root_value(self):
        cam = Camera(*self.solo)
        cam.display(1, takes_10bit=1)
        cam.u.mem_write(cam.page + 22, struct.pack('<2H', 3, 1))
        cam.call(cam.fn['hdmi10_open'])
        self.assertEqual(bytes(cam.u.mem_read(cam.page + 22, 4)), bytes(4))
        slots = cam.control['text_slots']
        self.assertEqual((cam.slots[slots['title']], cam.slots[slots['root']], cam.slots[slots['current']]),
                         (ui.TITLE, ui.TITLE, 'OFF'))
        self.assertEqual(cam.rows(), list(zip(ui.LABELS, ('*', '', '', 'Yes', '8-bit', 'No'))))
        self.assertEqual(cam.calls, [('page', 2, ui.PAGE_INDEX), ('focus', cam.page, cam.ids[0])])
        for choice, shown in ((ui.OUTPUT_ONLY, 'Output only'), (ui.FRAMES, '10-bit'), (7, 'OFF')):
            cam.put(cam.state, choice)
            cam.slots = {}
            cam.call(cam.fn['hdmi10_labels'])                 # the global refresh: its own two slots only
            self.assertEqual(cam.slots, {slots['root']: ui.TITLE, slots['current']: shown})

    def test_the_stock_mode_function_is_unchanged_but_counted(self):
        for _, cam in self.cameras():
            plain = Camera(self.stock, self.solo[1])          # the same calls in the stock image
            for step, args in enumerate(((0x10, 0), (0x10, 1), (0x10, 1), (5, 1), (0x42, 0))):
                cam.calls, plain.calls = [], []
                self.assertEqual(cam.call(h10.SET_OUTPUT, *args), plain.call(h10.SET_OUTPUT, *args), args)
                self.assertEqual(cam.calls, plain.calls, args)
                self.assertEqual(cam.word(cam.state + ui.REQUESTS), (0, 1, 2, 3, 3)[step])
                block = (ui.OUTPUT_STATE, 0x60)
                self.assertEqual(cam.u.mem_read(*block), plain.u.mem_read(*block))

    def test_menu_time_8bit_keeps_what_live_view_asked_for(self):
        cam = Camera(*self.solo)
        cam.display(1, takes_10bit=1)
        cam.choose(ui.FRAMES)
        cam.live_view()
        cam.frame(0)
        cam.put(SERVICE_PHASE, 4)                             # live-view service stopped: stock goes back to 8-bit
        cam.call(ui.APPLY_MODE, 1, 0)
        cam.choose(ui.OUTPUT)
        self.assertEqual([v for _, v in cam.rows()], ['', '', '*', 'Yes', '8-bit', 'Frames'])
        cam.choose(ui.OFF)
        self.assertEqual([v for _, v in cam.rows()[ui.OUTPUT:]], ['8-bit', 'No'])

    # ---- the HDMI frames -------------------------------------------------------------
    def frame_end(self, frame):
        """Last byte + 1 of what the hardware writes: the chroma plane, stride x lines."""
        packed = frame[0x18:0x1A] == bytes((1, 2))
        stride, lines = struct.unpack_from('<H', frame, 0x1C)[0], struct.unpack_from('<H', frame, 0x24)[0]
        luma, chroma = struct.unpack_from('<2I', frame, 0x2C)
        return luma, luma + stride * lines, chroma, chroma + stride * lines // (1 if packed else 2)

    def test_stock_10bit_frames_do_not_fit_their_memory(self):
        """The fault this feature had on a camera, in unchanged stock code."""
        cam = Camera(self.stock, self.solo[1])
        for size, rect, over in ((1, (0, 0, 1920, 1080), 0x1E4300), (2, (0, 0, 3840, 2160), 0x7B9300)):
            for depth in (1, 0):
                cam.live_view(size=size, rate=5, rect=rect, depth=depth)
                frame, address = cam.frame(0)
                luma, luma_end, chroma, end = self.frame_end(frame)
                self.assertEqual(luma, address)
                if depth:
                    self.assertLessEqual(luma_end, chroma)
                    self.assertLessEqual(end, address + cam.frame_step)
                else:
                    self.assertGreater(luma_end, chroma)                       # the planes overlap
                    self.assertEqual(end - (address + cam.frame_step), over)   # and run into the next frame

    def test_the_frame_before_hdmi_fits_at_1080p_only(self):
        """0x10145752 (class 0x1B) in stock code: why 4K has no 10-bit frames here."""
        cam = Camera(self.stock, self.solo[1])
        per_frame = cam.word(0x11572E24 + 8)
        self.assertEqual((per_frame, cam.word(0x11572F94 + 8)), (0x1105800, 0x1105800))     # layouts 4 and 5
        for size, rect, depth, fits in ((1, (0, 0, 1920, 1080), 0, True), (2, (0, 0, 3840, 2160), 0, False),
                                        (2, (0, 0, 3840, 2160), 1, True)):
            cam.live_view(size=size, rate=5, rect=rect, depth=depth)
            cam.u.mem_write(CONTROL + 0x4D4, b'\1')                             # image area: DX
            cam.u.mem_write(FRAME, bytes(0x100))
            cam.put(FRAME + 4, TOKEN)
            cam.put(TOKEN, 0xEFC2C000)
            cam.call(0x10145752, FRAME, CONTROL, 0x1B)
            *_, end = self.frame_end(bytes(cam.u.mem_read(FRAME, 0x68)))
            self.assertEqual(end <= 0xEFC2C000 + per_frame, fits, (size, depth, hex(end)))

    def test_10bit_frames_get_memory_of_their_own(self):
        for _, cam in self.cameras():
            cam.live_view(rate=4)
            ranges = []
            for number in range(h10.POOL_FRAMES):
                frame, address = cam.frame(number)
                self.assertEqual(frame[0x18:0x1A], bytes((1, 2)))
                self.assertEqual(struct.unpack_from('<2H', frame, 0x1A), (2880, 2880))
                luma, luma_end, chroma, end = self.frame_end(frame)
                self.assertEqual((luma, chroma, luma & 0x1FF), (address, luma + h10.CHROMA_10, 0))
                self.assertLessEqual(luma_end, chroma)
                self.assertEqual(end - luma, h10.FRAME_10)
                ranges.append((luma, end))
            for luma, end in ranges:
                self.assertTrue((h10.POOL <= luma and end <= h10.POOL + 4 * h10.POOL_FRAME)
                                or (h10.SPARE <= luma and end <= h10.SPARE_END), (hex(luma), hex(end)))
                self.assertLessEqual(end, max(NEXT_CLASS, h10.SPARE_END))
            ranges.sort()
            for (_, end), (luma, _) in zip(ranges, ranges[1:]):
                self.assertLessEqual(end, luma)
            self.assertEqual(cam.word(cam.state + ui.FRAMES_BUILT), h10.POOL_FRAMES)
            self.assertEqual(cam.depth(), 0)

    def test_every_other_frame_is_described_as_stock_does(self):
        plain = Camera(self.stock, self.solo[1])
        cases = [dict(depth=1), dict(depth=1, size=2, rate=5, rect=(0, 0, 3840, 2160)), dict(hdmi=0), dict(hdmi=0, depth=1),
                 dict(movie=0), dict(movie=0, depth=1), dict(movie=2, depth=1), dict(depth=1, rect=(0, 0, 720, 480))]
        for _, cam in self.cameras():
            for case in cases:
                for number in (0, 3, 5):
                    cam.live_view(**case)
                    plain.live_view(**case)
                    self.assertEqual(cam.frame(number), plain.frame(number), (case, number))
                    self.assertEqual(cam.u.mem_read(CONTROL, 0x3000), plain.u.mem_read(CONTROL, 0x3000))
            self.assertEqual(cam.word(cam.state + ui.FRAMES_BUILT), 0)

    def test_a_10bit_frame_without_a_place_becomes_8bit(self):
        """The guard already keeps these away; the frame hook does not rely on it."""
        plain = Camera(self.stock, self.solo[1])
        cam = Camera(*self.solo)
        cases = [dict(size=2, rate=5, rect=(0, 0, 3840, 2160)), dict(size=2, rate=5), dict(layout=2), dict(layout=3),
                 dict(rect=(0, 0, 1922, 1080)), dict(rect=(0, 0, 1920, 1082)), dict(rect=(8, 0, 0, 1080))]
        for case in cases:
            cam.live_view(**case)
            plain.live_view(**{**case, 'depth': 1})
            self.assertEqual(cam.frame(1), plain.frame(1), case)
            self.assertEqual(cam.depth(), 0)                                    # the block is put back
        for base, number in ((h10.POOL + 0x200, 0), (h10.POOL - h10.POOL_FRAME, 0), (h10.POOL, 6)):
            cam.live_view()
            plain.live_view(depth=1)
            cam.frame_base = plain.frame_base = base
            self.assertEqual(cam.frame(number), plain.frame(number), hex(base))
        self.assertEqual(cam.word(cam.state + ui.FRAMES_BUILT), 0)

    def test_the_guard_allows_10bit_frames_in_1080p_movie_mode_only(self):
        for _, cam in self.cameras():
            for choice in (ui.OFF, ui.OUTPUT_ONLY, ui.FRAMES, 3):
                cam.put(cam.state, choice)
                for case, allowed in ((dict(), 1), (dict(rate=6), 1), (dict(size=2, rate=5), 0), (dict(rate=1), 0),
                                      (dict(rate=0), 0), (dict(movie=0), 0), (dict(hdmi=0), 0), (dict(magnified=1), 0)):
                    cam.live_view(**case)
                    self.assertEqual(cam.guard(), 0 if allowed and choice == ui.FRAMES else 1, (choice, case))
                    cam.live_view(**case, depth=1)
                    cam.guard()
                    before = bytes(cam.u.mem_read(CONTROL, 0x3000))
                    self.assertEqual(cam.guard(), 1)
                    self.assertEqual(bytes(cam.u.mem_read(CONTROL, 0x3000)), before)
            cam.put(STATE_ANCHOR + 16, 0)                     # before the menu state exists
            cam.live_view()
            self.assertEqual(cam.guard(), 1)

    def between(self, cam, start, end, **regs):
        """Run from start to end inside one stock function; returns the registers asked for as they are then."""
        cam.u.reg_write(ac.UC_ARM_REG_SP, STACK)
        for name, value in regs.items():
            cam.u.reg_write(getattr(ac, 'UC_ARM_REG_' + name), value)
        cam.u.emu_start(start | 1, end, count=10_000)
        self.assertEqual(cam.u.reg_read(ac.UC_ARM_REG_PC), end)
        self.assertEqual(cam.u.reg_read(ac.UC_ARM_REG_SP), STACK)
        return lambda name: cam.u.reg_read(getattr(ac, 'UC_ARM_REG_' + name))

    def test_live_view_is_asked_for_10bit_only_with_10bit_frames(self):
        """The end of 0x104B9360; "Output only" leaves the request as at 8-bit."""
        site, resume = 0x104B93C6, h10.REQUEST_RESUME
        plain = Camera(self.stock, self.solo[1])
        for takes, stored, wanted in ((1, h10.DEPTH_10, 0), (1, h10.DEPTH_8, 1), (0, h10.DEPTH_10, 1)):
            plain.display(1, takes)
            plain.put(DEPTH_CELL, stored)
            plain.u.mem_write(FRAME, b'\xee' * 0x50)
            reg = self.between(plain, site, resume, R4=FRAME, R5=0x10, R6=TOKEN)
            stock = {h10.REQUEST_DEPTH: wanted, 'R4': FRAME, 'R5': 0, 'R6': TOKEN}
            self.assertEqual({k: reg(k) if isinstance(k, str) else plain.u.mem_read(FRAME + k, 1)[0] for k in stock}, stock)
        for _, cam in self.cameras():
            for takes in (0, 1):
                for choice in (ui.OFF, ui.OUTPUT_ONLY, ui.FRAMES, 3):
                    cam.display(1, takes)
                    cam.put(cam.state, choice)
                    cam.u.mem_write(FRAME, b'\xee' * 0x50)
                    reg = self.between(cam, site, resume, R4=FRAME, R5=0x10, R6=TOKEN)
                    request = bytearray(b'\xee' * 0x50)
                    request[h10.REQUEST_DEPTH] = 0 if takes and choice == ui.FRAMES else 1
                    self.assertEqual(bytes(cam.u.mem_read(FRAME, 0x50)), bytes(request), (takes, choice))
                    self.assertEqual((reg('R4'), reg('R5'), reg('R6')), (FRAME, 0, TOKEN))
            cam.put(DEPTH_CELL, h10.DEPTH_10)                 # the camera's own value does not reach live view either
            cam.put(cam.state, ui.OFF)
            self.between(cam, site, resume, R4=FRAME, R5=0x10, R6=TOKEN)
            self.assertEqual(cam.u.mem_read(FRAME + h10.REQUEST_DEPTH, 1)[0], 1)
            cam.put(DEPTH_CELL, h10.DEPTH_8)

    def test_the_menu_value_list_stays_as_at_8bit(self):
        """0x10463B2C hands 0x10465B3C {key, 0, number of values, pointer to {1, 0}}."""
        def listed(cam):
            got = []
            def seen(uc, *_):
                key, flag, count, values = struct.unpack('<4I', uc.mem_read(uc.reg_read(ac.UC_ARM_REG_R0), 16))
                got.append((key, flag & 0xFF, struct.unpack(f'<{count}I', uc.mem_read(values, 4 * count))))
                uc.reg_write(ac.UC_ARM_REG_PC, uc.reg_read(ac.UC_ARM_REG_LR))
            cam.u.hook_add(UC_HOOK_CODE, seen, begin=0x10465B3C, end=0x10465B3C)
            cam.call(0x10463B2C, 0x10)
            return got
        plain = Camera(self.stock, self.solo[1])
        plain.display(1, takes_10bit=1)
        self.assertEqual(listed(plain), [(h10.DEPTH_KEY, 0, (1,))])
        plain = Camera(self.stock, self.solo[1])
        plain.display(1, takes_10bit=1)
        plain.put(DEPTH_CELL, h10.DEPTH_10)
        self.assertEqual(listed(plain), [(h10.DEPTH_KEY, 0, (1, 0))])
        for _, cam in self.cameras():
            cam.display(1, takes_10bit=1)
            cam.put(cam.state, ui.FRAMES)
            self.assertEqual(cam.call(PREDICATE, 0x10), 1)
            self.assertEqual(listed(cam), [(h10.DEPTH_KEY, 0, (1,))])

    # ---- the line memory of the HDMI stage ---------------------------------------------
    def split_lines(self, cam, mode):
        """Stock 0x1009A3C6(mode): flags in the stage block, then 0x100E9CAE picks a table.

        Returns the 13 blocks as {(space, plane): how many}, the stage's 10-bit flag, the words of
        path 7 and everything the call left in the memory of the tables and of the path lists.
        """
        cam.call(0x1009A3C6, mode)
        raw = bytes(cam.u.mem_read(h10.LINES_COPY, 0x2C))
        spaces, planes, blocks = (raw[4 + 13 * i:17 + 13 * i] for i in range(3))
        used = {}
        for key, block in zip(zip(spaces, planes), blocks):
            used.setdefault(key, []).append(block)
        for key, order in used.items():
            self.assertEqual(sorted(order), list(range(len(order))), (mode, key))       # no block twice, none missing
        path7 = [int.from_bytes(cam.u.mem_read(at, size), 'little') for at, size, _, _ in h10.PATH7_LINES]
        return ({k: len(v) for k, v in used.items()}, cam.word(STAGE + h10.STAGE_10BIT), path7,
                raw + bytes(cam.u.mem_read(h10.PATH7, 0x1000)) + bytes(cam.u.mem_read(STAGE, 0x800)))

    def line_camera(self, image, report):
        """The initialized data of the firmware in place, driver calls recorded instead of run."""
        cam = Camera(image, report)
        load_data(cam, image)
        cam.sent = []
        def skip(address, record=None):
            def run(uc, *_):
                if record:
                    record(uc)
                uc.reg_write(ac.UC_ARM_REG_R0, 0)
                uc.reg_write(ac.UC_ARM_REG_PC, uc.reg_read(ac.UC_ARM_REG_LR))
            cam.u.hook_add(UC_HOOK_CODE, run, begin=address, end=address)
        for address in LINE_DRIVER:
            skip(address, lambda uc, a=address: cam.sent.append((a, uc.reg_read(ac.UC_ARM_REG_R0), uc.reg_read(ac.UC_ARM_REG_R1))))
        return cam

    def test_10bit_chroma_lines_get_enough_memory(self):
        block, lines = 0x10000, 104 * 2880                    # 104 lines at 10-bit (0x100EB2D8), 2880 bytes each
        plain = self.line_camera(self.stock, self.solo[1])
        used, ten, path7, _ = self.split_lines(plain, 7)
        self.assertEqual((used, ten), ({(0, 0): 6, (0, 1): 3, (1, 0): 1, (1, 1): 1, (1, 2): 1, (2, 0): 1}, 1))
        self.assertLess(used[0, 1] * block, lines)                                       # the green bands
        for name, built in (('alone', self.solo), ('with m900', self.m900)):
            with self.subTest(build=name):
                cam = self.line_camera(*built)
                used, ten, path7, _ = self.split_lines(cam, 7)
                self.assertEqual((used, ten), ({(0, 0): 5, (0, 1): 5, (1, 0): 1, (1, 1): 1, (1, 2): 1}, 1))
                self.assertGreaterEqual(used[0, 1] * block, lines)
                written, space, offset, read = path7
                self.assertEqual((written, space, read), (4 + 0, 0, 0x44))
                self.assertGreaterEqual(offset, lines)                                   # behind the luma lines
                self.assertLessEqual(offset + 0x2000, used[0, 0] * block)
                self.assertEqual(cam.sent, plain.sent)

    def test_every_other_mode_divides_the_lines_as_stock(self):
        plain = self.line_camera(self.stock, self.solo[1])
        cam = self.line_camera(*self.solo)
        ten_bit = set()
        for mode in range(0x18):
            stock = self.split_lines(plain, mode)
            self.split_lines(cam, 7)                          # from 10-bit to this mode
            ours = self.split_lines(cam, mode)
            if ours[1] and ours[0] == {(0, 0): 5, (0, 1): 5, (1, 0): 1, (1, 1): 1, (1, 2): 1}:
                ten_bit.add(mode)
            else:
                self.assertTrue(ours[3] == stock[3], hex(mode))
        self.assertEqual(ten_bit, {7, 9, 0xB, 0xD, 0x14, 0x15})

    # ---- the icon layer of the camera screen -------------------------------------------
    def icons(self, cam):
        """Stock 0x1046536E(0), called on the way into live view; then how the layer is drawn and shown.

        Returns the layer's two scale shifts, (pixels per line, lines) in memory as drawn, the same as
        shown, and everything the call left in the table of layers.
        """
        table = dict(zip(self.tool().NAMES, dump.REGIONS))['layers']
        cam.call(0x1046536E, 0)
        scale, memory = bytes(cam.u.mem_read(dump.ICON_SCALE, 2)), bytes(cam.u.mem_read(*table))
        layer, area, screen, size = OBJECT, OBJECT + 0x800, OBJECT + 0x810, OBJECT + 0x820
        cam.u.mem_write(layer, bytes(0x1000))
        cam.put(layer + 0x320, 720)
        cam.put(layer + 0x324, 480)
        for rect in (area, screen):
            cam.u.mem_write(rect, struct.pack('<4h', 0, 0, 720, 480))
        cam.u.reg_write(ac.UC_ARM_REG_R3, area)
        cam.u.mem_write(STACK, struct.pack('<2I', screen, size))
        cam.call(0x103C05D2, 1, 1, layer)
        shown = struct.unpack('<2H', cam.u.mem_read(layer + 0x1C, 4))
        cam.u.reg_write(ac.UC_ARM_REG_SP, STACK)
        cam.u.reg_write(ac.UC_ARM_REG_R2, shown[0] | shown[1] << 16)
        cam.u.emu_start(0x103BCEA6 | 1, 0x103BCEF6, count=100)
        self.assertEqual(cam.u.reg_read(ac.UC_ARM_REG_PC), 0x103BCEF6)
        drawn = cam.u.reg_read(ac.UC_ARM_REG_R4)
        return tuple(scale), (drawn & 0xFFFF, drawn >> 16), shown, memory

    def test_the_icon_layer_keeps_its_size_and_line_length(self):
        plain = LayerCamera(self.stock, self.solo[1])
        plain.display(1, takes_10bit=1)
        full = self.icons(plain)
        self.assertEqual(full[:3], ((0, 0), (720, 480), (720, 480)))
        plain.put(DEPTH_CELL, h10.DEPTH_10)
        self.assertEqual(self.icons(plain)[:3], ((1, 1), (368, 240), (360, 240)))       # the fault, in stock code
        for name, built in (('alone', self.solo), ('with m900', self.m900)):
            with self.subTest(build=name):
                cam = LayerCamera(*built)
                for takes in (0, 1):
                    for choice in (ui.OFF, ui.OUTPUT_ONLY, ui.FRAMES):
                        cam.display(1, takes)
                        cam.put(cam.state, choice)
                        self.assertEqual(self.icons(cam), full, choice)
                cam.u.mem_write(dump.ICON_SCALE, bytes((1, 1)))                         # halved before: put back
                self.assertEqual(self.icons(cam), full)

    # ---- the picture settings of the stage in front of HDMI --------------------------
    def settings_update(self, cam, mode):
        """Stock 0x100AAD52, run for every frame, after the stock code that notes the depth for a mode.

        Returns the depth switch in the new settings and all memory the call works on.
        """
        context, chain, area, block, tables = (0xC3060000 + 0x5000 * i for i in range(5))
        cam.u.mem_write(context, bytes(0x20000))
        cam.u.mem_write(chain, b'\xee' * 0x100)                                          # so that a missing write shows
        cam.u.mem_write(FRAME + 0xD, bytes((mode,)))
        self.between(cam, 0x100996A2, 0x10099190, R1=2, R4=context, R5=0, R6=FRAME)
        self.assertEqual(cam.u.mem_read(context + h10.CONTEXT_DEPTH, 1)[0] == h10.CONTEXT_10BIT,
                         mode in (7, 9, 0xB, 0xD, 0x11, 0x13, 0x14, 0x15, 0x16, 0x17))
        for offset, value in ((0x35C, block), (0x360, tables), (0x364, tables + 0x4800), (0x374, 1)):
            cam.put(context + offset, value)
        cam.call(0x100AAD52, context, chain, area)
        self.assertEqual(cam.word(chain + 0xA0), block + dump.QUALITY_PART)
        return cam.u.mem_read(block + dump.QUALITY_PART + 0xEA, 1)[0], bytearray(cam.u.mem_read(context, 0x20000)), block - context

    def test_the_settings_of_each_frame_keep_the_10bit_depth(self):
        plain = LayerCamera(self.stock, self.solo[1])
        for _, cam in ((n, LayerCamera(*b)) for n, b in (('alone', self.solo), ('with m900', self.m900))):
            for mode in range(0x18):
                stock, before, block = self.settings_update(plain, mode)
                ours, after, _ = self.settings_update(cam, mode)
                self.assertEqual(stock, 0)                                       # what the saved frames showed
                self.assertEqual(ours, int(mode in (7, 9, 0xB, 0xD, 0x11, 0x13, 0x14, 0x15, 0x16, 0x17)), hex(mode))
                before[block + dump.QUALITY_PART + 0xEA] = ours
                self.assertTrue(before == after, hex(mode))                      # nothing else is different

    # ---- saving the frames ------------------------------------------------------------
    def frames_in_memory(self, cam):
        """Different bytes in every region that is not in the test's RAM yet, and the layout cell."""
        for i, (address, size) in enumerate(self.regions()):
            if address >= 0xE0000000:
                low, high = address & ~0xFFF, (address + size + 0xFFF) & ~0xFFF
                cam.u.mem_map(low, high - low)
            cam.u.mem_write(address, bytes([0x11 * (i + 1)]) * 64)
            cam.u.mem_write(address + size - 64, bytes([0x11 * (i + 1) + 1]) * 64)
        cam.u.mem_write(dump.LAYOUT, bytes([4]))
        cam.put(dump.QUALITY, BLOCK + dump.QUALITY_PART + 0xC6C)

    @staticmethod
    def regions(quality=None):
        return [r if r[0] else (quality or BLOCK, r[1]) for r in dump.REGIONS]

    def test_saving_writes_every_region_and_the_footer(self):
        tool = self.tool()
        for _, cam in self.cameras():
            cam.display(1, takes_10bit=1)
            cam.choose(ui.FRAMES)
            cam.live_view()
            cam.frame(0)
            self.frames_in_memory(cam)
            cam.call(h10.SET_OUTPUT, 0x10, 0)                       # the menu's 8-bit output
            memory = [bytes(cam.u.mem_read(*r)) for r in self.regions()]
            cam.choose(ui.REQUESTED)
            self.assertEqual(cam.calls, [('open', 'A:\\HDMI10-2.BIN', store.CREATE), ('close',),
                                         ('page', 2, ui.PAGE_INDEX), ('focus', cam.page, cam.ids[ui.REQUESTED])])
            regions, status = tool.split(bytes(cam.files['A:\\HDMI10-2.BIN']))
            for name, kept in zip(regions, memory, strict=True):
                self.assertTrue(regions[name] == kept, name)         # megabytes: no assertEqual, its report takes minutes
            self.assertEqual({k: status[k] for k in ('choice', 'requests', 'frames_10bit', 'layout', 'hdmi_mode', 'hdmi_depth', 'quality')},
                             dict(choice=2, requests=1, frames_10bit=1, layout=4, hdmi_mode=0x10, hdmi_depth=0, quality=BLOCK))
            self.assertTrue([bytes(cam.u.mem_read(*r)) for r in self.regions()] == memory, 'memory changed')
            self.assertEqual(cam.cleaned[:-1], [r for r in self.regions() if 0xC1800000 <= r[0] < 0xC7A00000])
            self.assertEqual(cam.rows()[ui.REQUESTED][1], 'Saved')
            cam.call(cam.fn['hdmi10_open'])                          # the next visit shows the request again
            self.assertEqual(cam.rows()[ui.REQUESTED][1], 'Frames')

    def test_the_quality_block_is_found_or_left_out(self):
        tool = self.tool()
        cam = Camera(*self.solo)
        self.frames_in_memory(cam)
        first, second = dump.QUALITY, dump.QUALITY + dump.QUALITY_NEXT
        part, last = BLOCK + dump.QUALITY_PART + 0xC6C, dump.CACHED[0] + dump.QUALITY_SPAN
        cam.u.mem_write(part + 0xEA, bytes((1, 0, 3)))
        cam.u.mem_map(last - 0x1000, 0x1000 + dump.REGIONS[-1][1])
        for lists, found in (((part, 0), BLOCK), ((0, part), BLOCK), ((part, 5), BLOCK), ((0, 0), 0), ((0x30000000, 0), 0),
                             ((0xEFC2C000, 0), 0), ((0xC1800000, 0), 0), ((0x100, 0), 0), ((last + 0x10, 0), last - 0x1000),
                             ((last + dump.QUALITY_PART, 0), 0)):
            cam.put(first, lists[0])
            cam.put(second, lists[1])
            cam.files = {}
            cam.choose(ui.REQUESTED)
            self.assertEqual(cam.rows()[ui.REQUESTED][1], 'Saved')
            regions, status = tool.split(bytes(cam.files['A:\\HDMI10-0.BIN']))
            self.assertEqual(status['quality'], found, [hex(x) for x in lists])
            source, size = found or dump.QUALITY_NONE, dump.REGIONS[-1][1]
            self.assertTrue(regions['quality'] == bytes(cam.u.mem_read(source, size)))
            self.assertEqual(tool.quality(regions, status), dict(address=hex(part), switches=[1, 0, 3]) if found == BLOCK else
                             dict(address=hex(last + 0x10), switches=[0, 0, 0]) if found else None)

    def test_each_choice_has_its_own_file(self):
        cam = Camera(*self.solo)
        self.frames_in_memory(cam)
        for choice in (ui.OFF, ui.OUTPUT_ONLY, ui.FRAMES):
            cam.put(cam.state, choice)
            cam.choose(ui.REQUESTED)
        self.assertEqual(list(cam.files), [f'A:\\HDMI10-{i}.BIN' for i in range(3)])
        cam.put(cam.state, 3)                                        # damaged state: no file name for it
        cam.choose(ui.REQUESTED)
        self.assertEqual((len(cam.files), cam.rows()[ui.REQUESTED][1]), (3, 'Failed'))

    def test_a_failed_save_says_so_and_closes_the_file(self):
        cam = Camera(*self.solo)
        self.frames_in_memory(cam)
        for change, closed in ((dict(open_result=1), 0), (dict(write_result=5), 1), (dict(close_result=1), 1),
                               *((dict(writes_left=k), 1) for k in (0, 3, 25, 35))):
            for name, value in {**dict(open_result=SUCCESS, write_result=0, close_result=SUCCESS, writes_left=None),
                                **change}.items():
                setattr(cam, name, value)
            cam.choose(ui.REQUESTED)
            self.assertEqual((cam.rows()[ui.REQUESTED][1], cam.calls.count(('close',))), ('Failed', closed), change)
        cam.writes_left = None
        cam.choose(ui.REQUESTED)
        self.assertEqual(cam.rows()[ui.REQUESTED][1], 'Saved')
        cam.choose(ui.OUTPUT_ONLY)                                   # a new choice starts over
        self.assertEqual(cam.rows()[ui.REQUESTED][1], 'No')

    def test_the_saved_regions_are_the_frames_stock_code_describes(self):
        """Addresses and layouts of the dump and its reader against the stock frame descriptions."""
        tool = self.tool()
        plain = Camera(self.stock, self.solo[1])
        entry = plain.word(0x11572E24 + 8)
        (first, size), (second, _), *hdmi = dump.REGIONS[:4]
        self.assertEqual((plain.word(0x11572E24 + 16), second - first), (first, entry))
        self.assertEqual(plain.word(0x1157368C + 16), dump.REGIONS[4][0])
        for depth in (0, 1):
            plain.live_view(rate=5, depth=depth)
            plain.u.mem_write(FRAME, bytes(0x100))
            plain.put(FRAME + 4, TOKEN)
            plain.put(TOKEN, first)
            plain.call(0x10145752, FRAME, CONTROL, 0x1B)
            frame = bytes(plain.u.mem_read(FRAME, 0x68))
            stride, _, width, lines = struct.unpack_from('<4H', frame, 0x1A)
            luma, chroma = struct.unpack_from('<2I', frame, 0x2C)
            self.assertEqual((width, lines, stride, chroma - luma), tool.SENSOR[depth == 0])
            self.assertLessEqual(self.frame_end(frame)[3] - first, size)
        cam = Camera(*self.solo)
        cam.put(cam.state, ui.FRAMES)
        for number, (address, size) in enumerate(hdmi):
            cam.live_view()
            frame, at = cam.frame(number)
            self.assertEqual(at, address)
            self.assertLessEqual(self.frame_end(frame)[3] - at, size)
            stride, luma, chroma = struct.unpack_from('<H', frame, 0x1C)[0], *struct.unpack_from('<2I', frame, 0x2C)
            self.assertEqual((1920, 1080, stride, chroma - luma), tool.HDMI[True])

    @staticmethod
    def tool():
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
        try:
            import hdmi_10bit_frames
        except ImportError as error:                                 # numpy or Pillow missing
            raise unittest.SkipTest(str(error)) from None
        finally:
            sys.path.pop(0)
        return hdmi_10bit_frames

    def test_the_reader_finds_missing_lines(self):
        import contextlib
        import io
        import json
        from unittest import mock
        tool = self.tool()
        import numpy as np
        def pack(samples, swapped):
            a, b = samples[:, 0::2].astype(np.uint16), samples[:, 1::2].astype(np.uint16)
            three = (a >> 4, (a & 15) << 4 | b >> 8, b & 255) if swapped else (a & 255, a >> 8 | (b & 15) << 4, b >> 4)
            return np.stack(three, axis=2).astype(np.uint8).reshape(len(samples), -1)
        for swapped in (False, True):
            body = bytearray()
            for name, (address, size) in zip(tool.NAMES, dump.REGIONS, strict=True):
                region = np.zeros(size, np.uint8)
                if name == 'layers':
                    region[dump.ICON_SCALE - address:][:2] = 1, 2
                if name.startswith(('sensor', 'hdmi')):
                    width, lines, stride, offset = (tool.SENSOR if name.startswith('sensor') else tool.HDMI)[True]
                    picture = np.add.outer(np.arange(lines), np.arange(width)) + 300
                    for start in (0, offset):
                        packed = pack(picture, swapped)
                        if name == 'sensor-1' and start:
                            packed[104:120] = packed[208:224] = 0    # chroma never written
                        view = region[start:start + stride * lines].reshape(lines, stride)
                        view[:, :packed.shape[1]] = packed
                body += region.tobytes()
            body += dump.footer() + struct.pack('<8I', 2, 0xFFFFFFFF, 9, 100, 4, 0x10, 0, 0)
            with tempfile.TemporaryDirectory() as folder:
                source, out = Path(folder) / 'HDMI10-2.BIN', Path(folder) / 'out'
                source.write_bytes(body)
                with mock.patch.object(sys, 'argv', ['x', str(source), '--out', str(out)]), contextlib.redirect_stdout(io.StringIO()):
                    tool.main()
                report = json.loads((out / 'report.json').read_text())
                planes = report['planes']
                self.assertEqual(report['icon_scale'], [1, 2])
                self.assertEqual({k: v['flat_runs'] for k, v in planes.items() if v['flat_runs']},
                                 {'sensor-1-chroma': [[104, 16, 0], [208, 16, 0]]})
                self.assertEqual({v['swapped'] for v in planes.values()}, {swapped})
                self.assertEqual({v['significant_bits'] for v in planes.values()}, {12})
                self.assertEqual({k: v['zero_share'] for k, v in planes.items() if v['zero_share']},
                                 {'sensor-1-chroma': round(32 / 1050, 4)})
                self.assertTrue((out / 'hdmi-1-chroma.png').exists())
                source.write_bytes(body[:-4])
                with mock.patch.object(sys, 'argv', ['x', str(source), '--out', str(out)]), self.assertRaises(SystemExit):
                    tool.main()

    def test_the_reader_counts_significant_bits(self):
        tool = self.tool()
        import numpy as np
        ramp = np.arange(4096, dtype=np.uint16)
        self.assertEqual([tool.significant_bits(x) for x in (ramp, ramp & 0xFFC, ramp & 0xFF0, ramp[:16] & 0xFFC, ramp * 0)], [12, 10, 8, 10, 0])

    def test_the_camera_starts_at_stock(self):
        report = self.solo[1]['features']
        self.assertIsNone(report['hdmi_10bit_control']['settings_file'])
        self.assertFalse(report['hdmi_10bit']['saved'])


if __name__ == '__main__':
    unittest.main()
