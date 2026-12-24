# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Wonder Lantern Z30 contributors
# https://github.com/WonderLantern/wonder-lantern-z30
"""HDMI output data depth (features/video/hdmi_10bit*.py, features/menu/texts.py, docs/hdmi-10bit.md).

The built images run under Unicorn with the stock settings read, the stock predicate
0x10463AFA, the stock HDMI mode code, the stock code that describes an HDMI frame, the stock
text lookup and the stock handlers of the two options; only drawing, the popup, the settings
write, the driver call 0x103C50E8(mode, depth), the lookup of a frame's address and the card
file calls are replaced and recorded.
"""
import struct
import unittest
from pathlib import Path

try:
    from unicorn import UC_ARCH_ARM, UC_HOOK_CODE, UC_MODE_THUMB, Uc
    from unicorn import arm_const as ac
except ImportError:                                   # pragma: no cover
    Uc = None

from z30_extensions.build import EXPERIMENTAL_FEATURES, build, resolve_presets
from z30_extensions.container import extract_eg
from z30_extensions.features.menu import config_store as store
from z30_extensions.features.menu import texts
from z30_extensions.features.menu.layout import MAGIC, STATE_ANCHOR, SUCCESS
from z30_extensions.features.research.nlog_trial import GETTER
from z30_extensions.features.video import hdmi_10bit as h10
from z30_extensions.features.video import hdmi_10bit_ui as ui
from z30_extensions.host.config import pack_config, unpack_config
from z30_extensions.platform.z30_120 import BASE, SCATTER

SOURCE = Path(__file__).resolve().parents[1] / 'Z_30_0120.bin'
SETTINGS_READ = 0x10465984
PREDICATE = 0x10463AFA
SET_OUTPUT, APPLY_MODE, OUTPUT_STATE = 0x1045538C, 0x104554A6, 0xC18200B8     # (mode, depth); (1, 0); +0x3C: depth
SELECT_MODE, SET_MODE = 0x10455442, 0x103C50E8        # () -> mode; (mode, depth): the HDMI driver
REDRAW, WAIT_KEY, CLOSE_POPUP, ALLOCATE = 0x10453FAC, 0x104649AC, 0x1051AE80, 0x10211F4C
SNAPSHOT, SNAPSHOT_LOCK = 0x100F399A, (0x1008FAEA, 0x1008FAE4)     # (block): 900 bytes with all 452 settings
SNAPSHOT_KEYS, SNAPSHOT_COUNT = 0xC18B1E60, 452       # key, offset in the block, size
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
LAYERS, ICON_SCALE = (0xC1D87000, 0x4000), 0xC1D879F0  # display layers; right shifts of the icon layer's size
QUALITY_PART = 0x380                                  # picture settings of one frame: +0xEA is the depth switch
NEXT_CLASS = h10.POOL + h10.POOL_FRAMES * h10.POOL_FRAME      # the camera screen's frames
SAVED = ('R4', 'R5', 'R6', 'R7', 'R8', 'R9', 'R10', 'R11')


class PresetTests(unittest.TestCase):
    def test_opt_in_only(self):
        self.assertIn('hdmi-10bit', EXPERIMENTAL_FEATURES)
        self.assertNotIn('hdmi-10bit', resolve_presets('full')[1])
        self.assertEqual(resolve_presets('hdmi-10bit')[1], ['hdmi-10bit'])
        self.assertIn('hdmi-10bit', resolve_presets(['full', 'hdmi-10bit'])[1])
        self.assertIn('hdmi-10bit', resolve_presets(['hdmi-10bit', 'net-priority'])[1])


class Camera:
    """One built image with the menu state block in place and the camera settings as RAM."""
    QUIET = (0x104B5E30, 0x103C521A, 0x10484BDC, 0x10484E28)      # drawing and colour range

    def __init__(self, image, report):
        self.control = report['features']['hdmi_10bit_menu']
        self.fn = {k: int(v, 16) & ~1 for k, v in {**report['features']['menu_framework']['functions'],
                                                   **self.control['functions']}.items()}
        u = self.u = Uc(UC_ARCH_ARM, UC_MODE_THUMB)
        u.mem_map(BASE, (len(image) + 0xFFFF) & ~0xFFFF)
        u.mem_write(BASE, image)
        u.mem_map(0xC1800000, 0x01400000)
        u.mem_map(0xC3000000, 0x00100000)
        self.put(STATE_ANCHOR + 16, STATE)
        self.put(STATE + 56, MAGIC)
        self.state = STATE + self.control['state_offset']
        self.put(HDMI_OBJECT, OBJECT)
        self.put(DEPTH_CELL, h10.DEPTH_8)
        self.put(SERVICE_PHASE, 1)
        self.calls, self.popup = [], None

        def stub(address, action):
            def run(uc, at, size, _):
                value = action(*(uc.reg_read(r) for r in (ac.UC_ARM_REG_R0, ac.UC_ARM_REG_R1, ac.UC_ARM_REG_R2)))
                uc.reg_write(ac.UC_ARM_REG_R0, value or 0)
                uc.reg_write(ac.UC_ARM_REG_PC, uc.reg_read(ac.UC_ARM_REG_LR))
            u.hook_add(UC_HOOK_CODE, run, begin=address, end=address)

        self.stub = stub
        # What the two option handlers call around the choice.
        stub(ui.SET_SETTING, lambda key, value, _: self.calls.append(('set', key, value)))
        stub(ui.AFTER_CHOICE, lambda what, *_: self.calls.append(('screens', what)))
        stub(ui.POPUP, self.show_popup)
        stub(REDRAW, lambda check, a, b: self.calls.append(('redraw', check, a, b)))
        stub(WAIT_KEY, lambda ms, *_: self.calls.append(('wait', ms)))
        stub(CLOSE_POPUP, lambda *_: self.calls.append(('close popup',)))
        stub(SELECT_MODE, lambda kind, *_: self.calls.append(('select', kind)) or 0x10)
        stub(SET_MODE, lambda mode, depth, _: self.calls.append(('driver', mode, depth)))
        self.frame_step, self.frame_base = h10.POOL_FRAME, h10.POOL
        stub(FRAME_ADDRESS, lambda _, number, out: self.u.mem_write(
            out, struct.pack('<2I', self.frame_base + number * self.frame_step, self.frame_step)) or 1)
        for quiet in self.QUIET:
            stub(quiet, lambda *_: OBJECT)
        # The card: WL.CFG as bytes, None without one.
        self.card, self.writable, self.next_block = None, True, 0xC3080000
        stub(store.SET_PATH, lambda obj, path, _: setattr(self, 'path', bytes(u.mem_read(path, 32)).split(b'\0')[0].decode()))
        stub(store.OPEN, self.open_file)
        stub(store.READ, self.read_file)
        stub(store.FD_WRITE, self.write_file)
        stub(store.CLOSE, lambda *_: SUCCESS)
        for cache in (store.CACHE_CLEAN, store.CACHE_CLEAN_INVALIDATE):
            stub(cache, lambda *_: 0)
        stub(ALLOCATE, lambda *_: self.next_block)

    def show_popup(self, kind, ident, entry):
        stack = self.word(self.u.reg_read(ac.UC_ARM_REG_SP))
        self.calls.append(('popup', kind, ident, self.u.reg_read(ac.UC_ARM_REG_R3), stack))
        self.popup = struct.unpack('<8I', self.u.mem_read(entry, 32))

    def open_file(self, obj, mode, _):
        if self.path != store.CFG_CAMERA_PATH or (not self.writable if mode == store.CREATE else self.card is None):
            return 1
        self.put(obj + 8, 7)
        self.position = 0
        if mode == store.CREATE:
            self.card = b''
        return SUCCESS

    def read_file(self, obj, out, size):
        data = self.card[self.position:self.position + size]
        self.position += len(data)
        self.u.mem_write(out, data)
        self.put(self.u.reg_read(ac.UC_ARM_REG_R3), len(data))
        return SUCCESS

    def write_file(self, number, data, size):
        assert number == 7
        self.card += bytes(self.u.mem_read(data, size))
        self.put(self.u.reg_read(ac.UC_ARM_REG_R3), size)
        return 0

    def choose(self, site):
        """OK on an option: the stock handler from its first instruction."""
        self.calls, self.popup = [], None
        self.call(site)
        return self.calls

    def put(self, address, value):
        self.u.mem_write(address, struct.pack('<I', value & 0xFFFFFFFF))

    def word(self, address):
        return struct.unpack('<I', self.u.mem_read(address, 4))[0]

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

    def ram(self, image, address, count=1):
        source, destination, _, _ = SCATTER
        return struct.unpack_from(f'<{count}I', image, address - destination + source - BASE)

    def words(self, image, address, count):
        return struct.unpack_from(f'<{count}I', image, address - BASE)

    def test_the_edits(self):
        for _, report in (self.solo, self.m900):
            named = [e for e in report['edits'] if e['name'].startswith('hdmi-10bit')]
            source, destination, _, _ = SCATTER
            flash = lambda ram: ram - destination + source
            self.assertEqual([int(e['offset'], 16) + BASE for e in named], sorted((
                GETTER, h10.LINES_SITE, h10.FRAME_HOOK, h10.GUARD_SITE, h10.LIST_SITE, h10.REQUEST_SITE,
                h10.ICONS_SITE, h10.SETTINGS_SITE, ui.GEOMETRY_LITERAL, ui.HIDE_ROW, ui.CHOOSE_8, ui.CHOOSE_10,
                flash(ui.ADVANCED + 12), flash(ui.OPTIONS + 8), flash(ui.OPTIONS + 12))))
            self.assertEqual(len([e for e in report['edits'] if int(e['offset'], 16) + BASE == GETTER]), 1)
        self.assertIsNone(self.solo[1]['features']['hdmi_10bit']['chained'])
        self.assertEqual(self.m900[1]['features']['hdmi_10bit']['chained'],
                         self.m900[1]['features']['m900']['read_hook'])

    # ---- the choice and the settings read ---------------------------------------------
    def test_the_choice_changes_one_key_and_never_the_stored_value(self):
        for name, cam in self.cameras():
            cam.display(1)
            before = bytes(cam.u.mem_read(0xC2500000, 0x40000))
            for choice in (ui.EIGHT, ui.TEN, ui.EIGHT):
                cam.put(cam.state, choice)
                self.assertEqual(cam.call(SETTINGS_READ, h10.DEPTH_KEY), h10.DEPTH_10 if choice else h10.DEPTH_8)
                self.assertEqual(cam.call(SETTINGS_READ, 0x188C), 1)
                self.assertEqual(cam.call(SETTINGS_READ, 0x3500), 1)
                self.assertEqual(cam.call(SETTINGS_READ, 0x11A3), 1 if name == 'with m900' else 0)
            self.assertEqual(bytes(cam.u.mem_read(0xC2500000, 0x40000)), before)

    def test_without_a_state_block_or_with_a_damaged_one_the_read_is_stock(self):
        for _, cam in self.cameras():
            for value in (3, 0xFFFFFFFF):
                cam.put(cam.state, value)
                self.assertEqual(cam.call(SETTINGS_READ, h10.DEPTH_KEY), h10.DEPTH_8)
            cam.put(cam.state, ui.TEN)
            cam.put(STATE_ANCHOR + 16, 0)
            self.assertEqual(cam.call(SETTINGS_READ, h10.DEPTH_KEY), h10.DEPTH_8)

    def test_the_copy_of_all_settings_for_files_has_the_stored_value(self):
        block = 0xC3060000
        def copied(cam):
            load_data(cam, self.stock)
            cam.put(DEPTH_CELL, h10.DEPTH_8)
            cam.u.mem_write(block, bytes(0x400))
            for lock in SNAPSHOT_LOCK:
                cam.stub(lock, lambda *_: 0)
            cam.call(SNAPSHOT, block)
            return bytes(cam.u.mem_read(block, 900))
        keys = [struct.unpack_from('<3I', self.stock, SNAPSHOT_KEYS - SCATTER[1] + SCATTER[0] - BASE + 12 * i)
                for i in range(SNAPSHOT_COUNT)]
        at, size = next((at, size) for key, at, size in keys if key == h10.DEPTH_KEY)
        plain = copied(Camera(self.stock, self.solo[1]))
        cam = Camera(*self.solo)
        cam.put(cam.state, ui.TEN)
        self.assertEqual(int.from_bytes(copied(cam)[at:at + size], 'little'), h10.DEPTH_8)
        self.assertEqual(copied(cam), plain)
        self.assertEqual(cam.call(SETTINGS_READ, h10.DEPTH_KEY), h10.DEPTH_10)       # an ordinary read has the choice

    def test_the_stock_predicate_needs_the_choice_the_display_and_movie_mode(self):
        for _, cam in self.cameras():
            for choice in (ui.EIGHT, ui.TEN):
                for takes in (0, 1):
                    for movie in (0, 1):
                        cam.put(cam.state, choice)
                        cam.display(1, takes, movie)
                        self.assertEqual(cam.call(PREDICATE, 0x10), int(choice and takes and movie), (choice, takes, movie))

    def test_the_hdmi_mode_follows_the_choice(self):
        for _, cam in self.cameras():
            for takes, depths in ((1, [1, 0]), (0, [0])):
                cam.display(1, takes_10bit=takes)
                cam.u.mem_write(OUTPUT_STATE, bytes(0x60))
                cam.calls = []
                for choice in (ui.TEN, ui.EIGHT):
                    cam.put(cam.state, choice)
                    cam.call(APPLY_MODE, 1, 0)
                self.assertEqual([c for c in cam.calls if c[0] == 'driver'], [('driver', 0x10, d) for d in depths])

    # ---- the two options --------------------------------------------------------------
    TAIL = [('redraw', 0x10453AC3, 3, 7), ('wait', 10000), ('close popup',)]

    def test_the_options_do_what_stock_does_but_keep_the_choice_elsewhere(self):
        plain = Camera(self.stock, self.solo[1])
        popup = ('popup', 1, ui.POPUP_ID, 1, ui.POPUP_READY)
        self.assertEqual(plain.choose(ui.CHOOSE_8), [('set', h10.DEPTH_KEY, h10.DEPTH_8), ('screens', 2)])
        self.assertEqual(plain.choose(ui.CHOOSE_10), [('set', h10.DEPTH_KEY, h10.DEPTH_10), ('screens', 2), popup, *self.TAIL])
        disable = plain.popup
        first = texts.FIRST_TEXT
        for _, cam in self.cameras():
            for site, choice in ((ui.CHOOSE_10, ui.TEN), (ui.CHOOSE_10, ui.TEN), (ui.CHOOSE_8, ui.EIGHT)):
                calls = cam.choose(site)
                self.assertEqual(calls, [('set', h10.DEPTH_KEY, h10.DEPTH_8), ('screens', 2),
                                         *([popup, *self.TAIL] if choice == ui.TEN else [])])
                self.assertEqual(cam.popup, (first + ui.NOTICE, *disable[1:]) if choice == ui.TEN else None)
                self.assertEqual(cam.word(cam.state), choice)
                self.assertEqual(unpack_config(cam.card), {ui.TAG: (choice, 0, 0, 0)})

    def test_a_choice_that_cannot_be_saved_still_counts_and_says_so(self):
        for site, choice in ((ui.CHOOSE_10, ui.TEN), (ui.CHOOSE_8, ui.EIGHT)):
            cam = Camera(*self.solo)
            cam.writable = False
            self.assertEqual([c[0] for c in cam.choose(site)], ['set', 'screens', 'popup', 'redraw', 'wait', 'close popup'])
            self.assertEqual(cam.popup[0], texts.FIRST_TEXT + ui.UNSAVED)
            self.assertEqual(cam.word(cam.state), choice)

    def test_other_records_of_the_file_stay(self):
        cam = Camera(*self.solo)
        cam.card = pack_config({0x31464C57: (1, 2, 3, 4), ui.TAG: (0, 0, 0, 0)})
        cam.choose(ui.CHOOSE_10)
        self.assertEqual(unpack_config(cam.card), {0x31464C57: (1, 2, 3, 4), ui.TAG: (ui.TEN, 0, 0, 0)})

    # ---- power-on ----------------------------------------------------------------------
    def restart(self, built, card):
        """A camera without a state block yet; its card has these bytes."""
        cam = Camera(*built)
        cam.card = card
        cam.put(STATE_ANCHOR + 16, 0)
        cam.state = ((cam.next_block + 63) & ~63) + cam.control['state_offset']
        return cam

    def test_the_card_brings_the_choice_back(self):
        ten = pack_config({ui.TAG: (ui.TEN, 0, 0, 0)})
        damaged = bytearray(ten)
        damaged[-1] ^= 1
        for built in (self.solo, self.m900):
            for card, state in ((None, ui.EIGHT), (pack_config({ui.TAG: (ui.EIGHT, 0, 0, 0)}), ui.EIGHT), (ten, ui.WAITING),
                                (pack_config({ui.TAG: (ui.WAITING, 0, 0, 0)}), ui.EIGHT), (bytes(damaged), ui.EIGHT)):
                cam = self.restart(built, card)
                cam.call(cam.fn['ensure'])
                self.assertEqual(cam.word(STATE_ANCHOR + 16) + cam.control['state_offset'], cam.state)
                self.assertEqual(cam.word(cam.state), state)
                cam.put(cam.state, 0)                         # what the stack held before is not a choice
                cam.u.mem_write(STACK - 0x800, struct.pack('<I', ui.TEN) * 0x200)
                cam.call(cam.fn['restore'])
                self.assertEqual(cam.word(cam.state), state)

    def test_a_restored_choice_waits_while_hdmi_shows_live_video(self):
        read = lambda cam: cam.call(SETTINGS_READ, h10.DEPTH_KEY)
        for _, cam in self.cameras():
            for phase, movie, connected in ((p, m, c) for p in range(5) for m in (0, 1) for c in (0, 1)):
                cam.put(SERVICE_PHASE, phase)
                cam.display(connected, takes_10bit=1, movie=movie)
                cam.put(cam.state, ui.WAITING)
                waits = bool(phase in (1, 2) and movie and connected)
                self.assertEqual(read(cam), h10.DEPTH_8 if waits else h10.DEPTH_10, (phase, movie, connected))
                self.assertEqual(cam.word(cam.state), ui.WAITING if waits else ui.TEN)
                cam.put(SERVICE_PHASE, 1)                     # from then on it is an ordinary choice
                cam.display(1, takes_10bit=1)
                self.assertEqual(read(cam), h10.DEPTH_8 if waits else h10.DEPTH_10)

    def test_a_waiting_choice_changes_neither_the_output_nor_the_frames(self):
        cam = Camera(*self.solo)
        cam.display(1, takes_10bit=1)
        cam.put(cam.state, ui.WAITING)
        cam.live_view()
        self.assertEqual((cam.call(PREDICATE, 0x10), cam.guard()), (0, 1))
        self.between(cam, 0x104B93C6, h10.REQUEST_RESUME, R4=FRAME, R5=0x10, R6=TOKEN)
        self.assertEqual(cam.u.mem_read(FRAME + h10.REQUEST_DEPTH, 1)[0], h10.DEPTH_8)
        self.assertEqual(cam.word(cam.state), ui.WAITING)

    def test_flash_builds_read_the_card_once_the_camera_is_up(self):
        cam = self.restart(self.solo, pack_config({ui.TAG: (ui.TEN, 0, 0, 0)}))
        for clock, phase, made in ((2999, 1, 0), (3000, 0, 0), (3000, 1, 1)):
            cam.put(ui.MS_CLOCK, clock)
            cam.put(SERVICE_PHASE, phase)
            cam.call(cam.fn['load'])
            self.assertEqual(bool(cam.word(STATE_ANCHOR + 16)), bool(made), (clock, phase))
        cam.put(cam.state, ui.EIGHT)
        cam.call(cam.fn['load'])                              # later ticks leave it alone
        self.assertEqual(cam.word(cam.state), ui.EIGHT)
        self.assertIn('imu_hook', self.solo[1]['features'])
        self.assertIn(hex(cam.fn['load']), self.solo[1]['features']['imu_hook']['every_tick'])

    # ---- the stock menu pages -----------------------------------------------------------
    def test_the_pages_differ_from_stock_only_in_their_texts(self):
        image, first = self.solo[0], texts.FIRST_TEXT
        def changed(stock, ours, count):
            old, new = self.words(self.stock, stock, count), self.words(image, ours, count)
            return {i: b for i, (a, b) in enumerate(zip(old, new)) if a != b}
        stock, ours = self.ram(self.stock, ui.ADVANCED, 6), self.ram(image, ui.ADVANCED, 6)
        self.assertEqual((ours[:3], ours[4:]), (stock[:3], stock[4:]))
        self.assertEqual(changed(stock[3], ours[3], 35), {14: first + ui.NAME, 15: first + ui.HELP})
        stock, ours = self.ram(self.stock, ui.OPTIONS, 6), self.ram(image, ui.OPTIONS, 6)
        self.assertEqual((ours[:2], ours[4:]), (stock[:2], stock[4:]))
        self.assertEqual(changed(stock[2], ours[2], 32), {8: first + ui.NAME})
        self.assertEqual(changed(stock[3], ours[3], 14), {0: first + ui.OPTION_8, 7: first + ui.OPTION_10})

    def test_opening_advanced_shows_the_row_and_keeps_the_other_two_hidden(self):
        page, meta, open_page = 0xC3060000, 0xC3060100, 0x104CFF12
        ids = {0x1FB8: 2, 0x1FBB: 3, 0x1FBE: 4}
        for image, rows, hidden in ((self.stock, ui.TWO_ROWS, [(2, 1), (3, 1), (4, 1)]),
                                    (self.solo[0], ui.THREE_ROWS, [(2, 0), (3, 1), (4, 1)])):
            cam = Camera(image, self.solo[1])
            seen = []
            cam.stub(0x1045D520, lambda _, ident, __: ids[ident])
            cam.stub(0x1045FC86, lambda at, row, hide: seen.append((row, hide)))
            cam.put(page + 0x28, meta)
            cam.call(open_page, page)
            self.assertEqual((cam.word(meta + 4), seen), (rows, hidden))
        two, three = (self.words(self.stock, at, 4) for at in (ui.TWO_ROWS, ui.THREE_ROWS))
        self.assertEqual((two[0], three[0]), (2, 3))
        boxes = [struct.unpack_from('<12h', self.stock, at - BASE) for at in three[1:]]
        for rects in boxes:                                   # one below the other, each 52 lines after the last
            tops = [rects[4 * i + 1] for i in range(3)]
            self.assertEqual([b - a for a, b in zip(tops, tops[1:])], [52, 52])

    # ---- our text IDs -------------------------------------------------------------------
    def text_camera(self, image):
        cam = Camera(image, self.solo[1])
        load_data(cam, image)
        cam.put(texts.RESOURCES + 0x14, texts.STOCK_TEXTS)    # as the camera sets them at power-on
        cam.put(texts.RESOURCES + 0x18, 0x15E6)
        cam.put(0xC1D818C4, texts.TEXTS)
        cam.put(0xC1D818CC, texts.OFFSETS)
        return cam

    def text(self, cam, language, ident):
        cam.u.reg_write(ac.UC_ARM_REG_R3, FRAME + 4)
        self.assertEqual(cam.call(texts.STRING, language, ident, FRAME), language)
        self.assertEqual([cam.u.reg_read(r) for r in (ac.UC_ARM_REG_R1, ac.UC_ARM_REG_R2, ac.UC_ARM_REG_R3)],
                         [ident if ident < texts.FIRST_TEXT + len(ui.TEXTS) else 0, FRAME, FRAME + 4])
        address, size = struct.unpack('<2I', cam.u.mem_read(FRAME, 8))
        return bytes(cam.u.mem_read(address, size)).decode('utf-16-le')

    def test_our_texts_by_language_and_stock_texts_as_before(self):
        plain = self.text_camera(self.stock)
        for built in (self.solo, self.m900):
            cam = self.text_camera(built[0])
            for language in range(24):
                for number, (_, english, hans, hant) in enumerate(ui.TEXTS):
                    self.assertEqual(self.text(cam, language, texts.FIRST_TEXT + number),
                                     {8: hans, 9: hant}.get(language, english))
            for language in (0, *texts.LANGUAGES):            # builds reuse the memory of some others
                for ident in (0, 1, 0x255, 0x40B, 0x7A6, texts.FIRST_TEXT + len(ui.TEXTS), 0xFFFF):
                    self.assertEqual(self.text(cam, language, ident), self.text(plain, language, ident))

    def test_the_id_check_gives_the_stock_look_for_our_ids_only(self):
        plain, cam = self.text_camera(self.stock), self.text_camera(self.solo[0])
        def checked(camera, ident, kind):
            camera.put(FRAME, ident)
            camera.call(texts.CHECK, FRAME, kind)
            return camera.word(FRAME)
        for number, text in enumerate(ui.TEXTS):
            self.assertEqual(checked(cam, texts.FIRST_TEXT + number, texts.TEXT_KIND), text[0])
            self.assertEqual(checked(plain, texts.FIRST_TEXT + number, texts.TEXT_KIND), 0)
        for kind in range(4):
            for ident in (0, 5, 0x7A6, 0x7A7, texts.FIRST_TEXT, texts.FIRST_TEXT + len(ui.TEXTS), 0x15E5, 0x15E6, 0xFFFF):
                if kind != texts.TEXT_KIND or ident != texts.FIRST_TEXT:
                    self.assertEqual(checked(cam, ident, kind), checked(plain, ident, kind), (kind, hex(ident)))

    def test_drawing_code_gets_our_text_and_not_the_one_it_looks_like(self):
        """As 0x104B4712 and 0x104B48B0 do it: the language for an ID, then the text by the same variable."""
        plain = self.text_camera(self.stock)
        def drawn(cam, slot, ident):
            cam.put(texts.RESOURCES + 0xC, slot)
            cam.put(FRAME + 32, ident)
            language = cam.call(texts.LANGUAGE_FOR, FRAME + 32)
            return language, cam.word(FRAME + 32), self.text(cam, language, cam.word(FRAME + 32))
        for built in (self.solo, self.m900):
            cam = self.text_camera(built[0])
            for slot in texts.LANGUAGES:
                for number, entry in enumerate(ui.TEXTS):
                    ident = texts.FIRST_TEXT + number
                    self.assertEqual(drawn(cam, slot, ident), (slot, ident, entry[1 + texts.LANGUAGES.index(slot)]))
                for ident in (0, 1, 0x255, 0x40B, 0x7A6, texts.FIRST_TEXT + len(ui.TEXTS)):
                    self.assertEqual(drawn(cam, slot, ident), drawn(plain, slot, ident), hex(ident))

    def test_the_font_of_the_build_has_every_character(self):
        """The font table in the built image, not what the extension could add to it."""
        from z30_extensions.platform import fonts
        for image in (self.solo[0], self.m900[0]):
            table, = self.words(image, fonts.FONT_TABLE_LITERAL, 1)
            for font, column in ((fonts.HANS_FONT, 2), (fonts.HANT_FONT, 3)):
                at = self.words(image, table + 4 * font, 1)[0] - BASE
                sections, = struct.unpack_from('<H', image, at + 0x40)
                runs = at + 0x46 + 5 * (sections - 1)
                have = {cp for first, _, run in struct.iter_unpack(
                    '<3H', image[runs + 2:runs + 2 + 6 * struct.unpack_from('<H', image, runs)[0]])
                        for cp in range(first, first + run)}
                self.assertGreater(len(have), 1000)
                self.assertEqual({ch for text in ui.TEXTS for ch in text[column] if ch != '\n' and ord(ch) not in have}, set())

    def test_the_lines_are_as_short_as_in_stock_texts(self):
        """Wide characters count two; the limits are the longest lines of the camera's own help and popups."""
        from unicodedata import east_asian_width
        width = lambda line: sum(2 if east_asian_width(ch) in 'WFA' and ch != '·' else 1 for ch in line)
        limits = {ui.HELP: (41, 34, 34), ui.NOTICE: (33, 26, 26), ui.UNSAVED: (33, 26, 26)}
        for number, sizes in limits.items():
            for text, limit in zip(ui.TEXTS[number][1:], sizes):
                self.assertLessEqual(max(map(width, text.split('\n'))), limit, text)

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
            cam.put(cam.state, ui.TEN)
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

    def test_the_guard_allows_10bit_frames_in_1080p_movie_mode_only(self):
        for _, cam in self.cameras():
            for choice in (ui.EIGHT, ui.TEN, 3):
                cam.put(cam.state, choice)
                for case, allowed in ((dict(), 1), (dict(rate=6), 1), (dict(size=2, rate=5), 0), (dict(rate=1), 0),
                                      (dict(rate=0), 0), (dict(movie=0), 0), (dict(hdmi=0), 0), (dict(magnified=1), 0)):
                    cam.live_view(**case)
                    self.assertEqual(cam.guard(), 0 if allowed and choice == ui.TEN else 1, (choice, case))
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

    def test_live_view_is_asked_for_10bit_only_when_chosen(self):
        """The end of 0x104B9360."""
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
                for choice in (ui.EIGHT, ui.TEN, 3):
                    cam.display(1, takes)
                    cam.put(cam.state, choice)
                    cam.u.mem_write(FRAME, b'\xee' * 0x50)
                    reg = self.between(cam, site, resume, R4=FRAME, R5=0x10, R6=TOKEN)
                    request = bytearray(b'\xee' * 0x50)
                    request[h10.REQUEST_DEPTH] = 0 if takes and choice == ui.TEN else 1
                    self.assertEqual(bytes(cam.u.mem_read(FRAME, 0x50)), bytes(request), (takes, choice))
                    self.assertEqual((reg('R4'), reg('R5'), reg('R6')), (FRAME, 0, TOKEN))
            cam.put(DEPTH_CELL, h10.DEPTH_10)                 # the camera's own value does not reach live view either
            cam.put(cam.state, ui.EIGHT)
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
            cam.put(cam.state, ui.TEN)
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
        cam.call(0x1046536E, 0)
        scale, memory = bytes(cam.u.mem_read(ICON_SCALE, 2)), bytes(cam.u.mem_read(*LAYERS))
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
                    for choice in (ui.EIGHT, ui.TEN):
                        cam.display(1, takes)
                        cam.put(cam.state, choice)
                        self.assertEqual(self.icons(cam), full, choice)
                cam.u.mem_write(ICON_SCALE, bytes((1, 1)))                         # halved before: put back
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
        self.assertEqual(cam.word(chain + 0xA0), block + QUALITY_PART)
        return cam.u.mem_read(block + QUALITY_PART + 0xEA, 1)[0], bytearray(cam.u.mem_read(context, 0x20000)), block - context

    def test_the_settings_of_each_frame_keep_the_10bit_depth(self):
        plain = LayerCamera(self.stock, self.solo[1])
        for _, cam in ((n, LayerCamera(*b)) for n, b in (('alone', self.solo), ('with m900', self.m900))):
            for mode in range(0x18):
                stock, before, block = self.settings_update(plain, mode)
                ours, after, _ = self.settings_update(cam, mode)
                self.assertEqual(stock, 0)                                       # what the saved frames showed
                self.assertEqual(ours, int(mode in (7, 9, 0xB, 0xD, 0x11, 0x13, 0x14, 0x15, 0x16, 0x17)), hex(mode))
                before[block + QUALITY_PART + 0xEA] = ours
                self.assertTrue(before == after, hex(mode))                      # nothing else is different


if __name__ == '__main__':
    unittest.main()
