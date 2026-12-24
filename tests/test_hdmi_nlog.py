# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Wonder Lantern Z30 contributors
# https://github.com/WonderLantern/wonder-lantern-z30
"""N-Log setting (features/video/hdmi_nlog.py, docs/hdmi-nlog.md).

The built images run under Unicorn as in test_hdmi_10bit.py: the stock settings read, option
handlers, page code and record-button check, the end of the function that fills the live-view
control block, the choice of the live-view mode, the automatic exposure of video, and the stock
generators of the picture settings with their curve tables. The pointer to the calibration block is
the only input of the generators that is made up.
"""
import math
import struct
import unittest
from unicodedata import east_asian_width

from z30_extensions import card
from z30_extensions.build import EXPERIMENTAL_FEATURES, build, resolve_presets
from z30_extensions.container import extract_eg
from z30_extensions.features.menu import texts
from z30_extensions.features.menu.layout import STATE_ANCHOR
from z30_extensions.features.research.nlog_trial import GETTER
from z30_extensions.features.video import hdmi_10bit as h10
from z30_extensions.features.video import hdmi_10bit_ui as ui
from z30_extensions.features.video import hdmi_nlog as nl
from z30_extensions.host.config import pack_config, unpack_config
from z30_extensions.platform.z30_120 import BASE, SCATTER

from tests import test_hdmi_10bit as ten             # the module, so that its tests do not run twice

if ten.Uc:
    from unicorn import UC_HOOK_CODE
    from unicorn import arm_const as ac

NLOG_CELL = 0xC2536894                                # the camera's own setting
CONTROL, STATE = ten.CONTROL, ten.STATE
MODE_1080P = 0x1015232C                               # (control block) -> live-view mode
RECORD_CHECK, SHOW_MESSAGE, RECORD_MESSAGE = 0x102F806A, 0x1044E68C, 0x52   # "Cannot record videos while N-Log is set."
# The movie service decides what the record button does: (kind, starting, conditions, out {answer, reasons}).
RECORD_DECISION, BATTERY_OK = 0x102853FE, 0x101894B0
REFUSED, TO_CARD, RECORDER_ONLY, BECAUSE_10BIT, BECAUSE_NLOG = 0, 1, 2, 0x800, 0x200
# The picture settings of a frame: (context list, eight output pointers), then the curve tables.
FIRST_SETTINGS, SETTINGS, CURVES = 0x100B5E2A, 0x100B61C8, 0x100B61E6
FIRST_STRUCT, SECOND_STRUCT = (0xC18C7C90, 0x57), (0xC26DE1B8, 0x7B)     # base, the byte that selects the curve
FIRST_GENERATOR, SECOND_GENERATOR = 0x1010BE34, 0x1010BE38
CALIBRATION = (0x10096DBC, 0x100B4A1C)                # (what, out): pointer to measured values of the body
WORK, WORK_SIZE = 0x80000000, 0x00400000
TONE_TUNING = 0x50E                                    # a fine-tuning value of the Picture Control, 0x80 is zero
TONE_CURVE = 0x2590                                    # bytes of tables; a copy of the parameters follows
CONTEXT, FRAME, CALIBRATED = WORK, WORK + 0x1000, WORK + 0x10000
# Automatic exposure: values in 0xC0 for each stop, as pairs {0xC0, value}; ISO 100 is 0x3C0.
EXPOSURE, EXPOSURE_TABLES = 0x100D3202, 0x101F4DFA     # (context); (number) -> tables of the lens and body
EXPOSURE_CONTEXT, EXPOSURE_LIST, EXPOSURE_TABLE = CONTROL + 0x5000, CONTROL + 0x5800, CONTROL + 0x6000
EXPOSURE_STATE, EXPOSURE_RESULT, EXPOSURE_RESULT_M = 0xC1881724, 0xC20F6928, 0xC20F6968
MODES = P, S, A, M = 0x1D, 0x1E, 0x1F, 0x20
OUTPUTS, CURVE_IN, CURVE_OUT, CURVE = WORK + 0x20000, WORK + 0x200000, WORK + 0x200100, WORK + 0x210000


class Camera(ten.Camera):
    def __init__(self, image, report):
        super().__init__(image, report)
        self.nlog = report['features']['hdmi_nlog_menu']
        self.nfn = {k: int(v, 16) & ~1 for k, v in self.nlog['functions'].items()}
        self.nstate = STATE + self.nlog['state_offset']

    def set(self, depth, nlog):
        self.put(self.state, depth)
        self.put(self.nstate, nlog)

    def end_of_block(self, nlog_field=0):
        """The end of 0x10191998 through both guards: r4 the control block; returns (depth, N-Log)."""
        u = self.u
        u.mem_write(CONTROL + 0x41, b'\x33')
        u.mem_write(CONTROL + 0x3EC, b'\x21\x22\x23')
        u.mem_write(CONTROL + nl.FRAME_NLOG, bytes((nlog_field,)))
        kept = {ac.UC_ARM_REG_R4: CONTROL, ac.UC_ARM_REG_SP: ten.STACK,
                **{getattr(ac, f'UC_ARM_REG_R{i}'): 0xA0000000 + i for i in (5, 6, 7, 8, 9, 10, 11)}}
        for reg, value in kept.items():
            u.reg_write(reg, value)
        u.emu_start(h10.GUARD_SITE | 1, nl.GUARD_RESUME, count=10_000)
        assert u.reg_read(ac.UC_ARM_REG_PC) == nl.GUARD_RESUME
        assert all(u.reg_read(reg) == value for reg, value in kept.items())
        assert (u.reg_read(ac.UC_ARM_REG_R2), u.reg_read(ac.UC_ARM_REG_R3)) == (0x23, 0x33)    # stock goes on with these
        assert bytes(u.mem_read(CONTROL + 0x5D, 2)) == b'\x21\x22'
        return self.depth(), u.mem_read(CONTROL + nl.FRAME_NLOG, 1)[0]


class PresetTests(unittest.TestCase):
    def test_opt_in_and_brings_the_10bit_output(self):
        self.assertIn('hdmi-nlog', EXPERIMENTAL_FEATURES)
        self.assertNotIn('hdmi-nlog', resolve_presets('full')[1])
        self.assertEqual(resolve_presets('hdmi-nlog')[1], ['hdmi-10bit', 'hdmi-nlog'])
        self.assertEqual(resolve_presets(['hdmi-nlog', 'hdmi-10bit'])[1], ['hdmi-10bit', 'hdmi-nlog'])
        self.assertNotIn('hdmi-nlog', resolve_presets('hdmi-10bit')[1])

    def test_the_file_tag_is_its_own(self):
        self.assertEqual(struct.pack('<I', nl.TAG), b'WNL1')
        self.assertNotEqual(nl.TAG, ui.TAG)


@unittest.skipUnless(ten.Uc and ten.SOURCE.exists(), 'needs unicorn and Z_30_0120.bin')
class CodeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.stock = extract_eg(ten.SOURCE.read_bytes())
        cls.solo = build(cls.stock, 'hdmi-nlog')
        cls.m900 = build(cls.stock, ['m900', 'hdmi-nlog'])

    def cameras(self):
        for name, built in (('alone', self.solo), ('with m900', self.m900)):
            with self.subTest(build=name):
                yield name, Camera(*built)

    def ram(self, image, address, count):
        source, destination, _, _ = SCATTER
        return struct.unpack_from(f'<{count}I', image, address - destination + source - BASE)

    def words(self, image, address, count):
        return struct.unpack_from(f'<{count}I', image, address - BASE)

    def test_the_edits(self):
        source, destination, _, _ = SCATTER
        flash = lambda ram: ram - destination + source
        for _, report in (self.solo, self.m900):
            named = [e for e in report['edits'] if e['name'].startswith('hdmi-nlog')]
            self.assertEqual([int(e['offset'], 16) + BASE for e in named], sorted((
                GETTER, nl.GUARD_SITE, nl.FIRST_SITE, nl.SECOND_SITE, nl.ISO_LIMITS, nl.HIDE_ROW, nl.ENABLED, nl.CHOOSE_ON, nl.CHOOSE_OFF,
                flash(ui.ADVANCED + 16), flash(nl.OPTIONS + 8), flash(nl.OPTIONS + 12))))
            self.assertEqual(len([e for e in report['edits'] if int(e['offset'], 16) + BASE == GETTER]), 1)
            self.assertEqual(report['features']['hdmi_nlog']['chained'], report['features']['hdmi_10bit']['hook'])

    def test_the_card_loader_can_write_every_edit(self):
        """It reaches less memory than a flashed image."""
        for e in self.solo[1]['edits']:
            if e['name'].startswith('hdmi-'):
                card.runtime_address(int(e['offset'], 16), len(e['replacement_hex']) // 2)

    # ---- the choice and the settings read ---------------------------------------------
    def test_each_choice_changes_its_own_key_and_never_a_stored_value(self):
        for name, cam in self.cameras():
            cam.display(1)
            before = bytes(cam.u.mem_read(0xC2500000, 0x40000))
            for depth in (ui.EIGHT, ui.TEN):
                for choice in (nl.OFF, nl.ON, 2, 0xFFFFFFFF):
                    cam.set(depth, choice)
                    self.assertEqual(cam.call(ten.SETTINGS_READ, nl.KEY), int(choice == nl.ON))
                    self.assertEqual(cam.call(ten.SETTINGS_READ, h10.DEPTH_KEY), h10.DEPTH_10 if depth else h10.DEPTH_8)
                    self.assertEqual(cam.call(ten.SETTINGS_READ, 0x146F), 0)            # View assist
                    self.assertEqual(cam.call(ten.SETTINGS_READ, 0x188C), 1)
                    self.assertEqual(cam.call(ten.SETTINGS_READ, 0x11A3), 1 if name == 'with m900' else 0)
            self.assertEqual(bytes(cam.u.mem_read(0xC2500000, 0x40000)), before)
            cam.put(STATE_ANCHOR + 16, 0)                     # before the menu state exists
            self.assertEqual(cam.call(ten.SETTINGS_READ, nl.KEY), nl.OFF)

    def test_the_copy_of_all_settings_for_files_has_the_stored_value(self):
        block = 0xC3060000
        cam = Camera(*self.solo)
        ten.load_data(cam, self.stock)
        cam.set(ui.TEN, nl.ON)
        for lock in ten.SNAPSHOT_LOCK:
            cam.stub(lock, lambda *_: 0)
        cam.call(ten.SNAPSHOT, block)
        keys = [struct.unpack_from('<3I', self.stock, ten.SNAPSHOT_KEYS - SCATTER[1] + SCATTER[0] - BASE + 12 * i)
                for i in range(ten.SNAPSHOT_COUNT)]
        at, size = next((at, size) for key, at, size in keys if key == nl.KEY)
        self.assertEqual(int.from_bytes(cam.u.mem_read(block + at, size), 'little'), nl.OFF)
        self.assertEqual(cam.call(ten.SETTINGS_READ, nl.KEY), nl.ON)

    # ---- the options, the card file, power-on -----------------------------------------
    def test_the_options_do_what_stock_does_but_keep_the_choice_elsewhere(self):
        plain = ten.Camera(self.stock, self.solo[1])
        for site, value in ((nl.CHOOSE_ON, nl.ON), (nl.CHOOSE_OFF, nl.OFF)):
            self.assertEqual(plain.choose(site), [('set', nl.KEY, value)])
        for _, cam in self.cameras():
            cam.put(cam.state, ui.TEN)
            for site, choice in ((nl.CHOOSE_ON, nl.ON), (nl.CHOOSE_ON, nl.ON), (nl.CHOOSE_OFF, nl.OFF)):
                self.assertEqual(cam.choose(site), [('set', nl.KEY, nl.OFF)])
                self.assertIsNone(cam.popup)
                self.assertEqual((cam.word(cam.nstate), cam.word(cam.state)), (choice, ui.TEN))
                self.assertEqual(unpack_config(cam.card), {nl.TAG: (choice, 0, 0, 0)})

    def test_a_choice_that_cannot_be_saved_still_counts_and_says_so(self):
        for site, choice in ((nl.CHOOSE_ON, nl.ON), (nl.CHOOSE_OFF, nl.OFF)):
            cam = Camera(*self.solo)
            cam.writable = False
            self.assertEqual([c[0] for c in cam.choose(site)], ['set', 'popup', 'redraw', 'wait', 'close popup'])
            self.assertEqual(cam.popup[0], texts.FIRST_TEXT + ui.UNSAVED)
            self.assertEqual(cam.word(cam.nstate), choice)

    def test_both_choices_share_the_file(self):
        cam = Camera(*self.solo)
        cam.choose(ui.CHOOSE_10)
        cam.choose(nl.CHOOSE_ON)
        self.assertEqual(unpack_config(cam.card), {ui.TAG: (ui.TEN, 0, 0, 0), nl.TAG: (nl.ON, 0, 0, 0)})
        cam.choose(ui.CHOOSE_8)
        self.assertEqual(unpack_config(cam.card), {ui.TAG: (ui.EIGHT, 0, 0, 0), nl.TAG: (nl.ON, 0, 0, 0)})
        self.assertEqual(cam.call(ten.SETTINGS_READ, nl.KEY), nl.ON)

    def test_the_card_brings_both_choices_back(self):
        damaged = bytearray(pack_config({nl.TAG: (nl.ON, 0, 0, 0)}))
        damaged[-1] ^= 1
        for built in (self.solo, self.m900):
            for card, expected in (
                    (None, (ui.EIGHT, nl.OFF)), (pack_config({nl.TAG: (nl.OFF, 0, 0, 0)}), (ui.EIGHT, nl.OFF)),
                    (pack_config({ui.TAG: (ui.TEN, 0, 0, 0), nl.TAG: (nl.ON, 0, 0, 0)}), (ui.WAITING, nl.ON)),
                    (pack_config({nl.TAG: (nl.ON, 0, 0, 0)}), (ui.EIGHT, nl.ON)),
                    (pack_config({nl.TAG: (2, 0, 0, 0)}), (ui.EIGHT, nl.OFF)), (bytes(damaged), (ui.EIGHT, nl.OFF))):
                cam = Camera(*built)
                cam.card = card
                cam.put(STATE_ANCHOR + 16, 0)
                cam.call(cam.fn['ensure'])
                block = cam.word(STATE_ANCHOR + 16)
                self.assertEqual((cam.word(block + cam.control['state_offset']), cam.word(block + cam.nlog['state_offset'])), expected)

    # ---- the stock menu pages ----------------------------------------------------------
    def test_the_pages_differ_from_stock_only_in_their_texts(self):
        image, first = self.solo[0], texts.FIRST_TEXT + len(ui.TEXTS)
        def changed(stock, ours, count):
            old, new = self.words(self.stock, stock, count), self.words(image, ours, count)
            return {i: b for i, (a, b) in enumerate(zip(old, new)) if a != b}
        stock, ours = self.ram(self.stock, ui.ADVANCED, 6), self.ram(image, ui.ADVANCED, 6)
        self.assertEqual(changed(stock[3], ours[3], 35), {
            14: texts.FIRST_TEXT + ui.NAME, 15: texts.FIRST_TEXT + ui.HELP,
            21: first + nl.NAME, 22: first + nl.HELP, 23: ui.HDMI})
        stock, ours = self.ram(self.stock, nl.OPTIONS, 6), self.ram(image, nl.OPTIONS, 6)
        self.assertEqual((ours[:2], ours[4:]), (stock[:2], stock[4:]))
        self.assertEqual(changed(stock[2], ours[2], 32), {8: first + nl.NAME})
        self.assertEqual(changed(stock[3], ours[3], 14), {0: first + nl.OPTION_ON, 7: first + nl.OPTION_OFF})

    def test_the_row_opens_its_help_and_otherwise_does_what_stock_does(self):
        def events(image, row):
            table = []
            at = self.words(image, self.ram(image, ui.ADVANCED + 16, 1)[0] + 4 * row, 1)[0]
            while not table or table[-1][0] != 0x31E:
                table.append(self.words(image, at + nl.EVENT_BYTES * len(table), 4))
            return table
        image = self.solo[0]
        for row in (0, 1, 2, 4):
            self.assertEqual(events(image, row), events(self.stock, row))
        ours = events(image, nl.ROW)
        self.assertEqual([e for e in ours if e[0] != 0x280], events(self.stock, nl.ROW))
        self.assertEqual([e for e in ours if e[0] == 0x280], [e for e in events(self.stock, ui.ROW) if e[0] == 0x280])
        # The same table as the row above, but for the page behind the row (0x1CC and 0x1CD).
        self.assertEqual([(*e[:3], 0x1CC if e[3] == 0x1CD else e[3]) for e in ours], events(self.stock, ui.ROW))

    def test_opening_advanced_shows_both_rows_and_keeps_view_assist_hidden(self):
        page, meta, open_page = 0xC3060000, 0xC3060100, 0x104CFF12
        ids = {0x1FB8: 2, 0x1FBB: 3, 0x1FBE: 4}
        cam = Camera(*self.solo)
        seen = []
        cam.stub(0x1045D520, lambda _, ident, __: ids[ident])
        cam.stub(0x1045FC86, lambda at, row, hide: seen.append((row, hide)))
        cam.put(page + 0x28, meta)
        cam.call(open_page, page)
        self.assertEqual((cam.word(meta + 4), seen), (nl.FOUR_ROWS, [(2, 0), (3, 0), (4, 1)]))
        four = self.words(self.stock, nl.FOUR_ROWS, 4)
        self.assertEqual(four[0], 4)
        for at in four[1:]:                                   # one row below the other
            tops = [struct.unpack_from('<4h', self.stock, at - BASE + 8 * i)[1] for i in range(4)]
            self.assertEqual([b - a for a, b in zip(tops, tops[1:])], [52, 52, 52])

    def test_the_row_is_grey_at_8bit(self):
        plain = ten.Camera(self.stock, self.solo[1])
        for stored in (h10.DEPTH_8, h10.DEPTH_10):
            plain.put(ten.DEPTH_CELL, stored)
            self.assertEqual(plain.call(nl.ENABLED), 1)       # no such list of conditions, so never grey
        for _, cam in self.cameras():
            greyed = []
            cam.stub(0x1045F8D6, lambda page, row, grey: greyed.append((row, grey)))
            for depth, usable in ((ui.EIGHT, 0), (ui.TEN, 1)):
                for choice in (nl.OFF, nl.ON):
                    cam.set(depth, choice)
                    self.assertEqual(cam.call(nl.ENABLED), usable)
                    greyed.clear()
                    self.assertEqual(cam.call(0x104CFF88, 0xC3060000), 1)              # the page's own code
                    self.assertEqual(greyed, [(nl.ROW_ID, 1 - usable), (0x1FBE, 0)])

    # ---- texts --------------------------------------------------------------------------
    def test_our_texts_by_language(self):
        both = ui.TEXTS + nl.TEXTS
        for built in (self.solo, self.m900):
            cam = Camera(*built)
            ten.load_data(cam, built[0])
            for at, value in ((texts.RESOURCES + 0x14, texts.STOCK_TEXTS), (texts.RESOURCES + 0x18, 0x15E6),
                              (0xC1D818C4, texts.TEXTS), (0xC1D818CC, texts.OFFSETS)):
                cam.put(at, value)
            for slot in texts.LANGUAGES:
                for number, entry in enumerate(both):
                    ident = texts.FIRST_TEXT + number
                    cam.put(texts.RESOURCES + 0xC, slot)
                    cam.put(ten.FRAME + 32, ident)
                    self.assertEqual(cam.call(texts.LANGUAGE_FOR, ten.FRAME + 32), slot)
                    self.assertEqual(cam.word(ten.FRAME + 32), ident)
                    cam.u.reg_write(ac.UC_ARM_REG_R3, ten.FRAME + 4)
                    cam.call(texts.STRING, slot, ident, ten.FRAME)
                    address, size = struct.unpack('<2I', cam.u.mem_read(ten.FRAME, 8))
                    self.assertEqual(bytes(cam.u.mem_read(address, size)).decode('utf-16-le'),
                                     entry[1 + texts.LANGUAGES.index(slot)])
                    cam.put(ten.FRAME, ident)
                    cam.call(texts.CHECK, ten.FRAME, texts.TEXT_KIND)
                    self.assertEqual(cam.word(ten.FRAME), entry[0])

    def test_the_font_has_every_character_and_the_help_lines_fit(self):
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
                self.assertEqual({ch for text in nl.TEXTS for ch in text[column] if ch != '\n' and ord(ch) not in have}, set())
        width = lambda line: sum(2 if east_asian_width(ch) in 'WFA' and ch != '·' else 1 for ch in line)
        for text, limit in zip(nl.TEXTS[nl.HELP][1:], (41, 34, 34)):       # as in test_hdmi_10bit.py
            self.assertLessEqual(max(map(width, text.split('\n'))), limit, text)

    # ---- live view -----------------------------------------------------------------------
    CASES = ((dict(), 1), (dict(rate=6), 1), (dict(size=2, rate=5), 0), (dict(rate=1), 0), (dict(rate=0), 0),
             (dict(movie=0), 0), (dict(hdmi=0), 0), (dict(magnified=1), 0), (dict(depth=1), 0))

    def test_nlog_only_for_frames_that_stay_at_10bit(self):
        for _, cam in self.cameras():
            for depth in (ui.EIGHT, ui.TEN, ui.WAITING):
                for choice in (nl.OFF, nl.ON, 2):
                    for before in (0, 1):                     # what stock put there from the value in effect
                        for case, ten_bit in self.CASES:
                            cam.set(depth, choice)
                            cam.display(1, takes_10bit=1)
                            cam.live_view(**case)
                            frames_10 = bool(ten_bit and depth == ui.TEN)
                            self.assertEqual(cam.end_of_block(before), (0 if frames_10 else 1, int(frames_10 and choice == nl.ON)),
                                             (depth, choice, case))

    def test_nothing_else_in_the_block_changes(self):
        cam = Camera(*self.solo)
        cam.display(1, takes_10bit=1)
        blocks = []
        for choice in (nl.OFF, nl.ON):
            cam.set(ui.TEN, choice)
            cam.live_view()
            cam.end_of_block()
            blocks.append(bytes(cam.u.mem_read(CONTROL, 0x3000)))
        self.assertEqual([i for i, (a, b) in enumerate(zip(*blocks)) if a != b], [nl.FRAME_NLOG])

    def test_the_live_view_mode_is_the_10bit_nlog_one(self):
        """0x14 as on the Z6; test_hdmi_10bit.py shows that the later stages treat it as 10-bit."""
        cam = Camera(*self.solo)
        cam.display(1, takes_10bit=1)
        for depth, choice, case, mode in ((ui.TEN, nl.ON, {}, 0x14), (ui.TEN, nl.OFF, {}, 7), (ui.EIGHT, nl.ON, {}, 6),
                                          (ui.TEN, nl.ON, dict(size=2, rate=5), 0x10)):
            cam.set(depth, choice)
            cam.live_view(**case)
            cam.end_of_block(1)
            self.assertEqual(cam.call(MODE_1080P, CONTROL), mode, (depth, choice, case))

    def test_the_record_button_says_that_nlog_cannot_be_recorded(self):
        """Stock 0x102F806A: movie mode, a display that takes 10-bit, 10 bit and N-Log chosen."""
        for _, cam in self.cameras():
            shown = []
            cam.stub(0x1045B5DC, lambda *_: 0)
            cam.stub(0x10463D54, lambda *_: 0x10)                                   # the HDMI mode
            cam.stub(SHOW_MESSAGE, lambda what, *_: shown.append(what))
            for depth in (ui.EIGHT, ui.TEN):
                for choice in (nl.OFF, nl.ON):
                    for takes in (0, 1):
                        for movie in (0, 1):
                            cam.display(1, takes_10bit=takes, movie=movie)
                            cam.set(depth, choice)
                            shown.clear()
                            cam.call(RECORD_CHECK)
                            refused = depth == ui.TEN and choice == nl.ON and takes and movie
                            self.assertEqual(shown, [RECORD_MESSAGE] if refused else [], (depth, choice, takes, movie))

    def test_with_external_recording_control_the_record_button_runs_the_recorder_only(self):
        """Stock 0x102853FE. After the message N-Log is refused, or only the HDMI recorder is started: no file."""
        def decide(cam, size, ten_bit, nlog, control, hdmi=1):
            conditions, answer = ten.STATE + 0x8000, ten.STATE + 0x9000
            words = [0] * 0x40
            words[0], words[1] = 1, size                                    # size 0: 4K, 1: 1080p
            words[7:13] = 1, hdmi, 0, control, ten_bit, nlog                # movie mode, HDMI, -, the menu item, ...
            words[0x10], words[0x32] = 5, 1000                              # a card with room
            cam.u.mem_write(conditions, struct.pack('<64I', *words))
            cam.stub(BATTERY_OK, lambda *_: 1)
            cam.u.reg_write(ac.UC_ARM_REG_R3, answer)
            cam.call(RECORD_DECISION, 0, 1, conditions)
            return struct.unpack('<iI', cam.u.mem_read(answer, 8))
        for _, cam in self.cameras():
            for control in (0, 1):
                self.assertEqual(decide(cam, 1, 0, 0, control), (TO_CARD, 0))
                self.assertEqual(decide(cam, 1, 1, 0, control), (TO_CARD, 0))
                self.assertEqual(decide(cam, 0, 1, 0, control), (REFUSED, BECAUSE_10BIT))
                self.assertEqual(decide(cam, 1, 1, 1, control, hdmi=0), (TO_CARD, 0))
            self.assertEqual(decide(cam, 1, 1, 1, 0), (REFUSED, BECAUSE_NLOG))
            self.assertEqual(decide(cam, 1, 1, 1, 1)[0], RECORDER_ONLY)

    # ---- the ISO of the automatic exposure -----------------------------------------------
    def exposed(self, cam, mode, nlog, light=0, movie=1, auto=1, highest=0x9C0, manual=0x600):
        """The exposure context of one video frame."""
        u = cam.u
        pair = lambda address, value: u.mem_write(address, struct.pack('<Ii', 0xC0, value))
        u.mem_write(CONTROL, bytes(0x7000))
        u.mem_write(EXPOSURE_STATE, bytes(0xD0))
        cam.stub(EXPOSURE_TABLES, lambda *_: EXPOSURE_TABLE)
        cam.stub(0x101F5204, lambda *_: 0)                                      # stock test switches
        cam.put(EXPOSURE_TABLE + 0x54, 9)                                       # f/ of the lens: 9 stops at most
        cam.put(EXPOSURE_TABLE + 0x58, 9)
        cam.put(EXPOSURE_CONTEXT, EXPOSURE_LIST)
        cam.put(EXPOSURE_LIST + nl.EXPOSURE_FRAME, CONTROL)
        u.mem_write(EXPOSURE_CONTEXT + 0x10A, b'\1')
        pair(EXPOSURE_CONTEXT + 0x114, 0x1C0)                                   # the lens: f/2.2 to f/11
        pair(EXPOSURE_CONTEXT + 0x124, 0x540)
        pair(EXPOSURE_CONTEXT + 0x30, light)
        for flag in (0x30, 0x34, 0x64):
            cam.put(EXPOSURE_STATE + flag, 1)
        for offset, value in ((nl.FRAME_MOVIE, movie), (nl.FRAME_NLOG, nlog), (nl.FRAME_MODE, mode), (nl.FRAME_AUTO_ISO, auto)):
            u.mem_write(CONTROL + offset, bytes((value,)))
        pair(CONTROL + 0x2CB0, highest)                                         # Maximum sensitivity
        pair(CONTROL + 0x2A7C, manual)                                          # ISO, shutter speed 1/60, f/2.8
        pair(CONTROL + 0x2A74, 0x480)
        pair(CONTROL + 0x2A84, 0x240)
        return EXPOSURE_CONTEXT

    def test_the_iso_limits_change_only_for_nlog_video(self):
        """Stock 0x100D1400 through the hook: 800 at least; the highest auto ISO is 1600 at least."""
        def limits(cam, **case):
            out = CONTROL + 0x6800
            context = self.exposed(cam, **case)
            cam.put(out - 4, 0x55555555)
            cam.put(out + 8, 0x55555555)
            cam.call(nl.ISO_LIMITS, context, out)
            before, high, low, after = struct.unpack('<4i', cam.u.mem_read(out - 4, 16))
            self.assertEqual((before, after), (0x55555555, 0x55555555))
            return high, low
        stock = Camera(self.stock, self.solo[1])
        for _, cam in self.cameras():
            for mode in MODES + (0x21,):
                for auto in (0, 1):
                    for highest in (0x3C0, 0x600, nl.ISO_1600 - 1, nl.ISO_1600, 0x9C0, 0xA80):
                        for movie, nlog in ((0, 0), (0, 1), (1, 0), (1, 1), (1, 2)):
                            case = dict(mode=mode, nlog=nlog, movie=movie, auto=auto, highest=highest, manual=highest)
                            high, low = limits(stock, **case)
                            self.assertEqual(low, 0x3C0)                        # the fault: always ISO 100
                            if (movie, nlog) == (1, 1):
                                low = 0x600
                                if auto or mode != M:
                                    high = max(high, 0x6C0)
                            self.assertEqual(limits(cam, **case), (high, low), case)

    def test_auto_iso_stops_at_800(self):
        """The whole stock exposure of a video frame. The ISO shown is the one sent plus the 3 stops."""
        def result(cam, mode, **case):
            cam.call(EXPOSURE, self.exposed(cam, mode, **case))
            read = lambda address: struct.unpack('<i', cam.u.mem_read(address, 4))[0]
            sent, f_number, shutter = ((read(EXPOSURE_RESULT_M + at) for at in (0xC, 0x14, 0x1C)) if mode == M else
                                       (read(EXPOSURE_RESULT + at) for at in (0x4C, 0x54, 0x5C)))
            return sent + read(EXPOSURE_STATE + 0x40), sent, (f_number, shutter)
        stock = Camera(self.stock, self.solo[1])
        lights = range(-0x600, 0xC01, 0xC0)
        for _, cam in self.cameras():
            for mode in MODES:
                for light in lights:
                    case = dict(mode=mode, light=light)
                    self.assertEqual(result(cam, nlog=0, **case), result(stock, nlog=0, **case), case)
                    was, now = result(stock, nlog=1, **case), result(cam, nlog=1, **case)
                    self.assertEqual(now, (max(was[0], 0x600), max(was[1], 0x3C0), was[2]), case)    # never under ISO 100
                self.assertEqual(result(stock, mode, nlog=1, light=0xC00)[0], 0x3C0)
                self.assertEqual(result(cam, mode, nlog=1, light=0xC00)[0], 0x600)
                self.assertEqual(result(cam, mode, nlog=1, light=-0x600, highest=0x600)[0], 0x6C0)
            for manual in (0x600, 0x6C0, 0xA80):                               # manual ISO stays what was set
                self.assertEqual(result(cam, M, nlog=1, light=0xC00, auto=0, manual=manual)[0], manual)

    # ---- the curve -----------------------------------------------------------------------
    def picture(self, image, report, nlog, forced=None, movie=1, tone=0x80):
        """Stock code from the parameters to the curve tables of one frame. forced: write the number by hand."""
        cam = ten.Camera(image, report)
        ten.load_data(cam, image)
        u = cam.u
        u.mem_map(WORK, WORK_SIZE)
        u.reg_write(ac.UC_ARM_REG_C1_C0_2, u.reg_read(ac.UC_ARM_REG_C1_C0_2) | 0xF << 20)
        u.reg_write(ac.UC_ARM_REG_FPEXC, 0x40000000)
        for address in CALIBRATION:
            cam.stub(address, lambda _, out, __: cam.put(out, CALIBRATED) or 1)
        u.mem_write(CALIBRATED, struct.pack('<32H', *[0x200] * 32))
        u.mem_write(FRAME, b'\1')
        u.mem_write(FRAME + TONE_TUNING, bytes((tone,)))
        u.mem_write(FRAME + nl.FRAME_NLOG, bytes((nlog,)))
        u.mem_write(FRAME + nl.FRAME_MOVIE, bytes((movie,)))
        cam.put(CONTEXT + nl.FRAME_POINTER, FRAME)
        cam.put(CONTEXT + 0x800, CONTEXT)
        numbers = []
        def generator(uc, at, size, where):
            base, offset = where
            if forced is not None:
                uc.mem_write(base + offset, bytes((forced,)))
            numbers.append((uc.mem_read(base + offset, 1)[0], bytes(uc.mem_read(base, 0xA8))))
        for address, where in ((FIRST_GENERATOR, FIRST_STRUCT), (SECOND_GENERATOR, SECOND_STRUCT)):
            u.hook_add(UC_HOOK_CODE, generator, where, begin=address, end=address)
        def run(address, *args):
            for reg, value in zip((ac.UC_ARM_REG_R0, ac.UC_ARM_REG_R1), args):
                u.reg_write(reg, value)
            for i, name in enumerate(ten.SAVED):
                u.reg_write(getattr(ac, 'UC_ARM_REG_' + name), 0xA0000000 + i)
            u.reg_write(ac.UC_ARM_REG_SP, WORK + WORK_SIZE - 0x1000)
            u.reg_write(ac.UC_ARM_REG_LR, ten.RETURN | 1)
            u.emu_start(address | 1, ten.RETURN, count=20_000_000)
            assert u.reg_read(ac.UC_ARM_REG_PC) == ten.RETURN
            for i, name in enumerate(ten.SAVED):
                assert u.reg_read(getattr(ac, 'UC_ARM_REG_' + name)) == 0xA0000000 + i
        results = []
        for function in (FIRST_SETTINGS, SETTINGS):
            u.mem_write(OUTPUTS, bytes(0x20000))
            for i in range(8):
                cam.put(OUTPUTS + 4 * i, OUTPUTS + 0x1000 + 0x2000 * i)
            run(function, CONTEXT + 0x800, OUTPUTS)
            results.append(bytes(u.mem_read(OUTPUTS, 0x12000)))
        # The curve tables, from two outputs of the second function (as 0x1009C8C4 passes them on).
        u.mem_write(CURVE_IN, struct.pack('<5I2BH', CONTEXT, FRAME, WORK + 0x240000, OUTPUTS + 0x1000 + 0x2000 * 2,
                                          OUTPUTS + 0x1000 + 0x2000 * 5, 1, 1, 0))
        u.mem_write(CURVE_OUT, struct.pack('<2I', CURVE, WORK + 0x230000))
        run(CURVES, CURVE_IN, CURVE_OUT)
        results.append(bytes(u.mem_read(CURVE, 0x4000)))
        return numbers, results

    def test_each_hook_does_what_the_stock_instructions_there_do(self):
        def after(image, site, resume, nlog):
            cam = ten.Camera(image, self.solo[1])
            u = cam.u
            u.mem_map(WORK, WORK_SIZE)
            u.mem_write(FRAME, bytes((i * 7 + 3) & 0xFF for i in range(0x3000)))
            u.mem_write(FRAME + nl.FRAME_NLOG, bytes((nlog,)))
            u.mem_write(FRAME + nl.FRAME_MOVIE, b'\1')
            cam.put(CONTEXT + nl.FRAME_POINTER, FRAME)
            for i in range(13):
                u.reg_write(getattr(ac, f'UC_ARM_REG_R{i}'), 0xA0000000 + i)
            u.reg_write(ac.UC_ARM_REG_R4, WORK + 0x8000)
            u.reg_write(ac.UC_ARM_REG_R5, CONTEXT)
            u.reg_write(ac.UC_ARM_REG_R8, 0)
            u.reg_write(ac.UC_ARM_REG_SP, WORK + WORK_SIZE - 0x1000)
            u.emu_start(site | 1, resume, count=100)
            self.assertEqual(u.reg_read(ac.UC_ARM_REG_PC), resume)
            return ([u.reg_read(getattr(ac, 'UC_ARM_REG_' + n)) for n in ('R0', 'R3', 'R4', 'R5', 'R6', 'R7', 'R8', 'R9', 'R10',
                                                                          'R11', 'R12', 'SP')],
                    bytes(u.mem_read(WORK + 0x7F00, 0x200)))
        for site, resume, number in ((nl.FIRST_SITE, nl.FIRST_RESUME, 0x10B), (nl.SECOND_SITE, nl.SECOND_RESUME, 0x104)):
            stock, ours = after(self.stock, site, resume, 0), after(self.solo[0], site, resume, 0)
            self.assertEqual(ours, stock)
            registers, memory = after(self.solo[0], site, resume, 1)
            self.assertEqual(registers, stock[0])
            self.assertEqual([(i, b) for i, (a, b) in enumerate(zip(stock[1], memory)) if a != b], [(number, 1)])

    def test_the_hooks_give_the_stock_generators_the_number_of_nlog(self):
        plain = self.picture(self.stock, self.solo[1], nlog=1)
        self.assertEqual([n for n, _ in plain[0]], [0, 0])                       # the fault: N-Log is ignored
        by_hand = self.picture(self.stock, self.solo[1], nlog=1, forced=1)
        self.assertNotEqual(by_hand[1][2], plain[1][2])
        for name, built in (('alone', self.solo), ('with m900', self.m900)):
            with self.subTest(build=name):
                ours = self.picture(*built, nlog=1)
                self.assertEqual([n for n, _ in ours[0]], [1, 1])
                self.assertEqual(ours, by_hand)                                  # and nothing else is different
                for case in (dict(nlog=0), dict(nlog=0, movie=0), dict(nlog=1, movie=0), dict(nlog=2)):
                    self.assertEqual(self.picture(*built, **case), self.picture(self.stock, self.solo[1], **case), case)

    def test_the_curve_is_the_published_nlog_one(self):
        """10-bit code = 650 (x + 0.0075)^(1/3) up to x = 0.328, then 150 ln x + 619."""
        steps = [(1, 8), (2, 4), (4, 4), (8, 12), (16, 8), (32, 24), (64, 16), (128, 16), (256, 4)]
        x, table = [0], self.picture(*self.solo, nlog=1)[1][2]
        for step, count in steps:
            for _ in range(count):
                x.append(x[-1] + step)
        codes = [v / 32 for v in struct.unpack_from(f'<{len(x)}H', table, 0x798)]
        self.assertEqual(codes[0], 128)
        self.assertEqual(codes, sorted(codes))
        for position, code in zip(x[2:], codes[2:]):
            light = position * 0.0004584
            published = 650 * (light + 0.0075) ** (1 / 3) if light < 0.328 else 150 * math.log(light) + 619
            self.assertLess(abs(code - published), 1.5, (light, code, published))

    def test_nlog_takes_the_place_of_the_picture_control_curve(self):
        """Fine-tuning the Picture Control bends the normal curve and leaves the N-Log one alone."""
        curves = {nlog: {self.picture(*self.solo, nlog=nlog, tone=tone)[1][2][:TONE_CURVE] for tone in (0, 0x80, 0x88)}
                  for nlog in (0, 1)}
        self.assertEqual({nlog: len(different) for nlog, different in curves.items()}, {0: 3, 1: 1})


if __name__ == '__main__':
    unittest.main()
