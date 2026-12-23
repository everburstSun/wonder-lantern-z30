# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Wonder Lantern Z30 contributors
# https://github.com/WonderLantern/wonder-lantern-z30
"""tools/replay_image.py: what the QEMU tools write is the built EG, byte for byte."""
import importlib.util
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / 'tools'
SOURCE = ROOT / 'Z_30_0120.bin'
spec = importlib.util.spec_from_file_location('replay_image', TOOLS / 'replay_image.py')
replay_image = importlib.util.module_from_spec(spec)
spec.loader.exec_module(replay_image)
try:
    import keystone
except ImportError:
    keystone = None

# Compares the whole image with stock and writes every differing byte.
WHOLE_IMAGE = {'verify_wireless_update_qemu.py'}


def region(name, offset, data):
    return dict(name=name, offset=hex(offset), size=len(data),
                replacement_sha256=replay_image.hashlib.sha256(data).hexdigest())


class WriteUnlistedTests(unittest.TestCase):
    def test_writes_both_kinds_from_the_image(self):
        image = b'stock' + b'CODE' + bytes(6) + b'end'
        report = dict(reclaimed_writes=[region('reclaimed:x', 5, b'CODE')],
                      zeroed_ranges=[dict(name='reclaimed-unused:x', offset='0x9', size=6)])
        writes = []
        self.assertEqual(replay_image.write_unlisted(lambda *w: writes.append(w), image, report), 10)
        self.assertEqual(writes, [(0x10020005, b'CODE'), (0x10020009, bytes(6))])

    def test_a_report_without_them_writes_nothing(self):
        self.assertEqual(replay_image.write_unlisted(self.fail, b'stock', dict(edits=[])), 0)

    def test_an_image_of_another_build_is_refused(self):
        for report in (dict(reclaimed_writes=[region('reclaimed:x', 0, b'CODE')]),
                       dict(zeroed_ranges=[dict(name='reclaimed-unused:x', offset='0x0', size=4)])):
            with self.assertRaises(ValueError):
                replay_image.write_unlisted(self.fail, b'code....', report)

    def test_every_tool_that_replays_a_report_uses_it(self):
        replaying = [p for p in sorted(TOOLS.glob('*_qemu.py'))
                     if re.search(r"""\[['"]edits['"]\]""", p.read_text(encoding='utf-8')) and p.name not in WHOLE_IMAGE]
        self.assertGreater(len(replaying), 20)
        for path in replaying:
            code = path.read_text(encoding='utf-8')
            for needed in (r'from replay_image import write_unlisted\n', r'\n *write_unlisted\('):
                self.assertRegex(code, needed, f'{path.name} writes only the edits of a build: '
                                 'call replay_image.write_unlisted before the guest runs')


@unittest.skipUnless(keystone and SOURCE.exists(), 'needs keystone and Z_30_0120.bin')
class BuiltImageTests(unittest.TestCase):
    def test_edits_tail_and_unlisted_ranges_give_the_built_eg(self):
        from z30_extensions.build import build
        from z30_extensions.container import extract_eg
        stock = extract_eg(SOURCE.read_bytes())
        image, report = build(stock, ['m900', 'iso-double-click'])
        self.assertTrue(report['reclaimed_writes'] and report['zeroed_ranges'])
        guest = bytearray(stock)

        def write(address, data):
            at = address - replay_image.BASE
            guest[at:at + len(data)] = data
        for edit in report['edits']:
            at, old = int(edit['offset'], 16), bytes.fromhex(edit['expected_hex'])
            self.assertEqual(guest[at:at + len(old)], old)
            write(replay_image.BASE + at, bytes.fromhex(edit['replacement_hex']))
        write(replay_image.BASE + len(stock) - 2, image[len(stock) - 2:])
        self.assertNotEqual(bytes(guest), image)
        replay_image.write_unlisted(write, image, report)
        self.assertEqual(bytes(guest), image)


if __name__ == '__main__':
    unittest.main()
