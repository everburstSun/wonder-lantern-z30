# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Wonder Lantern Z30 contributors
# https://github.com/WonderLantern/wonder-lantern-z30
"""Test feature: ask for 10-bit HDMI output from a menu row (docs/hdmi-10bit.md).

Z30 C1.20 keeps the Z6 "Output data depth" setting (Z6 key 0x116D, Z30 0x146D: 0 is
10-bit, 1 is 8-bit) with its readers and the code that sets the HDMI mode; only the
menu is gone. The stock predicate 0x10463AFA asks for 10-bit when the camera is in movie
mode, the setting reads 0 and the connected display reports 10-bit support.

Nine edits:
  - a hook in front of 0x100F303C(key, &value), where every settings read ends. While the
    menu (hdmi_10bit_ui.py) is not at 8-bit, key 0x146D reads 0; every other key, and this
    one at 8-bit, goes on to the hook already there (m900) or to stock;
  - a counter in front of 0x1045538C(mode, depth), the one stock function that hands the
    HDMI driver its mode: it counts the calls that ask for 10-bit and changes nothing. The
    predicate also needs the live-view service running (0xC181F6FC not 0, 3 or 4), so the
    output may be 8-bit again while the menu is on screen; the count shows what live view did;
  - a guard near the end of 0x10191998, which fills the live-view control block: it puts the
    frame depth (+0x46C) back to 8-bit unless the menu asks for 10-bit frames in 1080p movie
    mode. Every stock reader of the depth takes it from this block;
  - a hook in 0x104B9360, which fills the request that starts live view: it asks for 10-bit
    there only when the menu asks for 10-bit frames;
  - the call of the predicate in 0x10463B2C, which lists the values the camera's own menu may
    offer for key 0x146D: always 8-bit alone, as on every Z30;
  - a hook in 0x10146174, which describes each HDMI frame, to give 10-bit frames enough memory;
  - a hook in 0x100E9CAE, which divides the line memory of the HDMI stage for a live-view mode,
    to give 10-bit chroma lines enough of it;
  - a test in 0x1046536E, which halves the resolution of the icon layer on the camera screen
    while the HDMI signal is 10-bit: the layer now keeps the size it has at 8-bit;
  - the end of 0x100AAD52, which hands the stage in front of HDMI its new picture settings
    for every frame: at 10-bit they keep the output depth the stage was started with.
The stored setting is never written: at 8-bit, after a restart or without the card file the
camera reads its own value again (8-bit from the factory).

Why frames need their own memory: the predicate's answer also changes the HDMI frames from
4:2:0 8-bit to 4:2:2 in 12-bit words (stride 2880, two planes of 0x2F7600 bytes at 1080p).
The Z6 has 0x677200 bytes per frame with the chroma at 0x33B900; the Z30 kept the format
code, but its frames are 0x339800 bytes with the chroma at 0x226500. The planes overlap and
each frame runs 0x1E4300 bytes past its end; behind the last one is the memory of the
camera's own screen. That fits what a camera did without this fix: both pictures garbled,
then a hang.
At 4K the frame between sensor and HDMI (0x10145752) does not fit either, so 4K stays 8-bit.

Why the lines need more memory: the HDMI stage corrects the lens distortion from the last 104
lines (10-bit) of the frame before it. It keeps them in 13 blocks of 64 KiB, divided by one of
three tables. The Z30 table for these modes has six blocks for luma, three for chroma, three
for the lines going out and one for the small picture of path 7. 104 lines of 4:2:2 in 12-bit
words need 0x49200 bytes for chroma as for luma, and three blocks hold 0x30000: 68 lines and a
piece. A frame saved on a camera has chroma 0 in 36 of every 104 lines at exactly that limit,
which is the green band. The Z6 divides them five and five and lets path 7 (path 6 there) use
the end of the fifth luma block; the hook does the same while the mode is a 10-bit one.

Why the icons were drawn wrong with either 10-bit choice: the half-size layer is the Z6 manual's
"icons are displayed at low resolution". Half of the Z30's 720 pixels is 360. The code that
draws the layer rounds that up to 368 (0x103BCEA6, a multiple of 16) and the code that shows it
reads lines of 360 (0x103C05D2), so every line starts 8 pixels further off. Photos of a camera
show just that: 16 screen pixels every two lines. The focus frames are on another layer, which
is never halved, and were right.

Why the picture settings: the stage writes 10 bits when byte +0xEA of part +0x380 of its settings
is 1. Stock sets it when live view starts (0x100AAAF0, from +0x384 of the context: 2 at 10-bit)
but not in the settings that replace them with every frame, where it is 0. Frames saved on a
camera were in the 10-bit format with the low four of 12 bits always 0, and the settings last
used had the 0. The Z6 code is the same here, so this is not yet proved to be the only cause.

0x1B01 / 0x1B02, which research/nlog_trial.py forces, are battery states (written by
0x102358BA), not this setting.
"""
import struct
from ...assembly import assemble, constant as c, invoke as n, jump
from ..research.nlog_trial import GETTER, GETTER_RESUME, GETTER_STOCK, OUR_JUMP_PREFIX, _take_over_getter
from . import hdmi_10bit_ui as ui

DEPTH_KEY = 0x146D
DEPTH_10, DEPTH_8 = 0, 1     # stock values of the setting
HOOK_SIZE = 96
SET_OUTPUT = 0x1045538C      # (mode, depth): keeps both in OUTPUT_STATE, calls the driver when they changed
SET_OUTPUT_STOCK = bytes.fromhex('70b5db4d04460e46')   # push {r4-r6,lr}; ldr r5,=OUTPUT_STATE; mov r4,r0; mov r6,r1
COUNTER_SIZE = 80

# The live-view control block (byte offsets).
MOVIE, MAGNIFIED, OUTPUTS, HDMI_RECT = 0x00, 0x107, 0xAC, 0xEC     # OUTPUTS bit 2: HDMI; rect: 4 int16
FRAME_DEPTH, FRAME_SIZE, FRAME_RATE = 0x46C, 0x4D5, 0x4D6          # 0: 10-bit; 1: 1080, 2: 4K; 0/1: 120p/100p
GUARD_SITE, GUARD_RESUME = 0x10191C9A, 0x10191CA6     # every path meets here; no call in the window
GUARD_STOCK = bytes.fromhex('94f8ec1394f8ed0394f8ee23')            # ldrb r1,[r4,#0x3ec]; r0,#0x3ed; r2,#0x3ee
GUARD_SIZE = 160
REQUEST_SITE, REQUEST_RESUME = 0x104B93CC, 0x104B93E6  # after bl PREDICATE; +0x44 of the request: 1 is 8-bit
REQUEST_STOCK = bytes.fromhex('01004ff001004ff00005')               # movs r1,r0; mov.w r0,#1; mov.w r5,#0
REQUEST_DEPTH, REQUEST_SIZE = 0x44, 64
LIST_SITE, LIST_STOCK, LIST_8BIT = 0x10463B44, bytes.fromhex('fff7d9ff'), bytes.fromhex('002000bf')  # bl PREDICATE -> movs r0,#0; nop
FRAME_HOOK, FRAME_RESUME = 0x10146198, 0x101461A2
FRAME_HOOK_STOCK = bytes.fromhex('2846c5f804d0fff7dffe')           # mov r0,r5; str sp,[r5,#4]; bl DESCRIBE
DESCRIBE = 0x10145F60        # (frame, control block): format, strides and plane addresses
FRAME_HOOK_SIZE = 288
# Line memory of the HDMI stage. A table has three rows of 13: space (0: lines coming in, 1: lines
# going out, 2: path 7), plane, and which block of that plane. 0x100E9CAE(mode, stage) copies one
# table for the mode and hands it to the driver; no path runs then.
LINES_SITE = 0x100E9CE6      # ldr r0,=LINES_COPY; strb.w r3,[r4,#0x7dd]; cbz r3,first table; cmp r3,#1
LINES_STOCK = bytes.fromhex('c94884f8dd3723b1012b')
LINES_FIRST, LINES_REST, LINES_DONE = 0x100E9CF8, 0x100E9CF0, 0x100E9D12
LINES_COPY = 0xC236BB50      # +4: the table in use
LINES_TABLE = 0xC18ECA30     # the second stock table, for the video modes 6..15, 20 and 21
LINES_TABLE_STOCK = bytes((*[0] * 9, 1, 1, 1, 2,  *[0] * 6, 1, 1, 1, 0, 1, 2, 0,  *range(6), 0, 1, 2, 0, 0, 0, 0))
LINES_TABLE_10 = bytes((*[0] * 10, 1, 1, 1,  *[0] * 5, *[1] * 5, 0, 1, 2,  *range(5), *range(5), 0, 0, 0))    # the Z6 one
STAGE_10BIT = 0x7C4          # stage block: 1 in the 10-bit modes, set by 0x1009A3C6 just before
MEMCPY = 0x10199BDC          # ARM code
# Path 7 keeps 24 lines of 64 pixels: (address, bytes, stock, 10-bit). The two selectors are 4 + space.
PATH7 = 0xC18EF000
PATH7_LINES = ((PATH7 + 0x55, 1, 0x06, 0x04), (PATH7 + 0xE8, 1, 2, 0),             # written to; space
               (PATH7 + 0xF4, 4, 0, 0x4E000), (PATH7 + 0x12E, 1, 0x66, 0x44))      # offset (as the Z6); read from
LINES_SIZE = 160
# The icon layer: 0x1045BD1C answers 1 with HDMI connected, key 0x146D at 10-bit and movie mode.
ICONS_SITE, ICONS_STOCK, ICONS_FULL = 0x10465372, bytes.fromhex('f6f7d3fc'), bytes.fromhex('002000bf')  # bl 0x1045BD1C -> movs r0,#0; nop
# Picture settings of the stage in front of HDMI, for each frame. r5: its context, r4: its list.
SETTINGS_SITE, SETTINGS_RESUME = 0x100AADC4, 0x100AADCC    # both paths meet here; no call in the window
SETTINGS_STOCK = bytes.fromhex('d5f8740344f8cc0f')         # ldr.w r0,[r5,#0x374]; str r0,[r4,#0xcc]!
SETTINGS_DEPTH = 0x100AAAF0  # (context, list): writes the output depth
CONTEXT_DEPTH, CONTEXT_10BIT = 0x384, 2                    # set by 0x1009962C for the mode
SETTINGS_SIZE = 48
# Memory: one layout per live-view mode; layout 4 is 1080p movie. Its table entry for the
# HDMI frames (class 0x1D) and the frames 0x100F488A numbers from 0 (five or six).
LAYOUT, LAYOUT_1080 = 0xC2664874, 4
POOL_ENTRY = 0x11572E3C      # +4 total, +8 per frame, +16 address
POOL, POOL_FRAME, POOL_FRAMES = 0xEDE3B000, 0x339800, 6
CHROMA_10 = 0x33B900         # the Z6 value
PLANE_10 = 2880 * 1080       # 1920 pixels in 12-bit words, 1080 lines
FRAME_10 = CHROMA_10 + PLANE_10
# Frames 0 and 1 take two pool frames each. Frames 2..5 go to image memory no class of
# layouts 3, 4 and 5 uses; in layout 2 (photo) it is the end of the raw picture buffer.
SPARE, SPARE_END, SPARE_STEP = 0xBB8D1000, 0xBD20E200, 0x640000
IN_POOL = 2
# Stock code the feature relies on but does not change; a difference stops the build.
STOCK = {
    0x10463AFA: '7fb500240646f7f7e3fb78b141f26d4001f03bff',   # predicate: movie mode, then key 0x146D
    ui.HDMI_CONNECTED: '43f2005010b50af0cff9012800d0',         # key 0x3500 == 1
    ui.DISPLAY_DEPTHS: '09b16ff70bbe',                         # (mode, out[4]) -> out[1]: takes 10-bit
    ui.OUTPUT_READY: '6ff780b9',
    0x10145F60: '2de9f04f0026304f85b04661',                      # describes one HDMI frame
    0x104B93C8: 'aaf797fb',                                    # the request asks the predicate
    0x10463B48: '012841f26d4104a800918df8044003900ed00120',    # one value for the menu, or two
    0x104B93D6: '01d0012902d084f8440001e084f84450',            # and stores 1 for 8-bit, 0 for 10-bit
    0x1014602C: '95f8d504022800d1fb4f95f8ac004007ded595f86c040028dad121766376d7e7',   # its 10-bit format
    0x1014618E: '86f758fb04000bd04146',                        # the frame's address, before our hook
    0x100E9CF0: '05d0022b0dd106e0c549272206e0c4492722283102e0c24927225031001daff066ef',   # copies the chosen table
    0x1009A412: '9849091f0728c1f8',                            # sets the stage block's flags for the mode
    0x100EB2D2: 'd4f8c407',                                    # and the HDMI stage picks its lines from it:
    0x100EB2D8: '6822',                                        # 104 at 10-bit
    0x1045BD1C: '10b5002443f2005009f02efe01280dd141f26d4009f028fe',   # HDMI, key 0x146D, movie mode
    0x10465376: '00b1b4b101210846',                            # its answer 0: full size
    0x100AAAF0: 'd1f8a010002907d090f8840310b1022802d1012081f8ea007047',   # 0 -> 0, 2 -> 1
    0x100AAD52: '70b50c46054611462046',                        # r4 the list, r5 the context
    0x100AADCC: '2846',
    0x100996CC: '84f884535ee584f88413',                        # the context's depth
    ui.APPLY_MODE: '70b50225044686b0fff7c8ff06460ef021fb01463046fff7',
    # The HDMI output resolution rows of the stock menu: the same calls after a choice.
    0x104CFD44: '10b595f723fe84f76ef800280ad00021012085f7a6fb07223348bde81040032184f722b9',
}


def hook_source(get, previous=None):
    """r0 key, r1 &value -> r0 1 (found). Runs on any task, at every settings read."""
    chain = (f'ldr.w pc,={previous | 1};' if previous else
             f'push {{r3-r5,lr}};mov r4,r1;movs r1,#0;str r1,[r4];ldr.w pc,={GETTER_RESUME | 1};')
    return (f'movw r2,#{DEPTH_KEY};uxth r3,r0;cmp r3,r2;bne h10_next;'
            f'push {{r0,r1,r4,lr}};{n(get)}cbz r0,h10_off;ldr r0,[r0];subs r0,#{ui.OUTPUT_ONLY};'
            f'cmp r0,#{ui.FRAMES - ui.OUTPUT_ONLY};bhi h10_off;'
            f'pop {{r0,r1,r4,lr}};movs r2,#{DEPTH_10};str r2,[r1];movs r0,#1;bx lr;'
            f'h10_off:pop {{r0,r1,r4,lr}};'
            f'h10_next:{chain}')


def counter_source(get):
    """The displaced prologue, then +1 for a 10-bit request; r1 stays the driver's argument."""
    return (f"push {{r4-r6,lr}};mov r4,r0;mov r6,r1;cmp r6,#1;bne h10_go;"
            f"{n(get)}cbz r0,h10_go;ldr r1,[r0,#{ui.REQUESTS}];adds r1,#1;str r1,[r0,#{ui.REQUESTS}];"
            f"h10_go:mov r1,r6;{c('r5', ui.OUTPUT_STATE)}ldr.w pc,={SET_OUTPUT + 8 | 1};")


def guard_source(get):
    """r4: the control block, filled. Only movie mode in 1080 lines keeps 10-bit frames."""
    return (f"ldrb.w r0,[r4,#{FRAME_DEPTH}];cmp r0,#0;bne h10_go;"
            f"{n(get)}cbz r0,h10_8;ldr r0,[r0];cmp r0,#{ui.FRAMES};bne h10_8;"
            f"ldrb r0,[r4,#{MOVIE}];cmp r0,#1;bne h10_8;"
            f"ldrb.w r0,[r4,#{MAGNIFIED}];cmp r0,#0;bne h10_8;"
            f"ldrb.w r0,[r4,#{OUTPUTS}];lsls r0,r0,#29;bpl h10_8;"
            f"ldrb.w r0,[r4,#{FRAME_SIZE}];cmp r0,#1;bne h10_8;"
            f"ldrb.w r0,[r4,#{FRAME_RATE}];cmp r0,#1;bhi h10_go;"
            f"h10_8:movs r0,#1;strb.w r0,[r4,#{FRAME_DEPTH}];"
            f"h10_go:ldrb.w r1,[r4,#0x3ec];ldrb.w r0,[r4,#0x3ed];ldrb.w r2,[r4,#0x3ee];ldr.w pc,={GUARD_RESUME | 1};")


def request_source(get):
    """r0 the predicate's answer, r4 the request; stock needs r5 0 after this and loads r0..r3 again."""
    return (f"movs r5,#{DEPTH_8};cmp r0,#1;bne h10_put;{n(get)}cbz r0,h10_put;ldr r0,[r0];cmp r0,#{ui.FRAMES};bne h10_put;"
            f"movs r5,#{DEPTH_10};h10_put:strb.w r5,[r4,#{REQUEST_DEPTH}];movs r5,#0;ldr.w pc,={REQUEST_RESUME | 1};")


def frame_source(get):
    """r5 the frame to describe, r8 the control block, [sp] the frame's address in the pool.

    Same test as the stock 10-bit branch. A 10-bit frame gets its new address before stock
    describes it and the wider chroma offset after; one without a place is described as 8-bit.
    """
    build = f"mov r0,r5;mov r1,r8;{n(DESCRIBE)}"
    return (f"str.w sp,[r5,#4];push {{r4,r6,r7,lr}};ldr r4,[r5,#4];"
            f"ldrb.w r0,[r8,#{FRAME_DEPTH}];cmp r0,#0;bne h10_stock;"
            f"ldrb.w r0,[r8,#{MOVIE}];cmp r0,#1;bne h10_stock;ldrb.w r0,[r8,#1];cmp r0,#0;bne h10_stock;"
            f"ldrb.w r0,[r8,#{OUTPUTS}];lsls r0,r0,#29;bpl h10_stock;"
            f"{c('r0', LAYOUT)}ldrb r0,[r0];cmp r0,#{LAYOUT_1080};bne h10_8;"
            f"ldrb.w r0,[r8,#{FRAME_SIZE}];cmp r0,#1;bne h10_8;"
            f"ldrsh.w r0,[r8,#{HDMI_RECT + 4}];ldrsh.w r1,[r8,#{HDMI_RECT}];subs r0,r0,r1;"
            f"cmp.w r0,#1920;bhi h10_8;"
            f"ldrsh.w r0,[r8,#{HDMI_RECT + 6}];ldrsh.w r1,[r8,#{HDMI_RECT + 2}];subs r0,r0,r1;"
            f"movw r1,#1080;cmp r0,r1;bhi h10_8;"
            f"ldr r0,[r4];{c('r6', POOL)}cmp r0,r6;blo h10_8;subs r0,r0,r6;"
            f"{c('r1', POOL_FRAME)}udiv r2,r0,r1;mls r3,r2,r1,r0;cmp r3,#0;bne h10_8;"
            f"cmp r2,#{POOL_FRAMES - 1};bhi h10_8;"
            f"cmp r2,#{IN_POOL};blo h10_pool;"
            f"subs r2,#{IN_POOL};{c('r1', SPARE_STEP)}{c('r6', SPARE)}b h10_place;"
            f"h10_pool:lsls r1,r1,#1;"
            f"h10_place:mla r0,r2,r1,r6;str r0,[r4];"
            f"{build}ldr r0,[r5,#0x2c];{c('r1', CHROMA_10)}adds r0,r0,r1;str r0,[r5,#0x30];"
            f"{n(get)}cbz r0,h10_done;ldr r1,[r0,#{ui.FRAMES_BUILT}];adds r1,#1;str r1,[r0,#{ui.FRAMES_BUILT}];"
            f"b h10_done;"
            f"h10_8:movs r0,#1;strb.w r0,[r8,#{FRAME_DEPTH}];{build}"
            f"movs r0,#0;strb.w r0,[r8,#{FRAME_DEPTH}];b h10_done;"
            f"h10_stock:{build}"
            f"h10_done:pop {{r4,r6,r7,lr}};ldr.w pc,={FRAME_RESUME | 1};")


def lines_source(table):
    """r3 the table for this mode (0..2), r4 the stage block, r5 the caller's; r6 is free here."""
    def path7(ten):
        return c('r0', PATH7) + ''.join(
            f"mov.w r1,#{row[2 + ten]:#x};str{'b' if row[1] == 1 else ''}.w r1,[r0,#{row[0] - PATH7:#x}];" for row in PATH7_LINES)
    return (f"strb.w r3,[r4,#0x7dd];cmp r3,#1;bne h10_stock;ldr.w r6,[r4,#{STAGE_10BIT:#x}];cbz r6,h10_stock;{path7(1)}"
            f"{c('r0', LINES_COPY + 4)}{c('r1', table)}movs r2,#{len(LINES_TABLE_10)};{n(MEMCPY, thumb=False)}"
            f"ldr.w pc,={LINES_DONE | 1};"
            f"h10_stock:{path7(0)}{c('r0', LINES_COPY)}cmp r3,#0;bne h10_rest;ldr.w pc,={LINES_FIRST | 1};"
            f"h10_rest:cmp r3,#1;ldr.w pc,={LINES_REST | 1};")


def settings_source():
    """One call more near the end of 0x100AAD52; at 8-bit the settings stay as they came."""
    return (f"ldrb.w r0,[r5,#{CONTEXT_DEPTH:#x}];cmp r0,#{CONTEXT_10BIT};bne h10_go;"
            f"mov r0,r5;mov r1,r4;{n(SETTINGS_DEPTH)}"
            f"h10_go:ldr.w r0,[r5,#0x374];str r0,[r4,#0xcc]!;ldr.w pc,={SETTINGS_RESUME | 1};")


def add(plan):
    """After m900 (its hook on the same entry is kept) and the menu framework (the row's state)."""
    get = getattr(plan, 'hdmi10_get', None)
    if not get:
        raise ValueError('hdmi-10bit needs its menu page (the menu framework)')
    im = plan.image
    if im.read(GETTER, len(GETTER_STOCK)) != GETTER_STOCK:
        raise ValueError('Unexpected stock settings read entry')
    for address, code in STOCK.items():
        if im.read(address, len(code) // 2) != bytes.fromhex(code):
            raise ValueError(f'hdmi-10bit: unexpected stock code at {address:#x}')
    if im.words(0x104556FC, 1)[0] != ui.OUTPUT_STATE:
        raise ValueError('hdmi-10bit: unexpected stock HDMI state address')
    entry = im.words(POOL_ENTRY, 5)
    if (entry[1], entry[2], entry[4]) != (POOL_FRAMES * POOL_FRAME, POOL_FRAME, POOL):
        raise ValueError('hdmi-10bit: unexpected stock HDMI frame memory')
    if im.read(LINES_TABLE, len(LINES_TABLE_STOCK)) != LINES_TABLE_STOCK or any(
            int.from_bytes(im.read(at, size), 'little') != stock for at, size, stock, _ in PATH7_LINES):
        raise ValueError('hdmi-10bit: unexpected stock line memory')
    previous = _take_over_getter(plan)
    hook = plan.alloc(bytes(HOOK_SIZE))
    plan.put(hook, assemble(hook_source(get, previous), hook, HOOK_SIZE))
    plan.edit(GETTER, OUR_JUMP_PREFIX + struct.pack('<I', hook | 1),
              f'hdmi-10bit: read {DEPTH_KEY:#06x} as 10-bit while the row is on', GETTER_STOCK)
    counter = plan.alloc(bytes(COUNTER_SIZE))
    plan.put(counter, assemble(counter_source(get), counter, COUNTER_SIZE))
    plan.edit(SET_OUTPUT, jump(SET_OUTPUT, counter), 'hdmi-10bit: count the 10-bit requests', SET_OUTPUT_STOCK)
    guard = plan.alloc(bytes(GUARD_SIZE))
    plan.put(guard, assemble(guard_source(get), guard, GUARD_SIZE))
    plan.edit(GUARD_SITE, jump(GUARD_SITE, guard, len(GUARD_STOCK)), 'hdmi-10bit: 8-bit frames unless 1080p movie', GUARD_STOCK)
    request = plan.alloc(bytes(REQUEST_SIZE))
    plan.put(request, assemble(request_source(get), request, REQUEST_SIZE))
    plan.edit(REQUEST_SITE, jump(REQUEST_SITE, request, len(REQUEST_STOCK)),
              'hdmi-10bit: ask live view for 10-bit only with 10-bit frames', REQUEST_STOCK)
    plan.edit(LIST_SITE, LIST_8BIT, 'hdmi-10bit: the menu value list stays 8-bit', LIST_STOCK)
    frame = plan.alloc(bytes(FRAME_HOOK_SIZE))
    plan.put(frame, assemble(frame_source(get), frame, FRAME_HOOK_SIZE))
    plan.edit(FRAME_HOOK, jump(FRAME_HOOK, frame, len(FRAME_HOOK_STOCK)),
              'hdmi-10bit: memory for 10-bit HDMI frames', FRAME_HOOK_STOCK)
    lines = plan.alloc(bytes(LINES_SIZE))
    plan.put(lines, assemble(lines_source(plan.alloc(LINES_TABLE_10)), lines, LINES_SIZE))
    plan.edit(LINES_SITE, jump(LINES_SITE, lines, len(LINES_STOCK)), 'hdmi-10bit: line memory for 10-bit chroma', LINES_STOCK)
    plan.edit(ICONS_SITE, ICONS_FULL, 'hdmi-10bit: icons on the camera screen stay full size', ICONS_STOCK)
    settings = plan.alloc(bytes(SETTINGS_SIZE))
    plan.put(settings, assemble(settings_source(), settings, SETTINGS_SIZE))
    plan.edit(SETTINGS_SITE, jump(SETTINGS_SITE, settings, len(SETTINGS_STOCK)),
              'hdmi-10bit: keep the 10-bit depth in the settings of each frame', SETTINGS_STOCK)
    plan.features['hdmi_10bit'] = dict(
        key=hex(DEPTH_KEY), hook=hex(hook | 1), counter=hex(counter | 1), guard=hex(guard | 1), request=hex(request | 1),
        frame_hook=hex(frame | 1), lines_hook=hex(lines | 1),
        settings_hook=hex(settings | 1), chained=previous and hex(previous | 1),
        default='OFF (stock 8-bit)', saved=False, stored_setting_unchanged=True, camera_verified=False)
