# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Wonder Lantern Z30 contributors
# https://github.com/WonderLantern/wonder-lantern-z30
"""HDMI 10-bit test: write the last live-view frames to the card (docs/hdmi-10bit.md).

10-bit frames came out with green bands that bend with the lens correction, on HDMI and on
the camera screen alike. A file saved here showed why (hdmi_10bit.py, line memory), and also
that the frames before the HDMI stage hold only 8 significant bits. The next one shows whether
the depth now stays in the quality block, and the size of the icon layer on the camera screen.
OK on the last row of the page writes A:\\HDMI10-n.BIN (n is the choice on the page, so an
8-bit file can be compared with a 10-bit one): both frames between the sensor and the HDMI
stage (class 0x1B), HDMI frames 0 and 1, one frame of the camera screen, the settings of the
stages that made them, those of the display layers and the picture quality block the first
stage last read. Nothing is
changed in memory. tools/hdmi_10bit_frames.py reads it.

The frames are read where they lie, after the menu stopped live view. Whether the menu leaves
them alone is not known; the reader reports what it finds.

File: the regions one after the other (every size a multiple of 4 KiB), then the footer:
magic, version, number of regions, (address, bytes) for each, then STATUS words read when
the file was written: menu state (choice, unused, requests, 10-bit frames), memory layout,
HDMI mode and depth last sent to the driver, and where the quality block was read. Its address
changes from run to run, so its region has address 0; without a block (live view never ran)
the word is 0 and the region repeats the first stage's lists.
"""
import struct
from ...assembly import constant as c, invoke as n
from ..menu.config_store import CACHE_CLEAN, CLOSE, CREATE, FD_WRITE, MEMSET, OPEN, SET_PATH
from ..menu.layout import SUCCESS

MAGIC, VERSION = 0x44303148, 1                         # 'H10D'
PATHS = tuple(f'A:\\HDMI10-{i}.BIN' for i in range(3))
# Main RAM is cached and written by this CPU, so it is cleaned first; the frames are not cached.
REGIONS = (
    (0xEFC2C000, 0x59C000), (0xF0D31800, 0x59C000),    # sensor frames of layout 4 (0x1105800 apart)
    (0xEDE3B000, 0x633000), (0xEE4AE000, 0x633000),    # HDMI frames 0 and 1 of hdmi_10bit.py
    (0xEF194000, 0x1C4000),                            # camera screen, first frame of class 0x1C
    (0xC18EF000, 0x5000),                              # second stage: line buffers, scaling
    (0xC236B000, 0x3000),                              # first stage: the two register lists
    (0xC237C000, 0xB000),                              # live-view settings
    (0xC2664000, 0x2000),                              # frame memory in use
    (0xC1D87000, 0x4000),                              # display layers: size, position, scale
    (0, 0x2000),                                       # picture quality block, found through QUALITY
)
# The first stage's two lists hold a pointer to part +0x380 of the block; bytes +0xEA..+0xEC of that
# part are its output depth and two unknown switches.
QUALITY, QUALITY_NEXT, QUALITY_PART, QUALITY_NONE = 0xC236BC6C, 0x8F0, 0x380, 0xC236B000
# The icon layer of the camera screen: right shift of its width, then of its height (0x104B5E30(1, 1, 0) + 0x1B8).
ICON_SCALE = 0xC1D879F0
CACHED = (0xC1800000, 0xC7A00000)
QUALITY_SPAN = 0x6100000                               # a block starts this far into CACHED at most
CHUNK = 0x100000
LAYOUT, OUTPUT_STATE = 0xC2664874, 0xC18200B8
STATUS = ('choice', 'unused', 'requests', 'frames_10bit', 'layout', 'hdmi_mode', 'hdmi_depth', 'quality')
SIZE = 576


def footer(regions=REGIONS):
    return struct.pack('<3I', MAGIC, VERSION, len(regions)) + b''.join(struct.pack('<2I', *r) for r in regions)


def prepare(plan):
    assert all(size and size % 0x1000 == 0 and address % 64 == 0 for address, size in REGIONS)
    assert REGIONS[-1][0] == 0 and QUALITY_SPAN + REGIONS[-1][1] <= CACHED[1] - CACHED[0] and STATUS[-1] == 'quality'
    return dict(footer=plan.alloc(footer()), paths=plan.alloc(struct.pack(
        f'<{len(PATHS)}I', *(plan.alloc(p.encode('ascii') + b'\0') for p in PATHS))))


def source(get, data):
    """() -> r0 1 when the whole file was written and closed. Menu task only; it waits for the card.

    sp+0: the file object (+8 its number, -1 while closed); sp+48: bytes written; sp+52: STATUS.
    """
    table = data['footer'] + 12
    return f'''push {{r4-r9,lr}};sub sp,#92;movs r9,#0;
        {n(get)}cmp r0,#0;beq out;ldm r0,{{r1-r4}};cmp r1,#{len(PATHS) - 1};bhi out;
        add r5,sp,#52;stm r5!,{{r1-r4}};mov r4,r1;
        {c('r0', LAYOUT)}ldrb r1,[r0];{c('r0', OUTPUT_STATE)}ldrd r2,r3,[r0,#0x38];stm r5!,{{r1-r3}};
        {c('r0', QUALITY)}ldr r1,[r0];cbnz r1,quality;ldr.w r1,[r0,#{QUALITY_NEXT:#x}];quality:sub.w r1,r1,#{QUALITY_PART:#x};
        bfc r1,#0,#12;{c('r0', CACHED[0])}subs r0,r1,r0;cmp.w r0,#{QUALITY_SPAN:#x};it hs;movhs r1,#0;str r1,[r5];
        mov r0,sp;movs r1,#48;{n(MEMSET)}mvn r0,#0;str r0,[sp,#8];
        {c('r1', data['paths'])}ldr r1,[r1,r4,lsl #2];mov r0,sp;{n(SET_PATH)}
        mov r0,sp;{c('r1', CREATE)}movs r2,#0;{n(OPEN)}{c('r1', SUCCESS)}cmp r0,r1;bne out;
        {c('r4', table)}movs r5,#{len(REGIONS)};
        region:ldm r4!,{{r6,r7}};cmp r6,#0;bne fixed;ldr r6,[sp,#{52 + 4 * len(STATUS) - 4}];cmp r6,#0;bne fixed;{c('r6', QUALITY_NONE)}
        fixed:{c('r0', CACHED[0])}subs r0,r6,r0;cmp.w r0,#{CACHED[1] - CACHED[0]:#x};bhs chunk;
        mov r0,r6;mov r1,r7;{n(CACHE_CLEAN)}
        chunk:mov r8,r7;cmp.w r8,#{CHUNK:#x};it hi;movhi.w r8,#{CHUNK:#x};
        mov r0,r6;mov r1,r8;bl write;cbz r0,close;
        add r6,r6,r8;subs.w r7,r7,r8;bne chunk;
        subs r5,#1;bne region;
        {c('r0', data['footer'])}movs r1,#{len(footer())};bl write;cbz r0,close;
        add r0,sp,#52;movs r1,#{4 * len(STATUS)};{n(CACHE_CLEAN)}
        add r0,sp,#52;movs r1,#{4 * len(STATUS)};bl write;mov r9,r0;
        close:mov r0,sp;{n(CLOSE)}{c('r1', SUCCESS)}cmp r0,r1;it ne;movne.w r9,#0;
        out:mov r0,r9;add sp,#92;pop {{r4-r9,pc}};
        write:push {{r1,lr}};movs r2,#0;str r2,[sp,#56];mov r2,r1;mov r1,r0;ldr r0,[sp,#16];add r3,sp,#56;
        {n(FD_WRITE)}pop {{r1,lr}};cbnz r0,bad;ldr r2,[sp,#48];cmp r2,r1;bne bad;movs r0,#1;bx lr;
        bad:movs r0,#0;bx lr;'''
