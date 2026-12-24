# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Wonder Lantern Z30 contributors
# https://github.com/WonderLantern/wonder-lantern-z30
"""HDMI 10-bit page: OFF (stock) / output only / output and frames, and what came of it.

Rows 0..2 are the choice; it is not saved, so every power-on starts at OFF. "Output only"
sends the usual 8-bit frames over a 10-bit output; "frames" makes the frames 10-bit too, in
1080p movie mode (hdmi_10bit.py). Rows 3..5 only show what the camera did with it: the
display reports 10-bit support, the depth the HDMI output has now, and whether stock code
asked for 10-bit since the choice was made (live view in movie mode does) and made 10-bit
frames. OK on rows 3 and 4 reads them again; OK on row 5 writes the last frames to the card
(hdmi_10bit_dump.py) and shows Saved or Failed until the page is opened again.

A new choice is applied as the stock HDMI output resolution rows do it (0x104CFD44):
only with the output running, set the mode again (0x104554A6, which asks the stock
predicate for the depth), then redraw.

State after the 44-byte page object: +0 row (0 OFF, 1 output only, 2 frames), +4 unused (the
framework sets it to -1), +8 10-bit requests, +12 10-bit frames described (hdmi_10bit.py
counts both), +16 the last save (0 none, 1 failed, 2 written).

Text slots: the page borrows pool choice6 while it is open; the root label and value take
the two of the network priority page, so the two features exclude each other.
"""
import struct
from ...assembly import assemble, constant as c, invoke as n
from ..menu.slots import BLOCKS, shared_choice_multi
from ..menu.ui import list_top
from . import hdmi_10bit_dump as dump

PAGE_INDEX = 997               # 996 open gate
OFF, OUTPUT_ONLY, FRAMES = 0, 1, 2
SUPPORT, OUTPUT, REQUESTED = 3, 4, 5
LABELS = ('8-bit (stock)', '10-bit output only', '10-bit frames (1080p)', 'Display: 10-bit', 'HDMI output',
          'Requested (OK: save)')
TRANSLATIONS = {
    '8-bit (stock)': ('8-bit（原厂）', '8-bit（原廠）'),
    '10-bit output only': ('仅输出 10-bit', '僅輸出 10-bit'),
    '10-bit frames (1080p)': ('10-bit 画面（1080p）', '10-bit 畫面（1080p）'),
    'Display: 10-bit': ('外接设备支持 10-bit', '外接裝置支援 10-bit'),
    'HDMI output': ('当前 HDMI 输出', '目前 HDMI 輸出'),
    'Requested (OK: save)': ('已请求（按 OK 存帧）', '已請求（按 OK 存影格）'),
    'Yes': ('是', '是'), 'No': ('否', '否'),
    'Output only': ('仅输出', '僅輸出'), 'Output': ('仅输出', '僅輸出'), 'Frames': ('含画面', '含畫面'),
    'Saved': ('已保存', '已儲存'), 'Failed': ('失败', '失敗'),
}
TITLE = 'HDMI 10-bit'
VALUES = ('No', 'Yes', '--', '8-bit', '10-bit', 'Output', 'Frames', 'Failed', 'Saved')      # the column fits six letters
NO, YES, NONE, BITS_8, BITS_10, SENT, FRAMED, FAILED, SAVED = range(len(VALUES))
CURRENT = ('OFF', 'Output only', '10-bit')       # the root row's value for each choice
ROWS = len(LABELS)
TITLE_SLOT, LABEL_SLOT, MARK_SLOT = shared_choice_multi('hdmi10')
ROOT_SLOT, CURRENT_SLOT = BLOCKS['netpr_root'][0], BLOCKS['netpr_value'][0]
STATE_BYTES = 20
REQUESTS, FRAMES_BUILT, SAVE = 8, 12, 16   # state words: 10-bit requests, 10-bit frames since the choice, last save

HDMI_CONNECTED = 0x1045B5DC    # () -> 1 while a display is connected (key 0x3500)
DISPLAY_DEPTHS = 0x1045542A    # (mode, out[4]) -> 1; out[1]: the display takes 10-bit
OUTPUT_READY = 0x10453E2A      # () -> not 0: the HDMI output runs (gate of the stock rows)
APPLY_MODE = 0x104554A6        # (1, 0): set resolution and depth again, menu on screen
REDRAW, REDRAW_CHECK = 0x10453FAC, 0x10453AC3
OUTPUT_STATE = 0xC18200B8      # +0x38 mode, +0x3C depth (1: 10-bit) last sent to the driver
SIZES = dict(hdmi10_get=48, hdmi10_value=256, hdmi10_labels=128, hdmi10_page_labels=288, hdmi10_open=160,
             hdmi10_apply=96, hdmi10_save=dump.SIZE, hdmi10_action=288)


def prepare(plan, f, resources, allocation_size):
    for name, size in SIZES.items():
        f[name] = plan.alloc(bytes(size))
    page_offset, state_offset = allocation_size, allocation_size + 44
    text = lambda english: resources.alloc(english, TRANSLATIONS.get(english))
    title, empty, mark = text(TITLE), text(''), text('*')
    labels = plan.alloc(struct.pack(f'<{ROWS}I', *map(text, LABELS)))
    values = plan.alloc(struct.pack(f'<{len(VALUES)}I', *map(text, VALUES)))
    current = plan.alloc(struct.pack(f'<{len(CURRENT)}I', *map(text, CURRENT)))
    call = lambda name: n(f[name])
    put = lambda slot: f"{c('r1',slot)}movs r2,#0;{call('text')}"
    # r4: the row chosen, OFF without state.
    choice = f"{call('hdmi10_get')}movs r4,#{OFF};cbz r0,ready;ldr r4,[r0];cmp r4,#{FRAMES};it hi;movhi r4,#{OFF};ready:"
    codes = {}
    codes['hdmi10_get'] = f'''push {{r4,lr}};{call('get')}cbz r0,done;
        {c('r1',state_offset)}add r0,r0,r1;done:pop {{r4,pc}};'''
    # r0 row 3..5 -> r0 its text. The support and output rows mean nothing without a display.
    codes['hdmi10_value'] = f'''push {{r4,r5,lr}};sub sp,#20;mov r4,r0;movs r5,#{NONE};
        cmp r4,#{REQUESTED};bne hdmi;
        {call('hdmi10_get')}cmp r0,#0;beq out;ldr r1,[r0,#{SAVE}];subs r1,#1;cmp r1,#1;bhi asked;adds r5,r1,#{FAILED};b out;
        asked:movs r5,#{NO};ldr r1,[r0,#{REQUESTS}];cmp r1,#0;beq out;
        ldr r1,[r0,#{FRAMES_BUILT}];cmp r1,#0;ite eq;moveq r5,#{SENT};movne r5,#{FRAMED};b out;
        hdmi:{n(HDMI_CONNECTED)}cmp r0,#0;beq out;{c('r0',OUTPUT_STATE)}
        cmp r4,#{OUTPUT};bne support;
        ldr r0,[r0,#0x3c];cmp r0,#1;ite eq;moveq r5,#{BITS_10};movne r5,#{BITS_8};b out;
        support:ldr r0,[r0,#0x38];mov r1,sp;movs r2,#0;movs r3,#0;{n(DISPLAY_DEPTHS)}
        cbz r0,out;ldr r0,[sp,#4];cmp r0,#1;ite eq;moveq r5,#{YES};movne r5,#{NO};
        out:{c('r0',values)}ldr r0,[r0,r5,lsl #2];add sp,#20;pop {{r4,r5,pc}};'''
    # Every extension page draw: only the root label and value.
    codes['hdmi10_labels'] = f'''push {{r4,lr}};
        {c('r0',title)}{put(ROOT_SLOT)}
        {choice}{c('r0',current)}ldr r0,[r0,r4,lsl #2];{put(CURRENT_SLOT)}
        movs r0,#0;pop {{r4,pc}};'''
    codes['hdmi10_page_labels'] = f'''push {{r4-r6,lr}};
        {c('r0',title)}{put(TITLE_SLOT)}{call('hdmi10_labels')}
        {choice}movs r5,#0;
        loop:{c('r0',labels)}ldr r0,[r0,r5,lsl #2];{c('r1',LABEL_SLOT)}add r1,r1,r5;movs r2,#0;{call('text')}
        cmp r5,#{FRAMES};bhi status;
        {c('r0',empty)}cmp r5,r4;bne show;{c('r0',mark)}b show;
        status:mov r0,r5;{call('hdmi10_value')}
        show:{c('r1',MARK_SLOT)}add r1,r1,r5;movs r2,#0;{call('text')}
        adds r5,#1;cmp r5,#{ROWS};bne loop;
        movs r0,#0;pop {{r4-r6,pc}};'''
    codes['hdmi10_open'] = f'''push {{r4,lr}};{call('ensure')}cmp r0,#0;beq done;{list_top(page_offset)}
        {call('hdmi10_get')}movs r1,#0;str r1,[r0,#{SAVE}];
        {call('hdmi10_page_labels')}movs r0,#2;{c('r1',PAGE_INDEX)}{n(0x1045F732)}
        {call('get')}{c('r1',page_offset)}add r0,r0,r1;
        HDMI10_IDS;ldr r1,[r1];{n(0x1045D54C)}
        done:movs r0,#0;pop {{r4,pc}};'''
    codes['hdmi10_apply'] = f'''push {{r4,lr}};{n(OUTPUT_READY)}cbz r0,done;
        movs r1,#0;movs r0,#1;{n(APPLY_MODE)}
        {c('r0',REDRAW_CHECK)}movs r1,#3;movs r2,#7;{n(REDRAW)}
        done:pop {{r4,pc}};'''
    codes['hdmi10_action'] = f'''push {{r4-r6,lr}};mov r4,r0;
        ldrh r5,[r4,#22];ldrh r0,[r4,#24];add r5,r5,r0;cmp r5,#{ROWS - 1};bhi done;
        cmp r5,#{REQUESTED};bne choose;
        {call('hdmi10_get')}cmp r0,#0;beq done;mov r6,r0;{call('hdmi10_save')}adds r0,#1;str r0,[r6,#{SAVE}];b show;
        choose:cmp r5,#{FRAMES};bhi show;
        {call('hdmi10_get')}cmp r0,#0;beq done;
        ldr r1,[r0];cmp r1,r5;beq show;str r5,[r0];movs r1,#0;str r1,[r0,#{REQUESTS}];str r1,[r0,#{FRAMES_BUILT}];str r1,[r0,#{SAVE}];dmb ish;{call('hdmi10_apply')}
        show:{call('hdmi10_page_labels')}movs r0,#2;{c('r1',PAGE_INDEX)}{n(0x1045F732)}
        mov r0,r4;HDMI10_IDS;ldr r1,[r1,r5,lsl #2];{n(0x1045D54C)}
        done:movs r0,#0;pop {{r4-r6,pc}};'''
    codes['hdmi10_save'] = dump.source(f['hdmi10_get'], dump.prepare(plan))
    plan.hdmi10_get = f['hdmi10_get']
    return dict(page_offset=page_offset, state_offset=state_offset,
                allocation_size=state_offset + STATE_BYTES, codes=codes)


def finish(plan, f, extension, identifiers):
    ids = c('r1', plan.alloc(struct.pack(f'<{ROWS}I', *identifiers)))
    for name, source in extension['codes'].items():
        plan.put(f[name], assemble(source.replace('HDMI10_IDS;', ids), f[name], SIZES[name]))
    plan.features['hdmi_10bit_control'] = dict(
        default=LABELS[OFF], page_index=PAGE_INDEX, page_offset=extension['page_offset'],
        state_offset=extension['state_offset'], settings_file=None, rows=list(LABELS), values=list(VALUES),
        text_slots=dict(title=TITLE_SLOT, root=ROOT_SLOT, labels=LABEL_SLOT, marks=MARK_SLOT, current=CURRENT_SLOT),
        functions={k: hex(f[k] | 1) for k in SIZES}, camera_verified=False)
