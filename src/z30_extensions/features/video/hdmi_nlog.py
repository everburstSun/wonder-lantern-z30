# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Wonder Lantern Z30 contributors
# https://github.com/WonderLantern/wonder-lantern-z30
"""Experimental: N-Log on the 10-bit HDMI output, as on the Z6 (docs/hdmi-nlog.md).

Setup menu -> HDMI -> Advanced -> N-Log setting: On / Off. Needs hdmi-10bit, which gives the
10-bit frames. Z30 C1.20 still has most of the Z6's N-Log: the setting (Z6 key 0x116E, Z30
0x146E: 1 is on), the value in effect (0x1888: the setting while HDMI is at 10-bit, else 0),
the N-Log field of the live-view control block (+0x46E), exposure and noise reduction for it,
live-view mode 0x14 (1080p N-Log at 10-bit), and the generators of the colour matrix and the
curve. Two things are missing for the picture, and both are in this module:
  - the menu row, hidden as Output data depth is (hdmi_10bit_ui.py). It is shown with the Z6
    texts and is grey while the depth is 8 bit, as on the Z6. The camera's own check for that
    names a list of conditions the Z30 does not have, so it never answered;
  - the number that selects the curve. Two stock functions put together the parameters of each
    frame's picture settings (0x100B5C30 and 0x100B5E82; Z6 0x100C1888 and 0x100C1AA0). The Z6
    stores 1 in one byte when the frame is a video one with N-Log; the Z30 always stores 0,
    the picture of the Picture Control. Two hooks store what the Z6 does. 1 gives the same main
    curve as on the Z6, the published N-Log one (the stock generators run offline).

N-Log follows the frames, not the HDMI signal: hdmi-10bit keeps 4K, 120p / 100p and magnified
frames at 8-bit, and there the picture stays a normal one. A third hook, right behind the one
of hdmi_10bit.py that decides this, sets the N-Log field from the choice for 10-bit frames and
clears it for the others.

Auto ISO: N-Log starts at ISO 800, which is base ISO 100 and 3 stops for the highlights (stock
takes the 3 stops off again before the exposure goes to the sensor side). The Z30 kept this for
manual ISO and for the program lines, but 0x100D1400, the one source of the lowest and highest
ISO of the automatic exposure, always says ISO 100. A fourth hook gives the limits of the Z6
(0x10094C2E, 0x10094838) for frames with N-Log: at least 800, and a highest one of at least 1600.

The choice is kept as the depth is: in the menu state block and in Z30/WL.CFG. The camera's own
setting stays off, and code that reads it gets the choice from a hook on the settings read.

Stock rules that come back with the setting, as on the Z6: the record button shows "Cannot record
videos while N-Log is set." and nothing goes to the card (with External recording control on, the
button then starts and stops the HDMI recorder only), and manual ISO is 800 to 51200. View assist
(row 0x1FBE, key 0x146F) stays hidden: the Z6 applies it in its display driver (0x1023D228) and the Z30 driver drops the
flag (0x102395D6). HLG (key 0x14A4) has no row: its live-view modes 0x18, 0x1A and 0x1B are not in
the lists of 10-bit modes of the later stages (0x1009962C, 0x1009A3C6).
"""
import struct

from ...assembly import assemble, constant as c, invoke as n, jump
from ..research.nlog_trial import GETTER, GETTER_STOCK, OUR_JUMP_PREFIX, _take_over_getter
from . import hdmi_10bit as h10
from . import hdmi_10bit_ui as ui

KEY, OFF, ON = 0x146E, 0, 1
STATE_BYTES = 4                # state word: OFF / ON
TAG = 0x314C4E57               # 'WNL1' in Z30/WL.CFG: the choice, three zero words
READ_SETTING = 0x10465984      # (key) -> value

# Menu: the row on the Advanced page and the page behind it (metadata as in hdmi_10bit_ui.py).
OPTIONS, OPTIONS_LAYOUT, OPTIONS_CONTROLS = 0xC1875B18, 0x113D7804, 0x113DE4AC
ROW, ROW_ID, OPTION_IDS = 3, 0x1FBB, (0x1FBC, 0x1FBD)
FOUR_ROWS, NO_TEXT = 0x11471804, 0xFFFF
HIDE_ROW = 0x104CFF3E
# What the page does on a key or touch: a table for each row, {event, function, function, page to open}
# until event 0x31E. Only rows with a help text have the help event, and the Z6 has no help here.
ROW_EVENTS, EVENT_BYTES = 0x114158D8, 16
EVENTS, LAST_EVENT = 18, struct.pack('<4I', 0x31E, 0, 0, 0x3BB)
HELP_EVENT = struct.pack('<4I', 0x280, 0x1045FAF5, 0x1045FB87, 6)
ENABLED = 0x104CFF74           # () -> 1: the row can be used; asks for condition list 0xCF of 0..0xCE
ENABLED_STOCK = bytes.fromhex('0146' 'cf20' '10b5' 'eaf79ffe')
CHOOSE_ON, CHOOSE_OFF = 0x104D044A, 0x104D0454            # handlers: movs r1; movw r0,#KEY; b.w SET_SETTING
CHOOSE_ON_STOCK = bytes.fromhex('0121' '41f26e40' '95f79eba')
CHOOSE_OFF_STOCK = bytes.fromhex('0021' '41f26e40' '95f799ba')

# The live-view control block and the frame's copy of it.
FRAME_NLOG = 0x46E
FRAME_MOVIE = 0x2AA5           # 1: a video frame (Z6 +0x29D9)
GUARD_SITE, GUARD_RESUME = h10.GUARD_RESUME, 0x10191CB2   # straight after the depth guard; r2 and r3 stay in use
GUARD_STOCK = bytes.fromhex('94f8413084f85d1084f85e00')    # ldrb.w r3,[r4,#0x41]; strb.w r1,[r4,#0x5d]; r0,#0x5e
FRAME_POINTER = 0x144          # of the picture-settings context, r5 in both functions
# Two assemblers of picture parameters. r4 points into the structure; the N-Log byte is at base+0x57 / +0x7B.
FIRST_SITE, FIRST_RESUME = 0x100B5D12, 0x100B5D1E
FIRST_STOCK = bytes.fromhex('2073' '4c3c' 'd5f84401' '00f50050')    # strb r0,[r4,#0xc]; subs r4,#0x4c; r0 = frame+0x2000
SECOND_SITE, SECOND_RESUME = 0x100B6010, 0x100B601C
SECOND_STOCK = bytes.fromhex('84f80480' 'd5f84401' '90f8ac00')       # strb.w r8,[r4,#4]; r0 = frame's +0xAC byte
# The ISO limits of the automatic exposure: (exposure context, out {highest, lowest}), 0xC0 for each stop, ISO 100 is 0x3C0.
ISO_LIMITS, ISO_LIMITS_RESUME = 0x100D1400, 0x100D140A
ISO_LIMITS_STOCK = bytes.fromhex('2de9ff41' '0c46' '0168' '0746')    # push.w {r0-r8,lr}; r4 = out; r1 = [r0]; r7 = r0
EXPOSURE_FRAME = 0x98          # of [context]: the frame's control block
FRAME_AUTO_ISO = 0x2A8C        # 1: auto ISO; used in mode M
FRAME_MODE, MODE_M = 0x2A8E, 0x20
ISO_800, ISO_1600 = 0x600, 0x6C0
STOCK = {
    0x104CFF30: '41f6bb71',                       # ROW_ID, then HIDE_ROW
    0x104CFF8C: 'fff7f2ff',                       # the page greys the row by ENABLED
    0x104D0068: '41f26e40',                       # its value icon
    0x104D0410: '41f26e40',                       # focus on the option page
    0x100B5D0A: '84f80b80',                       # the zero the first hook replaces
    0x101918B2: '95f80002' '84f8c203',            # +0xAC+0x3C2: the field, from the value in effect
    0x10152344: '94f86e04' '0128' '3bd0',         # 1080p with HDMI and N-Log: mode 0x14
    0x101523C4: '1420' '10bd',
    0x1009A422: '1428' '2dd0',                    # mode 0x14 is a 10-bit one for the HDMI stage
    0x100996AC: '1428' '10d0',                    # and for the depth of the picture settings
    0x100D140A: '40f2c030' '40f68028' 'd1f89860' '6060',    # the lowest ISO is always 100
    0x100D1564: 'c0fdffff',                       # the program lines already move by 3 stops for N-Log
}

NAME, OPTION_ON, OPTION_OFF, HELP = range(4)
TEXTS = (                      # as hdmi_10bit_ui.TEXTS; the first three are the Z6 texts
    (0x3ED, 'N-Log setting', 'N-Log设定', 'N-Log 設定'),
    (0x3EF, 'On (cannot record to card)', '打开(无法录制到存储卡)', '開啟(無法記錄至記憶卡)'),
    (0x3EF, 'Off', '关闭', '關閉'),
    (0x0CE, 'N-Log setting:\n'
            'Available when [Output data depth]\nis [10 bit]. Used in 1080p video\nmode (not 120p/100p) while the HDMI\n'
            'device also supports 10 bit. Videos\ncannot be recorded to the memory\ncard and photos cannot be taken.\n'
            'Saved on the memory card.',
            'N-Log设定：\n'
            '当[输出数据深度]为[10位]时可用。\nHDMI设备也支持10位时，用于1080p\n视频模式(120p/100p除外)。\n'
            '此时无法将视频录制到存储卡，\n也无法拍摄照片。\n此设定保存在存储卡中。',
            'N-Log 設定：\n'
            '當[輸出數據深度]為[10 bit]時可用。\nHDMI裝置也支援10 bit時，用於\n1080p影片模式(120p/100p除外)。\n'
            '此時無法將影片記錄至記憶卡，\n也無法拍攝照片。\n此設定儲存於記憶卡中。'),
)
SIZES = dict(on=48, restore=96, choose=128, option=112, enabled=48, hook=h10.HOOK_SIZE, guard=80, first=80, second=80, iso=96)


def on_source(f, offset):
    """() -> 1 when N-Log is chosen. Any task, also inside a settings read."""
    return f'''push {{r4,lr}};{n(f['get'])}cbz r0,no;{c('r1', offset)}ldr r0,[r0,r1];cmp r0,#{ON};bne no;
        movs r0,#1;pop {{r4,pc}};no:movs r0,#0;pop {{r4,pc}};'''


def enabled_source():
    return f'''push {{r4,lr}};movw r0,#{ui.DEPTH_KEY};{n(READ_SETTING)}cbz r0,yes;movs r0,#0;pop {{r4,pc}};
        yes:movs r0,#1;pop {{r4,pc}};'''


def option_source(choose, unsaved):
    """Both option handlers: Off enters at +0, On at +4. The popup leaves as the one of the depth does."""
    return f'''movs r0,#{OFF};b go;movs r0,#{ON};
        go:push {{r4,lr}};{n(choose)}cbz r0,failed;pop {{r4,pc}};
        failed:sub sp,#8;{c('r0', ui.POPUP_READY)}str r0,[sp];{c('r2', unsaved)}
        movw r1,#{ui.POPUP_ID};movs r3,#1;movs r0,#1;{n(ui.POPUP)}
        add sp,#8;ldr.w pc,={ui.POPUP_SHOWN | 1};'''


def guard_source(on):
    """r4: the control block, its frame depth settled. r2 and r3 are used after this."""
    return f'''ldrb.w r3,[r4,#0x41];strb.w r1,[r4,#0x5d];strb.w r0,[r4,#0x5e];push {{r2,r3}};
        movs r0,#0;ldrb.w r1,[r4,#{h10.FRAME_DEPTH}];cbnz r1,put;{n(on)}
        put:strb.w r0,[r4,#{FRAME_NLOG}];pop {{r2,r3}};ldr.w pc,={GUARD_RESUME | 1};'''


def number_source():
    """r5 the context -> r0 the frame, r1 the number as the Z6 has it: 1 for a video frame with N-Log."""
    return f'''ldr.w r0,[r5,#{FRAME_POINTER}];movs r1,#0;
        movw r2,#{FRAME_MOVIE};ldrb r2,[r0,r2];cmp r2,#1;bne have;
        ldrb.w r2,[r0,#{FRAME_NLOG}];cmp r2,#1;bne have;movs r1,#1;have:'''


def first_source():
    return f'''strb r0,[r4,#0xc];{number_source()}strb r1,[r4,#0xb];
        subs r4,#0x4c;add.w r0,r0,#0x2000;ldr.w pc,={FIRST_RESUME | 1};'''


def second_source():
    return f'''{number_source()}strb r1,[r4,#4];ldrb.w r0,[r0,#0xac];ldr.w pc,={SECOND_RESUME | 1};'''


def iso_source():
    """In place of ISO_LIMITS: the stock function first, then the Z6 limits for a video frame with N-Log.

    The highest ISO is raised for auto ISO only: with manual ISO it is the ISO that was set."""
    return f'''push {{r4,r5,r6,lr}};mov r4,r0;mov r5,r1;bl stock;
        ldr r0,[r4];ldr.w r0,[r0,#{EXPOSURE_FRAME}];movw r1,#{FRAME_MOVIE};ldrb r1,[r0,r1];cmp r1,#1;bne done;
        ldrb.w r1,[r0,#{FRAME_NLOG}];cmp r1,#1;bne done;movw r1,#{ISO_800};str r1,[r5,#4];
        movw r1,#{FRAME_MODE};ldrb r1,[r0,r1];cmp r1,#{MODE_M};bne auto;
        movw r1,#{FRAME_AUTO_ISO};ldrb r1,[r0,r1];cmp r1,#1;bne done;
        auto:movw r1,#{ISO_1600};ldr r0,[r5];cmp r0,r1;bge done;str r1,[r5];
        done:pop {{r4,r5,r6,pc}};
        stock:push.w {{r0,r1,r2,r3,r4,r5,r6,r7,r8,lr}};mov r4,r1;ldr r1,[r0];mov r7,r0;ldr.w pc,={ISO_LIMITS_RESUME | 1};'''


def menu_rows(first):
    """(offset in the page's controls, new, stock) for hdmi_10bit_ui.add_menu, and the row geometry."""
    word = lambda value: struct.pack('<I', value)
    at = ROW * ui.CONTROL_BYTES
    return ((at, word(first + NAME), word(ui.PLACEHOLDER)), (at + 4, word(first + HELP), word(NO_TEXT)),
            (at + 8, word(ui.HDMI), word(NO_TEXT))), FOUR_ROWS


def prepare_state(plan, f, offset):
    """Framework hook, after the one of hdmi_10bit_ui.py: the state word and what reads it from the card."""
    functions = dict(on=ui.place(plan, on_source(f, offset), SIZES['on']),
                     restore=ui.place(plan, ui.restore_source(f, offset, TAG, ON, ON), SIZES['restore']),
                     choose=ui.place(plan, ui.choose_source(f, offset, TAG, KEY, OFF), SIZES['choose']))
    plan.hdmi_nlog = dict(functions=functions, texts=TEXTS, rows=menu_rows)
    plan.features['hdmi_nlog_menu'] = dict(
        state_offset=offset, settings_file='Z30/WL.CFG', magic=hex(TAG), default='off',
        functions={k: hex(v | 1) for k, v in functions.items()})
    return dict(key='hdmi_nlog', offset=offset, allocation_size=offset + STATE_BYTES,
                restore=(functions['restore'],), functions=functions)


def add_menu(plan):
    im = plan.image
    row = ui.ADVANCED_CONTROLS + ROW * ui.CONTROL_BYTES
    if (im.words(row, 3), im.words(row + 24, 1)[0]) != ((ui.PLACEHOLDER, NO_TEXT, NO_TEXT), ROW_ID):
        raise ValueError('hdmi-nlog: unexpected stock HDMI Advanced page')
    if im.words(OPTIONS + 8, 2) != (OPTIONS_LAYOUT, OPTIONS_CONTROLS) or any(
            (im.words(at, 1)[0], im.words(at + 24, 1)[0]) != (ui.PLACEHOLDER, ident)
            for at, ident in zip((OPTIONS_CONTROLS, OPTIONS_CONTROLS + ui.CONTROL_BYTES), OPTION_IDS)):
        raise ValueError('hdmi-nlog: unexpected stock N-Log page')
    if im.words(FOUR_ROWS, 1)[0] != 4:
        raise ValueError('hdmi-nlog: unexpected stock geometry for four rows')
    word = lambda value: struct.pack('<I', value)
    depth = plan.features['hdmi_10bit_menu']
    first = int(depth['texts'][-1], 16) + 1
    placeholder = word(ui.PLACEHOLDER)
    table = im.words(ROW_EVENTS + 4 * ROW, 1)[0]
    events = im.read(table, EVENTS * EVENT_BYTES)
    of_depth = im.read(im.words(ROW_EVENTS + 4 * ui.ROW, 1)[0], (EVENTS + 1) * EVENT_BYTES)
    if (im.words(ui.ADVANCED + 16, 1)[0], events[-EVENT_BYTES:]) != (ROW_EVENTS, LAST_EVENT) or (
            of_depth[-2 * EVENT_BYTES:] != HELP_EVENT + LAST_EVENT):
        raise ValueError('hdmi-nlog: unexpected stock events of the rows')
    # The page gets its own list of these tables: card builds cannot write where the stock list is.
    tables = plan.copy_table(ROW_EVENTS, 5 * 4, (
        (4 * ROW, word(plan.alloc(events[:-EVENT_BYTES] + HELP_EVENT + LAST_EVENT)), word(table)),))
    plan.edit(ui.ADVANCED + 16, word(tables), 'hdmi-nlog: the row opens its help', word(ROW_EVENTS))
    options = plan.copy_table(OPTIONS_CONTROLS, 2 * ui.CONTROL_BYTES, (
        (0, word(first + OPTION_ON), placeholder), (ui.CONTROL_BYTES, word(first + OPTION_OFF), placeholder)))
    layout = plan.copy_table(OPTIONS_LAYOUT, ui.LAYOUT_BYTES, ((32, word(first + NAME), placeholder),))
    plan.edit(OPTIONS + 8, word(layout), 'hdmi-nlog: title of the option page', word(OPTIONS_LAYOUT))
    plan.edit(OPTIONS + 12, word(options), 'hdmi-nlog: texts of the options', word(OPTIONS_CONTROLS))
    plan.edit(HIDE_ROW, ui.SHOW, 'hdmi-nlog: show N-Log setting', ui.HIDE)
    enabled = ui.place(plan, enabled_source(), SIZES['enabled'])
    plan.edit(ENABLED, jump(ENABLED, enabled, len(ENABLED_STOCK)), 'hdmi-nlog: grey at 8 bit', ENABLED_STOCK)
    unsaved = int(depth['popups'][1], 16)
    option = ui.place(plan, option_source(plan.hdmi_nlog['functions']['choose'], unsaved), SIZES['option'])
    for site, entry, stock in ((CHOOSE_OFF, option, CHOOSE_OFF_STOCK), (CHOOSE_ON, option + 4, CHOOSE_ON_STOCK)):
        plan.edit(site, jump(site, entry, len(stock)), 'hdmi-nlog: keep the choice in the extension', stock)
    plan.features['hdmi_nlog_menu'].update(
        path='HDMI > Advanced > N-Log setting', texts=[hex(first + i) for i in range(len(TEXTS))],
        option=hex(option | 1), enabled=hex(enabled | 1), camera_verified=False)


def add(plan):
    """After hdmi_10bit.add: its hook on the settings read is kept."""
    if not getattr(plan, 'hdmi_nlog', None) or 'hdmi_10bit' not in plan.features:
        raise ValueError('hdmi-nlog needs hdmi-10bit')
    im = plan.image
    for address, code in STOCK.items():
        if im.read(address, len(code) // 2) != bytes.fromhex(code):
            raise ValueError(f'hdmi-nlog: unexpected stock code at {address:#x}')
    on = plan.hdmi_nlog['functions']['on']
    previous = _take_over_getter(plan)
    hook = ui.place(plan, h10.hook_source(on, previous, KEY, ON), SIZES['hook'])
    plan.edit(GETTER, OUR_JUMP_PREFIX + struct.pack('<I', hook | 1),
              f'hdmi-nlog: read {KEY:#06x} as chosen in the menu', GETTER_STOCK)
    placed = {}
    for name, site, source, stock, what in (
            ('guard', GUARD_SITE, guard_source(on), GUARD_STOCK, 'N-Log for 10-bit frames only'),
            ('first', FIRST_SITE, first_source(), FIRST_STOCK, 'curve of the picture settings, first function'),
            ('second', SECOND_SITE, second_source(), SECOND_STOCK, 'curve of the picture settings, second function'),
            ('iso', ISO_LIMITS, iso_source(), ISO_LIMITS_STOCK, 'lowest auto ISO 800')):
        placed[name] = ui.place(plan, source, SIZES[name])
        plan.edit(site, jump(site, placed[name], len(stock)), 'hdmi-nlog: ' + what, stock)
    add_menu(plan)
    plan.features['hdmi_nlog'] = dict(
        key=hex(KEY), hook=hex(hook | 1), chained=hex(previous | 1), default='off (stock)',
        **{name + '_hook': hex(at | 1) for name, at in placed.items()},
        stored_setting_stays_off=True, camera_verified=False)
