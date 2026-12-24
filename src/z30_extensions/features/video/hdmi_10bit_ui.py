# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Wonder Lantern Z30 contributors
# https://github.com/WonderLantern/wonder-lantern-z30
"""Setup menu -> HDMI -> Advanced -> Output data depth: 8 bit / 10 bit, as on the Z6.

Z30 C1.20 still has the Z6 row: the Advanced page lists it with its value icons, the page
behind it has both options, their handlers and the "?" help. When the page opens, stock hides
the row (with N-Log and View assist, which stay hidden) and every text of it is "Disable". So:
  - the row is shown, and the page uses the stock geometry for three rows, which nothing else
    uses, instead of the one for two;
  - copies of the two control lists and of the option page's layout name our own texts
    (menu/texts.py);
  - the two option handlers differ from stock (and from the Z6, whose code is the same) only
    in where they keep the choice; the popup after 10 bit is the stock one with our text.

The choice is never written to the camera's own setting, key 0x146D: stock C1.20 has the
fault described in hdmi_10bit.py and no row to go back to 8 bit. It is kept in the menu state
block and in Z30/WL.CFG, and either choice writes 8 bit to the stored setting. Stock code that
reads the setting (value icon, focus on the option page, the HDMI code) gets the choice from
the hook in hdmi_10bit.py.

State word: 0 8 bit, 1 10 bit, 2 10 bit read from the card, not used yet. The card is read
about three seconds after power-on. If the camera is by then showing video on a connected
HDMI display, live view has started at 8 bit and would change the frames alone; 10 bit
then waits until live view stops (menu, playback), the display is disconnected or the camera
leaves movie mode.
"""
import struct

from ...assembly import assemble, constant as c, invoke as n, jump
from ..menu import texts

EIGHT, TEN, WAITING = 0, 1, 2
STATE_BYTES = 4
TAG = 0x31444857               # 'WHD1' in Z30/WL.CFG: the choice, three zero words
DEPTH_KEY, STORED_8BIT = 0x146D, 1

MOVIE_LIVE_VIEW = 0x1045B2CA   # () -> 1: movie mode and the live-view service runs
HDMI_CONNECTED = 0x1045B5DC    # () -> 1 while a display is connected (key 0x3500)
SET_SETTING = 0x10465990       # (key, value)
MS_CLOCK, LOAD_AFTER_MS = 0xC18EB098, 3000
UI_SERVICE_PHASE = 0xC181F6FC

# The Advanced page and the page of the row: RAM metadata (flags, geometry, layout, controls,
# events, rows). A control is 28 bytes (+0 label, +4 help, +8 help title, +24 ID), a layout entry 32.
ADVANCED, OPTIONS = 0xC1875AB8, 0xC1875B00
ADVANCED_CONTROLS, OPTIONS_CONTROLS, OPTIONS_LAYOUT = 0x113DE35C, 0x113DE474, 0x113D7784
CONTROL_BYTES, LAYOUT_BYTES = 28, 4 * 32          # the layout's last entry ends it
ROW, ROW_ID, OPTION_IDS = 2, 0x1FB8, (0x1FB9, 0x1FBA)
PLACEHOLDER, HDMI = 0x40B, 0x255                  # stock texts: "Disable", "HDMI"
GEOMETRY_LITERAL, TWO_ROWS, THREE_ROWS = 0x104D0250, 0x114717E4, 0x114717F4
HIDE_ROW, HIDE, SHOW = 0x104CFF2A, bytes.fromhex('0122'), bytes.fromhex('0022')      # movs r2,#1 / #0
CHOOSE_8, CHOOSE_10 = 0x104D03B8, 0x104D03CE      # handlers of the two options
CHOOSE_8_STOCK = bytes.fromhex('0121' '41f26d40' '10b5')              # movs r1,#1; movw r0,#0x146d; push {r4,lr}
CHOOSE_10_STOCK = bytes.fromhex('0021' '41f26d40' '10b5' '95f7dbfa')  # movs r1,#0; the same; bl SET_SETTING
AFTER_CHOICE = 0x1042AAC0      # (2): the depth decides which screens stay on
POPUP, POPUP_ID, POPUP_READY = 0x1051A626, 0x116, 0x10453AFD
POPUP_SHOWN = 0x104D03E8       # stock goes on here: draw, wait for a key or ten seconds, close
STOCK = {
    0x104CFF18: 'cd48',                                         # the page takes the geometry of the literal
    0x104CFF1C: '41f6b871',                                     # ROW_ID, then HIDE_ROW
    0x1051A966: '08b56f49012300916c49703101eb401201461846fff754fe',   # how stock calls the popup
    POPUP_SHOWN: 'ff48',
    MOVIE_LIVE_VIEW: '10b50024fff7d6ff30b141f68c000af054fb012800d10124',
    HDMI_CONNECTED: '43f2005010b50af0cff9012800d0',
}

NAME, OPTION_8, OPTION_10, HELP, NOTICE, UNSAVED = range(6)
LIMITS = '·3840x2160; 30p/25p/24p\n·1920x1080; 120p/100p\n·1920x1080; 30p x4, 25p x4,\n  24p x5 '
TEXTS = (                      # (stock text to look like, English, Simplified, Traditional)
    (0x3ED, 'Output data depth', '输出数据深度', '輸出數據深度'),
    (0x3EF, ' 8 bit', ' 8位', ' 8 bit'),
    (0x3EF, '10 bit', '10位', '10 bit'),
    (0x0CE, 'Output data depth:\n'
            'With [10 bit] and a 10-bit HDMI\ndevice, videos cannot be recorded at\n'
            + LIMITS + '(slow-motion)\n'
            'and photos cannot be taken in\n1080p video mode. Saved on the\nmemory card.',
            '输出数据深度：\n'
            '选择[10位]且HDMI设备也支持10位\n时，无法拍摄以下规格的视频：\n'
            + LIMITS + '(慢动作)\n'
            '1080p视频模式下也无法拍摄照片。\n此设定保存在存储卡中。',
            '輸出數據深度：\n'
            '選擇[10 bit]且HDMI裝置也支援\n10 bit時，無法以下列設定拍攝影片：\n'
            + LIMITS + '(慢速)\n'
            '1080p影片模式下也無法拍攝照片。\n此設定儲存於記憶卡中。'),
    (0x67C, 'HDMI output set to [10 bit].\nWith a 10-bit device, videos\ncannot be recorded at some\n'
            '[Frame size/frame rate]\nsettings. (See Help.)',
            'HDMI输出已设为[10位]。\nHDMI设备也支持10位时，\n部分[画面尺寸/帧频]设定\n无法拍摄视频。\n(详情请参阅“帮助”)',
            'HDMI輸出已設為[10 bit]。\nHDMI裝置也支援10 bit時，\n部分[畫面大小/每秒幅數]\n設定無法拍攝影片。\n(詳情請參閱說明)'),
    (0x67C, 'The setting was not saved and\nwill be lost at power-off.\nCheck the memory card.',
            '设定未能保存，\n关机后将失效。\n请检查存储卡。', '設定未能儲存，\n關機後將失效。\n請檢查記憶卡。'),
)
SIZES = dict(on=112, restore=96, choose=128, option=128, load=80)


def on_source(f, offset):
    """() -> 1 while 10 bit is in use. Any task, also inside a settings read (reads take no lock)."""
    return f'''push {{r4,lr}};{n(f['get'])}cbz r0,no;{c('r1', offset)}add r4,r0,r1;
        ldr r0,[r4];cmp r0,#{TEN};beq yes;cmp r0,#{WAITING};bne no;
        {n(MOVIE_LIVE_VIEW)}cbz r0,start;{n(HDMI_CONNECTED)}cbnz r0,no;
        start:mov r0,r4;movs r1,#{WAITING};movs r2,#{TEN};{n(f['cas'])}ldr r0,[r4];cmp r0,#{TEN};bne no;
        yes:movs r0,#1;pop {{r4,pc}};no:movs r0,#0;pop {{r4,pc}};'''


def restore_source(f, offset, tag=TAG, chosen=TEN, state=WAITING):
    """Called when the state block is made (zeroed, so 8 bit)."""
    return f'''push {{r4,lr}};sub sp,#16;{n(f['get'])}cbz r0,done;{c('r1', offset)}add r4,r0,r1;
        {c('r0', tag)}mov r1,sp;{n(f['cfg_read'])}cmp r0,#1;bne done;
        ldr r0,[sp];cmp r0,#{chosen};bne done;movs r0,#{state};str r0,[r4];
        done:movs r0,#0;add sp,#16;pop {{r4,pc}};'''


def choose_source(f, offset, tag=TAG, key=DEPTH_KEY, stored=STORED_8BIT):
    """(EIGHT / TEN) -> 1 when it is saved as well. The camera's own setting gets the stock value."""
    return f'''push {{r4,r5,lr}};sub sp,#20;mov r4,r0;{n(f['ensure'])}cbz r0,out;
        {c('r1', offset)}str r4,[r0,r1];dmb ish;
        str r4,[sp];movs r1,#0;str r1,[sp,#4];str r1,[sp,#8];str r1,[sp,#12];
        {c('r0', tag)}mov r1,sp;{n(f['cfg_write'])}mov r5,r0;
        movw r0,#{key};movs r1,#{stored};{n(SET_SETTING)}mov r0,r5;
        out:add sp,#20;pop {{r4,r5,pc}};'''


def option_source(choose, notice, unsaved):
    """Both option handlers: 8 bit enters at +0, 10 bit at +4. Leaves as the stock ones do."""
    return f'''movs r0,#{EIGHT};b go;movs r0,#{TEN};
        go:push {{r4,lr}};mov r4,r0;{n(choose)}cbz r0,failed;
        cmp r4,#{TEN};mov.w r4,#0;bne route;{c('r4', notice)}b route;
        failed:{c('r4', unsaved)}
        route:movs r0,#2;{n(AFTER_CHOICE)}cbz r4,done;
        sub sp,#8;{c('r0', POPUP_READY)}str r0,[sp];mov r2,r4;movw r1,#{POPUP_ID};movs r3,#1;movs r0,#1;{n(POPUP)}
        add sp,#8;ldr.w pc,={POPUP_SHOWN | 1};
        done:pop {{r4,pc}};'''


def load_source(f):
    """Flash builds, on every tick of the IMU task: make the state block once the camera is up."""
    return f'''push {{r4,lr}};{n(f['get'])}cbnz r0,done;
        {c('r0', MS_CLOCK)}ldr r0,[r0];{c('r1', LOAD_AFTER_MS)}cmp r0,r1;blo done;
        {c('r0', UI_SERVICE_PHASE)}ldrb r0,[r0];cbz r0,done;{n(f['ensure'])}
        done:pop {{r4,pc}};'''


def place(plan, source, size):
    address = plan.alloc(bytes(size))
    plan.put(address, assemble(source, address, size))
    return address


def prepare_state(plan, f, offset):
    """Framework hook: the state word and what reads it from the card (as photo/imenu_page2.py)."""
    functions = dict(on=place(plan, on_source(f, offset), SIZES['on']),
                     restore=place(plan, restore_source(f, offset), SIZES['restore']),
                     choose=place(plan, choose_source(f, offset), SIZES['choose']))
    if not getattr(plan, 'card', False):          # card builds make the block when the card file loads
        functions['load'] = place(plan, load_source(f), SIZES['load'])
        plan.imu_extras = list(getattr(plan, 'imu_extras', ())) + [functions['load']]
    plan.hdmi10 = functions
    plan.features['hdmi_10bit_menu'] = dict(
        state_offset=offset, settings_file='Z30/WL.CFG', magic=hex(TAG), default='8 bit',
        functions={k: hex(v | 1) for k, v in functions.items()})
    return dict(key='hdmi10', offset=offset, allocation_size=offset + STATE_BYTES,
                restore=(functions['restore'],), functions=functions)


def add_menu(plan):
    """After the framework: the row, the option page and its handlers."""
    im = plan.image
    for address, code in STOCK.items():
        if im.read(address, len(code) // 2) != bytes.fromhex(code):
            raise ValueError(f'hdmi-10bit: unexpected stock menu code at {address:#x}')
    row = ADVANCED_CONTROLS + ROW * CONTROL_BYTES
    if (im.words(ADVANCED + 12, 1)[0], im.words(row, 3), im.words(row + 24, 1)[0]) != (
            ADVANCED_CONTROLS, (PLACEHOLDER, PLACEHOLDER, HDMI), ROW_ID):
        raise ValueError('hdmi-10bit: unexpected stock HDMI Advanced page')
    if im.words(OPTIONS + 8, 2) != (OPTIONS_LAYOUT, OPTIONS_CONTROLS) or any(
            (im.words(at, 1)[0], im.words(at + 24, 1)[0]) != (PLACEHOLDER, ident)
            for at, ident in zip((OPTIONS_CONTROLS, OPTIONS_CONTROLS + CONTROL_BYTES), OPTION_IDS)):
        raise ValueError('hdmi-10bit: unexpected stock output data depth page')
    if im.words(THREE_ROWS, 1)[0] != 3:
        raise ValueError('hdmi-10bit: unexpected stock geometry for three rows')
    more = getattr(plan, 'hdmi_nlog', None)       # hdmi_nlog.py: one row more on the Advanced page
    first = texts.add(plan, TEXTS + (more['texts'] if more else ()))
    row_patches, geometry = more['rows'](first + len(TEXTS)) if more else ((), THREE_ROWS)
    word = lambda value: struct.pack('<I', value)
    text = lambda number: word(first + number)
    placeholder = word(PLACEHOLDER)
    at = ROW * CONTROL_BYTES
    advanced = plan.copy_table(ADVANCED_CONTROLS, 5 * CONTROL_BYTES, (
        (at, text(NAME), placeholder), (at + 4, text(HELP), placeholder), *row_patches))
    options = plan.copy_table(OPTIONS_CONTROLS, 2 * CONTROL_BYTES, (
        (0, text(OPTION_8), placeholder), (CONTROL_BYTES, text(OPTION_10), placeholder)))
    layout = plan.copy_table(OPTIONS_LAYOUT, LAYOUT_BYTES, ((32, text(NAME), placeholder),))
    popups = [plan.alloc(struct.pack('<8I', first + number, 0, 0xFFFF, 0xFFFF, 0x80, 0x273, 0x275, 0))
              for number in (NOTICE, UNSAVED)]
    if im.words(0x10737970 + 0x70 + POPUP_ID * 32, 8) != (PLACEHOLDER, 0, 0xFFFF, 0xFFFF, 0x80, 0x273, 0x275, 0):
        raise ValueError('hdmi-10bit: unexpected stock popup')
    option = place(plan, option_source(plan.hdmi10['choose'], *popups), SIZES['option'])
    for address, new, old, name in (
            (ADVANCED + 12, advanced, ADVANCED_CONTROLS, 'texts of the row'),
            (OPTIONS + 8, layout, OPTIONS_LAYOUT, 'title of the option page'),
            (OPTIONS + 12, options, OPTIONS_CONTROLS, 'texts of the options'),
            (GEOMETRY_LITERAL, geometry, TWO_ROWS, 'three rows on the HDMI Advanced page')):
        plan.edit(address, word(new), 'hdmi-10bit: ' + name, word(old))
    plan.edit(HIDE_ROW, SHOW, 'hdmi-10bit: show Output data depth', HIDE)
    for site, entry, stock in ((CHOOSE_8, option, CHOOSE_8_STOCK), (CHOOSE_10, option + 4, CHOOSE_10_STOCK)):
        plan.edit(site, jump(site, entry, len(stock)), 'hdmi-10bit: keep the choice in the extension', stock)
    plan.features['hdmi_10bit_menu'].update(
        path='HDMI > Advanced > Output data depth', texts=[hex(first + i) for i in range(len(TEXTS))],
        option=hex(option | 1), popups=[hex(p) for p in popups], camera_verified=False)
