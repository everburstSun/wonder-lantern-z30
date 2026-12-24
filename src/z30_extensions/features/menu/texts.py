# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Wonder Lantern Z30 contributors
# https://github.com/WonderLantern/wonder-lantern-z30
"""Our own menu texts, served as new text IDs after the stock ones.

A stock menu names its texts by ID: the row label, the help behind "?" and its title, page
titles, popup texts. Every language has the same 1959 texts, and one function gives the
address and size of a text for a language (0x104ED6E8); everything else drawn for a text ID
(font, size, colour, line height) comes from functions that first pass the ID through the
range check 0x104ED418. Two hooks therefore make an ID of ours work wherever a stock one does,
with stock drawing:
  - 0x104ED6E8 answers our IDs from our table;
  - 0x104ED418 turns our ID into a stock one that looks the way ours should. Its callers pass
    the address of a copy of the ID on their stack, and stock writes to it as well. One passes
    on the address it was given: 0x104ED4A2, which picks the language for a text. Its callers
    then get the text by that same ID, so there ours stays.
Unlike the framework's text slots (menu/slots.py) these take none of the limited slots.

A text is English, Simplified and Traditional Chinese; every other language shows English, as
in the rest of the extension menu. Lines end with a line feed, placed by hand as in stock.
Chinese texts may use what the font of every build has (menu/cjk_fonts.py: the stock characters,
ASCII and those of the framework's own labels), not every glyph the extension could add.
"""
import struct

from ...assembly import assemble, constant as c, jump
from .cjk_fonts import unified_chars

STRING = 0x104ED6E8             # (language, ID, out address, out bytes); keeps r0..r3
STRING_STOCK = bytes.fromhex('2de9ff41' '0121' '1d46')          # push.w {r0-r8,lr}; movs r1,#1; mov r5,r3
CHECK = 0x104ED418              # (address of the ID, kind): an ID out of range becomes 0
CHECK_STOCK = bytes.fromhex('fa4b' '4ff00002' '39b1')            # ldr r3,=RESOURCES; mov.w r2,#0; cbz r1,CHECK_IMAGE
CHECK_IMAGE = 0x104ED430
LANGUAGE_FOR = 0x104ED4A2       # (address of the ID) -> language; the check is on the caller's own ID
LANGUAGE_CHECK, LANGUAGE_STOCK = 0x104ED4AC, bytes.fromhex('2846' 'fff7b3ff' '2868')   # mov r0,r5; bl CHECK; ldr r0,[r5]
TEXT_KIND = 1
RESOURCES = 0xC1810194
OFFSETS, TEXTS = 0x112F41E0, 0x112F4270     # per language: the offset table and the texts
STOCK_TEXTS = 1959
FIRST_TEXT = STOCK_TEXTS + 1    # one table entry after the last text is its end
LANGUAGES = (1, 8, 9)           # English, Simplified, Traditional
STRING_SIZE, CHECK_SIZE = 80, 80


def stock_texts(image, language):
    """Every stock text of a language, one after the other."""
    offsets, texts = (image.words(table + 4 * language, 1)[0] for table in (OFFSETS, TEXTS))
    return image.read(texts, image.words(offsets + 4 * STOCK_TEXTS, 1)[0]).decode('utf-16-le')


def string_source(table, count):
    return (f"movw r12,#{FIRST_TEXT};sub.w r12,r1,r12;cmp.w r12,#{count};bhs stock;"
            f"push {{r0,r1}};add.w r12,r12,r12,lsl #1;"
            f"cmp r0,#{LANGUAGES[1]};beq hans;cmp r0,#{LANGUAGES[2]};bne found;add.w r12,r12,#1;hans:add.w r12,r12,#1;found:"
            f"{c('r0', table)}add.w r0,r0,r12,lsl #3;ldr r1,[r0];str r1,[r2];ldr r1,[r0,#4];str r1,[r3];"
            f"pop {{r0,r1}};bx lr;"
            f"stock:push.w {{r0-r8,lr}};movs r1,#1;mov r5,r3;ldr.w pc,={STRING + len(STRING_STOCK) | 1};")


def check_source(looks, count):
    return (f"cmp r1,#{TEXT_KIND};bne stock;ldr r2,[r0];movw r3,#{FIRST_TEXT};subs r2,r2,r3;cmp r2,#{count};bhs stock;"
            f"ldr r3,={LANGUAGE_CHECK + 6 | 1};cmp lr,r3;bne copy;bx lr;"
            f"copy:{c('r3', looks)}ldrh.w r2,[r3,r2,lsl #1];str r2,[r0];"
            f"stock:ldr r3,={RESOURCES};mov.w r2,#0;cbnz r1,other;ldr.w pc,={CHECK_IMAGE | 1};"
            f"other:ldr.w pc,={CHECK + len(CHECK_STOCK) | 1};")


def add(plan, texts):
    """texts: (stock ID to look like, English, Simplified, Traditional) for each. Returns the first ID.

    One feature uses this so far, so it is called once a build.
    """
    im = plan.image
    if 'menu_texts' in plan.features:
        raise ValueError('Menu texts are already in place')
    if any(im.read(at, len(code)) != code for at, code in (
            (STRING, STRING_STOCK), (CHECK, CHECK_STOCK), (LANGUAGE_CHECK, LANGUAGE_STOCK))):
        raise ValueError('Unexpected stock text lookup')
    english_glyphs, chinese_glyphs = set(stock_texts(im, LANGUAGES[0])), unified_chars() | {'\n'}
    entries, looks = [], []
    for like, english, hans, hant in texts:
        if not 0 <= like < STOCK_TEXTS:
            raise ValueError(f'No stock text {like:#x}')
        missing = ''.join(sorted((set(english) - english_glyphs) | (set(hans + hant) - chinese_glyphs)))
        if missing:
            raise ValueError(f'Menu text {english!r} uses characters the font cannot draw: {missing}')
        looks.append(like)
        for text in (english, hans, hant):
            data = text.encode('utf-16-le')
            entries += plan.alloc(data), len(data)
    table = plan.alloc(struct.pack(f'<{len(entries)}I', *entries))
    looks = plan.alloc(struct.pack(f'<{len(looks)}H', *looks))
    for site, stock, source, size in ((STRING, STRING_STOCK, string_source(table, len(texts)), STRING_SIZE),
                                      (CHECK, CHECK_STOCK, check_source(looks, len(texts)), CHECK_SIZE)):
        stub = plan.alloc(bytes(size))
        plan.put(stub, assemble(source, stub, size))
        plan.edit(site, jump(site, stub, len(stock)), 'Menu texts: our own text IDs', stock)
    plan.features['menu_texts'] = dict(first_text=hex(FIRST_TEXT), count=len(texts), table=hex(table),
                                       looks_like=[hex(t[0]) for t in texts])
    return FIRST_TEXT
