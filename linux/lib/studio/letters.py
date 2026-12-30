"""Letters for titles on Linux: any font this computer has, by the names mac/studio/letters.py takes.

CoreText finds and places letters on the Mac. Here Pillow does, with the fonts in the usual folders and
the one it carries. Solid letters use the same font choices and extrude their outlines.
"""
from difflib import get_close_matches
import ctypes as ct
from functools import cache, lru_cache
from itertools import groupby
from io import BytesIO
import os
from pathlib import Path
import re
import sys
import unicodedata

import numpy as np
from PIL import Image, ImageDraw, ImageFont, features

from .once import hung, stamp
from .schema import Unwritten

FONT = "Helvetica Neue Bold"
FINE = 4                                             # dots across one pixel
FOLDERS = ("/usr/share/fonts", "/usr/local/share/fonts", "~/.local/share/fonts", "~/.fonts")
ALIKE = ("Helvetica Bold", "Nimbus Sans Bold", "Liberation Sans Bold", "Arimo Bold", "Inter Bold", "Noto Sans Bold", "Open Sans Bold",
         "Roboto Bold", "Ubuntu Sans Bold", "Ubuntu Bold", "Cantarell Bold", "DejaVu Sans Bold", "FreeSans Bold")
PLAINEST = ("regular", "book", "roman", "normal", "medium", "")


def plain(name):
    return re.sub(r"[\W_]+", "", name.lower())


@cache
def _found(path):
    """A file or folder of fonts as it was when this process first used it. It goes on drawing what it read then."""
    return stamp(path)


@cache
def folders():
    """Every folder with fonts. A new font in one may be a better match."""
    some = {path for folder in map(os.path.expanduser, FOLDERS) for path in (folder, *(root for root, *_ in os.walk(folder)))}
    for path in some: _found(path)
    return tuple(some)


def made(text, font, *how):
    """Solid words. Whatever is made with them hangs on the fonts that draw them, which may be others than the one asked for,
    and on the folders first: where no font has a letter, whoever does without the words does so until a new font comes."""
    from .type_mesh import build
    for path in folders(): hung(_found(path), stamp, path)
    out = build(text, font, *how)
    for path in {which[0] for words in text.split("\n") for _, which, _ in _runs(words.rstrip(), face(font)) if which}:
        hung(_found(path), stamp, path)
    return out


@cache
def fonts():
    """Every font by the names it goes by, as (file, number in it, style of a variable font), and the full names of each family."""
    folders()
    named, families = {}, {}
    files = [Path(root, f) for folder in FOLDERS for root, _, some in os.walk(Path(folder).expanduser()) for f in some
             if f.lower().endswith((".ttf", ".otf", ".ttc", ".otc"))]
    for file in sorted(files):
        for index in range(64 if file.suffix.lower() in (".ttc", ".otc") else 1):
            try:
                font = ImageFont.truetype(file, 32, index)
            except OSError:                                              # past the last one, or one Pillow cannot scale
                break
            family, style = font.getname()
            try:
                styles = [s.decode() for s in font.get_variation_names()]
            except OSError:
                styles = []
            for one in styles or [style or ""]:
                full = f"{family} {one}".strip()
                named.setdefault(plain(full), (str(file), index, one if styles else None))
                families.setdefault(plain(family or ""), {}).setdefault(full, one)
    for family, some in families.items():                                # the family alone is its plainest style
        best = min(some, key=lambda full: PLAINEST.index(plain(some[full])) if plain(some[full]) in PLAINEST else 9)
        named.setdefault(family, named[plain(best)])
    return named, {family: list(some) for family, some in families.items()}


@cache
def face(name):
    """Find a font by the name a person would type. None is the one Pillow carries, for a computer without any."""
    named, families = fonts()
    want = plain(name)
    if want in named:
        return named[want]
    family = max((f for f in families if f and want.startswith(f)), key=len, default=None)
    near = families[family] if family else [families[f][0] for f in get_close_matches(want, families, 5, .8)]
    if near and want != plain(FONT):
        raise ValueError(f"No font called {name} on this computer. Close to it: "+", ".join(near[:12]))
    # A shot from another computer still draws, in the standard font and as heavy as it asked.
    heavy = any(w in want for w in ("bold", "heavy", "black"))
    alike = next((n if heavy else n.removesuffix(" Bold") for n in ALIKE if plain(n) in named), None)
    if want != plain(FONT):
        print(f"{name} is not on this computer, so its words are drawn in {alike or 'the font Pillow carries'}. A font file in ~/.local/share/fonts is found by name.", file=sys.stderr)
    return named[plain(alike)] if alike else None


@cache
def opened(which, size, turned=False):
    """A font at a size. The one Pillow carries takes a direction only when it is `turned` over to the engine that knows one."""
    if which is None:
        font = ImageFont.load_default(size)
        return ImageFont.truetype(BytesIO(font.font_bytes), size, layout_engine=ImageFont.Layout.RAQM) if turned else font
    file, index, style = which
    font = ImageFont.truetype(file, size, index)
    if style:
        font.set_variation_by_name(style)
    return font


@cache
def draws(which, letter):
    """Whether a font has a letter. One it lacks looks like a code that no font has."""
    try:
        font = opened(which, 64)
        seen, none = (font.getmask(c) for c in (letter, "\U0010ffff"))
    except OSError:
        return False
    return seen.size != none.size or bytes(seen) != bytes(none)


@cache
def instead(which, letter):
    """The font to draw a letter with: the title's own, or the first that has it."""
    if letter.isspace() or unicodedata.category(letter) in ("Cc", "Cf", "Mn", "Me") or draws(which, letter):
        return which
    named = fonts()[0]
    for other in dict.fromkeys((*(named[plain(n)] for n in ALIKE if plain(n) in named), *named.values())):
        if draws(other, letter):
            return other
    raise Unwritten(f"No font on this computer draws {letter}. Put one that does in ~/.local/share/fonts, or show it with a picture")


_RTL = {"R", "AL", "RLE", "RLO", "RLI"}


@lru_cache(maxsize=4096)
def _script(char):
    """Use the shaper's Unicode data. Common and inherited characters return None."""
    # Pillow shapes titles itself on installations without the outline shaper.
    try:
        import uharfbuzz as hb
    except ImportError:
        return None
    buf = hb.Buffer()
    buf.add_str(char)
    buf.guess_segment_properties()
    return buf.script


def _runs(words, own, choose=None):
    """Split on font or script changes, with marks and punctuation kept in context."""
    choose = choose or instead
    script = which = None
    start = 0
    for i, char in enumerate(words):
        font = which if i and unicodedata.combining(char) else choose(own, char)
        current = _script(char)
        if i and (font != which or (script and current and script != current)):
            yield start, which, words[start:i]
            start = i
            script = None
        script = current or script
        which = font
    if start < len(words):
        yield start, which, words[start:]


@lru_cache(maxsize=1)
def _bidi():
    """Load the same optional system library used for Linux titles."""
    try:
        lib = ct.CDLL("libfribidi.so.0")
    except OSError:
        return None
    u32, index, level = ct.c_uint32, ct.c_int, ct.c_byte
    lib.fribidi_get_bidi_type.argtypes = [u32]
    lib.fribidi_get_bidi_type.restype = u32
    lib.fribidi_log2vis.argtypes = [ct.POINTER(u32), index, ct.POINTER(u32), ct.POINTER(u32),
                                   ct.POINTER(index), ct.POINTER(index), ct.POINTER(level)]
    lib.fribidi_log2vis.restype = level
    return lib


def _visual_runs(words, own, split=_runs, bidi=_bidi):
    """Resolve direction across fonts, then shape logical substrings in visual order."""
    types = {unicodedata.bidirectional(c) for c in words}
    rtl = not types.isdisjoint(_RTL)
    lib = bidi() if rtl or "AN" in types else None
    if lib is None:
        runs = list(split(words, own))
        # HarfBuzz can still shape a single right-to-left run.
        if rtl and (len(runs) > 1 or types.intersection({"L", "EN", "AN", "RLE", "RLO", "RLI"})):
            raise ValueError("Mixed-direction text needs FriBidi. Install libfribidi0 on Debian or Ubuntu")
        for start, which, chars in runs:
            yield start, which, chars, "ltr" if not rtl and "AN" in types else None
        return
    n = len(words)
    text = (ct.c_uint32*n)(*map(ord, words))
    positions, levels = (ct.c_int*n)(), (ct.c_byte*n)()
    # Start neutral so the first strong character determines the line direction.
    base = ct.c_uint32(lib.fribidi_get_bidi_type(ord("!")))
    if not lib.fribidi_log2vis(text, n, ct.byref(base), None, positions, None, levels):
        raise ValueError("Could not resolve text direction")
    runs = []
    offset = 0
    for level, group in groupby(levels):
        end = offset + sum(1 for _ in group)
        direction = "rtl" if level % 2 else "ltr"
        for start, which, chars in split(words[offset:end], own):
            runs.append((offset + start, which, chars, direction))
        offset = end
    yield from sorted(runs, key=lambda run: positions[run[0]])


def _parts(words, own, spacing):
    """Let Pillow order a whole line when possible. Resolve split lines before adding spacing."""
    rtl = any(unicodedata.bidirectional(c) in _RTL for c in words)
    if not rtl or not spacing:
        parts = []
        for letter in words:
            which = instead(own, letter)
            if parts and which == parts[-1][0] and (not spacing or unicodedata.combining(letter)):
                parts[-1][1] += letter
            else:
                parts.append([which, letter, None])
        if not rtl or len(parts) < 2:
            return parts

    override = "\u202d" in words or "\u202e" in words
    parts = []
    for _, which, chars, direction in _visual_runs(words, own):
        # Pillow shapes each piece separately. Keep cursive words intact, and
        # pass the resolved direction even for a lone mirrored bracket.
        pieces = []
        cursive = False
        for c in chars:
            kind = unicodedata.bidirectional(c)
            if kind in ("RLE", "RLO", "RLI", "LRE", "LRO", "LRI", "FSI", "PDF", "PDI") or c in "\u200e\u200f\u061c":
                continue
            mark = unicodedata.category(c).startswith("M") or c in "\u200c\u200d"
            if pieces and (not spacing or mark or (cursive and kind == "AL")):
                pieces[-1] += c
            else:
                pieces.append(c)
            if not mark:
                cursive = kind == "AL"
        # Without FriBidi, _visual_runs accepts only a single RTL run here.
        if direction != "ltr":
            pieces.reverse()
        if override:
            # Pillow resolves bidi again. Its direction argument sets the base
            # direction only, so enforce the resolved level of each split run.
            control = "\u202e" if direction == "rtl" else "\u202d"
            pieces = [control + piece + "\u202c" for piece in pieces]
        parts.extend((which, piece, direction) for piece in pieces)
    return parts


def cover(text, font, align, spacing, line, high, fine=FINE):
    """How much of each pixel flat words cover, for capitals `high` pixels tall, and how many pixels below its top the
    first and the last line of letters stand."""
    if align not in ("left", "center", "right"):
        raise ValueError("Align text left, center or right")
    if not -1 <= spacing <= 20 or not .1 <= line <= 20:
        raise ValueError("Choose a spacing from -1 to 20 capitals and a line from 0.1 to 20 times the size of the font")
    if not features.check("raqm") and any(unicodedata.bidirectional(c) in _RTL or unicodedata.category(c) == "Mc" for c in text):
        raise ValueError("This script joins and orders its letters, which needs FriBidi on this computer: sudo apt install libfribidi0")
    own = face(font)
    box = opened(own, 1000).getbbox("H", anchor="ls")
    em = high*fine*1000/-box[1]                                          # the size that makes capitals `high` pixels
    runs = []
    for row, words in enumerate(text.split("\n")):
        x = 0.
        parts = _parts(words, own, spacing)
        for which, some, direction in parts:
            runs.append((row, x, which, some, direction))
            x += opened(which, em, direction is not None).getlength(some, direction=direction)+spacing*high*fine
        wide = max(0, x-spacing*high*fine if parts else 0)
        shift = -wide*{"left": 0, "center": .5, "right": 1}[align]
        runs = [(r, a+shift if r == row else a, *rest) for r, a, *rest in runs]
    if not runs:
        return np.zeros((2, 2), "f4"), high+1, 1
    boxes = np.array([np.add(opened(which, em, direction is not None).getbbox(some, anchor="ls", direction=direction), np.tile([x, row*line*em], 2)) for row, x, which, some, direction in runs])
    low, top = np.floor(boxes[:, :2].min(0)/fine).astype(int)-2, np.ceil(boxes[:, 2:].max(0)/fine).astype(int)+2
    w, h = (top-low).tolist()
    if w*h*fine*fine > 4e8:
        if fine > 1:
            return cover(text, font, align, spacing, line, high, fine//2)      # large words need fewer dots for a smooth edge
        raise ValueError("These words are larger than any screen. Choose a smaller size")
    sheet = Image.new("L", (w*fine, h*fine))
    draw = ImageDraw.Draw(sheet)
    for row, x, which, some, direction in runs:
        draw.text((x-low[0]*fine, row*line*em-low[1]*fine), some, 255, opened(which, em, direction is not None), "ls", direction=direction)
    ink = np.asarray(sheet, "f4").reshape(h, fine, w, fine).mean((1, 3))/255
    rows, columns = np.flatnonzero(ink.max(1)), np.flatnonzero(ink.max(0))
    if not len(rows):
        return np.zeros((2, 2), "f4"), high+1, 1
    lines = [k for k, words in enumerate(text.split("\n")) if words.strip()] or [0]
    first, last = (k*line*em/fine-low[1]-rows[0]+1 for k in (lines[0], lines[-1]))
    return np.pad(ink[rows[0]:rows[-1]+1, columns[0]:columns[-1]+1], 1), first, last


def solid(text, font=FONT, depth=.12, bevel=.012, align="center", spacing=0, line=1.25):
    return made(text, font, depth, bevel, align, spacing, line, False)


def singles(text, font=FONT, depth=.12, bevel=.012, align="center", spacing=0, line=1.25):
    return [(mesh, pivot.copy(), char) for mesh, pivot, char in made(text, font, depth, bevel, align, spacing, line, True)]
