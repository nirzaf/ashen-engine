"""Letters as solid things: any font on this Mac, in any script it can set.

CoreText chooses and places the letters. mac/metal/Letters.mm turns their outlines into closed
meshes with a rounded front edge. Here they are found by name, laid out and kept, so text that
stays the same costs nothing from one frame to the next."""
import ctypes as ct
from difflib import get_close_matches
from functools import cache, lru_cache
import os
import re

import numpy as np
from PIL import Image, ImageDraw

from ashen_core import Mesh
from .cloth import LIBRARY
from .crew import once
from .once import hung, stamp
from .world import settle

FONT = "Helvetica Neue Bold"
FINE = 4                                             # dots across one pixel of a title
FOLDERS = ("/System/Library/Fonts", "/Library/Fonts", os.path.expanduser("~/Library/Fonts"))      # a new font may be a better match


@cache
def _native():
    if not LIBRARY.exists():
        raise RuntimeError("Text needs the Mac renderer. Run ./run.sh setup on an Apple Silicon Mac")
    lib, ptr, real = ct.CDLL(str(LIBRARY)), ct.c_void_p, ct.c_double
    lib.ashen_fonts.argtypes, lib.ashen_fonts.restype = [], ct.c_char_p
    lib.ashen_font.argtypes = [ct.c_int, ct.POINTER(real)]
    lib.ashen_font_file.argtypes, lib.ashen_font_file.restype = [ct.c_int, ct.c_char_p, ct.c_int], None
    lib.ashen_line.argtypes = [ct.c_char_p, ct.c_int, real, ct.c_int, ptr, ptr, ct.POINTER(real)]
    lib.ashen_letters.argtypes, lib.ashen_letters.restype = [ct.c_int, ptr, ptr, real, real, ptr], None
    lib.ashen_letters_take.argtypes, lib.ashen_letters_take.restype = [ptr]*3, None
    return lib


def plain(name):
    """A font name without its spaces and dashes. The Mac's own typeface has more than one name."""
    return re.sub(r"^(sfpro(display|text)|sanfrancisco)", "sfpro", re.sub(r"[\W_]+", "", name.lower()))


@cache
def fonts():
    """Every font on this Mac by the names it goes by, and the full names of each family."""
    rows = [r.split("\t") for r in _native().ashen_fonts().decode().splitlines()]
    named, families = {}, {}
    for k, (family, style, full, script, *_) in enumerate(rows):
        for name in (full, f"{family} {style}", script):
            named.setdefault(plain(name), k)
        families.setdefault(plain(family), []).append(k)
    for family, some in families.items():                                # the family alone is its plainest style
        named.setdefault(family, min(some, key=lambda k: (float(rows[k][5]) != 0, abs(float(rows[k][6])), abs(float(rows[k][4])))))
    return named, {family: list(dict.fromkeys(rows[k][2] for k in some)) for family, some in families.items()}


@cache
def face(name):
    """Open a font by the name a person would type. Returns its number, and its own size when capitals are 1 high."""
    for path in FOLDERS: _found(path)
    named, families = fonts()
    want = plain(name)
    if want not in named:
        family = max((f for f in families if f and want.startswith(f)), key=len, default=None)
        near = families[family] if family else [families[f][0] for f in get_close_matches(want, families, 5, .5)]
        raise ValueError(f"No font called {name} on this Mac. "+("Close to it: "+", ".join(near[:12]) if near else "Font Book lists the ones you have"))
    em = ct.c_double()
    return _native().ashen_font(named[want], em), em.value


@cache
def _found(path):
    """A file or folder of fonts as it was when this process first used it. It goes on drawing what it read then."""
    return stamp(path)


@cache
def _file(number):
    path = ct.create_string_buffer(4096)
    _native().ashen_font_file(number, path, len(path))
    return os.fsdecode(path.value)


def noted(text, font, *rest):
    """Whatever is made with these words hangs on the fonts that draw them, which may be others than the one asked for."""
    for path in (*FOLDERS, *{_file(own) for some, *_ in lay(text, font, *rest) for own, *_ in some}):
        if path: hung(_found(path), stamp, path)


@lru_cache(maxsize=256)
def lay(text, font, align, spacing, line):
    """Where every letter goes, in reading order: its glyphs as (font, glyph, x, y), and the box of its ink."""
    number, em = face(font)
    out, missing = [], []
    for row, words in enumerate(text.split("\n")):
        most, wide = 8*len(words)+16, ct.c_double()
        who, where = np.empty((most, 5), "i4"), np.empty((most, 6))
        n = _native().ashen_line(words.encode(), number, spacing, most, who.ctypes.data, where.ctypes.data, wide)
        where[:n] += np.tile([-wide.value*{"left": 0, "center": .5, "right": 1}[align], -row*line*em], 3)
        letters, written, chars = {}, words.encode("utf-16-le"), {}
        for (own, glyph, first, count, lost), at in zip(who[:n].tolist(), where[:n]):
            if lost:
                missing.append(written[2*first:2*(first+count)].decode("utf-16-le"))
            if at[2] < at[4]:
                chars[first] = written[2*first:2*(first+count)].decode("utf-16-le")
                letters.setdefault(first, []).append((own, glyph, at))
        for first in sorted(letters):                                    # an accent belongs to its letter
            some = letters[first]
            box = np.array([at[2:] for *_, at in some])
            out.append(([(own, glyph, at[0], at[1]) for own, glyph, at in some], np.r_[box[:, :2].min(0), box[:, 2:].max(0)], chars[first]))
    if missing:
        raise ValueError(f"No font on this Mac draws {' '.join(dict.fromkeys(missing))} with an outline. Show it with a picture instead")
    return out


class Letters(Mesh):
    """A closed mesh whose triangles share corners."""
    read = True                                    # its side toward -y is there to be read

    def __init__(self, positions, normals, corners):
        self.positions, self.normals, self.corners = positions, normals, corners
        settle(self)


@lru_cache(maxsize=1024)
def cast(glyphs, depth, bevel):
    """Glyphs as one solid, placed around the middle of what they cover."""
    who, where = np.array([g[:2] for g in glyphs], "i4"), np.array([g[2:] for g in glyphs], float)
    size, lib = np.zeros(2, "i8"), _native()
    lib.ashen_letters(len(who), who.ctypes.data, where.ctypes.data, depth, bevel, size.ctypes.data)
    p, n, corners = np.empty((size[0], 3), "f4"), np.empty((size[0], 3), "f4"), np.empty(size[1], "u4")
    lib.ashen_letters_take(p.ctypes.data, n.ctypes.data, corners.ctypes.data)
    return Letters(p, n, corners)


def around(glyphs, box):
    middle = (box[:2]+box[2:])/2
    return tuple((own, glyph, round(x-middle[0], 5), round(y-middle[1], 5)) for own, glyph, x, y in glyphs), np.array([middle[0], 0, middle[1]])


def checked(text, font, depth, bevel, align, spacing, line):
    if not isinstance(text, str) or len(text) > 5000:
        raise ValueError("Text is up to 5,000 letters between quotes")
    if align not in ("left", "center", "right"):
        raise ValueError("Align text left, center or right")
    for name, value, low, high in (("depth", depth, .001, 20), ("bevel", bevel, 0, depth), ("spacing", spacing, -1, 20), ("line", line, .1, 20)):
        if not low <= value <= high:
            raise ValueError(f"Choose a {name} from {low} to {high:g}, as a share of the height of a capital letter" if name != "line" else "Choose a line from 0.1 to 20 times the size of the font")
    return text, font, float(depth), float(bevel), align, float(spacing), float(line)


def singles(text, font=FONT, depth=.12, bevel=.012, align="center", spacing=0, line=1.25):
    """Every letter as its own mesh around its own middle, and where that middle goes, for capitals one metre high."""
    text, font, depth, bevel, *rest = checked(text, font, depth, bevel, align, spacing, line)
    noted(text, font, *rest)
    return [(cast(glyphs, depth, bevel), middle, char) for g,b,char in lay(text, font, *rest) for glyphs,middle in [around(g,b)]]


@lru_cache(maxsize=64)
def _solid(text, font, depth, bevel, *rest):
    letters = lay(text, font, *rest)
    if not letters:                                                      # nothing typed yet: a speck too small to see
        return Letters(np.eye(3, dtype="f4")*1e-6, np.tile(np.float32([0, -1, 0]), (3, 1)), np.arange(3, dtype="u4"))
    boxes = np.array([box for _, box, _ in letters])
    touch = (boxes[:, None, :2] <= boxes[None, :, 2:]).all(-1)
    from scipy.sparse.csgraph import connected_components
    count, whose = connected_components(touch & touch.T, directed=False)
    P, N, C, start, regions = [], [], [], 0, {}
    for k in range(count):                                               # letters that run into each other become one
        some = np.flatnonzero(whose == k)
        regions[start] = (int(some[0]), "".join(letters[i][2] for i in some))
        box = np.r_[boxes[some, :2].min(0), boxes[some, 2:].max(0)]
        glyphs, middle = around([g for i in some for g in letters[i][0]], box)
        mesh = cast(glyphs, depth, bevel)
        P.append(mesh.positions+middle.astype("f4")), N.append(mesh.normals), C.append(mesh.corners+np.uint32(start))
        start += len(mesh.positions)
    out = Letters(np.concatenate(P), np.concatenate(N), np.concatenate(C))
    out.regions = regions
    return out


def solid(text, font=FONT, depth=.12, bevel=.012, align="center", spacing=0, line=1.25):
    """The whole text as one mesh, for capitals one metre high: standing on z = 0 and read from -y."""
    text, font, depth, bevel, *rest = checked(text, font, depth, bevel, align, spacing, line)
    noted(text, font, *rest)
    return _solid(text, font, depth, bevel, *rest)


def cover(text, font, align, spacing, line, high):
    """How much of each pixel flat words cover, for capitals `high` pixels tall, and how many pixels below its top the
    first and the last line of letters stand."""
    mesh = solid(text, font=font, depth=.1, bevel=0, align=align, spacing=spacing, line=line)
    p, n = np.asarray(mesh.positions), np.asarray(mesh.normals)
    faces = np.asarray(mesh.corners).reshape(-1, 3)
    faces = faces[(n[faces][:, :, 1] < -.99).all(1)]
    flat = p[:, (0, 2)]*high
    low, top = np.floor(flat.min(0))-1, np.ceil(flat.max(0))+1
    w, h = (int(v) for v in top-low)
    fine = next((k for k in (FINE, 2, 1) if w*h*k*k <= 4e8), None)      # large words need fewer dots for a smooth edge
    if not fine:
        raise ValueError("These words are larger than any screen. Choose a smaller size")
    sheet = Image.new("1", (w*fine, h*fine))
    draw = ImageDraw.Draw(sheet)
    at = np.column_stack((flat[:, 0]-low[0], top[1]-flat[:, 1]))*fine
    for corner in at[faces].reshape(-1, 6).tolist():
        draw.polygon(corner, fill=1)
    ink = np.asarray(sheet).reshape(h, fine, w, fine).mean((1, 3), dtype="f4")
    lines = [k for k, words in enumerate(text.split("\n")) if words.strip()] or [0]
    first, last = (top[1]+k*line*face(font)[1]*high for k in (lines[0], lines[-1]))
    return ink, first, last
