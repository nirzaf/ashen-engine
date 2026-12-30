"""Read .obj, .stl and .ply files. They hold a shape and little else: no unit, no bones and no clips.

A scan written as text can be gigabytes long, so the text is cut into pieces and
every digit column of all its numbers is worked out at once.
"""
from pathlib import PureWindowsPath
import re

import numpy as np

from .found import BATCH, Broken, Form, Found, alone, beside, careful, together
from .paint import straight

PIECE = 1 << 24                                     # bytes of text that are read as one
SMOOTH = 40.                                        # degrees between faces that still look round
UPRIGHT, LYING = np.eye(4), np.array([[1., 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]])
MOST = 1000                                         # named groups that stay parts of their own


# ---- numbers in text ----------------------------------------------------------------------
def values(text, start, end):
    """The numbers written between some starts and ends, NaN where there is something else."""
    n = len(start)
    size = end-start
    out, shift = np.zeros(n), np.zeros(n, "i4")
    minus, dotted, power = np.zeros(n, bool), np.zeros(n, bool), np.full(n, -1, "i4")
    digits, bad = np.zeros(n, "i4"), size <= 0
    live = None                                     # everything, until many numbers have ended
    for k in range(int(min(size.max(initial=0), 64))):
        if live is None and (size > k).all():
            at = slice(None)
        else:
            live = np.flatnonzero(size > k) if live is None else live[size[live] > k]
            at = live
        c = text[start[at]+k]
        d = c-np.uint8(48)
        digit = (d < 10) & (power[at] < 0)
        out[at] = np.where(digit, out[at]*10+d, out[at])
        shift[at] -= digit & dotted[at]
        digits[at] += digit
        if not digit.all():
            open_ = power[at] < 0
            point, sign = open_ & (c == 46), (c == 45) | (c == 43)
            tens = open_ & ((c | 32) == 101) & (digits[at] > 0)
            bad[at] |= open_ & ~digit & ~tens & ~(point & ~dotted[at]) & ~(sign & (k == 0))
            dotted[at] |= point
            if k == 0:
                minus[at] = c == 45
            power[at] = np.where(tens, k+1, power[at])
    bad |= (digits == 0) | (size > 64)
    if len(late := np.flatnonzero(power >= 0)):     # what follows an e is a whole number of its own
        tens = values(text, start[late]+power[late], end[late])
        bad[late] |= ~(np.abs(tens) < 400)
        shift[late] += np.where(bad[late], 0, np.nan_to_num(tens)).astype("i4")
    down = np.minimum(np.maximum(-shift, 0), 300)
    out = np.where(shift < 0, out/10.**down/10.**(np.maximum(-shift, 300)-300), out*10.**np.clip(shift, 0, 308))
    return np.where(bad, np.nan, np.where(minus, -out, out))


def pieces(data, at=0):
    """Stretches of a text that end where a line ends."""
    out = []
    while at < len(data):
        end = data.find(b"\n", min(at+PIECE, len(data)))
        end = len(data) if end < 0 else end+1
        out.append((at, end))
        at = end
    return out


class Text:
    """A piece of a text as words, and the line each is on."""

    def __init__(self, data, at, end):
        self.at, self.text = at, np.frombuffer(data, "u1", end-at, at)
        dark = np.empty(len(self.text)+2, bool)
        dark[0] = dark[-1] = False
        np.greater(self.text, 32, out=dark[1:-1])
        turns = np.flatnonzero(dark[1:] != dark[:-1])
        self.start, self.end = turns[::2], turns[1::2]
        lines = np.flatnonzero(self.text == 10)
        line = np.searchsorted(lines, self.start)
        first = np.flatnonzero(np.diff(line, prepend=-1))   # the first word of every line that has one
        self.first, self.count = first, np.diff(first, append=len(line))

    def starts(self, word):
        """Which lines begin with a word."""
        s, size = self.start[self.first], len(word)
        good = self.end[self.first]-s == size
        for k, c in enumerate(word):
            good[good] = self.text[s[good]+k] == c
        return np.flatnonzero(good)

    def rows(self, lines, skip, width, name):
        """The first numbers of some lines after so many words."""
        if not len(lines):
            return np.empty((0, width))
        if self.count[lines].min() < skip+width:
            raise Broken(f"The file is damaged: a line of its {name} is too short")
        at = (self.first[lines][:, None]+skip+np.arange(width)).reshape(-1)
        found = values(self.text, self.start[at], self.end[at]).reshape(-1, width)
        if np.isnan(found).any():
            k = self.start[at[int(np.isnan(found).reshape(-1).argmax())]]
            word = bytes(self.text[k:k+20]).split()[0].decode("utf-8", "replace")
            raise Broken(f"The file is damaged: {word!r} stands where one of its {name} should be")
        return found

    def line(self, k):
        s = self.start[self.first[k]]
        stop = np.flatnonzero(self.text[s:s+4096] == 10)
        return bytes(self.text[s:s+(stop[0] if len(stop) else 4096)]).decode("utf-8", "replace").strip()


# ---- .obj ---------------------------------------------------------------------------------
def words(data, at, end):
    """Everything in one piece of an .obj file, with its corners still counted the way they are written."""
    t = Text(data, at, end)
    v, vt, vn, f = (t.starts(w) for w in (b"v", b"vt", b"vn", b"f"))
    more = int(min(6, t.count[v].min()-1)) if len(v) else 6
    P = t.rows(v, 1, 6 if more == 6 else 3, "points").astype("f4")
    wide = int(min(2, t.count[vt].min()-1)) if len(vt) else 2
    uv = np.zeros((len(vt), 2), "f4")
    uv[:, :wide] = t.rows(vt, 1, max(wide, 1), "places on pictures")
    N = t.rows(vn, 1, 3, "normals").astype("f4")
    sizes = (t.count[f]-1).astype("i4")
    # A corner is written as point/place/normal, and the last two may be left out.
    first = np.repeat(t.first[f]+1-(np.cumsum(sizes)-sizes), sizes)+np.arange(sizes.sum())
    s, e = t.start[first], t.end[first]
    cuts = np.flatnonzero(t.text == 47)
    near = np.searchsorted(cuts, s)
    cuts = np.append(cuts, [len(t.text)]*2)
    one, two = np.minimum(cuts[near], e), np.minimum(cuts[near+1], e)
    corner = np.zeros((len(s), 3), "i4")
    for k, (a, b) in enumerate(((s, one), (one+1, two), (two+1, e))):
        there = np.flatnonzero(b > a) if k else np.arange(len(s))
        if len(there):
            n = values(t.text, a[there], b[there])
            if not (np.abs(n) < 1 << 31).all():
                raise Broken("The file is damaged: a face is not made of whole numbers")
            corner[there, k] = n
    # How many of each came before the face, for corners that count back from it.
    line = np.repeat(f, sizes)
    back = np.stack([np.searchsorted(q, line) for q in (v, vt, vn)], 1) if (corner < 0).any() else None
    orders = []                                     # what is said between the faces
    for word in (b"usemtl", b"o", b"g", b"s", b"mtllib"):
        orders += [(int(np.searchsorted(f, k)), word.decode(), t.line(k)[len(word):].strip()) for k in t.starts(word)]
    maker = t.line(0) if at == 0 and len(t.first) else ""
    return P, uv, N, sizes, corner, back, sorted(orders, key=lambda q: q[0]), maker


@careful
def obj(data, path):
    data = data.replace(b"\r", b"\n") if b"\n" not in data else data
    data = re.sub(rb"\\\r?\n", b" ", data) if b"\\\n" in data or b"\\\r\n" in data else data
    read = together(lambda q: words(data, *q), pieces(data))
    counts = np.array([[len(r[k]) for k in (0, 1, 2)] for r in read]).reshape(-1, 3)
    before = np.cumsum(counts, 0)-counts
    corner = []
    for r, base in zip(read, before):
        at = r[4]
        corner.append(np.where(at > 0, at-1, np.where(at < 0, at+base+r[5], -1)) if r[5] is not None else at-1)
    sizes = np.concatenate([r[3] for r in read] or [np.empty(0, "i4")])
    corner = np.concatenate(corner or [np.empty((0, 3), "i8")])
    if not len(corner):
        raise Broken("There is no surface to see in this file: it has no faces")
    plain = all(r[0].shape[1] == 3 or not len(r[0]) for r in read)
    P = np.concatenate([r[0][:, :3] for r in read])
    ink = None if plain or any(r[0].shape[1] == 3 and len(r[0]) for r in read) else np.concatenate([r[0][:, 3:] for r in read if len(r[0])])
    uv, N = (np.concatenate([r[k] for r in read]) for k in (1, 2))
    if corner[:, 0].min() < 0 or corner[:, 0].max() >= len(P) or not np.isfinite(P).all():
        raise Broken("The file is damaged: a face uses a point that is not there")
    points = corner[:, 0].astype("i4")

    def layer(table, k):
        """A row of a table for every corner, or None when some have none."""
        at = corner[:, k]
        good = (at >= 0) & (at < len(table))
        return table[at] if good.all() else np.where(good[:, None], table[np.where(good, at, 0)], np.float32(np.nan)) if good.any() else None

    places, normals = layer(uv, 1), layer(N, 2)
    # Which part, material and smoothing group every face has.
    begin, now, runs, books = np.cumsum([0]+[len(r[3]) for r in read]), {"o": "", "g": "", "usemtl": None, "s": None}, {}, []
    for r, b in zip(read, begin):
        for k, word, name in r[6]:
            if word == "mtllib":
                books.append(name)
                continue
            if word == "s":
                name = int(name) if re.fullmatch(r"\d{1,9}", name) else 0
            now[word] = name
            if word == "o":
                now["g"] = ""
            runs[b+k] = dict(now)                   # the last word before a face holds
    at = sorted({0, *runs})
    said, long = [runs.get(k, {"o": "", "g": "", "usemtl": None, "s": None}) for k in at], np.diff(at+[len(sizes)])
    stated = {q["s"] for q, n in zip(said, long) if n}
    # One group for everything says nothing about its edges. Anything else a file says about them holds.
    smooth = np.repeat(np.array([q["s"] or 0 for q in said]), long) if len(stated-{None}) > 1 or stated == {0} else None
    keys = [(q["g"] if q["g"] not in ("", "default", "off") else q["o"], q["usemtl"]) for q, n in zip(said, long)]
    used = list(dict.fromkeys(k for k, n in zip(keys, long) if n))
    split = 1 < len({name for name, _ in used}) and len(used) <= MOST
    if not split:
        keys = [(None, m) for _, m in keys]
        used = list(dict.fromkeys(k for k, n in zip(keys, long) if n))
    table = {k: i for i, k in enumerate(used)}
    slots = np.repeat(np.repeat(np.array([table.get(k, 0) for k in keys]), long), sizes).astype("i4") if len(used) > 1 else None
    alike = [name for name, _ in used]
    names = [(name or path.stem)+(f".{m}" if m and alike.count(name) > 1 else "") for name, m in used] if split else None

    maker = next((r[7] for r in read), "")
    notes, book = [], {}
    for name in dict.fromkeys(books):
        near = (path.parent/name.replace("\\", "/"), path.parent/PureWindowsPath(name).name, path.with_suffix(".mtl"))
        for where in near:
            where = where.resolve()
            if not where.is_relative_to(path.parent.resolve()): continue
            beside.asked.add(where)
            if where.is_file():
                book.update(materials(where.read_bytes().decode("utf-8", "replace"), "blender" in maker.lower()))
                break
        else:
            notes.append(f"Its materials are in {name[:80]}, which is not beside it. Put it there and bring the model again")
    worn = {m: m for _, m in used if m is not None}
    form = Form(P, points, sizes, normals=normals, groups=smooth, soft=SMOOTH if smooth is None else None, sheets={} if places is None else {"": places},
                colors=None if ink is None else np.column_stack((ink if ink.max(initial=0) <= 1 else ink/255, np.ones(len(ink), "f4")))[points], slots=slots)
    return Found(1, "obj", maker.lstrip("# "), LYING, materials=worn, look=lambda key, shelf: look(book.get(key), shelf, ink is not None), notes=notes, unit="metres",
                 **alone(path.stem, lambda: form, [m for _, m in used], names))


def materials(text, blender):
    """The materials of an .mtl file by name, as the words of its lines."""
    out, now = {}, {"blender": blender}
    for line in text.splitlines():
        word, _, rest = line.strip().partition(" ")
        if word.lower() == "newmtl":
            now = out[rest.strip()] = {"blender": blender}
        elif word and word[0] != "#":
            now[word.lower()] = rest.strip()
    return out


def look(mat, shelf, inked):
    """What an .mtl file says about one material. It names each picture after what it changes."""
    if mat is None:
        return dict(pictures={}, missing=[], color=np.ones(3) if inked else np.full(3, .5), opacity=1., rough=.65, metal=0., glow=np.zeros(3), bright=np.ones(3))

    def said(word, other, count=1):
        found = re.findall(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?", mat.get(word, ""))
        return np.array(found[:count] if len(found) >= count else found[:1]*count if found else [other]*count, float)

    pictures, missing, scale = {}, [], (np.eye(2), np.zeros(2))
    for use, marks in (("base", ("map_kd",)), ("normal", ("norm", "map_bump", "bump")), ("rough", ("map_pr",)), ("gloss", ("map_ns",)), ("metal", ("map_pm",)), ("glow", ("map_ke",)), ("opacity", ("map_d",))):
        rest = next((mat[m] for m in marks if mat.get(m)), None)
        if rest is None:
            continue
        lies = {}
        words = r"((?:\s+(?:on|off|[-+.\deE]+(?=\s)|[rgbmlz](?=\s)|sphere|cube_\w+)){1,%d})\s+(.+)"
        # How it lies comes before its name, which can start with a number too, so no option takes more words than it has.
        while m := re.match(r"-([ost])"+words % 3, rest) or re.match(r"-(mm)"+words % 2, rest) or re.match(r"-(\w+)"+words % 1, rest):
            lies[m[1]], rest = [float(x) for x in re.findall(r"(?<!\S)[-+]?\.?\d[\d.]*(?:[eE][-+]?\d+)?(?!\S)", m[2])], m[3]
        name = rest.strip().strip('"').replace("<UDIM>", "1001")
        if use == "base" and lies:
            size, move = (np.array([*lies.get(k, ()), *[other]*2][:2] if len(lies.get(k, ())) != 1 else lies[k]*2) for k, other in (("s", 1.), ("o", 0.)))
            scale = np.diag(size), move
        source = shelf.find([name])
        name = PureWindowsPath(name).name
        if source is None:
            missing.append((use, name))
        else:
            pictures[use] = (source, name)
    color, glow = np.clip(said("kd", .8, 3), 0, 1), said("ke", 0., 3)
    shine = said("ns", -1.)[0]
    rough = said("pr", 1-np.sqrt(np.clip(shine, 0, 1000)/1000) if mat["blender"] else np.sqrt(2/(max(shine, 0)+2)))[0] if shine >= 0 or "pr" in mat else .65
    opacity = said("d", 1-said("tr", 0.)[0])[0]
    return dict(pictures=pictures, missing=missing, color=color if mat["blender"] else straight(color), opacity=opacity if .004 < opacity < 1 else 1., rough=float(rough), metal=float(said("pm", 0.)[0]),
                glow=glow, bright=np.ones(3), scale=scale)


# ---- .stl ---------------------------------------------------------------------------------
def joined(P):
    """Points that are the same as one, in the order they come, and which of them each was."""
    bits = (P+np.float32(0)).view("<u4").astype("u8")
    with np.errstate(over="ignore"):
        h = (bits[:, 0]*np.uint64(0x9E3779B97F4A7C15)) ^ (bits[:, 1]*np.uint64(0xC2B2AE3D27D4EB4F))
        h = (h ^ (h >> np.uint64(29)))*np.uint64(0xBF58476D1CE4E5B9) ^ (bits[:, 2]*np.uint64(0x94D049BB133111EB))
        h ^= h >> np.uint64(31)
        h *= np.uint64(0x9E3779B97F4A7C15)
    del bits
    first = np.empty(len(P), "i4")
    piles = 1 if len(P) < BATCH else 64
    pile = (h >> np.uint64(58)).astype("u1")

    def pick(k):
        own = np.flatnonzero(pile == k) if piles > 1 else np.arange(len(h))
        _, one, went = np.unique(h[own], return_index=True, return_inverse=True)
        first[own] = own[one][went]

    together(pick, list(range(piles)))
    new = first == np.arange(len(P), dtype="i4")
    return P[new], (np.cumsum(new, dtype="i4")-1)[first]


def corners(P, name, maker, unit, size):
    """A file that is a heap of triangles, three points each."""
    if not len(P):
        raise Broken("There is no surface to see in this file: it has no faces")
    if not np.isfinite(P).all():
        raise Broken("The file is damaged: a point is nowhere")
    P, points = joined(P)
    form = Form(P, points, np.full(len(points)//3, 3, "i4"), soft=SMOOTH)
    return Found(1, "stl", maker, np.diag([size, size, size, 1.]), materials={}, look=bare(.5), unit=unit, **alone(name, lambda: form))


def bare(grey):
    return lambda key, shelf: dict(pictures={}, missing=[], color=np.full(3, grey), opacity=1., rough=.65, metal=0., glow=np.zeros(3), bright=np.ones(3), exact=True)


@careful
def stl(data, path):
    count = int.from_bytes(data[80:84], "little")
    if len(data) >= 84 and len(data) == 84+50*count or not (data[:512].lstrip()[:5].lower() == b"solid" and b"facet" in data[:4096].lower()):
        if len(data) < 84 or 84+50*count > len(data):
            raise Broken("The file is damaged or not complete: it has fewer triangles than it says" if len(data) >= 84 else "This is not an .stl file, or it is not complete")
        rows = np.frombuffer(data, [("n", "<f4", 3), ("p", "<f4", (3, 3)), ("more", "<u2")], count, 84)
        return corners(rows["p"].reshape(-1, 3), path.stem, "", "millimetres", .001)

    def read(piece):
        t = Text(data, *piece)
        lines = np.sort(np.concatenate([t.starts(w) for w in (b"vertex", b"VERTEX", b"Vertex")]))
        return t.rows(lines, 1, 3, "points").astype("f4")

    P = np.concatenate(together(read, pieces(data)))
    if len(P) % 3 or not re.search(rb"end\s*solid", data[-4096:], re.I):
        raise Broken("The file is damaged or not complete: it stops before its end")
    return corners(P, path.stem, "", "millimetres", .001)


# ---- .ply ---------------------------------------------------------------------------------
TYPES = {"char": "i1", "uchar": "u1", "short": "i2", "ushort": "u2", "int": "i4", "uint": "u4", "float": "f4", "double": "f8",
         "int8": "i1", "uint8": "u1", "int16": "i2", "uint16": "u2", "int32": "i4", "uint32": "u4", "float32": "f4", "float64": "f8"}


@careful
def ply(data, path):
    if data[:3] != b"ply":
        raise Broken("This is not a .ply file")
    stop = re.search(rb"\nend_header[ \t]*\r?\n", data[:1 << 20])
    if not stop:
        raise Broken("The file is damaged: its header does not end")
    way, parts, maker = "", [], ""
    for line in data[:stop.start()].decode("ascii", "replace").splitlines()[1:]:
        w = line.split()
        if w[:1] == ["format"]:
            way = w[1]
        elif w[:1] == ["comment"] and "created by" in line.lower():
            maker = line[8:]
        elif w[:1] == ["element"]:
            if not 0 <= int(w[2]) <= len(data):
                raise Broken("The file is damaged or not complete: it ends too early")
            parts.append((w[1], int(w[2]), []))
        elif w[:1] == ["property"]:
            parts[-1][2].append((w[-1], TYPES[w[2]], TYPES[w[3]]) if w[1] == "list" else (w[-1], None, TYPES[w[1]]))
    if way not in ("ascii", "binary_little_endian", "binary_big_endian"):
        raise Broken("The file is damaged: it does not say how its numbers are written")
    read = written if way == "ascii" else packed
    found = read(data, stop.end(), parts, ">" if way.endswith("big_endian") else "<")
    points = found.get("vertex", {})
    if not {"x", "y", "z"} <= set(points):
        raise Broken("The file is damaged: its points have no place")
    sizes, corner = next((v for k, v in found.get("face", {}).items() if k in ("vertex_indices", "vertex_index")), (np.empty(0, "i4"), np.empty(0, "i4")))
    if not len(corner):
        raise Broken("This file holds a Gaussian splat, not a surface. Export a mesh instead" if "f_dc_0" in points else
                     "This file holds only points, not a surface. Make a mesh from them where they were scanned, and export that")
    three = lambda *names: np.stack([points[n].astype("f4") for n in names], 1) if set(names) <= set(points) else None
    P, N = three("x", "y", "z"), three("nx", "ny", "nz")
    if corner.min() < 0 or corner.max() >= len(P) or not np.isfinite(P).all():
        raise Broken("The file is damaged: a face uses a point that is not there")
    ink = None
    for names in (("red", "green", "blue"), ("diffuse_red", "diffuse_green", "diffuse_blue"), ("r", "g", "b")):
        if ink is None and (ink := three(*names)) is not None:
            kind = points[names[0]].dtype
            ink = np.column_stack((ink/np.float32(np.iinfo(kind).max if kind.kind in "iu" else 1), np.ones(len(ink), "f4")))
    good = N is not None and np.isfinite(N).all() and N.any()
    if good and (sizes == 3).all():
        form = Form(P, tri=corner.reshape(-1, 3), normals=N, colors=ink)
    else:
        form = Form(P, corner, sizes, normals=N[corner] if good else None, soft=SMOOTH, colors=None if ink is None else ink[corner])
    return Found(1, "ply", maker, UPRIGHT, materials={}, look=bare(.5 if ink is None else 1.), unit="metres", **alone(path.stem, lambda: form))


def written(data, at, parts, _):
    """The elements of a file saved as text, one on each line."""
    read = together(lambda q: Text(data, *q), pieces(data, at))
    out, begin = {}, 0
    lines = np.cumsum([0]+[len(t.first) for t in read])
    for name, count, props in parts:
        if begin+count > lines[-1]:
            raise Broken("The file is damaged or not complete: it ends too early")

        def some(k):
            t, own = read[k], np.arange(max(begin, lines[k]), min(begin+count, lines[k+1]))-lines[k]
            if not len(own) or name not in ("vertex", "face"):
                return None
            if name == "vertex":
                return t.rows(own, 0, len(props), "points")
            ahead = np.zeros(len(own), int)
            for prop, many, _ in props:
                if not many:
                    ahead += 1
                    continue
                if (ahead >= t.count[own]).any():
                    raise Broken("The file is damaged: a face is missing a list")
                at = t.first[own]+ahead
                sizes = values(t.text, t.start[at], t.end[at])
                if not ((sizes >= 0) & (sizes < 1 << 20) & (sizes == np.floor(sizes))).all() or (t.count[own] < ahead+1+sizes).any():
                    raise Broken("The file is damaged: a face has fewer corners than it says")
                sizes = sizes.astype("i4")
                if prop in ("vertex_indices", "vertex_index"): break
                ahead += 1+sizes
            else: return None
            word = np.repeat(at+1-(np.cumsum(sizes)-sizes), sizes)+np.arange(sizes.sum())
            corner = values(t.text, t.start[word], t.end[word])
            if not (np.abs(corner) < 1 << 31).all():
                raise Broken("The file is damaged: a face is not made of whole numbers")
            return sizes, corner.astype("i4")

        got = [g for g in together(some, list(range(len(read)))) if g is not None]
        if name == "vertex" and got:
            table = np.concatenate(got)
            out[name] = {p: table[:, k].astype(kind) for k, (p, _, kind) in enumerate(props)}
        elif name == "face" and got:
            out[name] = {"vertex_indices": tuple(np.concatenate(c) for c in zip(*got))}
        begin += count
    return out


def packed(data, at, parts, order):
    """The elements of a binary file."""
    out = {}
    for name, count, props in parts:
        own = out.setdefault(name, {})
        if not any(many for _, many, _ in props):
            kind = np.dtype([(f"{k}", order+t) for k, (_, _, t) in enumerate(props)])
            if at+count*kind.itemsize > len(data):
                raise Broken("The file is damaged or not complete: it ends too early")
            rows = np.frombuffer(data, kind, count, at)
            own.update({p: rows[f"{k}"].astype(t) for k, (p, _, t) in enumerate(props)})
            at += count*kind.itemsize
            continue
        if name not in ("vertex", "face") and "face" in out and "vertex" in out:
            break
        # Most files have the same number of corners on every face, so all rows are as long as the first.
        def row(sizes):
            return np.dtype([x for k, ((_, many, t), n) in enumerate(zip(props, sizes)) for x in ([(f"n{k}", order+many)] if many else [])+[(f"{k}", order+t, (n,) if many else ())]])

        def first(at):
            sizes = []
            for _, many, t in props:
                n = 1
                if many:
                    n = int(np.frombuffer(data, order+many, 1, at)[0])
                    if not 0 <= n < 1 << 20:
                        raise Broken("The file is damaged: a face has a number of corners that cannot be")
                    at += np.dtype(many).itemsize
                sizes.append(n)
                at += n*np.dtype(t).itemsize
            return sizes

        if not count:
            continue
        sizes = first(at)
        kind = row(sizes)
        rows = np.frombuffer(data, kind, count, at) if at+count*kind.itemsize <= len(data) else None
        if rows is not None and all((rows[f"n{k}"] == sizes[k]).all() for k, (_, many, _) in enumerate(props) if many):
            own.update({p: (np.full(count, sizes[k], "i4"), rows[f"{k}"].reshape(-1).astype("i4")) for k, (p, many, t) in enumerate(props) if many and t[0] != "f"})
            at += count*kind.itemsize
            continue
        got, at = uneven(data, at, count, props, order)
        own.update(got)
        if "face" in out and "vertex" in out:
            break
    return out


def uneven(data, at, count, props, order):
    """Rows of different lengths. Each says where the next begins. Keep only the face indices."""
    steps, skip = [], 0
    for k, (name, many, t) in enumerate(props):
        size = np.dtype(t).itemsize
        if many:
            steps.append((name in ("vertex_indices", "vertex_index") and k, skip, np.dtype(many).itemsize, size))
            skip = 0
        else:
            skip += size
    big, begin, end, own = "big" if order == ">" else "little", np.empty(count, "i8"), len(data), None
    for i in range(count):
        for k, ahead, head, size in steps:
            at += ahead
            if k is not False:
                begin[i], own = at, (k, head, size)
            at += head+size*int.from_bytes(data[at:at+head], big)
        at += skip
        if at > end:
            raise Broken("The file is damaged or not complete: it ends too early")
    if own is None:
        return {}, at
    k, head, size = own
    every = np.frombuffer(data, "u1")
    sizes = every[begin[:, None]+np.arange(head)].reshape(-1).view(order+props[k][1]).astype("i4")
    place = np.repeat(begin+head-size*(np.cumsum(sizes, dtype="i8")-sizes), sizes)+size*np.arange(sizes.sum(dtype="i8"))
    corner = np.empty((len(place), size), "u1")
    for b in range(size):
        corner[:, b] = every[place+b]
    return {props[k][0]: (sizes, corner.reshape(-1).view(order+props[k][2]).astype("i4"))}, at
