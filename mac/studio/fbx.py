"""Read an .fbx file: its objects, how they are linked, and their numbers.

Binary and text files from FBX 6.0 (2004) to 7.7. The file is data. Nothing in
it is run, and every length it states is checked against what is really there.
"""
import base64
from pathlib import Path, PureWindowsPath
import re
import struct
import zlib

import numpy as np

from .found import Broken, Drawn, Form, Found, clip, held, turn
from .paint import straight, told

MAGIC = b"Kaydara FBX Binary  \x00"
SCALARS = {b"Y": "<h", b"C": "<B", b"B": "<B", b"I": "<i", b"F": "<f", b"D": "<d", b"L": "<q"}
ARRAYS = {b"f": "<f4", b"d": "<f8", b"l": "<i8", b"i": "<i4", b"b": "u1", b"c": "u1"}
DEEP, LARGE = 48, 1 << 33
TICKS = 46186158000


class Array:
    """Numbers of a node, unpacked the first time somebody asks for them."""
    __slots__ = ("kind", "count", "packed", "raw", "made")

    def __init__(self, kind, count, packed, raw):
        self.kind, self.count, self.packed, self.raw, self.made = kind, count, packed, raw, None

    def numbers(self):
        if self.made is None:
            size = self.count*np.dtype(self.kind).itemsize
            if size > LARGE:
                raise Broken("An array in this file is larger than 8 GB")
            raw = self.raw
            if self.packed:
                try:
                    raw = zlib.decompressobj().decompress(raw, size) if size else b""
                except zlib.error:
                    raise Broken("The file is damaged: an array cannot be unpacked") from None
            if len(raw) < size:
                raise Broken("The file is damaged: an array ends too early")
            self.made = np.frombuffer(raw, self.kind, self.count)
        return self.made


class Node:
    """One entry of the file: a name, some values and the entries inside it."""
    __slots__ = ("name", "values", "inside")

    def __init__(self, name, values=None, inside=None):
        self.name, self.values, self.inside = name, values or [], inside or []

    def get(self, name):
        return next((n for n in self.inside if n.name == name), None)

    def all(self, name):
        return [n for n in self.inside if n.name == name]

    def value(self, name, other=None):
        node = self.get(name)
        return node.values[0] if node is not None and node.values else other

    def numbers(self, name, kind=None):
        """The array called `name`. Files before 7.0 and some exporters write it as loose values."""
        node = self.get(name)
        if node is None or not node.values:
            return None
        first = node.values[0]
        if isinstance(first, Array):
            found = first.numbers()
        elif isinstance(first, (int, float)):
            found = np.array([v for v in node.values if isinstance(v, (int, float))])
        else:
            return None
        return found if kind is None else found.astype(kind)


def binary(data):
    version = struct.unpack_from("<I", data, 23)[0]
    head, wide = ("<QQQB", 25) if version >= 7500 else ("<IIIB", 13)
    total = len(data)

    def values(at, count, end):
        found = []
        for _ in range(count):
            if at >= end:
                raise Broken("The file is damaged: an entry has fewer values than it says")
            code = data[at:at+1]
            at += 1
            if code in SCALARS:
                one = struct.unpack_from(SCALARS[code], data, at)[0]
                found.append(chr(one) if code == b"C" and one > 32 else one)      # a letter, or yes and no
                at += struct.calcsize(SCALARS[code])
            elif code in ARRAYS:
                count_, packed, size = struct.unpack_from("<III", data, at)
                at += 12
                size = size if packed else count_*np.dtype(ARRAYS[code]).itemsize
                if at+size > end:
                    raise Broken("The file is damaged: an array runs past its entry")
                found.append(Array(ARRAYS[code], count_, packed, data[at:at+size]))
                at += size
            elif code in (b"S", b"R"):
                size = struct.unpack_from("<I", data, at)[0]
                at += 4
                if at+size > end:
                    raise Broken("The file is damaged: a text runs past its entry")
                raw = bytes(data[at:at+size])
                found.append(raw.decode("utf-8", "replace") if code == b"S" else raw)
                at += size
            else:
                raise Broken(f"The file is damaged: unknown value type {code!r}")
        return found

    def entry(at, deep):
        if at+wide > total or deep > DEEP:
            raise Broken("The file is damaged or not complete")
        end, count, size, letters = struct.unpack_from(head, data, at)
        if end == 0:
            return None, at+wide
        first = at+wide+letters
        if not first+size <= end <= total:
            raise Broken("The file is damaged or not complete")
        node = Node(bytes(data[at+wide:first]).decode("utf-8", "replace"), values(first, count, first+size))
        at = first+size
        while at < end:
            child, at = entry(at, deep+1)
            if child is None:
                break
            node.inside.append(child)
        return node, end

    root, at = Node(""), 27
    while at+wide <= total:
        node, at = entry(at, 0)
        if node is None:
            break
        root.inside.append(node)
    return version, root


TOKEN = re.compile(rb'(?:\s|;[^\n]*\n)*(?:"([^"]*)"|([A-Za-z_][\w|]*):|\*(\d+)|([-+.\d][^\s,{}]*)|([A-Za-z_]\w*)|([,{}]))')


def text(data):
    """The same tree from a file saved as text."""
    root = Node("")
    open_, last, at, expect = [root], None, 0, None
    size = len(data)
    while True:
        m = TOKEN.match(data, at)
        if not m:
            if re.sub(rb";[^\n]*", b"", data[at:]).strip():
                line = data.count(b"\n", 0, at)+1
                raise Broken(f"The file is damaged near line {line}")
            break
        at = m.end()
        words, name, count, number, bare, sign = m.groups()
        if name is not None:
            if name == b"a" and expect is not None:
                # `Vertices: *24 { a: 1,2,3 }` holds the numbers of the entry around it.
                close = data.find(b"}", at)
                if close < 0:
                    raise Broken("The file is damaged: an array does not end")
                raw = data[at:close]
                real = re.search(rb"[.eEnN]", raw)
                try:
                    found = np.array(raw.split(b","), "f8") if raw.strip() else np.empty(0)
                except ValueError:
                    raise Broken("The file is damaged: an array holds something that is not a number") from None
                if len(found) != expect:
                    raise Broken("The file is damaged: an array ends too early")
                whole = Array("<f8" if real else "<i8", len(found), 0, b"")
                whole.made = found if real else np.array(raw.split(b","), "i8") if raw.strip() else np.empty(0, "i8")
                open_[-1].values = [whole]
                at, expect = close, None
                continue
            last = Node(name.decode())
            open_[-1].inside.append(last)
        elif words is not None:
            if last is not None:
                last.values.append(words.decode("utf-8", "replace").replace("&quot;", '"'))
        elif number is not None:
            if last is not None:
                try:
                    last.values.append(int(number) if re.fullmatch(rb"[-+]?\d+", number) else float(number))
                except ValueError:
                    raise Broken(f"The file is damaged: {number[:20]!r} is not a number") from None
        elif bare is not None:
            if last is not None:
                last.values.append(bare.decode())
        elif count is not None:
            expect = int(count)
        elif sign == b"{":
            if last is None or len(open_) > DEEP:
                raise Broken("The file is damaged: a bracket opens nothing")
            open_.append(last)
            last = None
        elif sign == b"}":
            if len(open_) == 1:
                raise Broken("The file is damaged: a bracket closes nothing")
            open_.pop()
            last = expect = None
        if at >= size:
            break
    header = root.get("FBXHeaderExtension")
    return int(header.value("FBXVersion", 0)) if header else 0, root


def lift(root):
    """A file from before 2011 told the way later ones are. They linked things by name, kept a mesh inside its
    node and wrote a whole animation curve as one long line."""
    objects, links, ids = Node("Objects"), Node("Connections"), {}
    count = [1 << 40]

    def fresh():
        count[0] += 1
        return count[0]

    def add(kind, name, sort, inside=()):
        objects.inside.append(Node(kind, [fresh(), name, sort], list(inside)))
        return objects.inside[-1]

    def link(child, parent, where=None):
        links.inside.append(Node("C", ["OO" if where is None else "OP", child, parent]+([] if where is None else [where])))

    def renamed(node):
        table = Node("Properties70", [], [Node("P", [p.values[0], p.values[1] if len(p.values) > 1 else "", ""]+p.values[2:])
                                          for p in node.inside if p.name == "Property" and p.values and isinstance(p.values[0], str)])
        return table

    world, meshes, shapes, wears, pictures = root.get("GlobalSettings"), {}, {}, {}, []
    for node in (root.get("Objects") or Node("")).inside:
        node.inside = [renamed(n) if n.name == "Properties60" else n for n in node.inside]
        if node.name == "GlobalSettings":
            world = node
        words = [v for v in node.values if isinstance(v, str)]
        if node.name not in ("Model", "Material", "Texture", "Video", "Deformer") or not words:
            continue
        name, sort = words[0], words[1] if len(words) > 1 else ""
        made = add(node.name, name, sort, node.inside)
        ids[name] = made.values[0]
        if node.name == "Texture":
            pictures.append(name)
        if node.name == "Model" and node.get("Vertices") is not None:
            geo = add("Geometry", name, "Mesh", node.inside)
            meshes[name] = geo.values[0]
            made.values[2], made.inside = "Mesh", [n for n in node.inside if n.name == "Properties70"]
            link(geo.values[0], made.values[0])
            usual = settings(made)
            for q in node.all("Shape"):
                if not q.values or not isinstance(q.values[0], str):
                    continue
                if name not in shapes:
                    shapes[name] = {"": add("Deformer", name, "BlendShape").values[0]}
                    link(shapes[name][""], geo.values[0])
                amount = next((v for v in usual.get(q.values[0], [])[:1] if isinstance(v, (int, float))), 0)
                channel = add("Deformer", q.values[0], "BlendShapeChannel", [Node("Properties70", [], [Node("P", ["DeformPercent", "Number", "", "A", amount])])])
                shape = add("Geometry", q.values[0], "Shape", q.inside)
                link(channel.values[0], shapes[name][""])
                link(shape.values[0], channel.values[0])
                shapes[name][q.values[0]] = channel.values[0]

    pairs = []
    for c in (root.get("Connections") or Node("")).inside:
        words = [v for v in c.values if isinstance(v, str)]
        if len(words) < 3:
            continue
        child, parent, where = words[1], words[2], words[3] if len(words) > 3 else None
        if child not in ids:
            continue
        if parent in meshes and ids[child] in {o.values[0] for o in objects.inside if o.name == "Deformer"}:
            link(ids[child], meshes[parent])
        elif child in pictures and parent in meshes and where is None:
            pairs.append((child, parent))                        # told below, once every material is known
        else:
            if parent in meshes:
                wears.setdefault(parent, []).append(child)
            link(ids[child], ids.get(parent, 0), where)
    kinds = {o.values[0]: o.name for o in objects.inside}
    spoken = {c.values[2] for c in links.inside if kinds.get(c.values[1]) == "Texture"}
    for mesh in dict.fromkeys(m for _, m in pairs):
        worn = [ids[m] for m in wears.get(mesh, []) if kinds[ids[m]] == "Material"]
        given = list(dict.fromkeys(t for t, m in pairs if m == mesh))
        if not worn:
            worn = [add("Material", mesh, "").values[0]]
            link(worn[0], ids[mesh])
        for k, m in enumerate(worn):
            if m not in spoken:
                spoken.add(m)
                link(ids[given[k] if len(given) == len(worn) else given[0]], m, "DiffuseColor")

    def curve(channel):
        """One curve. A key is a time, a value and letters that tell how it goes on."""
        keys = channel.get("Key")
        row = keys.values if keys is not None else []
        t, v, flags, data, i = [], [], [], [], 0
        number = lambda k: k < len(row) and not isinstance(row[k], str)
        while number(i) and number(i+1):
            t.append(int(row[i]))
            v.append(float(row[i+1]))
            i += 2
            how, slopes, heavy = 4, [0., 0.], [1/3, 1/3]
            if i < len(row) and isinstance(row[i], str):
                letter = row[i]
                i += 1
                if letter == "C":
                    how = 2
                    if i < len(row) and isinstance(row[i], str):
                        how |= 0x100 if row[i] == "n" else 0
                        i += 1
                elif letter == "U":
                    how, mode = 8, row[i] if i < len(row) and isinstance(row[i], str) else "a"
                    i += isinstance(row[i], str) if i < len(row) else 0
                    given = []
                    while number(i) and len(given) < 2 and not (len(given) == 0 and mode in "ad"):
                        given.append(float(row[i]))
                        i += 1
                    how |= 0x400 if len(given) == 2 else 0x100
                    slopes = given if len(given) == 2 else slopes
                    if i < len(row) and isinstance(row[i], str):
                        weigh = {"r": (0,), "l": (1,), "a": (0, 1), "b": (0, 1)}.get(row[i], ())
                        i += 1
                        for side in weigh:
                            if number(i):
                                heavy[side], how = float(row[i]), how | (0x1000000 << side)
                                i += 1
                    if i < len(row) and isinstance(row[i], str):  # how fast it goes, which nothing here needs
                        i += 1
            flags.append(how)
            packed = np.round(np.clip(heavy, 0, 1)*np.float64(9999)).astype("<i2").view("<f4")[0]
            data.append([slopes[0], slopes[1], packed, 0])
        if not t:
            return None
        whole = lambda name, a: Node(name, [_array(a)])
        return add("AnimationCurve", "", "", [whole("KeyTime", np.array(t, "<i8")), whole("KeyValueFloat", np.array(v, "<f4")), whole("KeyAttrFlags", np.array(flags, "<i4")),
                                              whole("KeyAttrDataFloat", np.array(data, "<f4").reshape(-1)), whole("KeyAttrRefCount", np.ones(len(t), "<i4"))])

    def moved(channel, layer, target, where, axes):
        table, curves = [], []
        for slot, inner in axes:
            if inner is None:
                continue
            table.append(Node("P", [slot, "Number", "", "A", inner.value("Default", 0)]))
            if (made := curve(inner)) is not None:
                curves.append((made, slot))
        if curves:
            node = add("AnimationCurveNode", where, "", [Node("Properties70", [], table)])
            link(node.values[0], layer)
            link(node.values[0], target, where)
            for made, slot in curves:
                link(made.values[0], node.values[0], slot)

    for take in (root.get("Takes") or Node("")).all("Take"):
        span = take.get("LocalTime") or take.get("ReferenceTime")
        begin, end = (span.values+[0, 0])[:2] if span is not None else (0, 0)
        stack = add("AnimationStack", take.values[0] if take.values else "Take", "", [Node("Properties70", [], [
            Node("P", ["LocalStart", "KTime", "Time", "", begin]), Node("P", ["LocalStop", "KTime", "Time", "", end])])])
        layer = add("AnimationLayer", "BaseLayer", "")
        link(layer.values[0], stack.values[0])
        for model in take.all("Model"):
            if not model.values or model.values[0] not in ids:
                continue
            target = ids[model.values[0]]
            for channel in model.all("Channel"):
                called = channel.values[0] if channel.values else ""
                inner = {c.values[0]: c for c in channel.all("Channel") if c.values}
                if called == "Transform":
                    for letter, where in (("T", "Lcl Translation"), ("R", "Lcl Rotation"), ("S", "Lcl Scaling")):
                        if letter in inner:
                            each = {c.values[0]: c for c in inner[letter].all("Channel") if c.values}
                            moved(channel, layer.values[0], target, where, [("d|"+a, each.get(a)) for a in "XYZ"])
                elif called == "Visibility":
                    moved(channel, layer.values[0], target, "Visibility", [("d|Visibility", channel)])
                elif called in shapes.get(model.values[0], {}):
                    moved(channel, layer.values[0], shapes[model.values[0]][called], "DeformPercent", [("d|DeformPercent", channel)])
    out = Node("", [], [n for n in root.inside if n.name not in ("Objects", "Connections", "Definitions", "GlobalSettings", "Takes")]+[objects, links])
    if world is not None:
        world.inside = [renamed(n) if n.name == "Properties60" else n for n in world.inside]
        out.inside.append(world)
    return out


def _array(a):
    whole = Array(a.dtype.str, len(a), 0, b"")
    whole.made = a
    return whole


class Thing:
    """An object of the file with its settings. `kind` is what it is and `sort` which one of those."""
    __slots__ = ("id", "kind", "name", "sort", "node", "own", "usual")

    def __init__(self, node, usual):
        self.kind, self.node, self.usual = node.name, node, usual
        self.id = node.values[0]
        name = node.values[1] if len(node.values) > 1 and isinstance(node.values[1], str) else ""
        # Binary files write "Hips\0\1Model" and text files "Model::Hips".
        self.name = name.split("\0")[0] if "\0" in name else name.split("::", 1)[-1]
        self.sort = node.values[2] if len(node.values) > 2 and isinstance(node.values[2], str) else ""
        self.own = settings(node)

    def get(self, name, other=None):
        found = self.own.get(name)
        found = self.usual.get(name) if found is None else found
        return other if found is None else found

    def real(self, name, other=0.):
        found = self.get(name)
        return float(found[0]) if found and isinstance(found[0], (int, float)) else other

    def three(self, name, other=(0., 0., 0.)):
        found = self.get(name)
        ok = found and len(found) >= 3 and all(isinstance(v, (int, float)) for v in found[:3])
        return np.array(found[:3] if ok else other, float)


def settings(node):
    table = node.get("Properties70")
    if table is None:
        return {}
    return {p.values[0]: p.values[4:] for p in table.inside if p.name == "P" and p.values and isinstance(p.values[0], str)}


class File:
    def __init__(self, data):
        if data[:21] == MAGIC:
            if len(data) < 40:
                raise Broken("The file is damaged or not complete")
            self.version, root = binary(memoryview(data))
            self.form = "binary"
        elif b"FBXHeaderExtension" in data[:4096] or data[:200].lstrip().startswith(b"; FBX"):
            self.version, root = text(data)
            self.form = "text"
        else:
            raise Broken("This is not an .fbx file")
        if self.version < 6000:
            raise Broken(f"This is an FBX {self.version/1000:.1f} file from before 2004. Open it in Autodesk's free FBX Converter and save it as FBX 2013 or later")
        if self.version < 7000:
            root = lift(root)
        self.root = root
        header = root.get("FBXHeaderExtension")
        self.maker = str(root.value("Creator") or (header.value("Creator") if header else "") or "")
        usual = {}
        for kind in (root.get("Definitions") or Node("")).all("ObjectType"):
            table = kind.get("PropertyTemplate")
            if table is not None and kind.values:
                usual[kind.values[0]] = settings(table)
        self.things = {}
        for node in (root.get("Objects") or Node("")).inside:
            if node.values and isinstance(node.values[0], int):
                self.things[node.values[0]] = Thing(node, usual.get(node.name, {}))
        self.above, self.below = {}, {}
        for c in (root.get("Connections") or Node("")).inside:
            if len(c.values) < 3 or not all(isinstance(v, int) for v in c.values[1:3]):
                continue
            child, parent, where = c.values[1], c.values[2], c.values[3] if len(c.values) > 3 else ""
            self.above.setdefault(child, []).append((parent, where))
            self.below.setdefault(parent, []).append((child, where))
        world = root.get("GlobalSettings")
        self.world = settings(world) if world is not None else {}

    def of(self, kind):
        return [t for t in self.things.values() if t.kind == kind]

    def under(self, thing, kind=None):
        """What is linked to a thing, with the setting it is linked to."""
        id_ = thing if isinstance(thing, int) else thing.id
        return [(self.things[c], where) for c, where in self.below.get(id_, ())
                if c in self.things and (kind is None or self.things[c].kind == kind)]

    def over(self, thing, kind=None):
        return [(self.things[p], where) for p, where in self.above.get(thing.id, ())
                if p in self.things and (kind is None or self.things[p].kind == kind)]

    def setting(self, name, other):
        found = self.world.get(name)
        return found[0] if found and isinstance(found[0], (int, float)) else other


def content(video):
    """The picture packed into the file, or None."""
    node = video.node.get("Content")
    if node is None or not node.values:
        return None
    raw = node.values[0]
    if isinstance(raw, str):
        try:
            raw = base64.b64decode("".join(v for v in node.values if isinstance(v, str)), validate=False)
        except ValueError:
            return None
    return raw if isinstance(raw, bytes) and len(raw) > 16 else None


# ---- what model.py asks for -------------------------------------------------------------
def role(where):
    """What a picture linked to a setting of a material is for. Every program has its own words."""
    w = where.split("|")[-1].lower().replace("_", "")
    for found, marks in (("normal", ("normal", "bump")), ("glow", ("emis", "emit", "incandes", "selfillum")), ("gloss", ("gloss",)),
                         ("rough", ("rough", "shininess")), ("metal", ("metal", "reflectionfactor")),
                         ("opacity", ("opacity", "transparen", "cutout", "alpha")), ("ao", ("aomap", "occlusion")),
                         ("base", ("diffusecolor", "basecolor", "colormap", "albedo", "diffusemap", "maincolor")), ("base", ("diffuse",))):
        if any(m in w for m in marks):
            return found
    return None


class Source:
    """Where a picture linked in the file really is."""

    def __init__(self, file, texture, shelf):
        if texture.kind == "LayeredTexture":
            inside = file.under(texture, "Texture")
            texture = inside[0][0] if inside else texture
        clips = [v for v, _ in file.under(texture, "Video")]
        paths = [n.value(k) for n in [texture.node, *(v.node for v in clips)] for k in ("RelativeFilename", "FileName", "Filename")]
        self.paths = [p for p in paths if isinstance(p, str) and p]
        self.name = PureWindowsPath(self.paths[0]).name if self.paths else texture.name
        self.raw = next((c for v in clips if (c := content(v))), None)
        self.path = shelf.find(self.paths)
        self.sheet = texture.get("UVSet", [""])[0]
        size, move = texture.three("Scaling", (1, 1, 1)), texture.three("Translation")
        old = texture.node.get("ModelUVScaling"), texture.node.get("ModelUVTranslation")
        if (size[:2] == 1).all() and old[0] is not None and len(old[0].values) > 1:
            size = np.array([*old[0].values[:2], 1.], float)
        if (move[:2] == 0).all() and old[1] is not None and len(old[1].values) > 1:
            move = np.array([*old[1].values[:2], 0.], float)
        self.scale = np.diag(np.where(np.abs(size[:2]) < 1e-9, 1, size[:2])), move[:2]

    @property
    def picture(self):
        return self.raw if self.raw is not None else self.path


def number(thing, *names, other=None):
    """The first of some settings that the file itself gives, by the last word of its name."""
    own = {k.split("|")[-1].lower().replace("_", ""): v for k, v in thing.own.items()}
    for name in names:
        v = own.get(name)
        if v and isinstance(v[0], (int, float)):
            return [float(x) for x in v if isinstance(x, (int, float))]
    return other


def spread(node, data, index, corners, points, faces, width):
    """A layer of a mesh as one row for every corner, or None when it has none."""
    if node is None:
        return None
    values = node.numbers(data, "f4" if data != "Materials" else "i4")
    if values is None or len(values) < width:
        return None
    how = str(node.value("MappingInformationType", "")).lower()
    if how == "bypolygonvertex":
        at = corners
    elif how in ("byvertice", "byvertex", "bycontrolpoint"):
        at = points
    elif how == "bypolygon":
        at = faces
    elif how == "allsame":
        at = np.zeros(len(corners), "i4")
    else:
        return None
    if str(node.value("ReferenceInformationType", "")).lower() in ("indextodirect", "index") and data != "Materials":
        table = node.numbers(index, "i4")
        if table is not None and len(table):
            at = table if at is corners and len(table) == len(at) else np.where(at < len(table), table[np.minimum(at, len(table)-1)], -1)
    values = values[:len(values)//width*width].reshape(-1, width)
    if at is corners and len(values) >= len(at):
        return values[:len(at)]
    if len(values) and at.min(initial=0) >= 0 and at.max(initial=0) < len(values):
        return values[at]
    good = (at >= 0) & (at < len(values))
    return np.where(good[:, None], values[np.where(good, at, 0)], values.dtype.type(0))


def curve(thing, second, packed):
    """The keys of one curve: times, values, how each goes on to the next, and its slopes and weights."""
    t, v = thing.node.numbers("KeyTime", "f8"), thing.node.numbers("KeyValueFloat", "f8")
    if t is None or v is None or not len(t) or len(t) != len(v):
        return None
    flags, count = thing.node.numbers("KeyAttrFlags", "i8"), thing.node.numbers("KeyAttrRefCount", "i8")
    raw = thing.node.get("KeyAttrDataFloat")
    n = len(t)
    f, d = np.full(n, 4), np.zeros((n, 4))
    if flags is not None and count is not None and len(flags) == len(count) and count.sum() == n and (count >= 0).all():
        f = np.repeat(flags, count)
        if raw is not None and raw.values and isinstance(raw.values[0], Array):
            data = raw.values[0].numbers()
            d_ = data.astype("<u4").view("<f4") if packed and data.dtype.kind == "i" else data.astype("f4")
            if len(d_) == 4*len(flags):
                d = np.repeat(d_.reshape(-1, 4), count, 0)
    t = t/second
    order = np.argsort(t, kind="stable")
    t, v, f, d = t[order], np.where(np.isfinite(v[order]), v[order], 0), f[order], d[order]
    gap = np.maximum(np.diff(t, append=t[-1]+1), 1e-9)
    # 0 holds, 1 goes straight, 2 bends, 3 takes the next value at once.
    mode = np.select([(f & 2 > 0) & (f & 0x100 > 0), f & 2 > 0, f & 4 > 0, f & 8 > 0], [3, 0, 1, 2], 1)
    out, into = d[:, 0].astype("f8"), d[:, 1].astype("f8")
    after = np.append(v[1:], v[-1])
    if n > 1:
        # Curves that ease by themselves may leave their slopes for the reader to work out.
        step = (after-v)/gap
        before = np.append(step[0], step[:-1])
        own = (f & 0x100 > 0) & (f & 0x400 == 0)
        wide, last = gap, np.append(gap[0], gap[:-1])
        smooth = np.where(before*step <= 0, 0, (before*last+step*wide)/(last+wide))
        smooth = np.sign(smooth)*np.minimum(np.abs(smooth), 3*np.minimum(np.abs(before), np.abs(step)))
        smooth[0], smooth[-1] = step[0], before[-1]
        bare = own & (out == 0) & (into == 0)
        out, into = np.where(bare, smooth, out), np.where(bare, np.append(smooth[1:], 0), into)
    w = np.ascontiguousarray(d[:, 2].astype("<f4")).view("<i2").reshape(-1, 2)/9999.
    heavy = np.stack((np.where(f & 0x1000000 > 0, w[:, 0], 1/3), np.where(f & 0x2000000 > 0, w[:, 1], 1/3)), 1)
    return t, v, mode, out, into, np.clip(heavy, 1e-4, 1)


def tree(file, models):
    at = {m.id: i for i, m in enumerate(models)}
    above = np.array([next((at[p.id] for p, where in file.over(m, "Model") if not where), -1) for m in models], int)
    seen = np.zeros(len(models), int)
    for i in range(len(models)):                       # a node cannot stand on itself
        k, steps = i, 0
        while k >= 0 and not seen[k]:
            k, steps = above[k], steps+1
            if steps > len(models):
                raise Broken("The file is damaged: two nodes stand on each other")
        k = i
        while k >= 0 and not seen[k]:
            seen[k], k = 1, above[k]
    turned = np.array([bool(m.real("RotationActive")) or "RotationActive" not in m.own and ("PreRotation" in m.own or "PostRotation" in m.own) for m in models], bool)
    three = lambda name, other=(0, 0, 0): np.array([m.three(name, other) for m in models]).reshape(-1, 3)
    enum = lambda name, most: np.array([int(m.real(name, 0)) if 0 <= m.real(name, 0) <= most else 0 for m in models], int)
    return dict(above=above, order=enum("RotationOrder", 5)*turned, how=enum("InheritType", 2), T=three("Lcl Translation"), R=three("Lcl Rotation"), S=three("Lcl Scaling", (1, 1, 1)),
                pre=three("PreRotation")*turned[:, None], post=three("PostRotation")*turned[:, None], Roff=three("RotationOffset"), Rp=three("RotationPivot"), Soff=three("ScalingOffset"), Sp=three("ScalingPivot"))


def axes(file):
    """What takes the file's own units and directions to metres with Z up and the front at -Y.
    A file that says all its directions is taken at its word, also when they are left-handed as in DirectX.
    What it leaves out is chosen so that left stays left."""
    said = lambda name: int(np.sign(file.setting(name+"Sign", 0)))
    up, front = (int(file.setting(k, -1)) for k in ("UpAxis", "FrontAxis"))
    up = up if up in (0, 1, 2) else 1
    if front not in (0, 1, 2) or front == up:
        front = 2 if up == 1 else 1
    B = np.zeros((3, 3))
    B[0, 3-up-front], B[1, front], B[2, up] = said("CoordAxis") or 1, -(said("FrontAxis") or 1), said("UpAxis") or 1
    if np.linalg.det(B) < 0 and not (said("FrontAxis") and said("CoordAxis")):
        B[0 if said("FrontAxis") else 1] *= -1
    size = file.setting("UnitScaleFactor", 1.)
    A = np.eye(4)
    A[:3, :3] = B*(size if size > 0 else 1.)/100
    return A


def square(node, name):
    """A matrix of the file, which writes them by column."""
    v = node.numbers(name, "f8")
    return v.reshape(4, 4).T if v is not None and len(v) == 16 and np.isfinite(v).all() else None


def still(T, R, S):
    """Matrices of the settings that move the shape of a node but not what hangs from it."""
    M = np.zeros((len(T), 4, 4))
    M[:, :3, :3] = turn(R, "XYZ")*S[:, None, :]
    M[:, :3, 3], M[:, 3, 3] = T, 1
    return M


def skins(file, geo, at, points):
    """Which bones hold every point of a shape, as rows of bones and shares, with the matrix of each bone."""
    who, share, bones, binds = [], [], [], []
    for skin, _ in file.under(geo, "Deformer"):
        if skin.sort != "Skin":
            continue
        for cluster, _ in file.under(skin, "Deformer"):
            bone = next((at[b.id] for b, _ in file.under(cluster, "Model")), None)
            index, weight = cluster.node.numbers("Indexes", "i8"), cluster.node.numbers("Weights", "f8")
            if bone is None or index is None or weight is None or len(index) != len(weight):
                continue
            bind, link = square(cluster.node, "Transform"), square(cluster.node, "TransformLink")
            if bind is None:
                if link is None:
                    continue
                bind = np.linalg.inv(link)
            good = (index >= 0) & (index < points) & (weight > 1e-6) & np.isfinite(weight)
            who.append(index[good])
            share.append(weight[good])
            bones.append(bone)
            binds.append(bind)
    if not bones:
        return None
    p, w, b = np.concatenate(who), np.concatenate(share), np.repeat(np.arange(len(bones)), [len(x) for x in who])
    return held(p, w, b, points, len(bones)), np.array(bones), np.array(binds)


def faces(file, geo, points, channels):
    """The face shapes of a mesh: for each its channel, and every step with the points it moves."""
    out = []
    for blend, _ in file.under(geo, "Deformer"):
        if blend.sort != "BlendShape":
            continue
        for channel, _ in file.under(blend, "Deformer"):
            steps = []
            full = channel.node.numbers("FullWeights", "f8")
            for k, (shape, _) in enumerate(file.under(channel, "Geometry")):
                index, move, tilt = shape.node.numbers("Indexes", "i8"), shape.node.numbers("Vertices", "f8"), shape.node.numbers("Normals", "f8")
                if index is None or move is None or len(move) < 3*len(index):
                    continue
                move = move[:3*len(index)].reshape(-1, 3)
                tilt = tilt.reshape(-1, 3) if tilt is not None and len(tilt) == 3*len(index) else np.zeros_like(move)
                good = (index >= 0) & (index < points) & np.isfinite(move).all(1)
                steps.append((float(full[k]) if full is not None and k < len(full) else 100., index[good], move[good], tilt[good]))
            if steps:
                out.append((channels[channel.id], sorted(steps, key=lambda s: s[0])))
    return out


def clips(file, models, channels, second, stem):
    """Every animation of the file, each with all its curves in one table."""
    at = {m.id: i for i, m in enumerate(models)}
    n, out = len(models), []
    first = {"Lcl Translation": 0, "Lcl Rotation": 3, "Lcl Scaling": 6}
    whole = [s.name for s in file.of("AnimationStack")]
    packed = file.form == "text" and file.version >= 7200       # slopes and weights written as the bits of each float
    for stack in file.of("AnimationStack"):
        rows, layers = [], []
        for layer, _ in file.under(stack, "AnimationLayer"):
            if layer.real("Mute"):
                continue
            k = len(layers)
            layers.append((float(np.clip(layer.real("Weight", 100)/100, 0, 1)), int(layer.real("BlendMode", 0)) == 0))
            for node, _ in file.under(layer, "AnimationCurveNode"):
                for thing, where in file.over(node):
                    if thing.id in at and where in first:
                        base, axis = 9*at[thing.id]+first[where], {"d|X": 0, "d|Y": 1, "d|Z": 2}
                    elif thing.id in at and where == "Visibility":
                        base, axis = 9*n+len(channels)+at[thing.id], {"d|Visibility": 0}
                    elif thing.id in channels and where == "DeformPercent":
                        base, axis = 9*n+channels[thing.id], {"d|DeformPercent": 0}
                    else:
                        continue
                    linked = set()
                    for c, slot in file.under(node, "AnimationCurve"):
                        if slot in axis and (keys := curve(c, second, packed)):
                            linked.add(slot)
                            rows.append((base+axis[slot], k, keys))
                    for slot in set(axis)-linked:        # a constant the file did not write as a curve
                        v = node.own.get(slot)
                        if v and isinstance(v[0], (int, float)):
                            rows.append((base+axis[slot], k, tuple(np.array([q]) if not isinstance(q, list) else np.array([q]) for q in (0., float(v[0]), 0, 0., 0., [1/3, 1/3]))))
        if not rows:
            continue
        out.append(clip(stack.name, whole, stem, out, stack.real("LocalStart")/second, stack.real("LocalStop")/second, layers, rows))
    return out


def look(file, thing, shelf):
    """What the file says about one material."""
    blender = "blender" in file.maker.lower()
    found, missing = {}, []
    for t, where in file.under(thing) if thing is not None else ():
        if t.kind not in ("Texture", "LayeredTexture") or not (use := role(where)):
            continue
        s = Source(file, t, shelf)
        if s.picture is None:
            missing.append((use, s.name))
            continue
        if use == "rough" and not blender and "shininess" in where.lower() and (told(Path(s.name).stem)[1] or "gloss") != "rough":
            use = "gloss"
        if use == "base" and "base" in found:
            continue
        found[use] = s
    get = (lambda *names, other=None: number(thing, *names, other=other)) if thing is not None else (lambda *names, other=None: other)
    pbr = get("basecolor", "metalness", "metallic", "roughness", "baseweight") is not None
    color = get("basecolor", "color", other=None) if pbr else None
    if color is None or len(color) < 3:
        color = list(thing.three("DiffuseColor", (.8, .8, .8))*thing.real("DiffuseFactor", 1)) if thing is not None else [.72]*3
    color = np.asarray(color[:3], float)
    if not blender and not pbr:
        color = straight(color)
    opacity = 1.
    if (v := get("opacity")) is not None:
        opacity = v[0]
    elif thing is not None:
        opacity = 1-thing.real("TransparencyFactor", 0)*float(np.mean(thing.three("TransparentColor", (1, 1, 1) if "TransparencyFactor" in thing.own else (0, 0, 0))))
    rough = get("roughness", "specularroughness")
    if rough is None:
        shine = get("shininessexponent", "shininess")
        if shine is None:
            rough = .65
        else:
            rough = 1-np.sqrt(np.clip(shine[0], 0, 100))/10 if blender else np.sqrt(2/(max(shine[0], 0)+2))
    else:
        rough = rough[0]
    metal = get("metalness", "metallic")
    metal = metal[0] if metal is not None else thing.real("ReflectionFactor", 0) if blender and thing is not None else 0.
    glow = thing.three("EmissiveColor")*thing.real("EmissiveFactor", 1) if thing is not None else np.zeros(3)
    if pbr and (e := get("emissioncolor", "emissivecolor", "emissive", "emitcolor")) is not None and len(e) >= 3:
        glow = np.array(e[:3])*(get("emission", "emissionweight", "emissiveintensity", other=[1.])[0])
    k = thing.real("EmissiveFactor", 1) if thing is not None else 1.
    s = found.get("base") or next(iter(found.values()), None)
    more = dict(sheet=s.sheet, scale=s.scale) if s else {}
    return dict(pictures={use: (s.picture, s.name) for use, s in found.items()}, missing=missing, color=color, opacity=opacity if .004 < opacity < 1 else 1.,
                rough=rough, metal=metal, glow=glow, bright=np.full(3, k if k > 0 else 1.), **more)


def form(file, geo, at, channels):
    """The surface of one Geometry with everything its corners carry, or None when there is nothing to see."""
    P, index = geo.node.numbers("Vertices", "f8"), geo.node.numbers("PolygonVertexIndex", "i4")
    if P is None or index is None or len(P) < 9 or len(index) < 3:
        return None
    P = P[:len(P)//3*3].reshape(-1, 3)
    ends = index < 0
    points = np.where(ends, ~index, index)
    if points.max() >= len(P) or not np.isfinite(P).all():
        raise Broken(f"The shape {geo.name or geo.id} is damaged: a face uses a point that is not there")
    stops = (np.flatnonzero(ends)+1).astype("i4")
    sizes = np.diff(stops, prepend=np.int32(0))
    points = points[:stops[-1]] if len(stops) else points[:0]
    corners, whose = np.arange(len(points), dtype="i4"), np.repeat(np.arange(len(sizes), dtype="i4"), sizes)
    layer = lambda node, data, table, width: spread(node, data, table, corners, points, whose, width)
    smooth, sheets = geo.node.get("LayerElementSmoothing"), {}
    groups = smooth.numbers("Smoothing", "i8") if smooth is not None and smooth.value("MappingInformationType") == "ByPolygon" else None
    for node in geo.node.all("LayerElementUV"):
        if (uv := layer(node, "UV", "UVIndex", 2)) is not None:
            sheets[str(node.value("Name", ""))] = uv
    slots = layer(geo.node.get("LayerElementMaterial"), "Materials", "", 1)
    return Form(P, points, sizes, normals=layer(geo.node.get("LayerElementNormal"), "Normals", "NormalsIndex", 3),
                groups=groups if groups is not None and len(groups) == len(sizes) else None, sheets=sheets,
                colors=layer(geo.node.get("LayerElementColor"), "Colors", "ColorIndex", 4), slots=None if slots is None else slots[:, 0],
                skin=skins(file, geo, at, len(P)), looks=faces(file, geo, len(P), channels))


def read(data, path):
    file = File(data)
    header = file.root.get("FBXHeaderExtension")
    other = header.get("OtherFlags") if header is not None else None
    second = 141120000 if file.version >= 8000 and (other is None or other.value("TCDefinition") != 127) else TICKS
    models = file.of("Model")
    if not models:
        raise Broken("There is nothing to see in this file: it has no models")
    at = {m.id: i for i, m in enumerate(models)}
    T = tree(file, models)
    three = lambda name, other=(0, 0, 0): np.array([m.three(name, other) for m in models])
    channels, names, amounts = {}, [], []
    for c in file.of("Deformer"):
        if c.sort == "BlendShapeChannel":
            channels[c.id] = len(channels)
            name = c.name.split(".")[-1]
            names.append(name if name not in names else c.name)
            amounts.append(c.real("DeformPercent"))
    moves = clips(file, models, channels, second, path.stem)
    first = 9*len(models)+len(channels)
    animated = {k-first for c in moves for k in c["channel"] if k >= first}
    visible = np.array([m.real("Visibility", 1.) for m in models])
    dim = {i for i, m in enumerate(models) if "Show" in m.own and not m.own["Show"][0] or visible[i] <= 0 and i not in animated}
    levels, skipped, holders, notes = {}, {}, {}, []
    for i, m in enumerate(models):
        if any(a.sort == "LodGroup" for a, _ in file.under(m, "NodeAttribute")):
            levels[i] = np.flatnonzero(T["above"] == i)[1:].tolist()
        for geo, _ in file.under(m, "Geometry"):
            if geo.sort == "Mesh":
                holders.setdefault(geo.id, []).append(i)
            else:
                skipped[geo.sort or "other"] = skipped.get(geo.sort or "other", 0)+1
    if any(d.sort == "Skin" and str(d.node.value("SkinningType", "")) in ("DualQuaternion", "Blend") for d in file.of("Deformer")):
        notes.append("Made for dual quaternion skinning. Bones bend it the usual way here, so a joint that twists far may look thinner")
    wears = lambda i: [m.id for m, _ in file.under(models[i], "Material")]
    drawn = [Drawn(file.things[k].name, where, lambda geo=file.things[k]: form(file, geo, at, channels), wears) for k, where in holders.items()]
    return Found(file.version, file.form, file.maker, axes(file), [m.name for m in models], T,
                 still(three("GeometricTranslation"), three("GeometricRotation"), three("GeometricScaling", (1, 1, 1))),
                 np.concatenate((np.concatenate((T["T"], T["R"], T["S"]), 1).reshape(-1), np.array(amounts, float), visible)),
                 drawn, {m.id: m.name for m in file.of("Material")}, lambda key, shelf: look(file, file.things.get(key), shelf),
                 shapes=names, clips=moves, dim=dim, levels=levels, skipped=skipped, notes=notes,
                 cameras=[m.name for m in models if m.sort == "Camera"], lights=[m.name for m in models if m.sort == "Light"], closed=False)


def views(data):
    """The cameras and lamps of a file: the number and name of the node each is on, what it is like, and the turn from a camera or lamp
    that looks along -Z with Y up to how this kind of file has them. Whoever wrote it in no unit of light is told so."""
    file, out, sure = File(data), [], True
    for i, m in enumerate(file.of("Model")):
        q = next((a for a, _ in file.under(m, "NodeAttribute") if a.sort in ("Camera", "Light")), None)
        if q is None or m.sort not in ("Camera", "Light"):
            continue
        if q.sort == "Camera":
            wide, high = q.real("AspectWidth", 16), q.real("AspectHeight", 9)
            aspect = wide/high if wide > 0 and high > 0 else 16/9
            film, long = q.real("FilmWidth", .816)*25.4, q.real("FocalLength")
            angle = 2*np.arctan(film/2/long) if long > 0 and film > 0 else np.radians(np.clip(q.real("FieldOfView", 40.), 1, 170))
            if not long and q.real("ApertureMode", 1) == 2:
                angle = 2*np.arctan(np.tan(angle/2)*aspect)
            out.append((i, m.name, {"eye": {"fov": float(2*np.arctan(np.tan(angle/2)/aspect)), "aspect": float(aspect)}}, np.array([[0., 0, -1], [0, 1, 0], [1, 0, 0]])))
        else:
            kind = {1: "sun", 2: "spot"}.get(int(q.real("LightType")), "point")
            strength = max(q.real("Intensity", 100.), 0)/100
            if "Blender" in file.maker:
                strength /= 1 if kind == "sun" else 4*np.pi
            else:
                strength, sure = strength*np.pi, False
            more = {"spread": float(np.clip(q.real("OuterAngle", 45.), 1, 175))} if kind == "spot" else {}
            out.append((i, m.name, {"lamp": {"kind": kind, "color": tuple(np.clip(q.three("Color", (1., 1., 1.)), 0, 1)), "power": float(strength), **more}}, np.array([[1., 0, 0], [0, 0, 1], [0, -1, 0]])))
    return out, sure
