"""Read USD, in its binary form, as text or as a .usdz, into a stage: meshes, materials, bones, shapes, lamps, cameras,
sounds, the sky and how they move.

The files are data. Every place and size they state is checked against what is really there, and the files they name are
only read from the folder of the file that was asked for, or from inside its .usdz. What stays out is told in
`stage.notes`."""
from io import BytesIO
import math
import os
from pathlib import Path
import posixpath
import re
import struct
from urllib.parse import quote
import zipfile
import zlib

import numpy as np
from PIL import Image

from .found import Broken, beside, careful, held, turn
from .glb import TURN, Clip, Piece, Sound, Stage, apart, linear, quaternions, srgb

NEWEST = 14                                              # the last minor version of the binary form this reader was tried with
MISSING = object()                                       # an attribute that says no value of its own. None is one that is blocked
LOCAL, INHERITED, VARIANT, REFERENCED, LOADED, SPECIALIZED = range(6)      # how strong an opinion is, by how it was brought in
MOST = 1 << 30                                           # bytes one list in a file may unpack to
LAYERS = (".usd", ".usda", ".usdc")


class Spec:
    """What one layer says of one prim."""
    __slots__ = ("specifier", "type", "meta", "props", "kids", "variants")

    def __init__(self): self.specifier, self.type, self.meta, self.props, self.kids, self.variants = 1, "", {}, {}, {}, {}


class Prop:
    """What one layer says of one attribute or relationship."""
    __slots__ = ("rel", "type", "default", "samples", "to", "meta")

    def __init__(self, rel=False): self.rel, self.type, self.default, self.samples, self.to, self.meta = rel, "", MISSING, None, {}, {}


class Later:
    """A value of a binary layer that is not unpacked until somebody asks."""
    __slots__ = ("file", "bits")

    def __init__(self, file, bits): self.file, self.bits = file, bits
    def __call__(self): return self.file.value(self.bits)


def real(v): return v() if type(v) is Later else v


class Asset(str):
    """A file a layer names, and the layer that does."""
    def __new__(cls, text, layer): self = str.__new__(cls, text); self.layer = layer; return self


class Layer:
    def __init__(self, where, package=None): self.where, self.package, self.root, self.meta = where, package, Spec(), {}

    @property
    def rate(self): return float(self.meta.get("timeCodesPerSecond") or self.meta.get("framesPerSecond") or 24)


# ---- the binary form --------------------------------------------------------------------------------------------------
def lz4(data, most):
    """One LZ4 block."""
    out, i, end = bytearray(), 0, len(data)
    while i < end:
        token = data[i]; i += 1; long = token >> 4
        if long == 15:
            while True:
                b = data[i]; i += 1; long += b
                if b != 255: break
        if long: out += data[i:i+long]; i += long
        if i >= end: break
        back = data[i] | data[i+1] << 8; i += 2; run = token & 15
        if run == 15:
            while True:
                b = data[i]; i += 1; run += b
                if b != 255: break
        run += 4; at = len(out)-back
        if not back or at < 0 or len(out)+run > most: raise Broken("The file is damaged: a squeezed block points outside itself")
        if back >= run: out += out[at:at+run]
        else: out += (out[at:]*(run//back+1))[:run]
    if i > end or len(out) > most: raise Broken("The file is damaged: a squeezed block is cut short")
    return out


def unsqueeze(data, most):
    """A block as Pixar squeezes it: one LZ4 block, or several with their lengths."""
    if most > MOST or not len(data): raise Broken("The file is damaged: a squeezed block states a size that cannot be")
    pieces = data[0]
    if not pieces: return lz4(data[1:], most)
    out, at = bytearray(), 1
    for _ in range(pieces):
        size = struct.unpack_from("<i", data, at)[0]; at += 4
        if size < 0 or at+size > len(data): raise Broken("The file is damaged: a squeezed block is cut short")
        out += lz4(data[at:at+size], most-len(out)); at += size
    return out


def integers(data, count, wide):
    """A row of whole numbers, kept as the steps from one to the next, each in as few bytes as it needs."""
    if count < 0 or count*wide > MOST or count > 1100*len(data)+64: raise Broken("The file is damaged: a list states a size that cannot be")
    if not count: return np.zeros(0, f"<i{wide}")
    codes_long = (2*count+7)//8; raw = unsqueeze(data, wide+codes_long+count*wide)
    if len(raw) < wide+codes_long: raise Broken("The file is damaged: a list of numbers is cut short")
    packed = np.frombuffer(raw, "u1", codes_long, wide)
    codes = ((packed[:, None] >> np.array([0, 2, 4, 6], "u1")) & 3).reshape(-1)[:count]
    sizes = np.array([0, 1, 2, 4] if wide == 4 else [0, 2, 4, 8])
    long = sizes[codes]; starts = np.cumsum(long)-long
    body = np.frombuffer(raw, "u1", offset=wide+codes_long)
    if long.sum() > len(body): raise Broken("The file is damaged: a list of numbers is cut short")
    steps = np.full(count, int.from_bytes(raw[:wide], "little", signed=True), "<i8")
    for code in (1, 2, 3):
        at = np.flatnonzero(codes == code); size = int(sizes[code])
        if len(at): steps[at] = body[starts[at][:, None]+np.arange(size)].reshape(-1).view(f"<i{size}")
    return np.cumsum(steps).astype(f"<i{wide}")


# type number -> what its numbers are and the shape of one
PLAIN = {1: ("u1", ()), 2: ("u1", ()), 3: ("<i4", ()), 4: ("<u4", ()), 5: ("<i8", ()), 6: ("<u8", ()), 7: ("<f2", ()), 8: ("<f4", ()), 9: ("<f8", ()), 13: ("<f8", (2, 2)), 14: ("<f8", (3, 3)), 15: ("<f8", (4, 4)),
         16: ("<f8", (4,)), 17: ("<f4", (4,)), 18: ("<f2", (4,)), 19: ("<f8", (2,)), 20: ("<f4", (2,)), 21: ("<f2", (2,)), 22: ("<i4", (2,)), 23: ("<f8", (3,)), 24: ("<f4", (3,)), 25: ("<f2", (3,)), 26: ("<i4", (3,)),
         27: ("<f8", (4,)), 28: ("<f4", (4,)), 29: ("<f2", (4,)), 30: ("<i4", (4,)), 56: ("<f8", ())}
OPS = ((1 << 1, "explicit"), (1 << 2, "added"), (1 << 5, "prepended"), (1 << 6, "appended"), (1 << 3, "deleted"), (1 << 4, "ordered"))


class Crate:
    """A .usdc file. Read once for who is who, then value by value."""
    PRIM = {"specifier", "typeName", "active", "instanceable", "kind", "references", "payload", "inheritPaths", "specializes", "variantSelection", "primChildren", "clips", "relocates"}
    ATTR = {"interpolation", "elementSize", "colorSpace", "weight", "bindMaterialAs"}
    ROOT = {"defaultPrim", "upAxis", "metersPerUnit", "timeCodesPerSecond", "framesPerSecond", "startTimeCode", "endTimeCode", "subLayers", "subLayerOffsets", "documentation", "primChildren"}

    def __init__(self, data, layer, note):
        self.data, self.layer, self.note, self.known = data, layer, note, {}
        if len(data) < 88: raise Broken("The file is damaged or not complete")
        self.version = tuple(data[8:11])
        if self.version[0] != 0: raise Broken(f"This .usdc is version {self.version[0]}.{self.version[1]}, which Ashen cannot read. Save it as .usda")
        if self.version[1] > NEWEST: note(f"The file is version 0.{self.version[1]} of the binary form, newer than Ashen knows. Look it over, or save it as .usda.")
        at = self.number(16, "<q"); parts = {}
        for k in range(min(self.number(at), 64)):
            name, start, size = struct.unpack("<16sqq", self.bytes(at+8+32*k, 32))
            if start < 0 or size < 0 or start+size > len(data): raise Broken("The file is damaged or not complete: a part runs past its end")
            parts[name.split(b"\0")[0].decode("ascii", "replace")] = start, size
        old = self.version < (0, 4, 0)
        at, _ = parts["TOKENS"]; count = self.number(at)
        if old: words = self.bytes(at+16, self.number(at+8))
        else: words = bytes(unsqueeze(self.bytes(at+24, self.number(at+16)), self.number(at+8)))
        self.tokens = words.decode("utf-8", "replace").split("\0")[:count]
        at, _ = parts["STRINGS"]; self.strings = self.array(at+8, "<u4", self.number(at)).tolist()
        at, _ = parts["FIELDS"]; count = self.number(at)
        if old:
            table = self.array(at+8, np.dtype([("pad", "<u4"), ("token", "<u4"), ("rep", "<u8")]), count); names, reps = table["token"], table["rep"]
        else:
            names, at = self.row(at+8, count, 4)
            reps = np.frombuffer(bytes(unsqueeze(self.bytes(at+8, self.number(at)), 8*count)), "<u8", count)
        self.names, self.reps = [self.tokens[k] for k in names.astype("u4").tolist()], reps.tolist()
        at, _ = parts["FIELDSETS"]; count = self.number(at)
        self.sets = (self.array(at+8, "<u4", count) if old else self.row(at+8, count, 4)[0].astype("u4")).tolist()
        self.tree(parts["PATHS"][0])
        at, _ = parts["SPECS"]; count = self.number(at)
        if old:
            fields = [("path", "<u4"), ("set", "<u4"), ("form", "<u4")]
            table = self.array(at+8, np.dtype(fields if self.version > (0, 0, 1) else [("pad", "<u4")]+fields), count); paths, sets, forms = table["path"], table["set"], table["form"]
        else:
            paths, at = self.row(at+8, count, 4); sets, at = self.row(at, count, 4); forms, at = self.row(at, count, 4)
        for path, first, form in zip(paths.tolist(), sets.tolist(), forms.tolist()): self.spec(path, first, form)

    def bytes(self, at, count):
        if at < 0 or count < 0 or at+count > len(self.data): raise Broken("The file is damaged or not complete: it ends too early")
        return self.data[at:at+count]

    def number(self, at, kind="<Q"): return struct.unpack(kind, self.bytes(at, struct.calcsize(kind)))[0]

    def array(self, at, kind, count):
        kind = np.dtype(kind)
        if count < 0 or count*kind.itemsize > len(self.data): raise Broken("The file is damaged: a list states a size that cannot be")
        return np.frombuffer(self.bytes(at, count*kind.itemsize), kind)

    def row(self, at, count, wide):
        """A squeezed row of whole numbers, and where it ends."""
        size = self.number(at)
        return integers(self.bytes(at+8, size), count, wide), at+8+size

    def tree(self, at):
        """The paths: who stands under whom."""
        count = self.number(at)
        if count > 1 << 24 or count > 64*len(self.data): raise Broken("The file is damaged: it states more things than it can hold")
        self.where = [None]*count; self.texts = [""]*count; walked = 0

        def place(index, parent, token, prop):
            nonlocal walked
            walked += 1
            if walked > count: raise Broken("The file is damaged: its paths go round in a circle")
            if parent is None: self.where[index] = self.layer.root; self.texts[index] = "/"; return
            name = self.tokens[token]; up = self.where[parent]; above = self.texts[parent]
            if prop:
                self.texts[index] = above+"."+name
                if isinstance(up, Spec): self.where[index] = up.props.setdefault(name, Prop())
            elif name.startswith("{"):
                which, _, choice = name[1:-1].partition("=")
                self.texts[index] = above+name
                if isinstance(up, Spec):
                    some = up.variants.setdefault(which, {})
                    if choice: self.where[index] = some.setdefault(choice, Spec())
            elif name.startswith("["): self.texts[index] = above+name
            else:
                self.texts[index] = above+name if above == "/" or above.endswith("}") else above+"/"+name
                if isinstance(up, Spec): self.where[index] = up.kids.setdefault(name, Spec())

        if self.version >= (0, 4, 0):
            many = self.number(at+8); indexes, at = self.row(at+16, many, 4); elements, at = self.row(at, many, 4); jumps, at = self.row(at, many, 4)
            if many and (indexes.min() < 0 or indexes.max() >= count): raise Broken("The file is damaged: its paths are out of order")
            indexes, elements, jumps = indexes.tolist(), elements.tolist(), jumps.tolist(); todo = [(0, None)] if many else []
            while todo:
                i, parent = todo.pop()
                while True:
                    index, jump = indexes[i], jumps[i]; place(index, parent, abs(elements[i]), elements[i] < 0); child, after = jump > 0 or jump == -1, jump >= 0
                    if child:
                        if after and parent is not None: todo.append((i+jump, parent))
                        parent = index
                    if not (child or after): break
                    i += 1
        else:
            old = self.version < (0, 1, 0); todo = [(at+8, None)] if count else []
            while todo:
                at, parent = todo.pop()
                while True:
                    index, token, bits = struct.unpack("<IIB", self.bytes(at+4*old, 9)); at += 16 if old else 12; place(index, parent, token, bool(bits & 4)); child, after = bits & 1, bits & 2
                    if child:
                        if after: todo.append((self.number(at, "<q"), parent)); at += 8
                        parent = index
                    if not (child or after): break

    def spec(self, path, first, form):
        holder = self.where[path]
        if holder is None or form not in (1, 6, 7, 8, 10): return
        fields = {}
        while (k := self.sets[first]) != 0xffffffff: fields[self.names[k]] = self.reps[k]; first += 1
        if form == 7:
            self.layer.meta = {k: self.value(v) for k, v in fields.items() if k in self.ROOT}; ordered(holder, self.layer.meta.pop("primChildren", None))
        elif form in (6, 10) and isinstance(holder, Spec):
            for k, v in fields.items():
                if k in self.PRIM: holder.meta[k] = self.value(v)
            holder.specifier = holder.meta.pop("specifier", 1 if form == 6 else 0); holder.type = holder.meta.pop("typeName", ""); ordered(holder, holder.meta.pop("primChildren", None))
        elif isinstance(holder, Prop):
            holder.rel = form == 8
            for k, v in fields.items():
                if k == "typeName": holder.type = self.value(v)
                elif k == "default": holder.default = Later(self, v)
                elif k == "timeSamples": holder.samples = Later(self, v)
                elif k in ("connectionPaths", "targetPaths"): holder.to = self.value(v)
                elif k in self.ATTR: holder.meta[k] = self.value(v)
                elif k == "spline": self.note("Curves of the spline kind stay out. Export the animation as samples.")

    def path(self, k):
        text = re.sub(r"\{[^}]*\}(?=$|\.|\{)", "", self.texts[k])
        return re.sub(r"\{[^}]*\}", "/", text)

    def value(self, bits):
        """What eight bytes of the file stand for."""
        if bits not in self.known: self.known[bits] = self.unpack(bits, 0)
        return self.known[bits]

    def unpack(self, bits, deep):
        kind = bits >> 48 & 0xff; array, inline, squeezed = bits >> 63, bits >> 62 & 1, bits >> 61 & 1; at = bits & 0xffffffffffff
        if deep > 32: raise Broken("The file is damaged: a value holds itself")
        if bits >> 60 & 1: self.note("Values the file keeps as changes to other values stay out."); return None
        if array: return self.arrayed(kind, at, squeezed)
        if inline: return self.inline(kind, at)
        if kind in PLAIN:
            form, shape = PLAIN[kind]; got = self.array(at, form, int(np.prod(shape, dtype=int)))
            return got.reshape(shape).copy() if shape else got[0].item()
        if kind in (10, 11, 12): return self.inline(kind, self.number(at, "<I"))
        if kind == 31: return self.dictionary(at, deep)[0]
        if 32 <= kind <= 39 or kind == 55: return self.listop(kind, at)
        if kind == 40: return [self.path(k) for k in self.array(at+8, "<u4", self.number(at)).tolist()]
        if kind in (41, 50):
            row = self.array(at+8, "<u4", self.number(at)).tolist()
            return [self.tokens[k] for k in row] if kind == 41 else [self.tokens[self.strings[k]] for k in row]
        if kind == 45:
            row = self.array(at+8, "<u4", 2*self.number(at)).tolist()
            return {self.tokens[self.strings[a]]: self.tokens[self.strings[b]] for a, b in zip(row[::2], row[1::2])}
        if kind == 46: return self.samples(at)
        if kind == 47: return self.reference(at, False)[0]
        if kind == 48: return self.array(at+8, "<f8", self.number(at)).copy()
        if kind == 49: return self.array(at+8, "<f8", 2*self.number(at)).reshape(-1, 2).copy()
        if kind in (52, 53):
            to = at+self.number(at, "<q"); return self.unpack(self.number(to), deep+1)
        self.note("Some values of a newer kind than Ashen knows stay out.")
        return None

    def inline(self, kind, at):
        if kind in (10, 11, 12):
            word = self.tokens[self.strings[at] if kind == 10 else at]
            return Asset(word, self.layer) if kind == 12 else word
        if kind in (42, 43, 44): return int(at)
        if kind == 31: return {}
        if kind == 51: return None
        low = struct.pack("<Q", at)
        if kind in (9, 56): return struct.unpack_from("<f", low)[0]
        if kind == 5: return struct.unpack_from("<i", low)[0]
        if kind == 6: return struct.unpack_from("<I", low)[0]
        if kind not in PLAIN: return None
        form, shape = PLAIN[kind]
        if not shape: return np.frombuffer(low, form, 1)[0].item()
        small = np.frombuffer(low, "i1", shape[0]).astype(form)      # what has only small whole numbers is kept a byte each
        return np.diag(small) if len(shape) == 2 else small

    def arrayed(self, kind, at, squeezed):
        form = PLAIN.get(kind)
        if not at:
            if form: return np.zeros((0, *form[1]), form[0])
            return []
        if self.version < (0, 5, 0): at += 4
        if self.version < (0, 7, 0): count, at = self.number(at, "<I"), at+4
        else: count, at = self.number(at), at+8
        if count > MOST//4: raise Broken("The file is damaged: a list states a size that cannot be")
        if form:
            code, shape = form
            if squeezed and count >= 16:
                if kind in (3, 4, 5, 6): return self.row(at, count, 4 if kind in (3, 4) else 8)[0].astype(code)
                if kind in (7, 8, 9):
                    how = self.bytes(at, 1); at += 1
                    if how == b"i": return self.row(at, count, 4)[0].astype(code)
                    if how == b"t":
                        many = self.number(at, "<I"); table = self.array(at+4, code, many); picks = self.row(at+4+many*table.itemsize, count, 4)[0].astype("u4")
                        if picks.max() >= many: raise Broken("The file is damaged: a list points past its end")
                        return table[picks]
                raise Broken("The file is damaged: a list is squeezed in an unknown way")
            return self.array(at, code, count*int(np.prod(shape, dtype=int))).reshape(count, *shape)
        if kind in (10, 11, 12): return [self.inline(kind, k) for k in self.array(at, "<u4", count).tolist()]
        self.note("Some lists of a newer kind than Ashen knows stay out.")
        return []

    def dictionary(self, at, deep):
        out = {}; count = self.number(at); at += 8
        if count > 1 << 20: raise Broken("The file is damaged: a list states a size that cannot be")
        for _ in range(count):
            key = self.tokens[self.strings[self.number(at, "<I")]]; at += 4; to = at+self.number(at, "<q"); out[key] = self.unpack(self.number(to), deep+1); at = to+8
        return out, at

    def reference(self, at, custom):
        asset = self.tokens[self.strings[self.number(at, "<I")]]; path = self.path(self.number(at+4, "<I")); at += 8; shift, scale = 0., 1.
        if custom or self.version >= (0, 8, 0): shift, scale = struct.unpack("<dd", self.bytes(at, 16)); at += 16
        if custom: at = self.dictionary(at, 0)[1]
        return (asset, "" if path == "/" else path, shift, scale), at

    def listop(self, kind, at):
        flags = self.number(at, "<B"); at += 1; out = {}
        if flags & 1: out["explicit"] = []
        for bit, name in OPS:
            if not flags & bit: continue
            count = self.number(at); at += 8; rows = out[name] = []
            if count > len(self.data): raise Broken("The file is damaged: a list states a size that cannot be")
            for _ in range(count):
                if kind == 35: item, at = self.reference(at, True)
                elif kind == 55: item, at = self.reference(at, False)
                elif kind in (37, 39): item, at = self.number(at, "<q"), at+8
                else:
                    k = self.number(at, "<I"); at += 4
                    item = self.tokens[k] if kind == 32 else self.tokens[self.strings[k]] if kind == 33 else self.path(k) if kind == 34 else k
                rows.append(item)
        return out

    def samples(self, at):
        to = at+self.number(at, "<q"); times = self.value(self.number(to)); after = to+8; to = after+self.number(after, "<q"); count = self.number(to)
        reps = self.array(to+8, "<u8", count).tolist()
        if len(times) != count: raise Broken("The file is damaged: a clip has more times than values, or fewer")
        return np.asarray(times, float), [Later(self, v) for v in reps]


def ordered(spec, names):
    if names: spec.kids = {**{n: spec.kids[n] for n in names if n in spec.kids}, **spec.kids}


# ---- the text form ----------------------------------------------------------------------------------------------------
TOKEN = re.compile(r'''(?P<skip>(?:[\s;]+|\#[^\n]*|//[^\n]*|/\*.*?\*/)+)
    |(?P<string>"""(?:\\.|[^\\])*?"""|\'\'\'(?:\\.|[^\\])*?\'\'\'|"(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*')
    |(?P<asset>@@@(?:\\@@@|.)*?@@@|@[^@\n]*@)
    |(?P<path><[^<>\n]*>)
    |(?P<number>[-+]?(?:inf|nan)(?![\w:.])|[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)
    |(?P<word>[^\W\d][\w:.]*(?:\[\])?)
    |(?P<mark>.)''', re.S | re.X)
COMMENTED = re.compile(r"(?:[^\]#/]|#[^\n]*|/\*.*?\*/|//[^\n]*|/)*\]", re.S)
COMMENT = re.compile(r"#[^\n]*|/\*.*?\*/|//[^\n]*", re.S)
ESCAPE = re.compile(r"\\(x[0-9a-fA-F]{1,2}|[0-7]{1,3}|.)", re.S)
ESCAPED = {"n": "\n", "t": "\t", "r": "\r", "a": "\a", "b": "\b", "f": "\f", "v": "\v"}
WHOLE = {"bool": "u1", "uchar": "u1", "int": "<i4", "uint": "<u4", "int64": "<i8", "uint64": "<u8"}
EDITS = {"prepend": "prepended", "append": "appended", "add": "added", "delete": "deleted", "reorder": "ordered"}
NAMED = {"doc": "documentation", "inherits": "inheritPaths", "variants": "variantSelection"}


def shape_of(kind):
    """What the numbers of a type are and the shape of one, or None when it is not made of numbers."""
    if kind in WHOLE: return WHOLE[kind], ()
    if kind in ("half", "float"): return "<f4", ()
    if kind in ("double", "timecode"): return "<f8", ()
    if m := re.fullmatch(r"matrix([234])d", kind): return "<f8", (int(m[1]),)*2
    if kind == "frame4d": return "<f8", (4, 4)
    if m := re.fullmatch(r"quat([dfh])", kind): return "<f8" if m[1] == "d" else "<f4", (4,)
    if m := re.fullmatch(r"(?:float|double|half|int|point|normal|vector|color|texCoord)([234])([dfh]?)", kind):
        return "<f8" if m[2] == "d" or kind.startswith("double") else "<i4" if kind.startswith("int") else "<f4", (int(m[1]),)
    return None


def unquoted(text):
    wide = 3 if text[:3] in ('"""', "'''") else 1
    body = text[wide:-wide]
    if "\\" not in body: return body

    def told(m):
        v = m[1]
        if v[0] == "x" and len(v) > 1: return chr(int(v[1:], 16))
        return chr(int(v, 8)) if v[0] in "01234567" else ESCAPED.get(v, v)
    return ESCAPE.sub(told, body)


def joined(here, path):
    """A path as a whole one, from the prim it is written on."""
    if path.startswith("/") or not path: return path
    parts = [p for p in here.split("/") if p]
    steps = path.split("/")
    for i, step in enumerate(steps):
        if step == "..": parts and parts.pop()
        elif step.startswith(".") and len(step) > 1 and i == len(steps)-1: return "/"+"/".join(parts)+step
        elif step not in (".", ""): parts.append(step)
    return "/"+"/".join(parts)


class Text:
    """A .usda file."""

    def __init__(self, text, layer, note):
        self.text, self.at, self.layer, self.note, self.ahead = text, 0, layer, note, None
        meta = {}
        if self.peek()[1] == "(": self.metadata(meta, "/")
        layer.meta = meta
        while self.peek()[0]:
            word = self.next()[1]
            if word in ("def", "over", "class"): self.prim(layer.root, "", word, 0)
            elif word == "reorder": self.next(); self.expect("="); self.value("/")
            else: self.fail()

    def fail(self):
        raise Broken(f"The file is damaged: line {self.text.count(chr(10), 0, self.at)+1} of it cannot be read")

    def peek(self):
        if self.ahead is None:
            at = self.at
            while True:
                m = TOKEN.match(self.text, at)
                if not m: self.ahead = (None, None, at, at); break
                if m.lastgroup != "skip": self.ahead = (m.lastgroup, m.group(), m.start(), m.end()); break
                at = m.end()
        return self.ahead

    def next(self):
        got = self.peek()
        if got[0] is None: self.fail()
        self.at, self.ahead = got[3], None
        return got

    def expect(self, mark):
        if self.next()[1] != mark: self.fail()

    def eat(self, mark):
        if self.peek()[1] != mark: return False
        self.next(); return True

    def name(self):
        kind, text, *_ = self.next()
        if kind == "string": return unquoted(text)
        if kind in ("word", "number"): return text
        self.fail()

    def prim(self, up, path, word, deep):
        if deep > 200: self.fail()
        kind = self.next()[1] if self.peek()[0] == "word" else ""
        name = self.name(); spec = up.kids.get(name) or up.kids.setdefault(name, Spec())
        spec.specifier = {"def": 0, "over": 1, "class": 2}[word]; spec.type = kind or spec.type
        here = path+"/"+name
        if self.peek()[1] == "(": self.metadata(spec.meta, here)
        self.expect("{"); self.body(spec, here, deep)

    def body(self, spec, here, deep):
        while not self.eat("}"):
            kind, word, *_ = self.peek()
            if word in ("def", "over", "class"): self.next(); self.prim(spec, here, word, deep+1)
            elif word == "variantSet":
                if deep > 200: self.fail()
                self.next(); which = self.name(); some = spec.variants.setdefault(which, {}); self.expect("="); self.expect("{")
                while not self.eat("}"):
                    choice = self.name(); one = some.setdefault(choice, Spec()); one.specifier = 0
                    if self.peek()[1] == "(": self.metadata(one.meta, here)
                    self.expect("{"); self.body(one, here, deep+1)
            elif word == "reorder": self.next(); self.next(); self.expect("="); self.value(here)
            elif kind == "word": self.property(spec, here)
            else: self.fail()

    def targets(self, here):
        got = self.value(here); got = [] if got is None else got if isinstance(got, list) else [got]
        return [str(v) for v in got]

    def property(self, spec, here):
        edit, word = None, self.next()[1]
        while word in ("custom", "uniform", "varying", *EDITS):
            edit = EDITS.get(word, edit); word = self.next()[1]
        if word == "rel":
            name, _, what = self.name().partition(".")
            p = spec.props.get(name) or spec.props.setdefault(name, Prop(True))
            if self.eat("="):
                if what: self.value(here)
                else: p.to[edit or "explicit"] = self.targets(here)
        else:
            name, _, what = self.name().partition(".")
            p = spec.props.get(name) or spec.props.setdefault(name, Prop())
            p.type = word
            if self.eat("="):
                if what == "connect": p.to[edit or "explicit"] = self.targets(here)
                elif what == "timeSamples":
                    times, values = [], []; self.expect("{")
                    while not self.eat("}"):
                        times.append(float(self.next()[1])); self.expect(":"); values.append(self.typed(word, here)); self.eat(",")
                    order = np.argsort(times, kind="stable")
                    p.samples = np.array(times, float)[order], [values[k] for k in order]
                elif what == "spline": self.value(here); self.note("Curves of the spline kind stay out. Export the animation as samples.")
                else: p.default = self.typed(word, here)
        if self.peek()[1] == "(": self.metadata(p.meta, here)

    def typed(self, kind, here):
        """A value of a stated type."""
        if self.peek()[1] == "None": self.next(); return None
        array = kind.endswith("[]"); base = kind[:-2] if array else kind; form = shape_of(base)
        if form is None:
            got = self.value(here)
            if base == "asset": got = [Asset(v, self.layer) for v in got] if array else Asset(got, self.layer)
            return got
        code, shape = form
        if array:
            self.expect("["); end = self.text.find("]", self.at)
            if end < 0: self.fail()
            part = self.text[self.at:end]
            if "#" in part or "/" in part:
                m = COMMENTED.match(self.text, self.at)
                if not m: self.fail()
                end = m.end()-1; part = COMMENT.sub(" ", self.text[self.at:end])
            self.at, self.ahead = end+1, None
        elif self.peek()[1] == "(":
            begin, depth = self.peek()[2], 0
            while True:
                mark = self.next()[1]; depth += (mark == "(")-(mark == ")")
                if not depth: break
            part = self.text[begin:self.at]
        else: part = self.next()[1]
        if base == "bool": part = part.replace("true", "1").replace("false", "0").replace("True", "1").replace("False", "0")
        got = self.row(part)
        wide = int(np.prod(shape, dtype=int))
        if len(got) % wide or not array and len(got) != wide: self.fail()
        got = got.astype(code).reshape(-1, *shape)
        if base.startswith("quat"): got = np.roll(got, -1, axis=1)          # written with the real part first, kept with it last
        return got if array else got[0] if shape else got[0].item()

    def row(self, part):
        part = part.replace("(", " ").replace(")", " ").strip().rstrip(",")
        if not part: return np.zeros(0)
        try: return np.fromstring(part, sep=",")
        except ValueError: return np.array([v for v in part.split(",") if v.strip()], float)

    def value(self, here, deep=0):
        """A value whose type is told by how it is written."""
        if deep > 100: self.fail()
        what, text, *_ = self.next()
        if what == "string": return unquoted(text)
        if what == "number": return float(text) if re.search(r"[.eEn]", text) else int(text)
        if what == "path": return joined(here, text[1:-1])
        if what == "asset": return text[3:-3].replace("\\@@@", "@@@") if text.startswith("@@@") else text[1:-1]
        if what == "word": return {"None": None, "true": True, "false": False}.get(text, text)
        if text in ("[", "("):
            close = "]" if text == "[" else ")"; out = []
            while not self.eat(close): out.append(self.value(here, deep+1)); self.eat(",")
            return out
        if text == "{":
            out = {}
            while not self.eat("}"):
                if self.peek()[0] == "path":
                    key = self.value(here); self.expect(":"); out[key] = self.value(here, deep+1)
                else:
                    first = self.name()
                    if self.eat(":"): out[first] = self.value(here, deep+1)
                    else:
                        key = self.name(); self.expect("="); out[key] = self.value(here, deep+1) if first == "dictionary" else self.typed(first, here)
                self.eat(",")
            return out
        self.fail()

    def reference(self, here):
        """@file@</prim> (offset = 1; scale = 2)"""
        what = self.peek()[0]; asset = path = ""; shift, scale = 0., 1.
        if what == "asset":
            asset = self.value(here)
            if self.peek()[0] == "path": path = self.value(here)
        elif what == "path": path = self.value(here)
        else: self.fail()
        if self.eat("("):
            while not self.eat(")"):
                word = self.name(); self.expect("=")
                if word == "customData": self.value(here)
                else:
                    v = float(self.next()[1])
                    if word == "offset": shift = v
                    elif word == "scale": scale = v
        return asset, path, shift, scale

    def metadata(self, meta, here):
        self.expect("(")
        while not self.eat(")"):
            kind, word, *_ = self.next()
            if kind == "string": meta["documentation"] = unquoted(word); continue
            edit = None
            if word in EDITS: edit, word = EDITS[word], self.next()[1]
            key = NAMED.get(word, word)
            if not self.eat("="): continue
            if key in ("references", "payload"):
                rows = []
                if self.peek()[1] == "None": self.next()
                elif self.eat("["):
                    while not self.eat("]"): rows.append(self.reference(here)); self.eat(",")
                else: rows.append(self.reference(here))
                meta.setdefault(key, {})[edit or "explicit"] = rows
            elif key == "subLayers":
                self.expect("["); names, shifts = [], []
                while not self.eat("]"):
                    asset, _, shift, scale = self.reference(here); names.append(asset); shifts.append((shift, scale)); self.eat(",")
                meta["subLayers"], meta["subLayerOffsets"] = names, np.array(shifts, float).reshape(-1, 2)
            elif key in ("inheritPaths", "specializes"): meta.setdefault(key, {})[edit or "explicit"] = self.targets(here)
            else: meta[key] = self.value(here)


# ---- how layers make one world ------------------------------------------------------------------------------------------
def edited(lists):
    """Edits to a list, the strongest first, as the list they make."""
    out = []
    for edit in reversed(lists):
        if "explicit" in edit: out = list(edit["explicit"])
        gone = edit.get("deleted", ())
        if gone: out = [v for v in out if v not in gone]
        out += [v for v in edit.get("added", ()) if v not in out]
        if first := edit.get("prepended"): out = list(dict.fromkeys(first))+[v for v in out if v not in first]
        if last := edit.get("appended"): out = [v for v in out if v not in last]+list(dict.fromkeys(last))
    return out


def under(path, root): return path == root or path.startswith(root) and path[len(root):len(root)+1] in ("/", ".")


def moved(path, maps):
    """A path as the world that is composed calls it."""
    for old, new in maps:
        if under(path, old): return new+path[len(old):]
    return path


def timed(a, b): return a[0]+a[1]*b[0], a[1]*b[1]         # one change of time after another


class Site:
    """One place opinions on a prim come from, and the places that come with it."""
    __slots__ = ("specs", "stack", "path", "rank", "depth", "kids", "maps", "above", "shift", "done", "seen")

    def __init__(self, specs, stack, path, rank=LOCAL, depth=0, maps=(), above=(), shift=(0., 1.), seen=frozenset()):
        self.specs, self.stack, self.path, self.rank, self.depth, self.maps, self.above, self.shift, self.seen = specs, stack, path, rank, depth, maps, above, shift, seen
        self.kids, self.done = [], set()

    def all(self):
        yield self
        for k in sorted(self.kids, key=lambda k: (k.rank, -k.depth)): yield from k.all()


class Stack:
    """A layer and the layers it lies over, the strongest first."""

    def __init__(self, layers): self.layers = layers; self.root = layers[0][0]


class Composer:
    def __init__(self, path, note):
        self.note, self.folder, self.loaded, self.stacks, self.packages, self.sites, self.start = note, path.parent, {}, {}, {}, 0, 0.
        self.root = self.stacked(self.first(path))

    # ---- files ---------------------------------------------------------------------------------------------------------
    def package(self, key, data):
        if key not in self.packages:
            try: self.packages[key] = zipfile.ZipFile(data if isinstance(data, Path) else BytesIO(data))
            except zipfile.BadZipFile: raise Broken("A .usdz is not a zip file, or it is damaged") from None
        return key

    def member(self, package, name):
        z = self.packages[package]; info = z.getinfo(name)
        if info.file_size > MOST or info.compress_type and info.file_size > 200*info.compress_size+(1 << 20): raise Broken("A file inside the .usdz states a size that cannot be")
        try: return z.read(info)
        except (zipfile.BadZipFile, zlib.error, RuntimeError, NotImplementedError): raise Broken("A file inside the .usdz is damaged or locked") from None

    def first(self, path):
        with open(path, "rb") as f: head = f.read(4)
        if head[:2] == b"PK": return self.open_package(self.package(path, path))
        if path.stat().st_size > 4*MOST: raise Broken("The file is larger than Ashen can hold")
        return self.load((None, path), path.read_bytes())

    def open_package(self, package):
        for name in self.packages[package].namelist():
            if name.lower().endswith(LAYERS): return self.load((package, name), self.member(package, name))
        raise Broken("This .usdz holds no USD file")

    def load(self, key, data):
        if key not in self.loaded:
            layer = Layer(key[1], key[0])
            if data[:8] == b"PXR-USDC": Crate(data, layer, self.note)
            elif data.lstrip(b"\xef\xbb\xbf")[:5] in (b"#usda", b"#sdf "): Text(data.decode("utf-8-sig", "replace"), layer, self.note)
            else: raise Broken(f"{posixpath.basename(str(key[1]))[-80:]} is not a USD file, or it is damaged")
            self.loaded[key] = layer
        return self.loaded[key]

    def inner(self, found):
        """A .usdz that was found, ready to be looked into."""
        if found[0] is None: return self.package(found[1], found[1])
        return self.package(f"{found[0]}/{found[1]}", self.member(*found))

    def find(self, name, layer):
        """Where a file a layer names lies: (package, name in it) or (None, path). None when it is not to be had."""
        name = str(name).replace("\\", "/"); short = name[-120:]
        if "[" in name and name.endswith("]"):
            outer, _, inside = name[:-1].partition("[")
            found = self.find(outer, layer)
            if not found: return None
            package = self.inner(found); inside = posixpath.normpath(inside)
            if inside in self.packages[package].namelist(): return package, inside
            self.note(f"{short} is not there."); return None
        if layer.package is not None:
            names = self.packages[layer.package].namelist()
            for candidate in (posixpath.normpath(posixpath.join(posixpath.dirname(layer.where), name)), posixpath.normpath(name)):
                if candidate in names: return layer.package, candidate
            self.note(f"{short} is not inside the .usdz, so it is left out."); return None
        if "://" in name: self.note(f"{short} is an address on a network, which Ashen does not fetch."); return None
        try:
            whole = os.path.normpath(os.path.join(os.path.dirname(layer.where), name))
            where = beside(self.folder, quote(os.path.relpath(whole, self.folder)))
            there = where.is_file()
        except (Broken, ValueError, OSError):
            self.note(f"{short} lies outside the folder of the file, so it is left out. Put it beside the file."); return None
        if not there: self.note(f"{short} is not beside the file, so it is left out."); return None
        return None, where

    def bytes(self, found): return self.member(*found) if found[0] is not None else found[1].read_bytes()

    def layer_named(self, name, layer):
        found = self.find(name, layer)
        if not found: return None
        if str(found[1]).lower().endswith(".usdz"): return self.open_package(self.inner(found))
        if not str(found[1]).lower().endswith(LAYERS): self.note(f"{str(name)[-120:]} is not a USD file, so it is left out."); return None
        if found in self.loaded: return self.loaded[found]
        return self.load(found, self.bytes(found))

    def stacked(self, layer):
        if layer not in self.stacks:
            out = []

            def add(one, shift, seen):
                if one in seen or len(out) > 500: self.note("Layers that lie over each other in a circle are read once."); return
                out.append((one, shift))
                offsets = one.meta.get("subLayerOffsets")
                for i, name in enumerate(one.meta.get("subLayers") or ()):
                    if not name: continue
                    other = self.layer_named(name, one)
                    if other is None: continue
                    off, scale = offsets[i] if offsets is not None and i < len(offsets) else (0., 1.)
                    add(other, timed(shift, (float(off), float(scale)*one.rate/other.rate)), seen | {one})
            add(layer, (0., 1.), frozenset())
            self.stacks[layer] = Stack(out)
        return self.stacks[layer]

    # ---- prims ---------------------------------------------------------------------------------------------------------
    def base(self, stack): return Site([(l.root, l, shift) for l, shift in stack.layers], stack, "")

    def child(self, site, name, own=True):
        self.sites += 1
        if self.sites > 3_000_000: raise Broken("The file builds more things out of its parts than Ashen can hold")
        out = Site([(s.kids[name], l, shift) for s, l, shift in site.specs if name in s.kids] if own else [], site.stack, site.path+"/"+name, site.rank, site.depth, site.maps, site.above, site.shift, site.seen)
        out.kids = [k for k in (self.child(k, name) for k in site.kids) if k.specs or k.kids]
        return out

    def lookup(self, stack, path, seen):
        """The places of a prim of a stack, with all above it put together. What the prim itself points to is still to do."""
        site = self.base(stack); site.seen = seen; names = [n for n in path.split("/") if n]
        if len(names) > 200: raise Broken("The file is damaged: a path is too long")
        for i, name in enumerate(names):
            site = self.child(site, name)
            if i < len(names)-1: self.settle(site, "/"+"/".join(names[:i+1]), i+1)
        return site

    def settle(self, root, path, depth):
        """Bring in everything the specs of a prim point to."""
        todo = list(root.all())
        while todo:
            k = 0
            while k < len(todo):
                site = todo[k]; k += 1; before = len(site.kids)
                self.arcs(site, path, depth)
                for new in site.kids[before:]: todo += list(new.all())
                if len(todo) > 10000: raise Broken("The file brings more into one thing than Ashen can hold")
            choices = {}
            for site in root.all():
                for spec, _, _ in site.specs:
                    for which, choice in (spec.meta.get("variantSelection") or {}).items(): choices.setdefault(which, choice)
            todo = []
            for site in list(root.all()):
                for which in dict.fromkeys(w for spec, _, _ in site.specs for w in spec.variants):
                    if which in site.done or which not in choices: continue
                    site.done.add(which); choice = choices[which]
                    some = [(spec.variants[which][choice], l, shift) for spec, l, shift in site.specs if choice in spec.variants.get(which, {})]
                    if some:
                        one = Site(some, site.stack, site.path, VARIANT, depth, site.maps, site.above, site.shift, site.seen)
                        one.done = set(site.done); site.kids.append(one); todo.append(one)

    def arcs(self, site, path, depth):
        if not site.specs: return
        for key, rank in (("inheritPaths", INHERITED), ("specializes", SPECIALIZED)):
            lists = [s.meta[key] for s, _, _ in site.specs if s.meta.get(key)]
            if lists:
                for target in edited(lists): self.inherit(site, str(target), rank, path, depth)
        for key, rank in (("references", REFERENCED), ("payload", LOADED)):
            rows, authors = [], {}
            for spec, layer, shift in site.specs:
                got = spec.meta.get(key)
                if not got: continue
                if isinstance(got, tuple): got = {"explicit": [got] if got[0] or got[1] else []}
                rows.append(got)
                for some in got.values():
                    for item in some: authors.setdefault(item, (layer, shift))
            for item in edited(rows) if rows else ():
                self.reference(site, item, *authors[item], rank, path, depth)

    def inherit(self, site, target, rank, path, depth):
        key = id(site.stack), target
        if key in site.seen or not site.path or under(site.path, target) or under(target, site.path): return
        sources = [(site.stack, site.shift, site.maps)]+list(site.above)       # the same class may be said over in every file above
        for k, (stack, shift, maps) in enumerate(sources):
            name = moved(target, site.maps) if k and stack is self.root else target
            sub = self.lookup(stack, name, site.seen | {key})
            if not sub.specs and not sub.kids: continue
            for one in sub.all():
                one.specs = [(s, l, timed(shift, t)) for s, l, t in one.specs]; one.shift = timed(shift, one.shift)
                one.maps = tuple((a, moved(b, maps)) for a, b in one.maps)+((name, path),)+maps
            sub.rank, sub.depth = rank, depth+k*.001
            site.kids.append(sub)

    def reference(self, site, item, layer, shift, rank, path, depth):
        asset, target, off, scale = item
        if asset:
            other = self.layer_named(asset, layer)
            if other is None: return
            stack = self.stacked(other); change = timed(shift, (off, scale*layer.rate/other.rate))
        else: stack, change = site.stack, timed(site.shift, (off, scale))
        if not target:
            name = stack.root.meta.get("defaultPrim") or next((n for n, s in stack.root.root.kids.items() if s.specifier == 0), None)
            if not name: self.note(f"{str(asset)[-120:]} holds nothing that can be brought in."); return
            target = str(name) if str(name).startswith("/") else "/"+str(name)
        key = id(stack), target
        if key in site.seen or len(site.seen) > 64: self.note("Files that bring each other in go round in a circle once."); return
        sub = self.lookup(stack, target, site.seen | {key})
        if not sub.specs and not sub.kids: self.note(f"{target[-120:]} is asked for and is not there."); return
        outer = ((target, path),)
        for one in sub.all():
            one.specs = [(s, l, timed(change, t)) for s, l, t in one.specs]; one.shift = timed(change, one.shift)
            one.maps = tuple((a, moved(b, outer+site.maps)) for a, b in one.maps)+outer
            one.above = one.above+(((site.stack, site.shift, site.maps),) if asset else ())+site.above
        sub.rank, sub.depth = rank, depth
        site.kids.append(sub)


class Prim:
    """A prim of the composed world: every opinion on it, the strongest first."""

    def __init__(self, composer, site, path, name, up=None):
        self.composer, self.site, self.path, self.name, self.up, self._kids = composer, site, path, name, up, None
        self.opinions = [(s, l, shift, one) for one in site.all() for s, l, shift in one.specs]
        self.type = next((s.type for s, *_ in self.opinions if s.type), "")
        self.specifier = next((s.specifier for s, *_ in self.opinions if s.specifier != 1), 1)

    def meta(self, key, other=None): return next((s.meta[key] for s, *_ in self.opinions if key in s.meta), other)

    @property
    def kids(self):
        if self._kids is None:
            self._kids = {}
            names = dict.fromkeys(n for s, *_ in reversed(self.opinions) for n in s.kids)
            own = not (self.meta("instanceable") and self.site.kids)     # what is said under an instance by the one who placed it does not count
            for name in names:
                site = self.composer.child(self.site, name, own); path = self.path.rstrip("/")+"/"+name
                if not site.specs and not site.kids: continue
                depth = path.count("/")
                if depth > 200: raise Broken("The file is damaged: its things stand too deep in each other")
                self.composer.settle(site, path, depth)
                self._kids[name] = Prim(self.composer, site, path, name, self)
        return self._kids

    def props(self): return dict.fromkeys(n for s, *_ in self.opinions for n in s.props)

    def has(self, name): return any(name in s.props for s, *_ in self.opinions)

    def raw(self, name):
        """(None, value) or (times, values) of an attribute, from the strongest that says one."""
        for spec, _, (off, scale), _ in self.opinions:
            p = spec.props.get(name)
            if p is None or p.rel: continue
            if p.samples is not None:
                times, values = real(p.samples)
                if len(times):
                    times = off+scale*times
                    if scale < 0: times, values = times[::-1], values[::-1]
                    return times, values
            if p.default is not MISSING: return None, p.default
        return None

    def get(self, name, other=None):
        """What an attribute holds, at the start when it changes."""
        got = self.raw(name)
        if got is None: return other
        times, v = got
        if times is not None: v = v[max(int(np.searchsorted(times, self.composer.start, "right"))-1, 0)]
        v = real(v)
        return other if v is None else v

    def moving(self, name):
        """(times, values stacked) of an attribute that changes, or None."""
        got = self.raw(name)
        if got is None or got[0] is None: return None
        rows = [(t, real(v)) for t, v in zip(*got)]; rows = [(t, v) for t, v in rows if v is not None]
        if not rows: return None
        if len({np.shape(v) for _, v in rows}) > 1: self.composer.note(f"The {name.split(':')[-1]} of {self.name} changes its length over time. It keeps how it starts."); return None
        return np.array([t for t, _ in rows]), np.stack([np.asarray(v) for _, v in rows])

    def info(self, name, key, other=None):
        for spec, *_ in self.opinions:
            p = spec.props.get(name)
            if p is not None and key in p.meta: return p.meta[key]
        return other

    def to(self, name):
        """What a relationship or connection points at."""
        lists = []
        for spec, _, _, site in self.opinions:
            p = spec.props.get(name)
            if p is not None and p.to: lists.append({k: [moved(str(v), site.maps) for v in some] for k, some in p.to.items()})
        return edited(lists)


# ---- time ---------------------------------------------------------------------------------------------------------------
def between(times, at):
    """The keys on both sides of each moment, and how far on it is from the first to the second."""
    i = np.clip(np.searchsorted(times, at, "right")-1, 0, len(times)-1); j = np.minimum(i+1, len(times)-1)
    span = times[j]-times[i]
    return i, j, np.where(span > 0, np.clip((at-times[i])/np.where(span > 0, span, 1), 0, 1), 0.)


def sample(times, values, at):
    """Values between their times, held before the first and after the last."""
    i, j, w = between(times, at); w = w.reshape(-1, *([1]*(values.ndim-1)))
    return values[i]*(1-w)+values[j]*w


def slerped(times, values, at):
    """Turns between their times, the short way at an even pace."""
    q = np.asarray(values, float); q = q/np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12)
    i, j, w = between(times, at); w = w.reshape(-1, *([1]*(q.ndim-1)))
    a, b = q[i], q[j]; dot = (a*b).sum(-1, keepdims=True); b = np.where(dot < 0, -b, b); angle = np.arccos(np.clip(np.abs(dot), 0, 1)); s = np.sin(angle)
    near = s < 1e-5; s = np.where(near, 1, s)
    out = np.where(near, a*(1-w)+b*w, (np.sin((1-w)*angle)*a+np.sin(w*angle)*b)/s)
    return out/np.maximum(np.linalg.norm(out, axis=-1, keepdims=True), 1e-12)


def rotations(q):
    q = np.asarray(q, float).reshape(-1, 4); long = np.linalg.norm(q, axis=1, keepdims=True)
    x, y, z, w = (np.where(long > 1e-12, q/np.maximum(long, 1e-12), [0, 0, 0, 1])).T
    return np.stack((1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w), 2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w), 2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)), 1).reshape(-1, 3, 3)


def four(A=None, t=None, count=1):
    M = np.tile(np.eye(4), (len(A) if A is not None else len(t) if t is not None else count, 1, 1))
    if A is not None: M[:, :3, :3] = A
    if t is not None: M[:, :3, 3] = t
    return M


# ---- pictures and sounds ----------------------------------------------------------------------------------------------------
def radiance(data):
    """A .hdr picture as linear light."""
    end = data.find(b"\n\n"); m = re.match(rb"-Y (\d+) \+X (\d+)\n", data[end+2:end+64]) if end >= 0 else None
    if not m: raise Broken("A .hdr picture is damaged or lies in a way Ashen does not read")
    high, wide, at = int(m[1]), int(m[2]), end+2+m.end()
    if not 0 < high*wide <= 1 << 26: raise Broken("A .hdr picture states a size that cannot be")
    out = np.zeros((high, wide, 4), "u1")
    for y in range(high):
        if data[at:at+2] != b"\2\2" or not 8 <= wide < 32768:
            out[y:] = np.frombuffer(data, "u1", 4*wide*(high-y), at).reshape(-1, wide, 4); break
        at += 4
        for c in range(4):
            x, row = 0, bytearray()
            while x < wide:
                code = data[at]; at += 1
                if code > 128: row += data[at:at+1]*(code-128); at += 1; x += code-128
                elif code: row += data[at:at+code]; at += code; x += code
                else: raise Broken("A .hdr picture is damaged")
            out[y, :, c] = np.frombuffer(row, "u1", wide)
    return (out[..., :3]*np.ldexp(1., out[..., 3:].astype(int)-136)*(out[..., 3:] > 0)).astype("f4")


def openexr(data):
    """A .exr picture as linear light and what is solid. Only the plain ways of packing."""
    flags = struct.unpack_from("<I", data, 4)[0]; at = 8; heads = {}
    if flags & 0x1a00: raise Broken("A .exr picture is in tiles or parts, which Ashen does not read")
    while data[at]:
        name_end = data.index(0, at); kind_end = data.index(0, name_end+1); size = struct.unpack_from("<i", data, kind_end+1)[0]
        if size < 0 or kind_end+5+size > len(data): raise Broken("A .exr picture is damaged")
        heads[data[at:name_end]] = data[kind_end+5:kind_end+5+size]; at = kind_end+5+size
    at += 1
    packing = heads[b"compression"][0]; x0, y0, x1, y1 = struct.unpack("<4i", heads[b"dataWindow"]); wide, high = x1-x0+1, y1-y0+1
    if packing > 3: raise Broken("A .exr picture is packed with PIZ, PXR24, B44 or DWA, which Ashen does not read. Save it with ZIP or as .hdr")
    if not (0 < wide and 0 < high and wide*high <= 1 << 26): raise Broken("A .exr picture states a size that cannot be")
    channels, raw, k = [], heads[b"channels"], 0
    while raw[k]:
        end = raw.index(0, k); name = raw[k:end].decode("ascii", "replace"); kind, _, sx, sy = struct.unpack_from("<i4sii", raw, end+1)
        if sx != 1 or sy != 1 or kind not in (0, 1, 2) or len(channels) >= 16: raise Broken("A .exr picture keeps its colors in a way Ashen does not read")
        channels.append((name, ("<u4", "<f2", "<f4")[kind])); k = end+17
    line = sum(np.dtype(t).itemsize for _, t in channels)*wide; lines = 16 if packing == 3 else 1; blocks = (high+lines-1)//lines
    out = {name: np.zeros((high, wide), "f4") for name, _ in channels}
    for start in np.frombuffer(data, "<u8", blocks, at).tolist():
        y, size = struct.unpack_from("<ii", data, start); y -= y0
        if not (0 <= y < high) or size < 0 or start+8+size > len(data): raise Broken("A .exr picture is damaged")
        rows = min(lines, high-y); part = data[start+8:start+8+size]; need = line*rows
        if packing and size < need:
            if packing == 1:
                plain, i = bytearray(), 0
                while i < len(part) and len(plain) <= need:
                    n = part[i]; i += 1
                    if n > 127: plain += part[i:i+256-n]; i += 256-n
                    else: plain += part[i:i+1]*(n+1); i += 1
            else: plain = zlib.decompressobj().decompress(part, need)
            if len(plain) != need: raise Broken("A .exr picture is damaged")
            steps = np.frombuffer(bytes(plain), "u1").astype("i8"); whole = (np.cumsum(steps)-128*np.arange(need)).astype("u1")
            half = (need+1)//2; mixed = np.zeros(need, "u1"); mixed[0::2], mixed[1::2] = whole[:half], whole[half:]; part = mixed.tobytes()
        if len(part) != need: raise Broken("A .exr picture is damaged")
        table = np.frombuffer(part, "u1").reshape(rows, line); k = 0
        for name, kind in channels:
            long = np.dtype(kind).itemsize*wide; out[name][y:y+rows] = np.ascontiguousarray(table[:, k:k+long]).view(kind); k += long
    pick = lambda name: next((v for n, v in out.items() if n.split(".")[-1] == name), None)
    rgb = [pick(c) for c in "RGB"]
    if rgb[0] is None: rgb = [pick("Y")]*3
    if any(c is None for c in rgb): raise Broken("A .exr picture has no colors")
    alpha = pick("A")
    return np.nan_to_num(np.dstack(rgb+([alpha] if alpha is not None else [])))


def wave(data):
    """The samples of a .wav file, as rows of -1 to 1, and how many go to a second."""
    if data[:4] != b"RIFF" or data[8:12] != b"WAVE": return None
    at, form, body = 12, None, None
    while at+8 <= len(data):
        name, size = struct.unpack_from("<4sI", data, at); part = data[at+8:at+8+size]; at += 8+size+(size & 1)
        if name == b"fmt ": form = part
        elif name == b"data": body = part
    if form is None or body is None or len(form) < 16: return None
    kind, wide, rate, _, _, bits = struct.unpack_from("<HHIIHH", form)
    if kind == 0xfffe and len(form) >= 26: kind = struct.unpack_from("<H", form, 24)[0]
    if not 0 < wide <= 64 or not rate or bits not in (8, 16, 24, 32, 64): return None
    count = len(body)//(bits//8*wide)*wide
    if kind == 3 and bits >= 32: a = np.frombuffer(body, f"<f{bits//8}", count).astype("f4")
    elif kind != 1 or bits == 64: return None
    elif bits == 8: a = (np.frombuffer(body, "u1", count).astype("f4")-128)/128
    elif bits == 24:
        raw = np.frombuffer(body, "u1", count*3).reshape(-1, 3).astype("i4"); v = raw[:, 0] | raw[:, 1] << 8 | raw[:, 2] << 16; a = (v-((v & 0x800000) << 1)).astype("f4")/8388608
    else: a = np.frombuffer(body, f"<i{bits//8}", count).astype("f4")/float(1 << bits-1)
    return np.nan_to_num(a.reshape(-1, wide)), rate


def warmth(kelvin):
    """The linear color of a thing that glows at this heat, at one brightness."""
    t = min(max(kelvin, 1000), 40000)/100
    r = 255 if t <= 66 else 329.7*(t-60)**-.1332
    g = 99.47*math.log(t)-161.12 if t <= 66 else 288.12*(t-60)**-.0755
    b = 255 if t >= 66 else 0 if t <= 19 else 138.52*math.log(t-10)-305.04
    c = linear(np.clip([r, g, b], 0, 255)/255); return c/max(c @ (.2126, .7152, .0722), 1e-6)


def turned_sky(light, R):
    """A sky picture turned about. R takes a way in the dome to a way in the world."""
    h, w = light.shape[:2]
    lat = (.5-(np.arange(h)+.5)/h)*np.pi; lon = (.5-(np.arange(w)+.5)/w)*2*np.pi
    c = np.cos(lat)[:, None]
    ways = np.stack((c*np.sin(lon), np.repeat(np.sin(lat)[:, None], w, 1), c*np.cos(lon)), -1) @ R
    u = (.5-np.arctan2(ways[..., 0], ways[..., 2])/(2*np.pi))*w-.5; v = (.5-np.arcsin(np.clip(ways[..., 1], -1, 1))/np.pi)*h-.5
    u0, v0 = np.floor(u).astype(int), np.floor(v).astype(int); a, b = (u-u0)[..., None], (v-v0)[..., None]
    x0, x1 = u0 % w, (u0+1) % w; y0, y1 = np.clip(v0, 0, h-1), np.clip(v0+1, 0, h-1)
    return ((light[y0, x0]*(1-a)+light[y0, x1]*a)*(1-b)+(light[y1, x0]*(1-a)+light[y1, x1]*a)*b).astype("f4")


# ---- shapes ----------------------------------------------------------------------------------------------------------------
def ears(p, ring, normal):
    """A face that is not convex as triangles of its corner numbers."""
    axis = int(np.argmax(np.abs(normal))); q = p[ring][:, [(axis+1) % 3, (axis+2) % 3]]
    if normal[axis] < 0: q = q[:, ::-1]
    left, out, miss, i = list(range(len(ring))), [], 0, 0
    turns = lambda u, v, s: (q[v][0]-q[u][0])*(s[..., 1]-q[u][1])-(q[v][1]-q[u][1])*(s[..., 0]-q[u][0])
    while len(left) > 3:
        n = len(left); a, b, c = left[(i-1) % n], left[i % n], left[(i+1) % n]
        ok = turns(a, b, q[c]) > 0
        if ok:
            rest = [j for j in left if j not in (a, b, c)]; s = q[rest]
            ok = not ((turns(a, b, s) > 0) & (turns(b, c, s) > 0) & (turns(c, a, s) > 0)).any()
        if ok or miss > n: out.append((a, b, c)); left.pop(i % n); miss = 0
        else: i += 1; miss += 1
    out.append(tuple(left))
    return out


def triangles(p, counts, index, note):
    """Faces as triangles of corners, and the face of each."""
    start = np.cumsum(counts)-counts; many = np.maximum(counts-2, 0); total = int(many.sum())
    face = np.repeat(np.arange(len(counts)), many); step = np.arange(total)-np.repeat(np.cumsum(many)-many, many)+1
    first = start[face]; tri = np.stack((first, first+step, first+step+1), 1)
    if (counts > 3).any():
        of = np.repeat(np.arange(len(counts)), counts); place = np.arange(len(index))-start[of]
        ahead = start[of]+(place+1) % np.maximum(counts[of], 1); further = start[of]+(place+2) % np.maximum(counts[of], 1)
        here, there, then = p[index], p[index[ahead]], p[index[further]]
        across = np.cross(here, there); normal = np.stack([np.bincount(of, across[:, k], len(counts)) for k in range(3)], 1)
        long = np.linalg.norm(normal, axis=1, keepdims=True)
        bend = np.einsum("ij,ij->i", np.cross(there-here, then-there), (normal/np.maximum(long, 1e-20))[of])
        size = np.einsum("ij,ij->i", there-here, there-here)
        hollow = np.flatnonzero((np.bincount(of, bend < -1e-6*size-1e-20, len(counts)) > 0) & (counts > 3))
        if len(hollow):
            if counts[hollow].sum() > 400_000 or counts[hollow].max() > 4000: note("Faces that are not convex are cut as fans, as there are very many of them.")
            else:
                offset = np.cumsum(many)-many
                for f in hollow.tolist():
                    cut = ears(p, index[start[f]:start[f]+counts[f]], normal[f]); tri[offset[f]:offset[f]+len(cut)] = np.array(cut)+start[f]
    return tri, face


def pointed(p, tri_points, count):
    """Smooth normals: every face gives its own to its points by its size."""
    a, b, c = (p[tri_points[:, k]] for k in range(3)); across = np.cross(b-a, c-a)
    out = np.zeros((count, 3))
    for k in range(3): out += np.stack([np.bincount(tri_points[:, k], across[:, j], count) for j in range(3)], 1)
    return out


def unit(n):
    long = np.linalg.norm(n, axis=-1, keepdims=True)
    return np.where(long > 1e-20, n/np.maximum(long, 1e-20), [0., 1., 0.])


def revolved(profile, sides=48):
    """A thing turned about z from rows of (radius, height, normal out, normal up). Gives points, normals and triangles."""
    a = np.linspace(0, 2*np.pi, sides+1); c, s = np.cos(a), np.sin(a); rows = np.asarray(profile, float)
    p = np.stack((rows[:, 0:1]*c, rows[:, 0:1]*s, np.repeat(rows[:, 1:2], sides+1, 1)), -1)
    n = np.stack((rows[:, 2:3]*c, rows[:, 2:3]*s, np.repeat(rows[:, 3:4], sides+1, 1)), -1)
    at = np.arange(len(rows)*(sides+1)).reshape(len(rows), sides+1)
    a0, a1, b0, b1 = at[:-1, :-1], at[:-1, 1:], at[1:, :-1], at[1:, 1:]
    tri = np.concatenate((np.stack((a0, a1, b1), -1).reshape(-1, 3), np.stack((a0, b1, b0), -1).reshape(-1, 3)))
    p, n = p.reshape(-1, 3), n.reshape(-1, 3)
    x, y, z = (p[tri[:, k]] for k in range(3))
    return p, n, tri[np.linalg.norm(np.cross(y-x, z-x), axis=1) > 1e-12]


def solid(kind, q):
    """Cube, Sphere and their like as points, normals and triangles, in their own frame. `q` is the prim."""
    if kind == "Cube":
        h = float(q.get("size", 2.))/2; p, n, tri = [], [], []
        for axis in range(3):
            for side in (-1, 1):
                u, v = (axis+1) % 3, (axis+2) % 3
                corners = np.zeros((4, 3)); corners[:, axis] = side*h; corners[:, u] = np.array([-h, h, h, -h])*side; corners[:, v] = [-h, -h, h, h]
                tri += [(len(p), len(p)+1, len(p)+2), (len(p), len(p)+2, len(p)+3)]; p += list(corners); n += [np.eye(3)[axis]*side]*4
        return np.array(p), np.array(n), np.array(tri)
    along = str(q.get("axis", "Z"))
    if kind == "Plane":
        w, l = float(q.get("width", 2.))/2, float(q.get("length", 2.))/2; axis = "XYZ".index(along)
        u, v = {0: (2, 1), 1: (0, 2), 2: (0, 1)}[axis]
        p = np.zeros((4, 3)); p[:, u] = [-w, w, w, -w]; p[:, v] = [-l, -l, l, l]; n = np.tile(np.eye(3)[axis], (4, 1))
        tri = np.array([(0, 1, 2), (0, 2, 3)])
        if np.cross(p[1]-p[0], p[2]-p[0]) @ n[0] < 0: tri = tri[:, ::-1]
        return p, n, tri
    round_ = np.linspace(-np.pi/2, np.pi/2, 25)
    if kind == "Sphere":
        r = float(q.get("radius", 1.)); return revolved(np.stack((r*np.cos(round_), r*np.sin(round_), np.cos(round_), np.sin(round_)), 1))
    half = float(q.get("height", 2. if kind in ("Cylinder", "Cylinder_1", "Cone") else 1.))/2
    r = float(q.get("radius", .5 if kind.startswith("Capsule") else 1.))
    low, top = float(q.get("radiusBottom", r)), float(q.get("radiusTop", r))
    if kind == "Cone": low, top = r, 0.
    slope = np.array([2*half, low-top]); slope = slope/max(np.linalg.norm(slope), 1e-12)
    side = [(low, -half, *slope), (top, half, *slope)]
    if kind.startswith("Capsule"):
        rows = [(low*math.cos(a), -half+low*math.sin(a), math.cos(a), math.sin(a)) for a in round_[:13]]+[(top*math.cos(a), half+top*math.sin(a), math.cos(a), math.sin(a)) for a in round_[12:]]
        p, n, tri = revolved(rows)
    else:
        parts = [[(0, -half, 0, -1), (low, -half, 0, -1)], side]+([[(top, half, 0, 1), (0, half, 0, 1)]] if top > 0 else [])
        made = [revolved(rows) for rows in parts]; base = np.cumsum([0]+[len(m[0]) for m in made])
        p = np.concatenate([m[0] for m in made]); n = np.concatenate([m[1] for m in made]); tri = np.concatenate([m[2]+b for m, b in zip(made, base)])
    if along != "Z":
        order = [2, 0, 1] if along == "X" else [1, 2, 0]           # turned about, not mirrored
        p, n = p[:, order], n[:, order]
    return p, n, tri


# ---- the world as a stage ----------------------------------------------------------------------------------------------------
SHAPED = ("Cube", "Sphere", "Cylinder", "Cylinder_1", "Cone", "Capsule", "Capsule_1", "Plane")
DRAWN = ("Mesh", "BasisCurves", "Points", "PointInstancer", *SHAPED)
LAMPS = ("DistantLight", "SphereLight", "DiskLight", "RectLight", "CylinderLight", "DomeLight", "DomeLight_1")
UNDRAWN = ("Volume", "NurbsPatch", "NurbsCurves", "HermiteCurves", "TetMesh", "GeometryLight", "PluginLight", "MeshLight", "VolumeLight", "PortalLight", "ParticleField", "OpenVDBAsset")

NAMES = {  # our word: what MaterialX surfaces and MDL call it
    "diffuseColor": ("base_color", "diffuse_color_constant", "diffuse_texture", "baseColor", "diffuse_color", "diffuse_reflection_color", "diffuseColor"),
    "roughness": ("specular_roughness", "reflection_roughness_constant", "reflectionroughness_texture", "roughness", "specular_reflection_roughness"),
    "metallic": ("metalness", "base_metalness", "metallic_constant", "metallic_texture", "metallic"),
    "emissiveColor": ("emission_color", "emissive_color", "emissive_color_texture", "emissive"),
    "opacity": ("geometry_opacity", "opacity_constant", "opacity", "alpha", "opacity_texture"),
    "normal": ("geometry_normal", "normal", "normalmap_texture"),
}


class Build:
    def __init__(self, composer, stage, name):
        self.c, self.stage, self.note = composer, stage, composer.note
        meta = composer.root.root.meta
        self.unit = float(meta.get("metersPerUnit") or .01)
        self.U = TURN.copy() if str(meta.get("upAxis", "Y")).upper() == "Z" else np.eye(3)
        self.swap = [0, 2, 1] if self.U[1, 2] else [0, 1, 2]
        self.home, self.parts = False, []
        self.blender = str(meta.get("documentation", "")).startswith("Blender v")       # Blender counts light in its own way
        self.rate = composer.root.root.rate
        ranges = [l.meta for l, _ in composer.root.layers]
        start = next((float(m["startTimeCode"]) for m in ranges if "startTimeCode" in m), 0.)
        self.end = next((float(m["endTimeCode"]) for m in ranges if "endTimeCode" in m), None)
        composer.start = self.t0 = self.last = start
        self.top = stage.add(meta.get("defaultPrim") or name)
        self.tracks, self.nodes, self.mats, self.meshes, self.skeletons, self.images, self.pictures, self.counted, self.skip = [], {}, {}, {}, {}, {}, {}, {}, set()
        self.root = Prim(composer, composer.base(composer.root), "/", "")

    def count(self, what): self.counted[what] = self.counted.get(what, 0)+1

    def find(self, path):
        prim = self.root
        for name in str(path).split(".")[0].split("/"):
            if not name: continue
            prim = prim.kids.get(name)
            if prim is None: return None
        return prim

    # ---- places and times -----------------------------------------------------------------------------------------------
    def moments(self, *times):
        """The times a clip is looked at: those of its keys and every frame between."""
        keys = np.unique(np.concatenate([np.asarray(t, float) for t in times]))
        keys = keys[np.isfinite(keys)]
        if not len(keys): return np.array([self.t0])
        low, high = max(keys[0], self.t0), keys[-1] if self.end is None else min(keys[-1], self.end)
        if high <= low: return np.array([min(max(keys[-1], self.t0), low)])
        step = max(1., math.ceil((high-low)/4000))
        out = np.unique(np.concatenate(([low, high], keys[(keys > low) & (keys < high)], np.arange(math.floor(low)+1, high, step))))
        self.last = max(self.last, float(high))
        return out

    def when(self, *moving):
        """Shared times of some attributes as `moving` gives them."""
        changing = [v[0] for v in moving if v is not None and len(v[0]) > 1]
        return self.moments(*changing) if changing else np.array([self.t0])

    def key(self, node, what, times, values):
        """A track, if it changes anything."""
        values = np.asarray(values, "f4")
        if len(times) > 1 and np.abs(values-values[:1]).max() > 1e-7: self.tracks.append((node, what, np.asarray(times, float), values))

    def local(self, prim):
        """The transform of a prim, in the frame of the file, at all its times: (times, matrices, resets)."""
        order = list(prim.get("xformOpOrder", [])); reset = "!resetXformStack!" in order
        if reset: order = order[len(order)-order[::-1].index("!resetXformStack!"):]
        ops = []
        for word in order[:200]:
            back = word.startswith("!invert!"); name = word[8:] if back else word
            moving = prim.moving(name)
            if moving is None:
                v = prim.get(name)
                if v is None: continue
                moving = np.array([self.t0]), np.asarray(v)[None]
            ops.append((name.split(":")[1] if ":" in name else name, back, *moving))
        times = self.when(*((t, v) for _, _, t, v in ops))
        M = four(count=len(times))
        for kind, back, t, v in ops:
            v = np.asarray(v, float)
            v = slerped(t, v, times) if kind == "orient" else sample(t, v, times)
            if kind == "translate": op = four(t=v.reshape(len(times), 3))
            elif kind == "scale": op = four(np.eye(3)*v.reshape(len(times), 1, 3))
            elif kind[:-1] in ("translate", "scale", "rotate") and kind[-1] in "XYZ":
                row = np.full((len(times), 3), 1. if kind[:-1] == "scale" else 0.); row[:, "XYZ".index(kind[-1])] = v.reshape(len(times))
                op = four(t=row) if kind[:-1] == "translate" else four(np.eye(3)*row[:, None, :]) if kind[:-1] == "scale" else four(turn(row, "XYZ"))
            elif kind.startswith("rotate") and sorted(kind[6:]) == ["X", "Y", "Z"]: op = four(turn(v.reshape(len(times), 3), kind[6:]))
            elif kind == "orient": op = four(rotations(v))
            elif kind == "transform": op = v.reshape(len(times), 4, 4).transpose(0, 2, 1)
            else: self.note(f"A transform of the kind {kind[:40]} is not known and is left out."); continue
            if back: op = np.linalg.pinv(op)
            M = M @ op
        if not np.isfinite(M).all(): raise Broken(f"The file is damaged: {prim.name} stands nowhere")
        return times, M, reset

    def ours(self, M):
        """Matrices of the file in metres with y up."""
        out = np.array(M, float)
        out[..., :3, :3] = self.U @ out[..., :3, :3] @ self.U.T
        out[..., :3, 3] = out[..., :3, 3] @ self.U.T*self.unit
        return out

    def split(self, M):
        move, R, size = apart(M); A = M[..., :3, :3]
        if np.abs(R*size[..., None, :]-A).max() > 1e-3*max(np.abs(A).max(), 1e-9): self.note("Some things lean to one side, which a stage cannot say. They stand up straight.")
        return move, R, size

    def node(self, prim):
        """The node of a prim, made with all above it when something needs it."""
        if prim.path == "/": return self.top
        if prim.path in self.nodes: return self.nodes[prim.path]
        up = prim.up
        if (prim.type == "Camera" or prim.type in DRAWN or prim.type in LAMPS and not prim.type.startswith("Dome")) and up.type == "Xform" and not self.standing(prim) and not prim.has("xformOpOrder") and (len(self.standing(up)) == 1 or self.home and "ashen" in self.said(up)):
            k = self.nodes[prim.path] = self.node(up)                    # a surface, a lens or a lamp alone and unmoved is that of the one holding it
            self.showing(prim, k)
            return k
        times, M, reset = self.local(prim)
        if prim.type in ("", "Scope"): times, M, reset = np.array([self.t0]), four(), False       # only a thing of a kind stands somewhere
        up = self.top if reset else self.node(prim.up)
        move, R, size = self.split(self.ours(M)); q = quaternions(R).reshape(-1, 4)
        k = self.stage.add(prim.name, up, move=tuple(move[0]), turn=tuple(q[0]), size=tuple(size[0]))
        self.nodes[prim.path] = k
        self.key(k, "move", times, move); self.key(k, "turn", times, q); self.key(k, "size", times, size)
        self.showing(prim, k)
        if said := self.said(prim): self.stage.nodes[k].more = said
        return k

    def said(self, prim):
        """What a prim keeps as properties of its own."""
        out = {}
        for name in prim.props():
            if name.startswith("userProperties:") and next((s.props[name].type for s, *_ in prim.opinions if name in s.props), "") == "string" and isinstance(v := prim.get(name), str): out[name[15:]] = str(v)
        return out

    def showing(self, prim, node):
        """What hides and shows over time does so by shrinking to nothing."""
        got = prim.raw("visibility")
        if got is None or got[0] is None: return
        times, seen = got[0], np.array([real(v) != "invisible" for v in got[1]])
        if seen.all() or not seen.any(): return
        rows = self.stage.nodes[node]; size = np.asarray(rows.size, float)
        old = next((t for t in self.tracks if t[0] == node and t[1] == "size"), None)
        flips = times[1:][seen[1:] != seen[:-1]]
        if self.end is not None: flips = flips[flips <= self.end]
        at = np.unique(np.concatenate(([self.t0], flips, flips-.001, *(() if old is None else (old[2],))))); at = at[at >= self.t0]
        shown = seen[np.clip(np.searchsorted(times, at, "right")-1, 0, len(times)-1)]
        sizes = sample(old[2], old[3], at) if old is not None else np.tile(size, (len(at), 1))
        if old is not None: self.tracks = [t for t in self.tracks if t is not old]
        self.last = max(self.last, float(at[-1]))
        rows.size = tuple(sizes[0]*shown[0])
        self.key(node, "size", at, sizes*shown[:, None])
        self.note("Things that hide and show as time goes do so by shrinking to nothing.")

    # ---- the walk ---------------------------------------------------------------------------------------------------------
    def standing(self, prim): return [k for k in prim.kids.values() if k.specifier == 0 and k.meta("active", True)]

    def walk(self):
        todo, seen = [self.root], 0
        while todo:                                                      # first find what only serves as a mould for copies
            prim = todo.pop(); seen += 1
            if prim.type in ("Xform", "SkelRoot") and len(self.said(prim).get("ashen", "")) > 200 and not self.home:      # a scene of Ashen keeps its own axes, whichever way up the file is
                self.home = True; self.stage.nodes[self.top].turn = tuple(quaternions(self.U)); self.U, self.swap = np.eye(3), [0, 1, 2]
            if prim.type == "PointInstancer": self.skip.update(prim.to("prototypes"))
            if seen > 500_000: raise Broken("The file holds more things than Ashen can take")
            todo += self.standing(prim)
        self.visit(self.root, dict(purpose="default", hidden=False, material=None, strong=False, skeleton=None, animation=None))

    def inherited(self, prim, ctx):
        """What a prim hands down to what stands under it."""
        ctx = dict(ctx)
        purpose = prim.get("purpose")
        if purpose and ctx["purpose"] == "default": ctx["purpose"] = purpose
        got = prim.raw("visibility")
        if got is not None:
            times, values = got
            if times is None: values = [values]
            else:
                # Visibility holds from the last key at or before the start.
                first = max(0, np.searchsorted(times, self.t0, "right")-1)
                last = len(times) if self.end is None else np.searchsorted(times, self.end, "right")
                values = values[first:max(first+1, last)]
            if all(real(x) == "invisible" for x in values): ctx["hidden"] = True
        for name in ("material:binding:preview", "material:binding", "material:binding:full"):
            to = prim.to(name)
            if to:
                if not ctx["strong"]:
                    ctx["material"] = to[0]; ctx["strong"] = prim.info(name, "bindMaterialAs") == "strongerThanDescendants"
                break
        if any(n.startswith("material:binding:collection") for n in prim.props()): self.note("Materials given to collections stay out.")
        for key, name in (("skeleton", "skel:skeleton"), ("animation", "skel:animationSource")):
            to = prim.to(name)
            if to: ctx[key] = to[0]
        return ctx

    def visit(self, prim, ctx):
        if prim.path != "/":
            ctx = self.inherited(prim, ctx)
            if prim.meta("clips"): self.note("Animation kept in other files as value clips stays out.")
            if prim.type in ("Xform", "SkelRoot") and self.said(prim): self.node(prim)
            self.thing(prim, ctx)
            if prim.type == "PointInstancer": return
        for kid in self.standing(prim):
            if kid.path not in self.skip: self.visit(kid, ctx)

    def thing(self, prim, ctx):
        kind = prim.type
        if ctx["hidden"] and (kind in DRAWN or kind in LAMPS or kind == "Camera"): self.count("hidden"); return
        if kind in DRAWN or kind in LAMPS:
            if ctx["purpose"] in ("proxy", "guide"): self.count(ctx["purpose"]); return
        if kind == "Mesh" and ctx["skeleton"] and prim.has("primvars:skel:jointIndices") and self.skinned(prim, ctx): return
        if kind == "PointInstancer": self.instancer(prim, ctx)
        elif kind in DRAWN:
            mesh, names, rest, track = self.geometry(prim, ctx)
            if mesh is None: return
            k = self.node(prim); n = self.stage.nodes[k]
            if n.mesh is not None and self.home and "ashen" in (n.more or {}) and not names and not n.shapes:
                n.mesh = self.stage.put(self.stage.meshes[n.mesh][0], [*self.stage.meshes[n.mesh][1], *self.stage.meshes[mesh][1]]); return
            if n.mesh is not None: k = self.stage.add(prim.name, k); n = self.stage.nodes[k]
            n.mesh = mesh
            if names: n.shapes = tuple(rest)
            if track is not None: self.key(k, "shapes", *track)
        elif kind == "Camera": self.camera(prim)
        elif kind in ("DomeLight", "DomeLight_1"): self.dome(prim)
        elif kind in LAMPS: self.lamp(prim)
        elif kind == "SpatialAudio": self.sound(prim)
        elif kind in UNDRAWN: self.count(kind)

    def aimed(self, prim):
        """The node that carries a camera or a lamp. It looks along its own -z."""
        k = self.node(prim)
        if np.allclose(self.U, np.eye(3)): return k
        return self.stage.add(prim.name+"_aim", k, turn=tuple(quaternions(self.U)))

    def world(self, prim):
        """Where a prim stands at the start, in the frame of the stage."""
        k, M = self.node(prim), np.eye(4)
        while k >= 0:
            n = self.stage.nodes[k]; M = (four(rotations(n.turn)*np.asarray(n.size)[None, None, :], np.asarray(n.move)[None])[0]) @ M; k = n.up
        return M

    def series(self, prim, names):
        """Some attributes of a prim at shared times."""
        got = {n: prim.moving(n) for n in names}
        times = self.when(*got.values())
        return times, {n: sample(v[0], v[1].astype(float), times) for n, v in got.items() if v is not None}

    # ---- cameras, lamps, sounds -------------------------------------------------------------------------------------------
    def camera(self, prim):
        flat = prim.get("projection") == "orthographic"
        if flat: self.note("Cameras without perspective are seen with a narrow lens instead.")
        if prim.get("horizontalApertureOffset", 0) or prim.get("verticalApertureOffset", 0): self.note("Camera lens shift is left out.")
        times, got = self.series(prim, ("focalLength", "verticalAperture"))
        focal = got.get("focalLength", np.full(len(times), float(prim.get("focalLength", 50.))))
        high = got.get("verticalAperture", np.full(len(times), float(prim.get("verticalAperture", 15.2908))))
        fov = np.full(len(times), .02) if flat else 2*np.arctan(high/np.maximum(2*focal, 1e-6))
        wide = float(prim.get("horizontalAperture", 20.955))
        k = self.aimed(prim); self.stage.nodes[k].eye = {"fov": float(fov[0]), "aspect": float(wide/max(float(high[0]), 1e-6))}
        self.key(k, "fov", times, fov)

    def light(self, prim, name, other):
        v = prim.get("inputs:"+name)
        return prim.get(name, other) if v is None else v

    def tint(self, prim, color):
        if self.light(prim, "enableColorTemperature", False): color = color*warmth(float(self.light(prim, "colorTemperature", 6500.)))
        return color

    def lamp(self, prim):
        kind = prim.type; times, got = self.series(prim, ("inputs:intensity", "inputs:exposure", "inputs:color"))
        intensity = got.get("inputs:intensity", np.full(len(times), float(self.light(prim, "intensity", 50000. if kind == "DistantLight" else 1.))))
        power = intensity*2.**got.get("inputs:exposure", np.full(len(times), float(self.light(prim, "exposure", 0.))))
        color = self.tint(prim, got.get("inputs:color", np.tile(np.asarray(self.light(prim, "color", (1., 1., 1.)), float), (len(times), 1))))
        top = max(1., float(color.max())); color = color/top; power = power*top
        normalize = bool(self.light(prim, "normalize", False)) or self.blender
        grow = np.linalg.norm(self.world(prim)[:3, :3], axis=0)[self.swap]                 # how large it stands, along its own axes
        lamp = dict(kind="point", color=None, power=0., radius=0.)
        if kind == "DistantLight":
            angle = float(self.light(prim, "angle", .53))
            if self.blender: angle *= 2
            factor = 4. if normalize or angle <= 0 else math.pi*math.sin(math.radians(min(angle, 180))/2)**2
            lamp.update(kind="sun", radius=angle/2); power = power*factor
        else:
            if kind in ("SphereLight", "CylinderLight"):
                r = float(self.light(prim, "radius", .5)); wide = r*float(grow.mean())
                if kind == "CylinderLight":
                    area = 2*math.pi*wide*float(self.light(prim, "length", 1.))*float(grow[0])
                    self.note("A tube light shines as a ball of the same strength.")
                else: area = 4*math.pi*wide**2
                point = bool(prim.get("treatAsPoint", False)) or area <= 0
                power = power/4 if normalize or point else power*area/4
                lamp["radius"] = 0. if point else wide*self.unit
            else:                                                       # a flat light shines to one side only
                if kind == "DiskLight": r = float(self.light(prim, "radius", .5)); area = math.pi*r*r*float(grow[0]*grow[1])
                else: area = float(self.light(prim, "width", 1.))*float(self.light(prim, "height", 1.))*float(grow[0]*grow[1])
                if not normalize: power = power*area
                lamp.update(kind="spot", spread=180., radius=math.sqrt(max(area, 0)/math.pi)*self.unit)
                if self.light(prim, "texture:file", None): self.note("The picture on a flat light is left out.")
            if not self.blender: power = power*self.unit**2             # it shines in the units of its file
            cone = self.light(prim, "shaping:cone:angle", None)
            if cone is not None and float(cone) <= 90: lamp.update(kind="spot", spread=2*float(cone))
            if self.light(prim, "shaping:ies:file", None): self.note("The measured beam of a light is left out.")
        lamp["power"], lamp["color"] = float(power[0]), tuple(float(v) for v in color[0])
        k = self.aimed(prim); self.stage.nodes[k].lamp = lamp
        self.key(k, "power", times, power); self.key(k, "hue", times, color)

    def dome(self, prim):
        if self.stage.sky is not None: self.note("Only the first of several sky lights is kept."); return
        strength = self.tint(prim, np.asarray(self.light(prim, "color", (1., 1., 1.)), float))*float(self.light(prim, "intensity", 1.))*2.**float(self.light(prim, "exposure", 0.))
        name = self.light(prim, "texture:file", None)
        picture = self.image(name) if name else None
        if picture is None:
            self.stage.sky = np.tile(np.asarray(strength, "f4"), (16, 32, 1)); return
        if self.light(prim, "texture:format", "automatic") not in ("automatic", "latlong"): self.note("The sky picture is not an equirectangular one and is read as if it were.")
        light = self.lit(picture, prim.info("inputs:texture:file", "colorSpace"))[..., :3]
        if light.shape[1] > 4096:
            step = int(math.ceil(light.shape[1]/4096)); h, w = max(light.shape[0]//step, 1)*step, light.shape[1]//step*step
            light = light[:h, :w].reshape(h//step, step, w//step, step, 3).mean((1, 3))
        u, _, v = np.linalg.svd(self.world(prim)[:3, :3] @ self.U); R = u @ v
        if np.linalg.det(R) < 0: R = -R
        if prim.type == "DomeLight_1" and self.U[1, 2] and prim.get("poleAxis", "scene") in ("scene", "Z"): R = R @ np.array([[1., 0, 0], [0, 0, -1], [0, 1, 0]])
        if not np.allclose(R, np.eye(3), atol=1e-4): light = turned_sky(light, R)
        self.stage.sky = np.asarray(light*strength, "f4")

    def sound(self, prim):
        name = prim.get("filePath")
        if not name or not isinstance(name, Asset): return
        if not name.lower().endswith(".wav"): self.note(f"The sound {name[-80:]} is not a .wav file and stays out."); return
        found = self.c.find(name, name.layer)
        if not found: return
        got = wave(self.c.bytes(found))
        if got is None: self.note(f"The sound {name[-80:]} is packed in a way Ashen does not read."); return
        samples, rate = got; mode = str(prim.get("playbackMode", "onceFromStart"))
        start = float(prim.get("startTime", self.t0)); skip = float(prim.get("mediaOffset", 0.))
        if skip > 0: samples = samples[int(skip*rate):]
        end = float(prim.get("endTime", 0.))
        if mode.endswith("ToEnd") and end > start: samples = samples[:int((end-start)/self.rate*rate)]
        at = 0. if mode == "loopFromStage" else max(start-self.t0, 0)/self.rate
        self.stage.sounds.append(Sound(prim.name, samples, rate, at, float(prim.get("gain", 1.)), mode.startswith("loop")))
        if prim.get("auralMode", "spatial") == "spatial": self.stage.nodes[self.node(prim)].sound = len(self.stage.sounds)-1

    # ---- pictures and materials ---------------------------------------------------------------------------------------------
    def image(self, name):
        """A picture as (numbers, whether they are linear light): rows from the top, three or four to a dot."""
        if not isinstance(name, Asset) or not name: return None
        text = str(name)
        if "<UDIM>" in text: self.note("Pictures spread over many tiles show their first tile only."); text = text.replace("<UDIM>", "1001")
        found = self.c.find(text, name.layer)
        if not found: return None
        if found in self.images: return self.images[found]
        out = None
        try:
            data = self.c.bytes(found)
            if data[:4] == b"v/1\x01": out = openexr(data), True
            elif data[:2] == b"#?": out = radiance(data), True
            else:
                im = Image.open(BytesIO(data))
                if im.width*im.height > 1 << 26: raise Broken("A picture states a size that cannot be")
                if im.mode.startswith(("I", "F")):
                    a = np.asarray(im, "f4"); a = a/(65535 if a.max() > 255 else 255)
                    out = np.uint8(np.clip(np.dstack([a]*3), 0, 1)*255+.5), False
                else:
                    holes = im.mode in ("RGBA", "LA", "PA") or "transparency" in im.info
                    out = np.asarray(im.convert("RGBA" if holes else "RGB")), False
        except Broken as e: self.note(f"{e}. {text[-80:]} is left out.")
        except Exception: self.note(f"The picture {text[-80:]} is damaged or of a kind Ashen does not read. It is left out.")
        self.images[found] = out
        return out

    def lit(self, picture, space):
        """A picture as linear light."""
        a, is_linear = picture
        if is_linear: return np.asarray(a, "f4")
        out = a.astype("f4")/255
        if str(space or "").lower() not in ("raw", "data"): out[..., :3] = linear(out[..., :3])
        return out

    def shader(self, prim, name, deep=0):
        """What feeds an input: ("value", v, prim), ("picture", what), ("primvar", name) or None when nothing is said."""
        if deep > 16: return None
        to = prim.to(name)
        if to:
            path, _, out = to[0].partition(".")
            other = self.find(path)
            if other is None: return None
            if out.startswith("inputs:") or other.type != "Shader": return self.shader(other, out, deep+1)
            return self.output(other, out[8:], deep+1)
        v = prim.get(name)
        return None if v is None else ("value", v, prim)

    def output(self, node, out, deep):
        ident = str(node.get("info:id", ""))
        if ident == "UsdUVTexture" or ident.startswith(("ND_image", "ND_tiledimage", "ND_UsdUVTexture")):
            file = self.shader(node, "inputs:file", deep)
            if not file or file[0] != "value": return None
            st, xf = self.coords(node, "inputs:st" if node.has("inputs:st") else "inputs:texcoord", deep)
            space = node.get("inputs:sourceColorSpace") or file[2].info("inputs:file", "colorSpace") or ("auto" if ident.endswith("UVTexture") or "color" in ident else "raw")
            fallback = node.get("inputs:fallback", node.get("inputs:default"))
            tiles = node.get("inputs:uvtiling")
            if tiles is not None and xf is None: xf = np.diag([*np.asarray(tiles, float)[:2], 1.])
            wraps = {"clamp": 33071, "black": 33071, "mirror": 33648, "constant": 33071}
            return ("picture", dict(file=file[1], out=out if ident.endswith("UVTexture") else "rgb" if "color" in ident or "vector" in ident else "r", st=st, xf=xf, space=str(space).lower(),
                                    scale=np.resize(np.asarray(node.get("inputs:scale", (1, 1, 1, 1)), float), 4), bias=np.resize(np.asarray(node.get("inputs:bias", (0, 0, 0, 0)), float), 4),
                                    wrap=tuple(wraps.get(str(node.get(k, node.get(j, ""))), 10497) for k, j in (("inputs:wrapS", "inputs:uaddressmode"), ("inputs:wrapT", "inputs:vaddressmode"))),
                                    fallback=None if fallback is None else np.resize(np.asarray(fallback, float), 4)))
        if ident.startswith("ND_texcoord"): return ("primvar", "st")
        if ident.startswith(("UsdPrimvarReader", "ND_geompropvalue", "ND_UsdPrimvarReader")):
            name = self.shader(node, "inputs:varname" if node.has("inputs:varname") else "inputs:geomprop", deep)
            return ("primvar", str(name[1])) if name and name[0] == "value" else None
        if ident.startswith("ND_normalmap"): return self.shader(node, "inputs:in", deep)
        if ident.startswith("ND_constant"): return self.shader(node, "inputs:value", deep)
        if ident.startswith(("ND_convert", "ND_swizzle", "ND_extract", "ND_separate")):
            got = self.shader(node, "inputs:in", deep)
            if got and got[0] == "picture" and out[-1:] in ("r", "g", "b", "x", "y", "z"): return ("picture", dict(got[1], out={"x": "r", "y": "g", "z": "b"}.get(out[-1], out[-1])))
            return got
        if ident.startswith("ND_multiply"):
            a, b = self.shader(node, "inputs:in1", deep), self.shader(node, "inputs:in2", deep)
            if a and b and a[0] == "value": a, b = b, a
            if a and b and b[0] == "value":
                if a[0] == "picture": return ("picture", dict(a[1], scale=a[1]["scale"]*np.r_[np.resize(np.asarray(b[1], float), 3), 1]))
                if a[0] == "value": return ("value", np.asarray(a[1], float)*np.asarray(b[1], float), node)
        self.note(f"A shader node of the kind {ident[:60] or 'without a name'} is not read. What it gives keeps its plain value.")
        return None

    def coords(self, node, name, deep):
        """Which primvar places a picture, and the matrix that moves it about."""
        to = node.to(name)
        if not to or deep > 16: return "st", None
        path, _, out = to[0].partition(".")
        other = self.find(path)
        if other is None: return "st", None
        if other.type != "Shader" or out.startswith("inputs:"): return self.coords(other, out, deep+1)
        ident = str(other.get("info:id", ""))
        if ident in ("UsdTransform2d", "ND_UsdTransform2d", "ND_place2d_vector2"):
            st, xf = self.coords(other, "inputs:in" if other.has("inputs:in") else "inputs:texcoord", deep+1)

            def said(word, other_word, rest):
                got = self.shader(other, "inputs:"+word) or self.shader(other, "inputs:"+other_word)
                return np.asarray(got[1] if got and got[0] == "value" else rest, float)
            move, size = said("translation", "offset", (0, 0)), said("scale", "scale", (1, 1))
            angle = math.radians(float(said("rotation", "rotate", 0)))
            c, s = math.cos(angle), math.sin(angle)
            M = np.array([[c*size[0], -s*size[1], move[0]], [s*size[0], c*size[1], move[1]], [0, 0, 1.]])
            return st, M if xf is None else M @ xf
        got = self.output(other, out[8:], deep+1)
        return (got[1], None) if got and got[0] == "primvar" else ("st", None)

    def surface(self, material):
        """The inputs of the surface shader of a material, by the names UsdPreviewSurface gives them."""
        names = [n for n in ("outputs:surface", "outputs:mtlx:surface", "outputs:ri:surface", "outputs:mdl:surface", "outputs:glslfx:surface", "outputs:arnold:surface") if material.to(n)]
        names += [n for n in material.props() if n.startswith("outputs:") and n.endswith(":surface") and n not in names and material.to(n)]
        shader, name, deep = material, names[0] if names else None, 0
        while name and deep < 16:
            path, _, out = shader.to(name)[0].partition(".")
            shader = self.find(path); deep += 1
            if shader is None or shader.type == "Shader": break
            name = out if shader.to(out) else None
        if shader is None or shader.type != "Shader":
            shader = next((k for k in material.kids.values() if k.type == "Shader" and str(k.get("info:id", "")) == "UsdPreviewSurface"), None)
            if shader is None: self.note(f"The material {material.name} has no surface Ashen reads. It is plain grey."); return {}
        ident = str(shader.get("info:id", "") or shader.get("info:mdl:sourceAsset:subIdentifier", ""))
        inputs = {}
        if ident in ("UsdPreviewSurface", "ND_UsdPreviewSurface_surfaceshader"):
            for n in shader.props():
                if n.startswith("inputs:") and (got := self.shader(shader, n)) is not None: inputs[n[7:]] = got
            return inputs
        said = lambda n: self.shader(shader, "inputs:"+n) if shader.has("inputs:"+n) else None
        for word, others in NAMES.items():
            for other in others:
                if (got := said(other)) is None: continue
                if other.endswith("_texture"):                       # MDL names its pictures right on the shader
                    if got[0] != "value" or not isinstance(got[1], Asset) or not got[1]: continue
                    color = word in ("diffuseColor", "emissiveColor")
                    got = ("picture", dict(file=got[1], out="rgb" if color or word == "normal" else "r", st="st", xf=None, space="auto" if color else "raw",
                                          scale=np.array((2., 2, 2, 1) if word == "normal" else (1., 1, 1, 1)), bias=np.array((-1., -1, -1, 0) if word == "normal" else (0., 0, 0, 0)), wrap=(10497, 10497), fallback=None))
                    inputs[word] = got
                elif word == "normal" and got[0] == "picture" and np.allclose(got[1]["scale"][:3], 1): inputs.setdefault(word, ("picture", dict(got[1], scale=np.array((2., 2, 2, 1)), bias=np.array((-1., -1, -1, 0)))))
                elif word != "normal" or got[0] == "picture": inputs.setdefault(word, got)
        number = lambda n, rest: float(np.ravel(got[1])[0]) if (got := said(n)) and got[0] == "value" else rest
        if "standard_surface" in ident:
            inputs.setdefault("diffuseColor", ("value", (.8, .8, .8), shader)); inputs.setdefault("roughness", ("value", .2, shader))
            weight = number("base", 1.)
            if weight != 1 and inputs["diffuseColor"][0] == "value": inputs["diffuseColor"] = ("value", np.asarray(inputs["diffuseColor"][1], float)*weight, shader)
        if "standard_surface" in ident: glow = number("emission", 0.)
        elif "open_pbr" in ident: glow = number("emission_luminance", 0.)/1000
        elif shader.has("info:mdl:sourceAsset"): glow = number("emissive_intensity", 40.)/1000 if number("enable_emission", 0.) else 0.
        else: glow = number("emissive_strength", 1.)
        if inputs.get("emissiveColor", ("",))[0] == "value": inputs["emissiveColor"] = ("value", np.resize(np.asarray(inputs["emissiveColor"][1], float), 3)*glow, shader)
        glass = number("transmission", number("transmission_weight", 0.))
        if glass > 0: inputs.setdefault("opacity", ("value", 1-.85*min(glass, 1), shader))
        if inputs.get("opacity", ("",))[0] == "value": inputs["opacity"] = ("value", float(np.mean(np.asarray(inputs["opacity"][1], float))), shader)
        kind = "MDL" if shader.has("info:mdl:sourceAsset") else "MaterialX" if ident.startswith("ND_") else "special"
        self.note(f"Materials made with {kind} shaders keep their color, roughness, metal, glow, opacity and bumps. The rest of them stays out." if inputs
                  else f"The material {material.name} is made with the shader {ident[:60] or shader.name}, which Ashen does not read. It is plain grey.")
        return inputs

    def material(self, path):
        """What a material says, ready to be a look: (key, dict)."""
        prim = self.find(path) if path else None
        if prim is None or prim.type != "Material":
            if path: self.note("A material that is asked for is not there.")
            return None, None
        key = tuple(id(s) for s, *_ in prim.opinions)
        if key in self.mats: return key, self.mats[key]
        inputs = self.surface(prim)
        out = dict(name=prim.name, color=[.18, .18, .18, 1.], rough=.5, metal=0., glow=(0., 0., 0.), veil=0, cutoff=.5, unlit=False,
                   base=None, finish=None, normal=None, shade=None, shine=None, ways=[(10497, 10497, 0, 0)]*4, uv={}, ink=False)
        if not inputs: out["color"] = [.5, .5, .5, 1.]
        value = lambda n, rest: np.asarray(got[1], float) if (got := inputs.get(n)) and got[0] == "value" else rest
        first = lambda n, rest: float(np.ravel(value(n, rest))[0])

        def placed(tex, role):
            out["uv"][role] = tex["st"], None if tex["xf"] is None else tuple(map(tuple, tex["xf"].tolist()))
            out["ways"][role] = (*tex["wrap"], 0, 0)

        def texture(n):
            got = inputs.get(n)
            if not got or got[0] != "picture": return None, None
            tex = got[1]; a = self.image(tex["file"])
            if a is None:
                if tex["fallback"] is not None: inputs[n] = ("value", tex["fallback"][:3] if n.endswith("Color") else tex["fallback"][0], prim)
                return None, None
            return tex, a

        def channel(tex, a):
            """One channel of a picture as numbers, after its scale and bias."""
            k = max("rgba".find(tex["out"]), 0) if len(tex["out"]) == 1 else 0
            data, is_linear = a
            if k < data.shape[2]: raw = data[..., k].astype("f4")/(1 if is_linear else 255)
            else: raw = np.ones(data.shape[:2], "f4")
            if tex["space"] == "srgb" and k < 3 and not is_linear: raw = linear(raw).astype("f4")
            return raw*np.float32(tex["scale"][k])+np.float32(tex["bias"][k])

        def colored(tex, a):
            """A color picture as a stage keeps one, with the factor that goes with it."""
            data, is_linear = a; scale, bias = tex["scale"][:3], tex["bias"][:3]
            pick = [0, 1, 2] if tex["out"] == "rgb" else [max("rgba".find(tex["out"]), 0)]*3
            pick = [min(k, data.shape[2]-1) for k in pick]
            srgbed = not is_linear and tex["space"] != "raw"
            plain = not is_linear and np.abs(bias).max() < 1e-6 and scale.min() >= 0 and scale.max() <= 1
            key_ = id(data), tuple(pick), srgbed, None if plain else (tuple(scale), tuple(bias))
            if key_ not in self.pictures:
                if plain and srgbed: made = data if pick == [0, 1, 2] and data.shape[2] == 3 else np.ascontiguousarray(data[..., pick])
                else:
                    v = data[..., pick].astype("f4")/(1 if is_linear else 255)
                    if srgbed: v = linear(v)
                    if not plain: v = v*scale.astype("f4")+bias.astype("f4")
                    made = np.uint8(np.clip(srgb(v), 0, 1)*255+.5)
                self.pictures[key_] = made, data
            return self.pictures[key_][0], scale if plain else np.ones(3)

        specular = first("useSpecularWorkflow", 0)
        flat = bool(specular) and "specularColor" in inputs and not np.any(value("specularColor", np.ones(3))) and "diffuseColor" in inputs and not np.any(value("diffuseColor", np.ones(3)))
        if flat: out["unlit"] = True
        elif specular: self.note("Materials made with a specular color are drawn as plain ones.")
        for word, said in (("clearcoat", "clear coat"), ("displacement", "displacement")):
            if inputs.get(word, ("",))[0] == "picture" or np.any(value(word, 0.)): self.note(f"The {said} of materials is left out.")

        source = "emissiveColor" if flat else "diffuseColor"
        tex, a = texture(source)
        if tex:
            out["base"], factor = colored(tex, a); out["color"][:3] = factor.tolist(); placed(tex, 0)
        elif inputs.get(source, ("",))[0] == "primvar":
            if inputs[source][1] == "displayColor": out["ink"] = True; out["color"][:3] = [1, 1, 1]
            else: self.note("Colors kept at the points are read only when they are the display colors.")
        else: out["color"][:3] = np.resize(value(source, np.array(out["color"][:3])), 3).tolist()
        if not flat:
            tex, a = texture("emissiveColor")
            if tex:
                strong = np.abs(tex["bias"][:3]).max() < 1e-6 and tex["scale"][:3].max() > 1
                out["shine"], factor = colored(dict(tex, scale=np.ones(4)) if strong else tex, a); placed(tex, 3)
                out["glow"] = tuple(np.maximum(tex["scale"][:3] if strong else factor, 0).tolist())
            else: out["glow"] = tuple(np.resize(value("emissiveColor", np.zeros(3)), 3).tolist())

        rough, metal = first("roughness", .5), first("metallic", 0.)
        (rt, ra), (mt, ma) = texture("roughness"), texture("metallic")
        if rt or mt:
            key_ = "finish", tuple((id(a_[0]), t["out"], t["space"], tuple(t["scale"]), tuple(t["bias"])) if t else None for t, a_ in ((rt, ra), (mt, ma)))
            if key_ not in self.pictures:
                parts = [channel(t, a_) if t else None for t, a_ in ((rt, ra), (mt, ma))]
                size = max((p.shape for p in parts if p is not None), key=lambda s: s[0]*s[1])
                parts = [np.ones(size, "f4") if p is None else p if p.shape == size else np.asarray(Image.fromarray(p).resize((size[1], size[0]), Image.BILINEAR)) for p in parts]
                self.pictures[key_] = np.uint8(np.clip(np.dstack((np.ones(size), *parts)), 0, 1)*255+.5), ra, ma
            out["finish"] = self.pictures[key_][0]; placed(rt or mt, 1)
            rough, metal = 1. if rt else rough, 1. if mt else metal
        out["rough"], out["metal"] = float(rough), float(metal)

        tex, a = texture("normal")
        if tex:
            data, is_linear = a; flip = tex["scale"][1] < 0
            if not np.allclose(np.abs(tex["scale"][:3]), 2, atol=.05) and not np.allclose(tex["scale"][:3], 1): self.note("The strength of some bump pictures is left at one.")
            key_ = id(data), "normal", flip
            if key_ not in self.pictures:
                v = np.uint8(np.clip(data[..., :3], 0, 1)*255+.5) if is_linear else data[..., :3]
                if v.shape[2] < 3: v = np.dstack([v[..., 0]]*3)
                if flip: v = v.copy(); v[..., 1] = 255-v[..., 1]
                self.pictures[key_] = np.ascontiguousarray(v), data
            out["normal"] = self.pictures[key_][0]; placed(tex, 2)

        tex, a = texture("occlusion")
        if tex:
            key_ = id(a[0]), "shade", tex["out"], tuple(tex["scale"]), tuple(tex["bias"])
            if key_ not in self.pictures:
                v = np.uint8(np.clip(channel(tex, a), 0, 1)*255+.5); self.pictures[key_] = np.dstack((v, v, v)), a
            out["shade"] = self.pictures[key_][0]; out["uv"][4] = tex["st"], None
            way = (*tex["wrap"], 0, 0)
            if out["finish"] is None: out["ways"][1] = way
            elif way != out["ways"][1]: out["ways"].append(way)

        opacity = float(np.clip(first("opacity", 1.), 0, 1)); threshold = first("opacityThreshold", 0.)
        tex, a = texture("opacity")
        if tex:
            if out["base"] is None:
                tint = np.uint8(np.clip(srgb(np.asarray(out["color"][:3], "f4")), 0, 1)*255+.5)
                out["base"] = np.tile(tint, (*a[0].shape[:2], 1)); out["color"][:3] = [1, 1, 1]; placed(tex, 0)
            key_ = id(out["base"]), id(a[0]), "alpha", tex["out"], tuple(tex["scale"]), tuple(tex["bias"])
            if key_ not in self.pictures:
                v = np.uint8(np.clip(channel(tex, a), 0, 1)*255+.5)
                if v.shape != out["base"].shape[:2]: v = np.asarray(Image.fromarray(v).resize((out["base"].shape[1], out["base"].shape[0]), Image.BILINEAR))
                self.pictures[key_] = np.dstack((out["base"][..., :3], v)), out["base"], a
            out["base"] = self.pictures[key_][0]
            out["veil"] = 1 if threshold > 0 else 2
        elif opacity < 1:
            out["color"][3] = opacity; out["veil"] = 1 if threshold > 0 else 2
        out["cutoff"] = threshold if threshold > 0 else .5
        out["color"] = [float(np.clip(v, 0, 1)) for v in out["color"]]
        self.mats[key] = out
        return key, out

    def look(self, path, colour, opacity):
        """A look for a material, or for the display color when there is none. Gives (number, the material)."""
        key, m = self.material(path)
        if m is None:
            key = "plain", None if colour is None else tuple(float(v) for v in colour), opacity
            if key not in self.mats:
                c = key[1] or (.5, .5, .5)
                self.mats[key] = self.stage.look("display" if colour is not None else "default", (*c, float(opacity)), .5, 0., veil=2 if opacity < 1 else 0)
            return self.mats[key], None
        if "look" not in m:
            more = {k: m[k] for k in ("base", "finish", "normal", "shade", "shine", "unlit", "veil", "cutoff")}
            m["look"] = self.stage.look(m["name"], tuple(m["color"]), m["rough"], m["metal"], tuple(float(v) for v in m["glow"]), ways=tuple(m["ways"]), **more)
        return m["look"], m

    def inked(self, clear):
        """The look of colors kept at the points. `clear` says some let light through."""
        key = "inked", clear
        if key not in self.mats: self.mats[key] = self.stage.look("display_points", (1., 1., 1., 1.), .5, 0., veil=2 if clear else 0)
        return self.mats[key]

    # ---- geometry -----------------------------------------------------------------------------------------------------------
    def primvar(self, prim, name, sizes):
        """A primvar as (values, which value each corner takes), or None. `sizes` are faces, points, and the point and face of each corner."""
        full = "primvars:"+name
        values = prim.get(full); holder = prim
        if values is None:
            up = prim.up
            while up is not None and up.path != "/":
                if up.has(full):
                    if up.info(full, "interpolation", "constant") == "constant": values, holder = up.get(full), up
                    break
                up = up.up
        if values is None or not isinstance(values, (np.ndarray, list)): return None
        values = np.asarray(values)
        how = holder.info(full, "interpolation", "constant")
        which = holder.get(full+":indices")
        faces, points, corner_points, corner_faces = sizes
        corners = len(corner_points)
        need = {"constant": 1, "uniform": faces, "vertex": points, "varying": points, "faceVarying": corners}
        if how not in need or not len(values): return None
        if len(which if which is not None else values) < need[how]: self.note(f"The {name} of {prim.name} has too few values and is left out."); return None
        at = np.zeros(corners, "i8") if how == "constant" else corner_faces if how == "uniform" else np.arange(corners) if how == "faceVarying" else corner_points
        if which is not None: at = np.asarray(which, "i8")[at]
        if len(at) and (at.min() < 0 or at.max() >= len(values)): self.note(f"The {name} of {prim.name} points past its end and is left out."); return None
        return values, at

    def subsets(self, prim, faces, ctx):
        """Which material each face wears: a number for each face, and the materials."""
        paths, wears = [ctx["material"]], np.zeros(faces, "i4")
        for kid in prim.kids.values():
            if kid.type != "GeomSubset" or kid.get("elementType", "face") != "face": continue
            to = kid.to("material:binding:preview") or kid.to("material:binding") or kid.to("material:binding:full")
            if not to or ctx["strong"]: continue
            index = np.asarray(kid.get("indices", []), "i8"); index = index[(index >= 0) & (index < faces)]
            wears[index] = len(paths); paths.append(to[0])
        return wears, paths

    def mesh_data(self, prim):
        """Points, faces and the rest of a Mesh, checked."""
        points = prim.get("points")
        counts, index = prim.get("faceVertexCounts"), prim.get("faceVertexIndices")
        if points is None or counts is None or index is None or not len(points) or not len(counts): return None
        points = np.asarray(points, float).reshape(-1, 3)
        counts, index = np.asarray(counts, "i8").reshape(-1), np.asarray(index, "i8").reshape(-1)
        if counts.min() < 0 or counts.max() > len(index) or int(counts.sum()) != len(index) or len(index) and (index.min() < 0 or index.max() >= len(points)):
            self.note(f"The mesh {prim.name} is damaged: its faces and points do not match. It is left out."); return None
        if not np.isfinite(points).all(): points = np.nan_to_num(points, posinf=0, neginf=0)
        return points, counts, index

    def pieces(self, prim, ctx, data, skin=None, moves=(), bind=None):
        """The pieces of a mesh. `bind` moves its points into the frame of its bones. `skin` is a row of bones and shares for
        each point, `moves` are shapes as (pushes of the points, pushes of the normals)."""
        points, counts, index = data
        count = len(points)
        G = np.eye(4) if bind is None else bind
        way = self.U @ G[:3, :3]*self.unit
        P = points @ way.T+self.U @ G[:3, 3]*self.unit
        normal_way = self.U @ np.linalg.pinv(G[:3, :3]).T
        mirrored = np.linalg.det(way) < 0
        faces = len(counts)
        corner_faces = np.repeat(np.arange(faces), counts)
        sizes = faces, count, index, corner_faces
        tri, face = triangles(points, counts, index, self.note)
        holes = prim.get("holeIndices")
        if holes is not None and len(holes):
            keep = np.ones(faces, bool); holes = np.asarray(holes, "i8"); keep[holes[(holes >= 0) & (holes < faces)]] = False
            tri, face = tri[keep[face]], face[keep[face]]
        left = prim.get("orientation", "rightHanded") == "leftHanded"
        if left: tri = tri[:, ::-1]
        if not len(tri): return []
        tri_points = index[tri]
        scheme = prim.get("subdivisionScheme", "catmullClark")
        normals = None
        if scheme == "none":
            got = self.primvar(prim, "normals", sizes)
            if got is None and (n := prim.get("normals")) is not None and len(n):
                how = prim.info("normals", "interpolation", "vertex")
                need = {"constant": 1, "uniform": faces, "vertex": count, "varying": count, "faceVarying": len(index)}.get(how)
                if need and len(n) >= need:
                    got = np.asarray(n), np.zeros(len(index), "i8") if how == "constant" else corner_faces if how == "uniform" else np.arange(len(index)) if how == "faceVarying" else index
            if got is not None and got[0].ndim == 2 and got[0].shape[1] == 3:
                normals = unit(np.nan_to_num(np.asarray(got[0], float)) @ normal_way.T), got[1]
        else: self.note("Surfaces that are meant to be smoothed by subdividing show their cage, with smooth normals.")
        if normals is None:
            if scheme == "none":
                a, b, c = (P[tri_points[:, k]] for k in range(3))
                across = np.cross(b-a, c-a); per = np.stack([np.bincount(face, across[:, k], faces) for k in range(3)], 1)
                normals = unit(-per if mirrored else per), corner_faces
            else:
                smooth = pointed(P, tri_points, count)
                normals = unit(-smooth if mirrored else smooth), index
        colors = self.primvar(prim, "displayColor", sizes)
        if colors is not None and not (colors[0].ndim == 2 and colors[0].shape[1] == 3): colors = None
        alphas = self.primvar(prim, "displayOpacity", sizes)
        sheer = None if alphas is None or not len(alphas[1]) else np.clip(np.asarray(alphas[0], float).reshape(-1), 0, 1)
        flat_alpha = sheer is None or bool((sheer[alphas[1]] == sheer[alphas[1][0]]).all())
        if colors is None and not flat_alpha: colors = np.full((1, 3), .5), np.zeros(len(index), "i8")
        wears, paths = self.subsets(prim, faces, ctx)
        flat_color = colors is not None and len(colors[1]) and (colors[0][colors[1]] == colors[0][colors[1][0]]).all()
        out = []
        for slot, path in enumerate(paths):
            some = tri[wears[face] == slot]
            if not len(some): continue
            colour = np.clip(colors[0][colors[1][0]], 0, 1) if flat_color else None
            alpha = float(sheer[alphas[1][0]]) if sheer is not None and flat_alpha else 1.
            look, m = self.look(path, colour, alpha)
            ink = None
            if colors is not None and (m is None and not (flat_color and flat_alpha) or m is not None and m["ink"]):
                ink = colors
                if m is None: look = self.inked(sheer is not None and bool(sheer.min() < 1))
            wanted = m["uv"] if m else {}
            textured = m is not None and any(m[k] is not None for k in ("base", "finish", "normal", "shade", "shine"))
            uv = None
            if textured or m is None:
                name, xf = wanted[min(wanted)] if wanted else ("st", None)
                if len(set(wanted.values())) > 1: self.note("Pictures of a material that lie on it in different ways all follow the first.")
                got = self.primvar(prim, name, sizes)
                if got is None and textured:
                    got = self.primvar(prim, "st", sizes) or self.primvar(prim, "st0", sizes) or self.primvar(prim, "UVMap", sizes)
                    if got is None: self.note(f"The mesh {prim.name} says not where the pictures of its material lie.")
                if got is not None and got[0].ndim == 2 and got[0].shape[1] >= 2:
                    st = np.nan_to_num(np.asarray(got[0][:, :2], float))
                    if xf is not None: M = np.asarray(xf); st = st @ M[:2, :2].T+M[:2, 2]
                    uv = np.stack((st[:, 0], 1-st[:, 1]), 1), got[1]
            corner = some.reshape(-1)
            own = index[corner]
            ties = [normals[1][corner]]+([uv[1][corner]] if uv else [])+([ink[1][corner]]+([alphas[1][corner]] if sheer is not None and m is None else []) if ink is not None else [])
            key = own
            for more in ties:
                if np.array_equal(more, own): continue
                wide = int(more.max())+1
                if int(key.max())+1 > (1 << 62)//wide: key = np.unique(key, return_inverse=True)[1]
                key = key*wide+more
            if key is own:                                      # every corner of a point is alike, so the points stand for themselves
                used = np.zeros(count, bool); used[key] = True; spot = np.cumsum(used)-1
                first = np.zeros(count, "i8"); first[key] = np.arange(len(key)); first = first[used]; f = spot[key]
            else:
                _, first, f = np.unique(key, return_index=True, return_inverse=True)
            of = own[first]
            piece = Piece(P[of].astype("f4"), normals[0][normals[1][corner][first]].astype("f4"), f.reshape(-1, 3).astype("u4"), look)
            if uv: piece.uv = uv[0][uv[1][corner][first]].astype("f4")
            if ink is not None:
                piece.ink = np.ones((len(first), 4), "f4"); piece.ink[:, :3] = np.clip(ink[0][ink[1][corner][first]], 0, 1)
                if sheer is not None and m is None: piece.ink[:, 3] = sheer[alphas[1][corner][first]]
            if skin is not None:
                ways = skin.shape[1]//2; piece.bones, piece.weights = skin[of, :ways], skin[of, ways:]
            for dp, dn in moves:
                d = (dp @ way.T)[of].astype("f4"); e = ((dn @ normal_way.T)[of] if dn is not None else np.zeros((len(of), 3))).astype("f4")
                at = np.flatnonzero(d.any(1) | e.any(1)); piece.shapes.append((at, d[at], e[at]))
            out.append(piece)
        return out

    def geometry(self, prim, ctx):
        """The mesh of a prim as (number, shape names, how much of each at rest, their track)."""
        nothing = None, [], (), None
        key = (prim.type, tuple(id(s) for s, *_ in prim.opinions if s.kids or any(not n.startswith(("xformOp", "visibility", "purpose", "extent")) for n in s.props)),
               ctx["material"] and self.material(ctx["material"])[0], ctx["strong"],
               tuple((n, tuple(id(s) for s, *_ in k.opinions), str(k.to("material:binding"))) for n, k in prim.kids.items() if k.type == "GeomSubset"))
        if key in self.meshes: return self.meshes[key]
        names, rest, track, moves = [], [], None, []
        if prim.type == "Mesh":
            data = self.mesh_data(prim)
            if data is None: return nothing
            frames = prim.moving("points")
            if frames is not None and len(frames[0]) > 1:
                times, rows = frames
                end = times[-1] if self.end is None else self.end
                at = np.unique(np.clip(times, self.t0, end))
                if len(at) <= 300 and rows[0].size*len(at) <= 12_000_000 and rows.shape[1:] == data[0].shape:
                    times, rows = at, np.nan_to_num(sample(times, rows, at))
                    data = rows[0], data[1], data[2]
                    if len(times) > 1:
                        names = [f"frame_{k+1}" for k in range(1, len(rows))]; moves = [(r-rows[0], None) for r in rows[1:]]
                        rest = [0.]*len(names); track = times, np.eye(len(rows))[:, 1:]; self.last = max(self.last, float(times[-1]))
                        self.note("Meshes whose points move become shapes that follow one another.")
                else: self.note(f"The points of {prim.name} move over more frames than a stage holds. It keeps how it starts.")
            pieces = self.pieces(prim, ctx, data, moves=moves)
        elif prim.type in SHAPED:
            pieces = [self.bare(prim, ctx, *solid(prim.type, prim))]
        else:
            piece = self.threads(prim, ctx) if prim.type == "BasisCurves" else self.dots(prim, ctx)
            pieces = [piece] if piece else []
        if not pieces: return nothing
        out = self.stage.put(prim.name, pieces, names), names, rest, track
        self.meshes[key] = out
        return out

    def bare(self, prim, ctx, p, n, tri, ink=None):
        """A piece made here, of points, normals and triangles in the frame of the prim."""
        if prim.get("orientation", "rightHanded") == "leftHanded": tri = tri[:, ::-1]
        colour = prim.get("primvars:displayColor"); alpha = prim.get("primvars:displayOpacity")
        colour = None if colour is None or not len(colour) else np.clip(np.asarray(colour, float).reshape(-1, 3)[0], 0, 1)
        alpha = 1. if alpha is None or not len(alpha) else float(np.clip(np.ravel(alpha)[0], 0, 1))
        look, m = self.look(ctx["material"], colour, alpha)
        out = Piece((p @ self.U.T*self.unit).astype("f4"), unit(n @ self.U.T).astype("f4"), np.ascontiguousarray(tri, "u4"), look)
        if ink is not None and (m is None or m["ink"]):
            out.ink = ink
            if m is None: ink[:, 3] = alpha; out.look = self.inked(alpha < 1)
        return out

    def widths(self, prim):
        w = prim.get("widths")
        if w is None: w = prim.get("primvars:widths")
        if w is None or not len(w): self.note(f"Curves and points without widths stay out, such as {prim.name}."); return None
        return np.asarray(w, float).reshape(-1)

    def threads(self, prim, ctx):
        """Curves as thin tubes."""
        points, counts = prim.get("points"), prim.get("curveVertexCounts")
        w = self.widths(prim)
        if points is None or counts is None or w is None: return None
        points = np.asarray(points, float).reshape(-1, 3); counts = np.asarray(counts, "i8").reshape(-1)
        if not len(points) or counts.min(initial=0) < 0 or counts.max(initial=0) > len(points) or int(counts.sum()) != len(points): self.note(f"The curves of {prim.name} are damaged and left out."); return None
        cubic = prim.get("type", "cubic") == "cubic"; basis = prim.get("basis", "bezier"); wrap = prim.get("wrap", "nonperiodic")
        if len(points) > 1_500_000: self.note(f"{prim.name} has more curve points than Ashen draws as tubes. It is left out."); return None
        per_point = w if len(w) == len(points) else np.repeat(w, counts) if len(w) == len(counts) else np.full(len(points), float(np.mean(w)))
        if not cubic:
            line, thick, run = points, per_point, counts
            if wrap == "periodic":
                index = np.concatenate([np.r_[np.arange(s, s+c), s:s+1] for s, c in zip(np.cumsum(counts)-counts, counts) if c] or [np.zeros(0, int)]).astype(int)
                line, thick, run = points[index], per_point[index], np.where(counts > 0, counts+1, 0)
        else:
            B = {"bezier": np.array([[1, 0, 0, 0], [-3, 3, 0, 0], [3, -6, 3, 0], [-1, 3, -3, 1.]]), "bspline": np.array([[1, 4, 1, 0], [-3, 0, 3, 0], [3, -6, 3, 0], [-1, 3, -3, 1.]])/6,
                 "catmullRom": np.array([[0, 2, 0, 0], [-1, 0, 1, 0], [2, -5, 4, -1], [-1, 3, -3, 1.]])/2}.get(basis)
            if B is None: self.note(f"Curves of the kind {basis} are left out."); return None
            steps = 6; t = np.linspace(0, 1, steps+1); weights = np.stack([t**0, t, t**2, t**3], 1) @ B
            rows, widths, run = [], [], []
            for s, c in zip((np.cumsum(counts)-counts).tolist(), counts.tolist()):
                q, wq = points[s:s+c], per_point[s:s+c]
                if c > 1 and wrap == "pinned" and basis != "bezier": q = np.concatenate(([2*q[0]-q[1]], q, [2*q[-1]-q[-2]])); wq = np.r_[wq[0], wq, wq[-1]]
                n, stride = len(q), 3 if basis == "bezier" else 1
                if wrap == "periodic" and n > 1: index = (np.arange(n//stride)[:, None]*stride+np.arange(4)) % n
                elif n >= 4: index = np.arange((n-4)//stride+1)[:, None]*stride+np.arange(4)
                else: index = np.zeros((0, 4), int)
                if not len(index): run.append(0); continue
                curve = np.concatenate([(weights[:steps] @ q[index]).reshape(-1, 3), weights[-1:] @ q[index[-1]]])
                rows.append(curve); widths.append(np.concatenate([(weights[:steps] @ wq[index][..., None]).reshape(-1), weights[-1:] @ wq[index[-1]]])); run.append(len(curve))
            if not rows: return None
            line, thick, run = np.concatenate(rows), np.concatenate(widths), np.array(run, "i8")
        sides = 6 if len(line) < 100_000 else 3
        of = np.repeat(np.arange(len(run)), run)
        if len(of) < 2: return None
        first = np.r_[True, of[1:] != of[:-1]]; last = np.r_[of[1:] != of[:-1], True]
        here = np.arange(len(line)); way = unit(line[np.where(last, here, here+1)]-line[np.where(first, here, here-1)])
        helper = np.where(np.abs(way[:, 1:2]) < .9, [0., 1, 0], [1., 0, 0])
        a = unit(np.cross(way, helper)); b = np.cross(way, a)
        angle = np.arange(sides)*2*np.pi/sides
        out = a[:, None]*np.cos(angle)[None, :, None]+b[:, None]*np.sin(angle)[None, :, None]
        p = (line[:, None]+out*(thick/2)[:, None, None]).reshape(-1, 3)
        start = np.flatnonzero(~last)*sides
        ring = np.arange(sides); after = (ring+1) % sides
        a0, a1, b0, b1 = start[:, None]+ring, start[:, None]+after, start[:, None]+ring+sides, start[:, None]+after+sides
        tri = np.concatenate((np.stack((a0, a1, b1), -1).reshape(-1, 3), np.stack((a0, b1, b0), -1).reshape(-1, 3)))
        if not len(tri): return None
        return self.bare(prim, ctx, p, out.reshape(-1, 3), tri)

    def dots(self, prim, ctx):
        """Points as small solids of eight sides."""
        points = prim.get("points"); w = self.widths(prim)
        if points is None or w is None or not len(points): return None
        points = np.asarray(points, float).reshape(-1, 3)
        if len(points) > 500_000: self.note(f"{prim.name} has more points than Ashen draws one by one. It is left out."); return None
        w = np.resize(w, len(points))/2
        six = np.array([(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1.)])
        eight_ = np.array([(0, 2, 4), (2, 1, 4), (1, 3, 4), (3, 0, 4), (2, 0, 5), (1, 2, 5), (3, 1, 5), (0, 3, 5)])
        p = (points[:, None]+six[None]*w[:, None, None]).reshape(-1, 3)
        tri = (eight_[None]+6*np.arange(len(points))[:, None, None]).reshape(-1, 3)
        colour = prim.get("primvars:displayColor"); ink = None
        if colour is not None and len(colour) == len(points) > 1: ink = np.repeat(np.c_[np.clip(colour, 0, 1), np.ones(len(points))], 6, 0).astype("f4")
        return self.bare(prim, ctx, p, np.tile(six, (len(points), 1)), tri, ink)

    # ---- bones ------------------------------------------------------------------------------------------------------------------
    def skeleton(self, path, animation):
        """The joints of a Skeleton as nodes, moving as its animation says."""
        key = path, animation
        if key in self.skeletons: return self.skeletons[key]
        self.skeletons[key] = None
        prim = self.find(path)
        if prim is None or prim.type != "Skeleton": self.note("A skeleton that is asked for is not there."); return None
        joints = [str(j) for j in prim.get("joints", [])]
        if not joints or len(joints) > 65000: self.note(f"The skeleton {prim.name} has no joints, or too many."); return None
        count = len(joints); spot = {j: i for i, j in enumerate(joints)}
        parent = []
        for j in joints:
            up = j.rpartition("/")[0]
            while up and up not in spot: up = up.rpartition("/")[0]
            parent.append(spot[up] if up else -1)

        def matrices(name):
            got = prim.get(name)
            if got is None or len(got) != count: return None
            got = np.asarray(got, float).transpose(0, 2, 1)
            return got if np.isfinite(got).all() else None
        bind, rest = matrices("bindTransforms"), matrices("restTransforms")
        if bind is None and rest is None: self.note(f"The skeleton {prim.name} says not where its joints are."); return None
        order = sorted(range(count), key=lambda i: joints[i].count("/"))
        if rest is None:
            rest = np.array([np.linalg.pinv(bind[parent[i]]) @ bind[i] if parent[i] >= 0 else bind[i] for i in range(count)])
        if bind is None:
            bind = rest.copy()
            for i in order:
                if parent[i] >= 0: bind[i] = bind[parent[i]] @ rest[i]
        move, R, size = self.split(self.ours(rest)); q = quaternions(R).reshape(-1, 4)
        base = self.node(prim)
        nodes = [None]*count
        for i in order:
            nodes[i] = self.stage.add(joints[i].rpartition("/")[2], base if parent[i] < 0 else nodes[parent[i]], move=tuple(move[i]), turn=tuple(q[i]), size=tuple(size[i]))
        anim = self.find(animation) if animation else None
        if anim is not None and anim.type == "SkelAnimation":
            names = [str(j) for j in anim.get("joints", [])]
            moving = {n: anim.moving(n) for n in ("translations", "rotations", "scales")}
            times = self.when(*moving.values())
            rows = {}
            for n, got in moving.items():
                if got is None:
                    v = anim.get(n)
                    if v is None: continue
                    got = np.array([self.t0]), np.asarray(v)[None]
                t, v = got
                if v.ndim != 3 or v.shape[1] != len(names): continue
                v = v.astype(float)
                rows[n] = slerped(t, v, times) if n == "rotations" else sample(t, v, times)
            for a, name in enumerate(names):
                i = spot.get(name)
                if i is None: continue
                n = self.stage.nodes[nodes[i]]
                if "translations" in rows:
                    v = rows["translations"][:, a] @ self.U.T*self.unit; n.move = tuple(v[0]); self.key(nodes[i], "move", times, v)
                if "rotations" in rows:
                    v = rows["rotations"][:, a].copy(); v[:, :3] = v[:, :3] @ self.U.T
                    v *= np.cumprod(np.r_[1, np.where((v[1:]*v[:-1]).sum(1) < 0, -1, 1)])[:, None]
                    n.turn = tuple(v[0]); self.key(nodes[i], "turn", times, v)
                if "scales" in rows:
                    v = rows["scales"][:, a][:, self.swap]; n.size = tuple(v[0]); self.key(nodes[i], "size", times, v)
        out = dict(base=base, joints=joints, spot=spot, nodes=nodes, binds=self.ours(np.linalg.pinv(bind)), anim=anim)
        self.skeletons[key] = out
        return out

    def skinned(self, prim, ctx):
        """A mesh that bones bend. Says whether it was taken."""
        animation = ctx["animation"] or self.first_animation(ctx["skeleton"])
        skel = self.skeleton(ctx["skeleton"], animation)
        data = self.mesh_data(prim)
        if skel is None or data is None: return False
        count = len(data[0])
        index, weight = prim.get("primvars:skel:jointIndices"), prim.get("primvars:skel:jointWeights")
        if index is None or weight is None: return False
        each = int(prim.info("primvars:skel:jointIndices", "elementSize", 1))
        index, weight = np.asarray(index, "i8").reshape(-1), np.asarray(weight, float).reshape(-1)
        if not 0 < each <= 64: self.note(f"The bone weights of {prim.name} do not match its points. It keeps still."); return False
        if prim.info("primvars:skel:jointIndices", "interpolation", "constant") == "constant": index, weight = np.tile(index[:each], count), np.tile(weight[:each], count)
        if len(index) != count*each or len(weight) != len(index): self.note(f"The bone weights of {prim.name} do not match its points. It keeps still."); return False
        joints = len(skel["joints"]); use = weight > 1e-6
        order = prim.get("skel:joints")
        if order:
            remap = np.array([skel["spot"].get(str(j), -1) for j in order])
            if use.any() and (index[use].min() < 0 or index[use].max() >= len(remap)): self.note(f"The bone weights of {prim.name} name joints that are not there."); return False
            index = np.where(use, remap[np.clip(index, 0, len(remap)-1)], 0)
        if use.any() and (index[use].min() < 0 or index[use].max() >= joints): self.note(f"The bone weights of {prim.name} name joints that are not there."); return False
        table = held(np.repeat(np.arange(count), each)[use], weight[use], index[use], count, joints)
        G = prim.get("primvars:skel:geomBindTransform")
        G = np.eye(4) if G is None else np.asarray(G, float).reshape(4, 4).T
        names, moves, targets, keys = self.shapes(prim, count)
        pieces = self.pieces(prim, ctx, data, skin=table, moves=moves, bind=G)
        if not pieces: return True
        mesh = self.stage.put(prim.name, pieces, names)
        nodes, binds = list(skel["nodes"]), skel["binds"]
        ways = table.shape[1]//2
        if ((table[:, :ways] == joints) & (table[:, ways:] > 0)).any():          # what no joint holds goes with the skeleton
            nodes, binds = nodes+[skel["base"]], np.concatenate((binds, np.eye(4)[None]))
        self.stage.skins.append((nodes, binds))
        k = self.stage.add(prim.name, skel["base"], mesh=mesh, skin=len(self.stage.skins)-1)
        whose = {**self.said(prim.up), **self.said(prim)}.get("ashen_part")
        if whose: self.parts.append((k, whose)); self.stage.nodes[k].more = {"ashen_part": whose}
        if names: self.shape_keys(k, self.find(animation) if animation else None, targets, keys, len(names))
        return True

    def first_animation(self, path):
        prim = self.find(path)
        while prim is not None and prim.path != "/":
            if to := prim.to("skel:animationSource"): return to[0]
            prim = prim.up
        return None

    def shapes(self, prim, count):
        """The blend shapes of a mesh: names, pushes, the names the animation uses and the weights of the shapes of each."""
        said, to = prim.get("skel:blendShapes"), prim.to("skel:blendShapeTargets")
        if not said or not to: return [], [], [], []
        names, moves, targets, keys = [], [], [], []
        for name, path in zip(said, to):
            shape = self.find(path)
            if shape is None: continue
            index = shape.get("pointIndices")

            def spread(v):
                if v is None: return None
                v = np.asarray(v, float).reshape(-1, 3)
                if index is None: return np.nan_to_num(v) if len(v) == count else None
                at = np.asarray(index, "i8")
                if len(at) != len(v) or len(at) and (at.min() < 0 or at.max() >= count): return None
                out = np.zeros((count, 3)); out[at] = np.nan_to_num(v); return out
            full = spread(shape.get("offsets"))
            if full is None: self.note(f"The shape {name} of {prim.name} does not match its points and is left out."); continue
            steps = [(1., full, spread(shape.get("normalOffsets")), str(name))]
            for n in shape.props():
                if n.startswith("inbetweens:") and n.count(":") == 1:
                    at = shape.info(n, "weight"); v = spread(shape.get(n))
                    if at is not None and v is not None and at not in (0., *(s[0] for s in steps)): steps.append((float(at), v, spread(shape.get(n+":normalOffsets")), f"{name}_{n.split(':')[1]}"))
            steps.sort(key=lambda s: s[0])
            if len(moves)+len(steps) > 600: self.note(f"{prim.name} has more shapes than Ashen keeps."); break
            keys.append((len(names), [s[0] for s in steps])); targets.append(str(name))
            for at, dp, dn, word in steps: names.append(word); moves.append((dp, dn))
        return names, moves, targets, keys

    def shape_keys(self, node, anim, targets, keys, count):
        """How much of each shape the animation asks for, over time."""
        self.stage.nodes[node].shapes = (0.,)*count
        if anim is None: return
        said = [str(s) for s in anim.get("blendShapes", [])]
        got = anim.moving("blendShapeWeights")
        if got is None:
            v = anim.get("blendShapeWeights")
            if v is None: return
            got = np.array([self.t0]), np.asarray(v)[None]
        t, v = got
        if v.ndim != 2 or v.shape[1] != len(said): return
        times = self.when(got)
        v = sample(t, v.astype(float), times)
        out = np.zeros((len(times), count))
        for target, (first, steps) in zip(targets, keys):
            if target not in said: continue
            w = v[:, said.index(target)]
            line = np.array(sorted({0., *steps}))
            i = np.clip(np.searchsorted(line, w, "right")-1, 0, len(line)-2)
            part = (w-line[i])/(line[i+1]-line[i])                    # between two shapes, and straight on past the last
            for k, at in enumerate(steps):
                j = int(np.searchsorted(line, at))
                out[:, first+k] = np.where(i == j, 1-part, 0)+np.where(i+1 == j, part, 0)
        self.stage.nodes[node].shapes = tuple(out[0])
        self.key(node, "shapes", times, out)

    # ---- copies -------------------------------------------------------------------------------------------------------------------
    def copies(self, prim, at):
        """(which mould, transforms in the frame of the file, which are there) of a PointInstancer at the given times."""
        protos = prim.get("protoIndices")
        if protos is None or not len(protos): return None
        protos = np.asarray(protos, "i8"); count = len(protos)
        if count*len(at) > 4_000_000: self.note(f"{prim.name} makes more copies than Ashen holds. It is left out."); return None

        def rows(name, width, rest):
            got = prim.moving(name)
            if got is not None and got[1].ndim == 3 and got[1].shape[1:] == (count, width):
                t, v = got
                return slerped(t, v.astype(float), at) if width == 4 else sample(t, v.astype(float), at)
            v = prim.get(name)
            if v is None or np.shape(v) != (count, width): return np.tile(np.asarray(rest, float), (len(at), count, 1))
            return np.tile(np.asarray(v, float), (len(at), 1, 1))
        move = rows("positions", 3, (0., 0, 0)); size = rows("scales", 3, (1., 1, 1))
        turns = rows("orientationsf" if prim.get("orientationsf") is not None else "orientations", 4, (0., 0, 0, 1))
        M = np.tile(np.eye(4), (len(at), count, 1, 1))
        M[..., :3, :3] = rotations(turns.reshape(-1, 4)).reshape(len(at), count, 3, 3)*size[:, :, None, :]
        M[..., :3, 3] = move
        M = np.nan_to_num(M)
        keep = np.ones(count, bool)
        gone = prim.get("invisibleIds")
        if gone is not None and len(gone):
            ids = prim.get("ids"); ids = np.arange(count) if ids is None or len(ids) != count else np.asarray(ids)
            keep = ~np.isin(ids, np.asarray(gone))
        return protos, M, keep

    def shapes_under(self, prim, ctx, M, out, deep=0):
        """Every surface of a mould, with where it stands in it: (mesh, matrices)."""
        if deep > 16 or len(out) > 2000: return
        ctx = self.inherited(prim, ctx)
        if ctx["hidden"]: self.count("hidden"); return
        if ctx["purpose"] in ("proxy", "guide"): return
        if prim.type not in ("", "Scope"): M = M @ self.local(prim)[1][0]
        if prim.type == "PointInstancer":
            got = self.copies(prim, np.array([self.t0]))
            if got:
                protos, inner, keep = got
                for k, path in enumerate(prim.to("prototypes")):
                    other = self.find(path); some = inner[0][keep & (protos == k)]
                    if other is None or not len(some): continue
                    found = []; self.shapes_under(other, ctx, np.eye(4), found, deep+1)
                    for mesh, rel in found:
                        if len(some)*len(rel) > 2_000_000: self.note("Copies of copies that pass two million are left out."); continue
                        out.append((mesh, (M @ some[:, None] @ rel[None]).reshape(-1, 4, 4)))
            return
        if prim.type in DRAWN:
            if ctx["skeleton"] and prim.has("primvars:skel:jointIndices"): self.note("Copies of things that bones bend stand as they were built.")
            mesh, *_ = self.geometry(prim, ctx)
            if mesh is not None: out.append((mesh, M[None]))
        for kid in prim.kids.values():
            if kid.specifier == 0 and kid.meta("active", True) and kid.type != "GeomSubset": self.shapes_under(kid, ctx, M, out, deep+1)

    def instancer(self, prim, ctx):
        times = self.when(*(prim.moving(n) for n in ("positions", "orientations", "orientationsf", "scales")))
        got = self.copies(prim, times[:1])
        if got is None: return
        protos, M, keep = got
        shown = []
        for k, path in enumerate(prim.to("prototypes")):
            other = self.find(path); which = np.flatnonzero(keep & (protos == k))
            if other is None or not len(which): continue
            found = []; self.shapes_under(other, ctx, np.eye(4), found)
            shown += [(mesh, rel, which) for mesh, rel in found]
        if not shown: return
        node = self.node(prim)
        walking = len(times) > 1 and sum(len(w)*len(r) for _, r, w in shown) <= 600
        if walking: M = self.copies(prim, times)[1]
        elif len(times) > 1: self.note(f"The copies of {prim.name} keep their first places.")
        for mesh, rel, which in shown:
            name = self.stage.meshes[mesh][0]
            if walking:
                for i in which.tolist():
                    for r in rel:
                        move, R, size = self.split(self.ours(M[:, i] @ r)); q = quaternions(R).reshape(-1, 4)
                        k = self.stage.add(name, node, move=tuple(move[0]), turn=tuple(q[0]), size=tuple(size[0]), mesh=mesh)
                        self.key(k, "move", times, move); self.key(k, "turn", times, q); self.key(k, "size", times, size)
                continue
            if len(which)*len(rel) > 2_000_000: self.note("Copies of copies that pass two million are left out."); continue
            move, R, size = self.split(self.ours((M[0][which][:, None] @ rel[None]).reshape(-1, 4, 4))); q = quaternions(R).reshape(-1, 4)
            self.stage.add(name, node, mesh=mesh, copies=(move.astype("f4"), q.astype("f4"), size.astype("f4")))

    # ---- the end --------------------------------------------------------------------------------------------------------------------
    def finish(self, name):
        words = {"hidden": "hidden in the file stay out", "proxy": "that are stand-ins for heavier shapes stay out", "guide": "that are guides stay out"}
        for what, n in self.counted.items():
            self.note(f"Things {words[what]}: {n}." if what in words else f"Things of the kind {what} stay out, which Ashen does not draw: {n}.")
        homes = {(n.more or {}).get("ashen"): i for i, n in enumerate(self.stage.nodes)}
        for k, whose in self.parts: self.stage.nodes[k].up = homes.get(whose, self.stage.nodes[k].up)      # what hangs on bones lies beside them in a file, and is still of its thing
        if not self.tracks: return
        tracks = [(node, what, ((t-self.t0)/self.rate).astype("f4"), v) for node, what, t, v in self.tracks]
        end = self.end if self.end is not None else self.last
        long = max(float((end-self.t0)/self.rate), max(float(t[-1]) for _, _, t, _ in tracks))
        self.stage.clips.append(Clip(name, long, tracks, loop=False))


@careful
def read(path, stage=None):
    """A .usda, .usdc, .usd or .usdz file as a stage, or added to the one given. `stage.notes` says what stays out."""
    path = Path(path).resolve()
    if not path.is_file(): raise Broken(f"{path.name} is not there")
    stage = Stage() if stage is None else stage
    if not hasattr(stage, "notes"): stage.notes = []

    def note(text):
        if text not in stage.notes and len(stage.notes) < 100: stage.notes.append(text)
    try:
        before = len(stage.nodes), len(stage.sounds), stage.sky
        build = Build(Composer(path, note), stage, path.stem)
        build.walk()
        build.finish(path.stem)
    except (struct.error, zlib.error, zipfile.BadZipFile):
        raise Broken("The file is damaged or not complete") from None
    if not any(n.mesh is not None or n.lamp or n.eye for n in stage.nodes[before[0]:]) and len(stage.sounds) == before[1] and stage.sky is before[2]:
        raise Broken("There is nothing to see in this file"+(": "+" ".join(stage.notes[:3]) if stage.notes else ""))
    return stage
