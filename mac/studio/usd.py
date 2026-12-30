"""Write a stage as .usdz, which opens with a tap on an iPhone and in Quick Look on a Mac.

A .usdz is a zip that is not squeezed: a layer in Pixar's binary form and the pictures beside it. `Layer` writes that form
in its first complete version, which every later reader still takes. It holds one clip, and no colours at the points, so
those become a picture."""
from dataclasses import replace
from pathlib import Path
import re
import struct
import zipfile

import numpy as np

from .crew import each
from .glb import OF_LOOKS, eight, packed, packs, srgb
from .lighter import Sheet

SPECK = .002                                             # the size of what is not there yet. Other programs cannot place what has none
BEAT = 24                                                # moments to a second, which is what a program takes that does not ask
KIND = {"bool": 1, "int": 3, "half": 7, "float": 8, "double": 9, "string": 10, "token": 11, "asset": 12, "matrix4d": 15, "quatf": 17, "vec2f": 20, "vec3f": 24, "vec3h": 25, "vec4f": 28, "tokenlist": 32, "pathlist": 34, "tokens": 41, "specifier": 42, "variability": 44, "samples": 46, "doubles": 48}
FORM = {"int": "<i4", "half": "<f2", "float": "<f4", "double": "<f8", "matrix4d": "<f8", "quatf": "<f4", "vec2f": "<f4", "vec3f": "<f4", "vec3h": "<f2", "vec4f": "<f4"}
TYPES = {"float3": "vec3f", "point3f": "vec3f", "normal3f": "vec3f", "color3f": "vec3f", "half3": "vec3h", "texCoord2f": "vec2f", "float2": "vec2f", "float4": "vec4f"}


class Prim:
    """Something in a layer: attributes as name -> (type, value, options), what it points at, and what it holds."""

    def __init__(self, name, kind, up=None, api=()): self.name, self.kind, self.api, self.has, self.to, self.under = name, kind, api, {}, {}, []; self.path = (up.path if up else "")+"/"+name; up and up.under.append(self)

    def set(self, name, kind, value=None, **more): self.has[name] = (kind, value, more); return self


class Layer:
    """Prims as the bytes of a .usdc file."""

    def __init__(self): self.out, self.tokens, self.strings, self.fields, self.sets, self.known, self.paths, self.specs, self.held = bytearray(88), {}, {}, {}, [], {}, [], [], {}

    def token(self, v): return self.tokens.setdefault(str(v), len(self.tokens))
    def here(self): self.out += b"\0"*(-len(self.out) % 8); return len(self.out)

    def value(self, kind, v):
        """Eight bytes that say what a value is and where. Small ones are in there themselves, and rows that come again are there once."""
        key = id(v), kind
        if key in self.held: return self.held[key][0]
        array = kind.endswith("[]"); kind = kind[:-2] if array else kind; kind = TYPES.get(kind, kind); code = KIND[kind] << 48; there = lambda at: code | at
        if kind == "token" and not array: return code | 1 << 62 | self.token(v)
        if kind == "asset": return code | 1 << 62 | self.token(v)
        if kind == "string": return code | 1 << 62 | self.strings.setdefault(self.token(v), len(self.strings))
        if kind in ("bool", "specifier", "variability") or kind == "int" and not array: return code | 1 << 62 | int(v) & 0xffffffff
        if kind == "float" and not array: return code | 1 << 62 | struct.unpack("<I", struct.pack("<f", v))[0]
        if kind == "token": rows = np.array([self.token(t) for t in v], "<u4")
        elif kind == "tokens": rows = np.array([self.token(t) for t in v], "<u4"); at = self.here(); self.out += struct.pack("<Q", len(rows))+rows.tobytes(); return there(at)
        elif kind in ("tokenlist", "pathlist"): rows = np.array([self.token(t) if kind == "tokenlist" else self.place(t) for t in v], "<u4"); at = self.here(); self.out += struct.pack("<BQ", 1 | 2 if kind == "pathlist" else 32, len(rows))+rows.tobytes(); return there(at)
        elif kind == "doubles": at = self.here(); self.out += struct.pack("<Q", len(v))+np.asarray(v, "<f8").tobytes(); return there(at)
        else: rows = np.ascontiguousarray(v, FORM[kind])
        if array:
            if not len(rows): return code | 1 << 63
            at = self.here(); self.out += struct.pack("<II", 1, len(rows))+rows.tobytes(); self.held[key] = there(at) | 1 << 63, v; return self.held[key][0]
        at = self.here(); self.out += rows.tobytes(); return there(at)

    def samples(self, kind, times, values):
        """A value that changes, with a time for each. One that stays the same is written once."""
        moments = self.value("doubles", times); seen, reps = {}, []
        for v in values: key = np.asarray(v).tobytes(); reps.append(seen[key] if key in seen else seen.setdefault(key, self.value(kind, v)))
        at = self.here(); self.out += struct.pack("<qQqQ", 8, moments, 8, len(reps))+np.array(reps, "<u8").tobytes(); return KIND["samples"] << 48 | at

    def place(self, path):
        if path not in self.known: self.known[path] = len(self.paths); self.paths.append(path)
        return self.known[path]

    def spec(self, path, form, fields):
        key = [self.fields.setdefault((self.token(k), v), len(self.fields)) for k, v in fields.items()]; at = len(self.sets); self.sets += [*key, 0xffffffff]; self.specs.append((self.place(path), at, form))

    def prim(self, q):
        own = {"specifier": self.value("specifier", 0), "typeName": self.value("token", q.kind)}
        if q.api: own["apiSchemas"] = self.value("tokenlist", q.api)
        if q.path.count("/") == 1: own["kind"] = self.value("token", "component")
        if q.has or q.to: own["properties"] = self.value("tokens", [*q.has, *q.to])
        if q.under: own["primChildren"] = self.value("tokens", [c.name for c in q.under])
        self.spec(q.path, 6, own)
        for name, (kind, value, more) in q.has.items():
            row = {"typeName": self.value("token", kind)}
            if name.startswith("userProperties:"): row["custom"] = self.value("bool", True)      # Blender keeps no others
            if more.get("uniform"): row["variability"] = self.value("variability", 1)
            if "spread" in more: row["interpolation"] = self.value("token", more["spread"])
            if "size" in more: row["elementSize"] = self.value("int", more["size"])
            if "to" in more: row["connectionPaths"] = self.value("pathlist", [more["to"]])
            if value is not None: row["default"] = self.value(kind, value)
            if "times" in more: row["timeSamples"] = self.samples(kind, more["times"], more["values"])
            self.spec(q.path+"."+name, 1, row)
        for name, to in q.to.items(): self.spec(q.path+"."+name, 8, {"variability": self.value("variability", 1), "targetPaths": self.value("pathlist", [to])})
        for c in q.under: self.prim(c)

    def bytes(self, tops, about):
        """The whole file."""
        self.place("/"); own = {k: self.value(*v) for k, v in about.items()}; own["primChildren"] = self.value("tokens", [t.name for t in tops]); self.spec("/", 7, own)
        for t in tops: self.prim(t)
        kids = {}
        for path in self.paths:
            if path != "/": up, _, name = path.rpartition("." if "." in path else "/"); kids.setdefault(up or "/", []).append((path, name, "." in path))
        for path, some in kids.items(): some.sort(key=lambda q: q[2])
        tree = bytearray(); names = {p: self.token(n) for some in kids.values() for p, n, _ in some}; empty = self.token("")

        def write(path, name, leaf, last):
            nonlocal tree
            under = kids.get(path, []); tree += struct.pack("<IIBxxx", self.known[path], name, bool(under) | (not last) << 1 | leaf << 2); skip = len(tree)
            if under and not last: tree += bytes(8)
            for i, (p, _, l) in enumerate(under): write(p, names[p], l, i == len(under)-1)
            if under and not last: tree[skip:skip+8] = struct.pack("<q", self.base+8+len(tree))
        parts = {}

        def section(name, data): at = self.here(); self.out += data; parts[name] = at, len(data)
        self.base = self.here(); write("/", empty, False, True); words = b"".join(t.encode()+b"\0" for t in self.tokens)
        section("PATHS", struct.pack("<Q", len(self.paths))+bytes(tree)); section("TOKENS", struct.pack("<QQ", len(self.tokens), len(words))+words); section("STRINGS", struct.pack("<Q", len(self.strings))+np.array(list(self.strings), "<u4").tobytes())
        section("FIELDS", struct.pack("<Q", len(self.fields))+b"".join(struct.pack("<IIQ", 0, t, v) for t, v in self.fields)); section("FIELDSETS", struct.pack("<Q", len(self.sets))+np.array(self.sets, "<u4").tobytes()); section("SPECS", struct.pack("<Q", len(self.specs))+np.array(self.specs, "<u4").tobytes())
        toc = self.here(); order = ("TOKENS", "STRINGS", "FIELDS", "FIELDSETS", "PATHS", "SPECS"); self.out += struct.pack("<Q", len(order))+b"".join(struct.pack("<16sqq", n.encode(), *parts[n]) for n in order); self.out[:24] = struct.pack("<8s8Bq", b"PXR-USDC", 0, 2, 0, 0, 0, 0, 0, 0, toc); return bytes(self.out)


def plain(name): name = re.sub(r"[^A-Za-z0-9_]", "_", name) or "_"; return "_"+name if name[0].isdigit() else name


def stained(both):
    """Colours at the points as a picture. The pictures it has already stay where they are."""
    q, look = both
    sheet = Sheet(q.p, q.f, 1024); ink, = sheet.spread(np.arange(len(sheet.dot)), (q.ink if q.ink.shape[1] == 4 else np.c_[q.ink, np.ones(len(q.ink), q.ink.dtype)])[sheet.source]); src = sheet.source; ink = np.c_[srgb(ink[:, :3]*look.color[:3]), ink[:, 3]*look.color[3]]; more = q.uv is not None and any(a is not None for a in (look.finish, look.normal, look.shade, look.shine))
    return replace(q, p=q.p[src], n=q.n[src], f=sheet.f, uv=q.uv[src] if more else sheet.uv, dye=sheet.uv if more else None, ink=None, bones=None if q.bones is None else q.bones[src], weights=None if q.weights is None else q.weights[src]), replace(look, base=sheet.filled(eight(ink)), color=(1., 1., 1., 1.), ways=((10497, 10497, 0, 0), *look.ways[1:]))


def matrices(move, turn, size):
    from scipy.spatial.transform import Rotation
    M = np.tile(np.eye(4), (len(move), 1, 1)); M[:, :3, :3] = Rotation.from_quat(turn).as_matrix()*np.asarray(size, float)[:, None]; M[:, :3, 3] = move; return M


def played(stage, clip):
    """The part of a clip that a .usdz can play: what has a surface, sees or shines, the bones, and all they hang on."""
    seen, todo = set(), [i for i, n in enumerate(stage.nodes) if n.mesh is not None and n.skin is None or n.eye or n.lamp]+[j for joints, _ in stage.skins for j in joints]
    for i in todo:
        while i >= 0 and i not in seen: seen.add(i); i = stage.nodes[i].up
    bare = lambda q, what: {"color": q.base, "glow": q.shine}.get(what, q.finish) is None and not q.unlit; used = {q.look for _, some, _ in stage.meshes for q in some}
    return [t for t in clip.tracks if t[1] in ("move", "turn", "size", "fov", "power", "hue") and t[0] in seen or t[1] in OF_LOOKS and t[0] in used and bare(stage.looks[t[0]], t[1])]


def fitted(stage):
    """A stage with what a .usdz cannot say put in the words it has: colors at points as pictures, clear things as thin ones, and names
    that differ in more than their capitals."""
    painted = [(some, k) for _, some, _ in stage.meshes for k, q in enumerate(some) if q.ink is not None and stage.looks[q.look].base is None]; once = {id(some[k]): (some[k], stage.looks[some[k].look]) for some, k in painted}
    done = {}
    for k, (q, look) in zip(once, each(stained, once.values())): done[k] = len(stage.looks), q; stage.looks.append(look)
    for some, k in painted: look, q = done[id(some[k])]; some[k] = replace(q, look=look)
    used = {q.look for _, some, _ in stage.meshes for q in some}; taken = set()
    for k, q in enumerate(stage.looks):
        if q.clear: q.color, q.clear, q.veil = (*q.color[:3], q.color[3]*(1-.85*q.clear)), 0., q.veil or 2
        if k not in used: continue
        base = name = plain(q.name); n = 2
        while name.lower() in taken: name = f"{base}_{n}"; n += 1
        q.name = name; taken.add(name.lower())


def write(stage, path, clip=None, say=lambda text: None):
    """The stage in one file, playing one clip. Says how many bytes it took."""
    taken = set()

    def free(base):
        name = base; k = 2
        while name.lower() in taken or re.fullmatch(r"looks|bodies|skeleton\d*", name.lower()): name = f"{base}_{k}"; k += 1
        taken.add(name.lower()); return name
    names = [free(plain(n.name)) for n in stage.nodes]
    N = len(stage.nodes); above = [n.up for n in stage.nodes]; under = [[] for _ in range(N)]
    for i, u in enumerate(above): u >= 0 and under[u].append(i)
    ends = [i for i in range(N) if above[i] < 0]; many = len(ends) > 1 or bool(stage.skins); line = list(ends)  # the skeleton already includes the root transform
    for i in line: line += under[i]
    skinned = bool(stage.skins); top = Prim(free("World") if many else names[ends[0]], "SkelRoot" if skinned else "Xform"); looks = Prim("Looks", "Scope", top); files, pictures = [], {}; tracks = {}; times = np.zeros(1)
    for node, what, t, v in played(stage, clip) if clip else ():
        tracks[node, what] = t, v; times = np.union1d(times, np.asarray(t, float))
    if clip and any(what in OF_LOOKS and (k, what) not in tracks for k, what, *_ in clip.tracks): say("Materials that also have pictures keep the color and shine they start with in a .usdz. A .glb changes them.")
    beats = np.asarray(times, float)*BEAT

    def at(node, what):
        """A track at every moment of the clip."""
        n = stage.nodes[node]; rest = np.asarray({"move": n.move, "turn": n.turn, "size": n.size}[what], float)
        if (node, what) not in tracks: return np.tile(rest, (len(times), 1))
        t, v = tracks[node, what]
        if what == "turn": v = v*np.cumprod(np.r_[1, np.where((v[1:]*v[:-1]).sum(1) < 0, -1, 1)])[:, None]      # the short way round
        out = np.stack([np.interp(times, t, v[:, k]) for k in range(v.shape[1])], 1)
        if what == "size": out = np.where(np.abs(out) < SPECK, SPECK, out)            # what has no size at all, other programs cannot place
        return out/np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9) if what == "turn" else out

    def picture(a, exact):
        if id(a) not in pictures: data, kind = done.get((id(a), exact)) or packed(a, exact); file = f"textures/{len(files)}.{'jpg' if kind == 'jpeg' else 'png'}"; files.append((file, data)); pictures[id(a)] = file, a
        return pictures[id(a)][0]

    fitted(stage); made, done = {}, packs(stage.looks)

    def material(k, q, dyed):
        """What UsdPreviewSurface can say of a material."""
        if k in made: return made[k]
        name = plain(q.name); taken_ = {c.name.lower() for c in looks.under}
        while name.lower() in taken_: name += "_"
        m = Prim(name, "Material", looks); s = Prim("surface", "Shader", m).set("info:id", "token", "UsdPreviewSurface", uniform=True).set("outputs:surface", "token"); m.set("outputs:surface", "token", to=s.path+".outputs:surface"); places = {}
        def shown(word, kind, a, out, scale, shift=(0, 0, 0, 0), color=False):
            role = {"roughness": 1, "occlusion": 4 if len(q.ways) > 4 else 1, "normal": 2}.get(word, 3 if a is q.shine else 0); at = "st1" if dyed and not role else "st"; wrap = [{33071: "clamp", 33648: "mirror"}.get(v, "repeat") for v in q.ways[role][:2]]
            if at not in places: places[at] = Prim(at, "Shader", m).set("info:id", "token", "UsdPrimvarReader_float2", uniform=True).set("inputs:varname", "string", at).set("outputs:result", "float2")
            if q.ways[role][3] == 9728: say("A .usdz smooths pictures that are meant to show their dots. A .glb keeps the dots sharp.")
            word_ = f"picture_{len(m.under)}"; t = Prim(word_, "Shader", m).set("info:id", "token", "UsdUVTexture", uniform=True).set("inputs:file", "asset", picture(a, word in ("normal", "opacity"))).set("inputs:st", "float2", to=places[at].path+".outputs:result").set("inputs:sourceColorSpace", "token", "sRGB" if color else "raw").set("inputs:wrapS", "token", wrap[0]).set("inputs:wrapT", "token", wrap[1]).set("inputs:scale", "float4", scale).set("inputs:bias", "float4", shift).set("outputs:"+out, "float3" if out == "rgb" else "float"); s.set("inputs:"+word, kind, to=t.path+".outputs:"+out); return t
        color = np.clip(q.color, 0, 1); base = None if q.unlit else q.base
        if q.unlit:                                                      # it shines as its picture is, and nothing else does
            s.set("inputs:diffuseColor", "color3f", (0, 0, 0)).set("inputs:useSpecularWorkflow", "int", 1).set("inputs:specularColor", "color3f", (0, 0, 0))
            if q.base is not None: t = shown("emissiveColor", "color3f", q.base, "rgb", color, color=True)
            else: s.set("inputs:emissiveColor", "color3f", color[:3])
        else:
            if base is not None: t = shown("diffuseColor", "color3f", base, "rgb", color, color=True)
            else: s.set("inputs:diffuseColor", "color3f", color[:3], **through(k, "color", None)[1])
            if q.shine is not None and max(q.glow) > 0: shown("emissiveColor", "color3f", q.shine, "rgb", (*q.glow, 1), color=True)
            elif max(q.glow) > 0 or through(k, "glow", None)[1]: s.set("inputs:emissiveColor", "color3f", q.glow, **through(k, "glow", None)[1])
        if q.veil:
            clear = q.base is not None and q.base.shape[2] == 4 and q.base[..., 3].min() < 255
            if clear and not q.unlit and color[3] == 1: t.set("outputs:a", "float"); s.set("inputs:opacity", "float", to=t.path+".outputs:a")
            elif clear: shown("opacity", "float", np.repeat(eight(q.base[..., 3:]/255*color[3]), 3, 2), "r", (1, 1, 1, 1))      # an iPhone reads it from the colours only as it is, and beside a colour that is lit
            else: s.set("inputs:opacity", "float", float(color[3]))
            if q.veil == 1: s.set("inputs:opacityThreshold", "float", q.cutoff)
        if q.finish is not None: f = shown("roughness", "float", q.finish, "g", (1, q.rough, q.metal, 1)); f.set("outputs:b", "float"); s.set("inputs:metallic", "float", to=f.path+".outputs:b")
        else: s.set("inputs:roughness", "float", q.rough, **through(k, "rough", None)[1]).set("inputs:metallic", "float", q.metal, **through(k, "metal", None)[1])
        if q.shade is not None: shown("occlusion", "float", q.shade, "r", (1, 1, 1, 1))
        if q.normal is not None: shown("normal", "normal3f", q.normal, "rgb", (2, 2, 2, 1), (-1, -1, -1, 0))
        made[k] = m.path; return m.path

    shaped = {}

    def shape(q, spot):
        """What a mesh says of its points. Copies share it, so the file holds it once."""
        key = id(q), None if spot is None else spot.tobytes()
        if key not in shaped:
            m = Prim("", "Mesh"); m.set("points", "point3f[]", q.p).set("extent", "float3[]", [q.p.min(0), q.p.max(0)]).set("faceVertexCounts", "int[]", np.full(len(q.f), 3)).set("faceVertexIndices", "int[]", np.asarray(q.f).reshape(-1)).set("normals", "normal3f[]", q.n, spread="vertex").set("subdivisionScheme", "token", "none", uniform=True).set("doubleSided", "bool", True, uniform=True)
            if q.uv is not None: m.set("primvars:st", "texCoord2f[]", np.c_[q.uv[:, 0], 1-q.uv[:, 1]], spread="vertex")
            if q.dye is not None: m.set("primvars:st1", "texCoord2f[]", np.c_[q.dye[:, 0], 1-q.dye[:, 1]], spread="vertex")
            if spot is not None: m.set("primvars:skel:jointIndices", "int[]", spot[q.bones].reshape(-1), spread="vertex", size=q.bones.shape[1]).set("primvars:skel:jointWeights", "float[]", (q.weights/65535.).reshape(-1), spread="vertex", size=q.bones.shape[1]).set("primvars:skel:geomBindTransform", "matrix4d", np.eye(4))
            shaped[key] = m.has
        return shaped[key]

    def line_up(i):
        """A node and all it hangs on."""
        while i >= 0: yield i; i = above[i]

    def mesh(up, name, q, skin=None, whose=None):
        look = stage.looks[q.look]; k = q.look
        if q.ink is not None: say("Colors at the points of a surface that also has a picture stay out of a .usdz. A .glb has them.")
        m = Prim(name, "Mesh", up, ("MaterialBindingAPI", *(("SkelBindingAPI",) if skin else ()))); m.has = shape(q, skin and skin[1])
        if whose: m.has = {**m.has, "userProperties:ashen_part": ("string", whose, {})}
        if skin: m.to["skel:skeleton"] = skin[0]
        m.to["material:binding"] = material(k, look, q.dye is not None)

    def through(i, what, still):
        """A number that may change during the clip, and how."""
        if (i, what) not in tracks: return still, {}
        t, v = tracks[i, what]; v = np.asarray(v, float); return still, {"times": beats, "values": (np.interp(times, t, v) if v.ndim == 1 else np.stack([np.interp(times, t, v[:, k]) for k in range(min(3, v.shape[1]))], 1)).astype("f4")}

    def eye(p, i, n):
        """A camera with a film 24 mm high. Its lens is as long as it sees narrow."""
        fov, moves = through(i, "fov", n.eye["fov"]); long = lambda f: 12/np.tan(np.asarray(f, float)/2); moves = {**moves, "values": long(moves["values"]).astype("f4")} if moves else {}
        Prim(free(names[i]+"_lens"), "Camera", p).set("focalLength", "float", float(long(fov)), **moves).set("verticalAperture", "float", 24.).set("horizontalAperture", "float", 24.*n.eye.get("aspect", 16/9)).set("clippingRange", "float2", (.05, 10000.)).set("projection", "token", "perspective")

    def lamp(p, i, n):
        """A lamp that sends the same light whatever its size, in the numbers Blender takes and gives."""
        q = n.lamp; sun = q["kind"] == "sun"; power, moves = through(i, "power", float(q.get("power", 1))); much = .25 if sun else 4.; s = Prim(free(names[i]+"_shine"), "DistantLight" if sun else "SphereLight", p, ("ShapingAPI",) if q["kind"] == "spot" else ())
        s.set("inputs:intensity", "float", power*much, **({**moves, "values": moves["values"]*np.float32(much)} if moves else {})).set("inputs:color", "color3f", tuple(q.get("color", (1, 1, 1))), **through(i, "hue", None)[1]).set("inputs:normalize", "bool", True)
        if sun: s.set("inputs:angle", "float", 2*float(q.get("radius", .27)))
        else: s.set("inputs:radius", "float", float(q.get("radius", .05)))
        if q["kind"] == "spot": s.set("inputs:shaping:cone:angle", "float", float(q.get("spread", 60))/2).set("inputs:shaping:cone:softness", "float", .3)

    needs = [n.mesh is not None and n.skin is None or bool(n.lamp or n.eye or n.more) for n in stage.nodes]
    for i in reversed(line): needs[i] = needs[i] or any(needs[c] for c in under[i])
    prims = {-1 if many else ends[0]: top}
    for i in line:
        n = stage.nodes[i]
        if not needs[i] or i not in prims and above[i] not in prims: continue
        p = prims[i] = prims.get(i) or Prim(names[i], "Xform", prims[above[i]]); order = []
        for word, what, kind, rest in (("translate", "move", "float3", (0, 0, 0)), ("orient", "turn", "quatf", (0, 0, 0, 1)), ("scale", "size", "float3", (1, 1, 1))):
            v = getattr(n, what); moving = (i, what) in tracks
            if np.allclose(v, rest) and not moving: continue
            more = {"times": beats, "values": at(i, what).astype("f4")} if moving else {}; p.set("xformOp:"+word, kind, np.asarray(v, "f4"), **more); order.append("xformOp:"+word)
        if order: p.set("xformOpOrder", "token[]", order, uniform=True)
        for word, said in (n.more or {}).items():
            if isinstance(said, str): p.set("userProperties:"+plain(word), "string", said)
        if n.eye: eye(p, i, n)
        if n.lamp: lamp(p, i, n)
        if n.mesh is not None and n.skin is None:
            for c, up in enumerate([p] if n.copies is None else [Prim(free(f"{names[i]}_copy"), "Xform", p).set("xformOp:translate", "float3", np.asarray(a, "f4")).set("xformOp:orient", "quatf", np.asarray(b, "f4")).set("xformOp:scale", "float3", np.asarray(s, "f4")).set("xformOpOrder", "token[]", ["xformOp:translate", "xformOp:orient", "xformOp:scale"], uniform=True) for a, b, s in zip(*n.copies)]):
                for k, q in enumerate(stage.meshes[n.mesh][1]): mesh(up, free(f"{names[i]}_mesh{k or ''}"), q)
    if skinned:
        move, turn, size = (np.array([getattr(n, w) for n in stage.nodes], float) for w in ("move", "turn", "size")); own = matrices(move, turn, np.where(np.abs(size) < SPECK, SPECK, size)); world = own.copy(); ready = set(); bodies = Prim("Bodies", "Scope", top)
        def stands(i):
            if i not in ready: world[i] = stands(above[i]) @ own[i] if above[i] >= 0 else own[i]; ready.add(i)
            return world[i]
        for k, (joints, binds) in enumerate(stage.skins):
            every = set()
            for j in joints:
                while j >= 0 and j not in every: every.add(j); j = above[j]
            line = []; todo = [i for i in every if above[i] < 0]
            while todo: i = todo.pop(0); line.append(i); todo += [c for c in under[i] if c in every]
            word = {}
            for i in line: word[i] = (word[above[i]]+"/" if above[i] >= 0 else "")+names[i]
            told = [word[i] for i in line]; bind = {i: stands(i) for i in line}; bind.update({j: np.linalg.inv(b) for j, b in zip(joints, binds)}); s = Prim(f"skeleton{k or ''}", "Skeleton", top, ("SkelBindingAPI",)); a = Prim("clip", "SkelAnimation", s)
            s.set("joints", "token[]", told, uniform=True).set("bindTransforms", "matrix4d[]", np.stack([bind[i] for i in line]).transpose(0, 2, 1), uniform=True).set("restTransforms", "matrix4d[]", own[line].transpose(0, 2, 1), uniform=True); s.to["skel:animationSource"] = a.path; a.set("joints", "token[]", told, uniform=True)
            for what, kind, prop, form in (("move", "float3[]", "translations", "f4"), ("turn", "quatf[]", "rotations", "f4"), ("size", "half3[]", "scales", "f2")):
                v = np.stack([at(i, what) for i in line], 1).astype(form); a.set(prop, kind, v[0], **({"times": beats, "values": v} if len(beats) > 1 and np.ptp(v, axis=0).max() > 0 else {}))
            spot = np.array([line.index(j) for j in joints])
            for i, n in enumerate(stage.nodes):
                if n.skin == k and n.mesh is not None:
                    for c, q in enumerate(stage.meshes[n.mesh][1]): mesh(bodies, free(f"{names[i]}_mesh{c or ''}"), q, (s.path, spot), next((stage.nodes[u].more["ashen"] for u in line_up(i) if "ashen" in (stage.nodes[u].more or {})), None))
    about = {"defaultPrim": ("token", top.name), "metersPerUnit": ("double", 1.), "upAxis": ("token", "Y")}
    if len(beats) > 1: about.update(timeCodesPerSecond=("double", float(BEAT)), framesPerSecond=("double", float(BEAT)), startTimeCode=("double", 0.), endTimeCode=("double", float(beats[-1])))
    layer = Layer().bytes([top], about)
    if (len(layer)+sum(len(data) for _, data in files))*1.05 > zipfile.ZIP64_LIMIT: raise ValueError("This is more than the 2 GB a .usdz file can hold. Take a .glb, or ask for fewer triangles")      # past that a zip changes its form, and nothing opens such a .usdz
    with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as z:
        for name, data in ((Path(top.name).name+".usdc", layer), *files):
            info = zipfile.ZipInfo(name); at_ = z.fp.tell()+30+len(name); pad = -at_ % 64; pad += 64 if 0 < pad < 4 else 0; info.extra = struct.pack("<HH", 0x1986, pad-4)+bytes(pad-4) if pad else b""; z.writestr(info, data)
    return Path(path).stat().st_size
