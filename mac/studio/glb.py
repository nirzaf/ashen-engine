"""A stage is the one open description of a world: nodes, surfaces, materials, bones, lamps, cameras, sounds, the sky and how all
of it moves, in metres and seconds, with y up and the front at +z. Whatever leaves Ashen or comes to it from another program goes
through one. `write` puts a stage in a .glb file, by the rules of glTF 2.0. usd.py writes the same stage as .usdz."""
from dataclasses import dataclass, field, replace
from io import BytesIO
import json
import re
import struct

import numpy as np
from PIL import Image

from .threads import together

TURN = np.array([[1., 0, 0], [0, 0, 1], [0, -1, 0]])     # Ashen has z up and the front at -y
KINDS = {"f4": 5126, "u4": 5125, "u2": 5123, "u1": 5121}
SHAPES = {1: "SCALAR", 2: "VEC2", 3: "VEC3", 4: "VEC4", 16: "MAT4"}


@dataclass
class Node:
    name: str
    up: int = -1
    move: tuple = (0., 0., 0.)
    turn: tuple = (0., 0., 0., 1.)                       # a quaternion, x y z w
    size: tuple = (1., 1., 1.)
    mesh: int = None
    skin: int = None
    eye: dict = None
    shapes: tuple = ()                                   # how much of each shape of its mesh it has at rest
    lamp: dict = None                                    # kind "sun", "point" or "spot", color in linear light, power, radius in metres (degrees for a sun) and spread in degrees. It shines to -z
    copies: tuple = None                                 # its mesh many times over: places, turns and sizes, a row for each
    sound: int = None                                    # which sound of the stage comes from here
    more: dict = None                                    # anything else to say of it, as plain data. Programs keep it as their own properties


def outward(p, n, f):
    """Triangles wound the way their normals point. Ashen lights by the normals alone, but other programs light a face that is wound the other way from behind."""
    if n is None or not len(f): return f
    f = np.asarray(f); a, b, c = (np.asarray(p)[f[:, i]] for i in range(3)); back = np.einsum("ij,ij->i", np.cross(b-a, c-a), np.asarray(n)[f].sum(1)) < 0
    if back.any(): f = f.copy(); f[back] = f[back, ::-1]
    return f


@dataclass
class Piece:
    """Triangles with one material. `shapes` are ways to push the points: rows of (places, where to, normals)."""
    p: np.ndarray
    n: np.ndarray
    f: np.ndarray
    look: int
    uv: np.ndarray = None
    ink: np.ndarray = None                               # linear colours, with what is solid as the fourth
    bones: np.ndarray = None                             # four for every point, or eight, the ones that hold it most first
    weights: np.ndarray = None                           # shares of 65535
    shapes: list = field(default_factory=list)
    dye: np.ndarray = None                               # where its base picture lies, when the others lie elsewhere


@dataclass
class Look:
    """A material. Pictures are arrays: base in sRGB, finish with roughness in green and metal in blue."""
    name: str
    color: tuple = (1., 1., 1., 1.)
    rough: float = 1.
    metal: float = 0.
    glow: tuple = (0., 0., 0.)
    base: np.ndarray = None
    finish: np.ndarray = None
    normal: np.ndarray = None
    shade: np.ndarray = None
    shine: np.ndarray = None
    unlit: bool = False
    veil: int = 0                                        # 0 solid, 1 with holes, 2 or 3 lets light through
    clear: float = 0.                                    # how much of the light passes, as through glass
    thick: float = 0.                                    # metres of it the light goes through, and
    tint: tuple = (1., 1., 1.)                           # what is left of the light after a tenth of a metre
    mirror: float = 1.                                   # how much it shines, where a program knows that
    cutoff: float = .5                                   # what is less solid than this is a hole
    ways: tuple = ((10497, 10497, 0, 0),)*4              # samplers for base, finish, normal, shine and optionally separate occlusion
    of: str = None                                       # which material of a scene this is, unless it was made for one thing


@dataclass
class Clip:
    name: str
    seconds: float
    tracks: list = field(default_factory=list)           # node, "move", "turn", "size", "shapes", "fov", "power" or "hue", times, values. A material by its number has "color", "rough", "metal" and "glow"
    loop: bool = True
    speed: float = 0.


@dataclass
class Sound:
    """Something to hear: samples as rows of -1 to 1, a column for each ear. It starts at a second of the clip."""
    name: str
    samples: np.ndarray
    rate: int = 48000
    at: float = 0.
    gain: float = 1.
    loop: bool = False


OF_LOOKS = {"color": "pbrMetallicRoughness/baseColorFactor", "rough": "pbrMetallicRoughness/roughnessFactor", "metal": "pbrMetallicRoughness/metallicFactor", "glow": "emissiveFactor"}
WATT = 683.                                              # what a file counts as one unit of light, as Blender writes and reads it


class Stage:
    def __init__(self):
        self.nodes, self.meshes, self.skins, self.looks, self.clips, self.sounds, self.taken = [], [], [], [], [], [], {}
        self.sky = None                                      # linear light all round as rows from the top, the front in the middle, without the sun
        self.cuts = []                                       # (second, node of the camera that takes over)
        self.cuts_given = False                              # an empty timeline can also be a deliberate edit
        self.exposure = 0.                                   # how many stops the eye opens for it

    def add(self, name, up=-1, **q):
        """One more node, under a name nothing else has."""
        base = name = str(name) or "node"
        while name in self.taken: self.taken[base] = k = self.taken[base]+1; name = f"{base}_{k}"
        self.taken[name] = 1; self.nodes.append(Node(name, up, **q)); return len(self.nodes)-1

    def again(self, nodes, skins, up, tracks):
        """Some nodes once more under another one, with the same meshes. Gives their tracks once more too."""
        shift, bodies = len(self.nodes)-nodes.start, len(self.skins)-skins.start; start = nodes.start
        for n in self.nodes[nodes]: self.add(re.sub(r"_\d+$", "", n.name), up if n.up < start else n.up+shift, move=n.move, turn=n.turn, size=n.size, mesh=n.mesh, shapes=n.shapes, skin=None if n.skin is None else n.skin+bodies, eye=n.eye, lamp=n.lamp, copies=n.copies, sound=n.sound, more=n.more)
        self.skins += [([j+shift for j in joints], binds) for joints, binds in self.skins[skins]]
        return [(node+shift, *rest) for node, *rest in tracks]

    def put(self, name, pieces, shapes=()):
        for q in pieces: q.f = outward(q.p, q.n, q.f)
        self.meshes.append((name, pieces, list(shapes))); return len(self.meshes)-1

    def seen(self, node, times, clips=None, top=-1):
        """How a node stands in the world, or in the frame of a node `top` above it, at some times: a matrix for each."""
        from scipy.spatial.transform import Rotation
        times = np.atleast_1d(np.asarray(times, float)); out = np.tile(np.eye(4), (len(times), 1, 1)); tracks = {(n, what): (t, v) for c in (self.clips if clips is None else clips) for n, what, t, v in c.tracks if what in ("move", "turn", "size")}
        while node >= 0 and node != top:
            n = self.nodes[node]; own = np.tile(np.eye(4), (len(times), 1, 1)); m, q, s = (sampled(*tracks[node, w], times) if (node, w) in tracks else np.tile(np.asarray(v, float), (len(times), 1)) for w, v in (("move", n.move), ("turn", n.turn), ("size", n.size)))
            own[:, :3, :3] = Rotation.from_quat(q).as_matrix()*s[:, None]; own[:, :3, 3] = m; out = own @ out; node = n.up
        return out

    def under(self, node):
        """A node and all that hangs from it, those above first."""
        below = {}
        for i, n in enumerate(self.nodes): below.setdefault(n.up, []).append(i)
        out = [node]
        for i in out: out += below.get(i, ())
        return out

    def only(self, nodes, name=None, frame=None):
        """One thing in its own frame, or several in a common frame. Keep the transforms of their parents, without their meshes."""
        out, spot = Stage(), {}; out.sky = self.sky
        keep = {i for top in nodes for i in self.under(top)}
        single = frame is None and len(nodes) == 1
        parents = set()
        def include(j):
            while j >= 0 and j != frame and j not in keep and j not in parents:
                parents.add(j); j = self.nodes[j].up
        if not single:
            for i in nodes: include(self.nodes[i].up)
        for i in keep:
            if (skin := self.nodes[i].skin) is not None:
                for j in self.skins[skin][0]: include(j)
        meshes, looks, skins, sounds = {}, {}, {}, {}
        def look(k):
            if k not in looks: looks[k] = len(out.looks); out.looks.append(self.looks[k])
            return looks[k]
        for i in sorted(keep | parents, key=lambda i: (self.deep(i), i)):
            n = self.nodes[i]; middle = single and i in nodes and n.up not in spot; spot[i] = len(out.nodes)
            if i in parents:
                out.add(n.name, spot.get(n.up, -1), move=n.move, turn=n.turn, size=n.size)
                continue
            if n.mesh is not None and n.mesh not in meshes: title, pieces, shapes = self.meshes[n.mesh]; meshes[n.mesh] = out.put(title, [replace(q, look=look(q.look)) for q in pieces], shapes)
            if n.sound is not None and n.sound not in sounds: sounds[n.sound] = len(out.sounds); out.sounds.append(self.sounds[n.sound])
            out.add(name if name and middle else n.name, spot.get(n.up, -1), **({} if middle else dict(move=n.move, turn=n.turn, size=n.size)), mesh=None if n.mesh is None else meshes[n.mesh], shapes=n.shapes, eye=n.eye, lamp=n.lamp, copies=n.copies, sound=None if n.sound is None else sounds[n.sound], more=n.more)
        for i in keep:
            if (k := self.nodes[i].skin) is not None:
                if k not in skins: skins[k] = len(out.skins); out.skins.append(([spot[j] for j in self.skins[k][0]], self.skins[k][1]))
                out.nodes[spot[i]].skin = skins[k]
        for c in self.clips:
            rows = [(spot[n], w, t, v) for n, w, t, v in c.tracks if w not in OF_LOOKS and n in spot and (n in keep or w in ("move", "turn", "size")) and not (single and n == nodes[0] and w in ("move", "turn", "size"))]+[(looks[n], w, t, v) for n, w, t, v in c.tracks if w in OF_LOOKS and n in looks]
            if rows: out.clips.append(Clip(c.name, c.seconds, rows, c.loop, c.speed))
        return out

    def deep(self, i):
        k = 0
        while (i := self.nodes[i].up) >= 0: k += 1
        return k

    def look(self, *a, **q): self.looks.append(Look(*a, **q)); return len(self.looks)-1

    @property
    def triangles(self): return sum(len(q.f)*(1 if n.copies is None else len(n.copies[0])) for n in self.nodes if n.mesh is not None for q in self.meshes[n.mesh][1])

    @property
    def bones(self): return len({j for joints, _ in self.skins for j in joints})


def sampled(t, v, times):
    """A track at some times. Turns go the short way round."""
    t, v = np.asarray(t, float), np.asarray(v, float); flat = v.reshape(len(v), -1)
    if flat.shape[1] == 4 and len(flat) > 1: flat = flat*np.cumprod(np.r_[1, np.where((flat[1:]*flat[:-1]).sum(1) < 0, -1, 1)])[:, None]
    out = np.stack([np.interp(times, t, flat[:, k]) for k in range(flat.shape[1])], 1); return out if flat.shape[1] != 4 else out/np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)


def srgb(v): v = np.clip(v, 0, 1); return np.where(v <= .0031308, 12.92*v, 1.055*np.maximum(v, 1e-9)**(1/2.4)-.055)
def linear(v): v = np.asarray(v, float); return np.where(v <= .04045, v/12.92, ((np.maximum(v, 0)+.055)/1.055)**2.4)
def eight(v): return np.uint8(np.clip(v, 0, 1)*255+.5)


def quaternions(R):
    """Turns as x y z w, each the short way round from the one before."""
    from scipy.spatial.transform import Rotation
    q = Rotation.from_matrix(np.asarray(R, float).reshape(-1, 3, 3)).as_quat(); flip = np.cumprod(np.r_[1, np.where((q[1:]*q[:-1]).sum(1) < 0, -1, 1)]); return (q*flip[:, None]).reshape(*np.shape(R)[:-2], 4)


def apart(M):
    """Matrices as moves, turns and sizes. What leans is stood up, as neither format can say it."""
    M = np.asarray(M, float); A = M[..., :3, :3]; u, s, v = np.linalg.svd(A); R = u @ v; flip = np.linalg.det(R) < 0; size = np.einsum("...ij,...ij->...j", R, A)
    if flip.any(): R = np.where(flip[..., None, None], -R, R); size = np.where(flip[..., None], -size, size)
    return M[..., :3, 3], R, size


def packed(picture, exact=False):
    """A picture as the smaller file that still shows it well."""
    a = np.ascontiguousarray(picture); out = BytesIO()
    if a.shape[2] == 4 and a[..., 3].min() == 255: a = a[..., :3]
    if a.shape[2] == 4 or exact: Image.fromarray(a).save(out, "PNG", compress_level=6); return out.getvalue(), "png"
    Image.fromarray(a).save(out, "JPEG", quality=94, subsampling=0)      # made smaller still, Pillow has no room for a very fine one
    if min(a.shape[:2]) <= 256:                          # few dots stay as they are
        small = BytesIO(); Image.fromarray(a).save(small, "PNG", compress_level=9)
        if small.tell() < 2*out.tell(): return small.getvalue(), "png"
    return out.getvalue(), "jpeg"


def packs(looks):
    """The pictures of all materials as packed() gives them, made side by side."""
    jobs = {(id(a), exact): a for q in looks for a, exact in ((q.base, False), (q.finish, False), (q.normal, True), (q.shade, False), (q.shine if max(q.glow) > 0 else None, False)) if a is not None}
    return dict(zip(jobs, together(lambda job: packed(jobs[job], job[1]), jobs)))


class File:
    """The two halves of a .glb: what is where, and the bytes."""

    def __init__(self, looks): self.views, self.accessors, self.bytes, self.size, self.known, self.images, self.textures, self.samplers, self.packs = [], [], [], 0, {}, [], [], [], packs(looks)

    def hold(self, data, target=None, stride=None):
        self.bytes.append(data); pad = -len(data) % 4; self.bytes.append(b"\0"*pad); view = {"buffer": 0, "byteOffset": self.size, "byteLength": len(data)}; self.size += len(data)+pad
        if target: view["target"] = target
        if stride: view["byteStride"] = stride
        self.views.append(view); return len(self.views)-1

    def numbers(self, a, target=None, kind="f4", share=False, ends=False):
        a = np.asarray(a); key = id(a), target, kind
        if key in self.known: return self.known[key][0]
        b = np.ascontiguousarray(a, "<"+kind); b = b.reshape(len(b), -1); wide = b.shape[1]*b.itemsize; stride = None
        if target == 34962 and wide % 4: b = np.pad(b, ((0, 0), (0, (-wide % 4)//b.itemsize))); stride = b.shape[1]*b.itemsize; count = wide//b.itemsize
        else: count = b.shape[1]
        out = {"bufferView": self.hold(b.tobytes(), target, stride), "componentType": KINDS[kind], "count": len(b), "type": SHAPES[count]}
        if share: out["normalized"] = True
        if ends: c = b[:, :count]; out["min"], out["max"] = ([float(v) for v in m] for m in (c.min(0), c.max(0)))
        self.accessors.append(out); self.known[key] = len(self.accessors)-1, a; return len(self.accessors)-1

    def picture(self, a, way, exact=False):
        key = "picture", id(a)
        if key not in self.known: data, kind = self.packs[id(a), exact]; self.images.append({"bufferView": self.hold(data), "mimeType": "image/"+kind}); self.known[key] = len(self.images)-1, a
        across, up, small, large = way; sampler = {"magFilter": large or 9729, "minFilter": small or 9987, "wrapS": across, "wrapT": up}; self.samplers += [sampler]*(sampler not in self.samplers)
        texture = {"source": self.known[key][0], "sampler": self.samplers.index(sampler)}; self.textures += [texture]*(texture not in self.textures); return {"index": self.textures.index(texture)}


def spread(q, count):
    """A push that names a few points, as one row for every point. Files with rows left out open in fewer programs."""
    at, to, turn = q; P, N = np.zeros((count, 3), "f4"), np.zeros((count, 3), "f4"); P[at], N[at] = to, turn; return P, N


def wave(sound):
    """A sound as the bytes of a .wav file."""
    a = np.asarray(sound.samples, float).reshape(len(sound.samples), -1); data = np.ascontiguousarray(np.round(np.clip(a, -1, 1)*32767), "<i2").tobytes(); wide = a.shape[1]
    return struct.pack("<4sI4s4sIHHIIHH4sI", b"RIFF", 36+len(data), b"WAVE", b"fmt ", 16, 1, wide, sound.rate, sound.rate*wide*2, wide*2, 16, b"data", len(data))+data


def write(stage, path, author="Ashen Engine", light=WATT):
    """The whole stage in one file. Says how many bytes it took. `light` is what one unit of light is called in the file."""
    out, used = File(stage.looks), set(); plain = lambda v: [round(float(x), 7) for x in v]; doc = {"asset": {"version": "2.0", "generator": author}, "scene": 0}
    materials = []
    for q in stage.looks:
        base = {"baseColorFactor": plain(np.clip(q.color, 0, 1)), "metallicFactor": float(q.metal), "roughnessFactor": float(q.rough)}; m = {"name": q.name, "pbrMetallicRoughness": base, "doubleSided": True}; more = {}
        if q.base is not None: base["baseColorTexture"] = out.picture(q.base, q.ways[0])
        if q.finish is not None: base["metallicRoughnessTexture"] = out.picture(q.finish, q.ways[1])
        if q.normal is not None: m["normalTexture"] = out.picture(q.normal, q.ways[2], True)
        if q.shade is not None: m["occlusionTexture"] = out.picture(q.shade, q.ways[4 if len(q.ways) > 4 else 1])
        top = max(q.glow)
        if top > 0:
            m["emissiveFactor"] = plain(np.array(q.glow)/max(top, 1))
            if q.shine is not None: m["emissiveTexture"] = out.picture(q.shine, q.ways[3])
            if top > 1: more["KHR_materials_emissive_strength"] = {"emissiveStrength": float(top)}
        if q.veil: m["alphaMode"] = "MASK" if q.veil == 1 else "BLEND"
        if q.veil == 1 and q.cutoff != .5: m["alphaCutoff"] = float(q.cutoff)
        if q.unlit: more["KHR_materials_unlit"] = {}
        if q.mirror < 1: more["KHR_materials_specular"] = {"specularFactor": float(q.mirror)}
        if q.clear > 0:
            more["KHR_materials_transmission"] = {"transmissionFactor": float(q.clear)}
            if q.thick > 0: more["KHR_materials_volume"] = {"thicknessFactor": float(q.thick), "attenuationColor": plain(q.tint), "attenuationDistance": .1}
        if more: m["extensions"] = more; used |= set(more)
        materials.append(m)
    meshes = []
    for name, pieces, shapes in stage.meshes:
        rows = []
        for q in pieces:
            n = q.n/np.maximum(np.linalg.norm(q.n, axis=1, keepdims=True), 1e-12); n = np.where(np.linalg.norm(n, axis=1, keepdims=True) < .5, [0, 1, 0], n); own = {"POSITION": out.numbers(q.p, 34962, ends=True), "NORMAL": out.numbers(n.astype("f4"), 34962)}
            if q.uv is not None: own["TEXCOORD_0"] = out.numbers(q.uv, 34962)
            if q.ink is not None: own["COLOR_0"] = out.numbers(np.uint16(np.clip(q.ink, 0, 1)*65535+.5), 34962, "u2", True)
            if q.bones is not None: kind = "u1" if q.bones.max(initial=0) < 256 else "u2"; [own.update({f"JOINTS_{k//4}": out.numbers(q.bones[:, k:k+4], 34962, kind), f"WEIGHTS_{k//4}": out.numbers(q.weights[:, k:k+4], 34962, "u2", True)}) for k in range(0, q.bones.shape[1], 4)]
            row = {"attributes": own, "indices": out.numbers(np.asarray(q.f).reshape(-1), 34963, "u4" if len(q.p) > 65535 else "u2"), "material": q.look, "mode": 4}
            if shapes: row["targets"] = [{"POSITION": out.numbers(P, 34962, ends=True), "NORMAL": out.numbers(N, 34962)} for P, N in (spread(s, len(q.p)) for s in q.shapes)]
            rows.append(row)
        meshes.append({"name": name, "primitives": rows, **({"weights": [0.]*len(shapes), "extras": {"targetNames": shapes}} if shapes else {})})
    nodes, cameras, lamps, eyes, shines, under = [], [], [], {}, {}, [[] for _ in stage.nodes]
    for i, n in enumerate(stage.nodes): n.up >= 0 and under[n.up].append(i)
    for i, n in enumerate(stage.nodes):
        q = {"name": n.name}
        if under[i]: q["children"] = under[i]
        for word, v, rest in (("translation", n.move, (0, 0, 0)), ("rotation", n.turn, (0, 0, 0, 1)), ("scale", n.size, (1, 1, 1))):
            if not np.allclose(v, rest, atol=1e-7): q[word] = plain(v)
        if n.mesh is not None: q["mesh"] = n.mesh
        if n.skin is not None: q["skin"] = n.skin
        if len(n.shapes): q["weights"] = plain(n.shapes)
        if n.eye: q["camera"] = eyes[i] = len(cameras); cameras.append({"name": n.name, "type": "perspective", "perspective": {"yfov": n.eye["fov"], "aspectRatio": n.eye["aspect"], "znear": .05, "zfar": 10000.}})
        more = {}
        if n.lamp:
            v = n.lamp; more["KHR_lights_punctual"] = {"light": len(lamps)}; shines[i] = len(lamps); wide = np.radians(v.get("spread", 90)/2)
            lamps.append({"name": n.name, "type": "directional" if v["kind"] == "sun" else v["kind"], "color": plain(np.clip(v.get("color", (1, 1, 1)), 0, 1)), "intensity": float(v.get("power", 1)*light), **({"spot": {"innerConeAngle": float(wide*.5), "outerConeAngle": float(min(wide, np.pi/2))}} if v["kind"] == "spot" else {}), **({"extras": {"radius": float(v["radius"])}} if "radius" in v else {})})
        if n.copies is not None: more["EXT_mesh_gpu_instancing"] = {"attributes": {word: out.numbers(np.asarray(v, "f4")) for word, v in zip(("TRANSLATION", "ROTATION", "SCALE"), n.copies)}}
        if n.sound is not None: more["KHR_audio_emitter"] = {"emitter": n.sound}
        if more: q["extensions"] = more; used |= set(more)
        if n.more: q["extras"] = n.more
        nodes.append(q)
    skins = [{"joints": [int(j) for j in joints], "inverseBindMatrices": out.numbers(np.asarray(binds, "f4").transpose(0, 2, 1).reshape(-1, 16))} for joints, binds in stage.skins]
    clips = []
    for c in stage.clips:
        samplers, channels = [], []
        for node, what, times, values in c.tracks:
            values = np.asarray(values, "f4"); own = {"move": "translation", "turn": "rotation", "size": "scale", "shapes": "weights"}.get(what)
            if own: to = {"node": int(node), "path": own}
            else:                                            # everything else is named by where it stands in the file
                if what == "power": values = values*np.float32(light)
                if what == "glow": values = values/np.float32(max(max(stage.looks[node].glow), 1))
                where = f"/materials/{node}/{OF_LOOKS[what]}" if what in OF_LOOKS else f"/cameras/{eyes[node]}/perspective/yfov" if what == "fov" else f"/extensions/KHR_lights_punctual/lights/{shines[node]}/{'color' if what == 'hue' else 'intensity'}"
                to = {"path": "pointer", "extensions": {"KHR_animation_pointer": {"pointer": where}}}; used.add("KHR_animation_pointer")
            samplers.append({"input": out.numbers(times, ends=True), "output": out.numbers(values.reshape(-1, 1) if what == "shapes" else values), "interpolation": "LINEAR"})
            channels.append({"sampler": len(samplers)-1, "target": to})
        if channels: clips.append({"name": c.name, "samplers": samplers, "channels": channels, "extras": {"loop": c.loop, **({"speed": c.speed} if c.speed else {})}})
    doc["scenes"] = [{"nodes": [i for i, n in enumerate(stage.nodes) if n.up < 0]}]
    for word, v in (("nodes", nodes), ("meshes", meshes), ("materials", materials), ("skins", skins), ("animations", clips), ("cameras", cameras), ("images", out.images)):
        if v: doc[word] = v
    if out.images: doc["textures"], doc["samplers"] = out.textures, out.samplers
    whole = {}
    if lamps: whole["KHR_lights_punctual"] = {"lights": lamps}
    if stage.sounds:
        whole["KHR_audio_emitter"] = {"audio": [{"name": q.name, "bufferView": out.hold(wave(q)), "mimeType": "audio/wav"} for q in stage.sounds], "sources": [{"name": q.name, "audio": k, "gain": float(q.gain), "loop": bool(q.loop), "autoPlay": True, "extras": {"at": float(q.at)}} for k, q in enumerate(stage.sounds)],
                                      "emitters": [{"name": q.name, "type": "positional" if any(n.sound == k for n in stage.nodes) else "global", "sources": [k]} for k, q in enumerate(stage.sounds)]}
        if away := [k for k in range(len(stage.sounds)) if not any(n.sound == k for n in stage.nodes)]: doc["scenes"][0]["extensions"] = {"KHR_audio_emitter": {"emitters": away}}
        used.add("KHR_audio_emitter")
    told = {**({"cuts": [{"at": float(t), "camera": stage.nodes[k].name} for t, k in stage.cuts]} if stage.cuts or stage.cuts_given else {}), **({"exposure": float(stage.exposure)} if stage.exposure else {})}
    if told: doc["scenes"][0]["extras"] = told
    if whole: doc["extensions"] = whole
    if used: doc["extensionsUsed"] = sorted(used)
    doc["accessors"], doc["bufferViews"], doc["buffers"] = out.accessors, out.views, [{"byteLength": out.size}]
    text = json.dumps(doc, separators=(",", ":")).encode(); text += b" "*(-len(text) % 4); whole = 12+8+len(text)+8+out.size
    if whole >= 1 << 32: raise ValueError("This is more than the 4 GB a .glb file can hold. Ask for fewer triangles")
    with open(path, "wb") as f:
        f.write(struct.pack("<4sII", b"glTF", 2, whole)+struct.pack("<I4s", len(text), b"JSON")+text+struct.pack("<I4s", out.size, b"BIN\0")); [f.write(b) for b in out.bytes]
    return whole
