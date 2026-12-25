"""A stage holds things ready to leave: nodes, surfaces, materials, bones and clips, in metres, with y up and the front
at +z. `write` puts one in a .glb file, by the rules of glTF 2.0. usd.py writes the same stage as .usdz."""
from dataclasses import dataclass, field
from io import BytesIO
import json
import re
import struct

import numpy as np
from PIL import Image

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
    ways: tuple = ((10497, 10497, 0, 0),)*4              # how base, finish, normal and shine go on past their edges, across and up, and are made smaller and larger, in the numbers of glTF


@dataclass
class Clip:
    name: str
    seconds: float
    tracks: list = field(default_factory=list)           # node, "move", "turn", "size" or "shapes", times, values
    loop: bool = True
    speed: float = 0.


class Stage:
    def __init__(self): self.nodes, self.meshes, self.skins, self.looks, self.clips, self.taken = [], [], [], [], [], {}

    def add(self, name, up=-1, **q):
        """One more node, under a name nothing else has."""
        base = name = str(name) or "node"
        while name in self.taken: self.taken[base] = k = self.taken[base]+1; name = f"{base}_{k}"
        self.taken[name] = 1; self.nodes.append(Node(name, up, **q)); return len(self.nodes)-1

    def again(self, nodes, skins, up, tracks):
        """Some nodes once more under another one, with the same meshes. Gives their tracks once more too."""
        shift, bodies = len(self.nodes)-nodes.start, len(self.skins)-skins.start; start = nodes.start
        for n in self.nodes[nodes]: self.add(re.sub(r"_\d+$", "", n.name), up if n.up < start else n.up+shift, move=n.move, turn=n.turn, size=n.size, mesh=n.mesh, shapes=n.shapes, skin=None if n.skin is None else n.skin+bodies)
        self.skins += [([j+shift for j in joints], binds) for joints, binds in self.skins[skins]]
        return [(node+shift, *rest) for node, *rest in tracks]

    def put(self, name, pieces, shapes=()): self.meshes.append((name, pieces, list(shapes))); return len(self.meshes)-1

    def look(self, *a, **q): self.looks.append(Look(*a, **q)); return len(self.looks)-1

    @property
    def triangles(self): return sum(len(q.f) for n in self.nodes if n.mesh is not None for q in self.meshes[n.mesh][1])

    @property
    def bones(self): return len({j for joints, _ in self.skins for j in joints})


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
    Image.fromarray(a).save(out, "JPEG", quality=94, subsampling=0, optimize=True)
    if min(a.shape[:2]) <= 256:                          # few dots stay as they are
        small = BytesIO(); Image.fromarray(a).save(small, "PNG", compress_level=9)
        if small.tell() < 2*out.tell(): return small.getvalue(), "png"
    return out.getvalue(), "jpeg"


class File:
    """The two halves of a .glb: what is where, and the bytes."""

    def __init__(self): self.views, self.accessors, self.bytes, self.size, self.known, self.images, self.textures, self.samplers = [], [], [], 0, {}, [], [], []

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
        if key not in self.known: data, kind = packed(a, exact); self.images.append({"bufferView": self.hold(data), "mimeType": "image/"+kind}); self.known[key] = len(self.images)-1, a
        across, up, small, large = way; sampler = {"magFilter": large or 9729, "minFilter": small or 9987, "wrapS": across, "wrapT": up}; self.samplers += [sampler]*(sampler not in self.samplers)
        texture = {"source": self.known[key][0], "sampler": self.samplers.index(sampler)}; self.textures += [texture]*(texture not in self.textures); return {"index": self.textures.index(texture)}


def spread(q, count):
    """A push that names a few points, as one row for every point. Files with rows left out open in fewer programs."""
    at, to, turn = q; P, N = np.zeros((count, 3), "f4"), np.zeros((count, 3), "f4"); P[at], N[at] = to, turn; return P, N


def write(stage, path, author="Ashen Engine"):
    """The whole stage in one file. Says how many bytes it took."""
    out, used = File(), set(); plain = lambda v: [round(float(x), 7) for x in v]; doc = {"asset": {"version": "2.0", "generator": author}, "scene": 0}
    materials = []
    for q in stage.looks:
        base = {"baseColorFactor": plain(np.clip(q.color, 0, 1)), "metallicFactor": float(q.metal), "roughnessFactor": float(q.rough)}; m = {"name": q.name, "pbrMetallicRoughness": base, "doubleSided": True}; more = {}
        if q.base is not None: base["baseColorTexture"] = out.picture(q.base, q.ways[0])
        if q.finish is not None: base["metallicRoughnessTexture"] = out.picture(q.finish, q.ways[1])
        if q.normal is not None: m["normalTexture"] = out.picture(q.normal, q.ways[2], True)
        if q.shade is not None: m["occlusionTexture"] = out.picture(q.shade, q.ways[1])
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
    nodes, cameras, under = [], [], [[] for _ in stage.nodes]
    for i, n in enumerate(stage.nodes): n.up >= 0 and under[n.up].append(i)
    for i, n in enumerate(stage.nodes):
        q = {"name": n.name}
        if under[i]: q["children"] = under[i]
        for word, v, rest in (("translation", n.move, (0, 0, 0)), ("rotation", n.turn, (0, 0, 0, 1)), ("scale", n.size, (1, 1, 1))):
            if not np.allclose(v, rest, atol=1e-7): q[word] = plain(v)
        if n.mesh is not None: q["mesh"] = n.mesh
        if n.skin is not None: q["skin"] = n.skin
        if len(n.shapes): q["weights"] = plain(n.shapes)
        if n.eye: q["camera"] = len(cameras); cameras.append({"name": n.name, "type": "perspective", "perspective": {"yfov": n.eye["fov"], "aspectRatio": n.eye["aspect"], "znear": .05}})
        nodes.append(q)
    skins = [{"joints": [int(j) for j in joints], "inverseBindMatrices": out.numbers(np.asarray(binds, "f4").transpose(0, 2, 1).reshape(-1, 16))} for joints, binds in stage.skins]
    clips = []
    for c in stage.clips:
        samplers, channels = [], []
        for node, what, times, values in c.tracks:
            samplers.append({"input": out.numbers(times, ends=True), "output": out.numbers(np.asarray(values, "f4").reshape(-1, 1) if what == "shapes" else values), "interpolation": "LINEAR"})
            channels.append({"sampler": len(samplers)-1, "target": {"node": int(node), "path": {"move": "translation", "turn": "rotation", "size": "scale", "shapes": "weights"}[what]}})
        if channels: clips.append({"name": c.name, "samplers": samplers, "channels": channels, "extras": {"loop": c.loop, **({"speed": c.speed} if c.speed else {})}})
    doc["scenes"] = [{"nodes": [i for i, n in enumerate(stage.nodes) if n.up < 0]}]
    for word, v in (("nodes", nodes), ("meshes", meshes), ("materials", materials), ("skins", skins), ("animations", clips), ("cameras", cameras), ("images", out.images)):
        if v: doc[word] = v
    if out.images: doc["textures"], doc["samplers"] = out.textures, out.samplers
    if used: doc["extensionsUsed"] = sorted(used)
    doc["accessors"], doc["bufferViews"], doc["buffers"] = out.accessors, out.views, [{"byteLength": out.size}]
    text = json.dumps(doc, separators=(",", ":")).encode(); text += b" "*(-len(text) % 4); whole = 12+8+len(text)+8+out.size
    if whole >= 1 << 32: raise ValueError("This is more than the 4 GB a .glb file can hold. Ask for fewer triangles")
    with open(path, "wb") as f:
        f.write(struct.pack("<4sII", b"glTF", 2, whole)+struct.pack("<I4s", len(text), b"JSON")+text+struct.pack("<I4s", out.size, b"BIN\0")); [f.write(b) for b in out.bytes]
    return whole
