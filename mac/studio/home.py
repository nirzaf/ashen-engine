"""The way back. Whatever leaves in a scene keeps its name and knows its home. When a file comes back from another program, only
what somebody changed there comes in: a thing that was moved is moved here, a new color is a new color here, and all the rest
stays what it was, with everything a file cannot hold. What is new becomes a model, and a world from elsewhere is a scene in
which everything is new."""
from base64 import b64decode, b64encode
from copy import deepcopy
from functools import lru_cache
from hashlib import sha256
from itertools import count
import json
import os
from pathlib import Path
import re
from weakref import ref
import zlib

import numpy as np
from scipy.spatial.transform import Rotation

from . import glb, into, ways
from .glb import TURN, quaternions, srgb
from .render import TAKES
from .schema import Problem
from .shared import alone, local, put, slug
from .sculpt import rotate

CAME = TAKES/"came"                                      # the models that were cut out of what came back
WORD = "ashen"                                           # how the property is called that says whose a node is
MOST = 100                                               # things of their own that one world may bring, as a scene has room for 128


def keep(folder, base, end, data):
    """Bytes in a file of their own. The same ones again take the file they have, and nothing that lies there is written over."""
    local(folder).mkdir(parents=True, exist_ok=True)
    with alone(folder):
        file = next(p for p in (folder/f"{base}{f'-{k}' if k > 1 else ''}{end}" for k in count(1)) if not os.path.lexists(p) or p.is_file() and p.stat().st_size == len(data) and p.read_bytes() == data)
        if not file.exists(): put(file, data)
        return file


def unit(v): return v/np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)
def rounded(v, n=5): return [round(float(x), n)+0. for x in np.ravel(v)]
def folded(data): return b64encode(zlib.compress(json.dumps(data, separators=(",", ":")).encode(), 9)).decode()
def hexed(c): return "#"+"".join(f"{int(v):02x}" for v in glb.eight(srgb(np.asarray(c[:3], float))))


def unfolded(text):
    try: return json.loads(zlib.decompressobj().decompress(b64decode(text), 1 << 24))
    except (ValueError, zlib.error): raise Problem("file", "What this file says of its scene is damaged. Export the scene again") from None


def lens(eye, at, roll=None):
    """How a camera turns, or a lamp that shines, that stands at `eye` and looks at `at`."""
    back = unit(np.asarray(eye, float)-at); right = unit(np.cross(np.where(np.abs(back[:, 2:]) > .999, [0, 1., 0], [0, 0, 1.]), back)); over = np.cross(back, right); a = np.radians(np.zeros(len(back)) if roll is None else roll)[:, None]
    return quaternions(TURN @ np.stack((right*np.cos(a)-over*np.sin(a), right*np.sin(a)+over*np.cos(a), back), 2))


def tilted(back, right):
    level = unit(np.cross(np.where(np.abs(back[:, 2:]) > .999, [0, 1., 0], [0, 0, 1.]), back))
    return np.unwrap(np.degrees(np.arctan2(-(right*np.cross(back, level)).sum(1), (right*level).sum(1))), period=360)


def beam(rows):
    """Where a lamp is and the way it shines."""
    at = np.array([(np.asarray(v["position"], float)+v.get("to", v["position"]))/2 for v in rows]); return at, np.array([np.subtract(v["aim"], a) if "aim" in v else (0, 0, -1.) for v, a in zip(rows, at)])


@lru_cache(64)
def sun(text):
    """The way the sun shines under some sky, and how strong and in what color. Nothing when it is one that lies in the scene."""
    from .export import SUN
    from .scene import Shot
    s = Shot({"version": "1", "duration": 1, "materials": {"m": {"color": "#808080"}}, "objects": {"m": {"shape": "box", "material": "m"}}, "camera": {"eye": [0, -5, 2], "target": [0, 0, 1]}, **json.loads(text)}, defer=True).frame(0., still=True)[0]; ink = np.asarray(s.sun.color, float); most = max(ink.max(), 1e-9)
    return None if float(getattr(s, "area_radius", 0) or 0) else dict(turn=lens([np.asarray(s.sun.direction, float)], np.zeros((1, 3)))[0], power=[SUN*s.sun.power*most], hue=ink/most if ink.max() > 0 else ink+1)


def values(data, t=0.):
    """Where each thing of a scene is at a moment and how strong it shines, the way a file says it, each inside what holds it."""
    from .export import LAMP
    from .joins import place
    from .scene import Shot, Surface, pose
    data = Shot(data, defer=True).data; p = pose(data, t); out = {}
    for kind in ("objects", "groups"):
        for key, q in p.get(kind, {}).items(): grow = np.broadcast_to(np.asarray(q.get("scale", 1), float), 3)*(q.get("size", 1) if q.get("shape") == "text" else 1); out[f"{kind}.{key}"] = dict(move=TURN @ place(q)[1], turn=quaternions((TURN @ rotate(*q.get("rotation", ())) @ TURN.T)[None])[0], size=grow[[0, 2, 1]])
    for word, q in (("camera", p["camera"]), *(("views."+k, v) for k, v in p.get("views", {}).items())): out[word] = dict(move=TURN @ np.asarray(q["eye"], float), turn=lens([q["eye"]], [q["target"]], [q.get("roll", 0)])[0], fov=[np.radians(q.get("fov", 45))])
    for key, q in p.get("lamps", {}).items(): at, way = beam([q]); ink = np.array(Surface(q.get("color", "#ffd2a0")).linear_rgb()); out["lamps."+key] = dict(move=TURN @ at[0], power=[LAMP*q.get("power", 1)*ink.max()], hue=ink/max(ink.max(), 1e-9), **({"turn": lens(-unit(way), np.zeros((1, 3)))[0]} if "aim" in q else {}))
    for key, q in p["materials"].items(): m = Surface(**({"roughness": .55} | {k: v for k, v in q.items() if k in ("color", "roughness", "metallic")})); out["materials."+key] = dict(color=m.linear_rgb(), rough=[m.roughness], metal=[m.metallic])
    if light := sun(json.dumps({**{k: data[k] for k in ("world", "season") if k in data}, "light": p.get("light", data.get("light", {}))}, sort_keys=True)): out["light"] = light
    return {k: {w: rounded(v, 6) for w, v in q.items()} for k, q in out.items()}


# ---- what a thing is like ----------------------------------------------------------------------------------
DIRECTIONS = np.array([[1., 0, 0], [0, 1., 0], [0, 0, 1.], [1., 1, 1], [1., 1, -1], [1., -1, 1], [-1., 1, 1]])


def measure(stage, node, own, clips=(), skip=(), legacy=False):
    """What stays the same of a shape at its first moment however a program cuts its corners: its surface, and where that lies and
    how wide. Programs keep what hangs on bones in poses and places of their own, so that counts as it shows, wherever it lies."""
    area, first, second, looks = 0., np.zeros(3), 0., set()
    mapped, uv = 0., np.zeros((2, 6))
    moment = np.zeros((3, 3)); low = np.full(len(DIRECTIONS), np.inf); high = -low
    for i in stage.under(node):
        n = stage.nodes[i]
        if i != node and i in own or n.mesh is None or i in skip: continue
        M = np.eye(4) if n.skin is not None else stage.seen(i, 0, clips, node)[0]; C = [np.eye(4)]
        if n.copies is not None: C = np.tile(np.eye(4), (len(n.copies[0]), 1, 1)); C[:, :3, :3] = Rotation.from_quat(n.copies[1]).as_matrix()*n.copies[2][:, None]; C[:, :3, 3] = n.copies[0]
        if n.skin is not None: joints, binds = stage.skins[n.skin]; bent = np.stack([stage.seen(j, 0, clips, node)[0] @ b for j, b in zip(joints, binds)])
        for q in stage.meshes[n.mesh][1]:
            looks.add(stage.looks[q.look].name); f = np.asarray(q.f).reshape(-1, 3)
            at = np.asarray(q.p, float)
            if n.skin is not None and q.bones is not None: w = np.asarray(q.weights, float); w = w/np.maximum(w.sum(1, keepdims=True), 1e-12); at0 = at; at = sum(w[:, k:k+1]*(np.einsum("nij,nj->ni", bent[q.bones[:, k], :3, :3], at0)+bent[q.bones[:, k], :3, 3]) for k in range(w.shape[1]))
            for c in C:
                p = at @ (M @ c)[:3, :3].T+(M @ c)[:3, 3]; a, b, c_ = p[f[:, 0]], p[f[:, 1]], p[f[:, 2]]; full = np.linalg.norm(np.cross(b-a, c_-a), axis=1)/2; mid = (a+b+c_)/3
                if n.skin is not None: a, b, c_ = (v-full @ mid/max(full.sum(), 1e-12) for v in (a, b, c_)); mid = mid*0
                area += full.sum(); first += full @ mid
                if legacy:
                    second += float(full @ (a*a+b*b+c_*c_).sum(1))
                    continue
                # The integral of x x.T on a triangle is its area times this sum divided by twelve.
                for v in (a, b, c_, a+b+c_): moment += v.T @ (full[:, None]*v)
                if q.uv is not None:
                    # Include where each UV lies on the surface, so a flip counts and renumbering points does not.
                    mapped += full.sum()
                    x, y, z = (np.asarray(q.uv[j], float) for j in f.T)
                    uv[:, 0] += full @ (x+y+z)
                    for u, v in ((x, a), (y, b), (z, c_), (x+y+z, a+b+c_)):
                        uv[:, 1:] += (full[:, None]*u).T @ np.c_[u, v]
                # The outer profile distinguishes shapes with the same moments, even after retriangulation.
                for v in (a, b, c_):
                    reach = v @ DIRECTIONS.T
                    low = np.minimum(low, reach.min(0, initial=np.inf)); high = np.maximum(high, reach.max(0, initial=-np.inf))
    profile = [second] if legacy or not area else [*moment[np.triu_indices(3)], *low, *high, mapped, *uv.ravel()]
    return [float(f"{v:.7g}") for v in (area, *first, *profile)], sorted(looks)


_middles = {}


def middle(picture, alpha=False):
    """A picture as 8 by 8 wide dots, worked out once, which tell it from others however it was packed."""
    if picture is None: return None
    if id(picture) not in _middles or _middles[id(picture)][0]() is not picture:
        from PIL import Image
        if len(_middles) > 500: _middles.clear()
        a = np.asarray(picture); a = a.reshape(*a.shape[:2], -1)
        mask = None
        if a.shape[2] == 4 and a[..., 3].min() < 255:
            mask = [*a.shape[:2], sha256(a[..., 3].tobytes()).hexdigest()]
        a = a[..., :3] if a.shape[2] > 2 else a[..., :1].repeat(3, 2)
        _middles[id(picture)] = ref(picture), b64encode(np.asarray(Image.fromarray(np.ascontiguousarray(a, "u1")).resize((8, 8), Image.Resampling.BOX)).tobytes()).decode(), mask
    return _middles[id(picture)][2 if alpha else 1]


def worn(q):
    """A look as few numbers, with a small likeness of each of its pictures."""
    veil = min(q.veil, 2)                                  # both kinds of translucent paint leave as BLEND
    return {"color": rounded(q.color, 4), "rough": round(float(q.rough), 4), "metal": round(float(q.metal), 4), "glow": rounded(q.glow, 4), "clear": round(float(q.clear), 4),
            "veil": veil, "cutoff": round(float(q.cutoff), 4) if veil == 1 else None, "alpha": [round(float(q.color[3]), 4), middle(q.base, True)] if veil else None,
            "pictures": [middle(a) for a in (q.base, q.finish, q.shine, q.normal, q.shade)]}


def alike(a, b):
    near = lambda x, y, by: x is None and y is None or x is not None and y is not None and np.abs(np.subtract(x, y)).max(initial=0) <= by
    def same(x, y, by): return x is None and y is None or None not in (x, y) and np.abs(np.subtract(*(np.frombuffer(b64decode(v), "u1").astype(int) for v in (x, y)))).max() <= by
    changed = [k for k in ("color", "rough", "metal", "glow", "clear") if not near(a[k], b[k], 3e-3*max(1, np.abs(np.max(a[k]))))]
    if any(a[k] != b[k] for k in ("veil", "cutoff", "alpha") if k in a) or not all(same(x, y, by) for x, y, by in zip(a["pictures"], b["pictures"], (8, 8, 8, 14, 8))): changed.append("pictures")
    return changed


def mark(out, top, shot, times=None):
    """Say in a stage whose each thing is, and all it takes to find the way back from any copy of the file."""
    stage = out.stage; own = set(out.things); sent, taken = {}, set()
    for q in stage.looks:                                  # other programs tell materials apart by their names
        base = q.name; k = 2
        while q.name in taken: q.name = f"{base}_{k}"; k += 1
        taken.add(q.name)
    for node, path in out.things.items():
        stage.nodes[node].more = {WORD: path}
        if path.startswith("objects."): shape, looks = measure(stage, node, own, stage.clips); sent[path] = {"shape": shape, "looks": looks, "node": stage.nodes[node].name}
        else: sent[path] = {"node": stage.nodes[node].name}
    lamps = {out.things[i]: {k: v if isinstance(v, str) else rounded(v, 4) for k, v in stage.nodes[i].lamp.items()} for i in out.things if stage.nodes[i].lamp}
    if "light" in sent: sun = next(i for i, p in out.things.items() if p == "light"); sent["light"]["way"] = rounded(stage.seen(sun, 0, (), top)[0][:3, 2] @ TURN, 6)
    borders = {stage.nodes[i].up for i in own} - own - {top}
    inner = []; parts = {i for i, path in out.things.items() if path.startswith("objects.")}
    for i in stage.under(top):
        if i == top or i in own: continue
        n = stage.nodes[i]; inner.append(n.name)
        if n.up in parts: parts.add(i)
        else: n.more = {**(n.more or {}), "ashen_border" if i in borders else "ashen_part": n.name}   # copies can lose their dotted names
    said = {"scene": shot.written, "sent": sent, "borders": [stage.nodes[i].name for i in sorted(borders)], "looks": {q.name: {**worn(q), **({"of": q.of} if q.of else {})} for q in stage.looks}, "lamps": lamps, "inner": inner}
    if times is not None and (shot.joined or borders) and stage.clips: said["samples"] = times.tolist()
    stage.nodes[top].more = {WORD: folded(said)}


# ---- what came back -------------------------------------------------------------------------------------------
def root(stage):
    """The node that carries a scene of Ashen, and what it says."""
    for i, n in enumerate(stage.nodes):
        said = (n.more or {}).get(WORD)
        if isinstance(said, str) and len(said) > 200: return i, unfolded(said)
    return None, None


KINDS = {"thing": "objects", "lamp": "lamps", "view": "views"}      # where a scene keeps what is new


class Back:
    """A stage beside the scene it came from, or beside an empty one."""

    def __init__(self, stage, name, quick=False, had=None, others=()):
        """`had` is what new things of this file were called before, and `others` the names that are taken elsewhere."""
        self.quick, self.had, self.others = quick, dict(had or {}), others; self.eyes_of = {}; self.whole = set(); self.stage, self.name, self.changed, self.notes, self.models, self.fresh = stage, name, [], list(getattr(stage, "notes", ())), {}, []; self.top, said = root(stage); self.foreign = said is None; long = max((c.seconds for c in stage.clips), default=0.)
        self.said = said or {"scene": {"version": "1", "duration": round(float(min(max(long, 1), 60)), 4) if long > .05 else 4, "camera": {"eye": [0, -5, 1.6], "target": [0, 0, 1], "fov": 40}, "materials": {"own": {"color": "#b0aca4", "roughness": .7}}, "objects": {}}, "sent": {}, "looks": {}, "lamps": {}, "inner": []}
        for q in stage.looks:                                  # some programs put a number behind a name
            if self.said["looks"] and re.sub(r"\.\d{3}$", "", q.name) not in self.said["looks"] and (near := [n for n in self.said["looks"] if re.fullmatch(re.escape(n)+r"[ ._-]?\d+", q.name)]): near.sort(key=len, reverse=True); q.name = next((n for n in near if not alike(self.said["looks"][n], worn(q))), near[0])
        self.data = deepcopy(self.said["scene"]); self.clips = self.played(); self.top = -1 if self.top is None else self.top
        self.borders = set()

    def played(self):
        """The clips that tell one time together: the one that belongs to the scene, or all that move different things."""
        clips, taken, out = sorted(self.stage.clips, key=lambda c: -len(c.tracks)), set(), []
        for c in clips:
            own = {(n, w) for n, w, *_ in c.tracks}
            if not own & taken: out.append(c); taken |= own
            else: self.notes.append(f"The clip {c.name} moves what {out[0].name} moves too, so it is not in the scene")
        return out

    def frames(self, node, times, above=None, new=False):
        """The generated parent already includes the entire attachment or copy, up to the scene root."""
        up = self.top if above is None else above
        if self.borders and not new:
            i = self.stage.nodes[node].up
            while i >= 0 and i != up and i != self.top:
                n = self.stage.nodes[i]
                if i in self.borders:
                    up = i
                    break
                i = n.up
        W = self.stage.seen(node, times, self.clips, up)
        return TURN.T @ W[:, :3, :3] @ TURN, W[:, :3, 3] @ TURN

    # what the scene says a thing is like, in its own frame
    def spot(self, key, data=None):
        """The thing itself in the scene as it was written, inside its groups."""
        here = (data or self.data)["objects"]
        for k, word in enumerate(parts := key.split(".")):
            if not isinstance(here, dict) or word not in here: return None
            here = here[word] if k == len(parts)-1 else here[word].get("objects")
        return here

    def item(self, path):
        kind, _, key = path.partition(".")
        if kind in ("objects", "groups"): return self.spot(key)
        return self.data.get(kind, {}).get(key) if key else self.data.setdefault(kind, {})

    def put(self, path, field, times, now, was, near, form=rounded):
        """One field of a thing: left as it is, set, or moved over time."""
        now, was = np.asarray(now, float).reshape(len(times), -1), np.asarray(was, float).reshape(len(times), -1)
        if np.abs(now-was).max() <= near: return False
        own = self.item(path)
        if own is None: self.notes.append(f"{path} was changed there, but it is one of several copies here, so it stays"); return False
        tracks = self.data.setdefault("tracks", {}); name = ("objects."+path[7:] if path.startswith("groups.") else path)+"."+field; tracks.pop(name, None)
        if np.ptp(now, axis=0).max() > near:
            keys, wide = (range(len(times)) if self.data.get("ease") == "smooth" else thinned(times, now, near)), near
            if len(keys) > 128 and self.data.get("ease") == "smooth":
                added = np.flatnonzero(~np.isin(times, self.grid))
                keys = np.union1d(added, np.linspace(0, len(times)-1, max(2, 128-len(added))).round().astype(int))
                self.notes.append(f"{name} has 128 keys, the most a track holds, so it moves a little smoother here")
            while len(keys) > 128: wide *= 1.5; keys = thinned(times, now, wide)
            if wide > near: self.notes.append(f"{name} has 128 keys, the most a track holds, so it is up to {wide:.2g} off between them")
            # A STEP holds until the float just before the jump. Give it the last tick we can write.
            ticks = np.rint(times[keys]*10000).astype(int)
            ticks[-1] = min(ticks[-1], round(self.data["duration"]*10000))
            for k in range(len(ticks)-2, -1, -1): ticks[k] = min(ticks[k], ticks[k+1]-1)
            ticks = np.maximum(ticks, np.arange(len(keys)))
            tracks[name] = [[min(int(t)/10000, self.data["duration"]), form(now[k])] for t, k in zip(ticks, keys)]
        own[field] = form(now[0])
        if not tracks: del self.data["tracks"]
        return True

    def moments(self):
        from .export import samples
        from .usd_read import slerped
        long = float(self.data["duration"]); keys = [t for row in self.said["scene"].get("tracks", {}).values() for t, *_ in row if isinstance(t, (int, float))]
        self.added = {}
        if not self.foreign:
            saved = self.said.get("samples") or samples(long)
            full = np.unique(np.r_[saved, keys].astype("f4").astype(float))
            grid = full
            if len(full) > 2400:
                grid = full[np.linspace(0, len(full)-1, 2400).astype(int)]
                grid = np.union1d(grid, np.asarray(keys, "f4"))
            for c in self.clips:
                for i, word, t, v in c.tracks:
                    if word not in ("move", "turn", "size", "power", "hue", "fov"): continue
                    between = (t > 0) & (t < long) & ~np.isin(t, grid)
                    if not between.any(): continue
                    at, value = t[between], v[between].reshape(between.sum(), -1)
                    def differs(q):
                        if word == "turn": q = np.where((value*q).sum(1, keepdims=True) < 0, -q, q)
                        return ~np.isclose(value, q, atol=1e-6, rtol=1e-6).all(1)
                    def off(samples):
                        base = glb.sampled(t, v, samples)
                        changed = differs(glb.sampled(samples, base, at))
                        if word == "turn": changed &= differs(slerped(samples, base, at))
                        return changed
                    changed = off(grid)
                    # USD interpolates on the full curve, even where we skipped a sample.
                    if len(grid) < len(full):
                        original = np.isin(at, full)
                        if not original.all(): changed = np.where(original, changed, off(full))
                    if changed.any():
                        keep = at[changed]
                        if len(keep) > 2400: keep = keep[np.linspace(0, len(keep)-1, 2400).astype(int)]
                        self.added.setdefault(i, {})[word] = keep
            return np.unique(np.clip(grid, 0, long))
        keys += [float(t) for c in self.clips for _, _, times, _ in c.tracks for t in (times[0], times[-1])]
        every = np.unique(np.concatenate([np.zeros(1), *(times for c in self.clips for _, _, times, _ in c.tracks)])); keys += [*every] if len(every) < 2400 else []
        # Sample the actual end even when the scene duration rounded down.
        long = min(60, max([long, *(c.seconds for c in self.clips)]))
        grid = np.linspace(0, long, int(np.clip(long*20, 1, 600))+1)
        return np.unique(np.clip(np.r_[grid, keys], 0, long).astype("f4")).astype(float)

    def between(self, i, times, *channels):
        """Keep unchanged channels on their arcs when a key on another channel falls between samples."""
        grid = np.isin(times, self.grid)
        for word, got, was in channels:
            keyed = grid | np.isin(times, self.added[i].get(word, ()))
            if np.allclose(got[keyed], was[keyed], rtol=1e-6, atol=1e-5): got[~keyed] = was[~keyed]

    def compare(self):
        from .dynamics import apply_drops, prepare
        from .export import placement
        from .scene import Shot, pose
        stage = self.stage; found = {}; self.originals = {v["node"]: k for k, v in self.said["sent"].items()}
        visible = {i: n for i, n in enumerate(stage.nodes) if not getattr(n, "hides", False)}
        for i, n in visible.items():
            path = (n.more or {}).get(WORD)
            if path in self.said["sent"] and i != self.top: found.setdefault(path, []).append(i)
        marked = set(found)
        for i, n in visible.items():                           # a program that drops our mark mostly keeps the name
            path = self.originals.get(n.name)
            if path and path not in marked and i != self.top: found.setdefault(path, []).append(i)
        own = {i: path for path, nodes in found.items() for i in nodes}; inner = set(self.said["inner"])
        # A model's name can be on an empty node above its last visible surface.
        empty = {i for i, path in own.items() if self.said["sent"][path].get("shape", [0])[0] > 0}
        for i, n in visible.items():
            if not empty: break
            if n.mesh is None: continue
            while i >= 0 and i not in own: i = stage.nodes[i].up
            empty.discard(i)
        empty.update(i for i, path in own.items() if path.startswith("lamps.") and not stage.nodes[i].lamp)
        from .usd import plain
        names = {n.name for n in visible.values()}
        missing = inner - names
        self.missing = any(plain(name) not in names for name in missing)
        inner.update(map(plain, missing))
        self.generated = {i for i, n in visible.items() if i not in own and
                          (n.name in inner or (n.more or {}).keys() & {"ashen_part", "ashen_border"})}
        borders = set(self.said.get("borders", ()))
        self.borders = {i for i, n in visible.items() if n.name in borders or (n.more or {}).get("ashen_border") in borders}
        if "borders" not in self.said:
            self.borders = self.generated & {stage.nodes[i].up for i in own}
        whose, twins, taken = {}, [], empty
        # A child may survive only in the copy. Claim it before choosing the original.
        def claim(i, key):                                      # with what of the group came along. What is in it twice is one more copy
            parts = {key: i}; taken.add(i); twins.append((i, parts))
            for j in stage.under(i):
                if j in own and j not in taken and (child := own[j].partition(".")[2]).startswith(key+"."):
                    if child in parts: claim(j, child)
                    else: parts[child] = j; taken.add(j)
        for path in sorted(found, key=lambda p: p.count(".")):
            nodes = [i for i in found[path] if i not in taken]
            if not nodes: continue
            nodes.sort(key=lambda i: (stage.nodes[i].name != self.said["sent"][path]["node"], i)); whose[path] = nodes[0]
            for i in nodes[1:]: claim(i, path.partition(".")[2])
        times = self.grid = self.moments()
        if not self.foreign:
            shot = Shot(self.said["scene"]); laid = shot.data; self.light = laid.get("light", {})
            @lru_cache(4800)
            def at(t):
                p = pose(laid, float(t))
                if shot.drops: apply_drops(shot.drops, p, float(t))
                p["local"] = {k: p.get(k, {}) for k in ("camera", "views", "lamps")}
                if shot.joined or shot.flights: placement(shot, p, t, ())
                return p
            now = [at(t) for t in times]
            def samples(i):
                if i not in self.added: return times, now
                when = np.union1d(times, np.concatenate(list(self.added[i].values())))
                return when, [at(t) for t in when]

            for path in self.said["sent"]:
                if path not in whose and path not in ("camera", "light"): self.gone(path)
            # When a mount disappears, keep the world poses of what it carried.
            known = ways.names(laid)+list(laid.get("lamps", {}))
            left = ways.names(ways.lay(self.data))+list(self.data.get("lamps", {}))
            loose = set()
            for path in {*whose, "camera"}-{"light"}:
                item = self.item(path)
                if item and "on" in item and ways.under(item["on"], known)[0] != ways.under(item["on"], left)[0]:
                    del item["on"]; loose.add(path)
            for path, i in whose.items():
                kind, _, key = path.partition(".")
                if kind == "light": self.sunned(i)
                if kind not in ("objects", "groups"): continue
                when, rows = samples(i)
                up = next((whose.get("groups."+link) for link in reversed(laid.get("layout", {}).get(key, ())) if isinstance(link, str)), None)
                self.placed(path, i, when, [p[kind][key] for p in rows], up, loose=path in loose)
                if kind == "objects" and not self.quick: self.shaped(path, i, own)
            self.colored(now); self.landed(times, now)

            # Only cameras and lamps leave in world space. Resolve their edits through the finished mounts.
            def parent(on, when):
                from .schema import check
                data = check(self.data, shot.where)
                drops = prepare(data, shot.meshes) if shot.drops else {}
                R, T = [], []
                for t in when:
                    p = pose(data, t); apply_drops(drops, p, t)
                    frame = shot.frames(p, t).find(on)
                    R.append(frame.R[0]); T.append(frame.T[0])
                return np.array(R), np.array(T)

            # A lamp can carry another lamp or a camera.
            def depth(path):
                on = self.item(path).get("on")
                return 1+depth("lamps."+on) if on in laid.get("lamps", {}) and on not in laid["objects"] else 0
            mounted = {path: i for path, i in whose.items() if path.startswith(("views.", "lamps."))}
            mounted["camera"] = whose.get("camera")
            for path in sorted(mounted, key=depth):
                i = mounted[path]; kind, _, key = path.partition("."); when, rows = samples(i)
                def one(p): return p[kind][key] if key else p[kind]
                read = self.lit if kind == "lamps" else self.looked
                read(path, i, when, [one(p) for p in rows], [one(p["local"]) for p in rows], parent, path in loose)
        if self.added:
            extra = np.unique(np.concatenate([t for tracks in self.added.values() for t in tracks.values()]))
            if len(extra) < 2400: times = np.union1d(times, extra)
        for i, parts in twins: self.twin(i, times, own, parts)
        above, k = set(), self.top                             # what a program hangs a whole scene under is not a part of it
        while k >= 0: above.add(k); k = stage.nodes[k].up
        new = [i for i in visible if i not in above and i not in own and self.is_new(i, own, inner)]
        self.bring([i for i in new if not self.inside(i, new)], times, own); self.hear()
        self.cut(whose)
        if not self.data["objects"]: raise Problem("file", "There is nothing to see in this file: it has no surfaces")
        return self.data

    def cut(self, whose):
        """Which camera is on when. The first one is Ashen's own camera."""
        views = {**{i: p.partition(".")[2] or "camera" for p, i in whose.items() if p == "camera" or p.startswith("views.")}, **self.eyes_of}
        if any(k not in views for _, k in self.stage.cuts): return
        rows = [(round(t, 4), views[k]) for t, k in sorted(self.stage.cuts)]
        if rows and rows[0] == (0., "camera"): rows.pop(0)
        if rows == [(round(float(c["at"]), 4), c["view"]) for c in self.data.get("cuts", ())]: return
        new = [{"at": t, "view": v} for t, v in rows if t < self.data["duration"]]
        if new: self.data["cuts"] = new
        elif (self.stage.cuts_given or self.stage.cuts) and not rows: self.data.pop("cuts", None)
        else: return
        self.foreign or self.changed.append("the cuts are others")

    def inside(self, i, some):
        some = set(some)
        while (i := self.stage.nodes[i].up) >= 0:
            if i in some: return True
        return False

    def is_new(self, i, own, inner):
        n = self.stage.nodes[i]
        if self.foreign: return True
        if i in self.generated or re.sub(r"\.\d{3}$", "", n.name) in inner: return False
        k, inside = i, False
        while (k := self.stage.nodes[k].up) >= 0 and k != self.top:
            if k in self.whole: return bool(n.lamp)
            if k in own: return (n.mesh is not None or bool(n.lamp)) and not self.meshed(n, inner)
            inside |= k in self.generated
        if inside and n.mesh is not None:
            # USD splits a node with several materials into one mesh per material.
            if re.sub(r"_mesh\d*$", "", n.name) == self.stage.nodes[n.up].name: return False
            if not self.missing: return True
            # A copy can lose both its name and mark. Its parent and surface still identify it.
            shape, looks = measure(self.stage, i, own, self.clips)
            if any(q.get("looks") == looks and len(q["shape"]) <= len(shape) and np.allclose(q["shape"], shape[:len(q["shape"])])
                   for q in self.said["sent"].values()): return False
        return True

    def meshed(self, n, inner):
        if n.mesh is None: return False
        name = re.sub(r"\.\d{3}$", "", self.stage.meshes[n.mesh][0])
        return name in inner or name in self.originals

    def landed(self, times, now):
        """What fell onto something that is no longer still, or no longer there, falls the same way without it."""
        for key, item in self.data["objects"].items():
            if not isinstance(item, dict) or not (drop := item.get("drop")): continue
            on = self.data["objects"].get(drop["support"]); tracks = self.data.get("tracks", {})
            if on and on.get("shape") == "box" and not any(on.get("rotation", ())) and item.get("shape") != "model" and not any(f"objects.{k}.{f}" in tracks for k in (key, drop["support"]) for f in ways.PLACED): continue
            del item["drop"]
            if f"objects.{key}.position" not in tracks: at = np.array([p["objects"][key]["position"] for p in now], float); self.put("objects."+key, "position", times, at, at+1e3, 1e-3)

    # one thing after the other
    def placed(self, path, i, times, was, up=None, new=False, loose=False):
        R, T = self.frames(i, times, up, new or loose)
        there = [np.asarray(q.get("position", (0, 0, 0)), float) for q in was]; grow = [np.broadcast_to(np.asarray(q.get("scale", 1), float), 3)*(float(q.get("size", 1)) if q.get("shape") == "text" else 1) for q in was]; size = np.linalg.norm(R, axis=1); turn = R/np.maximum(size[:, None], 1e-12)
        flip = np.linalg.det(turn) < 0
        if new and (flip.any() or not np.allclose(turn.transpose(0, 2, 1) @ turn, np.eye(3), atol=1e-6)): return False
        size[flip, 0] *= -1; turn[flip, :, 0] *= -1; fine = .05 if self.quick else 1; ask = np.stack([rotate(*q.get("rotation", ())) for q in was]).astype(float); wide = max(1., np.abs(there).max()); done = []
        pivot = was[0].get("pivot")
        if i in self.added and not new:
            source = np.asarray(there) if pivot is None else there-(ask*np.asarray(grow)[:, None]) @ pivot
            self.between(i, times, ("turn", turn, ask), ("size", size, np.asarray(grow)), ("move", T, source))
        if pivot is not None: T += (turn*size[:, None]) @ pivot
        # A collapsed transform cannot tell us the complete turn. Keep the authored one there.
        flat = (size == 0).any(1)
        turn[flat] = ask[flat]
        if self.put(path, "position", times, T, there, 2e-3 if any("drop" in q for q in was) else 2e-4*wide*fine): done.append("moved")
        if np.abs(turn-ask).max() > 2e-3*fine:
            a = np.unwrap(Rotation.from_matrix(turn).as_euler("xyz", degrees=True), axis=0, period=360); done += ["turned"]*self.put(path, "rotation", times, a, a+1e3, .02, lambda v: rounded(v, 3))
        if np.abs(size-grow).max() > 1e-3*fine*np.abs(grow).max():
            if (size < 0).any(): self.notes.append(f"{path} was mirrored there, which stays out"); size = np.abs(size)
            letters = np.array([float(q.get("size", 1)) if q.get("shape") == "text" else 1. for q in was])[:, None]; done += ["resized"]*self.put(path, "scale", times, np.clip(size/letters, .001, 500), np.array(grow)/letters, 1e-3*fine)
        if done and not new: self.changed.append(f"{path.partition('.')[2]} {', '.join(done)}")
        return True

    def shaped(self, path, i, own, copy=None):
        """A thing whose surface is another one now comes back as a model in its place. So does a `copy` of it that is like it no more."""
        was = self.said["sent"][path]; path = copy or path; key = path.partition(".")[2]; base = lambda n: re.sub(r"\.\d{3}$", "", n); item = self.spot(key)
        old = was["shape"]
        if old[0] <= 0: return
        legacy = len(old) == 5                              # earlier files kept only the sum over all axes
        shape, looks = measure(self.stage, i, own, self.clips, legacy=legacy)
        def fits(shape):
            size = max(old[0], 1e-12); wide = np.sqrt(size)
            scale = [size, *[size*wide]*3, size**2] if legacy else [size, *[size*wide]*3, *[size**2]*6, *[wide]*(2*len(DIRECTIONS))]
            # Files from before texture coordinates were counted end at the profile.
            if len(old) > len(scale): scale += [size]+([size]*3+[size*wide]*3)*2
            # Distant parts can have large moments, saved to seven significant figures.
            return len(old) == len(scale) <= len(shape) and np.allclose(shape[:len(old)], old, rtol=1e-6, atol=np.multiply(scale, 4e-3 if bent else 2e-4))
        under = self.stage.under(i); bent = any(self.stage.nodes[k].skin is not None for k in under); inner = set(self.said["inner"]); same = fits(shape); guests = {k for k in under if k != i and k not in own and self.stage.nodes[k].mesh is not None and not self.meshed(self.stage.nodes[k], inner)}
        if not same and guests and fits((alone := measure(self.stage, i, own, self.clips, guests, legacy))[0]): same, looks = True, alone[1]      # it is as it was, and something new hangs on it
        else: self.whole.add(i)
        other = {base(n) for n in looks}-{base(n) for n in was["looks"]}
        whose = lambda n: (self.said["looks"].get(n) or self.said["looks"].get(base(n)) or {}).get("of")
        if item is None or same and not other and not any("pictures" in new or not whose(n) for n in looks if (new := self.recolored(n))): return
        if same and other and len(looks) == 1:
            look = next(q for q in self.stage.looks if q.name == looks[0]); name = whose(look.name)
            if name or self.simple(look):
                if not name: name = base(look.name); name = self.free(name, self.data["materials"], "material"); self.data["materials"][name] = self.material(look)
                item["material"] = name; self.changed.append(f"{key} has the material {name}"); return
        model = self.model([i], key); keep = {k: item[k] for k in ("position", "rotation", "scale", "casts_shadow", "copies", "on", "pivot") if k in item}
        if item.get("shape") == "text" and "size" in item: keep["scale"] = rounded(np.multiply(item.get("scale", 1), item["size"]))
        item.clear(); item.update(shape="model", model=model, material=self.neutral(), **keep); self.changed.append(f"{key} has another shape or look, so it is the model {model} now")
        for name in [n for n in self.data.get("tracks", {}) if n.startswith(path+".") and n.rsplit(".", 1)[1] not in ways.PLACED]: del self.data["tracks"][name]

    def simple(self, q): return q.base is None and q.finish is None and q.shine is None and q.normal is None and not q.veil and not q.unlit

    def material(self, q):
        top = max(max(q.color[:3]), 1e-6); glow = max(q.glow); ink = np.array(q.glow)/glow if glow > 0 and max(q.color[:3]) < .02 else np.array(q.color[:3])
        return {"color": hexed(ink), "roughness": round(float(np.clip(q.rough, 0, 1)), 3), "metallic": round(float(np.clip(q.metal, 0, 1)), 3), **({"emission": round(float(min(glow/max(ink.max(), 1e-6), 16)), 3)} if glow > 0 else {}), **({"transmission": round(float(min(q.clear, 1)), 3)} if q.clear > 0 else {})}

    def recolored(self, name):
        q = next(q for q in self.stage.looks if q.name == name); was = self.said["looks"].get(name) or self.said["looks"].get(re.sub(r"\.\d{3}$", "", name)); return [k for k in alike(was, worn(q)) if k != "clear"] if was else []

    def colored(self, now):
        """Materials that got other numbers. One that changes in time may come back as it is at any moment."""
        from .scene import Surface
        def moment(m, field, v):
            if f"materials.{m}.{field}" not in self.said["scene"].get("tracks", {}): return False
            some = [p["materials"][m].get(field, 0) for p in now]; some, v = (np.array([Surface(q).linear_rgb() for q in some]), np.array(Surface(v).linear_rgb())) if field == "color" else (np.array(some, float), float(v)); return bool(np.all((v >= some.min(0)-.02) & (v <= some.max(0)+.02)))
        done = set(); silent = any(w["clear"] for w in self.said["looks"].values()) and not any(q.clear for q in self.stage.looks)
        if silent: self.notes.append("The file does not say what is clear like glass, so that stays as it was here.")
        for q in self.stage.looks:
            was = self.said["looks"].get(re.sub(r"(\.\d{3})+$", "", q.name)); m = (was or {}).get("of")
            if m not in self.data["materials"] or m in done or not (other := [k for k in alike(was, worn(q)) if k != "clear" or not silent]) or "pictures" in other: continue      # what got pictures there is a model by now
            own, new = self.data["materials"][m], self.material(q); done.add(m); fields = {"color": "color", "rough": "roughness", "metal": "metallic", "glow": "emission", "clear": "transmission"}; other = [k for k in other if self.quick or not moment(m, fields[k], new.get(fields[k], 0))]
            for k in other:
                track = self.data.get("tracks", {}).get(f"materials.{m}.{fields[k]}")
                if self.quick and track and k in ("rough", "metal"): k == "rough" and own.pop("reflection", None); own[fields[k]] = new.get(fields[k], 0); by = own[fields[k]]-track[0][1]; track[:] = [[t, round(float(np.clip(v+by, 0, 1)), 4)] for t, v in track]; continue      # somebody said where it begins now
                if k == "color" and was["clear"] and q.clear: new["color"] = hexed(np.array(q.color[:3]))
                own[fields[k]] = new.get(fields[k], 0)
                if k == "rough": own.pop("reflection", None)
                self.data.get("tracks", {}).pop(f"materials.{m}.{fields[k]}", None)
            if other: self.changed.append(f"the material {m} has another "+" and ".join(fields.get(k, k) for k in other))

    def eyes(self, i, times, far=None):
        """A camera as eye, target, roll and fov at some times."""
        W = self.stage.seen(i, times, self.clips, self.top); R, T = W[:, :3, :3]/np.linalg.norm(W[:, :3, :3], axis=1)[:, None], W[:, :3, 3] @ TURN; R = TURN.T @ R; back, right = R[:, :, 2], R[:, :, 0]; far = np.full(len(times), 5.) if far is None else far
        t = next(((t, v) for c in self.clips for n, w, t, v in c.tracks if n == i and w == "fov"), None)
        fov = np.degrees(np.interp(times, *t) if t else np.full(len(times), self.stage.nodes[i].eye["fov"])); return T, T-back*far[:, None], tilted(back, right), fov, back, right

    def looked(self, path, i, times, was, written, parent, loose):
        own = self.item(path)
        get = lambda k, d: np.array([q.get(k, d) for q in was], float); eye, at = get("eye", 0), get("target", 0); far = np.linalg.norm(eye-at, axis=1); done = []
        if i is not None and self.stage.nodes[i].eye: T, to, roll, fov, back, right = self.eyes(i, times, far)
        elif loose: T, to, roll, fov, back = eye, at, get("roll", 0), get("fov", 45), unit(eye-at)
        else: return
        if i in self.added:
            self.between(i, times, ("move", T, eye), ("turn", back, unit(eye-at)), ("turn", roll, get("roll", 0)), ("fov", fov, get("fov", 45)))
            to = T-back*far[:, None]
        off = max(np.abs(T-eye).max(), np.abs(back-unit(eye-at)).max()*max(1, far.max())); bent = np.abs((roll-get("roll", 0)+180)%360-180).max()
        if loose or off > 2e-3*max(1., np.abs(eye).max()) or bent > .1:
            own.pop("fly", None)
            if "on" in own:
                R, offset = parent(own["on"], times)
                local = np.linalg.solve(R, np.stack((T-offset, to-offset), 2))
                T, to = local[:, :, 0], local[:, :, 1]
                # Right is normal to the plane of sight and up, even under uneven scale.
                roll = tilted(unit(T-to), np.einsum("nji,nj->ni", R, right))
                far = np.linalg.norm(T-to, axis=1)
            for field, v in (("eye", T), ("target", to)):
                self.put(path, field, times, v, [q[field] for q in written], 2e-3*max(1., far.min()))
            self.put(path, "roll", times, roll, [q.get("roll", 0) for q in written], .05, lambda v: round(float(v[0]), 3))
            done.append("moved")
        if self.put(path, "fov", times, fov, get("fov", 45), .05, lambda v: round(float(v[0]), 3)): done.append("zoomed")
        if done: self.changed.append(f"{path.partition('.')[2] or path} {' and '.join(done)}")

    def lamp(self, i, times):
        n = self.stage.nodes[i]; v = n.lamp; W = self.stage.seen(i, times, self.clips, self.top); at, way = W[:, :3, 3] @ TURN, -unit(W[:, :3, 2]) @ TURN; t = {w: (t, a) for c in self.clips for k, w, t, a in c.tracks if k == i and w in ("power", "hue")}
        power = np.interp(times, *t["power"]) if "power" in t else np.full(len(times), float(v.get("power", 1)))
        hue = glb.sampled(*t["hue"], times) if "hue" in t else np.tile(np.asarray(v.get("color", (1, 1, 1)), float), (len(times), 1))
        return at, way, power, hue, "power" in t

    def lit(self, path, i, times, world, written, parent, loose):
        from ashen_core import Material
        from .export import LAMP
        n, key = self.stage.nodes[i], path.partition(".")[2]
        was = world if loose else written
        at, way, power, hue, keyed = self.lamp(i, times)
        get = lambda k, d: np.array([q.get(k, d) for q in was], float); own = self.data["lamps"][key]; done = []; sent = self.said["lamps"].get(path, {})
        mid, direction = beam(world)
        if i in self.added: self.between(i, times, ("move", at, mid), ("turn", way, unit(direction)))
        moved = np.abs(at-mid).max() > 1e-3 or n.lamp["kind"] == "spot" and ("aim" not in was[0] or np.abs(way-unit(direction)).max() > 2e-3)
        resized = "radius" in n.lamp and "radius" in sent and abs(n.lamp["radius"]-sent["radius"][0]) > 1e-3
        grow = 1.
        if "on" in own and (moved or resized):
            R, T = parent(own["on"], times)
            grow = np.cbrt(abs(np.linalg.det(R[0])))
            local = np.linalg.solve(R, np.stack((at-T, way), 2))
            at, way = local[:, :, 0], unit(local[:, :, 1])
        if loose: own["radius"] = round(float(np.clip(world[0]["radius"], .001, 10)), 5)
        mid, direction = beam(was)
        if not moved: at, way = mid, unit(direction)
        for field in ("position", "to"):
            if field in was[0] and self.put(path, field, times, get(field, 0)+(at-mid), [q[field] for q in written], 1e-3) and not done: done.append("moved")
        if n.lamp["kind"] == "spot":
            aim = get("aim", 0) if "aim" in was[0] else mid+[0, 0, -1.]
            new = at+way*np.linalg.norm(aim-mid, axis=1)[:, None]
            if self.put(path, "aim", times, new, [q["aim"] for q in written] if "aim" in written[0] else new+1e3, 1e-3) and not done: done.append("turned")
            if abs(n.lamp.get("spread", 60)-(sent.get("spread") or [was[0].get("spread", 60)])[0]) > .2: own["spread"] = round(float(np.clip(n.lamp["spread"], 1, 175)), 2); done.append("opened")
        ink = np.array([np.array(Material(q.get("color", "#ffd2a0")).linear_rgb()) for q in was]); full = ink*get("power", 1)[:, None]*LAMP; new = hue*power[:, None]; hues = lambda v: v/np.maximum(v.max(1, keepdims=True), 1e-9)
        if np.ptp(full, axis=0).max() > 1e-6:
            if np.abs(new*4*np.pi-(full if keyed else full[0])).max() <= .01*full.max(): new = full      # Blender opens a lamp that changes 4 pi too weak
            elif not keyed and np.ptp(new, axis=0).max() < 1e-6 and np.abs(new[0]-full[0]).max() <= .01*full.max():
                self.notes.append(f"The file holds only how the lamp {key} shines at the start. It keeps changing as it did here."); new = full
        if np.abs(new-full).max() > .01*max(full.max(), 1e-6):
            lit = new.max(1) > 1e-9
            colors = hues(new[lit])
            if len(colors) and np.abs(colors-hues(ink[lit])).max() > .01:
                own["color"] = hexed(colors[0]); self.data.get("tracks", {}).pop(path+".color", None)
                ink = np.tile(Material(own["color"]).linear_rgb(), (len(times), 1)); done.append("colored")
            self.put(path, "power", times, np.clip(new.max(1)/LAMP/np.maximum(ink.max(1), 1e-6), 0, 1000), get("power", 1), .004*max(1, full.max()/LAMP), lambda v: round(float(v[0]), 3)) and done.append("brighter or darker")
        if resized: own["radius"] = round(float(np.clip(n.lamp["radius"]/grow, .001, 10)), 4); done.append("resized")
        if done: self.changed.append(f"the lamp {key} {', '.join(done)}")

    def sunned(self, i):
        """The sun, as it is at the start."""
        from .export import SUN
        n = self.stage.nodes[i]; sent = self.said["lamps"].get("light", {})
        if not n.lamp or not sent: return
        W = self.stage.seen(i, 0, self.clips, self.top)[0]; way = unit(W[:3, 2]) @ TURN; light = self.data.get("light", {}); light = light if isinstance(light, dict) else deepcopy(self.light); done = []; power, hue = float(n.lamp.get("power", 1)), np.asarray(n.lamp.get("color", (1, 1, 1)), float); first = np.asarray(self.said["sent"]["light"].get("way", way), float)
        if np.abs(way-first).max() > (3e-4 if self.quick else 3e-3):
            if {"time", "sun", "real"} & light.keys() or "world" in self.data: light["sun"] = [round(float(np.degrees(np.arctan2(way[1], way[0]))), 2), round(float(np.degrees(np.arcsin(np.clip(way[2], -1, 1)))), 2)]
            else: light["direction"] = rounded(way, 4)
            done.append("moved")
        if abs(power-sent["power"][0]) > .01*max(sent["power"][0], 1e-6): light["power"] = round(float(np.clip(power/SUN, 0, 32)), 4); done.append("brighter or darker")
        if np.abs(hue-sent["color"]).max() > .01: light["color"] = rounded(hue, 4); done.append("colored")
        if done:
            self.data["light"] = light
            for name, by in (("time", "moved"), ("direction", "moved"), ("sun", "moved"), ("power", "brighter or darker"), ("color", "colored")): by in done and self.data.get("tracks", {}).pop("light."+name, None)
            if not self.data.get("tracks", 1): del self.data["tracks"]
            self.changed.append("the sun "+", ".join(done))

    def gone(self, path):
        kind, _, key = path.partition(".")
        if kind == "views" or kind == "lamps": self.data.get(kind, {}).pop(key, None)
        elif (at := key.rpartition("."))[2]:
            here = self.spot(at[0]) if at[0] else self.data
            if not here or at[2] not in here.get("objects", {}): return
            del here["objects"][at[2]]
            if at[0] and not here["objects"]: self.gone("groups."+at[0])
        for name in [n for n in self.data.get("tracks", {}) if n.startswith((path+".", *([f"objects.{key}."] if kind in ("objects", "groups") else ())))]: del self.data["tracks"][name]
        if kind == "views": self.data["cuts"] = [c for c in self.data.get("cuts", ()) if c["view"] != key] or None; self.data = {k: v for k, v in self.data.items() if v is not None}
        self.changed.append(f"{key} was taken away")

    def twin(self, i, times, own, parts):
        """A thing of ours that somebody copied there is the same thing once more here."""
        kind, _, key = own[i].partition(".")
        if kind == "lamps": return self.bring_lamp(i, times)
        if kind in ("camera", "views"): return self.bring_view(i, times)
        first = self.said["scene"]; item = self.spot(key, first) if kind in ("objects", "groups") else None      # whatever became of the original since
        if not item: return
        def surviving(k, q):
            if k not in parts: return
            if "objects" not in q: return deepcopy(q)
            children = {n: one for n, v in q["objects"].items() if (one := surviving(k+"."+n, v))}
            if children: return dict(q, objects=children)

        item = surviving(key, item)
        if not item: return
        item.pop("copies", None)
        if "drop" not in (self.spot(key) or {}): item.pop("drop", None)
        name = self.free(key.replace(".", "_"), self.data["objects"], node=self.stage.nodes[i].name)
        self.data["objects"][name] = item
        leaves = tuple(own[j]+"." for j in parts.values() if own[j].startswith("objects."))
        for old, track in first.get("tracks", {}).items():
            if old.startswith(leaves) and old.rsplit(".", 1)[1] not in ways.PLACED:
                self.data.setdefault("tracks", {})["objects."+name+old[len("objects."+key):]] = deepcopy(track)
        before = len(self.changed)
        for k, node in parts.items():
            new = name+k[len(key):]
            if not (part := self.spot(new)): continue
            self.placed("objects."+new, node, times, [part]*len(times), parts.get(k.rpartition(".")[0]))
            if own[node].startswith("objects.") and not self.quick: self.shaped(own[node], node, own, "objects."+new)
        del self.changed[before:]; self.changed.append(f"{name} is a copy of {key}")

    # ---- what is new
    def free(self, name, taken, other="thing", node=None):
        whose = f"{other} {node or name}"
        if self.had.get(whose, name) not in taken and whose in self.had: return self.had[whose]
        base = re.sub(r"[^a-z0-9_-]+", "_", name.lower()).strip("_-")[:40]; base = base if base[:1].isalpha() else f"{other}_{base}".strip("_"); out, k = base, 2
        while out in taken or out in self.others: out = f"{base}_{k}"; k += 1
        self.had[whose] = out; return out

    def neutral(self):
        if "own" not in self.data["materials"]: self.data["materials"]["own"] = {"color": "#b0aca4", "roughness": .7}
        return "own"

    def model(self, nodes, name, whole=False):
        """Some nodes as a model that is kept here."""
        from . import models
        part = self.stage.only(nodes, slug(name, "thing"), self.top if whole else None); CAME.mkdir(parents=True, exist_ok=True)
        for n in part.nodes: n.more = n.lamp = n.eye = n.sound = None
        for c in part.clips: c.tracks = [t for t in c.tracks if t[1] not in ("fov", "power", "hue")]
        part.clips = [c for c in part.clips if c.tracks]; new = CAME/f".{os.urandom(6).hex()}.new"
        try: glb.write(part, new); file = keep(CAME, f"{slug(self.name, 'world', 18)}-{slug(name, 'thing', 16)}", ".glb", new.read_bytes())
        finally: new.unlink(missing_ok=True)
        made, _ = models.take_in(file, {"keep_origin": True}); self.models[name] = made; return made

    def split(self, nodes, own):
        """Which nodes are things of their own. One that only holds others gives way to them."""
        stage, out = self.stage, []; bones = {j for joints, _ in stage.skins for j in joints}; heavy = lambda i: any(stage.nodes[k].mesh is not None for k in stage.under(i))
        for i in nodes:
            kids = [k for k in range(len(stage.nodes)) if stage.nodes[k].up == i and k not in own]; n = stage.nodes[i]; held = {k for k in stage.under(i)}
            alone = n.mesh is None and not n.lamp and not n.eye and len([k for k in kids if heavy(k) or any(stage.nodes[j].lamp or stage.nodes[j].eye for j in stage.under(k))]) > 0 and not held & bones and not any(t[0] == i for c in self.clips for t in c.tracks)
            if alone: out += self.split(kids, own)
            else: out.append(i)
        return out

    def bring(self, nodes, times, own):
        stage = self.stage; things = self.split(nodes, own); solid = [i for i in things if any(stage.nodes[k].mesh is not None and not getattr(stage.nodes[k], "hides", False) for k in stage.under(i))]; tied = {}
        for i in solid:                                      # what one skeleton holds is one thing
            for k in stage.under(i):
                if stage.nodes[k].skin is not None:
                    j = stage.skins[stage.nodes[k].skin][0][0]
                    while stage.nodes[j].up >= 0 and stage.nodes[j].up != self.top and j not in things: j = stage.nodes[j].up
                    tied[i] = j
        groups = {}
        for i in solid: groups.setdefault(tied.get(i, i), []).append(i)
        rows = sorted(groups.items(), key=lambda q: -sum(len(p.f) for i in q[1] for k in stage.under(i) if stage.nodes[k].mesh is not None for p in stage.meshes[stage.nodes[k].mesh][1])); room = max(1, MOST-len(self.data["objects"]))
        if len(rows) > room: rest = [i for _, some in rows[room-1:] for i in some]; rows = rows[:room-1]+[(None, rest)]
        for lead, some in rows:
            name = self.free(stage.nodes[lead].name if lead is not None else "rest", self.data["objects"]); whole = lead is None or len(some) > 1 or lead not in some; item = {"shape": "model", "material": self.neutral()}; self.data["objects"][name] = item
            if not whole:
                item["position"] = [0, 0, 0]
                whole = not self.placed("objects."+name, lead, times, [item]*len(times), new=True)
            item["model"] = self.model(some, name, whole)
            from . import models
            if (made := models.load(item["model"])).clips and made.moving: item["clip"] = [{"clip": made.clips[0].name, "loop": False}]
            elif made.clips: item["clip"] = "none"
            self.fresh.append(name); self.foreign or self.changed.append(f"{name} is new")
        for i in sorted({k for i in nodes for k in stage.under(i)}):
            if stage.nodes[i].lamp: self.bring_lamp(i, times)
            if stage.nodes[i].eye: self.bring_view(i, times)
        if self.foreign: self.lights_up(); self.frame()

    def bring_lamp(self, i, times):
        from .export import LAMP, SUN
        n = self.stage.nodes[i]; at, way, power, hue, _ = self.lamp(i, times); v = n.lamp
        if v["kind"] == "sun":
            light = self.data.setdefault("light", {})
            if not self.foreign or "direction" in light: self.notes.append(f"{n.name} is a second sun, and a scene here has one"); return
            light.update(direction=rounded(-way[0], 4), power=round(float(np.clip(power[0]/SUN, 0, 32)), 4), color=rounded(hue[0], 4)); return
        lamps = self.data.setdefault("lamps", {})
        if len(lamps) >= 64: self.notes.append("A scene has 64 lamps at most. The others stay out"); return
        name = self.free(re.sub("^lamp_", "", n.name), lamps, "lamp", n.name); lamps[name] = {"position": rounded(at[0]), "color": hexed(hue[0]), "power": 1, **({"radius": round(float(np.clip(v["radius"], .001, 10)), 4)} if "radius" in v else {"radius": .05}), **({"aim": rounded(at[0]+way[0]), "spread": round(float(np.clip(v.get("spread", 60), 1, 175)), 2)} if v["kind"] == "spot" else {})}; path = "lamps."+name
        self.put(path, "position", times, at, at+1e3, 1e-3); self.put(path, "power", times, np.clip(power/LAMP, 0, 1000), power*0-1, 1e-3*max(1, power.max()), lambda v: round(float(v[0]), 3))
        if v["kind"] == "spot": self.put(path, "aim", times, at+way, at+1e3, 1e-3)
        self.foreign or self.changed.append(f"the lamp {name} is new")

    def bring_view(self, i, times):
        T, to, roll, fov, *_ = self.eyes(i, times); n = self.stage.nodes[i]
        if self.foreign and not getattr(self, "filmed", False): self.filmed, path = True, "camera"
        else: views = self.data.setdefault("views", {}); name = self.free(n.name, {*views, "camera"}, "view"); views[name] = {}; path = "views."+name; self.foreign or self.changed.append(f"the camera {name} is new")
        self.eyes_of[i] = path.partition(".")[2] or "camera"
        for field, v, near, form in (("eye", T, 1e-3, rounded), ("target", to, 1e-3, rounded), ("fov", fov[:, None], .05, lambda v: round(float(np.clip(v[0], 3, 140)), 3))): self.put(path, field, times, v, v+1e3, near, form)
        if np.abs(roll).max() > .1: self.put(path, "roll", times, roll, roll+1e3, .05, lambda v: round(float(v[0]), 3))

    def lights_up(self):
        """The light of a world that came without a sun, or with a sky of its own."""
        light, sky = self.data.setdefault("light", {}), self.stage.sky
        if sky is not None: high = len(sky)//2; light["zenith"], light["horizon"] = (rounded(np.clip(np.asarray(v, float).mean((0, 1)), 0, 8)**(1/2.2), 3) for v in (sky[:max(1, high//2)], sky[max(0, high-max(1, high//6)):high]))
        if "direction" not in light: light.update({"power": 0} if self.data.get("lamps") else {"direction": [-.5, -.7, .8], "power": 1.7})
        if sky is None: light.update({"ambient": .35, "horizon": [.35, .38, .42], "zenith": [.18, .2, .24]} if self.data.get("lamps") else {"ambient": .5})
        light["fog"] = 0

    def frame(self):
        """A camera that sees everything, for a world that came without one."""
        if getattr(self, "filmed", False): return
        from . import models
        low, high = [], []
        for name in self.fresh:
            item = self.data["objects"][name]; p = models.load(item["model"]).points(0, item.get("clip"), 4000)*np.asarray(item.get("scale", 1)) @ rotate(*item.get("rotation", ())).T.astype(float)+item.get("position", (0, 0, 0)); low.append(p.min(0)); high.append(p.max(0))
        self.data["camera"] = {**models.stage("x", (np.min(low, 0), np.max(high, 0)), {})["camera"]}

    def hear(self):
        self.sounds = []
        for k, q in enumerate(self.stage.sounds):
            file = keep(CAME, f"{slug(self.name, 'world', 18)}-{slug(q.name, 'sound', 16)}", ".wav", glb.wave(q)); self.sounds.append({"file": str(file), "at": round(float(q.at), 4), "gain": round(float(np.clip(q.gain, 0, 3)), 3)})


def thinned(t, v, near):
    """The fewest keys that a straight way between them takes within `near` of all."""
    keep, todo = {0, len(t)-1}, [(0, len(t)-1)]
    while todo:
        a, b = todo.pop()
        if b-a < 2: continue
        u = ((t[a+1:b]-t[a])/(t[b]-t[a]))[:, None]; off = np.abs(v[a+1:b]-(v[a]+u*(v[b]-v[a]))).max(1); k = int(off.argmax())
        if off[k] > near: k += a+1; keep.add(k); todo += [(a, k), (k, b)]
    return sorted(keep)


def back(path, name=None):
    """A file as a scene: what somebody changed in one of ours, or a world from elsewhere. Gives the scene and what to say of it."""
    b = Back(into.read(path), name or Path(path).stem); return b.compare(), b


def ours(stage): return root(stage)[1] is not None


def worlds(stage):
    """What a file has that a model has no room for."""
    lamps, eyes = (sum(bool(getattr(n, k)) for n in stage.nodes) for k in ("lamp", "eye")); return [f"{v} {word}{'s' if v > 1 else ''}" for v, word in ((lamps, "light"), (eyes, "camera"), (len(stage.sounds), "sound")) if v]


def advance(path, stage=None, way="cli", backend=None):
    """Bring a whole world in, or what changed in one of ours, and draw it."""
    from .agent import act, own_pictures
    path = Path(path).expanduser(); b = Back(stage or into.read(path), path.stem)
    if way != "cli": own_pictures(b.said["scene"], None)       # compare opens the original before applying changes
    data = b.compare(); seen = act("board", {"scene": data}, local=way == "cli", way=way, backend=backend)
    scene = seen["revision"]; file = keep(CAME, slug(path.stem, "world"), ".json", (json.dumps(data, indent=1)+"\n").encode())
    follow = {"tool": "ashen_render", "arguments": {"scene": scene}} if way == "mcp" else {"action": "render", "scene": scene} if way == "call" else f"./run.sh agent render {scene}"
    if b.foreign: do = f"Look at the picture: the whole world with its {len(data['objects'])} things, its lights and its camera. Beside a picture from the program it came from, check places, colors and light. Change what is off in the scene, then run `next`."
    elif b.changed: do = "Look at the picture. `changed` has all that somebody changed since it left Ashen. Everything else is what it was here. `next` films it."
    else: do = "Nothing was changed since it left Ashen, so this is the same scene."
    return {"step": "2 of 2: ready", "do": do, "look": seen["file"], "ready": True, "next": follow, "scene": scene, "file": str(file), **({} if b.foreign else {"changed": b.changed}), "things": len(data["objects"]), **({"models": sorted(set(b.models.values()))} if b.models else {}), **({"sounds": b.sounds, "hear": "Add them when you render with --clip SECONDS:FILE."} if b.sounds else {}), **({"notes": list(dict.fromkeys(b.notes))[:12]} if b.notes else {}), **({"found": seen["found"]} if seen.get("found") else {})}
