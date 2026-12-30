"""Sculpt anything from plain strokes. A sculpture is a dictionary, so JSON says all of it:

    {"parts": {"skin": {"look": "skin", "color": "#c98f72", "strokes": [
        {"add": "ball", "at": [0, 0, 10], "size": [7, 9, 10]},
        {"cut": "ball", "at": [3, -8, 11], "size": 1.4, "soft": 1, "mirror": true},
        {"crease": 0.2, "on": "front", "path": [[-2, 5], [0, 4.8], [2, 5]], "width": 0.5}]}}}

Lengths are centimetres. x runs to the right of the front view, y away from the viewer and z up.
Strokes work in order, each on what the ones before it left. `on` says which side a stroke is
drawn on, as [across, up], and the engine finds the surface there."""
import ctypes as ct
import shutil
import sys
import tempfile
from functools import cache
from pathlib import Path
import hashlib
import json
import math
import os

import numpy as np

from ashen_core import Material
from .cloth import LIBRARY, _linux_library
from .once import LIES
from .machine import fits, memory
from .schema import Problem
from .sculpt import DETAIL_EYE, INK, LEATHER, Figure, eye_frame, eye_surface, rotate
from .shared import drop, trim
from .threads import Library
from .wire import seen

SHAPES = ("ball", "limb", "block", "loft", "plate", "wrap", "plane", "web", "turned", "rail")
VERBS = {"add": 0, "cut": 1, "keep": 2, "swell": 3, "crease": 3, "rough": 4, "paint": 5, "hollow": 6}
EDGES = {"melt": 0, "bevel": 1, "round": 2, "seam": 3, "bead": 4}         # what runs along the line where a stroke meets what is there
GRAINS = {"smooth": 0, "folds": 1, "fine": 2, "plates": 3}
LOOKS = {"skin": -9., "lip": -9.3, "eye": DETAIL_EYE, "hair": -11., "cloth": -12., "leather": LEATHER, "ink": INK}      # below -8.5 the surface is lit as a living thing


def materials(parts):
    """Small exact numbers local to the sculpture. The same ordered list goes into the names of its kept parts."""
    def words(s):
        if isinstance(s, dict):
            if "made" in s: yield json.dumps(s["made"], sort_keys=True)
            for k, v in s.items():
                if isinstance(v, dict) and k != "made": yield from words(v)
            if isinstance(s.get("strokes"), list):
                for v in s["strokes"]: yield from words(v)
    return {key: i for i, key in enumerate(sorted({key for p in parts.values() for key in words(p)}), 33)}


# Views as the direction the eye looks, the way across and the way up.
VIEWS = {"front": ((0, 1, 0), (1, 0, 0), (0, 0, 1)), "back": ((0, -1, 0), (-1, 0, 0), (0, 0, 1)),
         "right": ((-1, 0, 0), (0, 1, 0), (0, 0, 1)), "left": ((1, 0, 0), (0, -1, 0), (0, 0, 1)),
         "top": ((0, 0, -1), (1, 0, 0), (0, 1, 0)), "bottom": ((0, 0, 1), (1, 0, 0), (0, -1, 0))}
VIEWS = {k: tuple(np.array(v, float) for v in w) for k, w in VIEWS.items()}
STROKE = np.dtype([("mode", "i4"), ("shape", "i4"), ("group", "i4"), ("other", "i4"), ("start", "i4"), ("count", "i4"), ("sharp", "i4"), ("tint", "i4"),
                   ("blend", "f4"), ("amount", "f4"), ("width", "f4"), ("detail", "f4"), ("m", "f4", 12), ("a", "f4", 8), ("look", "f4", 6), ("noise", "f4", 4), ("reach", "f4")])


@cache
def _native():
    if sys.platform == "linux": return Library(_linux_library("sculpting"))
    if not LIBRARY.exists():
        raise RuntimeError("Sculpting needs the Mac renderer. Run ./run.sh setup on an Apple Silicon Mac")
    return ct.CDLL(str(LIBRARY))


def _at(a): return a.ctypes.data_as(ct.c_void_p)


def lookout(full, dims, lo, size, p, n, ways, far):
    """In how many of some directions each place can look out of a box of cells, up to three."""
    full, dims, lo, p, n, ways, far = (np.ascontiguousarray(a, t) for a, t in ((full, "u1"), (dims, "i8"), (lo, "f8"), (p, "f8"), (n, "f8"), (ways, "f8"), (far, "f8"))); clear = np.zeros(len(p), "u1")
    _native().ashen_clay_seen(_at(full), _at(dims), _at(lo), ct.c_double(size), _at(p), _at(n), ct.c_int64(len(p)), _at(ways), len(ways), _at(far), len(far), _at(clear)); return clear


def smooth_line(q, per, closed=False):
    """A round curve through points, with every column carried along."""
    from scipy.interpolate import CubicSpline, PchipInterpolator
    q = np.asarray(q, float)
    if len(q) < 2 or per < 2: return q
    if len(q) == 2: return q[0]+np.linspace(0, 1, per+2)[:, None]*(q[1]-q[0])
    if closed: q = np.vstack((q, q[:1]))
    s = np.r_[0, np.cumsum(np.maximum(np.linalg.norm(np.diff(q[:, :3 if q.shape[1] > 2 else 2], axis=0), axis=1), 1e-6)**.5)]
    line = CubicSpline(s, q, bc_type="periodic" if closed else "natural")
    out = line(np.concatenate([np.linspace(a, b, per, endpoint=False) for a, b in zip(s, s[1:])]+([] if closed else [s[-1:]])))
    if q.shape[1] > 3: out[:, 3:] = np.stack([PchipInterpolator(s, q[:, k])(np.concatenate([np.linspace(a, b, per, endpoint=False) for a, b in zip(s, s[1:])]+([] if closed else [s[-1:]]))) for k in range(3, q.shape[1])], 1)
    return out


def frame(turn):
    if turn is None: return np.eye(3)
    turn = np.asarray(turn, float)
    return turn if turn.ndim == 2 else rotate(*turn).astype(float)


def flip(R):
    """The same frame in a mirror across x."""
    M = np.diag([-1., 1, 1]); return M @ R @ M


def eased(q, r, closed=True, turned=False):
    """An outline with its corners rounded by `r`. Those on the axis of a turned thing stay."""
    q = np.asarray(q, float); n = len(q); out = []
    for i, p in enumerate(q):
        axis = turned and p[0] == 0 and (q[i-1][0] == 0 or q[(i+1) % n][0] == 0)
        if r <= 0 or not closed and i in (0, n-1) or axis: out.append(p); continue
        a, b = q[i-1]-p, q[(i+1) % n]-p; A, B = np.linalg.norm(a), np.linalg.norm(b)
        if min(A, B) < 1e-9: continue
        a, b = a/A, b/B; half = math.acos(np.clip(a @ b, -1, 1))/2
        if half > 1.55 or half < .02: out.append(p); continue
        t = min(r/math.tan(half), .49*A, .49*B); R = t*math.tan(half); mid = p+unit2(a+b)*R/math.sin(half); u, v = p+a*t-mid, p+b*t-mid; turn = math.atan2(u[0]*v[1]-u[1]*v[0], u @ v); k = max(2, math.ceil(abs(turn)/.2))
        out += [mid+np.array([u[0]*math.cos(w)-u[1]*math.sin(w), u[0]*math.sin(w)+u[1]*math.cos(w)]) for w in np.linspace(0, turn, k+1)]
    return np.array(out)


def unit2(v): return v/max(np.linalg.norm(v), 1e-12)


def rail(path, up, closed):
    """The stretches of a rail, cut where each meets the next. Both sides of a cut look the same way across it, halfway between their own, and a stretch turns
    evenly from one cut to the other. So a cross-section runs on unbroken where the way climbs and bends at once."""
    q = np.asarray(path, float); q = q[np.r_[True, np.linalg.norm(np.diff(q, axis=0), axis=1) > 1e-6]]
    if closed and np.linalg.norm(q[0]-q[-1]) < 1e-6: q = q[:-1]
    if len(q) < (3 if closed else 2): raise ValueError("A rail needs a path of two or more places, three when it is closed")
    ends = np.roll(q, -1, 0) if closed else q[1:]; a = q if closed else q[:-1]; l = ends-a; t = l/np.linalg.norm(l, axis=1, keepdims=True); up = unit2(np.asarray(up, float)); turns = (t*np.roll(t, -1, 0)).sum(1)[:None if closed else -1]
    if (turns < -.94).any(): raise ValueError(f"The rail doubles back on itself at place {int(np.argmax(turns < -.94))+2} of its path. Put another place there to go round, or use two rails")
    side = []
    for w in t:
        s = np.cross(w, up)
        if np.linalg.norm(s) < .2: s = np.cross(w, np.cross(side[-1], w)) if side else np.cross(w, [0, 1, 0] if abs(w[1]) < .9 else [1, 0, 0]); s = -s if side and s @ side[-1] < 0 else s
        side.append(unit2(s))
    side = np.array(side); cut = t+np.roll(t, -1, 0); cut /= np.linalg.norm(cut, axis=1, keepdims=True); over = lambda v: v-2*(v*cut).sum(1)[:, None]*cut      # from one side of a cut to the other
    last = side+over(np.roll(side, -1, 0)); weak = np.linalg.norm(last, axis=1) < .2; last[weak] = side[weak]; last /= np.linalg.norm(last, axis=1, keepdims=True); first = np.roll(over(last), 1, 0); before = np.roll(cut, 1, 0)
    if not closed: last[-1], cut[-1], first[0], before[0] = side[-1], t[-1], side[0], t[0]
    ends = np.zeros((len(t), 2)); ends[0, 0] = ends[-1, 1] = not closed
    return np.hstack((a, l, first, last, before, cut, ends))


def repeat(s):
    r = s["repeat"]; r = {"count": r} if isinstance(r, int) else r
    if not isinstance(r, dict) or set(r)-{"count", "step", "turn", "about", "scale", "along", "curve"}: raise ValueError('repeat looks like {"count": 8, "turn": [0, 0, 45]}, with step, turn, about and scale from one copy to the next, or along as a path, with curve to round it')
    n = int(r.get("count", 0)); r = {**r, "turn": [0, 0, r["turn"]]} if isinstance(r.get("turn"), (int, float)) else r
    if n > 1 and not {"step", "turn", "scale", "along"} & set(r): raise ValueError("repeat needs a step, turn, scale or along, or every copy lands on the first")
    if not 1 <= n <= 2000: raise Problem("repeat.count", "repeat takes a count from 1 to 2000")
    return r, n


def copies(s):
    """Each copy stands to the one before it as the second does to the first. So one step makes a row, one turn a ring, both a spiral stair."""
    r, n = repeat(s)
    q = {k: v for k, v in s.items() if k != "repeat"}
    if "along" in r:
        line = np.asarray(r["along"], float); line = smooth_line(line, 24) if r.get("curve") else line; far = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]; shut = np.allclose(line[0], line[-1])
        for u in np.linspace(0, far[-1], n+1)[:-1] if shut else np.linspace(0, far[-1], n) if n > 1 else [0.]:
            at = [np.interp(u, far, line[:, k]) for k in range(3)]; i = min(np.searchsorted(far, u, "right"), len(line)-1); w = unit2(line[i]-line[i-1]); side = np.cross([0, 0, 1], w); side = unit2(side) if np.linalg.norm(side) > 1e-6 else np.array([0., 1, 0]); yield {"strokes": [q], "at": at, "turn": np.column_stack((w, side, np.cross(w, side)))}
        return
    R, k, step, about = frame(r.get("turn")), float(r.get("scale", 1)), np.asarray(r.get("step", (0, 0, 0)), float), np.asarray(r.get("about", (0, 0, 0)), float); A, o, z = np.eye(3), np.zeros(3), 1.
    for _ in range(n): yield {"strokes": [q], "at": o, "turn": A, "scale": z}; o = R @ (k*(o-about))+about+step; A = R @ A; z *= k


def expanded(strokes):
    """Count the strokes and their copied points before opening even the first group."""
    count = points = 0
    for s in strokes:
        copies = repeat(s)[1] if "repeat" in s else 1
        if s.get("mirror"): copies *= 2
        if "strokes" in s:
            n, p = expanded(s["strokes"])
        else:
            n = 1
            p = sum(len(s[k]) for k in ("rows", "path", "outline") if k in s)+sum(map(len, s.get("paths", ())))
        count += copies*max(n, 1)
        points += copies*p
    return count, points


def spread(strokes, path="strokes", separate=False):
    count, points = expanded(strokes)
    if not fits(count*4096+points*256):       # transformed dictionaries, matrices and rows of Python numbers
        raise Problem(path, f"The repeats would make {count:,} strokes with {points:,} points. Reduce the repeat counts or split the sculpture.")
    return opened_groups(strokes, separate)


def opened_groups(strokes, separate):
    """Open up groups. A group is {"strokes": [...]} with its own at, turn, scale and mirror, built flat and set in place."""
    out = []
    for s in strokes:
        if "repeat" in s:
            if "on" in s: raise ValueError("What repeats is given in full points instead of on")
            out += opened_groups(copies(s), separate); continue
        if "strokes" not in s: out.append(s); continue
        group = opened_groups(s["strokes"], separate)
        alone = separate and s.get("alone")
        if alone and not s.keys() & {"at", "turn", "scale", "mirror"}:
            out.append(dict(s, strokes=group)); continue
        for left in ((False, True) if s.get("mirror") else (False,)):
            R, o, k = frame(s.get("turn")), np.asarray(s.get("at", (0, 0, 0)), float), float(s.get("scale", 1)); M = np.diag([-1., 1, 1]) if left else np.eye(3)
            def place(q):
                if "strokes" in q: return dict(q, strokes=[place(v) for v in q["strokes"]], soft=q.get("soft", 0)*k)
                if "on" in q: raise ValueError("Inside a group give points in full instead of on")
                q = dict(q, soft=q.get("soft", 0)*k) if "soft" in q else dict(q); own = frame(q.get("turn"))
                own_way = "rail" in (q.get("add"), q.get("cut"), q.get("keep"), q.get("shape")); round_ = "turned" in (q.get("add"), q.get("cut"), q.get("keep"), q.get("shape")); line = "path" in q or "paths" in q; placed = not line or own_way or "at" in q or "turn" in q      # a line without a place of its own is moved point by point
                point = lambda p: (M @ (np.array(p[:3], float)*k if placed else R @ (np.array(p[:3], float)*k)+o)).tolist()
                if "paths" in q: q["paths"] = [[point(p) for p in l] for l in q["paths"]]
                elif "path" in q: q["path"] = [[*point(p), *([p[3]*k, *p[4:]] if len(p) > 3 else [])] for p in q["path"]]
                if placed: q["at"] = M @ (R @ (np.asarray(q.get("at", (0, 0, 0)), float)*k)+o); q["turn"] = M @ R @ own @ (M if left else np.eye(3))
                for n in ("size", "radius", "width", "thick", "round", "out", "swell", "crease", "rough", "grain", "bend", "hollow"):
                    if n in q and not isinstance(q[n], bool): q[n] = (np.asarray(q[n], float)*k).tolist()
                if "outline" in q: v = np.asarray(q["outline"], float)*k; q["outline"] = v*[-1, 1] if left and not round_ else v
                if "up" in q: q["up"] = M @ np.asarray(q["up"], float)
                if "rows" in q: q["rows"] = [[*(np.array(r[:4])*k), *([(-1 if left else 1)*r[4]*k, *r[5:]] if len(r) > 4 else [])] for r in q["rows"]]
                if "away" in q: q["away"] = M @ R @ np.asarray(q["away"], float); q.pop("turn", None)
                return q
            copy = [place(q) for q in group]
            if alone: out.append(dict(alone=True, strokes=copy, soft=s.get("soft", 0)))
            else: out.extend(copy)
    return out


CUT = hashlib.sha1(Path(__file__).read_bytes()).hexdigest()
KEPT = LIES.with_name(f"ashen-clay-{os.getuid()}")                         # sculpted parts that have not changed are read back from here


def held(name):
    """Where something is kept. Asking for it counts as using it, so what is in use outlives what is not."""
    folder = KEPT/name
    try: os.utime(folder)
    except OSError: pass
    return folder


def keep(folder, arrays):
    """Write arrays whole or not at all, and drop what was used longest ago once they fill a twentieth of the free disk, 2 to 10 gigabytes."""
    new = None
    try:
        KEPT.mkdir(mode=0o700, exist_ok=True); new = Path(tempfile.mkdtemp(dir=KEPT, prefix="new-"))
        for k, a in arrays.items(): np.save(new/f"{k}.npy", a)
        sizes = [{q.name: q.stat().st_size for q in some.iterdir()} if some.exists() else {} for some in (folder, new)]
        if sizes[0] == sizes[1]: return shutil.rmtree(new, ignore_errors=True)      # another run was quicker, and somebody may be reading it
        if sizes[0]: drop(folder)                                       # what is there is broken
        new.rename(folder); trim(KEPT, min(max(shutil.disk_usage(KEPT).free/20, 2e9), 1e10))
    except OSError: new and shutil.rmtree(new, ignore_errors=True)      # the disk is full, or another run was quicker


def read(file):
    """A kept array. It stays in its file until something looks at it, and then all who use it share it."""
    with open(file, "rb") as f:
        shape, turned, kind = getattr(np.lib.format, "read_array_header_%d_%d" % np.lib.format.read_magic(f))(f)
        return np.frombuffer(seen(f.fileno()), kind, math.prod(shape), f.tell()).reshape(shape, order="F" if turned else "C")


def sound(folder, got, of=0):
    """A kept part whose arrays belong together: points, normals, looks and corners, then where cloth lay or which of `of`
    points it took. C and the chip follow them without a look, so one that is damaged goes, to be made again."""
    p, n, s, i, *more = got; m = len(p) if p.ndim else 0; whole = i.ndim == 1 and p.shape == n.shape == (m, 3) and s.shape == (m, 6) and i.shape == (len(i)//3*3,) and i.dtype == "u4" and i.max(initial=0) < m
    for a in more: whole = whole and (a.shape == (m,) and a.dtype.kind in "iu" and 0 <= a.min() and a.max() < of if of else a.shape in ((0, 3), (m, 3)))
    if whole: return got
    drop(folder); raise ValueError("A kept part is damaged")


class Clay:
    """A sculpture ready to be meshed. `parts` is the dictionary described above."""

    def __init__(self, parts, fine=1., materials_=None):
        self.materials = materials(parts) if materials_ is None else materials_
        parts = {n: dict(q) for n, q in parts.items()}
        def alone(name):                                                # a group marked alone becomes a hidden part that is joined on
            for k, s in enumerate(parts[name]["strokes"]):
                if s.get("alone"):
                    own = f"{name}/{k+1}"
                    parts[own] = dict(parts[name], strokes=s["strokes"])
                    parts[name]["strokes"][k] = {"add": "wrap", "of": own, "soft": s.get("soft", 0), "own": True}; alone(own)
        for n in list(parts):
            try: parts[n]["strokes"] = spread(parts[n]["strokes"], f"parts.{n}.strokes", True)
            except (KeyError, TypeError, IndexError) as e: raise ValueError(f"{n}: a group of strokes is missing or misreads {e}") from e
            alone(n)
        for n in list(parts):                                           # where a garment is open and where it is held are shapes of their own
            for verb in ("open", "hold"):
                own = [dict({k: v for k, v in s.items() if k != verb}, add=s[verb]) for s in parts[n]["strokes"] if verb in s]
                if own: parts[f"{n}/{verb}"] = {"strokes": [dict(s, away=(-np.asarray(s["away"], float)).tolist()) if "away" in s else s for s in own]}
            parts[n]["strokes"] = [s for s in parts[n]["strokes"] if "open" not in s and "hold" not in s]
        self.names, self.parts, self.fine = list(parts), parts, fine
        self.rows, self.data, self.size = [], [], 0
        self.boxes = {n: np.array([[1e9]*3, [-1e9]*3]) for n in self.names}; self.bases = {}
        kinds = {}
        def visit(n, path=()):
            if n in path: raise ValueError(f"{n} wraps itself")
            if n in kinds: return
            q = parts[n]
            opened = q["strokes"]
            for s in opened:
                if "of" in s:
                    if s["of"] not in parts: raise ValueError(f"No part called {s['of']}")
                    visit(s["of"], (*path, n))
            try: self.bases[n] = np.r_[self.tint(q.get("color", "#ffffff" if "made" in q else "#b8b0a8")), self.finish(q)].astype("f4")
            except ValueError as e: raise ValueError(f"{n}: {e}") from e
            kinds[n] = {self.bases[n][5]}
            for k, s in enumerate(opened):
                called = s.get("name", f"stroke {k+1}")
                try:
                    self.stroke(n, s)
                    if s.get("own"): kinds[n].update(kinds[s["of"]])
                    elif "look" in s or "made" in s: kinds[n].add(self.rows[-1]["look"][5])
                except (KeyError, TypeError, IndexError) as e: raise ValueError(f"{n}, {called}: {json.dumps(s, default=str)[:160]} is missing or misreads {e}") from e
                except ValueError as e: raise ValueError(f"{n}, {called}: {e}") from e
            if min(kinds[n]) < 0 and max(kinds[n]) >= 32:
                raise ValueError(f"{n}: give what is lit as a living thing a part of its own, apart from made materials")
        for n in self.names: visit(n)
        for n, q in parts.items():
            if "coarse" in q and self.boxes[n][0, 0] <= self.boxes[n][1, 0]: self.grid(n)

    @staticmethod
    def tint(c):
        if isinstance(c, str): return Material(c).linear_rgb()
        if (a := np.asarray(c, float)).shape != (3,) or not np.isfinite(a).all(): raise ValueError(f"A color is #rrggbb or three numbers, not {c}")
        return a

    def finish(self, q):
        look = q.get("look", "matte")
        if "made" in q:
            if "look" in q: raise ValueError("Give look or made, not both")
            return [q.get("roughness", .55), q.get("metalness", 0.), self.materials[json.dumps(q["made"], sort_keys=True)]]
        if look in LOOKS: return [0, 0, LOOKS[look]]
        return [q.get("roughness", {"matte": .75, "metal": .3, "gloss": .2}.get(look, .6)), q.get("metalness", float(look == "metal")), q.get("grain", 0.) if q.get("grain", 0.) < 32 else 1.]       # from 32 on it is a material

    def dress(self, part, s, color=None):
        """What a stroke puts on: its own colour and finish, and those of its part where it has none."""
        own = "look" in s or "made" in s; base = self.bases[part]
        return [*(self.tint(color) if color is not None else (1, 1, 1) if "made" in s else base[:3]), *(self.finish(s) if own else base[3:])]

    # ---- one stroke ---------------------------------------------------------------------
    def stroke(self, part, s):
        verb = next((v for v in VERBS if v in s), None)
        if verb is None: raise ValueError("Start a stroke with one of "+", ".join(VERBS))
        if verb == "hollow":
            if not float(s[verb]) > 0: raise ValueError("hollow takes how thick the wall is, such as 0.3")
            row = np.zeros((), STROKE); row["mode"], row["shape"], row["group"], row["other"] = 6, SHAPES.index("plane"), self.names.index(part), -1; row["m"] = np.eye(3, 4).ravel(); row["amount"], row["detail"] = float(s[verb]), float(s[verb])/1.6/self.fine
            if {"color", "look", "made"} & set(s): row["tint"] = 1; row["look"] = self.dress(part, s, s.get("color"))
            self.rows.append(row); return
        if "made" in s and verb in ("swell", "crease", "rough"): raise ValueError(f"{verb} moves the surface and leaves what it is made of. Paint the material on with a stroke of its own")
        mirror = s.get("mirror", False); R, at = frame(s.get("turn")), np.asarray(s.get("at", (0, 0, 0)), float); mode = VERBS[verb]
        shape = s[verb] if mode < 3 else s.get("shape") or ("limb" if "path" in s else "plate" if "outline" in s else "web" if "paths" in s else "wrap" if "of" in s else "ball" if "size" in s or "at" in s else "ball")
        if shape not in SHAPES: raise ValueError(f"No shape called {shape}. Shapes: "+", ".join(SHAPES))
        row = np.zeros((), STROKE); row["mode"], row["shape"], row["group"], row["other"] = mode, SHAPES.index(shape), self.names.index(part), -1
        soft = float(s.get("soft", 0 if mode else 0)); a = np.zeros(8); data = np.zeros((0, 1)); view = VIEWS[s["on"]] if "on" in s else None
        around = None
        if shape == "limb":
            path = [list(p) for p in s["path"]]; r = s.get("radius", 0. if mode >= 3 else None)
            if view:                                                    # across, up and maybe a radius and a strength
                q = np.array([(*p, *([r or 0., 1.][len(p)-2:])) for p in path], float); per = s.get("per", 6 if len(q) < 24 else 2)
                q = smooth_line(np.column_stack((q[:, :2], np.zeros(len(q)), q[:, 2:])), per if s.get("round", True) else 1); hit = self.snap(part, view, q[:, :2]); q[:, :3] = hit; R, at = np.eye(3), np.zeros(3)
            else:
                q = np.array([(*p, *([r, 1.][len(p)-3:])) for p in path], float); long = np.linalg.norm(np.diff(q[:, :3], axis=0), axis=1).sum()     # enough stretches that none of them shows
                per = int(np.clip(long/max(np.median(q[:, 3])*.6, long/60, 1e-6)/max(1, len(q)-1), 3, 8)); q = smooth_line(q, s.get("per", per) if s.get("round", True) else 1)
            if mode >= 3 and s.get("fade", True) and len(q) > 4 and all(len(p) < (4 if view else 5) for p in path):
                u = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q[:, :3], axis=0), axis=1))]; u = np.clip(np.minimum(u, u[-1]-u)/(.3*u[-1]), 0, 1); q[:, 4] *= u*(2-u)
            flat = np.broadcast_to(np.asarray(s.get("flat", 1), float), 3); a[:3], a[3], a[4] = flat, np.ptp(flat) == 0, s.get("round", True); q[:, :3] /= flat; data = q
            if a[3]: q[:, 3] /= flat[0]
            least = q[:, 3].min()*flat.min(); reach = (np.abs(q[:, :3])+q[:, 3:4])*flat; around = np.array([((q[:, :3]-q[:, 3:4])*flat).min(0), ((q[:, :3]+q[:, 3:4])*flat).max(0)])
        elif shape == "ball":
            if view: at = self.snap(part, view, [at[:2] if len(at) == 2 else at[[0, 2]]])[0]
            a[:3] = np.broadcast_to(np.asarray(s.get("size", 0 if mode >= 3 else None), float), 3); a[:3] = np.maximum(a[:3], 1e-4); least = a[:3].min(); around = np.array([-a[:3], a[:3]])
        elif shape == "block":
            a[:3] = np.broadcast_to(np.asarray(s["size"], float), 3); a[3] = min(s.get("round", .12*a[:3].min()), a[:3].min()); a[6] = max(a[3], .3*a[:3].min()); least = a[6] if mode > 2 else max(a[6], 1.2*a[:3].min()); around = np.array([-a[:3], a[:3]])
        elif shape == "loft":
            from scipy.interpolate import PchipInterpolator
            from scipy.ndimage import gaussian_filter1d
            t = np.array([[*r, *([0., s.get("square", 2.)][len(r)-4:])] for r in s["rows"]], float); t = t[np.argsort(t[:, 0])]; n = int(s.get("per", 160))
            if n < 2 or not np.isfinite(t).all() or not np.float32(t[0, 0]) < np.float32(t[-1, 0]): raise ValueError("A loft needs rows at two or more heights, and per from 2")
            z = np.linspace(t[0, 0], t[-1, 0], n)
            data = PchipInterpolator(t[:, 0], t[:, 1:])(z); data = gaussian_filter1d(data, s.get("smooth", 2.5), axis=0, mode="nearest") if s.get("smooth", 2.5) else data
            data[:, 0] = np.maximum(data[:, 0], .01); data[:, 2] = np.maximum(data[:, 2], data[:, 1]+.02); data[:, 4] = np.clip(data[:, 4], 1.2, 12)
            a[:3] = z[0], z[-1], s.get("round", 0.); least = .5*min(t[:, 1].max(), (t[:, 3]-t[:, 2]).max()/2)
            around = np.array([[(data[:, 3]-data[:, 0]).min(), data[:, 1].min(), z[0]], [(data[:, 3]+data[:, 0]).max(), data[:, 2].max(), z[-1]]])
        elif shape == "plate":
            q = np.asarray(s["outline"], float); q = smooth_line(q, s.get("per", 5 if len(q) < 40 else 1), True) if s.get("smooth", True) else q; thick = s.get("thick", None)
            if view:
                mid = (q.min(0)+q.max(0))/2; hit = self.snap(part, view, q); look, across, up = view; deep = hit @ look; thick = thick or float(np.ptp(deep)+.5*np.ptp(q, axis=0).max()); at = across*mid[0]+up*mid[1]+look*(deep.min()+deep.max())/2
                R = np.column_stack((across, up, np.cross(across, up))); q = q-mid
            thick = .2 if thick is None else thick; a[:3] = thick/2, min(s.get("round", thick/2*.9 if mode < 3 and not view else 0), thick/2), 1/s["bend"] if s.get("bend") else 0; data = q; least = max(a[1], .3*thick) if mode < 3 else 1e9
            lo, hi = np.r_[q.min(0), -thick/2], np.r_[q.max(0), thick/2]
            if a[2]:                                                    # round an axis `bend` away. It opens on the far side from its middle
                far = abs(s["bend"]); w = np.linspace(lo[0], hi[0], 65)/far; a[3] = (w[0]+w[-1])/2; r = np.array([[max(far-thick/2, 0)], [far+thick/2]]); x, z = r*np.sin(w), (far-r*np.cos(w))*np.sign(a[2]); lo[[0, 2]], hi[[0, 2]] = (x.min(), z.min()), (x.max(), z.max())
            around = np.array([lo, hi])
        elif shape == "web":                                            # a skin over two or more lines, hollowed between them by sag
            lines = []; n, between = 16, 6
            for line in s["paths"]: q = smooth_line(np.asarray([w[:3] for w in line], float), 8); u = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]; lines.append(np.column_stack([np.interp(np.linspace(0, u[-1], 80), u, q[:, k]) for k in range(3)]))
            if len(lines) < 2: raise ValueError("A web needs two or more paths to stretch between")
            rows, sag = [], float(s.get("sag", 0)); u = np.linspace(0, 79, n)
            for j, (A, B) in enumerate(zip(lines, lines[1:])):
                for f in np.arange(between+(j == len(lines)-2))/between: v = u*(1-sag*4*f*(1-f)); lo = np.minimum(v.astype(int), 78); g = (v-lo)[:, None]; w = A*(1-f)+B*f; rows.append(w[lo]*(1-g)+w[lo+1]*g)
            net = np.array(rows); far = np.zeros(net.shape[:2]); c = net[:-1, :-1]; far[:-1, :-1] = np.max([np.linalg.norm(net[a:a+len(c), b:b+n-1]-c, axis=2) for a, b in ((0, 1), (1, 0), (1, 1))], axis=0)
            thick = float(s.get("thick", .2)); a[:2] = thick/2, n; least = thick*1.8; data = np.column_stack((net.reshape(-1, 3), far.ravel())); around = np.array([data[:, :3].min(0)-thick/2, data[:, :3].max(0)+thick/2])
        elif shape in ("turned", "rail"):                              # a drawing turned round z, or run along a path
            thick = float(s.get("thick", 0)); ease = float(s.get("round", 0)); q = np.asarray(s["outline"], float)
            if not thick and q.ndim == 2 and len(q) and np.array_equal(q[0], q[-1]): q = q[:-1]
            if q.ndim != 2 or q.shape[1] != 2 or len(q) < (2 if thick else 3): raise ValueError("outline is a list of [across, up] places, three or more, or two or more with thick for an open line")
            if shape == "turned" and q[:, 0].min() < 0: raise ValueError("The first number of each place of a turned outline is how far it is from the middle, so 0 or more")
            q = smooth_line(q, s.get("per", 24), not thick) if s.get("smooth") else eased(q, ease, not thick, shape == "turned"); q = np.asarray(q)[:, :2]
            if shape == "turned": q[:, 0] = np.maximum(q[:, 0], 0)
            size = np.ptp(q, axis=0); least = thick or max(ease, .2*size.min()); a[0], a[6] = thick/2, min(x for x in (ease, thick/2, 1e9) if x > 0); wide = np.abs(q).max(0)+thick/2
            if shape == "turned": data = q; around = np.array([[-wide[0], -wide[0], q[:, 1].min()-thick/2], [wide[0], wide[0], q[:, 1].max()+thick/2]])
            else:
                line = np.asarray([p[:3] for p in s["path"]], float); shut = bool(s.get("closed")); line = smooth_line(line, s.get("per", 24), shut)[:, :3] if s.get("curve") else line
                rows = rail(line, s.get("up", (0, 0, 1)), shut); far = float(np.linalg.norm(q, axis=1).max()+thick/2); t = rows[:, 3:6]/np.linalg.norm(rows[:, 3:6], axis=1, keepdims=True); far /= max(np.abs((rows[:, 12:18].reshape(-1, 2, 3)*t[:, None]).sum(2)).min(), .1); a[1], a[2] = len(q), far; data = np.r_[rows.ravel(), q.ravel()]; count = len(rows); ends = []
                for at_, over, cut in ((rows[:, :3], rows[:, 6:9], rows[:, 12:15]), (rows[:, :3]+rows[:, 3:6], rows[:, 9:12], rows[:, 15:18])):      # the cross-section where each stretch is cut
                    flat = q[:, 0, None, None]*over+q[:, 1, None, None]*np.cross(over, t); ends.append((at_+flat-((flat*cut).sum(2)/(t*cut).sum(1))[..., None]*t).reshape(-1, 3))
                turning = (rows[:, 6:9]*rows[:, 9:12]).sum(1) < .9999; ends += [q_[turning]+k for q_ in (rows[:, :3], rows[:, :3]+rows[:, 3:6]) for k in (-far, far)]; ends = np.concatenate(ends); edge = thick/2/max(float((t*rows[:, 12:15]).sum(1).min()), .1); around = np.array([ends.min(0)-edge, ends.max(0)+edge])
        elif shape == "wrap":
            row["other"] = self.names.index(s["of"]); a[0] = s.get("out", 0.); least = max(abs(a[0]), .5); around = None
        else:                                                           # a flat cut: everything below it stays with keep and goes with cut
            least = 1e9
            if "away" in s:                                             # the way its open side faces
                w = np.asarray(s["away"], float)
                if w.shape != (3,) or not w.any(): raise ValueError("away is the way the open side faces, such as [0, 0, 1]")
                w = w/np.linalg.norm(w); u = np.cross(w, [0, 0, 1] if abs(w[2]) < .9 else [1, 0, 0]); u /= np.linalg.norm(u); R = np.column_stack((u, np.cross(w, u), w))
        width = float(s.get("width", soft or 1.)); amount = float(s[verb]) if verb in ("swell", "crease", "rough") else float(s.get("strength", 1))
        if verb == "crease": amount = -amount
        if mode == 4:
            g = np.broadcast_to(np.asarray(s.get("grain", 1.), float), 3); row["noise"] = [*g, GRAINS[s.get("kind", "smooth")]]; a[7] = s.get("seed", 0)*17.3; least = g.min()*(.5 if s.get("kind") == "plates" else 1.2)
            if "width" not in s and shape == "ball" and "size" not in s: a[:3], width = 1e4, 1.
        if mode in (3, 5): least = min(least if mode == 3 and least > 0 and shape != "plate" else 1e9, width*(.55 if verb == "crease" else 1.) if mode == 3 else width*3)
        fine = s.get("fine", 1.); per = 4. if mode < 3 else 3.5
        if shape in ("block", "turned", "rail"): a[6] /= 4*fine*self.fine       # the cell where it bends. What is flat needs none so small
        row["detail"] = max(least/per/fine/self.fine, 0); row["blend"], row["amount"], row["width"], row["sharp"] = soft, amount, max(width, 1e-4), verb == "crease" and s.get("sharp", True)
        if mode < 2 and soft: row["detail"] = min(row["detail"], max(soft, .05)/2.2/fine/self.fine)
        if "edge" in s:
            if mode > 2: raise ValueError("edge goes with add, cut or keep")
            if s["edge"] not in EDGES: raise ValueError(f"No edge called {s['edge']}. Edges: "+", ".join(EDGES))
            if not soft > 0: raise ValueError("Give soft with edge. It is how wide the edge is in cm")
            row["noise"][0] = EDGES[s["edge"]]; row["detail"] = min(row["detail"], soft/2.5/fine/self.fine)
        if {"color", "look", "made"} & set(s) or mode == 5:
            row["tint"] = 1 if "look" in s or "made" in s else 3; row["look"] = self.dress(part, s, s.get("color", s["paint"] if mode == 5 and isinstance(s["paint"], str) else None))
        if s.get("own"): row["tint"] = 2; row["look"] = self.bases[part]
        row["start"], row["count"] = self.size, count if shape == "rail" else len(data)
        if mode == 2 and mirror:                                        # two sides that never meet would leave nothing between them, so what is in either one stays
            if shape == "plane": row["sharp"] = np.hypot(*R[1:, 2]) < 1e-6 and at[0]*R[0, 2] <= 0
            elif around is not None: half = (around[1]-around[0])/2*R[0]; row["sharp"] = abs((around[0]+around[1])/2 @ R[0]+at[0]) >= (np.linalg.norm(half) if shape == "ball" else np.abs(half).sum())
            mirror = not row["sharp"]
        for left in ((False, True) if mirror else (False,)):
            w = row.copy(); Q, o = (flip(R), at*[-1, 1, 1]) if left else (R, at); b = around; d = np.asarray(data, "f4")
            if left: d = d.copy(); w["start"] = self.size;
            if left and shape in ("limb", "plate", "web"): d[:, 0] *= -1; b = np.array([[-around[1, 0], *around[0, 1:]], [-around[0, 0], *around[1, 1:]]])
            if left and shape == "rail": d = d.reshape(-1); d[[20*i+j for i in range(count) for j in (0, 3, 6, 9, 12, 15)]] *= -1; d[20*count+1::2] *= -1; b = np.array([[-around[1, 0], *around[0, 1:]], [-around[0, 0], *around[1, 1:]]])
            if left and shape == "loft": d[:, 3] *= -1; b = np.array([[-around[1, 0], *around[0, 1:]], [-around[0, 0], *around[1, 1:]]])
            w["m"] = np.column_stack((Q.T, -Q.T @ o)).ravel(); w["a"] = a
            if left and shape == "plate": w["a"][3] *= -1
            self.rows.append(w); self.data.append(d.ravel()); self.size += d.size
            if mode == 0:
                box = self.boxes[part]
                if shape == "wrap": c = self.boxes[s["of"]]; more = a[0]+self.proud(s["of"]); lo, hi = c[0]-more, c[1]+more
                elif shape == "plane": continue
                else: c = np.array([[b[i][0], b[j][1], b[k][2]] for i in (0, 1) for j in (0, 1) for k in (0, 1)]) @ Q.T+o; lo, hi = c.min(0), c.max(0)
                box[0], box[1] = np.minimum(box[0], lo-soft*.3), np.maximum(box[1], hi+soft*.3)
            if mode in (3, 4) and amount > 0 or mode == 4: self.boxes[part] += [[-abs(amount)]*3, [abs(amount)]*3]

    # ---- asking the engine --------------------------------------------------------------
    def packed(self):
        rows = np.array(self.rows, STROKE) if self.rows else np.zeros(0, STROKE); data = np.concatenate(self.data).astype("f4") if self.data else np.zeros(1, "f4")
        return rows, np.r_[data, np.zeros(4, "f4")].astype("f4")

    def distance(self, part, p, reach=0.):
        """How far points are from a part, less than nothing inside. Far quicker for many points with a reach, beyond which only `far` is known."""
        rows, data = self.packed(); p = np.ascontiguousarray(np.asarray(p).reshape(-1, 3), "f4"); d = np.empty(len(p), "f4")
        _native().ashen_clay_field(_at(rows), len(rows), _at(data), len(self.names), self.names.index(part), _at(p), ct.c_int64(len(p)), ct.c_float(reach), _at(d)); return d

    def snap(self, part, view, q):
        """Where points drawn on a view meet the part as it is so far. A point beside it takes the nearest depth."""
        look, across, up = view; q = np.asarray(q, float); box = self.boxes[part]
        if box[0, 0] > box[1, 0]: raise ValueError("There is nothing to draw on yet. Add a shape first")
        c = np.array([[box[i][0], box[j][1], box[k][2]] for i in (0, 1) for j in (0, 1) for k in (0, 1)]) @ look; near, far = c.min()-1, c.max()+1
        p = np.outer(q[:, 0], across)+np.outer(q[:, 1], up)+look*near; t = np.zeros(len(q)); best, where = np.full(len(q), 1e9), np.zeros(len(q)); on = np.arange(len(q))
        for _ in range(140):
            d = self.distance(part, p[on]+look*t[on, None]); closer = d < best[on]; k = on[closer]; best[k], where[k] = d[closer], t[k]
            go = (d > 1e-3) & (t[on] < far-near); on = on[go]            # who has arrived is not asked again
            if not len(on): break
            t[on] += np.maximum(d[go]*.7, .004)
        return p+look*where[:, None]

    def proud(self, part):
        """How far beads along its edges can stand out of the shapes they join."""
        k = self.names.index(part); return max((float(r["blend"]) for r in self.rows if r["group"] == k and r["mode"] < 3 and r["noise"][0] > 2), default=0.)

    def grid(self, part, coarse=None, finest=None):
        """The box a part is meshed in, and its largest and smallest cells."""
        lo, hi = self.boxes[part]
        if lo[0] > hi[0]: raise ValueError(f"{part} has no shape to show. Start it with an add")
        size = float((hi-lo).max()); proud = self.proud(part); coarse = coarse or min(size/36, float(self.parts[part].get("coarse", 1e9))); layer = [abs(s.get("out", 0)) for s in self.parts[part]["strokes"] if s.get("add") == "wrap" and not s.get("own")]     # a layer hides what is finer than itself
        finest = finest or max(size/1800, float(self.parts[part].get("finest", min(layer) if layer else 0)))/self.fine; lo, hi = lo-proud-coarse*np.array([2.0317, 2.0523, 2.0741]), hi+proud+coarse*2      # never a face right on the lattice, where neither side would have it
        # It begins with blocks of 8 cells a side. Each holds a list of all strokes, twice while they are sorted out.
        need = np.ceil((hi-lo)/(8*coarse)).prod()*2*(80+40*len(self.names)+12*len(self.rows)); room = memory()[1]/2
        if need > room: more = coarse*1.1*(need/room)**(1/3); unit = 10.**(math.floor(math.log10(more))-1); raise ValueError(f"{part} is {size:.3g} cm large, and cells of {coarse:g} cm would fill the memory. Set its coarse to {math.ceil(more/unit)*unit:.3g} or more, or make it smaller")
        return np.r_[lo, hi].astype("f4"), np.array([coarse, finest], "f4")

    def edged(self, part):
        """Whether anything in a part has edges to keep."""
        return any(r["group"] == self.names.index(part) and (r["mode"] == 6 or r["mode"] < 3 and (r["noise"][0] > 0 or r["shape"] > 7)) for r in self.rows)

    def raw(self, part, coarse=None, finest=None):
        """Vertices in centimetres, normals, looks and corners."""
        rows, data = self.packed(); box, cells = self.grid(part, coarse, finest); n = np.array([min(memory()[0]*.4/30000, 4e5), 0], "i8"); L = _native()      # a block takes 30 kB until all is done, and 400 000 are 25 million points
        kept = held(hashlib.sha1((self.key()+part+repr((box.tolist(), cells.tolist(), Path(L._name).stat().st_mtime_ns))).encode()).hexdigest()[:20])
        try: return sound(kept, tuple(np.load(kept/f"{k}.npy") for k in "pqsi"))
        except (OSError, ValueError, EOFError): pass
        L.ashen_clay(_at(rows), len(rows), _at(data), len(self.names), self.names.index(part), _at(self.bases[part]), _at(box), _at(cells), _at(n))
        if n[0] < 0: raise ValueError(f"{part} is {float((self.boxes[part][1]-self.boxes[part][0]).max()):.3g} cm large with walls or details so fine that it would take tens of millions of points. Make them thicker, or give the part a larger finest than {cells[1]:.2g}")
        if n[0] == 0: raise ValueError(f"{part} came out empty. A cut or keep takes all of it away")
        p, q, s, i = np.empty((n[0], 3), "f4"), np.empty((n[0], 3), "f4"), np.empty((n[0], 6), "f4"), np.empty(n[1], "u4")
        L.ashen_clay_take(_at(p), _at(q), _at(s), _at(i)); keep(kept, dict(p=p, q=q, s=s, i=i)); return p, q, s, i

    def worn(self, part, over, *, weave=.62, slack=1.03, stiff=1., grip=.35, gap=.18, seconds=1.1, steps=2000):
        """A garment as it hangs on the parts it is worn over. The part's shape is how it is cut, and `open` strokes
        are where it ends. More slack makes more folds. Returns what raw does, with the cut's own places for the weave."""
        d = lambda q, p, r=0.: self.distance(q, p, r); p, _, s, i = self.raw(part, weave, weave); t = i.reshape(-1, 3).astype("i8")
        if f"{part}/open" in self.names:
            far = d(f"{part}/open", p, 3.); t = t[far[t].mean(1) > 0]
            for _ in range(3): t = t[np.isin(t, np.flatnonzero(np.bincount(t.ravel(), minlength=len(p)) > 1)).all(1)]
            k = joined(t, len(p)); size = np.bincount(k[t[:, 0]]); t = t[size[k[t[:, 0]]] > .02*len(t)]      # scraps fall away
            if not len(t): raise ValueError(f"{part} is open everywhere. Make its open strokes smaller")
            used, t = np.unique(t, return_inverse=True); t = t.reshape(-1, 3); p, s = p[used], s[used]; rim = edge_loops(t)
            for _ in range(4):                                           # bring the edge onto the line of the cut and even it out
                for r in rim:
                    q = p[r]; e = .05; D = d(f"{part}/open", (q[:, None]+np.vstack((np.zeros(3), np.eye(3)*e))).reshape(-1, 3)).reshape(-1, 4); g = (D[:, 1:]-D[:, :1])/e
                    p[r] = q-(g*(D[:, :1]/np.maximum((g*g).sum(1, keepdims=True), .2))).astype("f4"); p[r] = .5*p[r]+.25*(np.roll(p[r], 1, 0)+np.roll(p[r], -1, 0))
        cut = p.copy(); hold = np.ones(len(p), "f4")
        if f"{part}/hold" in self.names: hold[d(f"{part}/hold", p, 1.) < 0] = 0
        e = np.sort(np.concatenate((t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]])), 1); third = np.concatenate((t[:, 2], t[:, 0], t[:, 1])); o = np.lexsort((e[:, 1], e[:, 0])); e, third = e[o], third[o]; twin = np.flatnonzero((e[1:] == e[:-1]).all(1))
        first = np.r_[True, (e[1:] != e[:-1]).any(1)]; bend = np.column_stack((third[twin], third[twin+1])); link = np.ascontiguousarray(np.vstack((e[first], bend)), "u4")
        rest = (np.linalg.norm(p[link[:, 0]]-p[link[:, 1]], axis=1)*slack).astype("f4"); give = np.r_[np.full(first.sum(), 2e-8), np.full(len(bend), 1.6e-5/stiff)].astype("f4")
        cell = .6; lo = p.min(0)-4; dims = np.ceil((p.max(0)+4-lo)/cell).astype("i4")+1; lo[2] -= 6; dims[2] += 10; z, y, x = np.meshgrid(*(np.arange(k, dtype="f4") for k in dims[::-1]), indexing="ij"); at = np.stack((x, y, z), -1).reshape(-1, 3)*cell+lo
        grid = np.minimum.reduce([d(q, at, 3.) for q in ([over] if isinstance(over, str) else over)]); inside = grid < 0; grid = np.minimum(grid, at[:, 2]-(at[inside, 2]+grid[inside]).min() if inside.any() else 1e9).astype("f4")          # and the floor they stand on
        p = np.ascontiguousarray(p, "f4"); lo = lo.astype("f4")
        _native().ashen_clay_wear(_at(p), ct.c_int64(len(p)), _at(link), _at(rest), _at(give), ct.c_int64(len(link)), _at(hold), _at(grid), _at(dims), _at(lo), *(ct.c_float(k) for k in (cell, gap, grip, seconds)), int(steps))
        if not np.isfinite(p).all(): raise ValueError(f"{part} came apart. Use less slack or a coarser weave")
        look = np.column_stack((s, cut)); rim = edge_loops(t)
        for _ in range(2): p, look, t = subdivide(p, look, t)
        rims = [edge for edge in edge_loops(t) if len(edge) > 12]; n = normals(p, t); P, N, S, T = [p], [n], [look], [t]; size = len(p)
        for r in rims:                                                   # a turned and stitched edge
            q = p[r]; along = np.roll(q, -1, 0)-np.roll(q, 1, 0); along /= np.maximum(np.linalg.norm(along, axis=1, keepdims=True), 1e-9); out = n[r]; side = np.cross(along, out); k = np.linspace(0, 2*np.pi, 9)[:-1]
            ring = out[:, None]*np.cos(k)[None, :, None]+side[:, None]*np.sin(k)[None, :, None]; P.append((q[:, None]+ring*.13).reshape(-1, 3)); N.append(ring.reshape(-1, 3)); S.append(np.repeat(look[r], 8, 0)); a = np.arange(len(r)*8).reshape(-1, 8)+size; b = np.roll(a, -1, 0); c = np.roll(a, -1, 1); d_ = np.roll(b, -1, 1)
            T.append(np.stack((a, b, c, c, b, d_), -1).reshape(-1, 3)); size += len(r)*8
        look = np.concatenate(S); return np.concatenate(P).astype("f4"), np.concatenate(N).astype("f4"), look[:, :6].astype("f4"), np.concatenate(T).ravel().astype("u4"), look[:, 6:].astype("f4")

    def key(self):
        rows, data = self.packed(); return hashlib.sha1(rows.tobytes()+data.tobytes()+repr((self.names, self.fine, [b.tobytes() for b in self.bases.values()])).encode()).hexdigest()[:16]


def joined(t, n):
    """The number of the piece that each of n points belongs to."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    return connected_components(coo_matrix((np.ones(2*len(t)), (np.r_[t[:, 0], t[:, 1]], np.r_[t[:, 1], t[:, 2]])), (n, n)), directed=False)[1]


def pieces(raw):
    """The points of each separate piece of a part, largest first."""
    p, t = raw[0], raw[3].reshape(-1, 3); k = joined(t, len(p))
    return sorted((p[k == j] for j in np.unique(k[t.ravel()])), key=len, reverse=True)


def creased(raw, least=32.):
    """A point on a sharp edge once for each side of it, as light falls on each side by itself."""
    p, n, s, i = raw; t = i.reshape(-1, 3).astype("i8"); c = np.cross(p[t[:, 1]]-p[t[:, 0]], p[t[:, 2]]-p[t[:, 0]]).astype(float); area = np.linalg.norm(c, axis=1); way = c/np.maximum(area, 1e-12)[:, None]; N = len(p)
    off = ((way[:, None]*n[t]).sum(2) < math.cos(math.radians(least/2))) & (area > 1e-9)[:, None]; hard = np.zeros(N, bool); hard[t[off]] = True; on = np.flatnonzero(hard[t].any(1))
    if not len(on): return raw
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    T, w = t[on], way[on]; m = len(T); a, b = np.concatenate((T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]])).T; ca, cb = (np.concatenate([np.arange(m)*3+k for k in q]) for q in ((0, 1, 2), (1, 2, 0)))
    low = np.minimum(a, b)*N+np.maximum(a, b); order = np.argsort(low, kind="stable"); j = np.flatnonzero(low[order[1:]] == low[order[:-1]]); x, y = order[j], order[j+1]; flat = (w[x % m]*w[y % m]).sum(1) > math.cos(math.radians(least)); x, y = x[flat], y[flat]
    at = lambda e, first: np.where((a[e] < b[e]) == first, ca[e], cb[e])                       # the corner of a triangle at one end of an edge
    one = np.r_[at(x, True), at(x, False)]; two = np.r_[at(y, True), at(y, False)]; group = connected_components(coo_matrix((np.ones(len(one)), (one, two)), (3*m, 3*m)), directed=False)[1]
    v = T.ravel(); use = hard[v]; first, own = np.unique(group[use], return_index=True); where = v[use][own]; k = np.searchsorted(first, group[use]); many = np.bincount(where, minlength=N); split = many[where] > 1      # the fans round each point
    g = np.stack([np.bincount(k, (w*area[on, None]).repeat(3, 0)[use][:, d], len(first)) for d in range(3)], 1); g /= np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-12)
    keep = np.zeros(len(first), bool); keep[np.unique(where, return_index=True)[1]] = True; new = np.where(keep, where, 0); more = split & ~keep; new[more] = N+np.arange(more.sum()); n = np.vstack((n, g[more].astype("f4"))); n[where[split & keep]] = g[split & keep]
    q = v.copy(); q[use] = new[k]; t = t.copy(); t[on] = q.reshape(-1, 3); return np.vstack((p, p[where[more]])), n, np.vstack((s, s[where[more]])), t.astype("u4").ravel()


def edge_loops(t):
    """The open edges of a mesh, each as a ring of vertices."""
    e = np.concatenate((t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]])); n = int(t.max())+1; there, back = (np.sort(q) for q in (e[:, 0]*n+e[:, 1], e[:, 1]*n+e[:, 0]))
    q = np.sort(np.concatenate((2*there, 2*back+1)), kind="stable"); q = q[np.r_[True, q[1:] != q[:-1]]]; k = q >> 1; alone = k[(q & 1 == 0) & np.r_[k[1:] != k[:-1], True]]      # each way an edge is gone, and each way back that is there. A way without one lies on the rim
    rim = np.zeros(n, bool); rim[alone//n] = True; some = e[rim[e[:, 0]]]; after = dict(some[np.isin(some[:, 0]*n+some[:, 1], alone)].tolist()); out = []
    while after:
        a, b = after.popitem(); ring = [a]
        while b != a and b in after: ring.append(b); b = after.pop(b)
        if b == a: out.append(np.array(ring))
    return out


def carried(take, bone, offset, out, spin, at):
    p, n = np.empty((len(take), 3)), np.empty((len(take), 3), "f4")
    _native().ashen_stitches(len(take), *map(_at, (take, bone, offset, out, spin, at, p, n)))
    return p, n


def pose_normals(p, t):
    p, t = np.ascontiguousarray(p, "f8"), np.ascontiguousarray(t, "i4")
    if p.shape != (len(p), 3) or t.shape != (len(t), 3) or t.min(initial=0) < 0 or t.max(initial=-1) >= len(p):
        raise ValueError("Give three coordinates per point and three point indices per triangle")
    n = np.zeros_like(p)
    _native().ashen_pose_normals(len(p), _at(p), len(t), _at(t), _at(n))
    return n


def normals(p, t):
    c = np.cross(p[t[:, 1]]-p[t[:, 0]], p[t[:, 2]]-p[t[:, 0]]); n = np.stack([np.bincount(t.ravel(), np.repeat(c[:, k], 3), len(p)) for k in range(3)], 1); return n/np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def subdivide(p, s, t):
    """One smooth step: every triangle becomes four and the surface rounds itself."""
    n = len(p); e = np.concatenate((t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]])); far = np.concatenate((t[:, 2], t[:, 0], t[:, 1])); u, first, k, count = np.unique(np.sort(e, 1) @ [n, 1], return_index=True, return_inverse=True, return_counts=True)
    a, b = u//n, u % n; tips = np.stack([np.bincount(k, p[far, c], len(u)) for c in range(3)], 1); rim = count == 1; mid = np.where(rim[:, None], (p[a]+p[b])/2, .375*(p[a]+p[b])+.25*tips/count[:, None])
    around = np.stack([np.bincount(np.r_[a, b], np.r_[p[b, c], p[a, c]], n) for c in range(3)], 1); many = np.bincount(np.r_[a, b], minlength=n)[:, None]; w = .625/np.maximum(many, 1); new = p*(1-many*w)+around*w
    ends = np.r_[a[rim], b[rim]]; other = np.r_[b[rim], a[rim]]; on = np.bincount(ends, minlength=n) > 0; line = np.stack([np.bincount(ends, p[other, c], n) for c in range(3)], 1); new[on] = .75*p[on]+.125*line[on]
    m = k.reshape(3, -1).T+n; half = (s[a]+s[b])/2; apart = (s[a, 5] != s[b, 5]) & (np.maximum(s[a, 5], s[b, 5]) >= 32); half[apart, :6] = s[a[apart], :6]      # between two materials there is no third
    return np.vstack((new, mid)).astype("f4"), np.vstack((s, half)), np.concatenate((np.stack((t[:, 0], m[:, 0], m[:, 2]), 1), np.stack((t[:, 1], m[:, 1], m[:, 0]), 1), np.stack((t[:, 2], m[:, 2], m[:, 1]), 1), m))


def told(pores=.35, lines=.25, *, oil=1., size=1., freckles=0., age=0., seed=0, roofed=False):
    """What skin is like, in the two numbers each of its points can spare. How open its pores are and how lined it is
    change from place to place. The rest is one whole number for the whole body, which blending between points keeps.
    With `roofed` the first says instead how much hair lies over the skin: 3.4 more is all of it, and the pores stay as they are."""
    step = lambda v, most: int(round(min(max(v/most, 0), 1)*15))
    return 4*(step(oil, 2)+16*step(size, 2)+256*step(freckles, 1)+4096*roofed)+np.clip(pores, 0, 1.9), 4*(step(age, 1)+16*(int(seed) % 64))+np.clip(lines, 0, 1.9)


def coat(p, s, cut=None):
    """How each point of a solid part looks, with coordinates that ride on its surface. `cut` is where cloth lay before it hung."""
    s = s.copy(); own = (s[:, 5] < 0) & ~eye_surface(s[:, 5]); c = p if cut is None else cut
    skin = own & (s[:, 5] > -9.6)                                        # skin finds its own place. A creature's is alike all over, a person's comes with what each place is like
    if skin.any() and not s[skin, 3].any(): s[skin, 3], s[skin, 4] = told()
    own &= ~skin
    s[own, 3], s[own, 4] = 10*(c[own, 0]+.37*c[own, 1]), 10*(c[own, 2]-.57*c[own, 1]); return s


# ---- as many points as a picture can show ---------------------------------------------------
FINEST = 6e-4                                                            # metres of it in one dot of a picture. Closer than this all of it is drawn


def seamed(q, finishes):
    """A part whose every triangle is of one material. Where two meet, the triangles between them are cut along a smooth line, with
    points of its own for either side."""
    p, n, s, corners, cut = q; kind = finishes.kind(s[:, 5])
    c = np.array(corners, "u4").reshape(-1, 3).astype("i8"); k = kind[c]; some = (k != k[:, :1]).any(1)
    if not some.any(): return q
    t, k = c[some], k[some]; N = len(p); place = np.unique(p[t.ravel()], axis=0, return_inverse=True)[1].reshape(-1, 3)      # points on a sharp edge are there twice, and both are cut alike
    a, b = (np.concatenate([v[:, i] for i in w]) for v, w in ((t, (0, 1, 2)), (t, (1, 2, 0)))); A, B = (np.concatenate([place[:, i] for i in w]) for w in ((0, 1, 2), (1, 2, 0))); split = kind[a] != kind[b]
    a, b = np.where(A < B, (a, b), (b, a)); low, high = np.minimum(A, B), np.maximum(A, B); edge, first, own = np.unique(low*(int(place.max())+1)+high, return_index=True, return_inverse=True); own = own.reshape(3, -1); split = split.reshape(3, -1)
    start, way = p[a[first]].astype(float), (p[b[first]]-p[a[first]]).astype(float); size = np.maximum((way*way).sum(1), 1e-18); at = np.full(len(edge), .5); two = split.sum(0) == 2
    i = np.sort(np.where(split, own, -1)[:, two], 0)[1:]; many = np.bincount(i.ravel(), minlength=len(edge))      # the line crosses a triangle from one edge to another
    for _ in range(12):
        x = start+way*at[:, None]; near = np.stack([np.bincount(i.ravel(), x[i[::-1].ravel(), d], len(edge)) for d in range(3)], 1); go = many > 1
        at[go] = np.clip(.5*at[go]+.5*((near[go]/many[go, None]-start[go])*way[go]).sum(1)/size[go], .12, .88)
    P, G, L, C = [p], [n], [s], [cut]; count = N
    def add(rows, share, look):
        """New points between others, in the look of one of them."""
        nonlocal count
        mean = lambda v: (v[rows]*share[..., None]).sum(1); g = mean(n); P.append(mean(p).astype(p.dtype)); G.append((g/np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-9)).astype(n.dtype)); L.append(s[look])
        if len(cut): C.append(mean(cut).astype(cut.dtype))
        count += len(rows); return np.arange(count-len(rows), count)
    flat = own.ravel(); on = np.flatnonzero(split.ravel()); ends = np.stack((a[on], b[on]), 1); share = np.stack((1-at[flat[on]], at[flat[on]]), 1); _, one, back = np.unique(ends, axis=0, return_index=True, return_inverse=True); back = back.ravel()
    sides = np.stack([add(ends[one], share[one], ends[one, j]) for j in (0, 1)], 1)[back]; new = np.full((2, flat.size), -1); new[:, on] = sides.T; m = len(t)
    def by(j, v, rows):                                                  # the new point on edge j of these triangles, on the side of their corner v
        e = j*m+rows; return np.where(a[e] == t[rows, v], new[0, e], new[1, e])
    out = [c[~some]]; lone = np.where(k[:, 1] == k[:, 2], 0, np.where(k[:, 0] == k[:, 2], 1, 2))
    for v in range(3):
        r = np.flatnonzero(two & (lone == v)); w, u = (v+1) % 3, (v+2) % 3; x, y = by(v, w, r), by(u, u, r)
        out += [np.stack((t[r, v], by(v, v, r), by(u, v, r)), 1), np.stack((x, t[r, w], t[r, u]), 1), np.stack((x, t[r, u], y), 1)]
    # New points lie last, in two runs along the same edges, then three at every junction.
    _, first, back = np.unique(flat[on[one]], return_index=True, return_inverse=True)
    finishes.seam = np.tile(N+first[back.ravel()], 2)
    r = np.flatnonzero(~two)
    if len(r):                                                           # three meet in the middle
        finishes.seam = np.r_[finishes.seam, np.tile(count+np.arange(len(r)), 3)]
        for v in range(3): u = (v+2) % 3; mid = add(t[r], np.full((len(r), 3), 1/3), t[r, v]); x, y = by(v, v, r), by(u, v, r); out += [np.stack((t[r, v], x, mid), 1), np.stack((t[r, v], mid, y), 1)]
    return np.concatenate(P), np.concatenate(G), np.concatenate(L), np.concatenate(out).astype("u4").ravel(), np.concatenate(C) if len(cut) else cut


def made(s, materials):
    """Translate the kept numbers to this command's recipes. Always read from the original row."""
    if not materials or s[:, 5].max() < 32: return s, False
    from .matter import recipe
    from .flatten import Finishes
    out = s.copy(); words = list(materials); kind = s[:, 5]
    if (kind == kind[0]).all(): out[:, 5] = 32+recipe(json.loads(words[int(kind[0])-33]))
    else:
        for n in np.unique(kind[kind >= 32]): out[kind == n, 5] = 32+recipe(json.loads(words[int(n)-33]))
    return out, Finishes(out)


class Skin(Figure):
    """A finished part, in metres and `lift` centimetres higher. Its points are made when something asks for all of them. From
    far away a picture gets the same shape in fewer points."""

    def __init__(self, p, q, s, i, cut, lift, hair, ends, mixed=False):
        self.mixed = mixed; self.raw, self.normals, self.look, self.corners, self.cut, self.lift = p, q, s, i, cut if len(cut) else None, lift; kind = 11. if hair else -float(s[0, 5])
        if kind > 8.5: self.alive = 9 if kind < 9.6 else round(kind)
        self.hair = hair; self.ends = tuple(map(self.placed, ends))
        if not np.isfinite(self.ends).all(): raise ValueError("Figure vertices must be finite")
        for a in (q, i): a.setflags(write=False)

    def placed(self, p): return ((p+self.lift)*np.float32(.01)).astype("f4") if self.hair else p*np.float32(.01)+(self.lift*.01).astype("f4")

    def __getattr__(self, k):
        if k == "positions": v = self.placed(self.raw)
        elif k == "surface": v = self.look if self.hair else coat(self.raw, self.look, self.cut)
        elif k == "lying" and getattr(self, "alive", 0) == 10: v = eye_frame(self.surface, self.corners, self.normals)
        elif k == "bind" and "tie" in self.__dict__: v = self.tie(slice(None))
        else: raise AttributeError(k)
        v.setflags(write=False); self.__dict__[k] = v; return v

    def seen(self, dot):
        """This part for a picture that shows `dot` metres of it in one dot."""
        each = 2 if self.hair else 1; k = min(int(np.floor(each*np.log2(max(dot, 1e-9)/FINEST))), 9*each); made = self.__dict__.setdefault("made", {})
        if k < 0: return self
        if k not in made: had = set(self.__dict__); made[k] = self.fewer(FINEST*2**(k/each)); [self.__dict__.pop(q) for q in ("positions", "surface") if q not in had and q in self.__dict__]
        return made[k]

    def fewer(self, dot):
        """Its points for dots of this size. Those of a solid part are kept."""
        if self.hair: q = strands(self, dot)
        else:
            h = hashlib.sha1(repr((dot, self.lift.tolist(), CUT)).encode())
            for a in (self.raw, self.normals, self.look, self.corners, *(() if self.cut is None else (self.cut,))): h.update(np.ascontiguousarray(a))
            kept = held(h.hexdigest()[:20])
            try: q = sound(kept, tuple(read(kept/f"{k}.npy") for k in "pnsio"), len(self.raw))
            except (OSError, ValueError, EOFError): q = merged(self, dot); keep(kept, dict(zip("pnsio", q)))
        if q is None: return self
        out = Figure(*q[:4]); out.own = q[4]
        for a in q: a.setflags(write=False)
        if "alive" in self.__dict__: out.alive = self.alive
        out.mixed = self.mixed
        if getattr(out, "alive", 0) == 10: out.lying = eye_frame(out.surface, out.corners, out.normals)
        return out


def strands(f, dot):
    """Fewer strands with as few points as their bends need, each as much wider as it takes to cover the same. The renderer never draws one finer than a good
    part of a dot, so the width does not show."""
    s = f.look; step = int(np.argmax(s[2::2, 3] == 0)+1)*2; n = len(s)//step; wide = np.quantile(np.abs(s[:n*step, 4]).reshape(n, step).max(1), .9)
    if not wide: return None
    k = max(1, int(.115*dot/wide)); K = step//2; rings = np.arange(K); some = np.arange(0, n, max(1, n//3000)); line = f.raw[(some[:, None]*step+np.arange(0, step, 2)).ravel()].reshape(-1, K, 3)*.01
    for skip in (8, 4, 2):
        r = np.unique(np.r_[np.arange(0, K, skip), K-1]); a = np.clip(np.searchsorted(r, rings, "right")-1, 0, len(r)-2); u = ((rings-r[a])/(r[a+1]-r[a]))[:, None]
        if np.quantile(np.linalg.norm(line[:, r[a]]*(1-u)+line[:, r[a+1]]*u-line, axis=2).max(1), .9) < .3*dot: rings = r; break
    if k == 1 and len(rings) == K: return None
    broad = np.abs(s[some[:, None]*step+np.arange(0, step, 2), 4]).mean(0); lost = np.trapezoid(broad)/np.trapezoid(broad[rings], rings)
    m = len(rings); own = (np.arange(0, n, k)[:, None, None]*step+rings[:, None]*2+[0, 1]).reshape(-1, m, 2); s = s[own.ravel()]; s[:, 4] *= k*lost; i = np.arange(own.size).reshape(own.shape); a, b, c, d = i[:, :-1, 0], i[:, :-1, 1], i[:, 1:, 0], i[:, 1:, 1]; own = own.ravel()
    return f.placed(f.raw[own]), f.normals[own], s, np.stack((a, b, c, c, b, d), -1).astype("u4").ravel(), own


def merged(f, dot, island=None):
    """One point for all that lie in half a dot, and for all of a larger patch where it is flat and of one colour."""
    p, n, s, count = f.positions, f.normals, f.surface, 0; low = p.min(0); group, left = np.full(len(p), -1), np.arange(len(p))
    mixed = getattr(f, "mixed", False)
    if mixed and mixed.seam is not None:
        count = len(mixed.seam); group[-count:] = np.arange(count); left = left[:-count]
    for size in dot*np.array([8, 4, 2, 1, .5]):
        m, last = n[left], size < dot; a = ((p[left]-low)/np.float32(size)).astype("i8")
        side = (np.rint(m*1.5).astype("i8")+2) @ (25, 5, 1) if last else 0      # the two sides of a thin thing stay apart, and those of an edge
        cell = a[:, 0] << 43 | a[:, 1] << 25 | a[:, 2] << 7 | side if a.max() < 1 << 18 else np.unique(a[:, 0] << 32 | a[:, 1], return_inverse=True)[1] << 36 | a[:, 2] << 7 | side
        if island is not None:                # The other side of a sleeve belongs with it. A hand touching it does not.
            cell = np.ravel_multi_index((*a.T,island[left]),(*a.max(0)+1,island.max()+1))
        if mixed and mixed.split: cell = np.unique(np.stack((cell, mixed.kind(s[left, 5]).astype("i8"))), axis=1, return_inverse=True)[1].ravel()
        k = np.unique(cell, return_inverse=True)[1]; many = np.bincount(k); mean = lambda v: np.stack([np.bincount(k, w) for w in v.T], 1)/many[:, None]
        if last: good = np.ones(len(many), bool)
        else: bend = np.sqrt(np.maximum(1-(mean(m)**2).sum(1), 0)); x = s[left][:, [0, 1, 2, 5]]; spread = mean(x*x)-mean(x)**2; good = (bend < .04) & (bend*size < .05*dot) & (spread[:, :3].max(1) < 1.5e-4) & (spread[:, 3] < 1e-6)
        new = np.full(len(many), -1); new[good] = count+np.arange(good.sum()); count += int(good.sum()); group[left] = new[k]; left = left[group[left] < 0]
        if not len(left): break
    many = np.bincount(group)[:, None]; mean = lambda v: np.stack([np.bincount(group, w) for w in v.T], 1)/many; far = ((p-mean(p)[group])**2).sum(1); near = np.full(count, np.inf); np.minimum.at(near, group, far); at = np.flatnonzero(far == near[group])[::-1]; own = np.empty(count, "i8"); own[group[at]] = at      # the one nearest the middle stands for all of them, the first of several
    c = group[f.corners.reshape(-1, 3)]; c = c[(c[:, 0] != c[:, 1]) & (c[:, 1] != c[:, 2]) & (c[:, 2] != c[:, 0])]; m = mean(n); look = s[own].copy(); look[:, :3] = mean(s[:, :3])
    if getattr(f, "alive", 0) == 9 and s[0, 3] < 0 and s[0, 4] < 0:
        look[:, 3:5] = -1-group[-1-s[0, 3:5].astype(int)]    # lip points of a speaking mouth
    return p[own], (m/np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-9)).astype("f4"), look, c.astype("u4").ravel(), own
