"""Sculptures: anything made of named parts, and the one command that guides an agent through it.

    {"parts": {"body": {"color": "#7a8f5a", "belly": {"add": "ball", "at": [0, 0, 20], "size": [9, 12, 10]},
                        "neck": {"add": "limb", "path": [[0, -8, 26, 4], [0, -16, 40, 3]], "soft": 3}},
               "eyes": {"eye": [2.4, -19, 44], "size": 1.1, "color": "#c98a1b", "mirror": true}}}

A part is made in one of four ways. Named strokes sculpt it (clay.py), `worn` hangs it as cloth on other
parts, `grow` covers a part in hair or fur, and `eye` sets eyes. `from` starts a part from ready strokes,
such as a person's body. Lengths are centimetres: x to the right of the front view, y away, z up."""
import hashlib
import json
import re
import shlex
from copy import copy
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.sparse import coo_matrix, csr_matrix, diags
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree

from . import bones as bones_, clay as clay_, human, rig, strands
from .bones import BIND, Bent, Binding, lumps, outer, smooth, told
from .clay import KEPT, LIBRARY, LOOKS, VERBS, VIEWS, Clay, coat, keep, normals, pieces
from .figures import font
from .schema import Problem
from .sculpt import Figure, indices

ROOT = Path(__file__).resolve().parents[2]
HOME, SHIPPED = ROOT/"takes/sculptures", ROOT/"examples/sculptures"
NAME = r"[a-z0-9][a-z0-9_-]{0,39}"
READY = {"body": human.body, "suit": human.suit, "shirt": human.shirt, "jeans": human.jeans, "shoes": human.shoes}
GROWN = ("hair", "brows", "lashes", "beard", "fur")
CODE = "".join(str(Path(q).stat().st_mtime_ns) for q in (__file__, *(m.__file__ for m in (bones_, clay_, human, rig, strands))))      # what is kept is made again when any of these changes
PLAIN = {"look", "color", "from", "worn", "slack", "stiff", "gap", "grow", "on", "length", "part", "wave", "sweep", "volume", "count", "lie", "width", "spread", "curl",
         "eye", "lids", "size", "iris", "gaze", "pupil", "mirror", "roughness", "metalness", "grain", "finest", "coarse"}
PERSON = {"measures": {}, "parts": {
    "skin": {"from": "body", "look": "skin", "color": "#dab19b"}, "eyes": {"eye": [3.12, -7.0, human.EYES], "color": "#5a7078", "mirror": True},
    "hair": {"grow": "hair", "on": "skin", "color": "#5a412f"}, "brows": {"grow": "brows", "on": "skin", "color": "#4a3527"}, "lashes": {"grow": "lashes", "on": "skin", "color": "#5a412f"},
    "shirt": {"from": "shirt", "look": "cloth", "color": "#d9d2c6", "worn": ["skin", "jeans"], "slack": 1.04, "gap": .32},
    "jeans": {"from": "jeans", "look": "cloth", "color": "#475a72", "worn": ["skin", "shoes"], "slack": 1.045, "stiff": 2., "gap": .3}, "shoes": {"from": "shoes", "look": "leather", "color": "#e4e0d8"}}}
BLANK = {"parts": {"body": {"look": "matte", "color": "#b8a48c", "middle": {"add": "ball", "at": [0, 0, 15], "size": [12, 12, 15]}}}}
WORDS = {"verbs": "add, cut and keep shape it; swell, crease and rough work its surface, rough with grain size and kind smooth, fine, folds or plates (scales, cobbles); paint colours it; open and hold are for a worn part",
         "shapes": "ball at size turn | limb path [[x,y,z,radius],...] | block at size round | loft rows [[z, half width, front y, back y],...] | plate outline thick | web paths thick sag, a skin stretched over two or more lines | plane at away | wrap of out",
         "options": "soft blends, mirror repeats it on the other side, on front/back/left/right/top/bottom draws points as [across, up] and finds the surface, width and strength fade it, color and look change it",
         "parts": "look is "+", ".join((*LOOKS, "matte", "metal", "gloss"))+". eye [x,y,z] sets eyes with their own lids (lids from 0 bare to 1 shut, iris is its size, gaze [right, up] in degrees), grow fur, hair or beard covers a part, worn [part] hangs cloth on it"}


def strokes(part): return {k: v for k, v in part.items() if isinstance(v, dict) and k not in PLAIN}


def expand(doc):
    """Every part in full, checked, with people always wearing at least the fitted suit."""
    m = dict(human.MEASURES)
    for k, v in doc.get("measures", {}).items():
        if k not in m: raise Problem("measures", "Choose "+", ".join(m))
        m[k] = float(np.clip(v, 0, 1.6))
    m = human.settled(m)
    parts = {n: dict(p) for n, p in doc["parts"].items()}; people = [n for n, p in parts.items() if p.get("from") == "body"]
    if people and not {"shirt", "jeans"} <= {p.get("from") for p in parts.values()}: parts["suit"] = {"from": "suit", "look": "cloth", "color": "#5c6470", **parts.get("suit", {})}
    for n, p in parts.items():
        odd = [k for k, v in p.items() if k not in PLAIN and not isinstance(v, dict)]
        if odd: raise Problem(f"set.{n}.{odd[0]}", "A stroke is an object such as {\"add\": \"ball\", \"at\": [0,0,10], \"size\": 4}. Settings of a part are "+", ".join(sorted(PLAIN)))
        taken = [k for k in p if k in PLAIN and isinstance(p[k], dict)]
        if taken: raise Problem(f"set.{n}.{taken[0]}", f"{taken[0]} is a setting of the part. Give that stroke another name")
        if p.get("from") and p["from"] not in READY: raise Problem(f"set.{n}.from", "Choose "+", ".join(READY))
        if "grow" in p and p["grow"] not in GROWN: raise Problem(f"set.{n}.grow", "Choose "+", ".join(GROWN))
        for k, s in strokes(p).items():
            deep = next((v for v in ("swell", "crease", "rough") if isinstance(s.get(v), str)), None)
            if deep: raise Problem(f"set.{n}.{k}.{deep}", f"{deep} takes how deep in cm, such as 0.1. Name the shape beside it, as in {{\"{deep}\": 0.1, \"shape\": \"{s[deep]}\", ...}}")
            if "strokes" not in s and not any(v in s for v in (*VERBS, "open", "hold")): raise Problem(f"set.{n}.{k}", "Say what the stroke does with one of "+", ".join((*VERBS, "open", "hold")))
        for k in ("on", "worn"):
            for q in ([p[k]] if isinstance(p.get(k), str) else p.get(k, ())):
                if q not in parts: raise Problem(f"set.{n}.{k}", f"There is no part called {q}. Here now: "+", ".join(parts))
    return parts, m


def toned(strokes, by):
    """The blush, lids and lips of a ready body, moved along with the colour of its skin."""
    out = []
    for s in strokes:
        s = dict(s)
        if "strokes" in s: s["strokes"] = toned(s["strokes"], by)
        for k in ("paint", "color"):
            if isinstance(s.get(k), str): c = np.clip(np.asarray(Clay.tint(s[k]))*by, 0, 1); c = np.where(c < .0031308, c*12.92, 1.055*c**(1/2.4)-.055); s[k] = "#"+"".join(f"{int(round(v*255)):02x}" for v in c)
        out.append(s)
    return out


def lids(name, p):
    """The skin round an eye: a mound over the ball, an almond cut open in it and a dark rim."""
    r = float(p.get("size", 1.24)); up = r*1.02*(1-min(1., float(p["lids"] if "lids" in p else .3))); hole = {"at": [0, -.98*r, -.07*r], "size": [1.1*r, 1.0*r, max(up, .02*r)]}
    return {"name": f"{name}.lids", "at": list(p["eye"]), "turn": [0, 0, float(p.get("gaze", (0, 0))[0])], "mirror": bool(p.get("mirror")), "strokes": [
        {"add": "ball", "at": [0, .06*r, .04*r], "size": [1.24*r, 1.2*r, 1.2*r], "soft": .7*r}, {"cut": "ball", **hole, "soft": .1*r}, {"paint": "#1a1210", "shape": "ball", "at": hole["at"], "size": [q+.13*r for q in hole["size"]], "width": .12*r, "strength": .92}]}


def clay(parts, m, fine=1.):
    """The parts that have a shape of their own."""
    full = {}
    for n, p in parts.items():
        if "grow" in p or "eye" in p: continue
        ready = READY[p["from"]](m) if p.get("from") else []
        if p.get("from") == "body": ready = toned(ready, (np.asarray(Clay.tint(p.get("color", PERSON["parts"]["skin"]["color"])))/np.asarray(Clay.tint(PERSON["parts"]["skin"]["color"])))**.8)
        full[n] = {**{k: v for k, v in p.items() if k in PLAIN}, "strokes": ready+[dict(s, name=k) for k, s in strokes(p).items()]}
        if p.get("from") == "body": full[n].setdefault("finest", .03)
        if p.get("from") == "shoes": full[n].setdefault("finest", .05)
    for n, p in parts.items():
        host = p.get("on") or next((k for k in full if not parts[k].get("worn")), None) if "eye" in p else None
        if host in full and parts[host].get("from") != "body" and p.get("lids", .3) > 0: full[host]["strokes"].append(lids(n, p))
    try: return Clay(full, fine)
    except ValueError as e: raise Problem("set", str(e)) from None


def eyeball(at, size=1.24, iris=.6, color=(.105, .165, .185), gaze=(0, 0)):
    """An eye that looks down -y, with a clear front standing over the iris. `gaze` turns it right and up in degrees."""
    k = size/1.24; u = np.linspace(0, np.pi, 90)[:, None]**1.5/np.pi**.5; v = np.linspace(0, 2*np.pi, 97); d = np.stack(np.broadcast_arrays(np.sin(u)*np.cos(v), -np.cos(u), np.sin(u)*np.sin(v)), -1)
    r = size+.11*k*np.clip(1-(np.sin(u)*size/(iris*1.07))**2, 0, 1)*(u < 1.5); p = d*r[..., None]; h, w = p.shape[:2]; n = np.cross(np.gradient(p, axis=0), np.gradient(p, axis=1)); n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9)
    n = np.where((n*d).sum(-1, keepdims=True) < 0, -n, n); n[np.linalg.norm(n, axis=-1) < .5] = (0, -1, 0); s = np.zeros((h, w, 6), "f4"); s[..., :3] = color; s[..., 3] = np.where(d[..., 1] > 0, 9, d[..., 0]*size/iris); s[..., 4] = d[..., 2]*size/iris; s[..., 5] = LOOKS["eye"]
    a, b = np.radians(gaze); A = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]]); B = np.array([[1, 0, 0], [0, np.cos(b), np.sin(b)], [0, -np.sin(b), np.cos(b)]]); T = (A @ B).T
    return (p.reshape(-1, 3) @ T+at).astype("f4"), (n.reshape(-1, 3) @ T).astype("f4"), s.reshape(-1, 6), indices(h, w).astype("u4").ravel()


def under(part): return [q] if isinstance(q := part.get("worn") or [], str) else q


def layers(parts, names):
    """The parts in the order they are put on."""
    deep = lambda n, seen=(): 1+max((deep(k, (*seen, n)) for k in under(parts[n]) if k in parts and k not in seen), default=0); return sorted(names, key=deep)


def settled(q, below, gap):
    """Bring a garment out of the cloth it is worn over, as that cloth came to hang."""
    p, n = q[0].copy(), q[1]; b, m = (np.concatenate([v[k] for v in below]) for k in (0, 1)); far, at = cKDTree(b).query(p, 5, workers=-1); short = np.zeros(len(p))
    for k in range(5): v = p-b[at[:, k]]; up = (v*m[at[:, k]]).sum(1); same = (m[at[:, k]]*n).sum(1) > 0; aside = np.linalg.norm(v-m[at[:, k]]*up[:, None], axis=1); short = np.maximum(short, np.where(same & (aside < .6), np.clip(gap-up, 0, 3.), 0))
    t = q[3].reshape(-1, 3); e = np.concatenate((t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]])); A = csr_matrix((np.ones(2*len(e), "f4"), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), (len(p), len(p))); A = diags(1/np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A; wide = short
    for _ in range(24): wide = np.maximum(short, A @ wide)
    piece = lumps(q[3], len(p)); size = np.bincount(piece); small = (size <= .2*size.max())[piece]; cloth = np.flatnonzero(~small)
    push = n*wide[:, None]
    if small.any(): push[small] = push[cloth[cKDTree(q[0][cloth]).query(q[0][small], workers=-1)[1]]]
    p += push.astype("f4"); return (p, normals(p, t).astype("f4") if not small.any() else np.where(small[:, None], n, normals(p, t)).astype("f4"), *q[2:])


def boned(doc):
    """The bones of a sculpture in centimetres, by name, and how it stands. Nothing for a thing that has none."""
    parts, m = expand(doc); person = any(p.get("from") == "body" for p in parts.values())
    body = next((n for n, p in parts.items() if p.get("from") == "body"), None); given = {n: {**q, "of": body} for n, q in human.bones(m).items()} if person else {}
    try: out = {**given, **{n: q for n, q in rig.found(parts).items() if not person or n not in ("body", "head", "neck")}}
    except (KeyError, TypeError, ValueError, IndexError): out = given      # clay.py says what is wrong with a stroke
    out = rig.checked(doc.get("bones"), out)
    if not out: return {}, None, None
    on = next((n for n, q in out.items() if q.get("as") == "head"), "body")
    for n, p in parts.items():
        if "eye" in p:
            for k in (1, -1) if p.get("mirror") else (1,): at = np.array(p["eye"], float)*[k, 1, 1]; r = float(p.get("size", 1.24)); out[("left_" if at[0] > .01 else "right_" if at[0] < -.01 else "")+n] = {"on": on, "as": "eye", "points": [[*at, r], [at[0], at[1]-r, at[2], r*.5]]}
    return out, human.stance(m) if person else None, human.palms(m) if person else None


def bound(doc, made):
    """Which bones move every point of every part. A part follows the bones that were found in it and what they grow
    on. One without bones goes with the part it sits on, and all that is worn or grown follows what is under it."""
    parts, m = expand(doc); bones, *_ = boned(doc); s = rig.skeleton(bones); c = clay(parts, m); own = [n for n in c.names if "/" not in n and not parts[n].get("worn") and parts[n].get("from") != "shoes"]
    at = lambda n: s.start[s.named[n]]; lids = [(n, 1 if n.startswith("left") else -1) for n in s.named if s.limbs[s.named[n]].kind == "lid"]; out, tied = {}, {}; homes = [n for n in own if any(l.of == n and l.kind not in ("eye", "lid") for l in s.limbs)]

    tree = lru_cache(maxsize=None)(lambda n: cKDTree(made[n][0][::3]))
    limbs_of = lambda n: [l for l in s.limbs if l.of == n and l.kind not in ("eye", "lid")]; beside = lambda p, some: min(some, key=lambda k: float(np.percentile(tree(k).query(p[::max(1, len(p)//2000)])[0], 5)))

    @lru_cache(maxsize=None)
    def home(n):
        """The part whose bones a part follows."""
        return n if n in homes or not homes else beside(made[n][0], homes)

    def pieced(n):
        """The pieces of a part and whose bones each follows. A hand cut from the same shell as the chest still goes with the arm."""
        p, corners = made[n][0], made[n][3]; piece = lumps(corners, len(p)); whose = {}
        if piece.max() == 0 or not homes: return piece, {home(n) if homes else None: np.arange(len(p))}
        lines, wide = (np.concatenate([getattr(l, k) for l in limbs_of(n)]) if limbs_of(n) else np.zeros((0, 3)[:2-(k == "wide")]) for k in ("line", "wide"))
        for k in range(piece.max()+1):
            at_ = np.flatnonzero(piece == k); q = p[at_]; mine = len(lines) and bool((cKDTree(q).query(lines)[0] < 1.4*wide).any()); others = [h for h in homes if h != n] or homes; whose.setdefault(n if mine else beside(q, others), []).append(at_)
        return piece, {k: np.concatenate(v) for k, v in whose.items()}

    def binding(n):
        n = home(n)
        if n not in tied:
            some = [n] if n else own; use = {i for i, l in enumerate(s.limbs) if n is None or l.of in (n, None)}
            for i in list(use):
                while (i := s.up[i]) >= 0: use.add(i)
            tied[n] = Binding(s, lambda p, r: np.minimum.reduce([c.distance(k, p, r) for k in some]), np.min([c.boxes[k][0] for k in some], 0), np.max([c.boxes[k][1] for k in some], 0), limbs=use, sheet=bool(n) and all(l.kind == "wing" for l in limbs_of(n)))
        return tied[n]

    def with_lids(W, p):
        """A blink turns the skin about the middle of the eye."""
        mid = np.full((len(p), 3), np.nan, "f4")
        for n, side in lids: b = human.blinks(p, side).astype("f4"); W *= (1-b)[:, None]; W[:, at(n)] += b; mid[b > 0] = s.limbs[s.named[n]].joints[0]
        return W, mid
    def cover(name, below):
        """Cloth goes with what lies right under it, layer upon layer, so they never cross. Where it hangs free or
        spans a gap it evens out between the places that hold it."""
        p, n, _, corners, _ = made[name]; piece = lumps(corners, len(p)); size = np.bincount(piece); small = (size <= .2*size.max())[piece]; cloth, hem = np.flatnonzero(~small), np.flatnonzero(small)
        q, m, b = (np.concatenate([v[k] for v in below]) for k in range(3)); far, at_ = cKDTree(q).query(p, 6, workers=-1); near = 1/(far+.05)**2*(np.einsum("nkj,nj->nk", m[at_], m[at_[:, 0]]) > .3); near = (near/near.sum(1, keepdims=True)).astype("f4")
        W, foot = np.zeros((len(p), s.start[-1]), "f4"), np.zeros((len(p), 3)); loose = np.maximum(.5*smooth(1.2, 7, far[:, 0]), (b["loose"][at_]*near).sum(1)); rows = np.arange(len(p))
        for k in range(6):
            foot += b["middle"][at_[:, k]]*near[:, k:k+1]
            for v in range(4): W[rows, b["bone"][at_[:, k], v]] += b["weight"][at_[:, k], v]/np.float32(65535)*near[:, k]
        g = m[at_[:, 0]]+(p-q[at_[:, 0]])/np.maximum(far[:, :1], .5); g /= np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-9); c = (smooth(.2, .6, (g*n).sum(1))*(1-smooth(.7, 2.6, far[:, 0]))**2).astype("f4"); c[small] = 0; c *= .85
        t = corners.reshape(-1, 3); t = t[~small[t[:, 0]]]; used = np.flatnonzero(W.max(0) > .004); V = np.column_stack((W[:, used], foot)).astype("f4")
        _, cell = np.unique(np.column_stack((np.round(p/.55).astype("i4"), np.round(n*1.2).astype("i4"))), axis=0, return_inverse=True); cell = cell.ravel(); N = cell.max()+1      # solved on patches half a centimetre wide, then carried back
        e = np.concatenate((cell[t[:, [0, 1]]], cell[t[:, [1, 2]]], cell[t[:, [2, 0]]])); e = e[e[:, 0] != e[:, 1]]; A = coo_matrix((np.ones(2*len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), (N, N)).tocsr(); A.data[:] = 1; many = np.asarray(A.sum(1)).ravel()
        gather = csr_matrix((np.ones(len(p), "f4"), (cell, rows)), (N, len(p))); held = gather @ c; count = np.asarray(gather.sum(1)).ravel(); hold = np.maximum(held/count, .0005); want = np.where(held[:, None] > 1e-6, (gather @ (V*c[:, None]))/np.maximum(held, 1e-6)[:, None], (gather @ V)/count[:, None]); hold = many*hold/np.maximum(1-hold, .002)+1e-6
        wide = splu((diags(many+hold)-A).tocsc(), permc_spec="MMD_AT_PLUS_A", options={"SymmetricMode": True}).solve(want*hold[:, None])[cell].astype("f4"); e = np.concatenate((t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]])); A = csr_matrix((np.ones(2*len(e), "f4"), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), (len(p), len(p))); A = diags(1/np.maximum(np.asarray(A.sum(1)).ravel(), 1).astype("f4")) @ A
        out_ = c[:, None]*V+(1-c[:, None])*wide
        for _ in range(30): out_ = c[:, None]*V+(1-c[:, None])*(A @ out_)
        W[:, used], foot = out_[:, :-3], out_[:, -3:]; root = np.arange(len(p))
        if len(hem): root[hem] = cloth[cKDTree(p[cloth]).query(p[hem], workers=-1)[1]]      # a hem goes with the edge it is sewn to
        return binding(below[0][3]).bind(p, W[root], loose=loose[root], middle=foot[root])
    over = {n: [k for k in under(parts[n]) if k in made and parts[k].get("from") != "shoes"] for n in made}
    for n in layers(parts, made):
        p, out_, look, corners, _ = made[n]
        q = parts[n]; grown = q.get("grow"); on = q.get("on") if q.get("on") in made else next((k for k, v in parts.items() if "grow" not in v and "eye" not in v), n); to = binding(on if grown else next((k for k in over[n] if k in own), n) if over[n] else n)
        if grown:                                                        # a hair goes with its root, and long hair rests on what it falls over
            step = int(np.argmax(look[2::2, 3] == 0)+1)*2; count = len(p)//step; root = p[::step]; W0 = to.weights(root); mid = None
            if grown in ("brows", "lashes", "beard"): W0, mid = with_lids(W0, root)
            if grown != "hair": b = to.bind(root, W0, middle=mid); b = np.repeat(b, step); b["middle"] = b["middle"]; out[n] = b; continue
            rows = []
            for i in range(0, count, 8000):
                v = p[i*step:(i+8000)*step].reshape(-1, step, 3); line = v.reshape(-1, step//2, 2, 3).mean(2); run = np.r_['1', np.zeros((len(line), 1)), np.cumsum(np.linalg.norm(np.diff(line, axis=1), axis=2), 1)]; f = smooth(5, 20, run)[..., None]
                W = to.weights(line.reshape(-1, 3).astype("f4")).reshape(*run.shape, -1)*f*.8+W0[i:i+8000, None]*(1-f*.8); rows.append(np.repeat(to.bind(line.reshape(-1, 3).astype("f4"), W.reshape(-1, W.shape[-1]).astype("f4"), loose=(.75*smooth(3, 32, run)).ravel()), 2))
            out[n] = np.concatenate(rows); continue
        if "eye" in q: sides = [k for k in s.named if s.limbs[s.named[k]].kind == "eye" and k in (n, "left_"+n, "right_"+n)]; W = np.zeros((len(p), s.start[-1]), "f4"); near = np.argmin([np.linalg.norm(p-s.limbs[s.named[k]].joints[0], axis=1) for k in sides], 0); W[np.arange(len(p)), np.array([at(k) for k in sides])[near]] = 1; out[n] = to.bind(p, W); continue
        if over[n]: out[n] = cover(n, [(*made[k][:2], out[k], k) for k in over[n]]); continue
        hard = q.get("look", "matte") in ("metal", "gloss"); out[n] = np.zeros(len(p), BIND); piece, whose = pieced(n)
        for k, own_ in whose.items():
            to = binding(k)
            if hard: out[n][own_] = to.bind(p[own_], whole=np.unique(piece[own_], return_inverse=True)[1]); continue
            for i in range(0, len(own_), 400000):
                at_ = own_[i:i+400000]; v = p[at_]; W = to.weights(v); mid = None
                if q.get("from") == "body": W, mid = with_lids(W, v)
                out[n][at_] = to.bind(v, W, middle=mid)
    return out


def flat(f): return f.positions*100, f.normals, f.surface, np.asarray(f.corners, "u4").ravel()


@lru_cache(maxsize=6)
def _build(text):
    doc = json.loads(text); parts, m = expand(doc); c = None; out = {}; o = np.array([0, 0, human.EYES]); stamp = LIBRARY.stat().st_mtime_ns; code = CODE
    def told_(names, seen=()): return {n: (parts[n], {q: told_([q], (*seen, n)) for k in ("on", "worn") for q in ([parts[n][k]] if isinstance(parts[n].get(k), str) else parts[n].get(k, ())) if q not in seen}) for n in names}
    for n in layers(parts, parts):
        p = parts[n]; kept = KEPT/hashlib.sha1((json.dumps([told_(parts if p.get("grow") == "fur" else [n]), [[v["grow"], v.get("color")] for v in parts.values() if "grow" in v and v.get("on") == n], doc.get("measures"), [q.get("from") for q in parts.values()], stamp, code], sort_keys=True)+n).encode()).hexdigest()[:20]
        try: out[n] = tuple(np.load(kept/f"{k}.npy") for k in "pqsic"); continue
        except (OSError, ValueError, EOFError): pass
        if "eye" in p:
            at = np.array(p["eye"], float); ink = np.asarray(Clay.tint(p.get("color", "#5a7078")), float); sides = (1, -1) if p.get("mirror") and abs(at[0]) > 1e-6 else (1,); balls = [eyeball(at*[k, 1, 1], p.get("size", 1.24), p.get("iris", p.get("size", 1.24)*.484), ink, np.array(p.get("gaze", (0, 0)))*[k, 1]) for k in sides]
            step = len(balls[0][0]); q = (*(np.concatenate([b[k] for b in balls]) for k in range(3)), np.concatenate([b[3]+step*k for k, b in enumerate(balls)]))
        elif "grow" in p:
            c = c or clay(parts, m); on = p.get("on") or next(k for k, v in parts.items() if "grow" not in v and "eye" not in v); size = float(np.ptp(c.boxes[on], axis=0).max()); ink = np.asarray(Clay.tint(p["color"]), float) if "color" in p else None; pick = {k: p[k] for k in ("length", "count") if k in p}
            def bare(r):                                                # how far each root is from an eye or any other part the fur would hide
                far = [np.linalg.norm(r-np.array(q["eye"])*[k, 1, 1], axis=1)-q.get("size", 1.24) for q in parts.values() if "eye" in q for k in ((1, -1) if q.get("mirror") else (1,))]
                return np.min([np.full(len(r), 1e3), *far, *(np.abs(c.distance(k, r, 12.)) for k, q in parts.items() if k != on and "eye" not in q and "grow" not in q)], 0)
            if p["grow"] == "fur": f = strands.fur(c, c.raw(on, finest=max(size/500, .1)), on, ink, bare=bare, **pick, **{k: p[k] for k in ("lie", "width", "spread", "curl") if k in p})
            elif p["grow"] == "beard": f = human.beard(c, c.raw(on), ink, o, **pick)
            elif p["grow"] == "hair": f = human.hair(c, c.raw(on, finest=.12), ink, o, over=[on, *(n for n, q in parts.items() if q.get("from") in ("shirt", "suit"))], **pick, **{k: p[k] for k in ("part", "wave", "sweep", "volume") if k in p})
            else: f = getattr(human, p["grow"])(c, ink, o, **({"thick": 1+.45*m["male"]} if p["grow"] == "brows" else {"long": 1-.35*m["male"]}))
            q = flat(f)
        else:
            c = c or clay(parts, m)
            q = c.worn(n, p["worn"], **{k: p[k] for k in ("slack", "stiff", "gap") if k in p}) if p.get("worn") else c.raw(n)
            cloths = [out[k][:2] for k in under(p) if k in out and parts[k].get("worn")]
            if cloths: q = settled(q, cloths, p.get("gap", .3))
            hair, beard = (next((v for v in parts.values() if v.get("grow") == k and v.get("on") == n), None) for k in ("hair", "beard"))
            if hair and p.get("from") == "body": q = (q[0], q[1], human.scalp(q[2], q[0], np.asarray(Clay.tint(hair["color"])), o), q[3])
            if beard and p.get("from") == "body": q = (q[0], q[1], human.stubbled(q[2], q[0], np.asarray(Clay.tint(beard["color"])), o), q[3])
        if "from" not in p and any(v.get("grow") == "fur" and v.get("on") == n for v in parts.values()): s = q[2].copy(); s[:, :3] *= .5; q = (q[0], q[1], s, *q[3:])      # the skin under fur is in shade
        q = q if len(q) == 5 else (*q, np.zeros((0, 3), "f4")); keep(kept, dict(zip("pqsic", q))); out[n] = q
    done = Sculpture(doc, out); done.key = hashlib.sha1((json.dumps([told_(parts), doc.get("measures"), doc.get("bones"), stamp, code])).encode()).hexdigest()[:20]; return done


class Sculpture:
    """Finished meshes in metres, standing on the floor."""

    def __init__(self, doc, made):
        self.doc = doc; low = min(float(q[0][:, 2].min()) for q in made.values()); high = max(float(q[0][:, 2].max()) for q in made.values()); self.low, self.height = low, (high-low)*.01; self.meshes = {}
        lift = np.array([0, 0, 0 if doc.get("floats") else -low], "f4")
        for n, (p, q, s, i, cut) in made.items():
            if doc["parts"].get(n, {}).get("grow"): f = Figure((p+lift)*np.float32(.01), q, s, i); f.alive = 11
            else: f = coat(p, q, s, i, cut if len(cut) else None); f = moved(f, lift*.01)
            for a in (f.positions, f.normals, f.surface, f.corners): a.setflags(write=False)
            self.meshes[n] = f
        self.triangles = sum(len(f.corners.ravel())//3 for f in self.meshes.values()); self.main = max((n for n in made if not doc["parts"].get(n, {}).get("grow")), key=lambda n: float(np.prod(np.ptp(made[n][0], axis=0))))
        self.made, self.lift, self.bones, self.last = made, float(lift[2]), None, (None, None)
        bones, stance, palms = boned(doc); self.living = float(any(q.get("as") == "head" for q in bones.values()))
        if bones: self.bones = rig.skeleton(bones, .01, self.lift, stance, palms)
        self.box = np.array([np.min([f.positions.min(0) for f in self.meshes.values()], 0), np.max([f.positions.max(0) for f in self.meshes.values()], 0)])*100-lift

    def tied(self):
        """The bones of every point, worked out once and kept."""
        if not hasattr(self, "binds"):
            kept = KEPT/hashlib.sha1((self.key+"bones").encode()).hexdigest()[:20]
            try: got = {n: np.load(kept/f"{n}.npy") for n in self.made}
            except (OSError, ValueError, EOFError): got = bound(self.doc, self.made); keep(kept, got)
            for b in got.values(): b["middle"] = (b["middle"]+[0, 0, self.lift])*np.float32(.01); b.setflags(write=False)
            self.binds = {n: (b, outer(self.meshes[n].positions, b, self.bones.start[-1])) for n, b in got.items()}; self.hangs = any(b["loose"].max(initial=0) > 0 for b in got.values())
        return self.binds

    def at(self, t=0., do=(), pose=None, life=None, heading=None):
        """Every part at time t, and where its joints are. Without bones it is what it is."""
        if self.bones is None:
            if do or pose: raise ValueError("This sculpture has no bones. Give it some with set: {\"bones\": {\"body\": [[x, y, z], [x, y, z]]}}")
            return self.meshes, {}
        life = self.living if life is None else life; do = do or (); pose = {**self.doc.get("pose", {}), **(pose or {})}; key = json.dumps([t if do or life or heading else 0, do, pose, life]), heading
        if self.last[0] != key:
            binds = self.tied(); late = None; steady = not (do or life)
            if self.hangs and not steady: late, R, T = self.bones.trailing(t, do, pose, life, heading)
            else: R, T = self.bones.standing(t, do, pose, life, heading)
            bones = told(R, T, late, self.bones.breath(t, life)); self.last = key, ({n: Bent(self.meshes[n], *b[:1], bones, b[1]) for n, b in binds.items()}, self.bones.places(R, T))
        return self.last[1]

    def still(self):
        """The same thing as it was sculpted, without its bones."""
        out = copy(self); out.bones = None; return out


def moved(f, by):
    g = Figure(f.positions+by.astype("f4"), f.normals, f.surface, f.corners)
    if hasattr(f, "alive"): g.alive = f.alive
    return g


def build(doc): return _build(json.dumps(doc, sort_keys=False))


# ---- keeping the agent right -----------------------------------------------------------------
def checks(doc, touched=()):
    """What is wrong with a sculpture, said plainly, each with a change that puts it right."""
    parts, m = expand(doc); c = clay(parts, m); wrong = []; own = [n for n in c.names if "/" not in n]; rough = {}
    for n in own:
        try: rough[n] = c.raw(n, *[float(max(np.ptp(c.boxes[n], axis=0).max()/110, .12))]*2)
        except ValueError as e: raise Problem(f"set.{n}", str(e)) from None
    for n in own:                                                        # pieces that hang in the air
        if parts[n].get("worn") or parts[n].get("from"): continue
        lumps = pieces(rough[n]); lumps = lumps if len(lumps) < 2 else pieces(c.raw(n)); floor = min(float(q[0][:, 2].min()) for q in rough.values())
        for k, p in enumerate(lumps):
            q = p[::max(1, len(p)//1500)]; near = [(float(c.distance(o, q, 2.).min()), o) for o in own if o != n]+[(float(cKDTree(r).query(q)[0].min()), n) for j, r in enumerate(lumps) if j != k]
            if not near or q[:, 2].min() < floor+.5: continue
            gap, to = min(near); size = float(np.ptp(q, axis=0).max())
            if gap > max(.15, .01*size) and not any(w.get("gap") == round(gap, 2) for w in wrong): wrong.append(dict(say=f"a piece of {n} near {[round(float(v), 1) for v in q.mean(0)]} hangs in the air, {gap:.1f} cm from {to}. Move it, make it bigger or join it with a limb", gap=round(gap, 2)))
    for n, k in touched:                                                 # strokes just sent that changed nothing
        s = strokes(parts.get(n, {})).get(k)
        if s is None or n not in rough or any(v in s for v in ("open", "hold")): continue
        less = {**doc["parts"], n: {a: b for a, b in doc["parts"][n].items() if a != k}}
        try: d = clay(*expand({**doc, "parts": less})); p = rough[n][0]; same = np.abs(d.distance(n, p, 1.)-c.distance(n, p, 1.)).max() < 2e-3
        except (ValueError, Problem): continue
        if same and ("paint" in s or "color" in s): size = [float(max(np.ptp(c.boxes[n], axis=0).max()/110, .12))]*2; b = d.raw(n, *size); same = len(b[2]) == len(rough[n][2]) and np.abs(b[2]-rough[n][2]).max() < .004
        if same: wrong.append(dict(say=f"{k} on {n} changes nothing. It misses the surface or lies inside it. Move it, or make it larger", at=[n, k]))
    return wrong


# ---- looking at it -----------------------------------------------------------------------------
def frame(sculpture, near):
    """Where to look and how much to show, in centimetres."""
    if near is None: lo, hi = sculpture.box; return (lo+hi)/2, float(max(hi-lo)*1.12)
    if isinstance(near, str):
        if near == "face" and any(p.get("from") == "body" for p in sculpture.doc["parts"].values()): return np.array([0, -3., human.EYES-2]), 27.
        if near not in sculpture.meshes: raise Problem("near", "Choose [x, y, z, width] or one of "+", ".join((*sculpture.meshes, "face")))
        p = sculpture.meshes[near].positions*100; p = p+[0, 0, 0 if sculpture.doc.get("floats") else sculpture.low]; return (p.min(0)+p.max(0))/2, float(np.ptp(p, axis=0).max()*1.25)
    if len(near) != 4: raise Problem("near", "Give [x, y, z, width] in centimetres")
    return np.array(near[:3], float), float(near[3])


def scene(name, sculpture, look, up=(0, 0), near=None, aspect="square", fov=6., bright=1.1, ambient=.5, duration=4):
    """A plain set as an ordinary scene."""
    at, wide = frame(sculpture, near); at = (at-[0, 0, 0 if sculpture.doc.get("floats") else sculpture.low])*.01; far = wide*.005/np.tan(np.radians(fov/2)); a, b = np.radians(look), np.radians(up[0] if isinstance(up, tuple) else up)
    way = np.array([np.sin(a)*np.cos(b), -np.cos(a)*np.cos(b), np.sin(b)]); side = np.array([np.cos(a), np.sin(a), 0]); tall = np.cross(-way, side)*-1; key = -.45*side+.75*way+.55*np.array([0, 0, 1.]) if abs(b) < 1.4 else np.array([-.4, -.5, .8])
    away = min(wide*.022, (31/bright)**.5); lamp = at+key/np.linalg.norm(key)*away; near_by = away > wide*.012      # a soft window close by, or the sun for something huge
    return {"version": "1", "duration": duration, "aspect": aspect, "camera": {"eye": (at+way*far).round(4).tolist(), "target": at.round(4).tolist(), "fov": round(fov, 3)},
            "light": {"direction": key.round(4).tolist(), "power": round(bright*away**2 if near_by else bright, 5), "ambient": ambient, "fog": 0, **({"area_position": lamp.round(4).tolist(), "area_radius": round(max(.02, wide*.004), 4)} if near_by else {})},
            "materials": {"plain": {"color": "#ffffff"}}, "objects": {name: {"shape": "sculpture", "sculpture": name, "material": "plain"}}}


SIDES = {"front": (0, 0), "right": (90, 0), "back": (180, 0), "left": (-90, 0), "top": (0, 89.9)}


def draw(shot, tile, at=0., lit=True, draw_fn=None):
    from .render import render
    run = draw_fn or render
    take = run(shot, "preview", dict(at=at, size="hd", quality="cinema", lighting="gi", subframes=8) if lit else dict(at=at, size="hd", quality="film"), "0"*20); return Image.open(take["file"]).convert("RGB").resize((tile, tile), Image.LANCZOS)


def moving(name, sculpture, do, tile=600, draw_fn=None):
    """The bones on rulers from the front and the right, and four moments of a move."""
    from .scene import Shot
    page = Image.new("RGB", (tile*3, tile*2)); bones, *_ = boned(sculpture.doc); mark = dict(stroke_width=3, stroke_fill="black"); at, wide = frame(sculpture, None); k = tile/wide; still = sculpture.still(); mover = sculpture.bones.mover
    for i, side in enumerate(("front", "right")):
        im = draw(Shot(scene(name, still, *SIDES[side]), {name: still}), tile, lit=False, draw_fn=draw_fn); d = ImageDraw.Draw(im); _, across, tall = VIEWS[side]; said = []
        for n, q in bones.items():
            if q.get("as") in ("eye", "lid") or bones.get(q.get("on"), {}).get("as") == "arm": continue
            line = [(float((np.array(p[:3])-at) @ across)*k+tile/2, tile/2-float((np.array(p[:3])-at) @ tall)*k) for p in q["points"]]; d.line(line, fill="black", width=6); d.line(line, fill="#ffd23c", width=3)
            for x, y in line: d.ellipse((x-5, y-5, x+5, y+5), fill="#ffd23c", outline="black", width=1)
            x, y = line[-1]
            while any(abs(x-a) < 100 and abs(y-b) < 16 for a, b in said): y += 16
            said.append((x, y)); d.text((min(max(x, 45), tile-45), min(y+7, tile-20)), n, font=font(15), fill="white", anchor="ma", **mark)
        d.text((tile/2, 8), f"bones, {side}", font=font(18), fill="white", anchor="ma", **mark); page.paste(im, (0, tile*i))
    word = do if isinstance(do, str) else "+".join(q if isinstance(q, str) else q["move"] for q in do); pace = mover.quick_round if "run" in word else mover.round if "walk" in word else 1.2; first = min([q.get("from", 0) for q in do if isinstance(q, dict)] or [0]) if isinstance(do, list) else 0
    for i in range(4):
        t = round(float(first+1+i*pace/4+(pace if word in ("walk", "run") else 0)), 3); look = (28, 100)[i//2]; s = scene(name, sculpture, look, 5, [*at, wide*1.3], fov=20., bright=2.3, ambient=.2, duration=t+1)
        s["objects"][name].update(do=do, position=(-mover.at(do, t, None, 1)[1]*[1, 1, 0]).round(4).tolist()); im = draw(Shot(s, {name: sculpture}), tile, t, draw_fn=draw_fn)
        ImageDraw.Draw(im).text((tile/2, 8), f"{word}, {t:.2f} s", font=font(18), fill="white", anchor="ma", **mark); page.paste(im, (tile*(1+i % 2), tile*(i//2)))
    return page


def sheet(name, sculpture, near=None, tile=600, draw_fn=None):
    """Five sides with rulers in centimetres as it was sculpted, and one lit view as it stands."""
    from .scene import Shot
    at, wide = frame(sculpture, near); still = sculpture.still(); k = tile/wide; step = next((s for s in (.25, .5, 1, 2, 5, 10, 20, 50, 100, 200) if wide/s <= 12), 500); page = Image.new("RGB", (tile*3, tile*2))
    for i, (side, (look, up)) in enumerate((*SIDES.items(), ("lit", (28, 6)))):
        lit = side == "lit"; this = sculpture if lit else still; im = draw(Shot(scene(name, this, look, up, near, fov=20. if lit else 6., bright=2.3 if lit else 1.1, ambient=.2 if lit else .5), {name: this}), tile, lit=lit, draw_fn=draw_fn); d = ImageDraw.Draw(im, "RGBA")
        if not lit:
            _, across, tall = VIEWS[side]; u, v = float(at @ across), float(at @ tall)
            for q in np.arange(np.ceil((u-wide/2)/step), (u+wide/2)/step)*step: x = (q-u)*k+tile/2; d.line([(x, 0), (x, tile)], fill=(255, 255, 255, 70 if abs(q) < 1e-6 else 28)); d.text((x+2, tile-15), f"{q:g}", font=font(12), fill=(255, 255, 255, 215), stroke_width=2, stroke_fill=(0, 0, 0, 170))
            for q in np.arange(np.ceil((v-wide/2)/step), (v+wide/2)/step)*step: y = tile/2-(q-v)*k; d.line([(0, y), (tile, y)], fill=(255, 255, 255, 70 if abs(q) < 1e-6 else 28)); d.text((2, y+1), f"{q:g}", font=font(12), fill=(255, 255, 255, 215), stroke_width=2, stroke_fill=(0, 0, 0, 170))
        axes = {"front": "x across, z up", "back": "-x across, z up", "right": "y across, z up", "left": "-y across, z up", "top": "x across, y up"}.get(side, "")
        d.text((tile/2, 8), f"{side}  {axes}", font=font(18), fill="white", stroke_width=3, stroke_fill="black", anchor="ma"); page.paste(im, (tile*(i % 3), tile*(i//3)))
    return page


# ---- the one command -----------------------------------------------------------------------------
def names(): return sorted({p.parent.name for home in (HOME, SHIPPED) for p in home.glob("*/sculpture.json")})


def read(name):
    if not re.fullmatch(NAME, name): raise Problem("sculpture", "Name sculptures with small letters, numbers, - and _")
    for home in (HOME, SHIPPED):
        if (home/name/"sculpture.json").is_file(): return json.loads((home/name/"sculpture.json").read_text())
    raise Problem("sculpture", f"No sculpture called {name}. Make one with ./run.sh agent sculpt {name}. Here now: "+(", ".join(names()) or "none"))


def load(name): return build(read(name))


def merge(doc, change):
    """Lay a change over a sculpture and say which strokes it touched. null removes."""
    doc = json.loads(json.dumps(doc)); touched = []
    for n, q in change.items():
        if n in ("measures", "floats", "bones", "pose"):
            if n == "floats": doc[n] = bool(q); continue
            if n in ("bones", "pose"):
                if q is None or q is False and n == "bones": doc.pop(n, None); doc.update({n: False} if q is False else {}); continue
                if not isinstance(q, dict): raise Problem("set."+n, "Give an object such as "+("{\"tail\": [[0, 10, 30], [0, 30, 20]]}. null takes a bone away" if n == "bones" else "{\"left_arm\": [0, 0, 20]}, in degrees"))
                doc[n] = {**(doc.get(n) or {}), **q} if n == "bones" else {k: v for k, v in {**doc.get(n, {}), **q}.items() if v is not None}; continue
            if not isinstance(q, dict): raise Problem("set.measures", "Give an object such as {\"jaw\": 0.9}")
            doc["measures"] = {k: v for k, v in {**doc.get("measures", {}), **q}.items() if v is not None}; continue
        if not re.fullmatch(r"[a-z][a-z0-9_-]{0,39}", n): raise Problem("set", f"Name parts with small letters, numbers, - and _, not {n!r}")
        if q is None: doc["parts"].pop(n, None); continue
        if not isinstance(q, dict): raise Problem(f"set.{n}", "A part is an object of settings and named strokes")
        part = doc["parts"].setdefault(n, {})
        for k, v in q.items():
            if v is None: part.pop(k, None)
            elif isinstance(v, dict) and k not in PLAIN: part[k] = {a: b for a, b in {**(part.get(k) or {}), **v}.items() if b is not None}; touched.append((n, k))
            else: part[k] = v
    if not doc["parts"]: raise Problem("set", "That removes every part. Keep one")
    return doc, touched


def advance(name, change=None, start=None, near=None, move=None, way="cli", draw_fn=None):
    """Take a sculpture one step further and say what comes next, with the same fields every time."""
    if not re.fullmatch(NAME, name): raise Problem("sculpture", "Name sculptures with small letters, numbers, - and _")
    here = HOME/name; file = here/"sculpture.json"
    if HOME.is_symlink() or HOME.parent.is_symlink() or here.is_symlink(): raise Problem("sculpture", "Use a local, unlinked takes/sculptures directory")
    def ask(action, **q):
        if way == "mcp": return {"tool": "ashen_"+action, "arguments": q}
        if way == "call": return {"action": action, **q}
        first, *rest = q.items(); return f"./run.sh agent {action} {first[1]}"+"".join(f" --{k} {shlex.quote(v if isinstance(v, str) else json.dumps(v))}" for k, v in rest)
    say = lambda **q: ask("sculpt", sculpture=name, **q); new = name not in names()
    if start and not new: raise Problem("start", f"{name} is already begun. Change it with set, or choose another name for a new one")
    doc = read(name) if not new else json.loads(json.dumps(PERSON if start == "person" else BLANK)); touched = []
    if change: doc, touched = merge(doc if not new or start == "person" else {"parts": {}}, change)
    wrong = checks(doc, touched); done = build(doc); mover = done.bones.mover if done.bones else None; can = mover.can() if mover else []; lead = next((n for n in ("wave", "flap", "walk", "look", "sway") if n in can), None)
    if move:
        if not mover: raise Problem("move", 'This has no bones to move. Give it some with set, such as {"bones": {"body": [[0, 0, 0], [0, 0, 20]]}}')
        try: mover.at(move, 0)
        except (ValueError, KeyError, TypeError) as e: raise Problem("move", str(e)) from None
    here.mkdir(parents=True, exist_ok=True); person = any(p.get("from") == "body" for p in doc["parts"].values())
    page = here/"sheet.png"; (moving(name, done, move, draw_fn=draw_fn) if move else sheet(name, done, near, draw_fn=draw_fn)).save(page); file.write_text(json.dumps(doc, indent=1)); lo, hi = (done.box.astype(float).round(1)+0.).tolist()
    answer = dict(sculpture=name, look=str(page), size_cm=dict(low=lo, high=hi), parts={n: list(strokes(p)) for n, p in doc["parts"].items()}, can=can, move=say(move=lead) if lead else None, joints={l.name: len(l.joints) for l in done.bones.limbs} if mover else {}, file=str(file))
    touched += [w["at"] for w in wrong if "at" in w][:1]
    n, k = touched[-1] if touched and touched[-1][1] in strokes(doc["parts"].get(touched[-1][0], {})) else next(((n, k) for n, p in doc["parts"].items() for k in strokes(p)), (None, None)); example = {"measures": {"jaw": .95}, "hair": {"length": 22}} if person else {"body": {"head": {"add": "ball", "at": [0, -9, 32], "size": 7, "soft": 2}}} if (new and not change) or not n else {n: {k: doc["parts"][n][k]}}
    closer = say(near="face" if person else next(iter(doc["parts"])))
    if new and not change:
        if start == "person": do = "Look at the sheet: a dressed person from every side. Say who this one is with `change`: measures shape the body and face, hair, eyes and clothes are parts, and any stroke you name on skin sculpts it further. If it is already right, run `next`."
        else: do = "Look at the sheet: one ball on rulers in centimetres. Say what you are making as parts with named strokes and send them with `change`, big shapes first. Send `body: {\"middle\": null}` once yours stands."
        return dict(step="1 of 3: block it in", do=do, change=say(set=example), closer=closer, next=say(near="face") if person else say(set=example), ready=False, words={**WORDS, **({"measures": ", ".join(human.MEASURES)+". 1 is usual, male and muscle start at 0"} if person else {})}, **answer)
    if wrong:
        return dict(step="2 of 3: put these right", do="; ".join(w["say"] for w in wrong[:4])+". Look at the sheet, then send better numbers with `change`. If it is meant that way, run `next`.", change=say(set=example), closer=closer, next=ask("render", scene=film(name, done), quality="film"), ready=False, words=WORDS, **answer)
    use = {"json": {"shape": "sculpture", "sculpture": name, **({"do": move or lead} if lead else {}), "material": "any"}, "python": f's.sculpt("{name}", (0, 0, 0)'+(f", do={move or lead!r}" if lead else "")+")"}
    if move:
        points = {n: q["points"] for n, q in boned(doc)[0].items() if q.get("as") in ("leg", "arm", "wing", "tail", "head", "neck")}; n, p = next(iter(points.items()), ("body", [[0, 0, 0, 5], [0, 0, 20, 5]]))
        return dict(step="3 of 3: it moves", do="Look at the sheet: its bones in yellow, then four moments of the move. If a limb bends in the wrong place, send its points with `change`, null to take a bone away. Try any move in `can`. When it looks right, `next` films it.",
                    change=say(set={"bones": {n: [[round(float(v), 1) for v in q] for q in p]}}), closer=closer, next=ask("render", scene=film(name, done, move), quality="film"), ready=True, words=WORDS, use=use, **answer)
    return dict(step="3 of 3: it stands", do="Look at the sheet from every side. Work on with `change`: big shapes, then smaller ones, then colour. Use `closer` with any part or [x, y, z, width] to see detail. "+("It has bones: run `move` to see it "+lead+", or name any move in `can`. " if lead else "")+"When it looks right, `next` films it.",
                change=say(set=example), closer=closer, next=ask("render", scene=film(name, done), quality="film"), ready=True, words=WORDS, use=use, **answer)


def film(name, done, do=None):
    """The camera goes around it, or along with it while it moves. Saved as a scene to render or edit."""
    from .agent import save
    at, wide = frame(done, None); long = 6 if do else 8; s = scene(name, done, 25, 5, [*at, wide*1.25] if do else None, aspect="wide", fov=20., bright=2.3, ambient=.2, duration=long); eye, aim = (np.array(s["camera"][k]) for k in ("eye", "target")); keys = {"eye": [], "target": []}
    if do: s["objects"][name]["do"] = do
    if not done.doc.get("floats"):                                       # a floor in the sun, so feet have something to stand on
        a = np.radians(-23); s["light"] = {"direction": np.round([np.sin(a)*.72, -np.cos(a)*.72, .69], 4).tolist(), "power": 2.7, "ambient": .3, "fog": 0}; wide_ = round(float(wide)*.01*30, 3)
        s["materials"]["floor"] = {"color": "#8c9a98", "roughness": .95}; s["objects"]["ground" if name != "ground" else "floor"] = {"shape": "box", "material": "floor", "position": [0, 0, -.1], "scale": [wide_, wide_, .1], "casts_shadow": False}
    for t in np.linspace(0, long, 24*(1 if do else 2)+1):
        a = np.radians(-50*t/long if do else 360*t/long); c, n = np.cos(a), np.sin(a); v = eye-aim; go = done.bones.mover.at(do, t, None, 1)[1]*[1, 1, 0] if do else 0
        for k, p in (("eye", aim+[c*v[0]-n*v[1], n*v[0]+c*v[1], v[2]]+go), ("target", aim+go)): keys[k].append([round(float(t), 4), np.round(p, 4).tolist()])
    s["tracks"] = {f"camera.{k}": v for k, v in keys.items() if do or k == "eye"}
    return save(s)
