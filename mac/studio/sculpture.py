"""Sculptures: anything made of named parts, and the one command that guides an agent through it.

    {"parts": {"body": {"color": "#7a8f5a", "belly": {"add": "ball", "at": [0, 0, 20], "size": [9, 12, 10]},
                        "neck": {"add": "limb", "path": [[0, -8, 26, 4], [0, -16, 40, 3]], "soft": 3}},
               "eyes": {"eye": [2.4, -19, 44], "size": 1.1, "color": "#c98a1b", "mirror": true}}}

A part is made in one of four ways. Named strokes sculpt it (clay.py), `worn` hangs it as cloth on other
parts, `grow` covers a part in hair or fur, and `eye` sets eyes. `from` starts a part from ready strokes,
such as a person's body. Lengths are centimetres: x to the right of the front view, y away, z up."""
import hashlib
import json
import os
import re
import shlex
from copy import copy
from functools import lru_cache, partial
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.sparse import coo_matrix, csr_matrix, diags
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree

from . import bones as bones_, clay as clay_, faces, human, match as match_, rig, shapes as shapes_, hair as strands, whole as whole_, haircut, hairwords, tress
from .bones import BIND, FACE, Bent, Binding, lumps, outer, smooth, told
from .clay import LOOKS, VERBS, VIEWS, Clay, Skin, creased, held, keep, normals, pieces, sound, read as fetch
from .crew import each, hands
from .figures import font
from .moves import listed
from .once import reads
from .pictures import opened
from .schema import MADE, Problem, validate
from .threads import batches, together
from . import face as features, head
from .sculpt import Figure, indices, rotate
from .shared import alone, drop, put, said

ROOT = Path(__file__).resolve().parents[2]
HOME, SHIPPED = ROOT/"takes/sculptures", ROOT/"examples/sculptures"
NAME = r"[a-z0-9][a-z0-9_-]{0,39}"
READY = {"body": human.body, "suit": human.suit, "shirt": human.shirt, "tank": human.tank, "jeans": human.jeans, "shorts": human.shorts, "shoes": human.shoes, "teeth": human.teeth}
GROWN = ("hair", "brows", "lashes", "beard", "fur")
CODE, FIT = (hashlib.sha1(b"".join(Path(q).read_bytes() for q in made)).hexdigest() for made in ((__file__, features.__file__, head.__file__, *(m.__file__ for m in (bones_, clay_, faces, human, rig, strands, haircut, tress, hairwords)), ROOT/"mac/metal/Clay.cpp"), (match_.__file__,)))      # what is kept is made again when any of these says something else
PROBE = np.stack(np.meshgrid(np.linspace(-40, 40, 9), np.linspace(-20, 20, 7), np.linspace(0, 190, 24), indexing="ij"), -1).reshape(-1, 3)      # where a change of shape is looked at to know it again
PLAIN = {"look", "made", "color", "from", "worn", "slack", "stiff", "gap", "grow", "on", "length", "part", "wave", "sweep", "volume", "count", "lie", "width", "vane", "spread", "curl", "bun", "ponytail", "locks", "guides", "loose", "drawn", "streaks",
         "eye", "lids", "size", "iris", "gaze", "pupil", "mirror", "roughness", "metalness", "grain", "finest", "coarse", "whole"}
FEATURES = {"mouth", "lips", "curve", "teeth", "blink", "brow"}      # settings of what a face moves. Strokes may still go by these names
SKINS = (*LOOKS, "matte", "metal", "gloss")
PERSON = {"measures": {"jaw": 0.97, "cheeks": 1.05, "full": 0.45, "nose": 0.88, "lips": 1.1, "build": 1.0, "waist": 0.97, "hips": 1.0, "shoulders": 0.9, "bust": 1.0, "smile": 0.16, "oil": 1.5}, "proportions": {"legs": 1.03}, "parts": {
    "skin": {"from": "body", "look": "skin", "color": "#c98a6a"}, "eyes": {"eye": [3.12, -7.0, human.EYES], "iris": .6, "color": "#4a4026", "mirror": True},
    "hair": {"grow": "hair", "on": "skin", "color": "#2b1e18", "length": 27, "ponytail": [0, 10.2, 158.2], "part": 0, "wave": .95}, "brows": {"grow": "brows", "on": "skin", "color": "#35261d", "volume": 1.15}, "lashes": {"grow": "lashes", "on": "skin", "color": "#3a281e"},
    "shirt": {"from": "tank", "look": "cloth", "color": "#1c2233", "worn": ["skin", "jeans"], "slack": .985, "stiff": 4., "gap": .22},
    "jeans": {"from": "shorts", "look": "cloth", "color": "#3f4d5e", "worn": ["skin"], "slack": 1.02, "stiff": 2., "gap": .25}, "shoes": {"from": "shoes", "look": "leather", "color": "#e4e0d8"}}}
TONE = "#dab19b"                                                         # the skin that the colours of lips, lids and blush were mixed for
BLANK = {"parts": {"body": {"look": "matte", "color": "#b8a48c", "middle": {"add": "ball", "at": [0, 0, 15], "size": [12, 12, 15]}}}}
WORDS = {"verbs": "add, cut and keep shape it; swell, crease and rough work its surface, rough with grain size and kind smooth, fine, folds or plates (scales, cobbles); paint colours it; hollow leaves a wall of so many cm; turned spins an outline and rail draws one along a path; open and hold are for a worn part",
         "shapes": "ball at size turn | limb path [[x,y,z,radius],...] | block at size round | loft rows [[z, half width, front y, back y],...] | plate outline thick | web paths thick sag, a skin stretched over two or more lines | plane at away | wrap of out",
         "options": "soft blends, edge makes the line where two shapes meet a bevel, round, seam or bead soft cm wide, repeat {count, step, turn} makes rows, rings and spirals, mirror repeats it on the other side, on front/back/left/right/top/bottom draws points as [across, up] and finds the surface, width and strength fade it, color and look change it",
         "parts": "look is "+", ".join(SKINS)+". made instead is any material of a scene, such as rust or {\"like\": \"oak\", \"wish\": \"old\"}, for a part or one stroke. eye [x,y,z] sets eyes with their own lids (lids from 0 bare to 1 shut, iris is its size, gaze [right, up] in degrees), grow fur, hair or beard covers a part, worn [part] hangs cloth on it",
         "match": "match {name: {picture: file, box: [left, top, right, bottom], points: {place: [x, y]}, edges: [[[x, y], ...]], paint: true}} shapes it until every named place lies where the picture has it, over several pictures at once, then takes their colours. A picture named body shows the whole figure: mark its joints, name the limb of each edge, and it takes the pose, proportions, flesh and colours from there. More views of the same stance get \"same\": \"body\" and \"from\": right, back, left or degrees. spots {name: [x, y, z]} names places of your own, and whole: true keeps a hard part such as glasses from bending",
         "shift": "shift {place: [x, y, z]} sends named places of the face, or spots of your own, that many centimetres from where they are, and all between them follows smoothly on both sides. The best way to change a face: {\"chin\": [0, -0.3, 0.2], \"left eye outer\": [0.3, 0, 0.1]}",
         "shapes": "shapes {smile: {shift, push, tint}} are other forms it can take, measured from this one. A scene blends them with \"shapes\": {\"smile\": 0.8} on the object, or with a track",
         "push": "push {name: {at, size, soft, move, grow, turn, mirror}} moves or grows a region of everything that is there, to match a face or a drawing",
         "pose": "in a scene, left_arm {at [x,y,z], palm, fingers, grip} puts a hand there and left_leg {at} a foot; a list of {at seconds, hold, pose} goes from pose to pose"}


MATCH = 'Name a picture and mark places in it, in its pixels: {"face": {"picture": "/path/face.jpg", "points": {"chin": [580, 898], "left eye outer": [747, 644]}, "edges": [[[410, 755], [500, 850], [580, 898]]]}}. With "paint": true it also takes the colours of the picture. Under the name body, or with "shows": "body", mark the joints of the whole figure instead, with edges by limb: {"left_leg": [[[478, 744], [466, 856]]]}'


SHIFT = 'Send named places somewhere, in centimetres from where they are, such as {"chin": [0, -0.4, 0.2], "left eye outer": [0.3, 0, 0.1]}. y goes away, so forward is minus. The other side follows'


def eyes_open(doc, made, m, shape, views):
    """What is still off at the eyes once a face has its shape. A smooth change cannot open an eye by two millimetres, and that is what a likeness hangs on."""
    home = places(doc, made, m); sum_ = {}
    for k, v in views.items():
        w = max(float(v.turn[1][1]), 0)**4
        for n, px in (doc["match"][k].get("points") or {}).items():
            if " eye " in n and n in home and w > .05: x, y = (v(shape(home[n]))[0]-px)/np.exp(v.v[3]); a = sum_.setdefault(n, [0., 0.]); a[0] = a[0]+w*(y*v.turn[2]-x*v.turn[0]); a[1] += w
    return {n: np.clip(a/w, -.4, .4).tolist() for n, (a, w) in sum_.items()}


def sent(doc, made, m, shape, views=None):
    """The smooth change that takes named places where `shift` sends them, after what the pictures did."""
    go = {**(eyes_open(doc, made, m, shape, views) if shape and views and person(doc) else {}), **(doc.get("shift") or {})}
    if not go: return None
    home = places(doc, made, m); odd = [k for k in go if k not in home]
    if odd: raise Problem("set.shift", f"No place called {', '.join(odd)}. There are: {', '.join(home) or 'none, name some with spots'}")
    at = {k: shape(v)[0] if shape else v for k, v in home.items()}; p = made[main(doc, made)][0].astype(float)[::3]; return match_.shifted(shape(p) if shape else p, at, go)


def pushes(doc):
    """What pushes everything that is already there, as a mover of points, or nothing. Each push takes hold of an
    egg `at` with `size`, lets go over `soft`, and moves, grows or turns what it holds. One after the other."""
    held = []
    for n, q in (doc.get("push") or {}).items():
        try:
            at, size = np.array(q["at"], float), np.broadcast_to(np.array(q.get("size", 1.), float), 3); soft = float(q.get("soft", size.min())); go = np.array(q.get("move", (0, 0, 0)), float)
            A = clay_.frame(q.get("turn")) @ np.diag(np.broadcast_to(np.array(q.get("grow", 1.), float), 3))
            if at.shape != (3,) or go.shape != (3,) or size.min() <= 0 or soft <= 0 or np.linalg.det(A) <= 0: raise ValueError
        except (KeyError, TypeError, ValueError): raise Problem(f"push.{n}", 'A push looks like {"at": [3, -9, 150], "size": 2, "soft": 2, "move": [0, 0, 0.4]}, with grow for size and turn in degrees') from None
        M = np.diag([-1., 1, 1]); held.append([(at, size, soft, A, go)]+([(at*[-1, 1, 1], size, soft, M @ A @ M, go*[-1, 1, 1])] if q.get("mirror") else []))
    if not held: return None
    def one(p, at, size, soft, A, go):
        v = p-at; far = np.linalg.norm(v/size, axis=1); w = 1-smooth(0, soft, (far-1)*np.linalg.norm(v, axis=1)/np.maximum(far, 1e-6)); hit = np.flatnonzero(w > 0); out = np.zeros_like(p); out[hit] = w[hit, None]*(v[hit] @ (A-np.eye(3)).T+go); return out
    def move(p):
        p = np.asarray(p, float).reshape(-1, 3)
        for sides in held: p = p+sum(one(p, *q) for q in sides)         # both sides at once, so the middle stays in the middle
        return p
    return move


def matched(doc, made, m):
    """The change of shape that its pictures ask for, how each picture sees it, and what is still off. Kept once solved."""
    todo = {k: q for k, q in (doc.get("match") or {}).items() if whole_.shows(k, q) == "face"}
    if not any(len(q.get("points") or {}) >= 5 or q.get("read") for q in todo.values()): return None, {}, {}
    p, n = made[main(doc, made)][:2]; home = places(doc, made, m)
    for k, q in todo.items():
        odd = [v for v in q.get("points") or {} if v not in home]
        if odd: raise Problem(f"set.match.{k}.points", f"No place called {', '.join(odd)}. "+("Open the mouth first with measures {\"smile\": 0.6}. " if any("mouth" in v for v in odd) and not m.get("smile") else "")+f"There are: {', '.join(home)}")
    told = json.dumps([{k: [q.get("points"), q.get("edges"), *([q["read"]] if q.get("read") else [])] for k, q in todo.items()}, {k: np.round(v, 3).tolist() for k, v in home.items()}, len(p), Path(match_.__file__).stat().st_mtime_ns]); kept = held(hashlib.sha1(("match"+told).encode()).hexdigest()[:20])
    try: got = {k: np.load(kept/f"{k}.npy") for k in ("c", "w", "k", "v")}; text = json.loads((np.load(kept/"text.npy")).tobytes().decode())
    except (OSError, ValueError, EOFError):
        skin = ~((np.abs(p[:, 0]) > 6.4) & (p[:, 1] > -2.4) & (p[:, 2] > 144)) if person(doc) else slice(None); shape, views, off = match_.meet(todo, home, (p[skin], n[skin])); a = next(iter(views.values())); text = [list(views), off, a.far, a.mid.tolist()]
        got = {"c": shape.c, "w": shape.w, "k": shape.k, "v": np.array([v.v for v in views.values()])}; keep(kept, {**got, "text": np.frombuffer(json.dumps(text).encode(), "u1")})
    shape = match_.Shape(got["c"], got["w"]); shape.k = got["k"]; far, mid = text[2], np.array(text[3])
    if person(doc): chin = home["chin"]; h = float(chin[2]-shape(chin)[0, 2]); shape.up = (h, chin[2]-9, chin[2]); mid = mid+[0, 0, h]      # a longer face makes a taller head, not a shorter neck
    return shape, {k: match_.View(v, far, mid) for k, v in zip(text[0], got["v"])}, text[1]


def tinted(doc, made, shape, views, known=()):
    """The parts in the colours their pictures show, kept once worked out."""
    todo = {k: q for k, q in (doc.get("match") or {}).items() if q.get("paint") and k in views and q.get("picture")}
    if not todo: return made
    for k, q in todo.items():
        if not Path(q["picture"]).expanduser().is_file(): raise Problem(f"set.match.{k}.picture", f"No picture at {q['picture']}")
    pick = {n for q in todo.values() for n in (q["paint"] if isinstance(q["paint"], list) else [n for n in made if n in doc["parts"] and "eye" not in doc["parts"][n] and doc["parts"][n].get("grow") != "lashes" and doc["parts"][n].get("from") != "teeth" and n != "glasses"])}
    told = json.dumps([doc["match"], doc["parts"], doc.get("measures"), doc.get("spots"), sorted(pick), list(known), [Path(q["picture"]).expanduser().stat().st_mtime_ns for q in todo.values()], {n: len(q[0]) for n, q in made.items()}, CODE, Path(match_.__file__).stat().st_mtime_ns]); kept = held(hashlib.sha1(("tint"+told).encode()).hexdigest()[:20]); lead = main(doc, made)
    try: got = {n: np.load(kept/f"{n}.npy") for n in json.loads(np.load(kept/"text.npy").tobytes().decode())}
    except (OSError, ValueError, EOFError):
        images = {k: (np.asarray(opened(Path(q["picture"]).expanduser()).convert("RGB"), "f4")/255)**2.2 for k, q in todo.items()}; home = places(doc, made, human.settled({**human.MEASURES, **doc.get("measures", {})})); at = np.array([z for q in todo.values() for z in [*(home[k] for k in q.get("points") or () if k in home), *(q.get("read") or {}).get("at", ())]], float); at = shape(at)
        got = match_.colours(images, views, {n: (made[n][0], made[n][1], made[n][2][:, :3], float(made[n][2][0, 5])) for n in made if n in pick or n == lead}, shape, {k: np.array([*(q.get("points") or {}).values(), *(q.get("read") or {}).get("to", ())], float) for k, q in todo.items()}, (at.min(0)+at.max(0))/2, match_.spread(at), lead, [n for n in made if doc["parts"].get(n, {}).get("grow") == "brows"], known, before={n: pushed(q, match_.Mover(shape), whole=doc["parts"].get(n, {}).get("whole"))[0] for n, q in made.items() if n == "glasses" and n not in pick}); got = {n: c for n, c in got.items() if n in pick}
        if person(doc) and lead in got: size = human.settled({**human.MEASURES, **doc.get("measures", {})})["nose"]; far = np.linalg.norm((np.abs(made[lead][0]*[1, 0, 0])+made[lead][0]*[0, 1, 1]-[.54*size, -10.3, human.EYES-3.95])/[.27, .48, .31], axis=1); got[lead] = got[lead]*(1-.9*(1-smooth(.8, 1.3, far)))[:, None].astype("f4")      # no picture lights the inside of a nose
        keep(kept, {**got, "text": np.frombuffer(json.dumps(list(got)).encode(), "u1")})
    out = dict(made)
    for n, c in got.items(): s = made[n][2].copy(); s[:, :3] = c; out[n] = (*made[n][:2], s, *made[n][3:])
    return out


def traced(doc, made, m, drawn):
    """Hair drawn on a picture, laid on the head: sheets of lines in centimetres, before anything was matched or pushed."""
    shape, views, _ = matched(doc, made, m); out = []; skin = made[main(doc, made)][0].astype(float); middle = np.array([0, .2, human.EYES+2.6]); head = skin[(skin[:, 2] > middle[2]-15) & (np.linalg.norm(skin-middle, axis=1) < 15)][::7]; head = shape(head) if shape else head
    for i, q in enumerate(drawn):
        try:
            lines = [np.array(l, float) for l in q["lines"]]; view = q.get("in"); lift = np.atleast_1d(np.array(q.get("lift", .5), float))
            if view is None: flat = [l for l in lines if l.shape[1] == 3]; out.append({**q, "lines": flat, "middle": middle}); continue
            if view not in views: raise Problem(f"set.hair.drawn[{i}].in", "Name a picture of `match` with at least five points. Here now: "+(", ".join(views) or "none"))
            laid = []
            for l in lines:
                l = match_.even(l, np.linalg.norm(np.diff(l, axis=0), axis=1).sum()/11); up = np.interp(np.linspace(0, 1, len(l)), np.linspace(0, 1, len(lift)), lift); p = match_.lay(views[view], l, head, middle, up); laid.append(match_.unshaped(shape, p))
            out.append({**q, "lines": laid, "middle": middle})
        except (KeyError, IndexError, TypeError, ValueError): raise Problem(f"set.hair.drawn[{i}]", 'Drawn hair looks like {"in": "face", "lines": [[[419, 160], [395, 133], [345, 166]], [[416, 160], [400, 149], [351, 189]]], "lift": [0.4, 1.4, 0.6]}, each line from root to tip in pixels of that picture') from None
    return out


def person(doc): return next((n for n, p in doc["parts"].items() if p.get("from") == "body"), None)
def main(doc, made): return person(doc) or max((n for n in made if not doc["parts"].get(n, {}).get("grow")), key=lambda n: float(np.prod(np.ptp(made[n][0], axis=0))))


def places(doc, made, m):
    """Named places a picture can be marked with: those of a face, and any the sculpture names itself."""
    out = (head.marks(made[person(doc)][0]) if "who" in doc else human.spots(made[person(doc)][0], m)) if person(doc) else {}
    return {**out, **{k: np.array(v, float) for k, v in (doc.get("spots") or {}).items()}}


def pushed(q, move, eyes=(), whole=False, piece=None):
    """A mesh after the pushes. Its normals turn with it. Hair is read from a grid, and eyes stay round."""
    p, n = q[0], q[1]
    if eyes:
        near = np.argmin([np.linalg.norm(p-a, axis=1) for a, _ in eyes], 0); out, m = p.astype("f4").copy(), n.copy()
        for k, (a, r) in enumerate(eyes): A, b = move.ball(a, [0, -r, 0]); i = near == k; out[i] = p[i] @ A.T+b; v = n[i] @ A.T; m[i] = v/np.linalg.norm(v, axis=1, keepdims=True)
        return (out, m, *q[2:])
    if whole:                                                            # a hard thing keeps its shape: the best turn, size and step for all of it
        a = p[::max(1, len(p)//4000)].astype(float); b = move(a); ca, cb = a.mean(0), b.mean(0); u, z, v = np.linalg.svd((b-cb).T @ (a-ca)); f = np.diag([1, 1, np.sign(np.linalg.det(u @ v))]); R = u @ f @ v; k = (z*np.diag(f)).sum()/((a-ca)**2).sum()
        return (((p-ca) @ R.T*k+cb).astype("f4"), (n @ R.T).astype("f4"), *q[2:])
    if len(p) > 1500000 and -11.9 < q[2][0, 5] < -10.9: return (*move.many(p, n), *q[2:])
    if piece is not None: k = next(i for i, v in enumerate(move.steps) if isinstance(v, match_.Build)); q = pushed(q, match_.Mover(*move.steps[:k])) if k else q; return pushed((move.steps[k](q[0], piece).astype("f4"), *q[1:]), match_.Mover(*move.steps[k+1:]))
    new = move(p); hit = np.flatnonzero(np.abs(new-p).max(1) > 1e-7)
    if not len(hit): return q
    e = .02; m = n.copy(); hairy = len(q[2]) and -11.9 < q[2][0, 5] < -10.9
    def turned(i):
        i = hit[i]; J = np.stack([(move(p[i]+np.eye(3)[k]*e)-new[i])/e for k in range(3)], 2)
        v = np.einsum("nij,nj->ni", J if hairy else np.linalg.inv(J).transpose(0, 2, 1), n[i]); m[i] = v/np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)      # a hair's normal is the way it runs
    together(turned, batches(len(hit))); return (new.astype("f4"), m, *q[2:])


def has(part, k):
    """Whether a part has one of these settings, and not a stroke that is called the same."""
    return k in part and not isinstance(part[k], dict)


def named(doc, old=None):
    """Before materials a stroke could be called made. Keep its place and remember its new name for edits."""
    parts = dict(doc["parts"]); renamed = dict(doc.get("renamed", {}))
    for n, p in parts.items():
        if not isinstance(p, dict) or "made" not in p: continue
        q, was = p["made"], (old or {}).get(n, {})
        stroke = isinstance(q, dict) and any(v in q for v in (*VERBS, "open", "hold", "strokes"))
        edit = old and n in renamed and "made" not in was
        if not stroke and not (edit and (q is None or isinstance(q, dict) and not {"like", "piece"} & q.keys())): continue
        name = renamed.get(n)
        if not name:
            name = "made_"
            while name in p or name in was: name += "_"
        if name in p: raise Problem(f"set.{n}", f"Use {name} alone for the stroke once called made")
        if q is None: renamed.pop(n, None)
        else: renamed[n] = name
        parts[n] = {name if k == "made" else k: v for k, v in p.items()}
    return {**doc, "parts": parts, "renamed": renamed} if renamed or "renamed" in doc else doc


def material(where, those):
    """Say what is wrong with what a part and its strokes are made of, however deep in groups."""
    if those.get("made") is not None: validate(those["made"], MADE, where+".made")
    for k, v in [(k, v) for k, v in those.items() if isinstance(v, dict) and k != "made"]+[(f"strokes[{i}]", v) for i, v in enumerate(those["strokes"] if isinstance(those.get("strokes"), list) else ()) if isinstance(v, dict)]: material(f"{where}.{k}", v)


def plain(part): return PLAIN | haircut.FIELDS if part.get("grow") == "hair" else PLAIN


def strokes(part): return {k: v for k, v in part.items() if isinstance(v, dict) and k not in plain(part)}


def fits(v, *shapes):
    """Whether something is a finite number, for (), or a list of so many."""
    try: a = np.asarray(v)
    except ValueError: return False
    return a.dtype.kind in "biuf" and a.shape in shapes and bool(np.isfinite(a).all())


# What a setting of a part takes: the least it can be, or how many numbers.
LEAST = {"length": 0, "lips": 0, "teeth": 0, "curve": -1, "count": 1, "size": .01, "iris": .01, "width": 0, "spread": 0, "vane": 0, "slack": .1, "stiff": .001, "gap": 0, "finest": 0, "coarse": .001, **dict.fromkeys(("lids", "part", "wave", "sweep", "volume", "curl", "loose", "streaks", "roughness", "metalness", "grain", "pitch", "hairline", "recession", "lift"), -1e9), **dict.fromkeys(("wet", "clump", "blunt", "grey", "density", "thickness", "shaved", "fade", "strip", "layers", "rows"), 0)}
MANY = {"eye": (3, "[x, y, z]"), "brow": (3, "the middle of the brow as [x, y, z]"), "gaze": (2, "[right, up] in degrees"), "lie": (3, "the way it falls as [x, y, z]"), "ponytail": (3, "where it is tied as [x, y, z]")}


def settings(n, p):
    """Say what is wrong with the settings of a part."""
    if not isinstance(p.get("on", ""), str): raise Problem(f"set.{n}.on", "Name the one part it goes on")
    if has(p, "mouth") and p["mouth"] is not True and not fits(p["mouth"], (3,)): raise Problem(f"set.{n}.mouth", "Give the middle of the lips as [x, y, z], or true for a person's own lips")
    if has(p, "blink") and ("eye" not in p or not isinstance(p["blink"], bool) or p["blink"] and p.get("lids", .3) <= 0): raise Problem(f"set.{n}.blink", "blink: true goes on an eye that has lids")
    for k, v in p.items():
        if k in FEATURES and isinstance(v, dict): continue
        if k in LEAST and not (fits(v, ()) and v >= LEAST[k]): raise Problem(f"set.{n}.{k}", f"{k} is a number"+(f" from {LEAST[k]:g}" if LEAST[k] > -1e9 else "")+f", not {json.dumps(v)}")
        if k in MANY and (v or k == "eye") and not fits(v, (MANY[k][0],), *([(4,)] if k == "ponytail" else [])): raise Problem(f"set.{n}.{k}", f"Give {k} as {MANY[k][1]}")
    if (v := p.get("bun")) and not all(fits(b, (4,)) for b in (v if isinstance(v, list) and isinstance(v[0], list) else [v])): raise Problem(f"set.{n}.bun", "Give a bun as [x, y, z, size], or several in a list")
    for i, v in enumerate(p.get("locks") or ()):
        if not isinstance(v, list) or len(v) < 2 or not all(fits(q, (3,), (4,)) for q in v) or v[0][:3] == v[-1][:3]: raise Problem(f"set.{n}.locks[{i}]", "A lock is a line of two or more points [x, y, z, radius] from root to tip")
    for i, v in enumerate(p.get("guides") or ()):
        if not isinstance(v, list) or len(v) < 2 or not all(fits(q, (3,)) for q in v) or any(a == b for a, b in zip(v, v[1:])): raise Problem(f"set.{n}.guides[{i}]", "A guide is a line of two or more points [x, y, z] from root to tip")
    if "made" in p and not solid(p): raise Problem(f"set.{n}.made", "Only a part with a shape of its own is made of something. Eyes, mouths, hair and fur take a color")
    if p.get("grow") == "hair" and p.get("length", 1) == 0 and not any(p.get(k) for k in ("bun", "ponytail", "tie", "like", "locks", "guides", "drawn")): raise Problem(f"set.{n}.length", "Hair of no length is no hair. Give it a length, or take the part away with null")


def expand(doc):
    """Every part in full, checked, with people always wearing at least the fitted suit."""
    m = dict(human.MEASURES)
    for k, v in doc.get("measures", {}).items():
        if k not in m: raise Problem("measures", "Choose "+", ".join(m))
        if not fits(v, ()): raise Problem(f"set.measures.{k}", f"A measure is a number, 1 as usual, not {json.dumps(v)}")
        m[k] = float(np.clip(v, 0, 1.6))
    for k, v in (doc.get("spots") or {}).items():
        if not fits(v, (3,)): raise Problem(f"set.spots.{k}", "Give a place as [x, y, z] in centimetres")
    for k, v in (doc.get("pose") or {}).items():
        if not isinstance(v, dict) and not fits(v, (3,), (3, 3)): raise Problem(f"set.pose.{k}", "Give three turns in degrees, such as [0, 0, 20]")
    for k, q in (doc.get("match") or {}).items():
        if (v := q.get("box")) and not (fits(v, (4,)) and v[0] < v[2] and v[1] < v[3]): raise Problem(f"set.match.{k}.box", "Give the part of the picture to look at as [left, top, right, bottom] in its pixels")
        for w, v in (q.get("points") or {}).items():
            if not fits(v, (2,)): raise Problem(f"set.match.{k}.points.{w}", "Mark a place as [x, y] in pixels of the picture")
    m = human.settled(m)
    parts = {n: dict(p) for n, p in doc["parts"].items()}; people = [n for n, p in parts.items() if p.get("from") == "body"]
    if people and not ((have := {p.get("from") for p in parts.values()}) & {"shirt", "tank"} and have & {"jeans", "shorts"}): own = parts.get("suit", {}); parts["suit"] = {"from": "suit", **({} if "made" in own else {"look": "cloth", "color": "#5c6470"}), **own}
    if any(has(p, "mouth") and p["mouth"] is True for p in parts.values()):
        if not people: raise Problem("set.mouth", "Only a person has lips of its own. Give the middle of the lips as [x, y, z]")
        m["open"] = 0.                                                   # the mouth is shut until it speaks, and brings its own teeth
    if people and human.parted(m): parts.setdefault("teeth", {"from": "teeth", "look": "gloss", "color": "#e8e2d6"})
    for n, p in parts.items():
        odd = [k for k, v in p.items() if k not in plain(p) and k not in FEATURES and not isinstance(v, dict)]
        if odd: raise Problem(f"set.{n}.{odd[0]}", "A stroke is an object such as {\"add\": \"ball\", \"at\": [0,0,10], \"size\": 4}. Settings of a part are "+", ".join(sorted(plain(p) | FEATURES)))
        taken = [k for k in p if k in PLAIN and k != "made" and isinstance(p[k], dict) and not (p.get("grow") == "hair" and k in ("tie", "fringe"))]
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
                if (k == "worn" or "grow" in p) and not solid(parts[q]): raise Problem(f"set.{n}.{k}", f"{q} has no shape to go on. Choose "+(", ".join(v for v in parts if v != n and solid(parts[v])) or "a part made of strokes"))
        if "grow" in p and not any(map(solid, parts.values())): raise Problem(f"set.{n}.on", f"There is nothing for {n} to grow on. Make a part with strokes first")
        settings(n, p); material(f"set.{n}", p)
    def laid(n, over=()):
        if n in over: raise Problem(f"set.{n}.worn", " is worn on ".join((*over[over.index(n):], n))+", which goes round in a circle. Take one of them out of `worn`")
        for k in under(parts[n]): laid(k, (*over, n))
    for n in parts: laid(n)
    return parts, m


def solid(part):
    """Whether a part has a shape of its own that others can go on."""
    return "grow" not in part and "eye" not in part and not has(part, "mouth")


def host(parts, n):
    """The part that something grows on."""
    return parts[n].get("on") or next(k for k, q in parts.items() if solid(q))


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


@lru_cache(maxsize=16)
def skin(text):
    """What finds the front of a part before a mouth is cut into it."""
    parts, m, n = json.loads(text); full = shapes(parts, m); c = Clay(full); return lambda q: np.asarray(c.snap(n, VIEWS["front"], np.asarray(q)[:, [0, 2]]))


def mouth(parts, n, m):
    """The mouth a part makes, laid on the skin of the part it is on."""
    p = parts[n]
    if p["mouth"] is True: return faces.Mouth(p, m, True)
    try: return faces.Mouth(p, m, front=skin(json.dumps([{k: q for k, q in parts.items() if not has(q, "mouth")}, m, host(parts, n)])))
    except ValueError as e: raise Problem(f"set.{n}.mouth", str(e)) from None


def cut_for(strokes, body):
    """Ready strokes for a body that goes by another name than skin."""
    return [{**s, **({"of": body} if s.get("of") == "skin" else {}), **({"strokes": cut_for(s["strokes"], body)} if "strokes" in s else {})} for s in strokes]


def bare(strokes):
    """Ready strokes without their colours, for what is made of one thing all over."""
    return [{k: bare(v) if k == "strokes" else v for k, v in s.items() if k not in ("color", "look")} for s in strokes if "paint" not in s]


def shapes(parts, m):
    """The strokes of every part that has a shape of its own, the ready ones and what eyes put on it included."""
    full = {}; body = next((n for n, p in parts.items() if p.get("from") == "body"), "skin")
    for n, p in parts.items():
        if not solid(p): continue
        ready = cut_for(READY[p["from"]](m), body) if p.get("from") else []
        if "made" in p: ready = bare(ready)
        elif p.get("from") == "body": ready = toned(ready, (np.asarray(Clay.tint(p.get("color", TONE)))/np.asarray(Clay.tint(TONE)))**.8)
        full[n] = {**{k: v for k, v in p.items() if k in plain(p)}, "strokes": ready+[dict(s, name=k) for k, s in strokes(p).items()]}
        if p.get("from") == "body": full[n].setdefault("finest", .03)
        if p.get("from") == "shoes": full[n].setdefault("finest", .05)
    for n, p in parts.items():
        home = p.get("on") or next((k for k in full if not parts[k].get("worn")), None) if "eye" in p else None
        if home in full and parts[home].get("from") != "body" and p.get("lids", .3) > 0: full[home]["strokes"].append(lids(n, p))
    for n, p in parts.items():
        if has(p, "mouth") and (home := host(parts, n)) in full: full[home]["strokes"] += [{k: v for k, v in s.items() if (k, v) != ("look", "lip")} if "made" in parts[home] else s for s in mouth(parts, n, m).strokes(n)]
    return full


def clay(parts, m, fine=1., materials=None):
    """The parts that have a shape of their own, ready to be meshed."""
    try: return Clay(shapes(parts, m), fine, materials)
    except ValueError as e: raise Problem("set", str(e)) from None


def eyeball(at, size=1.24, iris=.6, color=(.105, .165, .185), gaze=(0, 0), steps=90):
    """An eye that looks down -y, with a clear front standing over the iris. `gaze` turns it right and up in degrees."""
    k = size/1.24; u = np.linspace(0, np.pi, steps)[:, None]**1.5/np.pi**.5; v = np.linspace(0, 2*np.pi, steps+7); d = np.stack(np.broadcast_arrays(np.sin(u)*np.cos(v), -np.cos(u), np.sin(u)*np.sin(v)), -1)
    r = size+.11*k*np.clip(1-(np.sin(u)*size/(iris*1.07))**2, 0, 1)*(u < 1.5); p = d*r[..., None]; h, w = p.shape[:2]; n = np.cross(np.gradient(p, axis=0), np.gradient(p, axis=1)); n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9)
    n = np.where((n*d).sum(-1, keepdims=True) < 0, -n, n); n[np.linalg.norm(n, axis=-1) < .5] = (0, -1, 0); s = np.zeros((h, w, 6), "f4"); s[..., :3] = color; s[..., 3] = np.where(d[..., 1] > 0, 9, d[..., 0]*size/iris); s[..., 4] = d[..., 2]*size/iris; s[..., 5] = LOOKS["eye"]
    a, b = np.radians(gaze); A = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]]); B = np.array([[1, 0, 0], [0, np.cos(b), np.sin(b)], [0, -np.sin(b), np.cos(b)]]); T = (A @ B).T
    return (p.reshape(-1, 3) @ T+at).astype("f4"), (n.reshape(-1, 3) @ T).astype("f4"), s.reshape(-1, 6), indices(h, w).astype("u4").ravel()


def under(part): return [q] if isinstance(q := part.get("worn") or [], str) else q


def over(parts, n):
    """What the hair of a part falls over."""
    return [host(parts, n), *(k for k, q in parts.items() if q.get("from") in ("shirt", "tank", "suit"))]


def prints(doc, parts, m, materials):
    """A name for each part as it is to be made. It changes with anything the part is made from: its own strokes and settings,
    those of every part it is worn on, grows on or wraps, and so on down. Whatever is kept goes by these."""
    full = shapes(parts, m); own = {}
    for n, p in parts.items():
        numbers = [materials[k] for k in clay_.materials({n: p})] if materials else ()
        own[n] = json.dumps([n, p, full.get(n), numbers], default=lambda v: np.asarray(v).tolist())
    def wraps(strokes): return [k for s in strokes for k in (*([s["of"]] if "of" in s else []), *wraps(s.get("strokes", ())))]
    def needs(n):
        p = parts[n]
        if p.get("grow") == "fur" or p.get("drawn") and not person(doc): return list(parts)      # it keeps clear of everything, or is laid on the largest
        return [*(wraps(full[n]["strokes"]) if n in full else ()), *under(p), *(over(parts, n) if p.get("grow") == "hair" else [host(parts, n)] if "grow" in p else ())]
    out = {}
    for n, p in parts.items():
        made = [n]
        for k in made: made += [q for q in needs(k) if q in parts and q not in made]
        grown = [[v["grow"], v.get("color")] for v in parts.values() if "grow" in v and v.get("on") == n]      # hair and fur shade the skin under them
        out[n] = hashlib.sha1(json.dumps([[own[k] for k in parts if k in made], n, grown, doc.get("measures"), doc.get("who"), CODE, *([doc.get("match"), doc.get("spots"), FIT] if p.get("drawn") else ())]).encode()).hexdigest()[:20]
    return out


def layers(parts, names):
    """The parts in the order they are put on."""
    deep = lambda n, seen=(): 1+max((deep(k, (*seen, n)) for k in (*under(parts[n]), *([parts[n]["on"]] if parts[n].get("on") else [])) if k in parts and k not in seen), default=0); return sorted(names, key=deep)


def settled(q, below, gap):
    """Bring a garment out of the cloth it is worn over, as that cloth came to hang."""
    p, n = q[0].copy(), q[1]; b, m = (np.concatenate([v[k] for v in below]) for k in (0, 1)); far, at = cKDTree(b).query(p, 5, workers=hands()); short = np.zeros(len(p))
    for k in range(5): v = p-b[at[:, k]]; up = (v*m[at[:, k]]).sum(1); same = (m[at[:, k]]*n).sum(1) > 0; aside = np.linalg.norm(v-m[at[:, k]]*up[:, None], axis=1); short = np.maximum(short, np.where(same & (aside < .6), np.clip(gap-up, 0, 3.), 0))
    t = q[3].reshape(-1, 3); e = np.concatenate((t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]])); A = csr_matrix((np.ones(2*len(e), "f4"), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), (len(p), len(p))); A = diags(1/np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A; wide = short
    for _ in range(24): wide = np.maximum(short, A @ wide)
    piece = lumps(q[3], len(p)); size = np.bincount(piece); small = (size <= .2*size.max())[piece]; cloth = np.flatnonzero(~small)
    push = n*wide[:, None]
    if small.any(): push[small] = push[cloth[cKDTree(q[0][cloth]).query(q[0][small], workers=hands())[1]]]
    p += push.astype("f4"); return (p, normals(p, t).astype("f4") if not small.any() else np.where(small[:, None], n, normals(p, t)).astype("f4"), *q[2:])


def boned(doc):
    """The bones of a sculpture in centimetres, by name, and how it stands. Nothing for a thing that has none."""
    parts, m = expand(doc); person = any(p.get("from") == "body" for p in parts.values())
    body = next((n for n, p in parts.items() if p.get("from") == "body"), None); given = {n: {**q, "of": body} for n, q in human.bones(m).items()} if person else {}
    try: out = {**given, **{n: q for n, q in rig.found(parts).items() if not person or any(w in q.get("of", "") for w in ("wing", "tail"))}}      # sleeves, straps and frames are worn: a person only grows what is called a wing or a tail
    except (KeyError, TypeError, ValueError, IndexError): out = given      # clay.py says what is wrong with a stroke
    out = rig.checked(doc.get("bones"), out)
    if not out:                                                          # a head by itself, or a thing with a face, has one bone to carry it
        face = next((q for p in parts.values() for q in ([p["mouth"]] if has(p, "mouth") else [p["brow"]] if has(p, "brow") else [p["eye"]] if p.get("blink") is True else ()) if q is not True), None)
        if face is None: return {}, None, None
        x, y, z = map(float, face); out = {"body": {"points": [[x, y+4, z-2, 2], [x, y+4, z+2, 2]]}}
    on = next((n for n, q in out.items() if q.get("as") == "head"), "body")
    for n, p in parts.items():
        if "eye" in p:
            for k in (1, -1) if p.get("mirror") else (1,):
                at = np.array(p["eye"], float)*[k, 1, 1]; r = float(p.get("size", 1.24)); out[("left_" if at[0] > .01 else "right_" if at[0] < -.01 else "")+n] = {"on": on, "as": "eye", "points": [[*at, r], [at[0], at[1]-r, at[2], r*.5]]}
                if p.get("blink") is True and parts[host(parts, n)].get("from") != "body": out[("left_" if at[0] > .01 else "right_" if at[0] < -.01 else "")+n+"_lid"] = {"on": on, "as": "lid", "shut": faces.lid(p, k)[0], "points": [[*at, r], [at[0], at[1]-1.1*r, at[2]+.4*r, r*.4]]}
        if has(p, "mouth"): out.update(mouth(parts, n, m).bones(n, on))
        spot, size = (p["brow"], float(p.get("size", 1.24))) if has(p, "brow") else ([3.3, -8.6, human.EYES+1.6], 1.24) if p.get("mouth") is True else (None, 0)
        if spot: out.update({side+(n if has(p, "brow") else "brow"): {"on": on, "as": "brow", "points": [[spot[0]*k, *spot[1:], size*.5], [spot[0]*k, spot[1]-size, spot[2], size*.3]]} for k, side in (((1, "left_"), (-1, "right_")) if abs(spot[0]) > .01 else ((1, ""),))})
    return out, human.stance(m) if person else None, human.palms(m) if person else None


def bound(doc, made, finishes):
    """Which bones move every point of every part. A part follows the bones that were found in it and what they grow
    on. One without bones goes with the part it sits on, and all that is worn or grown follows what is under it."""
    parts, m = expand(doc); bones, *_ = boned(doc); s = rig.skeleton(bones); c = clay(parts, m); own = [n for n in c.names if "/" not in n and not parts[n].get("worn") and parts[n].get("from") != "shoes"]
    for l in s.limbs:                                                    # a bone somebody gave belongs to the part it lies deepest in
        if own and not l.of and l.kind not in FACE: deep = {n: float(np.median(c.distance(n, l.line, 0.))) for n in own}; n = min(deep, key=deep.get); l.of = n if deep[n] < 0 else None
    at = lambda n: s.start[s.named[n]]; lids = [(n, 1 if n.startswith("left") else -1) for n in ("left_lid", "right_lid") if n in s.named]; faced = {}; out, tied = {}, {}; homes = [n for n in own if any(l.of == n and l.kind not in FACE for l in s.limbs)]

    tree = lru_cache(maxsize=None)(lambda n: cKDTree(made[n][0][::3]))
    limbs_of = lambda n: [l for l in s.limbs if l.of == n and l.kind not in FACE]; beside = lambda p, some: min(some, key=lambda k: float(np.percentile(tree(k).query(p[::max(1, len(p)//2000)])[0], 5)))

    @lru_cache(maxsize=None)
    def home(n):
        """The part whose bones a part follows."""
        return n if n in homes or not homes else beside(made[n][0], homes)

    def pieced(n):
        """The pieces of a part and whose bones each follows. A hand cut from the same shell as the chest still goes with the arm."""
        p, corners = made[n][0], made[n][3]; piece = lumps(corners, len(p), p); whose = {}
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

    for n, p in parts.items():                                           # what speaks, blinks and frowns on each part
        if has(p, "mouth"): faced.setdefault(host(parts, n), []).append(partial(mouth(parts, n, m).weights, n))
        if p.get("mouth") is True: faced[host(parts, n)] += [lambda q: {f"{w}_brow": faces.frowns(q, k) for w, k in (("left", 1), ("right", -1))}]
        if p.get("blink") is True:
            for k, w in ((1, "left_"), (-1, "right_")):
                w = w+n+"_lid" if w+n+"_lid" in s.named else n+"_lid"
                if w in s.named: faced.setdefault(host(parts, n), []).append(lambda q, w=w, p=p, k=np.sign(s.limbs[s.named[w]].joints[0][0]*p["eye"][0]) or 1: {w: faces.lid(p, k)[1](q)})

    def with_face(n, W, p, mid):
        for some in faced.get(n, ()):
            got = {w: b.astype("f4") for w, b in some(p).items() if w in s.named}; W *= np.maximum(1-sum(got.values()), 0)[:, None]
            for w, b in got.items():
                W[:, at(w)] += b
                if s.limbs[s.named[w]].kind == "lid": mid[b > 0] = s.limbs[s.named[w]].joints[0]
        return W, mid

    def with_lids(W, p):
        """A blink turns the skin about the middle of the eye."""
        mid = np.full((len(p), 3), np.nan, "f4")
        for n, side in lids: b = human.blinks(p, side).astype("f4"); W *= (1-b)[:, None]; W[:, at(n)] += b; mid[b > 0] = s.limbs[s.named[n]].joints[0]
        return W, mid
    def cover(name, below):
        """Cloth goes with what lies right under it, layer upon layer, so they never cross. Where it hangs free or
        spans a gap it evens out between the places that hold it."""
        p, n, _, corners, _ = made[name]; mixed = finishes.get(name)
        if mixed and mixed.seam is not None:
            keep, back = mixed.joined(len(p))
            p, n, corners = p[keep], n[keep], back[corners]
        piece = lumps(corners, len(p)); size = np.bincount(piece); small = (size <= .2*size.max())[piece]; cloth, hem = np.flatnonzero(~small), np.flatnonzero(small)
        q, m, b = (np.concatenate([v[k] for v in below]) for k in range(3)); tree_ = cKDTree(q, balanced_tree=False); far, at_ = (np.concatenate(v) for v in zip(*together(lambda i: tree_.query(p[i], 6), batches(len(p), 5000)))); near = 1/(far+.05)**2*(np.einsum("nkj,nj->nk", m[at_], m[at_[:, 0]]) > .3); near = (near/near.sum(1, keepdims=True)).astype("f4")
        W, foot = np.zeros((len(p), s.start[-1]), "f4"), np.zeros((len(p), 3)); loose = np.maximum(.5*smooth(1.2, 7, far[:, 0]), (b["loose"][at_]*near).sum(1)); rows = np.arange(len(p))
        def held_(i):
            for k in range(6):
                c = b[at_[i, k]]; foot[i] += c["middle"]*near[i, k:k+1]
                for v in range(4): W[rows[i], c["bone"][:, v]] += c["weight"][:, v]/np.float32(65535)*near[i, k]
        together(held_, batches(len(p), 30000))
        g = m[at_[:, 0]]+(p-q[at_[:, 0]])/np.maximum(far[:, :1], .5); g /= np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-9); c = (smooth(.2, .6, (g*n).sum(1))*(1-smooth(.7, 2.6, far[:, 0]))**2).astype("f4"); c[small] = 0; c *= .85
        t = corners.reshape(-1, 3); t = t[~small[t[:, 0]]]; used = np.flatnonzero(W.max(0) > .004); V = np.column_stack((W[:, used], foot, p[:, 2])).astype("f4")      # and how high the place is that holds it
        spot = np.column_stack((np.round(p/.55).astype("i4"), np.round(n*1.2).astype("i4"))); lo = spot.min(0); _, cell = np.unique(np.ravel_multi_index((spot-lo).T, spot.max(0)-lo+1), return_inverse=True); N = cell.max()+1      # solved on patches half a centimetre wide, then carried back
        e = np.concatenate((cell[t[:, [0, 1]]], cell[t[:, [1, 2]]], cell[t[:, [2, 0]]])); e = e[e[:, 0] != e[:, 1]]; A = coo_matrix((np.ones(2*len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), (N, N)).tocsr(); A.data[:] = 1; many = np.asarray(A.sum(1)).ravel()
        gather = csr_matrix((np.ones(len(p), "f4"), (cell, rows)), (N, len(p))); held = gather @ c; count = np.asarray(gather.sum(1)).ravel(); hold = np.maximum(held/count, .0005); want = np.where(held[:, None] > 1e-6, (gather @ (V*c[:, None]))/np.maximum(held, 1e-6)[:, None], (gather @ V)/count[:, None]); hold = many*hold/np.maximum(1-hold, .002)+1e-6
        wide = splu((diags(many+hold)-A).tocsc(), permc_spec="MMD_AT_PLUS_A", options={"SymmetricMode": True}).solve(want*hold[:, None])[cell].astype("f4"); e = np.concatenate((t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]])); A = csr_matrix((np.ones(2*len(e), "f4"), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), (len(p), len(p))); A = diags(1/np.maximum(np.asarray(A.sum(1)).ravel(), 1).astype("f4")) @ A
        def even(k):                                                     # no column knows of another
            own, free = c[:, None]*V[:, k], 1-c[:, None]; o = own+free*wide[:, k]
            for _ in range(30): o = own+free*(A @ o)
            return o
        out_ = np.concatenate(together(even, batches(V.shape[1], 3)), 1)
        W[:, used], foot, high = out_[:, :-4], out_[:, -4:-1], out_[:, -1]; root = np.arange(len(p))
        if len(hem): root[hem] = cloth[cKDTree(p[cloth]).query(p[hem], workers=hands())[1]]      # a hem goes with the edge it is sewn to
        result = binding(below[0][3]).bind(p, W[root], loose=loose[root], middle=foot[root], fall=np.maximum(high-p[:, 2], 0)[root])
        return result[back] if mixed and mixed.seam is not None else result
    over = {n: [k for k in under(parts[n]) if k in made and parts[k].get("from") != "shoes"] for n in made}
    for n in layers(parts, made):
        p, out_, look, corners, _ = made[n]
        q = parts[n]; grown = q.get("grow"); on = q.get("on") if q.get("on") in made else next((k for k, v in parts.items() if "grow" not in v and "eye" not in v), n); to = binding(on if grown else next((k for k in over[n] if k in own), n) if over[n] else n)
        if grown:                                                        # a hair goes with its root, and long hair rests on what it falls over
            step = int(np.argmax(look[2::2, 3] == 0)+1)*2; count = len(p)//step; root = p[::step]; W0 = to.weights(root); mid = None
            if grown in ("brows", "lashes", "beard"): W0, mid = with_lids(W0, root)
            if on in faced and grown != "hair": W0, mid = with_face(on, W0, root, np.full((len(root), 3), np.nan, "f4") if mid is None else mid)
            if grown != "hair": b = to.bind(root, W0, middle=mid); b = np.repeat(b, step); b["middle"] = b["middle"]; out[n] = b; continue
            rows = []; h = coiffed(q); o = np.array([0, 0, human.EYES]); top = made[on][0][:, 2] > human.EYES-12; ties = haircut.holds(h, tress.Head(made[on][0][top], made[on][1][top], o), lambda x: strands.line(x-o, h)) if top.sum() > 50 else []; wave = (root @ np.array([[.9, .35, -.5], [-.4, 1.1, .3], [.3, -.6, .8]])) @ [1, 1.7, 2.3]; own = .5+.3*np.sin(wave)+.2*np.sin(2.3*wave+1)      # locks two centimetres wide
            if ties and count: ends = p.reshape(count, step, 3)[:, 0::2]; near = np.any([cKDTree(at).query(ends)[0].min(1) < size for at, size, _ in ties], 0); own[near] = .5
            for i in range(0, count, 8000):
                v = p[i*step:(i+8000)*step].reshape(-1, step, 3); line = v.reshape(-1, step//2, 2, 3).mean(2); run = np.r_['1', np.zeros((len(line), 1)), np.cumsum(np.linalg.norm(np.diff(line, axis=1), axis=2), 1)]; f = smooth(5, 20, run)[..., None]
                W = to.weights(line.reshape(-1, 3).astype("f4")).reshape(*run.shape, -1)*f*.8+W0[i:i+8000, None]*(1-f*.8); rows.append(np.repeat(to.bind(line.reshape(-1, 3).astype("f4"), W.reshape(-1, W.shape[-1]).astype("f4"), **swings(line, run, ties), own=np.repeat(own[i:i+8000], step//2)), 2))
            out[n] = np.concatenate(rows); continue
        if "eye" in q: sides = [k for k in s.named if s.limbs[s.named[k]].kind == "eye" and k in (n, "left_"+n, "right_"+n)]; W = np.zeros((len(p), s.start[-1]), "f4"); near = np.argmin([np.linalg.norm(p-s.limbs[s.named[k]].joints[0], axis=1) for k in sides], 0); W[np.arange(len(p)), np.array([at(k) for k in sides])[near]] = 1; out[n] = to.bind(p, W); continue
        if has(q, "mouth"):
            W = np.zeros((len(p), s.start[-1]), "f4")
            jaw = s.named[n+"_jaw"]
            joints = [s.start[s.up[jaw]]+s.grown[jaw], at(n+"_jaw"), at(n+"_tongue")]
            W[np.arange(len(p)), np.array(joints)[mouth(parts, n, m).inside()[1]]] = 1
            W[-2:] *= .4
            W[-2, at(n+"_upper")] = W[-1, at(n+"_lower")] = .6
            out[n] = to.bind(p, W)
            continue
        if has(q, "brow"): W = np.zeros((len(p), s.start[-1]), "f4"); W[np.arange(len(p)), np.where(p[:, 0] > 0, at("left_"+n), at("right_"+n)) if "left_"+n in s.named else at(n)] = 1; out[n] = to.bind(p, W); continue
        if over[n]: out[n] = cover(n, [(*made[k][:2], out[k], k) for k in over[n]]); continue
        if q.get("on") in made and n not in homes and not any(l.of == n for l in s.limbs):      # each piece keeps its shape and goes with the spot it sits on
            under_, piece = tree(q["on"]), lumps(corners, len(p), p); far, near = under_.query(p, workers=hands()); below = out[q["on"]] if q["on"] in out else to.bind(made[q["on"]][0], to.weights(made[q["on"]][0])); W = np.zeros((len(p), s.start[-1]), "f4")
            for k in range(piece.max()+1):
                at_ = np.flatnonzero(piece == k); b = below[near[at_[np.argsort(far[at_])[:max(3, len(at_)//20)]]]*3]; w = np.zeros(s.start[-1], "f4"); np.add.at(w, b["bone"].ravel(), b["weight"].ravel().astype("f4")); W[at_] = w/w.sum()
            out[n] = to.bind(p, W); continue
        hard = q.get("whole") or q.get("look", "matte") in ("metal", "gloss"); out[n] = np.zeros(len(p), BIND); piece, whose = pieced(n)
        for k, own_ in whose.items():
            to = binding(k)
            if hard:                                                     # a hard piece turns whole, with the bone that lies in it if there is one. One that holds several limbs is a body, and bends
                names, one = np.unique(piece[own_], return_inverse=True); W = to.weights(p[own_]); held_ = {}
                for l in limbs_of(n) if k == n else (): j = np.bincount(piece[tree(n).query(l.line)[1]*3]).argmax(); held_.setdefault(int(np.searchsorted(names, j)), []).append(l)
                bends = np.zeros(len(names), bool) if q.get("whole") else to.jointed(p[own_], one, len(names), np.stack([np.bincount(one, w, len(names)) for w in W.T], 1)/np.bincount(one)[:, None])
                for j, some in held_.items():
                    bends[j] |= len(some) > 1 and not q.get("whole")
                    if not bends[j]: a = s.named[max(some, key=lambda l: l.wide.mean()*len(l.joints)).name]; a = np.arange(s.start[a], s.start[a+1]); W[one == j] = np.eye(W.shape[1], dtype="f4")[a[W[one == j][:, a].sum(0).argmax()]]
                out[n][own_] = to.bind(p[own_], W, whole=one, bends=bends); continue
            for i in range(0, len(own_), 400000):
                at_ = own_[i:i+400000]; v = p[at_]; W = to.weights(v); mid = None
                if q.get("from") == "body": W, mid = with_lids(W, v)
                if n in faced: W, mid = with_face(n, W, v, np.full((len(v), 3), np.nan, "f4") if mid is None else mid)
                out[n][at_] = to.bind(v, W, middle=mid)
    return out


def swings(line, run, ties):
    """How freely strands swing, and how far below the place that holds them. Hair wound into a bun or a crown is held to its
    end, a tail begins at its tie, and all other hair lies on the head for its first stretch."""
    n = np.arange(len(line)); long = run[:, -1:]; begin = (run < np.minimum(7, .3*long)).sum(1).clip(0, run.shape[1]-1); held = np.zeros(len(line), bool)
    for at, size, whole in ties:
        far = cKDTree(at).query(line)[0]; near = far.min(1) < size
        if whole: held |= (far[:, -1] < size) & (far[:, line.shape[1]//2] < 1.6*size)
        else: begin = np.where(near, np.maximum(begin, far.argmin(1)), begin)
    past = np.maximum(run-run[n, begin][:, None], 0)
    for at, size, whole in ties:                                             # a rope swings as one, whichever way each hair winds in it
        if not whole: near = cKDTree(at).query(line[n, begin])[0] < size; past[near] = np.where(past[near] > 0, np.linalg.norm(line[near]-line[near, begin[near]][:, None], axis=2), 0)
    fall = np.where(past > 0, np.maximum(line[n, begin, 2][:, None]-line[..., 2], .25*past), 0)
    return dict(loose=(np.where(held, 0, .85)[:, None]*smooth(0, 1, past/np.minimum(20, .7*long+.01))).ravel(), fall=fall.ravel())


def flat(f): return f.positions*100, f.normals, f.surface, np.asarray(f.corners, "u4").ravel()


@lru_cache(maxsize=2)
def planned(text):
    """What a document says: its parts, their measures, who it is, the names they are kept by, and its clay once that is asked for."""
    doc = json.loads(text); parts, m = expand(doc); materials = clay_.materials(parts)
    return parts, m, doc.get("who", {}), prints(doc, parts, m, materials), lru_cache(maxsize=None)(lambda: clay(parts, m, materials=materials)), materials


def coiffed(p):
    """The hair of a part as fields, whatever words say it."""
    h = hairwords.styled({k: v for k, v in p.items() if k in haircut.FIELDS and k != "color"})
    if "curl" in h and abs(h.get("wave", 0)-1.38*h["curl"]) < 1e-6: del h["wave"]      # older files wrote down how wide that curl was
    return {k: v for k, v in h.items() if k != "color"}


def cloths(parts, n): return [k for k in under(parts[n]) if k in parts and parts[k].get("worn")]


def part(text, n, sheets=()):
    """One part, finished and kept unless it is a garment that has to get out of others under it. `sheets` is the hair somebody drew."""
    try: q = shaped(text, n, sheets)
    except Problem: raise
    except ValueError as e: raise Problem(f"set.{n}", str(e)) from None
    parts, _, _, called, _, _ = planned(text)
    if not cloths(parts, n): keep(held(called[n]), dict(zip("pqsic", q)))
    return q


def shaped(text, n, sheets):
    parts, m, who, _, whole, _ = planned(text); p = parts[n]; o = np.array([0, 0, human.EYES]); roots = {k: v for k, v in who.get("hair", {}).items() if k in ("hairline", "recession")}
    if "eye" in p:
        at = np.array(p["eye"], float); ink = np.asarray(Clay.tint(p.get("color", "#5a7078")), float); sides = (1, -1) if p.get("mirror") and abs(at[0]) > 1e-6 else (1,); balls = [eyeball(at*[k, 1, 1], p.get("size", 1.24), p.get("iris", p.get("size", 1.24)*.484), ink, np.array(p.get("gaze", (0, 0)))*[k, 1]) for k in sides]
        step = len(balls[0][0]); q = (*(np.concatenate([b[k] for b in balls]) for k in range(3)), np.concatenate([b[3]+step*k for k, b in enumerate(balls)]))
    elif has(p, "mouth"): q = mouth(parts, n, m).inside()[0]
    elif "grow" in p:
        c = whole(); on = host(parts, n); size = float(np.ptp(c.boxes[on], axis=0).max()); ink = np.asarray(Clay.tint(p["color"]), float) if "color" in p else None; pick = {k: p[k] for k in ("length", "count") if k in p}
        def bare(r):                                                # how far each root is from an eye or any other part the fur would hide
            far = [np.linalg.norm(r-np.array(q["eye"])*[k, 1, 1], axis=1)-q.get("size", 1.24) for q in parts.values() if "eye" in q for k in ((1, -1) if q.get("mirror") else (1,))]
            return np.min([np.full(len(r), 1e3), *far, *(np.abs(c.distance(k, r, 12.)) for k, q in parts.items() if k != on and solid(q))], 0)
        if p["grow"] == "fur": f = strands.fur(c, c.raw(on, finest=max(size/500, .1)), on, ink, bare=bare, **pick, **{k: p[k] for k in ("lie", "width", "vane", "spread", "curl") if k in p})
        elif p["grow"] == "beard": f = strands.beard(c, c.raw(on), ink, o, **pick)
        elif p["grow"] == "hair":
            if who: pick.update(roots,seed=who["seed"])
            h = coiffed(p); f = strands.hair(c, c.raw(on, finest=.12), ink, o, over=over(parts, n), sheets=sheets, **{**h, **pick, "length": h.get("length", 8)}, **({"width": p["width"]} if "width" in p else {}))
        else: f = getattr(strands, p["grow"])(c, ink, o, part=on, **({"thick": 1+.45*m["male"], "volume": p.get("volume", 1.), "count": int(p.get("count", 600*p.get("volume", 1.))), "width": p.get("width", .0098)} if p["grow"] == "brows" else {"long": p.get("length", 1.)*(1-.35*m["male"])}))
        if f is None: raise Problem(f"set.{n}", f"Nothing came of {n}. Give it more, or take it away with null")
        q = flat(f)
    else:
        c = whole(); q = c.worn(n, p["worn"], **{k: p[k] for k in ("slack", "stiff", "gap") if k in p}) if p.get("worn") else creased(c.raw(n)) if c.edged(n) else c.raw(n)
        hair, beard = (next((v for v in parts.values() if v.get("grow") == k and v.get("on") == n), None) for k in ("hair", "beard"))
        if p.get("from") == "teeth" and "made" not in p:
            points, look = q[0], q[2].copy()
            slit = np.array(human.gap(m["smile"], m["open"]))
            # The smile lifts the corners even with the lips shut. Measure at the inner pair.
            gap = abs(slit[2, 1]-slit[-2, 1])
            depth = np.linalg.norm(points-([0, 0, human.EYES]+np.array(human.lipline(m)[-1])), axis=1)
            look[:, 3:5] = np.column_stack((-np.ones(len(points)), gap/np.maximum(np.hypot(gap, 2*depth), .001)))
            crown = np.clip(points[:, 2]-points[:, 2].min(), 0, 1)
            look[:, 5] = np.where(crown<1, -9.41-.07*crown, -9.38)
            q = (points, q[1], look, q[3])
        living = p.get("from") == "body" and "made" not in p              # else it is a statue
        if living: q = (q[0], q[1], human.complexion(q[2], q[0], q[1], dict(m,blood=who["skin"]["blood"]) if who else m), q[3])
        if hair and living: q = (q[0], q[1], strands.scalp(q[2], q[0], np.asarray(Clay.tint(hair["color"])), o, **roots), q[3])
        if beard and living: q = (q[0], q[1], strands.stubbled(q[2], q[0], np.asarray(Clay.tint(beard["color"])), o), q[3])
    if "from" not in p and any(v.get("grow") == "fur" and v.get("on") == n for v in parts.values()): s = q[2].copy(); s[:, :3] *= .5; q = (q[0], q[1], s, *q[3:])      # the skin under fur is in shade
    if not len(q[3]): raise ValueError(f"Nothing came of {n}. Give it more, or take it away with null")
    return q if len(q) == 5 else (*q, np.zeros((0, 3), "f4"))


@reads
@lru_cache(maxsize=6)
def _build(text, seen=()):
    doc = json.loads(text); parts, m, who, called, whole, materials = planned(text); out = {}; new = []
    names = [n for n in layers(parts, parts) if not who or "eye" not in parts[n] and parts[n].get("grow") not in ("lashes", "brows", "hair")]
    for n in names:
        try: out[n] = sound(kept := held(called[n]), tuple(fetch(kept/f"{k}.npy") for k in "pqsic"))
        except (OSError, ValueError, EOFError): new.append(n)
    for n in new:                                                        # a shell takes all cores by itself, and is kept for all that starts from it
        p = parts[n]
        try: "eye" in p or p.get("worn") or (solid(p) and whole().raw(n) or p.get("grow") == "hair" and whole().raw(host(parts, n), finest=.12))
        except ValueError: break                                         # part() says where
    first = [n for n in new if not parts[n].get("drawn")]; made = dict(zip(first, together(partial(part, text), first)))      # threads, as cloth hangs in C and all of it is over before a process has come
    for n in new:                                                        # what hangs on others that are finished, in the order they are put on
        before = {k: out[k] for k in names[:names.index(n)]}; out[n] = made.get(n) or part(text, n, traced(doc, before, m, parts[n]["drawn"]))
        if below := [before[k][:2] for k in cloths(parts, n) if k in before]: out[n] = settled(out[n], below, parts[n].get("gap", .3)); keep(held(called[n]), dict(zip("pqsic", out[n])))
    out = {n: out[n] for n in names}
    if who:
        body = person(doc); head.sculpt(doc, out, body, whole().bases[body] if "made" in parts[body] else None)
    finishes = {}
    if materials:
        for n, q in out.items():
            s, mixed = clay_.made(q[2], materials)
            if mixed:
                finishes[n] = mixed
                q = (*q[:2], s, *q[3:])
                out[n] = clay_.seamed(q, mixed) if mixed.split else q
    key = hashlib.sha1(json.dumps([list(called.values()), doc.get("measures"), doc.get("bones"), doc.get("match") if who else None, CODE]).encode()).hexdigest()[:20]; done = whole_.embodied(doc, out, key, finishes) or Sculpture(doc, out, key, finishes); done.key = key; return done


def along(bone, move):
    """A bone goes where the shape around it went."""
    v = np.array(bone["points"], float); a = move(v[:, :3]); wide = np.linalg.norm(move(v[:, :3]+[1e-2, 0, 0])-a, axis=1)*100; bone["points"] = np.column_stack((a, v[:, 3]*wide)).tolist()


class Sculpture:
    """Finished meshes in metres, standing on the floor."""

    def __init__(self, doc, made, key, finishes, known=()):
        self.finishes = finishes
        self.doc, self.made, self.known, m = doc, made, known, human.settled({**human.MEASURES, **doc.get("measures", {})}); shape, self.views, self.misses = matched(doc, made, m); self.shape = shape; made = tinted(doc, made, shape, self.views, known) if shape else made; self.push = match_.Mover(shape, sent(doc, made, m, shape, self.views), pushes(doc))      # bones are tied to the shape as it was before the pushes
        bones, stance, palms = boned(doc)
        if self.push:
            for q in bones.values(): along(q, self.push)
        if doc.get("proportions"):                                       # sizes of head, trunk and limbs, measured on the figure as the pushes left it
            frame = {n: q for n, q in human.bones(m).items() if n not in bones} if person(doc) else {}      # also where a bone was taken away
            if self.push:
                for q in frame.values(): along(q, self.push)
            try: self.push.steps.append(match_.Build({l.name: np.asarray(l.joints, float)*100 for l in rig.skeleton(json.loads(json.dumps({**frame, **bones})), .01, 0).limbs}, doc["proportions"]))
            except (KeyError, ValueError): raise Problem("set.proportions", "Proportions need a body with two arms, two legs, a neck and a head. Begin with start person, or take them away with null") from None
            for q in bones.values(): along(q, self.push.steps[-1])
        ball = lambda p: [(np.array(p["eye"], float)*[k, 1, 1], p.get("size", 1.24)) for k in ((1, -1) if p.get("mirror") else (1,))] if "eye" in p else ()
        fuller = doc.get("flesh") and bones; girth = binds = None
        if fuller:                                                       # thinner or fuller around the same bones
            frame = rig.skeleton(json.loads(json.dumps(bones)), .01, 0, stance, palms); girth = match_.Girth([(l.name, np.asarray(l.joints, float)*100) for l in frame.limbs], frame.start); binds = self.bonded(key, frame.start[-1])
        if self.push or fuller:                                          # what came of the same points and the same changes is read back
            told_ = json.dumps([CODE, Path(match_.__file__).stat().st_mtime_ns, {k: v for k, v in doc.items() if k != "parts"}, {n: q for n, q in bones.items()} if fuller else 0], sort_keys=True, default=float).encode()+(self.push(PROBE).tobytes() if self.push else b"")
            def final(n, q):
                part = doc["parts"].get(n, {}); h = hashlib.sha1(told_+json.dumps([n, {k: part.get(k) for k in ("eye", "size", "mirror", "whole", "on", "grow")}], default=float).encode())
                for a in (q[0], q[1], q[2][:1], q[3], *([binds[n]["bone"], binds[n]["weight"]] if fuller else ())): h.update(np.ascontiguousarray(a))
                kept = held(h.hexdigest()[:20])
                try: return sound(kept, (*(fetch(kept/f"{k}.npy") for k in "pn"), *q[2:]))
                except (OSError, ValueError, EOFError): pass
                if self.push: q = pushed(q, self.push, ball(part), part.get("whole"), lumps(q[3], len(q[0]), q[0]) if doc.get("proportions") and part.get("on") and not part.get("grow") else None)
                if fuller: q = (girth(q[0], binds[n], doc["flesh"]), *q[1:])
                q = (q[0], q[1].astype("f4"), *q[2:]); keep(kept, dict(p=q[0], n=q[1])); return q
            made = {n: final(n, q) for n, q in made.items()}
        ends = {n: (q[0].min(0), q[0].max(0)) for n, q in made.items()}; low, high = min(float(a[2]) for a, _ in ends.values()), max(float(b[2]) for _, b in ends.values()); self.low, self.height = low, (high-low)*.01; lift = np.array([0, 0, 0 if doc.get("floats") else -low], "f4")
        self.meshes = {n: Skin(p, q, s, i, cut, lift, bool(doc["parts"].get(n, {}).get("grow")), ends[n], finishes.get(n, False)) for n, (p, q, s, i, cut) in made.items()}; self.box = np.array([np.min([f.ends[0] for f in self.meshes.values()], 0), np.max([f.ends[1] for f in self.meshes.values()], 0)])*100-lift
        self.triangles = sum(len(f.corners)//3 for f in self.meshes.values()); self.main = max((n for n in made if not doc["parts"].get(n, {}).get("grow")), key=lambda n: float(np.prod(ends[n][1]-ends[n][0])))
        self.lift, self.bones, self.last = float(lift[2]), None, (None, None)
        self.living = float(any(q.get("as") == "head" for q in bones.values()))
        if bones: self.bones = rig.skeleton(bones, .01, self.lift, stance, palms)
        self.shapes = shapes_.Shapes(self)

    def bonded(self, key, count):
        """The places of all points on so many bones."""
        kept = held(hashlib.sha1((key+"bones").encode()).hexdigest()[:20])
        try:
            got = {n: fetch(kept/f"{n}.npy") for n in self.made}
            if all(b.dtype == BIND and b.shape == (len(q[0]),) and b["bone"].max(initial=0) < count for b, q in zip(got.values(), self.made.values())): return got
            drop(kept)
        except (OSError, ValueError, EOFError): pass
        got = bound(self.doc, self.made, self.finishes); keep(kept, got); return got

    def hung(self):
        """Tell every part which bones move its points, and find the few points that show how far it reaches."""
        if hasattr(self, "hangs"): return
        got = self.bonded(self.key, self.bones.start[-1]); self.hangs = any(b["loose"].max(initial=0) > 0 for b in got.values())
        for n, f in self.meshes.items():
            def tie(own, b=got[n]):
                b = b[own].copy(); b["middle"] = ((self.push(b["middle"]) if self.push else b["middle"])+[0, 0, self.lift])*np.float32(.01); b["fall"] *= np.float16(.01); b.setflags(write=False); return b
            f.tie = tie; f.pick = some = outer(f.raw, got[n], self.bones.start[-1]); f.some = f.placed(f.raw[some]), tie(some)
        self.over, thick = {}, {}                                         # what hangs over another garment stays out of what most of that is thick, as well as of the body
        for n in self.meshes:
            for k in under(self.doc["parts"].get(n, {})):
                if k not in self.meshes or not self.doc["parts"][k].get("worn"): continue
                if k not in thick:
                    f = self.meshes[k]; at = np.arange(0, len(f.raw), max(1, len(f.raw)//40000)); b = got[k][at]; most, p = b["bone"][np.arange(len(at)), b["weight"].argmax(1)], f.placed(f.raw[at]); thick[k] = np.zeros(self.bones.start[-1], "f4")
                    for j in np.unique(most):
                        if (m := most == j).sum() > 40 and self.bones.round[j].any() and self.bones.flat[j] > 0: thick[k][j] = max(0, np.quantile(self.bones.beyond(j, p[m]), .25))
                self.over[n] = np.maximum(self.over.get(n, 0), thick[k])

    def tied(self):
        """The bones of every point of every part, and the few points that show how far it reaches."""
        self.hung(); return {n: (f.bind, f.some) for n, f in self.meshes.items()}

    def at(self, t=0., do=(), pose=None, life=None, heading=None, wind=None, carry=None, face=None, shapes=None):
        """Every part at time t, and where its joints are. `face` says what its mouth, eyes and brows do, as in `faces.performed`, and `shapes` how much it takes of each of its own shapes. Without bones it is what it is. `wind` and `carry` move what hangs, as in `Skeleton.trailing`."""
        if self.bones is None:
            if face: raise ValueError('This sculpture has no face to move. Give it a mouth, as in {"mouth": {"mouth": [x, y, z], "size": 2, "on": "head"}}')
            if do or pose: raise ValueError("This sculpture has no bones. Give it some with set: {\"bones\": {\"body\": [[x, y, z], [x, y, z]]}}")
            return ({**self.meshes, **self.shapes.formed(shapes)} if shapes else self.meshes), {}
        life = self.living if life is None else life; do = do or (); own = self.doc.get("pose", {}); pose = [{**q, "pose": {**own, **(q.get("pose") or {})}} for q in pose] if isinstance(pose, (list, tuple)) else {**own, **(pose or {})}; wind = None if wind is None else [float(v) for v in wind]; moves = bool(do or life or wind or carry or isinstance(pose, list)); key = json.dumps([t if moves or heading or face else 0, do, pose, life, wind, face, shapes or None]), heading, carry
        if self.last[0] != key:
            self.hung(); late = air = None
            if self.hangs and moves: late, air, R, T = self.bones.trailing(t, do, pose, life, heading, wind, carry)
            else: R, T = self.bones.standing(t, do, pose, life, heading)
            if face: R, T = self.bones.faced(R, T, faces.performed(face, t, self.bones.limbs))
            bones = self.bones.told(t, R, T, late, self.bones.breath(t, life), air, life); parts = {}
            for n, f in {**self.meshes, **(self.shapes.formed(shapes) if shapes else {})}.items():
                mine = bones.copy() if n in self.over else bones; mine[:, 17, 2] = self.over.get(n, 0); parts[n] = Bent(f, None, mine, (f.few(f.some[0], f.pick), f.some[1]) if isinstance(f, shapes_.Formed) else f.some)
            places = self.bones.places(R, T)
            if eyes := [f.positions for n, f in parts.items() if "eye" in self.doc["parts"].get(n, {})]: places["eyes"] = np.concatenate(eyes).mean(0)
            self.last = key, (parts, places)
        return self.last[1]

    @property
    def shaped(self):
        """The skin as the pictures shaped it, without hair, clothes or pushes: what a match is judged on."""
        if not hasattr(self, "bald"):
            doc = {k: v for k, v in self.doc.items() if k not in ("shift", "push", "pose", "proportions", "flesh")}; keep_ = {n: q for n, q in self.made.items() if n == main(doc, self.made) or "eye" in doc["parts"].get(n, {}) or doc["parts"].get(n, {}).get("grow") in ("brows", "lashes") or doc["parts"].get(n, {}).get("from") == "teeth" or n == "glasses" or not person(doc) and not doc["parts"].get(n, {}).get("grow")}
            self.bald = Sculpture(doc, keep_, "", self.finishes, self.known).still()
        return self.bald

    @property
    def seen(self):
        """All of it as the pictures shaped it: what is laid beside a picture."""
        if not hasattr(self, "whole"): self.whole = Sculpture({k: v for k, v in self.doc.items() if k not in ("shift", "push", "pose", "proportions", "flesh")}, self.made, "", self.finishes, self.known).still()
        return self.whole

    def still(self):
        """The same thing as it was sculpted, without its bones."""
        out = copy(self); out.bones = None; return out


def build(doc):
    """A sculpture from its document. The pictures it is painted from are opened each time, even when all of it is kept: that
    shows when one was painted over, and a film notes what is opened, to draw a shot again when it changes."""
    seen = []
    for q in (doc.get("match") or {}).values():
        if q.get("paint") and q.get("picture"):
            try:
                with open(Path(q["picture"]).expanduser(), "rb") as file: seen.append(os.fstat(file.fileno()).st_mtime_ns)
            except OSError: seen.append(0)
    for q in (doc.get("shapes") or {}).values():
        if isinstance(q.get("moves"), str):
            try:
                with open(Path(q["moves"]).expanduser(), "rb") as file: seen.append(os.fstat(file.fileno()).st_mtime_ns)
            except OSError: seen.append(0)
    return _build(json.dumps(named(doc), sort_keys=False), tuple(seen))


# ---- keeping the agent right -----------------------------------------------------------------
def checks(doc, touched=()):
    """What is wrong with a sculpture, said plainly, each with a change that puts it right."""
    parts, m = expand(doc); c = clay(parts, m); wrong = []; own = [n for n in c.names if "/" not in n]; rough = {}
    for n in own:
        try: rough[n] = c.raw(n, *[float(max(np.ptp(c.boxes[n], axis=0).max()/110, .12))]*2)
        except ValueError as e: raise Problem(f"set.{n}", str(e)) from None
    def stroke(n, q):
        """The stroke that made a piece: the one whose own shape its points lie closest to."""
        def off(k):
            try: return float(np.abs(clay(*expand({**doc, "parts": {**doc["parts"], n: {a: b for a, b in doc["parts"][n].items() if a == k or a not in strokes(doc["parts"][n])}}})).distance(n, q)).mean())
            except (ValueError, Problem): return 1e9
        return min((k for k, s in strokes(doc["parts"][n]).items() if "add" in s or "strokes" in s), key=off, default="")
    for n in own:                                                        # pieces that hang in the air
        if parts[n].get("worn") or parts[n].get("from"): continue
        lumps = pieces(rough[n]); lumps = lumps if len(lumps) < 2 else pieces(c.raw(n)); floor = min(float(q[0][:, 2].min()) for q in rough.values())
        for k, p in enumerate(lumps):
            q = p[::max(1, len(p)//1500)]; near = [(float(c.distance(o, q, 2.).min()), o) for o in own if o != n]+[(float(cKDTree(r).query(q)[0].min()), n) for j, r in enumerate(lumps) if j != k]
            if not near or q[:, 2].min() < floor+.5: continue
            gap, to = min(near); size = float(np.ptp(q, axis=0).max())
            if gap > max(.15, .01*size) and not any(w.get("gap") == round(gap, 2) for w in wrong): wrong.append(dict(say=f"a piece of {n} near {[round(float(v), 1) for v in q.mean(0)]} hangs in the air, {gap:.1f} cm from {to}. Move it, make it bigger or join it with a limb", gap=round(gap, 2), at=[n, stroke(n, q)]))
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
        own = sculpture.bones is not None and sculpture.at()                # as it stands now, which may be on its knees
        if near == "face" and person(sculpture.doc):
            at = np.array([0, -3., human.EYES-2])+[[0, 0, 0], [0, 0, -5], [0, 0, 5]]; at = sculpture.push(at) if sculpture.push else at
            return at[0]+((own[1]["head.1"]-sculpture.bones.limbs[sculpture.bones.named["head"]].joints[1])*100 if own and "head.1" in own[1] else 0), 2.7*float(np.linalg.norm(at[2]-at[1]))
        if near not in sculpture.meshes: raise Problem("near", "Choose [x, y, z, width] or one of "+", ".join((*sculpture.meshes, "face")))
        lo, hi = np.array((own[0] if own else sculpture.meshes)[near].ends)*100+[0, 0, 0 if sculpture.doc.get("floats") else sculpture.low]; return (lo+hi)/2, float((hi-lo).max()*1.25)
    if len(near) != 4: raise Problem("near", "Give [x, y, z, width] in centimetres")
    return np.array(near[:3], float), float(near[3])


def object_id(name):
    return "sculpt_"+name if name[0].isdigit() else name


def subject(name):
    return {"shape": "sculpture", "sculpture": name, "material": "plain"}


def scene(name, sculpture, look, up=(0, 0), near=None, aspect="square", fov=6., bright=1.1, ambient=.5, duration=4):
    """A plain set as an ordinary scene."""
    at, wide = frame(sculpture, near); at = (at-[0, 0, 0 if sculpture.doc.get("floats") else sculpture.low])*.01; far = wide*.005/np.tan(np.radians(fov/2)); a, b = np.radians(look), np.radians(up[0] if isinstance(up, tuple) else up)
    way = np.array([np.sin(a)*np.cos(b), -np.cos(a)*np.cos(b), np.sin(b)]); side = np.array([np.cos(a), np.sin(a), 0]); tall = np.cross(-way, side)*-1; key = -.45*side+.75*way+.55*np.array([0, 0, 1.]) if abs(b) < 1.4 else np.array([-.4, -.5, .8])
    away = min(wide*.022, (31/bright)**.5); lamp = at+key/np.linalg.norm(key)*away; near_by = away > wide*.012      # a soft window close by, or the sun for something huge
    return {"version": "1", "duration": duration, "aspect": aspect, "camera": {"eye": (at+way*far).round(4).tolist(), "target": at.round(4).tolist(), "fov": round(fov, 3)},
            "light": {"direction": key.round(4).tolist(), "power": round(bright*away**2 if near_by else bright, 5), "ambient": ambient, "fog": 0, **({"area_position": lamp.round(4).tolist(), "area_radius": round(max(.02, wide*.004), 4)} if near_by else {})},
            "materials": {"plain": {"color": "#ffffff"}}, "objects": {object_id(name): subject(name)}}


SIDES = {"front": (0, 0), "right": (90, 0), "back": (180, 0), "left": (-90, 0), "top": (0, 89.9)}


def drawn(stills):
    """Pictures of shots, one after another. Each comes with the size of its tile, the time and whether light bounces in it."""
    from ashen_core.renderer import capabilities
    from .quality import PRESETS
    from .render import glimpses
    # A virtual Mac has no rays to bounce light with, and Linux looks for it on the screen.
    best, tiles = dict(quality="cinema", lighting="gi", subframes=8) if capabilities().get("ray_tracing") else dict(quality="high" if "high" in PRESETS else "film"), []

    def each():
        for shot, tile, at, lit in stills: tiles.append(tile); yield shot, dict(at=at, size="hd", **(best if lit else dict(quality="film")))
    for k, im in enumerate(glimpses(each())): yield im.resize((tiles[k], tiles[k]), Image.LANCZOS)


def draw(shot, tile, at=0., lit=True):
    picture, = drawn([(shot, tile, at, lit)]); return picture


def moving(name, sculpture, do, tile=600):
    """The bones on rulers from the front and the right, and four moments of a move."""
    from .scene import Shot
    page = Image.new("RGB", (tile*3, tile*2)); bones, *_ = boned(sculpture.doc); mark = dict(stroke_width=3, stroke_fill="black"); at, wide = frame(sculpture, None); k = tile/wide; still = sculpture.still(); mover = sculpture.bones.mover
    labels = [""]*6; do = listed(do); word = "+".join(q["move"] for q in do); pace = mover.quick_round if "run" in word else mover.round if "walk" in word else 1.2; first = min([q.get("from", 0) for q in do] or [0])
    times = [round(float(first+1+i*pace/4+(pace if word in ("walk", "run") else 0)), 3) for i in range(4)]

    def shots():
        for side in ("front", "right"): yield Shot(scene(name, still, *SIDES[side]), {name: still}), tile, 0., False
        for t, look in zip(times, (28, 28, 100, 100)):
            _, gone, face = mover.at(do, t, None, 1); s = scene(name, sculpture, look, 5, [*at[:2], at[2]+max(0, gone[2]*100-.1*wide), wide*1.3], fov=20., bright=2.3, ambient=.2, duration=t+1)
            s["objects"][object_id(name)].update(do=do, position=(-rotate(0, 0, face) @ (gone*[1, 1, 0])).round(4).tolist()); yield Shot(s, {name: sculpture}), tile, t, True
    pictures = drawn(shots())
    for i, side in enumerate(("front", "right")):
        labels[i*3] = side
        im = next(pictures); d = ImageDraw.Draw(im); _, across, tall = VIEWS[side]; said = []
        for n, q in bones.items():
            if q.get("as") in FACE or bones.get(q.get("on"), {}).get("as") == "arm": continue
            line = [(float((np.array(p[:3])-at) @ across)*k+tile/2, tile/2-float((np.array(p[:3])-at) @ tall)*k) for p in q["points"]]; d.line(line, fill="black", width=6); d.line(line, fill="#ffd23c", width=3)
            for x, y in line: d.ellipse((x-5, y-5, x+5, y+5), fill="#ffd23c", outline="black", width=1)
            x, y = line[-1]
            while any(abs(x-a) < 100 and abs(y-b) < 16 for a, b in said): y += 16
            said.append((x, y)); d.text((min(max(x, 45), tile-45), min(y+7, tile-20)), n, font=font(15), fill="white", anchor="ma", **mark)
        d.text((tile/2, 8), f"bones, {side}", font=font(18), fill="white", anchor="ma", **mark); page.paste(im, (0, tile*i))
    for i, (t, im) in enumerate(zip(times, pictures)):
        ImageDraw.Draw(im).text((tile/2, 8), f"{word}, {t:.2f} s", font=font(18), fill="white", anchor="ma", **mark); page.paste(im, (tile*(1+i % 2), tile*(i//2)))
        labels[1+i%2+3*(i//2)] = f"{word} {t:.3f} s"
    page.info["cells"] = [(i%3*tile,i//3*tile,tile,tile,label) for i,label in enumerate(labels)]
    return page


def sheet(name, sculpture, near=None, tile=600):
    """Five sides with rulers in centimetres as it was sculpted, and one lit view as it stands."""
    from .scene import Shot
    at, wide = frame(sculpture, near); still = sculpture.still(); k = tile/wide; step = next((s for s in (.25, .5, 1, 2, 5, 10, 20, 50, 100, 200) if wide/s <= 12), 500); page = Image.new("RGB", (tile*3, tile*2))
    sides = (*SIDES.items(), ("lit", (28, 6)))

    def shots():
        for side, (look, up) in sides: lit = side == "lit"; this = sculpture if lit else still; yield Shot(scene(name, this, look, up, near, fov=20. if lit else 6., bright=2.3 if lit else 1.1, ambient=.2 if lit else .5), {name: this}), tile, 0., lit
    for i, ((side, _), im) in enumerate(zip(sides, drawn(shots()))):
        lit = side == "lit"; d = ImageDraw.Draw(im, "RGBA")
        if not lit:
            _, across, tall = VIEWS[side]; u, v = float(at @ across), float(at @ tall)
            for q in np.arange(np.ceil((u-wide/2)/step), (u+wide/2)/step)*step: x = (q-u)*k+tile/2; d.line([(x, 0), (x, tile)], fill=(255, 255, 255, 70 if abs(q) < 1e-6 else 28)); d.text((x+2, tile-15), f"{q:g}", font=font(12), fill=(255, 255, 255, 215), stroke_width=2, stroke_fill=(0, 0, 0, 170))
            for q in np.arange(np.ceil((v-wide/2)/step), (v+wide/2)/step)*step: y = tile/2-(q-v)*k; d.line([(0, y), (tile, y)], fill=(255, 255, 255, 70 if abs(q) < 1e-6 else 28)); d.text((2, y+1), f"{q:g}", font=font(12), fill=(255, 255, 255, 215), stroke_width=2, stroke_fill=(0, 0, 0, 170))
        axes = {"front": "x across, z up", "back": "-x across, z up", "right": "y across, z up", "left": "-y across, z up", "top": "x across, y up"}.get(side, "")
        d.text((tile/2, 8), f"{side}  {axes}", font=font(18), fill="white", stroke_width=3, stroke_fill="black", anchor="ma"); page.paste(im, (tile*(i % 3), tile*(i//3)))
    page.info["cells"] = [(i%3*tile,i//3*tile,tile,tile,label) for i,label in enumerate((*SIDES, "lit"))]
    return page


def ruled(seen, box, tile):
    """A picture, or the box [left, top, right, bottom] of it, with its own pixels ruled over it."""
    x0, y0, x1, y1 = box or (0, 0, *seen.size); wide = max(x1-x0, y1-y0); k = tile/wide; a = seen.transform((tile, tile), Image.AFFINE, (1/k, 0, x0, 0, 1/k, y0), Image.BICUBIC); d = ImageDraw.Draw(a, "RGBA"); step = next(v for v in (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 5000) if wide/v <= 18); a.info["at"] = x0, y0, k
    for o, t in ((x0, 0), (y0, 1)):
        for v in range(int(np.ceil(o/step)*step), int(o+wide)+1, step): u = (v-o)*k; d.line([(u, 0), (u, tile)] if not t else [(0, u), (tile, u)], fill=(255, 255, 255, 60)); d.text((u+2, 2) if not t else (2, u+2), str(v), font=font(12), fill="yellow", stroke_width=2, stroke_fill="black")
    return a


def matching(name, sculpture, tile=700):
    """Each picture with its marks, the sculpture seen the same way, and the same thing from the other side."""
    from .scene import Shot
    doc = sculpture.doc
    if not doc.get("match"): return None
    home = places(doc, sculpture.made, human.settled({**human.MEASURES, **doc.get("measures", {})})); still = sculpture.still(); rows = []
    if len(home) < 5: raise Problem("set.spots", 'Name five or more places on your sculpture first, such as {"snout": [0, -20, 41], "left ear": [5, 0, 50]}')
    for n, q in (doc.get("match") or {}).items():
        file = Path(q.get("picture") or "").expanduser(); seen = opened(file).convert("RGB") if q.get("picture") and file.is_file() else None; marks = q.get("points") or {}; view = sculpture.views.get(n)
        if view is None:                                                 # nothing to go by yet: a ruler over the picture, and where the places are
            if seen is None: continue
            a = ruled(seen, q.get("box"), tile)
            for k_, (x, y) in marks.items(): x0, y0, k = a.info["at"]; x, y = (x-x0)*k, (y-y0)*k; d = ImageDraw.Draw(a); d.ellipse((x-3, y-3, x+3, y+3), outline="yellow"); d.text((x+5, y-7), k_, font=font(11), fill="yellow", stroke_width=2, stroke_fill="black")
            body = whole_.shows(n, q) == "body" and sculpture.bones is not None; spots_ = {k_: np.asarray(sculpture.bones.limbs[sculpture.bones.named[v.split(".")[0]]].joints[int((v+".0").split(".")[1])], float)*100-[0, 0, sculpture.lift] for k_, v in match_.JOINTS.items() if v.split(".")[0] in sculpture.bones.named} if body else {k_: sculpture.push(v)[0] if sculpture.push else v for k_, v in home.items()}
            where = np.array(list(spots_.values())); mid = (where.min(0)+where.max(0))/2; wide = 1.3*float(np.ptp(where, axis=0).max()); sides = []; mid, wide = frame(sculpture, None) if body else (mid, wide)
            looks = 0, 50
            for look, b in zip(looks, drawn((Shot(scene(name, still, look, 0, [*mid, wide], fov=6.), {name: still}), tile, 0., False) for look in looks)):
                d = ImageDraw.Draw(b); c, t = np.cos(np.radians(look)), np.sin(np.radians(look))
                for i, (k_, v) in enumerate(spots_.items()):
                    x, y = tile/2+((v-mid) @ [c, t, 0])*tile/wide, tile/2-(v-mid)[2]*tile/wide
                    if body or (v-mid) @ [t, -c, 0] > -.1*wide: d.ellipse((x-3, y-3, x+3, y+3), fill="yellow", outline="black"); d.text((x+5, y-7), k_.replace("left ", "L ").replace("right ", "R "), font=font(11), fill="white", stroke_width=2, stroke_fill="black")
                sides.append(b)
            rows.append([a, *sides]); continue
        body = n in getattr(sculpture, "stood", {}); lines = [l for _, l in whole_.outlines(q)] if body else q.get("edges") or (); px = np.array([*marks.values(), *(v for l in lines for v in l)], float); lo, hi = px.min(0), px.max(0); mid, span = (lo+hi)/2, 1.25*float((hi-lo).max()); k = tile/span; at = lambda v: (np.asarray(v, float)-mid)*k+tile/2
        a = seen.transform((tile, tile), Image.AFFINE, (1/k, 0, mid[0]-span/2, 0, 1/k, mid[1]-span/2), Image.BICUBIC) if seen else Image.new("RGB", (tile, tile), "#222")
        R = view.turn; e = R.T @ [0, -1., 0]; look, up = float(np.degrees(np.arctan2(e[0], -e[1]))), float(np.degrees(np.arcsin(np.clip(e[2], -1, 1)))); size = np.exp(view.v[3]); shape = sculpture.shape
        now_ = {k_: np.array(v) for k_, v in sculpture.stood[n]["places"].items()} if body else {k_: shape(v)[0] for k_, v in home.items()}; w = np.array(list(now_.values())); c = (w.min(0)+w.max(0))/2; wide = 1.5*float(np.ptp(w, axis=0).max()); fov = float(2*np.degrees(np.arctan(wide/2/view.far))); la, lu = np.radians(look), np.radians(up); side = np.array([np.cos(la), np.sin(la), 0]); tall = np.cross(e, side); m = 2*tile
        show = whole_.standing(sculpture, n) if body else sculpture.seen if q.get("paint") else sculpture.shaped; low = np.array([0, 0, sculpture.low if body and not doc.get("floats") else 0.]); light = dict(bright=1.6, ambient=.6) if q.get("paint") else dict(bright=2.3, ambient=.25)
        b, other = drawn((Shot(scene(name, show, *way, [*(c+low), wide], fov=f, **light), {name: show}), size_, 0., True) for way, f, size_ in (((look, up), fov, m), ((look-70 if look > 0 else look+70, 0), 6., tile)))
        there = lambda v: np.array([m/2+(v-c) @ side*m/wide, m/2-(v-c) @ tall*m/wide]); p3 = [c, c+side*wide*.3, c+tall*wide*.3]; A = np.array([[*there(v), 1] for v in p3]); B = np.array([[*at(view(v[None])[0]), 1] for v in p3]); T = np.linalg.solve(B, A)
        b = b.transform((tile, tile), Image.AFFINE, (*T[:, 0], *T[:, 1]), Image.BICUBIC)
        for im, now in ((a, False), (b, True)) if not q.get("paint") else ():
            d = ImageDraw.Draw(im)
            for l in lines: d.line([tuple(at(v)) for v in l], fill="yellow", width=1)
            for k_, v in marks.items():
                x, y = at(v); d.ellipse((x-3, y-3, x+3, y+3), outline="yellow")
                if now: u = at(view(now_[k_][None])[0]); d.line([(x, y), tuple(u)], fill="red", width=2); d.ellipse((u[0]-3, u[1]-3, u[0]+3, u[1]+3), outline="red")
        rows.append([a, b, other])
    if not rows: return None
    page = Image.new("RGB", (tile*3, tile*len(rows)))
    for i, row in enumerate(rows):
        for j, im in enumerate(row): page.paste(im, (tile*j, tile*i))
    return page


# ---- the one command -----------------------------------------------------------------------------
def names(): return sorted({p.parent.name for home in (HOME, SHIPPED) for p in home.glob("*/sculpture.json")})


def pictured(doc, to):
    """The document with each picture it follows named another way. A saved one names those in this folder from here, so they are found after the folder moves."""
    if any(isinstance(q.get("moves"), str) for q in (doc.get("shapes") or {}).values()): doc = {**doc, "shapes": {k: {**q, "moves": str(to(Path(q["moves"])))} if isinstance(q.get("moves"), str) else q for k, q in doc["shapes"].items()}}
    return {**doc, "match": {k: {**q, "picture": str(to(Path(q["picture"])))} if (q or {}).get("picture") else q for k, q in doc["match"].items()}} if doc.get("match") else doc


def read(name):
    if not re.fullmatch(NAME, name): raise Problem("sculpture", "Name sculptures with small letters, numbers, - and _")
    for home in (HOME, SHIPPED):
        if (home/name/"sculpture.json").is_file(): return named(pictured(said(home/name/"sculpture.json"), lambda file: ROOT/file.expanduser()))
    raise Problem("sculpture", f"No sculpture called {name}. Make one with ./run.sh agent sculpt {name}. Here now: "+(", ".join(names()) or "none"))


def load(name): return build(read(name))


def merge(doc, change):
    """Lay a change over a sculpture and say which strokes it touched. null removes."""
    doc = named(json.loads(json.dumps(doc))); touched = []
    for n, q in change.items():
        if n == "who" and person(doc):
            from .schema import ROW
            from .cast import resolved
            from .cast.people import person as row
            validate(q,ROW,"set.who")
            w = doc["who"] = resolved(row(q,0),0)
            body,hair = w["body"],w["hair"]
            doc["proportions"] = dict(arms=body["arms"],legs=body["legs"],head=1+.36*np.clip((17-w["age"])/14,0,1))
            doc["measures"] = dict(build=w["build"],waist=w["waist"],age=max(0,(w["age"]-34)/51),
                                   shoulders=body["shoulders"],hips=body["hips"],bust=max(0,body["bust"]),muscle=body["muscle"])
            doc["parts"][person(doc)]["color"] = w["skin"]["color"]
            doc["parts"].setdefault("hair",dict(grow="hair"))
            for key,part in list(doc["parts"].items()):
                if "eye" in part: part.update(color=w["face"]["eyes"],iris=w["face"].get("iris",.65))
                if part.get("grow")=="hair":
                    if not hair.get("density",1) or not (hair.get("length") or hair.get("bun") or hair.get("locks")): del doc["parts"][key]
                    else:
                        dye = hair["color"]
                        ink = Clay.tint(dye[0] if isinstance(dye,list) else dye)
                        ink += (np.array([.38,.36,.33])-ink)*hair["grey"]
                        doc["parts"][key] = dict(grow="hair",on=person(doc),**{k:v for k,v in hair.items() if k in haircut.FIELDS and k!="grey"})
                        doc["parts"][key].update(color="#%02x%02x%02x"%tuple((255*ink**(1/2.2)).astype(int)))
            continue
        if n == "shift":
            if q is not None and (not isinstance(q, dict) or not all(v is None or np.shape(v) == (3,) and np.isfinite(np.asarray(v, float)).all() for v in q.values())): raise Problem("set.shift", SHIFT)
            new = {k: v for k, v in {**(doc.get(n) or {}), **q}.items() if v is not None} if q else {}; doc.pop(n, None); doc.update({n: new} if new else {}); continue
        if n == "shapes":
            if not isinstance(q, (dict, type(None))): raise Problem("set.shapes", shapes_.SHAPE)
            new = {k: v for k, v in {**(doc.get(n) or {}), **(q or {})}.items() if v is not None} if q else {}
            for k in q or ():
                if k not in new: continue
                if isinstance(new[k], dict) and isinstance(new[k].get("moves"), str): new[k] = {**new[k], "moves": str(Path(new[k]["moves"]).expanduser().resolve())}
                shapes_.check(new[k])
            doc.pop(n, None); doc.update({n: new} if new else {}); continue
        if n in ("match", "spots"):
            if not isinstance(q, (dict, type(None))): raise Problem("set."+n, MATCH if n == "match" else 'Name places on the sculpture, such as {"snout": [0, -20, 41]}')
            old = doc.get(n) or {}; new = {**old, **(q or {})} if q else {}
            if n == "match":
                for k, v in (q or {}).items():
                    if not isinstance(v, (dict, type(None))) or set(v or ()) - {"picture", "points", "edges", "paint", "box", "shows", "same", "from"} or (v or {}).get("shows", "body") not in ("body", "face"): raise Problem(f"set.match.{k}", MATCH)
                    if v and v.get("picture"):
                        file = Path(v["picture"]).expanduser().resolve(); v = {**v, "picture": str(file)}
                        if not file.is_file(): raise Problem(f"set.match.{k}.picture", f"No picture at {file}")
                    if v is not None: v = {**(old.get(k) or {}), **v, "points": {a: b for a, b in {**((old.get(k) or {}).get("points") or {}), **(v.get("points") or {})}.items() if b is not None}}; new[k] = {a: b for a, b in v.items() if b is not None}
                    if v and isinstance(v.get("edges"), dict): was = (old.get(k) or {}).get("edges"); new[k]["edges"] = {a: b for a, b in {**(was if isinstance(was, dict) else {}), **v["edges"]}.items() if b is not None}
            new = {k: v for k, v in new.items() if v is not None}; doc.pop(n, None); doc.update({n: new} if new else {}); touched.append((n, next(iter(q), "")) if q else (n, "")); continue
        if n in ("proportions", "flesh"):
            sizes = match_.PARTS if n == "proportions" else match_.GIRTHS; fits = lambda k, v: k in sizes and np.shape(v) == (() if n == "proportions" else (sizes[k],)) and bool((np.abs(np.asarray(v, float)-1.1) <= .8).all())
            if q is not None and (not isinstance(q, dict) or not all(v is None or fits(k, v) for k, v in q.items())): raise Problem("set."+n, "Sizes from 0.3 to 1.9, 1 as it is: "+(", ".join(sizes) if n == "proportions" else ", ".join(f"{k} takes {v} numbers" for k, v in sizes.items())+", from its root to its tip"))
            new = {k: v for k, v in {**(doc.get(n) or {}), **q}.items() if v is not None} if q else {}; doc.pop(n, None); doc.update({n: new} if new else {}); continue
        if n in ("measures", "floats", "bones", "pose", "push"):
            if n == "floats": doc[n] = bool(q); continue
            if n in ("bones", "pose"):
                if q is None or q is False and n == "bones": doc.pop(n, None); doc.update({n: False} if q is False else {}); continue
                if not isinstance(q, dict): raise Problem("set."+n, "Give an object such as "+("{\"tail\": [[0, 10, 30], [0, 30, 20]]}. null takes a bone away" if n == "bones" else "{\"left_arm\": [0, 0, 20]}, in degrees"))
                doc[n] = {**(doc.get(n) or {}), **q} if n == "bones" else {k: v for k, v in {**doc.get(n, {}), **q}.items() if v is not None}; continue
            if n == "push":
                if not isinstance(q, (dict, type(None))): raise Problem("set.push", 'Give named pushes such as {"smile": {"at": [2.6, -9, 150], "size": 1, "soft": 2, "move": [0.2, 0, 0.4], "mirror": true}}')
                old = doc.get(n, {}); doc[n] = {k: {a: b for a, b in {**(old.get(k) or {}), **v}.items() if b is not None} for k, v in {**old, **(q or {})}.items() if v is not None} if q else {}; pushes(doc); continue
            if not isinstance(q, dict): raise Problem("set.measures", "Give an object such as {\"jaw\": 0.9}")
            doc["measures"] = {k: v for k, v in {**doc.get("measures", {}), **q}.items() if v is not None}; continue
        if not re.fullmatch(r"[a-z][a-z0-9_-]{0,39}", n): raise Problem("set", f"Name parts with small letters, numbers, - and _, not {n!r}")
        if q is None: doc["parts"].pop(n, None); doc.get("renamed", {}).pop(n, None); continue
        if n == "hair" and n not in doc["parts"] and person(doc): doc["parts"][n] = {"grow": "hair", "on": person(doc), "color": PERSON["parts"]["hair"]["color"]}      # somebody bald
        if isinstance(q, (str, int, float)) and doc["parts"].get(n, {}).get("grow") == "hair": q = {"like": q}
        if not isinstance(q, dict): raise Problem(f"set.{n}", "A part is an object of settings and named strokes")
        edit = named({"parts": {n: q}, "renamed": doc.get("renamed", {})}, doc["parts"])
        if edit["renamed"]: doc["renamed"] = edit["renamed"]
        else: doc.pop("renamed", None)
        q = edit["parts"][n]; material(f"set.{n}", q); looks = [q, *(s for s in q.values() if isinstance(s, dict))]
        for s in looks:                                                  # and of every stroke, however deep in groups
            looks += [k for k in s.get("strokes") or () if isinstance(k, dict)] if isinstance(s.get("strokes"), list) else []
            if s.get("look") is not None and s["look"] not in SKINS: raise Problem(f"set.{n}.look", f"look is {', '.join(SKINS)}, not {json.dumps(s['look'])}. Nothing sculpted is see-through: set glass in the scene as an object of its own, with a material that has transmission")
        part = doc["parts"].setdefault(n, {})
        if part.get("grow", q.get("grow")) == "hair" and haircut.FIELDS & q.keys():
            hair = hairwords.restyled({k: v for k, v in part.items() if k in haircut.FIELDS}, {k: v for k, v in q.items() if k in haircut.FIELDS})
            if not hair.get("length", 1) and not any(hair.get(k) for k in ("bun", "ponytail", "tie", "braid", "rows", "locks", "guides")) and not part.get("drawn"): del doc["parts"][n]; continue      # bald
            for k in haircut.FIELDS: part.pop(k, None)
            q = {**{k: v for k, v in q.items() if k not in haircut.FIELDS}, **hair}
        for old, new in ((part, q), *((part[k], v) for k, v in q.items() if k != "made" and isinstance(v, dict) and isinstance(part.get(k), dict))):      # what it is made of and its look take each other's place
            for a, b in (("look", "made"), ("made", "look")):
                if new.get(a) is not None and b not in new: old.pop(b, None)
        for k, v in q.items():
            if v is None:
                part.pop(k, None)
                if doc.get("renamed", {}).get(n) == k: doc["renamed"].pop(n)
            elif isinstance(v, dict) and k not in plain(part | q): part[k] = {a: b for a, b in {**(part.get(k) or {}), **v}.items() if b is not None}; touched.append((n, k))
            else: part[k] = v
    if not doc["parts"]: raise Problem("set", "That removes every part. Keep one")
    return doc, touched


def advance(name, change=None, start=None, near=None, move=None, way="cli"):
    """Take a sculpture one step further and say what comes next, with the same fields every time."""
    if not re.fullmatch(NAME, name): raise Problem("sculpture", "Name sculptures with small letters, numbers, - and _")
    if HOME.is_symlink() or HOME.parent.is_symlink() or (HOME/name).is_symlink(): raise Problem("sculpture", "Use a local, unlinked takes/sculptures directory")
    with alone(HOME/name, 30 if way == "mcp" else 600): return step(name, change, start, near, move, way)      # so two who change it at once both keep their change


def step(name, change, start, near, move, way):
    here = HOME/name; file = here/"sculpture.json"
    def ask(action, **q):
        if way == "mcp": return {"tool": "ashen_"+action, "arguments": q}
        if way == "call": return {"action": action, **q}
        first, *rest = q.items(); return f"./run.sh agent {action} {shlex.quote(str(first[1]))}"+"".join(f" --{k} {shlex.quote(v if isinstance(v, str) else json.dumps(v))}" for k, v in rest)
    say = lambda **q: ask("sculpt", sculpture=name, **q); new = name not in names()
    if start and not new: raise Problem("start", f"{name} is already begun. Change it with set, or choose another name for a new one")
    if start not in (None, "person", "blank", *names()): raise Problem("start", f"Start from person, blank or a finished sculpture: {', '.join(names())}")
    given = start in names() and start not in ("person", "blank"); doc = read(name) if not new else read(start) if given else json.loads(json.dumps(PERSON if start == "person" else BLANK)); touched = []
    if change:
        if way != "cli":
            from .agent import new_files
            for key in ("picture", "moves", "piece"):
                for where, _ in new_files(change, doc, "set", key):
                    raise Problem(where, "Add files with ./run.sh agent sculpt, then use the saved sculpture name")
        doc, touched = merge(doc if not new or start == "person" or given else {"parts": {}}, change)
    wrong = checks(doc, touched); done = build(doc); mover = done.bones.mover if done.bones else None; can = mover.can() if mover else []; lead = next((n for n in ("wave", "flap", "walk", "look", "sway") if n in can), None)
    if move:
        if not mover: raise Problem("move", 'This has no bones to move. Give it some with set, such as {"bones": {"body": [[0, 0, 0], [0, 0, 20]]}}')
        try: mover.at(move, 0)
        except (ValueError, KeyError, TypeError) as e: raise Problem("move", str(e)) from None
    person = any(p.get("from") == "body" for p in doc["parts"].values()); spots = lambda: ", ".join(places(doc, done.made, human.settled({**human.MEASURES, **doc.get("measures", {})})))
    if new or near == "words" or not (change or near or move):               # every word at the start and whenever asked, not with each answer
        words = {**WORDS, **({"who":"Use a crowd row for the face and proportions. Try {\"seed\":45,\"face\":{\"jaw\":\"wide\"}}","shift places": spots(), "measures": ", ".join(human.MEASURES)+". 1 is usual, male and muscle start at 0"} if person else {})}
        if near == "words" and not (new or change): return dict(sculpture=name, words=words)
        near = None if near == "words" else near
    else: words = say(near="words")
    here.mkdir(parents=True, exist_ok=True)
    asked = near in (doc.get("match") or {}) if isinstance(near, str) else any(n == "match" for n, _ in touched); beside = matching(name, done) if asked and not move else None
    page = here/"sheet.png"; put(page, moving(name, done, move) if move else beside or sheet(name, done, near)); put(file, json.dumps(pictured(doc, lambda q: q.relative_to(ROOT) if q.is_relative_to(ROOT) else q), indent=1)); lo, hi = (done.box.astype(float).round(1)+0.).tolist()
    answer = dict(sculpture=name, look=str(page), size_cm=dict(low=lo, high=hi), parts={n: list(strokes(p)) for n, p in doc["parts"].items()}, can=can, move=say(move=lead) if lead else None, joints={l.name: len(l.joints) for l in done.bones.limbs} if mover else {}, file=str(file), **({"shift places": spots()} if person and "shift" in (change or {}) else {}))
    if beside and not wrong: return dict(**compared(doc, done, say, near if isinstance(near, str) else next((k for n, k in touched if n == "match"), None), ask("render", scene=film(name, done), quality="film")), words=words, **answer)
    touched = [q for q in touched if q[0] not in ("match", "spots")]+[w["at"] for w in wrong if "at" in w][:1]
    n, k = touched[-1] if touched and touched[-1][1] in strokes(doc["parts"].get(touched[-1][0], {})) else next(((n, k) for n, p in doc["parts"].items() for k in strokes(p)), (None, None)); example = {"measures": {"jaw": .95}, "hair": {"length": 22}} if person else {"body": {"head": {"add": "ball", "at": [0, -9, 32], "size": 7, "soft": 2}}} if (new and not change and not wrong) or not n else {n: {k: doc["parts"][n][k]}}
    closer = say(near="face" if person else next(iter(doc["parts"])))
    if wrong:
        return dict(step="2 of 3: put these right", do="; ".join(w["say"] for w in wrong[:4])+". Check the sheet and correct the strokes with `change`.", change=say(set=example), closer=closer, next=closer, ready=False, words=words, **answer)
    if new and not change:
        if given: do = f"Look at the sheet: a copy of {start}, finished and yours to change. Say who this one is with `change`: shift moves places of the face, hair, eyes and clothes are parts with colours of their own, and null takes a part away. "+("Its clothes are cut for this body, so change the build with proportions and flesh rather than measures. " if person and "from" not in doc["parts"].get("shirt", {"from": 0}) or start == "traveler" else "")+"If it is already right, run `next`."; example = {"shift": {"chin": [0, -.2, .1]}, "hair": {"color": "#2b1d15"}} if person else example
        elif start == "person": do = "Look at the sheet: a dressed person from every side. Say who this one is with `change`: measures shape the body and face, shift moves places of the face, hair, eyes and clothes are parts, and any stroke you name on skin sculpts it further. For a man begin another one from man, for other faces from amara, mei, sofia, marcus or rafael, and for a jacket, belt and boots from traveler. If it is already right, run `next`."
        else: do = "Look at the sheet: one ball on rulers in centimetres. Say what you are making as parts with named strokes and send them with `change`, big shapes first. Send `body: {\"middle\": null}` once yours stands."
        return dict(step="1 of 3: block it in", do=do, change=say(set=example), closer=closer, next=closer if person else say(), ready=False, words=words, **answer)
    todo = next((k for k, q in (doc.get("match") or {}).items() if not (k in done.views and "paint" in q)), None)
    if todo: return dict(step="2 of 3: like the picture", do=f"Look at the sheet. When this change is right, `next` goes back to laying it beside the picture called {todo}.", change=say(set=example), closer=closer, next=say(near=todo), ready=False, words=words, **answer)
    use = {"json": {**subject(name), **({"do": move or lead} if lead else {})}, "material": "In another scene, use a material name from that scene.", "python": f's.sculpt("{name}", (0, 0, 0)'+(f", do={move or lead!r}" if lead else "")+")",
           "kept": "Built once and kept, so every shot opens it at once. A shot draws only as many of its triangles as the picture can show, hair included, so there is nothing to cut."}
    if move:
        points = {n: q["points"] for n, q in boned(doc)[0].items() if q.get("as") in ("leg", "arm", "wing", "tail", "head", "neck")}; n, p = next(iter(points.items()), ("body", [[0, 0, 0, 5], [0, 0, 20, 5]]))
        return dict(step="3 of 3: it moves", do="Look at the sheet: its bones in yellow, then four moments of the move. If a limb bends in the wrong place, send its points with `change`, null to take a bone away. Try any move in `can`. When it looks right, `next` films it.",
                    change=say(set={"bones": {n: [[round(float(v), 1) for v in q] for q in p]}}), closer=closer, next=ask("render", scene=film(name, done, move), quality="film"), ready=True, words=words, use=use, **answer)
    return dict(step="3 of 3: it stands", do="Look at the sheet from every side. Work on with `change`: big shapes, then smaller ones, then colour. Use `closer` with any part or [x, y, z, width] to see detail. "+("It has bones: run `move` to see it "+lead+", or name any move in `can`. " if lead else "")+"When it looks right, `next` films it.",
                change=say(set=example), closer=closer, next=ask("render", scene=film(name, done), quality="film"), ready=True, words=words, use=use, **answer)


def compared(doc, done, say, name, last):
    """What to do next with a sculpture that is laid beside a picture."""
    todo = doc["match"]; name = name if name in todo else next(iter(todo)); q = todo[name]; home = places(doc, done.made, human.settled({**human.MEASURES, **doc.get("measures", {})})); marks = q.get("points") or {}; file = q.get("picture") and Path(q["picture"]).expanduser()
    if not file or not file.is_file(): raise Problem(f"set.match.{name}.picture", f"No picture at {q.get('picture')}. "+MATCH)
    order = [k for k in ("chin", "nose tip", "left eye outer", "left eye inner", "right eye inner", "right eye outer", "left mouth corner", "right mouth corner", "left brow peak", "right brow peak", "left ear bottom", "right ear bottom") if k in home]; left = [k for k in (*order, *(k for k in home if k not in order)) if k not in marks]; w, h = opened(file).size; spot = lambda ks: {k: [round(w*(.4+.05*i)), round(h*.5)] for i, k in enumerate(ks)}
    base = dict(picture=name, places=list(home), closer=say(near=name))
    if whole_.shows(name, q) == "body": return whole_.compared(doc, done, say, name, last, base)
    if len(marks) < 5 or name not in done.views:
        return dict(step=f"beside {name}: mark it", do=f"Look at the sheet: your picture with its pixels ruled on the left, then your sculpture with its places named. Read off where the picture shows at least five of `places`, better ten, spread wide, and send them with `change`. Left means the figure's own left. Leave out what is hidden. The numbers in `change` are only an example. "+("If it is small in the picture, send `box` as [left, top, right, bottom] in pixels first to see it large. " if "box" not in q else "")+("If the mouth smiles in the picture, send measures {\"smile\": 0.6} first." if person(doc) and not doc.get("measures", {}).get("smile") else ""), change=say(set={"match": {name: {"points": spot(left[:6])}}}), next=say(near=name), ready=False, **base)
    off = {k: round(float(np.hypot(*v)), 2) for k, v in done.misses[name].items()}; worst = sorted(off, key=off.get, reverse=True); wide = match_.spread(np.array([home[k] for k in marks])); fine = .012*wide; mean = round(float(np.mean(list(off.values()))), 2); far = [k for k in worst if off[k] > (4 if "ear" in k else 1.8)*fine][:4]
    base.update(off_cm=dict(mean=mean, **{k: off[k] for k in worst[:6]})); good = mean <= fine and not far
    if not good: return dict(step=f"beside {name}: bring it closer", do="Look at the sheet: the picture, your sculpture seen the same way, and its other side. Yellow is where the picture has a place, red how far yours is still off. "+(f"Furthest are {', '.join(f'{k} ({off[k]} cm)' for k in far)}. A long red line is mostly a mark in the wrong spot, or a left for a right: read it off again. " if far else "")+"Add more places and draw what you can see of the outline as `edges`, then send `change`.", change=say(set={"match": {name: {"points": {k: marks[k] for k in (far or worst[:3])}}}}), next=say(near=name), ready=False, **base)
    if "paint" not in q: return dict(step=f"beside {name}: now its colours", do="It has the shape of the picture. Check the red and yellow marks on the sheet and the outline. "+(f"For an even closer fit mark {', '.join(left[:4])} too, and draw the jaw or any outline as `edges`. " if left else "")+"Model what still lies over it, such as hair and glasses, first. Then `next` paints it with the colours of the picture.", change=say(set={"match": {name: {"points": spot(left[:3]) if left else {k: marks[k] for k in worst[:2]}}}}), next=say(set={"match": {name: {"paint": True}}}), ready=False, **base)
    return dict(step=f"beside {name}: compare", do="Look at the sheet: the picture, your sculpture seen the same way, and the side the picture does not show. Say what still differs and send it with `change`: a mark, a part, a push. A second picture from another side makes the rest of it true as well: add it to `match` under a new name. When the two read as the same, `next` films it.", change=say(set={"match": {"side": {"picture": "/path/from-the-side.jpg"}}}), next=last, ready=True, **base)


def film(name, done, do=None):
    """The camera goes around it, or along with it while it moves. Saved as a scene to render or edit."""
    from .agent import save
    at, wide = frame(done, None); long = 6 if do else 8; s = scene(name, done, 25, 5, [*at, wide*1.25] if do else None, aspect="wide", fov=20., bright=2.3, ambient=.2, duration=long)
    key = object_id(name)
    if do: s["objects"][key]["do"] = do
    if not done.doc.get("floats"):                                       # a floor in the sun, so feet have something to stand on
        a = np.radians(-23); s["light"] = {"direction": np.round([np.sin(a)*.72, -np.cos(a)*.72, .69], 4).tolist(), "power": 2.7, "ambient": .3, "fog": 0}; wide_ = round(float(wide)*.01*30, 3)
        s["materials"]["floor"] = {"color": "#8c9a98", "roughness": .95}; s["objects"]["ground" if name != "ground" else "floor"] = {"shape": "box", "material": "floor", "position": [0, 0, -.1], "scale": [wide_, wide_, .1], "casts_shadow": False}
    s["tracks"] = {"camera.eye": [[long, {"around": key, "turn": -50}]], "camera.target": [[long, {"follow": key}]]} if do else {"camera.eye": [[long, {"around": np.round(s["camera"]["target"], 4).tolist()}]]}
    return save(s)
