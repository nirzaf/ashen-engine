"""A whole figure from a picture: how it stands there, how it is built, and what it wears.

The same law that shapes a face, seen through the bones: a joint is one place. Where the picture has the joints gives
the pose and the proportions, the outlines of its limbs say how full each one is, and only then are its colours taken."""
import hashlib
import json
from copy import copy
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from . import human, match as match_
from .bones import bent, told
from .clay import held, keep
from .match import JOINTS
from .pictures import opened
from .schema import Problem

TRUNK = ("neck", "left shoulder", "right shoulder", "left hip", "right hip")
LIMBS = ("neck", "shoulders", "body", "left_leg", "right_leg", "left_arm", "right_arm")
EDGES = 'Name whose outline each line is, in pixels of the picture: {"left_leg": [[[478, 744], [466, 856], [446, 984]], [[380, 832], [384, 928]]], "body": [[[324, 560], [315, 587]]]}. Limbs are '+", ".join(LIMBS)


def shows(name, q):
    """Whether a picture of `match` shows the whole figure or its face."""
    return q.get("shows") or ("body" if name == "body" or q.get("same") and not q.get("points") or any(k in JOINTS for k in q.get("points") or {}) else "face")


SIDE = {"front": 0., "right": 90., "back": 180., "left": -90.}


def side(name, q):
    """How far round to the figure's right a picture was taken from, in degrees, or None where nobody said."""
    v = q.get("from")
    if v is None: return None
    if v in SIDE: return SIDE[v]
    if isinstance(v, (int, float)) and not isinstance(v, bool): return float(v)
    raise Problem(f"set.match.{name}.from", 'Say which side of the figure the picture shows: "front", "right", "back" or "left", or the degrees round to its right, such as 45')


def pictures(doc): return {k: q for k, q in (doc.get("match") or {}).items() if shows(k, q) == "body"}


def lacking(q):
    """What has still to be marked before a stance can be read."""
    if q.get("same") and len(q.get("points") or ()) >= 4: return []      # its stance is known from the other picture
    marks = [k for k in JOINTS if k in (q.get("points") or {})]; trunk = [k for k in TRUNK if k in marks]
    return [] if len(marks) >= 8 and len(trunk) >= 3 else [k for k in JOINTS if k not in marks]


def outlines(q):
    """[(limb, line)] from what was drawn: one line or several for each limb."""
    out = []
    for n, l in (q.get("edges") or {}).items():
        try:
            lines = [np.asarray(l, float)] if np.isscalar(l[0][0]) else [np.asarray(v, float) for v in l]
            if n not in LIMBS or any(v.ndim != 2 or v.shape[1] != 2 or len(v) < 2 for v in lines): raise ValueError
        except (TypeError, ValueError, IndexError, KeyError): raise Problem("set.match.edges", EDGES) from None
        out += [(n, v) for v in lines]
    return out


def solved(doc, make):
    """The stance in every picture, one build and one girth for them all. `make` finishes a figure from a changed document."""
    todo = {k: q for k, q in pictures(doc).items() if not lacking(q)}; own = {k: v for k, v in doc.items() if k not in ("proportions", "flesh")}; base = make(own)
    if base.bones is None or any(k not in base.bones.named for k in ("left_arm", "right_arm", "left_leg", "right_leg", "neck", "head")): raise Problem("set.match", "A picture of the whole figure needs a body with arms, legs, a neck and a head. Begin with --start person")
    from .sculpture import places
    home = places(doc, base.made, human.settled({**human.MEASURES, **doc.get("measures", {})})); sizes = doc.get("proportions"); out = {}; at_head = lambda q: {n: (base.push(home[n])[0] if base.push else home[n])+[0, 0, base.lift] for n in q["points"] if n in home}
    for k, q in todo.items():
        if q.get("same") in todo: continue
        round_ = [k, *(n for n, o in todo.items() if o.get("same") == k)]; head = {n: v for o in round_ for n, v in at_head(todo[o]).items()}
        pose, got, found = match_.stance(base.bones, q["points"], head, sizes=sizes, also=[todo[n]["points"] for n in round_[1:]], sides=[side(n, todo[n]) for n in round_]); sizes = sizes or got
        for n, (view, off) in zip(round_, found): out[n] = dict(pose=pose, view=view.v.tolist(), far=float(view.far), mid=view.mid.tolist(), off=off)
    girth = doc.get("flesh"); drawn = [k for k in out if todo[k].get("edges")]; fig = make({**own, "proportions": sizes})
    if drawn and not girth:
        binds = fig.tied(); p, n, b, shots = [], [], [], []
        for name, f in fig.meshes.items():
            part = doc["parts"].get(name, {})
            if any(part.get(k) for k in ("grow", "eye", "on", "whole", "worn")) or part.get("from") == "teeth": continue
            i = np.arange(len(f.positions))[::max(1, len(f.positions)//9000)]; p.append(f.positions[i].astype(float)*100); n.append(f.normals[i].astype(float)); b.append(binds[name][0][i])
        cut = np.cumsum([0]+[len(v) for v in b]); p, n = np.concatenate(p), np.concatenate(n); limbs = [(l.name, np.asarray(l.joints)*100) for l in fig.bones.limbs]
        for k in drawn:
            bones = stood(fig, out[k]["pose"]); posed = lambda q, bones=bones: np.concatenate([bent(q[a:e]*.01, v, bones) for a, e, v in zip(cut[:-1], cut[1:], b)])*100
            shots.append((posed, np.stack([(posed(p+np.eye(3)[j])-posed(p-np.eye(3)[j]))/2 for j in range(3)], 2), match_.View(out[k]["view"], out[k]["far"], out[k]["mid"]), outlines(todo[k])))
        girth, offs = match_.flesh(p, n, np.concatenate(b), match_.Girth(limbs, fig.bones.start), shots, fig.height*100)
        for k, (*_, lines), off in zip(drawn, shots, offs):
            far = {}
            for (limb, _), v in zip(lines, off): far.setdefault(limb, []).append(float(np.mean(v)))
            out[k]["outline"] = {k: round(float(np.mean(v)), 2) for k, v in far.items()}
    for k, d in out.items():                                             # where its places are, as it stands in that picture
        R, T = fig.bones.standing(0, (), d["pose"], 0); at = fig.bones.places(R, T); i = fig.bones.start[fig.bones.named["head"]]; marks = todo[k]["points"]
        d["places"] = {n: (np.asarray(at[JOINTS[n]])*100).round(3).tolist() for n in JOINTS}
        d["places"].update({n: ((fig.push(home[n])[0]+[0, 0, fig.lift]) @ R[i].T+T[i]*100).round(3).tolist() for n in marks if n in home})
    return dict(stood=out, proportions=sizes, flesh=girth)


def stood(figure, pose):
    """What its bones do in a pose, for `bent`."""
    return told(*figure.bones.standing(0, (), pose, 0))


def painted(doc, made, fig, found):
    """Every part in the colours the pictures show it in, while it stands as it does there."""
    todo = {k: q for k, q in pictures(doc).items() if q.get("paint") and k in found}; images, views, posed = {}, {}, {}; binds = fig.tied(); parts = doc["parts"]
    skip = [n for n in made if "eye" in parts.get(n, {}) or parts.get(n, {}).get("grow") in ("lashes", "brows") or parts.get(n, {}).get("from") == "teeth" or n == "glasses"]; pick = [n for n in made if n in parts and n not in skip]
    for k, q in todo.items():
        d = found[k]; images[k] = (np.asarray(opened(Path(q["picture"]).expanduser()).convert("RGB"), "f4")/255)**2.2; views[k] = match_.View(d["view"], d["far"], d["mid"]); bones = stood(fig, d["pose"]); posed[k] = {}
        for n in {*pick, *skip}:
            f, b = fig.meshes[n], binds[n][0]; at = np.concatenate([bent(f.positions[i:i+60000], b[i:i+60000], bones) for i in range(0, len(b), 60000)]); tip = np.concatenate([bent(f.positions[i:i+60000]+f.normals[i:i+60000]*.002, b[i:i+60000], bones) for i in range(0, len(b), 60000)])-at
            posed[k][n] = (at*100).astype("f4"), (tip/np.maximum(np.linalg.norm(tip, axis=1, keepdims=True), 1e-9)).astype("f4")
    lead = next((n for n, p in parts.items() if p.get("from") == "body"), pick[0]); asked = {n for q in todo.values() for n in (q["paint"] if isinstance(q["paint"], list) else pick)}
    got = match_.colours(images, views, {n: (made[n][0], made[n][1], made[n][2][:, :3], float(made[n][2][0, 5])) for n in {*pick, *skip}}, None, {}, np.zeros(3), 20., lead, posed=posed)
    return {n: c for n, c in got.items() if n in asked and n in pick}


def embodied(doc, made, key, finishes):
    """The finished figure when a picture shows all of it, or None. What was worked out is kept."""
    from .sculpture import Sculpture
    todo = {k: q for k, q in pictures(doc).items() if not lacking(q)}
    if not todo: return None
    allowed = None
    for k, q in pictures(doc).items():
        outlines(q); odd = [n for n in q.get("points") or {} if n not in JOINTS]
        if odd:
            from .sculpture import places
            allowed = allowed or places(doc, made, human.settled({**human.MEASURES, **doc.get("measures", {})})); odd = [n for n in odd if n not in allowed]
            if odd: raise Problem(f"set.match.{k}.points", f"No place called {', '.join(odd)}. There are: {', '.join((*JOINTS, *allowed))}")
    def make(d, m=made, known=()): f = Sculpture(d, m, key, finishes, known); f.key = key; return f
    stamp = [Path(f).stat().st_mtime_ns for f in (__file__, match_.__file__)]; faces = {k: [q.get("points"), q.get("edges")] for k, q in (doc.get("match") or {}).items() if k not in todo}; same = [key, stamp, faces, {k: doc.get(k) for k in ("shift", "push", "proportions", "flesh", "spots", "bones")}]
    kept = held(hashlib.sha1(("whole"+json.dumps([same, {k: [q["points"], q.get("edges"), q.get("same"), q.get("from")] for k, q in todo.items()}])).encode()).hexdigest()[:20])
    try: got = json.loads(np.load(kept/"text.npy").tobytes().decode())
    except (OSError, ValueError, EOFError): got = solved(doc, make); keep(kept, {"text": np.frombuffer(json.dumps(got).encode(), "u1")})
    done = {**doc, "proportions": got["proportions"], **({"flesh": got["flesh"]} if got["flesh"] else {})}; known = (); paint = {k: q for k, q in todo.items() if q.get("paint") and q.get("picture")}
    if paint:
        for k, q in paint.items():
            if not Path(q["picture"]).expanduser().is_file(): raise Problem(f"set.match.{k}.picture", f"No picture at {q['picture']}")
        kept = held(hashlib.sha1(("wear"+json.dumps([kept.name, {k: [q["paint"], q["picture"], Path(q["picture"]).expanduser().stat().st_mtime_ns] for k, q in paint.items()}, doc["parts"]])).encode()).hexdigest()[:20])
        try: worn = {n: np.load(kept/f"{n}.npy") for n in json.loads(np.load(kept/"text.npy").tobytes().decode())}
        except (OSError, ValueError, EOFError): worn = painted(doc, made, make(done), got["stood"]); keep(kept, {**worn, "text": np.frombuffer(json.dumps(list(worn)).encode(), "u1")})
        made = dict(made); known = tuple(worn)
        for n, c in worn.items(): s = made[n][2].copy(); s[:, :3] = c; made[n] = (*made[n][:2], s, *made[n][3:])
    f = make(done, made, known); f.stood = got["stood"]; f.views = {**f.views, **{k: match_.View(d["view"], d["far"], d["mid"]) for k, d in got["stood"].items()}}; return f


def standing(figure, name):
    """The figure as it stands in one picture, holding still."""
    out = copy(figure); out.doc = {**figure.doc, "pose": figure.stood[name]["pose"]}; out.living, out.last = 0., (None, None); return out


def compared(doc, done, say, name, last, base):
    """What to do next with a figure that is laid beside a picture of all of it."""
    q = doc["match"][name]; marks = q.get("points") or {}; w, h = ImageOps.exif_transpose(Image.open(Path(q["picture"]).expanduser())).size; left = [k for k in JOINTS if k not in marks]; joints = [k for k in marks if k in JOINTS]
    same = q.get("same"); spot = lambda ks: {k: [round(w*(.4+.05*(i % 4))), round(h*(.2+.05*i))] for i, k in enumerate(ks)}; base = {**base, "places": [*JOINTS, *base["places"]]}
    if name not in getattr(done, "stood", {}):
        return dict(step=f"beside {name}: mark its joints", do="Look at the sheet: your picture with its pixels ruled on the left, then your figure with its joints named. Read off where the picture shows them, "+("four or more," if same else "all sixteen if you can and at least eight, with three of neck, shoulders and hips,")+" and send them with `change`. A joint is in the middle of the limb, not on its edge: an ankle is where the foot bends, toes are its tip, knuckles are where the fingers begin. Left means the figure's own left. Leave out what is hidden. Add chin, nose tip and the outer corners of the eyes if you can see them, for the tilt of the head. The numbers in `change` are only an example. "+("Send `box` as [left, top, right, bottom] in pixels to see a part of the picture larger, feet and hands above all. " if "box" not in q else ""), change=say(set={"match": {name: {"points": spot((left or list(JOINTS))[:4 if same else 8])}}}), next=say(near=name), ready=False, **base)
    d = done.stood[name]; off = d["off"]; worst = sorted(off, key=off.get, reverse=True); mean = round(float(np.mean(list(off.values()))), 2); far = [k for k in worst if off[k] > 3.5][:4]; base.update(off_cm=dict(mean=mean, **{k: off[k] for k in worst[:6]}), proportions=done.doc["proportions"], pose=d["pose"])
    if far or mean > 1.6: return dict(step=f"beside {name}: bring it closer", do="Look at the sheet: the picture, your figure standing the same way, and its other side. Yellow is where the picture has a joint, red how far yours is still off. "+(f"Furthest are {', '.join(f'{k} ({off[k]} cm)' for k in far)}. That is mostly a mark in the wrong spot, or a left for a right: read it off again. null takes a mark away. " if far else "")+"Then send `change`.", change=say(set={"match": {name: {"points": {k: marks[k] for k in (far or worst[:3])}}}}), next=say(near=name), ready=False, **base)
    if not q.get("edges") and "paint" not in q:
        return dict(step=f"beside {name}: now its outline", do="It stands like the picture. Now say how full it is: follow the outline of its legs, arms and waist in the picture and send each line as `edges` under the limb it belongs to, five or more points a line. Leave out where hair, a bag or loose cloth makes the outline. If the figure already fills the picture, run `next`.", change=say(set={"match": {name: {"edges": {n: [[[round(w*x), round(h*(y+.05*i))] for i in range(5)]] for n, x, y in (("left_leg", .6, .6), ("right_leg", .4, .6), ("body", .42, .4))}}}}), next=say(set={"match": {name: {"paint": True}}}), ready=False, **base)
    if "outline" in d: base["outline_off_cm"] = d["outline"]
    if "paint" not in q:
        bad = [k for k, v in (d.get("outline") or {}).items() if v > 1.2]
        return dict(step=f"beside {name}: now its colours", do="It stands and fills out like the picture. Check the outline on the sheet. "+(f"The outline of {', '.join(bad)} is not met yet: check that each line is under the right limb, and that the clothes there are cut like those in the picture. " if bad else "")+"Model what it still wears or carries in the picture first, since what is not there is painted onto what is. Then `next` paints it with the colours of the picture.", change=say(set={"match": {name: {"edges": {(bad or list(q["edges"]))[0]: q["edges"][(bad or list(q["edges"]))[0]]}}}}), next=say(set={"match": {name: {"paint": True}}}), ready=False, **base)
    return dict(step=f"beside {name}: compare", do="Look at the sheet: the picture, your figure standing the same way, and the side the picture does not show. Say what still differs and send it with `change`: a mark, a part, a push. The face needs a close picture of its own: add it to `match` as `face`. A picture from the back or the side makes the rest of it true as well. `pose` is how it stands here: send it with set to keep it. When the two read as the same, `next` films it.", change=say(set={"match": {"face": {"picture": "/path/of-the-face.jpg"}}}), next=last, ready=True, **base)
