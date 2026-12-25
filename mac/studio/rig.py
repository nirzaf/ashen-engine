"""The bones of a sculpture. A person's come with the body. Anything else has them already in its strokes:
a limb that was sculpted along a path is a limb that can move, and this finds them and what each is for."""
import re

import numpy as np

from .bones import Limb, Skeleton
from .clay import frame, spread
from .schema import Problem

KINDS = ("body", "neck", "head", "leg", "arm", "wing", "tail", "shoulder", "finger", "eye")
M = np.array([-1., 1, 1])


def shapes(strokes, web=False):
    """Every shape that adds to a part, on both sides: limbs as lines of circles and the rest as blobs."""
    limbs, blobs = [], []
    for s in spread(strokes):
        kind = s.get("add")
        if kind not in ("limb", "ball", "block", "loft") or s.get("on"): continue      # what is laid on a surface moves with it
        R, at = frame(s.get("turn")), np.asarray(s.get("at", (0, 0, 0)), float); name = s.get("name", kind)
        if kind == "limb": r = s.get("radius", 1.); q = np.array([[*p[:3], p[3] if len(p) > 3 else r] for p in s["path"]], float); q[:, :3] = q[:, :3] @ R.T+at; f = np.broadcast_to(np.asarray(s.get("flat", 1), float), 3); q[:, 3] *= f.mean(); one = (name, q)
        elif kind == "loft": z = np.array([r[0] for r in s["rows"]], float); w = max(r[1] for r in s["rows"]); a, b = min(r[2] for r in s["rows"]), max(r[3] for r in s["rows"]); one = (name, R @ [0, (a+b)/2, (z.min()+z.max())/2]+at, R*np.array([w, (b-a)/2, np.ptp(z)/2]))
        else: one = (name, at, R*np.broadcast_to(np.asarray(s.get("size", 1), float), 3))
        for left in ((False, True) if s.get("mirror") else (False,)):
            if kind == "limb": limbs.append(dict(name=name, points=one[1]*[*M, 1] if left else one[1], pair=bool(s.get("mirror")), web=web))
            else: blobs.append(dict(name=name, at=one[1]*M if left else one[1], axes=one[2]*M[:, None] if left else one[2], pair=bool(s.get("mirror"))))
    return limbs, blobs


def long(q): return float(np.linalg.norm(np.diff(q[:, :3], axis=0), axis=1).sum())
def thick(q): return float(np.median(q[:, 3]))
def said(name, *words): return next((w for w in words if re.search(w+r"s?(?![a-z])", name)), None)      # a hindleg is a leg, an armrest is no arm


def found(parts):
    """The bones of anything with legs, arms, wings or a head that looks out of its eyes. Nothing if it has none of these."""
    limbs, blobs, eyes = [], [], [np.array(p["eye"], float)*[k, 1, 1] for p in parts.values() if "eye" in p for k in ((1, -1) if p.get("mirror") else (1,))]
    for n, p in parts.items():
        if p.get("worn") or p.get("from") or "grow" in p or "eye" in p: continue
        own = [dict(s, name=k) for k, s in p.items() if isinstance(s, dict) and k != "measures"]; web = any(s.get("add") == "web" for s in own); a, b = shapes(own, web); limbs += [dict(q, part=n) for q in a]; blobs += [dict(q, part=n) for q in b]
    everything = [q["points"][:, :3] for q in limbs]+[np.stack((b["at"]-np.abs(b["axes"]).sum(1), b["at"]+np.abs(b["axes"]).sum(1))) for b in blobs]
    if not limbs or not everything: return {}
    all_ = np.concatenate(everything); low, high = all_.min(0), all_.max(0); size, tall = float((high-low).max()), float(high[2]-low[2]); bulk = lambda q: np.pi*thick(q["points"])**2*long(q["points"]) if "points" in q else 4.19*abs(np.linalg.det(q["axes"]))
    core = max((q for q in (*limbs, *blobs) if not q["pair"] and not said(q["name"], "head", "skull")), key=bulk, default=None)
    if core is None: return {}
    if "points" in core: trunk = core["points"].copy()
    else: k = max(set(range(3))-{int(np.argmax(np.abs(core["axes"][0])))}, key=lambda k: (round(float(np.linalg.norm(core["axes"][:, k])), 6), abs(core["axes"][2, k]))); way = core["axes"][:, k]; wide = np.sort(np.linalg.norm(core["axes"], axis=0))[:2].mean(); trunk = np.array([[*(core["at"]+way*u), wide*(.86 if u else 1)] for u in (-.62, 0, .62)])
    flat_ = np.hypot(*np.ptp(trunk[:, :2], axis=0)) > np.ptp(trunk[:, 2])

    # ---- the head: where the eyes are, what is called one, or the ball on top of a neck
    others = [b for b in blobs if b is not core and not b["pair"]]; reach = lambda b, p: float(np.linalg.norm(np.linalg.solve(b["axes"], p-b["at"]))); head = next((b for b in others if said(b["name"], "head", "skull", "face")), None)
    if head is None and eyes: head = min((b for b in others if reach(b, np.mean(eyes, 0)*[0, 1, 1]) < 1.8), key=lambda b: reach(b, np.mean(eyes, 0)*[0, 1, 1]), default=None)
    ends = lambda b: any(not q["pair"] and q is not core and min(np.linalg.norm(q["points"][k, :3]-b["at"]) for k in (0, -1)) < 1.3*np.linalg.norm(b["axes"], axis=0).mean() for q in limbs)
    if head is None: head = max((b for b in others if b["at"][2] > trunk[:, 2].max() and abs(b["at"][0]) < .06*size and bulk(b) > .02*bulk(core) and ends(b)), key=bulk, default=None)
    wide = float(np.linalg.norm(head["axes"], axis=0).mean()) if head else 0.

    # ---- the limbs: long enough to matter, each starting at whatever it grows on
    pool = [dict(q) for q in limbs if q is not core and (long(q["points"]) > .15*size and thick(q["points"]) > .011*size or q["web"] and long(q["points"]) > .1*size or said(q["name"], "leg", "arm", "wing", "tail", "neck"))]
    if head: pool = [q for q in pool if not (min(np.linalg.norm(q["points"][k, :3]-head["at"]) for k in (0, -1)) < 1.2*wide and long(q["points"]) < 3.2*wide and not said(q["name"], "neck")) and not (thick(q["points"]) < .35*wide and np.linalg.norm(q["points"][:, :3]-head["at"], axis=1).min() < 1.2*wide and not q["web"] and not said(q["name"], "neck"))]
    apart = lambda p, line: float(Limb("", {}, line[:, :3], line[:, 3]).near(p[None])[0][0]); grown = [dict(name="body", points=trunk, kind="body", pair=False, web=False, on=None, part=core["part"])]
    while pool:
        gap, q, k, on = min(((apart(q["points"][k, :3], o["points"]), q, k, o) for q in pool for k in (0, -1) for o in grown), key=lambda v: (v[0]+.25*long(v[1]["points"])*(v[2] == -1 and v[0] > -.5*thick(v[1]["points"])))); pool = [p for p in pool if p is not q]
        if gap > .3*size: continue
        p = q["points"] if k == 0 else q["points"][::-1]; tip = on["points"][-1]
        if on["kind"] != "body" and np.linalg.norm(p[0, :3]-tip[:3]) < 1.6*max(tip[3], p[0, 3]) and on["part"] == q["part"] and on["pair"] == q["pair"]:      # it goes on where another ends
            if not on.get("longer") or long(p) > on["longer"]: base = on["points"][:len(on["points"])-on.get("added", 0)]; on["points"] = np.vstack((base, p[1:])); on["added"], on["longer"] = len(p)-1, long(p)
            continue
        if q["web"] and any(o["part"] == q["part"] and np.sign(o["points"][:, 0].mean()) == np.sign(p[:, 0].mean()) for o in grown[1:]): continue
        grown.append(dict(q, points=p, on=on, kind=None))
    for q in grown[1:]:                                                  # what each is for: its name says so, or where it goes
        p, name = q["points"], q["name"]+" "+q["part"]; word = said(q["name"], "leg", "arm", "wing", "tail", "neck", "tentacle") or ("wing" if q["web"] or "wing" in q["part"] else None)
        down = p[-1, 2]-p[-1, 3] < low[2]+.09*tall and p[0, 2] > low[2]+.18*tall; ends = np.linalg.norm(p[-1, :3]-head["at"]) < 1.5*wide if head else False
        q["kind"] = "wing" if q["web"] else word if word in ("leg", "arm", "wing", "tail", "neck") else "leg" if down and q["pair"] else "neck" if ends and not q["pair"] else "arm" if q["pair"] and not flat_ else "tail" if not q["pair"] and abs(p[:, 0].mean()) < .2*size and on_end(p, trunk, head) else None
    if not head and not any(q["kind"] in ("leg", "arm", "wing") for q in grown): return {}
    if not (eyes or head) and sum(q["kind"] == "wing" or q["kind"] == "leg" and len(q["points"]) > 2 for q in grown) < 2: return {}      # a table stands on legs without a knee
    if head:                                                             # the trunk runs from hips to chest
        if np.linalg.norm(trunk[0, :3]-head["at"]) < np.linalg.norm(trunk[-1, :3]-head["at"]): grown[0]["points"] = trunk = trunk[::-1]
        neck = next((q for q in grown if q["kind"] == "neck"), None); away = head["at"]-(neck["points"][-1, :3] if neck else trunk[-1, :3]); first = neck["points"][-1, :3] if neck and np.linalg.norm(away) > .25*wide else head["at"]-away/max(np.linalg.norm(away), 1e-6)*min(np.linalg.norm(away), .75*wide)
        face = max((q["points"] for q in limbs if long(q["points"]) > .4*wide and min(np.linalg.norm(q["points"][k, :3]-head["at"]) for k in (0, -1)) < 1.3*wide and not q["pair"] and said(q["name"], "snout", "muzzle", "nose", "beak", "jaw", "face")), key=long, default=None); far = max((face[0, :3], face[-1, :3]), key=lambda p: np.linalg.norm(p-head["at"])) if face is not None else head["at"]+(head["at"]-first)*.5
        line = [[*first, .7*wide], [*head["at"], wide], [*far, .55*wide]]
        if neck: neck["points"] = np.vstack((neck["points"][:-1], [*first, neck["points"][-1, 3]])) if np.linalg.norm(neck["points"][-2, :3]-first) > 1e-3 else neck["points"][:-1]
        grown.append(dict(name="head", points=np.array(line), kind="head", pair=False, web=False, part=head["part"], on=neck or grown[0]))
    elif trunk[0, 2] > trunk[-1, 2]: grown[0]["points"] = trunk[::-1]
    out, called = {}, {}
    for q in grown:
        name = q["name"] if q["kind"] in (None, "body", "head") or said(q["name"], q["kind"]) else q["kind"] if not any(o is not q and o["kind"] == q["kind"] and o["name"] != q["name"] for o in grown) else f"{q['name']}_{q['kind']}"
        name = "".join(c if c.isalnum() else "_" for c in name.lower()).strip("_") or "limb"; name = name if name[0].isalpha() else "limb_"+name
        if q["pair"]: name = ("left_" if q["points"][:, 0].mean() > 0 else "right_")+name
        while name in out: name += "b"
        called[id(q)] = name; out[name] = {**({"on": called.get(id(q["on"]), "body")} if q["on"] else {}), **({"as": q["kind"]} if q["kind"] else {}), **({"of": q["part"]} if "part" in q else {}), "points": q["points"].round(3).tolist()}
    return out


def on_end(p, trunk, head):
    """Whether a limb grows from the end of the trunk that is away from the head."""
    a, b = trunk[0, :3], trunk[-1, :3]
    if head is not None and np.linalg.norm(a-head["at"]) < np.linalg.norm(b-head["at"]): a, b = b, a
    elif head is None and a[2] > b[2]: a, b = b, a
    return np.linalg.norm(p[0, :3]-a) < np.linalg.norm(p[0, :3]-b)


def checked(given, bones):
    """Bones the engine found with the ones somebody gave laid over them. null takes one away, and all that grows on it."""
    if given is False: return {}
    out, names = {n: dict(q) for n, q in bones.items()}, set()
    for n, q in (given or {}).items():
        if q is None:
            gone = [n]
            for g in gone: gone += [k for k, v in out.items() if v.get("on") == g and k not in gone]
            out = {k: v for k, v in out.items() if k not in gone}; continue
        q = {"points": q} if isinstance(q, list) else dict(q); q = {**out.get(n, {}), **q}
        if set(q)-{"on", "as", "of", "points", "flat", "mirror"}: raise Problem("set.bones."+n, "A bone has points, on, as, flat and mirror")
        try: p = np.array([[*map(float, v[:3]), float(v[3]) if len(v) > 3 else 0.] for v in q["points"]])
        except (KeyError, TypeError, ValueError, IndexError): p = np.zeros((0, 4))
        if len(p) < 2 or not np.isfinite(p).all(): raise Problem("set.bones."+n, "Give points as [[x, y, z], [x, y, z]] in centimetres, from where it grows to its tip. A fourth number is how thick it is")
        if q.get("as") and q["as"] not in KINDS: raise Problem(f"set.bones.{n}.as", "Choose "+", ".join(KINDS))
        p[:, 3] = np.where(p[:, 3] > 0, p[:, 3], .12*long(p)); q["points"] = p.tolist()
        if q.get("mirror"): names |= {"left_"+n, "right_"+n}
        else: names.add(n)
        if q.pop("mirror", False): twin = {**q, "points": (p*[-1, 1, 1, 1]).tolist()}; out.update({("left_" if p[:, 0].mean() > 0 else "right_")+n: q, ("right_" if p[:, 0].mean() > 0 else "left_")+n: twin})
        else: out[n] = q
    mine = [n for n in out if n in names]; along = lambda q: np.array(q["points"], float)
    for n in [n for n in out if n not in names and n != "body"]:         # a bone somebody gave takes the place of one that was found on the same line
        p = along(out[n]); u = np.linspace(0, len(p)-1, 9); p = np.stack([np.interp(u, np.arange(len(p)), p[:, k]) for k in range(4)], 1)
        for k in mine:
            up = out[k].get("on")
            while up in out and up not in (n, k): up = out[up].get("on")
            if up == n: continue                                         # what it grows on stays
            if out[n].get("as") and out[k].get("as", said(k, *KINDS)) not in (None, out[n]["as"]): continue
            g = along(out[k])
            if np.maximum(Limb("", {}, g[:, :3], g[:, 3]).near(p[:, :3])[0], 0).mean() < .5*p[:, 3].mean(): out.pop(n); [q.update(on=k) for q in out.values() if q.get("on") == n]; break
    if bones and not out: raise Problem("set.bones", 'All bones grow on the body, so none is left without it. Send "bones": false to take them all away')
    if not out: return {}
    roots = [n for n, q in out.items() if not q.get("on")]
    if "body" in out: [out[n].update(on="body") for n in roots if n != "body"]
    elif len(roots) != 1: raise Problem("set.bones", "One bone has to be called body. The others grow on it")
    for n, q in out.items():
        if q.get("on") and q["on"] not in out: raise Problem(f"set.bones.{n}.on", "Choose "+", ".join(k for k in out if k != n))
        line = [n]
        while up := out[line[-1]].get("on"):
            if up in line: raise Problem(f"set.bones.{n}.on", " grows on ".join((*line, up))+", which goes round in a circle. The body grows on nothing")
            line.append(up)
    return out


def skeleton(bones, scale=1., lift=0., stance=None, palms=None):
    """Limbs tied together, from bones in centimetres."""
    limbs = []
    for n, q in bones.items(): p = np.array(q["points"], float); limbs.append(Limb(n, q, (p[:, :3]+[0, 0, lift])*scale, p[:, 3]*scale))
    ends = np.concatenate([l.joints for l in limbs]); s = Skeleton().string(limbs, float(np.ptp(ends[:, 2]))*1.05); left = lambda d: {k: v for k, v in d.items() if k.split(".")[0] in bones}
    s.stance = {k: left(v) if isinstance(v, dict) else v for k, v in (stance or {}).items()}; s.palms = left(palms or {}); return s
