"""The guide from any picture to a place a camera can fly through, with what lives in it alive:

    ./run.sh agent bring street.jpg

The same command does every step, and each answer has the same fields as a figure's: `look`, `do`, `next`, `change`
and `ready`. The engine reads the camera, the floor and the things by itself. An agent only points at what it got wrong."""
import json
from pathlib import Path
import re
import shutil

import numpy as np
from PIL import Image, ImageDraw, ImageOps
from scipy.ndimage import binary_opening, gaussian_filter as blur

from .place import rounded, streaks, DOES, FINE, MOVES, Lens, Place, Room, _ready, notice, ready, stamp
from .schema import Problem

ROOT = Path(__file__).resolve().parents[2]
HOME, SHIPPED = ROOT/"takes/places", ROOT/"examples/places"
MOST = 3000                                       # pixels along the longer side that are kept
VIEW = ("horizon", "fov", "eye", "floor", "ceiling", "far", "backdrop", "water", "flow", "camera")
THING = ("outline", "mask", "exact", "add", "cut", "foot", "away", "on", "ahead", "round", "relief", "does", "by", "loose", "eyes", "head", "halo", "joints", "face", "name")
INK = ("#ff5a5f", "#ffd166", "#4dd599", "#4cc9f0", "#c77dff", "#ff9f1c", "#a0e426", "#ff70a6", "#72ddf7", "#f4f1de")


# ---- a first reading --------------------------------------------------------------------------
def plain(rgba):
    """Whether a picture is one figure on a plain or clear backdrop, which can become a solid figure."""
    if rgba[..., 3].min() < .5: return True
    k = max(1, max(rgba.shape[:2])//300); a = np.stack([blur(rgba[..., c], k*.7)[::k, ::k] for c in range(3)], 2); h, w = a.shape[:2]; e = max(3, round(.06*min(h, w))); y, x = np.mgrid[:h, :w]; rim = (y < e*2) | (x < e) | (x >= w-e); q = np.stack((x[rim]/w, y[rim]/h), 1)
    M = np.column_stack((np.ones(len(q)), q, q**2, q[:, :1]*q[:, 1:])); r = a[rim]-M @ np.linalg.lstsq(M, a[rim], rcond=None)[0]; return bool(np.sort(np.abs(r).max(1))[int(.93*len(r))] < .06)


def vanish(rgb):
    """The row where lines that run away from the camera meet, if the picture has such lines."""
    k = max(1, max(rgb.shape[:2])//640); a = blur(rgb.mean(2), k*.8)[::k, ::k]; h, w = a.shape; gy, gx = np.gradient(blur(a, 1.)); xx, yy, xy = (blur(v, 2.) for v in (gx*gx, gy*gy, gx*gy)); size = np.sqrt((xx-yy)**2+4*xy**2); sure = size/np.maximum(xx+yy, 1e-9); ang = .5*np.arctan2(2*xy, xx-yy)+np.pi/2
    slope = np.abs((ang+np.pi/2) % np.pi-np.pi/2); ok = (sure > .92) & (slope > np.radians(5)) & (slope < np.radians(74)); ok[:4] = ok[-4:] = False; ok[:, :4] = ok[:, -4:] = False
    if ok.sum() < 400: return None
    y, x = np.nonzero(ok); s = np.sqrt(size[ok]); order = np.random.default_rng(0).choice(len(y), min(6000, len(y)), p=s/s.sum(), replace=False); y, x, t = y[order], x[order], ang[ok][order]; Y, X = np.meshgrid(np.linspace(.05, .95, 46)*h, np.linspace(-.2, 1.2, 50)*w, indexing="ij"); best = np.zeros(X.shape)
    for j in range(X.shape[0]):
        d = np.arctan2(Y[j][:, None]-y, X[j][:, None]-x)-t; d = np.abs((d+np.pi/2) % np.pi-np.pi/2); best[j] = np.exp(-(d/.022)**2).sum(1)
    j, i = np.unravel_index(best.argmax(), best.shape); return float(Y[j, i]*k) if best.max() > .16*len(y) and best.max() > 2.6*np.median(best) else None


def level(rgb):
    """The row of a long flat edge such as a sea or a plain, if there is one."""
    k = max(1, max(rgb.shape[:2])//500); a = blur(rgb, (k, k*2, 0))[::k, ::k]; h = a.shape[0]; g = np.gradient(a, axis=0); row = np.abs(np.median(g, 1)).max(1)*(np.maximum((g.mean(2) > .004).mean(1), (g.mean(2) < -.004).mean(1)) > .82); row[:int(.12*h)] = row[int(.9*h):] = 0; j = int(row.argmax()); return float(j*k) if row[j] > .012 and row[j] > 6*np.median(np.abs(np.median(g, 1)).max(1)) else None


def second(rgb, m, body, face):
    """A closer look at each hand. From afar the Mac can miss one, and up close it does not."""
    neck = np.array(body["neck_1_joint"][:2]); h, w = m.shape; eyes = [body[k][:2] for k in ("left_eye_joint", "right_eye_joint", "head_joint") if k in body]
    r = .72*face["box"][3] if face else .62*np.hypot(*(np.mean(eyes, 0)-neck)) if eyes else .13*np.ptp(np.nonzero(m > .5)[0]); y, x = np.mgrid[:h, :w]+.5; m = m.copy()
    for side in ("left", "right"):
        if side+"_hand_joint" not in body: continue
        p = np.array(body[side+"_hand_joint"][:2]); R = 2.2*r; x0, y0, x1, y1 = (int(q) for q in (max(0, p[0]-R), max(0, p[1]-R), min(w, p[0]+R), min(h, p[1]+R)))
        if min(x1-x0, y1-y0) < 24: continue
        k = max(1, 512//max(x1-x0, y1-y0)); part = np.s_[y0:y1, x0:x1]; big = np.asarray(Image.fromarray(np.uint8(rgb[part]*255)).resize(((x1-x0)*k, (y1-y0)*k), Image.BICUBIC), float)/255; seen = notice(big)[0]
        if not len(seen): continue
        near = np.asarray(Image.fromarray(np.max(seen, 0)).resize((x1-x0, y1-y0), Image.BOX)); at = lambda q: near[int(np.clip(q[1]-y0, 0, y1-y0-1)), int(np.clip(q[0]-x0, 0, x1-x0-1))]
        if at(p) < .5: continue
        arm = np.array(body[side+"_forearm_joint"][:2]) if side+"_forearm_joint" in body else p; tip = p+(p-arm)/max(np.hypot(*(p-arm)), 1)*.6*r; own = lambda q: m[int(np.clip(q[1], 0, h-1)), int(np.clip(q[0], 0, w-1))] > .5
        if own(p) and (own(tip) or own((p+tip)/2)) and own((p+arm)/2): continue          # it was all there
        g = 1-np.clip((np.hypot(x[part]-p[0], y[part]-p[1])/r-1.3)/.6, 0, 1); m[part] = np.maximum(m[part], near*g)
    return m


def draft(rgb, here):
    """What the picture shows, as far as the engine can tell by itself."""
    h, w = rgb.shape[:2]; masks, seen = notice(rgb); far = level(rgb); meet = vanish(rgb); horizon = far if far is not None else meet if meet is not None else .45*h; fov = 2*np.degrees(np.arctan(h/2/(.98*max(h, w)))); things = {}; own = []
    for m in masks:
        whole = (m > .5).mean()
        if .002 < whole < .85 and binary_opening(m > .5, iterations=max(1, round(.003*max(h, w)))).any(): own.append(m)
    if own: Image.fromarray(np.round(np.max(own, 0)*255).clip(0, 255).astype("u1")).save(here/"mask-all.png")
    own = sorted(own, key=lambda m: -(m > .5).sum())[:8]; people = 0
    for n, m in enumerate(own, 1):
        inside = lambda p, m=m: m[int(np.clip(p[1], 0, h-1)), int(np.clip(p[0], 0, w-1))] > .4
        body = max((b for b in seen["people"] if np.mean([inside(p) for p in b.values()]) > .6), key=len, default=None); y, x = np.nonzero(m > .5); tall = np.ptp(y)
        face = next((f for f in sorted(seen["faces"], key=lambda f: -f["box"][3]) if inside((f["box"][0]+f["box"][2]/2, f["box"][1]+f["box"][3]/2)) and f["box"][3] < .75*tall), None); alive = body is not None and "neck_1_joint" in body or face is not None; people += alive; m = second(rgb, m, body, face) if body and "neck_1_joint" in body else m
        name = f"person_{people}" if alive else f"thing_{n-people}"; Image.fromarray(np.round(m*255).clip(0, 255).astype("u1")).save(here/f"mask-{name}.png"); q = things[name] = {"mask": f"mask-{name}.png"}
        if alive: q["does"] = ["breathe", "look"]+(["blink"] if face and len(face["eyes"]) else [])
        if body: q["joints"] = {k: [round(v, 1) for v in p[:2]] for k, p in body.items()}
        if face:
            q["face"] = [round(v, 1) for v in face["box"]]
            if face["eyes"]: q["eyes"] = [[[round(v, 1) for v in p] for p in rim] for rim in face["eyes"]]
    stand = [q for q in things.values() if "joints" in q and any("foot_joint" in k for k in q["joints"])]; eye = 1.6
    if stand:                                                             # someone who stands there gives the scale
        q = stand[0]; m = np.asarray(Image.open(here/q["mask"])) > 127; rows = np.nonzero(m.any(1))[0]; top, low = rows[0], rows[-1]
        if low < h*.99 and far is None and meet is None: horizon = float(np.clip(top+.12*(low-top), .1*h, .8*h))
        if low-horizon > .1*(low-top) and low < h*.99: eye = float(np.clip(1.72*(low-horizon)/(low-top), .15, 6))
    edge = horizon+(.02 if far is not None else .16)*(h-horizon); hang = {}
    if far is None and meet is None and not stand:                         # neither feet nor lines say where a floor would be
        size = max([.72*q["face"][3] for q in things.values() if "face" in q] or [.1*h]); hang = {"backdrop": round(float(np.clip(5*h/2/np.tan(np.radians(fov)/2)*.15/size, 6, 60)), 1)}
    return {**hang, "horizon": round(horizon), "fov": round(float(fov), 1), "eye": round(eye, 2), "floor": [[0, round(edge)], [w, round(edge)]], "far": 200 if far is not None else 60, **({"flow": {"strength": 1}} if np.median(rgb.max(2)) < .4 and (streaks(rgb) > .3).mean() > .02 else {}), "things": things}


# ---- what an agent may change ---------------------------------------------------------------------
def points(q, path, least=1):
    if not isinstance(q, list) or len(q) < least or not all(isinstance(p, list) and len(p) >= 2 and all(isinstance(v, (int, float)) and np.isfinite(v) for v in p) for p in q): raise Problem(path, f"Give {'points' if least > 1 else 'a point or more'} as [[x, y], ...] in pixels of the picture")
    return q


def edit(reading, change, size):
    """Take in what was sent: a part of the view by its word, anything else is a thing by its name."""
    w, h = size
    for key, v in change.items():
        path = "set."+key
        if key in VIEW:
            if v is None: reading.pop(key, None) if key in ("ceiling", "water", "flow", "camera", "far", "backdrop") else None; continue
            if key in ("floor", "ceiling"): points([v] if isinstance(v, list) and v and not isinstance(v[0], list) else v, path); reading[key] = [v] if not isinstance(v[0], list) else v; key == "floor" and reading.pop("backdrop", None)
            elif key == "water": v = [v] if v and isinstance(v[0], list) and v[0] and not isinstance(v[0][0], list) else v; [points(p, path, 3) for p in v]; reading[key] = v
            elif key == "flow":
                if isinstance(v, bool): reading.pop(key, None) if not v else reading.setdefault(key, {"strength": 1}); continue
                v = {"strength": v} if isinstance(v, (int, float)) else v; ok = isinstance(v, dict) and not set(v)-{"strength", "speed", "long", "from", "only", "without"} and all(isinstance(v[k], (int, float)) and 0 <= v[k] <= 8 for k in ("strength", "speed", "long") if k in v)
                if not ok: raise Problem(path, "Light that runs along glowing streaks: false for none, or {\"strength\": 1, \"speed\": 1, \"long\": 1, \"from\": [x, y], \"only\": [[[x, y], ...]], \"without\": [[[x, y], ...]]}")
                for k in ("only", "without"): [points(p, f"{path}.{k}", 3) for p in v.get(k, [])]
                if "from" in v: points([v["from"]], path+".from")
                reading[key] = {**reading.get("flow", {}), **v}
            elif key == "camera":
                q = {"move": v} if isinstance(v, str) else v
                if not isinstance(q, dict) or q.get("move", "push") not in MOVES or set(q)-{"move", "look", "seconds", "strength", "aspect", "close"} or not all(isinstance(q.get(k, 0), (int, float)) and 0 <= q.get(k, 0) <= m for k, m in (("close", 1), ("strength", 5))) or q.get("aspect", "wide") not in ("wide", "portrait", "square"): raise Problem(path, "Give a move: "+", ".join(MOVES)+". Or {\"move\": \"orbit\", \"look\": \"person_1\", \"seconds\": 6, \"strength\": 1, \"close\": 0.4, \"aspect\": \"wide\"}")
                reading[key] = {**reading.get("camera", {}), **q}
            else:
                low, high = dict(horizon=(-2*h, 3*h), fov=(5, 130), eye=(.02, 2000), far=(1, 5000), backdrop=(.5, 5000))[key]
                if not isinstance(v, (int, float)) or isinstance(v, bool) or not low <= v <= high: raise Problem(path, f"Use a number from {low} to {high}")
                reading[key] = v
            continue
        if not re.fullmatch(r"[a-z][a-z0-9_-]{0,39}", key) or key == "room": raise Problem(path, "Name things with small letters, numbers and _. The view has "+", ".join(VIEW))
        if v is None: reading["things"].pop(key, None); continue
        old = reading["things"].get(key)
        if isinstance(v, list): v = {"outline": v}
        if not isinstance(v, dict) or set(v)-set(THING): raise Problem(path, "A thing takes "+", ".join(k for k in THING if k not in ("mask", "joints", "face"))+". Or just its outline as [[x, y], ...]")
        if "outline" in v: points(v["outline"], path+".outline", 3)
        if "foot" in v and v["foot"] is not None: points(v["foot"] if v["foot"] and isinstance(v["foot"][0], list) else [v["foot"]], path+".foot")
        for k in ("add", "cut", "loose", "eyes"):
            if v.get(k) is not None: v[k] = [v[k]] if v[k] and isinstance(v[k][0], list) and v[k][0] and not isinstance(v[k][0][0], list) else v[k]; [points(p, f"{path}.{k}", 2 if k == "eyes" else 3) for p in v[k]]
        if v.get("does") is not None:
            v["does"] = [v["does"]] if isinstance(v["does"], str) else v["does"]
            if not set(v["does"]) <= set(DOES) | {"none"}: raise Problem(path+".does", "Choose from "+", ".join(DOES)+", or none")
            v["does"] = [d for d in v["does"] if d != "none"]
        if old is None and "outline" not in v: raise Problem(path, "Draw round it: {\""+key+"\": [[x, y], [x, y], [x, y]]}. Here now: "+(", ".join(reading["things"]) or "nothing"))
        q = {**(old or {}), **v}; q = {k: x for k, x in q.items() if x is not None}
        if "outline" in v: q.pop("mask", None)
        if (new := q.pop("name", None)):
            if not re.fullmatch(r"[a-z][a-z0-9_-]{0,39}", str(new)) or new in VIEW or new == "room" or new in reading["things"] and new != key: raise Problem(path+".name", "Choose another name, in small letters")
            for t in reading["things"].values():
                if t.get("on") == key: t["on"] = new
            if reading.get("camera", {}).get("look") == key: reading["camera"]["look"] = new
            reading["things"] = {new if n == key else n: q if n == key else t for n, t in reading["things"].items()}
        else: reading["things"][key] = q
    return reading


def checks(place):
    """What cannot be right, each with a change that settles it."""
    out = []; line = np.array(place.reading["floor"], float)
    if place.room.flat: return out
    if (line[:, 1] <= place.lens.h/2-np.tan(place.lens.pitch)*place.lens.f+1).all() and place.room.far < 100: out.append(("The floor ends at the horizon, so it runs on without end. Good outdoors. Say how far with `far`", {"far": 200}))
    for n, t in place.things.items():
        q, hy = t.q, place.reading["horizon"]
        if "away" in q or "on" in q and q["on"] != "floor": continue
        if t.foot[1] <= hy+1 and t.away > .9*place.room.far: out.append((f"{n} has its lowest point above the horizon, so it does not stand on the floor", {n: {"away": round(min(place.room.far*.5, 8.), 1), "does": q.get("does") or ["float"]}})); continue
        if not t.cut and "foot" not in q and "float" not in q.get("does", []) and "neck_1_joint" in t.joints and any("foot_joint" in k for k in t.joints) and not 1. < t.tall < 2.6: out.append((f"{n} comes out {t.tall:.1f} m tall", {"eye": round(place.lens.eye*1.7/t.tall, 2)}))
    return out


def whole(file):
    """The picture in a file, turned the right way up and no larger than a place keeps."""
    try: im = ImageOps.exif_transpose(Image.open(file)).convert("RGB")
    except Exception: raise Problem("picture", f"{Path(file).name} is not a picture Ashen can read. Use PNG, JPEG or WebP") from None
    im.thumbnail((MOST, MOST), Image.LANCZOS); return im


def take(file):
    """The place of a picture that a film uses, read and put right by the engine alone. The one an agent worked on is kept."""
    im = whole(file); base = re.sub(r"[^a-z0-9_-]+", "-", Path(file).stem.lower()).strip("-_")[:40].strip("-_") or "picture"; name, n = base, 1
    if any(p.is_symlink() for p in (HOME, HOME.parent)): raise Problem("place", "Use a local, unlinked takes/places directory")
    while (HOME/name/"picture.png").is_file() and np.asarray(Image.open(HOME/name/"picture.png").convert("RGB")).tobytes() != np.asarray(im).tobytes(): n += 1; name = f"{base[:36]}-{n}"
    here = HOME/name; here.mkdir(parents=True, exist_ok=True)
    if not (here/"picture.png").is_file(): im.save(here/"picture.png")
    if not (here/"reading.json").is_file():
        rgb = np.asarray(im, float)/255; reading = draft(rgb, here); place = Place(reading, here)
        for _ in range(3):
            fix = {}; [fix.update(q) for _, q in checks(place)]
            if not fix: break
            place = Place(edit(reading, fix, im.size), here)
        keep(here, reading)
    ready(here); return name


def shot(name, camera=None, seconds=None, aspect=None):
    """The scene of a place for a film. Working out the path takes a moment, so it is kept."""
    from hashlib import sha1
    here = folder(name); here = here if here.parent == HOME else (load(name), HOME/name)[1]; reading = json.loads((here/"reading.json").read_text()); q = {**(camera or {}), **({"aspect": aspect} if aspect else {})}
    key = sha1(json.dumps([stamp(reading), sha1(Path(__file__).read_bytes()).hexdigest(), q, seconds], sort_keys=True).encode()).hexdigest()[:16]; file = here/"shots.json"; known = json.loads(file.read_text()) if file.is_file() else {}
    if key not in known: known = {**dict(list(known.items())[-40:]), key: film(name, ready(here), q, seconds)}; new = here/f".shots-{key}.json"; new.write_text(json.dumps(known)); new.replace(file)
    return known[key]


def direct(names, seconds=None):
    """A camera and a length for each picture of a film, so that no two in a row go alike. It opens on the whole picture, comes
    closer in the middle and leaves on a wide one."""
    out = []; moves = ("into", "orbit", "rise", "drift", "push", "orbit", "pull"); last = len(names)-1; side = 1
    for i, name in enumerate(names):
        place = Place(json.loads((folder(name)/"reading.json").read_text()), folder(name)); lead, _ = place.subject(); head = place.things[lead].head() if lead else None; near = 2*head[1]/place.h if head is not None else 0
        move = "push" if i == 0 else "pull" if i == last and i else "drift" if near > .34 else moves[(i-1) % len(moves)]
        if out and out[-1]["move"] == move: move = "orbit" if move != "orbit" else "rise"
        close = 0 if i in (0, last) or near > .34 else (0, .45, .2)[i % 3]; q = {"move": move, "strength": 1.2 if move in ("orbit", "drift", "rise") else 1.}
        if close: q["close"] = close
        if lead: q["look"] = lead
        out.append(q)
    return out


# ---- the sheets --------------------------------------------------------------------------------------
def font(size): from .figures import font as one; return one(size)


def note(d, xy, text, size=19, ink="white", anchor="lm"): d.text(xy, text, font=font(size), fill=ink, stroke_width=3, stroke_fill="black", anchor=anchor)


def ruled(im, x0, y0, x1, y1):
    """Lines and numbers over a stretch of the picture, in its own pixels."""
    d = ImageDraw.Draw(im, "RGBA"); k = im.width/(x1-x0); step = next((s for s in (2, 5, 10, 20, 25, 50, 100, 200, 250, 500) if max(x1-x0, y1-y0)/s <= 15), 500)
    for v in range(int(np.ceil(x0/step))*step, int(x1), step): d.line([((v-x0)*k, 0), ((v-x0)*k, im.height)], fill=(255, 255, 255, 40)); note(d, ((v-x0)*k+3, 9), str(v), 14)
    for v in range(int(np.ceil(y0/step))*step, int(y1), step): d.line([(0, (v-y0)*k), (im.width, (v-y0)*k)], fill=(255, 255, 255, 40)); note(d, (3, (v-y0)*k+8), str(v), 14)
    return im


def closer(place, x, y, wide, size=700):
    """A part of the picture up close, with the ruler fine enough to point at an eye."""
    x0, y0, x1, y1 = (int(round(v)) for v in (x-wide/2, y-wide/2, x+wide/2, y+wide/2)); im = Image.fromarray(np.uint8(place.rgb*255)).crop((x0, y0, max(x1, x0+8), max(y1, y0+8))).resize((size, size), Image.LANCZOS); k = size/max(x1-x0, 8); d = ImageDraw.Draw(im)
    for t in place.things.values():
        for rim in t.q.get("eyes") or []: d.line([((a-x0)*k, (b-y0)*k) for a, b in [*rounded(rim), rounded(rim)[0]]], fill="white", width=2)
        for p in t.q.get("loose") or []: d.line([((a-x0)*k, (b-y0)*k) for a, b in [*p, p[0]]], fill="#ff70a6", width=2)
    return ruled(im, x0, y0, x0+max(x1-x0, 8), y0+max(y1-y0, 8))


def chart(place, tall=1000, spot=None):
    """The picture with a ruler and everything that was read in it, beside how far away it all is."""
    h, w = place.h, place.w; k = min(tall/h, 1300/w); size = (round(w*k), round(h*k)); r = place.reading; shade = np.zeros((h, w, 3)); near = np.zeros((h, w), bool)
    for i, t in enumerate(place.order): ink = np.array(tuple(bytes.fromhex(INK[list(place.things).index(t.name) % len(INK)][1:])))/255; own = (t.mask > .5) & ~near; shade[own] = ink; near |= own
    im = Image.fromarray(np.uint8(np.clip(np.where(near[..., None], place.rgb*.78+shade*.22, place.rgb*.8), 0, 1)*255)).resize(size, Image.LANCZOS); ruled(im, 0, 0, w, h); d = ImageDraw.Draw(im, "RGBA")
    d.line([(0, r["horizon"]*k), (size[0], r["horizon"]*k)], fill="#4cc9f0", width=3); note(d, (size[0]-8, r["horizon"]*k-13), f"horizon {r['horizon']}", 18, "#4cc9f0", "rm")
    line = [(x*k, y*k) for x, y in place.room.line] if not place.room.flat else []; line = [(0, line[0][1]), line[0], (size[0], line[0][1])] if len(line) == 1 else line; line and d.line(line, fill="#4dd599", width=4); [d.ellipse([x-6, y-6, x+6, y+6], fill="#4dd599") for x, y in line]; note(d, (size[0]*.5, line[len(line)//2][1]+15), "floor ends here", 18, "#4dd599", "mm") if line else note(d, (size[0]*.5, size[1]-14), f"no floor seen: all behind hangs {place.room.flat:g} m away", 18, "#4dd599", "mm")
    if "ceiling" in r: line = [(x*k, y*k) for x, y in r["ceiling"]]; d.line(line, fill="#ff9f1c", width=4) if len(line) > 1 else None; note(d, line[0], f"ceiling {place.room.top:.1f} m up", 18, "#ff9f1c")
    for q in r.get("water", []): d.line([(x*k, y*k) for x, y in [*q, q[0]]], fill="#72ddf7", width=3)
    for i, (n, t) in enumerate(place.things.items()):
        ink = INK[i % len(INK)]; m = np.asarray(Image.fromarray(np.uint8(t.mask > .5)*255).resize(size)) > 127; rim = m & ~(np.roll(m, 2, 0) & np.roll(m, -2, 0) & np.roll(m, 2, 1) & np.roll(m, -2, 1)); im.paste(ink, mask=Image.fromarray(np.uint8(rim)*255)); d = ImageDraw.Draw(im, "RGBA"); x, y = t.foot[0]*k, min(t.foot[1]*k, size[1]-8)
        if t.edge is not None: d.line([(x*k, y*k) for x, y in t.line], fill=ink, width=4)
        d.ellipse([x-9, y-9, x+9, y+9], fill=ink, outline="black", width=2)
        for rim in t.q.get("eyes", []) if "blink" in t.q.get("does", []) else []: d.line([(x*k, y*k) for x, y in [*rounded(rim), rounded(rim)[0]]], fill="white", width=2)
        for p in t.q.get("loose", []): d.line([(x*k, y*k) for x, y in [*p, p[0]]], fill="#ff70a6", width=2)
    for i, (n, t) in enumerate(place.things.items()): y0, y1, x0, x1 = t.box; note(d, (np.clip((x0+x1)/2*k, 60, size[0]-60), np.clip((y0+.35*(y1-y0))*k, 16, size[1]-16)), n, 22, INK[i % len(INK)], "mm")
    sx, sy = np.meshgrid(np.linspace(0, w, size[0]), np.linspace(0, h, size[1])); ray = place.lens.rays(sx, sy); far = place.room.reach(ray)*ray[..., 1]
    for t in place.order[::-1]: m = np.asarray(Image.fromarray(t.mask.astype("f4")).resize(size)) > .5; far = np.where(m, t.stands(ray)*ray[..., 1], far)
    v = np.log(np.maximum(far, .05)); v = 1-(v-v.min())/max(np.ptp(v), 1e-6); deep = Image.fromarray(np.uint8(np.stack((v**1.1, v*.86+.05, .25+.6*v), 2).clip(0, 1)*255)); d = ImageDraw.Draw(deep, "RGBA")
    for i, t in enumerate(place.order): y0, y1, x0, x1 = t.box; note(d, (np.clip((x0+x1)/2*k, 110, size[0]-110), np.clip((y0+.35*(y1-y0))*k+i % 2*24, 16, size[1]-40)), f"{t.name}: {t.away:.1f} m away" if t.cut else f"{t.name}: {t.away:.1f} m away, {t.tall:.2f} m tall", 19, "white", "mm")
    mid = place.lens.rays(w/2, max(8, r["horizon"]-.1*h)); note(d, (size[0]/2, 22), f"behind it all: {float(place.room.reach(mid)*mid[1]):.0f} m", 18, "white", "mm"); spots = [spot] if spot else [(*t.head()[0], t.head()[1]*2.6) for t in place.things.values() if t.head() is not None][:3]; more = [closer(place, *q, size=min(700, size[1]//max(1, len(spots)))) for q in spots]
    page = Image.new("RGB", (size[0]*2+8+(more[0].width+8 if more else 0), size[1])); page.paste(im, (0, 0)); page.paste(deep, (size[0]+8, 0)); [page.paste(q, (size[0]*2+16, i*q.height)) for i, q in enumerate(more)]; return page


def film(name, place, camera=None, seconds=None):
    """A scene that flies through the place, ready to draw."""
    q = {**place.reading.get("camera", {}), **(camera or {})}; own = place.w/place.h; aspect = q.get("aspect") or ("wide" if own > 1.2 else "portrait" if own < .8 else "square"); ratio = {"wide": 16/9, "square": 1, "portrait": 9/16}[aspect]; T = float(seconds or q.get("seconds", 6)); look = q.get("look") if q.get("look") in place.things else None
    n = int(np.clip(round(T*8), 24, 120)); u = np.linspace(0, 1, n+1); keys, fov, _ = place.path(q.get("move", "push"), ratio, look, float(q.get("strength", 1)), .5-np.cos(np.pi*u)/2, float(q.get("close", 0)))
    see = lambda i: [[round(float(s)*T, 4), [round(float(v), 5) for v in k[i]]] for s, k in zip(u, keys)]
    return {"version": "1", "duration": T, "aspect": aspect, "ease": "linear", "camera": {"eye": see(0)[0][1], "target": see(1)[0][1], "fov": round(float(fov[0]), 3)}, "light": {"direction": [-.4, -.7, .8], "power": 1, "ambient": 1, "fog": 0},
            "materials": {"picture": {"color": "#ffffff"}}, "objects": {"place": {"shape": "place", "place": name, "material": "picture"}}, "tracks": {"camera.eye": see(0), "camera.target": see(1), **({"camera.fov": [[round(float(s)*T, 4), round(float(v), 4)] for s, v in zip(u, fov)]} if np.ptp(fov) > .05 else {})}}


def views(name, place, draw_fn=None):
    """The place from where the picture was taken and from the ends of its moves, drawn by the engine itself."""
    from .render import render
    from .scene import Shot
    draw = draw_fn or render
    own = place.w/place.h; aspect = "wide" if own > 1.2 else "portrait" if own < .8 else "square"; out = []; size = {"wide": "960x540", "portrait": "540x960", "square": "720x720"}[aspect]
    for word, move, at in (("as it was taken", "still", 0), ("from the left", "orbit", 0), ("from the right", "orbit", 6), ("close", "push", 6)):
        q = film(name, place, {"move": move, "aspect": aspect, "strength": 1, "look": place.reading.get("camera", {}).get("look")}, 6); q["duration"] = 6.05; take = draw(Shot(q), "preview", {"at": at, "size": size, "quality": "film"}, "0"*20); im = Image.open(take["file"]).convert("RGB"); note(ImageDraw.Draw(im), (im.width/2, im.height-20), word, 26, "white", "mm"); out.append(im)
        shutil.rmtree(Path(take["file"]).parent, ignore_errors=True)
    shut = [q for q in place.layers if q.get("eye")]; faces = []
    for n in dict.fromkeys(q["part"] for q in shut):                       # and everyone with their eyes shut
        with Image.open(place.here/f"layer-{n}.png") as im: whole = im.convert("RGBA")
        t = place.things[n]; y0, y1, x0, x1 = next(q["box"] for q in place.layers if q["name"] == n); k = whole.width/(x1-x0)
        for i, rim in enumerate(t.q["eyes"]):
            rim = np.array(rounded(rim)); g = np.ptp(rim[:, 0])*.55; ex0, ey0, ex1, ey1 = (int(v) for v in (max(x0, rim[:, 0].min()-g), max(y0, rim[:, 1].min()-g*1.1), min(x1, rim[:, 0].max()+g+1), min(y1, rim[:, 1].max()+g*1.1+1)))
            with Image.open(place.here/f"layer-{n}.eye{i}.shut.png") as one: one = one.convert("RGBA").resize((max(1, round((ex1-ex0)*k)), max(1, round((ey1-ey0)*k))), Image.LANCZOS); whole.alpha_composite(one, (round((ex0-x0)*k), round((ey0-y0)*k)))
        e = np.concatenate([np.array(rounded(r)) for r in t.q["eyes"]]); c, r = (e.min(0)+e.max(0))/2, max(np.ptp(e[:, 0]), np.ptp(e[:, 1]))*1.1; one = whole.crop([round(v) for v in ((c[0]-r-x0)*k, (c[1]-r-y0)*k, (c[0]+r-x0)*k, (c[1]+r-y0)*k)]).resize((420, 420), Image.LANCZOS).convert("RGB"); ruled(one, c[0]-r, c[1]-r, c[0]+r, c[1]+r); note(ImageDraw.Draw(one), (210, 400), f"{n}, eyes shut", 20, "white", "mm"); faces.append(one)
    cols = 2 if aspect == "wide" else 4; W, H = out[0].size; page = Image.new("RGB", (W*cols, H*(4//cols)+(420 if faces else 0)))
    for i, im in enumerate(out): page.paste(im, (i % cols*W, i//cols*H))
    for i, im in enumerate(faces[:page.width//420]): page.paste(im, (i*420, page.height-420))
    return page


# ---- the one command --------------------------------------------------------------------------------------
def names(): return sorted({p.parent.name for home in (HOME, SHIPPED) for p in home.glob("*/reading.json")})


def folder(name):
    from .figures import NAME
    if not re.fullmatch(NAME, name): raise Problem("place", "Name places with small letters, numbers, - and _")
    for home in (HOME, SHIPPED):
        if (home/name/"reading.json").is_file(): return home/name
    raise Problem("place", f"No place called {name}. Bring one in with ./run.sh agent bring PICTURE --kind place. Here now: "+(", ".join(names()) or "none"))


def load(name):
    """A place by its name, ready for a scene."""
    here = folder(name)
    if here.parent == SHIPPED: mine = HOME/name; mine.mkdir(parents=True, exist_ok=True); [shutil.copyfile(p, mine/p.name) for p in here.iterdir() if p.is_file()]; here = mine
    return ready(here)


def keep(here, reading):
    import os
    text = json.dumps({k: v for k, v in reading.items() if k != "things"}, separators=(", ", ": "))[:-1]+",\n \"things\": {\n"+",\n".join(f"  {json.dumps(n)}: {json.dumps(q)}" for n, q in reading["things"].items())+"\n }}\n"; new = here/".reading.json"; new.write_text(text); os.replace(new, here/"reading.json")


def advance(source, change=None, way="cli", ask=None, fresh=None, near=None, draw_fn=None):
    """One step further with a picture as a place. `fresh` is the picture when it was just passed."""
    name = source; here = HOME/name
    if any(p.is_symlink() for p in (HOME, HOME.parent, here)): raise Problem("place", "Use a local, unlinked takes/places directory")
    if fresh is not None:
        im = fresh.convert("RGB"); im.thumbnail((MOST, MOST), Image.LANCZOS); here.mkdir(parents=True, exist_ok=True); old = here/"picture.png"
        if not old.is_file() or np.asarray(Image.open(old).convert("RGB")).tobytes() != np.asarray(im).tobytes(): im.save(old); (here/"reading.json").unlink(missing_ok=True)
    elif not (here/"reading.json").is_file(): shipped = folder(name); here.mkdir(parents=True, exist_ok=True); [shutil.copyfile(p, here/p.name) for p in shipped.iterdir() if p.is_file()]
    rgb = np.asarray(Image.open(here/"picture.png").convert("RGB"), float)/255; h, w = rgb.shape[:2]; new = not (here/"reading.json").is_file(); say = lambda **q: ask("bring", picture=name, **q); sheet = here/"sheet.png"
    if min(h, w) < 64 or np.ptp(blur(rgb[::4, ::4], (2, 2, 0)), axis=(0, 1)).max() < .04: raise Problem("picture", "There is nothing to see in this picture. Use one at least 600 pixels wide")
    reading = draft(rgb, here) if new else json.loads((here/"reading.json").read_text()); reading = edit(reading, change or {}, (w, h)); place = Place(reading, here); keep(here, reading); things = place.things; first = next(iter(things), None)
    soft = f" It is only {w} by {h} pixels, so it will look soft up close. A larger picture makes it sharper." if max(h, w) < 1000 else ""
    answer = dict(place=name, look=str(sheet), view={k: reading[k] for k in VIEW if k in reading}, things={n: dict(away=round(t.away, 2), **({} if t.cut else {"tall": round(t.tall, 2)}), foot=[round(v) for v in t.foot], does=t.q.get("does", [])) for n, t in things.items()})
    example = {"horizon": reading["horizon"], "floor": reading["floor"]}
    if near is not None and not new:
        if isinstance(near, str):
            if near not in things: raise Problem("near", "Choose "+", ".join(things)+", or [x, y, width] in pixels of the picture")
            y0, y1, x0, x1 = things[near].box; near = ((x0+x1)/2, (y0+y1)/2, max(x1-x0, y1-y0)*1.15)
        elif len(near) not in (3, 4): raise Problem("near", "Give [x, y, width] in pixels of the picture")
        chart(place, spot=tuple(near[:3])).save(sheet); return dict(step="a closer look", do="The right part of the sheet is the close-up, with a ruler in pixels of the whole picture. Send what you read off with `change`, or run `next` to go on.", change=say(set=example), next=say(), ready=False, **answer)
    blind = [n for n, t in things.items() if t.head() is not None and not t.q.get("eyes")]
    if new:
        chart(place).save(sheet); found = "It found "+", ".join(things)+"." if things else "It found nothing that stands in front."
        return dict(step="1 of 3: check the view", do=f"Look at the sheet. Left is the picture with a ruler in pixels, right is how far away everything is. {found} Check four things and send what is wrong with `change`. 1. The blue line is eye level: lines that run away from you meet on it. 2. {"No floor was seen, so everything behind hangs like a backdrop. That is right for a sky, a skyline or a close picture. If there is a floor to stand on, send `floor`" if place.room.flat else "The green line is where the floor ends and the wall starts. Give it a point at each corner of the room. Outdoors put it where the ground ends. No floor to see? Send backdrop, the metres to what is behind"}. 3. Each thing that stands in front needs a colored edge. Add one that is missing by drawing round it, as in `add_thing`: five points or more round a shape, which the engine then fits by color, or just the four corners of anything flat such as a sign or a screen. null removes one, and \"name\" renames it. 4. The dot under each thing is where it touches the floor, its foot. For a house, a wall or a car send a line along its base instead, with a point at each corner.{f' It did not find the eyes of {blind[0]}. For a blink read the two corners of each eye off the close-up on the right and send them as in `blink`.' if blind else ''}{soft} When it is right, run `next`.",
                    change=say(set=example), add_thing=say(set={"chair": [[round(w*.6), round(h*.6)], [round(w*.75), round(h*.6)], [round(w*.78), round(h*.72)], [round(w*.75), round(h*.85)], [round(w*.6), round(h*.85)]]}), closer=say(near=[round(w/2), round(h/2), round(w/4)]), **({"blink": say(set={blind[0]: {"does": ["breathe", "look", "blink"], "eyes": [[[round(things[blind[0]].head()[0][0]+d*things[blind[0]].head()[1]), round(things[blind[0]].head()[0][1])] for d in e] for e in ((-.5, -.2), (.2, .5))]}})} if blind else {}), **({"rename": say(set={first: {"name": "anna" if first.startswith("person") else "lamp"}})} if first else {}), other_kind=f"Only one person, animal or thing matters and it should walk about? Run this again with {'--kind' if way == 'cli' else 'kind'} person, animal or thing", next=say(), ready=False, **answer)
    wrong = checks(place)
    if wrong:
        chart(place).save(sheet); fix = {}; [fix.update(q) for _, q in wrong]
        return dict(step="2 of 3: put these right", do="; ".join(q for q, _ in wrong[:4])+". Look at the sheet, then run `next` for the engine's own fix or send better values with `change`.", change=say(set=example), next=say(set=fix), ready=False, **answer)
    place = ready(here); views(name, place, draw_fn=draw_fn).save(sheet)
    from .agent import save
    scene = save(film(name, place)); lead = next((n for n, t in things.items() if t.head() is not None), first); y0, y1, x0, x1 = things[lead].box if lead else (0, 1, 0, 1); blink = [n for n, t in things.items() if "blink" in t.q.get("does", [])]
    return dict(step="3 of 3: alive", do=f"Look at the sheet: the place as the picture shows it, from both sides and close. Next to a thing, a smear or a ghost means its outline misses a bit. Send a better outline, or \"halo\" with the pixels its glow reaches.{' Where eyes look wrong when shut, send their rims again as eyes or leave blink out of does.' if blink else ''} A bent wall means the floor line is off. Otherwise it is done, and `next` films it.{soft}",
                change=say(set={lead: {"halo": 20}} if lead else example), next=ask("render", scene=scene), ready=True, moves=list(MOVES), can=list(DOES), camera=say(set={"camera": {"move": "orbit", **({"look": lead} if lead else {}), "seconds": 6}}), **({"life": say(set={lead: {"does": [*things[lead].q.get("does", []), "flutter"], "loose": [[[round(v) for v in p] for p in ((x0, y0), (x1, y0), (x1, y0+.15*(y1-y0)), (x0, y0+.15*(y1-y0)))]]}})} if lead else {}), scene=scene, joints={k: v.round(3).tolist() for k, v in place.joints().items()},
                use={"json": {"shape": "place", "place": name, "material": "picture"}, "alone": {"shape": "place", "place": name, "only": lead or "room", "material": "picture"}, "python": f's.place("{name}")'}, **answer)
