"""Touch-ups: what many pictures of someone cannot agree on, drawn once and put back from exactly there.

Ashen draws the figure as it is now, from a few cameras of its own. An image tool draws the same views again with clean
hair and clothes. Saved under the names given, they go back on the figure from the very cameras they were drawn over, only
at the heights they were asked for, so a face that is right stays as it is. The second round is drawn over the first, so
both show the same thing where they meet. The third shows the arms up. It is worn only as an arm goes up."""
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
from PIL import Image

from .shared import put

START = "over-"
#        name, side, above level, middle of the picture above the chin and its width in centimetres, from and to above the chin, how much it is worn before the others, what is asked for
VIEWS = (((("right", 72, 16), (-10, 60), (-37, 6), 1.2, "clothes"), (("left", -72, 16), (-10, 60), (-37, 6), 1.2, "clothes"), (("crown", 0, 42), (20, 39), (9, 60), .4, "hair")),
         ((("chest", 0, 15), (-4, 54), (-28, 6), 2.2, "clothes"), (("back", 180, 15), (-4, 54), (-28, 6), 2., "clothes"), (("nape", 180, 35), (20, 39), (9, 60), .5, "hair")))
LIFTED = ((("arm", 62, 0), (-3, 64)), (("arm-back", 122, 0), (-3, 64)))     # one arm from ahead and from behind: side as for the right arm, above its joint and the width
UP = {"do": "cheer", "at": 1.4}
FAR = 300.
ASK = {"clothes": "Make the shoulders, the collar, the chest and the upper arms clean and crisp: whole edges, straight seams, every button, strap and badge once, no smears, no doubled lines and no stray patches. Where cloth and skin are mixed up, put them right as the other pictures have them. Leave the face and the hair exactly as they are.",
       "hair": "Make the hair clean: fine crisp strands that run one way, each bun, braid or curl one whole shape, no smears and no patches. The outline of the hair stays. Leave the face and the clothes exactly as they are.",
       "arm": "The arm is up, and the shoulder, the armpit, the upper arm and the side below the armpit are only a blur, because no picture shows them. Draw what is really there. On clothes: one clear seam round the arm where the sleeve is sewn on, the seam under the sleeve, the side seam, and folds that pull from the armpit up along the sleeve and down along the side. On bare skin: a plain, clean armpit, and the edge of the clothes beside it whole. No blur, no smears, no torn or doubled edges. The outline stays. Leave the face, the hair, the collar and the hands exactly as they are."}

FADE = 5.                                        # centimetres over which what a picture with the arms up shows gives way to the others


def camera(here, name):
    """The camera a picture was drawn over, by the name it was saved under."""
    file = here/"over"/(Path(name).stem+".json"); return {k: v for k, v in json.loads(file.read_text()).items() if k != "with"} if file.is_file() else None


def stands(here):
    """The whole pictures the figure is made from, as it says itself, or None when it does not."""
    if not (here/"worn.npz").is_file() or not (here/"overlay.npz").is_file(): return None
    with np.load(here/"worn.npz") as w, np.load(here/"overlay.npz") as o:
        if str(w["key"]) != str(o["key"]): return None
        close = {q["name"] for q in json.loads(str(w["pictures"])) if q["close"]}; return [n for n in json.loads(str(o["names"])) if n not in close]


def dated(here, names):
    """One from before a touch-up said which whole pictures it was drawn with has those of the figure that wears it."""
    old = {f: c for n in names if (f := here/"over"/(Path(n).stem+".json")).is_file() and "with" not in (c := json.loads(f.read_text()))}
    if old and (on := stands(here)): [put(f, json.dumps({**c, "with": on})) for f, c in old.items()]


def gone(here, name, names):
    """The whole pictures a touch-up was drawn with that are not there any more. Without them the body lies elsewhere, and what was drawn over it does not fit."""
    file = here/"over"/(Path(name).stem+".json"); return [n for n in json.loads(file.read_text()).get("with", []) if n not in names] if file.is_file() else []


def posed(here, names):
    """Those of the pictures that show a pose of their own, not how the figure stands."""
    return [n for n in names if (c := camera(here, n)) and "pose" in c]


def rounds(figure, at):
    """Every view worth drawing over, round by round: its name, its camera and what is asked for."""
    k = figure.height/170; out = [[(what, dict(side=side, tip=tip, far=FAR, at=[float(at[0]), float(at[1]), figure.chin+z], size=1/wide, band=[figure.chin+b for b in band], pull=pull), ask) for (what, side, tip), (z, wide), band, pull, ask in some] for some in VIEWS]
    arms = [l.joints[0]/k for l in figure.limbs if "arm" in l.name]
    if figure.rest.join is not None and UP["do"] in figure.mover.can(): out.append([(f"{what}-{'right' if j[0] < at[0] else 'left'}", dict(side=side if j[0] < at[0] else -side, tip=tip, far=FAR, at=[float(j[0]), float(j[1]), float(j[2]+z)], size=1/wide, pose=UP), "arm") for j in arms for (what, side, tip), (z, wide) in LIFTED])
    return out


def seen_from(name, figure, c, back):
    """A scene of the figure alone before such a camera, and the axes of that camera."""
    from .figures import stage
    k = figure.height/170; turn = np.radians([-c["side"], c["tip"]]); mid = np.array(c["at"]); out = np.array([np.sin(turn[0])*np.cos(turn[1]), -np.cos(turn[0])*np.cos(turn[1]), np.sin(turn[1])]); right = np.array([np.cos(turn[0]), np.sin(turn[0]), 0])
    plan = stage(name, figure, [{"life": 0, **({"do": c["pose"]["do"]} if "pose" in c else {})}], aspect="square"); plan["camera"] = dict(eye=((mid+out*c["far"])*k).round(5).tolist(), target=(mid*k).round(5).tolist(), fov=float(np.degrees(2*np.arctan(.5/c["size"]/c["far"])))); plan["objects"].pop("ground")
    plan["light"] = {"direction": [0, -.6, .7], "power": .05, "ambient": .03, "fog": 0, "clouds": 0, "horizon": back, "zenith": back}; return plan, right, np.cross(out, right), out


def wanted(name, figure, reading, here):
    """The next views to be drawn over, each drawn now, or none when all are there."""
    from .figures import load
    from .render import glimpse
    from .scene import Shot
    if getattr(figure, "chin", None) is None or "head" not in figure.named: return []
    have = {Path(n).stem for n in (*reading["around"], *reading["without"])}; made = load(name); k = made.height/170; todo = next((left for some in rounds(figure, made.limbs[made.named["head"]].joints.mean(0)[:2]/k) if (left := [v for v in some if START+v[0] not in have])), [])
    if not todo: return []
    on = stands(here); rest, mover = made.stance, made.mover; was = mover.stance; (here/"over").mkdir(exist_ok=True); out = []
    level = [(n, a) for n, a in reading["around"].items() if not n.startswith(START)]
    edge = np.asarray(Image.open(here/"around"/min(level, key=lambda q: abs(q[1]))[0]).convert("RGB").resize((64, 64)), float)[:12, [*range(8), *range(56, 64)]]/255; back = (np.median(edge, (0, 1))**2.2).round(4).tolist()      # before the backdrop of its own pictures
    try:
        for what, c, ask in todo:
            up = "pose" in c; made.stance = mover.stance = was if up else {"turns": {}}      # its arms where they were in the pictures
            stem = START+what; guide = here/"over"/f"{stem}.jpg"; put(guide, glimpse(Shot(seen_from(name, figure, c, back)[0]), at=c["pose"]["at"] if up else 0, size="1024x1024", quality="film"), quality=95); put(here/"over"/f"{stem}.json", json.dumps({**c, **({"back": back} if up else {}), **({"with": on} if on else {})}))
            near = [n for n, _ in sorted(level, key=lambda q: abs((q[1]-c["side"]+180) % 360-180))[:2]]; first = f" Give it the same seams and folds as {out[-1]['save_as']}, drawn just before, which I give you too." if up and out and out[-1]["side"]*c["side"] > 0 else ""
            out.append(dict(side=c["side"], save_as=f"{stem}.jpg", over=str(guide.resolve()), draw=f"Draw {guide.name} again from exactly the same camera, with everything at the same place and the same size. {ASK[ask]} Take the look from {' and '.join(near)}, which I give you as well.{first} The same light and brightness, no bright rim round the figure, the same plain backdrop."))
    finally: made.stance, mover.stance = rest, was
    return out


def light(c): return np.where(c < .04045, c/12.92, ((c+.055)/1.055)**2.4).astype("f4")


def lifted(name, figure, c, size=1024):
    """The figure as the camera of a view with a pose sees it: the picture, where every point of it lies there and how far ahead, and how much it faces the lens."""
    from .render import Drawing, resolve
    from .scene import Shot
    k = figure.height/170; mid = np.array(c["at"]); plan, right, up, out = seen_from(name, figure, c, c.get("back", [0, 0, 0]))
    how, settings = resolve({"quality": "film", "subframes": 2, "shutter": 0, "samples": 4, "bloom": 0, "detail": 0}, "preview", "hd", size, size, 1, 60); shot = Shot(plan); shot.meshes.update({q: figure for q in shot.meshes if q.startswith("figure")})
    with Drawing(shot, how, settings, (size, size), action="preview") as draw: seen = np.asarray(draw(c["pose"]["at"])()).copy()[..., :3]; p, n = draw.renderer.bent(figure.rest)
    q = p/k-mid; near = q @ out; scale = c["far"]/(c["far"]-near); at = np.stack((.5+c["size"]*scale*(q @ right), .5-c["size"]*scale*(q @ up)), 1); toward = mid+out*c["far"]-p/k; toward /= np.linalg.norm(toward, axis=1, keepdims=True); return seen, at, near, (n*toward).sum(1)


def raised(name, figure, here, names, tell=lambda *a: None):
    """What pictures with the arms up show of places that no other picture can, worn only as an arm goes up. The cloth
    under an arm lies on itself for as long as the arm hangs, so what is there is known from nowhere else."""
    from types import SimpleNamespace
    from scipy.ndimage import binary_closing, distance_transform_edt, gaussian_filter
    from scipy.spatial import cKDTree
    from .around import smooth
    from .crew import hands
    tags = figure.rest.join[1]; hid = (tags >> 2)/63.; tag = tags & 3; k = figure.height/170; p = figure.rest.positions/k; arms = [l.joints[0]/k for l in figure.limbs if "arm" in l.name]; far = np.stack([np.linalg.norm(p-j, axis=1) for j in arms], 1)
    near = (1-smooth(14, 19, far.min(1)))*(tag > 0)*np.where(tag == 1, 1-smooth(3, 6, p[:, 2]-np.array([j[2] for j in arms])[far.argmin(1)]), 1);      # a neck and a collar other pictures show
    side = np.sign([j[0]-np.mean([a[0] for a in arms]) for j in arms])[far.argmin(1)]; S = 1024; seen = np.zeros((len(p), len(names)), figure.rest.worn.seen.dtype); W = np.zeros((len(p), len(names)), "f4"); coats, start = [], []
    for i, l in enumerate(q for q in figure.limbs if "arm" in q.name):      # the outside of an arm other pictures show, with all that is sewn on it
        way = l.joints[1]-l.joints[0]; way /= np.linalg.norm(way); out = np.array([np.sign(way[0]) or 1., 0, 0]); out -= way*(out @ way); m = (tag > 1) & (far.argmin(1) == i); near[m] *= 1-smooth(-.1, .35, figure.rest.normals[m] @ (out/np.linalg.norm(out)))*smooth(4, 7, (p[m]-arms[i]) @ way)*(1-smooth(.1, .4, hid[m]))
    for j, n in enumerate(names):
        c = camera(here, n); new = light(np.asarray(Image.open(here/"around"/n).convert("RGB").resize((S, S), Image.LANCZOS), "f4")/255); now, at, deep, faces = lifted(name, figure, c, S); now = light(now/255.)
        inside = (at > .004).all(1) & (at < .996).all(1); cell = (np.clip(at, 0, .9999)*256).astype(int); cell = cell[:, 1]*256+cell[:, 0]; front = np.full(256*256, -1e9); np.maximum.at(front, cell[inside], deep[inside]); free = inside & (deep > front[cell]-1.2)
        lost = np.zeros(256*256); m = free & (hid > .2) & (tag > 0); np.maximum.at(lost, cell[m], hid[m]); lost = np.kron(lost.reshape(256, 256), np.ones((4, 4)))      # what is new there says nothing about the light
        body = np.zeros(256*256, bool); body[cell[inside]] = True; body = np.pad(binary_closing(np.pad(body.reshape(256, 256), 8, "edge"), iterations=3)[8:-8, 8:-8], 1, "edge"); rim = distance_transform_edt(body)[1:-1, 1:-1]/(c["size"]*256)      # how far inside its outline, in centimetres
        ok = (np.kron(rim, np.ones((4, 4))) > .8) & (gaussian_filter(lost, 6) < .05); soft = lambda a: gaussian_filter(a, 40)
        step = np.log((now+.004)/(new+.004)); usual = np.median(step[ok], 0) if ok.any() else np.zeros(3); ok = ok & (np.abs(step-usual).max(2) < .35); more = soft(ok.astype("f4")); gain = np.exp(usual+np.stack([soft((step[..., a]-usual[a])*ok) for a in range(3)], -1)/(more+.1)[..., None])      # where it shows another thing than before, cloth for skin, that says nothing about the light
        tell(n, "light", np.round(np.exp(usual), 2)); new = np.clip(new*np.clip(gain, .5, 2), 0, 1)
        spot = (np.clip(at, 0, .9999)*256).astype(int); clear = smooth(1.5, 4.5, rim[spot[:, 1], spot[:, 0]])      # the light along its outline belongs to that view
        w = free*smooth(.25, .6, faces)*clear; m = np.flatnonzero(inside & (near > 0) & (side == -np.sign(c["side"])) & (deep > front[cell]-6)); there = np.c_[at[m]/c["size"], deep[m]]; about = w[m][cKDTree(there).query(there, 40, workers=hands())[1]].mean(1)      # in the crease between the two it shows what lies round it
        W[m, j] = np.maximum(w[m], smooth(.05, .35, about))*near[m]; seen["at"][:, j] = np.round((np.clip(at, -.5, 1.5)+.5)/2*65535); dark = np.where(new < .0031308, new*12.92, 1.055*np.maximum(new, 1e-9)**(1/2.4)-.055); coats.append(np.dstack((np.round(dark*255), np.full((S, S), 255))).astype("u1")); start.append([c["side"], c["size"]*S, S, S])
    much = np.minimum(W.max(1)/.25, 1); like = np.c_[p, 3*figure.rest.normals]      # where they end and others show the cloth too, the one turns into the other bit by bit. In a crease no other does
    for part in (tag == 1, tag > 1):
        on, off = (np.flatnonzero(part & q) for q in (much > 0, (much <= 0) & (far.min(1) < 30) & (hid < .1)))
        if len(on) and len(off): much[on] *= np.maximum(smooth(0, FADE, cKDTree(like[off]).query(like[on], 12, workers=hands())[0].mean(1)), smooth(.1, .4, hid[on]))
    seen["face"] = np.round(255*W**3/np.maximum((W**3).sum(1, keepdims=True), 1e-6)*much[:, None]); tell("raised", int((much > 0).sum()), "points"); return SimpleNamespace(pictures=coats, start=np.array(start, "f4"), seen=seen)


def keep(here, more, code):
    """Beside the figure, only for the points that wear them."""
    from .shared import whole
    for old in here.glob("raised-[0-9][0-9].png"): old.unlink()
    on = np.flatnonzero(more.seen["face"].any(1))
    for j, a in enumerate(more.pictures): put(here/f"raised-{j:02d}.png", Image.fromarray(a), compress_level=1)
    with whole(here/"raised.npz") as new: np.savez(new, key=code, on=on, seen=more.seen[on], start=more.start)


def record(here, code):
    if (here/"raised.npz").is_file():
        with np.load(here/"raised.npz") as z:
            if str(z["key"]) == code: return {k: z[k] for k in z.files}


def renumber(here, code, to, undo=None):
    """Follow only this figure's points back through the old mouth and on through a new fit."""
    from .shared import said, whole
    from .sides import counted
    if not (here/"raised.npz").is_file() or not (here/"reading.json").is_file(): return
    names = counted(here, said(here/"reading.json"))["around"]
    if (r := record(here, told(here, str(code), posed(here, names)))) is None: return
    if undo is not None:
        many, went = undo; back = np.full(many, -1); back[went] = to[:len(went)] if to is not None else np.arange(len(went)); to = back
    on = to[r["on"]]; i = np.argsort(on); i = i[on[i] >= 0]
    with whole(here/"raised.npz") as file: np.savez(file, **dict(r, on=on[i], seen=r["seen"][i]))


def kept(here, many, code):
    """What `keep` wrote for just this figure and these pictures, or None."""
    from types import SimpleNamespace
    if (z := record(here, code)) is None: return None
    rows = z["seen"]; seen = np.zeros((many, rows.shape[1]), rows.dtype); seen[z["on"]] = rows; start = z["start"]
    return SimpleNamespace(pictures=[np.asarray(Image.open(p)) for p in sorted(here.glob("raised-[0-9][0-9].png"))], start=start, seen=seen)


def told(here, code, names):
    """What the pictures with the arms up are, on just this figure."""
    h = sha256(code.encode()); [h.update(n.encode()+(here/"around"/n).read_bytes()+json.dumps(camera(here, n)).encode()) for n in sorted(names)]; return h.hexdigest()


def lift(here, name, figure, code, names, tell=lambda *a: None):
    """Put the pictures with the arms up on a figure that has none of them yet. True when there is something new."""
    names = sorted(posed(here, names))
    if not names or figure.rest.join is None or getattr(figure.coat, "raised", None) is not None: return False
    keep(here, raised(name, figure, here, names, tell), told(here, code, names)); return True
