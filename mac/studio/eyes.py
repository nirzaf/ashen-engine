"""Ashen holds its own drawing beside a picture and puts itself right.

The same eyes read both: what this Mac finds in the picture, it looks for in the drawing too, seen from the same
place. Whatever habit those eyes have, they have it twice and it cancels. What is left is how the figure differs,
and that goes back into its shape. Nobody has to mark anything."""
import json

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

from . import match as match_
from .schema import Problem

NAMES = {"contour": 17, "left_brow": 6, "right_brow": 6, "left_eye": 6, "right_eye": 6, "left_pupil": 1, "right_pupil": 1, "nose": 8, "crest": 6, "middle": 10, "lips": 14, "mouth": 6}
SURE = {"contour": .010, "left_brow": .006, "right_brow": .006, "left_pupil": .02, "right_pupil": .02, "nose": .004, "crest": .006, "middle": .012}      # the rest .0035: how far off each may be, as a share of the face
USED = np.concatenate([np.full(n, k not in ("middle", "left_pupil", "right_pupil")) for k, n in NAMES.items()])
TRUST = np.concatenate([np.full(n, SURE.get(k, .0035)) for k, n in NAMES.items()])
PART = np.concatenate([np.full(n, i) for i, n in enumerate(NAMES.values())])


def head_of(image):
    """Where the face is in a picture: its middle and width in pixels. The biggest one, or where a body has its head."""
    from .place import notice
    a = np.asarray(image, float)/255; h, w = a.shape[:2]; _, seen = notice(a)
    if seen.get("faces"): x, y, u, v = max(seen["faces"], key=lambda q: q["box"][2])["box"]; return np.array([x+u/2, y+v*.55]), float(u)
    for body in sorted(seen.get("people", ()), key=len, reverse=True):
        at = [np.array(body[k][:2]) for k in ("nose_1", "head_joint", "left_eye_joint", "right_eye_joint", "left_ear_joint", "right_ear_joint") if k in body]
        neck = body.get("neck_1_joint")
        if len(at) >= 2:
            mid = np.mean(at, 0); wide = np.linalg.norm(mid-neck[:2])*.9 if neck else max(np.ptp(at, axis=0).max()*1.6, 12); return mid, float(max(wide, 12))
    return None


def cropped(image, mid, wide, tile=880):
    """A square of the picture, and how to come back from it."""
    k = tile/wide; lo = np.asarray(mid)-wide/2; return image.transform((tile, tile), Image.AFFINE, (1/k, 0, lo[0], 0, 1/k, lo[1]), Image.BICUBIC), lambda p: np.asarray(p, float)/k+lo


def face(image, mid, wide, looks=6):
    """The marks of a face, looked at several times from slightly different distances. Pixels of the picture, or None."""
    from .place import notice
    rng = np.random.default_rng(4); got = []
    def one(k):
        m, w = (mid, wide*2.) if not k else (mid+shift[k]*wide, wide*size[k]); a, back = cropped(image, m, w); _, seen = notice(np.asarray(a, float)/255)
        if not seen.get("faces"): return None
        q = max(seen["faces"], key=lambda q: q["box"][2])["marks"]
        return back(np.concatenate([q[n] for n in NAMES])) if all(len(q.get(n, ())) == c for n, c in NAMES.items()) else None
    shift, size = rng.uniform(-.12, .12, (looks, 2)), rng.uniform(1.6, 2.5, looks); got = [g for g in match_.shared(one, range(looks)) if g is not None]
    return np.median(got, 0) if len(got) >= max(1, looks//3) else None


def seen_as(name, show, view, mid, wide, tile=880):
    """The sculpture drawn exactly as a picture sees it: the same square of the same pixels."""
    from .scene import Shot
    from .sculpture import draw, scene
    k = np.exp(view.v[3]); e = view.eye; look, up = float(np.degrees(np.arctan2(e[0], -e[1]))), float(np.degrees(np.arcsin(np.clip(e[2], -1, 1))))
    a, s = view.line(np.asarray(mid, float)[None]); c = a[0]; span = 1.6*wide/k; fov = float(2*np.degrees(np.arctan(span/2/view.far))); la, lu = np.radians(look), np.radians(up); side = np.array([np.cos(la), np.sin(la), 0]); tall = np.cross(e, side)
    m = 2*tile; low = 0 if show.doc.get("floats") else show.low
    b = draw(Shot(scene(name, show, look, up, [*(c+[0, 0, low]), span], fov=fov, bright=1.7, ambient=.45), {name: show}), m, lit=False)
    there = lambda v: np.array([m/2+(v-c) @ side*m/span, m/2-(v-c) @ tall*m/span]); at = lambda p: (p-np.asarray(mid)+wide/2)*tile/wide
    p3 = [c, c+side*span*.3, c+tall*span*.3]; A = np.array([[*there(v), 1] for v in p3]); B = np.array([[*at(view(v[None])[0]), 1] for v in p3]); T = np.linalg.solve(B, A); return b.transform((tile, tile), Image.AFFINE, (*T[:, 0], *T[:, 1]), Image.BICUBIC)


def under(view, px, points, normals, step=.12):
    """Which point of a surface lies under each pixel: the nearest one, and of those the one in front."""
    from scipy.spatial import cKDTree
    e = view.eye; ok = np.flatnonzero(normals @ e > .05); q = view(points[ok]); k = np.exp(view.v[3]); d, i = cKDTree(q).query(px, 24); front = (points[ok] @ e)[i]; front[d > d[:, :1]+step*k] = -1e9; return ok[i[np.arange(len(px)), front.argmax(1)]], d[:, 0]/k



# ---- seen from the side --------------------------------------------------------------------------
# No eyes read a face from the side well, but its outline says it all: brow, nose, lips and chin stand against the
# background. The front line of the figure and that of the picture are laid on each other, then paired step by step.
SIDE = {"right": 90, "left": -90}


def front(view, points, normals, low, high, step):
    """The foremost points of a surface as a picture sees it, one for every step down: indices, and pixels."""
    ahead = np.sign((view.turn @ [0, -1., 0])[0]) or 1; ok = np.flatnonzero((points[:, 2] > low) & (points[:, 2] < high) & (np.abs(points[:, 0]) < 3.5)); q = view(points[ok]); row = ((q[:, 1]-q[:, 1].min())/step).astype(int); order = np.lexsort((-ahead*q[:, 0], row)); _, first = np.unique(row[order], return_index=True); i = order[first]; return ok[i], q[i]


def rim(mask, ahead):
    """How far the figure in a picture reaches in the way it faces, for every row. nan where there is none."""
    on = mask > .5; w = on.shape[1]; x = (w-1-np.argmax(on[:, ::-1], 1) if ahead > 0 else np.argmax(on, 1)).astype(float); y = np.arange(len(x)); f = np.clip(x.astype(int), 1, w-2); a, b = mask[y, f], mask[y, np.clip(f+int(ahead), 0, w-1)]; x += ahead*np.clip((a-.5)/np.maximum(a-b, 1e-3), 0, 1); x[~on.any(1)] = np.nan; return x


def laid(line, reach, sizes, tips=(-12, -8, -4, 0, 4, 8, 12)):
    """The size, tilt and place at which a line of the figure lies best on the outline of a picture."""
    best = (9e9,); mid = line.mean(0); n = len(reach); rows = np.arange(0, n, max(1, n//400))
    for s in sizes:
        for tip in tips:
            a = np.radians(tip); q = (line-mid) @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])*s; y = q[None, :, 1]+rows[:, None]; ok = (y.min(1) > 0) & (y.max(1) < n-2)
            if not ok.any(): continue
            y = y[ok]; j = y.astype(int); x = reach[j]*(1-y+j)+reach[j+1]*(y-j)-q[None, :, 0]; bad = np.isnan(x).any(1); x = np.nan_to_num(x); at = np.median(x, 1); off = np.minimum(np.abs(x-at[:, None])/s, .6).mean(1)+9*bad; k = off.argmin()
            if off[k] < best[0]: best = (off[k], s, tip, at[k], rows[ok][k])
    return best


def paired(a, b, size):
    """Which step of one line belongs to which of another: place and way it runs both count."""
    way = lambda q: (lambda t: t/np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9))(np.gradient(gaussian_filter1d(q, 2, axis=0), axis=0))
    c = np.linalg.norm(a[:, None]-b[None], axis=2)/size+1.2*(1-way(a) @ way(b).T); n, m = c.shape; d = np.full((n+1, m+1), 1e9); d[0, :] = 0; back = np.zeros((n, m), int)
    for i in range(n):
        run = 1e9
        for j in range(m):
            z = (d[i, j], d[i, j+1]+.15, run+.15); k = int(z[1] < z[0]); k = 2 if z[2] < z[k] else k; back[i, j] = k; run = z[k]+c[i, j]*(1 if k < 2 else .3); d[i+1, j+1] = run
    i, j = n-1, int(d[n, 1:].argmin()); got = np.zeros(n, int)
    while i >= 0: got[i] = j; k = back[i, j]; i, j = i-(k < 2), max(j-(k != 1), 0)
    return got


# ---- round after round ---------------------------------------------------------------------------
WIDE = 20.                                   # cm: what the marks of a face lie on
BARE = ("skin", "eyes", "brows", "lashes")   # what a face is held beside a picture with


def agree(doc, pictures, rounds=6, tell=None):
    """Shape a face after its pictures, by itself. `pictures` is {name: {"picture": file, "from": side}}.
    Returns {name: read} for `match`, how far off it ended in cm, and the names it could not read."""
    from . import human, sculpture as sc
    from .place import notice
    say = tell or (lambda *a: None); bare = json.loads(json.dumps({k: v for k, v in doc.items() if k not in ("match", "spots")})); bare["parts"] = {k: v for k, v in bare["parts"].items() if v.get("from") == "body" or v.get("grow") in ("brows", "lashes") or "eye" in v}
    faces, sides, lost = {}, {}, []
    for n, q in pictures.items():
        im = sc.ImageOps.exif_transpose(Image.open(sc.Path(q["picture"]).expanduser())).convert("RGB"); turn = SIDE.get(q.get("from"), q.get("from") if isinstance(q.get("from"), (int, float)) else 0)
        if abs(turn) > 65: sides[n] = im, turn; continue
        at = head_of(im); L = at and face(im, *at)
        if L is None: lost.append(n); continue
        lo, hi = L.min(0), L.max(0); mid = (lo+hi)/2; w = float((hi-lo).max()); L = face(im, mid, w) if face(im, mid, w) is not None else L; faces[n] = im, mid, w*1.9, L
    if not faces: return {}, {}, [*pictures]
    done = sc.build(bare); skin = sc.person(bare); p, nn = done.made[skin][:2]; head = np.flatnonzero(p[:, 2] > human.EYES-24); P, N = p[head].astype(float), nn[head].astype(float); mid0 = [0, 0, human.EYES-3.]
    v0 = match_.View([0, 0, 0, np.log(22), 440, 440], WIDE*8, mid0); R = face(seen_as("own", done.shaped, v0, [440, 440], 880), np.array([440, 440.]), 420.)
    if R is None: return {}, {}, [*pictures]
    base, _ = under(v0, R, P, N); inner = np.isin(PART, [1, 2, 3, 4, 7, 10]); at = {n: base for n in faces}; views = {n: match_.seat(P[base][inner], q[3][inner], WIDE*8, mid0) for n, q in faces.items()}; lead = {n: np.zeros((len(PART), 2)) for n in faces}; reads = {}; best = (9e9, None, None); masks = {}
    for n, (im, turn) in sides.items(): m, _ = notice(np.asarray(im, float)/255); masks[n] = m[max(range(len(m)), key=lambda i: m[i].sum())] if len(m) else None
    for n in [n for n, m in masks.items() if m is None]: lost.append(n); sides.pop(n)
    read = lambda q, to, trust: dict(at=q.round(3).tolist(), to=to.round(2).tolist(), trust=np.asarray(trust).round(5).tolist(), wide=WIDE); off = {}
    for r in range(rounds+1):
        off = {}
        def look(n):
            im, mid, w, L = faces[n]; q = face(seen_as("own", done.shaped, views[n], mid, w), np.array([440, 440.]), 880/1.9); return None if q is None else q*w/880+mid-w/2
        for n in faces:
            back = look(n)
            if back is None: continue
            im, mid, w, L = faces[n]; k = np.exp(views[n].v[3]); err = L-back; off[n] = np.linalg.norm(err, axis=1)/k; now = done.shape(P) if r else P; at[n], _ = under(views[n], back, now, N); cap = .05*WIDE*k; lead[n] = np.clip(lead[n]+.6*err*(r > 0), -cap, cap); reads[n] = read(P[at[n]][USED], (L+lead[n])[USED], TRUST[USED])
        for n, (im, turn) in sides.items():
            now = done.shape(P) if r else P; z = {k: now[base[PART == i]][:, 2] for i, k in enumerate(NAMES)}; chin, eye = z["contour"].min(), z["left_pupil"].mean(); ahead = 1 if turn > 0 else -1
            v = views.get(n) if n in views and r > 1 else match_.View([*Rotation.from_euler('z', turn, degrees=True).as_rotvec(), 0, 0, 0], WIDE*8, mid0); reach = rim(masks[n], ahead); i, q = front(v, now, N, chin-.6, eye-.4, .12*np.exp(v.v[3])); size = np.exp(v.v[3])
            if n in views and r > 1: got = laid(q, reach, np.linspace(.94, 1.06, 7), (-3, 0, 3))
            else: tall = len(reach)/max(np.ptp(q[:, 1]), 1e-6); got = laid(q, reach, np.geomspace(.06, .8, 60)*tall)
            c, s, tip, x, y = got; a = np.radians(tip); on = (q-q.mean(0)) @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])*s+[x, y]; size = size*s
            rows = np.arange(max(0, int(on[:, 1].min()-.6*size)), min(len(reach)-1, int(on[:, 1].max()+.6*size))); line = np.stack((reach[rows], rows), 1); line = line[~np.isnan(line[:, 0])]; line = match_.even(line, .1*size); j = paired(on, line, .5*size); far = np.linalg.norm(line[j]-on, axis=1)/size; ok = far < 1.6; pick = np.flatnonzero(ok)[::3]
            off[n] = far; reads[n] = read(P[i][pick], line[j][pick], np.full(len(pick), .005))
        if not off: break
        mean = {n: float(np.mean(e[USED] if n in faces else e)) for n, e in off.items()}; total = float(np.mean(list(mean.values()))); say(r, {n: round(e, 3) for n, e in mean.items()}, {k: [round(float(off[n][PART == i].mean()), 2) for n in faces if n in off] for i, k in enumerate(NAMES)} if tell else "")
        if r and total < best[0]: best = total, used, mean
        if r == rounds: break
        used = json.loads(json.dumps(reads)); done = sc.build({**bare, "match": {n: {"picture": pictures[n]["picture"], "read": q} for n, q in used.items()}}); views = dict(done.views)
    return best[1] or {}, best[2] or {}, lost
