"""A figure from pictures taken all round it.

One law: every picture is the truth from where it was taken. The outlines of all of them hold the solid between
them, and what each one shows lies on that solid. Seen from where a picture was taken the figure is that picture,
and in between two it goes from the one to the other.

A folder of pictures is all it takes. Whole pictures show the figure from top to toe, close ones the top of it.
Ashen works out where each was taken from, lays them on each other and says which side it has not seen."""
from concurrent.futures import ThreadPoolExecutor
import ctypes as ct
import re
from types import SimpleNamespace
import warnings

import numpy as np
from PIL import Image, ImageOps
from scipy.ndimage import binary_closing, binary_erosion, binary_opening, distance_transform_edt, binary_fill_holes, binary_propagation, gaussian_filter, grey_dilation, grey_erosion, binary_dilation, label, map_coordinates, maximum_filter
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from . import eyes, visage
from .bones import Bent, Binding, Limb, Skeleton, outer, told
from .match import View, seat, shared
from .place import native, notice
from .schema import Problem
from .sculpt import Figure

POOL = ThreadPoolExecutor(10)
MOST = 32                                        # pictures a figure can wear: coreWornMost in Core.metal and wornMost in Core.mm
TALL = 170.                                      # it is worked on at this height, in centimetres
WORDS = {"front": 0, "back": 180, "behind": 180, "rear": 180, "right": 90, "left": -90}
MARKS = np.isin(eyes.PART, [i for i, n in enumerate(eyes.NAMES) if n not in ("contour", "left_pupil", "right_pupil")])
# Where those marks lie on a plain face, in centimetres from their middle: right, back and up. Every face is a stretch of it.
FACE = np.array([
    -5.5, 2.4, 4.5, -3.3, 0.3, 5.1, -1.1, -0.5, 4.7, -1.2, -0.1, 4, -3.3, 0.6, 4.5, -5.4, 2.1,
    4.1, 5.5, 2.4, 4.5, 3.3, 0.3, 5.1, 1.1, -0.5, 4.7, 1.2, -0.1, 4, 3.3, 0.6, 4.5, 5.4,
    2.1, 4.1, -4.3, 2.4, 2.9, -3.4, 1, 3.4, -2.5, 1.1, 3.3, -1.6, 1.3, 2.8, -2.5, 2.9, 2.6,
    -3.1, 2.9, 2.6, 4.3, 2.4, 2.9, 3.4, 1, 3.4, 2.5, 1.1, 3.3, 1.6, 1.3, 2.8, 2.5, 2.9,
    2.6, 3.5, 1.1, 2.9, 0, -0.7, 1.9, -1.1, -0.2, 0, -1.2, -0.9, -1.2, -0.7, -0.8, -1.3, 0,
    -1.6, -1.4, 1, -1, -1.3, 1.2, -0.9, -1.2, 1.1, -0.2, 0, 0, -0.3, 3.2, 0, -0.7, 1.9,
    0, -1.6, 0.7, 0, -2.4, -0.5, -0.9, -1.5, -0.7, 0.9, -1.5, -0.7, 0, -0.3, 3.2, 0, -0.7,
    1.9, 0, -1.6, 0.7, 0, -2.4, -0.5, 0, -1.6, -1.4, 0, -0.7, -3.2, 0, -0.7, -3.5, 0,
    -0.6, -3.6, 0, -0.3, -4.5, 0, 0.8, -7.2, -1.2, -0.5, -3.2, -0.7, -0.7, -3.2, -0.2, -0.7, -3.2,
    0.2, -0.7, -3.2, 0.7, -0.7, -3.2, 1.2, -0.5, -3.2, 1.5, -0.3, -3.2, 2.1, 0.2, -3.2, 1.6, -0,
    -3.9, 0.8, -0.3, -4.4, 0, -0.3, -4.5, -0.8, -0.3, -4.4, -1.6, -0, -3.9, -2.1, 0.2, -3.2, -0.8,
    -0.6, -3.4, 0, -0.7, -3.5, 0.8, -0.6, -3.4, 0.9, -0.5, -3.4, 0, -0.6, -3.6, -0.8, -0.6, -3.4,
]).reshape(-1, 3)
smooth = lambda a, b, x: (lambda t: t*t*(3-2*t))(np.clip((x-a)/(b-a), 0, 1))
turned = lambda a: (a+180) % 360-180


# ---- reading the pictures ------------------------------------------------------------------------
def side_of(name):
    """The side a file name says a picture was taken from, in degrees: 0 from the front, 90 with its right side to the lens. None when it does not say."""
    name = name.lower(); words = [w for w in WORDS if w in name]; left = "left" in words; said = None
    if words:
        x, y = np.sum([[np.sin(np.radians(WORDS[w])), np.cos(np.radians(WORDS[w]))] for w in words], 0); said = float(np.degrees(np.arctan2(x, y))) if np.hypot(x, y) > .1 else None
    got = re.findall(r"(\d{1,3})\s*(?:deg|°)", name) or re.findall(r"(?<!\d)(\d{3})(?!\d)", name) or re.findall(r"[-_ ](\d{1,3})$", name)
    if got and int(got[-1]) <= 360:
        a = float(got[-1]); a = -a if left and a <= 180 else a
        if said is None or abs(turned(a-said)) < 60: return turned(a)
    return said


class Picture:
    """One of them: its dots, its outline and the side it was taken from."""

    def __init__(self, file, side):
        im = ImageOps.exif_transpose(Image.open(file)).convert("RGB"); im.thumbnail((2048, 2048), Image.LANCZOS)
        self.image, self.side = im, float(side); self.lost = None; self.bare = bool(re.search(r"bare|no.?arms", str(getattr(file, "stem", file)).lower())); self.rgb = np.asarray(im, "f4")/255; masks, self.found = notice(self.rgb.astype(float)); self.tall, self.wide = self.rgb.shape[:2]
        self.mask = masks[max(range(len(masks)), key=lambda i: masks[i].sum())] if len(masks) else np.zeros(self.rgb.shape[:2], "f4"); own = self.mask > .5; self.empty = own.mean() < .01
        if self.empty: return
        self.body = {k: np.array(v[:2], float) for k, v in max(self.found.get("people", [{}]), key=len, default={}).items() if len(v) < 3 or v[2] > .2}; self.floor = None; self.off_the_floor(); self.between_strands(); own = self.mask > .5; self.shift = self.give = None
        if self.bare:                                                  # drawn without its arms, to show what they hang in front of
            arms = ("shoulder", "forearm", "hand"); self.body = {k: v for k, v in self.body.items() if not any(a in k for a in arms)}; self.found["people"] = [{k: v for k, v in q.items() if not any(a in k for a in arms)} for q in self.found.get("people", [])]
        self.rows = np.flatnonzero(own.any(1)); self.close = bool(own[-3:].any(0).mean() > .12)            # cut off by its lower edge
        self.away = distance_transform_edt(~own)-distance_transform_edt(own)                              # pixels beyond the outline, less than nothing inside
        soft = gaussian_filter(self.away, 1.5); gy, gx = np.gradient(soft); y, x = np.nonzero(own & ~binary_erosion(own, border_value=1)); keep = (x > 3) & (x < self.wide-4) & (y > 3) & (y < self.tall-4); y, x = y[keep], x[keep]
        n = np.stack((gx[y, x], gy[y, x]), 1); n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-6); self.rim, self.way = np.stack((x+.5, y+.5), 1)-n*self.away[y, x][:, None], n


    def between_strands(self):
        """What looks like the backdrop and is open to it is backdrop: between loose hairs an outline is seldom right."""
        own = self.mask > .5; H = np.flatnonzero(own.any(1)); H = H[-1]-H[0]+1; far = distance_transform_edt(~own) > .014*H; s = .03*H; w = gaussian_filter(far.astype("f4"), s)+1e-5; bg = np.stack([gaussian_filter(self.rgb[..., j]*far, s)/w for j in range(3)], -1)
        like = (np.linalg.norm(gaussian_filter(self.rgb, (.7, .7, 0))-bg, axis=-1) < .13) & (w > .02); take = binary_propagation(~own, mask=~own | like) & own
        if take.sum() < .012*own.sum(): self.mask = np.where(take, 0, self.mask).astype("f4")      # any more of it, and colour does not tell the two apart

    def off_the_floor(self):
        """What someone stands on is not part of them. Below the ankles, colour tells the feet from it."""
        feet = [self.body[k] for k in ("left_foot_joint", "right_foot_joint") if k in self.body]; own = self.mask > .5
        if not feet: return
        rows = np.flatnonzero(own.any(1)); H = rows[-1]+1-rows[0]; top = int(min(f[1] for f in feet)); y, x = np.mgrid[:self.tall, :self.wide]; low = y > top
        across = np.min([np.abs(x-f[0]) for f in feet], 0); under = np.min([np.hypot(x-f[0], (y-f[1]-.03*H)) for f in feet], 0); there = own & low
        if not there.any() or (there & (across > .19*H)).sum() < .1*there.sum() and np.ptp(x[there]) < np.ptp([f[0] for f in feet])+.24*H: return
        from .bring import part_from
        self.floor = top-.01*H; box = slice(max(0, top-int(.05*H)), self.tall); sure = own & (~low | (under < .025*H)); never = ~own | low & (across > .14*H) | (y > max(f[1] for f in feet)+.085*H); rgba = np.dstack((self.rgb, np.ones(own.shape))).astype(float)
        got = part_from(rgba[box], sure[box], never[box]); self.mask = self.mask.copy(); m = self.mask[box]; b = low[box]; got = got*binary_opening(got > .5, iterations=max(1, round(.006*H))); m[b] = np.minimum(m, got)[b]

    def off(self, at):
        """The other way: which dot of the camera shows a dot of this picture."""
        u = np.asarray(at, float)
        for _ in range(4 if self.shift is not None else 0): u = at-(self.on(u)-u)
        return u

    def on(self, u):
        """Where the dots a camera sees lie on this picture, once the ways it differs from the others are allowed for."""
        if self.shift is None: return u
        c = [np.asarray(u)[..., 1]/16-.5, np.asarray(u)[..., 0]/16-.5]; return u+np.stack([map_coordinates(self.shift[..., j], c, order=1, mode="nearest") for j in (0, 1)], -1)


def seen_from(side, tip=0., roll=0.): return Rotation.from_euler("zxy", [side, tip, roll], degrees=True).as_rotvec()


def side_now(view): e = view.eye; return float(np.degrees(np.arctan2(-e[0], -e[1])))


# ---- where each was taken from ---------------------------------------------------------------------
def clear(p, paths):
    """How far points are from the arms, in centimetres."""
    far = np.full(p.shape[:-1], 1e9)
    for path in paths:
        for a, b in zip(path[:-1], path[1:]): m = b-a; t = np.clip((p-a) @ m/(m @ m), 0, 1); far = np.minimum(far, np.linalg.norm(p-a-t[..., None]*m, axis=-1))
    return far


def beyond(q, view, p):
    """How far points lie outside the outline of a picture, in centimetres. Nothing is known past its borders."""
    u = q.on(view(p)); at = [u[..., 1]-.5, u[..., 0]-.5]; far = map_coordinates(q.solid, at, order=1, mode="nearest")/np.exp(view.v[3])
    if q.give is not None: far = far-map_coordinates(q.give, [a/4-.375 for a in at], order=1, mode="nearest")
    if q.lost is not None: far = np.where(clear(p, q.lost) < 9, -99., far)
    return np.where(((u[..., 0] < 0) | (u[..., 0] > q.wide) | (u[..., 1] > min(q.tall, q.floor or 1e9))), -99., far)


def edges(q, view, p, near=None, reach=6.):
    """The outline of a picture beside the outline of the solid: the points of the solid, the dots of the outline, which way is out, and how far beyond it the solid reaches in centimetres."""
    k = np.exp(view.v[3]); cell = max(1., .22*k); u = q.on(view(p)); c = np.floor(u/cell).astype(int); lo = c.min(0)-2; c -= lo; size = c.max(0)+3; grid = np.zeros(size[::-1], bool); grid[c[:, 1], c[:, 0]] = True; grid = binary_closing(grid, iterations=3)
    band = grid & ~binary_erosion(grid, iterations=2); i = np.flatnonzero(band[c[:, 1], c[:, 0]]); rim, way = q.rim[::max(1, len(q.rim)//900)], q.way[::max(1, len(q.rim)//900)]
    d, j = cKDTree(u[i]).query(rim, 10, distance_upper_bound=reach*k); ok = np.isfinite(d[:, 0]); d, j, rim, way = d[ok], np.minimum(j[ok], len(i)-1), rim[ok], way[ok]; out = np.where(np.isfinite(d), ((u[i][j]-rim[:, None])*way[:, None]).sum(2), -1e9); far = np.where(np.isfinite(d), d, 1e9); out = np.where(far < far[:, :1]+1.2*cell, out, -1e9); at = i[j[np.arange(len(j)), out.argmax(1)]]; e = out.max(1)/k
    if near is not None: ok = (p[at][:, 2] > near+1); at, e, way, rim = at[ok], e[ok], way[ok], rim[ok]
    return at, rim, way, e


def eased(pictures, views, sure, grid, known, near=None, limit=None, rounds=3, wide=12., tall=3.):
    """Drawn pictures of one thing never quite agree. Ease every one of them sideways, a height at a time, until its outline lies
    on what the others hold. Its own width is left alone, so the solid gets no thinner for the ways they differ. A whole figure is eased
    gently, or its straight legs would come out wavy."""
    shell = (lambda F: F) if limit is None else (lambda F: np.maximum(F, limit))
    for _ in range(rounds):
        cloud = grid.skin(shell(grid.both(list(known.values()))))
        if len(cloud) < 100: raise Problem("set", "These pictures do not fit together as one figure. Look at each side in `sides`: 0 from the front, 90 facing the right edge of the picture, -90 the left, 180 from behind. Leave out a page that shows several views at once")
        def one(k):
            q, v = pictures[k], views[k]; size = np.exp(v.v[3]); q.solid = solid(q, v); at, rim, way, e = edges(q, v, cloud, near); flat = np.abs(way[:, 0]); a, d, w = v(cloud[at]), -e*np.sign(way[:, 0]), flat**2/(1+(e/2.5)**2)
            if k in sure: m, px, trust = sure[k]; f = v(m); a, d, w = np.concatenate((a, f)), np.r_[d, (px-q.on(f))[:, 0]/size], np.r_[w, 3*trust]      # the face stays where it is
            y, x = np.mgrid[8:q.tall+16:16, 8:q.wide+16:16]; g = np.stack((x.ravel(), y.ravel()), 1); z = np.exp(-(((g[:, None, 0]-a[None, :, 0])/size/wide)**2+((g[:, None, 1]-a[None, :, 1])/size/tall)**2)/2)*w; s = (z @ d)/(z.sum(1)+3)*size
            old = np.zeros((*x.shape, 2)) if q.shift is None else q.shift; new = old.copy(); new[..., 0] += gaussian_filter(s.reshape(x.shape), 1.); return k, new
        for k, new in list(POOL.map(one, pictures)): pictures[k].shift = new
        known = dict(zip(pictures, POOL.map(lambda k: grid.known(k, pictures[k], views[k]), pictures)))
    return known


def covered(pictures, views, grid, known, limit, floor, rounds=3, reach=5., tell=lambda *a: None):
    """Every picture shows something real all over. Where the solid falls short of one, others have cut it away: find how deep it would have to
    lie for them to mind the least, and have those give way there."""
    shell = (lambda F: F) if limit is None else (lambda F: np.maximum(F, limit))
    for r in range(rounds):
        F = shell(grid.both(list(known.values()))).reshape(grid.n); field = lambda p: grid.sample(F, p); asks, short = [], {}
        def one(k):
            q, v = pictures[k], views[k]; size = np.exp(v.v[3]); step = max(2, round(.35*size)); u, P, cell = traced(field, v, q, step); y, x = np.mgrid[step//2:q.tall:step, step//2:q.wide:step]; there = np.zeros(x.shape, bool); there[cell[:, 1], cell[:, 0]] = True; px = np.stack((x, y), 2)+.5; w = q.on(px); inside = map_coordinates(q.solid, [w[..., 1]-.5, w[..., 0]-.5], order=1, mode="nearest") < -.15*size
            m = inside & ~there; near = cKDTree(u).query(px[m]); ok = near[0] < reach*size; dot, P = px[m][ok], P[near[1][ok]]; short[k] = float(m.sum()/max(1, inside.sum()))
            if not len(dot): return np.zeros((0, 3))
            a, d = v.line(dot); t0 = ((P-a)*d).sum(1)/(d*d).sum(1); T = np.arange(-reach, reach+.1, .7); Q = a[:, None]+d[:, None]*(t0[:, None]+T/np.linalg.norm(d, axis=1)[:, None])[..., None]; cost = np.repeat(.03*np.abs(T)[None], len(Q), 0)
            for n in pictures: cost = cost+np.maximum(beyond(pictures[n], views[n], Q.reshape(-1, 3)).reshape(cost.shape), 0)*(n != k)
            best = Q[np.arange(len(Q)), cost.argmin(1)]; return best[(best[:, 2] > (floor[k] if isinstance(floor, dict) else floor)) & (cost.min(1) < 12)]
        P = np.concatenate(list(POOL.map(one, pictures))); tell("short", r, {k: round(v, 3) for k, v in short.items()})
        if len(P) < 20: break
        def way(k):
            q, v = pictures[k], views[k]; size = np.exp(v.v[3]); need = beyond(q, v, P)+.2; m = need > 0; g = np.zeros((q.tall//4+1, q.wide//4+1), "f4"); u = np.clip((q.on(v(P[m]))/4).astype(int), 0, [g.shape[1]-1, g.shape[0]-1]); np.maximum.at(g, (u[:, 1], u[:, 0]), need[m]); n = max(1, round(.35*size/4)); y, x = np.mgrid[-n:n+1, -n:n+1]
            return gaussian_filter(grey_dilation(g, footprint=x*x+y*y <= n*n+1), .8*n)
        for k, g in zip(pictures, list(POOL.map(way, pictures))): pictures[k].give = g if pictures[k].give is None else pictures[k].give+g
        known = dict(zip(pictures, POOL.map(lambda k: grid.known(k, pictures[k], views[k]), pictures)))
    return known


def jaw(pictures, views, grid, known, face, joints, tell=lambda *a: None):
    """A chin that a few pictures draw lower would hang as a shelf before the neck, and it shows from every other side. Under the mouth most of them decide."""
    if face is None or joints is None: return known
    mouth, neck = face[:, 2].min(), joints["neck_1_joint"]; p = grid.at; at = np.flatnonzero((p[:, 2] < mouth) & (p[:, 2] > neck[2]+4) & (np.abs(p[:, 0]-face[:, 0].mean()) < 7) & (p[:, 1] < neck[1]) & (p[:, 1] > face[:, 1].min()-1))
    own = {k: q.give for k, q in pictures.items()}
    for q in pictures.values(): q.give = None
    out = dict(zip(pictures, POOL.map(lambda k: beyond(pictures[k], views[k], p[at]), pictures))); cut = np.sum([a > .3 for a in out.values()], 0) >= max(3, .3*len(pictures)); tell("jaw", int(cut.sum()))
    for k, q in pictures.items():
        q.give = own[k]; m = cut & (out[k] > 0)
        if q.give is None or not m.any(): continue
        g = np.zeros(q.give.shape, "f4"); u = np.clip((q.on(views[k](p[at][m]))/4).astype(int), 0, [g.shape[1]-1, g.shape[0]-1]); g[u[:, 1], u[:, 0]] = 1; n = max(1, round(.4*np.exp(views[k].v[3])/4)); y, x = np.mgrid[-n:n+1, -n:n+1]
        q.give = q.give*(1-gaussian_filter(grey_dilation(g, footprint=x*x+y*y <= n*n+1), .4*n))
    return dict(zip(pictures, POOL.map(lambda k: grid.known(k, pictures[k], views[k]), pictures)))


def lean(q, view, cloud, marks=None, near=None, rounds=14, loose=(6., 2.5, 2.5, .03), reach=6., much=1.):
    """Lay the outline of the solid on the outline of a picture by moving the camera. `marks` are places both know: (points, pixels, trust)."""
    first = view; k0 = np.exp(view.v[3]); p = cloud if near is None else cloud[cloud[:, 2] > near]
    for r in range(rounds):
        k = np.exp(view.v[3]); at, _, way, e = edges(q, view, p, near, reach)
        Jv = view.slope(p[at])[1]; J = [np.einsum("nd,ndk->nk", way, Jv)/k]; w = [np.where(e > 0, much, 1)/np.sqrt(1+(e/max(.5, 4*.8**r))**2)]; res = [e]      # the solid still holds more than there is, but never less
        if marks is not None and len(marks[0]): m, px, trust = marks; s = ((view(m)-px)/k); J.append((view.slope(m)[1]/k).reshape(-1, 6)); g = np.sqrt((s*s).sum(1)); w.append(np.repeat(trust/np.sqrt(1+(g/.4)**2), 2)); res.append(s.ravel())
        share = [1/np.sqrt(max(len(a), 1)) for a in res]; share[1:] = [1.5*a for a in share[1:]]; J = np.concatenate([a*(b*c)[:, None] for a, b, c in zip(J, w, share)]); res = np.concatenate([a*b*c for a, b, c in zip(res, w, share)])
        # a camera on the way round stays about level, at about the same size, near the side it was said to be on
        now = (Rotation.from_rotvec(view.v[:3])*Rotation.from_rotvec(first.v[:3]).inv()).as_rotvec(); axis = first.turn[:, 2]; sig = np.radians(loose[1])*np.eye(3)+(np.radians(loose[0])-np.radians(loose[1]))*np.outer(axis, axis); hold = .25*np.linalg.inv(sig)
        P = np.zeros((4, 6)); P[:3, :3] = hold; P[3, 3] = .25/loose[3]; pr = np.r_[hold @ now, .25*(view.v[3]-first.v[3])/loose[3]]
        step = np.linalg.lstsq(np.vstack((J, P, 1e-6*np.eye(6))), -np.r_[res, pr, np.zeros(6)], rcond=None)[0]; view = view.moved(step)
        if np.abs(step[:4]).max() < 2e-4 and np.abs(step[4:]).max() < .05: break
    return view, float(np.mean(np.minimum(np.abs(e), 3)*np.where(e > 0, much, 1)))


def seen_marks(q, m):
    """How far to trust the marks of a face. From the side the far eye is made up, and lands beyond the head: that whole half is not there to see."""
    inside = -map_coordinates(q.away, [m[:, 1]-.5, m[:, 0]-.5], order=1, mode="nearest")/np.ptp(m[:, 1]); eye = np.isin(eyes.PART, [i for i, n in enumerate(eyes.NAMES) if n in ("left_eye", "right_eye")])[MARKS]; w = np.ones(len(m)); side = FACE[:, 0]
    for a in (-1, 1):
        if inside[eye & (side*a > 0)].min() < .012: w[side*a > .05] = 0; w[np.abs(side) <= .05] = .6
    return w


def faced(marks, trust, far, sides, rounds=40, stiff=(.12, .35, .12), loose=(.25, .5, .25), firm=400.):
    """One face, seen in many pictures: what it looks like in the round, and where each picture was taken from. `marks` are the pixels of
    MARKS for every picture and `far` how far away its camera is. Two cameras are enough to tell how deep a face is, the rest confirm it."""
    X, mid = FACE.copy(), np.zeros(3); views = {k: seat(X, q, far[k], mid) for k, q in marks.items()}; s, D, n = np.zeros(3), np.zeros_like(X), len(X); N = 3+3*n; rows = np.arange(n)
    for _ in range(rounds):
        q = FACE*np.exp(s); X = q+D; A, b, own = np.zeros((N, N)), np.zeros(N), {}
        for k, v in views.items():
            size = np.exp(v.v[3]); e = ((marks[k]-v(X))/size).ravel(); Jp, Jv = v.slope(X); Jp, Jv = Jp/size, (Jv/size).reshape(-1, 6); w = np.repeat(trust[k]/(1+(np.hypot(*e.reshape(-1, 2).T)/.35)**2), 2)
            J = np.zeros((n, 2, N)); J[:, :, :3] = Jp*q[:, None]
            for a in range(3): J[rows, :, 3+3*rows+a] = Jp[:, :, a]
            J = J.reshape(-1, N); JW = (J*w[:, None]).T; C = JW @ Jv; M, g = (Jv*w[:, None]).T @ Jv+1e-9*np.eye(6), Jv.T @ (w*e)
            if k in sides: up = np.r_[v.turn[:, 2], 0, 0, 0]; M += firm*np.outer(up, up); g += firm*up*np.radians(turned(sides[k]-side_now(v)))      # half a face says little about how far round it is, and a side is what people call a side
            H = np.linalg.inv(M); A += JW @ J-C @ H @ C.T; b += JW @ e-C @ (H @ g); own[k] = H, C, g
        P = np.r_[(.15/np.array(stiff))**2, np.tile((.15/np.array(loose))**2, n)]; d = np.linalg.solve(A+np.diag(P), b-P*np.r_[s, D.ravel()]); s, D = s+d[:3], D+d[3:].reshape(-1, 3)
        for k, (H, C, g) in own.items(): views[k] = views[k].moved(H @ (g-C.T @ d))
        if np.abs(d).max() < 1e-4: break
    X = FACE*np.exp(s)+D
    # A picture stands upright. If the cameras lean over more the further round they are, it is the face that was nodding.
    def nod(a): R = Rotation.from_rotvec([a, 0, 0]); return R, {k: View([*(Rotation.from_rotvec(v.v[:3])*R.inv()).as_rotvec(), *v.v[3:]], v.far, v.mid) for k, v in views.items()}
    def lean_of(some): return sum(float(e @ [0, .1, 1]) for e in (Rotation.from_rotvec(v.v[:3]).as_euler("zxy")**2 for v in some.values()))
    R, views = nod(min(np.radians(np.arange(-20, 20.1, .25)), key=lambda a: lean_of(nod(a)[1]))); X = R.apply(X); return X, views, {k: float(np.average(np.linalg.norm(v(X)-marks[k], axis=1), weights=trust[k])/np.exp(v.v[3])) for k, v in views.items()}


# Where the joints of someone standing are, in centimetres, and how far off that guess may be. The other side is the same.
STANDS = {"neck_1_joint": (0, 2, 142, 4), "left_shoulder_1_joint": (17, 2, 138, 4), "left_forearm_joint": (24, 3, 110, 14), "left_hand_joint": (28, -2, 88, 20), "root": (0, 0, 92, 4), "left_upLeg_joint": (9, 0, 92, 4), "left_leg_joint": (10, -1, 49, 8), "left_foot_joint": (10, 2, 10, 10)}
STANDS.update({k.replace("left", "right"): (-x, y, z, e) for k, (x, y, z, e) in STANDS.items() if k[:4] == "left"})
OTHER = lambda k: k.replace("left", "r-").replace("right", "left").replace("r-", "right")


def stood(pictures, views, sure, tell, rounds=40):
    """One stance, seen in many pictures: where its joints are, and where each picture was taken from. A joint is one place in all of them."""
    names = list(STANDS); J0 = np.array([STANDS[k][:3] for k in names], float); loose = np.array([STANDS[k][3] for k in names], float); some = [k for k in pictures if sum(n in STANDS for n in pictures[k].body) > 7]
    if len(some) < 3: return None
    X = J0.copy(); have = {k: [i for i, n in enumerate(names) if n in pictures[k].body] for k in some}; px = {k: np.array([pictures[k].body[names[i]] for i in have[k]]) for k in some}; trunk = [i for i, n in enumerate(names) if "neck" in n or "root" in n or "shoulder" in n or "upLeg" in n]
    for k in some:
        if k in sure: continue
        m = [i in trunk for i in have[k]]; v = views[k]; views[k] = View([*v.v[:4], *(v.v[4:]+(px[k][m]-v(X[have[k]])[m]).mean(0)*[1, 0])], v.far, v.mid)
    first = {k: views[k] for k in some}; n = len(names)
    for r in range(rounds):
        N = 3*n+6*len(some); A, b = np.zeros((N, N)), np.zeros(N); hold = np.repeat(1/loose**2, 3); A[range(3*n), range(3*n)] = hold; b[:3*n] = -hold*(X-J0).ravel(); err = {}
        for a, k in enumerate(some):
            v, i = views[k], np.array(have[k]); size = np.exp(v.v[3]); Jp, Jv = v.slope(X[i]); e = (px[k]-v(X[i]))/size; far = np.hypot(*e.T); err[k] = float(np.median(far)); w = .5/(1+(far/3)**2); J = np.zeros((len(i), 2, N)); row = np.arange(len(i)); c = 3*n+6*a
            for d in range(3): J[row, :, 3*i+d] = Jp[:, :, d]/size
            J[:, :, c:c+6] = Jv/size; JW = J*w[:, None, None]; A += np.einsum("nij,nik->jk", JW, J); b += np.einsum("nij,ni->j", JW, e)
            if k in sure: m, at, _ = sure[k]; e = (at-v(m))/size; J = v.slope(m)[1]/size; w = 2*sure[k][2]/(1+(np.hypot(*e.T)/.5)**2); A[c:c+6, c:c+6] += np.einsum("n,nij,nik->jk", w, J, J); b[c:c+6] += np.einsum("n,nij,ni->j", w, J, e)
            o = first[k]; now = (Rotation.from_rotvec(v.v[:3])*Rotation.from_rotvec(o.v[:3]).inv()).as_rotvec(); axis = o.turn[:, 2]; sig = np.radians(1.5)*np.eye(3)+np.radians((8 if k in sure else 18)-1.5)*np.outer(axis, axis); Q = np.zeros((6, 6)); Q[:3, :3] = np.linalg.inv(sig @ sig); Q[3, 3] = 1/.01**2; Q[5, 5] = 1/np.exp(o.v[3])**2; A[c:c+6, c:c+6] += Q; b[c:c+6] -= Q @ np.r_[now, v.v[3:]-o.v[3:]]
        d = np.linalg.solve(A+1e-9*np.eye(N), b); X = X+d[:3*n].reshape(-1, 3)
        for a, k in enumerate(some): views[k] = views[k].moved(d[3*n+6*a:3*n+6*a+6])
        if np.abs(d[:3*n]).max() < .01: break
    tell("stood", {k: (round(side_now(views[k])), round(err[k], 1)) for k in some}); return dict(zip(names, X))


def bent(pictures, views, joints):
    """No two drawn pictures hold their arms quite alike. Shift each a little, along its limbs, until the joints are where they are in all of them."""
    lines = [("neck_1_joint", "root")]+[(s+a, s+b) for s in ("left_", "right_") for a, b in (("shoulder_1_joint", "forearm_joint"), ("forearm_joint", "hand_joint"), ("upLeg_joint", "leg_joint"), ("leg_joint", "foot_joint"))]
    for k, q in pictures.items():
        v = views[k]; size = np.exp(v.v[3]); at, d = [], []
        for a, b in lines:
            if a not in q.body or b not in q.body: continue
            A, B = v(np.array([joints[a], joints[b]])); da, db = q.body[a]-A, q.body[b]-B; tip = "hand" in b; t = np.linspace(0, 1.45 if tip else 1.1, 8)[:, None]; at.append(A+(B-A)*t); d.append(da+(db-da)*np.minimum(t, 1))
        if not at: continue
        at, d = np.concatenate(at), np.concatenate(d); much = np.hypot(*d.T)/size; d = d*np.where(much > 9, 9/np.maximum(much, 1e-6), 1)[:, None]; y, x = np.mgrid[8:q.tall+16:16, 8:q.wide+16:16]; g = np.stack((x.ravel(), y.ravel()), 1); w = 1/(((g[:, None]-at[None])**2).sum(2)/size**2+3.)**1.5; W = (w @ d)/w.sum(1, keepdims=True)
        up = v(np.array([[0, 0, TALL*.84], [0, 0, TALL*.90]]))[:, 1]; W *= smooth(up[1], up[0], g[:, 1])[:, None]; q.shift = np.stack([gaussian_filter(W[:, j].reshape(x.shape), 1.2) for j in (0, 1)], -1)


class Grid:
    """A box of cells, each with how far it lies outside the figure."""

    def __init__(self, lo, hi, h):
        self.lo, self.h = np.array(lo, float), h; self.n = np.ceil((np.array(hi, float)-lo)/h).astype(int)
        self.at = np.stack(np.meshgrid(*[self.lo[j]+(np.arange(self.n[j])+.5)*h for j in range(3)], indexing="ij"), -1).reshape(-1, 3).astype("f4")

    def held(self, pictures, views, leave=None):
        """What all the outlines hold between them. A lone outline that cuts deeper than every other counts for less."""
        some = [k for k in views if k != leave]; far = list(POOL.map(lambda k: self.known(k, pictures[k], views[k]), some)); return self.both(far)

    def known(self, k, q, view): return np.concatenate([beyond(q, view, self.at[i:i+400000]) for i in range(0, len(self.at), 400000)]).astype("f4")

    @staticmethod
    def both(far):
        a, b = np.full(len(far[0]), -99., "f4"), np.full(len(far[0]), -99., "f4")
        for d in far: b = np.maximum(b, np.minimum(a, d)); a = np.maximum(a, d)
        return .6*a+.4*b if len(far) > 2 else a

    def sample(self, F, p): return map_coordinates(F, ((np.asarray(p)-self.lo)/self.h-.5).T, order=1, mode="nearest")

    def skin(self, F):
        """Points on the surface."""
        F = F.reshape(self.n); g = np.stack(np.gradient(F, self.h), -1); m = (np.abs(F) < .8*self.h); p = self.at.reshape(*self.n, 3)[m]; g = g[m]; return (p-g*(F[m]/np.maximum((g*g).sum(1), .1))[:, None]).astype("f4")


def solid(q, view, r=.35):
    """The outline without loose threads, as pixels beyond it."""
    k = np.exp(view.v[3]); n = max(1, int(r*k)); y, x = np.mgrid[-n:n+1, -n:n+1]; own = binary_opening(np.pad(q.mask > .5, n, mode="edge"), structure=y*y+x*x <= n*n)[n:-n, n:-n]
    return gaussian_filter((distance_transform_edt(~own)-distance_transform_edt(own)).astype("f4"), .25*k)


def scaled(q, whole, k):
    """The size of a close picture, from how wide it is on the way down beside the whole one from about the same side, whose size is k."""
    a = (whole.mask[whole.rows[0]:whole.rows[-1]+1] > .5).sum(1)/k; b = (q.mask[q.rows[0]:q.rows[-1]-1] > .5).sum(1).astype(float); best = 9., k
    for size in np.geomspace(1.2*k, 14*k, 240):
        z = np.arange(len(b))/size; z = z[z*k < len(a)-1]
        if len(z) < 40 or z[-1] < .06*TALL: continue
        there = np.interp(z*k, np.arange(len(a)), a); best = min(best, (float(np.minimum(np.abs(there-b[:len(z)]/size)/np.maximum(there, 2), .5).mean()), size))
    return best[1]


def shifted(view, s, t):
    """The same camera, for the same thing made s times as large and moved by t."""
    return View([*view.v[:3], view.v[3]-np.log(s), *view.v[4:]], view.far*s, view.mid*s+t)


def spun(view, side, points):
    """The camera gone round to another side, with these points still in the middle of the picture."""
    new = View([*seen_from(side), *view.v[3:]], view.far, view.mid); a, b = new(points), view(points); mid = lambda u: (u.min(0)+u.max(0))/2; return View([*new.v[:4], *(new.v[4:]+mid(b)-mid(a))], view.far, view.mid)


def shadows(q, view, cloud, near):
    """A picture's outline and the solid's shadow on the same coarse cells, down to a height."""
    size = np.exp(view.v[3]); cell = .7*size; m = 24; n = int(q.tall/cell)+2*m, int(q.wide/cell)+2*m; c = np.floor(q.on(view(cloud))/cell).astype(int)+m; ok = ((c >= 0) & (c < [n[1], n[0]])).all(1); grid = np.zeros(n, bool); grid[c[ok, 1], c[ok, 0]] = True
    y, x = (np.mgrid[:n[0], :n[1]]-m+.5)*cell; own = map_coordinates(q.solid, [y, x], order=1, mode="constant", cval=99.) < 0; row = view([[0, 0, near+2.]])[0, 1]; return own, binary_fill_holes(binary_closing(grid, iterations=2)), (x > 0) & (x < q.wide) & (y < row), cell


def apart(q, view, cloud, near):
    """How much of a picture and of the solid's shadow do not cover each other, as a share of the picture."""
    own, grid, use, _ = shadows(q, view, cloud, near); return float(((own != grid) & use).sum()/max(1, (own & use).sum()))


def slidden(q, view, cloud, near):
    """The camera moved sideways and up or down to where the two cover each other best."""
    own, grid, use, cell = shadows(q, view, cloud, near); best = min((int(((own != np.roll(grid, (b, a), (0, 1))) & use).sum()), a, b) for a in range(-22, 23) for b in range(-5, 6)); return View([*view.v[:4], view.v[4]+best[1]*cell, view.v[5]+best[2]*cell], view.far, view.mid)


def placed(pictures, views, sure, grid, cloud, tell, near):
    """Lay every close picture on the solid the whole ones hold."""
    was = {k: float(np.exp(views[k].v[3])) for k in pictures}
    for k, q in pictures.items(): q.solid = solid(q, views[k])
    tries = [(k, a, z) for k in pictures for a, z in ([(0, 1)] if k in sure else [(a, z) for a in (-20, -10, 0, 10, 20) for z in (.9, 1, 1.1)])]; high = cloud[cloud[:, 2] > near]
    def begin(k, a, z): v = spun(views[k], pictures[k].side+a, high); v = View([*v.v[:3], v.v[3]+np.log(z), *v.v[4:]], v.far, v.mid); u = pictures[k].on(v(high)); return slidden(pictures[k], View([*v.v[:4], v.v[4], v.v[5]+pictures[k].rows[0]-np.percentile(u[:, 1], .5)], v.far, v.mid), cloud, near)
    def one(t):
        k, a, z = t; return lean(pictures[k], views[k] if k in sure else begin(k, a, z), cloud, sure.get(k), near, loose=(1. if k in sure else 10, 1.2, 1.2, .02 if k in sure else .15), rounds=30)
    got = list(POOL.map(one, tries))
    miss = list(POOL.map(lambda q: apart(pictures[q[1][0]], q[0][0], cloud, near), zip(got, tries)))
    for k in pictures: views[k], e = min(((g[0], m) for g, m, t in zip(got, miss, tries) if t[0] == k), key=lambda g: g[1]+.003*abs(turned(side_now(g[0])-pictures[k].side))); pictures[k].solid = solid(pictures[k], views[k]); tell("placed", k, round(side_now(views[k])), round(e, 2), "size", round(float(np.exp(views[k].v[3])), 2), "was", round(was[k], 2))
    return dict(zip(pictures, POOL.map(lambda k: grid.known(k, pictures[k], views[k]), pictures)))


def fitted(pictures, views, sure, grid, tell, near=None, limit=None, rounds=3, laid=False):
    """Take the outlines of the pictures nobody has placed yet, and lean every camera until they agree. What is seen from behind has
    the outline of what is seen from in front, so the sides already known tell the others."""
    off, wait = {}, [k for k in pictures if k not in sure]; known = {}; shell = (lambda F: F) if limit is None else (lambda F: np.maximum(F, limit)); marks = lambda k: sure.get(k)
    def learn(some):
        for k in some: pictures[k].solid = solid(pictures[k], views[k])
        known.update(zip(some, POOL.map(lambda k: grid.known(k, pictures[k], views[k]), some)))
    learn([k for k in pictures if k in sure or laid])
    if laid: return off, known
    if len(known) >= 3 and wait:                                       # the ones whose far side is known come first
        across = lambda k: min(abs(turned(pictures[k].side+180-side_now(views[n]))) for n in known)
        for group in ([k for k in wait if across(k) < 40], [k for k in wait if across(k) >= 40]):
            cloud = grid.skin(shell(grid.both(list(known.values())))); tries = [(k, a) for k in group for a in (-24, -12, 0, 12, 24)]
            for k in group: pictures[k].solid = solid(pictures[k], views[k])
            got = list(POOL.map(lambda q: lean(pictures[q[0]], spun(views[q[0]], pictures[q[0]].side+q[1], cloud), cloud, near=near, loose=(12, 1.5, 1.5, .05), rounds=24), tries))
            for k in group: views[k], off[k] = min((g for g, q in zip(got, tries) if q[0] == k), key=lambda g: g[1]+.025*abs(turned(side_now(g[0])-pictures[k].side)))
            tell("first", {k: (round(side_now(views[k])), round(off[k], 2)) for k in group}); learn(group)
    else: learn(wait)
    for r in range(rounds):
        def one(k): return lean(pictures[k], views[k], grid.skin(shell(grid.both([d for n, d in known.items() if n != k]))), marks(k), near, loose=(2. if k in sure else 4., 1.5, 1.5, .02))
        for k, (v, e) in zip(pictures, POOL.map(one, pictures)): views[k], off[k] = v, e
        learn(list(pictures)); tell("round", r, {k: (round(side_now(views[k])), round(off[k], 2)) for k in pictures})
    return off, known


def settled(pictures, views, sure, grid, known, tell, limit=None, rounds=3, wide=640):
    """Neighbours show much of the same. Follow it from one to the next, all the way round, and move the cameras until it fits."""
    shell = (lambda F: F) if limit is None else (lambda F: np.maximum(F, limit)); err, out, start = {}, [], dict(views)
    for r in range(rounds):
        F = gaussian_filter(shell(grid.both(list(known.values()))).reshape(grid.n), .8); field = lambda p: grid.sample(F, p); order = sorted(pictures, key=lambda k: side_now(views[k])); pairs = [(a, b) for a, b in zip(order, order[1:]+order[:1]) if abs(turned(side_now(views[b])-side_now(views[a]))) < 62]
        def one(q):
            a, b = q; step = max(1, round(max(pictures[a].rgb.shape[:2])/wide)); P, u, w, sure_, g = matched(pictures, views, field, a, b, step); i = np.flatnonzero(sure_ > .25); i = i[np.random.default_rng(0).permutation(len(i))[:1500]]; return a, b, P[i], u[i], w[i], g[i], sure_[i]
        both = [*pairs, *[(b, a) for a, b in pairs]]; tracks = [t for t in POOL.map(one, both) if len(t[2]) > 40]
        if len(tracks) < 2: return err, known, out
        some = {k: views[k] for k in pictures if any(k in t[:2] for t in tracks)}; new, err, X = agreed(pictures, some, start, tracks, sure); ends = np.cumsum([0]+[len(t[2]) for t in tracks]); out = [(*t, X[a:b]) for t, a, b in zip(tracks, ends, ends[1:])]; views.update(new); known = dict(zip(pictures, POOL.map(lambda k: grid.known(k, pictures[k], views[k]), pictures)))
        tell("settled", r, len(tracks), {k: (round(side_now(views[k])), round(err.get(k, 9), 2)) for k in order})
    return err, known, out


def traced(field, view, q, step=2, reach=None, thin=.04):
    """What of the solid lies under the dots of a picture: which dots, and the points in centimetres."""
    y, x = np.mgrid[step//2:q.tall:step, step//2:q.wide:step]; px = np.stack((x, y), 2)+.5; ok = q.away[y, x] < 2 if q.shift is None else map_coordinates(q.away, [(at := q.on(px))[..., 1]-.5, at[..., 0]-.5], order=1, mode="nearest") < 2; px = px[ok]; a, d = view.line(px); long = np.linalg.norm(d, axis=1); reach = reach or .45*TALL; t = np.full(len(px), -reach); live = np.arange(len(px)); hit = np.zeros(len(px), bool)
    for _ in range(70):
        f = field((a[live]+d[live]*t[live, None])); done = f < thin; hit[live[done]] = True; t[live] += np.where(done, 0, np.maximum(f*.92, .5*thin)/long[live]); live = live[~done & (t[live] < reach)]
        if not len(live): break
    return px[hit], (a[hit]+d[hit]*t[hit, None]).astype("f4"), np.stack((x[ok][hit]//step, y[ok][hit]//step), 1)


def flown(a, b):
    """Where everything in one picture has gone in another, in pixels."""
    h, w = a.shape[:2]; f = lambda x: np.ascontiguousarray(np.dstack((np.uint8(np.clip(x, 0, 1)*255), np.full((h, w), 255, "u1")))); out = np.zeros((h, w, 2), "f4"); a, b = f(a), f(b); native().ashen_picture_moved(a.ctypes.data_as(ct.c_void_p), b.ctypes.data_as(ct.c_void_p), w, h, out.ctypes.data_as(ct.c_void_p)); return out


def pulled(a, b):
    """How far every dot of one drawing lies from the same thing in another, and how sure that is. Light and colour do not count, only what is drawn."""
    def lined(x): x = x.mean(2); m = x-gaussian_filter(x, .03*len(x)); return np.repeat(np.clip(.5+.22*m/(np.sqrt(gaussian_filter(m*m, .03*len(x)))+.03), 0, 1)[..., None], 3, 2)
    a, b = lined(a), lined(b); f, r = flown(a, b), flown(b, a); y, x = np.mgrid[:len(a), :a.shape[1]].astype(float); back = np.stack([map_coordinates(r[..., j], [y+f[..., 1], x+f[..., 0]], order=1, mode="nearest") for j in (0, 1)], -1)
    return f, np.exp(-((f+back)**2).sum(2)/(.004*len(a))**2)


def matched(pictures, views, field, k, n, step):
    """The same spots in two pictures: points on the solid, where the first shows them and where the second does."""
    q, o = pictures[k], pictures[n]; u, P, cell = traced(field, views[k], q, step); e = .3; g = np.stack([field(P+np.eye(3)[j]*e)-field(P-np.eye(3)[j]*e) for j in range(3)], 1); g /= np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-6)
    see = np.minimum(smooth(.1, .4, g @ views[n].eye), smooth(.1, .4, g @ views[k].eye)); w = o.on(views[n](P)); inside = map_coordinates(o.away, [w[:, 1]-.5, w[:, 0]-.5], order=1, mode="nearest") < -2; ok = inside & (w > 4).all(1) & (w < [o.wide-4, o.tall-4]).all(1); see = see*ok
    shape = (len(range(step//2, q.tall, step)), len(range(step//2, q.wide, step))); A, B, M = np.zeros((*shape, 3)), np.zeros((*shape, 3)), np.zeros(shape); at = cell[:, 1], cell[:, 0]; keep = see > .02
    A[at] = np.stack([map_coordinates(o.rgb[..., j], [w[:, 1]-.5, w[:, 0]-.5], order=1, mode="nearest") for j in range(3)], 1)*keep[:, None]; mine = q.on(u); B[at] = np.stack([map_coordinates(q.rgb[..., j], [mine[:, 1]-.5, mine[:, 0]-.5], order=1, mode="nearest") for j in range(3)], 1)*keep[:, None]; M[at] = see
    side = max(shape); pad = np.zeros((side, side, 3)); f, sure = pulled(*[(lambda z: (z.__setitem__((slice(shape[0]), slice(shape[1])), im), z)[1])(pad.copy()) for im in (A, B)]); f, sure = f[at], sure[at]*see*(np.hypot(*f[at].T) < .09*side); return P, u+f*step, views[n](P), sure, g


def agreed(pictures, views, first, tracks, sure, rounds=25, hold=(12., 1., 1., .03), deep=1.2):
    """Move the cameras and the points on the solid until every spot is one place in all the pictures that show it."""
    names = list(views); at = {k: i for i, k in enumerate(names)}; views = dict(views); X = np.concatenate([t[2] for t in tracks]).astype(float); N = np.concatenate([t[5] for t in tracks]).astype(float); home = X.copy(); ends = np.cumsum([0]+[len(t[2]) for t in tracks]); H0 = np.einsum("ni,nj->nij", N, N)/(deep/.3)**2+(np.eye(3)-np.einsum("ni,nj->nij", N, N))/(6/.3)**2
    firm = max(1, np.mean([t[6].sum() for t in tracks]))/60
    for _ in range(rounds):
        Hp = H0.copy(); gp = -np.einsum("nij,nj->ni", H0, X-home); C = np.zeros((6*len(names), 6*len(names))); g = np.zeros(6*len(names)); cross = []; err = {}
        for t, lo, hi in zip(tracks, ends, ends[1:]):
            for k, px in ((t[0], t[3]), (t[1], t[4])):
                v = views[k]; size = np.exp(v.v[3]); e = (px-v(X[lo:hi]))/size; far = np.hypot(*e.T); w = t[6]/(1+(far/.5)**2); Jp, Jv = v.slope(X[lo:hi]); Jp, Jv = Jp/size, Jv/size; err.setdefault(k, []).append(np.average(np.minimum(far, 3), weights=t[6]+1e-9))
                Hp[lo:hi] += np.einsum("n,nij,nik->njk", w, Jp, Jp); gp[lo:hi] += np.einsum("n,nij,ni->nj", w, Jp, e); i = slice(6*at[k], 6*at[k]+6); C[i, i] += np.einsum("n,nij,nik->jk", w, Jv, Jv); g[i] += np.einsum("n,nij,ni->j", w, Jv, e); cross.append((lo, hi, i, np.einsum("n,nij,nik->njk", w, Jv, Jp)))
        Hi = np.linalg.inv(Hp); S, r = C.copy(), g.copy()
        for a, (lo, hi, i, W) in enumerate(cross):
            WH = np.einsum("nij,njk->nik", W, Hi[lo:hi]); r[i] -= np.einsum("nij,nj->i", WH, gp[lo:hi])
            for lo2, _, j, V in cross[a//2*2:a//2*2+2]: S[i, j] -= np.einsum("nij,nkj->ik", WH, V)
        for k in names:                                                # held by the face, and by standing about level at about its size
            i = slice(6*at[k], 6*at[k]+6); v, o = views[k], first[k]
            if k in sure: m, px, _ = sure[k]; size = np.exp(v.v[3]); e = ((px-v(m))/size).ravel(); J = (v.slope(m)[1]/size).reshape(-1, 6); w = np.repeat(4*firm*sure[k][2]/(1+(np.hypot(*e.reshape(-1, 2).T)/.4)**2), 2); S[i, i] += (J*w[:, None]).T @ J; r[i] += J.T @ (w*e)
            now = (Rotation.from_rotvec(v.v[:3])*Rotation.from_rotvec(o.v[:3]).inv()).as_rotvec(); axis = o.turn[:, 2]; sig = np.radians(hold[1])*np.eye(3)+np.radians(hold[0]-hold[1])*np.outer(axis, axis); Q = np.zeros((6, 6)); Q[:3, :3] = np.linalg.inv(sig @ sig); Q[3, 3] = 1/hold[3]**2; Q[4:, 4:] = np.eye(2)/(1.2*np.exp(o.v[3]))**2; Q *= firm; S[i, i] += Q; r[i] -= Q @ np.r_[now, v.v[3:]-o.v[3:]]
        d = np.linalg.solve(S+1e-6*np.eye(len(S)), r); back = gp.copy()
        for lo, hi, i, W in cross: back[lo:hi] -= np.einsum("nij,i->nj", W, d[i])
        X += np.einsum("nij,nj->ni", Hi, back)
        for k in names: views[k] = views[k].moved(d[6*at[k]:6*at[k]+6])
        if np.abs(d).max() < 1e-3: break
    return views, {k: float(np.mean(e)) for k, e in err.items()}, X


def twin(k, pictures):
    """The picture that one without arms was drawn over: the same size, from the same side."""
    me = pictures[k]; near = [n for n, q in pictures.items() if not q.bare and not q.close and (q.wide, q.tall) == (me.wide, me.tall) and abs(turned(q.side-me.side)) < 25]
    return min(near, key=lambda n: float(np.abs(pictures[n].mask-me.mask).mean())) if near else None


def around(pictures, tell=lambda *a: None):
    """Where every picture was taken from: the views, what is known of the face, and the solid the outlines hold."""
    twins = {k: twin(k, pictures) for k in pictures if pictures[k].bare}; twins = {k: o for k, o in twins.items() if o is not None}; every_, pictures = pictures, {k: q for k, q in pictures.items() if k not in twins}
    whole = {k: q for k, q in pictures.items() if not q.close}; close = {k: q for k, q in pictures.items() if q.close}; views, face, sure = {}, None, {}
    clean = [q.side for q in whole.values() if q.floor is None]; round_ = np.sort(clean) if clean else np.zeros(1)
    if np.diff(np.r_[round_, round_[0]+360]).max() > 100:                                              # feet on a lit floor are known only as well as they can be told from it. Enough clean ones, and those say it all
        for q in whole.values(): q.floor = None
    size = {k: len(q.rows)/TALL for k, q in whole.items()}
    if close:
        for k, q in close.items(): n = min(whole, key=lambda n: abs(turned(whole[n].side-q.side))); size[k] = scaled(q, whole[n], size[n])
        low = TALL-float(np.median([(q.tall-q.rows[0])/size[k] for k, q in close.items()])); high = np.array([0, 0, low+.55*(TALL-low)])
    # the face says where they were taken from better than any name does
    def look(k):
        q = pictures[k]
        if abs(q.side) > 105: return None
        at = eyes.head_of(q.image); return None if at is None else eyes.face(q.image, *at)
    full = {k: m for k, m in zip(pictures, shared(look, list(pictures))) if m is not None}; marks = {k: m[MARKS] for k, m in full.items()}; far = {k: 6*TALL if k in whole else 6*(TALL-low) for k in pictures}
    if len(marks) > 1:
        trust = {k: seen_marks(pictures[k], m) for k, m in marks.items()}; X, seen, err = faced(marks, trust, far, {k: pictures[k].side for k in marks if 62 <= abs(pictures[k].side) <= 105}); good = {k for k in marks if err[k] < .35 and abs(turned(side_now(seen[k])-pictures[k].side)) < 45}; tell("face", {k: (round(side_now(seen[k]), 1), round(err[k], 2)) for k in marks})
        if len(good) > 1:
            some = [k for k in good if k in whole] or [k for k in good]; s = float(np.exp(np.mean([seen[k].v[3]-np.log(size[k]) for k in some]))); drop = []
            for k in good:                                                                      # how high the face is, below the top of the outline
                v, q = seen[k], pictures[k]; drop.append((float(v(X)[:, 1].mean())-q.rows[0])/np.exp(v.v[3])*s)
            t = np.array([0, 0, TALL-float(np.median(drop))]); face = X*s+t; views.update({k: shifted(seen[k], s, t) for k in good}); sure = {k: (face, marks[k], trust[k]) for k in good}
            for k in good:                                                                      # a face is too small to say how a whole body leans
                if k in whole: v = View([*seen_from(side_now(views[k])), *views[k].v[3:]], 6*TALL, [0, 0, TALL/2]); views[k] = View([*v.v[:4], *(v.v[4:]+np.average(marks[k]-v(face), axis=0, weights=trust[k]))], v.far, v.mid)
    for k, q in pictures.items():
        if k in views: continue
        v = View([*seen_from(q.side), np.log(size[k]), 0, 0], far[k], [0, 0, TALL/2] if k in whole else high); own = q.mask > .5; top = v([[0, 0, TALL]])[0]; y, x = np.nonzero(own); m = (y > np.percentile(y, 25)) & (y < np.percentile(y, 75)) if k in whole else y < q.rows[0]+.6*(TALL-low)*size[k]; views[k] = View([*v.v[:4], float(np.median(x[m])), float(q.rows[0]-top[1])], v.far, v.mid)
    joints = stood(whole, views, sure, tell)
    if joints: bent(whole, views, joints)
    wide = max(np.ptp(np.flatnonzero((q.mask > .5).any(0)))/size[k] for k, q in whole.items())*.62; coarse = Grid([-wide, -wide, -3], [wide, wide, TALL+6], 1.); off, known = fitted(whole, views, sure, coarse, tell, laid=joints is not None); known = eased(whole, views, sure, coarse, known, wide=30., tall=16.); err, known, tracks = settled(whole, views, sure, coarse, known, tell); known = eased(whole, views, sure, coarse, known, wide=30., tall=16.); known = covered(whole, views, coarse, known, None, 7, tell=tell); body = coarse.both(list(known.values())); out = dict(joints=joints, views=views, off=err, face=face, marks={k: full[k] for k in sure}, body=(coarse, body), top=None, tracks=tracks)
    if close:
        cloud = coarse.skin(body); base = low if joints is None else max(low, joints["neck_1_joint"][2]-10); up = cloud[cloud[:, 2] > low]; fine = Grid([*(up.min(0)[:2]-3), low-2], up.max(0)+4, .5); limit = coarse.sample(body.reshape(coarse.n), fine.at)-1.5-99*smooth(base+5, base+11, fine.at[:, 2]); known = placed(close, views, sure, fine, cloud, tell, low+4); known = eased(close, views, sure, fine, known, low+4, limit); more, known, others = settled(close, views, sure, fine, known, tell, limit); known = eased(close, views, sure, fine, known, low+4, limit); tracks += others
        # all of them hold one body between them, and the close ones the head in more detail
        learn = lambda grid, some: dict(zip(some, POOL.map(lambda k: grid.known(k, some[k], views[k]), some))); every = covered(pictures, views, coarse, learn(coarse, pictures), None, {k: base+4 if k in close else 7 for k in pictures}, tell=tell); body = coarse.both(list(every.values())); out["body"] = coarse, body
        limit = coarse.sample(body.reshape(coarse.n), fine.at)-1.5-99*smooth(base+5, base+11, fine.at[:, 2]); known = covered(close, views, fine, learn(fine, close), limit, base+4, tell=tell); known = jaw(close, views, fine, known, face, joints, tell); err.update(more); out.update(top=(fine, fine.both(list(known.values()))), low=base)
    for k, o in twins.items():                                         # one without its arms was drawn over another: same camera, and it says nothing of the arms
        q, n = every_[k], pictures[o]; views[k], q.shift, q.give, q.floor = views[o], n.shift, n.give, n.floor; q.solid = solid(q, views[k])
        if joints: q.lost = [np.array([*(a := [np.array(joints[f"{s}_{j}_joint"], float) for j in ("shoulder_1", "forearm", "hand")]), a[2]+20*(a[2]-a[1])/np.linalg.norm(a[2]-a[1])]) for s in ("left", "right") if all(f"{s}_{j}_joint" in joints for j in ("shoulder_1", "forearm", "hand"))]
    out["twins"] = twins; return out


# ---- the solid -------------------------------------------------------------------------------------
JOINTS = {"left_shoulder_1_joint": ("left_arm", 0), "left_forearm_joint": ("left_arm", 1), "left_hand_joint": ("left_arm", 2), "right_shoulder_1_joint": ("right_arm", 0), "right_forearm_joint": ("right_arm", 1), "right_hand_joint": ("right_arm", 2),
          "left_upLeg_joint": ("left_leg", 0), "left_leg_joint": ("left_leg", 1), "left_foot_joint": ("left_leg", 2), "right_upLeg_joint": ("right_leg", 0), "right_leg_joint": ("right_leg", 1), "right_foot_joint": ("right_leg", 2), "neck_1_joint": ("neck", 0)}
SEEN = np.dtype([("at", "<u2", 2), ("see", "u1"), ("face", "u1"), ("own", "i1", 4)])        # CoreSeen in Core.metal
STEPS = 12                                     # coreWornSteps


class Hand:
    """An arm and its hand, held out. Outlines from all round leave a mitten, since no two pictures hold an arm and its fingers alike, so it takes
    its shape from the one that sees it flattest: that outline made round, and as thick as a hand is past the wrist. The picture from behind gives the hand its back."""
    START = 3.4                                   # centimetres past the wrist where it wears its own colours

    def __init__(self, limb, side, pictures, views):
        self.name, self.at, self.back = limb.name, limb.joints[2], None; w = limb.joints[3]-self.at; self.way = w/np.linalg.norm(w); self.side = side; self.path = np.vstack((limb.joints[:3], self.at+24*self.way)); self.root = .42*np.linalg.norm(limb.joints[1]-limb.joints[0]); got = []
        for k in sorted((k for k in pictures if not pictures[k].close), key=lambda k: abs(turned(side_now(views[k])))):
            a = abs(turned(side_now(views[k]))); flat = self.flat(pictures[k], views[k]) if a < 40 or a > 140 else None
            if flat is not None: got.append((a, k, flat))
        self.ok = bool(got) and got[0][0] < 40
        if not self.ok: return
        _, k, (self.d, self.r, self.o, self.along) = got[0]; self.k, self.view, self.q = k, views[k], pictures[k]; self.size = np.exp(self.view.v[3]); t = self.view.turn[1]; self.deep = t; self.lean = np.clip((self.way @ t)/max(1e-3, np.sqrt(1-(self.way @ t)**2)), -.35, .35); self.path[3] += (np.linalg.norm(self.path[3]-self.at-t*((self.path[3]-self.at) @ t))*self.lean-(self.path[3]-self.at) @ t)*t
        self.palm = np.sign(t @ [-side, -.6, -.3]) or 1.
        if got[-1][0] > 140: self.back = got[-1][1]; self.over = self.matched(got[-1][2], pictures[self.back], np.exp(views[self.back].v[3]))

    def flat(self, q, view):
        """How deep every dot lies in the outline of the hand and how round it is there, in centimetres. None where it lies over something else."""
        size = np.exp(view.v[3]); o, b = q.on(view(np.array([self.at, self.at+10*self.way]))); along = b-o; m = np.hypot(*along)/size
        if m < 6: return None
        along = along/np.hypot(*along); y, x = np.mgrid[:q.tall, :q.wide]; dx, dy = (x+.5-o[0])/size, (y+.5-o[1])/size; s, c = dx*along[0]+dy*along[1], dy*along[0]-dx*along[1]; own = (q.mask > .5) & (s > -4) & (s < 24) & (np.abs(c) < 11)
        line = q.on(view(self.path)); arc, off = self.run(np.stack((x+.5, y+.5), -1).reshape(-1, 2)/size, line/size); arc, off = arc.reshape(own.shape), off.reshape(own.shape); hand = own.copy(); arm = (q.mask > .5) & (arc > self.root) & (arc < self.wrist-2) & (off < np.minimum(2+.42*arc, 9)); own |= arm
        beside = (np.hypot(s-8, c) < 13) & (q.away > .6*size); palm = own & (np.hypot(s-7, c) < 2.5)
        if beside.sum() > 50 and palm.sum() > 50:                       # between the fingers the outline is seldom right. What looks like the backdrop there is backdrop
            a, b = np.median(q.rgb[beside], 0), np.median(q.rgb[palm], 0); far = ((q.rgb-a) @ (b-a))/max((b-a) @ (b-a), 1e-6)
            if np.linalg.norm(b-a) > .15: own &= ~((far < .42) & (s > self.START+1) & hand)
        name, n = label(own); near = own & (np.hypot(s-7, c) < 3)
        if not near.any(): return None
        own = name == np.bincount(name[near]).argmax(); past = own & (s > self.START); area = past.sum()/size**2
        if not 35 < area < 170 or (own & hand & ((s > 23) | (np.abs(c) > 10.3))).any(): return None
        d = (distance_transform_edt(own)-distance_transform_edt(~own))/size; d = gaussian_filter(d, max(1.2, .07*size)); n = max(1, int(.55*size)); r = np.maximum(d, 0)
        for _ in range(2): r = maximum_filter(r, 2*n+1)
        r = np.clip(r, .55, np.where(own | (off < 9), 1.35+4.6*(1-smooth(self.wrist-3, self.wrist+4, arc)), 1.35)); return d.astype("f4"), gaussian_filter(r, .35*size).astype("f4"), o, along

    def run(self, p, path):
        """How far along a line of joints points are, and how far from it."""
        best = np.full(len(p), 1e9); arc = np.zeros(len(p)); at = 0.; ends = []
        for i, (a, b) in enumerate(zip(path[:-1], path[1:])):
            m = np.linalg.norm(b-a); t = np.clip((p-a) @ (b-a)/m, 0, m if i < 2 else 1e9); d = np.linalg.norm(p-a-t[:, None]*(b-a)/m, axis=1); near = d < best; best = np.where(near, d, best); arc = np.where(near, at+t, arc); at += m; ends.append(at)
        self.wrist = ends[1]; return arc, best

    def flatly(self, p):
        """Along the hand and across it, in centimetres on the picture, and those dots."""
        u = self.q.on(self.view(p)); e = (u-self.o)/self.size; return e @ self.along, e[:, 1]*self.along[0]-e[:, 0]*self.along[1], u

    def __call__(self, p):
        """How far points lie outside it."""
        s, c, u = self.flatly(p); at = [u[:, 1]-.5, u[:, 0]-.5]; d, r = (map_coordinates(m, at, order=1, mode="nearest") for m in (self.d, self.r)); flat = lambda q: q-np.outer(q @ self.deep, self.deep)
        arc, _ = self.run(flat(p), flat(self.path)); arcs = np.r_[0, np.cumsum(np.linalg.norm(np.diff(flat(self.path), axis=0), axis=1))]; mid = np.interp(arc, arcs, self.path @ self.deep); h = p @ self.deep-mid-self.palm*2.6*np.clip((arc-arcs[2]-7)/11, 0, 1.3)**1.6; return np.hypot(np.maximum(r-d, 0), h)-r

    def held(self, p):
        """How much of the solid at these points is this arm."""
        arc, off = self.run(p, self.path); return smooth(self.root, self.root+6, arc)*(off < np.minimum(3+.42*arc, 11))

    def sleeve(self, p):
        """Which points are the upper arm, from the shoulder down."""
        far, out = clear(p, [self.path[:2]]), self.side*(p[:, 0]-self.path[0][0]); return (far < 7.5) & (out > -2) | (far < 12) & (out > 2)

    def round(self, p):
        """Which way points lie from the middle of the arm."""
        out = np.zeros(p.shape); far = np.full(len(p), 1e9)
        for a, b in zip(self.path[:2], self.path[1:3]): m = b-a; t = np.clip((p-a) @ m/(m @ m), 0, 1); d = p-a-t[:, None]*m; w = np.linalg.norm(d, axis=1); i = w < far; out[i], far[i] = d[i]/np.maximum(w[i, None], 1e-6), w[i]
        return out

    def past(self, p):
        """How far past the wrist points are, and which ones are near enough to be of it."""
        t = (p-self.at) @ self.way; return t, np.linalg.norm(p-self.at-np.clip(t, 0, 20)[:, None]*self.way, axis=1) < 11

    def matched(self, flat, q, size):
        """The turn and the shift that lay the outline seen from behind on this one."""
        g = np.stack(np.meshgrid(np.arange(self.START, 22, .25), np.arange(-10, 10, .25), indexing="ij"), -1).reshape(-1, 2); mine = self.shown(g, self.d, self.o, self.along, self.size, 1) > 0; best = (-1, 0, 0, 0)
        for grid in ((np.arange(-24, 25, 6), np.arange(-2, 2.1, 1), np.arange(-2, 2.1, 1)), (np.arange(-4, 5, 2), np.arange(-.75, .8, .25), np.arange(-.75, .8, .25))):
            _, a0, x0, y0 = best
            for a in grid[0]+a0:
                for x in grid[1]+x0:
                    for y in grid[2]+y0: them = self.shown(self.laid(g, a, x, y), flat[0], flat[2], flat[3], size, -1) > 0; best = max(best, ((mine & them).sum()/max(1, (mine | them).sum()), a, x, y))
        self.fit = best[0]; return best[1:], flat, size

    @staticmethod
    def laid(g, a, x, y): c, s = np.cos(np.radians(a)), np.sin(np.radians(a)); return np.stack((g[:, 0]*c-g[:, 1]*s+x, g[:, 0]*s+g[:, 1]*c+y), 1)

    @staticmethod
    def dots(g, o, along, size, way): across = np.array([-along[1], along[0]])*way; return o+size*(g[:, :1]*along+g[:, 1:]*across)

    def shown(self, g, d, o, along, size, way): u = self.dots(g, o, along, size, way); return map_coordinates(d, [u[:, 1]-.5, u[:, 0]-.5], order=1, mode="nearest")

    def paint(self, p, n, coat):
        """Its colours: the palm from the picture that shows it, the back from the one behind."""
        s, c, u = self.flatly(p); front = coat(self.k, self.inner(u, self.d, self.size)); toward = smooth(-.35, .1, n @ self.view.eye)[:, None]
        if self.back is None: return front
        turn, flat, size = self.over; return front*toward+coat(self.back, self.inner(self.dots(self.laid(np.stack((s, c), 1), *turn), flat[2], flat[3], size, -1), flat[0], size))*(1-toward)

    @staticmethod
    def inner(u, d, size, deep=.55):
        """The dots a little inside the outline, past the light that runs along it."""
        for _ in range(3): q = [u[:, 1]-.5, u[:, 0]-.5]; e = 1.5; g = np.stack([map_coordinates(d, [q[0]+e*b, q[1]+e*a], order=1, mode="nearest")-map_coordinates(d, [q[0]-e*b, q[1]-e*a], order=1, mode="nearest") for a, b in ((1, 0), (0, 1))], 1)*size/(2*e); u = u+size*np.clip(deep-map_coordinates(d, q, order=1, mode="nearest"), 0, 1.5)[:, None]*g/np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1)
        return u


class Solid:
    """What the outlines hold, fine at the top where the close pictures are, coarse below."""

    def __init__(self, found, pictures):
        views, (coarse, body) = found["views"], found["body"]; self.low = found.get("low"); whole = [k for k in pictures if not pictures[k].close]; close = [k for k in pictures if pictures[k].close]; cloud = coarse.skin(body)
        self.body = self.close_to(Grid(cloud.min(0)-2, cloud.max(0)+2, .6), lambda p: coarse.sample(body.reshape(coarse.n), p), 3., list(pictures), pictures, views, .8); self.top = None
        if close:
            fine, F = found["top"]; up = fine.skin(F); limit = lambda p: self.body[0].sample(self.body[1], p)-1.-99*smooth(self.low+5, self.low+11, p[:, 2])
            some = {k: turned(side_now(views[k])) for k in close}; hold = {min(some, key=lambda k: abs(turned(some[k]-a))) for a in (0, 90, 180, -90)}; own = {k: pictures[k].give for k in close}      # the four it wears most keep their outlines to the letter, the others trim what lies between
            for k in hold: pictures[k].give = None
            for k in close:                                                # from the front and the back loose strands beside the jaw are hair, not a wider face
                if abs(turned(side_now(views[k]))) < 25 or abs(turned(side_now(views[k]))) > 155: pictures[k].solid = np.maximum(pictures[k].solid, solid(pictures[k], views[k], 1.1))
            self.top = self.close_to(Grid([*(up.min(0)[:2]-1.5), self.low-1], up.max(0)+1.5, .2), lambda p: fine.sample(F.reshape(fine.n), p), 1.8, close, pictures, views, 1.3, limit, {k: .3 for k in close if k not in hold})
            for k in close: pictures[k].give = own[k]

    @staticmethod
    def close_to(grid, near, reach, some, pictures, views, soft, limit=None, slack={}):
        d = near(grid.at); i = np.flatnonzero(np.abs(d) < reach); far = list(POOL.map(lambda k: beyond(pictures[k], views[k], grid.at[i]).astype("f4")-slack.get(k, 0), some)); F = np.clip(d, -reach, reach).astype("f4"); F[i] = Grid.both(far)
        if limit is not None: F[i] = np.maximum(F[i], limit(grid.at[i]))
        return grid, gaussian_filter(F.reshape(grid.n), soft)

    hands, slit, face = (), None, None

    def cut(self, p):
        """How far points lie from the gap between a sleeve and the side below the armpit. It opens downwards, and above the armpit there is none."""
        if self.slit is None: return np.full(len(p), 99., "f4")
        d, i = cKDTree(self.shoulders).query(p); d = d/TALL; wide = .4+2.*smooth(.055, .1, d)*(1-smooth(.11, .15, d)); return np.abs(self.body[0].sample(self.slit, p))-wide+99*((d < .055) | (d > .16) | (p[:, 2] > self.shoulders[i, 2]-.035*TALL))

    def parted(self, p, f):
        """The facets that do not reach across that cut."""
        if self.slit is None: return f
        near = self.cut(p) < 2; a = (self.body[0].sample(self.slit, p) < 0)[f]; return f[~(near[f].all(1) & (a.any(1) & ~a.all(1)))]

    def __call__(self, p):
        p = np.asarray(p); out = self.body[0].sample(self.body[1], p)
        if self.top is not None: w = smooth(self.low+4, self.low+9, p[:, 2]); i = np.flatnonzero(w > 0); out[i] += w[i]*(self.top[0].sample(self.top[1], p[i])-out[i])
        for hand in self.hands:
            w = hand.held(p); i = np.flatnonzero(w > 0)
            if len(i): out[i] += w[i]*(hand(p[i])-out[i])
        return out

    def sink(self, home, out, much):
        """Press the surface in, or raise it, where the pictures put what they show deeper or higher than the outlines alone."""
        tree = cKDTree(home)
        for grid, F in [self.body, *([self.top] if self.top else [])]:
            i = np.flatnonzero(np.abs(F.ravel()) < 2.5); d, j = tree.query(grid.at[i], 24, distance_upper_bound=4., workers=-1); ok = np.isfinite(d); j = np.where(ok, j, 0); w = np.where(ok, much[j]*np.exp(-(d/1.1)**2), 0); s = (w*out[j]).sum(1)/(w.sum(1)+.6); add = np.zeros(F.size, "f4"); add[i] = s; F -= gaussian_filter(add.reshape(F.shape), .6/grid.h)*(np.abs(F) < 2.5)

    def split(self, limbs):
        """Take apart what only touches in the pictures: arms from the body, and what hangs round the legs, a coat or a skirt, from the legs."""
        self.arms = [l for l in limbs if "arm" in l.name]; legs = [l for l in limbs if "leg" in l.name]; self.between, self.gone = {}, None; self.hip = 0.
        if len(legs) < 2 or not self.arms: self.arms = []; return
        grid, F = self.body; h = grid.h; full = F < 0; where = np.flatnonzero(full); q = grid.at[where]; deep = distance_transform_edt(np.pad(full, 1))[1:-1, 1:-1, 1:-1].ravel()[where]*h; index = np.full(full.shape, -1); index[full] = np.arange(len(where)); self.shoulders = np.array([l.joints[0] for l in self.arms])
        far = {l.name: l.near(q) for l in limbs}; arm = np.min([far[l.name][0] for l in self.arms], 0); along = np.where(far[self.arms[0].name][0] < far[self.arms[1].name][0], far[self.arms[0].name][1], far[self.arms[1].name][1]); rest = np.min([far[l.name][0] for l in limbs if l not in self.arms], 0); leg = np.min([far[l.name][0] for l in legs], 0); ties = []
        for way in ((1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 0), (1, -1, 0), (1, 0, 1), (1, 0, -1), (0, 1, 1), (0, 1, -1)):
            i = tuple(slice(max(0, -w), n-max(0, w)) for w, n in zip(way, full.shape)); j = tuple(slice(max(0, w), n-max(0, -w)) for w, n in zip(way, full.shape)); m = full[i] & full[j]; a, b = index[i][m], index[j][m]; ties.append((a, b, np.linalg.norm(way)*h/(.3+.5*(deep[a]+deep[b]))**2))
        a, b, c = (np.concatenate(t) for t in zip(*ties)); web = csr_matrix((c, (a, b)), (len(where),)*2)

        def nearest(*seeds):
            """Which of some seeds every place is nearest to, going through the thick of the solid."""
            own = np.full(len(where), -1)
            for k, m in enumerate(seeds): own[m] = k
            src = np.flatnonzero(own >= 0); far, _, by = dijkstra(web, directed=False, indices=src, min_only=True, return_predecessors=True); return np.where(np.isfinite(far), own[np.maximum(by, 0)], 0)

        def side(m, soft=.8):
            """A soft wall between the places of `m` and the others, in centimetres."""
            M = np.where(m, 1., -1.); full_ = np.zeros(full.shape); full_[full] = M; near = distance_transform_edt(~full, return_distances=False, return_indices=True); return -gaussian_filter(full_[tuple(near)], soft).astype("f4")*h

        def apart_(m):
            full_ = np.zeros(full.shape, bool); full_[full] = m; near = distance_transform_edt(~full, return_distances=False, return_indices=True); full_ = full_[tuple(near)]; return gaussian_filter(np.clip(distance_transform_edt(~full_)-distance_transform_edt(full_), -9, 9), .8).astype("f4")*h
        own = nearest((rest < -.35*np.where(leg < rest+.01, 6, 9)) | (rest < 0) & (rest < arm-2) | (arm < 0) & (along < .12), (arm < 0) & (along > .3) & (arm < rest)); apart = min(np.degrees(np.arctan2(abs(d[0]), -d[2])) for d in (l.joints[1]-l.joints[0] for l in self.arms)) >= 25
        near_, i = cKDTree(self.shoulders).query(q); way = np.array([l.joints[1]-l.joints[0] for l in self.arms]); way /= np.linalg.norm(way, axis=1, keepdims=True); to = np.array([[-np.sign(l.joints[1][0]-l.joints[0][0]), 0, 0] for l in self.arms]); to = to-(to*way).sum(1, keepdims=True)*way; to /= np.linalg.norm(to, axis=1, keepdims=True); inward = ((q-self.shoulders[i])*to[i]).sum(1)      # how far towards the body from the middle of the arm
        if apart: self.arms, self.slit = [], apart_((own == 1) & (inward < .018*TALL+.6*np.maximum(near_-.08*TALL, 0)))       # held out they are one skin with the body, and no seam to tear. Only cloth that hangs together below the armpit is cut open, or a raised arm would lift the whole side with it
        else: self.between[2] = side(own == 1)
        # between an arm and the side it hangs beside no picture sees. What is thin there is neither of them
        ball = lambda n: np.linalg.norm(np.stack(np.meshgrid(*[np.arange(-n, n+1)]*3, indexing="ij")), axis=0) <= n+.3
        def cells_(m): out = np.zeros(full.shape, bool); out[full] = m; return out
        A, B = cells_(own == 1), cells_(own != 1); by = lambda M: distance_transform_edt(~M)[full]*h < 5.5; thin = lambda M, cm: ~binary_opening(M, ball(max(1, round(cm/h))))[full]; gone = (own != 1) & by(A) & thin(B, 2.6) & (q[:, 2] > np.mean([l.joints[0][2] for l in legs])+4) | (own == 1) & by(B) & thin(A, 1.6) & (along < 1.8); gone &= cKDTree(self.shoulders).query(q)[0] > .06*TALL; self.gone = side(gone) if gone.any() and not apart else None
        self.hip = np.mean([l.joints[0][2] for l in legs])-3; low = (q[:, 2] < self.hip) & (q[:, 2] > .1*TALL) & (own != 1)
        def cells(m): out = np.zeros(full.shape, bool); out[full] = m & low; return out
        m = binary_opening(cells(leg > 1.2), iterations=max(1, round(.9/h))) | cells(leg > 2.8); name, n = label(m); size = np.bincount(name.ravel())[1:] if n else np.zeros(0); m = np.isin(name, [k+1 for k in range(n) if size[k] > .01*low.sum()])
        if m.sum() < .06*low.sum(): return
        z = np.array([m[..., k].sum() for k in range(m.shape[2])]); m[..., :np.flatnonzero(z > .3*np.median(z[z > 0]))[0]] = False      # a hem, and no tail where no picture could see between the legs
        hem = grid.at[where[m[full]], 2].min(); self.between[1] = side((nearest(leg < .8, m[full]) == 1) & low & (q[:, 2] > hem-1), 2.2 if apart else .8)

    def apart(self, p, across=False):
        """How far points are from belonging to an arm, less than nothing where they do. `across` leaves out where it starts."""
        if 2 not in self.between: return np.full(len(p), 99., "f4")
        d = self.body[0].sample(self.between[2], p)
        return np.where(cKDTree(self.shoulders).query(p)[0] < .05*TALL, 99, d).astype("f4") if across else d

    def piece(self, k):
        """The surface of one piece: 0 the figure, 1 what hangs, 2 the arms, -1 all of it."""
        def f(p):
            p = np.asarray(p); out = self(p)
            if k < 0: return out if self.slit is None else np.maximum(out, -self.cut(p))
            for j, wall in self.between.items():
                d = self.body[0].sample(wall, p)
                if j == 1: d = np.maximum(d, p[:, 2]-self.hip-1)
                out = np.maximum(out, d if j == k else -d) if k in (0, j) else out
            if self.slit is not None and k == 0: out = np.maximum(out, -self.cut(p))
            if self.gone is not None: out = np.maximum(out, -self.body[0].sample(self.gone, p))
            for hand in self.hands if k == 0 else (): t, near = hand.past(p); out = np.where(near, np.maximum(out, t-hand.START-.6), out)
            return out.astype("f4")
        return f

    def mesh(self, fine=.15, rough=.45):
        """Its surface, and which piece every point is of: 0 the figure, 1 what hangs, 2 the arms."""
        from .bones import lumps
        from .bring import mesh
        parts = []; box = self.body[0]; lo, hi = box.lo+box.h, box.lo+box.n*box.h-box.h; cut = None if self.top is None else self.low+6
        if cut is None: parts += [(0, self.piece(0), lo, hi, .5*(fine+rough))]
        else: parts += [(0, self.piece(0), np.r_[np.minimum(lo[:2], self.top[0].lo[:2]), cut], np.r_[hi[:2], self.top[0].lo[2]+(self.top[0].n[2]-1)*self.top[0].h], fine), (0, self.piece(0), lo, np.r_[hi[:2], cut+.6], rough)]
        if 1 in self.between: parts.append((1, self.piece(1), lo, np.r_[hi[:2], self.hip+2], rough))
        if self.arms: far = np.concatenate([l.joints for l in self.arms]); parts.append((2, self.piece(2), np.maximum(lo, far.min(0)-15), np.minimum(np.r_[hi[:2], cut or hi[2]], far.max(0)+15), .3))
        for hand in self.hands: ends = np.array([hand.at, hand.at+20*hand.way]); parts.append((2, lambda p, hand=hand: (lambda t: np.where(t[1], np.maximum(self(p), hand.START-t[0]), 9.).astype("f4"))(hand.past(np.asarray(p))), ends.min(0)-9, ends.max(0)+9, .16))
        P, N, F, K, n = [], [], [], [], 0
        for k, field, a, b, h in parts:
            p, q, f = mesh(field, a, b, h)
            if np.einsum("ij,ij->i", np.cross(p[f[:, 1]]-p[f[:, 0]], p[f[:, 2]]-p[f[:, 0]]), q[f[:, 0]]).mean() < 0: f = f[:, ::-1]
            piece = lumps(f, len(p)); size = np.bincount(piece); keep = size[piece] > .02*size.max(); new = np.cumsum(keep)-1; f = f[keep[f].all(1)]; P.append(p[keep]); N.append(q[keep]); F.append(new[f]+n); K.append(np.full(int(keep.sum()), k)); n += int(keep.sum())
        return np.concatenate(P).astype("f4"), np.concatenate(N).astype("f4"), np.concatenate(F), np.concatenate(K)


def grown(rgb, own, r):
    """The dots inside an outline carried on past it, so a colour never mixes with the backdrop."""
    i = distance_transform_edt(distance_transform_edt(own) < r, return_distances=False, return_indices=True); return rgb[tuple(i)]


def over(field, q, view, p, px, arms):
    """How clear a point is of the arms as a picture itself holds them, which is never quite where the solid has them: what lies under one there shows the arm."""
    size = np.exp(view.v[3]); bare = np.ones(len(px))
    for i, h in enumerate(field.hands):
        side = h.name.split("_")[0]; at = [q.body.get(f"{side}_{n}_joint") for n in ("shoulder_1", "forearm", "hand")]; own = q.on(view(h.path[:3])); a, b, c = (np.array(m if m is not None else o)/size for m, o in zip(at, own)); way = (c-b)/max(np.linalg.norm(c-b), 1e-6); path = np.array([a+(b-a)*.6, b, c, c+17*way]); far = np.full(len(px), 1e9)
        for (u, v), wide in zip(zip(path[:-1], path[1:]), (5., 5., 7.5)): m = v-u; t = np.clip(((px/size-u) @ m)/max(m @ m, 1e-6), 0, 1); far = np.minimum(far, np.linalg.norm(px/size-u-t[:, None]*m, axis=1)-wide)
        bare = np.where((arms == i+1) | h.sleeve(p), bare, np.minimum(bare, 1-(1-smooth(0, 1.5, far))*smooth(11, 14, clear(p, [h.path]))*(((h.path[1:3].mean(0)-p) @ view.turn[1]) < 0)))      # where the arm grows out of the body the two are one skin
    return bare


def laid(field, p, n, view, q, piece, tree, arms=None):
    """Where points lie on a picture, how surely it shows them, and how squarely."""
    step = max(1, round(np.exp(view.v[3])*.1)); u, P, cell = traced(field, view, q, step); deep = np.full((len(range(step//2, q.tall, step)), len(range(step//2, q.wide, step))), 1e3, "f4"); deep[cell[:, 1], cell[:, 0]] = (P-view.mid) @ view.turn[1]
    near = tree.query(P)[1]
    if q.bare and arms is not None: c = cell[arms[near] > 0]; deep[c[:, 1], c[:, 0]] = 1e3
    whose = np.full(deep.shape, -1); whose[cell[:, 1], cell[:, 0]] = piece[near]
    px = view(p); d = (p-view.mid) @ view.turn[1]; own = q.on(px); square = -(n @ view.turn[1]); under = own[:, 1] > (q.floor or 1e9); c = np.floor(px/step).astype(int); ok = (own > 1).all(1) & (own < [q.wide-2, q.tall-2]).all(1); c = np.clip(c, 0, np.array(deep.shape[::-1])-1); hide = d-deep[c[:, 1], c[:, 0]]; slack = .12+.8*step/np.exp(view.v[3])/np.clip(square, .15, 1)
    see = ok*(1-smooth(slack, slack+.5, hide))*smooth(0, .05, square); other = whose[c[:, 1], c[:, 0]]; blind = (hide > 2.2) | (square < -.35) | (hide > .15) & (other != piece) & (other >= 0)      # nothing at all of what another limb covers, a little of what is only just out of sight
    def faded(whose, piece, a_, b_, gap=.15):                                # and it fades towards the edge of what covers it
        fade = np.ones(len(p))
        for i in np.unique(piece):
            them = (whose != i) & (whose >= 0); m = np.flatnonzero(piece == i)
            if not them.any(): continue
            far, (a, b) = distance_transform_edt(~them, return_indices=True); y, x = c[m, 1], c[m, 0]; over = deep[a[y, x], b[y, x]] < d[m]-gap; fade[m] = np.where(over, smooth(a_, b_, far[y, x]*step/np.exp(view.v[3])), 1)
        return fade
    see = np.where(blind & ok, 8/255, np.maximum(np.maximum(see, 16/255)*faded(whose, piece, 1.4, 3.), 8/255))      # what is hidden for as long as nothing moves is never less than 8
    if arms is not None and not q.bare: held = np.full(deep.shape, -1); held[cell[:, 1], cell[:, 0]] = arms[near]; other = held[c[:, 1], c[:, 0]]; see = see*over(field, q, view, p, own, arms)*faded(held, arms, .5, 1.6, 2.5)*~(ok & (hide > 1.) & (other != arms) & (other >= 0))
    if arms is not None and q.close: see = see*smooth(6.5, 10, clear(p, [np.array([h.path[0]*.7+h.path[1]*.3, *h.path[1:3]]) for h in field.hands]))      # a close picture of the head has the arms hanging another way, from the shoulder down
    own_ = 1. if field.face is None else smooth(2.2, 3.4, field.face.query(p)[0])      # the nose is no such edge: the face is the one place that is sure
    for r, left in ((1., .4), (.5, .1)):                               # beside the edge of what stands before it, a chin over a neck or an ear over hair, a picture and the solid never quite agree which of the two it shows
        n_ = max(1, round(r*np.exp(view.v[3])/step)); y, x = np.mgrid[-n_:n_+1, -n_:n_+1]; before = grey_erosion(deep, footprint=x*x+y*y <= n_*n_+1)[c[:, 1], c[:, 0]]; gap = d-before-r*np.minimum(np.sqrt(np.maximum(1-square**2, 0))/np.clip(square, .2, 1), 3.); see = see*(1-(1-left)*smooth(.5, 1.1, gap)*own_)
    return own.astype("f4"), np.where(under, 0, see).astype("f4"), np.clip(square, 0, 1).astype("f4")


def thinned(m):
    """A shape worn down to the line along its middle."""
    m = np.pad(m, 1).copy()
    for _ in range(60):
        before = m.sum()
        for odd in (False, True):
            r = [np.roll(m, s, (0, 1)) for s in ((1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1))]; many = np.sum(r, 0, dtype=int); turns = np.sum([~r[i] & r[(i+1) % 8] for i in range(8)], 0); a, b, c, d = r[0], r[2], r[4], r[6]
            m &= ~((many >= 2) & (many <= 6) & (turns == 1) & (~(a & b & d) & ~(a & c & d) if odd else ~(a & b & c) & ~(b & c & d)))
        if m.sum() == before: break
    return m[1:-1, 1:-1]


def strands(field, p, n, view, q, floor, face=None, sides=6):
    """Hair that stands off the solid in a picture, every lock of it round and grown from where it leaves the head, so it is the same hair from anywhere."""
    size = np.exp(view.v[3]); step = max(1, round(.035*size)); unit = size/step; u, P, cell = traced(field, view, q, step); tall, wide = len(range(step//2, q.tall, step)), len(range(step//2, q.wide, step)); y, x = np.mgrid[:tall, :wide]; own = q.mask[step//2::step, step//2::step] > .4
    rgb = np.stack([gaussian_filter(q.rgb[..., c], .4*step)[step//2::step, step//2::step] for c in range(3)], -1); open_ = distance_transform_edt(~own) > 2*unit; towards = np.median(rgb[own], 0)-np.median(rgb[open_], 0) if open_.sum() > 50 else np.ones(3); lit = rgb @ (towards/max(np.linalg.norm(towards), 1e-6)); own |= (lit-gaussian_filter(lit, .22*unit) > .035) & (distance_transform_edt(~own) < 4*unit)      # an outline misses what is as thin as a hair, the light on it does not
    cover = np.zeros((tall, wide), bool); c = np.clip((q.on(u)/step).astype(int), 0, [wide-1, tall-1]); cover[c[:, 1], c[:, 0]] = True; cover = binary_closing(np.pad(cover, 4), iterations=3)[4:-4, 4:-4]; off = distance_transform_edt(~cover)/unit; m = own & ~cover & (y*step < view([[0, 0, floor]])[0, 1])
    broad = max(1, round(.32*unit)); fat = distance_transform_edt(~binary_erosion(np.pad(m, broad), np.hypot(*np.mgrid[-broad:broad+1, -broad:broad+1]) <= broad)[broad:-broad, broad:-broad]) <= broad*1.3; m &= ~fat; m = np.isin(label(m, np.ones((3, 3)))[0], np.flatnonzero(np.bincount(label(m, np.ones((3, 3)))[0].ravel()) > .06*unit**2)[1:]); line = thinned(m); wide_ = distance_transform_edt(m)/unit
    gy, gx = np.nonzero(line)
    if len(gx) < 5: return None
    at = np.stack((gx, gy), 1); near = np.array(sorted(cKDTree(at).query_pairs(1.5))).reshape(-1, 2); long = np.linalg.norm(at[near[:, 0]]-at[near[:, 1]], axis=1); graph = csr_matrix((long, near.T), (len(at),)*2); name = connected_components(graph, False)[1]; roots = np.array([(i := np.flatnonzero(name == k))[np.argmin(off[gy[i], gx[i]])] for k in range(name.max()+1)]); far, back, _ = dijkstra(graph, False, roots, return_predecessors=True, min_only=True)
    side = np.abs(n @ view.eye) < .35; tree = cKDTree(q.on(view(p[side]))); depth = (p[side]-view.mid) @ view.turn[1]; used = np.zeros(len(at), bool); out, N, F, tones, count = [], [], [], [], 0; home = distance_transform_edt(~cover, return_indices=True)[1]; within = distance_transform_edt(cover) > .6*unit
    for tip in np.argsort(-far):
        if used[tip]: continue
        path = [tip]
        while back[path[-1]] >= 0 and not used[path[-1]]: path.append(back[path[-1]])
        used[path] = True; path = np.array(path[::-1]); length = far[tip]-far[path[0]]
        away = off[gy[path], gx[path]]
        if length < .8*unit or away.max() < .55 or np.median(away) < .3 or away.min() > 1.2: continue      # along the outline it is the outline, and nothing hangs in the air
        shine = rgb[gy[path], gx[path]]; bright = shine.sum(1); by = home[:, gy[path[0]], gx[path[0]]]; box = tuple(slice(max(0, c-int(1.5*unit)), c+int(1.5*unit)+1) for c in by); there = within[box]; tone = np.median(shine[bright >= np.median(bright)], 0); tone = .3*tone+.7*np.median(rgb[box][there], 0) if there.any() else tone; a = (at[path]+.5)*step; root = tree.query(a[:1], 12)[1][0]; k = max(4, int(length/unit/.12)); t = np.linspace(0, 1, k+1); a = np.stack([np.interp(t, np.linspace(0, 1, len(a)), np.convolve(np.pad(a[:, i], 4, mode="reflect", reflect_type="odd") if len(a) > 4 else np.pad(a[:, i], 4, mode="edge"), np.ones(9)/9, "valid")) for i in (0, 1)], 1)
        if away[0] < 1.2: a = np.concatenate(([(home[::-1, gy[path[0]], gx[path[0]]]+.5)*step], a)); t = np.r_[0, t]      # it starts at the head
        for _ in range(12): a[1:-1] = .5*a[1:-1]+.25*(a[:-2]+a[2:])
        o, d = view.line(q.off(a)); line3 = o+d*np.median(depth[root]); chord = line3[-1]-line3[0]; chord /= max(np.linalg.norm(chord), 1e-6); bow = line3-line3[0]; bow -= np.outer(bow @ chord, chord); line3 = line3+np.cross(chord, bow)*(-1)**len(out)*.8      # a lock that curls to the side curls to the front or the back as well
        if face is not None and len(face) and np.median(cKDTree(face).query(line3)[0]) < 3.5: continue
        r = np.interp(np.linspace(0, 1, len(a)), np.linspace(0, 1, len(path)), np.clip(.8*wide_[gy[path], gx[path]], .02, .11)); r = np.maximum(gaussian_filter(r, 2)*np.minimum(1, (1-t)*4+.15), .012); way = np.gradient(line3, axis=0); way /= np.maximum(np.linalg.norm(way, axis=1, keepdims=True), 1e-6); one = np.cross(way, view.eye); one /= np.maximum(np.linalg.norm(one, axis=1, keepdims=True), 1e-6); two = np.cross(way, one)
        turn = np.arange(sides)*2*np.pi/sides; ring = np.cos(turn)[None, :, None]*one[:, None]+np.sin(turn)[None, :, None]*two[:, None]; k = len(a); i = (np.arange(k-1)[:, None]*sides+np.arange(sides)).ravel()+count; e = (np.arange(k-1)[:, None]*sides+(np.arange(sides)+1) % sides).ravel()+count
        out.append((line3[:, None]+ring*r[:, None, None]).reshape(-1, 3)); N.append(ring.reshape(-1, 3)); F += [np.stack((i, i+sides, e), 1), np.stack((e, i+sides, e+sides), 1)]; tones.append(np.tile(tone, (k*sides, 1))); count += k*sides
    if not out: return None
    f = np.concatenate(F); v = np.concatenate(out); w = np.concatenate(N)
    if np.einsum("ij,ij->i", np.cross(v[f[:, 1]]-v[f[:, 0]], v[f[:, 2]]-v[f[:, 0]]), w[f[:, 0]]).mean() < 0: f = f[:, ::-1]
    return v.astype("f4"), w.astype("f4"), f, np.concatenate(tones).astype("f4")


def evened(colour, own_away, size):
    """What takes the light along an outline away, for every fifth of a centimetre inside it, so a picture can be seen from elsewhere."""
    d, on = -own_away/size, own_away < 0; far = np.median(colour[on & (d > 1.6) & (d < 4)], 0) if (on & (d > 1.6) & (d < 4)).sum() > 50 else np.median(colour[on], 0); out = []
    for k in range(STEPS):
        m = on & (d >= .2*k) & (d < .2*k+.2); out.append(np.clip(far/np.maximum(np.median(colour[m], 0), 1e-4), .12, 1.2) if m.sum() > 50 else np.ones(3))
    return np.array(out, "f4")


def spread(D, w, sizes=(48, 16, 5)):
    """Fill what is not known well from what is known around it, from afar first."""
    out = np.stack([np.full(w.shape, (D[..., j]*w).sum()/(w.sum()+1e-6)) for j in range(D.shape[2])], -1)
    for s in sizes: W = gaussian_filter(w, s)[..., None]; out = (np.stack([gaussian_filter(D[..., j]*w, s) for j in range(D.shape[2])], -1)+.02*out)/(W+.02)
    return out


def slid(field, pictures, views, a, b, wide=400, rounds=4):
    """How two pictures have to give so both show the same thing at the same place half way between them. A view from there, and a shift for each of its dots in both."""
    va, vb, qa, qb = views[a], views[b], pictures[a], pictures[b]; mid = spun(va, side_now(va)+turned(side_now(vb)-side_now(va))/2, np.array([[0, 0, va.mid[2]]])); step = max(1, round(max(qa.rgb.shape[:2])/wide)); _, p, cell = traced(field, mid, Blank(qa, mid, field), step)
    side = max(qa.tall, qa.wide)//step+2; at = cell[:, 1], cell[:, 0]; e = .3; g = np.stack([field(p+np.eye(3)[j]*e)-field(p-np.eye(3)[j]*e) for j in range(3)], 1); g /= np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-6); y, x = np.mgrid[:side, :side].astype(float); sides = []
    for q, v in ((qa, va), (qb, vb)):
        u = v(p); w = q.on(u); inside = map_coordinates(q.away, [w[:, 1]-.5, w[:, 0]-.5], order=1, mode="nearest") < -1; good = inside*(w > 3).all(1)*(w < [q.wide-3, q.tall-3]).all(1)*smooth(.08, .35, g @ v.eye); U, W = np.zeros((side, side, 2)), np.zeros((side, side)); U[at] = u; W[at] = good; sides.append([q, U, W, np.zeros((side, side, 2))])
    both = sides[0][2]*sides[1][2]; solid_ = np.zeros((side, side), bool); solid_[at] = True; per = [spread(U, solid_*1.) for _, U, _, _ in sides]
    for i, (q, U, W, D) in enumerate(sides): U[~solid_] = per[i][~solid_]
    def shown(q, U, D): w = q.on((U+.5*D)[both > .02]); im = np.full((side, side, 3), .5); im[both > .02] = np.stack([map_coordinates(q.rgb[..., j], [w[:, 1]-.5, w[:, 0]-.5], order=1, mode="nearest") for j in range(3)], 1); return im
    if both.sum() < 400: return mid, step, sides[0][3], sides[1][3]
    size = np.exp(mid.v[3])/step
    for r in range(rounds):
        f, sure = pulled(*[shown(q, U, D) for q, U, _, D in sides]); f = spread(f, sure*both*(np.hypot(f[..., 0], f[..., 1]) < 4*size)); f *= np.minimum(1, 3*size/np.maximum(np.hypot(f[..., 0], f[..., 1]), 1e-6))[..., None]
        for i, sign in ((0, -.5), (1, .5)):
            q, U, W, D = sides[i]; to = [y+sign*f[..., 1], x+sign*f[..., 0]]; now = U+.5*D; move = np.stack([map_coordinates(now[..., j], to, order=1, mode="nearest")-now[..., j] for j in (0, 1)], -1); move[np.hypot(move[..., 0], move[..., 1]) > 4*np.exp(views[(a, b)[i]].v[3])] = 0; sides[i][3] = D+2*spread(move, solid_*(both+.01), (3,))
    return mid, step, sides[0][3], sides[1][3]


class Sheet:
    """Two pictures from one side on one sheet: one for the body, and beside it the one its arms come from."""
    bare, floor = False, None

    def __init__(self, a, b):
        self.tall, self.start, self.wide = max(a.tall, b.tall), a.wide, a.wide+b.wide; self.rgb = np.zeros((self.tall, self.wide, 3), "f4"); self.mask = np.zeros((self.tall, self.wide), "f4"); self.away = np.full((self.tall, self.wide), 99., "f4"); self.close = a.close
        for q, x in ((a, 0), (b, a.wide)):
            at = slice(q.tall), slice(x, x+q.wide); self.rgb[at], self.mask[at], self.away[at] = q.rgb, q.mask, q.away
            if q.floor: self.away[int(q.floor):q.tall, at[1]] = -99


class Blank:
    """The sheet of a picture, with nothing on it but where the solid may be."""
    def __init__(self, q, view, field):
        self.wide, self.tall, self.shift = q.wide, q.tall, None; self.away = np.full((q.tall, q.wide), -9., "f4"); self.on = self.off = lambda u: np.asarray(u, float)


def owned(p, n, put, colours, deep, order, pictures, views, piece, heads, inner, face=None, tell=lambda *a: None, cell=.7, rounds=200):
    """Which picture every spot of the surface wears, from wherever it is looked at: few of them, each in one large piece, and seams where two show the same."""
    _, own = np.unique(np.c_[np.floor(p/cell), piece, np.round(n*1.2)].astype(int), axis=0, return_inverse=True); own = own.ravel(); many = np.bincount(own); rims = [.02+.98*smooth(0, .4, a) for a in deep]; mean = lambda a: np.stack([np.bincount(own, a[:, j]) for j in range(a.shape[1])], 1)/many[:, None]
    q, m = mean(p), mean(n); m /= np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-6); see = mean(np.stack([a[1] for a in put], 1)); deep = mean(np.stack(deep, 1)); tree = cKDTree(np.c_[q, 2.5*m]); d, i = tree.query(np.c_[q, 2.5*m], 10, workers=-1); share = np.exp(-(d/(1.6*cell))**2)*(d < 4*cell); share[:, 0] = 0; share /= np.maximum(share.sum(1), 1e-6)[:, None]
    wide = m.copy()
    for _ in range(40): wide = m*.15+.85*(wide[i]*share[..., None]).sum(1)                       # the way a whole region faces, not a wrinkle of it
    wide /= np.maximum(np.linalg.norm(wide, axis=1, keepdims=True), 1e-6); sides = np.array([side_now(views[k]) for k in order]); near = np.array([pictures[k].close for k in order]); cost = np.zeros((len(q), len(order)), "f4")
    marks_ = face
    if face is not None and len(face): mine = 1-smooth(2.2, 3.8, cKDTree(face*(1, .45, 1)).query(q*(1, .45, 1))[0]); mine *= smooth(-.1, .3, wide @ [0, -1, 0]); front = np.argmin(np.where(near == bool(heads), np.abs(sides), 999))      # one picture has all of the face
    else: mine = None
    for j, k in enumerate(order):
        some = np.flatnonzero(near == near[j]); best = [some[np.argmin(np.abs(turned(sides[some]-a)))] for a in (0, 90, 180, -90)]; face = wide @ views[k].eye
        cost[:, j] = 1.5*(1-face)+3*(1-smooth(.15, .75, see[:, j]))+2*(1-smooth(.05, .3, m @ views[k].eye))+(0 if j in best else .55 if near[j] else .25)+(0 if near[j] or not heads else .35)
        cost[:, j] += 2.5*(1-smooth(.15, 1.1, deep[:, j]))+(3.5*mine if mine is not None and j != front else 0)      # the edge of a picture shows its light, not the figure
        if near[j]: low = (pictures[k].tall-pictures[k].on(views[k](q))[:, 1])/np.exp(views[k].v[3]); cost[:, j] += 6*(1-smooth(2, 8, low))
    soft = lambda e, t: (lambda x: x/x.sum(1, keepdims=True))(np.exp(-(e-e.min(1, keepdims=True))/t)); P = soft(cost, .25)
    for r in range(rounds//2): P = soft(cost+2.2*(1-(P[i]*share[..., None]).sum(1)), .25-.15*2*r/rounds)
    used = np.flatnonzero(np.bincount(P.argmax(1), minlength=len(order)) > .003*len(q)); tell("used", [order[j] for j in used]); cost, C = cost[:, used], np.stack([mean(colours[j]) for j in used], 1); apart = np.sqrt(((C[:, :, None]-C[:, None])**2).sum(-1)).astype("f4"); apart = .6*apart+.4*(apart[i]*share[..., None, None]).sum(1); apart = apart/max(np.median(apart[apart > 0]), 1e-4); P = soft(cost, .25)
    for r in range(rounds): N = (P[i]*share[..., None]).sum(1); P = soft(cost+np.einsum("nb,nab->na", N, 1.6*(1-np.eye(len(used)))+1.1*np.minimum(apart, 3)), .25-.19*r/rounds)      # a seam costs more where the two differ
    H = np.eye(len(used), dtype="f4")[P.argmax(1)]; H = .5*H+.5*(H[i]*share[..., None]).sum(1); d, i = tree.query(np.c_[p, 2.5*n], 4, workers=-1); w = 1/(d+.15)**2; W = np.zeros((len(p), len(order)), "f4")
    for c in range(4): W[:, used] += H[i[:, c]]*w[:, c, None].astype("f4")
    W /= w.sum(1)[:, None]; sure = np.zeros((len(p), len(order)), "f4")
    if mine is not None: sure[:, front] = 1-smooth(2., 3.2, cKDTree(marks_).query(p)[0]); W *= 1-sure[:, front, None]; W[:, front] = np.maximum(W[:, front], sure[:, front])      # the sides of the nose too, which another would draw a second time
    W *= np.stack([np.maximum(smooth(.1, .45, a[1])*smooth(.02, .25, a[2])*deeper, sure[:, j]) for j, (a, deeper) in enumerate(zip(put, rims))], 1).astype("f4"); W[W < .04*W.max(1, keepdims=True)] = 0; t = W.sum(1); W /= np.maximum(t, 1e-6)[:, None]; W[(t < .12) | inner] = 0; return W


def usual(a):
    """The middle one of what several pictures say, where any of them says something."""
    with warnings.catch_warnings(): warnings.simplefilter("ignore", RuntimeWarning); return np.nanmedian(a, axis=1)


class Level:
    """Broad averages over a surface: what is said of one spot, said of the hand's breadth around it."""

    def __init__(self, p, n, cell=1.2):
        own = np.unique(np.c_[np.floor(p/cell), np.round(n*.8)].astype(int), axis=0, return_inverse=True)[1].ravel(); self.own, self.many = own, np.bincount(own); mean = lambda a: np.stack([np.bincount(own, a[:, j]) for j in range(3)], 1)/self.many[:, None]
        self.q = np.c_[mean(p), 2*mean(n)]; self.tree = cKDTree(self.q); d, self.i = self.tree.query(np.c_[p, 2*n], min(8, len(self.q)), workers=-1); w = np.exp(-(d/cell)**2)+1e-6; self.w = w/w.sum(1, keepdims=True)

    def back(self, a): return (a[self.i]*(self.w if a.ndim < 2 else self.w[..., None])).sum(1)
    def level(self, a): return self.back(np.bincount(self.own, a)/self.many)

    def shine(self, own, others, known):
        """Light painted on one picture, on a shoulder or along a lock of hair, stays behind when a figure turns: how much to take off where the one a spot wears is brighter than most that show it."""
        at = np.full((len(self.many), len(others), 3), np.nan, "f4"); sums = np.stack([np.bincount(self.own, own[:, c]) for c in range(3)], 1)/self.many[:, None]
        def one(j):
            n = np.bincount(self.own, known[j].astype(float)); ok = n > .5*self.many
            for c in range(3): at[ok, j, c] = (np.bincount(self.own, others[j][:, c]*known[j])/np.maximum(n, 1))[ok]
        list(POOL.map(one, range(len(others)))); few = np.isfinite(at[..., 0]).sum(1) < 2; at[few] = sums[few, None]; told = usual(at); sure = np.flatnonzero(~few)
        if len(sure) > 100 and few.any(): near = np.median(told[sure][cKDTree(self.q[sure]).query(self.q[few], 60, workers=-1)[1]], 1); much = sums[few].sum(1)/np.maximum(near.sum(1), 1e-4); told[few] = np.where((much > 1.5)[:, None], near*1.3, told[few])      # seen by one alone, it is held to what lies around it
        told = self.back(told); return np.clip(1.08*told.sum(1)/np.maximum(self.back(sums).sum(1), 1e-4), .4, 1), told


def differing(p, n, put, order, pictures, views, sheet, low=None):
    """How far each picture is from what the others say: the colours it gives the same places, and how much of its outline the solid they agree on leaves out."""
    broad = Level(p, n, 2.); count = len(broad.many); at = np.full((count, len(order), 3), np.nan, "f4")
    def told(j):
        k = order[j]; u, see, square = put[j]; q = [u[:, 1]-.5, u[:, 0]-.5]; ok = (see > .6) & (square > .45) & (map_coordinates(sheet[k].away, q, order=1, mode="nearest") < -np.exp(views[k].v[3])); m = np.bincount(broad.own, ok.astype(float)); some = m > .5*broad.many
        for c in range(3): at[some, j, c] = (np.bincount(broad.own, map_coordinates(sheet[k].rgb[..., c], q, order=1, mode="nearest")*ok)/np.maximum(m, 1))[some]
        cell = .4*np.exp(views[k].v[3]); wide, tall = int(pictures[k].wide/cell)+1, int(pictures[k].tall/cell)+1; c = (pictures[k].on(views[k](p))/cell).astype(int); c = c[((c >= 0) & (c < [wide, tall])).all(1)]; there = np.zeros((tall, wide), bool); there[c[:, 1], c[:, 0]] = True; there = binary_dilation(there, iterations=2)
        y, x = np.minimum((np.arange(tall)+.5)*cell, pictures[k].tall-1).astype(int), np.minimum((np.arange(wide)+.5)*cell, pictures[k].wide-1).astype(int); own = binary_opening(pictures[k].mask[y][:, x] > .5, iterations=1); last = min(pictures[k].floor or 1e9, views[k]([[0, 0, low+6]])[0, 1] if low is not None and pictures[k].close else 1e9); own[y > last] = False; return float((own & ~there).sum()/max(own.sum(), 1))
    shape = list(POOL.map(told, range(len(order)))); out = []
    far = np.abs(at-usual(at)[:, None]).sum(2); far[np.isfinite(at[..., 0]).sum(1) < 3] = np.nan; colour = [float(np.median(a)) if len(a := far[np.isfinite(far[:, j]), j]) > 40 else 0. for j in range(len(order))]
    return {k: dict(colour=round(colour[j], 3), shape=round(shape[j], 3)) for j, k in enumerate(order)}


def dressed(pictures, tell=lambda *a: None):
    """The whole figure: its surface, what it wears, and where its joints are."""
    found = around(pictures, tell); views, tracks = found["views"], found["tracks"]; field = Solid(found, pictures); tell("solid")
    X = [(t[2], ((t[7]-t[2])*t[5]).sum(1), t[6]) for t in tracks]; field.sink(np.concatenate([q[0] for q in X]), np.clip(np.concatenate([q[1] for q in X]), -1.6, .6), np.concatenate([q[2] for q in X])); tell("sunk")
    if found["face"] is not None and len(found["marks"]) > 1: visage.into(field, visage.bent(found["face"], found["marks"], pictures, views, tell=tell)); field.face = cKDTree(found["face"]); tell("face in")
    marks = found["joints"] or {}; marks = {**{JOINTS[k]: v for k, v in marks.items() if k in JOINTS}, **jointed(pictures, views)}; limbs = limbed(marks, field, found["face"]); field.split(limbs)
    if "arm" in " ".join(l.name for l in limbs) and not field.arms: field.hands = [h for h in (Hand(l, np.sign(l.joints[3][0]-limbs[0].joints[-1][0]) or 1, pictures, views) for l in limbs if "arm" in l.name) if h.ok]; tell("hands", [(h.name, h.k, h.back, round(getattr(h, "fit", 0), 2)) for h in field.hands])
    p, n, f, piece = field.mesh(); f = field.parted(p, f); inner = (field(p) < -.6) | (field.cut(p) < 1.); tell("mesh", len(p), "hangs", int((piece == 1).sum())); order = [*sorted((k for k in pictures if pictures[k].close), key=lambda k: -side_now(views[k])), *sorted((k for k in pictures if not pictures[k].close), key=lambda k: -side_now(views[k]))]; heads = sum(pictures[k].close for k in order); pair = {k: o for k, o in found.get("twins", {}).items() if field.hands}
    for o in pair.values(): order.remove(o)                              # its arms come from the picture it was drawn over
    ankle = 6 if not found["joints"] else max([6]+[found["joints"][k][2]+4 for k in ("left_foot_joint", "right_foot_joint") if k in found["joints"]])
    fringe = max(field.low+9, found["face"][:, 2].min()-5 if found["face"] is not None and len(found["face"]) else 0) if heads else marks["neck", 0][2] if ("neck", 0) in marks else ankle
    tree = cKDTree(p); limb = np.where(piece == 2, 0, piece) if field.hands else piece; arms = None if not field.hands else np.max([(i+1)*(h.held(p) > .5) for i, h in enumerate(field.hands)], 0); sleeve = np.any([arms > 0, *(h.sleeve(p) for h in field.hands)], 0) if field.hands else np.zeros(len(p), bool); put = list(POOL.map(lambda k: laid(field, p, n, views[k], pictures[k], limb, tree, arms), order)); sheet = dict(pictures)
    for k, o in pair.items():
        q = sheet[k] = Sheet(pictures[k], pictures[o]); them = laid(field, p, n, views[o], pictures[o], limb, tree, arms); mine = put[order.index(k)]; size = np.exp(views[k].v[3])
        tell("arm", [h.path.round(1).tolist() for h in field.hands]); drawn = gaussian_filter(binary_opening(gaussian_filter(np.abs(pictures[k].rgb-pictures[o].rgb).max(2), 1.) > .05, iterations=2).astype("f4"), .3*size); m = sleeve & (map_coordinates(drawn, [them[0][:, 1]-.5, them[0][:, 0]-.5], order=1, mode="nearest") > .15); # beside the arm the two are one, and the bare one knows what is there
        cut = f[(some := m[f]).any(1) & ~some.all(1)]; twice = np.unique(cut[~m[cut]]); name = np.arange(len(p)); name[twice] = len(p)+np.arange(len(twice)); f = np.where((some.any(1) & ~some.all(1))[:, None], name[f], f)      # no facet has corners in both, so the ones along the seam are there twice
        put = [tuple(np.concatenate((a, a[twice])) for a in one) for one in put]; mine = put[order.index(k)]; them = them[0], np.r_[them[1], mine[1][len(p):]], np.r_[them[2], mine[2][len(p):]]; over_ = np.concatenate((them[0], them[0][twice])); them = over_, *them[1:]; m = np.r_[m, np.ones(len(twice), bool)]
        p, n, piece, inner, arms, limb, sleeve = (np.concatenate((a, a[twice])) for a in (p, n, piece, inner, arms, limb, sleeve)); put[order.index(k)] = tuple(np.where(m[:, None] if a.ndim > 1 else m, b+[q.start, 0] if a.ndim > 1 else b, a).astype("f4") for a, b in zip(mine, them))
    some = [k for k in order if pictures[k].close or not heads]; some = {min(some, key=lambda k: abs(turned(side_now(views[k])-a))) for a in (0, 90, 180, -90)}      # loose hair as the four that show it best have it
    tell("laid"); hair = [(order.index(k), *q) for k, q in zip(some, POOL.map(lambda k: strands(field, p, n, views[k], pictures[k], fringe, found["face"]), some)) if q]; tell("strands", [len(q[1]) for q in hair])
    size = np.array([[sheet[k].wide, sheet[k].tall] for k in order], float); total = len(p)+sum(len(q[1]) for q in hair); seen = np.zeros((total, len(order)), SEEN); code = lambda u, j: np.clip((u/size[j]+.5)/2*65535+.5, 0, 65534)
    light = lambda c: np.where(c < .04045, c/12.92, ((c+.055)/1.055)**2.4).astype("f4"); full = list(POOL.map(lambda k: grown(sheet[k].rgb, sheet[k].mask > .5, 1.6), order)); even = list(POOL.map(lambda j: evened(light(full[j]), sheet[order[j]].away, np.exp(views[order[j]].v[3])), range(len(order))))
    def shade(j, u): k = order[j]; q = [u[:, 1]-.5, u[:, 0]-.5]; deep = -map_coordinates(sheet[k].away, q, order=1, mode="nearest")/np.exp(views[k].v[3]); return np.stack([map_coordinates(lit[j][..., a], q, order=1, mode="nearest")*np.interp(deep, np.arange(STEPS)*.2+.1, even[j][:, a]) for a in range(3)], 1).astype("f4")
    lit = list(POOL.map(light, full)); every = list(POOL.map(lambda j: shade(j, put[j][0]), range(len(order)))); W = owned(p, n, put, [np.sqrt(a) for a in every], list(POOL.map(lambda j: -map_coordinates(sheet[order[j]].away, [put[j][0][:, 1]-.5, put[j][0][:, 0]-.5], order=1, mode="nearest")/np.exp(views[order[j]].v[3]), range(len(order)))), order, pictures, views, np.where(sleeve, 2, piece == 1), heads, inner, found["face"], tell); share = W.sum(0)/max(W.sum(), 1); tell("owned", [(k, round(float(s), 3)) for k, s in zip(order, share) if s > .001])
    used = np.flatnonzero(share > .001); meet = [(a, b) for x, a in enumerate(used) for b in used[x+1:] if ((W[:, a] > .1) & (W[:, b] > .1)).sum() > 200 and abs(turned(side_now(views[order[a]])-side_now(views[order[b]]))) < 65]; tell("meet", len(meet)); even_out = Level(p, n); moves = [np.zeros_like(put[j][0]) for j in range(len(order))]
    for armed_ in (False, True):
        who = np.flatnonzero(sleeve == armed_) if len(field.hands) else np.arange(0 if armed_ else len(p))
        if not len(who): continue
        name = lambda j: pair.get(order[j], order[j]) if armed_ else order[j]
        for (a, b), (mid, step, *D) in zip(meet, POOL.map(lambda q: slid(field, pictures, views, name(q[0]), name(q[1])), meet)):
            on = np.flatnonzero((W[:, a] > 0) & (W[:, b] > 0) & (sleeve == armed_)) if len(field.hands) else np.flatnonzero((W[:, a] > 0) & (W[:, b] > 0))
            if len(on) < 200: continue
            u = mid(p[on])/step-.5; A, B = (np.stack([map_coordinates(d[..., j], [u[:, 1], u[:, 0]], order=1, mode="nearest") for j in (0, 1)], 1) for d in D); here = Level(p[on], n[on]); level = here.level; gone = lambda s: level(np.abs(shade(a, put[a][0][on]+.5*s*A)-shade(b, put[b][0][on]+.5*s*B)).sum(1)); good = 1-smooth(.75, .95, gone(1)/np.maximum(gone(0), 1e-4)); good = level(good)*(1-smooth(1.5, 3., np.maximum(np.hypot(*A.T)/np.exp(views[order[a]].v[3]), np.hypot(*B.T)/np.exp(views[order[b]].v[3]))))      # only where it brings the two together
            moves[a][on] += A*(W[on, b]*good)[:, None]; moves[b][on] += B*(W[on, a]*good)[:, None]
    shown = np.zeros((len(p), 3), "f4")
    for j in used: m = np.flatnonzero(W[:, j] > 0); shown[m] += W[m, j, None]*shade(j, put[j][0][m]+moves[j][m])
    dim, plain = even_out.shine(shown, every, [(a[1] > .6) & (a[2] > .3) for a in put]); dim[W.sum(1) < .5] = 1; tell("shine", round(float((dim < .8).mean()), 3))
    for j, (u, *_) in enumerate(put): u += moves[j]; seen["see"][:len(p), j] = np.round(255*dim); seen["at"][:len(p), j] = code(u, j); seen["face"][:len(p), j] = np.round(255*W[:, j])
    # one coat for what no picture sees
    ok = (W.sum(1) > .5) & ~inner; colour = np.where(ok[:, None], plain*((shown.sum(1)*dim)/np.maximum(plain.sum(1), 1e-4))[:, None], 0).astype("f4")
    for k in np.unique(piece):                                         # each piece by what is seen of that piece
        src = np.flatnonzero(ok & (piece == k)); to = np.flatnonzero(~ok & (piece == k)); src = src[np.random.default_rng(0).permutation(len(src))[:150000]]
        if not len(to) or len(src) < 12: continue
        near = np.c_[p, 3*n]; cells = np.unique(np.floor(near[to]/1.5).astype(int), axis=0, return_inverse=True)[1].ravel(); many = np.bincount(cells); mid = np.stack([np.bincount(cells, near[to][:, c])/many for c in range(6)], 1); d, i = cKDTree(near[src]).query(mid, min(200, len(src)), workers=-1); told = np.median(colour[src][i], 1); d, i = cKDTree(mid).query(near[to], min(8, len(mid)), workers=-1); d, i = d.reshape(len(to), -1), i.reshape(len(to), -1); w = 1/(d+.5)**2; colour[to] = (told[i]*w[..., None]).sum(1)/w.sum(1, keepdims=True)      # what is usual near there, for no picture shows it
    def coat(k, u): j = order.index(k); q = [u[:, 1]-.5, u[:, 0]-.5]; deep = -map_coordinates(sheet[k].away, q, order=1, mode="nearest")/np.exp(views[k].v[3]); return np.stack([map_coordinates(light(full[j][..., a]), q, order=1, mode="nearest")*np.maximum(np.interp(deep, np.arange(STEPS)*.2+.1, even[j][:, a]), .3) for a in range(3)], 1)
    alone = []
    for hand in field.hands: i = np.flatnonzero((piece == 2) & hand.past(p)[1]); colour[i] = hand.paint(p[i], n[i], coat); alone.append(i)      # these wear their own colours, from any side
    colour = np.maximum(colour, 1e-4); seen["own"][:len(p)][inner] = -127
    for i in alone: seen["own"][i] = -127
    P, N, F, C, at = [p], [n], [f], [colour], len(p)
    for _, v, w, tri, tone in hair: seen["own"][at:at+len(v)] = -127; P.append(v); N.append(w); F.append(tri+at); C.append(light(tone)); at += len(v)
    coats = []
    for j, k in enumerate(order): e = -sheet[k].away/(2.6*np.exp(views[k].v[3])); e[int(sheet[k].floor or 1e9):] = 1; coats.append(np.uint8(np.dstack((full[j], np.sign(e)*np.sqrt(np.minimum(np.abs(e), 1))*.5+.5))*255+.5))
    start = np.array([[-side_now(views[k]), np.exp(views[k].v[3]), *size[j]] for j, k in enumerate(order)], "f4"); even = np.concatenate([np.pad(e, ((0, 0), (0, 1))) for e in even]).astype("f4"); tell("coat")
    return dict(p=np.concatenate(P).astype("f4"), n=np.concatenate(N).astype("f4"), f=np.concatenate(F).astype("u4"), colour=np.concatenate(C).astype("f4"), seen=seen, start=start, even=even, rings=np.array([len(order), 0, 0, 0]), skin=len(p), piece=piece, differ=differing(p, n, put, order, pictures, views, sheet, field.low if heads else None), face=found["face"] if found["face"] is not None else np.zeros((0, 3)), limbs=limbs), coats, order, found, field


def jointed(pictures, views):
    """Where the joints of a person are, from the pictures that show them whole."""
    marks = {}
    for k, q in pictures.items():
        if q.close: continue
        for name, v in max(q.found.get("people", [{}]), key=len, default={}).items():
            if name in JOINTS and (len(v) < 3 or v[2] > .2): marks.setdefault(name, []).append((views[k], np.array(v[:2])))
    out = {}
    for name, some in marks.items():
        if len(some) < 3: continue
        x = np.array([0, 0, TALL/2.]); w = np.ones(len(some))
        for _ in range(30):
            A, b, e = np.eye(3)*1e-6, np.zeros(3), []
            for (v, px), s in zip(some, w): size = np.exp(v.v[3]); J = v.slope(x[None])[0][0]/size; r = (px-v(x[None])[0])/size; A += s*J.T @ J; b += s*J.T @ r; e.append(np.linalg.norm(r))
            x = x+np.linalg.solve(A, b); w = 1/(1+(np.array(e)/3)**2)**2
        if np.median(e) < 9: out[JOINTS[name]] = x
    return out


# ---- how it moves ----------------------------------------------------------------------------------
def limbed(marks, field, face):
    """The limbs of a person, in centimetres: a line through every one and how thick the solid is around it. Anything else is one piece."""
    whole = field.body[0]; F = field.body[1]; at = whole.at[F.ravel() < 0]; mid = np.median(at, 0); have = lambda *q: all(k in marks for k in q); mean = lambda *q: np.mean([marks[k] for k in q], 0)

    def thick(line, share, most):
        """How far it is from a line to the surface, square to it."""
        line = np.array(line, float); way = np.gradient(line, axis=0); way /= np.linalg.norm(way, axis=1, keepdims=True); out = []
        for q, w in zip(line, way):
            a = np.cross(w, [0, 1, 0] if abs(w[1]) < .8 else [1, 0, 0]); a /= np.linalg.norm(a); b = np.cross(w, a); t = np.linspace(0, 2*np.pi, 24, endpoint=False); d = np.cos(t)[:, None]*a+np.sin(t)[:, None]*b; s = np.arange(.4, most*1.6, .4); gone = field((q+d[:, None]*s[:, None]).reshape(-1, 3)).reshape(len(t), len(s)) > 0; out.append(np.quantile(np.where(gone.any(1), s[gone.argmax(1)], most*1.6), share))
        return np.clip(out, .25*most, most)
    if not have(*((f"{s}_{q}", k) for s in ("left", "right") for q in ("arm", "leg") for k in range(3)), ("neck", 0)):
        z = np.array([at[:, 2].min()+4, TALL*.5, TALL-6.]); return [Limb("body", {}, np.c_[np.tile(mid[:2], (3, 1)), z], np.full(3, np.ptp(at[:, 0])*.4))]
    hip, neck = mean(("left_leg", 0), ("right_leg", 0)), marks["neck", 0]; chest = mean(("left_arm", 0), ("right_arm", 0))-[0, 0, .03*TALL]; top = np.array([neck[0], neck[1]-1, face[:, 2].mean() if face is not None and len(face) else neck[2]+.5*(TALL-neck[2])])
    trunk = np.array([hip+[0, 0, .02*TALL], hip*.5+chest*.5, chest]); limbs = [("body", {}, trunk, np.minimum(thick(trunk, .3, .115*TALL), [.085*TALL, .065*TALL, .075*TALL])), ("head", dict(on="body"), np.array([neck+[0, 0, .01*TALL], top]), np.array([.032, .062])*TALL)]
    for side in ("right", "left"):
        a = np.array([marks[f"{side}_arm", k] for k in range(3)]); tip = a[2]+(a[2]-a[1])/np.linalg.norm(a[2]-a[1])*.085*TALL; a = np.vstack((a, tip)); wide = thick(a, .4, .036*TALL); wide[3] = .02*TALL; limbs.append((f"{side}_arm", dict(on="body"), a, wide))
        l = np.array([marks[f"{side}_leg", k] for k in range(3)]); toe = l[2]+[0, -.075*TALL, -.62*l[2][2]]; l = np.vstack((l, toe)); wide = thick(l, .4, .055*TALL); wide[0] = max(wide[0], wide[1]*1.25); limbs.append((f"{side}_leg", dict(on="body"), l, wide))
    return [Limb(n, part, np.asarray(j, float), np.asarray(w, float)) for n, part, j, w in limbs]


class Coat:
    """The pictures a figure wears, as the renderer takes them."""


class Around(Skeleton):
    """A figure from pictures all round it, ready to move."""

    def __init__(self, made, height=1.7):
        k = height/TALL; o = made["out"]; piece = np.concatenate((o["piece"], np.full(len(o["p"])-o["skin"], 3))); self.string([Limb(l.name, dict(on=l.on), l.joints*k, l.radii*k) for l in o["limbs"]], height); self.scale = k
        c = self.coat = Coat(); c.pictures, c.start, c.even, c.rings = made["coats"], o["start"], o["even"], o["rings"]; p = o["p"]*np.float32(k); s = np.zeros((len(p), 6), "f4"); s[:, :3] = np.clip(o["colour"], 0, .97); s[:, 5] = -8
        self.rest = Figure(p, o["n"], s, o["f"].reshape(-1).astype("u4")); self.rest.alive = 0; [q.setflags(write=False) for q in (self.rest.positions, self.rest.normals, s, self.rest.corners)]
        self.still = np.array([[0, 0, .9*height, 0], [0, 0, .6*height, 0], [0, 0, 0, 1], [0, 0, 0, 1]], "f4"); self.rest.worn = SimpleNamespace(set=c, seen=o["seen"], cut=-1, features=0, still=self.still); self.skins = [dict(f=o["f"])]*2
        self.bind = made["bind"] if "bind" in made else self.tied(p, piece, made["field"], o["f"]); self.some = outer(p, self.bind, self.start[-1]); self.loose = bool(self.bind["loose"].max(initial=0) > 0)
        self.palms = self.facing(p[:o["skin"]], o["piece"]); self.stance = {"turns": self.at_ease()}; size = np.ptp(p[:o["skin"]], axis=0); self.pictures = []
        if "bind" not in made: self.unstretched(o, s)
        self.report = dict(notes=[] if "head" in self.named else ["No joints of a person were found in these pictures, so it moves as one piece."], outline=1., width_m=round(float(size[0]), 3), depth_m=round(float(size[1]), 3), joints={l.name: len(l.joints) for l in self.limbs}, triangles=len(o["f"]))

    def facing(self, p, piece):
        """The way each palm faces in the pictures: out of the flat of the hand, on the side of the body or the front."""
        out = {}
        for l in self.limbs:
            if "arm" not in l.name or len(l.joints) < 4: continue
            a, b = l.joints[2:4]; along = (b-a)/np.linalg.norm(b-a); s = np.sign(b[0]-self.limbs[0].joints[-1][0]) or 1; to = np.array([-s, -.6, -.3]); q = p[piece == 2] if (piece == 2).any() else p[l.near(p)[0] < .02*self.height]; q = q[q[:, 0]*s > 0]; t = (q-a) @ along/np.linalg.norm(b-a); q = q[(t > .25) & (t < 1.6)]
            if len(q) > 30: q = q-q.mean(0); q -= np.outer(q @ along, along); w, v = np.linalg.eigh(q.T @ q); flat = v[:, 1]; to = flat*np.sign(flat @ to) if w[1] < .7*w[2] else to
            to = to-along*(to @ along); out[l.name] = to/np.linalg.norm(to)
        return out

    def at_ease(self):
        """Pictures with the arms held out show more. Left to itself the figure lets them hang."""
        out = {}
        for l in self.limbs:
            if "arm" not in l.name: continue
            j = l.joints; s = np.sign(j[-1][0]-self.limbs[0].joints[-1][0]) or 1; d = (j[1]-j[0])/np.linalg.norm(j[1]-j[0]); wide = np.degrees(np.arctan2(s*d[0], -d[2]))
            if wide < 25: continue
            to = np.array([s*np.sin(np.radians(13)), d[1]*.5, -np.cos(np.radians(13))]); to /= np.linalg.norm(to); axis = np.cross(d, to); out[l.name] = Rotation.from_rotvec(axis/np.linalg.norm(axis)*np.arccos(np.clip(d @ to, -1, 1))).as_matrix()
            e = (j[2]-j[1])/np.linalg.norm(j[2]-j[1]); f = out[l.name] @ e; to = np.array([s*.10, -.20, -1.]); to /= np.linalg.norm(to); axis = np.cross(f, to); R = Rotation.from_rotvec(axis/max(np.linalg.norm(axis), 1e-9)*np.arccos(np.clip(f @ to, -1, 1))).as_matrix(); R = R @ out[l.name]; H = R
            if l.name in self.palms:                                   # and the palm turns to the thigh, the forearm rolling with it
                a, b = (q-to*(q @ to) for q in (R @ self.palms[l.name], np.array([-s, .25, 0]))); a = np.arctan2(np.cross(a, b) @ to, a @ b); H = Rotation.from_rotvec(to*a).as_matrix() @ R; R = Rotation.from_rotvec(to*a*.55).as_matrix() @ R; out[l.name+".2"] = R.T @ H
            out[l.name+".1"] = out[l.name].T @ R
        return out

    def unstretched(self, o, s):
        """Skin that a raised arm pulls out of the armpit was never in a picture. It wears the plain colour of what lies around it."""
        arms = [self.start[self.named[l.name]] for l in self.limbs if "arm" in l.name]
        if not arms or o["seen"].shape[1] < 4: return
        p, n, f, b = self.rest.positions, o["skin"], o["f"], self.bind; f = f[(f < n).all(1)]; e = np.unique(np.sort(np.concatenate((f[:, :2], f[:, 1:], f[:, ::2])), 1), axis=0); w = b["weight"]/65535.; far = 0
        for move, t in (("cheer", 2.), ("wave", 1.5)):
            R, T = self.standing(t, [{"move": move, "from": 0, "to": 4}], None, 0., None); q = sum(w[:, i, None]*(np.einsum("nij,nj->ni", R[b["bone"][:, i]], p)+T[b["bone"][:, i]]) for i in range(4)); far = np.maximum(far, np.linalg.norm(q[e[:, 0]]-q[e[:, 1]], axis=1)/(np.linalg.norm(p[e[:, 0]]-p[e[:, 1]], axis=1)+2e-4*self.height))
        share = np.max([(w*(b["bone"] == a)).sum(1) for a in arms], 0); trunk = (w*(b["bone"] < self.start[1])).sum(1); both = (share > .03) & (trunk > .03); hot = e[(far > 1.7) & both[e].any(1)]
        if len(hot) < 50: return
        near = cKDTree(p[hot].mean(1)).query(p[:n], 4, workers=-1)[0][:, 3]/self.height; much = 1-smooth(.004, .016, near); about = np.flatnonzero((near > .012) & (near < .05)); at = np.flatnonzero(much > .02); much = much[at]; c = o["colour"]; d, j = cKDTree(p[about]).query(p[at], 400, workers=-1); g = 1/(d+.01*self.height)**2; plain = np.median(c[about[j]], 1)*.5+(c[about[j]]*g[..., None]).sum(1)/g.sum(1, keepdims=True)*.5
        plain = c[at]+(plain-c[at])*smooth(0, .3, much)[:, None]; c[at] = plain; see, spot = o["seen"]["see"], o["seen"]["at"]; grade = np.zeros(n, np.uint8); grade[at] = np.round(much*15)      # kept in the last bits of what four pictures say of a point
        for k in range(4): see[:n, k] = see[:n, k] & 254 | grade >> k & 1
        spot[:n, 0, 0] = spot[:n, 0, 0] & 65534 | (p[:n, 0] > self.limbs[0].joints[-1][0]); s.setflags(write=True); s[at, :3] = np.clip(plain, 0, .97); s.setflags(write=False)

    def eased(self, p, W, f, which, reach=.04, rounds=400):
        """Where skin that goes with an arm meets skin that does not, share the pull over a hand's breadth, or a raised arm tears the armpit."""
        _, one = np.unique(np.round(p/(1e-5*self.height)).astype(np.int64), axis=0, return_inverse=True); one = one.ravel(); f = f[which[f].all(1)]; e = one[np.concatenate((f[:, :2], f[:, 1:], f[:, ::2]))]; first = np.full(one.max()+1, -1); first[one[::-1]] = np.arange(len(p))[::-1]
        V = W[first]; q = p[first]; e = np.unique(np.sort(e[e[:, 0] != e[:, 1]], 1), axis=0); torn = np.abs(V[e[:, 0]]-V[e[:, 1]]).max(1) > .12
        if not torn.any(): return W
        far = cKDTree(q[e[torn]].mean(1)).query(q, distance_upper_bound=2*reach*self.height, workers=-1)[0]/self.height; at = np.flatnonzero(far < 1.6*reach); new = np.full(len(q), -1); new[at] = np.arange(len(at)); e = new[e]; e = e[(e >= 0).all(1)]
        n = len(at); A = csr_matrix((np.ones(2*len(e), "f4"), (e.ravel(), e[:, ::-1].ravel())), (n, n)); many = np.maximum(np.asarray(A.sum(1)), 1); a = (1-smooth(reach, 1.6*reach, far[at]))[:, None].astype("f4"); X0 = V[at]; some = np.flatnonzero(X0.max(0) > 0); X0 = X0[:, some]; X = X0
        for _ in range(rounds): X = X0*(1-a)+a*(.3*X+.7*(A @ X)/many)
        V[np.ix_(at, some)] = X; out = W.copy(); m = np.isin(one, at); out[m] = V[one[m]]; return out

    def tied(self, p, piece, field, f):
        """Which bones move what. What hangs goes with the hips and gives way to the legs, and loose hair goes with what it grows from."""
        k = self.scale; body = field.piece(-1); own = (piece == 0) | (piece == 2); q = p[own]; b = Binding(self, lambda at, h: np.where((np.abs(field.apart(at/k, True)) < .5*field.body[0].h) | (field.cut(at/k) < np.clip(.2*h/k-.4, 0, .1)), 9., body(at/k))*k, q.min(0), q.max(0), cells=170); W = np.zeros((len(p), self.start[-1]), "f4"); W[own] = b.weights(q)
        for l in field.arms:                                           # past the shoulder an arm moves by itself, and nothing else goes with it
            i = self.named[l.name]; mine = slice(self.start[i], self.start[i+1]); d, u = l.near(p/k); W[:, mine] *= np.where(piece == 0, 1-smooth(.045, .08, np.linalg.norm(p/k-l.joints[0], axis=1)/TALL), 1)[:, None]; o = np.flatnonzero(piece == 2); o = o[d[o] == np.min([a.near(p[o]/k)[0] for a in field.arms], 0)]; keep = W[o, mine].copy(); W[o] *= 1-smooth(.2, .55, u[o])[:, None]; W[o, mine] = keep; none = o[W[o].sum(1) < 1e-3]; W[none, self.start[i]+np.minimum(u[none].astype(int), mine.stop-mine.start-1)] = 1
        if field.slit is not None:                                     # on one side of the cut below the armpit it goes with the arm, on the other with the body
            at = p/k; d, i = cKDTree(field.shoulders).query(at); low = field.shoulders[i, 2]-.035*TALL-at[:, 2]; t = smooth(.055*TALL, .055*TALL+3.5, d)*(1-smooth(.22*TALL, .26*TALL, d))*smooth(0, 2, low); limbs = [l for l in self.limbs if "arm" in l.name]; first = np.array([self.start[self.named[l.name]] for l in limbs]); near = first[cKDTree([l.joints[0]/k for l in limbs]).query(at)[1]]
            mine = np.zeros(W.shape[1], bool); mine[[n for l in limbs for n in range(self.start[self.named[l.name]], self.start[self.named[l.name]+1])]] = True; have = W[:, mine].sum(1); want = have+((field.body[0].sample(field.slit, at) < 0)-have)*t; some = np.flatnonzero(own & (t > 0)); chest = self.start[self.named["body"]+1]-1
            W[np.ix_(some, mine)] *= (want/np.maximum(have, 1e-3))[some, None]; W[np.ix_(some, ~mine)] *= ((1-want)/np.maximum(1-have, 1e-3))[some, None]; W[some, near[some]] += np.maximum(want[some]-W[np.ix_(some, mine)].sum(1), 0); W[some, chest] += np.maximum(1-W[some].sum(1), 0)
        for hand in field.hands: i = np.flatnonzero((piece == 2) & hand.past(p/k)[1]); w = smooth(hand.START, hand.START+2, hand.past(p[i]/k)[0])[:, None]; W[i] *= 1-w; W[i, self.start[self.named[hand.name]]+2] += w[:, 0]
        W[own] = np.where((t := W[own].sum(1, keepdims=True)) > 1e-3, W[own]/np.maximum(t, 1e-3), np.eye(W.shape[1])[self.start[self.named["body"]]]); W = self.eased(p, W, f, own) if len(field.arms) else W; loose = np.zeros(len(p), "f4"); m = piece == 1
        if m.any():
            low = p[m][:, 2]; hip = field.hip*k; down = np.clip((hip-low)/max(hip-low.min(), 1e-6), 0, 1); give = .5*smooth(0, .35, down); top = b.weights(p[m]); W[m, self.start[self.named["body"]]] = 1-give; mid = np.mean([self.limbs[self.named[n]].joints[0][0] for n in ("left_leg", "right_leg")]); left = smooth(-.05, .05, (p[m][:, 0]-mid)/self.height)
            i = np.flatnonzero(m); W[i, self.start[self.named["left_leg"]]] = give*left; W[i, self.start[self.named["right_leg"]]] = give*(1-left); hold = (1-smooth(.02, .3, down))[:, None]; top[:, [q for n in ("left_arm", "right_arm") if n in self.named for q in range(self.start[self.named[n]], self.start[self.named[n]+1])]] = 0; W[m] = hold*top/np.maximum(top.sum(1, keepdims=True), 1e-3)+(1-hold)*W[m]; loose[m] = .7*down**1.5
        m = piece == 3
        if m.any(): d, j = cKDTree(p[~m]).query(p[m], 6, workers=-1); w = 1/(d+.004*self.height)**2; w /= w.sum(1, keepdims=True); own = np.flatnonzero(~m)[j]; W[m] = (W[own]*w[..., None]).sum(1); loose[m] = (loose[own]*w).sum(1)+.35*smooth(.004, .03, d[:, 0]/self.height)
        return b.bind(p, W, loose=loose)

    def mesh(self, pose=None, t=0., life=0., lit=False, do=(), coarse=False, heading=None):
        """The figure at time t: awake, doing its moves, its joints turned by `pose`. It carries the light of its pictures."""
        if self.loose and (do or pose): late, R, T = self.trailing(t, do, pose, life, heading)
        else: (R, T), late = self.standing(t, do, pose, life, heading), None
        trunk = self.order[0]; swell = np.zeros(len(R)); swell[self.start[trunk]:self.start[trunk+1]] = .003*self.height*life*(.5+.5*np.sin(1.9*t))/max(np.median(self.limbs[trunk].wide), 1e-6)
        out = Bent(self.rest, self.bind, told(R, T, late, swell), self.some); out.joints = self.places(R, T); bones = (self.start[self.named["head"]] if "head" in self.named else 0, self.start[trunk+1]-1); turns = np.array(self.still)
        for i, b in enumerate(bones): turns[i, :3] = R[b] @ self.still[i, :3]+T[b]; turns[2+i] = Rotation.from_matrix(R[b]).as_quat()
        up = [0., 0.]
        for l in self.limbs:                                           # how far each arm is raised off the body
            if "arm" in l.name: d = R[self.start[trunk]].T @ R[self.start[self.named[l.name]]] @ (l.joints[1]-l.joints[0]); up[int(l.joints[0][0] > self.limbs[0].joints[-1][0])] = smooth(30., 65., np.degrees(np.arccos(np.clip(-d[2]/np.linalg.norm(d), -1, 1))))
        turns[1, 3] = np.round(up[0]*100)+.99*up[1]
        still = np.ones(len(R), bool)
        for l in self.limbs:
            if l.name in self.stance["turns"]: i = self.named[l.name]; still[self.start[i]:self.start[i+1]] = False      # arms that hang since they were taken: what they hid is left out for good
        swing = max((R[still].transpose(0, 2, 1) @ R[bones[1]]).trace(axis1=1, axis2=2).min(), -1); turns[0, 3] = smooth(.05, .2, np.arccos(np.clip((swing-1)/2, -1, 1))); out.turned = turns; return out
