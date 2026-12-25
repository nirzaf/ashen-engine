"""A figure from pictures taken all round it.

One law: every picture is the truth from where it was taken. The outlines of all of them hold the solid between
them, and what each one shows lies on that solid. Seen from where a picture was taken the figure is that picture,
and in between two it goes from the one to the other.

A folder of pictures is all it takes. Whole pictures show the figure from top to toe, close ones the top of it.
Ashen works out where each was taken from, lays them on each other and says which side it has not seen."""
from concurrent.futures import ThreadPoolExecutor
from copy import copy
import ctypes as ct
import re
from types import SimpleNamespace
import warnings

import numpy as np
from PIL import Image, ImageOps
from scipy.ndimage import binary_closing, binary_erosion, binary_opening, distance_transform_edt, binary_fill_holes, binary_propagation, gaussian_filter, grey_closing, grey_dilation, grey_erosion, binary_dilation, label, map_coordinates, maximum_filter, minimum_filter
from scipy.sparse import csr_matrix, diags, identity
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.sparse.linalg import cg
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from . import eyes, knobs, spectacles, visage
from .bones import Bent, Binding, Limb, Skeleton, outer, told
from .match import View, seat, shared
from .place import fill, native, notice
from .schema import Problem
from .sculpt import Figure

POOL = ThreadPoolExecutor(10)
MOST = 40                                        # pictures a figure can wear: coreWornMost in Core.metal and wornMost in Core.mm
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
    glass = None                                     # what it shows through glasses
    tip = 0.                                         # how far from above it was taken
    over = None                                      # drawn over a view Ashen made of the figure: the camera it had, and between which heights it was asked for

    def __init__(self, file, side):
        im = ImageOps.exif_transpose(Image.open(file)).convert("RGB"); im.thumbnail((2048, 2048), Image.LANCZOS)
        self.image, self.side = im, float(side); self.lost = None; self.tip = tip_of(str(getattr(file, "stem", file))); self.bare = bool(re.search(r"bare|no.?arms", str(getattr(file, "stem", file)).lower())); self.rgb = np.asarray(im, "f4")/255; masks, self.found = notice(self.rgb.astype(float)); self.tall, self.wide = self.rgb.shape[:2]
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

    def veiled(self, size):
        """Its outline with the thin cloth in it that lets the backdrop through. `size` is a centimetre in dots."""
        c = np.sqrt(np.clip(self.rgb, 0, 1)); far = distance_transform_edt(self.mask < .5) > 8*size
        if far.mean() < .05: return self.mask
        c = np.stack([gaussian_filter(c[..., j], .3*size) for j in range(3)], -1); off = np.abs(c-np.median(c[far], 0)).max(-1); some = (self.mask < .5) & (off > max(.15, 2*np.percentile(off[far], 99)))
        return np.maximum(self.mask, gaussian_filter(binary_opening(some | (self.mask > .5), iterations=max(1, round(.3*size))).astype("f4"), .1*size))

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


def tip_of(name):
    """How far above level a file name says a picture was taken from, in degrees: 0 for a level one."""
    return 85. if re.search(r"(?<![a-z])top(?![a-z])", name.lower()) else 45. if re.search(r"(?<![a-z])above(?![a-z])", name.lower()) else 0.


def seen_from(side, tip=0., roll=0.): return Rotation.from_euler("zxy", [side, tip, roll], degrees=True).as_rotvec()


def side_now(view): e = view.eye; return float(np.degrees(np.arctan2(-e[0], -e[1])))


# ---- where each was taken from ---------------------------------------------------------------------
def clear(p, paths):
    """How far points are from the arms, in centimetres."""
    far = np.full(p.shape[:-1], 1e9)
    for path in paths:
        for a, b in zip(path[:-1], path[1:]): m = b-a; t = np.clip((p-a) @ m/(m @ m), 0, 1); far = np.minimum(far, np.linalg.norm(p-a-t[..., None]*m, axis=-1))
    return far


def handless(q, view, hip):
    """Where a picture without arms knows better than the one it was drawn over. A hand held before the hips blurs where they end, and what the pictures did not agree on there was the hand."""
    if abs(view.turn[1][0]) < .7: return 1.
    y, x = np.mgrid[:q.give.shape[0], :q.give.shape[1]]*4.+1.5; o, d = view.line(q.off(np.c_[x.ravel(), y.ravel()])); p = o+((hip[0]-o[:, 0])/d[:, 0])[:, None]*d-hip
    return 1-(smooth(-34, -26, p[:, 2])*(1-smooth(20, 30, p[:, 2]))*(1-smooth(-3, 0, p[:, 1]))).reshape(q.give.shape).astype("f4")


def beyond(q, view, p):
    """How far points lie outside the outline of a picture, in centimetres. Nothing is known past its borders."""
    u = q.on(view(p)); at = [u[..., 1]-.5, u[..., 0]-.5]; far = map_coordinates(q.solid, at, order=1, mode="nearest")/np.exp(view.v[3])
    if q.give is not None: far = far-map_coordinates(q.give, [a/4-.375 for a in at], order=1, mode="nearest")
    if q.lost is not None: far = np.where(clear(p, q.lost) < 9, -99., far)
    return np.where(((u[..., 0] < 0) | (u[..., 0] > q.wide) | (u[..., 1] > min(q.tall, q.floor or 1e9))), -99., far)


def rounded(grid, d, i, far, some, pictures, views):
    """What a few outlines hold is a body with a flat for every picture and a corner between each two. A round one touches every
    outline once and stays inside the corners: how far follows from the angle between the two and from how thick it is there."""
    full = d.reshape(grid.n) < 0; deep = distance_transform_edt(full)*grid.h; slope = np.stack(np.gradient(gaussian_filter(np.where(full, deep, -distance_transform_edt(~full)*grid.h), 1.5), grid.h), -1); p = grid.at[i]; at = p.copy(); R = np.full(len(i), .1)
    for _ in range(24): c = ((at-grid.lo)/grid.h-.5).T; R = np.maximum(R, map_coordinates(deep, c, order=1, mode="nearest")); g = np.stack([map_coordinates(slope[..., j], c, order=1, mode="nearest") for j in range(3)], 1); at += .6*g/np.maximum(np.linalg.norm(g, axis=1, keepdims=True), .3)
    def out(k):
        q, view = pictures[k], views[k]; s = np.exp(view.v[3]); u = q.on(view(p)); at = [u[:, 1]-.5, u[:, 0]-.5]; e = .25*s; look = lambda a, b: map_coordinates(q.solid, [at[0]+b*e, at[1]+a*e], order=1, mode="nearest"); x, y = look(1, 0)-look(-1, 0), look(0, 1)-look(0, -1); much = np.abs(x)/np.maximum(np.hypot(x, y), 1e-6); o = np.zeros((1, 3)); right = np.array([(view(o+e_)-view(o))[0, 0] for e_ in np.eye(3)[:2]]); return np.arctan2(right[1]*np.sign(x), right[0]*np.sign(x)), much
    way, much = (np.stack(v) for v in zip(*POOL.map(out, some))); far = np.stack(far); flat = np.where(far > -90, far/np.maximum(much, .3), -99.); a = far.argmax(0); n = np.arange(len(i)); turn = lambda v: np.abs((v+np.pi) % (2*np.pi)-np.pi); gap = turn(way-way[a, n]); beside = np.where((gap > .2) & (gap < 1.75) & (much > .3), flat, -99.); b = beside.argmax(0); most = np.where(turn(way-way[b, n]) > .2, beside, -99.).max(0); A, B = flat[a, n], beside[b, n]; half = np.maximum(gap[b, n]/2, .05)
    lean = np.clip(half-np.arcsin(np.clip((A-B)/(2*R*np.sin(half)), 0, 1)), 0, None); inside = R*(1-np.cos(lean))*np.clip((A-most)/(.25*R), 0, 1)*np.where((B > -90) & (much[a, n] > .3), much[a, n], 0)      # where a third one is as near, a corner is what they all show
    again = np.where(np.arange(len(far))[:, None] == a, -99., far).max(0); return (.6*far[a, n]+.4*np.maximum(again, far[a, n]-.5)+inside).astype("f4")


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


def exact(pictures, views, grid, tell, near=None, limit=None, whole=None):
    """Pictures taken from just where their names say need no finding, and a guess would only lead away from it. Whether they were shows in
    their outlines: level cameras at those sides then hold a solid that fills every one of them. Those cameras, or None."""
    shell = (lambda F: F) if limit is None else (lambda F: np.maximum(F, limit)); views = {k: views[k] for k in pictures}
    if len({round(q.side/20) % 9 for q in pictures.values()}) < 3: return None        # from two sides anything fits
    for k, q in pictures.items(): q.solid = solid(q, views[k])
    if whole is not None: views = dict(zip(pictures, POOL.map(lambda k: slidden(pictures[k], views[k], whole, near), pictures)))
    cloud = grid.skin(shell(grid.held(pictures, views)))
    if len(cloud) < 100: return None
    def bare(k): own, there, use, _ = shadows(pictures[k], views[k], cloud, near or 0); return float((own & ~there & use).sum()/max(1, (own & use).sum()))
    miss = float(np.mean(list(POOL.map(bare, pictures)))); tell("exact", round(miss, 3))
    if miss > (.01 if near is None else .05): return None
    return dict(zip(pictures, POOL.map(lambda k: lean(pictures[k], views[k], cloud, None, near, loose=(.1, .1, 2, .004))[0], pictures)))


def headed(views, turn, move=(0, 0, 0)):
    """The same cameras, that much further round, with everything they see moved."""
    R = Rotation.from_euler("z", turn, degrees=True); return {k: shifted(View([*(Rotation.from_rotvec(v.v[:3])*R).as_rotvec(), *v.v[3:]], v.far, v.mid), 1., np.array(move, float)) for k, v in views.items()}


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
    far = {k: 6*TALL if k in whole else 6*(TALL-low) for k in pictures}
    def by_name(k):
        q = pictures[k]
        v = View([*seen_from(q.side), np.log(size[k]), 0, 0], far[k], [0, 0, TALL/2] if k in whole else high); own = q.mask > .5; top = v([[0, 0, TALL]])[0]; y, x = np.nonzero(own); m = (y > np.percentile(y, 25)) & (y < np.percentile(y, 75)) if k in whole else y < q.rows[0]+.6*(TALL-low)*size[k]; return View([*v.v[:4], float(np.median(x[m])), float(q.rows[0]-top[1])], v.far, v.mid)
    named = {k: by_name(k) for k in pictures}; wide = max(np.ptp(np.flatnonzero((q.mask > .5).any(0)))/size[k] for k, q in whole.items())*.62; coarse = Grid([-wide, -wide, -3], [wide, wide, TALL+6], 1.)
    true = exact(whole, named, coarse, tell) or {}; held = dict(true)
    if true and close:
        F = coarse.held(whole, true); up = coarse.skin(F); near = up[up[:, 2] > low]; g = Grid([*(near.min(0)[:2]-3), low-2], near.max(0)+4, .5); held.update(exact(close, named, g, tell, low+4, coarse.sample(F.reshape(coarse.n), g.at)-1.5-99*smooth(low+5, low+11, g.at[:, 2]), up) or {})
    # where no name does, the face says best where they were taken from
    def look(k):
        q = pictures[k]
        if abs(q.side) > 105: return None
        at = eyes.head_of(q.image); return None if at is None else eyes.face(q.image, *at)
    full = {k: m for k, m in zip(pictures, shared(look, list(pictures))) if m is not None}; marks = {k: m[MARKS] for k, m in full.items()}
    if len(marks) > 1:
        trust = {k: seen_marks(pictures[k], m) for k, m in marks.items()}; X, seen, err = faced(marks, trust, far, {k: pictures[k].side for k in marks if 62 <= abs(pictures[k].side) <= 105 and k not in held})
        off = [turned(side_now(seen[k])-pictures[k].side) for k in marks if k in held and abs(pictures[k].side) < 62 and err[k] < .35] or [0.]; turn = float(np.median(off))
        if np.abs(np.array(off)-turn).max() > 8: true, held = {}, {}; tell("not where the names say", np.round(off, 1)); X, seen, err = faced(marks, trust, far, {k: pictures[k].side for k in marks if 62 <= abs(pictures[k].side) <= 105})      # arms at the sides hide a wrong side from the outlines, not from the face
        if held:                                                                               # the sides are known, and the face says which way it looks itself
            held = headed(held, turn); X, seen, err = faced(marks, trust, far, {k: pictures[k].side+turn for k in marks if k in held}, firm=1e5); tell("looks", round(turn, 1))
        good = [k for k in marks if err[k] < .35 and abs(turned(side_now(seen[k])-pictures[k].side)) < 45]; tell("face", {k: (round(side_now(seen[k]), 1), round(err[k], 2)) for k in marks})
        if len(good) > 1:
            some = [k for k in good if k in whole] or [k for k in good]; s = float(np.exp(np.mean([seen[k].v[3]-np.log(size[k]) for k in some]))); drop = []
            for k in good:                                                                      # how high the face is, below the top of the outline
                v, q = seen[k], pictures[k]; drop.append((float(v(X)[:, 1].mean())-q.rows[0])/np.exp(v.v[3])*s)
            t = np.array([0, 0, TALL-float(np.median(drop))]); face = X*s+t; views.update({k: shifted(seen[k], s, t) for k in good}); sure = {k: (face, marks[k], trust[k]) for k in good}
            if any(k in held for k in good):                                                    # what the held cameras see of it says where it is
                u = np.zeros(4)
                for _ in range(8):
                    A, b = 1e-9*np.eye(4), np.zeros(4); P = X*s*(1+u[3])+t+u[:3]
                    for k in good:
                        if k in held: v = held[k]; z = np.exp(v.v[3]); J = v.slope(P)[0]/z; J = np.concatenate((J, np.einsum("nij,nj->ni", J, X*s)[..., None]), 2); e = (marks[k]-v(P))/z; w = trust[k]/(1+(np.hypot(*e.T)/.5)**2); A += np.einsum("n,nij,nik->jk", w, J, J); b += np.einsum("n,nij,ni->j", w, J, e)
                    u += np.linalg.solve(A, b)
                P = X*s*(1+u[3])+t+u[:3]; move = np.array([-u[0], -u[1], 0]); held = headed(held, 0, move); face = P+move; views.update(held); sure = {k: (face, marks[k], trust[k]) for k in good if k in held or not close or k in close}; tell("face at", u.round(3))
            for k in good:                                                                      # a face is too small to say how a whole body leans
                if k in whole and k not in held: v = View([*seen_from(side_now(views[k])), *views[k].v[3:]], 6*TALL, [0, 0, TALL/2]); views[k] = View([*v.v[:4], *(v.v[4:]+np.average(marks[k]-v(face), axis=0, weights=trust[k]))], v.far, v.mid)
    views.update(held)
    for k in pictures: views.setdefault(k, named[k])
    joints = stood(whole, views, sure, tell); views.update(held); learn = lambda grid, some: dict(zip(some, POOL.map(lambda k: grid.known(k, some[k], views[k]), some)))
    def follow(some, grid, limit=None):                                 # nothing to move, only what the pictures have in common
        for k, q in some.items(): q.solid = solid(q, views[k])
        err, _, tracks = settled(some, dict(views), sure, grid, learn(grid, some), tell, limit, rounds=1); return err, learn(grid, some), tracks
    if true: off = {}; err, known, tracks = follow(whole, coarse)
    else:
        if joints: bent(whole, views, joints)
        off, known = fitted(whole, views, sure, coarse, tell, laid=joints is not None); known = eased(whole, views, sure, coarse, known, wide=30., tall=16.); err, known, tracks = settled(whole, views, sure, coarse, known, tell); known = eased(whole, views, sure, coarse, known, wide=30., tall=16.)
    known = covered(whole, views, coarse, known, None, 7, tell=tell); body = coarse.both(list(known.values())); out = dict(joints=joints, views=views, off=err, face=face, marks={k: full[k] for k in sure}, body=(coarse, body), top=None, tracks=tracks)
    if close:
        cloud = coarse.skin(body); base = low if joints is None else max(low, joints["neck_1_joint"][2]-10); up = cloud[cloud[:, 2] > low]; fine = Grid([*(up.min(0)[:2]-3), low-2], up.max(0)+4, .5); limit = coarse.sample(body.reshape(coarse.n), fine.at)-1.5-99*smooth(base+5, base+11, fine.at[:, 2]);
        if all(k in held for k in close): more, known, others = follow(close, fine, limit)
        else: known = placed(close, views, sure, fine, cloud, tell, low+4); known = eased(close, views, sure, fine, known, low+4, limit); more, known, others = settled(close, views, sure, fine, known, tell, limit); known = eased(close, views, sure, fine, known, low+4, limit)
        tracks += others
        # all of them hold one body between them, and the close ones the head in more detail
        every = covered(pictures, views, coarse, learn(coarse, pictures), None, {k: base+4 if k in close else 7 for k in pictures}, tell=tell); body = coarse.both(list(every.values())); out["body"] = coarse, body
        limit = coarse.sample(body.reshape(coarse.n), fine.at)-1.5-99*smooth(base+5, base+11, fine.at[:, 2]); known = covered(close, views, fine, learn(fine, close), limit, base+4, tell=tell); known = jaw(close, views, fine, known, face, joints, tell); err.update(more); out.update(top=(fine, fine.both(list(known.values()))), low=base)
    for k, o in twins.items():                                         # one without its arms was drawn over another: same camera, and it says nothing of the arms
        q, n = every_[k], pictures[o]; views[k], q.shift, q.give, q.floor = views[o], n.shift, n.give, n.floor; q.solid = solid(q, views[k])
        if joints and q.give is not None: q.give = q.give*handless(q, views[k], np.array(joints["root"], float))
        if joints: q.lost = [np.array([*(a := [np.array(joints[f"{s}_{j}_joint"], float) for j in ("shoulder_1", "forearm", "hand")]), a[2]+20*(a[2]-a[1])/np.linalg.norm(a[2]-a[1])]) for s in ("left", "right") if all(f"{s}_{j}_joint" in joints for j in ("shoulder_1", "forearm", "hand"))]
    out["twins"] = twins; return out


# ---- the solid -------------------------------------------------------------------------------------
JOINTS = {"left_shoulder_1_joint": ("left_arm", 0), "left_forearm_joint": ("left_arm", 1), "left_hand_joint": ("left_arm", 2), "right_shoulder_1_joint": ("right_arm", 0), "right_forearm_joint": ("right_arm", 1), "right_hand_joint": ("right_arm", 2),
          "left_upLeg_joint": ("left_leg", 0), "left_leg_joint": ("left_leg", 1), "left_foot_joint": ("left_leg", 2), "right_upLeg_joint": ("right_leg", 0), "right_leg_joint": ("right_leg", 1), "right_foot_joint": ("right_leg", 2), "neck_1_joint": ("neck", 0)}
LIT = 1.6       # the brightest a picture is shown, against what it is itself, coreWornLit in Core.metal
SEEN = np.dtype([("at", "<u2", 2), ("see", "u1"), ("face", "u1"), ("own", "i1", 4)])        # CoreSeen in Core.metal
STEPS = 12                                     # coreWornSteps


def raised(q, cloud, far, mid, tell=lambda *a: None):
    """Where a picture from above was taken from. The figure is known by then, so its outline has only one place to lie."""
    own = q.mask > .5; step = max(1, round(max(own.shape)/180)); small = own[step//2::step, step//2::step]; best = None; thin = cloud[::max(1, len(cloud)//60000)]
    def shadow(v):
        c = np.floor(v(thin)/step).astype(int); ok = ((c >= 0) & (c < small.shape[::-1])).all(1); g = np.zeros(small.shape, bool); g[c[ok, 1], c[ok, 0]] = True; return binary_fill_holes(binary_closing(np.pad(g, 3, mode="edge"), iterations=2))[3:-3, 3:-3]
    def off(v): g = shadow(v); return float(((g & ~small)*.6+(small & ~g)).sum()/small.sum())      # the solid may hold more than there is
    def moved(v, d): return View([*seen_from(q.side+d[0], d[1], d[2]), *(v.v[3:]+d[3:])], far, mid)
    y, x = np.nonzero(own); wide = np.ptp(np.percentile(x, (1, 99))); starts = []
    for tip in (q.tip,) if q.tip > 80 else (30., 40., 50., 60.):
        for size in np.geomspace(max(own.shape)/60, max(own.shape)/16, 12): v = View([*seen_from(q.side, tip), np.log(size), 0, 0], far, mid); u = v(thin); a = max(0, y.min()-step); starts += [(tip, View([*v.v[:4], np.median(x)-np.median(u[:, 0])+s*size, a-np.percentile(u[:, 1], .5)+h*size], far, mid)) for s in (-2, 0, 2) for h in (0, 3)]
    score = list(POOL.map(lambda s: off(s[1]), starts))
    def fine(i):
        tip, v = starts[i]; d = np.array([0, tip, 0, 0, 0, 0.]); e = score[i]; size = np.exp(v.v[3])
        for k in (1., .5, .25, .12, .06):
            for _ in range(4):
                was = e
                for a, s in enumerate((6, 8, 3, .12, 1.6*size, 1.6*size)):
                    for way in (1, -1):
                        n = d.copy(); n[a] += way*s*k; m = off(moved(v, n))
                        if abs(n[0]) < 12 and abs(n[2]) < 6 and m < e-1e-5: d, e = n, m; break
                if e == was: break
        return e, moved(v, d), d
    e, v, d = min(POOL.map(fine, np.argsort(score)[:8]), key=lambda a: a[0]); tell("from above", round(q.side+d[0], 1), "tip", round(d[1], 1), "roll", round(d[2], 1), "size", round(float(np.exp(v.v[3])), 2), "off", round(e, 3)); return v


def over_view(q):
    """The camera of a view Ashen made itself."""
    c = q.over; return View([*seen_from(c["side"], c["tip"]), np.log(c["size"]*q.wide), q.wide/2, q.tall/2], c["far"], c["at"])


def asked(p, over):
    """Which places a view was drawn over for: a band of heights, and of its width if it says so."""
    low, high = over["band"]; out = smooth(low-1.5, low+1.5, p[:, 2])*(1-smooth(high-1.5, high+1.5, p[:, 2])); wide = over.get("wide")
    if wide: a = np.radians(-over["side"]); out = out*(1-smooth(wide-.5, wide+.5, np.abs((p[:, :2]-over["at"][:2]) @ [np.cos(a), np.sin(a)])))
    return out


def halfway(va, vb, point):
    """A camera between two, for the same place."""
    a, b = (Rotation.from_rotvec(v.v[:3]) for v in (va, vb)); turn = (Rotation.from_rotvec(.5*(b*a.inv()).as_rotvec())*a).as_rotvec(); new = View([*turn, *va.v[3:]], va.far, va.mid); return View([*new.v[:4], *(new.v[4:]+(va(point)-new(point))[0])], va.far, va.mid)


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


class Sleeve:
    """An arm as a whole thing, closed at its top and turning in the shoulder. Below the armpit it is what the pictures
    hold; above it, where outlines fill the wedge between an arm and the ribs, it goes on as thick as it was and keeps its outer line."""

    def __init__(self, solid, limb, mid):
        self.name, a, b = limb.name, limb.joints[0], limb.joints[1]; self.side = np.sign(b[0]-mid) or 1; self.at, self.long = a, np.linalg.norm(b-a); self.way = (b-a)/self.long; self.deep = np.cross(self.way, [0, 0, 1.]); self.deep /= np.linalg.norm(self.deep); self.deep *= np.sign(self.deep[1]) or 1; self.out = np.cross(self.deep, self.way); self.out *= np.sign(self.out[0]*self.side) or 1
        t = np.arange(-.16, .95, .02); s = np.arange(0, 14, .1); line = a+t[:, None]*self.long*self.way
        def reach(o, d): q = (o[:, None]+s[:, None]*d).reshape(-1, 3); gone = solid(q).reshape(len(o), len(s)) > 0; return np.where(gone.any(1), s[gone.argmax(1)], 99.)
        far, near = reach(line, self.out), reach(line, -self.out); free = (near < 9) & (far < 9) & (t > .15); self.free = t[np.flatnonzero(free)[0]] if free.any() else .6
        i = (t >= self.free+.02) & (t <= self.free+.22) & free; i = i if i.any() else np.abs(t-self.free) < .1; wide = np.median((far+near)[i])/2 if free.any() else limb.radii[1]*1.1; mid_ = line+((far-near)/2)[:, None]*self.out; back, front = reach(mid_, self.deep), reach(mid_, -self.deep); thick = np.median((back+front)[i])/2; thick = thick if thick < 9 else wide; shift = np.median(((back-front)/2)[i]) if thick < 9 else 0
        grow = 1+.16*smooth(self.free, 0, t); self.t = t; self.a = wide*grow; self.b = np.maximum(thick, .9*wide)*(1+.2*smooth(self.free, 0, t)); self.b += (np.minimum(self.b, 1.1*self.a)-self.b)*smooth(0, .55, t);      # outlines leave it deep. It narrows to the round arm it goes on as
        far = np.where(far > 9, np.nan, far); far = np.interp(t, t[np.isfinite(far) & (t >= 0)], far[np.isfinite(far) & (t >= 0)]); self.c = gaussian_filter(far, 1.5)-self.a; self.e = shift*smooth(-.1, self.free, t)
        self.limb = limb; e = limb.joints[2]-b; self.fore = np.linalg.norm(e); e = e/self.fore; o = self.out-(self.out @ e)*e; o /= np.linalg.norm(o); u = np.arange(0, 1.02, .05); line = b+u[:, None]*self.fore*e; far, near = reach(line, o), reach(line, -o); ok = (far < 9) & (near < 9); self.low = b, e, o, u, np.interp(u, u[ok], ((far-near)/2)[ok]) if ok.any() else 0*u
        y = np.arange(-9, 9.1, .5); turn = np.radians(np.arange(0, 91, 15)); lean = np.sin(turn)[:, None]*-self.way+np.cos(turn)[:, None]*self.out; high = np.array([reach(a+y[:, None]*self.deep, d) for d in lean]); high[high > 9] = 0; self.high = y, gaussian_filter(high.min(0), 1)

    def across(self, p):
        """How far out from the middle of the arm a point is, and which way that is: from the shoulder to the elbow, and on to the hand."""
        t = (p-self.at) @ self.way/self.long; x = (p-self.at) @ self.out-np.interp(t, self.t, self.c); b, e, o, u, c = self.low; s = (p-b) @ e/self.fore; y = (p-b) @ o-np.interp(s, u, c); w = smooth(-.08, .08, (p-b) @ (self.way+e)/self.long); return x*(1-w)+y*w, self.out*(1-w)[:, None]+o*w[:, None]

    def back(self, p):
        """How far behind the middle of the arm a point is."""
        return (p-self.at) @ self.deep-np.interp((p-self.at) @ self.way/self.long, self.t, self.e)

    def round(self, p):
        """Where round the arm a point lies in degrees, 0 on its outside, and how far round a picture from the front or from behind still shows it: up to where it meets the ribs, and below the armpit nearly all of it."""
        t = (p-self.at) @ self.way/self.long; return np.degrees(np.arctan2(self.back(p), self.across(p)[0])), 88+37*smooth(self.free-.12, self.free+.08, t)

    def place(self, p):
        v = np.asarray(p)-self.at; t = v @ self.way/self.long; f = lambda a: np.interp(t, self.t, a); return t, (v @ self.out-f(self.c))/f(self.a), (v @ self.deep-f(self.e))/f(self.b), f(self.a)

    def __call__(self, p, solid):
        """The arm: less than nothing inside."""
        t, x, y, a = self.place(p); up = np.minimum(t+.02, 0)*self.long/a; tube = (np.sqrt(x*x+y*y+up*up)-1)*np.minimum(a, 6.); tube = np.maximum(tube, solid-.9*smooth(.1, .3, t)+.5*(1-smooth(0, .1, t))); real = np.maximum(solid, (np.hypot(x, y)-1.3)*a); w = smooth(self.free+.03, self.free+.17, t)
        v = np.asarray(p)-self.at; o = v @ self.out; top = np.interp(v @ self.deep, *self.high); full = np.max(self.a-self.c); in_ = (-o-top-np.maximum(t, 0)*max(full-2, 1)/self.free)*.9; fall = np.arccos(np.clip(-self.way[2], -1, 1))+.1; in_ = np.maximum(in_, np.where(t < 0, -(v @ self.way)*np.cos(fall)-np.minimum(o, 0)*np.sin(fall)-top+.35*smooth(0, -.05, t), -99)); k = np.clip(.5+(tube-in_)/4, 0, 1); tube = np.where((o < 1) & (t < self.free+.1), tube*k+in_*(1-k)+2*k*(1-k), tube)      # on its inner side it runs up to the joint aslant: raised, it goes over into the ribs, and hanging, no part of it stands above the shoulder
        far = np.maximum(solid, self.limb.near(p)[0]-6); return np.where(t > 1.1, far, tube+w*(real-tube)), t, np.hypot(x, y), a


class Solid:
    """What the outlines hold, fine at the top where the close pictures are, coarse below."""

    def __init__(self, found, pictures):
        views, (coarse, body) = found["views"], found["body"]; self.low = found.get("low"); whole = [k for k in pictures if not pictures[k].close]; close = [k for k in pictures if pictures[k].close]; cloud = coarse.skin(body)
        self.body = self.close_to(Grid(cloud.min(0)-2, cloud.max(0)+2, .6), lambda p: coarse.sample(body.reshape(coarse.n), p), 3., list(pictures), pictures, views, .8, person=found["face"] is not None); self.top = None
        if close:
            fine, F = found["top"]; up = fine.skin(F); limit = lambda p: self.body[0].sample(self.body[1], p)-1.-99*smooth(self.low+5, self.low+11, p[:, 2])
            some = {k: turned(side_now(views[k])) for k in close}; hold = {min(some, key=lambda k: abs(turned(some[k]-a))) for a in (0, 90, 180, -90)}; own = {k: pictures[k].give for k in close}      # the four it wears most keep their outlines to the letter, the others trim what lies between
            for k in hold: pictures[k].give = None
            for k in close:                                                # from the front and the back loose strands beside the jaw are hair, not a wider face
                if abs(turned(side_now(views[k]))) < 25 or abs(turned(side_now(views[k]))) > 155: pictures[k].solid = np.maximum(pictures[k].solid, solid(pictures[k], views[k], 1.1))
            self.top = self.close_to(Grid([*(up.min(0)[:2]-1.5), self.low-1], up.max(0)+1.5, .2), lambda p: fine.sample(F.reshape(fine.n), p), 1.8, close, pictures, views, 1.3, limit, {k: .3 for k in close if k not in hold}, person=found["face"] is not None)
            for k in close: pictures[k].give = own[k]
            for grid, F in (self.body, self.top):                          # where the close pictures take over from the whole ones the two leave a ridge right round
                z = grid.lo[2]+np.arange(grid.n[2])*grid.h; w = smooth(self.low-3, self.low, z)*(1-smooth(self.low+7, self.low+10, z)); n = max(1, round(3/grid.h)); i = np.arange(len(z)); F += w*np.maximum(.5*(F[..., np.maximum(i-n, 0)]+F[..., np.minimum(i+n, len(z)-1)])-.05-F, 0)

    @staticmethod
    def close_to(grid, near, reach, some, pictures, views, soft, limit=None, slack={}, person=False):
        d = near(grid.at); i = np.flatnonzero(np.abs(d) < reach); far = list(POOL.map(lambda k: beyond(pictures[k], views[k], grid.at[i]).astype("f4")-slack.get(k, 0), some)); F = np.clip(d, -reach, reach).astype("f4"); F[i] = Grid.both(far)
        way = np.sort([side_now(views[k]) % 180 for k in some]); gap = np.diff(np.r_[way, way[0]+180]).max() if len(way) else 180
        # a body is round between two outlines, a box is not, and further apart nobody can tell
        if person and 34 < gap < 52: F[i] = rounded(grid, d, i, far, some, pictures, views)
        if limit is not None: F[i] = np.maximum(F[i], limit(grid.at[i]))
        return grid, gaussian_filter(F.reshape(grid.n), soft)

    hands, face, near = (), None, None
    sleeves, trunk, bare = (), None, False
    sheet = legs = trail = None

    def undressed(self):
        """The same without its arms, as a picture drawn without them has it."""
        out = copy(self); out.bare = True; return out

    def like(self, p, n, f, piece):
        """Where on the solid the cloth is that a place no picture sees is made of: the inside of a sleeve goes on from its front and its back, and is never a second outside."""
        inside = np.zeros(len(p), int)
        for i, a in enumerate(self.sleeves): m = piece == 5; m = np.flatnonzero(m & ((p[:, 0]-self.trunk[0])*a.side > 0)); inside[m] = np.where(np.abs(a.round(p[m])[0]) > a.round(p[m])[1], i+1, 0)
        m = (inside[f] == inside[f][:, :1]).all(1) & (inside[f[:, 0]] != 0); cut = np.unique(f[m]); both = np.isin(cut, np.unique(f[~m])); twice = cut[both]; name = np.arange(len(p)); name[twice] = len(p)+np.arange(len(twice)); f = np.where(m[:, None], name[f], f); which = np.zeros(len(p), int); which[cut[~both]] = inside[cut[~both]]; which = np.r_[which, inside[twice]]; p, n, piece = (np.concatenate((v, v[twice])) for v in (p, n, piece)); P, N = p.copy(), n.copy()
        for i, a in enumerate(self.sleeves):
            m = np.flatnonzero(which == i+1); q = np.abs(turn := a.round(p[m])[0]); edge = a.round(p[m])[1]; to = np.sign(turn)*(edge-(q-edge)*np.minimum(1, (edge-52)/(180-edge))); way = a.across(p[m])[1]; way /= np.linalg.norm(way, axis=1, keepdims=True); x, y = a.across(p[m])[0], a.back(p[m]); far = np.hypot(x, y)
            to = np.radians(to); d = np.cos(to)[:, None]*way+np.sin(to)[:, None]*a.deep; P[m] = p[m]-x[:, None]*way-y[:, None]*a.deep+far[:, None]*d; by = to-np.radians(turn); u, v = (n[m]*way).sum(1), n[m] @ a.deep; N[m] = n[m]+(np.cos(by)*u-np.sin(by)*v-u)[:, None]*way+(np.sin(by)*u+np.cos(by)*v-v)[:, None]*a.deep; N[m] /= np.maximum(np.linalg.norm(N[m], axis=1, keepdims=True), 1e-6)
            for _ in range(6): P[m] -= np.clip(self.told(P[m])[1], -1.5, 1.5)[:, None]*d
        return p, n, f, piece, P, N

    def sleeved(self, limbs):
        """Make the arms and the trunk two closed things that lie inside each other at the shoulder, the trunk as wide above the armpit as it is just below."""
        mid = np.mean([l.joints[0][0] for l in limbs if "arm" in l.name]); some = [Sleeve(self, l, mid) for l in limbs if "arm" in l.name]; walls = []; s = np.arange(0, 30, .1)
        for a in some:
            pit = a.at[2]+a.way[2]*a.long*a.free; z = np.arange(pit-10, a.at[2]+12, .5); y = np.arange(a.at[1]-22, a.at[1]+22, .25); x = np.abs(a.at[0]-mid); inside = lambda q: self(q.reshape(-1, 3)).reshape(q.shape[:-1]) < 0
            low = z < pit-5; q = np.stack(np.broadcast_arrays(mid+a.side*s[None, None], np.array([-3., 0, 3])[None, :, None]+a.at[1]-1, z[low][:, None, None]), -1); on = inside(q); X = gaussian_filter(np.minimum(np.max(np.where((~on).any(2), s[(~on).argmax(2)], 30), 1), x+3), 2, mode="nearest"); X = np.interp(z, z[low], X)
            q = np.stack(np.broadcast_arrays(mid+a.side*.62*x, y[None], z[:, None]), -1); on = inside(q); ok = on.any(1); lo, hi = np.where(ok, y[on.argmax(1)], np.nan), np.where(ok, y[len(y)-1-on[:, ::-1].argmax(1)], np.nan); lo, hi = (np.interp(z, z[ok], v[ok]) for v in (lo, hi)); walls.append((a.side, z, X+(x+1.2-X)*smooth(pit-3, a.at[2]-1, z), gaussian_filter(lo, 2), gaussian_filter(hi, 2), pit))
        self.trunk = mid, walls; self.sleeves = some

    def ribs(self, p):
        """How far a point lies outside the side of the trunk: round from the chest to the back, with nothing of the arm."""
        mid, walls = self.trunk; out = np.full(len(p), -9., "f4")
        for side, z, X, lo, hi, pit in walls:
            v = (p[:, 0]-mid)*side; X, lo, hi = (np.interp(p[:, 2], z, k) for k in (X, lo, hi)); b = np.maximum((hi-lo)/2, 2)*1.03; u = smooth(pit-7, pit+2, p[:, 2]); r = (.62+.3*u)*b; x = np.maximum(v-(X-r), 0)/r; y = np.abs(p[:, 1]-(lo+hi)/2)/b; g = 2.8-.6*u; e = ((x**g+y**g)**(1/g)-1)*r; m = (v > X-r) & (p[:, 2] > pit-9); out = np.where(m, np.maximum(out, e-1.5*(1-smooth(pit-9, pit-6, p[:, 2]))), out)
        return out

    def told(self, p, all_=True):
        """The trunk and the arms at some places."""
        whole = self.held(p, all_); arm, trunk = np.full(len(p), 9., "f4"), whole.astype("f4"); far = np.abs(p[:, 0]-self.trunk[0]); i = np.flatnonzero((far > 3) & (whole < 9)); trunk[i] = np.maximum(trunk[i], self.ribs(p[i]))
        for a in self.sleeves:
            i = np.flatnonzero((far > 3) & ((p[:, 0]-self.trunk[0])*a.side > 0) & (p[:, 2] < a.at[2]+12)); i = i[a.limb.near(p[i])[0] < 9]; d, t, r, wide = a(p[i], whole[i]); arm[i] = np.minimum(np.maximum(d, 0*d-99), 9.); trunk[i] = np.where(t > a.free-.03, np.maximum(trunk[i], (1.5-r)*wide), trunk[i]); j = i[t > 1.02]; trunk[j] = np.maximum(trunk[j], 6-a.limb.near(p[j])[0])      # past the elbow, which may be bent, what is near the arm is the arm
        return trunk.astype("f4"), arm.astype("f4")

    def __call__(self, p, all_=True):
        p = np.asarray(p); return self.held(p, all_) if not self.sleeves else self.told(p, all_)[0] if self.bare else np.minimum(*self.told(p, all_))

    def held(self, p, all_=True):
        """What the outlines of all the pictures hold between them."""
        out = self.body[0].sample(self.body[1], p)
        if self.top is not None: w = smooth(self.low+4, self.low+9, p[:, 2]); i = np.flatnonzero(w > 0); out[i] += w[i]*(self.top[0].sample(self.top[1], p[i])-out[i])
        if self.near is not None: grid, F = self.near; w = smooth(0, .8, np.minimum(p-grid.lo, grid.lo+grid.n*grid.h-p).min(1)); i = np.flatnonzero(w > 0); out[i] += w[i]*(grid.sample(F, p[i])-out[i])
        for hand in self.hands:
            w = hand.held(p); i = np.flatnonzero(w > 0)
            if len(i): out[i] += w[i]*(hand(p[i])-out[i])
        if all_ and self.sheet is not None:
            i = np.flatnonzero((p[:, 2] < self.hip+2) & (out < 3)); q = p[i]
            if len(i): wall = np.maximum(self.body[0].sample(self.between[1], q), q[:, 2]-self.hip-1); out = out.copy(); out[i] = np.minimum(np.maximum(self.parted(q, out[i]), -wall), self.hung(q))
        if self.trail is not None: tail, cut = self.trails(p); out = np.maximum(out, -cut); out = np.minimum(out, tail) if all_ else out
        return out

    def sink(self, home, out, much):
        """Press the surface in, or raise it, where the pictures put what they show deeper or higher than the outlines alone."""
        tree = cKDTree(home)
        for grid, F in [self.body, *([self.top] if self.top else [])]:
            i = np.flatnonzero(np.abs(F.ravel()) < 2.5); d, j = tree.query(grid.at[i], 24, distance_upper_bound=4., workers=-1); ok = np.isfinite(d); j = np.where(ok, j, 0); w = np.where(ok, much[j]*np.exp(-(d/1.1)**2), 0); s = (w*out[j]).sum(1)/(w.sum(1)+.6); add = np.zeros(F.size, "f4"); add[i] = s; F -= gaussian_filter(add.reshape(F.shape), .6/grid.h)*(np.abs(F) < 2.5)

    def combed(self, chin, face=None):
        """The outlines of many pictures never quite agree on a head of hair, and what each takes off leaves a dent. Hair lies in one sweep."""
        grid, F = self.top; i = np.flatnonzero((np.abs(F.ravel()) < 2.5) & (grid.at[:, 2] > chin)); p = grid.at[i]; w = np.zeros(F.size, "f4"); w[i] = smooth(chin, chin+3, p[:, 2])*(1 if face is None else smooth(7, 10, cKDTree(face).query(p)[0])); w = gaussian_filter(w.reshape(F.shape), .4/grid.h); F += w*np.clip(gaussian_filter(F, .9/grid.h)-.12-F, -.12, .6)      # but a gap between two buns stays one

    def carve(self, pictures, views, chin, face=None, slack=.5):
        """What only a picture from above can tell: that there is nothing between two buns, or behind a crown. Level pictures have the outline itself, so they keep a little more than it draws."""
        for grid, F in [self.body, *([self.top] if self.top else [])] if pictures else ():
            i = np.flatnonzero((np.abs(F.ravel()) < 6) & (grid.at[:, 2] > chin)); p = grid.at[i]
            if not len(i): continue
            much = smooth(chin, chin+4, p[:, 2])*(1 if face is None else smooth(4, 7, cKDTree(face).query(p)[0])); cut = np.max(list(POOL.map(lambda k: np.clip(beyond(pictures[k], views[k], p), -3, 3), pictures)), 0)-slack; add = np.zeros(F.size, "f4"); add[i] = much*np.clip(cut-F.ravel()[i], 0, 6)*(cut > -.3); F += gaussian_filter(add.reshape(F.shape), .3/grid.h)

    def trim(self, pictures, views, chin):
        """No jaw and no neck stands further out than the head pictures draw it. What two of them leave outside their outlines goes."""
        close = [k for k in pictures if pictures[k].close]
        if len(close) < 3: return
        def bare(k): s = np.exp(views[k].v[3]); m = pictures[k].mask > .5; m = distance_transform_edt(np.pad(m, 1, mode="edge"))[1:-1, 1:-1] > .75*s; m = distance_transform_edt(~m) < .75*s; return gaussian_filter(np.where(m, -distance_transform_edt(m), distance_transform_edt(~m)), .1*s)/s      # its outline without the loose hair
        lines = dict(zip(close, POOL.map(bare, close)))
        for grid, F in [self.body, *([self.top] if self.top else []), *([self.near] if self.near is not None else [])]:
            i = np.flatnonzero((np.abs(F.ravel()) < 3) & (grid.at[:, 2] > chin-6) & (grid.at[:, 2] < chin+10)); p = grid.at[i]
            if not len(i): continue
            def past(k): q, v = pictures[k], views[k]; u = q.on(v(p)); ok = ((u > 2) & (u < [q.wide-3, q.tall-3])).all(1) & (u[:, 1] < (q.floor or 1e9)-3); return np.where(ok, map_coordinates(lines[k], [u[:, 1]-.5, u[:, 0]-.5], order=1, mode="nearest"), -9)
            far = np.stack(list(POOL.map(past, close))); ahead = [i for i, k in enumerate(close) if abs(turned(side_now(views[k]))) < 12]; far, own = np.sort(far, 0)[-2], far[ahead].max(0) if ahead else None      # how wide a jaw is only the front tells
            if own is not None: jaw = smooth(chin-3.5, chin-1.5, p[:, 2])*(1-smooth(chin+2.8, chin+4.3, p[:, 2])); far = np.where(own > far, far+jaw*(np.maximum(own, -.29)-far), far)
            w = smooth(chin-6, chin-3.5, p[:, 2])*(1-smooth(chin+6.5, chin+10, p[:, 2])); f = F.ravel()[i]; add = np.zeros(F.size, "f4"); add[i] = w*np.clip(far-.1-f, 0, 2.)*(far > -.3); add = add.reshape(F.shape); F += gaussian_filter(add, .35/grid.h)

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
        if apart: self.arms = []; self.sleeved(limbs)      # held out, the wedge between arm and ribs is only what outlines cannot tell from cloth. Lifted along it would swell the back and tear
        else: self.between[2] = side(own == 1)
        # between an arm and the side it hangs beside no picture sees. What is thin there is neither of them
        ball = lambda n: np.linalg.norm(np.stack(np.meshgrid(*[np.arange(-n, n+1)]*3, indexing="ij")), axis=0) <= n+.3
        def cells_(m): out = np.zeros(full.shape, bool); out[full] = m; return out
        A, B = cells_(own == 1), cells_(own != 1); by = lambda M: distance_transform_edt(~M)[full]*h < 5.5; thin = lambda M, cm: ~binary_opening(M, ball(max(1, round(cm/h))))[full]; gone = (own != 1) & by(A) & thin(B, 2.6) & (q[:, 2] > np.mean([l.joints[0][2] for l in legs])+4) | (own == 1) & by(B) & thin(A, 1.6) & (along < 1.8); gone &= cKDTree(self.shoulders).query(q)[0] > .06*TALL; self.gone = side(gone) if gone.any() and not apart else None
        self.hip = np.mean([l.joints[0][2] for l in legs])-3; low = (q[:, 2] < self.hip) & (q[:, 2] > .1*TALL) & (own != 1)
        def cells(m): out = np.zeros(full.shape, bool); out[full] = m & low; return out
        m = binary_opening(cells(leg > 1.2), iterations=max(1, round(.9/h))) | cells(leg > 2.8); name, n = label(m); size = np.bincount(name.ravel())[1:] if n else np.zeros(0); m = np.isin(name, [k+1 for k in range(n) if size[k] > .01*low.sum()])
        if m.sum() < .06*low.sum(): return
        v = q[m[full]]; A, B = (np.stack([np.interp(-v[:, 2], -l.joints[:, 2], l.joints[:, i]) for i in (0, 1)], 1) for l in legs); t = ((v[:, :2]-A)*(B-A)).sum(1)/((B-A)**2).sum(1)
        if (((t < 0) | (t > 1)) & (np.min([l.near(v)[0] for l in legs], 0) > 4)).mean() < .05: return      # cloth that hangs stands away from the legs on their outer sides too. What is only between them is what no picture sees
        z = np.array([m[..., k].sum() for k in range(m.shape[2])]); m[..., :np.flatnonzero(z > .3*np.median(z[z > 0]))[0]] = False      # a hem, and no tail where no picture could see between the legs
        hem = grid.at[where[m[full]], 2].min(); self.between[1] = side((nearest(leg < .8, m[full]) == 1) & low & (q[:, 2] > hem-1), 2.2 if apart else .8)

    def trailed(self, limbs, pictures, views, tell=lambda *_: None):
        """Hair that hangs free behind the neck, a ponytail or a braid. Where there is air before it, it is a thing of its own, and further down, where it touches the back, its colour tells it from what it lies on."""
        head = next((l for l in limbs if l.name == "head"), None)
        if head is None or self.top is None: return
        x0, y0, neck = head.joints[0]; crown = head.joints[-1][2]+6; grid = Grid((x0-20, y0-16, neck-34), (x0+20, y0+36, crown), .4); shape = tuple(grid.n); full = np.concatenate([self(grid.at[i:i+400000]) for i in range(0, len(grid.at), 400000)]).reshape(shape) < 0; X, Y, Z = (grid.lo[j]+(np.arange(grid.n[j])+.5)*grid.h for j in range(3)); free = {}
        for k in range(len(Z)-1, 0, -1):
            if Z[k] < neck+1: break
            name, n = label(full[..., k])
            if n < 2: continue
            many = np.bincount(name.ravel())[1:]*grid.h**2; mid = np.array([[X[np.nonzero(name == i+1)[0]].mean(), Y[np.nonzero(name == i+1)[1]].mean()] for i in range(n)]); main = np.argmin(np.hypot(*(mid-[x0, y0]).T)-.02*many); some = [i for i in range(n) if i != main and many[i] > 4 and mid[i][1] > Y[np.nonzero(name == main+1)[1]].max()]
            if some: i = max(some, key=lambda i: many[i]); free[k] = name == i+1, name == main+1
        ks = sorted(free); runs = np.split(ks, np.flatnonzero(np.diff(ks) > 1)+1) if ks else []; run = max(runs, key=len, default=[])
        if len(run)*grid.h < 5: return
        low, top = run[0], run[-1]; tail = np.zeros(shape, bool); last = lambda m: np.where(m.any(1), Y[len(Y)-1-m[:, ::-1].argmax(1)], np.nan)
        for k in run: tail[..., k] = free[k][0];
        wall = np.full(len(Z), 99.)
        for k in run: a, b = np.nanmax(last(free[k][1])), Y[np.flatnonzero(free[k][0].any(0))[0]]; wall[k] = max(b-.6, (a+b)/2)
        # below, the back goes on evenly from where the air ends to where the hair ends
        half = run[len(run)//2]; at = np.flatnonzero(np.median([free[k][0].any(1) for k in run[len(run)//2:]], 0) > .5); near = slice(max(at[0]-4, 0), at[-1]+5); deep = np.nanmax(last(free[low][1])[near]); ends = np.array([np.nanmax(np.r_[last(full[..., k])[near], -99]) for k in range(low)]); foot = next((k for k in range(low-1, 14, -1) if ends[k] < deep+5 and ends[k-10] > ends[k]-1.2 and ends[k] > -90), None)
        if foot is None: foot = 14
        for k in range(low-1, foot, -1): wall[k] = deep+(min(ends[foot], deep+5)-deep)*(low-k)/(low-foot)+.3; tail[..., k] = full[..., k] & (Y[None] > wall[k])
        k = np.arange(len(Z)); wall[k > top] = wall[top]+2.5*(k[k > top]-top)*grid.h; wall[k <= foot] = wall[foot+1]+1.2*(foot-k[k <= foot])*grid.h; wall[low-4:low+4] = np.minimum(wall[low-4:low+4], gaussian_filter(wall[low-9:low+9], 2.)[5:13]) if low > 9 else wall[low-4:low+4]; wall = np.minimum(gaussian_filter(np.minimum(wall, 60), 1.), wall+.3)
        # its colour, from every picture that sees it before the back
        q = grid.at.reshape(*shape, 3); hair = q[tail & (np.arange(len(Z)) >= half)]; wide = np.ptp(X[at]); mid = X[at].mean(); under = q[tail & (np.arange(len(Z)) < half)]; keep = np.ones(len(under), bool)
        beside = q[full & ~tail & (np.arange(len(Z)) < low+8) & (Y[None, :, None] > y0)]; beside = beside[(np.abs(beside[:, 0]-mid) > .75*wide) & (np.abs(beside[:, 0]-mid) < wide+9)]; rng = np.random.default_rng(0); used = 0
        for k, view in views.items():
            o = pictures[k]
            if abs(side_now(view)) < 125 or len(beside) < 50 or not len(under): continue
            size = np.exp(view.v[3]); see = lambda p: np.stack([map_coordinates(gaussian_filter(o.rgb[..., c], .15*size), (o.on(view(p))-.5).T[::-1], order=1, mode="nearest") for c in range(3)], 1); inside = lambda p: map_coordinates(distance_transform_edt(o.mask > .5), (o.on(view(p))-.5).T[::-1], order=1) > .4*size
            a, b = (v[rng.permutation(len(v))[:3000]] for v in (hair, beside)); a, b = a[inside(a)], b[inside(b)]; back = view.turn[1]; b = b[(b @ back) > np.percentile(b @ back, 40)] if len(b) else b
            if len(a) < 200 or len(b) < 200: continue
            a, b, c = see(a), see(b), see(under); keep &= np.mean(cKDTree(a).query(c, 9)[0], 1) < np.mean(cKDTree(b).query(c, 9)[0], 1); used += 1
        lower = np.zeros(shape, bool); lower[tail & (np.arange(len(Z)) < half)] = keep; lower = binary_closing(lower, iterations=2) & full if used else lower; tail[..., :half] = lower[..., :half]
        name, n = label(tail); tail = name == np.bincount(name.ravel())[1:].argmax()+1; up = tail[..., top]        # and it goes a little way into the head it grows from
        for k in range(top+1, min(top+6, len(Z))): up = binary_dilation(up) & full[..., k]; tail[..., k] = up
        far = lambda m, soft: gaussian_filter((distance_transform_edt(~m)-distance_transform_edt(m)).astype("f4"), soft)*grid.h; self.trail = grid, far(tail, 1.), (Z, wall); tell("trail", round(float(Z[top]), 1), round(float(Z[low]), 1), round(float(Z[foot]), 1), int(tail.sum()), used)

    def trails(self, p):
        """How far places lie outside the hair that hangs, and how far before the back behind which there is only hair."""
        grid, F, (z, wall) = self.trail; edge = np.minimum(p-grid.lo, grid.lo+grid.n*grid.h-p).min(1) < grid.h; return np.where(edge, 9., grid.sample(F, p)).astype("f4"), np.where(np.abs(p[:, 2]-(z[0]+z[-1])/2) < (z[-1]-z[0])/2, .85*(np.interp(p[:, 2], z, wall)-p[:, 1]), 9.).astype("f4")

    def curtain(self, limbs, pictures, views):
        """What hangs round the legs is thin, and between the legs there is nothing. An outline cannot tell a coat behind them from legs that touch, so where they stand decides."""
        legs = sorted((l for l in limbs if "leg" in l.name), key=lambda l: l.joints[0][0]); hang = self.piece(1); step = 2; T = np.radians(np.arange(-180, 180, step)); to = np.stack([np.sin(T), np.cos(T)], 1); Z = np.arange(self.hip-60, self.hip+2.5, .5); far = np.arange(2, 60, .2)
        mid = np.mean([[np.interp(-Z, -l.joints[:, 2], l.joints[:, i]) for i in (0, 1)] for l in legs], 0).T; xy = mid[:, None, None]+to[None, :, None]*far[None, None, :, None]; at = np.concatenate((xy, np.broadcast_to(Z[:, None, None, None], (*xy.shape[:3], 1))), 3).reshape(-1, 3); on, all_ = ((f(at) < 0).reshape(xy.shape[:3]) for f in (hang, self))
        some = on.any(2); R = np.where(some, far[len(far)-1-on[..., ::-1].argmax(2)], np.nan); rows = np.flatnonzero(some.sum(1) > 40/step)
        if len(rows) < 12: return
        round_ = some[rows][:, np.abs(np.degrees(T)) > 150].mean() > .5; K = np.zeros(R.shape); deg = np.degrees(T)      # a skirt goes all the way round, a coat ends where it stands out most at either side
        for a in rows:
            i = np.flatnonzero(some[a]); K[a] = 1; R[a] = np.interp(deg, deg[i], R[a][i], period=360)
            if not round_: x = np.abs(R[a]*np.sin(T))*some[a]; lo, hi = (np.where(m, x, -1).argmax() for m in (T < 0, T > 0)); K[a] = (np.arange(len(T)) >= lo) & (np.arange(len(T)) <= hi)
        hem = Z[rows[0]]; low = Z[(Z > hem-5) & (Z < hem-1.5)]; turn = np.radians(np.arange(-120, 121, 15)); d = np.stack([np.sin(turn), -np.cos(turn)], 1); slim = []
        for l in legs:                                                 # how wide the legs are shows just under the hem, and only there
            c = np.stack([np.interp(-low, -l.joints[:, 2], l.joints[:, i]) for i in (0, 1)], 1); q = np.concatenate((c[:, None, None]+d[None, :, None]*np.arange(1, 14, .1)[None, None, :, None], np.broadcast_to(low[:, None, None, None], (len(low), len(d), 130, 1))), 3); full = self(q.reshape(-1, 3)).reshape(q.shape[:3]) < 0; end = np.where(full.all(2), 129, (~full).argmax(2)); slim.append(np.median(l.near(np.take_along_axis(q, end[..., None, None], 2).reshape(-1, 3))[0]))
        self.slim = float(np.clip(np.mean(slim), -2.5, 0)) if len(low) else 0.; a, b = rows[0], rows[-1]; kept = K.copy(); K = np.maximum.accumulate(K, 0); whole = np.nan_to_num(R, nan=2.)
        for i in range(a+1, len(Z)): inside = all_[i] & (far <= np.maximum(whole[i-1], 6)[:, None]+1); whole[i] = np.where(kept[i] > 0, R[i], np.where(inside.any(1), far[len(far)-1-inside[:, ::-1].argmax(1)], whole[i-1]))      # and goes on up under the hip, an arm beside it left out
        R[a:b+1] = np.where(kept[a:b+1] > 0, R[a:b+1], np.where(K[a:b+1] > 0, whole[a:b+1]-.6, R[a:b+1])); R[:a], R[b+1:] = R[a], R[b]; K[b+1:] = K[b]; R[a:b+1] = [R[rows[np.abs(rows-i).argmin()]] for i in range(a, b+1)]; R = gaussian_filter(R, (3, 2), mode=("nearest", "wrap")); at = np.concatenate((mid[:, None]+to*(R[..., None]-.4), np.broadcast_to(Z[:, None, None], (*R.shape, 1))), 2).reshape(-1, 3); yes, all_ = np.zeros(R.size), np.full(R.size, 1e-6)
        for k in (k for k in pictures if not pictures[k].close):       # each spot is there if the picture that looks straight at it says so
            q = pictures[k]; u = q.on(views[k](at)); w = np.tile(np.maximum(-(to @ views[k].turn[1][:2]), 0)**40, len(Z)); all_ += w; yes += w*(map_coordinates(q.veiled(np.exp(views[k].v[3])).astype("f4"), [u[:, 1]-.5, u[:, 0]-.5], order=1) > .5)
        K = K*((yes/all_).reshape(R.shape) > .55); wide = len(T)//2; K = np.concatenate((K[:, wide:], K, K[:, :wide]), 1) > 0; K = binary_opening(binary_closing(np.pad(K, 4, mode="edge"), iterations=2), iterations=2)[4:-4, 4:-4]; name, n = label(K)
        if not n: return
        K = np.isin(name, 1+np.flatnonzero(np.bincount(name.ravel())[1:] > .1*K.sum())); cell = (np.radians(step)*np.median(R[rows]), .5); K = gaussian_filter(distance_transform_edt(K, sampling=cell[::-1])-distance_transform_edt(~K, sampling=cell[::-1]), 1.5)
        for k in pictures:                                             # and it is painted as cloth where the backdrop shines through it
            if pictures[k].close: continue
            q = pictures[k]; size = np.exp(views[k].v[3]); u = np.floor(q.on(views[k](at[K[:, wide:wide+len(T)].ravel() > 0]))).astype(int); u = u[((u >= 0) & (u < [q.wide, q.tall])).all(1)]; there = np.ones(q.mask.shape, bool); there[u[:, 1], u[:, 0]] = False; q.mask = np.where(distance_transform_edt(there) < size, q.veiled(size), q.mask); own = q.mask > .5; q.away = distance_transform_edt(~own)-distance_transform_edt(own)
        self.beside = [l for l in limbs if "arm" in l.name]; self.legs, self.sheet = (legs, Z, mid), (Z, wide, step, mid, np.concatenate((R[:, wide:], R, R[:, :wide]), 1), K)

    def lies(self, p, edge=False):
        """How far out the cloth lies at the height and the side of some places, and how far in from its edges."""
        Z, wide, step, mid, R, K = self.sheet; v = p[:, :2]-np.stack([np.interp(p[:, 2], Z, mid[:, i]) for i in (0, 1)], 1); at = [(p[:, 2]-Z[0])/.5, wide+(np.degrees(np.arctan2(v[:, 0], v[:, 1]))+180)/step]; r = map_coordinates(R, at, order=1, mode="nearest")
        return (r, map_coordinates(K, at, order=1, mode="nearest"), np.linalg.norm(v, axis=1)) if edge else r

    def hung(self, p, thick=.8):
        r, k, far = self.lies(p, True); return np.maximum(np.maximum(np.abs(far-r+thick/2)-thick/2, -k), p[:, 2]-self.hip-2).astype("f4")

    def parted(self, p, out):
        """The legs with a gap between them from the crotch down."""
        legs, _, _ = self.legs; top = np.mean([l.joints[0][2] for l in legs])-.06*TALL; i = np.flatnonzero((p[:, 2] < top) & (out < 1.5)); q = p[i]
        if not len(i): return out
        a, b = (np.stack([np.interp(-q[:, 2], -l.joints[:, 2], l.joints[:, k]) for k in (0, 1)], 1) for l in legs); way = b-a; t = ((q[:, :2]-a)*way).sum(1)/(way*way).sum(1); between = smooth(0, .22, np.minimum(t, 1-t)); d = np.min([l.near(q)[0] for l in legs], 0); hand = np.min([l.near(q)[0] for l in self.beside], 0); own = (hand < np.minimum(d, 7)) | (self.apart(q) < 0)      # a hand that hangs lower than the crotch is no coat
        out = out.copy(); hem = self.sheet[0][np.flatnonzero((self.sheet[5] > 0).any(1)).min()]; round_ = 9*smooth(top-18, top, q[:, 2])**3+5*(1-smooth(hem-7, hem, q[:, 2]))+self.slim*(1-smooth(hem, top, q[:, 2])); out[i] = np.where(own, out[i], np.maximum(out[i], d-.3-np.minimum(round_, 9*smooth(top-6, top, q[:, 2])**2+6*(1-between)))); return out      # beside and behind a leg the outlines hold the coat too

    def facing(self, p, n):
        """How much of a leg between crotch and knee looks at the other one."""
        a, b = self.legs[0]; hem = self.sheet[0][np.flatnonzero((self.sheet[5] > 0).any(1)).min()]; top = np.mean([l.joints[0][2] for l in (a, b)])-.06*TALL; A, B = (np.stack([np.interp(-p[:, 2], -l.joints[:, 2], l.joints[:, k]) for k in (0, 1)], 1) for l in (a, b)); way = B-A; long = np.linalg.norm(way, axis=1, keepdims=True); way = way/long
        along = ((p[:, :2]-A)*way).sum(1); left = along < .5*long[:, 0]; arch = (1-smooth(1.8, 3.2, np.abs(along-.5*long[:, 0])))*smooth(top-3, top-1, p[:, 2])*(1-smooth(top+4.5, top+6.5, p[:, 2]))      # the gap of the pictures ends a little higher than the solid does
        return np.maximum(arch, smooth(.5, .8, (n[:, :2]*way).sum(1)*np.where(left, 1, -1))*smooth(hem-8, hem-2, p[:, 2])*(1-smooth(top-2, top+1, p[:, 2])))

    def outside(self, p, n, piece):
        """The inside of what hangs, laid on its outside: it is one thin cloth, and pictures show the outside."""
        Z, _, _, mid, _, _ = self.sheet; m = np.flatnonzero(piece == 1); v = p[m, :2]-np.stack([np.interp(p[m, 2], Z, mid[:, i]) for i in (0, 1)], 1); far = np.linalg.norm(v, axis=1); v /= np.maximum(far, 1e-6)[:, None]; p, n = p.copy(), n.copy(); turn = (n[m, :2]*v).sum(1); i = turn < 0
        p[m[i], :2] += v[i]*np.clip(self.lies(p[m[i]])-far[i], 0, .8)[:, None]
        n[m[i], :2] -= 2*turn[i, None]*v[i]; return p, n

    def apart(self, p, across=False):
        """How far points are from belonging to an arm, less than nothing where they do. `across` leaves out where it starts."""
        if 2 not in self.between: return np.full(len(p), 99., "f4")
        d = self.body[0].sample(self.between[2], p)
        return np.where(cKDTree(self.shoulders).query(p)[0] < .05*TALL, 99, d).astype("f4") if across else d

    def piece(self, k):
        """The surface of one piece: 0 the figure, 1 what hangs, 2 the arms, 6 hair that hangs, -1 all of it."""
        def f(p):
            p = np.asarray(p)
            if self.sheet is not None and k == 1: return self.hung(p)
            if k == 6: return self.trails(p)[0]
            out = self(p, False) if not self.sleeves or k not in (0, 5) else self.told(p, False)[k == 5]
            if k < 0: return out
            if self.sheet is not None and k == 0: out = self.parted(p, out)
            for j, wall in self.between.items():
                d = self.body[0].sample(wall, p)
                if j == 1: d = np.maximum(d, p[:, 2]-self.hip-1)
                out = np.maximum(out, d if j == k else -d) if k in (0, j) else out
            if self.gone is not None: out = np.maximum(out, -self.body[0].sample(self.gone, p))
            for hand in self.hands if k in (0, 5) else (): t, near = hand.past(p); out = np.where(near, np.maximum(out, t-hand.START-.6), out)
            return out.astype("f4")
        return f

    def mesh(self, fine=.15, rough=.45):
        """Its surface, and which piece every point is of: 0 the figure, 1 what hangs, 2 the arms, 6 hair that hangs."""
        from .bones import lumps
        from .bring import mesh
        parts = []; box = self.body[0]; lo, hi = box.lo+box.h, box.lo+box.n*box.h-box.h; cut = None if self.top is None else self.low+6
        if cut is None: parts += [(0, self.piece(0), lo, hi, .5*(fine+rough))]
        else: parts += [(0, self.piece(0), np.r_[np.minimum(lo[:2], self.top[0].lo[:2]), cut], np.r_[hi[:2], self.top[0].lo[2]+(self.top[0].n[2]-1)*self.top[0].h], fine), (0, self.piece(0), lo, np.r_[hi[:2], cut+.6], rough)]
        if 1 in self.between: parts.append((1, self.piece(1), lo, np.r_[hi[:2], self.hip+2.5], rough if self.sheet is None else .3))
        if self.trail is not None: g = self.trail[0]; parts.append((6, self.piece(6), g.lo+g.h, g.lo+(g.n-1)*g.h, .2))
        if self.sleeves: far = np.concatenate([[a.at-9*np.ones(3), a.at+9, a.at+a.way*a.long*2.4-9, a.at+a.way*a.long*2.4+9] for a in self.sleeves]); parts.append((5, self.piece(5), np.maximum(lo, far.min(0)), np.minimum(np.r_[hi[:2], self.top[0].lo[2]+(self.top[0].n[2]-1)*self.top[0].h if self.top else hi[2]], far.max(0)), .3))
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
    i = distance_transform_edt(distance_transform_edt(own) < r, return_distances=False, return_indices=True); out = rgb[tuple(i)]
    if own.all() or not own.any(): return out
    w = gaussian_filter(own.astype("f4"), 4)+1e-6; usual = np.stack([gaussian_filter(rgb[..., j]*own, 4)/w for j in range(3)], -1); back = np.median(rgb[~own][::7], 0); far = lambda a, b: np.abs(a-b).sum(-1)
    dot = own & (distance_transform_edt(own) < r+4) & (far(rgb, back) < .62*far(usual, back)); usual = usual[tuple(i)]; odd = dot[tuple(i)] | ~own & (out.sum(-1) < .7*usual.sum(-1)); out[odd] = usual[odd]; return out      # a dot of backdrop in a notch of the outline would run on as a wedge


def over(field, q, view, p, px, arms):
    """How clear a point is of the arms as a picture itself holds them, which is never quite where the solid has them: what lies under one there shows the arm."""
    size = np.exp(view.v[3]); bare = np.ones(len(px))
    for i, h in enumerate(field.hands):
        side = h.name.split("_")[0]; at = [q.body.get(f"{side}_{n}_joint") for n in ("shoulder_1", "forearm", "hand")]; own = q.on(view(h.path[:3])); a, b, c = (np.array(m if m is not None else o)/size for m, o in zip(at, own)); way = (c-b)/max(np.linalg.norm(c-b), 1e-6); path = np.array([a+(b-a)*.6, b, c, c+17*way]); far = np.full(len(px), 1e9)
        for (u, v), wide in zip(zip(path[:-1], path[1:]), (5., 5., 7.5)): m = v-u; t = np.clip(((px/size-u) @ m)/max(m @ m, 1e-6), 0, 1); far = np.minimum(far, np.linalg.norm(px/size-u-t[:, None]*m, axis=1)-wide)
        bare = np.where((arms == i+1) | h.sleeve(p), bare, np.minimum(bare, 1-(1-smooth(0, 1.5, far))*smooth(11, 14, clear(p, [h.path]))*(((h.path[1:3].mean(0)-p) @ view.turn[1]) < 0)))      # where the arm grows out of the body the two are one skin
    return bare


def held_so(field, q, view, p, arms):
    """How far a picture holds an arm where the solid does. With the backdrop beside it the outlines have seen to that. Before the body no outline shows, and its joints tell."""
    size = np.exp(view.v[3]); same = np.ones(len(p)); s = np.linspace(0, 2, 41)
    for i, h in enumerate(field.hands):
        side = h.name.split("_")[0]; at = [q.body.get(f"{side}_{n}_joint") for n in ("shoulder_1", "forearm", "hand")]; m = np.flatnonzero(arms == i+1)
        if any(a is None for a in at) or not len(m): continue
        a, b, c = P = np.array(h.path[:3]); u = q.on(view(P)); way = np.gradient(u, axis=0); way /= np.maximum(np.linalg.norm(way, axis=1, keepdims=True), 1e-6); across = way[:, ::-1]*[1, -1]; off = np.abs(((np.array(at)-u)*across).sum(1))/size
        line, turn = (np.stack([np.interp(s, [0, 1, 2], v[:, j]) for j in (0, 1)], 1) for v in (u, across)); wide = np.interp(s, [0, 1, 2], (7.2, 6.2, 4.7))
        seen = [map_coordinates(q.away, [(e := line+k*wide[:, None]*size*turn)[:, 1]-.5, e[:, 0]-.5], order=1, mode="nearest") < 0 for k in (-1, 1)]; blind = gaussian_filter((seen[0] & seen[1]).astype(float), 2, mode="nearest"); t, near = np.zeros(len(m)), np.full(len(m), 1e9)
        for j, (e, g) in enumerate(((a, b), (b, c))): v = np.clip(((p[m]-e) @ (g-e))/((g-e) @ (g-e)), 0, 1); d = np.linalg.norm(p[m]-e-v[:, None]*(g-e), axis=1); t = np.where(d < near, j+v, t); near = np.minimum(near, d)
        same[m] = np.interp(t, s, 1-blind*smooth(1.2, 2.2, np.where(s < 1, np.interp(s, [0, 1], off[:2]), max(off[1:]))))
    return same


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
    see = np.where(blind & ok, 8/255, np.maximum(np.maximum(see, 16/255)*(faded(whose, piece, 1.4, 3.) if q.over is None else faded(whose, piece, .1, .5)), 8/255))      # what is hidden for as long as nothing moves is never less than 8
    if arms is not None and not q.bare and q.over is None: held = np.full(deep.shape, -1); held[cell[:, 1], cell[:, 0]] = arms[near]; other = held[c[:, 1], c[:, 0]]; see = see*over(field, q, view, p, own, arms)*faded(held, arms, .5, 1.6, 2.5)*~(ok & (hide > 1.) & (other != arms) & (other >= 0))
    if arms is not None and not (q.bare or q.close or q.over): see = see*held_so(field, q, view, p, arms)
    if arms is not None and q.close and q.over is None: see = see*smooth(6.5, 10, clear(p, [np.array([h.path[0]*.7+h.path[1]*.3, *h.path[1:3]]) for h in field.hands]))      # a close picture of the head has the arms hanging another way, from the shoulder down
    own_ = 1. if field.face is None else smooth(2.2, 3.4, field.face.query(p)[0])      # the nose is no such edge: the face is the one place that is sure
    for r, left in ((1., .4), (.5, .1)) if q.over is None else ((.25, .1),):                               # beside the edge of what stands before it, a chin over a neck or an ear over hair, a picture and the solid never quite agree which of the two it shows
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


def settle(line, view, tone, others, field):
    """How far towards or away from a picture a lock of its hair lies. It starts on the head, and its free end goes where the pictures from the side have that colour."""
    s = np.linspace(-7, 5, 49); d = np.abs(field(line[0]+s[:, None]*view.eye)); root = np.argmin(d+.03*np.abs(s))
    long = np.linalg.norm(np.diff(line, axis=0), axis=1).sum(); t = np.linspace(0, 1, len(line)); e = np.linspace(-.35, .35, 9)*long; way = s[root]+e[:, None]*t; cost = .05*np.abs(e); some = [(v, q) for v, q in others if abs(v.turn[1] @ view.turn[1]) < .5]
    for v, q in some:
        u = q.on(v(line+way[..., None]*view.eye)); at = [u[..., 1]-.5, u[..., 0]-.5]; own = map_coordinates(q.mask, at, order=1); c = np.stack([map_coordinates(q.rgb[..., j], at, order=1, mode="nearest") for j in range(3)], -1); near = np.abs(np.sign(v.turn[1] @ view.turn[0])) or 1
        off = (own*np.abs(c-tone).sum(-1)).mean(1); cost = cost+near*off/len(some)
    return way[np.argmin(cost)][:, None]


def swept(a, size, cover, step):
    """One sweep from the head to the end of a lock, as hair falls. Where its line turns off sharply to the nearest edge of the head, it goes back along its own bend instead. `size` is a centimetre in dots."""
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(a, axis=0), axis=1))]; n = max(12, int(s[-1]/size/.1)); a = np.stack([np.interp(np.linspace(0, s[-1], n), s, a[:, i]) for i in (0, 1)], 1)
    for _ in range(4): a[1:-1] = .5*a[1:-1]+.25*(a[:-2]+a[2:])
    k = 4; way = [(a[min(i+k, n-1)]-a[i])/max(np.linalg.norm(a[min(i+k, n-1)]-a[i]), 1e-6) for i in range(n-2)]; bend = [i for i in range(k, int(.5*n)) if way[i-k] @ way[i] < .6]; a = a[bend[-1]:] if bend else a; n = len(a)
    if n < 8: return None
    t = np.linspace(0, 1, n)[:, None]; fit = np.linalg.lstsq(t**np.arange(4), a, rcond=None)[0]; a = t**np.arange(4) @ fit; long = np.linalg.norm(np.diff(a, axis=0), axis=1).sum()
    way = fit[1]/max(np.linalg.norm(fit[1]), 1e-6); then = a[min(n-1, n//3)]-a[0]; then /= max(np.linalg.norm(then), 1e-6); turn = np.clip(np.arctan2(way[0]*then[1]-way[1]*then[0], way @ then), -.7, .7)/max(long/6/size, .3); back = [a[0]]; deep = 0; angle = np.arctan2(way[1], way[0])      # radians for each centimetre
    for _ in range(30):
        angle -= turn*.1; back.append(back[-1]-.1*size*np.array([np.cos(angle), np.sin(angle)])); y, x = (np.clip(int(back[-1][c]/step), 0, cover.shape[1-c]-1) for c in (1, 0)); deep = deep+1 if cover[y, x] else 0
        if deep >= 5: return np.concatenate((back[:0:-1], a))
    return None


def strands(field, p, n, view, q, floor, face=None, sides=8, others=()):
    """Hair that stands off the solid in a picture, every lock of it round and grown from where it leaves the head, so it is the same hair from anywhere."""
    size = np.exp(view.v[3]); step = max(1, round(.035*size)); unit = size/step; u, P, cell = traced(field, view, q, step); tall, wide = len(range(step//2, q.tall, step)), len(range(step//2, q.wide, step)); y, x = np.mgrid[:tall, :wide]; own = q.mask[step//2::step, step//2::step] > .4
    rgb = np.stack([gaussian_filter(q.rgb[..., c], .4*step)[step//2::step, step//2::step] for c in range(3)], -1); away_ = distance_transform_edt(~own); open_ = away_ > 2*unit; towards = np.median(rgb[own], 0)-np.median(rgb[open_], 0) if open_.sum() > 50 else np.ones(3); lit = rgb @ (towards/max(np.linalg.norm(towards), 1e-6))
    ridge = np.max([gaussian_filter(lit, a*unit)-gaussian_filter(lit, 2.6*a*unit) for a in (.03, .06, .1)], 0)                    # an outline misses what is as thin as a hair, and draws a tuft as one thing. The light on each lock does neither
    cover = np.zeros((tall, wide), bool); c = np.clip((q.on(u)/step).astype(int), 0, [wide-1, tall-1]); cover[c[:, 1], c[:, 0]] = True; cover = binary_closing(np.pad(cover, 4), iterations=3)[4:-4, 4:-4]; off = distance_transform_edt(~cover)/unit; room = ~cover & (y*step < view([[0, 0, floor]])[0, 1]) & (off < 6)
    m = room & (ridge > np.where(own, .012, .022)) & (away_ < 4*unit); m = binary_closing(np.pad(m, 3))[3:-3, 3:-3] & room; name = label(m, np.ones((3, 3)))[0]; m = np.isin(name, np.flatnonzero(np.bincount(name.ravel()) > .03*unit**2)[1:]); line = thinned(m)
    gy, gx = np.nonzero(line)
    if len(gx) < 5: return None
    at = np.stack((gx, gy), 1); near = np.array(sorted(cKDTree(at).query_pairs(max(1.5, .13*unit)))).reshape(-1, 2); long = np.linalg.norm(at[near[:, 0]]-at[near[:, 1]], axis=1); cost = np.where(long < 1.5, long, 3*long); start = np.flatnonzero(off[gy, gx] < .3)      # where a lock leaves the head. A small gap in the light is no end
    if not len(start): return None
    graph = csr_matrix((cost, near.T), (len(at),)*2); far, back, _ = dijkstra(graph, False, start, return_predecessors=True, min_only=True); far = np.where(np.isfinite(far), far, -1)
    side = np.abs(n @ view.eye) < .35; tree = cKDTree(q.on(view(p[side]))); depth = (p[side]-view.mid) @ view.turn[1]; used = np.zeros(len(at), bool); out, N, F, tones, count = [], [], [], [], 0; home = distance_transform_edt(~cover, return_indices=True)[1]; within = distance_transform_edt(cover) > .6*unit
    for tip in np.argsort(-far, kind="stable"):
        if used[tip] or far[tip] <= 0: continue
        path = [tip]
        while back[path[-1]] >= 0: path.append(back[path[-1]])
        path = np.array(path); fresh = ~used[path]; mine = fresh.argmin() if not fresh.all() else len(path); own_ = np.linalg.norm(np.diff(at[path[:mine]], axis=0), axis=1).sum()/unit if mine > 1 else 0; used[cKDTree(at[path]).query(at)[0] < .11*unit] = True; path = path[::-1]
        length = np.linalg.norm(np.diff(at[path], axis=0), axis=1).sum(); away = off[gy[path], gx[path]]
        if own_ < 1 or length < 1.5*unit or away.max() < .7 or np.linalg.norm(at[path[-1]]-at[path[0]]) < .5*length: continue      # most of it has to be a lock of its own, and along the outline it is the outline
        shine = rgb[gy[path], gx[path]]; bright = shine.sum(1); by = home[:, gy[path[0]], gx[path[0]]]; box = tuple(slice(max(0, c-int(1.5*unit)), c+int(1.5*unit)+1) for c in by); there = within[box]; tone = np.median(shine[bright >= np.median(bright)], 0); under = np.median(rgb[box][there], 0) if there.any() else tone; tone = .25*tone+.75*under; a = (at[path]+.5)*step; root = tree.query(a[:1], 12)[1][0]; k = max(6, int(length/unit/.12)); t = np.linspace(0, 1, k+1); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(a, axis=0), axis=1))]; a = np.stack([np.interp(t*s[-1], s, a[:, i]) for i in (0, 1)], 1)
        a = swept(a, size, cover, step)
        if a is None: continue
        length = np.linalg.norm(np.diff(a, axis=0), axis=1).sum()/step; t = np.linspace(0, 1, len(a))
        o, d = view.line(q.off(a)); line3 = o+d*np.median(depth[root]); line3 = line3+view.eye*settle(line3, view, tone, others, field)
        back_ = view.eye[1] if abs(view.eye[1]) > .7 else view.eye[0]*(line3[0, 0]-p[:, 0].mean()); line3 = line3+np.outer((np.sign(back_) or 1)*(.5 if a[-1, 1]-a[0, 1] < .7*length*step else .2)*length/unit*(t**1.6+.35*np.sin(np.pi*t)), view.eye)      # what stands off to the side falls to the back as well, away from the face
        if face is not None and len(face):                               # below the brow there is an ear, a cheek or a neck behind it, so only a long one that hangs down is hair
            brow, chin, mid = face[:, 2].max(), face[:, 2].min(), face[:, 1].mean(); root_ = line3[1]
            if root_[2] < brow+1 and (length < 2.6*unit or root_[2]-line3[-1, 2] < .6*length/unit or root_[2] > chin+5.5 and root_[1] < mid+13) or root_[2] > brow and root_[1] < mid+11 or root_[2] < chin+2 and root_[1] < mid+9 or root_[2] > brow-2 and line3[-1, 2] < brow-1.5 and line3[-1, 1] < mid+14 or np.median(cKDTree(face).query(line3)[0]) < 2: continue
        r = np.clip(.028*np.sqrt(length/unit)+.035, .04, .11)*(1-t**1.6)**.8*smooth(-.04, .3, t)+.008; way = np.gradient(line3, axis=0); way /= np.maximum(np.linalg.norm(way, axis=1, keepdims=True), 1e-6); one = np.cross(way, view.eye); one /= np.maximum(np.linalg.norm(one, axis=1, keepdims=True), 1e-6); two = np.cross(way, one)
        turn = np.arange(sides)*2*np.pi/sides; ring = np.cos(turn)[None, :, None]*one[:, None]+np.sin(turn)[None, :, None]*two[:, None]; k = len(a); i = (np.arange(k-1)[:, None]*sides+np.arange(sides)).ravel()+count; e = (np.arange(k-1)[:, None]*sides+(np.arange(sides)+1) % sides).ravel()+count
        out.append((line3[:, None]+ring*r[:, None, None]).reshape(-1, 3)); N.append(ring.reshape(-1, 3)); F += [np.stack((i, i+sides, e), 1), np.stack((e, i+sides, e+sides), 1)]; tones.append(np.repeat(.65*under+(tone-.65*under)*smooth(.1, .6, t)[:, None], sides, 0)); count += k*sides      # it leaves the head in the head's own shade
    if not out: return None
    usual_ = np.median([a.mean() for a in tones]); tones = [np.clip(a*min(1, 1.15*usual_/max(a.mean(), 1e-4)), 0, 1) for a in tones]      # no lock shines on its own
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
    va, vb, qa, qb = views[a], views[b], pictures[a], pictures[b]; mid = halfway(va, vb, va.mid[None]) if qa.tip or qb.tip or qa.over or qb.over else spun(va, side_now(va)+turned(side_now(vb)-side_now(va))/2, np.array([[0, 0, va.mid[2]]])); step = max(1, round(max(qa.rgb.shape[:2])/wide)); _, p, cell = traced(field, mid, Blank(qa, mid, field), step)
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


def brink(p, view, q, cell=.25, step=1.5, below=False):
    """How far spots `q` of a figure are from where the figure ends in front of more of itself, in centimetres, as hair does before the bun behind it. Light runs along that edge as it does along the outline. `below` asks it of what lies behind the edge, onto which the light spills."""
    on = lambda a: np.floor(view(a)/np.exp(view.v[3])/cell).astype(int); c = on(p); first = c.min(0)-3; c -= first; wide, tall = c.max(0)+4; near = p @ view.eye; front = np.full((tall, wide), -1e3); np.maximum.at(front, (c[:, 1], c[:, 0]), near); front = grey_closing(front, 3); behind = minimum_filter(np.where(front < -900, 1e3, front), 3); edge = front-behind > step
    if not edge.any(): return np.full(len(q), 99.)
    far, at = distance_transform_edt(~edge, return_indices=True); x, y = np.clip(on(q)-first, 0, [wide-1, tall-1]).T; on_it = q @ view.eye > front[at[0][y, x], at[1][y, x]]-1.2; return np.where(on_it != below, far[y, x]*cell, 99.)


def owned(p, n, put, colours, deep, order, pictures, views, piece, heads, inner, face=None, marks={}, tell=lambda *a: None, cell=.7, rounds=200):
    """Which picture every spot of the surface wears, from wherever it is looked at: few of them, each in one large piece, and seams where two show the same."""
    _, own = np.unique(np.c_[np.floor(p/cell), piece, np.round(n*1.2)].astype(int), axis=0, return_inverse=True); own = own.ravel(); many = np.bincount(own); rims = [.02+.98*smooth(0, .4, a) for a in deep]; rim_ = deep; mean = lambda a: np.stack([np.bincount(own, a[:, j]) for j in range(a.shape[1])], 1)/many[:, None]
    q, m = mean(p), mean(n); m /= np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-6); see = mean(np.stack([a[1] for a in put], 1)); deep = mean(np.stack(deep, 1)); tree = cKDTree(np.c_[q, 2.5*m]); d, i = tree.query(np.c_[q, 2.5*m], 10, workers=-1); share = np.exp(-(d/(1.6*cell))**2)*(d < 4*cell); share[:, 0] = 0; share /= np.maximum(share.sum(1), 1e-6)[:, None]
    wide = m.copy()
    for _ in range(40): wide = m*.15+.85*(wide[i]*share[..., None]).sum(1)                       # the way a whole region faces, not a wrinkle of it
    wide /= np.maximum(np.linalg.norm(wide, axis=1, keepdims=True), 1e-6); sides = np.array([side_now(views[k]) for k in order]); near = np.array([pictures[k].close for k in order]) & bool(heads); high = np.array([pictures[k].tip > 0 or pictures[k].over is not None for k in order]); cost = np.zeros((len(q), len(order)), "f4")
    marks_ = face
    if face is not None and len(face): mine = 1-smooth(1., 2.2, cKDTree(face*(1, .45, 1)).query(q*(1, .45, 1))[0]); mine *= smooth(.25, .6, wide @ [0, -1, 0])*smooth(.3, .65, m @ [0, -1, 0]); eye = np.isin(eyes.PART[MARKS], [i for i, a in enumerate(eyes.NAMES) if "_eye" in a]) if len(face) == MARKS.sum() else np.zeros(len(face), bool); core = 1-smooth(.4, .9, cKDTree(face).query(q)[0]); core = np.maximum(core, 1-smooth(1.5, 2., cKDTree(face[eye]).query(q)[0])) if eye.any() else core; mine = np.maximum(mine, core*smooth(.25, .6, wide @ [0, -1, 0])); front = np.argmin(np.where((near == bool(heads)) & ~high, np.abs(sides), 999))      # one picture has all of the face
    else: mine = None
    zone = 0 if mine is None else 1-smooth(4.5, 7.5, cKDTree(face).query(q)[0])
    for j, k in enumerate(order):
        some = np.flatnonzero((near == near[j]) & ~high); best = [some[np.argmin(np.abs(turned(sides[some]-a)))] for a in (0, 90, 180, -90)]; face = wide @ views[k].eye
        cost[:, j] = 1.5*(1-face)+2*(1-smooth(.15, .6, face))+3*(1-smooth(.15, .75, see[:, j]))+2*(1-smooth(.05, .3, m @ views[k].eye))+(0 if j in best or high[j] else .55 if near[j] else .25)+(0 if near[j] or not heads else .35)
        cost[:, j] += 2.5*(1-smooth(.15, 1.1, deep[:, j]))+(3.5*mine if mine is not None and j != front else 0)      # the edge of a picture shows its light, not the figure
        if pictures[k].glass is not None: u = pictures[k].on(views[k](q)); cost[:, j] += 3*map_coordinates(pictures[k].glass.astype("f4"), [u[:, 1]-.5, u[:, 0]-.5], order=1)*(1 if j != front or mine is None else 1-core)      # seen through glass
        if mine is not None and j != front and k in marks:             # its own eyes and brows, a little beside those of the one that has the face, would be there twice
            u = pictures[k].on(views[k](q)); part = np.isin(eyes.PART, [i for i, a in enumerate(eyes.NAMES) if "eye" in a]); own_ = marks[k][part]; own_ = np.concatenate((own_, (own_+np.roll(own_, 1, 0))/2)); far = cKDTree(own_).query(u)[0]/np.exp(views[k].v[3]); cost[:, j] += 3*(1-smooth(1.1, 1.7, far))*(deep[:, j] > 0)
        if near[j] and heads: cost[:, j] += 1.5*(1-smooth(.2, .6, m @ views[k].eye))*zone      # and what it sees aslant is drawn out into streaks
        if not near[j] and heads and mine is not None: cost[:, j] += 3*zone      # a head is as the pictures of a head have it
        if high[j]: cost[:, j] += 8*zone+(.8 if pictures[k].over is None else -pictures[k].over['pull']*smooth(.15, 1.1, deep[:, j])+6*(1-asked(q, pictures[k].over)))
        if pictures[k].close and pictures[k].over is None: low = (pictures[k].tall-pictures[k].on(views[k](q))[:, 1])/np.exp(views[k].v[3]); cost[:, j] += 6*(1-smooth(2, 8, low))
    if heads and marks_ is not None and len(marks_):
        crown = np.flatnonzero(q[:, 2] > marks_[:, 2].max()+1.5)      # above a face there is hair, in front of more hair
        glow = 1-smooth(.3, 1.6, np.stack(list(POOL.map(lambda k: brink(p, views[k], q[crown]), order)), 1)); clean = np.stack([m[crown] @ views[k].eye for k in order], 1)*smooth(.3, .8, see[crown])*(1-glow)*smooth(.5, 1.5, deep[crown])*near
        cost[crown] += 2.5*glow*smooth(.62, .78, clean.max(1))[:, None]      # where another sees the same spot squarely and away from any edge
    soft = lambda e, t: (lambda x: x/x.sum(1, keepdims=True))(np.exp(-(e-e.min(1, keepdims=True))/t)); P = soft(cost, .25)
    for r in range(rounds//2): P = soft(cost+2.2*(1-(P[i]*share[..., None]).sum(1)), .25-.15*2*r/rounds)
    used = np.flatnonzero(np.bincount(P.argmax(1), minlength=len(order)) > .003*len(q)); tell("used", [order[j] for j in used]); cost, C = cost[:, used], np.stack([mean(colours[j]) for j in used], 1); apart = np.sqrt(((C[:, :, None]-C[:, None])**2).sum(-1)).astype("f4"); apart = .6*apart+.4*(apart[i]*share[..., None, None]).sum(1); apart = apart/max(np.median(apart[apart > 0]), 1e-4); P = soft(cost, .25)
    for r in range(rounds): N = (P[i]*share[..., None]).sum(1); P = soft(cost+np.einsum("nb,nab->na", N, 1.6*(1-np.eye(len(used)))+1.1*np.minimum(apart, 3)), .25-.19*r/rounds)      # a seam costs more where the two differ
    H = np.eye(len(used), dtype="f4")[P.argmax(1)]; H = .5*H+.5*(H[i]*share[..., None]).sum(1); d, i = tree.query(np.c_[p, 2.5*n], 4, workers=-1); w = 1/(d+.15)**2; W = np.zeros((len(p), len(order)), "f4")
    for c in range(4): W[:, used] += H[i[:, c]]*w[:, c, None].astype("f4")
    W /= w.sum(1)[:, None]; sure = np.zeros((len(p), len(order)), "f4")
    if mine is not None: far = cKDTree(marks_).query(p)[0]; sure[:, front] = (1-smooth(.7, 1.6, far))*np.maximum(smooth(.3, .6, -n[:, 1]), 1-smooth(.3, .7, far))*smooth(.5, 1.5, rim_[front]); W *= 1-sure[:, front, None]; W[:, front] = np.maximum(W[:, front], sure[:, front])      # the sides of the nose too, which another would draw a second time
    sharp = [pictures[k].over is not None for k in order]      # what was drawn over a view of the figure can be believed right up to an edge
    W *= np.stack([np.maximum(smooth(.02 if sharp[j] else .1, .12 if sharp[j] else .45, a[1])*smooth(.0 if sharp[j] else .02, .1 if sharp[j] else .25, a[2])*deeper, sure[:, j]) for j, (a, deeper) in enumerate(zip(put, rims))], 1).astype("f4"); W[W < .04*W.max(1, keepdims=True)] = 0; t = W.sum(1); W /= np.maximum(t, 1e-6)[:, None]; W[(t < .12) | inner] = 0; return W


def hollow(p, n, reach=1.6):
    """How much a spot lies in a hollow, as beside a nose, from 0 to 1."""
    _, i = np.unique(np.floor(p/.3).astype(int), axis=0, return_index=True); d, j = cKDTree(p[i]).query(p, 90, distance_upper_bound=reach, workers=-1); ok = np.isfinite(d); j = i[np.minimum(j, len(i)-1)]; ok &= (n[j]*n[:, None]).sum(2) > -.2; up = (((p[j]-p[:, None])*n[:, None]).sum(2)*ok).sum(1)/np.maximum(ok.sum(1), 1)/reach; up = smooth(-.085, -.01, up)*(ok.sum(1) > 8); far = np.minimum(1, 1.8*(up[j]*ok).sum(1)/np.maximum(ok.sum(1), 1)); return np.maximum(up, far*smooth(.1, .5, far))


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

    def agreed(self, W, light, known, piece, far=8.):
        """How bright each picture is to be shown in every place, so that where one takes over from another there is no step: only what the pictures themselves show from spot to spot counts, not which of them a spot wears."""
        count = len(self.many); L = np.full((count, len(light)), np.nan, "f4"); share = np.stack([np.bincount(self.own, W[:, j]) for j in range(W.shape[1])], 1)/self.many[:, None]
        for j, (a, ok) in enumerate(zip(light, known)): m = np.bincount(self.own, ok.astype(float)); some = m > .4*self.many; L[some, j] = np.log(np.maximum((np.bincount(self.own, a*ok)/np.maximum(m, 1))[some], 1e-4))
        own = np.nan_to_num(share*np.isfinite(L)); much = own.sum(1); on = np.flatnonzero(much > .3); F = (np.nan_to_num(L)*own).sum(1)/np.maximum(much, 1e-6); kind = np.bincount(self.own, piece)/self.many; d, i = cKDTree(self.q[on]).query(self.q[on], 9, distance_upper_bound=3.2, workers=-1); a = np.repeat(np.arange(len(on)), 8); b = i[:, 1:].ravel(); ok = np.isfinite(d[:, 1:].ravel()); a, b = a[ok], b[ok]; ok = np.abs(kind[on[a]]-kind[on[b]]) < .1; a, b = a[ok], b[ok]
        A, B = on[a], on[b]; w = (own[A]+own[B])*(np.isfinite(L[A]) & np.isfinite(L[B])); total = w.sum(1); ok = total > .2; a, b, A, B, w, total = (v[ok] for v in (a, b, A, B, w, total)); D = (w*np.nan_to_num(L[B]-L[A])).sum(1)/total; n = len(on); hold = 1/far**2; E = csr_matrix((np.r_[np.ones(len(a)), -np.ones(len(a))], (np.r_[np.arange(len(a)), np.arange(len(a))], np.r_[b, a])), (len(a), n)); X = cg((E.T @ E+hold*8*identity(n)).tocsr(), E.T @ D+hold*8*F[on], F[on], maxiter=400)[0]
        G = np.zeros((count, len(light)), "f4"); step = X-F[on]; G[on] = np.where(np.isfinite(L[on]), X[:, None]-np.nan_to_num(L[on]), step[:, None])
        return np.clip(np.exp(np.stack([self.back(G[:, j]) for j in range(len(light))], 1)), .7, 1.4)

    def shine(self, own, others, known):
        """Light painted on one picture, on a shoulder or along a lock of hair, stays behind when a figure turns: how much to take off where the one a spot wears is brighter than most that show it."""
        at = np.full((len(self.many), len(others), 3), np.nan, "f4"); sums = np.stack([np.bincount(self.own, own[:, c]) for c in range(3)], 1)/self.many[:, None]
        def one(j):
            n = np.bincount(self.own, known[j].astype(float)); ok = n > .5*self.many
            for c in range(3): at[ok, j, c] = (np.bincount(self.own, others[j][:, c]*known[j])/np.maximum(n, 1))[ok]
        list(POOL.map(one, range(len(others)))); few = np.isfinite(at[..., 0]).sum(1) < 2; at[few] = sums[few, None]; told = usual(at); sure = np.flatnonzero(~few)
        if len(sure) > 100 and few.any(): near = np.median(told[sure][cKDTree(self.q[sure]).query(self.q[few], 60, workers=-1)[1]], 1); much = sums[few].sum(1)/np.maximum(near.sum(1), 1e-4); told[few] = np.where((much > 1.5)[:, None], near*1.3, told[few])      # seen by one alone, it is held to what lies around it
        hue = lambda a: a/np.maximum(a.sum(1, keepdims=True), 1e-4); w = (smooth(.12, .3, np.abs(hue(told)-hue(sums)).sum(1))*(1-smooth(1., 1.3, sums.sum(1)/np.maximum(told.sum(1), 1e-4))))[:, None]; told = told*(1-w)+sums*w      # light makes a thing brighter, not another colour. Something darker of another colour is an arm in front of it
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


def one_light(p, n, piece, W, every, put, used, face, glass=None, cell=.45, far=5., tell=lambda *a: None):
    """A face in the light all its pictures agree on. Each was drawn with light of its own, a bright rim that moves with the camera or the shadow of a pair of glasses. From one spot of skin to the next
    most of them still tell the same, so the step most of them show is the true one. Returns where that holds and how far each picture is from it there, for each colour."""
    c, chin, brow = face.mean(0), face[:, 2].min(), face[:, 2].max(); much = smooth(chin-6, chin-3, p[:, 2])*(1-smooth(brow+1, brow+4.5, p[:, 2]))*(1-smooth(c[1]+7, c[1]+10, p[:, 1]))*(piece == 0); on = np.flatnonzero((much > 0) & (W.sum(1) > .5))
    if len(on) < 500: return None
    some = Level(p[on], n[on], cell); count = len(some.many); L = np.full((count, len(used), 3), np.nan, "f4"); rough = np.full((count, len(used)), np.nan, "f4"); share = np.stack([np.bincount(some.own, W[on, j]) for j in used], 1)/some.many[:, None]; trust = np.zeros((count, len(used)), "f4"); d, near = some.tree.query(some.q, 24, distance_upper_bound=3.2*cell, workers=-1); ok = np.isfinite(d); near = np.where(ok, near, np.arange(count)[:, None])
    for x, j in enumerate(used):
        _, see, square = put[j]; w = smooth(.3, .8, see[on])*smooth(.12, .5, square[on]); w = w if glass is None or glass[j] is None else w*(1-glass[j][on]); trust[:, x] = np.bincount(some.own, w)/some.many; w = (see[on] > .1)*(square[on] > .02)*1.; m = np.bincount(some.own, w); good = m > .25*some.many      # what it sees aslant is no witness, but gets the same light
        for a in range(3): L[good, x, a] = np.log(np.maximum((np.bincount(some.own, np.maximum(every[j][on, a], 1e-3)*w)/np.maximum(m, 1e-6))[good], 1e-3))
        v = L[:, x].mean(1); mean = lambda q: (np.nan_to_num(q)*np.isfinite(q)).sum(1)/np.maximum(np.isfinite(q).sum(1), 1); fine = np.where(good, v-mean(v[near[:, :12]]), np.nan); rough[:, x] = np.where(good & (trust[:, x] > .25), np.sqrt(mean(fine[near[:, :12]]**2)), np.nan)
    rough = np.nan_to_num(usual(rough), nan=0.); drawn = smooth(.05, .10, rough)        # an eye, a brow or a lock of hair, which nearly all of them draw. There the one that is worn is right
    own = np.nan_to_num(share*np.isfinite(L[..., 0])); total = own.sum(1); a = np.repeat(np.arange(count), 8); b = near[:, 1:9].ravel(); m = (a != b); a, b = a[m], b[m]; step = L[b]-L[a]; w = np.minimum(trust[a], trust[b])*np.isfinite(step[..., 0]); worn = np.minimum(own[a], own[b])*np.isfinite(step[..., 0]); step = np.nan_to_num(step)
    def middle(v, w): i = np.argsort(v, 1); s = np.cumsum(np.take_along_axis(w, i, 1), 1); k = (s >= .5*s[:, -1:]).argmax(1); return v[np.arange(len(v)), i[np.arange(len(v)), k]]
    t = np.maximum(drawn[a], drawn[b])*(worn.sum(1) > .05); known = w.sum(1) > .3; F = (np.nan_to_num(L)*own[..., None]).sum(1)/np.maximum(total, 1e-6)[:, None]; sure = (total > .3).astype(float); E = csr_matrix((np.r_[np.ones(len(a)), -np.ones(len(a))]*np.tile(np.sqrt(known+1e-3), 2), (np.tile(np.arange(len(a)), 2), np.r_[b, a])), (len(a), count)); H = (E.T @ E+8*(cell/far)**2*diags(sure*(1+15*drawn))+1e-6*identity(count)).tocsr(); X = np.zeros((count, 3)); say = usual(np.where((trust > .25)[..., None], L, np.nan)); say = np.where(np.isfinite(say), say, F)
    for c_ in range(3): D = (1-t)*middle(step[..., c_], w)+t*(step[..., c_]*worn).sum(1)/np.maximum(worn.sum(1), 1e-6); X[:, c_] = cg(H, E.T @ (D*np.sqrt(known+1e-3))+8*(cell/far)**2*sure*(1+15*drawn)*((1-drawn)*say[:, c_]+drawn*F[:, c_]), F[:, c_], maxiter=600)[0]
    tell("one light", len(on), "drawn", round(float((drawn > .5).mean()), 2), np.quantile(rough, [.1, .3, .5, .7, .9]).round(3)); out = {}
    for x, j in enumerate(used):
        good = np.isfinite(L[:, x, 0])
        if good.sum() < 20: continue
        R = np.zeros((count, 3)); R[good] = ((X-L[:, x])*(1-drawn*smooth(3, 5, cKDTree(face).query(some.q[:, :3])[0]))[:, None])[good]      # hair keeps its own
        some_ = some.back(good.astype(float)); out[j] = np.clip(np.stack([some.back(R[:, a]) for a in range(3)], 1)/np.maximum(some_, 1e-3)[:, None], -.9, .9)*smooth(.2, .6, some_)[:, None]
    return on, much[on], out


def repainted(rgb, u, step, much, size):
    """A picture with its light changed where it shows these spots."""
    cell = max(1., .1*size); wide, tall = int(rgb.shape[1]/cell)+2, int(rgb.shape[0]/cell)+2; at = np.clip((u/cell).astype(int), 0, [wide-1, tall-1]); at = at[:, 1]*wide+at[:, 0]; blur = lambda a: gaussian_filter(np.bincount(at, a, wide*tall).reshape(tall, wide), 1.6); many = blur(np.ones(len(u))); g = np.stack([blur(step[:, a]*much) for a in range(3)], -1)/(many+.02*max(np.percentile(many[many > 0], 50), 1e-6))[..., None]
    y, x = np.mgrid[:rgb.shape[0], :rgb.shape[1]]; q = [(y+.5)/cell-.5, (x+.5)/cell-.5]; return (rgb*np.exp(np.stack([map_coordinates(g[..., a], q, order=1, mode="nearest") for a in range(3)], -1))).astype("f4")


def dressed(pictures, tell=lambda *a: None):
    """The whole figure: its surface, what it wears, and where its joints are."""
    above = {k: q for k, q in pictures.items() if q.tip or q.over}; pictures = {k: q for k, q in pictures.items() if k not in above}      # they paint what a level one cannot see, and have no say in the rest
    found = around(pictures, tell); views, tracks = found["views"], found["tracks"]; field = Solid(found, pictures); tell("solid")
    X = [(t[2], ((t[7]-t[2])*t[5]).sum(1), t[6]) for t in tracks]
    if X: field.sink(np.concatenate([q[0] for q in X]), np.clip(np.concatenate([q[1] for q in X]), -1.6, .6), np.concatenate([q[2] for q in X])); tell("sunk")
    glasses = None
    if found["face"] is not None and len(found["marks"]) > 1:
        shape = visage.bent(found["face"], found["marks"], pictures, views, tell=tell); rim = visage.lids(shape, found["marks"], pictures, views, tell); shape = shape if rim is None else visage.seated(shape, rim); visage.into(field, shape, visage.before_ears(shape, found["marks"], pictures, views)); field.trim(pictures, views, found["face"][:, 2].min()); field.face = cKDTree(found["face"]); tell("face in")
        if rim is not None: glasses = glazed(field, np.concatenate(rim).mean(0), found["marks"], views, pictures, tell)
    if field.top is not None: field.combed(found["face"][:, 2].min() if found["face"] is not None and len(found["face"]) else TALL*.88, found["face"])
    if above:
        cloud = np.concatenate([Grid.skin(g, F) for g, F in (field.body, *([field.top] if field.top else []))]); some = next((views[k] for k in pictures if pictures[k].close), views[next(iter(views))]); raise_ = {k: over_view(q) if q.over else raised(q, cloud, some.far, some.mid, tell) for k, q in above.items()}
        for k, q in above.items(): q.solid = solid(q, raise_[k])
        field.carve({k: q for k, q in above.items() if q.tip > 30}, raise_, found["face"][:, 2].min() if found["face"] is not None and len(found["face"]) else TALL*.88, found["face"])
    if field.top is not None and found["face"] is not None and len(found["face"]):
        grid, F = field.top; stands = knobs.found(pictures, views, found["face"], grid.at[F.ravel() < 0], tell)
        if stands: knobs.freed(field, stands, found["face"], pictures, views)
    marks = found["joints"] or {}; marks = {**{JOINTS[k]: v for k, v in marks.items() if k in JOINTS}, **jointed(pictures, views)}; limbs = limbed(marks, field, found["face"]); field.split(limbs)
    if 1 in field.between: field.curtain(limbs, pictures, views)
    if any(q.close for q in pictures.values()): field.trailed(limbs, pictures, views, tell)
    if "arm" in " ".join(l.name for l in limbs) and not field.arms: field.hands = [h for h in (Hand(l, np.sign(l.joints[3][0]-limbs[0].joints[-1][0]) or 1, pictures, views) for l in limbs if "arm" in l.name) if h.ok]; tell("hands", [(h.name, h.k, h.back, round(getattr(h, "fit", 0), 2)) for h in field.hands])
    flatly = pictures; pictures, views = {**pictures, **above}, {**views, **(raise_ if above else {})}
    p, n, f, piece = field.mesh(); bared = [k for k in pictures if pictures[k].bare]; real = p, n
    if field.sleeves: *real, f, piece, p, n = field.like(p, n, f, piece)      # painted as if it lay where a picture shows the like of it
    if field.sheet is not None: p, n = field.outside(p, n, piece)
    inner = field(p) < -.6; behind = inner & (piece == 0) & (field.undressed()(p) > -.6) if field.sleeves and bared else np.zeros(len(p), bool); tell("mesh", len(p), "hangs", int((piece == 1).sum())); order = [*sorted((k for k in pictures if pictures[k].close), key=lambda k: (k in above, -side_now(views[k]))), *sorted((k for k in pictures if not pictures[k].close), key=lambda k: (k in above, -side_now(views[k])))]; heads = sum(pictures[k].close for k in order) if field.low is not None else 0; pair = {k: o for k, o in found.get("twins", {}).items() if field.hands}
    for o in pair.values(): order.remove(o)                              # its arms come from the picture it was drawn over
    ankle = 6 if not found["joints"] else max([6]+[found["joints"][k][2]+4 for k in ("left_foot_joint", "right_foot_joint") if k in found["joints"]])
    fringe = max(field.low+9, found["face"][:, 2].min()-5 if found["face"] is not None and len(found["face"]) else 0) if heads else marks["neck", 0][2] if ("neck", 0) in marks else ankle
    tree = cKDTree(p); limb = np.where(piece == 2, 0, piece) if field.hands else piece; arms = None if not field.hands else np.max([(i+1)*(h.held(p) > .5) for i, h in enumerate(field.hands)], 0); sleeve = np.any([arms > 0, *(h.sleeve(p) for h in field.hands)], 0) if field.hands else np.zeros(len(p), bool)
    if field.sleeves and field.hands: arms = np.where((piece == 2) | (piece == 5), arms, 0); sleeve &= (piece == 2) | (piece == 5)

    for k in bared if behind.any() else (): closed(pictures[k], views[k], [a.at for a in field.sleeves if a.side*views[k].turn[1][0] < 0])
    def lie(k):
        if not field.sleeves: return laid(field, p, n, views[k], pictures[k], limb, tree, arms)
        if not pictures[k].bare: u, see, square = laid(field, p, n, views[k], pictures[k], limb, tree, arms); return u, np.where(behind, 0, see), square
        u, see, square = laid(field.undressed(), p, n, views[k], pictures[k], limb, tree, None); return u, np.where((piece == 5) | (piece == 2), 0, see), square
    put = list(POOL.map(lie, order)); sheet = dict(pictures); inner &= ~behind
    if field.sleeves: m = np.flatnonzero(piece == 5); side = np.zeros(len(m)); [np.copyto(side, (p[m]-a.at) @ a.out, where=(p[m, 0]-field.trunk[0])*a.side > 0) for a in field.sleeves]; d = field.told(p[m])[0]; inner[m] |= (d < -.2) | ((d < .3) & (side < -.5))     # the round end of an arm inside its shoulder
    for k, o in pair.items():
        q = sheet[k] = Sheet(pictures[k], pictures[o]); them = laid(field, p, n, views[o], pictures[o], limb, tree, arms); mine = put[order.index(k)]; size = np.exp(views[k].v[3])
        tell("arm", [h.path.round(1).tolist() for h in field.hands]); drawn = gaussian_filter(binary_opening(gaussian_filter(np.abs(pictures[k].rgb-pictures[o].rgb).max(2), 1.) > .05, iterations=2).astype("f4"), .3*size); m = sleeve & (map_coordinates(drawn, [them[0][:, 1]-.5, them[0][:, 0]-.5], order=1, mode="nearest") > .15); # beside the arm the two are one, and the bare one knows what is there
        cut = f[(some := m[f]).any(1) & ~some.all(1)]; twice = np.unique(cut[~m[cut]]); name = np.arange(len(p)); name[twice] = len(p)+np.arange(len(twice)); f = np.where((some.any(1) & ~some.all(1))[:, None], name[f], f)      # no facet has corners in both, so the ones along the seam are there twice
        put = [tuple(np.concatenate((a, a[twice])) for a in one) for one in put]; mine = put[order.index(k)]; them = them[0], np.r_[them[1], mine[1][len(p):]], np.r_[them[2], mine[2][len(p):]]; over_ = np.concatenate((them[0], them[0][twice])); them = over_, *them[1:]; m = np.r_[m, np.ones(len(twice), bool)]
        p, n, piece, inner, arms, limb, sleeve = (np.concatenate((a, a[twice])) for a in (p, n, piece, inner, arms, limb, sleeve)); real = [np.concatenate((a, a[twice])) for a in real]; put[order.index(k)] = tuple(np.where(m[:, None] if a.ndim > 1 else m, b+[q.start, 0] if a.ndim > 1 else b, a).astype("f4") for a, b in zip(mine, them))
    some = [k for k in order if k in flatly and (pictures[k].close or not heads)]; some = list(dict.fromkeys(min(some, key=lambda k: abs(turned(side_now(views[k])-a))) for a in (0, 90, 180, -90)))      # loose hair as the four that show it best have it, in the same order every time
    tell("laid"); hair = [(order.index(k), *q) for k, q in zip(some, POOL.map(lambda k: strands(field, *real, views[k], pictures[k], fringe, found["face"], others=[(views[o], pictures[o]) for o in order if o in flatly and pictures[o].close == pictures[k].close]), some)) if q]; tell("strands", [len(q[1]) for q in hair])
    size = np.array([[sheet[k].wide, sheet[k].tall] for k in order], float); total = len(p)+sum(len(q[1]) for q in hair)+(0 if glasses is None else len(glasses[0])); seen = np.zeros((total, len(order)), SEEN); code = lambda u, j: np.clip((u/size[j]+.5)/2*65535+.5, 0, 65534)
    light = lambda c: np.where(c < .04045, c/12.92, ((c+.055)/1.055)**2.4).astype("f4"); full = list(POOL.map(lambda k: grown(sheet[k].rgb, sheet[k].mask > .5, 1.6), order)); even = list(POOL.map(lambda j: evened(light(full[j]), sheet[order[j]].away, np.exp(views[order[j]].v[3])) if pictures[order[j]].over is None else np.ones((STEPS, 3), "f4"), range(len(order))))      # what was drawn over has even light already
    def shade(j, u): k = order[j]; q = [u[:, 1]-.5, u[:, 0]-.5]; deep = -map_coordinates(sheet[k].away, q, order=1, mode="nearest")/np.exp(views[k].v[3]); return np.stack([map_coordinates(lit[j][..., a], q, order=1, mode="nearest")*np.interp(deep, np.arange(STEPS)*.2+.1, even[j][:, a]) for a in range(3)], 1).astype("f4")
    lit = list(POOL.map(light, full)); every = list(POOL.map(lambda j: shade(j, put[j][0]), range(len(order)))); W = owned(p, n, put, [np.sqrt(a) for a in every], list(POOL.map(lambda j: -map_coordinates(sheet[order[j]].away, [put[j][0][:, 1]-.5, put[j][0][:, 0]-.5], order=1, mode="nearest")/np.exp(views[order[j]].v[3]), range(len(order)))), order, pictures, views, np.where(sleeve, 2, piece == 1), heads, inner, found["face"], found["marks"], tell); shows = list(put); onward(p, n, piece, W, put, [(views[k], sheet[k]) for k in order], inner); low = np.zeros(len(p)); bright = []
    if found["face"] is not None and heads:                              # under a chin every picture shows its own bright edge and nothing more, so that is plain skin
        c, chin = found["face"].mean(0), found["face"][:, 2].min(); i = np.flatnonzero((piece == 0) & (p[:, 2] > chin-5) & (p[:, 2] < chin+4) & (np.abs(p[:, 0]-c[0]) < 9) & (p[:, 1] < c[1]+11)); d, j = cKDTree(p[i]).query(p[i], 200, workers=-1); down = -(n[i][j, 2]*np.exp(-(d/.9)**2)).sum(1)/np.exp(-(d/.9)**2).sum(1)
        low[i] = smooth(.25, .6, down)*smooth(chin-5, chin-3.5, p[i, 2])*(1-smooth(chin+2.5, chin+4, p[i, 2]))*(1-smooth(c[1]+8, c[1]+11, p[i, 1])); bright.append((i[low[i] > 0], 2.5, None))
        i = np.flatnonzero((piece == 0) & (p[:, 2] > chin-7) & (p[:, 2] < chin+2) & (np.abs(p[:, 0]-c[0]) < 9) & (p[:, 1] < c[1]+13)); on = [j for j in range(len(order)) if len(i) and W[i, j].max() > .02]      # and the light round a chin is not a line across the neck behind it
        if on:
            d, near = cKDTree(p[i]).query(p[i], min(200, len(i)), workers=-1); d = np.exp(-(d/.9)**2); d /= d.sum(1, keepdims=True); had = W[i].sum(1)
            for j, far in zip(on, POOL.map(lambda j: brink(p, views[order[j]], p[i], below=True), on)): W[i, j] *= (smooth(.6, 2.2, far)[near]*d).sum(1)
            kept = np.maximum(W[i].sum(1)/np.maximum(had, 1e-6), 1e-3); kept[had < 1e-3] = 1; W[i] /= kept[:, None]; low[i] = np.maximum(low[i], 1-kept); bright[0] = np.union1d(bright[0][0], i[kept < .999]), 2.5, None
    if field.legs is not None: i = np.flatnonzero((piece == 0) & (p[:, 2] < field.hip)); far = field.facing(p[i], n[i])*(1-np.max([a[1][i]*smooth(.2, .5, a[2][i]) for a in shows], 0)); low[i] = np.maximum(low[i], far); bright.append((i[far > 0], 4.5, None))      # nor does one show all of the inside of a leg
    W *= (1-low)[:, None].astype("f4")
    raw, there = list(every), np.linalg.norm(real[0]-p, axis=1) < .02      # as they were drawn, where they show the place itself
    share = W.sum(0)/max(W.sum(), 1); tell("owned", [(k, round(float(s), 3)) for k, s in zip(order, share) if s > .001])
    used = np.flatnonzero(share > .001); told = [j for j, k in enumerate(order) if k in flatly and pictures[k].close]; mended = None if found["face"] is None or len(told) < 3 else one_light(p, n, piece, W, every, put, told, found["face"], [None if pictures[k].glass is None else map_coordinates(pictures[k].glass.astype("f4"), [put[j][0][:, 1]-.5, put[j][0][:, 0]-.5], order=1) for j, k in enumerate(order)], tell=tell)
    if mended is not None:
        on, much, steps = mended; dark = lambda c: np.where(c < .0031308, c*12.92, 1.055*np.maximum(c, 1e-6)**(1/2.4)-.055).astype("f4")
        for j in (j for j in used if j in steps): m = put[j][1][on] > .1; lit[j] = repainted(lit[j], put[j][0][on][m], steps[j][m], much[m], np.exp(views[order[j]].v[3])); full[j] = np.clip(dark(lit[j]), 0, 1); lit[j] = light(full[j]); every[j] = shade(j, put[j][0])
    meet = [(a, b) for x, a in enumerate(used) for b in used[x+1:] if ((W[:, a] > .1) & (W[:, b] > .1)).sum() > 200 and (abs(turned(side_now(views[order[a]])-side_now(views[order[b]]))) < 65 if order[a] in flatly and order[b] in flatly else views[order[a]].eye @ views[order[b]].eye > .4)]; tell("meet", len(meet)); even_out = Level(p, n); moves = [np.zeros_like(put[j][0]) for j in range(len(order))]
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
    dim, plain = even_out.shine(shown, every, [(a[1] > .6) & (a[2] > .3) for a in put]); dim[W.sum(1) < .5] = 1; gain = even_out.agreed(W[:, used], [every[j].sum(1) for j in used], [(put[j][1] > .5) & (put[j][2] > .3) for j in used], piece); shown *= (gain*W[:, used]).sum(1)[:, None]/np.maximum(W[:, used].sum(1), 1e-6)[:, None]; tell("gain", np.quantile(gain, [.02, .5, .98]).round(2)); every_ = np.ones((len(p), len(order)), "f4"); every_[:, used] = gain; tell("shine", round(float((dim < .8).mean()), 3))
    for j, (u, *_) in enumerate(put): u += moves[j]; seen["see"][:len(p), j] = np.round(np.clip(dim*every_[:, j]/LIT, 0, 1)*255); seen["at"][:len(p), j] = code(u, j); seen["face"][:len(p), j] = np.round(255*W[:, j])
    # one coat for what no picture sees
    ok = (W.sum(1) > .5) & ~inner; colour = np.where(ok[:, None], plain*((shown.sum(1)*dim)/np.maximum(plain.sum(1), 1e-4))[:, None], 0).astype("f4")
    for k in np.unique(piece):                                         # each piece by what is seen of that piece
        src = np.flatnonzero(ok & (piece == k)); to = np.flatnonzero(~ok & (piece == k)); src = src[np.random.default_rng(0).permutation(len(src))[:150000]]
        if not len(to) or len(src) < 12: continue
        near = np.c_[p, 3*n]; cells = np.unique(np.floor(near[to]/1.5).astype(int), axis=0, return_inverse=True)[1].ravel(); many = np.bincount(cells); mid = np.stack([np.bincount(cells, near[to][:, c])/many for c in range(6)], 1); d, i = cKDTree(near[src]).query(mid, min(200, len(src)), workers=-1); told = np.median(colour[src][i], 1); d, i = cKDTree(mid).query(near[to], min(8, len(mid)), workers=-1); d, i = d.reshape(len(to), -1), i.reshape(len(to), -1); w = 1/(d+.5)**2; colour[to] = (told[i]*w[..., None]).sum(1)/w.sum(1, keepdims=True)      # what is usual near there, for no picture shows it
    edge = visage.jawline(*real, piece, inner, found["face"], [(raw[j], there*smooth(.4, .8, put[j][1])*smooth(.1, .8, put[j][2])*smooth(.4, 1., -map_coordinates(sheet[k].away, [put[j][0][:, 1]-.5, put[j][0][:, 0]-.5], order=1, mode="nearest")/np.exp(views[k].v[3]))) for j, k in enumerate(order) if k in flatly and pictures[k].close], colour, tell, about=visage.beside(*real, found["marks"], pictures, views)) if found["face"] is not None and heads else None
    if edge is not None: under = np.zeros(len(p)); under[edge[0]] = edge[3]; bright.insert(1, (bright[0][0], 2.5, under))      # below the line of a jaw it is as dark as the neck, not as light as the cheek
    for i, reach, below in bright:
        if not len(i): continue
        src = np.flatnonzero((piece == 0) & (low == 0) & ok & (p[:, 2] > p[i, 2].min()-3) & (p[:, 2] < p[i, 2].max()+3) & (p[:, 1] < p[i, 1].max()+2)); d, j = cKDTree(p[i]).query(p[src]); src = src[(d < reach) & (True if below is None else (p[src, 2] < p[i[j], 2]-.2) & (below[src] > .9))]; much = colour[src].sum(1); src = src[much < (1.15 if reach > 3 else .95 if below is None else .88)*np.median(much)] if len(src) else src      # what glows beside it is an edge too
        if len(src) > 50: at = np.unique(np.floor(p[i]/.8).astype(int), axis=0, return_inverse=True)[1].ravel(); many = np.bincount(at); mid = np.stack([np.bincount(at, p[i, a])/many for a in range(3)], 1); g = np.exp(-(((mid[:, None]-p[src[::4]])**2).sum(2))/2.5**2)+1e-9; tone = (g @ colour[src[::4]])/g.sum(1, keepdims=True); d, j = cKDTree(mid).query(p[i], min(8, len(mid)), workers=-1); w = np.exp(-(d.reshape(len(i), -1)/.9)**2)+1e-6; new = (tone[j.reshape(len(i), -1)]*w[..., None]).sum(1)/w.sum(1, keepdims=True); colour[i] = new if below is None else colour[i]+(new-colour[i])*below[i, None]
    if edge is not None: i, much, tone, _ = edge; colour[i] += (tone-colour[i])*much[:, None]; seen["face"][i] = np.round(seen["face"][i]*(1-much)[:, None])
    def coat(k, u): j = order.index(k); q = [u[:, 1]-.5, u[:, 0]-.5]; deep = -map_coordinates(sheet[k].away, q, order=1, mode="nearest")/np.exp(views[k].v[3]); return np.stack([map_coordinates(light(full[j][..., a]), q, order=1, mode="nearest")*np.maximum(np.interp(deep, np.arange(STEPS)*.2+.1, even[j][:, a]), .3) for a in range(3)], 1)
    alone = []
    for hand in field.hands: i = np.flatnonzero((piece == 2) & hand.past(p)[1]); colour[i] = hand.paint(p[i], n[i], coat); alone.append(i)      # these wear their own colours, from any side
    colour = np.maximum(colour, 1e-4); seen["own"][:len(p)][inner] = -127
    for i in alone: seen["own"][i] = -127
    if found["face"] is not None: far = cKDTree(found["face"]).query(p)[0]; i = np.flatnonzero((piece == 0) & (far < 7)); seen["own"][i, 0, 1] = np.round(127*hollow(p[i], n[i])*(1-smooth(3, 6.5, far[i])))
    P, N, F, C, at = [real[0]], [real[1]], [f], [colour], len(p)
    stiff = 0 if glasses is None else len(glasses[0]); above = colour[(piece == 0) & (p[:, 2] > found["face"][:, 2].max()+4)] if found["face"] is not None and hair else []
    if len(above) > 500:                                                 # loose hair is as light as the lightest locks it comes from, and never lighter
        shine = above.mean(1); one = np.median(above[shine > np.quantile(shine, .8)], 0); full_ = np.quantile(np.concatenate([light(q[4]).mean(1) for q in hair]), .9); back_ = lambda c: np.where(c < .0031308, 12.92*c, 1.055*np.maximum(c, 1e-6)**(1/2.4)-.055).astype("f4"); hair = [(*q[:4], back_(np.clip(light(q[4]).mean(1, keepdims=True)/full_, 0, 1)*one)) for q in hair]
    for _, v, w, tri, tone in [*hair, *([(0, *glasses)] if stiff else [])]: seen["own"][at:at+len(v)] = -127; P.append(v); N.append(w); F.append(tri+at); C.append(light(tone)); at += len(v)
    coats = []
    for j, k in enumerate(order): e = -sheet[k].away/(2.6*np.exp(views[k].v[3])); e[int(sheet[k].floor or 1e9):] = 1; coats.append(np.uint8(np.dstack((full[j], np.sign(e)*np.sqrt(np.minimum(np.abs(e), 1))*.5+.5))*255+.5))
    start = np.array([[-side_now(views[k]), np.exp(views[k].v[3]), *size[j]] for j, k in enumerate(order)], "f4"); even = np.stack([np.pad(e, ((0, 0), (0, 1))) for e in even]).astype("f4"); differ = differing(p, n, put, order, pictures, views, sheet, field.low if heads else None); [differ[k].update(side=round(side_now(views[k]), 1)) for k in order]
    share = seen["face"].sum(0, dtype=float); some = np.sort(np.argsort(-share, kind="stable")[:min(MOST, max(4, int((share > 0).sum())))]); tell("worn", len(some), "of", len(order)); seen, start, even, coats = seen[:, some], start[some], even[some].reshape(-1, 4), [coats[j] for j in some]      # only what it wears goes with it
    return dict(p=np.concatenate(P).astype("f4"), n=np.concatenate(N).astype("f4"), f=np.concatenate(F).astype("u4"), colour=np.concatenate(C).astype("f4"), seen=seen, start=start, even=even, rings=np.array([len(some), 0, 0, stiff]), skin=len(p), piece=piece, differ=differ, face=found["face"] if found["face"] is not None else np.zeros((0, 3)), limbs=limbs), coats, order, found, field


def onward(p, n, piece, W, put, seen_by, inner, most=9.):
    """What no picture shows goes on from what lies beside it, as in a mirror held at its edge: no bare patch, and no line where it begins."""
    for k in np.unique(piece):
        if k in (2, 4): continue
        have = np.flatnonzero((piece == k) & (W.sum(1) > .5)); need = np.flatnonzero((piece == k) & (W.sum(1) <= .5))
        if len(have) < 200 or not len(need): continue
        tree = cKDTree(np.c_[p[have], 1.5*n[have]]); d, i = tree.query(np.c_[p[need], 1.5*n[need]], 24, distance_upper_bound=most, workers=-1); ok = np.isfinite(d[:, 0]); need, d, i = need[ok], d[ok], i[ok]
        if not len(need): continue
        w = np.where(np.isfinite(d), np.exp(-(d-d[:, :1])/(.15+.12*d[:, :1])), 0); i = np.minimum(i, len(have)-1); w /= w.sum(1, keepdims=True); edge = (p[have][i]*w[..., None]).sum(1); over = 2*edge-p[need]
        d, i = cKDTree(p[have]).query(over, 12, workers=-1); flat = (n[have][i]*n[need][:, None]).sum(2) > -.2; w = np.exp(-(d/(d[:, :1]+.15))**2)*(flat+1e-3); w /= w.sum(1, keepdims=True); p[need] = (p[have][i]*w[..., None]).sum(1); n[need] = (n[have][i]*w[..., None]).sum(1); n[need] /= np.maximum(np.linalg.norm(n[need], axis=1, keepdims=True), 1e-6); V = (W[have][i]*w[..., None]).sum(1); W[need] = V/np.maximum(V.sum(1, keepdims=True), 1e-6); inner[need] = False
        for j, (view, q) in enumerate(seen_by):
            u, see, square = put[j]; u, see, square = (np.array(a) for a in (u, see, square)); u[need] = (u[have][i]*w[..., None]).sum(1); see[need] = (see[have][i]*w).sum(1); square[need] = (square[have][i]*w).sum(1); put[j] = u, see, square


def closed(q, view, shoulders):
    """A jacket drawn without its arms has open armholes. Under a raised arm there is none: the cloth round it goes on over it."""
    size = np.exp(view.v[3]); own = distance_transform_edt(q.mask > .5)/size
    for at in shoulders:
        c = q.on(view(at[None]))[0]; r = int(12*size); y0, x0 = max(0, int(c[1])-r), max(0, int(c[0])-r); box = slice(y0, y0+3*r), slice(x0, x0+2*r); a = q.rgb[box].mean(2); s = max(.8, .1*size); line = np.hypot(*np.gradient(gaussian_filter(a, s)))*size; deep = own[box] > .5; deep[2*r:] = False; m = deep & (line < 1.3*np.median(line[deep]))
        y, x = np.mgrid[:a.shape[0], :a.shape[1]]; near = np.hypot(x+x0-c[0], y+y0-c[1])/size; m = binary_opening(m, iterations=max(1, round(.35*size))); name, n = label(m); best = None
        for i in range(1, n+1):
            one = name == i; area = one.sum()/size**2
            if not 25 < area < 260 or near[one].min() > 3: continue
            v = np.cov(np.stack((x[one], y[one])))/size**2; full = area/(4*np.pi*np.sqrt(max(np.linalg.det(v), 1e-6)))      # 1 for an oval
            if full > .9 and (best is None or area > best[0]): best = area, one
        if best is None: continue
        far = distance_transform_edt(~binary_fill_holes(best[1]))/size; hole = far < 1.5; known = ~hole & (own[box] > .9); part = q.rgb[box].astype(float); base, sure = np.zeros_like(part), np.zeros(hole.shape)
        for s in (.3, .6, 1.2, 2.4, 5., 10.):                          # the broad light runs in from all round, the finest first
            w = gaussian_filter(known.astype(float), s*size); there = np.clip(w/.12, 0, 1)*(1-sure); base += there[..., None]*np.stack([gaussian_filter(part[..., j]*known, s*size) for j in range(3)], -1)/np.maximum(w, 1e-6)[..., None]; sure += there
        base = np.stack([gaussian_filter(np.where(known, part[..., j], base[..., j]/np.maximum(sure, 1e-6)), .5*size) for j in range(3)], -1); fine = part-np.stack([gaussian_filter(part[..., j], 1.2*size) for j in range(3)], -1); foot = np.flatnonzero(hole.any(1))[-1]; at = [np.clip(foot+1+(foot-y), 0, len(part)-1), x]; grain = map_coordinates(own[box], at, order=1) > 1; cloth = base+.8*np.stack([map_coordinates(fine[..., j], at, order=1) for j in range(3)], -1)*gaussian_filter(grain.astype(float), .4*size)[..., None]      # and the creases are those of the cloth below
        w = smooth(1.5, 1., far)[..., None]; q.rgb = q.rgb.copy(); q.rgb[box] = np.clip(part*(1-w)+cloth*w, 0, 1)


def glazed(field, eye, marks, views, pictures, tell):
    """Glasses as a thing of their own in front of the eyes, and the skin behind them painted in where a picture has them."""
    side = lambda k: abs(turned(side_now(views[k]))); some = [k for k in marks if np.exp(views[k].v[3])*eye[0]/3.5 > 14 and side(k) < 95]; g = spectacles.fit(eye, views, pictures, some, tell) if some else None
    if g is None: return None
    parts = spectacles.worn(g, field); tones = spectacles.coloured(g, parts, views, pictures)
    def clean(k):
        q = pictures[k]
        if side(k) > 100 or q.empty: return
        hole, q.glass = spectacles.drawn(g, views[k], q, k)
        if hole.any(): q.rgb = fill(q.rgb.astype(float), hole, ~hole).astype("f4")
    list(POOL.map(clean, pictures)); P, N, F, C, at = [], [], [], [], 0
    for name, (p, n, f) in parts.items():
        for s in {"arm": (1,), "arm across": (-1,)}.get(name, (1, -1)): P.append(p*[s, 1, 1]); N.append(n*[s, 1, 1]); F.append(f[:, ::s]+at); C.append(tones[name]); at += len(p)
    return tuple(np.concatenate(a) for a in (P, N, F, C))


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
        k = height/TALL; o = made["out"]; piece = np.concatenate((o["piece"], np.full(len(o["p"])-o["skin"], 3))); piece[len(piece)-int(o["rings"][3]):] = 4; self.whole = bool((o["piece"] == 5).any()); self.string([Limb(l.name, dict(on=l.on), l.joints*k, l.radii*k) for l in o["limbs"]], height); self.scale = k
        c = self.coat = Coat(); c.pictures, c.start, c.even, c.rings = made["coats"], o["start"], o["even"], o["rings"]; p = o["p"]*np.float32(k); s = np.zeros((len(p), 6), "f4"); s[:, :3] = np.clip(o["colour"], 0, .97); s[:, 5] = -8
        self.rest = Figure(p, o["n"], s, o["f"].reshape(-1).astype("u4")); self.rest.alive = 0; [q.setflags(write=False) for q in (self.rest.positions, self.rest.normals, s, self.rest.corners)]
        self.still = np.array([[0, 0, .9*height, 0], [0, 0, .6*height, 0], [0, 0, 0, 1], [0, 0, 0, 1]], "f4"); self.rest.worn = SimpleNamespace(set=c, seen=o["seen"], cut=-1, features=0, still=self.still); self.skins = [dict(f=o["f"])]*2
        self.bind = made["bind"] if "bind" in made else self.tied(p, piece, made["field"], o["f"]); self.some = outer(p, self.bind, self.start[-1]); self.loose = bool(self.bind["loose"].max(initial=0) > 0)
        self.palms = self.facing(p[:o["skin"]], o["piece"]); self.stance = {"turns": self.at_ease()}; size = np.ptp(p[:o["skin"]], axis=0); self.pictures = []
        self.rest.join = self.joined(p, o["n"], piece, o["colour"], made["bare"]) if self.whole else None
        if "bind" not in made: self.unstretched(o, s, bool(made["field"].sleeves))
        self.report = dict(notes=[] if "head" in self.named else ["No joints of a person were found in these pictures, so it moves as one piece."], outline=1., width_m=round(float(size[0]), 3), depth_m=round(float(size[1]), 3), joints={l.name: len(l.joints) for l in self.limbs}, triangles=len(o["f"]))

    @staticmethod
    def sewn(colour, m):
        """Whether two kinds of thing meet round a shoulder, a bare arm and a shirt. They keep the line between them, where one cloth goes over into itself."""
        from scipy.cluster.vq import kmeans2
        c = colour[m]; c = c[c.sum(1) > .02]
        if len(c) < 200: return 0., None
        c = (c/c.sum(1, keepdims=True))[np.random.default_rng(0).permutation(len(c))[:8000]]; mid, which = kmeans2(c, 2, minit="++", seed=1); share = np.bincount(which, minlength=2)/len(c); return (float(smooth(.07, .15, np.linalg.norm(mid[0]-mid[1]))) if share.min() > .1 else 0.), mid

    def joined(self, p, n, piece, colour, bare, step=.7, reach=24., few=24):
        """What the GPU needs to let an arm that goes up go over into the trunk: round each shoulder how far places lie outside the arm and
        outside the trunk, and the broad colour of either. Where the two lay on each other no picture shows them, and they take that colour."""
        k = self.scale; arms = sorted((l for l in self.limbs if "arm" in l.name), key=lambda l: l.joints[0][0])
        if len(arms) != 2: return None
        mid = self.limbs[0].joints[-1][0]; many = int(2*reach/step)+1; low, joint, lift, way, grids, tones, tags, hid = [], [], [], [], [], [], np.zeros(len(p), "u1"), np.zeros(len(p)); tags[piece == 0] = 1; self.risen = {}; rng = np.random.default_rng(0)
        spots = lambda lo, count: lo+2*reach/(count-1)*np.stack(np.meshgrid(*[np.arange(count)]*3, indexing="ij"), -1).reshape(-1, 3); step = 2*reach/(many-1)
        for a, l in enumerate(arms):
            at = l.joints[0]/k; side = np.sign(l.joints[1][0]-l.joints[0][0]) or 1; lo = at-reach; tags[(piece == 5) & ((p[:, 0]-mid)*side > 0)] = a+2; near = [np.flatnonzero((tags == tag) & (np.abs(p/k-at) < reach+6).all(1)) for tag in (a+2, 1)]; pair = []
            for m, deep in zip(near, (10., 99.)): v, w = p[m]/k, n[m]; d, i = cKDTree(v).query(spots(lo, many), 8, workers=-1); g = 1/(d+.1)**2; g /= g.sum(1, keepdims=True); s = (((spots(lo, many)[:, None]-v[i])*w[i]).sum(2)*g).sum(1); pair.append(gaussian_filter((np.where(d[:, 0] > deep, 1., np.sign(s))*np.where(d[:, 0] < 1, np.abs(s), d[:, 0])).reshape((many,)*3), .7).astype("f4"))
            sewn, kinds = self.sewn(colour, np.concatenate(near)[np.linalg.norm(p[np.concatenate(near)]/k-at, axis=1) < 17])
            for m, other in zip(near, pair[::-1]):
                far = map_coordinates(other, ((p[m]/k-lo)/step).T, order=1, mode="nearest"); odd = np.zeros(len(m), bool)
                if sewn and other is pair[1]: c = colour[m]; much = c.sum(1); kind = cKDTree(kinds).query(c/np.maximum(much, 1e-4)[:, None])[1]; few_ = np.bincount(kind, minlength=2).argmin(); odd = ((kind == few_) & ((kind == few_).mean() < .3)) | (much < .4*np.median(much)); hid[m[odd]] = 1      # the edge of a shirt on the end of a bare arm is none of the arm's own
                seen = m[(far > 2.5) & ~odd]; seen = seen if len(seen) > 100 else m; seen = seen[rng.permutation(len(seen))[:20000]]; d, i = cKDTree(p[seen]/k).query(spots(lo, few), 80, workers=-1); g = np.exp(-((d-d[:, :1])/3.)**2); g /= g.sum(1, keepdims=True); paint = colour[seen][i]; g = g*(1+0*d if not sewn else np.exp(-(np.linalg.norm(paint-np.median(paint[:, :7], 1)[:, None], axis=2)/(.25*paint.mean((1, 2))[:, None]+1e-4))**2)); g /= g.sum(1, keepdims=True); light = np.log(np.maximum(colour[seen].sum(1), 1e-3)); light -= light[cKDTree(p[seen]/k).query(p[seen]/k, 40, workers=-1)[1]].mean(1); tones.append(np.c_[(paint*g[..., None]).sum(1), np.minimum(3*np.sqrt((light[i]**2*g).sum(1)), .5)])
                if other is pair[1] or not bare: hid[m] = np.maximum(hid[m], 1-smooth(.3, 2.5, far))
            grids += [g.ravel()*np.float32(k) for g in pair]; low.append([*(lo*k), 1/(step*k)]); joint.append([*l.joints[0], 14*k]); lift.append([-side*.35, 0, 1., 1.]); way.append([*((l.joints[1]-l.joints[0])/np.linalg.norm(l.joints[1]-l.joints[0])), sewn]); self.risen[l.name] = np.array(lift[-1][:3])
        bones = [self.start[self.order[0]+1]-1, *(self.start[self.named[l.name]] for l in arms), 0]
        return b"".join((np.array([*low, *joint, *lift, *way], "f4").tobytes(), np.array([[many]*3+[few], bones], np.int32).tobytes(), *(g.astype("f4").tobytes() for g in (*grids, *tones)))), tags | (np.round(hid*63).astype("u1") << 2)*(tags > 0)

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

    def unstretched(self, o, s, whole=False):
        """Skin that a raised arm pulls out of the armpit was never in a picture. It wears the plain colour of what lies around it."""
        arms = [self.start[self.named[l.name]] for l in self.limbs if "arm" in l.name]
        if not arms or o["seen"].shape[1] < 4: return
        if whole: o["seen"]["see"][:, :4] &= 254; return      # nothing is pulled where the arms are things of their own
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
        k = self.scale; body = field.piece(-1); own = (piece == 0) | (piece == 2) | (piece == 5); q = p[own]; b = Binding(self, lambda at, h: np.where(np.abs(field.apart(at/k, True)) < .5*field.body[0].h, 9., body(at/k))*k, q.min(0), q.max(0), cells=170); W = np.zeros((len(p), self.start[-1]), "f4"); W[own] = b.weights(q)
        for l in field.arms:                                           # past the shoulder an arm moves by itself, and nothing else goes with it
            i = self.named[l.name]; mine = slice(self.start[i], self.start[i+1]); d, u = l.near(p/k); W[:, mine] *= np.where(piece == 0, 1-smooth(.045, .08, np.linalg.norm(p/k-l.joints[0], axis=1)/TALL), 1)[:, None]; o = np.flatnonzero(piece == 2); o = o[d[o] == np.min([a.near(p[o]/k)[0] for a in field.arms], 0)]; keep = W[o, mine].copy(); W[o] *= 1-smooth(.2, .55, u[o])[:, None]; W[o, mine] = keep; none = o[W[o].sum(1) < 1e-3]; W[none, self.start[i]+np.minimum(u[none].astype(int), mine.stop-mine.start-1)] = 1
        if field.sleeves:                                              # each arm by itself, and nothing of the trunk with it
            arm = {a.name: slice(self.start[self.named[a.name]], self.start[self.named[a.name]+1]) for a in field.sleeves}; every = np.concatenate([np.arange(s.start, s.stop) for s in arm.values()]); rest = piece == 0; W[np.ix_(rest, every)] = 0; W[rest & (W.sum(1) < 1e-3), self.start[self.named["body"]+1]-1] = 1
            for a in field.sleeves:
                s = arm[a.name]; m = np.flatnonzero((piece == 5) & ((p[:, 0]/k-field.trunk[0])*a.side > 0)); X = W[m, s.start:s.stop]; X[X.sum(1) < 1e-3, 0] = 1; X /= X.sum(1, keepdims=True); t = smooth(.6, .8, (p[m]/k-a.at) @ a.way/a.long)[:, None]; X *= t; X[:, 0] += 1-t[:, 0]; W[m] = 0; W[m, s.start:s.stop] = X
        for hand in field.hands: i = np.flatnonzero((piece == 2) & hand.past(p/k)[1]); w = smooth(hand.START, hand.START+2, hand.past(p[i]/k)[0])[:, None]; W[i] *= 1-w; W[i, self.start[self.named[hand.name]]+2] += w[:, 0]
        W[own] = np.where((t := W[own].sum(1, keepdims=True)) > 1e-3, W[own]/np.maximum(t, 1e-3), np.eye(W.shape[1])[self.start[self.named["body"]]]); W = self.eased(p, W, f, own) if len(field.arms) else W; loose, fall, apart_ = (np.zeros(len(p), "f4") for _ in range(3)); m = piece == 1
        if m.any():
            low = p[m][:, 2]; hip = field.hip*k; down = np.clip((hip-low)/max(hip-low.min(), 1e-6), 0, 1); give = .5*smooth(0, .35, down); top = b.weights(p[m]); W[m, self.start[self.named["body"]]] = 1-give; mid = np.mean([self.limbs[self.named[n]].joints[0][0] for n in ("left_leg", "right_leg")]); left = smooth(-.05, .05, (p[m][:, 0]-mid)/self.height)
            i = np.flatnonzero(m); W[i, self.start[self.named["left_leg"]]] = give*left; W[i, self.start[self.named["right_leg"]]] = give*(1-left); hold = (1-smooth(.02, .3, down))[:, None]; top[:, [q for n in ("left_arm", "right_arm") if n in self.named for q in range(self.start[self.named[n]], self.start[self.named[n]+1])]] = 0; W[m] = hold*top/np.maximum(top.sum(1, keepdims=True), 1e-3)+(1-hold)*W[m]; loose[m] = .7*down**1.5; fall[m] = np.maximum(hip-low, 0)
        m = piece == 6
        if m.any(): z = p[m][:, 2]; W[m] = np.eye(W.shape[1], dtype=W.dtype)[self.start[self.named.get("head", 0)]]; fall[m] = z.max()-z; loose[m] = .85*smooth(0, .5, fall[m]/max(np.ptp(z), 1e-6))      # hair that hangs goes with the head and swings
        m = piece == 3
        if m.any():                                                    # a whole lock goes with its root, whatever its end hangs over
            d, j = cKDTree(p[~m]).query(p[m], 6, workers=-1); w = 1/(d+.004*self.height)**2; w /= w.sum(1, keepdims=True); own = np.flatnonzero(~m)[j]; at = np.cumsum(m)-1; e = at[f[m[f].all(1)]]; lock = connected_components(csr_matrix((np.ones(2*len(e), "f4"), (e[:, :2].ravel("F"), e[:, 1:].ravel("F"))), (len(d), len(d))), False)[1]
            near = np.argsort(d[:, 0], kind="stable"); first = np.unique(lock[near], return_index=True)[1]; root = near[first][lock]; W[m] = (W[own[root]]*w[root][..., None]).sum(1); q = p[m]; far = np.linalg.norm(q-q[root], axis=1); fall[m] = np.maximum(q[root, 2]-q[:, 2], .3*far); apart_[m] = (lock*.618) % 1; loose[m] = np.minimum((loose[own[root]]*w[root]).sum(1)+.75*smooth(0, .05, far/self.height)*smooth(.001, .01, d[:, 0]/self.height), .9)
        if (piece == 4).any(): W[piece == 4] = np.eye(W.shape[1], dtype=W.dtype)[self.start[self.named.get("head", 0)]]      # glasses
        return b.bind(p, W, loose=loose, fall=fall, own=apart_)

    def mesh(self, pose=None, t=0., life=0., lit=False, do=(), coarse=False, heading=None, wind=None, carry=None):
        """The figure at time t: awake, doing its moves, its joints turned by `pose`. It carries the light of its pictures."""
        if self.loose and (do or life or carry or wind is not None or isinstance(pose, (list, tuple))): late, air, R, T = self.trailing(t, do, pose, life, heading, wind, carry)
        else: (R, T), late, air = self.standing(t, do, pose, life, heading), None, None
        broad = {}
        if self.rest.join is not None:                                 # an arm that goes up takes its shoulder with it
            T = np.array(T); C = R[self.start[self.order[0]+1]-1]
            for l in self.limbs:
                if "arm" not in l.name: continue
                i = self.named[l.name]; s = slice(self.start[i], self.start[i+1]); a = l.joints[1]-l.joints[0]; d = C.T @ R[s.start] @ a; high, was = (np.degrees(np.arccos(np.clip(-v[2]/np.linalg.norm(v), -1, 1))) for v in (d, a))
                rise = .017*self.height*smooth(45., 150., high); T[s] += C @ self.risen[l.name]*rise; up_ = smooth(4., 60., high-was); broad[s.start] = .048*self.height*up_, rise, up_
        trunk = self.order[0]; swell = np.zeros(len(R)); swell[self.start[trunk]:self.start[trunk+1]] = .003*self.height*life*(.5+.5*np.sin(1.9*t))/max(np.median(self.limbs[trunk].wide), 1e-6)
        B = self.told(t, R, T, late, swell, air, life)
        for b, v in broad.items(): B[b, 13, 1:] = v
        out = Bent(self.rest, self.bind, B, self.some); out.joints = self.places(R, T); bones = (self.start[self.named["head"]] if "head" in self.named else 0, self.start[trunk+1]-1); turns = np.array(self.still)
        for i, b in enumerate(bones): turns[i, :3] = R[b] @ self.still[i, :3]+T[b]; turns[2+i] = Rotation.from_matrix(R[b]).as_quat()
        up = [0., 0.]
        for l in self.limbs:                                           # how far each arm is raised off the body
            if "arm" in l.name: d = R[self.start[trunk]].T @ R[self.start[self.named[l.name]]] @ (l.joints[1]-l.joints[0]); up[int(l.joints[0][0] > self.limbs[0].joints[-1][0])] = smooth(30., 65., np.degrees(np.arccos(np.clip(-d[2]/np.linalg.norm(d), -1, 1))))
        turns[1, 3] = np.round(up[0]*100)+.99*up[1]
        still = np.ones(len(R), bool)
        for l in self.limbs:
            if l.name in self.stance["turns"]: i = self.named[l.name]; still[self.start[i]:self.start[i+1]] = False      # arms that hang since they were taken: what they hid is left out for good
        swing = max((R[still].transpose(0, 2, 1) @ R[bones[1]]).trace(axis1=1, axis2=2).min(), -1); turns[0, 3] = smooth(.05, .2, np.arccos(np.clip((swing-1)/2, -1, 1))); out.turned = turns; return out
