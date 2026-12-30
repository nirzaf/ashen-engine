"""A figure from pictures taken all round it.

One law: every picture is the truth from where it was taken. The outlines of all of them hold the solid between
them, and what each one shows lies on that solid. Seen from where a picture was taken the figure is that picture,
and in between two it goes from the one to the other.

A folder of pictures is all it takes. Whole pictures show the figure from top to toe, close ones the top of it.
Ashen works out where each was taken from, lays them on each other and says which side it has not seen."""
from copy import copy
import ctypes as ct
from functools import partial
import re
from types import SimpleNamespace
import warnings

import numpy as np
from PIL import Image, ImageOps
from scipy.ndimage import binary_closing, binary_erosion, binary_opening, distance_transform_edt, binary_fill_holes, binary_propagation, gaussian_filter, gaussian_filter1d, grey_closing, grey_dilation, grey_erosion, binary_dilation, label, map_coordinates, maximum_filter, median_filter, minimum_filter
from scipy.sparse import csr_matrix, diags, identity
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.sparse.linalg import cg
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from . import collar, daylit, drape, eyes, hairdo, kit, knobs, lugs, muscles, photo_hands, skull, spectacles, stance, strips, torso, visage
from .bones import BIND, Bent, Binding, Limb, Skeleton, outer, split, told
from .crew import each, hands
from .match import View, seat
from .place import fill, native, notice, strands_through
from .schema import Problem
from .sculpt import Figure
from .threads import batches, together

MOST = 40                                        # pictures a figure can wear. Four more show raised arms: coreWornMost in Core.metal and wornMost in Core.mm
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
        if said is None or abs(turned(a-said)) < 60 or re.fullmatch(r"(?:close-)?(?:left|right)-\d{1,3}", name): return turned(a)
    return said


class Picture:
    """One of them: its dots, its outline and the side it was taken from."""
    glass = None                                     # what it shows through glasses
    tip = 0.                                         # how far from above it was taken
    laid = frozenset()                               # which of its arms are laid on those of the others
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
        self.ends = tuple(not self.close and not own[:, s].any() for s in (slice(0, 3), slice(-3, None)))      # whether all of it lies inside the left border and the right one
        self.away = distance_transform_edt(~own)-distance_transform_edt(own)                              # pixels beyond the outline, less than nothing inside
        soft = gaussian_filter(self.away, 1.5); gy, gx = np.gradient(soft); y, x = np.nonzero(own & ~binary_erosion(own, border_value=1)); keep = (x > 3) & (x < self.wide-4) & (y > 3) & (y < self.tall-4); y, x = y[keep], x[keep]
        n = np.stack((gx[y, x], gy[y, x]), 1); n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-6); self.rim, self.way = np.stack((x+.5, y+.5), 1)-n*self.away[y, x][:, None], n


    def between_strands(self):
        """What looks like the backdrop and is open to it is backdrop: between loose hairs an outline is seldom right."""
        own = self.mask > .5; H = np.flatnonzero(own.any(1)); H = H[-1]-H[0]+1; far = distance_transform_edt(~own) > .014*H; s = .03*H; w = gaussian_filter(far.astype("f4"), s)+1e-5; bg = np.stack([gaussian_filter(self.rgb[..., j]*far, s)/w for j in range(3)], -1)
        like = (np.linalg.norm(gaussian_filter(self.rgb, (.7, .7, 0))-bg, axis=-1) < .13) & (w > .02)
        held = [v for k, v in self.body.items() if "hand" in k or "wrist" in k]      # a hand in the shade is as light as a grey wall, and only its tint tells the two apart
        if len(held) and np.median(bg.mean(2)) > .25: y, x = np.nonzero(own & like); on = cKDTree(np.array(held)).query(np.stack((x, y), 1), distance_upper_bound=.13*H)[0] < .13*H; y, x = y[on], x[on]; tint = gaussian_filter(self.rgb, (.7, .7, 0))[y, x]-bg[y, x]; like[y, x] = np.linalg.norm(tint-tint.mean(1, keepdims=True), axis=1) < .05
        take = binary_propagation(~own, mask=~own | like) & own
        if take.sum() < .012*own.sum(): self.mask = np.where(take, 0, self.mask).astype("f4")      # any more of it, and colour does not tell the two apart

    def under_strays(self, view):
        """A hair that stands off in an arc fences in a bit of backdrop, and the glow round a figure keeps it from looking like one. Held against the hair behind it, it still is."""
        size = np.exp(view.v[3])      # a centimetre in dots
        own = self.mask > .5; deep = distance_transform_edt(own); out = distance_transform_edt(~own) > size
        def usual(m, s): w = gaussian_filter(m.astype("f4"), s)+1e-6; return np.stack([gaussian_filter(self.rgb[..., j]*m, s)/w for j in range(3)], -1)
        back, hair = usual(out, 1.2*size), usual((deep > size) & (deep < 2.5*size), .8*size); way = hair-back; far = np.linalg.norm(way, axis=2); off = gaussian_filter(self.rgb, (.7, .7, 0))-back; part = (off*way).sum(2)/np.maximum(far, 1e-3)**2; odd = np.linalg.norm(off-part[..., None]*way, axis=2)
        dim = own & (deep < 1.6*size) & (np.abs(part) < .42) & (far > .4) & (odd < .2); full = own & ~dim; hairs = full & ~(distance_transform_edt(~(distance_transform_edt(full) > .07*size)) < .1*size); take = binary_propagation(~own, mask=~own | dim | hairs) & dim; take = binary_opening(take, iterations=max(1, round(.04*size)))
        parts, many = label(take); rim = take & ~binary_erosion(take); count = lambda m: np.bincount(parts[m], minlength=many+1)[1:]; mean = np.r_[0, np.bincount(parts.ravel(), part.ravel()*take.ravel(), many+1)[1:]/np.maximum(count(take), 1)]; ridge = maximum_filter(part, 2*round(.12*size)+1) > np.maximum(mean, 0)[parts]+.1; bare = count(rim & (deep < .09*size) & ~ridge)/np.maximum(count(rim), 1); take &= np.r_[False, bare < .12][parts]      # a shadow under a nose has no hair before it
        if not take.any(): return
        self.mask = np.where(take, 0, self.mask).astype("f4"); own = self.mask > .5; self.away = distance_transform_edt(~own)-distance_transform_edt(own); self.solid = solid(self, view)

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


def hanging(joints):
    """The way each arm hangs, from the shoulder to beyond the hand. A picture drawn without arms says nothing of what lies there."""
    return [np.array([*(a := [np.array(joints[f"{s}_{j}_joint"], float) for j in ("shoulder_1", "forearm", "hand")]), a[2]+20*(a[2]-a[1])/np.linalg.norm(a[2]-a[1])]) for s in ("left", "right") if all(f"{s}_{j}_joint" in joints for j in ("shoulder_1", "forearm", "hand"))]


def shared(p, *some):
    """Which points all of some pictures can speak of: not the arms, for one drawn without them."""
    return np.all([clear(p, q.lost) >= 9 for q in some if q.lost], 0) if any(q.lost for q in some) else np.ones(len(p), bool)


def handless(q, view, hip):
    """Where a picture without arms knows better than the one it was drawn over. A hand held before the hips blurs where they end, and what the pictures did not agree on there was the hand."""
    if abs(view.turn[1][0]) < .7: return 1.
    y, x = np.mgrid[:q.give.shape[0], :q.give.shape[1]]*4.+1.5; o, d = view.line(q.off(np.c_[x.ravel(), y.ravel()])); p = o+((hip[0]-o[:, 0])/d[:, 0])[:, None]*d-hip
    return 1-(smooth(-34, -26, p[:, 2])*(1-smooth(20, 30, p[:, 2]))*(1-smooth(-3, 0, p[:, 1]))).reshape(q.give.shape).astype("f4")


def beyond(q, view, p):
    """How far points lie outside the outline of a picture, in centimetres. Past a side that cuts nothing off a whole figure there is none of it. Past any other border nothing is known."""
    u = q.on(view(p)); at = [u[..., 1]-.5, u[..., 0]-.5]; far = map_coordinates(q.solid, at, order=1, mode="nearest")/np.exp(view.v[3])
    if q.give is not None: far = far-map_coordinates(q.give, [a/4-.375 for a in at], order=1, mode="nearest")
    past = np.maximum(-u[..., 0], u[..., 0]-q.wide); far = far+np.maximum(past, 0)/np.exp(view.v[3])
    if q.lost is not None: far = np.where(clear(p, q.lost) < 9, -99., far)
    return np.where((past > 0) & ~np.where(u[..., 0] < 0, *q.ends) | (u[..., 1] > min(q.tall, q.floor or 1e9)), -99., far)


def rounded(grid, d, i, far, some, pictures, views):
    """What a few outlines hold is a body with a flat for every picture and a corner between each two. A round one touches every
    outline once and stays inside the corners: how far follows from the angle between the two and from how thick it is there."""
    full = d.reshape(grid.n) < 0; deep = distance_transform_edt(full)*grid.h; slope = np.stack(np.gradient(gaussian_filter(np.where(full, deep, -distance_transform_edt(~full)*grid.h), 1.5), grid.h), -1); p = grid.at[i]; at = p.copy(); R = np.full(len(i), .1)
    for _ in range(24): c = ((at-grid.lo)/grid.h-.5).T; R = np.maximum(R, map_coordinates(deep, c, order=1, mode="nearest")); g = np.stack([map_coordinates(slope[..., j], c, order=1, mode="nearest") for j in range(3)], 1); at += .6*g/np.maximum(np.linalg.norm(g, axis=1, keepdims=True), .3)
    def out(k):
        q, view = pictures[k], views[k]; s = np.exp(view.v[3]); u = q.on(view(p)); at = [u[:, 1]-.5, u[:, 0]-.5]; e = .25*s; look = lambda a, b: map_coordinates(q.solid, [at[0]+b*e, at[1]+a*e], order=1, mode="nearest"); x, y = look(1, 0)-look(-1, 0), look(0, 1)-look(0, -1); much = np.abs(x)/np.maximum(np.hypot(x, y), 1e-6); o = np.zeros((1, 3)); right = np.array([(view(o+e_)-view(o))[0, 0] for e_ in np.eye(3)[:2]]); return np.arctan2(right[1]*np.sign(x), right[0]*np.sign(x)), much
    way, much = (np.stack(v) for v in zip(*together(out, some))); far = np.stack(far); flat = np.where(far > -90, far/np.maximum(much, .3), -99.); a = far.argmax(0); n = np.arange(len(i)); turn = lambda v: np.abs((v+np.pi) % (2*np.pi)-np.pi); gap = turn(way-way[a, n]); beside = np.where((gap > .2) & (gap < 1.75) & (much > .3), flat, -99.); b = beside.argmax(0); most = np.where(turn(way-way[b, n]) > .2, beside, -99.).max(0); A, B = flat[a, n], beside[b, n]; half = np.maximum(gap[b, n]/2, .05)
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
            q, v = pictures[k], views[k]; size = np.exp(v.v[3]); q.solid = solid(q, v); some = cloud[shared(cloud, q)]; at, rim, way, e = edges(q, v, some, near); flat = np.abs(way[:, 0]); a, d, w = v(some[at]), -e*np.sign(way[:, 0]), flat**2/(1+(e/2.5)**2)
            if k in sure: m, px, trust = sure[k]; f = v(m); a, d, w = np.concatenate((a, f)), np.r_[d, (px-q.on(f))[:, 0]/size], np.r_[w, 3*trust]      # the face stays where it is
            y, x = np.mgrid[8:q.tall+16:16, 8:q.wide+16:16]; g = np.stack((x.ravel(), y.ravel()), 1); z = np.exp(-(((g[:, None, 0]-a[None, :, 0])/size/wide)**2+((g[:, None, 1]-a[None, :, 1])/size/tall)**2)/2)*w; s = (z @ d)/(z.sum(1)+3)*size
            old = np.zeros((*x.shape, 2)) if q.shift is None else q.shift; new = old.copy(); new[..., 0] += gaussian_filter(s.reshape(x.shape), 1.)
            if k in sure and q.close:                                    # a close face says to the millimetre where its picture lies, so the others come to it
                u = f+np.stack([map_coordinates(new[..., j], [f[:, 1]/16-.5, f[:, 0]/16-.5], order=1, mode="nearest") for j in (0, 1)], -1); w = np.exp(-((y[:, :1]-f[None, :, 1])/size/2.5)**2/2)*trust; new[..., 0] += (w @ (px-u)[:, 0]/(w.sum(1)+.02*trust.sum()))[:, None]
            return k, new
        for k, new in together(one, pictures): pictures[k].shift = new
        known = dict(zip(pictures, together(lambda k: grid.known(k, pictures[k], views[k]), pictures)))
    return known


def missed(pictures, views, grid, known, near, limit=None):
    """How far the outlines of pictures lie from those of what they hold together, in centimetres: half of each outline is nearer than that."""
    F = grid.both(list(known.values())); cloud = grid.skin(F if limit is None else np.maximum(F, limit))
    def one(k): _, _, way, e = edges(pictures[k], views[k], cloud, near); e = np.abs(e[np.abs(way[:, 0]) > .7]); return np.median(e) if len(e) else 0.
    return float(np.mean(together(one, pictures)))


def covered(pictures, views, grid, known, limit, floor, rounds=3, reach=5., tell=lambda *a: None):
    """Every picture shows something real all over. Where the solid falls short of one, others have cut it away: find how deep it would have to
    lie for them to mind the least, and have those give way there."""
    shell = (lambda F: F) if limit is None else (lambda F: np.maximum(F, limit))
    for r in range(rounds):
        F = shell(grid.both(list(known.values()))).reshape(grid.n); short = {}; shots = [(views[k], q, max(2, round(.35*np.exp(views[k].v[3])))) for k, q in pictures.items()]; met = dict(zip(pictures, traced(partial(grid.sample, F), shots, share=together)))
        def one(k):
            q, v = pictures[k], views[k]; size = np.exp(v.v[3]); step = max(2, round(.35*size)); u, P, cell, _ = met[k]; y, x = np.mgrid[step//2:q.tall:step, step//2:q.wide:step]; there = np.zeros(x.shape, bool); there[cell[:, 1], cell[:, 0]] = True; px = np.stack((x, y), 2)+.5; w = q.on(px); inside = map_coordinates(q.solid, [w[..., 1]-.5, w[..., 0]-.5], order=1, mode="nearest") < -.15*size
            m = inside & ~there; near = cKDTree(u).query(px[m]); ok = near[0] < reach*size; dot, P = px[m][ok], P[near[1][ok]]; short[k] = float(m.sum()/max(1, inside.sum()))
            if not len(dot): return np.zeros((0, 3))
            a, d = v.line(dot); t0 = ((P-a)*d).sum(1)/(d*d).sum(1); T = np.arange(-reach, reach+.1, .7); Q = a[:, None]+d[:, None]*(t0[:, None]+T/np.linalg.norm(d, axis=1)[:, None])[..., None]; cost = np.repeat(.03*np.abs(T)[None], len(Q), 0)
            for n in pictures: cost = cost+np.maximum(beyond(pictures[n], views[n], Q.reshape(-1, 3)).reshape(cost.shape), 0)*(n != k)
            best = Q[np.arange(len(Q)), cost.argmin(1)]; return best[(best[:, 2] > (floor[k] if isinstance(floor, dict) else floor)) & (cost.min(1) < 12)]
        P = np.concatenate(together(one, pictures)); tell("short", r, {k: round(v, 3) for k, v in short.items()})
        if len(P) < 20: break
        def way(k):
            q, v = pictures[k], views[k]; size = np.exp(v.v[3]); need = beyond(q, v, P)+.2; m = need > 0; g = np.zeros((q.tall//4+1, q.wide//4+1), "f4"); u = np.clip((q.on(v(P[m]))/4).astype(int), 0, [g.shape[1]-1, g.shape[0]-1]); np.maximum.at(g, (u[:, 1], u[:, 0]), need[m]); n = max(1, round(.35*size/4)); y, x = np.mgrid[-n:n+1, -n:n+1]
            return gaussian_filter(grey_dilation(g, footprint=x*x+y*y <= n*n+1), .8*n)
        for k, g in zip(pictures, together(way, pictures)): pictures[k].give = g if pictures[k].give is None else pictures[k].give+g
        known = dict(zip(pictures, together(lambda k: grid.known(k, pictures[k], views[k]), pictures)))
    return known


def jaw(pictures, views, grid, known, face, joints, tell=lambda *a: None):
    """A chin that a few pictures draw lower would hang as a shelf before the neck, and it shows from every other side. Under the mouth most of them decide."""
    if face is None or joints is None: return known
    mouth, neck = face[:, 2].min(), joints["neck_1_joint"]; p = grid.at; at = np.flatnonzero((p[:, 2] < mouth) & (p[:, 2] > neck[2]+4) & (np.abs(p[:, 0]-face[:, 0].mean()) < 7) & (p[:, 1] < neck[1]) & (p[:, 1] > face[:, 1].min()-1))
    own = {k: q.give for k, q in pictures.items()}
    for q in pictures.values(): q.give = None
    out = dict(zip(pictures, together(lambda k: beyond(pictures[k], views[k], p[at]), pictures))); cut = np.sum([a > .3 for a in out.values()], 0) >= max(3, .3*len(pictures)); tell("jaw", int(cut.sum()))
    for k, q in pictures.items():
        q.give = own[k]; m = cut & (out[k] > 0)
        if q.give is None or not m.any(): continue
        g = np.zeros(q.give.shape, "f4"); u = np.clip((q.on(views[k](p[at][m]))/4).astype(int), 0, [g.shape[1]-1, g.shape[0]-1]); g[u[:, 1], u[:, 0]] = 1; n = max(1, round(.4*np.exp(views[k].v[3])/4)); y, x = np.mgrid[-n:n+1, -n:n+1]
        q.give = q.give*(1-gaussian_filter(grey_dilation(g, footprint=x*x+y*y <= n*n+1), .4*n))
    return dict(zip(pictures, together(lambda k: grid.known(k, pictures[k], views[k]), pictures)))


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


PULL = 5.                                        # how much a side somebody named counts beside what half a face says itself


def faced(marks, trust, far, sides, rounds=40, stiff=(.12, .35, .12), loose=(.25, .5, .25), firm=400., level=None):
    """One face, seen in many pictures, and where each was taken from. What it looks like in the round is told by those that show both its eyes, if they go far enough round it. One from beside is called 90 by whoever drew it and may be 75: held to its name it would bend the face, and every other camera with it."""
    ahead = {k: q for k, q in marks.items() if k not in sides}; open_ = {k: q for k, q in ahead.items() if trust[k].min() >= .5}
    if len(ahead) < 4 or len(ahead) == len(marks) or not open_: return round_faced(marks, trust, far, sides, rounds, stiff, loose, firm, level)
    X, views, err = round_faced(ahead, trust, far, {}, rounds, stiff, loose, firm, 0.); way = [side_now(v) for v in views.values()]
    held = round_faced(marks, trust, far, sides, rounds, stiff, loose, firm, level)
    if min(way) > -28 or max(way) < 28 or max(err.values()) > .2 or max(abs(turned(side_now(held[1][k])-side_now(v))) for k, v in views.items()) < 8: return held      # and where the names turn none of the others, they are right
    for k in sides:
        if k not in marks: continue
        v = seat(X, marks[k], far[k], np.zeros(3)); v = View([*seen_from(sides[k]), *v.v[3:]], v.far, v.mid)
        for _ in range(rounds):
            size = np.exp(v.v[3]); e = ((marks[k]-v(X))/size).ravel(); J = (v.slope(X)[1]/size).reshape(-1, 6); w = np.repeat(trust[k]/(1+(np.hypot(*e.reshape(-1, 2).T)/.35)**2), 2); up = np.r_[v.turn[:, 2], 0, 0, 0]
            M = (J*w[:, None]).T @ J+1e-9*np.eye(6)+PULL*np.outer(up, up); g = J.T @ (w*e)+PULL*up*np.radians(turned(sides[k]-side_now(v))); d = np.linalg.solve(M, g); v = v.moved(d)
            if np.abs(d[:3]).max() < 1e-5: break
        views[k] = v; err[k] = float(np.average(np.linalg.norm(v(X)-marks[k], axis=1), weights=trust[k])/np.exp(v.v[3]))
    return X, {k: views[k] for k in marks}, {k: err[k] for k in marks}


def round_faced(marks, trust, far, sides, rounds=40, stiff=(.12, .35, .12), loose=(.25, .5, .25), firm=400., level=None):
    """One face, seen in many pictures: what it looks like in the round, and where each picture was taken from. `marks` are the pixels of
    MARKS for every picture and `far` how far away its camera is. Two cameras are enough to tell how deep a face is, the rest confirm it."""
    if level is None:                                                    # both sides of one face are taken from one height. Where they say otherwise half a face has misled one of them, and then a side is taken level
        free = round_faced(marks, trust, far, sides, rounds, stiff, loose, firm, 0.); beside_ = [max((v for k, v in free[1].items() if k in sides and v.eye[0]*s > .9), key=lambda v: v.v[3], default=None) for s in (-1, 1)]; level = 0. if None in beside_ else 40*smooth(2, 4.5, abs(np.subtract(*(np.degrees(np.arcsin(v.eye[2])) for v in beside_))))
        if not level: return free
    X, mid = FACE.copy(), np.zeros(3); views = {k: seat(X, q, far[k], mid) for k, q in marks.items()}; s, D, n = np.zeros(3), np.zeros_like(X), len(X); N = 3+3*n; rows = np.arange(n)
    for _ in range(rounds):
        q = FACE*np.exp(s); X = q+D; A, b, own = np.zeros((N, N)), np.zeros(N), {}
        for k, v in views.items():
            size = np.exp(v.v[3]); e = ((marks[k]-v(X))/size).ravel(); Jp, Jv = v.slope(X); Jp, Jv = Jp/size, (Jv/size).reshape(-1, 6); w = np.repeat(trust[k]/(1+(np.hypot(*e.reshape(-1, 2).T)/.35)**2), 2)
            J = np.zeros((n, 2, N)); J[:, :, :3] = Jp*q[:, None]
            for a in range(3): J[rows, :, 3+3*rows+a] = Jp[:, :, a]
            J = J.reshape(-1, N); JW = (J*w[:, None]).T; C = JW @ Jv; M, g = (Jv*w[:, None]).T @ Jv+1e-9*np.eye(6), Jv.T @ (w*e)
            if k in sides: up = np.r_[v.turn[:, 2], 0, 0, 0]; M += firm*np.outer(up, up); g += firm*up*np.radians(turned(sides[k]-side_now(v)))      # half a face says little about how far round it is, and a side is what people call a side
            if k in sides: M[0, 0] += level; g[0] += level*np.arcsin(np.clip(-v.eye[2], -1, 1))      # nor how far up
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
        some = [k for k in views if k != leave]; far = together(lambda k: self.known(k, pictures[k], views[k]), some); return self.both(far)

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


def placed(pictures, views, sure, grid, cloud, tell, near, limit=None):
    """Lay every close picture on the solid the whole ones hold."""
    was = {k: float(np.exp(views[k].v[3])) for k in pictures}
    for k, q in pictures.items(): q.solid = solid(q, views[k])
    tries = [(k, a, z) for k in pictures for a, z in ([(0, 1)] if k in sure else [(a, z) for a in (-20, -10, 0, 10, 20) for z in (.9, 1, 1.1)])]; high = cloud[cloud[:, 2] > near]
    def begin(k, a, z): v = spun(views[k], pictures[k].side+a, high); v = View([*v.v[:3], v.v[3]+np.log(z), *v.v[4:]], v.far, v.mid); u = pictures[k].on(v(high)); return slidden(pictures[k], View([*v.v[:4], v.v[4], v.v[5]+pictures[k].rows[0]-np.percentile(u[:, 1], .5)], v.far, v.mid), cloud, near)
    def one(t):
        k, a, z = t; return lean(pictures[k], views[k] if k in sure else begin(k, a, z), cloud, sure.get(k), near, loose=(1. if k in sure else 10, 1.2, 1.2, .02 if k in sure else .15), rounds=30)
    got = together(one, tries)
    miss = together(lambda q: apart(pictures[q[1][0]], q[0][0], cloud, near), zip(got, tries))
    for k in pictures: views[k], e = min(((g[0], m) for g, m, t in zip(got, miss, tries) if t[0] == k), key=lambda g: g[1]+.003*abs(turned(side_now(g[0])-pictures[k].side))); pictures[k].solid = solid(pictures[k], views[k]); tell("placed", k, round(side_now(views[k])), round(e, 2), "size", round(float(np.exp(views[k].v[3])), 2), "was", round(was[k], 2))
    front, back = [k for k in pictures if k in sure], [k for k in pictures if k not in sure]
    if len(front) > 2 and back:                                          # a face says to a hair where a picture was taken from and how large it is. One from behind has the same outline as one from the front across from it
        far = float(np.median([views[k].far for k in front])); held = grid.skin(grid.held(pictures, {k: views[k] for k in front}) if limit is None else np.maximum(grid.held(pictures, {k: views[k] for k in front}), limit)); held = held[cKDTree(cloud).query(held, workers=hands())[0] < 3]      # with few of them the outlines also leave something beside the head, where nobody is
        def again(t): k, a, z = t; v = spun(views[k], side_now(views[k])+a, high); v = lean(pictures[k], View([*v.v[:3], v.v[3]+np.log(z), *v.v[4:]], far, v.mid), held, None, near, loose=(10, 1.2, 1.2, .15), rounds=30)[0]; return k, apart(pictures[k], v, held, near), v
        some = together(again, [(k, a, z) for k in back for a in (-8, 0, 8) for z in (1, 1.07)])
        stood_ = dict(zip(back, together(lambda k: apart(pictures[k], views[k], held, near), back)))      # what stands well already moves only for a clear gain, since few pictures from the front hold more than there is
        for k in back: _, e, views[k] = min([(k, .9*stood_[k], views[k]), *(g for g in some if g[0] == k)], key=lambda g: g[1]); pictures[k].solid = solid(pictures[k], views[k]); tell("from behind", k, round(side_now(views[k])), round(e, 3), "size", round(float(np.exp(views[k].v[3])), 2))
    return dict(zip(pictures, together(lambda k: grid.known(k, pictures[k], views[k]), pictures)))


def exact(pictures, views, grid, tell, near=None, limit=None, whole=None):
    """Pictures taken from just where their names say need no finding, and a guess would only lead away from it. Whether they were shows in
    their outlines: level cameras at those sides then hold a solid that fills every one of them. Those cameras, or None."""
    shell = (lambda F: F) if limit is None else (lambda F: np.maximum(F, limit)); views = {k: views[k] for k in pictures}
    if len({round(q.side/20) % 9 for q in pictures.values()}) < 3: return None        # from two sides anything fits
    for k, q in pictures.items(): q.solid = solid(q, views[k])
    if whole is not None: views = dict(zip(pictures, together(lambda k: slidden(pictures[k], views[k], whole, near), pictures)))
    cloud = grid.skin(shell(grid.held(pictures, views)))
    if len(cloud) < 100: return None
    def bare(k): own, there, use, _ = shadows(pictures[k], views[k], cloud, near or 0); return float((own & ~there & use).sum()/max(1, (own & use).sum()))
    miss = float(np.mean(together(bare, pictures))); tell("exact", round(miss, 3))
    if miss > (.01 if near is None else .05): return None
    return dict(zip(pictures, together(lambda k: lean(pictures[k], views[k], cloud, None, near, loose=(.1, .1, 2, .004))[0], pictures)))


def headed(views, turn, move=(0, 0, 0)):
    """The same cameras, that much further round, with everything they see moved."""
    R = Rotation.from_euler("z", turn, degrees=True); return {k: shifted(View([*(Rotation.from_rotvec(v.v[:3])*R).as_rotvec(), *v.v[3:]], v.far, v.mid), 1., np.array(move, float)) for k, v in views.items()}


def fitted(pictures, views, sure, grid, tell, near=None, limit=None, rounds=3, laid=False):
    """Take the outlines of the pictures nobody has placed yet, and lean every camera until they agree. What is seen from behind has
    the outline of what is seen from in front, so the sides already known tell the others."""
    off, wait = {}, [k for k in pictures if k not in sure]; known = {}; shell = (lambda F: F) if limit is None else (lambda F: np.maximum(F, limit)); marks = lambda k: sure.get(k)
    def learn(some):
        for k in some: pictures[k].solid = solid(pictures[k], views[k])
        known.update(zip(some, together(lambda k: grid.known(k, pictures[k], views[k]), some)))
    learn([k for k in pictures if k in sure or laid])
    if laid: return off, known
    if len(known) >= 3 and wait:                                       # the ones whose far side is known come first
        across = lambda k: min(abs(turned(pictures[k].side+180-side_now(views[n]))) for n in known)
        for group in ([k for k in wait if across(k) < 40], [k for k in wait if across(k) >= 40]):
            cloud = grid.skin(shell(grid.both(list(known.values())))); tries = [(k, a) for k in group for a in (-24, -12, 0, 12, 24)]
            for k in group: pictures[k].solid = solid(pictures[k], views[k])
            got = together(lambda q: lean(pictures[q[0]], spun(views[q[0]], pictures[q[0]].side+q[1], cloud), cloud, near=near, loose=(12, 1.5, 1.5, .05), rounds=24), tries)
            for k in group: views[k], off[k] = min((g for g, q in zip(got, tries) if q[0] == k), key=lambda g: g[1]+.025*abs(turned(side_now(g[0])-pictures[k].side)))
            tell("first", {k: (round(side_now(views[k])), round(off[k], 2)) for k in group}); learn(group)
    else: learn(wait)
    for r in range(rounds):
        def one(k): return lean(pictures[k], views[k], grid.skin(shell(grid.both([d for n, d in known.items() if n != k]))), marks(k), near, loose=(2. if k in sure else 4., 1.5, 1.5, .02))
        for k, (v, e) in zip(pictures, together(one, pictures)): views[k], off[k] = v, e
        learn(list(pictures)); tell("round", r, {k: (round(side_now(views[k])), round(off[k], 2)) for k in pictures})
    return off, known


def settled(pictures, views, sure, grid, known, tell, limit=None, rounds=3, wide=640):
    """Neighbours show much of the same. Follow it from one to the next, all the way round, and move the cameras until it fits."""
    shell = (lambda F: F) if limit is None else (lambda F: np.maximum(F, limit)); err, out, start = {}, [], dict(views)
    for r in range(rounds):
        F = gaussian_filter(shell(grid.both(list(known.values()))).reshape(grid.n), .8); order = sorted(pictures, key=lambda k: side_now(views[k])); pairs = [(a, b) for a, b in zip(order, order[1:]+order[:1]) if abs(turned(side_now(views[b])-side_now(views[a]))) < 62]
        first = sorted({k for q in pairs for k in q}); shots = [(views[k], pictures[k], max(1, round(max(pictures[k].rgb.shape[:2])/wide))) for k in first]; met = {k: (*hit, step) for k, hit, (*_, step) in zip(first, traced(partial(grid.sample, F), shots, True, together), shots)}      # what a picture shows of the solid serves both its neighbours
        def one(q):
            a, b = q; P, u, w, sure_, g = matched(pictures, views, a, b, *met[a]); i = np.flatnonzero((sure_ > .25) & shared(P, pictures[a], pictures[b])); i = i[np.random.default_rng(0).permutation(len(i))[:1500]]; return a, b, P[i], u[i], w[i], g[i], sure_[i]
        both = [*pairs, *[(b, a) for a, b in pairs]]; tracks = [t for t in together(one, both) if len(t[2]) > 40]
        if len(tracks) < 2: return err, known, out
        some = {k: views[k] for k in pictures if any(k in t[:2] for t in tracks)}; new, err, X = agreed(pictures, some, start, tracks, sure); ends = np.cumsum([0]+[len(t[2]) for t in tracks]); out = [(*t, X[a:b]) for t, a, b in zip(tracks, ends, ends[1:])]; views.update(new); known = dict(zip(pictures, together(lambda k: grid.known(k, pictures[k], views[k]), pictures)))
        tell("settled", r, len(tracks), {k: (round(side_now(views[k])), round(err.get(k, 9), 2)) for k in order})
    return err, known, out


class Baked:
    """A finished solid worked out once, for the hundreds of times it is looked at. Fine near its surface, coarse where there is none."""

    def __init__(self, field, h=.25, wide=1.2):
        cloud = np.concatenate([Grid.skin(g, F) for g, F in (field.body, *([field.top] if field.top else []))]); lo, hi = cloud.min(0)-3, cloud.max(0)+3; lo[2] -= 3; far = Grid(lo, hi, wide); ask = lambda at: np.concatenate(together(lambda i: field(at[i:i+60000]), range(0, len(at), 60000))).astype("f4")
        self.grid = Grid(lo, hi, h); F = ask(far.at).reshape(far.n); at = [np.clip((self.grid.lo[j]+(np.arange(self.grid.n[j])+.5)*h-lo[j])/wide-.5, 0, far.n[j]-1) for j in range(3)]
        for j in range(3): a = np.floor(at[j]).astype(int); a = np.minimum(a, far.n[j]-2); w = (at[j]-a).astype("f4").reshape([-1 if i == j else 1 for i in range(3)]); F = np.take(F, a, j)*(1-w)+np.take(F, a+1, j)*w
        F = F.ravel(); i = np.flatnonzero(np.abs(F) < 1.3*wide); F[i] = ask(self.grid.at[i]); self.F = F.reshape(self.grid.n); del self.grid.at; self.end = lo+self.grid.n*h

    def __call__(self, p):
        """Past its box it is as far as the box is, and no less."""
        p = np.asarray(p); return self.grid.sample(self.F, p)+np.linalg.norm(np.maximum(np.maximum(self.grid.lo-p, p-self.end), 0), axis=1)


def traced(field, shots, facing=False, share=each):
    """What of the solid lies under the dots of some pictures, each of them a view, its sheet and how many dots to pass over: which dots, the points in centimetres, their cells, and if asked which way the solid faces there. Asking the finished solid is much work in Python, which other processes share. Where `field` is one plain grid, threads are sooner."""
    dots = [dotted(q, step) for _, q, step in shots]; share = together if getattr(field, "baked", None) else share; parts = [batches(len(px), 30000) or [slice(0)] for px, _ in dots]; got = iter(share(partial(struck, field, facing), [(view, px[b]) for (view, *_), (px, _), some in zip(shots, dots, parts) for b in some])); out = []
    for (px, cell), some in zip(dots, parts): hit, P, g = zip(*[next(got) for _ in some]); hit = np.concatenate(hit); out.append((px[hit], np.concatenate(P), cell[hit], np.concatenate(g) if facing else None))
    return out


def dotted(q, step):
    """The dots of a picture under which the solid may lie, and their cells."""
    y, x = np.mgrid[step//2:q.tall:step, step//2:q.wide:step]; px = np.stack((x, y), 2)+.5; ok = q.away[y, x] < 2 if q.shift is None else map_coordinates(q.away, [(at := q.on(px))[..., 1]-.5, at[..., 0]-.5], order=1, mode="nearest") < 2; return px[ok], np.stack((x[ok]//step, y[ok]//step), 1)


def struck(field, facing, shot, thin=.04):
    """Where the lines through some dots of a view meet the solid."""
    view, px = shot; a, d = view.line(px); long = np.linalg.norm(d, axis=1); reach = .45*TALL; t = np.full(len(px), -reach); live = np.arange(len(px)); hit = np.zeros(len(px), bool)
    look = getattr(field, "baked", None) or field
    for _ in range(70):
        f = look((a[live]+d[live]*t[live, None])); done = f < thin; hit[live[done]] = True; t[live] += np.where(done, 0, np.maximum(f*.92, .5*thin)/long[live]); live = live[~done & (t[live] < reach)]
        if not len(live): break
    P = (a[hit]+d[hit]*t[hit, None]).astype("f4")
    if look is not field: a, d, long, t = a[hit], d[hit], long[hit], t[hit]; [np.copyto(t, t+np.clip(field(a+d*t[:, None])-.5*thin, -.3, .3)/long) for _ in range(2)]; P = (a+d*t[:, None]).astype("f4")
    if not facing: return hit, P, None
    e = .3; g = np.stack([look(P+np.eye(3)[j]*e)-look(P-np.eye(3)[j]*e) for j in range(3)], 1); return hit, P, g/np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-6)


def flown(a, b):
    """Where everything in one picture has gone in another, in pixels."""
    h, w = a.shape[:2]; f = lambda x: np.ascontiguousarray(np.dstack((np.uint8(np.clip(x, 0, 1)*255), np.full((h, w), 255, "u1")))); out = np.zeros((h, w, 2), "f4"); a, b = f(a), f(b); native().ashen_picture_moved(a.ctypes.data_as(ct.c_void_p), b.ctypes.data_as(ct.c_void_p), w, h, out.ctypes.data_as(ct.c_void_p)); return out


def pulled(a, b):
    """How far every dot of one drawing lies from the same thing in another, and how sure that is. Light and colour do not count, only what is drawn."""
    def lined(x): x = x.mean(2); m = x-gaussian_filter(x, .03*len(x)); return np.repeat(np.clip(.5+.22*m/(np.sqrt(gaussian_filter(m*m, .03*len(x)))+.03), 0, 1)[..., None], 3, 2)
    a, b = lined(a), lined(b); f, r = flown(a, b), flown(b, a); y, x = np.mgrid[:len(a), :a.shape[1]].astype(float); back = np.stack([map_coordinates(r[..., j], [y+f[..., 1], x+f[..., 0]], order=1, mode="nearest") for j in (0, 1)], -1)
    return f, np.exp(-((f+back)**2).sum(2)/(.004*len(a))**2)


def matched(pictures, views, k, n, u, P, cell, g, step):
    """The same spots in two pictures: points on the solid, where the first shows them and where the second does."""
    q, o = pictures[k], pictures[n]; see = np.minimum(smooth(.1, .4, g @ views[n].eye), smooth(.1, .4, g @ views[k].eye)); w = o.on(views[n](P)); inside = map_coordinates(o.away, [w[:, 1]-.5, w[:, 0]-.5], order=1, mode="nearest") < -2; ok = inside & (w > 4).all(1) & (w < [o.wide-4, o.tall-4]).all(1); see = see*ok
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
    true = exact({k: q for k, q in whole.items() if not q.bare}, named, coarse, tell) or {}; held = dict(true)
    if true and close:
        F = coarse.held(whole, true); up = coarse.skin(F); near = up[up[:, 2] > low]; g = Grid([*(near.min(0)[:2]-3), low-2], near.max(0)+4, .5); held.update(exact(close, named, g, tell, low+4, coarse.sample(F.reshape(coarse.n), g.at)-1.5-99*smooth(low+5, low+11, g.at[:, 2]), up) or {})
    # where no name does, the face says best where they were taken from
    def look(k):
        q = pictures[k]
        if abs(q.side) > 105: return None
        at = eyes.head_of(q.image); return None if at is None else eyes.face(q.image, *at)
    full = {k: m for k, m in zip(pictures, together(look, list(pictures))) if m is not None}; marks = {k: m[MARKS] for k, m in full.items()}
    if len(marks) > 1:
        trust = {k: seen_marks(pictures[k], m) for k, m in marks.items()}; beside = lambda k: 62 <= abs(pictures[k].side) <= 105 and trust[k].min() < .5      # with both eyes in it the face knows better than the name
        X, seen, err = faced(marks, trust, far, {k: pictures[k].side for k in marks if beside(k) and k not in held})
        off = [turned(side_now(seen[k])-pictures[k].side) for k in marks if k in held and abs(pictures[k].side) < 62 and err[k] < .35] or [0.]; turn = float(np.median(off))
        if np.abs(np.array(off)-turn).max() > 8: true, held = {}, {}; tell("not where the names say", np.round(off, 1)); X, seen, err = faced(marks, trust, far, {k: pictures[k].side for k in marks if beside(k)})      # arms at the sides hide a wrong side from the outlines, not from the face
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
                P = X*s*(1+u[3])+t+u[:3]; move = np.array([-u[0], -u[1], 0]); held = headed(held, 0, move); face = P+move
                off = {k: float(np.linalg.norm(np.average(marks[k]-held[k](face), axis=0, weights=trust[k])))/np.exp(held[k].v[3]) for k in good if k in held}; tell("held", {k: round(q, 2) for k, q in off.items()})
                if any(q > .3 for k, q in off.items() if k in close):    # an outline alone does not say how high a head is, a face does
                    held = {k: v for k, v in held.items() if k in whole}; views.update({k: shifted(seen[k], s*(1+u[3]), t+u[:3]+move) for k in good if k in close})
                views.update(held); sure = {k: (face, marks[k], trust[k]) for k in good if k in held or not close or k in close}; tell("face at", u.round(3))
            for k in good:                                                                      # a face is too small to say how a whole body leans
                if k in whole and k not in held: v = View([*seen_from(side_now(views[k])), *views[k].v[3:]], 6*TALL, [0, 0, TALL/2]); views[k] = View([*v.v[:4], *(v.v[4:]+np.average(marks[k]-v(face), axis=0, weights=trust[k]))], v.far, v.mid)
    views.update(held)
    for k in pictures: views.setdefault(k, named[k])
    joints = stood(whole, views, sure, tell); views.update(held)
    for q in whole.values():                                           # one without its arms, and the picture it was drawn over is not here
        if q.bare and joints: q.lost = hanging(joints)
    learn = lambda grid, some: dict(zip(some, together(lambda k: grid.known(k, some[k], views[k]), some)))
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
        else:
            known = placed(close, views, sure, fine, cloud, tell, low+4, limit); plain = missed(close, views, fine, known, base+8, limit); known = eased(close, views, sure, fine, known, low+4, limit); drawn = missed(close, views, fine, known, base+8, limit); tell("bent", round(plain, 3), round(drawn, 3))
            if plain < max(.45, 1.1*drawn):                                       # where they stand is right already: bent, their outlines would lie closer still, and the ears and the hair inside them further off
                for q in close.values(): q.shift = None
                more, known, others = follow(close, fine, limit)
            else: more, known, others = settled(close, views, sure, fine, known, tell, limit); known = eased(close, views, sure, fine, known, low+4, limit)
        tracks += others
        # all of them hold one body between them, and the close ones the head in more detail
        every = covered(pictures, views, coarse, learn(coarse, pictures), None, {k: base+4 if k in close else 7 for k in pictures}, tell=tell); body = coarse.both(list(every.values())); out["body"] = coarse, body
        limit = coarse.sample(body.reshape(coarse.n), fine.at)-1.5-99*smooth(base+5, base+11, fine.at[:, 2]); known = covered(close, views, fine, learn(fine, close), limit, base+4, tell=tell); known = jaw(close, views, fine, known, face, joints, tell); err.update(more); out.update(top=(fine, fine.both(list(known.values()))), low=base)
    for k, o in twins.items():                                         # one without its arms was drawn over another: same camera, and it says nothing of the arms
        q, n = every_[k], pictures[o]; views[k], q.shift, q.give, q.floor = views[o], n.shift, n.give, n.floor; q.solid = solid(q, views[k])
        if joints and q.give is not None: q.give = q.give*handless(q, views[k], np.array(joints["root"], float))
        if joints: q.lost = hanging(joints)
    out["twins"] = twins; return out


# ---- the solid -------------------------------------------------------------------------------------
JOINTS = {"left_shoulder_1_joint": ("left_arm", 0), "left_forearm_joint": ("left_arm", 1), "left_hand_joint": ("left_arm", 2), "right_shoulder_1_joint": ("right_arm", 0), "right_forearm_joint": ("right_arm", 1), "right_hand_joint": ("right_arm", 2),
          "left_upLeg_joint": ("left_leg", 0), "left_leg_joint": ("left_leg", 1), "left_foot_joint": ("left_leg", 2), "right_upLeg_joint": ("right_leg", 0), "right_leg_joint": ("right_leg", 1), "right_foot_joint": ("right_leg", 2), "neck_1_joint": ("neck", 0)}
LIT = 1.6       # the brightest a picture is shown, against what it is itself, coreWornLit in Core.metal
SEEN = np.dtype([("at", "<u2", 2), ("see", "u1"), ("face", "u1"), ("own", "i1", 4)])        # CoreSeen in Core.metal
GLOWS = .03, .13, .38                          # how light the three are that coreWorn mixes
REACH = 2.4                                    # coreGlow
STEPS = 12                                     # coreWornSteps


def raised(q, cloud, far, mid, tell=lambda *a: None):
    """Where a picture from above was taken from. The figure is known by then, so its outline has only one place to lie."""
    own = q.mask > .5; step = max(1, round(max(own.shape)/180)); small = own[step//2::step, step//2::step]; best = None; thin = cloud[::max(1, len(cloud)//60000)]
    def shadow(v):
        c = np.floor(v(thin)/step).astype(int); ok = ((c >= 0) & (c < small.shape[::-1])).all(1); g = np.zeros(small.shape, bool); g[c[ok, 1], c[ok, 0]] = True; return binary_fill_holes(binary_closing(np.pad(g, 3, mode="edge"), iterations=2))[3:-3, 3:-3]
    def off(v): g = shadow(v); return float(((g & ~small)*.6+(small & ~g)).sum()/small.sum())+.0015*abs(turned(side_now(v)-q.side))      # the solid may hold more than there is, and a head from above is so round that its outline hardly tells which way it looks
    def moved(v, d): return View([*seen_from(q.side+d[0], d[1], d[2]), *(v.v[3:]+d[3:])], far, mid)
    y, x = np.nonzero(own); wide = np.ptp(np.percentile(x, (1, 99))); starts = []
    for tip in (q.tip,) if q.tip > 80 else (30., 40., 50., 60.):
        for size in np.geomspace(max(own.shape)/60, max(own.shape)/16, 12): v = View([*seen_from(q.side, tip), np.log(size), 0, 0], far, mid); u = v(thin); a = max(0, y.min()-step); starts += [(tip, View([*v.v[:4], np.median(x)-np.median(u[:, 0])+s*size, a-np.percentile(u[:, 1], .5)+h*size], far, mid)) for s in (-2, 0, 2) for h in (0, 3)]
    score = together(lambda s: off(s[1]), starts)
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
    e, v, d = min(together(fine, np.argsort(score)[:8]), key=lambda a: a[0]); tell("from above", round(q.side+d[0], 1), "tip", round(d[1], 1), "roll", round(d[2], 1), "size", round(float(np.exp(v.v[3])), 2), "off", round(e, 3)); return v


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


NOTCH = .08                                       # centimetres two tips stand out beyond where the fingers part
SLIT = .14                                        # and how far from that line each finger ends


def parted(rgb, d, o, along, size, step=.06):
    """Where fingers that touch part. No backdrop shows between them, but every picture draws a dark line there, from the palm out to a notch between two tips. Each as places on the picture, with how much it parts them there and how dark it is drawn."""
    s, c = np.arange(6.5, 23, step), np.arange(-8, 8, step); S, C = np.meshgrid(s, c, indexing="ij"); u = np.stack((o[0]+size*(S*along[0]-C*along[1]), o[1]+size*(S*along[1]+C*along[0])), -1); at = [u[..., 1]-.5, u[..., 0]-.5]
    own = map_coordinates(d, at, order=1, mode="constant", cval=-9) > 0
    if own.sum()*step**2 < 15: return []
    x, y = (np.clip([np.floor(q.min())-1, np.ceil(q.max())+2], 0, n).astype(int) for q, n in zip(at[::-1], d.shape[::-1])); light = map_coordinates(rgb[y[0]:y[1], x[0]:x[1]].sum(2, dtype=float), [at[0]-y[0], at[1]-x[0]], order=1, mode="nearest"); usual_ = max(np.median(light[own]), .06); soft = (.12/step, .05/step); fine = gaussian_filter(np.where(own, light, 0), soft)/np.maximum(gaussian_filter(own*1., soft), 1e-3); n = round(.45/step); side = lambda a, k: np.pad(a, ((0, 0), (max(k, 0), max(-k, 0))))[:, max(-k, 0):][:, :a.shape[1]]
    dark = np.where(side(own, n) & side(own, -n), np.clip(np.minimum(side(fine, n), side(fine, -n))-fine, 0, None)/usual_, 0); plain = np.minimum(dark/.10, 1)      # darker than half a finger away to either side
    some, k = own.any(1), np.arange(len(c)); first, last = own.argmax(1), len(c)-1-own[:, ::-1].argmax(1); inside = some[:, None] & (k > first[:, None]) & (k < last[:, None]); gain, free, move, far = np.where(own, plain-.4, .6), inside.copy(), np.arange(-1, 2), -1e9; found = []; root = .53*s[np.flatnonzero(some)[-1]]
    out_to = np.where(some.any() & own.any(0), len(s)-1-own[::-1].argmax(0), 0); wide = round(1.3/step)
    for _ in range(9):
        if sum(q[2] for q in found) == 3: break
        best = np.where(free[0], gain[0], far); back = np.zeros(gain.shape, int); end = (0., 0, 0)
        for a in range(1, len(s)):
            to = np.stack([np.r_[np.full(max(m, 0), far), best[max(-m, 0):len(c)-max(m, 0)], np.full(max(-m, 0), far)]-.22*abs(m) for m in move]); j = to.argmax(0); v = to.max(0); fresh = (v < 0) & (s[a] < 12.5); back[a] = np.where(fresh, 99, -move[j]); left = np.where(inside[a] | fresh, far, v); m = int(left.argmax())
            if left[m] > end[0]: end = (float(left[m]), a, m)              # out between two tips
            best = np.where(free[a], np.where(fresh, 0, v)+gain[a], far)
        _, a, m = end; line = [(a, m)]
        if not a: break
        while a > 0 and back[a, m] != 99: a, m = a-1, m+back[a, m]; line.append((a, m))
        a, m = np.array(line[::-1]).T; free &= np.abs(k-np.interp(np.arange(len(s)), a, m)[:, None]) >= .75/step; ok = s[a] > root; a, m = a[ok], m[ok]
        if len(a)*step < 2.2: continue
        tip = out_to[max(m[-1]-2, 0):m[-1]+3].min(); beside = min(out_to[max(m[-1]-wide, 0):m[-1]].max(initial=0), out_to[m[-1]+1:m[-1]+wide].max(initial=0))
        touch, half = own[a, m], slice(len(a)//5, len(a)*3//4)
        if touch.sum() >= 5 and plain[a, m][touch].mean() <= .62 or np.median(np.minimum(np.abs(m-first[a]), np.abs(last[a]-m))[half])*step <= .6: continue
        found.append((a, m, (beside-tip)*step >= NOTCH))      # a seam or a fold runs out over one round edge, but between two tips there is a notch
    for _ in range(2):                                                # beside fingers that part there are more of them, even where two tips end alike and leave no notch
        for i, (a, m, sure) in enumerate(found):
            if sure or sum(q[2] for q in found) == 3: continue
            for b, k_, _ in [q for q in found if q[2]]:
                both, x, y = np.intersect1d(a, b, return_indices=True)
                if len(both)*step > 2.5 and 1 < np.median(np.abs(m[x]-k_[y]))*step < 2.8 and len(a) > .5*len(b): found[i] = (a, m, True); break
    out = []
    for a, m, sure in found:
        if not sure: continue
        touch = own[a, m]; m = gaussian_filter1d(m.astype(float), .15/step, mode="nearest"); q = S[a, 0], c[0]+m*step; out.append((np.stack((o[0]+size*(q[0]*along[0]-q[1]*along[1]), o[1]+size*(q[0]*along[1]+q[1]*along[0])), 1), smooth(root, root+1.2, q[0]), gaussian_filter1d(np.minimum(dark[a, m.round().astype(int)]/.10, 1)*touch, .3/step, mode="nearest")))
    return out


class Hand:
    """An arm and its hand, held out. Outlines from all round leave a mitten, since no two pictures hold an arm and its fingers alike, so it takes
    its shape from the one that sees it flattest: that outline made round, and as thick as a hand is past the wrist. The picture from behind gives the hand its back."""
    START = 3.4                                   # centimetres past the wrist where it wears its own colours
    fore = None                                   # its forearm, from all pictures

    def __init__(self, limb, side, pictures, views):
        self.name, self.at, self.back = limb.name, limb.joints[2], None; w = limb.joints[3]-self.at; self.way = w/np.linalg.norm(w); self.side = side; self.path = np.vstack((limb.joints[:3], self.at+24*self.way)); self.root = .42*np.linalg.norm(limb.joints[1]-limb.joints[0]); far = {k: abs(turned(side_now(views[k]))) for k in pictures if not pictures[k].close}; some = [k for k in sorted(far, key=far.get) if far[k] < 40 or far[k] > 140]
        got = [(far[k], k, flat) for k, flat in zip(some, together(lambda k: self.flat(pictures[k], views[k]), some)) if flat is not None]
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
        line = q.on(view(self.path)); arc, off, wrist = self.run(np.stack((x+.5, y+.5), -1).reshape(-1, 2)/size, line/size); arc, off = arc.reshape(own.shape), off.reshape(own.shape); hand = own.copy(); arm = (q.mask > .5) & (arc > self.root) & (arc < wrist-2) & (off < np.minimum(2+.42*arc, 9)); own |= arm
        beside = (np.hypot(s-8, c) < 13) & (q.away > .6*size); palm = own & (np.hypot(s-7, c) < 2.5)
        if beside.sum() > 50 and palm.sum() > 50:                       # between the fingers the outline is seldom right. What looks like the backdrop there is backdrop
            a, b = np.median(q.rgb[beside], 0), np.median(q.rgb[palm], 0); far = ((q.rgb-a) @ (b-a))/max((b-a) @ (b-a), 1e-6); else_ = np.linalg.norm(q.rgb-a-far[..., None]*(b-a), axis=2)/max(np.linalg.norm(b-a), 1e-3); far = np.where(else_ > .3, 1, far)      # a finger in the shade is as dark as the wall, and is no mixture of wall and palm
            if np.linalg.norm(b-a) > .15: own &= ~((far < .42) & (s > self.START+1) & hand)
        name, n = label(own); near = own & (np.hypot(s-7, c) < 3)
        if not near.any(): return None
        own = name == np.bincount(name[near]).argmax(); past = own & (s > self.START); area = past.sum()/size**2
        if not 35 < area < 170 or (own & hand & ((s > 23) | (np.abs(c) > 10.3))).any(): return None
        d = (distance_transform_edt(own)-distance_transform_edt(~own))/size; d = gaussian_filter(d, max(1.2, .16*size)); n = max(1, int(.55*size)); side_ = abs(turned(side_now(view))); lines = parted(q.rgb, d, o, along, size) if side_ < 20 or side_ > 160 else []; self.lines = {**getattr(self, "lines", {}), id(q): lines}
        if lines: at, w, _ = (np.concatenate(a) for a in zip(*lines)); far, j = cKDTree(at).query(np.stack((x[hand]+.5, y[hand]+.5), -1), distance_upper_bound=1.5*size); ok = np.isfinite(far); j = np.where(ok, j, 0); d[hand] = np.where(ok, np.minimum(d[hand], far/size-SLIT*w[j]+1.2*(1-w[j])), d[hand])
        r = np.maximum(d, 0)
        for _ in range(2): r = maximum_filter(r, 2*n+1)
        r = gaussian_filter(np.clip(r, .55, np.where(own | (off < 9), 1.35+4.6*(1-smooth(wrist-3, wrist+4, arc)), 1.35)), .35*size)
        # an arm is as thick as it is wide right there, so a rolled sleeve ends in an edge all the way round
        m = own & (arc < wrist) & (off < 9); wide = np.zeros(int(wrist/.15)+2); np.maximum.at(wide, (arc[m]/.15).astype(int), d[m]); i = np.flatnonzero(wide > .5)
        if len(i) > 9: w = smooth(wrist-4, wrist-1, arc); r = np.interp(arc/.15-.5, i, gaussian_filter(median_filter(np.minimum(wide[i], 5.95), 9, mode="nearest"), 1.2))*(1-w)+r*w
        return d.astype("f4"), r.astype("f4"), o, along

    def shade(self, p):
        """How light it is on the hand where two fingers lie side by side, from 0 to 1."""
        out = np.ones(len(p)); lines = self.lines.get(id(self.q))
        if lines: at, w, deep = (np.concatenate(a) for a in zip(*lines)); w = w*deep; far, j = cKDTree(at).query(self.q.on(self.view(p)), distance_upper_bound=.5*self.size); ok = np.isfinite(far); out[ok] = 1-.65*w[j[ok]]*(1-smooth(0, .42, far[ok]/self.size))
        return out

    def run(self, p, path):
        """How far along a line of joints points are, how far from it, and how far along it the wrist is."""
        p = np.ascontiguousarray(p, "f8"); v = np.diff(path, axis=0); long = np.array([np.linalg.norm(q) for q in v]); at = np.r_[0, np.cumsum(long)]; line = np.column_stack((path[:-1], v, long, at[:-1], np.r_[long[:2], np.full(len(v)-2, 1e9)])); arc, best = np.empty(len(p)), np.empty(len(p))
        native().ashen_path_near(line.ctypes.data_as(ct.c_void_p), len(line), p.ctypes.data_as(ct.c_void_p), ct.c_int64(len(p)), p.shape[1], arc.ctypes.data_as(ct.c_void_p), best.ctypes.data_as(ct.c_void_p)); return arc, best, at[2]

    def flatly(self, p):
        """Along the hand and across it, in centimetres on the picture, and those dots."""
        u = self.q.on(self.view(p)); e = (u-self.o)/self.size; return e @ self.along, e[:, 1]*self.along[0]-e[:, 0]*self.along[1], u

    def __call__(self, p):
        """How far points lie outside it."""
        out = self.rough(p)
        if self.fore is not None: w = self.fore.held(p); i = np.flatnonzero(w > 0); out[i] += w[i]*(self.fore.into(p[i], out[i])-out[i])
        return out

    def rough(self, p):
        """The same from one outline alone."""
        s, c, u = self.flatly(p); at = [u[:, 1]-.5, u[:, 0]-.5]; d, r = (map_coordinates(m, at, order=1, mode="nearest") for m in (self.d, self.r)); lines = self.lines.get(id(self.q)); flat = lambda q: q-np.outer(q @ self.deep, self.deep)
        if lines: q, w, _ = (np.concatenate(a) for a in zip(*lines)); far, j = cKDTree(q).query(u, distance_upper_bound=.5*self.size, workers=hands()); i = np.flatnonzero(np.isfinite(far)); w = w[j[i]]; d[i] = np.minimum(d[i], far[i]/self.size-SLIT*w+1.2*(1-w))      # finer than the dots of a picture
        arc, *_ = self.run(flat(p), flat(self.path)); arcs = np.r_[0, np.cumsum(np.linalg.norm(np.diff(flat(self.path), axis=0), axis=1))]; mid = np.interp(arc, arcs, self.path @ self.deep); h = p @ self.deep-mid-self.palm*2.6*np.clip((arc-arcs[2]-7)/11, 0, 1.3)**1.6; return np.hypot(np.maximum(r-d, 0), h)-r

    def held(self, p):
        """How much of the solid at these points is this arm."""
        arc, off, _ = self.run(p, self.path); return smooth(self.root, self.root+6, arc)*(off < np.minimum(3+.42*arc, 11))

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

    def paint(self, p, n, coat, soft=(-.35, .1), off=None):
        """Its colours: the palm from the picture that shows it, the back from the one behind. `off` tells how much further down one draws a place than the other."""
        s, c, u = self.flatly(p); toward = smooth(*soft, n @ self.view.eye)[:, None]; much = 0 if off is None else .5*np.interp(c, *off)*(1-smooth(1.5, self.START, s)); front = coat(self.k, self.inner(u if off is None else self.dots(np.stack((s+much, c), 1), self.o, self.along, self.size, 1), self.d, self.size))
        if self.back is None: return front
        turn, flat, size = self.over; return front*toward+coat(self.back, self.inner(self.dots(self.laid(np.stack((s-much, c), 1), *turn), flat[2], flat[3], size, -1), flat[0], size))*(1-toward)

    def lifted(self, p, n, colour):
        """Its fingers without the deep shadows a picture draws beside them. Laid on the skin they would be stains, from any side."""
        d, j = cKDTree(p).query(p, min(400, len(p)), distance_upper_bound=1.4, workers=hands()); ok = np.isfinite(d); j = np.where(ok, j, 0); ok &= np.einsum("ijk,ik->ij", n[j], n) > -.2; ok[:, 0] = True; y = colour.sum(1); low = .8*np.nanquantile(np.where(ok, y[j], np.nan), .6, axis=1)
        much = smooth(self.START+3, self.START+5, self.past(p)[0])*smooth(0, .25, 1-y/np.maximum(low, 1e-4)); hue = np.stack([np.nanmedian(np.where(ok, colour[j, a], np.nan), 1) for a in range(3)], 1); return (colour+(hue*(low/np.maximum(hue.sum(1), 1e-4))[:, None]-colour)*much[:, None]).astype(colour.dtype)

    def cuff(self, coat):
        """Where a sleeve ends on the wrist: how far down on either side of the arm, and how much further down there the picture that shows the palm draws it than the one behind."""
        s, c = np.arange(-7, self.START, .1), np.arange(-5, 5.01, .2); g = np.stack(np.meshgrid(s, c, indexing="ij"), -1).reshape(-1, 2); inside = (self.shown(g, self.d, self.o, self.along, self.size, 1) > .1).reshape(len(s), len(c)); ends = []
        def end(look):
            tone = np.log(look.reshape(len(s), len(c), 3)+.02); cloth, skin = (np.median(tone[m][inside[m]], 0) for m in (s < -5, s > self.START-1)); way = skin-cloth; is_ = ((tone-cloth) @ way/(way @ way) > .5) | ~inside; k = len(s)-is_[::-1].argmin(0); return np.where(is_.all(0) | (k >= len(s)) | (inside.sum(0) < .8*len(s)), np.nan, s[np.minimum(k, len(s)-1)])
        front = end(coat(self.k, self.inner(self.dots(g, self.o, self.along, self.size, 1), self.d, self.size)))
        if self.back is None: return front[np.isfinite(front)], None
        turn, flat, size = self.over; back = end(coat(self.back, self.inner(self.dots(self.laid(g, *turn), flat[2], flat[3], size, -1), flat[0], size))); ok = np.flatnonzero(np.isfinite(front) & np.isfinite(back))
        if len(ok) < 6: return front[np.isfinite(front)], None
        a, b = ok[:3], ok[-3:]; return np.r_[front[ok], back[ok]], (np.array([c[a].mean(), c[b].mean()]), np.clip([np.median((front-back)[a]), np.median((front-back)[b])], -3, 3))

    @staticmethod
    def inner(u, d, size, deep=.55):
        """The dots a little inside the outline, past the light that runs along it."""
        for _ in range(3): q = [u[:, 1]-.5, u[:, 0]-.5]; e = 1.5; g = np.stack([map_coordinates(d, [q[0]+e*b, q[1]+e*a], order=1, mode="nearest")-map_coordinates(d, [q[0]-e*b, q[1]-e*a], order=1, mode="nearest") for a, b in ((1, 0), (0, 1))], 1)*size/(2*e); u = u+size*np.clip(deep-map_coordinates(d, q, order=1, mode="nearest"), 0, 1.5)[:, None]*g/np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1)
        return u


class Sleeve:
    """An arm as a whole thing, closed at its top and turning in the shoulder. Below the armpit it is what the pictures
    hold; above it, where outlines fill the wedge between an arm and the ribs, it goes on as thick as it was and keeps its outer line."""

    def __init__(self, solid, limb, mid):
        self.name, a, b = limb.name, limb.joints[0], limb.joints[1]; self.side = np.sign(b[0]-mid) or 1; self.at, self.long = a, np.linalg.norm(b-a); self.way = (b-a)/self.long; self.deep = np.cross(self.way, [0, 0, 1.]) if abs(self.way[2]) < .985 else np.array([0, 1., 0])-self.way*self.way[1]; self.deep /= np.linalg.norm(self.deep); self.deep *= np.sign(self.deep[1]) or 1; self.out = np.cross(self.deep, self.way); self.out *= np.sign(self.out[0]*self.side) or 1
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
        w = np.maximum(w, smooth(.3, 1.5, o)*smooth(-.4, -.25, t))      # and on its outer side it is what the outlines hold, so the shoulder has no step where it takes over from the trunk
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
        d = near(grid.at); i = np.flatnonzero(np.abs(d) < reach); far = together(lambda k: beyond(pictures[k], views[k], grid.at[i]).astype("f4")-slack.get(k, 0), some); F = np.clip(d, -reach, reach).astype("f4"); F[i] = Grid.both(far)
        way = np.sort([side_now(views[k]) % 180 for k in some]); gap = np.diff(np.r_[way, way[0]+180]).max() if len(way) else 180
        # a body is round between two outlines, a box is not, and further apart nobody can tell
        if person and 34 < gap < 52:      # a corner runs up and down a body. What is taken off in one place and not round it is a dent, and what is left standing there a bump
            cut = np.zeros(F.size, "f4"); cut[i] = np.maximum(rounded(grid, d, i, far, some, pictures, views)-F[i], 0); on = np.zeros(F.size, "f4"); on[i] = np.abs(F[i]) < 1.5; most = lambda size: (lambda blur: blur(cut*on)/np.maximum(blur(on), 1e-3))(lambda a: gaussian_filter(a.reshape(grid.n), np.array(size)/grid.h).ravel()); about = np.minimum(most((.8, .8, 3.5)), most((1.5, 1.5, 1.5))); F[i] += np.clip(cut, np.where(on > 0, about-.08, 0), np.maximum(about+.08, 0))[i]
        if limit is not None: F[i] = np.maximum(F[i], limit(grid.at[i]))
        return grid, gaussian_filter(F.reshape(grid.n), soft)

    hands, face, near, feet, fork = (), None, None, None, None
    bust = None                                      # how far breasts stand out from the ribs
    sleeves, trunk, bare = (), None, False
    sheet = legs = kit = trail = collar = baked = shirt = bared = None; clear = seated = gown = False

    def undressed(self):
        """The same without its arms, as a picture drawn without them has it."""
        if self.shirt is None: self.shirt = copy(self); self.shirt.bare = True; self.shirt.baked = None
        return self.shirt

    def uncovered(self):
        """The same without the cloth that hangs from it, as it shows through one that is thin."""
        if self.bared is None: self.bared = copy(self); self.bared.clear = True; self.bared.shirt = None; self.bared.baked = Baked(self.bared)
        return self.bared

    def like(self, p, n, f, piece):
        """Where on the solid the cloth is that a place no picture sees is made of: the inside of a sleeve goes on from its front and its back, and is never a second outside."""
        inside = np.zeros(len(p), int)
        for i, a in enumerate(self.sleeves): m = piece == 5; m = np.flatnonzero(m & ((p[:, 0]-self.trunk[0])*a.side > 0)); away = (self.told(p[m]+2*n[m])[0] > self.told(p[m])[0]) & (a.place(p[m])[0] < a.free+.05); inside[m] = np.where((np.abs(a.round(p[m])[0]) > a.round(p[m])[1]) & ~away, i+1, 0)      # above an armpit what looks away from the trunk is out in the open
        for h in self.hands:                       # from where the cloth on it ends an arm hangs clear, and pictures show it all round
            m = np.flatnonzero((inside != 0) & ((p[:, 0]-self.trunk[0])*(h.path[1][0]-self.trunk[0]) > 0)); inside[m[h.run(p[m], h.path)[0] > np.linalg.norm(h.path[1]-h.path[0]) if h.fore is None else h.fore.clear(p[m])]] = 0
        m = (inside[f] == inside[f][:, :1]).all(1) & (inside[f[:, 0]] != 0); cut = np.unique(f[m]); both = np.isin(cut, np.unique(f[~m])); twice = cut[both]; name = np.arange(len(p)); name[twice] = len(p)+np.arange(len(twice)); f = np.where(m[:, None], name[f], f); which = np.zeros(len(p), int); which[cut[~both]] = inside[cut[~both]]; which = np.r_[which, inside[twice]]; p, n, piece = (np.concatenate((v, v[twice])) for v in (p, n, piece)); P, N = p.copy(), n.copy(); meets = []
        for i, a in enumerate(self.sleeves):
            m = np.flatnonzero(which == i+1); q = np.abs(turn := a.round(p[m])[0]); edge = a.round(p[m])[1]; to = edge-(q-edge)*np.minimum(1, (edge-52)/(180-edge))
            way = a.across(p[m])[1]; way /= np.linalg.norm(way, axis=1, keepdims=True); x, y = a.across(p[m])[0], a.back(p[m]); far = np.hypot(x, y)
            def lies(to, s):
                to = np.radians(to); d = np.cos(to)[:, None]*way[s]+np.sin(to)[:, None]*a.deep; q = p[m[s]]-x[s, None]*way[s]-y[s, None]*a.deep+far[s, None]*d
                for _ in range(6): q -= np.clip(self.told(q)[1], -1.5, 1.5)[:, None]*d
                return q
            P[m] = lies(np.sign(turn)*to, slice(None)); by = np.sign(turn)*np.radians(to)-np.radians(turn); u, v = (n[m]*way).sum(1), n[m] @ a.deep; N[m] = n[m]+(np.cos(by)*u-np.sin(by)*v-u)[:, None]*way+(np.sin(by)*u+np.cos(by)*v-v)[:, None]*a.deep; N[m] /= np.maximum(np.linalg.norm(N[m], axis=1, keepdims=True), 1e-6)
            off = far*np.radians(180-q); s = np.flatnonzero(off < 3); meets.append((m[s], lies(-np.sign(turn[s])*to[s], s), off[s], turn[s] > 0))
        self.meets = meets, P, np.flatnonzero((piece == 5) & (which == 0))
        return p, n, f, piece, P, N

    def both(self, seen, views, size):
        """Where the front of a sleeve and its back meet on the inside of it, a spot wears what either has there, the one turning into the other, and no line is left."""
        meets, P, open_ = self.meets; tree = cKDTree(P[open_]); was = seen[:len(P)].copy()
        for m, q, off, front in meets:
            d, i = tree.query(q, 4, workers=hands()); ok = d[:, 0] < .6; m, q, off, front, d, i = m[ok], q[ok], off[ok], front[ok], d[ok], open_[i[ok]]
            if not len(m): continue
            w = 1/(d+.05); w = (w/w.sum(1, keepdims=True)).astype("f4"); own = was["face"][m]/255.; other = (was["face"][i]*w[..., None]).sum(1)/255.
            near = own*(off < 3)[:, None]; ahead, behind = near[front].sum(0), near[~front].sum(0); weak = (ahead > behind) != front[:, None]; twice = np.minimum(ahead, behind) > .02*np.maximum(ahead, behind)      # a picture that shows both comes from the side it shows more of, or a crack runs where the two touch
            total = own.sum(1); own = own*np.where(weak, smooth(1.2, 3, off)[:, None]*twice, 1); other = other*np.where(weak, np.where(twice, 1-smooth(0, 1.2, off)[:, None], 1), 0); there = other.sum(1); much = .5*(1-smooth(0, 3, off))*smooth(.02, .5, there); other /= np.maximum(there, 1e-6)[:, None]
            mine = own/np.maximum(own.sum(1, keepdims=True), 1e-6); much = np.where(own.sum(1) < .02, 1, much); worn = mine*(1-much)[:, None]+other*much[:, None]; none = worn.sum(1) < 1e-3; worn *= (total/np.maximum(worn.sum(1), 1e-6))[:, None]; worn[none] = was["face"][m[none]]/255.      # with nothing to go over into it stays
            for j, view in enumerate(views):
                if not other[:, j].any(): continue      # one that is worn there has its place beside the last spot that wears it too, or a crack runs along its border
                s = np.flatnonzero(weak[:, j] & ~none & (off < (1.2 if twice[j] else 3))); v = w[s]; lay = lambda a: (a*v[..., None]).sum(1); at = lay(was["at"][i[s], j].astype(float))+(view(q[s])-view(lay(P[i[s]])))/size[j]*65535/2
                seen["at"][m[s], j] = np.clip(np.round(at), 0, 65535); seen["see"][m[s], j] = np.round((was["see"][i[s], j]*v).sum(1))
            seen["face"][m] = np.round(255*np.clip(worn, 0, 1))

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
            v = (p[:, 0]-mid)*side; X, lo, hi = (np.interp(p[:, 2], z, k) for k in (X, lo, hi)); b = np.maximum((hi-lo)/2, 2)*1.03; u = smooth(pit-7, pit+2, p[:, 2]); r = (.62+.3*u)*b; x = np.maximum(v-(X-r), 0)/r; y = np.abs(p[:, 1]-(lo+hi)/2)/b; g = 2.8-.6*u; e = ((x**g+y**g)**(1/g)-1)*r; m = (v > X-r) & (p[:, 2] > pit-9); out = np.where(m, np.maximum(out, e-1.5*(1-smooth(pit-9, pit-6, p[:, 2]))-(0 if self.bust is None else 1.6*self.bust(p))), out)      # and a breast stands out from it
        return out

    def told(self, p, all_=True):
        """The trunk and the arms at some places. What is worn presses on the body it lies on, not on an arm that hangs beside it."""
        clear = []; whole = self.held(p, all_, clear); own = np.where(np.isnan(clear[0]), whole, clear[0]) if clear else whole; arm, trunk = np.full(len(p), 9., "f4"), whole.astype("f4"); far = np.abs(p[:, 0]-self.trunk[0]); i = np.flatnonzero((far > 3) & (whole < 9)); trunk[i] = np.maximum(trunk[i], self.ribs(p[i]))
        for a in self.sleeves:
            i = np.flatnonzero((far > 3) & ((p[:, 0]-self.trunk[0])*a.side > 0) & (p[:, 2] < a.at[2]+12)); i = i[a.limb.near(p[i])[0] < 9]; d, t, r, wide = a(p[i], own[i]); arm[i] = np.minimum(np.maximum(d, 0*d-99), 9.); trunk[i] = np.where(t > a.free-.03, np.maximum(trunk[i], (1.5-r)*wide), trunk[i]); j = i[t > 1.02]; trunk[j] = np.maximum(trunk[j], 6-a.limb.near(p[j])[0])      # past the elbow, which may be bent, what is near the arm is the arm
        return trunk.astype("f4"), arm.astype("f4")

    def __call__(self, p, all_=True):
        p = np.asarray(p); return self.held(p, all_) if not self.sleeves else self.told(p, all_)[0] if self.bare else np.minimum(*self.told(p, all_))

    def handy(self, p):
        """Whether places beside the legs are of a hand that hangs there."""
        d, hand = (np.min([l.near(p)[0] for l in some], 0) for some in (self.legs[0], self.beside)); return ((hand < np.minimum(d, 7)) if not self.gown else (hand < 7) & (lambda r, _, far: far > r+.6)(*self.lies(p, True))) | (self.apart(p) < 0)      # and a gown has none inside it

    def stood(self, p, out, held=None):
        """With the legs it stands on, once they are known."""
        if self.feet is None: return out
        held = out if held is None else held; grid, F, top = self.feet; i = np.flatnonzero(p[:, 2] < top)
        if self.sheet is not None: i = i[~self.handy(p[i])]
        w = 1-smooth(top-(5 if self.sheet is None else 9 if self.seated else 14), top, p[i, 2]); q = p[i]
        if self.fork and self.fork[0].fork:      # between them the pictures show how far up they stand apart
            a, b = self.fork; e = [np.interp(q[:, 2], l.stands(l.z), l.c[:, 0]-np.sign(l.c[-1, 0]-o.c[-1, 0])*l.a) for l, o in ((a, b), (b, a))]; wide = np.abs(e[0]-e[1])*np.sign((e[0]-e[1])*(a.c[-1, 0]-b.c[-1, 0])); w = np.maximum(w, (1-smooth(-.2, .9, np.abs(q[:, 0]-(e[0]+e[1])/2)-wide/2))*(1-smooth(a.stands(a.fork), a.stands(a.fork)+4, q[:, 2])))
        edge = np.minimum(q-grid.lo, grid.lo+grid.n*grid.h-q).min(1); out = out.copy(); full = np.where(edge < grid.h, np.maximum(out[i], 2.), grid.sample(F, q))
        if self.seated: full = np.where(q[:, 2] > self.hem+2, np.maximum(full, held[i])+np.maximum(1.6-np.abs(full-held[i]), 0)**2/6.4*smooth(self.hem+2, self.hem+6, q[:, 2]), full)      # a leg under cloth lies within what the outlines hold
        out[i] += w*(full-out[i]); return out

    def held(self, p, all_=True, clear=None):
        """What the outlines of all the pictures hold between them. `clear` takes what it was before anything worn pressed on it."""
        out = self.body[0].sample(self.body[1], p)
        if self.top is not None: w = smooth(self.low+4, self.low+9, p[:, 2]); i = np.flatnonzero(w > 0); out[i] += w[i]*(self.top[0].sample(self.top[1], p[i])-out[i])
        if self.sheet is None: out = self.stood(p, out)
        if self.near is not None: grid, F = self.near; w = smooth(0, .8, np.minimum(p-grid.lo, grid.lo+grid.n*grid.h-p).min(1)); i = np.flatnonzero(w > 0); out[i] += w[i]*(grid.sample(F, p[i])-out[i])
        if self.collar is not None: out = self.collar(p, out)
        for hand in self.hands:
            w = hand.held(p); i = np.flatnonzero(w > 0)
            if len(i): out[i] += w[i]*(hand(p[i])-out[i])
        if self.kit is not None:
            was = out; out = self.kit.under(p, out)
            if clear is not None: clear.append(np.where(out > was, was, np.nan))
        if all_ and self.sheet is not None:
            i = np.flatnonzero((p[:, 2] < (max(self.hip+2, self.feet[2]) if self.seated else self.hip+2)) & ((out < 3) | (p[:, 2] < (self.feet[2] if self.feet else -99)))); q = p[i]
            if len(i): wall = np.maximum(self.body[0].sample(self.between[1], q), q[:, 2]-self.hip-1)+self.eases(q); out = out.copy(); under = self.inside(q, self.stood(q, np.maximum(self.parted(q, out[i]), -wall), out[i])); out[i] = under if self.clear else np.minimum(under, self.hung(q))
        if self.trail is not None: tail, cut = self.trails(p); out = np.maximum(out, -cut); out = np.minimum(out, tail) if all_ else out
        return np.minimum(out, self.kit(p)) if self.kit is not None and all_ else out

    def sink(self, home, out, much, pictures={}, views={}, face=None):
        """Press the surface in, or raise it, where the pictures put what they show deeper or higher than the outlines alone."""
        tree = cKDTree(home); before = [(grid, F.copy()) for grid, F in (self.body, *([self.top] if self.top else []))]
        for grid, F in [self.body, *([self.top] if self.top else [])]:
            i = np.flatnonzero(np.abs(F.ravel()) < 2.5); d, j = tree.query(grid.at[i], 24, distance_upper_bound=4., workers=hands()); ok = np.isfinite(d); j = np.where(ok, j, 0); w = np.where(ok, much[j]*np.exp(-(d/1.1)**2), 0); s = (w*out[j]).sum(1)/(w.sum(1)+.6); add = np.zeros(F.size, "f4"); add[i] = s; F -= gaussian_filter(add.reshape(F.shape), .6/grid.h)*(np.abs(F) < 2.5)
        # a neck glows along its edge, which looks like depth, and no arm or hair hides where it ends. Its outline has the last word
        was = lambda p: before[0][0].sample(before[0][1], p) if len(before) < 2 else np.where(p[:, 2] > self.low+2, before[1][0].sample(before[1][1], p), before[0][0].sample(before[0][1], p)); T = np.arange(-24, 24.1, .4)
        def bare(k):
            q, v = pictures[k], views[k]; size = np.exp(v.v[3]); step = max(1, round(.25*size)); y, x = np.mgrid[step//2:q.tall:step, step//2:q.wide:step]; px = np.stack((x.ravel(), y.ravel()), 1)+.5; w = q.on(px); deep = map_coordinates(q.solid, [w[:, 1]-.5, w[:, 0]-.5], order=1, mode="nearest")/size; px = px[(deep < -.1) & (deep > -2.) & (w[:, 1] < (q.floor or 1e9)-.3*size)]
            if not len(px): return np.zeros((0, 4))
            a, d = v.line(px); d = d/np.linalg.norm(d, axis=1)[:, None]; P = a[:, None]+d[:, None]*(((v.mid-a)*d).sum(1)[:, None]+T)[..., None]; now = self(P.reshape(-1, 3)).reshape(P.shape[:2]); old = was(P.reshape(-1, 3)).reshape(P.shape[:2]); j = np.where(old < .05, now, 99).argmin(1); at = np.arange(len(px)); m = (now.min(1) > 0) & (old.min(1) < 0); return np.c_[P[at, j], now[at, j]+.1][m]
        for _ in range(2 if face is not None and len(face) else 0):
            gone = [bare(k) for k in pictures if min(abs(turned(side_now(views[k])-a)) for a in (0, 90, 180, -90)) < 12 and pictures[k].close == (self.top is not None)]; gone = np.concatenate(gone) if gone else np.zeros((0, 4)); gone = gone[gone[:, 3] < 2]
            if len(gone) < 3: break
            near = cKDTree(gone[:, :3])
            for (grid, F), (_, old) in zip([self.body, *([self.top] if self.top else [])], before):      # around there it is not pressed after all
                i = np.flatnonzero(np.abs(F.ravel()) < 2.5); d, _ = near.query(grid.at[i], distance_upper_bound=4., workers=hands()); share = np.zeros(F.size, "f4"); share[i] = (1-smooth(.8, 3.2, np.minimum(d, 4.)))*(1-smooth(6.5, 10, np.hypot(grid.at[i, 0]-face[:, 0].mean(), grid.at[i, 1]-face[:, 1].mean()-7)))*(1-smooth(face[:, 2].min()+1, face[:, 2].min()+4, grid.at[i, 2]))*smooth(face[:, 2].min()-16, face[:, 2].min()-10, grid.at[i, 2]); share = gaussian_filter(share.reshape(F.shape), .5/grid.h); F += share*np.minimum(old-F, 0)

    def combed(self, chin, face=None):
        """The outlines of many pictures never quite agree on a head of hair, and what each takes off leaves a dent. Hair lies in one sweep."""
        grid, F = self.top; i = np.flatnonzero((np.abs(F.ravel()) < 2.5) & (grid.at[:, 2] > chin)); p = grid.at[i]; w = np.zeros(F.size, "f4"); w[i] = smooth(chin, chin+3, p[:, 2])*(1 if face is None else smooth(7, 10, cKDTree(face).query(p)[0])); w = gaussian_filter(w.reshape(F.shape), .4/grid.h); F += w*np.clip(gaussian_filter(F, .9/grid.h)-.12-F, -.12, .6)      # but a gap between two buns stays one

    def carve(self, pictures, views, chin, face=None, slack=.5):
        """What only a picture from above can tell: that there is nothing between two buns, or behind a crown. Level pictures have the outline itself, so they keep a little more than it draws."""
        for grid, F in [self.body, *([self.top] if self.top else [])] if pictures else ():
            i = np.flatnonzero((np.abs(F.ravel()) < 6) & (grid.at[:, 2] > chin)); p = grid.at[i]
            if not len(i): continue
            much = smooth(chin, chin+4, p[:, 2])*(1 if face is None else smooth(4, 7, cKDTree(face).query(p)[0])); cut = np.max(together(lambda k: np.clip(beyond(pictures[k], views[k], p), -3, 3), pictures), 0)-slack; add = np.zeros(F.size, "f4"); add[i] = much*np.clip(cut-F.ravel()[i], 0, 6)*(cut > -.3); F += gaussian_filter(add.reshape(F.shape), .3/grid.h)

    def trim(self, pictures, views, chin, soft=.35):
        """No jaw and no neck stands further out than the head pictures draw it. What two of them leave outside their outlines goes."""
        close = [k for k in pictures if pictures[k].close]
        if len(close) < 3: return
        def bare(k): s = np.exp(views[k].v[3]); m = pictures[k].mask > .5; m = distance_transform_edt(np.pad(m, 1, mode="edge"))[1:-1, 1:-1] > .75*s; m = distance_transform_edt(~m) < .75*s; return gaussian_filter(np.where(m, -distance_transform_edt(m), distance_transform_edt(~m)), .1*s)/s      # its outline without the loose hair
        lines = dict(zip(close, together(bare, close)))
        for grid, F in [self.body, *([self.top] if self.top else []), *([self.near] if self.near is not None else [])]:
            i = np.flatnonzero((np.abs(F.ravel()) < 3) & (grid.at[:, 2] > chin-6) & (grid.at[:, 2] < chin+10)); p = grid.at[i]
            if not len(i): continue
            def past(k): q, v = pictures[k], views[k]; u = q.on(v(p)); ok = ((u > 2) & (u < [q.wide-3, q.tall-3])).all(1) & (u[:, 1] < (q.floor or 1e9)-3); return np.where(ok, map_coordinates(lines[k], [u[:, 1]-.5, u[:, 0]-.5], order=1, mode="nearest"), -9)
            far = np.stack(together(past, close)); ahead = [i for i, k in enumerate(close) if abs(turned(side_now(views[k]))) < 12]; agree = lambda some: np.sort(far[some], 0)[(len(some)-1)//2]; own = agree(ahead) if ahead else None      # as far as at least half of some pictures go. How wide a jaw is only the front tells
            alike = {}                                                   # from the left and from the right, from before and from behind an outline is the same, so those agree on it first
            for j, k in enumerate(close): alike.setdefault(int(((side_now(views[k])+15) % 180)//30), []).append(j)
            far = np.maximum(far, -3); say = np.stack([agree(j) for j in alike.values()]); rest = [j for j in range(len(close)) if j not in ahead]; held = far[rest].max(0) if rest and len(ahead) < 2 else np.zeros(len(p)); far = np.max([s if len(j) > 1 or len(say) < 2 else np.minimum(s, np.delete(say, i_, 0).max(0)) for i_, (j, s) in enumerate(zip(alike.values(), say))], 0)      # and one that no other is like needs others to say so too
            if own is not None: own = np.where(held > -.3, own, np.minimum(own, .5)); jaw = smooth(chin-3.5, chin-1.5, p[:, 2])*(1-smooth(chin+4.4, chin+6, p[:, 2])); far = np.where(own > far, far+jaw*(np.maximum(own, -.29)-far), far)      # and where no other picture is near its own edge, a front one that is wrong takes little
            w = smooth(chin-6, chin-3.5, p[:, 2])*(1-smooth(chin+6.5, chin+10, p[:, 2])); f = F.ravel()[i]; add = np.zeros(F.size, "f4"); add[i] = w*np.clip(far-.1-f, 0, 2.)*(far > -.3); add = add.reshape(F.shape); F += gaussian_filter(add, soft/grid.h)

    def crowned(self, pictures, views, face, stands=()):
        """A head of hair is round from halfway round too. What two head pictures leave outside, a corner that only the front and the side never saw or a dip before a bun, was filled in and goes. What stands on it is as it was found."""
        close = [k for k in pictures if pictures[k].close]; low = face[:, 2].min()+6.5
        if len(close) < 6: return
        lines = dict(zip(close, together(lambda k: knobs.outline(pictures[k], views[k], 1.2), close)))
        for grid, F in [self.body, *([self.top] if self.top else []), *([self.near] if self.near is not None else [])]:
            for _ in range(3):
                i = np.flatnonzero((np.abs(F.ravel()) < 3) & (grid.at[:, 2] > low)); p = grid.at[i]
                if not len(i): break
                def past(k): q = pictures[k]; u = q.on(views[k](p)); ok = ((u > 2) & (u < [q.wide-3, q.tall-3])).all(1); return np.where(ok, map_coordinates(lines[k], [u[:, 1]-.5, u[:, 0]-.5], order=1, mode="nearest"), -3)
                far = np.sort(np.stack(together(past, close)), 0)[-2]; w = smooth(low, low+3.5, p[:, 2])*smooth(3, 6, cKDTree(face).query(p)[0])
                if len(stands): w *= smooth(.3, 2, np.min([knobs.outside(b, p) for b in stands], 0))
                add = np.zeros(F.size, "f4"); add[i] = w*np.clip(far-.1-F.ravel()[i], 0, 2)*(far > -.3); F += gaussian_filter(add.reshape(F.shape), .3/grid.h)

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
        own = nearest((rest < -.35*np.where(leg < rest+.01, 6, 9)) | (rest < 0) & (rest < arm-2) | (arm < 0) & (along < .12), (arm < 0) & (along > .3) & (arm < rest)); apart = min(max(np.degrees(np.arctan2(abs(d[0]), -d[2])) for d in l.joints[1:3]-l.joints[0]) for l in self.arms) >= 25      # by the upper arm or by the hand
        near_, i = cKDTree(self.shoulders).query(q); way = np.array([l.joints[1]-l.joints[0] for l in self.arms]); way /= np.linalg.norm(way, axis=1, keepdims=True); to = np.array([[-np.sign(l.joints[1][0]-l.joints[0][0]), 0, 0] for l in self.arms]); to = to-(to*way).sum(1, keepdims=True)*way; to /= np.linalg.norm(to, axis=1, keepdims=True); inward = ((q-self.shoulders[i])*to[i]).sum(1)      # how far towards the body from the middle of the arm
        if apart: self.arms = []; self.sleeved(limbs)      # held out, the wedge between arm and ribs is only what outlines cannot tell from cloth. Lifted along it would swell the back and tear
        else: self.between[2] = side(own == 1)
        # between an arm and the side it hangs beside no picture sees. What is thin there is neither of them
        ball = lambda n: np.linalg.norm(np.stack(np.meshgrid(*[np.arange(-n, n+1)]*3, indexing="ij")), axis=0) <= n+.3
        def cells_(m): out = np.zeros(full.shape, bool); out[full] = m; return out
        A, B = cells_(own == 1), cells_(own != 1); by = lambda M: distance_transform_edt(~M)[full]*h < 5.5; thin = lambda M, cm: ~binary_opening(M, ball(max(1, round(cm/h))))[full]; by_a, by_b, thin_a, thin_b = together(lambda f: f(), (lambda: by(A), lambda: by(B), lambda: thin(A, 1.6), lambda: thin(B, 2.6)))
        gone = (own != 1) & by_a & thin_b & (q[:, 2] > np.mean([l.joints[0][2] for l in legs])+4) | (own == 1) & by_b & thin_a & (along < 1.8); gone &= cKDTree(self.shoulders).query(q)[0] > .06*TALL; self.gone = side(gone) if gone.any() and not apart else None
        self.hip = np.mean([l.joints[0][2] for l in legs])-3; low = (q[:, 2] < self.hip) & (q[:, 2] > .1*TALL) & (own != 1)
        def cells(m): out = np.zeros(full.shape, bool); out[full] = m & low; return out
        def cloth(): return binary_opening(cells(leg > 1.2), iterations=max(1, round(.9/h))) | cells(leg > 2.8)
        m = cloth(); wide = m.sum((0, 1)); end = int((.1*TALL-grid.lo[2])/h)+2
        if wide[end:end+5].mean() > .6*np.median(wide[end:][wide[end:] > 0]): low = (q[:, 2] < self.hip) & (q[:, 2] > .012*TALL) & (own != 1); m = cloth()      # a gown goes on to the floor, shoes do not begin at the shins
        name, n = label(m); size = np.bincount(name.ravel())[1:] if n else np.zeros(0); m = np.isin(name, [k+1 for k in range(n) if size[k] > .01*low.sum()])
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
        legs = sorted((l for l in limbs if "leg" in l.name), key=lambda l: l.joints[0][0]); hang = self.piece(1); step = 2; T = np.radians(np.arange(-180, 180, step)); to = np.stack([np.sin(T), np.cos(T)], 1); Z = np.arange(min(self.hip-60, max(self.body[0].at[(self.between[1] < 0) & (self.body[1].ravel() < 0) if self.between[1].ndim == 1 else ((self.between[1] < 0) & (self.body[1] < 0)).ravel(), 2].min()-3, .5)), self.hip+2.5, .5); far = np.arange(2, 60, .2)
        mid = np.mean([[np.interp(-Z, -l.joints[:, 2], l.joints[:, i]) for i in (0, 1)] for l in legs], 0).T; xy = mid[:, None, None]+to[None, :, None]*far[None, None, :, None]; at = np.concatenate((xy, np.broadcast_to(Z[:, None, None, None], (*xy.shape[:3], 1))), 3).reshape(-1, 3); on, all_ = (np.concatenate(together(lambda i: f(at[i]) < 0, batches(len(at), 400000))).reshape(xy.shape[:3]) for f in (hang, self))
        some = on.any(2); R = np.where(some, far[len(far)-1-on[..., ::-1].argmax(2)], np.nan); rows = np.flatnonzero(some.sum(1) > 40/step)
        if len(rows) < 12: return
        round_ = some[rows[:len(rows)//3]][:, np.abs(np.degrees(T)) > 150].mean() > .5; K = np.zeros(R.shape); deg = np.degrees(T)      # a skirt goes all the way round, and shows it by its hem, for higher up a knee may touch it. A coat ends where it stands out most at either side
        for a in rows:
            i = np.flatnonzero(some[a]); K[a] = 1; R[a] = np.interp(deg, deg[i], R[a][i], period=360)
            if not round_: x = np.abs(R[a]*np.sin(T))*some[a]; lo, hi = (np.where(m, x, -1).argmax() for m in (T < 0, T > 0)); K[a] = (np.arange(len(T)) >= lo) & (np.arange(len(T)) <= hi)
        hem = Z[rows[0]]; low = Z[(Z > hem-5) & (Z < hem-1.5)]; turn = np.radians(np.arange(-120, 121, 15)); d = np.stack([np.sin(turn), -np.cos(turn)], 1); slim = []
        for l in legs:                                                 # how wide the legs are shows just under the hem, and only there
            c = np.stack([np.interp(-low, -l.joints[:, 2], l.joints[:, i]) for i in (0, 1)], 1); q = np.concatenate((c[:, None, None]+d[None, :, None]*np.arange(1, 14, .1)[None, None, :, None], np.broadcast_to(low[:, None, None, None], (len(low), len(d), 130, 1))), 3); full = self(q.reshape(-1, 3)).reshape(q.shape[:3]) < 0; end = np.where(full.all(2), 129, (~full).argmax(2)); slim.append(np.median(l.near(np.take_along_axis(q, end[..., None, None], 2).reshape(-1, 3))[0]))
        self.slim = float(np.clip(np.mean(slim), -2.5, 0)) if len(low) else 0.; a, b = rows[0], rows[-1]; kept = K.copy(); K = np.maximum.accumulate(K, 0); whole = np.nan_to_num(R, nan=2.)
        for i in range(a+1, len(Z)): inside = all_[i] & (far <= np.maximum(whole[i-1], 6)[:, None]+1); whole[i] = np.where(kept[i] > 0, R[i], np.where(inside.any(1), far[len(far)-1-inside[:, ::-1].argmax(1)], whole[i-1]))      # and goes on up under the hip, an arm beside it left out
        good = (kept > 0) & (Z > hem+3)[:, None] & (R > 0); R = np.where(kept > 0, R, whole); fall = np.linspace(-1, 1, len(Z)); X = np.stack((np.ones(len(Z)), fall, fall**2-1/3), 1); W = np.where(good, 1., 0)+np.where(~good & (np.arange(len(Z)) > a)[:, None] & np.isfinite(R) & (K > 0), .1, 0); R = np.nan_to_num(R, nan=float(np.nanmedian(R[rows]))); w = W
        for _ in range(8):                                             # cloth falls smoothly from the hip to its hem, and where the outlines dent it a leg was in the way
            C = np.linalg.solve(np.einsum("zt,zi,zj->tij", w, X, X)+np.diag([1e-3, .02, 3.])*(1+w.sum(0)[:, None, None]*.05), np.einsum("zt,zi,zt->ti", w, X, R)[..., None])[..., 0]; bad = R-X @ C.T; w = W/(1+(np.where(bad < 0, 2.5, 1)*bad/1.2)**2)
        ok = W.sum(0) > 5
        if ok.sum() < 20: return
        C = np.stack([np.interp(deg, deg[ok], C[ok, i], period=360) for i in range(3)], 1); R = np.maximum(gaussian_filter(X @ C.T, (0, 2), mode=("nearest", "wrap")), 4); out = gaussian_filter(np.where(np.arange(len(Z))[:, None] > a, whole, 0)-R, (2, 1.5), mode=("nearest", "wrap")); R += np.clip(out, -2, 2)*smooth(self.hip-8, self.hip, Z)[:, None]      # and comes out of the figure without a step
        if round_:                                                     # few pictures hold too much in front of the legs. A coat shows its front edge from both sides, at the same place
            some, tilts = np.arange(40, 165), np.arange(-15, 16, 2.5); each = [self.fringe(w, some, tilts, deg, Z, R, mid, hem, pictures, views) for w in (-1, 1)]; a_, b_ = (some[s.max(1).argmax()] for s in each); score = sum(each); best = np.unravel_index(score.argmax(), score.shape); opens = min(s.max() for s in each) > 5 and abs(a_-b_) < 8 and score[best] > 10
            if opens: opens = all([self.parts(w, some[best[0]], tilts[best[1]], deg, Z, R, mid, hem, pictures, views) for w in (-1, 1)])      # stripes on a skirt run down it too, with the same cloth on both sides of them
            if opens: round_ = False; self.edge = (float(some[best[0]]), float(tilts[best[1]]), float(score[best]))
        else: opens = False
        self.gown = bool(round_ and hem < .1*TALL)
        if self.gown: full = np.where(all_.all(2), far[-1], far[(~all_).argmax(2)]); R = np.maximum(gaussian_filter(np.where(np.arange(len(Z))[:, None] >= a, full, full[a]), (2, 2.5), mode=("nearest", "wrap")), 4)      # one that hides the legs to the floor is all there is down there, up to where the air begins, and is what the outlines draw
        if self.gown: j = np.searchsorted(Z, hem+.05*TALL); more = np.clip((R[j]-R[j+30])/15, 0, .35); R[:j] = R[j]+more*(Z[j]-Z[:j, None]); mid[:j] = mid[j]      # pictures look down on a hem a little, so their outlines round it off, and shoes stand out of it. It goes on as it falls right above
        at = np.concatenate((mid[:, None]+to*(R[..., None]-.3), np.broadcast_to(Z[:, None, None], (*R.shape, 1))), 2).reshape(-1, 3); yes, all_ = np.zeros(R.size), np.full(R.size, 1e-6)
        for k in (k for k in pictures if not pictures[k].close):       # each spot is there if the picture that looks straight at it says so
            q = pictures[k]; u = q.on(views[k](at)); w = np.tile(np.maximum(-(to @ views[k].turn[1][:2]), 0)**40, len(Z)); all_ += w; yes += w*map_coordinates(gaussian_filter(q.veiled(np.exp(views[k].v[3])).astype("f4"), .3*np.exp(views[k].v[3])), [u[:, 1]-.5, u[:, 0]-.5], order=1)
        yes = (yes/all_).reshape(R.shape); size_ = np.radians(step)*np.median(R[rows]); lo, hi = -180., 180.
        if opens: hi = self.edge[0]+self.edge[1]*np.clip((Z-hem)/20, -.2, 1.2)[:, None]; lo = -hi
        elif not round_:
            ends = np.array([[deg[np.flatnonzero(kept[i])[[0, -1]]]] for i in rows[Z[rows] > hem+2]])[:, 0]; lo, hi = np.median(ends, 0); wide_ = .5*(hi-lo); some, tilts = np.arange(wide_-8, wide_+36), np.arange(-15, 16, 2.5); score = sum(self.fringe(w, some, tilts, deg, Z, R, mid, hem, pictures, views) for w in (-1, 1))-.1*np.abs(some-wide_)[:, None]; best = np.unravel_index(score.argmax(), score.shape); on, tilt = (some[best[0]], tilts[best[1]]) if score[best] > 5 else (wide_, 0.); self.edge = (float(on), float(tilt), float(score[best])); hi = on+tilt*np.clip((Z-hem)/20, -.2, 1.2)[:, None]; lo = -hi      # both sides are cut alike
        ends = np.full(len(T), np.nan)
        for i in range(len(T)):                                        # where it ends shows against the backdrop, and not before a leg
            m = np.flatnonzero((yes[:, i] < .5) & (Z < hem+20))
            if len(m) and m[-1] > 2 and np.min(lo) < deg[i] < np.max(hi): g = m[-1]; ends[i] = Z[g]+.5*(.5-yes[g, i])/max(yes[g+1, i]-yes[g, i], 1e-3)
        sure = np.isfinite(ends); X = np.stack((np.ones(len(T)), np.sin(T/2), np.cos(T)+1, np.sin(T)), 1); w = sure*1.
        if sure.sum() < 8: ends, sure = np.where(np.abs(deg) < 400, hem, 0.), np.ones(len(T), bool); w = sure*1.
        low = np.median(ends[sure]); c = np.zeros(4)
        for _ in range(12): c = np.linalg.solve((X*w[:, None]).T @ X+np.diag([1e-3, 1, .5, 1]), (X*w[:, None]).T @ np.where(sure, ends-low, 0)); w = sure/(1+((np.where(sure, ends, 0)-low-X @ c)/.7)**2)
        line = low+X @ c; slit = sure & (ends > line+(5 if self.gown else 1.5))
        K = (Z[:, None]-line[None])/np.sqrt(1+(np.gradient(line)/size_)**2)[None]; K = np.minimum(K, 9.); at_ = np.radians(deg)*np.median(R[rows[:20]], 0); run = np.split(np.flatnonzero(slit), np.flatnonzero(np.diff(np.flatnonzero(slit)) > 2)+1)
        for i in run:                                                  # a slit is two straight edges that meet
            if len(i) < 2: continue
            i = np.arange(max(i[0]-1, 0), min(i[-1]+2, len(T))); high = np.maximum(np.where(sure[i], ends[i], line[i])-line[i], 0); fits = [(np.abs(np.maximum(1-np.abs(at_[i]-x)/w, 0)*h-high).sum(), x, w, h) for x in np.linspace(at_[i[0]], at_[i[-1]], 25) for w in np.linspace(.8, .75*np.ptp(at_[i])+1, 12) for h in high.max()*np.linspace(.8, 1.3, 8)]; _, x, w, h = min(fits); side = np.abs(at_-x)[None]; up = Z[:, None]-line[None]; long = np.hypot(w, h); K = np.minimum(K, np.where(up*h-side*w > h*h, np.hypot(side, up-h), (side*h+up*w-w*h)/long))
        if not round_: K = np.minimum(K, np.minimum(deg-lo, hi-deg)*np.radians(1)*R)
        wide = len(T)//2; K = np.concatenate((K[:, wide:], K, K[:, :wide]), 1)
        for k in pictures:                                             # and it is painted as cloth where the backdrop shines through it
            if pictures[k].close: continue
            q = pictures[k]; size = np.exp(views[k].v[3]); u = np.floor(q.on(views[k](at[K[:, wide:wide+len(T)].ravel() > 0]))).astype(int); u = u[((u >= 0) & (u < [q.wide, q.tall])).all(1)]; there = np.ones(q.mask.shape, bool); there[u[:, 1], u[:, 0]] = False; q.mask = np.where(distance_transform_edt(there) < size, q.veiled(size), q.mask); own = q.mask > .5; q.away = distance_transform_edt(~own)-distance_transform_edt(own)
        self.under = np.concatenate((out[:, wide:], out, out[:, :wide]), 1); self.beside = [l for l in limbs if "arm" in l.name]; self.legs, self.sheet = (legs, Z, mid), (Z, wide, step, mid, np.concatenate((R[:, wide:], R, R[:, :wide]), 1), K)

    def stands(self, legs):
        """Nobody sees the legs under a gown, and what the pictures took for them were folds. They are those of a plain person, and stand in plain shoes, whose tips show."""
        J = [l.joints for l in legs]; mid = np.mean([j[[0, 2], 0] for j in J], (0, 1)); y0, y2 = (np.mean([j[i][1] for j in J]) for i in (0, 2)); z0, z2 = np.mean([j[0][2] for j in J]), .055*TALL
        c = np.array([np.interp(z2, self.sheet[0], self.sheet[3][:, i]) for i in (0, 1)]); room = [self.lies(np.array([[mid+.048*TALL*s, c[1]-9, z2]]))[0] for s in (-1, 1)]; y2 = max(y2, c[1]-min(room)+.14*TALL)      # the shoes stand well inside the hem
        for l in legs: s = np.sign(l.joints[0][0]-mid); l.joints[:] = [[mid+.047*TALL*s, y0, z0], [mid+.045*TALL*s, .5*(y0+y2)-.01*TALL, .5*(z0+z2)], [mid+.045*TALL*s, y2, z2], [mid+.048*TALL*s, y2-.075*TALL, .022*TALL]]; l.radii[:] = np.array([.05, .034, .025, .02])*TALL
        top = z0-.03*TALL; a = np.array([l.joints for l in legs]); grid = Grid((a[..., 0].min()-8, a[..., 1].min()-8, -1.2), (a[..., 0].max()+8, a[..., 1].max()+10, top+1), .25); q = grid.at; F = np.full(len(q), 99., "f4")
        for l in legs:
            hip, knee, foot, toe = l.joints; heel = foot+[0, .02*TALL, 0]; heel[2] = .021*TALL; tip = toe.copy(); tip[2] = .019*TALL; t = np.clip(((q-heel) @ (tip-heel))/((tip-heel) @ (tip-heel)), 0, 1); sole = np.linalg.norm((q-heel-t[:, None]*(tip-heel))*[1, 1, .9], axis=1)-TALL*(.0205+.003*np.sin(np.pi*np.clip(t, 0, 1))); z = np.array([foot[2], knee[2], hip[2]]); shin = np.hypot(q[:, 0]-np.interp(q[:, 2], z, [foot[0], knee[0], hip[0]]), q[:, 1]-np.interp(q[:, 2], z, [foot[1], knee[1], hip[1]]))-TALL*np.interp(q[:, 2], [z[0], .6*z[0]+.4*z[1], z[1], z[2]], [.021, .031, .031, .05]); shin = np.maximum(shin, .03*TALL-q[:, 2]); h = np.clip(.5+.5*(shin-sole)/2, 0, 1); F = np.minimum(F, shin+(sole-shin)*h-2*h*(1-h))
        F = np.maximum(F, .3-q[:, 2]); self.feet = grid, gaussian_filter(F.reshape(grid.n), .8).astype("f4"), top

    def fringe(self, way, some, tilts, deg, Z, R, mid, hem, pictures, views):
        """How well a line down the picture from one side shows the front edge of a coat, at every angle and every lean."""
        k = max((k for k in pictures if not pictures[k].close and pictures[k].over is None), key=lambda k: -(views[k].turn[1][:2] @ [way, 0])); q, v = pictures[k], views[k]
        if -(v.turn[1][:2] @ [way, 0]) < .8: return np.zeros((len(some), len(tilts)))
        size = np.exp(v.v[3]); grey = q.rgb.mean(2); grey = gaussian_filter(grey, .12*size)-gaussian_filter(grey, .5*size); grey = grey*(q.away < -3.5*size); z = np.arange(hem+1, hem+22, .25); c = np.stack([np.interp(z, Z, mid[:, i]) for i in (0, 1)], 1)
        def one(d, t): a = way*(d+t*(z-hem)/20); r = map_coordinates(R, [(z-Z[0])/.5, (a-deg[0])/(deg[1]-deg[0])], order=1, mode="nearest"); a = np.radians(a); u = q.on(v(np.c_[c+r[:, None]*np.stack((np.sin(a), np.cos(a)), 1), z])); return np.clip(map_coordinates(grey, [u[:, 1]-.5, u[:, 0]-.5], order=1), -.03, .03).mean()
        score = np.array([[one(d, t) for t in tilts] for d in some]); return gaussian_filter(maximum_filter((score-np.median(score))/max(score.std(), 1e-3), (7, 3)), (1, .5))

    def parts(self, way, d, t, deg, Z, R, mid, hem, pictures, views):
        """Whether a line down the picture from one side has something else before it than behind it, as the edge of a coat has a leg."""
        k = max((k for k in pictures if not pictures[k].close and pictures[k].over is None), key=lambda k: -(views[k].turn[1][:2] @ [way, 0])); q, v = pictures[k], views[k]; size = np.exp(v.v[3]); z = np.arange(hem+1.5, hem+22, .25); c = np.stack([np.interp(z, Z, mid[:, i]) for i in (0, 1)], 1); soft = [gaussian_filter(q.rgb[..., i], .15*size) for i in range(3)]
        def row(off):
            a = way*(d+t*(z-hem)/20); r = map_coordinates(R, [(z-Z[0])/.5, (a-deg[0])/(deg[1]-deg[0])], order=1, mode="nearest"); a = np.radians(a); u = q.on(v(np.c_[c+r[:, None]*np.stack((np.sin(a), np.cos(a)), 1), z]))+[off*size, 0]; at = [u[:, 1]-.5, u[:, 0]-.5]; own = map_coordinates(q.away, at, order=1) < -.3*size; return np.stack([map_coordinates(m, at, order=1) for m in soft], 1), own
        cols = {o: row(o) for o in np.r_[np.arange(-4, -.9, .5), np.arange(1, 4.1, .5)]}; tone = {o: np.median(c[m], 0) if m.sum() > 12 else np.full(3, np.nan) for o, (c, m) in cols.items()}; a, b = (np.nanmedian([tone[o] for o in tone if (o < 0) == s], 0) for s in (True, False)); within = np.nanmean([np.abs(tone[o]-(a if o < 0 else b)).sum() for o in tone]); return bool(np.abs(a-b).sum() > max(.10, 1.5*within))

    def lies(self, p, edge=False):
        """How far out the cloth lies at the height and the side of some places, and how far in from its edges."""
        Z, wide, step, mid, R, K = self.sheet; v = p[:, :2]-np.stack([np.interp(p[:, 2], Z, mid[:, i]) for i in (0, 1)], 1); at = [(p[:, 2]-Z[0])/.5, wide+(np.degrees(np.arctan2(v[:, 0], v[:, 1]))+180)/step]; r = map_coordinates(R, at, order=1, mode="nearest")
        return (r, map_coordinates(K, at, order=1, mode="nearest"), np.linalg.norm(v, axis=1)) if edge else r

    def hung(self, p, thick=.6):
        r, k, far = self.lies(p, True); h = thick/2; return np.maximum(np.hypot(far-r+h, np.maximum(h-k, 0))-h, p[:, 2]-self.hip-2).astype("f4")      # its edges are round

    def trimmed(self, p, h=.3):
        """Cloth ends in a line. The corners of its facets that lie round its edge move onto that line, or a hem comes out as uneven as the facets that cross it."""
        p = p.astype("f8"); on = np.flatnonzero((self.lies(p, True)[1] < .4*h) & (p[:, 2] < self.hip)); mid = lambda q: np.stack([np.interp(q[:, 2], self.sheet[0], self.sheet[3][:, i]) for i in (0, 1)], 1)
        for _ in range(3):
            q = p[on]; k = self.lies(q, True)[1]; g = np.stack([self.lies(q+a, True)[1]-self.lies(q-a, True)[1] for a in .1*np.eye(3)], 1)/.2; q = q-(np.clip(k, -h, h)/np.maximum((g*g).sum(1), .25))[:, None]*g
            c = mid(q); v = q[:, :2]-c; q[:, :2] = c+v*((self.lies(q)-h)/np.maximum(np.linalg.norm(v, axis=1), 1e-6))[:, None]; p[on] = q
        return p.astype("f4")

    def inside(self, p, out):
        """The figure where it lies under the cloth. What stands well out from it, a pouch or a holster, stays."""
        i = np.flatnonzero((p[:, 2] < self.hip+2.5) & (out < 3)); i = i[~self.handy(p[i])]; q = p[i]
        if not len(i): return out
        Z, wide, step, mid, _, _ = self.sheet; r, k, far = self.lies(q, True); v = q[:, :2]-np.stack([np.interp(q[:, 2], Z, mid[:, j]) for j in (0, 1)], 1); over = map_coordinates(self.under, [(q[:, 2]-Z[0])/.5, wide+(np.degrees(np.arctan2(v[:, 0], v[:, 1]))+180)/step], order=1, mode="nearest"); out = out.copy(); out[i] = np.maximum(out[i], np.where(k > -1, far-r+(.35 if self.seated else 1.1)-20*smooth(1.4, 3, over)-3.5*smooth(self.hip-1.5, self.hip+1, q[:, 2])-3*(1-smooth(-1, 0, k)), -9)); return out

    def seat(self, legs, top, hem):
        """The legs as they show through their cloth, up to the hip, and the cloth laid over them."""
        self.feet = *stance.solid(legs, top), top; self.fork, self.seated, self.hem = legs, True, hem; Z, wide, step, mid, R, K = self.sheet; grid, F, _ = self.feet; T = np.radians((np.arange(R.shape[1])-wide)*step-180); far = np.arange(2, 40, .25)
        at = np.concatenate(((mid[:, None, None]+np.stack([np.sin(T), np.cos(T)], 1)[None, :, None]*far[:, None]), np.broadcast_to(Z[:, None, None, None], (len(Z), len(T), len(far), 1))), 3).reshape(-1, 3); edge = np.minimum(at-grid.lo, grid.lo+grid.n*grid.h-at).min(1); w = 1-smooth(top-9, top, at[:, 2]); on = (np.maximum(self.body[0].sample(self.body[1], at), -1.5)*(1-w)+w*np.where(edge < grid.h, 2, grid.sample(F, at)) < 0).reshape(len(Z), len(T), len(far))      # it lies on what the figure is there, and never in it
        out = np.where(on.any(2), far[len(far)-1-on[..., ::-1].argmax(2)], 0); need = np.maximum(out+.9-R, 0); R = R+np.maximum(gaussian_filter(maximum_filter(need, (9, 9)), (4, 4)), need); end = self.hip+2; near = gaussian_filter(np.maximum.accumulate(maximum_filter(out, (1, 5))[::-1])[::-1], (2, 2)); w = smooth(end-14, end, Z)[:, None]*(near > 4); self.sheet = Z, wide, step, mid, R+w*np.minimum(near+.45-R, 0), K      # it falls from the belt, close to the hip, and over the seat it hangs free

    def eases(self, p):
        """Where the cloth begins the hips are as wide as they are, with no step."""
        return 3*smooth(self.hip-5, self.hip+1, p[:, 2]) if self.seated else 0

    def parted(self, p, out):
        """The legs with a gap between them from the crotch down."""
        legs, _, _ = self.legs; top = np.mean([l.joints[0][2] for l in legs])-.06*TALL; i = np.flatnonzero((p[:, 2] < top) & (out < 1.5)); q = p[i]
        if not len(i): return out
        a, b = (np.stack([np.interp(-q[:, 2], -l.joints[:, 2], l.joints[:, k]) for k in (0, 1)], 1) for l in legs); way = b-a; t = ((q[:, :2]-a)*way).sum(1)/(way*way).sum(1); between = smooth(0, .22, np.minimum(t, 1-t)); d = np.min([l.near(q)[0] for l in legs], 0); own = self.handy(q)      # a hand that hangs lower than the crotch is no coat
        out = out.copy(); hem = self.sheet[0][np.flatnonzero((self.sheet[5] > 0).any(1)).min()]; round_ = 9*smooth(top-18, top, q[:, 2])**3+(1.2 if self.gown else 5)*(1-smooth(hem-7, hem, q[:, 2]))+self.slim*(1-smooth(hem, top, q[:, 2])); out[i] = np.where(own, out[i], np.maximum(out[i], d-.3-np.minimum(round_, 9*smooth(top-6, top, q[:, 2])**2+6*(1-between)))); return out      # beside and behind a leg the outlines hold the coat too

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
            if k >= kit.FIRST: return self.kit.things[k-kit.FIRST](p).astype("f4")
            out = self(p, False) if not self.sleeves or k not in (0, 5) else self.told(p, False)[k == 5]
            if k < 0: return self.stood(p, out) if self.sheet is not None else out
            all_ = out
            if self.sheet is not None and k == 0: out = self.parted(p, out)
            for j, wall in self.between.items():
                d = self.body[0].sample(wall, p)
                if j == 1: d = np.maximum(d, p[:, 2]-self.hip-1)+(self.eases(p) if k == 0 else 0)
                out = np.maximum(out, d if j == k else -d) if k in (0, j) else out
            if self.gone is not None: out = np.maximum(out, -self.body[0].sample(self.gone, p))
            if self.sheet is not None and k == 0: out = self.inside(p, self.stood(p, out, all_))
            if self.kit is not None and k == 0: out = self.kit.under(p, out)
            for hand in self.hands if k in (0, 5) else (): t, near = hand.past(p); out = np.where(near, np.maximum(out+.06*smooth(hand.START+.1, hand.START+.6, t), t-hand.START-.6), out)      # its end lies just under the hand, and the hand's under it, or their rims show as a line
            return out.astype("f4")
        return f

    def lower(self, lo, hi, rough):
        if self.feet is None: return [(0, self.piece(0), lo, hi, rough)]
        g, _, top = self.feet; return [(0, self.piece(0), np.r_[np.maximum(lo[:2], g.lo[:2]), g.lo[2]+g.h], np.r_[np.minimum(hi[:2], g.lo[:2]+g.n[:2]*g.h), top+.4], .25), (0, self.piece(0), np.r_[lo[:2], top], hi, rough)]      # boots have edges

    def mesh(self, fine=.15, rough=.45):
        """Its surface, and which piece every point is of: 0 the figure, 1 what hangs, 2 the arms, 6 hair that hangs."""
        from .bones import lumps
        from .bring import mesh
        parts = []; box = self.body[0]; lo, hi = box.lo+box.h, box.lo+box.n*box.h-box.h; cut = None if self.top is None else self.low+6
        if cut is None: parts += self.lower(lo, hi, .5*(fine+rough))
        else: parts += [(0, self.piece(0), np.r_[np.minimum(lo[:2], self.top[0].lo[:2]), cut], np.r_[hi[:2], self.top[0].lo[2]+(self.top[0].n[2]-1)*self.top[0].h], fine), *self.lower(lo, np.r_[hi[:2], cut+.6], rough)]
        if 1 in self.between:
            a, b = lo, np.r_[hi[:2], self.hip+2.5]
            if self.gown: m, far = self.sheet[3], self.sheet[4].max()+2; a, b = np.r_[np.minimum(a[:2], m.min(0)-far), a[2]], np.r_[np.maximum(b[:2], m.max(0)+far), b[2]]      # it may stand out further than the outlines did
            parts.append((1, self.piece(1), a, b, rough if self.sheet is None else .3))
        if self.trail is not None: g = self.trail[0]; parts.append((6, self.piece(6), g.lo+g.h, g.lo+(g.n-1)*g.h, .2))
        # a bent arm leaves the line of its sleeve
        if self.sleeves: far = np.concatenate([[a.at-9*np.ones(3), a.at+9, a.at+a.way*a.long*2.4-9, a.at+a.way*a.long*2.4+9] for a in self.sleeves]+[a.limb.joints[1:3]+o for a in self.sleeves for o in (-9, 9)]); parts.append((5, self.piece(5), np.maximum(lo, far.min(0)), np.minimum(np.r_[hi[:2], self.top[0].lo[2]+(self.top[0].n[2]-1)*self.top[0].h if self.top else hi[2]], far.max(0)), .2))
        if self.arms: far = np.concatenate([l.joints for l in self.arms]); parts.append((2, self.piece(2), np.maximum(lo, far.min(0)-15), np.minimum(np.r_[hi[:2], cut or hi[2]], far.max(0)+15), .3))
        for hand in self.hands: ends = np.array([hand.at, hand.at+20*hand.way]); parts.append((2, lambda p, hand=hand: (lambda t: np.where(t[1], np.maximum(self(p)+.06*(1-smooth(hand.START, hand.START+.5, t[0])), hand.START-t[0]), 9.).astype("f4"))(hand.past(np.asarray(p))), ends.min(0)-9, ends.max(0)+9, .16))
        for i, t in enumerate(self.kit.things if self.kit is not None else ()): far = np.hypot(t.big, t.deep/2)+1; mid = t.at-t.deep/2*t.turn[:, 2]; parts.append((kit.FIRST+i, self.piece(kit.FIRST+i), mid-far, mid+far, fine))
        P, N, F, K, n = [], [], [], [], 0
        for k, field, a, b, h in parts:
            p, q, f = mesh(field, a, b, h)
            if k == 1 and self.sheet is not None: p = self.trimmed(p)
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
        if i in q.laid: continue                   # laid on the others by itself, so it shows what it shows
        same[m] = np.interp(t, s, 1-blind*smooth(1.2, 2.2, np.where(s < 1, np.interp(s, [0, 1], off[:2]), max(off[1:]))))
    return same


def finely(view): return max(1, round(np.exp(view.v[3])*.1))


def laid(field, p, n, view, q, piece, tree, arms=None, found={}):
    """Where points lie on a picture, how surely it shows them, and how squarely. `found` has what was traced for it before."""
    step = finely(view); _, P, cell, _ = found.get((id(q), step)) or traced(field, [(view, q, step)])[0]
    deep = np.full((len(range(step//2, q.tall, step)), len(range(step//2, q.wide, step))), 1e3, "f4"); deep[cell[:, 1], cell[:, 0]] = (P-view.mid) @ view.turn[1]
    near = tree.query(P)[1]
    if q.bare and arms is not None: c = cell[arms[near] > 0]; deep[c[:, 1], c[:, 0]] = 1e3
    whose = np.full(deep.shape, -1); whose[cell[:, 1], cell[:, 0]] = piece[near]; hand = np.zeros(deep.shape, bool)
    if arms is not None: hand[cell[:, 1], cell[:, 0]] = (arms[near] > 0) & (piece[near] == 0)      # it is one with its arm, and hides no wrist
    px = view(p); d = (p-view.mid) @ view.turn[1]; own = q.on(px); square = -(n @ view.turn[1]); under = own[:, 1] > (q.floor or 1e9); c = np.floor(px/step).astype(int); ok = (own > 1).all(1) & (own < [q.wide-2, q.tall-2]).all(1); c = np.clip(c, 0, np.array(deep.shape[::-1])-1); hide = d-deep[c[:, 1], c[:, 0]]; slack = .12+.8*step/np.exp(view.v[3])/np.clip(square, .15, 1)
    see = ok*(1-smooth(slack, slack+.5, hide))*smooth(0, .05, square); other = whose[c[:, 1], c[:, 0]]; blind = (hide > 2.2) | (square < -.35) | (hide > .15) & (other != piece) & (other >= 0) & ~((piece == 5) & hand[c[:, 1], c[:, 0]])      # nothing at all of what another limb covers, a little of what is only just out of sight
    def faded(whose, piece, a_, b_, gap=.15):                                # and it fades towards the edge of what covers it
        fade = np.ones(len(p))
        for i in np.unique(piece):
            them = (whose != i) & (whose >= 0) & ~(hand if i == 5 else False); m = np.flatnonzero(piece == i)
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


def beside(line, p, brow, chin, ears=()):
    """A lock seen from the front that hangs past a cheek: it comes out of the hair in front of the ear, lies on the skin to where it leaves it and hangs free from there. None where there is no such skin."""
    out = np.sign(line[1, 0]-p[:, 0].mean()); side = p[(out*(p[:, 0]-line[1, 0]) > -3) & (p[:, 2] > chin+3) & (p[:, 2] < brow+4)]
    if len(side) < 50: return None
    ear = side[(side[:, 2] < brow) & (side[:, 1] < np.percentile(side[:, 1], 99))]; ear = np.median(ear[np.argsort(-out*ear[:, 0])[:max(20, len(ear)//60)], 1])-3.4      # an ear stands out most at its back
    ear = next((v[:, 1].min()-.8 for v in ears if (v[:, 0].mean()-p[:, 0].mean())*out > 0), ear)      # and where one was made its own edge is known
    up = np.arange(min(brow, line[1, 2]+2), line[1, 2]+.2, -.25); near = [side[(np.abs(side[:, 2]-z) < .3) & (np.abs(side[:, 1]-ear) < .5)] for z in up]
    if not len(up) or min(map(len, near)) < 1: return None
    skin = np.stack([[out*(out*a[:, 0]).max()+out*.06, ear, z] for a, z in zip(near, up)]); skin[:, 0] = gaussian_filter(skin[:, 0], 2., mode="nearest")-out*.25*(1-smooth(0, 1.5, up[0]-up)); free = line[1:].copy(); s = np.linspace(0, 1, len(free)); free[:, 1] = ear+1.2*s**2+.5*np.sin(np.pi*s); free[:, 0] = out*np.maximum(out*free[:, 0], out*skin[-1, 0]*(1-smooth(0, .35, s))+(out*free[:, 0])*smooth(0, .35, s))
    a = np.concatenate((skin, free)); t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(a, axis=0), axis=1))]; to = np.linspace(0, t[-1], len(line)*2); a = np.stack([np.interp(to, t, a[:, i]) for i in range(3)], 1)
    for _ in range(12): a[1:-1] = .5*a[1:-1]+.25*(a[:-2]+a[2:])
    return a


def strands(field, p, n, view, q, floor, face=None, others=(), ears=(), found={}):
    """The locks of hair that stand off the solid in a picture, from where each leaves the head to its tip."""
    size = np.exp(view.v[3]); step = max(1, round(.035*size)); unit = size/step; u, P, cell, _ = found.get((id(q), step)) or traced(field, [(view, q, step)])[0]; tall, wide = len(range(step//2, q.tall, step)), len(range(step//2, q.wide, step)); y, x = np.mgrid[:tall, :wide]; own = q.mask[step//2::step, step//2::step] > .4
    rgb = np.stack([gaussian_filter(q.rgb[..., c], .4*step)[step//2::step, step//2::step] for c in range(3)], -1); away_ = distance_transform_edt(~own); open_ = away_ > 2*unit; towards = np.median(rgb[own], 0)-np.median(rgb[open_], 0) if open_.sum() > 50 else np.ones(3); lit = rgb @ (towards/max(np.linalg.norm(towards), 1e-6))
    ridge = np.max([gaussian_filter(lit, a*unit)-gaussian_filter(lit, 2.6*a*unit) for a in (.03, .06, .1)], 0)                    # an outline misses what is as thin as a hair, and draws a tuft as one thing. The light on each lock does neither
    cover = np.zeros((tall, wide), bool); c = np.clip((q.on(u)/step).astype(int), 0, [wide-1, tall-1]); cover[c[:, 1], c[:, 0]] = True; cover = binary_closing(np.pad(cover, 4), iterations=3)[4:-4, 4:-4]; off = distance_transform_edt(~cover)/unit; room = ~cover & (y*step < view([[0, 0, floor]])[0, 1]) & (off < 6)
    thick = distance_transform_edt(own)/unit
    m = room & (ridge > np.where(own, .012, .022)) & (away_ < 4*unit); m = binary_closing(np.pad(m, 3))[3:-3, 3:-3] & room; name = label(m, np.ones((3, 3)))[0]; m = np.isin(name, np.flatnonzero(np.bincount(name.ravel()) > .03*unit**2)[1:]); line = thinned(m)
    gy, gx = np.nonzero(line)
    if len(gx) < 5: return None
    at = np.stack((gx, gy), 1); near = np.array(sorted(cKDTree(at).query_pairs(max(1.5, .13*unit)))).reshape(-1, 2); long = np.linalg.norm(at[near[:, 0]]-at[near[:, 1]], axis=1); cost = np.where(long < 1.5, long, 3*long); start = np.flatnonzero(off[gy, gx] < .3)      # where a lock leaves the head. A small gap in the light is no end
    if not len(start): return None
    graph = csr_matrix((cost, near.T), (len(at),)*2); far, back, _ = dijkstra(graph, False, start, return_predecessors=True, min_only=True); far = np.where(np.isfinite(far), far, -1)
    side = np.abs(n @ view.eye) < .35; tree = cKDTree(q.on(view(p[side]))); depth = (p[side]-view.mid) @ view.turn[1]; used = np.zeros(len(at), bool); out = []; home = distance_transform_edt(~cover, return_indices=True)[1]; within = distance_transform_edt(cover) > .6*unit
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
            brow, chin, mid = face[:, 2].max(), face[:, 2].min(), face[:, 1].mean(); root_ = line3[1]; hangs = beside(line3, p, brow, chin, ears) if -view.eye[1]*np.sign(p[:, 1].mean()-mid) > .85 and chin+3 < root_[2] < brow-2 and length > 3*unit and root_[2]-line3[-1, 2] > .6*length/unit else None
            if hangs is not None: line3 = hangs; a = q.on(view(line3)); t = np.linspace(0, 1, len(a)); length = np.linalg.norm(np.diff(line3, axis=0), axis=1).sum()*unit
            elif root_[2] < brow+1 and (length < 2.6*unit or root_[2]-line3[-1, 2] < .6*length/unit or root_[2] > chin+5.5 and root_[1] < mid+13) or root_[2] > brow and root_[1] < mid+11 or root_[2] < chin+2 and root_[1] < mid+9 or root_[2] > brow-2 and line3[-1, 2] < brow-1.5 and line3[-1, 1] < mid+14 or np.median(cKDTree(face).query(line3)[0]) < 2: continue
        wide_ = gaussian_filter1d(thick[gy[path], gx[path]], .1*len(path)); r = np.clip(np.interp(t, np.linspace(0, 1, len(path)), wide_)-.02, np.clip(.028*np.sqrt(length/unit)+.035, .04, .11), .3)*(1-t**1.6)**.8*(.6+.4*smooth(0, .3, t))      # as thick as it is drawn
        out.append(SimpleNamespace(line=line3, r=r, eye=view.eye, long=length/unit, tone=tone, under=under, of=view))
    return out or None


def paired(locks, solid):
    """Locks as many pictures draw them, each once. A picture tells how a lock bends to the side and up, and nothing of how far it comes forward. Another, taken from beside it, tells just that: a lock that both show is one, with the bend of the one and the depth of the other. How deep each lies by itself is a guess, so what counts is that the one root both give is on the head."""
    if len(locks) < 2: return locks
    same = lambda c, n: np.stack([np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(c)), c[:, a]) for a in range(3)], 1); L = np.stack([same(l.line, 24) for l in locks]); E = np.stack([l.eye*[1, 1, 0] for l in locks]); E /= np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-6); long = np.array([l.long for l in locks]); R = np.stack((-E[:, 1], E[:, 0], 0*E[:, 0]), 1); turn = E @ E.T; close = np.linalg.norm(L[:, None, 0]-L[None, :, 0], axis=2)
    ratio = np.minimum(long[:, None], long)/np.maximum(long[:, None], long); rise = np.abs((L[:, None, :, 2]-L[:, None, :1, 2])-(L[None, :, :, 2]-L[None, :, :1, 2])).mean(2)/np.minimum(long[:, None], long)      # both see how high it is all the way along
    flat = np.stack([[np.linalg.norm(((a-b) @ np.stack((r, [0, 0, 1.]), 1)), axis=1).mean() for b in L] for a, r in zip(L, R)])      # and two that look the same way, or from behind, see all of it alike
    other = np.array([[a.of is not b.of for b in locks] for a in locks]); aside = np.abs(turn) < .82
    i, j = np.nonzero(aside & other); root = np.linalg.solve(np.stack((R[i], R[j], np.tile([0, 0, 1.], (len(i), 1))), 1), np.stack(((L[i, 0]*R[i]).sum(1), (L[j, 0]*R[j]).sum(1), (L[i, 0, 2]+L[j, 0, 2])/2), 1)[..., None])[..., 0] if len(i) else np.zeros((0, 3)); off = np.full(aside.shape, 9.); off[i, j] = np.abs(solid(root)) if len(i) else 0; high = np.abs(L[:, None, 0, 2]-L[None, :, 0, 2])
    beside_ = np.where(aside, off, np.abs(((L[:, None, 0]-L[None, :, 0])*R[:, None]).sum(2)))
    cost = np.where(aside, off/1.2+rise/.22+(1-ratio), flat/.8+(1-ratio))+high; cost = np.where(other & (ratio > .5) & (high < 1.) & (beside_ < 1.2) & (close < 9) & np.where(aside, rise < .22, flat < .9), cost, np.inf); cost = np.minimum(cost, cost.T); left = np.ones(len(locks), bool); out = []
    for i, j in np.stack(np.unravel_index(np.argsort(cost, axis=None, kind="stable")[:int(np.isfinite(cost).sum())], cost.shape), 1):
        if i >= j or not (left[i] and left[j]) or not aside[i, j]: continue
        a, b = L[i], L[j]; M = np.stack((R[i], R[j], [0, 0, 1.])); line = np.linalg.solve(M, np.stack((a @ R[i], b @ R[j], (a[:, 2]+b[:, 2])/2))).T; left[i] = left[j] = False; n = max(len(locks[i].line), len(locks[j].line)); k = locks[i]; r = [np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(l.r)), l.r) for l in (k, locks[j])]
        line = same(line, n); at = line[0].copy()
        for _ in range(4): here = solid(at[None])[0]+.3; slope = np.array([solid((at+d)[None])[0]-solid((at-d)[None])[0] for d in .3*np.eye(3)]); at -= np.clip(here, 0, 1.)*slope/max(np.linalg.norm(slope), 1e-6)
        line = line+(at-line[0])*(1-np.linspace(0, 1, n))[:, None]; long_ = np.linalg.norm(np.diff(line, axis=0), axis=1).sum(); out.append(SimpleNamespace(line=line, r=(r[0]+r[1])/2, eye=k.eye, long=long_, tone=(k.tone+locks[j].tone)/2, under=(k.under+locks[j].under)/2, of=k.of, both=1))
        left &= ~(np.minimum(cost[i], cost[j]) < 1.1)      # a third picture of it adds nothing
    for i in np.argsort(-long, kind="stable"):
        if left[i]: out.append(locks[i]); left[i] = False; left &= ~(np.isfinite(cost[i]) & ~aside[i])      # and one from in front and from behind is there once
    return out


def few(locks, drawn, p, pictures, step=.12):
    """No more locks than a picture draws. Every picture has loose ones of its own, a little beside those of the next, and all of them together are a fringe that none of them shows. Those that two pictures have come first, then the long ones, and one that would be too many for most of the pictures it is seen in stays out.
    `drawn` holds for each picture how many it has itself."""
    if len(locks) < 3 or len(drawn) < 3: return locks
    seen = {}
    for k in drawn:                                                      # which of them stand off the head there, on whichever side
        view = pictures[k]; on = lambda a: np.floor(view(a)/np.exp(view.v[3])/step).astype(int); c = on(p); first = c.min(0)-60; wide, tall = c.max(0)-first+61; cover = np.zeros((tall, wide), bool); cover[tuple((c-first).T[::-1])] = True; cover = binary_closing(cover, iterations=3); off = distance_transform_edt(~cover)*step
        mid = (view(p[::50]).mean(0)[0]); at = [np.clip(on(l.line)-first, 0, [wide-1, tall-1]) for l in locks]; seen[k] = [(off[a[:, 1], a[:, 0]].max() > .7)*(1 if view(l.line[-1:])[0, 0] > mid else -1) for l, a in zip(locks, at)]
    room = {(k, s): max(1, sum(drawn[k][0 if s < 0 else 1:][:1])) for k in drawn for s in (-1, 1)}; full = dict.fromkeys(room, 0); keep = []
    for i in sorted(range(len(locks)), key=lambda i: (-getattr(locks[i], "both", 0), -locks[i].long)):
        where = [(k, seen[k][i]) for k in drawn if seen[k][i]]
        if where and np.mean([full[w] >= room[w] for w in where]) > .5: continue
        keep.append(locks[i])
        for w in where: full[w] += 1
    return keep


def emerged(locks, skin, normals, lies=1.2):
    """Every lock from where it comes out of the hair to its tip, and once. A picture shows it only from where it stands off, but it is hair like the rest: it lies on the head first, the way it is going, and lifts off little by little, so no cut end of it ever shows."""
    tree, out = cKDTree(skin), []
    def high(a): d, j = tree.query(a, 8); w = 1/(d+.05)**2; w /= w.sum(1, keepdims=True); n = (normals[j]*w[..., None]).sum(1); return (((a[:, None]-skin[j])*normals[j]).sum(2)*w).sum(1), n/np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-6)
    along = lambda a: np.r_[0, np.cumsum(np.linalg.norm(np.diff(a, axis=0), axis=1))]
    for lock in locks:
        a, way = lock.line, along(lock.line); n = max(12, int(way[-1]/.1)); s = np.linspace(0, way[-1], n); a = np.stack([np.interp(s, way, a[:, i]) for i in range(3)], 1); r = np.interp(s, way, lock.r); free = high(a)[0] > .06
        runs = np.flatnonzero(np.diff(np.r_[0, free, 0])).reshape(-1, 2)
        if not len(runs): continue
        i, j = runs[np.argmax(runs[:, 1]-runs[:, 0])]
        if s[j-1]-s[i] < 1.: continue                                    # what only comes up for a moment is no lock
        a, r, s = a[i:j].copy(), r[i:j], s[i:j]-s[i]; up, to = high(a[:1]); a -= np.outer((up[0]-.06)*(1-smooth(0, max(1., 2.5*up[0]), s)), to[0])
        lay = [a[0]]; go = a[min(12, len(a)-1)]-a[0]; go = go/np.linalg.norm(go)+[0, 0, -.35]      # what stands straight off has come from above
        for k in range(int(lies/.1)):
            _, to = high(lay[-1][None]); go = go-to[0]*(go @ to[0]); go /= max(np.linalg.norm(go), 1e-6); q = lay[-1]-.1*go; up, to = high(q[None]); lay.append(q-to[0]*(up[0]-.06+.3*smooth(0, lies, .1*k)))
        k = len(lay)-1; a = np.concatenate((lay[:0:-1], a)); soft = a.copy()
        for _ in range(120): soft[1:-1] = .5*soft[1:-1]+.25*(soft[:-2]+soft[2:])
        much = np.exp(-((np.arange(len(a))-k)/16)**2)[:, None]; a = a+(soft-a)*much; t = np.linspace(0, 1, len(a)); wide = np.minimum(np.r_[np.full(k, r[0]), r], .16); wide = np.maximum(wide, wide.max()*(1-t)**.5)*(.25+.75*smooth(0, .4, t))
        lock.r = wide*(1-t**3); lock.line = a; out.append(lock)
    return out


def tufted(locks, sides=3):
    """Every lock as fine hairs that run together to its tip."""
    out, N, F, tones, count = [], [], [], [], 0
    for lock in locks:
        line3, r, eye, tone, under = lock.line, lock.r, lock.eye, lock.tone, lock.under; t = np.linspace(0, 1, len(line3))
        way = np.gradient(line3, axis=0); way /= np.maximum(np.linalg.norm(way, axis=1, keepdims=True), 1e-6); one = np.cross(way, eye); one /= np.maximum(np.linalg.norm(one, axis=1, keepdims=True), 1e-6); two = np.cross(way, one)
        many = int(np.clip(10+220*r.max(), 12, 60)); rng = np.random.default_rng(len(out)); turn = rng.uniform(0, 2*np.pi, many)[:, None]+.8*t; off_ = np.sqrt(rng.random(many))[:, None]*r; hairs = line3+(off_*np.cos(turn))[..., None]*one+(off_*np.sin(turn))[..., None]*two; to = rng.uniform(.78, 1, many)[:, None]*t*(len(t)-1); i = np.minimum(to.astype(int), len(t)-2); g = (to-i)[..., None]; row = np.arange(many)[:, None]; hairs = hairs[row, i]*(1-g)+hairs[row, i+1]*g      # no two end at the same place
        turn = np.arange(sides)*2*np.pi/sides; ring = np.cos(turn)[None, :, None]*one[:, None]+np.sin(turn)[None, :, None]*two[:, None]; k = len(line3); fine = (.026*(1-t**3)+.004)[None, :, None, None]; i = np.arange(many*k*sides).reshape(many, k, sides)+count; e = np.roll(i, -1, 2); a_, b_, c_, d_ = (x.ravel() for x in (i[:, :-1], i[:, 1:], e[:, :-1], e[:, 1:]))
        out.append((hairs[:, :, None]+ring*fine).reshape(-1, 3)); N.append(np.broadcast_to(ring, (many, k, sides, 3)).reshape(-1, 3)); F += [np.stack((a_, b_, c_), 1), np.stack((c_, b_, d_), 1)]; tone_ = .65*under+(tone-.65*under)*smooth(.1, .6, t)[:, None]; tones.append((np.repeat(tone_[None, :, None], many, 0)*np.exp(rng.normal(0, .1, many))[:, None, None, None]).repeat(sides, 2).reshape(-1, 3)); count += many*k*sides      # it leaves the head in the head's own shade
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


def brim(rgb, own, size):
    """How far in from its outline every dot of a picture lies, in centimetres, with the outline laid where the light begins. A mask is a dot off here and there, and a line of light two dots wide came out six wide."""
    d = distance_transform_edt(own)-distance_transform_edt(~own); g = np.stack(np.gradient(gaussian_filter(d, 1.5)), -1); y, x = np.nonzero(own & (d <= 1))
    if len(y) < 50: return d/size
    n = g[y, x]; n = n/np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-6); wide = max(3., .3*size); T = np.arange(-wide, wide+.01, max(.25, wide/16)); at = [y[:, None]+n[:, :1]*T, x[:, None]+n[:, 1:]*T]; L = np.mean([map_coordinates(rgb[..., j], at, order=1, mode="nearest") for j in range(3)], 0)
    rise = np.gradient(L, T, axis=1)*np.exp(-(T/wide)**2); off = T[rise.argmax(1)]; sure = np.clip(rise.max(1)/.08, 0, 1); p = np.stack((y, x), 1).astype(float); tree = cKDTree(p); far, j = tree.query(p, 9, workers=hands()); w = np.exp(-(far/max(1.5, .1*size))**2)*sure[j]+1e-6; off = (off[j]*w).sum(1)/w.sum(1)*(sure > .2)
    i = np.flatnonzero(np.abs(d.ravel()) < 3*size); by = tree.query(np.stack(np.unravel_index(i, d.shape), 1), workers=hands())[1]; d = d.ravel(); d[i] -= off[by]+.5; return (d.reshape(own.shape)/size).astype("f4")


def glowing(shown):
    """The light a figure gives off along its outline, in steps in from it that are finest at the edge: what comes to dark cloth, to what is half light and to skin, and in w how bright each colour can get. `shown` is what each picture shows along its outline, what the others know it to be, and how far in. None where nothing glows."""
    if len(shown) < 4: return None
    y, x, d = (np.concatenate([s[i] for s in shown]) for i in range(3)); most = np.quantile(y[d < .5], .995, axis=0).clip(.5, 1); bare = lambda c: -most*np.log(1-np.minimum(c/most, .97)); own = x.mean(1); deep = (STEPS-1)*np.sqrt(d/REACH); out = np.zeros((3, STEPS, 4))
    for i, at in enumerate(GLOWS):
        near = np.abs(np.log(np.maximum(own, 1e-4)/at)) < .55
        for k in range(STEPS):
            m = near & (np.abs(deep-k) < .5) & (d > .04); out[i, k, :3] = np.maximum(0, bare(np.median(y[m], 0))-bare(np.median(x[m], 0))) if m.sum() > 300 else np.nan
        out[i, 0, :3] = out[i, 1, :3]
    for a in range(1, 3): out[a, :, :3] = np.where(np.isnan(out[a, :, :3]), out[a-1, :, :3], out[a, :, :3])      # what no picture has takes the light of the next
    for a in (1, 0): out[a, :, :3] = np.where(np.isnan(out[a, :, :3]), out[a+1, :, :3], out[a, :, :3])
    if np.isnan(out).any(): return None
    out = gaussian_filter(out, (0, .4, 0), mode="nearest"); fade = np.linspace(0, 1, STEPS)[:, None]; out = np.maximum(0, out-fade*out[:, -1:]); out[0, :3, 3] = most      # it ends where it no longer changes
    return out.astype("f4") if out[1, 0, :3].max() > .3 else None


def spread(D, w, sizes=(48, 16, 5)):
    """Fill what is not known well from what is known around it, from afar first."""
    out = np.stack([np.full(w.shape, (D[..., j]*w).sum()/(w.sum()+1e-6)) for j in range(D.shape[2])], -1)
    for s in sizes: W = gaussian_filter(w, s)[..., None]; out = (np.stack([gaussian_filter(D[..., j]*w, s) for j in range(D.shape[2])], -1)+.02*out)/(W+.02)
    return out


def between(pictures, views, a, b, wide=400):
    """A view from half way between two pictures, and how many of its dots to pass over."""
    va, vb, qa, qb = views[a], views[b], pictures[a], pictures[b]; mid = halfway(va, vb, va.mid[None]) if qa.tip or qb.tip or qa.over or qb.over else spun(va, side_now(va)+turned(side_now(vb)-side_now(va))/2, np.array([[0, 0, va.mid[2]]])); return mid, max(1, round(max(qa.rgb.shape[:2])/wide))


def slid(pictures, views, a, b, mid, step, met, rounds=4):
    """How two pictures have to give so both show the same thing at the same place half way between them, seen from there: a shift for each dot of that view in both. `met` is what was traced for it."""
    va, vb, qa, qb = views[a], views[b], pictures[a], pictures[b]; _, p, cell, g = met; side = max(qa.tall, qa.wide)//step+2; at = cell[:, 1], cell[:, 0]; y, x = np.mgrid[:side, :side].astype(float); sides = []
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
    def __init__(self, q):
        self.wide, self.tall, self.shift = q.wide, q.tall, None; self.away = np.full((q.tall, q.wide), -9., "f4"); self.on = self.off = lambda u: np.asarray(u, float)


def brink(p, view, q, cell=.25, step=1.5, below=False):
    """How far spots `q` of a figure are from where the figure ends in front of more of itself, in centimetres, as hair does before the bun behind it. Light runs along that edge as it does along the outline. `below` asks it of what lies behind the edge, onto which the light spills."""
    on = lambda a: np.floor(view(a)/np.exp(view.v[3])/cell).astype(int); c = on(p); first = c.min(0)-3; c -= first; wide, tall = c.max(0)+4; near = p @ view.eye; front = np.full((tall, wide), -1e3); np.maximum.at(front, (c[:, 1], c[:, 0]), near); front = grey_closing(front, 3); behind = minimum_filter(np.where(front < -900, 1e3, front), 3); edge = front-behind > step
    if not edge.any(): return np.full(len(q), 99.)
    far, at = distance_transform_edt(~edge, return_indices=True); x, y = np.clip(on(q)-first, 0, [wide-1, tall-1]).T; on_it = q @ view.eye > front[at[0][y, x], at[1][y, x]]-1.2; return np.where(on_it != below, far[y, x]*cell, 99.)


def one_line(p, what, cell=.3, most=60):
    """Two things that lie beside each other meet in one line. A small piece of either that lies all by itself in the other is a mistake, and is of the other. A beard is larger than that."""
    at = np.floor((p-p.min(0))/cell).astype(int)+1; at = tuple(at.T); many = tuple(k.max()+2 for k in at); what = what.copy()
    for side in (True, False):
        m = np.zeros(many, bool); m[tuple(k[what == side] for k in at)] = True; name = label(m, np.ones((3, 3, 3)))[0][at]; name[what != side] = 0; size = np.bincount(name); size[0] = 0; what[(name > 0) & (size[name] < min(.2*size.max(), most))] = not side
    return what


def wound(p, n, on, put, stands, order, pictures, views, tell=lambda *a: None, own=66., far=112.):
    """A bun has one place where its hair winds together, and every picture shows it on the side it sees. So the one that looks straight at a bun has all of it, up to where it meets the head: what shows there within `own` degrees of its middle is spread evenly over as much as `far`. Hair runs outward from that place, so it only grows longer. Where it touches another bun it goes on into the crease. Says which picture winds each and how much of every spot is the bun's, and `put` has where that is in it then."""
    out = []; good = [j for j, k in enumerate(order) if pictures[k].close and pictures[k].over is None and pictures[k].tip <= 0]
    for b in stands[1:] if good else ():
        way = (b[:3]-stands[0][:3])*[1, 1, 0]; best = max(good, key=lambda j: views[order[j]].eye @ way); q, view = pictures[order[best]], views[order[best]]; eye = view.eye/np.linalg.norm(view.eye); a = np.cross(eye, [0, 0, 1.]); a /= np.linalg.norm(a); up = np.cross(a, eye); T = knobs.turned(b); long = lambda d: 1/np.linalg.norm(d @ T.T, axis=-1); buns = [o for o in stands[1:] if o is not b]
        turn, lean = np.radians(np.arange(0, 360, 5)), np.arange(50, far+1); d = np.cos(np.radians(lean))[None, :, None]*eye+np.sin(np.radians(lean))[None, :, None]*(np.cos(turn)[:, None, None]*a+np.sin(turn)[:, None, None]*up); at = (b[:3]+d*long(d)[..., None]).reshape(-1, 3); by = np.min([knobs.outside(o, at) for o in buns] or [np.full(len(at), 9.)], 0).reshape(d.shape[:2]); met = np.minimum(by, knobs.outside(stands[0], at).reshape(by.shape)) < .2
        ends = gaussian_filter1d(np.maximum(np.where(met.any(1), lean[met.argmax(1)], far), own+12.), 5, mode="wrap"); touch = gaussian_filter1d(1-smooth(1, 5, by.min(1)), 5, mode="wrap"); i = np.flatnonzero(on & (np.linalg.norm(p-b[:3], axis=1) < 1.8*np.exp(b[3:6]).max())); d = p[i]-b[:3]; r = np.maximum(np.linalg.norm(d, axis=1), 1e-6); d = d/r[:, None]; m = n[i]/np.maximum(np.linalg.norm(n[i], axis=1, keepdims=True), 1e-6)
        t = np.degrees(np.arccos(np.clip(d @ eye, -1, 1))); side = d-(d @ eye)[:, None]*eye; side /= np.maximum(np.linalg.norm(side, axis=1, keepdims=True), 1e-6); end, c = (np.interp(np.arctan2(side @ up, side @ a) % (2*np.pi), np.r_[turn, 2*np.pi], np.r_[v, v[0]]) for v in (ends, touch)); end += np.maximum(100-end, 0)*c; some = own-20*c; new = np.radians(np.minimum(t*some/end, some+4*(1-c)))[:, None]; new = eye*np.cos(new)+side*np.sin(new); here = knobs.outside(b, p[i]); rest = np.min([knobs.outside(o, p[i]) for o in buns] or [np.full(len(i), 9.)], 0)
        much = (1-smooth(.3+1.2*c, .9+1.6*c, here))*smooth(-.9-c, -.3-c, here)*(1-smooth(-.3, .3, here-rest))*smooth(.1, .4, (m*d).sum(1))*(1-smooth(.35, .65, -m[:, 1]))*(1-(1-c)*smooth(end-6, end+6, t))      # what the front of a face shows is not for one from behind
        u, see, square = (np.array(v) for v in put[best]); go = much > 0; k = i[go]; u[k] += (q.on(view((b[:3]+new*(r*long(new)/long(d))[:, None])[go]))-q.on(view(p[k])))*smooth(0, .3, much[go])[:, None]; see[k], square[k] = np.maximum(see[k], much[go]), np.maximum(square[k], much[go]); put[best] = u, see, square; w = np.zeros(len(p)); w[i] = much; out.append((best, w)); tell("a bun as", order[best], ends[::6].round())
    return out


def owned(p, n, put, colours, deep, order, pictures, views, piece, heads, inner, face=None, marks={}, tell=lambda *a: None, cell=.7, rounds=200, ears=(), apart=None, sole=None, leaf=None, seat=None, few=None, asked_=None):
    """Which picture every spot of the surface wears, from wherever it is looked at: few of them, each in one large piece, and seams where two show the same."""
    _, own = np.unique(np.c_[np.floor(p/cell), piece, np.round(n*1.2)].astype(int), axis=0, return_inverse=True); own = own.ravel(); many = np.bincount(own); rims = [.02+.98*smooth(0, .4, a) for a in deep]; rim_ = deep; mean = lambda a: np.stack([np.bincount(own, a[:, j]) for j in range(a.shape[1])], 1)/many[:, None]
    q, m = mean(p), mean(n); m /= np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-6); see = mean(np.stack([a[1] for a in put], 1)); deep = mean(np.stack(deep, 1)); tree = cKDTree(np.c_[q, 2.5*m]); d, i = tree.query(np.c_[q, 2.5*m], 10, workers=hands()); share = np.exp(-(d/(1.6*cell))**2)*(d < 4*cell); share[:, 0] = 0; share /= np.maximum(share.sum(1), 1e-6)[:, None]
    wide = m.copy(); rows = batches(len(q), 4000); over = lambda one: np.concatenate(together(one, rows)); near_ = lambda a, s: (a[i[s]]*share[s][..., None]).sum(1)      # what lies around a spot, for some of them at a time
    for _ in range(40): wide = over(lambda s: m[s]*.15+.85*near_(wide, s))                       # the way a whole region faces, not a wrinkle of it
    wide /= np.maximum(np.linalg.norm(wide, axis=1, keepdims=True), 1e-6); sides = np.array([side_now(views[k]) for k in order]); near = np.array([pictures[k].close for k in order]) & bool(heads); high = np.array([pictures[k].tip > 0 or pictures[k].over is not None for k in order]); cost = np.zeros((len(q), len(order)), "f4")
    marks_ = face
    if face is not None and len(face):
        mine = 1-smooth(1., 2.2, cKDTree(face*(1, .45, 1)).query(q*(1, .45, 1))[0]); mine *= smooth(.25, .6, wide @ [0, -1, 0])*smooth(.3, .65, m @ [0, -1, 0]); eye = np.isin(eyes.PART[MARKS], [i for i, a in enumerate(eyes.NAMES) if "_eye" in a]) if len(face) == MARKS.sum() else np.zeros(len(face), bool); core = 1-smooth(.4, .9, cKDTree(face).query(q)[0]); core = np.maximum(core, 1-smooth(1.5, 2., cKDTree(face[eye]).query(q)[0])) if eye.any() else core; mine = np.maximum(mine, core*smooth(.25, .6, wide @ [0, -1, 0]))
        mine = np.maximum(mine, .6*smooth(.4, .55, wide @ [0, -1, 0])*smooth(.35, .5, m @ [0, -1, 0])*(q[:, 2] > face[eye][:, 2].mean() if eye.any() else 0)*(1-smooth(6, 9, cKDTree(face).query(q)[0])))      # and the hair that frames it
        front = np.argmin(np.where((near == bool(heads)) & ~high, np.abs(sides), 999))      # one picture has all of the face
    else: mine = None
    zone = 0 if mine is None else 1-smooth(4.5, 7.5, cKDTree(face).query(q)[0])
    real = np.array([pictures[k].over is None for k in order]) & near & ~high; hair = 0 if mine is None or not real.any() else np.maximum(smooth(face[:, 2].max()-.5, face[:, 2].max()+1.5, q[:, 2]), smooth(face[:, 2].min()-1, face[:, 2].min()+1, q[:, 2])*smooth(face[:, 1].mean()+8, face[:, 1].mean()+11, q[:, 1]))*np.max([smooth(.7, .88, wide @ views[order[j]].eye)*smooth(.5, .9, see[:, j])*smooth(.15, 1.1, deep[:, j]) for j in np.flatnonzero(real)], 0)      # hair that a picture itself looks straight at, above a face and behind the ears
    for j, k in enumerate(order):
        some = np.flatnonzero((near == near[j]) & ~high); best = [some[np.argmin(np.abs(turned(sides[some]-a)))] for a in (0, 90, 180, -90)]; face = wide @ views[k].eye
        cost[:, j] = 1.5*(1-face)+2*(1-smooth(.15, .6, face))+3*(1-smooth(.15, .75, see[:, j]))+2*(1-smooth(.05, .3, m @ views[k].eye))+(0 if j in best or high[j] else .55 if near[j] else .25)+(0 if near[j] or not heads else .35)
        if sole is not None and not near[j] and not high[j] and j not in best: cost[:, j] += .9*(1-smooth(sole+.13*TALL, sole+.17*TALL, q[:, 2]))      # no two pictures have the feet alike, so few of them share a boot
        if few is not None and not near[j] and not high[j] and j not in best: cost[:, j] += .9*mean(few[:, None])[:, 0]      # nor a sleeve in the same folds
        if few is not None: cost[:, j] += 20*mean((few*(put[j][1] <= 0))[:, None])[:, 0]      # and what is not for it to paint there it never gets
        cost[:, j] += 2.5*(1-smooth(.15, 1.1, deep[:, j]))+(3.5*mine if mine is not None and j != front else 0)      # the edge of a picture shows its light, not the figure
        if pictures[k].glass is not None: u = pictures[k].on(views[k](q)); cost[:, j] += 3*map_coordinates(pictures[k].glass.astype("f4"), [u[:, 1]-.5, u[:, 0]-.5], order=1)*(1 if j != front or mine is None else 1-core)      # seen through glass
        if mine is not None and j != front and k in marks:             # its own eyes and brows, a little beside those of the one that has the face, would be there twice
            u = pictures[k].on(views[k](q)); part = np.isin(eyes.PART, [i for i, a in enumerate(eyes.NAMES) if "eye" in a]); own_ = marks[k][part]; own_ = np.concatenate((own_, (own_+np.roll(own_, 1, 0))/2)); far = cKDTree(own_).query(u)[0]/np.exp(views[k].v[3]); cost[:, j] += 3*(1-smooth(1.1, 1.7, far))*(deep[:, j] > 0)
        if near[j] and heads: cost[:, j] += 1.5*(1-smooth(.2, .6, m @ views[k].eye))*zone      # and what it sees aslant is drawn out into streaks
        if not near[j] and heads and mine is not None: cost[:, j] += 3*zone      # a head is as the pictures of a head have it
        if high[j]: cost[:, j] += 8*zone+(.8 if pictures[k].over is None else -pictures[k].over['pull']*smooth(.15, 1.1, deep[:, j])+6*(1-asked(q, pictures[k].over))+4*hair)
        if pictures[k].close and pictures[k].over is None: low = (pictures[k].tall-pictures[k].on(views[k](q))[:, 1])/np.exp(views[k].v[3]); up = 0 if mine is None else smooth(marks_[:, 2].min()-11, marks_[:, 2].min()-8, q[:, 2]); cost[:, j] += 6*(up*(1-smooth(.5, 3, low))+(1-up)*(1-smooth(2, 8, low)))      # a neck is as near its lower border as a jacket is, and nothing shows it better
    for side, at in ears if heads else ():                                # one picture has all of an ear, the one that sees into it
        drawn_ = np.array([pictures[k].over is not None for k in order]); cost += 6*(1-smooth(4.2, 6, np.linalg.norm(q-at, axis=1)))[:, None]*drawn_      # what was drawn over an earlier shape has the ear where that one had it
        best = np.argmin(np.where(near & ~high, np.abs(turned(sides+side*(70 if apart is None else 90))), 999)); by = 3*(1-smooth(3.2, 4.2, np.linalg.norm(q-at, axis=1)))*(m[:, 0]*side > -.2) if apart is None else 6*(1-smooth(1.2, 2.6, cKDTree(apart).query(q)[0]))*(q[:, 0]*side > 0); cost += by[:, None]*(np.arange(len(order)) != best)      # what lies behind an ear of its own is seen squarely from beside, and from anywhere else that ear is before it
    if leaf is not None:                                                  # a shirt collar is a small thing with an edge all round, and two pictures never have it in quite the same place
        good = np.flatnonzero(near & ~high); best, much = leaf(q, sides[good]); cost += 6*much[:, None]*(np.arange(len(order)) != good[best][:, None])
    if seat is not None:                                                  # nor is a back pocket in two pictures at one place: from hip to hip the one from behind has it all
        back = np.argmin(np.where(near | high, 999, np.abs(turned(sides-180))))
        if abs(turned(sides[back]-180)) < 15 and not near[back]: cost += (5*smooth(seat[0]-7, seat[0]-3, q[:, 2])*(1-smooth(seat[1]+9, seat[1]+13, q[:, 2]))*smooth(.4, .62, wide @ views[order[back]].eye)*smooth(.1, .4, see[:, back])*(mean(piece[:, None])[:, 0] < .5))[:, None]*(np.arange(len(order)) != back)
    if heads and marks_ is not None and len(marks_):
        crown = np.flatnonzero(q[:, 2] > marks_[:, 2].max()+1.5)      # above a face there is hair, in front of more hair
        glow = 1-smooth(.3, 1.6, np.stack(together(lambda k: brink(p, views[k], q[crown]), order), 1)); clean = np.stack([m[crown] @ views[k].eye for k in order], 1)*smooth(.3, .8, see[crown])*(1-glow)*smooth(.5, 1.5, deep[crown])*near
        cost[crown] += 2.5*glow*smooth(.62, .78, clean.max(1))[:, None]      # where another sees the same spot squarely and away from any edge
    asked_ = [] if asked_ is None else asked_
    if heads and marks_ is not None and len(marks_): more, picks = adorned(q, m, i, d, [mean(c) for c in colours], see, deep, near & ~high, views, order, zone, marks_[:, 2].min(), [at for _, at in ears], cell, tell); cost += more; asked_ += picks
    soft = lambda e, t: (lambda x: x/x.sum(1, keepdims=True))(np.exp(-(e-e.min(1, keepdims=True))/t)); P = soft(cost, .25)
    for r in range(rounds//2): P = over(lambda s: soft(cost[s]+2.2*(1-near_(P, s)), .25-.15*2*r/rounds))
    used = np.flatnonzero((np.bincount(P.argmax(1), minlength=len(order)) > .003*len(q)) | np.isin(np.arange(len(order)), asked_)); tell("used", [order[j] for j in used]); cost, C = cost[:, used], np.stack([mean(colours[j]) for j in used], 1); apart = np.sqrt(((C[:, :, None]-C[:, None])**2).sum(-1)).astype("f4"); apart = .6*apart+.4*(apart[i]*share[..., None, None]).sum(1); apart = apart/max(np.median(apart[apart > 0]), 1e-4); P = soft(cost, .25)
    step = 1.6*(1-np.eye(len(used)))+1.1*np.minimum(apart, 3)            # a seam costs more where the two differ
    for r in range(rounds): P = over(lambda s: soft(cost[s]+np.einsum("nb,nab->na", near_(P, s), step[s]), .25-.19*r/rounds))
    H = np.eye(len(used), dtype="f4")[P.argmax(1)]; H = .5*H+.5*(H[i]*share[..., None]).sum(1); d, i = tree.query(np.c_[p, 2.5*n], 4, workers=hands()); w = 1/(d+.15)**2; W = np.zeros((len(p), len(order)), "f4")
    for c in range(4): W[:, used] += H[i[:, c]]*w[:, c, None].astype("f4")
    W /= w.sum(1)[:, None]; sure = np.zeros((len(p), len(order)), "f4")
    if mine is not None and len(marks_) == MARKS.sum():                  # a cheek is smooth, so one picture goes over into the next on it slowly, and no line runs down beside the nose
        far = cKDTree(marks_).query(p)[0]; c, eye = marks_.mean(0), marks_[np.isin(eyes.PART[MARKS], [i for i, a in enumerate(eyes.NAMES) if "_eye" in a])]; cheek = smooth(.6, 1.3, far)*(1-smooth(eye[:, 2].min()-.8, eye[:, 2].min(), p[:, 2]))*smooth(marks_[:, 2].min(), marks_[:, 2].min()+1.5, p[:, 2])*(1-smooth(4.5, 6, np.abs(p[:, 0]-c[0])))*smooth(-.1, .2, -n[:, 1]); i = np.flatnonzero(cheek > 0); w = np.zeros((len(i), W.shape[1]), "f4"); some = np.flatnonzero((far < 6) & (n[:, 1] < .2))
        if len(i) and len(some) > 200:
            _, own_ = np.unique(np.floor(p[some]/.25).astype(int), axis=0, return_inverse=True); own_ = own_.ravel(); many_ = np.bincount(own_); at = np.stack([np.bincount(own_, p[some, c])/many_ for c in range(3)], 1); has = np.stack([np.bincount(own_, W[some, j])/many_ for j in used], 1); d, k = cKDTree(at).query(p[i], min(250, len(at)), workers=hands()); d = np.exp(-(d/1.1)**2); w[:, used] = (has[k]*d[..., None]).sum(1)/d.sum(1)[:, None]; W[i] = W[i]*(1-cheek[i, None])+w*cheek[i, None]
    if mine is not None: far = cKDTree(marks_).query(p)[0]; sure[:, front] = (1-smooth(.7, 1.6, far))*np.maximum(smooth(.3, .6, -n[:, 1]), 1-smooth(.3, .7, far))*smooth(.5, 1.5, rim_[front]); sure[:, front] = np.maximum(sure[:, front], nosed(p, marks_)*smooth(.1, .3, -n[:, 1])); W *= 1-sure[:, front, None]; W[:, front] = np.maximum(W[:, front], sure[:, front])      # the sides of the nose too, which another would draw a second time
    sharp = [pictures[k].over is not None for k in order]      # what was drawn over a view of the figure can be believed right up to an edge
    W *= np.stack([np.maximum(smooth(.02 if sharp[j] else .1, .12 if sharp[j] else .45, a[1])*smooth(.0 if sharp[j] else .02, .1 if sharp[j] else .25, a[2])*deeper, sure[:, j]) for j, (a, deeper) in enumerate(zip(put, rims))], 1).astype("f4"); W[W < .04*W.max(1, keepdims=True)] = 0; t = W.sum(1); W /= np.maximum(t, 1e-6)[:, None]; W[(t < .12) | inner] = 0; return W


def adorned(q, m, i, d, tones, see, deep, some, views, order, zone, chin, ears, cell, tell):
    """What stands in hair, a flower or a row of them, is one thing: all of it is as the picture that looks at it best has it, and where another has a piece of one beside it, that one is not asked. Nor is one that has an ear or a neck aslant where there is hair."""
    own, out = zone < .5, np.zeros((len(q), len(order))); own &= q[:, 2] > chin; to = np.stack([m @ views[k].eye for k in order], 1); hue = lambda a: a/np.maximum(a.sum(-1, keepdims=True), 1e-4)
    for at in ears: own &= np.linalg.norm(q-at, axis=1) > 3.5
    some = np.flatnonzero(some); sees = {j: (see[:, j] > .3) & (deep[:, j] > 0) & (to[:, j] > .05) for j in some}; hair, skin = (np.concatenate([tones[j][k & a & (to[:, j] > .7)] for j, k in sees.items()] or [np.zeros((0, 3))]) for a in (own, zone > .95))
    if min(len(hair), len(skin)) < 200: return out, []
    usual_, bare = np.median(hair, 0), np.median(hue(skin), 0); wide = np.median(np.abs(hair-usual_), 0).max(); link = d < 1.7*cell; found = []; bald, full = np.zeros((2, len(q), len(order)), bool)
    for j, k in sees.items():
        far = np.abs(hue(tones[j])-hue(usual_)).sum(1); flesh = np.abs(hue(tones[j])-bare).sum(1) < np.minimum(.6*far, .12); bald[:, j], full[:, j] = own & k & flesh, own & k & ~flesh & (to[:, j] > .35); on = np.flatnonzero(own & k & (far > .17) & ~flesh & (tones[j].sum(1) > usual_.sum()+3*wide)); here = np.full(len(q), -1); here[on] = np.arange(len(on))
        if len(on) < 4: continue
        a, b = np.nonzero(link[on]); b = here[i[on][a, b]]; a, b = a[b >= 0], b[b >= 0]; name = connected_components(csr_matrix((np.ones(len(a)), (a, b)), (len(on),)*2), False)[1]
        for c in range(name.max()+1):
            g = on[name == c]
            if len(g) > 7: found.append((float((np.clip(to[g, j], 0, 1)**2*see[g, j]*smooth(0, .8, deep[g, j])).mean()*len(g)**.5), j, g))
    out += 7*(bald & (full.any(1) & (q[:, 2] > (min(at[2] for at in ears)-1.5 if len(ears) else np.inf)))[:, None])      # below the ears that may be the neck
    tree, kept = cKDTree(q), []
    for good, j, g in sorted(found, key=lambda a: -a[0]**2/len(a[2])**.5):      # how squarely it is seen counts more than how much of it, or a picture from aslant that runs two flowers into one wins
        if good < 2 or any(np.min(cKDTree(q[h]).query(q[g])[0]) < 2*cell for _, k, h in kept if k != j): out[g, j] += 5; continue
        kept.append((good, j, g))
    for good, j, g in kept: about = np.unique(np.concatenate(tree.query_ball_point(q[g], 1.2*cell))).astype(int); about = about[own[about]]; out[about] += 9*(np.arange(len(order)) != j)
    out[:, np.setdiff1d(np.arange(len(order)), some)] += out[:, some].max(1, keepdims=True); tell("in the hair", [(order[j][:22], round(good, 2), len(g), q[g].mean(0).round(1).tolist()) for good, j, g in kept], "left out", len(found)-len(kept)); return out, sorted({int(j) for _, j, _ in kept})


def hollow(p, n, reach=1.6):
    """How much a spot lies in a hollow, as beside a nose, from 0 to 1."""
    _, i = np.unique(np.floor(p/.3).astype(int), axis=0, return_index=True); d, j = cKDTree(p[i]).query(p, 90, distance_upper_bound=reach, workers=hands()); ok = np.isfinite(d); j = i[np.minimum(j, len(i)-1)]; ok &= (n[j]*n[:, None]).sum(2) > -.2; up = (((p[j]-p[:, None])*n[:, None]).sum(2)*ok).sum(1)/np.maximum(ok.sum(1), 1)/reach; up = smooth(-.085, -.01, up)*(ok.sum(1) > 8); far = np.minimum(1, 1.8*(up[j]*ok).sum(1)/np.maximum(ok.sum(1), 1)); return np.maximum(up, far*smooth(.1, .5, far))


def buried(p, n, i, cell=.2, reach=4., many=48):
    """How much of what spots `i` look out on is shut off by the figure itself close by, from 0 to 1."""
    lo, hi = p[i].min(0)-reach-1, p[i].max(0)+reach+1; k = ((p > lo) & (p < hi)).all(1); full = np.zeros(np.ceil((hi-lo)/cell).astype(int)+2, bool); full[tuple(((p[k]-lo)/cell).astype(int).T)] = True
    z = 1-2*(np.arange(many)+.5)/many; t = (np.arange(many)+.5)*np.pi*(1+5**.5); ways = np.stack((np.sqrt(1-z*z)*np.cos(t), np.sqrt(1-z*z)*np.sin(t), z), 1); m = n[i]/np.maximum(np.linalg.norm(n[i], axis=1, keepdims=True), 1e-6); up = np.maximum(m @ ways.T, 0); shut = np.zeros(up.shape, bool); at = p[i]+1.2*cell*m
    for s in np.arange(2.5*cell, reach, cell): shut |= full[tuple(np.moveaxis(((at[:, None]+ways*s-lo)/cell).astype(int), 2, 0))]
    return (shut*up).sum(1)/np.maximum(up.sum(1), 1e-6)


def nosed(p, face):
    """How much a spot is of the nose and what lies between it and the eyes, from 0 to 1. Its sides fall away from the eye as an outline does, and are none."""
    if len(face) != MARKS.sum(): return np.zeros(len(p))
    part = eyes.PART[MARKS]; of = lambda *a: face[np.isin(part, [i for i, b in enumerate(eyes.NAMES) if b in a])]; nose, eye = of("nose", "crest", "middle"), of("left_eye", "right_eye"); nose = nose[nose[:, 2] > of("lips")[:, 2].max()]; return 0. if len(nose) < 3 else 1-smooth(1.3, 2.1, cKDTree(np.concatenate((nose, (nose[1:]+nose[:-1])/2, eye[np.argsort(np.abs(eye[:, 0]-nose[:, 0].mean()))[:4]]))).query(p)[0])


def usual(a):
    """The middle one of what several pictures say, where any of them says something."""
    with warnings.catch_warnings(): warnings.simplefilter("ignore", RuntimeWarning); return np.nanmedian(a, axis=1)


class Level:
    """Broad averages over a surface: what is said of one spot, said of the hand's breadth around it."""

    def __init__(self, p, n, cell=1.2):
        own = np.unique(np.c_[np.floor(p/cell), np.round(n*.8)].astype(int), axis=0, return_inverse=True)[1].ravel(); self.own, self.many = own, np.bincount(own); mean = lambda a: np.stack([np.bincount(own, a[:, j]) for j in range(3)], 1)/self.many[:, None]
        self.q = np.c_[mean(p), 2*mean(n)]; self.tree = cKDTree(self.q); d, self.i = self.tree.query(np.c_[p, 2*n], min(8, len(self.q)), workers=hands()); w = np.exp(-(d/cell)**2)+1e-6; self.w = w/w.sum(1, keepdims=True)

    def back(self, a): return (a[self.i]*(self.w if a.ndim < 2 else self.w[..., None])).sum(1)
    def level(self, a): return self.back(np.bincount(self.own, a)/self.many)

    def agreed(self, W, light, known, piece, far=8.):
        """How bright each picture is to be shown in every place, so that where one takes over from another there is no step: only what the pictures themselves show from spot to spot counts, not which of them a spot wears. One that is three times as bright there shows another thing, and has no say."""
        count = len(self.many); L = np.full((count, len(light)), np.nan, "f4"); share = np.stack([np.bincount(self.own, W[:, j]) for j in range(W.shape[1])], 1)/self.many[:, None]
        for j, (a, ok) in enumerate(zip(light, known)): m = np.bincount(self.own, ok.astype(float)); some = m > .4*self.many; L[some, j] = np.log(np.maximum((np.bincount(self.own, a*ok)/np.maximum(m, 1))[some], 1e-4))
        own = np.nan_to_num(share*np.isfinite(L)); much = own.sum(1); on = np.flatnonzero(much > .3); F = (np.nan_to_num(L)*own).sum(1)/np.maximum(much, 1e-6); L[(np.abs(L-F[:, None]) > 1.) & (much > .3)[:, None]] = np.nan; kind = np.bincount(self.own, piece)/self.many; d, i = cKDTree(self.q[on]).query(self.q[on], 9, distance_upper_bound=3.2, workers=hands()); a = np.repeat(np.arange(len(on)), 8); b = i[:, 1:].ravel(); ok = np.isfinite(d[:, 1:].ravel()); a, b = a[ok], b[ok]; ok = np.abs(kind[on[a]]-kind[on[b]]) < .1; a, b = a[ok], b[ok]
        A, B = on[a], on[b]; w = (own[A]+own[B])*(np.isfinite(L[A]) & np.isfinite(L[B])); total = w.sum(1); ok = total > .2; a, b, A, B, w, total = (v[ok] for v in (a, b, A, B, w, total)); D = (w*np.nan_to_num(L[B]-L[A])).sum(1)/total; n = len(on); hold = 1/far**2; E = csr_matrix((np.r_[np.ones(len(a)), -np.ones(len(a))], (np.r_[np.arange(len(a)), np.arange(len(a))], np.r_[b, a])), (len(a), n)); X = cg((E.T @ E+hold*8*identity(n)).tocsr(), E.T @ D+hold*8*F[on], F[on], maxiter=400)[0]
        G = np.zeros((count, len(light)), "f4"); step = X-F[on]; G[on] = np.where(np.isfinite(L[on]), X[:, None]-np.nan_to_num(L[on]), step[:, None])
        return np.clip(np.exp(np.stack([self.back(G[:, j]) for j in range(len(light))], 1)), .7, 1.4)

    def shine(self, own, others, known):
        """Light painted on one picture, on a shoulder or along a lock of hair, stays behind when a figure turns: how much to take off where the one a spot wears is brighter than most that show it."""
        at = np.full((len(self.many), len(others), 3), np.nan, "f4"); sums = np.stack([np.bincount(self.own, own[:, c]) for c in range(3)], 1)/self.many[:, None]
        def one(j):
            n = np.bincount(self.own, known[j].astype(float)); ok = n > .5*self.many
            for c in range(3): at[ok, j, c] = (np.bincount(self.own, others[j][:, c]*known[j])/np.maximum(n, 1))[ok]
        together(one, range(len(others))); few = np.isfinite(at[..., 0]).sum(1) < 2; at[few] = sums[few, None]; told = usual(at); sure = np.flatnonzero(~few)
        if len(sure) > 100 and few.any(): near = np.median(told[sure][cKDTree(self.q[sure]).query(self.q[few], 60, workers=hands())[1]], 1); much = sums[few].sum(1)/np.maximum(near.sum(1), 1e-4); told[few] = np.where((much > 1.5)[:, None], near*1.3, told[few])      # seen by one alone, it is held to what lies around it
        hue = lambda a: a/np.maximum(a.sum(1, keepdims=True), 1e-4); high = sums.sum(1)/np.maximum(told.sum(1), 1e-4); w = np.maximum(smooth(.12, .3, np.abs(hue(told)-hue(sums)).sum(1))*(1-smooth(1., 1.3, high)), smooth(2.2, 3.2, high))[:, None]; told = told*(1-w)+sums*w      # light makes a thing brighter, not another colour. Something darker of another colour is an arm in front of it, and what is three times as bright is another thing, as skin beside a shirt
        told = self.back(told); return np.clip(1.08*told.sum(1)/np.maximum(self.back(sums).sum(1), 1e-4), .4, 1), told


def differing(p, n, put, order, pictures, views, sheet, low=None):
    """How far each picture is from what the others say: the colours it gives the same places, and how much of its outline the solid they agree on leaves out."""
    broad = Level(p, n, 2.); count = len(broad.many); at = np.full((count, len(order), 3), np.nan, "f4")
    def told(j):
        k = order[j]; u, see, square = put[j]; q = [u[:, 1]-.5, u[:, 0]-.5]; ok = (see > .6) & (square > .45) & (map_coordinates(sheet[k].away, q, order=1, mode="nearest") < -np.exp(views[k].v[3])); m = np.bincount(broad.own, ok.astype(float)); some = m > .5*broad.many
        for c in range(3): at[some, j, c] = (np.bincount(broad.own, map_coordinates(sheet[k].rgb[..., c], q, order=1, mode="nearest")*ok)/np.maximum(m, 1))[some]
        cell = .4*np.exp(views[k].v[3]); wide, tall = int(pictures[k].wide/cell)+1, int(pictures[k].tall/cell)+1; c = (pictures[k].on(views[k](p))/cell).astype(int); c = c[((c >= 0) & (c < [wide, tall])).all(1)]; there = np.zeros((tall, wide), bool); there[c[:, 1], c[:, 0]] = True; there = binary_dilation(there, iterations=2)
        y, x = np.minimum((np.arange(tall)+.5)*cell, pictures[k].tall-1).astype(int), np.minimum((np.arange(wide)+.5)*cell, pictures[k].wide-1).astype(int); own = binary_opening(pictures[k].mask[y][:, x] > .5, iterations=1); last = min(pictures[k].floor or 1e9, views[k]([[0, 0, low+6]])[0, 1] if low is not None and pictures[k].close else 1e9); own[y > last] = False; return float((own & ~there).sum()/max(own.sum(), 1))
    shape = together(told, range(len(order))); out = []
    far = np.abs(at-usual(at)[:, None]).sum(2); far[np.isfinite(at[..., 0]).sum(1) < 3] = np.nan; colour = [float(np.median(a)) if len(a := far[np.isfinite(far[:, j]), j]) > 40 else 0. for j in range(len(order))]
    return {k: dict(colour=round(colour[j], 3), shape=round(shape[j], 3)) for j, k in enumerate(order)}


def one_light(p, n, piece, W, every, put, used, face, glass=None, cell=.45, far=5., tell=lambda *a: None):
    """A face in the light all its pictures agree on. Each was drawn with light of its own, a bright rim that moves with the camera or the shadow of a pair of glasses. From one spot of skin to the next
    most of them still tell the same, so the step most of them show is the true one. Returns where that holds and how far each picture is from it there, for each colour."""
    c, chin, brow = face.mean(0), face[:, 2].min(), face[:, 2].max(); much = smooth(chin-6, chin-3, p[:, 2])*(1-smooth(brow+1, brow+4.5, p[:, 2]))*(1-smooth(c[1]+7, c[1]+10, p[:, 1]))*(piece == 0); on = np.flatnonzero((much > 0) & (W.sum(1) > .5))
    if len(on) < 500: return None
    some = Level(p[on], n[on], cell); count = len(some.many); L = np.full((count, len(used), 3), np.nan, "f4"); rough = np.full((count, len(used)), np.nan, "f4"); share = np.stack([np.bincount(some.own, W[on, j]) for j in used], 1)/some.many[:, None]; trust = np.zeros((count, len(used)), "f4"); d, near = some.tree.query(some.q, 24, distance_upper_bound=3.2*cell, workers=hands()); ok = np.isfinite(d); near = np.where(ok, near, np.arange(count)[:, None])
    for x, j in enumerate(used):
        _, see, square = put[j]; w = smooth(.3, .8, see[on])*smooth(.12, .5, square[on]); w = w if glass is None or glass[j] is None else w*(1-glass[j][on]); trust[:, x] = np.bincount(some.own, w)/some.many; w = (see[on] > .1)*(square[on] > .02)*1.; m = np.bincount(some.own, w); good = m > .25*some.many      # what it sees aslant is no witness, but gets the same light
        for a in range(3): L[good, x, a] = np.log(np.maximum((np.bincount(some.own, np.maximum(every[j][on, a], 1e-3)*w)/np.maximum(m, 1e-6))[good], 1e-3))
        v = L[:, x].mean(1); mean = lambda q: (np.nan_to_num(q)*np.isfinite(q)).sum(1)/np.maximum(np.isfinite(q).sum(1), 1); fine = np.where(good, v-mean(v[near[:, :12]]), np.nan); rough[:, x] = np.where(good & (trust[:, x] > .25), np.sqrt(mean(fine[near[:, :12]]**2)), np.nan)
    rough = np.nan_to_num(usual(rough), nan=0.); drawn = np.maximum(smooth(.05, .10, rough), nosed(some.q[:, :3], face))        # a nose, which stands out so far that no two of them have its sides in one place, an eye, a brow or a lock of hair, which nearly all of them draw. There the one that is worn is right
    own = np.nan_to_num(share*np.isfinite(L[..., 0])); total = own.sum(1); a = np.repeat(np.arange(count), 8); b = near[:, 1:9].ravel(); m = (a != b); a, b = a[m], b[m]; step = L[b]-L[a]; w = np.minimum(trust[a], trust[b])*np.isfinite(step[..., 0]); worn = np.minimum(own[a], own[b])*np.isfinite(step[..., 0]); step = np.nan_to_num(step)
    def middle(v, w): i = np.argsort(v, 1); s = np.cumsum(np.take_along_axis(w, i, 1), 1); k = (s >= .5*s[:, -1:]).argmax(1); return v[np.arange(len(v)), i[np.arange(len(v)), k]]
    t = np.maximum(drawn[a], drawn[b])*(worn.sum(1) > .05); known = w.sum(1) > .3; F = (np.nan_to_num(L)*own[..., None]).sum(1)/np.maximum(total, 1e-6)[:, None]; sure = (total > .3).astype(float); E = csr_matrix((np.r_[np.ones(len(a)), -np.ones(len(a))]*np.tile(np.sqrt(known+1e-3), 2), (np.tile(np.arange(len(a)), 2), np.r_[b, a])), (len(a), count)); H = (E.T @ E+8*(cell/far)**2*diags(sure*(1+15*drawn))+1e-6*identity(count)).tocsr(); X = np.zeros((count, 3)); say = usual(np.where((trust > .25)[..., None], L, np.nan)); say = np.where(np.isfinite(say), say, F)
    for c_ in range(3): D = (1-t)*middle(step[..., c_], w)+t*(step[..., c_]*worn).sum(1)/np.maximum(worn.sum(1), 1e-6); X[:, c_] = cg(H, E.T @ (D*np.sqrt(known+1e-3))+8*(cell/far)**2*sure*(1+15*drawn)*((1-drawn)*say[:, c_]+drawn*F[:, c_]), F[:, c_], maxiter=600)[0]
    tell("one light", len(on), "drawn", round(float((drawn > .5).mean()), 2), np.quantile(rough, [.1, .3, .5, .7, .9]).round(3)); out = {}
    for x, j in enumerate(used):
        good = np.isfinite(L[:, x, 0])
        if good.sum() < 20: continue
        R = np.zeros((count, 3)); R[good] = ((X-L[:, x])*(1-drawn*smooth(3, 5, cKDTree(face).query(some.q[:, :3])[0]))[:, None])[good]      # hair keeps its own
        R = R.mean(1, keepdims=True)+np.clip(R-R.mean(1, keepdims=True), -.12, .12)      # light goes up and down, and only a little into another colour
        some_ = some.back(good.astype(float)); out[j] = np.clip(np.stack([some.back(R[:, a]) for a in range(3)], 1)/np.maximum(some_, 1e-3)[:, None], -.9, .9)*smooth(.2, .6, some_)[:, None]
    return on, much[on], out


def repainted(rgb, u, step, much, size):
    """A picture with its light changed where it shows these spots."""
    cell = max(1., .1*size); wide, tall = int(rgb.shape[1]/cell)+2, int(rgb.shape[0]/cell)+2; at = np.clip((u/cell).astype(int), 0, [wide-1, tall-1]); at = at[:, 1]*wide+at[:, 0]; blur = lambda a: gaussian_filter(np.bincount(at, a, wide*tall).reshape(tall, wide), 1.6); many = blur(np.ones(len(u))); g = np.stack([blur(step[:, a]*much) for a in range(3)], -1)/(many+.02*max(np.percentile(many[many > 0], 50), 1e-6))[..., None]
    y, x = np.mgrid[:rgb.shape[0], :rgb.shape[1]]; q = [(y+.5)/cell-.5, (x+.5)/cell-.5]; return (rgb*np.exp(np.stack([map_coordinates(g[..., a], q, order=1, mode="nearest") for a in range(3)], -1))).astype("f4")


def dressed(pictures, tell=lambda *a: None, worn=()):
    """The whole figure: its surface, what it wears, and where its joints are."""
    above = {k: q for k, q in pictures.items() if q.tip or q.over}; pictures = {k: q for k, q in pictures.items() if k not in above}      # they paint what a level one cannot see, and have no say in the rest
    found = around(pictures, tell); views, tracks = found["views"], found["tracks"]; together(lambda k: pictures[k].under_strays(views[k]), [k for k in pictures if pictures[k].close and k in views]); field = Solid(found, pictures); tell("solid")
    X = [(t[2], ((t[7]-t[2])*t[5]).sum(1), t[6]) for t in tracks]
    if X: field.sink(np.concatenate([q[0] for q in X]), np.clip(np.concatenate([q[1] for q in X]), -1.6, .6), np.concatenate([q[2] for q in X]), pictures, views, found["face"]); tell("sunk")
    glasses = shape = leaves = bend = stands = None
    if found["face"] is not None and len(found["marks"]) > 1:
        shape = visage.bent(found["face"], found["marks"], pictures, views, tell=tell); rim = visage.lids(shape, found["marks"], pictures, views, tell); worn_ = None if rim is None else spectacled(np.concatenate(rim).mean(0), found["marks"], views, pictures, tell)
        if worn_ is not None: shape = visage.bent(found["face"], found["marks"], pictures, views, tell=tell, covers={k: spectacles.Hidden(worn_, views[k], q, k) for k, q in pictures.items()}); rim = visage.lids(shape, found["marks"], pictures, views, tell) or rim      # the nose again, now that it is known what is glasses
        shape = shape if rim is None else visage.seated(shape, rim); bend = skull.forehead(skull.bare(found["face"], shape), found["face"], pictures, views, tell); shape = shape if bend is None else (bend(shape[0]), *shape[1:]); visage.into(field, shape, visage.before_ears(shape, found["marks"], pictures, views)); field.trim(pictures, views, found["face"][:, 2].min()); field.face = cKDTree(found["face"]); tell("face in")
        if worn_ is not None: glasses = glazed(field, worn_, views, pictures)
    if field.top is not None: field.combed(found["face"][:, 2].min() if found["face"] is not None and len(found["face"]) else TALL*.88, found["face"])
    if above:
        cloud = np.concatenate([Grid.skin(g, F) for g, F in (field.body, *([field.top] if field.top else []))]); some = next((views[k] for k in pictures if pictures[k].close), views[next(iter(views))]); raise_ = {k: over_view(q) if q.over else raised(q, cloud, some.far, some.mid, tell) for k, q in above.items()}
        for k, q in above.items(): q.solid = solid(q, raise_[k])
        field.carve({k: q for k, q in above.items() if q.tip > 30}, raise_, found["face"][:, 2].min() if found["face"] is not None and len(found["face"]) else TALL*.88, found["face"])
    if field.top is not None and found["face"] is not None and len(found["face"]):
        grid, F = field.top; stands = knobs.found(pictures, views, found["face"], grid.at[F.ravel() < 0], tell); round_ = [b for b in (stands or ())[1:] if knobs.outside(b, found["face"]).min() > 1.]; stands = [stands[0], *round_] if round_ else None      # what a face lies in, or right beside, is the head itself and no bun
        if stands: knobs.freed(field, stands, found["face"], pictures, views)
        if shape is not None:                                            # a head under the hair, with ears and a forehead
            close = {k: q for k, q in pictures.items() if q.close}; tell("a head under the hair", "from the plain person's, with this face"); got = hairdo.bald(pictures, found, tell, hair=False)
            if got is not None:
                got = got if bend is None else (bend(got[0]), *got[1:]); some = [k for k in views if k in close and hairdo.whole(close[k])]; leaves = lugs.made(dict(zip(some, together(lambda k: hairdo.laid(close[k]), some))), {k: views[k] for k in some}, *got[:4], tell); head = *got[:3], got[4]["lugs"]
                if leaves is not None: head = leaves[1], leaves[2], *head[2:]
                lugs.painted_out(pictures, views, [] if leaves is None else leaves[0], fill, strands_through)      # an ear of its own stands before a head without one
            else: head = skull.bare(found["face"], shape); far = skull.listening(head, pictures, views); head = skull.bare(found["face"], shape, far)
            skull.under(field, head, skull.covered(head, found["face"], close, views), found["face"], shape, close, views, None if leaves is None else np.concatenate([v for v, *_ in leaves[0]]))
            field.trim(pictures, views, found["face"][:, 2].min(), .12)      # hair that hangs on a jaw makes it no wider
    if found["face"] is not None and len(found["face"]): field.collar = collar.found(pictures, views, found["face"], tell)
    if shape is not None: visage.undercut(field, shape, found["marks"], pictures, views, found["face"], tell)
    marks = found["joints"] or {}; marks = {**{JOINTS[k]: v for k, v in marks.items() if k in JOINTS}, **jointed(pictures, views)}; limbs = limbed(marks, field, found["face"]); field.split(limbs)
    torso.shaped(field, limbs, tell)
    if 1 in field.between: field.curtain(limbs, pictures, views)
    if field.gown: field.stands([l for l in limbs if "leg" in l.name])
    hem = field.sheet[0][np.flatnonzero((field.sheet[5] > 0).any(1)).min()] if field.sheet is not None else None; legs = stance.found(limbs, pictures, views, np.mean([l.joints[0 if hem is not None else 1][2] for l in limbs if "leg" in l.name])+(-6 if hem is not None else 6), hem, tell) if not field.gown and (found["joints"] and 1 not in field.between or field.sheet is not None) else None
    if legs is not None: top = legs[0][0].z[-1]-4; field.feet = *stance.solid(legs[0], top), top; field.fork = legs[0]
    if any(q.close for q in pictures.values()): field.trailed(limbs, pictures, views, tell)
    if field.top is not None and found["face"] is not None and len(found["face"]): field.crowned(pictures, views, found["face"], stands[1:] if stands else ())      # after what hangs behind the neck is a thing of its own
    if "arm" in " ".join(l.name for l in limbs) and not field.arms: field.hands = [h for h in together(lambda l: Hand(l, np.sign(l.joints[3][0]-limbs[0].joints[-1][0]) or 1, pictures, views), [l for l in limbs if "arm" in l.name]) if h.ok]; tell("hands", [(h.name, h.k, h.back, round(getattr(h, "fit", 0), 2), len(h.lines.get(id(h.q), ()))) for h in field.hands])
    whole = {k: q for k, q in pictures.items() if not (q.close or q.bare)} if len(field.hands) else {}
    for h, fore in zip(field.hands, together(lambda h: strips.Tube(h, whole, views, tell), field.hands)): h.fore = fore if fore.ok else None
    flatly = pictures; pictures, views = {**pictures, **above}, {**views, **(raise_ if above else {})}
    if field.collar is not None: field.collar.settle(field.piece(0))
    if worn: field.kit = kit.Kit(worn, pictures, views, field, tell)
    p, n, f, piece = field.mesh(); bared = [k for k in pictures if pictures[k].bare]; thin = sheer(field, p, piece, pictures, views, [k for k in flatly if not pictures[k].close]); tell("sheer", round(thin, 2)); real = p.copy(), n.copy()
    if thin and legs is not None:                # through thin cloth every picture shows how the legs go on up to the hip
        legs = stance.found(limbs, flatly, views, np.mean([l.joints[0][2] for l in limbs if "leg" in l.name])+6, hem, tell, True); top = legs[0][0].z[-1]-4; field.seat(legs[0], top, hem); p, n, f, piece = field.mesh(); real = p.copy(), n.copy()
    if field.sleeves: *real, f, piece, p, n = field.like(p, n, f, piece)      # painted as if it lay where a picture shows the like of it
    if field.sheet is not None: p, n = field.outside(p, n, piece)
    inner = field(p) < -.6; behind = inner & (piece == 0) & (field.undressed()(p) > -.6) if field.sleeves and bared else np.zeros(len(p), bool); tell("mesh", len(p), "hangs", int((piece == 1).sum())); order = [*sorted((k for k in pictures if pictures[k].close), key=lambda k: (k in above, -side_now(views[k]))), *sorted((k for k in pictures if not pictures[k].close), key=lambda k: (k in above, -side_now(views[k])))]; heads = sum(pictures[k].close for k in order) if field.low is not None else 0; pair = {k: o for k, o in found.get("twins", {}).items() if field.hands}
    for o in pair.values(): order.remove(o)                              # its arms come from the picture it was drawn over
    ankle = 6 if not found["joints"] else max([6]+[found["joints"][k][2]+4 for k in ("left_foot_joint", "right_foot_joint") if k in found["joints"]])
    fringe = max(field.low+9, found["face"][:, 2].min()-5 if found["face"] is not None and len(found["face"]) else 0) if heads else marks["neck", 0][2] if ("neck", 0) in marks else ankle
    tree = cKDTree(p); limb = np.where(piece == 2, 0, piece) if field.hands else piece; arms = None if not field.hands else np.max([(i+1)*(h.held(p) > .5) for i, h in enumerate(field.hands)], 0); sleeve = np.any([arms > 0, *(h.sleeve(p) for h in field.hands)], 0) if field.hands else np.zeros(len(p), bool)
    if field.sleeves and field.hands: arms = np.where((piece == 2) | (piece == 5), arms, 0); sleeve &= (piece == 2) | (piece == 5)

    laid_on = []                                     # every picture has its arms in a spot of its own, and paints them from there
    def along_it(i):
        h = field.hands[i]; m = np.flatnonzero(arms == i+1); far, _, wrist = h.run(real[0][m], h.path); elbow = np.linalg.norm(h.path[1]-h.path[0]); on = {k: q for k, q in flatly.items() if not (q.close or q.bare)}
        got = strips.found(h.path, wrist, elbow, h.root, real[0][m] if h.fore is None else h.fore.bared(real[0][m]), far, h.k, h.name.split("_")[0], on, views, tell) if len(m) else {}; return h, m, far, elbow, wrist, got
    for i, one in enumerate(together(along_it, range(len(field.hands)))):
        laid_on.append(one)
        for k in one[-1]: flatly[k].laid = flatly[k].laid | {i}
    def armed(k, out):
        for h, m, far, elbow, wrist, got in laid_on:
            if h.fore is not None and k in got: h.fore.sees[k] = out[1][m]*np.clip(out[2][m]-.35, 0, 1)**2
            if k in got: out[0][m] += strips.moved(got[k], out[0][m].astype(float), far, h.root+3, h.path, real[0][m], wrist).astype("f4"); out[1][m] *= strips.paints(got[k], h.path, wrist, real[0][m], far, next((v[-1][0] for v in got.values() if v[-1] is not None), wrist+99)).astype("f4")
            elif len(got) > 3: out[1][m] *= 1-(.9 if pictures[k].over is None else 1)*smooth(elbow-6, elbow-1, far)      # one whose arm was not found may paint what lies elsewhere, so it has a say only where none of those looks
        return out
    for k in bared if behind.any() else (): closed(pictures[k], views[k], [a.at for a in field.sleeves if a.side*views[k].turn[1][0] < 0])
    top_ = field
    def lie_(k, field):
        if not field.sleeves: return laid(field, p, n, views[k], pictures[k], limb, tree, arms, hits if field is top_ else {})
        if not pictures[k].bare: u, see, square = laid(field, p, n, views[k], pictures[k], limb, tree, arms, hits if field is top_ else {}); return u, np.where(behind, 0, see), square
        u, see, square = laid(field.undressed(), p, n, views[k], pictures[k], limb, tree, None); return u, np.where((piece == 5) | (piece == 2), 0, see), square
    def placed_(k, field):
        """With both feet where this very picture has them: no two have them in quite the same spot."""
        out = armed(k, lie_(k, field))
        if legs is None or k not in legs[1]: return out
        l = legs[0][0]; top = field.feet[2]; end = l.stands(l.fork)+3 if l.fork else top; m = np.flatnonzero((piece == 0) & (p[:, 2] < top)); way = np.stack([np.linalg.norm(p[m, :2]-np.stack([np.interp(p[m, 2], l.z, l.c[:, j]) for j in (0, 1)], 1), axis=1) for l in legs[0]], 1); near = way.argmin(1); share = smooth(-1.5, 1.5, way[:, 0]-way[:, 1])[:, None] if hem is not None else near[:, None]; a, b = (np.asarray(q) for q in legs[1][k])
        out[0][m] += ((a*(1-share)+b*share)*(1-smooth(end-25, end, p[m, 2]))[:, None]*np.exp(views[k].v[3])).astype("f4")
        return out
    def lie(k): out = hangs_(k); return out if field.kit is None else field.kit.laid(k, views[k], pictures[k], p, n, piece, out)
    def hangs_(k):
        out = placed_(k, field)
        if not thin: return out
        them = placed_(k, field.uncovered()); hung = piece == 1; q, v = pictures[k], views[k]; step = max(1, round(np.exp(v.v[3])*.2)); _, _, cell, _ = traced(field.uncovered(), [(v, q, step)])[0]; there = np.ones((len(range(step//2, q.tall, step)), len(range(step//2, q.wide, step))), bool); there[cell[:, 1], cell[:, 0]] = False
        c = np.clip(np.floor(v(p[hung])/step).astype(int), 0, np.array(there.shape[::-1])-1); u, see, square = (np.where(hung[:, None] if a.ndim > 1 else hung, a, b).astype("f4") for a, b in zip(out, them)); see[hung] *= smooth(.6, 1.4, distance_transform_edt(there)[c[:, 1], c[:, 0]]*step/np.exp(v.v[3])); return u, see, square      # thin cloth has its own color only where nothing is behind it
    field.shirt = None; field.baked = Baked(field)
    if field.sleeves and bared: field.undressed().baked = Baked(field.undressed())
    if thin: field.uncovered(); field.bared.undressed().baked = Baked(field.bared.undressed()) if field.sleeves and bared else None
    tell("baked"); shots = [(views[k], pictures[k], finely(views[k])) for k in order if not (field.sleeves and pictures[k].bare)]; hits = {(id(q), step): hit for (_, q, step), hit in zip(shots, traced(field, shots))}
    if field.kit is not None and field.kit.hid is None: field.kit.hid = np.zeros(len(p), bool)      # all of them mark in the same one
    put = together(lie, order); sheet = dict(pictures); inner &= ~behind
    if field.sleeves: m = np.flatnonzero(piece == 5); side = np.zeros(len(m)); [np.copyto(side, (p[m]-a.at) @ a.out, where=(p[m, 0]-field.trunk[0])*a.side > 0) for a in field.sleeves]; d = field.told(p[m])[0]; inner[m] |= (d < -.2) | ((d < .3) & (side < -.5))     # the round end of an arm inside its shoulder
    for k, o in pair.items():
        q = sheet[k] = Sheet(pictures[k], pictures[o]); them = armed(o, laid(field, p, n, views[o], pictures[o], limb, tree, arms, hits)); mine = put[order.index(k)]; size = np.exp(views[k].v[3])
        tell("arm", [h.path.round(1).tolist() for h in field.hands]); drawn = gaussian_filter(binary_opening(gaussian_filter(np.abs(pictures[k].rgb-pictures[o].rgb).max(2), 1.) > .05, iterations=2).astype("f4"), .3*size); m = sleeve & (map_coordinates(drawn, [them[0][:, 1]-.5, them[0][:, 0]-.5], order=1, mode="nearest") > .15) # beside the arm the two are one, and the bare one knows what is there
        for h, at, far, *_, got in laid_on:
            if o in got: m[at[far > h.root+8]] = True      # where that picture has this arm is known, however much it looks like what is behind it
        cut = f[(some := m[f]).any(1) & ~some.all(1)]; twice = np.unique(cut[~m[cut]]); name = np.arange(len(p)); name[twice] = len(p)+np.arange(len(twice)); f = np.where((some.any(1) & ~some.all(1))[:, None], name[f], f)      # no facet has corners in both, so the ones along the seam are there twice
        for h, at, *_ in laid_on:
            if h.fore is not None: too = np.searchsorted(at, twice[np.isin(twice, at)]); h.fore.sees = {o_: np.r_[v, v[too]] for o_, v in h.fore.sees.items()}
        laid_on = [(h, np.r_[at, len(p)+np.flatnonzero(again)], np.r_[far, far[np.searchsorted(at, twice[again])]], *rest) for h, at, far, *rest in laid_on for again in [np.isin(twice, at)]]      # those are on that arm too
        put = [tuple(np.concatenate((a, a[twice])) for a in one) for one in put]; mine = put[order.index(k)]; them = them[0], np.r_[them[1], mine[1][len(p):]], np.r_[them[2], mine[2][len(p):]]; over_ = np.concatenate((them[0], them[0][twice])); them = over_, *them[1:]; m = np.r_[m, np.ones(len(twice), bool)]
        p, n, piece, inner, arms, limb, sleeve = (np.concatenate((a, a[twice])) for a in (p, n, piece, inner, arms, limb, sleeve)); real = [np.concatenate((a, a[twice])) for a in real]; put[order.index(k)] = tuple(np.where(m[:, None] if a.ndim > 1 else m, b+[q.start, 0] if a.ndim > 1 else b, a).astype("f4") for a, b in zip(mine, them))
    some = [k for k in order if k in flatly and (pictures[k].close or not heads)]; some = list(dict.fromkeys(min(some, key=lambda k: abs(turned(side_now(views[k])-a))) for a in (0, 90, 180, -90)))      # loose hair as the four that show it best have it, in the same order every time
    tell("laid"); hair = [l for q in together(lambda k: strands(field, *real, views[k], pictures[k], fringe, found["face"], others=[(views[o], pictures[o]) for o in order if o in flatly and pictures[o].close == pictures[k].close], ears=[] if leaves is None else [v for v, *_ in leaves[0]], found=hits), some) for l in q or ()]; many = len(hair); drawn = {}
    for k in some:
        own = [views[k](l.line[-1:])[0, 0] > views[k](p[::50]).mean(0)[0] for l in hair if l.of is views[k]]; drawn[k] = len(own)-sum(own), sum(own)
    hair = paired(hair, field); tell("locks", drawn, len(hair)); hair = few(hair, drawn, p, views)
    if glasses is not None: real = [a.copy() for a in real]; glasses, leaves = put_on(glasses, leaves, real, f, hair)
    m = (piece == 0) & ~inner; hair = emerged(hair, real[0][m].astype(float), real[1][m]) if hair else hair
    tell("strands", many, "locks drawn, as", len(hair)); hair = [(0, *tufted(hair))] if hair else []
    knots = wound(p, n, (piece == 0) & ~inner, put, stands, order, pictures, views, tell) if stands and heads else ()
    size = np.array([[sheet[k].wide, sheet[k].tall] for k in order], float); total = len(p)+sum(len(q[1]) for q in hair)+(0 if glasses is None else len(glasses[0]))+(0 if leaves is None else sum(len(q[0]) for q in leaves[0])); seen = np.zeros((total, len(order)), SEEN); code = lambda u, j: np.clip((u/size[j]+.5)/2*65535+.5, 0, 65534)
    light = lambda c: np.where(c < .04045, c/12.92, ((c+.055)/1.055)**2.4).astype("f4"); full = together(lambda k: grown(sheet[k].rgb, sheet[k].mask > .5, 1.6), order); even = together(lambda j: evened(light(full[j]), sheet[order[j]].away, np.exp(views[order[j]].v[3])) if pictures[order[j]].over is None else np.ones((STEPS, 3), "f4"), range(len(order)))      # what was drawn over has even light already
    def shade(j, u): k = order[j]; q = [u[:, 1]-.5, u[:, 0]-.5]; deep = -map_coordinates(sheet[k].away, q, order=1, mode="nearest")/np.exp(views[k].v[3]); return np.stack([map_coordinates(lit[j][..., a], q, order=1, mode="nearest")*np.interp(deep, np.arange(STEPS)*.2+.1, even[j][:, a]) for a in range(3)], 1).astype("f4")
    lit = together(light, full); every = together(lambda j: shade(j, put[j][0]), range(len(order))); W = owned(p, n, put, [np.sqrt(a) for a in every], together(lambda j: -map_coordinates(sheet[order[j]].away, [put[j][0][:, 1]-.5, put[j][0][:, 0]-.5], order=1, mode="nearest")/np.exp(views[order[j]].v[3]), range(len(order))), order, pictures, views, np.where(sleeve, 2, piece == 1), heads, inner, found["face"], found["marks"], tell, asked_=(asked_ := []), ears=getattr(field, "ears", ()), apart=None if leaves is None else np.concatenate([v for v, *_ in leaves[0]]), leaf=getattr(getattr(field.collar, "leaf", None) and field.collar, "by", None), few=(sleeve & np.isin(arms, [i+1 for i, q in enumerate(laid_on) if len(q[-1]) > 3])).astype(float) if laid_on else None, sole=None if legs is None else legs[0][0].up, seat=None if len(hips := [l.joints[0][2] for l in limbs if "leg" in l.name]) != 2 else (legs[0][0].stands(legs[0][0].fork) if legs is not None and legs[0][0].fork else np.mean(hips)-.05*TALL, np.mean(hips)))
    for best, much in knots: W *= (1-much)[:, None].astype("f4"); W[:, best] += much      # the head is shared out as if no bun stood on it, and a bun ends in the crease where they meet
    cut = None
    if field.collar is not None and field.collar.front in order: i, skin, wall, cloth = field.collar.bare(p, n); j = order.index(field.collar.front); skin = skin*smooth(.3, .7, put[j][1][i])*(piece[i] == 0); W[i] *= ((1-skin)*(1-wall*(piece[i] == 0)))[:, None]; W[i, j] += skin; cut = i, wall*(piece[i] == 0), cloth; tell("bare", len(i), round(float(skin.mean()), 2)) if len(i) else None      # an open collar and the skin in it are as the picture that shows it open has them
    if getattr(field.collar, "leaf", None) is not None:                  # each face of a shirt collar is as the one picture that looks at it, its folds and all, for a hole in that would be mended with cloth from elsewhere
        good = [j for j, k in enumerate(order) if pictures[k].close and pictures[k].over is None and pictures[k].tip <= 0]; i = np.flatnonzero((np.abs(p-(*field.collar.mid, field.collar.leaf[1][2])) < 16).all(1) & (piece != 2) & ~inner); best, much = field.collar.by(p[i], np.array([side_now(views[order[j]]) for j in good]), (.25, .6)); best = np.array(good)[best]; eyes_ = np.stack([views[order[j]].eye for j in range(len(order))])[best]; much = much*smooth(0, .2, (n[i]*eyes_).sum(1)/np.maximum(np.linalg.norm(n[i], axis=1), 1e-6)); W[i] *= 1-much[:, None]; W[i, best] += much; tell("leaf", int((much > .5).sum()))
    for ear, *_ in leaves[0] if leaves is not None else ():               # what lies behind an ear is in no picture, and the one from beside has had its ear painted out: it goes on there as it is round about
        side = np.sign(ear[:, 0].mean()); j = int(np.argmin([abs(turned(side_now(views[k])+90*side)) if pictures[k].close and pictures[k].over is None else 999 for k in order])); i = np.flatnonzero((np.abs(p-ear.mean(0)) < 6).all(1) & (p[:, 0]*side > 0) & (piece == 0)); much = (1-smooth(1.6, 3., cKDTree(ear).query(p[i])[0]))*smooth(-.15, .15, n[i, 0]*side/np.maximum(np.linalg.norm(n[i], axis=1), 1e-6)); W[i] *= 1-much[:, None]; W[i, j] += much
    closed_ = inner.copy(); was = W.sum(1); shows = list(put); onward(p, n, piece, W, put, [(views[k], sheet[k]) for k in order], inner, but=(1,) if thin else ()); low = np.zeros(len(p)) if field.kit is None else field.kit.plain(p, was); bright = []
    if found["face"] is not None and heads:                              # under a chin every picture shows its own bright edge and nothing more, so that is plain skin
        c, chin = found["face"].mean(0), found["face"][:, 2].min(); i = np.flatnonzero((piece == 0) & (p[:, 2] > chin-5) & (p[:, 2] < chin+4) & (np.abs(p[:, 0]-c[0]) < 9) & (p[:, 1] < c[1]+11)); d, j = cKDTree(p[i]).query(p[i], 200, workers=hands()); down = -(n[i][j, 2]*np.exp(-(d/.9)**2)).sum(1)/np.exp(-(d/.9)**2).sum(1)
        low[i] = smooth(.25, .6, down)*smooth(chin-5, chin-3.5, p[i, 2])*(1-smooth(chin+2.5, chin+4, p[i, 2]))*(1-smooth(c[1]+8, c[1]+11, p[i, 1])); bright.append((i[low[i] > 0], 2.5, None))
        i = np.flatnonzero((piece == 0) & (p[:, 2] > chin-7) & (p[:, 2] < chin+2) & (np.abs(p[:, 0]-c[0]) < 9) & (p[:, 1] < c[1]+13)); on = [j for j in range(len(order)) if len(i) and W[i, j].max() > .02]      # and the light round a chin is not a line across the neck behind it
        if on:
            d, near = cKDTree(p[i]).query(p[i], min(200, len(i)), workers=hands()); d = np.exp(-(d/.9)**2); d /= d.sum(1, keepdims=True); had = W[i].sum(1)
            for j, far in zip(on, together(lambda j: brink(p, views[order[j]], p[i], below=True), on)): W[i, j] *= (smooth(.6, 2.2, far)[near]*d).sum(1)
            kept = np.maximum(W[i].sum(1)/np.maximum(had, 1e-6), 1e-3); kept[had < 1e-3] = 1; W[i] /= kept[:, None]; low[i] = np.maximum(low[i], 1-kept); bright[0] = np.union1d(bright[0][0], i[kept < .999]), 2.5, None
    dusk = np.zeros(len(p), "f4"); p_, n_ = real      # where a spot is itself, not the one beside it that it goes on from
    for side, at in getattr(field, "ears", ()) if heads else ():          # the fold behind an ear is seen by no picture as it is, only a shred of it by each: it is as what lies round it, in the shade
        i = np.flatnonzero((np.abs(p_-at) < 6).all(1) & (piece == 0) & ~closed_)
        if len(i) < 200: continue
        shut = buried(p_, n_, i); d, j = cKDTree(p_[i]).query(p_[i], 60, workers=hands()); w = np.exp(-(d/.35)**2); shut = (shut[j]*w).sum(1)/w.sum(1); deep_ = smooth(.45, .7, shut); shut = smooth(.12, .4, shut); beside_ = int(np.argmin([abs(turned(side_now(views[k])+90*side)) if pictures[k].close and pictures[k].over is None else 999 for k in order])); shut *= 1-smooth(.25, .5, n_[i] @ views[order[beside_]].eye/np.maximum(np.linalg.norm(n_[i], axis=1), 1e-6))*smooth(.4, .8, put[beside_][1][i])*(1-smooth(-.1, .3, n_[i, 1]/np.maximum(np.linalg.norm(n_[i], axis=1), 1e-6))); shut = np.maximum(shut, deep_); low[i] = np.maximum(low[i], shut); dusk[i] = np.maximum(dusk[i], shut); tell("behind an ear", int((shut > .5).sum()))
    if field.legs is not None: i = np.flatnonzero((piece == 0) & (p[:, 2] < field.hip)); far = field.facing(p[i], n[i])*(1-np.max([a[1][i]*smooth(.2, .5, a[2][i]) for a in shows], 0)); low[i] = np.maximum(low[i], far); bright.append((i[far > 0], 4.5, None))      # nor does one show all of the inside of a leg
    if thin and (i := np.flatnonzero(piece == 1)).size > 200:           # before a leg no picture shows how thin cloth falls, so there it is plain, and no fold from beside it is laid over the leg
        d, j = cKDTree(p[i]).query(p[i], 60, workers=hands()); w = np.exp(-(d/1.2)**2); low[i] = np.maximum(low[i], 1-smooth(.2, .8, (np.minimum(was[i], 1)[j]*w).sum(1)/w.sum(1)))
    if cut is not None: low[cut[0]] = np.maximum(low[cut[0]], cut[1])      # the inside of a collar is as the cloth beside it
    kind, collared = np.zeros(len(p), int), False
    if found["face"] is not None and heads:                              # a collar that comes up to the jaw is no skin in the shade: what is plain there is as what it is itself
        hue = lambda a: a/np.maximum(a.sum(1, keepdims=True), 1e-4); i = np.flatnonzero((piece == 0) & ~inner & (p[:, 2] > chin-12) & (p[:, 2] < chin+8) & (np.hypot(p[:, 0]-c[0], p[:, 1]-c[1]-8) < 16)); by = [j for j, k in enumerate(order) if pictures[k].close and pictures[k].over is None and pictures[k].tip <= 0]; votes = together(lambda j: smooth(.5, .9, put[j][1][i])*smooth(.25, .6, put[j][2][i])*smooth(.3, 1., brink(p, views[order[j]], p[i]))*smooth(.3, 1., brink(p, views[order[j]], p[i], below=True)), by); skin = np.median(hue(sum(put[j][1][m, None]*every[j][m] for j in range(len(order)))), 0) if len(m := np.flatnonzero((piece == 0) & (cKDTree(found["face"]).query(p)[0] < .6))) else None
        below = smooth(-.15, -.4, n[i, 2]/np.maximum(np.linalg.norm(n[i], axis=1), 1e-6))*(p[i, 1] < found["face"][:, 1].min()+13)*(p[i, 2] > chin-2); votes = [v*(1-below) if abs(turned(side_now(views[order[j]]))) > 100 else v for v, j in zip(votes, by)]      # from behind the neck stands before what is under a jaw
        if skin is not None and len(i) > 200:                             # a loose lock before the jaw is neither of the two
            of = lambda m: np.median(hue(sum(put[j][1][m, None]*every[j][m] for j in by)), 0) if len(m) > 200 else None; hair_, cloth_ = (of(np.flatnonzero((piece == 0) & ~inner & m)) for m in (p[:, 2] > found["face"][:, 2].max()+5, (p[:, 2] < chin-7) & (p[:, 2] > chin-11) & (np.hypot(p[:, 0]-c[0], p[:, 1]-c[1]-8) < 12))); gap = lambda a, b: np.abs(a-b).sum(-1)
            if hair_ is not None and cloth_ is not None and min(gap(hair_, skin), gap(hair_, cloth_)) > .15: votes = [v*(gap(h, hair_) > np.minimum(gap(h, skin), gap(h, cloth_))) for v, j in zip(votes, by) for h in [hue(every[j][i])]]; tell("a lock at the jaw", hair_.round(2), cloth_.round(2))
            other = sum(v*(gap(hue(every[j][i]), skin) > .3) for v, j in zip(votes, by)); all_ = sum(votes); tip_ = found["face"][found["face"][:, 2].argmin(), 1]; own_ = .5*below*(1-smooth(tip_+4.5, tip_+6.5, p[i, 1])); all_ = np.maximum(all_, own_); other = np.where(own_ > .1, np.minimum(other, .4*all_), other); told = np.flatnonzero(all_ > .3)      # what looks down right behind a chin is the chin, whatever stands behind it
        if skin is not None and len(i) > 200 and len(told) > 200: at = np.c_[p[i], 1.5*n[i]/np.maximum(np.linalg.norm(n[i], axis=1, keepdims=True), 1e-6)]; d, j = cKDTree(at[told]).query(at, 60, workers=hands()); w = np.exp(-((d-d[:, :1])/.6)**2); what = (other[told][j]*w).sum(1) > .5*(all_[told][j]*w).sum(1); d, j = cKDTree(at).query(at, min(400, len(at)), workers=hands()); w = np.exp(-(d/.8)**2); kind[i] = one_line(p[i], (what[j]*w).sum(1) > .5*w.sum(1)); tell("no skin under the jaw", round(float(kind[i].mean()), 2), skin.round(2))
        i = np.flatnonzero((piece == 0) & (low > 0) & (p[:, 2] > chin-5) & (p[:, 2] < chin+4))
        if kind.mean() > 0 and kind[(piece == 0) & (p[:, 2] < chin-3) & (p[:, 2] > chin-6) & (np.abs(p[:, 0]-c[0]) < 5)].mean() > .7 and len(i):      # and before such a collar the jaw has no light from the neck: who looks at it squarely shows it as it is
            collared = True
            sure = lambda j: W[i, j]*smooth(.3, .5, put[j][2][i])*smooth(.4, 1.2, brink(p, views[order[j]], p[i]))*smooth(.4, 1.2, -map_coordinates(sheet[order[j]].away, [put[j][0][i, 1]-.5, put[j][0][i, 0]-.5], order=1, mode="nearest")/np.exp(views[order[j]].v[3])); low[i] *= 1-np.clip(sum(together(sure, [j for j in range(len(order)) if W[i, j].max() > .02])), 0, 1); tell("jaw as it is drawn", round(float(low[i].mean()), 2))
            i = np.flatnonzero((piece == 0) & ~inner & (kind == 0) & (p[:, 2] > chin-6) & (p[:, 2] < chin+4) & (W.sum(1) > .5)); i = i[cKDTree(p[kind > 0]).query(p[i], distance_upper_bound=1.2, workers=hands())[0] < 1.2]; much = sum(W[i, j]*every[j][i].sum(1) for j in range(len(order))); low[i] = np.maximum(low[i], 1-smooth(.25, .45, much/max(np.median(much), 1e-6))) if len(i) else low[i]; bright[0] = np.union1d(bright[0][0], i[low[i] > 0]), 2.5, None      # and the dark of the collar's own edge is none of the skin above it
    W *= (1-low)[:, None].astype("f4")
    raw, there = list(every), np.linalg.norm(real[0]-p, axis=1) < .02      # as they were drawn, where they show the place itself
    share = W.sum(0)/max(W.sum(), 1); tell("owned", [(k, round(float(s), 3)) for k, s in zip(order, share) if s > .001])
    used = np.flatnonzero((share > .001) | np.isin(np.arange(len(order)), asked_) & (share > 0)); told = [j for j, k in enumerate(order) if k in flatly and pictures[k].close]; mended = None if found["face"] is None or len(told) < 3 else one_light(p, n, piece, W, every, put, told, found["face"], [None if pictures[k].glass is None else map_coordinates(pictures[k].glass.astype("f4"), [put[j][0][:, 1]-.5, put[j][0][:, 0]-.5], order=1) for j, k in enumerate(order)], tell=tell)
    if mended is not None:
        on, much, steps = mended; dark = lambda c: np.where(c < .0031308, c*12.92, 1.055*np.maximum(c, 1e-6)**(1/2.4)-.055).astype("f4")
        for j in (j for j in used if j in steps): m = put[j][1][on] > .1; lit[j] = repainted(lit[j], put[j][0][on][m], steps[j][m], much[m], np.exp(views[order[j]].v[3])); full[j] = np.clip(dark(lit[j]), 0, 1); lit[j] = light(full[j]); every[j] = shade(j, put[j][0])
    if found["face"] is not None:                                         # bare skin goes over from one picture into the next slowly, but a line on it that both draw would be there twice: that is drawn by one
        i = np.flatnonzero((piece == 0) & ~inner & (W.max(1) < .97) & (W.sum(1) > .5)); i = i[cKDTree(found["face"]).query(p[i], distance_upper_bound=6, workers=hands())[0] < 6] if len(i) else i
        if len(i) > 200:
            d, k = cKDTree(p[i]).query(p[i], 40, distance_upper_bound=.7, workers=hands()); ok = np.isfinite(d); k = np.where(ok, k, 0); w = np.exp(-(np.where(ok, d, 9)/.3)**2); w /= w.sum(1, keepdims=True); mean = lambda a: (a[k]*w).sum(1); lines = np.zeros(len(i))
            for j in used:
                m = W[i, j] > .05
                if m.sum() > 50: a = np.log(np.maximum(every[j][i].sum(1), 1e-3)); lines = np.maximum(lines, np.sqrt(mean(np.where(m, a-mean(a), 0)**2)))
            much = 1+7*mean(smooth(.05, .11, lines)); had = W[i].sum(1); w = np.power(np.maximum(W[i], 0), much[:, None]); W[i] = w*(had/np.maximum(w.sum(1), 1e-9))[:, None]; tell("lines drawn by one", len(i), round(float((much > 4).mean()), 2), np.quantile(lines, [.1, .5, .9]).round(3))
    meet = [(a, b) for x, a in enumerate(used) for b in used[x+1:] if ((W[:, a] > .1) & (W[:, b] > .1)).sum() > 200 and (abs(turned(side_now(views[order[a]])-side_now(views[order[b]]))) < 65 if order[a] in flatly and order[b] in flatly else views[order[a]].eye @ views[order[b]].eye > .4)]; tell("meet", len(meet)); even_out = Level(p, n); moves = [np.zeros_like(put[j][0]) for j in range(len(order))]
    rounds = [armed_ for armed_ in (False, True) if (np.any(sleeve == armed_) if len(field.hands) else not armed_)]; pairs = {(armed_, q): tuple(pair.get(order[j], order[j]) if armed_ else order[j] for j in q) for armed_ in rounds for q in meet}; ways = list(dict.fromkeys(pairs.values())); mids = [between(pictures, views, *q) for q in ways]; ways = dict(zip(ways, together(lambda q: slid(pictures, views, *q), [(*q, *m, hit) for q, m, hit in zip(ways, mids, traced(field, [(mid, Blank(pictures[q[0]]), step) for q, (mid, step) in zip(ways, mids)], True))])))      # the arms go by the same two pictures as the rest, unless one of them has its arms from another
    for armed_ in rounds:
        for a, b in meet:
            mid, step, *D = ways[pairs[armed_, (a, b)]]
            on = np.flatnonzero((W[:, a] > 0) & (W[:, b] > 0) & (sleeve == armed_)) if len(field.hands) else np.flatnonzero((W[:, a] > 0) & (W[:, b] > 0))
            if len(on) < 200: continue
            u = mid(p[on])/step-.5; A, B = (np.stack([map_coordinates(d[..., j], [u[:, 1], u[:, 0]], order=1, mode="nearest") for j in (0, 1)], 1) for d in D); here = Level(p[on], n[on]); level = here.level; gone = lambda s: level(np.abs(shade(a, put[a][0][on]+.5*s*A)-shade(b, put[b][0][on]+.5*s*B)).sum(1)); good = 1-smooth(.75, .95, gone(1)/np.maximum(gone(0), 1e-4)); good = level(good)*(1-smooth(1.5, 3., np.maximum(np.hypot(*A.T)/np.exp(views[order[a]].v[3]), np.hypot(*B.T)/np.exp(views[order[b]].v[3]))))      # only where it brings the two together
            moves[a][on] += A*(W[on, b]*good)[:, None]; moves[b][on] += B*(W[on, a]*good)[:, None]
    if collared and cloth_ is not None:                                # neither to line two pictures up nor to go on past what one shows is a reason to carry a spot over the line where a collar meets the skin
        near_ = np.flatnonzero((piece == 0) & ~inner & (real[0][:, 2] > chin-6) & (real[0][:, 2] < chin+4)); bare_ = lambda j, u: gap(hue(shade(j, u)), skin)-gap(hue(shade(j, u)), cloth_); back_ = 0
        for j in used:
            m = near_[(W[near_, j] > 0) & (put[j][1][near_] > .5) & (real[1][near_] @ views[order[j]].eye > .3*np.linalg.norm(views[order[j]].eye))]
            if len(m): own = pictures[order[j]].on(views[order[j]](real[0][m])).astype(put[j][0].dtype); a_, b_ = bare_(j, own), bare_(j, put[j][0][m]+moves[j][m]); on = (a_*b_ < 0) & (np.abs(a_) > .1); put[j][0][m[on]] = own[on]; moves[j][m[on]] = 0; back_ += int(on.sum())
        tell("stay on their side of the collar", back_)
    if leaves is not None: still = smooth(3, 6, np.min([cKDTree(ear).query(p, distance_upper_bound=7)[0] for ear, *_ in leaves[0]], 0).clip(0, 9)); moves = [m*still[:, None] for m in moves]      # an ear that one picture still has and another has not would draw the hair round it out of its course
    for i, q in enumerate(laid_on):                                      # an arm laid straight in every picture lies as it should: two at a time they would only pull it apart again
        if len(q[-1]) > 3: m = np.flatnonzero(arms == i+1); far = q[0].run(real[0][m], q[0].path)[0]; moves = [v*(1-(np.bincount(m, smooth(q[0].root+3, q[0].root+8, far), len(p))))[:, None] for v in moves]
    shown = np.zeros((len(p), 3), "f4")
    for j in used: m = np.flatnonzero(W[:, j] > 0); shown[m] += W[m, j, None]*shade(j, put[j][0][m]+moves[j][m])
    dim, plain = even_out.shine(shown, every, [(a[1] > .6) & (a[2] > .3) for a in put]); dim[W.sum(1) < .5] = 1; gain = even_out.agreed(W[:, used], [every[j].sum(1) for j in used], [(put[j][1] > .5) & (put[j][2] > .3) for j in used], np.where(piece == 2, 5, piece) if any(h.fore is not None for h in field.hands) else piece); shown *= (gain*W[:, used]).sum(1)[:, None]/np.maximum(W[:, used].sum(1), 1e-6)[:, None]; tell("gain", np.quantile(gain, [.02, .5, .98]).round(2)); every_ = np.ones((len(p), len(order)), "f4"); every_[:, used] = gain; tell("shine", round(float((dim < .8).mean()), 3))
    for h, m, *_, got in laid_on:
        some = [(j, pair.get(k, k)) for j, k in enumerate(order) if j in used and h.fore is not None and pair.get(k, k) in h.fore.sees]; even_ = h.fore.evened(real[0][m], shown[m].sum(1)*dim[m], [(every[j].sum(1)[m], h.fore.sees[k], W[m, j]) for j, k in some]) if len(some) > 3 else None
        if even_: w = even_[0]; dim[m] = dim[m]**(1-w); [every_.__setitem__((m, j), every_[m, j]**(1-w)*g**w) for (j, _), g in zip(some, even_[1])]; shown[m] *= ((W[m].sum(1)+np.sum([W[m, j]*(g-1) for (j, _), g in zip(some, even_[1])], 0))/np.maximum(W[m].sum(1), 1e-6))[:, None]**w[:, None]
    for j, (u, *_) in enumerate(put): u += moves[j]; seen["see"][:len(p), j] = np.round(np.clip(dim*every_[:, j]/LIT, 0, 1)*255); seen["at"][:len(p), j] = code(u, j); seen["face"][:len(p), j] = np.round(255*W[:, j])
    if field.sleeves: field.both(seen, [views[k] for k in order], size)
    # one coat for what no picture sees
    ok = (W.sum(1) > .5) & ~inner; some = np.flatnonzero(ok); some = some[np.random.default_rng(0).permutation(len(some))[:400000]]; inside = lambda j: -map_coordinates(sheet[order[j]].away, [put[j][0][some, 1]-.5, put[j][0][some, 0]-.5], order=1, mode="nearest")/np.exp(views[order[j]].v[3])
    glow = glowing([(np.stack([map_coordinates(lit[j][..., a], [put[j][0][some[m], 1]-.5, put[j][0][some[m], 0]-.5], order=1, mode="nearest") for a in range(3)], 1), shown[some[m]], deep[m]) for j, k in enumerate(order) if pictures[k].over is None for deep in [inside(j)] for m in [np.flatnonzero((put[j][1][some] > .8) & (deep > 0) & (deep < 2.5))] if len(m) > 2000]); tell("glow", None if glow is None else glow[:, 0].round(2))
    colour = np.where(ok[:, None], plain*((shown.sum(1)*dim)/np.maximum(plain.sum(1), 1e-4))[:, None], 0).astype("f4")
    for k, what in [(k, a) for k in np.unique(piece) for a in np.unique(kind[piece == k])]:      # each piece by what is seen of that piece
        src = np.flatnonzero(ok & (piece == k) & (kind == what)); to = np.flatnonzero(~ok & (piece == k) & (kind == what)); src = src[np.random.default_rng(0).permutation(len(src))[:150000]]
        if not len(to) or len(src) < 12: continue
        near = np.c_[p, 3*n]; cells = np.unique(np.floor(near[to]/1.5).astype(int), axis=0, return_inverse=True)[1].ravel(); many = np.bincount(cells); mid = np.stack([np.bincount(cells, near[to][:, c])/many for c in range(6)], 1); d, i = cKDTree(near[src]).query(mid, min(200, len(src)), workers=hands()); told = np.median(colour[src][i], 1); d, i = cKDTree(mid).query(near[to], min(8, len(mid)), workers=hands()); d, i = d.reshape(len(to), -1), i.reshape(len(to), -1); w = 1/(d+.5)**2; colour[to] = (told[i]*w[..., None]).sum(1)/w.sum(1, keepdims=True)      # what is usual near there, for no picture shows it
    if thin and (src := np.flatnonzero(ok & (piece == 1) & (was > .8))).size > 200:      # it hardly shows before a leg: the quietest of it, without the light on its folds
        much = colour[src].sum(1); a, b = np.quantile(much, [.1, .35]); i = np.flatnonzero((piece == 1) & (low > 0)); quiet = np.median(colour[src][(much >= a) & (much <= b)], 0); hung = np.flatnonzero(piece == 1); leg = np.flatnonzero(ok & (piece == 0) & (p[:, 2] > p[hung, 2].min()) & (p[:, 2] < p[hung, 2].max()))
        if len(leg) > 200 and len(i): d, j = cKDTree(p[hung]).query(p[leg], distance_upper_bound=20, workers=hands()); on = np.isfinite(d); leg, j, d = leg[on], hung[j[on]], d[on]; leg = leg[((p[j]-p[leg])*n[leg]).sum(1) > .5*d]; quiet = quiet*min(1, thin*np.median(colour[leg].sum(1))/max(quiet.sum(), 1e-6)) if len(leg) > 200 else quiet; tell("quiet", quiet.round(3))      # what shows through it has its light in it already, so it brings only what it takes away
        colour[i] += (quiet-colour[i])*low[i, None].astype("f4")
    if cut is not None and (cut[1] > 0).any():                         # the cut side of a collar is as light as its cloth
        i, much, src = cut[0][cut[1] > 0], cut[1][cut[1] > 0], cut[2]; src = src[ok[src] & (low[src] == 0) & (piece[src] == 0)]
        if len(src) > 400: d, j = cKDTree(p[src]).query(p[i], 400, workers=hands()); g = np.exp(-((d-d[:, :1])/1.5)**2); colour[i] += ((colour[src][j]*g[..., None]).sum(1)/g.sum(1, keepdims=True)-colour[i])*much[:, None]
    edge = visage.jawline(*real, piece, inner, found["face"], [(raw[j], there*smooth(.4, .8, put[j][1])*smooth(.1, .8, put[j][2])*smooth(.4, 1., -map_coordinates(sheet[k].away, [put[j][0][:, 1]-.5, put[j][0][:, 0]-.5], order=1, mode="nearest")/np.exp(views[k].v[3]))) for j, k in enumerate(order) if k in flatly and pictures[k].close], colour, tell, about=visage.beside(*real, found["marks"], pictures, views)) if found["face"] is not None and heads else None
    if edge is not None: under = np.zeros(len(p)); under[edge[0]] = edge[3]; bright.insert(1, (bright[0][0], 2.5, under))      # below the line of a jaw it is as dark as the neck, not as light as the cheek
    for i, reach, below in [(i[kind[i] == a], reach, below) for i, reach, below in bright for a in np.unique(kind[i])]:
        if not len(i): continue
        src = np.flatnonzero((kind == kind[i[0]]) & (piece == 0) & (low == 0) & ok & (p[:, 2] > p[i, 2].min()-3) & (p[:, 2] < p[i, 2].max()+3) & (p[:, 1] < p[i, 1].max()+2)); d, j = cKDTree(p[i]).query(p[src]); src = src[(d < reach) & (True if below is None else (p[src, 2] < p[i[j], 2]-.2) & (below[src] > .9))]; much = colour[src].sum(1); src = src[much < (1.15 if reach > 3 else 1. if collared else .95 if below is None else .88)*np.median(much)] if len(src) else src      # what glows beside it is an edge too
        if len(src) > 50: at = np.unique(np.floor(p[i]/.8).astype(int), axis=0, return_inverse=True)[1].ravel(); many = np.bincount(at); mid = np.stack([np.bincount(at, p[i, a])/many for a in range(3)], 1); g = np.exp(-(((mid[:, None]-p[src[::4]])**2).sum(2))/2.5**2)+1e-9; tone = (g @ colour[src[::4]])/g.sum(1, keepdims=True); d, j = cKDTree(mid).query(p[i], min(8, len(mid)), workers=hands()); w = np.exp(-(d.reshape(len(i), -1)/.9)**2)+1e-6; new = (tone[j.reshape(len(i), -1)]*w[..., None]).sum(1)/w.sum(1, keepdims=True); colour[i] = new if below is None else colour[i]+(new-colour[i])*below[i, None]
    if edge is not None: i, much, tone, _ = edge; colour[i] += (tone-colour[i])*much[:, None]; seen["face"][i] = np.round(seen["face"][i]*(1-much)[:, None])
    def coat(k, u):
        if k not in order: k, u = next((a, u+[sheet[a].start, 0]) for a, o in pair.items() if o == k)      # its arms lie beside the one drawn without them
        j = order.index(k); q = [u[:, 1]-.5, u[:, 0]-.5]; size = np.exp(views[k].v[3]); deep = -map_coordinates(sheet[k].away, q, order=1, mode="nearest")/size
        spots = np.unique(np.round(u).astype(int), axis=0); lo, hi = np.maximum(spots.min(0)-round(size), 0), np.minimum(spots.max(0)+round(size)+1, full[j].shape[1::-1]); box = slice(lo[1], hi[1]), slice(lo[0], hi[0]); near = np.zeros((hi-lo)[::-1], bool); c = np.clip(spots-lo, 0, hi-lo-1); near[c[:, 1], c[:, 0]] = True; near = distance_transform_edt(~near) < size; far = -sheet[k].away[box]/size; lum = light(full[j][box]).sum(2)
        def by(m): m = (m & (far < 1.6) & (far > .1)).astype("f4"); s = .45*size; return gaussian_filter(lum*m, s)/np.maximum(gaussian_filter(m, s), 1e-4)
        rim = float(np.interp(.25, np.arange(STEPS)*.2+.1, np.mean(even[j], 1))); much = np.clip((by(far < .4)/np.maximum(by(far > .8), 1e-3)-1)/max(1/max(rim, .3)-1, .05), 0, 1); tell("light along a hand", k, round(rim, 2), round(float(np.median(much[near & (far > .1) & (far < .4)])), 2))      # a sleeve may have a bright line along it where the hand has none
        much = map_coordinates(much, [q[0]-lo[1], q[1]-lo[0]], order=1, mode="nearest"); return np.stack([map_coordinates(light(full[j][..., a]), q, order=1, mode="nearest")*(1-much*(1-np.maximum(np.interp(deep, np.arange(STEPS)*.2+.1, even[j][:, a]), .3))) for a in range(3)], 1)
    alone = []
    for hand in field.hands: i = np.flatnonzero((piece == 2) & hand.past(p)[1]); colour[i] = hand.lifted(p[i], n[i], hand.paint(p[i], n[i], coat))*hand.shade(p[i])[:, None]; seen["face"][i] = 0; alone.append(i)      # these wear their own colours, from any side, and no light from the edge of a picture
    for hand in field.hands:                                           # and so does the wrist as far as into the sleeve, or two outlines that disagree draw a cuff twice
        far, near = hand.past(p); i = np.flatnonzero(((piece == 0) & ~inner | (piece == 5)) & near & (far > -7) & (far < hand.START+1)); out = p[i]-hand.at-far[i, None]*hand.way; i = i[(np.abs(hand(p[i])) < 3) & ((piece[i] == 5) | ((out*n[i]).sum(1) > 0))]
        if len(i) < 40: continue
        end = hand.paint(p[i], n[i], coat); above, skin = end[far[i] < -4], end[far[i] > hand.START-.5]
        if min(len(above), len(skin)) < 20 or np.linalg.norm(np.median(above, 0)-np.median(skin, 0)) < .5*np.linalg.norm(np.median(skin, 0)): continue      # no sleeve ends there
        out = p[i]-hand.at-far[i, None]*hand.way; out /= np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-6); ends, off = hand.cuff(coat); tell("cuff", hand.name, np.percentile(ends, [0, 50, 100]).round(1) if len(ends) else None, off and off[1].round(1)); high = np.clip(np.percentile(ends, 5) if len(ends) else 0, -3, 2)
        w = smooth(high-4, high-1.2, far[i])[:, None]; colour[i] = colour[i]*(1-w)+hand.paint(p[i], out, coat, (-.12, -.02), off)*w; seen["face"][i] = np.round(seen["face"][i]*(1-w)); alone.append(i[w[:, 0] > .97])      # little by little, or a line runs round the sleeve
    if field.gown:                                                     # a hem swings, so one side may take it for the shoe or the floor beside it. It is of the cloth right above
        i = np.flatnonzero((piece == 1) & (p[:, 2] < .1*TALL)); k = field.lies(p[i], True)[1]; end, src = i[k < 3], i[(k >= 3) & (k < 5)]; side = lambda q: np.c_[p[q]*[1, 1, .3], 3*n[q]]
        if len(end) and len(src) > 16: was_ = colour[src][cKDTree(side(src)).query(side(end), 16, workers=hands())[1]].mean(1); off = np.abs(np.log(np.maximum(colour[end].sum(1), 1e-4)/np.maximum(was_.sum(1), 1e-4))); much = smooth(.25, .5, off); colour[end] += (was_-colour[end])*much[:, None]; alone.append(end[much > .3]); tell("hem as the cloth above", int((much > .3).sum()), len(end))
    colour = np.maximum(colour*(1-.45*dusk)[:, None], 1e-4); seen["own"][:len(p)][inner] = -127
    for i in alone: seen["own"][i] = -127
    if found["face"] is not None: far = cKDTree(found["face"]).query(p)[0]; i = np.flatnonzero((piece == 0) & (far < 7)); seen["own"][i, 0, 1] = np.round(127*np.maximum(hollow(p[i], n[i]), nosed(p[i], found["face"]))*(1-smooth(3, 6.5, far[i])))
    seen["own"][:len(p), :, 2] = np.where(piece == 1, round(127*thin), 0)[:, None]
    if cut is not None: seen["own"][cut[0][cut[1] > .3], :, 0] = 1      # no picture tells how light the cut side of a collar is
    if thin and (piece == 1).any(): i = np.flatnonzero(piece == 1); top = np.percentile(p[i, 2], 99.8); seen["own"][i, :, 1] = np.round(127*smooth(top-6, top-.5, p[i, 2]))[:, None]      # it comes out from under the belt little by little
    if leaves is not None: real = [real[0].copy(), real[1]]
    for v, *_ in leaves[0] if leaves is not None else ():                # and neither hair nor skin pokes through one
        s = np.sign(v[:, 0].mean()-found["face"][:, 0].mean()); q = real[0]; i = np.flatnonzero((piece == 0) & (q[:, 0]*s > v[:, 0].dot(np.full(len(v), s/len(v)))-2.5) & (np.abs(q[:, 1:]-v[:, 1:].mean(0)) < 5).all(1)); d, j = cKDTree(v[:, 1:]).query(q[i, 1:], 6); down = spectacles.pressed(q[i, 1:], q[i, 0]*s-(v[j, 0]*s).min(1)+.12); m = (d[:, 0] < .12) & (down > 0); real[0][i[m], 0] -= down[m]*s
    P, N, F, C, at = [real[0]], [real[1]], [f], [colour], len(p)
    stiff = (0 if glasses is None else len(glasses[0]))+(0 if leaves is None else sum(len(q[0]) for q in leaves[0])); above = colour[(piece == 0) & (p[:, 2] > found["face"][:, 2].max()+4)] if found["face"] is not None and hair else []
    if len(above) > 500:                                                 # loose hair is as light as the lightest locks it comes from, and never lighter
        shine = above.mean(1); one = np.median(above[shine > np.quantile(shine, .8)], 0); full_ = np.quantile(np.concatenate([light(q[4]).mean(1) for q in hair]), .9); back_ = lambda c: np.where(c < .0031308, 12.92*c, 1.055*np.maximum(c, 1e-6)**(1/2.4)-.055).astype("f4"); hair = [(*q[:4], back_(np.clip(light(q[4]).mean(1, keepdims=True)/full_, 0, 1)*one)) for q in hair]
    grown_ = cKDTree(real[0][(top_ := np.flatnonzero((piece == 0) & ~inner))]) if hair else None
    def lain(v, tone): d, i = grown_.query(v, 6, workers=hands()); own = np.median(colour[top_[i]], 1); return own+(light(tone)-own)*smooth(.35, 1.4, d[:, 0])[:, None]      # a lock that lies on the head is the hair it lies on
    for _, v, w, tri, tone in hair: seen["own"][at:at+len(v)] = -127; P.append(v); N.append(w); F.append(tri+at); C.append(lain(v, tone)); at += len(v)
    for v, w, tri, tone in leaves[0] if leaves is not None else (): seen["own"][at:at+len(v)] = -127; seen["own"][at:at+len(v), :, 3] = 4; P.append(v); N.append(w); F.append(tri+at); C.append(tone); at += len(v)
    if glasses is not None: v, w, tri, tone = glasses; seen["own"][at:at+len(v)] = -127; P.append(v); N.append(w); F.append(tri+at); C.append(light(tone)); at += len(v)
    coats = []
    for j, k in enumerate(order): e = -sheet[k].away/(2.6*np.exp(views[k].v[3])); e[int(sheet[k].floor or 1e9):] = 1; coats.append(np.uint8(np.dstack((full[j], np.sign(e)*np.sqrt(np.minimum(np.abs(e), 1))*.5+.5))*255+.5))
    start = np.array([[-side_now(views[k]), np.exp(views[k].v[3]), *size[j]] for j, k in enumerate(order)], "f4"); even = np.stack([np.pad(e, ((0, 0), (0, 1))) for e in even]).astype("f4"); differ = differing(p, n, put, order, pictures, views, sheet, field.low if heads else None); [differ[k].update(side=round(side_now(views[k]), 1)) for k in order]
    share = seen["face"].sum(0, dtype=float); some = np.sort(np.argsort(-share-1e12*np.isin(np.arange(len(order)), asked_), kind="stable")[:min(MOST, max(4, int((share > 0).sum())))]); tell("worn", len(some), "of", len(order)); first = seen["own"][:, 0].copy(); seen, start, even, coats = seen[:, some], start[some], even[some].reshape(-1, 4), [coats[j] for j in some]; seen["own"][:, 0] = first; even = even if glow is None else np.concatenate((even, glow.reshape(-1, 4)))      # only what it wears goes with it
    return dict(p=np.concatenate(P).astype("f4"), n=np.concatenate(N).astype("f4"), f=np.concatenate(F).astype("u4"), colour=np.concatenate(C).astype("f4"), seen=seen, start=start, even=even, rings=np.array([len(some), glow is not None, 0, stiff]), wears=[order[j] for j in some], skin=len(p), piece=piece, differ=differ, face=found["face"] if found["face"] is not None else np.zeros((0, 3)), limbs=limbs), coats, order, found, field


def sheer(field, p, piece, pictures, views, order):
    """How solid the cloth is that hangs, from 0 to 1, or 0 where it hides what is under it. Through thin cloth the edge of a leg shows, fainter than it does before the backdrop."""
    if field.sheet is None: return 0.
    hem = p[piece == 1][:, 2].min(); leg, cloth, held = p[(piece == 0) & (p[:, 2] < field.hip-14)], p[piece == 1], p[(piece == 2) | (piece == 5)]
    def shows(k):
        q, v = pictures[k], views[k]; s = np.exp(v.v[3])
        def filled(some):
            m = np.zeros((q.tall, q.wide), bool); i = np.round(q.on(v(some))).astype(int) if len(some) else np.zeros((0, 2), int); i = i[((i >= 0) & (i < [q.wide, q.tall])).all(1)]; m[i[:, 1], i[:, 0]] = True; r = int(.35*s)+1; return binary_erosion(binary_dilation(m, iterations=r), iterations=r)
        legs, over = filled(leg), filled(cloth); free = ~binary_dilation(filled(held), iterations=int(2*s)); y = np.arange(q.tall)[:, None]; low = q.on(v(np.array([[0, 0, hem-3.]])))[0, 1]
        edge = legs & ~binary_erosion(legs) & free; deep = binary_erosion(over, iterations=int(1.2*s)); step = maximum_filter(np.hypot(*np.gradient(gaussian_filter(q.rgb.mean(2), .12*s)))*s, int(1.6*s) | 1)
        some = [step[m] for m in (edge & deep, edge & (y > low) & (y < low+22*s), deep & free & (distance_transform_edt(~legs) > 3*s))]
        if min(map(len, some)) < 100: return None
        a, b, c = map(np.median, some); return float(np.clip((a-c)/max(b-c, 1e-3), 0, 1)) if b > 1.5*c else None
    some = [a for a in together(shows, [k for k in order if not pictures[k].close and pictures[k].over is None and not pictures[k].tip]) if a is not None]
    return 0. if len(some) < 3 or np.median(some) < .15 else float(np.clip(1-np.quantile(some, .75), .3, .7))


def onward(p, n, piece, W, put, seen_by, inner, most=9., but=()):
    """What no picture shows goes on from what lies beside it, as in a mirror held at its edge: no bare patch, and no line where it begins."""
    for k in np.unique(piece):
        if k in (2, 4, *but): continue
        have = np.flatnonzero((piece == k) & (W.sum(1) > .5)); need = np.flatnonzero((piece == k) & (W.sum(1) <= .5))
        if len(have) < 200 or not len(need): continue
        tree = cKDTree(np.c_[p[have], 1.5*n[have]]); d, i = tree.query(np.c_[p[need], 1.5*n[need]], 24, distance_upper_bound=most, workers=hands()); ok = np.isfinite(d[:, 0]); need, d, i = need[ok], d[ok], i[ok]
        if not len(need): continue
        w = np.where(np.isfinite(d), np.exp(-(d-d[:, :1])/(.15+.12*d[:, :1])), 0); i = np.minimum(i, len(have)-1); w /= w.sum(1, keepdims=True); edge = (p[have][i]*w[..., None]).sum(1); over = 2*edge-p[need]
        d, i = cKDTree(p[have]).query(over, 12, workers=hands()); flat = (n[have][i]*n[need][:, None]).sum(2) > -.2; w = np.exp(-(d/(d[:, :1]+.15))**2)*(flat+1e-3); w /= w.sum(1, keepdims=True); p[need] = (p[have][i]*w[..., None]).sum(1); n[need] = (n[have][i]*w[..., None]).sum(1); n[need] /= np.maximum(np.linalg.norm(n[need], axis=1, keepdims=True), 1e-6); V = (W[have][i]*w[..., None]).sum(1); W[need] = V/np.maximum(V.sum(1, keepdims=True), 1e-6); inner[need] = False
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


def spectacled(eye, marks, views, pictures, tell):
    """The glasses a face wears in its close pictures, or None."""
    some = [k for k in marks if np.exp(views[k].v[3])*eye[0]/3.5 > 14 and abs(turned(side_now(views[k]))) < 95]; return spectacles.fit(eye, views, pictures, some, tell) if some else None


def glazed(field, g, views, pictures):
    """Glasses as a thing of their own in front of the eyes, and the skin behind them painted in where a picture has them."""
    side = lambda k: abs(turned(side_now(views[k]))); parts = spectacles.worn(g, field); tones = spectacles.coloured(g, parts, views, pictures)
    def clean(k):
        q = pictures[k]
        if side(k) > 100 or q.empty: return
        hole, q.glass, q.hook = spectacles.drawn(g, views[k], q, k)
        if hole.any(): q.rgb = fill(q.rgb.astype(float), hole, ~hole).astype("f4")
    together(clean, pictures); P, N, F, C, at = [], [], [], [], 0
    for name, (p, n, f) in parts.items():
        for s in {"arm": (1,), "arm across": (-1,)}.get(name, (1, -1)): P.append(p*[s, 1, 1]); N.append(n*[s, 1, 1]); F.append(f[:, ::s]+at); C.append(tones[name]); at += len(p)
    return *(np.concatenate(a) for a in (P, N, F, C)), g


def rooted(lock, skin, side, path):
    """A lock that begins right below an arm hangs from the hair above it, so it is followed up to there over the arm, along the head and a little forward as hair is combed."""
    a = lock.line; p = path[np.argmin(np.abs(path[:, 1]-a[0, 1]))]; rise = p[2]+2.2-a[0, 2]
    if a[0, 0]*side < 0 or abs(a[0, 0]-p[0]) > 2 or abs(p[1]-a[0, 1]) > .5 or p[2] < path[0, 2]-1 or a[0, 1] > path[np.argmax(path[:, 2]), 1] or not -.6 < p[2]-a[0, 2] < 5 or a[-1, 2] > a[0, 2]-2: return a, lock.r
    up = np.arange(rise, .1, -.25); y = a[0, 1]-1.6*(up/4.5)**1.5; near = skin[(skin[:, 0]*side > 0) & (np.abs(skin[:, 1]-a[0, 1]) < 3) & (skin[:, 2] > a[0, 2]-1) & (skin[:, 2] < p[2]+4)]; x = np.array([(near[(np.abs(near[:, 1]-v) < .35) & (np.abs(near[:, 2]-a[0, 2]-u) < .35), 0]*side).max(initial=a[0, 0]*side-.5) for u, v in zip(up, y)])
    x = gaussian_filter1d(x, 2, mode="nearest")+.06-.6*(1-smooth(0, 1.6, up[0]-up)); a = np.r_[np.c_[x*side, y, a[0, 2]+up], a]; r = np.r_[(.12+.88*smooth(0, .8, np.linspace(0, 1, len(up))))*lock.r[:6].max(), np.maximum(lock.r, lock.r[:6].max()*(1-smooth(0, .3, np.linspace(0, 1, len(lock.r)))))]
    for _ in range(10): a[1:-1] = .5*a[1:-1]+.25*(a[:-2]+a[2:])
    return a, r


def put_on(glasses, leaves, real, f, hair):
    """The arms of the glasses laid on the head as it is now. What gives way to them is changed where it is: the skin, the ears and the locks that hang over them."""
    P, N, F, C, g = glasses; P, N = P.copy(), N.copy(); each = 16*len(g.tall)+34; at = len(P)-2*each; q = real[0].astype(float); ears = [] if leaves is None else [e[0].astype(float) for e in leaves[0]]
    for s in (1, -1):
        path, q, ears = spectacles.rested(g.path[s]*[s, 1, 1], g.tall, g.k, q, ears, s); v, w, _ = spectacles.temple(path*[s, 1, 1], g.tall, .1*g.k); P[at:at+each], N[at:at+each] = v*[s, 1, 1], w*[s, 1, 1]; at += each
        for lock in hair: lock.line, lock.r = rooted(lock, q, s, path); lock.line = spectacles.crossed(lock.line, lock.r, path, g.tall, g.k, s)
    moved = np.abs(q-real[0]).max(1) > .004; some = f[moved[f].any(1)]; turn = np.cross(q[some[:, 1]]-q[some[:, 0]], q[some[:, 2]]-q[some[:, 0]]); n = np.zeros((len(q), 3)); [np.add.at(n, some[:, j], turn) for j in range(3)]; long = np.linalg.norm(n, axis=1); m = moved & (long > 1e-9); real[0][:] = q; real[1][m] = n[m]/long[m, None]
    if leaves is not None: leaves = [(e.astype(old[0].dtype), *old[1:]) for e, old in zip(ears, leaves[0])], *leaves[1:]
    return (P, N, F, C), leaves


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
        k = height/TALL; o = made["out"]; piece = np.concatenate((o["piece"], np.full(len(o["p"])-o["skin"], 3))); last = len(piece)-int(o.get("mane", 0)); piece[last-int(o["rings"][3]):last] = 4; self.whole = bool((o["piece"] == 5).any()); self.string([Limb(l.name, {"on": l.on, "as": l.kind, "goes": l.goes}, l.joints*k, l.radii*k) for l in o["limbs"]], height); self.scale = k
        c = self.coat = Coat(); c.pictures, c.start, c.even, c.rings = made["coats"], o["start"], o["even"], np.array([*o["rings"][:2], round(1e6*k), round(1e3*float(o.get("crisp", 0)))]); c.swing = int(o.get("swing", 0)); p = o["p"]*np.float32(k); s = np.zeros((len(p), 6), "f4"); s[:, :3] = np.clip(o["colour"], 0, .97); s[:, 5] = -8; face = np.zeros(len(p), bool); face[:o["skin"]] = (o["piece"] == 0) & (o["seen"]["own"][:o["skin"], 0, 1] > 0); s[:, 4] = daylit.told(o["p"], o["n"], o["colour"], face, (piece == 3) | (piece == 6))
        self.rest = Figure(p, o["n"], s, o["f"].reshape(-1).astype("u4")); self.rest.alive = 0; [q.setflags(write=False) for q in (self.rest.positions, self.rest.normals, s, self.rest.corners)]
        self.still = np.array([[0, 0, .9*height, 0], [0, 0, .6*height, 0], [0, 0, 0, 1], [0, 0, 0, 1]], "f4"); self.rest.worn = SimpleNamespace(set=c, seen=o["seen"], cut=-1, features=0, still=self.still); self.skins = [dict(f=o["f"])]*2
        self.face = muscles.Face(o["acts"], o["does"], height/170) if o.get("does") else None; self.rest.looks = self.face.table if self.face else None
        self.saved_height = height
        self.by_hand = made.get("by_hand", "bind" not in made or made.get("height") is not None)      # older figures went by the upper arm alone
        if "bind" in made: made = self.resized(made, p)
        self.bind = made["bind"].astype(BIND, copy=False) if "bind" in made else self.tied(p, piece, made["field"], o["f"]); cloth = made.get("cloth")
        if "bind" not in made and (hung := drape.of(self, p, o["n"], o["f"], piece, self.bind, o["colour"])): cloth, self.bind = hung
        self.drape = drape.Drape(cloth, self) if cloth else None; self.some = outer(p, self.bind, self.start[-1]+(self.drape.many if cloth else 0)); self.loose = bool(self.bind["loose"].max(initial=0) > 0)
        if cloth and "form" in cloth: self.rest.worn.cut = self.start[-1]      # first knot of a gown
        flesh = self.bind
        if cloth and "form" in cloth:                                  # the top of a gown goes on into its skirt, so behind her both hang from the hips
            much = drape.behind(self, p)*(smooth(drape.TUCKED, 0, (cloth["knots"][cloth["held"], 2].min()-p[:, 2])/height)*(self.bind["loose"] <= 0))[:, None]
            for j, (b, *_) in enumerate(self.hips): flesh = split(flesh, much[:, j:j+1], [b], self.start[self.order[0]])
        self.flesh = split(flesh, self.untwisted(p)*(self.bind["loose"] <= 0)[:, None], [b for b, *_ in self.hips], self.start[-1]+(self.drape.many if cloth else 0))
        self.lean = None; self.palms = self.facing(p[:o["skin"]], o["piece"]); self.stance = {"turns": self.at_ease(), "straight": True}; size = np.ptp(p[:o["skin"]], axis=0); self.pictures = []
        hands = photo_hands.fingers(self.limbs, self.palms)
        if hands: self.stance["photo_hands"] = hands
        rig = o.get("does") or {}
        curves = rig.get("finger_keys")
        self.flexion = photo_hands.prepare(self, curves, self.face.rows, rig.get("arm_rest")) if hands and curves else ()
        self.ulnas = [i for i, limb in enumerate(self.limbs) if limb.kind == "ulna" and limb.on in hands]
        self.risen = {l.name: np.array([-.35*(np.sign(l.joints[1][0]-l.joints[0][0]) or 1), 0, 1.]) for l in self.limbs if "arm" in l.name and l.kind not in ("finger", "ulna")}
        self.rest.join = made["join"] if "join" in made else self.joined(p, o["n"], piece, o["colour"], made["bare"]) if self.whole else None
        if "bind" not in made: self.unstretched(o, s, bool(made["field"].sleeves))
        self.report = dict(notes=[] if "head" in self.named else ["No joints of a person were found in these pictures, so it moves as one piece."], outline=1., width_m=round(float(size[0]), 3), depth_m=round(float(size[1]), 3), joints={l.name: len(l.joints) for l in self.limbs}, triangles=len(o["f"]))

    def old_height(self, made, p):
        """In older files the middle kept for cloth is the point itself. Elsewhere it is the weighted middle of the limbs, except where a face or hair was fitted later."""
        n = made["out"]["skin"]; sample = slice(0, n, max(1, n//8192)); b, now = made["bind"][sample], p[sample]
        cloth = b["bone"][:, 0] >= self.start[-1]
        if cloth.any(): b, now = b[cloth], now[cloth]
        else:
            A, B = (np.concatenate([l.joints[q] if len(l.joints) > 1 else l.joints for l in self.limbs]) for q in (slice(-1), slice(1, None)))
            a, v = A[b["bone"]], (B-A)[b["bone"]]; u = np.clip(((now[:, None]-a)*v).sum(2)/np.maximum((v*v).sum(2), 1e-9), 0, 1)
            now = np.einsum("ij,ijk->ik", b["weight"]/65535., a+u[..., None]*v)
        size = (now*now).sum(1); old = (b["middle"]*now).sum(1); ok = (size > 1e-9) & (old > 0)
        ratio = float(np.median(old[ok]/size[ok])) if ok.any() else 1.
        return self.height if abs(ratio-1) < 1e-4 else self.height*ratio

    def resized(self, made, p):
        """What was kept in metres at the old height, in metres at this one."""
        self.saved_height = made.get("height") or self.old_height(made, p)
        if d := made.get("cloth"): made = dict(made, cloth=drape.soft(d, self.height/self.saved_height))
        if self.saved_height == self.height: return made
        made = dict(made, height=self.height, bind=made["bind"].copy()); k = np.float32(self.height/self.saved_height); made["bind"]["middle"] *= k; made["bind"]["fall"] *= k
        if "join" in made: walls, tags = made["join"]; q = np.frombuffer(walls, "f4").copy(); many = np.frombuffer(walls, np.int32, 1, 128)[0]; q[[0, 1, 2, 4, 5, 6]] *= k; q[[3, 7]] /= k; q[8:16] *= k; q[40:40+4*many**3] *= k; made["join"] = q.tobytes(), tags      # laid out as `joined` does
        return made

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
        mid = self.limbs[0].joints[-1][0]; many = int(2*reach/step)+1; low, joint, lift, way, grids, tones, ends, tags, hid = [], [], [], [], [], [], [], np.zeros(len(p), "u1"), np.zeros(len(p)); tags[piece == 0] = 1; rng = np.random.default_rng(0)
        spots = lambda lo, count: lo+2*reach/(count-1)*np.stack(np.meshgrid(*[np.arange(count)]*3, indexing="ij"), -1).reshape(-1, 3); step = 2*reach/(many-1)
        for a, l in enumerate(arms):
            at = l.joints[0]/k; tags[(piece == 5) & ((p[:, 0]-mid)*(np.sign(l.joints[1][0]-l.joints[0][0]) or 1) > 0)] = a+2; x = spots(at-reach, many); ends += [(x, np.flatnonzero((tags == tag) & (np.abs(p/k-at) < reach+6).all(1)), deep) for tag, deep in ((a+2, 10.), (1, 99.))]
        def edge(q):
            x_, m, deep = q; v, w = p[m]/k, n[m]; tree = cKDTree(v)
            def out(b): x = x_[b]; d, i = tree.query(x, 8); g = 1/(d+.1)**2; g /= g.sum(1, keepdims=True); s = (((x[:, None]-v[i])*w[i]).sum(2)*g).sum(1); return np.where(d[:, 0] > deep, 1., np.sign(s))*np.where(d[:, 0] < 1, np.abs(s), d[:, 0])
            return gaussian_filter(np.concatenate(together(out, batches(many**3, 6000))).reshape((many,)*3), .7).astype("f4")
        walls = together(edge, ends)
        for a, l in enumerate(arms):
            at = l.joints[0]/k; lo = at-reach; near, pair = [e[1] for e in ends[2*a:2*a+2]], walls[2*a:2*a+2]
            sewn, kinds = self.sewn(colour, np.concatenate(near)[np.linalg.norm(p[np.concatenate(near)]/k-at, axis=1) < 17])
            for m, other in zip(near, pair[::-1]):
                far = map_coordinates(other, ((p[m]/k-lo)/step).T, order=1, mode="nearest"); odd = np.zeros(len(m), bool)
                if sewn and other is pair[1]: c = colour[m]; much = c.sum(1); kind = cKDTree(kinds).query(c/np.maximum(much, 1e-4)[:, None])[1]; few_ = np.bincount(kind, minlength=2).argmin(); odd = ((kind == few_) & ((kind == few_).mean() < .3)) | (much < .4*np.median(much))      # the edge of a shirt on the end of a bare arm is none of the arm's own
                seen = m[(far > 2.5) & ~odd]; seen = seen if len(seen) > 100 else m; seen = seen[rng.permutation(len(seen))[:20000]]; d, i = cKDTree(p[seen]/k).query(spots(lo, few), 80, workers=hands()); g = np.exp(-((d-d[:, :1])/3.)**2); g /= g.sum(1, keepdims=True); paint = colour[seen][i]; g = g*(1+0*d if not sewn else np.exp(-(np.linalg.norm(paint-np.median(paint[:, :7], 1)[:, None], axis=2)/(.25*paint.mean((1, 2))[:, None]+1e-4))**2)); g /= g.sum(1, keepdims=True); light = np.log(np.maximum(colour[seen].sum(1), 1e-3)); light -= light[cKDTree(p[seen]/k).query(p[seen]/k, 40, workers=hands())[1]].mean(1); tones.append(np.c_[(paint*g[..., None]).sum(1), np.minimum(3*np.sqrt((light[i]**2*g).sum(1)), .5)])
                ahead = map_coordinates(other, (((p[m]+2*k*n[m])/k-lo)/step).T, order=1, mode="nearest"); shut = 1-smooth(-.5, .5, ahead-far) if sewn else np.ones(len(m)); hid[m[odd]] = np.where(shut[odd] < .5, .6, 1)      # in the open it goes only as the arm goes up
                if other is pair[1] or not bare: hid[m] = np.maximum(hid[m], (1-smooth(.3, 2.5, far))*np.where(far > -.7, shut, 1))      # what looks away from the other one is out in the open, and pictures show it
                if sewn:      # under the arm one patch with one edge, and beside it the shade an arm had only as it hung
                    tree = cKDTree(p[m[::3]]/k); full = smooth(.35, .65, hid[m[::3]][tree.query(p[m]/k, 40, workers=hands())[1]].mean(1)); hid[m] = np.where(p[m, 2]/k < at[2]-1, full, hid[m]) if other is not pair[1] else np.maximum(full, .75*(1-smooth(.3, 2.5, far)))
            grids += [g.ravel()*np.float32(k) for g in pair]; low.append([*(lo*k), 1/(step*k)]); joint.append([*l.joints[0], 14*k]); lift.append([*self.risen[l.name], 1.]); way.append([*((l.joints[1]-l.joints[0])/np.linalg.norm(l.joints[1]-l.joints[0])), sewn])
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
            if "arm" not in l.name or l.kind in ("finger", "ulna"): continue
            j = l.joints; s = np.sign(j[-1][0]-self.limbs[0].joints[-1][0]) or 1; d = (j[1]-j[0])/np.linalg.norm(j[1]-j[0]); wide = np.degrees(np.arctan2(s*d[0], -d[2]))
            if self.by_hand: q = j[2]-j[0]; wide = max(wide, np.degrees(np.arctan2(s*q[0], -q[2])))
            if wide < 25: continue
            to = np.array([s*np.sin(np.radians(13)), d[1]*.5, -np.cos(np.radians(13))]); to /= np.linalg.norm(to); axis = np.cross(d, to); out[l.name] = Rotation.from_rotvec(axis/max(np.linalg.norm(axis), 1e-9)*np.arccos(np.clip(d @ to, -1, 1))).as_matrix()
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
        p, n, f, b = self.rest.positions, o["skin"], o["f"], self.bind; f = f[((f < n) & (b["bone"].max(1) < self.start[-1])[f]).all(1)]; e = np.unique(np.sort(np.concatenate((f[:, :2], f[:, 1:], f[:, ::2])), 1), axis=0); w = b["weight"]/65535.; far = 0
        bone = np.minimum(b["bone"], self.start[-1]-1)      # cloth hangs from knots of its own, which no arm pulls, and is not asked
        for move, t in (("cheer", 2.), ("wave", 1.5)):
            R, T = self.standing(t, [{"move": move, "from": 0, "to": 4}], None, 0., None); q = sum(w[:, i, None]*(np.einsum("nij,nj->ni", R[bone[:, i]], p)+T[bone[:, i]]) for i in range(4)); far = np.maximum(far, np.linalg.norm(q[e[:, 0]]-q[e[:, 1]], axis=1)/(np.linalg.norm(p[e[:, 0]]-p[e[:, 1]], axis=1)+2e-4*self.height))
        share = np.max([(w*(b["bone"] == a)).sum(1) for a in arms], 0); trunk = (w*(b["bone"] < self.start[1])).sum(1); both = (share > .03) & (trunk > .03); hot = e[(far > 1.7) & both[e].any(1)]
        if len(hot) < 50: return
        near = cKDTree(p[hot].mean(1)).query(p[:n], 4, workers=hands())[0][:, 3]/self.height; much = 1-smooth(.004, .016, near); about = np.flatnonzero((near > .012) & (near < .05)); at = np.flatnonzero(much > .02); much = much[at]; c = o["colour"]; d, j = cKDTree(p[about]).query(p[at], 400, workers=hands()); g = 1/(d+.01*self.height)**2; plain = np.median(c[about[j]], 1)*.5+(c[about[j]]*g[..., None]).sum(1)/g.sum(1, keepdims=True)*.5
        plain = c[at]+(plain-c[at])*smooth(0, .3, much)[:, None]; c[at] = plain; see, spot = o["seen"]["see"], o["seen"]["at"]; grade = np.zeros(n, np.uint8); grade[at] = np.round(much*15)      # kept in the last bits of what four pictures say of a point
        for k in range(4): see[:n, k] = see[:n, k] & 254 | grade >> k & 1
        spot[:n, 0, 0] = spot[:n, 0, 0] & 65534 | (p[:n, 0] > self.limbs[0].joints[-1][0]); s.setflags(write=True); s[at, :3] = np.clip(plain, 0, .97); s.setflags(write=False)

    def eased(self, p, W, f, which, reach=.04, rounds=400):
        """Where skin that goes with an arm meets skin that does not, share the pull over a hand's breadth, or a raised arm tears the armpit."""
        _, one = np.unique(np.round(p/(1e-5*self.height)).astype(np.int64), axis=0, return_inverse=True); one = one.ravel(); f = f[which[f].all(1)]; e = one[np.concatenate((f[:, :2], f[:, 1:], f[:, ::2]))]; first = np.full(one.max()+1, -1); first[one[::-1]] = np.arange(len(p))[::-1]
        V = W[first]; q = p[first]; e = np.unique(np.sort(e[e[:, 0] != e[:, 1]], 1), axis=0); torn = np.abs(V[e[:, 0]]-V[e[:, 1]]).max(1) > .12
        if not torn.any(): return W
        far = cKDTree(q[e[torn]].mean(1)).query(q, distance_upper_bound=2*reach*self.height, workers=hands())[0]/self.height; at = np.flatnonzero(far < 1.6*reach); new = np.full(len(q), -1); new[at] = np.arange(len(at)); e = new[e]; e = e[(e >= 0).all(1)]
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
            top = b.weights(p[m]); top[:, [q for n in ("left_arm", "right_arm") if n in self.named for q in range(self.start[self.named[n]], self.start[self.named[n]+1])]] = 0; W[m] = top/np.maximum(top.sum(1, keepdims=True), 1e-3)      # the hips hold it, and what hangs of it is cloth by itself, in drape.py
        m = piece == 6
        if m.any(): z = p[m][:, 2]; W[m] = np.eye(W.shape[1], dtype=W.dtype)[self.start[self.named.get("head", 0)]]; fall[m] = z.max()-z; loose[m] = .85*smooth(0, .5, fall[m]/max(np.ptp(z), 1e-6))      # hair that hangs goes with the head and swings
        m = piece == 3
        if m.any():                                                    # a whole lock goes with its root, whatever its end hangs over
            d, j = cKDTree(p[~m]).query(p[m], 6, workers=hands()); w = 1/(d+.004*self.height)**2; w /= w.sum(1, keepdims=True); own = np.flatnonzero(~m)[j]; at = np.cumsum(m)-1; e = at[f[m[f].all(1)]]; lock = connected_components(csr_matrix((np.ones(2*len(e), "f4"), (e[:, :2].ravel("F"), e[:, 1:].ravel("F"))), (len(d), len(d))), False)[1]
            near = np.argsort(d[:, 0], kind="stable"); first = np.unique(lock[near], return_index=True)[1]; root = near[first][lock]; W[m] = (W[own[root]]*w[root][..., None]).sum(1); q = p[m]; far = np.linalg.norm(q-q[root], axis=1); fall[m] = np.maximum(q[root, 2]-q[:, 2], .3*far); apart_[m] = (lock*.618) % 1; loose[m] = np.minimum((loose[own[root]]*w[root]).sum(1)+.75*smooth(0, .05, far/self.height)*smooth(.001, .01, d[:, 0]/self.height), .9)
        for i in np.unique(piece[piece >= kit.FIRST]): t = field.kit.things[i-kit.FIRST]; o = np.flatnonzero(piece == 0); W[piece == i] = W[o[cKDTree(p[o]/k).query(t.at-t.deep*t.turn[:, 2], 400)[1]]].mean(0)      # a pouch stays as stiff as it is, and goes with what it hangs on
        if (piece == 4).any(): W[piece == 4] = np.eye(W.shape[1], dtype=W.dtype)[self.start[self.named.get("head", 0)]]      # glasses
        return b.bind(p, W, loose=loose, fall=fall, own=apart_)

    def mesh(self, pose=None, t=0., life=0., lit=False, do=(), coarse=False, heading=None, wind=None, carry=None, face=None, hangs=True):
        """The figure at time t: awake, doing its moves, its joints turned by `pose`. `face` says what its face does. It carries the light of its pictures, or with `lit` stands in that of the scene.
        A look that only wants its joints or the camera needs nothing that hangs, and says `hangs=False`."""
        if face and not self.face: raise Problem("face", "This figure has no mouth and no muscles in its face. A picture of the face from the front gives it both: put one in its folder and bring it in again")
        moving = do or life or carry or wind is not None or isinstance(pose, (list, tuple))
        if self.loose and moving and hangs: late, air, R, T = self.trailing(t, do, pose, life, heading, wind, carry)
        else: (R, T), late, air = self.standing(t, do, pose, life, heading), None, None
        broad = {}; acts, turns = self.face(face, t, self.limbs, lambda l: (lambda i: R[self.start[self.up[i]]+self.grown[i]].T @ R[self.start[i]])(self.named[l.name])) if face else ((), {})
        if turns: R, T = self.faced(R, T, turns)
        for l in self.limbs if self.face else ():                      # a lid that shuts is round, however it came to shut
            if l.name in self.face.lids: i = self.named[l.name]; q = R[self.start[self.up[i]]+self.grown[i]].T @ R[self.start[i]]; shut = np.degrees(np.arctan2(q[2, 1], q[1, 1]))/l.goes; a, n, b, m = self.face.lids[l.name]; acts = [*acts, (a, n, float(min(shut, 1))), *([(b, m, float(smooth(.5, .88, shut)))] if m and shut > .5 else [])] if shut > .002 else acts      # its lashes come out of the eye once it is nearly shut
        for i in self.ulnas: photo_hands.forearm(self, i, R, T)
        if self.flexion: acts = [*acts, *photo_hands.flexion(self.flexion, R)]
        if self.rest.join is not None:                                 # an arm that goes up takes its shoulder with it
            T = np.array(T); C = R[self.start[self.order[0]+1]-1]
            for l in self.limbs:
                if l.name not in self.risen: continue
                i = self.named[l.name]; s = slice(self.start[i], self.start[i+1]); a = l.joints[1]-l.joints[0]; d = C.T @ R[s.start] @ a; high, was = (np.degrees(np.arccos(np.clip(-v[2]/np.linalg.norm(v), -1, 1))) for v in (d, a))
                out = 1-(d[1]**2+min(d[0]*np.sign(a[0]), 0)**2)/(d @ d); rise = .017*self.height*smooth(45., 150., high)*(.4+.6*out); T[s] += C @ self.risen[l.name]*rise; up_ = smooth(4., 60., high-was)*out; broad[s.start] = .048*self.height*up_, rise, up_
            # Correcting the upper arm after forward kinematics also moves its children.
            for i, child in enumerate(self.limbs):
                if child.kind in ("finger", "ulna") and child.on in self.risen:
                    parent = self.start[self.up[i]]
                    T[self.start[i]:self.start[i+1]] += C @ self.risen[child.on]*broad[parent][1]
        trunk = self.order[0]; swell = np.zeros(len(R)); swell[self.start[trunk]:self.start[trunk+1]] = .003*self.height*life*(.5+.5*np.sin(1.9*t))/max(np.median(self.limbs[trunk].wide), 1e-6)
        B = self.told(t, R, T, late, swell, air, life)
        for b, v in broad.items(): B[b, 13, 1:] = v
        if self.drape and not hangs: B = np.concatenate((B, np.repeat(B[self.start[trunk]][None], self.drape.many, 0)))
        elif self.drape: B = np.concatenate((B, self.drape.told(self.drape.at(t, do, pose, life, heading, wind, carry) if moving or pose else self.drape.lies(R, T))))
        B = np.concatenate((B, told(*(a[len(R):] for a in self.loosened(R, T))))); B[len(B)-len(self.hips):, 13, 0] = swell[[b for b, *_ in self.hips]]
        out = Bent(self.rest, self.flesh, B, self.some if hangs else self.some[::16]); out.kept = len(B); out.amounts = acts; out.lean = self.lean and (self.lean, R, T); out.joints = self.places(R, T); bones = (self.start[self.named["head"]] if "head" in self.named else 0, self.start[trunk+1]-1); turns = np.array(self.still)
        for i, b in enumerate(bones): turns[i, :3] = R[b] @ self.still[i, :3]+T[b]; turns[2+i] = Rotation.from_matrix(R[b]).as_quat()
        up = [0., 0.]
        for l in self.limbs:                                           # how far each arm is raised off the body
            if "arm" in l.name: d = R[self.start[trunk]].T @ R[self.start[self.named[l.name]]] @ (l.joints[1]-l.joints[0]); up[int(l.joints[0][0] > self.limbs[0].joints[-1][0])] = smooth(30., 65., np.degrees(np.arccos(np.clip(-d[2]/np.linalg.norm(d), -1, 1))))
        turns[1, 3] = np.round(up[0]*100)+.99*up[1]
        still = np.ones(len(R), bool)
        for l in self.limbs:
            if l.name in self.stance["turns"] or l.kind in ("eye", "lid", "finger", "ulna"): i = self.named[l.name]; still[self.start[i]:self.start[i+1]] = False      # arms that hang since they were taken: what they hid is left out for good
        swing = max((R[still].transpose(0, 2, 1) @ R[bones[1]]).trace(axis1=1, axis2=2).min(), -1); turns[0, 3] = smooth(.05, .2, np.arccos(np.clip((swing-1)/2, -1, 1))); out.turned = turns; out.lit = lit; return out
