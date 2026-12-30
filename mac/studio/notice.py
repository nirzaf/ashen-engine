"""What a person would notice about a shot, told before it is drawn: a face behind a pillar, a head cut off by the
frame, a hero the size of a speck, a camera inside a wall, feet that hang in the air.

Every object is laid on its own small picture of distances, with numpy alone, so it is the same on every system.
Comparing the pictures tells how much of each object is seen and what stands in front of it. A thing is only said
when it lasts and when it is about what the shot is about. Glass, smoke, dust and water hide nothing."""
from collections import Counter
from contextlib import suppress
from functools import cached_property, reduce
import re
from weakref import WeakKeyDictionary

import numpy as np

from . import ways
from .crew import each
from .focus import spot
from .lens import Looks
from .marks import behind
from .reel import Reader
from .scene import crate
from .watch import clock, finding, runs
from .within import boxes, spots, stuck, walled

DOTS = 32000                                      # in one picture of distances
MANY = 200000                                     # triangles of one object, above which a sample of its points will do
SOME = 8000
EVERY, LEAST, MOST = .25, 8, 48                   # seconds between looks, and how many looks
AIR = ("sparks", "spray", "pool", "dust", "smoke")
_sampled = WeakKeyDictionary()


# ---- where things are ---------------------------------------------------------------------------
def sampled(rest):
    """Some points of a fine mesh, and how far apart they lie."""
    if rest not in _sampled:
        from scipy.spatial import cKDTree
        p = rest.positions
        some = np.sort(np.random.default_rng(4).choice(len(p), min(SOME, len(p)), replace=False))
        near = cKDTree(p[some]).query(p[some], min(5, len(some)))[0][:, -1]
        _sampled[rest] = some, float(np.percentile(near, 75))*1.8
    return _sampled[rest]


def points(mesh):
    """Points of a mesh as the GPU will draw them, with the corners of its triangles, or how far apart the points lie."""
    if hasattr(mesh, "seen"):
        mesh = mesh.seen(.005)                                        # a sculpture is laid out as finely as this small picture could show it
    rest = getattr(mesh, "rest", None)
    if rest is None:
        corners = getattr(mesh, "corners", None)
        if len(mesh.positions if corners is None else corners) <= 3*MANY:
            return mesh.positions, np.arange(len(mesh.positions)) if corners is None else corners, 0
        some, gap = sampled(mesh)
        return mesh.positions[some], None, gap
    some, gap = sampled(rest)
    if hasattr(mesh, "bind"):
        from .bones import bent
        return bent(rest.positions[some], mesh.bind[some], mesh.bones), None, gap
    from .model import bent
    p = rest.positions[some]
    if mesh.amounts:
        whole = rest.positions.copy()
        for first, count, much in mesh.amounts:
            row = mesh.shapes[first:first+count]
            whole[row["at"]] += much*row["p"]
        p = whole[some]
    return p if mesh.bones is None else bent(p, mesh.skin[some], mesh.bones), None, gap


class Lens:
    """The camera of one moment and its small picture."""

    def __init__(self, camera, aspect):
        self.h = round((DOTS/aspect)**.5)
        self.w, self.camera = round(self.h*aspect), camera
        self.eye, self.target = np.asarray(camera.eye, float), np.asarray(camera.target, float)
        m = camera.matrix(aspect)
        self.view = np.stack(((m[0]*.5+m[3]*.5)*self.w, (m[3]*.5-m[1]*.5)*self.h, m[3]))     # dots times distance, distance
        self.near, self.far = max(camera.near, 1e-4), camera.far
        self.dots = self.h/(2*np.tan(np.radians(camera.fov)/2))      # the size of a metre at a metre
        self.away = float(np.linalg.norm(self.target-self.eye))

    def onto(self, p):
        """Across and down times the distance, and the distance."""
        return np.asarray(p) @ self.view[:, :3].T+self.view[:, 3]

    def see(self, p):
        """Across, down and how far away. What is behind the lens has no place."""
        return self.over(self.onto(p))

    def over(self, q):
        far = np.where((q[..., 2] > self.near) & (q[..., 2] <= self.far), q[..., 2], np.nan)
        return q[..., 0]/far, q[..., 1]/far, far


def fill(flat, lens, q, corners):
    """Lay triangles on a picture of distances. The points come as across, down and distance before the division."""
    w, h, near, far = lens.w, lens.h, lens.near, lens.far
    ahead = q[:, 2] > near
    x, y = (np.where(ahead, q[:, k], np.nan)/q[:, 2] for k in range(2))
    if not ahead.any() or ahead.all() and (x.max() < .5 or x.min() > w-.5 or y.max() < .5 or y.min() > h-.5):
        return                                        # all of it is beside the frame
    corners = np.asarray(corners).reshape(-1, 3).T
    x, y = ([v[k] for k in corners] for v in (x, y))
    if not ahead.all():                               # what reaches behind the lens is cut off at it
        ahead = ahead[corners]
        cut = np.flatnonzero(ahead.any(0) & ~ahead.all(0))
        a = q[corners[:, cut].T]
        b = a[:, [1, 2, 0]]
        with np.errstate(divide="ignore", invalid="ignore"):
            u = (near-a[:, :, 2:])/(b[:, :, 2:]-a[:, :, 2:])
            ends = np.where((u > 0) & (u < 1), a+u*(b-a), np.nan)
        for k, v in enumerate((x, y)):
            for i in range(3):
                v.append(np.full(len(corners[0]), np.nan))
                v[-1][cut] = ends[:, i, k]/near
    x0, y0 = (np.clip(np.ceil(reduce(np.fmin, v)-.5), 0, m) for v, m in ((x, w), (y, h)))
    x1, y1 = (np.clip(np.floor(reduce(np.fmax, v)-.5), -1, m-1) for v, m in ((x, w), (y, h)))
    keep = np.flatnonzero((x1 >= x0) & (y1 >= y0))          # most triangles of a figure miss every dot
    if not len(keep):
        return
    a, b, c = (q[k[keep]] for k in corners)
    bc = np.cross(b, c)
    size = np.einsum("ij,ij->i", a, bc)
    some = np.abs(size) > 1e-12
    keep, a, b, c, size = keep[some], a[some], b[some], c[some], size[some, None]
    # Shares of the three corners over distance, as straight lines across the picture.
    way = np.stack((bc[some]/size, np.cross(c, a)/size, np.cross(a, b)/size), 1)
    x0, y0, x1, y1 = (q[keep].astype(int) for q in (x0, y0, x1, y1))
    wide = x1-x0+1
    count = wide*(y1-y0+1)
    large = count > 600
    for i in np.flatnonzero(large):
        u, v = np.arange(x0[i], x1[i]+1)+.5, (np.arange(y0[i], y1[i]+1)+.5)[:, None]
        p, q, r = (m[0]*u+(m[1]*v+m[2]) for m in way[i])
        total = p+q+r
        spot = flat.reshape(h, w)[y0[i]:y1[i]+1, x0[i]:x1[i]+1]
        inside = (p >= 0) & (q >= 0) & (r >= 0) & (total*near <= 1) & (total*far >= 1) & (total > 1/spot)
        spot[inside] = 1/total[inside]
    way, x0, y0, wide, count = (q[~large] for q in (way, x0, y0, wide, count))
    # Split by the number of candidate dots, since adjacent triangles can have
    # very different areas. Each remaining triangle covers at most 600 dots.
    ends = np.cumsum(count)
    offsets = ends-count
    start = offset = 0
    while start < len(count):
        stop = ends.searchsorted(offset+2_000_000, side="right")
        which = np.repeat(np.arange(start, stop), count[start:stop])
        k = np.arange(offset, ends[stop-1])
        k -= offsets[which]
        start, offset = stop, ends[stop-1]
        v, u = np.divmod(k, wide[which])
        u, v = u+x0[which], v+y0[which]
        p, q, r = (way[:, i, 0][which]*(u+.5)+way[:, i, 1][which]*(v+.5)+way[:, i, 2][which] for i in range(3))
        total = p+q+r
        inside = (p >= 0) & (q >= 0) & (r >= 0) & (total*far >= 1) & (total*near <= 1)
        np.minimum.at(flat, v[inside]*w+u[inside], 1/total[inside])


def dab(flat, lens, q, gap):
    """Lay points on it, each as wide as the room between them."""
    x, y, far = lens.over(q)
    ok = np.isfinite(far)
    x, y, far = x[ok], y[ok], far[ok]
    half = np.minimum(np.round((gap*lens.dots/far-1)/2), 9).clip(0).astype(int)
    for r in np.unique(half):
        own = half == r
        u, v = np.floor(x[own]).astype(int), np.floor(y[own]).astype(int)
        shown = (u >= -r) & (v >= -r) & (u < lens.w+r) & (v < lens.h+r)
        u, v, d = u[shown], v[shown], far[own][shown]
        for i in range(-r, r+1):
            for j in range(-r, r+1):
                in_it = (u+i >= 0) & (u+i < lens.w) & (v+j >= 0) & (v+j < lens.h)
                np.minimum.at(flat, ((v+j)*lens.w+u+i)[in_it], d[in_it])


def ends(p):
    """The least and the most of each column."""
    return np.array([v.min() for v in p.T]), np.array([v.max() for v in p.T])


def spread(place, p):
    """The points of a mesh in each of its copies."""
    out = np.empty((len(place), len(p), 3), np.result_type(place, p))
    for i in range(3):
        out[:, :, i] = place[:, i, 0, None]*p[:, 0]+place[:, i, 1, None]*p[:, 1]+place[:, i, 2, None]*p[:, 2]+place[:, i, 3, None]
    return out.reshape(-1, 3)


class Thing:
    """All that goes by one name at one moment."""

    def __init__(self, name):
        self.name, self.parts, self.shape, self.clear, self.water = name, [], None, True, False
        self.ones = []                                    # its instances, and whether one looks through each
        self.crowds = []                                  # all copies of a part, also those that are not laid
        self.panes = set()                                # which of its parts one looks through, as the windows of a car
        self.plans = {}                                   # where the triangles of a part lie on the ground, once somebody stands near
        self.called = name
        self.joints, self.frames, self.one = {}, None, None

    def add(self, one, lens, clear):
        """Take in an instance. `clear` says that it hides nothing."""
        if getattr(one, "joints", None) and not self.joints:
            self.joints, self.frames, self.one = one.joints, getattr(one, "frames", None), one
        self.clear &= clear
        self.ones.append((one, clear))
        if clear:
            self.panes.add(len(self.parts))
        self.water |= getattr(one.material, "reflection", 0) > .5
        p, corners, gap = points(one.mesh)
        if not hasattr(one, "records"):
            self.parts.append((p @ one.transform.T+one.position, corners, gap))
            return
        # Of thousands of copies the largest in the picture stand for all.
        place = one.records[:, :12].reshape(-1, 3, 4)
        self.crowds.append((len(self.parts), place, one.reach, p, corners, gap))
        x, y, far = lens.see(place[:, :, 3])
        with np.errstate(invalid="ignore"):
            size = one.reach*lens.dots/far
            shown = (x > -size) & (y > -size) & (x < lens.w+size) & (y < lens.h+size)
        # The middle of one that reaches round the lens may have no place in the picture. Those come first.
        away = np.maximum(np.linalg.norm(place[:, :, 3]-lens.eye, axis=1), 1e-6)
        size, shown = np.where(away < one.reach, 1e9*one.reach/away, size), shown | (away < one.reach)
        near = np.flatnonzero(shown)
        near = near[np.argsort(-size[near], kind="stable")]
        if corners is None:
            near = near[:40]
            step = max(1, len(p)*len(near)//(5*SOME))
            p, gap = p[::step], gap*step**.5*float(np.cbrt(np.abs(np.linalg.det(place[near, :, :3])).max(initial=0)))
        else:
            near = near[:max(1, 3*MANY//(2*len(corners)))]
            corners = (np.asarray(corners)[None]+len(p)*np.arange(len(near))[:, None]).ravel()
        if len(near):
            self.parts.append((spread(place[near], p), corners, gap))

    def under(self, p):
        """Its parts that may lie over or under a point, with every copy that does."""
        if (self.low[:2] <= p[:2]).all() and (p[:2] <= self.high[:2]).all():
            crowds = {k for k, *_ in self.crowds}
            for k, (q, corners, gap) in enumerate(self.parts):
                if k in crowds: continue
                if corners is not None and k not in self.plans: self.plans[k] = plan(q, corners)
                yield q, corners, gap, self.plans.get(k)
        for _, place, reach, q, corners, gap in self.crowds:
            own = place[(np.abs(place[:, :2, 3]-p[:2]) < reach[:, None]).all(1)]
            box = spread(own, crate(q.min(0), q.max(0))).reshape(-1, 8, 3)[:, :, :2]
            own = own[((box.min(1) <= p[:2]) & (p[:2] <= box.max(1))).all(1)]
            if len(own):
                corners = None if corners is None else (np.asarray(corners)[None]+len(q)*np.arange(len(own))[:, None]).ravel()
                q = spread(own, q)
                yield q, corners, gap*float(np.cbrt(np.abs(np.linalg.det(own[:, :, :3])).max())), None if corners is None else plan(q, corners)

    def lay(self, lens):
        self.flat = np.full(lens.w*lens.h, np.inf)
        reach, box = [], []
        for k, (p, corners, gap) in enumerate(self.parts):
            q = lens.onto(p)
            reach += ends(p)
            box.append(ends(np.stack(lens.over(q), 1)))
            if k not in self.panes or self.clear:
                dab(self.flat, lens, q, gap) if corners is None else fill(self.flat, lens, q, corners)
        self.low, self.high = np.min(reach, 0) if reach else np.zeros(3), np.max(reach, 0) if reach else np.zeros(3)
        self.dots = np.flatnonzero(np.isfinite(self.flat))
        # Its box in the picture, also where it leaves it. A point without a place leaves it without one.
        low, high = np.min([b[0] for b in box], 0) if box else np.full(3, np.nan), np.max([b[1] for b in box], 0) if box else 0
        self.box = (low[0], low[1], high[0], high[1]) if np.isfinite(low).all() else None

    @property
    def size(self):
        return float((self.high-self.low).max())

    def head(self):
        """The middle and the radius of a head, or nothing."""
        if (at := spot(self.joints)) is None:
            return None
        if self.frames:
            return at, .58*float(np.linalg.norm(at-self.joints["chest"]))
        tall = self.high[2]-self.low[2]
        name = next(k for k, v in self.joints.items() if np.array_equal(v, at))
        rest = [v for k, v in self.joints.items() if k != name and (re.fullmatch(re.escape(name)+r"\.\d+", k) or k.lower().startswith(name.lower()) and re.search("top|end|nub", k[len(name):].lower()))]
        end = max(rest, key=lambda v: np.linalg.norm(v-at), default=at+[0, 0, .07*tall])
        return (at+end)/2, float(np.clip(.6*np.linalg.norm(end-at), .06*tall, .2*tall))

    def away(self, lens):
        """Whether a person has turned the face from the lens."""
        if not self.frames:
            return False
        return float(-self.frames["head"][:, 1] @ (lens.eye-self.joints["head"])) < 0


def inside(p, thing):
    """Whether a point is within something solid, by how much of the view around it the triangles take."""
    total = 0.
    for q, corners, _ in thing.parts:
        if corners is None:
            return False
        triangles = (q[corners]-p).reshape(-1, 3, 3)
        a, b, c = (triangles[:, k] for k in range(3))
        x, y, z = (np.linalg.norm(v, axis=1) for v in (a, b, c))
        total += 2*np.arctan2(np.einsum("ij,ij->i", a, np.cross(b, c)), x*y*z+(a*b).sum(1)*z+(b*c).sum(1)*x+(c*a).sum(1)*y).sum()
    return abs(total) > 2*np.pi


def plan(q, corners):
    """From where to where each triangle lies on the ground: its least x and y, and its greatest."""
    a, b, c = (q[np.asarray(corners)[k::3], :2] for k in range(3))
    return *np.minimum(np.minimum(a, b), c).T, *np.maximum(np.maximum(a, b), c).T


def levels(p, things):
    """The heights of the tops of each thing over and under a point, or None if nobody can say."""
    out = {}
    for t in things:
        if t.clear:
            continue
        for q, corners, gap, ground in t.under(p):
            if corners is None:
                if (np.abs(q[:, :2]-p[:2]).max(1) < 2*gap).any():
                    return None
                continue
            x, y, right, back = ground
            near = np.flatnonzero((x <= p[0]) & (right >= p[0]) & (y <= p[1]) & (back >= p[1]))
            tri = q[np.asarray(corners).reshape(-1, 3)[near]]
            xy = tri[:, :, :2]-p[:2]
            cross = lambda i, j: xy[:, i, 0]*xy[:, j, 1]-xy[:, i, 1]*xy[:, j, 0]
            share = np.stack((cross(1, 2), cross(2, 0), cross(0, 1)), 1)
            whole = share.sum(1)
            hit = (np.abs(whole) > 1e-14) & ((share >= 0).all(1) | (share <= 0).all(1))
            if hit.any():
                z = (share[hit]*tri[hit, :, 2]).sum(1)/whole[hit]
                out.setdefault(t.name, []).extend(np.unique(z.round(5)).tolist())
    return {name: sorted(z)[::-2] for name, z in out.items()}      # what is solid has an underside to every top


def beneath(p, lands):
    """The land a point lies under, as (name, height of the ground there), or nothing."""
    for name, one in lands:
        turn, place, mesh = one.transform, one.position, one.mesh
        q = np.linalg.solve(turn, p-place)
        ground = mesh.at(q[0], q[1])
        if not ground["solid"] or q[2] >= ground["height"]:
            continue
        # The survey has one height at each place. Walls and town cuts are drawn otherwise, so the faces are asked.
        faces = mesh.corners.reshape(-1, 3)
        over = np.ones(len(faces), bool)
        for axis in (0, 1):
            beyond = (mesh.positions[:, axis] > q[axis])[faces]
            over &= beyond.any(1) & ~beyond.all(1)
        tri = mesh.positions[faces[over]].astype(float)
        xy = tri[:, :, :2]-q[:2]
        cross = lambda i, j: xy[:, i, 0]*xy[:, j, 1]-xy[:, i, 1]*xy[:, j, 0]
        share = np.stack((cross(1, 2), cross(2, 0), cross(0, 1)), 1)
        whole = share.sum(1)
        hit = (np.abs(whole) > 1e-12) & ((share >= 0).all(1) | (share <= 0).all(1))
        z = np.unique(((share[hit]*tri[hit, :, 2]).sum(1)/whole[hit]).round(3))
        if (z > q[2]).sum() % 2:                       # under a shelf or an arch there is a top to every underside
            return name, float((turn @ [q[0], q[1], ground["height"]]+place)[2])


# ---- one moment ---------------------------------------------------------------------------------
class Moment:
    """What the camera sees at one time."""

    def __init__(self, shot, scene, camera, aspect, time, omit=()):
        self.shot, self.time, self.lens = shot, time, Lens(camera, aspect)
        self.focus = getattr(scene, "focused_on", None)
        self.things, items = {}, shot.data.get("objects", {})
        self.lands = []
        shader = re.search(rb"^\s*(GLSL_)?(MOVE|MATERIAL)\s*=", getattr(shot, "text", b""), re.M)
        names = [*shot.meshes, *[""]*(len(scene.objects)-len(shot.meshes))]
        for name, one in zip(names, scene.objects):
            name = getattr(one, "owner", None) or name
            if name in omit: continue
            shape = items[name]["shape"] if name in items else getattr(one, "studio_primitive", (None,))[0]
            if not items:                             # a Python shot names the parts of a thing thing.part
                name = name.partition(".")[0]
            mesh = one.mesh
            if hasattr(mesh, "axes") and hasattr(mesh, "at") and not hasattr(one, "records"):    # a land
                self.lands.append((name, one))
            paint = getattr(getattr(mesh, "rest", mesh), "paint", None)
            clear = (getattr(one, "outline", False) or shape in (*AIR, "place") or getattr(one, "_nature_tag", None) == "water"
                     or getattr(mesh, "alive", 0) == 8 or getattr(one.material, "transmission", 0) > .3
                     or bool(paint is not None and paint.veil) or bool(shader and one.material.tag))
            if name not in self.things:
                self.things[name] = Thing(name)
            thing = self.things[name]
            thing.shape = thing.shape or shape
            if not items and re.fullmatch(r"item\d+", name):
                thing.called = "the town" if hasattr(mesh, "signs") else f"the {shape or 'object'} at ({', '.join(f'{v:.4g}' for v in one.position)})"
            thing.add(one, self.lens, clear)
        for thing in self.things.values():
            thing.lay(self.lens)
        self.solid = [t for t in self.things.values() if not t.clear and len(t.dots)]
        self.towns = {name for name, t in self.things.items() if any(hasattr(one.mesh, "signs") for one, _ in t.ones)}
        self.people = {k: t for k, t in self.things.items() if t.shape != "place" and t.head() is not None}

    def cover(self, thing, dots, margin=None, but=()):
        """The share of some dots of a thing that something else hides, and the share each other thing has in that."""
        if not self.solid or len(self.solid) == 1 and self.solid[0] is thing:
            return 0., {}
        own = thing.flat[dots]
        limit = own-(np.maximum(.004*own, .002) if margin is None else margin)
        if not but:
            # The thing's own depth cannot beat the strict, nonnegative margin.
            depth, owner = self.front
            hidden = depth[dots] < limit
            who = owner[dots[hidden]]
        else:
            # A held prop, for example, can hide a second object that still counts.
            best, owner = limit.copy(), np.full(len(dots), -1)
            for k, other in enumerate(self.solid):
                if other is not thing and other.name not in but:
                    d = other.flat[dots]
                    nearer = d < best
                    best[nearer], owner[nearer] = d[nearer], k
            hidden = owner >= 0
            who = owner[hidden]
        return float(hidden.mean()), {self.solid[k].name: n/len(dots) for k, n in Counter(who.tolist()).most_common(3)}

    def disc(self, at, radius):
        """The dots around a point, how far off it is, and the share of the disc beyond each edge of the frame."""
        x, y, far = (float(v) for v in self.lens.see(at))
        if not np.isfinite(far):
            return None
        r = radius*self.lens.dots/far
        g = (np.arange(24)+.5)/12-1
        u, v = (q[np.hypot(*np.meshgrid(g, g)) < 1]*r for q in np.meshgrid(g, g))
        out = {"left": x+u < 0, "right": x+u > self.lens.w, "top": y+v < 0, "bottom": y+v > self.lens.h}
        beyond = {k: float(q.mean()) for k, q in out.items()}
        beyond["all"] = float(np.any(list(out.values()), 0).mean())
        i, j = np.meshgrid(np.arange(max(0, int(x-r)), min(self.lens.w, int(x+r)+1)), np.arange(max(0, int(y-r)), min(self.lens.h, int(y+r)+1)))
        dots = (j*self.lens.w+i)[np.hypot(i+.5-x, j+.5-y) <= r]
        return dots, far, r, beyond

    def face(self, thing):
        """How much of a head is hidden from the lens and by what, or None if too little of it is in the frame to say. A hat or a mask belongs to it."""
        at, radius = thing.head()
        seen = self.disc(at, radius)
        if seen is None or seen[2] < 2.5:
            return None
        dots = seen[0][np.abs(thing.flat[seen[0]]-seen[1]) < 3*radius]
        return (*self.cover(thing, dots, 1.2*radius), seen) if len(dots) >= 8 else (None, {}, seen)

    def hand(self, thing, side):
        """The same for a hand. What it holds does not count, and its own body can hide it too."""
        at = thing.joints.get(side+"_palm")
        if at is None or not {"head", "chest"} <= thing.joints.keys():
            return None
        radius = .4*float(np.linalg.norm(thing.joints["head"]-thing.joints["chest"]))
        seen = self.disc(at, radius)
        if seen is None or seen[2] < 2 or not len(seen[0]):
            return None
        own = thing.flat[seen[0]]
        behind = own < seen[1]-1.6*radius
        dots = seen[0][np.isfinite(own) & ~behind]
        if len(dots) < 5:
            return (1., {thing.name: 1.}) if behind.mean() > .5 else None
        held = [h["prop"] for h in getattr(thing.one, "grasps", {}).values()]
        return self.cover(thing, dots, .8*radius, held)

    def tall(self, thing):
        """The share of the picture's height or width that a thing would take, whichever is more."""
        if thing.box is None:
            return 1.
        x0, y0, x1, y1 = thing.box
        return max((x1-x0)/self.lens.w, (y1-y0)/self.lens.h)

    def about(self):
        """The people and the thing this moment is about."""
        named, part = ways.under(self.focus, {*self.things, "auto"}) if self.focus else ("", "")
        if named == "auto" and hasattr(self.shot, "attention"):
            named = self.shot.attention.at(self.time)[0]
        T, wide = self.lens.target, 2*self.lens.away*np.tan(np.radians(self.lens.camera.fov)/2)
        at = {k: t for k, t in self.things.items() if t.size and (t.low-.1*t.size <= T).all() and (T <= t.high+.1*t.size).all()}
        people = [named] if named in self.people else sorted((k for k in at if k in self.people), key=lambda k: np.linalg.norm((self.things[k].low+self.things[k].high)/2-T))[:1]
        thing = named if named in self.things and named not in self.people else None
        if not people and not thing:
            things = [t for t in at.values() if t.size < 1.5*wide and t.shape not in (*AIR, "place")]
            within = lambda t, o: o.size > t.size and not o.clear and (2*o.low < t.low+t.high).all() and (t.low+t.high < 2*o.high).all()
            thing = min((t for t in things if not any(within(t, o) for o in things)), key=lambda t: t.size, default=None)      # not the core in a shell
            thing = thing and thing.name
        if not people:
            tall = {k: self.tall(t) for k, t in self.people.items() if len(t.dots)}
            people = [k for k, v in tall.items() if v >= .6*max(tall.values()) and (not thing or v > .25)]
        return people, thing, part

    def buried(self):
        """The things of which all that stands highest and furthest out lies under the land."""
        if not self.lands:
            return {}
        out, ground = {}, {name for name, _ in self.lands}
        for name, t in self.things.items():
            if name in ground or t.clear or t.crowds or not t.parts:
                continue
            p = t.parts[0][0] if len(t.parts) == 1 else np.concatenate([p for p, _, _ in t.parts])
            tips = (p[(p @ way).argmax()] for way in ((0, 0, 1), (1, 0, 1), (-1, 0, 1), (0, 1, 1), (0, -1, 1)))
            if (under := beneath(next(tips), self.lands)) and all(beneath(tip, self.lands) for tip in tips):
                low = t.low[2]
                out["buried", name] = dict(on=under[0], off=under[1]-float(low))
        return out

    def stuck(self):
        """What is there to be read and stands inside of something or right behind it, and what is partly in the walls of a town."""
        out, lens = {}, self.lens
        passes = lambda one: hasattr(one.mesh, "axes") or hasattr(one, "records") and (getattr(one.mesh, "alive", 0) or hasattr(one.mesh, "stride"))     # who walks or drives by is no wall
        solid = {name: [one for one, clear in t.ones if not clear and not passes(one)] for name, t in self.things.items()}
        towns = self.towns
        every = {False: [(name, one) for name in towns for one in solid[name]], True: [(name, one) for name, ones in solid.items() for one in ones]}
        among = {}
        for name, t in self.things.items():
            for one, clear in t.ones:
                read = getattr(one.mesh, "read", False)
                if hasattr(one, "records") or not read and (clear or name in towns or hasattr(one.mesh, "axes")):
                    continue
                if not every[read]:
                    continue
                size = np.sort(np.ptp(np.asarray(one.mesh.positions)[::max(1, len(one.mesh.positions)//200)] @ one.transform.T, axis=0))
                if size[2] > 60 or not (found := spots(one, read)):
                    continue
                p, face = found
                if read and ((lens.eye-p)*face).sum(1).mean() < 0:
                    continue                          # one sees its back
                x, y, far = lens.see(p)
                on = np.isfinite(far)
                on[on] = (x[on] >= 0) & (x[on] < lens.w) & (y[on] >= 0) & (y[on] < lens.h)
                if not on.any() or (size[1] if read else size[2])*lens.dots/np.nanmin(far) < 4:
                    continue                          # too small to be read
                covered = None
                if read:
                    depth = self.front[0][y[on].astype(int)*lens.w+x[on].astype(int)]
                    if name in towns and (depth > .99*far[on]-.1).mean() < .25:
                        continue                      # behind another house, and nobody put it there by hand
                    covered = on.copy()
                    covered[on] = depth < far[on]-np.maximum(.004*far[on], .002)
                    if not covered.any(): continue
                if read not in among:
                    among[read] = boxes([o for _, o in every[read]])
                share, held, way = stuck(one, [o for _, o in every[read]], among[read], found, covered)
                if share > (.4 if name in towns else .2):  # a town hangs its signs close, and a corner behind a balcony is a street
                    who = next(name for name, o in every[read] if o is held)
                    out["stuck", name, getattr(one, "known_as", "")] = dict(share=share, on=who, way=way.tolist(), read=read)
        return out

    def facts(self, check=False):
        """What is wrong now, as {(kind, name): details}, and who and what the moment is about."""
        out, lens = {}, self.lens
        if under := beneath(lens.eye, self.lands):
            return {("under", under[0]): dict(eye=float(lens.eye[2]), ground=under[1])}, [], None
        if not any(len(t.dots) for t in self.things.values()):
            return {("nothing", ""): {}}, [], None
        people, thing, part = self.about()
        mine = {*people, thing}
        # Something in front of the lens hides all the rest.
        middle = lens.h//2*lens.w+lens.w//2
        for t in self.solid:
            share = len(t.dots)/len(t.flat)
            if share < .5 or t.flat[middle] > .9*lens.away and not check:
                continue
            seen = t.dots[self.front[0][t.dots] >= t.flat[t.dots]]
            within = (t.low < lens.eye).all() and (lens.eye < t.high).all() and (walled(lens.eye, [one for one, clear in t.ones if not clear]) if t.name in self.towns else inside(lens.eye, t))
            if within and len(seen) > .5*len(t.flat):
                return {("inside", t.name): {}}, people, thing
            if t.flat[middle] <= .9*lens.away and t.name not in mine and len(seen) > .8*len(t.flat) and np.median(t.flat[seen]) < min(.35*lens.away, 3. if t.name in self.towns else np.inf):
                return {("fills", t.name): {}}, people, thing
        for k in people:
            t = self.things[k]
            face = self.face(t)
            body, by = self.cover(t, t.dots, .1*t.size) if len(t.dots) >= 12 else (0., {})
            if body > .8:
                out["hidden", k] = dict(what="", share=body, by=by)
            elif face and (face[0] or 0) > .6:
                out["hidden", k] = dict(what="head" if t.away(lens) or not t.frames else "face", share=face[0], by=face[1])
            if face and t.box:
                x0, y0, x1, y1 = t.box
                shown = max(0, min(x1, lens.w)-max(x0, 0))*max(0, min(y1, lens.h)-max(y0, 0))/max(1e-6, (x1-x0)*(y1-y0))
                beyond = face[2][3]
                handy = any(np.linalg.norm(v-lens.target) < .15*t.size for q, v in t.joints.items() if q.endswith("_palm"))
                if beyond["all"] > .35 and shown > (.75 if handy or beyond["all"] > .95 else .3):
                    out["cut", k] = dict(edge=max(("top", "bottom", "left", "right"), key=beyond.get))
            held = [s for s, h in (getattr(t.one, "grasps", None) or {}).items() if h["held"]]
            for side in ("left", "right"):
                palm = t.joints.get(side+"_palm")
                if palm is not None and (side in held or part.startswith(side+"_") or np.linalg.norm(palm-lens.target) < .12) and ("hidden", k) not in out:
                    if (hand := self.hand(t, side)) and hand[0] > .8 and k not in hand[1]:
                        out["hidden", k, side] = dict(what=f"{side} hand", share=hand[0], by=hand[1])
        if thing and thing not in self.people and len(self.things[thing].dots) >= 12:
            t = self.things[thing]
            share, by = self.cover(t, t.dots, max(.5*t.size, .1*lens.away), people)
            if share > .8:
                out["hidden", thing] = dict(what="", share=share, by=by)
        for k, t in self.people.items():
            if len(t.dots) and (foot := self.standing(t)):
                out["feet", k] = foot
        out.update(self.stuck())
        for key, buried in self.buried().items():       # to say it hides behind the land would be saying less
            out = {k: v for k, v in out.items() if k[1] != key[1]}
            out[key] = buried
        return out, people, thing

    @cached_property
    def front(self):
        """Nearest opaque depth and object at each dot. The first object wins ties."""
        depth = np.full(self.lens.w*self.lens.h, np.inf)
        owner = np.full(len(depth), -1)
        for k, other in enumerate(self.solid):
            dots = other.dots
            nearer = dots[other.flat[dots] < depth[dots]]
            depth[nearer] = other.flat[nearer]
            owner[nearer] = k
        return depth, owner

    def standing(self, t):
        """How far a foot that should stand is above (or, below zero, under) what it stands on."""
        if any("wing" in k.lower() for k in t.joints) or any(o.shape == "place" for o in self.things.values()):
            return None                               # it may fly, or its floor is a picture
        others = [o for o in self.things.values() if o is not t]
        tall = float(np.linalg.norm(t.joints["head"]-t.joints["chest"]))/.126 if t.frames else t.high[2]-t.low[2]
        if t.frames:
            feet = [[t.joints[f"{s}_{k}"] for k in ("sole", "heel", "toe")] for s, on in t.one.contacts.items() if on]
        elif any(re.search("foot|leg|ankle", k.lower()) for k in t.joints):
            p = np.concatenate([p for p, _, _ in t.parts])
            feet = [[p[p[:, 2].argmin()]]]
        else:
            return None
        worst = None
        for foot in feet:
            x, y, far = (float(v) for v in self.lens.see(foot[0]))
            if not (0 <= x < self.lens.w and 0 <= y < self.lens.h):
                continue
            slack = max(.02*tall, .012*self.lens.h*far/self.lens.dots)
            hits = [levels(p, others) for p in foot]
            if None in hits:
                return None
            # Where every part of the sole is, against each surface over or under it.
            z = [[(p[2]-v, name) for name, vs in hit.items() for v in vs] for p, hit in zip(foot, hits)]
            if any(abs(d) <= slack for q in z for d, _ in q):
                continue
            if over := [q for q in z[0] if (-.22 if t.frames else -.1)*tall < q[0] < 0 and not self.things[q[1]].water]:
                here = min(over)                      # the leg goes through it
            elif all(any(d > 0 for d, _ in q) for q in z):
                here = min(min(k for k in q if k[0] > 0) for q in z)
            else:
                continue
            if here[0] < tall and (worst is None or abs(here[0]) > abs(worst[0])):
                worst = here
        if worst and worst[0] > 0:                    # it may sit or ride on something
            hip = t.joints.get("pelvis", (t.low+t.high)/2)
            seat = levels(hip, others)
            low = t.low[2]
            if seat is None or any(low+.1*tall < z < hip[2]+.05*tall for zs in seat.values() for z in zs):
                return None
        return worst and dict(off=worst[0], on=worst[1], tall=tall)

    def numbers(self):
        """For each object how much of what is in the frame can be seen and what hides it, and the same for a person's head and hands."""
        def told(share, who):
            top = next(iter(who), None)
            return {"visible": round(1-share, 2), **({"hidden_by": top} if top and share > .02 else {})}
        out = {}
        for k, t in self.things.items():
            if len(t.dots) and k in self.shot.data.get("objects", {k: 0}):
                out[k] = told(*self.cover(t, t.dots))
                if k in self.people:
                    if face := self.face(t):
                        if face[0] is not None:
                            out[k]["head"] = told(*face[:2])
                        if t.frames:
                            out[k]["faces_camera"] = not t.away(self.lens)
                    for side in ("left", "right"):
                        if hand := self.hand(t, side):
                            out[k][side+"_hand"] = told(*hand)
        return out


def seen(shot, scene, camera, aspect, time):
    """How much of each object shows at one time."""
    return Moment(shot, scene, camera, aspect, time).numbers()


# ---- the whole shot -----------------------------------------------------------------------------
class Check:
    """Keep the declarations that disappear when a stage becomes a picture."""

    def __init__(self, time=0.):
        self.time, self.times, self.actors, self.crowd = time, set(), set(), 0
        self.omit, self.holds = set(), set()
        self.records = []

    def moves(self, moves):
        if isinstance(moves, (tuple,list)):
            for move in moves:
                if isinstance(move,dict):
                    self.times.update(move[k] for k in ("from","to","at") if isinstance(move.get(k),(int,float)))

    def person(self, name, settings, seed):
        from .locomotion import plan_route
        from .person import tall
        if "rig" not in settings:
            self.actors.add(name)
        if settings.get("route") and (route := plan_route(tall(settings, seed))):
            self.times.update(route.starts)
        for g in settings.get("grasp", ()):
            a,b,d = g["start"],g["end"],g.get("blend", .55)
            self.times.update((a-d,a,(a+b)/2,b,b+d))
            if a <= self.time <= b: self.holds.add(g["prop"])
        for key in ("speech", "pushes"):
            self.times.update(q["at"] for q in settings.get(key, ()))

    def actions(self, actions, told, covers, names=None):
        self.blows = bool(told.blows)
        self.sites = sum(q.get("count", 500) for _, q in covers if "ground" not in q)
        self.grounds = sum("ground" in q for _, q in covers)
        self.simulations = len(actions)+len(told.drops)
        for keys, (start, seats, hit, _) in actions.values():
            self.times.update((start, *seats))
            if hit is not None:
                self.times.add(hit)
            if seats and self.time < seats[-1] or hit is not None and self.time >= hit:
                self.omit.update(keys if names is None else (names[i] for i in keys))
        for drop, _ in told.drops.values():
            self.times.add(drop.starts[0])
            self.times.update(h["at"] for h in drop.hits)
        self.times.update(q["at"] for _, _, q in told.blows)
        self.omit.update(k for keys, _ in covers for k in keys)   # a seed is not a tree standing at the origin


def outside(t, lens):
    """A fine wire may miss every dot. Only its whole box outside a plane proves it is out of frame."""
    x,y,z = lens.onto(crate(t.low,t.high)).T
    return any(np.all(v < 0) for v in (x,y,z-lens.near,lens.far-z,z*lens.w-x,z*lens.h-y))


def contacts(now):
    """Only a fully closed grip has to meet its mark. Compare torso centres, never clothes or outstretched arms."""
    out, bodies = {}, []
    for name, t in now.people.items():
        for side, g in (getattr(t.one, "grasps", None) or {}).items():
            if g["phase"] == "hold" and not g["held"] and g["error_m"] > .01:
                out["miss", name, side, g["prop"]] = g["error_m"]
        j = t.joints
        if "pelvis" in j and "spine_03" in j:
            a, b = j["pelvis"], j["spine_03"]
            bodies.append((name, a, b, np.linalg.norm(b-a)))
    for i, (name, a, b, h) in enumerate(bodies):
        for other, c, d, height in bodies[:i]:
            if min(np.linalg.norm(p-q) for p in (a, (a+b)/2, b) for q in (c, (c+d)/2, d)) < .31*min(h, height):
                out["overlap", name, other] = True
    return out


def lamps(scene, lens, names):
    """Direct light at the aim of the camera, before exposure, shadow or reflection."""
    out = {}
    for i, (a, b, energy, aim) in enumerate(getattr(scene, "lamps", ())):
        delta = lens.target-(np.array(a[:3])+b[:3])*.5
        distance = np.linalg.norm(delta)
        if aim[3] > -1 and delta@aim[:3] < distance*(.5+.5*aim[3]): continue
        power = max(energy[:3])
        if not power: continue
        radius = a[3]+.5*np.linalg.norm(np.subtract(a[:3], b[:3]))
        low = power/max(.01, (distance+radius)**2)
        high = power/max(.01, max(0., distance-radius)**2)
        name = names[i] if i < len(names) else f"lamp{i}"
        if low > 1000: out["strong", name] = low
        if high < .0001: out["weak", name] = high
    return out


def warnings(looks):
    told = {}
    for one in looks:
        for key, value in one["issues"].items():
            if key not in told or value > told[key][0]:
                told[key] = value, one["at"]
    for key, (value, at) in told.items():
        kind, name, *rest = key
        if kind == "miss":
            side, prop = rest
            yield finding(kind, at, f"{name}'s {side} hand misses {prop} by {value*100:.1f} cm.", "Move the grip closer or change the actor's route.")
        elif kind == "overlap":
            yield finding(kind, at, f"{name} and {rest[0]} overlap at the torso.", "Separate their positions or stagger their steps.")
        elif all(key in one["issues"] for one in looks):
            strong = kind == "strong"
            yield finding(kind, at, f"{name} gives {'over 1000' if strong else 'under 0.0001'} at the camera target before exposure.",
                          "Reduce power or move it back." if strong else "If it should light the subject, raise power or move it closer.", wrong=False)


def preflight(shot, aspect):
    from .quality import estimate
    end = shot.data["duration"]
    if not hasattr(shot, "build"):
        shot.direct(240, Check())
    else:
        shot.piece_detail = 240
    cuts = sorted({c["at"] for c in shot.data.get("cuts", ()) if 0 < c["at"] < end})
    edges = [0., *cuts, end]
    spans = list(zip(edges, edges[1:]))
    times = set(edges) | getattr(shot, "branches", set())
    marks = sorted(times)
    for a, b in zip(marks, marks[1:]):
        times.add((a+b)/2)
        if b < end: times.add(b-min(.001,(b-a)/4))
    for keys in shot.data.get("tracks", {}).values():
        times.update(q[0] for q in getattr(keys, "keys", keys))
    for view in [shot.data.get("camera",{}), *shot.data.get("views",{}).values()]:
        times.update(view.get("fly",{}).get("at",()))
    moments = Moments(shot, aspect)
    def read(times):
        return each(moments, [(float(t), True, True) for t in sorted(times) if 0 <= t <= end])
    looks = read(times)
    # The end has passed through every deed. A change of cast can declare more at a cut.
    seen_times = {round(t,10) for t in times}
    extra = {round(t,10):t for one in looks for t in one["times"] if round(t,10) not in seen_times}
    looks += read(extra.values())
    looks.sort(key=lambda one: one["at"])
    for one in looks:
        one["part"] = int(np.searchsorted(cuts, one["at"], side="right"))
    called = {k: name for one in reversed(looks) for k, name in one["called"].items()}
    parts = [(a,b,sum(s["part"] == i for s in looks)) for i,(a,b) in enumerate(spans)]
    found = said(shot, parts, looks, None, called, True)
    found.extend(warnings(looks))
    if any(s["blows"] for s in looks):
        found.extend(backward(shot, 0, end, called, check=True))
    out = dict(checked=[round(s["at"], 8) for s in looks], estimate=estimate(shot, looks))
    if found: out["found"] = sorted(found, key=lambda f: f["at"])
    return out


def halt(shot, start, last):
    """The first moment that cannot be drawn, as when somebody walks off the ground, and why. None when the last frame can be."""
    shot.frame(start)                                 # a bad first frame is a construction error
    good, bad, why = start, last, None
    for _ in range(10):
        t = (good+bad)/2 if why else bad
        try:
            shot.frame(t)
            good = t
        except Exception as problem:
            bad, why = t, problem
        if not why:
            return None
    return good, bad, why


class Moments(Reader):
    """What is there to be seen in a shot at one time after another. No town is cut anew for this, so whoever looks sees the same."""
    builds = True

    def __init__(self, shot, aspect, lenses=None):
        self.shot, self.aspect = shot, aspect
        shot.sites["lenses"] = {**(lenses or shot.sites.get("lenses", {})), "still": True}

    def __reduce__(self):
        return Moments, (self.shot, self.aspect, self.shot.sites["lenses"])

    def function(self, item):
        return self.see(*item)

    def see(self, time, look=True, check=False):
        """The facts of a moment, or only whether it can be drawn."""
        try:
            details = Check(time) if check else None
            scene = self.shot.frame(time, still=True, check=details) if check else self.shot.frame(time)
            if not look: return
            now = Moment(self.shot, *scene, self.aspect, time, details.omit if check else ())
            facts, people, thing = now.facts(check)
            out = dict(at=time, facts=facts, people=people, size={k: now.tall(now.things[k]) for k in {*people, thing}-{None}},
                        shown={k: len(q.dots) > 0 and now.cover(q, q.dots, .1*q.size)[0] < .98 for k, q in now.people.items()},
                        called={k: one.called for k, one in now.things.items()})
            if check:
                from .render import counts
                from .grow import automatic
                picture, camera = scene
                cost = counts(self.shot, picture, time)
                nature = getattr(picture, "_nature", {})
                cost.update(crowd=details.crowd, lamps=len(getattr(picture, "lamps", ())), sites=details.sites, grounds=details.grounds,
                            recorded_stretches=sum(details.records), towns=len(now.towns),
                            simulations=details.simulations, volumes=len(nature.get("vols", ())),
                            water=bool(nature.get("water")), weather=bool(nature.get("weather")),
                            plants=sum(hasattr(o.mesh,"rule") for o in picture.objects),
                            glass=sum(getattr(o.material,"transmission",0) > .3 for o in picture.objects))
                cost["plant_layers"] = sum(sum(map(bool,o.mesh.plants)) for o in picture.objects if hasattr(o.mesh,"grove"))
                if not cost["grounds"]:
                    cost["grounds"] = sum(bool(automatic(k,o)) for k,o in zip(self.shot.meshes,picture.objects))
                issues = contacts(now) | lamps(picture, now.lens, list(self.shot.data.get("lamps", {})))
                out.update(cost=cost, actors=details.actors, times=details.times, holds=details.holds, issues=issues, blows=details.blows)
                visible = now.numbers()
                for k, q in now.things.items():
                    if not k or k != q.called or q.clear or q.crowds or not q.size or q.water or q.joints: continue
                    if any(getattr(o.material,"emission",0) or getattr(o,"light",False) for o,_ in q.ones): continue
                    hidden = len(q.dots) >= 24 and visible.get(k, {}).get("visible") == 0 and now.cover(q,q.dots,.1*q.size)[0] == 1
                    out["shown"][k] = not hidden and not outside(q, now.lens)
            return out
        except Exception as problem:
            if check or isinstance(problem, MemoryError):
                problem.second = time
                raise
            raise RuntimeError(f"Stopped looking at {clock(time)}: {str(problem)[:200]}") from problem


def look(shot, aspect, start=0., end=None, *, check=False, fps=60, frames=None):
    """Look through a shot, or through the part of it that a film shows. Gives `found`, a list as `watch` gives it, when there is something to say,
    and `looked` when it did not look at all of it."""
    if check: return preflight(shot, aspect)
    end, out = shot.data["duration"] if end is None else end, {}
    if frames is None: frames = max(1, round((end-start)*fps))
    last = start+(frames-1)/fps
    if hasattr(shot, "find_cuts"): shot.find_cuts()
    try:
        return through(shot, aspect, start, end, out, last)
    except RuntimeError as problem:
        if not (stop := halt(shot, start, last)): return {"looked": str(problem)}
        end, at, why = stop                           # a render would end there, so look at what comes before
        out["found"] = [finding("stops", at, f"The shot cannot be drawn from {at:.2f} s on, so a render stops there.",
                                str(why)[:200].rstrip(".")+".", path=getattr(why, "path", "$.duration"))]
    try:
        return through(shot, aspect, start, end, out) if end-start >= .1 else out
    except RuntimeError as problem:
        return {**out, "looked": str(problem)}


def through(shot, aspect, start, end, out, last=None):
    """The looks themselves, and with `last` whether the last frame can be drawn."""
    length = end-start
    edges = [start, *[c["at"] for c in shot.data.get("cuts", []) if start < c["at"] < end], end]
    shots = [*zip(edges, edges[1:])]
    plan = np.repeat(range(len(shots)), [max(2, round(np.clip(round(length/EVERY), LEAST, MOST)*(b-a)/length)) for a, b in shots])
    if len(plan) > MOST:                              # many cuts share the looks there are, and some shots go without
        plan = plan[np.linspace(0, len(plan)-1, MOST).round().astype(int)]
    parts = [(*shots[i], int(n)) for i, n in zip(*np.unique(plan, return_counts=True))]
    every = len(parts) == len(shots)
    times = [(i, a+(b-a)*(k+.5)/n) for i, (a, b, n) in enumerate(parts) for k in range(n)]
    # What has no lens yet gets the one it has where it comes first, so whoever takes a moment sees it cut the same.
    held = {**shot.sites.get("lenses", {}), "still": True}
    with suppress(Exception):                         # what is wrong the moments say themselves
        for _, asks in each(Looks(shot, held), sorted(t for _, t in times)):
            for ask, *what in asks: ask(held, *what)
    moments = Moments(shot, aspect, held)
    test = [(last, False)] if last is not None else []
    looks = [dict(one, part=i) for (i, _), one in zip(times, each(moments, [*test, *((t,) for _, t in times)])[len(test):])]
    called = {k: name for one in reversed(looks) for k, name in one["called"].items()}
    found = said(shot, parts, looks, moments.see, called, every)
    if found := sorted(found+backward(shot, start, end, called), key=lambda f: f["at"]):
        out["found"] = found+out.get("found", [])
    if not every:
        out["looked"] = f"Looked at {len(looks)} moments in {len(parts)} of {len(shots)} shots between cuts, up to {clock(parts[-1][1])}. Faults in the rest can slip through."
    return out


def turning(key, out, within, see):
    """When something begins or ends, between a moment without it and one with it."""
    for _ in range(3):
        t = (out+within)/2
        out, within = (out, t) if key in see(t)["facts"] else (t, within)
    return (out+within)/2


def backward(shot, start, end, called={}, check=False):
    """The sentences for what strikes from the wrong side, one for each thing that does."""
    found, met = [], []
    if check:
        met = behind(shot, start, end, check=True)
    else:
        with suppress(Exception): met = behind(shot, start, end)
    for name in dict.fromkeys(who for _, who, *_ in met):
        mine = [m for m in met if m[1] == name]
        at, _, _, face, turns = mine[0]
        them = [f"{called.get(on, on)} at {t:.2f} s" for t, _, on, *_ in mine]
        them = ", ".join(them[:-1])+" and "+them[-1] if len(them) > 1 else them[0]
        name, side = called.get(name, name), [round(float(v), 2)+0. for v in face]
        found.append(finding("backward", at, f"{name} strikes {them} from behind, out of the very thing it hits.",
                             f"Bring {name} in from the side that is hit, {side}. "+("Its turn has the wrong sign: change it in the whole track, also in where it starts." if turns else "Start its track on that side.")))
    return found


def said(shot, parts, seen, see, called, every):
    """The sentences. `see` looks at one more moment, `called` has a name for everything and `every` says that no shot was left out."""
    found, told, held = [], set(), []
    capital = lambda s: s[:1].upper()+s[1:] if s.startswith(("the ", "a ")) else s
    for i, (a, b, n) in enumerate(parts):
        mine, step = [s for s in seen if s["part"] == i], (b-a)/n
        for key in dict.fromkeys(k for s in mine for k in s["facts"]):
            kind, name = key[0], called.get(key[1])
            for x, y in runs(np.array([key in s["facts"] for s in mine])):
                t0, t1, whole = a+x*step, a+y*step, y-x == len(mine)
                lasts = min({"cut": 1, "feet": 60}.get(kind, .45), (.6 if kind in ("cut", "feet") else .4)*(b-a))
                if see is None:
                    t0, t1 = mine[x]["at"], mine[y-1]["at"]
                    if kind in ("inside", "under"): lasts = 0
                    if kind=="hidden" and any(key[1] in s["holds"] and s["facts"][key]["share"]>.98 for s in mine[x:y]):
                        lasts = 0
                if t1-t0+step < lasts:
                    continue
                if see and kind in ("hidden", "inside", "fills", "under", "buried"):
                    t0 = turning(key, mine[x-1]["at"], mine[x]["at"], see) if x else a
                    t1 = turning(key, mine[y]["at"], mine[y-1]["at"], see) if y < len(mine) else b
                if t1-t0 < lasts and not whole:
                    continue                          # it passes
                facts = [s["facts"][key] for s in mine[x:y]]
                when = "for the whole shot" if whole and every and len(parts) == 1 else f"from {t0:.1f} to {t1:.1f} s"
                if see is None:
                    when = f"at {clock(t0)}" if x+1 == y else f"at checks from {t0:.2f} to {t1:.2f} s"
                at = mine[(x+y)//2]["at"]
                tell = lambda what, fix: found.append(finding(kind, at, capital(what), fix))
                if kind == "hidden":
                    by = Counter()
                    for f in facts:
                        by.update(f["by"])
                    top = [k for k, _ in by.most_common(2)]
                    if len(top) == 2 and by[top[1]] < .5*by[top[0]]:
                        top = top[:1]
                    share, by = float(np.mean([f["share"] for f in facts])), " and ".join(called[k] for k in top)
                    what = max(sorted({f["what"] for f in facts}, reverse=True), key=[f["what"] for f in facts].count)
                    tell(f"{name}{chr(39)+'s '+what if what else ''} is {'hidden' if share > .9 else 'mostly hidden'} behind {by} {when}.", f"Move the camera or {by}.")
                elif kind == "cut":
                    edge = Counter(f["edge"] for f in facts).most_common(1)[0][0]
                    if edge in ("left", "right") and t1-t0 < .6*(b-a):
                        continue                      # on the way in or out
                    tell(f"The {edge} edge of the frame cuts through {name}'s head {when}.", {"top": "Raise the camera target", "bottom": "Lower the camera target"}.get(edge, f"Turn the camera to the {edge}")+" or move the camera back.")
                elif kind == "feet":
                    offs = np.array([f["off"] for f in facts])
                    if np.ptp(offs) > .06*facts[0]["tall"] or (offs > 0).any() != (offs > 0).all():
                        continue                      # it flies, hops or climbs
                    off, on = float(np.median(offs)), called[Counter(f["on"] for f in facts).most_common(1)[0][0]]
                    much = f"{abs(off)*100:.0f} cm" if abs(off) < 1 else f"{abs(off):.1f} m"
                    if off > 0:
                        tell(f"{name} stands {much} above {on} {when}.", f"Lower {name} by {abs(off):.2f} m. If it is meant to float, leave it.")
                    else:
                        tell(f"{name}'s feet are {much} deep in {on} {when}.", f"Raise {name} by {abs(off):.2f} m.")
                elif kind == "inside":
                    tell(f"The camera is inside {name} {when}.", f"Move the camera out of {name}.")
                elif kind == "under":
                    f = facts[len(facts)//2]
                    tell(f"The camera is under {name} {when}.", f"The ground there is at {f['ground']:.1f} m and the camera at {f['eye']:.1f} m. Raise the camera.")
                elif kind == "buried":
                    f = facts[len(facts)//2]
                    ground = called[f["on"]]
                    tell(f"{name} is under {ground} {when}, out of anybody's sight.", f"Raise {name} by {f['off']:.1f} m, or ask {ground}.at(x, y) for the height to stand it on.")
                elif kind == "stuck":
                    f, lot = max(facts, key=lambda f: f["share"]), (key[2] or "")[len(key[1])+1:].split(".")
                    on, much, among = called[f["on"]], f"{100*f['share']:.0f}%", next((g for g in held if g[0] == f["on"] and not f["read"]), None)
                    to = f"by {f['way']}" if any(f["way"]) else "to a place that is free"
                    if key in told:
                        continue
                    told.add(key)
                    if len(lot) > 1:
                        tell(f"{much} of the sign {lot[1]} at {lot[0]} in {name} is behind something that stands out beside it {when}.", "Give that sign another `across`, `storey` or `out`.")
                    elif f["read"]:
                        tell(f"{much} of {name} is inside {on} or right behind it {when}.", f"Move {name} {to}.")
                    elif among:
                        among[1].append(name)         # many parts of one thing are one thing to say
                        among[2]["what"] = f"{', '.join(among[1][:3])}{f' and {len(among[1])-3} more' if len(among[1]) > 3 else ''} are partly inside {on}."
                        among[2]["fix"] = f"Move them out of {on}, {among[1][0]} {among[3]}."
                    else:
                        tell(f"{much} of {name} is inside {on} {when}.", f"Move {name} {to}.")
                        held.append((f["on"], [name], found[-1], to))
                elif kind == "fills":
                    tell(f"{name} is right in front of the camera and fills the picture {when}.", f"Move the camera or {name}.")
                elif whole and every and len(mine) == len(seen) and not getattr(shot, "source", None):
                    tell("Nothing is in the picture for the whole shot.", "Turn the camera to the objects.")
    # What holds for the film as a whole.
    if every and not any(k[0] in ("inside", "fills", "nothing", "under") for s in seen for k in s["facts"]):
        for name in dict.fromkeys(q for s in seen for q in s["shown"]):
            if not any(s["shown"].get(name) for s in seen) and not any(k[:2] in (("hidden", name), ("buried", name)) for s in seen for k in s["facts"]):
                if see is None:
                    if sum(name in s["shown"] for s in seen) >= 3:
                        found.append(finding("unseen", parts[0][0], f"{called[name]} never shows at the checked times.", "If it should show, turn the camera toward it.", wrong=False))
                    continue
                name = called[name]
                found.append(finding("unseen", parts[0][0], f"{name} is never in the picture.", f"Turn the camera to {name}, or take {name} out."))
        for name in dict.fromkeys(q for s in seen for q in s["size"]):
            sizes = [s["size"][name] for s in seen if name in s["size"]]
            if len(sizes) == len(seen) and max(sizes) < (.04 if any(name in s["people"] for s in seen) else .02):
                found.append(finding("small", parts[0][0], f"{capital(called[name])} is tiny, at most {max(1, round(100*max(sizes)))}% of the picture, for the whole shot.", "Bring the camera closer or make its fov smaller."))
    return sorted(found, key=lambda f: f["at"])
