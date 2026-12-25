"""What a person would notice about a shot, told before it is drawn: a face behind a pillar, a head cut off by the
frame, a hero the size of a speck, a camera inside a wall, feet that hang in the air.

Every object is laid on its own small picture of distances, with numpy alone, so it is the same on every system.
Comparing the pictures tells how much of each object is seen and what stands in front of it. A thing is only said
when it lasts and when it is about what the shot is about. Glass, smoke, dust and water hide nothing."""
from collections import Counter
import re
from time import perf_counter
from weakref import WeakKeyDictionary

import numpy as np

from . import ways
from .focus import spot
from .scene import crate
from .watch import clock, finding, runs

DOTS = 32000                                      # in one picture of distances
MANY = 200000                                     # triangles of one object, above which a sample of its points will do
SOME = 8000
EVERY, LEAST, MOST, BUDGET = .25, 8, 48, .8       # seconds between looks, how many looks, and seconds to spend on them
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

    def see(self, p):
        """Across, down and how far away. What is behind the lens has no place."""
        q = np.asarray(p) @ self.view[:, :3].T+self.view[:, 3]
        far = np.where((q[..., 2] > self.near) & (q[..., 2] <= self.far), q[..., 2], np.nan)
        return q[..., 0]/far, q[..., 1]/far, far


def fill(flat, lens, tri):
    """Lay triangles, given as across, down and distance before the division, on a picture of distances."""
    w, h, near, far = lens.w, lens.h, lens.near, lens.far
    ahead = tri[:, :, 2] > near
    tri, ahead = tri[ahead.any(1)], ahead[ahead.any(1)]
    if not len(tri):
        return
    x, y = (np.where(ahead, tri[:, :, k], np.nan)/tri[:, :, 2] for k in range(2))
    if not ahead.all():                               # what reaches behind the lens is cut off at it
        cut = np.flatnonzero(~ahead.all(1))
        p, q = tri[cut], tri[cut][:, [1, 2, 0]]
        with np.errstate(divide="ignore", invalid="ignore"):
            u = (near-p[:, :, 2:])/(q[:, :, 2:]-p[:, :, 2:])
            ends = np.where((u > 0) & (u < 1), p+u*(q-p), np.nan)
        x, y = (np.concatenate((a, np.full(a.shape, np.nan)), 1) for a in (x, y))
        x[cut, 3:], y[cut, 3:] = ends[:, :, 0]/near, ends[:, :, 1]/near
    x0, y0 = (np.clip(np.ceil(np.fmin.reduce(q, 1)-.5), 0, m) for q, m in ((x, w), (y, h)))
    x1, y1 = (np.clip(np.floor(np.fmax.reduce(q, 1)-.5), -1, m-1) for q, m in ((x, w), (y, h)))
    keep = np.flatnonzero((x1 >= x0) & (y1 >= y0))          # most triangles of a figure miss every dot
    a, b, c = (tri[keep, k] for k in range(3))
    size = np.einsum("ij,ij->i", a, np.cross(b, c))
    some = np.abs(size) > 1e-12
    keep, a, b, c, size = keep[some], a[some], b[some], c[some], size[some, None]
    # Shares of the three corners over distance, as straight lines across the picture.
    way = np.stack((np.cross(b, c)/size, np.cross(c, a)/size, np.cross(a, b)/size), 1)
    x0, y0, x1, y1 = (q[keep].astype(int) for q in (x0, y0, x1, y1))
    wide = x1-x0+1
    count = wide*(y1-y0+1)
    large = count > 600
    for i in np.flatnonzero(large):
        u, v = np.arange(x0[i], x1[i]+1)+.5, (np.arange(y0[i], y1[i]+1)+.5)[:, None]
        p, q, r = (m[0]*u+(m[1]*v+m[2]) for m in way[i])
        total = p+q+r
        spot = flat.reshape(h, w)[y0[i]:y1[i]+1, x0[i]:x1[i]+1]
        inside = (p >= 0) & (q >= 0) & (r >= 0) & (total*near <= 1) & (total*far >= 1) & (total*spot > 1)
        spot[inside] = 1/total[inside]
    way, x0, y0, wide, count = (q[~large] for q in (way, x0, y0, wide, count))
    for part in np.array_split(np.arange(len(count)), count.sum()//2000000+1):
        n = count[part]
        which = np.repeat(part, n)
        k = np.arange(len(which))-np.repeat(np.cumsum(n)-n, n)
        v, u = np.divmod(k, wide[which])
        u, v = u+x0[which], v+y0[which]
        p, q, r = (way[:, i, 0][which]*(u+.5)+way[:, i, 1][which]*(v+.5)+way[:, i, 2][which] for i in range(3))
        total = p+q+r
        inside = (p >= 0) & (q >= 0) & (r >= 0) & (total*far >= 1) & (total*near <= 1)
        np.minimum.at(flat, v[inside]*w+u[inside], 1/total[inside])


def dab(flat, lens, p, gap):
    """Lay points on it, each as wide as the room between them."""
    x, y, far = lens.see(p)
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


def spread(place, p):
    """The points of a mesh in each of its copies."""
    return (np.einsum("nij,kj->nki", place[:, :, :3], p)+place[:, None, :, 3]).reshape(-1, 3)


class Thing:
    """All that goes by one name at one moment."""

    def __init__(self, name):
        self.name, self.parts, self.shape, self.clear, self.water = name, [], None, True, False
        self.crowds = []                                  # all copies of a part, also those that are not laid
        self.panes = set()                                # which of its parts one looks through, as the windows of a car
        self.called = name
        self.joints, self.frames, self.one = {}, None, None

    def add(self, one, lens, clear):
        """Take in an instance. `clear` says that it hides nothing."""
        if getattr(one, "joints", None) and not self.joints:
            self.joints, self.frames, self.one = one.joints, getattr(one, "frames", None), one
        self.clear &= clear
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
            yield from (part for k, part in enumerate(self.parts) if k not in crowds)
        for _, place, reach, q, corners, gap in self.crowds:
            own = place[(np.abs(place[:, :2, 3]-p[:2]) < reach[:, None]).all(1)]
            box = spread(own, crate(q.min(0), q.max(0))).reshape(-1, 8, 3)[:, :, :2]
            own = own[((box.min(1) <= p[:2]) & (p[:2] <= box.max(1))).all(1)]
            if len(own):
                yield (spread(own, q), None if corners is None else (np.asarray(corners)[None]+len(q)*np.arange(len(own))[:, None]).ravel(),
                       gap*float(np.cbrt(np.abs(np.linalg.det(own[:, :, :3])).max())))

    def lay(self, lens):
        self.flat = np.full(lens.w*lens.h, np.inf)
        ends = []
        for k, (p, corners, gap) in enumerate(self.parts):
            ends += [p.min(0), p.max(0)]
            if k in self.panes and not self.clear:
                continue
            if corners is None:
                dab(self.flat, lens, p, gap)
            else:
                fill(self.flat, lens, (p @ lens.view[:, :3].T+lens.view[:, 3])[corners].reshape(-1, 3, 3))
        self.low, self.high = np.min(ends, 0) if ends else np.zeros(3), np.max(ends, 0) if ends else np.zeros(3)
        self.dots = np.flatnonzero(np.isfinite(self.flat))
        # Its box in the picture, also where it leaves it.
        self.box = None
        if ends:
            x, y, far = (np.concatenate(q) for q in zip(*(lens.see(p) for p, _, _ in self.parts)))
            if np.isfinite(far).all():
                self.box = x.min(), y.min(), x.max(), y.max()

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
        a, b, c = ((q[corners]-p).reshape(-1, 3, 3)[:, k] for k in range(3))
        x, y, z = (np.linalg.norm(v, axis=1) for v in (a, b, c))
        total += 2*np.arctan2(np.einsum("ij,ij->i", a, np.cross(b, c)), x*y*z+(a*b).sum(1)*z+(b*c).sum(1)*x+(c*a).sum(1)*y).sum()
    return abs(total) > 2*np.pi


def levels(p, things):
    """The heights of the tops of each thing over and under a point, or None if nobody can say."""
    out = {}
    for t in things:
        if t.clear:
            continue
        for q, corners, gap in t.under(p):
            if corners is None:
                if (np.abs(q[:, :2]-p[:2]).max(1) < 2*gap).any():
                    return None
                continue
            tri = q[corners].reshape(-1, 3, 3)
            xy = tri[:, :, :2]-p[:2]
            near = ((xy.min(1) <= 0) & (xy.max(1) >= 0)).all(1)
            tri, xy = tri[near], xy[near]
            cross = lambda i, j: xy[:, i, 0]*xy[:, j, 1]-xy[:, i, 1]*xy[:, j, 0]
            share = np.stack((cross(1, 2), cross(2, 0), cross(0, 1)), 1)
            whole = share.sum(1)
            hit = (np.abs(whole) > 1e-14) & ((share >= 0).all(1) | (share <= 0).all(1))
            if hit.any():
                z = (share[hit]*tri[hit, :, 2]).sum(1)/whole[hit]
                out.setdefault(t.name, []).extend(np.unique(z.round(5)).tolist())
    return {name: sorted(z)[::-2] for name, z in out.items()}      # what is solid has an underside to every top


# ---- one moment ---------------------------------------------------------------------------------
class Moment:
    """What the camera sees at one time."""

    def __init__(self, shot, scene, camera, aspect, time):
        self.shot, self.time, self.lens = shot, time, Lens(camera, aspect)
        self.things, items = {}, shot.data.get("objects", {})
        shader = re.search(rb"^\s*(GLSL_)?(MOVE|MATERIAL)\s*=", getattr(shot, "text", b""), re.M)
        names = [*shot.meshes, *[""]*(len(scene.objects)-len(shot.meshes))]
        for name, one in zip(names, scene.objects):
            name = getattr(one, "owner", None) or name
            shape = items[name]["shape"] if name in items else getattr(one, "studio_primitive", (None,))[0]
            if not items:                             # a Python shot names the parts of a thing thing.part
                name = name.partition(".")[0]
            mesh = one.mesh
            paint = getattr(getattr(mesh, "rest", mesh), "paint", None)
            clear = (shape in (*AIR, "place") or getattr(mesh, "alive", 0) == 8 or getattr(one.material, "transmission", 0) > .3
                     or bool(paint is not None and paint.veil) or bool(shader and one.material.tag))
            thing = self.things.setdefault(name, Thing(name))
            thing.shape = thing.shape or shape
            if not items and re.fullmatch(r"item\d+", name):
                thing.called = f"the {shape or 'object'} at ({', '.join(f'{v:.4g}' for v in one.position)})"
            thing.add(one, self.lens, clear)
        for thing in self.things.values():
            thing.lay(self.lens)
        self.solid = [t for t in self.things.values() if not t.clear and len(t.dots)]
        self.people = {k: t for k, t in self.things.items() if t.shape != "place" and t.head() is not None}

    def cover(self, thing, dots, margin=None, but=()):
        """The share of some dots of a thing that something else hides, and the share each other thing has in that."""
        own = thing.flat[dots]
        limit = own-(np.maximum(.004*own, .002) if margin is None else margin)
        best, who = limit.copy(), np.full(len(dots), -1)
        for k, other in enumerate(self.solid):
            if other is not thing and other.name not in but:
                d = other.flat[dots]
                nearer = d < best
                best[nearer], who[nearer] = d[nearer], k
        hidden = who >= 0
        return float(hidden.mean()), {self.solid[k].name: n/len(dots) for k, n in Counter(who[hidden].tolist()).most_common(3)}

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
        view = self.shot.interval(self.time)[0] if hasattr(self.shot, "interval") else "camera"
        look = self.shot.data.get("camera", {}) if view == "camera" else self.shot.data["views"][view]
        named = look.get("focus")
        named, part = ways.under(named, {*self.things, "auto"}) if isinstance(named, str) else ("", "")
        if named == "auto":
            named = self.shot.attention.at(self.time)[0]
        T, wide = self.lens.target, 2*self.lens.away*np.tan(np.radians(self.lens.camera.fov)/2)
        at = {k: t for k, t in self.things.items() if t.size and (t.low-.1*t.size <= T).all() and (T <= t.high+.1*t.size).all()}
        people = [named] if named in self.people else sorted((k for k in at if k in self.people), key=lambda k: np.linalg.norm((self.things[k].low+self.things[k].high)/2-T))[:1]
        thing = named if named in self.things and not people else None
        if not people and not thing:
            things = [t for t in at.values() if t.size < 1.5*wide and t.shape not in (*AIR, "place")]
            within = lambda t, o: o.size > t.size and not o.clear and (2*o.low < t.low+t.high).all() and (t.low+t.high < 2*o.high).all()
            thing = min((t for t in things if not any(within(t, o) for o in things)), key=lambda t: t.size, default=None)      # not the core in a shell
            thing = thing and thing.name
        if not people:
            tall = {k: self.tall(t) for k, t in self.people.items() if len(t.dots)}
            people = [k for k, v in tall.items() if v >= .6*max(tall.values()) and (not thing or v > .25)]
        return people, thing, part

    def facts(self):
        """What is wrong now, as {(kind, name): details}, and who and what the moment is about."""
        out, lens = {}, self.lens
        if not any(len(t.dots) for t in self.things.values()):
            return {("nothing", ""): {}}, [], None
        people, thing, part = self.about()
        mine = {*people, thing}
        # Something in front of the lens hides all the rest.
        middle = lens.h//2*lens.w+lens.w//2
        for t in self.solid:
            share = len(t.dots)/len(t.flat)
            if share < .5 or t.flat[middle] > .9*lens.away:
                continue
            seen = t.dots[self.first()[t.dots] >= t.flat[t.dots]]
            within = (t.low < lens.eye).all() and (lens.eye < t.high).all() and inside(lens.eye, t)
            if within and len(seen) > .5*len(t.flat):
                return {("inside", t.name): {}}, people, thing
            if t.name not in mine and len(seen) > .8*len(t.flat) and np.median(t.flat[seen]) < .35*lens.away:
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
        return out, people, thing

    def first(self):
        """The distance to whatever is seen at each dot."""
        if not hasattr(self, "_first"):
            self._first = np.min([t.flat for t in self.solid], 0) if self.solid else np.full(self.lens.w*self.lens.h, np.inf)
        return self._first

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
def halt(shot, start, end):
    """The first moment that cannot be drawn, as when somebody walks off the ground, and why. None when the last frame can be."""
    good, bad, why = start, max(start, end-1/60), None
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


def look(shot, aspect, start=0., end=None):
    """Look through a shot, or through the part of it that a film shows. Gives `found`, a list as `watch` gives it, when there is something to say,
    and `looked` when it could not look as often as it wanted to."""
    end = shot.data["duration"] if end is None else end
    stop, out = halt(shot, start, end), {}
    if stop:                                          # a render would end there, so look at what comes before
        end, at, why = stop
        out["found"] = [finding("stops", at, f"The shot cannot be drawn from {at:.2f} s on, so a render stops there.", str(why)[:200].rstrip(".")+".")]
        if end-start < .1:
            return out
    length = end-start
    edges = [start, *[c["at"] for c in shot.data.get("cuts", []) if start < c["at"] < end], end]
    want = float(np.clip(round(length/EVERY), LEAST, MOST))
    t, looks, called = start, [], {}

    def see(time):
        now = Moment(shot, *shot.frame(time), aspect, time)
        facts, people, thing = now.facts()
        for k, one in now.things.items():
            called.setdefault(k, one.called)
        return dict(facts=facts, people=people, size={k: now.tall(now.things[k]) for k in {*people, thing}-{None}},
                    shown={k: len(q.dots) > 0 and now.cover(q, q.dots, .1*q.size)[0] < .98 for k, q in now.people.items()})
    try:
        see(t)                                        # what is needed once is read in
        began, t = perf_counter(), start+length*.5
        see(t)
        fit = BUDGET/(perf_counter()-began)
        can = min(want, fit)
        if can < 2:
            return {**out, "looked": f"Did not look for faults, because one moment of this scene takes {perf_counter()-began:.1f} s."}
        shots = [*zip(edges, edges[1:])]
        plan = np.repeat(range(len(shots)), [max(2, round(can*(b-a)/length)) for a, b in shots])
        if len(plan) > (most := int(min(MOST, fit))):                 # many cuts share the looks there are, and some shots go without
            plan = plan[np.linspace(0, len(plan)-1, most).round().astype(int)]
        parts = [(*shots[i], int(n)) for i, n in zip(*np.unique(plan, return_counts=True))]
        for i, (a, b, n) in enumerate(parts):
            for k in range(n):
                if looks and perf_counter()-began > 2*BUDGET:       # later moments took longer than the first
                    parts[i:] = [(a, a+(b-a)*k/n, k)] if k else []
                    break
                t = a+(b-a)*(k+.5)/n
                looks.append(dict(see(t), part=i, at=t))
        every = len(parts) == len(shots) and parts[-1][1] == end
        if found := said(shot, parts, looks, see, called, every):
            out["found"] = found+out.get("found", [])
    except Exception as problem:
        return {**out, "looked": f"Stopped looking at {clock(t)}: {str(problem)[:200]}"}
    if not every:
        out["looked"] = f"Looked at {len(looks)} moments{f' in {len(parts)} of {len(shots)} shots between cuts' if len(parts) < len(shots) else ''}, up to {clock(parts[-1][1])}. Faults in the rest can slip through."
    elif can < .5*want:
        out["looked"] = f"Only every {max((b-a)/n for a, b, n in parts):.2g} s, because this scene is heavy. Shorter faults can slip through."
    return out


def turning(key, out, within, see):
    """When something begins or ends, between a moment without it and one with it."""
    for _ in range(3):
        t = (out+within)/2
        out, within = (out, t) if key in see(t)["facts"] else (t, within)
    return (out+within)/2


def said(shot, parts, seen, see, called, every):
    """The sentences. `see` looks at one more moment, `called` has a name for everything and `every` says that no shot was left out."""
    found = []
    capital = lambda s: s[:1].upper()+s[1:] if s.startswith(("the ", "a ")) else s
    for i, (a, b, n) in enumerate(parts):
        mine, step = [s for s in seen if s["part"] == i], (b-a)/n
        for key in dict.fromkeys(k for s in mine for k in s["facts"]):
            kind, name = key[0], called.get(key[1])
            for x, y in runs(np.array([key in s["facts"] for s in mine])):
                t0, t1, whole = a+x*step, a+y*step, y-x == len(mine)
                lasts = min({"cut": 1, "feet": 60}.get(kind, .45), (.6 if kind in ("cut", "feet") else .4)*(b-a))
                if t1-t0+step < lasts:
                    continue
                if kind in ("hidden", "inside", "fills"):
                    t0 = turning(key, mine[x-1]["at"], mine[x]["at"], see) if x else a
                    t1 = turning(key, mine[y]["at"], mine[y-1]["at"], see) if y < len(mine) else b
                if t1-t0 < lasts and not whole:
                    continue                          # it passes
                facts = [s["facts"][key] for s in mine[x:y]]
                when = "for the whole shot" if whole and every and len(parts) == 1 else f"from {t0:.1f} to {t1:.1f} s"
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
                elif kind == "fills":
                    tell(f"{name} is right in front of the camera and fills the picture {when}.", f"Move the camera or {name}.")
                elif whole and every and len(mine) == len(seen) and not getattr(shot, "source", None):
                    tell("Nothing is in the picture for the whole shot.", "Turn the camera to the objects.")
    # What holds for the film as a whole.
    if every and not any(k[0] in ("inside", "fills", "nothing") for s in seen for k in s["facts"]):
        for name in dict.fromkeys(q for s in seen for q in s["shown"]):
            if not any(s["shown"].get(name) for s in seen) and not any(k[:2] == ("hidden", name) for s in seen for k in s["facts"]):
                name = called[name]
                found.append(finding("unseen", parts[0][0], f"{name} is never in the picture.", f"Turn the camera to {name}, or take {name} out."))
        for name in dict.fromkeys(q for s in seen for q in s["size"]):
            sizes = [s["size"][name] for s in seen if name in s["size"]]
            if len(sizes) == len(seen) and max(sizes) < (.04 if any(name in s["people"] for s in seen) else .02):
                found.append(finding("small", parts[0][0], f"{capital(called[name])} is tiny, at most {max(1, round(100*max(sizes)))}% of the picture, for the whole shot.", "Bring the camera closer or make its fov smaller."))
    return sorted(found, key=lambda f: f["at"])
