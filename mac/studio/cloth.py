"""Cloth and strands: particles, lengths, wind and bodies, stepped natively."""
import ctypes as ct
import sys
from contextlib import contextmanager
from contextvars import ContextVar
from copy import copy
from functools import cache
from pathlib import Path

import numpy as np
from ashen_core import Material
from scipy import sparse

from .crew import once
from .native import linux_build, linux_library
from .once import whole
from .schema import Problem
from .sculpt import Figure

LIBRARY = Path(__file__).resolve().parents[2] / ".build/ashen.dylib"
recordings = ContextVar("recordings", default=None)
PTR = ct.c_void_p
# What Linux compiles the first time it is needed: the sources, then the headers they use.
NATIVE = {"cloth": (("mac/metal/Cloth.cpp", "mac/metal/Fall.mm"), ("mac/metal/Contact.h", "mac/metal/Fall.h", "linux/native/simd/simd.h", "linux/native/dispatch/dispatch.h")),
          "sculpting": (("mac/metal/Clay.cpp", "linux/native/bend.cpp"), ("linux/native/simd/simd.h", "linux/native/dispatch/dispatch.h"))}


class _Step(ct.Structure):
    _fields_ = [(k, ct.c_size_t) for k in ("particles", "links", "faces", "bodies")] + \
               [(k, PTR) for k in ("position", "velocity", "freedom", "pin_from", "pin_to", "link", "rest",
                                   "give", "face", "body_from", "body_to")] + \
               [("wind", ct.c_float*3)] + \
               [(k, ct.c_float) for k in ("gust", "time", "seconds", "weight", "lift", "damping", "grip", "floor")] + \
               [("steps", ct.c_int), ("touch", PTR), ("seat_from", PTR), ("seat_to", PTR), ("rub", ct.c_float)]


class _Touch(ct.Structure):
    _fields_ = [(k, ct.c_size_t) for k in ("skin_points", "skin_faces")] + \
               [(k, PTR) for k in ("skin_from", "skin_to", "skin", "flat")] + \
               [(k, ct.c_float) for k in ("apart", "away", "slide")] + \
               [("every", ct.c_int), ("left", ct.c_uint32)]


def linux_status(name="cloth"):
    """Inspect prerequisites without compiling or loading native code."""
    try:
        _, _, target, compiler = linux_build(LIBRARY, name, NATIVE[name])
    except OSError:
        return {"status": "source_unavailable"}
    if target.is_file():
        return {"status": "cached"}
    if compiler:
        return {"status": "build_on_use", "compiler": Path(compiler).name}
    return {"status": "compiler_required"}


def _linux_library(name="cloth"):
    return linux_library(LIBRARY, name, NATIVE[name])


@cache
def library():
    path = _linux_library() if sys.platform == "linux" else LIBRARY
    if not path.exists():
        raise RuntimeError("Cloth needs the Mac renderer. Run ./run.sh setup on an Apple Silicon Mac")
    return ct.CDLL(str(path))


@cache
def _native(touch):
    """On Linux only contact searches take extra cores."""
    from .threads import Library
    lib = library()
    call = (Library(lib._name) if touch and sys.platform == "linux" else lib).ashen_cloth
    call.argtypes, call.restype = [ct.POINTER(_Step)], None
    return call


def rows(value, wide, count, name, message):
    """A fresh array the native side can read `count` whole rows of. It keeps what it had when the caller changes theirs."""
    a = np.array(value, "f4")
    if a.size % wide or count is not None and a.size != count*wide: raise Problem(name, message)
    return a.reshape(-1, wide)


@contextmanager
def recording(counts):
    token = recordings.set(counts)
    try:
        yield
    finally:
        recordings.reset(token)


class Cloth:
    """A sheet or a bundle of strands.

    freedom is 1 for a free particle and 0 for one that follows its pin.
    links are pairs, give is their compliance: 0 never stretches. faces catch
    the wind. weight is kilograms per particle. bodies passed to step() are
    tapered capsules: ax ay az radius bx by bz radius. Capsules correspond
    by row across steps. Append or remove rows at the end to vary the count.

    apart keeps layers of a sheet with faces that many metres from each other,
    so it folds and never passes through itself. Start it without crossings.
    skin is the triangles of a closed body, counterclockwise from outside. Give
    its points to step() as skin and the cloth stays away metres off it.
    seat is a body right under the pins: for each particle the way out of it and
    how many metres past its pin it may go in.
    slide is the friction of both. snug shortens each link to that share of
    its length, for elastic: see rib(). rub, up to .25, is the friction between
    the threads of a sheet with faces. left counts what a step could not part.
    """

    def __init__(self, points, links, *, faces=None, freedom=None, give=0, weight=2e-4, lift=1.,
                 damping=.6, grip=.3, gust=.35, floor=-1e9, snug=1., apart=0, skin=None, away=.003, slide=.3, rub=0.):
        self.p = np.array(points, "f4", order="C")
        self.v = np.zeros_like(self.p)
        if self.p.ndim != 2 or self.p.shape[1] != 3: raise Problem("cloth.points", "Give particles as N rows of x, y, z")
        self.links = np.ascontiguousarray(links, "u4").reshape(-1, 2)
        self.faces = np.zeros((0, 3), "u4") if faces is None else np.ascontiguousarray(faces, "u4").reshape(-1, 3)
        if max(self.links.max(initial=0), self.faces.max(initial=0)) >= len(self.p): raise Problem("cloth.links", f"Links and faces count particles from 0 to {len(self.p)-1}")
        self.freedom = np.ones(len(self.p), "f4") if freedom is None else rows(freedom, 1, len(self.p), "cloth.freedom", f"Give one number for each of the {len(self.p)} particles").ravel()
        self.give = np.broadcast_to(np.float32(give), len(self.links)).copy()
        self.rest = np.linalg.norm(self.p[self.links[:, 0]]-self.p[self.links[:, 1]], axis=1).astype("f4")
        if np.any(np.asarray(snug) != 1): self.rest *= np.broadcast_to(np.float32(snug), len(self.links))
        self.flat, self.apart, self.away, self.slide, self.left = self.p.copy(), apart, away, slide, 0
        self.skin = np.zeros((0, 3), "u4") if skin is None else np.ascontiguousarray(skin, "u4").reshape(-1, 3)
        if apart > 0 and not len(self.faces): raise Problem("cloth.apart", "Only a sheet with faces can keep its layers apart")
        if not all(np.isfinite(x) and x >= 0 for x in (apart, away, slide)): raise Problem("cloth.apart", "apart, away and slide are numbers from 0 up")
        if (apart > 0 or len(self.skin)) and not np.isfinite(self.p).all(): raise Problem("cloth.points", "Every particle needs a place")
        self.weight, self.lift, self.damping, self.grip, self.gust, self.floor, self.rub = weight, lift, damping, grip, gust, floor, rub
        self.pins, self.bodies, self.body, self.seat = self.p.copy(), None, None, None

    def step(self, time, seconds, *, pins=None, bodies=None, skin=None, seat=None, wind=(0, 0, 0), steps=24):
        pins = self.pins if pins is None else rows(pins, 3, len(self.p), "cloth.pins", f"Give a pin of x, y, z for each of the {len(self.p)} particles")
        bodies = rows(() if bodies is None else bodies, 8, None, "cloth.bodies", "A capsule is eight numbers: ax, ay, az, radius, bx, by, bz, radius")
        before = bodies if self.bodies is None else self.bodies
        if len(before) < len(bodies): before = np.concatenate((before, bodies[len(before):]))      # one that joins has not moved
        at = lambda a: a.ctypes.data
        touch = None
        if self.apart > 0 or len(self.skin):
            if not seconds > 0: raise Problem("cloth.seconds", "A step that keeps cloth apart takes longer than nothing")
            count = int(self.skin.max())+1 if len(self.skin) else 0
            if count and skin is None and self.body is None: raise Problem("cloth.skin", "Give the points of the skin to every step")
            body = np.zeros((0, 3), "f4") if not count else self.body if skin is None else rows(skin, 3, None, "cloth.skin", "Give x, y, z for each point of the skin")
            if len(body) < count: raise Problem("cloth.skin", f"The skin has {len(body)} points, and its triangles name number {count-1}. They count from 0")
            if self.body is not None and len(self.body) != len(body): raise Problem("cloth.skin", f"The skin had {len(self.body)} points in the step before and has {len(body)} now")
            if not np.isfinite(body).all(): raise Problem("cloth.skin", "Every point of the skin needs a place")
            was = body if self.body is None else self.body
            touch = _Touch(len(body), len(self.skin), at(was), at(body), at(self.skin), at(self.flat), self.apart, self.away, self.slide, 4, 0)
        if seat is not None: seat = rows(seat, 4, len(self.p), "cloth.seat", f"Give the way out and the room for each of the {len(self.p)} particles")
        s = _Step(len(self.p), len(self.links), len(self.faces), len(bodies), at(self.p), at(self.v),
                  at(self.freedom), at(self.pins), at(pins), at(self.links), at(self.rest), at(self.give),
                  at(self.faces), at(before), at(bodies), (ct.c_float*3)(*wind), self.gust, time, seconds,
                  self.weight, self.lift, self.damping, self.grip, self.floor, steps, None if touch is None else ct.addressof(touch),
                  *((None, None) if seat is None else (at(seat if self.seat is None else self.seat), at(seat))), self.rub)
        _native(touch is not None)(ct.byref(s))
        if touch is not None: self.body, self.left = body, touch.left
        self.pins, self.bodies, self.seat = pins, bodies, seat
        if not np.isfinite(self.p).all(): raise ValueError("The cloth came apart. Use more steps or a gentler wind")
        return self.p

    def moving(self):
        """Only positions and speeds are written in place by a step."""
        c = copy(self); c.p, c.v = self.p.copy(), self.v.copy()
        return c

    def record(self, seconds, *, wind=(0, 0, 0), pins=None, bodies=None, skin=None, rate=60, steps=24, settle=1.):
        """Run the whole motion once and return a function of time.

        wind, pins, bodies and skin are values or functions of time, asked for before the
        cloth moves, so they cannot follow the cloth itself. Use step for that. The cloth first
        moves for `settle` seconds under the opening conditions. The recording
        uses evenly spaced intervals at least as frequent as `rate`, including
        the exact end time. Poses outside the recording hold the nearest end.
        """
        if seconds < 0 or rate <= 0 or settle < 0: raise ValueError("Cloth needs a positive rate and nonnegative duration and settle time")
        intervals, first = int(np.ceil(seconds*rate)), round(settle*rate)
        if (asked := recordings.get()) is not None:
            # Check the inputs at the requested moments without solving the stretches between them.
            asked.append((first+intervals+30)//30)
            def pose(t):
                t = min(seconds, max(0., t))
                values = dict(wind=wind, pins=pins, bodies=bodies, skin=skin)
                return self.moving().step(t, 1/rate, steps=steps, **{k:f(t) if callable(f) else f for k,f in values.items()})
            return pose
        playback = intervals/seconds if seconds else rate
        fixed, changes, run = {}, {}, copy(self)
        run.pins = self.pins.copy()
        if self.body is not None: run.body = self.body.copy()
        for k, v in dict(pins=pins, bodies=bodies, skin=skin, wind=wind).items(): (changes if callable(v) else fixed)[k] = v
        poses = [] if first else [run.p.copy()]
        for n in range(-first, intervals+1, 30):          # whoever draws the film solves each stretch once, for all
            motion = []
            for i in range(n, min(n+30, intervals+1)):
                hz = playback if i > 0 else rate
                t = seconds if i == intervals else max(i, 0)/hz
                motion.append((i/hz, 1/hz, {k: None if (a := f(t)) is None else np.array(a, "f4") for k, f in changes.items()}))      # a shot can write into the same array again
            some, state = whole(solved, run, steps, fixed, motion, local=once)
            run = copy(self)
            vars(run).update(state)
            # Keep views into the mapped stretches, including across the ends of a cubic segment.
            poses.extend(some[max(-1-n, 0):])
        poses.append(poses[-1])
        self.p[:], self.v[:] = state["p"], state["v"]      # who holds these arrays goes on seeing this cloth
        vars(self).update({k: v.copy() if isinstance(v, np.ndarray) else v for k, v in state.items() if k not in ("p", "v")})
        return lambda t: between(poses, intervals+1 if t >= seconds else t*playback+1)


def solved(cloth, steps, fixed, motion):
    """Every pose of one stretch, and the cloth as it leaves off."""
    c = cloth.moving()
    poses = np.stack([c.step(time, dt, steps=steps, **fixed, **changes).copy() for time, dt, changes in motion])
    return poses, {k: vars(c)[k] for k in ("p", "v", "pins", "bodies", "body", "left")}


def between(frames, x):
    """A smooth pose at any fractional frame, for any shutter position."""
    if x >= len(frames)-2:
        return frames[-2].copy()
    if x <= 1:
        return frames[1].copy()
    i, u = int(x), float(x-int(x))
    a, b, c, d = frames[i-1:i+3]
    return b+.5*u*(c-a+u*(2*a-5*b+4*c-d+u*(3*(b-c)+d-a)))


def weave(points, quads, *, stretch=1e-8, shear=3e-7, bend=9e-6):
    """Links and compliance for a sheet of quads. Lower is stiffer."""
    p, q = np.asarray(points, float), np.asarray(quads)
    links, give = whole(woven, p, q, stretch, shear, bend)
    return tuple(a if a.flags.writeable else a.copy() for a in (links, give))


def woven(p, q, stretch, shear, bend):
    edges = np.unique(np.sort(np.stack((q, np.roll(q, -1, 1)), 2).reshape(-1, 2), 1), axis=0)
    diagonal = np.concatenate((q[:, [0, 2]], q[:, [1, 3]]))
    both = np.concatenate((edges, edges[:, ::-1]))
    near = sparse.csr_matrix((np.ones(len(both)), both.T), (len(p),)*2)
    span = sparse.csr_matrix((np.linalg.norm(p[both[:, 0]]-p[both[:, 1]], axis=1), both.T), near.shape)
    two = sparse.triu(near @ near, 1).tocoo()
    far = np.column_stack((two.row, two.col))
    # Only straight across a particle, never around a corner. There a quad has them both, or it is far shorter than along the edges.
    way = np.asarray((near @ span+span @ near)[two.row, two.col]).ravel()/two.data
    across = sparse.csr_matrix((np.ones(2*len(diagonal)), np.concatenate((diagonal, diagonal[:, ::-1])).T), near.shape)
    corner = np.asarray(across[two.row, two.col]).ravel() > 0
    far = far[~corner & (np.linalg.norm(p[far[:, 0]]-p[far[:, 1]], axis=1) > .875*way)]
    links = np.concatenate((edges, diagonal, far))
    give = np.repeat((stretch, shear, bend), (len(edges), len(diagonal), len(far)))
    order = np.random.default_rng(0).permutation(len(links))
    return links[order], give[order]


def rib(links, give, band, *, snug=.9, stretch=2e-5):
    """Elastic for a hem or a cuff. band says of each particle whether it belongs. Returns give and snug for Cloth.

    Links inside the band pull together to the share snug of their length and stretch further than the cloth around them."""
    inside = np.asarray(band, bool)[np.asarray(links)].all(1)
    return np.where(inside, stretch, give), np.where(inside, snug, 1.)


def sheet(width, height, columns, rows):
    """A flat panel in XZ, hanging down from z=0. Returns points and quads."""
    x, z = np.meshgrid(np.linspace(-width/2, width/2, columns), -np.linspace(0, height, rows))
    ids = np.arange(rows*columns).reshape(rows, columns)
    quads = np.stack((ids[:-1, :-1], ids[1:, :-1], ids[1:, 1:], ids[:-1, 1:]), -1).reshape(-1, 4)
    return np.column_stack((x.ravel(), 0*x.ravel(), z.ravel())), quads


def triangles(quads):
    q = np.asarray(quads)
    return np.concatenate((q[:, [0, 1, 2]], q[:, [0, 2, 3]]))


class Fabric:
    """Turns coarse particles into a smooth two-sided mesh with real thickness."""

    def __init__(self, quads, count, *, rounds=2, thickness=.003):
        self.thickness = thickness
        self.smooth, self.tri, self.spread, self.a, self.b, self.corners = whole(Fabric.tables, quads, count, rounds)

    @staticmethod
    def tables(quads, count, rounds):
        smooth = sparse.identity(count, "f4", "csr")
        for _ in range(rounds):
            w, quads = subdivide(quads, smooth.shape[0])
            smooth = (w @ smooth).tocsr()
        n, t = smooth.shape[0], triangles(quads)
        spread = sparse.csr_matrix((np.ones(3*len(t), "f4"), (t.T.reshape(-1), np.tile(np.arange(len(t)), 3))), (n, len(t)))
        e = np.stack((quads, np.roll(quads, -1, 1)), 2).reshape(-1, 2)
        _, first, uses = np.unique(np.sort(e, 1), axis=0, return_index=True, return_counts=True)
        a, b = e[first[uses == 1]].T
        m = len(a)
        s = 2*n+np.arange(m)
        corners = np.concatenate((t.reshape(-1), (t[:, ::-1]+n).reshape(-1),
                                  np.stack((s, s+2*m, s+m, s+m, s+2*m, s+3*m), 1).reshape(-1))).astype("u4")
        return smooth, t, spread, a, b, corners

    def mesh(self, points, color, *, roughness=.85, metallic=0):
        """color is hex or linear RGB. The mesh carries its own finish, so give it here and not to s.add."""
        color = Material(color).linear_rgb() if isinstance(color, str) else color
        unit = lambda v: v/np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
        p, t, a, b = self.smooth @ np.asarray(points, "f4"), self.tri, self.a, self.b
        origin = p[t[:, 0]]
        edges = p[t[:, 1]]-origin, p[t[:, 2]]-origin
        del origin
        n = unit(self.spread @ np.cross(*edges))
        del edges
        offset = n*self.thickness/2
        out, back = p+offset, p-offset
        del offset
        side = unit(np.cross(p[b]-p[a], n[a]+n[b]))
        points = np.concatenate((out, back, out[a], back[a], out[b], back[b]))
        surface = np.zeros((len(points), 6), "f4")
        surface[:, :3], surface[:, 3], surface[:, 4] = color, roughness, metallic
        return Figure(points, np.concatenate((n, -n, side, side, side, side)), surface, self.corners)


def subdivide(quads, count):
    """One Catmull-Clark round as a sparse matrix, plus the finer quads."""
    q = np.asarray(quads)
    f = len(q)
    e = np.sort(np.stack((q, np.roll(q, -1, 1)), 2).reshape(-1, 2), 1)
    edges, which, uses = np.unique(e, axis=0, return_inverse=True, return_counts=True)
    which = which.reshape(-1)
    m, side = len(edges), np.repeat(np.arange(f), 4)
    F = sparse.csr_matrix((np.full(4*f, .25), (side, q.reshape(-1))), (f, count))
    mid = sparse.csr_matrix((np.full(2*m, .5), (np.repeat(np.arange(m), 2), edges.reshape(-1))), (m, count))
    rim = uses == 1
    touch = sparse.csr_matrix((np.ones(4*f), (which, side)), (m, f))
    E = sparse.diags(np.where(rim, 1., .5)) @ mid + sparse.diags(np.where(rim, 0., .25)) @ touch @ F
    # Interior points: (F + 2R + (n-3)P)/n. A hem only listens to itself.
    vf = sparse.csr_matrix((np.ones(4*f), (q.reshape(-1), side)), (count, f))
    ve = sparse.csr_matrix((np.ones(2*m), (edges.reshape(-1), np.repeat(np.arange(m), 2))), (count, m))
    n = np.maximum(np.asarray(vf.sum(1)).ravel(), 1)
    inner = sparse.diags(1/n) @ (sparse.diags(1/n) @ vf @ F) + sparse.diags(2/n) @ (sparse.diags(1/n) @ ve @ mid) \
        + sparse.diags((n-3)/n)
    hem = np.zeros(count, bool)
    hem[edges[rim].reshape(-1)] = True
    k = np.maximum(np.asarray((ve @ sparse.diags(rim*1.)).sum(1)).ravel(), 1)
    outer = sparse.diags(.5*np.ones(count)) + sparse.diags(.5/k) @ ve @ sparse.diags(rim*1.) @ mid
    V = sparse.diags(1.-hem) @ inner + sparse.diags(hem*1.) @ outer
    W = sparse.vstack((V, E, F)).tocsr().astype("f4")
    ei = count+which.reshape(f, 4)
    c = count+m+np.arange(f)
    fine = np.stack([np.stack((q[:, k], ei[:, k], c, ei[:, k-1]), 1) for k in range(4)], 1).reshape(-1, 4)
    return W, fine


def surface_nets(field, low, high, step):
    """Quads on the zero level of field(points). Vertices settle on the surface."""
    axes = [np.arange(a, b+step, step) for a, b in zip(low, high)]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), -1)
    d = field(grid.reshape(-1, 3)).reshape(grid.shape[:3])
    corners = np.stack([d[i:d.shape[0]-1+i, j:d.shape[1]-1+j, k:d.shape[2]-1+k] for i, j, k in np.ndindex(2, 2, 2)], -1)
    inside = corners < 0
    live = inside.any(-1) & ~inside.all(-1)
    ids = np.full(live.shape, -1)
    ids[live] = np.arange(live.sum())
    p = grid[:-1, :-1, :-1][live]+step/2
    for _ in range(12):
        g = np.stack([field(p+e)-field(p-e) for e in np.eye(3)*step*.2], 1)
        g /= np.linalg.norm(g, axis=1, keepdims=True)
        p = p-np.clip(field(p), -step/2, step/2)[:, None]*g
    quads = []
    for ax in range(3):
        a, b = np.moveaxis(d, ax, 0)[:-1], np.moveaxis(d, ax, 0)[1:]
        cross = np.argwhere((a < 0) != (b < 0))
        u, v = [k for k in range(3) if k != ax]
        cross = cross[(cross[:, 1] > 0) & (cross[:, 2] > 0) & (cross[:, 1] < d.shape[u]-1) & (cross[:, 2] < d.shape[v]-1)]
        cell = np.zeros((len(cross), 4, 3), int)
        cell[:, :, ax] = cross[:, :1]
        for k, (du, dv) in enumerate(((-1, -1), (0, -1), (0, 0), (-1, 0))):
            cell[:, k, u], cell[:, k, v] = cross[:, 1]+du, cross[:, 2]+dv
        q = ids[cell[..., 0], cell[..., 1], cell[..., 2]]
        out = a[tuple(cross.T)] < 0
        out = out != (ax == 1)
        q[~out] = q[~out][:, ::-1]
        quads.append(q)
    return p, np.concatenate(quads)
