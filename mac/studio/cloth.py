"""Cloth and strands: particles, lengths, wind and bodies, stepped natively."""
import ctypes as ct
from functools import cache
from pathlib import Path
import sys

import numpy as np
from scipy import sparse

from .sculpt import Figure

LIBRARY = Path(__file__).resolve().parents[2] / (".build/ashen.dylib" if sys.platform == "darwin" else ".build/libashen_linux.so")
PTR = ct.c_void_p


class _Step(ct.Structure):
    _fields_ = [(k, ct.c_size_t) for k in ("particles", "links", "faces", "bodies")] + \
               [(k, PTR) for k in ("position", "velocity", "freedom", "pin_from", "pin_to", "link", "rest",
                                   "give", "face", "body_from", "body_to")] + \
               [("wind", ct.c_float*3)] + \
               [(k, ct.c_float) for k in ("gust", "time", "seconds", "weight", "lift", "damping", "grip", "floor")] + \
               [("steps", ct.c_int)]


@cache
def _native():
    if not LIBRARY.exists():
        raise RuntimeError("Native cloth library is missing. Run ./run.sh setup first")
    call = ct.CDLL(str(LIBRARY)).ashen_cloth
    call.argtypes, call.restype = [ct.POINTER(_Step)], None
    return call


class Cloth:
    """A sheet or a bundle of strands.

    freedom is 1 for a free particle and 0 for one that follows its pin.
    links are pairs, give is their compliance: 0 never stretches. faces catch
    the wind. weight is kilograms per particle. bodies passed to step() are
    tapered capsules: ax ay az radius bx by bz radius.
    """

    def __init__(self, points, links, *, faces=None, freedom=None, give=0, weight=2e-4, lift=1.,
                 damping=.6, grip=.3, gust=.35, floor=-1e9):
        self.p = np.array(points, "f4", order="C")
        self.v = np.zeros_like(self.p)
        self.links = np.ascontiguousarray(links, "u4")
        self.faces = np.zeros((0, 3), "u4") if faces is None else np.ascontiguousarray(faces, "u4")
        self.freedom = np.ones(len(self.p), "f4") if freedom is None else np.ascontiguousarray(freedom, "f4")
        self.give = np.ascontiguousarray(np.broadcast_to(np.float32(give), len(self.links)))
        self.rest = np.linalg.norm(self.p[self.links[:, 0]]-self.p[self.links[:, 1]], axis=1).astype("f4")
        self.weight, self.lift, self.damping, self.grip, self.gust, self.floor = weight, lift, damping, grip, gust, floor
        self.pins, self.bodies = self.p.copy(), None

    def step(self, time, seconds, *, pins=None, bodies=None, wind=(0, 0, 0), steps=24):
        pins = self.pins if pins is None else np.ascontiguousarray(pins, "f4")
        bodies = np.zeros((0, 8), "f4") if bodies is None else np.ascontiguousarray(bodies, "f4")
        before = bodies if self.bodies is None else self.bodies
        at = lambda a: a.ctypes.data
        s = _Step(len(self.p), len(self.links), len(self.faces), len(bodies), at(self.p), at(self.v),
                  at(self.freedom), at(self.pins), at(pins), at(self.links), at(self.rest), at(self.give),
                  at(self.faces), at(before), at(bodies), (ct.c_float*3)(*wind), self.gust, time, seconds,
                  self.weight, self.lift, self.damping, self.grip, self.floor, steps)
        _native()(ct.byref(s))
        self.pins, self.bodies = pins, bodies
        if not np.isfinite(self.p).all():
            raise ValueError("The cloth came apart. Use more steps or a gentler wind")
        return self.p


    def record(self, seconds, *, wind=(0, 0, 0), pins=None, bodies=None, rate=60, steps=24, settle=1.):
        """Run the whole motion once and return a function of time.

        wind, pins and bodies are values or functions of time. The cloth first
        moves for `settle` seconds under the opening conditions.
        """
        at = lambda value, t: value(t) if callable(value) else value
        first = round(settle*rate)
        frames = np.empty((round(seconds*rate)+3, len(self.p), 3), "f4")
        for i in range(-first, len(frames)-1):
            t = max(i, 0)/rate
            p = self.step(i/rate, 1/rate, pins=at(pins, t), bodies=at(bodies, t), wind=at(wind, t), steps=steps)
            if i >= -1:
                frames[i+1] = p
        return lambda t: between(frames, t*rate+1)


def between(frames, x):
    """A smooth pose at any fractional frame, for any shutter position."""
    x = np.clip(x, 1, len(frames)-2.001)
    i, u = int(x), float(x-int(x))
    a, b, c, d = frames[i-1:i+3]
    return b+.5*u*(c-a+u*(2*a-5*b+4*c-d+u*(3*(b-c)+d-a)))


def weave(points, quads, *, stretch=1e-8, shear=3e-7, bend=9e-6):
    """Links and compliance for a sheet of quads. Lower is stiffer."""
    p, q = np.asarray(points, float), np.asarray(quads)
    edges = np.unique(np.sort(np.stack((q, np.roll(q, -1, 1)), 2).reshape(-1, 2), 1), axis=0)
    diagonal = np.concatenate((q[:, [0, 2]], q[:, [1, 3]]))
    both = np.concatenate((edges, edges[:, ::-1]))
    near = sparse.csr_matrix((np.ones(len(both)), both.T), (len(p),)*2)
    two = sparse.triu(near @ near, 1).tocoo()
    far = np.column_stack((two.row, two.col))
    # Only straight across a particle, never around a corner.
    span = np.linalg.norm(p[edges[:, 0]]-p[edges[:, 1]], axis=1).mean()
    far = far[np.linalg.norm(p[far[:, 0]]-p[far[:, 1]], axis=1) > 1.75*span]
    links = np.concatenate((edges, diagonal, far))
    give = np.repeat((stretch, shear, bend), (len(edges), len(diagonal), len(far)))
    order = np.random.default_rng(0).permutation(len(links))
    return links[order], give[order]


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
        self.smooth = sparse.identity(count, "f4", "csr")
        for _ in range(rounds):
            w, quads = subdivide(quads, self.smooth.shape[0])
            self.smooth = (w @ self.smooth).tocsr()
        n, t = self.smooth.shape[0], triangles(quads)
        self.tri = t
        self.spread = sparse.csr_matrix((np.ones(3*len(t), "f4"), (t.T.reshape(-1), np.tile(np.arange(len(t)), 3))), (n, len(t)))
        e = np.stack((quads, np.roll(quads, -1, 1)), 2).reshape(-1, 2)
        _, first, uses = np.unique(np.sort(e, 1), axis=0, return_index=True, return_counts=True)
        self.a, self.b = e[first[uses == 1]].T
        m = len(self.a)
        s = 2*n+np.arange(m)
        self.corners = np.concatenate((t.reshape(-1), (t[:, ::-1]+n).reshape(-1),
                                       np.stack((s, s+2*m, s+m, s+m, s+2*m, s+3*m), 1).reshape(-1))).astype("u4")

    def mesh(self, points, color):
        """color is linear RGB."""
        unit = lambda v: v/np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
        p, t, a, b = self.smooth @ np.asarray(points, "f4"), self.tri, self.a, self.b
        n = unit(self.spread @ np.cross(p[t[:, 1]]-p[t[:, 0]], p[t[:, 2]]-p[t[:, 0]]))
        out, back = p+n*self.thickness/2, p-n*self.thickness/2
        side = unit(np.cross(p[b]-p[a], n[a]+n[b]))
        points = np.concatenate((out, back, out[a], back[a], out[b], back[b]))
        surface = np.zeros((len(points), 6), "f4")
        surface[:, :3], surface[:, 3] = color, .85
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
