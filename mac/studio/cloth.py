"""Cloth and strands: particles, lengths, wind and bodies, stepped natively."""
import ctypes as ct
import sys
from functools import cache
from pathlib import Path

import numpy as np
from ashen_core import Material
from scipy import sparse

from .schema import Problem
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


def _compilers():
    """The compiler ASHEN_CXX asks for, the default (g++, else clang++), and the request itself.

    ASHEN_CXX is auto or default (the default compiler), gcc, clang, ftlc or a compiler's path, as for
    linux/run.sh. A request that is missing or fails falls back to the default when cloth is built."""
    import os
    import shutil

    default = shutil.which("g++") or shutil.which("clang++")
    want = os.environ.get("ASHEN_CXX", "").strip()
    if want in ("", "auto", "default"):
        return None, default, ""
    return shutil.which({"gcc": "g++", "clang": "clang++"}.get(want, want)), default, want


def _linux_build():
    """Resolve the same inputs and cache key for discovery and compilation."""
    import hashlib
    import platform

    root = LIBRARY.parents[1]
    source = root / "mac/metal/Cloth.cpp"
    include = root / "linux/native"
    header = include / "simd/simd.h"
    chosen, default, want = _compilers()
    key = hashlib.sha256(source.read_bytes() + header.read_bytes() + (f"compiler={want}".encode() if want else b"")).hexdigest()[:16]
    target = LIBRARY.parent / f"cloth-{platform.machine()}-{key}.so"
    return source, include, target, chosen or default


def linux_status():
    """Inspect prerequisites without compiling or loading native code."""
    try:
        _, _, target, compiler = _linux_build()
    except OSError:
        return {"status": "source_unavailable"}
    if target.is_file():
        return {"status": "cached"}
    if compiler:
        return {"status": "build_on_use", "compiler": Path(compiler).name}
    return {"status": "compiler_required"}


def _linux_library():
    """Compile only when a shot first steps cloth. Other Studio tools share LIBRARY."""
    import subprocess
    import tempfile

    source, include, target, compiler = _linux_build()
    if not target.is_file():
        if not compiler:
            raise RuntimeError("Linux cloth needs a C++17 compiler. Install g++ or clang++ and retry")
        target.parent.mkdir(parents=True, exist_ok=True)
        # Concurrent shots must never open a partially linked library.
        with tempfile.TemporaryDirectory(dir=target.parent) as work:
            output = Path(work) / "cloth.so"
            command = lambda cxx: [cxx, "-std=c++17", "-O3", "-fPIC", "-shared", "-I", include, source, "-o", output]
            build = subprocess.run(command(compiler), capture_output=True, text=True)
            _, default, want = _compilers()
            if build.returncode and want and default and default != compiler:
                # FTLC, for one, writes executables only. The default compiler always builds what it did before.
                print(f"ASHEN_CXX={want} could not build Linux cloth. Building with {Path(default).name} instead.",
                      file=sys.stderr)
                compiler, build = default, subprocess.run(command(default), capture_output=True, text=True)
            if build.returncode:
                raise RuntimeError(f"Could not build Linux cloth with {compiler}. {build.stderr.strip()}")
            output.replace(target)
    return target


@cache
def _native():
    library = _linux_library() if sys.platform == "linux" else LIBRARY
    if not library.exists():
        raise RuntimeError("Cloth needs the Mac renderer. Run ./run.sh setup on an Apple Silicon Mac")
    call = ct.CDLL(str(library)).ashen_cloth
    call.argtypes, call.restype = [ct.POINTER(_Step)], None
    return call


def rows(value, wide, count, name, message):
    """A fresh array the native side can read `count` whole rows of. It keeps what it had when the caller changes theirs."""
    a = np.array(value, "f4")
    if a.size % wide or count is not None and a.size != count*wide:
        raise Problem(name, message)
    return a.reshape(-1, wide)


class Cloth:
    """A sheet or a bundle of strands.

    freedom is 1 for a free particle and 0 for one that follows its pin.
    links are pairs, give is their compliance: 0 never stretches. faces catch
    the wind. weight is kilograms per particle. bodies passed to step() are
    tapered capsules: ax ay az radius bx by bz radius. Capsules correspond
    by row across steps. Append or remove rows at the end to vary the count.
    """

    def __init__(self, points, links, *, faces=None, freedom=None, give=0, weight=2e-4, lift=1.,
                 damping=.6, grip=.3, gust=.35, floor=-1e9):
        self.p = np.array(points, "f4", order="C")
        self.v = np.zeros_like(self.p)
        if self.p.ndim != 2 or self.p.shape[1] != 3:
            raise Problem("cloth.points", "Give particles as N rows of x, y, z")
        self.links = np.ascontiguousarray(links, "u4").reshape(-1, 2)
        self.faces = np.zeros((0, 3), "u4") if faces is None else np.ascontiguousarray(faces, "u4").reshape(-1, 3)
        if max(self.links.max(initial=0), self.faces.max(initial=0)) >= len(self.p):
            raise Problem("cloth.links", f"Links and faces count particles from 0 to {len(self.p)-1}")
        self.freedom = np.ones(len(self.p), "f4") if freedom is None else rows(freedom, 1, len(self.p), "cloth.freedom", f"Give one number for each of the {len(self.p)} particles").ravel()
        self.give = np.ascontiguousarray(np.broadcast_to(np.float32(give), len(self.links)))
        self.rest = np.linalg.norm(self.p[self.links[:, 0]]-self.p[self.links[:, 1]], axis=1).astype("f4")
        self.weight, self.lift, self.damping, self.grip, self.gust, self.floor = weight, lift, damping, grip, gust, floor
        self.pins, self.bodies = self.p.copy(), None

    def step(self, time, seconds, *, pins=None, bodies=None, wind=(0, 0, 0), steps=24):
        pins = self.pins if pins is None else rows(pins, 3, len(self.p), "cloth.pins", f"Give a pin of x, y, z for each of the {len(self.p)} particles")
        bodies = rows(() if bodies is None else bodies, 8, None, "cloth.bodies", "A capsule is eight numbers: ax, ay, az, radius, bx, by, bz, radius")
        before = bodies if self.bodies is None else self.bodies
        if len(before) < len(bodies):                              # they match by row, and one that joins has not moved
            before = np.concatenate((before, bodies[len(before):]))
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
        moves for `settle` seconds under the opening conditions. The recording
        uses evenly spaced intervals at least as frequent as `rate`, including
        the exact end time. Poses outside the recording hold the nearest end.
        """
        at = lambda value, t: value(t) if callable(value) else value
        if seconds < 0 or rate <= 0 or settle < 0:
            raise ValueError("Cloth needs a positive rate and nonnegative duration and settle time")
        # Fit whole, evenly spaced steps to the requested duration so
        # short takes have an endpoint and callbacks never run past it.
        intervals = int(np.ceil(seconds*rate))
        playback = intervals / seconds if seconds else rate
        first = round(settle*rate)
        frames = np.empty((intervals+3, len(self.p), 3), "f4")
        if not first:
            frames[0] = self.p
        for i in range(-first, intervals+1):
            hz = playback if i > 0 else rate
            t = seconds if i == intervals else max(i, 0)/hz
            p = self.step(i/hz, 1/hz, pins=at(pins, t), bodies=at(bodies, t), wind=at(wind, t), steps=steps)
            if i >= -1:
                frames[i+1] = p
        frames[-1] = frames[-2]  # Hold the last pose for the final cubic segment.
        return lambda t: between(frames, intervals+1 if t >= seconds else t*playback+1)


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

    def mesh(self, points, color, *, roughness=.85, metallic=0):
        """color is hex or linear RGB. The mesh carries its own finish, so give it here and not to s.add."""
        color = Material(color).linear_rgb() if isinstance(color, str) else color
        unit = lambda v: v/np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
        p, t, a, b = self.smooth @ np.asarray(points, "f4"), self.tri, self.a, self.b
        n = unit(self.spread @ np.cross(p[t[:, 1]]-p[t[:, 0]], p[t[:, 2]]-p[t[:, 0]]))
        out, back = p+n*self.thickness/2, p-n*self.thickness/2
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
