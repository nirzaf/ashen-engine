"""Procedural triangle patches in millimetres. Local +Z is up, the face looks down -Y."""
from functools import lru_cache

import numpy as np
import scipy

from ashen_core import Material, Mesh

# The negative grain channel selects a built-in surface in Core.metal. The other
# two finish components carry continuous local coordinates for the shader.
SKIN, LIP, HAIR, EYE, FABRIC, LEATHER, INK = range(-1, -8, -1)
DETAIL_EYE = -10


def eye_surface(kind):
    """Both generations of eyes store iris coordinates in the two finish channels."""
    return (np.round(kind) == EYE) | (np.abs(kind-DETAIL_EYE) < .45)


def eye_frame(surface, corners, normals):
    """Each ball names its pole and two sides of its iris. Metal reads them after the eye has turned."""
    from .bones import lumps
    ball = lumps(corners, len(surface))
    count = ball.max()+1
    uv = surface[:, 3:5]
    def nearest(cost):
        best = np.full(count, np.inf)
        np.minimum.at(best, ball, cost)
        i = np.flatnonzero(cost == best[ball])
        at = np.full(count, len(ball), int)
        np.minimum.at(at, ball[i], i)
        return at[ball]
    pole = nearest((uv*uv).sum(1))
    # The back of a portrait eye has the same coordinates as its front.
    back = (normals*normals[pole]).sum(1) < 0
    def side(x): return nearest(np.where(back, np.inf, (uv[:, 0]-x)**2+uv[:, 1]**2))
    refs = np.column_stack((pole, side(-1), side(1)))
    ink = np.concatenate((surface.ravel(), refs.ravel()), dtype="f4").reshape(-1, 9)
    ink.flags.writeable = False
    return ink


@lru_cache(maxsize=128)
def pigment(hexcode):
    return Material(hexcode).linear_rgb().astype("f4")


def norm(a):
    return a / np.maximum(1e-14, np.linalg.norm(a, axis=-1, keepdims=True))


def rotate(x=0, y=0, z=0):
    sx, sy, sz = np.sin(np.radians([x, y, z]))
    cx, cy, cz = np.cos(np.radians([x, y, z]))
    return np.array(((cz*cy, cz*sy*sx-sz*cx, cz*sy*cx+sz*sx),
                     (sz*cy, sz*sy*sx+cz*cx, sz*sy*cx-cz*sx),
                     (-sy, cy*sx, cy*cx)), dtype="f4")


def xyz(x, y, z):
    return np.stack(np.broadcast_arrays(x, y, z), axis=-1)


@lru_cache(maxsize=256)
def indices(h, w, flip=False, strips=1):
    a = (np.arange(h-1)[:, None]*w + np.arange(w-1)).ravel()
    ids = (a[:, None] + [0, 1, w, w, 1, w+1]).reshape(-1, 3)
    if flip:
        ids = ids[:, ::-1]
    ids = (ids.ravel()+np.arange(strips)[:, None]*h*w).ravel()
    ids.flags.writeable = False
    return ids


class Figure(Mesh):
    """A mesh whose triangles share vertices through three corners each."""

    def __init__(self, positions, normals, surface, corners):
        if not (np.isfinite(positions).all() and np.isfinite(normals).all()):
            raise ValueError("Figure vertices and normals must be finite")
        self.positions, self.normals = np.asarray(positions, "f4"), np.asarray(normals, "f4")
        self.surface, self.corners = surface, corners


def triangle_count(mesh):
    return len(mesh.corners if hasattr(mesh, "corners") else mesh.positions)//3


# Corner lists depend only on the sizes of the parts. Poses share them.
_joined = {}


def join(parts):
    key = tuple((id(ids), len(p)) for p, _, _, ids in parts)
    if key not in _joined:
        if len(_joined) >= 32:
            _joined.pop(next(iter(_joined)))
        starts = np.cumsum([0]+[len(part[0]) for part in parts[:-1]])
        order = np.concatenate([part[3]+start for part, start in zip(parts, starts)]).astype(np.uint32)
        order.flags.writeable = False
        # Hold the part lists so their identities stay unique.
        _joined[key] = order, [part[3] for part in parts]
    return _joined[key][0]


class Sculpt:
    def __init__(self):
        self.parts = []

    def patch(self, p, color, kind, *, uv=None, loop=False, flip=False):
        """Keep the grid indexed until the last pose transform."""
        h, w = p.shape[:2]
        u, v = np.gradient(p, axis=1), np.gradient(p, axis=0)
        if loop:
            u[:, 0] = u[:, -1] = (p[:, 1]-p[:, -2])*.5
        n = norm(np.cross(u, v))
        n[np.linalg.norm(n, axis=-1) < .1] = (0, 0, 1)
        if flip:
            n = -n
        attr = np.empty((h, w, 6), "f4")
        attr[:, :, :3] = color
        if uv is None:
            uv = p[..., 0] + .37*p[..., 1], p[..., 2] - .57*p[..., 1]
        attr[..., 3], attr[..., 4] = uv
        attr[..., 5] = kind
        self.parts.append((np.asarray(p, "f4").reshape(-1, 3), n.astype("f4").reshape(-1, 3),
                           attr.reshape(-1, 6), indices(h, w, flip)))

    def place(self, piece, offset, rotation):
        for p, n, attr, ids in piece.parts:
            self.parts.append((p @ rotation.T + offset, n @ rotation.T, attr, ids))

    def ribbons(self, paths, half_width, color):
        """Batch thin tapered locks without connecting neighbouring strips."""
        h, count = paths.shape[:2]
        p = np.repeat(paths.transpose(1,0,2)[:, :, None], 2, axis=2)
        p[...,0] += half_width*[-1,1]
        tangent = np.gradient(paths, axis=0)
        n = norm(np.cross(tangent, [1,0,0])).transpose(1,0,2)
        attrs = np.tile([*color,0,0,INK], (count*h*2,1))
        self.parts.append((p.reshape(-1,3).astype("f4"), n.reshape(-1,3).repeat(2,0).astype("f4"),
                           attrs.astype("f4"), indices(h,2,strips=count)))

    def shared(self):
        """Vertices, normals, surface detail and the corners of each triangle."""
        p, n, a, _ = zip(*self.parts)
        return (*(np.concatenate(v) for v in (p, n, a)), join(self.parts))

    def arrays(self):
        *vertices, order = self.shared()
        return tuple(v[order] for v in vertices)

    def oval(self, center, radii, color, kind, rot=None, steps=16):
        a = np.linspace(0, np.pi*2, steps+1)
        b = np.linspace(-1.564, 1.564, steps//2+1)[:, None]
        p = xyz(np.sin(a)*np.cos(b), -np.cos(a)*np.cos(b), np.sin(b))*radii
        if rot is not None:
            p = p @ rot.T
        self.patch(p + center, color, kind, loop=True)

    def tube(self, points, radii, color, kind, steps=10, guide=(1, 0, 0), deform=None, square=0):
        """Sweep elliptical rings along a continuous path, including bent limbs."""
        p = np.asarray(points, float)
        d = norm(np.gradient(p, axis=0))
        b = norm(np.cross(d, guide))
        a = np.cross(b, d)
        angles = np.linspace(0, 2*np.pi, steps+1)[None, :, None]
        r = np.asarray(radii)
        if r.ndim == 1:
            r = np.column_stack((r, r))
        c, s = np.cos(angles), np.sin(angles)
        if square:  # flatter sides and front, rounded corners
            c, s = (np.sign(x)*np.abs(x)**(1/(1+square)) for x in (c, s))
        grid = p[:, None] + (a*r[:, :1])[:, None]*c + (b*r[:, 1:])[:, None]*s
        if deform is not None:
            grid = deform(grid)
        self.patch(grid, color, kind, loop=True)


def profile(table, samples=3):
    values = np.array(table)
    x = np.arange(len(table))
    return scipy.interpolate.PchipInterpolator(x, values)(np.linspace(0, x[-1], x[-1]*samples+1)).T
