"""Thousands of copies of one mesh, placed from arrays instead of one by one."""
from copy import copy

import numpy as np

from ashen_core import Material
from .scene import Surface
from .schema import Problem


def turns(axis, angle):
    """Rotation matrices from N axes and N angles in radians."""
    a = np.asarray(axis, float)
    a = a/np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-12)
    a, angle = np.broadcast_arrays(a, np.asarray(angle, float)[..., None])
    c, s = np.cos(angle[..., 0]), np.sin(angle[..., 0])
    x, y, z = np.moveaxis(a, -1, 0)
    k = 1-c
    return np.stack((c+x*x*k, x*y*k-z*s, x*z*k+y*s,
                     y*x*k+z*s, c+y*y*k, y*z*k-x*s,
                     z*x*k-y*s, z*y*k+x*s, c+z*z*k), -1).reshape(*c.shape, 3, 3)


class Swarm:
    """One entry in a scene's draw order holding N objects that share a mesh.

    positions is N×3. rotation is None, 3×3 or N×3×3. scale is a number, a
    tuple (x, y, z) for all, an array of N or N×3. color is hex or N×3 linear
    RGB. emission is a number or N.
    """

    def __init__(self, mesh, positions, rotation=None, scale=1, color="#ffffff", emission=0,
                 roughness=.55, metallic=0, grain=0, tag=0, shadow=True, traced=True,
                 reflection=0, transmission=0, brush=0, thickness=0, ids=None):
        p = np.asarray(positions, "f4").reshape(-1, 3)
        n = self.count = len(p)
        self.ids = None if ids is None else np.asarray(ids).reshape(-1)
        if ids is not None and (len(self.ids) != n or not np.issubdtype(self.ids.dtype, np.integer) or len(np.unique(self.ids)) != n):
            raise Problem("s.swarm.ids", f"Give each of the {n} copies a whole number of its own")
        size = np.asarray(scale, "f4")
        whole = isinstance(scale, tuple) and size.shape == (3,)            # for three copies only the tuple tells the sides of all from a size for each
        try:
            size = np.broadcast_to(size[:, None] if size.shape == (n,) and not whole else size, (n, 3))
        except ValueError:
            raise Problem("s.swarm.scale", f"Give one number, a tuple (x, y, z) for all, or an array with an entry for each of the {n} copies") from None
        if not (np.isfinite(p).all() and np.isfinite(size).all() and (size > 0).all()):
            raise ValueError("Swarm positions must be finite and scales positive")
        turn = np.broadcast_to(np.eye(3, dtype="f4") if rotation is None else np.asarray(rotation, "f4"), (n, 3, 3))
        self.mesh, self.casts_shadow, self.traced = mesh, bool(shadow), traced
        look = self.material = Surface("#ffffff" if not isinstance(color, str) else color, roughness, metallic, grain, reflection, 0, tag, transmission, brush, thickness)
        rgb = Material(color).linear_rgb() if isinstance(color, str) else np.asarray(color, "f4")
        r = self.records = np.zeros((n, 32), "f4")
        place, normal = r[:, :12].reshape(n, 3, 4), r[:, 12:24].reshape(n, 3, 4)
        place[:, :, :3] = turn*size[:, None, :]
        place[:, :, 3] = p
        normal[:, :, :3] = turn/size[:, None, :]
        normal[:, 0, 3] = reflection
        normal[:, 1, 3] = emission
        normal[:, 2, 3] = tag
        r[:, 24:27] = rgb
        optics = round(look.transmission*255)+256*round(look.brush*255)+65536*round(look.thickness*1000)
        r[:, 27] = optics if shadow else -optics-1
        r[:, 28:31] = roughness, metallic, grain
        # A sphere around each copy is close enough to aim the shadow map.
        reach = np.linalg.norm(mesh.positions, axis=1).max()*size.max(axis=1, keepdims=True) if n else np.zeros((0, 1))
        self.reach = np.asarray(reach[:, 0], "f4")
        self.low, self.high = ((p-reach).min(axis=0), (p+reach).max(axis=0)) if n else (np.zeros(3),)*2
        self.position, self.transform = np.zeros(3), np.eye(3)

    @classmethod
    def of(cls, one, turns, places):
        """A thing that is already in a scene, many times over, with all of its material."""
        look, own = one.material, np.eye(4)
        own[:3, :3], spots = one.transform, places+turns @ one.position
        extra = {k: getattr(look, k, 0) for k in ("emission", "tag", "reflection", "transmission", "brush", "thickness")}
        many = cls(one.mesh, spots, color=look.color, roughness=look.roughness, metallic=look.metallic, grain=look.grain, shadow=one.casts_shadow,
                   traced=getattr(one, "traced", True), **extra).placed(turns, own)
        many.material = look
        if getattr(one.mesh, "alive", 0):
            many.records[:, 30] = -one.mesh.alive
        # The corners of each copy say how far it reaches, which keeps the shadow maps as sharp as for single things.
        p = one.mesh.positions
        low, high = p.min(0), p.max(0)
        box = np.array([[x, y, z] for x in (low[0], high[0]) for y in (low[1], high[1]) for z in (low[2], high[2])], "f4")
        turned = turns @ one.transform
        whole = turned.astype("f4") @ box.T+spots[:, :, None]
        lows, highs = whole.min(2), whole.max(2)
        many.low, many.high, many.whole = lows.min(0), highs.max(0), whole.transpose(0, 2, 1).reshape(-1, 3)
        many.balls = np.column_stack(((lows+highs)/2, np.linalg.norm(highs-lows, axis=1)/2))
        many.transform, many.position = turned[0], spots[0]
        return many

    def placed(self, turn, own):
        """The same swarm, with each copy turned by its matrix and `own` telling where the mesh is in a copy."""
        place, normal = self.records[:, :12].reshape(-1, 3, 4), self.records[:, 12:24].reshape(-1, 3, 4)
        whole = turn @ own[:3, :3]
        place[:, :, 3] += (turn @ own[:3, 3]).astype("f4")
        place[:, :, :3], normal[:, :, :3] = whole, np.linalg.inv(whole).transpose(0, 2, 1)
        reach = np.linalg.norm(self.mesh.positions, axis=1).max()*np.linalg.norm(whole, axis=(1, 2))
        self.reach = reach.astype("f4")
        if self.count:
            self.low, self.high = (place[:, :, 3]-reach[:, None]).min(0), (place[:, :, 3]+reach[:, None]).max(0)
        return self

    def subset(self, keep):
        """The same swarm with only the chosen copies."""
        part = copy(self)
        part.records, part.reach = self.records[keep], self.reach[keep]
        if hasattr(self, "balls"):
            part.balls = self.balls[keep]
        if getattr(self, "ids", None) is not None:
            part.ids = self.ids[keep]
        part.count = len(part.records)
        return part
