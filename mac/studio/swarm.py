"""Thousands of copies of one mesh, placed from arrays instead of one by one."""
from copy import copy
from weakref import ref, WeakKeyDictionary

import numpy as np

from ashen_core import Material
from .flatten import holds, packed_optics
from .scene import Surface, corners
from .schema import Problem


def radius(points, known={}):
    """The same immutable vertices serve many groups and poses. Keep only a weak reference to them."""
    key = id(points)
    if points.flags.writeable:
        known.pop(key, None)
        return np.linalg.norm(points, axis=1).max()
    if (old := known.get(key)) and old[0]() is points and old[1] == points.shape:
        return old[2]
    value = np.linalg.norm(points, axis=1).max()
    def gone(which):
        if known.get(key, (None,))[0] is which: known.pop(key, None)
    known[key] = ref(points, gone), points.shape, value
    return value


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


_blocks = WeakKeyDictionary()
BLOCK = 64


def blocks(mesh, p, faces):
    """Bounds of runs of nearby triangles, shared by every look at a town."""
    if mesh in _blocks: return _blocks[mesh]
    starts = np.arange(0, len(p) if faces is None else faces.size, BLOCK*3)
    ids = slice(None) if faces is None else faces.ravel().astype(np.intp, copy=False)
    def bounds(axis):
        # A walking copy can blend any two poses from the same mesh.
        if hasattr(mesh, "stride"):
            poses = axis.reshape(-1, mesh.stride)
            low, high = poses.min(0)[ids], poses.max(0)[ids]
        else: low = high = axis[ids]
        return np.minimum.reduceat(low, starts), np.maximum.reduceat(high, starts)
    low, high = (np.array(q).T for q in zip(*(bounds(axis) for axis in p.T)))
    groups = None
    if not p.flags.writeable and (faces is None or not faces.flags.writeable):
        if len(low) >= 4096:
            starts = np.arange(0, len(low), BLOCK)
            groups = np.minimum.reduceat(low, starts), np.maximum.reduceat(high, starts)
        _blocks[mesh] = low, high, groups
    return low, high, groups


def surface(mesh, here, turn, back, limit, loops=None):
    """Only a triangle within limit can pull the near plane in. Cull in local axes, measure in metres."""
    from .marks import nearest
    p = mesh.positions
    faces = getattr(mesh, "corners", None)
    if faces is None and (loops is not None or hasattr(mesh, "rest")):
        faces = np.arange(len(p))
        faces.flags.writeable = False
    if faces is not None: faces = faces.reshape(-1, 3)
    if hasattr(mesh, "rest"):
        from .point import vertices
        p, faces = vertices(mesh, faces)
    count = len(p)//3 if faces is None else len(faces)
    if not count: return limit
    reach = limit*np.linalg.norm(back, axis=2)
    low, high, groups = blocks(mesh, p, faces)
    subset = None
    if groups is not None and len(here) == 1:
        # A street usually meets just a few runs. Keep the flat scan for broad views.
        a, b = groups
        near = np.flatnonzero(((b >= here-reach) & (a <= here+reach)).all(1))
        if not len(near): return limit
        if len(near)*8 < len(a):
            subset = (near[:,None]*BLOCK+np.arange(BLOCK)).ravel()
            subset = subset[subset < len(low)]
            low, high = low[subset], high[subset]
    # Bound the temporary rows even when many copies overlap.
    step = max(1, 32768//len(low))
    for start in range(0, len(here), step):
        at, span = here[start:start+step,None], reach[start:start+step,None]
        copies, runs = np.nonzero(((high >= at-span) & (low <= at+span)).all(2))
        if subset is not None: runs = subset[runs]
        for i in range(0, len(runs), 256):
            ids = runs[i:i+256,None]*BLOCK+np.arange(min(BLOCK, count))
            whole = ids < count
            row = start+np.broadcast_to(copies[i:i+256,None], ids.shape)[whole]
            if faces is None: tri = p.reshape(-1,3,3)[ids[whole]]
            elif loops is None: tri = p[faces[ids[whole]]]
            else:
                pick = faces[ids[whole]]
                a, b, u = loops[row].T
                tri = (1-u[:,None,None])*p[pick+a.astype(int)[:,None]]+u[:,None,None]*p[pick+b.astype(int)[:,None]]
            tri = tri-here[row,None]
            close = ((tri.min(1) <= reach[row]) & (tri.max(1) >= -reach[row])).all(1)
            if close.any():
                world = tri[close] @ turn[row[close]].transpose(0,2,1)
                limit = min(limit, nearest(world, 0.)[1].min())
    return limit


def clearance(o, eye, limit=np.inf):
    """A bounding ball gives no clearance inside it. Try the copy's box, then its surface."""
    if not hasattr(o, "records"):
        try: back = np.linalg.inv(o.transform)
        except np.linalg.LinAlgError: return 0.
        return surface(o.mesh, (back @ (eye-o.position))[None], o.transform[None], back[None], limit)
    centres, radii = (o.balls[:, :3], o.balls[:, 3]) if hasattr(o, "balls") else (o.records[:, 3:12:4], o.reach)
    gap = np.linalg.norm(centres-eye, axis=1)-radii
    inside = gap <= 0
    if inside.any():
        rows = o.records[inside]
        back = rows[:, 12:24].reshape(-1, 3, 4)[:, :, :3].transpose(0, 2, 1)
        here = (back @ (eye-rows[:, 3:12:4])[..., None])[..., 0]
        box = corners(o.mesh)
        low, high = box.min(0), box.max(0)
        walls = np.maximum(low-here, here-high)/np.maximum(np.linalg.norm(back, axis=2), 1e-20)
        side = walls.max(1)
        within = side <= 0
        if within.any():
            turn = rows[within, :12].reshape(-1, 3, 4)[:, :, :3]
            loops = rows[within, 24:27] if hasattr(o.mesh, "stride") else None
            side[within] = surface(o.mesh, here[within], turn, back[within], limit, loops)
        gap[inside] = side
    return max(0., gap.min())


class Swarm:
    """One entry in a scene's draw order holding N objects that share a mesh.

    positions is N×3. rotation is None, 3×3 or N×3×3. scale is a number, a
    tuple (x, y, z) for all, an array of N or N×3. color is hex or N×3 linear
    RGB. emission is a number or N. data is a number, N or N×1 to N×4 for the hooks of
    a shot, which read it as the float4 `data`. Nothing else looks at it.
    """

    def __init__(self, mesh, positions, rotation=None, scale=1, color="#ffffff", emission=0,
                 roughness=.55, metallic=0, grain=0, tag=0, shadow=True, traced=True,
                 reflection=0, transmission=0, brush=0, thickness=0, ids=None, data=0, light=False, made=None, top=None, wear=0, drinks=None, born=None):
        p = np.asarray(positions, "f4").reshape(-1, 3)
        n = self.count = len(p)
        if isinstance(born, Swarm):
            if born.count != n:
                raise Problem("s.swarm.born", "Give the parent swarm with the same rows as its parts")
            if ids is None: ids = born.ids
            born = born.born
        self.ids = None if ids is None else np.asarray(ids).reshape(-1)
        if ids is not None and not len(self.ids):
            self.ids = np.empty(0, int)                        # [] before the first copy arrives has no type of its own
        if ids is not None and (len(self.ids) != n or not np.issubdtype(self.ids.dtype, np.integer) or len(np.unique(self.ids)) != n):
            raise Problem("s.swarm.ids", f"Give each of the {n} copies a whole number of its own")
        self.born = None
        if born is not None:
            birth = np.asarray(born)
            if birth.dtype.kind not in "iuf" or birth.shape not in ((), (n,)) or not np.isfinite(birth).all():
                raise Problem("s.swarm.born", f"Give a finite birth time or round number for all, or one for each of the {n} copies")
            self.born = np.broadcast_to(birth.astype(float), (n,))
            if self.ids is None: self.ids = np.arange(n)
        size = np.asarray(scale, "f4")
        whole = isinstance(scale, tuple) and size.shape == (3,)            # for three copies only the tuple tells the sides of all from a size for each
        try:
            size = np.broadcast_to(size[:, None] if size.shape == (n,) and not whole else size, (n, 3))
        except ValueError:
            raise Problem("s.swarm.scale", f"Give one number, a tuple (x, y, z) for all, or an array with an entry for each of the {n} copies") from None
        if not (np.isfinite(p).all() and np.isfinite(size).all() and (size > 0).all()):
            raise ValueError("Swarm positions must be finite and scales positive")
        turn = np.broadcast_to(np.eye(3, dtype="f4") if rotation is None else np.asarray(rotation, "f4"), (n, 3, 3))
        shadow, traced = shadow and not light, traced and not light
        self.mesh, self.casts_shadow, self.traced, self.light = mesh, bool(shadow), traced, bool(light)
        look = self.material = Surface("#ffffff" if not isinstance(color, str) else color, roughness, metallic, grain, reflection, 0, tag, transmission, brush, thickness, made, top, wear, drinks)
        rgb = look.linear_rgb() if isinstance(color, str) else np.asarray(color, "f4")
        r = self.records = np.zeros((n, 36), "f4")
        place, normal = r[:, :12].reshape(n, 3, 4), r[:, 12:24].reshape(n, 3, 4)
        place[:, :, :3] = turn*size[:, None, :]
        place[:, :, 3] = p
        normal[:, :, :3] = turn/size[:, None, :]
        normal[:, 0, 3] = reflection
        normal[:, 1, 3] = emission
        normal[:, 2, 3] = tag
        r[:, 24:27] = rgb
        r[:, 27] = packed_optics(look, shadow)
        r[:, 28:32] = roughness, metallic, look.matter or (32 if getattr(getattr(mesh, "rest", mesh), "mixed", False) else grain), holds(self)      # 32: each place brings its own
        own = np.asarray(data, "f4")
        own = own[:, None] if own.ndim == 1 else own
        if own.ndim and (own.ndim != 2 or len(own) != n or not 1 <= own.shape[1] <= 4) or not np.isfinite(own).all():
            raise Problem("s.swarm.data", f"Give one finite number, or an array with 1 to 4 of them for each of the {n} copies")
        r[:, 32:32+(own.shape[1] if own.ndim else 1)] = own
        # A sphere around each copy is close enough to aim the shadow map.
        reach = radius(mesh.positions)*size.max(axis=1, keepdims=True) if n else np.zeros((0, 1))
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
                   traced=getattr(one, "traced", True), light=getattr(one, "light", False), **extra).placed(turns, own)
        many.material = look
        many.records[:, 31] = holds(one)
        if getattr(look, "matter", 0):
            many.records[:, 30] = look.matter
        elif getattr(one.mesh, "alive", 0):
            many.records[:, 30] = -one.mesh.alive
        if not many.count: return many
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
        reach = radius(self.mesh.positions)*np.linalg.norm(whole, axis=(1, 2))
        self.reach = reach.astype("f4")
        if self.count:
            self.low, self.high = (place[:, :, 3]-reach[:, None]).min(0), (place[:, :, 3]+reach[:, None]).max(0)
        return self

    def subset(self, keep):
        """The same swarm with only the chosen copies."""
        part = copy(self)
        part.records, part.reach = self.records[keep], self.reach[keep]
        if hasattr(self, "bulb"): part.bulb = self.bulb[keep]
        if hasattr(self, "balls"):
            part.balls = self.balls[keep]
        if getattr(self, "ids", None) is not None:
            part.ids = self.ids[keep]
            if self.born is not None: part.born = self.born[keep]
        elif hasattr(self, "rows"):
            part.rows = self.rows[keep]
        elif type(keep) is np.ndarray and keep.ndim == 1 and keep.dtype == bool:
            part.rows = keep.nonzero()[0].astype(int, copy=False)
        elif type(keep) is np.ndarray and keep.ndim == 1 and keep.dtype == int and keep.min(initial=0) >= 0:
            # The first selection already names the original rows. Keep a private snapshot.
            part.rows = keep.copy()
        else:
            part.rows = np.arange(self.count)[keep]
        part.count = len(part.records)
        return part
