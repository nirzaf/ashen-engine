"""Deterministic geometry shared by the editor, stills and movie exports."""
import numpy as np

from ashen_core import Mesh, box, cylinder, ring


def settle(mesh):
    """Mark a shared mesh read-only. The renderer then trusts its GPU copy."""
    if isinstance(mesh, Mesh):
        mesh.positions.flags.writeable = mesh.normals.flags.writeable = False
    return mesh


def grid(points, normals):
    h, w = points.shape[:2]
    first = (np.arange(h - 1)[:, None] * w + np.arange(w - 1)).ravel()
    ids = (first[:, None] + [0, 1, w, w, 1, w + 1]).ravel()
    return Mesh(points.reshape(-1, 3)[ids], normals.reshape(-1, 3)[ids])


def sphere():
    lon, lat = np.meshgrid(np.linspace(0, np.pi * 2, 81), np.linspace(-np.pi/2, np.pi/2, 41))
    p = np.stack([np.cos(lat)*np.cos(lon), np.cos(lat)*np.sin(lon), np.sin(lat)], axis=-1)
    return grid(p, p)


TILE = 128          # the cells along a side of the terrain, whose top comes first in its mesh


def terrain(rng):
    from scipy.ndimage import zoom
    # Ridged noise on a two-metre tile. Leave a valley along its centre.
    n = TILE + 1
    x, y = np.meshgrid(*[np.linspace(-1, 1, n)] * 2)
    noise = sum(zoom(rng.normal(size=(q, q)), n/q) * .53**i
                for i, q in enumerate((5, 10, 20, 40, 80)))
    z = np.maximum(0, np.abs(x + .07*np.sin(6*y)) - .14)**.75 * (.58 + .24*noise)
    dy, dx = np.gradient(z, 2/(n-1))
    normals = np.stack([-dx, -dy, np.ones_like(x)], axis=-1)
    normals /= np.linalg.norm(normals, axis=2, keepdims=True)
    points = np.stack([x, y, z], axis=-1)
    top = grid(points, normals)
    # Straight sides and a flat bottom close it, a little below the lowest point so that nothing coincides with the valley.
    rim = np.concatenate([points[0, :-1], points[:-1, -1], points[-1, :0:-1], points[:0:-1, 0]])
    after, deep = np.roll(rim, -1, 0), np.array([1, 1, 0.])
    floor = [0, 0, min(0, z.min()) - .01]
    sides = np.stack([rim*deep+floor, after*deep+floor, after, rim*deep+floor, after, rim], 1)
    below = np.stack([after*deep, rim*deep, 0*rim], 1) + floor
    return Mesh(np.concatenate([top.positions, sides.reshape(-1, 3), below.reshape(-1, 3)]),
                np.concatenate([top.normals, np.repeat(np.cross(after*deep-rim*deep, [0, 0, 1.])*(n-1)/2, 6, 0), np.tile([0, 0, -1.], (3*len(rim), 1))]))


def city(rng, count):
    side = int(np.ceil(np.sqrt(count)))
    cells = rng.permutation(side**2)[:count]
    xy = (np.stack([cells % side, cells // side], axis=1) + .5) * (2 / side) - 1
    heights = rng.uniform(.15, 1, count)**2 * (1.1 - .52*np.linalg.norm(xy, axis=1))
    sizes = np.column_stack([rng.uniform(.6, 1.65, (count, 2))/side, heights])
    tower = box()
    points = tower.positions * sizes[:, None, :]
    points[:, :, :2] += xy[:, None, :]
    return Mesh(points.reshape(-1, 3), np.tile(tower.normals, (count, 1)))


class Sparks:
    """One batched mesh, evaluated directly at a given time under gravity."""
    def __init__(self, rng, count):
        self.phase = rng.random((count, 1))
        self.velocity = rng.normal(size=(count, 3)) * [.42, .42, .36] + [0, 0, 2]
        self.size = rng.uniform(.002, .009, (count, 1, 1))
        tips = np.array([[1,0,0], [-1,0,0], [0,1,0], [0,-1,0], [0,0,2], [0,0,-2]])
        self.points = tips[[4,0,2,4,2,1,4,1,3,4,3,0,5,2,0,5,1,2,5,3,1,5,0,3]]
        self.normals = np.tile(self.points, (count, 1))

    def at(self, time):
        age = (time + self.phase) % 1
        xyz = self.velocity * age
        xyz[:, 2] -= 2 * age[:, 0]**2
        p = xyz[:, None, :] + self.points * self.size * (1 - age[:, None, :])
        return Mesh(p.reshape(-1, 3), self.normals)


def vessel(wide):
    """Hollow glazed vessel with a rounded rim, foot and one or two upright handles."""
    from .sculpt import Sculpt, xyz, profile
    r,grasp = (.15,.215) if wide else (.048,.11)
    # Revolve the full section up the outer wall and down the inner one.
    radius,z,_ = profile([(0,0,0),(r-.012,0,0),(r-.006,.002,0),
                          (r-.002,.01,0),(r,.07,0),(r,.153,0),(r-.001,.158,0),
                          (r-.003,.16,0),(r-.005,.158,0),(r-.006,.153,0),
                          (r-.006,.07,0),(r-.009,.022,0),(r-.016,.013,0),(0,.013,0)],4)
    a = np.linspace(0,2*np.pi,97)
    obj = Sculpt()
    obj.patch(xyz(radius[:,None]*np.cos(a),radius[:,None]*np.sin(a),z[:,None]),
              [1,1,1],0,loop=True)
    for side in ((1,-1) if wide else (1,)):
        x,y,z = profile([(r-.005,0,.016),(grasp-.019,0,.016),(grasp-.005,0,.021),
                         (grasp,0,.034),(grasp,0,.126),(grasp-.005,0,.139),
                         (grasp-.019,0,.144),(r-.005,0,.144)],6)
        obj.tube(xyz(side*x,y,z),np.full(len(x),.009),[1,1,1],0,24,(0,1,0))
    p,n,_ = obj.arrays()
    return Mesh(p,n)


def geometry(item):
    shape = item["shape"]
    from . import dynamics
    if shape in dynamics.SHAPES:
        return dynamics.geometry(item)
    if shape == "bottle":
        from .sculpt import Sculpt, xyz, profile
        # One continuous section including the punt, lip and inner wall.
        r,z,_ = profile([(0,.009,0),(.032,0,0),(.042,.002,0),(.045,.012,0),
                         (.045,.142,0),(.042,.163,0),(.018,.19,0),(.016,.205,0),
                         (.016,.237,0),(.018,.24,0),(.018,.246,0),(.013,.246,0),
                         (.013,.2,0),(.015,.19,0),(.039,.16,0),(.042,.14,0),
                         (.042,.017,0),(.035,.012,0),(0,.018,0)],5)
        a = np.linspace(0,2*np.pi,145)
        s = Sculpt()
        s.patch(xyz(r[:,None]*np.cos(a),r[:,None]*np.sin(a),z[:,None]),[1,1,1],0,loop=True)
        p,n,_ = s.arrays()
        return Mesh(p,n)
    rng = np.random.default_rng(item.get("seed", 0))
    if shape == "terrain":
        return terrain(rng)
    if shape in ("mug","carrier"):
        return vessel(shape=="carrier")
    if shape == "city":
        return city(rng, item.get("count", 225))
    if shape == "sparks":
        return Sparks(rng, item.get("count", 512))
    if shape == "ring":
        return ring(1, item.get("tube", .035), 144, 16)
    return {"sphere": sphere, "box": box, "cylinder": cylinder}[shape]()
