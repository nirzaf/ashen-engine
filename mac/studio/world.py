"""Deterministic geometry shared by the editor, stills and movie exports."""
import numpy as np

from ashen_core import Mesh, box, cylinder, ring


def settle(mesh):
    """Mark a shared mesh read-only. The renderer then trusts its GPU copy."""
    if isinstance(mesh, Mesh):
        for name in ("positions", "normals", "surface", "corners"):
            if (array := getattr(mesh, name, None)) is not None:
                array.flags.writeable = False
    return mesh


def grid(points, normals):
    from .sculpt import indices
    ids = indices(*points.shape[:2])
    return Mesh(points.reshape(-1, 3)[ids], normals.reshape(-1, 3)[ids])


def sphere():
    lon, lat = np.meshgrid(np.linspace(0, np.pi * 2, 81), np.linspace(-np.pi/2, np.pi/2, 41))
    p = np.stack([np.cos(lat)*np.cos(lon), np.cos(lat)*np.sin(lon), np.sin(lat)], axis=-1)
    return grid(p, p)


def sampler(axes,x,y):
    """Barycentric weights on the same diagonal as grid() and land.at()."""
    y,x = np.broadcast_arrays(y,x)
    def cell(p,a):
        t = np.interp(p,a,np.arange(len(a)))
        k = np.minimum(t.astype(int),len(a)-2)
        return k,t-k
    (j,v),(i,u) = map(cell,(y,x),axes)
    w = len(axes[1])
    start = j*w+i
    diagonal = np.maximum(0,u+v-1)
    def sample(q):
        a,b,c,d = q[start],q[start+1],q[start+w],q[start+(w+1)]
        return a+u*(b-a)+v*(c-a)+diagonal*(a+d-b-c)
    return sample,(x>=axes[1][0]-1e-6)&(x<=axes[1][-1]+1e-6)&(y>=axes[0][0]-1e-6)&(y<=axes[0][-1]+1e-6)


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
    tips = np.array([[1,0,0], [-1,0,0], [0,1,0], [0,-1,0], [0,0,2], [0,0,-2]])
    order = np.array([4,0,2,4,2,1,4,1,3,4,3,0,5,2,0,5,1,2,5,3,1,5,0,3])

    def __init__(self, rng, count):
        self.phase = rng.random((count, 1))
        self.velocity = rng.normal(size=(count, 3)) * [.42, .42, .36] + [0, 0, 2]
        self.size = rng.uniform(.002, .009, (count, 1, 1))
        self.normals = np.tile(self.tips[self.order], (count, 1))

    def at(self, time):
        age = (time + self.phase) % 1
        xyz = self.velocity * age
        xyz[:, 2] -= 2 * age[:, 0]**2
        p = xyz[:, None, :] + self.tips * self.size * (1 - age[:, None, :])
        mesh = Mesh(np.take(p.astype("f4"), self.order, axis=1).reshape(-1, 3), self.normals)
        mesh.born = np.floor(time+self.phase[:,0])
        return mesh


def vessel(wide):
    """Hollow glazed vessel with a rounded rim, foot and one or two upright handles."""
    from .sculpt import Sculpt, xyz, profile
    r,grasp = (.15,.215) if wide else (.048,.11)
    # Revolve the full section up the outer wall and down the inner one.
    bottom = .013
    radius,z,_ = profile([(0,0,0),(r-.012,0,0),(r-.006,.002,0),
                          (r-.002,.01,0),(r,.07,0),(r,.153,0),(r-.001,.158,0),
                          (r-.003,.16,0),(r-.005,.158,0),(r-.006,.153,0),
                          (r-.006,.07,0),(r-.009,.022,0),(r-.016,bottom,0),(0,bottom,0)],4)
    a = np.linspace(0,2*np.pi,97)
    obj = Sculpt()
    obj.patch(xyz(radius[:,None]*np.cos(a),radius[:,None]*np.sin(a),z[:,None]),
              [1,1,1],0,loop=True)
    caps, normals = [], []
    for side in ((1,-1) if wide else (1,)):
        x,y,z = profile([(r-.005,0,.016),(grasp-.019,0,.016),(grasp-.005,0,.021),
                         (grasp,0,.034),(grasp,0,.126),(grasp-.005,0,.139),
                         (grasp-.019,0,.144),(r-.005,0,.144)],6)
        obj.tube(xyz(side*x,y,z),np.full(len(x),.009),[1,1,1],0,24,(0,1,0))
        # Even inside the wall a ray through glass can find the open end. Both ends face the cup.
        rings = obj.parts[-1][0].reshape(len(x),-1,3)
        for rim in (rings[0,::-1], rings[-1]):
            centre = np.broadcast_to(rim[:-1].mean(0),rim[:-1].shape)
            caps.append(np.stack((centre,rim[:-1],rim[1:]),1).reshape(-1,3))
            normals.append(np.tile((-side,0,0),(len(caps[-1]),1)))
    p,n,_ = obj.arrays()
    mesh = Mesh(np.vstack([p,*caps]),np.vstack([n,*normals]))
    mesh.inside_bottom = bottom
    return mesh


def geometry(item):
    shape = item["shape"]
    from . import dynamics
    if shape in dynamics.SHAPES:
        return dynamics.geometry(item)
    if shape == "bottle":
        from .sculpt import Sculpt, xyz, profile
        # One continuous section including the punt, lip and inner wall.
        bottom = .018
        r,z,_ = profile([(0,.009,0),(.032,0,0),(.042,.002,0),(.045,.012,0),
                         (.045,.142,0),(.042,.163,0),(.018,.19,0),(.016,.205,0),
                         (.016,.237,0),(.018,.24,0),(.018,.246,0),(.013,.246,0),
                         (.013,.2,0),(.015,.19,0),(.039,.16,0),(.042,.14,0),
                         (.042,.017,0),(.035,.012,0),(0,bottom,0)],5)
        a = np.linspace(0,2*np.pi,145)
        s = Sculpt()
        s.patch(xyz(r[:,None]*np.cos(a),r[:,None]*np.sin(a),z[:,None]),[1,1,1],0,loop=True)
        p,n,_ = s.arrays()
        mesh = Mesh(p,n)
        mesh.inside_bottom = bottom
        return mesh
    rng = np.random.default_rng(item.get("seed", 0))
    if shape == "terrain":
        from .land import land
        valley = land("model",seed=item.get("seed",0))
        # The grid shares vertices. Only the corner count is divisible by three.
        mesh = Mesh.__new__(Mesh)
        mesh.positions,mesh.normals = valley.positions,valley.normals
        mesh.corners,mesh.axes = valley.corners,valley.axes
        return mesh
    if shape in ("mug","carrier"):
        return vessel(shape=="carrier")
    if shape == "city":
        return city(rng, item.get("count", 225))
    if shape == "sparks":
        return Sparks(rng, item.get("count", 512))
    if shape == "ring":
        return ring(1, item.get("tube", .035), 144, 16)
    return {"sphere": sphere, "box": box, "cylinder": cylinder}[shape]()
