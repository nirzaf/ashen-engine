"""What is stuck in something else: a sign half inside a house, a car in a wall, letters behind a railing.

From a point on the surface of a thing one looks straight out. Whoever sees the back of a wall there is inside of what the
wall belongs to, and that point can never be seen."""
from hashlib import blake2b
from weakref import WeakKeyDictionary

import numpy as np

CELL = 4.                                          # metres, for finding the faces near a point
FAR = 15.                                          # how far one looks out for a wall
CLOSE = .3                                         # how close to letters to look for an obstruction
MANY = 40                                          # points on a thing
_near = WeakKeyDictionary()
_told = WeakKeyDictionary()                        # what was found for a thing, as long as it and all round it stand still


class Near:
    """The faces of a mesh by where they are on the ground."""

    def __init__(self, mesh):
        self.p = np.asarray(mesh.positions, "f4")
        corners = getattr(mesh, "corners", None)
        self.corners = (np.arange(len(self.p)) if corners is None else np.asarray(corners)).reshape(-1, 3)
        self.n, ground = np.asarray(mesh.normals, "f4"), [self.p[k, :2] for k in self.corners.T]
        low, high = np.minimum.reduce(ground), np.maximum.reduce(ground)
        wide = ((high-low) > CELL).any(1)
        self.wide, small = np.flatnonzero(wide), np.flatnonzero(~wide)
        self.box = self.p.min(0), self.p.max(0)
        cell = np.floor((low[small]+high[small])/2/CELL).astype(int)
        self.start = cell.min(0) if len(cell) else np.zeros(2, int)
        cell -= self.start
        self.rows = int(cell[:, 1].max(initial=0))+1
        key = cell[:, 0]*self.rows+cell[:, 1]
        order = np.argsort(key, kind="stable")
        self.key, self.small = key[order], small[order]

    def faces(self, low, high):
        """The faces that reach into a box."""
        a, b = (np.floor((v[:2]+w)/CELL).astype(int)-self.start for v, w in ((low, -CELL/2), (high, CELL/2)))
        y, end = max(a[1], 0), min(b[1], self.rows-1)
        rows = [self.wide]
        if y <= end:
            for x in range(max(a[0], 0), b[0]+1):
                i, j = np.searchsorted(self.key, [x*self.rows+y, x*self.rows+end+1])
                rows.append(self.small[i:j])
        rows = np.concatenate(rows)
        p = self.p[self.corners[rows]]
        keep = (p.max(1) >= low).all(1) & (p.min(1) <= high).all(1)
        return p[keep], self.n[self.corners[rows[keep]]].sum(1)


def seen(p, way, faces, normals):
    """How far off the first face is from each point along its way, as a share of it, and whether one sees its back."""
    first, back = np.full(len(p), np.inf), np.zeros(len(p), bool)
    a, e, f = faces[:, 0], faces[:, 1]-faces[:, 0], faces[:, 2]-faces[:, 0]
    for k, (o, d) in enumerate(zip(p, way)):
        h = np.cross(d, f)
        size = np.einsum("ij,ij->i", e, h)
        with np.errstate(divide="ignore", invalid="ignore"):
            s = o-a
            u, q = np.einsum("ij,ij->i", s, h)/size, np.cross(s, e)
            v, t = q @ d/size, np.einsum("ij,ij->i", q, f)/size
            hit = np.flatnonzero((u >= 0) & (v >= 0) & (u+v <= 1) & (t > 0) & (t < 1))
        if len(hit):
            i = hit[t[hit].argmin()]
            first[k], back[k] = t[i], normals[i] @ d > 0
    return first, back


def spots(one, front):
    """Points all over a thing and the way out from each. Of letters and pictures only the side one reads counts."""
    mesh = one.mesh
    if getattr(mesh, "normals", None) is None:
        return None
    p, n = np.asarray(mesh.positions), np.asarray(mesh.normals)
    corners = getattr(mesh, "corners", None)
    corners = (np.arange(len(p)) if corners is None else np.asarray(corners)).reshape(-1, 3)
    if len(corners) > 20000:
        corners = corners[np.random.default_rng(1).choice(len(corners), 20000, replace=False)]
    q, out = p[corners] @ one.transform.T+one.position, n[corners].sum(1) @ np.linalg.inv(one.transform)
    size = np.linalg.norm(np.cross(q[:, 1]-q[:, 0], q[:, 2]-q[:, 0]), axis=1)
    if front:
        size = size*(n[corners].sum(1)[:, 1] < -2.7)
    if not size.sum() > 0:
        return None
    luck = np.random.default_rng(3)
    some = luck.choice(len(corners), MANY, p=size/size.sum())
    out = out[some]/np.maximum(np.linalg.norm(out[some], axis=1, keepdims=True), 1e-9)
    return np.einsum("ij,ijk->ik", luck.dirichlet((1, 1, 1), MANY), q[some])+.004*out, out


def boxes(ones):
    """From where to where each thing reaches in the world. Copies are asked one by one."""
    low, high = np.full((len(ones), 3), -np.inf), np.full((len(ones), 3), np.inf)
    for k, one in enumerate(ones):
        if not hasattr(one, "records"):
            p = one.mesh.positions
            mid, half = (p.min(0)+p.max(0))/2, np.ptp(p, axis=0)/2
            mid, half = one.transform @ mid+one.position, np.abs(one.transform) @ half
            low[k], high[k] = mid-half, mid+half
    return low, high


def looks(p, way, one, others, reach):
    """What each point sees first along its way: how far off, whether it is the back of a wall, and whose."""
    first, back, who = np.full(len(p), np.inf), np.zeros(len(p), bool), np.full(len(p), -1)
    low, high = np.minimum(p, p+way).min(0), np.maximum(p, p+way).max(0)
    for k in np.flatnonzero((reach[0] <= high).all(1) & (reach[1] >= low).all(1)):
        other = others[k]
        if other is one or getattr(other.mesh, "normals", None) is None:
            continue
        if hasattr(other, "records"):
            place = other.records[:, :12].reshape(-1, 3, 4)
            far = np.asarray(other.reach).reshape(-1, 1)
            places = place[((place[:, :, 3]+far >= low) & (place[:, :, 3]-far <= high)).all(1)]
        else:
            places = np.concatenate((other.transform, np.reshape(other.position, (3, 1))), 1)[None]
        for m in places:
            turn = np.linalg.inv(m[:, :3])
            q, w = (p-m[:, 3]) @ turn.T, way @ turn.T
            if other.mesh not in _near:
                _near[other.mesh] = Near(other.mesh)
            near, a, b = _near[other.mesh], np.minimum(q, q+w).min(0), np.maximum(q, q+w).max(0)
            if (near.box[0] > b).any() or (near.box[1] < a).any():
                continue
            faces, normals = near.faces(a, b)
            if len(faces):
                t, behind = seen(q, w, faces, normals)
                closer = t < first
                first[closer], back[closer], who[closer] = t[closer], behind[closer], k
    return first*FAR, back, who


def walled(eye, ones):
    """Whether somebody is within the walls of a town, whose houses have doors and windows: most ways end at the back of a wall."""
    way = np.array([(x, y, z) for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (0, .5) if x or y], float)
    _, back, _ = looks(np.tile(np.asarray(eye, float), (len(way), 1)), FAR*way/np.linalg.norm(way, axis=1, keepdims=True), None, ones, boxes(ones))
    return back.mean() > .6


def stuck(one, others, reach, found, covered=None):
    """The share of a thing that is stuck in others, which of them holds most of it, and the shortest way out of there.
    `reach` has the boxes of the others, `found` its spots."""
    p, _ = found
    front = covered is not None
    round_it = (reach[0] <= p.max(0)+FAR).all(1) & (reach[1] >= p.min(0)-FAR).all(1)
    near = [k for k in np.flatnonzero(round_it) if others[k] is not one]
    others, reach = [others[k] for k in near], [r[near] for r in reach]
    stands = lambda o: (id(o.mesh), blake2b(o.records[:, :12].tobytes(), digest_size=16).digest() if hasattr(o, "records") else (np.asarray(o.transform).tobytes(), np.asarray(o.position).tobytes()))
    key, told = (front, stands(one), *map(stands, others)), _told.setdefault(one.mesh, {})
    if key not in told:
        if len(told) > 500:
            told.clear()
        told[key] = search(one, others, reach, found, front)
    held, who, way = told[key]
    if front: held = held & covered
    k = np.bincount(who[held]).argmax() if held.any() else None
    return float(held.mean()), None if k is None else others[k], way


def search(one, others, reach, found, front):
    p, out = found
    def at(points):
        first, back, who = looks(points, FAR*out, one, others, reach)
        return back | front & (first < CLOSE), back, who
    held, back, who = at(p)
    if not back.any():
        return held, who, np.zeros(3)
    ways = [np.array(w, float) for w in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0))]+[one.transform @ [0, -1, 0]]*front
    ways = [w/np.linalg.norm(w) for w in ways]
    far = []
    for w in ways:
        d, behind, _ = looks(p[back], np.tile(FAR*w, (back.sum(), 1)), one, others, reach)
        if behind.all(): far.append((d.max(), w))
    for distance, w in sorted(far, key=lambda pair: pair[0]):
        way = np.round(w*(distance+.1), 1)
        if not at(p+way)[0].any():
            return held, who, way
    return held, who, np.zeros(3)
