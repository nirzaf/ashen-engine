"""How much of the light from all around reaches each point of a sculpture, for lifelike rendering.

Hair is thousands of strands with air between them. No single one hides the sky from its neighbours or from the skin
below, but all of them together do. This counts how much of everything lies in each small cell of space around the
hair and looks outward from there in many directions. It works on the sculpture at rest, once for every shape."""
from copy import copy
import ctypes as ct

import numpy as np

from studio.threads import batches, together

CELL = .006                                          # metres
STEPS = 24                                           # cells to look outward, about 14 cm
WAYS = np.array([(x, y, z) for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1) if x or y or z])
FACED = WAYS / np.linalg.norm(WAYS, axis=1)[:, None]
FINE = np.array([(a, b, 4-a-b) for a in range(5) for b in range(5-a)])/4  # evenly spread in a triangle
MANY = 8                                             # threads at most, for each holds grids of its own
MOST = 160                                           # cells along the longest side. More hair than that gets larger ones


def _spread(mesh, low, size, shape):
    """The area that the triangles of a mesh have in each cell, for each square of a cell's side."""
    def part(start):
        a, b, c = mesh.positions[mesh.corners[start:start+(3 << 18)].reshape(-1, 3)].transpose(1, 0, 2)
        area = .5*np.linalg.norm(np.cross(b-a, c-a), axis=1)
        at = np.floor(((a+b+c)/3-low)/size).astype(int)
        near = ((at >= 0) & (at < shape)).all(1)
        return np.bincount(np.ravel_multi_index(at[near].T, shape), area[near], int(np.prod(shape)))

    total = np.zeros(int(np.prod(shape)))
    for some in together(part, range(0, len(mesh.corners), 3 << 18), MANY):
        total += some
    return total.reshape(shape)/size**2


def _moved(a, by):
    """Each cell takes what lies `by` cells further on. Nothing lies past the edge."""
    out = np.zeros_like(a)
    into = tuple(slice(max(0, -k), a.shape[i]-max(0, k)) for i, k in enumerate(by))
    from_ = tuple(slice(max(0, k), a.shape[i]-max(0, -k)) for i, k in enumerate(by))
    if all(s.stop > s.start for s in into):
        out[into] = a[from_]
    return out


def _seen(thick, first, size):
    """What gets through to each cell from every way, starting `first` cells away from it."""
    def through(way):
        length = np.linalg.norm(way)
        depth = np.zeros_like(thick)
        for k in range(first, 1+int(STEPS*CELL/size/length)):
            depth += _moved(thick, k*way)*(length*(.5 if k == 0 else 1.))
        return np.exp(-depth)

    return zip(FACED, together(through, WAYS, MANY))


def _look(grids, at):
    """Blend the eight cells around each place, for one grid after the other. Everything past the edge is open."""
    shape = np.array(grids[0].shape)
    at = np.clip(at-.5, -1, shape)
    low = np.floor(at).astype(int)
    f = at-low
    cells = []
    for k in range(8):
        step = np.array([k & 1, k >> 1 & 1, k >> 2])
        cells.append((np.ravel_multi_index((low+step+2).T, shape+4), np.prod(np.where(step, f, 1-f), axis=1)))
    for grid in grids:
        wide, out = np.pad(grid, 2, constant_values=1.).ravel(), np.zeros(len(at))
        for cell, share in cells:
            out += wide[cell]*share
        yield out


def openness(meshes):
    """A share from 0 to 1 for every point of each mesh of one sculpture. Without hair everything is open."""
    hair = [m for m in meshes if getattr(m, "alive", 0) == 11 and len(m.corners)]
    if not hair:
        return [np.ones(len(m.positions), "f4") for m in meshes]
    low = np.min([m.positions.min(0) for m in hair], axis=0).astype(float)-3*CELL
    high = np.max([m.positions.max(0) for m in hair], axis=0)+3*CELL
    size = max(CELL, (high-low).max()/MOST)
    shape = tuple(np.ceil((high-low)/size).astype(int))
    # A strand turns to all sides, and seen from any of them it covers on average pi/4 of its width.
    strands = sum(_spread(m, low, size, shape) for m in hair)*.785
    solid = sum((_spread(m, low, size, shape) for m in meshes if getattr(m, "alive", 0) in (9, 12)), np.zeros(shape))
    # Much of the light a strand takes it hands on, so a lock is not as dark inside as its strands are many.
    inside = np.zeros(shape)
    for _, through in _seen(.35*strands+4*solid, 0, size):
        inside += through/len(WAYS)
    under = [through for _, through in _seen(.35*strands, 1, size)]

    def seen(m, some):
        """The share of some points. Sums run in the same order in every thread, so their number changes nothing."""
        at = (m.positions[some]-low)/size
        near = ((at > -1) & (at < np.array(shape)+1)).all(1)
        share = np.ones(len(at))
        if getattr(m, "alive", 0) == 11:
            if len(m.surface) and m.surface[0, 5] > -11.2:  # brows and lashes stand alone
                share[near] = .12+1.76*next(_look([inside], at[near]))  # the head always hides half of everything from hair on it
        elif near.any():
            n = m.normals[some][near]
            n = n/np.maximum(np.linalg.norm(n, axis=1), 1e-9)[:, None]
            got, whole = np.zeros(len(n)), np.zeros(len(n))
            for faced, light in zip(FACED, _look(under, at[near])):
                weight = np.maximum(n@faced, 0)
                got += weight*light
                whole += weight
            share[near] = np.where(whole > 1e-6, got/np.maximum(whole, 1e-6), 1)
        return np.clip(share, 0, 1).astype("f4")

    return [np.concatenate(together(lambda some: seen(m, some), batches(len(m.positions)), MANY) or [np.zeros(0, "f4")]) for m in meshes]


def opened(scene):
    """Give the parts of every sculpture in a scene their openness. The figures keep it for the poses to come."""
    groups = {}
    for item in scene.objects:
        rest = getattr(item.mesh, "rest", item.mesh)
        if 9 <= getattr(rest, "alive", 0) <= 12:
            place = item.records if hasattr(item, "records") else np.column_stack((item.transform, item.position))
            groups.setdefault(np.asarray(place, float).tobytes(), []).append((getattr(rest, "base", rest), rest))
    for items in groups.values():
        parts = [base for base, _ in items]                 # shapes change a face too little to look around again
        key = tuple(map(id, parts))
        if any(getattr(m, "open", (None,))[0] != key for m in parts):
            for m, share in zip(parts, openness(parts)):
                m.open = key, share
        for base, rest in items:
            rest.open = base.open


def lidded(scene):
    """How far each point of an eye is from the skin around it, in metres, as the lids stand in this pose."""
    scene = copy(scene)
    scene.objects = [copy(item) for item in scene.objects]
    groups = {}
    for item in scene.objects:
        if getattr(item.mesh, "alive", 0) in (9, 10) and not hasattr(item, "records"):
            groups.setdefault(np.column_stack((item.transform, item.position)).tobytes(), []).append(item)
    for items in groups.values():
        skins = [item.mesh for item in items if item.mesh.alive == 9]
        for item in items:
            if item.mesh.alive != 10 or not skins:
                continue
            away = _away(item.mesh.positions, skins)
            if away is not None:
                item.mesh = copy(item.mesh)
                item.mesh.open = None, away
    return scene


def _away(eye, skins, reach=.004):
    """How far each point of an eye is from the faces of some skins, at most `reach`, or None without any skin nearby.
    The points of a face lie too far apart, so some between them count as well."""
    from studio.clay import _at, _native
    from studio.machine import share as room
    eye = np.ascontiguousarray(eye, "f4")
    box = np.ascontiguousarray(np.r_[eye.min(0)-reach, eye.max(0)+reach], "f8")
    points = [np.ascontiguousarray(skin.positions, "f4") for skin in skins]
    corners = [np.ascontiguousarray(skin.corners, "u4") for skin in skins]
    for p, c in zip(points, corners):
        if len(c) and c.max() >= len(p):
            raise ValueError("A corner of a skin points past its last vertex")
    share, away = np.ascontiguousarray(FINE), np.empty(len(eye), "f4")
    many = lambda kind, values: (kind*len(skins))(*values)
    found = _native().ashen_near(_at(eye), ct.c_int64(len(eye)), _at(box), many(ct.c_void_p, (p.ctypes.data for p in points)),
                                 many(ct.c_int64, map(len, points)), many(ct.c_void_p, (c.ctypes.data for c in corners)),
                                 many(ct.c_int64, (len(c)//3 for c in corners)), ct.c_int64(len(skins)), _at(share),
                                 ct.c_int64(len(share)), ct.c_double(reach), _at(away), ct.c_int64(room(256 << 20)))
    if found < 0:
        raise ValueError("An eye or the skin around it has a point that is not finite")
    return away if found else None
