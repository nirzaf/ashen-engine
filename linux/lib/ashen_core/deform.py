"""Evaluate the poses of imported models and sculptures before expanding the indexed mesh for OpenGL."""
from copy import copy
import ctypes as ct

import numpy as np

from studio.flatten import LIMIT, filled, inked, once_for


def _print(array):
    """A short print of the bytes of an array."""
    from studio.clay import _at, _native
    library = _native()
    library.ashen_print.restype = ct.c_uint64
    return library.ashen_print(_at(array), ct.c_int64(array.nbytes))


def _sideless(normals):
    """A print of which points have no side."""
    from studio.clay import _at, _native
    library = _native()
    library.ashen_sideless.restype = ct.c_uint64
    return library.ashen_sideless(_at(normals), ct.c_int64(len(normals)))


def _cofactors(linear):
    """Signed cofactors give the normal transform even at singular blends."""
    # Keep each component contiguous while forming the nine minors.
    (a, b, c), (d, e, f), (g, h, i) = np.ascontiguousarray(linear.transpose(1, 2, 0))
    cof = np.empty((3, 3, len(linear)), dtype=linear.dtype)
    cof[0] = e*i - f*h, f*g - d*i, d*h - e*g
    cof[1] = h*c - i*b, i*a - g*c, g*b - h*a
    cof[2] = b*f - c*e, c*d - a*f, a*e - b*d
    det = a*cof[0, 0] + b*cof[0, 1] + c*cof[0, 2]
    cof *= np.where(det < 0, -1, 1).astype(linear.dtype)
    return cof.transpose(2, 0, 1)


def pose_scene(scene):
    """Share local deformation within one pose, before applying each placement."""
    from studio.bones import Bent
    from studio.model import Moved
    result = copy(scene)
    result.objects = []
    shared = {}
    for item in scene.objects:
        mesh = item.mesh
        if isinstance(mesh, Moved):
            # Instances share the imported arrays but receive fresh joint
            # matrices. Compare those exactly. The scene keeps the source
            # arrays alive until this per-pose table goes out of scope.
            bones = mesh.bones
            joints = None if bones is None else (bones.shape, bones.dtype, bones.tobytes())
            key = id(mesh.rest), id(mesh.skin), id(mesh.shapes), tuple(mesh.amounts), joints
            if key not in shared:
                shared[key] = posed(mesh)
            item = copy(item)
            item.mesh = shared[key]
        elif isinstance(mesh, Bent):
            key = id(mesh.rest), mesh.bones.shape, mesh.bones.tobytes()
            if key not in shared:
                shared[key] = bent(mesh)
            item = copy(item)
            item.mesh = shared[key]
        result.objects.append(item)
    return result


def fitted(scene):
    """Take sculptures in fewer points when they would not fit: all of them as seen from further off."""
    from studio.clay import FINEST
    result, dot = scene, FINEST
    while sum(map(filled, result.objects)) > 3*LIMIT and any(hasattr(item.mesh, "seen") for item in scene.objects) and dot < .1:
        dot *= 2**.5
        result = copy(scene)
        result.objects = [copy(item) for item in scene.objects]
        for item in result.objects:
            if hasattr(item.mesh, "seen"):
                item.mesh = item.mesh.seen(dot)
    return result


def posed(mesh):
    """Apply shape deltas, then skin the vertices and inverse-transpose their normals."""
    out = copy(mesh.rest)
    p, n = out.positions.copy(), out.normals.copy()
    for start, size, weight in mesh.amounts:
        changes = mesh.shapes[start:start+size]
        p[changes["at"]] += weight * changes["p"]
        n[changes["at"]] += weight * changes["n"]
    if mesh.bones is not None:
        ways = mesh.skin.shape[1] // 2
        bone_normals = None
        # Bound temporary storage even for a large skin with many influences.
        for start in range(0, len(p), 16384):
            part = slice(start, start+16384)
            skin = mesh.skin[part]
            # Import sorts weights largest first and quantizes each row to sum
            # to 65535. A rigid batch needs just one transform per bone.
            if np.all(skin[:, ways] == 65535):
                if bone_normals is None:
                    bone_normals = _cofactors(mesh.bones[:, :, :3])
                matrix = np.take(mesh.bones, skin[:, 0], axis=0)
                cof = np.take(bone_normals, skin[:, 0], axis=0)
            else:
                matrix = np.zeros((len(skin), 3, 4), "f4")
                for k in range(ways):
                    weights = skin[:, ways+k]
                    if not weights.any():
                        continue
                    weight = weights.astype("f4") / 65535
                    matrix += np.take(mesh.bones, skin[:, k], axis=0) * weight[:, None, None]
                cof = _cofactors(matrix[:, :, :3])
            p[part] = np.einsum("nij,nj->ni", matrix[:, :, :3], p[part]) + matrix[:, :, 3]
            turned = np.einsum("nij,nj->ni", cof, n[part])
            length = np.sqrt(np.einsum("ij,ij->i", turned, turned))[:, None]
            np.divide(turned, length, out=n[part], where=length > 1e-20)
    out.positions, out.normals = p, n
    return out


def bent(mesh):
    """Bend a sculpture or a figure from a picture by its bones, as coreBend does on the Mac. The bones turn the run of a hair and the skin
    that stretches between them turns the rest. `still` is where each point was before."""
    from studio.clay import _at, _native
    rest = mesh.rest
    points, normals, bones = (np.ascontiguousarray(a, "f4") for a in (rest.positions, rest.normals, mesh.bones))
    bind, corners = np.ascontiguousarray(mesh.bind), np.ascontiguousarray(rest.corners, "u4")
    if len(bind) != len(points) or bind.dtype.itemsize != 36 or bones.shape[1:] != (18, 4) or bind["bone"].max(initial=0) >= len(bones):
        raise ValueError("Every vertex needs a place on the bones")
    out = copy(rest)
    out.positions, out.normals, out.still = np.empty_like(points), np.empty_like(points), getattr(rest, "still", points)
    flows = getattr(rest, "alive", 0) == 11             # hair has no faces, only a way it runs
    _native().ashen_bend(_at(points), _at(normals), _at(bind), ct.c_int64(len(points)), _at(bones), ct.c_int64(len(bones)),
                         None if flows else _at(corners), ct.c_int64(len(corners)//3), _at(out.positions), _at(out.normals))
    return out


def sculpted(mesh):
    """Whether this is a part of a sculpture, as it is or in fewer points or in a pose, or lit as one."""
    from studio.sculpt import Figure
    return isinstance(mesh, Figure) and (hasattr(mesh, "seen") or hasattr(mesh, "own") or 9 <= getattr(mesh, "alive", 0) <= 12)


def pictured(mesh):
    """Whether this is a figure from a picture, bent into a pose."""
    from studio.bring import PICTURE
    from studio.sculpt import Figure
    return isinstance(mesh, Figure) and hasattr(mesh, "still") and not getattr(mesh, "alive", 0) and bool((mesh.surface[:, 5] == PICTURE).all())


class Spread:
    """Lays out the corners of sculptures and of figures from pictures natively, for their millions of triangles change with every pose. `still` keeps
    four more numbers for each corner. Skin has its place on the body at rest there, so its pores stay on it. Hair has the
    middle of its strand and half its width, to turn it to the eye. Lifelike corners also bring their openness.

    With share, corners that meet in a point of a sculpture get one row between them. `index` then has the row of every
    corner of the scene, `each` how many rows a copy of an item takes and `orders` which points those are."""

    def __init__(self, scene, kept, lifelike=False, share=False):
        self.kept, self.still, self.lifelike = kept, None, lifelike
        self.each, self.orders, self.firsts, self.used, self.index = [], [], {}, 0, None
        self.living = any(9 <= getattr(item.mesh, "alive", 0) <= 12 for item in scene.objects)
        if share and any(self.lays(item) for item in scene.objects):
            total = sum(filled(item) for item in scene.objects)
            if "index" not in kept or len(kept["index"]) != total:
                kept.pop("index", None)
                kept.pop("laid", None)
                kept["index"], kept["sent"] = np.zeros(total, "u4"), False
            self.index, self.corner = kept["index"], 0
            # What the layout before this one left in the index, and how the corners of each mesh were shared out.
            self.lay_before, self.lay_now = kept.pop("laid", {}), {}
            self.met_before, self.met = kept.pop("met", {}), {}
            kept["laid"], kept["met"] = self.lay_now, self.met

    @staticmethod
    def lays(item):
        return (sculpted(item.mesh) or pictured(item.mesh)) and not getattr(item.material, "matter", 0)

    def room(self, item, size):
        """How many rows the corners of an item need, in all its copies."""
        count, order, first = getattr(item, "count", 1), getattr(item.mesh, "corners", None), None
        if self.index is None:
            return size
        index, each = self.index[self.corner:self.corner+size], size//max(count, 1)
        self.corner += size
        if size and self.lays(item):
            key, first, order, rows = self._meet(item.mesh, each)
            if self.used+count*rows > 3*LIMIT:      # flatten refuses this scene. Do not lay out the copies first
                self.used += count*rows
                return count*rows
            tag = key, self.used, count, size
            if self.lay_before.get(self.corner-size) != tag:
                self._share(item.mesh, index[:each])
                copies = index.reshape(count, each)
                for k in range(1, count):
                    self._count(copies[k], copies[0]+np.uint32(k*rows))
            self.lay_now[self.corner-size] = tag
            each = rows
        else:
            tag = None, self.used, count, size
            if self.lay_before.get(self.corner-size) != tag:
                self._count(index, np.arange(self.used, self.used+size, dtype="u4"))
            self.lay_now[self.corner-size] = tag
        self.each.append(each)
        self.orders.append(order)
        self.firsts[self.used] = first
        self.used += count*each
        return count*each

    def _meet(self, mesh, each):
        """What tells this way of sharing apart, the first corner of each row of a mesh, the points these are and how many
        rows there are. That stays as long as the corners do and the same points lack a side, so it is worked out again only
        when one of them changes."""
        normals, corners = np.ascontiguousarray(mesh.normals, "f4"), np.ascontiguousarray(mesh.corners, "u4")
        if len(corners) != each:
            raise ValueError("Every copy needs the same corners")
        kind = int(getattr(mesh, "alive", 0))
        key = (len(normals), each, kind, once_for(corners, _print), None if kind == 11 else once_for(normals, _sideless))
        met = self.met.get(key) or self.met_before.get(key)
        if met is None:
            first, rows = self._share(mesh, np.empty(each, "u4"))
            first = first[:rows].copy()
            met = first, corners[first], rows
        self.met[key] = met
        return key, *met

    def _share(self, mesh, index):
        """Write the row of every corner of a mesh into its part of the index, counted on from the rows used so far."""
        from studio.clay import _at, _native
        normals, corners = np.ascontiguousarray(mesh.normals, "f4"), np.ascontiguousarray(mesh.corners, "u4")
        first, rows, fresh = np.empty(len(corners), "u4"), ct.c_int64(), ct.c_int()
        _native().ashen_share(_at(normals), ct.c_int64(len(normals)), _at(corners), ct.c_int64(len(corners)), int(getattr(mesh, "alive", 0)),
                              ct.c_uint32(self.used), _at(first), _at(index), ct.byref(rows), ct.byref(fresh))
        if fresh.value:
            self.kept["sent"] = False
        return first, rows.value

    def _count(self, index, rows):
        if not np.array_equal(index, rows):
            index[:], self.kept["sent"] = rows, False

    def rows(self, count, wide):
        """Room for the corners. A sculpture gets what the pose before it had, for fresh memory costs more than filling it."""
        if not self.living:
            return np.empty((count, wide), "f4")
        for name, columns in (("vertices", wide), ("still", 4)):
            if name not in self.kept or self.kept[name].shape != (count, columns):
                self.kept.pop(name, None)
                self.kept[name] = np.zeros((count, columns), "f4")
        self.still = self.kept["still"]
        return self.kept["vertices"]

    def __call__(self, vertices, start, end, item, row):
        """Fill the rows from start to end. False leaves them to flatten."""
        mesh, wide = item.mesh, vertices.shape[1]
        if not self.lays(item):
            return False
        first = self.firsts.get(start)
        from studio.clay import _at, _native
        count = getattr(item, "count", 1)
        if hasattr(item, "records"):
            place, turn = item.records[:, :12].reshape(-1, 3, 4), item.records[:, 12:24].reshape(-1, 3, 4)
        else:
            place = np.column_stack((item.transform, item.position))[None]
            turn = np.zeros((1, 3, 4))
            turn[0, :, :3] = np.linalg.inv(item.transform).T
        place, turn = np.ascontiguousarray(place, "f4"), np.ascontiguousarray(turn, "f4")
        rows, surface, corners = np.ascontiguousarray(row, "f4"), np.ascontiguousarray(inked(mesh), "f4"), np.ascontiguousarray(mesh.corners, "u4")
        points, normals = np.ascontiguousarray(mesh.positions, "f4"), np.ascontiguousarray(mesh.normals, "f4")
        rest = np.ascontiguousarray(getattr(mesh, "still", points), "f4")
        size = len(corners) if first is None else len(first)
        share = None
        if self.lifelike and self.still is not None:
            share = getattr(mesh, "open", (None, None))[1]
            share = np.ones(len(points), "f4") if share is None else np.ascontiguousarray(share, "f4")
            if len(share) != len(points):
                raise ValueError("Every point needs its openness")
        for k in range(count):
            a = start+k*size
            still = None if self.still is None else _at(self.still[a:a+size])
            _native().ashen_spread(_at(points), _at(normals), _at(surface), _at(rest), _at(corners), None if first is None else _at(first), ct.c_int64(size), _at(place[k]), _at(turn[k]),
                                   _at(rows[k % len(rows)]), ct.c_int64(wide), _at(vertices[a:a+size]), still, int(getattr(mesh, "alive", 0)),
                                   None if share is None else _at(share))
        return True
