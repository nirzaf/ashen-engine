"""Turn a model file into something Ashen can draw and move.

`read` takes everything the file holds that can be seen: shapes, materials, the
tree of nodes, skins, face shapes and clips. It keeps them as plain arrays, so a
model opens in a moment the second time. `Model.at` then gives its pose at a time.
"""
from pathlib import Path
import re

import numpy as np

from ashen_core import Mesh
from . import fbx, gltf, paint, plain
from .found import BATCH, Broken, batches, spans, together, turn

READERS = {".fbx": fbx.read, ".glb": gltf.read, ".gltf": gltf.read, ".obj": plain.obj, ".stl": plain.stl, ".ply": plain.ply}
ORDERS = ("XYZ", "XZY", "YZX", "YXZ", "ZXY", "ZYX")
QUATERNION = len(ORDERS)
HIDDEN = ("ucx_", "ubx_", "usp_", "ucp_")            # shapes games use to test for collisions
WIDE, MANY = 1e-6, 64


# ---- geometry -----------------------------------------------------------------------------
def clip_ears(q):
    """Triangles of one polygon that is not convex, as places in it."""
    n = np.cross(q, np.roll(q, -1, 0)).sum(0)
    drop = int(np.abs(n).argmax())
    p = np.delete(q, drop, 1)*([1, 1] if n[drop]*(-1 if drop == 1 else 1) > 0 else [-1, 1])
    left, out = list(range(len(q))), []
    side = lambda a, b, c: (p[b, 0]-p[a, 0])*(p[c, 1]-p[a, 1])-(p[b, 1]-p[a, 1])*(p[c, 0]-p[a, 0])
    while len(left) > 3:
        for k in range(len(left)):
            a, b, c = left[k-1], left[k], left[(k+1) % len(left)]
            if side(a, b, c) > 0 and not any(side(a, b, o) >= 0 and side(b, c, o) >= 0 and side(c, a, o) >= 0 for o in left if o not in (a, b, c)):
                break
        else:
            k = 0
            a, b, c = left[-1], left[0], left[1]
        out.append((a, b, c))
        left.pop(k)
    return out+[tuple(left)]


def triangles(P, points, starts, sizes):
    """Corners of the triangles that fill every polygon, and the polygon each is from."""
    out, whose = [], []
    three = np.flatnonzero(sizes == 3).astype("i4")
    if len(three):
        out.append(starts[three, None]+np.arange(3, dtype="i4"))
        whose.append(three)
    four = np.flatnonzero(sizes == 4).astype("i4")

    def quads(some):
        at = starts[four[some], None]+np.arange(4, dtype="i4")
        a, b, c, d = np.moveaxis(P[points[at]], 1, 0)
        turned = lambda u, v, w: np.cross(v-u, w-u)
        # Cut across the corner that points inward, or else along the first diagonal.
        other = (turned(a, b, c)*turned(a, c, d)).sum(1) < 0
        cut = np.where(other[:, None], [[1, 2, 3, 1, 3, 0]], [[0, 1, 2, 0, 2, 3]])
        return np.take_along_axis(at, cut, 1).reshape(-1, 3)

    if len(four):
        out += together(quads, batches(len(four)))
        whose.append(np.repeat(four, 2))
    for size in np.unique(sizes[sizes > 4]):
        many = np.flatnonzero(sizes == size)
        at = starts[many, None]+np.arange(size)
        q = P[points[at]]
        q = q-q[:, :1]
        flat = np.cross(q, np.roll(q, -1, 1)).sum(1)
        bends = np.cross(np.roll(q, -1, 1)-q, np.roll(q, -2, 1)-np.roll(q, -1, 1))
        round_ = ((bends*flat[:, None]).sum(2) >= -1e-9*(flat*flat).sum(1)[:, None]).all(1)
        fan = np.column_stack((np.zeros(size-2, int), np.arange(1, size-1), np.arange(2, size)))
        out.append(at[round_][:, fan].reshape(-1, 3).astype("i4"))
        whose.append(np.repeat(many[round_], size-2))
        for k in np.flatnonzero(~round_):
            out.append(at[k][np.array(clip_ears(q[k]))].astype("i4"))
            whose.append(np.full(size-2, many[k]))
    out, whose = np.concatenate(out), np.concatenate(whose).astype("i4")
    if (np.diff(whose) >= 0).all():
        return out, whose
    order = np.argsort(whose, kind="stable")
    return out[order], whose[order]


def shade(P, points, tri, whose, groups):
    """Normals for a file that has none: round where faces meet softly, sharp where they do not."""
    def faced(some):
        a, b, c = np.moveaxis(P[points[tri[some]]], 1, 0)
        return np.cross(b-a, c-a)

    unit = lambda v: v/np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-30)
    parts = batches(len(tri))
    face = np.concatenate(together(faced, parts))
    key, count = points[tri].reshape(-1), len(P)
    if groups is not None:
        _, key = np.unique(key.astype("i8")*(int(groups.max(initial=0))+1)+np.repeat(groups[whose], 3), return_inverse=True)
        count = int(key.max())+1
    key = key.reshape(-1, 3)
    soft = np.stack([sum(np.bincount(key[:, c], face[:, k], count) for c in range(3)) for k in range(3)], 1)
    limit = .05 if groups is not None else np.cos(np.radians(45))
    out = np.zeros((tri.max()+1, 3), "f4")

    def finish(some):
        round_ = unit(soft[key[some].reshape(-1)])
        own = np.repeat(unit(face[some]), 3, 0)
        sharp = (round_*own).sum(1) < limit
        if groups is not None:
            sharp |= np.repeat(groups[whose[some]], 3) == 0
        out[tri[some].reshape(-1)] = np.where(sharp[:, None], own, round_)

    together(finish, parts)
    return out


def soften(P, points, tri, whose, sizes, angle):
    """Normals for a file that has none and does not say which faces are smooth: every corner
    takes in the faces round its point that turn from its own by less than an angle, weighed by their corners."""
    unit = lambda v: v/np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-30)

    def faced(some):
        a, b, c = np.moveaxis(P[points[tri[some]]], 1, 0)
        return np.cross(b-a, c-a).astype("f4")

    face = np.concatenate(together(faced, batches(len(tri))))
    if len(face) != len(sizes):
        face = np.stack([np.bincount(whose, face[:, k], len(sizes)) for k in range(3)], 1).astype("f4")
    flat = np.concatenate(together(lambda some: unit(face[some]), batches(len(face))))
    of = np.repeat(np.arange(len(sizes), dtype="i4"), sizes)
    if not angle:
        return flat[of]
    out, near, start = np.empty((len(points), 3), "f4"), np.cos(np.radians(angle)), np.cumsum(sizes, dtype="i4")-sizes

    def round_(some):
        own = np.flatnonzero((points >= some.start) & (points < some.stop))
        own = own[np.argsort(points[own], kind="stable")]
        at, turned = points[own], flat[of[own]]
        first, size = start[of[own]], sizes[of[own]]
        a, b = (unit(P[points[first+(own-first+k) % size]]-P[at]) for k in (1, -1))
        big = turned*np.arccos(np.clip(np.einsum("ij,ij->i", a, b), -1, 1))[:, None].astype("f4")
        whole = big.copy()
        for k in range(1, 64):                              # corners at one point now lie side by side
            i = np.flatnonzero(at[k:] == at[:-k])
            if not len(i):
                break
            i = i[np.einsum("ij,ij->i", turned[i], turned[i+k]) > near]
            whole[i] += big[i+k]
            whole[i+k] += big[i]
        out[own] = unit(whole)

    together(round_, batches(len(P), max(1, int(len(P)*min(1, 2*BATCH/len(points))))))
    return out


def alike(columns):
    """Rows that are the same, found by a hash. Returns the first of each and where every row went."""
    h = np.zeros(len(columns[0]), np.uint64)
    with np.errstate(over="ignore"):
        for c in columns:
            h = (h ^ c.astype(np.uint64))*np.uint64(0x9E3779B97F4A7C15)
            h ^= h >> np.uint64(29)
    _, first, where = np.unique(h, return_index=True, return_inverse=True)
    order = np.argsort(first)                          # as they come in the file, which the GPU likes
    back = np.empty_like(order)
    back[order] = np.arange(len(order))
    return first[order], back[where.reshape(-1)]


class Shape:
    """A surface cut into triangles with everything its corners carry."""

    def __init__(self, form):
        self.P, self.points, self.normals = P, points, normals = form.P, form.points, form.normals
        if form.tri is not None:
            self.tri, self.polygons, whose = form.tri, len(form.tri), None
        else:
            starts = np.cumsum(form.sizes, dtype="i4")-form.sizes
            self.polygons = int((form.sizes > 2).sum())
            self.tri, whose = triangles(P, points, starts, form.sizes) if self.polygons else (np.empty((0, 3), "i4"), None)
        self.empty = not len(self.tri)
        if self.empty:
            return
        if normals is None or not np.isfinite(normals).all():
            normals = shade(P, points, self.tri, whose, form.groups) if form.soft is None else soften(P, points, self.tri, whose, form.sizes, form.soft)
            if len(normals) < len(points):
                normals = np.concatenate((normals, np.zeros((len(points)-len(normals), 3), "f4")))
        flat = (normals**2).sum(1) < 1e-16
        self.normals = np.where(flat[:, None], np.array([0, 0, 1], "f4"), normals) if flat.any() else normals
        self.sheets = {k: uv if np.isfinite(uv).all() else np.where(np.isfinite(uv), uv, np.float32(0)) for k, uv in form.sheets.items()}
        self.colors = form.colors
        self.slots = np.zeros(len(self.tri), "i4") if form.slots is None else form.slots[self.tri[:, 0]]

    def cut(self, keep, sheet, scale, colored):
        """The triangles in `keep` as shared vertices: points, normals, wrap, corners, and the file's point of each."""
        used = (self.tri if len(keep) == len(self.tri) else self.tri[keep]).reshape(-1)
        colored = colored and self.colors is not None

        def covered(own):                                  # opacity is rounded up, so one that equals the cutoff of a hole stays seen
            uv = (self.sheets[sheet][own] @ scale[0].T+scale[1]).astype("f4") if sheet in self.sheets else np.zeros((len(own), 2), "f4")
            uv[:, 1] = 1-uv[:, 1]
            n = self.normals[own]
            ink = (np.clip(self.colors[own], 0, 1)*255+(.5, .5, .5, .998)).astype("u1") if colored else np.full((len(own), 4), 255, "u1")
            return n/np.linalg.norm(n, axis=1, keepdims=True), uv, np.ascontiguousarray(ink).view("<u4").reshape(-1)

        def wrapped(uv, ink):
            wrap = np.empty((len(uv), 3), "f4")
            wrap[:, :2], wrap[:, 2] = uv, ink.view("f4")
            return wrap

        if self.points is None:                            # the file shares its vertices already
            seen = np.zeros(len(self.P), bool)
            seen[used] = True
            spot = np.flatnonzero(seen)
            where = np.ascontiguousarray(used, "u4") if len(spot) == len(seen) else (np.cumsum(seen, dtype="u4")-np.uint32(1))[used]

            def row(some):
                n, uv, ink = covered(spot[some])
                return n, wrapped(uv, ink)

            n, wrap = (np.concatenate(c) for c in zip(*together(row, batches(len(spot)))))
            return self.P[spot], n, wrap, where, spot
        at, where = self.points[used], np.empty(len(used), "u4")
        size = max(1, int(len(self.P)*min(1, 2*BATCH/len(used))))

        def weld(some):                                    # only corners at the same point can be one vertex
            own = np.flatnonzero((at >= some.start) & (at < some.stop)) if size < len(self.P) else np.arange(len(at))
            spot = at[own]
            n, uv, ink = covered(used[own])
            first, went = alike([spot, *np.round(n*4096).astype("i4").T, *uv.view("<u4").T, ink])
            return own, went, spot[first], n[first], wrapped(uv[first], ink[first])

        rows, begin = [], 0
        for own, went, *row in together(weld, batches(len(self.P), size)):
            where[own] = went+begin
            begin += len(row[0])
            rows.append(row)
        spot, n, wrap = (np.concatenate(c) for c in zip(*rows))
        return self.P[spot], n, wrap, where, spot


# ---- the tree of nodes --------------------------------------------------------------------
def quaternion(R):
    """N rotation matrices as xyzw."""
    m = np.moveaxis(R, 0, -1)
    q = np.stack((m[0, 0]-m[1, 1]-m[2, 2], m[1, 1]-m[0, 0]-m[2, 2], m[2, 2]-m[0, 0]-m[1, 1], m[0, 0]+m[1, 1]+m[2, 2]))
    k = q.argmax(0)
    pick = np.stack((
        np.stack((1+q[0], m[1, 0]+m[0, 1], m[0, 2]+m[2, 0], m[2, 1]-m[1, 2])),
        np.stack((m[1, 0]+m[0, 1], 1+q[1], m[2, 1]+m[1, 2], m[0, 2]-m[2, 0])),
        np.stack((m[0, 2]+m[2, 0], m[2, 1]+m[1, 2], 1+q[2], m[1, 0]-m[0, 1])),
        np.stack((m[2, 1]-m[1, 2], m[0, 2]-m[2, 0], m[1, 0]-m[0, 1], 1+q[3]))))
    out = np.take_along_axis(pick, k[None, None], 0)[0].T
    return out/np.linalg.norm(out, axis=1, keepdims=True)


def matrix(q):
    long = np.linalg.norm(q, axis=1, keepdims=True)
    x, y, z, w = np.where(long > 1e-9, q/np.maximum(long, 1e-9), [0, 0, 0, 1]).T     # four noughts turn nothing
    return np.stack((1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w), 2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w),
                     2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)), 1).reshape(-1, 3, 3)


class Tree:
    """Every node of the file and how it stands on the one above it."""
    FIELDS = ("above", "order", "how", "T", "R", "S", "pre", "post", "Roff", "Rp", "Soff", "Sp")

    def __init__(self, **data):
        for k in self.FIELDS:
            setattr(self, k, data[k])
        n = len(self.above)
        depth = np.zeros(n, int)
        for _ in range(n):
            deeper = np.where(self.above >= 0, depth[self.above]+1, 0)
            if (deeper == depth).all():
                break
            depth = deeper
        self.levels = [np.flatnonzero(depth == d) for d in range(depth.max(initial=-1)+1)]
        self.Pre, self.Post = turn(self.pre, "XYZ"), turn(self.post, "XYZ").transpose(0, 2, 1)

    def turns(self, R, fourth):
        """Rotation matrices of all nodes, from angles in the order of each node or from quaternions with their fourth numbers apart."""
        out = np.empty((len(R), 3, 3))
        for k in np.unique(self.order):
            these = self.order == k
            out[these] = turn(R[these], ORDERS[k]) if k < QUATERNION else matrix(np.column_stack((R[these], fourth[these])))
        return self.Pre @ out @ self.Post

    def stand(self, T, L, S):
        """World matrices of all nodes from their places, turns and sizes."""
        n = len(T)
        t = T+self.Roff+self.Rp+np.einsum("nij,nj->ni", L, -self.Rp+self.Soff+self.Sp-S*self.Sp)
        W = np.zeros((n, 4, 4))
        W[:, 3, 3] = 1
        G, H = np.empty((n, 3, 3)), np.empty((n, 3, 3))     # the turn of each node, and the size that goes with it
        for level in self.levels:
            up = self.above[level]
            top = up < 0
            g, h, w = G[up], H[up], W[up]
            g[top], h[top], w[top] = np.eye(3), np.eye(3), np.eye(4)
            l, s = L[level], S[level][:, None, :]
            plain = g @ h @ (l*s)
            how = self.how[level]
            for kind in (0, 2):
                these = (how == kind) & ~top
                if these.any():
                    size = h[these] if kind == 0 else h[these]/np.where(np.abs(S[up[these]]) < 1e-9, 1, S[up[these]])[:, None, :]
                    plain[these] = g[these] @ l[these] @ (size*s[these])
            G[level] = g @ l
            H[level] = G[level].transpose(0, 2, 1) @ plain
            W[level, :3, :3] = plain
            W[level, :3, 3] = np.einsum("nij,nj->ni", w[:, :3, :3], t[level])+w[:, :3, 3]
        return W


# ---- clips --------------------------------------------------------------------------------
class Clip:
    """One animation. All its curves are read together, so a pose costs the same however many there are."""

    def __init__(self, name, begin, end, channel, layer, start, keys, mode, slopes, heavy, layers):
        self.name, self.begin, self.end = name, begin, end
        self.channel, self.layer, self.start = channel, layer, start
        self.t, self.v = keys
        self.mode, self.slopes, self.heavy, self.layers = mode, slopes, heavy, layers
        self.length = max(end-begin, 1e-6)
        n = len(start)-1
        which = np.repeat(np.arange(n), np.diff(start))
        self.low = float(self.t.min(initial=0))-1
        self.wide = float(self.t.max(initial=0))-self.low+2
        self.along = which*self.wide+(self.t-self.low)

    def values(self, time):
        """Every curve at a time in seconds from the start of the clip."""
        n = len(self.start)-1
        at = self.begin+time
        near = min(max(at, self.low+.5), self.low+self.wide-.5)
        i = np.searchsorted(self.along, np.arange(n)*self.wide+near-self.low, "right")-1
        first, last = self.start[:-1], self.start[1:]-1
        early, late = i < first, i >= last
        i = np.clip(i, first, np.maximum(last-1, first))
        j = np.minimum(i+1, last)
        a, b, t0, t1 = self.v[i], self.v[j], self.t[i], self.t[j]
        gap = np.maximum(t1-t0, 1e-9)
        u = np.clip((at-t0)/gap, 0, 1)
        mode = self.mode[i]
        out = np.where(mode == 1, a+(b-a)*u, np.where(mode == 3, b, a))
        swing = np.flatnonzero(mode == 4)                   # one of the four numbers of a turn, with the angle in its slope
        if len(swing):
            whole, part = self.slopes[i[swing], 0], u[swing]
            out[swing] = (a[swing]*np.sin((1-part)*whole)+b[swing]*np.sin(part*whole))/np.sin(whole)
        bend = np.flatnonzero(mode == 2)
        if len(bend):
            k, x = i[bend], u[bend]
            w0, w1 = self.heavy[k].T
            s = x.copy()
            uneven = (np.abs(w0-1/3)+np.abs(w1-1/3)) > 1e-3
            if uneven.any():
                for _ in range(12):
                    r = 1-s
                    f = 3*r*r*s*w0+3*r*s*s*(1-w1)+s**3-x
                    g = 3*r*r*w0+6*r*s*(1-w1-w0)+3*s*s*w1
                    s = np.clip(s-f/np.maximum(g, 1e-6), 0, 1)
            r, g = 1-s, gap[bend]
            p0, p3 = a[bend], b[bend]
            p1, p2 = p0+self.slopes[k, 0]*g*w0, p3-self.slopes[k, 1]*g*w1
            out[bend] = r**3*p0+3*r*r*s*p1+3*r*s*s*p2+s**3*p3
        return np.where(early, self.v[first], np.where(late, self.v[last], out))

    def onto(self, base, time):
        """Settings of the file with this clip laid over them, layer by layer."""
        now, found = base.copy(), self.values(time)
        for k, (weight, added) in enumerate(self.layers):
            these = self.layer == k
            at, v = self.channel[these], found[these]
            if k == 0:
                now[at] = v
            elif not added:
                now[at] += (v-now[at])*weight
            else:
                size = (at % 9 >= 6) & (at < self.nodes*9)
                now[at] = np.where(size, now[at]*(1+(v-1)*weight), now[at]+v*weight)
        return now


# ---- what is drawn ------------------------------------------------------------------------
class Solid(Mesh):
    """Triangles with a picture wrapped round them. `wrap` holds where on the picture, and a colour."""

    def __init__(self, positions, normals, wrap, corners, paint, map_uv=None):
        self.map_uv = map_uv
        self.positions, self.normals, self.wrap, self.corners, self.paint = positions, normals, wrap, corners, paint


class Moved(Mesh):
    """A solid that bones bend and shapes change. Only the bones and the amounts travel to the GPU."""

    def __init__(self, rest, skin, bones, shapes, amounts, reach):
        self.rest, self.skin, self.bones, self.shapes, self.amounts = rest, skin, bones, shapes, amounts
        self.positions = reach
        self.corners = rest.corners


def bent(p, skin, bones):
    """Where the bones take some points. The GPU does the same to all of them."""
    n = len(p)
    ways = skin.shape[1]//2
    w = skin[:, ways:].astype("f4")/65535
    M = np.einsum("nk,nkij->nij", w, bones[skin[:, :ways]])
    return (np.einsum("nij,nj->ni", M[:, :, :3], p)+M[:, :, 3]).astype("f4").reshape(n, 3)


def outer(p, bone, count, ways=26):
    """A few points that show how far a mesh reaches in any pose."""
    rng = np.random.default_rng(4)
    d = rng.normal(size=(ways, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    order = np.argsort(bone, kind="stable")
    at = np.searchsorted(bone[order], np.arange(count+1))
    keep = [np.empty(0, int)]
    for b in range(count):
        own = order[at[b]:at[b+1]]
        if len(own):
            own = own[::max(1, len(own)//20000)]
            keep.append(own[(p[own] @ d.T).argmax(0)])
    return np.unique(np.concatenate(keep))


# ---- reading a file -----------------------------------------------------------------------
def hidden(names, above, dim, levels):
    """Nodes the file does not mean to be seen, with the reason: hidden ones, spare levels of detail and collision shapes."""
    out = {}
    children = {}
    for i, k in enumerate(above):
        children.setdefault(int(k), []).append(i)
    for i, name in enumerate(names):
        if name.lower().startswith(HIDDEN):
            out[i] = "collision"
        elif i in dim:
            out[i] = "hidden"
        for k in levels.get(i, ()):
            out[k] = "detail"
    level = lambda name: re.search(r"[_\s-]lod[_\s-]?(\d)$", name, re.I)
    for group in children.values():
        named = {}
        for i in group:
            if m := level(names[i]):
                named.setdefault(names[i][:m.start()].lower(), []).append((int(m[1]), i))
        for found in named.values():
            for _, i in sorted(found)[1:]:
                out[i] = "detail"
    for i in range(len(names)):                         # what hangs from a spare level goes with it
        k = i
        while k >= 0:
            if out.get(k) == "detail":
                out[i] = "detail"
                break
            k = int(above[k])
    return out


def read(data, path, own=None, *, map_transforms=False):
    """Everything a model file shows, as a dictionary to keep as JSON and one of arrays.
    `own` holds what the user set: turn, height, materials."""
    own = own or {}
    file = READERS[path.suffix.lower()](data, path)
    nodes, T, moves, channels = file.nodes, file.tree, file.clips, len(file.shapes)
    n, joints, notes = len(nodes), Tree(**T), []
    unseen = hidden(nodes, T["above"], file.dim, file.levels)
    stirred = np.zeros(n, bool)
    for c in moves:
        k = c["channel"]
        stirred[k[k < 9*n]//9] = True
        stirred[(k[k >= 9*n+channels]-9*n-channels) % n] = True
    for level in joints.levels[1:]:
        stirred[level] |= stirred[T["above"][level]]
    nine = file.base[:9*n].reshape(n, 9)
    A, W = file.axes, joints.stand(nine[:, :3], joints.turns(nine[:, 3:6], file.base[-n:]), nine[:, 6:])

    # What is drawn, and with which material.
    shelf = paint.Shelf(path, own.get("pictures"), file.closed, map_transforms=map_transforms)
    used, paints, slots, colored = {}, [], {}, {}
    materials, called = own.get("materials", {}), set(file.materials.values()) or {"plain"}
    if unknown := [k for k in materials if k not in called | {"*"}]:
        raise ValueError(f"No material called {unknown[0]}. Here: "+", ".join(sorted(called)))

    def material(key):
        if key not in used:
            name = file.materials.get(key)
            used[key] = paint.gather(name, file.look(key, shelf), shelf, len(file.materials) <= 1, {**materials.get("*", {}), **materials.get("plain" if name is None else name, {})})
        return used[key]

    parts, arrays, size, polygons, taken, again = [], {}, 0, 0, set(), {}
    for id_, one in enumerate(file.drawn):
        where = [i for i in one.nodes if i not in unseen]
        form = one.form() if where else None
        shape = Shape(form) if form is not None else None
        if shape is None or shape.empty:
            continue
        skin, looks = form.skin, form.looks
        solid = skin is None and not looks and not stirred[where].any()
        once = len(where) == 1 and where[0] not in file.instances
        first = next(iter(shape.sheets), "")
        for node in where:
            copies = file.instances[node][0] if node in file.instances else 1
            polygons += shape.polygons*copies
            keys = one.wears(node) or [None]
            table = [material(k) for k in keys]
            slot = np.where((shape.slots >= 0) & (shape.slots < len(table)), shape.slots, 0).astype("i4")
            order = np.argsort(slot, kind="stable")
            found, begin = np.unique(slot[order], return_index=True)
            for s, keep in zip(found, np.split(order, begin[1:])):
                q = table[s]
                sheet = q["sheet"] if q["sheet"] in shape.sheets else first
                squares = {}
                for p, _ in q["pictures"].values():
                    squares.update(paint.tiles(p) if isinstance(p, Path) and not q["exact"] else {})
                pieces = [(None, keep)]
                if len(squares) > 1 and sheet in shape.sheets:
                    mid = shape.sheets[sheet][shape.tri[keep]].mean(1)
                    number = 1001+np.floor(mid[:, 0]).astype(int)+10*np.floor(mid[:, 1]).astype(int)
                    pieces = [(int(k), keep[number == k]) for k in np.unique(number)]
                for tile, tri in pieces:
                    ink = own.get("vertex_colors", q["exact"] or "base" not in q["pictures"])
                    kind = (keys[s], tile)
                    if kind not in slots:
                        slots[kind] = len(paints)
                        paints.append((q, tile))
                    known = (id_, int(s) if len(table) > 1 else 0, tile, sheet, bool(ink))
                    if known not in colored or solid and once:
                        p, n, wrap, corners, origin = shape.cut(tri, sheet, q["scale"], ink)
                        k = colored[known] = size
                        size += 1
                        if solid and once:                  # it never moves, so it is kept where it stands
                            M = A @ W[node] @ file.own[node]
                            p, n = p @ M[:3, :3].T+M[:3, 3], n @ np.linalg.pinv(M[:3, :3])
                            n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
                        arrays[f"{k}.p"], arrays[f"{k}.n"], arrays[f"{k}.w"], arrays[f"{k}.c"] = p.astype("f4"), n.astype("f4"), wrap, corners
                        if q["sheets"]:
                            # glTF indexes all sets together. Without supplied normals
                            # the reader expands UVs per corner before welding faces.
                            source = origin
                            if shape.points is not None:
                                source = np.empty(len(p), "i4")
                                source[corners] = shape.tri[tri].reshape(-1)
                            uses = ("packed" if "packed" in q["pictures"] else "ao", "normal", "glow")
                            if "packed" in q["pictures"] and "ao" in q["sheets"]:
                                uses += ("ao",)
                            uv = np.empty((len(p), len(uses), 2), "f4")
                            for j, use in enumerate(uses):
                                if use in q["sheets"]:
                                    uv[:, j] = shape.sheets[q["sheets"][use]][source]
                                    uv[:, j, 1] = 1-uv[:, j, 1]
                                else:
                                    uv[:, j] = wrap[:, :2]
                            arrays[f"{k}.uv"] = uv
                        if skin:
                            arrays[f"{k}.skin"], arrays[f"{k}.bones"], arrays[f"{k}.bind"] = skin[0][origin], skin[1], skin[2]
                        if looks:
                            back = np.argsort(origin, kind="stable")
                            begin = np.searchsorted(origin[back], np.arange(len(shape.P)+1))
                            rows, steps = [], []
                            for channel, stages in looks:
                                for full, index, move, tilt in stages:
                                    many = begin[index+1]-begin[index]
                                    whose = np.repeat(np.arange(len(index)), many)
                                    spot = back[np.repeat(begin[index], many)+np.arange(len(whose))-np.repeat(np.cumsum(many)-many, many)]
                                    row = np.zeros(len(spot), [("at", "<u4"), ("p", "<f4", 3), ("n", "<f4", 3)])
                                    row["at"], row["p"], row["n"] = spot, move[whose], tilt[whose]
                                    steps.append((channel, full, sum(map(len, rows)), len(row)))
                                    if (spot[1:] < spot[:-1]).any(): row = row[np.argsort(spot, kind="stable")]
                                    rows.append(row)
                            if any(map(len, rows)):          # a hat has the shapes of the face it sits on, and none may move it
                                arrays[f"{k}.looks"], arrays[f"{k}.steps"] = np.concatenate(rows), np.array(steps, float)
                    k = colored[known]
                    name = one.names[s] if one.names else nodes[node] or one.name or "part"
                    if one.split or len(found) > 1 and not one.names:
                        name += "."+q["name"]
                    if tile and len(pieces) > 1:
                        name += f".{tile}"
                    first_, k_ = name, again.get(name, 2)
                    for copy in range(copies):
                        while name in taken:
                            name, k_ = f"{first_}.{k_}", k_+1
                        taken.add(name)
                        part = dict(name=name, mesh=k, node=int(node), paint=slots[kind], still=bool(solid and once), bent=bool(skin) or f"{k}.looks" in arrays)
                        if node in file.instances:
                            part["instance"] = copy
                        parts.append(part)
                    again[first_] = k_
    if not parts:
        raise Broken("There is no surface to see in this file"+(". It only has "+", ".join(file.skipped) if file.skipped else ""))
    parts = gathered(parts, arrays)
    lost, asked = [], {}
    for q in used.values():
        lost += [[q["name"], use, n] for use, n in q["lost"]]
        notes += [f"{q['name']}: {n}" for n in q["notes"]]
    for i, k in enumerate(sorted({p["mesh"] for p in parts})):
        asked[k] = i
    arrays = {f"{asked[int(k.split('.')[0])]}.{k.split('.')[1]}": v for k, v in arrays.items() if int(k.split(".")[0]) in asked}
    for p in parts:
        p["mesh"] = asked[p["mesh"]]
    for k, v in T.items():
        arrays["tree."+k] = v
    arrays["tree.own"], arrays["tree.base"] = file.own, file.base
    for node, (count, rows) in file.instances.items():
        if node in unseen:
            continue
        local = np.tile(np.eye(4), (count, 1, 1))
        if "ROTATION" in rows:
            local[:, :3, :3] = matrix(rows["ROTATION"].astype(float))
        if "SCALE" in rows:
            local[:, :3, :3] *= rows["SCALE"][:, None, :]
        if "TRANSLATION" in rows:
            local[:, :3, 3] = rows["TRANSLATION"]
        arrays[f"instances.{node}"] = local
    for i, c in enumerate(moves):
        for k in ("channel", "layer", "start", "t", "v", "mode", "slopes", "heavy"):
            arrays[f"clip{i}.{k}"] = c[k]
    if loose := sum(1 for v in unseen.values() if v != "hidden"):
        notes.append(f"{loose} spare parts of the file are left out (lower levels of detail or collision shapes)")
    notes += file.notes
    if file.skipped:
        notes.append("Not drawn: "+", ".join(f"{n} {k}" for k, n in file.skipped.items()))
    meta = dict(version=file.version, form=file.form, made_with=file.maker, axes=A.tolist(), nodes=nodes, bones=sorted({nodes[b] for k, v in arrays.items() if k.endswith(".bones") for b in v}),
                parts=parts, shapes=file.shapes, clips=[dict(name=c["name"], begin=c["begin"], end=c["end"], layers=c["layers"]) for c in moves], polygons=polygons,
                materials=[q["name"] for q in used.values()], lost=lost, notes=notes, cameras=file.cameras, lights=file.lights, **({"unit": file.unit} if file.unit else {}))
    return meta, arrays, paints


def gathered(parts, arrays):
    """Join parts that stand still and share a material when there are very many, so each is not a draw of its own."""
    still_ = [p for p in parts if p["still"]]
    if len(still_) <= MANY:
        return sorted(parts, key=lambda p: p["mesh"])
    out, groups = [p for p in parts if not p["still"]], {}
    for p in still_:
        groups.setdefault(p["paint"], []).append(p)
    for group in groups.values():
        k = group[0]["mesh"]
        if len(group) > 1:
            each = [p["mesh"] for p in group]
            begin = spans([len(arrays[f"{m}.p"]) for m in each])
            corners = np.concatenate([arrays[f"{m}.c"]+b for m, b in zip(each, begin)]).astype("u4")
            for word in ("p", "n", "w", "uv"):
                if word == "uv" and f"{k}.uv" not in arrays:
                    continue
                arrays[f"{k}.{word}"] = np.concatenate([arrays[f"{m}.{word}"] for m in each])
            arrays[f"{k}.c"], arrays[f"{k}.nodes"], arrays[f"{k}.begin"] = corners, np.array([p["node"] for p in group]), begin
        out.append(dict(group[0], names=[p["name"] for p in group]))
    return sorted(out, key=lambda p: p["mesh"])


# ---- a model ready to draw ----------------------------------------------------------------
class Model:
    def __init__(self, meta, arrays, paints, place=None):
        self.meta, self.arrays = meta, arrays
        for a in arrays.values():
            a.setflags(write=False)
        self.tree = Tree(**{k: arrays["tree."+k] for k in Tree.FIELDS})
        self.own, self.base = arrays["tree.own"], arrays["tree.base"]
        self.nodes, self.parts, self.shapes = meta["nodes"], meta["parts"], meta["shapes"]
        self.axes = np.array(meta["axes"])
        self.place = np.eye(4) if place is None else np.asarray(place, float)
        self.turned = ~np.isclose(self.place, np.eye(4)).all()
        self.clips = []
        for i, c in enumerate(meta["clips"]):
            g = lambda k: arrays[f"clip{i}.{k}"]
            clip = Clip(c["name"], c["begin"], c["end"], g("channel"), g("layer"), g("start"), (g("t"), g("v")), g("mode"), g("slopes"), g("heavy"), c["layers"])
            clip.nodes = len(self.nodes)
            self.clips.append(clip)
        self.bones = sorted({int(b) for k, v in arrays.items() if k.endswith(".bones") for b in v})
        self.solids, self.bends = {}, {}
        for k in sorted({p["mesh"] for p in self.parts}):
            p, n, w, c = (arrays[f"{k}.{x}"] for x in "pnwc")
            self.solids[k] = (p, n, w, c)
            if f"{k}.skin" in arrays or f"{k}.looks" in arrays:
                skin = arrays.get(f"{k}.skin")
                bone = skin[:, 0].astype(int) if skin is not None else np.zeros(len(p), int)
                some = outer(p, bone, int(bone.max(initial=0))+1)
                self.bends[k] = skin, some, p[some], None if skin is None else skin[some]
        self.meshes, self.each = {}, {}
        for q in self.parts:
            key = q["mesh"], q["paint"]
            if key not in self.meshes:
                p, n, w, c = self.solids[q["mesh"]]
                if q["still"] and self.turned:
                    M = self.place
                    p, n = (p @ M[:3, :3].T+M[:3, 3]).astype("f4"), n @ np.linalg.inv(M[:3, :3])
                    n = (n/np.linalg.norm(n, axis=1, keepdims=True)).astype("f4")
                    p.setflags(write=False)
                    n.setflags(write=False)
                self.meshes[key] = Solid(p, n, w, c, paints[q["paint"]], arrays.get(f"{key[0]}.uv"))
        self.triangles = sum(len(self.solids[q["mesh"]][3])//3 for q in self.parts)
        self.moving = any(not q["still"] for q in self.parts) and bool(self.clips)
        self.main = max(range(len(self.parts)), key=lambda i: len(self.solids[self.parts[i]["mesh"]][0]))
        self._rest = None

    # Clips
    def clip(self, name):
        """A clip by its name, or by a part of it that only one has."""
        if isinstance(name, int) and 0 <= name < len(self.clips):
            return self.clips[name]
        plain = lambda s: re.sub(r"[^a-z0-9]", "", str(s).lower())
        want = plain(name)
        for test in (lambda c: c.name == name, lambda c: plain(c.name) == want, lambda c: plain(c.name).startswith(want), lambda c: want in plain(c.name)):
            found = [c for c in self.clips if want and test(c)]
            if found and (len(found) == 1 or test(found[0]) and found[0].name == name):
                return found[0]
        raise ValueError(f"No clip called {name}. "+("Here: "+", ".join(c.name for c in self.clips) if self.clips else "This model has none"))

    def plan(self, clip):
        """What plays when, as rows of clip, from, to, start, speed, loop and blend."""
        if clip in ("none", False):
            return []
        if clip is None or clip is True:
            return [dict(clip=self.clips[0])] if self.clips else []
        rows = [dict(r) if isinstance(r, dict) else dict(clip=r) for r in (clip if isinstance(clip, (list, tuple)) else [clip])]
        for r in rows:
            if extra := set(r)-{"clip", "from", "to", "start", "speed", "loop", "blend"}:
                raise ValueError(f"A clip has no {sorted(extra)[0]}. Use clip, from, to, start, speed, loop and blend")
            r["clip"] = self.clip(r["clip"])
        return sorted(rows, key=lambda r: r.get("from", 0))

    def settings(self, t, clip):
        """The numbers of every node and shape at a time, with turns as quaternions where two clips meet."""
        n = len(self.nodes)
        rows = self.plan(clip)
        now = None
        for k, r in enumerate(rows):
            begin, end = r.get("from", 0), r.get("to", np.inf)
            if k and t < begin:
                break
            c, at = r["clip"], (max(t-begin, 0) if k or "from" in r else t-begin)*r.get("speed", 1)+r.get("start", 0)
            if t > end:
                at = (end-begin)*r.get("speed", 1)+r.get("start", 0)
            at = at % c.length if r.get("loop", True) else float(np.clip(at, 0, c.length))
            v = c.onto(self.base, at)
            nine = v[:9*n].reshape(n, 9)
            new = [nine[:, :3], self.tree.turns(nine[:, 3:6], v[-n:]), nine[:, 6:], v[9*n:]]
            mix = 1.
            if now is not None and (wide := r.get("blend", .3)) > 0:
                u = float(np.clip((t-begin)/wide, 0, 1))
                mix = u*u*(3-2*u)
            if mix < 1:
                a, b = quaternion(now[1]), quaternion(new[1])
                b = np.where((a*b).sum(1, keepdims=True) < 0, -b, b)
                new = [now[0]*(1-mix)+new[0]*mix, matrix(a*(1-mix)+b*mix), now[2]*(1-mix)+new[2]*mix, now[3]*(1-mix)+new[3]*mix]
            now = new
        if now is None:
            nine = self.base[:9*n].reshape(n, 9)
            now = [nine[:, :3], self.tree.turns(nine[:, 3:6], self.base[-n:]), nine[:, 6:], self.base[9*n:]]
        return now

    def node(self, name):
        """A node by its name. `mixamorig:Head` also answers to Head."""
        for test in (lambda k: k == name, lambda k: k.lower() == name.lower(), lambda k: k.split(":")[-1].lower() == name.lower()):
            found = [i for i, k in enumerate(self.nodes) if test(k)]
            if found:
                return found[0]
        raise ValueError(f"No bone or part called {name}. Here: "+", ".join((self.meta["bones"] or self.nodes)[:60]))

    def stand(self, t=0., clip=None, pose=None):
        """World matrices of every node in metres, and the amounts of its shapes."""
        T, L, S, rest = self.settings(t, clip)
        W = self.tree.stand(T, L, S)
        if pose:
            up = self.place @ self.axes
            R = up[:3, :3]/np.cbrt(np.linalg.det(up[:3, :3]))
            turned = {}
            for name, angles in pose.items():
                a = np.asarray(angles, float)
                if a.shape != (3,) or not np.isfinite(a).all():
                    raise ValueError(f"Give {name} three angles in degrees")
                turned[self.node(name)] = R.T @ turn(a[None], "XYZ")[0] @ R        # said in the directions of the scene
            for level in self.tree.levels:
                for i in level:
                    if i in turned:
                        M = np.eye(4)
                        M[:3, :3] = turned[i]
                        M[:3, 3] = W[i, :3, 3]-turned[i] @ W[i, :3, 3]
                        under = [i]
                        for k in under:
                            W[k] = M @ W[k]
                            under += np.flatnonzero(self.tree.above == k).tolist()
        return self.place @ self.axes @ W, rest

    def at(self, t=0., clip=None, shapes=None, pose=None, *, measuring=False):
        """The parts at a time, as (name, mesh, matrix), and where every node is."""
        W, rest = self.stand(t, clip, pose)
        put = W @ np.linalg.pinv(self.stand(0, "none")[0]) if pose else None        # what a pose does to a part that is kept where it stands
        amounts, shown = rest[:len(self.shapes)].copy(), rest[len(self.shapes):]
        for name, v in (shapes or {}).items():
            near = [i for i, s in enumerate(self.shapes) if s.lower() == name.lower()]
            if not near:
                raise ValueError(f"No shape called {name}. "+("Here: "+", ".join(self.shapes) if self.shapes else "This model has none"))
            amounts[near[0]] = 100*float(v)
        out, done = [], {}
        for q in self.parts:
            k, i = q["mesh"], q["node"]
            mesh, M = self.meshes[k, q["paint"]], np.eye(4)
            if not q["still"]:
                M = W[i] @ self.own[i]
                if "instance" in q:
                    M = M @ self.arrays[f"instances.{i}"][q["instance"]]
            elif pose and f"{k}.nodes" in self.arrays:         # many parts in one mesh, each with its own node
                if k not in self.each:
                    self.each[k] = np.zeros((len(mesh.positions), 8), "u2")
                    self.each[k][:, 0], self.each[k][:, 4] = np.repeat(np.arange(len(self.arrays[f"{k}.nodes"])), np.diff(self.arrays[f"{k}.begin"])), 65535
                bones, some = put[self.arrays[f"{k}.nodes"]][:, :3].astype("f4"), slice(None, None, max(1, len(mesh.positions)//4000))
                mesh = Moved(mesh, self.each[k], bones, None, [], bent(mesh.positions[some], self.each[k][some], bones))
            elif pose:
                M = put[i]
            if q["bent"]:
                skin, some, p, held = self.bends[k]
                key = k, q["paint"], i
                if key not in done:
                    moves = self.changes(k, amounts)
                    bones = None
                    if skin is not None:
                        own = M
                        bones = W[self.arrays[f"{k}.bones"]] @ self.arrays[f"{k}.bind"] @ self.own[i]
                        bones = np.concatenate((bones, own[None]))[:, :3].astype("f4")
                    reach = p
                    for first, count, weight in (() if measuring else moves):
                        row = self.arrays[f"{k}.looks"][first:first+count]
                        spot = np.full(int(some.max())+1, -1)
                        spot[some] = np.arange(len(some))
                        near = row["at"] < len(spot)
                        near[near] = spot[row["at"][near]] >= 0
                        reach = reach.copy()
                        reach[spot[row["at"][near]]] += weight*row["p"][near]
                    if not measuring and bones is not None:
                        reach = bent(reach, held, bones)
                    done[key] = Moved(mesh, skin, bones, self.arrays.get(f"{k}.looks"), moves, reach)
                mesh = done[key]
                M = np.eye(4) if skin is not None else M
            if not measuring and (shown[i] <= 0 or abs(np.linalg.det(M[:3, :3])) < 1e-18):
                M = np.diag([WIDE, WIDE, WIDE, 1.])         # still there for the GPU, and too small to see
            out.append((q["name"], mesh, M))
        return out, W

    def changes(self, k, amounts):
        """Which stretches of the shape table move the points now, and how far."""
        out = []
        steps = self.arrays.get(f"{k}.steps")
        if steps is None:
            return out
        for c in np.unique(steps[:, 0]):
            own, v = steps[steps[:, 0] == c], amounts[int(c)]
            full = own[:, 1]
            share = np.zeros(len(own))
            if v <= full[0] or len(own) == 1:
                share[0] = v/full[0] if full[0] else 0
            else:
                j = min(int(np.searchsorted(full, v)), len(own)-1)
                u = (v-full[j-1])/max(full[j]-full[j-1], 1e-9)
                share[j-1], share[j] = 1-u, u
            out += [(int(s[2]), int(s[3]), float(w)) for s, w in zip(own, share) if abs(w) > 1e-5]
        return out

    def points(self, t=0., clip=None, most=60000):
        """Many points of the whole model in metres, where the GPU will draw them."""
        parts, _ = self.at(t, clip)
        out = []
        for _, mesh, M in parts:
            n = len(getattr(mesh, "rest", mesh).positions)
            pick = slice(None, None, max(1, n*len(parts)//most) if most else 1)
            out.append(vertices(mesh, pick) @ M[:3, :3].T+M[:3, 3])
        return np.concatenate(out)

    def extremes(self, turn):
        """Exact rest bounds. Copies that differ only in position share the same two extremes."""
        parts, _ = self.at(0, "none", measuring=True)
        low, high, seen = np.full(3, np.inf), np.full(3, -np.inf), {}
        for _, mesh, M in parts:
            p = getattr(mesh, "rest", mesh).positions
            R, shift = turn @ M[:3, :3], turn @ M[:3, 3]
            key = id(p), tuple(getattr(mesh, "amounts", ())), id(getattr(mesh, "bones", None)), R.tobytes()
            if key not in seen:
                a, b = np.full(3, np.inf), np.full(3, -np.inf)
                for pick in batches(len(p), 60000):
                    v = vertices(mesh, pick) @ R.T
                    a, b = np.minimum(a, v.min(0)), np.maximum(b, v.max(0))
                seen[key] = a, b
            a, b = seen[key]
            low, high = np.minimum(low, a+shift), np.maximum(high, b+shift)
        return low, high


def vertices(mesh, pick):
    """Apply shapes and bones only to the points in this piece."""
    if not isinstance(mesh, Moved): return mesh.positions[pick]
    p = mesh.rest.positions[pick]
    if mesh.amounts:
        p = p.copy()
        for first, count, w in mesh.amounts:
            row = mesh.shapes[first:first+count]
            if pick.step:                              # samples can come from older, unordered tables
                row = row[row["at"] % pick.step == 0]
                at = row["at"]//pick.step
            else:
                # New shape tables are in vertex order, so a batch only reads its own rows.
                a, b = np.searchsorted(row["at"], np.uint32([pick.start, pick.stop]))
                row = row[a:b]
                at = row["at"]-pick.start
            p[at] += w*row["p"]
    return bent(p, mesh.skin[pick], mesh.bones) if mesh.bones is not None else p
