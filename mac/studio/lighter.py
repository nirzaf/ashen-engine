"""The same thing with fewer triangles, and a picture that keeps what the triangles held.

A sculpture has a point every millimetre. Other programs want a tenth of that and a picture.
`thin` leaves out the points that tell the least, `unwrap` lays the surface flat in one square,
and `Sheet` paints there what the full surface shows: colour, finish and the fine shape."""
from copy import copy
from functools import cached_property

import numpy as np
from scipy.ndimage import distance_transform_edt, maximum_filter1d
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .crew import each, every, hands
from .once import lasting
from .schema import Problem
from .threads import batches, together

AXES = np.concatenate((np.eye(3), -np.eye(3)))
ACROSS = np.array([[0, 1, 0], [-1, 0, 0], [1, 0, 0], [0, -1, 0], [1, 0, 0], [-1, 0, 0]], float)     # which way is right, and
UP = np.cross(AXES, ACROSS)                                                                         # up, on a piece that faces each axis


MIX = np.array([-7046029254386353131, 6952095180373563373, 1])                                    # three numbers as one


def unit(v): return v/np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-20)


def facing(p, f): a, b, c = p[f[:, 0]], p[f[:, 1]], p[f[:, 2]]; return np.cross(b-a, c-a)


def edges(f, count):
    """Every edge once, as two points, and how many triangles share it."""
    a, b = np.concatenate((f[:, 0], f[:, 1], f[:, 2])).astype(np.int64), np.concatenate((f[:, 1], f[:, 2], f[:, 0])).astype(np.int64)
    key, many = np.unique(np.minimum(a, b)*count+np.maximum(a, b), return_counts=True); return key//count, key % count, many, key


PIECE = 200000                                                                                   # triangles that go through together


def pieces(p, f, many):
    """Which of `many` pieces each triangle belongs to, halved again and again where they are longest."""
    c = np.concatenate(together(lambda i: p[f[i]].mean(1).astype("f4"), batches(len(f), 200000))); out = np.zeros(len(f), np.int32)
    def halved(i, n):
        if n == 1: return [i]
        x = c[i, np.argmax(np.ptp(c[i], axis=0))]; low = n//2; at = len(i)*low//n; cut = np.argpartition(x, at); return sum(together(lambda q: halved(*q), [(i[cut[at:]], n-low), (i[cut[:at]], low)]), [])
    for k, i in enumerate(halved(np.arange(len(f)), many)): out[i] = k
    return out


def thin(p, f, want, weight=None, even=2e-3, held=None):
    """Triangles of the points that matter most, at most about `want` of them. No point moves, so whatever a point
    holds stays true. `weight` is how much each point matters."""
    p = np.asarray(p, float); f = np.asarray(f, np.int64).reshape(-1, 3); f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]; N = len(p); Q = share = None
    if len(f) <= want: return f
    p = p-p.mean(0); p = p/np.abs(p).max(); weight = np.ones(N) if weight is None else np.asarray(weight); many = len(f)//PIECE
    if many > 1 and len(f) > 6*want:                                     # first piece by piece on all cores, down to three times that, while the seams stay
        own = pieces(p, f, many)
        def cut(k): g = f[own == k]; on = np.zeros(N, bool); on[g] = True; who = np.flatnonzero(on); new = np.empty(N, np.int64); new[who] = np.arange(len(who)); return who, new[g]
        cuts = together(cut, range(many)); whose = [who for who, _ in cuts]; seen = np.bincount(np.concatenate(whose), minlength=N)
        if held is not None: seen[held] = 2
        jobs = together(lambda q: (p[q[0]], q[1], 3*want*len(q[1])//len(f), weight[q[0]], even, seen[q[0]] > 1), cuts)
        Q = np.zeros((N, 10)); full = np.concatenate(together(lambda i: np.linalg.norm(facing(p, f[i]), axis=1), batches(len(f), 200000))); share = (full*weight[f].mean(1)).sum()/N; f = []
        for who, (g, q) in zip(whose, each(piece, jobs)): f.append(who[g]); Q[who] += q
        f = np.concatenate(f)
    return thinned(p, f, want, weight, even, np.zeros(N, bool) if held is None else held, Q, share)[0]


def piece(job): return thinned(*job)


def thinned(p, f, want, weight, even, held, Q=None, share=None):
    """thin() for one piece, whose `held` points stay, and what each point it kept has taken on. `Q` and `share` when that is known from before."""
    N = len(p); full = facing(p, f); area = np.linalg.norm(full, axis=1); n = full/np.maximum(area, 1e-20)[:, None]; tiny = .06*area.sum()/want; area = area*weight[f].mean(1)      # tiny: squared, and too short to be missed: whatever folds there may go

    def planes(n, at, w):                                                # squared distance to a plane, as ten numbers
        d = -np.einsum("ij,ij->i", n, at); q = np.c_[n, d]; return np.stack([w*q[:, i]*q[:, j] for i in range(4) for j in range(i, 4)], 1)

    def add(Q, who, q):
        for k in range(10): Q[:, k] += np.bincount(who, q[:, k], N)

    def off(Q, x): X, Y, Z = x.T; return Q[:, 0]*X*X+2*Q[:, 1]*X*Y+2*Q[:, 2]*X*Z+2*Q[:, 3]*X+Q[:, 4]*Y*Y+2*Q[:, 5]*Y*Z+2*Q[:, 6]*Y+Q[:, 7]*Z*Z+2*Q[:, 8]*Z+Q[:, 9]
    if Q is None:
        Q = np.zeros((N, 10)); own = planes(n, p[f[:, 0]], area)
        for k in range(3): add(Q, f[:, k], own)
        a, b, many, _ = edges(f, N); rim = (many == 1) & ~(held[a] & held[b])
        if rim.any():                                                    # an open edge keeps its line
            a, b = a[rim], b[rim]; side = np.sort(f[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), 1); whose = np.repeat(np.arange(len(f)), 3); key = side[:, 0]*N+side[:, 1]; order = np.argsort(key); face = whose[order[np.searchsorted(key[order], a*N+b)]]
            e = p[b]-p[a]; q = planes(unit(np.cross(e, n[face])), p[a], 4*(e*e).sum(1)); add(Q, a, q); add(Q, b, q)
        del own; share = area.sum()/N
    refused = []
    del full, n, area
    for turn in range(120):
        if len(f) <= want: break
        a, b, many, key = edges(f, N); E = len(a); both = Q[a]+Q[b]; long = ((p[a]-p[b])**2).sum(1); to_b, to_a = off(both, p[b]), off(both, p[a]); edgy = np.bincount(np.r_[a[many == 1], b[many == 1]], minlength=N) > 0
        swap = np.where((many != 1) & (edgy[a] != edgy[b]), edgy[a], to_a < to_b); cost = np.where(swap, to_a, to_b)+even*long*share; a, b = np.where(swap, b, a), np.where(swap, a, b); cost[edgy[a] & (many != 1)] = np.inf; cost[many > 2] = np.inf; cost[held[a]] = np.inf          # a goes to b
        if refused: cost[np.isin(key, np.concatenate(refused[-12:]))] = np.inf
        open_ = np.isfinite(cost)
        if not open_.any(): break
        able = open_ & (cost <= np.quantile(cost[open_], .55 if len(f) > 3*want else .35)); able = np.flatnonzero(able); order = np.argsort(cost[able]); able = able[order]; u, v = a[able], b[able]; rank = np.arange(len(able))       # the cheapest first
        least = np.full(N, E); np.minimum.at(least, u, rank); np.minimum.at(least, v, rank); pick = able[(rank == least[u]) & (rank == least[v])][:max(8, (len(f)-want+1)//2)]
        # Two points that share more than the two corners beside their edge would fold the surface on itself.
        A, B = a[pick], b[pick]; goes = np.zeros(N, bool); goes[A] = True; u, v = goes[a], goes[b]; x, y = np.r_[a[u], b[v]], np.r_[b[u], a[v]]; order = np.argsort(x, kind="stable"); x, y = x[order], y[order]; first = np.searchsorted(x, A); size = np.searchsorted(x, A, "right")-first
        whose = np.repeat(np.arange(len(A)), size); at = np.arange(size.sum())-np.repeat(np.cumsum(size)-size, size)+first[whose]; o = y[at]; t = B[whose]; k = np.minimum(o, t)*N+np.maximum(o, t); j = np.minimum(np.searchsorted(key, k), E-1)
        shared = np.bincount(whose, (key[j] == k) & (o != t), len(A)); fine = (shared == many[pick]) | (long[pick] < tiny); A, B = A[fine], B[fine]; go = np.arange(N); go[A] = B
        for _ in range(6):                                               # nothing may turn over or become a needle
            g = go[f]; moved = (g != f).any(1) & (g[:, 0] != g[:, 1]) & (g[:, 1] != g[:, 2]) & (g[:, 0] != g[:, 2]); was, now = facing(p, f[moved]), facing(p, g[moved]); lw, ln = np.linalg.norm(was, axis=1), np.linalg.norm(now, axis=1)
            far, near = (np.maximum.reduce([((p[c[:, i]]-p[c[:, i-1]])**2).sum(1) for i in range(3)]) for c in (g[moved], f[moved])); bad = ((was*now).sum(1) < .3*lw*ln) | (ln < .04*far) & (ln*near < lw*far); bad &= far > tiny
            if not bad.any(): break
            c = f[moved][bad].ravel(); c = c[go[c] != c]; go[c] = c
        refused.append(key[pick[go[a[pick]] == a[pick]]]); moved = np.flatnonzero(go != np.arange(N))
        if not len(pick): break
        np.add.at(Q, go[moved], Q[moved]); f = go[f]; f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]
        if turn % 3 == 2: _, one, back, twice = np.unique(np.sort(f, 1) @ MIX, return_index=True, return_inverse=True, return_counts=True); f = f[twice[back] == 1] if twice.max() > 1 else f      # two that lie back to back hold nothing between them
    return f, Q


FAR = (96, 800), (44, 320), (18, 96)                                    # up to so many dots high, this many triangles show all there is to see


@lasting
def simpler(of):
    """The corners of a figure in at most about so many triangles. They hold for every pose, as no point moves."""
    p, corners, want = of; return np.asarray(thin(p, corners, want), "u4").ravel()


def afar(scene, camera, high, most, count):
    """People in as many triangles as their size in the picture can show, for a renderer that lays out each of them by itself
    and can draw `most`. When that is still too much, those who are nearer follow."""
    lens = high*.5/np.tan(np.radians(camera.fov)/2); whole = scene.objects
    some = {i: lens*o.reach/np.maximum(np.linalg.norm(o.records[:, 3:12:4]-camera.eye, axis=1), .01) for i, o in enumerate(whole) if hasattr(o, "form") and hasattr(o, "records") and o.count}
    for ease in (1, 1.5, 2.25, 3.4, 5, 7.6):
        level = {i: (dots[:, None] < [d*ease for d, _ in FAR]).sum(1) for i, dots in some.items()}
        need = [(i, k) for i, own in level.items() for k in np.unique(own) if k]; made = dict(zip(need, every(simpler, [(whole[i].form.positions, whole[i].form.corners, FAR[k-1][1]) for i, k in need]))); scene.objects = []
        for i, o in enumerate(whole):
            for k in np.unique(level[i]) if i in level else ():
                part = o.subset(on := np.flatnonzero(level[i] == k)); part.who = o.who[on]
                if k: part.known_as = f"{o.known_as}.{k}"; part.mesh = copy(o.mesh); part.mesh.corners = made[i, k]
                scene.objects.append(part)
            if i not in level: scene.objects.append(o)
        if sum(map(count, scene.objects)) <= most: break


def charts(p, f, over):
    """Pieces that lie flat, one number for each triangle, and the axis each triangle faces. `over` is how often a triangle was in the way of another."""
    n = unit(facing(p, f)); see = n @ AXES.T; T = len(f); N = len(p); a = f[:, [0, 1, 2]].T.ravel(); b = f[:, [1, 2, 0]].T.ravel(); key = np.minimum(a, b).astype(np.int64)*N+np.maximum(a, b); order = np.argsort(key, kind="stable"); same = key[order][1:] == key[order][:-1]; i, j = order[:-1][same] % T, order[1:][same] % T
    axis = see.argmax(1)
    for _ in range(12):                                                  # neighbours agree, so that pieces are few and their rims short
        vote = np.bincount(np.r_[i*6+axis[j], j*6+axis[i]], minlength=6*T).reshape(T, 6); new = np.where(see > .25, see+.45*vote, see-9).argmax(1)
        if (new == axis).all(): break
        axis = new
    join = (axis[i] == axis[j]) & (over[i] == over[j]); piece = connected_components(coo_matrix((np.ones(join.sum(), "u1"), (i[join], j[join])), (T, T)), directed=False)[1]; return piece.astype(np.int64), axis


def packed(w, h, size, cell=4):
    """Lay boxes in a square, the largest first, each as low as it goes. None when they do not fit."""
    n = size//cell; w, h = (np.ceil(v/cell).astype(int) for v in (w, h)); sky = np.zeros(n, int); at = np.zeros((len(w), 2))
    if w.max() > n or h.max() > n or (w*h).sum() > n*n: return None
    for k in np.argsort(-np.maximum(w, h)*1000-np.minimum(w, h), kind="stable"):
        top = maximum_filter1d(sky, w[k], origin=-(w[k]//2), mode="constant", cval=n)[:n-w[k]+1]; x = int(top.argmin()); y = int(top[x])
        if y+h[k] > n: return None
        at[k] = x*cell, y*cell; sky[x:x+w[k]] = y+h[k]
    return at


def cover(q, f, size):
    """The dots each triangle covers in a square, as (dot, triangle, how much of each corner)."""
    q = q[f]; lo = np.floor(q.min(1)-.5).astype(int); hi = np.ceil(q.max(1)-.5).astype(int); span = np.maximum(hi-lo+1, 1); d = q-q[:, :1]; det = d[:, 1, 0]*d[:, 2, 1]-d[:, 1, 1]*d[:, 2, 0]; ok = np.abs(det) > 1e-12; W, H = (2**np.ceil(np.log2(span[:, k])).astype(int) for k in (0, 1)); out = []
    for w, h in np.unique(np.c_[W, H][ok], axis=0):
        some = np.flatnonzero(ok & (W == w) & (H == h)); x, y = np.meshgrid(np.arange(w), np.arange(h)); out += [(s, x.ravel(), y.ravel()) for s in np.array_split(some, len(some)*w*h//400000+1)]
    def dots(job):
        s, x, y = job; X, Y = lo[s, :1]+x, lo[s, 1:]+y; u, v = X+.5-q[s, 0, :1], Y+.5-q[s, 0, 1:]; b = (u*d[s, 2, 1:2]-v*d[s, 2, :1])/det[s, None]; c = (v*d[s, 1, :1]-u*d[s, 1, 1:2])/det[s, None]; i, j = np.nonzero((b >= -1e-6) & (c >= -1e-6) & (b+c <= 1+1e-6) & (X >= 0) & (Y >= 0) & (X < size) & (Y < size))
        return Y[i, j]*size+X[i, j], s[i], np.stack((1-b[i, j]-c[i, j], b[i, j], c[i, j]), 1).astype("f4")
    return tuple(np.concatenate(a) for a in zip(*together(dots, out))) if out else (np.zeros(0, int), np.zeros(0, int), np.zeros((0, 3), "f4"))


class Sheet:
    """A surface laid out in a square picture. `source` says which point each corner of the new mesh came from."""

    def __init__(self, p, f, size, detail=None, room=3):
        p = np.asarray(p, float); f = np.asarray(f, np.int64).reshape(-1, 3); self.size, self.p = size, p; over = np.zeros(len(f), int); detail = np.ones(len(p)) if detail is None else detail
        for attempt in range(6):
            piece, axis = charts(p, f, over); count = piece.max()+1; corner = f.ravel(); key = piece.repeat(3)*len(p)+corner; _, one, back = np.unique(key, return_index=True, return_inverse=True); source = corner[one]; tri = back.reshape(-1, 3); own = piece.repeat(3)[one]; way = axis.repeat(3)[one]
            q = np.stack(((p[source]*ACROSS[way]).sum(1), -(p[source]*UP[way]).sum(1)), 1); q *= np.exp(np.bincount(own, np.log(detail[source]), count)/np.bincount(own, minlength=count))[own, None]
            best, r = np.full(count, np.inf), np.zeros(count); order = np.argsort(own, kind="stable"); x, y = q[order].T; first = np.flatnonzero(np.diff(own[order], prepend=-1))      # turned to where its box is smallest
            for a in np.radians(np.arange(0, 180, 7.5)):
                u, v = x*np.cos(a)+y*np.sin(a), y*np.cos(a)-x*np.sin(a); size_ = np.prod([np.maximum.reduceat(k, first)-np.minimum.reduceat(k, first) for k in (u, v)], 0); new = size_ < .95*best; best[new], r[new] = size_[new], a
            c, s = np.cos(r[own]), np.sin(r[own]); q = np.stack((q[:, 0]*c+q[:, 1]*s, q[:, 1]*c-q[:, 0]*s), 1); lo, hi = (k.reduceat(q[order], first, axis=0) for k in (np.minimum, np.maximum)); q -= lo[own]; box = hi-lo; at = None
            while at is None:
                low, high = 0., 2*size/max(np.sqrt(box.prod(1).sum()), box.max(), 1e-12)
                for _ in range(18):                                      # as large as fits
                    mid = (low+high)/2; got = packed(*(np.ceil(box*mid)+2*room).T, size)
                    if got is None: high = mid
                    else: low, at = mid, got
                if at is None:                                           # too many pieces for it, so they get more room
                    if size >= 16384: raise Problem("name", f"Its surface falls into {count:,} pieces, more than one picture holds. Take fewer triangles")
                    size *= 2; self.size = size
            q = q*low+at[own]+room; dot, tri_, part = cover(q, tri, size)
            bare = np.flatnonzero(np.bincount(piece[tri_], minlength=count)[piece] == 0)      # a piece too thin to cover the middle of any dot has the dots it lies on
            if len(bare): x, y = np.floor(q[tri[bare]].mean(1)).astype(int).T; dot, tri_, part = np.r_[dot, y*size+x], np.r_[tri_, bare], np.r_[part, np.full((len(bare), 3), 1/3, "f4")]
            deep = (p[source]*AXES[way]).sum(1); z = (deep[tri[tri_]]*part).sum(1); twice = np.bincount(dot, minlength=size*size)[dot] > 1; i = np.flatnonzero(twice); order = i[np.lexsort((-z[i], dot[i]))]      # only where two lie on one dot does it matter which is on top
            d, o, z = dot[order], tri_[order], z[order]; top = np.diff(d, prepend=-1) > 0; first = np.flatnonzero(top)[np.cumsum(top)-1]
            scale = low*np.exp(np.bincount(own, np.log(detail[source]), count)/np.bincount(own, minlength=count)); hidden = np.unique(o[z[first]-z > 3/scale[piece[o]]])
            if len(hidden)*20000 < max(len(f), 20000) or attempt == 5: break          # one or two in a hundred thousand is a few dots, not worth another round
            over[hidden] += 1
        mine = np.full(size*size, -1); mine[dot[~twice]] = np.flatnonzero(~twice); mine[d[top]] = order[top]; keep = mine[mine >= 0]; self.dot, self.face, self.part = dot[keep], tri_[keep], part[keep]; self.source, self.f, self.uv, self.count = source, tri, (q/size).astype("f4"), count
        c, s = np.cos(r[own])[:, None], np.sin(r[own])[:, None]; x, y = ACROSS[way], -UP[way]; self.right, self.up = c*x-s*y, -(s*x+c*y)      # where the picture goes on the solid

    def spread(self, some, *values):
        """What the corners hold, at every dot of some triangles."""
        values = [np.asarray(v, "f4") for v in values]; out = [np.empty((len(some), v.shape[1]), "f4") for v in values]
        def fill(i):
            c, part = self.f[self.face[some[i]]], self.part[some[i]]
            for o, v in zip(out, values): o[i] = np.einsum("ij,ijk->ik", part, v[c])
        together(fill, batches(len(some), 200000)); return out

    @cached_property
    def near(self):
        """The dot beside every place in the picture that has none."""
        bare = np.ones(self.size*self.size, bool); bare[self.dot] = False; return distance_transform_edt(bare.reshape(self.size, -1), return_distances=False, return_indices=True).astype("i4")

    def filled(self, value, kind="u1"):
        """A picture from the dots, carried on past every rim so that nothing bleeds in."""
        out = np.zeros((self.size*self.size, value.shape[1]), kind); out[self.dot] = value; out = out.reshape(self.size, self.size, -1)
        return np.concatenate(together(lambda i: out[tuple(self.near[:, i])], batches(self.size, 256)))


def told(full, normal, p, n, *values, near=4):
    """What the full surface holds at some places, from the points beside them that face the same way."""
    tree = cKDTree(full, balanced_tree=False, compact_nodes=False); out = [np.empty((len(p), v.shape[1]), "f4") for v in values]
    for k in range(0, len(p), 1000000):
        c = slice(k, k+1000000); d, i = tree.query(p[c], near, workers=hands()); w = np.maximum((normal[i]*n[c, None]).sum(2), .02)/(d*d+(.05*d[:, -1:])**2+1e-16); w /= w.sum(1, keepdims=True)
        for o, v in zip(out, values): o[c] = np.einsum("ij,ijk->ik", w, v[i])
    return out
