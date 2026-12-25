"""The same thing with fewer triangles, and a picture that keeps what the triangles held.

A sculpture has a point every millimetre. Other programs want a tenth of that and a picture.
`thin` leaves out the points that tell the least, `unwrap` lays the surface flat in one square,
and `Sheet` paints there what the full surface shows: colour, finish and the fine shape."""
import numpy as np
from scipy.ndimage import distance_transform_edt, maximum_filter1d
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .schema import Problem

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


def thin(p, f, want, weight=None, even=2e-3):
    """Triangles of the points that matter most, at most about `want` of them. No point moves, so whatever a point
    holds stays true. `weight` is how much each point matters."""
    p = np.asarray(p, float); f = np.asarray(f, np.int64).reshape(-1, 3); f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]; N = len(p)
    if len(f) <= want: return f
    p = p-p.mean(0); p = p/np.abs(p).max(); full = facing(p, f); area = np.linalg.norm(full, axis=1); n = full/np.maximum(area, 1e-20)[:, None]; area = area if weight is None else area*np.asarray(weight)[f].mean(1)

    def planes(n, at, w):                                                # squared distance to a plane, as ten numbers
        d = -np.einsum("ij,ij->i", n, at); q = np.c_[n, d]; return np.stack([w*q[:, i]*q[:, j] for i in range(4) for j in range(i, 4)], 1)

    def add(Q, who, q):
        for k in range(10): Q[:, k] += np.bincount(who, q[:, k], N)

    def off(Q, x): X, Y, Z = x.T; return Q[:, 0]*X*X+2*Q[:, 1]*X*Y+2*Q[:, 2]*X*Z+2*Q[:, 3]*X+Q[:, 4]*Y*Y+2*Q[:, 5]*Y*Z+2*Q[:, 6]*Y+Q[:, 7]*Z*Z+2*Q[:, 8]*Z+Q[:, 9]
    Q = np.zeros((N, 10)); own = planes(n, p[f[:, 0]], area)
    for k in range(3): add(Q, f[:, k], own)
    del own
    a, b, many, _ = edges(f, N); rim = many == 1
    if rim.any():                                                        # an open edge keeps its line
        a, b = a[rim], b[rim]; side = np.sort(f[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), 1); whose = np.repeat(np.arange(len(f)), 3); key = side[:, 0]*N+side[:, 1]; order = np.argsort(key); face = whose[order[np.searchsorted(key[order], a*N+b)]]
        e = p[b]-p[a]; q = planes(unit(np.cross(e, n[face])), p[a], 4*(e*e).sum(1)); add(Q, a, q); add(Q, b, q)
    share = area.sum()/N; refused = []; tiny = .06*np.linalg.norm(full, axis=1).sum()/want      # squared, and too short to be missed: whatever folds there may go
    del full, n, area
    for turn in range(120):
        if len(f) <= want: break
        a, b, many, key = edges(f, N); E = len(a); both = Q[a]+Q[b]; long = ((p[a]-p[b])**2).sum(1); to_b, to_a = off(both, p[b]), off(both, p[a]); edgy = np.bincount(np.r_[a[many == 1], b[many == 1]], minlength=N) > 0
        swap = np.where((many != 1) & (edgy[a] != edgy[b]), edgy[a], to_a < to_b); cost = np.where(swap, to_a, to_b)+even*long*share; a, b = np.where(swap, b, a), np.where(swap, a, b); cost[edgy[a] & (many != 1)] = np.inf; cost[many > 2] = np.inf          # a goes to b
        if refused: cost[np.isin(key, np.concatenate(refused[-12:]))] = np.inf
        open_ = np.isfinite(cost)
        if not open_.any(): break
        able = open_ & (cost <= np.quantile(cost[open_], .55 if len(f) > 3*want else .35)); rank = np.full(E, E); order = np.argsort(cost); rank[order] = np.arange(E); rank[~able] = E
        least = np.full(N, E); np.minimum.at(least, a, rank); np.minimum.at(least, b, rank); pick = np.flatnonzero((rank == least[a]) & (rank == least[b]) & (rank < E)); pick = pick[np.argsort(rank[pick])][:max(8, (len(f)-want+1)//2)]
        # Two points that share more than the two corners beside their edge would fold the surface on itself.
        A, B = a[pick], b[pick]; x, y = np.r_[a, b], np.r_[b, a]; order = np.argsort(x, kind="stable"); x, y = x[order], y[order]; first = np.searchsorted(x, A); size = np.searchsorted(x, A, "right")-first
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
    return f


def charts(p, f, over):
    """Pieces that lie flat, one number for each triangle, and the axis each triangle faces. `over` is how often a triangle was in the way of another."""
    n = unit(facing(p, f)); see = n @ AXES.T; T = len(f); N = len(p); a = f[:, [0, 1, 2]].T.ravel(); b = f[:, [1, 2, 0]].T.ravel(); key = np.minimum(a, b).astype(np.int64)*N+np.maximum(a, b); order = np.argsort(key, kind="stable"); same = key[order][1:] == key[order][:-1]; i, j = order[:-1][same] % T, order[1:][same] % T
    axis = see.argmax(1)
    for _ in range(12):                                                  # neighbours agree, so that pieces are few and their rims short
        vote = np.zeros((T, 6)); np.add.at(vote, (i, axis[j]), 1); np.add.at(vote, (j, axis[i]), 1); new = np.where(see > .25, see+.45*vote, see-9).argmax(1)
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
        some = np.flatnonzero(ok & (W == w) & (H == h)); x, y = np.meshgrid(np.arange(w), np.arange(h)); x, y = x.ravel(), y.ravel()
        for s in np.array_split(some, max(1, len(some)*w*h//4000000+1)):
            X, Y = lo[s, :1]+x, lo[s, 1:]+y; u, v = X+.5-q[s, 0, :1], Y+.5-q[s, 0, 1:]; b = (u*d[s, 2, 1:2]-v*d[s, 2, :1])/det[s, None]; c = (v*d[s, 1, :1]-u*d[s, 1, 1:2])/det[s, None]; i, j = np.nonzero((b >= -1e-6) & (c >= -1e-6) & (b+c <= 1+1e-6) & (X >= 0) & (Y >= 0) & (X < size) & (Y < size))
            out.append((Y[i, j]*size+X[i, j], s[i], np.stack((1-b[i, j]-c[i, j], b[i, j], c[i, j]), 1).astype("f4")))
    return tuple(np.concatenate(a) for a in zip(*out)) if out else (np.zeros(0, int), np.zeros(0, int), np.zeros((0, 3), "f4"))


class Sheet:
    """A surface laid out in a square picture. `source` says which point each corner of the new mesh came from."""

    def __init__(self, p, f, size, detail=None, room=3):
        p = np.asarray(p, float); f = np.asarray(f, np.int64).reshape(-1, 3); self.size, self.p = size, p; over = np.zeros(len(f), int); detail = np.ones(len(p)) if detail is None else detail
        for attempt in range(6):
            piece, axis = charts(p, f, over); count = piece.max()+1; corner = f.ravel(); key = piece.repeat(3)*len(p)+corner; _, one, back = np.unique(key, return_index=True, return_inverse=True); source = corner[one]; tri = back.reshape(-1, 3); own = piece.repeat(3)[one]; way = axis.repeat(3)[one]
            q = np.stack(((p[source]*ACROSS[way]).sum(1), -(p[source]*UP[way]).sum(1)), 1); q *= np.exp(np.bincount(own, np.log(detail[source]), count)/np.bincount(own, minlength=count))[own, None]
            best = None                                                  # turned to where its box is smallest
            for a in np.radians(np.arange(0, 180, 7.5)):
                u = q @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]]); lo, hi = np.full((count, 2), np.inf), np.full((count, 2), -np.inf); np.minimum.at(lo, own, u); np.maximum.at(hi, own, u); size_ = (hi-lo).prod(1)
                if best is None: best, turned, box, r = size_.copy(), u-lo[own], hi-lo, np.zeros(count)
                else: new = size_ < .95*best; best[new], box[new], r[new] = size_[new], (hi-lo)[new], a; turned[new[own]] = (u-lo[own])[new[own]]
            q = turned; at = None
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
            deep = (p[source]*AXES[way]).sum(1); z = (deep[tri[tri_]]*part).sum(1); order = np.lexsort((-z, dot)); d, o = dot[order], tri_[order]; z = z[order]; top = np.r_[True, d[1:] != d[:-1]]; first = np.flatnonzero(top)[np.cumsum(top)-1]
            scale = low*np.exp(np.bincount(own, np.log(detail[source]), count)/np.bincount(own, minlength=count)); under = z[first]-z > 3/scale[piece[o]]; hidden = np.unique(o[under])
            if not len(hidden) or attempt == 5: break
            over[hidden] += 1
        keep = np.flatnonzero(top); self.dot, self.face, self.part = dot[order][keep], o[keep], part[order][keep]; self.source, self.f, self.uv, self.count = source, tri, (q/size).astype("f4"), count
        c, s = np.cos(r[own])[:, None], np.sin(r[own])[:, None]; x, y = ACROSS[way], -UP[way]; self.right, self.up = c*x-s*y, -(s*x+c*y)      # where the picture goes on the solid

    def spread(self, some, *values):
        """What the corners hold, at every dot of some triangles."""
        c = self.f[self.face[some]]; return [np.einsum("ij,ijk->ik", self.part[some], np.asarray(v, "f4")[c]) for v in values]

    def filled(self, value, kind="u1"):
        """A picture from the dots, carried on past every rim so that nothing bleeds in."""
        out = np.zeros((self.size*self.size, value.shape[1]), kind); out[self.dot] = value; out = out.reshape(self.size, self.size, -1)
        if not hasattr(self, "near"): bare = np.ones(self.size*self.size, bool); bare[self.dot] = False; self.near = distance_transform_edt(bare.reshape(self.size, -1), return_distances=False, return_indices=True).astype("i4")
        return out[tuple(self.near)]


def told(full, normal, p, n, *values, near=4):
    """What the full surface holds at some places, from the points beside them that face the same way."""
    tree = cKDTree(full, balanced_tree=False, compact_nodes=False); out = [np.empty((len(p), v.shape[1]), "f4") for v in values]
    for k in range(0, len(p), 1000000):
        c = slice(k, k+1000000); d, i = tree.query(p[c], near, workers=-1); w = np.maximum((normal[i]*n[c, None]).sum(2), .02)/(d*d+(.05*d[:, -1:])**2+1e-16); w /= w.sum(1, keepdims=True)
        for o, v in zip(out, values): o[c] = np.einsum("ij,ijk->ik", w, v[i])
    return out
