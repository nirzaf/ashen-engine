"""A real head and real hair from pictures of a person from several sides.

The head is Ashen's own person, stretched until its face is the one in the pictures, so there is skin under the
fringe and behind the ears. The hair is a thing of its own on top: found in every picture by its fine lines, held by
all outlines at once, grown strand by strand along the way it runs, with every loose lock where the pictures agree."""
from __future__ import annotations
from copy import copy
from dataclasses import dataclass
import numpy as np
from scipy.interpolate import RBFInterpolator
from scipy.ndimage import binary_closing, distance_transform_edt as beyond, gaussian_filter as blur, label, map_coordinates
from scipy.optimize import differential_evolution
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .knobs import outline
from .crew import hands
from .threads import together

GREY = np.array([.3, .5, .2])
FINE, BUSY = .014, .55                           # hair has about ten times the fine light and dark of skin
STEP = .2                                        # how fine the solid of the hair is, in centimetres
LOOSE = .8                                       # what is thinner than twice this is a loose lock and no part of the solid
BROWS, EYES, NOSE, MOUTH = slice(0, 12), slice(12, 24), slice(24, 48), slice(48, 68)      # the marks in around.FACE
RUNS = (0, 1, 3, 4, 6, 7, 9, 10)                 # marks along a brow that go on to the next one
straight = lambda c: np.where(c < .04045, c/12.92, ((c+.055)/1.055)**2.4)
unit = lambda v: v/np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


@dataclass
class Seen:
    """What one close picture says."""
    view: object
    rgb: np.ndarray
    own: np.ndarray                              # the person
    hair: np.ndarray
    size: float                                  # dots in a centimetre
    skin: np.ndarray                             # how far away the bare head is, for every other dot


def sample(a, px, order=1):
    return map_coordinates(a, [px[:, 1]-.5, px[:, 0]-.5], order=order, mode="nearest")


def laid(q):
    """A picture as its camera would have seen it, once the ways it differs from the others are taken out of it."""
    if q.shift is None: return q
    u = q.on(np.stack(np.meshgrid(np.arange(q.wide)+.5, np.arange(q.tall)+.5), -1)); at = [u[..., 1]-.5, u[..., 0]-.5]; pull = lambda a: map_coordinates(a, at, order=1, mode="nearest")
    out = copy(q); out.rgb, out.mask, out.shift = np.stack([pull(q.rgb[..., c]) for c in range(3)], -1), pull(q.mask), None; return out


def nearest(view, p, shape, step):
    """How far away the nearest of some places is in every cell of a picture, and each place's own cell and distance."""
    tall, wide = shape[0]//step+1, shape[1]//step+1; i = np.floor(view(p)/step).astype(int); far = (p-view.mid) @ view.turn[1]; ok = ((i >= 0) & (i < [wide, tall])).all(1)
    D = np.full((tall, wide), 1e3, "f4"); np.minimum.at(D, (i[ok, 1], i[ok, 0]), far[ok]); return D, np.clip(i, 0, [wide-1, tall-1]), far, ok


class Hull:
    """What the outlines of all pictures allow, loose locks left out, as centimetres outside it."""

    def __init__(self, seen, low, high, step=.4):
        n = np.ceil((np.asarray(high)-low)/step).astype(int); at = np.stack(np.meshgrid(*[a+np.arange(k)*step for a, k in zip(low, n)], indexing="ij"), -1).reshape(-1, 3); far = np.stack(together(lambda k: sample(outline(seen[k][0], seen[k][1], LOOSE).astype("f4"), seen[k][1](at)), seen))
        self.low, self.step, self.far = np.asarray(low, float), step, blur(np.partition(far, len(far)-2, 0)[-2].reshape(n), .8); self.slope = np.stack(np.gradient(self.far, step), -1)

    def __call__(self, p): return self._at(self.far, p)
    def _at(self, a, p): return map_coordinates(a, ((p-self.low)/self.step).T, order=1, mode="nearest")
    def out(self, p): return unit(np.stack([self._at(self.slope[..., k], p) for k in range(3)], -1))


def listened(straight_, views, face, start, seed=2):
    """Where the ears are and how they stand, by the edge of an ear in every picture from beside at once: how to lay the plain one there, or None where hair covers them."""
    from . import human, visage
    plain = human.ear({})[0]; turn, at = plain["turn"], np.array(plain["at"])-visage.MIDDLE; line = np.array(plain["strokes"][0]["outline"], float); line = np.concatenate((line, line[:1])); s = np.linspace(0, len(line)-1, 49)[:-1]; line = np.stack([np.interp(s, np.arange(len(line)), line[:, k]) for k in (0, 1)], 1)
    line = blur(line, (1.5, 0), mode="wrap"); line = line+.16*unit(line-line.mean(0)); mid = at+np.array([1.45, .4, .2]) @ turn.T; rim = np.c_[line, np.full(len(line), .2)] @ turn.T+at-mid; W = []
    for k, q in straight_.items():
        v = views[k]; side = np.degrees(np.arctan2(-v.eye[0], -v.eye[1]))
        if not 20 < abs(side) < 120: continue
        y, u, some = q.rgb.astype(float) @ GREY, np.exp(v.v[3]), []
        for r in (.35, .12): gy, gx = np.gradient(blur(y, .4*r*u)); m = np.sqrt(blur(gx*gx+gy*gy, 1.2*u))+1e-4; some.append((blur(gx/m, r*u), blur(gy/m, r*u)))
        W.append((v, np.sign(v.eye[0]), some))
    if len(W) < 3: return None

    def put(x, p, side):
        R = Rotation.from_euler("zyx", x[5:8].T, degrees=True).as_matrix(); q = np.einsum("nij,npj->npi", R, p[None]*np.stack((x[3], x[3], x[3]*x[4]), 1)[:, None])+x[[2, 0, 1]].T[:, None]; return q*[side, 1, 1]+x[8][:, None, None]*[1, 0, 0]

    from .around import MARKS
    from .eyes import NAMES, PART
    end, brow = np.sort(face[PART[MARKS] == list(NAMES).index("nose")][:, 2])[:3].mean(), face[BROWS][:, 2].max(); usual = np.array([(start+2.1, 1.3), (.5*(end+brow), .8), (7.7, 1.2), (1., .2), (1., .12), (0, 20), (0, 14), (0, 12), (0, .35)])      # an ear stands between the brows and the end of the nose, on everybody
    def off(x, fine, each=False):
        x = np.asarray(x, float); x = x.reshape(9, -1); got = []
        for v, side, some in W:
            u = v(put(x, rim, side)); t = np.roll(u, -1, 1)-np.roll(u, 1, 1); n = unit(np.stack((t[..., 1], -t[..., 0]), -1)).reshape(-1, 2); gx, gy = (sample(a, u.reshape(-1, 2)) for a in some[fine]); got.append(np.abs(gx*n[:, 0]+gy*n[:, 1]).reshape(u.shape[:2]).mean(1))
        got = np.sort(np.tanh(np.array(got)/.7), 0)[len(got)//5:].mean(0); return -got+.02*(((x-usual[:, :1])/usual[:, 1:])**2).sum(0)
    box = [(start-.5, start+4.5), (face[NOSE][:, 2].min()-1, face[BROWS][:, 2].max()+2), (6.5, 10.5), (.8, 1.5), (.85, 1.25), (-45, 25), (-25, 25), (-20, 20), (-.8, .8)]; go = lambda box, fine, x=None: differential_evolution(off, box, args=(fine,), maxiter=60, popsize=14, seed=seed, tol=1e-5, vectorized=True, updating="deferred", polish=False, x0=x)
    x = go(box, 0).x; r = go([(a-w, a+w) for a, w in zip(x, (.8, .8, .7, .15, .1, 9, 9, 9, .3))], 1, x); return (r.x, mid, put) if r.fun < -.36 else None


def head(face, marks, pictures, views, straight_, hull, seed=1, tell=lambda *_: None):
    """The plain person's skin from the collar up, with the face, the ears and the neck of the pictures: places, the way they face, and corners."""
    from . import around, human, sculpture, skull, visage
    parts = {k: v for k, v in sculpture.PERSON["parts"].items() if k in ("skin", "eyes", "lashes")}; built = sculpture.build({"parts": parts, "measures": {"smile": .16}}).made; own = lambda q: q.astype(float)-visage.MIDDLE-[0, 0, human.EYES]
    p, _, _, corners = built["skin"][:4]; p = own(p); p[:, 0] *= 1-.27*np.exp(-((np.abs(p[:, 0])-1.5)/.9)**4-((p[:, 2]+.6)/1.3)**4)*(p[:, 1] < 2.5); keep = p[:, 2] > -17; f = corners.reshape(-1, 3); f = (np.cumsum(keep)-1)[f[keep[f].all(1)]]; p = p[keep]
    plain, *_ = visage.plain(); shape = visage.bent(face, marks, pictures, views); bent, on = shape[0][:len(plain)], shape[2][:len(plain)] > .3
    a, b = around.FACE-around.FACE.mean(0), face-face.mean(0); U, D, V = np.linalg.svd(b.T @ a); R = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ V))]) @ V; size = D.sum()/(a*a).sum()
    put = lambda q: size*(q-around.FACE.mean(0)) @ R.T+face.mean(0); rng = np.random.default_rng(seed); some = lambda i, n: rng.choice(i, min(n, len(i)), replace=False); base = put(p)
    i = some(np.flatnonzero(on), 450); A, B = [put(plain[i])], [bent[i]]                # what is known to go where: the face,
    turn, at = human.ear({})[0]["turn"], np.array(human.ear({})[0]["at"])-visage.MIDDLE; flat = (p*np.where(p[:, :1] < 0, [-1, 1, 1], 1)-at) @ turn; ears = (flat[:, 0] > -.35) & (flat[:, 0] < 3.4) & (flat[:, 1] > -2.6) & (flat[:, 1] < 3.4) & (flat[:, 2] > -.1) & (flat[:, 2] < 1.2)
    start = visage.before_ears(shape, marks, pictures, views); there = listened(straight_, views, face, start, seed) if start is not None else None; tell("ears", None if there is None else there[0].round(2))
    if there is not None:                                               # the ears,
        for side in (-1, 1): j = some(np.flatnonzero(ears & (p[:, 0]*side > 0)), 90); A.append(base[j]); B.append(there[2](there[0][:, None], p[j]*[side, 1, 1]-there[1], side)[0])
    lobe, chin = B[-1][:, 2].min() if there is not None else face[NOSE][:, 2].min(), face[MOUTH][:, 2].min()-.12*np.ptp(face[:, 2]); known = np.concatenate(A); far = cKDTree(known).query(base)[0]; rest = np.flatnonzero((far > 2.2) & ~ears); rest = some(rest, 420)
    back = B[-1][:, 1].max() if there is not None else 99.
    fit = lambda A, B: RBFInterpolator(np.concatenate(A), np.concatenate(B)-np.concatenate(A), kernel="linear", smoothing=.05, degree=1); warp = fit(A, B); q = base[rest]+warp(base[rest])
    for _ in range(4):                                                 # and all else as deep inside the outlines as its hair is thick
        d, out = hull(q), hull.out(q); under = np.clip((q[:, 2]-lobe+1+2*np.clip((q[:, 1]-back)/4, 0, 1))/3, 0, 1); deep = -.05-.85*under; move = d-deep; neck = (under < .3) & (q[:, 2] > chin-3) & (np.abs(move) < 2.5); q = q-out*np.where(neck, move, np.maximum(move, 0)*(q[:, 2] > chin-5))[:, None]; warp = fit([*A, base[rest]], [*B, q]); q = base[rest]+warp(base[rest])
    carry = lambda p: put(p)+warp(put(p)); q2 = carry(p); n = np.zeros_like(q2); c = np.cross(q2[f[:, 1]]-q2[f[:, 0]], q2[f[:, 2]]-q2[f[:, 0]])
    for k in range(3): np.add.at(n, f[:, k], c)
    more = {"lugs": ears | skull.eared(p)}
    for k in ("eyes", "lashes"):
        a, turned, look_, order = built[k][:4]; more[k] = (carry(own(a)), turned @ R.T, look_, order)
    return q2, unit(n), f, ears, more


def ways(y, own, a, b):
    """Which way the lines in a picture run, as the angle to its rows twice over, and how alike they are around each dot."""
    gx, gy = blur(y, a, order=(0, 1)), blur(y, a, order=(1, 0)); s, t, u = (blur(c*own, b) for c in (gy*gy, -gx*gy, gx*gx)); return np.arctan2(2*t, s-u), np.hypot(s-u, 2*t)/(s+u+1e-7)


def look(q, view, skin, normals, face):
    """Find the hair in a picture. Its colour says little, the fine lines in it everything."""
    s = float(np.exp(view.v[3])); own = q.mask > .5; brow = face[face[:, 2].argmax()]; y = q.rgb.astype(float) @ GREY; w = blur(own.astype(float), .12*s)+1e-3; lines = np.abs(y-blur(y*own, .12*s)/w)/np.maximum(y, .03) > FINE
    hair = own & (blur((lines & own).astype(float), .22*s)/(blur(own.astype(float), .22*s)+1e-3) > BUSY)
    r = int(.35*s); gy, gx = np.mgrid[-r:r+1, -r:r+1]; full = binary_closing(np.pad(hair, r), structure=gy*gy+gx*gx <= r*r)[r:-r, r:-r]; hair |= own & full & (np.arange(q.tall)[:, None] < view(brow[None])[0, 1]-s)      # a wide shine has no lines
    if view.eye[1] < .35:                                              # brows, lashes and glasses lie across a face, and the hair before them hangs down it
        ink = np.ones(own.shape, bool); u = np.round(view(np.concatenate([np.linspace(face[i], face[i+1], 9) for i in RUNS]+[face[EYES]]))).astype(int); u = u[((u >= 0) & (u < [q.wide, q.tall])).all(1)]; ink[u[:, 1], u[:, 0]] = False
        twice, _ = ways(y, hair, .05*s, .13*s); hair &= (beyond(ink) > 1.6*s) | (np.cos(twice) < .35)
    c = normals @ view.eye > 0; return Seen(view, q.rgb, own, hair, s, nearest(view, skin[c], own.shape, 2)[0])


def covered(seen, face, skin, normals, corners, ears):
    """How much of the bare head has hair over it, by what the pictures that look straight at each place show there."""
    yes, all_ = np.zeros(len(skin)), np.zeros(len(skin))
    for q in seen:
        px = q.view(skin); w = np.clip((normals @ q.view.eye-.3)/.7, 0, 1)**3*((skin-q.view.mid) @ q.view.turn[1] < sample(q.skin, px/2, 0)+.4)*((px > 1) & (px < np.array(q.own.shape)[::-1]-2)).all(1); yes += w*sample(blur(q.hair.astype("f4"), .12*q.size), px); all_ += w
    out = np.where(all_ > .05, yes/np.maximum(all_, 1e-6), .5); near = lambda p, r: cKDTree(p).query(skin, workers=hands())[0] < r
    known = near(face[EYES], 1.1); out[known | near(face[24:32], 2.2) | near(face[MOUTH], 1.8)] = 0; by = cKDTree(skin).query(skin, 16, workers=hands())[1]
    for _ in range(6): out = out[by].mean(1)
    out[known | (all_ < .05) & (skin[:, 1] < face[:, 1].mean()+6)] = 0; e = np.concatenate((corners[:, [0, 1, 1, 2]].reshape(-1, 2), cKDTree(skin).query_pairs(.12, output_type="ndarray")))      # over the seams of the mesh too
    parts = lambda m: connected_components(csr_matrix((np.ones(m[e].all(1).sum()), e[m[e].all(1)].T), (len(skin),)*2), directed=False)[1]
    name = parts(out > .4); out = np.where(name == name[skin[:, 2].argmax()], out, 0)      # hair goes on from the crown. Glasses and shade do not
    name = parts(out <= .4); open_ = np.isin(name, name[[cKDTree(skin).query(face[NOSE].mean(0))[1], skin[:, 2].argmin()]]); out = np.where(open_ | (skin[:, 2] < face[EYES][:, 2].max()+1) | (cKDTree(skin[ears]).query(skin, workers=hands())[0] < 2.5), out, np.maximum(out, .9))      # and skin goes on from the face. A shine in the hair does not
    e = skin[ears]; low = (skin[:, 2] < e[:, 2].min()+1) & (skin[:, 1] > e[:, 1].mean()) & (cKDTree(e).query(skin, workers=hands())[0] < 1.6); out[low] = 0      # skin behind the lobe
    out[ears] = 0; return out                                          # an ear has lines of its own


class Solid:
    """The room the hair takes up, as how far each place of a grid lies outside it."""

    def __init__(self, low, high):
        self.low, self.n = np.asarray(low, float), np.ceil((np.asarray(high)-low)/STEP).astype(int); self.at = np.stack(np.meshgrid(*[a+(np.arange(k)+.5)*STEP for a, k in zip(self.low, self.n)], indexing="ij"), -1).reshape(-1, 3); self.far = None

    def settle(self, far): self.far = blur(far.reshape(self.n), .7).astype("f4"); self.slope = np.stack(np.gradient(self.far, STEP), -1).astype("f4")
    def _at(self, a, p): return map_coordinates(a, ((p-self.low)/STEP-.5).T, order=1, mode="nearest")
    def outside(self, p): return self._at(self.far, p)
    def out(self, p): return unit(np.stack([self._at(self.slope[..., k], p) for k in range(3)], -1))

    def surface(self):
        p = self.at[(np.abs(self.far) < .8*STEP).ravel()]
        for _ in range(3): p = p-self.out(p)*self.outside(p)[:, None]
        return p


def body(seen, pictures, views, face, skin, normals, cover, tell):
    """The solid all pictures allow, with the buns freed from what lies between them."""
    from . import knobs
    top, low = face[:, 2].max(), face[:, 2].min(); S = Solid([-15, -12, low-4], [15, 30, top+17])

    def bound(k):
        q, v = seen[k], views[k]; px = v(S.at); edge = sample(knobs.outline(pictures[k], v, LOOSE).astype("f4"), px); hair = sample(((beyond(~q.hair)-beyond(q.hair))/q.size).astype("f4"), px)
        skin_ = sample(q.skin, px/2, 0); before = (skin_ < 900) & ((S.at-v.mid) @ v.turn[1] < skin_-.25); return np.where(before, np.maximum(hair, edge), edge).astype("f4")      # before the skin a picture shows whether it is there
    bare = cover < .45; brink = np.where(bare, -.3, cKDTree(skin[bare]).query(skin, workers=hands())[0]) if bare.any() else np.full(len(skin), 9.)
    keys = list(seen); C = np.stack(together(bound, keys)); C = np.partition(C, (len(keys)-3, len(keys)-2), 0); far = np.maximum(C[-2], C[-1]-.3); del C      # one picture alone may be off
    near = np.flatnonzero(far < .6); q = S.at[near]; j = cKDTree(skin).query(q, workers=hands())[1]; over = ((q-skin[j])*normals[j]).sum(1); f = far[near]; f = np.where(over < 2.6, np.maximum(f, over-.12-.8*brink[j]), f)      # it lies flat where it ends
    eyes = (cKDTree(np.concatenate((face[EYES], face[32:35]))).query(q)[0] < 2.6) & (q[:, 1] < face[EYES][:, 1].max()+.6) & (q[:, 2] < face[BROWS][:, 2].max()+.5); far[near] = np.where(eyes, np.maximum(f, .6), f)      # glasses stand here
    some = S.at[::3]; hull = np.partition(np.stack(together(lambda k: sample(knobs.outline(pictures[k], views[k], knobs.CURLS).astype("f4"), views[k](some)), keys)), len(keys)-2, 0)[-2]
    stands = knobs.found({k: pictures[k] for k in keys}, views, face, some[hull < 0], tell)
    if stands:
        i = np.flatnonzero(far < .6); p = S.at[i]; a, b = knobs.outside(stands[0], p)-.9, np.min([knobs.outside(s, p) for s in stands[1:]], 0); t = np.clip(.5+.5*(a-b), 0, 1); both = a+(b-a)*t-.5*t*(1-t)
        w = np.clip((p[:, 2]-face[:, 2].mean()+2)/3, 0, 1)*np.clip((p[:, 1]-face[:, 1].mean()-3)/9, 0, 1); f = np.maximum(far[i], both-3*(1-w)); far[i] = f
    j = cKDTree(skin).query(S.at, distance_upper_bound=1.2, workers=hands())[1]; i = np.flatnonzero(j < len(skin)); j = j[i]; over = ((S.at[i]-skin[j])*normals[j]).sum(1); far[i] = np.where(cover[j] > .45, np.minimum(far[i], over-.45*np.clip(brink[j], 0, 1)), far[i])      # where hair shows on the skin, some lies there
    name, _ = label(far.reshape(S.n) < 0); most = np.bincount(name[name > 0]).argmax() if name.any() else 0; S.settle(np.where((name == most) | (name == 0), far.reshape(S.n), .6)); return S, stands


def runs(q, p, n):
    """Which way the hair runs in a picture at places on its solid, as the plane that way lies in, and how well it is seen."""
    v, s = q.view, q.size; y = q.rgb.astype(float) @ GREY; m = blur(q.hair.astype(float), .05*s); T = 0
    for a, b in ((.03, .10), (.06, .18)):
        gx, gy = blur(y, a*s, order=(0, 1)), blur(y, a*s, order=(1, 0)); t = np.stack([blur(c*q.hair, b*s) for c in (gy*gy, -gx*gy, gx*gx)], -1); T = T+t/(t[..., 0]+t[..., 2]+1e-7)[..., None]
    sure = np.hypot(T[..., 0]-T[..., 2], 2*T[..., 1])/(T[..., 0]+T[..., 2]+1e-6); twice = np.arctan2(2*T[..., 1], T[..., 0]-T[..., 2]); px = v(p); D, i, far, ok = nearest(v, p, y.shape, 3); facing = n @ v.eye
    way = .5*np.arctan2(sample(np.sin(twice), px), sample(np.cos(twice), px)); w = ok*(far < D[i[:, 1], i[:, 0]]+.45)*sample(m, px)**2*np.clip((facing-.15)/.85, 0, 1)**3
    return unit(np.cross(np.cos(way)[:, None]*v.turn[0]-np.sin(way)[:, None]*v.turn[2], v.eye)), w*(.15+sample(sure, px)), w*np.clip((facing-.35)/.65, 0, 1)**2


class Coat:
    """The surface of the hair: which way it runs and what colour it has everywhere."""

    def __init__(self, S, seen, skin, normals, cover):
        p = S.surface(); j = cKDTree(skin).query(p, workers=hands())[1]; over = ((p-skin[j])*normals[j]).sum(1); p = p[(over > -.15) & ~((cover[j] < .45) & (over < .7))]      # not inside the head, nor on bare skin
        e = cKDTree(p).query_pairs(.45, output_type="ndarray"); name = connected_components(csr_matrix((np.ones(len(e)), e.T), (len(p),)*2), directed=False)[1]; p = p[name == np.bincount(name).argmax()]; n = S.out(p); self.p, self.n, self.tree, self.seen = p, n, cKDTree(p), seen
        X = together(lambda q: runs(q, p, n), seen); G, W = np.stack([x[0] for x in X]), np.stack([x[1] for x in X]); self.shown = np.stack([x[2] for x in X]); W = W*(W > .35*W.max(0)); trust = W.max(0)
        A = np.einsum("vp,vpi,vpj->pij", W, G, G)/np.maximum(W.sum(0), 1e-6)[:, None, None]+1.5*np.einsum("pi,pj->pij", n, n); way = np.linalg.eigh(A)[1][..., 0]; d, by = self.tree.query(p, 24, workers=hands()); w = np.exp(-(d/.35)**2)*(trust[by]+.01)
        for _ in range(6): way = np.linalg.eigh(np.einsum("pk,pki,pkj->pij", w, way[by], way[by])-3*np.einsum("pi,pj->pij", n, n)*w.sum(1)[:, None, None])[1][..., 2]      # neighbours agree on the way, whichever end is the root
        self.way = way; bare = skin[cover < .45]; self.edge = cKDTree(bare).query(p, workers=hands())[0] if len(bare) else np.full(len(p), 9.)

    def even(self, q):
        """A picture's hair without the glow at its edges, which the light of a scene gives it again, and with its fine lines kept."""
        c = straight(q.rgb); w = q.hair.astype("f4"); wide, near = (blur(c*w[..., None], (s*q.size, s*q.size, 0))/np.maximum(blur(w, s*q.size), 1e-3)[..., None] for s in (.8, .12)); base = np.median(c[q.hair & (beyond(q.own) > 1.2*q.size)][::7], 0) if q.hair.any() else np.ones(3)
        return (np.clip(near+2.2*(c-near), .25*near, 3*near)*np.minimum(1, 1.2*base/np.maximum(wide, 1e-4))).astype("f4")

    def colour(self, p):
        """The colour of places in the hair, from the pictures that see them straightest. An outline that glows is left out."""
        if not hasattr(self, "usual"): self.usual = [np.median(straight(q.rgb[q.hair & (beyond(q.own) > 1.2*q.size)][::7]), 0) for q in self.seen]; self.ref = np.median([u for u in self.usual if np.isfinite(u).all()], 0); self.best = np.argsort(-self.shown, 0)[:3]; self.flat = together(self.even, self.seen)
        j = self.tree.query(p, workers=hands())[1]; C, T = np.zeros_like(p, dtype=float), np.zeros(len(p))
        for r in range(len(self.best)):
            for k, q in enumerate(self.seen):
                i = np.flatnonzero(self.best[r][j] == k)
                if not len(i) or not np.isfinite(self.usual[k]).all(): continue
                px = q.view(p[i]); w = self.shown[k, j[i]]**16+1e-20*(r == 0); C[i] += np.stack([sample(self.flat[k][..., c], px) for c in range(3)], -1)*(self.ref/np.maximum(self.usual[k], 1e-4))*w[:, None]; T[i] += w
        return C/np.maximum(T, 1e-30)[:, None], np.clip((self.shown.max(0)-.06)/.2, .002, 1)[j]


def grown(S, coat, count, seed=3, step=.3, points=18):
    """Strands that follow the way the hair runs, on its surface and a little under it."""
    rng = np.random.default_rng(seed); i = rng.integers(0, len(coat.p), count); deep = np.minimum(rng.uniform(-.03, .55, count), .35*coat.edge[i]); start = coat.p[i]-coat.n[i]*deep[:, None]+rng.normal(0, .05, (count, 3)); reach = rng.uniform(3, 9, count); half = []
    for sign in (-1, 1):
        p, way, live, gone, path = start.copy(), coat.way[i]*sign, np.ones(count, bool), np.zeros(count), [start]
        for _ in range(int(9/step)):
            k = np.flatnonzero(live)
            if not len(k): path.append(p.copy()); continue
            d, j = coat.tree.query(p[k], 6, workers=hands()); q = coat.way[j]; q = q*np.sign((q*way[k, None]).sum(2, keepdims=True)+1e-9); a = unit(.75*unit((q/(d[..., None]+.05)**2).sum(1))+.25*way[k]); to = p[k]+a*step; f = S.outside(to); to = to-S.out(to)*np.clip(f+deep[k], -.12, .12)[:, None]
            ok = (f < .28) & (d[:, 0] < 1.3) & ((a*way[k]).sum(1) > .5) & (gone[k] < reach[k]/2); live[k] = ok; k, a, to = k[ok], a[ok], to[ok]; p[k], way[k] = to, a; gone[k] += step; path.append(p.copy())
        half.append(np.stack(path, 1))
    line = np.concatenate((half[0][:, ::-1], half[1][:, 1:]), 1); path, long = even(line, points); path, deep = path[long > 1], deep[long > 1]
    c, w = coat.colour(path.reshape(-1, 3)); c, w = c.reshape(path.shape), w.reshape(*path.shape[:2], 1); c = (blur(c*w, (0, 1.5, 0))+.004*coat.ref)/(blur(w, (0, 1.5, 0))+.004); return path.astype("f4"), (c*(1-.55*np.clip(deep/.55, 0, 1))[:, None, None]*np.exp(rng.normal(0, .05, (len(c), 1, 1)))).astype("f4")      # what lies deeper is darker


def even(line, points):
    """Lines with places the same way apart all along them, and how long each is."""
    s = np.concatenate((np.zeros((len(line), 1)), np.cumsum(np.linalg.norm(np.diff(line, axis=1), axis=2), 1)), 1); u = np.linspace(0, 1, points); return np.stack([np.stack([np.interp(u*a[-1], a, l[:, k]) for k in range(l.shape[1])], -1) for a, l in zip(s, line)]), s[:, -1]


def locks(coat, face, skin, every=4, points=14):
    """Every loose lock: a thin line in one picture, as deep as makes it fall on the person in the others too."""
    from .around import thinned
    floor = face[:, 2].min()-3; seen = coat.seen

    def thin(q):
        own = q.own[::every, ::every]; w = q.size/every; r = .62*w; n = int(r)+2; a = np.pad(own, n, mode="edge"); solid = (beyond(~(beyond(a) > r)) <= r)[n:-n, n:-n]; m = own & ~solid; m[max(0, int(q.view(np.array([[0, 0, floor]]))[0, 1]/every)):] = False
        name = label(m, np.ones((3, 3)))[0]; big = np.bincount(name.ravel()) > .12*w*w; big[0] = False; m = big[name]; return m, solid, (beyond(~m)/w if m.any() else np.full(m.shape, 9.)), beyond(~own)/w, w

    def lines(t):
        m, solid, _, _, w = t; y, x = np.nonzero(thinned(m)); out = []
        if len(x) < 5: return out
        at = np.stack((x, y), 1); near = np.array(sorted(cKDTree(at).query_pairs(2.3))).reshape(-1, 2); off = beyond(~solid)/w; start = np.flatnonzero(off[y, x] < .3)
        if not len(start) or not len(near): return out
        far, back, _ = dijkstra(csr_matrix((np.linalg.norm(at[near[:, 0]]-at[near[:, 1]], axis=1), near.T), (len(at),)*2), False, start, return_predecessors=True, min_only=True); far = np.where(np.isfinite(far), far, -1); used = np.zeros(len(at), bool)
        for tip in np.argsort(-far, kind="stable"):
            if used[tip] or far[tip] < w: continue
            p = [tip]
            while back[p[-1]] >= 0: p.append(back[p[-1]])
            p = np.array(p); used[cKDTree(at[p]).query(at)[0] < .3*w] = True
            if off[y[p], x[p]].max() < .6: continue
            q = np.pad((at[p[::-1]]+.5)*every, ((6, 6), (0, 0)), mode="reflect", reflect_type="odd"); out.append(even(blur(q, (1.6, 0))[None, 6:-6], points)[0][0])
        return out
    T = together(thin, seen); L = together(lines, T); near = coat.p[::3]; tree = cKDTree(near); bare = cKDTree(skin); t = np.linspace(0, 1, points); out = []; middle = np.array([face[:, 0].mean(), face[:, 1].mean()+10.5, face[:, 2].max()-1])
    for k in sorted(range(len(seen)), key=lambda k: -len(L[k])):
        q = seen[k]; v = q.view; u = v(near); dep = (near-v.mid) @ v.turn[1]
        for l in L[k]:
            if out and np.median(cKDTree(v(np.concatenate([o[0] for o in out]))).query(l)[0][6:])/q.size < .3: continue      # one we have, seen from here
            o, d = v.line(l); o = np.broadcast_to(o, d.shape); per = d @ v.turn[1]; from_ = (o-v.mid) @ v.turn[1]; long = np.linalg.norm(np.diff(l, axis=0), axis=1).sum()/q.size; base = np.unique(np.round(2*dep[np.argsort(np.linalg.norm(u-l[0], axis=1))[:60]]))/2
            z = np.array([b+lean*t*long*.6+bow*np.sin(np.pi*t)*long*.25 for b in base for lean in np.linspace(-1.2, 1.2, 7) for bow in (-1, 0, 1)]); lean = np.tile(np.repeat(np.abs(np.linspace(-1.2, 1.2, 7)), 3), len(base)); P = o+d*((z-from_)/per)[..., None]; root = tree.query(P[:, 0])[0]; ok = root < 2
            if not ok.any(): continue
            P, score = P[ok], -.02*lean[ok]-.25*root[ok]; rest = P[:, 3:].reshape(-1, 3)
            for m, s in enumerate(seen):
                if m == k: continue
                a = s.view(rest)/every; score += (.35*np.exp(-(sample(T[m][2], a)/.2)**2)-1.6*np.minimum(sample(T[m][3], a), 1)).reshape(len(P), -1).mean(1)/len(seen)
            i = score.argmax(); p = P[i]
            if score[i] < -.95 or bare.query(p[5:])[0].min() < .25: continue
            home = near[tree.query(p[0])[1]]; inner = home+(middle-home)*.03; s = np.linspace(0, 1, 5)[:-1, None]; hinge = p[0]-unit(p[2]-p[0])*.6*np.linalg.norm(p[0]-inner); lead = (1-s)**2*inner+2*s*(1-s)*hinge+s*s*p[0]; line = np.concatenate((lead, p)); s = np.linspace(0, 1, len(line)); w = np.ones(len(s)); w[[0, -1]] = 6; line = np.stack([np.polyval(np.polyfit(s, x, 4, w=w), s) for x in line.T], 1)      # it comes out of the hair
            c = coat.colour(home[None])[0]*(1+.4*t[:, None]); thick = beyond(q.own)[np.clip(l[:, 1].astype(int), 0, q.own.shape[0]-1), np.clip(l[:, 0].astype(int), 0, q.own.shape[1]-1)]/q.size; out.append((line, np.concatenate((np.repeat(c[:1], 4, 0), c)), float(np.clip(.85*np.median(thick), .04, .3))))
    return out


def tufts(some, usual, points=18, seed=5):
    """Each lock as hairs that run together to a point."""
    rng = np.random.default_rng(seed); t = np.linspace(0, 1, points); P, C = [], []
    for line, tone, r in some:
        p = even(line[None], points)[0][0]; c = np.stack([np.interp(t, np.linspace(0, 1, len(tone)), tone[:, k]) for k in range(3)], 1); way = unit(np.gradient(p, axis=0)); one = unit(np.cross(way, [.3, .5, .8])); two = np.cross(way, one); n = int(26+170*r)
        a = rng.uniform(0, 2*np.pi, n)[:, None]+1.5*t; q = (r*np.sqrt(rng.uniform(0, 1, n)))[:, None]*(1-t**2.2); P.append(p+q[..., None]*(np.cos(a)[..., None]*one+np.sin(a)[..., None]*two)); C.append(c*min(1, 1.5*usual.mean()/max(c.mean(), 1e-4))*np.exp(rng.normal(0, .08, (n, 1, 1))))
    return (np.concatenate(P).astype("f4"), np.concatenate(C).astype("f4")) if P else None


def whole(q):
    """Whether a picture says what the whole hair is like: a level one, close, with nothing cut off above. What was drawn over later only lends its colours."""
    return bool(q.close and not q.tip and not q.over and (q.mask[:3] > .5).mean() < .01)


def bald(pictures, found, tell=lambda *_: None, hair=True):
    """The bare head alone, and with `hair` how much of that lies over it and what each picture says of the two. None where no close pictures show the head."""
    face, views = found.get("face"), found["views"]; keys = [k for k in views if k in pictures and whole(pictures[k])]
    if face is None or len(keys) < 6: return None
    first, pictures = pictures, dict(zip(keys, together(lambda k: laid(pictures[k]), keys))); hull = Hull({k: (pictures[k], views[k]) for k in keys}, [-16, -12, face[:, 2].min()-14], [16, 30, face[:, 2].max()+18]); tell("outlines")
    skin, normals, corners, ears, more = head(face, found["marks"], first, views, pictures, hull, tell=tell); tell("head", len(skin))
    if not hair: return skin, normals, corners, ears, more
    seen = dict(zip(keys, together(lambda k: look(pictures[k], views[k], skin, normals, face), keys))); return skin, normals, corners, ears, more, covered(list(seen.values()), face, skin, normals, corners, ears), seen, pictures


def made(pictures, found, count=45000, tell=lambda *_: None):
    """The head and the hair of a person, in centimetres, from pictures whose cameras are known: `around.around` finds
    them. None where no close pictures show the head. `skin`, `eyes` and `lashes` are places, normals and corners, `cover` how much of it lies
    under hair, `hair` and `loose` are strands and their colours, `stands` the head and its buns."""
    got = bald(pictures, found, tell)
    if got is None: return None
    skin, normals, corners, ears, more, cover, seen, pictures = got; face, views, some, keys = found["face"], found["views"], list(seen.values()), list(seen); tell("hair in", len(keys), "pictures")
    S, stands = body(seen, pictures, views, face, skin, normals, cover, tell); coat = Coat(S, some, skin, normals, cover); cover = np.where(cKDTree(coat.p).query(skin, workers=hands())[0] < .4, cover, np.where(S.outside(skin) < -.25, cover, 0)); tell("its shape", len(coat.p)); hair = grown(S, coat, count); tell("strands", len(hair[0]))
    some = locks(coat, face, skin); loose = tufts(some, coat.ref); tell("loose locks", len(some))
    return dict(skin=(skin, normals, corners), **more, cover=cover, hair=hair, loose=loose, stands=stands)
