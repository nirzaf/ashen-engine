"""A face in the round for a figure made from pictures.

Outlines say nothing of a cheek or the edge of a jaw: from every side something else lies behind it. So the plain
face the sculptor starts a person from is bent until its marks, its jaw and its profile lie where the pictures have them."""
from functools import lru_cache

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from . import eyes

JAW = eyes.PART == 0
smooth = lambda a, b, x: (lambda t: t*t*(3-2*t))(np.clip((x-a)/(b-a), 0, 1))
MIDDLE = np.array([0, -9.5, -2.8])                # of the marks, from the middle between the eyes of a sculpture


@lru_cache(1)
def plain():
    """The skin of a plain face, from ear to ear and down to the throat, in centimetres from the middle of its marks: places, the way each faces, and the places of the jaw line."""
    from . import human, sculpture as sc
    doc = {"parts": {k: v for k, v in sc.PERSON["parts"].items() if v.get("from") == "body" or "eye" in v}, "measures": {"smile": .16}}; made = sc.build(doc).made; P, N = (np.concatenate([q[k] for q in made.values()]).astype(float) for k in (0, 1)); P = P-MIDDLE-[0, 0, human.EYES]
    m = (P[:, 2] > -15) & (P[:, 2] < 14) & (np.abs(P[:, 0]) < 9) & (P[:, 1] < 14); P, N = P[m], N[m]; v = P-[0, 8, -1]; r = np.linalg.norm(v, axis=1); way = np.floor(np.c_[np.degrees(np.arctan2(v[:, 0], -v[:, 1])), np.degrees(np.arcsin(v[:, 2]/r))]/1.5).astype(int)
    _, own = np.unique(way, axis=0, return_inverse=True); own = own.ravel(); far = np.zeros(own.max()+1); np.maximum.at(far, own, r); m = r > far[own]-.35; P, N = P[m], N[m]                    # what lies inside, a nostril or the mouth, is not its shape
    _, i = np.unique(np.floor(P/.22).astype(int), axis=0, return_index=True); P, N = P[i], N[i]
    for a in (-1, 1):                                                    # an eye is painted on. Its lids would only crease the paint, so a soft swell takes their place
        v = (P-[a*2.95, 0, 2.85])/[2.0, 1, 1.35]; d = np.hypot(v[:, 0], v[:, 2]); front = N[:, 1] < -.2; ring = front & (d > .95) & (d < 1.4); of = lambda v: np.stack((np.ones(len(v)), v[:, 0], v[:, 2], v[:, 0]**2, v[:, 0]*v[:, 2], v[:, 2]**2), 1); q = np.linalg.lstsq(of(v[ring]), P[ring, 1], rcond=None)[0]
        out = (d < 1.05) & (P[:, 1] < 5); P, N = P[~out], N[~out]; x, z = np.meshgrid(np.arange(-1.05, 1.06, .09), np.arange(-1.05, 1.06, .13)); u = np.c_[x.ravel(), 0*x.ravel(), z.ravel()]; u = u[np.hypot(u[:, 0], u[:, 2]) < 1.05]; n = np.stack(((q[1]+2*q[3]*u[:, 0]+q[4]*u[:, 2])/2.0, -np.ones(len(u)), (q[2]+q[4]*u[:, 0]+2*q[5]*u[:, 2])/1.35), 1); P = np.concatenate((P, np.c_[u[:, 0]*2.0+a*2.95, of(u) @ q, u[:, 2]*1.35+2.85])); N = np.concatenate((N, n/np.linalg.norm(n, axis=1, keepdims=True)))
    soft = np.exp(-((np.abs(P[:, 0])-1.5)/.9)**4-((P[:, 2]+.6)/1.3)**4)*(P[:, 1] < 2.5); P[:, 0] *= 1-.27*soft; i = np.flatnonzero(soft > .1); near = cKDTree(P).query(P[i], 40)[1]; much = np.minimum(soft[i], 1)[:, None]      # the wings of a nose are painted on as well, and drawn ones are narrow: only a soft swell is left of them
    for _ in range(12): P[i] += .6*much*(P[near].mean(1)-P[i]); N[i] += .6*much*(N[near].mean(1)-N[i])
    N /= np.linalg.norm(N, axis=1, keepdims=True)
    edge = np.array([[6.9, 6.2, 1.2], [6.75, 5.8, -.7], [6.35, 5.0, -2.4], [5.75, 4.1, -3.7], [5.1, 3.5, -4.9], [4.3, 2.9, -5.8], [3.1, 2.2, -6.7], [1.65, 1.4, -7.3], [0, .9, -7.5]]); d, j = cKDTree(P).query(np.concatenate((edge, (edge[:-1]*[-1, 1, 1])[::-1]))); return P, N, P[j]


def bent(face, marks, pictures, views, rounds=7, tell=lambda *a: None):
    """The plain face, bent to this one. `face` holds where its marks are, `marks` the pixels of all of them in every picture that shows it.
    Returns places, which way each faces and how much each is to be believed."""
    from . import around as A
    P, N, J = plain(); s, t = 1., np.zeros(3); a, b = A.FACE-A.FACE.mean(0), face-face.mean(0); U, D, Vt = np.linalg.svd(b.T @ a); R = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt; s = D.sum()/(a*a).sum(); put = lambda p: s*(p-A.FACE.mean(0)) @ R.T+face.mean(0)
    P, J, home = put(P), put(J), put(A.FACE); N = N @ R.T; line = np.concatenate([np.linspace(J[i], J[i+1], 8, endpoint=False) for i in range(len(J)-1)]+[J[-1:]]); all_ = np.concatenate((P, home, line)); n, m = len(P), len(home); rng = np.random.default_rng(2)
    def apart(p, gap):
        _, i = np.unique(np.floor(p/gap).astype(int), axis=0, return_index=True); return p[i]
    C = np.concatenate((apart(P, 3.6), apart(np.concatenate((home, line)), 1.6))); w = np.r_[np.full(len(apart(P, 3.6)), 5.), np.full(len(C)-len(apart(P, 3.6)), 2.2)]; K = np.exp(-((all_[:, None]-C[None])**2).sum(2)/w**2); k = np.zeros((len(C), 3)); size = len(C); firm = np.r_[np.full(size-(w < 3).sum(), .05), np.full((w < 3).sum(), .16)]
    calm = apart(P, 1.5); near = np.exp(-((calm[:, None]-C[None])**2).sum(2)/w**2); bend = (near[..., None]*(-2*(calm[:, None]-C[None])/w[:, None]**2)).transpose(0, 2, 1).reshape(-1, size)*np.sqrt(160/len(calm))      # how unevenly it is pulled
    level = (R.T @ [0, 0, 1.]); low = smooth(-13, -9, ((all_-face.mean(0))/s)[:, 2])
    for r in range(rounds):
        now = all_+K @ k; rows, want = [], []
        def add(J_, i, e, trust): rows.append((J_[:, :, None]*K[i][:, None]*trust[:, None, None]).reshape(len(i), -1)); want.append(e*trust+(J_*(K[i] @ k)).sum(1)*trust)
        for c in range(3): add(np.repeat(np.eye(3)[c][None], m, 0), np.arange(n, n+m), face[:, c]-now[n:n+m, c], np.full(m, 3.))      # the marks of the face are where they are
        off = {}
        for name, g in marks.items():
            v = views[name]; q = pictures[name]; big = np.exp(v.v[3]); side = A.side_now(v); fine = 1. if q.close else .5
            if abs(side) < 60:                                         # the jaw, as a line that lies on the marks along it
                i = np.arange(n+m, n+m+len(line)); u = v(now[i]); Jp, _ = v.slope(now[i]); c = g[JAW]; c = c[np.argsort(-np.sign(u[0, 0]-u[-1, 0])*c[:, 0])] if abs(side) < 30 else c
                tight = np.concatenate([np.linspace(c[j], c[j+1], 8, endpoint=False) for j in range(len(c)-1)]+[c[-1:]]); way = np.gradient(tight, axis=0); way /= np.maximum(np.linalg.norm(way, axis=1, keepdims=True), 1e-6); d, j = cKDTree(tight).query(u); out = np.stack((-way[j][:, 1], way[j][:, 0]), 1); e = ((tight[j]-u)*out).sum(1)/big; seen = (all_[i]-face.mean(0)) @ R[:, 0]*np.sign(-side if abs(side) > 8 else 0)
                trust = fine*.6/(1+(e/.8)**2)*(1-smooth(0, 3, -seen if abs(side) > 8 else -99+0*e)); add((Jp*out[..., None]).sum(1)/big, i, e, trust); off[name] = [round(float(np.abs(e[trust > .1]).mean()), 2) if (trust > .1).any() else None]
        for name, q in pictures.items():                                # the profile, and the far cheek of a face turned away
            v = views[name]; side = A.side_now(v)
            if name not in marks or abs(side) < 18: continue
            big = np.exp(v.v[3]); i = np.flatnonzero((N @ v.eye > -.3) & (N @ v.eye < .5) & ((all_[:n]-face.mean(0)) @ R[:, 1]/s < 5)); at, rim, way, e = A.edges(q, v, now[i], None, 2.5)
            if not len(at): continue
            Jp, _ = v.slope(now[i[at]]); h = (now[i[at]]-face.mean(0))[:, 2]/s; way = way/np.maximum(np.linalg.norm(way, axis=1, keepdims=True), 1e-6); eyes_ = smooth(.8, 1.6, np.abs(h-3.2)); trust = (1. if q.close else .5)*.7*smooth(-9, -7, h)*(1-smooth(4.6, 6, h))*eyes_/(1+(e/.5)**2); trust *= np.sqrt(120/max(len(e), 120)); add((Jp*way[..., None]).sum(1)/big, i[at], -e, trust); off.setdefault(name, [None]).append(round(float(np.average(np.abs(e), weights=trust+1e-9)), 2))
        M, y = np.concatenate(rows), np.concatenate(want); H = M.T @ M; still = np.kron(bend.T @ bend*.30+np.diag(firm**2), np.eye(3))
        H = M.reshape(len(M), 3, size).transpose(0, 2, 1).reshape(len(M), -1); k = np.linalg.solve(H.T @ H+still, H.T @ y).reshape(size, 3)
        if r in (0, rounds-1): tell("visage", r, off, "marks", round(float(np.linalg.norm(face-(all_+K @ k)[n:n+m], axis=1).mean()), 3))
    Q = P+K[:n] @ k; A_ = np.eye(3)+np.einsum("pc,pcj,ci->pij", K[:n], -2*(P[:, None]-C[None])/(w**2)[:, None], k); G = np.linalg.solve(A_.transpose(0, 2, 1), N[..., None])[..., 0]; G /= np.maximum(np.linalg.norm(G, axis=1, keepdims=True), 1e-9)
    h, y, x = (P-face.mean(0)) @ R[:, 2]/s, (P-face.mean(0)) @ R[:, 1]/s, np.abs((P-face.mean(0)) @ R[:, 0]/s)
    return Q, G, (1-smooth(4.8, 9.5, h))*smooth(-10, -7.8, h)*(1-smooth(4.2, 8.5, y+.3*np.minimum(h, 0)))


def into(field, shape, reach=2.6):
    """Give the solid this face. Its hair, ears and neck stay as the outlines have them."""
    Q, N, w = shape; tree = cKDTree(Q)
    for grid, F in [field.body, *([field.top] if field.top else [])]:
        lo, hi = Q[w > 0].min(0)-reach, Q[w > 0].max(0)+reach; i = np.flatnonzero(((grid.at > lo) & (grid.at < hi)).all(1) & (np.abs(F.ravel()) < 9)); p = grid.at[i]; d, j = tree.query(p, 12, workers=-1); g = 1/(d+.15)**2; g /= g.sum(1, keepdims=True); far = ((p[:, None]-Q[j])*N[j]).sum(2); far = (far*g).sum(1); near = (w[j]*g).sum(1)*(1-smooth(reach, 2*reach, d[:, 0])); f = F.ravel(); add, W = np.zeros((2, F.size), "f4"); add[i] = near*(np.clip(far, -3, 3)-np.clip(f[i], -3, 3)); W[i] = near; W = W.reshape(F.shape)**2
        add = add.reshape(F.shape); F += W*add+(1-W)*gaussian_filter(add, .45/grid.h)      # where it runs out into the hair it does so softly
