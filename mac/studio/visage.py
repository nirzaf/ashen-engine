"""A face in the round for a figure made from pictures.

Outlines say nothing of a cheek or the edge of a jaw: from every side something else lies behind it. So the plain
face the sculptor starts a person from is bent until its marks, its jaw and its profile lie where the pictures have them."""
from functools import lru_cache

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter, gaussian_filter1d, map_coordinates, median_filter
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from . import eyes
from .spectacles import Lines, seen
from .threads import batches, together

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


def bent(face, marks, pictures, views, rounds=8, tell=lambda *a: None, soft=30., covers=None):
    """The plain face, bent to this one. `face` holds roughly where its marks are, `marks` the pixels of all of them in every picture that shows it.
    It is stretched as a whole first, both halves alike, and gives way in broad bends only, so it stays a face whatever the pictures disagree on.
    `covers` says where glasses are in each picture. Until they are found the outline is not believed at the height of the eyes. Once they are, all of it is but theirs.
    Returns places, which way each faces and how much each is to be believed."""
    from . import around as A
    P, N, J = plain(); a, b = A.FACE-A.FACE.mean(0), face-face.mean(0); U, D, Vt = np.linalg.svd(b.T @ a); R = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt; s = D.sum()/(a*a).sum(); o = face.mean(0); put = lambda p: s*(p-A.FACE.mean(0)) @ R.T+o; P = P-A.FACE.mean(0); J = J-A.FACE.mean(0)
    home = A.FACE-A.FACE.mean(0); front = N[:, 1] < -.15; flat = cKDTree(P[front][:, [0, 2]]).query(home[:, [0, 2]], 12)[1]; ahead = P[front][flat]; ahead = ahead[np.arange(len(home)), ahead[..., 1].argmin(1)]; d, i = cKDTree(P).query(home); part = eyes.PART[A.MARKS]; lids = np.isin(part, [1, 2, 3, 4]); home = np.where((lids & (d > .25))[:, None], np.c_[home[:, 0], ahead[:, 1], home[:, 2]], P[i])      # marks lie on the skin
    line = np.concatenate([np.linspace(J[i], J[i+1], 8, endpoint=False) for i in range(len(J)-1)]+[J[-1:]]); all_ = np.concatenate((P, home, line)); n, m = len(P), len(home)
    def apart(p, gap): _, i = np.unique(np.floor(p/gap).astype(int), axis=0, return_index=True); return p[i]
    half = lambda p: np.unique(np.round(np.c_[np.abs(p[:, 0]), p[:, 1:]], 1), axis=0); near_ = P[(P[:, 1] < 8) & (P[:, 2] > -11) & (P[:, 2] < 9)]; C = np.concatenate((apart(half(near_), 3.2), apart(half(near_[np.abs(near_[:, 0]) < 4.2]), 1.7))); C[C[:, 0] < .7, 0] = 0; big_, some_ = len(apart(half(near_), 3.2)), len(C); mid_ = np.flatnonzero((np.abs(P[:, 0]) < .12) & (N[:, 1] < .5) & (P[:, 1] < 3) & (P[:, 2] > -8.4) & (P[:, 2] < 7)); C = np.concatenate((C, apart(P[mid_], .8)*[0, 1, 1])); w = np.r_[np.full(big_, 4.5), np.full(some_-big_, 2.1), np.full(len(C)-some_, 1.3)]; size = len(C); flip = np.array([-1, 1, 1.]); broad = np.ones((size, 3)); broad[some_:, 0] = 1.3/1.7      # and a handle on the profile is as broad as a chin
    def field(p):                                                        # what every handle does to every point, one half the mirror of the other
        a, b = (np.exp(-(((p[:, None]-C*f)*broad)**2).sum(2)/w**2) for f in (1, flip)); return a, b
    Ka, Kb = field(all_); push = lambda Ka, Kb: np.stack([Ka+Kb*f for f in flip], 1)                      # points x 3 x handles
    K = push(Ka, Kb); K[:, 0][:, C[:, 0] == 0] = 0; stretch = np.zeros((len(all_), 3, 6)); stretch[:, 0, 0] = all_[:, 0]; stretch[:, 1, 1] = all_[:, 1]; stretch[:, 2, 2] = all_[:, 2]; stretch[:, 1, 3] = all_[:, 2]; stretch[:, 1, 4] = 1; stretch[:, 2, 5] = 1      # wider, deeper, taller, sloping, and where it is
    calm = apart(near_, 1.3); e_ = .2; bend = [(push(*field(calm+e_*x))-push(*field(calm-e_*x)))/(2*e_) for x in np.eye(3)]; Bend = np.concatenate([np.einsum("pcj->pcj", b).transpose(0, 1, 2) for b in bend])*np.sqrt(1/len(calm)); H0 = np.zeros((3*size+6,)*2); ease = np.r_[np.ones(some_), np.full(size-some_, 1.6)]
    for c in range(3): q = Bend[:, c]; H0[np.ix_(range(c*size, (c+1)*size), range(c*size, (c+1)*size))] += (soft*len(marks))*(q.T @ q)*ease[:, None]*ease+np.eye(size)*.02
    H0[range(3*size, 3*size+4), range(3*size, 3*size+4)] += 20.
    names = [k for k in pictures if k in marks or 18 <= abs(A.side_now(views[k])) <= 100]; x = np.zeros(3*size+6); own = {k: np.zeros(4) for k in names}; total = 3*size+6; T = {k: A.seen_marks(pictures[k], marks[k][A.MARKS]) for k in marks}
    def shape(x): return all_+np.einsum("pcj,cj->pc", K, x[:3*size].reshape(3, size))+stretch @ x[3*size:]
    world = lambda p: s*p @ R.T+o; dn = lambda i, Jp: np.concatenate([(Jp @ (s*R))[:, :, c, None]*K[i][:, c][:, None] for c in range(3)]+[(Jp @ (s*R)) @ stretch[i]], 2)
    def bare_(name, u, h):                                               # how much an outline is one of skin
        if covers is None: return smooth(.9, 1.7, np.abs(h-3.2))
        return covers[name].bare(u)
    for r in range(rounds):
        now = world(shape(x)); H, y = H0.copy(), -H0 @ x; more, off = {}, {}
        for name in names:
            v, q, z = views[name], pictures[name], own[name]; big = np.exp(v.v[3]); side = A.side_now(v); fine = 1. if q.close else .45; mid = v(o[None])[0]; rows, want = [], []
            def seen(i):                                                 # on the picture, with the little its camera may be off
                u = q.on(v(now[i])); d = u-mid; c, t = 1+z[0], z[1]; Jp, _ = v.slope(now[i]); M = np.array([[c, -t], [t, c]]); return d @ M.T+mid+z[2:]*big, np.einsum("ab,pbc->pac", M, Jp), d
            def add(i, way, e, trust): u, Jp, d = seen(i); G = np.concatenate((dn(i, Jp), np.stack((np.stack((d[:, 0], d[:, 1]), 1), np.stack((-d[:, 1], d[:, 0]), 1)), 2), np.tile(np.eye(2)*big, (len(i), 1, 1))), 2)/big; rows.append((np.einsum("pa,pag->pg", way, G))*trust[:, None]); want.append(e*trust)
            if name in marks:
                g = marks[name]; i = np.arange(n, n+m); u = seen(i)[0]; e = (g[A.MARKS]-u)/big; t = np.sqrt(T[name]/(1+(np.hypot(*e.T)/.4)**2))*fine*np.where(lids, .6, 1.)
                for c in (0, 1): add(i, np.tile(np.eye(2)[c], (m, 1)), e[:, c], t)
                off[name] = [round(float(np.average(np.hypot(*e.T), weights=t+1e-9)), 2)]
                if abs(side) < 18:                                       # from the front the jaw is where the face ends before the neck, the ears and the hair
                    i = np.flatnonzero((np.abs(N @ (R.T @ v.eye)) < .5) & (P[:, 1] < 9) & (np.abs(P[:, 0]) > 1) & (P[:, 2] > -8.4) & (P[:, 2] < 1.5)); c, way = ends(q, g[JAW], big); u = seen(i)[0]; d, j = cKDTree(u).query(c, 60); near = np.hypot(*np.moveaxis(u[j]-c[:, None], 2, 0)); lift = ((u[j]-c[:, None])*way[:, None]).sum(2); slip = np.sqrt(np.maximum(near**2-lift**2, 0)); lift = np.where((slip < .25*big) & (near < 2*big), lift, -1e9); far = lift.argmax(1); e = lift.max(1)/big; ok = e > -5
                    if ok.sum() > 4: t = 1.1*fine/(1+(e[ok]/.8)**2); add(i[j[np.arange(len(j)), far]][ok], way[ok], -e[ok], t); off[name].append(("jaw", round(float(np.average(np.abs(e[ok]), weights=t)), 2)))
                elif abs(side) < 110:                                    # from beside, the jaw as a line that lies on the marks along it
                    i = np.arange(n+m, n+m+len(line)); u = seen(i)[0]; c = g[JAW]; c = c[np.argsort(-np.sign(u[0, 0]-u[-1, 0])*c[:, 0])] if abs(side) < 30 else c
                    tight = np.concatenate([np.linspace(c[j], c[j+1], 8, endpoint=False) for j in range(len(c)-1)]+[c[-1:]]); way = np.gradient(tight, axis=0); way /= np.maximum(np.linalg.norm(way, axis=1, keepdims=True), 1e-6); d, j = cKDTree(tight).query(u); out = np.stack((-way[j][:, 1], way[j][:, 0]), 1); e = ((tight[j]-u)*out).sum(1)/big; seen_ = line[:, 0]*np.sign(-side if abs(side) > 8 else 0)
                    t = fine*.7/(1+(e/.6)**2)*(1-smooth(0, 3, -seen_)); add(i, out, e, t); off[name].append(round(float(np.average(np.abs(e), weights=t+1e-9)), 2))
            if abs(side) >= 18:                                          # the profile, or the far cheek of a face turned away
                i = np.flatnonzero((N @ (R.T @ v.eye) > -.35) & (N @ (R.T @ v.eye) < .55) & (P[:, 1] < 5) & (P[:, 2] > -10.5) & (P[:, 2] < 7)); bare = Nudged(lambda p, v=v, z=z: (lambda u: (u-mid) @ np.array([[1+z[0], -z[1]], [z[1], 1+z[0]]]).T+mid+z[2:]*big)(v(p)), v.v); at, rim, way, e = A.edges(q, bare, now[i], None, 2.5)
                if len(at) > 8:
                    h = P[i[at]][:, 2]; way = way/np.maximum(np.linalg.norm(way, axis=1, keepdims=True), 1e-6); edge = abs(side) > 72; glass = bare_(name, rim, h); t = (1.6 if edge else .5)*fine*smooth(-9, -7.4, h)*(1-smooth(4.6, 6, h))*glass/np.sqrt(1+(e/.5)**2)*np.sqrt(60/max(len(e), 60)); add(i[at], way, -e, t); off.setdefault(name, []).append(("edge", round(float(np.average(np.abs(e), weights=t+1e-9)), 2)))
                if edge:                                                 # and its middle line itself, down into the hollows
                    i = mid_; rim, out = q.rim, q.way/np.maximum(np.linalg.norm(q.way, axis=1, keepdims=True), 1e-6); u = seen(i)[0]; d, j = cKDTree(rim).query(u); e = ((rim[j]-u)*out[j]).sum(1)/big; Nw = np.stack((N[i] @ (R.T @ v.turn[0]), -(N[i] @ (R.T @ v.turn[2]))), 1); same = (Nw*out[j]).sum(1); h = P[i][:, 2]
                    t = 2.2*fine*smooth(.2, .6, same)*smooth(-8.4, -7.6, h)*(1-smooth(4.6, 6, h))*(smooth(1.3, 2.2, np.abs(h-3.2)) if covers is None else bare_(name, rim[j], h))/np.sqrt(1+(d/big/.6)**2)*np.sqrt(60/max(len(i), 60)); add(i, out[j], e, t); off[name].append(("line", round(float(np.average(np.abs(e), weights=t+1e-9)), 3)))
                    if covers is not None and q.close and r:             # behind a lens no outline shows it, but its edge is drawn there and goes on from the tip upwards, until a rim crosses it
                        a = np.argsort(h); z_ = np.arange(-.4, 5, .08); c = np.stack([gaussian_filter1d(np.interp(z_, h[a], u[a, k]), 2, mode="nearest") for k in (0, 1)], 1); g = np.gradient(c, axis=0); g = np.stack((-g[:, 1], g[:, 0]), 1)/np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-6); g *= np.sign((g @ Nw.mean(0)).sum()); s_ = np.arange(-.6, .41, .04); L = covers[name].lines
                        says = gaussian_filter1d(np.stack([L.runs(c+g*b*big, .05) for b in s_]), 4, axis=1, mode="nearest"); k = (says-.5*(s_[:, None]/.6)**2).argmax(0); much = np.clip(says[k, np.arange(len(z_))], 0, 1); out_ = covers[name].bare(c); much = np.minimum.accumulate(smooth(.4, .65, much))*(1-out_); some = np.interp(h, z_, much, 0, 0)*smooth(.2, .6, same); at = np.stack([np.interp(h, z_, g[:, e_]) for e_ in (0, 1)], 1); rest = np.median(s_[k][out_ > 0]) if out_.any() else 0.; lift = np.interp(h, z_, gaussian_filter1d(s_[k], 2, mode="nearest")-rest)
                        add(i, at, lift, 6*fine*some*np.sqrt(60/max(len(i), 60))); off[name].append(("behind", round(float(much.mean()), 2)))
            if not rows: continue
            G, y_ = np.concatenate(rows), np.concatenate(want); G, V = G[:, :total], G[:, total:]; prior = np.array([.03, .04, .25, .25])**-2.*.5; M = np.linalg.inv(V.T @ V+np.diag(prior)); c = V.T @ y_-prior*z; B = G.T @ V; H += G.T @ G-B @ M @ B.T; y += G.T @ y_-B @ (M @ c); more[name] = M, c, B
        d = np.linalg.solve(H+1e-6*np.eye(total), y); x = x+d
        for k, (M, c, B) in more.items(): own[k] = own[k]+M @ (c-B.T @ d)
        if r in (0, rounds-1): tell("visage", r, off, "stretch", x[3*size:].round(3).tolist(), "cameras", {k: z.round(3).tolist() for k, z in own.items()})
    Q = shape(x)[:n]; e_ = .05; G = np.stack([(lambda K_, q: q+np.einsum("pcj,cj->pc", K_, x[:3*size].reshape(3, size))+np.stack((q[:, 0]*x[-6], q[:, 1]*x[-5]+q[:, 2]*x[-3], q[:, 2]*x[-4]), 1))(push(*field(P+e_*a)), P+e_*a)-(lambda K_, q: q+np.einsum("pcj,cj->pc", K_, x[:3*size].reshape(3, size))+np.stack((q[:, 0]*x[-6], q[:, 1]*x[-5]+q[:, 2]*x[-3], q[:, 2]*x[-4]), 1))(push(*field(P-e_*a)), P-e_*a) for a in np.eye(3)], 2)/(2*e_); G = np.linalg.solve(G.transpose(0, 2, 1), N[..., None])[..., 0]; G /= np.maximum(np.linalg.norm(G, axis=1, keepdims=True), 1e-9)
    h, y, _ = P[:, 2], P[:, 1], 0; return world(Q), G @ R.T, (1-smooth(4.8, 9.5, h))*smooth(-10, -7.8, h)*(1-smooth(4.2, 8.5, y+.3*np.minimum(h, 0)))


def ends(q, c, big):
    """The edge of a face seen from the front: the marks along it, laid on the outline of the picture where that is the edge itself."""
    s = np.linspace(0, len(c)-1, 97); c = np.stack([np.interp(s, np.arange(len(c)), c[:, a]) for a in (0, 1)], 1); c = gaussian_filter1d(c, 3, axis=0, mode="nearest"); turn = lambda c: (lambda w: np.stack((-w[:, 1], w[:, 0]), 1)/np.maximum(np.linalg.norm(w, axis=1, keepdims=True), 1e-6))(np.gradient(c, axis=0)); way = turn(c); way *= np.sign(((c-c.mean(0))*way).sum()); d, j = cKDTree(q.rim).query(c)
    out = q.way/np.maximum(np.linalg.norm(q.way, axis=1, keepdims=True), 1e-6); much = ((d < .7*big) & ((out[j]*way).sum(1) > .75)).astype(float); lift = ((q.rim[j]-c)*way).sum(1); w = gaussian_filter1d(much, 2, mode="nearest"); c = c+(gaussian_filter1d(lift*much, 2, mode="nearest")/np.maximum(w, 1e-3)*smooth(.1, .6, w))[:, None]*way; way = turn(c); return c, way*np.sign(((c-c.mean(0))*way).sum())


class Nudged:
    """A camera moved a little on its picture."""
    def __init__(self, on, v): self.on, self.v = on, v
    def __call__(self, p): return self.on(p)


def lids(shape, marks, pictures, views, tell=lambda *_: None):
    """The rim of an eye in space. Lashes draw it in every picture, and from the side they show how far back its outer corner lies."""
    Q, N, w = shape; k = min((k for k in marks if np.exp(views[k].v[3]) > 14), key=lambda k: abs(np.arctan2(*views[k].turn[1][:2])), default=None)
    if k is None: return None
    v, q = views[k], pictures[k]; ahead = np.flatnonzero((N @ v.eye > .1) & (w > .5)); tree = cKDTree(q.on(v(Q[ahead]))); lie = lambda n: Q[ahead][tree.query(marks[k][eyes.PART == list(eyes.NAMES).index(n)], 6)[1]].mean(1)*[1 if n.startswith("right") else -1, 1, 1]
    if min((eyes.PART == list(eyes.NAMES).index(n)).sum() for n in ("left_eye", "right_eye")) < 4: return None
    e = np.concatenate((lie("left_eye"), lie("right_eye"))); mid, z = e.mean(0), 1.; big = np.ptp(e[:, 0]); s = np.linspace(0, 1, 40)[:, None]; bow = 4*s*(1-s); a, b = e[e[:, 0] < mid[0]-.36*big].mean(0), e[e[:, 0] > mid[0]+.36*big].mean(0); k = big/3.1
    p0 = np.array([a[0], a[1], a[2]-.1*k, b[0], b[1]+.6*k, b[2], 0, -.5*k, .95*k, 0, -.4*k, -.35*k]); firm = np.array([.25, .8, .25, .3, .9, .3, .3, .4, .3, .3, .4, .25])*k
    far = lambda n: abs(np.degrees(np.arctan2(*views[n].turn[1][:2]))); names = [n for n in marks if np.exp(views[n].v[3])*k > 14 and far(n) < 95]; blurs = (.2, .12, .06, .03); L = {n: Lines(views[n], pictures[n], mid, blurs, .06, dark=True) for n in names}; m = len(names)
    parts = lambda p: (p[:3]+(p[3:6]-p[:3])*s+p[6:9]*bow, p[:3]+(p[3:6]-p[:3])*s+p[9:12]*bow)
    def off(p, blur):
        held = p[12:].reshape(m, 3); out = []
        for i, n in enumerate(names):
            for f in (1, -1):
                if not seen(L[n], f): continue
                near = 1. if f*L[n].view.turn[1][0] <= 0 or abs(L[n].side) < 35 else .3; out += [near*much*(1-L[n].says(c*[f, 1, 1]+held[i], blur, False)) for c, much in zip(parts(p), (1., .5))]
        return out
    p = np.r_[p0, np.zeros(3*m)]
    for blur in blurs: p = least_squares(lambda p: np.concatenate((*off(p, blur), 1.6*(p[:12]-p0)/firm, 25*p[12:])), p, max_nfev=25, x_scale=np.r_[np.full(12, .1), np.full(3*m, .05)]).x
    sure = float(np.median([1-o.mean() for o in off(p, .06)[::2]])); tell("lids", round(sure, 2), p[:12].round(2)); return parts(p) if sure > .2 else None


def seated(shape, rim):
    """The face with its eyes where they lie: lids round a ball that looks ahead, not a picture of an eye on a flat."""
    Q, N, w = shape; Q, N = Q.copy(), N.copy(); up, low = rim; big = np.linalg.norm(up[-1]-up[0]); ring = np.concatenate((up, low[-2:0:-1])); flat = lambda p: np.stack((np.abs(p[..., 0]), p[..., 2]), -1); ahead = np.flatnonzero((N[:, 1] < .3) & (w > .3)); at = flat(Q[ahead])
    near = lambda x: Q[ahead][cKDTree(at).query(x, 8)[1]][..., 1].mean(-1); gap = ring[:, 1]-near(flat(ring)); R = flat(ring); tree = cKDTree(R); mid = R.mean(0); of = lambda x: np.stack((np.ones(len(x)), *(x-mid).T, (x[:, 0]-mid[0])**2), 1); even = np.linalg.lstsq(of(R), ring[:, 1], rcond=None)[0]
    def out(x):
        d, i = tree.query(x, 24); g = 1/(d+.06*big)**2; edge = (gap[i]*g).sum(1)/g.sum(1); a = np.arctan2(*(x-mid).T[::-1]); order = np.argsort(turn := np.arctan2(*(R-mid).T[::-1])); reach = np.interp(a, turn[order], np.linalg.norm(R-mid, axis=1)[order], period=2*np.pi); r = np.linalg.norm(x-mid, axis=1)/np.maximum(reach, 1e-3)
        ball = of(x) @ even-.05*big*(1-np.minimum(r, 1)**2)+.02*big; there = near(x); t = 1-smooth(.86, 1.06, r); away = np.maximum(d[:, 0]*(r > 1), 0); return t*(ball-there)+(1-t)*edge*np.exp(-(away/.34/big)**2)
    i = ahead[tree.query(at)[0] < .9*big]; x = flat(Q[i]); e = .03*big; d = out(x); dx, dz = ((out(x+h)-out(x-h))/(2*e) for h in (np.array([e, 0]), np.array([0, e]))); ny = N[i, 1].copy(); Q[i, 1] += d; N[i, 0] -= dx*ny*np.where(Q[i, 0] < 0, -1, 1); N[i, 2] -= dz*ny; N[i] /= np.linalg.norm(N[i], axis=1, keepdims=True); return Q, N, w


def before_ears(shape, marks, pictures, views):
    """Where the ears begin, going back from the face: the marks along the edge of a face run up before them in every picture from beside."""
    from . import around as A
    Q, _, w = shape; wide = np.percentile(np.abs(Q[w > .3, 0]-Q[:, 0].mean()), 97); mid = Q[:, 0].mean(); far = []
    for k, m in marks.items():
        side = A.side_now(views[k]); c = m[JAW]
        if not 40 < abs(side) < 100: continue      # the more from beside, the better it shows
        c = c if np.linalg.norm(np.diff(c[:8], axis=0), axis=1).sum() > np.linalg.norm(np.diff(c[-8:], axis=0), axis=1).sum() else c[::-1]; o, d = views[k].line(pictures[k].off(c[:3])); far.append((abs(abs(side)-90) > 20, np.median(o[:, 1]+(mid-np.sign(side)*wide-o[:, 0])/d[:, 0]*d[:, 1])))
    best = [y for f, y in far if f == min(far)[0]]; return float(np.median(best)) if far else None


def column(field, middle, front, chin):
    """How far places lie outside the neck, taken straight up from where it is thinnest below a chin. None where there is no neck."""
    x, y = np.meshgrid(np.arange(-12, 12, .2)+middle, np.arange(-2, 26, .2)+front, indexing="ij"); cuts = [field(np.c_[x.ravel(), y.ravel(), 0*x.ravel()+z]).reshape(x.shape) for z in np.arange(chin-5, chin-.6, .4)]; cuts = [c for c in cuts if (c < 0).sum() > 50]
    if not cuts: return None
    thin = min(cuts, key=lambda c: (c < 0).sum()); thin = np.where(thin < 0, -distance_transform_edt(thin < 0), distance_transform_edt(thin >= 0))*.2; return lambda p: map_coordinates(thin, [(p[:, 0]-x[0, 0])/.2, (p[:, 1]-y[0, 0])/.2], order=1, mode="nearest")


def drawn(q, view, m):
    """The line of a jaw as one picture draws it before the neck: near its marks, where light goes over into shade. Its places, which way is down from each, and how plainly it is drawn there."""
    big = np.exp(view.v[3]); c = m[JAW].astype(float); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]; e = np.arange(0, s[-1], .1*big); B = np.arange(-.6, 1.6, .05); step = np.arange(-4, 5)
    if len(e) < 20: return None
    def down(c): w = np.gradient(c, axis=0); w = np.stack((-w[:, 1], w[:, 0]), 1)/np.maximum(np.linalg.norm(w, axis=1, keepdims=True), 1e-9); return w*np.sign(((c-m.mean(0))*w).sum())
    c = gaussian_filter1d(np.stack([np.interp(e, s, c[:, a]) for a in (0, 1)], 1), 8, axis=0, mode="nearest"); way = down(c); light = np.asarray(q.rgb, float).sum(2); light = np.log(gaussian_filter(light/max(light.max(), 1e-6), .06*big)+.02)
    u = c[:, None]+way[:, None]*B[None, :, None]*big; fall = gaussian_filter1d(-np.gradient(map_coordinates(light, [u[..., 1]-.5, u[..., 0]-.5], order=1, mode="nearest"), axis=1), 1.5, axis=0); S = fall-.004*np.abs(B-.25); best, back = S[0].copy(), []
    for a in range(1, len(S)): to = np.stack([np.r_[np.full(max(k, 0), -9.), best[max(-k, 0):len(best)-max(k, 0)], np.full(max(-k, 0), -9.)]-.01*k*k for k in step]); j = to.argmax(0); back.append(np.arange(len(best))-step[j]); best = to.max(0)+S[a]
    at = [int(best.argmax())]
    for b in back[::-1]: at.append(int(np.clip(b[at[-1]], 0, len(best)-1)))
    at = np.array(at[::-1]); plain = gaussian_filter1d(fall[np.arange(len(c)), at], 4, mode="nearest"); c = c+way*(gaussian_filter1d(B[at], 2.)*big)[:, None]; return c, down(c), plain


def undercut(field, shape, marks, pictures, views, face, tell=lambda *a: None, soft=.5):
    """Before a neck no outline shows where a head ends, so between the outlines a second chin hangs below the first. But the line of the jaw is drawn there, and it is an outline too: what lies below it in any picture that draws it plainly is no part of the head.
    Only the neck goes on there. A round edge is in shade before it ends, but how low the chin comes is known from beside, so every line is first let down until it runs under that. Pictures from about the same side agree on it before they are heard."""
    from . import around as A
    lines, sides = {}, {}
    for k, l in zip(some := [k for k in marks if k in pictures and pictures[k].close and not pictures[k].over], together(lambda k: drawn(pictures[k], views[k], marks[k]), some)):
        if l is not None and (l[2] > .06).mean() > .2: lines[k] = l; sides.setdefault(int(((A.side_now(views[k])+195) % 360)//30), []).append(k)
    if len(sides) < 2: return
    chin = face[:, 2].min(); mid = np.array([face[:, 0].mean(), face[:, 1].mean()+9]); neck = (lambda p: field.collar.neck(p)[0]) if field.collar is not None else column(field, mid[0], face[:, 1].min(), chin)
    if neck is None: return
    box = A.Grid((*(mid-[9.5, 13]), chin-2.5), (*(mid+[9.5, 3]), chin+7.5), .25); p = box.at.astype(float); v = p[:, :2]-(mid if field.collar is None else field.collar.mid); v = v/np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-6)
    tip = np.concatenate([A.Grid.skin(g, F) for g, F in ([field.near] if field.near is not None else [field.body])]); tip = tip[(np.abs(tip[:, 0]-mid[0]) < 1.2) & (np.abs(tip[:, 2]-chin) < 2) & (tip[:, 1] < face[:, 1].min()+6)]; tip = tip[neck(tip) > 1]
    def under(k, p): c, down, _ = lines[k]; u = pictures[k].on(views[k](p)); j = cKDTree(c).query(u)[1]; return ((u-c[j])*down[j]).sum(1)/np.exp(views[k].v[3]), j
    low = {k: float(np.clip(np.quantile(under(k, tip)[0], .95), 0, 1)) if len(tip) > 20 else 0. for k in lines}
    def below(k):
        c, down, plain = lines[k]; far, j = under(k, p); end = np.minimum(j, len(c)-1-j); toward = v @ views[k].eye[:2]
        far = far-low[k]-2.5*(1-smooth(.45, .75, down[j, 1]))-1.5*(1-smooth(-.1, .35, toward))-1.5*(1-smooth(3, 12, end))-1.5*(1-smooth(.02, .035, plain[j])); return np.where((end > 2) & (toward > -.2), far, -9)
    far = dict(zip(lines, together(below, lines))); cut = np.full(len(p), -9.)
    for some in sides.values():
        f = np.stack([far[k] for k in some]); f = np.where(f > -8, f, np.nan); has = np.isfinite(f).any(0); f[0, ~has] = -9; cut = np.maximum(cut, np.nanmedian(f, 0))
    turn = np.abs(np.degrees(np.arctan2(v[:, 0], -v[:, 1]))); near = (1-smooth(2.5, 4, cKDTree(shape[0][shape[2] > .3]).query(p)[0]))*(1-smooth(82, 104, turn))*smooth(chin-1.6, chin-1, p[:, 2]); cut = gaussian_filter(np.clip(cut-.08, -1, 2).reshape(box.n), .25/box.h); d = neck(p).reshape(box.n)
    h = np.clip(.5+(cut-d)/(2*soft), 0, 1); cut = cut+(d-cut)*h-soft*h*(1-h); near = near.reshape(box.n); most = 0.      # rounded where it goes over into the neck
    for grid, F in [field.body, *([field.top] if field.top else []), *([field.near] if field.near is not None else [])]:
        i = np.flatnonzero(((grid.at > box.lo+box.h) & (grid.at < box.lo+(box.n-1)*box.h)).all(1) & (np.abs(F.ravel()) < 3)); add = box.sample(near, grid.at[i])*np.clip(box.sample(cut, grid.at[i])-F.ravel()[i], 0, 3); F.ravel()[i] += add; most = max(most, float(add[F.ravel()[i]-add < 0].max(initial=0)))
    tell("under the jaw", len(lines), "pictures draw it, let down", {k[:12]: round(x, 2) for k, x in low.items()}, "most taken off", round(most, 2))


def into(field, shape, ears=None, reach=2.6):
    """Give the solid this face. Its hair, ears and neck stay as the outlines have them.
    From every side something else lies behind a cheek and a jaw, so the outlines fill what is hollow before an ear and under a chin. There the face says where it ends."""
    from . import around as A
    Q, N, w = shape; tree = cKDTree(Q); hard = Q[w > .5]; big = np.ptp(hard[:, 2])/16; box = A.Grid(hard.min(0)-1.2, hard.max(0)+1.2, .1); field.near = None; low = Q[w > .5, 2].min(); chin = Q[(w > .5) & (Q[:, 1] < np.percentile(hard[:, 1], 30)), 2].min()
    if ears is not None: box = A.Grid(box.lo, np.maximum(box.lo+(box.n-1)*box.h, [-1e9, ears+.5, -1e9]), .1)
    field.near = box, field(box.at).reshape(box.n).astype("f4"); tube = None      # a nose needs a finer grid than a coat
    if ears is not None:                                                 # the neck goes on up into the head as wide as it is below the jaw
        tube = neck = column(field, Q[:, 0].mean(), hard[:, 1].min(), chin)
    def nearest(p): d, j = tree.query(p, 12); g = 1/(d+.15)**2; g /= g.sum(1, keepdims=True); return d[:, 0], (((p[:, None]-Q[j])*N[j]).sum(2)*g).sum(1), (w[j]*g).sum(1)
    def give(q):
        grid, F = q; lo, hi = Q[w > 0].min(0)-reach, Q[w > 0].max(0)+reach; i = np.flatnonzero(((grid.at > lo) & (grid.at < hi)).all(1) & (np.abs(F.ravel()) < 9)); p = grid.at[i]; d, far, near = (np.concatenate(v) for v in zip(*together(lambda b: nearest(p[b]), batches(len(p), 20000) or [slice(0)]))); fade = 1-smooth(reach, 2*reach, d); near = near*fade; f = F.ravel(); add, W = np.zeros((2, F.size), "f4"); cut = 0*near
        if tube: cut = fade*(1-smooth(-.9, -.1, p[:, 1]-ears-1.7*big*(1-smooth(chin+4.3*big, chin+5.5*big, p[:, 2]))))*smooth(chin-2.5, chin-.5, p[:, 2])*(1-smooth(chin+11, chin+15, p[:, 2]))*(1-near); far_ = np.where(p[:, 2] < chin+6, np.minimum(far, neck(p)-.1), far); hole = np.clip(far_, -3, 3)-np.clip(f[i], -3, 3)
        add[i] = near*(np.clip(far, -3, 3)-np.clip(f[i], -3, 3))+(cut*np.maximum(hole, 0) if tube else 0); W[i] = np.maximum(near, cut); W = W.reshape(F.shape)**2
        add = add.reshape(F.shape); F += W*add+(1-W)*gaussian_filter(add, .45/grid.h)      # where it runs out into the hair it does so softly
    together(give, [field.body, *([field.top] if field.top else []), field.near])


def beside(p, n, marks, pictures, views):
    """How far below the edge of the face every place lies, as each picture from beside marks that edge, and how far it can tell."""
    out = []
    for k, m in marks.items():
        v, q = views[k], pictures[k]; c = m[JAW]; big = np.exp(v.v[3]); a, b = (np.linalg.norm(np.diff(x, axis=0), axis=1).sum() for x in (c[:8], c[-8:]))
        if max(a, b) < 1.5*min(a, b): continue                           # from the front the edge is the end of the cheek, not the line of the jaw
        c = c if a > b else c[::-1]; c = c[2:10]; s = np.linspace(0, len(c)-1, 120); c = np.stack([gaussian_filter1d(np.interp(s, np.arange(len(c)), c[:, e]), 6, mode="nearest") for e in (0, 1)], 1); way = np.gradient(c, axis=0); way = np.stack((-way[:, 1], way[:, 0]), 1)/np.linalg.norm(way, axis=1, keepdims=True); way *= np.sign(((c-m.mean(0))*way).sum()); u = q.on(v(p)); d, i = cKDTree(c).query(u)
        far = ((u-c[i])*way[i]).sum(1)/big; out.append((far, smooth(.15, .5, n @ v.eye)*(d < 2.5*big)*(i > 1)*(i < len(c)-2), 1-i/(len(c)-1)))
    return out


def marked(q, about, mid):
    """The line of the jaw in space, from ear to ear, where the pictures marked it: how far along it every place lies, 100 at an ear, and how far below it."""
    w = np.sum([a[1] for a in about], 0); far, along = (np.sum([a[e]*a[1] for a in about], 0)/np.maximum(w, 1e-3) for e in (0, 2)); on = (w > .5) & (np.abs(far) < .12); lines = []
    for side in (-1, 1):
        m = on & ((q[:, 0]-mid[0])*side > .3); s = np.arange(.02, .99, .02); g = np.exp(-((along[m]-s[:, None])/.03)**2) if m.sum() > 60 else np.zeros((1, 1)); keep = g.sum(1) > 1.5
        if keep.sum() < 25: return None
        lines.append((g[keep] @ q[m])/g[keep].sum(1)[:, None])
    c = np.concatenate((lines[0][::-1], lines[1])); c = gaussian_filter1d(c, 1.5, axis=0, mode="nearest"); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]; even = np.arange(0, s[-1], .05); c = np.stack([np.interp(even, s, c[:, e]) for e in range(3)], 1); c = gaussian_filter1d(c, 8, axis=0, mode="nearest"); chin = np.abs(c[:, 0]-mid[0]).argmin()
    d, i = cKDTree(c).query(q); v = q-c[i]; near = (w > .5) & (d < 1.2) & (d > .2); down = np.zeros_like(c); np.add.at(down, i[near], (v/d[:, None]*np.sign(far)[:, None])[near]); down = gaussian_filter1d(down, 12, axis=0, mode="nearest"); down /= np.maximum(np.linalg.norm(down, axis=1, keepdims=True), 1e-6)
    end = np.r_[np.full(chin, max(chin, 1)), np.full(len(c)-chin, max(len(c)-1-chin, 1))]; past = np.where((i == 0) | (i == len(c)-1), np.abs((v*np.gradient(c, axis=0)[i]).sum(1)/.05), 0); return (i-chin)/end[i]*100+np.sign(i-chin)*past*8, d*np.where((v*down[i]).sum(1) > 0, 1, -1)


OTHER = .3                                       # how far the three colours may part from cheek to neck, as logarithms


def jawline(p, n, piece, inner, face, seen_by, colour, tell=lambda *a: None, wide=2., fine=.1, about=()):
    """The line of the jaw as all the pictures of a head draw it: a light edge where the cheek turns under, and the shade of the neck below it. Each has it a little off the others and in a light of its own, so
    every one is laid out flat along the jaw, moved until its line lies on the line they share, and brought to the tone of the cheek above. What most of them show there is skin like any other and stays when the head turns.
    `seen_by` holds for each picture the colours it gives the places and how far it is to be believed. Returns the places, how much of each this decides, its colour, and how far each lies under the jaw."""
    c, chin = face.mean(0), face[:, 2].min(); ax, ay = c[0], c[1]+8; i = np.flatnonzero((piece == 0) & ~inner & (p[:, 2] > chin-10) & (p[:, 2] < chin+11) & (np.hypot(p[:, 0]-ax, p[:, 1]-ay) < 14) & (p[:, 1] < c[1]+13)); q = p[i]
    if len(i) < 2000: return None
    turn = np.degrees(np.arctan2(q[:, 0]-ax, ay-q[:, 1])); out = np.hypot(q[:, 0]-ax, q[:, 1]-ay); A = np.arange(-104, 104+wide, wide); B = np.arange(-6, 8+fine/2, fine); R, Z = np.zeros(len(A)), np.zeros(len(A))
    track = marked(q, [(d[i], w[i], s[i]) for d, w, s in about], c) if len(about) > 2 else None
    if track is not None: turn, t = track
    else:
        for a in range(len(A)):                                              # where the head turns under, from ear to ear
            m = np.flatnonzero((np.abs(turn-A[a]) < wide) & (q[:, 2] > chin-1.5) & (q[:, 2] < chin+6))
            if len(m) < 12: return None
            k = m[np.argsort(q[m, 2]-out[m])[:12]]; R[a], Z[a] = out[k].mean(), q[k, 2].mean()
        R, Z = (gaussian_filter1d(median_filter(v, 5), 2) for v in (R, Z)); r, z = np.interp(turn, A, R), np.interp(turn, A, Z); t = np.hypot(out-r, q[:, 2]-z)*np.where(r-out+z-q[:, 2] > 0, 1, -1)
    row, col = np.round((turn-A[0])/wide).astype(int), np.round((t-B[0])/fine).astype(int); on = (row >= 0) & (row < len(A)) & (col >= 0) & (col < len(B)); cell, size = (row*len(B)+col)[on], (len(A), len(B))
    flat = lambda v: gaussian_filter(np.bincount(cell, v[on], size[0]*size[1]).reshape(size), (.8, .8))
    def spread(v, w): W = flat(w); return np.stack([flat(v[:, e]*w) for e in range(3)], -1)/np.maximum(W, 1e-3)[..., None], W
    own, have = spread(colour[i], np.ones(len(i))); logs, sure, line = [], [], []
    for v, w in seen_by:
        M, W = spread(v[i], w[i]); W = np.clip(W, 0, 1)*(W > .25); L = np.log(np.maximum(M, 1e-3)); g = L.mean(2); near = lambda v, s: gaussian_filter1d(v, s/fine, axis=1); resp = np.where(W > 0, g-near(g*W, .7)/np.maximum(near(W, .7), 1e-3), 0)*W
        if (W > 0).mean() > .03: logs.append(L); sure.append(W); line.append(gaussian_filter1d(np.maximum(resp, -.05), 1.2, axis=0))
    if len(logs) < 3: return None
    def path(S, stiff):                                                  # the brightest way along the jaw that does not jump
        step = np.arange(-6, 7); best, back = S[0].copy(), []
        for a in range(1, len(S)): to = np.stack([np.r_[np.full(max(k, 0), -9.), best[max(-k, 0):len(best)-max(k, 0)], np.full(max(-k, 0), -9.)]-stiff*k*k for k in step]); j = to.argmax(0); back.append(np.arange(len(best))-step[j]); best = to.max(0)+S[a]
        at = [int(best.argmax())]
        for b in back[::-1]: at.append(int(np.clip(b[at[-1]], 0, len(best)-1)))
        return np.array(at[::-1])
    total = sum(line)/np.maximum(sum(sure), 1); total[(B > 2) | (B < (-5.5*smooth(35, 95, np.abs(A)))[:, None])] = -1      # near where it turns under, and up to the ear
    if track is not None: total[:, (B < -.8) | (B > 1.5)] = -1; total = np.maximum(total, -1)-.01*np.abs(B)      # the marks say roughly where, the light says where to a hair
    T = gaussian_filter1d(path(total, .0008).astype(float), 1.5); there = total[np.arange(len(A)), np.round(T).astype(int)]; tell("jaw line", round(float(np.median(there)), 3), (B[0]+fine*T[::8]).round(1))
    if np.median(there) < .015: return None                              # nothing of the kind is drawn on this one
    ways = np.arange(len(B))-(len(B)-1)/2; K = np.arange(-30, 71); votes, weigh = [], []
    for L, W, S in zip(logs, sure, line):
        u = np.arange(-10, 11); at = T[:, None]+u; near = map_coordinates(S, [np.repeat(np.arange(len(A))[:, None], len(u), 1), at], order=1, mode="nearest"); move = u[path(near, .0015)].astype(float); w = np.maximum(near.max(1), 0)+1e-4; move = gaussian_filter1d(move*w, 3)/gaussian_filter1d(w, 3)
        at = [np.repeat(np.arange(len(A))[:, None], len(K), 1), (T+move)[:, None]+K]; V = np.stack([map_coordinates(L[..., e], at, order=1, mode="nearest") for e in range(3)], -1); w = map_coordinates(W, at, order=1, cval=0); votes.append(V); weigh.append(w)
    at = [np.repeat(np.arange(len(A))[:, None], len(K), 1), T[:, None]+K]; F = np.stack([map_coordinates(np.log(np.maximum(own[..., e], 1e-3)), at, order=1, mode="nearest") for e in range(3)], -1); cheek = smooth(-28, -22, K)*(1-smooth(-14, -9, K))
    for V, w in zip(votes, weigh): g = gaussian_filter1d((w*cheek).sum(1), 3); V += (gaussian_filter1d(((F-V)*(w*cheek)[..., None]).sum(1), 3, axis=0)/np.maximum(g, 1e-3)[:, None])[:, None]; w *= smooth(.3, 2., g)[:, None]
    many = gaussian_filter1d(sum(np.clip(w[:, (K > -5) & (K < 5)].mean(1)*1.5, 0, 1) for w in weigh), 2); tell("seen by", many[::8].round(1))
    if np.median(many[np.abs(A) < 85]) < 2.5: return None                # one or two alone cannot tell a line of the face from a light of their own
    V, w = np.stack(votes), np.stack(weigh); o = np.argsort(V.mean(3), 0); V = np.take_along_axis(V, o[..., None], 0); w = np.take_along_axis(w, o, 0); s = w.sum(0); rank = (np.cumsum(w, 0)-.5*w)/np.maximum(s, 1e-6); want = .5+.25*np.exp(-(K/4.)**2)-.28*smooth(4, 10, K); mid = np.exp(-((rank-want)/.18)**2)*w; X = (V*mid[..., None]).sum(0)/np.maximum(mid.sum(0), 1e-6)[..., None]; known = np.clip(s, 0, 1)
    for wide_ in (1.5, 4, 9, 20): full = gaussian_filter1d(known, wide_, axis=0); Y = gaussian_filter1d(X*known[..., None], wide_, axis=0)/np.maximum(full, 1e-4)[..., None]; hole = known < .5; X = np.where(hole[..., None] & (full > .02)[..., None], known[..., None]*X+(1-known[..., None])*Y, X); known = np.where(hole & (full > .02), .5, known)      # what none of them sees, right under the chin, as it is on either side
    below = ((X[:, (K > 14) & (K < 45)].mean(1)-(X*cheek[None, :, None]).sum(1)/cheek.sum())[np.abs(A) < 50]); below = float(np.median(np.std(below, 1))); tell("below the jaw another colour by", round(below, 2))
    if below > OTHER: return None                                        # a collar that comes up to the jaw is no skin in the shade, and has an edge of its own
    slow = [gaussian_filter1d(X, s, axis=0) for s in (2.5, 7)]; low = smooth(3, 12, K)[None, :, None]; X = slow[0]*(1-low)+slow[1]*low
    tone = (X*cheek[None, :, None]).sum(1, keepdims=True)/cheek.sum(); X = X-np.maximum(X-tone, 0)*(1-(.55+.25*smooth(8, 45, np.abs(A)))*(1-.6*smooth(55, 95, np.abs(A))))[:, None, None]      # the light along it is what draws a jaw before its neck
    k = t/fine-B[0]/fine-np.interp(turn, A, T); at = [np.clip((turn-A[0])/wide, 0, len(A)-1), np.clip(k-K[0], 0, len(K)-1)]; much = smooth(-12, -5, k)*(1-smooth(30, 66, k))*(1-(smooth(88, 102, np.abs(turn)) if track is None else smooth(52, 88, np.abs(turn))))*(1-smooth(50, 92, np.abs(turn))*smooth(-1, 7, k))*np.clip(map_coordinates(known, at, order=1)*2, 0, 1)*smooth(1.5, 3.5, out)
    return i, much, np.exp(np.stack([map_coordinates(X[..., e], at, order=1) for e in range(3)], 1)).astype("f4"), smooth(-2, 8, k)
