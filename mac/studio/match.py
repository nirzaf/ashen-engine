"""Shape a sculpture until it is what a picture shows.

Name places on the sculpture and say where each picture has them. One law: a place is
the same place in every picture. From that alone come the turn of the thing in each
picture and the one smooth change of shape that brings every place home. The left and
right half change alike, so one picture tells the depth, and a second one confirms it."""
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

MIRROR = np.array([-1., 1, 1])


class View:
    """How a picture sees the thing: a turn, a size and a place in the picture. x is right in
    the picture when the thing faces it, y goes away and z up. It turns about `mid`, `far` from the camera."""

    def __init__(self, v, far, mid=(0, 0, 0)):
        self.v, self.far, self.mid, self.turn = np.array(v, float), far, np.array(mid, float), Rotation.from_rotvec(v[:3]).as_matrix()

    def __call__(self, p):
        q = (np.asarray(p, float)-self.mid) @ self.turn.T; k = np.exp(self.v[3])/(1+q[..., 1]/self.far)
        return np.stack((self.v[4]+k*q[..., 0], self.v[5]-k*q[..., 2]), -1)

    def slope(self, p):
        """How the pixel of a point moves with the point, and with the view."""
        q = (np.asarray(p, float)-self.mid) @ self.turn.T; d = 1+q[:, 1]/self.far; k = np.exp(self.v[3])/d; o = 0*k
        J = np.stack((np.stack((k, -k*q[:, 0]/d/self.far, o), -1), np.stack((o, k*q[:, 2]/d/self.far, -k), -1)), 1)
        spin = np.stack([J @ w for w in (np.stack((o, -q[:, 2], q[:, 1]), -1)[..., None], np.stack((q[:, 2], o, -q[:, 0]), -1)[..., None], np.stack((-q[:, 1], q[:, 0], o), -1)[..., None])], -1)[:, :, 0]
        size = np.stack((k*q[:, 0], -k*q[:, 2]), -1)[..., None]; at = np.broadcast_to(np.eye(2), (len(q), 2, 2))
        return J @ self.turn, np.concatenate((spin, size, at), 2)

    def moved(self, d):
        return View(np.concatenate(((Rotation.from_rotvec(d[:3])*Rotation.from_rotvec(self.v[:3])).as_rotvec(), self.v[3:]+d[3:])), self.far, self.mid)

    def line(self, px):
        """The points behind a pixel: a start and a step for every centimetre further away."""
        px = np.asarray(px, float); k = np.exp(self.v[3]); a = np.stack(((px[..., 0]-self.v[4])/k, 0*px[..., 0], -(px[..., 1]-self.v[5])/k), -1); return a @ self.turn+self.mid, (a/self.far+[0, 1, 0]) @ self.turn

    @property
    def eye(self):
        return self.turn.T @ [0, -1., 0]


def seat(points, pixels, far, mid):
    """The view that puts points nearest to their pixels, tried from all round."""
    P, Q = np.array(points, float), np.array(pixels, float); wide = max(np.ptp(P, axis=0).max(), 1e-6); size = np.log(max(np.ptp(Q, axis=0).max(), 1.)/wide); tries = []
    for yaw in range(-150, 181, 30):
        for tip in (-25, 0, 25):
            R = Rotation.from_euler("zx", [yaw, tip], degrees=True); at = View([*R.as_rotvec(), size, 0, 0], far, mid); off = (Q-at(P)).mean(0); tries.append((np.linalg.norm(at(P)+off-Q, axis=1).sum(), [*R.as_rotvec(), size, *off]))
    go = lambda v: least_squares(lambda v: (View(v, far, mid)(P)-Q).ravel()/np.exp(size), v, loss="soft_l1", f_scale=.03*wide, x_scale=[1, 1, 1, 1, 100, 100], max_nfev=60); best = min((go(v) for _, v in sorted(tries, key=lambda t: t[0])[:4]), key=lambda r: r.cost)
    return View(best.x, far, mid)


class Shape:
    """A smooth change of shape, the same on both sides: soft hands at `centres`, each `width` wide."""

    def __init__(self, centres, width, twin=True):
        self.c, self.w, self.twin = np.asarray(centres, float), np.asarray(width, float), twin; self.k = np.zeros_like(self.c); self.up = None

    def rows(self, p):
        near = lambda c: np.exp((2*(p @ c.T)-(p*p).sum(1)[:, None]-(c*c).sum(1))/self.w**2); a = near(self.c)
        if not self.twin: return a, a
        b = near(self.c*MIRROR); return a-b, a+b                       # across, and the other two ways

    def stretch(self, p):
        """How the change differs from one spot to the next: (3 ways, points, hands) for across and the rest."""
        near = lambda c: np.exp(-((p[:, None]-c[None])**2).sum(-1)/self.w**2)[None]*(-2*(p[:, None]-c[None])/self.w[:, None]**2).transpose(2, 0, 1); a = near(self.c)
        if not self.twin: return a, a
        b = near(self.c*MIRROR); return a-b, a+b

    def __call__(self, p):
        p = np.asarray(p, float).reshape(-1, 3); out = p.copy(); c = np.concatenate((self.c, self.c*MIRROR)) if self.twin else self.c; far = 3.7*self.w.max(); hit = np.flatnonzero(((p > c.min(0)-far) & (p < c.max(0)+far)).all(1))      # past that nothing moves
        for i in range(0, len(hit), 20000): j = hit[i:i+20000]; x, y = self.rows(p[j]); out[j] += np.stack((x @ self.k[:, 0], y @ self.k[:, 1], y @ self.k[:, 2]), 1)
        if self.up: h, lo, hi = self.up; t = np.clip((p[:, 2]-lo)/(hi-lo), 0, 1); out[:, 2] += h*t*t*(3-2*t)
        return out

    def slopes(self, p):
        x, y = self.stretch(p); return np.eye(3)+np.stack((x @ self.k[:, 0], y @ self.k[:, 1], y @ self.k[:, 2]), 0).transpose(2, 0, 1)


def edge_of(view, surface, line, wide, sign=0):
    """Where the outline a picture shows is on the surface: points of the rim, their pixels and the way across."""
    N, W = surface; e = view.eye; one = wide/22; q = view(W); lean = N @ e; rim = np.flatnonzero(np.abs(lean) < .16)
    J, _ = view.slope(W[rim]); way = np.einsum("nij,nj->ni", J, N[rim]); way /= np.maximum(np.linalg.norm(way, axis=1, keepdims=True), 1e-9); k = np.exp(view.v[3])
    t = np.gradient(line, axis=0); t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9); out = np.stack((-t[:, 1], t[:, 0]), 1); tries = {}
    for s in ((1, -1) if sign == 0 else (sign,)):
        d = np.linalg.norm(q[rim][None]-line[:, None], axis=2)/(k*one)+4*((way @ (s*out).T).T < .7); near = d.argmin(1); far = d[np.arange(len(line)), near]; tries[s] = (np.minimum(far, 3).sum(), near, far)
    s = min(tries, key=lambda v: tries[v][0]); _, near, far = tries[s]; ok = far < 2.5
    return rim[near[ok]], line[ok], s*out[ok], s


def even(line, step):
    line = np.asarray(line, float); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]; u = np.linspace(0, s[-1], max(3, int(s[-1]/step)+1)); return np.stack([np.interp(u, s, line[:, k]) for k in (0, 1)], 1)


def apart(p, gap):
    """Those of the points that keep `gap` from each other."""
    keep = []
    for v in p:
        if not keep or np.linalg.norm(np.array(keep)-v, axis=1).min() > gap: keep.append(v)
    return np.array(keep)


def hands(points, marks, wide, twin=True, stiff=.5, deep=1., still=0.):
    """A shape that can still become anything: broad hands all over, small ones where something is marked. And what keeps each way calm.
    `deep` holds the way a picture sees least, from front to back, and `still` whatever lies far from every mark."""
    rng = np.random.default_rng(1); some = points[rng.permutation(len(points))[:6000]]; half = some[some[:, 0] > -.02*wide] if twin else some; m = marks*np.where(twin & (marks[:, :1] < 0), MIRROR, 1)
    broad, small = apart(half, .20*wide), apart(m, .05*wide); shape = Shape(np.concatenate((broad, small)), np.r_[np.full(len(broad), .28*wide), np.full(len(small), .115*wide)], twin); H = len(shape.c)
    felt = some[:900]; A, B = shape.stretch(felt); dim = np.sqrt(260/len(felt))/stiff; a, b = shape.rows(felt)
    all_ = np.concatenate((m, m*MIRROR)) if twin else m; far = np.clip(np.linalg.norm(felt[:, None]-all_[None], axis=2).min(1)/(.32*wide), 0, 1); held = (dim*.5/wide*(1+still*far*far))[:, None]
    calm = [np.vstack((q.reshape(-1, H)*dim, v*held, 1e-2*np.eye(H))) for q, v in ((A, a), (B, b))]; return shape, [calm[0], calm[1]*deep, calm[1]]


def shifted(points, home, shift):
    """The smooth change that takes named places where they are sent, in cm, and leaves the other named ones be."""
    at = np.array(list(home.values()), float); wide = spread(at); mid = (at.min(0)+at.max(0))/2; near = np.flatnonzero(np.linalg.norm(points-mid, axis=1) < .75*wide); shape, calm = hands(points[near].astype(float), at, wide, stiff=.8)
    go = {**{k: v for k, v in shift.items()}, **{k.replace(a, b, 1): np.array(v)*MIRROR for k, v in shift.items() for a, b in (("left ", "right "), ("right ", "left ")) if k.startswith(a) and k.replace(a, b, 1) not in shift}}
    want = np.array([go.get(k, (0, 0, 0)) for k in home], float); sure = 1/np.array([.0015*wide if k in go else .012*wide for k in home])[:, None]; rows = shape.rows(at)
    for d in range(3): M = np.vstack((rows[min(d, 1)]*sure, calm[d])); shape.k[:, d] = np.linalg.lstsq(M, np.r_[want[:, d]*sure[:, 0], np.zeros(len(calm[d]))], rcond=None)[0]
    return shape


def solve(pictures, skin, wide, twin=True, stiff=.5, rounds=16, tell=False, deep=2.5, still=1.5):
    """`pictures` is {name: {"at": points, "to": pixels, "trust": cm, "edges": [lines]}}. `skin` is the surface
    (points, normals) that outlines belong to and `wide` the size of what the marks lie on, in cm."""
    views, signs = {}, {}
    P, N = skin; marks = np.concatenate([q["at"] for q in pictures.values()]); both = np.concatenate((marks, marks*MIRROR)) if twin else marks
    mid = (marks.min(0)+marks.max(0))/2*([0, 1, 1] if twin else 1)
    for n, q in pictures.items(): views[n] = seat(q["at"], q["to"], wide*8, mid)
    shape, calm = hands(P, marks, wide, twin, stiff, deep, still); H = len(shape.c)
    names = list(pictures)
    for turn in range(rounds):
        J, r = [], []; edges = 0
        if any(q.get("edges") for q in pictures.values()): W = shape(P); M = np.linalg.inv(shape.slopes(P)); n = np.einsum("nji,nj->ni", M, N); n /= np.linalg.norm(n, axis=1, keepdims=True)
        for i, name in enumerate(names):
            q, v = pictures[name], views[name]; k = np.exp(v.v[3]); at = np.asarray(q["at"], float); x, y = shape.rows(at); w = shape(at); a, c = v.slope(w)
            def put(rows, base, err, sig):                              # rows (n, 3): how the error moves with the point
                x, y = shape.rows(base); full = np.zeros((len(rows), 3*H+6*len(names))); full[:, :H], full[:, H:2*H], full[:, 2*H:3*H] = rows[:, :1]*x, rows[:, 1:2]*y, rows[:, 2:3]*y; return full/sig, -err/sig
            err = v(w)-q["to"]; soft = np.asarray(q["trust"], float)*k; soft = soft*np.sqrt(1+(np.linalg.norm(err, axis=1)/(soft*6))**2)
            for d in (0, 1): f, e = put(a[:, d], at, err[:, d], soft[:, None]); f[:, 3*H+6*i:3*H+6*i+6] = c[:, d]/soft[:, None]; J.append(f); r.append((-err[:, d]/soft))
            if turn > 1:
                for j, line in enumerate(q.get("edges", ())):
                    hit, px, way, signs[name, j] = edge_of(v, (n, W), even(line, .035*wide*k), wide, signs.get((name, j), 0) if turn > 3 else 0)
                    if len(hit): a, c = v.slope(W[hit]); err = ((v(W[hit])-px)*way).sum(1); sig = .0045*wide*k*np.sqrt(1+(err/(.06*wide*k))**2); f, _ = put(np.einsum("ni,nij->nj", way, a), P[hit], err, sig[:, None]); f[:, 3*H+6*i:3*H+6*i+6] = np.einsum("ni,nij->nj", way, c)/sig[:, None]; J.append(f); r.append(-err/sig)
        hold = np.zeros((3*len(calm[0]), 3*H+6*len(names))); rest = np.zeros(len(hold)); L = len(calm[0])
        for d in range(3): hold[L*d:L*(d+1), H*d:H*(d+1)] = calm[d]; rest[L*d:L*(d+1)] = -calm[d] @ shape.k[:, d]
        M, y = np.vstack((*J, hold)), np.concatenate((*r, rest)); G = M.T @ M; G[np.diag_indices(len(G))] += np.r_[np.full(3*H, 1e-6), np.full(6*len(names), 1e-3)]; x = np.linalg.solve(G, M.T @ y)
        if tell: print(turn, "marks", round(float(np.sqrt(np.mean(np.concatenate([((views[n](shape(q["at"]))-q["to"])/np.exp(views[n].v[3])).ravel() for n, q in pictures.items()])**2))), 3), "size", [round(float(v.v[3]), 3) for v in views.values()], "step", round(float(np.abs(x[:3*H]).max()), 2), np.abs(x[3*H:]).max().round(2), "hands", np.abs(shape.k).max().round(2))
        shape.k += x[:3*H].reshape(3, H).T
        for i, name in enumerate(names): views[name] = views[name].moved(x[3*H+6*i:3*H+6*i+6])
    return shape, views, signs


def shared(work, items):
    """Do a thing for every item, on all cores."""
    from concurrent.futures import ThreadPoolExecutor
    items = list(items)
    if len(items) < 2: return [work(i) for i in items]
    with ThreadPoolExecutor() as pool: return list(pool.map(work, items))


class Mover:
    """Everything that moves what is already there: the change of shape a picture asked for, then the pushes."""

    def __init__(self, *steps): self.steps = [q for q in steps if q is not None]

    def __bool__(self): return bool(self.steps)

    def __call__(self, p):
        p = np.asarray(p); many = p.ndim == 2 and len(p) > 60000
        if many: return np.concatenate(shared(self, (p[i:i+30000] for i in range(0, len(p), 30000))))
        for q in self.steps: p = q(p)
        return np.asarray(p, float).reshape(-1, 3)

    def ball(self, at, front):
        """How an eyeball goes along: whole and round, with its front where the lids went. A turn with a size, and a step."""
        at, e = np.asarray(at, float), .3; J = np.stack([(self(at+np.eye(3)[k]*e)-self(at-np.eye(3)[k]*e))[0]/(2*e) for k in range(3)], 1); u, _, v = np.linalg.svd(J); R = u @ v
        A = R*np.sqrt(np.linalg.norm(J[:, 0])*np.linalg.norm(J[:, 2])); f = at+np.asarray(front, float); return A, self(f)[0]-A @ f

    def many(self, p, run=None, step=.25):
        """For millions of points: worked out on a grid, then read from it. With `run`, also where each direction goes."""
        from concurrent.futures import ThreadPoolExecutor
        lo = p.min(0)-2*step; n = np.ceil((p.max(0)+2*step-lo)/step).astype(int)+1; axes = [lo[k]+step*np.arange(n[k]) for k in range(3)]
        plane = lambda x: (lambda g: (self(g)-g).astype("f4"))(np.stack(np.meshgrid([x], axes[1], axes[2], indexing="ij"), -1).reshape(-1, 3))
        with ThreadPoolExecutor() as pool:
            G = np.stack(list(pool.map(plane, axes[0]))).reshape(-1, 3); dy, dx = n[2], n[1]*n[2]
            def read(q):
                v = (q-lo.astype("f4"))/np.float32(step); i = v.astype("i4"); f = v-i; g = 1-f; k = i[:, 0]*dx+i[:, 1]*dy+i[:, 2]; out = 0
                for a, wa in ((0, g[:, 0]), (dx, f[:, 0])):
                    for b, wb in ((0, g[:, 1]), (dy, f[:, 1])):
                        w = wa*wb; out = out+G[k+a+b]*(w*g[:, 2])[:, None]+G[k+a+b+1]*(w*f[:, 2])[:, None]
                return out
            def one(s):
                q = p[s].astype("f4"); a = q+read(q)
                if run is None: return a, None
                t = run[s]; b = q+t*np.float32(.05); b = b+read(b)-a; return a, b/np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-9)
            done = list(pool.map(one, [slice(i, i+200000) for i in range(0, len(p), 200000)]))
        return np.concatenate([d[0] for d in done]), None if run is None else np.concatenate([d[1] for d in done])


def lay(view, px, head, middle, lift):
    """Lay pixels on a round thing: where the line of sight first comes within `lift` of it, or passes it closest."""
    from scipy.spatial import cKDTree
    v = head-middle; far = np.linalg.norm(v, axis=1); tree = cKDTree(v/far[:, None]); a, s = view.line(px); t = np.arange(-24, 24, .1); p = a[:, None]+s[:, None]*t[None, :, None]-middle; d = np.linalg.norm(p, axis=2); e, i = tree.query((p/d[..., None]).reshape(-1, 3), 4, workers=-1)
    over = d-((far[i]/(e+.02)).sum(1)/(1/(e+.02)).sum(1)).reshape(d.shape)-np.asarray(lift, float)[:, None]; hit = over <= 0; k = np.where(hit.any(1), hit.argmax(1), over.argmin(1)); return p[np.arange(len(k)), k]+middle


def unshaped(shape, q):
    """Where a point has to start to end up at `q`."""
    p = np.array(q, float)
    for _ in range(25): p = p-(shape(p)-q)
    return p


def spread(points):
    """How wide what the marks lie on is, a little more than the marks themselves."""
    return 1.7*float(np.ptp(points, axis=0).max())


def meet(doc, spots, skin, loose=.5, tell=False):
    """Solve a sculpture's `match`. Returns the shape, a view for every picture and how far, in cm, each mark still is."""
    pictures = {}
    for n, q in doc.items():
        read = q.get("read") or {}
        if len(q.get("points") or {}) >= 5 or read:
            names = list(q.get("points") or {}); pictures[n] = {"names": names, "at": np.array([*(spots[k] for k in names), *read.get("at", ())], float), "to": np.array([*(q["points"][k] for k in names), *read.get("to", ())], float), "edges": [np.array(l, float) for l in q.get("edges") or ()]}
    if not pictures: return None, {}, {}
    every = np.concatenate([q["at"] for q in pictures.values()]); wide = spread(every); mid = (every.min(0)+every.max(0))/2; P, N = skin; wide = max([wide, *(q["read"]["wide"] for q in doc.values() if q.get("read"))]); near = np.flatnonzero(np.linalg.norm(P-mid, axis=1) < .75*wide); near = near[np.random.default_rng(0).permutation(len(near))[:9000]]
    for q in pictures.values(): q["trust"] = np.array([(.012 if "ear" in k else .006 if "brow" in k else .003)*wide for k in q["names"]])
    for n, q in pictures.items(): q["trust"] = np.r_[q["trust"], np.array((doc[n].get("read") or {}).get("trust", ()), float)*wide]
    shape, views, _ = solve(pictures, (P[near].astype(float), N[near].astype(float)), wide, stiff=loose, tell=tell)
    misses = {n: {k: ((views[n](v)-t)/np.exp(views[n].v[3])*[1, -1]).round(2)[0].tolist() for k, v, t in zip(q["names"], [shape(a) for a in q["at"]], q["to"])} for n, q in pictures.items()}
    return shape, views, misses


# ---- colour ------------------------------------------------------------------------------------
def ease(x): x = np.clip(x, 0, 1); return x*x*(3-2*x)


def bright_(c): return c @ np.float32([.3, .5, .2])


def ground(image):
    """Where a picture shows nothing but the plain ground behind its figure, or None if it has no such ground."""
    from scipy.ndimage import binary_dilation, label
    y = np.sqrt(np.clip(image, 0, 1)); h, w = y.shape[:2]; k = max(2, w//150); rim = np.concatenate([a.reshape(-1, 3) for a in (y[:k], y[:, :k], y[:, -k:])]); usual = np.median(rim, 0); far = np.abs(y-usual).max(2); own = np.median(np.abs(rim-usual).max(1))
    if own > .05: return None
    marks, _ = label(far < max(.06, 4*own)); big = np.bincount(marks.ravel()) > max(20, w*h/20000); big[0] = False; bare = big[marks]
    marks, _ = label(far < max(.15, 6*own)); touch = np.bincount(marks[bare], minlength=marks.max()+1) > .3*np.bincount(marks.ravel()); touch[0] = False; return binary_dilation(bare | touch[marks], iterations=max(1, w//400))      # and the glow that fades into it


def colours(pictures, views, parts, shape, marks, mid, wide, lead, flat=(), known=(), posed=None, before={}):
    """What colour the pictures show every point to be, without the light that falls on it there, and how sure that is.
    `parts` holds points, normals and own colours, before any shaping. `lead` is the part both sides of which are alike,
    `marks` the pixels of the named places. Past them a picture may show anything, so there only what fits is believed. `flat` parts, such as brows, take one colour, the darkest the picture has there.
    `known` parts already have true colours of their own. `posed` holds the points and normals of every part as it stands in each picture,
    for a whole figure: then all of it is looked at, and what no picture shows wears what is usual at its height.
    `before` holds points of what stands in front and gets no colour, such as glasses: skin behind it takes the colour of the skin beside it."""
    from scipy.ndimage import distance_transform_edt, gaussian_filter, map_coordinates, zoom
    from scipy.spatial import ConvexHull, cKDTree
    from .likeness import Light
    names = list(parts); whole = posed is not None; rest = {} if whole else {n: (Mover(shape).many(q[0], np.zeros_like(q[0])+np.float32(1))[0] if len(q[0]) > 1500000 else shape(q[0])).astype("f4") for n, q in parts.items()}; sum_ = {n: np.zeros((len(q[0]), 3), "f4") for n, q in parts.items()}; sure, held = ({n: np.zeros(len(q[0]), "f4") for n, q in parts.items()} for _ in range(2)); vague, behind = np.full(len(parts[lead][0]), 9., "f4"), np.zeros(len(parts[lead][0]), bool)
    for name, image in pictures.items():
        at, turned = ({n: posed[name][n][i] for n in names} for i in (0, 1)) if whole else (rest, {n: q[1] for n, q in parts.items()})
        v = views[name]; size = float(np.exp(v.v[3])); cell = max(1., .15*size); h, w = image.shape[:2]; W, H = int(w/cell)+2, int(h/cell)+2; away = v.turn[1].astype("f4"); deep = np.full(W*H, 1e9, "f4"); who = np.full(W*H, -1, "i2"); put = {}
        for i, n in enumerate(names):
            px = v(at[n]).astype("f4"); d = (at[n]-v.mid.astype("f4")) @ away; near = whole | (np.linalg.norm(at[n]-mid.astype("f4"), axis=1) < 1.1*wide); ok = np.flatnonzero(near & (px > 0).all(1) & (px[:, 0] < w) & (px[:, 1] < h)); c = (px[ok]/np.float32(cell)).astype(int); c = c[:, 1]*W+c[:, 0]; z = np.full(W*H, 1e9, "f4"); np.minimum.at(z, c, d[ok]); win = z < deep; deep[win], who[win] = z[win], i; put[n] = px, d, ok, c
        only = deep
        if before: a = np.concatenate(list(before.values())).astype("f4"); px = v(a).astype("f4"); ok = (px > 0).all(1) & (px[:, 0] < w) & (px[:, 1] < h); c = (px[ok]/np.float32(cell)).astype(int); z = np.full(W*H, 1e9, "f4"); np.minimum.at(z, c[:, 1]*W+c[:, 0], ((a-v.mid.astype("f4")) @ away)[ok]); only = z; win = z < deep; deep[win], who[win] = z[win], len(names)
        D, I = deep.reshape(H, W), who.reshape(H, W); fold = np.zeros((H, W), bool)      # beside a fold, or where one thing ends, a picture is easily off by a little
        for a in (0, 1):
            j = np.abs(np.diff(D, axis=a)) > .05*wide; j |= np.diff(I, axis=a) != 0; lo, hi = [slice(None)]*2, [slice(None)]*2; lo[a], hi[a] = slice(None, -1), slice(1, None); fold[tuple(lo)] |= j; fold[tuple(hi)] |= j
        calm = 1-np.clip(gaussian_filter(fold*1., 1.)*1.3, 0, 1); soft = np.stack([gaussian_filter(image[..., k], max(.05*size, .3)) for k in range(3)], -1); got = {}; plain = ground(image); fair = None if plain is None else ease(distance_transform_edt(~plain)/(.045*size*wide)-.6).astype("f4")      # along its outline a picture shows glow, blur and what is behind
        for i, n in enumerate(names):
            px, d, ok, c = put[n]; q = px[ok].T[::-1]; strand = -11.9 < parts[n][3] < -10.9; f = np.ones(len(ok)) if strand else -(turned[n][ok] @ away); under = d[ok]-deep[c]-(0 if strand else .15/np.clip(f, .15, 1)); t = (1 if strand else ease((f-(.22 if whole else .04))/(.36 if whole else .25)))*ease(1.6-under/(.03*wide))*(map_coordinates(calm, q/cell-.5, order=1, mode="nearest") if not strand else (I.ravel()[c] == i))*(1 if whole else ease((1.1-np.linalg.norm(at[n][ok]-mid, axis=1)/wide)/.25))
            if fair is not None: t = t*map_coordinates(fair, q-.5, order=1, mode="nearest")
            got[n] = ok, t.astype("f4"), np.stack([map_coordinates(soft[..., k], q-.5, order=1, mode="nearest") for k in range(3)], 1).astype("f4"), f
        ok, t, c, f = got[lead]; k = np.flatnonzero(t > .7); k = k[np.random.default_rng(0).permutation(len(k))[:30000]]; light = None
        if len(k) > 500:                                                # what is smooth in the way it faces is light, the rest is colour
            see = lambda n, i: (lambda a: np.stack((a[:, 0], a[:, 2], -a[:, 1]), 1))(turned[n][i].astype(float) @ v.turn.T); light = Light(see(lead, ok[k]), np.tile([0, 0, 1.], (len(k), 1)), c[k]); bright = lambda x: x @ [.3, .5, .2]; usual = np.median(bright(light(see(lead, ok[k]), np.tile([0, 0, 1.], (len(k), 1)))))
        hull = None if whole else ConvexHull(marks[name]).equations; past = {n: 0*got[n][1] if whole else np.max(put[n][0][got[n][0]] @ hull[:, :2].T.astype("f4")+hull[:, 2].astype("f4"), 1)/(size*wide) for n in names}
        for n, (ok, t, c, f) in got.items():
            if n in flat and len(ok): y = bright_(c); c[:] = c[y <= np.quantile(y, .2)].mean(0)
            elif (t > .5).any():                                        # its usual colour here, and how far from it a pixel still counts
                near = np.flatnonzero((t > .5) & (past[n] < .16)); near = near if len(near) > 200 else np.flatnonzero(t > .5); l = np.log(c+.02); u = np.median(l[near], 0); far = np.median(np.abs(l[near]-u), 0)+.12; fits = ease(2.2-np.linalg.norm((l-u)/far, axis=1)/(1.8 if whole else 2.6)); t *= fits*ease(1.6-past[n]/.30) if n != lead else 1 if whole else np.maximum(ease(1.5-past[n]/.05), fits*ease(1.6-past[n]/.32)*(fair is not None))
            if light is not None and not -11.9 < parts[n][3] < -10.9:
                for a in range(0, len(ok), 200000): j = slice(a, a+200000); c[j] /= np.clip(bright(light(see(n, ok[j]), np.tile([0, 0, 1.], (len(ok[j]), 1))))/max(usual, 1e-3), .45, 1.7)[:, None].astype("f4")
            if n == lead and not whole:
                see_ = t > .3; vague[ok[see_]] = np.minimum(vague[ok[see_]], past[n][see_])
                if before: _, d, _, cells = put[n]; near = (only < 1e8).reshape(H, W); near = gaussian_filter(near*1., 1.8) > .07; behind[ok[near.ravel()[cells]]] = True
            t = t**2; w = t*np.clip(f, .05, 1)**6; sum_[n][ok] += c*w[:, None]; held[n][ok] += w; sure[n][ok] = np.maximum(sure[n][ok], t) if whole else sure[n][ok]+t      # a place is seen best by the picture it faces
    out = {}
    for n, (p, _, own, _) in parts.items():
        t = np.minimum(sure[n]*1.15, 1); c = sum_[n]/np.maximum(held[n], 1e-9)[:, None]; k = np.flatnonzero(t > .6)
        if len(k) < 50: continue
        if n == lead or whole and not -11.9 < parts[n][3] < -10.9:       # the side no picture shows borrows from its twin
            need = np.flatnonzero(t < .6); need = need if whole else need[np.linalg.norm(rest[n][need]-mid, axis=1) < wide]; gap, i = cKDTree(p[k]*MIRROR).query(p[need], workers=-1); b = ease(1.5-gap/(1. if whole else .012*wide))*ease(1-t[need]/.6); c[need] = c[need]*(1-b[:, None])+c[k[i]]*b[:, None]; t[need] = np.maximum(t[need], b)
        if n == lead and not whole:                                      # behind glasses, and past the last named place, a picture tells little: there skin is as it is beside it
            open_ = np.flatnonzero((t > .6) & (vague < .02) & ~behind); need = np.flatnonzero(((behind & (t < .9)) | (vague > .02)) & (np.linalg.norm(rest[n]-mid, axis=1) < wide))
            if len(open_) > 500 and len(need): open_ = open_[np.random.default_rng(0).permutation(len(open_))[:60000]]; gap, i = cKDTree(rest[n][open_]).query(rest[n][need], k=48, workers=-1); g = np.exp(-.5*((gap-gap[:, :1])/(.035*wide))**2); g /= g.sum(1, keepdims=True); by = np.einsum("nk,nkj->nj", g, c[open_][i]); b = ease(1.5-gap[:, 0]/(.16*wide))*np.where(behind[need], 1-ease((t[need]-.5)/.4), ease((vague[need]-.02)/.06)); c[need] = c[need]*(1-b[:, None])+by*b[:, None]; t[need] = np.maximum(t[need], b)
        y = bright_(own); usual_ = np.median(c[k], 0)
        if -11.9 < parts[n][3] < -10.9: c = c*np.clip(y/max(np.median(y), 1e-3), .4, 2.2)[:, None].astype("f4")      # a strand is finer than any picture: it keeps its own streak
        if whole: zs = np.linspace(p[:, 2].min(), p[:, 2].max(), 16); g = np.exp(-.5*((p[k, 2][:, None]-zs)/4)**2)+1e-6; few = .02*len(k); usual_ = (g.T @ c[k]+few*usual_)/(g.sum(0)[:, None]+few); usual_ = np.stack([np.interp(p[:, 2], zs, usual_[:, j]) for j in range(3)], 1)
        base = own if n in known else np.clip(y/max(np.median(y[k]), 1e-3), .3, 2.2)[:, None]*usual_; out[n] = np.clip(base*(1-t[:, None])+c*t[:, None], .002, .95).astype("f4")
    return out


# ---- pose --------------------------------------------------------------------------------------
JOINTS = {"neck": "neck", **{f"{s} {n}": f"{s}_{j}" for s in ("left", "right") for n, j in (("shoulder", "arm"), ("elbow", "arm.1"), ("wrist", "arm.2"), ("knuckles", "arm.3"), ("hip", "leg"), ("knee", "leg.1"), ("ankle", "leg.2"), ("toes", "leg.4"))}}


PARTS = ("legs", "hips", "trunk", "shoulders", "arms", "neck", "head")


class Build:
    """How a body is proportioned: seven sizes, 1 as it is, and the change they make to every point. Feet and hands keep
    their size, the figure keeps standing on the ground, and a longer leg lifts all that is above it."""
    def __init__(self, joints, sizes=None):
        """`joints` is {limb: its joints at rest in cm}."""
        g = lambda n, k: np.asarray(joints[n][k], float); self.joints = joints; self.k = np.array([(sizes or {}).get(n, 1.) for n in PARTS])
        self.ankle, self.hip, self.base, self.top = ((g("left_leg", 2)+g("right_leg", 2))/2)[2], ((g("left_leg", 0)+g("right_leg", 0))/2)[2], g("neck", 0)[2], g("head", 0)[2]; self.head = g("head", 0); self.wide = abs(g("left_leg", 0)[0]-g("right_leg", 0)[0])/2, abs(g("left_arm", 0)[0]-g("right_arm", 0)[0])/2; self.mid = (g("left_leg", 0)[0]+g("right_leg", 0)[0])/2
    def core(self, p, k):
        z = p[:, 2]; legs, hips, trunk, broad, _, neck, head = k; a, h, b, t = self.ankle, self.hip, self.base, self.top; up = np.clip(z-a, 0, h-a)*(legs-1)+np.clip(z-h, 0, b-h)*(trunk-1)+np.clip(z-b, 0, t-b)*(neck-1)
        x = p[:, 0]-self.mid; w = ease((z-h)/(b-h)); side = np.where(z < h, np.clip(x/self.wide[0], -1, 1)*self.wide[0]*(hips-1), x*((hips-1)*(1-w)+(broad-1)*w)*(1-ease((z-b)/(t-b)))); out = p.astype(float).copy(); out[:, 0] += side; out[:, 2] += up
        # The jaw hangs in front of the neck, below the skull's joint, and belongs to the head.
        lift = (h-a)*(legs-1)+(b-h)*(trunk-1)+(t-b)*(neck-1); m = ease((z-t+.95*np.maximum(self.head[1]-p[:, 1], 0)+2.5)/4)[:, None]; return out*(1-m)+(self.head+[0, 0, lift]+(p-self.head)*head)*m
    def arm(self, p, k, side):
        j = np.asarray(self.joints[side+"_arm"], float); a = self.core(j[:1], k)[0]-j[0]; u = j[2]-j[0]; long = np.linalg.norm(u); u = u/long; return p+a+(np.clip((p-j[0]) @ u, 0, long)*(k[4]-1))[:, None]*u
    def limb(self, name, p, k=None):
        k = self.k if k is None else k; return self.arm(p, k, name.split("_")[0]) if name[-4:] == "_arm" or any(f in name for f in ("thumb", "index", "middle", "ring", "little")) else self.core(p, k)
    def __call__(self, p, piece=None):
        """`piece` says which loose piece each point is of, for things worn on a belt or a sleeve: each goes whole with one or the other."""
        p = np.atleast_2d(np.asarray(p, float)); out = self.core(p, self.k)
        def off(line): a, b = line[:-1], line[1:]; e = b-a; u = np.clip(np.einsum("nkj,kj->nk", p[:, None]-a, e)/np.maximum((e*e).sum(1), 1e-9), 0, 1); return np.linalg.norm(p[:, None]-a-u[..., None]*e, axis=2).min(1)
        trunk = np.minimum(np.maximum(off(np.asarray(self.joints["body"], float))-7, 0), np.minimum(*(np.maximum(off(np.asarray(self.joints[s+"_leg"], float))-4, 0) for s in ("left", "right"))))
        for s in ("left", "right"): w = ease(.5+(trunk-np.maximum(off(np.asarray(self.joints[s+"_arm"], float))-3, 0))/5)*ease((self.top-p[:, 2])/6); w = w[:, None] if piece is None else np.round(np.bincount(piece, w)/np.maximum(np.bincount(piece), 1))[piece][:, None]; out = out*(1-w)+self.arm(p, self.k, s)*w
        return out


def built(bones, build, k):
    """The same skeleton with other proportions."""
    from copy import copy
    out = copy(bones); out.limbs = []
    for l in bones.limbs: q = copy(l); q.joints = build.limb(l.name, np.asarray(l.joints, float)*100, k)*.01; out.limbs.append(q)
    for n in ("_mover", "_grown"): out.__dict__.pop(n, None)
    return out


def stance(bones, marks, head=None, floor=True, tell=False, sizes=None, also=(), sides=()):
    """The pose and the proportions a picture shows, from the pixels of its joints. One law again: a joint is one place, and the bones keep their
    length. What a picture cannot tell, how far away each place is, comes from standing as easily as those places allow.
    `head` maps the names of places on the head to where they are at rest, in centimetres. `sizes` are proportions already known.
    `also` holds the marks of more pictures of the same stance, seen from elsewhere: what one of them cannot tell, another can.
    `sides` says for each picture how many degrees round to the right of the figure it was taken from, where that is known.
    Returns the pose, the proportions and, for each picture, its view and how far every place is off."""
    rest = {k: np.asarray(v)*100 for k, v in bones.places(*bones.standing(0, (), None, 0)).items()}; head = head or {}; names = [k for k in marks if k in JOINTS or k in head]; Q = np.array([marks[k] for k in names], float); limbs = [k for k in ("left_arm", "right_arm", "left_leg", "right_leg") if sum(JOINTS.get(n, "").startswith(k) for n in names) > 1]
    b = bones.start[bones.named["head"]]; at_head = np.array([head[k] for k in names if k in head]).reshape(-1, 3); isjoint = [k for k in names if k in JOINTS]; order = [names.index(k) for k in (*isjoint, *(k for k in names if k in head))]; Q = Q[order]; names = [names[i] for i in order]; mid = np.array([0, 0, rest["body"][2]]); tall = rest["head.2"][2]; far = 8*tall
    first, loose = [], []
    def var(v, sig): first.extend(v); loose.extend(np.broadcast_to(sig, len(v))); return slice(len(first)-len(v), len(first))
    S = {"move": var([0, 0, -1], [5, 5, 4]), "turn": var([0, 0, 0], [7, 6, 9]), "chest": var([0, 0, 0], [6, 5, 8]), "neck": var([0, 0, 0], [9, 8, 10]), "head": var([0, 0, 0], [14, 14, 18])}
    for k in limbs: arm = "arm" in k; e = 1 if k[0] == "l" else -1; w = rest[k+(".3" if arm else ".2")]; S[k] = var([w[0], w[1]-(14 if arm else 0), w[2]+12 if arm else 0], 45 if arm else 22), var([.35*e, .35, -1] if arm else [.1*e, -1, 0], .45 if arm else .25), var([0, -.6, -.6] if arm else [.12*e, -1, 0], .7 if arm else .35)
    make = Build({l.name: np.asarray(l.joints, float)*100 for l in bones.limbs}); S["build"] = var([np.log(sizes.get(k, 1.)) for k in PARTS], .002) if sizes else var(np.zeros(7), [.07, .10, .06, .09, .06, .05, .09]); first, loose = np.array(first, float), np.array(loose, float)
    def posed(x):
        g = lambda k: x[S[k]].tolist(); pose = {"body": {"move": g("move"), "turn": g("turn")}, "body.2": g("chest"), "neck": g("neck"), "head": g("head")}
        for k in limbs: a, bend, tip = (x[q].tolist() for q in S[k]); tip = tip if "arm" in k or not floor else [*tip[:2], 0.]; pose[k] = {"at": a, "elbow": bend, "fingers": tip} if "arm" in k else {"at": a, "knee": bend, "toes": tip}
        return pose
    def where(x, isjoint=isjoint, at_head=at_head):
        k = np.exp(x[S["build"]])
        if now.get("x") != x.tobytes(): own = built(bones, make, k); R, T = own.standing(0, (), posed(x), 0); p = own.places(R, T); now.update(x=x.tobytes(), stood=(R, T, p), over=((.55*p["body"]+.45*p["neck"]-.5*(p["left_leg.2"]+p["right_leg.2"]))*100)[:2])
        R, T, p = now["stood"]; return np.concatenate((np.array([p[JOINTS[k]] for k in isjoint]).reshape(-1, 3)*100, make.core(at_head, k) @ R[b].T+T[b]*100))
    now = {}                                                             # who stands has their weight over their feet: the only word there is on depth from head to toe
    size0 = np.log(np.ptp(Q[:, 1])/max(np.ptp(where(first)[:, 2]), 1)); n = len(first)
    def view(v): return View([*Rotation.from_euler("zx", [v[0], v[1]], degrees=True).as_rotvec(), size0+v[2], v[3], v[4]], far, mid)
    sides = [*sides, *[None]*(1+len(also)-len(sides))]; held = lambda v, side: [0. if side is None else ((v[0]-side+180) % 360-180)/2.5]
    trust = lambda names: np.array([.6 if k in head else 1.6 if "hip" in k or "shoulder" in k or k == "neck" else 1. for k in names]); soft = trust(names); feet = [S[k][0].start+2 for k in limbs if "leg" in k]; ground = np.zeros(len(feet))
    def off(z): x, v = z[:n], z[n:]; w = view(v); e = (w(where(x))-Q)/np.exp(w.v[3])/soft[:, None]; return np.concatenate((np.arcsinh(e/3).ravel()*3, (x-first)/loose*.35, [v[1]/12, v[2]/.3], held(v, sides[0]), (x[feet]-ground)/1.5 if floor else [], now["over"]/4 if floor and len(feet) == 2 else []))
    scale = np.r_[loose, 20, 8, .1, 60, 60]; order = [*isjoint, *(k for k in names if k in head)]; lone = [n in ("neck",) or "shoulder" in n or "hip" in n or n in head for n in order]
    # The trunk and the head first, from three sides. Then each limb along its line of sight. Then all of it.
    free = np.r_[[i for k in ("move", "turn", "chest", "neck", "head", "build") for i in range(S[k].start, S[k].stop)], n:n+5].astype(int); best = None
    pick = np.r_[np.repeat(lone, 2), np.zeros(n, bool), np.ones(3, bool), np.zeros(len(feet)+2*(len(feet) == 2) if floor else 0, bool)]; pick[2*len(order)+free[free < n]] = True
    for yaw in (0, 35, -35) if sides[0] is None else (sides[0],):
        z = np.r_[first, yaw, 0, 0, 0, 0]; z[n+3:] = (Q-view(z[n:])(where(first)))[lone].mean(0)
        def some(u): q = z.copy(); q[free] = u; return off(q)[pick]
        r = least_squares(some, z[free], x_scale=scale[free], max_nfev=9)
        if best is None or r.cost < best[0]: q = z.copy(); q[free] = r.x; best = r.cost, q
        if tell: print("yaw", yaw, "->", r.x[-5:].round(2), "cost", round(r.cost, 2))
    z = best[1]; w = view(z[n:]); body = where(z[:n])
    for k in limbs:
        at, bend, _ = S[k]; e = 1 if k[0] == "l" else -1; tips = [k+".3", k+".2"] if "arm" in k else [k+".2"]; own = [i for i, m in enumerate(isjoint) if JOINTS[m].startswith(k)]; i = next((i for t in tips for i in own if JOINTS[isjoint[i]] == t), None)
        if i is None: continue
        a, d = w.line(Q[i:i+1]); a, d = np.ravel(a), np.ravel(d); d = d/np.linalg.norm(d); a = a-[0, 0, 0 if "arm" in k else rest[k+".2"][2]]; rows = np.r_[np.array([[2*j, 2*j+1] for j in own]).ravel(), 2*len(order)+np.r_[at.start:at.stop, bend.start:bend.stop]]; top = where(z[:n])[own[0]] if JOINTS[isjoint[own[0]]] == k else a+d*((-a) @ d); near = (top-a) @ d; tries = []
        for far_ in (np.linspace(-52, 30, 12) if "arm" in k else np.linspace(-32, 32, 11)):
            for way in ([[.35*e, .35, -1], [.9*e, .2, -.5], [.2*e, .9, -.5], [.5*e, -.3, -1]] if "arm" in k else [[.1*e, -1, 0], [.6*e, -1, 0], [-.3*e, -1, 0]]): q = z.copy(); q[at], q[bend] = a+d*(near+far_), way; tries.append(((off(q)[rows]**2).sum()+(max(0, far_)/9 if "arm" in k else q[at][2]/3)**2, len(tries), q))
        z = min(tries)[2]
        if tell: print(k, "cost", round(min(tries)[0], 1), z[at].round(0))
    r = least_squares(off, z, x_scale=scale, max_nfev=30 if not also else 12); x, views, seen = r.x[:n], [r.x[n:]], [(isjoint, at_head, Q, soft)]
    for m, side in zip(also, sides[1:]):                                                       # the same stance from elsewhere: first where from, then all of it together
        js, hs = [k for k in m if k in JOINTS], [k for k in m if k in head]; q = np.array([m[k] for k in (*js, *hs)], float); at = np.array([head[k] for k in hs]).reshape(-1, 3); to = trust([*js, *hs]); p = where(x, js, at); tries = []
        for yaw in range(-180, 180, 30) if side is None else (side,):
            v = np.r_[float(yaw), 0, 0, 0, 0]; v[2] = np.log(max(np.ptp(q[:, 1]), 1)/max(np.ptp(view(v)(p)[:, 1]), 1)); v[3:] = (q-view(v)(p)).mean(0)
            t = least_squares(lambda v: np.concatenate(((np.arcsinh((view(v)(p)-q)/np.exp(view(v).v[3])/to[:, None]/3)*3).ravel(), [v[1]/12, v[2]/.3], held(v, side))), v, x_scale=[20, 8, .1, 60, 60], max_nfev=12); tries.append((t.cost, yaw, t.x))
        views.append(min(tries)[2]); seen.append((js, at, q, to))
        if tell: print("seen from", views[-1].round(2), "cost", round(min(tries)[0], 1))
    if also:
        def every(z):
            x, out = z[:n], []
            for (js, at, q, to), v, side in zip(seen, z[n:].reshape(-1, 5), sides): w = view(v); out += [np.arcsinh((w(where(x, js, at))-q)/np.exp(w.v[3])/to[:, None]/3).ravel()*3, [v[1]/12, v[2]/.3], held(v, side)]
            return np.concatenate((*out, (x-first)/loose*.35, (x[feet]-ground)/1.5 if floor else [], now["over"]/4 if floor and len(feet) == 2 else []))
        r = least_squares(every, np.r_[x, np.ravel(views)], x_scale=np.r_[loose, np.tile([20, 8, .1, 60, 60], len(views))], max_nfev=25); x, views = r.x[:n], r.x[n:].reshape(-1, 5)
    clean = lambda q: {k: clean(v) for k, v in q.items()} if isinstance(q, dict) else [round(float(v), 2) for v in q]; found = []
    for m, (js, at, q, _), v in zip((marks, *also), seen, views): w = view(v); found.append((w, dict(zip([*js, *(k for k in m if k in head)], np.linalg.norm((w(where(x, js, at))-q)/np.exp(w.v[3]), axis=1).round(2).tolist()))))
    return clean(posed(x)), {n: round(float(v), 3) for n, v in zip(PARTS, np.exp(x[S["build"]]))}, found


GIRTHS = {"neck": 3, "shoulders": 3, "body": 7, "leg": 5, "arm": 5, "thigh": 5, "chest": 7, "back": 7, "shin": 5, "calf": 5}      # how many places along each a girth is given, from its root to its tip. `thigh` is the inner side of a leg, `shin` its front and `calf` its back. `chest` and `back` are the front and the back of the trunk. `shoulders` is how far they slope, from the neck to the arm, more than 1 for lower
SIDES = {"thigh": "leg", "shin": "leg", "calf": "leg", "chest": "body", "back": "body"}                  # as full as the outer side unless something says otherwise


class Girth:
    """How full a body is around its own bones: one number at each of a few places along trunk, legs and arms, 1 as it is.
    Flesh goes with the bone it hangs on, so a thinner thigh leaves the hand beside it alone."""
    def __init__(self, limbs, start):
        """`limbs` are [(name, joints at rest in cm)] in the order of the skeleton and `start` the first bone of each."""
        self.own, self.first, self.count = {}, {}, 0; self.bones = {n: np.arange(start[i], start[i]+max(1, len(j)-1)) for i, (n, j) in enumerate(limbs)}
        for n, k in GIRTHS.items(): self.first[n] = self.count; self.count += k
        self.mid = float(next((np.asarray(j)[0][0] for n, j in limbs if n == "body"), 0)); self.slope = None; named = {n: np.asarray(j, float) for n, j in limbs}
        if {"body", "neck", "left_arm", "right_arm"} <= set(named): self.bones["shoulders"] = np.r_[self.bones["body"][-1], self.bones["neck"], self.bones["left_arm"][0], self.bones["right_arm"][0]]; self.slope = abs(float(named["left_arm"][0][0])-self.mid), float(named["left_arm"][0][2])
        for i, (n, j) in enumerate(limbs):
            kind = n if n in ("body", "neck") else n.split("_")[-1] if n in ("left_leg", "right_leg", "left_arm", "right_arm") else None
            if not kind: continue
            j = np.asarray(j, float); segments = len(j)-1 if kind in ("body", "neck") else 2
            for b in range(segments): self.own[int(start[i])+b] = (kind, j[b], j[b+1], b/segments, 1/segments)
    def rows(self, p, bind):
        """How far each number moves each point, (points, numbers, 3)."""
        out = np.zeros((len(p), self.count, 3), "f4"); w = bind["weight"]/65535.
        for b, (kind, a, c, at, part) in self.own.items():
            much = (w*(bind["bone"] == b)).sum(1); hit = np.flatnonzero(much > 1e-3)
            if not len(hit): continue
            e = c-a; u = np.clip((p[hit]-a) @ e/(e @ e), 0, 1); r = p[hit]-a-u[:, None]*e; r -= (r @ e/(e @ e))[:, None]*e*(1 if kind != "body" else 1); s = (at+u*part)*(GIRTHS[kind]-1); k = np.minimum(s.astype(int), GIRTHS[kind]-2); f = s-k; v = much[hit][:, None]*r
            sides = [(kind, 1.)]; way = r/np.maximum(np.linalg.norm(r, axis=1), 1e-6)[:, None]; ahead, behind = (ease((k*way[:, 1]-.25)/.7) for k in (-1, 1))
            if kind == "leg": inner = ease((-way[:, 0]*np.sign(a[0]-self.mid)-.15)/.75)*(1-ahead-behind); sides = [("leg", 1-inner-ahead-behind), ("thigh", inner), ("shin", ahead), ("calf", behind)]
            if kind == "body": sides = [("body", 1-ahead-behind), ("chest", ahead), ("back", behind)]
            for n, much in sides: x = v*np.reshape(much, (-1, 1)); out[hit, self.first[n]+k] += (1-f)[:, None]*x; out[hit, self.first[n]+k+1] += f[:, None]*x      # every point comes once
        if self.slope:                                                   # shoulders go down with what lies on them, the neck and the arms below stay
            wide, high = self.slope; much = (w*np.isin(bind["bone"], self.bones["shoulders"])).sum(1); x = np.abs(p[:, 0]-self.mid)/wide; low = much*ease((x-.27)/.27)*ease((p[:, 2]-high+.75*wide)/(.6*wide)); s = np.clip((x-.4)/.7, 0, 1)*(GIRTHS["shoulders"]-1)
            for k in range(GIRTHS["shoulders"]): out[:, self.first["shoulders"]+k, 2] -= .5*wide*low*np.clip(1-np.abs(s-k), 0, 1)
        return out
    def spread(self, sizes): g = sizes or {}; return np.concatenate([np.asarray(g.get(n, g.get(SIDES.get(n), np.ones(k)) if n != "thigh" else np.ones(k)), float) for n, k in GIRTHS.items()])-1
    def named(self, g): return {n: [round(float(v)+1, 3) for v in g[self.first[n]:self.first[n]+k]] for n, k in GIRTHS.items()}
    def __call__(self, p, bind, sizes):
        p = np.asarray(p); g = self.spread(sizes); out = p.copy()
        def some(i): out[i:i+50000] += np.einsum("nkj,k->nj", self.rows(p[i:i+50000].astype(float), bind[i:i+50000]), g).astype(p.dtype)
        shared(some, range(0, len(p), 50000)); return out


def flesh(points, normals, bind, girth, shots, tall, rounds=8, tell=False):
    """How full each limb has to be for the outlines of a figure to lie where pictures have them. `points` are at rest. Every
    shot is (posed, facing, view, lines): where the pose of that picture takes points, the turn of each, and [(limb, pixels)], as
    two legs side by side have edges that look alike. Several shots share one body."""
    main_ = bind["bone"][np.arange(len(bind)), bind["weight"].argmax(1)]; A = girth.rows(points, bind); g = np.zeros(girth.count); signs = {}; at = lambda n: np.arange(girth.first[n], girth.first[n]+GIRTHS[n]); seen = []
    for posed, facing, view, lines in shots:
        N = np.einsum("nij,nj->ni", facing, normals); N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9); k = np.exp(view.v[3]); seen.append((posed, facing, view, k, N, [(np.flatnonzero(np.isin(main_, girth.bones[n])), even(l, .012*tall*k)) for n, l in lines]))
    calm = []
    for n, c in GIRTHS.items():                                          # near what it was, or near the outer side, and even along a limb
        D = np.zeros((c, len(g))); D[np.arange(c), at(n)] = 1; follows = n in SIDES and n != "thigh"
        if follows: D[np.arange(c), at(SIDES[n])] = -1
        calm.append(D/(.10 if follows else {"thigh": .30, "arm": .20, "neck": .30, "shoulders": .30}.get(n, .10))); D = np.zeros((c-1, len(g))); D[np.arange(c-1), at(n)[:-1]], D[np.arange(c-1), at(n)[1:]] = -1, 1; calm.append(D/{"thigh": .20, "arm": .12, "neck": .15, "shoulders": .15}.get(n, .08))
    calm = np.vstack(calm)
    for turn in range(rounds):
        J, r, off = [calm], [-calm @ g], []; grown = points+np.einsum("nkj,k->nj", A, g)
        for s, (posed, facing, view, k, N, lines) in enumerate(seen):
            W = posed(grown); off.append([])
            for j, (own, line) in enumerate(lines):
                hit, px, way, signs[s, j] = edge_of(view, (N[own], W[own]), line, (.32, .26, .2)[turn]*tall if turn < 3 else .13*tall, signs.get((s, j), 0) if turn > 2 else 0); hit = own[hit]      # loose cloth may begin far from it
                missed = np.full(len(line)-len(hit), .13*tall*2.5/22)      # what the figure does not reach counts as far off
                if not len(hit): off[-1].append(missed); continue
                a, _ = view.slope(W[hit]); err = ((view(W[hit])-px)*way).sum(1); sig = .5*k*np.sqrt(1+(err/(2.5*k))**2); J.append(np.einsum("nd,ndi,nij,nkj->nk", way, a, facing[hit], A[hit])/sig[:, None]); r.append(-err/sig); off[-1].append(np.r_[np.abs(err)/k, missed])
        M = np.vstack(J); g = np.clip(g+.8*np.linalg.lstsq(M, np.concatenate(r), rcond=None)[0], -.35, .7)
        if tell: print("round", turn, "outline off by cm", [[round(float(o.mean()), 2) for o in q] for q in off])
    return girth.named(g), off
