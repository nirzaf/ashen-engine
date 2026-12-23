"""Shape a sculpt after a picture.

Name points and curves on a sculpt and say where the picture shows them. This finds
how the head, or any other thing, was turned in front of the lens, and the smoothest
change of shape that brings every one of them home. A thing with two like halves is
seen from two sides at once, and that is what gives one flat picture its depth."""
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

MIRROR = np.array([-1., 1, 1])


class Lens:
    """The camera of `s.camera(eye, target, fov)` for a picture of `size` pixels."""

    def __init__(self, eye, target, fov, size):
        self.eye, self.size = np.array(eye, float), np.array(size, float)
        z = self.eye-np.array(target, float); z /= np.linalg.norm(z)
        x = np.cross([0, 0, 1.], z); x /= np.linalg.norm(x)
        self.axes = np.stack((x, np.cross(z, x), z))
        self.focal = self.size[1]/2/np.tan(np.radians(fov)/2)

    def project(self, p):
        q = (np.asarray(p, float)-self.eye) @ self.axes.T
        return np.stack((self.size[0]/2-self.focal*q[..., 0]/q[..., 2], self.size[1]/2+self.focal*q[..., 1]/q[..., 2]), -1)

    def slope(self, p):
        """How the pixel of each point moves with the point."""
        q = (np.asarray(p, float)-self.eye) @ self.axes.T
        x, y, z = q[..., 0], q[..., 1], q[..., 2]; o = 0*x; f = self.focal
        return np.stack((np.stack((-f/z, o, f*x/z**2), -1), np.stack((o, f/z, -f*y/z**2), -1)), -2) @ self.axes

    def ray(self, px):
        px = np.asarray(px, float)
        d = np.stack(((px[..., 0]-self.size[0]/2)/self.focal, (self.size[1]/2-px[..., 1])/self.focal, -np.ones(px.shape[:-1])), -1) @ self.axes
        return d/np.linalg.norm(d, axis=-1, keepdims=True)


class Place:
    """A turn, a size and a position. `flip` is a fixed 3x3 applied first."""

    def __init__(self, turn=(0, 0, 0), size=1., at=(0, 0, 0), flip=np.eye(3)):
        self.turn, self.size, self.at, self.flip = np.array(turn, float), float(size), np.array(at, float), np.array(flip, float)

    @property
    def matrix(self):
        return self.size*Rotation.from_rotvec(self.turn).as_matrix() @ self.flip

    def __call__(self, p):
        return np.asarray(p, float) @ self.matrix.T+self.at

    def back(self, p):
        return (np.asarray(p, float)-self.at) @ np.linalg.inv(self.matrix).T

    def moved(self, v):
        return Place((Rotation.from_rotvec(v[:3])*Rotation.from_rotvec(self.turn)).as_rotvec(), self.size*np.exp(v[6]), self.at+v[3:6], self.flip)


class Warp:
    """A smooth change of shape. Its left and right halves follow each other, and a
    small part of it, `lean`, may differ between them. `twin=False` is for a thing without halves."""

    def __init__(self, centres, width, twin=True):
        self.centres, self.width, self.twin = np.asarray(centres, float), np.broadcast_to(np.asarray(width, float), len(centres)).copy(), twin
        self.weights = np.zeros(((2 if twin else 1)*len(self.centres), 3))

    def basis(self, p):
        p = np.asarray(p, float)
        near = lambda c: np.exp(-((p[:, None]-c[None])**2).sum(-1)/self.width**2)
        a, b = near(self.centres), near(self.centres*MIRROR)
        return a, b

    def rows(self, p):
        """Per axis, how each weight moves each point."""
        if not self.twin:
            p = np.asarray(p, float); return [np.exp(-((p**2).sum(1)[:, None]+(self.centres**2).sum(1)-2*p @ self.centres.T)/self.width**2)]*3
        a, b = self.basis(p)
        return [np.hstack((a-b, a+b)), np.hstack((a+b, a-b)), np.hstack((a+b, a-b))]

    def plain(self):
        """The same change as one list of centres and weights."""
        if not self.twin:
            return self.centres, self.width, self.weights
        m = len(self.centres); u, v = self.weights[:m], self.weights[m:]; s = np.array([-1., 1, 1])
        return np.vstack((self.centres, self.centres*MIRROR)), np.r_[self.width, self.width], np.vstack((u+v, (u-v)*s))

    def moved(self, p, n=None, chunk=30000):
        """Points after the change, and their normals when given."""
        from concurrent.futures import ThreadPoolExecutor
        c, w, k = self.plain(); c32, k2 = (c/w[:, None]).astype("f4"), 1/w**2
        heavy = k.astype("f4"), (k[:, :, None]*(c*k2[:, None])[:, None]).reshape(-1, 9).astype("f4"), (k*k2[:, None]).astype("f4")
        even = np.ptp(w) == 0

        def one(j):
            q = np.asarray(p[j], "f4")
            if even:
                r = q/np.float32(w[0]); d = (r*r).sum(1)[:, None]+(c32*c32).sum(1)-2*r @ c32.T
            else:
                d = ((q[:, None]-c.astype("f4"))**2).sum(-1)*k2.astype("f4")
            f = np.exp(-np.maximum(d, 0)); out = p[j]+f @ heavy[0]
            if n is None:
                return out, None
            J = np.eye(3, dtype="f4")+2*((f @ heavy[1]).reshape(-1, 3, 3)-(f @ heavy[2])[:, :, None]*q[:, None])
            m = np.stack([np.cross(J[:, :, (i+1) % 3], J[:, :, (i+2) % 3]) for i in range(3)], -1); t = np.einsum("nij,nj->ni", m, n[j])     # cofactors carry normals
            return out, t/np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-12)
        with ThreadPoolExecutor() as pool:
            done = list(pool.map(one, np.array_split(np.arange(len(p)), len(p)//chunk+1)))
        return np.concatenate([d[0] for d in done]), None if n is None else np.concatenate([d[1] for d in done])

    def __call__(self, p):
        return self.moved(np.asarray(p, float))[0]

    def back(self, p):
        q = np.array(p, float)
        for _ in range(12):
            q = p-(self(q)-q)
        return q

    def turned(self, p, n):
        """Normals after the change."""
        return self.moved(np.asarray(p, float), np.asarray(n, float))[1]


def along(line, n):
    """Even samples of a polyline."""
    line = np.asarray(line, float)
    s = np.concatenate(([0], np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))))
    u = np.linspace(0, s[-1], n)
    return np.stack([np.interp(u, s, line[:, k]) for k in range(line.shape[1])], 1)


def smooth(line, n, closed=False, corner=50):
    """`n` even samples of a curve through traced points. Turns sharper than `corner` degrees stay sharp."""
    from scipy.interpolate import CubicSpline
    p = np.asarray(line, float); m = len(p); d = np.diff(np.vstack((p, p[:1])) if closed else p, axis=0); d /= np.linalg.norm(d, axis=1, keepdims=True)
    bend = np.degrees(np.arccos(np.clip((d*np.roll(d, 1, 0)).sum(1), -1, 1))) if closed else np.r_[180, np.degrees(np.arccos(np.clip((d[1:]*d[:-1]).sum(1), -1, 1))), 180]
    sharp = np.flatnonzero(bend > corner)
    if closed:
        if len(sharp) == 0:
            q = np.vstack((p, p[:1])); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1)**.7)]
            return along(CubicSpline(s, q, bc_type="periodic")(np.linspace(0, s[-1], 40*m)), n+1)[:-1]
        p = np.roll(p, -sharp[0], 0); p = np.vstack((p, p[:1])); sharp = np.r_[sharp-sharp[0], m]
    out = []
    for a, b in zip(sharp[:-1], sharp[1:]):
        q = p[a:b+1]; s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1)**.7)]
        f = CubicSpline(s, q, bc_type="natural") if len(q) > 2 else (lambda u, q=q, e=s[-1]: q[0]+(q[1]-q[0])*np.asarray(u)[:, None]/e)
        out.append(f(np.linspace(0, s[-1], 40*(b-a)))[(1 if out else 0):])
    return along(np.concatenate(out), n+1)[:-1] if closed else along(np.concatenate(out), n)


def land(lens, place, warp, far, px, near=0., steps=120):
    """Carry pixels onto a sculpt: where the ray through each one first meets it, in the sculpt's own
    frame and before the warp. `far(points)` is the distance to the sculpt. Start at depth `near`."""
    px = np.asarray(px, float); o = place.back(lens.eye); d = place.back(lens.eye+lens.ray(px))-o; d /= np.linalg.norm(d, axis=1, keepdims=True)
    k = np.full(len(px), float(near)); q = o+d*k[:, None]
    for _ in range(steps):
        q = warp.back(o+d*k[:, None]) if warp else o+d*k[:, None]
        k += far(q)*.8
    return q


def pose(lens, place, marks, loose=.5, size=.06):
    """Turn a thing until its marks land on their pixels. `marks` is a list of
    (point, pixel, pixel of the mirrored point), either pixel may be None. The points
    themselves may give by about `loose`."""
    A = np.array([m[0] for m in marks], float)
    n = len(A); loose = np.broadcast_to(np.asarray(loose, float), (n, 3)) if np.ndim(loose) < 2 else np.asarray(loose, float)
    loose = loose*np.where((A[:, :1] == 0) & (np.arange(3) == 0), 1e-6, 1)            # the middle stays in the middle
    reach = np.linalg.norm(place(A).mean(0)-lens.eye)

    def parts(v):
        q = place.moved(np.concatenate((v[:3], v[3:6]*reach, v[6:7])))
        return q, A+v[7:].reshape(-1, 3)*loose

    def error(v):
        q, P = parts(v); out = [v[7:], [v[6]/size, (v[3:6] @ lens.axes[2])*reach/(.02*reach)]]
        for k, side in ((1, np.ones(3)), (2, MIRROR)):
            use = [i for i, m in enumerate(marks) if m[k] is not None]
            if use:
                out.append(((lens.project(q(P[use]*side))-np.array([marks[i][k] for i in use], float))/.5).ravel())
        return np.concatenate(out)
    r = least_squares(error, np.zeros(7+3*n))
    q, P = parts(r.x)
    return q, P, error(r.x)


def fit(lens, place, warp, marks=(), curves=(), outlines=(), surface=None, rounds=8, stiff=.1, lean=3., turn=True, tell=False, pulls=None):
    """Move the warp, and the pose when `turn`, until everything lines up. `stiff` is how
    much stretch is easy, .1 being a tenth. The two halves may part `lean` times less easily.

    marks    (point, pixel, sigma)              a point and its pixel
    curves   (points, pixels, sigma)            two lines, matched where they are nearest
    outlines (pixels, sigma, which)             an edge in the picture, walked with the thing on its left,
                                                and which points of the surface may make it
    surface  (points, normals)                  the thing itself, needed for outlines
    pulls    a function of (place, warp) that returns points, their pixels, the way each one may
             be pulled, as unit pixel steps, and sigmas. It is asked again every round."""
    c = warp.centres; m = len(c); n2 = len(warp.weights)
    # Stretch costs, and so does moving far. A grid of points all through the reach of the warp feels both.
    wide = warp.width.mean(); both = np.vstack((c, c*MIRROR)); low, high = both.min(0)-1.6*wide, both.max(0)+1.6*wide
    felt = np.stack(np.meshgrid(*[np.arange(a, b, .65*wide) for a, b in zip(low, high)], indexing="ij"), -1).reshape(-1, 3)
    pull = lambda q, half: np.concatenate([np.exp(-((q[:, None]-half[None])**2).sum(-1)/warp.width**2)*(-2*(q[:, None, j]-half[None, :, j])/warp.width**2) for j in range(3)])
    dim = np.sqrt(200/(6*m))/stiff; still = dim/(2*wide)
    if warp.twin:
        A0, B0 = pull(felt, c), pull(felt, c*MIRROR); a, b = warp.basis(felt)
        calm = [np.linalg.qr(np.vstack((np.hstack(((A0+g*B0)*dim, (A0-g*B0)*dim*lean)), np.hstack(((a+g*b), (a-g*b)*lean))*still, 1e-3*np.eye(n2))), mode="r") for g in (-1, 1, 1)]
    else:                                                              # only the grid that the warp can reach
        near = np.concatenate([(((q[:, None]-c[None])**2).sum(-1) < (1.6*wide)**2).any(1) for q in np.array_split(felt, len(felt)//4000+1)]); felt = felt[near]
        calm = [np.linalg.qr(np.vstack((pull(felt, c)*dim, warp.rows(felt)[0]*still, 1e-3*np.eye(n2))), mode="r")]*3
    marks = [(np.array(p, float), np.array(q, float), s) for p, q, s in marks]
    curves = [(along(p, 60), along(q, 24), s) for p, q, s in curves]
    edges = []
    for o, s, which in outlines:
        o = along(o, 40); t = np.gradient(o, axis=0); t /= np.linalg.norm(t, axis=1, keepdims=True)
        edges.append((o, np.stack((-t[:, 1], t[:, 0]), 1), s, which))
    for turn_no in range(rounds):
        base, pix, dirs, sig, kind = [], [], [], [], []
        for p, q, s in marks:
            for d in np.eye(2):
                base.append(p); pix.append(q); dirs.append(d); sig.append(s); kind.append(0)
        for p, q, s in curves:
            at = lens.project(place(warp(p))); tan = np.gradient(at, axis=0); tan /= np.maximum(np.linalg.norm(tan, axis=1, keepdims=True), 1e-9)
            for a in q:
                k = np.linalg.norm(at-a, axis=1).argmin()
                if 0 < k < len(p)-1:
                    base.append(p[k]); pix.append(a); dirs.append(np.array([-tan[k, 1], tan[k, 0]])); sig.append(s); kind.append(1)
        if edges:
            P, N = surface; W = place(warp(P)); M = np.linalg.inv(place.matrix); wn = warp.turned(P, N) @ M; wn /= np.linalg.norm(wn, axis=1, keepdims=True)
            eye = lens.eye-W; eye /= np.linalg.norm(eye, axis=1, keepdims=True)
            side = np.abs((wn*eye).sum(1)) < .12
        for o, on, s, which in edges:
            rim = np.flatnonzero(side & which); at = lens.project(W[rim])
            way = np.einsum("nij,nj->ni", lens.slope(W[rim]), wn[rim]); way /= np.maximum(np.linalg.norm(way, axis=1, keepdims=True), 1e-9)
            for a, nrm in zip(o, on):
                d = at-a; far = np.linalg.norm(d, axis=1)+30*(way @ nrm < .6)
                k = far.argmin()
                if far[k] < 22:
                    base.append(P[rim[k]]); pix.append(a); dirs.append(nrm); sig.append(s); kind.append(2)
        if pulls:
            for row in zip(*pulls(place, warp)):
                for l, v in zip((base, pix, dirs, sig), row): l.append(v)
                kind.append(3)
        base, pix, dirs, sig, kind = np.array(base), np.array(pix), np.array(dirs), np.array(sig, float), np.array(kind)
        now = warp(base); W = place(now); J = np.einsum("ni,nij->nj", dirs, lens.slope(W))
        r = ((lens.project(W)-pix)*dirs).sum(1)
        if tell:
            print(turn_no, " ".join(f"{name} {np.sqrt((r[kind == k]**2).mean()):.2f}px" for k, name in enumerate(("marks", "curves", "outline", "pulls")) if (kind == k).any()))
        Q = J @ place.matrix; rows = warp.rows(base)
        A = [np.hstack([Q[:, k:k+1]*rows[k] for k in range(3)])]
        if turn:
            arm = W-place.at; A.append(np.hstack((np.cross(arm, J), J, (J*arm).sum(1, keepdims=True))))
        A = np.hstack(A)/sig[:, None]; b = -r/sig
        full = np.zeros((3*n2, A.shape[1])); start = np.zeros(3*n2)
        for k in range(3):
            full[n2*k:n2*(k+1), n2*k:n2*(k+1)] = calm[k]; start[n2*k:n2*(k+1)] = -calm[k] @ warp.weights[:, k]
        blocks, sides = [A, full], [b, start]
        if turn:
            hold = np.zeros((7, A.shape[1])); reach = np.linalg.norm(place.at-lens.eye)
            hold[:3, -7:-4] = np.eye(3)/.05; hold[3:6, -4:-1] = np.eye(3)/(.01*reach); hold[6, -1] = 1/.02
            blocks.append(hold); sides.append(np.zeros(7))
        M, y = np.vstack(blocks), np.concatenate(sides)
        try:
            from scipy.linalg import cho_factor, cho_solve
            x = cho_solve(cho_factor(M.T @ M), M.T @ y)
        except np.linalg.LinAlgError:
            x = np.linalg.lstsq(M, y, rcond=None)[0]
        warp.weights += x[:3*n2].reshape(3, n2).T
        if turn:
            place = place.moved(x[-7:])
    return place, warp


def seen(lens, meshes, place=lambda p: p, grow=1):
    """What the lens sees: which mesh, which vertex and how deep, per pixel. For dense meshes."""
    w, h = (int(v) for v in lens.size); deep = np.full(w*h, np.inf); who = np.full((w*h, 2), -1)
    for k, p in enumerate(meshes):
        q = place(p); px = np.floor(lens.project(q)).astype(int); d = np.linalg.norm(q-lens.eye, axis=1)
        for i in range(-(grow//2), grow-grow//2):
            for j in range(-(grow//2), grow-grow//2):
                x, y = px[:, 0]+i, px[:, 1]+j; ok = np.flatnonzero((x >= 0) & (x < w) & (y >= 0) & (y < h)); at = y[ok]*w+x[ok]
                order = ok[np.lexsort((d[ok], at))]; cell = y[order]*w+x[order]; first = np.r_[True, cell[1:] != cell[:-1]]
                order, cell = order[first], cell[first]; win = d[order] < deep[cell]-1e-9
                deep[cell[win]] = d[order[win]]; who[cell[win], 0] = k; who[cell[win], 1] = order[win]
    return who.reshape(h, w, 2), deep.reshape(h, w)


def edge(tone, at, out, reach=10., wide=2.5, prior=7.):
    """Where a picture has the outer edge of something, near pixels `at` and across them along `out`.
    `tone` is an image where the thing is brighter at its edge than what lies beyond. Returns how far
    to go along `out` for each pixel, and how clear the edge is there."""
    from scipy.ndimage import map_coordinates
    t = np.arange(-reach-wide, reach+wide+.01, .25); q = at[:, None]+out[:, None]*t[None, :, None]
    s = map_coordinates(tone, [q[..., 1]-.5, q[..., 0]-.5], order=1, mode="nearest"); c = np.hstack((np.zeros((len(s), 1)), np.cumsum(s, 1)))
    w = int(wide/.25); i = np.arange(w, len(t)-w); drop = (2*c[:, i]-c[:, i-w]-c[:, i+w])/w; score = drop*np.exp(-(t[i]/prior)**2)
    k = np.clip(score.argmax(1), 1, len(i)-2); r = np.arange(len(s)); a, b, d = score[r, k-1], score[r, k], score[r, k+1]
    return t[i[k]]+.25*np.clip(.5*(a-d)/np.minimum(a-2*b+d, -1e-9), -1, 1), drop[r, k]


def borders(lens, meshes, who, deep, only=None, gap=.012, reach=2.5):
    """Where one thing ends in front of another, or of nothing. Returns for each such pixel the mesh,
    the vertex that makes the edge, its place in the picture, and the way out."""
    from scipy.ndimage import gaussian_filter as blur
    from scipy.spatial import cKDTree
    out = []; far = np.where(np.isfinite(deep), deep, 1e3)
    for k in (range(len(meshes)) if only is None else only):
        own = who[..., 0] == k; end = np.zeros_like(own)
        for ax in (0, 1):
            for s in (-1, 1):
                end |= own & (np.roll(who[..., 0], s, ax) != k) & (np.roll(far, s, ax) > far+gap)
        Y, X = np.nonzero(end)
        if len(X) == 0: continue
        m = blur(own | (deep < far-gap), 1.8, output=float); g = -np.stack((np.gradient(m, axis=1)[Y, X], np.gradient(m, axis=0)[Y, X]), 1); g /= np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-9)
        px = lens.project(meshes[k]); d = np.linalg.norm(meshes[k]-lens.eye, axis=1); near = cKDTree(px)
        for x, y, n, i in zip(X, Y, g, near.query_ball_point(np.stack((X, Y), 1)+.5, reach, workers=-1)):
            i = np.array(i); i = i[d[i] < far[y, x]+gap] if len(i) else i
            if len(i):
                j = i[((px[i]-(x+.5, y+.5)) @ n-.35*np.abs((px[i]-(x+.5, y+.5)) @ [-n[1], n[0]])).argmax()]; out.append((k, j, *px[j], *n))
    out = np.array(out); return out[:, 0].astype(int), out[:, 1].astype(int), out[:, 2:4], out[:, 4:6]


def agree(at, out, step, clear, reach=9., least=.03, close=1.6):
    """Keep only the steps their neighbours along the edge would also take. Returns a trust per step."""
    from scipy.spatial import cKDTree
    t = cKDTree(at); trust = np.zeros(len(at))
    for i, near in enumerate(t.query_ball_point(at, reach, workers=-1)):
        near = np.array(near); near = near[(out[near] @ out[i] > .8) & (clear[near] > least)]
        if clear[i] > least and len(near) > 4:
            trust[i] = np.clip(1.5-abs(step[i]-np.median(step[near]))/close, 0, 1)
    return trust


def strokes(tone, soft=.8, least=.012, run=5):
    """The bright lines drawn in a picture: points on their middle, the way they run and how much
    each stands out. Specks, and lines shorter than about `run` pixels, are left out."""
    from scipy.ndimage import gaussian_filter as blur
    from scipy.spatial import cKDTree
    f = lambda o: blur(tone, soft, order=o)
    gy, gx, yy, xy, xx = f((1, 0)), f((0, 1)), f((2, 0)), f((1, 1)), f((0, 2))
    a = .5*np.arctan2(2*xy, xx-yy); c, s = np.cos(a), np.sin(a); l1 = xx*c*c+2*xy*c*s+yy*s*s; l2 = xx*s*s-2*xy*c*s+yy*c*c
    pick = l1 < l2; nx, ny, l = np.where(pick, c, -s), np.where(pick, s, c), np.minimum(l1, l2)
    t = -(gx*nx+gy*ny)/np.where(l < 0, l, -1e-9); rise = -l*soft**2; ok = (np.abs(t*nx) < .55) & (np.abs(t*ny) < .55) & (rise > least) & (l < 0) & (np.maximum(l1, l2) > .5*l)
    Y, X = np.nonzero(ok); at = np.stack((X+.5+(t*nx)[ok], Y+.5+(t*ny)[ok]), 1); way = np.stack((-ny[ok], nx[ok]), 1); far, i = cKDTree(at).query(at, 24, distance_upper_bound=run)
    i = np.minimum(i, len(at)-1); d = at[i]-at[:, None]; along = np.where(np.isfinite(far) & (np.abs((way[i]*way[:, None]).sum(-1)) > .8), (d*way[:, None]).sum(-1), 0); off = np.abs((d*way[:, None, ::-1]*[1, -1]).sum(-1)) < 1.5
    spot = (np.maximum(l1, l2) < .5*l) & (rise > 2*least) & (l < 0); far = cKDTree(np.argwhere(spot)[:, ::-1]+.5).query(at)[0] if spot.any() else np.full(len(at), 9.)
    keep = (far > 2.5) & (np.where(off, along, 0).max(1)-np.where(off, along, 0).min(1) > run*.8)
    return at[keep], way[keep], rise[ok][keep]


RIM = (1.5, 4., 12.)


def _lit(n, v, where=None):
    """The light a patch can hold: smooth in the way it faces and in where it sits, sharper towards its edge."""
    x, y, z = n.T; nv = np.clip(np.abs((n*v).sum(1)), 0, 1)
    out = [np.ones(len(n)), x, y, z, x*y, y*z, x*z, x*x-y*y, 3*z*z-1]
    for k in RIM:
        e = (1-nv)**k; out += [e, e*x, e*z]
    if where is not None:
        a, b = where.T; out += [a, b, a*a, a*b, b*b, a*x, b*x, a*z, b*z]
    return np.stack(out, 1)


class Light:
    """How a picture lights one kind of surface. Learned from unit normals `n`, ways to the
    eye `v`, the linear `colour` the picture shows there and `where`, two numbers of about
    -1 to 1 that say where on the thing it is. `off` tells how far away it typically lands."""

    def __init__(self, n, v, colour, where=None, soft=.1, rounds=6):
        A, w = _lit(n, v, where), np.ones(len(n)); self.placed = where is not None
        hold = np.diag(np.r_[.1, np.full(8, 1.), np.full(3*len(RIM), .6), np.full(A.shape[1]-9-3*len(RIM), .8)])*np.sqrt(soft*len(n))*.1
        for _ in range(rounds):                                        # let go of pixels that belong to something else
            c = np.linalg.lstsq(np.vstack((A*w[:, None], hold)), np.vstack((colour*w[:, None], np.zeros((A.shape[1], 3)))), rcond=None)[0]
            off = np.abs(A @ c-colour).max(1); w = 1/np.maximum(1, off/max(1.5*np.median(off), 1e-4))
        self.weights, self.off = c, np.median(off)

    def __call__(self, n, v, where=None):
        return np.maximum(_lit(n, v, np.clip(where, -1.2, 1.2) if self.placed else None) @ self.weights, 0)

    def metal(self, name):
        """The same as shader code, `float3 name(float3 n, float3 v, float2 w)`."""
        f = lambda k: "float3("+",".join(f"{x:.5f}f" for x in self.weights[k])+")"
        lines = [f"inline float3 {name}(float3 n, float3 v, float2 w) {{", "    float x = n.x, y = n.y, z = n.z, nv = saturate(abs(dot(n,v))), e;",
                 "    float3 c = "+"+".join(f(k)+m for k, m in enumerate(("", "*x", "*y", "*z", "*(x*y)", "*(y*z)", "*(x*z)", "*(x*x-y*y)", "*(3.f*z*z-1.f)")))+";"]
        for j, k in enumerate(RIM):
            lines.append(f"    e = pow(1.f-nv,{k:.1f}f); c += e*({f(9+3*j)}+{f(10+3*j)}*x+{f(11+3*j)}*z);")
        if self.placed:
            b = 9+3*len(RIM); lines += ["    w = clamp(w,-1.2f,1.2f);", "    c += "+"+".join(f(b+k)+"*"+m for k, m in enumerate(("w.x", "w.y", "(w.x*w.x)", "(w.x*w.y)", "(w.y*w.y)", "(w.x*x)", "(w.y*x)", "(w.x*z)", "(w.y*z)")))+";"]
        return "\n".join(lines+["    return max(c,0.f);", "}", ""])


class Paint:
    """Colour that sits on a surface and moves with it, kept as points in space so it outlives the mesh."""

    def __init__(self, points=np.zeros((0, 3)), colour=np.zeros((0, 3)), reach=.004):
        from scipy.spatial import cKDTree
        self.points, self.colour, self.reach = np.asarray(points, float), np.asarray(colour, float), reach
        self.tree = cKDTree(self.points) if len(self.points) else None

    def __call__(self, p):
        """The colour at each point. It fades to nothing past `reach`."""
        if self.tree is None:
            return np.zeros((len(p), 3))
        d, i = self.tree.query(p, 4, workers=-1); w = 1/(d+self.reach*.02)**2; near = np.clip(2-d[:, 0]/self.reach, 0, 1)
        return (self.colour[i]*w[..., None]).sum(1)/w.sum(1, keepdims=True)*(near*near*(3-2*near))[:, None]


def leftover(lens, picture, drawn, points, normals, depth, belongs, soft=1.2, close=.01):
    """What a render still misses. `picture` and `drawn` are linear and the same size, `depth` is what the
    lens sees and `belongs` marks the pixels where both show this surface. Returns the change of colour each
    point needs and how much to trust it: not where it is hidden, nor where it turns away."""
    from scipy.ndimage import gaussian_filter as blur, map_coordinates
    m = belongs.astype(float); w = blur(m, soft); d = np.stack([blur((picture-drawn)[..., k]*m, soft)/np.maximum(w, .05) for k in range(3)], -1)
    px = lens.project(points)-.5; look = lambda f: map_coordinates(f, [px[:, 1], px[:, 0]], order=1, mode="constant")
    v = lens.eye-points; r = np.linalg.norm(v, axis=1); f = np.clip(((normals*v).sum(1)/r-.08)/.22, 0, 1)
    x, y = (np.clip(np.round(px[:, k]).astype(int), 0, n-1) for k, n in ((0, m.shape[1]), (1, m.shape[0])))
    return np.stack([look(d[..., k]) for k in range(3)], -1), f*np.clip(look(w)*2-.2, 0, 1)*(r < depth[y, x]+close)


def flow(picture, mask, guides=(), sizes=(1.5, 3., 6.), trust=.5):
    """Which way the strokes of a picture run inside a mask, as unit pixel steps. Guides are
    rough polylines from root to tip. They settle the direction, and the way where nothing shows."""
    from scipy.ndimage import gaussian_filter as blur
    y = picture @ [.3, .5, .2]; m = mask.astype(float); h, w = m.shape
    gx, gy = blur(y, .8, order=(0, 1)), blur(y, .8, order=(1, 0)); inner = blur(m, 1.2) > .85
    T = np.zeros((h, w, 3))
    for s in sizes:                                                    # the strokes, at several scales
        t = np.stack([blur(a*inner, s) for a in (gy*gy, -gx*gy, gx*gx)], -1); T += t/(t[..., 0]+t[..., 2]+1e-7)[..., None]
    way, near = np.zeros((h, w, 2)), np.zeros((h, w)); Y, X = np.nonzero(blur(m, 4) > .01); P = np.stack((X, Y), 1)+.5
    for g in guides:
        g = along(g, 40); d = np.gradient(g, axis=0); d /= np.linalg.norm(d, axis=1, keepdims=True)
        k = 1/(((P[:, None]-g[None])**2).sum(-1)+4)**2; way[Y, X] += k @ d; near[Y, X] += k.sum(1)
    way /= np.maximum(np.linalg.norm(way, axis=-1, keepdims=True), 1e-9)
    T = T/len(sizes)+trust*np.stack((way[..., 0]**2, way[..., 0]*way[..., 1], way[..., 1]**2), -1)
    a = .5*np.arctan2(2*T[..., 1], T[..., 0]-T[..., 2]); d = np.stack((np.cos(a), np.sin(a)), -1)
    d *= np.where((d*way).sum(-1, keepdims=True) < 0, -1, 1)
    d = np.stack([blur(d[..., k]*m, 1.) for k in (0, 1)], -1)
    return d/np.maximum(np.linalg.norm(d, axis=-1, keepdims=True), 1e-9)


def comb(way, mask, count, length, points=22, seed=0, step=.5):
    """Grow lines through a flow. Each starts at a random pixel and runs both ways until it is
    long enough or leaves the mask. Returns (count, points, 2) pixels, root first."""
    from scipy.ndimage import map_coordinates
    rng = np.random.default_rng(seed); Y, X = np.nonzero(mask); k = rng.integers(0, len(X), count)
    start = np.stack((X[k], Y[k]), 1)+rng.random((count, 2)); reach = rng.uniform(.55, 1.15, (count, 1))*length/2
    look = lambda f, p: map_coordinates(f, [p[:, 1]-.5, p[:, 0]-.5], order=1, mode="nearest")
    m = mask.astype(float); runs = []
    for sign in (-1, 1):
        p = start.copy(); path = [p.copy()]; live = np.ones(count, bool); n = int(length*.6/step)
        for i in range(n):
            d = np.stack((look(way[..., 0], p), look(way[..., 1], p)), 1); q = p+d*step*.5*sign
            d = np.stack((look(way[..., 0], q), look(way[..., 1], q)), 1); d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
            q = p+d*step*sign; live &= (look(m, q) > .5) & (i*step < reach[:, 0]); p = np.where(live[:, None], q, p); path.append(p.copy())
        runs.append(np.stack(path, 1))
    line = np.concatenate((runs[0][:, ::-1], runs[1][:, 1:]), 1)
    s = np.concatenate((np.zeros((count, 1)), np.cumsum(np.linalg.norm(np.diff(line, axis=1), axis=2), 1)), 1); u = np.linspace(0, 1, points)
    out = np.stack([[np.interp(u*a[-1], a, l[:, k]) for a, l in zip(s, line)] for k in (0, 1)], -1)
    return out[s[:, -1] > .25*length]
