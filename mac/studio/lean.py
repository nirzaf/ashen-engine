"""How a figure leans to the picture it is looked at from.

Pictures of one character, drawn or taken one after another, never agree to the last centimetre. One solid can only lie
between them, so it looks a little wrong from every side. What is left between its outline and that of a picture is kept as a
small shift of the places round it. Looked at from there it takes that shift, from halfway to the next picture half of each.
A part of the body goes by the side it shows itself, so a turned head leans as a head does. Arms do not lean."""
from copy import copy

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter, map_coordinates, uniform_filter, zoom
from scipy.sparse import bmat, coo_matrix, diags
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree

from .bones import MARK
from .crew import hands
from .threads import together

STEP, MOST, NEAR = 3.5, 2.5, 20.      # centimetres between two places that shift, how far one may, and degrees over which pictures give way to each other


class Lattice:
    """Places a step apart around a figure at rest, those within reach of it."""

    def __init__(self, p):
        self.low = p.min(0)-1.5*STEP; self.n = np.ceil((p.max(0)-self.low)/STEP+1.5).astype(int)+1; i = np.unique(self.cell(((p-self.low)/STEP).astype(int)[::5])[:, None]+self.cell(np.stack(np.meshgrid(*[[0, 1]]*3, indexing="ij"), -1).reshape(-1, 3)))
        full = np.zeros(self.n.prod(), bool); full[i] = True; self.on = np.flatnonzero(full); self.own = np.full(len(full), -1); self.own[self.on] = np.arange(len(self.on)); self.at = np.stack(np.unravel_index(self.on, self.n), 1)*STEP+self.low
        pairs = [np.stack((self.own[self.on], self.own[np.minimum(self.on+s, len(full)-1)]), 1)[np.stack(np.unravel_index(self.on, self.n), 1)[:, a] < self.n[a]-1] for a, s in enumerate((self.n[1]*self.n[2], self.n[2], 1))]; e = np.concatenate(pairs); self.pairs = e[(e >= 0).all(1)]

    def cell(self, i): return i[..., 0]*self.n[1]*self.n[2]+i[..., 1]*self.n[2]+i[..., 2]

    def shares(self, p):
        """What each place gives to points, as a matrix."""
        q = np.clip((p-self.low)/STEP, 0, self.n-1.001); i = q.astype(int); f = q-i; rows, cols, vals = [], [], []
        for c in np.stack(np.meshgrid(*[[0, 1]]*3, indexing="ij"), -1).reshape(-1, 3): j = self.own[self.cell(i+c)]; w = np.where(c, f, 1-f).prod(1)*(j >= 0); rows.append(np.arange(len(p))); cols.append(np.maximum(j, 0)); vals.append(w)
        return coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), (len(p), len(self.on))).tocsr()


def outline(own, drawn, view, p, n, fine):
    """The points of a figure that make its outline in a picture, how far each lies outside that of the picture and which way is out."""
    s = float(np.exp(view.v[3])); soft = lambda m: gaussian_filter(m.astype("f4"), fine*s) > .5; a, b = soft(own), soft(drawn); h, w = a.shape; far = gaussian_filter((distance_transform_edt(~a)-distance_transform_edt(a)).astype("f4"), .12*s)/s
    e = b & ~(np.roll(b, 1, 0) & np.roll(b, -1, 0) & np.roll(b, 1, 1) & np.roll(b, -1, 1)); m = max(3, int(.4*s)); e[:m] = e[-m:] = False; e[:, :m] = e[:, -m:] = False; px = np.stack(np.nonzero(e)[::-1], 1); px = px[np.random.default_rng(0).permutation(len(px))[:6000]]
    q = view(p); eye = (view.mid+view.turn.T @ [0, -view.far, 0])-p; eye /= np.linalg.norm(eye, axis=1, keepdims=True); rim = np.flatnonzero((np.abs((n*eye).sum(1)) < .4) & (q > 0).all(1) & (q < [w, h]).all(1)); d, i = cKDTree(q[rim]).query(px, distance_upper_bound=.35*s)
    good = np.isfinite(d); return rim[i[good]], far, len(px)/s/len(e.nonzero()[0]) if len(px) else 0.


def matched(photo, drawn, own, shown, view, p, close):
    """Where what is drawn on a figure lies in the picture: points, how far each is off in pixels, and how sure that is. Only what has a pattern of its own can say so."""
    s = float(np.exp(view.v[3])); fine = 9. if close else 5.; k = fine/s; grey = lambda a: zoom(gaussian_filter(np.asarray(a, "f4") @ np.float32([.3, .5, .2])/255, .35/k), k, order=1); a, b = grey(photo), grey(drawn); both = zoom((own & shown).astype("f4"), k, order=1) > .5
    half = int(round((1. if close else 2.2)*fine)); wide = 2*half+1; mean = lambda q: uniform_filter(q, wide, mode="constant"); share = mean(both.astype("f4"))+1e-6; a, b = (np.where(both, q-mean(q*both)/share, 0) for q in (a, b)); va, vb = mean(a*a), mean(b*b)+1e-7; most = int(round((1.1 if close else 1.6)*fine)); n = 2*most+1; score = np.full((n, n, *a.shape), -1., "f4")
    def one(at):
        i, j = at; q, v = (np.roll(m, (most-i, most-j), (0, 1)) for m in (a, va)); score[i, j] = mean(q*b)/np.sqrt((v+1e-7)*vb)
    together(one, [(i, j) for i in range(n) for j in range(n)]); step = max(2, int(round((.6 if close else 1.4)*fine))); y, x = (q.ravel() for q in np.mgrid[half:a.shape[0]-half:step, half:a.shape[1]-half:step]); ok = both[y, x] & (share[y, x] > .75) & (np.sqrt(np.minimum(va, vb)[y, x]) > .018); y, x = y[ok], x[ok]
    if not len(y): return np.zeros(0, int), np.zeros((0, 2)), np.zeros(0)
    c = score[:, :, y, x]; flat = c.reshape(n*n, -1); top = flat.argmax(0); i, j = np.divmod(top, n); best = flat[top, np.arange(len(y))]; inside = (i > 0) & (i < n-1) & (j > 0) & (j < n-1); i, j = np.clip(i, 1, n-2), np.clip(j, 1, n-2); o = np.arange(len(y))
    bow = lambda l, m, r: np.clip(.5*(l-r)/np.minimum(l-2*m+r, -1e-6), -.5, .5); dy = i-most+bow(c[i-1, j, o], c[i, j, o], c[i+1, j, o]); dx = j-most+bow(c[i, j-1, o], c[i, j, o], c[i, j+1, o]); far = np.hypot(np.arange(n)[:, None, None]-i, np.arange(n)[None, :, None]-j); second = np.where(far > .45*half+1, c, -1).reshape(n*n, -1).max(0)
    sure = np.clip((best-.6)/.3, 0, 1)*np.clip((best-second)/.12, 0, 1)*inside; q = view(p)*k; depth = (p-view.mid) @ view.turn[1]; spot = np.round(q).astype(int); good = ((spot >= 0) & (spot < np.array(a.shape)[::-1])).all(1); order = np.flatnonzero(good)[np.argsort(-depth[good], kind="stable")]; first = np.full(a.shape, -1); first[spot[order, 1], spot[order, 0]] = order; own_ = first[y, x]
    keep = (own_ >= 0) & (sure > .1); own_, off, sure, at = own_[keep], np.stack((dx, dy), 1)[keep]/k, sure[keep], np.stack((x, y), 1)[keep]
    if len(own_) < 12: return own_[:0], off[:0], sure[:0]
    d, j = cKDTree(at).query(at, 9, distance_upper_bound=3.2*step); there = j < len(at); j = np.minimum(j, len(at)-1); w = sure[j]*there; near = (off[j]*w[..., None]).sum(1)/w.sum(1, keepdims=True); apart = (np.linalg.norm(off[j]-near[:, None], axis=2)*w).sum(1)/w.sum(1)/s      # what its neighbours do not say as well is chance
    sure = sure*np.clip(1.6-4*apart/(.6 if close else 1.), 0, 1)*(there.sum(1) > 3); keep = sure > .03; return own_[keep], off[keep], sure[keep]


def spotted(p, n, view, dots):
    """The points of a figure that dots of its drawing lie on."""
    i = np.flatnonzero(((view.mid+view.turn.T @ [0, -view.far, 0]-p)*n).sum(1) > 0); j = cKDTree(view(p[i])).query(dots, 24)[1]; depth = ((p[i]-view.mid) @ view.turn[1])[j]; near = depth < depth.min(1, keepdims=True)+1.5; return i[j[np.arange(len(j)), near.argmax(1)]]


def fitted(p, n, pictures, skip=lambda name: np.zeros(0, int), calm=None, soft=.8, hold=26., rounds=4, inner=5., firm={}):
    """For every picture the shift of each place that brings the outline of the figure onto its own, and what is drawn inside with it. `pictures` are name: (view, own outline, the figure's, the picture, the drawing), `firm` holds what is known by name in both, such as the marks of a face: name: (dots in the drawing, dots in the picture)."""
    grid = Lattice(p); A, B = grid.pairs.T; m = len(grid.on); soft = soft*STEP/5; ones = np.ones(len(A)); L = coo_matrix((np.r_[ones, ones, -ones, -ones], (np.r_[A, B, A, B], np.r_[A, B, B, A])), (m, m)).tocsr(); out, tale = {}, {}
    still = diags(np.full(m, soft*(STEP/hold)**2)) if calm is None else diags(np.full(m, soft*(STEP/hold)**2)+calm(grid.at))
    for name, (view, own, drawn, *shown) in pictures.items():
        at, far, _ = outline(own, drawn, view, p, n, .12 if own[-3:].any(0).mean() > .12 else .2); at = at[~np.isin(at, skip(name))]
        if len(at) < 200: continue
        q = p[at]; S = grid.shares(q); X = np.zeros((m, 2)); s = float(np.exp(view.v[3])); M = view.turn[[0, 2]]; long = len(at)*.25; each = 400./len(at)      # as if the outline were 400 cm long, whatever the picture
        look = lambda x: view(q+(S @ x) @ M)
        spots, off, sure = matched(shown[0], shown[1], own, drawn, view, p, own[-3:].any(0).mean() > .12) if shown else (at[:0], np.zeros((0, 2)), np.zeros(0)); free = ~np.isin(spots, skip(name)); spots, off, sure = spots[free], off[free]/s*[1, -1], sure[free]*inner*400/max(free.sum(), 60)
        if name in firm: i = spotted(p, n, view, firm[name][0]); spots, off, sure = np.r_[spots, i], np.r_[off, (firm[name][1]-firm[name][0])/s*[1, -1]], np.r_[sure, np.full(len(i), 40*inner/len(i))]
        P = grid.shares(p[spots])
        value = lambda f, u: map_coordinates(f, (u[:, 1]-.5, u[:, 0]-.5), order=1, mode="nearest"); gy, gx = np.gradient(far); first = None
        for _ in range(rounds):
            u = look(X); r = value(far, u); g = np.stack((value(gx, u), -value(gy, u)), 1); g /= np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-6); first = r if first is None else first; w = each/(1+(r/2.5)**2)*(np.abs(first) < 2*MOST)
            goal = (g*(S @ X)).sum(1)-r; G = [S.multiply(g[:, [j]]) for j in (0, 1)]; W = diags(w); left = np.linalg.norm(off-P @ X, axis=1); V = diags(sure/(1+(left/.6)**2)); K = P.T @ V @ P; H = [[G[i].T @ W @ G[j] for j in (0, 1)] for i in (0, 1)]
            X = splu(bmat([[H[0][0]+K+soft*L+still, H[0][1]], [H[1][0], H[1][1]+K+soft*L+still]]).tocsc()).solve(np.concatenate([G[j].T @ (w*goal)+P.T @ (V @ off[:, j]) for j in (0, 1)])).reshape(2, m).T
        r = value(far, look(X)); X *= np.minimum(1, MOST/np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-6)); out[name] = X @ M; tale[name] = (float(np.abs(first).clip(0, 3).mean()), float(np.abs(r).clip(0, 3).mean()), float(np.linalg.norm(X, axis=1).max()), len(spots), float(np.average(np.linalg.norm(off, axis=1), weights=sure+1e-9)) if len(spots) else 0., float(np.average(np.linalg.norm(off-P @ X, axis=1), weights=sure+1e-9)) if len(spots) else 0.)
    return grid, out, tale


def shared(shift, counts, side, rounds=3):
    """What each picture has to hold so that from its own side, with the share the ones beside it take, the figure shifts as that picture says."""
    way = side[:, :2]/np.linalg.norm(side[:, :2], axis=1, keepdims=True); w = np.exp(-.5*(np.degrees(np.arccos(np.clip(way @ way.T, -1, 1)))/NEAR)**2); all_ = np.maximum(np.einsum("ab,bn->an", w, counts), 1e-9)[..., None]; out = shift.copy()
    for _ in range(rounds): out += .7*(shift-np.einsum("ab,bnj->anj", w, out*counts[..., None])/all_)
    big = np.linalg.norm(out, axis=2, keepdims=True); return out*np.minimum(1, 1.3*MOST/np.maximum(big, 1e-6))


class Lean:
    """The shifts of a figure, and how much of each it takes for an eye."""

    def __init__(self, d, figure):
        """`d` holds low, n, on, shift (pictures by places by 3, in centimetres), side (where each picture was taken from) and counts (how much a picture says about each place)."""
        self.d, k = d, figure.scale; self.low, self.n = np.asarray(d["low"], float)*k, np.asarray(d["n"]); self.on = d["on"]; self.shift = (d["shift"]*d["counts"][..., None]*k).astype("f4"); self.counts = d["counts"].astype("f4"); self.side = d["side"]; self.step = STEP*k
        bones = figure.start[-1]; at = np.stack(np.unravel_index(self.on, self.n), 1)*self.step+self.low; p, b = figure.rest.positions[::9], figure.bind[::9]; near = cKDTree(p).query(at, 24, workers=hands())[1]; self.of = np.zeros((len(at), bones), "f4"); held = b["bone"] < bones
        for c in range(4): w = b["weight"][near, c]*held[near, c]; np.add.at(self.of, (np.arange(len(at))[:, None], np.minimum(b["bone"][near, c], bones-1)), w)
        bare = self.of.sum(1) < 1; self.of[bare, figure.start[figure.order[0]]] = 1; self.of /= self.of.sum(1, keepdims=True); self.used = np.flatnonzero(self.of.max(0) > 0); self.of = self.of[:, self.used]; self.mid = (self.of.T @ at)/self.of.sum(0)[:, None]; self.most = self.shift.shape[1]
        # Each photo can hold the arms differently. View-dependent offsets on
        # a finger or a twist helper would bend it away from its posed wrist.
        arms = [bone for i, limb in enumerate(figure.limbs)
                if "arm" in limb.name or limb.kind in ("finger", "ulna")
                for bone in range(figure.start[i], figure.start[i+1])]
        self.of[:, np.isin(self.used, arms)] = 0

    def toward(self, R, T, eye):
        """How far every place shifts, at rest, for an eye in the figure's own frame."""
        R, T = R[self.used], T[self.used]; e = np.einsum("bji,bj->bi", R, np.asarray(eye)-T)-self.mid; e /= np.linalg.norm(e, axis=1, keepdims=True); flat = np.hypot(e[:, 0], e[:, 1]); near = (e[:, :2]/np.maximum(flat, 1e-6)[:, None]) @ (self.side[:, :2]/np.linalg.norm(self.side[:, :2], axis=1, keepdims=True)).T
        w = np.exp(-.5*(np.degrees(np.arccos(np.clip(near, -1, 1)))/NEAR)**2)+1e-9; level = np.clip((flat-.6)/.3, 0, 1); level = level*level*(3-2*level)      # seen from far above or below no picture says anything
        w = w.astype("f4"); said = (w @ self.shift.reshape(len(w[0]), -1)).reshape(len(w), self.most, 3)/np.maximum(w @ self.counts, 1e-9)[..., None]; return np.einsum("nb,b,bnj->nj", self.of, level.astype("f4"), said)

    def rows(self, R, T, eye):
        """That, as more rows after the bones."""
        full = np.zeros((self.n.prod(), 3), "f4"); full[self.on] = self.toward(R, T, eye); many = -(-full.size//72); out = np.zeros((many+1, 72), "f4"); out[:-1].reshape(-1)[:full.size] = full.ravel(); out[-1, :9] = [MARK, *self.n, *self.low, 1/self.step, many]; return out.reshape(-1, 18, 4)


def toward(scene, camera):
    """The scene with every figure that leans turned to the camera."""
    some = [i for i, o in enumerate(scene.objects) if getattr(o.mesh, "lean", None)]
    if not some: return scene
    scene = copy(scene); scene.objects = list(scene.objects); scene._static_token = None; eye = np.asarray(camera.eye, float)
    for i in some:
        o = scene.objects[i]; o = scene.objects[i] = copy(o); M = np.asarray(o.transform, float); M = M if M.shape == (3, 3) else np.eye(3)*M; mesh = o.mesh = copy(o.mesh); lean, R, T = mesh.lean; mesh.bones = np.concatenate((mesh.bones[:mesh.kept], lean.rows(R, T, np.linalg.solve(M, eye-np.asarray(o.position, float)))))
    return scene
