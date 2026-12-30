"""The bare head under the hair of a figure from pictures.

The outlines of a head hold its hair and all there is in front of it and behind it, so on their own they are a hood: no forehead
under a fringe, no ears, one lump round the face. Ashen's own person has a head. It is stretched until its face is the one in the pictures
and its ears are where they show them, and hair lies on top of it only where the pictures show hair."""
from __future__ import annotations

import numpy as np
from scipy.interpolate import RBFInterpolator
from scipy.ndimage import binary_closing, distance_transform_edt, gaussian_filter, grey_closing, map_coordinates
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from .crew import hands
from .threads import together

GREY = np.array([.3, .5, .2])
FINE, BUSY = .014, .55                           # hair has about ten times the fine light and dark of skin
BROWS, EYES, NOSE, MOUTH = slice(0, 12), slice(12, 24), slice(24, 48), slice(48, 68)      # the marks in around.FACE
EAR = np.array([(9.1, .6), (9.4, -1.), (10.2, -1.4), (11.3, -.9), (12.4, 1.2), (12.8, 3.), (12.4, 4.3), (11.4, 4.7), (10.6, 4.4)])      # round an ear of the plain head, back and up from its eyes
RUNS = (0, 1, 3, 4, 6, 7, 9, 10)                 # marks along a brow that go on to the next one
unit = lambda v: v/np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def smooth(a, b, x): t = np.clip((x-a)/(b-a), 0, 1); return t*t*(3-2*t)


def eared(p):
    """Which places of the plain head are an ear, with the rim that stands off and the back of it."""
    return np.all([np.abs(p[:, 0]) > 6, *((p[:, 1]-a[0])*(b[1]-a[1])-(p[:, 2]-a[1])*(b[0]-a[0]) < 0 for a, b in zip(EAR, np.roll(EAR, -1, 0)))], 0)


def bare(face, shape, ears=None, seed=1):
    """The plain person's skin from the collar up with the face of the pictures: places, the way they face, corners, and which of it is an ear.
    `shape` is the bent face of `visage.bent`, `ears` how far the ears lie from where the plain head has them, back and up."""
    from . import around, human, sculpture, visage
    parts = {"skin": sculpture.PERSON["parts"]["skin"]}; p, _, _, corners = sculpture.build({"parts": parts, "measures": {"smile": .16}}).made["skin"][:4]; p = p.astype(float)-visage.MIDDLE-[0, 0, human.EYES]; keep = p[:, 2] > -17; f = corners.reshape(-1, 3); f = (np.cumsum(keep)-1)[f[keep[f].all(1)]]; p = p[keep]
    plain = visage.plain()[0]; Q, _, on = shape; Q, on = Q[:len(plain)], on[:len(plain)] > .3; a, b = around.FACE-around.FACE.mean(0), face-face.mean(0); U, D, V = np.linalg.svd(b.T @ a); R = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ V))]) @ V; size = D.sum()/(a*a).sum(); put = lambda q: size*(q-around.FACE.mean(0)) @ R.T+face.mean(0)
    base = put(plain)[on]; moved = Q[on]-base; one = lambda q: np.c_[q, np.ones(len(q))]; broad = np.linalg.lstsq(one(base), moved, rcond=None)[0]; i = np.random.default_rng(seed).choice(len(base), min(500, len(base)), replace=False); fine = RBFInterpolator(base[i], moved[i]-one(base[i]) @ broad, kernel="linear", smoothing=.05, neighbors=60)
    ear = eared(p); q = put(p); away = cKDTree(base).query(q, workers=hands())[0][:, None]; near = away[:, 0] < 11; out = q+one(q) @ broad*np.exp(-(away/14)**2); out[near] += fine(q[near])*np.exp(-(away[near]/4)**2)      # past the face its shape fades into the plain one
    if ears is not None:                                                 # the whole back of the head goes with its ears
        front = np.percentile(out[ear, 1], 3); begin = face[:, 1].mean()+1.5; out[:, 1] += ears[0]*np.clip((out[:, 1]-begin)/(front+1-begin), 0, 1); mid = [out[ear & (out[:, 0]*s > 0)].mean(0) for s in (-1, 1)]; d = np.min([np.linalg.norm(out-m, axis=1) for m in mid], 0); out[:, 2] += ears[1]*(1-smooth(3., 8., d))
    n = np.zeros_like(out); c = np.cross(out[f[:, 1]]-out[f[:, 0]], out[f[:, 2]]-out[f[:, 0]]); [np.add.at(n, f[:, k], c) for k in range(3)]; return out, unit(n), f, ear


def forehead(head, face, pictures, views, tell=lambda *_: None):
    """How far the forehead lies behind this head's, all the way up, from the line its edge draws in the pictures from beside: smooth skin inside, and air or hair outside.
    Gives what moves places there. No other picture says this, and a plain person's forehead leans back more than most drawn ones."""
    p = head[0]; mid = face[:, 0].mean(); on = p[(np.abs(p[:, 0]-mid) < .4) & (p[:, 1] < face[:, 1].mean()+6)]; low, brow = face[EYES][:, 2].mean(), face[BROWS][:, 2].mean(); z = np.arange(brow+.3, brow+7, .05); y = np.array([q[:, 1].min() if len(q := on[np.abs(on[:, 2]-h) < .15]) else np.nan for h in z]); some = []
    if not np.isfinite(y).all(): return None
    y = gaussian_filter(y, 2); t = np.arange(-2., 2.001, .02); wide = np.arange(-2.2, 3.4, .02)
    for k, q in pictures.items():
        v = views[k]
        if not q.close or q.tip or q.over or abs(v.eye[0]) < .97: continue
        P = np.stack(np.broadcast_arrays(mid, y[:, None]+wide, z[:, None]), -1); u = q.on(v(P.reshape(-1, 3))); c = np.stack([map_coordinates(q.rgb[..., a], [u[:, 1]-.5, u[:, 0]-.5], order=1, mode="nearest") for a in range(3)], -1).reshape(*P.shape); g = c @ GREY; fine = np.abs(g-gaussian_filter(g, 6))/np.maximum(g, .03); m = lambda a, b, x: np.stack([x[:, i+10+a:i+10+b].mean(1) for i in range(len(t))], 1)
        c = gaussian_filter(c, (1.5, 2, 0)); step = np.linalg.norm(m(3, 9, c)-m(-8, -2, c), axis=2); step /= np.quantile(step.max(1), .8); rough = m(8, 32, fine); pay = np.minimum(step, 1)-np.clip(rough/FINE-.5, 0, 2)*.8-.06*np.abs(t)
        C, back = pay[0].copy(), np.zeros(pay.shape, int); move = np.arange(-2, 3)
        for i in range(1, len(z)): j = np.clip(np.arange(len(t))[:, None]+move, 0, len(t)-1); s = C[j]-.05*np.abs(move); b = s.argmax(1); back[i] = j[np.arange(len(t)), b]; C = pay[i]+s[np.arange(len(t)), b]
        # upwards it ends where hair begins
        total = np.zeros(pay.shape); total[0] = pay[0]
        for i in range(1, len(z)): total[i] = pay[i]+(total[i-1][np.clip(np.arange(len(t))[:, None]+move, 0, len(t)-1)]-.05*np.abs(move)).max(1)
        end = int(np.argmax(total.max(1)-.25*np.arange(len(z)))); j = int(total[end].argmax()); line = np.zeros(end+1)
        for i in range(end, -1, -1): line[i] = t[j]; j = back[i][j]
        sure = float((total[end].max()/(end+1))); tell("forehead", k[:14], "up to", round(z[end]-brow, 1), "sure", round(sure, 2), line[::max(1, end//6)].round(2))
        if end > 25 and sure > .2: some.append(gaussian_filter(line, 4))
    if not some: return None
    n = int(np.median([len(s) for s in some])); all_ = np.full((len(some), n), np.nan)
    for a, s in zip(all_, some): a[:min(n, len(s))] = s[:n]
    line = gaussian_filter(np.nanmean(all_, 0), 6, mode="nearest"); rise = np.clip((line[-1]-line[max(0, n-30)])/(z[n-1]-z[max(0, n-30)]), -.4, .4); top = z[n-1]; h = np.r_[low, z[:n], top+1.5, top+9]; to = np.clip(np.r_[0, line, line[-1]+1.2*rise, 0], -1.5, 1.); tell("forehead", to[[1, n//2, n, -2]].round(2), "up to", round(top-brow, 1))
    front = face[:, 1].min()
    def bent(q):
        """These places with the forehead where it belongs. It fades out round the temples and towards the back."""
        q = q.copy(); q[:, 1] += np.interp(q[:, 2], h, to)*(1-smooth(4., 8.5, np.abs(q[:, 0]-mid)))*(1-smooth(front+5, front+15, q[:, 1])); return q
    return bent


def listening(head, pictures, views):
    """How far back and up the ears in the pictures lie from those of this head. Where a body is in the picture this Mac says roughly where, and the drawing of the ear itself says it to the millimetre."""
    from . import around as A
    p, n, f, ear = head; mid = {s: p[ear & ((p[:, 0]-p[:, 0].mean())*s > 0)].mean(0) for s in (-1, 1)}; rough = []
    for k, q in pictures.items():
        side = A.side_now(views[k]); s = -1 if side > 0 else 1; at = q.body.get(("right" if s < 0 else "left")+"_ear_joint")
        if at is None or not 40 < abs(side) < 100: continue
        o, d = views[k].line(q.off(np.asarray(at, float)[None])); rough.append((o[0]+d[0]*(mid[s][0]-o[0, 0])/d[0, 0]-mid[s])[1:])
    if not rough: return None
    rough = np.median(rough, 0); lugs = np.flatnonzero(ear[f].all(1)); a, b = np.meshgrid(np.arange(7)/6, np.arange(7)/6); o = a+b <= 1.001; B = np.stack((a[o], b[o], 1-a[o]-b[o]), 1); K, some = 16, []      # dots in a centimetre
    def line(y): y = y-gaussian_filter(y, .35*K); return gaussian_filter(np.hypot(*np.gradient(gaussian_filter(y, .06*K))), .08*K)
    for k, q in pictures.items():
        v = views[k]; side = A.side_now(v); s = -1 if side > 0 else 1
        if not q.close or not 35 < abs(side) < 110: continue
        g = f[lugs]; g = g[(p[g[:, 0], 0]-p[:, 0].mean())*s > 0]; P, M = (np.einsum("bk,fkj->fbj", B, x[g]).reshape(-1, 3) for x in (p, n)); size = np.exp(v.v[3]); u = (v(P)-v(mid[s][None]))/size*K; w = 4*K; T, on = np.zeros((2*w, 2*w)), np.zeros((2*w, 2*w)); far = (P-v.mid) @ v.turn[1]; m = M @ v.eye > 0; i = np.flatnonzero(m)[np.argsort(-far[m])]; c = np.clip(u[i].astype(int)+w, 0, 2*w-1); T[c[:, 1], c[:, 0]] = (M @ v.eye)[i]; on[c[:, 1], c[:, 0]] = 1
        L = line(T); m = gaussian_filter(on, .12*K) > .3; y, x = np.nonzero(m); t = L[m]; t = (t-t.mean())/t.std(); wide = 9*K; Y, X = np.mgrid[-wide:wide, -wide:wide]; at = q.on(v(mid[s][None]))[0]; pic = line(map_coordinates(q.rgb @ GREY, [at[1]+Y*size/K-.5, at[0]+X*size/K-.5], order=1, mode="nearest")); best = (-1,)
        for dy in np.arange(-1.6, 1.61, .1):
            for dz in np.arange(-1.6, 1.61, .1):
                move = np.r_[0, rough+[dy, dz]]; d = np.round((v((mid[s]+move)[None])-v(mid[s][None]))[0]/size*K).astype(int); a = pic[np.clip(y-w+wide+d[1], 0, 2*wide-1), np.clip(x-w+wide+d[0], 0, 2*wide-1)]; best = max(best, (float(((a-a.mean())*t).mean()/max(a.std(), 1e-6)), *move[1:]))
        some.append(best)
    good = [b[1:] for b in some if b[0] > .2]; return np.median(good, 0) if len(good) > 2 else rough


def hair(q, view, brow):
    """Where a picture shows hair. Its colour says little, the fine lines in it everything."""
    s = float(np.exp(view.v[3])); own = q.mask > .5; y = q.rgb.astype(float) @ GREY; w = gaussian_filter(own.astype(float), .12*s)+1e-3; lines = np.abs(y-gaussian_filter(y*own, .12*s)/w)/np.maximum(y, .03) > FINE; out = own & (gaussian_filter((lines & own).astype(float), .22*s)/(gaussian_filter(own.astype(float), .22*s)+1e-3) > BUSY)
    if r := int(.35*s):
        gy, gx = np.mgrid[-r:r+1, -r:r+1]; full = binary_closing(np.pad(out, r), structure=gy*gy+gx*gx <= r*r)[r:-r, r:-r]; out |= own & full & (np.arange(q.tall)[:, None] < view(brow[None])[0, 1]-s)      # a wide shine has no lines
    return out & ~skinlike(q, view, brow, out, own, s)


def skinlike(q, view, brow, out, own, s):
    """Where a picture that sees the face has the colour of its skin, if its hair has another. Lines drawn on a forehead are as fine as hair."""
    none = np.zeros(own.shape, bool)
    if view.eye[1] > .25: return none
    step = max(1, int(.06*s)); c = np.log(np.maximum(np.stack([gaussian_filter(q.rgb[..., a].astype("f4")*own, .08*s) for a in range(3)], -1)/(gaussian_filter(own.astype("f4"), .08*s)+1e-3)[..., None], .01)); u = view(brow[None])[0]; y, x = np.mgrid[:q.tall:step, :q.wide:step]; few = lambda m: m[::step, ::step]
    deep = lambda m: few(distance_transform_edt(m) > .3*s); round_ = np.hypot(x-u[0], y-u[1]-3*s) < 7*s; skin, lies = c[::step, ::step][deep(own & ~out) & round_], c[::step, ::step][deep(out) & (y < u[1]-s)]
    if min(len(skin), len(lies)) < 200: return none
    a, b = np.median(skin, 0), np.median(lies, 0); wide = lambda v, m: np.cov(np.clip(v-m, *np.quantile(v-m, (.1, .9), axis=0)).T); way = np.linalg.solve(wide(skin, a)+wide(lies, b)+1e-3*np.eye(3), b-a); apart = (b-a) @ way; t = (c-a) @ way/max(apart, 1e-6)
    return own & (t < .4) & (np.hypot(*np.ogrid[-u[1]-3*s:q.tall-u[1]-3*s-.5, -u[0]:q.wide-u[0]-.5]) < 8.5*s) if apart > 4 else none      # where both have one colour only the lines tell


def covered(head, face, pictures, views):
    """How much of every place of a bare head has hair over it, by what the pictures that look straight at it show there."""
    p, n, f, ear = head; brow = face[BROWS].mean(0); yes, all_ = np.zeros(len(p)), np.zeros(len(p)); near = lambda q, r: cKDTree(q).query(p, workers=hands())[0] < r
    def one(k):
        q, v = pictures[k], views[k]; s = np.exp(v.v[3]); u = v(p); at = [u[:, 1]-.5, u[:, 0]-.5]; step = max(2, int(.25*s)); c = np.floor(u/step).astype(int); far = (p-v.mid) @ v.turn[1]; shape = q.tall//step+2, q.wide//step+2; ok = ((c >= 0) & (c < shape[::-1])).all(1) & (u > 1).all(1) & (u < [q.wide-2, q.tall-2]).all(1); D = np.full(shape, 1e3); facing = n @ v.eye; m = ok & (facing > 0); np.minimum.at(D, (c[m, 1], c[m, 0]), far[m])
        w = np.where(ok, np.clip((facing-.3)/.7, 0, 1)**3, 0); w[ok] *= far[ok] < D[c[ok, 1], c[ok, 0]]+.6; return w, map_coordinates(gaussian_filter(hair(q, v, brow).astype("f4"), .12*s), at, order=1, mode="nearest")
    for w, h in together(one, list(pictures)): yes += w*h; all_ += w
    out = np.where(all_ > .05, yes/np.maximum(all_, 1e-6), p[:, 2] > brow[2]+4.); by = cKDTree(p).query(p, 16, workers=hands())[1]
    skin = near(face[EYES], 1.7) | near(np.concatenate([np.linspace(face[i], face[i+1], 6) for i in RUNS]), 1.) | near(face[24:32], 2.2) | near(face[MOUTH], 1.8) | (p[:, 2] < face[MOUTH][:, 2].max()+1.5) & (p[:, 1] < p[ear, 1].max() if ear.any() else True) | (p[:, 1] < face[:, 1].mean()+6) & (p[:, 2] < face[EYES][:, 2].mean()-1.); out[skin] = 0
    for _ in range(6): out = out[by].mean(1)
    out[skin | ear] = 0; e = f[:, [0, 1, 1, 2]].reshape(-1, 2); e = e[(out[e] > .4).all(1)]; name = connected_components(csr_matrix((np.ones(len(e)), e.T), (len(p),)*2), directed=False)[1]; return np.where(name == name[np.where(np.abs(p[:, 0]-face[:, 0].mean()) < 6, p[:, 2], 0).argmax()], out, 0)      # hair goes on from the crown. Glasses and shade do not


class Lug:
    """An ear as a soft leaf. Its folds are in its picture, and as shape they would only hide it from there."""
    STEP = .06

    def __init__(self, p, f, side, mid):
        a, b = np.meshgrid(np.arange(9)/8, np.arange(9)/8); o = a+b <= 1.001; q = np.einsum("bk,fkj->fbj", np.stack((a[o], b[o], 1-a[o]-b[o]), 1), p[f]).reshape(-1, 3); self.side, self.mid = side, mid; self.front = q[:, 1].min(); self.at = q.mean(0); self.lo = q[:, 1:].min(0)-1; n = np.ceil((q[:, 1:].max(0)+1-self.lo)/self.STEP).astype(int); c = ((q[:, 1:]-self.lo)/self.STEP).astype(int); H = np.zeros(n); np.maximum.at(H, (c[:, 0], c[:, 1]), (q[:, 0]-mid)*side); r = int(.6/self.STEP); y, x = np.mgrid[-r:r+1, -r:r+1]; disc = y*y+x*x <= r*r; on = binary_closing(np.pad(H > 0, r+2), structure=disc)[r+2:-r-2, r+2:-r-2]; i = distance_transform_edt(H <= 0, return_distances=False, return_indices=True); full = grey_closing(H[tuple(i)], footprint=disc); w = gaussian_filter(on.astype(float), .12/self.STEP)+1e-6
        self.out = gaussian_filter(np.where(on, full, 0), .12/self.STEP)/w; j = distance_transform_edt(w < .3, return_distances=False, return_indices=True); self.out = self.out[tuple(j)]; y, z = [self.lo[i]+(np.arange(n[i])+.5)*self.STEP for i in (0, 1)]; low, top = q[:, 2].min(), q[:, 2].max(); half = np.quantile(self.out[on & (np.abs(z-(low+top)/2) < .15*(top-low))], .8); up = smooth(low+.5*(top-low), top-.12*(top-low), z)*smooth(self.front+.3, self.front+1.5, y)[:, None]; self.out += np.maximum(half-self.out, 0)*up      # its top stands off the head as far as its middle does
        self.edge = gaussian_filter((distance_transform_edt(~on)-distance_transform_edt(on))*self.STEP, 1.5)

    def __call__(self, p, thick=.8):
        q = p[:, 1:].copy(); q[:, 0] = self.front+(q[:, 0]-self.front)/1.15; c = ((q-self.lo)/self.STEP-.5).T; e = map_coordinates(self.edge, c, order=1, mode="nearest"); x = (p[:, 0]-self.mid)*self.side-map_coordinates(self.out, c, order=1, mode="nearest"); past = np.maximum(np.maximum(-c, c-np.array(self.out.shape)[:, None]+1), 0).max(0)*self.STEP; a, b = e+past+.1, np.abs(x+thick/2)-thick/2+.35; return np.minimum(np.maximum(a, b), 0)+np.hypot(np.maximum(a, 0), np.maximum(b, 0))-.35      # with a round edge


def locks(face, pictures, views):
    """Locks that hang before a temple or a cheek: a place is in one where no picture that looks at it shows skin. Gives how far places lie outside of them, by the way the skin under each looks."""
    marks = np.concatenate([face[EYES], face[24:32], face[MOUTH], face[BROWS]]); wide = np.r_[np.full(len(face[EYES]), 1.9), np.full(8, 1.6), np.full(len(face[MOUTH]), 1.6), np.full(len(face[BROWS]), .7)]; brow = face[BROWS].mean(0)
    def one(k):
        q, v = pictures[k], views[k]; s = float(np.exp(v.v[3])); on = hair(q, v, brow); u = v(marks); y, x = np.mgrid[:q.tall, :q.wide]
        for (a, b), w in zip(u, wide): on &= np.hypot(x-a, y-b) > w*s
        on = distance_transform_edt(~(distance_transform_edt(on) > .3*s)) < .3*s      # a frame of glasses and the line of a jaw are thin
        skin = (q.mask > .5) & ~on; return gaussian_filter((distance_transform_edt(skin)-distance_transform_edt(~skin)).astype("f4"), .1*s)/s
    some = [k for k in pictures if pictures[k].close and not pictures[k].tip and pictures[k].over is None and views[k].eye[1] < .25]; maps = dict(zip(some, together(one, some)))
    def far(p, n):
        out = np.full(len(p), -9., "f4"); many = np.zeros(len(p))
        for k in some:
            q, v = pictures[k], views[k]; u = v(p); d = map_coordinates(maps[k], [u[:, 1]-.5, u[:, 0]-.5], order=1, mode="constant", cval=-9); see = n @ v.eye > .15; many += see; out = np.where(see, np.maximum(out, d), out)
        return np.where(many > 1, out, 9.)
    return far


def standing(p, pictures, views):
    """How far places lie outside the hair. No two pictures have it quite alike, so what those from about the same side say is put together first: where the tightest of them all decided, hair in front of a forehead would be gone."""
    from . import around as A
    some = {}
    for k, q in pictures.items(): some.setdefault(int(min(abs(A.side_now(views[k])), 180)//36), []).append(k)
    far = lambda k: np.concatenate([A.beyond(pictures[k], views[k], p[i:i+200000]) for i in range(0, len(p), 200000)]) if len(p) else np.zeros(0)
    def said(a, d):
        """What lies past the borders of a picture it knows nothing of."""
        on = d > -90; n = on.sum(0); mean = np.where(on, np.maximum(d, -3), 0).sum(0)/np.maximum(n, 1); return np.where(n > 0, mean if a == 2 else (np.maximum(d, -3).max(0)+mean)/2, -99.)
    out = np.max([said(a, np.stack([far(k) for k in ks])) for a, ks in some.items()], 0); return np.where(out > -90, out, 99.)


def under(field, head, cover, face, shape, pictures=None, views=None, apart=None):
    """Put this head into a solid: skin where no hair is, and hair on top of it no thicker near its edge than hair is there. `apart` are ears that are things of their own: the head goes on under them."""
    from . import around as A
    p, n, f, ear = head; tree = cKDTree(p); on = cover > .5; off = ~on & ~ear; edge = np.where(on | ear, cKDTree(p[off]).query(p, workers=hands())[0], -cKDTree(p[on]).query(p, workers=hands())[0]) if on.any() and off.any() else np.where(on, 9., -9.); chin, brow = face[:, 2].min(), face[BROWS][:, 2].max(); ears = p[ear, 1].mean() if ear.any() else face[:, 1].mean()+8; Q, _, w = shape; lugs = cKDTree(p[ear] if apart is None else apart) if ear.any() else None; known = cKDTree(Q[w > .5]) if (w > .5).any() else None; by = cKDTree(p).query(p, 12, workers=hands())[1]
    scalp = (~ear)[by]; scalp = scalp/np.maximum(scalp.sum(1, keepdims=True), 1)
    for _ in range(3): edge = np.where(ear, edge, (edge[by]*scalp).sum(1))
    edge[ear] = -1.      # none on an ear, whatever lies beside it
    leaves = [Lug(p, f[ear[f].all(1) & ((p[f[:, 0], 0]-face[:, 0].mean())*s > 0)], s, face[:, 0].mean()) for s in (-1, 1)] if ear.any() and apart is None else []
    fold = ~ear & (n[:, 0]*np.sign(p[:, 0]-face[:, 0].mean()) < -.1) & (lugs.query(p)[0] < 2.5) if lugs else np.zeros(len(p), bool)      # skin tucked in behind an ear looks into the head
    plain = (~ear | (apart is not None)) & ~fold; bone, boned = p[plain], n[plain]; scalp_ = cKDTree(bone)      # hair lies on the head, not on an ear
    if apart is not None: d, j = scalp_.query(apart, 12); g = 1/(d+.25)**2; stand = (((apart[:, None]-bone[j])*boned[j]).sum(2)*g).sum(1)/g.sum(1)
    lo, hi = np.array([p[:, 0].min(), p[:, 1].min(), chin-1.]), np.array([0, ears+3, brow+11.]); wide = np.abs(p[ear, 0]).max()+1.5 if ear.any() else 10.; mid = face[:, 0].mean(); lo[0], hi[0] = mid-wide, mid+wide; lo[1] = min(face[:, 1].min(), p[p[:, 2] > chin, 1].min())-2.5; box = A.Grid(lo, hi, .12); F0 = field(box.at).reshape(box.n).astype("f4"); new = [(box, F0)]
    lock = locks(face, pictures, views) if pictures else None

    def told(grid, values, i):
        """What some of the cells become, and how softly."""
        q = grid.at[i]; d, j = tree.query(q, 8, distance_upper_bound=4.5); m = np.isfinite(d).all(1); i, q, d, j = i[m], q[m], d[m], j[m]; g = 1/(d+.08)**2; g /= g.sum(1, keepdims=True); d2, j2 = scalp_.query(q, 12); g2 = 1/(d2+.25)**2; g2 /= g2.sum(1, keepdims=True); up = (((q[:, None]-bone[j2])*boned[j2]).sum(2)*g2).sum(1); up = np.maximum(up, values[i]-1.2); e = (edge[plain][j2]*g2).sum(1); beside = lugs.query(q, distance_upper_bound=9)[0] if lugs else np.full(len(q), 99.); beside = np.minimum(beside, 99.); S = values[i]
        # and no skin stands far out of the outlines, whatever a fold of it behind an ear makes of the air beside it
        if pictures: k = np.flatnonzero((q[:, 1] < ears+4) & (q[:, 2] > brow-7) & (e > -.3)); S0 = S; S = S.copy(); w = smooth(-7, 1, q[k, 2]-brow)*(1-smooth(face[:, 1].mean()+1, face[:, 1].mean()+7, q[k, 1])); S[k] = np.minimum(S[k], S[k]+w*(np.maximum(standing(q[k], pictures, views), S[k]-1.1-1.4*(1-smooth(-1, 2, q[k, 2]-brow)))-S[k]))
        else: S0 = S
        thick = np.where(e > 0, .1+1.4*(1-np.exp(-np.maximum(e, 0)/(1.9-1.65*smooth(1.5, 4.5, q[:, 2]-brow))))+.6*np.maximum(e, 0), .1+2.*e)*(.8+.2*np.clip((q[:, 2]-(low := face[EYES][:, 2].mean()-1.5))/(brow+4.5-low), 0, 1)); thick = np.minimum(thick, .1+1.3*np.maximum(beside-.35, 0) if apart is None else np.maximum(stand[lugs.query(q)[1]]-.45, .1)+1.3*np.maximum(beside-.1, 0));      # it runs up behind the rim of an ear
        leaf = np.min([l(q) for l in leaves], 0) if leaves else np.full(len(q), 9.); t = np.clip(.5+.5*(up-leaf)/.35, 0, 1); skin = up+(leaf-up)*t-.35*t*(1-t); new_ = np.minimum(skin, np.maximum(S, up-thick))
        r = smooth(chin-1, chin+2, q[:, 2])*(1-smooth(ears+2.5, ears+5, q[:, 1])*(1-smooth(brow, brow+3, q[:, 2])))*(1-smooth(3., 4.5, d[:, 0]))      # the neck and the nape stay as the outlines have them
        if known is not None: r *= 1-(1-smooth(.4, 2.2, known.query(q)[0]))*(1-smooth(brow-.5, brow+1.5, q[:, 2]))*(1-smooth(-.5, .3, e))      # and the face as it is
        add = r*(np.clip(new_, -3, 3)-np.clip(S0, -3, 3))
        if lock is not None:
            now = np.clip(S0, -3, 3)+add; k = np.flatnonzero((now > -.3) & (up < 2.6) & (up > -.5) & (q[:, 1] < ears) & (q[:, 2] > face[MOUTH][:, 2].min()) & (q[:, 2] < brow+4) & (beside > .4)); l = lock(q[k], boned[j2[k, 0]]); m = l < .3; k, l = k[m], l[m]
            lies = np.zeros(len(q))
            if len(k):      # thinner towards its edge, as hair is
                thick = .6*(1-np.exp(-np.maximum(.25-l, 0)/.7))*smooth(face[MOUTH][:, 2].min(), face[EYES][:, 2].min()-1, q[k, 2])*smooth(.4, 1.6, beside[k]); add[k] += np.minimum(np.maximum(up[k]-thick, standing(q[k], pictures, views)+.1)-now[k], 0)*(thick > .08); lies[k] = smooth(.1, .4, thick)
        else: lies = 0
        return i, add, np.maximum(smooth(.3, 1., e), lies)*(beside > .5)
    for grid, F in [field.body, *([field.top] if field.top else []), *new]:
        i = np.flatnonzero((np.abs(F.ravel()) < 3) & (grid.at[:, 2] > chin-1) & (grid.at[:, 2] < p[:, 2].max()+4))
        if grid is box:                                                  # where its surface is now the coarser one knows already, and further off that will do
            wide, G = field.top or field.body; now = wide.sample(G, grid.at); off = np.abs(now) > 1.3; np.copyto(F.reshape(-1), now, where=off); i = i[~off[i]]
        add, soft = np.zeros(F.size, "f4"), np.zeros(F.size, "f4")
        for where, much, how in together(lambda j: told(grid, F.ravel(), i[j:j+50000]), range(0, len(i), 50000)): add[where], soft[where] = much, how
        soft = gaussian_filter(soft.reshape(F.shape), .2/grid.h); new_ = F+gaussian_filter(add.reshape(F.shape), .1/grid.h); F += (new_-F)*(1-soft)+(gaussian_filter(np.clip(new_, -3, 3), .9/grid.h)-np.clip(F, -3, 3))*soft*(np.abs(new_) < 2.5)      # hair lies in soft waves, its edge is crisp
    field.near = new[0]; field.ears = [(l.side, l.at) for l in leaves]
