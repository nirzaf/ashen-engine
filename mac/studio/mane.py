"""Hair with a shape of its own, for a figure from pictures.

A figure wears its pictures, so its hair is painted on one smooth skin, and from straight on it lies flat against the head.
The pictures say more than that: fine lines say where hair is, the way they run says how it falls, and light and dark say what
stands up and what lies back. So over the painted hair grow broad locks, bundles of single hairs and some that stand off, all
along the way it runs there, and each hair wears the paint of the spot it grows over. It is the picture still, with depth.
Before a forehead the hair hangs free. The painted hair stays below and becomes the dark between the locks.

The figure itself is left as it is. What grows on it lies in mane.npz beside it, and without that file it is as it was."""
from __future__ import annotations
import json
from zipfile import BadZipFile
from zlib import crc32

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter as blur, gaussian_filter1d as soft, map_coordinates
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .crew import hands
from .eyes import NAMES, PART
from .threads import batches, together

VERSION = 4
GREY = np.array([.3, .5, .2])
unit = lambda v: v/np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-6)
smooth = lambda a, b, x: (lambda t: t*t*(3-2*t))(np.clip((np.asarray(x, float)-a)/(b-a), 0, 1))
named = lambda *some: np.isin(PART, [i for i, n in enumerate(NAMES) if any(s in n for s in some)])


def shown(d, coats, head):
    """What the pictures say of every spot of a head as it wears them: whether it is full of fine lines, which way they run on it, and how much lighter it is than what lies round it."""
    q, m = d["p"][head].astype(float), unit(d["n"][head].astype(float)); seen = d["seen"]; share = seen["face"][head].astype(float)/255; far, near = cKDTree(q).query(q, 14, workers=hands()); a = unit(np.cross(m, [0, 0, 1.])); b = np.cross(m, a)

    def one(k):
        i = np.flatnonzero(share[:, k] > .03); im = coats[k][..., :3]/255.; y = im @ GREY; _, s, *size = d["start"][k]; u = (seen["at"][head, k].astype(float)/65535*2-.5)*size-.5; T = 0
        for fine, wide in ((.03, .10), (.06, .18)): gx, gy = blur(y, fine*s, order=(0, 1)), blur(y, fine*s, order=(1, 0)); t = np.stack([blur(c, wide*s) for c in (gy*gy, -gx*gy, gx*gx)], -1); T = T+t/(t[..., 0]+t[..., 2]+1e-7)[..., None]
        at = lambda c: map_coordinates(c, [u[i, 1], u[i, 0]], order=1, mode="nearest"); broad = np.maximum(blur(y, .4*s), .03); lines = at(blur((np.abs(y-blur(y, .12*s))/np.maximum(y, .03) > .014).astype(float), .25*s)); light = at((blur(y, .07*s)-blur(y, .4*s))/broad)
        sure = at(np.hypot(T[..., 0]-T[..., 2], 2*T[..., 1])/(T[..., 0]+T[..., 2]+1e-6)); turn = .5*np.arctan2(at(2*T[..., 1]), at(T[..., 0]-T[..., 2]))
        e = q[near[i]]-q[i][:, None]; on = (share[near[i], k] > .03)[..., None]; X = np.stack([(e*c[i][:, None]).sum(2) for c in (a, b)], 2)*on; U = (u[near[i]]-u[i][:, None])*on      # how the picture lies on the surface there
        J = np.linalg.solve(np.einsum("nki,nkj->nij", X, X)+1e-4*np.eye(2), np.einsum("nki,nkj->nij", X, U)); good = np.abs(np.linalg.det(J)) > .08*s*s; c = np.einsum("nji,nj->ni", np.linalg.inv(np.where(good[:, None, None], J, np.eye(2))), np.stack((np.cos(turn), np.sin(turn)), 1)); return i, unit(c[:, :1]*a[i]+c[:, 1:]*b[i]), share[i, k], good*(.15+sure), lines, light
    G, lines, light, all_ = np.zeros((len(q), 3, 3)), *(np.zeros(len(q)) for _ in range(3))
    for i, way, w, sure, l, b_ in together(one, np.flatnonzero((share > .1).sum(0) > 50), 6): G[i] += (w*sure)[:, None, None]*np.einsum("ni,nj->nij", way, way); lines[i] += w*l; light[i] += w*b_; all_[i] += w
    w = np.exp(-(far/.3)**2); w /= w.sum(1, keepdims=True)
    for _ in range(3): G = (G[near]*w[..., None, None]).sum(1)
    way = np.linalg.eigh(G-9*np.einsum("ni,nj->nij", m, m))[1][..., 2]; return q, m, way, ((lines/np.maximum(all_, 1e-6))[near]*w).sum(1), light/np.maximum(all_, 1e-6), all_ > .5


class Scalp:
    """The painted hair of a figure: its places, how it runs there and how far each lies from bare skin."""

    def __init__(self, d, coats, face):
        self.d = d; own = np.arange(int(d["skin"])); head = own[(d["piece"] == 0) & (d["p"][own, 2] > face[:, 2].min()-6) & (d["seen"]["own"][own, 0, 0] != -127)]; self.many = 0
        if len(head) < 2000: return
        q, m, way, lines, light, known = shown(d, coats, head); eye, brow, low = (face[named(*n)] for n in (("eye",), ("brow",), ("nose", "middle", "lips", "mouth")))
        shut = cKDTree(np.concatenate([a+(b-a)*t for part in ("left_brow", "right_brow", "left_eye", "right_eye") for f in [face[named(part)]] for a, b in zip(f, np.roll(f, -1, 0)) for t in np.linspace(0, 1, 9)[:, None]]).reshape(-1, 3)); mid = face[:, 0].mean()
        plain = (shut.query(q, workers=hands())[0] < .55) | (np.abs(q[:, 0]-mid) < np.abs(eye[:, 0]-mid).max()+.4) & (q[:, 1] < eye[:, 1].max()+1) & (q[:, 2] < brow[:, 2].min()) | (cKDTree(low).query(q, workers=hands())[0] < 2.5)      # a brow and lashes are lines too
        c = np.maximum(d["colour"][head].astype(float), 1e-4); tone = np.log(c+.002); tone -= tone.mean(1, keepdims=True); top = np.where(known, q[:, 2], -1).argmax(); crown = known & (lines > .75) & (np.linalg.norm(q-q[top], axis=1) < 6)
        if not crown.any(): return
        near = cKDTree(q).query(q, 14, workers=hands())[1]; bright = c.mean(1); odd = np.linalg.norm(tone-np.median(tone[crown], 0), axis=1)*bright/(bright+.01); odd = known & (np.median(odd[near], 1) > .5); plain |= cKDTree(q[odd]).query(q, distance_upper_bound=.3, workers=hands())[0] < .3 if odd.any() else False      # a flower, a clip, a collar or skin has another hue than the hair on the crown
        hair = (lines > .75) & known & ~plain; e = cKDTree(q).query_pairs(.24, output_type="ndarray"); e = e[hair[e].all(1)]; name = connected_components(csr_matrix((np.ones(len(e)), e.T), (len(q),)*2), directed=False)[1]; near = np.flatnonzero(hair & (np.linalg.norm(q-q[top], axis=1) < 2))
        if not len(near): return      # a hat, or a bare head
        hair &= name == np.bincount(name[near]).argmax()
        skin = known & (plain | (lines < .5)); e = cKDTree(q).query_pairs(.24, output_type="ndarray"); e = e[skin[e].all(1)]; name = connected_components(csr_matrix((np.ones(len(e)), e.T), (len(q),)*2), directed=False)[1]; skin &= plain | (np.bincount(name, skin)[name] > .02*len(q))
        hair |= known & (cKDTree(q[skin]).query(q, workers=hands())[0] > 1.5) & (cKDTree(q[hair]).query(q, workers=hands())[0] < .9) if skin.any() else False      # a crease or a smooth lock in the middle of it is hair too
        look = hair.copy(); core = hair & (cKDTree(q[known & ~hair]).query(q, workers=hands())[0] > .7)
        if not core.any(): return
        hair &= cKDTree(q[core]).query(q, distance_upper_bound=.8, workers=hands())[0] < .8      # toward bare skin the picture already runs out into single hairs, finer than any that could grow over them: those stay as they are
        lobes = ears(d, eye[:, 1].mean())
        for ear in lobes: hair &= cKDTree(ear).query(q, distance_upper_bound=.6, workers=hands())[0] > .6      # no hair grows out of an ear, nor out of the fold behind it
        dim = np.log(np.maximum(d["colour"][head].astype(float), .01)); far = cKDTree(q[known & ~hair]).query(q[hair], workers=hands())[0] > 1.5; own, skin = (np.median(dim[i], 0) if len(i) else np.zeros(3) for i in (np.flatnonzero(hair)[far], np.flatnonzero(known & ~hair))); apart = np.linalg.norm(own-skin)
        if apart > 1.8: hair &= (dim-skin) @ (own-skin) > .4*apart**2      # dark hair on light skin: what has the colour of the skin is skin
        self.many = int(hair.sum())
        if self.many < 2000: return
        self.on, self.p, self.n, self.way, self.light = head[hair], q[hair], m[hair], way[hair], light[hair]; self.tree = cKDTree(self.p); self.bare, self.bald = cKDTree(q[~hair & known]), m[~hair & known]; self.edge = self.bare.query(self.p, workers=hands())[0]; self.brow = brow[:, 2].mean(); near = cKDTree(self.p[::9]).query(self.p, 60, workers=hands())[1]*9; self.even = smooth(.72, .9, np.linalg.eigvalsh(np.einsum("nki,nkj->nij", self.way[near], self.way[near])/60)[:, 2])      # nought in a braid, where strands cross and the picture says more than any lock over it
        self.fold, self.rim, self.pale = head[:0], np.zeros(0, "i1"), np.zeros(0)
        if lobes:      # an outline shines against the backdrop, but where the hair turns in behind an ear or over a temple there is no backdrop, only head
            i = np.flatnonzero(look); far = cKDTree(np.concatenate(lobes)).query(q[i], workers=hands())[0]; i, far = i[far < 6.5], far[far < 6.5]; deep = self.edge > 1.2; gap, k = cKDTree(q).query(q[i], 60, distance_upper_bound=.9, workers=hands()); on = np.isfinite(gap) & (gap > .1); k = np.minimum(k, len(q)-1)
            bend = (((m[k]-m[i][:, None])*(q[k]-q[i][:, None])).sum(2)/np.maximum(gap, .1)**2*on).sum(1)/np.maximum(on.sum(1), 1); gap, k = cKDTree(q[i]).query(q[i], 40, distance_upper_bound=.7, workers=hands()); ridge = np.where(np.isfinite(gap), smooth(.25, .6, np.r_[bend, 0][k])*(1-smooth(.25, .7, np.minimum(gap, 9))), 0).max(1); much = ridge*(1-smooth(4.5, 6.5, far)); e = cKDTree(q[i]).query_pairs(.24, output_type="ndarray"); e = e[(much[e] > .3).all(1)]; name = connected_components(csr_matrix((np.ones(len(e)), e.T), (len(i),)*2), False)[1]; big = np.flatnonzero(np.bincount(name)[name] > 150); much *= cKDTree(q[i][big]).query(q[i], distance_upper_bound=.6, workers=hands())[0] < .6 if len(big) else 0; i, much = i[much > .02], much[much > .02]
            if len(i) and deep.sum() > 60: self.fold = head[i]; was = d["seen"]["own"][self.fold, 0, 3].astype(float); self.rim = np.round(np.minimum(was, was*(1-much)-100*much)).astype("i1"); tone = d["colour"][self.fold].mean(1); like = np.median(d["colour"][self.on[deep]].mean(1)[cKDTree(self.p[deep]).query(q[i], 60, workers=hands())[1]], 1); self.pale = 1-much*(1-np.minimum(1, 1.1*like/np.maximum(tone, 1e-4)))
        self.stands(q, m, known & ~hair & (np.linalg.norm(q-face.mean(0), axis=1) > 7), head)
        self.full = float(np.clip(self.light.std()/.06-1, .15, 1))      # sleek hair shows little light and dark, and lies close
        hue = d["colour"][self.on].astype(float); w = np.minimum(1, .25/np.maximum(hue.mean(1), 1e-3))[:, None]; hue = hue/np.maximum(hue.sum(1, keepdims=True), 1e-4); some = np.arange(0, len(hue), 5); j = cKDTree(self.p[some]).query(self.p, 60, workers=hands())[1]; self.hue = unit((hue[some][j]*w[some][j]).sum(1)); tone = d["colour"][self.on].mean(1); self.tone, self.mean = tone, np.median(tone[some][j], 1); self.calm = np.minimum(1, 1.4*self.mean/np.maximum(tone, 1e-4))      # what lies beside an outline is paler and lighter than the hair is

    def stands(self, q, m, other, head):
        """What the light says of depth where strands cross: one that lies on top is light along its middle, and dark is where it dives under the next. And a flower or a clip in the hair stands off it."""
        was = self.p.copy(); far, near = self.tree.query(self.p, 24, workers=hands()); w = np.exp(-(far/.22)**2); w /= w.sum(1, keepdims=True); on = 1-(self.even[near]*w).sum(1); high = np.clip(self.light/max(2*self.light.std(), .02), -1, 1)
        for _ in range(3): high = (high[near]*w).sum(1); on = (on[near]*w).sum(1)
        high *= (.05+.42*on)*smooth(.1, .9, self.edge); self.p = self.p+self.n*high[:, None]; self.relief(near, w); self.tree = cKDTree(self.p); self.rise = (self.p-was).astype("f4")
        self.bloom, self.lift = head[:0], np.zeros((0, 3), "f4"); i = np.flatnonzero(other)
        if len(i) < 30: return
        e = cKDTree(q[i]).query_pairs(.24, output_type="ndarray"); name = connected_components(csr_matrix((np.ones(len(e)), e.T), (len(i),)*2), False)[1]; order = np.argsort(name, kind="stable")
        for k in np.split(order, np.flatnonzero(np.diff(name[order]))+1):
            x = q[i[k]]
            if len(k) < 30 or np.linalg.norm(np.ptp(x, axis=0)) > 9 or np.median(self.tree.query(x)[0]) > 1.2: continue
            rim = self.tree.query(x)[0]; self.bloom = np.r_[self.bloom, head[i[k]]]; self.lift = np.concatenate((self.lift, m[i[k]]*(.38*smooth(.12, .5, rim))[:, None])).astype("f4")

    def relief(self, near, w):
        """Which way the hair faces once it has depth."""
        e = self.p[near]-self.p[:, None]; C = np.einsum("nk,nki,nkj->nij", w, e, e); n = np.linalg.eigh(C+1e-5*np.eye(3))[1][..., 0]; n *= np.sign((n*self.n).sum(1, keepdims=True)+1e-9); self.n = unit(.35*self.n+.65*n)

    def at(self, x, many=6):
        """The hair round places: which of it, and how much each counts."""
        d, j = self.tree.query(x, many, workers=hands()); w = 1/(d+.04)**2; return d, j, w/w.sum(-1, keepdims=True)

    def under(self, x):
        """Places dropped onto the hair, the way it faces there, and what counts for how much."""
        flat = x.reshape(-1, 3); _, j, w = self.at(flat); m = unit((self.n[j]*w[..., None]).sum(1)); down = (((flat[:, None]-self.p[j])*self.n[j]).sum(2)*w).sum(1); return (flat-m*down[:, None]).reshape(x.shape), m.reshape(x.shape), j, w

    def along(self, start, reach, points, step=.25):
        """Lines from places both ways along the hair, until it ends or turns: `points` of each evenly apart, and how long it is."""
        half = []
        for sign in (-1, 1):
            x = start.copy(); v = self.way[self.tree.query(x)[1]]*sign; live = np.ones(len(x), bool); path = [x.copy()]
            for _ in range(int(reach/2/step)):
                if len(k := np.flatnonzero(live)):
                    _, j, w = self.at(x[k]); f = self.way[j]; f = f*np.sign((f*v[k, None]).sum(2, keepdims=True)+1e-9); u = unit(.75*unit((f*w[..., None]).sum(1))+.25*v[k]); d, *_ = self.at(x[k]+u*step); q = self.under(x[k]+u*step)[0]
                    ok = (d[:, 0] < .35) & ((u*v[k]).sum(1) > .8) & ((unit(q-x[k])*u).sum(1) > .75); live[k[~ok]] = False; k = k[ok]; x[k] = q[ok]; v[k] = u[ok]
                path.append(x.copy())
            half.append(np.stack(path, 1))
        line = np.concatenate((half[0][:, :0:-1], half[1]), 1); s = np.concatenate((np.zeros((len(line), 1)), np.cumsum(np.linalg.norm(np.diff(line, axis=1), axis=2), 1)), 1); t = np.linspace(0, 1, points); out = np.empty((len(line), points, 3))
        for i, (l, a) in enumerate(zip(line, s)):
            for c in range(3): out[i, :, c] = np.interp(t*a[-1], a, l[:, c])
        wide = max(1, points//12); return soft(np.pad(out, ((0, 0), (3*wide, 3*wide), (0, 0)), mode="reflect", reflect_type="odd"), wide, axis=1)[:, 3*wide:-3*wide], s[:, -1]

    def spread(self, lines, order, wide, most, over):
        """Which of these lines to keep, so that the hair is covered evenly."""
        had, keep = np.zeros(len(self.p)), []
        for r in order:
            if self.even[self.tree.query(lines[r])[1]].mean() < .7: continue
            if had[self.tree.query(lines[r])[1]].mean() > over: continue
            keep.append(r); [had.__setitem__(j, had[j]+1) for j in self.tree.query_ball_point(lines[r], wide[r]*.55)]
            if len(keep) >= most: break
        return np.array(keep, int), had

    def like(self, x, own, rng):
        """The hair near places that is as light as the locks that come out there. They were seen against the backdrop, so they count as no lighter than hair in the light."""
        some = np.arange(rng.integers(5), len(self.p), 5); far, j = cKDTree(self.p[some]).query(x, 200, workers=hands()); want = np.minimum(own, np.quantile(self.tone, .7)); return self.p[some[j[np.arange(len(x)), (np.abs(np.log(np.maximum(self.tone[some[j]], 1e-4)/np.maximum(want, 1e-4)[:, None]))+.08*far+4*np.linalg.norm(self.hue[some[j]]-np.median(self.hue, 0), axis=2)+rng.uniform(0, .25, far.shape)).argmin(1)]]]

    def worn(self, base, light):
        """What lies over places of the hair wears just what those wear, so much lighter."""
        flat, light = base.reshape(-1, 3), np.ravel(light); some = together(lambda b: self.dressed(flat[b], light[b]), batches(len(flat), 3000)); return tuple(np.concatenate(q) for q in zip(*some))

    def dressed(self, flat, light):
        _, j, w = self.at(flat); r = self.d["seen"][self.on[j]]; first = r["at"][:, :1].astype(float); off = r["at"]-first; ok = w[:, :, None, None]*(np.abs(off).max(-1, keepdims=True) < 1500); out = r[:, 0].copy(); out["at"] = np.clip(np.round(first[:, 0]+(off*ok).sum(1)/np.maximum(ok.sum(1), 1e-6)), 0, 65534)      # but never halfway between two places of a picture
        out["see"] = np.clip(np.round(out["see"]*(light*(self.calm[j]*(1.24-.24*smooth(.04, .16, self.tone[j]))*w).sum(1))[:, None]), 0, 255); out["see"] &= 254; near = self.on[j[:, 0]]; c = self.d["colour"][near]; hue = self.hue[j[:, 0]]; return out, near, (hue/hue.sum(1, keepdims=True)*c.sum(1, keepdims=True)).astype("f4")


def ears(d, eyes):
    """The points of each ear that is a thing of its own: tall, on one side of the head and well behind the eyes, as no part of a pair of glasses is."""
    first = len(d["p"])-int(d["rings"][3]); e = d["f"][(d["f"] >= first).all(1)]-first
    if not len(e): return []
    p = d["p"][first:]; name = connected_components(csr_matrix((np.ones(2*len(e)), (e[:, :2].ravel("F"), e[:, 1:].ravel("F"))), (len(p),)*2), False)[1]; order = np.argsort(name, kind="stable"); parts = np.split(p[order], np.flatnonzero(np.diff(name[order]))+1); return [q for q in parts if len(q) > 50 and np.ptp(q[:, 2]) > 3 and np.ptp(q[:, :2], axis=0).max() < 7 and q[:, 1].mean() > eyes+4]


def outward(v, n, f):
    """Corners in the order that shows them from outside."""
    back = (np.cross(v[f[:, 1]]-v[f[:, 0]], v[f[:, 2]]-v[f[:, 0]])*n[f[:, 0]]).sum(1) < 0; f[back] = f[back][:, ::-1]; return f


def locks(S, rng, wide=.46, lift=.17, dome=.34, points=28, across=9):
    """Broad locks that lie over one another, highest along their middle. They start on what the pictures show light."""
    n = len(S.p); order = np.argsort(-(S.light+rng.normal(0, .05, n))); w = np.exp(-3*np.arange(n)/n); some = order[np.sort(rng.choice(n, min(n, 12000), replace=False, p=w/w.sum()))]; line, long = S.along(S.p[some], 14., points); wide = np.clip(wide*np.exp(rng.normal(0, .5, len(some))), .1, .8)*(1-.45*smooth(.1, .6, -S.n[some, 1])*(1-smooth(2.5, 5.5, S.edge[some])))
    keep, had = S.spread(line, np.flatnonzero(long > 2.2), wide, 5000, 1.5)
    if not len(keep): return None, had
    line, long, wide = line[keep], long[keep], wide[keep]; R = len(line); t = np.linspace(0, 1, points); x = np.linspace(-1, 1, across); lift, dome = lift*S.full, dome*S.full; high = np.sqrt(1-x*x); line, m, j, w = S.under(line); edge = (S.edge[j]*w).sum(1).reshape(R, points); side = unit(np.cross(m, np.gradient(line, axis=1)))
    ends = np.minimum(1, np.minimum(t, 1-t)*long[:, None]/np.minimum(2.2, .35*long)[:, None])**.7; W = np.minimum(wide[:, None]*(.06+.94*ends), soft(np.maximum(edge-.15, 0), 2., axis=1)+.002); up = lift*rng.uniform(.1, 1, R)[:, None]*np.sin(np.pi*np.clip(t, .02, .98))**.6
    base, m, j, w = S.under(line[:, :, None]+side[:, :, None]*(W[..., None]*x)[..., None]); v = base+m*(up[..., None]*(.35+.65*high)+dome*W[..., None]*high-.07)[..., None]; n = unit(np.cross(np.gradient(v, axis=1), np.gradient(v, axis=2))); n *= np.sign((n*m).sum(-1, keepdims=True)+1e-9)
    i = np.arange(R*points*across).reshape(R, points, across); a, b, c, d = (q.ravel() for q in (i[:, :-1, :-1], i[:, 1:, :-1], i[:, :-1, 1:], i[:, 1:, 1:])); v, n = v.reshape(-1, 3), n.reshape(-1, 3); f = outward(v, n, np.concatenate((np.stack((a, b, c), 1), np.stack((c, b, d), 1))))
    light = (.5+.5*high)*(.72+.28*smooth(0, 1, up/lift))[..., None]*rng.uniform(.88, 1.12, R)[:, None, None]*np.clip(1+.35*(S.light[j]*w).sum(1), .4, 1.6).reshape(R, points, across)*1.16; return (v, n, f, *S.worn(base, light)), had


def threads(S, mid, one, two, r, base, light):
    """Single hairs: thin tubes along lines."""
    K, Q = mid.shape[:2]; turn = np.arange(3)*2*np.pi/3; ring = np.cos(turn)[:, None]*one[:, :, None]+np.sin(turn)[:, None]*two[:, :, None]; v = (mid[:, :, None]+ring*r[..., None, None]).reshape(-1, 3); n = ring.reshape(-1, 3); i = np.arange(K*Q*3).reshape(K, Q, 3); e = np.roll(i, -1, 2)
    a, b, c, d = (q.ravel() for q in (i[:, :-1], i[:, 1:], e[:, :-1], e[:, 1:])); return v, n, outward(v, n, np.concatenate((np.stack((a, b, c), 1), np.stack((c, b, d), 1)))), *S.worn(np.repeat(base[:, :, None], 3, 2), np.repeat(light[:, :, None], 3, 2))


def bundles(S, rng, where, count, each, wide, rise, thick, least, over, points=16):
    """Bundles of hairs that part where they come out of the head and run together to a point. The end nearer to bare skin hangs free, and where there is none it lies down into the hair."""
    k = np.flatnonzero(where); rise, thick = rise*S.full, thick*S.full
    if len(k) < 200: return None
    line, long = S.along(S.p[rng.choice(k, min(len(k), count*8), replace=False)], 16., points); order = np.argsort(-long*rng.uniform(.6, 1, len(long))); keep, _ = S.spread(line, order[long[order] > least], np.full(len(line), wide), count, over); line = line[keep]; R, t = len(line), np.linspace(0, 1, points)
    if not R: return None
    free = lambda x: np.minimum(S.bare.query(x)[0], 2)+.15*x[:, 2]; back = free(line[:, 0]) < free(line[:, -1]); line[back] = line[back][:, ::-1]; m = S.under(line)[1]; hang = 1-smooth(.5, 1.5, S.edge[S.tree.query(line[:, -1])[1]])[:, None, None]; side = unit(np.cross(m, np.gradient(line, axis=1))); wide = wide*np.exp(rng.normal(0, .3, R))
    x, y = rng.uniform(-1, 1, (2, R, each)); ends = 1-(1-rng.uniform(0, 1, (R, each, 1))**.6)*np.where(S.edge[S.tree.query(line[:, -1])[1]] < .6, .45, .2)[:, None, None]; low = (S.edge[S.tree.query(line[:, 0])[1]] < .6)[:, None, None]; first = low*.35*rng.uniform(0, 1, (R, each, 1))**1.5; ends = (first+(ends-first)*t)*(points-1); i = np.minimum(ends.astype(int), points-2); g = (ends-i)[..., None]; row = np.arange(R)[:, None, None]; at = lambda q: q[row, i]*(1-g)+q[row, i+1]*g; line, side = at(line), at(side)      # no two end at the same place, and before bare skin they thin out
    open_ = (.4+.6*smooth(0, .25, t))*(1-.93*hang*t**3); twist = .35*np.sin(np.pi*t*rng.uniform(.5, 1.2, (R, 1, 1))+rng.uniform(0, 6, (R, 1, 1))); base, m, *_ = S.under(line+side*((x[..., None]+.3*twist)*open_*wide[:, None, None])[..., None])
    up = rise*rng.uniform(.45, 1.1, R)[:, None, None]*smooth(0, .4, t)*(1-(1-.55*hang)*smooth(.45, 1, t))+thick*(np.sqrt(1-x*x)*(.55+.45*y))[..., None]*np.sin(np.pi*(.06+.94*t)).clip(0)**.5+.03-.08*(1-hang)*smooth(.85, 1, t); mid = soft(base+m*up[..., None], .8, axis=2, mode="nearest"); K = R*each; flat = lambda q: q.reshape(K, points, 3)
    light = (rng.uniform(.8, 1.2, (R, each))*(.8+.2*y))[..., None]*(1-.35*(1-smooth(0, .3, t)))*1.12; return threads(S, flat(mid), flat(m), flat(side), np.repeat(.019*(1-t**5)*np.where(low[:, 0], smooth(-.05, .3, t), 1)+.002, each, 0)*np.exp(rng.normal(0, .2, (K, 1))), flat(base), light.reshape(K, points))


def single(S, rng, count, off, points=20):
    """Hairs by themselves: most lie on the locks, and `off` of them stand off in long arcs."""
    line, long = S.along(S.p[rng.integers(0, len(S.p), count)], 14., points); ok = long > 3
    if not ok.any(): return None
    free = (np.arange(count) < off)[ok]; line, m, j, w = S.under(line[ok]); K, t = len(line), np.linspace(0, 1, points); edge = (S.edge[j]*w).sum(1).reshape(K, points); side = unit(np.cross(m, np.gradient(line, axis=1)))
    up = S.full*np.where(free, rng.uniform(.03, .08, K)*long[ok], rng.uniform(0, .16, K))[:, None]*np.sin(np.pi*t*rng.uniform(.75, 1, (K, 1)))+.15*smooth(0, .12, t)*smooth(0, .12, 1-t)*smooth(0, 1.2, edge); bow = (rng.normal(0, 1, K)*np.where(free, .035*long[ok], .12))[:, None]*np.sin(np.pi*t); mid = soft(line+m*up[..., None]+side*bow[..., None], 1.5, axis=1, mode="nearest")
    return threads(S, mid, m, side, np.tile(.013*np.sin(np.pi*(.06+.93*t))**.5+.002, (K, 1)), line, np.tile(rng.uniform(.85, 1.25, (K, 1)), (1, points)))


def fringe(S, rng, count, points=8):
    """The hair along bare skin: short and fine, out of the skin itself, thinner and paler the further out it stands, no two rooted at the same distance."""
    k = np.flatnonzero((S.edge < .9) & (S.n[:, 2] > -.5))
    if len(k) < 100: return None
    k = k[rng.integers(0, len(k), count)]; x, n = S.p[k], S.n[k]; far, j = S.bare.query(x); skin = S.bare.data[j]; into = unit(x-skin+1e-6*n); way = S.way[k]; way = way*np.sign((way*into).sum(1, keepdims=True)+1e-9); ok = (way*into).sum(1) > -.2; x, n, way, into, skin, far = (v[ok] for v in (x, n, way, into, skin, far)); K = len(x); t = np.linspace(0, 1, points)
    out = np.abs(rng.normal(0, .38, K)); start = skin-into*out[:, None]; low = S.bare.query(start, 6)[1]; start = S.bare.data[low].mean(1); long = rng.uniform(.8, 2.6, K)*np.exp(-out); go = unit(way+.35*into+rng.normal(0, .16, (K, 3))); go = unit(go-n*(go*n).sum(1, keepdims=True)); line = start[:, None]+go[:, None]*(long[:, None]*t)[..., None]+into[:, None]*(.12*long[:, None]*t*t)[..., None]
    flat = line.reshape(-1, 3); all_ = cKDTree(np.concatenate((S.p, S.bare.data))); body = np.concatenate((S.p, S.bare.data)); face = np.concatenate((S.n, S.bald)); j = all_.query(flat, 5, workers=hands())[1]; m = unit(face[j].mean(1)); flat = flat-m*((flat-body[j].mean(1))*m).sum(1, keepdims=True); m = m.reshape(K, points, 3); mid = flat.reshape(K, points, 3)+m*(.015+.10*np.sin(np.pi*.8*t))[None, :, None]; mid = soft(mid, .8, axis=1, mode="nearest"); side = unit(np.cross(m, np.gradient(mid, axis=1)))
    inner = S.p[S.edge > .8]; base = np.repeat(inner[cKDTree(inner).query(start, 12)[1][np.arange(K), rng.integers(0, 12, K)]][:, None], points, 1); return threads(S, mid, m, side, np.tile(.0085*(1-t**3)+.0015, (K, 1))*rng.uniform(.6, 1.1, (K, 1))*np.exp(-.5*out)[:, None], base, np.tile(rng.uniform(.8, 1.25, (K, 1)), (1, points)))


def parted(x, name, first, many, one, rng):
    """Hairs that hang together in a lock, as hairs do: they leave its middle and come back to it, run out one after another, and each catches its own light."""
    to, light = x.copy(), np.ones(len(x))
    for k in np.unique(one):
        some = np.flatnonzero((one == k) & (many % 3 == 0) & (many > 9))
        if len(some) < 6: continue
        t = np.linspace(0, 1, 40); lines = [x[first[h]:first[h]+many[h]].reshape(-1, 3, 3).mean(1) for h in some]; L = np.stack([np.stack([np.interp(t, np.linspace(0, 1, len(l)), l[:, c]) for c in range(3)], 1) for l in lines]); C = L.mean(0); way = unit(np.gradient(C, axis=0)); a = unit(np.cross(way, [0, 0, 1.])+1e-6); b = np.cross(way, a); long = np.linalg.norm(np.diff(C, axis=0), axis=1).sum(); clump = rng.integers(0, 4, len(some)); of = rng.normal(0, 1, (4, 2)); wave = rng.uniform(0, 6.3, 4); bend = np.linalg.norm(np.gradient(way, axis=0), axis=1); shine = np.exp(-((t-t[2+np.argmax(bend[2:-2])])/.16)**2)
        for h, l, q in zip(some, L, clump):
            r = rng.normal(0, 1, 2); e = rng.uniform(.5, 1)**.7; wide = .03+.13*np.sin(np.pi*np.minimum(t*1.15, 1))+.10*t; o = of[q]*(.55*smooth(.25, 1, t)*wide*(1+.5*np.sin(5*t+wave[q])))[:, None]*1.6+r*(.55*wide)[:, None]; new = .75*l+.25*C+a*o[:, :1]+b*o[:, 1:]*.8; new[:, :] += (l[0]-new[0])*(1-smooth(0, .12, t))[:, None]
            i = np.arange(first[h], first[h]+many[h]); ring = x[i].reshape(-1, 3, 3); u = np.linspace(0, 1, len(ring)); mid = np.stack([np.interp(u*e, t, new[:, c]) for c in range(3)], 1); to[i] = (mid[:, None]+unit(ring-ring.mean(1)[:, None])*(.0125*(1-u**3)+.0015)[:, None, None]).reshape(-1, 3); light[i] = np.repeat(np.exp(rng.normal(0, .28))*(.62+.38*smooth(0, .25, u*e))*(1+.55*np.interp(u*e, t, shine)), 3)
    return to, light


def grown(d, coats, face, seed=3):
    """All the hair of a figure as worn.npz has it: what comes to it, and how light the painted hair below is then. None where the pictures show no hair."""
    S = Scalp(d, coats, face)
    if S.many < 2000: return None
    rng = np.random.default_rng(seed); first, had = locks(S, rng); front = (S.n[:, 1] < -.17) & (S.edge < 5) & (S.p[:, 2] > S.brow-1); parts = [first, bundles(S, rng, front, 300, 34, .34, .7, .16, 3., 2.6), bundles(S, rng, ~front, 420, 20, .36, .22, .12, 4., 1.2), single(S, rng, 1500, int(160*S.full)), fringe(S, rng, 2600)]; parts = [q for q in parts if q]
    if not parts: return None
    start = np.cumsum([0, *(len(q[0]) for q in parts)]); see = d["seen"]["see"][S.on]; see = np.round(see*(1-.58*smooth(0, 2, had)*smooth(.1, .9, S.edge))[:, None]).astype("u1")
    first, last = int(d["skin"]), len(d["p"])-int(d["rings"][3]); loose = np.arange(first, last); lock = None
    if len(loose):                                                     # the locks that stand off were seen against the backdrop, too pale: each hair of one is of the hair it comes out of
        e = d["f"][((d["f"] >= first) & (d["f"] < last)).all(1)]-first; name = connected_components(csr_matrix((np.ones(2*len(e)), (e[:, :2].ravel("F"), e[:, 1:].ravel("F"))), (len(loose),)*2), False)[1]; many = np.bincount(name); spot = S.like(np.stack([np.bincount(name, d["p"][loose, a]) for a in range(3)], 1)/many[:, None], np.bincount(name, d["colour"][loose].mean(1))/many, rng); t = (np.arange(len(loose))-np.unique(name, return_index=True)[1][name])/many[name]; lock = S.worn(spot[name], (rng.uniform(.75, 1.15, len(many)))[name]*(.7+.3*smooth(.1, .6, t))); dip = (.55*(1-smooth(0, .4, t))*(1-smooth(.5, 1.5, S.tree.query(d["p"][loose])[0])))[:, None]*S.under(d["p"][loose].astype(float))[1]      # and its root lies under the hair that has grown there
        x = d["p"][loose].astype(float); root = np.stack([np.bincount(name, x[:, a]*(t < .15)) for a in range(3)], 1)/np.bincount(name, t < .15)[:, None]; at, m, j, _ = S.under(root); one = connected_components(cKDTree(root).sparse_distance_matrix(cKDTree(root), .6), False)[1]
        deep = np.array([np.quantile((S.p[q]-S.p[k]) @ m, .9) if len(q) else 0. for q, k, m in zip(S.tree.query_ball_point(root, 2.), j[:, 0], m)]); off = np.zeros(one.max()+1); np.maximum.at(off, one[name], S.tree.query(x, workers=hands())[0]); gone = (((np.bincount(one, deep)/np.bincount(one)) > .12) & (off < 2.6))[one][name]; dip[gone] = (x-(at-.6*m)[name])[gone]      # one that comes out of a crease and stays by the hair never stood off an outline: it lies under the hair whole
        first_ = np.r_[0, np.cumsum(many)[:-1]]; to, shade = parted(x, name, first_, many, one, rng); free = ~gone; dip[free] += (x-to)[free]
        fine = (S.edge[j[:, 0]] > 1.2) & (many % 3 == 0) & (many > 9) & ~np.isin(np.arange(len(many)), name[gone])      # deep in the hair no lock stands up by itself: a few single hairs do, each to its own length and to a point. Beside bare skin a lock hangs as it is
        few = np.zeros(len(many), bool)
        for k in np.unique(one[fine]): h = np.flatnonzero((one == k) & fine); few[rng.choice(h, min(len(h), max(5, len(h)//5)), replace=False)] = True
        for h in np.flatnonzero(fine):
            i = np.arange(first_[h], first_[h]+many[h])
            if not few[h]: dip[i] = x[i]-(at-.6*m)[h]; continue
            ring = x[i].reshape(-1, 3, 3); line = ring.mean(1); a = np.linspace(0, 1, len(line)); to = a*rng.uniform(.5, 1); new = np.stack([np.interp(to, a, line[:, c]) for c in range(3)], 1); dip[i] = x[i]-(new[:, None]+unit(ring-line[:, None])*(.016*(1-a**2.5)+.002)[:, None, None]).reshape(-1, 3)
        now = x-dip; root = np.stack([np.bincount(name, now[:, a]*(t < .15)) for a in range(3)], 1)/np.bincount(name, t < .15)[:, None]; far = S.tree.query(root)[0]; n_ = one.max()+1; off = np.bincount(one, far, n_)/np.bincount(one, minlength=n_)      # one whose root hangs in the air beside an ear is led back up to the hair behind it that it comes from, and is not there where none is near
        for k in np.flatnonzero(off > .8): h = np.flatnonzero(one == k); mid = root[h].mean(0); up = np.flatnonzero((S.p[:, 1] > mid[1]) & (S.p[:, 2] > mid[2]-.5) & (S.p[:, 0]*mid[0] > 0)); i = np.flatnonzero(one[name] == k); j_ = up[np.linalg.norm(S.p[up]-mid, axis=1).argmin()] if len(up) else None; dip[i] += (mid-(S.p[j_]-.3*S.n[j_]))*(1-smooth(0, .75, t[i]))[:, None] if j_ is not None and np.linalg.norm(S.p[j_]-mid) < 4.5 else x[i]-dip[i]-(at-.6*m)[name[i]]
        lock[0]["see"] = np.clip(np.round(lock[0]["see"]*np.where(free, shade, 1)[:, None]), 0, 254).astype("u1") & 254
        if fine.any(): own = S.worn(np.where(fine[:, None], at, spot)[name], np.where(fine, rng.uniform(.85, 1.2, len(many)), 1.)[name]); i = fine[name]; lock[0][i], lock[2][i] = own[0][i], own[2][i]
    out = {k: np.concatenate([q[i] for q in parts]) for i, k in ((0, "p"), (1, "n"), (3, "seen"), (4, "near"), (5, "colour"))}; out.update(f=np.concatenate([q[2]+a for q, a in zip(parts, start)]).astype("u4"), on=S.on, see=see, fold=S.fold, rim=S.rim, pale=S.pale.astype("f4"), rise=S.rise, faces=np.round(S.n*127).astype("i1"), bloom=S.bloom, lift=S.lift); out.update(loose=loose, lock=lock[0], hue=lock[2], dip=dip.astype("f2")) if lock else None; return out


def whose(d):
    """For which figure hair was grown: the very points it has, for a face that learns another look gets more of them."""
    return f"{VERSION} {d['key']} {len(d['f'])} {crc32(np.ascontiguousarray(d['p']))}"


def kept(here, code):
    """The hair that was grown for just this figure, or None. What an older Ashen grew stays as it was: someone may have come to like it."""
    try:
        with np.load(here/"mane.npz") as z: return {k: z[k] for k in z.files} if str(z["key"]).partition(" ")[2] == code.partition(" ")[2] else None
    except (OSError, EOFError, ValueError, KeyError, BadZipFile): return None      # none yet, or cut off while it was written


def spots(here, d):
    """The marks of the face as places on the figure, from the picture that looks at it most squarely."""
    from .overlay import View
    if not (here/"overlay.npz").is_file(): return None
    with np.load(here/"overlay.npz") as z: names = json.loads(str(z["names"])); marks = json.loads(str(z["marks"])); views = {n: View(v, float(f), m) for n, v, f, m in zip(names, z["v"], z["far"], z["mid"])}
    marks = {n: np.array(q) for n, q in marks.items() if n in views and len(q) == len(PART)}
    if not marks: return None
    front = min(marks, key=lambda n: views[n].eye[1]); v = views[front]; own = np.flatnonzero(d["piece"] == 0); p, n = d["p"][own].astype(float), d["n"][own]; p = p[(n @ v.eye > .1) & (p[:, 2] > float(d["chin"])-4)]
    if len(p) < 100: return None
    near = cKDTree(v(p)).query(marks[front], 12)[1]; return p[near[np.arange(len(near)), (p[near] @ v.eye).argmax(1)]]


def grow(here, wish=None, tell=lambda *a: None):
    """Grow the hair of the figure kept in a folder, once for what it wears. No figure changes until someone wishes for it. True when something changed."""
    from .shared import whole
    file = here/"mane.npz"
    with np.load(here/"worn.npz") as z: d = {k: z[k] for k in ("key", "p", "n", "f", "colour", "seen", "start", "piece", "skin", "rings", "chin")}; key = whose(d)
    if not wish: was = file.is_file(); file.unlink(missing_ok=True); return was
    if kept(here, key): return False
    face = spots(here, d) if np.isfinite(d["chin"]) else None; made = grown(d, together(lambda p: np.asarray(Image.open(p)), sorted(here.glob("coat-*.png"))), face) if face is not None else None
    if made is None: was = file.is_file(); file.unlink(missing_ok=True); return was
    seen = made.pop("seen"); lock = made.pop("lock", None); at = np.flatnonzero(lent(seen, made["f"]).ravel()); made["p"], made["n"] = made["p"].astype("f4"), np.round(made["n"]*127).astype("i1"); tell("hair", len(made["p"]), "points", len(made["f"]), "facets")
    if lock is not None: e = d["f"][(d["f"] >= made["loose"][0]).all(1) & (d["f"] <= made["loose"][-1]).all(1)]-made["loose"][0]; j = np.flatnonzero(lent(lock, e).ravel()); made["locks"], made["lock"] = j.astype("u4"), lock.ravel()[j]
    with whole(file) as new: np.savez(new, key=key, many=len(seen), wears=at.astype("u4"), worn=seen.ravel()[at], **made)
    return True


def lent(seen, f):
    """Which pictures a corner has to know its place on: all that some corner beside it wears."""
    has = seen["face"] > 0; out = has.copy()
    for a, b in ((0, 1), (1, 2), (2, 0)): np.logical_or.at(out, f[:, a], has[f[:, b]]); np.logical_or.at(out, f[:, b], has[f[:, a]])
    return out


def worn(here, d):
    """What a figure wears with its hair on, or just as it is where none was grown for it. The hair comes last, so nothing before it changes its number."""
    if not (here/"mane.npz").is_file(): return d
    d = {k: d[k] for k in d}; m = kept(here, whose(d))
    if m is None: return d
    if len(fold := m.get("fold", ())): d["seen"] = d["seen"].copy(); d["seen"]["own"][fold, 0, 3] = m["rim"]
    near, low = m["near"], d["seen"]; first = len(low); seen = np.zeros((first+len(near), low.shape[1]), low.dtype); seen[:first] = low; new = seen[first:]; new.reshape(-1)[m["wears"]] = m["worn"]; new["own"] = low["own"][near]; new["own"][:, 0, 3] = np.maximum(new["own"][:, 0, 3].astype(int)-20, -127); seen["see"][m["on"]] = m["see"] & 254 | low["see"][m["on"]] & 1; tone = d["colour"].copy()
    if len(fold): one = seen["see"][fold]; seen["see"][fold] = np.round(one*m["pale"][:, None]).astype("u1") & 254 | one & 1
    if "rise" in m: d["p"], d["n"] = d["p"].copy(), d["n"].copy(); d["p"][m["on"]] += m["rise"]; d["n"][m["on"]] = m["faces"].astype("f4")/127; d["p"][m["bloom"]] += m["lift"]
    if "loose" in m: at = m["loose"]; own = low["own"][at]; own[:, 0, :3] = 0; own[:, 0, 3] = np.maximum(own[:, 0, 3].astype(int)-20, -127); lock = np.zeros((len(at), low.shape[1]), low.dtype); lock.ravel()[m["locks"]] = m["lock"]; lock["own"] = own; seen[at] = lock; tone[at] = m["hue"]; d["p"] = d["p"].copy(); d["p"][at] -= m["dip"]
    d.update(seen=seen, p=np.concatenate((d["p"], m["p"])), n=np.concatenate((d["n"], m["n"].astype("f4")/127)), colour=np.concatenate((tone, m["colour"])), bind=np.concatenate((d["bind"], d["bind"][near])), f=np.concatenate((d["f"], m["f"]+np.uint32(first))), mane=len(near))
    if "tags" in d: d["tags"] = np.concatenate((d["tags"], d["tags"][near]))
    return d
