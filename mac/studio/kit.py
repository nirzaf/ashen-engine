"""What someone carries, as things of their own: a pouch, a holster, a box on a belt.

The outlines of many pictures hold a body and what hangs on it as one swollen thing. Say where a thing
is, by the four corners of its face in two or three pictures, and it becomes a solid with a face, sides
and edges, the body below it is as slim as it is, and each is painted by what shows it."""
from __future__ import annotations
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull, cKDTree
from scipy.spatial.transform import Rotation
from .schema import Problem
from .bones import smooth
from .crew import hands

FIRST = 10                                                               # the number its first thing has among the pieces of a figure


class Thing:
    """One row: `seen` has the outline of its face in each picture, as shares of the picture and the same corners in the same order, `deep` how thick it is in centimetres, `on` what it sits on, and `faces` the side it looks to in degrees, 0 to the front and 90 to its right."""

    def __init__(self, row, pictures, views, field, base=None):
        self.name, self.deep, self.round, self.base = row.get("name", "thing"), float(row.get("deep", 2.5)), float(row.get("round", .5)), base; self.marked = {k: np.array(m, float)*[pictures[k].wide, pictures[k].tall] for k, m in row["seen"].items() if k in views}
        if not self.marked: raise ValueError(f"None of the pictures that show {self.name} is in this figure.")
        keys = list(self.marked); size = {k: np.exp(views[k].v[3]) for k in keys}; rays = {k: views[k].line(m) for k, m in self.marked.items()}; lines = [(a.mean(0), (w := np.mean(d, 0))/np.linalg.norm(w)) for a, d in rays.values()]
        if len(lines) > 1: M = [np.eye(3)-np.outer(d, d) for _, d in lines]; c = np.linalg.solve(sum(M)+1e-6*np.eye(3), sum(m @ a for m, (a, _) in zip(M, lines)))
        else: a, d = lines[0]; T = np.arange(0, np.linalg.norm(a-views[keys[0]].mid)+40, .25); c = a+d*T[(field((a+d*T[:, None]).astype("f4")) < 0).argmax()]
        way = -np.mean([d for _, d in lines], 0); way /= np.linalg.norm(way); g = self.slope(field, c, 4.); out = base.turn[:, 2] if base else way if g @ way < .3 else g; said = row.get("faces", base.said if base else None); self.said = said
        if said is not None and not base: t = np.radians(float(said)); out = np.r_[np.array([-np.sin(t), -np.cos(t)])*np.sqrt(max(1-out[2]**2, .2)), out[2]]; out = out/np.linalg.norm(out)      # someone who looked knows better than corners that disagree
        up = np.array([0, 0, 1.])-out*out[2]; up /= np.linalg.norm(up); first = np.stack((np.cross(up, out), up, out), 1)
        say = [np.array([1. if said is None else max(float(views[k].eye @ out), .2)**1.5, 1.]) for k in keys]      # the one that sees it squarely says where round the body it sits, and each how high
        a, d = rays[keys[0]]; p = a+d*((c-a) @ out/(d @ out))[:, None]; n = len(p); start = (p-c) @ first[:, :2]
        def parts(x): return c+x[:3], Rotation.from_rotvec(x[3:6]).as_matrix() @ first, x[6:6+2*n].reshape(n, 2), x[6+2*n:].reshape(-1, 2)
        def miss(x):
            at, turn, rim, slid = parts(x); face = at+rim @ turn[:, :2].T; square = [(rim[0]+rim[2]-rim[1]-rim[3])/.4, [(np.linalg.norm(rim[0]-rim[2])-np.linalg.norm(rim[1]-rim[3]))/.4]] if n == 4 else []      # four corners are most likely square
            return np.concatenate([*((w*((pictures[k].on(views[k](face))-self.marked[k])/size[k]-s)).ravel()/.25 for k, s, w in zip(keys, slid, say)), (slid*say).ravel()/1.2, x[3:6]/(.01 if base else .03 if said is not None else .35), x[:3] @ first/[9, 9, 2.5], *square])
        x = least_squares(miss, np.r_[np.zeros(6), start.ravel(), np.zeros(2*len(keys))], loss="soft_l1").x; self.at, self.turn, self.rim, _ = parts(x); mid = (self.rim.max(0)+self.rim.min(0))/2; self.at = self.at+self.turn[:, :2] @ mid; self.rim = self.rim-mid; self.big = float(np.linalg.norm(self.rim, axis=1).max())
        spots = np.random.default_rng(1).uniform(self.rim.min(0), self.rim.max(0), (400, 2)); spots = spots[self.edge(spots) < 0]; high = float(base.own(self.at[None])[0, 2]-self.deep if base else np.median(field((self.at-self.deep*self.turn[:, 2]+spots @ self.turn[:, :2].T).astype("f4")).clip(-3, 3))+.3); self.at = self.at-(high if base else max(high, 0))*self.turn[:, 2]      # it touches what it hangs on
        self.face = self.at+self.rim @ self.turn[:, :2].T; off = {k: self.marked[k]-pictures[k].on(views[k](self.face)) for k in keys}; self.off = {k: np.linalg.lstsq(np.c_[self.rim, np.ones(n)], e, rcond=None)[0] for k, e in off.items()}; self.best = max(keys, key=lambda k: views[k].eye @ self.turn[:, 2]); self.miss = {k: round(float(np.linalg.norm(e/size[k], axis=1).mean()), 2) for k, e in off.items()}

    def found(self, k, view, q, by, reach=4.):
        """Look for it in a picture nobody marked, near where it should be, by what its face looks like. How well that went, 1 at best."""
        if view.eye @ self.turn[:, 2] < .35: return 0.
        v, w = by; size = np.exp(view.v[3]); g = np.stack(np.meshgrid(*[np.linspace(a, b, 28) for a, b in zip(self.rim.min(0)-.4, self.rim.max(0)+.4)]), -1).reshape(-1, 2); g = g[self.edge(g) < .4]; p = self.at+g @ self.turn[:, :2].T
        look = lambda q, u, s: map_coordinates(gaussian_filter(q.rgb.mean(2), .12*s), [u[..., 1]-.5, u[..., 0]-.5], order=1, mode="nearest"); a = look(w, w.on(v(p))+self.shown(self.best, p), np.exp(v.v[3])); a = (a-a.mean())/max(a.std(), 1e-6); u = q.on(view(p)); at, best = np.zeros(2), 0.
        for step, far in ((.25, reach), (.08, .25)):
            t = np.arange(-far, far+.01, step); m = at+np.stack(np.meshgrid(t, t), -1).reshape(-1, 2); b = look(q, u+size*m[:, None], size); b = b-b.mean(1, keepdims=True); c = (b @ a)/len(a)/np.maximum(b.std(1), .01); at, best = m[c.argmax()], float(c.max())
        if best > .62: self.off[k] = np.array([[0, 0], [0, 0], size*at])
        return best

    @staticmethod
    def slope(field, c, r):
        p = c+r*np.random.default_rng(0).normal(size=(600, 3)); f = field(p.astype("f4")).clip(-3, 3); g = np.linalg.lstsq(np.c_[p-c, np.ones(len(p))], f, rcond=None)[0][:3]; return g/max(np.linalg.norm(g), 1e-6)

    def own(self, p): return (np.asarray(p)-self.at) @ self.turn           # across, up, and out from its face

    def edge(self, q):
        """How far places on the plane of its face lie outside its outline."""
        far, inside = np.full(len(q), 1e9), np.zeros(len(q), bool)
        for a, b in zip(self.rim, np.roll(self.rim, -1, 0)):
            e, w = b-a, q-a; far = np.minimum(far, np.linalg.norm(w-np.clip(w @ e/(e @ e), 0, 1)[:, None]*e, axis=1)); inside ^= ((a[1] > q[:, 1]) != (b[1] > q[:, 1])) & (q[:, 0] < e[0]*(q[:, 1]-a[1])/(e[1] if e[1] else 1e-9)+a[0])
        return np.where(inside, -far, far)

    def __call__(self, p):
        q = self.own(p); r = min(self.round, .45*self.deep); near = np.flatnonzero(np.abs(q).max(1) < self.big+self.deep+3); out = np.full(len(q), 9.); q = q[near]; d = np.stack((self.edge(q[:, :2]), np.abs(q[:, 2]+self.deep/2)-self.deep/2), 1)+r; out[near] = np.linalg.norm(np.maximum(d, 0), axis=1)+np.minimum(d.max(1), 0)-r; return out

    def under(self, p, give=.25):
        """How far places stand out over what the back of it lies on. Away from it the body may rise again, in one sweep."""
        q = self.own(p); out = np.full(len(q), -99.); i = np.flatnonzero((np.abs(q[:, :2]).max(1) < self.big+12) & (q[:, 2] < 8)); far = np.maximum(self.edge(q[i, :2]), 0); out[i] = np.where(far < 12, q[i, 2]+self.deep-give-far*far/16, -99.); return out

    def shown(self, k, p):
        """Where its places are in a picture: that picture's own corners, for it draws them a hair from where the next one does."""
        q = self.own(p); return np.c_[q[:, :2], np.ones(len(q))] @ self.off[k]

    def cover(self, k, view, q, u):
        """How far dots of a picture lie outside of it there, in centimetres."""
        p = np.concatenate((self.face, self.face-self.deep*self.turn[:, 2])); m = q.on(view(p))+(self.shown(k, p) if k in self.off else 0); e = ConvexHull(m).equations; return (u @ e[:, :2].T+e[:, 2]).max(1)/np.exp(view.v[3])


class Kit:
    hid = None                                                           # what one of them keeps out of sight

    def __init__(self, rows, pictures, views, field, tell=lambda *_: None):
        self.things = []
        for r in rows: self.things.append(Thing(r, pictures, views, field, next((t for t in self.things if t.name == r.get("on")), None)))      # `on` names another thing it sits on
        for t in self.things: tell("found", t.name, {Path(k).stem: round(t.found(k, views[k], pictures[k], (views[t.best], pictures[t.best])), 2) for k in views if k in pictures and not pictures[k].over and not pictures[k].close and k not in t.marked and views[k].eye @ t.turn[:, 2] > .35})
        [tell("worn", t.name, t.at.round(1), np.ptp(t.rim, axis=0).round(1), t.miss) for t in self.things]

    def __call__(self, p): return np.min([t(p) for t in self.things], 0).astype("f4")

    def under(self, p, out):
        i = np.flatnonzero(out < 3); q = p[i]; out = out.copy()
        if len(i): out[i] = np.maximum(out[i], np.max([t.under(q) for t in self.things], 0))
        return out

    def plain(self, p, was):
        """How far a place is plain, for it is behind one of them in every picture."""
        out = np.zeros(len(p)); i = np.flatnonzero(self.hid) if self.hid is not None else []
        if len(i) < 100: return out
        d, j = cKDTree(p[i]).query(p[i], 60, workers=hands()); w = np.exp(-(d/.4)**2); out[i] = 1-smooth(.2, .7, (np.minimum(was[i], 1)[j]*w).sum(1)/w.sum(1)); return out

    def laid(self, k, view, q, p, n, piece, got):
        """A picture paints a thing only where it was marked there, its face is all of one picture, and what lies behind one is not painted with it."""
        self.hid = np.zeros(len(p), bool) if self.hid is None else self.hid; u, see, square = (a.copy() for a in got); body = (piece == 0) | (piece == 1); held = lambda t: [] if t.base is None else [t.base, *held(t.base)]
        for i, t in enumerate(self.things):
            m = np.flatnonzero(piece == FIRST+i)
            if k in t.off: u[m] += t.shown(k, p[m]).astype("f4"); see[m] *= 1 if k == t.best else (1-np.clip((n[m] @ t.turn[:, 2]-.3)/.3, 0, 1)).astype("f4")
            else: see[m] = 0
            nearest = ((np.concatenate((t.face, t.face-t.deep*t.turn[:, 2]))-view.mid) @ view.turn[1]).min()-1
            m = np.flatnonzero((body | np.isin(piece, [FIRST+self.things.index(b) for b in held(t)])) & (see > 0) & ((p-view.mid) @ view.turn[1] > nearest)); far = t.cover(k, view, q, u[m]); a = 5. if q.over else .05 if k in t.marked else .25 if k in t.off else .8; see[m] *= np.clip((far-a)/.3, 0, 1).astype("f4"); self.hid[m[far < a+.3]] = True      # what was drawn over the figure without it has it as paint, and nobody knows where
        return u, see, square


def rows(new, old, sizes):
    """The rows someone sends, laid over the ones there are: a name again changes it, and with nothing seen it goes."""
    here = {r["name"]: r for r in old}; hint = 'Send a list such as [{"name": "pouch", "deep": 3, "seen": {"right-90.jpg": [[420, 574], [472, 579], [464, 644], [417, 639]], "right-45.jpg": [...]}}], the corners of its face as you look at it, round from the top left, four or more and in every picture the same ones, in pixels'
    for i, r in enumerate(new if isinstance(new, list) else [new]):
        if not isinstance(r, dict) or not isinstance(r.get("name"), str): raise Problem(f"set.worn.{i}", hint)
        if not (r := {**here.get(r["name"], {}), **r}).get("seen"): here.pop(r["name"], None); continue
        seen = {}
        for n, m in r["seen"].items():
            k = next((k for k in sizes if n == k or Path(n).stem == Path(k).stem), None); m = np.array(m, float) if np.ndim(m) == 2 and len(m) > 3 and len(m) == len(next(iter(r["seen"].values()))) and np.shape(m)[1] == 2 else None
            if k is None: raise Problem(f"set.worn.{i}.seen.{n}", "Name one of the pictures: "+", ".join(sorted(sizes)))
            if m is None: raise Problem(f"set.worn.{i}.seen.{n}", hint)
            seen[k] = (m/(sizes[k] if m.max() > 1.5 else 1)).round(4).tolist()
        if r.get("faces") is not None and (isinstance(r["faces"], bool) or not isinstance(r["faces"], (int, float)) or not -180 <= r["faces"] <= 180): raise Problem(f"set.worn.{i}.faces", "The side it looks to in degrees from -180 to 180, 0 is the front, 90 is their right and -90 their left")
        if "on" in r and r["on"] not in here: raise Problem(f"set.worn.{i}.on", "Name a thing that comes before it: "+(", ".join(here) or "none yet"))
        here[r["name"]] = {**r, "seen": seen}
    return list(here.values())
