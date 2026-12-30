"""Bring a picture to life.

Look at the picture and draw each limb over it as a line of circles. That reading is
all Ashen needs: the circles become a solid body, the picture's own edges correct it,
its colours cover it, and every point of a line is a joint that can turn.

    {"picture": "fox.png", "height": 0.9,
     "parts": {"body": {"points": [[x, y, r], [x, y, r]]},
               "head": {"on": "body", "points": [[x, y, r], [x, y, r]]},
               "far_leg": {"on": "body", "like": "leg", "shift": [14, -6], "near": -30}}}

Everything in a reading is in pixels of the picture, y down. `height` is in metres.
figures.py drafts readings, measures the radii and guides an agent through the rest."""
from functools import lru_cache, partial
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
from zipfile import BadZipFile

import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion, distance_transform_edt, gaussian_filter, gaussian_filter1d, grey_erosion, label, map_coordinates
from scipy.spatial import cKDTree

from ashen_core import Material
from .bones import BIND, SPAN, Bent, Limb, Skeleton, outer, smooth, told
from .crew import each, hands
from .likeness import Lens, Light, Place, Warp, agree, borders, edge, fit, seen
from .once import reads, stamp
from .pictures import narrow
from .sculpt import Figure
from .shared import said, trim, whole
from .threads import together

PICTURE = -8                                     # the surface in Core.metal that shows its colour as it is
STORE = Path(__file__).resolve().parents[2]/".build/brought"
FOV = 28.                                        # the lens a picture is taken to have
MERGE = .9, 1.7                                   # how far from its first joint a limb runs into its parent, in widths


def cut_out(rgba, parts, found=None, core=.6, beyond=()):
    """How surely each pixel belongs to the figure, from what its circles cover and what lies beyond.
    `found` is an outline that already holds most of it and `beyond` are points known to be background."""
    if rgba[..., 3].min() < .5:
        return rgba[..., 3]
    tall, wide = rgba.shape[:2]; y, x = np.mgrid[:tall, :wide]; rel = np.full((tall, wide), 9.)
    for q in parts.values():
        if q.get("near", 0) < 0 and "like" in q: continue
        c = np.array([a[:3] for a in q["points"]]); c = c if len(c) > 1 else np.repeat(c, 2, 0)
        for k, (a, b) in enumerate(zip(c[:-1], c[1:])):
            v = b[:2]-a[:2]; u = ((x+.5-a[0])*v[0]+(y+.5-a[1])*v[1])/max(v @ v, 1e-9); t = np.clip(u, 0, 1); r = a[2]+(b[2]-a[2])*t
            tip = 1+.4*(u > 1)*(k == len(c)-2)                              # a last point often sits right at the edge
            rel = np.minimum(rel, np.hypot(x+.5-a[0]-t*v[0], y+.5-a[1]-t*v[1])/r*tip)
    spot = np.min([np.hypot(x-a, y-b) for a, b in beyond] or [np.full((tall, wide), 1e9)], 0) < tall/60; rel = np.where(spot, 9, rel)
    if found is None: return part_from(rgba, rel < core, rel > 1.6, rel)
    k = np.ptp(np.flatnonzero((found > .5).any(1)))/200; away = distance_transform_edt(found < .5); deep = distance_transform_edt(found > .5)
    sure, never, far = (rel < core) & ((away < 1) | (rel < .2)), rel > 2, (rel > 3) & (away > 7*k)
    if (ask := (away >= 1) & ~sure & ((rel < core) | (rel > 1.35) & (rel <= 2) & (away > 7*k))).any() and far.any():     # outside the outline, colour tells backdrop from a limb it missed
        there = lambda m: np.concatenate((rgba[m][:, :3], np.argwhere(m)/tall*.15), 1); own = cKDTree(there(far)[::5]).query(there(ask), workers=hands())[0] > .07
        sure[ask] = own & (rel[ask] < core); never[ask] = ~own & (rel[ask] > 1.35)
    return part_from(rgba, sure | (deep > 2.5*k) & (rel < .6), never, rel)


def part_from(rgba, sure, never, rel=None):
    """Settle what lies between the sure and the never by which of them it looks like and lies near."""
    tall, wide = sure.shape; y, x = np.mgrid[:tall, :wide]; rng = np.random.default_rng(0)
    image = np.stack([gaussian_filter(rgba[..., k], .7) for k in range(3)], -1); feature = np.concatenate((image, np.stack((x, y), -1)/tall*.55), -1)
    pick = lambda m, n: feature[m][rng.permutation(m.sum())[:n]]
    a, b = pick(sure, 9000), pick(never, 14000); mask = sure.astype(float); band = ~sure & ~never
    if len(a) == 0 or len(b) == 0: raise ValueError("The circles cover all or none of the picture. Check that x and y are in its pixels")
    d, i = cKDTree(np.vstack((a, b))).query(feature[band], 15, workers=hands()); w = 1/(d+.01)**2
    odds = (w*(i < len(a))).sum(1); odds = odds/(w.sum(1)-odds+1e-3*w.sum(1))
    if rel is not None: odds *= np.exp(-1.5*np.maximum(rel[band]-1, 0))   # in doubt, what is far from every limb is not the figure
    mask[band] = odds/(1+odds); mask = gaussian_filter(mask, .8); name, n = label(mask > .5)
    return np.where(np.isin(name, np.unique(name[sure])) | (mask <= .5), mask, 0) if n > 1 else mask                      # without crumbs that touch nothing sure


def melt(a, b, k):
    """The nearer of two surfaces, with the crease between them filled over a width of k."""
    h = np.maximum(k-np.abs(a-b), 0)/np.maximum(k, 1e-9)
    return np.minimum(a, b)-h*h*k*.25


def mesh(field, lo, hi, h):
    """Surface nets, looking only where the surface can be."""
    B = 8; n = np.maximum(np.ceil((hi-lo)/h/B).astype(int), 1)
    c = np.stack(np.meshgrid(*[np.arange(k) for k in n], indexing="ij"), -1).reshape(-1, 3)
    c = c[np.abs(field(lo+(c+.5)*B*h)) < B*h*1.05]
    g = np.stack(np.meshgrid(*[np.arange(B+1)]*3, indexing="ij"), -1).reshape(-1, 3)
    def read(c):
        return np.concatenate(together(lambda b: field(lo+((b[:, None]*B+g)*h).reshape(-1, 3)), np.array_split(c, len(c)//240+1))).reshape(len(c), B+1, B+1, B+1)
    d = read(c); known = np.zeros(n, bool); known[tuple(c.T)] = True; fresh, new = c, d
    while len(fresh):                                                  # where the surface leaves a box it goes on in the next one
        more = []
        for k in range(3):
            for end, step in ((0, -1), (B, 1)):
                side = np.take(new, end, axis=k+1).reshape(len(new), -1) < 0; to = fresh[side.any(1) & ~side.all(1)]+step*np.eye(3, dtype=int)[k]; more.append(to[((to >= 0) & (to < n)).all(1)])
        more = np.unique(np.concatenate(more), axis=0); fresh = more[~known[tuple(more.T)]]
        if len(fresh): known[tuple(fresh.T)] = True; new = read(fresh); c, d = np.concatenate((c, fresh)), np.concatenate((d, new))
    inside = d < 0
    corners = np.stack([inside[:, i:B+i, j:B+j, k:B+k] for i in (0, 1) for j in (0, 1) for k in (0, 1)])
    b, x, y, z = np.nonzero(corners.any(0) & ~corners.all(0)); at = np.stack((x, y, z), 1)
    v, m = np.zeros((len(b), 3)), np.zeros(len(b))
    for a in range(8):                                                 # the middle of the edges that cross
        o = np.array([a >> 2 & 1, a >> 1 & 1, a & 1])
        for k in range(3):
            if o[k]: continue
            e = o.copy(); e[k] = 1; da, db = (d[(b, *(at+q).T)] for q in (o, e)); cross = (da < 0) != (db < 0)
            t = np.where(cross, da/np.where(cross, da-db, 1), 0); w = o+t[:, None]*(e-o); v += w*cross[:, None]; m += cross
    cell = c[b]*B+at; p = lo+(cell+v/m[:, None])*h
    size = n*B+2; key = lambda q: (q[:, 0]*size[1]+q[:, 1])*size[2]+q[:, 2]
    keys = key(cell); order = np.argsort(keys); keys = keys[order]; faces = []
    for k in range(3):                                                 # a square for every grid edge that crosses
        o = np.zeros(3, int); o[k] = 1; u, w = np.roll(o, 1), np.roll(o, 2)
        s0, s1 = inside[(b, *at.T)], inside[(b, *(at+o).T)]; f = np.flatnonzero(s0 != s1); q = []
        for move in (-u-w, -w, 0*u, -u):
            i = np.searchsorted(keys, key(cell[f]+move)); i = np.minimum(i, len(keys)-1); q.append(np.where(keys[i] == key(cell[f]+move), order[i], -1))
        q = np.stack(q, 1); ok = (q >= 0).all(1); q = q[ok]; turn = s0[f][ok]; q[~turn] = q[~turn][:, ::-1]
        faces.append(q[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3))
    faces = np.concatenate(faces)

    ways = np.array([[1, -1, -1], [-1, -1, 1], [-1, 1, -1], [1, 1, 1.]])

    def finish(p):                                                     # onto the surface, then the way it faces
        slope = lambda p, e: sum(w*field(p+e*w)[:, None] for w in ways)/(4*e)
        n = slope(p, h*.5); p = p-n*np.clip(field(p)/np.maximum((n*n).sum(1), .04), -.5*h, .5*h)[:, None]; n = slope(p, h*.8)
        return p, n/np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
    done = together(finish, np.array_split(p, len(p)//48000+1))
    return np.concatenate([q[0] for q in done]), np.concatenate([q[1] for q in done]), faces


def field(body, i):
    """The surface of one part, run together with its neighbours where they meet and cut off just inside them."""
    own, ties = body.limbs[i], [(body.limbs[j], body.limbs[j if body.up[j] == i else i]) for j in range(len(body.limbs)) if body.up[j] == i or body.up[i] == j]

    def f(p):
        d = own.near(p)[0]; out, edge_ = d.copy(), np.full(len(p), -1e9, "f4")
        for other, child in ties:
            r = child.radii[0]; close = np.flatnonzero(d < 4*r); e = np.full(len(p), 1e9, "f4"); e[close] = other.near(p[close])[0]
            here = 1-smooth(*MERGE, np.linalg.norm(p-child.joints[0], axis=1)/child.reach)
            out = np.minimum(out, np.where(here > 0, melt(d, e, .9*r*here+1e-6), d)); edge_ = np.maximum(edge_, (d-e)*.5-.12*r)
        return np.maximum(out, edge_).astype("f4")
    return f


def limbed(body, step, i):
    l = body.limbs[i]; r = l.wide.max()*1.25+3*step; pad = np.array([r, r*max(1, l.flat), r])
    return mesh(field(body, i), l.line.min(0)-pad, l.line.max(0)+pad, step)


class Brought(Skeleton):
    """A figure read off a picture: a body at rest, its colours and its joints."""

    def __init__(self, reading, base=Path(".")):
        reading = dict(reading)
        self.file = Path(base)/reading["picture"]; self.rgba = np.asarray(narrow(Image.open(self.file)).convert("RGBA"), float)/255; self.tall, self.wide = self.rgba.shape[:2]
        self.height, self.parts = float(reading.get("height", 1.7)), self.check(reading.get("parts", {}))
        self.reading = reading; self.mask, self.linear = np.asarray(Image.open(Path(base)/reading["cut"]).convert("L"), float)/255 if "cut" in reading else cut_out(self.rgba, self.parts), self.rgba[..., :3]**2.2
        rows = np.flatnonzero((self.mask > .5).sum(1) > 1); cols = np.flatnonzero((self.mask > .5).sum(0) > 1)
        self.k_tall = rows[-1]+1-rows[0]; self.k = self.height/self.k_tall; self.foot = rows[-1]+1; self.middle = (cols[0]+cols[-1]+1)/2
        away = self.tall*self.k/2/np.tan(np.radians(FOV/2)); x, z = (self.wide/2-self.middle)*self.k, (self.foot-self.tall/2)*self.k
        self.camera = ((x, -away, z), (x, 0, z), FOV); self.lens = Lens(*self.camera, (self.wide, self.tall))
        self.string([Limb(name, q, *self.lift(q)) for name, q in self.parts.items()], self.height); self.build()

    # ---- the reading ---------------------------------------------------------
    def check(self, parts):
        if not parts:
            raise ValueError("Give the reading at least one part with points of [x, y, r]")
        out = {}
        for name, q in parts.items():
            q = dict(q)
            if "like" in q:
                if q["like"] not in out:
                    raise ValueError(f"{name}: list {q['like']!r} before the part that is like it")
                twin = out[q["like"]]; dx, dy = q.get("shift", (0, 0)); q = {**twin, **q}
                q["points"] = [[c[0]+dx, c[1]+dy, *c[2:]] for c in twin["points"]]
            line = [list(map(float, c)) for c in q.get("points", ())]
            if not line or any(len(c) not in (3, 4) or c[2] <= 0 for c in line):
                raise ValueError(f"{name}: its points are circles of [x, y, r] or [x, y, r, near] with r above zero")
            if q.get("on") and q["on"] not in parts:
                raise ValueError(f"{name}: it is on {q['on']!r}, which is not a part")
            out[name] = dict(q, points=line)
        if sum(not q.get("on") for q in out.values()) != 1:
            raise ValueError("Exactly one part, the trunk, has no 'on'. Every other part says what it grows from")
        return out

    def lift(self, q):
        """Circles in the picture to balls in the world."""
        c = np.array([x if len(x) == 4 else [*x, 0] for x in q["points"]]); near = (c[:, 3]+q.get("near", 0))*self.k
        ray = self.lens.ray(c[:, :2]); t = (-near-self.lens.eye[1])/ray[:, 1]
        return self.lens.eye+ray*t[:, None], c[:, 2]*self.k*t*(-ray[:, 1]*0+1)/(-self.lens.eye[1])

    # ---- the body ----------------------------------------------------------------
    def shape(self, step):
        P, N, F, who = [], [], [], []
        for i, (p, n, f) in enumerate(each(partial(limbed, self.bare(), step), range(len(self.limbs)))):
            F.append(f+sum(map(len, P))); P.append(p); N.append(n); who.append(np.full(len(p), i))
        return np.concatenate(P), np.concatenate(N), np.concatenate(F), np.concatenate(who)

    def off(self, p, reach):
        """Edges the body shows now, and how far off the picture has them."""
        at_ = [p]; sees, deep = seen(self.lens, at_, grow=5); _, v, px, out = borders(self.lens, at_, sees, deep)
        step, clear = edge(self.mask, px, out, reach, prior=reach); trust = agree(px, out, step, clear, least=.15)
        inside = ((px > 3) & (px < [self.wide-3, self.tall-3])).all(1); return v, px, out, step, trust*inside

    def build(self):
        text = json.dumps(self.parts, sort_keys=True)+str((self.height, self.reading.get("mirror")))+sha256(self.mask.tobytes()).hexdigest()
        key = sha256(text.encode()+self.file.read_bytes()+Path(__file__).read_bytes()).hexdigest()[:16]; file = STORE/f"{key}.npz"; keep = ("p", "n", "f", "who", "colour", "plain", "bones", "weights"); self.skins = []
        try:                                                             # looking it up counts as using it. A broken one is made again
            os.utime(file)
            with np.load(file) as d: skins, self.report = [{k: d[f"{k}{i}"] for k in keep} for i in (0, 1)], json.loads(str(d["report"]))
            self.skins = skins; return
        except (OSError, ValueError, EOFError, KeyError, BadZipFile): pass
        warps = self.pull()
        for step in (1.6*max(1, self.k_tall/900), 3.4*max(1, self.k_tall/900)):                 # one skin for close shots, one for crowds and drafts
            self.skin(step*self.k, warps); self.paint(); self.tie(); self.skins.append({k: getattr(self, k) for k in keep})
            if len(self.skins) == 1: self.report = self.judge()
        try:                                                             # a full disk only means it is made again next time
            STORE.mkdir(parents=True, exist_ok=True)
            with whole(file) as new: np.savez(new, report=json.dumps(self.report), **{f"{k}{i}": v for i, q in enumerate(self.skins) for k, v in q.items()})
            trim(STORE, min(shutil.disk_usage(STORE).free/8, 4e9))
        except OSError: pass

    def pull(self):
        """Move the body until its outline is the picture's."""
        coarse = self.shape(3*self.k*max(1, self.k_tall/900))[0]; done = []
        for width, stiff, reach in ((.10, .30, 26), (.05, .20, 10), (.028, .16, 5)):
            width *= self.height; v, px, out, step, trust = self.off(coarse, reach); pool = coarse[v[trust > .1]]
            if len(pool) < 20: break
            keep, tree = [], None                                       # spread the handles evenly along the edge
            left = pool[np.random.default_rng(1).permutation(len(pool))]
            while len(left) and len(keep) < 1100:
                keep.append(left[0]); left = left[((left-left[0])**2).sum(1) > (.55*width)**2]
            warp, before = Warp(np.array(keep), width, twin=False), coarse

            def pulls(place, warp):
                v, px, out, step, trust = self.off(warp(before), reach); m = trust > .1
                return before[v[m]], px[m]+out[m]*step[m, None], out[m], .6/np.sqrt(trust[m])
            _, warp = fit(self.lens, Place(), warp, rounds=4, stiff=stiff, turn=False, pulls=pulls); warp.weights[:, 1] = 0; done.append(warp)      # an outline says nothing about depth, so that stays round
            coarse = warp(before)
        return done

    def skin(self, step, warps):
        p, n, self.f, self.who = self.shape(step); self.rest = p
        for w in warps: p, n = w.moved(p, n)
        self.p, self.n = p, n; self.along = np.zeros(len(p)); at = self.rest
        for i, l in enumerate(self.limbs):
            m = self.who == i; self.along[m] = l.near(at[m])[1]

    # ---- its colours -----------------------------------------------------------------
    def paint(self):
        p, n = self.p, self.n; sees, deep = seen(self.lens, [p], grow=3); px = self.lens.project(p)-.5; eye = self.lens.eye-p; far = np.linalg.norm(eye, axis=1); eye /= far[:, None]
        facing = (n*eye).sum(1); x, y = np.clip(np.round(px[:, 0]).astype(int), 0, self.wide-1), np.clip(np.round(px[:, 1]).astype(int), 0, self.tall-1)
        front = np.where(np.isfinite(deep), deep, 1e3); shows = (far < grey_erosion(front, 5)[y, x]+.02*self.height) & (facing > 0); part = np.where(sees[..., 0] >= 0, self.who[np.maximum(sees[..., 1], 0)], -1); r = max(3, round(self.k_tall/80)); kin = [{i, u, *(j for j, v in enumerate(self.up) if v == i)} for i, u in enumerate(self.up)]
        for i in range(len(self.limbs)):                               # not where another limb lies over this one, nor right beside that
            m = self.who == i; over = grey_erosion(np.where((part >= 0) & ~np.isin(part, list(kin[i])), front, 1e3), 2*r+1); shows[m] &= over[y[m], x[m]] > far[m]-.002*self.height
        solid = self.mask[self.mask > .5]; solid = .9*min(1, np.median(solid) if len(solid) else 1)      # a see-through cut-out is as solid as most of it
        sure = binary_erosion(self.mask > solid, iterations=max(2, round(self.tall/300))); sure = sure if sure.any() else self.mask >= self.mask.max(); near = distance_transform_edt(~sure, return_distances=False, return_indices=True); clean = self.linear[near[0], near[1]]
        look = np.stack([map_coordinates(clean[..., k], [px[:, 1], px[:, 0]], order=1, mode="nearest") for k in range(3)], 1)
        inner = map_coordinates(sure.astype(float), [px[:, 1], px[:, 0]], order=1); trust = np.where(shows, smooth(.12, .45, facing), 0)*np.clip(inner*2-.5, 0, 1); colour = look.copy()
        clay = np.stack([gaussian_filter(clean[..., k], self.tall/150) for k in range(3)], -1); fine = (clean-clay)[sure]; grain = np.median(np.abs(fine.mean(1)))*1.4/np.maximum(clay[sure].mean(), 1e-3)
        speck = 1+grain*np.random.default_rng(3).normal(size=len(p))[:, None]
        for i, l in enumerate(self.limbs):
            own = self.who == i; blind = np.flatnonzero(own & (trust < 1)); known = np.flatnonzero(own & (trust > .9)); twin = self.parts[l.name].get("like"); shift = 0
            if len(known) < 60:                                          # a limb the picture hides looks like its twin, or like what is nearest
                known = np.flatnonzero((trust > .9) & ((self.who == self.named[twin]) if twin else True)); shift = self.limbs[self.named[twin]].joints.mean(0)-l.joints.mean(0) if twin else 0
            some = known[::1+len(known)//4000]; d, j = cKDTree(p[some]).query(p[blind]+shift, min(14, len(some)), workers=hands()); w = 1/(d+.012*self.height)**2
            beside = (look[some][j]*w[..., None]).sum(1)/w.sum(1, keepdims=True)
            behind = self.behind(i, look, facing, trust, known, blind) if not twin or not np.any(shift) else beside
            back = smooth(.25, -.35, facing[blind])[:, None]; t = trust[blind][:, None]; colour[blind] = look[blind]*t+(beside*(1-back)+behind*back)*speck[blind]*(1-t)
        for c in range(len(self.limbs)):                                # one colour where two limbs run into each other
            if self.up[c] < 0: continue
            share, who = self.meet(p).T; pair = who == c; a, b = np.flatnonzero(pair & (self.who == c)), np.flatnonzero(pair & (self.who == self.up[c]))
            if len(a) < 4 or len(b) < 4: continue
            ca, cb = colour[a].copy(), colour[b].copy(); ta, tb = (np.maximum(trust[k], .02)[:, None] for k in (a, b)); j, k = cKDTree(p[b]).query(p[a], workers=hands()), cKDTree(p[a]).query(p[b], workers=hands())
            for at, mine, his, his_t, near_, own_t in ((a, ca, cb, tb, j, ta), (b, cb, ca, ta, k, tb)):
                m = near_[0] < 3*self.k; w = own_t[m]/(own_t[m]+his_t[near_[1][m]]); colour[at[m]] = mine[m]*w+his[near_[1][m]]*(1-w)
        self.colour = colour.astype("f4")
        pick = np.flatnonzero(trust > .8); pick = pick[np.random.default_rng(2).permutation(len(pick))[:40000]]                  # the same without the light it was seen in
        shade = Light(n[pick], eye[pick], colour[pick].mean(1, keepdims=True).repeat(3, 1), soft=.6)
        lit = np.maximum(shade(n, eye)[:, :1], 1e-3); mean = np.median(lit[pick]); self.plain = np.clip(colour*np.clip(mean/lit, .6, 1.8), 0, 1).astype("f4")

    def behind(self, i, look, facing, trust, known, blind):
        """What the far side of a limb looks like: its colour at the rim, all along its line. A `back` colour in the reading wins."""
        if "back" in self.parts[self.limbs[i].name]:
            return np.tile(Material(self.parts[self.limbs[i].name]["back"]).linear_rgb(), (len(blind), 1))
        if self.reading.get("mirror"):                                  # an animal seen from the side is the same on the other one
            d, j = cKDTree(self.p[known][:, [0, 2]]).query(self.p[blind][:, [0, 2]], 6, workers=hands()); w = 1/(d+.002*self.height)**2; return (look[known][j]*w[..., None]).sum(1)/w.sum(1, keepdims=True)
        own = np.flatnonzero((self.who == i) & (trust > .55) & (facing < .8)); own = own if len(own) > 60 else known; whole = np.median(look[own], 0)
        long = self.long(i); a = long[own]; side = self.p[own, 0] > np.median(self.p[own, 0]); at = np.linspace(0, 1, 25); rows = []
        for u in at:
            two = [np.median(look[own[m]], 0) for s in (0, 1) if (m := (np.abs(a-u) < .07) & (side == s)).sum() > 12]
            rows.append(min(two, key=lambda c: np.abs(c-whole).sum()) if two else np.full(3, np.nan))   # where the rims differ, the one more like the rest
        rows = np.array(rows); ok = np.isfinite(rows[:, 0])
        if not ok.any(): return np.tile(whole, (len(blind), 1))
        return np.stack([np.interp(long[blind], at, gaussian_filter1d(np.interp(at, at[ok], rows[ok, k]), .8, mode="nearest")) for k in range(3)], 1)

    def long(self, i):
        """How far along its limb every point lies, 0 to 1, round caps included."""
        if not (self.who == i).any():
            none = [q.name for k, q in enumerate(self.limbs) if not (self.who == k).any()]
            from .schema import Problem; raise Problem("set", f"Nothing in the picture was found for {' and '.join(none)}. Clothes in the colour of the backdrop cannot be told from it. Look at the sheet and send points for every part, or use a picture on another backdrop")
        l = self.limbs[i]; v = np.gradient(l.line, axis=0); v /= np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9); u = self.along*SPAN
        k = np.clip(np.round(u).astype(int), 0, len(l.line)-1); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(l.line, axis=0), axis=1))]
        at = s[k]+np.einsum("ij,ij->i", self.p-l.line[k], v[k]); own = self.who == i; lo, hi = np.percentile(at[own], [0, 100]); return (at-lo)/max(hi-lo, 1e-9)

    def judge(self):
        """How well the body covers the picture, and what to look at in the reading."""
        sees, _ = seen(self.lens, [self.p], grow=3); body = sees[..., 0] >= 0; own = self.mask > .5; notes = []
        part = np.where(body, self.who[np.maximum(sees[..., 1], 0)], -1); miss = own & ~body; name, n = label(gaussian_filter(miss.astype(float), 1) > .5)
        for k in range(1, n+1):
            y, x = np.nonzero(name == k)
            if len(y) > .004*own.sum(): notes.append(f"Nothing covers {len(y)} pixels around x {int(x.mean())}, y {int(y.mean())}. Add a part or widen a circle there")
        for i, l in enumerate(self.limbs):
            if not (part == i).any() and "like" not in self.parts[l.name]: notes.append(f"{l.name} is hidden behind other parts. Raise its near, or lower theirs")
            if l.on:
                d = self.limbs[self.up[i]].near(l.joints[:1])[0][0]
                if d > .6*l.radii[0]: notes.append(f"{l.name} starts {d/self.k:.0f} pixels outside {l.on}. Move its first circle into it")
        side = np.ptp(self.p[:, 1])
        return dict(outline=round(float((body & own).sum()/(body | own).sum()), 4), height_m=round(float(np.ptp(self.p[:, 2])), 3), width_m=round(float(np.ptp(self.p[:, 0])), 3),
                    depth_m=round(float(side), 3), triangles=len(self.f), notes=notes, joints={l.name: len(l.joints) for l in self.limbs})

    # ---- how it moves -------------------------------------------------------------------
    def meet(self, p):
        """How much each point near a joint already belongs to the part beyond it."""
        out = np.zeros((len(p), 2), "f4"); out[:, 1] = -1
        for c, l in enumerate(self.limbs):
            if self.up[c] < 0: continue
            q = self.limbs[self.up[c]]; r = l.radii[0]; m = np.flatnonzero(((self.who == c) | (self.who == self.up[c])) & (np.linalg.norm(p-l.joints[0], axis=1) < 2*l.reach))
            here = 1-smooth(*MERGE, np.linalg.norm(p[m]-l.joints[0], axis=1)/l.reach); s = smooth(-.8*r, .3*r, q.near(p[m])[0]-l.near(p[m])[0]); own = self.who[m] == c
            w = np.where(own, 1-(1-s)*here, s*here); better = np.where(own, 1-w, w) > np.where(out[m, 1] < 0, 0, out[m, 0]); out[m[better], 0] = np.where(own, 1-w, w)[better]; out[m[better], 1] = c
        return out

    def tie(self):
        """Which two turns move each point, and how they share it."""
        self.gaps = self.meet(self.p); start = self.start
        a = np.zeros((len(self.p), 3), int); w = np.zeros((len(self.p), 3), "f4")
        for i, l in enumerate(self.limbs):
            m = np.flatnonzero(self.who == i); n = max(1, len(l.joints)-1); u = np.clip(self.along[m], 0, n); k = np.clip(np.round(u), 1, max(1, n-1)).astype(int)
            if n == 1: a[m, 0] = a[m, 1] = start[i]; w[m, 0] = 1; continue
            size = np.linalg.norm(np.diff(l.joints, axis=0), axis=1); soft = np.minimum(.5, .9*l.radii[k]/np.maximum(np.minimum(size[k-1], size[k]), 1e-6))
            t = smooth(-1, 1, (u-k)/soft); a[m, 0], a[m, 1] = start[i]+k-1, start[i]+k; w[m, 0], w[m, 1] = 1-t, t
        share, c = self.gaps[:, 0], self.gaps[:, 1].astype(int); m = c >= 0
        for i in range(len(self.limbs)):
            own = m & (c == i) & (self.who == i); up = self.up[i]
            if up < 0: continue
            n = max(1, len(self.limbs[up].joints)-1); hold = start[up]+self.held(i); a[own, 2] = hold; a[m & (c == i) & (self.who != i), 2] = start[i]
        w = w*(1-np.where(m, share, 0))[:, None]; w[:, 2] = np.where(m, share, 0); self.bones, self.weights = a, w

    def rested(self, coarse, lit):
        """The figure at rest and which bones move it, made once."""
        if not hasattr(self, "ready"): self.ready = {}
        if (coarse, lit) not in self.ready:
            skin = self.skins[coarse]; p, a, w = skin["p"].astype("f4"), skin["bones"], skin["weights"]; bind = np.zeros(len(p), BIND); bind["bone"][:, :3], bind["weight"][:, :3] = a, np.round(w*65535); mid = np.zeros_like(p)
            ends = [(l.joints if len(l.joints) > 1 else np.repeat(l.joints, 2, 0)).astype("f4") for l in self.limbs]; A, B = np.concatenate([j[:-1] for j in ends]), np.concatenate([j[1:] for j in ends])
            for k in range(3): v = (B-A)[a[:, k]]; u = np.clip(((p-A[a[:, k]])*v).sum(1)/np.maximum((v*v).sum(1), 1e-12), 0, 1)[:, None]; mid += w[:, k:k+1]*(A[a[:, k]]+u*v)
            bind["middle"] = mid; s = np.zeros((len(p), 6), "f4"); s[:, :3] = skin["plain" if lit else "colour"]; s[:, 3] = float(lit); s[:, 5] = PICTURE
            rest = Figure(p, skin["n"], s, skin["f"].reshape(-1).astype("u4")); [q.setflags(write=False) for q in (rest.positions, rest.normals, s, rest.corners)]; self.ready[coarse, lit] = rest, bind, outer(p, bind, self.start[-1])
        return self.ready[coarse, lit]

    def mesh(self, pose=None, t=0., life=0., lit=False, do=(), coarse=False, heading=None, wind=None, carry=None, face=None):
        """The figure at time t: awake, doing its moves, its joints turned by `pose`."""
        if face: from .schema import Problem; raise Problem("face", "A figure from one picture has one face. Bring in a folder of pictures from several sides, and it gets a mouth, eyes and muscles")
        rest, bind, some = self.rested(bool(coarse), bool(lit)); R, T = self.standing(t, do, pose, life, heading); trunk = self.order[0]; swell = np.zeros(len(R)); swell[self.start[trunk]:self.start[trunk+1]] = .003*self.height*life*(.5+.5*np.sin(1.9*t))/max(np.median(self.limbs[trunk].wide), 1e-6)
        out = Bent(rest, bind, told(R, T, swell=swell), some); out.joints = self.places(R, T); return out


@reads
@lru_cache(maxsize=8)
def _brought(text, base, *files):
    return Brought(json.loads(text), base)


def bring(reading):
    """A figure from a reading: a dictionary, or the path of a .json file beside its picture."""
    base = Path(".")
    if isinstance(reading, (str, Path)):
        file = Path(reading); base, reading = file.resolve().parent, said(file)
    return _brought(json.dumps(reading), str(base), *(stamp(base/reading[k]) for k in ("picture", "cut") if k in reading))
