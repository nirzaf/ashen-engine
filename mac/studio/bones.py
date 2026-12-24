"""Bones: what makes a figure move, whether it was sculpted or came from a picture.

A skeleton is a set of named limbs. A limb is a line of joints that grows on another limb, and the
one that grows on nothing is the trunk. Every point of a body follows the bones it lies along, so
skin, clothes, hair, horns and eyes all move by the same rule."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import binary_dilation, distance_transform_edt, gaussian_filter, map_coordinates
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial.transform import Rotation

from ashen_core import Mesh
from .moves import Mover
from .sculpt import rotate

POOL = ThreadPoolExecutor()
SPAN = 6                                         # samples between two joints
BIND = np.dtype([("weight", "u2", 4), ("bone", "u1", 4), ("middle", "f4", 3), ("loose", "f4")])      # CoreBind in Core.metal
smooth = lambda a, b, x: (lambda t: t*t*(3-2*t))(np.clip((x-a)/(b-a), 0, 1))


class Limb:
    """One line of circles in the world: x to the right, -y towards the viewer, z up."""

    def __init__(self, name, part, points, radii):
        self.name, self.on, self.flat, self.kind = name, part.get("on"), float(part.get("flat", 1)), part.get("as"); self.of = part.get("of")
        self.joints, self.radii = points, radii
        s = np.r_[0, np.cumsum(np.maximum(np.linalg.norm(np.diff(points, axis=0), axis=1), 1e-6))] if len(points) > 1 else np.zeros(1)
        if len(points) > 1:
            u = np.concatenate([np.linspace(a, b, SPAN, endpoint=False) for a, b in zip(s[:-1], s[1:])]+[s[-1:]])
            self.line, self.wide = PchipInterpolator(s, points)(u), PchipInterpolator(s, radii)(u)
        else:
            self.line, self.wide = np.repeat(points, 2, 0)+[[0, 0, 0], [0, 0, 1e-5]], np.repeat(radii, 2)
        self.stretch = np.array([1, 1/self.flat, 1]); self.reach = max(radii[0], .75*max(radii[:2]))   # how far around its first joint it runs into its parent

    def near(self, p):
        """Distance to the surface and how far along the line, in joints, each point is."""
        x, y, z = (np.asarray(p, "f4")*self.stretch.astype("f4")).T; a, r = (self.line*self.stretch).astype("f4"), self.wide.astype("f4")
        d, along = np.full(len(x), 1e9, "f4"), np.zeros(len(x), "f4")
        for k in range(len(a)-1):
            v = a[k+1]-a[k]; i, j, l = x-a[k, 0], y-a[k, 1], z-a[k, 2]
            t = np.minimum(np.maximum((i*v[0]+j*v[1]+l*v[2])*np.float32(1/max(float(v @ v), 1e-12)), 0), 1)
            i -= t*v[0]; j -= t*v[1]; l -= t*v[2]; e = np.sqrt(i*i+j*j+l*l)-(r[k]+(r[k+1]-r[k])*t)
            m = e < d; d = np.where(m, e, d); along = np.where(m, (k+t)/SPAN, along)
        return d*np.float32(min(1, self.flat*1.2)), along


class Skeleton:
    """Limbs and how they hang together. `height` is in the units of the limbs."""

    def string(self, limbs, height):
        """Tie the limbs into one skeleton."""
        self.limbs, self.height = limbs, height; self.named = {l.name: i for i, l in enumerate(limbs)}
        self.up = [self.named[l.on] if l.on else -1 for l in limbs]
        self.order = sorted(range(len(limbs)), key=self.depth); self.start = np.cumsum([0]+[max(1, len(l.joints)-1) for l in limbs]); return self

    def depth(self, i):
        d = 0
        while self.up[i] >= 0:
            i, d = self.up[i], d+1
            if d > len(self.up): raise ValueError("The parts go round in a circle. Check 'on'")
        return d

    def held(self, i):
        """The stretch of the parent that part i grows from."""
        l, q = self.limbs[i], self.limbs[self.up[i]]
        if l.kind == "finger": return max(0, len(q.joints)-2)
        return int(np.clip(np.floor(q.near(l.joints[:1])[1][0]), 0, max(0, len(q.joints)-2)))

    def turns(self, pose):
        """Every stretch of every line, as a rotation and a shift of the resting body. A pose turns joints by degrees or matrices."""
        R, T = np.zeros((self.start[-1], 3, 3)), np.zeros((self.start[-1], 3)); left = {k: v if np.ndim(v) == 2 else rotate(*v).astype(float) for k, v in (pose or {}).items()}
        for i in self.order:
            l = self.limbs[i]; n = max(1, len(l.joints)-1); spread = left.pop(l.name+".*", None)
            if spread is not None: spread = Rotation.from_rotvec(Rotation.from_matrix(spread).as_rotvec()/n).as_matrix()
            r, t = (R[b], T[b]) if self.up[i] >= 0 and (b := self.start[self.up[i]]+self.grown[i]) >= 0 else (np.eye(3), np.zeros(3))
            for k in range(n):
                q = left.pop(l.name+(f".{k}" if k else ""), None); q = spread if q is None else q if spread is None else spread @ q
                if q is not None: j = l.joints[k]; r, t = r @ q, t+r @ (j-q @ j)
                R[self.start[i]+k], T[self.start[i]+k] = r, t
        if left:
            raise ValueError(f"No joint called {', '.join(map(repr, left))}. Joints: "+", ".join(f"{l.name}"+(f", {l.name}.1 to .{len(l.joints)-2}" if len(l.joints) > 2 else "") for l in self.limbs))
        return R, T

    @property
    def grown(self):
        if not hasattr(self, "_grown"): self._grown = [self.held(i) if self.up[i] >= 0 else 0 for i in range(len(self.limbs))]
        return self._grown

    def alive(self, t, much=1.):
        """Breath and the small drift of a body that is awake. Limbs that carry it stay put."""
        out = {}
        for i, l in enumerate(self.limbs):
            if l.on and l.joints[-1][2] < .12*self.height or l.kind in ("finger", "eye", "lid"): continue
            rng = np.random.default_rng(int(sha256(l.name.encode()).hexdigest()[:8], 16)); a, b = rng.uniform(0, 6.28, 2); size = (.5 if not l.on else 1.6)*much
            out[l.name+".*"] = rotate(*size*np.array([np.sin(1.9*t+a), .5*np.sin(1.1*t+b), .8*np.sin(.8*t+a+b)])).astype(float)
        return out

    @property
    def mover(self):
        if not hasattr(self, "_mover"): self._mover = Mover(self)
        return self._mover

    def standing(self, t, do=(), pose=None, life=0., heading=None):
        """Where every bone is at time t: turns and shifts in its own frame, and where the whole of it has gone."""
        if isinstance(pose, (list, tuple)):
            a, b, u = between_poses(pose, t); ends = [(q, g, f+k.get("heading", 0)) for k in (a, b) if k for q, g, f in [self.turned(t, do, k.get("pose"), life, heading)]]; made = self.mover.blend(*ends, u) if b else ends[0]
        else: made = self.turned(t, do, pose, life, heading)
        total, go, face = made; R, T = self.turns(total); F = rotate(0, 0, face).astype(float); return F @ R, (T+go) @ F.T

    def turned(self, t, do, pose, life, heading):
        """Every joint's turn in one pose, how far the body has gone and which way it faces."""
        put = {k: v for k, v in (pose or {}).items() if isinstance(v, dict)}; total, go, face = self.mover.at(do, t, heading, life, put); total = dict(total)
        for k, v in (pose or {}).items():
            if k in put: continue
            v = v if np.ndim(v) == 2 else rotate(*v).astype(float); total[k] = total[k] @ v if k in total else v
        return self.mover.hands(total, go, put) if put else total, go, face

    def breath(self, t, life=1.):
        """How much every bone's surroundings swell with a breath, as a share of their thickness."""
        out = np.zeros(self.start[-1]); i = self.order[0]; a, b = self.start[i], self.start[i+1]; out[a+(b-a > 1):b] = .011*life*(.5+.5*np.sin(1.9*t)); return out

    def trailing(self, t, do=(), pose=None, life=0., heading=None):
        """How far whatever hangs loose lags behind each bone. It swings on it like a weight on a spring, and only a change of pace shows."""
        key = json.dumps([do, pose, life]), heading; seen = self.__dict__.setdefault("_seen", {}).setdefault(key, {}); n = int(np.floor(t*60)); f = t*60-n; w = np.r_[SWING*(1-f), 0]+np.r_[0, SWING*f]

        def matrix(k):
            if k not in seen: R, T = self.standing(k/60, do, pose, life, heading); seen[k] = np.concatenate((R, T[:, :, None]), 2)
            return seen[k]
        past = np.stack([matrix(n+1-k) for k in range(len(w))]); [seen.pop(k) for k in [k for k in seen if k < n-240 or k > n+240]]; R, T = self.standing(t, do, pose, life, heading); return np.tensordot(w[::1], past, 1)-np.concatenate((R, T[:, :, None]), 2), R, T

    def places(self, R, T):
        """Where the joints are, by name."""
        return {l.name+(f".{k}" if k else ""): R[b := self.start[i]+min(k, max(0, len(l.joints)-2))] @ l.joints[k]+T[b] for i, l in enumerate(self.limbs) for k in range(len(l.joints))}


def between_poses(poses, t):
    """The two poses time t lies between, and how far along it is. Each one is there `at` its second and stays for `hold`."""
    own = sorted(poses, key=lambda q: q["at"]); k = sum(q["at"] <= t for q in own)
    if k == 0: return own[0], None, 0.
    left = own[k-1]["at"]+own[k-1].get("hold", 0)
    if k == len(own) or t <= left: return own[k-1], None, 0.
    return own[k-1], own[k], (t-left)/max(own[k]["at"]-left, 1e-6)


def swing(beat=1.5, loss=.42, long=54):
    """The way a weight on a spring answers its hand, sampled at 60 a second. It keeps up with a steady pace."""
    x = np.arange(long)/60; o = 2*np.pi*beat; d = o*np.sqrt(1-loss**2); h = np.exp(-loss*o*x)*(2*loss*o*np.cos(d*x)+o*(1-2*loss**2)/np.sqrt(1-loss**2)*np.sin(d*x)); e = np.exp(-loss*o*x)
    A = np.array([[e.sum(), (e*x).sum()], [(e*x).sum(), (e*x*x).sum()]]); a, b = np.linalg.solve(A, [1-h.sum()/60, -(h*x).sum()/60]); return h/60+e*(a+b*x)


SWING = swing()


# ---- which bones move which points --------------------------------------------------------
class Binding:
    """How much of every bone there is at every place in and around a body.

    `solid` says how far points are from the body, less than nothing inside. Each place belongs to the limb
    it lies on, and at a joint the two sides run into each other through the flesh, never across a gap. Limbs
    too thin for the grid share out what their parent has there on a finer one."""

    def __init__(self, skeleton, solid, lo, hi, cells=190, limbs=None, sheet=False):
        self.s = skeleton; use = [i for i, l in enumerate(skeleton.limbs) if l.kind not in ("eye", "lid") and (limbs is None or i in limbs)]; self.sheet = [i for i in use if skeleton.limbs[i].kind != "body" or not skeleton.limbs[i].on] if sheet else []; self.wings = [i for i in use if skeleton.limbs[i].kind == "wing"]; size = float(np.max(hi-lo)); h = size/cells; thick = np.array([np.median(l.wide) for l in skeleton.limbs]); self.levels = []
        thin = {i for i in use if skeleton.limbs[i].on and skeleton.limbs[i].kind != "wing" and thick[i] < 1.7*h}; big = [i for i in use if i not in thin]
        pad = 4*h; self.levels.append(self.level(big, solid, lo-pad, hi+pad, h)); groups = {}
        for i in sorted(thin, key=skeleton.depth):
            if skeleton.up[i] not in thin: groups.setdefault(skeleton.up[i], []).append(i)
        for top, some in groups.items():                                # thin limbs that start close together share a grid
            while some:
                first = some.pop(0); near = [i for i in some if np.linalg.norm(skeleton.limbs[i].joints[0]-skeleton.limbs[first].joints[0]) < 14*thick[first]]; some = [i for i in some if i not in near]; own = [first, *near]
                own += [i for i in thin if skeleton.up[i] in own]; q = np.concatenate([skeleton.limbs[i].line for i in own]); w = max(thick[i] for i in own); f = max(np.median([thick[i] for i in own])/3.6, np.ptp(q, 0).max()/150)
                self.levels.append((top, *self.level([top, *own], solid, q.min(0)-3.5*w, q.max(0)+3.5*w, f)))

    def level(self, own, solid, lo, hi, h):
        s = self.s; mid = np.round(lo/h)*h; n = np.ceil((hi-mid)/h).astype(int)+1; axes = [mid[k]+h*np.arange(n[k]) for k in range(3)]; grid = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3).astype("f4")
        d = solid(grid, 3*h).reshape(n); inside = d < 0; inside |= (d < .87*h) & ~binary_dilation(inside)       # a sheet thinner than the grid still counts
        P = grid[inside.ravel()]; far = np.empty((len(own), len(P)), "f4"); along = np.empty_like(far)
        def one(k): far[k], along[k] = s.limbs[own[k]].near(P)
        list(POOL.map(one, range(len(own)))); who = far.argmin(0); u = along[who, np.arange(len(P))]; own = np.array(own); count = np.array([max(1, len(s.limbs[i].joints)-1) for i in own])
        bone = s.start[own[who]]+np.minimum(np.floor(u).astype(int), count[who]-1); wide = np.array([np.interp(u[who == k], np.arange(len(s.limbs[i].wide))/SPAN, s.limbs[i].wide).astype("f4") if (who == k).any() else 0 for k, i in enumerate(own)], object); r = np.empty(len(P), "f4")
        for k in range(len(own)): r[who == k] = wide[k]
        spread = np.zeros(n, "f4"); spread[inside] = np.clip(.52*r*np.array([min(1, s.limbs[i].flat*1.1) for i in own])[who], .8*h, None); rounds = int(np.clip(np.ceil(3.2*(spread.max()/h)**2), 6, 260)); flow = np.minimum(spread**2/(2*h*h*rounds), .166).astype("f4")
        label = np.full(n, -1); label[inside] = who; names = np.unique(bone); out = {}
        places = np.full(n, -1); places[inside] = bone; index = distance_transform_edt(~inside, return_distances=False, return_indices=True)

        def spreads(b):
            limb = int(np.searchsorted(s.start, b, "right")-1); kin = {limb}; up = limb
            for _ in range(2):
                up = s.up[up] if up >= 0 else -1
                if up >= 0: kin.add(up)
            for i in own:
                j = s.up[i]
                if j == limb or j >= 0 and s.up[j] == limb: kin.add(int(i))
            at = np.argwhere(places == b); reach = int(3.2*spread.max()/h)+2; a, z = np.maximum(at.min(0)-reach, 0), np.minimum(at.max(0)+reach+1, n); box = tuple(slice(i, j) for i, j in zip(a, z))
            open_ = np.isin(label[box], [k for k, i in enumerate(own) if int(i) in kin]); l = s.limbs[limb]
            if l.on: q = np.stack(np.meshgrid(*(axes[k][a[k]:z[k]] for k in range(3)), indexing="ij"), -1); open_ |= inside[box] & (np.linalg.norm(q-l.joints[0], axis=-1) < 2*l.reach)
            w = (places[box] == b).astype("f4"); f = flow[box]*open_; ties = []
            for k in range(3):                                          # what crosses from one cell to the next, only through flesh
                i, j = [slice(None)]*3, [slice(None)]*3; i[k], j[k] = slice(1, None), slice(None, -1); i, j = tuple(i), tuple(j); ties.append((i, j, np.minimum(f[i], f[j])*(open_[i] & open_[j])))
            for _ in range(rounds):
                add = np.zeros_like(w)
                for i, j, g in ties: q = g*(w[i]-w[j]); add[j] += q; add[i] -= q
                w += add
            return b, box, w
        for b, box, w in POOL.map(spreads, names): full = np.zeros(n, "f4"); full[box] = w; out[int(b)] = full
        total = np.maximum(sum(out.values()), 1e-6); soft = ~inside

        def beyond(b): w = (out[b]/total)[tuple(index)]; g = gaussian_filter(w, 1.); return b, np.where(soft, g, w).astype("f4")      # cloth and hair outside follow the flesh nearest to them
        return dict(POOL.map(beyond, names)), mid, h

    @staticmethod
    def sample(level, p, bones=None):
        fields, lo, h = level; at = ((p-lo)/h).T; return {b: map_coordinates(f, at, order=1, mode="nearest", output="f4", prefilter=False) for b, f in fields.items() if bones is None or b in bones}

    def weights(self, p):
        """The four bones that move each point the most, and how they share it."""
        W = np.zeros((len(p), self.s.start[-1]), "f4"); cut = [slice(i, i+60000) for i in range(0, len(p), 60000)]

        def some(c):
            q, w = p[c], W[c]
            for b, v in self.sample(self.levels[0], q).items(): w[:, b] = v
            for top, *level in self.levels[1:]:
                held = np.arange(self.s.start[top], self.s.start[top+1]); have = w[:, held].sum(1); lo, h = level[1], level[2]; n = np.array(next(iter(level[0].values())).shape); near = np.flatnonzero((have > .001) & ((q > lo+h) & (q < lo+h*(n-2))).all(1))
                if not len(near): continue
                got = self.sample(level, q[near]); mine = sum(v for b, v in got.items() if b in held); other = sum(v for b, v in got.items() if b not in held); edge = smooth(0, 3*h, np.minimum(q[near]-lo-h, lo+h*(n-2)-q[near]).min(1)); all_ = np.maximum(mine+other, 1e-6)
                keep_ = 1-edge*other/all_
                for b in held: w[near, b] *= keep_
                for b, v in got.items():
                    if b not in held: w[near, b] += have[near]*edge*v/all_
            for own in [self.sheet] if self.sheet else [[i] for i in self.wings]:      # the skin of a wing goes with the bone that is as far out as it is
                held = np.concatenate([np.arange(self.s.start[i], self.s.start[i+1]) for i in own]); have = w[:, held].sum(1); some_ = np.flatnonzero(have > .001)
                if not len(some_) or len(held) < 2: continue
                v = q[some_]; limbs = [self.s.limbs[i] for i in own]; out = {l.name: outward(l.joints, v) for l in limbs if l.kind == "wing"}; past = np.clip(np.max([u/U[1] for U, u in out.values()], 0), 0, 9); k = []
                for l in limbs:
                    if l.kind == "wing": U, u = out[l.name]; far = np.maximum(np.maximum(U[:-1]-u[:, None], u[:, None]-np.r_[U[1:-1], np.inf]), 0)/(U[-1]/(len(U)-1)); k.append(np.exp(-far/.4)); continue
                    a, b = l.joints[:-1], l.joints[1:]; d = np.linalg.norm(v[:, None]-(a+b)/2, axis=2); near = np.exp(-(d-d.min(1, keepdims=True))/(.5*np.linalg.norm(b-a, axis=1).mean())); k.append(near/near.sum(1, keepdims=True)*np.exp(-past/.4)[:, None])
                k = np.concatenate(k, 1); w[np.ix_(some_, held)] = have[some_, None]*k/np.maximum(k.sum(1, keepdims=True), 1e-12)
        list(POOL.map(some, cut)); return W

    def bind(self, p, W=None, loose=0., whole=None, middle=None):
        """Everything the GPU needs to move these points. `whole` numbers pieces that are too hard to bend."""
        s = self.s; W = self.weights(p) if W is None else W
        if whole is not None:
            n = whole.max()+1; size = np.maximum(np.bincount(whole, minlength=n), 1); mean = np.stack([np.bincount(whole, W[:, b], n) for b in range(W.shape[1])], 1)/size[:, None]; stiff = ~self.jointed(p, whole, n, mean); some = stiff[whole]; W = W.copy(); W[some] = mean[whole[some]]
        if W.shape[1] < 4: W = np.pad(W, ((0, 0), (0, 4-W.shape[1])))
        top = np.argpartition(-W, 3, axis=1)[:, :4]; w = np.take_along_axis(W, top, 1); w = w-np.partition(W, -5, axis=1)[:, -5:-4] if W.shape[1] > 4 else w; w[w < .002] = 0;   # what the fifth has is taken off the four, so none ever drops out at once
        w /= np.maximum(w.sum(1, keepdims=True), 1e-6)
        A, B = self.ends(); top = np.minimum(top, len(A)-1); out = np.zeros(len(p), BIND); out["bone"] = top; out["weight"] = np.round(w*65535); c = np.zeros((len(p), 3), "f4")
        for k in range(4):                                               # the middle of the limb beside each point
            a, v = A[top[:, k]], (B-A)[top[:, k]]; u = np.clip(((p-a)*v).sum(1)/np.maximum((v*v).sum(1), 1e-9), 0, 1)[:, None]; c += w[:, k:k+1]*(a+u*v)
        out["middle"] = c if middle is None else np.where(np.isfinite(middle), middle, c); out["loose"] = loose; return out

    def ends(self):
        A, B = [], []
        for l in self.s.limbs:
            j = l.joints if len(l.joints) > 1 else np.repeat(l.joints, 2, 0); A.append(j[:-1]); B.append(j[1:])
        return np.concatenate(A).astype("f4"), np.concatenate(B).astype("f4")

    def jointed(self, p, whole, n, mean):
        """Whether a joint lies well inside a piece, with a good share of it on either side."""
        out = np.zeros(n, bool)
        for i, l in enumerate(self.s.limbs):
            for k in range(1, len(l.joints)-1): a = self.s.start[i]+k; out |= (mean[:, a-1] > .2) & (mean[:, a] > .2)
        return out


def outward(joints, p):
    """How far out along a wing its joints and some points are. Where they lie front to back does not count."""
    way = joints[-1]-joints[0]; side = way*[1, 0, 1]; way = side if np.linalg.norm(side) > .5*np.linalg.norm(way) else way; way = way/max(np.linalg.norm(way), 1e-9); U = np.maximum.accumulate((joints-joints[0])@way)
    return U+np.arange(len(U))*1e-4*U[-1], (p-joints[0])@way


def lumps(corners, count):
    """Which separate piece every point belongs to."""
    t = np.asarray(corners).reshape(-1, 3); return connected_components(coo_matrix((np.ones(2*len(t), "u1"), (np.r_[t[:, 0], t[:, 1]], np.r_[t[:, 1], t[:, 2]])), (count, count)), directed=False)[1]


# ---- a mesh in a pose ---------------------------------------------------------------------
def told(R, T, late=None, swell=None):
    """Bones as the GPU reads them."""
    out = np.zeros((len(R), 8, 4), "f4"); out[:, :3, :3], out[:, :3, 3] = R, T; out[:, 3] = Rotation.from_matrix(R).as_quat()
    if late is not None: out[:, 4:7] = late
    if swell is not None: out[:, 7, 0] = swell
    return out


def bent(p, bind, bones):
    """What the GPU does, for a few points."""
    w = bind["weight"]/np.float32(65535); B = bones[bind["bone"]]; c = bind["middle"]; q = B[:, :, 3].copy(); flip = (q*q[:, :1]).sum(2) < 0; q[flip] *= -1; q = (q*w[..., None]).sum(1); q /= np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-9)
    M, L = (np.einsum("nk,nkij->nij", w, B[:, :, a:a+3]) for a in (0, 4)); v = p-c; t = 2*np.cross(q[:, :3], v); v = v+q[:, 3:]*t+np.cross(q[:, :3], t); s = 1+(w*B[:, :, 7, 0]).sum(1, keepdims=True)
    lag = np.einsum("nij,nj->ni", L[:, :, :3], p)+L[:, :, 3]; lag -= v*np.minimum(0, (lag*v).sum(1)/np.maximum((v*v).sum(1), 1e-12))[:, None]
    return np.einsum("nij,nj->ni", M[:, :, :3], c)+M[:, :, 3]+v*s+bind["loose"][:, None]*lag


def outer(p, bind, count, ways=26):
    """A few points of a mesh that show how far it reaches in any pose."""
    rng = np.random.default_rng(4); d = rng.normal(size=(ways, 3)); d /= np.linalg.norm(d, axis=1, keepdims=True); most = bind["bone"][np.arange(len(p)), bind["weight"].argmax(1)]; order = np.argsort(most, kind="stable"); at = np.searchsorted(most[order], np.arange(count+1)); keep = []
    for b in range(count):
        own = order[at[b]:at[b+1]]
        if len(own): own = own[::max(1, len(own)//20000)]; keep.append(own[(p[own] @ d.T).argmax(0)])
    return np.unique(np.concatenate(keep))


class Bent(Mesh):
    """A mesh at rest and the bones that bend it. Only the bones travel, and the GPU does the rest."""

    def __init__(self, rest, bind, bones, some):
        self.rest, self.bind, self.bones = rest, bind, bones; self.reach = self.positions = bent(rest.positions[some], bind[some], bones).astype("f4"); self.corners = rest.corners
        if hasattr(rest, "alive"): self.alive = rest.alive
