"""The neck of a figure from pictures and the collar that stands up round it.

Between a neck and a collar there is a gap no outline shows, so what the outlines hold between them is a cone. But in every picture the outline of the neck runs down and meets the collar in a corner.
From all sides those corners are the edge of the collar, and the neck goes on behind it as straight as it came."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import binary_opening, binary_propagation, distance_transform_edt, gaussian_filter, gaussian_filter1d, map_coordinates
from scipy.optimize import least_squares

from .spectacles import Lines

LINE = .16                                       # how much lighter or darker within a centimetre makes an edge
FREE = 2.8                                       # centimetres above a collar where nothing hides the neck any more
STEP = .1                                        # centimetres from one line to the next


def smooth(a, b, x): t = np.clip((x-a)/(b-a), 0, 1); return t*t*(3-2*t)


AROUND = np.radians(np.arange(0, 360, 5)); WAYS = np.stack((np.sin(AROUND), np.cos(AROUND)), 1)


class Collar:
    """Takes the gap out of a solid. The neck is what lies behind a straight wall in every direction, `far` says how far out each stands from `mid`, and `edge` how high the collar comes, by degrees from the back. It leans forward as it rises."""

    def __init__(self, mid, far, edge, floor, lean, z0): self.mid, self.far, self.edge, self.floor, self.lean, self.z0 = np.asarray(mid, float), far, edge, floor, lean, z0

    open, fall = None, 0.
    leaf = None                                  # a shirt collar that stands up in it
    front = None                                 # the picture that shows the opening
    nape = None                                  # how far outside its wall the neck is where the outlines have it again, and how fast it goes on outwards there, by degrees from the back
    seen = None                                  # heights downwards, and where the skin between both sides of an open collar ends left and right

    def neck(self, p):
        """How far places lie outside the neck, and where they lie from its middle."""
        v = p[:, :2]-self.mid+np.outer(p[:, 2]-self.z0, [0, self.lean]); return (v @ WAYS.T-self.far).max(1), v

    def __call__(self, p, out):
        i = np.flatnonzero((p[:, 2] > self.floor-6) & (p[:, 2] < self.edge.max()+4) & (np.linalg.norm(p[:, :2]-self.mid, axis=1) < 16) & (out < 3))
        if not len(i): return out
        q = p[i]; d, v = self.neck(q); z = q[:, 2]; side = np.degrees(np.arctan2(v[:, 0], v[:, 1])); over = np.interp(side, np.arange(-180, 181), self.edge)-z      # below the edge
        deep_, wide = self.far[36], (self.far[18]+self.far[54])/2; ahead = -v[:, 1]/deep_; gap = .45+.75*smooth(-.2, .7, ahead); deep = 2.2+1.6*smooth(-.2, .7, ahead); clear = .05-d
        above = np.maximum(np.maximum(np.maximum(over, clear), np.maximum(-over-1.8, d-gap-1.2)), (ahead-.3)*4)      # higher up nothing hides the neck, and the outlines have it. Hair that hangs further out is no part of the gap
        hollow = np.maximum(np.maximum(clear, d-gap*(1-smooth(.4, 1., over/deep))), np.maximum(over-deep, -over))
        room = np.minimum(above, np.maximum(hollow, (ahead-.1)*4)); rim = np.maximum(np.maximum(np.abs(d-gap-.22)-.22, np.maximum(-over, over-1.2)), (ahead+.1)*4)
        up = -over; has_ = np.maximum(np.maximum(out[i], -room), np.where((up > 0) & (up < 3), d-.1-.25*up-9*smooth(1.6, 3, up), -9))      # what the outlines have above it comes in to the neck little by little
        neck = np.maximum(d, np.maximum(-over-.6-3.4*smooth(-1, -.3, ahead), self.floor-3-z)); has = np.minimum(has_, rim); k = .35; h = np.clip(.5+(has-neck)/(2*k), 0, 1)      # the neck flows into what it stands in
        out = out.copy(); out[i] = has+(neck-has)*h-k*h*(1-h); out[i] = out[i] if self.nape is None else self.goes_on(d, up, side, out[i]); out = out if self.open is None else self.parted(p, out); return out if self.leaf is None else self.stands(p, out)

    def goes_on(self, d, up, side, out):
        """The back of the neck just above a collar. The outlines have the edge of the cloth there and hair that touches it, so it goes from the wall below in one sweep to where they have it alone."""
        far, fast = (np.interp(side, np.arange(-180, 181, 5), v) for v in self.nape); t = np.clip(up/FREE, 0, 1); lies = far*t*t*(3-2*t)+fast*FREE*t*t*(t-1)+fast*np.maximum(up-FREE, 0)
        much = smooth(-.2, .3, up)*(1-smooth(FREE-.8, FREE+.8, up))*(1-smooth(.9, 1.3, d))*(1-smooth(95, 110, np.abs(side))); return out+much*(np.clip(d-lies, -2, 2)-out)

    def folded(self, p):
        """How far places lie outside the leaf either side of the neck, and where its wall to the neck, its fold, its front edge and its ridge are there."""
        a, c, b, t, w = self.leaf; x, y, z = np.abs(p[:, 0]-self.mid[0]), p[:, 1], p[:, 2]; s = np.clip((y-c[1])/a[1], 0, 1.4); bow = 4*s*(1-s); top = c[2]+s*a[2]+bow*w[1]; down = np.clip(top-z, 0, None)
        inner = c[0]+s*a[0]+bow*w[0]+down*b[0]/-b[2]-.12; outer = inner+.34+np.minimum(down, -t[2])*(t[0]-b[0])/-t[2]; face = c[1]+np.clip(c[2]-z, 0, None)*(b[1]/-b[2]+(t[1]/-t[2]-b[1]/-b[2])*np.clip((x-inner)/np.maximum(outer-inner, .1), 0, 1))-.08
        return np.maximum.reduce([z-top, inner-x, x-outer, face-y, y-c[1]-1.25*a[1], c[2]+t[2]-1-z]), inner, outer, face, top

    def stands(self, p, out):
        """The leaf up from the lapel to its ridge, and folded over outwards from there."""
        a, c, b, t, w = self.leaf; low = c[2]+t[2]-1; x = np.abs(p[:, 0]-self.mid[0]); i = np.flatnonzero((p[:, 2] > low-1.6) & (p[:, 2] < c[2]+a[2]+1.5) & (x > c[0]-2.5) & (x < c[0]+t[0]+2.5) & (p[:, 1] > c[1]-4) & (p[:, 1] < c[1]+a[1]+3) & (out < 4))
        if not len(i): return out
        q = p[i]; x, y, z = x[i], q[:, 1], q[:, 2]; leaf, inner, outer, face, top = self.folded(q); clear = .05-self.skin(q); near = np.maximum.reduce([clear, x-inner, low+.2-z, face+.1-y, y-c[1]-1.15*a[1], z-top-1.2]); over = np.maximum.reduce([top-z, x-outer-.3, c[0]-2.5-x, y-c[1]-.95*a[1], z-top-1.4, clear])
        ahead = np.maximum.reduce([y-face, x-outer+.02, c[0]-1.8-x, low+.9-.5*np.clip(face-y, 0, None)-z, clear])      # the lapel it stands in falls away before it
        out = out.copy(); out[i] = np.minimum(np.maximum(out[i], -np.minimum(np.minimum(near, over), ahead)), leaf); return out      # nothing between it and the neck, over it or before it

    def by(self, p, sides, reach=(1.1, 2.4)):
        """Which of some pictures, by the degrees they stand round to, show each face of the leaf best, and how much of a place is leaf."""
        far, inner, outer, face, _ = self.folded(p); x = p[:, 0]-self.mid[0]; within = np.abs(x) < .5*(inner+np.minimum(outer, inner+.4))+.02; x_ = np.abs(x); ahead = (x_ < outer+.04) & (p[:, 1] < face+.3) & (face-p[:, 1] > np.maximum(inner-x_, x_-outer)-.03); way = np.where(x > 0, -1, 1)*np.where(ahead, 0, np.where(within, -35, 35)); return np.argmin(np.abs((sides-way[:, None]+180) % 360-180), 1), np.where(x_ > outer+.04, 1-smooth(1.1, 2.4, np.abs(far)), 1-smooth(*reach, np.abs(far)))*smooth(.15, .45, self.skin(p))      # the cloth it lies on is seen with it, the skin before it is not

    def settle(self, solid):
        """How the neck goes on above the collar behind, and how far before its wall the chest stands where the collar closes, from the solid itself."""
        a = np.radians(np.arange(-110, 111, 5)); wall = np.interp(a % (2*np.pi), np.r_[AROUND, 2*np.pi], np.r_[self.far, self.far[0]]); out = np.arange(-1, 3, .05); far = []
        for up in (FREE, FREE+.6):
            z = np.interp(np.degrees(a), np.arange(-180, 181), self.edge)+up; at = np.stack([self.mid[0]+np.sin(a)[:, None]*(wall[:, None]+out), self.mid[1]+np.cos(a)[:, None]*(wall[:, None]+out)-self.lean*(z-self.z0)[:, None], np.repeat(z[:, None], len(out), 1)], -1); has = solid(at.reshape(-1, 3)).reshape(len(a), -1) > 0
            far.append(np.where(has.any(1), self.neck(at.reshape(-1, 3))[0].reshape(len(a), -1)[np.arange(len(a)), has.argmax(1)], np.nan))
        ok = np.isfinite(far).all(0) & (np.array(far[0]) > -.95)
        if ok.sum() > len(a)/2: v = [gaussian_filter1d(np.interp(a, a[ok], np.array(q)[ok]), 2, mode="nearest") for q in (far[0], (far[1]-far[0])/.6)]; self.nape = [np.interp(np.arange(-180, 181, 5), np.degrees(a), q) for q in (v[0], np.clip(v[1], 0, np.maximum(3*v[0]/FREE, .15)))]
        if self.seen is None: return
        kept, self.open = self.seen, None; y = np.arange(0, 24, .1); p = np.c_[np.full(len(y), self.mid[0]), self.mid[1]-y, np.full(len(y), kept[0][-1])]; full = np.flatnonzero(solid(p) < 0)
        if len(full): self.fall = float(self.neck(p[full[-1:]])[0][0]); self.open = kept if self.fall > .8 else None

    def skin(self, p):
        """How far places lie outside the neck and the throat it goes over into."""
        d = self.neck(p)[0]; Z = None if self.open is None else self.open[0]; return d if Z is None else d-self.fall*smooth(.45, 1.05, (Z[0]-p[:, 2])/max(Z[0]-Z[-1], 1e-3))

    def parted(self, p, out):
        """Down an open collar the neck goes on to the throat, and from there the chest comes forward to where the collar closes. No outline shows it."""
        Z, left, right = self.open; more = 1 if self.leaf is None else 2; i = np.flatnonzero((p[:, 2] < Z[0]+2.4) & (p[:, 2] > Z[-1]) & (p[:, 1] < self.mid[1]) & (out < 3) & (p[:, 0] > left.min()-more) & (p[:, 0] < right.max()+more))
        if not len(i): return out
        q = p[i]; d, _ = self.neck(q); z = -q[:, 2]; inside = np.minimum(q[:, 0]-np.interp(z, -Z, left), np.interp(z, -Z, right)-q[:, 0])
        if self.leaf is not None: a, c, b, *_ = self.leaf; under = np.clip(c[2]-q[:, 2], 0, None); inside = np.maximum(inside, c[0]+under*b[0]/-b[2]-.12-np.abs(q[:, 0]-self.mid[0])-.4*np.clip(under+b[2]+1, 0, None))      # as wide as what stands up in it leaves it
        lies = self.skin(q); lies = np.where(q[:, 2] > Z[0]+.8, np.minimum(np.minimum(lies, 1.7-d), Z[0]+2.2-q[:, 2]), lies)      # how far before the skin a place is, and higher up it is the chin's
        out = out.copy(); out[i] = np.maximum(out[i], np.minimum(lies, inside+.15)); return out


    def opening(self, p, more=0.):
        """The places before the neck where a collar stands open, and how far inside its two edges they lie."""
        Z, left, right = self.open; i = np.flatnonzero((p[:, 2] < Z[0]+3) & (p[:, 2] > Z[-1]+.5) & (p[:, 1] < self.mid[1]) & (p[:, 0] > left.min()-.5-more) & (p[:, 0] < right.max()+.5+more)); z = -p[i, 2]; return i, np.minimum(p[i, 0]-np.interp(z, -Z, left), np.interp(z, -Z, right)-p[i, 0])

    def bare(self, p, n):
        """The places at an open collar, how much each is as the picture from the front shows it, skin and the edge of the cloth beside it, how much it is the cut side of that cloth, which no picture has, and the cloth it is cut from."""
        if self.open is None: return np.zeros(0, int), np.zeros(0), np.zeros(0), np.zeros(0, int)
        Z = self.open[0]; i, inside = self.opening(p, 3.5); z = p[i, 2]; ahead = -n[i, 1]/np.maximum(np.linalg.norm(n[i], axis=1), 1e-6)
        shown = np.maximum(smooth(-.05, .1, inside), smooth(-3.2, -2., inside)*smooth(Z[-1]+.5, Z[-1]+2, z)*(1-smooth(Z[0]-1, Z[0]+1, z)))*smooth(.25, .5, ahead); wall = smooth(-1., -.5, inside)*(1-smooth(.35, .7, ahead))*(1-smooth(Z[0]-.5, Z[0]+.5, z))*(1-shown)
        if self.leaf is not None: free = 1-self.by(p[i], np.zeros(1), reach=(.25, .6))[1]; shown, wall = shown*free, wall*free      # that is seen from both its sides
        keep = shown+wall > .01; return i[keep], shown[keep], wall[keep], i[(inside < -.4) & (inside > -4) & (ahead > .3) & (z < Z[0])]


def sides(q, v, mid, top, low):
    """The outline either side of the neck, from `top` down, as centimetres from its middle. Threads of hair are no outline."""
    s = np.exp(v.v[3]); Z = np.arange(top, low, -STEP); u = q.on(v(np.c_[np.tile(mid, (len(Z), 1)), Z])); out = []; y0, y1 = (int(np.clip(u[:, 1].min()-s, 0, q.tall-1)), int(np.clip(u[:, 1].max()+s, 1, q.tall))); own = np.zeros(q.mask.shape, bool)
    if y1 > y0: own[y0:y1] = distance_transform_edt(~(distance_transform_edt(q.mask[y0:y1] > .5) > .3*s)) < .3*s
    for side in (-1, 1):
        x = np.full(len(Z), np.nan)
        for a, (cx, cy) in enumerate(u):
            if not (0 <= cy < q.tall and 0 <= cx < q.wide) or not own[int(cy), int(cx)]: continue
            line = own[int(cy), int(cx):] if side > 0 else own[int(cy), int(cx)::-1]; j = int(line.argmin())
            if not line[j] and j: x[a] = (j-(cx-int(cx))*side)/s
        out.append((side, x))
    return Z, u, s, out


def found(pictures, views, face, tell=lambda *a: None, each=map):
    """The collar, or None where the pictures show no neck that goes on behind one."""
    chin, mid = face[:, 2].min(), np.array([face[:, 0].mean(), face[:, 1].mean()]); some = [k for k in pictures if k in views and pictures[k].close and not pictures[k].tip and pictures[k].over is None]
    if len(some) < 6: return None
    mid = mid+[0, 9]; corners, walls = [], []
    for k, (Z, u, s, both) in zip(some, each(lambda k: sides(pictures[k], views[k], mid, chin+3, chin-9), some)):
        v = views[k]; r = v.turn[0][:2]/np.linalg.norm(v.turn[0][:2])
        for side, x in both:
            ok = np.isfinite(x)
            if ok.sum() < 30: continue
            x = gaussian_filter1d(np.interp(np.arange(len(x)), np.flatnonzero(ok), x[ok]), 1.5); fall = np.gradient(x, STEP); n = int(np.argmin(np.where(ok, x, 99)[:100])); go = np.flatnonzero((fall > 1.1) & (np.arange(len(x)) >= n) & ok)
            if not len(go) or go[0]-n > 40 or fall[max(0, go[0]-5)] > .35: continue      # a bare neck goes over into its shoulders in a curve, and only a collar makes a corner
            g = max(n, go[0]-2); a = np.arctan2(*(side*r)); corners.append((a, Z[g])); h = np.arange(max(0, n-5), max(g-1, n+1)); walls += [(a, Z[i], x[i], 1/len(h)) for i in h]
    if len(corners) < 8: return None
    a, high = np.array(corners).T; b, z, x, much = np.array(walls).T; much = much*(1+4*(np.cos(b) < -.9)); z0 = float(np.median(z)); round_ = lambda t, a: t[0]*np.sin(a)+t[1]*np.cos(a)+np.hypot(t[2]*np.sin(a), t[3]*np.cos(a)); at_ = lambda t: round_(t, b)-t[4]*(z-z0)*np.cos(b); t = np.r_[0, 2, 4, 4., .2]
    for _ in range(12):                                                  # hair at the nape and a collar only ever make a neck look wider
        off = x-at_(t); w = np.sqrt(much/(1+(off/np.where(off > 0, .3, .7))**2)); t = least_squares(lambda s: np.r_[w*(at_(s)-x), .5*(s[2]-s[3]), .3*s[0], 3*(s[4]-.22)], t).x
    far = round_(t, AROUND); left = np.abs(at_(t)-x); at = np.degrees(a)
    # seen from the front a collar that rises to the back shows its back over its side, so the side is never higher than the outline, and may be lower
    M = np.stack([np.ones_like(a), np.cos(a), np.sin(a)], 1); rise = np.linalg.lstsq(M, high, rcond=None)[0]
    for _ in range(40): off = high-M @ rise; w = (.15+np.cos(a)**4)*np.where(off > 0, 1/(1+(off/.4)**2), 1.); rise = np.linalg.solve(M.T @ (M*w[:, None])+1e-6*np.eye(3), M.T @ (w*high))
    b = np.radians(np.arange(-180, 181)); edge = rise[0]+rise[1]*np.cos(b)+rise[2]*np.sin(b)-.3; tell("neck", far[::6].round(1), "leans", round(t[4], 2), "off by", np.quantile(left, [.5, .8]).round(2), "edge", edge[::30].round(1), "corners", len(corners)); c = Collar(mid, far, edge, chin-9., t[4], z0); c.seen = opened(pictures, views, c, chin, tell); c.leaf = leaf(pictures, views, c, tell) if c.seen is not None else None; return c


def opened(pictures, views, c, chin, tell=lambda *a: None):
    """Where the skin shows between the two sides of a collar, as the picture from the front has it: one even patch from the throat down, with the edges of the cloth round it."""
    some = [k for k in pictures if k in views and pictures[k].close and not pictures[k].tip and pictures[k].over is None and views[k].turn[1][1] > .97]
    if not some: return None
    k = max(some, key=lambda k: views[k].turn[1][1]); q, v = pictures[k], views[k]; s = np.exp(v.v[3]); grey = gaussian_filter(np.sqrt(np.clip(q.rgb, 0, 1)).mean(2), .05*s); step = np.hypot(*np.gradient(grey))*s; edge = c.edge[0]; at = lambda x, z: q.on(v(np.c_[x, np.full(len(x), c.mid[1]-c.far[36]), z]))
    seed = at(np.linspace(-1.5, 1.5, 9)+c.mid[0], np.full(9, edge+.5)).astype(int); near = at(np.array([-9., 9.])+c.mid[0], np.array([edge+1, chin-16])).astype(int); m = np.zeros(step.shape, bool); m[near[0, 1]:min(near[1, 1], q.tall), max(near[0, 0], 0):near[1, 0]] = True
    if not m.any(): return None
    even = m & (q.mask > .5) & (step < LINE); start = np.zeros(m.shape, bool); start[seed[:, 1].clip(0, q.tall-1), seed[:, 0].clip(0, q.wide-1)] = True; even = binary_opening(even, iterations=max(1, int(.12*s))); skin = binary_propagation(start & even, mask=even)
    Z = np.arange(edge+1, chin-16, -STEP*2); mid = at(np.full(len(Z), c.mid[0]), Z); left, right, rows = [], [], []
    for z, (cx, cy) in zip(Z, mid):
        if not 0 <= cy < q.tall: break
        x = np.flatnonzero(skin[int(cy)])
        if len(x) < s: break
        rows.append(z); left.append((x[0]-cx)/s+c.mid[0]); right.append((x[-1]-cx)/s+c.mid[0])
    tell("open collar", len(rows)*STEP*2, np.round(left[::10], 1), np.round(right[::10], 1))
    if len(rows)*STEP*2 < 4: return None         # it is closed
    c.front = k; return np.array(rows), gaussian_filter1d(np.array(left), 4), gaussian_filter1d(np.array(right), 4)


def leaf(pictures, views, c, tell=lambda *a: None):
    """A shirt collar that stands up inside a jacket, the same on both sides: its ridge from beside the neck to a corner in front, its edge from there down to the lapel, and the edge of what is folded over, down to its tip.
    It is laid on the lines all the pictures from before draw at once. None where they draw no such thing."""
    some = [k for k in pictures if k in views and pictures[k].close and not pictures[k].tip and pictures[k].over is None and views[k].eye[1] < -.35]
    if len(some) < 3: return None
    s = np.linspace(0, 1, 24)[:, None]; blurs = .35, .2, .1; mid = np.array([c.mid[0], 0, 0]); eye = np.array([0, c.mid[1]-3, c.edge[90]-3]); L = {k: Lines(views[k], pictures[k], eye, blurs, .07, True) for k in some}
    def says(p, blur, held=None):
        a, k, b, t = p[:12].reshape(4, 3); w = p[12:]; out = []; bow = 4*s*(1-s); lines = k+a*s[::-1]+bow*[w[0], 0, w[1]], k+b*s, k+t*s
        for i, n in enumerate(some):
            for f in (1, -1):
                for j, q in enumerate(lines):
                    if j == 2 and f*views[n].eye[0] < -.6: continue      # the fold is behind it there
                    out.append(L[n].says(q*[f, 1, 1]+mid+(0 if held is None else held[i]), blur, False))
        return out
    first = lambda *k: np.r_[1.2, 3.4, 2.5, k, .1, -.2, -3.8, 2., .3, -3.8, 0, 0]; wide = c.far[18]; before = c.mid[1]-c.far[36]
    # its corner in front lies between a leaf's height under the back of the collar and just over the front of it. In one that rises steeply the first of these is the higher one
    tries = [first(x, y, z) for x in np.arange(wide-.9, wide+2.2, .4) for y in np.arange(before-1.5, c.mid[1]+1, .5) for z in np.arange(*sorted((c.edge[180]-3, c.edge[0]+.5)), .5)]; p0 = max(tries, key=lambda p: np.mean([o.mean() for o in says(p, .35)])); x = np.r_[p0, np.zeros(3*len(some))]; hold = np.array([.7, .5, .7, .6, .6, .6, 4.8, 2.4, 2.4, 3, 1.8, 1.8])
    for blur in blurs: x = least_squares(lambda x: np.r_[np.concatenate([1-o for o in says(x[:14], blur, x[14:].reshape(-1, 3))]), (x[:12]-p0[:12])*hold, 4*x[12:14], 14*x[14:]], x, max_nfev=25, x_scale=np.r_[np.full(12, .2), .1, .1, np.full(3*len(some), .05)]).x
    good = float(np.mean([o.mean() for o in says(x[:14], .1, x[14:].reshape(-1, 3))])); a, k, b, t = x[:12].reshape(4, 3); tell("a collar that stands", round(good, 2), "ridge", a.round(1), "corner", k.round(1), "edge", b.round(1), "fold", t.round(1)); return (a, k, b, t, x[12:14]) if good > .45 else None
