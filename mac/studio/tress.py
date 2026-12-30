"""Hair grown from its causes: where it is rooted, how a fibre bends, how it is combed, where it is cut and where it is held.

Nobody says how thick a head of hair is. Every hair lies on those rooted between it and where it now is, so its height is
the way it has come over the head times how closely hairs pack. A tail, a plait, a bun and a loc are one thing, a rope: a line
through space, the way its hairs run inside it, and as thick as the hair that is in it at each place.

    head = Head(points, ways_out, middle)          # what hair lies on, in cm
    path, wide, lock = grow(head, roots, ways_out, edge, cut, ropes, seed=3)

Head, frames, inside, locks and shade know nothing of haircuts and serve any other strands."""
from dataclasses import dataclass, replace
from zlib import crc32

import numpy as np
from scipy.ndimage import gaussian_filter, grey_dilation, map_coordinates
from scipy.spatial import cKDTree

from .crew import hands
from .sculpt import norm, xyz
from .threads import batches, together

TAU = 2*np.pi
POINTS = 1.25e6                                  # as many as one head may have near the lens, about 150 MB of them


def ramp(a, b, x):
    t = np.clip((x-a)/(b-a), 0, 1)
    return t*t*(3-2*t)


def chance(seed, why):
    """Dice of their own for each question. The first thousand hairs throw the same however many grow after them, so a
    head seen from afar is the same head with fewer hairs."""
    return np.random.default_rng([seed, crc32(why.encode())])


def edged(e):
    """How hair grows `e` cm inside the edge of growth, next to deep inside: how much of it, how thick a hair is, and how long one may get.
    No edge is a line. The first hairs stand alone, and are short and fine."""
    return ramp(-.9, 2.4, e)**1.6, .4+.6*ramp(-.6, 2.2, e), ramp(-1.2, 1.8, e)


# What hair lies on.

class Head:
    """The skin hair lies on: points `p` in cm with the ways out `n`. `o` is the middle between the eyes."""
    def __init__(self, p, n, o, ears=None):
        self.p, self.n, self.o = np.asarray(p, float), np.asarray(n, float), np.asarray(o, float)
        self.tree, self.mid = cKDTree(self.p), self.o+[0, 1, 1.5]
        v = self.p-self.mid
        skull = v[:, 2] > -9                                    # without ears and neck, for reach()
        if ears is None: skull &= np.abs(v[:, 0]) < 7.6
        else:
            x, y, z = (self.p-self.o).T
            front, back, top = ears[(x < 0).astype(int)].T
            skull &= (y < front) | (y > back) | (z > top)
        self.far = np.linalg.norm(v[skull], axis=1)
        self.ways = cKDTree(v[skull]/self.far[:, None])

    def feel(self, q):
        """How far out of the skin points are, and which way out is there."""
        flat = q.reshape(-1, 3)
        far, i = self.tree.query(flat, 6, workers=hands() if len(flat) > 4000 else 1)
        w = 1/(far+.15)**2
        w /= w.sum(1, keepdims=True)
        out = norm((self.n[i]*w[..., None]).sum(1))
        d = ((flat-(self.p[i]*w[..., None]).sum(1))*out).sum(1)
        d = np.where((far[:, 0] > 2.5) & (d > 0), np.maximum(d, .8*far[:, 0]), d)
        return d.reshape(q.shape[:-1]), out.reshape(q.shape)

    def reach(self, way):
        """Where rays from the middle of the skull leave it."""
        way = norm(np.asarray(way, float))
        far, i = self.ways.query(way, 6)
        w = 1/(far+.02)**2
        return self.mid+way*((self.far[i]*w).sum(-1)/w.sum(-1))[..., None]


def frames(line, out=None):
    """Two directions across lines (..., K, 3) that never spin about them. Given the ways `out` of a surface under them,
    the second one keeps to those."""
    t = norm(np.gradient(line, axis=-2))
    if out is not None:
        b = norm(out-t*(out*t).sum(-1, keepdims=True)+1e-9)
        return np.cross(b, t), b
    a = np.empty_like(t)
    a[..., 0, :] = norm(np.cross(t[..., 0, :], [.31, .5, .81]))
    for k in range(1, t.shape[-2]):
        a[..., k, :] = norm(a[..., k-1, :]-t[..., k, :]*(a[..., k-1, :]*t[..., k, :]).sum(-1, keepdims=True))
    return a, np.cross(t, a)


def run(line):
    """How far along lines (..., K, 3) their points are, in cm."""
    step = np.linalg.norm(np.diff(line, axis=-2), axis=-1)
    return np.concatenate((np.zeros((*step.shape[:-1], 1)), np.cumsum(step, -1)), -1)


def along(path, s):
    """Points at the fractions `s` (n, K) of the paths (n, M, 3)."""
    M = path.shape[1]
    k = np.clip(s, 0, 1)*(M-1)
    i = np.minimum(k.astype(int), M-2)
    f, row = (k-i)[..., None], np.arange(len(path))[:, None]
    return path[row, i]*(1-f)+path[row, i+1]*f


# How hair lies.

class Rest:
    """Depth on either side of a surface in cm. A round comb bridges small hollows. What `falls` over it bends `falls` cm
    round at most, and hangs down from where the surface stands out furthest."""
    def __init__(self, p, cell, radius, reach=None, falls=0):
        self.cell = cell
        low = p[:, :2].min(0)-4*radius if len(p) else np.zeros(2)
        self.low = low
        # Keep the grid on the same cells when leaving out cloth below the ends.
        if reach is not None:
            p = p[(np.abs(p)<=reach).all(1)]
            if not len(p):
                self.depth = np.full((2,1,1),-50.,"f4")
                return
            start = p[:,:2].min(0)-4*radius
            self.low = start-np.remainder(start-low,cell)
        i, j = np.rint((p[:, :2]-self.low)/cell).astype(int).T
        n = int(4*radius/cell)
        d = np.full((2, i.max()+n+2, j.max()+n+2), -50., "f4")
        for side, a in zip((-1, 1), d): np.maximum.at(a, (i, j), side*p[:, 2])
        x = np.arange(-n, n+1)*cell
        d = grey_dilation(d, structure=(-x*x/radius)[None, :, None])
        if falls:
            d = np.maximum.accumulate(d[..., ::-1], 2)[..., ::-1]
            x = np.arange(-int(2*falls/cell), int(2*falls/cell)+1)*cell
        d = grey_dilation(d, structure=(-x*x/(2*(falls or radius)))[None, None, :])
        self.depth = gaussian_filter(d, (0, .9, .9+.35*falls/cell))

    def __call__(self, x, z, side):
        return map_coordinates(self.depth, [(side > 0).astype(int), (x-self.low[0])/self.cell,
                                             (z-self.low[1])/self.cell], order=1, mode="constant", cval=-50)


class Temples:
    """The sides of the head, also on a portrait with no body below it."""
    def __init__(self, skin):
        self.ears = Rest(skin[abs(skin[:, 0]) > 4][:, [1, 2, 0]], .15, 1.35)

    def temples(self, x, y, z, extra=0.):
        return ramp(4, 5.5, abs(x))*ramp(6, 4.5, abs(y)-extra)*ramp(5.5, 4, z)*ramp(-9, -6, z)

    def over_ears(self, q, o, solid=False, loose=None):
        x, y, z = np.moveaxis(q-o, -1, 0)
        # Include the cheek and the wave behind the ear for loose hair.
        temple = self.temples(x, y, z, 0. if loose is None else loose[:, None])
        ear = temple > 0
        if ear.any():
            a = x[ear]
            high = self.ears(y[ear], z[ear], a)+(.55 if solid else .16)
            q[..., 0][ear] += np.sign(a)*np.maximum(0, high-abs(a))*temple[ear]
            x = q[..., 0]-o[0]
        return x, y, z


class Drape(Temples):
    """What a falling fibre rests on, relative to the eyes. Across the temples depth is measured
    out to the sides. Below the ears it is measured towards the chest or the back."""
    def __init__(self, skin, worn, hood, length=48):
        # Allow for the head, the comb and the extra run of a blunt cut.
        across = min(100,32+length)
        reach = (across,min(220,32+1.6*length),across)
        super().__init__(skin)
        self.coat = Rest(worn[:, [0, 2, 1]], .4, 3.2, reach, 7.)
        self.neck = Rest(worn[worn[:, 2] > -22][:, [1, 2, 0]], .3, 1.4,(32,32,32))
        self.hood = Rest(hood[:, [0, 2, 1]], .2, .8,reach) if len(hood) else None

        # Height of the slope outside the neck. A high collar is not the shoulder.
        x, y, z = worn.T
        slope = (abs(x) > 10) & (abs(x) < 14) & (abs(y-2) < 5) & (z < 32)
        self.shoulder = np.clip(z[slope].max(initial=-19), -19, -12)

    def spread(self, path, o):
        """A guide landing on the ridge slides furthest out. Those either side fan over
        the chest and back. Carry the same offset down the lock, leaving the cut level."""
        x, y, z = np.moveaxis(path-o, -1, 0)
        at = np.arange(len(path)), abs(z-self.shoulder).argmin(1)
        across = x[at]
        depth = y[at]-1.5
        slide = np.sign(across)*ramp(2, 8, abs(across))*8*np.maximum(0, 1-abs(depth)/8)**2
        if self.hood:
            # A lock caught inside the mouth of the hood cannot slide out over the shoulder.
            slide *= 1-ramp(-2, 0, depth)*ramp(0, 4, self.hood(across, z[at], np.ones_like(depth)))
        path[..., 0] += slide[:, None]*ramp(self.shoulder+5, self.shoulder-15, z)
        return path

    def part(self, path, o, own=None):
        """The approach to the shoulder decides for a whole lock, before any curl or stray.
        Neighbours that already went round opposite sides of the head are separate locks."""
        y, z = path[..., 1]-o[1]-1.5, path[..., 2]-o[2]
        near = np.exp(-((z-self.shoulder)/4)**2)
        depth = (y*near).sum(1)/np.maximum(near.sum(1), 1.e-12)
        if own is not None:
            centre = np.bincount(own, depth)/np.maximum(1, np.bincount(own))
            depth = np.where(abs(depth-centre[own]) < 2, centre[own], depth)
        return np.where(depth > 0, 1, -1)

    def lay(self, q, o, side, solid=False, loose=None):
        x, y, z = self.over_ears(q, o, solid, loose)
        low = z < 1
        if low.any():
            x, y, z, side = x[low], y[low], z[low], np.broadcast_to(side, low.shape)[low]
            # Beside the neck the nearest way out is often sideways. Give up that
            # route gradually as the shoulder takes the weight of the lock.
            neck = (abs(x) > 4) & (z > self.shoulder+.5)
            part = np.ones_like(z)
            if neck.any():
                a, b, c = x[neck], y[neck], z[neck]
                out = np.maximum(0, self.neck(b, c, a)+.9-abs(a))
                x[neck] += np.sign(a)*out*ramp(3, 1, out)*ramp(self.shoulder+.5, self.shoulder+6, c)
                q[..., 0][low] = x+o[0]
                part[neck] -= ramp(3, 1.5, out)*ramp(self.shoulder-2, self.shoulder+11, c)
                if loose is not None:
                    # A lock ending above the shoulder need not part over it.
                    short = loose*ramp(self.shoulder+1, self.shoulder+4, q[:, -1, 2]-o[2])
                    part[neck] *= 1-np.broadcast_to(short[:, None], low.shape)[low][neck]*ramp(3, 1.5, out)
            floor = self.coat(x, z, side)+(.65 if solid else .3)
            # Keep the order through the thickness of the sheet, including on contact.
            loft = .25 if solid else .14*np.maximum(0, side*(y-1.5))
            press = floor+loft-side*y
            # It feels what is below before it lies on it, so no hair is bent at one height.
            depth = side*y+part*(np.maximum(0, press) if solid else np.logaddexp(0, press/1.2)*1.2)
            if self.hood:
                # Between two layers the fibre gives up its loft, down to the thickness of the gap.
                roof = self.hood(x, z, side)-1.1
                room = np.maximum(roof-floor, 0)
                under = np.minimum(floor+room, depth) if solid else floor+room*np.tanh((depth-floor)/(room+.01))
                depth += (under-depth)*ramp(-6, -11, z)*(side > 0)*ramp(-1, 2, roof)*(depth > floor)
            q[..., 1][low] += (side*depth-y)*ramp(1, -9, z)
        return q

    def fill(self, bulk, level, o):
        """The soft density used to draw distant locks can only fill the same space as the fibres."""
        at = np.argwhere(bulk.near >= level)
        p = bulk.low+bulk.step*at
        # A short sheet hangs clear of the shoulder. Cutting at the neck would notch its hem.
        if not self.hood:
            low = p[:, 2] < o[2]+self.shoulder+2
            p, at = p[low], at[low]
        q = self.lay(p.copy(), o, np.where(p[:, 1] > o[1]+1.5, 1, -1), solid=True)
        bulk.near[tuple(at[np.linalg.norm(q-p, axis=1) > .05].T)] = 0


class Ground:
    """What long hair hangs over, as it is at one moment: `p` are points and `t` triangles of it, in cm from the eyes, the way it
    was when the hair was combed. Later it has folds and has moved. Depth is measured as a Drape does it."""
    cell = .5

    def __init__(self, p, t, low, high):
        # Two cells more than the hair, and the chest from the neck down.
        self.low = np.array([low[0], low[2]])-1
        self.size = tuple(np.ceil((np.array([high[0], -6])+1-self.low)/self.cell).astype(int))
        near = ((p[:, [0, 2]] > self.low-6) & (p[:, [0, 2]] < [high[0]+7, 3])).all(1)
        self.take = np.flatnonzero(near)
        self.t = (np.cumsum(near)-1)[t[near[t].all(1)]]
        self.rest = self.depth(p[self.take])

    def depth(self, p):
        """How far out it is, on the front and on the back. It changes smoothly as the points move."""
        p = np.concatenate((p, p[self.t].mean(1)))
        at = (p[:, [0, 2]]-self.low)/self.cell
        p, at = (k[((at >= 0) & (at < np.array(self.size)-1)).all(1)] for k in (p, at))
        i = at.astype(int)
        # Each lifts the four spots around it, a little less where it is further off. The wider arches below take it on from there.
        cells = ((i[:, 0, None]+[0, 0, 1, 1])*self.size[1]+i[:, 1, None]+[0, 1, 0, 1])
        x, z = (((at[:, k, None]-i[:, k, None]-near)*self.cell)**2 for k, near in ((0, [0, 0, 1, 1]), (1, [0, 1, 0, 1])))
        d = np.zeros((2, *self.size), "f4")
        for side, a in zip((-1, 1), d):
            np.maximum.at(a.reshape(-1), cells.ravel(), (side*p[:, 1, None]-x-z/3).astype("f4").ravel())
        x = np.arange(-8, 9)*self.cell
        d = grey_dilation(d, structure=(-x*x/2.2)[None, :, None], mode="nearest")
        d = np.maximum.accumulate(d[..., ::-1], 2)[..., ::-1]                      # and hair hangs down from where it stands out furthest
        x = np.arange(-14, 15)*self.cell
        d = grey_dilation(d, structure=(-x*x/14)[None, None, :], mode="nearest")
        return gaussian_filter(d, (0, .7, .7), mode="nearest")

    def now(self, p):
        """For Worn: where the map is, and at each place how far out it was and how much further it is now."""
        more = self.depth(p)-self.rest
        far = np.maximum(abs(more)-4, 0)
        more = np.sign(more)*(np.minimum(abs(more), 4)+3*np.tanh(far/3))           # an arm that is raised throws no hair
        head = np.array([*self.low, 1/self.cell, 0, *self.size, 0, 0], "f4")
        return np.concatenate((head, np.stack((self.rest, more), -1).astype("f4").ravel()))


def fall(head, r, n, comb, length, K, *, volume=1., lift=None, coil=0., stiff=2.2, hold=9., face=0., body=None, hanging=None, rng):
    """Hairs laid down from their roots: combed one way, drawn by their weight, resting on the head and on what grows there.
    `lift` is how steeply it leaves the skin, `coil` stands by itself. `face` keeps hair out of the face. `body` pushes points out of what is below the head."""
    ds, keep = (length/(K-1))[:, None], None
    keep = np.exp(-ds/stiff)*(1-coil)+coil
    p, s, lain = r.copy(), np.zeros(len(r)), np.zeros(len(r))
    # Over the temples hair leaves the skin nearly tangent, then follows
    # the turn of the skull until it clears the ear.
    def side(p, m):
        z = p[:, 2]-head.o[2]
        return (1-coil)*ramp(.45, .94, np.abs(m[:, 0]))*ramp(8, 3, z)*ramp(-7, -2, z)
    rise = .35+.5*volume if lift is None else lift
    t = norm(comb(r, n)+n*rise*(1-.2*coil)*(1-.82*side(r, n))[:, None])
    t = norm(t*(1-coil)+n*coil+rng.normal(0, .12+.1*coil, r.shape))
    across = 0.
    if hanging is not None:
        # Only the ear and cheek carry the hanging sheet. The crown above
        # and shoulders below must not widen its support.
        skin = head.p-head.o
        rim = Rest(skin[skin[:, 2] < 2][:, [1, 2, 0]], .15, 1.35, (12, 7, 15), falls=4.)
        x, y, z = (r-head.o).T
        drop = hanging*ramp(4, 6, abs(x))*ramp(-8, -6, y)*ramp(5, 1, y)*ramp(8, 5, z)
        t = norm(t+([0, 0, -1]-t)*drop[:, None])
    out = [p.copy()]
    for _ in range(K-1):
        q = p+t*ds
        d, m = head.feel(q)
        close = side(q, m)
        if hanging is not None:
            # The weight below the ear draws a lock down over the rim. It
            # cannot follow the skin back in or turn round either edge.
            x, y, z = (q-head.o).T
            across = hanging*ramp(4, 6, abs(x))*ramp(8, 5, abs(y))*ramp(5, 1, z)
            d += across*(abs(x)-rim(y, np.maximum(z, -7), x)-d)
            m = norm(m*(1-across[:, None])+xyz(np.sign(x)*across, 0, 0))
            close *= 1-hanging
        s += ds[:, 0]
        top = .06+.052*volume*np.minimum(lain, 17)               # what already lies here
        on = ramp(3, .2, d-top)
        lain += ds[:, 0]*on*(1-across)
        want = comb(q, m)*(on*np.exp(-s/hold))[:, None]*1.6
        want -= m*(close*ramp(0, 1.6, d-top)*on*2.8)[:, None]
        want[:, 2] -= (.35+ramp(0, 7, s))*(1-.93*coil)
        if face:
            x, y, z = (q-head.o).T
            aside = face*ramp(-1.5, -5, y)*ramp(7.5, 5, z)*ramp(8.2, 5.5, np.abs(x))*ramp(-16, -9, z)
            if hanging is not None: aside *= 1-hanging*ramp(4, 6, abs(x))
            want += xyz(np.sign(x)*aside*2.2, aside*.8, 0)
        t = norm(t*keep+norm(want+1e-6)*(1-keep))
        if hanging is not None: t = norm(t+([0, 0, -1]-t)*across[:, None])
        low = np.maximum(top-d, 0)[:, None]
        t = norm(t-m*np.minimum((t*m).sum(1, keepdims=True), 0)*np.minimum(low*4, 1))
        p = q+m*low
        if body and not isinstance(body, Drape): p = body(p)
        out.append(p.copy())
    path = np.stack(out, 1)
    return body.spread(path, head.o) if isinstance(body, Drape) else path


def shoulders(o, wide=19., deep=9.5):
    """What hair of somebody known only down to the neck falls round: `wide` and `deep` in cm."""
    def push(q):
        x, y, z = (q-o).T
        y = y-1.5
        e = np.hypot(x/wide, y/deep)
        by = np.maximum(1/np.maximum(e, .3)-1, 0)*ramp(-13, -19, z)
        neck = np.maximum(1/np.maximum(np.hypot(x/6, y/6.6), .3)-1, 0)*ramp(-8, -11, z)
        return q+xyz(x*(by*.3+neck), (y+np.sign(y)*.3)*np.minimum(by, 1.5)+y*neck, 0)
    return push


def led(head, r, to, K, volume=1., side=None):
    """Hairs led over the head to where they are held."""
    p, s, out = r.copy(), np.zeros(len(r)), [r.copy()]
    for k in range(1, K):
        go = to-p
        left = np.linalg.norm(go, axis=1, keepdims=True)
        if side is not None:
            # Leave the part on either side before turning towards the tie.
            go[:, 0] += side*left[:, 0]*ramp(7, 0, s)
        d, m = head.feel(p)
        way = norm(go-m*(go*m).sum(1, keepdims=True)*ramp(1.5, 4, left))
        step = left/(K-k)*(1.12 if k < K-1 else 1)
        q = p+way*np.minimum(step, left)
        s += step[:, 0]
        d, m = head.feel(q)
        top = .05+.05*volume*np.minimum(s, 15)
        sink = np.maximum(d-top-.15, 0)*ramp(1.5, 5, left[:, 0])*.7
        p = q+m*(np.maximum(top-d, 0)-sink)[:, None]
        out.append(p.copy())
    out[-1] = np.broadcast_to(to, p.shape).copy()
    return np.stack(out, 1)


def hang(head, start, way, length, thick, K=90, body=None):
    """The lines of ropes that fall from `start` (m, 3), first the `way` they are held, `length` cm long and `thick` from
    their middle out."""
    p, t, st = start.copy(), norm(way), np.asarray(length)/(K-1)
    off = head.feel(start)[0]                                    # it moves off the skin little by little
    out = [p.copy()]
    for k in range(1, K):
        t = norm(t+np.array([0, 0, -1.])*np.reshape(st, (-1, 1))*.42)
        q = p+t*np.reshape(st, (-1, 1))
        d, m = head.feel(q)
        q = q+m*np.maximum(0, off+(thick-off)*min(1, k/14)-d)[:, None]
        if body and not isinstance(body, Drape): q = body(q)
        t = norm(.5*t+.5*norm(q-p))
        p = q
        out.append(p.copy())
    line = gaussian_filter(np.stack(out, 1), (0, 2, 0))
    line[:, 0] = start
    return body.spread(line, head.o) if isinstance(body, Drape) else line


def wind(at, up, size, turns=2.3, start=0.):
    """The line of a rope wound round its tie into a bun `size` cm from its middle out."""
    x = norm(np.cross(up, [.2, .3, 1]))
    y, s = np.cross(up, x), np.linspace(0, 1, 140)
    a, wide = start+TAU*turns*s, size*(1-.66*s)
    line = at+up*(size*(.28+.80*s))[:, None]+wide[:, None]*(np.cos(a)[:, None]*x+np.sin(a)[:, None]*y)
    return np.concatenate((at+(line[0]-at)*np.linspace(0, .9, 10)[:, None], line))


# Ropes.

def inside(line, wide, rho, phi, *, lay="loose", many=3, pitch=9., turn=0., flat=.8, out=None, at=None):
    """Hairs inside a rope, (n, K, 3).

    `line` (M, 3) is where the rope goes and `wide` how thick it is there, from the middle out. rho (0 to 1) and phi say
    where in it each hair lies. lay is "loose", "twist" or "braid" of `many` strands, once round every `pitch` cm. `turn`
    spins the hairs about each other, in radians per cm. `out` are the ways out of what the rope lies on. `at` (n, K) says
    where along the line, in cm, the points of each hair are, else all go from end to end."""
    s = run(line)
    M = int(max(len(line), 26*s[-1]/pitch if lay != "loose" else 0))
    if M > len(line):
        u = np.linspace(0, s[-1], M)
        pull = lambda v: np.stack([np.interp(u, s, c) for c in np.asarray(v).T], -1)
        line, wide, out, s = pull(line), np.interp(u, s, np.broadcast_to(wide, s.shape)), None if out is None else pull(out), u
    a, b = frames(line, out)
    wide = np.broadcast_to(wide, s.shape)
    if lay == "loose": many, rows, p, q = 1, line[None], 1., flat
    else:
        th = TAU*s/pitch+TAU*np.arange(many)[:, None]/many
        part = np.sqrt((2 if lay == "twist" else 3)/many)
        if lay == "twist": x, y, p, q = .52*np.cos(th)/part, .52*np.sin(th)/part, .56*part, .52*part
        else:                                                    # every strand crosses the others in turn, over one and under the next
            p, q = .62*part, .44*part
            x, y = np.sin(th)/part, 1.12*q*(np.sin if many % 2 else np.cos)((many-1)*th)
        rows = line+(x*wide)[..., None]*a+(y*wide)[..., None]*b
    way = norm(np.gradient(rows, axis=1))
    side = a[None]+0*rows if lay == "loose" else norm(np.cross(b, way))
    up = np.cross(way, side)
    which = (phi/TAU*many).astype(int) % many
    at = np.broadcast_to(s[None], (len(rho), M)) if at is None else at
    k = np.interp(at, s, np.arange(M))
    i = np.minimum(k.astype(int), M-2)
    f, row = (k-i)[..., None], which[:, None]
    spin = (phi*many)[:, None]+turn*at
    size = np.interp(k, np.arange(M), wide)*rho[:, None]
    pick = lambda v: v[row, i]*(1-f)+v[row, i+1]*f
    return pick(rows)+(p*size*np.cos(spin))[..., None]*pick(side)+(q*size*np.sin(spin))[..., None]*pick(up)


def locks(path, r, side, levels, seed=0, u=None, long=None, blunt=0.):
    """Neighbours gather: first in fine strands, then in locks, more towards their ends. Every level is (how many there are, how
    much they pull from 0 to 1, how far they wander in cm, how much they let go at the end). Hairs shorter than a few cm, going
    by `long`, join in less. Gives the paths and the lock of each hair, a number below how many the last level has."""
    N, K = path.shape[:2]
    u = np.linspace(0, 1, K) if u is None else u
    join = np.ones(N) if long is None else ramp(0, 6, long)
    free_ = .05 if long is None else np.clip(3/np.maximum(long, 1), .05, .35)[:, None]      # at the skin every hair stands by itself, or it shows between tufts
    place, own = np.column_stack((r, 3*side)), np.zeros(N, int)
    for k, (many, pull, roam, free) in enumerate(levels):
        many = max(1, min(int(many), N))
        rng = chance(seed, f"locks {k}")
        own = cKDTree(place[:many]).query(place, workers=hands())[1]
        mid = path[:many]
        apart = np.linalg.norm(mid[own][:, [K//2, -1]]-path[:, [K//2, -1]], axis=2).max(1)
        near = join*ramp(8, 4, apart)                            # what runs another way joins no lock
        tight = (near*(pull*rng.uniform(.55, 1.25, many)).clip(0, .96)[own])[:, None]*ramp(free_, .85+.2*free_, u)*(1-free*ramp(.6, 1, u))
        ph, f, far = rng.uniform(0, TAU, (many, 1, 3)), rng.uniform(.5, 1.4, (many, 1, 3)), rng.uniform(.3, 1, (many, 1, 1))
        wander = roam*far*(np.sin(TAU*f*u[:, None]+ph)-np.sin(ph))*u[:, None]**2 if roam else 0*mid
        if blunt: wander[..., 2] *= 1-blunt
        def gather(s): return path[s]+(mid[own[s]]-path[s])*tight[s][..., None]+wander[own[s]]*near[s, None, None]
        path = np.concatenate(together(gather, batches(N, 8000)))
    return path, own


class Bulk:
    """All the hair of a head as one density, in cm of fibre per cubic cm: how deep in it a place lies, which way is out of
    it, and where it ends."""
    def __init__(self, path, width, step=.45, fine=.4, broad=1.15):
        q = path.reshape(-1, 3)
        self.step, self.low = step, q.min(0)-3.5-2*step
        n = np.ceil((q.max(0)-self.low+3.5+2*step)/step)+1
        # The density and its two blurs need three floats per cell, even between distant locks.
        if not n.prod() <= 8*POINTS:
            from .schema import Problem
            raise Problem("hair", "The hair spreads too far. Give lengths in cm and reduce volume or wave, for example {length:30,volume:1}")
        n = n.astype(int)
        i = ((q-self.low)/step+.5).astype(int)
        fibre = (np.linalg.norm(np.gradient(path, axis=1), axis=2)*np.reshape(width, (-1, 1))).ravel()
        F = (np.bincount(np.ravel_multi_index(i.T, n), fibre, n.prod()).reshape(n)/step**3).astype("f4")
        self.near, self.wide = together(lambda s: gaussian_filter(F, s/step, truncate=3), (fine, broad))

    def at(self, F, q):
        at = ((q.reshape(-1, 3)-self.low)/self.step).T
        some = lambda s: map_coordinates(F, at[:, s], order=1, mode="nearest")
        return np.concatenate(together(some, batches(at.shape[1], 200000))).reshape(q.shape[:-1])

    def deep(self, q): return .5*self.at(self.near, q)+.5*self.at(self.wide, q)

    def out(self, q): return norm(-np.stack([self.at(g, q) for g in np.gradient(self.wide)], -1)+1e-9)

    def skin(self, level):
        """The surface where it thins out to `level`: points and triangles."""
        return outline(level-self.near, self.low, self.step)


def shade(path, width):
    """How much hair there is round each point of the paths: near 0 where a head of hair ends, and more the less light gets
    down there."""
    return Bulk(path, width).deep(path)


def outline(F, low, step):
    """The surface where a field crosses zero: a point in every cell it runs through, and a pair of triangles over every edge."""
    inside_, n = F < 0, np.array(F.shape)
    corner = np.stack(np.meshgrid([0, 1], [0, 1], [0, 1], indexing="ij"), -1).reshape(-1, 3)
    count = sum(inside_[tuple(slice(c, n[k]-1+c) for k, c in enumerate(q))].astype("i1") for q in corner)
    cell = np.argwhere((count > 0) & (count < 8))
    ids = np.full(n-1, -1)
    ids[tuple(cell.T)] = np.arange(len(cell))
    total, at = np.zeros(len(cell)), np.zeros((len(cell), 3))
    for i, a in enumerate(corner):
        for b in corner[i+1:]:
            if np.abs(a-b).sum() != 1: continue
            x, y = F[tuple((cell+a).T)], F[tuple((cell+b).T)]
            cut = np.flatnonzero((x < 0) != (y < 0))
            t = x[cut]/(x[cut]-y[cut])
            at[cut] += a+t[:, None]*(b-a)
            total[cut] += 1
    tri = []
    for k in range(3):
        a, b = np.eye(3, dtype=int)[[(k+1) % 3, (k+2) % 3]]
        lo = inside_[tuple(slice(1 if i != k else 0, n[i]-1) for i in range(3))]
        hi = inside_[tuple(slice(1, n[i]-1) if i != k else slice(1, n[i]) for i in range(3))]
        for way in (0, 1):
            e = np.argwhere(lo & ~hi if way else ~lo & hi)+1-np.eye(3, dtype=int)[k]
            q = np.stack([ids[tuple((e-d).T)] for d in (0*a, a, a+b, b)], 1)
            if not way: q = q[:, ::-1]
            q = q[(q >= 0).all(1)]
            tri.append(q[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3))
    return low+step*(cell+at/total[:, None]), np.concatenate(tri)


# A haircut.

@dataclass
class Cut:
    """What makes one part of a head of hair what it is. Lengths in cm, heights above the pupils."""
    length: float = 20.                          # from the root
    level: float = -10.                          # the height a blunt cut runs at
    blunt: float = 0.                            # 0 cut by length, 1 by level
    wave: float = .3                             # how far a curl goes from its middle
    pitch: float = 10.                           # and how long one is
    coil: float = 0.                             # tight curls stand by themselves
    round: float = 0.                            # how far coils were cut to one round outline
    volume: float = 1.
    clump: float = .5
    loose: float = 1.
    wet: float = 0.
    part: float = 0.                             # where hair divides at the brow
    sweep: float = .45                           # how far it is combed back, 1 being straight back
    face: float = 1.                             # how far it is kept out of the face
    down: float = 0.                             # or combed forward over the brow: 1 straight down, less to both sides
    shaved: float = 0.                           # how short the sides are
    fade: float = 1.                             # whether they run into what is longer, or end at a line
    strip: float = 0.                            # a mohawk this wide is all that stays long
    one: int = 0                                 # 1 or -1 shaves only the left or the right
    layers: float = 0.                           # how much shorter hair is the higher it is rooted
    lift: float = 0.                             # how far it is made to stand up
    nape: float = 0.                             # what is rooted there is no longer than this, if anything


@dataclass
class Rope:
    """Some of the hair, led somewhere and held."""
    take: object                                 # which roots, a mask
    at: object = None                            # where it is tied
    over: object = None                          # or the line over the head that takes up roots on its way, (M, 3)
    lay: str = "loose"                           # loose, twist or braid
    many: int = 3                                # of so many strands
    end: str = "fall"                            # fall, wind, or stop where the line does
    length: float = 25.                          # what falls
    size: float = 0.                             # of the bun, from its middle out
    wide: float = 0.                             # of the rope, if not as thick as its hair
    raised: float = .35                          # how far a line over the head stands on it, in widths
    patches: int = 0                             # or every one of so many small places grows a rope of its own
    parted: bool = False                         # comb aside before gathering
    fan: float = 0.                              # room for a wave beyond the tie
    knot: object = None                          # where the gathered hairs reach the tie, once grown


def beside(q, cut):
    """How far to the left or right of the part places on the head are. Towards the crown it runs to the middle."""
    return q[:, 0]-cut.part*np.clip((6-q[:, 1])/12, 0, 1)


def combed(head, cut):
    """Which way hair is combed at a place: aside from the part, back from the brow and round the crown."""
    o, back_ = head.o, ramp(.8, 1.05, cut.sweep)
    def way(q, m):
        x, y, z = (q-o).T
        side = np.tanh(2.2*beside(q-o, cut))*(1-back_)
        front, back, top = ramp(1, -7, y), ramp(2.5, 7, y), ramp(1, 8, z)
        if cut.down: v = xyz((.05+.3*(1-cut.down))*x+1.7*(1-cut.down)*side, -1, -.55)
        else: v = xyz(side*(1.1-back)+.1*x*back, (.25+(1.5+.8*back_)*cut.sweep*front+.6*back)*top+(.25+.9*back_)*cut.sweep, -.5-1.2*(1-top))
        return norm(v-m*(v*m).sum(1, keepdims=True))
    return way


def shrunk(cut):
    """What share of a hair's length is left once it has curled."""
    return cut.pitch/np.hypot(TAU*cut.wave, cut.pitch)


def curled(P, r, own, long, cut, seed, u, free=0.):
    """Give paths their curl, round where they run. Waves of neighbours go together, coils and what is `free` each
    their own way."""
    if cut.wave < .02: return P
    N, many, c, coil = len(P), own.max()+1, cut.wave, cut.coil
    rng, each = chance(seed, "curl"), chance(seed, "each curl")
    seat = np.zeros((many, 3))
    seat[own[::-1]] = r[::-1]                                    # where each lock is rooted
    w = np.array([[.31, -.12, .22], [-.18, .37, .1], [.07, .24, -.35]])
    near = sum(np.sin(seat@w[k]+k) for k in range(3))*1.6
    free = min(1, .15+coil+free)
    ph = (near+rng.uniform(-np.pi, np.pi, many)*free+rng.normal(0, .35, many))[own]+each.normal(0, .16+.25*coil, N)
    # Hairs of one lock turn together, whatever their own length.
    mean = np.bincount(own, long, many)/np.maximum(np.bincount(own, minlength=many), 1)
    turns = TAU/cut.pitch*(long+(mean[own]-long)*ramp(0, 6, long)*(1-coil))*(1+.12*np.sin(seat@w[0]*1.3)+rng.normal(0, .03+.08*coil, many))[own]+each.normal(0, .3+coil, N)
    hand = np.where((rng.random(many) < .5) & (coil > .3), -1, 1)[own]
    size = (rng.uniform(.75, 1.2, many)[own]*each.uniform(.85, 1.15, N))*np.minimum(1, long/(2*cut.pitch))
    def turn(s):
        line = gaussian_filter(P[s], (0, 1.5, 0))
        a, b = frames(line)
        th = ph[s][:, None]+(hand*turns)[s][:, None]*u
        amp = c*(1-.5*cut.wet)*ramp(0, .35 if coil < .5 else .1, u)*size[s][:, None]
        return P[s]+(amp*np.cos(th))[..., None]*a+(amp*(.4+.6*ramp(.6, 1.2, c*TAU/cut.pitch))*np.sin(th))[..., None]*b
    return np.concatenate(together(turn, batches(N, 6000)))


def blend(guide, gr, gs, r, side, size):
    """Hairs between guides, each running as the four nearest on its side of the part do, up to `size` of their length."""
    far, k = cKDTree(np.column_stack((gr, 4*gs))).query(np.column_stack((r, 4*side)), min(4, len(gr)), workers=hands())
    far, k = far.reshape(len(r), -1), k.reshape(len(r), -1)
    # A hair goes one way with the guides beside it or the other, never through the head between them.
    some_ = guide[:, [guide.shape[1]//3, 2*guide.shape[1]//3, -1]]
    apart = np.linalg.norm(some_[k]-some_[k[:, :1]], axis=3).max(2)
    w = (1/(far+.5)**2*ramp(7, 3, apart)).astype("f4")
    w /= w.sum(1, keepdims=True)
    guide = guide.astype("f4")
    def some(s):
        def part(j):
            p = guide[k[s, j]]
            return p if size is None else along(p, size[s])
        P = sum(part(j)*w[s, j, None, None] for j in range(k.shape[1])).astype("f4")
        return P+(r[s]-P[:, 0])[:, None]
    return k, w, np.concatenate(together(some, batches(len(r), 6000)))


def trimmed(cut, long, q):
    """How much length each root keeps."""
    x, y, z = q.T
    if cut.layers: long = long*(1-cut.layers*ramp(-6, 9, z-.5*y))
    if cut.nape: long = np.where((y > 2) & (z < 2), np.minimum(long, cut.nape*(1+.5*np.sin(3*x))), long)
    if cut.shaved:
        if cut.strip: up = (cut.strip/2-np.abs(x))*2.5
        else: up = z-4.2-1.2*ramp(3, 8, y)+.8*ramp(-3, -7, y)
        less = cut.shaved*(ramp(3.2, -4.5, up) if cut.fade else ramp(.25, -.25, up))*(1 if not cut.one else np.sign(x) == cut.one)
        long = long*(1-less)+less*np.minimum(long, .1+.7*cut.fade*ramp(-7, 1, up))
    return long


def lying(head, r, n, cut, young, seed, u, share, guides, body):
    """Hair that nothing holds, `share` of all there is."""
    q = r-head.o
    # Hairs beside the part fall over it here and there, so the skin shows as a fine line. Behind, nothing is parted.
    side = np.sign(beside(q, cut)+chance(seed, "part").normal(0, .16, len(r)))*ramp(7, 2, q[:, 1]) if cut.down < 1 else np.zeros(len(r))
    G, left = min(len(r), guides), shrunk(cut)
    reach = cut.length*left*(1.2+.4*cut.blunt)
    # Weight hanging below the ear, allowing for the way down from the root.
    length = trimmed(cut, cut.length*left, q)
    spare = length-np.maximum(0, q[:, 2])
    if cut.blunt:
        level = cut.level if np.isscalar(cut.level) else cut.level(q)
        spare += cut.blunt*(-level-spare)
    weight = ramp(9, 15, length)*ramp(2, 8, spare)*(1-cut.coil)
    hangs = weight.any()
    guide = fall(head, r[:G], n[:G], combed(head, cut), np.full(G, reach), 40, volume=cut.volume*(1-.6*cut.wet)*(1-.5*bool(cut.down)),
                 hanging=weight[:G] if hangs else None,
                 lift=.35+.5*cut.volume+cut.lift if cut.lift else None, coil=cut.coil, face=cut.face, stiff=2.2+2.5*cut.lift if not cut.down else 1.4, body=body, rng=chance(seed, "fall"))
    # Cut a hanging sheet where each hair crosses the line. Neighbouring
    # guides can have travelled quite different distances to get there.
    sheet = cut.blunt if hangs else 0.
    if sheet: guide = blend(guide, r[:G], side[:G], r, side, None)[2]
    # Length from the root, or down to one level, or up to one round outline.
    long = np.full(len(guide), cut.length*left)
    if cut.blunt:
        level = cut.level if np.isscalar(cut.level) else cut.level(guide-head.o)
        height = guide[..., 2]-head.o[2]-level
        under = height < 0
        first = np.where(under.any(1), under.argmax(1), 39)
        blunt = cut.blunt
        if sheet:
            row = np.flatnonzero(under.any(1) & (first > 0))
            k = first[row]
            first = first.astype(float)
            first[row] += height[row, k]/(height[row, k-1]-height[row, k])
            blunt = ramp(0, 1, blunt)
        long = long*(1-blunt)+first/39*reach*blunt
    if cut.round:
        far = np.linalg.norm((guide-head.mid)/[1, 1, .97], axis=2)
        out = far > np.quantile(far[:, -1], .55)
        long = long+(np.where(out.any(1), out.argmax(1), 39)/39*reach-long)*cut.round
    long = trimmed(cut, long, guide[:, 0]-head.o)
    rng = chance(seed, "length")
    if sheet: size = long
    else:
        k, w, _ = blend(guide[:, :2], r[:G], side[:G], r, side, np.zeros((len(r), 2)))
        if cut.shaved and not cut.fade: size = long[k[:, 0]]     # a line is a line
        else: size = (long[k]*w).sum(1)
    b, c, e = cut.blunt, cut.clump, cut.coil
    few = rng.random((len(r), 2))
    size = size*(1-(.03*(1-sheet)+.16*(1-b)*(1-.7*cut.round))*few[:, 0])
    # Locks of every size end each at a place of its own.
    for many in (40, 300): size = size*(1+.09*(1-b)*(1-.7*cut.round)*chance(seed, f"ends {many}").uniform(-1, 1, many)[cKDTree(q[:many]).query(q, workers=hands())[1]])
    size = np.where(young, np.minimum(size, .35+2.4*few[:, 1]**2), size)
    at = size[:, None]*u[None]/reach
    if hangs:
        # Keep a sample on the turn from a low root over the rim.
        x, y, z = q.T
        near = ramp(4, 6, abs(x))*ramp(5, 3, abs(y))*ramp(4, 1, z)
        at *= 1-.85*(near*weight)[:, None]*(1-u)**5
    P = along(guide, at) if sheet else blend(guide, r[:G], side[:G], r, side, at)[2]
    g = (1-e)*ramp(.9, 1.5, cut.wave*TAU/cut.pitch)              # a wave that turns full circle is a ringlet: fewer locks, each held together
    P, own = locks(P, r, side, [(38*share+2, .5*(1-.3*b)*(1-e)*(1-g), .8*cut.loose*(1-.4*b)*(1-e)*min(1, cut.length/30), .3), (4200*share, .3+.4*c+.3*cut.wet, 0, .5*e), ((360+500*e-200*g)*share+2, (.2+.75*c)*(1-.45*b)*(1-.35*e)*(1-g)+1.3*g, .42*cut.loose*(1-.7*b)*(1-e)*min(1, cut.length/9), .85*e)], seed, u, size, sheet)
    if cut.coil > .3: own = cKDTree(r[:int(1900*share)+2]).query(r, workers=hands())[1]
    bank = body.part(P, head.o, own) if isinstance(body, Drape) else 0
    return curled(P, r, own, size, cut, seed, u, g), own, bank, weight


def grow(head, r, n, edge, cut, ropes=(), fringe=None, *, seed=3, K=None, guides=2400, body=None):
    """Every hair of a head: its points in cm (n, K, 3), how thick it is, and which lock it belongs to. `edge` says how far inside the
    hairline each root is, `fringe` is a Cut with a mask `take` of its own."""
    N, dice = len(r), chance(seed, "roots")
    K = K or points(cut, ropes)
    u = np.linspace(0, 1, K)
    chances = dice.random((N, 3))
    young = chances[:, 0] < .2*ramp(1.5, -.3, edge)+.015*cut.loose          # towards the line hair is younger, shorter and finer
    path, own, taken, tied = np.empty((N, K, 3), "f4"), np.zeros(N, int), np.zeros(N, bool), np.zeros(N, bool)
    bank, weight = np.empty(N, "i1"), np.zeros(N)
    if fringe:
        some = np.flatnonzero(fringe[1])
        if len(some): path[some], own[some], bank[some], weight[some] = lying(head, r[some], n[some], fringe[0], young[some], seed+1, u, len(some)/N, guides//2, body)
        taken[some] = True
    for i, one in enumerate(ropes):
        one.take = one.take & ~taken                             # the knot and the distant shell follow just these roots
        some = np.flatnonzero(one.take)
        if not len(some): continue
        made = patched if one.patches else held
        path[some], own[some], bank[some] = made(head, r[some], n[some], cut, one, young[some], seed+7*i, u, len(some)/N, body)
        taken[some] = tied[some] = True
    some = np.flatnonzero(~taken)
    if len(some) < .1*N: cut = replace(cut, clump=.95)           # what has slipped out of a tie hangs in a few locks
    if len(some): path[some], own[some], bank[some], weight[some] = lying(head, r[some], n[some], cut, young[some], seed, u, len(some)/N, guides, body)
    # What strays: a little everywhere, and a few hairs altogether.
    each = chance(seed, "stray")
    fly = chances[:, 1] < .03*cut.loose
    ph, f = each.uniform(0, TAU, (N, 1, 3)).astype("f4"), each.uniform(.5, 2.2, (N, 1, 3)).astype("f4")
    kept = np.where(tied, .45, 1)
    much = (np.where(fly, .36, .03+.04*cut.loose)*min(1, cut.length/8)*(1-.7*cut.wet)*kept)[:, None, None]*ramp(0, .5, u)[:, None]
    # No two leave the skin quite the same way, and a few cm on they run together.
    aim = each.normal(0, .22, N)
    def stray(s):
        loose = (np.sin(TAU*f[s]*u[:, None]+ph[s])-np.sin(ph[s]))*much[s]
        far = run(path[s])
        loose += (np.cross(n[s], norm(path[s, 1]-path[s, 0]))*aim[s, None])[:, None]*(far*np.exp(-far/2.2))[..., None]
        if isinstance(body, Drape):
            path[s, 1:] = body.lay(path[s, 1:]+loose[:, 1:], head.o, bank[s, None], loose=weight[s] if weight[s].any() else None)
        else: path[s] += loose
    together(stray, batches(N, 8000))
    fine = edged(edge)[1]*np.where(young, .62, 1)*np.where(fly, .7, 1)
    return path, fine, own


def down(path, r, q, n, edge, cut, seed, K):
    """The short fine hairs at the edge of growth, rooted in `q`. Each goes the way of the hairs `path` that grow beside it from `r`,
    more or less, and stays behind."""
    N, dice, v = len(q), chance(seed, "down"), np.linspace(0, 1, K)
    near = range(1, min(3, len(r))+1)
    far, i = cKDTree(r).query(q, near, workers=hands())
    w = 1/(far+.2)
    w /= w.sum(1, keepdims=True)
    long = np.minimum(.25+.35*dice.random(N)+2.6*edged(edge)[2]*dice.random(N)**2.5, .5*cut.length)
    part = path[:, :max(2, int(np.ceil(path.shape[1]*.6)))]
    lain = run(part)[:, -1]
    d = 0
    for k in range(len(near)):
        d = d+(along(part[i[:, k]], (long/np.maximum(lain[i[:, k]], .1))[:, None]*v)-part[i[:, k], :1])*w[:, k, None, None]
    a, bow = dice.normal(0, .2, (N, 1, 1)), dice.normal(0, .2, (N, 1, 1))*v[None, :, None]
    side = np.cross(n[:, None], d)
    path = q[:, None]+d*np.cos(a+bow)+side*np.sin(a+bow)+n[:, None]*(dice.random((N, 1, 1))**3*.2*long[:, None, None]*v[None, :, None])
    return path.astype("f4"), .75*edged(edge)[1]*dice.uniform(.7, 1.2, N)


def points(cut, ropes=(), way=1., turn=1.):
    """How many points a hair needs to show its bends. From further away it needs less, a share of those along its `way` and of
    those in a `turn` of its curls."""
    left = cut.length*shrunk(cut)
    K = way*(6+.55*min(left, 60))+(7*turn*left/cut.pitch if cut.wave > .05 else 0)
    for one in ropes:
        K = max(K, way*(40+7*one.length/6 if one.lay != "loose" and one.end == "fall" else 60 if one.end == "wind" else 34))
    return int(np.clip(K, 5, 76))


def held(head, r, n, cut, one, young, seed, u, share, body):
    """Hair led to a rope and what becomes of it there."""
    N, K, rng = len(r), len(u), chance(seed, "rope")
    ring = one.wide or 1.05*np.sqrt(share)*(1.45 if one.over is not None else 1)
    if one.over is not None:
        line = np.asarray(one.over, float)
        out = head.feel(line)[1]
        line = line+out*(ring*one.raised)
        lain = run(line)[-1]
        near = cKDTree(line).query(r)[1]
        join = np.minimum(run(line)[near]+.3+.7*np.linalg.norm(line[near]-r, axis=1), lain-.05)
        way = line[-1]-line[-3]
    else:
        tie = np.asarray(one.at, float)
        out = head.feel(tie[None])[1]
        line, lain, join, way = tie[None], 0., np.zeros(N), out[0]+[0, .2, .15]
    if one.end == "fall":
        line = np.concatenate((line[:-1], hang(head, line[-1:], way[None], one.length, np.array([1.5*ring]), body=body)[0]))
    elif one.end == "wind":
        size = one.size or 2.2*ring+1.2
        line = np.concatenate((line[:-1], wind(line[-1], out[-1], size)))
    s = run(line)
    out = np.concatenate((out[:-1], np.repeat(out[-1:], len(line)-len(out)+1, 0)))
    # Led there, neighbours beside each other.
    far = np.linalg.norm(np.stack([np.interp(join, s, c) for c in line.T], 1)-r, axis=1)
    K1 = int(np.clip(K*(.18+.5*np.median(far)/(np.median(far)+s[-1]*.6)), min(8, K//2), max(K-10, K//2)))
    v, to = np.linspace(0, 1, K1), np.stack([np.interp(join, s, c) for c in line.T], 1)
    G, none = min(N, 900), np.zeros(N)
    side = none
    if one.parted:
        q = r-head.o
        side = np.tanh(2.2*beside(q, cut))*ramp(6, -2, q[:, 1])*ramp(1, 6, q[:, 2])
    guide = led(head, r[:G], to[:G], K1, cut.volume*(1-.5*cut.wet), side[:G] if one.parted else None)
    A = blend(guide, r[:G], side[:G], r, side, np.broadcast_to(v, (N, K1)))[2]
    A, own = locks(A, r, side, [(1500, .4, 0, 0), (120, .35, .16*cut.loose, 0)], seed, v)
    # In the rope: where in it depends on where it came from.
    across = frames(line, None if one.over is None else out)
    a, b = (np.stack([np.interp(join, s, c) for c in f.T], 1) for f in across)
    way = norm(A[:, -1]-A[:, -4])
    phi = np.arctan2(-(way*b).sum(1), -(way*a).sum(1)) % TAU
    phi = (np.argsort(np.argsort(phi+rng.normal(0, .25, N)))+.5)/N*TAU if one.lay == "loose" else rng.uniform(0, TAU, N)
    rho = rng.random(N)**(.5 if one.lay == "loose" else .33)
    if one.end == "wind": end = s[-1]*rng.uniform(.94, 1, N)
    else: end = np.minimum(join+(one.length+(lain if one.lay != "loose" else 0))*rng.uniform(.8 if one.lay == "loose" else .95, 1, N), s[-1])
    # As thick as the hair that is in it here.
    inn = np.interp(s, np.sort(join), np.linspace(0, 1, N))-np.interp(s, np.sort(end), np.linspace(0, 1, N), right=0) if lain else np.ones(len(s))
    past = np.clip((s-lain)/max(s[-1]-lain, 1e-6), 0, 1)
    wide = ring*np.sqrt(np.maximum(inn, .16))
    if one.end == "wind": wide = np.interp(past, [0, .08, .15, .85, 1], [ring, ring, .43*size, .40*size, .2*size])
    elif one.end == "fall" and one.lay == "loose":
        wide = wide*np.interp(past, [0, .05, .3, .75, 1], [.85, 1.05, 1.9, 1.5, .5])
        # A loose tail opens over the first turn of a wave, even from too far to draw the turn.
        fan = min(one.fan*(1-.5*cut.wet), .25*one.length)
        if fan > ring: wide *= 1+(fan/ring-1)*ramp(0, cut.pitch, s-lain)
    elif one.end == "fall": wide = ring*np.sqrt(np.maximum(np.maximum.accumulate(inn), .16))*np.interp(past, [0, .06, .9, .93, 1], [1, 1.1, .8, .5, .9])
    pitch = (6.4*np.sqrt(one.many/3) if one.lay == "braid" else 5.5)*np.median(wide)
    if lain and one.lay != "loose":                              # a new hair goes to the strand that is outermost on its side
        out_ = np.sign(((r-to)*a).sum(1))[:, None]*np.sin(TAU*(join/pitch)[:, None]+TAU*np.arange(one.many)/one.many)
        phi = TAU*(out_.argmax(1)+rng.random(N)*.999)/one.many
    at = join[:, None]+(end-join)[:, None]*np.linspace(0, 1, K-K1+1)
    B = inside(line, wide, rho, phi, lay=one.lay, many=one.many, pitch=pitch, turn=.45/max(.4, np.median(wide)) if one.end == "wind" else .1,
               out=None if one.over is None else out, at=at)
    if one.lay == "loose" and one.end == "fall":
        w = np.linspace(0, 1, K-K1+1)
        B, own = locks(B, B[:, len(w)//3], none, [(1500, .5, 0, 0), (150, .55, .8*cut.loose, 0)], seed+1, w)
        B = curled(B, B[:, len(w)//3], own, end-join, cut, seed, w, .7)
    elif one.lay != "loose": own = (phi/TAU*one.many).astype(int)*20+rng.integers(0, 20, N)
    A = A+(B[:, :1]-A[:, -1:])*ramp(.55, 1, v)[:, None]
    path = np.concatenate((A, B[:, 1:]), 1)
    x, y, z = (r-head.o).T
    ear = (np.abs(x) > 5) & (y < .5) & (z < .2)
    if one.at is not None: one.knot = K1-1, ~(young | ear)
    few = np.flatnonzero(young | ear)                            # too short to be held, as all is that grows down before the ear
    if len(few):
        path[few] = along(path[few], u[None]*(rng.uniform(.05, .26, len(few))*np.where(ear[few], .2, 1))[:, None])
        path[few] += n[few][:, None]*(u**1.5)[None, :, None]*rng.uniform(.05, .6, (len(few), 1, 1))
    return path, own, body.part(line[None], head.o) if isinstance(body, Drape) else 0


def patched(head, r, n, cut, one, young, seed, u, share, body):
    """Every small patch of scalp a rope of its own: locs, twists and single plaits."""
    N, K, rng = len(r), len(u), chance(seed, "patches")
    many = max(1, min(one.patches, N//8))
    side = np.sign((r-head.o)[:, 0]-cut.part)
    place = np.column_stack((r, 3*side))
    middle = place[:many].copy()
    for _ in range(4):                                           # patches of one size
        own = cKDTree(middle).query(place, workers=hands())[1]
        count = np.maximum(np.bincount(own, minlength=many), 1)
        middle = np.stack([np.bincount(own, c, many)/count for c in place.T], 1)
    seat = cKDTree(r).query(middle[:, :3])[1]
    if one.at is not None:                                       # all of them led to one tie are a rope of ropes
        line = held(head, r[seat], n[seat], replace(cut, wave=0), replace(one, patches=0, lay="loose", wide=1.6*(one.wide or 1)), np.zeros(many, bool), seed, np.linspace(0, 1, 60), share, body)[0]
    else: line = fall(head, r[seat], n[seat], combed(head, cut), cut.length*rng.uniform(.8, 1.05, many), 60, volume=cut.volume*2., lift=.35, stiff=1.6,
                      face=cut.face, body=body, rng=chance(seed, "fall"))
    line = line+.18*np.cumsum(rng.normal(0, .35, line.shape), 1)*ramp(0, .3, np.linspace(0, 1, 60))[:, None]
    line = gaussian_filter(line, (0, 1.2, 0))
    path = np.empty((N, K, 3), "f4")
    order = np.argsort(own, kind="stable")
    for i, some in enumerate(np.split(order, np.cumsum(np.bincount(own, minlength=many))[:-1])):
        if not len(some): continue
        m, end = len(some), run(line[i])[-1]
        thick = one.wide or .42*np.sqrt(share*many/one.patches)*np.sqrt(1.*m*many/N)*np.sqrt(140/many)
        s = np.linspace(0, 1, 60)
        wide = thick*np.interp(s, [0, .06, .94, 1], [1.15, 1, .92, .45])*(1+(.1 if one.lay == "loose" else 0)*np.sin(np.arange(60)*1.7+i))
        rho, phi = rng.random(m)**(.3 if one.lay == "loose" else .4), rng.uniform(0, TAU, m)
        at = end*u[None]*np.where(young[some], .4, rng.uniform(.95, 1, m))[:, None]
        P = inside(line[i], wide, rho, phi, lay=one.lay, many=one.many, pitch=(6.4 if one.lay == "braid" else 5.5)*thick*1.1, turn=1.7 if one.lay == "loose" else .2, flat=1, at=at)
        path[some] = P+(r[some]-P[:, 0])[:, None]*ramp(1.4/end+.02, 0, u)[None, :, None]
    return path, own, body.part(line, head.o)[own] if isinstance(body, Drape) else 0
