"""The legs of a figure from pictures, below what hangs round them, and the boots they stand in.

No two pictures of somebody have the feet in quite the same spot, so what all their outlines hold between them is a melted stump.
How a leg is shaped they do agree on. Here every leg is a stack of rounded slices, and its shape and its own spot in every picture are found together."""
from __future__ import annotations

from copy import copy

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import distance_transform_edt, gaussian_filter, map_coordinates
from scipy.optimize import least_squares

ROUND = 2.4                                      # between an ellipse, 2, and a box: a boot has corners, a thigh has not
LEVELS = np.r_[np.arange(.2, 16, 1.2), np.arange(17, 104, 3.)]


def smooth(a, b, x): t = np.clip((x-a)/(b-a), 0, 1); return t*t*(3-2*t)


def corners(z): return 2+(ROUND-2)*(1-smooth(30, 55, z))


class Leg:
    """One leg from the ground up to `top`: at every height a middle, half its width and half its depth."""

    def __init__(self, limb, top):
        self.name, self.z = limb.name, LEVELS[LEVELS < top+4]; n = len(self.z); J, z = limb.joints, self.z; way = J[3]-J[2]; self.turn = self.out = .14*np.sign(J[2][0]); self.toe = np.sign(way[1]) or -1.
        self.c = np.stack([np.interp(-z, -J[:3, 2], J[:3, i]) for i in (0, 1)], 1); self.a = np.interp(-z, -J[:3, 2], limb.radii[:3]); self.b = self.a.copy(); low = 1-smooth(3, 12, z); self.c[:, 1] += 5.5*self.toe*low; self.b += 7*low; self.a = np.maximum(self.a, 4.)

    def stands(self, z):
        """The height of a slice in the world. The soles are lifted to where they stand, the hips are where the pictures have them, and in between it goes over."""
        return z+self.up*(1-smooth(self.high-25, self.high, z))

    def own(self, z): e = np.linspace(-9, self.high+30, 1200); return np.interp(z, self.stands(e), e)

    def numbers(self): return np.r_[self.c.ravel(), self.a, self.b, 10*self.turn]

    def told(self, x): n = len(self.z); self.c, self.a, self.b, self.turn = x[:2*n].reshape(n, 2), np.maximum(x[2*n:3*n], .8), np.maximum(x[3*n:4*n], .8), x[4*n]/10; return self

    def rim(self, way):
        """Where every slice ends in one direction of the ground."""
        s, c = np.sin(self.turn), np.cos(self.turn); dx, dy = way[0]*c+way[1]*s, -way[0]*s+way[1]*c; m = corners(self.z); m = m/(m-1); u, v = np.abs(self.a*dx)+1e-6, np.abs(self.b*dy)+1e-6; h = (u**m+v**m)**(1/m); X, Y = self.a*np.sign(dx)*(u/h)**(m-1), self.b*np.sign(dy)*(v/h)**(m-1); return np.c_[self.c+np.stack((X*c-Y*s, X*s+Y*c), 1), self.z]

    def outside(self, p):
        """How far places lie outside it, on one height."""
        s, c = np.sin(self.turn), np.cos(self.turn); at = lambda v: PchipInterpolator(self.z, v)(np.clip(p[:, 2], self.z[0], self.z[-1])); x, y = p[:, 0]-at(self.c[:, 0]), p[:, 1]-at(self.c[:, 1]); X, Y, a, b = np.abs(x*c+y*s), np.abs(-x*s+y*c), at(self.a), at(self.b); e = corners(p[:, 2]); r = ((X/a)**e+(Y/b)**e)**(1/e); g = np.hypot((X/a)**(e-1)/a, (Y/b)**(e-1)/b)/np.maximum(r, 1e-6)**(e-1); return (r-1)/np.maximum(g, 1e-3)


def found(limbs, pictures, views, top, hem=None, tell=lambda *a: None, through=False):
    """The legs as the pictures of the whole figure have them, or None where they show no legs apart. Above the hem of what hangs round them only their front shows, or all of them `through` a cloth that is thin."""
    legs = [Leg(l, top) for l in limbs if "leg" in l.name]; some = [k for k in pictures if not pictures[k].close and not pictures[k].tip and pictures[k].over is None]
    if len(legs) != 2 or len(some) < 4: return None
    around = np.radians(np.arange(0, 360, 30)); lines = {k: gaussian_filter(np.where(pictures[k].mask > .5, -distance_transform_edt(pictures[k].mask > .5), distance_transform_edt(pictures[k].mask <= .5)), .1*np.exp(views[k].v[3])) for k in some}; n = len(legs[0].z); N = 4*n+1; M = 2*len(some); start = np.concatenate([np.r_[l.numbers(), np.zeros(M)] for l in legs]); z = legs[0].z; run = [np.stack([np.interp(-z, -l.joints[:3, 2], l.joints[:3, i]) for i in (0, 1)], 1) for m in legs for l in limbs if l.name == m.name]; high = z > (hem or 1e3); under = smooth(0, 15, z-(hem or 1e3)); free = 1-smooth(top-25, top, z); own = [[np.interp(-z, -l.joints[:3, 2], l.radii[:3]) for l in limbs if l.name == m.name][0] for m in legs]

    across = np.array([views[k].turn[0][:2]/max(np.linalg.norm(views[k].turn[0][:2]), 1e-6) for k in some])

    drawn, forks, beside = {}, [], []
    for j, k in enumerate(some) if hem is not None else ():
        ahead = -views[k].turn[1][1]*legs[0].toe
        if ahead < .65 and not (through and abs(ahead) > .65 or through and abs(ahead) < .35): continue      # only who looks at the front sees them come out from under it
        arms = [(l.joints[:, :2] @ across[j], l.joints[:, 2], l.radii) for l in limbs if "arm" in l.name] if through else ()
        Z, lines_ = follow(pictures[k], views[k], [(z, m @ across[j]) for m in run], across[j], hem, top, arms, 16 if abs(ahead) < .35 else 10)
        if abs(ahead) < .35:                     # from beside them the nearer one shows how far back it goes
            i = int(np.argmin([(m @ views[k].turn[1][:2])[-1] for m in run])); side = int(-legs[0].toe*np.sign(across[j][1])); x, much, _ = lines_[i, side]; low = (Z > hem) & (Z < hem+18); beside.append((j, i, side, side*(np.interp(z, Z, x)-run[i] @ across[j]), np.interp(z, Z, much).clip(0, 1), (np.abs(np.gradient(gaussian_filter(x, 1), Z))[low] > .55).mean() < .15)); x, much, _ = lines_[i, -side]; drawn[j, i, -side] = np.interp(z, Z, x), np.interp(z, Z, much).clip(0, 1)*high*(1-smooth(top-8, top-2, z)); continue
        inner = {i: (side, x) for (i, side), (x, _, inn) in lines_.items() if inn}
        if len(inner) < 2: continue
        gap = (inner[0][1]-inner[1][1])*-inner[0][0]; shut = np.flatnonzero((gap < .5) & (Z > hem)); shut = Z[shut[0]] if len(shut) else top
        if shut < hem+8: continue      # it lost them
        facing = abs(ahead); forks.append((ahead, shut)); straight = facing > .93; meet = float(np.interp(shut, Z, (inner[0][1]+inner[1][1])/2))
        for (i, side), (x, much, inn) in lines_.items(): drawn[j, i, side] = np.where(inn & (z > shut), meet, np.interp(z, Z, x)), high*np.where(z > shut, 1.*straight, np.interp(z, Z, much).clip(0, 1)) if inn else np.interp(z, Z, much).clip(0, 1)*high*(1. if through else 1-smooth(hem+14, hem+22, z))      # over where they meet they stay together
    sure = [q for q in beside if q[5]]; tell("seats", len(sure), "of", len(beside))
    for j, i, side, back, much, ok in beside if sure else ():      # one that ran off along a fold has the leg as deep as the others do
        if not ok: back, much = np.mean([q[3] for q in sure], 0), np.mean([q[4] for q in sure], 0)
        drawn[j, i, side] = run[i] @ across[j]+side*back, np.maximum(much, .6)*high*(.7+1.6*smooth(top-20, top-10, z))
    for i, l in enumerate(legs):                 # and it starts out that deep: from far off a line has no pull
        mine = [run[i][:, 1]-l.toe*(side*(drawn[j, i, side][0]-run[i] @ across[j])) for j, i_, side, *_ in beside if i_ == i and sure]
        if mine: front = l.c[:, 1]+l.toe*l.b; w = under.clip(0, 1); b = np.maximum(l.toe*(front-np.mean(mine, 0))/2, 2); at = i*(N+M); start[at+3*n:at+4*n] += w*(b-l.b); start[at+1:at+2*n:2] += w*(front-l.toe*b-l.c[:, 1])
    fork = max(forks)[1] if forks else None; tell("thighs seen", len(drawn)//4, "they meet at", fork)
    if drawn: under = under*(1-.85*(1-smooth(hem+14, hem+22, z)))

    firm = [3. if through and abs(views[k].turn[1][1]) < .35 else 1. for k in some]      # how far forward a thigh comes only those beside it tell

    def off(x):
        out = []
        for i, l in enumerate(legs): l.told(x[i*(N+M):])
        for i, l in enumerate(legs):
            t = x[i*(N+M)+N:(i+1)*(N+M)].reshape(-1, 2); other = legs[1-i]
            ring = np.stack([l.rim((np.cos(a), np.sin(a))) for a in around], 1)
            for j, k in enumerate(some):
                q, v = pictures[k], views[k]; size = np.exp(v.v[3]); r = v.turn[0][:2]/max(np.linalg.norm(v.turn[0][:2]), 1e-6)
                def far(p, mv): u = q.on(v(p))+mv*size*(free if len(p) == n else free[:9].repeat(len(around)) if len(p) > n else free[:1])[:, None]; return map_coordinates(lines[k], [u[:, 1]-.5, u[:, 0]-.5], order=1, mode="nearest")/size
                for side in (1, -1):
                    e = l.rim(r*side); d = far(e, t[j]); g = np.r_[r*side, 0]; far_, near_ = (other.rim(r*a) @ g for a in (side, -side)); w = np.maximum(smooth(-1., 1., e @ g-far_), smooth(-.5, 1., near_-e @ g));      # an edge that lies before the other leg does not show
                    out.append(np.where(d > 0, np.clip(d, 0, 4)*np.where(high, firm[j], 1), np.clip(d, -6, 0)*w*np.where(high, smooth(.8, .97, side*r[1]*l.toe), 1)))
                for side in (1, -1):
                    if (j, i, side) in drawn: at, w = drawn[j, i, side]; out.append(w*np.clip(l.rim(r*side)[:, :2] @ r+t[j][0]*free-at, -4, 4))
                out.append(.4*np.clip(far(ring[:9].reshape(-1, 3), t[j]), 0, 4)/2)
                out.append([.6*np.clip(far(l.rim(np.array([0, l.toe]))[:1], t[j])[0], -3, 3)])
            for v, w in ((l.c[:, 0], .5), (l.c[:, 1], .35), (l.a, .6), (l.b, .35)): z = l.z; s = np.diff(v)/np.diff(z); out.append(w*np.diff(s)*np.where(z[1:-1] < 14, .7, 3+(1 if through else 4)*smooth(25, 40, z[1:-1])))
            out += [.25*t.ravel(), 3*(t[:, :1]*across).mean(0), 2*(t.mean(0)[1:]-np.mean([x[j*(N+M)+N:(j+1)*(N+M)].reshape(-1, 2)[:, 1].mean() for j in (0, 1)])), .03*(l.b-l.a)[l.z > 14], .8*(l.a[:2]-l.a[1:3]), .8*(l.b[:2]-l.b[1:3]), .8*(l.c[:2]-l.c[1:3]).ravel(),      # a sole is flat
                    [2*(l.turn-l.out)], *(w*under*v for w, v in ((1.2, l.c[:, 0]-run[i][:, 0]), (.15, l.c[:, 1]-run[i][:, 1]), (.3, l.a-own[i]), (.1, l.b-own[i])))]
        return np.concatenate(out)
    K = len(some); level, whose = [], []                                 # which slice and which picture every number of `off` tells of
    def tells(at, k, n_): level.append(np.broadcast_to(at, n_)); whose.append(np.full(n_, k))
    for i in range(2):
        for j in range(K):
            [tells(np.arange(n), j, n) for _ in range(2)]; [tells(np.arange(n), j, n) for side in (1, -1) if (j, i, side) in drawn]; tells(np.repeat(np.arange(9), len(around)), j, 9*len(around)); tells(0, j, 1)
        [tells(np.arange(n-2)+1, -1, n-2) for _ in range(4)]; tells(-9, -1, M+3); tells(np.flatnonzero(z > 14), -1, int((z > 14).sum())); [tells(at, -1, len(at)) for at in (np.arange(2), np.arange(2), np.repeat(np.arange(2), 2))]; tells(-9, -1, 1); [tells(np.arange(n), -1, n) for _ in range(4)]
    level, whose = np.concatenate(level), np.concatenate(whose); ties = [np.flatnonzero(level == -9)[i*(M+4):i*(M+4)+M+3] for i in range(2)]

    def slope(x):
        """How `off` moves with every number. Slices three apart share nothing, and neither do two pictures, so many are tried in one go."""
        base = off(x); J = np.zeros((len(base), len(x))); sign = np.where(x >= 0, 1, -1); step = 1.4901161193847656e-08*sign*np.maximum(1, np.abs(x)); step = (x+step)-x
        def tried(cols): y = x.copy(); y[cols] += step[cols]; return off(y)-base
        for i in range(2):
            at = i*(N+M); J[:, at+4*n] = tried([at+4*n])/step[at+4*n]
            for where in (at+2*np.arange(n), at+2*np.arange(n)+1, at+2*n+np.arange(n), at+3*n+np.arange(n)):
                for k in range(3):
                    d = tried(where[k::3])
                    for j in range(k, n, 3): m = np.flatnonzero(np.abs(level-j) <= 1); J[m, where[j]] = d[m]/step[where[j]]
            for c in (0, 1):
                where = at+N+2*np.arange(K)+c; d = tried(where)
                for j in range(K): m = np.flatnonzero(whose == j); J[m, where[j]] = d[m]/step[where[j]]
                J[ties[i][2*np.arange(K)+c], where] = .25
                if c: J[ties[i][M+2], where] += 1/K; J[ties[1-i][M+2], where] -= 1/K
                else: J[ties[i][M:M+2][:, None], where] = 3*across.T/K
        return J
    x = start.copy(); least = np.full(len(x), -np.inf)
    for i in range(2): least[i*(N+M)+2*n:i*(N+M)+4*n] = .5*np.tile(own[i], 2)
    x = np.maximum(x, least+.01); res = least_squares(off, x, jac=slope, bounds=(least, np.inf), method="trf", loss="soft_l1", f_scale=.6, max_nfev=35, x_scale="jac")
    for i, l in enumerate(legs): l.fork = fork; l.high = top; l.up = -float(np.mean([res.x[j*(N+M)+N:(j+1)*(N+M)].reshape(-1, 2)[:, 1].mean() for j in (0, 1)]))
    e0, e1 = np.abs(off(x)).mean(), np.abs(off(res.x)).mean(); 
    for i, l in enumerate(legs):
        l.told(res.x[i*(N+M):]); t = res.x[i*(N+M)+N:(i+1)*(N+M)].reshape(-1, 2); by = np.linalg.lstsq(across, t[:, 0], rcond=None)[0]; l.c = l.c+by; t[:, 0] -= across @ by; t[:, 1] += l.up; low = l.z < 4; j = np.argmax(np.where(low, l.a*l.b, 0))
        for v, k in ((l.a, .99), (l.b, .99), (l.c, 1)): v[:j] = v[j]*k
    for _ in range(4):                           # where the soles end: a camera sees the edge nearest to it lowest, and there it is the outline
        d = []
        for j, k in enumerate(some):
            q, v = pictures[k], views[k]; size = np.exp(v.v[3]); r = v.turn[0][:2]/max(np.linalg.norm(v.turn[0][:2]), 1e-6); near = v.eye[:2]/max(np.linalg.norm(v.eye[:2]), 1e-6)
            if q.floor: continue
            for i, l in enumerate(legs): p = np.stack([l.rim(near*np.cos(a)+r*np.sin(a))[0] for a in np.radians([-50, -25, 0, 25, 50])]); p[:, 2] = l.up; u = q.on(v(p))+res.x[i*(N+M)+N:(i+1)*(N+M)].reshape(-1, 2)[j]*[size, 0]; d.append(np.median(map_coordinates(lines[k], [u[:, 1]-.5, u[:, 0]-.5], order=1, mode="nearest"))/size)
        if len(d) < 4: break
        step = float(np.clip(np.median(d), -1, 1.5))
        for l in legs: l.up += step
    tell("soles", round(legs[0].up, 2))
    if fork is not None:                         # and there they do meet
        inner = [l.c[:, 0]-np.sign(l.c[-1, 0]-legs[1-i].c[-1, 0])*l.a for i, l in enumerate(legs)]; meet = np.interp(fork, z, (inner[0]+inner[1])/2)
        for l, e in zip(legs, inner): s = np.sign(l.c[-1, 0]-meet); more = smooth(fork-4.5, fork+.5, z)*np.maximum(s*(e-meet)+.4, 0); l.a += more/2; l.c[:, 0] -= s*more/2
    shift = {k: [res.x[i*(N+M)+N:(i+1)*(N+M)].reshape(-1, 2)[j] for i in (0, 1)] for j, k in enumerate(some)}; tell("legs", round(float(e0), 3), round(float(e1), 3), [round(float(np.degrees(l.turn)), 1) for l in legs]); return legs, shift


def follow(q, v, mid, across, hem, top, arms=(), reach_=10):
    """Where a front picture draws both sides of both legs above the hem, as centimetres across it. A line is followed up from the outline under the hem, where the inner two meet no leg stands alone any more. Where an arm hangs before it nothing is known."""
    size = np.exp(v.v[3]); grey = q.rgb.mean(2); fine = gaussian_filter(grey, .1*size); line = fine-gaussian_filter(grey, .5*size); step = np.hypot(*np.gradient(fine))*size*.25; line = np.maximum(line, .5*step); Z = np.arange(hem-3, top, .5); out = {}
    for i, m in enumerate(mid):
        inner = -np.sign((np.array([np.interp(hem, *w)-np.interp(hem, *mid[1-j]) for j, w in enumerate(mid)]))[i])
        for side in (1, -1):
            far = np.arange(.6, reach_, .1); c = np.interp(Z, *m); x = c[:, None]+side*far; base = np.array([*across, 0]); p = x[..., None]*base; p[..., 2] = Z[:, None]; u = q.on(v(p.reshape(-1, 3))); at = [u[:, 1]-.5, u[:, 0]-.5]
            s = map_coordinates(line, at, order=1).reshape(x.shape); s = np.clip(s/max(np.percentile(np.abs(s), 97), 1e-3), 0, 1); away = map_coordinates(q.away, at, order=1, mode="nearest").reshape(x.shape)/size; under = Z < hem-.5; s = np.where(under[:, None], 1.5*np.exp(-(away/.35)**2), s)-1.5*(away > .4)      # under the hem it is the outline itself
            if reach_ > 10: s = s-1.5*((away > -.9) & (Z[:, None] > hem+1.5) & (Z[:, None] < top-3))      # and over it the edge of the cloth
            for ax, az, ar in arms:
                for a in range(1, len(ax)-1): d = np.array([ax[a+1]-ax[a], az[a+1]-az[a]]); t = np.clip(((x-ax[a])*d[0]+(Z[:, None]-az[a])*d[1])/(d @ d), 0, 1.3); s[np.hypot(x-ax[a]-t*d[0], Z[:, None]-az[a]-t*d[1]) < ar[a]+(ar[a+1]-ar[a])*np.minimum(t, 1)+3.2] = 0
            total = s.copy(); back = np.zeros(s.shape, int); reach = 4; cost = .06*np.abs(np.arange(-reach, reach+1)); lean = side*np.gradient(c)/.1
            for a in range(1, len(Z)):
                b = np.arange(len(far))[:, None]+np.arange(-reach, reach+1); good = (b >= 0) & (b < len(far)); w = np.where(good, total[a-1][np.clip(b, 0, len(far)-1)]-cost, -1e9); j = w.argmax(1); back[a] = np.clip(b[np.arange(len(far)), j], 0, len(far)-1); total[a] += w.max(1)
            j = int(total[-1].argmax()); path = [j]
            for a in range(len(Z)-1, 0, -1): j = back[a, j]; path.append(j)
            path = np.array(path[::-1]); out[i, side] = gaussian_filter(x[np.arange(len(Z)), path], 1.5), gaussian_filter(s[np.arange(len(Z)), path], 3.), side == inner
    return Z, out


def solid(legs, top, h=.2):
    """Both legs as a fine box of cells."""
    from . import around as A
    reach = np.array([[l.c[:, i]-np.maximum(l.a, l.b), l.c[:, i]+np.maximum(l.a, l.b)] for l in legs for i in (0, 1)]).reshape(2, 2, 2, -1); lo, hi = reach[:, :, 0].min((0, 2))-1.5, reach[:, :, 1].max((0, 2))+1.5; up = legs[0].up; grid = A.Grid((*lo, up-1.2), (*hi, top+1), h); at = np.c_[grid.at[:, :2], legs[0].own(grid.at[:, 2])]; one, two = (l.outside(at) for l in legs); d = np.minimum(one, two)
    if legs[0].fork and legs[0].z[-1] > legs[0].fork+6:      # over where they meet they grow into one body: two round halves with a furrow that closes little by little
        i = np.flatnonzero(at[:, 2] > legs[0].fork-1.5); span = d[i].copy()
        for t in np.arange(1, 12)/12: mid = copy(legs[0]); mid.c, mid.a, mid.b, mid.turn = (getattr(legs[0], n)*(1-t)+getattr(legs[1], n)*t for n in ("c", "a", "b", "turn")); span = np.minimum(span, mid.outside(at[i]))
        u = np.clip((at[i, 2]-legs[0].fork+1.5)/8.5, 0, 1); d[i] = span+(d[i]-span)*(1-u)**3*(1+3*u)
    full = (d < 0).reshape(grid.n); low = grid.at[:, 2].reshape(grid.n)[0, 0] < up+18; shoe = np.pad(full[:, :, low], ((1, 1), (1, 1), (0, 0))); ball = 2.2/h
    core = distance_transform_edt(np.concatenate([np.repeat(shoe[:, :, :1], int(ball)+2, 2), shoe], 2)) > ball; full[:, :, low] &= (distance_transform_edt(~core) <= ball+.5)[1:-1, 1:-1, int(ball)+2:] | (at[:, 2].reshape(grid.n)[:, :, low] > 12)      # slices leave a toe with a flat top, and a toe is round
    full &= (grid.at[:, 2] > up).reshape(grid.n); F = (distance_transform_edt(~full)-distance_transform_edt(full)).astype("f4")*h; w = smooth(up+18, up+22, grid.at[:, 2]).reshape(grid.n); F = (F+w*(np.clip(d, -9, 9).reshape(grid.n)-F)).astype("f4"); return grid, gaussian_filter(F, .3/h)
