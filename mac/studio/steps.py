"""Feet: where they stand, when they step and how the legs reach them.

A foot stays where it was put until it steps. A path says where the body goes, the feet take turns to
follow it, and each leg bends to join the hips to its foot. So no foot slides, and a start, a stop or a
turn takes just the steps it needs."""
import numpy as np
from scipy.interpolate import PchipInterpolator

UP = np.array([0, 0, 1.])
RATE = 120                                       # how finely a path is laid out, in steps a second
ease = lambda a, b, x: (lambda t: t*t*(3-2*t))(np.clip((x-a)/(b-a), 0, 1))


def spin(v):
    """The matrix of a rotation vector in degrees."""
    a = np.radians(np.linalg.norm(v))
    if a < 1e-9: return np.eye(3)
    x, y, z = np.asarray(v, float)/np.linalg.norm(v); k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3)+np.sin(a)*k+(1-np.cos(a))*k @ k


def between(a, b):
    """The rotation vector that takes one direction to another by the shortest way."""
    a, b = a/np.linalg.norm(a), b/np.linalg.norm(b); c = np.cross(a, b); s = np.linalg.norm(c)
    if s < 1e-6: return np.zeros(3) if a @ b > 0 else np.array([0, 180., 0])
    return c/s*np.degrees(np.arctan2(s, a @ b))


def flat(q, h):
    """Points turned about the upright by h, in radians."""
    c, s = np.cos(h), np.sin(h); return np.array([c*q[0]-s*q[1], s*q[0]+c*q[1], *q[2:]])


def loop(keys):
    """A curve through (phase, value) that comes round to where it began."""
    x, y = np.array(keys, float).T; f = PchipInterpolator(np.r_[x-1, x, x+1], np.r_[y, y, y]); return lambda u: float(f(u % 1))


class Gait:
    """How feet go round: the share of a round each spends on the ground, when the hip passes over it, how it rolls and how high it lifts."""

    def __init__(self, duty, over, roll, lift): self.duty, self.over, self.roll, self.lift = duty, over, loop(roll), lift


# The roll is how far the toes point up, in degrees, through a round that begins as the heel lands.
WALK = Gait(.62, .25, [(0, 15), (.075, 0), (.30, 0), (.40, -6), (.50, -24), (.60, -52), (.645, -56), (.72, -40), (.80, -12), (.88, 6), (.95, 15)], .012)
RUN = Gait(.36, .13, [(0, 6), (.05, 0), (.17, 0), (.25, -16), (.33, -44), (.40, -66), (.52, -70), (.68, -34), (.85, 2), (.95, 8)], .24)
AMBLE = Gait(.78, .39, [(0, 0), (.5, 0)], .16)
TROT = Gait(.45, .20, [(0, 0), (.5, 0)], .22)


class Leg:
    """One leg at rest: the chain from hip to ankle, and the foot beyond it."""

    def __init__(self, limb, ahead, side):
        j = limb.joints; self.name, self.joints, self.side, n = limb.name, j, side, len(j); self.long = max(float(j[0][2]-j[-1][2]), 1e-3)
        self.ankle = e = next((k for k in range(2, n) if j[k][2]-j[-1][2] < .16*self.long), n-1); self.bones = V = np.diff(j[:e+1], axis=0); self.foot = n-1-e; self.rest = q = j[e]
        s = []                                                           # which way each joint folds further
        for k in range(1, e): c = np.cross(V[k-1], V[k]) @ side; bend = np.degrees(np.arcsin(np.clip(c/np.linalg.norm(V[k-1])/np.linalg.norm(V[k]), -1, 1))); s.append(float(np.sign(bend)) if abs(bend) > 9 and e > 2 else -1. if k == 1 else 1.)
        self.fold = np.cumsum([0., *s]); a = np.radians(np.linspace(-40, 150, 191)); ang = a[:, None]*self.fold; along = np.outer(V @ side, side); off = V-along
        ends = (np.cos(ang)[..., None]*off+np.sin(ang)[..., None]*np.cross(side, off)+along).sum(1); r = np.linalg.norm(ends, axis=1); top = int(np.argmax(r)); a, ends, r = a[top:], ends[top:], r[top:]; own = np.r_[True, np.diff(np.minimum.accumulate(r)) < 0]
        self.angles, self.ends, self.reach = a[own], ends[own], r[own]; self.stiff = len(V) < 2
        self.size = max(0., float((j[-1]-q) @ ahead)) if self.foot else 0.; at = lambda p: np.array([p[0], p[1], 0.])      # heel, ball and toes on the floor
        self.heel, self.tip = at(q-ahead*.36*self.size), at(q+ahead*1.12*self.size); self.ball = at(j[e+1]) if self.foot > 1 else at(q+ahead*.6*self.size)

    def rolled(self, pitch):
        """Where the ankle goes, and how foot and toes turn, when a standing foot rolls over its heel or its ball."""
        if self.size < .03*self.long: a = spin(self.side*pitch*.35); return self.rest, a, a
        a = spin(self.side*pitch)
        if pitch >= 0: return self.heel+a @ (self.rest-self.heel), a, a
        toes = spin(self.side*min(0., pitch+34)); ball = self.tip+toes @ (self.ball-self.tip); return ball+a @ (self.rest-self.ball), a, toes

    def bend(self, hip, ankle, way):
        """How every stretch is turned when the ankle is where it should be and the knee faces `way`."""
        d = way.T @ (ankle-hip); r = -np.linalg.norm(d); x = np.interp(r, -self.reach, self.angles); e = np.array([np.interp(r, -self.reach, self.ends[:, k]) for k in range(3)]); aim = way @ spin(between(e, d)); return [aim @ spin(self.side*np.degrees(x)*f) for f in self.fold]


class Path:
    """Where a figure goes while it does its moves, and where its feet stand on the way.

    `walks` are (from, to, 1 for a run) and `faces` (from, to, degrees) in seconds. `own` is how far the scene has
    turned the figure at any time. While it walks that steers it, and while it stands it turns feet and all."""

    def __init__(self, mover, walks, faces, own): self.m, self.walks, self.faces, self.own, self.until = mover, walks, faces, own, -1.

    def face(self, x):
        """The way it has turned itself by time x, in degrees."""
        total = np.zeros_like(np.asarray(x, float))
        for a, b, by in self.faces:
            a0 = max(a, 0); by = by if by is not None else None if b > 1e8 else 360
            total = total+(90*np.maximum(x-a0, 0) if by is None else by*ease(a0, b if b < 1e8 else a0+max(.4, abs(by)/120), x))
        return total

    def lay(self, t):
        """Lay the path out well past time t."""
        if t+4 <= self.until: return
        self.until = 10*np.ceil((t+4)/10)+4; m = self.m; first = -4. if any(a < -1e8 for a, *_ in self.walks) else 0.; self.x = x = np.arange(round(first*RATE), round(self.until*RATE)+1)/RATE; zero = round(-first*RATE); go, quick = np.zeros_like(x), np.zeros_like(x)
        for a, b, fast in self.walks: fade = min(.7, (b-a)/3); w = (ease(a, a+fade, x) if a > -1e8 else 1)*(1-ease(b-fade, b, x)); go = np.maximum(go, w); quick = np.maximum(quick, w*fast)
        face = np.radians(self.face(x)); own = np.radians([self.own(v) for v in x]) if self.own else np.zeros_like(x); steer = np.r_[0, np.cumsum(np.diff(own)*(go[1:]+go[:-1])/2)]; self.go, self.quick, self.way = go, quick, face+steer; self.true = face+own; pace = go*(m.pace*(1-quick)+m.dash*quick)

        def gone(h): c, s = np.cos(h), np.sin(h); v = np.stack((c*m.ahead[0]-s*m.ahead[1], s*m.ahead[0]+c*m.ahead[1]), 1)*pace[:, None]; at = np.vstack((np.zeros(2), np.cumsum((v[1:]+v[:-1])/2, 0)/RATE)); return at-at[zero]
        self.at, self.world = gone(self.way), gone(self.true); every = m.round*(1-quick)+m.quick_round*quick; busy = np.maximum(go, np.minimum(np.abs(np.gradient(face, x))/np.radians(130), 1.2)); on = busy > .02
        rate = np.maximum(np.sqrt(busy), .55)/every/RATE; self.phase = np.empty_like(x); rest = p = m.gait.duty-.004; cuts = [0, *(np.flatnonzero(np.diff(on))+1), len(x)]
        for a, b in zip(cuts, cuts[1:]):
            if on[a]: q = p+np.cumsum(rate[a:b])
            else: q = np.minimum(p+.95/m.round/RATE*np.arange(1, b-a+1), p+1+(rest-p) % 1 if a else p)      # the last steps bring the feet home, and all of them stand
            self.phase[a:b] = q; p = q[-1]
        if first < 0: self.phase -= self.phase[zero]-.15

    def read(self, t, *what): return [np.interp(t, self.x, q) if q.ndim == 1 else np.array([np.interp(t, self.x, q[:, 0]), np.interp(t, self.x, q[:, 1])]) for q in what]

    def place(self, leg, phase):
        """Where a foot belongs as the hips pass over it: the floor under the body, and the way it points."""
        x = np.interp(phase, self.phase, self.x); at, h, go = self.read(x, self.at, self.way, self.go); home, stride = self.m.homes[leg.name]; return at+flat(home*(1-go)+stride*go, h), h

    def foot(self, leg, t):
        """The ankle at time t, the way the foot points, and how foot and toes are rolled."""
        m, (phase, quick) = self.m, self.read(t, self.phase, self.quick); mix = lambda a, b: a*(1-quick)+b*quick; duty, over, lag = mix(m.gait.duty, m.fast.duty), mix(m.gait.over, m.fast.over), mix(m.lag[leg.name], m.fast_lag[leg.name]); roll = lambda v: mix(m.gait.roll(v), m.fast.roll(v))
        k = np.floor(phase+lag); u = phase+lag-k; back, here, there = (self.place(leg, k+n-lag+over) for n in (-1, 0, 1)); L = leg.long; far = lambda a, b: np.linalg.norm(b[0]-a[0])+abs(b[1]-a[1])*max(leg.size, .1*L); much = lambda a, b: float(ease(.012*L, .45*L, far(a, b))); now = much(here, there)

        def past(x):                                                     # a heel comes up as the body moves on past it, and not before
            over_at, turned = self.read(np.interp(k-lag+over, self.phase, self.x), self.at, self.way); on_at, faced = self.read(x, self.at, self.way); full = (np.interp(x, self.x, self.phase)+lag-k-over)*far(here, there)
            return now*min(1., 1.02*far((over_at, turned), (on_at, faced))/max(full, 1e-9))

        def stood(v, spot, a): q, foot, toes = leg.rolled(roll(v)*a); return np.array([*(spot[0]+flat((q-leg.rest)[:2], spot[1])), q[2]]), foot, toes
        if u < duty: q, foot, toes = stood(u, here, much(back, here) if u < .5*duty else past(t)); return q, here[1], foot, toes
        off = past(np.interp(k-lag+duty, self.phase, self.x)); s = (u-duty)/(1-duty); e = .01; p0, a0, p1, a1 = (stood(v, spot, a)[0] for v, spot, a in ((duty, here, off), (duty-e, here, off), (0, there, now), (e, there, now))); v0, v1 = (p0-a0)/e*(1-duty), (a1-p1)/e*(1-duty)
        q = (2*s**3-3*s*s+1)*p0+(s**3-2*s*s+s)*v0+(3*s*s-2*s**3)*p1+(s**3-s*s)*v1; up = np.sin(np.pi*s); _, foot, toes = leg.rolled(roll(u)*(off+(now-off)*float(ease(0, .5, s)))); q[2] += L*(max(mix(m.gait.lift, m.fast.lift), .11*(leg.size < .03*L))*up**1.5*now+.02*up*(1-now)*float(ease(.004*L, .02*L, far(here, there))))
        if leg.size and up > 1e-3: low = q[2]+min((foot @ (leg.ball-leg.rest)+toes @ (leg.tip-leg.ball))[2], (foot @ (leg.heel-leg.rest))[2]); need = .016*L*up; q[2] += need*np.logaddexp(0, 2*(need-low)/need)/2      # the toes clear the floor
        return q, here[1]+(there[1]-here[1])*float(ease(.05, .95, s)), foot, toes
