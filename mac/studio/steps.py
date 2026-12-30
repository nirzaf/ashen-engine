"""Feet: where they stand, when they step and how the legs reach them.

A foot stays where it was put until it steps. A path says where the body goes, the feet take turns to
follow it, and each leg bends to join the hips to its foot. So no foot slides, and a start, a stop or a
turn takes just the steps it needs."""
from bisect import bisect_right
from functools import lru_cache, partial

import numpy as np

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


@lru_cache(maxsize=64)
def course(keys):
    """Integrate cadence, travel and turn rate once. Seek a pose by time or a print by cycle."""
    times,period,stride,turn = np.array(keys,float).T
    if np.any(period<=0): raise ValueError("Give a positive period in seconds, such as 1.05")
    # goals() eases between keys. Include both ends, even on a very short beat.
    u = np.arange(128)/128
    def sample(q,f): return np.r_[(q[:-1,None]+np.diff(q)[:,None]*f).ravel(),q[-1]]
    x = sample(times,u)
    smooth = u*u*(3-2*u)
    def read(t,a,b,slopes):
        if t<a[0]: return b[0]+(t-a[0])*slopes[0]
        if t>a[-1]: return b[-1]+(t-a[-1])*slopes[-1]
        return np.interp(t,a,b)
    def integral(q):
        a = np.r_[0,np.cumsum(np.diff(x)*(q[1:]+q[:-1])*.5)]
        return a-read(0,x,a,q)
    rate = 1/sample(period,smooth)
    cycles = integral(rate)
    h = integral(sample(turn,smooth))
    speed = sample(stride,smooth)*rate
    dx,dy = integral(speed*np.sin(np.radians(h))),-integral(speed*np.cos(np.radians(h)))
    def phase(t): return read(t,x,cycles,rate)
    def when(v): return read(v,cycles,x,period)
    def walked(t):
        angle = np.interp(t,x,h)
        offset = np.array([np.interp(t,x,dx),np.interp(t,x,dy),0])
        if t<x[0] or t>x[-1]:
            i = 0 if t<x[0] else -1
            dt = t-x[i]
            change = turn[i]*dt
            offset += flat([0,-speed[i]*dt*np.sinc(change/360),0],np.radians(angle+.5*change))
            angle += change
        return offset,angle
    return phase,when,walked


def loop(keys):
    """A curve through (phase, value) that comes round to where it began and never overshoots: SciPy's PchipInterpolator,
    which takes longer to load than a person to walk."""
    x, y = np.array(keys, float).T; x, y = np.r_[x-1, x, x+1], np.r_[y, y, y]
    h = np.diff(x); m = np.diff(y)/h; go = np.sign(m[1:])*np.sign(m[:-1]) > 0; w, v = 2*h[1:]+h[:-1], h[1:]+2*h[:-1]
    d = np.zeros(len(x)); d[1:-1][go] = 1/((w[go]/m[:-1][go]+v[go]/m[1:][go])/(w+v)[go])
    t = (d[:-1]+d[1:]-2*m)/h; x, *parts = (q.tolist() for q in (x, y, d, (m-d[:-1])/h-t, t/h))
    return partial(along, x, parts)


def along(x, parts, u):
    """A curve of loop() at u, or at each of several. It stands on its own, so a gait can be handed to another process."""
    if np.ndim(u): return np.array([along(x, parts, k) for k in np.ravel(u)]).reshape(np.shape(u))
    i = bisect_right(x, u := float(u) % 1)-1; s = u-x[i]; a, b, c, e = (q[i] for q in parts)
    return a+b*s+c*(s*s)+e*(s*s*s)


def paced(curve, was, duty, much, air, v):
    """A curve of loop() for a foot that stood `was` of a round, for one that stands `duty` of it, `much` as large on the ground and `air` in the air."""
    v = np.asarray(v) % 1; return (much+(air-much)*ease(.8, 1.1, v/duty))*curve(np.where(v < duty, v/duty*was, 1-(1-v)/(1-duty)*(1-was)))


class Gait:
    """How feet go round: the share of a round each spends on the ground, when the hip passes over it, how it rolls and how high it lifts.

    Above 1 `late` keeps it behind for longer on its way, `early` lifts it sooner, and `knee` is how far its knee is bent, or more if the way asks for it.
    All that is at `speed` metres a second, and `slow` is how much longer it stays on the ground at half of that."""

    def __init__(self, duty, over, roll, lift, late=1., early=0., knee=None, speed=1., slow=0.): self.duty, self.over, self.lift, self.late, self.early, self.speed, self.slow = duty, over, lift, late, early, speed, slow; self.roll, self.knee = (loop(q) if isinstance(q, list) else q for q in (roll, knee))

    def to(self, other, much):
        """Part of the way from this gait to another."""
        if not much or much == 1: return other if much else self
        mix = lambda a, b: a+(b-a)*much; curve = lambda a, b: lambda v: mix(a(v), b(v)); return Gait(*(curve(a, b) if callable(a) else a and mix(a, b) for a, b in ((getattr(q, k) for q in (self, other)) for k in ("duty", "over", "roll", "lift", "late", "early", "knee", "speed", "slow"))))

    def at(self, speed):
        """This gait at another speed, for somebody 1.75 m tall. The faster it goes, the higher the feet lift and the more the knees give, and as the steps grow longer the feet roll further."""
        much = np.clip(np.abs(speed)/self.speed, .2, 1.8); duty = np.minimum(self.duty+self.slow*(1/much-1), .7); roll, knee = (q and partial(paced, q, self.duty, duty, *k) for q, k in ((self.roll, (much**.5, much**.5)), (self.knee, (much, much**.2))))
        return Gait(duty, self.over*duty/self.duty, roll, self.lift*much, self.late, self.early, knee, speed)

    def at_phase(self,v,duty):
        """Read a leg's stance and swing on this gait without moving its release."""
        return self.duty*v/duty if v<=duty else 1-(1-v)*(1-self.duty)/(1-duty)

    def swing(self, v):
        """How much of the way to its next place a foot has gone at v of its round, and how high it is lifted on the way, in leg lengths."""
        s = np.clip((v-self.duty)/(1-self.duty), 0, 1); return ease(0, 1, s**self.late), self.lift*np.sin(np.pi*s)**1.5*(1+self.early*np.sin(2*np.pi*s))

    def ride(self, v, up, flat, long, rest, stride, seconds, size=1., fall=9.81):
        """How far the hips are from where they are at rest, and how much higher each ankle has to come, as its heel rises and with all of its foot.

        The hips ride on the leg that carries them, as high above the ground between the feet as its knee holds them. The next leg takes over as it has landed. Where no leg carries they fall
        freely and come down on the heel, the knee bent as the gait lands it. Then each leg gives and pushes just as much as the fall asks, hardest as it lands
        and less and less as it runs out behind the body. A leg does not hold the hips back as it leaves or while it is in the air: its foot comes along.

        For each leg `v` is its place in the round, `up` and `flat` how far its ankle is above its hip and beside it before the hips move, `long` how far it reaches
        and `rest` how far its ankle is above its hip on the level. A round covers `stride` metres in `seconds`, and `size` makes the knees that carry bend more or less."""
        reach = lambda v, flat: np.sqrt(np.maximum((long*np.cos(np.radians((size+(1-size)*ease(.8, 1.1, v/self.duty))*self.knee(v))/2))**2-flat**2, 0)); v = np.asarray(v) % 1; fly = ease(.6, .5, self.duty); on = np.minimum(self.duty, .5)

        def bounce(v): s = np.minimum(v/on, 1); return (on*(s*s*(15-5*s*s+s**4)/16+np.maximum(v/on-1, 0))-v*v/2-(.5-.3125*on)*v).mean(0)*fall*seconds**2

        # Only legs still on the floor carry weight. In flight pass from the last support to the next landing.
        leave = np.minimum(.6,self.duty)
        w = ease(0,.1,v)*(1-ease(leave-.1,leave,v))
        w = np.where(w.sum(0)>0,w,v==v.min(0))
        w = w/w.sum(0)
        high = (w*(up+reach(np.minimum(v,.5),flat))).sum(0)
        land = rest+.05*long*np.sin(np.radians(self.roll(0.)))+reach(0., self.over*abs(stride)-.03*long)
        air = ease(np.minimum(on,.499),.5,v.min(0))
        next_ = (v==v.max(0))
        landing = (1-air)*(w*land).sum(0)+air*(next_*land).sum(0)/next_.sum(0)
        high = (1-fly)*high+fly*(landing+bounce(v)-bounce((v-v[0]) % 1))
        # Fast runs settle at about 50 degrees of knee flexion in support. A long
        # requested stride must not turn the free fall into an ever deeper crouch.
        knee = np.sqrt(np.maximum(0,(long*np.cos(np.radians(22*size)))**2-flat**2))
        give = ease(0,.2,v/self.duty)*(1-ease(.7,1,v/self.duty))
        excess = np.maximum(0,up+knee-high)
        high += fly*(w*give*excess**2/(excess+.023*long)).sum(0)
        k = .003*long; more = k*np.logaddexp(0, np.minimum((high-up-reach(v, flat))/k, 500))
        off = ease(1, 1.25, v/self.duty)
        return high, ease(.45, .75, v/self.duty)*(1-off)*more, off*(1-(1-fly)*ease(.82, 1, v))*more


# The roll is how far the toes point up, in degrees, through a round that begins as the heel lands.
WALK = Gait(.62, .245, [(0, 22), (.07, 0), (.30, 0), (.42, -5), (.50, -15), (.60, -44), (.67, -64), (.74, -52), (.82, -22), (.90, 8), (.96, 22)], .03, 1.05, .8, [(0, 3), (.13, 16), (.32, 4), (.50, 5), (.62, 26), (.74, 55), (.86, 28), (.95, 4)], 1.24, .05)
RUN = Gait(.44, .16, [(0, 14), (.06, 0), (.18, -3), (.30, -17), (.40, -44), (.44, -55), (.52, -76), (.60, -88), (.70, -75), (.80, -39), (.90, 3), (.96, 14)], .14, 1.25, .3, [(0, 4), (.20, 4), (.40, 8), (.46, 18), (.54, 48), (.70, 88), (.84, 45), (.95, 6)], 2.5, .12)
AMBLE = Gait(.78, .39, [(0, 0), (.5, 0)], .16)
TROT = Gait(.45, .20, [(0, 0), (.5, 0)], .22)


def tread(gait, v, scale, old=0.):
    """A foot at v of its round, for a body `scale` metres tall: how far its toes point up, how high it lifts, how much of its swing is behind it and how far through the round it is past the hips."""
    gone, lift = gait.swing(v); return gait.roll(v)*(1-.28*old), .5*scale*lift, gone, v-gait.over


# Where a skate goes through a round, beside the place under the hips and in leg lengths: out to its side, ahead and up. Then how far it
# turns out and how far its toes point up, in degrees. A round begins as it touches down, carries the body, and ends in a push.
SKATE = [loop(q) for q in ([(0, 0), (.25, -.05), (.45, .04), (.60, .30), (.70, .34), (.88, .06)], [(0, .12), (.25, .06), (.45, -.06), (.60, -.26), (.72, -.40), (.90, -.02)], [(0, 0), (.62, 0), (.76, .10), (.90, .05), (.98, 0)],
                           [(0, 3), (.40, 9), (.60, 30), (.74, 22), (.95, 3)], [(0, 0), (.58, 0), (.74, -24), (.95, 0)])]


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
        self.heel, self.tip = at(q-ahead*.36*self.size), at(q+ahead*1.12*self.size); self.ball = j[e+1] if self.foot > 1 else self.tip

    def rolled(self, pitch):
        """Where the ankle goes, and how foot and toes turn, when a standing foot rolls over its heel or its ball."""
        if self.size < .03*self.long: a = spin(self.side*pitch*.35); return self.rest, a, a
        a = spin(self.side*pitch)
        if pitch >= 0: return self.heel+a @ (self.rest-self.heel), a, a
        if self.foot==1: return self.tip+a @ (self.rest-self.tip), a, a
        toes = spin(self.side*min(0., pitch+34)); ball = self.tip+toes @ (self.ball-self.tip); return ball+a @ (self.rest-self.ball), a, toes

    def bend(self, hip, ankle, way):
        """How every stretch is turned when the ankle is where it should be and the knee faces `way`."""
        d = way.T @ (ankle-hip); r = -np.linalg.norm(d); x = np.interp(r, -self.reach, self.angles); e = np.array([np.interp(r, -self.reach, self.ends[:, k]) for k in range(3)]); aim = way @ spin(between(e, d)); return [aim @ spin(self.side*np.degrees(x)*f) for f in self.fold]


class Path:
    """Where a figure goes while it does its moves, and where its feet stand on the way.

    `walks` are (from, to, 1 for a run), `faces` (from, to, degrees) and `slides` (from, to, metres a second) in seconds. `own` is how far the scene has
    turned the figure at any time. While it walks that steers it, and while it stands it turns feet and all."""

    def __init__(self, mover, walks, faces, own, slides=()): self.m, self.walks, self.faces, self.own, self.slides, self.until = mover, walks, faces, own, slides, -np.inf

    def face(self, x):
        """The way it has turned itself by time x, in degrees."""
        total = np.zeros_like(np.asarray(x, float))
        for a, b, by in self.faces:
            a0 = max(a, 0); by = by if by is not None else None if b > 1e8 else 360
            total = total+(90*np.maximum(x-a0, 0) if by is None else by*ease(a0, b if b < 1e8 else a0+max(.4, abs(by)/120), x))
        return total

    def lay(self, t):
        """Lay the path out well past time t."""
        m = self.m
        ahead = max(4.,3.2*max(m.round,m.quick_round))
        if t+ahead <= self.until: return
        self.until = 10*np.ceil((max(t, 0)+ahead)/10)+ahead
        first = -np.ceil(ahead) if any(a < -1e8 for a, *_ in (*self.walks, *self.slides)) else 0.
        self.x = x = np.arange(round(first*RATE), round(self.until*RATE)+1)/RATE
        zero = round(-first*RATE); go, quick = np.zeros_like(x), np.zeros_like(x)
        for a, b, fast in self.walks: fade = min(.7, (b-a)/3); w = (ease(a, a+fade, x) if a > -1e8 else 1)*(1-ease(b-fade, b, x)); go = np.maximum(go, w); quick = np.maximum(quick, w*fast)
        self.glide, slide = np.zeros_like(x), np.zeros_like(x)
        for a, b, speed in self.slides: fade = min(1.1, (b-a)/3); w = (ease(a, a+fade, x) if a > -1e8 else 1)*(1-ease(b-fade, b, x)); self.glide = np.maximum(self.glide, w); slide = np.maximum(slide, w*speed)
        moves = np.maximum(go, self.glide)
        face = np.radians(self.face(x))
        own = np.radians([self.own(v) for v in x]) if self.own else np.zeros_like(x)
        # Even the first slow step turns in world space. Only at rest do the feet turn with the scene.
        steering = np.where((go[1:]>0)|(go[:-1]>0),1.,(moves[1:]+moves[:-1])/2)
        steer = np.r_[0,np.cumsum(np.diff(own)*steering)]
        self.go, self.quick, self.way = go, quick, face+steer
        self.true = face+own
        pace = go*(m.pace*(1-quick)+m.dash*quick)

        def gone(h, pace): c, s = np.cos(h), np.sin(h); v = np.stack((c*m.ahead[0]-s*m.ahead[1], s*m.ahead[0]+c*m.ahead[1]), 1)*pace[:, None]; at = np.vstack((np.zeros(2), np.cumsum((v[1:]+v[:-1])/2, 0)/RATE)); return at-at[zero]
        self.at, self.world = gone(self.way, pace), gone(self.true, pace+slide); every = m.round*(1-quick)+m.quick_round*quick; self.lean = np.clip(np.degrees(np.arctan(slide*np.gradient(self.true, x)/9.81)), -28, 28) if self.slides else slide; busy = np.maximum(moves, np.minimum(np.abs(np.gradient(face, x))/np.radians(130), 1.2)); on = busy > .02
        rate = np.maximum(np.sqrt(busy), .55)/every/RATE; self.phase = np.empty_like(x); rest = p = m.gait.duty-.004; cuts = [0, *(np.flatnonzero(np.diff(on))+1), len(x)]
        for a, b in zip(cuts, cuts[1:]):
            if on[a]: q = p+np.cumsum(rate[a:b])
            else: q = np.minimum(p+.95/m.round/RATE*np.arange(1, b-a+1), p+1+(rest-p) % 1 if a else p)      # the last steps bring the feet home, and all of them stand
            self.phase[a:b] = q; p = q[-1]
        if first < 0: self.phase -= self.phase[zero]-.15
        self.rounds = {leg.name: np.maximum.accumulate(self.phase+self.lag(leg, quick)) for leg in m.walkers}

    def read(self, t, *what): return [np.interp(t, self.x, q) if q.ndim == 1 else np.array([np.interp(t, self.x, q[:, 0]), np.interp(t, self.x, q[:, 1])]) for q in what]

    def place(self, leg, phase):
        """Where a foot belongs as the hips pass over it: the floor under the body, and the way it points."""
        x = np.interp(phase, self.phase, self.x)
        at, h, go = self.read(x, self.at, self.way, self.go)
        home, stride = self.m.homes[leg.name]
        yaw = self.m.stance.get("feet", {}).get(leg.name, (0, 0, 0))[2]
        return at+flat(home*(1-go)+stride*go, h), h+np.radians(yaw)*(1-go)

    def lag(self, leg, quick): return self.m.lag[leg.name]*(1-quick)+self.m.fast_lag[leg.name]*quick

    def fall(self, leg, k):
        """Footprint k of a leg: where it is, how much of a run it lands with, and when the hips pass over it. All that stays as it was when the foot landed."""
        quick, = self.read(np.interp(k, self.rounds[leg.name], self.x), self.quick); over = k-self.lag(leg, quick)+self.m.gait.to(self.m.fast, quick).over; return self.place(leg, over), quick, over

    def foot(self, leg, t, rounds=None):
        """The ankle at time t, the way the foot points, and how foot and toes are rolled."""
        m, L = self.m, leg.long; u, = self.read(t, self.rounds[leg.name]); k = np.floor(u); u -= k
        here, quick, over = self.fall(leg, k); gait = m.gait.to(m.fast, quick); duty = gait.duty
        if rounds is not None: rounds[leg.name] = u,duty
        # A landing needs the previous foothold. Push-off and swing need the next one.
        landing = u < duty and u < .5*duty
        other, then, _ = self.fall(leg, k+(-1 if landing else 1))

        def far(a, b):
            return np.linalg.norm(b[0]-a[0])+abs(b[1]-a[1])*max(leg.size, .1*L)

        distance = far(other, here) if landing else far(here, other)
        now = float(ease(.012*L, .45*L, distance))

        def past(x):                                                     # a heel comes up as the body moves on past it, and not before
            over_at, turned = self.read(np.interp(over, self.phase, self.x), self.at, self.way)
            on_at, faced = self.read(x, self.at, self.way)
            full = (np.interp(x, self.x, self.phase)-over)*distance
            return now*min(1., 1.02*far((over_at, turned), (on_at, faced))/max(full, 1e-9))

        def stood(v, spot, a): q, foot, toes = leg.rolled(gait.roll(v)*a); return np.array([*(spot[0]+flat((q-leg.rest)[:2], spot[1])), q[2]]), foot, toes
        if u < duty:
            q, foot, toes = stood(u, here, now if landing else past(t))
            return q, here[1], foot, toes
        s = (u-duty)/(1-duty)
        gait = m.gait.to(m.fast, quick+(then-quick)*float(ease(0, 1, s)))
        v = gait.at_phase(u,duty); f, up = gait.swing(v)
        off = past(np.interp(k+duty, self.rounds[leg.name], self.x))
        spot = here[0]+(other[0]-here[0])*f, here[1]+(other[1]-here[1])*float(ease(.05, .95, s))
        q, foot, toes = stood(v, spot, off+(now-off)*float(ease(0, .5, s)))
        q[2] += L*(up*max(1, .11*(leg.size < .03*L)/gait.lift)*now+.02*np.sin(np.pi*s)*(1-now)*float(ease(.004*L, .02*L, distance)))
        return q, spot[1], foot, toes
