"""Weight: one law that moves every person.

A move is weight going from one support to the next, and the rest of the body answering to it. A film knows the future, so a
whole move is worked out once, with what is still to come, and every moment is read from it. Nobody steers a step: the weight has
to be gone before a foot can lift, and that is where the lean before it comes from.

Metres, Z up, a body faces -Y and its left is +X. Degrees. phrases.py has the words this plays."""
from __future__ import annotations

import numpy as np
from scipy.linalg import eigh, solve_banded
from scipy.ndimage import gaussian_filter1d, maximum_filter1d

RATE, G = 120, 9.81
ROUND = 2.                                         # seconds laid out before and after what was asked for, for the lean into it and the settling, for a body of 1.70. Taller ones take longer, as pendulums do

# The weight of each part as a share of the whole, and how far down the part it lies. de Leva 1996, table 4, women and men.
MASS = dict(pelvis=(.1247, .1117), waist=(.1465, .1633), chest=(.1545, .1596), head=(.0668, .0694), arm=(.0255, .0271), forearm=(.0138, .0162), hand=(.0056, .0061), thigh=(.1478, .1416), shin=(.0481, .0433), foot=(.0129, .0137))
MIDDLE = dict(arm=(.5754, .5772), forearm=(.4559, .4574), hand=(.40, .40), thigh=(.3612, .4095), shin=(.4416, .4459))
# Lengths as a share of height. Winter 2009, figure 4.1, but for the joints of the hips and the stretches of the back, which are sensible values.
SIZE = dict(hips=.100, thigh=.245, shin=.246, ankle=.039, heel=.030, ball=.080, toe=.118, low_back=.075, back=.085, chest=.125, neck=.050, head=.130, collar=.095, arm=.172, forearm=.146, hand=.108, drop=.018)

STAND, STRAIGHT = .006, (.0012, .008)              # how far the leg that carries gives while standing (12 degrees at the knee), and the straightest a leg gets on the ground and in the air, in parts of it. Sensible.
FOLD = .05                                         # how far the leg behind gives as it leaves the ground, in parts of it: 36 degrees at the knee, as in every table of walking
SWING = dict(base=.36, per=.22, most=.80)          # seconds a foot is in the air for no way at all, and more for each leg length (measured: .49 for a first or last step); at most this share of the time there is
LIFT = (.045, .05)                                 # how high the ankle goes on the way, in parts of the leg, and more for each leg length. Sensible.
TAKE, SHIFT = .20, (.45, .35)                      # seconds a foot that has landed needs to take the weight, and the weight needs to go over while both stand. Sensible.
GIVE = (.003, .012, .030, .42)                     # the knee after a landing, in parts of the leg: for any, for each leg length stepped, for a hard one; and seconds until it is over. Measured in dance: .012 [.002-.023], since a knee arrives bent already
FALL = .26, .30                                    # seconds a body gathers for a jump and catches it, for each metre a second it leaves or lands with, and the least. So the ground never has to pull and pushes with about three times the weight. Measured: .47 and .19 to go up, .43 to be back, at about 1.8 m/s
DROP, STEP = 5., 9.                                # degrees the hips drop on the side without weight, and turn for each leg length between the feet. Sensible.
SPINE = dict(hz=5.2, calm=.62, turn=(.1, -.25, -.45), side=(.45, 0., -.25), lean=(.5, .25, .1), share=(.3, .65, 1.))   # each stretch of the back follows the one below: how quick, how calm, what it takes over from the hips, and its part in where the chest goes. Sensible.
BOW = 40.                                          # degrees the back bends forward for each leg length the knees give. Measured: 20 to 38 against the height of the hips
BENT = 55                                          # degrees the back folds at most to bring the weight ahead. Measured: 46 [42-50] on the way to a seat
NECK = dict(hz=3.6, calm=.75)
HAND = dict(hz=4.2, calm=.62, flop=.55, quick=8.)   # the wrist on its way, how loosely the hand trails behind the forearm, and how quick it turns by itself: it rounds a swing to and fro. Sensible.
MIDWAY = np.radians(35)                             # how far the middle of what a forearm can turn lies behind where it hangs: palms go round that way, never through the end of it
ARM = dict(shoulder=.9, elbow=1.3, calm=.28, drive=.6, follow=2.0, out=7., back=5., bend=27., inward=7.)     # the hanging arm: tone at both joints as a share of its own weight's pull, calm, how strongly a moving shoulder drives it, and how many degrees it swings for each the chest is turned against the hips, sensible; how it hangs, in degrees, measured: 8 [4-12] off the upright, elbow 30 [26-34]
SITS = .85                                         # the share of the weight a seat bears, the feet have the rest. Sensible.
EDGE = .15                                         # the share of the weight both hands take on the edge of a seat, on the way down and up. Sensible.
SEAT = 1.08, .42, .28                              # seconds from the seat to standing or back, for the weight to go over to it, and for the hips to sink in after the first touch. Measured: .77 from the first to the last twentieth, the last 5 cm in .3 to .5
REACH = (.36, .16)                                 # seconds a hand needs for no way, and more for each arm length. Measured: .47 to .78 for a quarter to a whole leg length
TRUNK, HEAD = (.35, .009), (.28, .005)             # seconds the back and the head need, and more for each degree. Sensible.
EYES = (.03, .0022)                                # the same for the eyes, Bahill 1975
COLLAR = (.33, 32., 34.)                           # degrees the collarbone lifts for each the arm goes past the second number, and the most. Inman 1944.
SWAY, BREATH = .0035, (.24, .5)                     # metres a standing body wanders, and breaths a second with the degrees the chest rises
OWN = .28                                          # how much bigger or smaller than most a person dances, as the spread of a logarithm. Measured between takes: quartiles at .7 and 1.5
SPLIT = 1.25                                       # how far apart two standing feet get at most, in parts of the leg. Sensible.
OFTEN = (.05, .16)                                 # how much a repeat differs: beats, and share of its size. The knees keep the count closer. Measured between two repeats: .10 [.05-.20] and .37 [.15-.69], of which this is the careful half

FEET, HANDS, SIDES = ("left", "right"), ("left_hand", "right_hand"), np.array([1., -1.])
PARTS = ("pelvis", "low_back", "back", "chest", "neck", "head", *(s+q for q in ("_collar", "_arm", "_forearm", "_hand", "_thigh", "_shin", "_foot", "_toes") for s in FEET))
AT = {n: i for i, n in enumerate(PARTS)}
FRAMES = ("chest", "world", "head", "hips", "left_knee", "right_knee", "seat", "middle")


class Body:
    """The plain body: how long each part is, in metres, and its share of the weight. Give what was measured, the rest follows from the height. It stands with its feet `wide` from the middle and `out` degrees turned out."""

    def __init__(self, height=1.70, sex="woman", **sizes):
        m = int(sex == "man"); self.height = height
        for k, share in SIZE.items(): setattr(self, k, float(sizes.get(k, share*height)))
        self.leg, self.reach = self.thigh+self.shin, self.arm+self.forearm; self.wide, self.out = float(sizes.get("wide", .5*self.hips+.012*self.leg)), float(sizes.get("out", 7.)); self.mass, self.middle = ({k: v[m] for k, v in q.items()} for q in (MASS, MIDDLE))


# ---- small tools, all over (people, moments, ...) ------------------------------------------------
def unit(v): return v/np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)
def dot(a, b): return (a*b).sum(-1, keepdims=True)
def soft(x, k): return k*np.logaddexp(0, x/k)      # x above zero, nothing below, and no corner between
def go(R, v): return (R @ np.asarray(v)[..., None])[..., 0]
def cross(a, b): return np.stack((a[..., 1]*b[..., 2]-a[..., 2]*b[..., 1], a[..., 2]*b[..., 0]-a[..., 0]*b[..., 2], a[..., 0]*b[..., 1]-a[..., 1]*b[..., 0]), -1)


def turned(turn, side=0., lean=0.):
    """Turned about the upright, tipped to its left, bent forward."""
    q = np.radians(np.stack(np.broadcast_arrays(turn, side, lean))); (a, b, c), (d, e, f) = np.cos(q), np.sin(q)
    return np.stack((a*b, a*e*f-d*c, a*e*c+d*f, d*b, d*e*f+a*c, d*e*c-a*f, -e, b*f, b*c), -1).reshape(*a.shape, 3, 3)


def framed(way, bulge):
    """The frame of a stretch that runs along `way`, with `bulge` the side it is bent out behind. It stands upright where a limb hangs straight down."""
    z = -unit(way); y = unit(bulge-dot(bulge, z)*z); return np.stack((cross(y, z), y, z), -1)


def bent(a, c, first, second, pole):
    """Where the joint between two stretches lies, and where their end gets to."""
    way = c-a; far = np.linalg.norm(way, axis=-1, keepdims=True); way = way/np.maximum(far, 1e-9); d = np.clip(far, abs(first-second)+1e-3*(first+second), (first+second)*(1-1e-5))
    along = (first**2-second**2+d*d)/(2*d); return a+way*along+unit(pole-dot(pole, way)*way)*np.sqrt(np.maximum(first**2-along**2, 0)), a+way*d


def swung(a, b, u, by):
    """From one direction to another along the arc, as a limb goes. The more they are opposites the more it goes round `by`."""
    def arc(a, b): q = np.arccos(np.clip(dot(a, b), -1, 1)); return unit(np.where(q < 1e-3, a*(1-u)+b*u, a*np.sin((1-u)*q)+b*np.sin(u*q)))
    half = unit(a+b+by*((1-dot(a, b))/2)**2); return arc(arc(a, half), arc(half, b))


def carried(v, a, b):
    """A direction square to a, turned along as a turns to b by the smallest way."""
    return v-(a+b)*dot(b, v)/np.maximum(1+dot(a, b), .1)


def sooner(u, seconds):
    n = u.shape[1]; x = np.clip(np.arange(n)+seconds*RATE, 0, n-1); i = np.minimum(x.astype(int), n-2); f = (x-i).reshape(-1, *(1,)*(u.ndim-2)); return u[:, i]*(1-f)+u[:, i+1]*f


def lagged(u, hz, calm, ahead=0):
    """A damped spring that is led by u. With `ahead` it sets out as much sooner as it would come too late, since a film knows what is coming."""
    w = 2*np.pi*hz; k = 2*RATE; a = np.array([k*k+2*calm*w*k+w*w, 2*w*w-2*k*k, k*k-2*calm*w*k+w*w]); b = np.array([1, 2, 1])*w*w/a[0]
    if ahead: u = sooner(u, 2*calm/w*ahead)
    from scipy.signal import lfilter                          # it takes .15 s to load, and every helper comes through here
    return lfilter(b, a/a[0], u-u[:, :1], axis=1)+u[:, :1]


def wander(rng, t, many, loop=None):
    """What is never quite still: slow waves without a common measure, about one in size."""
    f = np.geomspace(.07, .9, 6); f = np.maximum(np.round(f*loop), 1)/loop if loop else f*rng.uniform(.85, 1.18, 6); size = f**-.6; size = size/np.sqrt((size**2).sum()/2)
    return np.sin(2*np.pi*(f[:, None]*t[:, None, None]+rng.uniform(0, 1, (many, 6)).T[None])).transpose(0, 2, 1) @ size


class Track:
    """Keys of many people for one thing, each (when, what, seconds it needs, how hard, how long it holds). It goes to a key in the time it needs, or in the time there is, waits where it has time, and does not stop at a key it only passes. Of two for one moment the later one named counts."""

    def __init__(self, keys, first, pace=(.3, 0.)):
        first = first if isinstance(first, list) else [first]*len(keys); keys = [sorted(k, key=lambda r: r[0]) for k in keys]; keys = [[r for r, n in zip(k, [*k[1:], None]) if n is None or n[0]-r[0] > .02] for k in keys]; rows = [r for f, k in zip(first, keys) for r in [(-900., f, None, 0., 0.), *k]]; self.who = np.repeat(np.arange(len(keys)), [len(k)+1 for k in keys]); self.people = len(keys)
        self.when = w = np.array([r[0] for r in rows]); self.value = v = np.array([np.broadcast_to(r[1], np.shape(first[0])) for r in rows], float).reshape(len(rows), -1); hit, hold = (np.array([r[i] for r in rows], float) for i in (3, 4)); new = np.r_[True, np.diff(self.who) > 0]
        need = np.r_[0, pace[0]+pace[1]*np.linalg.norm(np.diff(v, axis=0), axis=1)]*(1-.45*hit); need = np.array([n if r[2] is None else r[2] for r, n in zip(rows, need)]); before = np.r_[0, np.minimum((w+hold)[:-1], w[1:]-1e-3)]
        self.begin = np.where(new, w-1, np.maximum(w-need, before)); self.span = np.maximum(w-self.begin, 1e-3); rise = np.r_[np.zeros((1, v.shape[1])), np.diff(v, axis=0)]/self.span[:, None]; rise[new] = 0
        through = np.r_[(self.begin[1:]-w[:-1] < 1e-6) & ~new[1:], False][:, None]; then = np.r_[rise[1:], np.zeros((1, v.shape[1]))]; same = (rise*then > 0) & through; self.speed = np.where(same, 2*rise*then/np.where(same, rise+then, 1), 0)

    def at(self, t):
        """For each moment the key it comes from, the key it goes to, how far it is, and how much of the speed at both."""
        ask = np.arange(self.people); i = np.searchsorted(self.when+1e5*self.who, (t[None]+1e5*ask[:, None]).ravel()).reshape(self.people, -1); i = np.minimum(i, np.searchsorted(self.who, ask, "right")[:, None]-1)
        u = np.clip((t-self.begin[i])/self.span[i], 0, 1); q = u*u*u; return i-1, i, q*(10-15*u+6*u*u), (u-q*(6-8*u+3*u*u))*self.span[i], q*(7*u-4-3*u*u)*self.span[i]

    def read(self, t):
        j, i, s, a, b = self.at(t); s, a, b = s[..., None], a[..., None], b[..., None]; return self.value[j]*(1-s)+self.value[i]*s+self.speed[j]*a+self.speed[i]*b


# ---- what is said becomes keys and contacts ------------------------------------------------------
def spot(here, to):
    """A place seen from (x, y, heading)."""
    a = np.radians(here[2]); c, s = np.cos(a), np.sin(a); return np.array([here[0]+c*to[0]-s*to[1], here[1]+s*to[0]+c*to[1], *to[2:]])


def owned(phrases):
    """Whose moment it is where phrases overlap: hands and eyes belong to the one named last, so one can wave while dancing, and the body to the one named first."""
    spans = []
    for p in phrases:
        span = {}; spans.append(span)
        for k in p["keys"]:
            t = p.get("start", 0.)+k["at"]*p.get("beat", 1.)
            for n in k: a, b = span.get(n, (t, t)); span[n] = min(a, t), max(b, t)

    def own(i, n, t):
        if n in ("at", "hold", "hit", "lead", "way", "seat", *FEET): return True
        last = n in (*HANDS, "look"); a, b = (.35, .40) if last else (0, 0); others = [(j, s) for j, s in enumerate(spans) if (j > i if last else j < i) and phrases[j]["keys"] is not phrases[i]["keys"]]
        return not any(q in s and s[q][0]-a < t < s[q][1]+b for _, s in others for q in ((n, *FEET) if n == "weight" else (n,)))
    return own


class Score:
    """The phrases of one person as keys in seconds, and where each foot and seat bears, from when to when. That list is the one truth: prints, sounds, water and grass read it too."""

    def __init__(self, body, phrases, seed):
        self.body, L = body, body.leg; rng = np.random.default_rng((seed, 7)); keys = []; phrases = [phrases] if isinstance(phrases, dict) else phrases; own = owned(phrases); much = np.exp(OWN*np.clip(rng.normal(), -1.6, 1.6))
        for i, p in enumerate(phrases):
            beat = p.get("beat", 1.); free = p.get("free", 1.); rng = np.random.default_rng((seed, 8, round(1000*(p.get("start", 0.)+900))))
            for k in p["keys"]:
                late, wide = np.clip(rng.normal(0, 1, 2), -2, 2)*free*OFTEN; keys.append(dict({n: v for n, v in k.items() if own(i, n, p.get("start", 0.)+k["at"]*beat)}, by=i, at=p.get("start", 0.)+k["at"]*beat+late*min(beat, .5)*(.4 if "low" in k else 1), wide=1+wide, much=much**free, hold=k.get("hold", 0)*beat, beat=beat, base=None if p.get("place") is None and p.get("facing") is None else tuple(float(q) for q in (*((0, 0) if p.get("place") is None else p["place"]), p.get("facing") or 0.))))
        keys.sort(key=lambda k: k["at"]); self.first, self.last = (keys[0]["at"], max(k["at"]+k["hold"] for k in keys)) if keys else (0., 0.)
        self.rows = rows = {n: [] for n in ("low", "hips", "chest", "head", "shoulders", "way", "look", "seat", "sit", "rest", "weight", *HANDS, *(h+q for h in HANDS for q in ("_on", "_palm", "_along", "_elbow", "_fingers")))}
        home = [np.array([s*body.wide, 0.]) for s in SIDES]; feet, weights, seats, way = ([], []), [], [], np.zeros(3); base = keys[0]["base"] or (0., 0., 0.) if keys else (0., 0., 0.); of_base = base; here = np.array(base, float); of_whom = {}; self.start = here; self.begin = [(*spot(here, q), here[2]+body.out*s, 0.) for q, s in zip(home, SIDES)]
        for k in keys:
            t, hit, hold, wide = k["at"], k.get("hit", 0.), k["hold"], k["wide"]; add = lambda n, v, need=None, sooner=0: rows[n].append((t-sooner, v, need, hit, hold))
            new = k["base"] and k["base"] != of_base
            if new: of_base = k["base"]; base, way = (*of_base[:2], of_base[2]+360*round((here[2]-of_base[2])/360)), np.zeros(3)
            if "way" in k: way = np.r_[np.array(k["way"]["to"], float)*L if "to" in k["way"] else way[:2], k["way"].get("turn", way[2])]
            here = np.r_[spot(base, way[:2]), base[2]+way[2]]; new = new or "way" in k
            if new: rows["way"].append((t+k.get("way", {}).get("late", 0)*k["beat"], here, None, 0, 0))
            for n, names in dict(hips=("turn", "side", "lean", "x", "y"), chest=("turn", "side", "lean"), head=("turn", "side", "nod")).items():
                if n in k: add(n, np.array([(k[n] or {}).get(q, 0.) for q in names])*wide*k["much"], None, .10*(k.get("lead") == n))
            if "low" in k: add("low", k["low"]*wide)
            if "shoulders" in k: add("shoulders", np.broadcast_to(k["shoulders"], 2)*wide)
            if "look" in k: d = k["look"] or {}; add("look", np.r_[spot(here, d["to"]), 1.] if "to" in d else np.array([d.get("turn", 0.), d.get("up", 0.), 0., 0.]))
            for h in HANDS:
                if h not in k: continue
                d = k[h]; add(h+"_on", float(d is not None), (d["time"]*k["beat"] if "time" in d else None) if d else .5, 0 if d else -.5)
                if d is None: continue
                of = d.get("of", "chest"); to = np.array(d["to"], float); add(h, np.r_[spot(here, to) if of == "world" else to*(1+(wide-1)*np.array([1, .5, .3])), FRAMES.index(of)], d["time"]*k["beat"] if "time" in d else None)
                fresh = of_whom.get(h) != k["by"]; of_whom[h] = k["by"]
                for q in ("palm", "along"):
                    if d.get(q): add(f"{h}_{q}", (*unit(np.array(d[q], float)), 1.))
                    elif fresh or q in d: add(f"{h}_{q}", np.zeros(4))
                if "elbow" in d or fresh: add(h+"_elbow", d.get("elbow", 0.))
                if "fingers" in d: add(h+"_fingers", np.broadcast_to(d["fingers"], 5))
            for i, f in enumerate(FEET):
                if f in k: d = k[f] or {}; feet[i].append(dict(t=t, stands=d.get("stands"), at=spot(here, home[i]+np.array(d.get("to", (0, 0)), float)*L*(1+.4*(wide-1))), turn=here[2]+d.get("turn", 0)+body.out*SIDES[i], up=d.get("up", 0.)*L, by=d.get("by"), tip=d.get("tip"), swing=d["swing"]*k["beat"] if "swing" in d else None, hit=hit))
            if "weight" in k: weights.append((t, float(k["weight"]), hit))
            if "seat" in k: seats.append((t, k["seat"] and np.r_[spot(here, np.array(k["seat"]["to"], float)*L), k["seat"]["up"]*L], k["seat"] and here[2]))
        for h in HANDS: rows[h+"_on"] = [q for q in rows[h+"_on"] if q[1] or not any(o[1] and -.5 < o[0]-q[0] < .3 for o in rows[h+"_on"])]      # who takes up the next thing at once does not let the arm fall first
        self.stand(feet, weights, seats)

    def stand(self, feet, weights, seats):
        """When each foot has to leave the ground to be where it is said to land, and when the weight therefore has to be gone from it."""
        L = self.body.leg; now = [dict(t=-900., at=np.array(b[:2]), turn=b[2], up=0.) for b in self.begin]; swings, lands = ([], []), ([-900.], [-900.]); self.feet, self.roll, self.bear, self.fold = (([], []) for _ in range(4)); contacts = []
        for i in (0, 1):
            while feet[i] and feet[i][0]["stands"]: k = feet[i].pop(0); now[i] = dict(k, t=-900., up=0.); self.begin[i] = (*k["at"], k["turn"], 0.)
        for i, k in sorted(((i, k) for i in (0, 1) for k in feet[i]), key=lambda q: q[1]["t"]):
            was, t, apart = now[i], k["t"], k["at"]-now[1-i]["at"]; k["at"] = now[1-i]["at"]+apart*min(1, SPLIT*L/max(np.linalg.norm(apart), 1e-9)); way = k["at"]-was["at"]; far = np.linalg.norm(way)/L; a = np.radians(k["turn"]); face = np.array([np.sin(a), -np.cos(a)]); ahead = float(way @ face)/L; behind = float((now[1-i]["at"]-was["at"]) @ face)/L; need = SWING["base"]+SWING["per"]*(far+abs(k["turn"]-was["turn"])/140)
            if not was["up"]:                                             # it stands, so it has to lift first, and the other one has to have landed
                free = max([was["t"]+.07]+[q+.05 for q in lands[1-i] if q < t-.02]); need = max(k["swing"] or min(need, SWING["most"]*(t-free)), .05); swings[i].append([t-need, t])
                self.fold[i].extend([(t-need+.03, FOLD*np.clip(1.5*behind, 0, 1), .16, 0, 0), (t-need+.24, 0., .2, 0, 0)]); self.roll[i].append((t-need, min(12+14*far+48*np.clip(behind, 0, 1), 58), .22, 0, 0)); self.bear[i].append((t-need, 1.15 if ahead > .1 or k["up"] else .7, np.clip(.8*(t-need-was["t"]), .22, .5), 0, 0))
            else: need = min(max(need, .22), t-was["t"]); swings[i][-1][1] = t
            self.feet[i].append((t, (*k["at"], k["turn"], k["up"]), need, 0, 0))
            if k["up"]: self.roll[i].append((t, 28. if k["tip"] is None else k["tip"], need, 0, 0))
            else:
                by = k["by"] or ("heel" if ahead > .22 else "ball" if ahead < -.08 or k["hit"] > .5 else "flat"); tip = dict(heel=-min(9+14*max(ahead, 0), 20), ball=16., flat=2., toe=26.)[by]; self.roll[i].append((t, tip if k["tip"] is None else k["tip"], min(need, .3), 0, 0)); self.bear[i].append((t, dict(heel=0., flat=.5, ball=1., toe=1.)[by], .1, 0, 0))
                if by != "toe": self.roll[i].append((t+.10, 0., .10, 0, 0)); self.bear[i].append((t+.6*TAKE, .5, .6*TAKE, 0, 0))
                lands[i].append(t); contacts.append(dict(part=FEET[i], begin=t, end=np.inf, place=(*k["at"], 0.), turn=k["turn"], by=by, far=far, hit=k["hit"], fall=0.))
            now[i] = k
        lifts = lambda i, t: min((a for a, _ in swings[i] if a > t-1e-6), default=np.inf); self.air = [(max(a, c), min(b, d)) for a, b in swings[0] for c, d in swings[1] if min(b, d)-max(a, c) > 1e-6]
        forced = [(t, float(i == 1), None, 0, 0) for i in (0, 1) for a, b in swings[i] for t in (a, b) if not any(c+1e-6 < t < d-1e-6 for c, d in swings[1-i]) and not any(abs(t-q) < 1e-6 for o in self.air for q in o)]
        kept = []
        for t, v, hit in weights:
            on = next(((i, b) for i in (0, 1) for a, b in swings[i] if a < t <= b+1e-6), None)
            if on is None: kept.append((t, v, None, hit, 0))
            elif abs(v-on[0]) > .1: b = on[1]; kept.append((b+min(TAKE*(1-.4*hit), .6*(lifts(1-on[0], b)-b)), v, None, hit, 0))      # it can only take the weight once it is down
        for c in contacts:
            i, t = FEET.index(c["part"]), c["begin"]; soon = min(lifts(0, t), lifts(1, t)); c["end"] = lifts(i, t); c["fall"] = next((G*(b-a)/2 for a, b in self.air if abs(b-t) < .03), 0.)
            if c["by"] != "toe" and soon-t > .6 and not any(t <= q[0] < min(soon, t+1.5) for q in kept): kept.append((t+TAKE, .5, None, 0, 0))
        self.rows["weight"] = forced+kept; contacts += [dict(part=FEET[i], begin=-np.inf, end=lifts(i, -1e9), place=(*b[:2], 0.), turn=b[2], by="flat", far=0., hit=0., fall=0.) for i, b in enumerate(self.begin)]
        for (t, s, turn), (_, before, _) in zip(seats, [(0, None, 0), *seats]):
            if s is not None and before is not None and np.allclose(s, before): continue      # it sits there already
            down = s is not None; self.rows["sit"].append((t+SEAT[2] if down else t-SEAT[2]+SEAT[0], float(down), SEAT[0], 0, 0))
            self.rows["rest"] += [(t, EDGE, .3, 0, 0), (t+SEAT[1], 1., SEAT[1], 0, 0)] if down else [(t+.02, EDGE, SEAT[1], 0, 0), (t+.35, 0., .33, 0, 0)]
            for q in self.bear: q += [(t-.30, .04, .35, 0, 0), (t+2*SEAT[1], .5, .3, 0, 0)] if down else [(t-.05, .04, .3, 0, 0), (t+.8, .5, .45, 0, 0)]      # over the heels, as close to the seat as feet can bear
            if s is not None: self.rows["seat"].append((t, s, None, 0, 0)); contacts.append(dict(part="seat", begin=t, end=np.inf, place=tuple(s), turn=turn, by="flat", far=.6, hit=0., fall=0.))
            elif seated := [c for c in contacts if c["part"] == "seat"]: seated[-1]["end"] = t
        for c in contacts: far, hit, fall = c.pop("far"), c.pop("hit"), c.pop("fall"); c["strength"] = float(np.clip(.15+.35*far+.45*hit+.3*fall, 0, 1)) if c["begin"] > -900 else 0.; c["give"] = 0. if fall or c["by"] == "toe" or c["part"] == "seat" or c["begin"] < -900 else L*(GIVE[0]+GIVE[1]*far+GIVE[2]*hit)
        self.contacts = sorted(contacts, key=lambda c: (c["begin"], c["part"]))


# ---- the law -------------------------------------------------------------------------------------
class Cast:
    """Many people at once. `at(t)` is what all of them do at a second, or at many. `loop` is the seconds after which it comes round."""

    def __init__(self, bodies, phrases, seeds=None, until=None, loop=None):
        seeds = range(len(bodies)) if seeds is None else seeds; self.loop = loop
        rounds = ROUND*np.sqrt(max(max(b.height for b in bodies)/1.7, 1)); self.rate = max(round(loop*RATE), 1)/loop if loop else RATE
        if loop: phrases = [[dict(p, start=p.get("start", 0.)+n*loop, free=0.) for n in range(-int(np.ceil(rounds/loop)), int(np.ceil(rounds/loop))+1) for p in ([ps] if isinstance(ps, dict) else ps)] for ps in phrases]
        self.scores = [Score(b, p, s) for b, p, s in zip(bodies, phrases, seeds)]; self.begin = -rounds if loop else min(min(s.first for s in self.scores), 0.)-rounds; end = loop+rounds if loop else max(max(s.last for s in self.scores), until or 0.)+rounds
        rate = self.rate; self.begin = np.floor(self.begin*rate)/rate; self.t = self.begin+np.arange(int(np.ceil((end-self.begin)*rate))+1)/rate; few = 12; self.told = {}
        for i in range(0, len(bodies), few):
            for k, v in Laid(self.scores[i:i+few], list(seeds)[i:i+few], self.t, loop).told.items(): self.told.setdefault(k, np.empty((len(bodies), *v.shape[1:]), "f4"))[i:i+few] = v
        self.contacts = [s.contacts for s in self.scores]

    def at(self, t):
        """Everything at second t, or at many: `place` (people, parts, 3), `frame` (people, parts, 3, 3) and the rest of what is told, `home` being where it stands and faces and `feet` where they point. Each frame is how the part is turned from standing straight with hanging arms."""
        t = np.asarray(t, float); t = t % self.loop if self.loop else t; x = np.clip((t-self.begin)*self.rate, 0, len(self.t)-1); i = np.minimum(x.astype(int), len(self.t)-2); f = x-i; out = {}
        for k, v in self.told.items(): a = np.reshape(f, (*f.shape, *(1,)*(v.ndim-2))); out[k] = v[:, i]*(1-a)+v[:, i+1]*a
        R = out["frame"]; z = unit(R[..., 2]); y = unit(R[..., 1]-dot(R[..., 1], z)*z); out["frame"] = np.stack((cross(y, z), y, z), -1); return out


class Move(Cast):
    """One person: a plain body, phrases (see phrases.py), and a seed, since nobody does a thing twice in the same way."""

    def __init__(self, body, phrases, seed=0, until=None, loop=None): super().__init__([body], [phrases], [seed], until, loop); self.contacts = self.contacts[0]

    def at(self, t): return {k: v[0] for k, v in super().at(t).items()}

    def soon(self, t, around=.35):
        """How far each hand has something to do, seen over the time before and after. So an arm leaves its swing before it sets out and takes it up again after."""
        x = np.linspace(-1, 1, 15); i = np.clip(np.round((t+x*around-self.begin)*self.rate).astype(int), 0, len(self.t)-1); u = np.clip(self.told["on"][0, i]/.35, 0, 1); w = 1+np.cos(np.pi*x); return (w[:, None]*u*u*(3-2*u)).sum(0)/w.sum()


class Laid:
    """Everything a few people do, worked out in one go."""

    def __init__(self, scores, seeds, t, loop=None):
        self.scores, self.t, self.n = scores, t, len(scores); names = [*SIZE, "leg", "reach", "height"]; self.b = {k: np.array([getattr(s.body, k) for s in scores])[:, None] for k in names}; self.m = {k: np.array([s.body.mass[k] for s in scores])[:, None, None] for k in MASS}; self.c = {k: np.array([s.body.middle[k] for s in scores])[:, None, None] for k in MIDDLE}
        idle = np.stack([wander(np.random.default_rng((s, 11)), t, 12, loop) for s in seeds]); breath = np.stack([np.sin(2*np.pi*((max(round(BREATH[0]*loop), 1)/loop if loop else BREATH[0])*t+np.random.default_rng((s, 12)).uniform())) for s in seeds]); self.idle, self.breath = idle, breath
        self.sole(); self.ground(); self.back(); self.gaze(); self.told_hands()
        x = self.over(np.ones_like(self.w), .57*self.b["height"]); q = self.rise[..., None]; hip = x*(1-q)+self.seat[..., :2]*q; self.bend = np.zeros((*self.w.shape, 2)); above = .06*self.b["height"]+0*self.w; busy = np.ones(self.n, bool)
        for n in range(9):                                            # a pose, where its weight lies, where the law wants it, and the hips go over by the difference
            z = self.height(hip, above); self.trunk(np.concatenate((hip, z[..., None]), -1)); self.legs(); self.arms(); mass = self.weight(); up = mass[..., 2]
            if n == 0: seat = self.share[..., 2:]; self.sits = np.where(seat > 0, mass[..., :2]-hip+(1/SITS-1)*(mass[..., :2]-self.under), 0); self.pushes()      # who sits upright has the weight before the hips, and there the seat bears it
            push = np.maximum(1+gaussian_filter1d(np.gradient(np.gradient(up, axis=1), axis=1)*RATE**2/G, 2, axis=1), 0)*(1-self.flying); x = self.over(push, up-self.high); miss = x-mass[..., :2]
            busy &= np.abs(miss).max((1, 2)) > .001
            if not busy.any() or n == 8: break
            hip = np.where(busy[:, None, None], self.held(hip+miss, busy), hip); above = np.where(busy[:, None], up-z, above)
        self.tell(mass, push)

    def track(self, name, first, pace=(.3, 0.)): return Track([s.rows[name] for s in self.scores], first, pace)

    def told_hands(self):
        """What is said of the hands, read once for all rounds."""
        t = self.t; self.said = []
        for h, s in zip(HANDS, SIDES): k = self.track(h, np.array([s*.3, -.4, -.7, 0.]), REACH); j, i, *much = k.at(t); swing = lambda q: lagged(self.track(h+q, np.zeros(4), (.3, 0)).read(t), HAND["quick"], .8, 1); self.said.append((k, j, i, *(q[..., None] for q in much), k.value[:, 3], self.track(h+"_on", 0., (.42, 0)).read(t), self.track(h+"_elbow", 0., (.35, 0)).read(t)[..., 0], swing("_along"), swing("_palm")))

    # 1. contacts ------------------------------------------------------------
    def sole(self):
        """The feet: where each stands or goes, how it is rolled, and whether it bears."""
        t, B = self.t, self.b; self.foot, self.turn, self.up, self.tip, self.along, self.down, self.trail, self.reach, self.fold = ([] for _ in range(9))
        for i in (0, 1):
            k = Track([s.feet[i] for s in self.scores], [np.array(s.begin[i]) for s in self.scores]); a, b, s, *_ = k.at(t); v = k.read(t); high = k.value[:, 3]; moving = (t > k.begin[b]) & (t < k.when[b]); down = np.where(moving | (t < k.begin[b]), high[a] == 0, high[b] == 0) & ~moving
            far = np.linalg.norm(k.value[b, :2]-k.value[a, :2], axis=-1); u = np.clip((t-k.begin[b])/k.span[b], 0, 1); arch = (high[a] == 0) & (high[b] == 0) & moving; hump = 64*(u*(1-u))**3*(LIFT[0]*B["leg"]+LIFT[1]*far)
            self.foot.append(v[..., :2]); self.turn.append(v[..., 2]); self.up.append(np.maximum(v[..., 3], 0)+arch*hump); self.down.append(down); self.trail.append(np.where(arch, np.clip(2-4*u, 0, 1), down)); self.reach.append(np.where(arch, np.clip(5*u-3.5, 0, 1), down))
            self.fold.append(Track([s.fold[i] for s in self.scores], 0.).read(t)[..., 0]); self.tip.append(Track([s.roll[i] for s in self.scores], 0., (.15, 0)).read(t)[..., 0]); self.along.append(Track([s.bear[i] for s in self.scores], .5, (.2, 0)).read(t)[..., 0])
        self.foot, self.turn, self.up, self.tip, self.along, self.down, self.trail, self.reach, self.fold = (np.stack(q, 2) for q in (self.foot, self.turn, self.up, self.tip, self.along, self.down, self.trail, self.reach, self.fold)); self.ahead = np.stack((np.sin(np.radians(self.turn)), -np.cos(np.radians(self.turn))), -1)
        self.flying = np.zeros(self.turn.shape[:2])
        for n, s in enumerate(self.scores):
            for a, b in s.air: self.flying[n, (t > a) & (t < b)] = 1

    def ankle(self, tip, up):
        """The ankle over a sole rolled by `tip`: about the ball where the heel is up, about the heel where the toes are, and with no corner between the two while it is in the air."""
        a = np.radians(tip); c, s = np.cos(a), np.sin(a); B = {k: self.b[k][..., None] for k in ("ball", "heel", "ankle")}; ball = .5+.5*np.tanh(tip/(.02+9*np.clip(up/(.04*self.b["leg"][..., None]), 0, 1))); arm = ball*B["ball"]-(1-ball)*B["heel"]; return B["ankle"]*s+arm*(1-c), arm*s+B["ankle"]*c      # forward, up

    # 2. and 4. where the ground pushes, and what that does to the weight ------
    def ground(self):
        """Who bears how much: one table for both feet and the seat, nothing for what is in the air."""
        t, B = self.t, self.b; self.w = np.clip(self.track("weight", .5, SHIFT).read(t)[..., 0], 0, 1); self.sit = np.clip(self.track("rest", 0., (.3, 0)).read(t)[..., 0], 0, 1)
        self.seat = self.track("seat", [np.r_[s.rows["seat"][0][1]] if s.rows["seat"] else np.zeros(3) for s in self.scores], (1., 0)).read(t); self.sits = np.zeros((*self.w.shape, 2))
        feet = np.stack((self.w, 1-self.w), -1); feet = np.where(feet*self.down > 1e-3, feet, 1e-3)*self.down; feet = feet/np.maximum(feet.sum(-1, keepdims=True), 1e-9); seat = SITS*self.sit[..., None]*(feet.sum(-1, keepdims=True) > 0); self.share = np.concatenate((feet*(1-seat), seat), -1)
        long = -B["heel"][..., None]+self.along*(B["heel"]+B["ball"])[..., None]; self.soles = self.foot+self.ahead*long[..., None]; self.pushes()

    def pushes(self):
        """Where the ground pushes, all of it as one: under the feet, on the seat, and a little to and fro."""
        s = self.share; self.under = (self.soles*np.stack((self.w, 1-self.w), -1)[..., None]).sum(2); feet = (self.soles*s[..., :2, None]).sum(2)+self.under*(1-s.sum(-1, keepdims=True)); lies = self.idle[..., :2]*SWAY*(self.b["height"][..., None]/1.7)
        self.p = feet+(self.seat[..., :2]+self.sits)*s[..., 2:]+lies; self.high = self.seat[..., 2]*s[..., 2]

    def over(self, push, high):
        """The weight from where the ground pushes: x'' = f g/h (x - p), solved for the whole move at once. So it leans before a step and drifts ahead of the last one. Beyond both ends it goes on coming to rest."""
        n, T = push.shape; k = push*G/np.maximum(high, .1*self.b["height"])/RATE**2; own = -(2+k); rhs = -k[..., None]*self.p; one = np.ones((n, T)); lo, up = one.copy(), one.copy(); still = k[:, [0, -1]]; still = 1+still/2-np.sqrt(still+still**2/4)
        own[:, [0, -1]] = 1; rhs[:, [0, -1]] = self.p[:, [0, -1]]*(1-still)[..., None]; up[:, 0], lo[:, -1] = -still[:, 0], -still[:, 1]; up[:, -1] = lo[:, 0] = 0; ab = np.stack((np.r_[0, up.ravel()[:-1]], own.ravel(), np.r_[lo.ravel()[1:], 0])); return solve_banded((1, 1), ab, rhs.reshape(-1, 2)).reshape(n, T, 2)

    # 5. the height ------------------------------------------------------------
    def height(self, hip, above):
        """The knee that carries sets it: a planned bend, and the give after a landing. In the air the weight is thrown, and the ground before and after is long enough to throw and to catch it."""
        t, B = self.t, self.b; L = B["leg"]; low = self.low*L+STAND*L; T = GIVE[3]
        for n, s in enumerate(self.scores):
            for c in s.contacts:
                if c["give"]: i, j = np.searchsorted(t, (c["begin"]-.02, c["begin"]+T)); u = np.clip((t[i:j]-c["begin"]+.02)/T, 0, 1); low[n, i:j] += c["give"]*28.9*u*u*(1-u)**3
        R = turned(self.hips[..., 0], self.hips[..., 1], self.hips[..., 2]); fore, up = self.ankle(self.tip, self.up); long = np.maximum(L-low, .3*L); tops = []; heel = np.hypot(B["ball"], B["ankle"]); root = lambda q: np.sqrt(np.maximum(q, (.1*L)**2))
        for i, s in enumerate(SIDES):
            joint = go(R, np.stack(np.broadcast_arrays(s*B["hips"]/2, 0., 0.), -1)); way = hip+joint[..., :2]-self.foot[:, :, i]; r2 = ((way-self.ahead[:, :, i]*fore[..., i, None])**2).sum(-1); ball = ((way-self.ahead[:, :, i]*B["ball"][..., None])**2).sum(-1)
            tops.append((up[..., i]+root(long**2-r2)-joint[..., 2], up[..., i]+.045*L*(1-(self.w if i == 0 else 1-self.w))*self.along[..., i]*self.trail[..., i]+root(((1-STRAIGHT[1]-.002)*L)**2-r2)-joint[..., 2]+self.up[..., i]+.12*L*(1-self.reach[..., i]),
                         np.where(self.down[..., i], root(((1-STRAIGHT[0])*L+heel)**2-ball)-joint[..., 2], np.inf)))
        z = tops[0][0]*self.w+tops[1][0]*(1-self.w); reach = np.min([np.where(self.reach[..., i] > 0, tops[i][1], np.inf) for i in (0, 1)], 0); reach = gaussian_filter1d(-maximum_filter1d(-np.minimum(reach, z.max(1, keepdims=True)), 31, axis=1), 6, axis=1)
        z = gaussian_filter1d(z, 5, axis=1); z = z-soft(z-reach, .003*L); q = self.rise; z = z*(1-q)+(self.seat[..., 2]+.045*B["height"])*q; z = np.minimum(z, np.minimum(tops[0][2], tops[1][2])); self.flying[:] = 0
        for n, s in enumerate(self.scores):
            c = z[n]+above[n]; lift = np.zeros(len(t)); air = [(a, b) for a, b in s.air if a > t[0] and b < t[-1]]; slope = gaussian_filter1d(np.gradient(c, t), 2)
            for k, (a, b) in enumerate(air):
                ca, cb = np.interp((a, b), t, c); T = b-a; u = (t > a) & (t < b); go_, come = (cb-ca)/T+G*T/2, G*T/2-(cb-ca)/T; lift[u] = (ca+go_*(t-a)-G/2*(t-a)**2-c)[u]; self.flying[n, u] = 1
                for v, x, gap in ((go_-np.interp(a, t, slope), a-t, a-air[k-1][1] if k else np.inf), (come+np.interp(b, t, slope), t-b, air[k+1][0]-b if k+1 < len(air) else np.inf)):
                    T = min(max(FALL[0]*v, FALL[1]), gap); u = x/T; on = (u >= 0) & (u < 1); u = u[on]; lift[on] -= v*T*u*(1-u)**3*(1+3*u)+G*T*T*.5*u*u*(1-u)**3
            z[n] += lift
        return z

    def held(self, hip, busy):
        """A seat holds the hips. The back then bends to bring the weight to where it has to be, and that is how one leans to get up."""
        q = self.rise[..., None]; to = hip*(1-q)+self.seat[..., :2]*q; a = np.radians(self.heading); ahead, left = np.stack((np.sin(a), -np.cos(a)), -1), np.stack((np.cos(a), np.sin(a)), -1); miss = hip-to; miss = np.concatenate((dot(miss, ahead), dot(miss, left)), -1); arm = .11*self.b["height"][..., None]
        want = self.bend+np.degrees(np.arctan(miss/arm)); bend = gaussian_filter1d(np.clip(want, (-10, -14), (BENT, 14)), 8, axis=1); self.bend = np.where(busy[:, None, None], bend, self.bend); return to

    # 6. and 7. the hips, and what they start -----------------------------------
    def back(self):
        t = self.t; self.low = self.track("low", 0., (.4, 0)).read(t)[..., 0]; way = Track([s.rows["way"] for s in self.scores], [s.start for s in self.scores], (.45, .005)); self.home = way.read(t); self.heading = self.home[..., 2]
        self.rise = gaussian_filter1d(Track([s.rows["sit"] for s in self.scores], 0.).read(t)[..., 0], 4, axis=1)
        own = self.track("hips", np.zeros(5), TRUNK).read(t); mid = np.radians(self.heading)[..., None]; between = self.foot[:, :, 0]-self.foot[:, :, 1]; ahead = (between*np.concatenate((np.sin(mid), -np.cos(mid)), -1)).sum(-1)/self.b["leg"]
        step = gaussian_filter1d(-STEP*ahead, 6, axis=1); drop = -DROP*(2*gaussian_filter1d(self.w, 9, axis=1)-1)*(1-self.sit); passed = np.stack((step, drop, np.zeros_like(step)), -1)
        self.hips = passed+own[..., :3]; self.hips[..., 0] += self.heading; self.slide = own[..., 3:5]*self.b["leg"][..., None]
        aim = self.track("chest", np.zeros(3), TRUNK).read(t)+self.idle[..., 2:5]*[.7, .4, .5]; aim[..., 2] += BOW*self.low-BREATH[1]*self.breath; take = np.stack((SPINE["turn"], SPINE["side"], SPINE["lean"]), -1); push = passed+own[..., :3]*[.6, 1, 1]; hz, calm = SPINE["hz"], SPINE["calm"]; aim = sooner(aim, 3*calm/np.pi/hz); self.up_back = []
        for k in range(3):
            push, aim = lagged(push, hz, calm), lagged(aim, hz, calm); q = push*take[k]+aim*SPINE["share"][k]; q[..., 0] += self.heading; self.up_back.append(q)
        slide = lagged(self.slide, hz, calm, 1)/((self.b["low_back"]+self.b["back"])[..., None]); self.shear = np.degrees(np.arctan(slide)); self.chest = self.up_back[2]
        self.shrug = lagged(self.track("shoulders", np.zeros(2), (.28, 0)).read(t), 4., .6, 1)+.05*self.breath[..., None]

    def gaze(self):
        """Eyes first, head after, chest last."""
        t = self.t; rows = [s.rows["look"] for s in self.scores]; eye = np.stack((self.p[..., 0], self.p[..., 1], np.broadcast_to(.93*self.b["height"], self.p.shape[:2])), -1); out = []
        for late, pace in ((0, EYES), (.16, HEAD), (.35, TRUNK)):
            k = Track([[(r[0]+late, *r[1:]) for r in q] for q in rows], np.zeros(4), pace); a, b, s, *_ = k.at(t); sides = []
            for i in (a, b): v = k.value[i][..., :3]-eye; far = np.stack((np.degrees(np.arctan2(v[..., 0], -v[..., 1]))-self.heading, np.degrees(np.arctan2(v[..., 2], np.hypot(v[..., 0], v[..., 1])))), -1); far[..., 0] = np.unwrap((far[..., 0]+180) % 360-180, period=360, axis=1); sides.append(np.where(k.value[i][..., 3:] == 1, far, k.value[i][..., :2]))
            out.append(sides[0]*(1-s[..., None])+sides[1]*s[..., None])
        eyes, head, chest = out; self.eyes = eyes; self.chest = self.chest.copy(); self.chest[..., 0] += .14*chest[..., 0]; self.up_back[1] = self.up_back[1].copy(); self.up_back[1][..., 0] += .08*chest[..., 0]
        own = self.track("head", np.zeros(3), HEAD).read(t)+self.idle[..., 5:8]*[1.4, .6, .8]; share = .82-.45*np.exp(-np.abs(head)/14); body = self.chest-np.stack((self.heading, 0*self.w, 0*self.w), -1); q = own+np.stack((share[..., 0]*head[..., 0], 0*self.w, -share[..., 1]*head[..., 1]), -1)
        most = np.array([78, 38, 52]); q = most*np.tanh(q/most); q[..., 0] += sooner(self.heading, .05); self.nods = lagged(q, **NECK, ahead=1)+lagged(body, **NECK)*[.15, .2, .2]

    def trunk(self, hip):
        """The back from the hips up. The hips go to one side by the back tipping to the other, so that the weight stays where it is."""
        B = self.b; self.place, self.frame = {}, {}; one = lambda k: B[k][..., None]*np.array([0, 0, 1.]); h = self.hips; bend, side = self.bend[..., 0], self.bend[..., 1]; self.place["pelvis"] = hip; self.frame["pelvis"] = turned(h[..., 0], h[..., 1]+.25*side, h[..., 2]+.25*bend); at = hip+go(self.frame["pelvis"], .35*one("low_back")); x, y = self.shear[..., 0], self.shear[..., 1]
        for k, name in enumerate(("low_back", "back", "chest")):
            q = self.chest if k == 2 else self.up_back[k]; R = turned(q[..., 0], q[..., 1]-(x if k < 2 else 0)+side*(.5, .85, 1.)[k], q[..., 2]+(y if k < 2 else 0)+bend*(.5, .85, 1.)[k]); self.place[name], self.frame[name] = at, R; at = at+go(R, one(name)*(.65 if k == 0 else 1))
        n = self.nods; mid = .5*(n+self.chest); self.place["neck"] = at; self.frame["neck"] = turned(mid[..., 0], mid[..., 1]+.6*side, mid[..., 2]+8+.6*bend); at = at+go(self.frame["neck"], one("neck")); self.place["head"] = at; self.frame["head"] = turned(n[..., 0], n[..., 1]+.25*side, n[..., 2]+.25*bend)

    def legs(self):
        """Each hip is joined to its foot. A foot that bears and is out of reach lifts its heel, before it has to."""
        B = self.b; L = B["leg"]; R = self.frame["pelvis"]
        for i, side in enumerate(FEET):
            hip = self.place["pelvis"]+go(R, np.stack(np.broadcast_arrays(SIDES[i]*B["hips"]/2, 0., 0.), -1)); tip = self.tip[..., i]; on = self.trail[..., i]; bears = gaussian_filter1d(on, 5, axis=1); full = (1-STRAIGHT[0]*bears-STRAIGHT[1]*(1-bears)-self.fold[..., i])*L; ahead = self.ahead[:, :, i]; sole = np.concatenate((self.foot[:, :, i], self.up[..., i, None]), -1)
            way = hip-sole; back, aside, tall = -(way[..., :2]*ahead).sum(-1)+B["ball"], way[..., 0]*ahead[..., 1]-way[..., 1]*ahead[..., 0], way[..., 2]; heel, own = np.hypot(B["ball"], B["ankle"]), np.arctan2(B["ankle"], B["ball"]); D = np.hypot(back, tall); toward = np.maximum(np.degrees(np.arctan2(tall, back)-own), 0)      # about the ball, on a circle: how far the heel has to come up for the leg to reach
            need = toward-np.degrees(np.arccos(np.clip((heel**2+D**2-np.maximum(full**2-aside**2, 0))/(2*heel*D), -1, 1))); need = np.where(on > 0, np.clip(need, 0, 70), 0)*np.clip(1+tip/4, 0, 1)
            need = gaussian_filter1d(maximum_filter1d(need*on, 17, axis=1), 5, axis=1); roll = np.where(tip > 0, (np.maximum(tip, 0)**4+need**4)**.25, tip+need); most = np.maximum(np.minimum(toward, 74), tip); roll = most-soft(most-roll, 1.5*np.clip(roll/20, .05, 1)); f, u = (q[..., 0] for q in self.ankle(roll[..., None], self.up[..., i, None])); ankle = sole+np.concatenate((ahead*f[..., None], u[..., None]), -1); away = np.linalg.norm(ankle-hip, axis=-1); knee_fwd = self.half(i)
            short = away-soft(away-full, .012*L*np.clip(self.up[..., i]/(.05*L), .02, 1)); ankle = hip+(ankle-hip)*(short/away)[..., None]
            way = ankle-hip; pole = cross(way, knee_fwd); knee, ankle = bent(hip, ankle, B["thigh"][..., None], B["shin"][..., None], pole); F = turned(self.turn[..., i], 0., roll); self.place |= {side+"_thigh": hip, side+"_shin": knee, side+"_foot": ankle}; self.frame |= {side+"_thigh": framed(knee-hip, -pole), side+"_shin": framed(ankle-knee, -pole), side+"_foot": F}
            toes = np.where(roll > 0, .5*np.minimum(1, self.up[..., i]/(.04*L)), 1)*roll; toes = gaussian_filter1d(toes, 2.5, axis=1); ball = np.stack(np.broadcast_arrays(0., -B["ball"], -B["ankle"]), -1); self.place[side+"_toes"] = ankle+go(F, ball); self.frame[side+"_toes"] = turned(self.turn[..., i], 0., toes)

    def half(self, i):
        """The hinge of a knee: between where the hips face and where the foot does."""
        a = np.radians(.5*(self.hips[..., 0]+self.turn[..., i])); return np.stack((np.cos(a), np.sin(a), 0*a), -1)

    # 7. and 8. the arms ----------------------------------------------------------
    def hang(self, i, root):
        """A loose arm: two pendulums, one below the other, on a shoulder that moves. So arms swing because the body does."""
        a = np.radians(self.chest[..., 0]); s = SIDES[i]; fast = gaussian_filter1d(np.gradient(np.gradient(root, axis=1), axis=1)*RATE**2, 3, axis=1); acc = np.stack((fast[..., 0]*np.cos(a)+fast[..., 1]*np.sin(a), fast[..., 0]*np.sin(a)-fast[..., 1]*np.cos(a)), -1); out = np.zeros((*a.shape, 2, 2)); lean = .5*np.stack((-self.chest[..., 1], self.chest[..., 2]), -1)
        rest = np.stack((np.stack((s*ARM["out"]+0*a, -ARM["back"]+0*a), -1), np.stack((s*(ARM["out"]-ARM["inward"])+0*a, ARM["bend"]-ARM["back"]+0*a), -1)), -2)+lean[..., None, :]; twist = -s*ARM["follow"]*40*np.tanh(lagged(self.chest[..., 0]-self.hips[..., 0], 1.6, .5, .9)/40); rest[..., 1] += twist[..., None]*[.8, 1.25]
        for n, q in enumerate(self.scores):
            b = q.body; m1, m2 = b.mass["arm"], b.mass["forearm"]+b.mass["hand"]; c1 = b.middle["arm"]*b.arm; c2 = (b.mass["forearm"]*b.middle["forearm"]*b.forearm+b.mass["hand"]*(b.forearm+.4*b.hand))/m2; far = m2*b.arm*c2; M = np.array([[m1*c1**2*1.25+m2*b.arm**2, far], [far, m2*c2**2*1.3]]); g1, g2 = (m1*c1+m2*b.arm)*G, m2*c2*G; ks, ke = ARM["shoulder"]*g1, ARM["elbow"]*g2
            w2, V = eigh(np.array([[g1+ks+ke, -ke], [-ke, g2+ke]]), M); drive = -ARM["drive"]*np.array([g1, g2])/G @ V
            for k in (0, 1): hz = np.sqrt(w2[k])/2/np.pi; out[n] += lagged(acc[n:n+1]*drive[k]/w2[k], hz, ARM["calm"])[0][:, None]*V[:, k][:, None]
        th = rest+np.degrees(out); up, lo = th[..., 0, :], th[..., 1, :]; up = np.stack((s*(3+soft(s*up[..., 0]-3-.4*np.abs(lean[..., 0]), 2.)), up[..., 1]), -1); lo = np.stack((lo[..., 0], up[..., 1]+5+soft(lo[..., 1]-up[..., 1]-5, 3.)), -1)
        ways = []
        for q in (up, lo): x, y = np.sin(np.radians(q[..., 0])), np.sin(np.radians(np.clip(q[..., 1], -80, 85))); v = np.stack((x*np.cos(a)+y*np.sin(a), x*np.sin(a)-y*np.cos(a), -np.sqrt(np.maximum(1-x*x-y*y, .01))), -1); ways.append(unit(v))
        return ways

    def arms(self):
        t, B = self.t, self.b; C = self.frame["chest"]; top = self.place["neck"]; la, lb, reach = (B[k][..., None] for k in ("arm", "forearm", "reach")); self.curl, self.palm, self.on = {}, {}, {}
        for i, h in enumerate(HANDS):
            s = SIDES[i]; side = FEET[i]; root = top+go(C, np.stack(np.broadcast_arrays(s*.012*B["height"], 0., -B["drop"]), -1)); out = go(C, np.stack(np.broadcast_arrays(s*(B["collar"]-.012*B["height"]), .004*B["height"], .0), -1)); base = root+out
            ways = self.hang(i, base); k, a, b, u, da, db, kind, on, swivel, long, flat = self.said[i]
            calm = gaussian_filter1d(self.place["pelvis"], 14, axis=1); spots = dict(chest=(base, C), middle=(base-C[..., 0]*dot(out, C[..., 0]), C), head=(self.place["head"]+go(self.frame["head"], B["head"][..., None]*[0, 0, .5]), self.frame["head"]), hips=(calm, turned(self.heading)), left_knee=(self.place["left_shin"], self.frame["pelvis"]), right_knee=(self.place["right_shin"], self.frame["pelvis"]), seat=(self.seat, turned(self.heading))); used = set(kind)
            ends = []
            for j in (a, b):
                v = k.value[j][..., :3]; at = v.copy()
                for n, f in enumerate(FRAMES):
                    if f != "world" and n in used: o, R = spots[f]; at = np.where((kind[j] == n)[..., None], o+go(R, v*reach), at)
                ends.append(at)
            loose = go(C, (k.speed[a]*da+k.speed[b]*db)[..., :3]*reach)*((kind[a] != 1) & (kind[b] != 1))[..., None]; aim = ends[0]*(1-u)+ends[1]*u+loose; aim = lagged(aim, HAND["hz"], HAND["calm"], 1)
            lift = np.zeros(aim.shape[:2]); fore = np.zeros_like(lift); shrug = self.shrug[..., i]
            for _ in range(2):
                q = lift+16*shrug; f = fore; turn = C @ turned(s*f, -s*q, 0.); joint = root+go(turn, np.stack(np.broadcast_arrays(s*(B["collar"]-.012*B["height"]), .004*B["height"], .0), -1))
                way = aim-joint; far = np.linalg.norm(way, axis=-1, keepdims=True); full = .992*reach; near = far-soft(far-full, .02*reach); near = .42*reach+soft(near-.42*reach, .03*reach); want = joint+way/far*near; l = go(np.swapaxes(C, -1, -2), way/far); o = s*l[..., :1]
                pole = np.stack((0*o[..., 0], -l[..., 2], l[..., 1]), -1)+np.array([s*.42, 0, 0])*(1-np.maximum(o, 0))+np.abs(o)**1.5*np.array([0, .35, -.95]); pole = go(C, pole)
                r = np.radians(swivel)[..., None]*s; w = way/far; pole = pole-dot(pole, w)*w; pole = unit(pole); pole = pole*np.cos(r)-cross(w, pole)*np.sin(r); elbow, wrist = bent(joint, want, la, lb, pole); held = unit(wrist-elbow); front = go(C, np.array([s*.55, -.82, .15])); up, low = (swung(a, b, on, front) for a, b in zip(ways, (unit(elbow-joint), held))); elbow = joint+up*la; wrist = elbow+low*lb
                d = go(np.swapaxes(C, -1, -2), unit(elbow-joint)); tall = np.degrees(np.arccos(np.clip(-d[..., 2], -1, 1))); lift = COLLAR[2]*np.tanh(COLLAR[0]*soft(tall-COLLAR[1], 8.)/COLLAR[2])*(.35+.65*np.sqrt(np.clip(1-np.minimum(d[..., 1], 0)**2, 0, 1))); fore = -14*np.clip(-d[..., 1], -.4, 1)
            pole = unit(pole); H = framed(held, pole); U = framed(up, pole*on+carried(C[..., 1], -C[..., 2], up)*(1-on)); W = framed(low, carried(U[..., 1], up, low)); self.place |= {side+"_collar": root, side+"_arm": joint, side+"_forearm": elbow, side+"_hand": wrist}; self.frame |= {side+"_collar": turn, side+"_arm": U, side+"_forearm": W}
            tail = lagged(low, HAND["hz"]*1.3, .5); aimed = go(C, long[..., :3]); d = unit(low+(tail-low)*HAND["flop"]); d = unit(d*(1-long[..., 3:]*on)+aimed*on); d = unit(d+low*np.maximum(0, .25-dot(d, low)))
            def palms(W, d): rest = W[..., 0]*-s*np.cos(.45)+W[..., 1]*np.sin(.45); n = unit(rest-dot(rest, d)*d); return n, s*cross(d, n)
            # What the palm has to turn is seen from where the hand is held, and stays so while it comes and goes.
            hand = unit(held*(1-long[..., 3:])+aimed*long[..., 3:]); hand = unit(hand+held*np.maximum(0, .25-dot(hand, held))); n, e = palms(H, hand); to = unit(go(C, flat[..., :3])+1e-9); clear = gaussian_filter1d(np.minimum(1, 1.8*(1-dot(to, hand)**2)**2), 5, axis=1); roll = np.arctan2(dot(to, e), dot(to, n)); roll = ((roll+MIDWAY+np.pi) % (2*np.pi)-MIDWAY-np.pi)*clear*flat[..., 3:]*on; clear = gaussian_filter1d(clear, 4, axis=1); roll = roll*clear+gaussian_filter1d(roll, 8, axis=1)*(1-clear); n, e = palms(W, d); n = n*np.cos(roll)+e*np.sin(roll); x = -s*n; z = -d; self.frame[side+"_hand"] = np.stack((x, cross(z, x), z), -1)
            self.curl[side] = lagged(self.track(h+"_fingers", np.full(5, .28), (.22, 0)).read(t)+self.idle[..., 8+i, None]*.03, 5., .7, 1); inner = go(np.swapaxes(W, -1, -2), n); self.palm[side] = np.degrees(np.arctan2(inner[..., 1], -s*inner[..., 0])); self.on[side] = on[..., 0]

    # 6. where the weight of all parts lies ------------------------------------------
    def weight(self):
        P, F, m, c, B = self.place, self.frame, self.m, self.c, self.b; add = lambda n, v: P[n]+go(F[n], v); one = lambda k, u: B[k][..., None]*np.array([0, 0, u])
        out = m["pelvis"]*add("pelvis", one("low_back", .1))+m["waist"]*add("back", one("back", .1))+m["chest"]*add("chest", one("chest", .55))+m["head"]*add("head", one("head", .45))
        for s in FEET:
            for part, end in (("arm", "_forearm"), ("forearm", "_hand"), ("thigh", "_shin"), ("shin", "_foot")): out = out+m[part]*(P[f"{s}_{part}"]*(1-c[part])+P[s+end]*c[part])
            out = out+m["hand"]*add(s+"_hand", one("hand", -.4))+m["foot"]*(P[s+"_foot"]*.5+P[s+"_toes"]*.5)
        return out/(sum(m.values())+sum(m[k] for k in ("arm", "forearm", "hand", "thigh", "shin", "foot")))

    # what comes out --------------------------------------------------------------------
    def tell(self, mass, push):
        """Where the ground pushes comes out of how the weight moves, and lies where the ones that bear are."""
        x = mass[..., :2]; acc = gaussian_filter1d(np.gradient(np.gradient(x, axis=1), axis=1), 3, axis=1)*RATE**2; p = np.where(push[..., None] > .2, x-acc*((mass[..., 2]-self.high)/np.maximum(push, .2)/G)[..., None], self.p); share = self.share
        R = np.swapaxes(self.frame["head"], -1, -2); a, b = np.radians(self.eyes[..., 0]+self.heading), np.radians(self.eyes[..., 1]); look = np.stack((np.sin(a)*np.cos(b), -np.cos(a)*np.cos(b), np.sin(b)), -1); q = go(R, look); eyes = np.degrees(np.stack((np.arctan2(q[..., 0], -q[..., 1]), np.arcsin(np.clip(q[..., 2], -1, 1))), -1)); eyes = 38*np.tanh(eyes/38)
        self.told = dict(place=np.stack([self.place[n] for n in PARTS], 2), frame=np.stack([self.frame[n] for n in PARTS], 2), weight=x, ground=p, push=push, share=share, eyes=eyes, look=look, fingers=np.stack([self.curl[s] for s in FEET], 2), twist=np.stack([self.palm[s] for s in FEET], 2), home=self.home, feet=self.turn, on=np.stack([self.on[s] for s in FEET], 2)); self.told = {k: v.astype("f4") for k, v in self.told.items()}
