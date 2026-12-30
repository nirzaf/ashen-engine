"""Phrases: what people do, as a few key moments each. weight.py makes a body of it.

A phrase is a dict: `keys`, the second it starts at, how many seconds a beat has, and where the body stands and faces as it begins
(`place` in metres, `facing` in degrees; without them it goes on where the one before got to). Where phrases overlap, hands and eyes do what the
last one says and the body what the first one says. Everything in a key may be left out, and what is not named stays as it was:

  at=1                                             the beat all of this arrives at
  weight=.9                                        0 all on the right foot, 1 all on the left
  left=dict(to=[.2, -.1], turn=10)                 the foot lands there, seen from where it stands in the body's path. `up` keeps it in the air at that moment (a kick), `by` is heel, flat, ball or toe, and a foot on its toe takes no weight. `tip` is the pitch of the sole in degrees, `swing` the beats it is in the air, stands=True where it has stood from the start. {} sets it down at home
  way=dict(to=[0, -1], turn=90, late=.4)           from here on places are seen from there. The body has come round `late` beats after
  low=.06                                          how far the knee that carries gives. .06 is a bend of 40 degrees
  hips=dict(turn, side, lean, x, y)                degrees, and how far they go out from under the chest
  chest=dict(turn, side, lean), head=dict(turn, side, nod), shoulders=1
  look=dict(to=[x, y, z]) or dict(turn=30, up=5)   eyes first, head after, chest last. {} is straight ahead
  right_hand=dict(to=[x, y, z], of="chest", palm=[0, -1, 0], along=[0, 0, 1], elbow=20, fingers=.3, time=.5)
                                                   the wrist seen from its shoulder; or of the "middle" between the shoulders, the "hips", the "head", a "left_knee", the "seat", or the "world" in metres. None lets go from there
  seat=dict(to=[0, .5], up=.54)                    it sits there from this moment, None gets up
  lead="hips", hit=.6, hold=1                      what goes ahead, how hard it lands, how many beats it stays

Places of the feet, of the seat and `low` are in leg lengths, hands in arm lengths, +X is the body's left, -Y ahead of it, Z up.
The numbers come from measured recordings of people (the laws and ranges, not the recordings); what is not measured says so."""
import numpy as np

HOME, HIGH, LOW = (.27, .03, .21), (.27, .09, .21), (.31, -.08, .09)      # where hands are most of the time in a dance: out, above and ahead of the hips, in leg lengths
ARM = 1.54                                         # arm lengths in a leg length


def swap(k):
    """The same moment on the other side."""
    names = {"left": "right", "right": "left", "left_hand": "right_hand", "right_hand": "left_hand", "left_knee": "right_knee", "right_knee": "left_knee"}
    def turned(v): return {q: names.get(w, w) if q == "of" else [-w[0], *w[1:]] if q in ("to", "palm", "along") and w is not None else -w if q in ("turn", "side", "x") else w for q, w in v.items()} if isinstance(v, dict) else v
    out = {names.get(q, q): turned(v) for q, v in k.items()}
    if "weight" in out: out["weight"] = 1-out["weight"]
    if np.ndim(out.get("shoulders", 0)): out["shoulders"] = out["shoulders"][::-1]
    return out


def mirror(keys): return [swap(k) for k in keys]
def later(keys, beats): return [dict(k, at=k["at"]+beats) for k in keys]


# ---- standing and going --------------------------------------------------------------------------
def stand(long=10, seed=0):
    """Weight goes over about every five seconds, never quite the same way, with the feet not quite beside each other."""
    rng = np.random.default_rng(seed); keys, t, side = [dict(at=0, weight=.5, left=dict(to=[rng.uniform(.03, .10), rng.uniform(-.08, .06)], turn=rng.uniform(0, 14), stands=True), right=dict(to=[-rng.uniform(.03, .10), 0], turn=-rng.uniform(0, 10), stands=True), hips=dict(y=-.02))], rng.uniform(.8, 2.5), rng.integers(2)
    while t < long: s = 2*side-1; keys.append(dict(at=t, weight=abs(1-side-rng.uniform(.10, .28)), hips=dict(turn=rng.uniform(-3, 3), side=rng.uniform(1, 3)*s, x=-.02*s, y=-.03), chest=dict(side=-rng.uniform(0, 2)*s, turn=rng.uniform(-3, 3)), low=rng.uniform(0, .004))); t += rng.uniform(3.8, 8); side = 1-side
    return keys


def shift(to=.92):
    """Onto the left leg and back. The free side sinks, the chest stays up."""
    return [dict(at=0, weight=.5, left=dict(to=[.06, 0], stands=True), right=dict(to=[-.06, 0], stands=True), hips=dict(y=-.02)), dict(at=.80, weight=to, low=0, hips=dict(x=.03, side=-2.5, y=-.03, turn=3), chest=dict(side=2, turn=-3), hold=1.2), dict(at=2.8, weight=.5, hips=dict(y=-.02), chest={})]


def aside(by=.5):
    """A step to the left, or to the right with less than nothing. The body tips over to where it goes, and back as it arrives."""
    keys = [dict(at=.20, look=dict(turn=25)), dict(at=.62, chest=dict(side=6, turn=5, lean=4), hips=dict(side=2)), dict(at=.95, left=dict(to=[abs(by), 0]), weight=.85, chest=dict(side=-4, lean=3), look={}), dict(at=1.75, way=dict(to=[abs(by), 0]), right={}, weight=.5, chest={}, hips={})]; return keys if by > 0 else mirror(keys)


def turn(by=90):
    """One foot opens a little before the head, the other comes after."""
    n = max(1, round(abs(by)/90)); keys = [dict(at=0, look=dict(turn=min(abs(by), 60)))]; each = abs(by)/n
    for i in range(n): keys += [dict(at=.55+.95*i, way=dict(turn=each*(i+1), late=.38), left=dict(to=[0, .03]), weight=.9, look=dict(turn=40) if i < n-1 else {}), dict(at=1.05+.95*i, right={}, weight=.5 if i == n-1 else .1)]
    return keys if by > 0 else mirror(keys)


def walk(steps=6, step=.80, narrow=.035):
    """A beat is a step. The first and the last are shorter. The walk law of branch `movement` puts its numbers here: length and time of a step for a speed, the share a foot is in the air, and how it rolls."""
    each = np.full(steps, float(step)); each[0] *= .75; each[-2:-1] *= .8 if steps > 2 else 1; each[-1] *= steps < 2; far = np.cumsum(each); keys = [dict(at=0, low=.004)]
    for i in range(steps): side = ("left", "right")[i % 2]; keys.append({"at": 1.2+i, "way": dict(to=[0, -far[i]]), side: dict(to=[narrow*(i % 2*2-1)*(i < steps-1), 0], swing=.76 if i else .95)})
    keys[-1]["weight"] = .5; return keys


# ---- hands ---------------------------------------------------------------------------------------
def wave(long=2., big=1.):
    """To somebody in the same room: the forearm sweeps a little, the hand and the roll do most. big=2 is the wave across a field, with the whole arm and the body in it."""
    often = 1.75/big**.5; n = max(3, round(long*often*2)); size = np.r_[.94, np.ones(n-2), .82]
    up = lambda s: dict(to=[-.36-.09*big-.14*big*s, -.40+.08*big, .22+.14*big-.05*abs(s)], palm=[.45*s, -1, .1], along=[-(.60-.08*big)*s, -.1, 1], elbow=-8-15*big, fingers=.08)
    keys = [dict(at=0, weight=.5), dict(at=.60, right_hand=dict(up(.2), time=.60), weight=.5-.07*big, look={}, chest=dict(turn=-2*big, side=big), shoulders=[0, .1*big])]
    return keys+[dict(at=.60+(i+.8)/often/2, right_hand=up(size[i]*(-1)**i), chest=dict(turn=-1.5*big*(-1)**i, side=big+.6*big*(-1)**i), hips=dict(x=.004*big*(-1)**i), head=dict(side=1.5+big*(-1)**i)) for i in range(n)]+[dict(at=.64+(n-.2)/often/2, right_hand=None, chest={}, hips={}, head={}, weight=.5, shoulders=0)]


def small_wave(long=1.1, often=4.):
    """The wrist hardly moves: forearm and hand turn."""
    n = max(3, round(long*often*2)); size = np.r_[.96, np.ones(n-2), .86]; up = lambda s: dict(to=[-.30-.02*s, -.50, .10], palm=[.75*s, -1, .1], along=[-.62*s, .12, 1], fingers=.1)
    return [dict(at=.56, right_hand=dict(up(0), time=.56), head=dict(nod=3, side=2)), *(dict(at=.56+(i+1)/often/2, right_hand=up(size[i]*(-1)**i)) for i in range(n)), dict(at=.60+n/often/2, right_hand=None, head={})]


def point(to=(-.25, -1, 0), hold=.55):
    d = np.array(to, float); d /= np.linalg.norm(d); side = float(np.degrees(np.arctan2(d[0], -d[1])))
    return [dict(at=.25, look=dict(turn=side, up=float(np.degrees(np.arcsin(d[2]))))), dict(at=.55, chest=dict(turn=.22*side+7, lean=2), lead="chest"), dict(at=.62, right_hand=dict(to=(d*1.04).tolist(), along=d.tolist(), palm=[.55, 0, -.8], fingers=[.45, 0, .75, .85, .9], time=.55), hit=.3, weight=.42, hold=hold), dict(at=.66+hold, right_hand=None), dict(at=1.15+hold, chest={}, weight=.5, look={})]


def beckon(times=3):
    out, near = dict(to=[-.10, -.80, -.36], palm=[.2, .2, 1], along=[0, -1, .1], fingers=.12), dict(to=[-.05, -.52, -.12], palm=[.1, .9, .3], along=[.05, -.25, 1], fingers=.5)
    return [dict(at=.55, right_hand=dict(out, time=.55), look={}, chest=dict(lean=2)), *(dict(at=.55+.55*i+q, right_hand=h, head=dict(nod=n)) for i in range(times) for q, h, n in ((.283, near, -3), (.55, out, 2))), dict(at=.6+.55*times, right_hand=None), dict(at=1.2+.55*times, chest={}, head={})]


def shrug(hold=.25):
    hand = dict(to=[-.52, -.42, -.52], palm=[-.1, -.35, 1], along=[-.75, -.65, .1], fingers=.12, time=.40); both = lambda h: dict(right_hand=h, left_hand=h and dict(h, to=[.52, -.40, -.50], palm=[.1, -.35, 1], along=[.75, -.65, .1]))
    return [dict(at=.50, **both(hand), shoulders=1, head=dict(side=6, nod=2), chest=dict(lean=-2), low=.004, hold=hold), dict(at=.56+hold, **both(None)), dict(at=1.02+hold, shoulders=0, head={}, chest={}, low=0)]


def clap(times=6):
    pair = lambda x: {h: dict(to=[k*x, -.58, -.22], of="middle", palm=[-k, 0, 0], along=[-.12*k, -.8, .55], fingers=.05) for h, k in (("left_hand", 1), ("right_hand", -1))}
    keys = [dict(at=.45, **pair(.25))]
    for i in range(times): keys += [dict(at=.61+.356*i, **pair(.022), hit=.5), dict(at=.61+.356*i+.196, **pair(.25 if i < times-1 else .19))]
    return keys+[dict(at=.55+.356*times, left_hand=None, right_hand=None)]


def cheer(long=2.4, each=.42):
    """Both fists up beside the head and the whole body bounces under them. The elbows stay out: on an arm that stands upright a sleeve slides down. Sensible, not measured."""
    n = max(2, round((long-1.07)/each/2)); up = lambda s, **how: {h: dict(to=[k*(.44+.04*s), -.16, .50+.12*s], palm=[-.2*k, -1, 0], along=[.25*k, 0, 1], fingers=.75, elbow=8, **how) for h, k in (("left_hand", 1), ("right_hand", -1))}
    return [dict(at=.62, **up(0, time=.62), look=dict(up=8), chest=dict(lean=-6), shoulders=.4)]+[k for i in range(n) for k in (dict(at=.62+each*(2*i+1), **up(-.8), low=.045), dict(at=.62+each*(2*i+2), **up(1), low=0, chest=dict(lean=-7, turn=5*(-1)**i)))]+[dict(at=.72+2*each*n, left_hand=None, right_hand=None, look={}, chest={}, low=0, shoulders=0)]


def talk(long=6., seed=0):
    """What hands do while somebody talks: a stroke on what matters, a moment's rest, the other hand or both. The head goes along. Sensible, not measured."""
    rng = np.random.default_rng((seed, 5)); keys, t = [], .3+rng.uniform(0, .4)
    while t < long-1.6:
        both, k = rng.random() < .35, rng.choice((-1, 1)); n = rng.integers(1, 4)
        for i in range(n):
            out, high, near = rng.uniform(.0, .30), rng.uniform(-.62, -.30), rng.uniform(.42, .66); hand = lambda s: dict(to=[s*out, -near, high], palm=[-.7*s, -.2, rng.uniform(.1, 1)], along=[-.25*s, -1, rng.uniform(.0, .5)], fingers=rng.uniform(.12, .35)); at = t+.55+.62*i
            keys.append(dict({h: hand(s) for h, s in (("left_hand", 1), ("right_hand", -1)) if both or s == k}, at=at, hit=.35, head=dict(nod=rng.uniform(2, 6), side=rng.uniform(-3, 3)), chest=dict(turn=4*k*(not both), lean=rng.uniform(0, 4)))); keys.append(dict(at=at+.3, head=dict(nod=-1)))
        t += .55+.62*n; keys.append(dict(at=t+.1, head={}, chest={}, **({"left_hand": None} if both or k > 0 else {}), **({"right_hand": None} if both or k < 0 else {}))); t += rng.uniform(.5, 1.5)
    return keys


def look(long=6., seed=0):
    """Eyes go somewhere, stay a while, and go on."""
    rng = np.random.default_rng((seed, 6)); keys, t, side = [], .3, rng.choice((-1, 1))
    while t < long-1: keys.append(dict(at=t, look=dict(turn=side*rng.uniform(18, 48), up=rng.uniform(-9, 8)))); t += rng.uniform(1.1, 2.4); side = -side if rng.random() < .75 else side
    return keys+[dict(at=max(long-.7, .5), look={})]


def nod(times=3): return [q for i in range(times) for q in (dict(at=i+.4, head=dict(nod=11 if i else 14)), dict(at=i+.9, head=dict(nod=-2)))]+[dict(at=times+.2, head={})]


def bow(hold=.4): return [dict(at=.15, look=dict(up=-25)), dict(at=1., chest=dict(lean=38), hips=dict(lean=22), head=dict(nod=10), hold=hold), dict(at=1.95+hold, chest={}, hips={}, head={}, look={})]


def hop(times=2):
    """Down, off, down again: two beats each."""
    return [q for i in range(times) for q in (dict(at=2*i+.35, chest=dict(lean=12)), dict(at=2*i+.95, left=dict(up=.10, tip=30, swing=.25), right=dict(up=.10, tip=30, swing=.25), chest=dict(lean=-3)), dict(at=2*i+1.4, left=dict(by="ball"), right=dict(by="ball"), hit=.4, chest=dict(lean=10)), dict(at=2*i+1.9, chest={}))]


def rest(long=10., seed=0):
    """Standing where one stands: the weight goes over now and then."""
    return [{n: v for n, v in k.items() if n not in ("left", "right")} for k in stand(long, seed)]


def reach(to=(-.15, -.96, .02), hold=.12):
    """For a thing at the height of the shoulder. The elbow comes after the hand, the trunk goes along."""
    d = np.array(to, float)
    return [dict(at=.35, look=dict(turn=float(np.degrees(np.arctan2(d[0], -d[1]))), up=-8)), dict(at=.95, right_hand=dict(to=d.tolist(), along=(d/np.linalg.norm(d)).tolist(), palm=[1, 0, 0], fingers=.35, time=.89), chest=dict(turn=11, lean=8), weight=.40, hold=hold), dict(at=1.15+hold, right_hand=dict(to=d.tolist(), along=(d/np.linalg.norm(d)).tolist(), palm=[1, 0, 0], fingers=.7)), dict(at=1.25+hold, right_hand=None), dict(at=1.9+hold, chest={}, look={}, weight=.5)]


def edge(time): return {h: dict(to=[k*.42, -.10, .02], of="seat", palm=[0, 0, -1], along=[.15*k, -1, -.1], elbow=-10, fingers=.2, time=time) for h, k in (("left_hand", 1), ("right_hand", -1))}


def sit(back=.36, up=.54):
    """The hips go back and down, the back folds by itself to keep the weight over the feet, and the hands find the edge before the hips do."""
    on = lambda k, s: dict(to=[s*.02, .20, .16], of=k, palm=[0, .2, -1], along=[0, -1, -.25], fingers=.3)
    return [dict(at=.88, **edge(.6)), dict(at=1.1, seat=dict(to=[0, back], up=up), look=dict(up=-6)), dict(at=2.1, left_hand=on("left_knee", 1), right_hand=on("right_knee", -1), look={})]


def rise(): return [dict(at=.42, seat=None, look={}, **edge(.42)), dict(at=.80, left_hand=None, right_hand=None)]


# ---- dances, eight counts each -------------------------------------------------------------------
def hands(at, left, right=None):
    """Where both hands get to in a dance, each as (out, above, ahead) of the hips."""
    return [{"at": at, "left_hand": left, "right_hand": right or left}]


def loose(arms, swing, big=1., counts=8):
    """The arms go from one place to the next in their own time, a little after the count and not together, and swing against each other all the while: ahead and back over two counts, up at both ends."""
    out, b = [], np.arange(0, counts, .5); at = [k["at"] for k in arms]
    for name, s, late in (("left_hand", 1, .18), ("right_hand", -1, .42)):
        way = np.array([np.interp(b, at, q, period=counts) for q in np.transpose([k[name] for k in arms])]).T; way = HOME+(way-HOME)*[1, big, big]; way[:, 2] -= s*.14*swing*big*np.cos(np.pi*b); way[:, 1] += .05*swing*big*np.cos(2*np.pi*b)
        out += [{"at": t+late, name: dict(to=[s*(w[0]-.19)*ARM, -w[2]*ARM, (w[1]-.47)*ARM], fingers=.35, time=.6)} for t, w in zip(b, way)]
    return out


def pulse(low, dip, lands, counts=8, nod=8., tip=5.):
    """The knees go down on every count and come up between. After a landing they are lowest a little later, where no foot lands they are the count. The head answers late, and tips over every other time."""
    return [q for i in range(counts) for late in [.15*(i+1 in lands)] for q in (dict(at=i+1+late, low=low+dip), dict(at=i+1.25, head=dict(nod=nod, side=tip*(-1)**i)), dict(at=i+1.62, low=low), dict(at=i+1.72, head=dict(nod=-.4*nod, side=.2*tip*(-1)**i)))]


def grown(keys, big):
    """The same with more of the body in it: the trunk, the way of the feet and the give of the knees."""
    def much(n, v):
        if n in ("hips", "chest", "head"): return {q: w*big for q, w in v.items()}
        if n in ("left", "right") and "to" in v: return dict(v, to=[w*big**.5 for w in v["to"]])
        return v
    return [{n: much(n, v) for n, v in k.items()} for k in keys]


def dance(half, other, arms, arms_other, low, dip, big, nod=8., tip=5., swing=1.): steps = half+later(other, 4); return grown(steps+pulse(low, dip*big**.5, {k["at"] for k in steps for f in ("left", "right") if f in k and not k[f].get("up")}, nod=nod, tip=tip), big)+loose(arms+later(arms_other, 4), swing, big)


def sway(big=1.):
    feet = dict(left=dict(to=[.07, 0], stands=True), right=dict(to=[-.07, 0], stands=True)); lean = lambda s: dict(weight=.5+.40*s, hips=dict(x=.07*s, turn=9*s, side=-2*s, y=-.02), chest=dict(side=6*s, turn=-3*s, lean=6), lead="hips"); even = dict(weight=.5, hips=dict(y=.01), chest=dict(lean=-6))
    half = [dict(lean(1), at=1), dict(even, at=2), dict(lean(-1), at=3), dict(even, at=4)]
    one = [*hands(1.1, (.32, .12, .28), (.24, -.12, .08)), *hands(3.1, (.27, -.10, .06), (.34, .14, .29))]; two = [*hands(1.1, (.24, .18, .26), (.38, -.04, .16)), *hands(3.1, (.40, -.08, .10), (.22, .20, .27))]
    return [dict(at=0, **feet)]+dance(half, half, one, two, .012, .032, big, 9, 4, 1.1)


def two_step(big=1.):
    half = [dict(at=1, left=dict(to=[.36, 0]), weight=.95, chest=dict(turn=12, side=7, lean=6), hips=dict(turn=8, side=3), lead="chest"), dict(at=2, right=dict(to=[.32, 0]), weight=.05, chest=dict(turn=-6, side=-7, lean=-2), hips=dict(turn=-5, side=-2)), dict(at=3, left=dict(to=[.70, 0]), weight=.95, chest=dict(turn=13, side=9, lean=7), hips=dict(turn=9, side=3), lead="chest"), dict(at=4, right=dict(to=[.60, -.06], by="toe"), weight=.96, chest=dict(turn=-14, side=-11, lean=-5), hips=dict(turn=-10, side=-3, x=.07), look=dict(turn=-10))]
    back = [dict(at=1, right=dict(to=[.34, 0]), weight=.05, chest=dict(turn=-12, side=-7, lean=6), hips=dict(turn=-8, side=-3), lead="chest"), dict(at=2, left=dict(to=[.38, 0]), weight=.95, chest=dict(turn=6, side=7, lean=-2), hips=dict(turn=5, side=2)), dict(at=3, right={}, weight=.05, chest=dict(turn=-13, side=-9, lean=7), hips=dict(turn=-9, side=-3), lead="chest"), dict(at=4, left=dict(to=[.10, -.06], by="toe"), weight=.04, chest=dict(turn=14, side=11, lean=-5), hips=dict(turn=10, side=3, x=-.07), look=dict(turn=10))]
    arms = [*hands(1, (.26, -.05, .06), (.24, .10, .30)), *hands(2.2, HOME, (.27, -.04, .12)), *hands(3, (.25, .02, .02), (.20, .22, .30)), *hands(4, (.34, .24, .26), (.52, -.06, .06))]; return dance(half, back, arms, mirror(arms), .025, .034, big, 9, 6, 1.4)


def salsa(big=1.):
    """Ahead on one, back home on three, behind on five. The hips go out over the foot that has the weight."""
    hip = lambda s: dict(x=.06*s, turn=-13*s, side=-2*s)
    half = [dict(at=1, left=dict(to=[.02, -.44]), weight=.97, hips=hip(1), chest=dict(turn=2, side=1, lean=11)), dict(at=2, right=dict(to=[0, .04], by="ball"), weight=.03, hips=hip(-1), chest=dict(turn=-2, side=-2, lean=-2)), dict(at=3, left={}, weight=.95, hips=hip(1), chest=dict(turn=1, side=2, lean=7)), dict(at=4, weight=.86, hips=hip(1.3), chest=dict(turn=-2, side=4, lean=1))]
    back = mirror([dict(half[0], left=dict(to=[.02, .42]), chest=dict(turn=-3, side=2, lean=3)), dict(half[1], right=dict(to=[0, -.04]), chest=dict(turn=3, side=-3, lean=8)), *half[2:]]); one = [*hands(1, (.27, .04, .08), (.24, .12, .27)), *hands(2.2, (.24, .14, .26), (.32, -.02, .06)), *hands(3.5, (.54, .16, .16), (.29, .10, .24))]; two = [*hands(1, (.24, .12, .27), (.27, .04, .08)), *hands(2.2, (.42, .48, .36), (.28, .06, .18)), *hands(3.7, HOME, (.26, .10, .24))]
    return dance(half, back, one, two, .022, .036, big, 5, 3, 1.6)


def charleston(big=1.):
    arm = lambda at, s, up=0.: hands(at, (.30, -.04+up*max(s, 0), .08+.40*s), (.30, -.04+up*max(-s, 0), .08-.40*s))
    half = [dict(at=1, left=dict(to=[-.02, -.24]), weight=.97, chest=dict(lean=18, turn=-12, side=6), hips=dict(turn=-8)), dict(at=2, right=dict(to=[.03, -.66], up=.24, tip=12), chest=dict(lean=4, turn=14, side=9), hips=dict(lean=-4, turn=9)), dict(at=3, right=dict(to=[.02, .20], by="ball"), weight=.03, chest=dict(lean=20, turn=8, side=-7), hips=dict(turn=7)), dict(at=4, left=dict(to=[-.03, .45], by="toe"), weight=.04, chest=dict(lean=28, turn=-14, side=-10), hips=dict(lean=8, turn=-10))]
    arms = [*arm(1.05, .60), *arm(2.05, -1.2, .24), *arm(3.05, -.2), *arm(4.05, 1.2, .27)]; return dance(half, half, arms, arms, .032, .040, big, 6, 9, .15)


def bounce(big=1.):
    lean = lambda s: dict(weight=.5+.28*s, hips=dict(x=-.01*s, turn=12*s, side=-1.5*s), chest=dict(turn=-3*s, side=10*s, lean=-4)); down = dict(weight=.5, hips=dict(lean=3), chest=dict(lean=10))
    half = [dict(down, at=1), dict(lean(1), at=2), dict(down, at=3), dict(lean(-1), at=4)]; arms = [*hands(1, (.26, .16, .26), None), *hands(2.2, (.40, -.04, .08), (.24, .32, .34)), *hands(3.1, (.27, .08, .24), None), *hands(4.3, (.24, .32, .34), (.40, -.04, .08))]
    return [dict(at=0, left=dict(to=[.12, 0], turn=5, stands=True), right=dict(to=[-.12, 0], turn=-5, stands=True))]+dance(half, half, arms, arms, .016, .054, big, 9, 7, 1.4)


def groove(big=1.):
    """Half of it facing a little one way, half the other, and on every fourth count the body stays out for a moment."""
    half = [dict(at=1, way=dict(turn=22), left=dict(to=[.34, -.24], turn=8), weight=.95, chest=dict(turn=12, side=7, lean=10), hips=dict(turn=10, side=3), lead="chest"), dict(at=2, right=dict(to=[.32, -.20]), weight=.05, chest=dict(turn=-8, side=-8, lean=-2), hips=dict(turn=-9, side=-3)), dict(at=3, left=dict(to=[.30, .14], turn=12), weight=.95, chest=dict(turn=-12, side=9, lean=11), hips=dict(turn=-6, side=3)), dict(at=4, right=dict(to=[.16, -.03], by="toe", turn=-8), weight=.95, chest=dict(turn=14, side=-12, lean=-6), hips=dict(turn=11, side=-4, x=.07), look=dict(turn=-15), hold=.4)]
    over = [dict(at=1, way=dict(turn=-22), right=dict(to=[-.12, -.24], turn=-8), weight=.05, chest=dict(turn=-12, side=-7, lean=10), hips=dict(turn=-10, side=-3), lead="chest", look={}), dict(at=2, left=dict(to=[-.03, -.20]), weight=.95, chest=dict(turn=8, side=8, lean=-2), hips=dict(turn=9, side=3)), dict(at=3, right=dict(to=[-.10, .10], turn=-12), weight=.05, chest=dict(turn=12, side=-9, lean=11), hips=dict(turn=6, side=-3)), dict(at=4, left=dict(to=[0, -.03], by="toe", turn=8), weight=.05, chest=dict(turn=-14, side=12, lean=-6), hips=dict(turn=-11, side=4, x=-.07), look=dict(turn=15), hold=.4)]
    one = [*hands(1, (.24, .16, .36), (.32, -.12, -.02)), *hands(2.3, (.38, .02, .20), HIGH), *hands(3.4, (.28, -.14, .02), (.20, .30, .32)), *hands(4.4, (.60, .14, .06), (.36, -.08, .10))]; two = [*hands(1.2, (.30, -.08, .02), (.24, .22, .36)), *hands(2.4, (.24, .48, .30), (.36, -.12, .04)), *hands(3.6, LOW, (.28, .06, .26)), *hands(4.4, (.34, -.10, .08), (.62, .22, .04))]
    return dance(half, over, one, two, .022, .040, big, 9, 7, 1.2)


# name: what makes it, seconds a beat has, beats it takes to come round, and how much of the measured spread between repeats it shows
ALL = dict(stand=(stand, 1, None, 0), shift=(shift, 1, None, .5), turn=(turn, 1, None, .4), aside=(aside, 1, None, .4), walk=(walk, .53, None, .15), wave=(wave, 1, None, .5), small_wave=(small_wave, 1, None, .25), point=(point, 1, None, .4), beckon=(beckon, 1, None, .4), shrug=(shrug, 1, None, .4), clap=(clap, 1, None, .25), reach=(reach, 1, None, .3), sit=(sit, 1, None, .3), rise=(rise, 1, None, .3),
           sway=(sway, 60/96, 8, 1), two_step=(two_step, 60/108, 8, 1), salsa=(salsa, 60/167, 8, .7), charleston=(charleston, 60/178, 8, .5), bounce=(bounce, 60/112, 8, 1), groove=(groove, 60/104, 8, 1))


def play(name, start=0., beat=None, times=1, side="right", place=None, facing=None, **how):
    """A phrase by name, as weight.Move takes it. `times` repeats it, `side` "left" does it the other way round, the rest goes to the phrase."""
    make, pace, long, free = ALL[name]; keys = make(**how); keys = keys if side == "right" else mirror(keys)
    long = long or max(k["at"]+k.get("hold", 0) for k in keys)+.1; return dict(name=name, keys=[k for i in range(times) for k in later(keys, i*long)], start=start, beat=beat or pace, free=free, place=place, facing=facing)
