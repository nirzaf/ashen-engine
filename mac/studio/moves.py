"""Moves for any figure with a skeleton. Each turns whatever limbs the figure has.

weight.py works out how a body moves that does something, and here a figure takes that pose with the limbs it has. steps.py puts
the feet of one that walks where they belong. Moves add up, so a figure can walk and wave."""
import os
from functools import partial
from itertools import count
import json
import sys
from threading import Lock
from types import SimpleNamespace
from weakref import WeakSet
import zlib

import numpy as np

from . import doing, photo_hands
from .doing import twist
from .machine import share
from .schema import MOVE, MOVES, validate
from .sculpt import rotate
from .steps import AMBLE, RUN, SKATE, TROT, UP, WALK, Leg, Path, between, ease, flat, spin

I = np.eye(3)
TIMES = {"skate": (4, 1.7, 0.)}      # what keeps time by itself: how many beats one round takes, how many seconds that is and when in it the first beat falls
LIMBS = {"wave": "arm", "small_wave": "arm", "cheer": "arm", "point": "arm", "beckon": "arm", "talk": "arm", "clap": "arms", "shrug": "arms", "look": "head", "nod": "head", "bow": "head", "sit": "two", "rise": "two", "dance": "legs", **dict.fromkeys(doing.DANCES, "two"), "sway": "", "hop": "", "idle": ""}      # what a word needs
FEET = {"sit", "rise", "hop", "dance", *doing.DANCES}
GENTLE = .4                 # how much of what a person's trunk does one does that has other legs than two. Sensible.
FINGERS = ("thumb", "index", "middle", "ring", "pinky")
SPEED, ARMS = (MOVE["anyOf"][1]["properties"][k] for k in ("speed", "arms"))
CLOSE = 1/23              # seconds between poses that are samples of one motion. Poses at 24 or 23.976 a second are, also where their times were rounded.
SWING = 1.                # how far into a round of skating a leg is furthest ahead, in radians


def steady():
    """Whether somebody asked for poses given close together to be passed through evenly. Only ASHEN_STEADY_BLEND=1 does."""
    return os.environ.get("ASHEN_STEADY_BLEND") == "1"


def part(R, w):
    """A share of a rotation."""
    v = np.array([R[2, 1]-R[1, 2], R[0, 2]-R[2, 0], R[1, 0]-R[0, 1]]); n = np.linalg.norm(v)
    return spin(v/n*np.degrees(np.arctan2(n, np.trace(R)-1))*w) if n > 1e-9 else I


def across(u, *ways):
    """The first of some ways that does not run along the direction u, as far as it goes square to it."""
    for v in ways:
        v = np.asarray(v, float); w = v-u*(u @ v)
        if np.linalg.norm(w) > 1e-6*np.linalg.norm(v): return w/np.linalg.norm(w)


def facing(a, b, c, d):
    """The turn that takes direction a to c and, as far as that allows, b to d. Where d runs along c, b just comes along."""
    a, c = np.asarray(a, float)/np.linalg.norm(a), np.asarray(c, float)/np.linalg.norm(c)
    def frame(u, *ways): v = across(u, *ways); return np.column_stack((u, v, np.cross(u, v)))
    return frame(c, d, spin(between(a, c)) @ b) @ frame(a, b).T


def rolling(before, item):
    """The rounds skated by any time. One skate goes over into the next the short way, so each keeps its own beat."""
    a, b = max(0, item.get("from", 0)), item.get("to", 1e9); fade = min(1.1, (b-a)/3)
    def own(x): beat = timed(item, x); return (x-a if beat is None else beat)/TIMES["skate"][1]
    if before is None: return own
    apart = own(a)-before(a); whole = np.round(apart)
    return lambda x: before(x)+(own(x)-whole-before(x))*float(ease(a, a+fade, x))


def opposed(skated, t):
    """How much the arms go against the legs at time t. The skate that began last says so, as far as it is there itself:
    the arms change while it glides in or out, and where it stands still between two skates nobody sees them change."""
    much = there = 0.
    for a, b, item in skated:
        fade = min(1.1, (b-a)/3); w = float((ease(a, a+fade, t) if a > -1e8 else 1)*(1-ease(b-fade, b, t)))      # as Path.lay has it
        much += (float(item.get("arms") == "against")-much)*w; there += (1-there)*w
    return much/there if there else 0.


def listed(do):
    """What a figure does as a list of moves, however it was said."""
    return [{"move": q} if isinstance(q, str) else dict(q) for q in ([do] if isinstance(do, (str, dict)) else do or ())]


def steered(do, pose):
    """What it does, and the degrees it is turned from the start. Poses that turn a figure while it walks turn the way it goes, so their headings become moves."""
    do = listed(do); own = sorted(pose, key=lambda q: q["at"]) if isinstance(pose, (list, tuple)) and any(q.get("move") in ("walk", "run") for q in do) else []
    if not any(q.get("heading") for q in own): return do, None
    own = own[max(sum(q["at"] <= 0 for q in own)-1, 0):]; way = [q.get("heading", 0) for q in own]
    return do+[{"move": "turn", "from": min(a["at"]+a.get("hold", 0), b["at"]-.001), "to": b["at"], "by": k-h} for a, b, h, k in zip(own, own[1:], way, way[1:]) if k != h], way[0]


def timed(item, t):
    """The second of its own a move is at, when it keeps time with music. None when it goes at its own pace."""
    name, bpm = item["move"], item.get("bpm")
    if bpm is None:
        if "beat" in item: raise ValueError(f"beat needs bpm, the beats a minute {name} keeps time with")
        return None
    if name not in ("dance", "skate", *doing.COUNTS): raise ValueError(f"{name} cannot keep time. bpm goes with "+", ".join(("dance", *doing.COUNTS, "skate")))
    if name not in TIMES: return t
    beats, long, first = TIMES[name]; return first+(t-item.get("beat", max(0, item.get("from", 0))))*bpm/60/beats*long


def add(turn, name, R): turn[name] = turn[name] @ R if name in turn else R


_movers, _asked, _one = WeakSet(), count(), Lock()


def heavy(made):
    """Bytes of one moment. Its arrays are so small that each takes more than its numbers do."""
    held = [*made[0].values(), made[1]]; held += [v.base for v in held if getattr(v, "base", None) is not None]
    return sum(map(sys.getsizeof, (made[0], *made[0], *held)))


class Mover:
    """Knows the limbs of a skeleton by what they are for, and moves them."""

    def __init__(self, figure):
        self.f = figure; words = ("leg", "arm", "wing", "head", "neck", "tail", "shoulder"); self.kinds = {l.name: l.kind or next((k for k in words if k in l.name), None) for l in figure.limbs}; find = lambda k: [n for n, q in self.kinds.items() if q == k]
        self.legs, self.arms, self.wings, self.tails, self.lids, self.eyes = (find(k) for k in ("leg", "arm", "wing", "tail", "lid", "eye")); self.head, self.neck = (next(iter(find(k)), None) for k in ("head", "neck")); self.trunk = next(l.name for l in figure.limbs if not l.on)
        body = self.limb(self.trunk).joints; long = np.ptp(body, 0); ahead = np.array([0, -1., 0]); self.middle = body.mean(0)
        if self.head and np.hypot(*long[:2]) > long[2]: line = (body[-1]-body[0])*[1, 1, 0]; line /= np.linalg.norm(line); ahead = line*(np.sign((self.limb(self.head).joints[-1]-self.middle) @ line) or 1); ahead = np.round(ahead) if np.abs(ahead).max() > .97 else ahead
        self.ahead, self.side = ahead, np.cross(ahead, UP); self.right = -self.side; self.stance = getattr(figure, "stance", None) or {}; self.palms = getattr(figure, "palms", {}); self.recalled = {}; self.fingers = {a: [n for n in find("finger") if self.limb(n).on == a] for a in self.arms}; self.paths = {}
        self.walkers = legs = [Leg(self.limb(n), ahead, self.side) for n in self.legs] if len(self.legs) > 1 else []; self.able = self.can()
        if not legs: return
        L = self.long = max(l.long for l in legs); two = len(legs) == 2; k = np.sqrt(L/.88); self.gait, self.fast = (WALK.at(1.18), RUN.at(3.1)) if two else (AMBLE, TROT); self.pace, self.dash, self.round, self.quick_round = np.array((1.18, 3.1, 1.09, .70) if two else (.72, 2.0, 1.25, .62))*k
        order = sorted(legs, key=lambda l: float(l.joints[0] @ ahead)); right = lambda l: float(l.joints[0] @ self.right); order = [l for k in range(0, len(legs), 2) for l in sorted(order[k:k+2], key=right)]; lags = ((0, .5, .75, .25), (0, .5, .5, 0)) if len(legs) == 4 else ([(i % 2)*.5+(i//2)*.17 for i in range(len(legs))],)*2; self.lag, self.fast_lag = ({l.name: p for l, p in zip(order, q)} for q in lags)
        self.straight = bool(self.stance.get("straight")); self.reaches = {l.name: max(.997*l.reach[0], min(.9998*l.reach[0], float(np.linalg.norm(l.rest-l.joints[0])))*self.straight) for l in legs}      # taken from pictures it stands as straight as it stood there
        self.homes, middle, feet = {}, np.mean([l.joints[0] for l in legs], 0), self.stance.get("feet", {})
        for l in legs:                                                   # where a foot stands, and where it treads in a walk
            off = feet.get(l.name, (0, 0, 0)); home = l.rest+(self.right*off[0]+ahead*off[1])*L; across = float((l.joints[0]-middle) @ self.right); tight = max(.062*L, 1.15*self.limb(l.name).radii[-1]); stride = middle+self.right*np.clip(across, -tight, tight) if two else l.rest*.4+l.joints[0]*.6; self.homes[l.name] = home[:2], stride[:2]

    def limb(self, name): return self.f.limbs[self.f.named[name]]

    def can(self):
        own = {"": True, "arm": self.arms, "arms": len(self.arms) > 1, "head": self.head, "legs": len(self.legs) > 1, "two": len(self.legs) == 2}; have = {"turn"} | {w for w, limb in LIMBS.items() if own[limb]}
        have |= ({"blink", "wink"} if self.lids else set()) | ({"glance"} if self.eyes else set()) | ({"flap", "fly"} if self.wings else set()) | ({"walk", "run"} if len(self.legs) > 1 else set()) | ({"skate"} if len(self.legs) == 2 else set())
        return [m for m in MOVES if m in have]

    # ---- the pieces a move is made of -----------------------------------------------------------
    def sided(self, name): return np.sign((self.limb(name).joints[-1]-self.middle) @ self.right) or 1

    def nods(self, turn, R):
        """Turn the head, the neck doing its share."""
        for n, share in ((self.neck, .4), (self.head, .6)) if self.neck and self.head else ((self.head, 1),):
            if n: add(turn, n, part(R, share))

    def spine(self, turn, R):
        """Turn the back above the hips."""
        n = len(self.limb(self.trunk).joints)-1
        for k in range(1, n): add(turn, f"{self.trunk}.{k}", part(R, 1/(n-1)))
        if n < 2: add(turn, self.trunk, part(R, .5))

    def curl(self, finger, much, spread=0.):
        """Close a finger, or open it with less than nothing."""
        l = self.limb(finger); palm = self.palms.get(l.on)
        if finger in self.stance.get("photo_hands", {}).get(l.on, ()):
            return photo_hands.turn(self, finger, much, spread)
        if palm is None or not much: return {}
        axis = np.cross(l.joints[-1]-l.joints[0], palm); axis /= max(np.linalg.norm(axis), 1e-9); return {finger+(f".{k}" if k else ""): spin(axis*much*(62, 78, 46)[min(k, 2)]*(.45 if "thumb" in finger else 1)) for k in range(len(l.joints)-1)}

    # ---- what each move does ----------------------------------------------------------------------
    def gazes(self, turn, side, up):
        """Turn the eyes to its left and up, in degrees. One that fills its face goes less far."""
        for e in self.eyes: k = self.limb(e).goes; add(turn, e, spin(UP*side*k) @ spin(self.side*up*k))

    def shuts(self, turn, lids, much):
        for e in lids: add(turn, e, spin(-self.side*self.limb(e).goes*much))

    def step(self, name, t, w=1., held=False, by=None):
        """What eyes and wings do at time t: turns, how the hips shift (right, ahead, up) in leg lengths, and how high it is off the ground. One that is `held` has a beginning and an end."""
        turn, shift, high = {}, np.zeros(3), 0.
        if name in ("blink", "wink"):                                    # shut for as long as it is asked for, or time and again
            u = (t+.4) % 1.8; w = w if held else w*float(ease(.5, .59, u)*(1-ease(.66, .84, u) if name == "blink" else 1-ease(.95, 1.15, u))); lids = self.lids if name == "blink" else sorted(self.lids, key=self.sided)[:1]; self.shuts(turn, lids, w)
            if name == "wink" and self.head: s = self.sided(lids[0]); self.nods(turn, spin(self.ahead*5*s*w))
        elif name == "glance":
            u = t/2.2 % 2; a = (by if by is not None else 24)*w*(1 if held else float(ease(.12, .17, u)*(1-ease(.62, .67, u))-ease(1.12, 1.17, u)*(1-ease(1.62, 1.67, u)))); self.gazes(turn, a, 0); self.nods(turn, spin(UP*.2*a)) if self.head else None
        elif name in ("flap", "fly"):
            for n in self.wings: up = self.ahead*self.sided(n)*w; turn.update({n+(f".{k}" if k else ""): spin(up*(26*np.sin(5.2*t)+6 if k == 0 else (20, 9)[min(k-1, 1)]*np.sin(5.2*t-.75))) for k in range(max(1, len(self.limb(n).joints)-1))})
            shift, high = np.array([0, 0, -.03*np.cos(5.2*t)*w]), (1.5+.12*np.sin(1.7*t))*w*(name == "fly")
        return turn, shift, high

    # ---- the body of weight.py on these limbs ------------------------------------------------------
    @property
    def built(self):
        """What weight.py has to know of this body: how long its limbs are, where its feet stand, and who it is."""
        if hasattr(self, "_built"): return self._built
        body = self.limb(self.trunk).joints; size = {}; two = len(self.walkers) == 2; self.middle_of = np.zeros(3); self.leg_low = 0.
        if two:
            legs = self.walkers; first = [float(np.linalg.norm(l.bones[0])) for l in legs]; hips = np.array([l.joints[0] for l in legs]); homes = np.array([self.homes[l.name][0] for l in legs]); self.middle_of[:2] = homes.mean(0); size = dict(hips=np.linalg.norm(hips[0]-hips[1]), wide=np.linalg.norm(homes[0]-homes[1])/2, out=np.mean([abs(self.stance.get("feet", {}).get(l.name, (0, 0, 0))[2]) for l in legs]))
            whole = np.mean([l.reach[0] if not l.stiff else first[0] for l in legs]); size |= dict(thigh=np.mean(first)*(.5 if legs[0].stiff else 1), ankle=np.mean([l.rest[2] for l in legs])); size["shin"] = whole-size["thigh"]; self.leg_low = size["ankle"]; foot = legs[0]; size |= dict(zip(("ball", "heel", "toe"), (max(float(abs((q-foot.rest) @ self.ahead)), .02*foot.long) for q in (foot.ball, foot.heel, foot.tip)))); low = hips.mean(0)[2]
        else: whole = self.long if self.walkers else self.f.height*.5; size = dict(thigh=.5*whole, shin=.5*whole, ankle=.001); low = body[0][2]
        self.leg = float(size["thigh"]+size["shin"]); height = self.f.height if two else whole/.491; top = self.limb(self.neck).joints[0][2] if self.neck else body[-1][2]
        if two: size |= doing.back(low, max(top, low+.12*height))
        if two and self.neck: size["neck"] = max(self.limb(self.neck).joints[-1][2]-top, .01*height)
        if two and self.arms:
            arm = self.limb(self.arms[0]).joints; seg = np.linalg.norm(np.diff(arm, axis=0), axis=1); size |= dict(arm=seg[0], forearm=seg[1]) if len(seg) > 1 else dict(arm=seg[0]/2, forearm=seg[0]/2); size |= dict(collar=max(np.mean([abs((self.limb(a).joints[0]-body[-1]) @ self.right) for a in self.arms]), .02*height), drop=top-arm[0][2])
        about = zlib.crc32(np.round([len(self.f.limbs), self.f.height, *(l.joints[-1].sum() for l in self.f.limbs)], 3).tobytes()); self._built = doing.measures(height, **size), about, np.column_stack((self.right, -self.ahead, UP)); return self._built

    def lasts(self, word):
        """Seconds after which a word done `around` and around comes back to where it began."""
        return word and float(doing.rounds(word, self.built[1])[0])

    def plays(self, asked, path, busy, end):
        """The phrases of what is asked for, and how far a dance has taken the figure from its path by the time it walks again. What needs the feet waits until they are home."""
        out, off, gone = [], np.zeros(2), []; seed = self.built[1]
        for item in asked:
            word, a, b = item["move"], item.get("from"), item.get("to"); b = None if b is not None and b >= end+2 else b; feet, place = word in FEET, None
            if a is not None and a > end+2: continue
            if feet and busy:
                for start, over in busy:
                    if start <= max(a or 0, 0) < over and (b or end) > over+1.: a = over
                    elif (a or 0) < start < (b or end+2): b = start
                x = max(a or 0, 0); true, = path.read(x, path.true); place = flat(off, -true)
            side = "left" if word != "clap" and len(self.arms) == 1 and self.sided(self.arms[0]) > 0 else "right"; p = doing.done(word, a, b, end, seed, item.get("bpm"), item.get("beat"), item.get("by"), side=side, place=None if place is None else [*(self.built[2].T[:2, :2] @ place)], facing=None if place is None else 0.); out.append(p)
            if feet and busy: off = off+flat(self.built[2][:2, :2] @ doing.left(p, self.leg)-place, true); gone.append(((x+(end if b is None else b))/2, off))
        return doing.written(out+[doing.done("idle", None, None, end, seed)]), gone

    def sole(self, do, t, heading, side, near=None):
        """Where the middle of the foot on a side is on the floor at time t, of several the one nearest to a spot."""
        turn, body, face = self.at(do, t, heading); R, T = self.f.turns(turn); F = rotate(0, 0, face).astype(float); out = []
        for leg in self.walkers:
            if self.sided(leg.name) != side: continue
            k = self.f.start[self.f.named[leg.name]]+min(leg.ankle, len(leg.joints)-2); out.append(F @ (R[k] @ (leg.rest*[1, 1, 0]+self.ahead*.38*leg.size)+T[k]+body)*[1, 1, 0])
        return out[0] if near is None else min(out, key=lambda q: np.linalg.norm(q-near))

    def landings(self, do, seconds, heading=None):
        """When a dance or a hop puts a foot down, on which side, how hard and where. Steps on the way are for `footfalls`."""
        if len(self.walkers) != 2: return []
        kept, self.paths = self.paths, {}; self.at(do, seconds, heading); path, = self.paths.values(); self.paths = kept; body, seed, _ = self.built; out = []
        for key, (said, gone) in path.__dict__.get("told", {}).items():
            busy = self.busy(path, [*path.walks, *path.slides])
            for c in doing.laid(body, said, seed, doing.until(seconds)).contacts:
                if c["part"] in doing.weight.FEET and 0 < c["begin"] < seconds and self.stepping(busy, c["begin"]) < .5: side = 1 if c["part"] == "left" else -1; out.append((float(c["begin"]), side, c["strength"]*min(1, max(.3, self.long/.88)), self.sole(do, c["begin"], heading, side)))
        return out

    def core(self, asked, path, busy, t):
        """The pose of weight.py at time t, seen from where the body stands and faces, in this figure's own directions."""
        body, seed, Q = self.built; end = doing.until(t); told = path.__dict__.setdefault("told", {}); key = repr((asked, busy, end)); around = next((q["move"] for q in asked if q.get("around")), None)
        if key not in told: told[key] = self.plays(asked, path, busy, end) if not around else (doing.written(doing.rounds(around, seed)[2]), [])
        said, gone = told[key]; laid = doing.laid(body, said, seed, 0. if around else end, self.lasts(around)); q = laid.at(t); q["soon"] = laid.soon(t); x, y, h = q["home"]; F = rotate(z=-h).astype(float); at = dict(zip(doing.weight.PARTS, (q["place"]-[x, y, 0]) @ F.T @ Q.T+self.middle_of)); return dict(q, at=at, turn=dict(zip(doing.weight.PARTS, Q @ F @ q["frame"] @ Q.T)), home=(Q[:2, :2] @ [x, y], h), gone=gone, out=[q["feet"][i]-h for i in (0, 1)])

    def takes(self, turn, q, walking):
        """The trunk, the neck and the head turn as those of q. While it walks the hips stay with the legs."""
        two, W = len(self.walkers) == 2, q["turn"]; trunk = self.limb(self.trunk).joints; n = max(1, len(trunk)-1); much = 1 if two else GENTLE; line = [part(W["pelvis"], (1-walking)*much), *(part(W[k], much) for k in ("low_back", "back", "chest"))]; before = I
        for k in range(n):
            x = 3*k/max(n-1, 1) if n > 1 else 1.5; i = min(int(x), 2); R = line[i] @ part(line[i].T @ line[i+1], x-i); add(turn, self.trunk+(f".{k}" if k else ""), before.T @ R); before = R
        if self.neck: R = part(W["neck"] @ spin(self.side*8), much); add(turn, self.neck, before.T @ R); before = R
        if self.head: add(turn, self.head, before.T @ part(W["head"], much))
        self.gazes(turn, *q["eyes"])
        for k in self.tails: add(turn, k+".*", spin(-UP*1.5*twist(W["pelvis"], UP)))

    def holds(self, turn, q, go, walking):
        """Each arm goes where the arm of q is, from its own shoulder to the same wrist. While it walks only a hand that has something to do leaves its swing."""
        R, T = self.f.turns({k: v for k, v in turn.items() if k.split(".")[0] not in self.legs}); done = {}
        for name in self.arms:
            i = self.f.named[name]; l = self.f.limbs[i]; j = l.joints; n = max(1, len(j)-1); s = self.sided(name); own = "left" if s > 0 else "right"; W, at = q["turn"], q["at"]; w = max(q["soon"][int(own == "right")], 1-walking); base = R[self.f.start[self.f.up[i]]+self.f.grown[i]]; new = {}
            if self.kinds.get(l.on) == "shoulder":
                b = self.f.limbs[self.f.named[l.on]]; under = R[self.f.start[self.f.up[self.f.named[l.on]]]+self.f.grown[self.f.named[l.on]]]; C = W[own+"_collar"] @ W["chest"].T @ under; new[l.on] = under.T @ C; base = C; place = R[self.f.start[self.f.named[l.on]]] @ b.joints[0]+T[self.f.start[self.f.named[l.on]]]; root = place+C @ (j[0]-b.joints[0])
            else: c = self.f.start[self.f.up[i]]+self.f.grown[i]; root = R[c] @ j[0]+T[c]
            root = root+go; joint, elbow, wrist = (at[own+k] for k in ("_arm", "_forearm", "_hand")); to = wrist-joint; bones = np.diff(j, axis=0); size = np.linalg.norm(bones, axis=1); turned = lambda R0, d, way: spin(between(R0 @ d, way)) @ R0; hung = lambda d: spin(between(-UP, d)).T
            far = root+to*size[:2].sum()/(np.linalg.norm(elbow-joint)+np.linalg.norm(wrist-elbow)); far = far+(wrist-far)*(1-walking)*(len(self.walkers) == 2)
            if n < 2: rows = [turned(W[own+"_arm"] @ hung(bones[0]), bones[0], far-root)]
            else:
                pole = (elbow-joint)-to*((elbow-joint) @ to)/max(to @ to, 1e-9); e, c = doing.weight.bent(root, far, size[0], size[1], pole); up, low = (turned(W[own+k] @ hung(b), b, d) for k, b, d in (("_arm", bones[0], e-root), ("_forearm", bones[1], c-e))); rows = [up, low]
                if n > 2:
                    palm = self.palms.get(name); hand = W[own+"_hand"] @ (facing(-UP, -s*self.right, bones[2], palm).T if palm is not None else hung(bones[2])); along = low @ bones[1]/size[1]; rows[1] = spin(along*.6*twist(hand @ low.T, along, s*float(q["twist"][int(own == "right")]))) @ low; rows += [hand]*(n-2)      # the forearm does most of the rolling
            for k, r in enumerate(rows): new[name+(f".{k}" if k else "")] = base.T @ r; base = r
            for k, v in new.items(): old = turn.get(k, I); done[k] = v if w > .9999 else old @ part(old.T @ v, w)
            for f in self.fingers.get(name, ()): much = q["fingers"][int(own == "right")]; much = next((much[m] for m, word in enumerate(FINGERS) if word in f), much[1:].mean()); done.update({k: turn.get(k, I) @ v for k, v in self.curl(f, float(much)-.28).items()})
        turn.update(done)

    def tread(self, turn, path, t):
        """What the rest of the body does while the feet walk."""
        go, quick = path.read(t, path.go, path.quick)
        if go < 1e-4: return np.zeros(3), I
        mix = lambda a, b: a*(1-quick)+b*quick; round_ = lambda n: path.read(t,path.rounds[n])[0]; two = len(self.walkers) == 2; beat = 2*np.pi*round_(next((l.name for l in self.walkers if self.sided(l.name) > 0), self.walkers[0].name))      # nought as that foot lands
        for q in self.tails: add(turn, q+".*", spin(UP*12*np.sin(beat)*go))
        if not two:
            self.nods(turn, spin(-self.side*4*np.cos(2*beat+.6)*go) @ spin(UP*2*np.sin(beat)*go)); return np.array([.01*np.sin(beat), 0, -.03+.012*np.cos(2*beat)])*go, spin(self.ahead*1.8*np.sin(beat)*go) @ spin(self.side*1.2*np.cos(2*beat)*go)
        shift = np.array([.022*np.sin(beat+.25)*(1-.6*quick), 0, 0]); hips = spin(-UP*mix(5, 8)*np.cos(beat)*go) @ spin(self.ahead*4*np.sin(beat+.35)*go) @ spin(-self.side*mix(1.5, 8)*go)
        self.spine(turn, spin(UP*mix(11, 17)*np.cos(beat)*go) @ spin(-self.ahead*3.6*np.sin(beat+.35)*go) @ spin(-self.side*mix(1.2, 5)*go)); self.nods(turn, spin(-UP*mix(5, 8)*np.cos(beat)*go) @ spin(self.side*mix(1.5, 9)*go))
        for arm in self.arms:                                            # an arm swings against the leg on its side
            leg = min(self.walkers, key=lambda l: abs((l.joints[0]-self.limb(arm).joints[0]) @ self.right)); b = np.cos(2*np.pi*(round_(leg.name)-.03)); add(turn, arm, spin(self.side*(3-17*b)*(1-quick)*go)); w = quick*go; hung = turn[arm]; turn[arm] = spin(self.side*(-25-22*b)*w) @ hung
            if len(self.limb(arm).joints) > 2:
                k = arm+".1"; add(turn, k, spin(self.side*(9-9*b)*(1-quick)*go))
                if w > 0: turn[k] = hung.T @ spin(UP*self.sided(arm)*-(14-14*b)*w) @ spin(self.side*(98-13*b)*w) @ hung @ turn[k]      # a runner's arm swings and folds as it hangs, however it was held in the pictures, so a hand goes back beside the hip and comes in a little before the chest
            for q in self.fingers.get(arm, ()) if w > 0 else ():
                if q in self.stance.get("photo_hands", {}).get(arm, ()): turn.update({k: turn.get(k, I) @ part(turn.get(k, I).T @ v, w) for k, v in self.curl(q, .5).items()})
                else: [add(turn, k, v) for k, v in self.curl(q, .5*w).items()]
        if quick*go > 1e-3:
            R, _ = self.f.turns({k: v for k, v in turn.items() if k.split(".")[0] not in self.legs})
            for arm in self.arms:                                        # a hand that runs has the thumb up and the palm to the body, and the forearm does most of the rolling
                j = self.limb(arm).joints; palm = self.palms.get(arm)
                if palm is None or len(j) < 4: continue
                k = self.f.start[self.f.named[arm]]+1; own = (j[2]-j[1])/np.linalg.norm(j[2]-j[1]); along = R[k] @ own; a, b = (q-along*(q @ along) for q in (R[k+1] @ palm, -self.sided(arm)*self.right-.2*UP))
                much = float(np.degrees(np.arctan2(np.cross(a, b) @ along, a @ b)))*quick*go; low = spin(own*.6*much); turn[arm+".1"] = turn.get(arm+".1", I) @ low; turn[arm+".2"] = low.T @ R[k].T @ spin(along*much) @ R[k+1]
        return shift*go, hips

    def roll(self, turn, u, go, lean, against=0.):
        """What the rest of the body does on skates: over the leg that carries it, low, and into the bend. `against` is
        how much each arm goes against the leg on its side rather than with it."""
        beat = 2*np.pi*u; a, b = np.sin(beat), np.cos(beat); shift = np.array([.075*a, .02, -.085-.025*np.cos(2*beat)])*go; hips = spin(-self.side*10*go) @ spin(-self.ahead*2.5*a*go) @ spin(UP*7*b*go); hips = spin(-self.ahead*lean*go) @ hips
        self.spine(turn, spin(-self.side*9*go) @ spin(-UP*12*b*go)); self.nods(turn, spin(self.side*15*go) @ spin(UP*4*b*go) @ spin(self.ahead*.6*lean*go))
        for arm in self.arms:
            s = self.sided(arm); swing = (b+(-np.cos(beat-SWING)-b)*against)*s; add(turn, arm, spin(self.side*(4+24*swing)*go) @ spin(self.ahead*13*s*go))
            if len(self.limb(arm).joints) > 2: add(turn, arm+".1", spin(self.side*(30+12*swing)*go))
        return shift, hips

    def awake(self, turn, t, much):
        """Small signs of life: the weight goes from foot to foot, the eyes glance and blink."""
        rng = lambda n, k: np.random.default_rng([n+1000, 7, k]).uniform(-1, 1, 2); n = int(np.floor(t/1.7)); k = float(ease(.42, .47, t/1.7-n)); g = (rng(n, 2)*(1-k)+rng(n+1, 2)*k)*[5., 2.2]*much
        self.gazes(turn, *g)
        n = int(np.floor(t/2.9)); shut = max(float(ease(0, .07, u)*(1-ease(.10, .24, u))) for u in (t-(k+.5+.38*rng(k, 3)[0])*2.9 for k in (n-1, n, n+1)))
        self.shuts(turn, self.lids, shut*min(1, much))
        a, b = np.sin(.53*t+.6), np.sin(.31*t+2.); return np.array([.010*a, .004*b, (-.0003 if self.stance.get("straight") else -.0015)*(1+a)])*much

    # ---- all of it together -------------------------------------------------------------------------
    def place(self, q): return np.asarray(q, float)*.01

    def hands(self, turn, go, put):
        """Bring each arm to where its hand was put: `at` is the root of the fingers in centimetres, as the figure stands
        on the floor. `fingers` and `palm` are ways the hand points and faces, `elbow` the way the elbow goes and `grip` closes it."""
        for name, q in put.items():
            if name not in self.arms: continue
            i = self.f.named[name]; l = self.f.limbs[i]; j = l.joints; n = len(j)-1; at = self.place(q["at"])+self.went if "at" in q else None
            if at is not None and n > 1:
                b = self.f.start[self.f.up[i]]+self.f.grown[i]; out = self.sided(name)*self.right; high = at-go-self.f.turns(turn)[0][b] @ j[0]; high = np.degrees(np.arccos(np.clip(-high[2]/max(np.linalg.norm(high), 1e-6), -1, 1)))
                if self.kinds.get(l.on) == "shoulder": turn[l.on] = spin(self.ahead*self.sided(name)*22*float(ease(60, 175, high))) @ turn.get(l.on, I)      # an arm that goes high takes its shoulder along
                R, T = self.f.turns(turn); S = R[b] @ j[0]+T[b]+go; u, f = j[1]-j[0], j[2]-j[1]; A, C = np.linalg.norm(u), np.linalg.norm(f); hinge = np.cross(u, f); hinge = hinge/np.linalg.norm(hinge) if np.linalg.norm(hinge) > .02*A*C else self.side; h = j[3]-j[2] if n > 2 else f
                pole = np.array(q["elbow"], float) if "elbow" in q else out*.35-self.ahead*.25-UP; way = np.array(q["fingers"], float) if "fingers" in q else None; palm = self.palms.get(name); H = None
                for _ in range(6):                                       # the hand hangs on the forearm unless it is told where to point
                    d = way/np.linalg.norm(way) if way is not None else (at-S)/max(np.linalg.norm(at-S), 1e-6) if H is None else fore/C
                    wrist = at-d*np.linalg.norm(h) if n > 2 else at; to = wrist-S; r = np.linalg.norm(to); to = to/max(r, 1e-6); r = np.clip(r, abs(A-C)*1.05+1e-3, (A+C)*.998); x = (A*A-C*C+r*r)/(2*r); side = across(to, pole, -UP, self.ahead)
                    elbow = to*x+side*np.sqrt(max(A*A-x*x, 0)); fore = to*r-elbow; H = True
                fold = np.cross(elbow, fore); fold = fold/np.linalg.norm(fold) if np.linalg.norm(fold) > 1e-3*A*C else np.cross(elbow, -side); T0, T1 = facing(u, hinge, elbow, fold), facing(f, hinge, fore, fold); turn[name] = R[b].T @ T0
                if n > 2:
                    flat_ = palm if palm is not None else hinge; T2 = facing(h, flat_, d, np.array(q["palm"], float)) if "palm" in q and abs(np.array(q["palm"], float) @ d) < .98*np.linalg.norm(q["palm"]) else spin(between(T1 @ h, d)) @ T1
                    along = fore/C; a, b_ = (v-along*(v @ along) for v in (T1 @ flat_, spin(between(d, along)) @ T2 @ flat_)); roll = np.degrees(np.arctan2(np.cross(a, b_) @ along, a @ b_)); T1 = spin(along*roll*.6) @ T1; turn[name+".2"] = T1.T @ T2      # the forearm does most of the rolling
                turn[name+".1"] = T0.T @ T1
            if "grip" in q:
                spread = q["grip"].get("spread", 0.) if isinstance(q["grip"], dict) else 0.
                for k in self.fingers.get(name, ()):
                    much = q["grip"]; much = much if not isinstance(much, dict) else next((v for w, v in much.items() if w in k), much.get("rest", 0))
                    for v in [v for v in turn if v.split(".")[0] == k]: turn.pop(v)
                    turn.update(self.curl(k, float(much), float(spread)))
        return turn

    def again(self, do, t, heading=None, life=0.):
        """What `at` gives where no joint is put in a place, kept for the moments looked back on. A pose that only turns
        joints, as a head that follows something, does not change how the figure got there. Whoever gets it changes nothing in it.
        All bodies share one room, and the walk that nobody asked for the longest makes way first."""
        key = json.dumps(do), heading, life
        with _one:
            if key in self.recalled:
                walk = self.recalled[key] = self.recalled.pop(key); walk.asked = next(_asked)
                if t in walk.known: return walk.known[t]
        made = self.at(do, t, heading, life)
        with _one:
            _movers.add(self); walk = self.recalled[key] = self.recalled.pop(key, None) or SimpleNamespace(size=0, known={}); walk.asked = next(_asked)
            if t not in walk.known: walk.known[t] = made; walk.size += heavy(made)
            while len(walk.known) > 240: walk.size -= heavy(walk.known.pop(next(iter(walk.known))))
            full = sum(w.size for m in _movers for w in m.recalled.values())
            while full > share(128 << 20):
                m = min((m for m in _movers if m.recalled), key=lambda m: next(iter(m.recalled.values())).asked); k = next(iter(m.recalled))
                if m.recalled[k] is walk: break
                full -= m.recalled.pop(k).size
        return made

    def at(self, do, t, heading=None, life=0., put=None):
        """Every joint's turn at time t, how far the body has gone and which way it faces. A move may name when it starts and
        ends. `heading` gives the degrees its scene has turned it at any time, so ground already walked stays where it was walked."""
        walks, faces, asked, slides, skated, told, turn, high, rolls, core, on = [], [], [], [], [], [], {}, 0., None, None, 1.
        for item in listed(do):
            name = item.get("move"); a, b = item.get("from", -1e9), item.get("to", 1e9)
            if name not in self.able: raise ValueError(f"This figure cannot {name!r}. It can "+", ".join(self.able))
            if b <= a: raise ValueError(f"{name} ends at {b} but starts at {a}. Put `to` after `from`")
            if "speed" in item and name != "skate": raise ValueError(f"speed goes with skate, not with {name}")
            if "arms" in item and name != "skate": raise ValueError(f"arms goes with skate, not with {name}")
            if "arms" in item: validate(item["arms"], ARMS, "arms")
            if "speed" in item: validate(item["speed"], SPEED, "speed")      # Python is held to what JSON is
            own = timed(item, t)
            if name == "turn": faces.append((a, b, item.get("by")))
            elif name in ("walk", "run"): walks.append((a, b, float(name == "run")))
            elif name == "skate": slides.append((a, b, float(item.get("speed", 2.4*self.pace/1.18)))); skated.append((a, b, item))
            elif name in LIMBS: told.append(item)
            else: asked.append((name, a, b, own, item.get("by")))
        skated.sort(key=lambda q: max(0, q[0]))                          # one goes over into the next, however they are listed
        for *_, item in skated: rolls = rolling(rolls, item)
        key = json.dumps([walks, faces, slides]), heading; path = self.paths.get(key) or self.paths.setdefault(key, Path(self, walks, faces, heading, slides)); face = float(path.face(t)); go = glide = 0.; skates = None
        if self.walkers: path.lay(t); go, glide = path.read(t, path.go, path.glide); go = max(go, glide)
        if told:
            busy = self.busy(path, [*walks, *slides]) if self.walkers else []; on = self.stepping(busy, t); core = self.core(told, path, busy, t)
        for k, v in self.stance.get("turns", {}).items(): turn[k] = v if np.ndim(v) == 2 else rotate(*v).astype(float)
        for arm, fingers in self.stance.get("photo_hands", {}).items():
            if arm in turn and "grip" not in (put or {}).get(arm, {}):
                for digit, curl in zip(fingers, photo_hands.RELAXED):
                    turn.update(self.curl(digit, curl))
        shift = np.asarray(self.stance.get("shift", (0, 0, 0)))*(1-go); hips = spin(self.ahead*self.stance.get("list", 0)*(1-go))
        if life:
            for k, m in self.f.alive(t, life).items() if not core else (): add(turn, k, m)
            sway = self.awake(turn, t, life); shift = shift+sway*(1-go)*(core is None)
        if self.walkers: move, h = self.tread(turn, path, t); shift, hips = shift+move, hips @ h
        if glide > 1e-4: skates = rolls(t), glide, float(path.read(t, path.lean)[0]); move, h = self.roll(turn, *skates, opposed(skated, t)); shift, hips = shift+move, hips @ h
        for name, a, b, own, by in asked:
            fade = min(.1 if name in ("blink", "wink", "glance") else .35, (b-a)/3); w = float(ease(a, a+fade, t)*(1-ease(b-fade, b, t)))
            if w == 0: continue
            q, move, up = self.step(name, t if a < -1e8 else np.clip(t, a, b)-a, w, a > -1e8 and b < 1e8, by); shift, high = shift+move, max(high, up)
            for k in [k for k in turn if k.split(".")[0] in (*self.eyes, *self.lids) and k in q]: turn[k] = part(turn[k], 1-w)      # a lid that is given something to do leaves what it was doing
            for k, m in q.items(): add(turn, k, m)
        put = put or {}; mine = put.get(self.trunk, {}); self.went = np.zeros(3); known = {self.trunk, *self.arms, *self.legs}
        knows = lambda n: ("move", "turn") if n == self.trunk else ("at", "fingers", "palm", "elbow", "grip") if n in self.arms else ("at", "toes", "sole", "knee", "bend"); odd = [f"{n} {k}" for n, q in put.items() if n in known for k in q if k not in knows(n)]
        if odd: n = odd[0].split()[0]; raise ValueError(f"{odd[0].split()[1]!r} means nothing for {n}. It takes {', '.join(knows(n))}")
        lost = next((f"{k} of {n}" for n, q in put.items() for k in ("fingers", "elbow", "toes", "sole", "knee") if k in q and not np.any(q[k])), None)
        if lost: raise ValueError(f"{lost} is a direction such as [0, -1, 0]. [0, 0, 0] points nowhere")
        if set(put)-known: raise ValueError(f"Only {', '.join(sorted(known))} can be put somewhere, not {', '.join(sorted(set(put)-known))}. Give other joints three turns in degrees")
        hips = hips @ rotate(*mine.get("turn", (0, 0, 0))).astype(float); turn[self.trunk] = hips @ turn.get(self.trunk, I); size = self.long if self.walkers else self.f.height*.5; body = (self.right*shift[0]+self.ahead*shift[1]+UP*(shift[2]+high))*size
        if core: self.takes(turn, core, on); body, high = self.rides(turn, core, body, high*size, on), high+max(0., min(core["at"][s+"_foot"][2] for s in ("left", "right"))-self.leg_low)/size
        if "move" in mine: body += self.place(mine["move"])
        if not self.walkers: self.holds(turn, core, body, 0.) if core else None; return turn, body, face
        self.stand(turn, path, t, body, high*size, go, put, skates, shift[2]*size, core, on); world, true = path.read(t, path.world, path.true); xy, h = core["home"] if core else (np.zeros(2), 0.); h = h*(1-on); near = next((q for x, q in reversed(core["gone"]) if x <= t), np.zeros(2)) if core else xy
        if core: self.holds(turn, core, body, on)
        turned, mid = true+np.radians(h), self.middle_of[:2] if core else xy; self.went[:2] = flat(world+near*on, -turned)+(1-on)*flat(xy, -np.radians(h))+flat(mid, -np.radians(h))-mid; body[:2] += self.went[:2]; return turn, body, face+h

    def busy(self, path, walks):
        """When the feet follow the path: from the start of each walk until both are home again."""
        path.lay(0.); out = []
        for a, b, *_ in sorted(walks):
            if b < 1e8: path.lay(b+2); k = np.searchsorted(path.x, b); idle = np.flatnonzero(np.diff(path.phase[k:]) < 1e-9); b = path.x[k+idle[0]] if len(idle) else b
            out.append((max(a, 0.) if a > -1e8 else -1e9, b))
        return out

    def stepping(self, busy, t): return max((float(ease(a-.3, a, t)*(1-ease(b, b+.3, t))) for a, b in busy), default=0.)

    def rides(self, turn, q, body, high, walking):
        """Where the hips go: with the legs of a path, or where weight.py has them."""
        trunk = self.limb(self.trunk).joints; R = turn[self.trunk]
        if len(self.walkers) == 2: mid = np.mean([l.joints[0] for l in self.walkers], 0); own = q["at"]["pelvis"]-(trunk[0]+R @ (mid-trunk[0]))
        else: feet = .5*(q["at"]["left_foot"]+q["at"]["right_foot"]); own = (q["at"]["pelvis"]-feet)*[GENTLE, GENTLE, 1]; own[2] = min(own[2]-self.leg, 0.)*GENTLE+max(0., feet[2]-self.leg_low)
        return body*walking+(own+UP*high)*(1-walking)

    def blend(self, one, two, u, gap=None):
        """Between two poses. The eyes and head go first, then the trunk, and an arm unrolls from its shoulder to its fingers. Feet
        that go somewhere else step there, one after the other, and the legs follow."""
        s = self.f; late = {"eye": 0, "head": 0, "neck": .03, "body": .06, "shoulder": .08, "arm": .10, "finger": .24}; ends = [(q, g, f, *s.turns(q)) for q, g, f in (one, two)]; turn = {}
        # Poses no more than a frame of film apart are samples of one motion: with ASHEN_STEADY_BLEND=1 go straight from one to
        # the next. Easing between them would stop every bone at every pose, a hundred times a second.
        calm = steady(); even = calm and gap is not None and gap < CLOSE
        def share(kind, more=0.): d = min(.26, late.get(kind, .1)+more); return float(u) if even else float(ease(d, d+.74, u))
        for k in {**one[0], **two[0]}:
            name, _, n = k.partition("."); A, B = one[0].get(k, I), two[0].get(k, I); A, B = (m if np.ndim(m) == 2 else rotate(*m).astype(float) for m in (A, B)); w = share(self.kinds.get(name, "body"), .07*int(n) if n.isdigit() and name in self.arms else 0); turn[k] = A @ part(A.T @ B, w)
        w = share("body"); body = np.asarray(one[1])+(np.asarray(two[1])-one[1])*w; face = one[2]+(two[2]-one[2])*w
        if not self.walkers: return turn, body, face
        R, T = s.turns({k: v for k, v in turn.items() if k.split(".")[0] not in self.legs}); feet = []
        for n, leg in enumerate(self.walkers):
            i = s.named[leg.name]; b = s.start[s.up[i]]+s.grown[i]; c = s.start[i]; m = max(1, len(leg.joints)-1); there = []
            for _, g, f, r, q in ends: r = (Z := spin(UP*(f-face))) @ r; q = (q+g) @ Z.T; g = 0; P = [r[c+min(k, m-1)] @ leg.joints[k]+q[c+min(k, m-1)]+g for k in range(leg.ankle+1)]; d = P[-1]-P[0]; d = d/np.linalg.norm(d); out = P[1]-P[0]; knee = r[c] @ self.ahead*.15*self.long+(out-d*(out @ d)); there.append((P[0], P[-1], knee, r[c:c+m]))
            far = np.linalg.norm(there[1][1]-there[0][1]); turned = np.degrees(np.arccos(np.clip((np.trace(there[0][3][-1].T @ there[1][3][-1])-1)/2, -1, 1))); v = float(u) if even else float(ease(.04+.30*(n % 2), .66+.30*(n % 2), u)); step = min(.16*self.long, .30*far+.0012*self.long*turned)*np.sin(np.pi*v) if not even and (far > .02*self.long or turned > 8) else 0.
            feet.append((leg, R[b], R[b] @ leg.joints[0]+T[b], there[0][1]+(there[1][1]-there[0][1])*v+UP*step, v, there))
        room = [q[2]+np.sqrt(max(self.reaches[leg.name]**2-np.sum((hip+body-q)[:2]**2), (.3*leg.reach[0])**2))-hip[2] for leg, _, hip, q, *_ in feet]; k = .004*self.long; slack = .5*(1-np.cos(2*np.pi*u)); body = body.copy(); low = body[2]-k*np.logaddexp(0, min(500., (body[2]-min(room))/k))
        if calm:
            # Each of the two poses already stands as low as its own legs need. Come down only for what lies between them, so
            # that nothing comes and goes at every pose: poses a few milliseconds apart would shake the body otherwise.
            over = lambda hip, ankle, leg: hip[2]-ankle[2]-np.sqrt(max(self.reaches[leg.name]**2-np.sum((hip-ankle)[:2]**2), (.3*leg.reach[0])**2))
            give = lambda x: -k*np.logaddexp(0, min(500., x/k))
            ends_over = [max(over(there[e][0], there[e][1], leg) for leg, *_, there in feet) for e in (0, 1)]
            x = body[2]-min(room); part_ = lambda q: q[0]+(q[1]-q[0])*w
            # Never higher above what the legs reach than the poses themselves are.
            body[2] += min(give(x)-part_([give(q) for q in ends_over]), max(0., part_(ends_over))-x, 0.)
        else: body[2] += (low-body[2])*min(1, 6*slack)
        for leg, before, hip, q, v, there in feet:
            ways = [facing(-UP, self.ahead, a-h, knee) for h, a, knee, _ in there]; way = ways[0] @ part(ways[0].T @ ways[1], v); way = spin(between(way @ -UP, q-hip-body)) @ way; rows = leg.bend(hip+body, q, way); held = [leg.bend(h, a, w) for (h, a, *_), w in zip(there, ways)]
            for k, r in enumerate(rows): own = [held[e][k].T @ there[e][3][k] for e in (0, 1)]; rows[k] = r @ own[0] @ part(own[0].T @ own[1], v)
            rows += [there[0][3][k] @ part(there[0][3][k].T @ there[1][3][k], v) for k in range(len(rows), len(there[0][3]))]
            for k, r in enumerate(rows): turn[leg.name+(f".{k}" if k else "")] = before.T @ r; before = r
        return turn, body, face

    def stand(self, turn, path, t, body, high, go, put={}, skates=None, down=0., core=None, walking=1.):
        """Join the hips to the feet. They ride on the leg that carries, `down` as far as the moves say. The body comes down as far as the longer leg needs."""
        s = self.f; R, T = s.turns({k: v for k, v in turn.items() if k.split(".")[0] not in self.legs}); at, way = path.read(t, path.at, path.way); feet, rounds = [], {}
        for leg in self.walkers:
            i = s.named[leg.name]; b = s.start[s.up[i]]+s.grown[i]; q, h, foot, toes = path.foot(leg, t, rounds); q = np.array([*flat(q[:2]-at, -way), q[2]+high*.95]); yaw = np.degrees(h-way)
            if skates:                                                   # on wheels a foot goes along with the body
                round_, w, lean = skates; u = round_+(.5 if self.sided(leg.name) < 0 else 0); out, on, up, splay, tip = (f(u) for f in SKATE); z = self.sided(leg.name); tight = 1-abs(lean)/36; home = self.homes[leg.name][1]+self.right[:2]*(out*z*tight-np.tan(np.radians(lean))*.75)*self.long+self.ahead[:2]*on*tight*self.long
                q = q+(np.array([*home, leg.rest[2]+up*self.long+high*.95])-q)*w; yaw = yaw*(1-w)-splay*z*w; foot = foot @ part(foot.T @ spin(self.side*tip), w); toes = toes @ part(toes.T @ foot, w)
            if core and len(self.walkers) == 2 and walking < 1:
                side = "left" if self.sided(leg.name) > 0 else "right"; h = core["out"][int(side == "right")]; there = core["at"][side+"_foot"]; level = spin(-UP*h); q, yaw = q*walking+there*(1-walking), yaw*walking+h*(1-walking); foot, toes = (a @ part(a.T @ level @ core["turn"][side+k], 1-walking) for a, k in ((foot, "_foot"), (toes, "_toes")))
            own = put.get(leg.name)
            if own:                                                      # a foot that was put somewhere: `at` is under its ankle, `toes` and `sole` are ways it points and faces
                foot = facing(self.ahead, -UP, own.get("toes", self.ahead), own.get("sole", (0, 0, -1))); q = (self.place(own["at"]) if "at" in own else np.array([*q[:2], 0.]))+foot @ (UP*leg.rest[2]); feet.append((leg, R[b], R[b] @ leg.joints[0]+T[b], q, own, foot, foot @ spin(self.side*-own.get("bend", 0)))); continue
            if high and leg.size: foot = foot @ spin(-self.side*min(38, high/self.long*170))
            feet.append((leg, R[b], R[b] @ leg.joints[0]+T[b], q, yaw, foot, toes))
        room = lambda: [q[2]+np.sqrt(max(self.reaches[leg.name]**2-np.sum((hip+body-q)[:2]**2), (.3*leg.reach[0])**2))-hip[2] for leg, _, hip, q, *_ in feet]
        if all(leg.stiff for leg in self.walkers): body[2] = max(room())
        else:
            w, quick = path.read(t, path.go, path.quick); w = w*walking; gait = self.gait.to(self.fast, quick)
            if w and gait.knee:
                now = [(gait.at_phase(*rounds[leg.name]), q[2]-hip[2], np.linalg.norm((hip+body-q)[:2]), min(self.reaches[leg.name], np.linalg.norm(leg.rest-leg.joints[0])), leg.rest[2]-leg.joints[0][2]) for leg, _, hip, q, *_ in feet]; every = self.round+(self.quick_round-self.round)*quick
                ride, roll, rise = gait.ride(*np.array(now).T, (self.pace*(1-quick)+self.dash*quick)*every, every); body[2] += w*(ride+down+high-body[2])
                for i, (more, up) in enumerate(zip(w*roll, w*rise)):         # a foot that was put somewhere stays there
                    leg, before, hip, q, yaw, foot, toes = feet[i]
                    if not isinstance(yaw, dict): back = leg.rest-leg.ball; heel = foot @ spin(-self.side*min(15., np.degrees(more/max(abs((foot @ back) @ self.ahead), .05*self.long)))) if leg.size > .03*leg.long else foot; feet[i] = leg, before, hip, q+spin(UP*yaw) @ (heel-foot) @ back+UP*up, yaw, heel, toes
            k = (.004 if not self.straight else .0002+.0038*min(1., go))*self.long; body[2] -= k*np.logaddexp(0, min(500., (body[2]-min(room()))/k))
        for leg, before, hip, q, yaw, foot, toes in feet:
            if isinstance(yaw, dict): down = q-hip-body; tip, top = foot @ self.ahead, foot @ UP; knee = np.array(yaw["knee"], float) if "knee" in yaw else tip*np.hypot(*tip[:2])-top*tip[2]; own = facing(-UP, self.ahead, down, knee); rows = leg.bend(hip+body, q, own)+[foot, *[toes]*(leg.foot-1)][:leg.foot]
            else: rows = leg.bend(hip+body, q, spin(UP*yaw*.75))+[spin(UP*yaw) @ r for r in (foot, *[toes]*(leg.foot-1))][:leg.foot]
            for k, r in enumerate(rows): turn[leg.name+(f".{k}" if k else "")] = before.T @ r; before = r
