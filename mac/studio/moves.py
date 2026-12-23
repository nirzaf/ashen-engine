"""Moves for any figure with a skeleton. Each turns whatever limbs the figure has.

A move says what the trunk, the arms and the head do and how the weight shifts. steps.py puts the feet
where they belong and bends the legs to them. Moves add up, so a figure can walk and wave."""
import json

import numpy as np

from .schema import MOVES
from .sculpt import rotate
from .steps import AMBLE, RUN, TROT, UP, WALK, Leg, Path, between, ease, flat, spin

I = np.eye(3)


def part(R, w):
    """A share of a rotation."""
    v = np.array([R[2, 1]-R[1, 2], R[0, 2]-R[2, 0], R[1, 0]-R[0, 1]]); n = np.linalg.norm(v)
    return spin(v/n*np.degrees(np.arctan2(n, np.trace(R)-1))*w) if n > 1e-9 else I


def add(turn, name, R): turn[name] = turn[name] @ R if name in turn else R


class Mover:
    """Knows the limbs of a skeleton by what they are for, and moves them."""

    def __init__(self, figure):
        self.f = figure; words = ("leg", "arm", "wing", "head", "neck", "tail", "shoulder"); self.kinds = {l.name: l.kind or next((k for k in words if k in l.name), None) for l in figure.limbs}; find = lambda k: [n for n, q in self.kinds.items() if q == k]
        self.legs, self.arms, self.wings, self.tails, self.lids, self.eyes = (find(k) for k in ("leg", "arm", "wing", "tail", "lid", "eye")); self.head, self.neck = (next(iter(find(k)), None) for k in ("head", "neck")); self.trunk = next(l.name for l in figure.limbs if not l.on)
        body = self.limb(self.trunk).joints; long = np.ptp(body, 0); ahead = np.array([0, -1., 0]); self.middle = body.mean(0)
        if self.head and np.hypot(*long[:2]) > long[2]: line = (body[-1]-body[0])*[1, 1, 0]; line /= np.linalg.norm(line); ahead = line*(np.sign((self.limb(self.head).joints[-1]-self.middle) @ line) or 1); ahead = np.round(ahead) if np.abs(ahead).max() > .97 else ahead
        self.ahead, self.side = ahead, np.cross(ahead, UP); self.right = -self.side; self.stance = getattr(figure, "stance", None) or {}; self.palms = getattr(figure, "palms", {}); self.fingers = {a: [n for n in find("finger") if self.limb(n).on == a] for a in self.arms}; self.paths = {}
        self.walkers = legs = [Leg(self.limb(n), ahead, self.side) for n in self.legs] if len(self.legs) > 1 else []; self.able = self.can()
        if not legs: return
        L = self.long = max(l.long for l in legs); two = len(legs) == 2; k = np.sqrt(L/.88); self.gait, self.fast = (WALK, RUN) if two else (AMBLE, TROT); self.pace, self.dash, self.round, self.quick_round = np.array((1.18, 3.1, 1.09, .70) if two else (.72, 2.0, 1.25, .62))*k
        order = sorted(legs, key=lambda l: (round(float(l.joints[0] @ ahead)/L, 1), float(l.joints[0] @ self.right))); lags = ((0, .5, .75, .25), (0, .5, .5, 0)) if len(legs) == 4 else ([(i % 2)*.5+(i//2)*.17 for i in range(len(legs))],)*2; self.lag, self.fast_lag = ({l.name: p for l, p in zip(order, q)} for q in lags)
        self.homes, middle, feet = {}, np.mean([l.joints[0] for l in legs], 0), self.stance.get("feet", {})
        for l in legs:                                                   # where a foot stands, and where it treads in a walk
            off = feet.get(l.name, (0, 0, 0)); home = l.rest+(self.right*off[0]+ahead*off[1])*L; across = float((l.joints[0]-middle) @ self.right); tight = max(.062*L, 1.15*self.limb(l.name).radii[-1]); stride = middle+self.right*np.clip(across, -tight, tight) if two else l.rest*.4+l.joints[0]*.6; self.homes[l.name] = home[:2], stride[:2]

    def limb(self, name): return self.f.limbs[self.f.named[name]]

    def can(self):
        have = {"idle", "turn", "hop", "sway"} | ({"look", "nod", "bow"} if self.head else set()) | ({"wave", "cheer", "point"} if self.arms else set()) | ({"flap"} if self.wings else set()) | ({"walk", "run", "dance"} if len(self.legs) > 1 else set())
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

    def curl(self, finger, much):
        """Close a finger, or open it with less than nothing."""
        l = self.limb(finger); palm = self.palms.get(l.on)
        if palm is None or not much: return {}
        axis = np.cross(l.joints[-1]-l.joints[0], palm); axis /= max(np.linalg.norm(axis), 1e-9); return {finger+(f".{k}" if k else ""): spin(axis*much*(62, 78, 46)[min(k, 2)]*(.45 if "thumb" in finger else 1)) for k in range(len(l.joints)-1)}

    def reach(self, name, ways, w, palm=None, grip=0., leave=()):
        """Point the stretches of an arm along directions, each as (right, ahead, up) of the figure. `palm` is the way the hand faces and `grip` closes the fingers."""
        l = self.limb(name); j = l.joints; n = max(1, len(j)-1); world = lambda q: q[0]*self.right+q[1]*self.ahead+q[2]*UP; out, base = {}, I
        if l.on and self.kinds[l.on] == "shoulder": q = world(ways[0]); high = np.degrees(np.arccos(np.clip(-q[2]/np.linalg.norm(q), -1, 1))); base = out[l.on] = spin(self.ahead*self.sided(name)*24*float(ease(55, 175, high))*w)      # an arm that goes high takes its shoulder along
        T = []
        for k in range(n): before = T[-1] if T else base; T.append(spin(between(before @ (j[k+1]-j[k]), world(ways[k]))) @ before if k < len(ways) else before)
        if palm is not None and name in self.palms and n > 2:              # the forearm rolls until the palm faces where it should
            along = T[2] @ (j[3]-j[2]); along /= np.linalg.norm(along); off = lambda q: q-along*(q @ along); a, b = off(T[2] @ self.palms[name]), off(world(palm)); a = np.degrees(np.arctan2(np.cross(a, b) @ along, a @ b)); T[1], T[2] = spin(along*a*.55) @ T[1], spin(along*a) @ T[2]
        for k, R in enumerate(T): out[name+(f".{k}" if k else "")] = part((T[k-1] if k else base).T @ R, w)
        for q in self.fingers.get(name, ()): out.update(self.curl(q, 0. if any(v in q for v in leave) else grip*w))
        return out

    # ---- what each move does ----------------------------------------------------------------------
    def step(self, name, t, w=1.):
        """One move at time t: turns above the hips, how the hips shift (right, ahead, up) in leg lengths and turn, and how high it is off the ground."""
        turn, shift, hips, high = {}, np.zeros(3), I, 0.
        if name == "look": a = 32*np.sin(1.3*t)*w; self.nods(turn, spin(UP*a) @ spin(self.side*4*np.sin(.9*t+1)*w)); hips = spin(UP*a*.08)
        elif name == "nod": self.nods(turn, spin(self.side*(-9+9*np.cos(5.2*t))*w))
        elif name == "bow": a = np.sin(np.pi*np.clip(t/2.4, 0, 1))**.8*w; hips = spin(-self.side*22*a); self.spine(turn, spin(-self.side*26*a)); self.nods(turn, spin(-self.side*14*a)); shift = np.array([0, -.13*a, -.01*a]); [add(turn, q, spin(self.side*34*a)) for q in self.arms]
        elif name == "point":
            s = self.sided(self.arms[0]); turn = self.reach(self.arms[0], [(.34*s, .92, -.02), (.12*s, 1, .10), (.08*s, 1, .10)], w, (0, 0, -1), .75, ("index",)); self.nods(turn, spin(-UP*6*s*w))
        elif name in ("wave", "cheer"):
            for i, arm in enumerate(self.arms[:1] if name == "wave" else self.arms):
                s = self.sided(arm); b = np.sin(7.5*t+i*np.pi*(name == "cheer"))
                turn.update(self.reach(arm, [(.74*s, .30, .0), ((.26+.27*b)*s, .28, 1), ((.24+.52*b)*s, .22, 1)], w, (0, 1, 0), -.22) if name == "wave" else self.reach(arm, [(.55*s, .2, .9+.1*b), ((.25+.45*b)*s, .2, 1), ((.25+.75*b)*s, .15, 1)], w, (0, 1, 0), .55))
            self.nods(turn, spin(self.ahead*4*np.sin(3.7*t)*w)); hips = spin(self.ahead*1.2*np.sin(3.7*t)*w); shift = np.array([0, 0, -.015*(1-np.cos(7.5*t))*w*(name == "cheer")])
        elif name == "flap":
            for n in self.wings: up = self.ahead*self.sided(n)*w; turn.update({n+(f".{k}" if k else ""): spin(up*(26*np.sin(5.2*t)+6 if k == 0 else (20, 9)[min(k-1, 1)]*np.sin(5.2*t-.75))) for k in range(max(1, len(self.limb(n).joints)-1))})
            shift = np.array([0, 0, -.03*np.cos(5.2*t)*w])
        elif name == "hop":
            u = t/.95 % 1; sink = (ease(0, .16, u)*(1-ease(.16, .28, u))+.75*ease(.70, .78, u)*(1-ease(.78, 1, u)))*w; shift = np.array([0, -.04*sink, -.17*sink]); high = 1.15*max(0., (u-.28)/.44*(1-(u-.28)/.44))*w; self.spine(turn, spin(-self.side*16*sink))
            for arm in self.arms: add(turn, arm, spin(self.side*(-34*sink+70*w*max(0., np.sin(np.pi*np.clip((u-.2)/.6, 0, 1))))))
        elif name == "dance":
            b, k = np.sin(2*np.pi*t), -np.cos(4*np.pi*t); shift = np.array([.075*b, 0, -.055-.028*k])*w; hips = spin(self.ahead*6*b*w) @ spin(UP*9*b*w); self.spine(turn, spin(-self.ahead*13*b*w) @ spin(-UP*15*b*w)); self.nods(turn, spin(self.ahead*6*b*w) @ spin(-self.side*5*k*w))
            for i, arm in enumerate(self.arms): s, c = self.sided(arm), .5+.5*np.sin(2*np.pi*t+i*np.pi); turn.update(self.reach(arm, [(.8*s, .45, -.7+.9*c), (.10*s, .75, .35+.75*c), (.05*s, .7, .6+.5*c)], w, (-s, 0, 0), .55))
        elif name == "sway": b = np.sin(2.2*t)*w; hips = spin(self.ahead*2.5*b); self.spine(turn, spin(self.ahead*5*b)); shift = np.array([.05*b, 0, 0])
        if name in ("hop", "dance", "cheer", "wave"):
            for q in self.tails: turn[q+".*"] = spin(UP*16*np.sin(6*t)*w)
        return turn, shift, hips, high

    def tread(self, turn, path, t):
        """What the rest of the body does while the feet walk."""
        go, phase, quick = path.read(t, path.go, path.phase, path.quick)
        if go < 1e-4: return np.zeros(3), I
        mix = lambda a, b: a*(1-quick)+b*quick; round_ = lambda n: phase+mix(self.lag[n], self.fast_lag[n]); two = len(self.walkers) == 2; beat = 2*np.pi*round_(next((l.name for l in self.walkers if self.sided(l.name) > 0), self.walkers[0].name))      # nought as that foot lands
        for q in self.tails: add(turn, q+".*", spin(UP*12*np.sin(beat)*go))
        if not two:
            self.nods(turn, spin(-self.side*4*np.cos(2*beat+.6)*go) @ spin(UP*2*np.sin(beat)*go)); return np.array([.01*np.sin(beat), 0, -.03+.012*np.cos(2*beat)])*go, spin(self.ahead*1.8*np.sin(beat)*go) @ spin(self.side*1.2*np.cos(2*beat)*go)
        bob = np.cos(2*beat-4*np.pi*mix(.30, .19)); shift = np.array([.022*np.sin(beat+.25)*(1-.6*quick), 0, mix(-.030+.017*bob, -.040-.026*bob)]); hips = spin(-UP*mix(5, 8)*np.cos(beat)*go) @ spin(self.ahead*3.2*np.sin(beat+.35)*go) @ spin(-self.side*mix(1.5, 8)*go)
        self.spine(turn, spin(UP*mix(11, 17)*np.cos(beat)*go) @ spin(-self.ahead*3.6*np.sin(beat+.35)*go) @ spin(-self.side*mix(1.2, 5)*go)); self.nods(turn, spin(-UP*mix(5, 8)*np.cos(beat)*go) @ spin(self.side*mix(1.5, 9)*go))
        for arm in self.arms:                                            # an arm swings against the leg on its side
            leg = min(self.walkers, key=lambda l: abs((l.joints[0]-self.limb(arm).joints[0]) @ self.right)); b = np.cos(2*np.pi*(round_(leg.name)-.03)); add(turn, arm, spin(self.side*mix(3-17*b, -4-30*b)*go))
            if len(self.limb(arm).joints) > 2: add(turn, arm+".1", spin(self.side*mix(9-9*b, 78-8*b)*go))
            for q in self.fingers.get(arm, ()): [add(turn, k, v) for k, v in self.curl(q, .5*quick*go).items()]
        return shift*go, hips

    def awake(self, turn, t, much):
        """Small signs of life: the weight goes from foot to foot, the eyes glance and blink."""
        rng = lambda n, k: np.random.default_rng([n+1000, 7, k]).uniform(-1, 1, 2); n = int(np.floor(t/1.7)); k = float(ease(.42, .47, t/1.7-n)); g = (rng(n, 2)*(1-k)+rng(n+1, 2)*k)*[5., 2.2]*much
        for e in self.eyes: add(turn, e, spin(UP*g[0]) @ spin(self.side*g[1]))
        n = int(np.floor(t/2.9)); shut = max(float(ease(0, .07, u)*(1-ease(.10, .24, u))) for u in (t-(k+.5+.38*rng(k, 3)[0])*2.9 for k in (n-1, n, n+1)))
        for e in self.lids: add(turn, e, spin(-self.side*46*shut*min(1, much)))
        a, b = np.sin(.53*t+.6), np.sin(.31*t+2.); return np.array([.010*a, .004*b, -.0015*(1+a)])*much

    # ---- all of it together -------------------------------------------------------------------------
    def at(self, do, t, heading=None, life=0.):
        """Every joint's turn at time t, how far the body has gone and which way it faces. A move may name when it starts and
        ends. `heading` gives the degrees its scene has turned it at any time, so ground already walked stays where it was walked."""
        walks, faces, asked, turn, high = [], [], [], {}, 0.
        for item in [do] if isinstance(do, (str, dict)) else do or ():
            item = {"move": item} if isinstance(item, str) else dict(item); name = item.get("move"); a, b = item.get("from", -1e9), item.get("to", 1e9)
            if name not in self.able: raise ValueError(f"This figure cannot {name!r}. It can "+", ".join(self.able))
            if b <= a: raise ValueError(f"{name} ends at {b} but starts at {a}. Put `to` after `from`")
            if name == "turn": faces.append((a, b, item.get("by")))
            elif name in ("walk", "run"): walks.append((a, b, float(name == "run")))
            elif name != "idle": asked.append((name, a, b))
        key = json.dumps([walks, faces]), heading; path = self.paths.get(key) or self.paths.setdefault(key, Path(self, walks, faces, heading)); face = float(path.face(t)); go = 0.
        if self.walkers: path.lay(t); go, = path.read(t, path.go)
        for k, v in self.stance.get("turns", {}).items(): turn[k] = rotate(*v).astype(float)
        shift = np.asarray(self.stance.get("shift", (0, 0, 0)))*(1-go); hips = spin(self.ahead*self.stance.get("list", 0)*(1-go))
        if life:
            for k, m in self.f.alive(t, life).items(): add(turn, k, m)
            shift = shift+self.awake(turn, t, life)*(1-go)
        if self.walkers: move, h = self.tread(turn, path, t); shift, hips = shift+move, hips @ h
        for name, a, b in asked:
            fade = min(.35, (b-a)/3); w = float(ease(a, a+fade, t)*(1-ease(b-fade, b, t)))
            if w == 0: continue
            q, move, h, up = self.step(name, t if a < -1e8 else np.clip(t, a, b)-a, w); shift, hips, high = shift+move, hips @ h, max(high, up); busy = {n for n in self.arms if n in q and name not in ("hop", "bow")}; busy |= {q for n in busy for q in self.fingers[n]}
            for k in [k for k in turn if k.split(".")[0] in busy]: turn[k] = part(turn[k], 1-w)      # an arm that is given something to do leaves what it was doing
            for k, m in q.items(): add(turn, k, m)
        turn[self.trunk] = hips @ turn.get(self.trunk, I); size = self.long if self.walkers else self.f.height*.5; body = (self.right*shift[0]+self.ahead*shift[1]+UP*(shift[2]+high))*size
        if not self.walkers: return turn, body, face
        self.stand(turn, path, t, body, high*size, go); world, true = path.read(t, path.world, path.true); body[:2] += flat(world, -true); return turn, body, face

    def stand(self, turn, path, t, body, high, go):
        """Join the hips to the feet. The body comes down as far as the longer leg needs."""
        s = self.f; R, T = s.turns({k: v for k, v in turn.items() if k.split(".")[0] not in self.legs}); at, way = path.read(t, path.at, path.way); feet = []
        for leg in self.walkers:
            i = s.named[leg.name]; b = s.start[s.up[i]]+s.grown[i]; q, h, foot, toes = path.foot(leg, t); q = np.array([*flat(q[:2]-at, -way), q[2]+high*.95]); yaw = np.degrees(h-way)+self.stance.get("feet", {}).get(leg.name, (0, 0, 0))[2]*(1-go)
            if high and leg.size: foot = foot @ spin(-self.side*min(38, high/self.long*170))
            feet.append((leg, R[b], R[b] @ leg.joints[0]+T[b], q, yaw, foot, toes))
        room = [q[2]+np.sqrt(max((.997*leg.reach[0])**2-np.sum((hip+body-q)[:2]**2), (.3*leg.reach[0])**2))-hip[2] for leg, _, hip, q, *_ in feet]
        if all(leg.stiff for leg in self.walkers): body[2] = max(room)
        else: k = .004*self.long; body[2] -= k*np.logaddexp(0, min(500., (body[2]-min(room))/k))
        for leg, before, hip, q, yaw, foot, toes in feet:
            rows = leg.bend(hip+body, q, spin(UP*yaw*.75))+[spin(UP*yaw) @ r for r in (foot, *[toes]*(leg.foot-1))][:leg.foot]
            for k, r in enumerate(rows): turn[leg.name+(f".{k}" if k else "")] = before.T @ r; before = r
