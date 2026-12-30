"""Faces of sculptures that speak: a mouth that opens, lids that close and brows that move.

A `mouth` part cuts a thin slit into the part it is on, with room behind it, and sets teeth and a tongue in there. A few
bones around it then move the skin, so the shape is made once and every picture only turns and shifts bones. What a face
does has the names and the measures it has for a person in `person`."""
import numpy as np

from . import human
from .portrait import mouth_at
from .sculpt import indices, rotate

SLIT = .05                                       # half the height of the sculpted slit. All here is in halves of the mouth's width
ease = lambda a, b, x: (lambda t: t*t*(3-2*t))(np.clip((x-a)/(b-a), 0, 1))


class Mouth:
    """Where a mouth is on its part and how the skin around it goes along."""

    def __init__(self, part, m, own=False, front=None):
        """`front` finds the skin at places seen from the front. The mouth lies on it, looks the way it does and is as round."""
        self.turn, self.arc = np.eye(3), .43
        if own: line = human.lipline(m); self.at, self.size = np.array([0, line[-1][1], line[-1][2]+human.EYES]), line[0][0]; line = np.array(line)[::-1]; self.bend = line[:, 0]/self.size, (line[:, 2]+human.EYES-self.at[2])/self.size
        else: self.at, self.size = np.array(part["mouth"], float), float(part.get("size", 2.5)); u = np.linspace(0, 1, 9); self.bend = u, float(part.get("curve", .1))*u**2
        if front is not None:
            s = self.size; q = front(self.at+np.array([[0, 0, 0], [0, 0, .45], [0, 0, -.45], [.8, 0, 0], [-.8, 0, 0]])*s)[:, 1]
            if np.ptp(q) < 3*s: self.at[1] = q[0]; tilt = np.degrees(np.arctan((q[2]-q[1])/(.9*s))); self.turn = rotate(np.clip(tilt, -50, 50)).astype(float); self.arc = float(np.clip((q[3:].mean()-q[0])/(.64*s), 0, .9))
        self.part, self.own = part, own

    def out(self, q): return self.at+(np.asarray(q, float)*self.size) @ self.turn.T

    def middle(self, u): return np.interp(np.abs(u), *self.bend)

    def strokes(self, name):
        """The slit, dark inside, and lips around it if they are asked for."""
        s, (x, _, z), p = self.size, self.at, self.part; u = np.linspace(-1, 1, 41); high = SLIT*np.maximum(1-u*u, 0)**.6; line = self.middle(u); dark = {"color": "#3a1213", "look": "gloss", "roughness": .5}
        rim = [[v, line_+k*(h+.13)] for k, some in ((1, slice(0, None)), (-1, slice(-2, 0, -1))) for v, line_, h in zip(u[some]*1.04, line[some], high[some])]; out = []
        front = lambda q: [[float(x+a*s), float(z+b*s)] for a, b in q]
        if p.get("lips"): out.append({"swell": .13*s*p["lips"], "on": "front", "shape": "limb", "path": front([[v, line_] for v, line_ in zip(u[2:-2:3], line[2:-2:3])]), "radius": .06*s, "width": .32*s})
        if p.get("color"): out.append({"paint": p["color"], "on": "front", "outline": front(rim), "width": .09*s, "strength": .8, "look": "lip" if self.own else "matte"})
        to = lambda q: np.multiply(q, s).tolist(); slit = [[v, line_+h] for v, line_, h in zip(u, line, high)]+[[v, line_-h] for v, line_, h in zip(u[-2:0:-1], line[-2:0:-1], high[-2:0:-1])]
        out += [{"cut": "ball", "at": self.out((0, 1, -.06)).tolist(), "size": [.90*s, .80*s, .50*s], "turn": self.turn.tolist(), "soft": .02*s, **dark},
                {"cut": "plate", "at": self.out((0, .1, 0)).tolist(), "turn": (self.turn @ [[1, 0, 0], [0, 0, -1], [0, 1, 0]]).tolist(), "outline": to(slit), "smooth": False, "thick": 1.6*s, "round": .01*s, "soft": .03*s, "fine": 1.6}]
        return [{**q, "name": name} for q in out]

    def bones(self, name, on):
        """The jaw turns about a place far back, the tongue in it, and the lips and corners go where the mouth wants them. Each is one unit long."""
        s = self.size; bone = lambda a, b, on: {"on": on, "as": "face", "points": [[*self.out(a), .2*s], [*self.out(b), .1*s]]}
        return {name+"_jaw": bone((0, 2.6, .55), (0, 1.6, .55), on), name+"_tongue": bone((0, 1.35, -.42), (0, .35, -.42), name+"_jaw"), name+"_upper": bone((0, 1, .1), (0, 0, .1), on), name+"_lower": bone((0, 1, -.1), (0, 0, -.1), name+"_jaw"),
                name+"_left": bone((1, 1, 0), (1, 0, 0), on), name+"_right": bone((-1, 1, 0), (-1, 0, 0), on)}

    def weights(self, name, p):
        """How much every point of the skin goes with each of the bones."""
        u, d, z = ((np.asarray(p, float)-self.at) @ self.turn/self.size).T; z = z-self.middle(np.clip(u, -1, 1)); a = np.abs(u); open_ = np.maximum(1-a*a, 0)**.6; above = ease(-.015, .015, z); near = ease(1.7, 1., d)
        far = ease(0, 1.2, -z); high = ease(0, .7, z); upper = .6*(open_*(1-high)+ease(1.5, .1, a)*high)*above*ease(1.15, .25, z)*near
        jaw = (1-above)*(open_*(1-far)+ease(2.1, .9, a)*far)*ease(-2.9, -1.6, z)*ease(2.4, 1., d); low = ease(0, .7, -z); lower = np.minimum(.6*(open_*(1-low)+ease(1.5, .1, a)*low)*(1-above)*ease(1.1, .25, -z)*near, jaw)
        side = np.minimum(.5*np.where(a < 1.43, np.sin(1.1*a)/.891, 1.122*ease(2.7, 1.43, a))*ease(1.5, .1, np.abs(z))*ease(1.9, .9, d), 1-upper-jaw)
        return {name+"_upper": upper, name+"_lower": lower, name+"_jaw": jaw-lower, name+"_left": side*(u > 0), name+"_right": side*(u <= 0)}

    def inside(self):
        """Two rows of teeth and a tongue, and which bone each point goes with: none, the jaw or the tongue."""
        s = self.size; u = np.linspace(-1, 1, 161)[:, None]; v = np.linspace(0, 2*np.pi, 25)[None]; made = []; much = float(self.part.get("teeth", 1))
        def add(x, y, z, look, bone):
            q = np.stack(np.broadcast_arrays(x, y, z), -1); n = np.cross(np.gradient(q, axis=0), np.gradient(q, axis=1)); n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-12); mid = q.mean(1, keepdims=True); n = np.where(((n*(q-mid)).sum(-1).mean() < 0), -n, n)
            made.append((self.out(q.reshape(-1, 3)), n.reshape(-1, 3) @ self.turn.T, look.reshape(-1, 6), indices(*q.shape[:2]).astype("u4").ravel(), np.full(q.shape[0]*q.shape[1], bone)))
        for sign, mid, high, count, bone in ((1, .13, .19, 5, 0), (-1, -.27, .13, 6, 1)) if much > 0 else ():
            a = np.abs(u); tooth = np.abs(np.sin(np.pi*a*count*(1-.1*a))); between = 1-tooth**.35; c, w = np.cos(v), np.sin(v); c, w = (np.sign(k)*np.abs(k)**.55 for k in (c, w)); end = ease(1, .93, a)
            x = .80*u; y = (.36 if self.own else .27)+(0 if sign > 0 else .15)+self.arc*u*u-c*(.065-.03*between)*end; z_ = mid+w*high*end*np.where(w*sign < 0, 1-.10*between-.08*(a > .33)*(a < .55), 1.); gum = ease(.45, .75, w*sign+.25*between)[..., None]
            look = np.zeros((*np.broadcast(x, z_).shape, 6), "f4"); ivory = np.array([.80, .72, .58]); look[..., :3] = (ivory*(1-.45*between[..., None])*(1-.5*a[..., None]**2))*(1-gum)+np.array([.34, .07, .07])*gum; look[..., 5] = (-9.41-.035*(1+w*sign))*(1-gum[..., 0])-9.38*gum[..., 0]; add(x, y, z_, look, bone)
        t = np.linspace(0, 1, 40)[:, None]; wide = .46*np.minimum(1, (1.0001-t)/.45)**.5*np.minimum(1, t/.05+.02)**.5; look = np.zeros((40, 25, 6), "f4"); look[..., :3] = [.42, .10, .10]; look[..., 5] = -9.38
        add(wide*np.cos(v), 1.35-.88*t, -.42+.12*np.sin(np.pi*t*.9)+.11*np.minimum(1, wide/.3)*np.sin(v)-.05*np.exp(-(np.cos(v)/.2)**2)*(np.sin(v) > 0), look, 2)
        # This part and its lips are separate meshes. Two points follow the lip bones.
        step = np.cumsum([0]+[len(q[0]) for q in made])
        p, n, look = (np.concatenate([q[k] for q in made]) for k in range(3))
        p = np.vstack((p, self.out([[0, 0, SLIT], [0, 0, -SLIT]])))
        n = np.vstack((n, n[:2]))
        look = np.vstack((look, look[:2]))
        look[:, 3:5] = -1-step[-1], -2-step[-1]
        t = np.concatenate([q[3]+i for q, i in zip(made, step)]).astype("u4")
        return (*(q.astype("f4") for q in (p, n, look)), t), np.r_[np.concatenate([q[4] for q in made]), 0, 1]

    @staticmethod
    def moves(name, opening, rounding, teeth, tongue, smile=0., smirk=0.):
        """What the bones do for one shape of the mouth: a turn in degrees and a shift in units of the mouth."""
        apart = float(ease(0, .10, max(opening, .5*teeth))); tuck = teeth*float(ease(.16, .11, opening)); drop = .66*opening*(1-.25*rounding); out = {}
        out["jaw"] = (np.degrees(np.arcsin(min(drop/2.6, .9))), 0, 0), (0, 0, 0)
        out["tongue"] = (-30*tongue, 0, 0), (0, -.12*tongue, 0)
        out["upper"] = (0, 0, 0), (0, (-.24*rounding-.03*tuck)/.6, (-1.15*SLIT*(1-apart)+apart*(.06*opening+.13*teeth*(1-rounding)))/.6)
        out["lower"] = (0, 0, 0), (0, (-.24*rounding+.07*tuck)/.6, (1.15*SLIT*(1-apart)+apart*(.06*tuck-.08*(teeth-tuck)*(1-rounding)*min(1, opening*4)))/.6)
        for side, n in ((1, "left"), (-1, "right")): glad = np.clip(smile+.8*side*smirk, -1, 1); out[n] = (0, 0, 0), (side*(.15*max(glad, 0)+.06*teeth*min(1, opening*4)-.43*rounding)/.5, (.10*max(glad, 0)-.10*rounding)/.5, (.24*glad-.10*drop)/.5)
        return {f"{name}_{k}": v for k, v in out.items()}


def lid(part, side):
    """How far the upper lid of an eye with lids of strokes has to turn to close it, and how much each point goes along."""
    r = float(part.get("size", 1.24)); up = max(1.02*(1-min(1., float(part.get("lids", .3)))), .02); at = np.array(part["eye"], float)*[side, 1, 1]
    rim = lambda x, k: np.degrees(np.arcsin(np.clip((-.07+k*up*np.sqrt(np.maximum(1-(x/1.1)**2, 0)))/np.sqrt(np.maximum(1.42-x*x, .15)), -1, 1))); shut = float(rim(0., 1)-rim(0., -1))+9

    def weights(p):
        x, y, z = ((np.asarray(p, float)-at)/r).T; hi, lo = rim(x, 1), rim(x, -1); high = np.degrees(np.arctan2(z, -y)); far = np.sqrt(x*x+y*y+z*z)
        return np.clip((hi-lo+9*(np.abs(x) < 1.1))/shut, 0, 1)*ease(-.1, .35, (high-lo)/np.maximum(hi-lo, 4))*ease(62, 8, high-hi)*ease(2., 1.45, far)*(y < 0)*ease(1.5, 1.02, np.abs(x))
    return shut, weights


def frowns(p, side):
    """How much each point of a person's skin goes along with one brow."""
    x, y, z = (np.asarray(p, float)-[0, 0, human.EYES]).T; x = x*side
    return .9*ease(.2, 1.4, x)*ease(6.6, 5., x)*np.where(z < 1.6, ease(.75, 1.35, z), ease(4.6, 1.9, z))*ease(-4., -6., y)


def performed(face, t, limbs):
    """The turns and shifts of every bone of a face at a time. Only what `face` speaks of is moved: without `gaze` or `blink` eyes stay alive by themselves."""
    face = face or {}; names = [l.name[:-4] for l in limbs if l.kind == "face" and l.name.endswith("_jaw")]; get = lambda k: float(face.get(k, 0.)); out = {}; long = {l.name: float(np.linalg.norm(l.joints[1]-l.joints[0])) for l in limbs if l.kind == "face"}
    kinds = {l.kind for l in limbs}
    for some, have, need in ((("speech", "mouth", "smile", "smirk"), names, 'a mouth, as in {"mouth": {"mouth": [x, y, z], "size": 2, "on": "head"}}'), (("brow", "brow_left", "brow_right"), "brow" in kinds, 'brows, as in "brow": [x, y, z] on the part that is a brow'), (("gaze",), "eye" in kinds, "an eye part"), (("blink",), "lid" in kinds, 'lids that close, with "blink": true on its eyes')):
        asked = next((k for k in some if k in face), None)
        if asked and not have: raise ValueError(f"{asked} needs {need}")
    if "speech" in face:
        from .schema import check_speech
        check_speech(face["speech"])
    said = face["mouth"] if face.get("mouth") is not None else mouth_at(face.get("speech"), t)
    for name in names:
        a, b = next(l.joints for l in limbs if l.name == name+"_jaw"); tilt = rotate(np.degrees(np.arctan2(a[2]-b[2], a[1]-b[1]))).astype(float)      # the way the mouth looks
        for k, (turn, go) in Mouth.moves(name, *said, get("smile"), get("smirk")).items():
            if k in long: out[k] = np.column_stack((tilt @ rotate(*turn) @ tilt.T, tilt @ np.multiply(go, long[k])))
    for l in limbs:
        side = 1 if l.joints[0][0] > 0 else -1; up = np.clip(get("brow")+get("brow_left" if side > 0 else "brow_right"), -1.5, 1.5)
        if l.kind == "brow": out[l.name] = np.column_stack((rotate(0, side*(-8*up if up > 0 else 9*up), 0), np.multiply((side*.06*min(up, 0), 0, .42*up if up > 0 else .20*up), np.linalg.norm(l.joints[1]-l.joints[0]))))
        elif l.kind == "eye" and "gaze" in face: a, b = np.multiply(face["gaze"], 40); out[l.name] = rotate(0, 0, float(a)) @ rotate(-float(b), 0, 0)
        elif l.kind == "lid" and "blink" in face: out[l.name] = rotate(l.goes*float(face["blink"]), 0, 0)
    return out
