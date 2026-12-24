"""A human in strokes. Real measures of a grown body, in centimetres, that a few plain numbers move."""
import numpy as np

from .clay import smooth_line
from .strands import cKDTree, cut, fall, follow, norm, ribbons, scatter, shades, slope


def head(m):
    """The head in its own frame: z 0 at the pupils, y 0 at the ear canals, looking down -y."""
    jaw, cheek, lips, nose = m["jaw"], m["cheeks"], m["lips"], m["nose"]
    eye = [3.12, -7.0, 0]; low = min(1., m["male"])                         # a square chin that runs straight into the jaw
    full = m["full"]; hush = 1-.85*min(full, 1.); glad = m["smile"]; apart = parted(m); by = lambda a, b: (np.asarray(a, float)*(1-glad)+np.asarray(b, float)*glad).tolist()      # from a mouth at rest to a wide smile
    s = [
        # the face, the bite and the line of the jaw
        {"alone": True, "soft": 1.8, "strokes": [{"add": "loft", "square": 2.05, "round": 3, "rows": [[-11.2-.35*low, 2.2+.75*low, -9.0-.1*low, -1], [-10.3-.2*low, 2.75+.8*low, -9.35-.2*low, -.9], [-9.2, (3.5+.6*low)*jaw, -9.45-.2*low, -.8], [-8, (4.3+.32*low)*jaw, -9.5-.1*low, -.7], [-6.5, (4.75+.18*low)*jaw, -9.5, -.6],
                                 [-5, 5.0, -9.35, 0], [-3.5, 5.15, -9.15, 1], [-2, 5.25, -8.95, 2], [0, 5.15, -8.75, 3], [2, 4.8, -8.9, 4], [4, 4.45, -8.5, 4], [7, 4.0, -7, 4]]},
        {"add": "ball", "at": [4.2*jaw, -1.8, -5.6-.3*low], "size": [.7+.1*low, 1.7+.3*low, 2.1+.2*low], "turn": [-16, 0, 0], "soft": 1.8, "mirror": True},
        {"add": "limb", "path": [[4.25*jaw, -.9, -6.0-.3*low, .55], [3.85*jaw, -2.7, -7.6-.3*low, .55], [2.75*jaw, -5.9, -8.95-.2*low, .55], [1.45*jaw, -8.1, -9.85-.2*low, .55]], "soft": 1.3, "mirror": True},
        {"keep": "plane", "at": [0, -9.0, -10.4], "away": [0, .31, -.951], "soft": 1.3}]},
        # the skull
        {"add": "ball", "at": [0, -.1, 3.55], "size": [7.1, 9.2, 7.65], "soft": 2.0},
        {"add": "ball", "at": [0, 3.2, 1.0], "size": [6.2, 5.8, 5.2], "soft": 3},
        {"add": "ball", "at": [1.5, -6.2, 4.2], "size": [2.4, 2.8, 2.5], "soft": 2.6, "mirror": True},
        {"add": "limb", "path": [[1.0, -8.9, 1.35, .3], [2.6, -8.7, 1.85, .36], [4.1, -7.75, 1.8, .33], [4.7, -6.7, 1.0, .2]], "soft": 1.6, "mirror": True},
        {"cut": "ball", "at": [3.0, -10.0, -.1], "size": [1.95, 2.1, 1.25], "turn": [0, 6, 14], "soft": 1.5, "mirror": True},
        *([{"add": "limb", "path": [[1.1, -9.25, 1.25, .42], [2.6, -9.0, 1.6, .5], [4.2, -7.95, 1.5, .44], [5.2, -6.5, .8, .3]], "soft": 1.3, "mirror": True},] if m["male"] > .5 else []),
        # temples, cheekbones and cheeks
        {"add": "ball", "at": [4.75, -4.1, 1.1], "size": [1.0, 2.1, 1.9], "turn": [0, 0, 24], "soft": 2.2, "mirror": True},
        {"add": "limb", "path": [[3.8, -6.75, -2.5, .6], [4.6, -5.75, -2.2, .70*cheek], [5.15, -4.0, -1.7, .5*cheek], [5.5, -1.6, -1.0, .28]], "soft": 3, "mirror": True},
        {"add": "ball", "at": by([2.7, -6.7, -4.0], [3.05, -7.05, -3.55]), "size": by([1.7, 1.6, 2.0], [1.75, 1.7, 1.75]), "soft": 2.6, "mirror": True},
        *([{"add": "ball", "at": [3.5, -5.9, -5.6], "size": [2.1*full, 2.2*full, 2.9*full], "turn": [0, 14, 24], "soft": 2.6, "mirror": True}] if full > .05 else []),              # young flesh between the cheekbone and the jaw
        {"add": "ball", "at": [0, -8.15, -6.2], "size": [2.5, 2.45, 2.1], "soft": 2},
        {"add": "ball", "at": [0, -8.85, -9.15], "size": [1.2*jaw, 1.05, .95], "soft": 1.9},
        # nose, straight from between the brows to the tip
        {"add": "ball", "at": [0, -8.35, 2.8], "size": [1.15, 1.7, 1.4], "soft": 1.8},
        {"add": "limb", "path": [[0, -9.0, 1.3, .5], [0, -9.15, .1, .42], [0, -9.6, -1.2, .42], [0, -10.6, -2.6, .48]], "soft": 1.0},
        {"add": "ball", "at": [0, -9.05, -2.4], "size": [1.0, 1.4, 2.1], "turn": [-24, 0, 0], "soft": 1.2},
        {"add": "ball", "at": [0, -11.2, -3.3], "size": [.70*nose, .70, .64], "soft": .8},
        {"add": "ball", "at": [1.02*nose, -10.05, -3.62], "size": [.48, .95, .60], "turn": [0, 0, 16], "soft": .6, "mirror": True},
        {"add": "limb", "path": [[0, -11.2, -3.78, .3], [0, -10.65, -4.05, .30], [0, -9.8, -4.3, .4]], "soft": .4},
        {"cut": "ball", "at": [.54*nose, -10.35, -4.12], "size": [.25, .52, .34], "turn": [-10, 0, 18], "soft": .2, "mirror": True},
        {"crease": .08, "on": "front", "path": [[1.05, -2.8], [1.46, -3.15], [1.58, -3.7], [1.32, -4.15]], "width": .35, "mirror": True},
        # lips
        {"add": "limb", "path": both(by([[2.45, -8.55, -6.42, .22], [1.5, -9.75, -6.28, .42*lips], [.55, -10.32, -6.08, .52*lips], [0, -10.38, -6.14, .53*lips]], [[3.15, -8.0, -5.72, .24], [1.95, -9.5, -5.98, .38*lips], [.65, -10.2, -5.98, .45*lips], [0, -10.28, -6.04, .45*lips]])), "soft": .7},
        {"add": "limb", "path": both(by([[2.2, -8.65, -6.62, .22], [1.25, -9.72, -7.04, .50*lips], [.45, -10.05, -7.2, .60*lips]], [[2.9, -8.15, -6.0, .24], [1.7, -9.45, -7.08, .46*lips], [.6, -9.95, -7.52, .56*lips]])), "soft": .65},
        *([{"crease": .32, "on": "front", "path": both(by([[2.46, -6.42], [1.6, -6.56], [.6, -6.62], [0, -6.72]], [[3.1, -5.74], [2.1, -6.3], [.7, -6.7], [0, -6.76]])), "width": .46}] if not apart else [
            {"cut": "plate", "at": [0, -10.2, 0], "turn": [[1, 0, 0], [0, 0, -1], [0, 1, 0]], "outline": gap(glad, m["open"]), "thick": 4.4, "round": .15, "soft": .14, "fine": 1.4}]),
        *([] if glad < .25 else [{"crease": .16*(.4+.6*hush), "on": "front", "path": by([[2.3, -6.42], [2.5, -6.42], [2.6, -6.42]], [[2.75, -6.02], [3.05, -5.78], [3.3, -5.5]]), "width": .3, "mirror": True},
            {"swell": -.05*glad*hush, "on": "front", "path": [[1.9, -4.1], [2.9, -4.8], [3.7, -5.6], [3.85, -6.3]], "width": .8, "mirror": True}]),
        {"swell": -.05, "on": "front", "path": [[0, -4.5], [0, -5.7]], "width": .5},
        {"swell": .02, "on": "front", "path": [[.42, -4.7], [.5, -5.5]], "width": .3, "mirror": True},
        {"swell": -.14, "on": "front", "path": [[-1.3, -8.4], [0, -8.25], [1.3, -8.4]], "width": .9},
        {"swell": -.08*hush, "on": "front", "at": by([2.85, -6.42], [3.55, -5.6]), "width": .7, "mirror": True},
        # eyes: lids over the ball, then the opening
        {"add": "ball", "at": eye, "size": 1.40, "soft": .7, "mirror": True},
        {"add": "ball", "at": [3.3, -7.35, 1.05], "size": [1.75, 1.0, .55], "turn": [0, 4, 16], "soft": .9, "mirror": True},
        {"crease": .19, "on": "front", "path": [[1.75, .30], [2.3, .70], [3.1, .87], [4.0, .74], [4.8, .36]], "width": .3, "mirror": True},
        {"cut": "plate", "on": "front", "outline": EYE, "thick": 3.0, "soft": .10, "mirror": True, "fine": 1.6},
        {"add": "ball", "at": [1.95, -7.62, -.12], "size": [.20, .16, .17], "soft": .12, "color": "#c9776b", "look": "lip", "mirror": True},                  # the pink corner of the eye
        *({"paint": c, "shape": "ball", "at": at, "size": size, "width": w, "strength": k, "mirror": True} for c, at, size, w, k in (
            ("#c8715f", [4.4, -7.6, -3.0], [1.2, 1.4, 1.0], 2.2, .30), ("#c4705e", [.5, -11.0, -3.3], [.6, .8, .6], .8, .26), ("#c06c5c", [6.6, .5, -1.0], [.9, 2.6, 3.0], .8, .34),      # cheeks, nose and ears run warmer
            ("#a8705f", [3.1, -8.1, .75], [1.5, 1.0, .35], .6, .34), ("#b07a6e", [2.9, -7.9, -1.15], [1.3, 1.0, .3], .7, .26), ("#c98a78", [0, -9.0, -9.3], [1.0, 1.0, .8], 1.6, .18))),   # lids, under the eyes and the chin
        {"paint": "#2e1914", "on": "front", "path": EYE[1:7], "width": .10, "strength": .8, "mirror": True}, {"paint": "#7a4a3d", "on": "front", "path": EYE[7:11], "width": .08, "strength": .45, "mirror": True},      # where the lashes grow
        {"paint": "#5d2c22", "shape": "ball", "at": [.54*nose, -10.3, -3.95], "size": [.24, .42, .26], "width": .14, "mirror": True},
        *([{"paint": "#4a1d1c", "look": "lip", "shape": "ball", "at": [0, -8.4, -6.6], "size": [2.6, 1.35, 1.2], "width": .25, "strength": .9}] if apart else []),
        {"paint": "#b8685d", "look": "lip", "on": "front", "outline": by(LIPS, GLAD), "width": .30, "strength": .72-.24*low},
    ]
    return receded(s)+ear(m)


def seated(p):
    """The lower face steps back below the nose, lips then chin, and the chin reaches a little lower. For points in the head's own frame."""
    p = np.asarray(p, float); y, z = p[..., 1], p[..., 2]; q = p.copy(); q[..., 1] = y+np.interp(z, [-10.6, -7.7, -6.4, -5.8, -4.5, -3.5], [1.55, 1.0, .95, .55, .1, 0])*np.clip((-y-3)/4, 0, 1); q[..., 2] = lowered(z); return q


def lowered(z): return z+np.interp(z, [-10.6, -8.8, -7.67, -6.8, -6.42, -5.84, -4.6], [-.36, -.15, .04, .03, .15, -.22, 0])


def receded(strokes):
    out = []
    for s in strokes:
        s = dict(s); view = s.get("on")
        if s.get("alone"): s["strokes"] = receded(s["strokes"])
        elif "rows" in s: s["rows"] = [[float(lowered(z)), w, float(seated([0, f, z])[1]), b] for z, w, f, b in s["rows"]]
        elif view: s.update({k: [[q[0], float(lowered(q[1])), *q[2:]] for q in s[k]] for k in ("path", "outline") if k in s}); s.update({"at": [s["at"][0], float(lowered(s["at"][1])), *s["at"][2:]]} if "at" in s else {})
        elif "path" in s: s["path"] = [[*seated(q[:3]).tolist(), *q[3:]] for q in s["path"]]
        elif "at" in s: s["at"] = seated(s["at"]).tolist()
        out.append(s)
    return out


# Seen from the front: the opening of the eye on the right of the picture, and the red of the lips.
EYE = [[1.68, -.24], [1.93, .04], [2.36, .24], [2.97, .36], [3.6, .39], [4.24, .35], [4.72, .26], [4.28, -.08], [3.78, -.36], [3.15, -.49], [2.56, -.46], [2.06, -.37]]
LIPS = [[-2.36, -6.46], [-1.5, -6.05], [-.6, -5.70], [0, -5.84], [.6, -5.70], [1.5, -6.05], [2.36, -6.46], [1.6, -7.12], [.75, -7.58], [0, -7.67], [-.75, -7.58], [-1.6, -7.12]]


GLAD = [[-3.0, -5.74], [-1.9, -5.72], [-.65, -5.56], [0, -5.68], [.65, -5.56], [1.9, -5.72], [3.0, -5.74], [2.1, -6.9], [1.0, -7.75], [0, -7.95], [-1.0, -7.75], [-2.1, -6.9]]


def both(half):
    """A line from the right to the middle, carried on to the left."""
    return [*half, *([-q[0], *q[1:]] for q in half[::-1] if abs(q[0]) > 1e-6)]


def parted(m):
    """Whether a smile shows its teeth. A small one does not, nor does one with `open` at 0."""
    return m["smile"] >= .25 and m["open"] > .05


def gap(glad, much=1.):
    """The opening between the lips of a smile, seen from the front."""
    k = glad; w = k**.35; top = [[2.6*w+.1, -6.42+.52*k], [1.7*w, -6.52+.26*k], [.7*w, -6.55+.2*k], [0, -6.6+.18*k]]; low = [[.7*w, -6.62-.52*k], [1.7*w, -6.60-.14*k]]      # it is wide before it is high
    top, low = ([[x, -6.6+.26*k*(x/2.7)**2+(z+6.6-.26*k*(x/2.7)**2)*much] for x, z in q] for q in (top, low))
    return [*both(top), *([-x, z] for x, z in low[::-1]), *low]


def teeth(m):
    """The upper row behind a smile."""
    k = m["smile"]; z = EYES-6.95-.1*k; arc = lambda x: -9.0+.165*x*x; edges = [0, .82, 1.44, 2.12, 2.72, 3.2]
    return [{"add": "limb", "path": [[x, arc(x)+.34, z+1.02, .40] for x in np.linspace(-2.9, 2.9, 13)], "flat": [1, .8, 1.3], "soft": .2, "color": "#b06a62"},
            *({"add": "block", "at": [(a+b)/2, arc((a+b)/2)+.02, z+.34+h], "size": [(b-a)/2+.012, .26, .58-h], "turn": [6, 0, float(np.degrees(np.arctan(.34*(a+b)/2)))], "round": .09, "soft": .03, "color": "#ebe5d9", "mirror": True} for a, b, h in zip(edges, edges[1:], (0, .08, 0, .06, .1)))]


def ear(m):
    """An ear, built flat with its front edge at x 0, z out, and then set on both sides of the head."""
    X, Y = np.array([.40, .917, 0]), np.array([-.06, .20, .978]); Z = np.cross(X, Y); Z /= np.linalg.norm(Z); Y = np.cross(Z, X)
    return [{"mirror": True, "at": [6.05, .35, -1.75], "turn": np.column_stack((X, Y, Z)), "scale": m.get("ears", 1), "strokes": [
        {"add": "plate", "outline": [[-.1, 1.3], [.2, 2.3], [.9, 2.95], [1.9, 2.95], [2.75, 2.3], [3.05, 1.2], [2.85, 0], [2.3, -1.2], [1.7, -2.1], [1.1, -2.85], [.45, -2.95], [.05, -2.3], [-.1, -1.0], [-.15, .2]], "thick": .34, "round": .16, "soft": .5},
        {"add": "limb", "path": [[.75, .05, .12, .14], [.1, .8, .22, .2], [.15, 1.9, .28, .23], [.85, 2.8, .32, .24], [1.9, 2.85, .34, .24], [2.7, 2.2, .32, .23], [2.95, 1.15, .30, .21], [2.75, 0, .26, .19], [2.25, -1.1, .18, .15]], "soft": .22},
        {"add": "limb", "path": [[1.35, 1.9, .06, .2], [1.8, 1.25, .18, .25], [2.0, .4, .22, .27], [1.85, -.4, .22, .26], [1.45, -1.1, .2, .26], [1.0, -1.45, .2, .24]], "soft": .28},
        {"add": "limb", "path": [[.6, 1.35, .05, .15], [1.2, 1.3, .12, .19], [1.75, 1.0, .18, .2]], "soft": .22},
        {"add": "ball", "at": [.95, -.35, -.35], "size": [1.0, 1.25, .5], "soft": .4},
        {"cut": "ball", "at": [.95, -.35, .35], "size": [.72, .95, .62], "soft": .3},
        {"add": "ball", "at": [-.02, -.45, .26], "size": [.26, .48, .26], "soft": .3},
        {"add": "ball", "at": [.8, -2.25, .08], "size": [.72, .72, .28], "soft": .4},
    ]}]


def neck(m):
    return [
        # It leans forward from the collarbones to the throat, which sits some five centimetres behind the chin.
        {"add": "loft", "square": 2, "rows": [[-20, 6.0, -2.5, 7.4], [-17, 5.1, -2.8, 6.5], [-14, 4.5, -3.4, 5.6], [-11.8, 4.35, -4.3, 5.2], [-9.6, 4.25, -4.8, 5.2], [-7, 4.3, -3.6, 5.5], [-5, 4.6, -.5, 5.9], [-2, 4.6, -.5, 6.2]], "soft": 2.0, "round": 1},
        {"add": "limb", "path": [[5.0, 2.3, -4.6, .8], [4.0, .9, -9, .8], [2.6, -1.4, -15, .8], [1.0, -2.1, -19.5, .6]], "soft": 1.6, "mirror": True},
    ]


def torso(m):
    b, w, h, sh, bust, mu = m["build"], m["waist"], m["hips"], m["shoulders"], m["bust"], m["muscle"]
    rows = [[79, 14.6*h, -6.6, 8.6], [84, 16.2*h, -8.0, 9.8], [88, 16.7*h, -8.8, 10.2], [92, 16.2*h, -9.3, 9.6], [96, 14.8*h, -9.4, 8.2], [100, 13.1*(h+w)/2, -9.0, 6.9], [104, 12.1*w, -8.4, 6.0], [108, 12.0*w, -8.2, 5.9],
            [112, 12.5*(1+w)/2, -8.6, 6.5], [116, 13.2, -9.1, 7.5], [120, 13.7, -9.3, 8.5], [124, 13.9, -9.0, 9.2], [128, 13.6, -8.0, 9.5], [132, 12.3, -6.2, 9.1], [135, 9.8, -4.4, 8.4], [138, 7, -2.8, 7.6]]
    X = 17.2*sh
    return [
        {"add": "loft", "square": 2.3, "round": 2, "rows": [[z, W*b, F*b, K*b] for z, W, F, K in rows]},
        {"add": "limb", "path": [[2.8, 3.6, 146, 2.4], [8.5, 3.4, 139.8, 2.5], [X-1.2, 1.8, 136.8, 1.9]], "soft": 3.2, "mirror": True},                      # trapezius
        {"add": "ball", "at": [7.0, 7.0, 127.5], "size": [4.6, 2.9, 7.0], "turn": [0, 10, 0], "soft": 3, "mirror": True},                                   # shoulder blades
        {"add": "limb", "path": [[8.5, -5.6, 129, 3.0], [12.5, -4.0, 130.5, 2.8], [X-1.6, -1.2, 133, 2.6]], "soft": 3.4, "mirror": True},                  # front and back of the armpit
        {"add": "limb", "path": [[10.2, 4.6, 118, 2.8], [12.8, 4.4, 125, 2.8], [X-1.8, 3.0, 131.5, 2.6]], "soft": 3.4, "mirror": True},
        {"add": "ball", "at": [X-.2, 1.2, 132.6], "size": [4.0+.6*mu, 4.7+.5*mu, 6.0], "turn": [0, -12, 0], "soft": 2.6, "mirror": True},                      # deltoids
        {"add": "limb", "path": [[1.5, -3.5, 136.9, .65], [6, -4.6, 137.6, .5], [11, -2.8, 139.0, .55], [X-1.6, .3, 138.4, .7]], "soft": 2.2, "mirror": True},        # collarbones
        {"add": "ball", "at": [6.5, -2.0, 131.5], "size": [7.5, 3.6, 6.2], "soft": 3, "mirror": True},                                                        # the top of the chest
        {"add": "limb", "path": [[2.5, 1.9, 134.0, 5.2], [9, 1.7, 134.0, 4.9], [X-1.5, 1.4, 133.6, 4.2]], "soft": 3.5, "mirror": True},                      # what the shoulder hangs from
        *([{"add": "limb", "path": [[6.2, -6.0, 127, 2.6*bust], [6.9, -7.4, 122.5, 3.9*bust], [7.1, -7.9, 119.6, 4.3*bust]], "soft": 4, "mirror": True}] if bust > 0 else
          [{"add": "ball", "at": [6.8, -6.9, 125.2], "size": [6.2, 3.0, 4.8], "turn": [12, 0, 12], "soft": 2.6, "mirror": True}]),
        {"add": "ball", "at": [6.7*h, 5.4, 88.0], "size": [7.2, 6.8, 7.8], "turn": [-8, 0, 0], "soft": 3.4, "mirror": True},                                 # seat
        {"swell": -.55, "on": "back", "path": [[0, 133], [0, 120], [0, 106], [0, 96]], "width": 2.6},                                                      # spine
        {"swell": .35, "on": "back", "path": [[2.9, 116], [3.0, 107], [2.7, 98]], "width": 2.6, "mirror": True},
        {"swell": -.18, "on": "front", "path": [[0, 116], [0, 108], [0, 101]], "width": 1.6},
        {"swell": -.28, "on": "front", "at": [0, 136.9], "width": 1.9},
    ]


def arm(m):
    """The arm on the right of the front view, hanging a little away from the body."""
    a, mu = m["build"]**.6, m["muscle"]; S, E, W = ARM(m)
    on = lambda A, B, t, y=0., x=0.: [*(A+(B-A)*t+[x, y, 0])]
    return [
        {"add": "limb", "path": [[*S, 3.9*a], [*on(S, E, .3), (4.0+.7*mu)*a], [*on(S, E, .6), (3.75+.6*mu)*a], [*on(S, E, .88), 3.4*a], [*E, 3.25*a], [*on(E, W, .16), 3.55*a], [*on(E, W, .38), (3.35+.3*mu)*a], [*on(E, W, .66), 2.65*a], [*on(E, W, .9), 2.05*a], [*W, 1.95*a]], "soft": 2.2, "mirror": True},
        {"add": "ball", "at": on(S, E, .55, -1.3), "size": [2.6*a, 2.7*a+.6*mu, 7.5], "turn": [4, -18, 0], "soft": 2, "mirror": True},           # biceps and triceps
        {"add": "ball", "at": on(S, E, .45, 1.6), "size": [2.6*a, 2.4*a+.6*mu, 8.2], "turn": [4, -18, 0], "soft": 2, "mirror": True},
        {"add": "ball", "at": on(S, E, 1.0, 2.5), "size": [1.1, 1.1, 1.4], "soft": 1.2, "mirror": True},                                                     # elbow
        {"add": "limb", "path": [[*on(E, W, .45, -1.2), 1.7*a], [*on(E, W, .8, -.95), 1.6*a], [*on(E, W, 1.02, -.85), 1.6*a]], "soft": 1.2, "mirror": True},  # radius and ulna
        {"add": "limb", "path": [[*on(E, W, .45, 1.1), 1.7*a], [*on(E, W, .8, .85), 1.5*a], [*on(E, W, .98, .8), 1.62*a]], "soft": 1.2, "mirror": True},
    ]


def ARM(m):
    S = np.array([17.2*m["shoulders"], 1.2, 134.6]); E = S+29.3*np.array([.29, .055, -.955]); return S, E, E+23.8*np.array([.235, -.20, -.951])


# Where each finger starts, how long its three bones are, how thick it is and how it splays. Then the joints of the thumb.
FINGERS = ((2.65, .30, -8.6, 1.35, (4.1, 2.35, 1.75), .87, 5), (.85, .46, -9.0, .45, (4.55, 2.75, 1.85), .89, 1), (-.95, .34, -8.6, -.45, (4.2, 2.6, 1.85), .85, -3), (-2.6, .05, -7.8, -1.3, (3.3, 1.9, 1.65), .74, -8))
THUMB = ((1.7, -.45, -1.2), (3.75, -1.15, -4.2), (4.75, -1.55, -7.1), (5.2, -1.95, -9.4))


def hand(m, curl=(.22, .26, .32, .40), thumb=.2):
    """A hand, wrist at the origin: x to the thumb, y out of its back, fingers down."""
    k = 1+.08*m["male"]; R = lambda d: (np.cos(np.radians(d)), np.sin(np.radians(d)))
    s = [
        {"add": "ball", "at": [0, -.25, -4.9], "size": [3.55, 1.25, 4.7], "soft": 1.3},
        {"add": "limb", "path": [[0, 0, 1.5, 1.7], [0, 0, -1.8, 1.55]], "flat": [1.45, 1, 1], "soft": 1.4},
        {"add": "ball", "at": [2.15, -.85, -3.5], "size": [1.35, 1.25, 2.7], "turn": [0, 24, 0], "soft": 1.2},
        {"add": "ball", "at": [-2.1, -.8, -4.4], "size": [1.15, 1.05, 3.0], "soft": 1.2},
    ]
    for (x, y, z, x0, long, r, splay), c in zip(FINGERS, curl):
        s.append({"add": "limb", "path": [[x0, .2, -1.8, .8], [(x+x0)/2, y+.1, (z-1.8)/2, .72], [x, y, z, r*1.02]], "soft": .9})
        p, bend = np.array([x, y, z], float), 0.; path = [[*p, r]]; side = np.sin(np.radians(splay)); joints = []
        for n, (l, turn) in enumerate(zip(long, (62, 78, 46))):
            bend += turn*c; C, Q = R(bend); d = np.array([side*C, -Q, -C]); up = np.array([side*Q, C, -Q]); w = r*(.95, .84, .74)[n]; e = r*(.90, .78, .60)[n]
            path += [[*(p+d*l*.45-up*.04), w*.94], [*(p+d*l), e]]; p = p+d*l; joints.append((p, d, up, w))
        path[-1][:3] = (joints[-1][0]-joints[-1][1]*path[-1][3]*.75).tolist(); s.append({"add": "limb", "path": path, "soft": .42})
        for q, d, up, w in joints[:2]: s.append({"add": "ball", "at": q+up*.08, "size": [w*1.02, w*.98, w*1.1], "soft": .35}); s += [{"crease": .035, "path": [q+up*w*.95+d*o-[.45, 0, 0], q+up*w*1.05+d*o, q+up*w*.95+d*o+[.45, 0, 0]], "width": .13} for o in (-.16, .05, .24)]
        s += nail(*joints[-1][:3], r*.60)
    P = [np.array(q, float) for q in THUMB]
    s.append({"add": "limb", "path": [[*P[0], 1.1], [*P[1], 1.02], [*(P[1]+P[2])/2, .84], [*P[2], .92], [*(P[2]+P[3])/2, .86], [*(P[2]+(P[3]-P[2])*.82), .70]], "soft": .8})
    s.append({"add": "limb", "path": [[1.9, -.4, -5.6, .55], [2.9, -.75, -5.4, .5]], "soft": 1.3})                      # the web beside the thumb
    d = P[3]-P[2]; d /= np.linalg.norm(d); up = np.array([.72, .69, 0]); up -= d*(up @ d); up /= np.linalg.norm(up); s += nail(P[3]-d*.12, d, up, .60)
    return s


def nail(tip, d, up, r):
    """A nail near the end of a finger that points along d."""
    side = np.cross(d, up); T = np.column_stack((side, d, np.cross(side, d))); T[:, 2] = up; at = tip-d*r*1.25+up*r*.62; o = [[-.78, -1.0], [-.5, -1.22], [0, -1.32], [.5, -1.22], [.78, -1.0], [.82, 0], [.74, .82], [.42, 1.18], [0, 1.3], [-.42, 1.18], [-.74, .82], [-.82, 0]]
    o = (np.array(o)*r*.92).tolist()
    return [{"swell": -.05, "shape": "plate", "outline": o, "at": at, "turn": T, "thick": r*1.6, "width": .12}, {"swell": .05, "shape": "plate", "outline": (np.array(o)*.9).tolist(), "at": at, "turn": T, "thick": r*1.6, "width": .06},
            {"paint": "#e2b3a4", "look": "lip", "outline": o, "at": at, "turn": T, "thick": r*1.6, "width": .05, "strength": .75}]


def leg(m):
    b, mu = m["build"], m["muscle"]; t = b**.8; x = 8.7*(1+(m["hips"]-1)*.6)
    return [
        {"add": "limb", "path": [[x+.4, .8, 86, 7.8*t], [x+.2, .5, 74, 7.3*t], [x-.1, .1, 62, 5.9*t], [x-.4, -.1, 52, 4.75*t], [x-.6, -.1, 46.5, 4.45], [x-.5, .7, 40, 4.2], [x-.5, 1.5, 33, 4.5*t], [x-.7, 1.7, 26, 3.95*t], [x-.9, 1.6, 17, 2.95], [x-1.0, 1.5, 9.5, 2.75], [x-1.0, 1.5, 6, 2.8]], "soft": 3, "mirror": True},
        {"add": "ball", "at": [x+1.5, -1.8, 66], "size": [4.4*t, 4.4*t, 14], "turn": [2, 2, 0], "soft": 3, "mirror": True},                                    # thigh, outside, inside and back
        {"add": "ball", "at": [x-2.7, -2.6, 52.5], "size": [2.4, 2.6, 5.4], "turn": [0, -8, 0], "soft": 2.4, "mirror": True},
        {"add": "ball", "at": [x-.2, 3.2, 66], "size": [4.4*t, 3.8*t, 13], "soft": 3, "mirror": True},
        {"add": "ball", "at": [x-.6, -4.1, 47], "size": [2.1, 1.25, 2.5], "soft": 1.6, "mirror": True},                                                       # knee
        {"add": "limb", "path": [[x-.6, -3.6, 43.2, 1.0], [x-.6, -3.5, 41.2, 1.05]], "soft": 1.6, "mirror": True},
        {"add": "limb", "path": [[x-.7, -2.3, 40, 1.7], [x-1.0, -1.6, 27, 1.6], [x-1.2, -.5, 12, 1.7]], "soft": 2, "mirror": True},                          # shin
        {"add": "ball", "at": [x-2.2, 3.7, 33.6], "size": [2.6*t, 2.9*t+.4*mu, 7.6], "turn": [-3, 3, 0], "soft": 2.2, "mirror": True},                          # calf
        {"add": "ball", "at": [x+1.0, 3.6, 35], "size": [2.4*t, 2.7*t+.4*mu, 6.8], "turn": [-3, -3, 0], "soft": 2.2, "mirror": True},
        {"add": "limb", "path": [[x-.9, 4.4, 22, 1.3], [x-1.0, 4.5, 13, .75], [x-1.0, 4.7, 7, .8], [x-1.0, 4.6, 3.5, 1.3]], "soft": 1.5, "mirror": True},     # heel cord
        {"add": "ball", "at": [x-3.35, .9, 8.6], "size": [.8, 1.15, 1.25], "soft": .9, "mirror": True},
        {"add": "ball", "at": [x+1.35, 1.9, 7.6], "size": [.8, 1.1, 1.35], "soft": .9, "mirror": True},
        {"mirror": True, "at": [x-1.0, 1.5, 0], "turn": [0, 0, 7], "strokes": foot(m)},
        {"cut": "block", "at": [0, 0, 36], "size": [0.175, 20, 41], "round": .1, "soft": 1.6},
        {"keep": "plane", "at": [0, 0, 0], "away": [0, 0, -1], "soft": .5},
    ]


def foot(m):
    """The foot on the right of the front view. The floor is z 0 and the shin stands at the origin."""
    s = [
        {"add": "ball", "at": [0, 3.1, 2.7], "size": [2.75, 3.3, 3.0], "soft": 2},
        {"add": "limb", "path": [[0, .8, 5.4, 2.6], [-.5, -3.6, 4.4, 2.35], [-.8, -8, 2.95, 1.95], [-.9, -11.2, 2.0, 1.4]], "flat": [1.12, 1, 1], "soft": 2.2},
        {"add": "limb", "path": [[1.2, 2.2, 1.9, 1.9], [2.3, -4, 1.7, 1.65], [2.9, -8.6, 1.5, 1.45], [2.5, -11, 1.35, 1.2]], "soft": 1.6},
        {"add": "ball", "at": [-2.3, -10.6, 1.85], "size": [2.05, 2.7, 1.8], "soft": 1.5},
        {"add": "ball", "at": [.6, -11.0, 1.5], "size": [3.4, 2.0, 1.45], "soft": 1.4},
        {"cut": "ball", "at": [-3.4, -3.4, .2], "size": [2.3, 4.6, 1.7], "soft": 1.8},                                   # the arch
        {"add": "limb", "path": [[-2.35, -12.2, 1.5, 1.2], [-2.2, -14.8, 1.35, 1.12], [-1.95, -16.6, 1.15, 1.0]], "soft": .8},
    ]
    s += nail(np.array([-1.9, -17.4, 1.35]), np.array([.12, -.985, -.10]), np.array([0, -.10, .99]), .86)
    for x, long, r in ((-.25, 16.8, .74), (1.05, 15.9, .70), (2.25, 14.7, .66), (3.3, 13.4, .64)):
        s.append({"add": "limb", "path": [[x*.92, -11.6, 1.5, r*1.05], [x, -(11.6+long)/2-.3, 1.75, r*.95], [x*1.02, -long+.8, 1.15, r*.92], [x*1.02, -long+.35, .85, r*.86]], "soft": .55})
        s += nail(np.array([x*1.02, -long-.25, 1.05]), np.array([0, -.86, -.5]), np.array([0, -.5, .86]), r*.62)
    return s


MEASURES = dict(male=0., jaw=1., cheeks=1., lips=1., nose=1., build=1., waist=1., hips=1., shoulders=1., bust=1., muscle=0., smile=0., open=1., full=0.)


EYES = 156.8                                                              # how high the pupils are


def settled(m):
    """All measures, with what usually comes with a male build worked in."""
    m = {**MEASURES, **m}; k = m["male"]; by = dict(jaw=.07, lips=-.16, nose=.10, build=.05, waist=.07, hips=-.09, shoulders=.09); m = {n: v*(1+by.get(n, 0)*k) for n, v in m.items()}
    return {**m, "bust": m["bust"]*max(0, 1-k), "muscle": m["muscle"]+.45*k}


def raised(strokes, by):
    """Strokes moved as they are, without turning them."""
    out = []
    for s in strokes:
        if s.get("alone"): out.append(dict(s, strokes=raised(s["strokes"], by))); continue
        s = dict(s); view = s.get("on"); lift = lambda p: [p[0], p[1]+by[2], *p[2:]] if view else [p[0]+by[0], p[1]+by[1], p[2]+by[2], *p[3:]]
        if "path" in s: s["path"] = [lift(list(p)) for p in s["path"]]
        elif "outline" in s and view: s["outline"] = [lift(list(p)) for p in s["outline"]]
        elif view or "of" not in s: s["at"] = lift(list(s.get("at", (0, 0, 0))))
        out.append(s)
    return out


def WRIST(m):
    """How the hand is turned: columns to the thumb, out of its back and up the arm."""
    _, E, W = ARM(m); down = (W-E)/np.linalg.norm(W-E); thumb = np.array([-.42, -.90, 0]); thumb -= down*(thumb @ down); thumb /= np.linalg.norm(thumb); return np.column_stack((thumb, np.cross(-down, thumb), -down))


def bones(m):
    """The joints of a body, on the lines its strokes follow. `points` are [x, y, z, how thick]."""
    S, E, W = ARM(m); T = WRIST(m); b = m["build"]; x = 8.7*(1+(m["hips"]-1)*.6); c, s = np.cos(np.radians(7)), np.sin(np.radians(7)); at = lambda p, q: [*(W+T @ np.array(p, float)), q]; foot = lambda u, v, z, q: [x-1.0+c*u-s*v, 1.5+s*u+c*v, z, q]
    one = {"shoulder": {"on": "body", "as": "shoulder", "points": [[3, .2, 136.2, 4], [*S, 4.6]]}, "arm": {"on": "shoulder", "as": "arm", "points": [[*S, 4.6], [*E, 3.4], [*W, 2.1], at((0, 0, -8.7), 2.2)]},
           "leg": {"on": "body", "as": "leg", "points": [[x-.1, .8, 87.5, 8.4], [x-.6, .1, 46.5, 4.8], [x-1.0, 1.5, 8.4, 3.0], foot(.2, -10.4, 2.2, 2.2), foot(0, -17.2, 1.4, 1.6)]},
           "lid": {"on": "head", "as": "lid", "points": [[3.12, -7.0, EYES, 1.3], [3.12, -8.4, EYES+.4, .5]]},
           "thumb": {"on": "arm", "as": "finger", "points": [at(p, r) for p, r in zip(THUMB, (1.15, 1.0, .9, .7))]}}
    for name, (u, v, z, _, long, r, splay), k in zip(("index", "middle", "ring", "little"), FINGERS, (.22, .26, .32, .40)):
        p, bend, line = np.array([u, v, z]), 0., [at((u, v, z), r*1.02)]; side = np.sin(np.radians(splay))
        for l, turn in zip(long, (62, 78, 46)): bend += np.radians(turn*k); p = p+l*np.array([side*np.cos(bend), -np.sin(bend), -np.cos(bend)]); line.append(at(p, r*.85))
        one[name] = {"on": "arm", "as": "finger", "points": line}
    out = {"body": {"as": "body", "flat": .68, "points": [[0, .8, 88, 15.5*b], [0, -.6, 104, 12.2*b], [0, .3, 121, 13.8*b], [0, 2.4, 137, 9.5]]}, "neck": {"on": "body", "as": "neck", "points": [[0, 2.8, 138, 5.6], [0, .8, 151, 5.4]]}, "head": {"on": "neck", "as": "head", "points": [[0, .4, 151, 7.4], [0, -1.6, 156.5, 8.4], [0, -.2, 164, 6.8]]}}
    for w, k in (("left", 1), ("right", -1)):
        for n, q in one.items(): out[f"{w}_{n}"] = {**q, "on": q["on"] if q["on"] in out else f"{w}_{q['on']}", "points": [[k*p[0], *p[1:]] for p in q["points"]]}
    return out


def stance(m):
    """How a person stands when nobody tells them to: arms down, elbows and fingers loose, the weight on one leg."""
    out = {"list": 2.2, "shift": [.022, .0, 0], "feet": {"left_leg": [-.012, .015, 6], "right_leg": [-.035, .05, -13]}, "turns": {}}
    for w, k in (("left", 1), ("right", -1)):
        out["turns"].update({f"{w}_shoulder": [0, 4.0*k, 0], f"{w}_arm": [4, 5.0*k, 0], f"{w}_arm.1": [-11-2*k, 3*k, -10*k], f"{w}_arm.2": [-2, 4*k, -6*k]})
    out["turns"].update({"body.1": [0, 1.6, 0], "body.2": [0, 1.4, 0], "neck": [0, -.6, 1.5], "head": [1, -1.6, 2.5]}); return out


def palms(m):
    """The way each palm faces."""
    q = -WRIST(m)[:, 1]; return {"left_arm": q, "right_arm": q*[-1, 1, 1]}


def blinks(p, side):
    """How much each point of a face goes along with the upper lid of one eye, between nothing and one."""
    q = (np.asarray(p, float)-[3.12*side, -7.0, EYES])*[side, 1, 1]; E = np.array(EYE); a, b = E[E[:, 0].argmin()], E[E[:, 0].argmax()]; up = E[:E[:, 0].argmax()+1]; low = np.vstack((E[E[:, 0].argmax():], E[:1])); low = low[np.argsort(low[:, 0])]; x = q[:, 0]+3.12
    rim = lambda c: np.degrees(np.arcsin(np.clip(np.interp(x, c[:, 0], c[:, 1])/np.sqrt(np.maximum(1.36**2-q[:, 0]**2, .3)), -1, 1))); hi, lo = rim(up), rim(low); high = np.degrees(np.arctan2(q[:, 2], -q[:, 1])); far = np.linalg.norm(q, axis=1); soft = lambda a, b, v: (lambda t: t*t*(3-2*t))(np.clip((v-a)/(b-a), 0, 1))
    return np.clip((hi-lo)/46, 0, 1)*soft(-.1, .35, (high-lo)/np.maximum(hi-lo, 4))*soft(44, 6, high-hi)*soft(2.7, 1.7, far)*(q[:, 1] < 0)*soft(a[0]-.3, a[0]+.15, x)*soft(b[0]+.3, b[0]-.1, x)


def body(m):
    """The whole skin, standing on z 0."""
    S, E, W = ARM(m); T = WRIST(m)
    return torso(m)+leg(m)+raised(neck(m)[:1], (0, 0, EYES))+arm(m)+[{"mirror": True, "at": W, "turn": T, "strokes": hand(m)}]+raised(head(m), (0, 0, EYES))+raised(neck(m)[1:], (0, 0, EYES))


def suit(m, of="skin"):
    """A plain fitted layer from neck to wrists and ankles. A human always wears at least this."""
    S, E, W = ARM(m); d = (W-E)/np.linalg.norm(W-E)
    return [{"add": "wrap", "of": of, "out": .22}, {"keep": "plane", "at": [0, 0, 145.4], "away": [0, 0, 1]}, {"cut": "ball", "at": [0, .6, 150.5], "size": [8.2, 9.4, 14.2], "soft": .15}, {"keep": "plane", "at": [0, 0, 11.5], "away": [0, 0, -1], "soft": .15},
            {"cut": "ball", "at": [*(W+d*9.2)], "size": 10, "soft": .15, "mirror": True}]


def along(way):
    """A frame whose z runs along a direction."""
    z = np.asarray(way, float)/np.linalg.norm(way); x = np.cross([0, 1, 0], z); x /= np.linalg.norm(x); return np.column_stack((x, np.cross(z, x), z))


def shirt(m, sleeve=.47, ease=1.):
    """A T-shirt, cut as a shape a little larger than the body and open at the neck, the sleeves and the hem."""
    S, E, W = ARM(m); axis = (E-S)/29.3; e = 1.1*ease; b = m["build"]
    rows = [[80, 18.2, -10.2, 11.8], [88, 18.3, -10.8, 12.3], [96, 17.0, -10.8, 11.0], [104, 15.2, -10.8, 9.2], [112, 15.0, -12.0, 9.4], [119, 15.4, -12.8, 10.4], [126, 15.4, -11.0, 10.8], [132, 14.0, -7.8, 10.2], [136, 11, -5.6, 8.8], [139, 7, -3.4, 7.6]]
    return [{"add": "loft", "square": 2.3, "round": 2, "rows": [[z, (w-1.1+e)*b, (f+1.1-e)*b, (k-1.1+e)*b] for z, w, f, k in rows]},
            {"alone": True, "soft": 2, "strokes": [{"add": "wrap", "of": "skin", "out": .45}, {"keep": "block", "at": [0, 1, 112], "size": [20, 30, 32], "round": 1}]},
            {"alone": True, "soft": 2, "strokes": [{"add": "limb", "path": [[*(S-axis*1), 5.0], [*(S+axis*8), 5.4], [*(S+axis*20), 5.6], [*(S+axis*26), 5.5]], "mirror": True},
                                                   {"keep": "plane", "at": (S+axis*(29.3*sleeve+1.2)).tolist(), "away": axis.tolist(), "mirror": True}]},
            {"cut": "block", "at": [S[0]-.7, 1, 115.8], "size": [.9, 16, 8.6], "turn": [0, -9, 0], "round": .3, "soft": .5, "mirror": True},
            {"cut": "limb", "path": [[*(S+axis*(29.3*sleeve+7)), 5.6], [*E, 5.6], [*W, 5.4]], "mirror": True},
            {"open": "ball", "at": [0, .9, 149.5], "size": [7.6, 8.9, 11.9]}, {"open": "plane", "at": [0, 0, 88], "away": [0, 0, -1]},
            {"open": "block", "at": (S+axis*(29.3*sleeve+3.2)+[.4, 0, 0]).tolist(), "size": [6.8, 9, 3.2], "turn": along(axis).tolist(), "mirror": True}]


def jeans(m):
    x = 8.7*(1+(m["hips"]-1)*.6); b = m["build"]
    return [{"add": "limb", "path": [[x+.4, .8, 84, 8.7*b], [x+.2, .5, 72, 8.1*b], [x, .2, 60, 7.1*b], [x-.3, 0, 48, 6.3*b], [x-.5, .8, 36, 6.0*b], [x-.8, 1.4, 22, 5.6*b], [x-1, 1.2, 6, 5.5*b], [x-1, 1.2, 0, 5.5*b]], "soft": 2.5, "mirror": True},
            {"alone": True, "soft": 1.5, "strokes": [{"add": "wrap", "of": "skin", "out": .4}, {"keep": "block", "at": [0, 1, 84], "size": [18.5, 30, 20], "round": 1}]},
            {"cut": "block", "at": [0, 0, 36], "size": [0.4, 20, 40], "round": .1, "soft": 1.4},
            {"paint": "#8396ab", "shape": "limb", "path": [[x+.6, -8, 74, 1.5], [x+.2, -7, 56, 1.8], [x-.4, -6, 44, 1.4]], "width": 5.5, "strength": .55, "mirror": True}, {"paint": "#7f91a6", "shape": "ball", "at": [7.5, 13, 86], "size": [4.5, 3, 5], "width": 4, "strength": .45, "mirror": True},
            {"open": "plane", "at": [0, 0, 100], "away": [0, 0, 1]}, {"open": "plane", "at": [0, 0, 8.8], "away": [0, 0, -1]}, {"hold": "block", "at": [0, 0, 101], "size": [30, 30, 3]}]


def shoes(m):
    """Plain leather trainers."""
    x = 8.7*(1+(m["hips"]-1)*.6); sole = [[0, 6.9], [2.6, 5.7], [3.2, 1], [3.6, -5], [4.6, -10], [3.9, -14.6], [1.2, -18.3], [-2, -19.1], [-4.0, -16.6], [-4.6, -11], [-3.3, -4.5], [-2.9, 1], [-2.4, 5.7]]; white = "#e6e2da"
    lace = [{"add": "limb", "path": [[-1.9, y, z-.75, .30], [0, y-.1, z, .32], [1.8, y, z-.75, .30]], "flat": [1, 1.5, .7], "soft": .12, "color": "#f2efe8"} for y, z in ((-3.2, 8.75), (-5.0, 8.05), (-6.8, 7.35), (-8.6, 6.65))]
    return [{"mirror": True, "at": [x-1.0, 1.5, 0], "turn": [0, 0, 7], "strokes": [
        {"add": "ball", "at": [0, 2.8, 4.8], "size": [3.7, 4.4, 5.2]}, {"add": "limb", "path": [[0, 1, 6.6, 3.3], [-.4, -4, 5.4, 3.3], [-.6, -9, 3.9, 3.2], [-.7, -13.2, 2.9, 2.7]], "flat": [1.18, 1, 1], "soft": 2}, {"add": "ball", "at": [-.1, -12.6, 2.7], "size": [4.3, 5.7, 2.9], "soft": 1.6},
        {"add": "limb", "path": [[1.2, 2.4, 2.7, 2.45], [2.3, -4, 2.6, 2.2], [2.8, -9, 2.3, 1.95]], "soft": 1.4},
        {"cut": "ball", "at": [0, 1.6, 11.2], "size": [2.9, 4.4, 3.4], "soft": .5}, {"crease": .10, "shape": "limb", "path": [[-4.3, -9.0, 2.6, .1], [-2.4, -8.6, 5.6, .1], [0, -8.9, 7.2, .1], [2.4, -8.6, 5.6, .1], [4.4, -9.0, 2.6, .1]], "width": .22},
        *lace, {"add": "plate", "outline": sole, "at": [0, 0, 1.25], "thick": 2.5, "round": .5, "soft": .12, "color": "#f3f0ea"}, {"crease": .06, "shape": "limb", "path": [[*q, 1.9, .05] for q in [[a*1.02, b*1.01] for a, b in sole+sole[:1]]], "width": .14}]},
        {"keep": "plane", "at": [0, 0, 0], "away": [0, 0, -1]}]


# ---- hair -----------------------------------------------------------------------------------
# Where the hair begins, as a height above the pupils for every direction from the face (0) round to the nape (180).
LINE = np.array([(0, 6.6), (14, 6.6), (28, 6.1), (40, 4.9), (50, 3.4), (58, 1.8), (64, .4), (69, -1.2), (74, -1.7), (79, -.6), (84, 1.7), (94, 2.5), (106, 1.6), (116, -.4), (124, -2.8), (138, -5.0), (160, -5.9), (180, -6.1)])


def above_line(p):
    """How far above the hairline points of the head are, in the head's own frame."""
    a = np.degrees(np.arctan2(np.abs(p[:, 0]), -p[:, 1])); return p[:, 2]-np.interp(a, LINE[:, 0], LINE[:, 1])


def scalp(looks, p, color, o=(0, 0, EYES), strength=.55):
    """The skin under the hair takes some of its colour, fading out at the hairline."""
    q = p-np.asarray(o, float); a = strength*np.clip(above_line(q)/1.6, 0, 1)*(q[:, 2] > -7)*(np.abs(q[:, 0]) < 7.4); a = (a*a*(3-2*a))[:, None]*1.; out = looks.copy(); out[:, :3] = looks[:, :3]*(1-a)+np.asarray(color)*1.4*a; return out


def stubbled(looks, p, color, o=(0, 0, EYES), strength=.26):
    """Shaved skin keeps a shadow of the beard."""
    a = strength*shaved(p-np.asarray(o, float))[:, None]; out = looks.copy(); out[:, :3] = looks[:, :3]*(1-a)+(np.asarray(color)*1.1+.012)*a; return out


CHIN = np.array([(0, -4.5), (13, -4.7), (22, -5.5), (36, -5.5), (50, -4.6), (62, -3.5), (74, -2.0), (84, -.4), (85, -30), (180, -30)])


def shaved(q):
    """How much beard a place on the face has, 0 to 1, in the head's own frame. The lips stay clear."""
    a = np.degrees(np.arctan2(np.abs(q[:, 0]), -q[:, 1]-.5)); top = np.clip((np.interp(a, CHIN[:, 0], CHIN[:, 1])-q[:, 2])/1.1, 0, 1); low = np.clip((q[:, 2]+12.6+.05*a)/1.6, 0, 1)
    lips = np.clip((np.hypot(q[:, 0]/2.55, (q[:, 2]+6.7)/1.12)-1)/.25, 0, 1); return top*low*np.where(q[:, 1] < -6, lips, 1)*np.clip((84-a)/14, 0, 1)*np.where(q[:, 2] < -9.5, np.clip((62-a)/22, 0, 1), 1)


def beard(clay, mesh, color, o=(0, 0, EYES), *, length=.12, count=None, seed=9):
    """Stubble to a full beard, by its length in centimetres."""
    rng = np.random.default_rng(seed); o = np.asarray(o, float); r, n = scatter(mesh, int(count or 26000), rng, lambda p: shaved(p-o) > .02); keep = rng.random(len(r)) < shaved(r-o)**1.5; r, n = r[keep], n[keep]; K = 6 if length < .6 else 12; u = np.linspace(0, 1, K)[None, :, None]
    lie = np.array([0, .12, -1.]); way = lie-(n @ lie)[:, None]*n+rng.normal(0, .22, r.shape); way /= np.maximum(np.linalg.norm(way, axis=1, keepdims=True), 1e-6); long = length*rng.uniform(.55, 1.15, (len(r), 1, 1)); out = min(1., .75/(1+length))
    path = r[:, None]-n[:, None]*.01+long*(way[:, None]*(1-.55*out)*u+n[:, None]*(out*u-.45*out*u*u)); return dull(ribbons)(path, .0105*rng.uniform(.8, 1.25, len(r)), shades(np.asarray(color), len(r), rng))


def hair(clay, mesh, color, o=(0, 0, EYES), *, length=36., part=-1.9, volume=1., wave=.8, count=95000, seed=3, sweep=.45, bun=None, loose=1., locks=(), sheets=(), streaks=0., over=("skin",)):
    """Parted hair that falls over the shoulders, or goes up into a `bun`. `sweep` is how far it goes back off the face, 0 to 1,
    `locks` are drawn by hand, each a line of [x, y, z, radius] from root to tip, and `sheets` are strands laid side by side
    between drawn lines. `streaks` sets lighter and darker strands apart, as a drawing does. `o` is where the pupils' middle is."""
    rng = np.random.default_rng(seed); o = np.asarray(o, float); p = mesh[0]; root = np.linspace(0, 1, 26)[None, :, None]
    def drawn(path, wide, tone):                                         # with what was drawn by hand
        for more in ((*locked(locks, rng), None) if locks else None, *((a, b, c*float(q.get("tone", 1))) for q in sheets for a, b, c in [sheet(q, rng)])):
            if more: tone = np.concatenate((tone, np.ones(len(more[0])) if more[2] is None else (1+(more[2]-1)*max(streaks, .25)))); path, wide = np.concatenate((path, more[0])), np.concatenate((wide, more[1]))
        return path, wide, tone
    if bun or not length:
        path, wide, tone = updo(clay, mesh, o, rng, bun, part=part, volume=volume, count=int(count*.7), sweep=sweep, loose=loose, streaks=streaks) if bun else (np.zeros((0, 26, 3)), np.zeros(0), np.zeros(0))
        path, wide, tone = drawn(path, wide, tone); path = clear(clay, path, .04, over); return ribbons(path, wide*rng.uniform(.012, .017, len(path)), (shades(color, len(path), rng)*tone[:, None])[:, None]*(.78+.32*root))
    head = lambda q: (above_line(q-o) > 0) & (q[:, 2] > o[2]-7) & (np.abs(q[:, 0]) < 7.4)
    g, out = scatter(mesh, 1100, rng, head); q = g-o
    split = part*np.clip((5-q[:, 1])/12, 0, 1); side = np.tanh((q[:, 0]-split)/.35); front = np.clip((-q[:, 1]-1)/7, 0, 1); back = np.clip((q[:, 1]+3)/9, 0, 1); top = np.clip((q[:, 2]-2)/8, 0, 1)
    away = np.stack((side*(1-.6*back), .15+(.75*sweep)*front+.6*back, .30*front-.35*back), 1); way = norm(away-(away*out).sum(1, keepdims=True)*out)
    close = np.clip((14-length)/8, 0, 1)                                 # short cuts are shorter still at the sides and back
    long = length*(1-.08*front)*rng.uniform(.94, 1.03, len(q))*(.82+.18*top)*(1-close*.72*np.clip((4.2-q[:, 2])/4.5, 0, 1)); short = np.clip(length/22, .16, 1); lift = volume*(.35+.85*top+.45*front*top+.25*rng.random(len(q)))*short
    sides = np.where(side == 0, 1, np.sign(side))
    fore = np.where(q[:, 1] < .5, -.75, .6)
    def comb(r, u):                                                      # carry it round the face, then let it hang
        r = r-o; near = np.clip((-r[:, 1]-1.5)/3, 0, 1)*np.clip((8.2-np.abs(r[:, 0]))/3, 0, 1)*np.clip((7.5-r[:, 2])/3, 0, 1)*(r[:, 2] > -15); low = np.clip((-10-r[:, 2])/4, 0, 1); return np.stack((sides*near*(.35+.55*sweep), near*(.15+.6*sweep)+.05*(1-u), 0*u*near), 1)+low[:, None]*np.stack((-np.sign(r[:, 0])*np.clip((np.abs(r[:, 0])-7.5)/2.5, 0, 1.2), fore*np.clip((np.where(fore > 0, 5.5, 5)-r[:, 1]*np.sign(fore))/3, 0, 1), 0*low-.55), 1)      # at the shoulder it slips to the chest or down the back
    guides = fall(clay, list(over), g, out, way, long, lift=lift, comb=comb, weight=.24)
    r, n = scatter(mesh, count, rng, head); edge = above_line(r-o); keep = rng.random(len(r)) < np.clip(.35+edge/.9, 0, 1); r = r[keep]; edge = edge[keep]
    path = follow(guides, r, rng, wave=wave, clump=.6, frizz=.14, middle=o[:2]); baby = edge < .35
    path = cut(path, np.where(baby & (rng.random(len(r)) < .5), rng.uniform(.06, .3, len(r)), rng.uniform(.86, 1, len(r))))
    wide = np.where(baby, .7, 1)
    path, wide, tone = drawn(path, wide, np.ones(len(path)))
    path = clear(clay, path, .04, over); c = (shades(color, len(path), rng)*tone[:, None])[:, None]*(.72+.42*root)
    return ribbons(path, wide*rng.uniform(.010, .015, len(path)), c)


def locked(lines, rng, *, count=2600, twist=.8, points=26):
    """Strands along drawn locks. A lock is [[x, y, z, radius], ...] from root to tip, a little twisted and thin at its end."""
    out, wide = [], []
    for line in lines:
        q = smooth_line(np.array([[*p, *([.5] if len(p) < 4 else [])] for p in line], float), 12); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q[:, :3], axis=0), axis=1))]; u = np.linspace(0, 1, points)
        r = np.interp(u, s/s[-1], q[:, 3]); n = max(12, int(count*min(1.6, (q[:, 3].max()/.6)**1.5))); long = rng.uniform(.86, 1.03, n); at = np.clip(u[None]*long[:, None], 0, 1); mid = np.stack([np.interp(at, s/s[-1], q[:, k]) for k in range(3)], -1)
        d = np.gradient(np.stack([np.interp(u, s/s[-1], q[:, k]) for k in range(3)], -1), axis=0); d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9); a = np.empty_like(d); a[0] = np.cross(d[0], [.3, .5, .81]); a[0] /= np.linalg.norm(a[0])
        for k in range(1, points): a[k] = a[k-1]-d[k]*(a[k-1] @ d[k]); a[k] /= np.linalg.norm(a[k])
        b = np.cross(d, a); turn = rng.uniform(0, 6.283, (n, 1))+twist*6.283*u[None]*s[-1]/30; far = np.sqrt(rng.random((n, 1)))*(1+.22*np.sin(3*turn[:, :1]+1))*r[None]; stray = np.cumsum(rng.normal(0, .02, (n, points, 3)), 1)*np.clip(r.max(), .1, .6)*u[None, :, None]
        out.append(mid+(far*np.cos(turn))[..., None]*a[None]+(far*np.sin(turn)*.62)[..., None]*b[None]+stray); wide.append(rng.uniform(.8, 1.25, n))
    return np.concatenate(out), np.concatenate(wide)


def streaked(x, seed=0.):
    """Lighter and darker lines side by side, never quite the same: about 1, for a place `x` across the hair."""
    line = lambda f, sharp, k: np.maximum(np.sin(x*f+k*seed+1.9*np.sin(x*f*.23+seed+k)), 0)**sharp
    return 1+.20*np.sin(x*3+seed)+.07*np.sin(x*29+seed*5)+.75*line(7.3, 16, 2)+.45*line(13.1, 12, 5)-.38*line(5.7, 7, 3)


def sheet(q, rng, *, points=26):
    """Strands laid side by side between lines drawn from root to tip, one line alone being a wisp. `bulge` rounds the middle up off `out`."""
    from scipy.interpolate import CubicSpline
    u = np.linspace(0, 1, points); lines = []
    for l in q["lines"]:
        a = smooth_line(np.array(l, float), 12); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(a, axis=0), axis=1))]; lines.append(np.stack([np.interp(u*s[-1], s, a[:, k]) for k in range(3)], -1))
    lines = np.array(lines); seed = float(rng.uniform(0, 6.283)); length = np.linalg.norm(np.diff(lines[0], axis=0), axis=1).sum()
    if len(lines) == 1:
        r = float(q.get("wide", .14)); n = max(24, int(900*r)); a = rng.uniform(0, 6.283, (n, 1, 1)); far = np.sqrt(rng.random((n, 1, 1)))*r*np.interp(u, [0, .3, 1], [.8, 1, .12])[None, :, None]; t = np.gradient(lines[0], axis=0); x = np.cross(t, [.3, .5, .81]); x /= np.linalg.norm(x, axis=1, keepdims=True); y = np.cross(t, x); y /= np.linalg.norm(y, axis=1, keepdims=True)
        return lines[0][None]+far*(np.cos(a)*x+np.sin(a)*y), rng.uniform(.8, 1.2, n), np.full(n, 1.35)
    across = np.linalg.norm(np.diff(lines, axis=0), axis=2).sum(0).max(); n = int(q.get("count", 620*across)); v = np.sort(rng.uniform(-1, 1, n)); at = CubicSpline(np.linspace(-1, 1, len(lines)), lines, bc_type="natural")(v) if len(lines) > 2 else lines[0]+(lines[1]-lines[0])*(v[:, None, None]*.5+.5)
    t = np.gradient(at, axis=1); wide = np.broadcast_to(lines[-1]-lines[0], at.shape); up = np.cross(t, wide); up /= np.maximum(np.linalg.norm(up, axis=2, keepdims=True), 1e-9); up *= np.sign((up*(at-np.asarray(q["middle"], float))).sum(2, keepdims=True)); full = np.sin(np.pi*np.clip(u*.9+.05, 0, 1))[None, :, None]
    lift = float(q.get("bulge", .3))*(1-v**2)[:, None, None]*full+rng.uniform(-.12, .04, (n, 1, 1))*full; rows = .10*np.sin(v*across*2.1+seed)[:, None, None]*full
    long = rng.uniform(.90, 1.02, n)[:, None]*u[None]; path = at+up*(lift+rows); path = path+(rng.normal(0, .05, (n, 1, 3))*u[None, :, None]); k = np.clip(long*(points-1), 0, points-1.001); i = k.astype(int); f = (k-i)[..., None]; row = np.arange(n)[:, None]
    return path[row, i]*(1-f)+path[row, i+1]*f, rng.uniform(.8, 1.25, n), np.clip(streaked(v*across*.5, seed)+.60*np.abs(v)**14, .35, 2)


def updo(clay, mesh, o, rng, bun, *, part=-1.9, volume=1., count=60000, sweep=.45, loose=1., points=26, streaks=0.):
    """Hair combed over the skull from the hairline to a loose bun at [x, y, z, size], or to several, each strand to the nearest, with curls that got away."""
    bun = [bun] if np.ndim(bun[0]) == 0 else bun
    C = np.array([0, .2, 2.6]); balls = np.array([b[:3] for b in bun], float)-o; head = lambda q: (above_line(q-o) > 0) & (q[:, 2] > o[2]-7) & (np.abs(q[:, 0]) < 7.4); u = np.linspace(0, 1, points)
    skull = mesh[0]-o; skull = skull[(skull[:, 2] > -9) & (np.linalg.norm(skull*[1, .8, .9], axis=1) < 13)]; d = norm(skull-C); tree = cKDTree(d); far_ = np.linalg.norm(skull-C, axis=1); out = lambda d: (lambda e, k: (far_[k]/(e+.01)).sum(-1)/(1/(e+.01)).sum(-1))(*tree.query(d, 4, workers=-1))
    r, _ = scatter(mesh, count, rng, head); q = r-o; edge = above_line(q); keep = rng.random(len(q)) < np.clip(.4+edge/.8, 0, 1); q = q[keep]; e = norm(q-C); own = (e @ norm(balls-C).T).argmax(1); t = norm(balls-C)[own]; R = np.array([float(b[3]) for b in bun])[own][:, None]; side = np.tanh((q[:, 0]-part*np.clip((5-q[:, 1])/12, 0, 1))/.3); front = np.clip((-q[:, 1]-1.)/5, 0, 1); high = np.clip((q[:, 2]-3)/4, 0, 1)
    w = np.arccos(np.clip((e*t).sum(1), -1, .9999))[:, None]; v = u[None]; way = np.sin((1-v)*w)[..., None]*e[:, None]+np.sin(v*w)[..., None]*t[:, None]; way = way/np.sin(w)[..., None]
    bow = (front*(1-sweep*.6))[:, None]*np.sin(np.pi*v**.75); way = norm(way+bow[..., None]*np.stack((side*.80, -.14+0*side, -.62*high), 1)[:, None]+(np.sin(np.pi*v)*np.clip((-q[:, 2]-1)/4, 0, 1)[:, None]*.10)[..., None]*np.stack((0*side, 1+0*side, 0*side), 1)[:, None])      # off the forehead to each side, then back
    around = np.arctan2((e*np.cross(t, [1, 0, 0])).sum(1), (e*norm(np.cross(np.cross(t, [1, 0, 0]), t))).sum(1)); ridge = .5+.5*np.sin(around*23+2.2*np.sin(around*5+1)); lift = volume*(.10+(.34+.42*ridge+.75*high+.35*front*high)[:, None]*np.sin(np.pi*np.clip(v, 0, 1)**.7)+.12*rng.random((len(q), 1)))
    near = np.clip((v-.93)/.07, 0, 1); far = out(way.reshape(-1, 3)).reshape(way.shape[:2])+lift; combed = C+way*far[..., None]+t[:, None]*(near*R*.35)[..., None]; clump = .5*np.sin(around*61+3*np.sin(around*17)); combed += np.cross(way, t[:, None])*(clump[:, None]*.35*np.sin(np.pi*v))[..., None]
    # the bun: thick locks wound round it every which way, and a few tips that stick out
    coils = []; curls = []; N = 26
    for ball, R, k in ((np.array(b[:3], float)-o, float(b[3]), k) for b in bun for k in range(N)):
        z = 1-2*(k*7 % N+.5)/N; a = 2.399*k; ax = norm(np.array([np.sqrt(1-z*z)*np.cos(a), np.sqrt(1-z*z)*np.sin(a), z])+.25*rng.normal(size=3)); e1 = norm(np.cross(ax, [.31, .2, .93])); e2 = np.cross(ax, e1); size = R*rng.uniform(.55, .80); mid = ball+R*rng.normal(0, .20, 3)*[1.25, .8, .9]+ax*R*rng.uniform(-.25, .25); th = rng.uniform(0, 6.283)+np.linspace(0, rng.uniform(3.6, 6.2), 9); wide = R*rng.uniform(.17, .29)
        line = mid+size*(np.cos(th)[:, None]*e1+np.sin(th)[:, None]*e2)*np.linspace(1, rng.uniform(.75, 1.15), 9)[:, None]; thick = wide*np.interp(np.linspace(0, 1, 9), [0, .2, .8, 1], [.5, 1, .9, .35]); coils.append(np.column_stack((line+o, thick)))
    for ball, R, k in ((np.array(b[:3], float)-o, float(b[3]), k) for i, b in enumerate(bun) for k in range(20 if i else 20+int(14*loose))):                                                  # what got away: off the bun, the nape and the temples
        if k < 20: d0 = norm(rng.normal(size=3)+[0, .35, .25]); a = ball+d0*R*rng.uniform(.75, .95); go = norm(d0+.9*rng.normal(size=3)); long = R*rng.uniform(.45, 1.35)
        else: f = (-1)**k; a = np.array([f*rng.uniform(1, 5), 7.6, -5.2+rng.uniform(0, 1.5)]) if k % 7 < 4 else np.array([f*7.0, -2.2+rng.uniform(-1.2, 1), 1.+rng.uniform(-1, 1.5)]); a = C+norm(a-C)*(out(norm(a-C)[None])[0]+.1); go = norm([f*.4, .25 if k % 7 < 4 else -.25, -1.]); long = rng.uniform(3, 6.5)*loose**.4
        bend = norm(np.cross(go, rng.normal(size=3))); turn = rng.uniform(1.2, 3.0); w = np.linspace(0, 1, 7)[:, None]; line = a+go*long*np.sin(w*turn*.8)/turn*1.3+bend*long*(1-np.cos(w*turn))/turn*.8; curls.append(np.column_stack((line+o, np.interp(w[:, 0], [0, .3, 1], [.13, .16, .03]))))
    wound, thick = locked(coils, rng, count=1500, twist=1.2, points=points); fine, thin = locked(curls, rng, count=420, points=points)
    if streaks:                                                          # drawn hair: each bun is a few smooth petals that rise from the tie and turn in at a dark heart
        wound, thick, bright = [], [], []
        for b in bun:
            ball, R = np.array(b[:3], float)-o, float(b[3])*1.12; t_ = norm(ball-C-[0, 0, 1.5]); x = norm(np.cross(t_, [.2, .1, 1])); y = np.cross(t_, x); K = 7
            for k in range(K):
                n = int(2100*(R/4)**1.4); v = np.sort(rng.uniform(-1, 1, n))[:, None]; turn = rng.uniform(.5, 1.); a = 6.283*k/K+rng.uniform(-.25, .25); wide_ = rng.uniform(.62, .82); big = R*rng.uniform(.92, 1.10); w = np.linspace(0, 1, points)[None]; w = w*rng.uniform(.94, 1.0, (n, 1)); al = .55+w*rng.uniform(1.75, 2.15)
                f = a+v*wide_*np.sin(np.clip(al, .3, 2.6))**.35+turn*w; rad = big*(1+.10*np.sin(np.pi*w)-.26*v*v-.42*np.clip((w-.72)/.28, 0, 1)**1.6+.03*np.sin(v*9+k)+rng.uniform(-.05, .012, (n, 1))); d = -np.cos(al)[..., None]*t_+np.sin(al)[..., None]*(np.cos(f)[..., None]*x+np.sin(f)[..., None]*y)
                wound.append(ball+o+d*rad[..., None]*[1.08, 1, .96]); thick.append(rng.uniform(.9, 1.3, n)); bright.append(np.clip(streaked(v[:, 0]*R*.8, k*1.7)*(1-.35*(1-np.abs(v[:, 0]))**2)+.55*np.abs(v[:, 0])**12, .35, 2))
        wound, thick, bright = (np.concatenate(z) for z in (wound, thick, bright))
    else: bright = np.ones(len(wound))
    tone = np.concatenate((1+.55*(streaked(around*4.2)-1), bright, np.full(len(fine), 1.5))); return np.concatenate((combed+o, wound, fine)), np.concatenate((np.where(edge[keep] < .3, .7, 1), thick, thin*.9)), 1+(tone-1)*streaks


def clear(clay, path, gap, parts=("skin",)):
    """Push strands out of the body."""
    q = path.reshape(-1, 3).copy(); K = path.shape[1]; free = np.tile(np.arange(K) > 1, len(path))
    for part in parts:
        d = clay.distance(part, q, 1.5); m = np.flatnonzero((d < gap) & free)
        if len(m): n, far = slope(clay, part, q[m].astype("f4")); q[m] += n*(gap-far)[:, None]
    return q.reshape(path.shape)


def dull(make):
    """Brows and lashes hardly glint."""
    def own(*a, **k): f = make(*a, **k); f.surface[:, 5] = -11.4; return f
    return own


def brows(clay, color, o=(0, 0, EYES), seed=5, count=600, thick=1., volume=1.):
    rng = np.random.default_rng(seed); path, tone = [], []; o = np.asarray(o, float); K = 9; u = np.linspace(0, 1, K)
    for s in (-1, 1):
        t = np.sort(rng.beta(1.05, 1.1, count)); mid = np.stack((np.interp(t, [0, .3, .62, 1], [1.3, 2.5, 3.8, 5.3]), np.interp(t, [0, .3, .62, 1], [1.32, 1.68, 1.98, 1.2])), 1); wide = thick*np.interp(t, [0, .12, .5, .8, 1], [.24, .37, .30, .18, .06])*volume; mid[:, 1] -= .1*(thick-1)*2
        v = np.clip(rng.normal(0, .5, count), -1, 1); root = mid+np.stack((-.12*v, v*wide), 1); a = np.radians(np.interp(t, [0, .15, .5, 1], [78, 50, 20, -16])-22*v*np.interp(t, [0, .3, 1], [.3, 1, .6])+rng.normal(0, 7, count)); long = np.interp(t, [0, .3, .8, 1], [.62, .85, .75, .5])*rng.uniform(.7, 1.1, count)
        bend = np.radians(rng.normal(-24, 8, count))[:, None]*u; ang = a[:, None]+bend; step = np.stack((np.cos(ang), np.sin(ang)), -1)*(long/(K-1))[:, None, None]; q = root[:, None]+np.cumsum(step, 1)-step[:, :1]
        hit = clay.snap("skin", FRONT, np.column_stack((q[..., 0].ravel()*s+o[0], q[..., 1].ravel()+o[2]))); n, _ = slope(clay, "skin", hit); rise = (.012+.085*np.sin(np.pi*np.clip(u*.8, 0, 1))[None]*rng.uniform(.5, 1.3, (count, 1))).ravel(); path.append((hit+n*rise[:, None]).reshape(count, K, 3)); tone.append(shades(color, count, rng))
    return dull(ribbons)(np.concatenate(path), .0115, np.concatenate(tone), taper=(.8, 1, .7, .15))


FRONT = tuple(np.array(v, float) for v in ((0, 1, 0), (1, 0, 0), (0, 0, 1)))


def lashes(clay, color, o=(0, 0, EYES), seed=7, long=1.):
    rng = np.random.default_rng(seed); out = []; wide = []; scale = long; o = np.asarray(o, float); K = 10; u = np.linspace(0, 1, K)[None, :, None]; E = np.array(EYE)
    for s in (-1, 1):
        for line, n, long, up, lift in ((E[1:7], 230, .78, 1, .035), (np.vstack((E[6:], E[:1]))[::-1], 90, .32, -1, -.03)):
            t = np.sort(rng.random(n)); x = np.interp(t, np.linspace(0, 1, len(line)), line[:, 0]); z = np.interp(t, np.linspace(0, 1, len(line)), line[:, 1])+lift+rng.uniform(0, .05, n)*up
            hit = clay.snap("skin", FRONT, np.column_stack((x*s+o[0], z+o[2]))); l = long*np.interp(t, [0, .25, .7, 1], [.45, .8, 1.1, .85])*rng.uniform(.72, 1.1, n)*scale
            fan = (x-3.0)/1.4*.62+rng.normal(0, .10, n); fan += .4*(np.round(fan*14)/14-fan); d = norm(np.stack((s*fan, np.full(n, -1.), np.full(n, -.12 if up > 0 else -.35)), 1)); curve = np.stack((0*l, .18*l, up*np.where(up > 0, .78, .25)*l), 1)
            q = hit[:, None]+d[:, None]*l[:, None, None]*u+curve[:, None]*u**2.2; out.append(q); wide.append(np.full(n, .0145 if up > 0 else .010))
    q = np.concatenate(out); return dull(ribbons)(q, np.concatenate(wide), shades(np.asarray(color)*.16, len(q), rng), taper=(1, .95, .6, .08))


def spots(p, m, o=(0, 0, EYES)):
    """Places on a face that anybody can point at in a picture, found on the finished skin `p`. Left and right are the person's own."""
    q = np.asarray(p, float)-np.asarray(o, float); q = q[(q[:, 2] > -13) & (q[:, 2] < 9)]; g = m["smile"]; w = g**.35 if parted(m) else 0; mix = lambda a, b: (np.asarray(a, float)*(1-g)+np.asarray(b, float)*g)
    def front(x, z, r=.22): k = q[(np.abs(q[:, 0]-x) < r) & (np.abs(q[:, 2]-z) < r) & (q[:, 1] < 0)]; return [x, k[:, 1].min(), z]
    mid = q[np.abs(q[:, 0]) < .2]; most = lambda k, way: [0, *k[(k @ np.array(way, float)).argmax()][1:]]; zone = lambda a, b: mid[(mid[:, 2] > a) & (mid[:, 2] < b) & (mid[:, 1] < 0)]
    ball = lambda x, z: [x, -7.0-np.sqrt(max(1.42**2-(x-3.12)**2-z*z, .05)), z]; big = m.get("ears", 1)
    one = {"eye inner": ball(1.80, -.12), "eye outer": ball(4.52, .25), "eye top": ball(3.05, .37), "eye bottom": ball(3.15, -.49), "brow inner": front(1.3, 1.4), "brow peak": front(3.8, 1.92), "brow outer": front(5.25, 1.22), "nose side": front(1.5, -3.75),
           "mouth corner": front(*mix([2.45, float(lowered(-6.42))], [3.05, float(lowered(-5.76))])), "ear top": [6.05+.37*big, .35+1.9*big, -1.75+3.03*big], "ear bottom": [6.05+.46*big, .35+.04*big, -1.75-2.93*big]}
    out = {f"{s} {n}": [k*v[0], v[1], v[2]] for n, v in one.items() for s, k in (("left", 1), ("right", -1))}; nose = zone(-5, -2)
    out |= {"forehead": front(0, 4.6), "nose top": most(zone(-.8, 1.6), [0, 1, 0]), "nose tip": most(nose, [0, -1, 0]), "nose base": front(0, -4.45), "lip top": front(0, float(lowered(mix(-5.84, -5.68)))), "lip bottom": front(0, float(lowered(mix(-7.67, -7.95)))), "chin": most((lambda k: k[k[:, 1] < -6.5])(zone(-13, -9)), [0, -.45, -.9])}
    if w: out |= {"mouth top": front(0, -6.6+.18*g), "mouth bottom": front(0, -6.66-.56*g)}; out["mouth top"][1] = out["mouth bottom"][1] = min(out["lip top"][1], out["lip bottom"][1])+.35
    return {n: np.array(v)+o for n, v in out.items()}
