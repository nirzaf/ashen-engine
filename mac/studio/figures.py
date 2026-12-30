"""The guide from a picture to a living figure. One command does all of it:

    ./run.sh agent bring fox.png

Every run goes as far as it can and answers the same way: `look` is a sheet to look at,
`do` is the one thing to do and `next` is the line to run. Keep going until `ready`.

The engine drafts the joints, measures how wide each limb is and works out what is in
front. An agent only says where a joint is when the draft has it wrong."""
from contextlib import suppress
from functools import lru_cache, partial, reduce
import json
from pathlib import Path
import re
import shlex
import sys
from zipfile import is_zipfile

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import binary_dilation, binary_erosion, binary_opening, distance_transform_edt, gaussian_filter, label, map_coordinates
from scipy.spatial import cKDTree

from .bring import bring, cut_out, part_from
from .crew import each, hands
from .once import reads
from .pictures import kept, opened
from .schema import Problem
from .shared import alone, font, local, put, read, said, slug

ROOT = Path(__file__).resolve().parents[2]
HOME, SHIPPED = ROOT/"takes/figures", ROOT/"examples/figures"
NAME = r"^[a-z0-9][a-z0-9_-]{0,39}$"
MOST = 1400                                       # pixels along the longer side of a working copy
HERE = sys.platform == "linux"                    # what was tried on Linux only. A Mac reads and draws a picture as before

# Where joints usually are: x across and y down in heights of the figure, then how wide. `near` is in widths of the trunk.
_ARM = lambda s: [(.10*s, .23, .032), (.14*s, .37, .027), (.16*s, .48, .022), (.165*s, .53, .024)]
_LEG = lambda s: [(.05*s, .55, .052), (.055*s, .74, .036), (.06*s, .94, .025), (.07*s, .975, .025)]
KINDS = {
    "person": {"body": dict(points=[(0, .53, .085), (0, .42, .072), (0, .27, .09)], flat=.66),
               "head": dict(on="body", points=[(0, .175, .035), (0, .08, .065)]),
               "right_arm": dict(on="body", points=_ARM(-1)), "left_arm": dict(on="body", points=_ARM(1)),
               "right_leg": dict(on="body", points=_LEG(-1)), "left_leg": dict(on="body", points=_LEG(1))},
    "animal": {"body": dict(points=[(.24, .42, .15), (0, .45, .15), (-.22, .42, .16)], flat=.8),
               "head": dict(on="body", points=[(-.27, .32, .10), (-.36, .16, .12), (-.45, .22, .06)]),
               "front_leg": dict(on="body", near=.5, points=[(-.22, .55, .06), (-.23, .78, .04), (-.23, .96, .04)]),
               "back_leg": dict(on="body", near=.5, points=[(.24, .52, .08), (.27, .76, .04), (.25, .96, .04)]),
               "far_front_leg": dict(on="body", near=-.5, points=[(-.15, .55, .055), (-.14, .78, .04), (-.14, .96, .04)]),
               "far_back_leg": dict(on="body", near=-.5, points=[(.17, .52, .08), (.18, .76, .04), (.17, .96, .04)]),
               "tail": dict(on="body", points=[(.33, .36, .04), (.42, .34, .03), (.48, .30, .02)])},
    "thing": {"body": dict(points=[(0, .85, .2), (0, .5, .2), (0, .15, .2)])},
}
ROOM = r"OUT_OF_MEMORY|cannot create (buffer|framebuffer|renderbuffer|texture)|framebuffer is not complete"      # what OpenGL and moderngl say on a full card
OPTIONS = ("points", "on", "near", "behind", "flat", "like", "shift", "back")
INK = ("#ff5a5f", "#ffd166", "#4dd599", "#4cc9f0", "#c77dff", "#ff9f1c", "#a0e426", "#ff70a6", "#72ddf7", "#f4f1de")


# ---- finding the figure -----------------------------------------------------------------
def rim_of(h, w):
    """The edge of a picture, where a figure seldom is."""
    rim = np.zeros((h, w), bool); e = max(2, round(.03*h)); rim[:e] = rim[:, :e] = rim[:, -e:] = True; return rim


def unlike(image, rim):
    """What differs clearly from a plain backdrop, wherever it is, what is backdrop beyond doubt, and all that looks like it, a shadow
    on it included. None where it is not plain. A head has other colours than the body and lies nearer to the rim. A shadow is the backdrop made darker and does not count."""
    h, w = rim.shape; y, x = np.mgrid[:h, :w]; q = np.stack((x.ravel()/w, y.ravel()/h), 1); M = np.column_stack((np.ones(len(q)), q, q**2, q[:, :1]*q[:, 1:])); a = image.reshape(-1, 3); edge = rim.ravel()
    back = M @ np.linalg.lstsq(M[edge], a[edge], rcond=None)[0]; off = np.abs(a-back).max(1); noise = np.sort(off[edge])[int(.93*edge.sum())]
    if noise > .06: return None
    part = a/np.maximum(back, .02); shade = (part.mean(1) > .35) & (part.mean(1) < 1) & (np.ptp(part, axis=1) < .1); bare = (off < max(.03, noise)).reshape(h, w); name, _ = label(bare | rim)
    return binary_opening(((off > max(.12, 2.5*noise)) & ~shade).reshape(h, w)) & ~rim, bare & np.isin(name, np.unique(name[rim])), bare, shade.reshape(h, w)


def trimmed(mask, clear, parts):
    """A cut-out put right by a plain backdrop: with all that differs from it and touches the figure, without the backdrop between the limbs."""
    if clear is None: return mask
    more, bare, plain, shade = clear; name, _ = label(more | (mask > .5)); more = more & np.isin(name, np.unique(name[mask > .5]))
    core = cover(mask.shape, {n: dict(q, points=[[*c[:2], .35*c[2]] for c in q["points"]]) for n, q in parts.items()}) < 0
    way, _ = label(bare | plain | shade & (cover(mask.shape, parts) > 0)); inner, n = label(plain & ~bare)      # a shadow at the feet shuts in the backdrop between the legs, where no limb runs
    if n: size, held = (np.bincount(inner[m], minlength=n+1) for m in (inner > 0, (inner > 0) & core)); out = np.isin(inner, np.unique(inner[(inner > 0) & np.isin(way, np.unique(way[bare]))])) & (held < .25*size)[inner]; bare = bare | out & (inner > 0)
    if (bare & core).sum() > .05*core.sum(): bare = bare & (cover(mask.shape, parts) > 0)      # clothes in the colour of the backdrop: believe the limbs
    return np.where(bare, 0, np.maximum(mask, gaussian_filter(more.astype(float), .8)))


def outline(rgba):
    """The figure before anybody has said where it is: what differs from the rim of the picture, around its middle."""
    if rgba[..., 3].min() < .5: return rgba[..., 3]
    tall, wide = rgba.shape[:2]; k = max(1, round(tall/260)); small = np.stack([gaussian_filter(rgba[..., c], k*.6)[::k, ::k] for c in range(3)], -1); h, w = small.shape[:2]
    y, x = np.mgrid[:h, :w]; feature = np.concatenate((small, np.stack((x, y), -1)/h*.35), -1); rim = rim_of(h, w)
    d = cKDTree(feature[rim]).query(feature.reshape(-1, 5), 5, workers=hands())[0].mean(1).reshape(h, w)
    middle = np.exp(-(((x-w/2)/(.33*w))**2+((y-h*.52)/(.42*h))**2)**2); score = d*(.25+.75*middle); v = np.sort(score.ravel()); c = np.cumsum(v); n = np.arange(1, len(v)+1)
    split = v[np.argmax(n[:-1]*(n[-1]-n[:-1])*(c[:-1]/n[:-1]-(c[-1]-c[:-1])/(n[-1]-n[:-1]))**2)]; mask = score > split      # Otsu
    if HERE and (clear := unlike(small, rim)): more, _ = label(mask | clear[0]); mask |= np.isin(more, np.unique(more[mask & (middle > .5)])) & (more > 0)
    for _ in range(3):
        name, m = label(binary_opening(mask, iterations=1));
        if m == 0: break
        size = np.bincount(name.ravel(), weights=(middle*(name > 0)).ravel()); body = binary_dilation(name == size.argmax(), iterations=2) & mask
        sure, never = binary_erosion(body, iterations=max(1, round(.012*h))), ~binary_dilation(body, iterations=round(.06*h)) | rim
        if not sure.any(): break
        mask = part_from(np.dstack((small, np.ones((h, w)))), sure, never) > .5
    name, m = label(mask); mask = name == np.bincount(name.ravel(), weights=(middle*(name > 0)).ravel()).argmax() if m else mask
    return np.asarray(Image.fromarray((mask*255).astype("u1")).resize((wide, tall), Image.BILINEAR), float)/255


def stands_out(rgba):
    """Refuse a picture with nothing in it, before any joint is placed."""
    if min(rgba.shape[:2]) < 64: raise Problem("picture", "This picture is too small to read. Use one at least 600 pixels tall")
    if rgba[..., 3].max() < .5 or (rgba[..., 3].min() >= .5 and np.ptp(gaussian_filter(rgba[::4, ::4, :3], (2, 2, 0)), axis=(0, 1)).max() < .06):
        raise Problem("picture", "Nothing stands out in this picture. Use one that shows the whole figure on a plain backdrop")


def _far(q, a, b, ra, rb):
    v = b-a; t = np.clip(((q-a) @ v)/max(v @ v, 1e-9), 0, 1); d = q-a-t[:, None]*v
    return np.sqrt((d*d).sum(1))-(ra+(rb-ra)*t)


def settle(mask, P, R, bones, loose, soft, rounds=(9, 8, 8), blurs=(.07, .03, .014), rigid=.09, ties=(), off=None):
    """Slide joints and widen limbs until their circles cover the figure and little else. Everything is in heights of the figure.
    `loose` is how far each joint may drift and `soft` how much its width may change, 0 for not at all."""
    q, m = mask; area = max(1., m.sum()); P, R = P.astype(float).copy(), np.log(R.astype(float)); P0, R0 = P.copy(), R.copy(); size = np.sqrt(300/area)
    pairs = [(a, b) for a, b in bones if a != b]+list(ties); touch = [[k for k, s in enumerate(bones) if j in s] for j in range(len(P))]; free = [(j, c) for j in range(len(P)) for c in range(3) if (loose[j] if c < 2 else soft[j]) > 0]
    fill = lambda d, blur: .5-.5*np.tanh(d/blur); far = lambda P, R: np.stack([_far(q, P[a], P[b], *np.exp(R[[a, b]])) for a, b in bones])

    def rest(P, R):
        return np.concatenate([((P-P0)/np.maximum(loose, 1e-9)[:, None]*(loose > 0)[:, None]).ravel(), (R-R0)/np.maximum(soft, 1e-9)*(soft > 0), np.concatenate([(P[b]-P[a]-P0[b]+P0[a])/rigid for a, b in pairs] or [np.zeros(0)]), [(R[b]-R[a]-R0[b]+R0[a])/.45*(soft[a] > 0)*(soft[b] > 0) for a, b in bones], off(P)/.03 if off else np.zeros(0)])
    cost = np.inf
    for n, blur in zip(rounds, blurs):
        lam = 1e-2; D = far(P, R); r = np.concatenate([(fill(D.min(0), blur)-m)*size, rest(P, R)]); cost = r @ r
        for _ in range(n):
            J = np.zeros((len(r), len(free))); order = np.sort(D, 0)[:1]
            for i, (j, c) in enumerate(free):
                A, B = P.copy(), R.copy(); e = .004 if c < 2 else .03
                if c < 2: A[j, c] += e
                else: B[j] += e
                others = np.delete(D, touch[j], 0); near = others.min(0) if len(others) else np.full(len(q), 9.)
                for k in touch[j]: a, b = bones[k]; near = np.minimum(near, _far(q, A[a], A[b], *np.exp(B[[a, b]])))
                J[:, i] = (np.concatenate([(fill(near, blur)-m)*size, rest(A, B)])-r)/e
            H, g = J.T @ J, J.T @ r
            for _ in range(5):
                s = np.linalg.solve(H+lam*np.diag(np.diag(H)+1e-6), -g); A, B = P.copy(), R.copy()
                for v, (j, c) in zip(s, free):
                    if c < 2: A[j, c] += v
                    else: B[j] += v
                B = np.clip(B, np.log(.004), np.log(.6)); E = far(A, B); t = np.concatenate([(fill(E.min(0), blur)-m)*size, rest(A, B)]); new = t @ t
                if new < cost: break
                lam *= 6
            if new >= cost: break
            done = cost-new < 1e-4*cost; P, R, D, r, cost, lam = A, B, E, t, new, lam*.3
            if done: break
    return P, np.exp(R), cost


def missing(far, tall, corner, p):
    """How far from the figure each point is."""
    return map_coordinates(far, ((p*tall+corner)[:, ::-1]+.5).T, order=1, mode="nearest")


class Frame:
    """The figure's own measure: heights of the figure, from the middle of its top edge."""

    def __init__(self, mask, box=None):
        y, x = np.nonzero(mask > .5)
        if len(y) < 200: raise Problem("picture", "Ashen cannot tell the figure from its background. Pass a picture with a plain or transparent background")
        self.top, bottom = (y.min(), y.max()+1); self.left, self.right = x.min(), x.max()+1; self.H = float(bottom-self.top); mid = (y > self.top+.3*self.H) & (y < self.top+.6*self.H); self.x = float(np.median(x[mid] if mid.any() else x))
        k = max(1, self.H/66); tall, wide = mask.shape; soft = gaussian_filter(mask, k*.5); pad = .1*self.H
        v, u = np.meshgrid(np.arange(max(0, self.top-pad), min(tall, bottom+pad), k), np.arange(max(0, self.left-pad), min(wide, self.right+pad), k), indexing="ij"); v, u = v.ravel(), u.ravel()
        self.grid = (np.stack(((u+.5-self.x)/self.H, (v+.5-self.top)/self.H), 1), soft[np.minimum(v.astype(int), tall-1), np.minimum(u.astype(int), wide-1)])

        far = distance_transform_edt(np.pad(mask, 1) < .5)/self.H; self.off = partial(missing, far, self.H, np.array([self.x, self.top]))

    def into(self, p): return (np.asarray(p, float)-[self.x, self.top])/self.H
    def out(self, p): return np.asarray(p)*self.H+[self.x, self.top]


def slid(mask, bones, loose, soft, off, how, start):
    """One try, from (joints, widths) and what they are tied to."""
    return settle(mask, *start[0], bones, loose, soft, rigid=.06, ties=start[1], off=off, **how)


def joined(parts):
    """All joints of a reading in one list, and the stretches between them."""
    points, bones, at = [], [], {}
    for name, q in parts.items():
        n, k = len(q["points"]), len(points); at[name] = slice(k, k+n); points += [list(c[:3]) for c in q["points"]]; bones += [(k+i, k+i+1) for i in range(n-1)] or [(k, k)]
    return np.array(points, float), bones, at


def draft(rgba, kind):
    """A first reading of a picture nobody has read: the usual figure of its kind, slid onto this one."""
    mask = outline(rgba); f = Frame(mask); wide = (f.right-f.left)/f.H
    if HERE and f.H < 64: raise Problem("picture", f"The figure is only {f.H:.0f} pixels tall in this picture, too small to find its joints. Use one that shows it at least 600 pixels tall")
    f.mask = mask; kind = kind or ("animal" if wide > .92 else "person"); usual = KINDS[kind]; P, bones, at = joined(usual); R = P[:, 2].copy(); P = P[:, :2]; starts = []
    if kind == "person":
        poses = {"down": None, "up": [(.2, .15), (.2, 0)], "out": [(.24, .24), (.38, .24)], "hip": [(.2, .36), (.1, .46)], "front": [(.14, .38), (.02, .32)]}
        for a in poses:
            for b in poses:
                Q = P.copy()
                for arm, way, s in (("right_arm", poses[a], -1), ("left_arm", poses[b], 1)):
                    if way: k = at[arm].start;  Q[k+1], Q[k+2] = (way[0][0]*s, way[0][1]), (way[1][0]*s, way[1][1]); Q[k+3] = Q[k+2]+(Q[k+2]-Q[k+1])*.35
                starts.append((Q, R))
        for head in (.30, .42):                                        # and with the bigger heads of drawings
            for Q, _ in starts[:len(poses)**2]:
                T, W = Q.copy(), R*1.0; y = Q[:, 1]; T[:, 1] = np.where(y < .175, y*head/.175, np.where(y < .55, head+(y-.175)*(.80-head)/.375, .80+(y-.55)*.2/.45)); k = at["head"].start; T[k] = [0, head]; T[k+1] = [0, head*.55]; W *= 1.35; W[k+1] = head*.45
                for arm in ("right_arm", "left_arm"):
                    a = at[arm]; T[a] = T[a.start]+(Q[a]-Q[a.start])*.75
                starts.append((T, W))
    else:
        middle = ((f.left+f.right)/2-f.x)/f.H
        for s in (1, -1) if kind == "animal" else (1,): starts.append((P*[wide*s if kind == "animal" else 1, 1]+[middle, 0], R if kind == "animal" else np.full(len(P), wide*.4)))
    loose, soft = np.full(len(P), .16), np.full(len(P), .4); body = at["body"]; loose[body] = .08; near = lambda Q, n: body.start+int(np.hypot(*(Q[body]-Q[at[n].start]).T).argmin())
    ties = [[(near(Q, n), at[n].start) for n in usual if n != "body"] for Q, _ in starts]
    odd = lambda i: 1.3 if kind == "person" and i >= 25 else 1.          # big heads have to earn it
    tried = each(partial(slid, f.grid, bones, loose, soft, f.off, dict(rounds=(3,), blurs=(.07,))), list(zip(starts, ties))); first = sorted(range(len(starts)), key=lambda i: tried[i][2]*odd(i))[:6]
    done = each(partial(slid, f.grid, bones, loose, soft, f.off, {}), [(starts[i], ties[i]) for i in first]); P, R, _ = min(zip(done, first), key=lambda r: r[0][2]*odd(r[1]))[0]
    P = f.out(P); reading = {"kind": kind, "height": {"person": 1.7, "animal": .7, "thing": .5}[kind], "parts": {}}
    for name, k in at.items():
        reading["parts"][name] = {"points": [[round(float(x)), round(float(y))] for x, y in P[k]]}
    full = {n: dict(usual[n], points=[[*p, r*f.H] for p, r in zip(P[k], R[k])]) for n, k in at.items()}
    for i, extra in enumerate(missed(mask, full, f.H)[:4], 1): reading["parts"][f"extra_{i}"] = extra
    return reading


def cover(shape, parts):
    """How far each pixel is outside the circles of a reading, in pixels."""
    y, x = np.mgrid[:shape[0], :shape[1]]; q = np.stack((x.ravel()+.5, y.ravel()+.5), 1); P, bones, _ = joined(parts); return reduce(np.minimum, (_far(q, P[a, :2], P[b, :2], P[a, 2], P[b, 2]) for a, b in bones)).reshape(shape)      # one at a time, for a large picture with many bones fills the memory


def missed(mask, parts, H, least=.012):
    """Limbs the reading does not have: every stretch of figure outside its circles, with a line drawn through it."""
    k = max(1, round(H/220)); own = mask[::k, ::k] > .5; small = {n: dict(q, points=[[c[0]/k, c[1]/k, c[2]/k] for c in q["points"]]) for n, q in parts.items()}; h = H/k; off = cover(own.shape, small); out = []
    name, n = label(binary_opening(own & (off > .012*h), iterations=max(1, round(.012*h))))
    for i in range(1, n+1):
        m = name == i
        if m.sum() < least*own.sum(): continue
        m = binary_dilation(m, iterations=max(1, round(.012*h))) & own & (off > 0); y, x = np.nonzero(m); s = off[y, x].argmin(); far = np.full(own.shape, -1); front = np.zeros(own.shape, bool); front[y[s], x[s]] = True; d = 0
        while front.any():                                             # walk through it from where it joins the rest
            far[front] = d; d += 1; front = binary_dilation(front, np.ones((3, 3), bool)) & m & (far < 0)
        d = far.max()+1; count = int(np.clip(round(d/(.10*h))+1, 2, 5)); line = []
        for u in np.linspace(.04, .93, count):
            b = m & (np.abs(far-u*d) <= max(1, .06*d)); v, w = np.nonzero(b); line.append([round(float(w.mean()+.5)*k), round(float(v.mean()+.5)*k)])
        on = min(parts, key=lambda q: cover_at(small[q]["points"], (x[s]+.5, y[s]+.5))); out.append({"on": on, "points": line, "size": int(m.sum())})
    return [{k: v for k, v in q.items() if k != "size"} for q in sorted(out, key=lambda q: -q["size"])]


def cover_at(points, p):
    c = np.array([a[:3] for a in points], float); c = c if len(c) > 1 else np.repeat(c, 2, 0); return min(_far(np.array([p], float), a[:2], b[:2], a[2], b[2])[0] for a, b in zip(c[:-1], c[1:]))


# ---- reading --------------------------------------------------------------------------
def tidy(reading, size):
    """Every part spelled out: what it grows from, its shape, its points and a guess at how wide they are."""
    kind = reading.get("kind", "person"); usual = KINDS.get(kind)
    if usual is None: raise Problem("kind", "Choose "+", ".join(KINDS))
    parts = {}
    if not isinstance(reading.get("parts"), dict) or not reading["parts"]: raise Problem("parts", "Give at least a body, such as {\"body\": [[x, y], [x, y]]}")
    for name, q in reading["parts"].items():
        q = {"points": q} if isinstance(q, list) else dict(q); known = usual.get(name, {})
        if set(q)-set(OPTIONS): raise Problem("parts."+name, "Use "+", ".join(OPTIONS))
        for c in q.get("points", ()):
            if not isinstance(c, list) or len(c) not in (2, 3, 4) or not all(isinstance(v, (int, float)) and np.isfinite(v) for v in c): raise Problem("parts."+name, "Points are [x, y] in pixels of the picture. Add a third number to set how wide the limb is there")
        if "like" not in q and not q.get("points"): raise Problem("parts."+name, "Give it points, such as [[x, y], [x, y]]")
        parts[name] = {**{k: v for k, v in known.items() if k in ("on", "flat", "near") and "like" not in q}, **q}
    if "body" not in parts: raise Problem("parts", "One part has to be called body. Everything else grows from it")
    for name, q in parts.items():
        if name == "body": q.pop("on", None); continue
        q.setdefault("on", parts.get(q.get("like"), {}).get("on", "body"))
        if q["on"] not in parts: raise Problem(f"parts.{name}.on", "Choose "+", ".join(k for k in parts if k != name))
        if "like" in q and q["like"] not in parts: raise Problem(f"parts.{name}.like", "Choose "+", ".join(k for k in parts if k != name))
    return parts


def measure(reading, rgba):
    """A reading Brought can build: the engine measures widths off the picture and works out what lies in front."""
    parts = tidy(reading, rgba.shape); own = {n: q for n, q in parts.items() if "points" in q}; usual = KINDS[reading.get("kind", "person")]
    ys = [c[1] for q in own.values() for c in q["points"]]; tall = max(40., (max(ys)-min(ys))*1.12); given = {n: [len(c) > 2 for c in q["points"]] for n, q in own.items()}
    for name, q in own.items():
        r = [c[2] for c in usual[name]["points"]] if name in usual else [.022]; r = np.interp(np.linspace(0, 1, len(q["points"])), np.linspace(0, 1, len(r)), r)*tall
        q["points"] = [[*map(float, c[:2]), float(c[2]) if len(c) > 2 else float(v), *map(float, c[3:])] for c, v in zip(q["points"], r)]
    for name, q in own.items():                                        # a part nobody placed grows from whatever lies under its first point
        given_on = isinstance(reading["parts"][name], dict) and "on" in reading["parts"][name]
        if name == "body" or name in usual or given_on or q.get("behind"): continue
        q["on"] = min((n for n in own if n != name and (n in usual or n == "body")), key=lambda n: max(0., cover_at(own[n]["points"], q["points"][0][:2]))+(n != "body")*1e-3)
    beyond = reading.get("background", []); found = outline(rgba); clear = None
    if HERE and not beyond and rgba[..., 3].min() >= .5: clear = unlike(np.stack([gaussian_filter(rgba[..., c], .7) for c in range(3)], -1), rim_of(*rgba.shape[:2]))
    P, bones, at = joined(own); fixed = np.array([g for n in own for g in given[n]]); known = np.array([n in usual for n in own for _ in given[n]])
    y, x = (np.clip(P[:, k].astype(int), 0, rgba.shape[1-k]-1) for k in (1, 0)); found = found if (gaussian_filter(found, .01*tall)[y, x] > .3).mean() > .7 else None    # an outline that misses the joints is not the figure's
    last = 0
    for core in (.35, .5, .6, .6, .6):                                              # widths from the cut-out, a better cut-out from the widths
        mask = trimmed(cut_out(rgba, own, found, core, beyond), clear, own); f = Frame(mask); joints = np.array([c[:3] for q in own.values() for c in q["points"]])
        Q, R, _ = settle(f.grid, f.into(P[:, :2]), joints[:, 2]/f.H, bones, np.where(fixed, 0, .012), np.where(fixed, 0, np.where(known, .6, .9)), (8, 8), (.03, .012), rigid=.5); Q = f.out(Q)
        for n, k in at.items(): own[n]["points"] = [[*map(float, p), float(r*f.H), *c[3:]] for p, r, c in zip(Q[k], R[k], own[n]["points"])]
        change, last = np.abs(R/last-1).max() if np.ndim(last) else 1, R
        if change < .04: break
    mask = trimmed(cut_out(rgba, own, found, beyond=beyond), clear, own)
    trunk = np.array([c[:3] for c in own["body"]["points"]]); wide = trunk[:, 2].max(); flat = own["body"].get("flat", 1)
    for name, q in parts.items():                                      # a limb that crosses the body lies on it, or behind it
        behind = q.pop("behind", None); near = q.get("near", 0); near = near*wide if name in usual and "near" not in (reading["parts"][name] if isinstance(reading["parts"][name], dict) else {}) else near; q["near"] = near
        if name == "body" or "points" not in q or any(len(c) > 3 for c in q["points"]): continue
        for i, c in enumerate(q["points"]):
            if i == 0 and not behind: c.append(0.); continue
            inside = -min(_far(np.array([c[:2]]), a[:2], b[:2], a[2], b[2])[0] for a, b in zip(trunk[:-1], trunk[1:])) if len(trunk) > 1 else trunk[0, 2]-np.hypot(*(trunk[0, :2]-c[:2]))
            lift = flat*np.sqrt(max(0, wide**2-max(0, wide-inside)**2))+.5*c[2] if inside > -.3*c[2] else 0
            c.append((-max(lift, flat*wide*.8) if behind else max(0, lift-near) if name != "head" and q["on"] == "body" and near >= 0 else 0.))
    return {**{k: v for k, v in reading.items() if k not in ("kind", "background")}, "parts": parts, "mirror": reading.get("kind") == "animal"}, mask


def checks(reading, full, mask):
    """What to put right before building, each with the change that does it."""
    out = []; H = Frame(mask).H; own = {n: q for n, q in full["parts"].items() if "points" in q}; away, at = distance_transform_edt(mask < .5, return_indices=True)
    said = {n: (q if isinstance(q, list) else q.get("points", [])) for n, q in reading["parts"].items()}
    for name, points in said.items():
        moved, bad = [list(c) for c in points], []
        for i, c in enumerate(points):
            y, x = (int(np.clip(v, 0, n-1)) for v, n in zip((c[1], c[0]), mask.shape))
            if away[y, x] > .025*H: bad.append(i); moved[i][:2] = [int(at[1][y, x]), int(at[0][y, x])]
        if bad: out.append(dict(part=name, say=f"{name} point {', '.join(str(i+1) for i in bad)} is off the figure", set={name: moved}))
    for extra in missed(mask, own, H):
        x, y = extra["points"][-1]; n = 1
        while f"extra_{n}" in said or any(f"extra_{n}" in q["set"] for q in out): n += 1
        out.append(dict(part=f"extra_{n}", say=f"No part covers the figure around x {x}, y {y}", spot=[x, y], set={f"extra_{n}": extra}))
    for name, q in own.items():
        if not q.get("on") or q["on"] not in own: continue
        gap = cover_at(own[q["on"]]["points"], q["points"][0][:2])
        if gap > max(.6*q["points"][0][2], .02*H):
            if len(said[name]) > 1 and cover_at(own[q["on"]]["points"], q["points"][-1][:2]) < .4*gap: out.append(dict(part=name, say=f"{name} runs towards {q['on']}. Its first point goes where it joins", set={name: said[name][::-1]})); continue
            up = np.array([c[:2] for c in own[q["on"]]["points"]]); near = up[np.hypot(*(up-q["points"][0][:2]).T).argmin()]; out.append(dict(part=name, say=f"{name} starts {gap:.0f} pixels away from {q['on']}", set={name: [[round(float(v)) for v in near]]+said[name]}))
    return out


# ---- the sheet --------------------------------------------------------------------------
def chart(rgba, mask, parts, tall):
    """The picture with a ruler along its edges, the figure bright and every joint numbered."""
    h, w = rgba.shape[:2]; k = tall/h; wide = round(w*k); shown = rgba[..., :3]*(rgba[..., 3:]*.999+.001)*(.35+.65*(mask > .5))[..., None]; im = Image.fromarray((np.clip(shown, 0, 1)*255).astype("u1")).resize((wide, tall), Image.LANCZOS).convert("RGB"); d = ImageDraw.Draw(im, "RGBA")
    step = next(s for s in (10, 20, 25, 50, 100, 200, 250, 500) if max(h, w)/s <= 15)
    for v in range(step, w, step): d.line([(v*k, 0), (v*k, tall)], fill=(255, 255, 255, 46)); d.text((v*k+3, 2), str(v), font=font(15), fill=(255, 255, 255, 230), stroke_width=2, stroke_fill=(0, 0, 0, 200))
    for v in range(step, h, step): d.line([(0, v*k), (wide, v*k)], fill=(255, 255, 255, 46)); d.text((3, v*k+1), str(v), font=font(15), fill=(255, 255, 255, 230), stroke_width=2, stroke_fill=(0, 0, 0, 200))
    for i, (name, q) in enumerate(parts.items()):
        if "points" not in q: continue
        ink = INK[i % len(INK)]; c = [[v*k for v in a[:3]] for a in q["points"]]
        for x, y, r in c: d.ellipse([x-r, y-r, x+r, y+r], outline=ink+"b0", width=2)
        d.line([(x, y) for x, y, _ in c], fill=ink, width=4)
        for n, (x, y, _) in enumerate(c, 1): d.ellipse([x-9, y-9, x+9, y+9], fill=ink, outline="black"); d.text((x, y), str(n), font=font(14), fill="black", anchor="mm")
        x, y, _ = c[len(c)//2] if len(c) > 2 else c[-1]; d.text((x+13, y), name, font=font(19, name), fill=ink, stroke_width=3, stroke_fill="black", anchor="lm")
    return im


def stage(name, figure, spots, at=0., aspect="wide", duration=4.):
    """A plain set as an ordinary scene. `spots` holds one set of options for each copy."""
    h, n = figure.height, len(spots); wide = max(figure.report["width_m"], figure.report["depth_m"], .45*h)*1.35; ratio = {"wide": 16/9, "square": 1, "portrait": 9/16}[aspect]; far = float(max(h*1.32, wide*n/ratio)/2/np.tan(np.radians(12))); wide = float(wide); objects = {f"figure_{i}": {"shape": "figure", "figure": name, "material": "floor", **q, "position": [round((i-(n-1)/2)*wide+q.get("position", (0, 0, 0))[0], 4), *q.get("position", (0, 0, 0))[1:]]} for i, q in enumerate(spots)}
    return {"version": "1", "duration": duration, "aspect": aspect, "camera": {"eye": [0, round(-far, 4), round(h*.72, 4)], "target": [0, 0, round(h*.5, 4)], "fov": 24}, "light": {"direction": [-.5, -.7, .8], "power": 1.5, "ambient": .5, "fog": 0},
            "materials": {"floor": {"color": "#8f9c98", "roughness": .9}}, "objects": {"ground": {"shape": "box", "material": "floor", "position": [0, 0, -.1], "scale": [40, 40, .1]}, **objects}}


def views(name, figure, moves):
    """Four sides, then the moves, drawn by the engine itself."""
    from .render import glimpses
    from .scene import Shot
    out = []; sets = (([{"rotation": [0, 0, a], "life": 0} for a in (0, 45, 90, 180)], ("front", "turned", "side", "back"), 0), ([{"do": m, "position": (-figure.mover.at(m, .42)[1]*[1, 1, 0]).round(4).tolist()} for m in moves], moves, .42))
    for (_, words, _), im in zip(sets, glimpses((Shot(stage(name, figure, spots)), dict(at=at, size="hd", quality="film")) for spots, _, at in sets)):
        d = ImageDraw.Draw(im)
        for i, word in enumerate(words): d.text((im.width*(i+.5)/len(words), im.height-16), word, font=font(26, word), fill="white", stroke_width=3, stroke_fill="black", anchor="mb")
        out.append(im)
    return out


# ---- the one command ----------------------------------------------------------------------
def folder(name):
    if not re.fullmatch(NAME, name): raise Problem("figure", "Name figures with small letters, numbers, - and _")
    for home in (HOME, SHIPPED):
        if (home/name/"reading.json").is_file(): return home/name
    raise Problem("figure", f"No figure called {name}. Bring one in with ./run.sh agent bring PICTURE. Here now: "+(", ".join(names()) or "none"))


def names():
    return sorted({p.parent.name for home in (HOME, SHIPPED) for p in home.glob("*/reading.json")})


def load(name):
    """A figure by its name, ready for a scene."""
    folder(name)
    with alone(HOME/name):
        here = folder(name); reading = said(here/"reading.json")
        if "around" in reading and HERE: raise Problem("figure", f"{name} was made from several pictures and needs a Mac to be drawn. Export it there with ./run.sh agent export {name}, then bring the file in here")
        if "around" in reading: mended(here); return worn(str(here), tuple((here/n).stat().st_mtime_ns if (here/n).is_file() else 0 for n in ("reading.json", "worn.npz", "lean.npz", "raised.npz", "mane.npz")))
        if (saved := read(here/"built.json")).get("from") == reading: return bring(dict(saved["full"], **files(here)))
        return build(here, reading, *measure(reading, picture(here)))


@reads
@lru_cache(maxsize=4)
def worn(here, _):
    from .sides import load
    here = Path(here); return load(here, json.loads((here/"reading.json").read_text()))


def mended(here):
    """A coat that was cut off while it was written goes, so it is made again."""
    if (here/"worn.npz").is_file() and not is_zipfile(here/"worn.npz"): (here/"worn.npz").unlink()


def files(here): return {"picture": str(here/"picture.png"), "cut": str(here/"cut.png")}


def build(here, reading, full, mask):
    (here/"built.json").unlink(missing_ok=True); put(here/"cut.png", Image.fromarray((mask*255).round().astype("u1"))); put(here/"built.json", json.dumps({"from": reading, "full": full})); return bring(dict(full, **files(here)))


def picture(here):
    return np.asarray(Image.open(here/"picture.png").convert("RGBA"), float)/255


def write(file, reading):
    rows = ",\n".join(f"  {json.dumps(n)}: {json.dumps(q)}" for n, q in reading["parts"].items()); head = "".join(f" {json.dumps(k)}: {json.dumps(v)},\n" for k, v in reading.items() if k != "parts")
    put(file, "{\n"+head+" \"parts\": {\n"+rows+"\n }\n}\n")


def advance(source, change=None, kind=None, height=None, way="cli", near=None):
    """Take a picture or a figure one step further and say what comes next, as a line to run, a JSON request or an MCP call."""
    path = Path(source).expanduser(); fresh = path.is_file() or path.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp"); name = slug(path.stem, "figure"); here = HOME/name
    local(here)
    def ask(action, **q):
        if way == "mcp": return {"tool": "ashen_"+action, "arguments": q}
        if way == "call": return {"action": action, **q}
        first, *rest = q.items(); return f"./run.sh agent {action} {shlex.quote(str(first[1]))}"+"".join(f" --{k} {shlex.quote(v if isinstance(v, str) else json.dumps(v))}" for k, v in rest)
    patience = 30 if way == "mcp" else 600
    if path.is_dir() or not fresh and (HOME/source/"reading.json").is_file() and "around" in said(HOME/source/"reading.json"):
        if sys.platform == "linux": raise Problem("picture", "A figure from several pictures needs a Mac, which finds the figure in each picture by itself. Here bring in one picture at a time")
        from .sides import advance, called
        while True:
            name = called(path) if path.is_dir() else source
            with alone(local(HOME/name), patience):
                if not path.is_dir() or name == called(path): mended(HOME/name); return advance(source, name, change, height, way, ask, near=near)      # another folder of that name may have come first
    if fresh and not path.is_file(): raise Problem("picture", f"No picture at {source}")
    from . import places                                              # a whole scene becomes a place, one plain figure a figure
    whole = im = None
    if fresh:
        try: whole = opened(path).convert("RGBA")
        except Exception: raise Problem("picture", f"{path.name} is not a picture Ashen can read. Use PNG, JPEG or WebP") from None
        im = whole.copy(); im.thumbnail((MOST, MOST), Image.LANCZOS)
    elif name not in places.names() and not (here/"picture.png").is_file(): folder(name)
    with alone(here, patience), alone(places.HOME/name, patience):    # another picture of the same name waits, and then gets the next
        free = lambda: (kept((HOME, SHIPPED), name, im), kept((places.HOME, places.SHIPPED), name, places.fitted(whole))) if fresh else (name, name)
        while True:
            one, room = free()
            with alone(local(HOME/one), patience), alone(local(places.HOME/room), patience):
                if (one, room) != free(): continue                    # a picture called fox-2.png may have come first
                known = (HOME/one/"reading.json").is_file()
                try: return step(one, room, whole, im, change, kind, height, way, near, ask)
                except Exception:                                     # a new picture that cannot be read leaves nothing here
                    if HERE and fresh and not known and not (HOME/one/"reading.json").is_file():
                        (HOME/one/"picture.png").unlink(missing_ok=True)
                        with suppress(OSError): (HOME/one).rmdir()
                    raise


def step(name, room, whole, im, change, kind, height, way, near, ask):
    """The step itself, while nobody else works on this name."""
    from . import places
    fresh = whole is not None; here = HOME/name; say = lambda **q: ask("bring", picture=name, **q)
    own = here/"reading.json"; known = [p.stat().st_mtime if p.is_file() else 0 for p in (places.HOME/room/"reading.json", own)]
    if kind == "place" or not kind and (known[0] > known[1] if any(known) else not places.plain(np.asarray(whole, float)/255) if fresh else name in places.names()):     # what it was before, and a new picture says so itself
        if not fresh and not (places.HOME/name/"picture.png").is_file() and name not in places.names() and (here/"picture.png").is_file(): fresh, whole = True, Image.open(here/"picture.png")
        if height: raise Problem("height", "A place takes its scale from set eye, the metres from the floor to the camera")
        return places.advance(room, change, way, ask, whole if fresh else None, near)
    if near is not None: raise Problem("near", "Only a place, a sculpture and a figure from several pictures have a closer look")
    if not fresh and not (here/"reading.json").is_file(): shipped = folder(name); here.mkdir(parents=True, exist_ok=True); [put(here/k, (shipped/k).read_bytes()) for k in ("picture.png", "reading.json")]
    if fresh and not own.is_file(): stands_out(np.asarray(im, float)/255); here.mkdir(parents=True, exist_ok=True); put(here/"picture.png", im)
    rgba, file = picture(here), here/"reading.json"; new = not file.is_file() or kind and said(file).get("kind") != kind
    if kind and kind not in KINDS: raise Problem("kind", "Choose "+", ".join(KINDS))
    reading = draft(rgba, kind) if new else said(file)
    if height: reading["height"] = height
    for part, q in (change or {}).items():
        if part == "background":
            if q is None: reading.pop("background", None); continue
            if not isinstance(q, list) or not all(isinstance(c, list) and len(c) == 2 and all(isinstance(v, (int, float)) for v in c) for c in q): raise Problem("set.background", "Give points of the picture that are not the figure, such as [[x, y]]")
            reading["background"] = reading.get("background", [])+q
        elif q is None: reading["parts"].pop(part, None)
        elif isinstance(q, dict) and isinstance(reading["parts"].get(part), dict): reading["parts"][part] = {k: v for k, v in {**reading["parts"][part], **q}.items() if v is not None}
        elif isinstance(q, list) and isinstance(reading["parts"].get(part), dict): reading["parts"][part] = {**reading["parts"][part], "points": q}
        else: reading["parts"][part] = q
    try: full, mask = measure(reading, rgba)
    except ValueError as exc:
        if not HERE or not new or change or isinstance(exc, Problem): raise          # who sent points can put them right
        raise Problem("picture", "Ashen cannot tell the figure from its background. Pass a picture with a plain or transparent background") from None
    write(file, reading); points = {n: q if isinstance(q, list) else q.get("points", q) for n, q in reading["parts"].items()}; sheet = here/"sheet.png"
    tall = int(np.ptp(np.where(mask.max(1) > .5)[0])) if mask.max() > .5 else 0; soft = f" The figure is only {tall} pixels tall in this picture, so it will look soft up close. A larger picture makes it sharper." if tall < 400 else ""
    answer = dict(figure=name, look=str(sheet), kind=reading["kind"], points=points); example = next((n for n in points if n != "body"), "body")
    if new:
        put(sheet, chart(rgba, mask, full["parts"], 1100)); other = " or ".join(k for k in KINDS if k != reading["kind"])
        return dict(step="1 of 3: check the joints", do=f"Look at the sheet. Every numbered dot is a joint the engine placed on this {reading['kind']}, and the ruler gives pixels. For each part that sits wrong, send its points again with `change`, null to remove it. Rename any extra_ part to what it is. When the dots are right, run `next`.{soft}",
                    change=say(set={example: points[example]}), other_kind=f"Not a {reading['kind']}? Run this again with {'--kind' if way == 'cli' else 'kind'} {other}, or place for a whole scene a camera flies through", next=say(), ready=False, **answer)
    wrong = checks(reading, full, mask)
    if wrong:
        put(sheet, chart(rgba, mask, full["parts"], 1100)); fix = {}; [fix.update(q["set"]) for q in wrong]
        spots = [q["spot"] for q in wrong if "spot" in q]; ground = dict(not_the_figure=say(set={"background": spots})) if spots else {}
        return dict(step="2 of 3: put these right", do="; ".join(q["say"] for q in wrong[:4])+". Look at the sheet, then run `next` for the engine's own fix or send better points with `change`."+(" If an uncovered spot is background, run `not_the_figure` instead." if spots else ""), change=say(set={example: points[example]}), **ground, next=say(set=fix), ready=False, **answer)
    figure = build(here, reading, full, mask); can = figure.mover.can(); liked = [m for m in ("wave", "walk", "hop", "dance", "look", "sway", "turn") if m in can][:4]
    try: sides, moving = views(name, figure, liked)
    except Exception as exc:
        short, card = isinstance(exc, MemoryError), re.search(ROOM, str(exc))
        if not HERE or not (short or card): raise
        want = "there is not enough memory" if short else "the graphics card has not enough memory" if "MEMORY" in card[0] else f"the graphics card gave no room, most likely for want of memory ({exc}),"
        raise Problem("look", f"The figure is built and kept, but {want} to draw it. Close other programs that take much of it and run the same line again{'' if short else ', or draw on another device as LINUX.md says'}") from None
    left = chart(rgba, mask, full["parts"], sides.height+moving.height); page = Image.new("RGB", (left.width+sides.width, left.height)); page.paste(left, (0, 0)); page.paste(sides, (left.width, 0)); page.paste(moving, (left.width, sides.height))
    page.info["cells"] = [(0,0,*left.size,"original"),(left.width,0,*sides.size,"sides"),(left.width,sides.height,*moving.size,"moves")]
    put(sheet, page)
    from .agent import save
    lead = liked[0]; scene = save(dict(stage(name, figure, [{"do": [{"move": lead, "from": .5, "to": 3.5}]}], aspect="square"), duration=4)); notes = figure.report["notes"]
    return dict(step="3 of 3: alive", do=f"Look at the sheet: the figure from four sides and in motion. If a limb looks wrong, send its points with `change`. Otherwise it is done, and `next` films it.{' Worth a look: '+'; '.join(notes[:3])+'.' if notes else ''}{soft}",
                change=say(set={example: points[example]}), next=ask("render", scene=scene), ready=True, match=figure.report["outline"], can=can, joints=figure.report["joints"], scene=scene, use={"json": {"shape": "figure", "figure": name, "do": lead, "material": "floor"}, "python": f's.bring("{name}", do="{lead}")'}, **answer)
