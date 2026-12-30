"""A mouth that opens and a face that shows what it feels, for a figure from pictures.

The muscles are those of the measured head in head.npz. Its face is laid on the face of the figure by the places both have:
the corners of eyes and mouth, brows, nose, lips and chin. What a muscle does to the one it then does to the other, in the
size and the shape of that other. The line between the lips is found in the picture that shows it best and the skin is parted
along it. Teeth, gums, tongue and the hollow of the mouth come from the same head and wear the colours of this one. At rest
nothing looks any different. No expression is named here: whatever moves the measured head moves every face it is laid on."""
from hashlib import sha256
import json
from pathlib import Path
import re
from types import SimpleNamespace

from PIL import Image
import numpy as np
from scipy.ndimage import binary_dilation, gaussian_filter, gaussian_filter1d, map_coordinates, median_filter
from scipy.optimize import nnls
from scipy.sparse import coo_matrix, diags, identity
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from . import eyes, touch
from .crew import hands
from .sculpt import rotate
from .threads import together

smooth = lambda a, b, x: (lambda t: t*t*(3-2*t))(np.clip((x-a)/(b-a), 0, 1))
unit = lambda v: v/np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)
HEAD, SOCKET, GUMS, TEETH, BALLS = 9409, 11248, 14062, 17039, 21451      # where the parts of the measured head begin: neck, hollow of the mouth, gums and tongue, teeth, eyes
part = lambda marks, name: marks[eyes.PART == list(eyes.NAMES).index(name)]


class Seam:
    """The line between closed lips in a picture, from corner to corner. In pixels."""

    def __init__(self, rgb, marks):
        lips, mouth = part(marks, "lips"), part(marks, "mouth"); lo, hi = lips.min(0), lips.max(0); w = self.wide = float(hi[0]-lo[0]); mid = mouth.mean(0); u = w/75
        x = np.arange(lo[0]-.35*w, hi[0]+.35*w, .5*u); y = np.arange(mid[1]-.36*w, mid[1]+.22*w, .25*u); X, Y = np.meshgrid(x, y); grey = np.log(gaussian_filter(rgb.mean(2), .5*u)+.02); g = map_coordinates(grey, [Y-.5, X-.5], order=1, mode="nearest")
        step = lambda v: int(round(v*u/(y[1]-y[0]))); a, b = np.roll(g, step(3.2), 0), np.roll(g, -step(3.2), 0); dark = np.minimum(a, b)-g; dark[:step(3.2)] = dark[-step(3.2):] = 0; dark = np.clip(dark, -.05, .4)      # darker than what lies above and what lies below
        near = np.exp(-((Y-mid[1])/(.05*w+.16*w*np.abs((X-mid[0])/(.5*w))**2))**2); S = (dark*(.25+near)).T; best, back, k = S[0].copy(), [], np.arange(-3, 4)
        for i in range(1, len(S)): to = np.stack([np.r_[np.full(max(j, 0), -9.), best[max(-j, 0):len(best)-max(j, 0)], np.full(max(-j, 0), -9.)]-.012*j*j for j in k]); j = to.argmax(0); back.append(np.arange(len(best))-k[j]); best = to.max(0)+S[i]
        at = [int(best.argmax())]
        for q in back[::-1]: at.append(int(np.clip(q[at[-1]], 0, len(best)-1)))
        at = np.array(at[::-1]); deep = gaussian_filter1d(dark.T[np.arange(len(x)), at], 2); full = np.median(deep[np.abs(x-mid[0]) < .3*w]); i0 = int(np.abs(x-mid[0]).argmin()); on = deep > .28*full; l = i0-int((~on[i0::-1]).argmax()) if (~on[i0::-1]).any() else 0; r = i0+int((~on[i0:]).argmax()) if (~on[i0:]).any() else len(x)-1
        self.sure = float(full); self.x, self.y = x[l:r+1], gaussian_filter1d(y[at].astype(float), 2)[l:r+1]
        c = [lips[np.abs(lips[:, 0]-e) < .06*w].mean(0) for e in (lo[0], hi[0])]
        if full < .06 or self.x[0] > c[0][0]+.06*w or self.x[-1] < c[1][0]-.06*w:      # a mouth wide open has no line from corner to corner, and those and the middle of its opening tell instead
            m = (mouth[:3][np.argsort(mouth[:3, 0])]+mouth[3:][np.argsort(mouth[3:, 0])])/2; q = np.stack((c[0], *m, c[1])); self.x = np.linspace(c[0][0], c[1][0], 151); self.y = np.interp(self.x, q[:, 0], q[:, 1])
        self.ends = np.array([[self.x[0], self.y[0]], [self.x[-1], self.y[-1]]])

    def __call__(self, x): return np.interp(x, self.x, self.y)

    def share(self, s):
        """Places of the line by how far along it they are, from the left end of the picture to the right."""
        c = np.r_[0, np.cumsum(np.hypot(np.diff(self.x), np.diff(self.y)))]; c /= c[-1]; return np.stack((np.interp(s, c, self.x), np.interp(s, c, self.y)), 1)


class Laid:
    """Where every place of one head comes to lie on another, from a few that belong together. In between it bends as little as it can."""

    def __init__(self, a, b, loose=.02):
        self.a = a; self.mid = a.mean(0); n = len(a); K = -np.linalg.norm(a[:, None]-a[None], axis=2)+loose*np.eye(n)*0; K[np.diag_indices(n)] = loose; P = np.c_[np.ones(n), a-self.mid]; A = np.block([[K, P], [P.T, np.zeros((4, 4))]]); self.w = np.linalg.solve(A, np.r_[b, np.zeros((4, 3))])

    def __call__(self, q): q = np.asarray(q, float); return np.concatenate(together(lambda i: -np.linalg.norm(q[i][:, None]-self.a[None], axis=2) @ self.w[:-4]+np.c_[np.ones(len(i)), q[i]-self.mid] @ self.w[-4:], np.array_split(np.arange(len(q)), max(1, len(q)//4000))))


def shown(view, p, px, k=10):
    """The places of a skin that lie under pixels of a picture. `p` holds only what faces it. Right beside an edge the nearer thing counts, a chin before the neck behind it."""
    u = view(p); size = np.exp(view.v[3]); deep = p @ view.turn[1]; tree = cKDTree(u); first = np.array([deep[i].min() if len(i) else np.inf for i in tree.query_ball_point(px, .35*size)]); d, i = tree.query(px, 400); d = np.where(deep[i] < first[:, None]+1.2, d, np.inf); o = np.argsort(d, 1)[:, :k]; d, i = np.take_along_axis(d, o, 1), np.take_along_axis(i, o, 1); g = 1/(d+.02*size)**2; g[~np.isfinite(d).any(1)] = 1; return (p[i]*(g/g.sum(1, keepdims=True))[..., None]).sum(1)


def places(marks, seam, eyes_):
    """The places both faces have: pixels in the picture and points of the measured head, by the numbers of its marks. What is left in the picture is the right side of the head."""
    from .head import L
    crest, nose, lips, chin = part(marks, "crest"), part(marks, "nose"), part(marks, "lips"), part(marks, "contour"); out = []
    add = lambda q, *n: out.append((np.asarray(q, float), [L[i] for i in n]))
    for o, (a, b, up, low) in zip(eyes_, (((36,), (39,), (37, 38), (41, 40)), ((42,), (45,), (43, 44), (47, 46)))):
        p = o.p; add(p[:2], *a); add(p[2:4], *b); x = np.array([.5*(p[0]+p[2])]); u, l = o.lids(p, x); add((x[0], u[0]), *up); add((x[0], l[0]), *low)
    for name, n in (("left_brow", (17, 19, 21)), ("right_brow", (26, 24, 22))): [add(part(marks, name)[j], k) for j, k in enumerate(n)]
    add(crest[0], 27); add(crest[3], 30); add(crest[4], 33); w = nose[np.argsort(nose[:, 1])[-4:]]; add(w[w[:, 0].argmin()], 31); add(w[w[:, 0].argmax()], 35)
    add(seam.ends[0], 60); add(seam.ends[1], 64); s = seam.share([.25, .5, .75]); add(s[0], 61, 67); add(s[1], 62, 66); add(s[2], 63, 65); add(lips[3], 51); add(lips[2], 50); add(lips[4], 52); add(lips[10], 57); add(chin[8], 8)
    return out


LEFT_OUT = "eyeBlink", "eyeLook", "eyeWide", "PupilDilate"      # lids and eyes turn on bones of their own
WALL = np.array([[.05, .015], [.14, .05], [.32, .12], [.75, .30]])      # how far in and away from the other lip the inside of a lip runs, in centimetres of the measured head
POCKET = (1.6, 1.4, 1.), (3., 1.5, 1.), (4.6, 1.1, .95), (5.4, -.1, .8)      # and on round the teeth: how far in, how far up or down, how much wider
STANDS, FOLD, ROUND = .06, .28, 1.6      # how far the front of an eye stands out of its ball, how high above the opening a shut lid folds, and how strongly its form shows in its light
HIGH, LOW = " high", " low"      # the two halves of a look learned from a picture: lips can speak while the brows stay
ROOM = .15                 # centimetres from the front of a frame to the skin behind it
STRONG = 1.5               # brows on a drawn face lie high over large eyes, and go this much further before a feeling shows in them
WIDE = .16                 # how far a lid goes up in wonder, of the way it goes down to shut
FINE = 4000                # steps in a centimetre a muscle's work is kept in
VERSION = 1                # how the muscles move a face made from pictures
CHANGE = np.dtype([("at", "<u4"), ("p", "<f4", 3), ("n", "<f4", 3)])      # CoreChange in Core.metal


def muscles():
    """The measured head: its skin before the face with the side of the lips each point is on, and what every muscle does to all of it, in centimetres."""
    from . import clay, head
    b, _, t, moves = head.kit(); moves = dict(moves); names = [k for k in moves if not k.startswith(LEFT_OUT)]+["tongue"]; fold = head.creases()
    for side, k in (("_L", 1), ("_R", -1)): v = moves["mouthSmile"+side] = moves["mouthSmile"+side].copy(); v[:, 1] += .54*fold*smooth(-.3, .3, k*b[:, 0])
    v = moves["tongue"] = np.zeros_like(b); v[GUMS:TEETH] = head.lick()[:, None]*[0, -.27, 1.35]      # as head.motion lifts it
    line = b[[head.L[i] for i in (60, 61, 62, 63, 64)]]; line = line[np.argsort(line[:, 0])]
    p = b[:HEAD]; n = clay.normals(b[:SOCKET], t[:22288])[:HEAD]; z = np.interp(p[:, 0], line[:, 0], line[:, 2]); y = np.interp(p[:, 0], line[:, 0], line[:, 1]); by = (np.abs(p[:, 0]) < line[-1, 0]+.1) & (np.abs(p[:, 2]-z) < 1.2); front = (p[:, 1] < 3) & (~by | (p[:, 1] < y+.12)) & (n[:, 1] < .5) & (p[:, 2] < p[:, 2].max()-2)
    return b, t.astype(np.int64), moves, names, np.flatnonzero(front), z


def carried(p, up, q, side, moves, most=2.6):
    """What the muscles do to places `p` of the skin. `q` are the points of the measured head laid on it, `side` is 1 for those above the lips' line, and `up` is how much each place belongs above."""
    def one(mine):
        tree = cKDTree(q[mine])
        def some(i):
            d, j = tree.query(p[i], 14); h = np.maximum(d[:, 5:6], .08); g = np.exp(-(d/h)**2); g *= 1-smooth(.8, 1, d/d[:, -1:]); g /= np.maximum(g.sum(1, keepdims=True), 1e-9); hold = 1-smooth(.5*most, most, d[:, 0]); return np.einsum("nk,nkmc->mnc", g*hold[:, None], moves[mine][j]).astype("f4")
        return np.concatenate(together(some, np.array_split(np.arange(len(p)), max(1, len(p)//3000))), 1)
    near = side != 0; return one(~near | (side > 0))*up[:, None]+one(~near | (side < 0))*(1-up[:, None])


def beside(near, skin):
    """What draws each place towards the middle of those round it, however thick they lie on one side of it, and the triangles between them."""
    to = np.full(skin.many, -1); to[near] = np.arange(len(near)); f = to[skin.f]; f = f[(f >= 0).all(1)]; a, b = np.concatenate((f, f[:, ::-1])), np.concatenate((np.roll(f, 1, 1), np.roll(f, 1, 1)[:, ::-1]))
    W = coo_matrix((np.ones(a.size, "f4"), (a.ravel(), b.ravel())), (len(near),)*2).tocsr().tocoo(); i, j = W.row, W.col; o = (skin.p[near[j]]-skin.p[near[i]]).astype(float); mean = lambda q: np.stack([np.bincount(i, x, len(near)) for x in q.reshape(len(q), -1).T], 1); M = mean(o[:, :, None]*o[:, None]).reshape(-1, 3, 3); M += .02*(np.trace(M, axis1=1, axis2=2)+1e-9)[:, None, None]*np.eye(3); s = np.linalg.solve(M, mean(o)[..., None])[..., 0]
    W = coo_matrix((np.clip(1-(o*s[i]).sum(1), .05, 3).astype("f4"), (i, j)), W.shape).tocsr()+identity(len(near), "f4", "csr"); W = diags(1/np.asarray(W.sum(1)).ravel().astype("f4")) @ W
    return W, f


def even(step, near, skin, times=14):
    """Skin pulls along the skin beside it, so no fold is torn where two places move apart, as a cheek does from the wing of a nose. Parted lips have no skin in common."""
    W, _ = beside(near, skin)
    def one(i):
        v = step[i].astype("f4")
        for _ in range(times): v = W @ v
        return v
    return np.stack(together(one, list(range(len(step)))))


def unfolded(v, near, skin, view, much):
    """Skin that is pushed together crowds and never turns over itself. Where some of it would, it goes more as the skin round it does. `much` is how far that holds for each place."""
    W, f = beside(near, skin); u = view(skin.p[near])
    def spread(q): a, b, c = (q[f[:, i]] for i in range(3)); return (b[:, 0]-a[:, 0])*(c[:, 1]-a[:, 1])-(b[:, 1]-a[:, 1])*(c[:, 0]-a[:, 0])
    was = spread(u); side = np.sign(np.median(was)); ours = (was*side > 1e-3) & (much[f].min(1) > .5)
    for _ in range(24):
        bad = ours & (spread(view(skin.p[near]+v))*side < .3*was*side)
        if not bad.any(): break
        m = np.zeros(len(near), "f4"); m[f[bad]] = 1; soft = v.astype("f4")
        for _ in range(5): m = np.maximum(m, 1.6*(W @ m)).clip(0, 1); soft = W @ soft
        m = (m*much)[:, None]; v = v*(1-m)+soft*m
    return v


def expressive(d, limbs, names, views, marks, coats, tell=lambda *a: None, files=None, source=None):
    """A figure with a mouth that can open and the muscles of a face. `d` holds what worn.npz does, `files` pictures of looks by their words, `source` gives one of its own as it was drawn. Nothing comes back where no picture shows a face from the front."""
    from .sight import CLOSE, LIT, Opening, Skin, front_view, light
    if not (name := front_view(names, views, marks)) or "head" not in [l["name"] for l in limbs]: return None
    view, mark = views[name], marks[name]; k = np.exp(view.v[3])
    n0 = int(d["skin"]); p, n, s = d["p"].astype(float), d["n"], d["seen"]; head = next(l for l in limbs if l["name"] == "head"); eye = view.mid+view.turn.T @ [0, -view.far, 0]; piece = d["piece_"]; px = view(p)
    face = (piece == 0) & (p[:, 2] > head["joints"][0][2]-6); ahead = face & ((unit(eye-p)*n).sum(1) > .1); mid = mark.mean(0); ahead &= (np.abs(px-mid) < 1.2*np.ptp(mark, axis=0).max()).all(1); front = np.median(p[ahead & (np.abs(px-part(mark, "nose").mean(0)) < 2*k).all(1), 1]); ahead &= p[:, 1] < front+10
    off = [np.median(np.abs((s["at"][q := np.flatnonzero(ahead & (s["face"][:, j] > 60))[::7], j]/65535*2-.5)*d["start"][j][2:]-px[q]).max(1)) if (ahead & (s["face"][:, j] > 60)).sum() > 200 else 1e9 for j in range(len(coats))]; j = int(np.argmin(off))
    if off[j] > 3: return None
    rgb = coats[j][..., :3]/255.; seam = Seam(rgb, mark); tell("seam", name, round(seam.sure, 3), seam.ends.round(1).tolist())
    if seam.sure < .06: return None
    # The two faces laid on each other.
    b, t, moves, words, skin_, high = muscles(); open_ = [Opening(rgb, mark, f) for f in (-1, 1)]; pairs = places(mark, seam, open_); q = np.array([b[i].mean(0) for _, i in pairs]); to = shown(view, p[ahead], np.array([a for a, _ in pairs])); laid = Laid(q, to); Q = laid(b[skin_])
    a, c = q-q.mean(0), to-to.mean(0); size = float(np.sqrt((c**2).sum()/(a**2).sum())); tell("laid", len(pairs), "size", round(size, 3), "off", round(float(np.abs(laid(q)-to).max()), 3))
    side = np.where((np.abs(b[skin_, 0]) < 3.1) & (np.abs(b[skin_, 2]-high[skin_]) < 3.5), np.where(b[skin_, 2] > high[skin_], 1, -1), 0); by = np.flatnonzero((side != 0) & (np.abs(b[skin_, 2]-high[skin_]) < .45)); x_, falls = b[skin_, 0], moves["jawOpen"][skin_, 2]
    level = [np.interp(x_[by], *(lambda i: (x_[i], falls[i]))(o[np.argsort(x_[o])])) for o in (np.flatnonzero((side == f) & (np.abs(np.abs(b[skin_, 2]-high[skin_])-.6) < .15)) for f in (1, -1))]; gap = level[0]-level[1]; like = np.where(gap > .15, (falls[by]-level[1])/np.maximum(gap, .15), .5+.5*side[by]); side[by] = np.where(like > .5, 1, -1)      # what goes down with the jaw is the lower lip, wherever it rolls in
    go = np.stack([laid(b[skin_]+moves[w][skin_])-Q for w in words], 1)      # places, muscles, centimetres
    # The skin gets finer round the mouth and is parted along the line of the lips.
    skin = Skin(d, n0); w = seam.ends[1, 0]-seam.ends[0, 0]
    def about(reach):
        v = np.concatenate((ahead, np.zeros(skin.many-len(ahead), bool))); a = len(ahead)
        for e, _ in skin.more: v[a:a+len(e)] = v[e].all(1); a += len(e)
        u = view(skin.p); return v & (u[:, 0] > seam.ends[0, 0]-reach*k) & (u[:, 0] < seam.ends[1, 0]+reach*k) & (np.abs(u[:, 1]-seam(u[:, 0])) < reach*k)
    for step, reach in ((.06, 2.), (.035, .6)):
        here = about(reach); f = skin.f[here[skin.f].all(1)]; e = np.concatenate((f[:, :2], f[:, 1:], f[:, ::2])); e = e[np.linalg.norm(skin.p[e[:, 0]]-skin.p[e[:, 1]], axis=1) > step]
        if len(e): skin.cut(None, e, np.full(len(e), .5))
    here = about(.5); u = view(skin.p); g = np.where(here, seam(u[:, 0])-u[:, 1], 9.); g[np.abs(g) < 1e-3] = 1e-3; f = skin.f[here[skin.f].all(1)]; e = np.concatenate((f[:, :2], f[:, 1:], f[:, ::2])); e = e[(g[e[:, 0]] > 0) != (g[e[:, 1]] > 0)]; r = g[e[:, 0]]/(g[e[:, 0]]-g[e[:, 1]]); x = u[e[:, 0], 0]*(1-r)+u[e[:, 1], 0]*r; m = (x > seam.ends[0, 0]) & (x < seam.ends[1, 0]); was = skin.many; skin.cut(None, e[m], r[m])
    rim = np.arange(was, skin.many); u = view(skin.p); rim = rim[np.argsort(u[rim, 0])]; tips, rim = rim[[0, -1]], rim[1:-1]; low = skin.many+np.arange(len(rim)); skin.more.append((np.stack((rim, rim), 1), np.zeros(len(rim)))); skin.p = np.concatenate((skin.p, skin.p[rim])); skin.many += len(rim); swap = np.arange(skin.many); swap[rim] = low
    at = np.flatnonzero(np.isin(skin.f, rim).any(1)); high_ = np.zeros(skin.many); high_[:len(g)] = np.sign(g); high_[np.concatenate((rim, low, tips))] = 0; under = at[high_[skin.f[at]].sum(1) < 0]; skin.f[under] = swap[skin.f[under]]; line = np.zeros(skin.many, int); line[low] = line[rim] = 1; skin.f = skin.f[line[skin.f].sum(1) < 3];      # a sliver of the seam itself would hold the lips together
    tell("parted", len(rim), "points")
    # What each muscle does to the skin.
    all_ = skin.carried("piece_"); near = np.flatnonzero((all_ == 0) & (skin.p[:, 1] < front+13) & (skin.p[:, 2] > to[-1, 2]-7) & (skin.p[:, 2] < to[:, 2].max()+9)); v = skin.p[near]; u = view(v); past = np.maximum(np.maximum(seam.ends[0, 0]-u[:, 0], u[:, 0]-seam.ends[1, 0]), 0)/w; up = seam(u[:, 0])-u[:, 1]; wide = np.maximum(.9*past*w, 1e-3); up = smooth(-wide, wide, up); sure = np.zeros(skin.many); sure[:len(g)] = np.where(here, np.sign(g), 0); sure = np.where(past > 0, 0, sure[near]); up = np.where(sure, sure > 0, up); up[np.isin(near, rim)] = 1; up[np.isin(near, low)] = 0
    lies = smooth(.9, .4, cKDTree(Q).query(v, workers=hands())[0])*smooth(-4, -.5, v[:, 2]-to[-1, 2])      # what lies off the face, as a collar does, does not go with it, and the neck soon stays
    step = carried(v, up, Q, side, go); step = even(step, near, skin)*even(lies[None, :, None], near, skin); keep = np.abs(step).max((0, 2)) > .004; near, step, up, lies = near[keep], step[:, keep], up[keep], lies[keep]; tell("moves", len(near), "points", len(words), "muscles")
    def over(step):
        """Skin beside an eye slides over it and never into it, with a little to spare for when several muscles pull at once."""
        for l in limbs:
            if l.get("as") != "eye": continue
            c, r = np.array(l["joints"][0]), l["radii"][0]+CLOSE; i = np.flatnonzero((np.linalg.norm(skin.p[near]-c, axis=1) < 1.5*r) & (skin.p[near, 1] < c[1])); v = skin.p[near[i]]-c; w = v+step[:, i]; far = np.linalg.norm(w, axis=2, keepdims=True); least = np.minimum(r, np.linalg.norm(v, axis=1))[None, :, None]+.4*np.linalg.norm(step[:, i], axis=2, keepdims=True); step[:, i] = w*np.maximum(1, least/far)-v
        return step
    balls = [sum(max(1, len(q["joints"])-1) for q in limbs[:i]) for i, l in enumerate(limbs) if l.get("as") == "eye"]; these = np.flatnonzero((d["seen"]["own"][n0:].reshape(len(p)-n0, -1, 4)[:, 0, 0] == -127) & (d["p"][n0:, 2] > head["joints"][0][2])); worn = d["p"][n0:][these].astype(float); v = skin.p[near]; tree = cKDTree(worn[:, ::2]) if len(worn) else None      # and skin behind glasses stays behind them
    if len(worn): d_, i_ = cKDTree(v[:, ::2]).query(worn[:, ::2], 6); ahead_ = (d_[:, 0] < .4) & (worn[:, 1] < v[i_, 1].min(1)); worn, these = worn[ahead_], these[ahead_]; tree = cKDTree(worn[:, ::2]) if len(worn) else None      # what of them stands in front of the skin
    clear_ = np.ones(len(near))      # but not what lies on an eye
    for l in limbs:
        if l.get("as") == "eye": clear_ *= smooth(1.03, 1.14, np.linalg.norm(v-l["joints"][0], axis=1)/l["radii"][0])
    def behind(w):
        """How much further back each place goes so that no skin comes through what is worn: under a frame as deep as the frame needs, and round it softly less."""
        far, i = tree.query(w[:, ::2], 12, distance_upper_bound=1.1); y = np.r_[worn[:, 1], -np.inf][i]; close = np.minimum(far[:, 0], 1.1); floor = np.where(far < far[:, :1]+.25, y, -np.inf).max(1)+ROOM; return clear_*np.clip(floor-w[:, 1], 0, .7)*smooth(.55, .15, close)*smooth(.02, .12, np.linalg.norm(w-v, axis=1))
    def clear(step, far=None):
        """Skin that goes neither into an eye nor through a frame."""
        step = over(step)
        if tree is None: return step
        far = far or [1.]*len(step); back_ = np.stack(together(lambda i: behind(v+far[i]*step[i])/far[i], list(range(len(step))))); step[..., 1] += even(back_[..., None], near, skin, 5)[..., 0]*clear_; return over(step)
    step = clear(step, [STRONG if q.startswith("brow") else 1. for q in words])
    # How much lighter each place gets as its skin turns: what the picture says of skin that faces that way.
    f = skin.f[np.isin(skin.f, near).any(1)]; use, g = np.unique(f, return_inverse=True); g = g.reshape(-1, 3); at = np.searchsorted(use, near)
    def facing(v):
        a, b_, c = v[g[:, 0]], v[g[:, 1]], v[g[:, 2]]; m = np.cross(b_-a, c-a); o = np.stack([np.bincount(g.ravel(), np.repeat(m[:, k], 3), len(use)) for k in range(3)], 1); o = o[lit_[0]].reshape(len(use), 6, 3).sum(1)+o; return unit(o)
    lit_ = [cKDTree(skin.p[use]).query(skin.p[use], 6, workers=hands())[1].ravel()]; still = facing(skin.p[use]); full = light(rgb).sum(2); u = view(skin.p[use]); c = map_coordinates(gaussian_filter(full, .1*k), [u[:, 1]-.5, u[:, 0]-.5], order=1, mode="nearest"); some = np.flatnonzero((np.abs(u-px[ahead].mean(0)) < 9*k).all(1) & ((unit(eye-skin.p[use])*still).sum(1) > .55))[::5]; A = np.c_[np.ones(len(some)), still[some]*[1, 0, 1]]; h = np.ones(len(some))      # what turns away from the lens only glows along its outline, and that is no light on it
    for _ in range(12): r_ = np.linalg.lstsq(A*h[:, None], c[some]*h, rcond=None)[0]; e = c[some]-A @ r_; h = 1/np.sqrt(1+(e/(1.5*np.median(np.abs(e))+1e-9))**2)
    wide_ = cKDTree(skin.p[use]).query(skin.p[use]+0., 40, workers=hands())[1][:, ::4]; wide_ = np.concatenate((wide_, wide_[wide_[:, -1]], wide_[wide_[:, -3]], wide_[wide_[:, -5]]), 1); tone = lambda m: np.log(np.maximum(r_[0]+m @ r_[1:], .25*np.median(c[some]))); was_ = tone(still); lights = np.stack(together(lambda i: np.clip(tone(facing(move_(use, near, at, step[i], skin.p)))-was_, -.6, .4)[wide_].mean(1)[at], list(range(len(words))))); lights = even(lights[..., None], near, skin, 40)[..., 0]; tell("light", r_.round(3).tolist(), [round(float(np.abs(l).max()), 2) for l in lights[:6]])
    shown_, seen_, parts_, lips = {}, None, None, None
    if files:                                                              # what pictures of its looks tell of this very face
        from .looks import seen_as, taught
        drawn = np.asarray(source(name), "f4")/255; seen_ = seen_as(rgb, drawn, k, float(d.get("crisp", 0)), px[ahead])
        hidden = np.zeros(rgb.shape[:2], bool); some = view(worn[~np.isin(d["bind"]["bone"][n0:, 0][these], balls)]).astype(int) if len(worn) else np.zeros((0, 2), int); some = some[((some >= 0) & (some < rgb.shape[1::-1])).all(1)]; hidden[some[:, 1], some[:, 0]] = True; hidden = binary_dilation(hidden, iterations=max(1, round(.13*k))); turns_ = [sum(max(1, len(q["joints"])-1) for q in limbs[:i]) for i, l in enumerate(limbs) if l.get("as") == "lid"]; bind_ = skin.carried("bind")[near]; lid_ = np.where(np.isin(bind_["bone"][:, 0], turns_), bind_["weight"][:, 0]/65535, 0); give_ = smooth(0, .8, lid_); lid_ = smooth(0, .08, lid_); u = view(v); parts_ = [float(part(mark, "crest")[4, 1]), float(np.concatenate((part(mark, "left_eye")[4:], part(mark, "right_eye")[4:]))[:, 1].max())]; share = smooth(*parts_, u[:, 1])[:, None]
        from .looks import Lips, edges
        lips = Lips(np.searchsorted(near, rim), np.searchsorted(near, low), v, u, up, mark, seam, k, still[at], eye, view); lips.rest = drawn; lips.hidden = gaussian_filter(binary_dilation(hidden, iterations=max(1, round(.06*k))).astype("f4"), .05*k)
        def learnt(item):
            word, (a, v_, light_, lit_at, lids, im, b_) = item
            for e, f in enumerate((-1, 1)): own_ = f*(v[:, 0]-view.mid[0]) > 0; light_ = light_*(1-lid_*own_); v_ = v_*(1-give_*own_)[:, None]      # a lid has a light and a way of its own, and where it folds it gives way to the brow
            for e, name_ in enumerate(("left_eye", "right_eye")):
                q_ = part(mark, name_); w_ = np.ptp(q_[:, 0])/2; v_ = v_ if lids[e] < 1 else v_*smooth(1.4, 2.2, np.linalg.norm((u-q_.mean(0))/[w_, .75*w_], axis=1))[:, None]      # round an eye that shuts only the lid goes
            line_ = Seam(im, b_); line_.edges = edges(im, b_, k); smoothly = lambda q: unfolded(even(q[None], near, skin, 8)[0], near, skin, view, 1-share[:, 0]); v_, off_ = lips.fitted(lips.shut(smoothly(clear(even(v_[None]*even(lies[None, :, None], near, skin), near, skin, 3))[0]), b_, line_), b_, line_, smoothly); r_ = lips.round; light_[r_] += (lit_at(view(v+v_))[r_]-light_[r_])*lips.flat[:, 0]*(1-share[r_, 0])      # round the mouth the light is that of where the lips came to lie
            tell("lips", off_); tell(word, {w: round(float(q), 2) for q, w in sorted(zip(a, words), key=lambda q: -abs(q[0]))[:7]}, "shut", np.round(lids, 2).tolist())
            return word, SimpleNamespace(high=share*v_, low=(1-share)*v_, light=light_, share=share[:, 0], lids=lids, picture=im, marks=b_, line=line_, does=sum(q*moves[w] for q, w in zip(a, words)))
        shown_ = dict(together(learnt, list(taught(files, drawn, mark, seam, view, v, still[at], up, step, words, smiled(b, moves, laid, view, seam), hidden, eye, seen_, tell).items())))
        for word, q in shown_.items(): moves[word+HIGH], moves[word+LOW] = 0*q.does, q.does
        step = np.concatenate((step, *[np.stack((q.high, q.low)) for q in shown_.values()])); lights = np.concatenate((lights, *[np.stack((q.light*q.share, q.light*(1-q.share))) for q in shown_.values()])); words = [*words, *[w+e for w in shown_ for e in (HIGH, LOW)]]
    return finished(d, limbs, SimpleNamespace(shown=shown_, seen=seen_, marks=mark, lips=lips, name=name, parts=parts_, skin=skin, rim=np.r_[tips[0], rim, tips[1]], low=np.r_[tips[0], low, tips[1]], near=near, step=step, lights=lights, words=words, view=view, seam=seam, laid=laid, coat=j, rgb=rgb, tone=tone, head=(b, t, moves), eye=eye, rest=smiled(b, moves, laid, view, seam)), tell)


def move_(use, near, at, step, p):
    v = p[use].copy(); v[at] += step; return v


def smiled(b, moves, laid, view, seam):
    """How much of a smile the face has at rest: how high its corners are, as the smile of the measured head lifts them."""
    from .head import L
    ends = [L[60], L[64]]; mid = [L[62], L[66]]; high = lambda q: float(q[ends, 2].mean()-q[mid, 2].mean()); smile = moves["mouthSmile_L"]+moves["mouthSmile_R"]; rise = high(b+smile)-high(b); k = np.exp(view.v[3]); has = float(seam(seam.ends[:, 0].mean())-seam.ends[:, 1].mean())/k; return float(np.clip((has-high(b))/max(rise, 1e-3), 0, .8))      # a drawn smile is wider than the muscles of a measured face would make it


def rounded(skin, d, limbs, tone, paint, shown=(), view=None, seen_=None, paint_=None):
    """What a lid does beside its turn, one row for each: it lies round over the ball and the front of the eye that stands out of it, a fold stays above it, and it takes the light that something round takes.
    `tone` tells how light skin is that faces a way, `paint` how light places are in the picture. Gives the points of each, how far they go in their own place, and how much lighter they get."""
    bind, first, out = skin.carried("bind"), np.cumsum([0]+[max(1, len(l["joints"])-1) for l in limbs]), []
    for l, bone in zip(limbs, first):
        if l.get("as") != "lid": continue
        C, R = np.array(l["joints"][0]), l["radii"][0]; q = skin.p-C; r = np.linalg.norm(q, axis=1); i = np.flatnonzero((r < 1.4*R) & (q[:, 1] < 0) & (bind["bone"][:, :2] == bone).any(1)); q, r = q[i], r[i]; turn = np.where(bind["bone"][i, 0] == bone, bind["weight"][i, 0], 0)/65535*l["goes"]
        side, high = np.degrees(np.arcsin(np.clip(q[:, 0]/r, -1, 1))), np.degrees(np.arctan2(q[:, 2], -q[:, 1])); shut = high-turn; edge = r < R-.05      # the edge of a lid goes on inward, and shows where the opening is
        if edge.sum() < 20: continue
        a, b = side[edge].min(), side[edge].max(); mid, half = (a+b)/2, (b-a)/2; bins = np.linspace(a, b, 24); at = np.clip(np.digitize(side[edge], bins)-1, 0, 22); x = (bins[1:]+bins[:-1])/2
        low, top = (gaussian_filter1d(np.interp(x, x[ok], v[ok]), 1.5) for f in (np.min, np.max) for v in [np.array([f(high[edge][at == k]) if (at == k).any() else np.nan for k in range(23)])] for ok in [np.isfinite(v)]); low, top = (np.interp(side, x, v) for v in (low, top)); u = (side-mid)/half
        tall = np.quantile(top-low, .9); fold = low+np.maximum(top-low, .35*tall)+FOLD*tall; v = (shut-low)/np.maximum(fold-low, 1e-6)      # 0 where the lids meet, 1 in the fold
        inside = np.clip(1-u*u, 0, 1); dome = inside**.75*np.clip(1-((v-.42)/.62)**2, 0, 1); crease = inside**.5*np.exp(-((v-1.06)/.13)**2); near = smooth(2.2, 1.1, v)*smooth(1.35, .9, np.abs(u))*smooth(-.02, .06, v)
        rise = STANDS*R*dome-.35*STANDS*R*crease; down = np.radians(high); go = unit(q)*(rise*smooth(0, 3, turn))[:, None]-np.stack((0*down, np.sin(down), np.cos(down)), 1)*(.07*smooth(.35, 0, v)*smooth(.6, .85, turn/l['goes'])*smooth(0, .15, inside))[:, None]      # and it closes on the lower one
        # the light on it, from how its form turns there
        w = np.radians(shut); e = np.radians(side); n = np.stack((np.sin(e), -np.cos(e)*np.cos(w), np.cos(e)*np.sin(w)), 1); lean = 1.9*STANDS/np.radians(half); n = unit(n+lean*np.stack((u*dome**.5, 0*u, (v-.42)/.62*dome**.5), 1)); top_ = np.radians(np.median((low+.55*(fold-low))[np.abs(u) < .2])); flat = np.array([[np.sin(np.radians(mid)), -np.cos(top_), np.sin(top_)]])
        mine, below = (turn > .4*l["goes"]) & ~edge & (np.abs(u) < .5) & (v > .3), (np.abs(u) < .6) & (high < low-.15*tall) & (high > low-.6*tall); out_ = float(np.clip(np.log(np.median(paint(skin.p[i[below]]))/np.median(paint(skin.p[i[mine]]))), 0, .3)) if min(mine.sum(), below.sum()) > 20 else 0.      # out of the shade under the brow it is as light as the skin below
        lit = ROUND*(tone(n)-tone(flat)); lit = np.sign(lit)*.3*np.tanh(np.abs(lit)/.3); lit = lit-.22*np.abs(u)**3*smooth(1.3, .95, np.abs(u))+(.08+out_)*inside*np.clip(1-((v-.58)/.62)**2, 0, 1)-.30*crease; lit = np.clip(lit*near*smooth(0, 3, turn), -.7, .45)
        for look in [q for q in shown if q.lids[0 if C[0] < 0 else 1] == 1][:1]:                      # a picture with this eye shut shows what is on the lid, down to its lashes
            a_ = np.radians(turn); v_ = q+go; v_ = np.stack((v_[:, 0], v_[:, 1]*np.cos(a_)-v_[:, 2]*np.sin(a_), v_[:, 1]*np.sin(a_)+v_[:, 2]*np.cos(a_)), 1); had = seen_(look.picture, view(v_+C))-seen_(None, paint_(i)); d_, k_ = cKDTree(v_[::3]).query(v_, 80); w_ = np.exp(-(d_/.18)**2)+1e-9; had = (had[::3][k_]*w_).sum(1)/w_.sum(1);      # its lashes are on the fine skin before it, and drawn on both they would smear while it shuts
            lit = np.clip(had, -2.2, .4)*smooth(0, 3, turn)
        out.append((l["name"], i, go.astype("f4"), lit))
    return out


def finished(d, limbs, m, tell):
    """The figure with its new lips and what lies behind them. Every muscle is kept as the points it moves."""
    from .sight import LIT, light, together_again
    skin, view, laid = m.skin, m.view, m.laid; b, t, moves = m.head; keys = "n", "colour", "seen", "bind"; body = {k: skin.carried(k) for k in keys}; body["p"] = skin.p.astype("f4"); bones = [l["name"] for l in limbs]; head = sum(max(1, len(l["joints"])-1) for l in limbs[:bones.index("head")])
    c0 = np.array([b[i] for i in _seam()]).mean(0); e = .5; J = np.stack([(laid(c0[None]+e*o)-laid(c0[None]-e*o))[0]/(2*e) for o in np.eye(3)], 1); U, S, V = np.linalg.svd(J); J = U @ V*np.cbrt(S.prod()); c1 = laid(c0[None])[0]; tell("jaw", S.round(2).tolist())
    # What colour they have: the lips' own, taken from beside the seam, and the white of the eyes.
    lit = np.median(d["seen"]["see"][m.near[m.near < len(d["p"])], m.coat])/255*LIT*d["even"].reshape(-1, 4)[(m.coat+1)*(len(d["even"])//int(d["rings"][0]+3*d["rings"][1]))-1, :3]; k = np.exp(view.v[3]); full = light(m.rgb)*lit
    def shade(q, off):
        u = view(q); return np.stack([map_coordinates(full[..., i], [np.clip(m.seam(u[:, 0])+off*k, 0, full.shape[0])-.5, u[:, 0]-.5], order=1, mode="nearest") for i in range(3)], 1)
    def shade_(q): u = view(q); return map_coordinates(full.sum(2), [u[:, 1]-.5, u[:, 0]-.5], order=1, mode="nearest")
    lip = np.median(shade(skin.p[m.rim], .16), 0); eye = np.zeros(len(d["p"]), bool)
    if any(l.get("as") == "eye" for l in limbs): ids = [sum(max(1, len(q["joints"])-1) for q in limbs[:i]) for i, l in enumerate(limbs) if l.get("as") == "eye"]; eye = (d["seen"]["own"][:, 0, 0] == -127) & np.isin(d["bind"]["bone"][:, 0], ids) & (d["bind"]["weight"][:, 0] == 65535)
    if eye.any(): c = d["colour"][eye][:, :3]; g = c.sum(1); white = np.median(c[g > np.quantile(g, .8)], 0)
    else: white = np.full(3, .72)*(.35+.65*lip/lip.max())
    dark = lambda c, f: c*np.maximum(f, 1e-4)[..., None]**(1.5-.8*c/np.max(c, -1, keepdims=True))      # a shadow in blue skin is a deeper blue, in red skin a deeper red
    parts, acts = [], [[m.near, m.step, m.lights]]; at = skin.many; blank = np.zeros(1, d["seen"].dtype) if d["seen"].ndim == 1 else np.zeros((1, d["seen"].shape[1]), d["seen"].dtype); blank["own"][:, 0, 0], blank["own"][:, 0, 3] = -127, -127
    def add(p, f, c, step, light_=None, bone=None, middle=None):
        """One thing behind the lips, on the bone of the head, with what every muscle does to it."""
        nonlocal at
        a, b_, c_ = (p[f[:, i]] for i in range(3)); n = np.cross(b_-a, c_-a); n = unit(np.stack([np.bincount(f.ravel(), np.repeat(n[:, i], 3), len(p)) for i in range(3)], 1)); w = np.zeros(len(p), d["bind"].dtype); w["bone"][:, 0] = head if bone is None else bone; w["weight"][:, 0] = 65535; w["middle"] = (p if middle is None else np.tile(middle, (len(p), 1)))*d["_height"]/170; parts.append((p, n, f, c(n) if callable(c) else c, np.repeat(blank, len(p), 0), w)); acts.append([at+np.arange(len(p)), step, np.zeros(step.shape[:2], "f4") if light_ is None else light_]); at += len(p)
    follow = []; where = np.full(skin.many, -1); where[m.near] = np.arange(len(m.near)); size = np.cbrt(S.prod())
    pull = [np.where(where[e][None, :, None] >= 0, m.step[:, np.maximum(where[e], 0)], 0) for e in (m.rim, m.low)]; back_ = (pull[0]+pull[1])/2
    for edge, up in ((m.rim, 1), (m.low, -1)):                           # the lips go on inward, and round the teeth to where above and below meet, so that nobody looks through into a cheek
        q = skin.p[edge]; i = where[edge]; step = np.where(i[None, :, None] >= 0, m.step[:, np.maximum(i, 0)], 0); s = np.minimum(np.arange(len(q)), np.arange(len(q))[::-1])/len(q); thin = smooth(0, .12, s)[:, None]; inw = -body["n"][edge].astype(float)*[1, 1, 0]; inw = unit(gaussian_filter1d(unit(inw), .02*len(q), axis=0, mode="nearest")+[0, .3, 0]); rows = [q]+[q+size*(a*inw*(.6+.4*thin)+[0, 0, up*h]*(.25+.75*thin)) for a, h in WALL]; mid = np.mean(skin.p[np.concatenate((m.rim, m.low)), 0]); rows += [np.stack((mid+(q[:, 0]-mid)*wide_, q[:, 1].min()+(q[:, 1]-q[:, 1].min())*.6+size*a, q[:, 2]+size*h*up*thin[:, 0]*(1 if up > 0 else .6)-size*(h < 0)*up*.2), 1) for a, h, wide_ in POCKET]; n = len(q); many = len(rows); f = np.concatenate([np.stack((a, b_, c_), 1) for r in range(many-1) for i0 in [r*n+np.arange(n-1)] for a, b_, c_ in ((i0, i0+1, i0+n+1), (i0, i0+n+1, i0+n))]); f = f if up < 0 else f[:, ::-1]; near_ = shade(q, -.1*up)
        follow.append((at+np.arange(n*many), np.tile(i, many))); add(np.concatenate(rows), f, np.concatenate([dark(near_, np.full(n, g)) for g in (1, .45, .16, .12, *np.geomspace(.11, .03, many-4))]), np.concatenate([step*(1-g)+back_*g for g in (*[0]*(many-3), .3, .7, 1)], 1))
    n = len(m.rim); i = np.arange(n-1); veil = at; follow.append((at+np.arange(2*n), np.tile(where[m.rim], 2))); q = skin.p[m.rim]; move = np.where(where[m.rim][None, :, None] >= 0, m.step[:, np.maximum(where[m.rim], 0)], 0); add(np.concatenate((q, q)), np.concatenate((np.stack((i, i+1, i+n+1), 1), np.stack((i, i+n+1, i+n), 1))), np.tile(dark(lip, np.full(1, .1)), (2*n, 1)), np.tile(move, (1, 2, 1)))      # open lips are no outline: a veil without any width, which only the outline of the figure sees drawn down to the lower lip
    high = np.interp(b[:, 0], *_line(b)[:2]); deep = b[:, 1]-np.interp(b[:, 0], *_line(b)[::2])
    out_ = skin.p[m.near]; cover = cKDTree(out_[:, ::2]); reach = lambda p: -np.quantile(-out_[cover.query(p[:, ::2], 24, workers=hands())[1], 1], .9, axis=1)      # where the skin lies in front of a place
    b, tooth = toothed(b, t); sit = lambda v: c1+(v-c0) @ J.T; hard = sit(b[TEETH:BALLS]); back = max(0, float(np.max(reach(hard)+.2*size-hard[:, 1])))      # teeth keep their form, and as one they stay behind the skin
    bites = {}
    # Each upper tooth ends on the line the pictures draw of the row, as low, as level and as round, is as wide as they draw it and has their colour.
    from .looks import bite, floor, row, seams, sill
    floors = {w: floor(q.picture, q.marks, k) for w, q in m.shown.items()}
    upper = moves["jawOpen"][TEETH:BALLS, 2] > -.02; tops = np.array([i for i in range(tooth.max()+1) if upper[tooth == i].mean() > .5]); x0 = view(c1[None])[0, 0]; some = {w: e for w, q in m.shown.items() if len(e := bite(q.picture, q.marks, k)) > 5}; bent, fall = np.zeros(3), {}
    def across(): q = view(sit(b[TEETH:BALLS])); return [np.array([g(q[tooth == i, c])/k for i in tops]) for g, c in ((np.min, 0), (np.max, 0), (np.max, 1))]
    if some:
        e = np.concatenate(list(some.values())); x, y = (e[:, 0]-x0)/k, e[:, 1]/k; A = np.stack((np.ones(len(x)), x, x*x), 1); bent[0] = np.median(y); line = lambda x: bent[0]+bent[1]*x+bent[2]*x*x
        for _ in range(12): w = 1/(1+((y-A @ bent)/.08)**2); bent = np.linalg.solve((A.T*w) @ A+np.diag([.01, 2, 2]), A.T @ (w*y)+[.01*np.median(y), 0, 0])
        for w, e in some.items(): x = (e[:, 0]-x0)/k; fall[w+LOW] = float(np.clip(np.median((e[:, 1]/k-line(x))[np.abs(x) < 1.3] if (np.abs(x) < 1.3).any() else 0), -.3, .4))
        lo, hi, _ = across(); o = np.argsort(lo+hi); cut = (hi[o][:-1]+lo[o][1:])/2-x0/k; found = [seams(m.shown[w].picture, x0+k*(at__ := np.arange((e[:, 0].min()-x0)/k, (e[:, 0].max()-x0)/k, .03)), k*(line(at__)+fall[w+LOW]), k) for w, e in some.items()]
        def fits(wide, aside):      # how dark the pictures are where the seams between the teeth would lie
            at__ = x0+k*(cut*wide+aside); got = [np.interp(at__[on], *f)[None] for f in found if (on := (at__ > f[0][0]) & (at__ < f[0][-1])).any()]; return np.mean(np.concatenate(got, 1)) if got else 0
        tries = [(fits(w, a)-.02*abs(w-1)-.02*abs(a), w, a) for w in np.arange(.7, 1.16, .02) for a in np.arange(-.2, .21, .04)]; best, wide, aside = max(tries); wide, aside = (wide, aside) if best > .03 else (1., 0.); tell("row", round(float(best), 3), round(float(wide), 2), round(float(aside), 2))
        side = np.sign(view(sit(c0[None]+[.5, 0, 0]))[0, 0]-x0); b[GUMS:BALLS, 0] = c0[0]+(b[GUMS:BALLS, 0]-c0[0])*wide+side*aside/size
        white = np.quantile([np.median(light(e[np.abs(e[:, 0]-x0) < 1.2*k, 2:]), 0) for e in some.values() if (np.abs(e[:, 0]-x0) < 1.2*k).any()] or [white/lit/.9], .85, axis=0)*lit/.9; hard = sit(b[TEETH:BALLS]); back = max(0, float(np.max(reach(hard)+.2*size-hard[:, 1])))
    lo, hi, ends_ = across(); q = view(sit(b[TEETH:BALLS])); mid_ = np.array([(q[tooth == i, 0].mean()-x0)/k for i in range(tooth.max()+1)]); o = np.argsort(mid_[tops]); tops, ends_ = tops[o], ends_[o]; give_ = 0*ends_
    if some:
        on = np.abs(mid_[tops]) < np.quantile(np.abs(np.concatenate(list(some.values()))[:, 0]-x0)/k, .95)+.2
        if on.any(): give_ = np.interp(mid_[tops], mid_[tops][on], np.clip((line(mid_[tops])-ends_)[on], -.5, .6))
    full_ = max(some, key=lambda w: np.median(some[w][:, 1])-part(m.shown[w].marks, "mouth")[:3, 1].mean()) if some else None      # the picture that shows the most of each tooth gives them their face
    if full_ and np.median(some[full_][:, 1])-part(m.shown[full_].marks, "mouth")[:3, 1].mean() < .3*k: full_ = None
    def lower(use):      # a tooth goes as one, and the gums go with the teeth beside them
        x = (view(sit(b[use]))[:, 0]-x0)/k; own = (use >= TEETH) & (use < BALLS); x[own] = mid_[tooth[use[own]-TEETH]]; return np.stack((0*x, 0*x, -np.interp(x, mid_[tops], give_)), 1)
    tell("teeth", give_.round(2).tolist(), white.round(3).tolist())
    def piece(mine, c, own):
        """Part of the measured head, laid in place. Gums and teeth are hard and keep their form. At rest the lower ones hang a little apart from the upper ones, as in every quiet jaw."""
        f = t[mine[t].all(1)]; use, f = np.unique(f, return_inverse=True); f = f.reshape(-1, 3); q = b[use]; low, down = smooth(0, .03, -moves["jawOpen"][use, 2])[:, None], lower(use); w_ = 1. if own else smooth(.3, 1.3, deep[use])[:, None]; put = lambda v: (sit(v)+[0, back, 0]+down+low*np.array([0, .12, -.28])*size+(own and full_ is not None)*(1-low)*np.array([0, .1, .22])*size)*w_+(0 if own else laid(v)*(1-w_)); home = put(q); p = home.copy()
        if at_[mine][0] < TEETH: p[:, 1] = np.maximum(p[:, 1], reach(p)+.4*size)
        go = np.stack([(put(q+moves[w][use])-home if np.abs(moves[w][use]).max() > 1e-4 else 0*p)-np.array([0, 0, fall.get(w, 0)])*(1-low)*w_ for w in m.words]).astype("f4")
        # Where a muscle moves the skin, they stay behind it too: what is soft gives way place by place, teeth as one.
        soft = at_[mine][0] < TEETH; had = 0 if soft else max(0, float(np.max(reach(p)+.3*size-p[:, 1])))
        def under(w):
            if max(np.abs(go[w]).max(), np.abs(m.step[w]).max()) < .02: return
            moved_ = out_+m.step[w]; to_ = p+go[w]; i_ = cKDTree(moved_[:, ::2]).query(to_[:, ::2], 24)[1]; give = np.maximum(-np.quantile(-moved_[i_, 1], .9, axis=1)+.3*size-to_[:, 1], 0); go[w][:, 1] += give if soft else max(0, give.max()-had)
        together(under, list(range(len(m.words))))
        # What is soft lies behind the teeth in front of it, however far those went back.
        def past(q, w):
            t_ = bites["p"]+(bites["go"][w] if w is not None else 0); far_, i_ = cKDTree(t_[:, ::2]).query(q[:, ::2], 12, distance_upper_bound=.6*size); y_ = np.r_[t_[:, 1], -9e9][i_].max(1); return np.where(q[:, 1] < np.where(np.isfinite(far_[:, 0]), y_, -9e9)+.2*size, y_+.2*size-q[:, 1], 0)
        if not soft: bites.update(p=p, go=go.copy(), high=low[:, 0] < .5, hung=go[:, low[:, 0] > .5].mean(1))
        if not soft: ids = tooth[use-TEETH]; far_ = np.bincount(ids, q[:, 1])/np.maximum(np.bincount(ids), 1); front = ~upper[use-TEETH] & (far_-q[:, 1].min() < 1.2)[ids]
        for word in () if soft else m.shown:      # in a look the lower ones in front stay behind the lip, and what a picture shows of them is laid before them
            w = m.words.index(word+LOW)
            h_ = m.words.index(word+HIGH); v, r = view(p+go[w]+go[h_]), view(skin.p[m.low]+pull[1][w]+pull[1][h_]); o = np.argsort(r[:, 0]); go[w][:, 2] -= front*np.maximum((np.interp(v[:, 0], r[o, 0], r[o, 1])-v[:, 1])/k+.2, 0)
        if soft and bites:
            more = past(p, None); p[:, 1] += more
            def then(w):
                if np.abs(go[w]).max() > .02 or np.abs(bites["go"][w]).max() > .02: go[w][:, 1] += past(p+go[w], w)
            together(then, list(range(len(m.words))))
        add(p, f, c(use, q), go)
    at_ = np.arange(len(b)); seen = (b[:, 2]-high < 1.5) | (deep > 2.5) & (b[:, 2]-high < 3.5)      # what lies right behind the skin beside the nose and the eyes never shows
    piece((at_ >= TEETH) & (at_ < BALLS), lambda i, q: lambda n: np.maximum(dark(np.where((upper[i-TEETH] & (full_ is not None))[:, None], lip*white.max()/lip.max()*.4, white), np.exp(-(np.maximum(q[:, 1]-q[:, 1].min()-.25, 0)/np.where(upper[i-TEETH], 1.2, .6))**2)*(.55+.45*np.clip(-n[:, 1], 0, 1))*.9), dark(lip, np.full(1, .09))), True)
    piece(seen & (at_ >= GUMS) & (at_ < TEETH), lambda i, q: lambda n: dark(lip, .04+.10*np.exp(-np.maximum(q[:, 1]-c0[1]-.8, 0)/1.6)*(.55+.45*np.clip(-n[:, 1]*.6+n[:, 2]*.6, 0, 1))), True)
    solids = []
    def under_(q, skin_, gum): d_, i_ = cKDTree(skin_[:, ::2]).query(q[:, ::2], 8); return np.maximum(skin_[i_, 1].max(1)+(.12+.13*gum)*size-q[:, 1], 0)*np.maximum(gum, smooth(.2*size, .08*size, d_[:, 0]))      # what a lip lies on never comes through it
    def lay(p_, f_, tint, solid_, gum, go_, tone_):
        solids.append((at+np.arange(len(p_)), solid_)); p_[:, 1] += under_(p_, out_, gum)
        def still_(w):
            if max(np.abs(go_[w]).max(), np.abs(m.step[w]).max()) > .02: go_[w][:, 1] += under_(p_+go_[w], out_+m.step[w], gum)
        together(still_, list(range(len(m.words)))); add(p_, f_, tint, go_, tone_)
    def before(v): u = view(v); far = (v-view.mid) @ view.turn[1]; x = np.linspace(u[:, 0].min(), u[:, 0].max(), 90); z = np.array([far[np.abs(u[:, 0]-q) < .12*k].min(initial=np.inf) for q in x]); ok = np.isfinite(z); return x, gaussian_filter1d(np.interp(x, x[ok], z[ok]), 2.5, mode="nearest")-.13*size
    if full_:
        way = bites["go"][:, bites["high"]].mean(1); there = way[m.words.index(full_+HIGH)]+way[m.words.index(full_+LOW)]; v = bites["p"][bites["high"]]+there;
        p_, f_, tint, solid_, gum = row(m.shown[full_].picture, m.shown[full_].marks, view, before(v), lambda im: light(im)*lit); own_ = np.median(some[full_][:, 2:].mean(1)); tone_ = np.zeros((len(m.words), len(p_)), "f4")
        for w, e in some.items(): tone_[m.words.index(w+LOW)] = np.clip(np.log(np.median(e[:, 2:].mean(1))/own_), -.8, .3)
        lay(p_-there, f_, tint, solid_, gum, np.repeat(way[:, None], len(p_), 1).astype("f4"), tone_); tell("row", full_, len(p_))
    best = max(floors, key=lambda w: (floors[w][:, 1]-floors[w][:, 2]).sum(), default=None)      # and the one that shows the most of the lower teeth gives those
    if best and len(floors[best]):
        way = bites["hung"]; there = way[m.words.index(best+HIGH)]+way[m.words.index(best+LOW)]; e = floors[best]; p_, f_, tint, solid_, gum, dot = sill(m.shown[best].picture, e, view, before(bites["p"][~bites["high"]]+there), lambda im: light(im)*lit); p_ = p_-there; go_ = np.repeat(way[:, None], len(p_), 1).astype("f4"); tone_ = np.zeros(go_.shape[:2], "f4"); shows = lambda e, x: np.interp(x, e[:, 0], gaussian_filter1d(median_filter((light(e[:, 3:])*lit).mean(1), 9, mode="nearest"), 4., mode="nearest")); wide_ = dot.max()+1; from_ = np.linspace(e[0, 0], e[-1, 0], wide_); at_top = np.interp(from_, e[:, 0], e[:, 2]); had = view(p_[:wide_]+there)
        for word, e in floors.items():      # as high as each picture shows them and as light, and behind the lip where it shows none
            w = m.words.index(word+LOW); there = way[w]+way[m.words.index(word+HIGH)]; rim_ = skin.p[m.low]+pull[1][w]+pull[1][m.words.index(word+HIGH)]; r = view(rim_); o = np.argsort(r[:, 0]); far = lambda q: (q-view.mid) @ view.turn[1]; v = p_[:wide_]+there
            if len(e): nearer = gaussian_filter1d(np.clip(np.interp(view(v)[:, 0], r[o, 0], far(rim_)[o])+.3*size-far(v), -1.2*size, 0), 6, mode="nearest"); go_[w][:, 1] += nearer[dot]; v[:, 1] += nearer      # right behind the lip, so that from above no more of them shows than there is
            v = view(v); x, y = v[:, 0], v[:, 1]+at_top-had[:, 1]; to = np.maximum(np.interp(x, r[o, 0], r[o, 1])+.15*k, y)
            if len(e): on = np.abs(x[:, None]-e[None, :, 0]).min(1) < .1*k; to = np.where(on, np.interp(x, e[:, 0], e[:, 2]), to); tone_[w] = np.clip(np.log(shows(e, x)/shows(floors[best], from_)), -1, 1)[dot]
            go_[w][:, 2] -= gaussian_filter1d((to-y)/k, 3, mode="nearest")[dot]; tell("floor", word, best, len(e), ((to-y)/k)[::max(1, wide_//9)].round(2).tolist())
        lay(p_, f_, tint, solid_, gum, go_, tone_)
    rounds_ = rounded(skin, d, limbs, m.tone, lambda q: np.maximum(shade_(q), 1e-3), list(m.shown.values()), view, m.seen, lambda i: (body["seen"]["at"][i, m.coat]/65535*2-.5)*d["start"][m.coat][2:]); drawn, more_ = {}, []
    if m.shown:
        from .looks import lid, posed
        all_ = np.zeros((skin.many, 4), "f4"); bones_ = dict(zip([l["name"] for l in limbs], np.cumsum([0]+[max(1, len(l["joints"])-1) for l in limbs])))
        for q in rounds_: all_[q[1], :3] += q[2]
        at__ = {}
        for word in m.shown: go = all_.copy(); go[m.near, :3] += m.step[m.words.index(word+HIGH)]+m.step[m.words.index(word+LOW)]; at__[word] = posed(skin.p, body["bind"], limbs, {"all": go}, [("all", 1)], {q["name"]: 1. for q in limbs})
        for l in limbs:
            e, c = 0 if l["joints"][0][0] < 0 else 1, np.array(l["joints"][0])
            for word, look in m.shown.items():
                if l.get("as") != "lid" or look.lids[e] != 1: continue
                first = l["name"] not in drawn; p_, go_, f_, tint, solid_ = lid(look.picture, part(m.marks, ("left_eye", "right_eye")[e]), at__[word], skin.f, view, c, l["goes"], l["radii"][0], lambda im: light(im)*lit, m.lips.hidden, .05 if first else .12, .55 if first else .8, part(m.marks, ("left_brow", "right_brow")[e])); here = at+np.arange(len(p_)); solids.append((here, solid_)); go = np.zeros((len(m.words), len(p_), 3), "f4")
                if first: drawn[l["name"]] = here, go_, go      # the first picture with this eye shut shows how it blinks, any other has its own
                else: k_ = m.words.index(word+HIGH); go[k_] = go_; drawn[l["name"]][2][k_] = -drawn[l["name"]][1]; more_.append((here,))
                add(p_, f_, tint, go, bone=bones_[l["name"]], middle=c)
    out, to = together_again(d, skin, body, parts); names, rows = [], []
    for i, q in solids: out["seen"]["own"][to[i], 0, 2] = np.maximum(1, np.round(127*q))
    hem = to[veil+n+np.arange(n)]; out["seen"]["own"][hem, 0, 2] = -1; out["seen"]["at"][hem, 0] = np.stack((to[m.low] & 65535, to[m.low] >> 16), 1)
    for k, word in enumerate(m.words):
        i = np.concatenate([a[0] for a in acts]); go = np.concatenate([a[1][k] for a in acts]); tone = np.concatenate([a[2][k] for a in acts]); on = np.flatnonzero((np.abs(go).max(1) > .004) | (np.abs(tone) > .02)); r = np.zeros(len(on), ACT); r["at"] = to[i[on]]; r["go"] = np.round(go[on]*FINE); r["light"] = np.round(tone[on]*FINE); names.append((word, len(on))); rows.append(np.sort(r, order="at"))
    for name, i, go, tone in rounds_:
        if name in drawn: i, go, tone = np.r_[i, drawn[name][0]], np.concatenate((go, drawn[name][1])), np.r_[tone, np.zeros(len(drawn[name][0]))]
        r = np.zeros(len(i), ACT); r["at"] = to[i]; r["go"], r["light"] = np.round(go*FINE), np.round(tone*FINE); names.append((name, len(i))); rows.append(np.sort(r, order="at")); tell("round", name, len(i), "out", round(float(np.abs(go).max()), 2), "light", np.percentile(tone, [0, 50, 100]).round(2).tolist())
    out["acts"] = np.concatenate(rows); out["does"] = json.dumps(dict(rows=names, smile=round(m.rest, 3), looks={w: np.round(q.lids, 3).tolist() for w, q in m.shown.items()}, front=m.name, **({"parts": m.parts} if m.shown else {}), **({"lashes": int(min(to[i].min() for i, _, _ in drawn.values()))} if drawn else {}))); tell("mouth", len(out["p"])-len(d["p"]), "points", len(out["acts"]), "rows", "smiles", round(m.rest, 2))
    if m.lips: m.lips.at = to[m.near]; m.lips.behind = [(to[i], j) for i, j in follow]; m.lips.lids = [to[i] for i, _, _ in drawn.values()]+[to[a[0]] for a in more_]
    return out, to, m.shown, m.lips


ACT = np.dtype([("at", "<u4"), ("go", "<i2", 3), ("light", "<i2")])


def toothed(b, t):
    """The measured head with teeth whose corners are nearly square, as teeth are drawn and mostly are, so that between two of them only a seam shows. Also which tooth each of their points is of."""
    n = BALLS-TEETH; f = t[(t >= TEETH).all(1) & (t < BALLS).all(1)]-TEETH; own = connected_components(coo_matrix((np.ones(2*len(f)), (f[:, :2].T.ravel(), f[:, 1:].T.ravel())), (n, n)), directed=False)[1]; b = b.copy(); p = b[TEETH:BALLS]; mid = np.array([p[own == i].mean(0) for i in range(own.max()+1)]); upper = mid[:, 2] > np.median(mid[:, 2])
    for i, c in enumerate(mid):
        if c[1] > mid[:, 1].min()+1.6: continue                              # the ones in front
        beside = np.flatnonzero((upper == upper[i]) & (np.arange(len(mid)) != i)); a = mid[beside[np.argsort(np.linalg.norm(mid[beside]-c, axis=1))[:2]]]; along = unit((a[1]-a[0])[None]*[1, 1, 0])[0]; mine = np.flatnonzero(own == i); q = p[mine]; s = (q-c) @ along; h = (q[:, 2]-q[:, 2].min()) if upper[i] else (q[:, 2].max()-q[:, 2])
        rows = np.linspace(0, .9, 19); near = np.abs(h[:, None]-rows) < .09; lo, hi = (np.array([g(s[k]) if k.any() else np.nan for k in near.T]) for g in (np.min, np.max)); ok = np.isfinite(lo); full = [s[h < 1.].min(), s[h < 1.].max()]; keep = 1-.07*np.exp(-h/.05); l_, h_ = np.interp(h, rows[ok], lo[ok]), np.interp(h, rows[ok], hi[ok])
        wide = np.where(s < 0, full[0]/np.minimum(l_, -.05), full[1]/np.maximum(h_, .05)); b[TEETH+mine] += (s*(np.clip(wide*keep, 1, 1.6)-1)*smooth(1.2, .8, h))[:, None]*along
    return b, own


def _seam():
    from .head import L
    return [L[i] for i in (60, 61, 62, 63, 64)]


def _line(b): q = b[_seam()]; q = q[np.argsort(q[:, 0])]; return q[:, 0], q[:, 2], q[:, 1]


def _front(): m = np.zeros(26719, bool); m[muscles()[4]] = True; return m


def set_face(here, height, tell=lambda *a: None, files=None):
    """Give the figure kept in a folder its mouth and the muscles of its face, once for the pictures of looks it has. True when it has new ones."""
    from .overlay import View
    from .shared import said, whole
    with np.load(here/"worn.npz") as z: d = {k: z[k] for k in z.files}
    if not (here/"overlay.npz").is_file(): return False
    if files is None:
        words = said(here/"reading.json").get("looks") if (here/"reading.json").is_file() else None
        files = {p.stem: p for p in sorted((here/"looks").glob("*.jpg")) if not p.is_symlink() and (words is None or p.stem in words)}
    h = sha256()
    for w, p in sorted(files.items()): h.update(w.encode()+Path(p).read_bytes())
    of = f"{VERSION} {h.hexdigest()}"; still = here/"still.npz"; undo = None
    tried = json.loads(str(d.pop("does", "{}"))); same = tried.get("of") == of
    if same and ("acts" not in d or tried.get("front")): return False
    with np.load(here/"overlay.npz") as z: names = json.loads(str(z["names"])); marks = {k: np.array(q) for k, q in json.loads(str(z["marks"])).items()}; views = {n: View(v, float(f), m) for n, v, f, m in zip(names, z["v"], z["far"], z["mid"])}
    if same or "acts" in d and not still.is_file():
        from .sight import front_view
        if tried.get("front") or not (front := front_view(names, views, marks)): return False
        with whole(here/"worn.npz") as file: np.savez(file, **d, does=json.dumps(dict(tried, front=front)))
        return True
    if "acts" in d:                                                        # only a successful fit changed the face
        with np.load(still) as z: was = {k: z[k] for k in z.files}
        if str(was["key"]) != str(d["key"]): return False
        went = was.pop("went")
        for k in [k[:-3] for k in was if k.endswith("@on")]: q = d[k][went]; q[was.pop(k+"@on")] = was.pop(k); was[k] = q
        undo = len(d["p"]), went
        d = was
    before = dict(d)
    coats = [np.asarray(Image.open(q)) for q in sorted(here.glob("coat-*.png"))]; d["_height"] = height; d["piece_"] = np.r_[d["piece"], np.full(len(d["p"])-int(d["skin"]), -1)]; made = expressive(d, json.loads(str(d["limbs"])), names, views, marks, coats, tell, files, lambda n: Image.open(here/"around"/n).convert("RGB")); new = {k: v for k, v in (made[0] if made else d).items() if k not in ("_height", "piece_")}
    if made or undo: touch.renumber(here, d["key"], made[1] if made else None, undo)
    if made:
        many = len(before["p"]); went = made[1][:many]; kept = {}
        for k, q in before.items():                                      # of what every point has, only where it changed
            if len(np.shape(q)) and len(q) == many and len(new[k]) == len(new["p"]): i = np.flatnonzero((new[k][went].view("u1").reshape(many, -1) != q.view("u1").reshape(many, -1)).any(1)); kept[k+"@on"], q = i, q[i]
            kept[k] = q
        with whole(still) as file: np.savez(file, **kept, went=went)
    new["does"] = json.dumps({**(json.loads(str(new["does"])) if made else {}), "of": of})
    with whole(here/"worn.npz") as file: np.savez(file, **new)
    if made and made[2]:
        from .looks import settled
        settled(here, made[2], made[3], tell)
    return bool(made)


# ---- what it does in a film ---------------------------------------------------------------
class Face:
    """The muscles of a finished figure, ready for the chip."""

    def __init__(self, acts, does, scale):
        """`scale` is how many metres a centimetre of the figure is."""
        self.table = np.zeros(len(acts), CHANGE); self.table["at"] = acts["at"]; self.table["p"] = acts["go"]*np.float32(scale/FINE); self.table["n"][:, 0] = acts["light"]*np.float32(1/FINE); self.table.setflags(write=False)
        self.smile = float(does.get("smile", 0)); self.rows, a = {}, 0
        for name, n in does["rows"]: self.rows[name] = a, n; a += n
        self.looks, self.front = does.get("looks", {}), does.get("front"); self.lids = {k: self.rows.pop(k) for k in [k for k in self.rows if k.endswith("_lid")]}; first = does.get("lashes", 1 << 40); self.lids = {k: (a, m := int((acts["at"][a:a+n] < first).sum()), a+m, n-m) for k, (a, n) in self.lids.items()}; from .portrait import VISEMES
        told = {w: VISEMES[w[4:]] for w in self.looks if w.startswith("say_") and w[4:] in VISEMES}; self.sounds = [None, *told], np.array([[0, 0, 0, 0, .3], *[[*v[:3], float(v[0] < .015 < v[1]), .3] for v in told.values()]]).T

    def said(self, a, r, e, l, seal):
        """A sound as a mix of those whose pictures this figure has, `say_O` and the like, by how open, round, spread and shut each of them is. A look for a sound is only its mouth."""
        want = np.array([a, r, e, seal, .3]); x, _ = nnls(self.sounds[1]*[[1], [1], [.6], [1], [1]], want*[1, 1, .6, 1, 1]); return {**{w+LOW: float(v) for w, v in zip(self.sounds[0], x) if w}, "tongue": l}

    def felt(self, f):
        """A feeling as muscles, or as the looks its pictures taught this figure, where its words are theirs."""
        from .head import feeling
        f = dict(like=f) if isinstance(f, str) else dict(f); said = f.pop("like", None)
        def named(word):
            if word in self.looks: return word
            full = lambda w: w.lower().replace("-", "_")
            short = lambda w: "".join(c for c in w.lower() if c.isalpha())
            match = [w for w in self.looks if full(w) == full(word)]
            if not match and word.isalpha(): match = [w for w in self.looks if short(w) == word.lower()]
            if len(match) == 1: return match[0]
        parts = [said] if said in self.looks else re.findall(r"[\w-]+", said or ""); known = [named(w) for w in parts]; words = [w for w in known if w]
        if not words: return feeling({**({"like": said} if said else {}), **f})
        rest = " ".join(w for w, name in zip(parts, known) if not name); q, much = {}, 1/len(words)*(.55 if re.search("about|almost|slightly|little", rest.lower()) else 1)
        for w in words:
            q[w+HIGH] = q[w+LOW] = much
            for side, v in zip(("_R", "_L"), self.looks[w]): k = "eyeBlink"+side if v > 0 else "eyeWide"+side; q[k] = q.get(k, 0)+much*abs(v)/(1 if v > 0 else WIDE)
        return {**q, **f}

    def amounts(self, face, t):
        """How much each muscle does at a time, and how far eyes and lids go: `gaze` in degrees to its left and up, and how far each lid is shut."""
        from .head import expression
        from .schema import EXPRESSION, Problem, check_speech
        face = {k: v for k, v in (face or {}).items() if v is not None}
        if not face: return {}, {}
        if "speech" in face: check_speech(face["speech"])
        for k in face.keys()-EXPRESSION["properties"].keys()-{"feel"}: raise Problem("face."+k, "Try "+", ".join(("feel", *EXPRESSION["properties"])))
        def told(f):
            q = {"smile": 0., "brows": 0., "eyeBlink": 0., **self.felt(f)}; q["shut"] = q.pop("blink", 0); q["full"] = float(any(q.values()) and not any(k.endswith(HIGH) for k in q)); return q      # a look from a picture is whole as it is
        feel = face.get("feel"); keyed = isinstance(feel, (list, tuple)); none = {"smile": 0., "brows": 0., "eyeBlink": 0., "full": 0.}; w = dict(seed=0, feel=[[a, told(f)] for a, f in feel] if keyed else none if feel is None else told(feel), **{k: face[k] for k in ("speech", "mouth") if k in face}, **({"sounds": self.said} if len(self.sounds[0]) > 2 else {})); q = expression(w, t)
        full = q.pop("full", 0)
        get = lambda k: float(face.get(k, 0)); out = {}; eyes_ = {"look": [q.pop("right", 0.), q.pop("up", 0.)]}; shut = q.pop("shut", 0.)
        for k, v in q.items():
            for name in ([k] if k in self.rows or k.endswith(("_L", "_R")) else [k+"_L", k+"_R"] if k+"_L" in self.rows or k.startswith(LEFT_OUT) else [k]):
                if name in self.rows or name.startswith(LEFT_OUT): out[name] = out.get(name, 0)+float(v)
                else: raise Problem("face.feel."+k, "Try smile or a shape from describe feel")
        rest = self.smile*full                                         # a feeling takes the place of the smile it has at rest
        for name in ("mouthFunnel", "mouthPucker"):                    # and lips that lie wide in a smile make themselves less round
            if name in out: out[name] *= 1-.65*self.smile
        for side, k in (("_L", 1), ("_R", -1)):
            s = get("smile")+k*get("smirk"); up = get("brow")+get("brow_left" if k > 0 else "brow_right"); had = out.pop("mouthSmile"+side, 0)
            more = {"mouthSmile": max(0, s)+had*(1-.5*rest)-rest*max(0, 1-had/.25), "mouthFrown": max(0, -s), "cheekSquint": .5*max(0, s), "browInnerUp": 0, "browOuterUp": max(0, up), "browDown": max(0, -up)}
            for name, v in more.items(): out[name+side] = out.get(name+side, 0)+v
            if "browInnerUp"+side not in self.rows: out["browInnerUp"] = out.get("browInnerUp", 0)+.5*max(0, up); out.pop("browInnerUp"+side, None)
            eyes_["shut"+side] = min(1, max(shut, get("blink"))+out.pop("eyeBlink"+side, 0)-WIDE*out.pop("eyeWide"+side, 0)); turn = [out.pop("eyeLook"+a+side, 0) for a in ("Out", "In", "Up", "Down")]; eyes_["look"+side] = [24*k*(turn[0]-turn[1]), 20*(turn[2]-turn[3])]
        full = max(0., min(1., full)); out = {k: v*(1+(STRONG-1)*full) if k.startswith("brow") and not k.endswith((HIGH, LOW)) else v for k, v in out.items()}
        if "gaze" in face: eyes_["look"] = [a+40*b for a, b in zip(eyes_["look"], face["gaze"])]
        return {k: v for k, v in out.items() if abs(v) > 1e-3 and k in self.rows}, eyes_

    def __call__(self, face, t, limbs, held):
        """The rows of the table a pose takes and how much of each, and the turns of eyes and lids. `held` tells how each of them is turned already, as it looks round and blinks."""
        much, eyes_ = self.amounts(face, t); turns = {}
        for l in limbs if eyes_ else ():
            side = "_L" if l.joints[0][0] > 0 else "_R"
            if l.kind == "eye" and ("gaze" in face or any(eyes_["look"]) or any(eyes_["look"+side])): a, b = np.add(eyes_["look"], eyes_["look"+side]); turns[l.name] = rotate(0, 0, float(a)) @ rotate(-float(b), 0, 0) @ (np.eye(3) if "gaze" in face else held(l))
            elif l.kind == "lid" and ("blink" in face or eyes_["shut"+side]): q = held(l); was = 0 if "blink" in face else np.degrees(np.arctan2(q[2, 1], q[1, 1])); turns[l.name] = rotate(was+(l.goes-was)*float(eyes_["shut"+side]), 0, 0)
        return [(*self.rows[k], v) for k, v in much.items()], turns
