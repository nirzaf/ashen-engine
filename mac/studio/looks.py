"""A figure learns an expression from a picture of it.

The picture shows the same face from the front as the one the figure has its face from, with another look on it: glad, one lid shut,
a sound on the lips. Where every spot of the skin has gone is read off the two, and how much lighter or darker it got there, as in
a fold beside a mouth. The muscles that come closest say how deep a cheek stands out and how far the jaw is open, and what they
leave over is taken from the picture itself. The word is the name of the picture. No word is known here."""
import re

import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d, map_coordinates, maximum_filter, maximum_filter1d, median_filter, minimum_filter
from scipy.interpolate import PchipInterpolator
from scipy.optimize import lsq_linear
from scipy.spatial import cKDTree

from .crew import hands
from .muscles import Laid, part, smooth
from .threads import together

CORNERS = 0, 3          # the two of the marks of an eye that no lid moves


class Flat:
    """Where every place of a picture comes to lie on another, from a few that belong together."""

    def __init__(self, a, b, loose=2.):
        self.laid = Laid(np.c_[a, np.zeros(len(a))]+np.c_[np.zeros((len(a), 2)), np.arange(len(a)) % 2*1e-3], np.c_[b, np.zeros(len(b))], loose)

    def __call__(self, q): return self.laid(np.c_[q, np.zeros(len(q))])[:, :2]


def pairs(a, b, seam, up):
    """Marks of two pictures that lie on the skin above the line of the lips, or on the skin below it."""
    P, Q = [], []; add = lambda name, some=slice(None): (P.append(part(a, name)[some]), Q.append(part(b, name)[some]))
    for name in ("contour", "left_brow", "right_brow", "nose", "crest"): add(name)
    for name in ("left_eye", "right_eye"): add(name, list(CORNERS))
    lips = part(a, "lips"); y = seam(lips[:, 0]); w = np.ptp(lips[:, 0]); end = (np.abs(lips[:, 0]-lips[:, 0].min()) < .06*w) | (np.abs(lips[:, 0]-lips[:, 0].max()) < .06*w); add("lips", end | ((lips[:, 1] < y) == up)); add("mouth", slice(0, 3) if up else slice(3, 6)); return np.concatenate(P), np.concatenate(Q)


def flow(one, two, a, b, seam, hidden, size):
    """How far every dot of a picture has gone in another one, for the skin above the line of the lips and for what is below it. `hidden` is where something is worn over the skin, `size` how many dots a centimetre is."""
    tall, wide = one.shape[:2]; lo, hi = a.min(0), a.max(0); m = .35*(hi-lo); x0, y0 = np.maximum(np.floor(lo-m), 0).astype(int); x1, y1 = np.minimum(np.ceil(hi+m), (wide, tall)).astype(int); Y, X = np.mgrid[y0:y1, x0:x1]; at = np.stack((X.ravel(), Y.ravel()), 1)+.5
    grey = lambda im: np.log(im.mean(2)+.03); R, E = grey(one), grey(two); eye = np.zeros(X.shape, bool)
    for marks in (a, b):
        for name in ("left_eye", "right_eye"): q = part(marks, name); c, r = q.mean(0), np.maximum(np.ptp(q, axis=0)/2, 1)*[1.25, 1.]; r[1] = max(r[1], .62*r[0]); eye |= (((np.stack((X, Y), -1)+.5-c)/r)**2).sum(-1) < 1
    out = []
    def side(up):
        p, q = pairs(a, b, seam, up); ring = np.array([[x, y] for x in np.linspace(x0, x1, 7) for y in np.linspace(y0, y1, 7) if x in (x0, x1) or y in (y0, y1)]); f = (Flat(np.concatenate((p, ring)), np.concatenate((q, ring)))(at)-at).reshape(*X.shape, 2); line = seam(X[0]+.5)[None]; beside = (X+.5 < seam.ends[0, 0]) | (X+.5 > seam.ends[1, 0]); mine = (((Y+.5 < line) if up else (Y+.5 > line)) | beside) & ~eye & ~hidden[y0:y1, x0:x1]
        for s, odd in ((1.1, .8), (.6, .5), (.35, .25), (.2, .1), (.2, .06)):
            s = s*size; fine = lambda im: im-gaussian_filter(im, 1.5*s); r = fine(gaussian_filter(R, .15*s))[y0:y1, x0:x1]; e_ = fine(gaussian_filter(E, .15*s)); gy, gx = np.gradient(e_)
            for _ in range(8):
                c = [Y+f[..., 1], X+f[..., 0]]; w, wx, wy = (map_coordinates(v, c, order=1, mode="nearest") for v in (e_, gx, gy)); d = r-w; h = mine/(1+(d/odd)**2); blur = lambda v: gaussian_filter(v*h, s); xx, xy, yy, dx, dy = blur(wx*wx)+2e-6, blur(wx*wy), blur(wy*wy)+2e-6, blur(wx*d), blur(wy*d); D = xx*yy-xy*xy; go = np.stack(((yy*dx-xy*dy)/D, (xx*dy-xy*dx)/D), -1); go *= np.minimum(1, .12*size/np.maximum(np.linalg.norm(go, axis=-1, keepdims=True), 1e-6)); sure = np.minimum(xx, yy); sure = sure/(sure+1e-5)*gaussian_filter(mine.astype("f4"), .5*s); go *= sure[..., None]; f = f+np.stack([gaussian_filter(go[..., j], .7*s) for j in (0, 1)], -1)
        # Inside open lips nothing matches, and there the marks know best.
        for q, d_ in zip(*(lambda A, B: (A, B-A))(*(np.concatenate(v) for v in zip(*[(part(a, m_)[i_], part(b, m_)[i_]) for m_, i_ in (("mouth", slice(0, 3) if up else slice(3, 6)),)])))):
            e = d_-f[int(np.clip(q[1]-y0, 0, f.shape[0]-1)), int(np.clip(q[0]-x0, 0, f.shape[1]-1))]; e = e*float(smooth(.12, .3, np.linalg.norm(e)/size)); f = f+e*np.exp(-(((X+.5-q[0])/(.55*size))**2+((Y+.5-q[1])/(.45*size))**2))[..., None]*.8
        return f
    up, low = together(side, [True, False]); return Flow(up, low, x0, y0)


class Flow:
    def __init__(self, up, low, x0, y0): self.up, self.low, self.x0, self.y0 = up, low, x0, y0

    def __call__(self, u, up):
        """How far the dots `u` have gone, `up` is how much each belongs above the lips."""
        c = [u[:, 1]-self.y0-.5, u[:, 0]-self.x0-.5]; take = lambda f: np.stack([map_coordinates(f[..., j], c, order=1, mode="nearest") for j in (0, 1)], 1); return take(self.up)*up[:, None]+take(self.low)*(1-up[:, None])


def told(im, size):
    """How much a picture can tell of where skin has gone: all beside a lip or a brow and nothing on a blank cheek, where only shades wander."""
    r = gaussian_filter(np.log(im.mean(2)+.03), .03*size); r = r-gaussian_filter(r, .3*size); y, x = np.gradient(r); xx, xy, yy = (gaussian_filter(v, .25*size) for v in (x*x, x*y, y*y)); return smooth(np.log(.03), np.log(.4), np.log(np.sqrt(np.maximum(xx*yy-xy*xy, 0))*size**2+1e-9)).astype("f4")


def see(im, at): return np.stack([map_coordinates(im[..., j], [at[..., 1]-.5, at[..., 0]-.5], order=1, mode="nearest") for j in range(im.shape[2])], -1)


def framed(im, marks, rgb, a):
    """A picture and its marks, moved, turned and sized so that the head lies where it does in the other one."""
    still = np.concatenate([part(a, n)[list(CORNERS)] for n in ("left_eye", "right_eye")]+[part(a, "crest"), part(a, "contour")[[0, 1, 15, 16]]]); goes = np.concatenate([part(marks, n)[list(CORNERS)] for n in ("left_eye", "right_eye")]+[part(marks, "crest"), part(marks, "contour")[[0, 1, 15, 16]]]); c = a.mean(0)
    def solve(p, q): u = p-c; A = np.zeros((2*len(u), 4)); A[::2] = np.c_[u[:, 0], -u[:, 1], np.ones(len(u)), 0*u[:, 0]]; A[1::2] = np.c_[u[:, 1], u[:, 0], 0*u[:, 0], np.ones(len(u))]; return np.linalg.lstsq(A, q.ravel(), rcond=None)[0]
    put = lambda v, p: np.stack((v[0]*(p[..., 0]-c[0])-v[1]*(p[..., 1]-c[1])+v[2], v[1]*(p[..., 0]-c[0])+v[0]*(p[..., 1]-c[1])+v[3]), -1); grey = lambda q, s: gaussian_filter(np.log(q.mean(2)+.03), s)
    lo, hi = a.min(0), a.max(0); r = .4*(hi-lo); X, Y = np.meshgrid(np.arange(max(2, lo[0]-r[0]), min(rgb.shape[1]-2, hi[0]+r[0]), 3), np.arange(max(2, lo[1]-r[1]), min(rgb.shape[0]-2, hi[1]+r[1]), 3)); at = np.stack((X.ravel(), Y.ravel()), 1)+.5; best = None
    for v in [solve(still, goes)]+([np.array([1, 0, *c])] if im.shape == rgb.shape else []):
        for s in (4, 1.5):
            R, E = grey(rgb, s), grey(im, s); gy, gx = np.gradient(E); r_ = see(R[..., None], at)[:, 0]
            for _ in range(15):
                q = put(v, at); w, wx, wy = (see(g[..., None], q)[:, 0] for g in (E, gx, gy)); d = r_-w; h = 1/(1+(d/.05)**2); u = at-c; A = np.stack((wx*u[:, 0]+wy*u[:, 1], -wx*u[:, 1]+wy*u[:, 0], wx, wy), 1); v = v+np.linalg.lstsq((A*h[:, None]).T @ A+np.eye(4)*1e-9, (A*h[:, None]).T @ d, rcond=None)[0]
        off = float(np.median(np.abs(d)))
        if best is None or off < best[0]: best = off, v
    v = best[1]; Y, X = np.mgrid[:rgb.shape[0], :rgb.shape[1]]; M = np.array([[v[0], -v[1]], [v[1], v[0]]]); return see(im, put(v, np.stack((X, Y), -1)+.5)), (marks-v[2:]) @ np.linalg.inv(M).T+c, best[0], v


def shut(a, b, one, two):
    """How far shut either eye is, and less than nothing where it is wider open than it was. The one on the left of the picture comes first."""
    out = []
    for name, dot in (("left_eye", "left_pupil"), ("right_eye", "right_pupil")):
        p = part(a, name); w = np.ptp(p[:, 0]); tall = float(p[[4, 5], 1].mean()-p[[1, 2], 1].mean()); grid = lambda x, y, c: np.stack(np.meshgrid(np.linspace(-x, x, 24), np.linspace(*y, 24)), -1)*w+c; tone = lambda im, u: np.log(see(im, u).mean(-1)+.03).ravel(); like = lambda x, y: float(np.corrcoef(x, y)[0, 1]); u = grid(.3, (-.12, .22), part(a, dot)[0])
        if like(tone(one, u), tone(two, u)) < .25: out.append(1.); continue      # the round of the iris is gone
        u = grid(.3, (-.16, .06), p[[1, 2]].mean(0)); go = np.linspace(-.2, .2, 81)*w; x = tone(one, u); fit = [like(x, tone(two, u+[0, d])) for d in go]; out.append(float(np.clip(go[int(np.argmax(fit))]/tall, -.4, .8)))
    return out


def seen_as(coat, drawn, size, crisp, at):
    """How light dots of a picture come out once they are on the figure, as coreWorn in Core.metal shows them. Without a picture, those of the coat it wears. `at` is where both show the same skin."""
    kept = {}
    def tone(im):
        q = im[..., :3].mean(2); wide = gaussian_filter(q, .6*size); return gaussian_filter(np.log(q+.02), .015*size)+crisp*np.clip(np.log((3*q+.02)/(3*wide+.02)), np.log(.3), np.log(3))
    at = at[::7]; mine = tone(coat); mine = mine+np.median(see(tone(drawn)[..., None], at)-see(mine[..., None], at))
    def seen(im, u):
        if im is None: return see(mine[..., None], u)[..., 0]
        if id(im) not in kept: kept[id(im)] = tone(im)
        return see(kept[id(im)][..., None], u)[..., 0]
    return seen


def across(worth, sway=.004):
    """The line from side to side that is worth most: which row it goes through in each column."""
    n = len(worth); best, back, k = worth[:, 0].copy(), [], np.arange(-2, 3)
    for j in range(1, worth.shape[1]): to = np.stack([np.r_[np.full(max(q, 0), -9.), best[max(-q, 0):n-max(q, 0)], np.full(max(-q, 0), -9.)]-sway*q*q for q in k]); q = to.argmax(0); back.append(np.arange(n)-k[q]); best = to.max(0)+worth[:, j]
    at = [int(best.argmax())]
    for q in back[::-1]: at.append(int(np.clip(q[at[-1]], 0, n-1)))
    return np.array(at[::-1])


def floor(im, b, size):
    """The lower teeth in an open mouth. They end where it gets dark above them, and a thin shadow lies where they go behind the lip: for dots across, where that shadow is, where the teeth end, and their colour. Empty where none show."""
    q, l = part(b, "mouth"), part(b, "lips"); ends = l[np.argmin(l[:, 0])], l[np.argmax(l[:, 0])]; up, low = (np.array([ends[0], *k[np.argsort(k[:, 0])], ends[1]]) for k in (q[:3], q[3:])); x = np.arange(ends[0][0]+.25*size, ends[1][0]-.25*size, .04*size); none = np.zeros((0, 6))
    if len(x) < 20 or np.median(q[3:, 1])-np.median(q[:3, 1]) < .15*size: return none
    h = np.arange(-.6, .5, .01); n = len(h); base = PchipInterpolator(*low.T)(x); c = see(im, np.stack((np.tile(x, (n, 1)), base-h[:, None]*size), -1)); t = c.mean(-1); t = gaussian_filter(t, (1., 1.))/np.median(t[h < -.25]); ahead = lambda a, k: np.concatenate((a[k:], np.repeat(a[-1:], k, 0)))      # up from the lip
    open_ = h[:, None] < .8*(base-np.interp(x, *up.T))/size; top = across(np.where(open_, np.clip(t-ahead(t, 6), 0, .5), 0)*np.exp(-(h/.3)**2)[:, None])
    most = lambda a: maximum_filter1d(a, 17, axis=0, origin=-8, mode="nearest"); over = np.minimum(most(t), np.where(np.arange(n)[:, None] < top, 9., 0)); dip = np.minimum(over, most(t[::-1])[::-1])-t; deep = top-np.arange(n)[:, None]; dip = np.where((deep > 5) & (deep < 42), np.clip(dip, 0, .25), 0); at = across(dip)
    has = dip[at, np.arange(len(x))]; mid = np.abs(x-q[:, 0].mean()) < .8*size
    if np.median(has[mid]) < .015: return none
    at, top = (gaussian_filter1d(median_filter(k.astype(float), 7), 1.) for k in (at, top)); j = np.flatnonzero(gaussian_filter1d((has > .01).astype(float), 3) > .5); y = lambda k: base-(h[0]+.01*k)*size
    return np.c_[x, y(at), y(top+3), see(c.transpose(1, 0, 2), np.stack(((at+top)/2+.5, np.arange(len(x))+.5), 1))][j]


def edges(im, b, size):
    """Where the lips of a picture end towards an open mouth, at each of the six marks inside it. Nothing where they touch."""
    k = np.flatnonzero(eyes_part("mouth")); b = np.asarray(b, float); out = np.full((6, 2), np.nan); up, low = (q[np.argsort(b[q, 0])] for q in (k[:3], k[3:])); grey = gaussian_filter(np.log(im[..., :3].mean(2)+.02), .02*size); t = np.linspace(-.34, .34, 137)
    if np.median(b[low, 1]-b[up, 1]) < .15*size: return out
    for q, way in ((up, 1), (low, -1)):
        tone = np.stack([see(grey[..., None], b[i]+np.outer(t*size*way, [0, 1]))[:, 0] for i in q]); g = np.gradient(tone, axis=1); g = np.abs(g) if way > 0 else np.maximum(-g, 0); g = g/g.max(1, keepdims=True)*np.exp(-(t/.3)**2)      # below a mouth is always dark at the lip, above there may be teeth, and the lip ends in the shadow before them
        both = t[gaussian_filter1d(g, 6, axis=1).sum(0).argmax()]; at = (g*np.exp(-((t-both)/.07)**2)).argmax(1); at = [j-int(np.argmax(np.r_[np.diff(v[max(0, j-20):j+1])[::-1] <= 0, True])) for v, j in zip(tone, at)] if way > 0 else at; t_ = t[at]; out[q-k[0]] = b[q]+np.outer(t_*size*way, [0, 1])      # the marks of one lip are off alike
    teeth = floor(im, b, size); near = [i for i in low if len(teeth) and np.abs(teeth[:, 0]-b[i, 0]).min() < .3*size]
    if near: out[np.array(near)-k[0], 1] = np.interp(b[near, 0], teeth[:, 0], teeth[:, 1])      # before teeth it ends in the shadow on them
    return out


def taught(files, rgb, a, seam, view, p, n, up, step, words, rest, hidden, eye, seen, tell=lambda *_: None):
    """What pictures of looks do to the skin. `files` are the pictures by their words, `rgb` is the one the face is from with its marks `a`, `p` and `n` are the places of the skin and the ways they face, `up` how much each belongs above the lips, `step` what every muscle in `words` does to them and `rest` how much of a smile is in the face already. `seen` tells how light a dot comes out on the figure.
    For each word: how much of every muscle comes closest, how far each place goes, how much lighter it gets, what tells that for any other way it might go, and how far shut the eyes are."""
    from PIL import Image

    from . import eyes
    size = float(np.exp(view.v[3])); u = view(p); ray = eye-p; ray /= np.linalg.norm(ray, axis=1, keepdims=True); wide = cKDTree(p).query(p, 40, workers=hands())[1]
    for _ in range(3): n = n[wide].mean(1); n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-6)      # which way it faces, whatever small folds it has
    face = (ray*n).sum(1); right, high = view.turn[0], view.turn[2]
    # Muscles pull, and none of them pushes. Only the smile that is there at rest can go.
    some = np.flatnonzero(face > .35); some = some[::max(1, len(some)//5000)]; A = np.stack([(view(p[some]+v[some])-u[some]).ravel()/size for v in step], 1); smile = [i for i, w in enumerate(words) if w.startswith("mouthSmile")]; low, most = np.zeros(len(words)), np.array([.5 if "Puff" in w else 1. for w in words]); low[smile] = -rest-1e-6; hold = .12*np.sqrt(np.mean(A**2, 0).max()*len(A))*np.eye(len(words))
    covered = see(gaussian_filter(hidden.astype("f4"), .08*size)[..., None], u)[:, 0]; sure = smooth(.1, .4, face); firm = np.flatnonzero(sure > .9); far, near = cKDTree(p[firm]).query(p, 12, workers=hands()); g = 1/(far+.05); near = firm[near]; g *= np.exp(-(far/2.5)**2)/g.sum(1, keepdims=True)      # what turns away from the lens goes along with what lies beside it
    shut_ = np.maximum(np.maximum(seam.ends[0, 0]-u[:, 0], u[:, 0]-seam.ends[1, 0]), 0)/size; by = np.exp(-((u[:, 1]-seam(u[:, 0]))/(.45*size))**2)*np.exp(-(shut_/.3)**2); x = np.linspace(*seam.ends[:, 0], 40); line = np.stack((x, seam(x)), 1)
    lips_ = part(a, "lips"); about = smooth(1.6, .5, np.linalg.norm(np.maximum(np.abs(u-(lips_.min(0)+lips_.max(0))/2)-np.ptp(lips_, axis=0)/2, 0), axis=1)/size); by_ = np.flatnonzero(about > 0); few = by_[::max(1, len(by_)//2500)]; G = np.exp(-((u[by_, None]-u[few][None])**2).sum(2)/(2*(.6*size)**2))*(np.maximum(1-np.abs(up[by_, None]-up[few][None]), 0)**2+.02); G /= G.sum(1, keepdims=True)
    know = np.maximum(see(told(rgb, size)[..., None], u)[:, 0], smooth(.5, .15, cKDTree(np.concatenate([part(a, q) for q in ("contour", "lips", "nose", "crest")])).query(u)[0]/size)); ok = np.flatnonzero(face > .2); ok = ok[::max(1, len(ok)//4000)]; far_, by2 = cKDTree(np.c_[u[ok]/size, 1.5*up[ok]]).query(np.c_[u/size, 1.5*up], 160, workers=hands()); by2 = ok[by2]; g2 = np.exp(-(far_/.7)**2)*know[by2]; g2 /= g2.sum(1, keepdims=True)+3.; pull = np.repeat(np.sqrt(know[some])+.15, 2)
    def along(x): out = x.copy(); out[by_] = G @ x[few]; return out      # nobody sees how far skin slides along a lip, so that much goes evenly
    def one(word):
        im = Image.open(files[word]).convert("RGB"); at = eyes.head_of(im); b = None if at is None else eyes.face(im, *at)
        if b is None: return None
        im, b, off, _ = framed(np.asarray(im, "f4")/255, b, rgb, a); f = flow(rgb, im, a, b, seam, hidden, size); go = f(u, up)/size
        gap = (f(line, np.zeros(40))-f(line, np.ones(40)))/size; ends_ = np.minimum(np.arange(40), np.arange(40)[::-1])/39*(x[-1]-x[0])/size; open_ = np.interp(u[:, 0], x, gaussian_filter(smooth(.05, .12, gap[:, 1])*(gap[:, 1].max() > .14), 1.)*smooth(0, .3, ends_)); whole = f(u, np.full(len(u), .5))/size; k = (by*(1-open_))[:, None]; go = go*(1-k)+whole*k      # lips that stay closed go as one
        go[:, 0] += about*(along(go[:, 0])-go[:, 0]); y = go[some].ravel(); w = lsq_linear(np.r_[A*pull[:, None], hold], np.r_[y*pull, np.zeros(len(words))], (low, most), tol=1e-6).x; w[np.abs(w) < .03] = 0; v = np.einsum("m,mnc->nc", w, step); left = go-(view(p+v)-u)/size; left = left*know[:, None]+np.einsum("nk,nkc->nc", g2, left[by2])*(1-know[:, None])      # where the picture tells nothing the muscles do, and what lies beside it
        out = left[:, :1]*right-left[:, 1:]*high; out -= ray*((out*n).sum(1)/np.maximum(face, .5))[:, None]*.7      # along the skin, for no cheek comes nearer by being drawn aside
        out = out*sure[:, None]+(out[near]*g[..., None]).sum(1)*(1-sure[:, None])
        all_ = v+out; back = -(all_*ray).sum(1); flat = all_+ray*back[:, None]; long = np.linalg.norm(flat, axis=1)+1e-6; limit = long*(1.4-.9*smooth(.3, .8, -flat[:, 2]/long)); out += ray*(back-limit*np.tanh(back/limit))[:, None]      # a jaw goes back only as far as the picture lets it go down
        bare = (1-covered)*sure
        def light(at): q = seen(im, at)-seen(rgb, u); return np.clip((q-np.median(q[bare > .9]))*bare, -1.6, 1.2).astype("f4")
        tell("look", word, "off", round(off, 4), "muscles leave", round(float(np.sqrt(np.mean((A @ w-y)**2))), 3), "of", round(float(np.sqrt(np.mean(y**2))), 3)); return w, (v+out).astype("f4"), light(u+go*size), light, shut(a, b, rgb, im), im, b
    words_ = list(files); return {k: q for k, q in zip(words_, together(one, words_)) if q is not None}


def bite(im, b, size):
    """The lower edge of the upper teeth in an open mouth: dots across and down, and the colour of the tooth above each. Empty where none show."""
    q, l = part(b, "mouth"), part(b, "lips"); ends = l[np.argmin(l[:, 0])], l[np.argmax(l[:, 0])]; up, low = (np.array([ends[0], *k[np.argsort(k[:, 0])], ends[1]]) for k in (q[:3], q[3:]))
    x = np.arange(ends[0][0]+.2*size, ends[1][0]-.2*size, .1*size); top, end = np.interp(x, *up.T), np.interp(x, *low.T); n = 48; y = top+(end-top)*np.linspace(-.15, 1, n)[:, None]
    if len(x) < 4: return np.zeros((0, 5))
    c = see(im, np.stack((np.tile(x, (n, 1)), y), -1)); t = gaussian_filter(c.mean(-1), (1.2, 1)); out = []
    for j in np.flatnonzero(end-top > .2*size):
        i = int(t[:int(.62*n), j].argmax()); dark = t[i:, j].min()
        if dark > .62*t[i, j]: continue
        e = i+int(np.argmax(t[i:, j] < (t[i, j]+dark)/2))
        if y[e, j] > top[j]+.12*size: out.append((x[j], y[e, j], *c[i, j]))      # right under the lip it is only the lip that ends
    return np.array(out).reshape(-1, 5)


def seams(im, x, y, size):
    """How much darker than beside it a picture is at each place across a row of teeth, a little above their edge `y`."""
    t = np.mean([see(im, np.stack((x, y-h*size), -1)).mean(-1) for h in (.09, .13, .17, .21)], 0); step = max(1e-6, float(np.median(np.diff(x)))/size); return x, (gaussian_filter1d(t, .22/step)-gaussian_filter1d(t, .03/step))/max(1e-3, float(t.mean()))


def row(im, b, view, deep, light_):
    """The upper teeth as a picture shows them, gums, seams and round corners and all, as a fine skin of their own that lies on the row. `b` are the marks there and `deep` how far away the row is at dots across.
    Gives its places, its triangles, its colours, how solid it is, which ends where the teeth do, and how much of each place is gum behind the lip."""
    size = float(np.exp(view.v[3])); q, l = part(b, "mouth"), part(b, "lips"); ends = l[np.argmin(l[:, 0])], l[np.argmax(l[:, 0])]; up, low = (np.array([ends[0], *k[np.argsort(k[:, 0])], ends[1]]) for k in (q[:3], q[3:])); x = np.linspace(ends[0][0], ends[1][0], 200); x = x[np.interp(x, *low.T)-np.interp(x, *up.T) > .15*size]; lo, hi = x[0], x[-1]; x = np.linspace(lo, hi, int((hi-lo)/size/.02)); line = lambda k: gaussian_filter1d(np.interp(x, *k.T), 6); top, end = line(up), line(low); y = np.arange(-.6, (end-top).max()/size+.1, .02)[:, None]*size+top; px = np.stack((np.tile(x, (len(y), 1)), y), -1); h = (y-top)/size
    c = see(im, np.stack((px[..., 0], np.maximum(y, top+.07*size)), -1)); t = gaussian_filter(c.mean(-1), 1.); at = np.zeros(len(x))
    white = np.where((h > .14) & (y < top+.75*(end-top)), t, 0); peak = white.argmax(0); white = maximum_filter(white.max(0), 5)      # each tooth has its own white, those at the side less and less
    for j in range(len(x)):
        g = t[peak[j]:, j]; stop = max(2, int(np.searchsorted(y[peak[j]:, j], end[j]+.2*size))); dark = g[:stop].min(); under = np.flatnonzero(g[:stop] < (white[j]+dark)/2) if dark < .85*white[j] else []; at[j] = y[peak[j]+under[0], j] if len(under) else end[j]
    at = gaussian_filter1d(median_filter(at, 5), 1.); none = at-top < .12*size; c_ = len(x)//2; at = np.where(np.r_[np.maximum.accumulate(none[:c_][::-1])[::-1], np.maximum.accumulate(none[c_:])], top-.1*size, at); solid = smooth(.03, -.03, (y-at)/size)*smooth(0, .15, np.minimum(x-lo, hi-x)/size)
    a, d = view.line(px.reshape(-1, 2)); z = np.tile(np.interp(x, *deep), (len(y), 1)).ravel(); p = a+d*((z-(a-view.mid) @ view.turn[1])/(view.turn[1] @ d.mean(0)))[:, None]; n, m = y.shape; k = (np.arange(n-1)[:, None]*m+np.arange(m-1)).ravel(); f = np.concatenate((np.stack((k, k+m, k+m+1), 1), np.stack((k, k+m+1, k+1), 1))); f = f[solid.ravel()[f].max(1) > 0]
    tint = see(light_(im), np.stack((px[..., 0], np.maximum(np.minimum(y, at-.03*size), top+.07*size)), -1))*(.35+.65*smooth(-.6, 0, h))[..., None]; return p, f, tint.reshape(-1, 3), solid.ravel(), smooth(0, -.2, h).ravel()


def sill(im, e, view, deep, light_):
    """The lower teeth as a picture shows them, as a fine skin of their own that goes on down behind the lip. `e` is where they show there (`floor`) and `deep` how far away they are at dots across.
    Gives the places, the triangles, the colours, how solid it is, which ends where the teeth do, how much of each place is behind the lip, and which dot across each belongs to."""
    size = float(np.exp(view.v[3])); x = np.arange(e[0, 0], e[-1, 0], .02*size); lip, top = (gaussian_filter1d(np.interp(x, e[:, 0], e[:, i]), 4) for i in (1, 2)); y = top+np.arange(-.12, .7, .02)[:, None]*size; tall = lip-top
    c = gaussian_filter(see(im, np.stack((np.tile(x, (len(y), 1)), y), -1)).mean(-1), (.7, 1)); white = np.where((y > top) & (y < top+.8*tall), c, 0).max(0); dark = np.where(y < top+.3*tall, c, 9).min(0); up = np.arange(len(y))[:, None]; from_ = np.argmax(y > top+.5*tall, 0); at = np.take_along_axis(y, np.where((c < (white+dark)/2) & (up <= from_), up, 0).max(0)[None], 0)[0]
    at = np.clip(gaussian_filter1d(median_filter(at, 5), 1.), top-.1*size, top+.5*tall); solid = smooth(-.03, .03, (y-at)/size)*smooth(0, .15, np.minimum(x-x[0], x[-1]-x)/size); px = np.stack((np.tile(x, (len(y), 1)), y), -1)
    a, d = view.line(px.reshape(-1, 2)); z = np.tile(np.interp(x, *deep), (len(y), 1)).ravel(); p = a+d*((z-(a-view.mid) @ view.turn[1])/(view.turn[1] @ d.mean(0)))[:, None]; n, m = y.shape; k = (np.arange(n-1)[:, None]*m+np.arange(m-1)).ravel(); f = np.concatenate((np.stack((k, k+m, k+m+1), 1), np.stack((k, k+m+1, k+1), 1))); f = f[solid.ravel()[f].max(1) > 0]
    tint = see(light_(im), np.stack((px[..., 0], np.clip(y, at+.03*size, np.maximum(top+.7*tall, at+.03*size))), -1)); return p, f, tint.reshape(-1, 3), solid.ravel(), smooth(0, .15, (y-lip)/size).ravel(), np.tile(np.arange(m), n)


def lashed(im, e, size):
    """The line of the lashes on a shut eye, from one end of it to the other: places across and how far down it runs there."""
    c, w = e.mean(0), np.ptp(e[:, 0]); x = np.linspace(c[0]-.7*w, c[0]+.7*w, 69); y = np.arange(c[1]-.45*w, c[1]+.45*w, .5); t = gaussian_filter(np.log(see(im, np.stack(np.meshgrid(x, y), -1)).mean(-1)+.02), (1.5, 1)); dark = gaussian_filter(t, (.12*w/.5, 0))-t; k = np.arange(-6, 7); S = dark.T; best, back = S[0].copy(), []
    for i in range(1, len(S)): to = np.stack([np.roll(best, j)-.002*j*j for j in k]); j = to.argmax(0); back.append(np.arange(len(best))-k[j]); best = to.max(0)+S[i]
    at = [int(best.argmax())]
    for q in back[::-1]: at.append(int(np.clip(q[at[-1]], 0, len(y)-1)))
    return x, gaussian_filter(y[np.array(at[::-1])], 1.5)


def fronted(p, f, view, px, reach):
    """How far away the nearest skin lies behind dots of a picture, with every triangle filled in."""
    u = view(p); deep = (p-view.mid) @ view.turn[1]; lo, hi = px.min(0)-reach, px.max(0)+reach; f = f[((u[f] > lo) & (u[f] < hi)).all(2).any(1)]; wide = np.ceil(np.max([np.linalg.norm(u[f[:, i]]-u[f[:, j]], axis=1) for i, j in ((0, 1), (1, 2), (2, 0))], 0)/.7).astype(int); wide = np.clip(wide, 1, 80); W, H = (np.ceil(hi-lo)).astype(int)+1; out = np.full((H, W), np.inf)
    for n in np.unique(wide):
        a, b = np.meshgrid(np.arange(n+1), np.arange(n+1)); ok = a+b <= n; w = np.stack((a[ok], b[ok], n-a[ok]-b[ok]), 1)/n; g = f[wide == n]; q = np.einsum("kv,tvc->tkc", w, u[g]).reshape(-1, 2)-lo; z = np.einsum("kv,tv->tk", w, deep[g]).ravel(); i = q.astype(int); ok = (i >= 0).all(1) & (i[:, 0] < W) & (i[:, 1] < H); np.minimum.at(out, (i[ok, 1], i[ok, 0]), z[ok])
    y, x = np.nonzero(np.isfinite(out)); return out[y, x][cKDTree(np.stack((x, y), 1)).query(px-lo-.5)[1]]


def lid(im, e, p, tri, view, c, goes, R, light_, hidden, ahead=.05, deep=.55, brow=None):
    """What a shut lid looks like in a picture, lashes and all, as a fine skin of its own over the lid. `p` are the places of the face with this eye shut and `tri` its triangles, `e` the marks of the eye there, `c` what the lid turns about and `goes` how far. Open, it lies hidden in the ball. It goes up to just under the `brow`, as light alone makes no pale lid of a dark shadow.
    Gives its places on the open eye, how far they come out as it shuts, its triangles, its colours and how solid it is, which ends towards its edge."""
    size = float(np.exp(view.v[3])); x, y = lashed(im, e, size); more = .12*(x[-1]-x[0]); x, y = np.r_[x[0]-more, x, x[-1]+more], np.r_[y[0], y, y[-1]]; tall = 1.35 if brow is None else float(np.clip(.9*(np.median(y)-np.quantile(brow[:, 1], .8))/size, 1.35, 2.6)); X, S = np.meshgrid(np.linspace(x[0], x[-1], int((x[-1]-x[0])/size/.022)), np.linspace(-tall, .8, round(45*(tall+.8)))); Y = np.interp(X, x, y)+S*size; px = np.stack((X, Y), -1).reshape(-1, 2)
    top = fronted(p, tri, view, px, .4*size)
    top = gaussian_filter(minimum_filter(median_filter(top.reshape(X.shape), 5, mode="nearest"), 5, mode="nearest"), 4, mode="nearest"); hem = np.minimum(np.minimum(X-x[0], x[-1]-X)/size/.3, np.minimum(np.minimum((S+tall)/.55, (.8-S)/.4), 1-2*gaussian_filter(see(hidden[..., None], px).reshape(X.shape), 1)))      # none under what is worn over it
    top = (top-ahead*smooth(0, 1, hem)+.05*smooth(.2, 0, hem)).ravel()
    a, b = view.line(px); lead = (view.turn[1] @ (b.mean(0))); at = a+b*((top-(a-view.mid) @ view.turn[1])/lead)[:, None]; t = -np.radians(goes); v = at-c; v = np.stack((v[:, 0], v[:, 1]*np.cos(t)-v[:, 2]*np.sin(t), v[:, 1]*np.sin(t)+v[:, 2]*np.cos(t)), 1); r = np.linalg.norm(v, axis=1, keepdims=True); home = v/r*np.minimum(r, R)*deep; h, w = X.shape; k = (np.arange(h-1)[:, None]*w+np.arange(w-1)).ravel(); f = np.concatenate((np.stack((k, k+w, k+w+1), 1), np.stack((k, k+w+1, k+1), 1)))
    return c+home, v-home, f, see(light_(im), px), smooth(.1, .9, hem).ravel()


class Lips:
    """The lips of a figure held against those of a picture, by the marks both show. `rim` and `low` are the two sides of the line between them, among the places `p` of the skin."""

    def __init__(self, rim, low, p, u, up, a, seam, size, n, eye, view):
        self.rim, self.low, self.p, self.up, self.a, self.size, self.n, self.view = rim, low, p, up, a, size, n, view; self.ray = eye-p; self.ray /= np.linalg.norm(self.ray, axis=1, keepdims=True); x = p[rim, 0]; self.end = np.minimum(x-x.min(), x.max()-x); e = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p[rim], axis=0), axis=1))]; reach = np.clip(.45*np.minimum(e, e[-1]-e), .02, .4); g = np.exp(-((e[:, None]-e[None])/reach[:, None])**2/2)*np.gradient(e); o = e[None]-e[:, None]; m0, m1, m2 = (np.sum(g*o**k, 1)[:, None] for k in range(3)); self.line = g*(m2-m1*o)/(m0*m2-m1*m1+1e-12)      # the edge of a lip is one curve, and tighter towards its ends
        off = np.abs(u[:, 1]-seam(u[:, 0]))/size; beside = np.maximum(np.maximum(seam.ends[0, 0]-u[:, 0], u[:, 0]-seam.ends[1, 0]), 0)/size; self.by = np.flatnonzero((off < .5) & (beside < .4)); self.to = cKDTree(p[rim][:, :1]).query(p[self.by][:, :1])[1]; self.much = np.exp(-(off[self.by]/.2)**2-(beside[self.by]/.15)**2)[:, None]
        lips, mouth = part(a, "lips"), part(a, "mouth"); w = np.ptp(lips[:, 0]); end = np.minimum(np.abs(lips[:, 0]-lips[:, 0].min()), np.abs(lips[:, 0]-lips[:, 0].max())) < .06*w; first = int(np.flatnonzero(eyes_part("lips"))[0]), int(np.flatnonzero(eyes_part("mouth"))[0]); high = lips[:, 1] < seam(lips[:, 0]); self.sides = [np.r_[first[0]+np.flatnonzero(end | (high == f)), first[1]+(np.arange(3) if f else np.arange(3, 6))] for f in (True, False)]; self.u = u
        far = np.linalg.norm(np.maximum(np.abs(u-(lips.min(0)+lips.max(0))/2)-np.ptp(lips, axis=0)/2, 0), axis=1)/size; self.round = np.flatnonzero(far < 2.6); self.flat = smooth(2.6, 1.2, far[self.round])[:, None]; self.few = self.round[np.unique(np.c_[np.round(p[self.round]/.21), up[self.round] > .5].astype(int), axis=0, return_index=True)[1]]; v, w_ = p[self.round], p[self.few]; g = np.exp(-((v[:, None].astype("f4")-w_[None].astype("f4"))**2).sum(2)/(2*.8**2))*(np.maximum(1-np.abs(up[self.round, None]-up[self.few][None]), 0)**2+.02).astype("f4"); self.wide = g/g.sum(1, keepdims=True); g = g**3; self.close = g/g.sum(1, keepdims=True); ahead = self.ray[self.round].mean(0); deep = v @ ahead; self.stands = (deep-self.wide @ (w_ @ ahead))*self.flat[:, 0]
        o = np.argsort(lips[:, 0]); under = lips[o][lips[o, 1] >= seam(lips[o, 0])-.02*size]; under = under[np.argsort(under[:, 0])]; q = u[self.few]; ends = lips[:, 0].min(), lips[:, 0].max(); past = lambda q: np.hypot(np.maximum(np.maximum(ends[0]-q[:, 0], q[:, 0]-ends[1]), 0), np.maximum(q[:, 1]-np.interp(q[:, 0], under[:, 0], under[:, 1]), 0))/size
        jaw = part(a, "contour"); held = (past(q) < .1) | (up[self.few] > .02) | (far[self.few] > 2.4) | (cKDTree(jaw).query(q)[0] < .35*size) | ((self.ray*n)[self.few].sum(1) < .35); d, i = cKDTree(w_).query(w_, 10); m = len(w_); W = np.zeros((m, m)); np.add.at(W, (np.repeat(np.arange(m), 9), i[:, 1:].ravel()), 1/(d[:, 1:].ravel()+.05)); W = W+W.T; K = np.diag(W.sum(1)+1e-6)-W; K[held] = np.eye(m)[held]; self.held = held; self.solve = np.linalg.inv(K)[:, held].astype("f4"); d, i = cKDTree(w_).query(v, 16); g = np.exp(-(d/.2)**2)+1e-6; self.from_ = i, (g/g.sum(1, keepdims=True))[..., None]; self.free = (smooth(.05, .4, past(u[self.round]))*(1-up[self.round])*smooth(.35, .5, (self.ray*n)[self.round].sum(1)))[:, None]

    def even(self, step):
        """How deep skin goes no picture from the front tells, so round the mouth it goes back as one."""
        step = step.copy(); full = self.solve @ step[self.few][self.held]; i, g = self.from_; step[self.round] += ((full[i]*g).sum(1)-step[self.round])*self.free      # and between the lip and the edge of the jaw it stretches the same everywhere
        deep = (step*self.ray).sum(1); step[self.round] += self.ray[self.round]*(self.wide @ deep[self.few]-deep[self.round])[:, None]*self.flat
        z = self.p[self.few, 2]; to = z+step[self.few, 2]; W = self.close; m = W @ z; thin = np.clip((W @ (z*to)-m*(W @ to))/(W @ (z*z)-m*m+1e-4), .25, 1); step[self.round] -= self.ray[self.round]*(self.stands*(1-thin**4))[:, None]; return step      # and what is squeezed lies flatter, or a lip becomes a shelf

    def shut(self, step, b, line):
        """Lips that are closed in the picture have no gap, and open ones meet in the corners, both on the `line` it draws between them."""
        step = self.even(step); tall = lambda q: float((part(q, "mouth")[3:, 1].mean()-part(q, "mouth")[:3, 1].mean())/self.size); a, c = step[self.rim], step[self.low]; fair = [self.line @ q for q in (a, c)]; was = a, c; a, c = fair; mid = (a+c)/2; at = self.view(self.p[self.rim]+mid); x = at[:, 0]; red = part(b, "lips")[:, 0]; open_ = (np.minimum(smooth(0, .35, self.end), smooth(.02, .3, np.minimum(x-red.min(), red.max()-x)/self.size))*float(tall(b)-tall(self.a) > .1))[:, None]; over = np.minimum((a-c)[:, 2:], 0)/2*[0, 0, 1]; high = np.clip((line(x)-at[:, 1])/self.size, -.4, .4); way = (self.line @ high)[:, None]*(1-open_)*-self.view.turn[2]; da, dc = (mid-a)*(1-open_)-over*open_+way, (mid-c)*(1-open_)+over*open_+way; step = step.copy(); on = self.up[self.by][:, None]; d = ((a+da-was[0])[self.to]*on+(c+dc-was[1])[self.to]*(1-on))*self.much; step[self.by] += d; step[self.rim], step[self.low] = a+da, c+dc; return step

    def marks(self, step, b, line):
        """Where the marks of the figure went with its skin, those of the picture beside them."""
        if not hasattr(self, "on_"):
            ahead = np.flatnonzero((self.ray*self.n).sum(1) > .3); far, i = cKDTree(self.u[ahead]).query(self.a, 8); i = ahead[i]; inner = np.flatnonzero(eyes_part("mouth"))
            for k, q in ((inner[:3], self.rim), (inner[3:], self.low)): far[k], j = cKDTree(self.u[q][:, :1]).query(self.a[k][:, :1], 8); i[k] = q[j]
            g = np.exp(-(far/(.1*self.size))**2)+1e-6; x = part(self.a, "lips")[:, 0]; k = int(np.flatnonzero(eyes_part("lips"))[0]); self.on_ = i, (g/g.sum(1, keepdims=True))[..., None], [k+np.flatnonzero(np.abs(x-e) < .06*np.ptp(x)) for e in (x.min(), x.max())]
        i, g, ends = self.on_; mine = self.a+((self.view((self.p+step)[i].reshape(-1, 3)).reshape(*i.shape, 2)-self.u[i])*g).sum(1); self.was = np.median((mine-b)[eyes_part("crest") | eyes_part("nose")], 0)/self.size; to = np.array(b, float)
        k = np.flatnonzero(eyes_part("mouth")); on = np.isfinite(line.edges[:, 0]); mine[k[on]] = (self.view((self.p+step)[i[k[on]]].reshape(-1, 3)).reshape(-1, 8, 2)*g[k[on]]).sum(1); to[k[on]] = line.edges[on]      # an open lip is held by its edge itself
        for k, e, q in zip(ends, line.ends, (0, -1)): q = self.rim[q]; mine[k] = self.view((self.p+step)[[q]])[0]; to[k] = e      # where a mouth ends its line tells best
        return mine, to

    def fitted(self, step, b, line, clear, rounds=5):
        """The lips go to where those of the picture are. How far off they still lie the skin itself tells, for a drawing of it already has the light of the picture on it."""
        on = np.concatenate(self.sides); off = []
        for r in range(rounds+1):
            mine, to = self.marks(step, b, line); off.append(round(float(np.linalg.norm((to-mine)[on], axis=1).mean()/self.size), 3))
            if r < rounds: step = self.shut(clear(step+.8*self.nearer(to, mine)), to, line)
        return step, [*off, self.was.round(2).tolist()]

    def nearer(self, b, mine):
        """How much further each place has to go for the marks of a drawing to lie on those of the picture."""
        out = 0
        for on, w in zip(self.sides, (self.up, 1-self.up)):
            e = np.clip((b-mine)[on]/self.size, -.6, .6); r = (((self.u[:, None]-self.a[on][None])/self.size)**2).sum(2); out = out+w[:, None]*np.stack([(g @ e[:, i])/(g.sum(1)+.25) for i, g in ((0, np.exp(-r/1.1**2)*np.exp(-np.maximum(r.min(1, keepdims=True)-.2, 0)/.45**2)), (1, np.exp(-r/.45**2)))], 1)      # along a lip its marks slide, across it they do not
        d = out[:, :1]*self.view.turn[0]-out[:, 1:]*self.view.turn[2]; return d-self.ray*((d*self.n).sum(1)/np.maximum((self.ray*self.n).sum(1), .5))[:, None]*.7


def eyes_part(name):
    from . import eyes
    return eyes.PART == list(eyes.NAMES).index(name)


def posed(P, bind, limbs, rows, uses, lids):
    """Where the points of a figure are in a look: `uses` are its rows and how much of each, `lids` how far each lid is shut."""
    p = P.copy()
    for name, much in uses: p += much*rows[name][:, :3]
    first = np.cumsum([0]+[max(1, len(q["joints"])-1) for q in limbs])
    for q, bone in zip(limbs, first):
        if q.get("as") != "lid": continue
        on = np.flatnonzero((bind["bone"][:, 0] == bone) & (bind["weight"][:, 0] > 0)); t = np.radians(q["goes"]*lids[q["name"]])*bind["weight"][on, 0]/65535; c = np.array(q["joints"][0]); v = p[on]-c; p[on] = c+np.stack((v[:, 0], v[:, 1]*np.cos(t)-v[:, 2]*np.sin(t), v[:, 1]*np.sin(t)+v[:, 2]*np.cos(t)), 1)
    return p


def settled(here, shown, lips, tell=lambda *_: None, rounds=6):
    """Every look put right by what is seen: the figure is drawn with it from where the picture was taken and held against that picture, and its skin gets that light."""
    import json

    from .muscles import ACT, FINE, HIGH, LOW
    from .overlay import Laid as Over
    from .shared import whole
    from .sides import known, load
    with np.load(here/"worn.npz") as z: d = {k: z[k] for k in z.files}
    does = json.loads(str(d["does"])); limbs = json.loads(str(d["limbs"])); P = d["p"].astype("f4"); n0 = int(d["skin"]); rows, a = {}, 0
    for name, many in does["rows"]:
        q = d["acts"][a:a+many]; a += many
        if name.endswith((HIGH, LOW, "_lid")): rows[name] = np.zeros((len(P), 4), "f4"); rows[name][q["at"]] = np.c_[q["go"], q["light"]]/FINE
        else: rows[name] = q
    on = np.flatnonzero(np.any([(np.abs(v) > 0).any(1) for v in rows.values() if v.dtype != ACT], 0)); on = on[on < len(P)]; drawn_on = np.isin(on, np.concatenate([np.zeros(0, int), *lips.lids])); skin = on[(d["seen"]["own"][on].reshape(len(on), -1, 4)[:, 0, 0] != -127) | drawn_on]; drawn_on = np.isin(skin, on[drawn_on]); by_eye = np.zeros(len(skin), bool)
    for q in limbs:
        if q.get("as") == "lid": by_eye |= np.linalg.norm(P[skin]-np.array(q["joints"][0]), axis=1) < q["radii"][0]*1.25
    def free(k):
        """Where the light of a look is held back: along lips that are open, for there the red ends sharp."""
        a, b = (P[lips.at[q]]+rows[k][lips.at[q], :3] for q in (lips.rim, lips.low)); q = np.linalg.norm(a-b, axis=1) > .06; q = np.concatenate((lips.at[lips.rim][q], lips.at[lips.low][q])); return smooth(.06, .16, cKDTree(P[q]).query(P[skin], workers=hands())[0]) if len(q) else np.ones(len(skin))
    apart = np.zeros(len(P), "f4")
    for i, q in enumerate(lips.lids): apart[q] = 1000*(i+1)
    under = np.zeros(len(P), "f4"); under[lips.at] = 1-lips.up      # lips that touch at rest each have their own light
    apart = P[skin]+apart[skin, None]-under[skin, None]*[0, 0, 1]; far, near = cKDTree(apart).query(apart, 32, workers=hands()); much = np.exp(-(far/.1)**2).astype("f4")+1e-3; much /= much.sum(1, keepdims=True); blur = lambda q, s: gaussian_filter(np.log(q[..., :3].astype("f4").mean(2)/255+.02), s)
    lidded = {q["name"]: np.isin(d["bind"]["bone"][skin, 0], first) & (d["bind"]["weight"][skin, 0] > 0) for q, first in zip(limbs, np.cumsum([0]+[max(1, len(q["joints"])-1) for q in limbs])) if q.get("as") == "lid"}; pictures = {w: q.picture for w, q in shown.items()}; words = [w for w in pictures if w in does["looks"]]; lids = {w: {n: does["looks"][w][0 if n.startswith("right") else 1] for n in lidded} for w in words}; any_lid = np.any(list(lidded.values()), 0) if lidded else np.zeros(len(skin), bool); owner = {n: next((w for w in words if lids[w][n] == 1), None) for n in lidded}
    def keep():
        out, names = [], []
        for name, v in rows.items():
            if v.dtype != ACT: i = np.flatnonzero((np.abs(v[:, :3]).max(1) > .004) | (np.abs(v[:, 3]) > .01)); q = np.zeros(len(i), ACT); q["at"], q["go"], q["light"] = i, np.round(v[i, :3]*FINE), np.round(v[i, 3]*FINE); v = q
            out.append(v); names.append((name, len(v)))
        d["acts"] = np.concatenate(out); does["rows"] = names; d["does"] = json.dumps(does)
        with whole(here/"worn.npz") as file: np.savez(file, **d)
    for r in range(rounds+1):
        figure = load(here, known(here.name)); laid = Over(here, here.name, figure); front = does["front"]; view = laid.views[front]; size = float(np.exp(view.v[3])); tall, wide = laid.size[laid.names.index(front)][::-1]; share = smooth(*does["parts"], view(P[skin])[:, 1]); drawn = laid.drawn([front]*len(words), feel=words); off = {}; add = {k: np.zeros(len(skin), "f4") for k in rows}
        def seen(p):
            """Where the skin shows in the picture, and how far each place of it lies behind what is in front there."""
            u = view(p); deep = (p-view.mid) @ view.turn[1]; i = np.clip(u.astype(int), 0, [wide-1, tall-1]); front_ = np.full((tall, wide), np.inf, "f4"); np.minimum.at(front_, (i[:, 1], i[:, 0]), deep); return u[skin], deep[skin]+maximum_filter(-front_, 5)[i[skin, 1], i[skin, 0]]
        if r == 0:                                                           # what already differs at rest is no part of a look
            u, back_ = seen(P); still = laid.drawn([front])[front][0]; own = (see(blur(lips.rest*255, .02*size)[..., None], u)-see(blur(still, .02*size)[..., None], u))[:, 0]; clear = smooth(.3, .1, back_)*(1-see(lips.hidden[..., None], u)[:, 0])*~(drawn_on | any_lid); firm = np.flatnonzero(clear > .95); own -= np.median(own[firm]); own[firm] = own[firm][cKDTree(P[skin[firm]]).query(P[skin[firm]], 40, workers=hands())[1]].mean(1); moved = np.max([np.linalg.norm(v[skin, :3], axis=1) for v in rows.values() if v.dtype != ACT], 0) > .04; toward = np.zeros(len(P), "f4"); toward[lips.at] = smooth(.35, .7, (lips.ray*lips.n).sum(1)); toward[skin[drawn_on]] = 1; live = smooth(1.2, .3, cKDTree(P[skin[moved]]).query(P[skin], workers=hands())[0])*toward[skin][cKDTree(P[skin]).query(P[skin], 60, workers=hands())[1]].mean(1); live[drawn_on] = 1      # skin that turns away from the picture keeps its own light
            def beside(p, q, reach):
                far, i = cKDTree(p[skin[firm]]).query(q, 40, workers=hands()); g = 1/(far+.05); return (own[firm][i]*g).sum(1)/g.sum(1)*smooth(reach, .2*reach, far[:, 0])
            own_ = clear*own+(1-clear)*beside(P, P[skin], 1.)                   # what lies hidden goes by what lies beside it
        def one(w):
            shut_ = {n: float(np.clip(v, 0, 1)) for n, v in lids[w].items()}; p = posed(P, d["bind"], limbs, rows, [(w+HIGH, 1), (w+LOW, 1)]+[(n, v) for n, v in shut_.items() if v], lids[w]); u, back_ = seen(p); own = own_.copy(); m = drawn_on | any_lid; own[m] = beside(p, p[skin[m]], .6)
            for q in limbs:                                                  # round a shut eye the picture alone counts, so that lid and skin meet unseen
                if lids[w].get(q["name"]) == 1: own *= smooth(1.1, 2.1, np.linalg.norm(p[skin]-np.array(q["joints"][0]), axis=1)/q["radii"][0])
            open_ = np.where(drawn_on, smooth(.12, .06, back_), smooth(.6, .3, back_))*(1-see(lips.hidden[..., None], u)[:, 0])
            there = blur(pictures[w]*255, .02*size); mine = blur(drawn[w][0], .02*size); raw = see(there[..., None], u)[:, 0]-see(mine[..., None], u)[:, 0]; step = raw-own; f = np.flatnonzero((open_ > .9) & ~m)
            soft = any_lid & ~drawn_on
            def round_(e, q, reach): far, i = cKDTree(p[skin[f]]).query(p[skin[q]], 40, workers=hands()); g = 1/(far+.05); return (e[f][i]*g).sum(1)/g.sum(1)*smooth(reach, .2*reach, far[:, 0])
            step = np.clip(step, -.8, .8); step[drawn_on] = np.clip(raw[drawn_on]-round_(raw, drawn_on, .6), -.8, .8)      # a shut lid ends in the tone of the skin round it
            far_, i_ = cKDTree(p[skin[soft]]).query(p[skin[soft]], 80, workers=hands()) if soft.any() else (None, None)
            if soft.any(): g_ = np.exp(-(far_/.18)**2); step[soft] = (step[soft][i_]*g_).sum(1)/g_.sum(1)
            hid = (open_ < .9) & ~m & (live > .05); step[hid] = open_[hid]*step[hid]+(1-open_[hid])*round_(step, hid, .8); open_ = np.where(m, open_, 1.); return w, step*live, open_, shut_
        for w, step, open_, shut_ in together(one, words):
            g = open_+1e-3; full = (g[near]*much).sum(1); step = ((step*g)[near]*much).sum(1)/full*smooth(.05, .5, full); step -= np.median(step[open_ > .9]); off[w] = round(float(np.abs(step[open_ > .9]).mean()), 3); left = np.ones(len(skin), "f4")
            for n, m in lidded.items():
                if owner[n] == w: add[n] += np.where(m, step, 0); left[m] = 0
            add[w+HIGH] += step*left*share; add[w+LOW] += step*left*(1-share)
        if r == 0:
            for k, v in rows.items():
                if v.dtype != ACT: v[skin, 3] *= live
        tell("settled", r, off)
        if r == rounds: break
        for k, v in add.items():      # a lid drawn from a picture has its colour already
            if rows[k].dtype != ACT: rows[k][skin, 3] = np.clip(rows[k][skin, 3]+.8*v, -2.2, np.where(drawn_on, .3, np.where(any_lid | by_eye, .2, 1.6 if not k.endswith(LOW) else .4+1.2*free(k))))
        for v in rows.values():                                                # the inside of a lip has the light of its edge
            if v.dtype != ACT:
                for i, j in lips.behind: n = len(lips.rim)+2; q = np.where(j >= 0, v[lips.at[np.maximum(j, 0)], 3], 0); v[i, 3] = gaussian_filter1d(q.reshape(-1, n), .03*n, axis=1, mode="nearest").ravel() if len(q) % n == 0 else q
        keep()
