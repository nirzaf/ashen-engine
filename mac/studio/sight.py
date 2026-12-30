"""Eyes that live, for a figure from pictures.

A picture of a face has an eye painted on it. Here the opening between the lids is found in the picture that shows it best and
cut out of the face. Behind it goes a ball that wears the same paint, with what the lids hid filled in, so it can turn. Skin over
the opening turns about the middle of that ball, as a lid does, and so slides down over it. At rest nothing looks any
different. Any figure whose pictures show two eyes gets them, and the limbs they become move as every other limb does."""
import json
from types import SimpleNamespace

from PIL import Image
import numpy as np
from scipy.ndimage import binary_dilation, binary_opening, binary_propagation, gaussian_filter, gaussian_filter1d, grey_opening, label, map_coordinates, percentile_filter
from scipy.optimize import differential_evolution, least_squares
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree

from . import eyes, mane, touch
from .threads import together

smooth = lambda a, b, x: (lambda t: t*t*(3-2*t))(np.clip((x-a)/(b-a), 0, 1))


def wandering(c, inside, outside):
    """How likely it is, from every dot of a picture, to come to the inside first on a walk that shuns the edges in it."""
    h, w = inside.shape; name = np.arange(h*w).reshape(h, w); E, W = [], []; step = [((c[1:]-c[:-1])**2).sum(-1), ((c[:, 1:]-c[:, :-1])**2).sum(-1)]; mean = np.mean(np.concatenate([q.ravel() for q in step]))
    for (a, b), d in zip(((name[1:], name[:-1]), (name[:, 1:], name[:, :-1])), step): E.append(np.stack((a.ravel(), b.ravel()), 1)); W.append((1/(d/mean+.03)**1.5).ravel())
    E, W = np.concatenate(E), np.concatenate(W); A = coo_matrix((np.r_[W, W], (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), (h*w, h*w)).tocsr(); known = (inside | outside).ravel(); free = np.flatnonzero(~known); full = inside.ravel().astype(float)
    full[free] = spsolve((diags(np.asarray(A.sum(1)).ravel())-A).tocsc()[free][:, free], A[free][:, known] @ full[known]); return full.reshape(h, w)


class Opening:
    """The opening of one eye in a picture: its two corners, the bow of either lid, and the iris. Everything in pixels."""

    def __init__(self, rgb, marks, side):
        """`side` is -1 for the eye on the left of the picture."""
        pick = lambda n: marks[eyes.PART == list(eyes.NAMES).index(n)]; n = "left" if side < 0 else "right"; e, dot = pick(n+"_eye"), pick(n+"_pupil").mean(0)
        self.side = side; wide = self.wide = float(np.linalg.norm(np.ptp(e, 0))); self.rgb = np.stack([gaussian_filter(rgb[..., c].astype(float), .4*wide/75) for c in range(3)], -1); self.grey = gaussian_filter(self.rgb.mean(2), wide/75)
        self.iris = self.round(dot, wide); self.p = self.rim(wide)

    def look(self, q, of=None): return map_coordinates(self.grey if of is None else of, [q[..., 1]-.5, q[..., 0]-.5], order=1, mode="nearest")

    def paint(self, q): return np.stack([self.look(q, self.rgb[..., c]) for c in range(3)], -1)

    @staticmethod
    def best(off, box, seed, rounds):
        """The least of `off`, which takes many guesses at once."""
        return differential_evolution(lambda p: off(p.T), box, seed=seed, maxiter=rounds, popsize=14, tol=1e-6, polish=False, vectorized=True, updating="deferred").x

    def round(self, dot, wide):
        """The iris is the circle that is darker inside than outside to its left, right and below. The lid hides its top."""
        a = np.radians(np.arange(-25, 206, 7)); way = np.stack((np.cos(a), np.sin(a)), -1); step = .025*wide
        def off(v): c, r = v[:, None, :2], v[:, 2, None, None]; return -np.tanh((self.look(c+way*(r+step))-self.look(c+way*(r-step)))/.12).mean(1)
        return self.best(off, [(dot[0]-.16*wide, dot[0]+.16*wide), (dot[1]-.14*wide, dot[1]+.16*wide), (.15*wide, .36*wide)], 1, 60)

    def lids(self, p, x):
        """How high the upper and the lower lid lie at x."""
        p = np.asarray(p); g = lambda i: p[..., i:i+1]; s = np.clip((x-g(0))/(g(2)-g(0)), 0, 1); line = g(1)+(g(3)-g(1))*s; u = 2*s-1; arch = (4*s*(1-s))**.75; bow = lambda i: arch*(g(i)+g(i+1)*u+g(i+2)*u*u+g(i+3)*u**3); return line-bow(4), line+bow(8)

    def edge(self, x):
        """Where the lids end at x. The wet edge of a lid and the shade it throws are its own and go with it, so in the white it reaches in a little."""
        up, low = self.lids(self.p, x); a, b = self.hem(x); return up+a, low-b

    def hem(self, x):
        """How far the upper and the lower lid reach into the eye at x. Before the iris they end where its colour does."""
        u = self.wide/75; far = np.abs(x-self.iris[0])/self.iris[2]; return u*((HEM[0]+1.2)*smooth(.55, 1.9, far)-1.2), u*HEM[1]*smooth(.3, 1.8, far)

    def rim(self, wide):
        """The lids are the two lines from corner to corner with the most of the eye and the least of anything else between them. What is
        eye is known beside and below the iris, and what is not from the skin round about and the darkest of the lashes."""
        (cx, cy, r), k = self.iris, 4; x = cx+np.arange(-.95*wide, .95*wide, wide/75/2); y = cy+np.arange(-2.2*r, 2*r, wide/75/2); X, Y = np.meshgrid(x, y); q = np.stack((X, Y), -1); c = self.paint(q); far, turn = np.hypot(X-cx, Y-cy)/r, np.arctan2(Y-cy, X-cx)
        iris = far < 1; beside = (far >= 1) & (far < 1.3) & (np.abs(Y-cy-.1*r) < .22*r); eye = ((far < .93) & (Y > cy-.35*r)) | beside; none = (Y < cy-1.75*r) | (Y > cy+1.6*r) | (np.abs(X-cx) > .9*wide)
        dark = ~eye & (far > 1.14) & ~none; tone = c.sum(2); white = np.quantile(tone[beside], .3); low_ = np.quantile(tone[dark], .1); dark &= tone < low_+.15*(white-low_)      # lashes
        round_ = ~none & (far > 1.3) & ((Y > cy+1.25*r) | (Y < cy-1.5*r)); hue = c/np.maximum(tone, 1e-3)[..., None]; pale = np.median(hue[beside], 0); apart = np.linalg.norm(hue-pale, axis=2)      # white in the shade is still the same white, only darker
        if round_.any(): eye |= binary_propagation(beside, mask=beside | ((apart < .3*np.quantile(apart[round_], .1)) & (tone < white) & (tone > low_+.3*(white-low_)) & ~none & (far > 1)))
        p = wandering(c, eye, none | dark); odds = np.where(iris & (Y < cy-.35*r), np.clip((p-.42)/.6, -.3, .3), np.clip((p-.4)/.15, -1, 1));      # a lash over the iris is hard to tell from it
        S = np.concatenate((np.zeros((1, len(x))), np.cumsum(odds, 0))); self.odds = odds
        def off(p):
            up, low = self.lids(p, x); down = lambda v: (np.clip((v-y[0])/(y[1]-y[0]), 0, len(y)-1.001)); a, b = down(up), down(np.maximum(low, up)); j = np.arange(len(x)); read = lambda v: (lambda i: S[i, j]*(1-(v-i))+S[i+1, j]*(v-i))(v.astype(int)); inside = (x > p[..., :1]) & (x < p[..., 2:3])
            bent = (np.abs(p[..., [5, 6, 7, 9, 10, 11]])**2).sum(-1)/wide**2; return -((read(b)-read(a))*inside).sum(-1)/len(x)/r*4+bent
        box = [(cx-.75*wide, cx-1.1*r), (cy-.6*r, cy+.95*r), (cx+1.1*r, cx+.75*wide), (cy-.6*r, cy+.95*r), (.3*r, 1.5*r), (-.7*r, .7*r), (-.5*r, .7*r), (-.5*r, .5*r), (.15*r, 1.2*r), (-.7*r, .7*r), (-.5*r, .7*r), (-.5*r, .5*r)]
        p = self.best(off, box, 2, 500); sure = binary_opening((odds > .5) & ~none, iterations=2); one = sure.any(0) & (np.abs(x-cx) > .9*r); self.white = np.stack((x, y[sure.argmax(0)], y[len(y)-1-sure[::-1].argmax(0)]))[:, one]; return p

    def whole(self, n=160):
        """Both lids from end to end of all that is eye, also where the white ends bluntly and no curve goes."""
        q = self.white; x = np.linspace(min(self.p[0], *q[0]), max(self.p[2], *q[0]), n); at = np.abs(x[:, None]-q[0]).argmin(1); near = np.abs(x-q[0][at]) < self.wide/75; up, low = (v[:, 0] for v in self.lids(self.p, x[:, None])); return x, np.where(near, np.minimum(up, q[1][at]), up), np.where(near, np.maximum(low, q[2][at]), low)

    def lines(self, n=80):
        x = self.p[0]+(self.p[2]-self.p[0])*(.5-.5*np.cos(np.linspace(0, np.pi, n))); return [np.stack((x, y), 1) for y in self.lids(self.p, x)]


# ---- from the picture into the face ----------------------------------------------------------------
light = lambda c: np.where(c < .04045, c/12.92, ((c+.055)/1.055)**2.4)
unit = lambda v: v/np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)
LIT = 1.6      # around.LIT
FINE = .014      # centimetres between the points of an eye
GLINT = .7                 # how much of a glance a light that shines in the eye goes along. The front of an eye is rounder than the rest
CLOSE, PAST = .05, .4      # centimetres a lid lies off the ball, and degrees it goes past the lower one
HEM = 3.5, 4.5      # how much of the white by the upper and the lower lid is their wet edge and their shade, in 75ths of an eye


class Skin:
    """The surface of a figure while eyes are cut into it: its points with all they carry, new ones added as facets are split."""

    def __init__(self, d, n):
        self.d, self.n, self.p, self.f, self.more, self.many = d, n, d["p"].astype(float), d["f"].astype(np.int64), [], len(d["p"])

    def cut(self, facets, e, t):
        """Split facets along edges `e` (pairs of points) at `t` of the way. Every facet that has one of them takes part."""
        e = np.asarray(e); o = np.argsort(e, 1); e, t = np.take_along_axis(e, o, 1), np.where(o[:, 0] == 0, t, 1-t); code = e[:, 0]*self.many+e[:, 1]; code, one = np.unique(code, return_index=True); e, t = e[one], t[one]; new = self.many+np.arange(len(e)); many = self.many
        self.p = np.concatenate((self.p, self.p[e[:, 0]]*(1-t[:, None])+self.p[e[:, 1]]*t[:, None])); self.more.append((e, t)); self.many += len(e)
        f = self.f; near = np.flatnonzero(np.isin(f, e).sum(1) > 1); g = f[near]; mid = np.full((len(g), 3), -1)
        for k in range(3): a, b = g[:, k], g[:, (k+1) % 3]; c = np.minimum(a, b)*many+np.maximum(a, b); i = np.minimum(np.searchsorted(code, c), len(code)-1); hit = code[i] == c; mid[hit, k] = new[i[hit]]
        count = (mid >= 0).sum(1); out = [g[count == 0]]
        for k in range(3):
            r = [(k+j) % 3 for j in range(3)]; m = (count == 1) & (mid[:, k] >= 0); a, b, c = g[m][:, r].T; x = mid[m, k]; out += [np.stack(q, 1) for q in ((a, x, c), (x, b, c))]
            m = (count == 2) & (mid[:, k] < 0); a, b, c = g[m][:, r].T; y, z = mid[m, r[1]], mid[m, r[2]]; out += [np.stack(q, 1) for q in ((a, b, y), (a, y, z), (z, y, c))]
        m = count == 3; a, b, c = g[m].T; x, y, z = mid[m].T; out += [np.stack(q, 1) for q in ((a, x, z), (x, b, y), (z, y, c), (x, y, z))]
        keep = np.ones(len(f), bool); keep[near] = False; self.f = np.concatenate([f[keep], *out])

    def thick(self, rim, C, r):
        """Give an open edge its thickness: it goes on inward as far as `r` from the middle of the ball, so nobody looks in between. Gives its new points and those they hang on."""
        g = self.f[np.isin(self.f, rim).sum(1) > 1]; e = np.concatenate((g[:, :2], g[:, 1:], g[:, [2, 0]])); e = e[np.isin(e, rim).all(1)]; code = np.sort(e, 1) @ [self.many, 1]; _, i, c = np.unique(code, return_index=True, return_counts=True); e = e[i[c == 1]]
        on = np.unique(e); new = self.many+np.arange(len(on)); a, b = (new[np.searchsorted(on, q)] for q in e.T); self.more.append((np.stack((on, on), 1), np.zeros(len(on)))); self.p = np.concatenate((self.p, C+unit(self.p[on]-C)*r)); self.many += len(on); self.f = np.concatenate((self.f, np.stack((e[:, 1], e[:, 0], a), 1), np.stack((e[:, 1], a, b), 1))); return new, on

    def carried(self, name):
        """What every point carries under a name, new points between the two they came from."""
        v = self.d[name]
        for e, t in self.more:
            a, b = v[e[:, 0]], v[e[:, 1]]; near = np.where((t < .5).reshape((-1,)+(1,)*(v.ndim-1)), a, b)
            if v.dtype.names and "at" in v.dtype.names:
                q = near.copy(); w = t[:, None]; q["at"] = np.round(a["at"]*(1-w)[..., None]+b["at"]*w[..., None]); q["see"], q["face"] = (np.round(a[k]*(1-w)+b[k]*w) for k in ("see", "face")); m = (a["own"][:, 0, 0] != -127) & (b["own"][:, 0, 0] != -127)
                q["own"][m] = np.round(a["own"][m]*(1-t[m])[:, None, None]+b["own"][m]*t[m][:, None, None]); q["see"][:, :4] = q["see"][:, :4] & 254 | near["see"][:, :4] & 1; q["at"][:, 0, 0] = q["at"][:, 0, 0] & 65534 | near["at"][:, 0, 0] & 1
            elif v.dtype.kind == "f": w = t.reshape((-1,)+(1,)*(v.ndim-1)); q = (a*(1-w)+b*w).astype(v.dtype)
            else: q = near
            v = np.concatenate((v, q))
        return v


def ball(q, n, across):
    """The middle and the size of the ball behind an opening, from the points round it and in it."""
    mid = q.mean(0); way = unit(n.mean(0)); v = least_squares(lambda v: np.r_[np.linalg.norm(q-v[:3], axis=1)-v[3], .04*(v[3]-across)], np.r_[mid-way*across, across], bounds=(np.r_[mid-9, .75*across], np.r_[mid+9, 2.4*across]), loss="soft_l1", f_scale=.3).x
    return v[:3], v[3]


def front_view(names, views, marks):
    """The straightest of the clear views of the face, for both eyes and mouth."""
    angle = lambda n: abs(np.degrees(np.arctan2(*views[n].turn[1][:2])))
    known = [n for n in names if n in marks and angle(n) < 35]
    if known:
        fine = lambda n: np.exp(views[n].v[3]); best = max(map(fine, known))
        return min((n for n in known if fine(n) > .6*best), key=angle)


def sighted(d, limbs, names, views, marks, coats, tell=lambda *a: None):
    """A figure with the paint of its eyes on balls that turn, and lids that close over them. `d` holds what worn.npz does; nothing comes back where no picture shows two eyes."""
    if not (name := front_view(names, views, marks)) or "head" not in [l["name"] for l in limbs] or any(l.get("as") == "eye" for l in limbs): return None
    fine = lambda n: np.exp(views[n].v[3]); view = views[name]; n0 = int(d["skin"]); s = d["seen"]
    p, n = d["p"][:n0].astype(float), d["n"][:n0]; head = next(l for l in limbs if l["name"] == "head"); px = view(p); eye = view.mid+view.turn.T @ [0, -view.far, 0]; ahead = ((unit(eye-p)*n).sum(1) > .15) & (d["piece"] == 0) & (p[:, 2] > head["joints"][0][2]); front = p[ahead & (np.abs(px-np.mean([marks[name][eyes.PART == list(eyes.NAMES).index(q)].mean(0) for q in ("left_eye", "right_eye")], 0)) < 2.2*fine(name)).all(1), 1]; ahead &= p[:, 1] < (np.median(front) if len(front) else 0)+6
    off = [np.median(np.abs((s["at"][q := np.flatnonzero(ahead & (s["face"][:n0, j] > 60))[::7], j]/65535*2-.5)*d["start"][j][2:]-px[q]).max(1)) if (ahead & (s["face"][:n0, j] > 60)).sum() > 200 else 1e9 for j in range(len(coats))]; j = int(np.argmin(off))
    if off[j] > 3: return None
    rgb = coats[j][..., :3]/255.; open_ = [Opening(rgb, marks[name], f) for f in (-1, 1)]; tell("eyes", name, [np.r_[o.iris, o.p].round(1).tolist() for o in open_])
    glasses = int(d["rings"][3]) > sum(map(len, mane.ears(d, np.median(front) if len(front) else 0)))      # ears of their own are counted with them
    brows = np.concatenate([marks[name][eyes.PART == list(eyes.NAMES).index(q)] for q in ("left_brow", "right_brow")])
    for o in open_: near = brows[np.abs(brows[:, 0]-o.iris[0]) < .8*o.wide]; o.brow = float(np.quantile(near[:, 1], .9)) if len(near) else o.iris[1]-2.4*o.iris[2]; rgb = healed(rgb, o, o.brow+3*o.wide/75, glasses)
    skin = Skin(d, n0); skin.coat = j; made = []
    for o in open_:
        side = "right" if o.side < 0 else "left"; cx, cy, r = o.iris; w = o.wide; k = fine(name)
        about = lambda: np.flatnonzero((np.abs((q := view(skin.p))[:, 0]-cx) < 1.05*w) & (q[:, 1] > cy-3*r) & (q[:, 1] < cy+2.2*r) & on(skin))
        def on(skin):
            v = np.concatenate((ahead, np.zeros(len(d["p"])-n0, bool)))
            for e, t in skin.more: v = np.concatenate((v, v[e].all(1)))
            return v
        for step in (.055, .04):                                          # the skin round an eye gets points a fortieth of a centimetre apart
            here = np.zeros(skin.many, bool); here[about()] = True; f = skin.f[here[skin.f].all(1)]; e = np.concatenate((f[:, :2], f[:, 1:], f[:, ::2])); e = e[np.linalg.norm(skin.p[e[:, 0]]-skin.p[e[:, 1]], axis=1) > step]
            if len(e): skin.cut(None, e, np.full(len(e), .5))
        here = np.zeros(skin.many, bool); here[about()] = True; q = view(skin.p); up, low = o.edge(q[:, :1]); up, low = up[:, 0], low[:, 0]; g = np.minimum(np.minimum(q[:, 1]-up, low-q[:, 1]), 1.5*np.minimum(q[:, 0]-o.p[0], o.p[2]-q[:, 0])); g = np.where(here, g, -9.); g[np.abs(g) < 1e-3] = -1e-3
        f = skin.f[here[skin.f].all(1)]; e = np.concatenate((f[:, :2], f[:, 1:], f[:, ::2])); e = e[(g[e[:, 0]] > 0) != (g[e[:, 1]] > 0)]; was = skin.many; skin.cut(None, e, g[e[:, 0]]/(g[e[:, 0]]-g[e[:, 1]])); g = np.r_[g, np.zeros(skin.many-was)]; rim = np.arange(was, skin.many)
        gone = (g[skin.f] >= 0).all(1) & (g[skin.f] > 0).any(1) | (np.isin(skin.f, rim).all(1) & (lambda c: (c[:, 1] > o.edge(c[:, :1])[0][:, 0]) & (c[:, 1] < o.edge(c[:, :1])[1][:, 0]))(view(skin.p[skin.f].mean(1)))); inner = np.unique(skin.f[gone]); skin.f = skin.f[~gone]; inner = np.setdiff1d(inner, skin.f)
        flat = d["n"][inner[inner < n0]]; C, R = ball(skin.p[rim], flat, 2*r/k); off = np.linalg.norm(skin.p[rim]-C, axis=1)-R; moved = seat(skin, view, o, C, R, rim, here, inner, w/k); tell("ball", side, C.round(2).tolist(), round(R, 2), "iris", round(r/k, 2), "moved", round(float(moved), 3), "rim off", np.percentile(off, [0, 25, 50, 75, 100]).round(3).tolist())
        lip = skin.thick(rim, C, R-3*CLOSE); made.append(SimpleNamespace(lip=lip, o=o, side=side, C=C, R=R, k=k, near=np.setdiff1d(about(), np.r_[inner, lip[0]]), rim=rim, inner=inner))
    return *finished(d, limbs, skin, made, view, rgb, tell), j, rgb


def seat(skin, view, o, C, R, rim, here, inner, wide):
    """Bring the edge of the lids to lie on the ball, and the skin round it along. All of it goes along the line of sight, so the picture stays as it is."""
    eye = view.mid+view.turn.T @ [0, -view.far, 0]
    def off(q, r):
        """How far along the line of sight each place is from a ball of this size, and that line."""
        w = unit(q-eye); b = ((q-C)*w).sum(1); c = ((q-C)**2).sum(1)-r*r; h = b*b-c; return np.where(h > 0, -b-np.sqrt(np.maximum(h, 0)), 0.), w
    ride = lambda q: CLOSE*(1+.8*smooth(0, 6, (o.lids(o.p, (u := view(q))[:, :1])[1][:, 0]-u[:, 1])*75/o.wide-HEM[1]))      # the upper lid slides over the lower
    shift, _ = off(skin.p[rim], R+ride(skin.p[rim])); here = np.r_[here, np.ones(skin.many-len(here), bool)]; i = np.setdiff1d(np.flatnonzero(here), inner); d, j = cKDTree(skin.p[rim]).query(skin.p[i], 12); g = 1/(d+.02*wide)**2; g /= g.sum(1, keepdims=True); fade = np.exp(-(d[:, 0]/(.2*wide))**2); _, w = off(skin.p[i], R)
    skin.p[i] += w*((shift[j]*g).sum(1)*fade)[:, None]; back, w = off(skin.p[i], R+ride(skin.p[i])); m = (back < 0) & (np.linalg.norm(skin.p[i]-C, axis=1) > .5*R) & (d[:, 0] < .45*wide); skin.p[i[m]] += w[m]*back[m][:, None]; return np.abs(shift).max()


def healed(rgb, o, brow, glasses):
    """The skin round an eye without the bright lines that glasses left on it, for it is about to move. Such a line is thin and lighter than all the skin about it, as no lash is. Who wears none has none, and the light skin between dark lashes stays."""
    u = o.wide/75; x0, x1 = (max(int(o.iris[0]+f*.8*o.wide), 0) for f in (-1, 1)); y0, y1 = max(int(brow), 0), int(o.iris[1]+2.2*o.iris[2]); part = rgb[y0:y1, x0:x1]; h, w = part.shape[:2]; Y, X = np.mgrid[:h, :w]; X, Y = X+x0+.5, Y+y0+.5
    up, low = o.lids(o.p, X.reshape(-1, 1)); inside = ((Y.ravel() > up[:, 0]-2*u) & (Y.ravel() < low[:, 0]+2*u)).reshape(h, w) & (X > o.p[0]-2*u) & (X < o.p[2]+2*u); tone = np.where(inside, np.median(part.mean(2)), part.mean(2)); thin = tone-grey_opening(tone, size=2*int(round(2.2*u))+1); skin = percentile_filter(tone, 85, size=2*int(round(9*u))+1); line = (thin > .035) & (tone > skin+.025) & ~inside & glasses
    hole = gaussian_filter(binary_dilation(line, iterations=max(1, round(1.2*u))).astype(float), .5*u); hole = np.clip(1.3*hole, 0, 1)*~inside; known = (hole < .05) & ~inside; g = gaussian_filter(known.astype(float), 2.5*u)+1e-6; soft = np.stack([gaussian_filter(part[..., c]*known, 2.5*u)/g for c in range(3)], -1); part = part*(1-hole[..., None])+soft*hole[..., None]
    near = np.maximum(np.clip(1.6*gaussian_filter(binary_dilation(line, iterations=round(3*u)).astype(float), 1.5*u), 0, 1), min(1, line.sum()/(2*o.wide*u))*smooth(.22, .4, np.abs(X-(o.p[2] if o.side < 0 else o.p[0]))/(o.p[2]-o.p[0]))*(Y.ravel() < up[:, 0]-2*u).reshape(h, w)); dim = part.mean(2) < .55*np.quantile(part.mean(2), .5)+.45*np.quantile(part.mean(2), .03); o.lash = np.zeros(rgb.shape[:2]); o.lash[y0:y1, x0:x1] = binary_propagation(binary_dilation(inside, iterations=round(3*u)) & dim, mask=dim); calm = ~inside & (o.lash[y0:y1, x0:x1] < .5); g = gaussian_filter(calm.astype(float), (1.5*u, 9*u))+1e-6; soft = np.stack([gaussian_filter(part[..., c]*calm, (1.5*u, 9*u))/g for c in range(3)], -1); near = (near*calm)[..., None]      # what is drawn out must not show stripes
    out = rgb.copy(); out[y0:y1, x0:x1] = part*(1-near)+soft*near; return out


def raised(q, C):
    """How far up, in degrees round the middle of the ball, places lie."""
    return np.degrees(np.arctan2(q[:, 2]-C[2], -(q[:, 1]-C[1])))


def lidded(q, m, view, rgb):
    """How many degrees each place of the skin turns as the lid shuts. All that lies between the two lids gathers on the lower one, also
    the strip of the eye that is painted on the skin inside them. The lashes go with it and fold together, and what lies between them and the brow is drawn out."""
    o = m.o; v = q[m.near]; at = view(v); every_ = np.concatenate((m.near, m.rim)); seen = cKDTree(view(q[every_])); up_ = raised(q[every_], m.C); s, *both = o.whole()
    lines = []
    for y in both: d, j = seen.query(np.stack((s, y), 1), 4); g = 1/(d+.05*o.wide/75)**2; g /= g.sum(1, keepdims=True); lines.append(((q[every_, 0][j]*g).sum(1), (up_[j]*g).sum(1)))
    x = np.linspace(*np.quantile(np.concatenate([a for a, _ in lines]), (0, 1)), 120); step = x[1]-x[0]
    def line(e, h): i = np.argsort(e); return np.interp(x, e[i], h[i])
    up, low = (line(*l) for l in lines); e, h = q[m.rim, 0], raised(q[m.rim], m.C); px = view(q[m.rim]); a, b = o.edge(px[:, :1]); top = np.abs(px[:, 1]-a[:, 0]) < np.abs(px[:, 1]-b[:, 0]); ends = (x > e.min()) & (x < e.max()); up = np.where(ends, np.maximum(up, line(e[top], h[top])), up)
    need = np.maximum(up-low, 0); need += PAST*np.minimum(need/.5, 1); need = np.minimum(need, np.minimum(np.arange(120), np.arange(120)[::-1])*need.max()/3); high = raised(v, m.C)-np.interp(v[:, 0], x, up); far = np.maximum(high, 0)
    grid = np.arange(-60, 180)*step+x[0]; unit_ = np.radians(1)*m.R/step; soft = [np.pad(need, 60)]+[gaussian_filter1d(np.pad(need, 60), z*.45*unit_) for z in (6, 12, 24, 48)]; every = np.stack([np.interp(v[:, 0], grid, y) for y in soft], 1); level = np.interp(far, (0, 6, 12, 24, 48), np.arange(5)); i = np.minimum(level.astype(int), 3); r = np.arange(len(v)); full = every[r, i]*(1-level+i)+every[r, i+1]*(level-i)
    column = np.clip(((v[:, 0]-grid[0])/step/4).astype(int), 0, 59)
    def along(k, share, still):
        """How high up the places `k` lie, all along the eye."""
        c = np.array([np.quantile(far[w], share) if (w := k & (column == c)).sum() > 6 else np.nan for c in range(60)]); good = np.isfinite(c); return gaussian_filter1d(np.interp(np.arange(60), np.flatnonzero(good), c[good]) if good.any() else np.full(60, still), 2)
    read = lambda c: np.interp((v[:, 0]-grid[0])/step/4-.5, np.arange(60), c); room = np.maximum(read(along(np.abs(at[:, 1]-o.brow) < 1.5, .2, 25.)), 8.)*.97; lash = read(along((high > 0) & (high < room) & (map_coordinates(o.lash, [at[:, 1]-.5, at[:, 0]-.5], order=1) > .5), .99, 3.))+1; eye_ = (v[:, 0] > x[0]) & (v[:, 0] < x[-1]); lash = np.minimum(lash, np.minimum(1.5*np.median(lash[eye_]) if eye_.any() else 9., .5*room)); room = np.minimum(np.maximum(room, 1.6*lash), np.maximum(room, 8.))      # the brow stays, and the lashes stand this high. A dark shadow painted up to the brow is no lash
    out = np.maximum(np.maximum(x[0]-v[:, 0], v[:, 0]-x[-1]), 0)/(x[-1]-x[0]); fold = .5*(1-smooth(.05, .42, out)); t = np.clip((far-lash)/(room-lash), 0, 1); turn = np.where(far < lash, full+far*fold, (full+lash*fold)*(1-t*t*(3-2*t)))
    gap = np.interp(v[:, 0], x, up-low); part = np.clip(1+high/np.maximum(gap, 1e-3), 0, 1); return np.where(high < 0, np.where(out > 0, turn*np.exp(np.minimum(high, 0)/4), np.minimum(part*(gap+PAST), every[:, 0]*part)), turn)


def fibres(c, far, turn, seed):
    """An iris runs in fine threads from the pupil out, with a dark rim, and a pupil has a sharp edge. A picture of a whole face is too coarse for that, so it is drawn into the colours the picture has."""
    tone = c.sum(1); r = np.linspace(.1, 1, 46); ring = np.array([np.median(tone[(far > a-.02) & (far < a+.02)]) if ((far > a-.02) & (far < a+.02)).any() else np.nan for a in r]); some = np.isfinite(ring)
    if some.sum() < 30: return c
    ring = np.interp(r, r[some], ring[some]); low, high = ring[r < .22].mean(), np.quantile(ring[(r > .5) & (r < .9)], .6)
    if high < low+.12: return c                                        # too dark to tell a pupil
    edge = float(np.clip(r[np.argmax(ring > .5*(low+high))], .2, .6)); rng = np.random.default_rng(seed); n = 720; u = (turn/(2*np.pi) % 1)*n; v = np.clip(far, 0, 1.2)*20
    threads = sum(a*(lambda q: q/q.std())(gaussian_filter(rng.normal(0, 1, (n, 26)), (wide, long), mode=("wrap", "nearest"))) for a, wide, long in ((.55, 1.1, 3.), (.35, 2.6, 2.), (.3, 7., 4.))); at = map_coordinates(threads, [u, v], order=1, mode="grid-wrap")
    inside = smooth(edge*.98, edge*1.25, far)*(1-smooth(.9, 1.02, far)); out = c*(1+.16*at*inside)[:, None]*(1+.16*np.exp(-((far-edge*1.35)/.13)**2)*inside)[:, None]*(1-.22*np.exp(-((far-.97)/.07)**2))[:, None]
    core = 1-smooth(edge-.045, edge+.045, far); near = far < edge*1.35; dark = np.median(c[far < .5*edge], 0) if (far < .5*edge).any() else c.min(0); body = np.median(c[(far > edge*1.3) & (far < edge*1.7)], 0)
    soft = (1-smooth(edge, edge*1.4, far))[:, None]; out = np.where(near[:, None], out*(1-soft)+soft*body*.8*(1+.16*at*inside)[:, None], out); return np.clip(out*(1-core[:, None])+core[:, None]*np.minimum(dark, .06), 0, 1)


def painted(m, view, rgb, tone):
    """The ball with its paint: what the picture shows between the lids, and behind them what lies as far from the pupil. A glint is no paint, it stays where the light is."""
    o, C, R = m.o, m.C, m.R; az, el = np.meshgrid(np.radians(np.arange(-104, 104.1, np.degrees(FINE/R))), np.radians(np.arange(-66, 66.1, np.degrees(FINE/R)))); way = np.stack((np.sin(az)*np.cos(el), -np.cos(az)*np.cos(el), np.sin(el)), -1); h, w = az.shape; way = way.reshape(-1, 3); q = C+R*way; px = view(q); c = np.stack([map_coordinates(rgb[..., k], [px[:, 1]-.5, px[:, 0]-.5], order=1, mode="nearest") for k in range(3)], 1)
    up, low = o.lids(o.p, px[:, :1]); gap = np.minimum(px[:, 1]-up[:, 0], low[:, 0]-px[:, 1]); u = o.wide/75; ends = np.minimum(px[:, 0]-o.p[0], o.p[2]-px[:, 0]); open_ = (gap > .8*u) & (ends > 2.5*u); clear = (gap > 4*u) & (ends > 6*u)      # beside a lid the white is dark, so what goes on behind it is not like that
    v = (px-o.iris[:2])/o.iris[2]; far, turn = np.hypot(*v.T), np.arctan2(*v.T[::-1])
    tone_ = c.sum(1); bins = np.minimum((far*14).astype(int), 13); plain = np.array([np.median(tone_[open_ & (bins == b)]) if (open_ & (bins == b)).sum() > 8 else 9 for b in range(14)])
    white = np.median(tone_[open_ & (far > 1.15) & (far < 1.5)]); glint = open_ & (far < .9) & (tone_ > plain[bins]+.45) & (tone_ > .97*white) & (np.ptp(c, axis=1) < 1.15*np.median(np.ptp(c, axis=1)[open_ & (far > 1.15) & (far < 1.5)])+.03); halo = binary_dilation(glint.reshape(h, w), iterations=max(2, round(3*u/m.k/FINE))).ravel(); open_ &= clear | (far < 1.04); known = np.flatnonzero(open_ & ~halo); some = known[np.random.default_rng(0).permutation(len(known))[:5000]]; shown = smooth(0, 2*u, gap)*smooth(0, 2*u, ends)*(1-gaussian_filter(binary_dilation(halo.reshape(h, w), iterations=round(.084/FINE)).astype(float), .042/FINE)).ravel(); hid = np.flatnonzero(shown < .999)
    pale = some[(far[some] > 1.12) & clear[some]]
    lit = np.exp(4*(tone_[pale]-np.quantile(tone_[pale], .95)))
    def fill(i):
        """An iris is the same all round, so its hidden part is what lies as far from the pupil. The white goes on as it is at the nearest place."""
        a = np.minimum(far[i], 1.1)[:, None]-far[some]; b = np.abs(turn[i][:, None]-turn[some]); b = np.minimum(b, 2*np.pi-b)*far[i][:, None]; g = 1/(1+(a/.045)**2)**3/(.14+b)**2; ring = g @ c[some]/g.sum(1, keepdims=True)
        g = 1/(((way[i][:, None]-way[pale])**2).sum(-1)+.09**2)**1.5*lit; w_ = smooth(1.03, 1.12, far[i])[:, None]; return ring*(1-w_)+w_*(g @ c[pale]/g.sum(1, keepdims=True))
    full = c.copy(); full[hid] = c[hid]*shown[hid, None]+np.concatenate(together(fill, np.array_split(hid, max(1, len(hid)//600))))*(1-shown[hid, None]); i = np.arange(h*w).reshape(h, w); f = np.concatenate((np.stack((i[:-1, :-1], i[:-1, 1:], i[1:, 1:]), -1).reshape(-1, 3), np.stack((i[:-1, :-1], i[1:, 1:], i[1:, :-1]), -1).reshape(-1, 3)))
    full = fibres(full, far, turn, 0 if o.side < 0 else 1); own, g, shine = np.zeros(0, int), f[:0], c[:0]
    spots, many = label(glint.reshape(h, w)); size = np.bincount(spots.ravel(), minlength=many+1)[1:]*FINE**2
    if many and size.max() > .001:                                     # a glint is a small round window. A picture has only a few dots of it, so its shape is taken from those and its edge is drawn anew
        i = np.flatnonzero(spots.ravel() == 1+size.argmax()); a = (way[i]*R) @ (E := np.stack((unit(np.cross([0, 0, 1.], way[i].mean(0))), np.cross(unit(way[i].mean(0)), unit(np.cross([0, 0, 1.], way[i].mean(0))))), 1)); mid = a.mean(0); S = np.cov(a.T)+np.eye(2)*.003**2; d = (way*R) @ E-mid; round_ = np.sqrt(np.einsum("ni,ij,nj->n", d, np.linalg.inv(S), d))/2; round_[(way @ way[i].mean(0)) < .7] = 9
        g = f[(round_[f] < 1.45).all(1)]; own = np.unique(g); w_ = 1-smooth(.75, 1.35, round_[own])[:, None]; shine = full[own]*(1-w_)+w_*np.maximum(np.quantile(c[i], .8, axis=0), .9)
    at = np.full(h*w, -1); at[own] = np.arange(len(own))
    under = lambda c, most: c*np.minimum(1, most/np.maximum(c.max(1, keepdims=True), 1e-6))      # paint at the very top of the film leaves a coloured fringe where it moves past something dark
    return SimpleNamespace(p=q, n=way, f=f, c=under(tone(q, light(full)), .82), glint=SimpleNamespace(p=C+(R+.02)*way[own], n=way[own], f=at[g], c=under(tone(q[own], light(shine)), .93)))


def together_again(d, skin, body, parts):
    """The figure put together again: the new points of the skin after the old ones, new things behind everything. `body` holds what its points carry, `parts` the things:
    their points, normals, facets, colours, places on pictures and on bones. Also gives where every point went."""
    count = len(d["p"]); n0 = int(d["skin"]); fresh = skin.many-count; at, F = skin.many, []
    for q in parts: F.append(q[2]+at); at += len(q[0])
    order = np.r_[np.arange(n0), np.arange(count, skin.many), np.arange(n0, count)]; to = np.empty(at, np.int64); to[order] = np.arange(skin.many); to[skin.many:] = np.arange(skin.many, at); join = lambda k, i: np.concatenate((body[k][order], *(q[i] for q in parts))).astype(d[k].dtype)
    out = dict(d, **{k: join(k, i) for k, i in (("p", 0), ("n", 1), ("colour", 3), ("seen", 4), ("bind", 5))}, f=to[np.concatenate((skin.f, *F))].astype(d["f"].dtype), skin=n0+fresh, piece=skin.carried("piece_")[order[:n0+fresh]].astype(d["piece"].dtype), rings=np.array([*d["rings"][:3], d["rings"][3]+at-skin.many]))
    if "tags" in d: out["tags"] = np.concatenate((skin.carried("tags")[order], np.zeros(at-skin.many, d["tags"].dtype)))
    return out, to


def finished(d, limbs, skin, made, view, rgb, tell):
    """The skin on its lids and the balls behind it."""
    count = len(d["p"]); keys = "n", "colour", "seen", "bind"; body = {k: skin.carried(k) for k in keys}; body["p"] = skin.p.astype("f4"); bones = sum(max(1, len(l["joints"])-1) for l in limbs); head = sum(max(1, len(l["joints"])-1) for l in limbs[:[l["name"] for l in limbs].index("head")])
    held = body["bind"]["bone"].astype(int); held[held >= bones] += 4; body["bind"]["bone"] = held; limbs = [dict(l) for l in limbs]
    parts = []
    height = d["_height"]/170
    for e, m in enumerate(made):
        turn = lidded(skin.p, m, view, rgb); at_ = np.zeros(skin.many); at_[m.near] = turn; at_[m.lip[0]] = at_[m.lip[1]]; m.near = np.union1d(m.near, m.lip[0]); turn = at_[m.near]; most = float(np.ceil(turn.max())); lid, eye = bones+2*e+1, bones+2*e; tell("lid", m.side, "shuts", most); i = m.near[turn > 0]; w = np.round(np.clip(turn[turn > 0]/most, 0, 1)*65535); b = body["bind"]; b["bone"][i] = [lid, head, 0, 0]; b["weight"][i] = np.stack((w, 65535-w, 0*w, 0*w), 1); b["middle"][i] = m.C*height
        limbs += [dict(name=f"{m.side}_eye", on="head", joints=[m.C.tolist()], radii=[m.R], goes=round(min(2.04*m.o.iris[2]/m.k/m.R, 1), 3), **{"as": "eye"}), dict(name=f"{m.side}_lid", on="head", joints=[m.C.tolist()], radii=[m.R], goes=most, **{"as": "lid"})]
        deep = m.inner[m.inner < count]; tree = cKDTree(d["p"][deep]); lit = np.median(d["seen"]["see"][deep, skin.coat])/255*LIT*d["even"].reshape(-1, 4)[(skin.coat+1)*(len(d["even"])//int(d["rings"][0]+3*d["rings"][1]))-1, :3]; full = light(rgb); wide = np.stack([gaussian_filter(full[..., k], .6*m.k) for k in range(3)], -1).sum(2)
        def tone(q, c):
            """The same colours as coreWorn in Core.metal shows of a picture."""
            u = view(q); about = map_coordinates(wide, [u[:, 1]-.5, u[:, 0]-.5], order=1, mode="nearest"); return c*lit*np.clip((c.sum(1)+.02)/(about+.02), .3, 3)[:, None]**float(d.get("crisp", 0))
        eyeball = painted(m, view, rgb, tone); tell("paint", m.side, lit.round(2).tolist(), "glint", len(eyeball.glint.p))
        for part, goes in ((eyeball, 1.), (eyeball.glint, GLINT)):
            c = len(part.p); s = d["seen"][deep[tree.query(part.p)[1]]].copy() if c else d["seen"][:0]; s["face"], s["see"] = 0, 0; s["own"][:, 0, 0] = -127; s["own"][:, 0, 1] = 0; b = np.zeros(c, d["bind"].dtype); b["bone"][:, :2] = eye, head; b["weight"][:, 0] = w = round(goes*65535); b["weight"][:, 1] = 65535-w; b["middle"] = m.C*height
            parts.append((part.p, part.n, part.f, part.c, s, b))
    out, to = together_again(d, skin, body, parts); out["limbs"] = json.dumps(limbs)
    if "cloth.hip" in d: out["cloth.hip"] = np.pad(d["cloth.hip"], ((0, 0), (0, len(limbs)-len(json.loads(str(d["limbs"]))))))      # no cloth hangs on an eye
    return out, to


def set_eyes(here, height, tell=lambda *a: None):
    """Give the figure kept in a folder its eyes, once. True when it has new ones."""
    from .overlay import View
    from .shared import put, whole
    with np.load(here/"worn.npz") as z: d = {k: z[k] for k in z.files}
    if "sight" in d or not (here/"overlay.npz").is_file(): return False
    with np.load(here/"overlay.npz") as z: names = json.loads(str(z["names"])); marks = {k: np.array(q) for k, q in json.loads(str(z["marks"])).items()}; views = {n: View(v, float(f), m) for n, v, f, m in zip(names, z["v"], z["far"], z["mid"])}
    coats = [np.asarray(Image.open(q)) for q in sorted(here.glob("coat-*.png"))]; d["_height"] = height; d["piece_"] = np.r_[d["piece"], np.full(len(d["p"])-int(d["skin"]), -1)]; made = sighted(d, json.loads(str(d["limbs"])), names, views, marks, coats, tell); new = {k: v for k, v in (made[0] if made else d).items() if k not in ("_height", "piece_")}
    if made:
        coat = here/f"coat-{made[2]:02d}.png"; old = here/"before-eyes"
        old.mkdir(exist_ok=True)
        if not (old/"worn.npz").is_file() or not (old/"worn.npz").samefile(here/"worn.npz"):      # a retry after the coat was written must keep the first copy
            for p in (coat, here/"raised.npz", here/"worn.npz"):
                if p.is_file():
                    with whole(old/p.name) as copy: copy.hardlink_to(p)
        touch.renumber(here, d["key"], made[1])
        put(coat, Image.fromarray(np.dstack((np.uint8(made[3]*255+.5), coats[made[2]][..., 3]))), compress_level=1)
    with whole(here/"worn.npz") as file: np.savez(file, **new, sight=len(made[0]["p"]) if made else 0)
    return bool(made)
