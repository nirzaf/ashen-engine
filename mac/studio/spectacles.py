"""Glasses, found in pictures of a face from several sides and made as a thing of their own.

One pair of rims, the same on both sides, is laid on the lines drawn in every picture at once: lines
have a direction, so an eyelid or a brow that crosses it does not count. How far they stand off the
face is what the pictures from the side say. Where no such lines are, there are no glasses."""
from __future__ import annotations
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from .crew import hands

STEPS = 96
T = np.linspace(0, 2*np.pi, STEPS, endpoint=False)
WAVES = np.stack([np.ones(STEPS)]+[g(j*T) for j in range(1, 7) for g in (np.cos, np.sin)]); STIFF = np.r_[1., np.repeat(1+np.arange(6)*.6, 2)]


class Lines:
    """The bright lines of one picture round the eyes, with the way they run."""

    def __init__(self, view, q, eye, blurs, fine=.13, edges=False, dark=False):
        self.view, self.q = view, q; self.big = big = np.exp(view.v[3]); c = q.on(view(eye*[[1, 1, 1], [-1, 1, 1]])).mean(0); R = 13*big; lo = np.maximum((c-[R, .45*R]).astype(int), 0); hi = np.minimum((c+[R, .45*R]).astype(int), [q.wide, q.tall]); self.lo = lo
        t = view.turn[1]; self.side = np.degrees(np.arctan2(t[0], t[1])); b = gaussian_filter((1-2*dark)*q.rgb[lo[1]:hi[1], lo[0]:hi[0]].mean(2), fine*big)
        gy, gx = np.gradient(b); gyy, gyx = np.gradient(gy); gxx = np.gradient(gx, axis=1); m = np.clip(np.hypot((gxx-gyy)/2, gyx)-(gxx+gyy)/2, 0, None); m = np.clip(m/max(np.percentile(m, 95), 1e-9), 0, 1); a = np.arctan2(2*gyx, gxx-gyy); C, S = -m*np.cos(a), -m*np.sin(a); self.maps = {}
        if edges: e = np.hypot(gx, gy); e2 = np.clip(e/max(np.percentile(e, 93), 1e-9), 0, 1); b = 2*np.arctan2(gy, gx); C, S = C+e2*np.cos(b), S+e2*np.sin(b)
        for blur in blurs: M, X, Y = (gaussian_filter(k, blur*big) for k in (np.hypot(C, S), C, S)); top = max(np.percentile(M, 98.5), 1e-9); self.maps[blur] = X/top, Y/top

    def says(self, p, blur, loop=True):
        """How well a line in space lies on a drawn one: 1 on it, 0 off it, less across it."""
        return self.runs(self.q.on(self.view(p)), blur, loop)

    def runs(self, u, blur, loop=False):
        """The same for a line on the picture."""
        u = u-self.lo; d = np.roll(u, -1, 0)-np.roll(u, 1, 0) if loop else np.gradient(u, axis=0); a = 2*np.arctan2(-d[:, 0], d[:, 1]); at = [u[:, 1]-.5, u[:, 0]-.5]; C, S = self.maps[blur]
        return np.clip(map_coordinates(C, at, order=1)*np.cos(a)+map_coordinates(S, at, order=1)*np.sin(a), -.2, 1)


class Spectacles:
    """What was found: the inner and the outer line of a rim, and how each picture holds them."""

    def __init__(self, eye):
        self.eye = np.asarray(eye, float); k = self.k = eye[0]/3.5; self.at = np.array([1.1*eye[0], eye[1]-1.4*k, eye[2]-.6*k]); self.bend = np.array([.2, 0, 0.]); self.inner = k/(np.abs(np.cos(T)/2.8)**2.6+np.abs(np.sin(T)/2.1)**2.6)**(1/2.6); self.outer = None; self.held = {}

    def ring(self, r, bend=None, at=None):
        b, at = self.bend if bend is None else bend, self.at if at is None else at; x, z = r*np.cos(T), r*np.sin(T); return at+np.stack((x, b[0]*x+b[1]*z+b[2]*x*x, z), 1)

    def hold(self, p, how):
        """A picture draws them a little differently from the next: turned, or moved by a hair."""
        return (p-self.eye*[0, 1, 1]) @ Rotation.from_rotvec(how[:3]).as_matrix().T+self.eye*[0, 1, 1]+how[3:]


def seen(q, f): return abs(q.side) < 62 or f*q.view.turn[1][0] < 0


def fit(eye, views, pictures, names, tell=lambda *_: None):
    """The glasses a face wears in its pictures, or None."""
    g = Spectacles(eye); k = g.k; blurs = (.3, .18, .1, .05); L = {n: Lines(views[n], pictures[n], g.eye, blurs) for n in names}; keys = list(L); n = len(keys); W = len(WAVES); start = g.inner.copy(); at0, bend0 = g.at.copy(), g.bend.copy(); M = 6+W

    def parts(p): return at0+p[:3], bend0+p[3:6], start+p[6:M] @ WAVES, p[M:].reshape(n, 6)
    def off(p, blur):
        at, bend, r, held = parts(p); one = g.ring(r, bend, at); out = []
        for i, key in enumerate(keys):
            for f in (1, -1):
                if seen(L[key], f): out.append(1-L[key].says(g.hold(one*[f, 1, 1], held[i]), blur))
        return out
    firm = np.array([1 if min(abs(L[key].side), abs(abs(L[key].side)-90)) < 15 else .3 for key in keys])[:, None]      # the shape comes from the front and from the sides. One drawn halfway round is never quite at its angle, so it holds them as it likes
    def cost(p, blur): return np.concatenate((*[o*w for o, w in zip(off(p, blur), [w for key, w in zip(keys, np.maximum(firm[:, 0], .6)) for f in (1, -1) if seen(L[key], f)])], 4*p[:3]*[1, .3, .8], 4*p[3:6]*[8, 3, 30], 4.5*p[6:M]*STIFF, (p[M:].reshape(n, 6)*[60, 60, 60, 30, 30, 30]*firm).ravel()))
    p = np.zeros(M+6*n); scale = np.r_[.2, .2, .2, .1, .1, .02, np.full(W, .1), np.tile([.02]*3+[.05]*3, n)]
    for blur in blurs: p = least_squares(cost, p, args=(blur,), max_nfev=25, x_scale=scale).x
    g.at, g.bend, g.inner, held = parts(p); g.held = dict(zip(keys, held)); good = [1-o.mean() for o in off(p, .1)]; g.sure = float(np.median(good)); tell("glasses", round(g.sure, 2), [round(v, 2) for v in good], g.at.round(2), g.bend.round(3))
    if g.sure < .25: return None
    # the outer edge of the rim, the next line out from the inner one: a rim is thin along its top and stronger at its sides
    fine = {key: Lines(views[key], pictures[key], g.eye, blurs, .07, True) for key in keys}; w0 = np.zeros(W); w0[0], w0[3] = .28*k, .12*k
    def out(w): return g.inner+np.maximum(.08*k, w @ WAVES)
    def cost(w, blur):
        one = g.ring(out(w)); clear = 1-np.exp(-((out(w)-g.inner)/.16/k)**2)      # on the inner line it would only find that one again
        return np.concatenate((*[1-clear*fine[key].says(g.hold(one*[f, 1, 1], g.held[key]), blur) for key in keys for f in (1, -1) if seen(L[key], f)], 5*(w-w0)*STIFF))
    w = w0 = min((w0*s for s in np.linspace(.5, 1.7, 13)), key=lambda w: np.square(cost(w, .1)[:-W]).sum())
    for blur in blurs[2:]: w = least_squares(cost, w, args=(blur,), max_nfev=25, x_scale=.05).x
    g.outer = out(w); edge = float(1-cost(w, .05)[:-W].mean()); tell("rim", round(edge, 2), (g.outer-g.inner)[::8].round(2))
    # an arm: a straight bar from the upper outer corner back to the ear, with a line along its top and one along its foot
    c = g.ring(g.outer); corner = c[np.argmax(c[:, 0]+.55*c[:, 2])]; s = np.linspace(0, 1, 40)[:, None]; far = [key for key in keys if 25 < abs(L[key].side)]
    def bar(a): return corner+a[:3]+s*(np.array([.2, 10, .4])*k+a[3:6]*[1, 0, 1]), max(.12*k, a[6])
    def lies(a, blur):
        one, h = bar(a); res = []
        for key in far:
            f = 1 if L[key].view.turn[1][0] < 0 else -1
            res.append(.8+.8*L[key].says(g.hold(one*[f, 1, 1], g.held[key]), blur, False))
            for up in (h, -h): res.append(1-L[key].says(g.hold((one+[0, 0, up])*[f, 1, 1], g.held[key]), blur, False))
        return np.concatenate((*res, 3*(a-a0)[:3]*[2, 1, 1.5], 3*(a-a0)[3:6]*[1, 1, .7], 6*(a[6:]-a0[6:])))
    if far:
        a0 = np.zeros(7); tries = [np.r_[0, 0, z, 0, 0, e, h] for z in np.linspace(-.9, .3, 9)*k for e in (-.6, 0, .6) for h in (.15*k, .22*k, .29*k, .36*k, .43*k)]; a0 = min(tries, key=lambda a: np.square(lies(a, .18)[:-7]).sum()); a = a0.copy()
        for blur in blurs[1:]: a = least_squares(lies, a, args=(blur,), max_nfev=25, x_scale=np.r_[np.full(6, .1), .03]).x
        g.bar, g.high = bar(a); g.shows = np.mean([np.maximum.reduce([L[key].says(g.hold((g.bar+[0, 0, up])*[1 if L[key].view.turn[1][0] < 0 else -1, 1, 1], g.held[key]), .1, False) for up in (g.high, -g.high)]) for key in far], 0); arm = float(np.mean([L[key].says(g.hold((g.bar+[0, 0, up])*[1 if L[key].view.turn[1][0] < 0 else -1, 1, 1], g.held[key]), .05, False).mean() for key in far for up in (g.high, -g.high)])); tell("arm", round(arm, 2), a.round(2), round(g.high, 2))
        thin = np.linspace(.3, 1, 15); g.thin = float(thin[int(np.argmax([np.mean([L[key].says(g.hold((g.bar+[0, 0, 1]*(up*np.linspace(1, t, len(g.bar)))[:, None])*[1 if L[key].view.turn[1][0] < 0 else -1, 1, 1], g.held[key]), .05, False).mean() for key in far for up in (g.high, -g.high)])-.1*abs(t-.5) for t in thin]))]); tell("thin", round(g.thin, 2))      # an arm is thinner at the ear
        beside = [key for key in far if abs(L[key].side) > 75] or far; own = {key: Lines(views[key], pictures[key], g.eye, blurs, .07, True) for key in beside}; up = np.arange(.08, .75, .02)*k; part = slice(1, 15)      # how high it stands above and below that line, each by its own edge, where no hair lies over it yet
        reach = [up[int(np.argmax([np.mean([o[key].says(g.hold((g.bar+[0, 0, way*h])*[1 if L[key].view.turn[1][0] < 0 else -1, 1, 1], g.held[key]), .05, False)[part].mean() for o in (own, L) for key in beside]) for h in up]))] for way in (1, -1)]; tell("high", np.round(reach, 2)); g.bar = g.bar+[0, 0, (reach[0]-reach[1])/2]; g.high = sum(reach)/2
        if edge+arm < .5: return None                                    # the lids and the brow of a bare face draw something like a rim, and nothing like the bar to the ear
    elif edge < .3: return None
    else: g.bar, g.high = bar(np.r_[np.zeros(6), .25*k]); g.shows = np.ones(len(g.bar)); g.thin = .7
    # and the piece between them, as far out as the front shows it
    ahead = [key for key in keys if abs(L[key].side) < 32] or keys; h = np.linspace(-.7, .7, 9)*g.high; reach = np.linspace(0, 1.5, 46)*k
    says = [np.mean([fine[key].says(g.hold((g.bar[0]+np.stack((0*h+x, 0*h, h), 1))*[f, 1, 1], g.held[key]), .05, False).mean() for key in ahead for f in (1, -1)]) for x in reach]
    g.out = float(reach[int(np.argmax(np.array(says)*(reach > .25*k)))]); tell("hinge", round(g.out, 2), round(max(says), 2)); g.bridge = across(L, g, keys, fine, pictures); tell("bridge", g.bridge.round(2))
    return g


def across(L, g, keys, fine, pictures):
    """The bridge: where between the rims the front shows a line along its top and one along its foot, and between them the tone of a rim, not of the shadow it throws."""
    k = g.k; outer = g.ring(g.outer); half = np.abs(outer[:, 0]).min(); x = np.linspace(-.8, .8, 15)[:, None]*max(half, .3*k); y = outer[np.argmin(outer[:, 0]), 1]; ahead = [n for n in keys if abs(L[n].side) < 32] or keys
    z = np.arange(g.eye[2]-1.1*k, g.eye[2]+1.1*k, .05*k); line = lambda v: np.mean([fine[n].says(g.hold(np.c_[x, 0*x+y, 0*x+v], g.held[n]), .05, False).mean() for n in ahead]); s = np.array([line(v) for v in z]); d = np.arange(5, 16)
    def tone(n, p): u = pictures[n].on(L[n].view(g.hold(p, g.held[n]))); return map_coordinates(pictures[n].rgb.mean(2), [u[:, 1]-.5, u[:, 0]-.5], order=1, mode="nearest")
    own = {n: np.median(np.concatenate([tone(n, g.ring((g.inner+g.outer)/2)*[f, 1, 1]) for f in (1, -1)])) for n in ahead}; off = np.array([np.mean([abs(np.median(tone(n, np.c_[x, 0*x+y, 0*x+v]))-own[n]) for n in ahead]) for v in z])
    best = max(((s[i]+s[i+j]-4*off[i+1:i+j].mean(), i, j) for j in d for i in range(len(z)-j)), default=(0, len(z)//2, 8)); low, high = z[best[1]], z[best[1]+best[2]]; return np.array([(low+high)/2, (high-low)/2])


def tube(path, up, out, high, thick, closed=False):
    """A bar with rounded edges along a path: `high` along `up`, `thick` along `out`, both to each side."""
    a = np.linspace(0, 2*np.pi, 16, endpoint=False); c, s = (np.sign(v)*np.abs(v)**.5 for v in (np.cos(a), np.sin(a))); high, thick = (np.broadcast_to(v, len(path))[:, None, None] for v in (high, thick)); p = path[:, None]+c[None, :, None]*high*up[:, None]+s[None, :, None]*thick*out[:, None]
    n = np.cos(a)[None, :, None]*up[:, None]/high+np.sin(a)[None, :, None]*out[:, None]/thick; n /= np.linalg.norm(n, axis=2, keepdims=True); m, r = len(path), len(a); i = np.arange(m if closed else m-1)[:, None]*r; j = np.arange(r); A, B = i+j, i+(j+1) % r; C, D = (A+r) % (m*r), (B+r) % (m*r); f = np.concatenate((np.stack((A, C, B), 2), np.stack((B, C, D), 2))).reshape(-1, 3); q = p.reshape(-1, 3); w = n.reshape(-1, 3)
    if not closed:
        for at, turn in ((0, -1), (m-1, 1)):
            way = (path[at]-path[at-turn]); way = way/np.linalg.norm(way); s0 = len(q); q = np.r_[q, p[at], path[at][None]]; w = np.r_[w, np.tile(way, (r+1, 1))]; f = np.r_[f, np.stack((s0+j, s0+(j+1) % r, np.full(r, s0+r)), 1)]
    v = np.cross(q[f[:, 1]]-q[f[:, 0]], q[f[:, 2]]-q[f[:, 0]]); wrong = np.einsum("ij,ij->i", v, w[f[:, 0]]) < 0; f[wrong] = f[wrong][:, ::-1]; return q, w, f


def worn(g, field):
    """The found glasses as solid parts, in centimetres: for each its places, the way they face, its facets."""
    k = g.k; parts = {}; deep = .2*k
    inner, outer = g.ring(g.inner), g.ring(g.outer); mid, half = (inner+outer)/2, np.linalg.norm(outer-inner, axis=1)/2; up = (outer-inner)/np.maximum(2*half[:, None], 1e-6); along = np.roll(mid, -1, 0)-np.roll(mid, 1, 0); out = np.cross(along, up); out /= np.linalg.norm(out, axis=1, keepdims=True); out *= np.sign(out[:, 1:2]); mid = mid+out*deep*.6
    parts["rim"] = tube(mid, up, out, half, deep, True)
    z, h = g.bridge; m = mid[(np.abs(mid[:, 2]-z) < 1.2*h) & (mid[:, 0] < g.at[0])]; m = m if len(m) else mid[[np.argmin(mid[:, 0])]]; end = m.mean(0)+[.1*k, 0, 0]; x = np.linspace(0, 1, 13)[:, None]; path = np.c_[end[0]*x, end[1]+0*x, z+.1*k*(1-x*x)+0*x]; 
    for _ in range(12): path[:, 1] -= np.clip(deep+.04*k-field(path), 0, .2*k).max()*(1-x[:, 0]**4)
    way = np.gradient(path, axis=0); way /= np.linalg.norm(way, axis=1, keepdims=True); o = np.tile([0., 1, 0], (13, 1)); o -= way*(o*way).sum(1, keepdims=True); parts["bridge"] = tube(path, np.cross(way, o), o, h, deep*.8)
    corner = g.bar[0]+[g.out, 0, 0]; from_ = mid[np.argmin(np.linalg.norm((mid-corner)*[.3, 0, 1], axis=1)+9*(mid[:, 0] < g.at[0]))]; end = corner+[-.12*k, 0, 0]; x = np.linspace(0, 1, 13)[:, None]; path = from_+(end-from_)*x+[0, .12*k, 0]*x*x      # the rim widens into it: its top runs on from the rim's own, its foot curves down into the rim
    edge = g.ring(g.outer)[:STEPS//4+1]; over = edge[np.argsort(edge[:, 0])]; line = end[2]+1.15*g.high; top = np.minimum(line+.5*(1-x[:, 0])*g.high, np.maximum(line, np.interp(path[:, 0], over[:, 0], over[:, 2])-.02*k)); foot = end[2]-(1.15+1.6*(1-x[:, 0])**2)*g.high; path[:, 2] = (top+foot)/2
    way = np.gradient(path*[1, 1, 0], axis=0); way /= np.linalg.norm(way, axis=1, keepdims=True); o = np.tile([0., 1, 0], (13, 1)); o -= way*(o*way).sum(1, keepdims=True); parts["hinge"] = tube(path, np.tile([0., 0, 1], (13, 1)), o, (top-foot)/2, deep*1.1)
    line = np.linspace(0, 1, 48)[:, None]; bar = g.bar[0]+(g.bar[-1]-g.bar[0])*line+[g.out-.1*k, 0, 0]; path = np.r_[bar, tail(bar[-1], 5.9*k)]; hook = path[len(bar):]; high = np.r_[np.linspace(g.high, g.thin*g.high, len(bar)), g.high*(g.thin+(max(.62, g.thin)-g.thin)*np.linspace(0, 1, len(hook)))]
    def laid(s):
        """The arm on one side: it lies against the head and not in it, and behind the ear it goes in to the head."""
        p = path.copy(); m = len(bar); x = np.linspace(0, 1, m); free = np.r_[np.clip((x-.25)/.45, 0, 1)**2, np.ones(len(hook))]; under = 1-np.interp(x, np.linspace(0, 1, len(g.shows)), gaussian_filter(np.clip((g.shows-.05)/.3, 0, 1), 2, mode="nearest")); clear = np.r_[.05-.4*under*np.clip((x-.15)/.15, 0, 1), np.full(len(hook), .05)]*k      # hair lies over it where no picture shows it
        for _ in range(40): d = field(p*[s, 1, 1]); push = np.clip(clear-d, 0, .25*k)*(np.abs(p[:, 0]) < 12*k); push = np.where(d < -1.1*k, 0, push)-free*np.clip(d-clear, 0, .2*k); p[:, 0] += np.convolve(np.pad(push, 3, mode="edge"), np.ones(7)/7, "valid")
        p[:, 0] = np.where(np.arange(len(p)) < 8, p[:, 0], gaussian_filter(p[:, 0], 3, mode="nearest"))
        return p, temple(p, high, .1*k)
    both = {s: laid(s) for s in (1, -1)}; g.path = {s: v[0] for s, v in both.items()}; g.tall = high; parts["arm"] = both[1][1]; parts["arm across"] = both[-1][1]
    return parts


def temple(p, high, thick):
    """An arm as a solid bar along its path, its broad side to the head and its end round."""
    left = np.linalg.norm(np.diff(p, axis=0), axis=1)[::-1].cumsum()[::-1]; left = np.r_[left, 0]; high = high*np.sqrt(np.clip(1-np.clip(1-left/np.maximum(high, 1e-6), 0, .95)**2, 0, 1))
    way = np.gradient(p, axis=0); way /= np.linalg.norm(way, axis=1, keepdims=True); o = np.tile([1., 0, 0], (len(p), 1)); o -= way*(o*way).sum(1, keepdims=True); o /= np.linalg.norm(o, axis=1, keepdims=True); return tube(p, np.cross(way, o), o, high, thick)


def tail(end, ear):
    """Where an arm goes on behind an ear of that height: down along it, ever steeper."""
    t = 1-(1-np.linspace(0, 1, 14)[1:, None])**1.7; return end+ear*np.array([0, .46, -.51])*np.c_[0*t, 1.2*t-.2*t*t, .35*t+.65*t*t]


def pressed(at, much, keep=.3):
    """How far in goes what stands out `much` too far, seen from outside `at` these places. Of layers that lie over one another each stays under the one above it, or they would end in one place and show through each other in shreds."""
    _, j = cKDTree(at).query(at, 12, workers=hands()); top = much[j].max(1)[j].mean(1); return much+keep*np.maximum(top-much, 0)


def rested(path, high, k, skin, ears, side, bar=48, give=.8):
    """An arm as it lies on the finished head, and what gives way to it. It bends down just behind the top of the ear. It is stiff, so it runs like a band pulled tight from its hinge to its end: straight wherever nothing holds it off. Hair is soft and lets itself be pressed down as far as `give`, so no arm winds round it.
    It goes in behind the ear, whose upper part leans out to make room. Returns the path, the skin, and the ears."""
    p = path*[side, 1, 1]; q = skin*[side, 1, 1]; thick = .1*k; mine = [i for i, e in enumerate(ears) if np.median(e[:, 0])*side > 0]; ear = ears[mine[0]]*[side, 1, 1] if mine else None
    if ear is not None:
        tall = np.ptp(ear[:, 2]); peak = np.median(ear[ear[:, 2] > ear[:, 2].max()-.03*tall, 1]); end = p[0]+(p[bar-1]-p[0])*(peak+.1*tall-p[0, 1])/(p[bar-1, 1]-p[0, 1]); p = np.r_[p[0]+(end-p[0])*np.linspace(0, 1, bar)[:, None], tail(end, tall)]
    near = np.flatnonzero((q[:, 0] > .5*p[:, 0].min()) & (q[:, 1] > p[0, 1]-k) & (q[:, 1] < p[:, 1].max()+k) & (q[:, 2] > p[:, 2].min()-2*k) & (q[:, 2] < p[:, 2].max()+2*k)); v = q[near]; tree = cKDTree(v[:, 1:])
    m_ = m = len(p); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p[:, 1:], axis=0), axis=1))]; over = np.array([np.quantile(v[i, 0], .95) if len(i := tree.query_ball_point(a[1:], max(h, .15*k))) else -9. for a, h in zip(p, high)]); soft = np.r_[np.full(bar, give), np.linspace(give, .22, m-bar)]*k; least = np.maximum(over-soft, 0)+thick; least[0] = p[0, 0]
    x = np.interp(s, s[(h := hull(s, least))], least[h]); x += (gaussian_filter(x, 2.5, mode="nearest")-x)*np.clip(s/(1.5*k), 0, 1); p[:, 0] = x
    if ear is not None:                                                  # it leans out a little as one, its lobe stays where it is, and where the arm goes in behind it the ear gives way for the rest
        d, i = cKDTree(p[:, 1:]).query(ear[:, 1:]); m = (d < high[i]) & (ear[:, 1] > np.quantile(ear[:, 1], .35)); lean = np.clip(np.quantile((x[i]+thick+.05*k-ear[:, 0])[m], .97), 0, .62*k) if m.any() else 0.; z = np.clip((ear[:, 2]-ear[:, 2].min())/tall, 0, 1); most = min(lean, .2*k); ear[:, 0] += most*np.clip(z/.85, 0, 1)+(lean-most)*np.exp(-(np.maximum(d-high[i], 0)/(.4*k))**2)*np.clip(z/.5, 0, 1)*np.clip((peak+.12*tall-ear[:, 1])/(.3*tall), 0, 1); ears = [ear*[side, 1, 1] if j == mine[0] else e for j, e in enumerate(ears)]
        d = cKDTree(ear[:, 1:]).query_ball_point(p[:, 1:], high+.05*k); room = np.array([np.quantile(ear[a, 0], .1)-thick-.04*k if len(a) > 5 else np.inf for a in d]); under = np.clip(room-x, -.45*k, 0); x += np.minimum(gaussian_filter(np.array([under[max(0, a-1):a+2].min() for a in range(m_)]), 1.5, mode="nearest"), 0); p[:, 0] = x      # and the arm bows in to pass under it
    # what lies under it is pressed in, with soft walls to both sides
    d, i = cKDTree(p[:, 1:]).query(v[:, 1:], 2); w = d[:, 1]/np.maximum(d.sum(1), 1e-9); on = lambda a: a[i[:, 0]]*w+a[i[:, 1]]*(1-w); gap = np.maximum(d[:, 0]-1.15*on(high), 0); after = np.maximum(v[:, 1]-p[-1, 1], p[0, 1]-v[:, 1]); top = on(x)-thick-.03*k+gap**2/(gap+.4*k)*1.6+np.maximum(after, 0)*2; e = .12*k; much = pressed(v[:, 1:], v[:, 0]-top); down = np.where(much > -e, np.where(much < e, (much+e)**2/(4*e), much), 0); q[near, 0] -= down*(1-np.clip(d[:, 0]/k-1, 0, 1)**2*(3-2*np.clip(d[:, 0]/k-1, 0, 1)))
    return p*[side, 1, 1], q*[side, 1, 1], ears


def crossed(line, r, path, high, k, side):
    """A lock that crosses an arm hangs over it. It is moved out as one there, and little by little back to where it was."""
    p, a = path*[side, 1, 1], line*[side, 1, 1]
    if np.median(a[:, 0]) < .3*p[:, 0].min(): return line
    d, i = cKDTree(p[:, 1:]).query(a[:, 1:]); j = int(np.argmin(d))
    if d[j] > .3*k: return line
    over = p[i[j], 0]+.14*k+r[j]-a[j, 0]; way = np.r_[0, np.cumsum(np.linalg.norm(np.diff(a, axis=0), axis=1))]; a[:, 0] += max(over, 0)*np.exp(-((way-way[j])/(1.1*k))**2); return a*[side, 1, 1]


def hull(s, x):
    """The points a band touches that is pulled tight over x along s."""
    out = []
    for i in range(len(s)):
        while len(out) > 1 and (x[out[-1]]-x[out[-2]])*(s[i]-s[out[-2]]) <= (x[i]-x[out[-2]])*(s[out[-1]]-s[out[-2]]): out.pop()
        out.append(i)
    return np.array(out)


def drawn(g, view, q, name):
    """Where a picture shows its glasses: the frame to be painted over, the glass, through which it tells little of the face from the side, and the arm from where it lies on hair to its end behind an ear."""
    from PIL import Image, ImageDraw
    big = np.exp(view.v[3]); how = g.held.get(name, np.zeros(6)); hole, glass, hook = (Image.new("L", (q.wide, q.tall)) for _ in range(3)); D, G, H = (ImageDraw.Draw(a) for a in (hole, glass, hook)); side = view.turn[1][0]; flat = abs(np.degrees(np.arctan2(*view.turn[1][:2]))); k = g.k; px = lambda p, f: [tuple(u) for u in q.on(view(g.hold(p*[f, 1, 1], how)))]
    bar = lambda p, high, f, extra: D.polygon(px(p+np.c_[0*high, 0*high, high+extra], f)+px(p-np.c_[0*high, 0*high, high+extra], f)[::-1], fill=255)
    for f in (1, -1):
        near = f*side <= 0 or flat < 40
        if not near and flat > 75: continue
        outer, inner = g.ring(g.outer+.12*k), g.ring(g.inner-.1*k); back = np.array([0, .4*k*(flat > 25), 0]); n = STEPS
        for i in range(n): j = (i+1) % n; D.polygon(px(np.array([inner[i], inner[j], outer[j]+back, outer[i]+back]), f), fill=255); D.polygon(px(np.array([inner[i]+back, inner[j]+back, outer[j], outer[i]]), f), fill=255)
        if near: G.polygon(px(outer, f), fill=255); some = g.path[f][:48]; bar(some, g.tall[:48], f, (.12 if flat < 60 else .3)*k); flat > 40 and H.line(px(some[24:], f), fill=255, width=max(1, int((2*g.tall[24:48].max()+.3*k)*big))); H.line(px(g.path[f][46:], f), fill=255, width=max(1, int(1.5*k*big)), joint="curve")
        x = np.linspace(-.1, 1, 5)[:, None]; a, b = g.ring(g.outer)[np.argmin(np.abs(g.ring(g.outer)[:, 2]-g.bar[0][2])+9*(np.cos(T) < 0))], g.bar[0]+[g.out+.12*k, 0, 0]; bar(a+(b-a)*x, np.full(5, 1.2*g.high), f, .12*k)
    if flat < 80: x = np.linspace(-1, 1, 9)[:, None]; e = np.abs(g.ring(g.outer)[:, 0]).min()+.1*k; bar(np.c_[e*x, 0*x+g.ring(g.outer)[np.argmin(g.ring(g.outer)[:, 0]), 1], g.bridge[0]+.1*k*(1-x*x)], np.full(9, g.bridge[1]), 1, .13*k)
    return np.asarray(hole) > 0, np.asarray(glass) > 0, np.asarray(hook) > 0


class Hidden:
    """What glasses hide of a face in one picture: from which row to which no outline is surely one of skin, and the lines drawn there, for the edge of a nose shows through a lens."""

    def __init__(self, g, view, q, name, wide=.12):
        rows = np.concatenate([q.on(view(g.hold(g.ring(g.outer+wide*g.k)*[f, 1, 1], g.held.get(name, np.zeros(6)))))[:, 1] for f in (1, -1)]); self.low, self.high = rows.max(), rows.min(); self.lines = Lines(view, q, g.eye, (.05,), .05, True)

    def bare(self, u): return ((u[:, 1] > self.low) | (u[:, 1] < self.high)).astype(float)


def coloured(g, parts, views, pictures):
    """The colours the frame has in the picture that shows each part best, the same all the way along but for the light at its edges. The outer side of a rim is as the arm is, for both are seen from beside."""
    names = list(g.held); side = lambda n: np.degrees(np.arctan2(*views[n].turn[1][:2])); front = min(names, key=lambda n: abs(side(n))); beside = [n for n in names if abs(side(n)) > 75] or [n for n in names if abs(side(n)) > 40] or [front]; k = g.k
    def look(n, p, f): u = pictures[n].on(views[n](g.hold(p*[f, 1, 1], g.held[n]))); return np.stack([map_coordinates(pictures[n].rgb[..., c], [u[:, 1]-.5, u[:, 0]-.5], order=1, mode="nearest") for c in range(3)], 1)
    level = np.linspace(-1, 1, 9); r = (g.inner+g.outer)/2; h = (g.outer-g.inner)/2; rim = np.array([np.median(np.concatenate([look(front, g.ring(r+v*h), f) for f in (1, -1)]), 0) for v in level]); s = slice(4, 26); lit = lambda c: c*(1+np.array([.12, .06, 0, -.03, -.05, -.03, 0, .06, .12]))[:, None]
    arm = np.array([np.median(np.concatenate([look(n, (g.path[f]+np.c_[0*g.tall, 0*g.tall, v*g.tall])[s], f) for n in beside for f in [1 if views[n].turn[1][0] < 0 else -1]]), 0) for v in level]); out = {}
    a = np.linspace(0, 2*np.pi, 16, endpoint=False); high = np.sign(np.cos(a))*np.abs(np.cos(a))**.5; wall = np.where(np.cos(a) > .6, np.where(np.sin(a) < -.1, .5, 1), 0)[:, None]; edge = np.clip(1.3*np.sin(a), -1, 1)
    for name, (p, w, f) in parts.items():
        tone = np.clip(lit(arm if name.startswith("arm") else rim), 0, 1); c = np.stack([np.interp(high, level, tone[:, j]) for j in range(3)], 1); c = c if name.startswith("arm") else c+(np.stack([np.interp(edge, level, np.clip(lit(arm), 0, 1)[:, j]) for j in range(3)], 1)-c)*wall; m = len(p)//16*16 if name == "rim" else (len(p)-34)//16*16; c = np.tile(c, (m//16, 1)); out[name] = np.r_[c, np.tile(tone[2:7].mean(0), (len(p)-m, 1))]
    return out
