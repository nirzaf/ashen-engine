"""Ears as the pictures from beside show them.

An ear is found by its own edge, its folds are as deep as they are dark, and it wears the colours of the one picture
that looks straight at it. So nothing that crosses it in another picture is ever painted on it."""
import numpy as np
from scipy.ndimage import distance_transform_edt as beyond, gaussian_filter as blur, label, map_coordinates
from scipy.spatial import cKDTree
from . import knobs
from .threads import together

unit = lambda v: v/np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)
smooth = lambda a, b, x: (lambda t: t*t*(3-2*t))(np.clip((x-a)/(b-a), 0, 1))
GREY = np.array([.25, .45, .3])
TURNS, RINGS = 180, 48


def straight(c): return np.where(c < .04045, c/12.92, ((np.maximum(c, 0)+.055)/1.055)**2.4)
def sample(a, x): return map_coordinates(a, [x[..., 1]-.5, x[..., 0]-.5], order=1, mode="nearest")


def edge(y, middle, usual, s, near=.72, past=1.5, like=1.12):
    """The way round an ear in a picture: for every direction from its middle, how far out it stops. `usual` is where a plain one would."""
    t = np.linspace(0, 2*np.pi, TURNS, endpoint=False); way = np.stack((np.cos(t), np.sin(t)), 1); share = np.linspace(near, past, 120); r = usual[:, None]*share; at = middle+way[:, None]*r[..., None]
    fine = blur(y, .03*s); step = np.stack([sample(fine, at+way[:, None]*e*s) for e in (-.16, -.07, .07, .16)], -1); inner, outer = step[..., 0]*.5+step[..., 1]*.5, step[..., 2]*.5+step[..., 3]*.5
    pay = np.clip((inner-outer)/np.maximum(inner+outer, 1e-3), -.05, .30)*6-.9*np.abs(share-like)**2*4      # an ear is lighter than what lies behind it
    rough = np.abs(y-blur(y, .10*s)); pay = pay-np.clip(sample(blur(rough, .06*s), at)/np.maximum(sample(blur(y, .1*s), at), .02), 0, .15)*2
    best, n = None, len(share); move = np.arange(-3, 4)
    P = np.concatenate((pay, pay, pay)); C = P[0].copy(); back = np.zeros((len(P), n), int)
    for i in range(1, len(P)):
        k = np.clip(np.arange(n)[:, None]+move, 0, n-1); c = C[k]-.045*np.abs(move)**1.5; j = c.argmax(1); back[i] = k[np.arange(n), j]; C = P[i]+c[np.arange(n), j]
    j = int(C.argmax()); line = np.zeros(len(P), int)
    for i in range(len(P)-1, -1, -1): line[i] = j; j = back[i][j]
    line = line[TURNS:2*TURNS]; out = r[np.arange(TURNS), line]; F = np.concatenate([np.ones((TURNS, 1))]+[np.stack((np.cos(k*t), np.sin(k*t)), 1) for k in range(1, 7)], 1); w = np.ones(TURNS); got = pay[np.arange(TURNS), line]
    for _ in range(12): c = np.linalg.solve((F*w[:, None]).T @ F+1e-6*np.eye(F.shape[1]), (F*w[:, None]).T @ out); e = np.abs(F @ c-out)/s; w = np.clip(got+.3, .05, 2)/(1+(e/.05)**2)      # an ear has no corners
    return F @ c, way, float(got.mean())


def ear(q, view, skin, mine):
    """One ear from one picture: its places as turns by rings, front and then back, its colours, and where the head under it goes."""
    s = float(np.exp(view.v[3])); y = q.rgb @ GREY; X = view(skin); depth = (skin-view.mid) @ view.turn[1]; x, far = X[mine], depth[mine]; middle = .5*(np.quantile(x, .02, 0)+np.quantile(x, .98, 0)); t = np.linspace(0, 2*np.pi, TURNS, endpoint=False)
    d = x-middle; a = np.arctan2(d[:, 1], d[:, 0]) % (2*np.pi); r = np.linalg.norm(d, axis=1); turn = np.abs((a[None]-t[:, None]+np.pi) % (2*np.pi)-np.pi); usual = np.array([np.quantile(r[k < .10], .985) if (k < .10).any() else np.nan for k in turn]); usual = blur(np.where(np.isfinite(usual), usual, np.nanmedian(usual)), 3., mode="wrap")
    old = middle, usual; out, way, sure = edge(y, middle, usual, s); ends = middle+way*out[:, None]; middle = .5*(ends.min(0)+ends.max(0)); d = ends-middle; b = np.arctan2(d[:, 1], d[:, 0]) % (2*np.pi); usual = np.interp(t, *(z[np.argsort(b)] for z in (b, np.linalg.norm(d, axis=1))), period=2*np.pi); out, way, sure = edge(y, middle, usual, s, .88, 1.12, 1.)
    rho = np.linspace(0, 1, RINGS)**.8; at = middle+way[:, None]*((out-.05*s)[:, None]*rho)[..., None]
    # the head goes on under it, and it stands out from that as a leaf does
    D = X-middle; R = np.linalg.norm(D, axis=1)/np.interp(np.arctan2(D[:, 1], D[:, 0]) % (2*np.pi), t, out, period=2*np.pi); side = np.abs(depth-np.median(far)) < 5; ring = side & ~mine & (R > 1.04) & (R < 1.7); quad = lambda u: (lambda u: np.stack([np.ones(len(u)), u[:, 0], u[:, 1], u[:, 0]**2, u[:, 1]**2, u[:, 0]*u[:, 1]], 1))((u.reshape(-1, 2)-middle)/s); w = np.ones(ring.sum())
    for _ in range(6): c = np.linalg.solve((quad(X[ring])*w[:, None]).T @ quad(X[ring])+1e-3*np.eye(6), (quad(X[ring])*w[:, None]).T @ depth[ring]); w = 1/(1+((depth[ring]-quad(X[ring]) @ c)/.3)**2)
    head = (quad(at) @ c).reshape(at.shape[:2]); u = x-old[0]; rim = r > .8*np.interp(a, t, old[1], period=2*np.pi); lean = np.linalg.lstsq(np.c_[u[rim], np.ones(rim.sum())], far[rim], rcond=None)[0]; leaf = np.minimum((at-old[0]) @ lean[:2]+lean[2], head-.06)
    rgb = straight(q.rgb).astype("f4"); tone = blur(np.log(np.maximum(rgb @ GREY, 1e-3)), .035*s); fold = sample(tone, at); w = np.broadcast_to(rho, fold.shape)*(rho < .97); base = (fold*w).sum()/w.sum(); high = fold-base; lo, hi = np.quantile(high[:, :-3], [.03, .95]); high = np.clip((high-lo)/max(hi-lo, 1e-3), 0, 1.05); up = blur(high, (1.2, .8), mode=("wrap", "nearest")); up[:, 0] = up[:, 0].mean()
    round_ = np.sqrt(np.clip(1-np.clip((rho-.88)/.12, 0, 1)**2, 0, 1)); deep = leaf-.10-(up-.72)*1.05*smooth(1., .84, rho)-.13*round_*smooth(.62, .88, rho)
    # its back leaves the rim, and goes in to the head
    back = np.linspace(1, .5, 14); k = np.clip(np.searchsorted(rho, back), 0, RINGS-1); ground = (quad(middle+way[:, None]*(out[:, None]*back)[..., None]) @ c).reshape(TURNS, -1); g = np.linspace(0, 1, 14); behind = np.maximum(leaf[:, k]+.28*np.sqrt(np.clip(1-(1-np.clip(g/.2, 0, 1))**2, 0, 1))+.0*g, deep[:, k]+.12*np.clip(g/.1, 0, 1)); behind = behind+(np.maximum(ground+.4, behind)-behind)*smooth(.45, 1., g)
    full = np.concatenate((at, middle+way[:, None]*((out-.05*s)[:, None]*back)[..., None]), 1); z = np.concatenate((deep, behind), 1); o, r_ = view.line(full.reshape(-1, 2)); o = np.broadcast_to(o, r_.shape); p = o+r_*((z.ravel()-(o-view.mid) @ view.turn[1])/(r_ @ view.turn[1]))[:, None]
    C = np.stack([sample(rgb[..., e], at) for e in range(3)], -1); plain = np.median(C[:, int(.5*RINGS):-4].reshape(-1, 3), 0); b = np.repeat(C[:, -1:], 14, 1); b = b+(plain*.8-b)*smooth(0, .35, g)[:, None]; colour = np.concatenate((C, b), 1).reshape(-1, 3)
    # the head's own skin steps back from it
    inside = side & (mine | (R < 1.35)); under = quad(X) @ c; j = np.clip(np.searchsorted(rho, np.minimum(R, 1)), 0, RINGS-1); i = np.round((np.arctan2(D[:, 1], D[:, 0]) % (2*np.pi))/(2*np.pi)*TURNS).astype(int) % TURNS; new = np.where(R < 1, np.maximum(under, deep[i, j]+.3), under); moved = np.where(inside, new-depth, 0)*np.where(mine, 1, 1-smooth(1., 1.35, R)); o, r_ = view.line(X[inside]); skin = skin.copy(); skin[inside] += (r_/(r_ @ view.turn[1])[:, None])*moved[inside, None]; return p, colour, skin, sure


def leaf_corners():
    n = RINGS+14; i = np.arange(TURNS*n).reshape(TURNS, n); a, b = i[:, :-1], i[:, 1:]; c, d = np.roll(a, -1, 0), np.roll(b, -1, 0); return np.concatenate((np.stack((a, b, d), -1).reshape(-1, 3), np.stack((a, d, c), -1).reshape(-1, 3)))


def facing(p, f, out):
    n = np.zeros_like(p); w = np.cross(p[f[:, 1]]-p[f[:, 0]], p[f[:, 2]]-p[f[:, 0]])
    for k in range(3): np.add.at(n, f[:, k], w)
    n = n[cKDTree(p).query(p, 1)[1]]; return unit(n)


def made(pictures, views, skin, normals, corners, ears, tell=lambda *_: None):
    """Both ears as things of their own, and the skin with room for them. The one a picture shows best is worn on both sides."""
    turn = lambda v: abs(abs(np.degrees(np.arctan2(v.eye[0], -v.eye[1])))-90); some = [k for k in views if turn(views[k]) < 14 and abs(views[k].eye[2]) < .3]
    if not some or not ears.any(): return None
    mid = skin[ears, 0].mean(); got = {k: ear(pictures[k], views[k], skin, ears & ((skin[:, 0]-mid)*views[k].eye[0] > 0)) for k in some}; best = max(some, key=lambda k: got[k][3]); tell("ears", {k[:12]: round(got[k][3], 2) for k in some}, best[:12]); p, c, new, sure = got[best]; s = np.sign(views[best].eye[0]); f = leaf_corners()
    if sure < .9: return None                                             # against skin of its own shade an ear shows no edge to go by, and the head's own ear wears the picture better
    a, b = skin[ears & ((skin[:, 0]-mid)*s > 0)], skin[ears & ((skin[:, 0]-mid)*s < 0)]; box = lambda q: .5*(np.quantile(q, .02, 0)+np.quantile(q, .98, 0)); flip = np.array([-1, 1, 1.]); shift = box(b)-box(a)*flip; other = p*flip+shift; moved = new-skin; q = skin*flip+shift*[1, 1, 1]
    far, j = cKDTree(q).query(skin, 4); w = 1/(far+.05); add = ((moved*flip)[j]*w[..., None]).sum(1)/w.sum(1)[:, None]; new = new+add*(((skin[:, 0]-mid)*s < 0)*smooth(1.2, .5, far[:, 0]))[:, None]
    out = []
    for places, g in ((p, f if s*1 else f), (other, f[:, ::-1])):
        n = facing(places, g, None)
        if (n[:, 0]*np.sign(places[:, 0].mean()-mid))[:TURNS*2].mean() < 0: g, n = g[:, ::-1], -n
        out.append((places, n, g, c))
    ahead = [k for k in views if abs(np.degrees(np.arctan2(views[k].eye[0], -views[k].eye[1]))) < 12 and abs(views[k].eye[2]) < .3]
    if ahead:                                                             # from the side nobody sees how far it stands off, from before it is the outline
        k = ahead[0]; line = knobs.outline(pictures[k], views[k], 1.1)
        for i, (v, *rest) in enumerate(out):
            s = np.sign(v[:, 0].mean()-mid); far = s*(v[:, 0]-mid); low = far.min(); d = sample(line, views[k](v)); over = np.clip(np.quantile(d, .97), 0, .6*np.ptp(far)); tell("ear stands off", round(float(np.ptp(far)), 2), "too far by", round(float(over), 2))
            v = v.copy(); v[:, 0] = mid+s*(low+(far-low)*(1-over/np.ptp(far))); n = facing(v, rest[1], None); n = n*np.sign((n*rest[0]).sum(1).mean()); out[i] = (v, n, *rest[1:])
    # an ear laid flat has facets both ways up, so which way the skin faces there is told by the places themselves
    i = np.flatnonzero(np.linalg.norm(new-skin, axis=1) > 1e-3); q = new[cKDTree(new).query(new[i], 40)[1]]; q = q-q.mean(1, keepdims=True); n = np.linalg.eigh(np.einsum("ijk,ijl->ikl", q, q))[1][:, :, 0]; n *= np.where(n[:, :1]*(new[i, :1]-mid) < 0, -1, 1); normals = normals.copy(); normals[i] = n
    return out, new, normals


def painted_out(pictures, views, leaves, fill, through, room=.3):
    """Pictures without the ears they show, and without what glasses have behind them, so that none is painted a second time on what lies there."""
    from PIL import Image, ImageDraw
    mid = np.mean([l[0][:, 0].mean() for l in leaves]) if leaves else 0
    def clean(k):
        q, v = pictures[k], views[k]; s = float(np.exp(v.v[3])); all_ = np.zeros((q.tall, q.wide), bool)
        for p, n, f, _ in leaves:
            if (p[:, 0].mean()-mid)*v.eye[0] <= 0 and abs(v.eye[0]) > .3 or v.eye[1] > .2 or q.empty: continue      # the head is before it, or it is seen from behind, and such a picture paints nothing beside an ear
            hole = Image.new("L", (q.wide, q.tall)); draw = ImageDraw.Draw(hole); u = q.on(v(p))
            for t in f[::2]: draw.polygon([tuple(u[i]) for i in t], fill=255)
            hole = np.asarray(hole) > 0
            all_ |= hole
        ear = all_
        if all_.any(): all_ = ear = beyond(~all_) < room*s
        if getattr(q, "hook", None) is not None: all_ = all_ | (beyond(~q.hook) < room*s if q.hook.any() else q.hook); q.hook = None
        if not all_.any(): return
        parts = label(all_, np.ones((3, 3)))[0]; hair = np.isin(parts, np.setdiff1d(parts[ear], 0)); rest = all_ & ~hair; known = ~all_ & (q.mask > .5); inner = ~all_ & (beyond(q.mask > .5) > room*s); rgb = q.rgb.astype(float)      # round an ear is hair, and that runs on as it does beside it, but for the light along the outline
        if rest.any(): rgb = fill(rgb, rest, known)
        q.rgb = through(rgb, hair, inner, s).astype("f4")
    together(clean, [k for k in pictures if k in views])
