"""Hair, brows, lashes, fur and grass: many fine strands grown from a sculpted surface.

A few hundred guides leave the surface the way they are combed, slide over what they meet and fall
under their own weight. Every strand follows the guides nearest its root, so locks form by themselves."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

from .sculpt import Figure


def norm(a): return a/np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-9)


def slope(clay, part, p, e=.06):
    """Which way is out of a part, and how far out each point is."""
    T = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], "f4"); q = (p[:, None]+T*e).reshape(-1, 3)
    d = clay.distance(part, q, 2.).reshape(-1, 4); return norm((d[..., None]*T).sum(1)), d.mean(1)


BARE = "There is no place here for it to grow. Hair, brows, lashes and beards belong on a person, a part with from: body. Cover anything else with fur"


def scatter(mesh, count, rng, pick=None):
    """Points spread evenly over a mesh (vertices, normals, looks, corners), only where pick says so."""
    p, n, _, i = mesh; t = i.reshape(-1, 3)
    if pick is not None: t = t[pick(p[t].mean(1))]
    if not len(t): raise ValueError(BARE)
    a, b, c = p[t[:, 0]], p[t[:, 1]], p[t[:, 2]]; area = np.linalg.norm(np.cross(b-a, c-a), axis=1); area = np.cumsum(area)
    k = np.searchsorted(area, rng.random(count)*area[-1]); k = np.minimum(k, len(t)-1); u, v = rng.random((2, count, 1)); over = (u+v > 1)[:, 0]; u[over], v[over] = 1-u[over], 1-v[over]
    t = t[k]; return p[t[:, 0]]+u*(p[t[:, 1]]-p[t[:, 0]])+v*(p[t[:, 2]]-p[t[:, 0]]), norm(n[t[:, 0]])


def fall(clay, over, roots, out, way, length, *, lift=.35, stiff=.72, weight=.30, steps=44, comb=None):
    """Grow guides. `way` is how each leaves the surface, `lift` how high it lies and `weight` how soon it hangs."""
    n = len(roots); step = np.asarray(length)/(steps-1)*np.ones(n); p = roots+out*.02; d = norm(way*.8+out*.55); path = [p]
    lift = np.broadcast_to(lift, n)
    for k in range(1, steps):
        u = k/(steps-1); pull = np.array([0, 0, -1.])*weight*(.25+1.6*u); turn = 0 if comb is None else comb(p, u)
        d = norm(stiff*d+pull+turn); q = p+d*step[:, None]
        for part in over:
            for _ in range(2):
                m, far = slope(clay, part, q); need = lift*min(1, 6*u)-far; push = need > 0; q[push] += m[push]*need[push, None]
        d = norm(q-p); p = p+d*step[:, None]; path.append(p)
    return np.stack(path, 1)


def follow(guides, roots, rng, *, near=4, clump=.55, frizz=.12, wave=0., curl=11., stray=.03, middle=(0, 0), points=26):
    """Strands from guides. Each blends the guides around its root and closes up on the nearest one towards its tip.
    Waves run together from lock to lock, in and out from the `middle` of the head."""
    n, K = len(roots), guides.shape[1]; tree = cKDTree(guides[:, 0]); e, j = tree.query(roots, near, workers=-1); w = 1/(e+.12)**2; w /= w.sum(1, keepdims=True)
    pick = np.linspace(0, K-1, points); lo = np.minimum(pick.astype(int), K-2); f = (pick-lo)[None, :, None]; guides = guides[:, lo]*(1-f)+guides[:, lo+1]*f; K = points
    offset = (guides-guides[:, :1]).astype("f4"); shape = np.einsum("nk,nkpc->npc", w.astype("f4"), offset[j]); u = np.linspace(0, 1, K)[None, :, None]
    side = roots-guides[j[:, 0], 0]; path = roots[:, None]+shape; lock = guides[j[:, 0]]+side[:, None]*(1-.86*u**.8); pull = clump*(u**1.1)*rng.uniform(.5, 1.15, (n, 1, 1)); path = path*(1-pull)+lock*pull
    d = norm(np.gradient(path, axis=1)); r = path-np.array([*middle, 0]); r[..., 2] = 0; r = norm(r); a = norm(r-d*(d*r).sum(-1, keepdims=True)+1e-4); b = np.cross(d, a); long = np.linalg.norm(np.diff(path, axis=1), axis=2).sum(1)[:, None, None]
    if wave:                                                            # neighbouring locks wave almost together
        g = guides[j[:, 0], 0]; around = np.arctan2(g[:, 0]-middle[0], g[:, 1]-middle[1]); phase = (1.4*np.sin(3*around)+.9*np.sin(7*around+1)+.12*g[:, 2])[:, None, None]+rng.normal(0, .28, (n, 1, 1))
        t = 6.283*u*long/curl+phase; grow = wave*np.clip(u*2.2-.5, 0, 1); path = path+(a*np.cos(t)+b*np.sin(t)*.75)*grow*rng.uniform(.8, 1.15, (n, 1, 1))
    noise = gaussian_filter1d(rng.normal(size=(n, K, 2)), 2., axis=1)*2.; noise -= noise[:, :1]; path = path+(a*noise[..., :1]+b*noise[..., 1:])*frizz*u
    free = rng.random(n) < stray; m = (free.sum(), 1, 1); path[free] += (a[free]*np.abs(rng.normal(0, 1, m))+b[free]*rng.normal(0, 1, m))*u*.7
    return path


def cut(path, share):
    """Shorten each strand to a share of itself."""
    n, K = path.shape[:2]; t = np.linspace(0, 1, K)[None]*np.asarray(share)[:, None]*(K-1); i = np.minimum(t.astype(int), K-2); f = (t-i)[..., None]; r = np.arange(n)[:, None]
    return path[r, i]*(1-f)+path[r, i+1]*f


def ribbons(path, width, color, *, taper=(.75, 1, .9, .2), scale=.01):
    """Strands as ribbons. Rays meet them flat and the camera sees them turned to face it."""
    path = np.asarray(path, "f4"); n, K = path.shape[:2]; u = np.linspace(0, 1, K); T = norm(np.gradient(path, axis=1)).astype("f4")
    pick = np.where(np.abs(T[..., 2:]) < .95, np.array([0, 0, 1.], "f4"), np.array([0, 1., 0], "f4")); side = norm(np.cross(T, pick)).astype("f4")
    h = (np.broadcast_to(width, n)[:, None]*np.interp(u, np.linspace(0, 1, len(taper)), taper)[None]*.5).astype("f4"); s = np.zeros((n, K, 2, 6), "f4")
    color = np.asarray(color, "f4"); s[..., :3] = color[:, None, None] if color.ndim == 2 else color[:, :, None]; s[..., 3] = u[None, :, None]; s[..., 4] = np.stack((h, -h), -1)*scale; s[..., 5] = -11
    p = np.stack((path+side*h[..., None], path-side*h[..., None]), 2)*scale; i = (np.arange(n*K).reshape(n, K)*2).astype("u4"); a, b = i[:, :-1].ravel(), i[:, 1:].ravel()
    out = Figure(p.reshape(-1, 3), np.repeat(T.reshape(-1, 3), 2, 0), s.reshape(-1, 6), np.stack((a, a+1, b, b, a+1, b+1), 1).ravel()); out.alive = 11; return out


def shades(color, n, rng, spread=.16, light=.06):
    """Neighbours differ a little, and a few strands catch the light."""
    c = np.asarray(color, float)*np.exp(rng.normal(0, spread, (n, 1))+rng.normal(0, .04, (n, 3))); c[rng.random(n) < light] *= 1.7; return np.clip(c, 0, .9)


def fur(clay, mesh, part, color=None, *, length=2., lie=(0, 1, -.35), count=None, width=.02, spread=.35, curl=0., bare=None, seed=11):
    """Short hair over a whole part. It lies along a direction, takes the colours painted under it and thins to nothing beside whatever `bare` says is near."""
    rng = np.random.default_rng(seed); p, _, s, i = mesh; t = i.reshape(-1, 3); area = np.linalg.norm(np.cross(p[t[:, 1]]-p[t[:, 0]], p[t[:, 2]]-p[t[:, 0]]), axis=1).sum()/2
    count = max(1, int(min(count or 240000, 240000, 90*area))); r, n = scatter(mesh, count, rng); K = 7; u = np.linspace(0, 1, K)[None, :, None]; lie = np.asarray(lie, float); way = norm(lie-(n @ lie)[:, None]*n+rng.normal(0, spread*.5, (count, 3)))
    clump = r[rng.integers(0, count, max(1, count//14))]; near = clump[cKDTree(clump).query(r, workers=-1)[1]]-r; long = length*rng.uniform(.65, 1.1, (count, 1, 1))
    if bare: long *= np.clip(bare(r)/(1.05*length), .1, 1)[:, None, None]
    path = r[:, None]+long*(way[:, None]*(.80*u+.12*u*u)+n[:, None]*(.52*u-.34*u*u))+near[:, None]*.45*u**1.5
    if curl: a = np.cross(way, n); turn = 6.283*u*curl+rng.uniform(0, 6.283, (count, 1, 1)); path = path+(a[:, None]*np.sin(turn)+n[:, None]*np.cos(turn))*u*length*.12
    path[..., 2] = np.maximum(path[..., 2], p[:, 2].min())
    ink = s[cKDTree(p).query(r, workers=-1)[1], :3] if color is None else np.asarray(color); ink = np.clip(ink*np.exp(rng.normal(0, .14, (count, 1))), 0, .95); return ribbons(path, width*rng.uniform(.8, 1.2, count), ink[:, None]*(.62+.5*u), taper=(1, .9, .6, .12))
