"""The chest. Outlines from a handful of sides leave a shelf across it, as wide as she is. What they do tell, how far it stands out and how far to each side, tells where two round breasts lie."""
import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d, map_coordinates
from scipy.optimize import least_squares

STEP = .25


def smooth(a, b, x): t = np.clip((x-a)/(b-a), 0, 1); return t*t*(3-2*t)


def front(field, mid, x, z, y):
    """How far forward the figure is at every place across and up, from the finest grid that has it."""
    X, Y, Z = np.meshgrid(x+mid, y, z, indexing="ij"); p = np.stack((X, Y, Z), -1).reshape(-1, 3); v = field.held(p).reshape(X.shape); on = v < 0; i = on.argmax(1); j = np.maximum(i-1, 0); a, b = (np.take_along_axis(v, k[:, None], 1)[:, 0] for k in (j, i)); return np.where(on.any(1) & (i > 0), y[j]+(y[1]-y[0])*a/np.maximum(a-b, 1e-6), np.nan)


def reach(f, x, a):
    """How far out it comes, seen from this side."""
    c, s = np.cos(np.radians(a)), np.sin(np.radians(a)); return np.minimum((f*c+x[:, None]*s).min(0), (f*c-x[:, None]*s).min(0))/2+np.maximum((f*c+x[:, None]*s).min(0), (f*c-x[:, None]*s).min(0))/2


def lobes(k, x, z):
    """How far two breasts stand out from the ribs: full below, running out slowly above."""
    out, to, at, wide, up, low = k; v = z[None]-at; u = (np.abs(x)[:, None]-to-.05*(at-z)[None])/(wide*(1+1.3*smooth(1, 11, v))); r = np.sqrt(u*u+np.where(v > 0, v/up, v/low)**2); full = np.maximum(0, 1-r*r); above = np.exp(-2.3*r*r); t = smooth(-.6, .5, v/low); return out*((1-t)*full**.75+t*(.45*full+.55*above))


def shaped(field, limbs, tell):
    """Two breasts where there was a shelf, as far out as every outline says. A chest with no shelf stays as it is."""
    arms = [l.joints for l in limbs if "arm" in l.name]; legs = [l.joints for l in limbs if "leg" in l.name]
    if len(arms) < 2 or not legs: return
    mid = np.mean([a[0][0] for a in arms]); top = np.mean([a[0][2] for a in arms]); hip = np.mean([l[0][2] for l in legs]); long = top-hip; x = np.arange(-15, 15.01, STEP); body = np.abs(x) < 11; z = np.arange(hip+.3*long, top+2, STEP); deep = np.mean([a[0][1] for a in arms]); f = front(field, mid, x, z, np.arange(deep-26, deep+12, .2))
    if np.isfinite(f[body]).mean() < .9: return
    f = np.where(np.isfinite(f), f, np.nanmax(f)); side, slant = reach(f[body], x[body], 0), reach(f[body], x[body], 40)
    k = np.argmin(np.where((z > hip+.45*long) & (z < top-.2*long), side+slant, 99)); high = top-1.
    a = (np.interp(q, z, s) for q in (z[k]-6, high) for s in (side, slant)); a0, s0, a1, s1 = a; c, s = np.cos(np.radians(40)), np.sin(np.radians(40)); round_ = lambda a, w: np.clip((a*c-w)*2*c/s**2, 7, 40); r0, r1 = round_(a0, s0), round_(a1, s1); t = np.clip((z-(z[k]-6))/(high-z[k]+6), 0, 1); base = (a0+(a1-a0)*t)[None]+(x*x)[:, None]/2/(r0+(r1-r0)*t)[None]
    out = [float((l+(h-l)*t-v)[k]) for l, h, v in ((a0, a1, side), (s0, s1, slant))]; tell("chest", np.round(out, 1).tolist(), round(float(z[k]), 1))
    if out[0] < 1 or out[1] < 1.5: return
    m = (z > z[k]-6) & (z < high); whole = lambda q: base-lobes(q, x, z)
    def off(q): g = whole(q); return np.concatenate(((reach(g[body], x[body], 0)-side)[m], (reach(g[body], x[body], 40)-slant)[m], .1*(np.array(q)-[3, 7, z[k], 5.8, 9, 4.5])))
    got = least_squares(off, [3, 7, z[k], 5.8, 9, 4.5], bounds=([1, 5, z[k]-2, 5.6, 5, 3.2], [9, 7.6, z[k]+4, 6.2, 14, 6])); g = gaussian_filter(whole(got.x), .9/STEP); wrong = np.abs(off(got.x)[:-6]).mean(); tell("breasts", got.x.round(1).tolist(), round(float(wrong), 2))
    if wrong > 1: return
    gx, gz = np.gradient(g, STEP); long_ = np.sqrt(1+gx**2+gz**2); q = got.x; high_ = gaussian_filter(lobes(q, x, z), .8/STEP)*1.15
    field.bust = lambda p: map_coordinates(high_, [(p[:, 0]-mid-x[0])/STEP, (p[:, 2]-z[0])/STEP], order=1, mode="constant")*(1-smooth(-4, 2, p[:, 1]-deep+6))
    for grid, F in [G for G in (field.body, field.top, field.near) if G is not None]:
        p = grid.at; i = np.flatnonzero((np.abs(p[:, 0]-mid) < 14.5) & (p[:, 2] > z[0]) & (p[:, 2] < high+2) & (p[:, 1] < deep)); p = p[i]; at = [(p[:, 0]-mid-x[0])/STEP, (p[:, 2]-z[0])/STEP]; own, steep_ = (map_coordinates(v, at, order=1, mode="nearest") for v in (g, long_)); d = np.clip((own-p[:, 1])/steep_, -3, 4)
        w = smooth(q[2]-q[5]-3.5, q[2]-q[5]-.5, p[:, 2])*(1-smooth(high-4, high+1, p[:, 2])); far = np.abs(p[:, 0]-mid)+2*smooth(q[2]+3, q[2]+7, p[:, 2]); more = d-np.clip(F.ravel()[i], -3, 4); F.ravel()[i] += (w*more*np.where(more < 0, 1-smooth(7.5, 10.5, far), 1-smooth(12, 14.5, np.abs(p[:, 0]-mid)))).astype(F.dtype)      # how wide it is the outlines know
