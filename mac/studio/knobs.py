"""Buns, puffs and other round masses of hair that stand clear of a head.

Outlines alone hold everything between a head and a bun: from each side something else lies behind the gap. So the head is
taken as one round thing and each bun as another, all of them laid to every close picture at once, and what neither of them explains was never there."""
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter, map_coordinates
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

smooth = lambda a, b, x: (lambda t: t*t*(3-2*t))(np.clip((x-a)/(b-a), 0, 1))
SOFT, HEAD, KNOB = .8, 7, 5
CURLS = 2.2                                      # what is thinner than twice this, in centimetres, is loose hair and no part of the shape


def outline(q, view, r):
    """How far beyond its outline each dot of a picture is, in centimetres, once nothing thinner than twice `r` belongs to it."""
    s = np.exp(view.v[3]); n = int(r*s)+2; own = np.pad(q.mask > .5, n, mode="edge"); own = distance_transform_edt(~(distance_transform_edt(own) > r*s)) <= r*s; own = own[n:-n, n:-n]; return gaussian_filter((distance_transform_edt(~own)-distance_transform_edt(own)).astype("f4"), .25*s)/s


def turned(shape):
    """What makes a ball of an egg: its middle 3, the logs of its radii 3, and how it is turned 3."""
    return np.diag(np.exp(-shape[3:6])) @ Rotation.from_rotvec(shape[6:9]).as_matrix().T


def passed(shape, o, d):
    """How far lines pass outside an egg, in centimetres."""
    A = turned(shape); p, w = (o-shape[:3]) @ A.T, d @ A.T; c = p-w*((p*w).sum(1)/(w*w).sum(1))[:, None]; r = np.linalg.norm(c, axis=1)+1e-9; return (r-1)/np.linalg.norm((c/r[:, None]) @ A, axis=1)


def outside(shape, p):
    """How far places lie outside an egg, in centimetres."""
    A = turned(shape); c = (p-shape[:3]) @ A.T; r = np.linalg.norm(c, axis=1)+1e-9; return (r-1)/np.linalg.norm((c/r[:, None]) @ A, axis=1)


def shapes(x):
    """The head and the knobs that some numbers stand for. A knob is an egg that points away from the head."""
    out = [np.r_[x[:7], 0, 0]]
    for b in x[HEAD:].reshape(-1, KNOB): way = b[:3]-x[:3]; way = way/max(np.linalg.norm(way), 1e-6); axis = np.cross([0, 0, 1.], way); axis *= np.arccos(np.clip(way[2], -1, 1))/max(np.linalg.norm(axis), 1e-9); out.append(np.r_[b[:3], b[3], b[3], b[3]+b[4], axis])
    return out


def found(pictures, views, face, inside, tell=lambda *a: None, most=3):
    """The head and what stands on it, as eggs, or None where nothing does. `inside` are places the outlines hold."""
    keys = [k for k in pictures if pictures[k].close]; low = face[:, 2].max()-5; O, W, A, own = [], [], [], []
    if len(keys) < 6: return None
    for i, k in enumerate(keys):
        q, v = pictures[k], views[k]; s = np.exp(v.v[3]); away = outline(q, v, CURLS); y, x = np.mgrid[.2*s:q.tall:.4*s, .2*s:q.wide:.4*s]; u = np.stack((x.ravel(), y.ravel()), 1); a = map_coordinates(away, [u[:, 1]-.5, u[:, 0]-.5], order=1, mode="nearest")
        o, d = v.line(q.off(u)); o = np.broadcast_to(o, d.shape); z = (o+d*((v.mid-o)*d).sum(1)[:, None])[:, 2]; ok = (z > low) & (np.abs(a) < 3.5); O.append(o[ok]); W.append(d[ok]); A.append(a[ok]); own.append(np.full(ok.sum(), i))
    O, W, A = map(np.concatenate, (O, W, A)); want = np.tanh(A/SOFT); mid = face.mean(0); wide = np.ptp(face[:, 0])
    lo, hi = np.r_[mid[0]-3, mid[1]+3, mid[2]-7, np.log(np.array([.48, .55, .55])*wide), -.6], np.r_[mid[0]+3, mid[1]+18, mid[2]+13, np.log(np.array([1.02, 1.1, 1.1])*wide), .6]; x = np.r_[mid+[0, 9, 4], np.log(np.array([.68, .78, .75])*wide), 0]
    span = lambda x: np.min([passed(s, O, W) for s in shapes(x)], 0)
    def fit(x, alone=False):
        n = (len(x)-HEAD)//KNOB; a = np.r_[lo, [*(mid+[-25, -8, 0]), np.log(.18*wide), -.2]*n]; b = np.r_[hi, [*(mid+[25, 35, 32]), np.log(.53*wide), .2]*n]
        r = least_squares(lambda x: weigh(np.tanh(span(x)/SOFT)-want, alone or tight(x)), np.clip(x, a+1e-3, b-1e-3), bounds=(a, b), loss="soft_l1", f_scale=.3, x_scale=np.r_[1, 1, 1, .1, .1, .1, .1, [1, 1, 1, .1, .2]*n], diff_step=1e-4, max_nfev=40); return r.x, r.cost
    weigh = lambda e, alone: np.where(e < 0, 4*e, .5*e) if alone is True else np.where(alone & (e < 0), 4*e, e)      # a head by itself stays inside every outline, and what stands on it may stick out
    tight = lambda x: passed(shapes(x)[0], O, W) < span(x)+1e-6      # and it is no wider for what stands on it
    x = fit(x, True)[0]; cost = first = .5*(2*.3**2*(np.sqrt(1+((np.tanh(span(x)/SOFT)-want)/.3)**2)-1)).sum(); tell("the head", x[:3].round(1), np.exp(x[3:6]).round(1)); p = inside[inside[:, 2] > low]
    for _ in range(most):                                              # one more, where most is left that the others do not explain
        far = np.min([outside(s, p) for s in shapes(x)], 0); left = p[far > .6]
        if len(left) < 100: break
        thick = cKDTree(left).query_ball_point(left[::7], .2*wide, return_length=True); y, c = fit(np.r_[x, left[::7][np.argmax(thick)], np.log(.33*wide), 0]); tell("a knob", y[-KNOB:-2].round(1), "wide", round(float(2*np.exp(y[-2])), 1), "off", round(float(c/cost), 2))
        r = np.exp(y[-2]); ball = y[-KNOB:-2]; hangs = ball[2]-r < low+1 or float(outside(shapes(y)[0], ball[None])[0]) > r+.5      # a ponytail or a braid goes on below, and is held by what a cut would take
        if c > .85*cost or hangs: break
        x, cost = y, c
    if len(x) == HEAD: return None
    off = np.abs(span(x)[np.abs(A) < .3]).mean(); tell("knobs", (len(x)-HEAD)//KNOB, "off", round(float(off), 2), "cost", round(float(cost/first), 2)); return shapes(x)


def freed(field, some, face, pictures, views, slack=.15):
    """Take away what lies between a head and what stands on it, and leave each knob whole."""
    head, *knobs = some; close = [k for k in pictures if pictures[k].close]; lines = {k: outline(pictures[k], views[k], CURLS) for k in close}; brow = face[:, 2].max()
    def past(k, p): q = pictures[k]; u = q.on(views[k](p)); ok = ((u > 2) & (u < [q.wide-3, q.tall-3])).all(1); return np.where(ok, map_coordinates(lines[k], [u[:, 1]-.5, u[:, 0]-.5], order=1, mode='nearest'), -9)
    for grid, F in (field.body, *([field.top] if field.top else [])):
        i = np.flatnonzero((np.abs(F.ravel()) < 9) & (grid.at[:, 2] > face[:, 2].mean())); p = grid.at[i]
        if not len(i): continue
        h, k = outside(head, p)-slack, np.min([outside(b, p) for b in knobs], 0); r = .6; t = np.clip(.5+.5*(h-k)/r, 0, 1); both = h+(k-h)*t-r*t*(1-t)*.5      # hair runs into a knob, it does not end at one
        other = grid.sample(F, p*[-1, 1, 1]+[2*head[0], 0, 0])-.3; both = np.maximum(both, np.where(k > .3, other, both))      # below a knob loose ends hang before the head, and its other half says how wide it is there
        near = 1-smooth(5, 9, k); much = smooth(4, 7, cKDTree(face).query(p)[0])*smooth(face[:, 2].mean(), face[:, 2].mean()+4, p[:, 2]); f = F.ravel()[i]; bare = np.sort(np.stack([past(k, p) for k in close]), 0)[-2]-.15; bare = np.where(bare > -.5, np.minimum(bare, 3), -9); bare = f+smooth(brow-2, brow+1, p[:, 2])*np.maximum(bare-f, 0); new = np.maximum(f, both); new = np.where(k < 1, np.minimum(new, np.maximum(k, -3)+.2), new); add = np.zeros(F.size, "f4"); new = f+near*(new-f); add[i] = much*(np.maximum(new, np.where(k < 1, new, bare))-f); F += gaussian_filter(add.reshape(F.shape), .25/grid.h)
