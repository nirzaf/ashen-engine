"""What hangs round the legs of a figure, a coat or a skirt, as cloth.

The piece itself says what it is: knots are spread over it along its own surface, so a slit stays a slit, and each is tied to the
ones beside it. Its top edge is held by the hips. Legs push it and never carry it. One run of the cloth serves every moment of a
scene, and each knot moves the points round it as a bone does."""
from __future__ import annotations

import json
from tempfile import SpooledTemporaryFile

import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d, map_coordinates
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .bones import told
from .cloth import Cloth, between
from .crew import hands, once
from .once import whole

KNOTS, RATE, BEFORE = 200, 60, 150               # knots of a coat at most, looks a second, and how many of them it gets to settle before a scene
ROUND, DOWN = 84, 30                              # knots round a gown and from its top edge to its hem
WINDOW = 2*RATE                                   # nearby frames, and how often to keep the solver
HEAVY, LIGHT = 2.5, .3                           # kilograms a square metre, a coat that is lined and the cloth of a gown
SOFT, FIRM, CALM = .05, 1e-4, 5.                 # how gently it is drawn to the way it hung in the pictures, how firmly right where it is held, and how soon a swing dies down
FREE, LOOSE = .4, .6                            # the same for a gown, which swings as far as it likes
WARP, BIAS, BEND = 4e-7, 5e-5, 2e-4               # how far a gown gives along its threads, askew and in a fold. Threads hardly stretch. A fold is no pleat: it opens, wanders and comes back elsewhere
DARK, SKY = 2.2, .35                              # how much darker it is down in a fold, and lighter where it looks up
OVER = .14                                        # how far below its edge, as a share of her height, the hips still hold a gown out
TUCKED = .12                                      # how far down a gown the skin under it goes with it


def smooth(a, b, x): t = np.clip((x-a)/(b-a), 0, 1); return t*t*(3-2*t)


def tube(q, tri, edge, outer, axis, height):
    """One connected piece with two rims winding once round the legs. A slit takes the hem up the side."""
    if connected_components(csr_matrix((np.ones(len(edge)), edge.T), (len(q),)*2), False)[0] != 1: return False
    t = tri[outer[tri].all(1)]
    a, b = t.ravel(), np.roll(t, -1, 1).ravel()
    _, first, count = np.unique(np.minimum(a, b)*len(q)+np.maximum(a, b), return_index=True, return_counts=True)
    i = first[count == 1]; a, b = a[i], b[i]
    part = connected_components(csr_matrix((np.ones(len(a)), (a, b)), (len(q),)*2), False)[1][a]
    turn = np.arctan2(q[:, 0]-axis[0], axis[1]-q[:, 1])/(2*np.pi)
    arc = turn[b]-turn[a]; turns = np.bincount(part, arc-np.round(arc))
    # Cutting the outside from a solid also leaves little edges where its normals turn in.
    rims = np.flatnonzero(abs(turns) > .5)
    if len(rims) != 2 or not np.allclose(np.sort(turns[rims]), [-1, 1], atol=.02): return False
    if outer.all():
        if not np.isin(part, rims).all() or (count > 2).any(): return False
        # A short slit can double back within the height of a wavy hem.
        if (np.abs(q[a, 2]-q[b, 2]) > np.linalg.norm(q[a, :2]-q[b, :2], axis=1)).any(): return False
    ends = [q[np.r_[a[part == r], b[part == r]], 2] for r in rims]
    return max(np.ptp(z) for z in ends) < .025*height and abs(ends[0].mean()-ends[1].mean()) > .12*height


def folds(x, axis, way, band, legs, height):
    """The flare and room over the legs give the cloth to spare. Count what is folded in the shape already."""
    rows = x.reshape(DOWN, ROUND, 3); radius = np.linalg.norm(rows[:, :, :2]-axis, axis=2)
    flare = np.median(radius[-1])-np.median(radius[0])
    if flare <= .01*height: return x.copy()
    room = np.median(np.minimum.reduce([l.near(rows[-1])[0] for l, _ in legs]))
    extra = .48*smooth(.01, .05, flare/height)*smooth(.01, .05, room/height)
    if not extra: return x.copy()
    length = lambda p: np.linalg.norm(p-np.roll(p, 1, axis=1), axis=2).sum(1)
    plain = gaussian_filter1d(radius, 2, axis=1, mode="wrap")
    along = way.reshape(DOWN, ROUND, 2)
    wanted = length(along*plain[:, :, None])*(1+extra*smooth(.08, .85, np.linspace(0, 1, DOWN))**1.5)
    # Light places the crests. A broad change of colour cannot hold the folds, so space them evenly there.
    crest = np.clip(band.reshape(DOWN, ROUND), -1.5, 1.5)
    crest -= crest.mean(1, keepdims=True)
    crest /= np.maximum(1, np.max(abs(crest), axis=1, keepdims=True))
    low, high = np.zeros(DOWN), .24*np.median(radius, axis=1)
    full = along*(radius+high[:, None]*crest)[:, :, None]
    crest[length(full) < wanted] = np.sin(2*np.pi*np.arange(ROUND)/6)
    move = np.zeros_like(rows); move[:, :, :2] = along*crest[:, :, None]
    for _ in range(16):
        mid = (low+high)/2; short = length(rows+mid[:, None, None]*move) < wanted
        low[short] = mid[short]; high[~short] = mid[~short]
    low[length(rows) >= wanted] = 0
    return (rows+low[:, None, None]*move).reshape(x.shape).astype("f4")


def net(s, tone, axis, height, legs):
    """A gown, which goes all the way round, as a net of columns that run down it and rows round it, or nothing for what is open or no tube.

    `s` are its points outside and `tone` how light they are. Between four knots everything lies evenly, so what is drawn on it stays straight.
    It is wider than the way round it. What is left over lies in folds, and opens when she steps out. The pictures show where: light runs down a crest, a fold is
    dark, and what is drawn on the cloth is far finer. A tight skirt shows none and gets none."""
    W, H = 360, 90; soft = lambda a, *how: gaussian_filter(a, how, mode=("nearest", "wrap")); turn = lambda p: np.arctan2(p[:, 0]-axis[0], axis[1]-p[:, 1])/(2*np.pi)*W+W/2
    u = turn(s); i = u.astype(int) % W; high, low = (np.full(W, v) for v in (-np.inf, np.inf)); np.maximum.at(high, i, s[:, 2]); np.minimum.at(low, i, s[:, 2])
    # On a coarse mesh not every column has its own samples.
    seen = np.flatnonzero(high-low > .12*height)
    if not len(seen): return None
    high, low = (np.interp(np.arange(W), seen, v[seen], period=W) for v in (high, low))
    high, low = (gaussian_filter1d(v, 2, mode="wrap") for v in (high, low)); along = lambda v, u: np.interp(u, np.arange(-1, W+1)+.5, np.r_[v[-1], v, v[0]]); down = lambda p, u: (along(high, u)-p[:, 2])/(along(high, u)-along(low, u))*(H-1)
    j = down(s, u).round().astype(int).clip(0, H-1); far = np.linalg.norm(s[:, :2]-axis, axis=1); many, wide, light = (np.zeros((H, W)) for _ in range(3)); [np.add.at(m, (j, i), v) for m, v in ((many, 1), (wide, far), (light, np.log(tone+.02)))]
    width = 1
    while not (amount := soft(many, width, width)).all(): width *= 2
    wide, light = soft(wide, width, width)/amount, soft(light, width, width)/amount; one = .011/(2*np.pi*np.median(wide[-H//10:]))*W      # as wide on the cloth however wide the hem is
    band = soft(light, 16, 1.1*one)-soft(light, 16, 5*one); told = float(band[H//3:].std()); band = band/np.maximum(np.sqrt(soft(band*band, 14, 12*one)), .5*told+1e-6)
    c, d = (v.ravel() for v in np.meshgrid(np.arange(ROUND), np.arange(DOWN))); U, V = (c+.5)/ROUND*W, d/(DOWN-1); look = lambda a: map_coordinates(np.c_[a[:, -1:], a, a[:, :1]], [V*(H-1), U+.5], order=1, mode="nearest"); way = np.stack((np.sin((U-W/2)*2*np.pi/W), -np.cos((U-W/2)*2*np.pi/W)), 1)
    x = np.c_[axis+way*look(wide)[:, None], along(high, U)-V*(along(high, U)-along(low, U))].astype("f4")
    form = folds(x, axis, way, look(band), legs, height)
    knot = lambda c, d: d*ROUND+c % ROUND; pair = lambda a, b: (k := d+b < DOWN, np.c_[knot(c, d), knot(c+a, d+b)][k])[1]; straight, skew, past = np.r_[pair(1, 0), pair(0, 1)], np.r_[pair(1, 1), pair(-1, 1)], np.r_[pair(2, 0), pair(0, 2)]
    k = d < DOWN-1; a, b, e, g = (knot(c+m, d+n)[k] for m, n in ((0, 0), (1, 0), (0, 1), (1, 1))); odd = ((c+d) % 2 == 1)[k]; face = np.r_[np.where(odd[:, None], np.c_[a, e, b], np.c_[a, e, g]), np.where(odd[:, None], np.c_[b, e, g], np.c_[a, g, b])]

    def place(q):
        """The four knots each point lies between, how much of each, and how far below the edge that is held it is."""
        u = turn(q); below = down(q, u)/(H-1); v = np.clip(below, 0, 1)*(DOWN-1); u = u/W*ROUND-.5; c0, d0 = np.floor(u).astype(int), np.minimum(v.astype(int), DOWN-2); u, v = u-c0, v-d0
        return np.stack([knot(c0+m, d0+n) for m, n in ((0, 0), (1, 0), (0, 1), (1, 1))], 1), np.stack(((1-u)*(1-v), u*(1-v), (1-u)*v, u*v), 1), below
    return x, np.r_[straight, skew, past], np.r_[np.full(len(straight), WARP), np.full(len(skew), BIAS), np.full(len(past), BEND)], face, d == 0, place, dict(form=form, heavy=np.float32(LIGHT), calm=np.float32(LOOSE))


def made(p, n, f, mine, weights, legs, start, height, most=KNOTS, tone=None):
    """The knots, ties and legs of what hangs. `mine` are its points, `weights` tells which bones hold a place on the hips, `legs` are the limbs under it with the points of each, `tone` how light each point is."""
    at = np.flatnonzero(mine); q, m = p[at], n[at]; name = np.full(len(p), -1); name[at] = np.arange(len(at)); tri = name[f[mine[f].all(1)]]
    axis = np.mean([l.joints[0][:2] for l, _ in legs], 0); outer = ((q[:, :2]-axis)*m[:, :2]).sum(1) > 0; edge = np.unique(np.sort(np.concatenate((tri[:, :2], tri[:, 1:], tri[:, ::2])), 1), axis=0)
    e = edge[outer[edge].all(1)]; long = np.linalg.norm(q[e[:, 0]]-q[e[:, 1]], axis=1); web = csr_matrix((np.r_[long, long], (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), (len(q),)*2)
    if not len(e): return None
    part = connected_components(web, False)[1]; one = np.flatnonzero(part == np.bincount(part[outer]).argmax()); web = web[one][:, one]; s = q[one]
    if len(s) < 500: return None
    place = gown = None
    if tone is not None and len(one) == outer.sum() and tube(q, tri, edge, outer, axis, height):
        gown = net(s, tone[at][one], axis, height, legs)
    if gown: x, link, give, face, held, place, more = gown; which, share, _ = place(q); mix = np.random.default_rng(0).permutation(len(link))
    else:
        top = s[:, 2] > s[:, 2].max()-.008*height; t = tri[outer[tri].all(1)]; name = np.full(len(q), -1); name[one] = np.arange(len(one)); t = name[t]; t = t[(t >= 0).all(1)]; area = .5*np.linalg.norm(np.cross(s[t[:, 1]]-s[t[:, 0]], s[t[:, 2]]-s[t[:, 0]]), axis=1).sum(); gap = np.sqrt(area/most/.75)
        if not gap: return None
        # first along the edge that is held, then always the place that is furthest from all others
        knots, far = [], np.full(len(s), np.inf)
        for some in (np.flatnonzero(top), np.arange(len(s))):
            while len(knots) < most:
                i = some[np.argmax(np.where(np.isfinite(far[some]), far[some], 1e3))] if knots else some[0]
                if far[i] < (gap if some is not None and len(some) < len(s) else .7*gap): break
                knots.append(i); far = np.minimum(far, dijkstra(web, False, i, limit=np.inf if len(knots) < 2 else float(np.nanmax(np.where(np.isfinite(far), far, 0)))+1e-6))
        if len(knots) < 5: return None
        k = np.array(knots); D = dijkstra(web, False, k, limit=4*gap); near = np.sort(np.where(np.eye(len(k), dtype=bool), 9, D[:, k]), 1)[:, :6]; gap = float(np.median(near[:, :4])); own = D.argmin(0); own[~np.isfinite(D.min(0))] = -1
        corner = own[t]; corner = corner[(corner >= 0).all(1) & (corner[:, 0] != corner[:, 1]) & (corner[:, 1] != corner[:, 2]) & (corner[:, 0] != corner[:, 2])]; face = corner[np.unique(np.sort(corner, 1), axis=0, return_index=True)[1]]
        beside = np.unique(np.sort(np.concatenate((face[:, :2], face[:, 1:], face[:, ::2])), 1), axis=0); hop = csr_matrix((np.ones(2*len(beside)), (beside.ravel("F"), beside[:, ::-1].ravel("F"))), (len(k),)*2); two = ((hop @ hop) > 0).toarray() & ~(hop.toarray() > 0) & ~np.eye(len(k), dtype=bool); a, b = np.nonzero(np.triu(two)); straight = np.linalg.norm(s[k[a]]-s[k[b]], axis=1) > 1.45*gap; a, b = a[straight], b[straight]
        link = np.concatenate((beside, np.c_[a, b])); give = np.r_[np.full(len(beside), 2e-7), np.full(len(a), 6e-6)]; mix = np.random.default_rng(0).permutation(len(link)); x = s[k].astype("f4"); held = s[k][:, 2] > s[:, 2].max()-.012*height
        # each point goes with the four knots nearest along the cloth, and what the fifth would have is taken off them
        j = np.argsort(D, 0, kind="stable")[:5]; d = np.take_along_axis(D, j, 0); d = np.where(np.isfinite(d), d, 9.); w = np.maximum(1-d[:4]/np.maximum(d[4:], 1e-6), 0)**2; back = cKDTree(s).query(q, workers=hands())[1]; which, share = j[:4].T[back], (w/np.maximum(w.sum(0), 1e-9)).T[back]; more = {}
    bodies, bone = [], []
    for l, (spots, begin) in legs:                                       # a leg is as wide and as deep as it is, in two rows of capsules
        for c in range(min(3 if s[:, 2].min() < l.joints[2][2]+.02*height else 2, len(l.joints)-1)):      # what hangs to the floor lies on the feet too
            A, B = l.joints[c], l.joints[c+1]; A = A-.35*(B-A) if c == 2 else A; way = (B-A)/np.linalg.norm(B-A); size = np.linalg.norm(B-A); deep = np.array([0, 1., 0])-way*way[1]; deep /= np.linalg.norm(deep); wide = np.cross(way, deep); u = (spots-A) @ way/size; r = []
            for h in (0., .33, .67, 1.):
                v = spots[(np.abs(u-h) < .06) & (np.linalg.norm(spots-A-(u[:, None]*size)*way, axis=1) < .11*height)]-A
                if len(v) < 20: r.append(None); continue
                (x0, x1), (y0, y1) = (np.percentile(v @ e_, (1, 99)) for e_ in (wide, deep)); r.append((A+way*h*size+wide*(x0+x1)/2+deep*(y0+y1)/2, (x1-x0)/2, (y1-y0)/2))
            for g, h in zip(r[:-1], r[1:]):
                if g is None or h is None: continue
                for side in (-1, 1): ends = [(c_+side*max(b_-a_, 0)*deep+side*max(a_-b_, 0)*wide, min(a_, b_)) for c_, a_, b_ in (g, h)]; bodies.append(np.r_[ends[0][0], ends[0][1], ends[1][0], ends[1][1]]); bone.append(begin+c)
    bodies = np.array(bodies, "f4").reshape(-1, 8)
    for b in bodies:                                                      # where it lies close to a leg in the pictures, it lies on it
        v = b[4:7]-b[:3]; u = np.clip((x-b[:3]) @ v/max(v @ v, 1e-9), 0, 1); room = np.linalg.norm(x-b[:3]-u[:, None]*v, axis=1)-(b[3]+(b[7]-b[3])*u); b[[3, 7]] += np.clip(room.min()-.002, -.03, .006)
    out = dict(knots=x, links=link[mix].astype("u4"), give=give[mix].astype("f4"), faces=face.astype("u4"), held=held, hip=weights(x).astype("f4"), bodies=bodies, bone=np.array(bone, int))
    out.update(more); out["soft"] = (FIRM*((FREE if gown else SOFT)/FIRM)**smooth(0, (.2 if gown else .11)*height, s[:, 2].max()-x[:, 2])).astype("f4")      # it leaves the hips the way the cloth above comes to them, and swings freely further down
    return dict(out, **once(settled, out)), at, which, share, place


def of(skeleton, p, n, f, piece, bind, colour=None):
    """The cloth of a figure and its points tied to it, or nothing where nothing hangs round its legs."""
    legs = [l for l in skeleton.limbs if "leg" in l.name]; mine = piece == 1
    if len(legs) != 2 or mine.sum() < 500: return None
    on = np.flatnonzero(piece == 0); d = np.stack([l.near(p[on])[0] for l in legs]); far = d.argmin(0); under = [(l, (p[on[far == i]], skeleton.start[skeleton.named[l.name]])) for i, l in enumerate(legs)]; tree = cKDTree(p[on])

    def hips(x):
        """What the body under each place moves with, so the edge that is held never leaves it."""
        away, i = tree.query(x, 24, workers=hands()); b = bind[on[i]]; w = b["weight"]/65535/(away[..., None]+.004); out = np.zeros((len(x), skeleton.start[-1])); np.add.at(out, (np.arange(len(x))[:, None, None], b["bone"]), w); return out/out.sum(1, keepdims=True)
    got = made(p, n, f, mine, hips, under, skeleton.start, skeleton.height, tone=None if colour is None else colour.sum(1))
    if got is None: return None
    d, at, which, share, place = got; bind = bind.copy()
    which += skeleton.start[-1]; bind["middle"][at] = p[at]
    if place:
        # Only the skin against the top of the cloth follows it. Fade back to its own bones both down and in.
        top = d["knots"][d["held"], 2]; h = skeleton.height
        b = on[(p[on, 2] <= top.max()) & (p[on, 2] >= top.min()-TUCKED*h)]
        more, much, below = place(p[b])
        away = cKDTree(p[at]).query(p[b], workers=hands())[0]
        take = (1-smooth(.0015, .006, away/h))*(1-smooth(0, TUCKED, below))*(below > 0)
        k = take > 0; b = b[k]; take = take[k, None]
        bones = np.c_[bind["bone"][b], skeleton.start[-1]+more[k]]
        weights = np.c_[bind["weight"][b]/65535*(1-take), much[k]*take]
        # The four places in a binding, eased as in Binding.bind.
        j = np.argsort(-weights, axis=1, kind="stable")[:, :5]; w = np.take_along_axis(weights, j, 1)
        w = w[:, :4]-w[:, 4:]*.999; w /= w.sum(1, keepdims=True)
        held = ((j[:, :4] >= 4)*w).sum(1); k = ((j[:, :4] >= 4) & (w*65535 > .5)).any(1); b = b[k]
        bind["middle"][b] += (p[b]-bind["middle"][b])*held[k, None]
        at, which, share = np.r_[at, b], np.r_[which, np.take_along_axis(bones, j[:, :4], 1)[k]], np.r_[share, w[k]]
    bind["bone"][at] = which; whole = np.round(share*65535).astype(int); whole[np.arange(len(at)), share.argmax(1)] += 65535-whole.sum(1); bind["weight"][at] = whole
    for k in ("loose", "fall", "own"): bind[k][at] = 0
    return d, bind


def cloth(d, x, pull):
    """The knots, and beside each a place that draws it gently."""
    n = len(x); k = d["knots"][d["faces"]]; wide = .5*np.linalg.norm(np.cross(k[:, 1]-k[:, 0], k[:, 2]-k[:, 0]), axis=1).sum()
    c = Cloth(np.concatenate((x, pull)), np.concatenate((d["links"], np.c_[np.arange(n), n+np.arange(n)])), faces=d["faces"], freedom=np.r_[np.where(d["held"], 0, 1), np.zeros(n)], give=np.r_[d["give"], np.broadcast_to(d.get("soft", SOFT), n)], weight=max(float(d.get("heavy", HEAVY))*wide/n, 1e-12), damping=.3, grip=.12, rub=.25 if "form" in d else 0.)
    a, b = d["links"].T; form = d.get("form", d["knots"]); c.rest[:-n] = np.linalg.norm(form[a]-form[b], axis=1); c.rest[-n:] = 0; return c


def unscaled(C):
    """A turn that also stretches, taken apart into both: the turn, and the stretch before it."""
    if np.abs(C.T @ C-np.eye(3)).max() < 1e-9: return C, np.eye(3)
    U, s, V = np.linalg.svd(C); return U @ V, (V.T*s) @ V


def settled(d):
    """Where it has to be drawn to so that, left alone, it hangs as in the pictures, and how it hangs then."""
    x = d.get("form", d["knots"]); pull = x.copy(); c = cloth(d, x, pull)
    for r in range(30 if "form" in d else 14):
        for _ in range(30): c.step(0, 1/RATE, pins=np.concatenate((x, pull)), bodies=d["bodies"], steps=16); c.v *= .8
        off = x-c.p[:len(x)]
        if "form" in d: pull = (pull+1.2*off*np.float32([1, 1, 0])).astype("f4"); continue      # a gown hangs by its own weight, and is only kept as wide as it is
        pull = (pull+.8*off).astype("f4") if r else (pull+np.float32([0, 0, 9.81])*np.broadcast_to(d.get("soft", SOFT), len(x))[:, None]).astype("f4")
    return dict(pull=pull, hang=c.p[:len(x)].copy()) if "form" in d else dict(pull=pull)


def weave(d):
    """The first nets gave a diagonal and a fold the same stiffness. Tell them apart by their ends."""
    n = len(d["knots"]); a, b = d["links"].astype(int).T
    if n == ROUND*DOWN:                              # earlier, irregular gowns had at most 2400 knots
        down = abs(a//ROUND-b//ROUND); across = abs(a%ROUND-b%ROUND)
        across = np.minimum(across, ROUND-across)
        return np.select([down+across == 1, (down == 1) & (across == 1)], [WARP, BIAS], BEND).astype("f4")
    # On an irregular gown every link beyond a triangle edge goes by way of a shared neighbour.
    f = d["faces"]; g = np.roll(f, -1, axis=1)
    edges = np.minimum(f, g)*n+np.maximum(f, g)
    beside = np.isin(np.minimum(a, b)*n+np.maximum(a, b), edges)
    return np.where(beside, WARP, BEND).astype("f4")


def soft(d, scale=1.):
    """Settle kept cloth once, at its new size and with today's folds."""
    old = "form" in d and d["give"].max() <= 1e-4
    if not old and scale == 1: return d
    if scale != 1: d = dict(d, **{q: d[q]*np.float32(scale) for q in ("knots", "form", "bodies") if q in d})
    if old:
        d = dict(d, give=weave(d), soft=(FIRM*(FREE/FIRM)**(np.log(d["soft"]/FIRM)/np.log(d["soft"].max()/FIRM))).astype("f4"))
    return dict(d, **once(settled, d))


class Run:
    """Keep nearby frames in memory. Further back, a fixed size record every two seconds, however long the film."""
    def __init__(self):
        self.frames, self.end, self.cloth = [], -BEFORE//2, None
        self.marks, self.count = SpooledTemporaryFile(2 << 20), 0

    def seek(self, first):
        if self.end-len(self.frames) <= first < self.end: return
        i = min(self.count-1, (first-3)//WINDOW)
        start = 3+i*WINDOW if i >= 0 else -BEFORE//2
        if self.end <= first and start <= self.end: return
        self.frames.clear(); self.end = start
        if i < 0: self.cloth = None; return
        self.marks.seek(i*sum(a.nbytes for a in self.cloth))
        self.cloth = tuple(np.frombuffer(self.marks.read(a.nbytes), a.dtype).reshape(a.shape) for a in self.cloth)

    def keep(self, end, frames, state):
        self.frames.extend(frames); del self.frames[:-WINDOW]
        self.end, self.cloth = end, state
        if end == 3+self.count*WINDOW:
            self.marks.seek(0, 2)
            for a in state: self.marks.write(a)
            self.count += 1


class Drape:
    """It in motion: where every knot is at any time of a scene."""

    def __init__(self, d, skeleton):
        self.d, self.s = d, skeleton; hip = d["hip"]
        if "form" in d:
            hip = spanned(d, hip, skeleton.height); middle = middles(skeleton, hip, d["knots"])
            much, h = behind(skeleton, d["knots"]), skeleton.start[skeleton.order[0]]
            for j, (b, *_) in enumerate(skeleton.hips): part = hip[:, b:b+3]*much[:, j:j+1]; hip[:, b:b+3] -= part; hip[:, h] += part.sum(1)
            u = skeleton.untwisted(d["knots"]); legs = [b for b, *_ in skeleton.hips]; far = hip[:, legs]*u; hip[:, legs] -= far; hip = np.c_[hip, far]
        self.worn = dict(d, **(dict(calm=LOOSE) if "form" in d else {}), hip=hip.astype("f4"), shut=shut(d), tall=skeleton.height, **(dict(middle=middle) if "form" in d else {}))
        x = d["knots"].astype(float); n = len(x); self.beside = 1.; link = d["links"]; self.runs = {}; a, b = np.r_[link[:, 0], link[:, 1]], np.r_[link[:, 1], link[:, 0]]; self.pair = a, b; v = x[b]-x[a]; self.wide = v; self.many = n
        self.normal = self.normals(x); G = np.zeros((n, 3, 3)); np.add.at(G, a, v[:, :, None]*v[:, None]); size = np.trace(G, axis1=1, axis2=2)/2; self.size = size; self.beside = np.maximum(np.bincount(a, minlength=n), 1)
        long = np.linalg.norm(v, axis=1); self.gap = float(np.median(long[long > 0])) if long.any() else 1.
        self.was = self.bent(np.asarray(d.get("hang", d["knots"]), float)); G += (size[:, None]*self.normal)[:, :, None]*self.normal[:, None]; self.inverse = np.linalg.inv(G+1e-9*np.eye(3))

    def normals(self, x):
        f = self.d["faces"]; m = np.cross(x[f[:, 1]]-x[f[:, 0]], x[f[:, 2]]-x[f[:, 0]]); out = np.zeros_like(x); [np.add.at(out, f[:, i], m) for i in range(3)]; return out/np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)

    def bones(self, x, wide=False):
        """Every knot as a bone: how the cloth round it has turned, and where it went. `wide` gives also how it is drawn out there, as down the side of a fold."""
        a, b = self.pair; m = self.normals(x); M = np.zeros((self.many, 3, 3)); np.add.at(M, a, (x[b]-x[a])[:, :, None]*self.wide[:, None]); M += (self.size[:, None]*m)[:, :, None]*self.normal[:, None]; A = M @ self.inverse; u, s, v = np.linalg.svd(A); u[:, :, 2] *= np.sign(np.linalg.det(u @ v))[:, None]; R = u @ v; at = lambda q: x-np.einsum("nij,nj->ni", q, self.d["knots"])
        if not wide: return R, at(R)
        A = (u*np.clip(s, .4, 2.5)[:, None]) @ v; return R, A, at(A)

    def bent(self, x):
        """How far out of the middle of those beside it each knot stands, and which way is up from it."""
        a, b = self.pair; m = self.normals(x); mid = np.stack([np.bincount(a, x[b, k], self.many) for k in range(3)], 1)/self.beside[:, None]; out = ((x-mid)*m).sum(1)
        return (np.bincount(a, out[b], self.many)/self.beside+out)/2/self.gap, m

    def told(self, x):
        """Every knot as the GPU reads a bone, with the light of its folds. What they were like in the pictures is in the pictures."""
        gown = "form" in self.d; R, A, T = self.bones(x, True) if gown else (*(q := self.bones(x))[:1], *q); B = told(R, T); out, m = self.bent(x); was, m0 = self.was; B[:, :3, :3] = A; B[:, 17, 2] = np.clip(DARK*(out-was)+SKY*(m[:, 2]-m0[:, 2]), -.9, .45)*(1-self.d["held"]); return B

    def lies(self, R, T):
        """The knots of a figure that only stands there."""
        b = self.s.start[self.s.order[0]]; return self.d.get("hang", self.d["knots"]) @ R[b].T+T[b]

    def __getstate__(self):
        return dict(vars(self), runs={})

    def run(self, key):
        """Keep recent runs for alternate poses. A changing setting can otherwise leave a whole history per frame."""
        run = self.runs.pop(key, None)
        if run is None: run = Run()
        self.runs[key] = run
        if len(self.runs) > 4: self.runs.pop(next(iter(self.runs))).marks.close()
        return run

    def at(self, t, do=(), pose=None, life=0., heading=None, wind=None, carry=None):
        """The knots at a time, in the figure's own frame. `wind` stays as it is. One that changes, or that a figure turns in, `carry` tells for any time. `life` may be a function of time."""
        air = None if wind is None or carry else tuple(np.asarray(wind, float).round(3))
        run = self.run((json.dumps([do, pose]), life, heading, carry, air))
        at = max(t*RATE+BEFORE//2, 1.); first = int(at)-BEFORE//2-1; last = first+3
        s = self.s; goes = carry and carry.moves
        run.seek(first)
        size = max(np.linalg.det(unscaled(carry(u)[0])[1]) for u in (0., np.inf))**(1/3) if goes else 1.      # as large as it is at the start or at the end

        def carried(u): C, c = carry(u); return unscaled(C)[0], np.asarray(c)/size      # the cloth lives in the metres of the figure, and is drawn as large as the figure is

        if goes and run.end < 0: start, origin = carried(0.)

        def stands(k):
            R, T = s.standing(k/RATE, do, pose, life(k/RATE) if callable(life) else life, heading)
            if "form" in self.d: R, T = s.loosened(R, T)
            felt = carry.wind(max(k, 0)/RATE).round(3) if carry else air or (0, 0, 0)
            if goes:
                if k >= 0: C, c = carried(k/RATE)
                else: C, c = start, 2*origin-np.asarray(carry(-k/RATE)[1])/size      # only the scene's travel needs extending
                return C @ R, T @ C.T+c, C @ felt
            return R, T, felt
        # Everyone extends the same run in the same pieces, whichever frame came first.
        while run.end <= last:
            end = run.end+RATE//4 if run.end >= 0 else 3
            run.keep(end, *whole(fall, self.worn, s.start[s.order[0]], run.cloth, run.end, [stands(k) for k in range(run.end, end)], local=once))
        x = between(run.frames, at-BEFORE//2-(run.end-len(run.frames))).astype(float)
        if goes: C, c = carried(t); x = (x-c) @ C
        return x


def middles(skeleton, hip, x):
    """The middle of the limbs beside each knot, which the skin there bends round."""
    j = [l.joints if len(l.joints) > 1 else np.repeat(l.joints, 2, 0) for l in skeleton.limbs]; a, b = (np.concatenate([q[c] for q in j]) for c in (slice(None, -1), slice(1, None))); v = b-a; u = np.clip(((x[:, None]-a)*v).sum(2)/np.maximum((v*v).sum(1), 1e-9), 0, 1)
    return np.einsum("nb,nbi->ni", hip[:, :len(a)], a+u[:, :, None]*v)


def below(d, tall):
    """How far under its edge each knot lies, as a share of the height of whoever wears it."""
    z = d["knots"][:, 2]; return (z[d["held"]].mean()-z)/tall


def spanned(d, hip, tall):
    """Under its edge a gown spans from one leg to the other, so what it goes along with changes slowly there and not from one knot to the next."""
    a, b = d["links"].T; n = len(hip); a, b = np.r_[a, b], np.r_[b, a]; web = csr_matrix((np.ones(len(a)), (a, b)), (n, n)); web = csr_matrix(web.multiply(1/np.maximum(np.asarray(web.sum(1)), 1))); wide = hip
    for _ in range(60): wide = .5*wide+.5*(web @ wide)
    u = smooth(0, .05, below(d, tall))[:, None]; return hip*(1-u)+wide*u


def behind(skeleton, x):
    """How much of each thigh's hold on a gown goes to the hips. A thigh that swings forward lifts the cloth before it, and half leaves the cloth behind it, which hangs on from the seat.
    The top of a gown is cloth as well, so it is the same above the edge that is held and below it."""
    out = [.5*smooth(-.2, 1., (x[:, 1]-a[1])/np.maximum(np.linalg.norm(x[:, :2]-a[:2], axis=1), 1e-9)) for _, _, a, _ in skeleton.hips]
    return np.stack(out, 1) if out else np.zeros((len(x), 0))


def worn(d, R, T):
    """Where the skin under each knot takes it. A gown goes on from that skin, so it bends as the skin does, round the middle of the limb and not straight through it."""
    w = d["hip"]
    if "middle" not in d: return np.einsum("nij,nj->ni", np.einsum("nb,bij->nij", w, R), d["knots"])+w @ T
    c = d["middle"]; q = Rotation.from_matrix(R).as_quat(); first = q[w.argmax(1)]; q = ((w*np.where(first @ q.T < 0, -1, 1))[:, :, None]*q).sum(1); return np.einsum("nij,nj->ni", np.einsum("nb,bij->nij", w, R), c)+w @ T+Rotation.from_quat(q).apply(d["knots"]-c)


def shut(d):
    """Whether it goes all the way round, so that a leg outside it can only have slipped through. Beside an open coat a leg may well stand."""
    f = d["faces"]; e, many = np.unique(np.sort(np.concatenate((f[:, :2], f[:, 1:], f[:, ::2])), 1), axis=0, return_counts=True); e = e[many == 1]; n = len(d["knots"])
    return (np.bincount(connected_components(csr_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (n, n)), False)[1]) > 5).sum() > 1


def around(d, x, bodies):
    """How far the knots must go for the legs to be inside. A quick leg slips through between two knots, so the piece of cloth it reaches is pushed as a whole."""
    if not len(bodies): return np.zeros_like(x)
    f, u = d["faces"], np.linspace(0, 1, 4); past = .15 if d["shut"] else 0.; at = (bodies[:, None, :4]*(1-u)[None, :, None]+bodies[:, None, 4:]*u[None, :, None]).reshape(-1, 4); c, r = at[:, :3], at[:, 3]; was = x; x = x.copy()
    for _ in range(3):
        a, e, g = x[f[:, 0]], x[f[:, 1]]-x[f[:, 0]], x[f[:, 2]]-x[f[:, 0]]; m = np.cross(e, g); big = np.maximum((m*m).sum(1), 1e-12); v = c[:, None]-a; s = (np.cross(v, g)*m).sum(2)/big; t = (np.cross(e, v)*m).sum(2)/big; n = m/np.sqrt(big)[:, None]; out = (v*n).sum(2)
        deep = np.where((s > -.1) & (t > -.1) & (s+t < 1.1) & (out < np.maximum(past, r[:, None])), out+r[:, None], 0).max(0); hit = np.flatnonzero(deep > 1e-4)
        if not len(hit): break
        push = np.zeros((len(x), 3))
        for i in hit[np.argsort(deep[hit])]: push[f[i]] = n[i]*deep[i]
        push[d["held"]] = 0; x += push
    return x-was


def seat(d, pins):
    """The way out of the hips under each knot of a gown, and the room there. A twisted skirt draws tight, and without the hips it would fall in right below the edge that is held.
    Its pin is where a knot would be if it went with the skin. Near the edge it may go out and not in, and further down it has more and more room."""
    if "form" not in d: return None
    low, f, x = below(d, d["tall"]), d["faces"], pins.astype(float); m = np.cross(x[f[:, 1]]-x[f[:, 0]], x[f[:, 2]]-x[f[:, 0]]); out = np.zeros((len(x), 4), "f4"); k = np.flatnonzero((low < OVER) & ~d["held"])
    n = np.zeros((len(low), 3)); [np.add.at(n, f[:, i], m) for i in range(3)]; out[k, :3] = n[k]/np.maximum(np.linalg.norm(n[k], axis=1, keepdims=True), 1e-12); out[:len(low), 3] = .12*d["tall"]*smooth(.02, 1.3*OVER, low); return out


def fall(d, h, before, first, poses):
    """The knots for a stretch of motion and the cloth where it leaves off."""
    def placed(R, T):
        x = worn(d, R, T); b = d["bone"]; out = d["bodies"].copy(); out[:, :3] = np.einsum("nij,nj->ni", R[b], out[:, :3])+T[b]; out[:, 4:7] = np.einsum("nij,nj->ni", R[b], out[:, 4:7])+T[b]; to = d["pull"] @ R[h].T+T[h]
        if "form" in d: out[:, 3::4] += .005*d["tall"]*smooth(.05, .15, (d["knots"][d["held"], 2].mean()-d["bodies"][:, 2::4])/d["tall"])      # between two knots the cloth runs straight, and the leg is round
        if "form" in d: u = smooth(0, OVER, below(d, d["tall"]))[:, None]; to = to*u+(x+(d["pull"]-d["knots"]) @ R[h].T)*(1-u)      # near its edge it is drawn to the skin, which goes with the legs, and further down to the way it hangs
        return np.concatenate((x, to)).astype("f4"), out.astype("f4")
    n = len(d["knots"]); frames = np.empty((len(poses), n, 3), "f4"); c = None
    if before is not None:
        p, v, pins, bodies = before
        c = cloth(d, p[:n], p[n:]); c.v[:], c.pins, c.bodies, c.seat = v, pins, bodies, seat(d, pins)
    for i, (R, T, wind) in enumerate(poses):
        pins, bodies = placed(R, T)
        if c is None:
            A, a = placed(np.repeat(R[h][None], len(R), 0), np.repeat(T[h][None], len(R), 0)); c = cloth(d, (d.get("hang", d["knots"]) @ R[h].T+T[h]).astype("f4"), A[n:]); c.pins, c.bodies, c.seat = A, a, seat(d, A)
            for j in range(BEFORE//2): u = float(smooth(0, 1, (j+1)/(.6*BEFORE//2))); at = (A+(pins-A)*u).astype("f4"); c.step(0, 1/RATE, pins=at, bodies=(a+(bodies-a)*u).astype("f4"), seat=seat(d, at), steps=20); c.v *= .92
            hip = pins[n:]
        else: hip = c.pins[n:]
        go = (pins[n:]-hip)*RATE
        c.step((first+i)/RATE, 1/RATE, pins=pins, bodies=bodies, seat=seat(d, pins), wind=wind, steps=20)
        c.v[:n] = go+(c.v[:n]-go)*np.float32(np.exp(-float(d.get("calm", CALM))/RATE))
        if "soft" in d and n <= 255:
            away = around(d, c.p[:n].astype(float), bodies)
            c.p[:n] += away.astype("f4"); c.v[:n] += (.5*RATE*away).astype("f4")
        frames[i] = c.p[:n]
    return frames, (c.p, c.v, c.pins, c.bodies)
