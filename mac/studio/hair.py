"""Say hair in words, hair="messy low bun with curtain bangs, dark red", or give a number for its length in cm, or fields:
hair=dict(like="bob",part=-3,wet=.6,color="#c4a06a") or hair=dict(length=40,curl=.6,tie="high ponytail",fringe="curtain").
Curl runs from 0 straight, .5 waves and .8 curls to 1.3 coils, or give wave, how far a curl goes in cm, and pitch, how long it is.
Part is X at the brow, sweep combs back, volume lifts, lift makes it stand, blunt levels the ends, layers shortens what is rooted higher.
Shaved shortens the sides (fade 0 ends at a line, shavedOn left or right, strip leaves a mohawk so wide). Clump gathers locks, loose lets hairs
escape, wet flattens. Tie holds hair, see describe hair tie. Beard and moustache are lengths too, stubble runs from 0 to 1."""
from dataclasses import replace
from functools import cache, cached_property
import json
import os
from zlib import crc32
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .clay import normals, smooth_line
from .crew import hands
from .sculpt import Figure, norm, pigment, xyz
from .haircut import plan, swept, ties
from .tress import Bulk, Head, POINTS, Temples, beside, chance, down, edged, grow, points, shoulders, shrunk
EYES = 156.8                                                              # how high the pupils are
# Two indexed vertices per point. Leave room for the paths, their derivatives and the packed mesh.
ROOM = min(2**31-1,os.sysconf("SC_PHYS_PAGES")*os.sysconf("SC_PAGE_SIZE")//1024) if hasattr(os,"sysconf") else 2**31-1


def slope(clay, part, p, e=.06):
    """Which way is out of a part, and how far out each point is."""
    T = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], "f4"); q = (p[:, None]+T*e).reshape(-1, 3)
    d = clay.distance(part, q, 2.).reshape(-1, 4); return norm((d[..., None]*T).sum(1)), d.mean(1)


BARE = "There is no place here for it to grow. Hair, brows, lashes and beards belong on a person, a part with from: body. Cover anything else with fur"


def scatter(mesh, count, rng, pick=None, empty=BARE):
    """Points spread evenly over a mesh (vertices, normals, looks, corners), only where pick says so."""
    p, n, _, i = mesh; t = i.reshape(-1, 3)
    if pick is not None: t = t[pick(p[t].mean(1))]
    if not len(t): raise ValueError(empty)
    a, b, c = p[t[:, 0]], p[t[:, 1]], p[t[:, 2]]; area = np.linalg.norm(np.cross(b-a, c-a), axis=1); area = np.cumsum(area)
    dice,u,v = rng.random((count,3)).T; k = np.searchsorted(area,dice*area[-1]).clip(max=len(t)-1); u,v = u[:,None],v[:,None]; over = (u+v > 1)[:, 0]; u[over], v[over] = 1-u[over], 1-v[over]
    t = t[k]; return p[t[:, 0]]+u*(p[t[:, 1]]-p[t[:, 0]])+v*(p[t[:, 2]]-p[t[:, 0]]), norm(n[t[:,0]]*(1-u-v)+u*n[t[:,1]]+v*n[t[:,2]])


def ribbons(path, width, color, *, taper=(.75, 1, .9, .2), scale=.01, finish=-11, flat=None):
    """Strands as ribbons, each `width` wide, all along or from point to point. Rays meet them flat and the camera sees them turned to face it.
    Give `flat` the normals under broad pieces and they lie on that surface instead."""
    path = np.asarray(path, "f4"); n, K = path.shape[:2]; u = np.linspace(0, 1, K); T = norm(np.gradient(path, axis=1)).astype("f4")
    pick = np.where(np.abs(T[..., 2:]) < .95, np.array([0, 0, 1.], "f4"), np.array([0, 1., 0], "f4")); side = norm(np.cross(T, pick if flat is None else flat if np.ndim(flat) == 3 else flat[:, None])).astype("f4")
    h = (np.broadcast_to(width if np.ndim(width) == 2 else np.asarray(width)[..., None], (n, K))*np.interp(u, np.linspace(0, 1, len(taper)), taper)[None]*.5).astype("f4"); s = np.zeros((n, K, 2, 6), "f4")
    color = np.asarray(color, "f4"); s[..., :3] = color[:, None, None] if color.ndim == 2 else color[:, :, None]; s[..., 3] = u[None, :, None]; s[..., 4] = 0 if flat is not None else np.stack((h, -h), -1)*scale; s[..., 5] = finish
    p = np.stack((path+side*h[..., None], path-side*h[..., None]), 2)*scale; i = (np.arange(n*K).reshape(n, K)*2).astype("u4"); a, b = i[:, :-1].ravel(), i[:, 1:].ravel()
    out = Figure(p.reshape(-1, 3), np.repeat(T.reshape(-1, 3), 2, 0), s.reshape(-1, 6), np.stack((a, a+1, b, b, a+1, b+1), 1).ravel()); out.alive = 11; return out


def shades(color, n, rng, spread=.16, light=.06):
    """Neighbours differ a little, and a few strands catch the light."""
    c = np.asarray(color, float)*np.exp(rng.normal(0, spread, (n, 1))+rng.normal(0, .04, (n, 3))); c[rng.random(n) < light] *= 1.7; return np.clip(c, 0, .9)


COATS = dict(fur=dict(grow="fur",on="hide",length=2), feathers=dict(grow="fur",on="wing",length=6,vane=1.2,width=.08),
             scales=dict(grow="fur",on="hide",length=1,vane=.9,fringe=0,tuft=0))


def fur(clay, mesh, part, color=None, *, length=2., lie=(0, 1, -.35), count=None, width=.02, vane=0., spread=.35, curl=0., bare=None, seed=11):
    """Grow fur or feathers in the painted colours. Give lie for direction, vane across a feather and width of each rib in cm."""
    rng = np.random.default_rng(seed); p, _, s, i = mesh; t = i.reshape(-1, 3); area = np.linalg.norm(np.cross(p[t[:, 1]]-p[t[:, 0]], p[t[:, 2]]-p[t[:, 0]]), axis=1).sum()/2
    if width<=0 or length<=0:
        raise ValueError("Give positive length and width, for instance length 2 and width .02")
    count = max(1,int(count or 2*area/(length*max(width,vane))))
    ribs = max(1,round(vane/width)) if vane else 0
    if count*(1+2*ribs)*7>ROOM:
        raise ValueError(f"The coat exceeds room for {ROOM} points. Give fewer roots or a wider strand, for example count 12000 and width .05")
    r, n = scatter(mesh, count, rng); K = 7; u = np.linspace(0, 1, K)[None, :, None]; lie = np.asarray(lie, float); way = norm(lie-(n @ lie)[:, None]*n+rng.normal(0, spread*.5, (count, 3)))
    clump = r[rng.integers(0, count, max(1, count//14))]; near = clump[cKDTree(clump).query(r, workers=hands())[1]]-r; long = length*rng.uniform(.65, 1.1, (count, 1, 1))
    if bare: long *= np.clip(bare(r)/(1.05*length), .72 if vane else .1, 1)[:,None,None]
    path = r[:, None]+long*(way[:, None]*(.80*u+.12*u*u)+n[:, None]*(.52*u-.34*u*u))+near[:, None]*(.08 if vane else .45)*u**1.5
    if curl: a = np.cross(way, n); turn = 6.283*u*curl+rng.uniform(0, 6.283, (count, 1, 1)); path = path+(a[:, None]*np.sin(turn)+n[:, None]*np.cos(turn))*u*length*.12
    path[..., 2] = np.maximum(path[..., 2], p[:, 2].min())
    if color is None:
        roots = s[cKDTree(p).query(r)[1]]
        if getattr(clay, "materials", None):
            from .clay import made
            roots, mixed = made(roots, clay.materials)
            if mixed: roots = mixed.inked(roots)
        ink = roots[:, :3]
    else: ink = np.asarray(color)
    ink = np.clip(ink*np.exp(rng.normal(0,.14,(count,1))),0,.95)
    if vane:
        # Split the vane into ribs on either side of the shaft, all carried by the same root.
        a = np.linspace(-1,1,2*ribs+1)[None,:,None,None]
        fan = vane*np.sin(np.pi*u)**.72
        across = norm(np.cross(way,n))[:,None,None]
        path = path[:,None]+fan*(.5*a*across+abs(a)*(.31*way[:,None,None]-.14*n[:,None,None]))
        ink = ink[:,None]*(.79+.48*(a[:,:,0]==0)+.21*a[:,:,0]+rng.normal(0,.07,(count,len(a[0]),1)))
        path,ink = path.reshape(-1,K,3),ink.reshape(-1,3)
    return ribbons(path,width*rng.uniform(.8,1.2,len(path)),ink[:,None]*(.62+.5*u),taper=(1,.9,.6,.12))


def dappled(p, size, share, seed=1):
    """1 on soft round spots about `size` across that cover near `share` of a surface."""
    q = p/size; low = np.floor(q-.5).astype("i8"); out = np.zeros(len(p))
    for i in range(8):
        c = low+[i & 1, i >> 1 & 1, i >> 2]; h = (c*[73856093, 19349663, 83492791]).sum(1)+seed*2654435761
        dice = np.stack([((h*k) >> 17 & 1023)/1023 for k in (2246822519, 3266489917, 668265263, 374761393)], 1)
        out = np.maximum(out, (dice[:, 3] < min(1., 1.8*share))*smooth_(.56, .34, np.linalg.norm(q-c-.5-(dice[:, :3]-.5)*.7, axis=1)))
    return out


def painted(color, marks, p, no, on):
    """Lay the marks of a coat over its colours in turn. A mark is a color and the places it keeps: `on` the parts
    named, `near` [x,y,z,radius], on skin that `face`s a way, `below` a height, in `spots` or `stripes` so many cm
    wide. Places given together must all hold. `share` of them is covered and `soft` blurs their edges."""
    for k, m in enumerate(marks):
        soft = m.get("soft", .5); w = np.ones(len(p))*m.get("cover", 1)
        if "on" in m: w *= smooth_(.5-.45*soft-.02, .5+.45*soft+.02, on[:, k])
        if "near" in m: *at, r = m["near"]; w *= smooth_(r*(1+soft), r*(1-.6*soft), np.linalg.norm(p-at, axis=1))
        if "face" in m: w *= smooth_(.45-.6*soft-.05, .45+.3*soft+.05, no @ norm(np.asarray(m["face"], float)))
        if "below" in m: z = m["below"]; w *= smooth_(z*(1+.3*soft)+.002, z*(1-.3*soft)-.002, p[:, 2])
        if "spots" in m: size = m["spots"]/100; w *= dappled(p+.22*size*np.sin(p[:, [1, 2, 0]]*9/size), size, m.get("share", .4), k+1)
        if "stripes" in m:
            size = m["stripes"]/100; along = p @ norm(np.asarray(m.get("along", (0, 1, 0)), float))
            wave = np.cos(6.283*along/size+.9*np.sin(p @ [2.3, 4.1, 6.7]/size)+.4*np.sin(p @ [7.9, -3.1, 2.2]/size))
            edge = np.cos(np.pi*m.get("share", .4)); w *= smooth_(edge-.5*soft-.02, edge+.5*soft+.02, wave)
        color = color+(np.asarray(m["color"], float)-color)*w[:, None]
    return color


def pelt(p, no, tri, field, rows, px, seed=11):
    """Grow what shows of a coat: strands, or broad pieces lying on the skin. `field` says for every skin vertex how
    long, which way, how broad, curled, spread and tufted the coat is, its colours at root and tip, and whose it is.
    `px` is what one dot of the picture covers. Each strand carries the vertex it is rooted in."""
    L, d, broad, curl, spread, tuft, ink, tip, own = field
    rng = np.random.default_rng(seed); a, b, c = (p[tri[:, k]] for k in range(3)); area = np.linalg.norm(np.cross(b-a, c-a), axis=1)/2
    Lt, bt, whose = L[tri].mean(1), broad[tri].mean(1), own[tri[:, 0]]
    flat = bt >= .3; shows = Lt > np.where(flat, np.clip(5*px, .003, .008), np.clip(8*px, .0085, .012))      # shorter than that is only its sheen
    shows &= bt < .75                                                                     # and a scale lies too tight to stand off it
    skinned, skin_ = np.unique(tri), None
    for k in np.unique(whose[Lt >= .05]):
        # Long hair rooted under another part's skin would come out through it as stray wires, so only what shows grows.
        ids, other = np.flatnonzero((whose == k) & (Lt >= .05)), skinned[own[skinned] != k]
        if not len(other): continue
        c_ = (a[ids]+b[ids]+c[ids])/3; far, i = cKDTree(p[other]).query(c_); i = other[i]
        shows[ids[(far < .09) & (((c_-p[i])*no[i]).sum(1) < -.001)]] = False
    fine = float(np.clip(1.4*px, .0004, .0018))
    groups = [(shows & (whose == k), count, width) for k, (count, width) in rows.items() if count]
    rest = shows & ~np.isin(whose, [k for k, (count, _) in rows.items() if count])
    widths = np.array([rows.get(k, (0, 0))[1] or 0 for k in range(int(own.max())+1)])
    groups += [(rest & ~flat, None, None), (rest & flat, None, None)]
    for pick, count, width in groups:
        ids = np.flatnonzero(pick)
        if not len(ids): continue
        broad_ = flat[ids].mean() > .5
        if broad_:
            wide = bt[ids]*Lt[ids]; weight = area[ids]/(Lt[ids]*wide); n = int(count or min(2.2*weight.sum(), 20000))
        else:
            weight = area[ids]/np.maximum(Lt[ids], .01)
            n = int(count or min(.7*weight.sum()/fine, 60000))
            # Near the lens a lock drawn with thick strands is drawn with more and finer ones.
            split = max(1., min(2.5, width/max(1.8*px, 1e-9))) if count and width else 1.
            n = int(n*split)
        n = max(n, 1); total = np.cumsum(weight)
        k = ids[np.searchsorted(total, rng.random(n)*total[-1]).clip(max=len(ids)-1)]
        u_, v_ = rng.random((2, n)); over = u_+v_ > 1; u_[over], v_[over] = 1-u_[over], 1-v_[over]
        w3 = np.stack((1-u_-v_, u_, v_), 1); corner = tri[k]; root = corner[np.arange(n), w3.argmax(1)]
        at = lambda x: (x[corner]*(w3 if x.ndim == 1 else w3[..., None])).sum(1)
        r, nr, way, long = at(p), norm(at(no)), norm(at(d)), at(L)*rng.uniform(.75, 1.2, n)
        way = norm(way+rng.normal(0, 1, (n, 3))*(at(spread)*(.3 if broad_ else .5))[:, None])
        if not count: way = norm(way-nr*np.minimum(0, (way*nr).sum(1))[:, None])
        most = float(np.percentile(long, 92)); K = 4 if broad_ or .035 < most <= .08 else 7 if most > .08 else 3; u = np.linspace(0, 1, K)
        lift = (.2 if broad_ else .24+.5*at(spread))[..., None] if not broad_ else np.full((n, 1), .2)
        if broad_: r = r+nr*(.0006+.04*long)[:, None]
        path = r[:, None]+long[:, None, None]*(way[:, None]*(.92*u+.08*u*u)[None, :, None]+nr[:, None]*(lift*(u-.62*u*u)[None])[:, :, None])
        fall = np.clip(long/.1, .05, .7)*(0 if broad_ else 1)
        path[..., 2] -= (long*fall)[:, None]*(u*u)*.6
        kink = at(curl)
        if kink.any() and not broad_:
            side = np.cross(way, nr); turn = 6.283*u[None]*kink[:, None]+rng.uniform(0, 6.283, (n, 1))
            path = path+(side[:, None]*np.sin(turn)[..., None]+nr[:, None]*np.cos(turn)[..., None])*(u[None, :]*long[:, None]*.12*np.minimum(1, kink)[:, None])[..., None]
        if not broad_:
            guides = rng.choice(n, max(1, n//14), replace=False); g = guides[cKDTree(r[guides]).query(r)[1]]
            path = path+(path[g]-path)*(at(tuft)[:, None]*u*u)[..., None]
        hang = np.flatnonzero(long >= .05)
        if len(hang) and not broad_:
            # Long hair lies over whatever it falls against, so a mane is a sheet on the neck and not wire through it.
            if skin_ is None: skin_ = cKDTree(p[skinned])
            far, i = skin_.query(path[hang])
            i = skinned[i]
            path[hang] += no[i]*(np.maximum(0, .004+.012*u[None]-((path[hang]-p[i])*no[i]).sum(2))*(far < .09)*np.minimum(1, 4*u[None]))[..., None]
        short = long < .05
        under = np.minimum(0, ((path-r[:, None])*nr[:, None]).sum(2)-.0004*u)*short[:, None]
        path = path-under[..., None]*nr[:, None]
        path[..., 2] = np.maximum(path[..., 2], .002)
        dice = np.exp(rng.normal(0, .12, (n, 1, 1)))
        colour = np.clip((at(ink)[:, None]*.8+(at(tip)-at(ink)*.8)[:, None]*(u**1.3)[None, :, None])*dice, 0, .95)
        if broad_:
            wide = at(broad)*long
            out = ribbons(path, wide*rng.uniform(.85, 1.15, n), colour, taper=(.55, 1, .85, .25), scale=1, finish=-19, flat=nr)
        else:
            auto = np.clip(.9*weight.sum()/n, .0003, .0028) if not count else fine
            thick = np.where(widths[own[root]] > 0, widths[own[root]]/split, auto)
            out = ribbons(path, thick*rng.uniform(.8, 1.25, n), colour, taper=(1, .9, .6, .08), scale=1, finish=-19)
        out.surface[:, 3] = np.repeat(root, 2*K)
        yield out, np.repeat(root, 2*K)


# Where the hair begins, as a height above the pupils for every direction from the face (0) round to the nape (180). It
# comes down before the ear, runs close over it and goes down behind it.
LINE = np.array([(0, 6.0), (14, 5.95), (28, 5.45), (40, 4.45), (51, 3.8), (61, 2.8), (66, 1.4), (70, -.5), (74, -1.9), (80, -2.2), (84, -1.0), (87, .1), (92, .2), (98, .2), (103, -.4), (107, -2.6), (112, -4.3), (119, -5.5), (138, -6.6), (160, -7.3), (180, -7.2)])
TURN = np.arange(-20, 201, .5)
HIGH = np.convolve(np.pad(np.interp(np.abs(np.where(TURN > 180, 360-TURN, TURN)), *LINE.T), 12, "edge"), np.hanning(27)[1:-1]/np.hanning(27).sum(), "valid")
SLOPE = np.hypot(1, np.gradient(HIGH, TURN)*7.6)                          # where it runs steeply, its height is not how near it is


def smooth_(a, b, x): t = np.clip((x-a)/(b-a), 0, 1); return t*t*(3-2*t)


def above_line(p):
    """How far inside the hairline points of the head are, in the head's own frame. No hair grows on the ears."""
    x, y, z = np.abs(p[:, 0]), p[:, 1], p[:, 2]
    a = np.degrees(np.arctan2(x, -y)); e = (z-np.interp(a, TURN, HIGH))/np.interp(a, TURN, SLOPE)
    ear = (np.hypot((y-.35-.27*(z+3))/1.5, (z+3)/2.65)-1)*1.7
    e = np.where((z < 2) & (e > 0), e*(1-.6*smooth_(62, 68, a)*smooth_(88, 82, a)*smooth_(2, .2, z)), e)      # before the ear it is thin
    return np.where(x > 5.5, np.minimum(e, ear+.12), e)


def scalp(looks, p, color, o=(0, 0, EYES), strength=.75, hairline=0, recession=0):
    """The skin under the hair takes some of its colour, fading out at the hairline."""
    q = p-np.asarray(o, float); a = strength*np.clip((above_line(q)-retreat(q,hairline,recession))/1.6, 0, 1)*(q[:, 2] > -7)*(np.abs(q[:, 0]) < 7.8); a = (a*a*(3-2*a))[:, None]*1.; out = looks.copy(); out[:, :3] = looks[:, :3]*(1-a)+np.asarray(color)*1.4*a; return out


def stubbled(looks, p, color, o=(0, 0, EYES), strength=.26):
    """Shaved skin keeps a shadow of the beard."""
    a = strength*edged(cheek(p-np.asarray(o, float)))[0][:, None]; out = looks.copy(); out[:, :3] = looks[:, :3]*(1-a)+(np.asarray(color)*1.1+.012)*a; return out


CHIN = np.array([(0, -4.5), (13, -4.7), (22, -5.5), (36, -5.5), (50, -4.6), (62, -3.5), (74, -2.0), (84, -.4), (85, -30), (180, -30)])


def retreat(q,hairline,recession):
    return hairline+recession*smooth_(-1,-6,q[:,1])*(1.3+2*np.sin(q[:,0]*.39)**2)


def locked(lines, rng, *, count=2600, twist=.8, points=26):
    """Strands along drawn locks. A lock is [[x, y, z, radius], ...] from root to tip, a little twisted and thin at its end."""
    out, wide = [], []
    for line in lines:
        q = np.array([[*p, *([.5] if len(p) < 4 else [])] for p in line], float)
        if len(q)<2 or not np.diff(q[:,:3],axis=0).any() or q[:,3].min()<0:
            from .schema import Problem
            raise Problem("hair.locks","Give each lock distinct points and nonnegative radii in cm, such as [[0,8,165,1],[0,11,150,.2]]")
        q = smooth_line(q, 12); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q[:, :3], axis=0), axis=1))]; u = np.linspace(0, 1, points)
        r = np.interp(u, s/s[-1], q[:, 3]); n = max(12, int(count*min(1.6, (q[:, 3].max()/.6)**1.5))); long = rng.uniform(.86, 1.03, n); at = np.clip(u[None]*long[:, None], 0, 1); mid = np.stack([np.interp(at, s/s[-1], q[:, k]) for k in range(3)], -1)
        d = np.gradient(np.stack([np.interp(u, s/s[-1], q[:, k]) for k in range(3)], -1), axis=0); d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9); a = np.empty_like(d); a[0] = np.cross(d[0], [.3, .5, .81]); a[0] /= np.linalg.norm(a[0])
        for k in range(1, points): a[k] = a[k-1]-d[k]*(a[k-1] @ d[k]); a[k] /= np.linalg.norm(a[k])
        b = np.cross(d, a); turn = rng.uniform(0, 6.283, (n, 1))+twist*6.283*u[None]*s[-1]/30; far = np.sqrt(rng.random((n, 1)))*(1+.22*np.sin(3*turn[:, :1]+1))*r[None]; stray = np.cumsum(rng.normal(0, .02, (n, points, 3)), 1)*np.clip(r.max(), .1, .6)*u[None, :, None]
        out.append(mid+(far*np.cos(turn))[..., None]*a[None]+(far*np.sin(turn)*.62)[..., None]*b[None]+stray); wide.append(rng.uniform(.8, 1.25, n))
    return np.concatenate(out), np.concatenate(wide)


def guided(lines, roots, rng, *, wave=.5, loose=1., points=48):
    """Strands from the skin along the nearest drawn lines, [[x, y, z], ...] from root to tip. They gather in locks of
    their own width and length, bend together and thin out towards their ends."""
    u = np.linspace(0, 1, points); drawn = []
    for l in lines:
        q = smooth_line(np.array(l, float), 12); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]; drawn.append(np.stack([np.interp(u*s[-1], s, q[:, k]) for k in range(3)], -1))
    drawn = np.array(drawn); many = min(len(roots), 520); near = min(4, len(drawn)); own = roots[rng.choice(len(roots), many, replace=False)]
    far, i = cKDTree(drawn[:, 0]).query(own, near); far, i = far.reshape(many, near), i.reshape(many, near); w = 1/(far+.35)**2.2; w /= w.sum(1, keepdims=True)
    lock = (drawn[i]*w[..., None, None]).sum(1); lock += (own-lock[:, 0])[:, None]*(1-.3*smooth_(0, .45, u))[None, :, None]+rng.normal(0, .7, (many, 1, 3))*smooth_(.05, .6, u)[None, :, None]
    def frame(q):                                               # of the lock at large, else its strands flip over in a tight bend
        for _ in range(60): q = np.concatenate((q[:, :1], (q[:, :-2]+2*q[:, 1:-1]+q[:, 2:])/4, q[:, -1:]), 1)
        t = np.gradient(q, axis=1); t /= np.maximum(np.linalg.norm(t, axis=2, keepdims=True), 1e-9); a = np.empty_like(t); a[:, 0] = np.cross(t[:, 0], [.3, .5, .81])
        for k in range(1, points): a[:, k] = a[:, k-1]-t[:, k]*(a[:, k-1]*t[:, k]).sum(1, keepdims=True); a[:, k] /= np.maximum(np.linalg.norm(a[:, k], axis=1, keepdims=True), 1e-9)
        a[:, 0] = a[:, 1]; return a, np.cross(t, a)
    # Locks side by side bend nearly in step, a long one in several bows.
    long = np.linalg.norm(np.diff(lock, axis=1), axis=2).sum(1)[:, None]; a, b = frame(lock); turn = 6.283*u*long/rng.uniform(9, 15, (many, 1))+np.sin(own@[.5, .3, .4])[:, None]+rng.normal(0, .5, (many, 1)); bow = wave*rng.uniform(.7, 2, (many, 1))*smooth_(1, 12, u*long)
    lock += (bow*np.sin(turn))[..., None]*a+(.55*bow*np.cos(turn))[..., None]*b
    a, b = frame(lock); pick = cKDTree(own).query(roots+rng.normal(0, .12, roots.shape))[1]; n = len(roots); wisp = pick*9+rng.integers(0, 9, n); m = many*9; fly = rng.random((n, 1))<.06*loose
    # Each lock holds nine wisps, each wisp its strands.
    wide = np.exp(rng.normal(-.05, .6, (many, 1))).clip(.3, 2.5)[pick]; at = rng.uniform(0, 6.283, (m, 1))[wisp]+1.6*u; own_ = rng.uniform(0, 6.283, (n, 1))+2.2*u; r = np.interp(u, [0, .5, .8, 1], [.7, .62, .55, .3])*wide*rng.uniform(.35, 1, (m, 1))[wisp]; e = np.interp(u, [0, .2, .6, 1], [.35, .22, .15, .04])*wide*np.sqrt(rng.random((n, 1)))*np.where(fly, 3, 1)
    path = lock[pick]+(r*np.cos(at)+e*np.cos(own_))[..., None]*a[pick]+(.6*r*np.sin(at)+.8*e*np.sin(own_))[..., None]*b[pick]
    path += (roots-path[:, 0])[:, None]*(1-smooth_(0, .22, u))[None, :, None]
    cut = (1-.36*rng.random((m, 1))**1.5)[wisp]*(1-.42*rng.random((n, 1))**1.6); k = np.clip(cut*u*(points-1), 0, points-1.001); i = k.astype(int); f = (k-i)[..., None]; row = np.arange(n)[:, None]
    return path[row, i]*(1-f)+path[row, i+1]*f, np.where(fly[:, 0], .6, 1), np.exp(rng.normal(0, .12, many)[pick]+rng.normal(0, .12, m)[wisp])


def streaked(x, seed=0.):
    """Lighter and darker lines side by side, never quite the same: about 1, for a place `x` across the hair."""
    line = lambda f, sharp, k: np.maximum(np.sin(x*f+k*seed+1.9*np.sin(x*f*.23+seed+k)), 0)**sharp
    return 1+.20*np.sin(x*3+seed)+.07*np.sin(x*29+seed*5)+.75*line(7.3, 16, 2)+.45*line(13.1, 12, 5)-.38*line(5.7, 7, 3)


def sheet(q, rng, *, points=26):
    """Strands laid side by side between lines drawn from root to tip, one line alone being a wisp. `bulge` rounds the middle up off `out`."""
    from scipy.interpolate import CubicSpline
    u = np.linspace(0, 1, points); lines = []
    for l in q["lines"]:
        a = smooth_line(np.array(l, float), 12); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(a, axis=0), axis=1))]; lines.append(np.stack([np.interp(u*s[-1], s, a[:, k]) for k in range(3)], -1))
    lines = np.array(lines); seed = float(rng.uniform(0, 6.283)); length = np.linalg.norm(np.diff(lines[0], axis=0), axis=1).sum()
    if len(lines) == 1:
        r = float(q.get("wide", .14)); n = max(24, int(900*r)); a = rng.uniform(0, 6.283, (n, 1, 1)); far = np.sqrt(rng.random((n, 1, 1)))*r*np.interp(u, [0, .3, 1], [.8, 1, .12])[None, :, None]; t = np.gradient(lines[0], axis=0); x = np.cross(t, [.3, .5, .81]); x /= np.linalg.norm(x, axis=1, keepdims=True); y = np.cross(t, x); y /= np.linalg.norm(y, axis=1, keepdims=True)
        return lines[0][None]+far*(np.cos(a)*x+np.sin(a)*y), rng.uniform(.8, 1.2, n), np.full(n, 1.35)
    across = np.linalg.norm(np.diff(lines, axis=0), axis=2).sum(0).max(); n = int(q.get("count", 620*across)); v = np.sort(rng.uniform(-1, 1, n)); at = CubicSpline(np.linspace(-1, 1, len(lines)), lines, bc_type="natural")(v) if len(lines) > 2 else lines[0]+(lines[1]-lines[0])*(v[:, None, None]*.5+.5)
    t = np.gradient(at, axis=1); wide = np.broadcast_to(lines[-1]-lines[0], at.shape); up = np.cross(t, wide); up /= np.maximum(np.linalg.norm(up, axis=2, keepdims=True), 1e-9); up *= np.sign((up*(at-np.asarray(q["middle"], float))).sum(2, keepdims=True)); full = np.sin(np.pi*np.clip(u*.9+.05, 0, 1))[None, :, None]
    lift = float(q.get("bulge", .3))*(1-v**2)[:, None, None]*full+rng.uniform(-.12, .04, (n, 1, 1))*full; rows = .10*np.sin(v*across*2.1+seed)[:, None, None]*full
    long = rng.uniform(.90, 1.02, n)[:, None]*u[None]; path = at+up*(lift+rows); path = path+(rng.normal(0, .05, (n, 1, 3))*u[None, :, None]); k = np.clip(long*(points-1), 0, points-1.001); i = k.astype(int); f = (k-i)[..., None]; row = np.arange(n)[:, None]
    return path[row, i]*(1-f)+path[row, i+1]*f, rng.uniform(.8, 1.25, n), np.clip(streaked(v*across*.5, seed)+.60*np.abs(v)**14, .35, 2)


def clear(clay, path, gap, parts=("skin",)):
    """Push strands out of the body."""
    q = path.reshape(-1, 3).copy(); K = path.shape[1]; free = np.tile(np.arange(K) > 1, len(path))
    for part in parts:
        d = clay.distance(part, q, 1.5); m = np.flatnonzero((d < gap) & free)
        if len(m): n, far = slope(clay, part, q[m].astype("f4")); q[m] += n*(gap-far)[:, None]
    return q.reshape(path.shape)


def faced(clay, part, q):
    """Points of the front view on a face, and the way out of it there."""
    hit = clay.snap(part, FRONT, q); n, far = slope(clay, part, hit)
    if len(q) and np.median(np.abs(far)) > 1: raise ValueError(BARE)
    return hit, n


def brows(clay, color, o=(0, 0, EYES), seed=5, count=2600, thick=1., volume=1., width=.0098, part="skin"):
    rng = np.random.default_rng(seed); path, tone = [], []; o = np.asarray(o, float); K = 9; u = np.linspace(0, 1, K)
    for s in (-1, 1):
        t = np.sort(rng.beta(1.05, 1.1, count)); arch = 1-min(1., (thick-1)/.45); mid = np.stack((np.interp(t, [0, .3, .62, 1], [1.4, 2.5, 3.85, 5.3]), np.interp(t, [0, .15, .3, .46, .62, .8, 1], np.array([1.12, 1.24, 1.36, 1.46, 1.50, 1.34, .96])+arch*np.array([-.02, .03, .13, .23, .33, .28, .06]))), 1); wide = thick*np.interp(t, [0, .12, .5, .8, 1], [.26, .40, .37, .23, .05])*volume; mid[:, 1] -= .1*(thick-1)*2
        v = np.clip(rng.normal(0, .5, count), -1, 1); root = mid+np.stack((-.12*v, v*wide+.10*arch), 1); a = np.radians(np.interp(t, [0, .15, .5, 1], [78, 50, 20, -16])-22*v*np.interp(t, [0, .3, 1], [.3, 1, .6])+rng.normal(0, 7, count)); long = np.interp(t, [0, .3, .8, 1], [.50, .74, .68, .48])*rng.uniform(.7, 1.1, count)
        bend = np.radians(rng.normal(-24, 8, count))[:, None]*u; ang = a[:, None]+bend; step = np.stack((np.cos(ang), np.sin(ang)), -1)*(long/(K-1))[:, None, None]; q = root[:, None]+np.cumsum(step, 1)-step[:, :1]
        hit, n = faced(clay, part, np.column_stack((q[..., 0].ravel()*s+o[0], q[..., 1].ravel()+o[2]))); rise = (.012+.085*np.sin(np.pi*np.clip(u*.8, 0, 1))[None]*rng.uniform(.5, 1.3, (count, 1))).ravel(); path.append((hit+n*rise[:, None]).reshape(count, K, 3)); tone.append(shades(color, count, rng))
    return ribbons(np.concatenate(path), width, np.concatenate(tone), taper=(.8, 1, .7, .15), finish=-11.4)


FRONT = tuple(np.array(v, float) for v in ((0, 1, 0), (1, 0, 0), (0, 0, 1)))


def lashes(clay, color, o=(0, 0, EYES), seed=7, long=1., part="skin"):
    from .human import EYE
    rng = np.random.default_rng(seed); out = []; wide = []; scale = long; o = np.asarray(o, float); K = 10; u = np.linspace(0, 1, K)[None, :, None]; E = np.array(EYE)
    for s in (-1, 1):
        for line, n, long, up, lift in ((E[1:7], 170, .50, 1, .03), (np.vstack((E[6:], E[:1]))[::-1], 70, .24, -1, -.05)):
            t = np.sort(rng.random(n)); x = np.interp(t, np.linspace(0, 1, len(line)), line[:, 0]); z = np.interp(t, np.linspace(0, 1, len(line)), line[:, 1])+lift+rng.uniform(0, .05, n)*up
            hit, _ = faced(clay, part, np.column_stack((x*s+o[0], z+o[2]))); l = long*np.interp(t, [0, .25, .75, 1], [.45, .75, 1.12, 1.2])*rng.uniform(.6, 1.1, n)*scale
            fan = (x-3.0)/1.4*.62+rng.normal(0, .10, n); fan += .72*(np.round(fan*11)/11-fan); d = norm(np.stack((s*fan, np.full(n, -1.), np.full(n, -.12 if up > 0 else -.35)), 1)); curve = np.stack((0*l, .18*l, up*np.where(up > 0, .70, .25)*l), 1)
            q = hit[:, None]+d[:, None]*l[:, None, None]*u+curve[:, None]*u**2.2; out.append(q); wide.append(np.full(n, .0105 if up > 0 else .0055))
    q = np.concatenate(out); return ribbons(q, np.concatenate(wide), shades(np.asarray(color)*.16, len(q), rng), taper=(1, .95, .6, .08), finish=-11.4)


def brow(a,m):
    return 1.46+.39*np.sin((a-1.72)*1.04)+.44*(m["arch"]-1)


@cache
def forehead():
    from scipy.spatial import Delaunay
    from .head import kit
    b = kit()[0][:9409]
    front = np.flatnonzero((b[:,1]<-4)&(b[:,2]>EYES+.42))
    return front,Delaunay(b[front][:,[0,2]])


class Lashes:
    """The roots ride the skin. A blink turns the whole curl with the lash guides."""
    def __init__(self,p,surface,rng,tone):
        from .lids import loops
        from .head import detail
        # Three staggered rows above and two below. Leave the inner corner bare.
        counts = np.array([52,44,31,33,24]*2)
        row = np.repeat(np.arange(10),counts)
        eye,layer = divmod(row,5)
        top = layer<3
        n = len(row)
        u = (np.arange(n)-(counts.cumsum()-counts)[row]+rng.random(n))/counts[row]
        x = np.where(top,16.9-15.4*u,30.5+13.7*u)
        grid = loops()[3]
        i = np.searchsorted(grid,x)-1
        self.at = eye,np.where(top,8+layer,9+layer-3),i
        self.mix = ((x-grid[i])/(grid[i+1]-grid[i])).astype("f4")[:,None]
        guide = detail("lashes")
        at = np.rint(np.where(eye==0,u,1-u)*16+1).astype(int)
        self.guide = guide[6*eye+layer,at][:,[0,-1]]
        self.angle = self.tilt(p)
        # A circular arc with a little outward sweep. A few neighbours meet at the tip.
        t = np.linspace(0,1,19)[None]
        length = (rng.uniform(.68,1.05,n)*(.58+.42*np.sin(u*2.65))*np.where(top,.91,.52))[:,None]
        turn = (rng.uniform(.74,1.23,n)*np.where(top,1,-.71))[:,None]
        start = (rng.normal(0,.12,n)+np.where(top,-.29+.085*layer,-.41))[:,None]
        along = (np.where(eye,-1,1)*(.55*u-.12+rng.normal(0,.105,n)))[:,None]
        path = xyz(along*t,(np.sin(start)-np.sin(start+turn*t))/turn,(np.cos(start)-np.cos(start+turn*t))/turn)*length[:,:,None]
        root = self.roots(surface)
        self.paired = 2*np.flatnonzero((rng.random(n//2)<.09)&(row[::2]==row[1::2]))
        self.path = path.astype("f4")
        self.u = t.astype("f4")[:,:,None]
        self.touch(path,root)
        dye = shades(tone*np.where(top,.36,.71)[:,None],n,rng,.42)[:,None]*(.72+.88*t[:,:,None]**3)
        width = rng.uniform(.005,.009,n)*np.where(top,1,.75)
        self.f = ribbons(root[:,None]+path,width,dye,taper=(1,.94,.78,.46,.035))
        self.rest = (self.f.positions*100).reshape(-1,2,3).mean(1)
        self.tangent = self.f.normals

    def touch(self,path,root):
        i = self.paired
        share = (root[i+1]-root[i])[:,None]*self.u
        path[i] = .5*(path[i]+path[i+1]+share)
        path[i+1] = path[i]-share

    def roots(self,surface):
        eye,row,i = self.at
        return surface[self.at]*(1-self.mix)+surface[eye,row,i+1]*self.mix

    def tilt(self,p):
        y,z = (p[self.guide[:,1]]-p[self.guide[:,0]])[:,1:].T
        return np.arctan2(z,-y)

    def move(self,p,surface):
        angle = (self.tilt(p)-self.angle)[:,None]
        c,s = np.cos(angle),np.sin(angle)
        x,y,z = np.moveaxis(self.path,2,0)
        path = xyz(x,y*c+z*s,z*c-y*s)
        root = self.roots(surface)
        self.touch(path,root)
        tangent = norm(np.gradient(path,axis=1)).reshape(-1,3).repeat(2,0)
        path += root[:,None]
        return (path.reshape(-1,3)-self.rest).repeat(2,0),tangent-self.tangent


def fringe(p,w,m,j,add,surface=None):
    from scipy.sparse import csr_matrix
    from .head import detail
    rng = np.random.default_rng(w["seed"])
    front,patch = forehead()
    count,u = (410,76)[j],np.linspace(0,1,6)
    sign = rng.choice([-1,1],count)
    a = rng.uniform(1.13,4.72,count)
    along = a[:,None]+rng.uniform(.6,.99,(count,1))*u
    thick = rng.normal(0,.14,(count,1))*np.clip(m["brow"],.45,1.8)
    z = brow(along,m)+thick*(1.53-.23*along)+(.27-.07*a[:,None]+rng.normal(0,.074,(count,1)))*u
    line = np.stack((sign[:,None]*along,z+EYES),2).reshape(-1,2)
    # Carry every point of a strand on its triangle, including when the brow lifts.
    i = patch.find_simplex(line)
    i[i<0] = patch.find_simplex(np.clip(line[i<0],[-4,EYES+1],[4,EYES+3]))
    tri = patch.transform[i]
    uv = np.einsum("nij,nj->ni",tri[:,:2],line-tri[:,2])
    ids = front[patch.simplices[i]]
    weights = np.maximum(0,np.column_stack((uv,1-uv.sum(1))))
    weights /= weights.sum(1,keepdims=True)
    if surface is None:
        guide = detail("lashes")
        row = rng.integers(0,len(guide),count)
        v = (np.arange(count)+rng.random(count))*16/count+1
        a,c = guide[row,v.astype(int)],guide[row,v.astype(int)+1]
        # Let the lid steer both ends through a blink. Bow the shaft out of the eye.
        top = (row%6<3)[:,None]
        tip = u*rng.uniform(.48,.96,(count,1))*np.where(top,1,.48)
        end = np.where(v%1<.5,a[:,-1],c[:,-1])
        ids = np.vstack((ids,np.repeat(np.column_stack((a[:,0],c[:,0],end)),6,0)))
        side = (1-tip)*(v[:,None]%1)
        weights = np.vstack((weights,np.stack((1-tip-side,side,tip),2).reshape(-1,3)))
    M = csr_matrix((weights.ravel().astype("f4"),ids.ravel(),np.arange(len(ids)+1)*3),shape=(len(ids),len(p)))
    path = (M@p).reshape(-1,6,3)
    path[:count,:,1] -= .014+.026*np.sin(u*np.pi)
    if surface is None:
        path[count:] += (p[c[:,-1]]-p[a[:,-1]])[:,None]*((v%1-(v%1>=.5))[:,None]*tip)[:,:,None]
        path[count:,:,1] -= .026+.39*u*(1-u)
        path[count:,:,2] += top*u*(.34*u-.17)
    tone = np.minimum([.19,.16,.14],w["hair"]["tone"])*.76+.19*pigment(w["skin"]["color"])
    dye = tone[None]*rng.uniform(.64,1.18,(len(path),1))
    if surface is None:
        dye[count:] *= np.where(top,.24,.68)
        width = np.repeat([.012,.008],count)*(1+j*.5)
    else: width = .012
    f = ribbons(path,width,dye)
    f.normals = norm(f.normals+rng.normal(0,.11,(len(path),3)).repeat(12,0)).astype('f4')
    if surface is None:
        add(f.positions*100,f.corners,f.surface[:,:3],2,-11.4,f.surface[:,3:5],f.normals)
        return M,None
    lashes = Lashes(p,surface,rng,tone)
    g = lashes.f
    del lashes.f
    look = np.vstack((f.surface,g.surface))
    add(np.vstack((f.positions*100,g.positions*100)),np.r_[f.corners,g.corners+len(f.positions)],look[:,:3],2,-11.4,look[:,3:5],np.vstack((f.normals,g.normals)))
    return M,lashes


def line(q,h):
    """How far inside this person's hairline points of the head are. It is never one clean curve."""
    x,y,z = q.T
    rough = .22*np.sin(1.3*x+y+.8*z)*np.sin(2.3*y-1.1*x+z)+.16*np.sin(5*y-4*x+1.7*z)*np.sin(2.9*x+3.1*z)
    back = retreat(q,h.get("hairline",0),h.get("recession",0))
    e = above_line(q)-back
    if "_ears" in h:
        # A sideburn is narrow even on a wide head. Measure across it, not up
        # from a height at one angle, and feather it over a shorter distance.
        front,rear,top = h["_ears"][(x<0).astype(int)].T
        u,v = y-front,z-top
        side = smooth_(-4.8,-2.4,u)*smooth_(2.8,.5,y-rear)*smooth_(7,4,z)
        temple = u+2.05+.3*v+.35*smooth_(1,3,v)
        low = np.maximum(v+1.35,np.minimum(y-rear+1,z+3.4+.9*(y-rear)))
        rim = np.maximum(np.maximum(-u,y-rear),v)
        edge = np.minimum(temple,low)
        e += side*(np.minimum(2.3*edge-back,3*rim-1.65)-e)
    return e+rough


def cheek(q):
    """How far in cm inside the edge of a beard places on the face are, in the head's own frame. Like a hairline it is never one clean curve."""
    x,y,z = q.T
    a = np.degrees(np.arctan2(np.abs(x),-y-.5))
    rough = .25*np.sin(2.1*x+1.3*z)*np.sin(1.7*y-1.1*z)+.15*np.sin(4.3*z-3.1*y)*np.sin(3.7*x+y)
    # Between nose and lip there is little room, so there it is thick sooner.
    top = (np.interp(a,CHIN[:,0],CHIN[:,1])-z)*(1+2*smooth_(30,14,a))-.6
    side = .13*np.where(z<-9.5,62-a,84-a)
    lips = np.where(y<-6,12*(np.hypot(x/2.55,(z+6.7)/1.12)-1.08),9)       # right beside them it is thick
    return np.minimum(np.minimum(top,z+12+.05*a)+rough,np.minimum(side,lips))


def bends(length):
    """How many points a hair of a beard is drawn with."""
    return 6 if length<.6 else 8 if length<3 else 12


def beard(clay,mesh,color,o=(0,0,EYES),*,length=.12,count=26000,seed=9,moustache=None,grey=0,width=.015,each=True):
    rng = np.random.default_rng(seed)
    own = 1 if each else .35                                               # how much of a mind of its own a hair has, where one is drawn for many together
    r,n = scatter(mesh,count,rng,lambda p: cheek(p-o)>-1.3)
    x,y,z = (r-o).T
    upper = smooth_(-6.8,-5.9,z)*smooth_(3,1.85,abs(x))
    size = length+upper*((min(length,2.3) if moustache is None else moustache)-length)
    much,thick,long = edged(cheek(r-o))
    keep = (rng.random(len(r))<much)&(size>.005)
    r,n,thick,size = r[keep],n[keep],thick[keep],(size*(.25+.75*long))[keep,None,None]
    u = np.linspace(0,1,bends(max(length,moustache or 0)))[None,:,None]
    way = xyz(upper*np.tanh(x*3)*1.45-.24*x*(1-upper),.1,-1)[keep]
    way = norm(way-.82*n*(n*way).sum(1,keepdims=True)+rng.normal(0,.19*own,r.shape))
    run = size*rng.uniform(.87-.3*own,.87+.3*own,size.shape)*u
    path = r[:,None]+way[:,None]*run+n[:,None]*(1-np.exp(-run))*(1.2-.56*u)
    path += np.cross(n,way)[:,None]*np.sin(run*3.7)*.11*u
    ink = color+(np.array([.38,.36,.33])-color)*(rng.random((len(r),1))<grey if each else grey)
    return ribbons(path,width*thick*rng.uniform(.8,1.25,len(r)),shades(ink,len(r),rng,.16*own)[:,None]*(.57+.57*u),finish=-11.4)


def clearance(w):
    return min((g["trim"] for g in w["wear"] if "trim" in g),default=None)


def under(p,trim,o=(0,0,EYES)):
    """Press hair inside the brim, in head coordinates."""
    if trim is not None:
        p[...,:2] *= 1-.21*smooth_(o[2]+trim-1,o[2]+trim+2,p[...,2:3])
        rad = np.hypot(p[...,0]/8.7,(p[...,1]-o[1]-.8)/10.6)[...,None]
        p[...,:2] *= np.maximum(1,rad)**-smooth_(o[2]+trim-6,o[2]+trim-.5,p[...,2:3])
        p[...,2] = np.minimum(p[...,2],o[2]+trim)
    return p


EAR = .01*(EYES-4)


def hanging(z,u):
    """Share of a turn taken from the chest. Even at the nape the root belongs to the head."""
    return smooth_(EAR,EAR-.09,z)*smooth_(0,.5,u)       # coreHair


def grows(w):
    h = w["hair"]
    return clearance(w)!=0 and min(h.get("density",1),h.get("thickness",1))>0 and bool(
        h.get("length",8) or h.get("bun") or h.get("tie") or h.get("locks") or h.get("guides"))


def loose_length(w):
    """Centimetres left to fall, after gathering the hair."""
    if not grows(w): return 0
    h = w["hair"]
    length = h.get("length",8)
    held = ties(h,length)
    free = 0 if any(q.get("take","all") in (None,"all") for q in held) else length
    drawn = [np.linalg.norm(np.diff(np.asarray(line)[:,:3],axis=0),axis=1).sum()
             for kind in ("guides","locks") for line in h.get(kind,()) if len(line)>1]
    return max([free,*drawn]+[q.get("length",length) for q in held if q.get("end","fall")=="fall"])


class Worn(Figure):
    """The chest in head coordinates. Only callers looking at vertices need a copy off the card."""
    def __init__(self, hair, pose, under=None):
        self.pose,self.under = pose,under
        self.hair_rest = hair
        self.surface,self.corners,self.alive = hair.surface,hair.corners,hair.alive

    @classmethod
    def between(cls, hair, head, chest, gust=(0,0,0), wave=None, under=None):
        """`under` gives what it hangs over at this moment, as Ground.now(), once somebody draws it."""
        pose = np.zeros((6,4),"f4")
        pose[:3] = np.linalg.solve(head[:,:3],chest-head)
        pose[3] = (*gust,EAR)
        if wave is not None: pose[4:] = wave
        return cls(hair,pose,under and cache(under))

    def finer(self, hair):
        return Worn(hair,self.pose,self.under)

    @cached_property
    def ground(self):
        if self.under is None: return
        # Before the map goes the way from the head to the chest at rest, and which way its back is from here.
        turn = np.eye(3)+self.pose[:3,:3]
        back = np.linalg.inv(turn)
        return np.concatenate((np.c_[back,-back@self.pose[:3,3]].ravel(),turn[:,1],[0],self.under())).astype("f4")

    def bounds(self):
        box,g = self.hair_rest.box,self.pose
        both = np.vstack((box,box+box@g[:3,:3].T+g[:3,3]))
        gust,wave = g[3,:3],g[4,:3]
        both = np.vstack((both,both+gust-wave,both+gust+wave) if wave.any() else (both,both+gust))
        return both if self.under is None else np.vstack((both-.08,both+.08))

    @property
    def unmoved(self):
        return self.under is None and not self.pose[3,:3].any() and not self.pose[4,:3].any() and (
            not self.pose[:3].any() or self.hair_rest.box[:,2].min()>=EAR)

    @cached_property
    def weight(self):
        return hanging(self.hair_rest.positions[:,2:],self.surface[:,3:4])

    @cached_property
    def swung(self):
        """Where the head, the chest and the wind take it."""
        p,g = self.hair_rest.positions,self.pose
        if self.unmoved: return p
        at = p@g[:3,:3].T
        at += g[:3,3]
        at *= self.weight
        at += p
        gust = g[3,:3]
        if g[4,:3].any():
            gust = gust+np.sin(at@g[5,:3,None]+g[5,3])*g[4,:3]
        if gust.any(): at += self.surface[:,3:4]**2*gust
        return at

    @cached_property
    def positions(self):
        return self.swung if self.under is None else self.swung+self.rise(self.swung,self.hair_rest.positions[:,2])

    def rise(self, at, height):
        """How far hair that hangs at `at`, and at rest at `height`, is moved so that it lies on what is under it. What is close to
        that goes along, what hangs further out stays, and none passes another. As hairRise in Core.metal."""
        move = np.zeros_like(at)
        some = np.flatnonzero(height<EAR)
        back,g = self.ground[:12].reshape(3,4),self.ground[16:]
        q = 100*(at[some]@back[:,:3].T+back[:,3])-np.float32([0,0,EYES])
        size,y = g[4:6].astype(int),q[:,1]
        place = (q[:,::2]-g[:2])*g[2]
        near = np.rint(place).astype(int)
        f = place-near
        share = .5*(.5-f)**2,.75-f*f,.5*(.5+f)**2
        cells = g[8:].view("c8")                                          # both numbers of a cell in one
        rows,columns = ([np.clip(near[:,k]+i,0,size[k]-1) for i in (-1,0,1)] for k in (0,1))
        over = 0
        for r,u in zip(rows,share):
            r = (r+(y>1.5)*size[0])*size[1]
            over = over+u[:,0]*sum(w[:,1]*cells.take(r+c) for c,w in zip(columns,share))
        out,more = over.real,over.imag
        side = np.where(y>1.5,1,-1).astype("f4")
        h = side*y-out
        h = np.where(h<.3,.3*np.exp((np.minimum(h,.3)-.3)/.3),h)
        to = out+h+more*np.exp(-h/np.maximum(3,1.5*abs(more)))
        move[some] = (.01*side*(to-side*y)*smooth_(0,3,abs(y-1.5))*smooth_(EAR,EAR-.09,height[some]))[:,None]*self.ground[12:15]
        return move

    def direction(self, n):
        if self.unmoved: return norm(n)
        d = n@self.pose[:3,:3].T
        d *= self.weight
        d += n
        return norm(d)

    def tip(self, turn, shift):
        """Lowest point of a single person's hair. Project only heights until we know which one."""
        p,g = self.hair_rest.positions,self.pose
        up = turn[2]
        change,lift,wind = up@g[:3,:3],up@g[:3,3],up@g[3,:3]
        low,bends = np.inf,change.any() or lift
        for start in range(0,len(p),65536):
            take = slice(start,start+65536)
            q,u = p[take],self.surface[take,3]
            z = q@up
            if bends: z += hanging(q[:,2],u)*(q@change+lift)
            if wind: z += u*u*wind
            i = z.argmin()
            if z[i]<low: low,best = z[i],start+i
        q,u = p[best],self.surface[best,3]
        at = q+hanging(q[2],u)*(g[:3,:3]@q+g[:3,3])+u*u*g[3,:3]
        if self.under: at = at+self.rise(at[None],q[2:])[0]
        return turn@at+shift

    @cached_property
    def normals(self):
        n = self.direction(self.hair_rest.normals)
        if self.under is None: return n
        z = self.hair_rest.positions[:,2]
        return norm(n+(self.rise(self.swung+.005*n,z)-self.rise(self.swung,z))/.005)

    @cached_property
    def out(self):
        return self.direction(self.hair_rest.out)


def comb(w,m,j):
    """Grow from the measured head after face(w,m,j,add). Return the head bone's mesh or None."""
    from .head import ears,kit
    h,v = w["hair"],m["_vault"]
    trim = clearance(w)
    if not grows(w): return
    mesh = v,normals(v,kit()[2][:22288]),None,kit()[2][:22288]
    # What nobody said follows from who it is, near and far alike: where the part is, how open the forehead, and a fringe on one in eight.
    dice = np.random.default_rng(crc32(json.dumps([w["age"],round(w["height"],3),w["male"],h["length"],h.get("curl")]).encode())).random(5)
    old = float(np.clip((w["age"]-25)/45,0,1))
    fringe = dice[0]<.125 and not any(k in h for k in ("fringe","part","sweep","recession","hairline","rows","bun","ponytail")) and not h.get("braid") and h["length"]>5
    own = dict(loose_part=.4,sweep=.1,recession=-1.1) if fringe else dict(
        loose_part=float(np.select([dice[1]<.4,dice[1]<.75],[-3.2+dice[2],2.2+dice[2]],.8*dice[2]-.4)),sweep=swept(h,.35+.6*float(dice[3])),
        hairline=.55,recession=.45+.35*float(dice[4])+(w["male"]>.5)*old*1.5*float(dice[2]))
    h = own|h|dict(_ears=ears(v))
    if "ink" not in h: h = dict(h,ink=[1,1,1],tone=[1,1,1],grey=0)     # the crowd dyes it per person
    f = hair(None,mesh,h["ink"],seed=w["seed"],j=j,trim=trim,body=m.get("_drape"),skin=pigment(w["skin"]["color"]) if "ink" in w["hair"] else None,**{k:v for k,v in h.items() if k!="color"})
    if f is not None:
        f.wind = w.get("wind",[0,0])
        f.loose = min(1,loose_length(w)/48)
        # The two turns of this box enclose every blend, without reading the strands again.
        lo,hi = f.positions.min(0),f.positions.max(0)
        f.box = np.where(np.arange(8)[:,None]&[1,2,4],lo,hi)
    return f


def rooted(mesh,h,o,seed,count,stands=1.):
    """The first `count` roots of a head, the ways out there, how far inside the hairline each is, and into how many hairs what is
    drawn there is split. One line drawn may stand for `stands` hairs where hair is thick. At the edge every hair is seen by itself."""
    def some(many):
        r,n = scatter(mesh,many,np.random.default_rng([seed,1]),lambda v: (line(v-o,h)>-1)&(v[:,2]>o[2]-9),
                      "No room for roots. Reduce hairline or recession in cm, or use hair=0" if h.get("hairline") or h.get("recession") else BARE)
        e = line(r-o,h)
        split = 1+(stands-1)*smooth_(4.5,1,e)
        return r,n,e,split,edged(e)[0]*split/stands
    # A few tell how many it takes. The first are the same however many there are.
    r,n,e,split,share = some(min(ROOTS,int(1.05*count/some(2000)[-1].mean())+500))
    keep = np.flatnonzero(np.random.default_rng([seed,2]).random(len(r))<share)[:count]
    return r[keep],n[keep],e[keep],split[keep]


def natural(ink):
    """The dye of one hair for the colour a whole head shall have. Light that passes many hairs takes the dye of each, so
    brown would turn red and blond yellow."""
    ink = np.clip(np.asarray(ink,float),.0005,.95)
    k = .62 if ink[0]>=ink[1]>=ink[2] else .88
    return ink**k*(ink.sum()/(ink**k).sum())


ROOTS = 150000                                                            # a head has these, and shows the first so many of them


def breadth(many):
    """How wide in cm a hair is drawn when a head has so many of them."""
    return .0092*(60000/many)**.7


WIDE = .13                                                                # cm, a pixel and a half where the hairs further away are seen nearest


def hair(clay,mesh,color,o=(0,0,EYES),*,locks=(),guides=(),sheets=(),streaks=0,count=None,width=None,seed=3,over=("skin",),j=0,trim=None,body=None,**h):
    """Hair on a head, near (j=0) as single hairs, further away (1) as fewer of the same, each for those around it, and from far (2, 3) as
    one closed body. What somebody drew by hand, as guides, sheets and locks, is taken as it is drawn."""
    o = np.asarray(o,float)
    h = dict(length=8,loose_part=-1.9,volume=1,sweep=swept(h,.45),clump=.55,blunt=0,loose=1,wet=0)|h
    if h["length"]<0 or count and count*48>ROOM:
        from .schema import Problem
        raise Problem("who.hair",f"Give positive lengths and stay within {ROOM//48} hairs, for example {{length:30,curl:.6}}")
    if min(h.get("thickness",1),h.get("density",1))<=0: return
    grown = (h["length"]>0 or bool(h.get("bun") or h.get("tie"))) and not guides
    drawn = np.random.default_rng([seed,17])
    ropes,K,rows = (),48 if guides else 26,[]                              # each row: paths, how wide, which lock, how light
    if grown or j:
        near = mesh[0][:,2]>mesh[0][:,2].max()-h["length"]-32              # the whole body may be under it
        head = Head(mesh[0][near],mesh[1][near],o,h.get("_ears"))
    if grown:
        inner = lambda q: line(q-o,h)
        cut,ropes,*_ = plan(h,head,mesh[0][:1],np.ones(1),inner,seed)
        full = points(cut,ropes)
        # A rope needs samples both before and after the tie. Spend the same points on fewer roots.
        K = (full,points(cut,ropes,.5,.8),min(full,21 if ropes else 14),min(full,18 if ropes else 12))[j]
        near,heavy = min(count or 90000,.92*POINTS/full),h.get("thickness",1)*h.get("density",1)
    elif guides:
        r,n,edge,_ = rooted(mesh,h,o,seed,count or 7600)
        p,w,tone = guided(guides,r,drawn,wave=h.get("wave",.5),loose=h["loose"],points=K)
        rows.append((p,w*(.3+.7*smooth_(-.58,.8,edge)),np.arange(len(p)),tone))
    if locks:
        each = int((count or 7600)*.07)+1
        if grown: each = min(each,int(.3*POINTS/K/len(locks))+1)           # beside grown hair all of them share half of what one head may have
        p,w = locked(locks,drawn,count=each,points=K)
        rows.append((p,w,np.zeros(len(p),int),np.ones(len(p))))
    for q in sheets:
        p,w,dye = sheet(q,drawn,points=K)
        rows.append((p,w,np.zeros(len(p),int),dye*q.get("tone",1)))
    # Further away one stands for several, together as wide as they are less what lies on one another.
    broad = width or (breadth(near)*heavy if grown else min(.075,.011*(56000/(count or 7600))**.82))
    one = max(1,WIDE/(.75*broad)) if j==1 else 1
    if one>1: rows = [tuple(k[some] for k in row) for row in rows for some in [drawn.permutation(len(row[0]))[:int(np.ceil(len(row[0])/one))]]]
    if grown:                                                              # which gets the rest
        bearded = 10000*bool(h.get("beard") and not j)
        room = int(max((POINTS-8*bearded)/K-sum(len(p) for p,*_ in rows),.5*POINTS/K))
        fuzz,short = min(5000,room//4,count or 5000) if not j else 0,K if clay else 7    # short ones at the edge and their points, as many as the others have where bones move them
        many = int(min(count or 90000-fuzz-bearded,.92*room-fuzz*short/K if not j else near/one if j<2 else min(2400,30000//K)))
        r,n,edge,split = rooted(mesh,h,o,seed,many,1 if j else np.clip(breadth(many)*heavy/.0085,1,5))
        cut,ropes,fringe,bare = plan(h,head,r,edge,inner,seed)
        if bare.any():
            r,n,edge,split = r[~bare],n[~bare],edge[~bare],split[~bare]
            ropes,fringe = [replace(k,take=k.take[~bare]) for k in ropes],fringe and (fringe[0],fringe[1][~bare])
        if j:                                                              # a bend too fine for so few points is left out, and the hair as short as it made it
            wave = cut.wave*(j<2)*smooth_(2.5,5,(K-1)*cut.pitch/max(cut.length,1))
            cut = replace(cut,length=cut.length*shrunk(cut)/shrunk(replace(cut,wave=wave)),wave=wave)
        p,w,own = grow(head,r,n,edge,cut,ropes,fringe,seed=seed,K=K,guides=2400 if j<2 else 700,body=body or (None if clay else shoulders(o)))
        rest = body
        if rest is None and "_ears" in h:
            rest = Temples(head.p-o)
            rest.over_ears(p[:,1:],o)
        rows.insert(0,(p,w/split,own,np.ones(len(r))))
    if not sum(len(p) for p,*_ in rows): return
    path,fine,own,tone = (np.concatenate(k) for k in zip(*rows))
    if j==1: broad *= .75*one
    elif grown and not width: broad = breadth((1/split).sum())*heavy
    path = under(path,trim,o)
    if clay: path = clear(clay,path,.035,over)
    N,dice = len(path),chance(seed,"dye")
    # A hair shows its dye once, a head of hair many times over.
    dye = np.clip(np.asarray(color,float),.0005,.95)
    dye = natural(dye)
    white = dice.random((N,1))<h.get("grey",0) if not j else h.get("grey",0)      # one that stands for many is as grey as they are together
    ink = dye+(np.array([.5,.47,.42])-dye)*white
    ink = shades(ink,N,dice,.15,.02)*(tone*np.exp(chance(seed,"lock").normal(0,.15,own.max()+1))[own])[:,None]
    if j>1: ink = np.broadcast_to(ink.mean(0),ink.shape).copy()            # so far away it is one colour
    if streaks: ink *= 1+streaks*(streaked(path[:,0,:1])-1)
    step = (.45,.72,1.,1.5)[j]
    own_ink = ink*(1-.48*h["wet"])
    skin = h.get("skin")
    # So fine a hair lets the skin through.
    pale = lambda c,e: c if skin is None else c+(.7*np.asarray(skin)-c)*.35*smooth_(1.6,-.8,e)[:,None]
    finish = -11.45-.35*h["wet"]
    still = np.zeros(N,bool)
    for k in ropes:
        if k.end!="fall": still[:len(k.take)] |= k.take
    if j>1:
        return closed(path,broad*fine,step,own_ink*.8,head,h,o,finish-1,still,ropes,cut if grown else None,body if grown else None)
    # Light that comes from deep in the hair has passed through others and taken their dye.
    bulk = Bulk(path,broad*fine,*((step,max(.6,.75*step)) if j else ()))
    deep = 1-np.exp(-.32*bulk.deep(path))[...,None]
    ink = np.clip(ink,.0005,1)[:,None]**(1+.25*deep)*(1-.72*deep)*(1-.48*h["wet"])*(.7+.3*smooth_(0,.3,np.linspace(0,1,K)))[:,None]
    if grown and not j and skin is not None:
        thin = np.flatnonzero(edge<1.6)
        ink[thin] += (pale(own_ink[thin],edge[thin])-own_ink[thin])[:,None]*np.exp(-np.linalg.norm(path[thin]-r[thin,None],axis=2)/1.5)[...,None]
    wide = broad*fine*dice.uniform(.75,1.25,N)
    if j:                                                                  # where fewer are around one than at the roots, as at the ends or for one that strayed, it is thin
        thick = bulk.at(bulk.near,path)
        wide = wide[:,None]*np.clip(thick/(.6*np.median(thick[:,:K//5])),.1,1)
    f = ribbons(path,wide,ink,taper=(.8,1,1,.85,.25+.45*h["blunt"]))
    if grown and not j:
        # They grow where the others begin, and lone ones ahead of them.
        q,m = scatter(mesh,3*fuzz,dice,lambda v: (abs(line(v-o,h)-.8)<2)&(v[:,2]>o[2]-9))
        e = line(q-o,h)
        some = np.flatnonzero(dice.random(len(q))<smooth_(-1.2,.5,e)*smooth_(2.8,.8,e))[:fuzz]
        p,w = down(rows[0][0],r,q[some],m[some],e[some],cut,seed,short)
        if rest: rest.over_ears(p[:,1:],o)
        p = under(p,trim,o)
        if clay: p = clear(clay,p,.02,over)
        tone_ = shades(dye+(np.array([.5,.47,.42])-dye)*(dice.random((len(p),1))<h.get("grey",0)),len(p),dice,.15,.02)
        tone_ = (pale(tone_,e[some])*(1-.48*h["wet"]))[:,None]*np.linspace(.62,.8,short)[:,None]
        g = ribbons(p,.0085*heavy**.5*w,tone_,taper=(1,1,.8,.5,.1))
        f = Figure(np.vstack((f.positions,g.positions)),np.vstack((f.normals,g.normals)),np.vstack((f.surface,g.surface)),
                   np.concatenate((f.corners,g.corners+len(f.positions))).astype("u4"))
        f.alive,path = 11,(path,p)
    if clay: return f
    q = f.positions*100
    f.surface[:,3] *= np.clip((1.59-f.positions[:,2])/.17,0,1)*.95
    if still.any(): f.surface[:2*N*K,3].reshape(N,-1)[still] = 0         # the short ones at the edge come after them
    f.surface[:,5] = finish
    f.out,f.streak = bulk.out(q).astype("f4"),np.concatenate([combs(p,o) for p in (path if isinstance(path,tuple) else (path,))]).repeat(2,0).astype("f4")
    return f


def combs(path,o):
    """Millimetres across the hair, the same all along one, and down it."""
    x,y,_ = (path[:,0]-o).T
    return np.stack((np.broadcast_to(90*np.arctan2(x,y-3)[:,None],path.shape[:2]),10*path[...,2]),-1).reshape(-1,2)


def across(p,o,part,back):
    """The same for a spot on a closed head of hair, from the way hair lies there: off the part to the sides, down behind the
    crown, and all of it towards the back if it is tied there."""
    x,y,z = (p-o).T
    if back: turn = 90*np.arctan2(abs(x),z+2)
    else:
        x = abs(x-part*smooth_(4,0,y))
        turn = np.where(y>3,90*np.arctan2(x,y-3),45*np.pi+10*(3-y))
    return np.column_stack((turn,10*z)).astype("f4")


def dyed(strength,skin):
    """A crowd vertex takes its hair dye from the wearer. Pack the skin showing through it in the spare channel."""
    rgb = np.rint(255*np.sqrt(np.clip(skin,0,1)))
    return np.column_stack((np.full(len(skin),-4),strength,-(rgb@[65536,256,1])))


def shell(path,width,step,body,o,head=None):
    """Use the density to join neighbouring locks, then fit the surface to the outer fibres."""
    bulk = Bulk(path,width,step,.7*step)
    level = .28*np.median(bulk.at(bulk.near,path if head is None else path[:,:3]))
    if body: body.fill(bulk,level,o)
    p,t = bulk.skin(level)
    p = eased(p,t,2)
    if head:
        off,out = head.feel(p)
        hidden = off<0
        t = t[~hidden[t].all(1)]
    whole = connected_components(coo_matrix((np.ones(len(t)*2),(t[:,[0,1]].ravel(),t[:,[1,2]].ravel())),(len(p),len(p))),False)[1][t[:,0]]
    t = t[np.bincount(whole)[whole]>.02*len(t)]
    used,t = np.unique(t,return_inverse=True)
    p = p[used]
    q = path.reshape(-1,3)
    d,i = cKDTree(q).query(p,5)
    w = 1/(d+.2)
    w /= w.sum(1,keepdims=True)
    coat = normals(p,t)
    shift = ((q[i]-p[:,None])*w[...,None]).sum(1)+.15*coat
    if head:
        # The last ring must still end under the skin.
        shift[hidden[used]] = 0
    fitted = eased(p+shift,t,1)
    if head:
        out = out[used]
        off = off[used]+(out*(fitted-p)).sum(1)
        return fitted,t,i,w,bulk.at(bulk.wide,fitted-.5*coat),off,out
    return fitted,t,i


def closed(path,width,step,ink,head,h,o,finish,still,ropes,cut,body):
    """A head of hair as one body, wherever it is thick enough, with the way it lies and the colour it has there."""
    back = bool(ropes) and np.mean(np.any([k.take for k in ropes],0))>.6
    # Keep a knot distinct from the head even when the two touch.
    tails = []
    loose = path
    K = path.shape[1]
    for k in ropes:
        if k.knot is None: continue
        start,held = k.knot
        rows = np.flatnonzero(k.take)[held]
        if not len(rows): continue
        if not tails: loose = path.copy()
        loose[rows,start:] = path[rows,start,None]
        q,tr,i = shell(path[rows,start:],width[rows],step*(1.35 if k.lay=="loose" else 1.75),body,o)
        tails.append((q,tr,rows[i//(K-start)]*K+start+i%(K-start)))
    p,t,i,w,depth,off,out = shell(loose,width,step*(1.5 if tails else 1.04),body,o,head)
    edge = line(p-out*off[:,None]-o,h)
    near = smooth_(2.2,.9,off)
    # Taper at the skin, leaving a fringe or a lock that fell from above alone.
    reach = (np.linalg.norm(path[i//K,0]-p[:,None],axis=2)*w).sum(1)
    fade = smooth_(3,.15,edge)*smooth_(5,2,reach)*near
    if h.get("fringe"): fade *= smooth_(-4,-1,p[:,1]-o[1])
    fade = eased(fade[:,None],t,1)[:,0]
    # Follow the same dividing lines as the comb.
    part = 0.
    lanes = [k.over for k in ropes if k.over is not None and k.take.any()]
    if lanes:
        away = cKDTree(np.concatenate(lanes)).query(p-out*off[:,None])[0]
        part = near*smooth_(.18,.88,away)
    elif cut and (not back or "part" in h) and not h.get("fringe"):
        _,y,z = (p-o).T
        part = smooth_(1.25,0,abs(beside(p-o,cut)))*smooth_(4,-3,y)*smooth_(5,8,z)*smooth_(1,.6,cut.sweep)*smooth_(.6,4,cut.length)
    sparse = 1-min(1,h.get("density",1)*h.get("thickness",1))
    if cut:
        sink = np.maximum(fade*np.maximum(0,off+.26),part*np.clip(off-.12,0,.58))
        sink = np.maximum(sink,sparse*smooth_(6,2,off)*np.maximum(0,off))
        p -= out*sink[:,None]
        p += .55*near[:,None]*(eased(p,t,1)-p)
    if cut and cut.blunt:
        root = ((i%K)*w).sum(1)/(K-1)
        level = o[2]+cut.level
        p[:,2] += cut.blunt*smooth_(level+2.5,level+.8,p[:,2])*smooth_(.68,.9,root)*(level-p[:,2])
    # The shorter hairs leave some scalp in view even deep inside the hairline.
    bare = (.17 if lanes else .08)*part+.65*fade**1.5+near*.1*np.exp(-16*depth)
    if sparse: bare = np.maximum(bare,smooth_(6,2,off)*sparse)
    coat = norm(normals(p,t)+1.7*near[:,None]*out)
    for q,tr,j in tails:
        coat = np.vstack((coat,normals(q,tr)))
        t = np.vstack((t,tr+len(p)))
        p,i = np.vstack((p,q)),np.vstack((i,j))
        bare = np.r_[bare,np.zeros(len(q))]
    look = np.zeros((len(p),6),"f4")
    look[:,:3] = np.clip(ink[i//K].mean(1),0,.9)
    look[:,3] = (i[:,0]%K)/(K-1)*np.clip((1.59-p[:,2]*.01)/.17,0,1)*.95
    look[still[i[:,0]//K],3] = 0
    look[:,5] = finish
    f = Figure((p*.01).astype("f4"),coat.astype("f4"),look,t.ravel().astype("u4"))
    f.alive,f.bare = 11,np.minimum(bare[:,None],1)
    f.fall = look[:,3:4].copy()         # the distant surface needs both columns for streaks
    f.out,f.streak = f.normals,across(p,o,h.get("part",h["loose_part"]),back)
    f.surface[:,3:5] = f.streak
    return f


def eased(p,t,rounds=3):
    """A coarse surface without its steps."""
    a,b = np.concatenate((t[:,:2],t[:,1:],t[:,[2,0]])).T
    for _ in range(rounds):
        p = .4*p+.6*np.stack([np.bincount(a,c[b],len(p)) for c in p.T],1)/np.maximum(np.bincount(a,minlength=len(p)),1)[:,None]
    return p
