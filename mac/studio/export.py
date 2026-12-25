"""Take something out of Ashen: a file other programs open, that looks and moves the way it does here.

A sculpture or a figure from pictures gets a size other programs like, with its colours and its fine shape in
pictures, its bones, and every move it can do as a clip. A model leaves the way it came. A scene takes everything in it
along, moving as it does. What another program cannot show is said in a sentence."""
from copy import copy
from hashlib import sha256
from itertools import count
import json
import os
from pathlib import Path
import re
import shlex
from time import perf_counter

import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from . import glb, usd
from .glb import TURN, Clip, Piece, Stage, apart, eight, linear, quaternions, srgb
from .lighter import Sheet, edges, facing, thin, told, unit
from .pictures import DARK, MOVIES
from .render import TAKES
from .schema import Problem
from .sculpt import rotate
from .shared import NEW, alone, put, read, slug

HOME = TAKES/"exports"
FORMATS = {"glb": "opens in Blender, Unity, Unreal, Godot, three.js and Windows", "usdz": "opens with a tap on an iPhone and in Quick Look on a Mac"}
WANT, STRANDS, FULL = 100000, 100000, 1 << 62             # triangles of a surface and of its hair, unless somebody asks for others
RATE = 30
AROUND = {"walk": "round", "run": "quick_round", "dance": 1., "hop": .95, "flap": 2*np.pi/5.2, "fly": 2*np.pi/5.2, "sway": 2*np.pi/2.2}      # moves that go round, and how long one round is
ONCE = {"wave": 2.6, "cheer": 2.6, "point": 2.2, "bow": 2.4, "look": 4., "nod": 2.}
# How a surface that lives is lit elsewhere: how rough it is. Ashen has light inside skin, threads in cloth and pores, and files do not.
ROUGH = ((-3.9, .55), (-4.6, .07), (-6.5, .55), (-7.5, .35), (-8.5, .9), (-9.15, .62), (-9.6, .4), (-10.5, .07), (-11.95, .72), (-99, .9))


# ---- surfaces ------------------------------------------------------------------------------------------
def ease(a, b, x): u = np.clip((x-a)/(b-a), 0, 1); return u*u*(3-2*u)


def iris(at, color):
    """The look of an eye at places given in widths of its iris."""
    out = np.linalg.norm(at, axis=1); around = np.arctan2(at[:, 1], at[:, 0])/(2*np.pi) % 1; rng = np.random.default_rng(3)
    line = lambda n: np.interp(around*n, np.arange(n+1), np.r_[(v := rng.random(n)), v[:1]]); strands = .5*line(46)+.3*line(97)+.2*line(170); ring = .5+.03*(line(9)-.5)
    c = color*(1+1.3*(strands-.5))[:, None]; c = c*(1.18-.26*ease(ring-.05, ring+.06, out))[:, None]; c = c+(c*[.4, -.05, -.45]+[.006, .0025, 0])*(.5*(1-ease(ring-.1, ring+.1, out)))[:, None]; c = c*(1-.86*ease(.76, 1., out))[:, None]
    c = .0015+(c-.0015)*ease(.31, .37, out)[:, None]; side = .75*ease(1.45, 2.15, np.abs(at[:, 0]))[:, None]; white = (np.array([.59, .54, .50])*(1-side)+np.array([.60, .37, .31])*side)*(1-np.array([.2, .14, .05])*(1-ease(.98, 1.25, out))[:, None])
    edge = ease(.92, 1.06, out)[:, None]; lid = .7*ease(-.25, .7, at[:, 1]); shade = np.where(edge > .5, .8*(1-lid)[:, None], 1-.6*lid[:, None]); return (c*(1-edge)+white*edge)*shade


def finish(s):
    """Roughness and metal of a surface, from how Ashen would light it."""
    k = s[:, 5]; rough, metal = np.clip(s[:, 3], 0, 1), np.clip(s[:, 4], 0, 1)
    for low, r in ROUGH[::-1]: rough = np.where((k < 0) & (k > low), r, rough)
    return rough, np.where(k < 0, 0, metal)


def small(stage, parts, want, name, unlit=False, roots=None, coat=None):
    """Surfaces as one light mesh under one set of pictures. `parts` are (positions, normals, looks, triangles, bones, weights). `roots` is where hair
    grows and its colour, which goes on what lies under it. `coat` is finer than the points: places, the way they face and their colour."""
    count = np.cumsum([0]+[len(q[0]) for q in parts]); p, n, s, B, W = (np.concatenate([np.asarray(q[k]) for q in parts]) if parts[0][k] is not None else None for k in (0, 1, 2, 4, 5)); f = np.concatenate([np.asarray(q[3]).reshape(-1, 3).astype(np.int64)+c for q, c in zip(parts, count)]); p = np.asarray(p, float)
    area = np.linalg.norm(facing(p, f), axis=1)/6; share = sum(np.bincount(f[:, k], area, len(p)) for k in range(3)); close = np.sqrt(np.maximum(share, 1e-14)); detail = 1/np.clip(close, np.median(close)*.35, np.median(close)*3); eyes = (s[:, 5] < -9.6) & (s[:, 5] > -10.5) | (s[:, 5] < -3.9) & (s[:, 5] > -4.6)
    detail[eyes] = detail.max()*3
    g = thin(p, f, want, weight=(detail/np.median(detail))**2) if len(f) > want else f; light = len(g) < len(f); size = 4096 if len(f) > 60000 else 2048 if len(f) > 6000 else 1024
    sheet = Sheet(p, g, size, detail); src, whole = sheet.source, np.arange(len(sheet.dot)); at, up = sheet.spread(whole, p[src], n[src]); up = unit(up); own = np.searchsorted(count, src[sheet.f[sheet.face][:, 0]], "right")-1; ink, shape = np.empty((len(at), 6), "f4"), np.empty((len(at), 3), "f4")
    for k in range(len(parts)):
        i = np.flatnonzero(own == k); c = slice(count[k], count[k+1])
        if len(i): ink[i], shape[i] = told(p[c], n[c], at[i], up[i], s[c], n[c]) if light else sheet.spread(i, s[src], n[src])
    if coat is not None: ink[:, :3] = told(coat[0], coat[1], at, up, coat[2])[0]
    look = (ink[:, 5] < -9.6) & (ink[:, 5] > -10.5) | (ink[:, 5] < -3.9) & (ink[:, 5] > -4.6); rough, metal = finish(ink); color = ink[:, :3].copy(); color[look] = iris(ink[look, 3:5], color[look]); q = {}
    if roots is not None and len(roots[0]) > 50:
        tree = cKDTree(roots[0]); near = np.median(tree.query(roots[0][::37], 17, workers=-1)[0][:, 16]); bald = np.flatnonzero(tree.query(at, workers=-1, distance_upper_bound=2.2*near)[0] < 2.2*near); d, i = tree.query(at[bald], 16, workers=-1); much = np.where(look[bald], 0, 1-ease(.9*near, 2.2*near, d[:, 15]))[:, None]; color[bald] += (.6*roots[1][i].mean(1)-color[bald])*much; rough[bald] += (.95-rough[bald])*much[:, 0]
    if not unlit:
        if np.ptp(rough) > .02 or np.ptp(metal) > .02: q["finish"] = sheet.filled(eight(np.stack((np.ones(len(rough)), rough, metal), 1)))
        else: q["rough"], q["metal"] = float(rough.mean()), float(metal.mean())
        if light:                                               # the shape the triangles no longer have
            shape = unit(shape); right, = sheet.spread(whole, sheet.right); right = unit(right-up*(right*up).sum(1, keepdims=True)); over = np.cross(up, right); bump = np.stack([(shape*v).sum(1) for v in (right, over, up)], 1); bump[:, 2] = np.maximum(bump[:, 2], .2); q["normal"] = sheet.filled(eight(unit(bump)*.5+.5))
    mat = stage.look(name, base=sheet.filled(eight(srgb(color))), unlit=unlit, **{"rough": 1., "metal": 1. if "finish" in q else 0., **q})
    return Piece((p[src] @ TURN.T).astype("f4"), (n[src] @ TURN.T).astype("f4"), sheet.f, mat, sheet.uv, None, None if B is None else B[src], None if W is None else W[src])


def outside(parts, cell=350, rim=8):
    """Which points of each surface can ever be seen past the others. With few triangles a body comes through its clothes, so what lies
    closed in under them stays away. What shows, and a wide rim of what lies beside it, comes along. `parts` are (positions, normals, triangles)."""
    lo, hi = np.min([p.min(0) for p, *_ in parts], 0), np.max([p.max(0) for p, *_ in parts], 0); size = float((hi-lo).max())/cell; dims = np.ceil((hi-lo)/size).astype(int)+3
    at = lambda p: ((p-lo)/size).astype(int)+1; flat = lambda c: (c[..., 0]*dims[1]+c[..., 1])*dims[2]+c[..., 2]; spots, solid = [], []
    for p, n, f in parts:                                                # one spot for each place and way it faces, and the cells it fills
        c = at(p); _, back = np.unique(flat(c//2)*343+(np.round(n*3)+3).astype(int) @ [49, 7, 1], return_inverse=True); many = np.bincount(back); mean = lambda v: np.stack([np.bincount(back, v[:, k]) for k in range(3)], 1)/many[:, None]; spots.append((mean(p), unit(mean(n)), back))
        full = np.zeros(dims.prod(), bool); c = flat(c); full[c] = True; f = np.asarray(f).reshape(-1, 3); f = p[f[np.abs(p[f[:, 0]]-p[f[:, 1]]).max(1) > .5*size]]; solid.append(full)
        for w in ((0, .5, .5), (.5, .5, 0), (.5, 0, .5), (1/3, 1/3, 1/3)): full[flat(at(np.einsum("ijk,j->ik", f, w)))] = True
    k = np.arange(64)+.5; z = 1-k/32; r = np.sqrt(1-z*z); ways = np.stack((r*np.cos(k*2.39996), r*np.sin(k*2.39996), z), 1); trees = [cKDTree(q[0]) for q in spots]; keep = []
    for i, (p, n, back) in enumerate(spots):
        full = np.any([q for j, q in enumerate(solid) if j != i], 0); clear, under = np.zeros(len(p), int), np.zeros(len(p), bool)
        for j, (q, *_) in enumerate(spots):                              # close under any of them
            if j != i: d, near = trees[j].query(p, distance_upper_bound=2*size, workers=-1); have = np.isfinite(d); under[have] |= ((q[near[have]]-p[have])*n[have]).sum(1) > .1*size
        left = np.flatnonzero(~under)
        for way in ways:                                                 # one stray line of sight between two cells is not enough
            left = left[clear[left] < 3]; go = left[n[left] @ way > .15]
            for far in np.arange(1.5, 40, .4):
                c = at(p[go]+way*far*size); out = ((c < 0) | (c >= dims)).any(1); clear[go[out]] += 1; go = go[~out]; go = go[~full[flat(c[~out])]]
                if not len(go): break
            clear[go] += 1
        shows = clear > 2; keep.append(((cKDTree(p[shows]).query(p, distance_upper_bound=rim*size, workers=-1)[0] <= rim*size) if shows.any() else shows)[back])
    return keep


def worn(F):
    """The coat of a figure from pictures all round it: places closer together than its points, the way they face and their colour. As `coreWorn` in
    Core.metal does it, without what changes with the side one looks from."""
    rest, c = F.rest, F.coat; f = rest.corners.reshape(-1, 3).astype(np.int64); p, n, base = rest.positions, rest.normals, rest.surface[:, :3]; seen = rest.worn.seen; full = c.start.shape[0]; N = len(p)
    _, first = np.unique(np.sort(np.concatenate((f[:, :2], f[:, 1:], f[:, ::2])), 1) @ [N, 1], return_index=True); pairs = np.concatenate((f[:, :2], f[:, 1:], f[:, ::2]))[first]
    mixed = lambda a: np.concatenate((a, a[pairs].mean(1), a[f].mean(1)), dtype="f4"); at, face, ink = mixed(p), unit(mixed(n)), mixed(base); lost = mixed((seen["own"][:, 0, 0] == -127).astype("f4")) > .5; share = mixed(seen["face"]/np.float32(255)); total, much = np.zeros((len(at), 3), "f4"), np.zeros(len(at), "f4"); dim = much.copy(); even = c.even.reshape(full, -1, 4)
    for k in range(full):
        i = np.flatnonzero(share[:, k] > 0)
        if not len(i): continue
        spot = np.concatenate((np.arange(N)[:, None].repeat(3, 1), pairs[:, [0, 1, 1]], f)); own = seen["at"][:, k].astype("f4")/65535*2-.5; there = own[spot[i]]; weight = np.where(i < N, 0, np.where(i < N+len(pairs), 1, 2)); u = np.where((weight == 1)[:, None], (there[:, 0]+there[:, 1])/2, there.mean(1))*c.start[k, 2:]
        light = seen["see"][:, k].astype("f4")/255; w = share[i, k]; shown = np.where(weight == 1, (light[spot[i, 0]]+light[spot[i, 1]])/2, light[spot[i]].mean(1)); a = c.pictures[k]; dots = np.stack([map_coordinates(linear(a[..., b]/255.) if b < 3 else a[..., 3]/255., [u[:, 1]-.5, u[:, 0]-.5], order=1, mode="nearest") for b in range(4)], 1)
        edge = dots[:, 3]*2-1; deep = np.clip(edge*np.abs(edge)*13-.5, 0, even.shape[1]-1); low = np.minimum(deep.astype(int), even.shape[1]-2); lift = even[k, low, :3]+(even[k, low+1, :3]-even[k, low, :3])*(deep-low)[:, None]; total[i] += (w*shown)[:, None]*dots[:, :3]*lift; much[i] += w; dim[i] += w*shown
    coat = total/np.maximum(much, 1e-3)[:, None]; said = ink*(coat.sum(1)/np.maximum(ink.sum(1), 1e-3))[:, None]; coat += (said-coat)*np.clip(4-4*dim/np.maximum(much, 1e-3), 0, 1)[:, None]; return at, face, np.minimum(ink+(coat-ink)*np.where(lost, 0, np.clip(much, 0, 1))[:, None], .97).astype("f4")


def tresses(stage, parts, want, name, wide=2048):
    """Hair as fewer, wider strands. Each one stands for its neighbours and wears their colours side by side, so it still looks as fine.
    `parts` are (positions, along, looks, bones, weights, the body under it as points and normals)."""
    cut, left = [], want; order = sorted(range(len(parts)), key=lambda k: len(parts[k][0]))
    for k in order:                                                      # brows and lashes first, as every one of them counts
        p, _, s, *_ = parts[k]; m = points(s); n, steps = len(p)//m, m//2; more = len(order)-len(cut); fair = left/more if more > 1 else left; rows = steps if n*2*(steps-1) <= fair else min(steps, 9 if np.linalg.norm(np.diff(p[:m:2], axis=0), axis=1).sum() > .08 else 4); lead = min(n, max(1, int(fair/(2*(rows-1))))); left -= lead*2*(rows-1); cut.append((k, m, n, steps, rows, lead))
    out, sheets, high = [], [], 0
    for k, m, n, steps, rows, lead in sorted(cut):
        p, _, s, B, W, body = parts[k]; P, S = p.reshape(n, m, 3).astype(float), s.reshape(n, m, 6); mid = (P[:, ::2]+P[:, 1::2])/2; half = np.abs(S[:, ::2, 4]); row = np.unique(np.round(np.linspace(0, steps-1, rows)).astype(int)); rows = len(row); chosen = np.sort(np.random.default_rng(5).permutation(n)[:lead])
        many = int(np.clip(round(n/lead), 1, 16)) if n > 6 else 1; near = chosen[:, None]
        if many > 1:                                                     # it runs down the middle of them, and a stray hair does not lead
            mark = np.concatenate((mid[:, 0], mid[:, steps//2], mid[:, -1]), 1); tree = cKDTree(mark); far = tree.query(mark, 6, workers=-1)[0][:, 5]; tame = np.flatnonzero(far <= np.quantile(far, .9)); chosen = np.sort(np.random.default_rng(5).permutation(tame)[:lead]); near = tree.query(mark[chosen], many, workers=-1)[1]; lead = len(chosen)
        q = mid[near[:, :5]].mean(1)[:, row]; way = unit(np.gradient(q, axis=1)); out_, deep = outward(q, body, mid); out_ = unit(out_-way*(out_*way).sum(2, keepdims=True)); side = np.cross(way, out_); h = (half[chosen][:, row]*min((n/lead)**.96, 40)*(np.r_[.35, .8, np.ones(rows)][:rows] if many > 1 else 1))[..., None]; round_ = .3*side*(lead < n)
        V = np.stack((q-side*h, q+side*h), 2).reshape(-1, 3); N = unit(np.stack((out_-round_, out_+round_), 2)).reshape(-1, 3); base = np.arange(lead)[:, None]*2*rows+np.arange(rows-1)*2; f = np.stack((base, base+1, base+3, base, base+3, base+2), -1).reshape(-1, 3)
        # Each strand has a few columns of the picture, one for every strand it stands for, from root to tip.
        cols = wide//(many+1); x, y = np.arange(lead) % cols*(many+1), high+np.arange(lead)//cols*(rows+1); high = int(y.max())+rows+1; sheets.append((S[:, ::2, :3][near][:, :, row]*(.45+.55*deep[:, None, :, None]), x, y)); u = np.stack((x+.5, x+many-.5), 1)[:, None].repeat(rows, 1); v = (y[:, None]+np.arange(rows)+.5)[:, :, None].repeat(2, 2)
        pick = (chosen[:, None]*m+row*2)[:, :, None].repeat(2, 2).reshape(-1); out.append((V, N, f, np.stack((u, v), -1).reshape(-1, 2), None if B is None else B[pick], None if W is None else W[pick]))
    tall = int(2**np.ceil(np.log2(max(high, 4)))); picture = np.full((tall, wide, 3), -1.)
    for ink, x, y in sheets:
        many, rows = ink.shape[1:3]
        for j in range(many+1):
            for r in range(rows+1): picture[y+r, x+j] = ink[:, min(j, many-1), min(r, rows-1)]
    bare = picture[..., 0] < 0; picture[bare] = np.median(picture[~bare], 0); mat = stage.look(name, base=eight(srgb(picture)), rough=.85, mirror=.35); count = np.cumsum([0]+[len(q[0]) for q in out]); P, N, uv, B, W = (None if out[0][k] is None else np.concatenate([q[k] for q in out]) for k in (0, 1, 3, 4, 5))
    return Piece((P @ TURN.T).astype("f4"), (N @ TURN.T).astype("f4"), np.concatenate([q[2]+c for q, c in zip(out, count)]), mat, (uv/[wide, tall]).astype("f4"), None, B, W)


def points(s): return (int(np.argmax(s[2::2, 3] == 0))+1)*2 if (s[2::2, 3] == 0).any() else len(s)      # of one strand: two for each step along it


def outward(q, body, mid):
    """Which way is out at places along some strands: off the body where they lie on it, and away from the thick
    of the hair where they hang. Also how open each place is to the light, from 0 deep inside to 1."""
    cell = np.unique(np.round(mid.reshape(-1, 3)[::3]/.004).astype(int), axis=0)*.004; at = q.reshape(-1, 3); tree = cKDTree(cell); cell = np.r_[cell, [[0, 0, 0]]]; mean, far = np.empty_like(at), np.empty(len(at))
    for k in range(0, len(at), 200000): d, i = tree.query(at[k:k+200000], 160, distance_upper_bound=.028, workers=-1); have = np.isfinite(d); mean[k:k+200000] = (cell[i]*have[..., None]).sum(1)/np.maximum(have.sum(1), 1)[:, None]; far[k:k+200000] = np.where(have, d, 0).max(1)
    out = unit(at-mean); deep = ease(.0, .45, np.linalg.norm(at-mean, axis=1)/np.maximum(far, 1e-6))
    if body is not None: p, n = body; d, i = cKDTree(p).query(at, workers=-1); on = np.exp(-(d/.018)**2)[:, None]; out = unit(n[i])*(on+.02)+out*(1-on)
    out = out.reshape(q.shape)
    for _ in range(3): out[:, 1:-1] = .5*out[:, 1:-1]+.25*(out[:, 2:]+out[:, :-2])
    return unit(out), deep.reshape(q.shape[:2])


# ---- bones and moves ---------------------------------------------------------------------------------------
class Rig:
    """The bones of a sculpture or a figure as nodes, and its moves as clips. What hangs loose gets a bone of its own
    beside each one it hangs on, so it swings in other programs too."""

    def __init__(self, stage, bones, up, pose, binds):
        s = self.s = bones; self.stage, self.pose, self.up = stage, pose, up; count = s.start[-1]; self.joints = np.zeros((count, 3)); above = np.full(count, -1); names = [""]*count
        for i in s.order:
            l, a = s.limbs[i], s.start[i]
            for k in range(s.start[i+1]-a): self.joints[a+k] = l.joints[k]; names[a+k] = l.name+(f"_{k}" if k else ""); above[a+k] = a+k-1 if k else s.start[s.up[i]]+s.grown[i] if s.up[i] >= 0 else -1
        loose = np.unique(np.concatenate([np.unique(b["bone"][(b["loose"] > .02)][b["weight"][(b["loose"] > .02)] > 3000]) for b in binds])).astype(int); self.loose = loose; self.above = np.r_[above, loose]; self.joints = np.r_[self.joints, self.joints[loose]]; names += [names[b]+"_swing" for b in loose]; self.swing = np.full(count, -1); self.swing[loose] = count+np.arange(len(loose))
        self.nodes = {}; order = [s.start[i]+k for i in s.order for k in range(s.start[i+1]-s.start[i])]+[count+k for k in range(len(loose))]; M, R = self.locals(*[v[None] for v in self.stands(0.)])
        for b in order: self.nodes[b] = stage.add(names[b], self.nodes[self.above[b]] if self.above[b] >= 0 else up, move=tuple(M[0, b]), turn=tuple(quaternions(R[:, b])[0]))
        self.order = order; binds_ = np.tile(np.eye(4), (len(order), 1, 1)); binds_[:, :3, 3] = -self.joints[order] @ TURN.T; stage.skins.append(([self.nodes[b] for b in order], binds_)); self.skin = len(stage.skins)-1; self.spot = np.argsort(order)

    def held(self, bind):
        """Four bones for every point, those that swing with it among them."""
        w = bind["weight"].astype(float)/65535; l = np.where(bind["loose"] > .02, bind["loose"], 0)[:, None]; s = self.swing[bind["bone"]]; l = np.where(s >= 0, l, 0); b = np.concatenate((bind["bone"].astype(int), np.where(s >= 0, s, 0)), 1); w = np.concatenate((w*(1-l), w*l), 1)
        top = np.argsort(-w, 1, kind="stable")[:, :4]; w = shares(np.take_along_axis(w, top, 1)); b = np.take_along_axis(b, top, 1); return np.where(w > 0, self.spot[b], 0), w

    def stands(self, t, do=(), life=0., pose=None, heading=None, stay=True):
        """Every bone at a time as a turn and a place. A clip that will be played over and over stays on the spot."""
        s = self.s; late = None; pose = pose or self.pose
        if len(self.loose) and (do or isinstance(pose, list)): late, _, R, T = s.trailing(t, do, pose, life, heading); late = late[1]
        else: R, T = s.standing(t, do, pose, life, heading)
        went = np.array([*getattr(s.mover, "went", np.zeros(3))[:2], 0.])*stay; own = np.arange(len(R)); R, T = R.copy(), T-went
        if len(self.loose):
            Q, q = R[self.loose], T[self.loose]
            if late is not None: q = q+late[self.loose, :, 3]; Q = apart(np.concatenate((Q+late[self.loose, :, :3], q[:, :, None]), 2))[1]
            R, T = np.concatenate((R, Q)), np.concatenate((T, q))
        J = self.joints; P = np.einsum("nij,nj->ni", R, J)+T
        if late is not None and len(self.loose): j = J[len(own):]; P[len(own):] = np.einsum("nij,nj->ni", R[self.loose]+late[self.loose, :, :3], j)+T[self.loose]+late[self.loose, :, 3]
        return P @ TURN.T, TURN @ R @ TURN.T

    def locals(self, P, R):
        """Places and turns over time, each on the bone it grows from."""
        a = self.above; top = a < 0; U = np.where(top[None, :, None, None], np.eye(3), R[:, a]); O = np.where(top[None, :, None], 0., P[:, a]); return np.einsum("knji,knj->kni", U, P-O), U.transpose(0, 1, 3, 2) @ R

    def clip(self, move):
        """One move from start to end. What goes round ends where it began."""
        m = self.s.mover; life = 0.
        if move in AROUND:
            long = getattr(m, AROUND[move]) if isinstance(AROUND[move], str) else AROUND[move]; rounds = max(1, round(1.6/long)) if move in ("flap", "fly", "hop") else 1; long *= rounds; first = np.ceil(4/long)*long; times = np.linspace(0, long, max(3, int(np.ceil(long*RATE))+1)); do = [{"move": move}]; at = first+times
        elif move == "idle": long = 8.; times = np.linspace(0, long, int(long*RATE)+1); do = ()
        else: long = ONCE[move]; do = [{"move": move, "from": .1, "to": long-.3}]; times = at = np.linspace(0, long, int(np.ceil(long*RATE))+1)
        P, R = (np.stack(v) for v in zip(*([self.stands(t, (), float(np.sin(np.pi*t/long)**2)**.5) for t in times] if move == "idle" else [self.stands(t, do) for t in at])))
        out = Clip(move, float(long), loop=move in AROUND or move == "idle", speed=round(float({"walk": m.pace, "run": m.dash}[move]), 3) if move in ("walk", "run") else 0.); self.play(out, times, P, R); return out

    def play(self, clip, times, P, R):
        M, L = self.locals(P, R); times = times.astype("f4")
        if clip.loop:                                                    # what is still off where it ends, such as a tail with a beat of its own, is made up along the way
            u = (times/times[-1])[:, None]; M = M+u[..., None]*(M[0]-M[-1]); off = Rotation.from_matrix(L[-1].transpose(0, 2, 1) @ L[0]).as_rotvec(); L = L @ Rotation.from_rotvec((u[..., None]*off).reshape(-1, 3)).as_matrix().reshape(L.shape)
        for b in self.order: node = self.nodes[b]; track(clip, node, times, self.stage.nodes[node], M[:, b], quaternions(L[:, b]))

    def can(self): return [m for m in (self.s.mover.can() if hasattr(self.s, "mover") else []) if m in AROUND or m in ONCE or m == "idle" and hasattr(self.s, "alive")]
    def clips(self): return [self.clip(m) for m in self.can()]


def shares(w):
    """Weights as whole numbers that add up to 65535 at every point."""
    w = w/np.maximum(w.sum(1, keepdims=True), 1e-9); out = np.floor(w*65535+1e-6).astype(int); at = w.argmax(1); out[np.arange(len(w)), at] += 65535-out.sum(1); return out.astype("u2")


def track(clip, node, times, rest, move=None, turn=None, size=None):
    """The rows of a clip for one node, only where it differs from how the node rests."""
    for word, v, still, near in (("move", move, rest.move, 2e-5), ("turn", turn, rest.turn, 2e-5), ("size", size, rest.size, 1e-5)):
        if v is None: continue
        still = np.asarray(still, float); w = np.asarray(v, float); w = w*np.sign((w[0]*still).sum() or 1) if word == "turn" else w
        if np.abs(w-w[0]).max() > near: clip.tracks.append((node, word, times, w.astype("f4")))
        elif np.abs(w[0]-still).max() > near: ends = slice(None, None, max(1, len(times)-1)); clip.tracks.append((node, word, times[ends], w[ends].astype("f4")))      # held from start to end, so the clip stays as long as it is


def instants(c):
    """When to look at a clip of a model: at each of its keys, just before every jump, and between keys that lie far apart. A file holds
    times as short numbers, so these are such numbers already, each one later than the one before."""
    long = float(c.length); at = c.t-c.begin; keys = np.unique(np.clip(np.r_[0, at, long], 0, long)); keys = keys[np.r_[True, np.diff(keys) > 1e-5]]; most = 9000
    if len(keys) > most: keys = np.linspace(0, long, most+1)
    i = np.setdiff1d(np.flatnonzero(np.diff(c.v)), c.start[1:]-1); jump = np.r_[at[i+1][c.mode[i] == 0], at[i][c.mode[i] == 3]]; jump = jump[(jump > 0) & (jump <= long)]+1e-9*(c.begin != 0); after = jump.astype("f4"); after = np.where(after < jump, np.nextafter(after, np.float32(np.inf)), after); before = np.minimum(np.nextafter(after, np.float32(-1)), (jump-1e-4).astype("f4"))
    keys = np.unique(np.r_[keys, before.clip(0), after])                 # every jump stays one, however many there are
    many = np.maximum(1, np.ceil(np.diff(keys)*min(RATE, most/long)-.3)); return np.unique(np.interp(np.arange(many.sum()+1), np.r_[0, np.cumsum(many)], keys).astype("f4")).astype(float)


# ---- what there is to take out ------------------------------------------------------------------------------
class Out:
    """A stage being filled, and what could not come along."""

    def __init__(self, want, move=None): self.stage, self.asked, self.want, self.move, self.left, self.whole = Stage(), want, want or WANT, move, [], 0

    def say(self, text):
        if text not in self.left: self.left.append(text)

    def has(self, clips):
        if self.move and self.move not in clips: raise Problem("move", f"It has the clips {', '.join(clips)}" if clips else "It has no clips")

    def sculpture(self, S, name, up=-1, clips=True):
        """A sculpture in a stage: its skin, eyes and clothes under one picture, and its hair."""
        stage = self.stage; root = stage.add(name, up); rig, tied = None, {}; self.whole += S.triangles
        if S.bones is not None: tied = {n: b for n, (b, _) in S.tied().items()}; rig = Rig(stage, S.bones, root, S.doc.get("pose"), list(tied.values()))
        if clips: self.has(rig.can() if rig else [])
        solid, hair = [], []; host = max((n for n in S.meshes if not S.doc["parts"].get(n, {}).get("grow")), key=lambda n: len(S.meshes[n].positions), default=None)
        for n, m in S.meshes.items():
            B, W = rig.held(tied[n]) if rig else (None, None)
            if S.doc["parts"].get(n, {}).get("grow"): hair.append((m.positions, m.normals, m.surface, B, W, (S.meshes[host].positions, S.meshes[host].normals) if host else None))
            else: solid.append((m.positions, m.normals, m.surface, m.corners, B, W))
        if self.asked != FULL and len(solid) > 1:
            for k, seen in enumerate(outside([(*q[:2], q[3]) for q in solid])):
                if not seen.all(): p, n, s, f, B, W = solid[k]; f = np.asarray(f).reshape(-1, 3); f = f[seen[f].any(1)]; use, f = np.unique(f, return_inverse=True); solid[k] = (p[use], n[use], s[use], f.ravel(), B if B is None else B[use], W if W is None else W[use])
            solid = [q for q in solid if len(q[3])]
        many = sum(len(q[3])//3 for q in solid); locks = sum(len(S.meshes[n].corners)//3 for n in S.meshes if S.doc["parts"].get(n, {}).get("grow")); grown = [q for q in hair if len(q[0]) > 200000]; roots = tuple(np.concatenate([v[k] for v in [(q[0][::points(q[2])], q[2][::points(q[2]), :3]) for q in grown]]) for k in (0, 1)) if grown else None; full = self.asked == FULL; want = self.asked or WANT+(STRANDS if hair else 0); mine = FULL if full else min(locks, max(want//2, want-many)); pieces = []
        if solid: pieces.append(("", small(stage, solid, FULL if full else max(500, want-mine), name, roots=roots)))
        if hair: pieces.append(("_hair", tresses(stage, hair, mine, name+"_hair")))
        for word, q in pieces: stage.add(name+("_body" if rig and not word else word or "_shape"), root, mesh=stage.put(name+word, [q]), skin=rig and rig.skin)
        if rig and clips: stage.clips += rig.clips(); self.say("The move turn only changes the way it faces, so it is not a clip.")
        kinds = {round(float(k)) for q in solid for k in np.unique(np.round(q[2][::97, 5]))}
        if kinds & {-9} and rig: self.say("The light inside its skin and its pores are drawn by Ashen. Elsewhere the skin is a plain surface with the same colors.")
        if hair: self.say(("" if full else "Hair is made of fewer, wider strands with the same colors. ")+"The shine of hair is Ashen's own.")
        if rig and len(rig.loose): self.say("What hangs loose swings on bones of its own instead of a spring.")
        return root, rig

    def figure(self, F, name, up=-1, clips=True):
        """A figure from pictures. It keeps the light of its pictures, so it shows them as they are."""
        stage = self.stage; root = stage.add(name, up)
        if hasattr(F, "coat"): rest, bind, coat = F.rest, F.bind, worn(F)
        else: rest, bind, _ = F.rested(False, False); coat = None
        self.whole += len(rest.corners)//3; rig = Rig(stage, F, root, None, [bind]); clips and self.has(rig.can()); B, W = rig.held(bind); piece = small(stage, [(rest.positions, rest.normals, rest.surface, rest.corners, B, W)], self.want, name, unlit=True, coat=coat)
        stage.add(name+"_body", root, mesh=stage.put(name, [piece]), skin=rig.skin)
        if clips: stage.clips += rig.clips(); self.say("The move turn only changes the way it faces, so it is not a clip.")
        self.say(f"{name} keeps the light of its pictures, so lamps of the other program do not change it.")
        return root, rig

    def model(self, M, name, up=-1, clips=True):
        """A model the way it came: its own nodes, bones, pictures, shapes and clips."""
        if self.asked: self.say("A model leaves with the triangles it came with.")
        stage = self.stage; root = stage.add(name, up); whole = np.eye(4); whole[:3, :3] = TURN; whole = whole @ M.place @ M.axes; self.whole += M.triangles; matrix = lambda A: (lambda t, R, s: dict(move=tuple(t), turn=tuple(quaternions(R[None])[0]), size=tuple(s)))(*apart(A)); needs = any(not q["still"] for q in M.parts)
        T, L, S, rest = M.settings(0, "none"); W = M.tree.stand(T, L, S); above = M.tree.above; own = lambda W: np.where((above < 0)[:, None, None], W, np.linalg.pinv(W[..., above, :, :]) @ W); local = own(W); top = stage.add(name+"_stand", root, **matrix(whole)) if needs else root; spot = {}
        if needs:
            for level in M.tree.levels:
                for i in level: spot[i] = stage.add(M.nodes[i], spot[above[i]] if above[i] >= 0 else top, **matrix(local[i]))
        looks, meshes, skins, shaped = {}, {}, {}, []; hidden = rest[len(M.shapes):]
        for q in M.parts:
            k, i, paint = q["mesh"], q["node"], q["paint"]; put = M.own[i] @ M.arrays[f"instances.{i}"][q["instance"]] if "instance" in q else M.own[i]
            if hidden[i] <= 0: continue
            if paint not in looks: looks[paint] = self.painted(M.meshes[k, paint].paint, f"{name}_{paint}")
            p, n, wrap, corners = M.solids[k]; ink = np.ascontiguousarray(wrap[:, 2]).view("u1").reshape(-1, 4); ink = None if ink.min() == 255 else np.c_[(ink[:, :3]/255)**2.2, ink[:, 3]/255].astype("f4"); uv = np.ascontiguousarray(wrap[:, :2]); joints = weights = None; skin = None; shapes, names = [], []; key = k, paint, q["still"], q["bent"]
            if key not in meshes:
                if q["still"]: m = M.meshes[k, paint]; p, n = m.positions @ TURN.T, m.normals @ TURN.T
                if q["bent"]:
                    if f"{k}.skin" in M.arrays: s = M.arrays[f"{k}.skin"]; ways = s.shape[1]//2; weights = shares(s[:, ways:].astype(float)); joints = np.where(weights > 0, s[:, :ways], 0).astype("u2")
                    if f"{k}.steps" in M.arrays:
                        for c, full, first, count in M.arrays[f"{k}.steps"]: row = M.arrays[f"{k}.looks"][int(first):int(first+count)]; shapes.append((row["at"], row["p"], row["n"])); names.append(M.shapes[int(c)]+("" if full == max(r[1] for r in M.arrays[f"{k}.steps"] if r[0] == c) else f" {full:g}"))
                meshes[key] = stage.put(q["name"], [Piece(np.asarray(p, "f4"), np.asarray(n, "f4"), corners.reshape(-1, 3), looks[paint], uv, ink, joints, weights, shapes)], names)
            if q["bent"] and f"{k}.skin" in M.arrays:
                skin = k, i
                if skin not in skins:
                    names_, binds = [spot[b] for b in M.arrays[f"{k}.bones"]], M.arrays[f"{k}.bind"] @ M.own[i]
                    if M.arrays[f"{k}.skin"][:, :M.arrays[f"{k}.skin"].shape[1]//2].max(initial=0) >= len(names_): names_, binds = names_+[spot[i]], np.concatenate((binds, M.own[i][None]))      # what no bone holds goes with its node
                    stage.skins.append((names_, binds)); skins[skin] = len(stage.skins)-1
                node = stage.add(q["name"], root, mesh=meshes[key], skin=skins[skin])
            elif q["still"]: node = stage.add(q["name"], root, mesh=meshes[key])
            elif np.allclose(put, np.eye(4), atol=1e-6) and stage.nodes[spot[i]].mesh is None: node = spot[i]; stage.nodes[node].mesh = meshes[key]
            else: node = stage.add(q["name"], spot[i], mesh=meshes[key], **matrix(put))
            if q["bent"] and f"{k}.steps" in M.arrays: shaped.append((node, k)); w = self.amounts(M, k, rest); stage.nodes[node].shapes = tuple(w) if w.any() else ()
        play = lambda clip, times, settings: self.played(M, spot, own, shaped, clip, times, settings) if needs else None
        for c in M.clips if clips and needs else (): out = Clip(c.name, float(c.length), loop=False); play(out, instants(c), lambda t, c=c: M.settings(t, [dict(clip=c.name, loop=False)])); out.tracks = out.tracks or [(root, "move", np.float32([0, c.length]), np.zeros((2, 3), "f4"))]; stage.clips.append(out)      # one that holds still is a clip too
        return root, play

    def played(self, M, spot, own, shaped, out, times, settings):
        """Fill a clip with a model as its settings are at some times."""
        now = [settings(t) for t in times]; L = own(np.stack([M.tree.stand(*q[:3]) for q in now])); T, R, S = apart(L); f = times.astype("f4")
        for i, node in spot.items(): track(out, node, f, self.stage.nodes[node], T[:, i], quaternions(R[:, i]), S[:, i])
        rest = np.stack([q[3] for q in now]); shown = rest[:, len(M.shapes):][:, :len(M.nodes)]
        if (np.ptp(shown, axis=0) > 0).any(): self.say("Parts that appear and vanish during a clip stay in sight.")
        for node, k in shaped:
            w = np.zeros((len(times), len(M.arrays[f"{k}.steps"])), "f4"); still = self.stage.nodes[node].shapes or 0
            for a, row in enumerate(rest): w[a] = self.amounts(M, k, row)
            if np.abs(w-still).max(initial=0) > 1e-4: out.tracks.append((node, "shapes", f, w))

    def amounts(self, M, k, rest):
        """How much of each shape of a mesh it wears."""
        steps = M.arrays[f"{k}.steps"]; first = {int(s[2]): j for j, s in enumerate(steps) if s[3]}; w = np.zeros(len(steps), "f4")
        for at, count, much in M.changes(k, rest[:len(M.shapes)]):
            if count: w[first[int(at)]] = much
        return w

    def painted(self, paint, name):
        """The material of a model as other programs name its parts."""
        base, done, normal, shine = paint.pictures; v = [float(x) for x in paint.numbers]; fit = lambda a: a if a is None or max(a.shape) <= 4096 or self.want == FULL else np.asarray(Image.fromarray(a).reduce(int(np.ceil(max(a.shape)/4096)))); q = {}
        if done is not None: q["finish"] = np.ascontiguousarray(fit(done)[..., [2, 0, 1]])
        if done is not None and v[6] > 0:
            shade = q["finish"]
            if v[6] < 1: shade = shade.copy(); shade[..., 0] = 255-v[6]*(255.-shade[..., 0])
            q["shade"] = shade
        if normal is not None: normal = fit(normal)[..., :3]; q["normal"] = normal if v[7] > 0 else np.dstack((normal[..., 0], 255-normal[..., 1], normal[..., 2]))
        if shine is not None: q["shine"] = fit(shine)[..., :3]
        return self.stage.look(name, tuple(v[:4]), v[4], v[5], tuple(v[8:11]), base=fit(base) if base is not None else None, veil=paint.veil, unlit=paint.unlit, cutoff=paint.cutoff if paint.cutoff >= 0 else .5, ways=paint.samplers, **q)


    def scene(self, data, name):
        """Everything in a scene, moving as it does there, and its cameras."""
        from . import dynamics
        from .scene import Shot, pose
        shot = Shot(data); data = shot.data; stage = self.stage; long = data["duration"]; even = np.linspace(0, long, int(np.clip(np.ceil(long*2*RATE), 1, 3600))+1)

        def moments(t):
            """Times as a file holds them, each one once, and everything as it is then."""
            t = np.minimum(np.unique(np.asarray(t, "f4")).astype(float), long); now = [pose(data, float(q)) for q in t]
            for q, p in zip(t, now): dynamics.apply_drops(shot.drops, p, float(q))
            return t, now
        times, now = moments(np.r_[even, [k[0] for keys in data.get("tracks", {}).values() for k in keys]])
        # Other programs take the short way from one turn to the next, so half a turn or more gets moments between, enough for one that eases in and out.
        turns = lambda p: np.array([*(q.get("rotation", (0, 0, 0)) for kind in ("objects", "groups") for q in p.get(kind, {}).values()), *((q.get("roll", 0), 0, 0) for q in (p["camera"], *p.get("views", {}).values()))], float)
        far = np.array([np.abs(b-a).sum(1).max() for a, b in zip(map(turns, now), map(turns, now[1:]))]); wide = np.flatnonzero(far >= 180)
        if len(wide): times, now = moments(np.concatenate([times, *(np.linspace(times[i], times[i+1], int(far[i]//120)+2) for i in wide)]))
        first = now[0]; seen = shot.frame(0)[0].objects; top = stage.add(name); clip = Clip(name, float(long), loop=False); looks, meshes = {}, {}; f = times.astype("f4")
        axes = lambda there, grow=None: (np.array([q.get("position", (0, 0, 0)) for q in there], float) @ TURN.T, quaternions(TURN @ np.array([rotate(*q.get("rotation", ())) for q in there], float) @ TURN.T),
                                         np.array([np.broadcast_to(np.asarray(q.get("scale", 1), float), 3) for q in there] if grow is None else grow)[:, [0, 2, 1]])
        homes = {}

        def above(key):
            """The nodes a thing hangs under: its groups and every copy of them, which parts of one group share."""
            ups, way = [top], ()
            for link in data.get("layout", {}).get(key, ()):
                way += (link if isinstance(link, str) else id(link),)
                if way not in homes:
                    if isinstance(link, str): move, turn, size = axes([p["groups"][link] for p in now]); new = [stage.add(link, up, move=tuple(move[0]), turn=tuple(turn[0]), size=tuple(size[0])) for up in ups]; [track(clip, n, f, stage.nodes[n], move, turn, size) for n in new]
                    else: move, turn = link[1] @ TURN.T, quaternions(TURN @ link[0] @ TURN.T); new = [stage.add(key+"_copy", up, move=tuple(m), turn=tuple(q)) for up in ups for m, q in zip(move, turn)]
                    homes[way] = new
                ups = homes[way]
            return ups
        for k, (key, item) in enumerate(first["objects"].items()):
            shape = item["shape"]; made = shot.meshes[key]; m = first["materials"].get(item["material"], {}); there = [p["objects"][key] for p in now]
            if shape in ("sparks", "smoke", "dust", "spray"): self.say(f"{key} is {shape}, which Ashen makes anew for every picture. It stays here."); continue
            grow = [np.broadcast_to(np.asarray(q.get("scale", 1), float), 3)*(q.get("size", 1) if shape == "text" else 1) for q in there]; move, turn, size = axes(there, grow); ups = above(key); begun, skins, steps, whole = len(stage.nodes), len(stage.skins), len(clip.tracks), self.whole
            node = stage.add(key, ups[0], move=tuple(move[0]), turn=tuple(turn[0]), size=tuple(size[0])); track(clip, node, f, stage.nodes[node], move, turn, size)
            if shape in ("sculpture", "figure"):
                body = shot.sculptures[key] if shape == "sculpture" else made; _, rig = getattr(self, shape)(body, key+"_"+item[shape], node, False); life = item.get("life", body.living if shape == "sculpture" else 1); do = item.get("do") or (); own = item.get("pose")
                if rig and (do or life or own): own = [{**q, "pose": {**(rig.pose or {}), **(q.get("pose") or {})}} for q in own] if isinstance(own, list) else {**(rig.pose or {}), **(own or {})}; rig.play(clip, times, *(np.stack(v) for v in zip(*[rig.stands(float(t), do, life, own, shot.headings.get(key), False) for t in times])))
            elif shape == "model":
                body = shot.models[key]; _, play = self.model(body, key+"_"+item["model"], node, False)
                if play: play(clip, times, self.turned(body, item, there, times))
            elif shape == "place":
                for part, mesh, bright, shift in shot.places[key].at(0., item.get("life", 1), item.get("only"), item.get("without", ()), item.get("blinks")): mesh = still(mesh); look = self.painted(mesh.paint, f"{key}_{part}"); q = stage.looks[look]; q.unlit, q.finish = True, None; q.color = (*(np.array(q.color[:3])*bright), q.color[3]); stage.add(f"{key}_{part}", node, move=tuple(TURN @ np.asarray(shift, float)), mesh=stage.put(f"{key}_{part}", [plain(mesh, look)]))
                self.say(f"{key} is a place from a picture. It comes along as it stands at the start.")
                if shot.places[key].reading.get("flow"): self.say(f"The light that runs along the streaks of {key} is Ashen's own.")
            else:
                mesh = seen[k].mesh; look = item["material"], repr(item.get("glow", 0)) if shape == "picture" else None, id(mesh) if hasattr(mesh, "surface") or shape == "picture" or seen[k].material.transmission else None
                if hasattr(mesh, "surface"): piece = small(stage, [(mesh.positions, mesh.normals, mesh.surface, mesh.corners, None, None)], self.asked or (FULL if shape == "person" else WANT), key)
                else:
                    if look not in looks: looks[look] = self.shown(mesh, seen[k].material, item, key if shape == "picture" else item["material"])
                    piece = plain(mesh, looks[look]) if (id(mesh), look) not in meshes else None
                if (id(mesh), look) not in meshes: meshes[id(mesh), look] = stage.put(key, self.panel(mesh, piece, key) if shape == "picture" else [piece])
                stage.nodes[node].mesh = meshes[id(mesh), look]; self.whole += sum(len(q.f) for q in stage.meshes[meshes[id(mesh), look]][1])
                if shape == "picture" and Path(item["picture"]).suffix.lower() in MOVIES: self.say(f"{key} plays a movie. It keeps the picture it starts with.")
                if any(q.get("glow", 0) != item.get("glow", 0) for q in there): self.say(f"The glow of {key} changes during the scene. It keeps how it starts.")
                if shape == "person": self.say(f"{key} is a person Ashen draws anew for every picture. It comes along as it stands at the start. A sculpture made with --start person has bones and walks.")
                if shape in ("pool", "reeds"): self.say(f"{key} moves with the wind and water of Ashen. It comes along as it is at the start.")
            new = clip.tracks[steps:]; self.whole = whole+(self.whole-whole)*len(ups)
            nodes, skins = slice(begun, len(stage.nodes)), slice(skins, len(stage.skins))
            for up in ups[1:]: clip.tracks += stage.again(nodes, skins, up, new)
            if any(k.startswith(f"materials.{item['material']}.") for k in data.get("tracks", {})): self.say(f"The material {item['material']} changes during the scene. It keeps how it starts.")
        view = {"wide": 16/9, "square": 1., "portrait": 9/16}[data.get("aspect", "wide")]
        for word, get in [("camera", lambda p: p["camera"]), *((v, lambda p, v=v: p["views"][v]) for v in data.get("views", {}))]:
            eye, at, roll = (np.array([get(p).get(k, d) for p in now], float) for k, d in (("eye", 0), ("target", 0), ("roll", 0))); back = unit(eye-at); right = unit(np.cross(np.where(np.abs(back[:, 2:]) > .999, [0, 1., 0], [0, 0, 1.]), back)); over = np.cross(back, right); a = np.radians(roll)[:, None]; R = np.stack((right*np.cos(a)-over*np.sin(a), right*np.sin(a)+over*np.cos(a), back), 2); move, turn = eye @ TURN.T, quaternions(TURN @ R)
            fov = [get(p).get("fov", 45) for p in now]; node = stage.add(word, top, move=tuple(move[0]), turn=tuple(turn[0]), eye={"fov": float(np.radians(fov[0])), "aspect": view}); track(clip, node, f, stage.nodes[node], move, turn)
            if np.ptp(fov) > .01: self.say("The camera zooms. It keeps the zoom it starts with.")
        if data.get("cuts"): self.say("Every view is a camera of its own. Set the cuts between them where you use them.")
        self.say("The sun, the sky and the lamps stay here. Light it where you open it.")
        if clip.tracks: stage.clips.append(clip)

    def turned(self, M, item, there, times):
        """How a model in a scene is set at any time: its clip, the shapes of its face and the joints somebody turned."""
        if item.get("pose"): self.say("Joints of a model that were turned by hand in the scene are back where its clip has them.")
        near = {s.lower(): i for i, s in enumerate(M.shapes)}; at = {float(t): q.get("shapes") or {} for t, q in zip(times, there)}

        def settings(t):
            T, L, S, rest = M.settings(float(t), item.get("clip")); rest = rest.copy()
            for word, v in at[float(t)].items(): rest[near[word.lower()]] = 100*float(v)
            return T, L, S, rest
        return settings

    def panel(self, mesh, piece, name):
        """The front of a panel, and its back and rim, which are dark and do not shine."""
        dark = np.ascontiguousarray(mesh.wrap[:, 2]).view("u4")[piece.f[:, 0]] == DARK
        if not dark.any(): return [piece]
        q = self.stage.looks[piece.look]; back = self.stage.look(name+"_back", (0., 0., 0., 1.), q.rough, q.metal); out = []
        for some, look in ((~dark, piece.look), (dark, back)): own, f = np.unique(piece.f[some], return_inverse=True); out.append(Piece(piece.p[own], piece.n[own], f.reshape(-1, 3), look, None if look == back else piece.uv[own]))
        return out

    def shown(self, mesh, m, item, name):
        """A material of a scene, or a picture on a wall."""
        color = np.array(m.linear_rgb(), float); glow = color*m.emission
        if hasattr(mesh, "paint"):
            look = self.painted(mesh.paint, name); q = self.stage.looks[look]; q.color = (*(np.array(q.color[:3])*color), q.color[3])
            if m.emission: q.glow, q.shine = tuple(glow), q.base[..., :3] if q.base is not None else None
            return look
        if m.brush: self.say("The fine lines of brushed metal are drawn by Ashen. Elsewhere it is smooth metal.")
        thick, tint = 0., color
        if m.transmission:                                               # its colour is what is left of the light after ten centimetres
            p = np.asarray(mesh.positions, float); f = mesh.corners.reshape(-1, 3) if hasattr(mesh, "corners") else np.arange(len(p)).reshape(-1, 3); full = facing(p, f); area = np.linalg.norm(full, axis=1).sum()/2; _, one, at = np.unique(np.round(p/max(np.abs(p).max(), 1e-9)*1e5), axis=0, return_index=True, return_inverse=True); a, b, many, _ = edges(at.reshape(-1)[f], len(one)); p_ = p[one]; rim = np.linalg.norm(p_[a]-p_[b], axis=1)[many == 1].sum()
            sheet = rim**2 > area; thick = float(m.thickness or (.006 if sheet else max(1e-3, abs(np.einsum("ij,ij", p[f[:, 0]], full))/3/max(area, 1e-9)))); color = np.maximum(color, 1e-3)**min(1., thick/.1); thick *= not sheet      # water and ground have no inside
        return self.stage.look(name, (*color, 1.), float(m.roughness*(1-.9*m.reflection)), float(m.metallic), tuple(glow), clear=float(m.transmission), thick=thick, tint=tuple(tint))


def still(mesh):
    """A mesh with its shapes worked in, as it is at this moment."""
    if not hasattr(mesh, "rest"): return mesh
    out = copy(mesh.rest); out.positions, out.normals = mesh.rest.positions.copy(), mesh.rest.normals.copy()
    for first, count, much in mesh.amounts: row = mesh.shapes[first:first+count]; out.positions[row["at"]] += much*row["p"]; out.normals[row["at"]] += much*row["n"]
    return out


def plain(mesh, look):
    """A mesh with one material. Corners that say the same are one point."""
    p, n = mesh.positions, mesh.normals; uv = np.ascontiguousarray(mesh.wrap[:, :2]) if hasattr(mesh, "wrap") else None
    if hasattr(mesh, "corners"): f = np.asarray(mesh.corners).reshape(-1, 3); n = unit(n)
    else: _, one, f = np.unique(np.round(np.c_[p/max(np.abs(p).max(), 1e-9)*1e5, unit(n)*1e3]).astype(int), axis=0, return_index=True, return_inverse=True); p, n, f = p[one], unit(n[one]), f.reshape(-1, 3)
    return Piece((p @ TURN.T).astype("f4"), (n @ TURN.T).astype("f4"), f, look, uv)


# ---- the one command -----------------------------------------------------------------------------------------
def here():
    from . import figures, models, sculpture
    return "Here now: "+(", ".join(sorted({*sculpture.names(), *figures.names(), *models.names()})) or "none")+", and the scenes "+", ".join(scenes())


def scenes():
    from .agent import BUILTINS
    return BUILTINS


def kinds(name):
    """Everything here that goes by a name: what it is, and how to take it into a stage."""
    from . import clay, figures, models, sculpture
    from .agent import load
    out = {}

    def sculpted(o):
        if not clay.LIBRARY.exists(): raise Problem("name", "Exporting a sculpture needs an Apple Silicon Mac, after ./run.sh setup. Models and scenes made of shapes export here")
        o.sculpture(sculpture.load(name), name)
    if name in sculpture.names(): out["sculpture"] = sculpted
    if name in figures.names(): out["figure"] = lambda o: o.figure(figures.load(name), name)
    if name in models.names(): out["model"] = lambda o: o.model(models.load(name), name)
    if name in scenes() or re.fullmatch(r"[0-9a-f]{20}", name): out["scene"] = lambda o: o.scene(load(name), name if name in scenes() else f"scene-{name[:8]}")
    return out


def export(what, format="glb", triangles=None, full=False, move=None, kind=None, way="cli"):
    """Write one thing as a file for other programs. `what` is a name, or a scene as data."""
    from . import places
    from .agent import decode, own_pictures
    from .cloth import LIBRARY
    from .models import stamp
    from .place import AWAY
    begun = perf_counter(); out = Out(FULL if full else triangles, move); name, given = what, what; source = str(Path(what).expanduser().resolve()) if isinstance(what, str) and what.endswith(".json") else what

    def ask(**q):
        if way == "mcp": return {"tool": "ashen_export", "arguments": {"name": given, **q}}
        if way == "call": return {"action": "export", "name": given, **q}
        return " ".join(["./run.sh agent export", shlex.quote(str(given)), *(f"--{k}" if v is True else f"--{k} {v}" for k, v in q.items())])
    if isinstance(what, str) and what.endswith(".json") and way == "cli": name, what = slug(Path(what).stem, "scene"), decode(Path(what).expanduser().read_bytes())
    elif isinstance(what, dict): name = "scene-"+sha256(json.dumps(what, sort_keys=True).encode()).hexdigest()[:8]
    if isinstance(what, dict):
        if way != "cli": own_pictures(what, None)
        chosen, take = "scene", lambda o: o.scene(what, name)
    else:
        found = kinds(name)
        if not found and name in places.names():
            if not LIBRARY.exists() and not (places.folder(name)/"built.json").is_file(): raise Problem("name", f"{name} is a place from a picture. {AWAY}")
            raise Problem("name", f"{name} is a place from a picture. Export a scene with it, such as the revision bring answers with")
        if not found: raise Problem("name", f"Nothing here is called {name}. {here()}")
        if kind and kind not in found: raise Problem("kind", f"{name} is not a {kind} here. It is a {' and a '.join(found)}")
        if len(found) > 1 and not kind: raise Problem("kind", f"{name} is a {' and a '.join(found)} here. Say which one with kind")
        chosen = kind or next(iter(found)); take = found[chosen]
    if TAKES.is_symlink() or HOME.is_symlink(): raise Problem("name", "Use a local, unlinked takes/exports directory")
    take(out); stage = out.stage; clips = {c.name: c for c in stage.clips}; plays = stage.clips
    if not stage.triangles: raise Problem("name", f"Nothing in {name} has a surface another program could show")
    out.has(clips)
    if format == "usdz":
        can = {k: c for k, c in clips.items() if usd.played(stage, c)}; k = move or ("walk" if "walk" in can else next(iter(can), None)); plays = [can[k]] if k in can else []
        if clips and not plays: out.say(f"A .usdz cannot show what moves in {k or name}, so this one keeps still.")
        elif len(can) > 1: out.say(f"A .usdz plays one clip, and this one plays {k}. Choose another with move, or take a .glb, which holds all of them.")
        if any(what == "shapes" for c in stage.clips for _, what, *_ in c.tracks): out.say("A .usdz from here has no shapes to blend, so a face keeps still. A .glb has them.")
        if any(n.eye for n in stage.nodes): out.say("Cameras come along in a .glb only.")
    # A file takes the place of an earlier one only when that is the same thing with the same settings, and as Ashen left it.
    base = "-".join([name, *([chosen] if isinstance(what, str) and len(found) > 1 else ()), *([slug(move, "move")] if move and format == "usdz" else ()), *(["full"] if full else [str(triangles)] if triangles else ())])
    mine = sha256(json.dumps([chosen, source, move if format == "usdz" else None, out.asked], sort_keys=True).encode()).hexdigest()
    with alone(HOME):
        HOME.mkdir(parents=True, exist_ok=True); made = read(HOME/".made.json")
        new = HOME/f"{NEW}{os.urandom(6).hex()}-{base}.{format}"
        try:
            size = glb.write(stage, new) if format == "glb" else usd.write(stage, new, next(iter(plays), None), out.say)
            file = next(p for p in (HOME/f"{base}{f'-{k}' if k > 1 else ''}.{format}" for k in count(1)) if not os.path.lexists(p) or made.get(p.name) == [mine, stamp(p)])      # looked for once it is written, as somebody may have saved theirs meanwhile
            left = stamp(new); os.replace(new, file)
        finally: new.unlink(missing_ok=True)
        put(HOME/".made.json", json.dumps({**{k: v for k, v in made.items() if (HOME/k).exists()}, file.name: [mine, left]}))
    same = {**({"kind": kind} if kind else {}), **({"move": move} if move else {})}; other = next(f for f in FORMATS if f != format); lighter = stage.triangles < out.whole*.98
    return {"file": str(file), "opens": f"This .{format} {FORMATS[format]}.", "kind": chosen, "size_mb": round(size/1e6, 2), "triangles": stage.triangles,
            **({"lighter": f"It has {stage.triangles:,} triangles instead of the {out.whole:,} Ashen draws, a size other programs like. Its fine shape is in its pictures. `full` takes every one along, or choose a number with triangles.", "full": ask(format=format, **same, full=True)} if lighter else {}),
            "bones": stage.bones, "clips": [{"name": c.name, "seconds": round(c.seconds, 3), **({"loop": True} if c.loop else {}), **({"metres_per_second": c.speed} if c.speed else {})} for c in plays],
            "left_behind": out.left, "also": ask(format=other, **same), "seconds": round(perf_counter()-begun, 1)}
