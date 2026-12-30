"""Take something out of Ashen: a file other programs open, that looks and moves the way it does here.

A sculpture or a figure from pictures gets a size other programs like, with its colours and its fine shape in
pictures, its bones, and every move it can do as a clip. A model leaves the way it came. A scene takes everything in it
along, moving as it does. What another program cannot show is said in a sentence."""
from copy import copy
from dataclasses import replace
from functools import partial
from hashlib import sha256
from itertools import count
import json
import os
from pathlib import Path
import re
import shlex
import sys
from time import perf_counter

import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from ashen_core import Material
from . import drape, glb, home, shell, usd
from .crew import each, every, hands, once
from .glb import TURN, Clip, Piece, Stage, apart, eight, linear, quaternions, srgb
from .faces import performed
from .flatten import inked
from .lighter import Sheet, edges, facing, thin, told, unit
from .once import lasting
from .pictures import DARK, MOVIES
from .render import TAKES
from .schema import Problem
from .sculpt import rotate
from .shared import NEW, alone, put, read, slug
from .threads import together

HOME = TAKES/"exports"
FORMATS = {"glb": "opens in Blender, Unity, Unreal, Godot, three.js and Windows", "usdz": "opens with a tap on an iPhone and in Quick Look on a Mac", **shell.KINDS}      # what Ashen writes by itself. taught.py has the kinds it learned
WANT, STRANDS, FULL = 100000, 100000, 1 << 62             # triangles of a surface and of its hair, unless somebody asks for others
RATE = 30
SUN = LAMP = np.pi                                       # Ashen counts light by what a white wall sends back, others by what falls on it
AROUND = {"walk": "round", "run": "quick_round", **dict.fromkeys(("dance", "hop", "sway"), "lasts"), "flap": 2*np.pi/5.2, "fly": 2*np.pi/5.2}      # moves that go round, and how long one round is
ONCE = {"wave": 2.6, "cheer": 2.6, "point": 2.2, "bow": 2.4, "look": 4., "nod": 2., "blink": 1.8, "wink": 1.8, "glance": 4.4}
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
    rough = np.where((k <= -4.95) & (k > -6), .9-.35*np.clip(np.floor((-k-5)*10+.001)*.25, 0, 1), rough)      # threads shine as much as their cloth says
    return rough, np.where(k < 0, 0, metal)


def surfaces(m, B, W, seen=None):
    """One piece per material so even a reduced face samples only its own side of a cut."""
    p, n, s, f = m.positions, m.normals, inked(m), m.corners
    split = m.mixed and m.mixed.split
    if seen is not None and seen.all(): seen = None
    if not split and seen is None: return [(p, n, s, f, B, W)]
    f = f.reshape(-1, 3)
    if seen is not None: f = f[seen[f].any(1)]
    if not len(f): return []
    side = m.mixed.kind(m.surface[f[:, 0], 5]) if split else None
    out = []
    for k in np.unique(side) if split else (None,):
        take, tri = np.unique(f[side == k] if split else f, return_inverse=True)
        held = take >= len(p)-len(m.mixed.seam) if split and m.mixed.seam is not None else None
        out.append((p[take], n[take], s[take], tri.ravel(), None if B is None else B[take], None if W is None else W[take], held))
    return out


def fewer(parts, want):
    """Surfaces as one, and about `want` triangles of it. `parts` are (positions, normals, looks, triangles, bones, weights)."""
    count = np.cumsum([0]+[len(q[0]) for q in parts]); p, n, s, B, W = (np.concatenate([np.asarray(q[k]) for q in parts]) if parts[0][k] is not None else None for k in (0, 1, 2, 4, 5)); f = np.concatenate([np.asarray(q[3]).reshape(-1, 3).astype(np.int64)+c for q, c in zip(parts, count)]); p = np.asarray(p, float)
    area = np.linalg.norm(facing(p, f), axis=1)/6; share = sum(np.bincount(f[:, k], area, len(p)) for k in range(3)); close = np.sqrt(np.maximum(share, 1e-14)); detail = 1/np.clip(close, np.median(close)*.35, np.median(close)*3); eyes = (s[:, 5] < -9.6) & (s[:, 5] > -10.5) | (s[:, 5] < -3.9) & (s[:, 5] > -4.6)
    detail[eyes] = detail.max()*3
    held = None
    if len(f) > want and any(len(q) > 6 and q[6] is not None for q in parts):
        held = np.concatenate([q[6] if len(q) > 6 and q[6] is not None else np.zeros(len(q[0]), bool) for q in parts])
    return count, p, n, s, B, W, f, thin(p, f, want, weight=(detail/np.median(detail))**2, held=held) if len(f) > want else f, detail


def small(stage, surface, name, unlit=False, roots=None, coat=None):
    """What fewer() gives as a light mesh under one set of pictures. `roots` is where hair grows and its colour, which goes on what
    lies under it. `coat` is finer than the points: places, the way they face and their colour."""
    count, p, n, s, B, W, f, g, detail = surface; light = len(g) < len(f); size = 4096 if len(f) > 60000 else 2048 if len(f) > 6000 else 1024
    sheet = Sheet(p, g, size, detail); src, whole = sheet.source, np.arange(len(sheet.dot)); at, up = sheet.spread(whole, p[src], n[src]); up = unit(up); own = np.searchsorted(count, src[sheet.f[sheet.face][:, 0]], "right")-1; ink, shape = np.empty((len(at), 6), "f4"), np.empty((len(at), 3), "f4")
    def ask(k):
        i = np.flatnonzero(own == k); c = slice(count[k], count[k+1])
        if len(i): ink[i], shape[i] = told(p[c], n[c], at[i], up[i], s[c], n[c], near=min(4, c.stop-c.start)) if light else sheet.spread(i, s[src], n[src])
    together(lambda job: job(), [lambda: sheet.near, *(partial(ask, k) for k in range(len(count)-1))])      # what lies beside every rim is found meanwhile
    if coat is not None: ink[:, :3] = told(coat[0], coat[1], at, up, coat[2])[0]
    look = (ink[:, 5] < -9.6) & (ink[:, 5] > -10.5) | (ink[:, 5] < -3.9) & (ink[:, 5] > -4.6); rough, metal = finish(ink); color = ink[:, :3].copy(); color[look] = iris(ink[look, 3:5], color[look]); q, dots = {}, {}
    if roots is not None and len(roots[0]) > 50:
        tree = cKDTree(roots[0]); near = np.median(tree.query(roots[0][::37], 17, workers=hands())[0][:, 16]); bald = np.flatnonzero(tree.query(at, workers=hands(), distance_upper_bound=2.2*near)[0] < 2.2*near); d, i = tree.query(at[bald], 16, workers=hands()); much = np.where(look[bald], 0, 1-ease(.9*near, 2.2*near, d[:, 15]))[:, None]; color[bald] += (.6*roots[1][i].mean(1)-color[bald])*much; rough[bald] += (.95-rough[bald])*much[:, 0]
    if not unlit:
        if np.ptp(rough) > .02 or np.ptp(metal) > .02: dots["finish"] = np.stack((np.ones(len(rough)), rough, metal), 1)
        else: q["rough"], q["metal"] = float(rough.mean()), float(metal.mean())
        if light:                                               # the shape the triangles no longer have
            shape = unit(shape); right, = sheet.spread(whole, sheet.right); right = unit(right-up*(right*up).sum(1, keepdims=True)); over = np.cross(up, right); bump = np.stack([(shape*v).sum(1) for v in (right, over, up)], 1); bump[:, 2] = np.maximum(bump[:, 2], .2); dots["normal"] = unit(bump)*.5+.5
    dots["base"] = srgb(color); q |= zip(dots, together(lambda v: sheet.filled(eight(v)), dots.values()))
    mat = stage.look(name, unlit=unlit, **{"rough": 1., "metal": 1. if "finish" in q else 0., **q})
    return Piece((p[src] @ TURN.T).astype("f4"), (n[src] @ TURN.T).astype("f4"), sheet.f, mat, sheet.uv, None, None if B is None else B[src], None if W is None else W[src])


def outside(parts, cell=350, rim=8):
    """Which points of each surface can ever be seen past the others. With few triangles a body comes through its clothes, so what lies
    closed in under them stays away. What shows, and a wide rim of what lies beside it, comes along. `parts` are (positions, normals, triangles)."""
    from . import clay
    lo, hi = np.min([p.min(0) for p, *_ in parts], 0), np.max([p.max(0) for p, *_ in parts], 0); size = float((hi-lo).max())/cell; dims = np.ceil((hi-lo)/size).astype(int)+3
    at = lambda p: ((p-lo)/size).astype(int)+1; flat = lambda c: (c[..., 0]*dims[1]+c[..., 1])*dims[2]+c[..., 2]
    def spot(part):                                                      # one spot for each place and way it faces, and the cells it fills
        p, n, f = part; c = at(p); _, back = np.unique(flat(c//2)*343+(np.round(n*3)+3).astype(int) @ [49, 7, 1], return_inverse=True); many = np.bincount(back); mean = lambda v: np.stack([np.bincount(back, v[:, k]) for k in range(3)], 1)/many[:, None]; q = mean(p)
        full = np.zeros(dims.prod(), bool); c = flat(c); full[c] = True; f = np.asarray(f).reshape(-1, 3); f = p[f[np.abs(p[f[:, 0]]-p[f[:, 1]]).max(1) > .5*size]]
        for w in ((0, .5, .5), (.5, .5, 0), (.5, 0, .5), (1/3, 1/3, 1/3)): full[flat(at(np.einsum("ijk,j->ik", f, w)))] = True
        return q, unit(mean(n)), back, full, cKDTree(q)
    k = np.arange(64)+.5; z = 1-k/32; r = np.sqrt(1-z*z); ways = np.stack((r*np.cos(k*2.39996), r*np.sin(k*2.39996), z), 1); spots = together(spot, parts)
    def seen(i):
        p, n, back, *_ = spots[i]; others = [q for j, q in enumerate(spots) if j != i]; full = np.any([q[3] for q in others], 0); clear, under = np.zeros(len(p), "u1"), np.zeros(len(p), bool)
        for q, _, _, _, tree in others: d, near = tree.query(p, distance_upper_bound=2*size, workers=hands()); have = np.isfinite(d); under[have] |= ((q[near[have]]-p[have])*n[have]).sum(1) > .1*size      # close under any of them
        clear[~under] = clay.lookout(full, dims, lo, size, p[~under], n[~under], ways, np.arange(1.5, 40, .4)); shows = clear > 2      # one stray line of sight between two cells is not enough
        return ((cKDTree(p[shows]).query(p, distance_upper_bound=rim*size, workers=hands())[0] <= rim*size) if shows.any() else shows)[back]
    return together(seen, range(len(parts)))


def worn(F):
    """The coat of a figure from pictures all round it: places closer together than its points, the way they face and their colour. As `coreWorn` in
    Core.metal does it, without what changes with the side one looks from."""
    rest, c = F.rest, F.coat; f = rest.corners.reshape(-1, 3).astype(np.int64); p, n, base = rest.positions, rest.normals, inked(rest)[:, :3]; seen = rest.worn.seen; full = c.start.shape[0]; N = len(p)
    _, first = np.unique(np.sort(np.concatenate((f[:, :2], f[:, 1:], f[:, ::2])), 1) @ [N, 1], return_index=True); pairs = np.concatenate((f[:, :2], f[:, 1:], f[:, ::2]))[first]
    mixed = lambda a: np.concatenate((a, a[pairs].mean(1), a[f].mean(1)), dtype="f4"); at, face, ink = mixed(p), unit(mixed(n)), mixed(base); lost = mixed((seen["own"][:, 0, 0] == -127).astype("f4")) > .5; share = mixed(seen["face"]/np.float32(255)); total, much = np.zeros((len(at), 3), "f4"), np.zeros(len(at), "f4"); dim = much.copy(); even = c.even.reshape(-1, 12, 4)
    for k in range(full):
        i = np.flatnonzero(share[:, k] > 0)
        if not len(i): continue
        spot = np.concatenate((np.arange(N)[:, None].repeat(3, 1), pairs[:, [0, 1, 1]], f)); own = seen["at"][:, k].astype("f4")/65535*2-.5; there = own[spot[i]]; weight = np.where(i < N, 0, np.where(i < N+len(pairs), 1, 2)); u = np.where((weight == 1)[:, None], (there[:, 0]+there[:, 1])/2, there.mean(1))*c.start[k, 2:]
        light = seen["see"][:, k].astype("f4")/255; w = share[i, k]; shown = np.where(weight == 1, (light[spot[i, 0]]+light[spot[i, 1]])/2, light[spot[i]].mean(1)); a = c.pictures[k]; dots = np.stack([map_coordinates(linear(a[..., b]/255.) if b < 3 else a[..., 3]/255., [u[:, 1]-.5, u[:, 0]-.5], order=1, mode="nearest") for b in range(4)], 1)
        edge = dots[:, 3]*2-1; deep = np.clip(edge*np.abs(edge)*13-.5, 0, even.shape[1]-1); low = np.minimum(deep.astype(int), even.shape[1]-2); lift = even[k, low, :3]+(even[k, low+1, :3]-even[k, low, :3])*(deep-low)[:, None]; total[i] += (w*shown)[:, None]*dots[:, :3]*lift; much[i] += w; dim[i] += w*shown
    coat = total/np.maximum(much, 1e-3)[:, None]; said = ink*(coat.sum(1)/np.maximum(ink.sum(1), 1e-3))[:, None]; coat += (said-coat)*np.clip(4-4*dim/np.maximum(much, 1e-3), 0, 1)[:, None]; return at, face, np.minimum(ink+(coat-ink)*np.where(lost, 0, np.clip(much, 0, 1))[:, None], .97).astype("f4")


def laid(parts, want, roots=None):
    """fewer() and small() of one body, with its looks. The same body is laid out once, however often its world is built."""
    own = Stage(); return small(own, fewer(parts, want), "", roots=roots), own.looks


def taken(stage, made, name):
    """That in a stage, under a name."""
    piece, looks = made; at = len(stage.looks); stage.looks += [replace(q, name=name) for q in looks]; return replace(piece, look=piece.look+at)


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
            mark = np.concatenate((mid[:, 0], mid[:, steps//2], mid[:, -1]), 1); tree = cKDTree(mark); far = tree.query(mark, 6, workers=hands())[0][:, 5]; tame = np.flatnonzero(far <= np.quantile(far, .9)); chosen = np.sort(np.random.default_rng(5).permutation(tame)[:lead]); near = tree.query(mark[chosen], many, workers=hands())[1]; lead = len(chosen)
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
    for k in range(0, len(at), 200000): d, i = tree.query(at[k:k+200000], 160, distance_upper_bound=.028, workers=hands()); have = np.isfinite(d); mean[k:k+200000] = (cell[i]*have[..., None]).sum(1)/np.maximum(have.sum(1), 1)[:, None]; far[k:k+200000] = np.where(have, d, 0).max(1)
    out = unit(at-mean); deep = ease(.0, .45, np.linalg.norm(at-mean, axis=1)/np.maximum(far, 1e-6))
    if body is not None: p, n = body; d, i = cKDTree(p).query(at, workers=hands()); on = np.exp(-(d/.018)**2)[:, None]; out = unit(n[i])*(on+.02)+out*(1-on)
    out = out.reshape(q.shape)
    for _ in range(3): out[:, 1:-1] = .5*out[:, 1:-1]+.25*(out[:, 2:]+out[:, :-2])
    return unit(out), deep.reshape(q.shape[:2])


# ---- bones and moves ---------------------------------------------------------------------------------------
def sparse(cloth):
    """Which knots of a cloth go along to another program, and which of those every knot lies between. A gown has a net of thousands, and most programs take a few hundred bones at best."""
    if cloth is None or "form" not in cloth.d: return slice(None), None
    round_, down = drape.ROUND, drape.DOWN; c, d = np.arange(0, round_, 6), np.unique(np.linspace(0, down-1, 11).round().astype(int)); keep = (d[:, None]*round_+c).ravel(); k = np.arange(round_*down); u, v = k % round_/6, np.interp(k//round_, d, np.arange(len(d))); a, b = u.astype(int), np.minimum(v.astype(int), len(d)-2); u, v = u-a, v-b; at = lambda x, y: (b+y)*len(c)+(a+x) % len(c)
    return keep, (np.stack((at(0, 0), at(1, 0), at(0, 1), at(1, 1)), 1), np.stack(((1-u)*(1-v), u*(1-v), (1-u)*v, u*v), 1))


class Rig:
    """The bones of a sculpture or a figure as nodes, and its moves as clips. What hangs loose gets a bone of its own
    beside each one it hangs on, so it swings in other programs too."""

    def __init__(self, stage, bones, up, pose, binds):
        s = self.s = bones; self.stage, self.pose, self.up = stage, pose, up; count = s.start[-1]; self.joints = np.zeros((count, 3)); above = np.full(count, -1); names = [""]*count
        for i in s.order:
            l, a = s.limbs[i], s.start[i]
            for k in range(s.start[i+1]-a): self.joints[a+k] = l.joints[k]; names[a+k] = l.name+(f"_{k}" if k else ""); above[a+k] = a+k-1 if k else s.start[s.up[i]]+s.grown[i] if s.up[i] >= 0 else -1
        loose = np.unique(np.concatenate([np.unique(b["bone"][(b["loose"] > .02)][b["weight"][(b["loose"] > .02)] > 3000]) for b in binds])).astype(int); self.loose = loose; self.above = np.r_[above, loose]; self.joints = np.r_[self.joints, self.joints[loose]]; names += [names[b]+"_swing" for b in loose]; self.swing = np.full(count, -1); self.drape = getattr(s, "drape", None); knots = self.drape.d["knots"] if self.drape else np.zeros((0, 3)); few, self.share = sparse(self.drape); knots = knots[few]; self.few = few
        if self.drape: self.drape.few = few
        self.above = np.r_[self.above, np.full(len(knots), -1)]; self.joints = np.r_[self.joints, knots]; names += [f"cloth_{k}" for k in range(len(knots))]; self.swing[loose] = count+np.arange(len(loose))
        self.nodes = {}; order = [s.start[i]+k for i in s.order for k in range(s.start[i+1]-s.start[i])]+[count+k for k in range(len(loose)+len(knots))]; P, R, S = self.stands(0., (), 0., pose); M, R = self.locals(P[None], R[None])
        for b in order: self.nodes[b] = stage.add(names[b], self.nodes[self.above[b]] if self.above[b] >= 0 else up, move=tuple(M[0, b]), turn=tuple(quaternions(R[:, b])[0]), size=tuple(S[b]))
        self.order = order; binds_ = np.tile(np.eye(4), (len(order), 1, 1)); binds_[:, :3, 3] = -self.joints[order] @ TURN.T; stage.skins.append(([self.nodes[b] for b in order], binds_)); self.skin = len(stage.skins)-1; self.spot = np.argsort(order)

    def held(self, bind):
        """Four bones for every point, those that swing with it among them."""
        w = bind["weight"].astype(float)/65535; l = np.where(bind["loose"] > .02, bind["loose"], 0)[:, None]; b = bind["bone"].astype(int); own = b < len(self.swing); s = np.where(own, self.swing[np.where(own, b, 0)], -1); l = np.where(s >= 0, l, 0); b = np.concatenate((np.where(own, b, b+len(self.loose)), np.where(s >= 0, s, 0)), 1); w = np.concatenate((w*(1-l), w*l), 1)

        def four(b, w): top = np.argsort(-w, 1, kind="stable")[:, :4]; w = shares(np.take_along_axis(w, top, 1)); b = np.take_along_axis(b, top, 1); return np.where(w > 0, self.spot[b], 0), w
        first = len(self.swing)+len(self.loose); cloth = np.flatnonzero((b >= first).any(1)) if self.share is not None else (); out = four(np.where(b >= first, 0, b) if len(cloth) else b, w)
        for rows in np.array_split(cloth, len(cloth)//50000+1) if len(cloth) else ():      # a net of many knots goes along as fewer, each point between the four beside it
            c, v = b[rows], w[rows]; hang = c >= first; i, much = (a[np.where(hang, c-first, 0)] for a in self.share); c = np.concatenate((np.where(hang, 0, c), (first+i).reshape(len(c), -1)), 1); v = np.concatenate((np.where(hang, 0, v), (much*(v*hang)[..., None]).reshape(len(v), -1)), 1)
            at = np.argsort(c, 1, kind="stable"); c, v = np.take_along_axis(c, at, 1), np.take_along_axis(v, at, 1); sum_ = np.cumsum(v, 1); last = np.c_[c[:, 1:] != c[:, :-1], np.ones(len(c), bool)]; had = np.maximum.accumulate(np.where(last, sum_, 0), 1); v = np.where(last, sum_-np.c_[np.zeros(len(c)), had[:, :-1]], 0)      # what one knot has in several places is one share
            for to, got in zip(out, four(c, v)): to[rows] = got
        return out

    def stands(self, t, *how): return stands(self.s, self.loose, self.joints, t, *how)

    def told(self, bones):
        """The full matrix places the joint. Only its turn goes into a quaternion."""
        n, l = len(self.swing), len(self.loose); B = bones[:n+(self.drape.many if self.drape else 0), :3].astype(float); M = np.concatenate((B[:n], B[self.loose]+bones[self.loose, 7:10], B[n:][self.few]))
        T, R, S = apart(M); S[:n+l] = 1      # a swing is rigid, a knot can stretch
        return (np.einsum("nij,nj->ni", M[:, :, :3], self.joints)+T) @ TURN.T, TURN @ R @ TURN.T, S[:, [0, 2, 1]]

    def locals(self, P, R):
        """Places and turns over time, each on the bone it grows from."""
        a = self.above; top = a < 0; U = np.where(top[None, :, None, None], np.eye(3), R[:, a]); O = np.where(top[None, :, None], 0., P[:, a]); return np.einsum("knji,knj->kni", U, P-O), U.transpose(0, 1, 3, 2) @ R

    def plan(self, move):
        """One move from start to end: how long it is, the times of its rows, and what the bones do at which times. What goes round ends where it began."""
        m = self.s.mover
        if move in AROUND:
            long = AROUND[move]; long = getattr(m, long) if isinstance(long, str) else long; long = long(move) if callable(long) else long; rounds = max(1, round(1.6/long)) if move in ("flap", "fly") else 1; long *= rounds; first = np.ceil(4/long)*long; times = np.linspace(0, long, max(3, int(np.ceil(long*RATE))+1)); do = [{"move": move, "around": True}]; at = first+times
        elif move == "idle": long = 8.; times = np.linspace(0, long, int(long*RATE)+1); do = (); at = times
        else: long = ONCE[move]; do = [{"move": move, "from": .1, "to": long-.3}]; times = at = np.linspace(0, long, int(np.ceil(long*RATE))+1)
        return float(long), times, (do, at, partial(waking, long) if move == "idle" else 0.)

    def play(self, clip, times, P, R, S):
        M, L = self.locals(P, R); times = times.astype("f4")
        if clip.loop:                                                    # what is still off where it ends, such as a tail with a beat of its own, is made up along the way
            u = (times/times[-1])[:, None]; M = M+u[..., None]*(M[0]-M[-1]); off = Rotation.from_matrix(L[-1].transpose(0, 2, 1) @ L[0]).as_rotvec(); L = L @ Rotation.from_rotvec((u[..., None]*off).reshape(-1, 3)).as_matrix().reshape(L.shape)
            S = S*(1+u[..., None]*(S[0]/S[-1]-1))      # keep every size positive
        for b in self.order: node = self.nodes[b]; track(clip, node, times, self.stage.nodes[node], M[:, b], quaternions(L[:, b]), S[:, b])

    def can(self): return [m for m in (self.s.mover.can() if hasattr(self.s, "mover") else []) if m in AROUND or m in ONCE or m == "idle" and hasattr(self.s, "alive")]
    def clips(self):
        moves, m = self.can(), self.s.mover if hasattr(self.s, "mover") else None; plans = [self.plan(q) for q in moves]; out = []
        for move, (long, times, _), rows in zip(moves, plans, each(partial(course, self.s.bare(), self.loose, self.joints, self.pose), [q[2] for q in plans]) if plans else ()):
            out.append(Clip(move, long, loop=move in AROUND or move == "idle", speed=round(float({"walk": m.pace, "run": m.dash}[move]), 3) if move in ("walk", "run") else 0.)); self.play(out[-1], times, *rows)
        return out


def waking(long, t):
    """How much a body that only stands is alive at a time: not at all at the ends of its clip, which meet."""
    return float(abs(np.sin(np.pi*t/long)))


def stands(s, loose, joints, t, do=(), life=0., pose=None, heading=None, stay=True, face=None):
    """Every bone at a time as a turn and a place. A clip that will be played over and over stays on the spot. `life` may be a function of time."""
    late = None; now = life(t) if callable(life) else life
    if len(loose) and (do or isinstance(pose, list)): late, _, R, T = s.trailing(t, do, pose, now, heading); late = late[1]
    else: R, T = s.standing(t, do, pose, now, heading)
    if face: R, T = s.faced(R, T, performed(face, t, s.limbs))
    went = np.array([*getattr(s.mover, "went", np.zeros(3))[:2], 0.])*stay; own = np.arange(len(R)); R, T = R.copy(), T-went
    if len(loose):
        Q, q = R[loose], T[loose]
        if late is not None: q = q+late[loose, :, 3]; Q = apart(np.concatenate((Q+late[loose, :, :3], q[:, :, None]), 2))[1]
        R, T = np.concatenate((R, Q)), np.concatenate((T, q))
    J = joints[:len(R)]; P = np.einsum("nij,nj->ni", R, J)+T
    if late is not None and len(loose): j = J[len(own):]; P[len(own):] = np.einsum("nij,nj->ni", R[loose]+late[loose, :, :3], j)+T[loose]+late[loose, :, 3]
    S = np.ones_like(joints)
    if (cloth := getattr(s, "drape", None)):
        x = cloth.at(t, do, pose, life, heading) if do or life or isinstance(pose, list) else cloth.lies(R, T+went)
        if "form" in cloth.d:
            Q, A, _ = cloth.bones(x, True); S[len(R):] = np.einsum("nij,nij->nj", Q, A)[cloth.few]      # diagonal of the stretch before the turn
        else: Q = cloth.bones(x)[0]
        P, R = np.concatenate((P, x[cloth.few]-went)), np.concatenate((R, Q[cloth.few]))
    return P @ TURN.T, TURN @ R @ TURN.T, S[:, [0, 2, 1]]


def course(s, loose, joints, pose, run):
    """Every bone at each time of a move. The times of one move share most of their work, so it stays in one hand."""
    do, times, life = run; return tuple(np.stack(v) for v in zip(*[stands(s, loose, joints, t, do, life, pose) for t in times]))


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


def samples(long):
    return np.linspace(0, long, int(np.clip(np.ceil(long*2*RATE), 1, 3600))+1)


def placement(shot,p,t,carried):
    """Cameras and lights leave in world space. Models keep their own animated nodes."""
    graph = shot.frames(p,t) if shot.joined else None
    p["camera"] = shot.view_at(p,t,view="camera",frames=graph)
    p["views"] = {v:shot.view_at(p,t,view=v,frames=graph) for v in p.get("views",{})}
    if not graph: return
    p["parents"] = {k:graph.parent(k) for k in carried}
    lamps = {}
    for key,lamp in p.get("lamps",{}).items():
        if "on" not in lamp:
            lamps[key] = lamp
            continue
        frame = graph.find(lamp["on"])
        for i,(R,T) in enumerate(zip(frame.R,frame.T)):
            row = {k:R@v+T if k in ("position","to","aim") else v for k,v in lamp.items() if k!="on"}
            row["radius"] = lamp.get("radius",.03)*np.cbrt(abs(np.linalg.det(R)))
            lamps[key if not i else f"{key}.{i}"] = row
    p["lamps"] = lamps


def carriers(stage,top,clip,f,now,host):
    """An animated parent node per copy. The child keeps its own placement and clips."""
    nodes = []; name = host+"_parent"
    frames = [p["parents"][host] for p in now]
    for i in range(len(frames[0].T)):
        row = np.empty((len(frames),3,4))
        row[:,:,:3],row[:,:,3] = [a.R[i] for a in frames],[a.T[i] for a in frames]
        at,R,scale = apart(row); inner = None
        if not np.allclose(R*scale[:,None],row[:,:,:3],atol=1e-6):
            # Turning inside an unequal scale takes two turns. Keep equivalent axes close between keys.
            R,scale,inner = np.linalg.svd(row[:,:,:3])
            flip = np.linalg.det(inner)<0
            R[flip] *= -1; inner[flip] *= -1
            axes = Rotation.create_group("O").as_matrix().round()
            for j in range(1,len(inner)):
                swap = axes[np.argmax((axes*(inner[j-1]@inner[j].T)).sum((1,2)))]
                R[j],scale[j],inner[j] = R[j]@swap.T,abs(swap)@scale[j],swap@inner[j]
        move,turn,size = at@TURN.T,quaternions(TURN@R@TURN.T),scale[:,[0,2,1]]
        n = stage.add(name,top,move=tuple(move[0]),turn=tuple(turn[0]),size=tuple(size[0]))
        track(clip,n,f,stage.nodes[n],move,turn,size)
        if inner is not None:
            turn = quaternions(TURN@inner@TURN.T)
            n = stage.add(name+"_axes",n,turn=tuple(turn[0]))
            track(clip,n,f,stage.nodes[n],turn=turn)
        nodes.append(n)
    return nodes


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

    seconds = None                                   # a still shot has a duration even without animation tracks

    def __init__(self, want, move=None, fit=None): self.fit = fit; self.stage, self.asked, self.want, self.move, self.left, self.whole, self.things = Stage(), want, want or WANT, move, [], 0, {}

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
        for (n, m), (B, W) in zip(S.meshes.items(), together(lambda n: rig.held(tied[n]) if rig else (None, None), S.meshes)):
            if S.doc["parts"].get(n, {}).get("grow"): hair.append((m.positions, m.normals, m.surface, B, W, (S.meshes[host].positions, S.meshes[host].normals) if host else None))
            else: solid.append((m, B, W))
        if self.asked != FULL and len(solid) > 1:
            seen = outside([(m.positions, m.normals, m.corners) for m, _, _ in solid])
            solid = [q for group in together(lambda job: surfaces(*job), [(*part, use) for part, use in zip(solid, seen)]) for q in group]
        else: solid = [q for part in solid for q in surfaces(*part)]
        many = sum(len(q[3])//3 for q in solid); locks = sum(len(S.meshes[n].corners)//3 for n in S.meshes if S.doc["parts"].get(n, {}).get("grow")); grown = [q for q in hair if len(q[0]) > 200000]; roots = tuple(np.concatenate([v[k] for v in [(q[0][::points(q[2])], q[2][::points(q[2]), :3]) for q in grown]]) for k in (0, 1)) if grown else None; full = self.asked == FULL; want = self.asked or WANT+(STRANDS if hair else 0); mine = FULL if full else min(locks, max(want//2, want-many)); jobs = []
        if solid: jobs.append(("", lambda own: taken(own, once(laid, solid, FULL if full else max(500, want-mine), roots), name)))
        if hair: jobs.append(("_hair", lambda own: tresses(own, hair, mine, name+"_hair")))
        def made(job): word, make = job; own = Stage(); return word, make(own), own.looks
        *done, played = together(lambda job: job(), [*(partial(made, job) for job in jobs), rig.clips if rig and clips else list])      # neither the hair nor the moves wait for the skin
        for word, q, looks in done:
            q.look += len(stage.looks); stage.looks += looks; stage.add(name+("_body" if rig and not word else word or "_shape"), root, mesh=stage.put(name+word, [q]), skin=rig and rig.skin)
        if rig and clips: stage.clips += played; self.say("The move turn only changes the way it faces, so it is not a clip.")
        kinds = {round(float(k)) for q in solid for k in np.unique(np.round(q[2][::97, 5]))}
        if kinds & {-9} and rig: self.say("The light inside its skin and its pores are drawn by Ashen. Elsewhere the skin is a plain surface with the same colors.")
        if hair: self.say(("" if full else "Hair is made of fewer, wider strands with the same colors. ")+"The shine of hair is Ashen's own.")
        if rig and len(rig.loose): self.say("What hangs loose swings on bones of its own instead of a spring.")
        return root, rig

    def figure(self, F, name, up=-1, clips=True):
        """A figure from pictures. It keeps the light of its pictures, so it shows them as they are."""
        stage = self.stage; root = stage.add(name, up)
        if hasattr(F, "coat"): rest, bind = F.rest, F.bind
        else: rest, bind, _ = F.rested(False, False)
        self.whole += len(rest.corners)//3; rig = Rig(stage, F, root, None, [bind]); clips and self.has(rig.can()); B, W = rig.held(bind)
        surface, coat = together(lambda job: job(), [lambda: fewer([(rest.positions, rest.normals, inked(rest), rest.corners, B, W)], self.want), lambda: worn(F) if hasattr(F, "coat") else None])
        piece, played = together(lambda job: job(), [lambda: small(stage, surface, name, unlit=True, coat=coat), rig.clips if clips else list])
        stage.add(name+"_body", root, mesh=stage.put(name, [piece]), skin=rig.skin)
        if clips: stage.clips += played; self.say("The move turn only changes the way it faces, so it is not a clip.")
        self.say(f"{name} keeps the light of its pictures, so lamps of the other program do not change it.")
        if getattr(F, "lean", None): self.say(f"{name} is one solid there. In Ashen its outline follows the picture of the side it is seen from.")
        if hasattr(F, "coat") and F.coat.rings[3]: self.say(f"{name} is a little softer there. Ashen brings its detail up to that of its pictures while it draws.")
        return root, rig

    def model(self, M, name, up=-1, scene=None):
        """A model the way it came: its own nodes, bones, pictures, shapes and clips."""
        if self.asked: self.say("A model leaves with the triangles it came with.")
        stage = self.stage; root = stage.add(name, up); whole = np.eye(4); whole[:3, :3] = TURN; whole = whole @ M.place @ M.axes; matrix = lambda A: (lambda t, R, s: dict(move=tuple(t), turn=tuple(quaternions(R[None])[0]), size=tuple(s)))(*apart(A)); needs = any(not q["still"] for q in M.parts)
        T, L, S, rest = M.settings(0, "none"); W = M.tree.stand(T, L, S); above = M.tree.above; own = lambda W: np.where((above < 0)[:, None, None], W, np.linalg.pinv(W[..., above, :, :]) @ W); local = own(W); top = stage.add(name+"_stand", root, **matrix(whole)) if needs else root; spot = {}
        if needs:
            for level in M.tree.levels:
                for i in level: spot[i] = stage.add(M.nodes[i], spot[above[i]] if above[i] >= 0 else top, **matrix(local[i]))
        visible = slice(len(M.shapes), len(M.shapes)+len(M.nodes))
        seen, hidden, played = rest[visible] > 0, np.zeros(len(M.nodes), bool), []

        def play(out, times, settings):
            """Keep a part if any exported sample shows it."""
            now = [settings(t) for t in times]; L = own(np.stack([M.tree.stand(*q[:3]) for q in now])); T, R, S = apart(L); f = times.astype("f4")
            for i, node in spot.items(): track(out, node, f, stage.nodes[node], T[:, i], quaternions(R[:, i]), S[:, i])
            rows = np.stack([q[3] for q in now]); shown = rows[:, visible] > 0
            seen[:] |= shown.any(0); hidden[:] |= ~shown.all(0)
            played.append((out, f, rows[:, :len(M.shapes)].copy()))

        if needs and scene: play(*scene)
        elif needs:
            for c in M.clips:
                out = Clip(c.name, float(c.length), loop=False); stage.clips.append(out)
                play(out, instants(c), lambda t: M.settings(t, [dict(clip=c.name, loop=False)]))
        if (seen & hidden).any(): self.say("Parts that appear and vanish during a clip stay in sight.")
        looks, meshes, skins = {}, {}, {}
        for q in M.parts:
            if not seen[q["node"]]: continue
            k, i, paint = q["mesh"], q["node"], q["paint"]; put = M.own[i] @ M.arrays[f"instances.{i}"][q["instance"]] if "instance" in q else M.own[i]
            self.whole += len(M.solids[k][3])//3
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
            if q["bent"] and f"{k}.steps" in M.arrays:
                still = self.amounts(M, k, rest); stage.nodes[node].shapes = tuple(still) if still.any() else ()
                for out, f, rows in played:
                    w = np.array([self.amounts(M, k, row) for row in rows], "f4")
                    if np.abs(w-still).max(initial=0) > 1e-4: out.tracks.append((node, "shapes", f, w))
        if not scene:
            for out, _, _ in played:      # one that holds still is a clip too
                if not out.tracks: out.tracks.append((root, "move", np.float32([0, out.seconds]), np.zeros((2, 3), "f4")))
        return root

    def amounts(self, M, k, rest):
        """How much of each shape of a mesh it wears."""
        steps = M.arrays[f"{k}.steps"]; first = {int(s[2]): j for j, s in enumerate(steps) if s[3]}; w = np.zeros(len(steps), "f4")
        for at, count, much in M.changes(k, rest[:len(M.shapes)]):
            if count: w[first[int(at)]] = much
        return w

    def painted(self, paint, name):
        """The material of a model as other programs name its parts."""
        base, done, normal, shine, *extra = paint.pictures; v = [float(x) for x in paint.numbers]; fit = lambda a: a if a is None or max(a.shape) <= 4096 or self.want == FULL else np.asarray(Image.fromarray(a).reduce(int(np.ceil(max(a.shape)/4096)))); q = {}
        if done is not None: q["finish"] = np.ascontiguousarray(fit(done)[..., [2, 0, 1]])
        ao = extra[0] if extra else done
        if ao is not None and v[6] > 0:
            shade = q["finish"] if ao is done else fit(ao)
            if ao is not done: shade = np.repeat(shade[..., None], 3, 2) if shade.ndim == 2 else shade[..., :3]
            if v[6] < 1: shade = shade.copy(); shade[..., 0] = 255-v[6]*(255.-shade[..., 0])
            q["shade"] = shade
        if normal is not None: normal = fit(normal)[..., :3]; q["normal"] = normal if v[7] > 0 else np.dstack((normal[..., 0], 255-normal[..., 1], normal[..., 2]))
        if shine is not None: q["shine"] = fit(shine)[..., :3]
        return self.stage.look(name, tuple(v[:4]), v[4], v[5], tuple(v[8:11]), base=fit(base) if base is not None else None, veil=paint.veil, unlit=paint.unlit, cutoff=paint.cutoff if paint.cutoff >= 0 else .5, ways=paint.samplers, **q)


    def scene(self, data, name):
        """Everything in a scene, moving as it does there, and its cameras."""
        from . import dynamics, joins
        from .scene import Shot, pose
        shot = Shot(data); data = shot.data; stage = self.stage; self.seconds = long = data["duration"]

        carried = joins.links(data) if shot.joined else {}

        def moments(t):
            """Times as a file holds them, each one once, and everything as it is then."""
            t = np.unique(np.minimum(np.asarray(t, "f4").astype(float), long)); now = [pose(data, float(q)) for q in t]
            for q, p in zip(t, now):
                dynamics.apply_drops(shot.drops, p, float(q))
                if shot.flights or shot.joined: placement(shot,p,q,carried)
            return t, now
        keys = [t for row in data.get("tracks", {}).values() for t, _ in row]
        keys += [float(hit["at"]) for drop in shot.drops.values() for hit in drop.hits if hit["at"] < long]      # where a fall turns round
        if shot.flights:
            keys.extend(cut["at"] for cut in data.get("cuts", ()))
            for view in (data["camera"], *data.get("views", {}).values()): keys.extend(view.get("fly", {}).get("at", ()))
        times, now = moments(np.r_[samples(long), keys])
        # Other programs take the short way from one turn to the next, so half a turn or more gets moments between, enough for one that eases in and out.
        turns = lambda p: np.array([*(q.get("rotation", (0, 0, 0)) for kind in ("objects", "groups") for q in p.get(kind, {}).values()), *((q.get("roll", 0), 0, 0) for q in (p["camera"], *p.get("views", {}).values()))], float)
        far = np.array([np.abs(b-a).sum(1).max() for a, b in zip(map(turns, now), map(turns, now[1:]))]); wide = np.flatnonzero(far >= 180)
        if len(wide): times, now = moments(np.concatenate([times, *(np.linspace(times[i], times[i+1], int(far[i]//120)+2) for i in wide)]))
        first = now[0]; top = stage.add(name); clip = Clip(name, float(long), loop=False); f = times.astype("f4")
        axes = lambda there, grow=None: (np.array([joins.place(q)[1] if "pivot" in q else q.get("position", (0, 0, 0)) for q in there], float) @ TURN.T, quaternions(TURN @ np.array([rotate(*q.get("rotation", ())) for q in there], float) @ TURN.T),
                                         np.array([np.broadcast_to(np.asarray(q.get("scale", 1), float), 3) for q in there] if grow is None else grow)[:, [0, 2, 1]])
        homes = {}; own = [k for k, q in first["objects"].items() if q["shape"] in ("sculpture", "figure", "model", "place")]; from .drawn import Drawn
        drawn = Drawn(self, shot, clip, own, {k: q["material"] for k, q in first["objects"].items() if q.get("material")})

        def above(key):
            """The nodes a thing hangs under: its groups and every copy of them, which parts of one group share."""
            ups, way = [top], ()
            chain = data.get("layout",{}).get(key,())
            # Bake just the attachment. The node keeps its own animation, bones and clips.
            host = key if key in carried else next((k for k in reversed(chain) if isinstance(k,str) and k in carried),None)
            if host:
                if host not in homes: homes[host] = carriers(stage,top,clip,f,now,host)
                ups,way = homes[host],(host,)
                chain = () if host==key else chain[chain.index(host):]
            for link in chain:
                way += (link if isinstance(link, str) else id(link),)
                if way not in homes:
                    if isinstance(link, str): move, turn, size = axes([p["groups"][link] for p in now]); new = [stage.add(link, up, move=tuple(move[0]), turn=tuple(turn[0]), size=tuple(size[0])) for up in ups]; [track(clip, n, f, stage.nodes[n], move, turn, size) for n in new]; self.things[new[0]] = "groups."+link
                    else: move, turn = link[1] @ TURN.T, quaternions(TURN @ link[0] @ TURN.T); new = [stage.add(key+"_copy", up, move=tuple(m), turn=tuple(q)) for up in ups for m, q in zip(move, turn)]
                    homes[way] = new
                ups = homes[way]
            return ups
        for k, (key, item) in enumerate(first["objects"].items()):
            shape = item["shape"]; material = item.get("material"); there = [p["objects"][key] for p in now]
            if shape in ("sparks", "smoke", "dust", "spray"): self.say(f"{key} is {shape}, which Ashen makes anew for every picture. It stays here."); continue
            grow = [np.broadcast_to(np.asarray(q.get("scale", 1), float), 3)*(q.get("size", 1) if shape == "text" else 1) for q in there]; move, turn, size = axes(there, grow); ups = above(key); begun, skins, steps, whole = len(stage.nodes), len(stage.skins), len(clip.tracks), self.whole
            node = stage.add(key, ups[0], move=tuple(move[0]), turn=tuple(turn[0]), size=tuple(size[0])); track(clip, node, f, stage.nodes[node], move, turn, size); self.things[node] = "objects."+key
            if shape in ("sculpture", "figure"):
                body = shot.sculptures[key] if shape == "sculpture" else shot.meshes[key]; _, rig = getattr(self, shape)(body, key+"_"+item[shape], node, False); life = item.get("life", body.living if shape == "sculpture" else 1); do = item.get("do") or (); own = item.get("pose")
                asked = shape == "sculpture" and shot.said(key)
                if rig and (do or life or own or asked): own = [{**q, "pose": {**(rig.pose or {}), **(q.get("pose") or {})}} for q in own] if isinstance(own, list) else {**(rig.pose or {}), **(own or {})}; rig.play(clip, times, *(np.stack(v) for v in zip(*[rig.stands(float(t), do, life, own or rig.pose, shot.headings.get(key), False, q.get("face") if asked else None) for t, q in zip(times, there)])))
            elif shape == "model":
                body = shot.models[key]; self.model(body, key+"_"+item["model"], node, (clip, times, self.turned(body, item, there, times)))
            elif shape == "place":
                for part, mesh, bright, shift in shot.places[key].at(0., item.get("life", 1), item.get("only"), item.get("without", ()), item.get("blinks")): mesh = still(mesh); look = self.painted(mesh.paint, f"{key}_{part}"); q = stage.looks[look]; q.unlit, q.finish = True, None; q.color = (*(np.array(q.color[:3])*bright), q.color[3]); stage.add(f"{key}_{part}", node, move=tuple(TURN @ np.asarray(shift, float)), mesh=stage.put(f"{key}_{part}", [plain(mesh, look)]))
                self.say(f"{key} is a place from a picture. It comes along as it stands at the start.")
                if shot.places[key].reading.get("flow"): self.say(f"The light that runs along the streaks of {key} is Ashen's own.")
            else:
                much = drawn.lay(key, node, drawn.reel.chains.pop(key), len(ups))
                if not much: self.say(f"{key} stands nowhere at the start, so there is nothing of it to bring along."); continue
                self.whole += much
                if shape == "picture" and Path(item["picture"]).suffix.lower() in MOVIES: self.say(f"{key} plays a movie. It keeps the picture it starts with.")
                if any(q.get("glow", 0) != item.get("glow", 0) for q in there): self.say(f"The glow of {key} changes during the scene. It keeps how it starts.")
            new = clip.tracks[steps:]; self.whole = whole+(self.whole-whole)*len(ups)
            nodes, skins = slice(begun, len(stage.nodes)), slice(skins, len(stage.skins))
            for up in ups[1:]: clip.tracks += stage.again(nodes, skins, up, new)
        view = {"wide": 16/9, "square": 1., "portrait": 9/16}[data.get("aspect", "wide")]; cameras = {}
        for word, get in [("camera", lambda p: p["camera"]), *((v, lambda p, v=v: p["views"][v]) for v in data.get("views", {}))]:
            eye, at, roll = (np.array([get(p).get(k, d) for p in now], float) for k, d in (("eye", 0), ("target", 0), ("roll", 0))); move, turn = eye @ TURN.T, home.lens(eye, at, roll)
            fov = np.radians([get(p).get("fov", 45) for p in now]); node = cameras[word] = stage.add(word, top, move=tuple(move[0]), turn=tuple(turn[0]), eye={"fov": float(fov[0]), "aspect": view}); self.things[node] = word if word == "camera" else "views."+word; track(clip, node, f, stage.nodes[node], move, turn)
            if np.ptp(fov) > 1e-4: clip.tracks.append((node, "fov", f, fov.astype("f4")))
        stage.cuts = [(0., cameras["camera"]), *((c["at"], cameras[c["view"]]) for c in data["cuts"])] if data.get("cuts") else []
        self.lights(shot, top, clip, now, times); self.tinted(data, clip, now, f); clip.tracks and stage.clips.append(clip); self.fit and self.fit(stage); home.mark(self, top, shot, f)

    def bodies(self, drawn, clip, top):
        """The sculptures and figures of a Python shot, on their own bones."""
        reel, f = drawn.reel, drawn.f
        for key in dict.fromkeys(n for some in reel.bodies for n in some):
            k = np.array([i for i, some in enumerate(reel.bodies) if key in some]); body = next(o.body for o in reel.shot.frame(float(reel.times[k[0]]))[0].objects if getattr(o, "body", None) and o.body["key"] == key); name = body["name"]
            node = self.stage.add(name, top); drawn.track(node, k, np.stack([reel.bodies[i][key][0] for i in k])); _, rig = getattr(self, body["kind"])(body["made"], f"{name}_{body['kind']}", node, False)
            i = np.clip(np.searchsorted(k, np.arange(len(f))), 0, len(k)-1); rig.play(clip, f, *(np.stack(v)[i] for v in zip(*[rig.told(reel.bodies[j][key][1]) for j in k])))
            if body["other"]: self.say(f"{name} comes along in its own colors and shape, without what the shot puts over them.")
            if any(reel.bodies[i][key][2] for i in k): self.say(f"The shot sets parts of {name} apart from each other. Here they stay together.")

    def script(self, shot, name):
        """All that a Python shot draws, as it moves, and what it is seen with. Its calls are a program, so nothing of it goes back."""
        from .drawn import Drawn
        shot.piece_detail = 1080; shot.find_cuts(); stage = self.stage;      # what breaks falls into the pieces a film shows
        self.seconds = long = float(shot.data["duration"]); top = stage.add(name); clip = Clip(name, long, loop=False); drawn = Drawn(self, shot, clip); f = drawn.f
        for key in dict.fromkeys((*drawn.things, *drawn.under)):
            parts = [q for q in drawn.things.get(key, ()) if q.o is not None]; chain = np.tile(np.eye(4), (len(f), 1, 1)); node = stage.add(key, top)
            if len(parts) == 1 and len(parts[0].k) == len(f) and key not in drawn.under:      # one thing in one piece carries its own way
                at, R, size = apart(parts[0].W); chain[:, :3, :3] = R*size[:, None]; chain[:, :3, 3] = at
                if np.abs(chain[:, :3]-parts[0].W).max() < 1e-4 and np.abs(size).min() > 1e-4: drawn.moves(node, at, R, size)
                else: chain = np.tile(np.eye(4), (len(f), 1, 1))
            self.whole += drawn.lay(key, node, chain)
        views = drawn.reel.views; times = drawn.reel.times; wide = {"wide": 16/9, "square": 1., "portrait": 9/16}[shot.data.get("aspect", "wide")]; stage.cuts = []
        for k, lo in enumerate([0., *(c["at"] for c in shot.data.get("cuts", ()))]):      # a camera for every cut
            hi = shot.interval(lo)[2]; t = np.unique(np.r_[lo, times[(times > lo) & (times < hi)], hi].astype("f4")); here = [shot.frame(lo if i == 0 else hi, still=True)[1] if i in (0, len(t)-1) else views[np.abs(times-q).argmin()] for i, q in enumerate(t)]
            eye, at, roll, fov = (np.array([getattr(v, w, 0) for v in here], float) for w in ("eye", "target", "roll", "fov")); move, turn, fov = eye @ TURN.T, home.lens(eye, at, roll), np.radians(fov)
            node = stage.add(f"camera_{k+1}" if k else "camera", top, move=tuple(move[0]), turn=tuple(turn[0]), eye={"fov": float(fov[0]), "aspect": wide}); track(clip, node, t, stage.nodes[node], move, turn); stage.cuts.append((float(lo), node))
            if np.ptp(fov) > 1e-4: clip.tracks.append((node, "fov", t, fov.astype("f4")))
        if len(stage.cuts) < 2: stage.cuts = []
        self.bodies(drawn, clip, top); self.lights(shot, top, clip, None, times); clip.tracks and stage.clips.append(clip); self.fit and self.fit(stage)
        self.say("A Python shot goes one way: what is changed elsewhere does not come back into the program.")
        if shot.source is not None: self.say("What the shot says in the language of the chip about its sky, how things move, the light on them and the finished picture stays here. Only what its MATERIAL paints comes along, as it is at the start.")

    def lights(self, shot, top, clip, now, times):
        """The lamps and the sun, each shining as it does here, and the sky all round. A Python shot has no `now`, so what it draws says it."""
        stage, data = self.stage, shot.data; changes = now is None or any(k.startswith(("light.", "world.")) for k in data.get("tracks", {})); now = now or [{}]*len(times)
        some = np.arange(len(now)) if len(now) < 3 or not changes else np.unique(np.linspace(0, len(now)-1, min(len(now), int(4*times[-1])+2)).astype(int))
        scenes = [shot.frame(float(times[i]), still=True)[0] for i in (some if changes else some[:1])]
        f = times.astype("f4")

        def shines(name, kind, at, way, ink, power, **more):
            ink, power, at, way = (np.asarray(v, float) for v in (ink, power, at, way)); most = np.maximum(ink.max(1), 1e-9); hue, power = ink/most[:, None], power*most; turn = home.lens(-unit(way), np.zeros_like(way)); move = at @ TURN.T
            t = f if len(at) == len(f) else f[some]; node = stage.add(name, top, move=tuple(move[0]), turn=tuple(turn[0]), lamp={"kind": kind, "color": tuple(hue[0]), "power": float(power[0]), **more}); said = "light" if name == "sun" else "lamps."+name[5:]
            if name == "sun" or name[5:] in data.get("lamps", {}): self.things[node] = said      # a fire lights a lamp by itself
            track(clip, node, t, stage.nodes[node], move, turn)
            for what, v in (("hue", hue), ("power", power)):
                if np.abs(v-v[0]).max() > 1e-4*max(1, np.abs(v).max()): clip.tracks.append((node, what, t, v.astype("f4")))
        for key in now[0].get("lamps", {}):
            q = [p["lamps"][key] for p in now]; at, way = home.beam(q)
            shines("lamp_"+key, "spot" if "aim" in q[0] else "point", at, way, [Material(v.get("color", "#ffd2a0")).linear_rgb() for v in q], [LAMP*v.get("power", 1) for v in q], radius=float(q[0].get("radius", .03)), **({"spread": float(q[0].get("spread", 60))} if "aim" in q[0] else {}))
            if "to" in q[0]: self.say(f"The tube {key} shines from its middle there.")
        if not data.get("lamps") and (rows := [np.array(getattr(s, "lamps", ()), float).reshape(-1, 4, 4) for s in scenes]) and (n := max(map(len, rows))):
            full = np.zeros((len(rows), n, 4, 4)); there = np.zeros((len(rows), n), bool)
            for i, r in enumerate(rows): full[i, :len(r)], there[i, :len(r)] = r, True
            most = full[:, :, 2, :3].max((0, 2)); best = np.sort(np.argsort(-most, kind="stable")[:64])
            for k in best:
                i = np.flatnonzero(there[:, k]); q = full[i[np.abs(np.arange(len(rows))[:, None]-i).argmin(1)], k]; aimed = q[0, 3, 3] > -1
                shines(f"lamp_{k}", "spot" if aimed else "point", (q[:, 0, :3]+q[:, 1, :3])/2, q[:, 3, :3], q[:, 2, :3], LAMP*there[:, k], radius=float(q[0, 0, 3]), **({"spread": float(2*np.degrees(np.arccos(np.clip(q[0, 3, 3], -1, 1))))} if aimed else {}))
            if n > 64: self.say(f"Of {n} lamps the 64 brightest come along.")
            if (np.abs(full[:, best, 0, :3]-full[:, best, 1, :3]).max() > 1e-6): self.say("A lamp that is a tube shines from its middle there.")
        suns = [s.sun for s in scenes]; area = float(getattr(scenes[0], "area_radius", 0) or 0)
        if area: shines("sun", "point", [s.area_position for s in scenes], [(0, 0, -1.)]*len(scenes), [s.sun.color for s in scenes], [SUN*s.sun.power for s in scenes], radius=area)
        elif max(s.power for s in suns) > 0: shines("sun", "sun", np.zeros((len(suns), 3)), -np.array([s.direction for s in suns], float), [s.color for s in suns], [SUN*s.power for s in suns], radius=float(getattr(scenes[0], "softness", .27)))
        above = None if "objects" in data else scenes[0]; stage.sky = round_about(data, over=above); stage.exposure = opened(shot, data)
        if above is not None: skies = [np.r_[tuple(s.horizon), tuple(s.zenith), np.ravel(getattr(s, "atmosphere", ()))] for s in (scenes[0], scenes[-1])]; changes = len(skies[0]) != len(skies[1]) or np.abs(skies[0]-skies[1]).max() > 1e-3
        if changes: self.say("The sky changes during the scene. It keeps how it starts.")
        if (getattr(scenes[0], "_nature", None) or {}).get("water"): self.say("The waves of the water and what it mirrors stay here. It lies flat there.")
        if data.get("volumes") or data.get("weather") or {"volume", "weather"} & getattr(shot, "calls", set()) or getattr(scenes[0], "fog", 0) > .02: self.say("Fog, clouds, rain and snow stay here.")

    def tinted(self, data, clip, now, f):
        """Materials that change during the scene."""
        from .scene import Surface
        for m in {k.split(".")[1] for k in data.get("tracks", {}) if k.startswith("materials.")}:
            rows = [Surface(**({"roughness": .55} | {k: v for k, v in p["materials"][m].items() if k in ("color", "roughness", "metallic", "emission", "reflection")})) for p in now]
            for k, q in enumerate(self.stage.looks):
                if q.of != m: continue
                color = np.array([r.linear_rgb() for r in rows], float)
                for what, v in (("color", np.c_[color, np.full(len(rows), q.color[3])]), ("rough", np.array([r.roughness*(1-.9*r.reflection) for r in rows])), ("metal", np.array([r.metallic for r in rows])), ("glow", color*np.array([r.emission for r in rows])[:, None])):
                    if np.ptp(v, axis=0).max() < 1e-4 or what != "glow" and (q.base is not None if what == "color" else q.finish is not None): continue
                    if what == "glow": q.glow = tuple(v[np.argmax(v.max(1))])          # a file holds how strong it gets at most, and shares of that
                    clip.tracks.append((k, what, f, v.astype("f4")))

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
        for some, look in ((~dark, piece.look), (dark, back)): own, f = np.unique(piece.f[some], return_inverse=True); out.append(Piece(piece.p[own], piece.n[own], f.reshape(-1, 3), look, None if look == back else piece.uv[own])); out[-1].source = piece.source[own]
        return out

    def shown(self, mesh, m, name):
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


SIDES = ((0, 1, 0), (1, 0, 0), (0, -1, 0), (-1, 0, 0), (0, 0, 1), (0, 0, -1))


def developed(c, day):
    """The finish a picture gets, from linear light to what is on the screen, as Core.metal has it."""
    peak = c.max(-1, keepdims=True); smooth = lambda a, b, x: (u := np.clip((x-a)/(b-a), 0, 1))*u*(3-2*u)
    if day:
        c = c+(peak-c)*(.018+.09*smooth(.65, 6, peak))*np.clip(1-3*c.min(-1, keepdims=True)/np.maximum(1e-4, peak), 0, 1); c = c+c*.45*np.exp(-c*17); peak = c.max(-1, keepdims=True); x = c*(1.75*c+.11); hard = x/(x+.52*c+.19); hue = c*((1.75*peak+.11)/(peak*(1.75*peak+.63)+.19)); out = hue+(hard-hue)*(.58+.42*smooth(.8, 5, peak))
    else:
        over = np.maximum(c-.34, 0); soft = np.minimum(c, .34)+.66*over/(over+.66); x = np.maximum(0, peak-.34); hue = c*((.34+.66*x/(x+.66))/np.maximum(peak, .34)); out = soft+(hue-soft)*.35*(1-smooth(1.5, 6, peak))
    return np.maximum(out, 0)**(1/2.2)


@lasting
def undeveloped(of):
    """Linear light from a finished picture. What is all white had about as much as the finish can still tell apart."""
    picture, day = of; y = np.clip(np.asarray(picture, "f8")/255, 0, .992); c = y**2.2
    for _ in range(40): c = np.minimum(c*(np.maximum(y, 1e-4)/np.maximum(developed(c, day), 1e-4))**1.8, 60)
    return c.astype("f4")


def opened(shot, data):
    """How many stops the eye of Ashen opens for a scene at its start. Other programs show light as it is."""
    from .render import glimpses
    from .scene import Shot
    if "objects" not in data:
        if not getattr(shot.frame(0)[0], "daylight", 0): return 0.
        a, b = every(undeveloped, [(np.asarray(im.convert("RGB").resize((160, 90))), True) for im in glimpses([(shot, dict(size="draft", quality="film", bloom=0, **q)) for q in ({}, {"exposure": 0})])]); fits = (a > .02) & (b > .02) & (a < 3) & (b < 3)
        return round(float(np.log2(np.median(a[fits]/b[fits]))), 3) if fits.sum() > 100 else 0.
    if "exposure" in data.get("light", {}): return float(data["light"]["exposure"]) if not isinstance(data["light"]["exposure"], str) else -1.
    still = {**shot.written, "light": {**data.get("light", {}), "exposure": 0}}; day = bool(getattr(shot.frame(0)[0], "daylight", 0))
    a, b = every(undeveloped, [(np.asarray(im.convert("RGB").resize((160, 90))), d) for im, d in zip(glimpses([(q, dict(size="draft", quality="film", bloom=0)) for q in (Shot(shot.written), Shot(still))]), (day, True))]); fits = (a > .02) & (b > .02) & (a < 3) & (b < 3)
    return round(float(np.log2(np.median(a[fits]/b[fits]))), 3) if fits.sum() > 100 else 0.


def round_about(data, tall=512, over=None):
    """The sky of a scene at its start as one picture all round, in linear light. `over` is what a Python shot draws, whose sky is taken as it is."""
    from .render import glimpses
    from .scene import Shot as Own

    class Shot(Own):
        def frame(self, *args, **more):
            scene, view = super().frame(*args, **more)
            if over is not None:
                vars(scene).update({k: v for k, v in vars(over).items() if k not in ("objects", "lamps", "actions", "passage", "still", "surface_time", "focus_m", "aperture_mm", "towns", "drivers", "plant_eyes")})
                if len(getattr(scene, "atmosphere", ())): scene.atmosphere = np.array(scene.atmosphere, "f4"); scene.atmosphere[6, 3] = -1
            return scene, view
    base = {"version": "1", "duration": 1, "aspect": "square", "materials": {"m": {"color": "#000000"}}, "objects": {"m": {"shape": "box", "material": "m", "scale": [.001]*3, "position": [0, 0, -9000], "casts_shadow": False}}, **{k: data[k] for k in ("world", "season") if k in data}, "light": {**data.get("light", {}), "exposure": 0}}
    shots = [(Shot({**base, "camera": {"eye": [0, 0, 2], "target": [d[0], d[1]+1e-4*(d[2] != 0), 2+d[2]], "fov": 90}}), dict(size="draft", quality="film", bloom=0)) for d in SIDES]
    day = bool(getattr(shots[0][0].frame(0)[0], "daylight", 0)); faces = np.stack(every(undeveloped, [(np.asarray(im.convert("RGB")), day) for im in glimpses(shots)])); wide = faces.shape[1]
    a, b = (np.arange(2*tall)+.5)/(2*tall)*2*np.pi-np.pi, np.pi/2-(np.arange(tall)+.5)/tall*np.pi; way = np.stack((-np.cos(b)[:, None]*np.sin(a), -np.cos(b)[:, None]*np.cos(a), np.repeat(np.sin(b)[:, None], 2*tall, 1)), -1); out = np.zeros((tall, 2*tall, 3), "f4")      # the middle looks to the front, -y, as one who stands inside sees it
    for d, face in zip(np.array(SIDES, float), faces):
        front = unit((d+[0, 1e-4*(d[2] != 0), 0])[None])[0]; right = unit(np.cross(front, (0, 0, 1.))[None])[0]; up = np.cross(right, front); deep = way @ front; x, y = way @ right/np.maximum(deep, 1e-9), way @ up/np.maximum(deep, 1e-9); own = (deep > 0) & (np.abs(x) <= 1.0005) & (np.abs(y) <= 1.0005); u, v = (x[own]+1)/2*wide-.5, (1-y[own])/2*wide-.5
        out[own] = np.stack([map_coordinates(face[..., k], [v, u], order=1, mode="nearest") for k in range(3)], 1)
    return out


def belongings(shot, key, first, seen, k, grow):
    """All that is drawn for a thing, such as a building with its signs or a car with its glass and wheels, each with how it lies in the
    frame of the thing, or None where it is that frame. Then how many more there are in swarms of many copies."""
    from .ways import frames
    own = seen[k]
    if not len(getattr(own, "records", (0,))): return [], 0                          # it stands nowhere, as a cover that found no spot
    R, T = frames(shot.data, key, first); item = first["objects"][key]; which = int(getattr(own, "rows", (0,))[0]) if hasattr(own, "records") else 0      # copies are cut as finely as they are seen, and this one is there with all its parts
    turn = R[which] @ (rotate(*item.get("rotation", ()))*np.asarray(grow, float)); at = R[which] @ np.asarray(item.get("position", (0, 0, 0)), float)+T[which]; parts, many = [], 0
    for one in (own, *seen[len(first["objects"]):]):
        name = str(getattr(one, "owner", None))
        if one is not own and name != key:
            if name.startswith(key+".") and name not in first["objects"]: many += len(getattr(one, "records", (0,)))
            continue
        rows = getattr(one, "records", None); row = 0
        if rows is not None and one is not own and not len(rows): continue
        if rows is not None and one is not own:
            ids = getattr(one, "ids", None); row = which
            if item["shape"] == "car":
                if which not in ids: continue
                row = int(np.flatnonzero(ids == which)[0])
            elif ids is not None or hasattr(one, "who") or len(rows) != len(R): many += len(rows); continue
        if ".steam" in (getattr(one, "known_as", None) or ""): many += 1; continue
        place = np.c_[one.transform, one.position] if rows is None else rows[row, :12].reshape(3, 4).astype(float)
        way = np.linalg.solve(turn, np.c_[place[:, :3], place[:, 3]-at]); parts.append((one, None if np.abs(way-np.eye(3, 4)).max() < 1e-4 else way.round(6)))
    return parts, many


def lying(mesh, way):
    """A mesh turned and shifted within the frame of what it belongs to."""
    if way is None: return mesh
    out = copy(mesh); out.positions = (mesh.positions @ way[:, :3].T+way[:, 3]).astype("f4"); out.normals = unit(mesh.normals @ np.linalg.inv(way[:, :3])).astype("f4"); return out


def gathered(shot, key, first, seen):
    """The crowd in its own frame. The drawing already holds every copy in world space."""
    from .flatten import dressed
    from .scene import placed
    from .ways import frames
    R, T = frames(shot.data, key, first); at, turn = placed(first["objects"][key])
    origin, back = R[0] @ at+T[0], np.linalg.inv(R[0] @ turn)
    points, normals, colors, corners, start = [], [], [], [], 0
    for group in seen:
        if getattr(group, "owner", None) != key or not hasattr(group, "who"): continue
        mesh = group.mesh
        for row in group.records[group.who < shot.crowds[key].count]:
            place = row[:12].reshape(3, 4); A = back @ place[:, :3]
            p, n = mesh.positions, mesh.normals
            if hasattr(mesh, "stride"):                     # two keys of a walk, mixed on the chip
                a, b, u = row[24:27]
                p, n = ((1-u)*v[int(a):int(a)+mesh.stride]+u*v[int(b):int(b)+mesh.stride] for v in (p, n))
            ink = mesh.surface[:len(p)].copy()
            if row[30] == -21: dressed(ink[None, :, :3], mesh.surface[:len(p)], row[None])
            points.append(p @ A.T+back @ (place[:, 3]-origin)); normals.append(unit(n @ np.linalg.inv(A)))
            colors.append(ink); corners.append(mesh.corners.astype(np.int64)+start); start += len(p)
    return np.concatenate(points), np.concatenate(normals), np.concatenate(colors), np.concatenate(corners), None, None


def still(mesh):
    """Work the shapes into the resting mesh before bending it on its bones."""
    if not hasattr(mesh, "rest"): return mesh
    out = copy(mesh.rest); out.positions, out.normals = mesh.rest.positions.copy(), mesh.rest.normals.copy()
    for first, count, much in mesh.amounts: row = mesh.shapes[first:first+count]; out.positions[row["at"]] += much*row["p"]; out.normals[row["at"]] += much*row["n"]
    if mesh.bones is not None:
        from .model import bent
        turns = mesh.bones.copy(); turns[:, :, 3] = 0
        out.positions, out.normals = bent(out.positions, mesh.skin, mesh.bones), unit(bent(out.normals, mesh.skin, turns))
    return out


def plain(mesh, look):
    """A mesh with one material. Corners that say the same are one point."""
    p, n = mesh.positions, mesh.normals; uv = np.ascontiguousarray(mesh.wrap[:, :2]) if hasattr(mesh, "wrap") else None
    if hasattr(mesh, "corners"): f = np.asarray(mesh.corners).reshape(-1, 3); n = unit(n)
    else: _, one, f = np.unique(np.round(np.c_[p/max(np.abs(p).max(), 1e-9)*1e5, unit(n)*1e3, getattr(mesh, "ways", p[:, :0])]).astype(int), axis=0, return_index=True, return_inverse=True); p, n, f = p[one], unit(n[one]), f.reshape(-1, 3)
    out = Piece((p @ TURN.T).astype("f4"), (n @ TURN.T).astype("f4"), f, look, uv); out.source = np.arange(len(p)) if hasattr(mesh, "corners") else one; return out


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
        if sys.platform != "linux" and not clay.LIBRARY.exists(): raise Problem("name", "Exporting a sculpture needs an Apple Silicon Mac, after ./run.sh setup. Models and scenes made of shapes export here")
        o.sculpture(sculpture.load(name), name)
    if name in sculpture.names(): out["sculpture"] = sculpted
    if name in figures.names(): out["figure"] = lambda o: o.figure(figures.load(name), name)
    if name in models.names(): out["model"] = lambda o: o.model(models.load(name), name)
    if name in scenes() or re.fullmatch(r"[0-9a-f]{20}", name): out["scene"] = lambda o: o.scene(load(name), name if name in scenes() else f"scene-{name[:8]}")
    return out


def radiance(picture, path):
    """A picture in linear light as an .hdr file, which every 3D program takes for a sky."""
    top = picture.max(-1); m, e = np.frexp(top); k = np.where(top > 1e-32, m*256/np.maximum(top, 1e-32), 0); dots = np.concatenate((np.clip(picture*k[..., None], 0, 255), np.where(top > 1e-32, e+128, 0)[..., None]), -1).astype("u1")
    put(path, f"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y {len(dots)} +X {dots.shape[1]}\n".encode()+dots.tobytes())


def heard(what, long, way):
    """The sound of a take, a movie or a sound file, for as long as a scene runs."""
    from . import sound
    if (TAKES/what).is_dir() and "/" not in what: file = next((p for p in (TAKES/what/"sound.wav",) if p.is_file()), None) or sound.from_take(TAKES, what)
    elif way == "cli": file = Path(what).expanduser()
    else: raise Problem("sound", "Give the ID of a take that has the sound")
    if not file.is_file(): raise Problem("sound", f"No file at {file}")
    import media
    if not media.info(file)["sound"]: raise Problem("sound", f"{file.name} has no sound")
    return glb.Sound(slug(file.stem, "sound"), sound.recorded(file, seconds=long or np.inf), sound.RATE)


def export(what, format="glb", triangles=None, full=False, move=None, kind=None, sound=None, way="cli"):
    """Write one thing as a file for other programs. `what` is a name, or a scene as data."""
    from . import blender, places, taught
    from .agent import decode, own_pictures
    from .cloth import LIBRARY
    from .models import stamp
    from .place import AWAY
    begun = perf_counter(); format = format.lower().lstrip("."); end = "."+format; out = Out(FULL if full else triangles, move, usd.fitted if format == "usdz" else None); name, given = what, what; source = str(Path(what).expanduser().resolve()) if isinstance(what, str) and what.endswith((".json", ".py")) else what

    def ask(**q):
        if way == "mcp": return {"tool": "ashen_export", "arguments": {"name": given, **q}}
        if way == "call": return {"action": "export", "name": given, **q}
        return " ".join(["./run.sh agent export", shlex.quote(str(given)), *(f"--{k}" if v is True else f"--{k} {shlex.quote(str(v))}" for k, v in q.items() if v is not None and v is not False)])
    adapter = format not in ("glb", "usdz") and end in taught.writes()
    if adapter and way != "cli":
        raise Problem("format", "Use Python file adapters on the command line with ./run.sh agent export")
    known = format in FORMATS or adapter
    if not known and not (end in blender.WRITES and blender.found()):
        if way != "cli": raise Problem("format", f"Ashen writes {', '.join([*FORMATS, *(k[1:] for k in taught.writes())])}. It can be taught {end} from the command line with ./run.sh agent export NAME --format {format}")
        retry = ask(format=format, kind=kind, triangles=triangles, full=full, move=move, sound=sound)
        return {**taught.lesson(end, "write", retry), "or": f"Or export a .glb, which most programs open"+(f", and let Blender turn that into {end}" if end in blender.WRITES else "")+"."}
    program = way == "cli" and isinstance(what, str) and what.endswith(".py") and Path(what).expanduser().is_file()      # asked for in a shell, as with ./run.sh shot
    if isinstance(what, str) and what.endswith(".json") and way == "cli":
        name, what = slug(Path(what).stem, "scene"), decode(Path(what).expanduser().read_bytes())
        if not isinstance(what, dict): raise Problem("name", f"{given} holds no scene")
    elif isinstance(what, dict): name = "scene-"+sha256(json.dumps(what, sort_keys=True).encode()).hexdigest()[:8]
    if isinstance(what, str) and what.endswith(".py") and not program: raise Problem("name", f"No file at {what}" if way == "cli" else "A Python shot is a program, so it only leaves from the command line: ./run.sh agent export SHOT.py")
    if program:
        from .direct import Script
        name, chosen, found = slug(Path(what).stem, "shot"), "scene", {}; take = lambda o: o.script(Script(str(Path(what).expanduser())), name)
    elif isinstance(what, dict):
        if way != "cli": own_pictures(what, None)
        chosen, take = "scene", lambda o: o.scene(what, name)
    elif isinstance(what, str) and Path(what).suffix and Path(what).expanduser().is_file() and way == "cli":      # a file of any program, straight into another kind
        from . import connect
        name = slug(Path(what).stem, "world"); chosen, found = "world", {}
        def take(o):
            with taught.asking(True): o.stage = connect.opened(what)
            o.whole = o.stage.triangles; o.left += o.stage.notes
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
    take(out); stage = out.stage
    if sound: stage.sounds.append(heard(sound, out.seconds or max((c.seconds for c in stage.clips), default=0), way))
    elif chosen == "scene": out.say("No sound comes along. To take it, pass the take or the movie that has it with sound.")
    clips = {c.name: c for c in stage.clips}; plays = stage.clips
    if not stage.triangles: raise Problem("name", f"Nothing in {name} has a surface another program could show"+(". "+" ".join(out.left[:3]) if chosen == "world" and out.left else ""))
    out.has(clips)
    if format == "usdz":
        can = {k: c for k, c in clips.items() if usd.played(stage, c)}; k = move or ("walk" if "walk" in can else next(iter(can), None)); plays = [can[k]] if k in can else []
        if clips and not plays: out.say(f"A .usdz cannot show what moves in {k or name}, so this one keeps still.")
        elif len(can) > 1: out.say(f"A .usdz plays one clip, and this one plays {k}. Choose another with move, or take a .glb, which holds all of them.")
        if any(what == "shapes" for c in stage.clips for _, what, *_ in c.tracks): out.say("A .usdz from here has no shapes to blend, so a face keeps still. A .glb has them.")
    stands = format in shell.KINDS and not adapter; stood = [clips[move]] if move in clips else [] if len(clips) > 1 else [*clips.values()]
    if stands: out.say(f"A .{format} holds surfaces that keep still, as they stand {f'halfway through {move}' if move in clips else 'at the start'}. Bones, moves, lamps, cameras and the sky stay here. A .glb has them.")
    # A file takes the place of an earlier one only when that is the same thing with the same settings, and as Ashen left it.
    base = "-".join([name, *([chosen] if isinstance(what, str) and len(found) > 1 else ()), *([slug(move, "move")] if move and (format == "usdz" or stands) else ()), *(["full"] if full else [str(triangles)] if triangles else ())])
    mine = sha256(json.dumps([chosen, source, move if format == "usdz" or stands else None, out.asked, sound], sort_keys=True).encode()).hexdigest()
    with alone(HOME):
        HOME.mkdir(parents=True, exist_ok=True); made = read(HOME/".made.json")
        new = HOME/f"{NEW}{os.urandom(6).hex()}-{base}.{format}"
        sky = next((q for q in (new.with_suffix(".hdr"),) if stage.sky is not None and not stands), None); sides = {}
        def beside(e): sides[e] = new.with_name(new.stem+e); return sides[e], base+e
        try:
            if sky: radiance(stage.sky, sky)
            song = new.with_suffix(".wav") if stage.sounds and (chosen == "scene" or chosen == "world") else None
            if song: song.write_bytes(glb.wave(stage.sounds[-1]))
            if format == "glb": size = glb.write(stage, new)
            elif format == "usdz": size = usd.write(stage, new, next(iter(plays), None), out.say)
            elif stands: shell.write(stage, new, format, stood, clips[move].seconds/2 if move in clips else 0, beside, out.say); size = new.stat().st_size
            else:
                if adapter:
                    with taught.asking(way == "cli"): taught.write(stage, new, end)
                else:
                    bridge = new.with_suffix(".glb")
                    try: glb.write(stage, bridge); song and song != bridge.with_suffix(".wav") and song.replace(bridge.with_suffix(".wav")); blender.turn(bridge, new, sky)
                    finally: bridge.unlink(missing_ok=True)
                size = new.stat().st_size
            every = [(new, "."+format), *([(sky, ".hdr")] if sky else []), *([(song, ".wav")] if song else []), *((q, e) for e, q in sides.items())]; free = lambda p, e: not os.path.lexists(p) or made.get(p.name) == [mine, stamp(p)] or e != "."+format and (made.get(p.name) or [0, 0])[1] == stamp(p) and p.read_bytes() == next(q for q, b in every if b == e).read_bytes()
            stem = next(q for q in (f"{base}{f'-{k}' if k > 1 else ''}" for k in count(1)) if all(free(HOME/(q+e), e) for _, e in every))      # looked for once it is written, as somebody may have saved theirs meanwhile
            if sides and stem != base: [q.write_bytes(q.read_bytes().replace(f" {base}{e}".encode(), f" {stem}{e}".encode(), n)) for q, some, n in ((new, [".mtl"], 1), (sides[".mtl"], sides, -1)) for e in some]      # they call each other by name
            left = {stem+e: [mine, stamp(q)] for q, e in every}; [os.replace(q, HOME/(stem+e)) for q, e in every]; file, heaven, tune = (HOME/(stem+e) for e in ("."+format, ".hdr", ".wav"))
        finally: [q.unlink(missing_ok=True) for q in (new, new.with_suffix(".hdr"), new.with_suffix(".wav"), *sides.values())]
        put(HOME/".made.json", json.dumps({**{k: v for k, v in made.items() if (HOME/k).exists()}, **left}))
    same = {**({"kind": kind} if kind else {}), **({"move": move} if move else {})}; other = next(f for f in FORMATS if f != format); lighter = stage.triangles < out.whole*.98
    return {"file": str(file), "opens": f"This .{format} {FORMATS[format]}." if format in FORMATS else f"Written the way {taught.rows()[end]['write']} says. Open it where it belongs and compare it with a picture from here." if end in taught.writes() else "Blender wrote this from what Ashen gave it.", "kind": chosen, **({"sky": str(heaven)} if sky else {}), **({"sound": str(tune)} if song else {}), **({"beside": [str(HOME/(stem+e)) for e in sides]} if sides else {}), **({"back": f"./run.sh agent bring {shlex.quote(str(file))}"} if chosen == "scene" and not program and format in ("glb", "blend") else {}), "size_mb": round(size/1e6, 2), "triangles": stage.triangles,
            **({"lighter": f"It has {stage.triangles:,} triangles instead of the {out.whole:,} Ashen draws, a size other programs like. Its fine shape is in its pictures. `full` takes every one along, or choose a number with triangles.", "full": ask(format=format, **same, full=True)} if lighter else {}),
            "bones": stage.bones, "clips": [{"name": c.name, "seconds": round(c.seconds, 3), **({"loop": True} if c.loop else {}), **({"metres_per_second": c.speed} if c.speed else {})} for c in plays],
            "left_behind": out.left, "also": ask(format=other, **same), "seconds": round(perf_counter()-begun, 1)}
