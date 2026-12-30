"""A picture as a place. Whatever a picture shows was seen by a camera, and everything in it is a surface that
camera saw. So the reading of a picture is where that camera stood, where the floor ends, and what stands on it:

    {"horizon": 520, "eye": 1.6, "fov": 60, "floor": [[0, 900], [756, 860]],
     "things": {"woman": {"mask": "thing-1.png", "foot": [380, 1180], "does": ["breathe", "look", "blink"]}}}

Points are in pixels of the picture. From these the floor lies flat, the walls rise from its edge, each thing stands at
its own distance with its own relief, and what it hid is painted in behind it. Seen from where the picture was taken
it is the picture again, to the pixel. Life is a sum of slow waves the GPU adds up, so a place costs no more in motion."""
import ctypes as ct
from functools import cached_property, lru_cache
from hashlib import sha1
import json
from pathlib import Path
import sys
from zipfile import BadZipFile

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_dilation, distance_transform_edt, gaussian_filter as blur, map_coordinates, zoom

from .bring import part_from
from .model import Moved, Solid
from .once import reads
from .paint import Paint, bleed
from .schema import Problem
from .shared import alone, put, read, said
from .threads import Library

DOES = ("breathe", "look", "blink", "float", "sway", "flutter", "glow")
LOOK = np.dtype([("at", "<u4"), ("p", "<f4", 3), ("n", "<f4", 3)])
FINE, WIDEN = 4200, .16                           # dots along the longer side of what is painted, and how far the picture goes on past its frame
light = lambda c: np.where(c < .04045, c/12.92, ((np.maximum(c, 0)+.055)/1.055)**2.4)          # colours mix as light
shown_as = lambda c: np.where(c < .0031308, c*12.92, 1.055*np.maximum(c, 0)**(1/2.4)-.055)
smooth = lambda x, a, b: (lambda q: q*q*(3-2*q))(np.clip((x-a)/(b-a), 0, 1))


# ---- the native helpers ------------------------------------------------------------------------
AWAY = "Pictures become places on a Mac, and this computer cannot build one. Build it on a Mac with the same version of Ashen, then copy its folder from takes/places there to takes/places here"


@lru_cache(None)
def _linux_library():
    """On Linux the painting of hidden parts is compiled on first use, as cloth is. Vision has no counterpart here."""
    import hashlib, platform, shutil, subprocess, tempfile
    from .cloth import LIBRARY
    include = LIBRARY.parents[1]/"linux/native"; source = include/"picture.cpp"; header = include/"dispatch/dispatch.h"
    key = hashlib.sha256(source.read_bytes()+header.read_bytes()).hexdigest()[:16]
    target = LIBRARY.parent/f"picture-{platform.machine()}-{key}.so"
    if target.is_file(): return target
    compiler = shutil.which("g++") or shutil.which("clang++")
    if not compiler: raise Problem("place", "A place from a picture on Linux needs a C++17 compiler. Install g++ or clang++ and retry")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as work:          # concurrent builds never open a half-linked library
        output = Path(work)/"picture.so"
        build = subprocess.run([compiler, "-std=c++17", "-O3", "-fPIC", "-shared", "-pthread", "-I", include, source, "-o", output], capture_output=True, text=True)
        if build.returncode: raise Problem("place", f"Could not build the picture helpers with {compiler}. {build.stderr.strip()[-400:]}")
        output.replace(target)
    return target


def native():
    from .cloth import LIBRARY
    try: lib = Library(_linux_library()) if sys.platform == "linux" else ct.CDLL(str(LIBRARY)); lib.ashen_picture_fill; return lib
    except (OSError, AttributeError): raise Problem("place", AWAY) from None


def notice(rgb):
    """What this Mac sees by itself: a mask for each thing that stands out, and the joints and eyes of people."""
    h, w = rgb.shape[:2]; lib = native()
    if not hasattr(lib, "ashen_picture_notice"): return np.zeros((0, h, w), "f4"), {"people": [], "faces": []}      # Linux has no Vision: outline what stands in front yourself
    a = np.dstack((np.round(rgb*255).astype("u1"), np.full((h, w), 255, "u1"))); masks = np.zeros((12, h, w), "f4"); words = ct.create_string_buffer(1 << 18)
    n = lib.ashen_picture_notice(a.ctypes.data_as(ct.c_void_p), w, h, masks.ctypes.data_as(ct.c_void_p), 12, words, ct.c_size_t(len(words)))
    return masks[:max(0, n)], json.loads(words.value or b"{}")


def fill(rgb, hole, known, most=1300):
    """Paint the hole with what the known part of the picture is made of."""
    h, w = hole.shape
    if not hole.any(): return rgb
    k = min(1., most/max(h, w)); size = (max(8, round(w*k)), max(8, round(h*k))); im = lambda a, how: np.asarray(Image.fromarray(a).resize(size, how))
    small = np.stack([im((rgb[..., c]*known).astype("f4"), Image.BOX) for c in range(3)]+[im(known.astype("f4"), Image.BOX)], 2) if k < 1 else np.dstack((rgb*known[..., None], known)).astype("f4")
    ok = small[..., 3] > .5; a = np.zeros((*ok.shape, 4), "f4"); a[..., :3] = small[..., :3]/np.maximum(small[..., 3:], 1e-3); gap = (im(hole.astype("u1")*255, Image.BOX) > 0 if k < 1 else hole).copy(); ok = ok & ~gap
    if ok.sum() < 200: return rgb
    a, gap, ok = np.ascontiguousarray(a), np.ascontiguousarray(gap | (small[..., 3] <= .5) & gap, "u1"), np.ascontiguousarray(ok, "u1")
    native().ashen_picture_fill(a.ctypes.data_as(ct.c_void_p), gap.ctypes.data_as(ct.c_void_p), ok.ctypes.data_as(ct.c_void_p), size[0], size[1])
    big = np.stack([np.asarray(Image.fromarray(a[..., c]).resize((w, h), Image.BICUBIC)) for c in range(3)], 2) if k < 1 else a[..., :3]
    return np.where(hole[..., None], np.clip(big, 0, 1), rgb)


def spread(a, hole):
    """Values round a hole carried smoothly into it: what they are in the hole."""
    from scipy.sparse import coo_matrix, diags
    from scipy.sparse.linalg import splu
    own = np.full(hole.shape, -1); y, x = np.nonzero(hole); own[y, x] = np.arange(len(y)); h, w = hole.shape; links, b, n = [], np.zeros((len(y), a.shape[2])), np.zeros(len(y))
    for dy, dx in ((0, 1), (1, 0), (0, -1), (-1, 0)):
        Y, X = y+dy, x+dx; ok = (Y >= 0) & (Y < h) & (X >= 0) & (X < w); Y, X = np.clip(Y, 0, h-1), np.clip(X, 0, w-1); mine = ok & hole[Y, X]; edge = ok & ~hole[Y, X]; n += ok; links.append((np.flatnonzero(mine), own[Y, X][mine])); b[edge] += a[Y, X][edge]
    r, c = (np.concatenate(k) for k in zip(*links)); return splu((diags(n)-coo_matrix((np.ones(len(r)), (r, c)), (len(y),)*2)).tocsc()).solve(b)


def strands_through(rgb, hole, known, size):
    """Hair goes on in a hole the way it runs round it: every spot takes its colour from both ends of the strand it lies on. `size` is how many pixels a centimetre has."""
    known = known & ~hole
    if not hole.any() or not known.any(): return rgb
    y, x = np.nonzero(hole); m = int(size); box = np.s_[max(0, y.min()-m):y.max()+m, max(0, x.min()-m):x.max()+m]; whole, rgb, hole, known = rgb, rgb[box], hole[box], known[box]; free = hole | ~known
    g = blur(rgb.mean(2)*known, 1.)/np.maximum(blur(known.astype(float), 1.), 1e-3); gy, gx = np.gradient(g); sure = (distance_transform_edt(known) > 3).astype(float); s = .24*size; m = blur(sure, s)+1e-6; c, d, e = (blur(v*sure, s)/m for v in (gx*gx-gy*gy, 2*gx*gy, gx*gx+gy*gy))
    near = distance_transform_edt(~free) < 4; open_ = free | near; field = np.dstack((c, d))/(e+1e-7)[..., None]; field[open_] = spread(field, open_); way = .5*np.arctan2(field[..., 1], field[..., 0])+np.pi/2; y, x = np.nonzero(hole); tint = np.where(free[..., None], 0., rgb); tint[free] = spread(rgb, free); got, much = tint[y, x]/(8*size), 1/(8*size)      # along the strands is across their slope
    for sign in (1, -1):
        p = np.stack((y, x), 1).astype(float); ahead = sign*np.stack((np.sin(way[y, x]), np.cos(way[y, x])), 1); run, bent = np.zeros((2, len(y))); go = np.arange(len(y))
        for _ in range(4*max(hole.shape)):
            q = np.clip(np.round(p[go]).astype(int), 0, np.array(hole.shape)-1); on = open_[q[:, 0], q[:, 1]]; go, q = go[on], q[on]
            if not len(go): break
            t = way[q[:, 0], q[:, 1]]; v = np.stack((np.sin(t), np.cos(t)), 1); v *= np.sign((v*ahead[go]).sum(1)+1e-9)[:, None]; v = .7*ahead[go]+.3*v; v /= np.linalg.norm(v, axis=1, keepdims=True); bent[go] += np.arccos(np.clip((v*ahead[go]).sum(1), -1, 1)); ahead[go] = v; p[go] += v; run[go] += 1
        w = np.exp(-(bent/1.6)**4)/(1+run); w[go] = 0; got = got+w[:, None]*np.stack([map_coordinates(rgb[..., k], p.T, order=1, mode="nearest") for k in range(3)], 1); much = much+w      # one that goes round and round in the hole tells nothing
    out = whole.copy(); part = out[box]; part[y, x] = got/much[:, None]; return out


def finer(rgb, k, strength=1.):
    """More dots, with the edges pulled tight."""
    if k <= 1: return rgb
    size = (round(rgb.shape[1]*k), round(rgb.shape[0]*k)); big = np.stack([np.asarray(Image.fromarray(rgb[..., c].astype("f4")).resize(size, Image.BICUBIC)) for c in range(3)], 2)
    tone = big.mean(2).astype("f4").copy(); was = tone.copy(); native().ashen_picture_sharpen(tone.ctypes.data_as(ct.c_void_p), size[0], size[1], int(4+3*k), ct.c_float(.4*k), ct.c_float(900.))
    crisp = tone-was; return np.clip(big+(strength*crisp+.25*(tone-blur(tone, 1.6*k)))[..., None], 0, 1)


# ---- light that runs along its streaks ----------------------------------------------------------------
def streaks(rgb):
    """How much each pixel belongs to a glowing streak: a ribbon, a trail or a river of lights. Straight beams of a building do not count."""
    k = max(rgb.shape[:2])/1000; a = rgb.max(2); glow = np.clip((blur(a, k)-blur(a, 14*k)*1.05)/.18, 0, 1); gy, gx = np.gradient(blur(a, 1.5*k)); xx, yy, xy = (blur(v, 5*k) for v in (gx*gx, gy*gy, gx*gy))
    sure = np.sqrt((xx-yy)**2+4*xy**2)/(xx+yy+2e-5); way = .5*np.arctan2(2*xy, xx-yy); lean = np.minimum(np.abs(np.cos(way)), np.abs(np.sin(way))); return blur(glow*np.clip((sure-.55)/.3, 0, 1)*np.clip((lean-.03)/.12, 0, 1), 1.2*k)


def along(streak, start, size=360):
    """How far every pixel is from `start` by way of the streaks, in pixels."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    h, w = streak.shape; k = max(1, max(h, w)/size); a = np.asarray(Image.fromarray(streak.astype("f4")).resize((round(w/k), round(h/k)), Image.BOX)); H, W = a.shape; cost = (1/(.12+np.clip(a*2.5, 0, 1))).ravel(); n = np.arange(H*W).reshape(H, W); links = []
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1), (1, 2), (2, 1), (1, -2), (2, -1)): p, q = n[:H-dy, max(0, -dx):W-max(0, dx)].ravel(), n[dy:, max(0, dx):W+min(0, dx)].ravel(); links.append((np.hypot(dy, dx)*(cost[p]+cost[q])/2, p, q))
    v, p, q = (np.concatenate(c) for c in zip(*links)); at = n[int(np.clip(start[1]/k, 0, H-1)), int(np.clip(start[0]/k, 0, W-1))]; far = dijkstra(coo_matrix((v, (p, q)), shape=(H*W,)*2).tocsr(), directed=False, indices=at).reshape(H, W)*k
    return np.asarray(Image.fromarray(blur(far, 1).astype("f4")).resize((w, h), Image.BICUBIC), float)


# ---- the camera that took it -----------------------------------------------------------------------
class Lens:
    """Where the camera of the picture stood and which way each of its pixels looks. It stands at x 0, y 0, `eye` metres up, and looks along +y."""

    def __init__(self, size, fov, horizon, eye):
        self.w, self.h = size; self.fov, self.eye = float(fov), float(eye); self.f = self.h/2/np.tan(np.radians(fov)/2); self.pitch = np.arctan((self.h/2-horizon)/self.f); self.at = np.array([0, 0, self.eye])

    def rays(self, x, y):
        r, u = (np.asarray(x, float)-self.w/2)/self.f, (self.h/2-np.asarray(y, float))/self.f; c, s = np.cos(self.pitch), np.sin(self.pitch)
        return np.stack((r, c+u*s, u*c-s), -1)

    def ground(self, x, y, far):
        """The point of the floor a pixel shows, or the one it nears at `far` metres."""
        d = self.rays(x, y); s = np.where(d[..., 2] < -1e-6, self.eye/np.maximum(-d[..., 2], 1e-6), 1e9); s = np.minimum(s, far/np.maximum(d[..., 1], 1e-3)); return d[..., :2]*s[..., None]


def rising(edge, d, s):
    """How far along each ray it meets a wall that rises from a line on the floor. Rays that miss it go `s` far."""
    for a, b in zip(edge[:-1], edge[1:]):
        v = b-a; cross = d[..., 0]*v[1]-d[..., 1]*v[0]; ok = np.abs(cross) > 1e-9; q = np.where(ok, cross, 1); t = (a[0]*v[1]-a[1]*v[0])/q; u = (a[0]*d[..., 1]-a[1]*d[..., 0])/q
        s = np.where(ok & (t > .05) & (u >= -1e-6) & (u <= 1+1e-6), np.minimum(s, t), s)
    return s


class Room:
    """The floor, the walls that rise from its edge and the ceiling, as a distance along each ray: whichever comes first."""

    def __init__(self, lens, reading):
        self.lens, self.far, self.flat = lens, float(reading.get("far", 60)), reading.get("backdrop"); line = np.array(sorted(reading["floor"]), float)
        if len(line) == 1: line = np.array([[0, line[0, 1]], [lens.w, line[0, 1]]])
        self.line = line; edge = lens.ground(line[:, 0], line[:, 1], self.far); ends = [(edge[0]-edge[1])/max(np.linalg.norm(edge[0]-edge[1]), 1e-9), (edge[-1]-edge[-2])/max(np.linalg.norm(edge[-1]-edge[-2]), 1e-9)]
        self.edge = np.vstack((edge[0]+ends[0]*self.far*.5, edge, edge[-1]+ends[1]*self.far*.5)); self.top = None
        if (c := reading.get("ceiling")):
            x, y = np.array(c, float)[len(c)//2]; d = lens.rays(x, y); self.top = float(lens.eye+d[2]*self.wall(d[None])[0])

    def wall(self, d):
        """How far along each ray the nearest wall stands."""
        if self.flat: return self.flat/np.maximum(d[..., 1], 1e-3)
        return rising(self.edge, d, self.far/np.maximum(d[..., 1], 1e-3))

    def floor(self, d): return np.full(d.shape[:-1], 1e9) if self.flat else np.where(d[..., 2] < -1e-6, self.lens.eye/np.maximum(-d[..., 2], 1e-6), 1e9)

    def reach(self, d):
        if self.flat: return self.flat/np.maximum(d[..., 1], 1e-3)                # no floor to see, so all of it hangs like a backdrop
        s = np.minimum(self.wall(d), self.floor(d))
        if self.top is not None and self.top > self.lens.eye+.05: s = np.minimum(s, np.where(d[..., 2] > 1e-6, (self.top-self.lens.eye)/np.maximum(d[..., 2], 1e-6), 1e9))
        return s


# ---- what stands in it ------------------------------------------------------------------------------
def polygon(size, points):
    m = Image.new("L", size); ImageDraw.Draw(m).polygon([tuple(map(float, p)) for p in points], fill=255); return np.asarray(m) > 0


def mask_of(q, rgb, here, name):
    """How much of each pixel belongs to a thing: what the Mac noticed, or the outline someone drew, settled by colour."""
    h, w = rgb.shape[:2]
    if "outline" in q:
        m = polygon((w, h), q["outline"]); tall = np.ptp(np.nonzero(m.any(1))[0]) if m.any() else 0
        if tall < 4: raise Problem("set."+name, "Its outline holds nothing. Give at least three points, [x, y] in pixels of the picture")
        if not card(q):
            loose = max(2, .02*tall); deep, away = distance_transform_edt(m), distance_transform_edt(~m); y0, y1, x0, x1 = box(away < 4*loose, 1); part = np.s_[y0:y1, x0:x1]
            a = np.zeros((h, w)); a[part] = part_from(np.dstack((rgb[part], np.ones(m[part].shape))), deep[part] > 1.6*loose, away[part] > loose)
            if (here/"mask-all.png").is_file():                              # the Mac saw its edge better than any color can tell
                seen = np.asarray(Image.open(here/"mask-all.png").convert("L"), float)/255*(away <= loose)
                if (seen[m] > .5).mean() > .55: a = seen
            m = a
        else: m = blur(m.astype(float), .7)
    else: m = np.asarray(Image.open(here/q["mask"]).convert("L"), float)/255
    for k, sign in (("add", 1), ("cut", -1)):
        for p in q.get(k, []): e = blur(polygon((w, h), p).astype(float), .7); m = np.maximum(m, e) if sign > 0 else np.minimum(m, 1-e)
    return m


def card(q): return bool(q.get("exact", len(q.get("outline", ())) == 4))              # four corners are a sign, a screen or a picture: flat, and just as drawn


def onward(mask, m):
    """A mask `m` pixels wider on every side. What the frame cuts off goes on the way its edges were going."""
    out = mask.copy(); out[[0, 1, -1, -2]] = out[[2, 2, -3, -3]]; out[:, [0, 1, -1, -2]] = out[:, [2, 2, -3, -3]]
    def up(a):
        """More rows on top, for each stretch of the top row that is covered."""
        w = a.shape[1]; new = np.repeat(a[:1], m, 0); on = np.concatenate(([0], a[0] > .5, [0])); turns = np.flatnonzero(np.diff(on.astype(int))); deep = max(4, round(.05*len(a))); x = np.arange(w)
        if not len(turns): return np.vstack((new, a))
        soft = np.zeros((m, w)); far = np.arange(m, 0, -1)[:, None]
        for x0, x1 in zip(turns[::2], turns[1::2]):
            sides = []
            for edge, way in ((x0, -1), (x1, 1)):
                if edge in (0, w): sides.append(np.full((m, 1), edge*1.+way*w)); continue
                row = a[min(deep, len(a)-1)] > .5; run = np.flatnonzero(np.diff(np.concatenate(([0], row, [0])).astype(int))).reshape(-1, 2); near = run[np.abs(run[:, (way+1)//2]-edge) < 2*deep] if len(run) else run
                lean = float(np.clip((edge-near[np.abs(near[:, (way+1)//2]-edge).argmin(), (way+1)//2])/deep*way, -.3, 1.5)) if len(near) else 0.; sides.append(edge+way*lean*far)
            soft = np.maximum(soft, np.clip(x-sides[0]+.5, 0, 1)*np.clip(sides[1]-x-.5, 0, 1))
        return np.vstack((soft, a))
    for k in range(4): out = np.rot90(up(out), 1)
    return out


def box(m, pad=0):
    y, x = np.nonzero(m.any(1))[0], np.nonzero(m.any(0))[0]; h, w = m.shape; return max(0, y[0]-pad), min(h, y[-1]+1+pad), max(0, x[0]-pad), min(w, x[-1]+1+pad)


class Thing:
    """One thing of the picture: which pixels are its own, where it stands and how it bulges towards the camera."""

    def __init__(self, name, q, mask, room, spots=()):
        self.name, self.q, self.mask, self.hangs = name, q, mask, False; h, w = mask.shape; solid = mask > .5; lens = room.lens
        if solid.sum() < 12: raise Problem("set."+name, "Nothing of it is left. Give its outline again")
        self.box = box(solid); y0, y1, x0, x1 = self.box; rows = np.nonzero(solid.any(1))[0]; low = rows[-1]; self.cut = low >= h-1-.008*h; feet = np.nonzero(solid[max(y0, int(low-.015*(y1-y0))):low+1].any(0))[0]
        foot = q.get("foot") or [float(np.median(feet)), float(low+1)]; self.edge = None
        if isinstance(foot[0], list):                                      # a house touches the ground along a line, and its walls rise from there
            line = np.array(sorted(foot), float); self.edge = lens.ground(line[:, 0], line[:, 1], room.far); self.edge = np.vstack((self.edge[0]-[1e3, 0], self.edge, self.edge[-1]+[1e3, 0])); foot = line[line[:, 1].argmax()]; self.line = line
        self.foot = tuple(map(float, foot)); joints = q.get("joints") or {}; self.round = float(q.get("round", 0 if card(q) else .35)); self.joints = {k: np.array(v[:2], float) for k, v in joints.items()}; self.face = q.get("face")
        if "away" in q: self.away = float(q["away"])
        elif room.flat and self.head_px(): self.away = float(np.clip(lens.f*.15/self.head_px(), .3, .6*room.flat))
        elif room.flat: self.away = .45*room.flat
        elif self.cut and self.face and "foot" not in q: self.away = lens.f*.21/max(self.face[3], 1)      # nobody sees its feet, so go by the size of a head
        else: d = lens.rays(*self.foot); s = float(room.reach(d)); self.hangs = s < float(room.floor(d))*.999; self.away = float(d[1])*s*(.9 if self.cut and "foot" not in q else .97 if self.hangs else 1)      # above the edge of the floor it hangs on the wall
        c = lens.rays((self.box[2]+self.box[3])/2, (self.box[0]+self.box[1])/2); self.away = max(.15, min(self.away, room.far*.98, .97*float(room.wall(c)*c[1]))); d = lens.rays(np.array([self.foot[0]]*2+[x0, x1]), np.array([y0, min(low+1, self.foot[1]), low, low])); p = d*(self.away/d[:, 1:2])
        self.tall, self.wide = float(p[0, 2]-p[1, 2]), float(p[3, 0]-p[2, 0]); self.scale = self.away/lens.f                      # metres in one pixel where it stands
        d = lens.rays(self.foot[0], self.foot[1]); self.at = np.array([d[0]*self.away/d[1], self.away, max(0., lens.eye+d[2]*self.away/d[1])])

    def head_px(self):
        """Half the height of its head in pixels, before anything is known in metres."""
        if self.q.get("head"): return float(self.q["head"][2])
        if self.face: return .72*self.face[3]
        j = self.joints; eyes = [j[k] for k in ("left_eye_joint", "right_eye_joint", "head_joint") if k in j]; return float(np.hypot(*(np.mean(eyes, 0)-j["neck_1_joint"])))*.62 if eyes and "neck_1_joint" in j else 0.

    def stands(self, d):
        """How far along each ray it stands."""
        return self.away/d[..., 1] if self.edge is None else rising(self.edge, d, self.edge[:, 1].max()/np.maximum(d[..., 1], 1e-3))

    def rods(self):
        """Limbs, from the joints the Mac saw: x, y, half as wide, and how far in front of the trunk, all in pixels."""
        j, S = self.joints, 1/self.scale; out = [[np.array(c, float) for c in q] for q in self.q.get("relief", [])]
        if "neck_1_joint" not in j: return out
        get = lambda *n: next((j[k] for k in n if k in j), None); neck = j["neck_1_joint"]; hip = get("root", "left_upLeg_joint", "right_upLeg_joint"); ls, rs = get("left_shoulder_1_joint"), get("right_shoulder_1_joint")
        broad = np.hypot(*(ls-rs))*.5 if ls is not None and rs is not None else .17*S; broad = np.clip(broad, .10*S, .22*S); head = self.head()
        if hip is None: hip = neck+[0, .5*S]
        c = lambda p, r, z=0.: np.array([*p, r, z]); out.append([c(neck+[0, .09*S], broad, -.35*broad), c(hip, .85*broad, -.35*broad)])
        if head is not None: out.append([c(head[0], head[1], -.1*head[1]), c(head[0]+[0, .25*head[1]], head[1]*.92, 0)]); out.append([c(neck, .055*S), c(head[0], .055*S)])
        for side in ("left", "right"):
            for names, wide in ((("shoulder_1_joint", "forearm_joint", "hand_joint"), (.05, .042, .035)), (("upLeg_joint", "leg_joint", "foot_joint"), (.075, .055, .045))):
                line = [(get(f"{side}_{n}"), r*S) for n, r in zip(names, wide)]; line = [(p, r) for p, r in line if p is not None]; rod = []
                for i, (p, r) in enumerate(line):                             # an arm that crosses the trunk lies on it
                    v = hip-neck; u = np.clip((p-neck) @ v/max(v @ v, 1), 0, 1); off = np.hypot(*(p-neck-u*v)); lift = np.sqrt(max(0, broad**2-off**2))*.65 if names[0][0] == "s" and i else 0; rod.append(c(p, r, lift+.3*r))
                if len(rod) > 1: out.append(rod)
        return out

    def head(self):
        """The middle of the head and half its height, in pixels."""
        if (q := self.q.get("head")): return np.array(q[:2], float), float(q[2])
        if self.face: x, y, w, h = self.face; return np.array([x+w/2, y+h*.36]), .72*h
        some = [self.joints[k] for k in ("head_joint", "left_eye_joint", "right_eye_joint", "left_ear_joint", "right_ear_joint") if k in self.joints]
        return (np.mean(some, 0), .13/self.scale) if some else None

    def relief(self):
        """Metres towards the camera at each pixel of its box, round at the edge and led on past it."""
        pad = 12; y0, y1, x0, x1 = self.crop(pad); m = self.mask[y0:y1, x0:x1] > .5; deep = distance_transform_edt(np.pad(m, 1))[1:-1, 1:-1]; most = max(2., min(deep.max(), .5*max(y1-y0, x1-x0)*self.round)); u = np.minimum(blur(deep, .06*most+1), most)
        flat = self.round; D = np.sqrt(np.maximum(most**2-(most-u)**2, 0))*min(1., flat*1.6); y, x = np.mgrid[y0:y1, x0:x1].astype(float)+.5; rods = self.rods()
        if rods:
            E = np.full(m.shape, -np.inf)
            for rod in rods:
                for a, b in zip(rod[:-1], rod[1:]) if len(rod) > 1 else [(rod[0], rod[0])]:
                    a, b = (np.r_[p, np.zeros(4-len(p))] for p in (a, b)); v = b[:2]-a[:2]; t = np.clip(((x-a[0])*v[0]+(y-a[1])*v[1])/max(v @ v, 1e-6), 0, 1); r = a[2]+(b[2]-a[2])*t; far = ((x-a[0]-t*v[0])**2+(y-a[1]-t*v[1])**2)/np.maximum(r, 1)**2
                    E = np.where(far < 1, np.maximum(E, a[3]+(b[3]-a[3])*t+np.sqrt(np.clip(1-far, 0, 1))*r*.85), E)
            D = np.where(np.isfinite(E), np.maximum(E, D*.25), D*.25) if np.isfinite(E).any() else D
        if m.any(): _, (i, j) = distance_transform_edt(~m, return_indices=True); D = D[i, j]
        return blur(D, max(1.2, .012*(y1-y0) if rods else .02*most))*self.scale

    def crop(self, pad): y0, y1, x0, x1 = self.box; h, w = self.mask.shape; return max(0, y0-pad), min(h, y1+pad), max(0, x0-pad), min(w, x1+pad)

    # ---- its life: slow waves, each a push on every point and a pace -----------------------------------
    def waves(self, x, y):
        """Pushes on points of the picture, in metres right, away and up, with how fast each one swings and where it starts."""
        S, T = self.scale, max(self.tall, .05); X, Z = (x-self.foot[0])*S, (self.foot[1]-y)*S; out = []; zero = np.zeros_like(X); does = self.q.get("does", []); does = [does] if isinstance(does, str) else does; big = float(self.q.get("by", 1)); head = self.head(); neck = self.joints.get("neck_1_joint")
        if "breathe" in does:
            chest = neck+[0, .20/S] if neck is not None else head[0]+[0, 2.6*head[1]] if head is not None else np.array([np.mean(self.box[2:]), self.box[0]+.3*(self.box[1]-self.box[0])]); size = min(1., T/1.2) if neck is None and head is None else 1.
            g = np.exp(-((x-chest[0])*S/(.17*size))**2-((y-chest[1])*S/(.16*size))**2); up = smooth(-(y-chest[1])*S, -.25*size, .05*size); out.append((np.stack((zero, -.007*g*size, .0045*up*size), 1), 1.75, 0.))
        if "look" in does and head is not None:
            c, r = head; r = r*S; hx, hz = (x-c[0])*S, (c[1]-y)*S; w = smooth(hz, -1.25*r, -.35*r)*(1-smooth(np.hypot(hx, np.minimum(hz, 0)), 1.5*r, 2.4*r)); pz = hz+.9*r; front = np.sqrt(np.maximum(0, 1-(hx/(1.3*r))**2))*r
            for (dx, dy, dz), angle, pace, start in ((((front), hx*.6, zero), .055, .83, 0.), ((zero, pz*.8, front*.5), .030, .61, 1.), ((pz, zero, -hx), .024, .47, 2.)): out.append((np.stack((dx, dy, dz), 1)*(w*angle)[:, None], pace, start))
        if "float" in does: out += [(np.stack((zero, zero, zero+.012*T), 1), 1.35, 0.), (np.stack((.010*(Z-T/2), zero, -.010*X), 1), .9, 1.3)]
        if "sway" in does:
            k = np.clip(Z/T, 0, 1.2)**1.7*T; out.append((np.stack((.022*k, .008*k, zero), 1), 1.05, 0.))
            for start, f in ((0., np.sin), (np.pi/2, np.cos)): out.append((np.stack((.007*k*f(X/T*9+Z/T*5), .006*k*f(Z/T*7), .004*k*f(X/T*11)), 1), 2.3, start))
        if "flutter" in does:
            loose = self.free(x, y); long = max(.04, .12*T)
            for start, f in ((0., np.sin), (np.pi/2, np.cos)):
                out.append((np.stack((.05*loose*f(Z*6.28/long+X*2.5/long), .10*loose*f(X*6.28/long+Z*3/long), .03*loose*f(X*7/long)), 1), 2.6, start)); out.append((np.stack((.03*loose*f(Z*2.2/long+1), .05*loose*f(X*2.4/long+2), zero), 1), 1.4, start))
        return [(d*big, pace, start) for d, pace, start in out if np.abs(d).max(initial=0) > 1e-7]

    def free(self, x, y):
        """How far a point of hair or cloth is from where it is held, in metres. `loose` outlines it. Without one, it is held at its top."""
        T = max(self.tall, .05)
        if not self.q.get("loose"): return np.clip((y-self.box[0])*self.scale, 0, .5*T)*.6
        h, w = self.mask.shape; m = np.zeros((h, w), bool)
        for p in self.q["loose"]: m |= polygon((w, h), p)
        rest = (self.mask > .5) & ~m; d = distance_transform_edt(~rest) if rest.any() else np.zeros((h, w)); d = blur(np.where(binary_dilation(m, iterations=3), np.minimum(d, .3*T/self.scale), 0), 2); return map_coordinates(d, (y-.5, x-.5), order=1, mode="nearest")*self.scale


# ---- eyelids ----------------------------------------------------------------------------------------
def skin_over(rgb, m):
    """The skin that would be there without the eye: as smooth as it can be between its edges."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import splu
    m = m.copy(); m[0] = m[-1] = False; m[:, 0] = m[:, -1] = False; soft = np.stack([blur(rgb[..., i], 2.) for i in range(3)], 2); n = -np.ones(m.shape, int); y, x = np.nonzero(m)
    if not len(y): return rgb
    n[y, x] = np.arange(len(y)); r, c, v, B = [np.arange(len(y))], [np.arange(len(y))], [np.full(len(y), 4.)], np.zeros((len(y), 3))
    for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)): q = n[y+dy, x+dx]; k = q >= 0; r.append(np.nonzero(k)[0]); c.append(q[k]); v.append(-np.ones(k.sum())); B[~k] += soft[y+dy, x+dx][~k]
    out = rgb.copy(); out[y, x] = splu(coo_matrix((np.concatenate(v), (np.concatenate(r), np.concatenate(c)))).tocsc()).solve(B); w = blur(m.astype(float), 1.6)[..., None]; return rgb*(1-w)+out*w


def rounded(rim):
    """The outline of an eye. Its two corners are enough."""
    if len(rim) > 2: return rim
    a, b = np.array([p[:2] for p in rim], float); v = b-a; up = np.array([v[1], -v[0]])*(1 if v[0] > 0 else -1); u = np.linspace(0, 1, 9); s = 4*u*(1-u); return [*(a+v*u[:, None]+up*(.24*s)[:, None]).tolist(), *(a+v*u[::-1, None]-up*(.17*s)[:, None]).tolist()[1:-1]]


def stroke(rgb, line, wide, ink, strength):
    """A brush line whose width changes along it."""
    h, w = rgb.shape[:2]; m = Image.new("L", (w*3, h*3)); d = ImageDraw.Draw(m)
    for (x, y), r in zip(np.asarray(line)*3, np.broadcast_to(np.asarray(wide, float)*1.5, len(line))): d.ellipse((x-r, y-r, x+r, y+r), fill=255)
    a = blur(np.asarray(m.resize((w, h), Image.LANCZOS), float)/255, .7)[..., None]*strength; rgb[:] = rgb*(1-a)+np.asarray(ink)*a


def lid(rgb, rim, shut, outer):
    """Close one eye by 0 to 1: skin comes down over it with the lashes at its edge. `rim` is its outline in dots of `rgb`."""
    h, w = rgb.shape[:2]; rim = np.asarray(rim, float); a, b = rim[rim[:, 0].argmin()], rim[rim[:, 0].argmax()]; wide = max(b[0]-a[0], 4.); one = wide/146; off = rim[:, 1]-(a[1]+(b[1]-a[1])*(rim[:, 0]-a[0])/wide); top, low = min(off.min(), -.12*wide), max(off.max(), .10*wide); mid = rim.mean(0)
    area = polygon((w, h), mid+(rim-mid)*[1.24, 1.5]); area = blur(area.astype(float), .05*wide) > .4; skin = skin_over(rgb, area); inside = rgb[area]; dark = np.sort(inside.mean(1))[len(inside)//20]; ink = inside[inside.mean(1) <= dark].mean(0)
    u = np.linspace(-1, 1, 400); arc = lambda bow, reach=1., u=u: np.column_stack((a[0]+wide*(u*reach+1)/2, a[1]+(b[1]-a[1])*(u*reach+1)/2+bow*(1-(u*reach)**2))); bow = top*1.15+(.55*low-top*1.15)*shut
    y, x = np.mgrid[:h, :w]+.5; v = np.clip(2*(x-a[0])/wide-1, -1.3, 1.3); edge = a[1]+(b[1]-a[1])*(v+1)/2+bow*(1-np.clip(v, -1, 1)**2); cover = np.ones((h, w)) if shut >= 1 else smooth(edge-y, -1.5, 1.5); out = rgb*(1-cover[..., None])+skin*cover[..., None]
    stroke(out, arc(bow-15*one*shut-4*one, .84), 3*one*(1-u**4)+.3, skin[area].mean(0)*.55+ink*.45, .45); side = (1+outer*u)/2; stroke(out, arc(bow), 2*one*(1.6+3.6*(1-u**4)+1.8*side), ink, .92)
    for at, long, lean in ((.62, 11, .35), (.82, 14, .75), (.98, 16, 1.25)):                  # lashes, longest at the outer corner
        p = arc(bow, 1., np.array([at*outer]))[0]; k = np.linspace(0, 1, 60); d = np.array([outer*lean, .8*shut-.25]); d = d/np.linalg.norm(d)*long*one; stroke(out, p+k[:, None]*d+np.column_stack((0*k, -3.5*one*k*k)), one*5*(1-k)+.5, ink, .85)
    return out, area


# ---- built and ready to stand in a scene ---------------------------------------------------------------
def grid(x0, x1, y0, y1, step):
    """Points `step` pixels apart over a box of the picture, and the triangles between them."""
    nx, ny = max(1, int(np.ceil((x1-x0)/step))), max(1, int(np.ceil((y1-y0)/step))); y, x = np.meshgrid(np.linspace(y0, y1, ny+1), np.linspace(x0, x1, nx+1), indexing="ij"); i = np.arange(x.size).reshape(x.shape); a, b, c, e = i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:]
    return x, y, np.stack((a, b, c, a, c, e), 2)


def eight(a): return np.ascontiguousarray((np.clip(a, 0, 1)*255+.5).astype("u1"))


class Place:
    """A picture that was read, ready to be looked at from other places than its own."""

    def __init__(self, reading, here):
        self.reading, self.here = reading, Path(here); im = Image.open(self.here/"picture.png").convert("RGB"); self.rgb = np.asarray(im, float)/255; self.h, self.w = self.rgb.shape[:2]
        self.lens = Lens((self.w, self.h), reading["fov"], reading["horizon"], reading["eye"]); self.room = Room(self.lens, reading); self.things = {}
        for name, q in reading["things"].items(): self.things[name] = Thing(name, q, mask_of(q, self.rgb, self.here, name), self.room)
        for name, t in self.things.items():                                # what another thing carries stands where that stands
            on = t.q.get("on")
            if on is None or on in ("floor",): continue
            if on not in self.things: raise Problem(f"set.{name}.on", "Choose floor, "+", ".join(k for k in self.things if k != name)+", or give `away` in metres")
            t.away = max(.1, self.things[on].away-float(t.q.get("ahead", .06))); t.scale = t.away/self.lens.f; d = self.lens.rays(*t.foot); t.at = np.array([d[0]*t.away/d[1], t.away, max(0., self.lens.eye+d[2]*t.away/d[1])])
        self.order = sorted(self.things.values(), key=lambda t: t.away); self.kept = {}
        for t in self.order:
            if (keep := self.held(t)) is not None and (keep[t.mask > .5] < .98).any(): self.kept[t.name] = keep

    def flow(self):
        """Where light runs, and how far along: three numbers a pixel for the GPU, or None in a picture without."""
        q = self.reading.get("flow")
        if not q: return None
        W = streaks(self.rgb); y, x = np.mgrid[:self.h, :self.w]
        for t in self.things.values():                                          # a face has highlights, not streaks
            if (head := t.head()) is not None: W = W*smooth(np.hypot(x-head[0][0], y-head[0][1])/max(head[1], 1), .95, 1.5)
        for p in q.get("without", []): W = W*(1-blur(polygon((self.w, self.h), p).astype(float), .004*self.w))
        if q.get("only"): W = W*blur(np.max([polygon((self.w, self.h), p) for p in q["only"]], 0).astype(float), .004*self.w)
        at = q.get("from") or self.source(); turn = along(W, at)*2*np.pi/(.17*max(self.h, self.w)*float(q.get("long", 1))); return np.dstack((W, .5+.5*np.sin(turn), .5+.5*np.cos(turn)))

    def held(self, t):
        """How much of what was cut out with a person is theirs, in a picture where light streams round them. What lies far
        from the body, such as a ribbon or the ground, fades back into the place, and so does a hem that streams away."""
        if not self.reading.get("flow") or "outline" in t.q or t.head() is None or "neck_1_joint" not in t.joints: return None
        c, r = t.head(); j = t.joints; y, x = np.mgrid[:self.h, :self.w]+.5; hip = j.get("root", j["neck_1_joint"]+[0, 4*r]); feet = any("foot_joint" in k for k in j); low = t.box[1]; far = np.full((self.h, self.w), 1e9)
        lines = [(c, j["neck_1_joint"], 1.), (j["neck_1_joint"], hip, 1.), (hip, np.array([hip[0], max(low, hip[1]+1)]), 1.8)]+[(j[a], j[b], 1.) for side in ("left_", "right_") for a, b in (("shoulder_1_joint", "forearm_joint"), ("forearm_joint", "hand_joint"), ("upLeg_joint", "leg_joint"), ("leg_joint", "foot_joint")) for a, b in ((side+a, side+b),) if a in j and b in j]
        for a, b, wide in lines: v = b-a; u = np.clip(((x-a[0])*v[0]+(y-a[1])*v[1])/max(v @ v, 1e-6), 0, 1); far = np.minimum(far, np.hypot(x-a[0]-u*v[0], y-a[1]-u*v[1])/(1+(wide-1)*u))
        keep = 1-smooth(far, 1.6*r, 3.2*r); return keep if feet or t.cut else keep*(1-smooth(y, max(low-2.4*r, hip[1]+.6*r if "root" in j else j["neck_1_joint"][1]+5*r), max(low-.2*r, 0))) if low > hip[1]+2*r else keep

    def source(self):
        """Where light starts: the chest of whoever is in the picture, or its middle."""
        t = next((t for t in sorted(self.things.values(), key=lambda t: -(t.mask > .5).sum()) if t.head() is not None), None)
        if t is None: return [self.w/2, self.h/2]
        c, r = t.head(); neck = t.joints.get("neck_1_joint"); return [float(v) for v in (neck+[0, 1.2*r] if neck is not None else c+[0, 2.4*r])]

    # ---- the light it was taken in ----------------------------------------------------------------------
    @property
    def sunlight(self): return self.told[0]

    @cached_property
    def told(self):
        """The light for what is put into it, as far as the picture tells, and how bright the floor is where a shadow lies on it.
        A thing that stands on the floor has its shadow there, and that says where the light comes from and how strong it is.
        Without one, what shines brightest in the picture is the light, and without that it is soft and from above. How bright
        the floor and the rest are says how much there is of it."""
        h, w, room, lens = self.h, self.w, self.room, self.lens; k = max(1., max(h, w)/600); H, W = round(h/k), round(w/k); less = lambda a: np.asarray(Image.fromarray(a.astype("f4")).resize((W, H), Image.BOX)); y, x = np.mgrid[:H, :W]+.5; d = lens.rays(x*w/W, y*h/H)
        shown = sum(q*less(light(self.rgb[..., c])) for c, q in enumerate((.2126, .7152, .0722))); s = np.clip((shown-.34)/.66, 0, .88); L = np.where(shown > .34, .34+.66*s/(1-s), shown); cover = np.zeros((H, W), bool)          # before the finishing curve
        for t in self.things.values(): cover |= less(t.mask > .1) > 0
        floor = (room.floor(d) <= room.wall(d)) & ~binary_dilation(cover, iterations=2); G = np.log(np.maximum(blur(L, 1.), 2e-3)); round_ = np.arange(48)*np.pi/24; c, s = np.cos(lens.pitch), np.sin(lens.pitch); best = 0, None; shade = 0.
        for t in self.things.values():
            if t.hangs or t.cut or "away" in t.q or not floor.any(): continue
            r = .5*t.wide+t.tall*np.linspace(0, 2.5, 26); X, Y = np.cos(round_)[:, None]*r+t.at[0], np.sin(round_)[:, None]*r+t.at[1]+.35*t.wide; ahead = np.maximum(Y*c+lens.eye*s, 1e-3); px, py = (w/2+X/ahead*lens.f)/k, (h/2-(Y*s-lens.eye*c)/ahead*lens.f)/k
            i, j = np.clip(py, 0, H-1).astype(int), np.clip(px, 0, W-1).astype(int); ok = (Y > .2) & (px > 1) & (py > 1) & (px < W-2) & (py < H-2) & floor[i, j]; g = np.where(ok, G[i, j], 0); n = ok[:, :7].sum(1)
            if (n > 2).sum() < 12: continue                                    # too little of the floor round it is in the picture
            near = g[:, :7].sum(1)/np.maximum(n, 1); lit = np.percentile(near[n > 2], 70); dark = np.where(n > 2, lit-near, 0); top = float(dark.max()); on = dark > .6*top
            if top < max(.35, best[0]) or on.mean() > .4: continue             # dark on one side only is a shadow, dark all round is the floor
            way = float(np.angle((dark*on) @ np.exp(1j*round_))); line = round(way/(np.pi/24)) % 48; line = line if on[line] else int(dark.argmax()); deep = np.flatnonzero(ok[line] & (lit-g[line] > .5*top)); long = r[deep[-1]]-.5*t.wide if len(deep) else t.tall
            shade = 1.15*float(np.exp(lit-1.3*top)); best = top, (-np.cos(way), -np.sin(way), float(np.clip(.7*t.tall/max(long, 1e-3), .45, 2.1)))          # its first part is hidden behind the thing, so it looks shorter than it is
        shine = smooth(shown, .6, .95); p = lens.at+d*room.reach(d)[..., None]; shine = shine*(p[..., 2] > .8*lens.eye)
        if best[1]: way, share, wide = best[1], 1-np.exp(-1.3*best[0]), .8
        elif shine.mean() > .0015:
            v = p-[0, min(6., .6*float(room.wall(lens.rays(w/2, h/2)))), 1]; v = ((v/np.linalg.norm(v, axis=2)[..., None])*shine[..., None]).sum((0, 1)); way, share, wide = (v[0], v[1], max(v[2], .55*float(np.hypot(*v[:2])))), .4, 2.
        else: way, share, wide = (-.35, -.45, .82), .3, 2.5
        way = np.array(way)/np.linalg.norm(way); all_ = float(np.clip(np.mean([np.median(L[floor])/.2, np.percentile(L, 90)/.5] if floor.any() else np.percentile(L, 90)/.5), .45, 1.8))
        return dict(direction=[round(float(v), 3) for v in way], power=round(float(all_*share/way[2]), 3), ambient=round(float(all_*(1-share)/.93), 3), softness=wide), shade

    # ---- layers ----------------------------------------------------------------------------------------
    def build(self):
        """Cut the picture into layers and paint what each one hid. Slow, so it is kept on disk."""
        h, w = self.h, self.w; k = float(np.clip(np.floor(FINE/max(h, w)*2)/2, 1, 4)); pad = max(3, round(.007*max(h, w))); m = round(WIDEN*min(h, w)); covered = np.zeros((h, w)); meta, arrays = {"layers": []}, {}
        halo = {t.name: float(t.q.get("halo", 0)) for t in self.order}; masks = {}
        for t in self.order:                                                   # what the frame cuts off goes on past it
            masks[t.name] = onward(t.mask, m); own = distance_transform_edt(t.mask <= .08) <= pad+halo[t.name]; own = own & (self.kept[t.name] > .97) if t.name in self.kept else own; covered = np.maximum(covered, own)
            if t.name in self.kept: masks[t.name] = masks[t.name]*np.pad(self.kept[t.name], m, "edge")
        def glow(a, A, I, B, reach):
            """The light round a thing has its own color, so only what its color explains is its glow. The rest was the room's."""
            own = np.where(a > .5, 1., 0)*(I.max(2) > .12); C = np.dstack([blur(I[..., k]*own, .6*reach) for k in range(3)])/np.maximum(blur(own, .6*reach), 1e-4)[..., None]; C *= (.85/np.maximum(C.max(2), 1e-3))[..., None]
            need = ((I-B)*(C-B)).sum(2)/np.maximum(((C-B)**2).sum(2), 1e-3); need = np.clip(blur(need, .7), 0, 1)*(1-smooth(distance_transform_edt(a < .5), .35*reach, 1.2*reach)); return np.maximum(A, need), C
        # Beyond the frame the picture goes on, and behind each thing too.
        wide = np.zeros((h+2*m, w+2*m, 3)); wide[m:-m, m:-m] = self.rgb; hole = np.ones(wide.shape[:2], bool); hole[m:-m, m:-m] = covered > 0; back = fill(wide, hole, ~hole); behind = back; frame = np.zeros(hole.shape, bool); frame[m:-m, m:-m] = True; edge = blur(hole.astype(float), 1.5)[..., None]; back = np.where(hole[..., None], back, wide*(1-edge)+back*edge)
        (self.here/"built.json").unlink(missing_ok=True)                      # it is written last, so without it no layer here counts
        kb = min(k, 7000/max(wide.shape[:2])); self.save("room", finer(back, kb), None); run = self.flow(); wider = None if run is None else np.pad(run, ((m, m), (m, m), (0, 0)), "edge"); run is not None and self.along("room", np.dstack((wider[..., 0]*blur((~hole).astype(float), 3)*~hole, wider[..., 1:]))); step = max(w, h)/220; x, y, f = grid(-m, w+m, -m, h+m, step); d = self.lens.rays(x, y); s = self.room.reach(d); p = self.lens.at+d*s[..., None]
        arrays.update({"room.p": p.reshape(-1, 3), "room.uv": np.stack(((x+m)/(w+2*m), (y+m)/(h+2*m)), 2).reshape(-1, 2), "room.f": f.reshape(-1)}); waves = []
        if (water := self.reading.get("water")):
            in_ = np.zeros((h+2*m, w+2*m), bool)
            for q in water: in_ |= polygon((w+2*m, h+2*m), np.asarray(q, float)+m)
            deep = map_coordinates(np.minimum(blur(distance_transform_edt(in_), 1), .02*h)/(.02*h), ((y+m).ravel(), (x+m).ravel()), order=1, mode="nearest"); P = p.reshape(-1, 3); far = np.maximum(P[:, 1], .5)
            for long, high, pace, way in ((.9, .006, 1.9, (.3, 1)), (2.1, .012, 1.2, (-.5, 1)), (.45, .003, 3.1, (1, .5))):
                q = (P[:, 0]*way[0]+P[:, 1]*way[1])/np.hypot(*way)*6.28/(long*np.sqrt(far)); size = deep*high*np.sqrt(far)
                for start, g in ((0., np.sin), (np.pi/2, np.cos)): waves.append((np.stack((size*.8*g(q+1), 0*q, size*g(q)), 1), pace, start))
        self.wave("room", waves, arrays, meta["layers"].append(dict(name="room", part=None)) or meta["layers"][-1])
        near = np.zeros((h+2*m, w+2*m))
        for t in self.order:
            a = np.clip((masks[t.name]-.12)/.76, 0, 1); solid = a*(1-near); own = (solid > .9) & frame; gap = int(pad+halo[t.name]+2); e = box(masks[t.name] > .08, gap); y0, y1, x0, x1 = max(e[0]-m, -m), min(e[1]-m, h+m), max(e[2]-m, -m), min(e[3]-m, w+m); part = np.s_[y0+m:y1+m, x0+m:x1+m]; A = solid[part]; src = wide[part]
            if (past := ~frame[part] & (A > .02)).any() and own.any(): src = fill(src, past, own[part], 700)
            I, B = light(src), light(behind[part]); body = A; tint = None
            if halo[t.name]: full, tint = glow(masks[t.name][part], A, I, B, halo[t.name]); A = np.where(frame[part], full*(1-near[part]), A)
            F = np.clip((I-(1-A[..., None])*B)/np.maximum(A[..., None], .02), 0, 1); F = F if tint is None else tint+(F-tint)*smooth(body, 0, .6)[..., None]; F = np.where(past[..., None], src, shown_as(F)); shown = A.copy()
            if (near[part] > .3).any() and own.any():                          # go on a little under whatever stands in front
                reach = max(4, .05*(y1-y0)); under = (near[part] > .12) & (distance_transform_edt(~own[part]) < reach); F = fill(F, under, own[part], 700); shown = np.maximum(shown, np.where(under, 1-smooth(distance_transform_edt(~own[part]), reach*.6, reach), 0))
            low = .05 if halo[t.name] else .35; F = np.where(shown[..., None] > low, F, bleed(np.dstack((eight(F), eight(np.where(shown > low, shown, 0)))))[..., :3]/255)
            kt = min(float(np.clip(FINE/max(h, w), 1, 4)), 7000/max(A.shape)); big = finer(F, kt); al = np.asarray(Image.fromarray(shown.astype("f4")).resize(big.shape[1::-1], Image.BICUBIC)).clip(0, 1); al = al if halo[t.name] or card(t.q) else smooth(blur(al, .95*kt), .24, .8); self.save          # a line, not the stairs of its pixels
            self.save(t.name, big, al); run is not None and self.along(t.name, np.dstack((wider[part][..., 0]*own[part], wider[part][..., 1:])))
            D = t.relief(); ry0, _, rx0, _ = t.crop(12); step = max(2., max(y1-y0, x1-x0)/330); x, y, f = grid(x0, x1, y0, y1, step); keep = np.asarray(Image.fromarray(shown.astype("f4")).resize(f.shape[1::-1], Image.BOX)); f = f[keep > .004]
            def lift(x, y, extra=0.):
                d = self.lens.rays(x, y); s = np.minimum(t.stands(d), self.room.reach(d)*.9985); return self.lens.at+d*(s-(map_coordinates(D, (np.ravel(y)-ry0-.5, np.ravel(x)-rx0-.5), order=1, mode="nearest").reshape(np.shape(x))+extra)/np.linalg.norm(d, axis=-1))[..., None]
            arrays.update({f"{t.name}.p": lift(x, y).reshape(-1, 3), f"{t.name}.uv": np.stack(((x-x0)/(x1-x0), (y-y0)/(y1-y0)), 2).reshape(-1, 2), f"{t.name}.f": f.reshape(-1)}); meta["layers"].append(layer := dict(name=t.name, part=t.name, veil=True, box=[int(v) for v in (y0, y1, x0, x1)])); self.wave(t.name, t.waves(x.ravel(), y.ravel()), arrays, layer)
            if "blink" in t.q.get("does", []):
                for n, rim in enumerate(t.q.get("eyes") or []):
                    rim = np.asarray(rounded(rim), float); wide_ = np.ptp(rim[:, 0]); g = wide_*.55; ex0, ey0, ex1, ey1 = (int(v) for v in (max(x0, rim[:, 0].min()-g), max(y0, rim[:, 1].min()-g*1.1), min(x1, rim[:, 0].max()+g+1), min(y1, rim[:, 1].max()+g*1.1+1))); ke = float(np.clip(220/max(wide_, 1), kt, 10)); cell = finer(F[ey0-y0:ey1-y0, ex0-x0:ex1-x0], ke); name = f"{t.name}.eye{n}"; middle = np.mean([np.mean(rounded(e), 0)[0] for e in t.q["eyes"]]); outer = 1 if rim[:, 0].mean() > middle or len(t.q["eyes"]) == 1 else -1
                    for word, shut in (("half", .5), ("shut", 1.)): out, area = lid(cell, (rim-[ex0, ey0])*ke, shut, outer); see = blur(binary_dilation(area, iterations=max(1, round(.17*wide_*ke))).astype(float), .04*wide_*ke); rim_ = np.minimum.reduce(np.broadcast_arrays(*(np.minimum(i, n_-1-i)/(.05*n_) for i, n_ in ((np.arange(see.shape[0])[:, None], see.shape[0]), (np.arange(see.shape[1])[None], see.shape[1]))))); self.save(f"{name}.{word}", out, see*np.clip(rim_, 0, 1))
                    x, y, f = grid(ex0, ex1, ey0, ey1, max(1., wide_/16)); arrays.update({f"{name}.p": lift(x, y, .002*t.away).reshape(-1, 3), f"{name}.uv": np.stack(((x-ex0)/(ex1-ex0), (y-ey0)/(ey1-ey0)), 2).reshape(-1, 2), f"{name}.f": f.reshape(-1)}); meta["layers"].append(layer := dict(name=name, part=t.name, eye=True, veil=True)); self.wave(name, t.waves(x.ravel(), y.ravel()), arrays, layer)
            near = np.maximum(near, a)
        np.savez(self.here/"built.npz", **{n: a.astype("u4" if n.endswith(".f") else a.dtype if n.endswith(".w") else "f4") for n, a in arrays.items()}); meta["margin"] = m; meta["flow"] = sorted(getattr(self, "runs", ())); meta["from"] = stamp(self.reading); put(self.here/"built.json", json.dumps(meta)); return self

    def save(self, name, rgb, alpha): a = eight(rgb); Image.fromarray(a if alpha is None else np.dstack((a, eight(alpha)))).save(self.here/f"layer-{name}.png", compress_level=1)

    def along(self, name, a): self.runs = getattr(self, "runs", set()) | {name}; Image.fromarray(eight(np.dstack((a, np.ones(a.shape[:2]))))).save(self.here/f"layer-{name}.flow.png", compress_level=1)

    def wave(self, name, waves, arrays, layer):
        rows, layer["waves"], at = [], [], 0
        for push, pace, start in waves:
            on = np.flatnonzero(np.abs(push).max(1) > 1e-7); row = np.zeros(len(on), LOOK); row["at"], row["p"] = on, push[on]; rows.append(row); layer["waves"].append([at, len(on), float(pace), float(start)]); at += len(on)
        if at: arrays[f"{name}.w"] = np.concatenate(rows)

    # ---- in a scene ----------------------------------------------------------------------------------------
    def ready(self):
        """The layers on the shelf, as meshes."""
        meta = json.loads((self.here/"built.json").read_text()); self.margin = meta["margin"]; self.layers = meta["layers"]; self.solids = {}; self.triangles = 0
        with np.load(self.here/"built.npz") as file: data = {k: file[k] for k in file.files}
        def paint(name, veil):
            with Image.open(self.here/f"layer-{name}.png") as im: a = np.asarray(im.convert("RGBA"))
            if name not in meta.get("flow", ()): return Paint([a, None, None, None], [1, 1, 1, 1, .5, 0, 0, 1, 0, 0, 0, 2 if veil else 0, 0, 0, 0, 0])
            with Image.open(self.here/f"layer-{name}.flow.png") as im: run = np.asarray(im.convert("RGBA"))
            q = self.reading["flow"]; return Paint([a, run, None, None], [1, 1, 1, 1, .5, 0, 0, 1, 0, 0, 0, 2 if veil else 0, float(q.get("strength", 1)), .022*max(self.h, self.w), float(q.get("speed", 1)), 0])
        for q in self.layers:
            n = q["name"]; p, uv, f = data[n+".p"], data[n+".uv"], data[n+".f"]; q["looks"] = data.get(n+".w"); wrap = np.column_stack((uv, np.full(len(p), 0xffffffff, "u4").view("f4"))).astype("f4"); face = np.tile(np.array([0, -1, 0], "f4"), (len(p), 1)); self.triangles += len(f)//3
            for a in (p, wrap, f, face): a.setflags(write=False)
            for word in ("half", "shut") if q.get("eye") else ("",): self.solids[n, word] = Solid(p, face, wrap, f, paint(f"{n}.{word}" if word else n, q.get("veil")))
            if q.get("eye"): self.solids[n, "open"] = Solid(p, face, wrap, f, Paint([np.zeros((4, 4, 4), "u1"), None, None, None], [1, 1, 1, 1, .5, 0, 0, 1, 0, 0, 0, 2, 0, 0, 0, 0]))
        self.moving = bool(meta.get("flow")) or any(q["waves"] or q.get("eye") for q in self.layers); return self

    def takes(self, name):
        """How a layer takes a shadow, one number for the GPU. .3 is light itself, on which none falls: what glows, and a backdrop
        without a floor, which is mostly sky. Less than .2 tells how bright its floor is in the shade, so that nothing there gets
        any darker: a shadow in the shadow of a house would be one too many."""
        q = self.things[name].q if name else {}; return .3 if (q.get("halo") or "glow" in q.get("does", []) if name else self.room.flat) else 0. if name else .19*min(1., 2*self.told[1])

    def parts(self, only=None, without=()):
        only = [only] if isinstance(only, str) else only
        for n in (*(only or ()), *without):
            if n not in ("room", *self.things): raise ValueError(f"No {n} in this place. Here: room, "+", ".join(self.things))
        return [q for q in self.layers if (only is None or (q["part"] or "room") in only) and (q["part"] or "room") not in without]

    def stood(self, only=None):
        """Where the first thing taken out stood, so that it can stand on `pos` with the others round it as they were."""
        only = [only] if isinstance(only, str) else only
        return np.zeros(3) if only is None or "room" in only else self.things[only[0]].at

    def at(self, t=0., life=1., only=None, without=(), blinks=None):
        """Its layers at a second, each as a name, a mesh and how bright it is. `blinks` lists the seconds eyes close. Without it they do so by themselves."""
        out = []; shift = self.stood(only)
        for q in self.parts(only, without):
            word = lids(t, blinks, q["part"]) if q.get("eye") and (life > 0 or blinks) else "open" if q.get("eye") else ""; solid = self.solids[q["name"], word]; glow = 1.
            if q["part"] and "glow" in self.things[q["part"]].q.get("does", []) and life: glow = 1-.13*life*(.5+.3*np.sin(5.1*t)+.2*np.sin(12.7*t+1))
            moves = [(a, n, float(life*np.sin(pace*t+start))) for a, n, pace, start in q["waves"]] if life else []; mesh = solid
            if moves: mesh = Moved(solid, None, None, q["looks"], moves, solid.positions[::max(1, len(solid.positions)//400)])
            mesh.alive, mesh.takes = 8, self.takes(q["part"]); out.append((q["name"], mesh, glow, -shift))
        return out

    def joints(self, only=None):
        """Points a camera can look at: where each thing stands, its middle, and the head of a person."""
        out = {}
        for n, t in self.things.items():
            if only is not None and n != only and (isinstance(only, str) or n not in only): continue
            see = lambda x, y, t=t: (lambda d: self.lens.at+d*(t.away/d[1]))(self.lens.rays(x, y)); y0, y1, x0, x1 = t.box; out[n+".foot"], out[n+".middle"] = t.at, see((x0+x1)/2, (y0+y1)/2)
            if (head := t.head()) is not None: out[n+".head"] = see(*head[0])
        return {k: v-self.stood(only) for k, v in out.items()}

    # ---- where a camera can go -------------------------------------------------------------------------------
    def rim(self):
        """Points where the picture ends. No frame may show one."""
        m = self.margin*.94; x0, x1, y0, y1 = -m, self.w+m, -m, self.h+m; u = np.linspace(0, 1, 160); e = np.concatenate([np.column_stack(c) for c in ((x0+(x1-x0)*u, 0*u+y0), (x0+(x1-x0)*u, 0*u+y1), (0*u+x0, y0+(y1-y0)*u), (0*u+x1, y0+(y1-y0)*u))]); d = self.lens.rays(*e.T); out = [self.lens.at+d*self.room.reach(d)[:, None]]
        for t in self.things.values():                                          # and what the frame cut off ends there
            m = t.mask > .5; h, w = m.shape; g = self.margin*.94; e = [(x, y) for x, y in [*((x, h+g) for x in np.flatnonzero(m[-3])[::6]), *((x, -g) for x in np.flatnonzero(m[2])[::6]), *((-g, y) for y in np.flatnonzero(m[:, 2])[::6]), *((w+g, y) for y in np.flatnonzero(m[:, -3])[::6])]]
            if e: d = self.lens.rays(*np.array(e, float).T); out.append(self.lens.at+d*t.stands(d)[:, None])
        return np.concatenate(out)

    def room_for(self, eye, target, aspect, rim):
        """The widest view, as the tangent of half its height, that shows nothing beyond the picture."""
        f = target-eye; f = f/np.linalg.norm(f); r = np.cross(f, (0, 0, 1)); r /= np.linalg.norm(r); u = np.cross(r, f); v = rim-eye; z = v @ f; ok = z > 1e-3; a, b = np.abs(v[ok] @ r)/z[ok], np.abs(v[ok] @ u)/z[ok]; return float(np.maximum(a/aspect, b).min())

    def subject(self, name=None):
        """The thing a camera looks at, and the point of it to look at."""
        t = self.things.get(name) or max(self.things.values(), key=lambda t: (t.head() is not None)*2+(t.mask > .5).mean(), default=None)
        if t is None: d = self.lens.rays(self.w/2, self.h*.55); return None, self.lens.at+d*min(float(self.room.reach(d)), self.room.far*.4)
        j = self.joints(); mid = j[t.name+".middle"]; return t.name, mid*.45+j[t.name+".head"]*.55 if t.name+".head" in j else mid

    def path(self, move="push", ratio=16/9, look=None, strength=1., at=None, close=0.):
        """Eye, target and field of view of a camera that goes through the picture. The view is as wide as the picture allows, and
        `close`, from 0 to 1, draws it in on whoever it looks at."""
        name, P = self.subject(look); E = self.lens.at; away = float(P[1]); own = self.w/self.h; back = float(self.room.reach(self.lens.rays(self.w/2, min(self.lens.h*.45, self.h*.5)))*1.); axis = self.lens.rays(self.w/2, self.h/2); T0 = E+axis*(away/axis[1]); tight = np.clip(abs(np.log(ratio/own))/.7, 0, 1); T = T0+(P-T0)*max(.45+.55*tight, min(1., close*2)); rim = self.rim(); u = np.linspace(0, 1, 7); g = strength
        near = min([t.away for t in self.things.values()]+[away]); step = min(away, near*1.6)
        ways = {"push": lambda s: (E+(P-E)*[.34, .34, .22]*s*g, T+(P-T)*.6*s), "pull": lambda s: (E+(P-E)*[.34, .34, .22]*(1-s)*g, T+(P-T)*.6*(1-s)), "drift": lambda s: (E+[(s-.5)*.24*step*g, .06*away*s, 0], T), "orbit": lambda s: (P+(lambda a, q: np.array([np.cos(a)*q[0]-np.sin(a)*q[1], np.sin(a)*q[0]+np.cos(a)*q[1], q[2]]))(np.radians((s-.5)*20*g), (E-P)*[.94, .94, 1]), T+(P-T)*.5),
                "rise": lambda s: (E+[0, .05*away*s, (s-.55)*min(.22*step, .45*E[2])*g], T), "into": lambda s: (E+(P-E)*[.62, .62, .8]*s*g, T+(P-T)*s), "still": lambda s: (E+0*P, T0+(P-T0)*max(tight, min(1., close*2)))}
        if move not in ways: raise ValueError("Choose a camera move from "+", ".join(ways))
        if move in ("drift", "orbit", "rise"):                                     # no further than what stood behind can bear to be seen
            g = 1.; side = max(float(np.hypot(*(ways[move](s)[0]-E)[[0, 2]])) for s in (0, 1)); g = strength*min(1., .05*self.w/max(self.lens.f*side*(1/away-1/max(back, away*1.05)), 1e-6))
        head = self.things[name].head() if name else None; crown = None
        if head is not None: d = self.lens.rays(head[0][0], max(head[0][1]-1.5*head[1], 0)); crown = E+d*(away/d[1]); d = self.lens.rays(*head[0]); eyes = E+d*(away/d[1])
        widest = np.tan(np.radians(self.lens.fov/2))*max(1., own/ratio)
        def seen(s):
            """One moment of it: eye, target and half the height of the view. Whoever it looks at keeps their head in the frame."""
            e, aim = ways[move](s); t = aim; high = widest
            for _ in range(5):
                high = min(self.room_for(e, t, ratio, rim)*.985, widest)*(1-.6*close); high = max(high, .05) if move in ("push", "pull", "into") else high
                if crown is None: break
                t = aim
                f = t-e; long = np.linalg.norm(f); f = f/long; r = np.cross(f, (0, 0, 1)); r /= np.linalg.norm(r); up = np.cross(r, f); v = crown-e; lift = (.02*np.logaddexp(0, ((v @ up)/max(v @ f, 1e-3)-.9*high)/.02)-.0139)*long; most = max((eyes-t) @ up, 1e-4); t = t+up*most*(1-np.exp(-max(lift, 0)/most))          # a close-up looks at the eyes and no higher
            return e, t, high
        keys = [seen(s) for s in (u if at is None else at)]; wide = np.array([k[2] for k in keys])
        # The view only narrows or widens one way, so a zoom never breathes in and out.
        first = min(wide[0], wide[:max(1, len(wide)//3)].min()); last = min(wide[-1], wide[-max(1, len(wide)//3):].min()); q = np.linspace(0, 1, len(wide)) if at is None else np.asarray(at, float); line = first+(last-first)*q; line = line*min(1., float((wide/line).min()))
        return [k[:2] for k in keys], np.clip(np.degrees(2*np.arctan(line)), 4, 120), name

MOVES = ("push", "pull", "drift", "orbit", "rise", "into", "still")


def lids(t, blinks, name):
    """Which lids show at a second."""
    if blinks is None: seed = sum(map(ord, name or "")); k = np.floor(t/4.3); blinks = [4.3*n+.9+1.9*abs(np.sin(12.9*(n+seed))) for n in (k-1, k)]
    for b in blinks:
        q = (t-b)/.19
        if 0 <= q < 1: return "half" if q < .25 or q > .7 else "shut"
    return "open"


def stamp(reading): return sha1(json.dumps(reading, sort_keys=True).encode()+Path(__file__).read_bytes()).hexdigest()


@reads
@lru_cache(maxsize=6)
def _ready(here, key):
    here = Path(here); place = Place(said(here/"reading.json"), here)
    if read(here/"built.json").get("from") == key:
        try: return place.ready()
        except (OSError, ValueError, EOFError, KeyError, SyntaxError, BadZipFile): pass         # a layer is gone or broken, so all are made again
    place.build(); return place.ready()


def ready(here):
    with alone(here): return _ready(str(here), stamp(said(Path(here)/"reading.json")))
