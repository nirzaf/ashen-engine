"""Preview and stream the same camera samples through the selected renderer."""
from bisect import bisect_right
from collections import deque
from contextlib import closing, nullcontext, redirect_stdout, suppress
from copy import copy
from dataclasses import replace
from itertools import combinations
from functools import lru_cache, partial
import sys
import json
import re
import shutil
import os
from pathlib import Path
import tempfile
from time import perf_counter

import numpy as np
from PIL import Image
from ashen_core import Renderer, save_png
from encode import stream
from .audio import soundtrack
from .crew import flow
from .once import film as sharing, went
from . import sound
from .direct import Script
from .flatten import holds, material_row, motion_ids, packed_optics, same_particles
from .lens import moments, walk
from .lifelooks import looks
from .live import Live, allow, moved, opened
from .machine import Machine, film
from .moves import steady
from .scene import Shot, framing
from .schema import Problem
from .quality import resolve
from .reel import Reader, heard
from .sculpt import triangle_count
from .surfaces import Refinement

ROOT = Path(__file__).resolve().parents[2]
TAKES = ROOT / "takes"
SIZES = {"draft": (640, 360), "hd": (1280, 720), "full": (1920, 1080), "4k": (3840, 2160)}
EXACT = r"([1-9]\d{1,3})x([1-9]\d{1,3})"
SIZE = {"type": "string", "pattern": "^("+"|".join(SIZES)+"|"+EXACT+")$", "description": ", ".join(SIZES)+", or exact pixels such as 1080x1350"}
DEFAULT_SIZE = {"render":"full", "preview":"hd", "board":"draft"}


def movie_suffix(codec):
    return ".mov" if codec in ("prores", "prores4444", "prores_hq") else ".mp4"


def movie_options(codec):
    options = dict(hdr=codec == "hdr")
    if codec == "hevc": options["hevc"] = True
    if codec == "prores4444": options["prores4444"] = True
    return options


def dimensions(data, size):
    if size not in SIZES:
        w, h = map(int, re.fullmatch(EXACT, size).groups())
        if w % 2 or h % 2 or not (64 <= w <= 8192 and 64 <= h <= 8192):
            raise Problem("size", "Give a size as WIDTHxHEIGHT with even numbers from 64 to 8192")
        return w, h
    w, h = SIZES[size]
    return {"portrait": (h, w), "square": (h, h), "wide": (w, h)}[data.get("aspect", "wide")]


def walkers(lists):
    """Share a mesh through the shutter only with those who share it at every moment."""
    batches = [{k:(o.ids.tobytes(),o.detail[o.who].tobytes()) for k,o in one.items() if hasattr(o,"batch")} for one in lists]
    changed = {k for one in batches for k,who in one.items() if any(other.get(k)!=who for other in batches)}
    if not changed: return
    if any(isinstance(k,int) for k in changed): raise ValueError("a crowd is still being built")   # its walkers have no names yet
    # A town adds a suffix for each shop or stream of riders. Keep that and the part of the body.
    rows = []
    for one,names in zip(lists,batches):
        seen = {}
        for k in names:
            if k not in changed: continue
            o = one.pop(k)
            part = k[len(o.batch):]
            for i,who in enumerate(o.ids):
                seen[o.owner,part,who,o.detail[o.who[i]]] = o,i
        if rows and seen.keys()!=rows[0].keys():
            raise ValueError("walkers come and go or change detail")
        rows.append(seen)
    groups = {}
    for who in rows[0]:
        objects,indices = zip(*(seen[who] for seen in rows))
        groups.setdefault(objects,[]).append(indices)
    for objects,indices in groups.items():
        picks = np.array(indices).T
        first = objects[0]
        batch = f"{first.owner}.batch{first.who[picks[0,0]]}"
        for one,o,pick in zip(lists,objects,picks):
            part = o.subset(pick)
            part.who = o.who[pick]
            if hasattr(o,"outer"): part.outer = o.outer[pick]
            part.batch = batch
            part.known_as = batch+first.known_as[len(first.batch):]
            one[part.known_as] = part


def cast(poses):
    """The poses of one exposure with the same things in each. A named thing, or a copy with
    an id, that comes or goes in between holds still where it was seen."""
    if any(camera.near != poses[0][1].near for _, camera in poses[1:]):
        raise ValueError("the near plane moves during the exposure")
    lists = []
    for scene, _ in poses:
        plain, named = 0, {}
        for obj in scene.objects:
            key = getattr(obj, "known_as", None)
            if key is None:
                key, plain = plain, plain+1
            named[key] = obj
        lists.append(named)
    walkers(lists)
    if any(list(one) != list(lists[0]) for one in lists):
        bulbs = [{k for k,o in one.items() if hasattr(o,"bulb")} for one in lists]
        if any(keys != bulbs[0] for keys in bulbs): raise ValueError("bulbs come and go")
        if len({sum(isinstance(k, int) for k in one) for one in lists}) > 1:
            return poses                                                    # nobody can tell which one is new
        for before, after in combinations(lists, 2):
            if before.keys()-after.keys() and after.keys()-before.keys():
                raise ValueError("named objects replace one another")         # holding both would draw them on top of each other
        order = list(lists[0])
        for one in lists[1:]:
            at = 0
            for key in one:
                if key in order:
                    at = order.index(key)+1
                else:
                    order.insert(at, key)
                    at += 1
        lists = [{k: one[k] if k in one else next(o[k] for o in lists if k in o) for k in order} for one in lists]
    changed = [list(one.values()) for one in lists]
    for k, crowd in enumerate(zip(*changed)):
        middle = crowd[len(crowd)//2]
        if hasattr(middle.mesh, "born"):
            for one, obj in zip(changed, crowd):
                one[k] = same_particles(middle, obj)
            continue
        ids = [motion_ids(o) for o in crowd]
        if any(i is not None and i.dtype.names for i in ids) and any(i is None or not i.dtype.names for i in ids):
            raise ValueError("Give born throughout the motion of a swarm")
        if any(i is None for i in ids) or all(np.array_equal(ids[0], i) for i in ids[1:]):
            continue
        every = np.unique(np.concatenate(ids))
        if hasattr(middle,"bulb") and any(len(i)!=len(every) for i in ids):
            raise ValueError("bulbs come and go")
        if every.dtype.names and np.any(every["copy"][1:] == every["copy"][:-1]):
            raise ValueError("a copy starts over during the exposure")
        for one, part in zip(changed, joined(crowd, ids, every)):
            one[k] = part
    out = []
    for (scene, camera), objects in zip(poses, changed):
        scene = copy(scene)
        scene.objects = objects
        out.append((scene, camera))
    return out


def joined(crowd, ids, every):
    """The same swarm in several poses, each with every copy that is in any of them."""
    places, middle = [np.searchsorted(every, i) for i in ids], len(crowd)//2
    # The scatter indices already tell us which copies occur in each pose.
    always = np.ones(len(every), bool)
    present = np.empty_like(always)
    for there in places:
        present.fill(False)
        present[there] = True
        always &= present
    low = np.min([o.low for o in crowd if o.count], axis=0)
    high = np.max([o.high for o in crowd if o.count], axis=0)
    balls = all(getattr(o, "balls", None) is not None for o in crowd)
    fields = ["records", "reach"]+["balls"]*balls
    if all(hasattr(o, "bulb") for o in crowd): fields.append("bulb")
    # Where a copy that is not in all of them stands: as the middle pose has it, if it does.
    still = {k: np.empty((len(every), *getattr(crowd[0], k).shape[1:]), getattr(crowd[0], k).dtype) for k in fields}
    for one, there in sorted(zip(crowd, places), key=lambda p: p[0] is crowd[middle]):
        for k in fields:
            still[k][there] = getattr(one, k)
    for one, own in zip(crowd, places):
        whole, stays = copy(one), always[own]
        moving = own[stays]
        for k in fields:
            field = still[k].copy()
            field[moving] = getattr(one, k)[stays]
            setattr(whole, k, field)
        whole.ids, whole.count = every, len(every)
        if every.dtype.names: whole.ids, whole.born = every["copy"], every["born"]
        whole.low, whole.high = low.copy(), high.copy()
        yield whole


def look(o):
    """What the light finds on a thing, or on each copy of it: what is blended between two poses, and what is taken from one."""
    if hasattr(o, "records"):
        r = o.records
        lit = np.concatenate((r[:, 24:27], r[:, 19:20], r[:, 32:36]), 1)
        lit[(r[:, 30] == -21) & (r[:, 28] < 0), :3] = 0                    # a walker keeps the keys of its step there
        return lit, r[:, [15, 23, 27, 28, 29, 30, 31]]
    mat = o.material
    r = material_row(mat)
    return np.array([[*r[:3], r[7]]], float), (*r[3:7], r[8], packed_optics(mat, o.casts_shadow), getattr(mat, "matter", 0))


def flashes(x, y, z, u):
    """A sweep blends colour, emission and hook data. Everything else keeps its opening value."""
    if x is y is z: return False
    def fixed(o):
        return o.casts_shadow, getattr(o, "traced", True), getattr(o, "light", False), getattr(o.mesh, "alive", 0)
    if not fixed(x) == fixed(y) == fixed(z): return True
    a, m, b = (getattr(o, "bulb", None) for o in (x, y, z))
    if not a is m is b and not (np.array_equal(a, m) and np.array_equal(a, b)): return True
    if not hasattr(x, "records"):
        if not holds(x) == holds(y) == holds(z): return True
        if x.material == y.material == z.material: return False
    (a, p), (m, q), (b, r) = look(x), look(y), look(z)
    return not np.array_equal(p, q) or not np.array_equal(p, r) or blinks(a, m, b, u)


def blinks(a, m, b, u):
    top = np.maximum(np.maximum(abs(a), abs(m)), abs(b))
    return bool((abs(m-(1-u)*a-u*b) > .02*top+.004).any())


def bend(opening, middle, closing, u, height):
    """What moves too far off a line between two poses to blend them, or nothing.

    The pose at u must land within a pixel of the blend. Fast spins, sharp
    turns, flashing lamps and changing geometry do not, and need a pose for every sample.
    """
    (a, ca), (m, cm), (b, cb) = opening, middle, closing
    off = lambda x, y, z: np.asarray(y, float)-(1-u)*np.asarray(x, float)-u*np.asarray(z, float)
    called = lambda o, k: getattr(o, "known_as", None) or f"object {k+1}"
    reach = lambda p: np.sqrt((np.asarray(p)**2).sum(axis=-1).max(initial=0))
    if not len(a.objects) == len(m.objects) == len(b.objects):
        return "things come and go without a name"
    eye, target = np.asarray(cm.eye, float), np.asarray(cm.target, float)
    pixels = height/(2*np.tan(np.radians(cm.fov)/2))
    drift = reach(off(ca.eye, cm.eye, cb.eye))+reach(off(ca.target, cm.target, cb.target))
    camera_distance = np.linalg.norm(target-eye)
    if drift*pixels > camera_distance or abs(off(ca.fov, cm.fov, cb.fov))*height > cm.fov:
        return "the camera turns sharply"
    if abs(off(ca.roll, cm.roll, cb.roll))*height > 57:                    # a corner that would land a dot away
        return "the camera rolls sharply"
    p, q, r = (np.asarray(getattr(s, "lamps", ()), float).reshape(-1, 4, 4) for s in (a, m, b))
    if not len(p) == len(q) == len(r):
        return "lamps come and go"
    if len(q):
        between = (1-u)*p+u*r
        between[:, 3, :3] /= np.maximum(1e-9, np.linalg.norm(between[:, 3, :3], axis=1, keepdims=True))
        away = np.maximum(np.linalg.norm(q[:, :2, :3]-eye, axis=2), cm.near)
        brightest = np.maximum(np.maximum(p, r), q)[:, 2, :3].max(axis=1, keepdims=True)
        wrong = np.abs(q-between)
        if ((np.linalg.norm(wrong[:, :2, :3], axis=2)*pixels > away).any() or (wrong[:, 2, :3] > .02*brightest).any()
                or (np.linalg.norm(wrong[:, 3], axis=1)*pixels > 1).any()):
            return "a lamp moves or flashes"
    if not np.shape(getattr(a, "atmosphere", ())) == np.shape(getattr(m, "atmosphere", ())) == np.shape(getattr(b, "atmosphere", ())):
        return "the sky changes"
    # All that a sweep blends, and it knows only the ends. Fog counts by the metre, so it is weighed over a hundred.
    lights = [np.concatenate([np.ravel(x).astype(float) for x in (s.sun.power, s.sun.color, s.ambient, 100*s.fog, s.horizon, s.zenith,
              *(getattr(s, k, 0) or 0 for k in ("air", "clouds", "stars", "daylight")), getattr(s, "atmosphere", ()))]) for s in (a, m, b)]
    if blinks(*lights, u):
        return "the light flashes"
    if reach(off(a.sun.direction, m.sun.direction, b.sun.direction))*pixels > 1:
        return "the sun turns sharply"
    if reach(off(*(getattr(s, "area_position", (0, 0, 0)) for s in (a, m, b))))*pixels > camera_distance:
        return "a lamp moves or flashes"
    camera_move = np.subtract(cb.eye, ca.eye)
    for k, (x, y, z) in enumerate(zip(a.objects, m.objects, b.objects)):
        if not hasattr(x, "records") == hasattr(y, "records") == hasattr(z, "records"):
            return f"{called(y, k)} changes its kind"
        if hasattr(y, "records"):
            if not x.count == y.count == z.count:
                return f"{called(y, k)} comes and goes. Give its copies ids"
            move = off(x.records[:, :12], y.records[:, :12], z.records[:, :12]).reshape(-1, 3, 4)
            size, place = y.mesh.radius if hasattr(y.mesh, "stride") else reach(y.mesh.positions), y.records[:, 3:12:4]
        else:
            move = np.column_stack((off(x.transform, y.transform, z.transform),
                                    off(x.position, y.position, z.position)))[None]
            size, place = reach(y.mesh.positions) if np.abs(move[0, :, :3]).max() > 1e-9 else 0, np.asarray(y.position)[None]
        if flashes(x, y, z, u):
            return f"{called(y, k)} flashes or changes its look"
        # A thing that sets off or lands in between is early or late along its own way, which only shifts
        # the light within its streak. What leaves that way is what shows.
        way = z.records[:, 3:12:4]-x.records[:, 3:12:4] if hasattr(y, "records") else np.subtract(z.position, x.position, dtype=float)[None]
        long = np.linalg.norm(way, axis=1, keepdims=True)
        way = way/np.maximum(long, 1e-12)
        along = np.clip((move[:, :, 3]*way).sum(axis=1, keepdims=True), -.25*long, .25*long)
        gap = np.linalg.norm(move[:, :, 3]-along*way, axis=1)+size*np.linalg.norm(move[:, :, :3], axis=(1, 2))
        if x.mesh is not y.mesh or y.mesh is not z.mesh:
            p, q, r = (o.mesh.positions for o in (x, y, z))
            if not p.shape == q.shape == r.shape:
                return f"{called(y, k)} changes its mesh"
            gap = gap+reach(off(p, q, r) @ y.transform.T)
            p, q, r = (getattr(o.mesh, "surface", None) for o in (x, y, z))
            if q is not None and not p is q is r and blinks(*(np.asarray(s, float)[:, :3] for s in (p, q, r)), u):
                return f"{called(y, k)} flashes or changes its look"
        sight = place-eye
        distance = np.linalg.norm(sight, axis=1)
        away = np.maximum(distance-size, cm.near)
        # A pixel, and for what draws a long streak across the picture a small part of its length.
        turned = (z.records[:, :12]-x.records[:, :12]).reshape(-1, 3, 4)[:, :, :3] if hasattr(y, "records") else np.subtract(z.transform, x.transform)[None]
        sight = sight/np.maximum(distance[:, None], 1e-9)
        past = way*long-camera_move
        travel = np.linalg.norm(past-(past*sight).sum(axis=1, keepdims=True)*sight, axis=1)+size*np.linalg.norm(turned, axis=(1, 2))
        if (stray := (gap-.03*travel)*pixels > away).any():
            return f"{called(y, k)} jumps or spins fast"+(f" ({int(stray.sum())} of {len(stray)} copies)" if len(stray) > 1 else "")
    return None


def falling(scene,camera):
    """Wrap a wind-borne volume round the lens, keeping each drop on its own path."""
    from .swarm import Swarm,turns
    w,t = scene.world,scene.surface_time
    cold = w["temperature"]<=0
    v = np.array([*w["wind"],-1.3 if cold else -11])
    rng = np.random.default_rng(316)
    points = rng.uniform(-16,16,(round(w["rain"]*32000),3))
    eye = np.asarray(camera.eye)
    p = eye+(points+t*v-eye+16)%32-16
    d = p-eye
    ray = np.subtract(camera.target,eye)
    distance = np.linalg.norm(d, axis=1)
    keep = (d@ray > np.linalg.norm(ray)*.54*distance) & (distance > .7)
    p = p[keep]
    if cold: p[:,0] += .16*np.sin(p[:,2]*2+points[keep,1])
    turn = turns([v[1],-v[0],0],np.arctan2(np.linalg.norm(v[:2]),-v[2]))
    if cold: turn = turn@turns([1,1,0],points[keep,2]+t*2)
    size = rng.uniform(.004,.014,len(points))[keep] if cold else (.002,.002,.063)
    part = Swarm(drop(),p,turn,size,color="#d8e1ef",
                 shadow=False,traced=False,emission=.18 if cold else .29,ids=np.flatnonzero(keep))
    part.owner = part.known_as = "snow" if cold else "rain"
    scene.objects.append(part)


@lru_cache
def drop():
    from .world import settle
    from ashen_core import triangles
    return settle(triangles(np.vstack((np.eye(3),-np.eye(3))),[[i,j,k] for i in (0,3) for j in (1,4) for k in (2,5)]))


def drawn(o):
    return o.drawn if hasattr(o,"drawn") else triangle_count(o.mesh)*getattr(o,"count",1)


def prepare(shot, plan, action="render"):
    """Choose the cut of the pieces before planning any flight or sound."""
    shot.picture_height = plan["internal"][1]
    shot.picture_aspect = plan["internal"][0]/shot.picture_height
    height = plan["internal"][1] if plan["geometry"]=="auto" else None
    if isinstance(shot, Script):
        if getattr(shot,"piece_detail",None)!=height:
            shot.flights.clear()
        shot.piece_detail = height
        if action != "preview" or "fly" in shot.calls: shot.find_cuts()
        if plan.get("lighting") == "paths" and "SURFACE" in shot.hooks:
            plan["note"] = "With Photo, SURFACE rgb changes only the light a traced surface emits. Use Film to change its colour after lighting."
    elif not hasattr(shot,"flights") or shot.actions and shot.piece_detail!=height:
        shot.direct(height)
    else: shot.piece_detail = height


class Drawing(Reader):
    """One shot at one size. Call it with a time to start a frame, and call what it gives back for the pixels.
    A picture hangs on its time alone, so it is the same in any process and whatever was drawn before. What is remembered
    from one frame to the next only saves work. For the crew it gives each picture with what the film tells about that moment."""
    ahead, builds = 3, True

    def __init__(self, shot, plan, settings, size, name="full", *, action="render", report=None, reusable=None, running=False, draft=False, renderer_type=Renderer, defer=False):
        """`running` says that frames are asked for one after another, so each can share its poses with the next. A `draft`
        may be a few pixels off where something curves."""
        self.running, self.draft = (running or draft) and hasattr(renderer_type, "sweep"), draft
        self.counted = {}
        self.plan, self.size, self.action = plan, size, action
        self.report = {} if report is None else report
        self.reusable = getattr(shot,"static",False) if reusable is None else reusable
        self.show(shot)
        self.made = dict(settings=settings, size=size, name=name, action=action, reusable=self.reusable, running=running, draft=draft, renderer_type=renderer_type)
        if hasattr(renderer_type, "worked"): self.chip = renderer_type.worked
        self.renderer = None
        if not defer: self._create_renderer()

    def _create_renderer(self):
        size, name = self.size, self.made["name"]
        shadow = self.plan.get("shadow_size", 1024 if name == "draft" else 3072 if max(size) > 2600 else 2048)
        source = self.shot.source if isinstance(self.shot, Script) else None
        self.renderer = self.made["renderer_type"](*size, shadow, source=source, **self.made["settings"])
        self.report["shader"] = self.renderer.shader_sha256

    def show(self, shot):
        """Draw this shot from here on, or the same one after something in it was changed. What the chip holds stays there."""
        self.passed, self.straights, self.heard, self.thin, self.asked = {}, {}, {}, {}, None
        self.paths, self.lenses, self.next_pose = {}, {}, None
        # ASHEN_HAIR_STEADY=1 keeps the same strands from cut to cut, as fine as the nearest of the shot needs.
        self.steady = {} if os.environ.get("ASHEN_HAIR_STEADY") == "1" else None
        self.weather, self.framed, self.held, self.slow = self.facts = {}, {}, {}, {}             # by the second
        self.shot, plan = shot, self.plan
        prepare(shot,plan,self.action)
        self.keys = sorted({t for keys in shot.data.get("tracks",{}).values() for t,_ in keys})
        self.refine = Refinement(shot.data, plan["internal"][1]) if plan["geometry"] == "auto" else None
        self.frozen, self.near, self.laid, self.cut = None, {}, {}, 0.
        self.memory, self.said = plan.get("neighbours",0), {}
        self.lens_times = {}
        self.cuts = tuple(c["at"] for c in shot.data.get("cuts", ()))
        self.sequence = max(1, 16*self.memory) if self.action == "render" else 0

    def __enter__(self):
        self.renderer.__enter__()
        return self

    def __exit__(self, *problem):
        return self.renderer.__exit__(*problem)

    def __reduce__(self):
        # A helper starting halfway through a cut can use the camera survey already
        # made here. Its pose cache and GPU slots still belong to it alone.
        paths = {lo: path for lo, path in self.paths.copy().items() if path} if self.memory else {}
        survey = dict(paths=paths, lenses={lo: self.lenses[lo] for lo in paths})
        # A helper may only lend a hand on CPU work. Don't allocate a renderer
        # while unpacking the job, before any frames have been assigned.
        return partial(Drawing, defer=True, **self.made), (self.shot, self.plan), survey

    def open(self):
        super().open()
        if self.renderer is not None: self.__enter__()

    def close(self):
        if self.renderer is not None: self.__exit__(None, None, None)
        super().close()

    def kin(self, t):
        # Exposure samples never cross a cut. Each cut can use a separate renderer.
        if self.memory and self.sequence: return bisect_right(self.cuts, t)

    def overlap(self, item, answer):
        return 2*self.memory

    def start(self, t):
        went()
        if self.renderer is None:
            self._create_renderer()
            self.__enter__()
        pixels = self(t)
        facts = [some.copy() for some in self.facts]
        for some in self.facts: some.clear()
        read = self.read()                                                    # whoever asked hears which files it took

        def picture():
            out, count, before = pixels(), self.counts(), self.counted
            self.counted = count
            return out, facts, {k: v-before.get(k, 0) for k, v in count.items()}, read
        return picture

    def take(self, item, answer):
        return answer                                    # pictures() hears what comes with it

    def counts(self):
        keys = ("geometry_packs", "geometry_reuses", "acceleration_builds", "ray_pass_frames",
                "temporal_starts", "temporal_looks", "temporal_reuses")
        return {k: v for k, v in self.renderer.device.items() if k in keys}

    def pictures(self, times):
        """The pixels at each time, whoever draws them. Afterwards the report tells about all of them."""
        total, facts = dict.fromkeys(self.counts(), 0), self.facts
        gathered = [{} for _ in facts]
        with closing(flow(self, times)) as made:
            for pixels, more, counts, read in made:
                heard(read)
                for mine, some in zip(gathered, more): mine.update(some)
                for k, v in counts.items(): total[k] = total.get(k, 0)+v
                yield pixels
        self.weather, self.framed, self.held, self.slow = self.facts = gathered
        for (time, name), grasps in sorted(self.held.items(), key=lambda h: h[0]):
            from .grasp import summarize
            summarize(self.report, name, grasps, time)
        if self.slow:
            why = [w for _, w in sorted(self.slow.items())]
            self.report["posed_per_sample"] = {"frames": len(why), "because": {w: why.count(w) for w in dict.fromkeys(why)}}
        self.report["device"] = {**self.renderer.device, **total}

    def pose_at(self, time):
        shot, report = self.shot, self.report
        settled = None
        if views := self.lenses.get(self.cut):
            # walk() inserts by time. On a tie the earlier lens still wins.
            if self.cut not in self.lens_times: self.lens_times[self.cut] = tuple(views)
            times = self.lens_times[self.cut]
            i = bisect_right(times, time)
            if i and (i == len(times) or time-times[i-1] <= times[i]-time): i -= 1
            lenses, settled = views[times[i]]
            shot.sites["lenses"] = {**lenses, "still": True}
        if self.frozen is not None:
            return self.seen(*shot.frame(time,self.frozen))
        scene, camera = shot.frame(time)
        if getattr(scene, "still", False): return scene, camera
        self.heard[time] = getattr(scene, "titles", ())
        if self.action=="render":
            for name,obj in zip(shot.meshes,scene.objects):
                if getattr(obj,"grasps",None):
                    self.held[round(time,6),name] = obj.grasps
        info = self.refine.apply(scene, shot.meshes) if self.refine else None
        if self.reusable:
            scene._static_token = object()
            self.frozen = scene
        if settled: scene.settled = settled
        scene, camera = self.seen(scene, camera)
        if "triangles" not in report:
            if moved := getattr(scene, "moved", None): report["moved"] = moved
            report.update(triangles=sum(drawn(o) for o in scene.objects),
                          objects=sum(getattr(o,"count",1) for o in scene.objects))
            if info:
                report["geometry"] = info
        return scene, camera

    def seen(self, scene, camera):
        """Figures as the camera looks at them, and sculptures as finely as the picture can show them."""
        from . import lean
        scene = lean.toward(scene, camera)
        if getattr(scene,"daylight",0):
            scene = copy(scene)
            towns = [(*town.origin,town.mesh.size) for town in getattr(scene,"towns",{}).values()]
            sky = scene.atmosphere = np.vstack((scene.atmosphere,towns)).astype("f4") if towns else scene.atmosphere.copy()
            if self.plan.get("manual_exposure"): sky[6,3] = -1
            sky[10,0] = len(towns)
        most = getattr(type(self.renderer), "most", None)                      # triangles, for one that lays out every copy by itself
        growing = any(hasattr(o.mesh,"rule") or getattr(o,"covered",False) for o in scene.objects)
        state = getattr(scene,"world",{})
        rain = state.get("rain")
        if state and self.action=="render" and (getattr(scene,"outdoors",False) or self.plan.get("sound")):
            # The solid angle of nearby roofs gives the low patter under the hiss of rain.
            roofs = 0.
            if rain and state["temperature"]>0:
                for o in scene.objects:
                    if hasattr(o.mesh,"roofs") and len(q:=o.mesh.roofs):
                        d = q[:,:3] @ o.transform.T + o.position - camera.eye
                        roofs += np.sum(q[:,3]/(1+(d*d).sum(1)))
            self.weather[scene.surface_time] = (rain if state["temperature"]>0 else 0,
                min(1,float(np.linalg.norm(state["wind"]))/9),state["snow"],state["wet"],roofs/(1+roofs))
        has_nature = hasattr(scene,"_nature") or bool(rain or state.get("snow") or state.get("wet"))
        lands = [i for i,o in enumerate(scene.objects) if hasattr(o.mesh,"grove")]
        if not self.refine and not growing and not has_nature and not lands and not (most and sum(map(drawn, scene.objects)) > most):
            return scene, camera
        objects = scene.objects
        scene = copy(scene)
        scene.objects = list(objects)
        for i in lands:
            o = scene.objects[i] = copy(objects[i])
            eye = np.linalg.solve(o.transform,camera.eye-o.position)
            o.mesh = o.mesh.view(eye,self.plan["internal"][1],camera.fov)
        if has_nature:
            from .nature import seen as nature_seen
            nature_seen(scene, camera)
        if growing:
            from .grow import seen
            whole, high = scene.objects, self.size[1] if self.action=="closer" else self.plan["internal"][1]
            while True:                                                        # as finely as the picture shows, or as this renderer can draw
                scene.objects = list(whole)
                seen(scene,camera,self.size[0]/self.size[1],high)
                if not most or high < 24 or sum(drawn(o) for o in scene.objects) <= most: break
                high *= .75
        if self.refine: self.refine.seen(scene, camera, self.near, self.steady.get(getattr(self, "cut", None)) if self.steady else None)             # goes by the place of each thing in the list
        if most and sum(map(drawn, scene.objects)) > most:
            from .lighter import afar
            afar(scene, camera, self.plan["internal"][1], most, drawn)
        if getattr(scene, "_static_token", None) is not None:                  # what stands still is laid out once for each way it is cut
            scene._static_token = self.laid.setdefault(tuple(id(o.mesh) for o in scene.objects), object())
        return scene, camera

    def __call__(self, t):
        pixels = self.exposure(t)
        words = self.words if self.memory else self.titles(t)
        if not words:
            return pixels
        from .titles import over
        return lambda: over(pixels(), words)

    def titles(self, t):
        """The words at the time of the frame itself. Its poses may all lie to either side."""
        if self.frozen is not None or not isinstance(self.shot, Script): return ()  # only a script has words, and one that stands still has none
        self.heard = {k: v for k, v in self.heard.items() if abs(k-t) < .1}
        if t not in self.heard: self.heard[t] = getattr(self.shot.frame(t, still=True)[0], "titles", ())
        return self.heard[t]

    def within(self, t, alone=False):
        """The time round a frame that its exposure may show. `alone` it also ends where somebody could come or go."""
        lo, hi = self.shot.interval(t)[1:]
        reach = self.plan.get("shutter_seconds", 0)/2
        if (alone or self.action == "preview") and reach and self.plan.get("subframes", 1)>1 and isinstance(self.shot, Script) and (alone or "cuts" not in self.shot.data):
            a,b = max(lo,t-reach),min(hi,t+reach)
            inside = {at for at in self.shot.branches | self.shot.cast_changes if a<at<b or alone and at==b}
            if alone and np.nextafter(t,np.inf) in inside: inside.discard(t)       # what ends just after this moment is still there in it
            for at in sorted(inside) if alone else self.shot.hops(sorted({a,t,b} | inside)):
                if at <= t: lo = at
                else: hi = min(hi, np.nextafter(at, -np.inf))
        return lo, hi

    def survey(self, t, lo, hi):
        """Learn how the camera goes between two cuts, before the first picture there."""
        # Before any pose of the shot is made, and also by a helper that was given the survey of the camera.
        if self.steady is not None and self.refine and lo not in self.steady: self.steady[lo] = self.finest(lo, hi)
        if lo in self.paths:
            return
        first = lo if self.memory else t
        self.shot.sites.pop("lenses",None)
        # Where the lens first stands is where the town is cut for, so that comes first. Nothing is made for it unless it is drawn.
        ready = first==t and not self.shot.has_faces
        if ready and isinstance(self.shot, Script):
            # This first reading can serve as the pose unless it discovers a face.
            self.shot.sites["discover"] = True
            try: here = self.pose_at(first)
            finally: self.shot.sites.pop("discover")
        else: here = self.pose_at(first) if ready else self.shot.frame(first,still=True)
        self.next_pose = (lo,first,here) if ready and not self.shot.has_faces else None
        self.paths[lo],self.lenses[lo] = [],{}
        if self.memory or self.shot.has_faces or self.shot.sites.get("lenses"):
            times = moments(self.shot,lo,hi,self.keys,t)
            cameras,self.lenses[lo] = walk(self.shot,times,first,here)
            if self.memory:
                path = [(*v.eye,2*np.tan(np.radians(v.fov/2))/self.plan["internal"][1]) for v in (cameras[k] for k in sorted(times))]
                path = [p for i,p in enumerate(path) if not i or p!=path[i-1]]           # a camera that rests is in one place
                self.paths[lo] = [path[round(i)] for i in np.linspace(0,len(path)-1,min(256,max(2,len(path))))]
            if not self.memory: self.next_pose = None                               # the walk may have found another lens for it

    def finest(self, lo, hi):
        """Look through a shot from one cut to the next, twice a second, for the finest its strands need to be."""
        end = max(lo, hi-1.e-5)
        return self.refine.finest(self.shot.frame(float(t)) for t in np.linspace(lo, end, max(2, int(np.ceil((end-lo)*2))+1)))

    def told(self, lo, t, pose):
        """Keep whether there is thin cloth at this moment."""
        if (lo,round(t,6)) not in self.thin: self.thin[lo,round(t,6)] = sheer(pose[0])
        return pose

    def look(self, place, lo, hi, t, then):
        """The poses of a frame and of the one after it, which is the next to be asked for."""
        self.cut = lo
        here = next((pose for pose in (self.next_pose,self.asked) if pose and pose[:2]==(lo,t)),None)
        here = here[2] if here else self.pose_at(t)
        if self.asked and self.asked[1]<=t: self.asked = None
        self.told(lo,t,here)
        self.said[place] = getattr(here[0],"titles",())                          # stays as long as the look does
        self.near = {}
        then = max(t,min(then,hi-1.e-5))                                         # at a cut the next view is already another
        after = self.asked[2] if self.asked and self.asked[:2]==(lo,then) else self.pose_at(then)
        self.next_pose = lo,then,after
        return here,after

    def exposure(self, t):
        shot, renderer, pose_at, (w, h) = self.shot, self.renderer, self.pose_at, self.size
        self.near = {}
        total = self.plan.get("subframes",1)
        interval = self.plan.get("shutter_seconds",0)
        preview = self.action == "preview"
        lo,hi = self.within(t)
        self.cut = lo
        self.survey(t,lo,hi)
        self.near = {}
        # Each frame with thin cloth has looks of its own. All others share theirs with the frames around them, which have
        # mostly told already what is in this one.
        if self.memory and (lo,round(t,6)) not in self.thin:
            shift = self.plan.get("from",0.); at = shift+round((t-shift)*self.plan["sampling_fps"])/self.plan["sampling_fps"]      # as the looks count it
            self.asked = lo,at,self.told(lo,t,self.next_pose[2] if self.next_pose and self.next_pose[:2]==(lo,t) else self.pose_at(t))
        apart = bool(self.memory) and self.thin[lo,round(t,6)]
        if self.memory and not apart:
            self.near = {}                                   # how finely the probe was cut is not for the looks
            fps = self.plan["sampling_fps"]
            shift = self.plan.get("from",0.)
            here = round((t-shift)*fps)                       # count from the trim, which can fall halfway between frames
            offset = round(shift*fps)                         # keep the sampling pattern of the untrimmed shot
            opens, ends = int(np.floor((lo-shift)*fps))-1, int(np.ceil((hi-shift)*fps))+1
            while opens<here and shift+opens/fps<lo: opens += 1                     # a cut may lie a hair beside a frame
            while ends>here and shift+ends/fps>=hi: ends -= 1
            first = min(here,max(opens,min(here-self.memory,ends+1-total)))        # the nearest ones, on one side where a cut is near
            last = max(here,min(ends,first+total-1))
            looks = [(offset+i,(lo,shift+i/fps),partial(self.look,(offset+i)%total,lo,hi,shift+i/fps,shift+(i+1)/fps)) for i in range(first,last+1)]
            pixels = renderer.recall(looks,here-first,interval*fps,self.paths[lo])
            self.words = self.said[(offset+here)%total]
            return pixels
        if apart:
            self.asked, self.next_pose, self.words = None, None, self.titles(t)
            lo,hi = self.within(t,True)                          # who comes or goes within the exposure is there for all of it or not at all
        ready = self.next_pose and self.next_pose[0]==lo and abs(t-self.next_pose[1])<1.e-10 and self.next_pose[2]
        # Even a straight midpoint can miss a whole gesture between two keys.
        i = bisect_right(self.keys,t-interval/2)
        keyed = i<len(self.keys) and self.keys[i]<t+interval/2
        if self.running and interval and not keyed and (total>1 if self.draft else 2<total<9) and not apart:
            # What moves on a curve does so for a while, and each look costs poses. So one frame in eight answers for those after it.
            after = round(t*self.plan["fps"])%8
            if self.draft or not after or self.runs(max(lo, t-after/self.plan["fps"]), lo, hi):
                with suppress(ValueError):                       # something comes, goes, hops or changes its shape
                    if (frame := self.follow(t, lo, hi, interval)) is not None:
                        return frame
        # Many samples of smooth motion: two poses go up, the GPU makes the rest.
        # Motion a line cannot follow takes a pose per sample, as does a changing cast.
        if total>8 and interval and not keyed and not self.draft and hasattr(renderer,"sweep"):
            near, far = max(lo,t-interval/2), min(hi,t+interval/2)
            poses = [pose_at(near), pose_at(near+.4*(far-near)), pose_at(far)]
            if apart and all(getattr(one,"near_fitted",False) for one,_ in poses):      # it moves along with a lens that comes nearer, and one does for all three
                plane = min(c.near for _,c in poses); poses = [(one,replace(c,near=plane)) for one,c in poses]
            try:
                if apart and not same_cast([one for one,_ in poses]): raise ValueError("things come and go")
                ends = cast(poses)
                if why := bend(*ends, .4, h):
                    raise ValueError(why)
                frame = renderer.sweep(ends[0], ends[2], t)
            except ValueError as e:
                # Every sample is posed on its own, which looks the same and takes much longer.
                self.slow[t] = re.sub(r" \(\d+ of .*", "", str(e))
            else:
                if preview:
                    self.framed[t] = framing(shot, *pose_at(t), w/h)
                return frame
        def moment(i):
            if self.plan.get("paths"):
                from ashen_core.renderer import shutter_moment
                return shutter_moment(self.plan["paths"],total,i)
            return (i+.5)/total
        if total==1 or not interval or preview:
            scene, camera = ready or pose_at(t)
        else:
            scene, camera = pose_at(max(lo,t+interval*(moment(0)-.5)))
        if preview:
            self.framed[t] = framing(shot, scene, camera, w/h)
        if total == 1 or not interval:
            return renderer.still(scene, camera)
        # Evaluate animation at actual shutter times, even for previews.
        def exposure():
            for i in range(total):
                sample = t+interval*(moment(i)-.5)
                if i or preview:
                    yield pose_at(min(hi,max(lo,sample)))
                else:
                    yield scene,camera
        return renderer.submit(exposure(), t)


    def halves(self, times, lo, hi):
        """Poses halfway between two frames, which serve the frame before and the one after."""
        times = [min(hi, max(lo, round(t, 9))) for t in times]                # the same moment from either side
        self.passed = {k: self.passed.get(k) or self.pose_at(k) for k in times}
        out = [self.passed[k] for k in times]
        if self.near: self.passed = {}                                        # finer cuts were picked for this frame only
        return out

    def straight(self, poses, height):
        """The poses with the same things in each, if they lie on a line as far as a picture this high can show."""
        with suppress(ValueError):                                            # something came, went or changed its shape
            poses = cast(poses)
            return None if bend(*poses, .5, height) else poses

    def between(self, t, lo, hi):
        """The poses half a frame before and after this moment, or None where something strays from the line between them by a pixel."""
        step = 1/self.plan["fps"]
        near = self.pose_at(t), *self.halves((t-.5*step, t+.5*step), lo, hi)
        there = [[getattr(o, "known_as", None) for o in scene.objects if not hasattr(o, "batch")] for scene, _ in near]
        high = self.size[1]/3 if self.draft else self.size[1]
        line = there[0] == there[1] == there[2] and self.straight([near[1], near[0], near[2]], high) is not None
        self.straights[round(t, 6)] = line
        return cast(near[1:]) if line else None

    def runs(self, t, lo, hi):
        """Whether things move on straight lines round a moment. Every process finds the same."""
        if round(t, 6) not in self.straights:
            kept, self.near = self.near, {}                                   # how finely that frame is cut is not for the one that asks
            self.between(t, lo, hi)
            self.near = kept
        return self.straights[round(t, 6)]

    def follow(self, t, lo, hi, interval):
        """Share the half frames but always look at the middle. Even in a draft the near plane can move there alone."""
        step, total, high = 1/self.plan["fps"], self.plan["subframes"], self.size[1]
        within = min(1, interval/step)
        ends = self.between(t, lo, hi)
        if ends or not self.draft:
            return ends and self.renderer.sweep(*ends, t, within=within)
        near = [self.pose_at(min(hi, max(lo, t+k))) for k in (-interval/2, 0, interval/2)]
        # A replacement or a moving plane needs the actual shutter samples, even in a draft.
        line = cast(near)
        if not bend(*line, .5, high/3):
            return self.renderer.sweep(line[0], line[2], t)
        return self.renderer.submit((near[3*i//total] for i in range(total)), t)


def levels(pixels):
    """How dark, middling and bright a picture is."""
    return np.percentile(pixels[::4, ::4] @ [.2126, .7152, .0722], [5,50,95]).round(1).tolist()


def told(draw, shot, time):
    """What stands in a shot at one moment, counted as it would be drawn."""
    scene, _ = draw.pose_at(time)
    return counts(shot, scene, time)


def counts(shot, scene, time):
    # Traffic and broken pieces can follow the last named mesh.
    names, each = iter(shot.meshes), []
    for i, o in enumerate(scene.objects):
        name = next(names, None) or getattr(o, "known_as", None) or getattr(o, "owner", None) or f"object {i+1}"
        each.append((triangle_count(o.mesh)*getattr(o, "count", 1), name, getattr(o, "count", None)))
    return {"at": time, "objects": len(each), "copies": sum(n or 0 for _, _, n in each), "triangles": sum(t for t, _, _ in each),
            "heaviest": [{"name": name, **({} if n is None else {"copies": n}), "triangles": t} for t, name, n in sorted(each, key=lambda e: -e[0])[:5]]}


def contact(pictures, words):
    """Pictures of one size on one sheet up to 1920 wide, each with its words in the corner."""
    from PIL import ImageDraw
    from .shared import font
    w, h = pictures[0].size
    n = len(pictures)
    across = min(range(1, n+1), key=lambda k: abs(np.log(k*w/(-(-n//k)*h)/2)) + -n%k/n)   # about twice as wide as high, with few empty places
    k = min(1, 1920/across/w)
    w, h = round(w*k), round(h*k)
    sheet = Image.new("RGB", (w*across, h*-(-n//across)))
    size = max(12, round(min(w, h)/14))
    for i, (picture, word) in enumerate(zip(pictures, words)):
        x, y = i%across*w, i//across*h
        sheet.paste(picture.resize((w, h), Image.Resampling.LANCZOS), (x, y))
        ImageDraw.Draw(sheet).text((x+size//2, y+size//3), word, font=font(size), fill="white", stroke_width=max(1, size//10), stroke_fill="black")
    return sheet


def same_cast(scenes):
    """Whether several moments hold the same things, copy for copy."""
    first, *others = [[(getattr(o,"known_as",None), motion_ids(o)) for o in one.objects] for one in scenes]
    def same(i, j): return i is j or i is not None and j is not None and i.dtype==j.dtype and np.array_equal(i,j)
    return all(len(first)==len(one) and all(a==b and same(i,j) for (a,i),(b,j) in zip(first,one)) for one in others)


def sheer(scene):
    """Whether somebody here wears cloth one can see through. It covers a share of the looks at a dot, and one look has no share: it would be there in one frame and gone in the next."""
    for thing in scene.objects:
        mesh = getattr(thing,"mesh",None); worn = getattr(getattr(mesh,"rest",mesh),"worn",None)
        if worn is None or worn.seen is None: continue
        if not hasattr(worn,"sheer"): own = worn.seen["own"][:,0]; worn.sheer = bool(((own[:,2] > 0) & (own[:,2] < 127) & (own[:,0] != -127)).any())      # teeth and lids wear their own colour and hold still
        if worn.sheer: return True
    return False


def lit(shot):
    """Whether surfaces take their light from the sky or from lamps, in any shot of the film."""
    ends = [0.,*(cut["at"] for cut in shot.data.get("cuts",())),shot.data["duration"]]
    times = {t for a,b in zip(ends,ends[1:]) for t in (a,(a+b)/2,b-1e-4*(b-a))}                # a lamp can come on later
    return any(getattr(scene,"daylight",0) or len(getattr(scene,"lamps",())) for scene in (shot.frame(t,still=True)[0] for t in sorted(times)))


def gathers(shot, plan, settings, film, draft, free=True):
    """Light is all in one look. A film keeps those of the frames around each, a still takes enough inside one shutter.
    Not if the number of looks is no longer `free` to choose."""
    remembers = getattr(Renderer,"remembers",None)                   # not every renderer can
    if plan["lighting"]!="raster" or plan.get("subframes",1)<2 or not remembers or not remembers(getattr(shot,"source",None) if hasattr(shot,"build") else None): return
    if free and lit(shot):
        plan["neighbours"] = around = (2 if draft else 4) if film else 0
        plan["samples"] = settings["samples"] = 1
        plan["subframes"] = settings["subframes"] = looks = 2*around+1 if around else 8 if draft else 32
        plan["scene_samples"] = plan["frames"]*(1 if around else looks)
    elif draft and plan["subframes"]<9:
        plan["samples"] = settings["samples"] = 4                    # few looks leave the edges to these


def plain(look):
    """A photo shot uses Film while a draft is drawn or a hand moves."""
    if look.get("quality") == "photo" or look.get("lighting") == "paths":
        look.update(quality="film", lighting="raster")
        look.pop("paths", None)
        look.pop("gi_samples", None)


def optics(shot, options, *args, resolve_settings=resolve):
    auto = ("aperture" not in options and options.get("subframes", 4) > 1
            and getattr(shot, "has_focus", False) and not getattr(shot, "soft", False))
    if auto: options["aperture"] = 6
    plan, settings = resolve_settings(options, *args)
    if auto: settings["auto_aperture"] = True
    return plan, settings


def edges(shot, args):
    """Samples requested by the shot before the device chooses how to gather them."""
    options = dict(args)
    if getattr(shot,"places",None) and args.get("quality","film")=="film" and args.get("lighting")!="paths":
        options.setdefault("subframes",48)            # soft edges of a cut-out add up from many samples
    sharp = args.get("subframes")==1 or args.get("quality")=="standard" and not any(args.get(k) for k in ("subframes","shutter","aperture","focus"))
    if not sharp and getattr(shot,"soft",False) and args.get("quality")!="photo" and args.get("lighting")!="paths":
        options.setdefault("subframes",32 if options.get("quality","film") == "film" else 12)      # a soft edge is many sharp ones
    return options, sharp


def planned(shot, action, args, size, wide, frames, fps, resolve_settings=resolve):
    """How a shot is to be drawn: the plan, the settings of the renderer, and whether what it shows stands still."""
    options, sharp = edges(shot, args)
    plan, settings = optics(None if sharp else shot,options,action,size,*wide,frames,fps,resolve_settings=resolve_settings)
    prepare(shot,plan,action)
    if resolve_settings is resolve and "samples" not in args: gathers(shot,plan,settings,action=="render",size=="draft","subframes" not in args)
    if getattr(shot, "soft", False) and "aperture" not in args and plan.get("subframes", 1) > 1:
        plan["aperture"] = "scene"
    if getattr(shot, "has_focus", False) and plan.get("aperture") and "focus" not in args:
        plan["focus"] = "scene"
    if shot.data.get("cuts"):
        plan["cuts"] = shot.data["cuts"]
    reusable = getattr(shot,"static",False) and args.get("reuse",True)
    plan["reuse_geometry"] = reusable
    if steady(): plan["steady_blend"] = True
    if settings.get("lifelike") and getattr(Renderer, "optional_looks", False) and (asked := looks()): plan["looks_asked"] = asked
    return plan, settings, reusable


def glimpses(stills):
    """The pictures of a sheet, from pairs of a shot and its options. Whoever reads them one by one has the next ones laid out
    while the chip still draws. Nothing of them stays on disk."""
    begun = deque()

    def finish():
        shot, plan, at, draw, pixels = begun[0]
        with Live(keep=True, doing="preview", name=getattr(shot, "name", None), width=draw.size[0], height=draw.size[1], frames=1, fps=60,
                  revision="0"*20, at=at, geometry=plan["geometry"]) as live:
            live.notice(out := pixels())
        begun.popleft()
        draw.close()
        return Image.fromarray(out)
    try:
        for shot, args in stills:
            size, at = args.get("size", "hd"), args.get("at", 0)
            wide = dimensions(shot.data, size)
            plan, settings, reusable = planned(shot, "preview", args, size, wide, 1, 60)
            draw = Drawing(shot, plan, settings, wide, size, action="preview", reusable=reusable)
            draw.open()
            begun.append((shot, plan, at, draw, None))
            begun[-1] = (shot, plan, at, draw, draw(at))
            if len(begun) == Drawing.ahead: yield finish()
        while begun: yield finish()
    finally:
        for *_, draw, _ in begun: draw.close()


def glimpse(shot, **args):
    picture, = glimpses([(shot, args)])
    return picture


def render(shot, action, args, revision, **options):
    """Draw a take. Whoever has more to do before it may be seen gives a folder `aside` for it, and moves it when it is done."""
    # Finding cuts and listening for impacts can already ask for a whole motion.
    with sharing() if action=="render" else nullcontext():
        return take(shot, action, args, revision, **options)


def take(shot, action, args, revision, *, renderer_type=Renderer, writer=stream, resolve_settings=resolve, aside=None):
    start = perf_counter()
    size = args.get("size", DEFAULT_SIZE[action])
    w, h = dimensions(shot.data, size)
    fps, duration = args.get("fps", 60), shot.data["duration"]
    count = max(1, round(duration*fps))
    at = args.get("at", 0)
    several = action == "preview" and isinstance(at, list)
    times = [float(t) for t in np.linspace(0, max(0, duration - 1/fps), 6)] if action == "board" else list({round(t, 4): t for t in at}.values()) if several else [at]
    frames = count if action == "render" else len(times)
    plan, settings, reusable = planned(shot, action, args, size, (w, h), frames, fps, resolve_settings)
    music = None
    custom = None
    if action=="render":
        audio_args = {k:v for k,v in args.items() if k in sound.OPTIONS or k in sound.LOCAL}
        default = getattr(shot,"soundtrack",None)
        if default is not None and "soundtrack" not in audio_args:
            audio_args = {**sound.defaults(default),**audio_args}
        if args.get("impacts"):
            from .dynamics import impact_cues
            hits = impact_cues(shot,count/fps)
            plan["impact_cues"] = len(hits)
            audio_args["cues"] = [*audio_args.get("cues",[]),*hits]
        if args.get("footsteps"):
            from .feet import cues as footsteps
            contacts = footsteps(shot.contacts() if isinstance(shot, Script) else shot,count/fps)
            plan["footsteps"] = sum(c["count"] for c in contacts)
            audio_args["cues"] = [*audio_args.get("cues",[]),*contacts]
        if audio_args:
            outdoors = (isinstance(shot, Script) or "world" in shot.data or "weather" in shot.data
                        or "wind" in shot.data.get("light",{}) or "light.wind" in shot.data.get("tracks",{}))
            music = sound.plan(audio_args,count/fps,weather=outdoors,shot=shot)
            if music:
                plan["sound"] = music
        else:
            custom = getattr(shot,"score",None)
            if custom:
                plan["sound"] = "Python score(t)"
    if plan.get("codec") == "png16" and (music or custom):
        raise Problem("codec", "PNG sequences cannot contain audio. Choose a movie codec")
    if args.get("resume"):
        from hashlib import sha256
        # The writer also checks the shader digest, frame count, size, rate and codec.
        key = json.dumps([shot.data, plan], sort_keys=True, separators=(",",":")).encode()
        plan["checkpoint"] = sha256(key).hexdigest()
    if not 0 <= min(times) <= max(times) <= duration:
        raise Problem("at", f"Choose seconds between 0 and {duration}")
    if args.get("dry_run"):
        out = {"plan":plan, "action":action, "dry_run":True}
        if action != "render":                        # all of the work but the drawing, on a tiny target
            with Drawing(shot, plan, settings, (64, 64), "draft", action=action, renderer_type=renderer_type) as draw:
                out["moments"] = [told(draw, shot, t) for t in times]
                if hasattr(draw.renderer, "started"): draw.renderer.started()
        return out
    if TAKES.is_symlink():
        raise ValueError("Use a local takes directory")
    directory = Path(tempfile.mkdtemp(prefix="shot-", dir=aside or TAKES))
    if isinstance(shot, Script):
        (directory/"shot.py").write_bytes(shot.text)
        if not aside: allow(*opened(directory/"shot.py"))                # it is running
    else:
        (directory/"scene.json").write_text(json.dumps(shot.written, indent=2)+"\n")
    report = dict(action=action, revision=revision, width=w, height=h, plan=plan, options=args)
    name = getattr(shot, "name", None)
    if name:
        report["name"] = name

    def waits(seconds):
        live.say(doing="waiting" if seconds is None else action)
        if seconds is not None: machine.waited(seconds)
        if seconds is None or seconds > 1: print("Another film is being drawn, and there is not enough free memory for both. This one waits and then begins by itself."
              if seconds is None else f"It begins now, after {seconds:.0f} s.", file=sys.stderr, flush=True)
    drawing = Drawing
    timed = action == "render" and args.get("timings")
    if timed:
        if renderer_type is not Renderer:
            raise Problem("timings", "Interval timings require the Mac Metal renderer")
        from .timings import TimedDrawing, TimedRenderer
        drawing, renderer_type = TimedDrawing, TimedRenderer
    with (Machine() as machine,
          Live(keep=revision == "0"*20, doing=action, folder=str(TAKES/directory.name), name=name, width=w, height=h, frames=frames, fps=fps,
               revision=revision, at=at, geometry=plan["geometry"]) as live,
          film(waits) if action == "render" else nullcontext(lambda: None) as shown,
          drawing(shot, plan, settings, (w, h), size, action=action, report=report, reusable=reusable, running=action == "render",
                  renderer_type=renderer_type) as draw):
        def drawn_at(times):
            for pixels in draw.pictures(times):
                shown()
                live.notice(pixels)
                yield pixels

        if action == "render":
            codec = plan["codec"]
            dest = directory/("frames" if codec == "png16" else "film"+movie_suffix(codec))
            if plan.get("checkpoint"):
                writer(dest, draw, count, fps, w, h, **movie_options(codec))
                report["device"] = draw.renderer.device
            else:
                with closing(drawn_at([i/fps for i in range(count)])) as ready:
                    if timed: draw.begin()
                    def next_frame(t):
                        return lambda: next(ready)
                    next_frame.plan, next_frame.report = plan, report
                    writer(dest, next_frame, count, fps, w, h, **movie_options(codec))
                    if timed: draw.finish(machine)
                    for _ in ready: pass
            weather = draw.weather
            report.update(frames=count, fps=fps, seconds=count/fps, codec=codec)
            if weather and not custom and (music or not audio_args):
                music = sound.outdoors(music,weather,count/fps)
                if music: plan["sound"] = music
            if sound.empty(music):
                music = None
                plan.pop("sound")
            if music or custom:
                scored = directory/("scored"+dest.suffix)
                # Keep a usable movie and receipt if an optional soundtrack fails.
                report.update(file=str(dest), machine=machine.told(), elapsed=round(perf_counter()-start, 3))
                (directory/"receipt.json").write_text(json.dumps(report, indent=2)+"\n")
                live.say(doing="sound", left=None)
                try:
                    with redirect_stdout(sys.stderr):
                        if music:
                            sound.produce(music,scored,dest)
                        else:
                            soundtrack(custom, dest, scored, count/fps)
                except MemoryError as exc:
                    from .agent import failure
                    raise Problem("score", f"{failure(exc)['message']} Silent movie saved at {dest}") from exc
                except Exception as exc:
                    raise Problem("score", f"{exc}. Silent movie saved at {dest}") from exc
                report["audio"] = sound.AUDIO
                dest = scored
        elif action == "board":
            dest = directory/"board.jpg"
            sheet = Image.new("RGB", (w*3, h*2))
            for i, pixels in enumerate(drawn_at(times)):
                sheet.paste(Image.fromarray(pixels), (i%3*w, i//3*h))
            sheet.save(dest, quality=91)
            report.update(times=np.round(times, 4).tolist())
        elif several:
            dest = directory/"board.jpg"
            stills, pictures = [], []
            for pixels, t in zip(drawn_at(times), times):              # in this order it runs to its end
                word = f"{t:.4f}".rstrip("0").rstrip(".")
                file = directory/f"at-{word}.png"
                save_png(file, pixels)
                stills.append({"at": t, "file": str(file), "luma_5_50_95": levels(pixels)})
                picture = Image.fromarray(pixels)
                picture.thumbnail((1920, 1920))
                pictures.append(picture)
            for one in stills: one["framing"] = draw.framed[one["at"]]         # known once all are drawn
            contact(pictures, [f"{Path(s['file']).stem[3:]} s" for s in stills]).save(dest, quality=91)
            report["stills"] = stills
            del report["width"], report["height"]      # those of a still are in the plan, and the sheet has its own
        else:
            dest = directory/"preview.png"
            pixels, = drawn_at([at])
            save_png(dest, pixels)
            report["framing"] = draw.framed[at]
            report["at"] = at
            report["luma_5_50_95"] = levels(pixels)
    if isinstance(shot, Script) and shot.file and not aside:
        from .reel import Home, along
        if Home.now and (ran := along(shot.file, dict(Home.now.read()), directory)): moved(directory/"shot.py", ran)
    report.update(file=str(dest), take=directory.name, machine=machine.told(), elapsed=round(perf_counter()-start, 3))
    if action == "render" and (getattr(shot, "blows", None) or hasattr(shot, "struck")):
        from .notice import backward
        if wrong := backward(shot, 0, count/fps): report["found"] = wrong          # watch has only the picture to go by
    receipt = directory/"receipt.json"
    receipt.write_text(json.dumps(report, indent=2)+"\n")
    result = {k: report[k] for k in ("revision","take","file","moved","elapsed","machine","frames","fps","audio","luma_5_50_95","times","found")
              if k in report}
    result["receipt"] = str(receipt)
    if timed: result["timings"] = report["timings"]["summary"]
    if "grasp_summary" in report:
        result["grasp_summary"] = report["grasp_summary"]
    if ("sound" in plan or "subframes" in plan or plan["quality"] != "standard" or settings.get("hdr")
            or plan["scale"] != "native" or plan["lighting"] != "raster"):
        result["plan"] = dict(plan,sound=sound.summary(music)) if music else plan
        if plan["lighting"] in ("gi", "reflections", "ray") and report["device"].get("ray_pass_frames") == 0:
            result["warning"] = "No triangle geometry. Sky and post shaders alone do not trace rays."
    if several:
        result["stills"] = [{k:v for k,v in still.items() if k != "framing"} for still in report["stills"]]
    elif action == "preview":
        boxes = report["framing"]
        if len(boxes) <= 12:
            # Keep the reply compact. Full rig coordinates stay in the receipt
            # and are available from inspect without another draw.
            result["framing"] = {key:{k:v for k,v in box.items() if k != "joints"}
                                 for key,box in boxes.items()}
        else:
            result["objects"] = len(boxes)
            result["outside"] = sum(v["frame"] == "outside" for v in boxes.values())
    return result
