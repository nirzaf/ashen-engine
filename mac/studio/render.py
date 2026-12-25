"""Preview and stream the same camera samples through the selected renderer."""
from contextlib import redirect_stdout, suppress
from copy import copy
import sys
import json
import os
import re
import shutil
from pathlib import Path
import tempfile
from time import perf_counter

import numpy as np
from PIL import Image
from ashen_core import Renderer, save_png
from encode import stream
from .audio import soundtrack
from . import sound
from .direct import Script
from .live import Live
from .scene import framing
from .schema import Problem
from .quality import resolve
from .sculpt import triangle_count
from .surfaces import Refinement

ROOT = Path(__file__).resolve().parents[2]
TAKES = ROOT / "takes"
SIZES = {"draft": (640, 360), "hd": (1280, 720), "full": (1920, 1080), "4k": (3840, 2160)}
EXACT = r"([1-9]\d{1,3})x([1-9]\d{1,3})"
SIZE = {"type": "string", "pattern": "^("+"|".join(SIZES)+"|"+EXACT+")$", "description": ", ".join(SIZES)+", or exact pixels such as 1080x1350"}


def dimensions(data, size):
    if size not in SIZES:
        w, h = map(int, re.fullmatch(EXACT, size).groups())
        if w % 2 or h % 2 or not (64 <= w <= 8192 and 64 <= h <= 8192):
            raise Problem("size", "Give a size as WIDTHxHEIGHT with even numbers from 64 to 8192")
        return w, h
    w, h = SIZES[size]
    return {"portrait": (h, w), "square": (h, h), "wide": (w, h)}[data.get("aspect", "wide")]


def cast(poses):
    """The poses of one exposure with the same things in each. A named thing, or a copy with
    an id, that comes or goes in between holds still where it was seen."""
    lists = []
    for scene, _ in poses:
        plain, named = 0, {}
        for obj in scene.objects:
            key = getattr(obj, "known_as", None)
            if key is None:
                key, plain = plain, plain+1
            named[key] = obj
        lists.append(named)
    if any(list(one) != list(lists[0]) for one in lists):
        if len({sum(isinstance(k, int) for k in one) for one in lists}) > 1:
            return poses                                                    # nobody can tell which one is new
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
        ids = [getattr(o, "ids", None) for o in crowd]
        if any(i is None for i in ids) or all(np.array_equal(ids[0], i) for i in ids[1:]):
            continue
        every = np.unique(np.concatenate(ids))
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
    always = np.sum([np.isin(every, i, assume_unique=True) for i in ids], axis=0) == len(crowd)
    balls = all(getattr(o, "balls", None) is not None for o in crowd)
    fields = ["records", "reach"]+["balls"]*balls
    # Where a copy that is not in all of them stands: as the middle pose has it, if it does.
    still = {k: np.empty((len(every), *getattr(crowd[0], k).shape[1:]), getattr(crowd[0], k).dtype) for k in fields}
    for one, there in sorted(zip(crowd, places), key=lambda p: p[0] is crowd[middle]):
        for k in fields:
            still[k][there] = getattr(one, k)
    for one, own in zip(crowd, places):
        whole, stays = copy(one), always[own]
        for k in fields:
            field = still[k].copy()
            field[own[stays]] = getattr(one, k)[stays]
            setattr(whole, k, field)
        whole.ids, whole.count = every, len(every)
        whole.low, whole.high = np.min([o.low for o in crowd if o.count], axis=0), np.max([o.high for o in crowd if o.count], axis=0)
        yield whole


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
    if drift*pixels > np.linalg.norm(target-eye) or abs(off(ca.fov, cm.fov, cb.fov))*height > cm.fov:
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
    for k, (x, y, z) in enumerate(zip(a.objects, m.objects, b.objects)):
        if hasattr(y, "records"):
            if not getattr(x, "count", 1) == y.count == getattr(z, "count", 1):
                return f"{called(y, k)} comes and goes. Give its copies ids"
            move = off(x.records[:, :12], y.records[:, :12], z.records[:, :12]).reshape(-1, 3, 4)
            size, place = reach(y.mesh.positions), y.records[:, 3:12:4]
        else:
            if hasattr(x, "records") or hasattr(z, "records"):
                return f"{called(y, k)} changes its kind"
            move = np.column_stack((off(x.transform, y.transform, z.transform),
                                    off(x.position, y.position, z.position)))[None]
            size, place = reach(y.mesh.positions) if np.abs(move[0, :, :3]).max() > 1e-9 else 0, np.asarray(y.position)[None]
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
            gap = gap+reach(off(p, q, r))*np.abs(y.transform).max()
        away = np.maximum(np.linalg.norm(place-eye, axis=1)-size, cm.near)
        # A pixel, and for what draws a long streak across the picture a small part of its length.
        turned = (z.records[:, :12]-x.records[:, :12]).reshape(-1, 3, 4)[:, :, :3] if hasattr(y, "records") else np.subtract(z.transform, x.transform)[None]
        sight = place-eye
        sight = sight/np.maximum(np.linalg.norm(sight, axis=1, keepdims=True), 1e-9)
        past = way*long-np.subtract(cb.eye, ca.eye)
        travel = np.linalg.norm(past-(past*sight).sum(axis=1, keepdims=True)*sight, axis=1)+size*np.linalg.norm(turned, axis=(1, 2))
        if (stray := (gap-.03*travel)*pixels > away).any():
            return f"{called(y, k)} jumps or spins fast"+(f" ({int(stray.sum())} of {len(stray)} copies)" if len(stray) > 1 else "")
    return None


class Drawing:
    """One shot at one size. Call it with a time to start a frame, and call what it gives back for the pixels."""

    def __init__(self, shot, plan, settings, size, name="full", *, action="render", report=None, reusable=None, running=False, renderer_type=Renderer):
        """`running` says that frames are asked for one after another, so each can share its poses with the next."""
        self.running, self.passed = running and hasattr(renderer_type, "sweep"), {}
        self.shot, self.plan, self.size, self.action = shot, plan, size, action
        self.report = {} if report is None else report
        self.reusable = getattr(shot,"static",False) if reusable is None else reusable
        self.duration = shot.data["duration"]
        self.refine = Refinement(shot.data, plan["internal"][1]) if plan["geometry"] == "auto" else None
        self.frozen, self.near, self.laid = None, {}, {}
        shadow_size = plan.get("shadow_size", 1024 if name == "draft" else 3072 if max(size) > 2600 else 2048)
        self.renderer = renderer_type(*size, shadow_size,
                                      source=shot.source if isinstance(shot, Script) else None, **settings)
        self.report["shader"] = self.renderer.shader_sha256

    def __enter__(self):
        self.renderer.__enter__()
        return self

    def __exit__(self, *problem):
        return self.renderer.__exit__(*problem)

    def pose_at(self, time):
        shot, report = self.shot, self.report
        if self.frozen is not None:
            return self.seen(*shot.frame(time,self.frozen))
        scene, camera = shot.frame(time)
        self.words = getattr(scene, "titles", ())
        if self.action=="render":
            for name,obj in zip(shot.meshes,scene.objects):
                if getattr(obj,"grasps",None):
                    from .grasp import summarize
                    summarize(report,name,obj.grasps,time)
        info = self.refine.apply(scene, shot.meshes) if self.refine else None
        if self.reusable:
            scene._static_token = object()
            self.frozen = scene
        scene, camera = self.seen(scene, camera)
        if "triangles" not in report:
            report.update(triangles=sum(triangle_count(o.mesh)*getattr(o,"count",1) for o in scene.objects),
                          objects=sum(getattr(o,"count",1) for o in scene.objects))
            if info:
                report["geometry"] = info
        return scene, camera

    def seen(self, scene, camera):
        """Sculptures as finely as the picture can show them."""
        if not self.refine:
            return scene, camera
        objects = scene.objects
        scene = copy(scene)
        scene.objects = list(objects)
        self.refine.seen(scene, camera, self.near)
        if getattr(scene, "_static_token", None) is not None:                  # what stands still is laid out once for each way it is cut
            scene._static_token = self.laid.setdefault(tuple(id(o.mesh) for o in scene.objects), object())
        return scene, camera

    def __call__(self, t):
        self.words = ()
        pixels = self.start(t)
        words = self.words
        if not words:
            return pixels
        from .titles import over
        return lambda: over(pixels(), words)

    def start(self, t):
        shot, renderer, pose_at, (w, h) = self.shot, self.renderer, self.pose_at, self.size
        self.near = {}
        total = self.plan.get("subframes",1)
        interval = self.plan.get("shutter_seconds",0)
        preview = self.action == "preview"
        lo,hi = 0.,self.duration
        if shot.data.get("cuts"):
            _,lo,hi = shot.interval(t)
        if self.running and total>1 and interval:
            with suppress(ValueError):                           # something comes, goes, hops or changes its shape
                return self.follow(t, lo, hi, interval)
        # Many samples of smooth motion: two poses go up, the GPU makes the rest.
        # Motion a line cannot follow takes a pose per sample, as does a changing cast.
        if total>8 and interval and not self.running and hasattr(renderer,"sweep"):
            near, far = max(lo,t-interval/2), min(hi,t+interval/2)
            ends = cast([pose_at(near), pose_at(near+.4*(far-near)), pose_at(far)])
            try:
                if why := bend(*ends, .4, h):
                    raise ValueError(why)
                frame = renderer.sweep(ends[0], ends[2], t)
            except ValueError as e:
                # Every sample is posed on its own, which looks the same and takes much longer.
                slow = self.report.setdefault("posed_per_sample", {"frames": 0, "because": {}})
                slow["frames"] += 1
                why = re.sub(r" \(\d+ of .*", "", str(e))
                slow["because"][why] = slow["because"].get(why, 0)+1
            else:
                if preview:
                    self.report["framing"] = framing(shot, *pose_at(t), w/h)
                return frame
        if total==1 or not interval or preview:
            scene, camera = pose_at(t)
        else:
            scene, camera = pose_at(max(lo,t+interval*(.5/total-.5)))
        if preview:
            self.report["framing"] = framing(shot, scene, camera, w/h)
        if total == 1 or not interval:
            return renderer.still(scene, camera)
        # Evaluate animation at actual shutter times, even for previews.
        def exposure():
            for i in range(total):
                sample = t+interval*((i+.5)/total-.5)
                if i or preview:
                    yield pose_at(min(hi,max(lo,sample)))
                else:
                    yield scene,camera
        return renderer.submit(exposure(), t)


    def follow(self, t, lo, hi, interval):
        """A frame of a film that runs, with its motion blur, for one new pose. The poses stand halfway between the frames
        and each serves the frame before it and the one after. Where three in a row are not on a line, it takes three of
        its own, and blends between them or, where something hops or spins fast, shows each for a third of the time."""
        step, total, high = 1/self.plan["fps"], self.plan["subframes"], self.size[1]
        times = lambda *q: [min(hi, max(lo, t+k)) for k in q]

        def straight(poses, height):
            with suppress(ValueError):                           # something came, went or changed its shape
                poses = cast(poses)
                return None if bend(*poses, .5, height) else poses
        near = times(-1.5*step, -.5*step, .5*step)
        self.passed = {round(k, 6): self.passed.get(round(k, 6)) or self.pose_at(k) for k in near}
        near = [self.passed[round(k, 6)] for k in near]
        there = [[getattr(o, "known_as", None) for o in scene.objects] for scene, _ in near]
        if there[0] == there[1] == there[2] and straight(near, high/12):      # over twice the time a curve strays four times as far, so this is off by three pixels at most
            ends, within = cast(near[1:]), min(1, interval/step)              # without the oldest, which may hold what is gone by now
        else:
            near = [self.pose_at(k) for k in times(-interval/2, 0, interval/2)]
            line, within = straight(near, high/3), 1
            ends = line and line[::2]
        self.words = getattr(near[1][0], "titles", ())
        if ends:
            return self.renderer.sweep(*ends, t, within=within)
        return self.renderer.submit((near[3*i//total] for i in range(total)), t)


def glimpse(shot, **args):
    """One still for a sheet. Nothing of it stays on disk."""
    take = Path(render(shot, "preview", args, "0"*20)["file"])
    with Image.open(take) as im:
        out = im.convert("RGB")
    shutil.rmtree(take.parent, ignore_errors=True)
    return out


def render(shot, action, args, revision, *, renderer_type=Renderer, writer=stream, resolve_settings=resolve):
    start = perf_counter()
    size = args.get("size", {"render":"full", "preview":"hd", "board":"draft"}[action])
    w, h = dimensions(shot.data, size)
    fps, duration = args.get("fps", 60), shot.data["duration"]
    count = max(1, round(duration*fps))
    frames = {"board":6, "preview":1, "render":count}[action]
    options = dict(args)
    if getattr(shot,"places",None) and args.get("quality","film")=="film":
        options.setdefault("subframes",48)            # soft edges of a cut-out add up from many samples
    if args.get("subframes")==1 or args.get("quality")=="standard" and not any(args.get(k) for k in ("subframes","shutter","aperture","focus")):
        pass                                          # one sharp pass is what was asked for
    elif getattr(shot,"soft",False):
        options.setdefault("subframes",32 if options.get("quality","film") == "film" else 12)      # a soft edge is many sharp ones
    elif getattr(shot,"has_focus",False):
        options.setdefault("aperture",6)
    plan, settings = resolve_settings(options,action,size,w,h,frames,fps)
    if getattr(shot, "soft", False) and "aperture" not in args and plan.get("subframes", 1) > 1:
        plan["aperture"] = "scene"
    if getattr(shot, "has_focus", False) and plan.get("aperture") and "focus" not in args:
        plan["focus"] = "scene"
    if shot.data.get("cuts"):
        plan["cuts"] = shot.data["cuts"]
    reusable = getattr(shot,"static",False) and args.get("reuse",True)
    plan["reuse_geometry"] = reusable
    music = None
    custom = None
    if action=="render":
        audio_args = {k:v for k,v in args.items() if k in sound.OPTIONS or k in sound.LOCAL}
        if args.get("impacts"):
            from .dynamics import impact_cues
            hits = impact_cues(shot.drops,count/fps)
            plan["impact_cues"] = len(hits)
            audio_args["cues"] = [*audio_args.get("cues",[]),*hits]
        if args.get("footsteps"):
            from .locomotion import footstep_cues
            contacts = footstep_cues(shot,count/fps)
            plan["footsteps"] = sum(c["count"] for c in contacts)
            audio_args["cues"] = [*audio_args.get("cues",[]),*contacts]
        default = getattr(shot,"soundtrack",None)
        if default is not None and "soundtrack" not in audio_args:
            audio_args = {**sound.defaults(default),**audio_args}
        if audio_args:
            music = sound.plan(audio_args,count/fps)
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
    at = args.get("at", 0)
    if not 0 <= at <= duration:
        raise Problem("at", f"Choose seconds between 0 and {duration}")
    if args.get("dry_run"):
        return {"plan":plan, "action":action, "dry_run":True}
    if TAKES.is_symlink():
        raise ValueError("Use a local takes directory")
    directory = Path(tempfile.mkdtemp(prefix="shot-", dir=TAKES))
    if isinstance(shot, Script):
        (directory/"shot.py").write_bytes(shot.text)
    else:
        (directory/"scene.json").write_text(json.dumps(shot.written, indent=2)+"\n")
    report = dict(action=action, revision=revision, width=w, height=h, plan=plan, options=args)
    name = getattr(shot, "name", None)
    if name:
        report["name"] = name
    with (Live(keep=revision == "0"*20, doing=action, folder=str(directory), name=name, width=w, height=h, frames=frames, fps=fps) as live,
          Drawing(shot, plan, settings, (w, h), size, action=action, report=report, reusable=reusable,
                  renderer_type=renderer_type) as draw):
        renderer, draw = draw.renderer, live(draw)

        if action == "render":
            codec = plan["codec"]
            dest = directory/("frames" if codec == "png16" else "film.mov" if codec.startswith("prores") else "film.mp4")
            writer(dest, draw, count, fps, w, h, hdr=settings.get("hdr", False),
                   **({"hevc": True} if codec == "hevc" else {}))
            report["device"] = renderer.device
            report.update(frames=count, fps=fps, seconds=count/fps, codec=codec)
            if music or custom:
                scored = directory/("scored"+dest.suffix)
                # Keep a usable movie and receipt if an optional soundtrack fails.
                report.update(file=str(dest), elapsed=round(perf_counter()-start, 3))
                (directory/"receipt.json").write_text(json.dumps(report, indent=2)+"\n")
                live.say(doing="sound", left=None)
                try:
                    with redirect_stdout(sys.stderr):
                        if music:
                            sound.produce(music,scored,dest)
                        else:
                            soundtrack(custom, dest, scored, count/fps)
                except Exception as exc:
                    raise Problem("score", f"{exc}. Silent movie saved at {dest}") from exc
                report["audio"] = sound.AUDIO
                dest = scored
        elif action == "board":
            dest = directory/"board.jpg"
            times = np.linspace(0, max(0, duration - 1/fps), 6)
            sheet = Image.new("RGB", (w*3, h*2))
            for i, t in enumerate(times):
                sheet.paste(Image.fromarray(draw(float(t))()), (i%3*w, i//3*h))
            sheet.save(dest, quality=91)
            report.update(times=times.round(4).tolist())
        else:
            dest = directory/"preview.png"
            pixels = draw(at)()
            save_png(dest, pixels)
            report["at"] = at
            luma = pixels[::4, ::4] @ [.2126, .7152, .0722]
            report["luma_5_50_95"] = np.percentile(luma, [5,50,95]).round(1).tolist()
        report["device"] = renderer.device
    report.update(file=str(dest), take=directory.name, elapsed=round(perf_counter()-start, 3))
    receipt = directory/"receipt.json"
    receipt.write_text(json.dumps(report, indent=2)+"\n")
    result = {k: report[k] for k in ("revision","take","file","elapsed","frames","fps","audio","luma_5_50_95","times")
              if k in report}
    result["receipt"] = str(receipt)
    if "grasp_summary" in report:
        result["grasp_summary"] = report["grasp_summary"]
    if ("sound" in plan or "subframes" in plan or plan["quality"] != "standard" or settings.get("hdr")
            or plan["scale"] != "native" or plan["lighting"] != "raster"):
        result["plan"] = dict(plan,sound=sound.summary(music)) if music else plan
        if plan["lighting"] in ("gi", "reflections", "ray") and report["device"].get("ray_pass_frames") == 0:
            result["warning"] = "No triangle geometry. Sky and post shaders alone do not trace rays."
    if action == "preview":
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
