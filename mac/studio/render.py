"""Preview and stream the same camera samples through the selected renderer."""
from collections import deque
import ctypes as ct
from contextlib import redirect_stdout
import sys
import json
import os
from pathlib import Path
import tempfile
from time import perf_counter

import numpy as np
from PIL import Image
from ashen_core import Renderer, save_png
from .audio import soundtrack
from . import sound
from .direct import Script
from .scene import framing
from .schema import Problem
from .quality import resolve
from .sculpt import triangle_count
from .surfaces import Refinement

ROOT = Path(__file__).resolve().parents[2]
TAKES = ROOT / "takes"
SIZES = {"draft": (640, 360), "hd": (1280, 720), "full": (1920, 1080), "4k": (3840, 2160)}


def dimensions(data, size):
    w, h = SIZES[size]
    return {"portrait": (h, w), "square": (h, h), "wide": (w, h)}[data.get("aspect", "wide")]


def stream(path, draw, frames, fps, width, height, *, hdr):
    from encode import LIBRARY
    # The native loop consumes each contiguous RGB8 or P010 frame before calling again.
    callback = ct.CFUNCTYPE(ct.c_void_p, ct.c_int)
    pixels = error = None
    ahead = deque()
    started = 0

    @callback
    def get(index):
        nonlocal pixels, error, started
        try:
            # Let the GPU work on the next frames while this one is encoded.
            while started < min(frames, index+3):
                ahead.append(draw(started/fps))
                started += 1
            pixels = np.ascontiguousarray(ahead.popleft()())
            if hdr:
                if pixels.shape != (height*3//2,width) or pixels.dtype != np.uint16:
                    raise ValueError("Expected P010 at the requested dimensions")
            elif pixels.shape != (height, width, 3) or pixels.dtype != np.uint8:
                raise ValueError("Expected RGB8 at the requested dimensions")
            return pixels.ctypes.data
        except BaseException as exc:
            error = exc
            return None

    lib = ct.CDLL(str(LIBRARY))
    writer = lib.ashen_video_hdr if hdr else lib.ashen_video_stream
    writer.argtypes = [ct.c_char_p, ct.c_void_p, ct.c_int, ct.c_int, ct.c_int, ct.c_int,
                       ct.c_char_p, ct.c_size_t, callback]
    writer.restype = ct.c_int
    reason = ct.create_string_buffer(2048)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        staging = Path(tmp)/path.name
        status = writer(os.fsencode(staging), None, frames, fps, width, height, reason, len(reason), get)
        if error:
            raise error
        if status or not staging.stat().st_size:
            raise RuntimeError(reason.value.decode(errors="replace") or "Empty video")
        os.link(staging, path)


def straight(opening, middle, closing, u, height):
    """Whether motion between two poses is close enough to a line to blend.

    The pose at u must land within a pixel of the blend. Fast spins, sharp
    turns and changing geometry do not, and need a pose for every sample.
    """
    (a, ca), (m, cm), (b, cb) = opening, middle, closing
    off = lambda x, y, z: np.asarray(y, float)-(1-u)*np.asarray(x, float)-u*np.asarray(z, float)
    reach = lambda p: np.sqrt((np.asarray(p)**2).sum(axis=-1).max(initial=0))
    if not len(a.objects) == len(m.objects) == len(b.objects):
        return False
    eye, target = np.asarray(cm.eye, float), np.asarray(cm.target, float)
    pixels = height/(2*np.tan(np.radians(cm.fov)/2))
    drift = reach(off(ca.eye, cm.eye, cb.eye))+reach(off(ca.target, cm.target, cb.target))
    if drift*pixels > np.linalg.norm(target-eye) or abs(off(ca.fov, cm.fov, cb.fov))*height > cm.fov:
        return False
    for x, y, z in zip(a.objects, m.objects, b.objects):
        if hasattr(y, "records"):
            if not getattr(x, "count", 1) == y.count == getattr(z, "count", 1):
                return False
            move = off(x.records[:, :12], y.records[:, :12], z.records[:, :12]).reshape(-1, 3, 4)
            size, place = reach(y.mesh.positions), y.records[:, 3:12:4]
        else:
            if hasattr(x, "records") or hasattr(z, "records"):
                return False
            move = np.column_stack((off(x.transform, y.transform, z.transform),
                                    off(x.position, y.position, z.position)))[None]
            size, place = reach(y.mesh.positions) if np.abs(move[0, :, :3]).max() > 1e-9 else 0, np.asarray(y.position)[None]
        gap = np.linalg.norm(move[:, :, 3], axis=1)+size*np.linalg.norm(move[:, :, :3], axis=(1, 2))
        if x.mesh is not y.mesh or y.mesh is not z.mesh:
            p, q, r = (o.mesh.positions for o in (x, y, z))
            if not p.shape == q.shape == r.shape:
                return False
            gap = gap+reach(off(p, q, r))*np.abs(y.transform).max()
        away = np.maximum(np.linalg.norm(place-eye, axis=1)-size, cm.near)
        if (gap*pixels > away).any():
            return False
    return True


def render(shot, action, args, revision, *, renderer_type=Renderer, writer=stream, resolve_settings=resolve):
    start = perf_counter()
    size = args.get("size", "full" if action == "render" else "draft")
    w, h = dimensions(shot.data, size)
    fps, duration = args.get("fps", 60), shot.data["duration"]
    count = max(1, round(duration*fps))
    frames = {"board":6, "preview":1, "render":count}[action]
    options = dict(args)
    if getattr(shot,"has_focus",False):
        options.setdefault("aperture",6)
    plan, settings = resolve_settings(options,action,size,w,h,frames,fps)
    if getattr(shot,"has_focus",False) and options["aperture"] and "focus" not in args and "subframes" in plan:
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
                if not args.get("dry_run"):
                    sound.tool("ffmpeg")
        else:
            custom = getattr(shot,"score",None)
            if custom:
                plan["sound"] = "Python score(t)"
    at = args.get("at", 0)
    if not 0 <= at <= duration:
        raise Problem("at", f"Choose seconds between 0 and {duration}")
    if args.get("dry_run"):
        return {"plan":plan, "action":action, "dry_run":True}
    if TAKES.is_symlink():
        raise ValueError("Use a local takes directory")
    directory = Path(tempfile.mkdtemp(prefix="shot-", dir=TAKES))
    source = shot.source if isinstance(shot, Script) else None
    if isinstance(shot, Script):
        (directory/"shot.py").write_bytes(shot.text)
    else:
        (directory/"scene.json").write_text(json.dumps(shot.data, indent=2)+"\n")
    report = dict(action=action, revision=revision, width=w, height=h, plan=plan, options=args)
    refine = Refinement(shot.data, plan["internal"][1]) if plan["geometry"] == "auto" else None

    frozen = None
    def pose_at(time):
        nonlocal frozen
        if frozen is not None:
            return shot.frame(time,frozen)
        scene, camera = shot.frame(time)
        if action=="render":
            for name,obj in zip(shot.meshes,scene.objects):
                if getattr(obj,"grasps",None):
                    from .grasp import summarize
                    summarize(report,name,obj.grasps,time)
        info = refine.apply(scene, shot.meshes) if refine else None
        if reusable:
            scene._static_token = object()
            frozen = scene
        if "triangles" not in report:
            report.update(triangles=sum(triangle_count(o.mesh)*getattr(o,"count",1) for o in scene.objects),
                          objects=sum(getattr(o,"count",1) for o in scene.objects))
            if info:
                report["geometry"] = info
        return scene, camera

    with renderer_type(w, h, 768 if size == "draft" else 2048, source=source, **settings) as renderer:
        report["shader"] = renderer.shader_sha256

        def draw(t):
            total = plan.get("subframes",1)
            interval = plan.get("shutter_seconds",0)
            lo,hi = 0.,duration
            if shot.data.get("cuts"):
                _,lo,hi = shot.interval(t)
            # Many samples of smooth motion: two poses go up, the GPU makes the rest.
            # Motion a line cannot follow takes a pose per sample, as does a changing cast.
            if total>8 and interval and plan["lighting"]=="raster" and hasattr(renderer,"sweep"):
                near, far = max(lo,t-interval/2), min(hi,t+interval/2)
                ends = [pose_at(near), pose_at(near+.4*(far-near)), pose_at(far)]
                try:
                    if not straight(*ends, .4, h):
                        raise ValueError("Motion needs a pose per sample")
                    frame = renderer.sweep(ends[0], ends[2], t)
                except ValueError:
                    pass
                else:
                    if action == "preview":
                        report["framing"] = framing(shot, *pose_at(t), w/h)
                    return frame
            if total==1 or not interval or action=="preview":
                scene, camera = pose_at(t)
            else:
                scene, camera = pose_at(max(lo,t+interval*(.5/total-.5)))
            if action == "preview":
                report["framing"] = framing(shot, scene, camera, w/h)
            if total == 1 or not interval:
                return renderer.still(scene, camera)
            # Evaluate animation at actual shutter times, even for previews.
            def exposure():
                for i in range(total):
                    sample = t+interval*((i+.5)/total-.5)
                    if i or action=="preview":
                        yield pose_at(min(hi,max(lo,sample)))
                    else:
                        yield scene,camera
            return renderer.submit(exposure(), t)

        if action == "render":
            codec = plan["codec"]
            dest = directory/("film.mov" if codec == "prores" else "film.mp4")
            writer(dest, draw, count, fps, w, h, hdr=settings.get("hdr", False))
            report["device"] = renderer.device
            report.update(frames=count, fps=fps, seconds=count/fps, codec=codec)
            if music or custom:
                scored = directory/("scored"+dest.suffix)
                # Keep a usable movie and receipt if an optional soundtrack fails.
                report.update(file=str(dest), elapsed=round(perf_counter()-start, 3))
                (directory/"receipt.json").write_text(json.dumps(report, indent=2)+"\n")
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
        if plan["lighting"] in ("gi", "reflections") and report["device"]["ray_pass_frames"] == 0:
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
