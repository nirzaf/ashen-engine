"""Preview and stream the same camera samples through the headless OpenGL backend.

Linux adaptation of mac/studio/render.py. Movies are written by FFmpeg.
"""
from contextlib import redirect_stdout
import sys
from hashlib import sha256
import json
import os
from pathlib import Path
import tempfile
from time import perf_counter

import numpy as np
from PIL import Image
from ashen_core import Renderer, save_png
from encode import write
from .audio import soundtrack
from .direct import CORE, Script
from .scene import framing
from .schema import Problem
from .quality import resolve
from .surfaces import Refinement

ROOT = Path(__file__).resolve().parents[3]
TAKES = ROOT / "takes"
SIZES = {"draft": (640, 360), "hd": (1280, 720), "full": (1920, 1080), "4k": (3840, 2160)}


def dimensions(data, size):
    w, h = SIZES[size]
    return {"portrait": (h, w), "square": (h, h), "wide": (w, h)}[data.get("aspect", "wide")]


def stream(path, draw, frames, fps, width, height, *, hdr=False, codec="h264"):
    # FFmpeg consumes each contiguous RGB frame as it is drawn.
    if hdr:
        raise Problem("codec", "HDR export needs the Metal HEVC writer. Use codec=h264 or prores on Linux")
    write(path, (draw(index / fps) for index in range(frames)), fps, width, height, codec)


def render(shot, action, args, revision):
    start = perf_counter()
    size = args.get("size", "full" if action == "render" else "draft")
    w, h = dimensions(shot.data, size)
    fps, duration = args.get("fps", 60), shot.data["duration"]
    count = max(1, round(duration*fps))
    frames = {"board":6, "preview":1, "render":count}[action]
    plan, settings = resolve(args,action,size,w,h,frames,fps)
    at = args.get("at", 0)
    if not 0 <= at <= duration:
        raise Problem("at", f"Choose seconds between 0 and {duration}")
    if args.get("dry_run"):
        return {"plan":plan, "action":action, "dry_run":True}
    if TAKES.is_symlink():
        raise ValueError("Use a local takes directory")
    directory = Path(tempfile.mkdtemp(prefix="shot-", dir=TAKES))
    source = shot.source if isinstance(shot, Script) else CORE.read_bytes()
    if isinstance(shot, Script):
        (directory/"shot.py").write_bytes(shot.text)
    else:
        (directory/"scene.json").write_text(json.dumps(shot.data, indent=2)+"\n")
    report = dict(action=action, revision=revision, width=w, height=h, plan=plan,
                  shader=sha256(source).hexdigest(), options=args)
    refine = Refinement(shot.data, plan["internal"][1]) if plan["geometry"] == "auto" else None

    def pose_at(time):
        scene, camera = shot.frame(time)
        info = refine.apply(scene, shot.meshes) if refine else None
        if "triangles" not in report:
            report.update(triangles=sum(len(o.mesh.positions)//3 for o in scene.objects),
                          objects=len(scene.objects))
            if info:
                report["geometry"] = info
        return scene, camera

    with Renderer(w, h, 768 if size == "draft" else 2048, source=source, **settings) as renderer:

        def draw(t):
            total = plan.get("subframes",1)
            interval = plan.get("shutter_seconds",0)
            if total==1 or not interval or action=="preview":
                scene, camera = pose_at(t)
            else:
                scene, camera = pose_at(max(0.,t+interval*(.5/total-.5)))
            if action == "preview":
                report["framing"] = framing(shot, scene, camera, w/h)
            if total == 1 or not interval:
                return renderer.render(scene, camera)
            # Evaluate animation at actual shutter times, even for previews.
            def exposure():
                for i in range(total):
                    sample = t+interval*((i+.5)/total-.5)
                    if i or action=="preview":
                        yield pose_at(min(duration,max(0.,sample)))
                    else:
                        yield scene,camera
            return renderer.expose(exposure(), t)

        if action == "render":
            codec = plan["codec"]
            dest = directory/("film.mov" if codec == "prores" else "film.mp4")
            stream(dest, draw, count, fps, w, h, hdr=settings["hdr"], codec=codec)
            report["device"] = renderer.device
            report.update(frames=count, fps=fps, seconds=count/fps, codec=codec)
            if getattr(shot, "score", None):
                scored = directory/("scored"+dest.suffix)
                # Keep a usable movie and receipt if an optional soundtrack fails.
                report.update(file=str(dest), elapsed=round(perf_counter()-start, 3))
                (directory/"receipt.json").write_text(json.dumps(report, indent=2)+"\n")
                try:
                    with redirect_stdout(sys.stderr):
                        soundtrack(shot.score, dest, scored, count/fps)
                except Exception as exc:
                    raise Problem("score", f"{exc}. Silent movie saved at {dest}") from exc
                report["audio"] = "AAC stereo 48 kHz"
                dest = scored
        elif action == "board":
            dest = directory/"board.jpg"
            times = np.linspace(0, max(0, duration - 1/fps), 6)
            sheet = Image.new("RGB", (w*3, h*2))
            for i, t in enumerate(times):
                sheet.paste(Image.fromarray(draw(float(t))), (i%3*w, i//3*h))
            sheet.save(dest, quality=91)
            report.update(times=times.round(4).tolist())
        else:
            dest = directory/"preview.png"
            pixels = draw(at)
            save_png(dest, pixels)
            report["at"] = at
            luma = pixels[::4, ::4] @ [.2126, .7152, .0722]
            report["luma_5_50_95"] = np.percentile(luma, [5,50,95]).round(1).tolist()
        report["device"] = renderer.device
    report.update(file=str(dest), elapsed=round(perf_counter()-start, 3))
    receipt = directory/"receipt.json"
    receipt.write_text(json.dumps(report, indent=2)+"\n")
    result = {k: report[k] for k in ("revision","file","elapsed","frames","fps","luma_5_50_95","times")
              if k in report}
    result["receipt"] = str(receipt)
    if ("subframes" in plan or plan["quality"] != "standard" or settings["hdr"]
            or plan["scale"] != "native" or plan["lighting"] != "raster"):
        result["plan"] = plan
        if plan["lighting"] != "raster" and report["device"]["ray_pass_frames"] == 0:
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
