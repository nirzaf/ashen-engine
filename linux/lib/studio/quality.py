"""Image options on Linux: the Mac's words (mac/studio/quality.py) with the presets OpenGL can draw.

Standard is one pass in the shot's own light. Film adds the Metal film finish: subframes for shutter
motion and antialiasing, lens blur, bloom, local detail and exposure, all in linear light. High is film
plus screen-space lighting: ambient occlusion, reflections of what is on screen and one diffuse bounce.
On a Mac, lighting="reflections" and "gi" trace rays. Here the same names choose the screen-space passes.
"""
import importlib.util
from pathlib import Path

from ashen_core.renderer import capabilities
from frame_rates import STUDIO_FPS
from .schema import Problem, choice, number

_spec = importlib.util.spec_from_file_location("studio.metal_quality", Path(__file__).resolve().parents[3] / "mac/studio/quality.py")
_metal = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_metal)

FILM = dict(subframes=4, shutter=180, bloom=.085, detail=.16)
PRESETS = {"standard": dict(lighting="raster"), "film": dict(lighting="raster", **FILM), "high": dict(lighting="gi", gi_samples=4, **FILM)}
CODECS = {key: _metal.CODECS[key] for key in ("h264", "hevc", "prores")}
OPTIONS = {key: value for key, value in _metal.OPTIONS.items() if key != "scale"}
OPTIONS["quality"] = {**choice(*PRESETS), "description":
                      "Film, the default, has shutter motion, antialiasing, bloom and detail in linear light. Standard is one "
                      "raster pass. High adds screen-space ambient occlusion, reflections and one diffuse bounce to film."}
OPTIONS["subframes"] = {**number(1, 128, "integer"), "description":
                        "Scene samples per frame, combined in linear light. From 12 up each needs one sample a pixel and they smooth the edges together."}
OPTIONS["lighting"] = {**choice("raster", "reflections", "gi"), "description":
                       "On Linux, reflections and gi are screen-space passes: occlusion and on-screen reflections, and for gi one "
                       "diffuse bounce. Overrides quality."}
OPTIONS["gi_samples"] = {**number(1, 64, "integer"), "description": "Bounce rays per pixel and subframe"}


def feature_report():
    return {**capabilities(), "codecs": CODECS, "presets": list(PRESETS), "frame_rates": list(STUDIO_FPS),
            "suggested_render": {"quality": "high", "codec": "h264"},
            "lighting": ["raster", "reflections", "gi"], "lighting_method": "screen space"}


def resolve(args, action, size, w, h, frames, fps):
    quality = args.get("quality", "film")
    preset = PRESETS[quality]
    film = "subframes" in preset or any(k in args for k in ("subframes", "shutter", "aperture", "focus", "bloom", "detail"))
    aperture = args.get("aperture", 0)
    if "focus" in args and not aperture:
        raise Problem("focus", "Choose a positive aperture in mm to use a focus distance")
    subframes = args.get("subframes", 8 if aperture else preset.get("subframes", 4 if args.get("shutter") else 1))
    shutter = args.get("shutter", preset.get("shutter", 0)) if subframes > 1 else 0
    if subframes == 1 and (aperture or args.get("shutter")):
        raise Problem("subframes", "Choose at least 2 subframes for shutter motion or lens blur")
    lighting = args.get("lighting", preset["lighting"])
    if "gi_samples" in args and lighting != "gi":
        raise Problem("gi_samples", "Choose lighting=gi or omit gi_samples")
    settings = dict(lighting=lighting, exposure=args.get("exposure", 0),
                    samples=args.get("samples", 1 if size == "draft" or subframes >= 12 else 4))   # a long exposure smooths its own edges
    if lighting == "gi":
        settings["gi_samples"] = args.get("gi_samples", preset.get("gi_samples", 4))
    if film:
        settings.update(subframes=subframes, aperture=aperture, focus=args.get("focus"),
                        bloom=args.get("bloom", preset.get("bloom", .06)), detail=args.get("detail", preset.get("detail", .1)))
    plan = dict(quality=quality, geometry=args.get("geometry", "auto"), **settings,
                scale="native", output=[w, h], internal=[w, h], frames=frames, format="SDR preview")
    if lighting != "raster":
        plan["lighting_method"] = "screen space"
    if action == "render":
        codec = args.get("codec", "h264")
        plan.update(fps=fps, codec=codec, format=CODECS[codec])
    if film:
        plan.update(shutter=shutter, shutter_seconds=shutter / (360 * fps), scene_samples=frames * subframes,
                    sampling_fps=fps, focus=settings["focus"] or "target")
    return plan, settings
