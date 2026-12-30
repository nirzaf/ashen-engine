"""Settings shared by Linux Studio, the CLI, trusted shots, JSON and MCP."""
import importlib.util
import math
from pathlib import Path

from ashen_core.renderer import SCALES, capabilities, render_size
from encode import CODECS, available_codecs, encoding_plan
from frame_rates import STUDIO_FPS
from .schema import Problem, check_paths, choice, number

_spec = importlib.util.spec_from_file_location("studio.metal_quality", Path(__file__).resolve().parents[3] / "mac/studio/quality.py")
_metal = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_metal)
estimate = _metal.estimate
# Linux composites every SDR codec in RGB16 before encoding.
SDR_BITS = {codec: 16 for codec in CODECS if codec != "hdr"}


class Options(dict):
    def __missing__(self, key):
        # Shared help reads the Mac flags too. Only list the settings OpenGL accepts.
        return _metal.OPTIONS[key]


RGB16 = True
FILM = dict(subframes=4, shutter=180, bloom=.085, detail=.16)
PRESETS = {
    "draft": dict(lighting="raster", samples=1, shadow_size=512),
    "standard": dict(lighting="raster"),
    "film": dict(lighting="raster", **FILM),
    "quick": dict(lighting="gi", gi_samples=2, scale="performance", samples=1),
    "high": dict(lighting="gi", gi_samples=4, **FILM),
    "cinema": dict(lighting="ray", gi_samples=8, bounces=1, ray_depth=2, subframes=4, shutter=0, bloom=.075, detail=.12),
    "master": dict(lighting="ray", gi_samples=24, bounces=2, ray_depth=3, subframes=8, shutter=0, bloom=.075, detail=.12),
}
OPTIONS = Options((key, value) for key, value in _metal.OPTIONS.items() if key not in ("scale", "paths"))
OPTIONS.update({
    "scale": {**choice(*SCALES), "description": "Native size or GPU spatial upscaling from 75 percent (quality) or 50 percent (performance)"},
    "quality": {**choice(*PRESETS), "description":
                "Draft reduces shadow resolution. Standard preserves raster shading. Film (default) adds linear "
                "shutter sampling. Quick uses half-size screen GI. High uses native screen GI. Cinema and Master trace world-space rays."},
    "lighting": {**choice("raster", "reflections", "gi", "ray"), "description":
                 "Raster, screen reflections, screen GI or triangle BVH rays with indirect lighting."},
    "subframes": {**number(1,128,"integer"), "description":"Scene samples per frame, combined in linear light. From 12 up each needs one sample a pixel and they smooth the edges together."},
    "samples": {**OPTIONS["samples"], "description": "Raster samples per pixel. The GPU can round up. Deferred lighting uses one sample "
                "per pixel and smooths edges across subframes."},
    "gi_samples": {**number(1,64,"integer"), "description": "Bounce rays per pixel and subframe"},
    "focus": {**number(.001,10000), "description":"Override scene focus in metres. Falls back to camera target."},
    "bounces": {**number(1,4,"integer"), "description":"Diffuse segments for world-space rays"},
    "ray_depth": {**number(1,6,"integer"), "description":"Specular segments for world-space rays"},
    "shadow_size": {**number(64,8192,"integer"), "description":"Pixels per side of each sun shadow cascade"},
    "memory_mb": {**number(1,1048576,"integer"), "description":"Budget for base targets, vertex buffers and BVH in MiB"},
    "tone_map": choice("classic", "aces"),
    "denoise": {**number(0,1), "description":"Additional filtering of deferred lighting along the local surface"},
})
EXPORT = {"encoder": choice("software","nvenc"), "crf": number(1,51,"integer"),
          "bitrate": number(100000,1000000000,"integer")}
OPTIONS["lifelike"] = {"type": "boolean", "description":
                       "Sculpted people in a closer light: sunlight wanders through skin and glows through thin places, hair darkens "
                       "inside, and the light from all around takes the colors of the sky. Off unless asked for."}


def feature_report():
    from .cloth import linux_status
    codecs = available_codecs()
    return {**capabilities(), "codecs": codecs, "hdr_10bit": "hdr" in codecs,
            "scales": list(SCALES), "cloth": linux_status(), "sculpting": linux_status("sculpting"), "bring": True, "sculpt": True,
            "smoke": True, "smoke_blending": "alpha", "living_shaders": True,
            "contact_shadows": True, "max_lamps": 64, "gi_bounces": 2,
            "optics": ["transmission", "brush", "thickness"], "nvenc": available_codecs("nvenc"),
            "presets": list(PRESETS), "preset_settings": PRESETS, "frame_rates": list(STUDIO_FPS),
            "suggested_render": {"quality": "high", "codec": "h264"},
            "suggested_4k": {"quality":"film","size":"4k","fps":60,"codec":"h264"},
            "lighting": OPTIONS["lighting"]["enum"], "lighting_method": "raster, screen space or GLSL BVH",
            "ray_tracing": "GLSL triangle traversal", "deferred_msaa": 1, "tone_maps": ["classic","aces"],
            "precision": "FP16 scene and FP32 accumulation for Film, RGB16 SDR or floating-point HDR movies"}


def resolve(args, action, size, w, h, frames, fps):
    check_paths(args, OPTIONS)
    quality = args.get("quality", "film")
    preset = PRESETS[quality]
    caps = capabilities()
    lighting = args.get("lighting", preset["lighting"])
    ray = lighting == "ray"
    if "gi_samples" in args and lighting not in ("gi", "ray"):
        raise Problem("gi_samples", "Choose lighting=gi or ray, or omit gi_samples")
    for key in ("bounces", "ray_depth"):
        if key in args and not ray:
            raise Problem(key, "Choose lighting=ray to trace secondary rays")
    if "denoise" in args and lighting == "raster":
        raise Problem("denoise", "Choose reflections, GI or Ray to filter indirect lighting")
    fallback = []
    codec = None
    if action == "render":
        codec = args.get("codec", "h264")
        if "codec" not in args and "tone_map" not in args and quality in ("cinema", "master"):
            supported = available_codecs(args.get("encoder","software"))
            order = ("hdr","h264") if "crf" in args or "bitrate" in args else ("hdr","prores_hq","h264")
            codec = next((key for key in order if key in supported), "h264")
            if codec != "hdr":
                fallback.append(f"HDR encoder unavailable. Using {codec} SDR")
    if codec == "hdr" and "tone_map" in args:
        raise Problem("tone_map", "SDR tone maps do not apply to linear HDR. Select an SDR codec or omit tone_map")
    film = "subframes" in preset or codec == "hdr" or any(
        k in args for k in ("subframes", "shutter", "aperture", "focus", "bloom", "detail", "tone_map"))
    aperture = args.get("aperture")  # None lets the scene open its lens. Zero forces a pinhole.
    if "focus" in args and not aperture:
        raise Problem("focus", "Choose a positive aperture in mm to use a focus distance")
    subframes = args.get("subframes", 8 if aperture else preset.get("subframes", 4 if args.get("shutter") else 1))
    shutter = _metal.angle(args.get("shutter", preset.get("shutter", 0)), fps) if subframes > 1 else 0
    if subframes == 1 and (aperture or args.get("shutter")):
        raise Problem("subframes", "Choose at least 2 subframes for shutter motion or lens blur")
    default = 1 if lighting != "raster" or size == "draft" or subframes >= 12 else preset.get("samples", 4)
    samples = args.get("samples", default)
    if lighting != "raster":
        samples = 1  # The screen passes read one depth and normal per pixel.
    if samples not in caps["samples"]:
        if "samples" in args:
            raise Problem("samples", "Unsupported MSAA sample count on this device")
        samples = max(caps["samples"])
        fallback.append(f"MSAA limited by device to {samples}")
    shadow = args.get("shadow_size", preset.get("shadow_size", 1024 if size == "draft" else 3072 if max(w,h)>2600 else 2048))
    settings = dict(lighting=lighting, exposure=args.get("exposure", 0), samples=samples)
    if lighting in ("gi", "ray"):
        settings["gi_samples"] = args.get("gi_samples", preset.get("gi_samples", 8 if ray else 4))
    if ray:
        settings.update(ray_depth=args.get("ray_depth",preset.get("ray_depth",2)),
                        bounces=args.get("bounces",preset.get("bounces",1)))
    if args.get("lifelike"):
        settings["lifelike"] = True
    if film:
        settings.update(subframes=subframes, aperture=aperture, focus=args.get("focus"),
                        bloom=args.get("bloom", preset.get("bloom", .06)), detail=args.get("detail", preset.get("detail", .1)))
    for key in ("tone_map","memory_mb","denoise"):
        if key in args:
            settings[key] = args[key]
    scale = args.get("scale", preset.get("scale", "native"))
    if scale != "native":
        settings["scale"] = scale
    plan = dict(quality=quality, requested_quality=args.get("quality","auto"), effective_quality=quality,
                backend="OpenGL", device=caps["device"], geometry=args.get("geometry", "auto"), **settings,
                output=[w,h], internal=list(render_size(w, h, scale)), frames=frames, format="SDR preview",
                shadow_size=shadow, requested_samples=args.get("samples","auto"), effective_msaa=samples,
                fallback_reasons=fallback, lighting_method="GLSL BVH" if ray else "raster" if lighting=="raster" else "screen space")
    plan["scale"] = scale
    plan.setdefault("gi_samples",0)
    if lighting == "gi":
        plan["bounces"] = 2 if plan["gi_samples"] >= 8 else 1
    plan.update(subframes=subframes, scene_samples=frames*subframes, shutter=shutter,
                shutter_seconds=shutter/(360*fps), sampling_fps=fps, aperture=aperture or 0, focus=settings.get("focus") or "target")
    if codec:
        try:
            # A shot in a film samples at the film's rate over its speed, which is a float such as 60.0 or 85.7. The film
            # encodes the movie at its own whole-number rate, so the codec check here takes the nearest one.
            rate = round(fps) if isinstance(fps, float) and math.isfinite(fps) and fps >= 1 else fps
            encoding = encoding_plan(codec, w, h, rate, **{k: args[k] for k in EXPORT if k in args})
        except ValueError as exc:
            raise Problem("codec",str(exc)) from exc
        settings.update(bit_depth=16, hdr=codec=="hdr")
        plan.update(fps=fps, codec=codec, format=CODECS[codec], encoding=encoding)
        if codec == "hdr":
            plan["tone_map"] = "PQ"
    plan.update(color_space=plan["encoding"]["color_space"] if codec else "SDR display RGB",
                precision="FP16 scene, FP32 accumulation" if film or lighting!="raster" or scale!="native" or settings["exposure"] else
                          "FP16 display RGB" if codec else "RGB8",
                output_precision="linear FP16" if codec=="hdr" else "RGB16" if codec else "RGB8")
    if "exposure" in args:
        plan["manual_exposure"] = True
    return plan, settings
