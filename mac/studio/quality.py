"""One set of image options for trusted shots, the JSON CLI and MCP."""
from math import ceil

from ashen_core import renderer
from frame_rates import STUDIO_FPS
from .schema import Problem, check_paths, choice, number

PRESETS = {
    "standard": dict(lighting="raster", scale="native", codec="h264"),
    "film": dict(lighting="raster", scale="native", codec="h264", subframes=4,
                 shutter=180, bloom=.085, detail=.16),
    "quick": dict(lighting="gi", gi_samples=2, scale="performance", samples=2, codec="h264"),
    "cinema": dict(lighting="gi", gi_samples=8, scale="native", codec="hdr",
                   subframes=4, shutter=0, bloom=.075, detail=.12),
    "master": dict(lighting="gi", gi_samples=24, scale="native", codec="hdr",
                   subframes=8, shutter=0, bloom=.075, detail=.12),
    "photo": dict(lighting="paths", paths=128, scale="native", codec="h264", subframes=64,
                  shutter=180, bloom=.06, detail=.08),
}
CODECS = {"h264": "H.264 SDR MP4", "hevc": "HEVC SDR MP4, about 60% of the H.264 size", "prores": "ProRes 422 SDR MOV",
          "prores4444": "ProRes 4444 SDR MOV", "hdr": "HEVC Main 10 PQ BT.2020 MP4"}
SDR_BITS = {"prores": 10, "prores4444": 12}
OPTIONS = {
    "quality": {**choice(*PRESETS), "description": "Film for shutter motion. Quick for MetalFX ray drafts. Cinema for native GI, 4 subframes and HDR. Master for 8 subframes and 24 diffuse rays. Photo carries all light along real paths, for close shots that should look like a photograph."},
    "geometry": {**choice("auto","original"), "description": "Auto refines Studio sphere, ring, box and cylinder meshes with smooth curves and rounded edges. Original preserves the source facets."},
    "subframes": {**number(1,128,"integer"), "description":"Set for independent shutter samples. Leave out with daylight for Metal Film to gather neighbouring frames."},
    "shutter": {"anyOf":[number(0,360),{"type":"string","pattern":r"^1/[1-9]\d{0,5}$"}], "description":"Shutter angle in degrees, or its speed in seconds such as 1/1200. Zero freezes motion."},
    "aperture": {**number(0,150), "description":"Lens opening diameter in mm. Zero keeps all depths sharp."},
    "focus": {**number(.001,10000), "description":"Focus distance in metres. Defaults to the camera target."},
    "bloom": {**number(0,1), "description":"Highlight diffusion strength. Zero disables glow."},
    "detail": {**number(0,1), "description":"Edge-limited local contrast."},
    "lighting": {**choice("raster", "reflections", "gi", "paths"), "description": "gi includes reflections. paths follows all light from the eye back to where it comes from, see quality=photo. Overrides quality."},
    "scale": {**choice("native", "quality", "performance"), "description": "Native or MetalFX spatial from 75% or 50% per axis."},
    "gi_samples": number(1, 64, "integer"),
    "paths": {**number(2, 16384, "integer"), "description": "Total paths per pixel with lighting=paths (the default for quality=photo), 128 unless set. Use samples=1 and 2 to 128 subframes with at least one path each. The first subframes take any remainder."},
    "exposure": {**number(-6, 6), "description": "Exposure in stops."},
    "samples": {"type": "integer", "enum": [1, 2, 4]},
    "dry_run": {"type": "boolean", "description": "Return resolved settings without creating a take. preview and board also build their moments and count what stands there, or say what is wrong."},
}


def feature_report():
    caps = dict(renderer.capabilities(), hevc_hardware_1080p=renderer.hevc())
    caps.update(presets=PRESETS, codecs=CODECS, frame_rates=list(STUDIO_FPS))
    if not caps["device"]:
        return dict(caps, note="No Metal device is available to this process. Check a scene with agent validate. Preview, board, render and their dry runs need a Metal device.")
    suggested = {"quality": "cinema"}
    if not caps["ray_tracing"]:
        suggested["lighting"] = "raster"
    if not caps["hevc_hardware_1080p"]:
        suggested["codec"] = "h264"
    return {**caps, "suggested_render": suggested,
            "suggested_4k": {"quality":"film","size":"4k","fps":60,"codec":"h264"},
            "note": "HEVC hardware probe uses 1080p. The writer checks the requested profile and dimensions at export."}


def resolve(args, action, size, w, h, frames, fps):
    plan, settings = _plan(args, action, size, w, h, frames, fps)
    caps = renderer.capabilities()
    if not caps["device"]:
        raise Problem("device", "Run on a Mac with a Metal device that supports ray tracing" if plan["lighting"] != "raster" else "Run on a Mac with a Metal device")
    if plan["lighting"] != "raster" and not caps["ray_tracing"]:
        raise Problem("lighting", "Without Metal ray tracing use quality=film and omit lighting, paths, gi_samples, scale and codec")
    if plan["scale"] != "native" and not caps["metalfx_spatial"]:
        raise Problem("scale", "Use scale=native on this Mac without MetalFX")
    if plan.get("codec") in ("hevc","hdr") and not renderer.hevc():
        raise Problem("codec", "Use codec=h264 on this Mac without hardware HEVC")
    return plan, settings


def angle(shutter, fps):
    """A shutter in degrees. A camera's 1/1200 is part of a second, whatever the frame rate."""
    if not isinstance(shutter, str): return shutter
    speed = int(shutter[2:])
    if speed < fps: raise Problem("shutter", f"At {fps:g} fps a frame lasts 1/{fps:g} second, so choose 1/{ceil(fps)} or shorter")
    return 360*fps/speed


def _plan(args, action, size, w, h, frames, fps):
    quality = args.get("quality", "film")
    preset = PRESETS[quality]
    film = "subframes" in preset or any(k in args for k in ("subframes","shutter","aperture","focus","bloom","detail"))
    aperture = args.get("aperture")         # without one the scene opens its lens, and zero keeps it a pinhole
    if "focus" in args and not aperture:
        raise Problem("focus","Choose a positive aperture in mm to use a focus distance")
    lighting = args.get("lighting", preset["lighting"])
    scale = args.get("scale", preset["scale"])
    codec = args.get("codec", preset["codec"]) if action == "render" else None
    if "gi_samples" in args and lighting != "gi":
        raise Problem("gi_samples", "Omit gi_samples unless lighting=gi")
    follows = lighting == "paths"
    check_paths(args, OPTIONS)
    if follows:
        film = True
        paths = args.get("paths", PRESETS["photo"]["paths"])
        if type(paths) != int or not 2 <= paths <= 16384:
            raise Problem("paths", "Choose a whole number of paths from 2 to 16384")
        subframes = args.get("subframes", min(paths, PRESETS["photo"]["subframes"]))
        if type(subframes) != int or not 2 <= subframes <= min(paths, 128):
            raise Problem("subframes", "Omit subframes and samples to spread the paths over at least two subframes")
        if args.get("samples", 1) != 1:
            raise Problem("samples", "Omit samples when lighting=paths")
        samples = 1
    else:
        subframes = args.get("subframes", 8 if aperture else preset.get("subframes",4 if args.get("shutter") else 1))
        if subframes==1 and (aperture or args.get("shutter")):
            raise Problem("subframes","Choose at least 2 subframes for shutter motion or lens blur")
        samples = args.get("samples", preset.get("samples", 1 if size == "draft" or subframes > 8 else 4))
    shutter = angle(args.get("shutter",preset.get("shutter",0)), fps) if subframes>1 else 0
    factor = {"native":1, "quality":.75, "performance":.5}[scale]
    settings = dict(lighting=lighting, scale=scale, exposure=args.get("exposure", 0),
                    gi_samples=args.get("gi_samples", preset.get("gi_samples", 8)) if lighting == "gi" else 0,
                    samples=samples)
    if follows: settings["paths"] = paths
    if film:
        settings.update(subframes=subframes, aperture=aperture, focus=args.get("focus"),
                        bloom=args.get("bloom",preset.get("bloom",.06)),
                        detail=args.get("detail",preset.get("detail",.1)))
    plan = dict(quality=quality, geometry=args.get("geometry","auto"), **settings,
                output=[w,h], internal=[round(w*factor),round(h*factor)],
                frames=frames, format=CODECS[codec] if codec else "SDR preview")
    if "exposure" in args:
        plan["manual_exposure"] = True                 # an eye that was set does not adapt
    if codec:
        plan.update(fps=fps, codec=codec)
    if film:
        plan.update(shutter=shutter, shutter_seconds=shutter/(360*fps), scene_samples=frames*subframes,
                    sampling_fps=fps, aperture=aperture or 0, focus=settings["focus"] or "target")
    if not settings["gi_samples"]:
        del settings["gi_samples"]
    if codec in SDR_BITS:
        plan["sdr_bits"] = settings["sdr_bits"] = SDR_BITS[codec]
    return plan, dict(**settings, hdr=codec == "hdr")


def estimate(shot, looks):
    """One reference rate, with the things most likely to change it."""
    from .render import edges
    frames = max(1, round(60*shot.data["duration"]))
    samples = edges(shot, {})[0].get("subframes", PRESETS["film"]["subframes"])
    peak = max((s["cost"] for s in looks), key=lambda q: q["triangles"])
    work = {k: max(s["cost"][k] for s in looks) for k in peak if k not in ("at","objects","heaviest")}
    work["actors"] = len(set().union(*(s["actors"] for s in looks)))
    if peak["heaviest"]: work["heaviest"] = peak["heaviest"][0]["name"]
    assumptions = ["1080p60 Film on M5 Max, 100 ms/frame at 4 samples, linear scaling without reuse or setup"]
    if work["actors"]:
        from .cast.drape import KEYS, LONG
        work["clothing_stretches"] = work["actors"]*ceil(shot.data["duration"]*KEYS/LONG)
        assumptions.append("one outfit per actor throughout")
    if hasattr(shot, "build"):
        if shot.hooks: work["shaders"] = shot.hooks
        work["recorded_stretches"] += sum(shot.records)
    if work["towns"]: assumptions.append("simplified streets")
    if work["crowd"]: assumptions.append("crowd bounds")
    if work["recorded_stretches"]: assumptions.append("unsettled cloth")
    return dict(seconds=round(frames*.1*samples/4, 1), frames=frames, subframes=samples,
                assumes=", ".join(assumptions)+". Actual device and scene vary.",
                peak={k:v for k,v in work.items() if v})
