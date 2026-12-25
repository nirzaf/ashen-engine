"""One set of image options for trusted shots, the JSON CLI and MCP."""
from ashen_core.renderer import capabilities
from frame_rates import STUDIO_FPS
from .schema import Problem, choice, number

PRESETS = {
    "standard": dict(lighting="raster", scale="native", codec="h264"),
    "film": dict(lighting="raster", scale="native", codec="h264", subframes=4,
                 shutter=180, bloom=.085, detail=.16),
    "quick": dict(lighting="gi", gi_samples=2, scale="performance", samples=2, codec="h264"),
    "cinema": dict(lighting="gi", gi_samples=8, scale="native", codec="hdr",
                   subframes=4, shutter=0, bloom=.075, detail=.12),
    "master": dict(lighting="gi", gi_samples=24, scale="native", codec="hdr",
                   subframes=8, shutter=0, bloom=.075, detail=.12),
}
CODECS = {"h264": "H.264 SDR MP4", "hevc": "HEVC SDR MP4, about 60% of the H.264 size", "prores": "ProRes 422 SDR MOV",
          "hdr": "HEVC Main 10 PQ BT.2020 MP4"}
OPTIONS = {
    "quality": {**choice(*PRESETS), "description": "Film for shutter motion. Quick for MetalFX ray drafts. Cinema for native GI, 4 subframes and HDR. Master for 8 subframes and 24 diffuse rays."},
    "geometry": {**choice("auto","original"), "description": "Auto refines Studio sphere, ring, box and cylinder meshes with smooth curves and rounded edges. Original preserves the source facets."},
    "subframes": {**number(1,128,"integer"), "description":"Scene samples per frame, combined in linear light. Above 8 in raster light, motion and lens blur are blended on the GPU from two poses and extra samples are cheap."},
    "shutter": {**number(0,360), "description":"Shutter angle in degrees. Zero freezes motion."},
    "aperture": {**number(0,150), "description":"Lens opening diameter in mm. Zero keeps all depths sharp."},
    "focus": {**number(.001,10000), "description":"Focus distance in metres. Defaults to the camera target."},
    "bloom": {**number(0,1), "description":"Highlight diffusion strength. Zero disables glow."},
    "detail": {**number(0,1), "description":"Edge-limited local contrast."},
    "lighting": {**choice("raster", "reflections", "gi"), "description": "gi includes reflections. Overrides quality."},
    "scale": {**choice("native", "quality", "performance"), "description": "Native or MetalFX spatial from 75% or 50% per axis."},
    "gi_samples": number(1, 64, "integer"),
    "exposure": {**number(-6, 6), "description": "Exposure in stops."},
    "samples": {"type": "integer", "enum": [1, 2, 4]},
    "dry_run": {"type": "boolean", "description": "Return resolved settings without creating a take."},
}


def feature_report():
    caps = capabilities()
    suggested = {"quality": "cinema"}
    if not caps["ray_tracing"]:
        suggested["lighting"] = "raster"
    if not caps["hevc_hardware_1080p"]:
        suggested["codec"] = "h264"
    return {**caps, "suggested_render": suggested,
            "suggested_4k": {"quality":"film","size":"4k","fps":60,"codec":"h264"},
            "presets": PRESETS, "codecs": CODECS, "frame_rates": list(STUDIO_FPS),
            "note": "HEVC hardware probe uses 1080p. The writer checks the requested profile and dimensions at export."}


def resolve(args, action, size, w, h, frames, fps):
    quality = args.get("quality", "film")
    preset = PRESETS[quality]
    film = "subframes" in preset or any(k in args for k in ("subframes","shutter","aperture","focus","bloom","detail"))
    aperture = args.get("aperture")         # without one the scene opens its lens, and zero keeps it a pinhole
    if "focus" in args and not aperture:
        raise Problem("focus","Choose a positive aperture in mm to use a focus distance")
    subframes = args.get("subframes", 8 if aperture else preset.get("subframes",4 if args.get("shutter") else 1))
    shutter = args.get("shutter",preset.get("shutter",0)) if subframes>1 else 0
    if subframes==1 and (aperture or args.get("shutter")):
        raise Problem("subframes","Choose at least 2 subframes for shutter motion or lens blur")
    lighting = args.get("lighting", preset["lighting"])
    scale = args.get("scale", preset["scale"])
    codec = args.get("codec", preset["codec"]) if action == "render" else None
    if "gi_samples" in args and lighting != "gi":
        raise Problem("gi_samples", "Choose lighting=gi or omit gi_samples")
    caps = capabilities()
    if not caps["device"]:
        raise Problem("device", "A Metal device is required")
    if lighting != "raster" and not caps["ray_tracing"]:
        raise Problem("lighting", "Metal ray tracing unavailable. Use lighting=raster and omit gi_samples")
    if scale != "native" and not caps["metalfx_spatial"]:
        raise Problem("scale", "MetalFX unavailable. Use scale=native")
    if codec in ("hevc","hdr") and not caps["hevc_hardware_1080p"]:
        raise Problem("codec", "Hardware HEVC unavailable. Use codec=h264")
    factor = {"native":1, "quality":.75, "performance":.5}[scale]
    settings = dict(lighting=lighting, scale=scale, exposure=args.get("exposure", 0),
                    gi_samples=args.get("gi_samples", preset.get("gi_samples", 8)) if lighting == "gi" else 0,
                    samples=args.get("samples", preset.get("samples", 1 if size == "draft" or subframes > 8 else 4)))   # a long exposure smooths its own edges
    if film:
        settings.update(subframes=subframes, aperture=aperture, focus=args.get("focus"),
                        bloom=args.get("bloom",preset.get("bloom",.06)),
                        detail=args.get("detail",preset.get("detail",.1)))
    plan = dict(quality=quality, geometry=args.get("geometry","auto"), **settings,
                output=[w,h], internal=[round(w*factor),round(h*factor)],
                frames=frames, format=CODECS[codec] if codec else "SDR preview")
    if codec:
        plan.update(fps=fps, codec=codec)
    if film:
        plan.update(shutter=shutter, shutter_seconds=shutter/(360*fps), scene_samples=frames*subframes,
                    sampling_fps=fps, aperture=aperture or 0, focus=settings["focus"] or "target")
    if not settings["gi_samples"]:
        del settings["gi_samples"]
    return plan, dict(**settings, hdr=codec == "hdr")
