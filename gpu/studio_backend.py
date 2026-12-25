"""Connect Warp to Studio without probing Metal on a headless worker."""
from functools import partial

from frame_rates import STUDIO_FPS
from studio.headless import HeadlessStudio
from studio.quality import OPTIONS
from studio.schema import Problem, choice, number
from backend import Renderer, device_for
from video import CODECS, available_codecs, encoding_plan, stream

PRESETS = {
    "draft": dict(lighting="direct", samples=1),
    "standard": dict(lighting="direct"),
    "film": dict(lighting="reflections", subframes=4, shutter=180, ray_depth=3,
                 bloom=.085, detail=.16),
    "high": dict(lighting="gi", subframes=4, shutter=180, ray_depth=4, gi_samples=4,
                 bloom=.085, detail=.16, denoise=.4),
    "cinema": dict(lighting="gi", subframes=4, ray_depth=5, gi_samples=8,
                   bloom=.075, detail=.12, denoise=.32),
    "master": dict(lighting="gi", subframes=8, ray_depth=6, gi_samples=24, bounces=2,
                   bloom=.075, detail=.12, denoise=.2),
}


def render_warp(draw, shot, action, args, revision):
    # Hook code cannot be translated to Warp. Surface this even on a dry run,
    # before Studio creates a take or a worker starts a long job.
    if getattr(shot, "has_glsl", False) or getattr(shot, "source", None):
        raise Problem("shader", "Use Linux OpenGL for GLSL hooks or Metal for Metal hooks. Warp accepts plain geometry.")
    return draw(shot, action, args, revision)


class WarpStudio(HeadlessStudio):
    name = "ashen-warp"
    custom = "Use python -I -B gpu shot FILE.py for trusted Python geometry without Metal hooks."
    codecs = CODECS
    options = {k: v for k, v in OPTIONS.items() if k != "scale"}
    options.update(
        quality={**choice(*PRESETS), "description": "Film is automatic at 4K. High, Cinema and Master add indirect lighting."},
        lighting={**choice("direct", "reflections", "gi"), "description": "GI includes reflections. Overrides the preset."},
        focus={**OPTIONS["focus"], "description": "Focus override in metres. Defaults to animated scene focus or the camera target."},
        subframes={**number(1, 128, "integer"), "description": "Shutter and lens samples per output frame."},
        ray_depth={**number(1, 12, "integer"), "description": "Specular and transmission ray segments after the primary hit."},
        bounces={**number(1, 4, "integer"), "description": "Maximum diffuse bounces per GI path."},
        memory_mb={**number(1, 1048576, "integer"), "description": "Estimated device working-set budget in MiB."},
        tone_map=choice("classic", "aces"),
        adaptive={**number(0,1), "description": "GI relative error target. Zero takes all requested samples."},
        denoise={**number(0,1), "description": "Edge-aware spatial smoothing strength."})
    export_options = dict(
        encoder=choice("software", "nvenc"),
        crf=number(1, 51, "integer"),
        bitrate=number(100000, 1000000000, "integer"))

    def __init__(self, device):
        self.device = device
        super().__init__(partial(Renderer, device=device), stream)
        self.render = partial(render_warp, self.render)

    def guide(self, base):
        guide = super().guide(base)
        guide["quality"] = ("Draft and Standard for direct lighting. Film traces reflections and glass. "
                            "High, Cinema and Master add GI. Film is automatic at 4K. "
                            "Inspect capabilities for locally available codecs.")
        return guide

    def capabilities(self):
        device = device_for(self.device)
        codecs = available_codecs()
        suggested = {"quality": "film", "codec": next(iter(codecs))} if codecs else None
        return dict(device=device.name, backend="CUDA" if device.is_cuda else "CPU",
                    samples=[1, 2, 4], effective_msaa=1, presets=list(PRESETS), preset_settings=PRESETS,
                    frame_rates=list(STUDIO_FPS), temporal_subframes=[1, 128], gi_samples=[1, 64],
                    lighting=["direct", "reflections", "gi"], lighting_method="Warp BVH rays",
                    codecs=codecs, nvenc=available_codecs("nvenc"), suggested_render=suggested,
                    ray_tracing=True, precision="FP32", ray_depth=[1, 12], bounces=[1, 4])

    def resolve(self, args, action, size, w, h, frames, fps):
        quality = args.get("quality", "film" if size == "4k" or max(w,h) >= 3840 else "standard")
        preset = PRESETS[quality]
        lighting = args.get("lighting", preset["lighting"])
        if "ray_depth" in args and lighting == "direct":
            raise Problem("ray_depth", "Choose reflections or GI to trace secondary rays")
        for key in ("gi_samples", "bounces", "adaptive"):
            if key in args and lighting != "gi":
                raise Problem(key, "Choose GI to control indirect rays")
        aperture = args.get("aperture", 0)
        if "focus" in args and not aperture:
            raise Problem("focus", "Choose a positive aperture in mm to use a focus distance")
        subframes = args.get("subframes", 8 if aperture else preset.get("subframes", 4 if args.get("shutter") else 1))
        if subframes == 1 and (aperture or args.get("shutter")):
            raise Problem("subframes", "Choose at least 2 subframes for shutter motion or lens blur")
        shutter = args.get("shutter", preset.get("shutter", 0)) if subframes > 1 else 0
        samples = args.get("samples", preset.get("samples", 1 if size == "draft" or subframes > 1 else 4))
        settings = dict(lighting=lighting, samples=samples, subframes=subframes,
                        aperture=aperture, focus=args.get("focus"), memory_mb=args.get("memory_mb"),
                        exposure=args.get("exposure", 0), tone_map=args.get("tone_map", "classic"),
                        bloom=args.get("bloom",preset.get("bloom",0)), detail=args.get("detail",preset.get("detail",0)),
                        denoise=args.get("denoise",preset.get("denoise",0)), adaptive=args.get("adaptive",0),
                        ray_depth=args.get("ray_depth",preset.get("ray_depth",3)) if lighting != "direct" else 0,
                        gi_samples=args.get("gi_samples",preset.get("gi_samples",4)) if lighting == "gi" else 0,
                        bounces=args.get("bounces",preset.get("bounces",1)),
                        film_mode=quality not in ("draft","standard"))
        device = device_for(self.device)
        plan = dict(quality=quality, requested_quality=args.get("quality","auto"), effective_quality=quality,
                    geometry=args.get("geometry", "auto"), scale="native", output=[w,h], internal=[w,h],
                    frames=frames, format="SDR preview", precision="FP32", color_space="sRGB",
                    lighting_method="Warp BVH rays", effective_msaa=1, requested_samples=args.get("samples","auto"), spatial_samples=samples,
                    shutter=shutter, shutter_seconds=shutter/(360*fps), scene_samples=frames*subframes,
                    sampling_fps=fps, backend="CUDA" if device.is_cuda else "CPU", device=device.name,
                    fallback_reasons=[], **settings)
        plan["focus"] = settings["focus"] or "target"
        if lighting != "gi":
            plan["bounces"] = 0
        if action == "render":
            encoder = args.get("encoder", "software")
            codec = args.get("codec", "h264")
            if "codec" not in args and quality in ("cinema", "master"):
                if "hdr" in available_codecs(encoder) and "tone_map" not in args:
                    codec = "hdr"
                else:
                    plan["fallback_reasons"].append("SDR selected for explicit tone mapping or unavailable HDR encoder")
            if codec == "hdr" and "tone_map" in args:
                raise Problem("tone_map", "HDR exports linear scene values for PQ conversion, omit SDR tone mapping")
            encoding = encoding_plan(codec, w, h, fps, encoder=encoder, crf=args.get("crf"), bitrate=args.get("bitrate"))
            plan.update(fps=fps, codec=codec, format=CODECS[codec], encoding=encoding,
                        color_space=encoding["color_space"])
            settings.update(hdr=codec == "hdr", bit_depth=16)
            if settings["hdr"]:
                plan["tone_map"] = "PQ"
        plan["output_precision"] = "linear FP32" if settings.get("hdr") else "RGB16" if action == "render" else "RGB8"
        settings["reuse_meshes"] = args.get("reuse", True)
        return plan, settings
