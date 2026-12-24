"""Connect headless OpenGL and FFmpeg to the shared Studio shot loop.

Linux has six quality presets:
- standard: the plain raster pass (matches rc6 Meridian House).
- film: four subframes for shutter motion and antialiasing, lens blur, bloom,
  local detail, smooth alpha-blended volumetric smoke, living shaders and
  triangular dither in linear light.
- quick: screen-space GI draft upscaled from 50% per axis with GPU edge-adaptive
  Lanczos-2 spatial upscaling.
- high: film plus denoised screen-space ambient occlusion, contact shadows,
  reflections, two-interface glass refraction and one diffuse bounce.
- cinema: high with 8 subframes, 8 diffuse rays and 2-bounce GI relight.
- master: 16 subframes, 16 diffuse rays, 2-bounce GI and 10-bit HDR10 (or ProRes
  422 HQ when the installed FFmpeg lacks 10-bit libx265).
"""
from ashen_core.renderer import Renderer, capabilities
from encode import supports_hdr, write
from .headless import HeadlessStudio
from .quality import CODECS, OPTIONS
from .schema import Problem, choice, number

_MASTER_CODEC = "hdr" if supports_hdr() else "prores"

PRESETS = {
    "standard": dict(lighting="raster", scale="native", codec="h264"),
    "film": dict(lighting="raster", scale="native", codec="h264", subframes=4, shutter=180, bloom=.085, detail=.16),
    "quick": dict(lighting="gi", gi_samples=2, scale="performance", samples=1, codec="h264"),
    "high": dict(lighting="gi", gi_samples=4, scale="native", codec="h264", subframes=4, shutter=180, bloom=.085, detail=.16),
    "cinema": dict(lighting="gi", gi_samples=8, scale="native", codec="h264", subframes=8, shutter=180, bloom=.075, detail=.12),
    "master": dict(lighting="gi", gi_samples=16, scale="native", codec=_MASTER_CODEC, subframes=16, shutter=180, bloom=.075, detail=.12),
}
FILM_KEYS = ("subframes", "shutter", "aperture", "focus", "bloom", "detail")


def stream(path, draw, frames, fps, width, height, *, hdr):
    codec = "hdr" if hdr else ("prores" if path.suffix == ".mov" else "h264")
    write(path, (draw(index / fps)() for index in range(frames)), fps, width, height, codec)


class OpenGLStudio(HeadlessStudio):
    name = "ashen-opengl"
    lighting = "raster"
    supports_figures = True
    custom = "Use ./run.sh shot FILE.py for trusted Python geometry and GLSL hooks. See LINUX.md."

    def __init__(self):
        super().__init__(Renderer, stream)
        self._hdr_available = supports_hdr()
        allowed_codecs = ("h264", "prores", "hdr") if self._hdr_available else ("h264", "prores")
        self.codecs = {key: CODECS[key] for key in allowed_codecs}
        self.options = dict(self.options)
        self.options["quality"] = {
            **choice(*PRESETS),
            "description": (
                "Standard is the plain raster pass. Film adds shutter motion, antialiasing, "
                "bloom, smooth smoke, detail and dither in linear light. Quick is a fast GI draft "
                "using GPU spatial upscaling from 50%. High adds denoised screen-space AO, contact "
                "shadows, reflections, two-interface glass refraction and 1-bounce GI. Cinema uses "
                "8 subframes and 2-bounce GI. Master uses 16 subframes, 2-bounce GI and 10-bit "
                "HDR10 (or ProRes 422 HQ)."
            ),
        }
        self.options["scale"] = {
            **choice("native", "quality", "performance"),
            "description": "Native or GPU edge-adaptive Lanczos-2 spatial upscaling from 75% (quality) or 50% (performance) per axis.",
        }
        for key in FILM_KEYS + ("exposure",):
            self.options[key] = OPTIONS[key]
        self.options["lighting"] = {
            **choice("raster", "reflections", "gi"),
            "description": (
                "On Linux, reflections and gi are denoised screen-space passes: ambient occlusion, "
                "contact shadows, on-screen reflections, two-interface glass refraction, and for gi "
                "1- or 2-bounce diffuse light. Overrides quality."
            ),
        }
        self.options["gi_samples"] = {**number(1, 64, "integer"), "description": "Bounce rays per pixel and subframe"}

    def capabilities(self):
        return {
            **super().capabilities(), **capabilities(),
            "presets": list(PRESETS),
            "codecs": self.codecs,
            "scales": ["native", "quality", "performance"],
            "hdr_10bit": self._hdr_available,
            "cloth": True,
            "bring": True,
            "sculpt": True,
            "living_shaders": True,
            "smoke_blending": "alpha",
            "gi_bounces": 2,
            "max_lamps": 16,
            "optics": ["transmission", "brush", "thickness", "dispersion"],
            "smoke": True,
            "contact_shadows": True,
            "denoiser": "2-pass edge-stopping a-trous",
            "suggested_render": {"quality": "cinema", "codec": "h264"},
            "lighting": ["raster", "reflections", "gi"],
            "lighting_method": "screen space",
        }

    def guide(self, base):
        guide = super().guide(base)
        guide["quality"] = (
            "standard, film, quick, high, cinema or master. High/cinema/master add denoised "
            "screen-space AO, contact shadows, reflections, two-interface dispersing glass, "
            "room lamps, smooth alpha-blended smoke and 1- or 2-bounce GI. Supports cloth, bring, "
            "sculpt, living shaders and GPU spatial upscaling. Export CRF 15 H.264, ProRes 422 HQ "
            "or 10-bit HDR10 HEVC."
        )
        return guide

    def resolve(self, args, action, size, w, h, frames, fps):
        quality = args.get("quality", "film" if size == "4k" else "standard")
        preset = PRESETS[quality]
        film = "subframes" in preset or any(k in args for k in FILM_KEYS)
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
        scale = args.get("scale", preset["scale"])
        factor = {"native": 1.0, "quality": 0.75, "performance": 0.5}[scale]
        iw, ih = max(1, round(w * factor)), max(1, round(h * factor))
        codec = args.get("codec", preset["codec"]) if action == "render" else None
        if codec == "hdr" and not self._hdr_available:
            raise Problem("codec", "This FFmpeg lacks 10-bit libx265. Use codec=h264 or prores")
        hdr = (codec == "hdr")
        bit_depth = 16 if (action == "render" and (hdr or codec == "prores" or film)) else 8
        samples = args.get("samples", preset.get("samples", 1 if size == "draft" else 4))
        settings = dict(lighting=lighting, scale=scale, exposure=args.get("exposure", 0),
                        samples=samples, hdr=hdr, bit_depth=bit_depth)
        if lighting == "gi":
            settings["gi_samples"] = args.get("gi_samples", preset.get("gi_samples", 4))
        if film:
            settings.update(subframes=subframes, aperture=aperture, focus=args.get("focus"),
                            bloom=args.get("bloom", preset.get("bloom", .06)),
                            detail=args.get("detail", preset.get("detail", .1)))
        plan = dict(quality=quality, geometry=args.get("geometry", "auto"),
                    **{k: v for k, v in settings.items() if k != "bit_depth"},
                    bit_depth=bit_depth,
                    output=[w, h], internal=[iw, ih], frames=frames, format="SDR preview")
        if lighting != "raster":
            plan["lighting_method"] = "screen space"
        if action == "render":
            plan.update(fps=fps, codec=codec, format=self.codecs[codec])
        if film:
            plan.update(shutter=shutter, shutter_seconds=shutter / (360 * fps), scene_samples=frames * subframes,
                        sampling_fps=fps, focus=settings["focus"] or "target")
        return plan, settings
