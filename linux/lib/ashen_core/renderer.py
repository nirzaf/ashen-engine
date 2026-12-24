"""Headless OpenGL port of the Ashen Core Metal renderer (mac/ashen_core/renderer.py).

Copyright 2026 Nick, Apache-2.0. See Ashen Core/NOTICE and LICENSE.txt.
Draws the same passes as the Mac: four sun shadow maps with caster slopes, an
optional half-size mirror view, the multisampled camera view, light in dusty air
and a final per-pixel pass that runs the shot's POST hook.

The Mac traces rays for what OpenGL has to draw first. Lamps and the area light
look at the scene from one of their own points and keep a shadow map of it, from
another point in each part of an exposure. Metal, glass and mirrors are drawn a
second time and look for what they show in the picture without them.

Film settings (subframes, shutter, lens, bloom, detail, exposure) work in linear
light like the Metal renderer. lighting="reflections" and "gi" use screen-space
passes in place of rays: ambient occlusion, reflections of what is on screen and,
for "gi", one or two diffuse bounces. Cinema and Master use a triangle BVH for
world-space secondary rays. Movies retain linear HDR or 16-bit display RGB.
"""
from contextlib import ExitStack
from hashlib import sha256
import importlib.util
from pathlib import Path
import re
from threading import RLock
from types import SimpleNamespace

import moderngl as gl
import numpy as np

from gl import create_standalone_context, describe
from studio.flatten import flatten
from .scene import Camera, Material, Scene, unit, vector, view_matrix

# How the sun's maps follow the camera is worked out in one place, for the Mac and here.
_spec = importlib.util.spec_from_file_location("ashen_core.metal_renderer", Path(__file__).resolve().parents[3] / "mac/ashen_core/renderer.py")
_metal = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_metal)
_Sun, _SHADOW_WORK = _metal._Sun, _metal._SHADOW_WORK

SOURCE = Path(__file__).resolve().parents[2] / "core.glsl"
PROGRAMS = {"caster": ("caster.vert", "caster.frag"), "sky": ("screen.vert", "sky.frag"),
            "surface": ("surface.vert", "surface.frag"), "post": ("screen.vert", "post.frag")}
EXTRA = {"smoke": ("surface.vert", "smoke.frag"), "air": ("screen.vert", "air.frag"), "thick": ("surface.vert", "thick.frag")}  # built when a scene has some
FILM = {"integrate": ("screen.vert", "integrate.frag"), "highlights": ("screen.vert", "highlights.frag")}
SCREEN = {"light": ("screen.vert", "light.frag"), "ao": ("screen.vert", "ao.frag"), "ssr": ("screen.vert", "ssr.frag"),
          "gi": ("screen.vert", "gi.frag"), "compose": ("screen.vert", "compose.frag")}
SHARED = {"ssr.frag": ("trace",), "gi.frag": ("trace",), "air.frag": ("shadows",), "surface.frag": ("shadows", "thickness", "trace", "looking")}
VIEW_VECTORS = 349
LAMPS, ROW, ROWS = 64, 8, 6  # lamps in a scene, and the lamp maps in one picture
VERTEX = "3f 3f 3f 3f 1f 1f 1f 1f"
ATTRIBUTES = ("point", "normal", "albedo", "finish", "reflection", "emission", "tag", "optics")
LOCAL = " 3f", ("local",)  # only for a hook that reads in.local
UNITS = dict(shadowMap=0, slopeMap=1, mirrorMap=2, lampMap=16, paintMap=17, litMap=18, depthMap=19, thickMap=20)


def sections(source, kind=()):
    """Split core.glsl into named sections. Returns {name: text}."""
    if isinstance(source, bytes):
        source = source.decode()
    parts, name, lines = {}, None, []
    for line in source.splitlines():
        match = re.match(r"^//// (\S+)\s*$", line)
        if match:
            if name:
                parts[name] = "\n".join(lines) + "\n"
            name, lines = match.group(1), []
        elif name:
            lines.append(line)
    if name:
        parts[name] = "\n".join(lines) + "\n"
    missing = {"prelude", "fragment", "shadows", "thickness", "trace", "looking"} | {s for pair in (*PROGRAMS.values(), *EXTRA.values()) for s in pair}
    if "screen" in kind:
        missing |= {s for pair in SCREEN.values() for s in pair}
    if "film" in kind:
        missing |= {s for pair in FILM.values() for s in pair}
    missing -= set(parts)
    if missing:
        raise ValueError(f"Core shader source is missing sections: {sorted(missing)}")
    return parts


def stage_source(parts, stage, defines=None):
    text = parts["prelude"]
    if defines:
        # Defines must follow the version line, which opens the prelude.
        head, _, rest = text.partition("#version 410 core\n")
        text = head + "#version 410 core\n" + "".join(f"#define {k} {int(v)}\n" for k, v in defines.items()) + rest
    if stage.endswith(".frag"):
        text += parts["fragment"]
    if defines and defines.get("ASHEN_RAY") and stage in ("surface.frag", "ssr.frag", "gi.frag", "compose.frag"):
        text += parts["rays"]
    for name in SHARED.get(stage, ()):
        if not (name in ("trace", "looking") and stage == "surface.frag" and defines and defines["ASHEN_SCREEN"]):
            text += parts[name]
    return text + parts[stage]


def _explain(error, text, stage):
    """Point at the failing lines of a stage, so a shot author can fix their hook."""
    message = str(error).strip()
    lines = text.splitlines()
    numbers = sorted({int(n) for n in re.findall(r"\b\d+:(\d+)\(", message)})[:3]
    context = []
    for n in numbers:
        for k in range(max(1, n - 1), min(len(lines), n + 1) + 1):
            context.append(f"{stage}:{k}: {lines[k-1]}")
    return message + ("\n" + "\n".join(context) if context else "")


def _set(program, name, value):
    # The GLSL compiler drops uniforms that a shot's hooks leave unused.
    member = program.get(name, None)
    if member is not None:
        member.value = value


def _runs(chosen, starts, sizes, most=0, eligible=None):
    """Vertex ranges of chosen parts. Only bridge gaps containing eligible parts."""
    at = np.flatnonzero(np.diff(np.r_[False, chosen, False].astype(np.int8)))
    if not len(at):
        return []
    begin, end = at[::2], at[1::2] - 1
    first, last = starts[begin], starts[end] + sizes[end]
    if most and len(first) > most:
        # Off-camera casters may be cheaper to draw than to skip. An object
        # excluded from this light must stay out even if that costs more draws.
        gaps = first[1:] - last[:-1]
        required = np.zeros(len(gaps), bool)
        if eligible is not None and not eligible.all():
            excluded = np.cumsum(~eligible)
            required = excluded[begin[1:]] != excluded[end[:-1]]
        room = most - 1 - required.sum()
        if room > 0:
            gaps[required] = -1
            required[np.argpartition(gaps, -room)[-room:]] = True
        keep = np.flatnonzero(required)
        first, last = np.r_[first[0], first[1:][keep]], np.r_[last[:-1][keep], last[-1]]
    return list(zip(first.tolist(), (last - first).tolist()))


def _axes(way):
    """The same right and up that lampSeen() finds for a way to look."""
    right = np.cross((0., 0., 1.) if abs(way[2]) < .98 else (0., 1., 0.), way)
    right /= np.linalg.norm(right)
    return right, np.cross(way, right)


SCALES = {"native": 1., "quality": .75, "performance": .5}


def render_size(width, height, scale):
    if scale not in SCALES:
        raise ValueError("Choose native, quality or performance scaling")
    return tuple(max(1, round(n * SCALES[scale])) for n in (width, height))


def capabilities():
    """Query the same OpenGL context used for rendering without allocating targets."""
    context = create_standalone_context(require=410)
    try:
        return dict(device=context.info["GL_RENDERER"], backend="OpenGL",
                    samples=[n for n in (1, 2, 4) if n == 1 or n <= context.max_samples])
    finally:
        context.release()


def focus_distance(override, scene, camera, eye):
    """Re-evaluate at every shutter time, even for a reused static mesh."""
    value = override if override is not None else getattr(scene, "focus_m", None)
    if value is None:
        value = np.linalg.norm(np.asarray(camera.target) - eye)
    if not np.isfinite(value) or value <= 0:
        raise ValueError("Focus distance must be finite and positive")
    return float(value)


class Renderer:
    """Return top-down RGB arrays in uint8, uint16 (SDR) or float16 (linear HDR)."""

    def __init__(self, width=1280, height=720, shadow_size=1536, samples=None, *, source=None,
                 lighting="raster", gi_samples=8, scale="native", hdr=False, exposure=0,
                 subframes=1, aperture=0, focus=None, bloom=None, detail=0, bit_depth=8,
                 tone_map="classic", ray_depth=2, bounces=1, memory_mb=None, denoise=0):
        if not all(isinstance(n, int) and 0 < n <= 16384 for n in (width, height, shadow_size)):
            raise ValueError("Dimensions and shadow size must be integers from 1 to 16384")
        ray = lighting == "ray"
        if samples is None:
            samples = 4 if lighting == "raster" else 1
        if not isinstance(samples, int) or samples not in (1, 2, 4):
            raise ValueError("Expected 1, 2 or 4 samples")
        if lighting not in ("raster", "reflections", "gi", "ray"):
            raise ValueError("Use lighting raster, reflections, gi or ray")
        if lighting != "raster" and samples != 1:
            raise ValueError("Deferred lighting needs samples=1. Use subframes for antialiasing")
        if bit_depth not in (8, 16) or tone_map not in ("classic", "aces"):
            raise ValueError("Use bit_depth 8 or 16 and tone_map classic or aces")
        if not 1 <= ray_depth <= 6 or not 1 <= bounces <= 4:
            raise ValueError("Use 1–6 specular segments and 1–4 diffuse bounces")
        if hdr and tone_map != "classic":
            raise ValueError("HDR requires the linear output path")
        self._ray, self._ray_depth, self._bounces = ray, ray_depth, bounces
        self._output_type = "f2" if hdr else "u2" if bit_depth == 16 else "f1"
        self._budget = None if memory_mb is None else memory_mb * 2**20
        self._output_size = width, height
        width, height = render_size(width, height, scale)
        self._upscale = (width, height) != self._output_size
        if type(gi_samples) != int or not 1 <= gi_samples <= 64 or not -6 <= exposure <= 6:
            raise ValueError("Use 1 to 64 diffuse samples and exposure from -6 to 6")
        if type(subframes) != int or not 1 <= subframes <= 128 or not 0 <= aperture <= 150:
            raise ValueError("Use 1–128 subframes and a lens opening from 0 to 150 mm")
        if (aperture and subframes < 2) or (focus is not None and (not aperture or not .001 <= focus <= 10000)):
            raise ValueError("Lens focus requires a positive aperture and multiple subframes")
        if not 0 <= detail <= 1 or (bloom is not None and not 0 <= bloom <= 1):
            raise ValueError("Bloom and detail must be in [0,1]")
        self._size = (width, height)
        self._screen = {"raster": 0, "reflections": 1, "gi": 2, "ray": 3}[lighting]
        # Screen-space passes read one depth and normal per pixel. The subframe
        # jitter does the antialiasing there, as on Metal with ray tracing.
        if not 0 <= denoise <= 1 or (denoise and not self._screen):
            raise ValueError("Use denoise from 0 to 1 with deferred lighting")
        self._denoise = denoise
        self._samples = 1 if self._screen else samples
        self._rays = gi_samples if self._screen >= 2 else 0
        self._gi_bounces = bounces if ray else (1 + int(gi_samples >= 8) if lighting == "gi" else 0)
        self._exposure = 2.0 ** exposure
        self._subframes, self._aperture, self._focus = subframes, aperture, focus
        rank = np.arange(subframes)
        order = lambda step: np.argsort(np.argsort((rank * step) % 1))
        self._offsets = (np.column_stack((order(.754877666), order(.569840291))) + .5) / subframes - .5
        self._bloom, self._detail = bloom or 0, detail
        self._film = subframes > 1 or bloom is not None or detail > 0 or hdr or tone_map == "aces"
        self._linear = self._film or exposure != 0 or bool(self._screen) or self._upscale
        # Bound base render targets and per-pose uploads separately from the driver cache.
        pixel = 8 if self._linear or bit_depth == 16 else 4
        output = 8 if hdr or bit_depth == 16 else 4
        draw = 124 if self._screen else (pixel+4)*self._samples + (pixel if samples > 1 else 0)
        targets = width*height*(draw+16*self._linear) + 32*shadow_size**2
        targets += self.width*self.height*(output+4*self._linear+8*self._upscale)
        if self._screen and not ray:
            targets += width*height*12  # wavelet texture and pre-glass depth
        if self._budget is not None:
            self._budget -= targets
            if self._budget < 0:
                raise ValueError(f"Base targets need about {targets/2**20:.1f} MiB, increase memory_mb")
        self._lock = RLock()
        self.ctx = None
        self._resources = ExitStack()
        self._mirror = None
        self._uploads = ExitStack()
        self._resources.callback(self._uploads.close)
        self._geometry_key = self._packed = self._loaded = self._sunlit = self._lamplit = self._seen = None
        self._turns = (None,)                            # how many lamps, and which of them share the maps
        self._paints = {}
        self._plain = not self._linear and source is None
        self._cache_sky = source is None
        self._sky_key = None
        if source is None:
            source = SOURCE.read_bytes()
        self.shader_sha256 = sha256(source.encode() if isinstance(source, str) else source).hexdigest()
        defines = dict(ASHEN_LINEAR=self._linear, ASHEN_FILM=self._film, ASHEN_SCREEN=bool(self._screen),
                       ASHEN_FILTER=denoise > 0, ASHEN_RAY=ray, ASHEN_HDR=hdr, ASHEN_ACES=tone_map=="aces",
                       ASHEN_LEVELS=2**bit_depth-1)
        programs = dict(PROGRAMS)
        if self._linear:
            programs.update(FILM)
        if self._screen:
            programs.update(SCREEN)
            if not ray:
                programs["wavelet"] = ("screen.vert", "denoise.frag")
        if self._upscale:
            programs["upscale"] = ("screen.vert", "upscale.frag")
        kind = (("film",) if self._linear else ()) + (("screen",) if self._screen else ())
        scene_dtype = "f2" if pixel == 8 else "f1"
        try:
            self.ctx = create_standalone_context(require=410)
            ctx = self.ctx
            limit = ctx.info["GL_MAX_TEXTURE_SIZE"]
            if max(self.width, self.height, 2 * shadow_size) > limit:
                raise ValueError(f"This OpenGL device allows targets up to {limit} pixels")
            if self._samples > 1 and self._samples > ctx.max_samples:
                raise ValueError(f"This OpenGL device allows at most {ctx.max_samples} samples")
            self._work = _SHADOW_WORK / (16 if describe(ctx.info)[1] else 1)  # a processor draws far fewer triangles
            self._parts, self._defines, self.programs = sections(source, kind), defines, {}
            # A shot's hook can turn anything into metal.
            self._anywhere = self._parts["surface.frag"].count("metalness") > sections(SOURCE.read_bytes())["surface.frag"].count("metalness")
            for name, stages in programs.items():
                self._program(name, *stages)
            self._local = self.programs["surface"].get("local", None) is not None
            self.view_buffer = self._keep(ctx.buffer(reserve=VIEW_VECTORS * 16))
            self.empty = self._keep(ctx.vertex_array(self.programs["sky"], []))
            self.vaos = {name: self._keep(ctx.vertex_array(self.programs[name], []))
                         for name in self.programs if name not in ("caster", "surface", "sky")}
            self.post_vao = self.vaos["post"]
            for name in ("post", "integrate", "highlights", "upscale"):
                if name in self.programs:
                    _set(self.programs[name], "coreImage", 3)
            _set(self.programs["post"], "glowMap", 4)
            # Shadow depth plus the caster slope of the winning triangle, for four maps of the sun.
            self._shadow, self._lamp_side = shadow_size, max(256, shadow_size // 3)
            size = 2 * shadow_size, 2 * shadow_size
            self.shadow = self._depth(size)
            self.slopes = self._keep(ctx.texture(size, 2, dtype="f2"))
            self.slopes.filter = gl.NEAREST, gl.NEAREST
            self.shadow_target = self._keep(ctx.framebuffer([self.slopes], self.shadow))
            # Camera colour, resolved to a texture that the final pass reads.
            self._scene_dtype = scene_dtype
            self.color = self._keep(ctx.texture((width, height), 4, dtype=scene_dtype))
            self.color.filter = gl.NEAREST, gl.NEAREST
            if self._screen:
                self._make_screen_targets()
            else:
                n = self._samples
                self.depth = depth = self._depth((width, height), 0 if n == 1 else n)
                if n == 1:
                    self.camera_target = self._keep(ctx.framebuffer([self.color], depth))
                    self.resolved = None
                else:
                    msaa = self._keep(ctx.renderbuffer((width, height), 4, samples=n, dtype=scene_dtype))
                    self.camera_target = self._keep(ctx.framebuffer([msaa], depth))
                    self.resolved = self._keep(ctx.framebuffer([self.color]))
            if self._linear:
                # Running mean of the subframes and a mip chain of its highlights.
                self.mean = self._keep(ctx.texture((width, height), 4, dtype="f4"))
                self.mean.filter = gl.NEAREST, gl.NEAREST
                self.mean_target = self._keep(ctx.framebuffer([self.mean]))
                if self._upscale:
                    self.upscaled = self._keep(ctx.texture(self._output_size, 4, dtype="f2"))
                    self.upscaled_target = self._keep(ctx.framebuffer([self.upscaled]))
                half = (max(1, self.width // 2), max(1, self.height // 2))
                self.glow = self._keep(ctx.texture(half, 4, dtype="f2"))
                self.glow.repeat_x = self.glow.repeat_y = False
                self.glow_target = self._keep(ctx.framebuffer([self.glow]))
            self.output = self._keep(ctx.framebuffer([self._keep(ctx.renderbuffer(self._output_size, 4, dtype=self._output_type))]))
            self.dummy = self._keep(ctx.texture((1, 1), 4, bytes(4)))
            self.dummy.filter = gl.NEAREST, gl.NEAREST
        except BaseException:
            self.close()
            raise
        info = ctx.info
        self._device = dict(backend="OpenGL", name=info["GL_RENDERER"], samples=self._samples,
                            internal_size=list(self._size), output_size=list(self._output_size),
                            scaler="Edge-adaptive spatial" if self._upscale else "none",
                            pixel_format="RGB16Float" if hdr else f"RGB{bit_depth}",
                            cloth=True, living_shaders=True, smoke_blending="alpha", geometry_packs=0,
                            gi_bounces=self._gi_bounces, scale=scale,
                            scene_format="RGBA16Float" if pixel == 8 else "RGBA8",
                            output_format="RGB16Float" if hdr else f"RGB{bit_depth}", tone_map="linear HDR" if hdr else tone_map,
                            shadow_size=shadow_size, geometry_uploads=0, geometry_reuses=0,
                            base_target_estimate=targets,
                            **{k: info[k] for k in ("GL_VENDOR", "GL_RENDERER", "GL_VERSION",
                                                    "GL_MAX_TEXTURE_SIZE", "GL_MAX_SAMPLES")})
        if ray:
            self._device.update(ray_depth=ray_depth, bounces=bounces, bvh_builds=0,
                                secondary_materials="base mesh without shader deformation or textures")
        if self._linear:
            self._device.update(lighting=lighting, lighting_method="GLSL BVH" if ray else "screen space" if self._screen else "raster",
                                diffuse_rays=self._rays, denoise=self._denoise, exposure=exposure, scene_format="RGBA16Float",
                                subframes=subframes, aperture_mm=aperture, focus_m=focus or "target",
                                bloom=self._bloom, detail=detail, ray_pass_frames=0)

    def _make_screen_targets(self):
        ctx, size = self.ctx, self._size

        def texture(components=4, dtype="f2"):
            t = self._keep(ctx.texture(size, components, dtype=dtype))
            t.filter = gl.NEAREST, gl.NEAREST
            t.repeat_x = t.repeat_y = False
            return t

        self.depth = self._depth(size)
        self.direct, self.ambient, self.normals, self.material, self.mirror_term, self.hook, self.lean = (
            texture() for _ in range(7))
        self.camera_target = self._keep(ctx.framebuffer(
            [self.direct, self.ambient, self.normals, self.material, self.mirror_term, self.hook, self.lean], self.depth))
        self.resolved = None
        self.occlusion, self.reflections, self.bounce = texture(4, "f1"), texture(), texture()
        self.lit, self.behind = texture(), texture()
        self.sky_panorama = self._keep(ctx.texture((1024, 512), 4, dtype="f2"))
        self.sky_panorama.repeat_x, self.sky_panorama.repeat_y = True, False
        self.sky_panorama.build_mipmaps()
        self.sky_panorama.filter = gl.LINEAR_MIPMAP_LINEAR, gl.LINEAR
        self.sky_target = self._keep(ctx.framebuffer([self.sky_panorama]))
        for t in (self.lit, self.behind):
            t.build_mipmaps()
            t.filter = gl.LINEAR_MIPMAP_LINEAR, gl.LINEAR
        self.behind_target = self._keep(ctx.framebuffer([self.behind]))
        light_targets = [self.lit]
        if not self._ray:
            self.opaque_depth = texture(1, "f4")
            light_targets.append(self.opaque_depth)
        self.screen_targets = {name: self._keep(ctx.framebuffer(light_targets if name == "light" else [t])) for name, t in
                               (("light", self.lit), ("ao", self.occlusion), ("ssr", self.reflections), ("gi", self.bounce),
                                ("compose", self.color))}
        units = dict(depthMap=5, directMap=6, ambientMap=7, normalMap=8, materialMap=9, mirrorMap=10,
                     occlusionMap=11, reflectionMap=12, bounceMap=13, litMap=14, skyMap=15, hookMap=4, leanMap=3, behindMap=2,
                     opaqueDepthMap=23)
        if not self._ray:
            self.wavelet = texture()
            self.wavelet_target = self._keep(ctx.framebuffer([self.wavelet]))
            for uniform, unit_ in (("sourceMap", 22), ("depthMap", 5), ("normalMap", 8)):
                _set(self.programs["wavelet"], uniform, unit_)
        _set(self.programs["compose"], "denoiseStrength", self._denoise)
        for name in SCREEN:
            for uniform, unit_ in units.items():
                _set(self.programs[name], uniform, unit_)

    def _keep(self, resource):
        self._resources.callback(resource.release)
        return resource

    def _depth(self, size, samples=0):
        depth = self._keep(self.ctx.depth_texture(size, samples=samples))
        if not samples:
            depth.compare_func = ""
            depth.filter = gl.NEAREST, gl.NEAREST
            depth.repeat_x = depth.repeat_y = False
        return depth

    def _program(self, name, vertex=None, fragment=None):
        """One pass's program. "surface paint" is the surface with a picture on it, built when a scene has one."""
        if name not in self.programs:
            if vertex is None:
                vertex, fragment = (PROGRAMS | EXTRA)[name.split()[0]]
            defines = self._defines | dict(ASHEN_PAINT="paint" in name, ASHEN_MANY=name == "air" and self._samples > 1)
            texts = stage_source(self._parts, vertex, defines), stage_source(self._parts, fragment, defines)
            try:
                program = self.ctx.program(vertex_shader=texts[0], fragment_shader=texts[1])
            except gl.Error as exc:
                stage = fragment if "FRAGMENT" in str(exc).upper() else vertex
                raise RuntimeError(_explain(exc, texts[1] if stage == fragment else texts[0], stage)) from None
            self.programs[name] = self._keep(program)
            if program.get("CoreView", None) is not None:
                program["CoreView"].binding = 0
            if self._ray:
                _set(program, "treeMap", 21)
                _set(program, "rayDepth", self._ray_depth)
                _set(program, "diffuseDepth", self._bounces)
            if vertex != "screen.vert" or name == "air":
                for uniform, unit_ in UNITS.items():
                    _set(program, uniform, unit_)
                _set(program, "coverage_", self._samples)
        return self.programs[name]

    @property
    def width(self):
        return self._output_size[0]

    @property
    def height(self):
        return self._output_size[1]

    @property
    def device(self):
        return self._device.copy()

    def _make_current(self):
        # A film fade keeps two renderers alive on one thread. A second
        # renderer or a capabilities probe can change the current context.
        if self.ctx is None:
            raise RuntimeError("This renderer is closed")
        # glcontext's enter operation makes this standalone context current.
        # Leave it bound until the next renderer takes over or close unbinds
        # it so callers can read intermediate textures after drawing.
        self.ctx.__enter__()

    def close(self):
        with self._lock:
            ctx = self.ctx
            if ctx is None:
                return
            try:
                with ctx:
                    self._resources.close()
                    for _, texture in self._paints.values():
                        texture.release()
                    self._paints.clear()
            finally:
                self.ctx = None
                ctx.release()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def _mirror_target(self):
        if self._mirror is None:
            size = (max(1, self.width // 2), max(1, self.height // 2))
            texture = self._keep(self.ctx.texture(size, 4, dtype=self._scene_dtype))
            texture.repeat_x = texture.repeat_y = False
            depth = self._keep(self.ctx.depth_renderbuffer(size))
            self._mirror = texture, self._keep(self.ctx.framebuffer([texture], depth))
        return self._mirror

    def _seen_target(self):
        """The picture and its depth, for what looks at it while more is drawn."""
        if self._seen is None:
            texture = self._keep(self.ctx.texture(self._size, 4, dtype=self._scene_dtype))
            texture.repeat_x = texture.repeat_y = False
            depth = self._depth(self._size)
            self._seen = texture, depth, self._keep(self.ctx.framebuffer([texture], depth)), self._keep(self.ctx.framebuffer([self.color]))
        return self._seen

    def render(self, scene: Scene, camera: Camera, *, shadows=True):
        return self.still(scene, camera, shadows=shadows)()

    def still(self, scene, camera, *, shadows=True):
        """Start a frame of one frozen pose. With subframes only the camera sample changes."""
        with self._lock:
            self._make_current()
            geometry = self._geometry(scene, shadows)
            for i in range(self._subframes):
                result = self._sample(scene, camera, shadows, i, scene.surface_time, geometry)
            return lambda: result

    def expose(self, poses, frame_time, *, shadows=True):
        return self.submit(poses, frame_time, shadows=shadows)()

    def submit(self, poses, frame_time, *, shadows=True):
        """Draw one pose per subframe and return a function that gives the pixels."""
        with self._lock:
            self._make_current()
            it = iter(poses)
            for i in range(self._subframes):
                scene, camera = next(it)
                result = self._sample(scene, camera, shadows, i, frame_time, self._geometry(scene, shadows))
            return lambda: result

    def _geometry(self, scene, shadows):
        # Only immutable Studio geometry gets a token, as on the Mac. Every other
        # pose is packed again, and a frozen one stays on the GPU between subframes.
        stamp = getattr(scene, "_static_token", None)
        key = stamp, shadows
        if stamp is not None and self._geometry_key == key:
            return self._packed
        self._device["geometry_packs"] += 1
        vertices = flatten(scene, False, self._local, optics=True)[0]
        items = [(item, getattr(item, "count", 1)) for item in scene.objects]
        bases = [getattr(item.mesh, "rest", item.mesh) for item, _ in items]
        each = [len(mesh.corners if getattr(mesh, "corners", None) is not None else mesh.positions) for mesh in bases]
        # A part is one object, or one copy in a swarm.
        sizes = np.repeat(each, [n for _, n in items]).astype(int)
        owner = np.repeat(np.arange(len(items)), [n for _, n in items])[sizes > 0]
        sizes = sizes[sizes > 0]
        starts = np.cumsum(sizes) - sizes
        first = vertices[starts]
        clear = (np.where(first[:, 15] < 0, -1 - first[:, 15], first[:, 15]).astype(np.uint32) % 256) / 255
        paints, extra = [getattr(mesh, "paint", None) for mesh in bases], None
        if any(paints):
            extra = np.zeros((len(vertices), 3), "f4")
            for start, size, k in zip(starts, sizes, owner):
                if paints[k]:
                    mesh = bases[k]
                    extra[start:start+size] = mesh.wrap[mesh.corners] if mesh.corners is not None else mesh.wrap
        painted = np.array([bool(paints[k]) for k in owner], bool)
        smoke = first[:, 11] > 1.5
        glass = (clear > 0) & ~painted & ~smoke
        shiny = (first[:, 11] >= 0) & ((first[:, 10] > 0) | (first[:, 12] > 0) | self._anywhere) & ~glass & ~painted & ~smoke
        shiny |= np.array([bool(paints[k]) and paints[k].numbers[5] > 0 for k in owner], bool)
        # The later passes of the screen-space modes light what is behind glass, so it casts no shadow there.
        casts = (first[:, 15] >= 0) & shadows & ~(glass & (self._screen in (1, 2)))
        sun = spheres = None
        if casts.any():
            low, high = (f.reduceat(vertices[:, :3], starts) for f in (np.minimum, np.maximum))
            spheres = np.column_stack(((low + high) / 2, np.linalg.norm(high - low, axis=1) / 2)).astype(float)
            sun = _Sun(low[casts].min(axis=0), high[casts].max(axis=0), spheres * casts[:, None], sizes / 3 * casts)
        geometry = SimpleNamespace(vertices=vertices, extra=extra, starts=starts, sizes=sizes, casts=casts, glass=glass, shiny=shiny, smoke=smoke,
                                   paint=np.where(painted, owner, -1), paints=paints, spheres=spheres, sun=sun,
                                   shades=casts & (clear < .5))
        self._geometry_key, self._packed = key, geometry if stamp is not None else None
        return geometry

    def _sample(self, scene, camera, shadows, i, frame_time, geometry):
        if not np.isfinite([scene.ambient, scene.fog]).all() or min(scene.ambient, scene.fog) < 0:
            raise ValueError("ambient and fog must be finite and nonnegative")
        horizon = vector(scene.horizon, "horizon")
        zenith = vector(scene.zenith, "zenith")
        direction = unit(scene.sun.direction, "sun direction")
        color = vector(scene.sun.color, "sun color")
        vp = camera.matrix(self.width / self.height)
        eye = vector(camera.eye, "eye")
        total = self._subframes
        jitter = np.zeros(2)
        if total > 1:
            # The same centred patterns and thin-lens model as the Metal renderer.
            if total == 4:
                offset = ((-.375, -.125), (.125, -.375), (-.125, .375), (.375, .125))[i]
            else:
                offset = self._offsets[i]
            jitter = 2 * np.asarray(offset) / self._size
            # A named subject can open its own lens, independently for each pose.
            aperture = self._aperture or getattr(scene, "aperture_mm", 0)
            if not 0 <= aperture <= 150:
                raise ValueError("Expected a scene aperture between 0 and 150 mm")
            if i == 0:
                self._device["focus_samples_m"] = []
            self._device.update(aperture_mm=aperture, focus_m=self._focus or "target")
            if aperture:
                radius = .0005 * aperture * np.sqrt((i // 2 + .5) / ((total + 1) // 2))
                angle = (i // 2) * 2.3999632297 + (i % 2) * np.pi
                pupil = radius * np.array([np.cos(angle), np.sin(angle)])
                distance = focus_distance(self._focus, scene, camera, eye)
                self._device["focus_samples_m"].append(distance)
                self._device["focus_m"] = distance
                focal = np.linalg.norm(vp[:2, :3], axis=1)
                delta = (pupil / focal) @ vp[:2, :3]
                eye = eye + delta
                vp[:, 3] -= vp[:, :3] @ delta
                vp[:2] += np.outer(pupil * focal / distance, vp[3])
            vp[:2] -= np.outer(jitter, vp[3])
        reflection = scene.reflection_z is not None
        plane = float(scene.reflection_z) if reflection else 0.0
        if not np.isfinite([plane, scene.surface_time]).all():
            raise ValueError("reflection_z and surface_time must be finite")
        if self.ctx is None:
            raise RuntimeError("Renderer has been closed")
        lamps = np.asarray(getattr(scene, "lamps", ()), "f4").reshape(-1, 4, 4)
        if len(lamps) > LAMPS or not np.isfinite(lamps).all():
            raise ValueError(f"Use up to {LAMPS} lamps with finite settings")
        # Original Core scenes have no Studio surface attributes or light rig.
        # Preserve the rc6 response without suppressing Studio glass and hooks.
        original = (self._plain and not len(lamps) and not getattr(scene, "area_radius", 0)
                    and not getattr(scene, "air", 0) and not getattr(scene, "clouds", 0)
                    and not getattr(scene, "stars", 0) and all(type(getattr(o, "material", None)) is Material
                    and not hasattr(o.mesh, "surface") and not hasattr(o.mesh, "smoke")
                    and not getattr(o.mesh, "paint", None) for o in scene.objects))
        self._device["core_compatibility"] = original
        self._load(geometry)
        if self._ray:
            self._tree.use(21)
            for program in self.programs.values():
                _set(program, "nodeCount", self._nodes)
                _set(program, "sunRadius", float(np.tan(np.radians(getattr(scene,"softness",.27)))))
        light, levels = self._draw_sun(scene, camera, eye, geometry, i)
        area = *getattr(scene, "area_position", (0, 0, 0)), getattr(scene, "area_radius", 0)
        lamps, shade, shades = self._draw_lamps(lamps, area, geometry, i)

        def view(matrix, position, mirror_mode):
            # Same layout as CoreView in Core.metal and core.glsl, column-major matrices.
            values = np.zeros((VIEW_VECTORS, 4), "f4")
            values[22, :3] = len(lamps), getattr(scene, "air", 0), original
            values[23:27] = levels
            values[27:27+4*len(lamps)] = lamps.reshape(-1, 4)
            values[283:348], values[348] = shade, shades
            values[:4] = matrix.T
            values[4:8] = np.linalg.inv(matrix).T
            values[8:12] = light.T
            values[12:22] = [
                (*position, plane), (*direction, scene.sun.power), (*color, scene.ambient),
                (*horizon, scene.fog), (*zenith, scene.surface_time),
                (*self._size, geometry.sun is not None, mirror_mode),
                (getattr(scene, "clouds", 0), getattr(scene, "stars", 0), self._rays, self._exposure),
                (*jitter, i, total),
                (self._bloom, self._detail, frame_time, self._screen),
                area,
            ]
            return values

        main = view(vp, eye, int(reflection))
        reflected = None
        if reflection:
            flip = np.diag([1., 1., -1., 1.])
            flip[2, 3] = 2 * plane
            mirrored_eye = eye.copy()
            mirrored_eye[2] = 2 * plane - eye[2]
            reflected = view(vp @ flip, mirrored_eye, -1)
        return self._draw(geometry, main, reflected, i, total)

    def _load(self, geometry):
        """Put a pose on the GPU, once for all subframes that share it."""
        if self._loaded is geometry:
            self._device["geometry_reuses"] += 1
            return
        self._loaded = self._sunlit = self._lamplit = None
        self._uploads.close()
        ctx = self.ctx

        def own(obj):
            self._uploads.callback(obj.release)
            return obj

        remaining = self._budget
        if remaining is not None:
            remaining -= geometry.vertices.nbytes + (geometry.extra.nbytes if geometry.extra is not None else 0)
            if remaining < 0:
                raise ValueError("Geometry exceeds memory_mb")
        if self._ray:
            from .bvh import pack
            tree, self._nodes = pack(geometry.vertices, ctx.info["GL_MAX_TEXTURE_SIZE"], remaining)
            self._tree = own(ctx.texture(tree.shape[1::-1], 4, tree, dtype="f4"))
            self._tree.filter = gl.NEAREST, gl.NEAREST
            self._device["bvh_builds"] += 1
            self._device.update(bvh_nodes=self._nodes, bvh_bytes=tree.nbytes)
        self._device["geometry_uploads"] += 1
        old, self._paints = self._paints, {}
        for paint in filter(None, geometry.paints):
            if id(paint) not in self._paints:
                self._paints[id(paint)] = old.pop(id(paint), None) or (paint, self._picture(paint.pictures[0]))
        for _, texture in old.values():
            texture.release()
        self._vaos = {}
        if len(geometry.vertices):
            buffer = own(ctx.buffer(geometry.vertices))
            # GLSL can optimise out any input unused by the shot (e.g. tag
            # without a SURFACE hook). Keep its slot in the packed stride.
            layout, names = (VERTEX+LOCAL[0], ATTRIBUTES+LOCAL[1]) if self._local else (VERTEX, ATTRIBUTES)
            if geometry.glass.any():
                self._vaos["thick"] = own(ctx.vertex_array(self._program("thick"), [(buffer, layout, *names)], skip_errors=True))
            inputs = {"caster": [(buffer, "3f 64x" if self._local else "3f 52x", "point")], "surface": [(buffer, layout, *names)]}
            if geometry.smoke.any():
                inputs["smoke"] = inputs["surface"]
            wrap = [(own(ctx.buffer(geometry.extra)), "2f 4f1", "wrap", "ink")] if geometry.extra is not None else None
            for name, content in inputs.items():
                self._vaos[name] = own(ctx.vertex_array(self._program(name), content, skip_errors=True))
                if wrap and name != "smoke":
                    self._vaos[name+" paint"] = own(ctx.vertex_array(self._program(name+" paint"), content+wrap, skip_errors=True))
        self._loaded = geometry

    def _picture(self, rgba):
        texture = self.ctx.texture(rgba.shape[1::-1], 4, np.ascontiguousarray(rgba).tobytes(), internal_format=0x8C43)  # sRGB
        texture.build_mipmaps()
        texture.filter = gl.LINEAR_MIPMAP_LINEAR, gl.LINEAR
        texture.anisotropy = min(8., self.ctx.max_anisotropy)
        return texture

    def _render(self, name, geometry, chosen, most=0, eligible=None):
        """Draw the chosen parts of a pose with the caster or the surface program."""
        if not chosen.any():
            return
        through = name != "surface"                      # only a cut-out casts anything but its outline
        for k in np.unique(geometry.paint[chosen]):
            paint = geometry.paints[k] if k >= 0 else None
            if paint is None or (through and not paint.veil):
                continue
            program = self._program(name+" paint")
            for uniform, at in (("paintColor", 0), ("paintMatter", 4), ("paintLight", 8)):
                _set(program, uniform, tuple(paint.numbers[at:at+4]))
            self._paints[id(paint)][1].use(UNITS["paintMap"])
            for first, count in _runs(chosen & (geometry.paint == k), geometry.starts, geometry.sizes):
                self._vaos[name+" paint"].render(vertices=count, first=first)
        plain = geometry.paint < 0
        if through and not plain.all():
            plain = plain | np.array([k >= 0 and not geometry.paints[k].veil for k in geometry.paint])
        for first, count in _runs(chosen & plain, geometry.starts, geometry.sizes, most, eligible):
            self._vaos[name].render(vertices=count, first=first)

    def _cast(self, geometry, eligible, visible, light, fit=(1, 1, 0, 0)):
        for name in ("caster", "caster paint"):
            if name in self.programs:
                self.programs[name]["light"].write(np.asarray(light, "f4").T.tobytes())
                self.programs[name]["fit"].value = tuple(map(float, fit))
        self._render("caster", geometry, eligible & visible, 0 if geometry.extra is not None else 48, eligible)

    def _draw_sun(self, scene, camera, eye, geometry, i):
        """The four maps of the sun, again and again through the exposure, each time from another
        point of its disc and another moment, as often as the size of the scene allows."""
        sun, total = geometry.sun, self._subframes
        if not i:
            self._sunlit, self._sun_parts = None, 0
        if sun is None:
            return np.eye(4), [(1, 1, 0, 0)]+[(0, 0, 2, 2)]*3
        fit = lambda *part: sun.fit(scene, eye, camera.target, camera.fov, self.width/self.height, self._shadow, *part)
        if not self._sun_parts:
            near = fit()[2]
            work = float((sun.triangles*(1+(near >> 1 & 1)+(near >> 2 & 1)+(near >> 3 & 1))).sum())
            self._sun_parts = int(np.clip(self._work/max(1., work), 1, total))
        part = i*self._sun_parts//total
        if self._sunlit != (part, id(geometry)):
            self._light = fit(part, self._sun_parts)
            self._sunlit, (light, levels, within) = (part, id(geometry)), self._light
            ctx, size = self.ctx, self._shadow
            ctx.enable_only(gl.DEPTH_TEST)
            ctx.depth_func = "<"
            self.shadow_target.use()
            self.shadow_target.clear(0, 0, 0, 0, depth=1)
            for k, level in enumerate(levels):
                if not k or level[0]:
                    ctx.viewport = size*(k & 1), size*(k >> 1), size, size
                    self._cast(geometry, geometry.casts, (within >> k & 1) > 0, light, level)
        return self._light[:2]

    def _draw_lamps(self, lamps, area, geometry, i):
        """What the lamps and the area light see. Returns the lamps to light this sample with, where
        each looked from and how to read its maps.

        A spotlight takes one map and any other lamp six. When a scene has more than fit, they take
        turns through the exposure, each time brighter by as much. Lamps past that cast no shadow."""
        shade, total = np.zeros((LAMPS+1, 4), "f4"), self._subframes
        shade[:, 3] = -1
        none = ROW, 0, 1, 2
        if geometry.sun is None or not (len(lamps) or area[3] > 0):
            return lamps, shade, none
        maps = np.where(lamps[:, 3, 3] >= .5, 1, 6)
        if not i or self._turns[0] != len(lamps):
            room, sets, left = ROW*ROWS-6*(area[3] > 0), [[]], []
            for k in np.argsort(-lamps[:, 2, :3].max(axis=1), kind="stable"):
                if sum(maps[sets[-1]])+maps[k] > room:
                    if len(sets) == max(1, total//4):
                        left.append(k)
                        continue
                    sets.append([])
                sets[-1].append(k)
            work = 1.5*geometry.sizes[geometry.shades].sum()/3*max(1, len(lamps)/len(sets)+(area[3] > 0))
            self._turns = len(lamps), sets, left, int(np.clip(self._work/max(1., work), len(sets), total))
        _, sets, left, parts = self._turns
        part = i*parts//total
        turn = part % len(sets)
        mine = sorted(sets[turn])
        share = total/sum(j*parts//total % len(sets) == turn for j in range(total))
        lamps, maps = lamps[mine+left].copy(), maps[mine]
        lamps[:len(mine), 2, :3] *= share
        # Each look comes from another point of the lamp. What lies between them is softened.
        looks = len(range(turn, parts, len(sets)))
        at = part//len(sets)
        u, v, w = ((at+1)*np.array([.7548777, .5698403, .6180340])+.5) % 1 if looks > 1 else (.5, 0, 0)
        z = 2*w-1
        ball = np.array([np.sqrt(1-z*z)*np.cos(6.2831853*v), np.sqrt(1-z*z)*np.sin(6.2831853*v), z])*(u*looks % 1)**(1/3)*.9*(looks > 1)
        views, first = [], 0
        for k in (*range(len(mine)), *([LAMPS] if area[3] > 0 else [])):
            if k == LAMPS:
                point, aim, size = np.array(area[:3])+ball*area[3], None, 6
            else:
                point = lamps[k, 0, :3]+(lamps[k, 1, :3]-lamps[k, 0, :3])*u+ball*lamps[k, 0, 3]
                aim, size = (lamps[k, 3] if maps[k] == 1 else None), maps[k]
            shade[k] = *point, first
            ways = [(aim[:3].astype(float), 1.04*np.sqrt(1-aim[3]**2)/aim[3])] if aim is not None else \
                   [(np.eye(3)[a]*side, 1.06) for a in range(3) for side in (1, -1)]
            views += [(first+j, point.astype(float), *way) for j, way in enumerate(ways)]
            first += size
        spheres, near = geometry.spheres, .02
        points = [p for j, p, *_ in views]
        far = 1.01*max(1., max(float((np.linalg.norm(spheres[geometry.shades, :3]-p, axis=1)+spheres[geometry.shades, 3]).max(initial=1)) for p in points)) if points else 1.
        shades = ROW, 1/np.sqrt(looks), near, far
        now = part, id(geometry), lamps.tobytes(), area
        if self._lamplit != now:
            self._lamplit = now
            if not hasattr(self, "lamp_target"):
                self.lamp_maps = self._depth((ROW*self._lamp_side, ROWS*self._lamp_side))
                self.lamp_target = self._keep(self.ctx.framebuffer([], self.lamp_maps))
            ctx, side = self.ctx, self._lamp_side
            ctx.enable_only(gl.DEPTH_TEST)
            ctx.depth_func = "<"
            self.lamp_target.use()
            self.lamp_target.clear(depth=1)
            for j, point, way, wide in views:
                right, up = _axes(way)
                light = np.zeros((4, 4))
                light[:3, :3] = right/wide, up/wide, way*(far+near)/(far-near)
                light[3, :3] = way
                light[:, 3] = -light[:, :3] @ point
                light[2, 3] -= 2*far*near/(far-near)
                to, reach = spheres[:, :3]-point, spheres[:, 3]
                deep = to @ way
                inside = (deep > near-reach) & (np.maximum(abs(to @ right), abs(to @ up))-wide*deep < reach*np.sqrt(1+wide*wide))
                ctx.viewport = side*(j % ROW), side*(j//ROW), side, side
                self._cast(geometry, geometry.shades, inside, light)
        return lamps, shade, shades

    def _draw(self, geometry, main, reflected, i, total):
        ctx, programs = self.ctx, self.programs
        self.view_buffer.bind_to_uniform_block(0)
        ctx.enable_only(gl.DEPTH_TEST)
        ctx.depth_func = "<"
        self.shadow.use(0)
        self.slopes.use(1)
        if hasattr(self, "lamp_maps"):
            self.lamp_maps.use(UNITS["lampMap"])
        behind = ~(geometry.glass | geometry.smoke)

        def draw_view(target, size, values, mirror, chosen, *, seen=0, fresh=True):
            target.use()
            self.view_buffer.write(values.tobytes())
            for name in ("sky", "surface", "surface paint"):
                if name in programs:
                    _set(programs[name], "targetSize", size)
                    _set(programs[name], "seen", seen)
            if fresh:
                target.clear(0, 0, 0, 0, depth=1)
                ctx.disable(gl.DEPTH_TEST)
                self.empty.render(vertices=3)
            ctx.enable(gl.DEPTH_TEST)
            mirror.use(2)
            self._render("surface", geometry, chosen)

        mirrored = self.dummy
        if reflected is not None:
            texture, target = self._mirror_target()
            draw_view(target, texture.size, reflected, self.dummy, np.ones(len(behind), bool))
            mirrored = texture
        # Built-in cloudless panoramas depend on the sun, sky colours, stars and sample count.
        # Clouds and custom hooks can also depend on the camera, time or sample index.
        sky_key = None
        if self._screen and self._cache_sky and main[18, 0] == 0:
            sky_key = (main[13:16].tobytes(), main[16, :3].tobytes(), main[18, 1], main[19, 3])
        if self._screen and (sky_key is None or self._sky_key != sky_key):
            self.sky_target.use()
            _set(programs["sky"], "targetSize", self.sky_panorama.size)
            _set(programs["sky"], "panorama", 1)
            self.view_buffer.write(main.tobytes())
            ctx.disable(gl.DEPTH_TEST)
            self.empty.render(vertices=3)
            _set(programs["sky"], "panorama", 0)
            self.sky_panorama.build_mipmaps()
            self._sky_key = sky_key
        draw_view(self.camera_target, self._size, main, mirrored, behind)
        looking = geometry.glass | geometry.shiny
        if geometry.glass.any():
            if not hasattr(self, "thick_target"):
                self.thick = self._keep(ctx.texture(self._size, 2, dtype="f4"))
                self.thick_target = self._keep(ctx.framebuffer([self.thick]))
            self.thick_target.use()
            self.thick_target.clear()
            self.view_buffer.write(main.tobytes())
            ctx.enable_only(gl.BLEND)
            ctx.blend_func = gl.ONE, gl.ONE
            self._render("thick", geometry, geometry.glass)
            ctx.enable_only(gl.DEPTH_TEST)
            self.thick.use(UNITS["thickMap"])
        if not self._screen and not main[22, 2] and looking.any():
            picture, depth, target, _ = self._seen_target()
            ctx.copy_framebuffer(target, self.camera_target)
            picture.build_mipmaps()
            picture.filter = gl.LINEAR_MIPMAP_LINEAR, gl.LINEAR
            picture.use(UNITS["litMap"])
            depth.use(UNITS["depthMap"])
            ctx.depth_func = "<="
            draw_view(self.camera_target, self._size, main, mirrored, looking, seen=1, fresh=False)
            ctx.depth_func = "<"
        if not self._screen and geometry.smoke.any():
            self._draw_smoke(geometry)
        if self.resolved is not None:
            ctx.copy_framebuffer(self.resolved, self.camera_target)
        ctx.disable(gl.DEPTH_TEST)
        if self._screen:
            self._screen_passes(["light", "ao", "ssr"] + (["gi"] if self._screen >= 2 else []) + ["compose"])
            if geometry.glass.any():
                ctx.copy_framebuffer(self.behind_target, self.screen_targets["compose"])
                self.behind.build_mipmaps()
                draw_view(self.camera_target, self._size, main, mirrored, geometry.glass, fresh=False)
                ctx.disable(gl.DEPTH_TEST)
                if not self._ray:
                    self.opaque_depth.use(23)
                self.behind.use(2)
                self._screen_passes(["ssr", "compose"], glass=1)
            if geometry.smoke.any():
                self._draw_smoke(geometry)
            if len(geometry.vertices) and i + 1 == total:
                # Studio reads this to warn when lighting passes had no geometry.
                self._device["ray_pass_frames"] += 1
        if main[22, 1] > 0:
            picture, _, target, finished = self._seen_target()
            ctx.copy_framebuffer(target, finished)
            if "air" not in programs:
                self.vaos["air"] = self._keep(ctx.vertex_array(self._program("air"), []))
            picture.use(UNITS["litMap"])
            self.depth.use(UNITS["depthMap"])
            finished.use()
            self.vaos["air"].render(vertices=3)
        image = self.color
        if self._linear:
            self.mean_target.use()
            if i == 0:
                self.mean_target.clear(0, 0, 0, 0)
            ctx.enable(gl.BLEND)
            ctx.blend_func = gl.ONE, gl.ONE
            self.color.use(3)
            self.vaos["integrate"].render(vertices=3)
            ctx.disable(gl.BLEND)
            image = self.mean
        if i + 1 < total:
            return None
        if self._upscale:
            self.upscaled_target.use()
            image.use(3)
            self.vaos["upscale"].render(vertices=3)
            image = self.upscaled
            main[17, :2] = self._output_size
            self.view_buffer.write(main.tobytes())
        if self._linear:
            self.glow_target.use()
            image.use(3)
            self.vaos["highlights"].render(vertices=3)
            self.glow.build_mipmaps()
            self.glow.filter = gl.LINEAR_MIPMAP_LINEAR, gl.LINEAR
            self.glow.use(4)
        self.output.use()
        image.use(3)
        self.post_vao.render(vertices=3)
        raw = self.output.read(components=3, alignment=1, dtype=self._output_type)
        dtype = {"f1": np.uint8, "f2": np.float16, "u2": np.uint16}[self._output_type]
        image = np.frombuffer(raw, dtype).reshape(self.height, self.width, 3)[::-1]
        return image.copy()

    def _draw_smoke(self, geometry):
        # Blend after opaque lighting so puffs never occlude geometry in the G-buffer.
        ctx = self.ctx
        if self._screen:
            self.screen_targets["compose"].use()
            self.depth.use(UNITS["depthMap"])
            ctx.enable_only(gl.BLEND)
        else:
            self.camera_target.use()
            self.camera_target.depth_mask = False
            ctx.enable_only(gl.DEPTH_TEST | gl.BLEND)
        ctx.blend_func = gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA, gl.ZERO, gl.ONE
        try:
            self._render("smoke", geometry, geometry.smoke)
        finally:
            self.camera_target.depth_mask = True
            ctx.disable(gl.BLEND)

    def _filter_pass(self, name):
        program = self.programs["wavelet"]
        mode = ("ao", "ssr", "gi").index(name)
        _set(program, "mode", mode)
        source = (self.occlusion, self.reflections, self.bounce)[mode]
        for step, image, target in ((1, source, self.wavelet_target), (2, self.wavelet, self.screen_targets[name])):
            _set(program, "stepSize", step)
            image.use(22)
            target.use()
            self.vaos["wavelet"].render(vertices=3)

    def _screen_passes(self, steps, glass=0):
        ctx = self.ctx
        for unit_, t in ((5, self.depth), (6, self.direct), (7, self.ambient), (8, self.normals),
                         (9, self.material), (10, self.mirror_term), (4, self.hook), (3, self.lean)):
            t.use(unit_)
        self.sky_panorama.use(15)
        if self._gi_bounces == 2 and not self._ray and not glass:
            steps = steps[:-1] + ["relight", "ssr", "gi", "compose"]
        for step in steps:
            name = "light" if step == "relight" else step
            if name == "light":
                _set(self.programs[name], "useIndirect", int(step == "relight"))
            _set(self.programs[name], "glass", glass)
            if name == "ao":
                self.lit.build_mipmaps()
                self.lit.use(14)
            if step in ("compose", "relight"):
                for unit_, t in ((11, self.occlusion), (12, self.reflections), (13, self.bounce)):
                    t.use(unit_)
            target = self.screen_targets[name]
            target.use()
            self.vaos[name].render(vertices=3)
            if step == "relight":
                self.lit.build_mipmaps()
                self.lit.use(14)
            if not self._ray and not glass and name in ("ao", "ssr", "gi"):
                self._filter_pass(name)
