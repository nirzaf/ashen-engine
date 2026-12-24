"""Headless OpenGL port of the Ashen Core Metal renderer (mac/ashen_core/renderer.py).

Copyright 2026 Nick, Apache-2.0. See Ashen Core/NOTICE and LICENSE.txt.
Draws the same passes as the Mac: a sun or area-light shadow map with caster
slopes, an optional half-size mirror view, the camera view (with living skin/
eye/hair/cloth shaders, two-stage screen-space glass refraction with chromatic
dispersion and TIR, smooth alpha-blended volumetric smoke), screen-space
lighting with a 2-pass edge-stopping a-trous denoiser and optional 2-bounce GI
relight, GPU edge-adaptive Lanczos-2 spatial upscaling, and a final per-pixel
pass with POST hook, film bloom, detail, optional ST 2084 PQ HDR10 encoding and
triangular dither.
"""
from contextlib import ExitStack
from hashlib import sha256
from itertools import product
from pathlib import Path
import re
from threading import RLock

import moderngl as gl
import numpy as np

from studio.flatten import flatten
from .scene import Camera, Scene, unit, vector, view_matrix

SOURCE = Path(__file__).resolve().parents[2] / "core.glsl"
PROGRAMS = {"caster": ("caster.vert", "caster.frag"), "sky": ("screen.vert", "sky.frag"),
            "surface": ("surface.vert", "surface.frag"), "post": ("screen.vert", "post.frag")}
FILM = {"integrate": ("screen.vert", "integrate.frag"), "highlights": ("screen.vert", "highlights.frag"),
        "smoke": ("surface.vert", "smoke.frag")}
UPSCALE = {"upscale": ("screen.vert", "upscale.frag")}
SCREEN = {"light": ("screen.vert", "light.frag"), "ao": ("screen.vert", "ao.frag"), "ssr": ("screen.vert", "ssr.frag"),
          "gi": ("screen.vert", "gi.frag"), "denoise": ("screen.vert", "denoise.frag"),
          "compose": ("screen.vert", "compose.frag")}
TRACED = {"ssr.frag", "gi.frag"}  # these also take the shared "trace" section
VIEW_VECTORS = 71  # 3 matrices + 11 vec4 + 16 CoreLamp (3 vec4 each)
VERTEX = "3f 3f 3f 3f 1f 1f 1f"
ATTRIBUTES = ("point", "normal", "albedo", "finish", "reflection", "emission", "tag")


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
    missing = {"prelude", "fragment"} | {s for pair in PROGRAMS.values() for s in pair}
    if "screen" in kind:
        missing |= {"trace"} | {s for pair in SCREEN.values() for s in pair}
    if "film" in kind:
        missing |= {s for pair in FILM.values() for s in pair}
    if "upscale" in kind:
        missing |= {s for pair in UPSCALE.values() for s in pair}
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
    if stage in TRACED:
        text += parts["trace"]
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


def _sun_matrix(positions, direction):
    if positions is None:
        return np.eye(4)
    low, high = positions.min(axis=0), positions.max(axis=0)
    centre = (low + high) / 2
    span = max(float(np.linalg.norm(high - low)), 1.0)
    view = view_matrix(centre + direction * (span + 1), centre)
    corners = np.array(list(product(*zip(low, high))))
    light_space = corners @ view[:3, :3].T + view[:3, 3]
    lower, upper = light_space.min(0), light_space.max(0)
    pad = max(.12, span * .025)
    lower -= pad
    upper += pad
    proj = np.eye(4)
    proj[0, 0], proj[1, 1], proj[2, 2] = np.array([2., 2., -2.]) / (upper - lower)
    proj[:3, 3] = -(upper + lower) / (upper - lower) * np.array([1, 1, -1])
    return proj @ view


def capabilities():
    """Query the same OpenGL context used for rendering without allocating targets."""
    context = gl.create_standalone_context(require=410)
    try:
        return dict(device=context.info["GL_RENDERER"], backend="OpenGL",
                    samples=[n for n in (1, 2, 4) if n == 1 or n <= context.max_samples])
    finally:
        context.release()


class Renderer:
    """Offscreen OpenGL renderer. Returns top-down RGB8 (uint8) or RGB16 (uint16)."""

    def __init__(self, width=1280, height=720, shadow_size=1536, samples=4, *, source=None,
                 lighting="raster", gi_samples=8, scale="native", hdr=False, exposure=0,
                 subframes=1, aperture=0, focus=None, bloom=None, detail=0, bit_depth=8):
        if not all(isinstance(n, int) and 0 < n <= 16384 for n in (width, height, shadow_size)):
            raise ValueError("Dimensions and shadow size must be integers from 1 to 16384")
        if not isinstance(samples, int) or samples not in (1, 2, 4):
            raise ValueError("Expected 1, 2 or 4 samples")
        if lighting not in ("raster", "reflections", "gi"):
            raise ValueError("Use lighting raster, reflections or gi")
        if scale not in ("native", "quality", "performance"):
            raise ValueError("Use scale native, quality or performance")
        if bit_depth not in (8, 16):
            raise ValueError("bit_depth must be 8 or 16")
        if hdr and (width % 2 or height % 2):
            raise ValueError("HDR video requires even dimensions")
        if type(gi_samples) != int or not 1 <= gi_samples <= 64 or not -6 <= exposure <= 6:
            raise ValueError("Use 1 to 64 diffuse samples and exposure from -6 to 6")
        if type(subframes) != int or not 1 <= subframes <= 32 or not 0 <= aperture <= 150:
            raise ValueError("Use 1–32 subframes and a lens opening from 0 to 150 mm")
        if (aperture and subframes < 2) or (focus is not None and (not aperture or not .001 <= focus <= 10000)):
            raise ValueError("Lens focus requires a positive aperture and multiple subframes")
        if not 0 <= detail <= 1 or (bloom is not None and not 0 <= bloom <= 1):
            raise ValueError("Bloom and detail must be in [0,1]")
        factor = {"native": 1.0, "quality": 0.75, "performance": 0.5}[scale]
        self._size = (width, height)
        self._internal = tuple(max(1, round(n * factor)) for n in (width, height))
        self._upscale = (self._internal != self._size)
        self._scale = scale
        self._hdr = bool(hdr)
        self._bit_depth = 16 if self._hdr else bit_depth
        self._screen = {"raster": 0, "reflections": 1, "gi": 2}[lighting]
        # Screen-space passes read one depth and normal per pixel. The subframe
        # jitter does the antialiasing there, as on Metal with ray tracing.
        self._samples = 1 if self._screen else samples
        self._rays = gi_samples if lighting == "gi" else 0
        self._gi_bounces = 2 if (self._screen >= 2 and self._rays >= 8) else (1 if self._screen >= 2 else 0)
        self._exposure = 2.0 ** exposure
        self._subframes, self._aperture, self._focus = subframes, aperture, focus
        rank = np.arange(subframes)
        order = lambda step: np.argsort(np.argsort((rank * step) % 1))
        self._offsets = (np.column_stack((order(.754877666), order(.569840291))) + .5) / subframes - .5
        self._bloom, self._detail = bloom or 0, detail
        self._film = subframes > 1 or bloom is not None or detail > 0
        self._linear = self._film or exposure != 0 or bool(self._screen) or self._hdr or self._upscale
        self._lock = RLock()
        self._resources = ExitStack()
        self._mirror = None
        self._gpu_cache = None
        self._geom_key = None
        self._cached_geom = None
        self._shadow_key = None
        self._sky_key = None
        if source is None:
            source = SOURCE.read_bytes()
        source_bytes = source.encode() if isinstance(source, str) else source
        self.shader_sha256 = sha256(source_bytes).hexdigest()
        self._has_move = b"// MOVE from the shot" in source_bytes
        defines = dict(
            ASHEN_LINEAR=self._linear,
            ASHEN_FILM=self._film,
            ASHEN_SCREEN=bool(self._screen),
            ASHEN_PQ=self._hdr,
            ASHEN_16BIT=(self._bit_depth == 16),
        )
        programs = dict(PROGRAMS)
        if self._linear:
            programs.update(FILM)
        if self._screen:
            programs.update(SCREEN)
        if self._upscale:
            programs.update(UPSCALE)
        kind = (
            (("film",) if self._linear else ())
            + (("screen",) if self._screen else ())
            + (("upscale",) if self._upscale else ())
        )
        scene_dtype = "f2" if self._linear else "f1"
        iw, ih = self._internal
        try:
            self.ctx = self._keep(gl.create_standalone_context(require=410))
            ctx = self.ctx
            limit = ctx.info["GL_MAX_TEXTURE_SIZE"]
            if max(width, height, shadow_size) > limit:
                raise ValueError(f"This OpenGL device allows targets up to {limit} pixels")
            # Bump shadow map resolution for production full-HD+ screen-space lighting.
            if self._screen and shadow_size >= 2048 and max(width, height) >= 1920:
                shadow_size = min(max(shadow_size, 3072), limit)
            if self._samples > 1 and self._samples > ctx.max_samples:
                raise ValueError(f"This OpenGL device allows at most {ctx.max_samples} samples")
            parts = sections(source_bytes, kind)
            self.programs = {}
            for name, (vertex, fragment) in programs.items():
                texts = stage_source(parts, vertex, defines), stage_source(parts, fragment, defines)
                try:
                    program = ctx.program(vertex_shader=texts[0], fragment_shader=texts[1])
                except gl.Error as exc:
                    stage = fragment if "FRAGMENT" in str(exc).upper() else vertex
                    raise RuntimeError(_explain(exc, texts[1] if stage == fragment else texts[0], stage)) from None
                self.programs[name] = self._keep(program)
                if program.get("CoreView", None) is not None:
                    program["CoreView"].binding = 0
            self._local = self.programs["surface"].get("local", None) is not None
            self.view_buffer = self._keep(ctx.buffer(reserve=VIEW_VECTORS * 16))
            self.empty = self._keep(ctx.vertex_array(self.programs["sky"], []))
            self.vaos = {name: self._keep(ctx.vertex_array(self.programs[name], []))
                         for name in self.programs if name not in ("caster", "surface", "sky", "smoke")}
            self.post_vao = self.vaos["post"]
            surface = self.programs["surface"]
            for name, unit_ in (("shadowMap", 0), ("slopeMap", 1), ("mirrorMap", 2)):
                _set(surface, name, unit_)
            for name in ("post", "integrate", "highlights", "upscale"):
                if name in self.programs:
                    _set(self.programs[name], "coreImage", 3)
            _set(self.programs["post"], "glowMap", 4)
            if "smoke" in self.programs and self._screen:
                _set(self.programs["smoke"], "opaqueDepthMap", 11)
            # Shadow depth plus the caster slope of the winning triangle.
            self.shadow = self._keep(ctx.depth_texture((shadow_size, shadow_size)))
            self.shadow.compare_func = ""
            self.shadow.filter = gl.NEAREST, gl.NEAREST
            self.slopes = self._keep(ctx.texture((shadow_size, shadow_size), 2, dtype="f2"))
            self.slopes.filter = gl.NEAREST, gl.NEAREST
            self.shadow_target = self._keep(ctx.framebuffer([self.slopes], self.shadow))
            # Camera colour at internal resolution, resolved to a texture.
            self._scene_dtype = scene_dtype
            self.color = self._keep(ctx.texture((iw, ih), 4, dtype=scene_dtype))
            self.color.filter = gl.NEAREST, gl.NEAREST
            if self._screen:
                self._make_screen_targets()
            else:
                n = self._samples
                depth = self._keep(ctx.depth_renderbuffer((iw, ih), samples=0 if n == 1 else n))
                if n == 1:
                    self.camera_target = self._keep(ctx.framebuffer([self.color], depth))
                    self.resolved = None
                else:
                    msaa = self._keep(ctx.renderbuffer((iw, ih), 4, samples=n, dtype=scene_dtype))
                    self.camera_target = self._keep(ctx.framebuffer([msaa], depth))
                    self.resolved = self._keep(ctx.framebuffer([self.color]))
            if self._linear:
                # Running mean of the subframes at internal resolution.
                self.mean = self._keep(ctx.texture((iw, ih), 4, dtype="f4"))
                self.mean.filter = gl.NEAREST, gl.NEAREST
                self.mean_target = self._keep(ctx.framebuffer([self.mean]))
                if self._upscale:
                    self.upscaled = self._keep(ctx.texture((width, height), 4, dtype="f4"))
                    self.upscaled.filter = gl.NEAREST, gl.NEAREST
                    self.upscaled_target = self._keep(ctx.framebuffer([self.upscaled]))
                half = (max(1, width // 2), max(1, height // 2))
                self.glow = self._keep(ctx.texture(half, 4, dtype="f2"))
                self.glow.repeat_x = self.glow.repeat_y = False
                self.glow_target = self._keep(ctx.framebuffer([self.glow]))
            if self._bit_depth == 16:
                self.output = self._keep(ctx.framebuffer([self._keep(ctx.renderbuffer((width, height), 4, dtype="f4"))]))
            else:
                self.output = self._keep(ctx.framebuffer([self._keep(ctx.renderbuffer((width, height), 4))]))
            self.dummy = self._keep(ctx.texture((1, 1), 4, bytes(4)))
        except BaseException:
            self._resources.close()
            raise
        info = ctx.info
        self._shadow_size = shadow_size
        self._device = dict(
            backend="OpenGL", name=info["GL_RENDERER"], samples=self._samples,
            shadow_size=shadow_size, hdr=self._hdr,
            pixel_format="RGB16-PQ" if self._hdr else ("RGB16" if self._bit_depth == 16 else "RGB8"),
            internal_size=list(self._internal), output_size=list(self._size),
            scaler="Edge-adaptive spatial" if self._upscale else "none",
            gi_bounces=self._gi_bounces,
            cloth=True, bring=True, sculpt=True,
            living_shaders=True, smoke_blending="alpha",
            max_lamps=16, geometry_packs=0, geometry_reuses=0,
            **{k: info[k] for k in ("GL_VENDOR", "GL_RENDERER", "GL_VERSION",
                                    "GL_MAX_TEXTURE_SIZE", "GL_MAX_SAMPLES")},
        )
        if self._linear:
            self._device.update(
                lighting=lighting,
                lighting_method="screen space" if self._screen else "raster",
                diffuse_rays=self._rays, exposure=exposure, scene_format="RGBA16Float",
                subframes=subframes, aperture_mm=aperture, focus_m=focus or "target",
                bloom=self._bloom, detail=detail, ray_pass_frames=0,
            )

    def _make_screen_targets(self):
        ctx, size = self.ctx, self._internal

        def texture(components=4, dtype="f2"):
            t = self._keep(ctx.texture(size, components, dtype=dtype))
            t.filter = gl.NEAREST, gl.NEAREST
            t.repeat_x = t.repeat_y = False
            return t

        self.depth = self._keep(ctx.depth_texture(size))
        self.depth.compare_func = ""
        self.depth.filter = gl.NEAREST, gl.NEAREST
        self.depth.repeat_x = self.depth.repeat_y = False
        self.direct, self.ambient, self.normals, self.material, self.mirror_term, self.hook = (
            texture() for _ in range(6))
        self.camera_target = self._keep(ctx.framebuffer(
            [self.direct, self.ambient, self.normals, self.material, self.mirror_term, self.hook], self.depth))
        self.smoke_target = self._keep(ctx.framebuffer([self.color], self.depth))
        self.resolved = None
        self.occlusion, self.reflections, self.bounce = texture(4, "f1"), texture(), texture()
        self.ao_tmp, self.ssr_tmp, self.gi_tmp = texture(4, "f1"), texture(), texture()
        self.lit = texture()
        self.opaque_depth = texture(1, "f4")
        self.sky_panorama = self._keep(ctx.texture((1024, 512), 4, dtype="f2"))
        self.sky_panorama.repeat_x, self.sky_panorama.repeat_y = True, False
        self.sky_panorama.build_mipmaps()
        self.sky_panorama.filter = gl.LINEAR_MIPMAP_LINEAR, gl.LINEAR
        self.sky_target = self._keep(ctx.framebuffer([self.sky_panorama]))
        self.lit.build_mipmaps()
        self.lit.filter = gl.LINEAR_MIPMAP_LINEAR, gl.LINEAR
        self.screen_targets = {
            "light": self._keep(ctx.framebuffer([self.lit, self.opaque_depth])),
            "ao": self._keep(ctx.framebuffer([self.occlusion])),
            "ssr": self._keep(ctx.framebuffer([self.reflections])),
            "gi": self._keep(ctx.framebuffer([self.bounce])),
            "compose": self._keep(ctx.framebuffer([self.color])),
            "ao_tmp": self._keep(ctx.framebuffer([self.ao_tmp])),
            "ssr_tmp": self._keep(ctx.framebuffer([self.ssr_tmp])),
            "gi_tmp": self._keep(ctx.framebuffer([self.gi_tmp])),
        }
        units = dict(
            sourceMap=3, hookMap=4, depthMap=5, directMap=6, ambientMap=7, normalMap=8,
            materialMap=9, mirrorMap=10, occlusionMap=11, reflectionMap=12, bounceMap=13,
            litMap=14, skyMap=15,
        )
        for name in SCREEN:
            for uniform, unit_ in units.items():
                _set(self.programs[name], uniform, unit_)
        _set(self.programs["light"], "useIndirect", 0)
        # Surface shader units for the transmissive glass pass (never overlap shadow/slope/planar mirror).
        surface = self.programs["surface"]
        for uniform, unit_ in (("opaqueDepthMap", 11), ("opaqueLitMap", 14), ("skyMap", 15)):
            _set(surface, uniform, unit_)
        _set(surface, "transmissivePass", 0)

    def _keep(self, resource):
        self._resources.callback(resource.release)
        return resource

    def _release_gpu_cache(self):
        if self._gpu_cache is not None:
            for obj in self._gpu_cache["owned"]:
                obj.release()
            self._gpu_cache = None

    @property
    def width(self):
        return self._size[0]

    @property
    def height(self):
        return self._size[1]

    @property
    def device(self):
        return self._device.copy()

    def close(self):
        with self._lock:
            self._release_gpu_cache()
            self._cached_geom = None
            self._geom_key = None
            self._shadow_key = None
            self._sky_key = None
            self._resources.close()
            self.ctx = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def _mirror_target(self):
        if self._mirror is None:
            size = (max(1, self._internal[0] // 2), max(1, self._internal[1] // 2))
            texture = self._keep(self.ctx.texture(size, 4, dtype=self._scene_dtype))
            texture.repeat_x = texture.repeat_y = False
            depth = self._keep(self.ctx.depth_renderbuffer(size))
            self._mirror = texture, self._keep(self.ctx.framebuffer([texture], depth))
        return self._mirror

    def render(self, scene: Scene, camera: Camera, *, shadows=True):
        return self.still(scene, camera, shadows=shadows)()

    def still(self, scene, camera, *, shadows=True):
        """Start a frame of one frozen pose. With subframes only the camera sample changes."""
        with self._lock:
            geometry = self._prepare(scene, shadows, still=True)
            for i in range(self._subframes):
                result = self._sample(scene, camera, shadows, i, scene.surface_time, geometry)
            return lambda: result

    def expose(self, poses, frame_time, *, shadows=True):
        return self.submit(poses, frame_time, shadows=shadows)()

    def submit(self, poses, frame_time, *, shadows=True):
        """Draw one pose per subframe and return a function that gives the pixels."""
        with self._lock:
            it = iter(poses)
            for i in range(self._subframes):
                scene, camera = next(it)
                result = self._sample(scene, camera, shadows, i, frame_time, self._prepare(scene, shadows, still=False))
            return lambda: result

    def _light_direction(self, scene, casters):
        area_radius = float(getattr(scene, "area_radius", 0))
        if area_radius > 0 and casters is not None and len(casters):
            centre = (casters.min(axis=0) + casters.max(axis=0)) * 0.5
            area_dir = np.asarray(getattr(scene, "area_position", (0, 0, 0)), float) - centre
            length = float(np.linalg.norm(area_dir))
            if length > 1e-6:
                return area_dir / length
        return unit(scene.sun.direction, "sun direction")

    def _prepare(self, scene, shadows, *, still):
        stamp = getattr(scene, "_static_token", None)
        sun_dir = tuple(scene.sun.direction)
        area_pos = tuple(getattr(scene, "area_position", (0, 0, 0)))
        area_rad = float(getattr(scene, "area_radius", 0))
        key = (stamp, shadows, sun_dir, area_pos, area_rad) if stamp is not None else None
        if key is not None and self._geom_key == key and self._cached_geom is not None:
            self._device["geometry_reuses"] += 1
            return self._cached_geom
        vertices, casters = flatten(scene, shadows, self._local, figures=self._linear,
                                    optics=self._linear, smoke=self._linear)
        light_dir = self._light_direction(scene, casters)
        light = _sun_matrix(casters, light_dir)
        gpu = self._upload_geometry(vertices, casters)
        geom = (gpu, light, key if key is not None else object())
        self._device["geometry_packs"] += 1
        self._geom_key = key
        self._cached_geom = geom if (stamp is not None or (still and self._subframes > 1)) else None
        self._shadow_key = None
        return geom

    def _upload_geometry(self, vertices, casters):
        self._release_gpu_cache()
        ctx, programs = self.ctx, self.programs
        owned = []

        def keep(obj):
            owned.append(obj)
            return obj

        caster_vao = None
        if casters is not None and len(casters):
            buf = keep(ctx.buffer(casters))
            caster_vao = keep(ctx.vertex_array(programs["caster"], [(buf, "3f", "point")]))

        opaque_vao = None
        trans_vao = None
        smoke_vao = None
        layout = VERTEX + (" 1f" if self._linear else "") + (" 3f" if self._local else "")
        names = ATTRIBUTES + (("optics",) if self._linear else ()) + (("local",) if self._local else ())
        if len(vertices):
            if self._linear:
                smoke_mask = vertices[:, 11] > 1.5
                smoke_verts = np.ascontiguousarray(vertices[smoke_mask]) if smoke_mask.any() else None
                solid = vertices[~smoke_mask] if smoke_mask.any() else vertices
            else:
                smoke_verts = None
                solid = vertices
            if self._screen and self._linear and len(solid):
                trans_mask = (solid[:, 15].astype(np.int32) & 255) > 0
                opaque = np.ascontiguousarray(solid[~trans_mask])
                trans = np.ascontiguousarray(solid[trans_mask])
            else:
                opaque = np.ascontiguousarray(solid) if len(solid) else None
                trans = None
            if opaque is not None and len(opaque):
                buf = keep(ctx.buffer(opaque))
                opaque_vao = keep(ctx.vertex_array(programs["surface"], [(buf, layout, *names)], skip_errors=True))
            if trans is not None and len(trans):
                buf = keep(ctx.buffer(trans))
                trans_vao = keep(ctx.vertex_array(programs["surface"], [(buf, layout, *names)], skip_errors=True))
            if smoke_verts is not None and len(smoke_verts) and "smoke" in programs:
                buf = keep(ctx.buffer(smoke_verts))
                smoke_vao = keep(ctx.vertex_array(programs["smoke"], [(buf, layout, *names)], skip_errors=True))

        self._gpu_cache = dict(
            owned=owned,
            caster_vao=caster_vao,
            opaque_vao=opaque_vao,
            trans_vao=trans_vao,
            smoke_vao=smoke_vao,
            has_vertices=len(vertices) > 0,
        )
        return self._gpu_cache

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
            jitter = 2 * np.asarray(offset) / self._internal
            if self._aperture:
                radius = .0005 * self._aperture * np.sqrt((i // 2 + .5) / ((total + 1) // 2))
                angle = (i // 2) * 2.3999632297 + (i % 2) * np.pi
                pupil = radius * np.array([np.cos(angle), np.sin(angle)])
                distance = self._focus or getattr(scene, "focus_m", None) or np.linalg.norm(np.asarray(camera.target) - eye)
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
        lamps = np.asarray(getattr(scene, "lamps", ()), "f4").reshape(-1, 3, 4)
        if len(lamps) > 16 or not np.isfinite(lamps).all():
            raise ValueError("Use up to 16 lamps with finite settings")
        area_pos = getattr(scene, "area_position", (0, 0, 0))
        area_rad = float(getattr(scene, "area_radius", 0))
        # Subtle soft sun penumbra in high/cinema/master screen-space modes.
        shadow_softness = 1.6 if (self._screen and area_rad <= 0) else 0.0
        gpu, light, geom_id = geometry
        iw, ih = self._internal

        def view(matrix, position, mirror_mode):
            # Matches CoreView in core.glsl and Core.metal (column-major matrices).
            values = np.zeros((VIEW_VECTORS, 4), "f4")
            values[:4] = matrix.T
            values[4:8] = np.linalg.inv(matrix).T
            values[8:12] = light.T
            values[12:23] = [
                (*position, plane), (*direction, scene.sun.power), (*color, scene.ambient),
                (*horizon, scene.fog), (*zenith, scene.surface_time),
                (iw, ih, gpu["caster_vao"] is not None, mirror_mode),
                (getattr(scene, "clouds", 0), getattr(scene, "stars", 0), self._rays, self._exposure),
                (*jitter, i, total),
                (self._bloom, self._detail, frame_time, self._screen),
                (*area_pos, area_rad),
                (len(lamps), shadow_softness, 0.0, 0.0),
            ]
            if len(lamps):
                values[23:23 + 3 * len(lamps)] = lamps.reshape(-1, 4)
            return values

        main = view(vp, eye, int(reflection))
        reflected = None
        if reflection:
            flip = np.diag([1., 1., -1., 1.])
            flip[2, 3] = 2 * plane
            mirrored_eye = eye.copy()
            mirrored_eye[2] = 2 * plane - eye[2]
            reflected = view(vp @ flip, mirrored_eye, -1)
        if self.ctx is None:
            raise RuntimeError("Renderer has been closed")
        shadow_key = (geom_id, scene.surface_time if self._has_move else 0.0)
        sky_key = (
            tuple(horizon), tuple(zenith), tuple(direction), scene.sun.power,
            tuple(color), getattr(scene, "clouds", 0), getattr(scene, "stars", 0),
            scene.surface_time,
        )
        return self._draw(gpu, main, reflected, i, total, shadow_key, sky_key)

    def _draw_smoke(self, smoke_vao):
        ctx = self.ctx
        if self._screen:
            self.opaque_depth.use(11)
        ctx.enable(gl.DEPTH_TEST | gl.BLEND)
        ctx.depth_mask = False
        ctx.blend_func = gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA
        smoke_vao.render()
        ctx.depth_mask = True
        ctx.disable(gl.BLEND)

    def _draw(self, gpu, main, reflected, i, total, shadow_key, sky_key):
        ctx, programs = self.ctx, self.programs
        self.view_buffer.bind_to_uniform_block(0)
        self.view_buffer.write(main.tobytes())
        ctx.enable_only(gl.DEPTH_TEST)
        ctx.depth_func = "<"
        if self._shadow_key != shadow_key:
            self.shadow_target.use()
            self.shadow_target.clear(0, 0, 0, 0, depth=1)
            if gpu["caster_vao"] is not None:
                gpu["caster_vao"].render()
            self._shadow_key = shadow_key
        self.shadow.use(0)
        self.slopes.use(1)

        opaque_vao = gpu["opaque_vao"]
        trans_vao = gpu["trans_vao"]
        smoke_vao = gpu["smoke_vao"]
        surface_prog = programs["surface"]

        def draw_view(target, size, values, mirror, draw_trans=False, draw_smoke=False):
            target.use()
            target.clear(0, 0, 0, 1 if target is not self.camera_target or not self._screen else 0, depth=1)
            self.view_buffer.write(values.tobytes())
            for name in ("sky", "surface"):
                _set(programs[name], "targetSize", size)
            ctx.disable(gl.DEPTH_TEST)
            self.empty.render(vertices=3)
            if opaque_vao is not None or (draw_trans and trans_vao is not None):
                ctx.enable(gl.DEPTH_TEST)
                mirror.use(2)
                if self._screen:
                    _set(surface_prog, "transmissivePass", 0)
                if opaque_vao is not None:
                    opaque_vao.render()
                if draw_trans and trans_vao is not None:
                    trans_vao.render()
            if draw_smoke and smoke_vao is not None:
                self._draw_smoke(smoke_vao)

        mirrored = self.dummy
        if reflected is not None:
            texture, target = self._mirror_target()
            draw_view(target, texture.size, reflected, self.dummy, draw_trans=True, draw_smoke=False)
            mirrored = texture
        if self._screen and self._sky_key != sky_key:
            # The sky all around the eye, for reflections and refraction fallbacks.
            self.sky_target.use()
            _set(programs["sky"], "targetSize", self.sky_panorama.size)
            _set(programs["sky"], "panorama", 1)
            self.view_buffer.write(main.tobytes())
            ctx.disable(gl.DEPTH_TEST)
            self.empty.render(vertices=3)
            _set(programs["sky"], "panorama", 0)
            self.sky_panorama.build_mipmaps()
            self._sky_key = sky_key
        draw_view(self.camera_target, self._internal, main, mirrored, draw_trans=False,
                  draw_smoke=(self._linear and not self._screen))
        if self._screen and trans_vao is not None:
            # Stage 1: build opaque lit mip chain + exact opaque depth for refraction.
            ctx.disable(gl.DEPTH_TEST)
            for unit_, t in ((5, self.depth), (6, self.direct), (7, self.ambient)):
                t.use(unit_)
            _set(programs["light"], "useIndirect", 0)
            self.screen_targets["light"].use()
            self.vaos["light"].render(vertices=3)
            self.lit.build_mipmaps()
            # Stage 2: render transmissive glass against the opaque depth & lit scene.
            self.camera_target.use()
            self.view_buffer.write(main.tobytes())
            _set(surface_prog, "targetSize", self._internal)
            _set(surface_prog, "transmissivePass", 1)
            self.shadow.use(0)
            self.slopes.use(1)
            mirrored.use(2)
            self.opaque_depth.use(11)
            self.lit.use(14)
            self.sky_panorama.use(15)
            ctx.enable(gl.DEPTH_TEST)
            trans_vao.render()
            _set(surface_prog, "transmissivePass", 0)
        if self.resolved is not None:
            ctx.copy_framebuffer(self.resolved, self.camera_target)
        ctx.disable(gl.DEPTH_TEST)
        if self._screen:
            self._screen_passes()
            if smoke_vao is not None:
                self.smoke_target.use()
                self.view_buffer.write(main.tobytes())
                self._draw_smoke(smoke_vao)
                ctx.disable(gl.DEPTH_TEST)
            if gpu["has_vertices"] and i + 1 == total:
                # Studio reads this to warn when lighting passes had no geometry.
                self._device["ray_pass_frames"] += 1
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
        if self._bit_depth == 16:
            raw = self.output.read(components=3, alignment=1, dtype="f4")
            arr = np.frombuffer(raw, np.float32).reshape(self.height, self.width, 3)[::-1]
            return np.rint(np.clip(arr, 0.0, 1.0) * 65535.0).astype(np.uint16)
        raw = self.output.read(components=3, alignment=1)
        return np.frombuffer(raw, np.uint8).reshape(self.height, self.width, 3)[::-1].copy()

    def _denoise(self, source, tmp, tmp_name, dst_name, mode):
        program = self.programs["denoise"]
        _set(program, "mode", mode)
        for step, src_tex, target_name in ((1, source, tmp_name), (2, tmp, dst_name)):
            _set(program, "stepSize", step)
            src_tex.use(3)
            self.screen_targets[target_name].use()
            self.vaos["denoise"].render(vertices=3)

    def _trace_and_denoise(self):
        self.screen_targets["ssr"].use()
        self.vaos["ssr"].render(vertices=3)
        if self._screen >= 2:
            self.screen_targets["gi"].use()
            self.vaos["gi"].render(vertices=3)
        self._denoise(self.reflections, self.ssr_tmp, "ssr_tmp", "ssr", 1)
        if self._screen >= 2:
            self._denoise(self.bounce, self.gi_tmp, "gi_tmp", "gi", 2)

    def _screen_passes(self):
        for unit_, t in ((5, self.depth), (6, self.direct), (7, self.ambient), (8, self.normals),
                         (9, self.material), (10, self.mirror_term)):
            t.use(unit_)
        light_prog = self.programs["light"]
        _set(light_prog, "useIndirect", 0)
        self.screen_targets["light"].use()
        self.vaos["light"].render(vertices=3)
        self.lit.build_mipmaps()
        self.lit.use(14)

        self.screen_targets["ao"].use()
        self.vaos["ao"].render(vertices=3)
        self._denoise(self.occlusion, self.ao_tmp, "ao_tmp", "ao", 0)
        self._trace_and_denoise()

        # Second bounce relight for cinema and master presets: fold denoised
        # bounce and reflections back into litMap, then re-trace once.
        if self._gi_bounces >= 2:
            for unit_, t in ((11, self.occlusion), (12, self.reflections), (13, self.bounce)):
                t.use(unit_)
            _set(light_prog, "useIndirect", 1)
            self.screen_targets["light"].use()
            self.vaos["light"].render(vertices=3)
            _set(light_prog, "useIndirect", 0)
            self.lit.build_mipmaps()
            self.lit.use(14)
            self._trace_and_denoise()

        for unit_, t in ((11, self.occlusion), (12, self.reflections), (13, self.bounce),
                         (15, self.sky_panorama), (4, self.hook)):
            t.use(unit_)
        self.screen_targets["compose"].use()
        self.vaos["compose"].render(vertices=3)
