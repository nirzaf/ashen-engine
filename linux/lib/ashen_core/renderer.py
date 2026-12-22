"""Headless OpenGL port of the Ashen Core Metal renderer (mac/ashen_core/renderer.py).

Copyright 2026 Nick, Apache-2.0. See Ashen Core/NOTICE and LICENSE.txt.
Draws the same passes as the Mac: a sun shadow map with caster slopes, an
optional half-size mirror view, the multisampled camera view and a final
per-pixel pass that runs the shot's POST hook. Geometry is rebuilt per frame.
"""
from contextlib import ExitStack
from itertools import product
from pathlib import Path
import re
from threading import RLock

import moderngl as gl
import numpy as np

from .scene import Camera, Scene, unit, vector, view_matrix

SOURCE = Path(__file__).resolve().parents[2] / "core.glsl"
PROGRAMS = {"caster": ("caster.vert", "caster.frag"), "sky": ("screen.vert", "sky.frag"),
            "surface": ("surface.vert", "surface.frag"), "post": ("screen.vert", "post.frag"),
            "integrate": ("screen.vert", "integrate.frag"), "highlights": ("screen.vert", "highlights.frag")}
VIEW_VECTORS = 21  # three matrices and nine vectors, as CoreView in Core.metal
VERTEX = "3f 3f 3f 3f 1f 1f 1f"
ATTRIBUTES = ("point", "normal", "albedo", "finish", "reflection", "emission", "tag")


def sections(source):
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
    missing -= set(parts)
    if missing:
        raise ValueError(f"Core shader source is missing sections: {sorted(missing)}")
    return parts


def stage_source(parts, stage, defines=None):
    text = parts["prelude"]
    if defines:
        head, rest = text.split("#version 410 core\n", 1)
        text = head + "#version 410 core\n" + "".join(f"#define {k} {int(v)}\n" for k, v in defines.items()) + rest
    if stage.endswith(".frag"):
        text += parts["fragment"]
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


_CAPABILITIES = None


def capabilities():
    """What this OpenGL device offers to Studio quality plans. Ray tracing, MetalFX
    scaling and hardware HEVC HDR export are Metal features, so they read as absent."""
    global _CAPABILITIES
    if _CAPABILITIES is None:
        try:
            ctx = gl.create_standalone_context(require=410)
            name = ctx.info["GL_RENDERER"]
            ctx.release()
        except Exception:
            name = ""
        _CAPABILITIES = dict(device=name, ray_tracing=False, metalfx_spatial=False, hevc_hardware_1080p=False)
    return dict(_CAPABILITIES)


def _set(program, name, value):
    # The GLSL compiler drops uniforms that a shot's hooks leave unused.
    member = program.get(name, None)
    if member is not None:
        member.value = value


def _geometry(scene, shadows):
    items = scene.objects
    if not items:
        return np.empty((0, 15), "f4"), None
    transforms = np.asarray([item.transform for item in items])
    inverse = np.linalg.inv(transforms)
    sizes = [len(item.mesh.positions) for item in items]
    vertices = np.empty((sum(sizes), 15), "f4")
    attributes = {}
    start = 0
    for i, item in enumerate(items):
        mat = item.material
        if mat not in attributes:
            attributes[mat] = (*mat.linear_rgb(), mat.roughness, mat.metallic, mat.grain, mat.reflection,
                               getattr(mat, "emission", 0), getattr(mat, "tag", 0))
        end = start + sizes[i]
        chunk = vertices[start:end]
        chunk[:, :3] = item.mesh.positions @ transforms[i].T + item.position
        chunk[:, 3:6] = item.mesh.normals @ inverse[i]
        chunk[:, 6:] = attributes[mat]
        if hasattr(item.mesh, "surface"):
            chunk[:, 6:12] = item.mesh.surface
        start = end
    normals = vertices[:, 3:6]
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    casters = None
    if shadows:
        mask = np.repeat([item.casts_shadow for item in items], sizes)
        if mask.any():
            casters = np.ascontiguousarray(vertices[mask, :3])
    return vertices, casters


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


class Renderer:
    """Offscreen OpenGL renderer. A render returns a top-down RGB8 NumPy array."""

    def __init__(self, width=1280, height=720, shadow_size=1536, samples=4, *, source=None,
                 lighting="raster", gi_samples=8, scale="native", hdr=False, exposure=0,
                 subframes=1, aperture=0, focus=None, bloom=None, detail=0):
        if not all(isinstance(n, int) and 0 < n <= 16384 for n in (width, height, shadow_size)):
            raise ValueError("Dimensions and shadow size must be integers from 1 to 16384")
        if not isinstance(samples, int) or samples not in (1, 2, 4):
            raise ValueError("Expected 1, 2 or 4 samples")
        if lighting != "raster":
            raise ValueError("Ray-traced reflections and GI need Metal. Use lighting=raster on Linux")
        if scale != "native":
            raise ValueError("MetalFX scaling needs Metal. Use scale=native on Linux")
        if hdr:
            raise ValueError("HDR export needs the Metal HEVC writer. Use codec=h264 on Linux")
        if type(gi_samples) != int or not 1 <= gi_samples <= 64 or not -6 <= exposure <= 6:
            raise ValueError("Use 1 to 64 diffuse samples and exposure from -6 to 6")
        if type(subframes) != int or not 1 <= subframes <= 32 or not 0 <= aperture <= 150:
            raise ValueError("Use 1–32 subframes and a lens opening from 0 to 150 mm")
        if (aperture and subframes < 2) or (focus is not None and (not aperture or not .001 <= focus <= 10000)):
            raise ValueError("Lens focus requires a positive aperture and multiple subframes")
        if not 0 <= detail <= 1 or (bloom is not None and not 0 <= bloom <= 1):
            raise ValueError("Bloom and detail must be in [0,1]")
        self._size = (width, height)
        self._samples = samples
        self._exposure = 2.0 ** exposure
        self._subframes, self._aperture, self._focus = subframes, aperture, focus
        rank = np.arange(subframes)
        order = lambda step: np.argsort(np.argsort((rank * step) % 1))
        self._offsets = (np.column_stack((order(.754877666), order(.569840291))) + .5) / subframes - .5
        self._bloom, self._detail = bloom or 0, detail
        self._film = subframes > 1 or bloom is not None or detail > 0
        self._linear = self._film or exposure != 0
        self._lock = RLock()
        self._resources = ExitStack()
        self._mirror = None
        if source is None:
            source = SOURCE.read_bytes()
        defines = dict(ASHEN_LINEAR=self._linear, ASHEN_FILM=self._film)
        scene_dtype = "f2" if self._linear else "f1"
        try:
            self.ctx = self._keep(gl.create_standalone_context(require=410))
            ctx = self.ctx
            limit = ctx.info["GL_MAX_TEXTURE_SIZE"]
            if max(width, height, shadow_size) > limit:
                raise ValueError(f"This OpenGL device allows targets up to {limit} pixels")
            if samples > 1 and samples > ctx.max_samples:
                raise ValueError(f"This OpenGL device allows at most {ctx.max_samples} samples")
            parts = sections(source)
            self.programs = {}
            for name, (vertex, fragment) in PROGRAMS.items():
                texts = stage_source(parts, vertex, defines), stage_source(parts, fragment, defines)
                try:
                    program = ctx.program(vertex_shader=texts[0], fragment_shader=texts[1])
                except gl.Error as exc:
                    stage = fragment if "FRAGMENT" in str(exc).upper() else vertex
                    raise RuntimeError(_explain(exc, texts[1] if stage == fragment else texts[0], stage)) from None
                self.programs[name] = self._keep(program)
                if program.get("CoreView", None) is not None:
                    program["CoreView"].binding = 0
            self.view_buffer = self._keep(ctx.buffer(reserve=VIEW_VECTORS * 16))
            self.vaos = {name: self._keep(ctx.vertex_array(self.programs[name], []))
                         for name in ("sky", "post", "integrate", "highlights")}
            surface = self.programs["surface"]
            for name, unit_ in (("shadowMap", 0), ("slopeMap", 1), ("mirrorMap", 2)):
                _set(surface, name, unit_)
            for name in ("post", "integrate", "highlights"):
                _set(self.programs[name], "coreImage", 3)
            _set(self.programs["post"], "glowMap", 4)
            # Shadow depth plus the caster slope of the winning triangle.
            self.shadow = self._keep(ctx.depth_texture((shadow_size, shadow_size)))
            self.shadow.compare_func = ""
            self.shadow.filter = gl.NEAREST, gl.NEAREST
            self.slopes = self._keep(ctx.texture((shadow_size, shadow_size), 2, dtype="f2"))
            self.slopes.filter = gl.NEAREST, gl.NEAREST
            self.shadow_target = self._keep(ctx.framebuffer([self.slopes], self.shadow))
            # Camera colour, resolved to a texture that the final pass reads.
            self._scene_dtype = scene_dtype
            self.color = self._keep(ctx.texture((width, height), 4, dtype=scene_dtype))
            self.color.filter = gl.NEAREST, gl.NEAREST
            depth = self._keep(ctx.depth_renderbuffer((width, height), samples=0 if samples == 1 else samples))
            if samples == 1:
                self.camera_target = self._keep(ctx.framebuffer([self.color], depth))
                self.resolved = None
            else:
                msaa = self._keep(ctx.renderbuffer((width, height), 4, samples=samples, dtype=scene_dtype))
                self.camera_target = self._keep(ctx.framebuffer([msaa], depth))
                self.resolved = self._keep(ctx.framebuffer([self.color]))
            if self._film:
                # Running mean of the subframes and a mip chain of its highlights.
                self.mean = self._keep(ctx.texture((width, height), 4, dtype="f4"))
                self.mean.filter = gl.NEAREST, gl.NEAREST
                self.mean_target = self._keep(ctx.framebuffer([self.mean]))
                half = (max(1, width // 2), max(1, height // 2))
                self.glow = self._keep(ctx.texture(half, 4, dtype="f2"))
                self.glow.repeat_x = self.glow.repeat_y = False
                self.glow_target = self._keep(ctx.framebuffer([self.glow]))
            self.output = self._keep(ctx.framebuffer([self._keep(ctx.renderbuffer((width, height), 4))]))
            self.dummy = self._keep(ctx.texture((1, 1), 4, bytes(4)))
        except BaseException:
            self._resources.close()
            raise
        info = ctx.info
        self._device = dict(backend="OpenGL", name=info["GL_RENDERER"], samples=samples, shadow_size=shadow_size,
                            lighting="raster", gi_samples=0, exposure=exposure,
                            scene_format="RGBA16Float" if self._linear else "RGBA8Unorm",
                            internal_size=self._size, output_size=self._size, scaler="none",
                            pixel_format="RGB8", acceleration_builds=0, ray_pass_frames=0,
                            **{k: info[k] for k in ("GL_VENDOR", "GL_RENDERER", "GL_VERSION",
                                                    "GL_MAX_TEXTURE_SIZE", "GL_MAX_SAMPLES")})
        if self._film:
            self._device.update(subframes=subframes, aperture_mm=aperture, focus_m=focus or "target",
                                bloom=self._bloom, detail=detail)

    def _keep(self, resource):
        self._resources.callback(resource.release)
        return resource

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
            self._resources.close()
            self.ctx = None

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

    def render(self, scene: Scene, camera: Camera, *, shadows=True):
        """Return top-down RGB8. With subframes, only the camera sample changes."""
        with self._lock:
            vertices, casters = _geometry(scene, shadows)
            geometry = (vertices, casters, _sun_matrix(casters, unit(scene.sun.direction, "sun direction")))
            for i in range(self._subframes):
                result = self._sample(scene, camera, shadows, i, scene.surface_time, geometry)
            return result

    def expose(self, poses, frame_time, *, shadows=True):
        """Serialize a complete exposure of one pose per subframe."""
        with self._lock:
            it = iter(poses)
            for i in range(self._subframes):
                scene, camera = next(it)
                result = self._sample(scene, camera, shadows, i, frame_time)
            return result

    def _sample(self, scene, camera, shadows, i, frame_time, geometry=None):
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
            if self._aperture:
                radius = .0005 * self._aperture * np.sqrt((i // 2 + .5) / ((total + 1) // 2))
                angle = (i // 2) * 2.3999632297 + (i % 2) * np.pi
                pupil = radius * np.array([np.cos(angle), np.sin(angle)])
                distance = self._focus or np.linalg.norm(np.asarray(camera.target) - eye)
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
        if geometry is None:
            vertices, casters = _geometry(scene, shadows)
            light = _sun_matrix(casters, direction)
        else:
            vertices, casters, light = geometry

        def view(matrix, position, mirror_mode):
            # Same layout as CoreView in Core.metal and core.glsl, column-major matrices.
            values = np.empty((VIEW_VECTORS, 4), "f4")
            values[:4] = matrix.T
            values[4:8] = np.linalg.inv(matrix).T
            values[8:12] = light.T
            values[12:] = [
                (*position, plane), (*direction, scene.sun.power), (*color, scene.ambient),
                (*horizon, scene.fog), (*zenith, scene.surface_time),
                (self.width, self.height, casters is not None, mirror_mode),
                (getattr(scene, "clouds", 0), getattr(scene, "stars", 0), 0, self._exposure),
                (*jitter, i, total),
                (self._bloom, self._detail, frame_time, int(geometry is not None and i > 0)),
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
        with self._lock:
            if self.ctx is None:
                raise RuntimeError("Renderer has been closed")
            return self._draw(vertices, casters, main, reflected, i, total)

    def _draw(self, vertices, casters, main, reflected, i, total):
        ctx, programs = self.ctx, self.programs
        with ExitStack() as temporary:
            def own(obj):
                temporary.callback(obj.release)
                return obj

            self.view_buffer.bind_to_uniform_block(0)
            self.view_buffer.write(main.tobytes())
            ctx.enable_only(gl.DEPTH_TEST)
            ctx.depth_func = "<"
            self.shadow_target.use()
            self.shadow_target.clear(0, 0, 0, 0, depth=1)
            if casters is not None:
                buffer = own(ctx.buffer(casters.tobytes()))
                own(ctx.vertex_array(programs["caster"], [(buffer, "3f", "point")])).render()
            surface = None
            if len(vertices):
                buffer = own(ctx.buffer(vertices.tobytes()))
                surface = own(ctx.vertex_array(programs["surface"], [(buffer, VERTEX, *ATTRIBUTES)]))
            self.shadow.use(0)
            self.slopes.use(1)

            def draw_view(target, size, values, mirror):
                target.use()
                target.clear(0, 0, 0, 1, depth=1)
                self.view_buffer.write(values.tobytes())
                _set(programs["surface"], "targetSize", size)
                ctx.disable(gl.DEPTH_TEST)
                self.vaos["sky"].render(vertices=3)
                if surface is not None:
                    ctx.enable(gl.DEPTH_TEST)
                    mirror.use(2)
                    surface.render()

            mirrored = self.dummy
            if reflected is not None:
                texture, target = self._mirror_target()
                draw_view(target, texture.size, reflected, self.dummy)
                mirrored = texture
            draw_view(self.camera_target, self._size, main, mirrored)
            if self.resolved is not None:
                ctx.copy_framebuffer(self.resolved, self.camera_target)
            ctx.disable(gl.DEPTH_TEST)
            image = self.color
            if self._film:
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
            if self._film:
                self.glow_target.use()
                self.mean.use(3)
                self.vaos["highlights"].render(vertices=3)
                self.glow.build_mipmaps()
                self.glow.filter = gl.LINEAR_MIPMAP_LINEAR, gl.LINEAR
                self.glow.use(4)
            self.output.use()
            image.use(3)
            self.vaos["post"].render(vertices=3)
            raw = self.output.read(components=3, alignment=1)
            return np.frombuffer(raw, np.uint8).reshape(self.height, self.width, 3)[::-1].copy()
