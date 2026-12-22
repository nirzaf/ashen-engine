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
from threading import Lock

import moderngl as gl
import numpy as np

from .scene import Camera, Scene, unit, vector, view_matrix

SOURCE = Path(__file__).resolve().parents[2] / "core.glsl"
PROGRAMS = {"caster": ("caster.vert", "caster.frag"), "sky": ("screen.vert", "sky.frag"),
            "surface": ("surface.vert", "surface.frag"), "post": ("screen.vert", "post.frag")}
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


def stage_source(parts, stage):
    text = parts["prelude"]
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

    def __init__(self, width=1280, height=720, shadow_size=1536, samples=4, *, source=None):
        if not all(isinstance(n, int) and 0 < n <= 16384 for n in (width, height, shadow_size)):
            raise ValueError("Dimensions and shadow size must be integers from 1 to 16384")
        if not isinstance(samples, int) or samples not in (1, 2, 4):
            raise ValueError("Expected 1, 2 or 4 samples")
        self._size = (width, height)
        self._samples = samples
        self._lock = Lock()
        self._resources = ExitStack()
        self._mirror = None
        if source is None:
            source = SOURCE.read_bytes()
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
                texts = stage_source(parts, vertex), stage_source(parts, fragment)
                try:
                    program = ctx.program(vertex_shader=texts[0], fragment_shader=texts[1])
                except gl.Error as exc:
                    stage = fragment if "FRAGMENT" in str(exc).upper() else vertex
                    raise RuntimeError(_explain(exc, texts[1] if stage == fragment else texts[0], stage)) from None
                self.programs[name] = self._keep(program)
                if program.get("CoreView", None) is not None:
                    program["CoreView"].binding = 0
            self.view_buffer = self._keep(ctx.buffer(reserve=76 * 4))
            self.empty = self._keep(ctx.vertex_array(self.programs["sky"], []))
            self.post_vao = self._keep(ctx.vertex_array(self.programs["post"], []))
            surface = self.programs["surface"]
            for name, unit_ in (("shadowMap", 0), ("slopeMap", 1), ("mirrorMap", 2)):
                _set(surface, name, unit_)
            _set(self.programs["post"], "coreImage", 3)
            # Shadow depth plus the caster slope of the winning triangle.
            self.shadow = self._keep(ctx.depth_texture((shadow_size, shadow_size)))
            self.shadow.compare_func = ""
            self.shadow.filter = gl.NEAREST, gl.NEAREST
            self.slopes = self._keep(ctx.texture((shadow_size, shadow_size), 2, dtype="f2"))
            self.slopes.filter = gl.NEAREST, gl.NEAREST
            self.shadow_target = self._keep(ctx.framebuffer([self.slopes], self.shadow))
            # Camera colour, resolved to a texture that the final pass reads.
            self.color = self._keep(ctx.texture((width, height), 4))
            self.color.filter = gl.NEAREST, gl.NEAREST
            depth = self._keep(ctx.depth_renderbuffer((width, height), samples=0 if samples == 1 else samples))
            if samples == 1:
                self.camera_target = self._keep(ctx.framebuffer([self.color], depth))
                self.resolved = None
            else:
                msaa = self._keep(ctx.renderbuffer((width, height), 4, samples=samples))
                self.camera_target = self._keep(ctx.framebuffer([msaa], depth))
                self.resolved = self._keep(ctx.framebuffer([self.color]))
            self.output = self._keep(ctx.framebuffer([self._keep(ctx.renderbuffer((width, height), 4))]))
            self.dummy = self._keep(ctx.texture((1, 1), 4, bytes(4)))
        except BaseException:
            self._resources.close()
            raise
        info = ctx.info
        self._device = dict(backend="OpenGL", name=info["GL_RENDERER"], samples=samples, shadow_size=shadow_size,
                            **{k: info[k] for k in ("GL_VENDOR", "GL_RENDERER", "GL_VERSION",
                                                    "GL_MAX_TEXTURE_SIZE", "GL_MAX_SAMPLES")})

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
            texture = self._keep(self.ctx.texture(size, 4))
            texture.repeat_x = texture.repeat_y = False
            depth = self._keep(self.ctx.depth_renderbuffer(size))
            self._mirror = texture, self._keep(self.ctx.framebuffer([texture], depth))
        return self._mirror

    def render(self, scene: Scene, camera: Camera, *, shadows=True):
        if not np.isfinite([scene.ambient, scene.fog]).all() or min(scene.ambient, scene.fog) < 0:
            raise ValueError("ambient and fog must be finite and nonnegative")
        horizon = vector(scene.horizon, "horizon")
        zenith = vector(scene.zenith, "zenith")
        direction = unit(scene.sun.direction, "sun direction")
        color = vector(scene.sun.color, "sun color")
        vp = camera.matrix(self.width / self.height)
        eye = vector(camera.eye, "eye")
        reflection = scene.reflection_z is not None
        plane = float(scene.reflection_z) if reflection else 0.0
        if not np.isfinite([plane, scene.surface_time]).all():
            raise ValueError("reflection_z and surface_time must be finite")
        vertices, casters = _geometry(scene, shadows)
        light = _sun_matrix(casters, direction)

        def view(matrix, position, mirror_mode):
            # Same layout as CoreView in Core.metal and core.glsl, column-major matrices.
            values = np.empty((19, 4), "f4")
            values[:4] = matrix.T
            values[4:8] = np.linalg.inv(matrix).T
            values[8:12] = light.T
            values[12:] = [
                (*position, plane), (*direction, scene.sun.power), (*color, scene.ambient),
                (*horizon, scene.fog), (*zenith, scene.surface_time),
                (self.width, self.height, casters is not None, mirror_mode),
                (getattr(scene, "clouds", 0), getattr(scene, "stars", 0), 0, 0),
            ]
            return values

        main = view(vp, eye, int(reflection))
        with self._lock:
            if self.ctx is None:
                raise RuntimeError("Renderer has been closed")
            return self._draw(vertices, casters, main, reflection, vp, eye, plane, view)

    def _draw(self, vertices, casters, main, reflection, vp, eye, plane, view):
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
                self.empty.render(vertices=3)
                if surface is not None:
                    ctx.enable(gl.DEPTH_TEST)
                    mirror.use(2)
                    surface.render()

            mirrored = self.dummy
            if reflection:
                texture, target = self._mirror_target()
                flip = np.diag([1., 1., -1., 1.])
                flip[2, 3] = 2 * plane
                mirrored_eye = eye.copy()
                mirrored_eye[2] = 2 * plane - eye[2]
                draw_view(target, texture.size, view(vp @ flip, mirrored_eye, -1), self.dummy)
                mirrored = texture
            draw_view(self.camera_target, self._size, main, mirrored)
            if self.resolved is not None:
                ctx.copy_framebuffer(self.resolved, self.camera_target)
            ctx.disable(gl.DEPTH_TEST)
            self.output.use()
            self.color.use(3)
            self.post_vao.render(vertices=3)
            raw = self.output.read(components=3, alignment=1)
            return np.frombuffer(raw, np.uint8).reshape(self.height, self.width, 3)[::-1].copy()
