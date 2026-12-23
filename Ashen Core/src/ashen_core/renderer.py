"""Offscreen OpenGL pipeline. All targets belong to one Renderer."""
# Modified after 0.1.0rc6: the offscreen context uses EGL on Linux (_standalone_context). Rendering is unchanged.
from contextlib import ExitStack
from importlib.resources import files
from itertools import product
import os
import sys

import moderngl as gl
import numpy as np

from .scene import Camera, Scene, unit, vector, view_matrix


def _matrix(program, name, value):
    program[name].write(np.asarray(value.T, dtype='f4').tobytes())


def _geometry(scene):
    chunks, casters = [], []
    for item in scene.objects:
        pos = item.mesh.positions @ item.transform.T + item.position
        normals = item.mesh.normals @ np.linalg.inv(item.transform)
        normals /= np.linalg.norm(normals,axis=1,keepdims=True)
        mat = item.material
        attrs = np.r_[mat.linear_rgb(),mat.roughness,mat.metallic,mat.grain,mat.reflection]
        chunks.append(np.column_stack((pos,normals,np.broadcast_to(attrs,(len(pos),7)))).astype('f4'))
        if item.casts_shadow:
            casters.append(pos.astype('f4'))
    return (np.concatenate(chunks) if chunks else None, np.concatenate(casters) if casters else None)


def _sun_matrix(positions, direction):
    if positions is None:
        return np.eye(4)
    low, high = positions.min(axis=0), positions.max(axis=0)
    centre = (low+high)/2
    span = max(float(np.linalg.norm(high-low)),1.0)
    view = view_matrix(centre+direction*(span+1),centre)
    corners = np.array(list(product(*zip(low,high))))
    light_space = corners @ view[:3,:3].T + view[:3,3]
    lower, upper = light_space.min(0), light_space.max(0)
    pad = max(.12,span*.025)
    lower -= pad
    upper += pad
    proj = np.eye(4)
    proj[0,0],proj[1,1],proj[2,2] = np.array([2.,2.,-2.])/(upper-lower)
    proj[:3,3] = -(upper+lower)/(upper-lower)*np.array([1,1,-1])
    return proj @ view


def _standalone_context():
    """Create the offscreen OpenGL 3.3 context.

    Windows and macOS keep moderngl's default. On Linux the default needs an X
    display, so Ashen uses EGL there, which works on headless servers, in
    containers and with Mesa's software rasteriser as well as on desktops.
    ASHEN_GL_BACKEND=x11 restores the old behaviour and ASHEN_EGL_DEVICE picks
    an EGL device by index on machines with several GPUs.
    """
    backend = os.environ.get("ASHEN_GL_BACKEND", "egl" if sys.platform.startswith("linux") else "").strip().lower()
    options = {"require": 330}
    if backend not in ("", "default", "x11"):
        options["backend"] = backend  # glcontext names only "egl"; the platform default needs no name
    if backend == "egl" and os.environ.get("ASHEN_EGL_DEVICE"):
        options["device_index"] = int(os.environ["ASHEN_EGL_DEVICE"])
    try:
        return gl.create_standalone_context(**options)
    except Exception as error:
        if isinstance(error, gl.Error):
            raise
        hint = (" Install the EGL and Mesa drivers, for example libegl1 and libgl1-mesa-dri on Debian or Ubuntu."
                if backend == "egl" else "")
        raise RuntimeError(f"could not create an OpenGL 3.3 context ({backend or 'default'} backend): {error}.{hint}") from error


class Renderer:
    def __init__(self, width=1280, height=720, shadow_size=1536, samples=4):
        if not all(isinstance(x,int) and x>0 for x in (width,height,shadow_size)) or samples not in (1,2,4):
            raise ValueError("positive integer dimensions and samples of 1, 2 or 4 required")
        self.width, self.height = width, height
        self._resources = ExitStack()
        try:
            self.ctx = self._keep(_standalone_context())
            ctx = self.ctx
            if max(width,height,shadow_size) > ctx.info["GL_MAX_TEXTURE_SIZE"] or samples > ctx.max_samples and samples != 1:
                raise ValueError("target exceeds device limits; reduce dimensions, samples or shadow size")
            shaders = files("ashen_core").joinpath("shaders")
            def program(stem):
                return self._keep(ctx.program(vertex_shader=shaders.joinpath(stem+'.vert').read_text(),
                                              fragment_shader=shaders.joinpath(stem+'.frag').read_text()))
            self.surface, self.depth, self.sky = program('surface'), program('depth'), program('sky')
            self.background = self._keep(ctx.vertex_array(self.sky, []))
            self.shadow = self._keep(ctx.depth_texture((shadow_size,shadow_size)))
            self.shadow.compare_func = ''
            self.shadow.filter = gl.NEAREST,gl.NEAREST
            self.shadow.repeat_x = self.shadow.repeat_y = False
            # Per-texel geometric slope of the triangle that won the depth test.
            self.caster_slope = self._keep(ctx.texture((shadow_size, shadow_size), 2, dtype="f2"))
            self.caster_slope.filter = gl.NEAREST, gl.NEAREST
            self.shadow_target = self._keep(ctx.framebuffer([self.caster_slope], self.shadow))
            self.resolved = self._keep(ctx.simple_framebuffer((width,height),components=4))
            self.target = self.resolved if samples == 1 else self._keep(ctx.simple_framebuffer((width,height),components=4,samples=samples))
            self.fallback_texture = self._keep(ctx.texture((1,1),3,bytes(3)))
            self.mirror_target = None
        except BaseException:
            self.close()
            raise

    def _keep(self, resource):
        self._resources.callback(resource.release)
        return resource

    def close(self):
        self._resources.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    @property
    def device(self):
        return {key:self.ctx.info[key] for key in ("GL_VENDOR","GL_RENDERER","GL_VERSION","GL_MAX_TEXTURE_SIZE","GL_MAX_SAMPLES")}

    def render(self, scene: Scene, camera: Camera, *, shadows=True):
        """Return top-down RGB8. Rebuild scene buffers from current instances."""
        if not np.isfinite([scene.ambient,scene.fog]).all() or min(scene.ambient,scene.fog)<0:
            raise ValueError("ambient and fog must be finite and nonnegative")
        horizon, zenith = vector(scene.horizon,"horizon"), vector(scene.zenith,"zenith")
        vp = camera.matrix(self.width/self.height)
        direction = unit(scene.sun.direction,"sun direction")
        vertices, casters = _geometry(scene)
        light = _sun_matrix(casters,direction)
        ctx = self.ctx
        with ExitStack() as temporary:
            def own(obj):
                temporary.callback(obj.release)
                return obj
            self.shadow_target.use()
            self.shadow_target.clear(depth=1)
            ctx.enable_only(gl.DEPTH_TEST)
            if shadows and casters is not None:
                buf = own(ctx.buffer(casters.tobytes()))
                depth_vao = own(ctx.vertex_array(self.depth,[(buf,"3f","point")]))
                _matrix(self.depth,"sun_matrix",light)
                depth_vao.render()
            program = self.surface
            vao = None
            if vertices is not None:
                buf = own(ctx.buffer(vertices.tobytes()))
                vao = own(ctx.vertex_array(program,[(buf,"3f 3f 3f 3f 1f","point","normal","pigment","finish","mirror")]))
            reflection = scene.reflection_z is not None
            plane = float(scene.reflection_z) if reflection else 0.0
            if not np.isfinite([plane,scene.surface_time]).all():
                raise ValueError("reflection_z and surface_time must be finite")
            _matrix(program,"sun_matrix",light)
            for name,value in (("light_dir",direction),("light_color",scene.sun.color),("horizon",horizon)):
                program[name].value = tuple(value)
            for name,value in (("power",scene.sun.power),("ambient",scene.ambient),("fog_density",scene.fog),
                               ("shadows_on",bool(shadows and casters is not None)),("shadow_map",0),
                               ("mirror_map",1),("mirror_enabled",reflection),("surface_time",scene.surface_time),
                               ("plane_z",plane),("viewport_px",(self.width,self.height))):
                program[name].value = value
            self.shadow.use(0)
            self.caster_slope.use(2)
            program["caster_slope_map"].value = 2
            def draw_view(target, matrix, eye, mirrored):
                target.use()
                target.clear(depth=1)
                ctx.disable(gl.DEPTH_TEST)
                _matrix(self.sky,"inverse_camera",np.linalg.inv(matrix))
                for name,value in (("eye",eye),("light_dir",direction),("zenith",zenith),("horizon",horizon)):
                    self.sky[name].value = tuple(value)
                self.background.render(vertices=3)
                if vao is not None:
                    ctx.enable(gl.DEPTH_TEST)
                    _matrix(program,"camera_matrix",matrix)
                    program["eye"].value = tuple(eye)
                    program["mirror_pass"].value = mirrored
                    vao.render()
            self.fallback_texture.use(1)
            if reflection:
                if self.mirror_target is None:
                    size = (max(1,self.width//2),max(1,self.height//2))
                    self.mirror_texture = self._keep(ctx.texture(size,3))
                    self.mirror_texture.repeat_x = self.mirror_texture.repeat_y = False
                    depth_buffer = self._keep(ctx.depth_renderbuffer(size))
                    self.mirror_target = self._keep(ctx.framebuffer([self.mirror_texture],depth_buffer))
                mirror = np.diag([1.,1.,-1.,1.])
                mirror[2,3] = 2*plane
                reflected_eye = np.array(camera.eye,dtype=float)
                reflected_eye[2] = 2*plane-reflected_eye[2]
                draw_view(self.mirror_target,vp @ mirror,reflected_eye,True)
                self.mirror_texture.use(1)
            draw_view(self.target,vp,camera.eye,False)
            if self.target is not self.resolved:
                ctx.copy_framebuffer(self.resolved,self.target)
            rgb = self.resolved.read(components=3,alignment=1)
            return np.frombuffer(rgb,dtype='u1').reshape(self.height,self.width,3)[::-1].copy()
