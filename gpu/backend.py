"""Headless ray renderer for the shared Ashen scene and camera API."""
from hashlib import sha256
from pathlib import Path
from threading import Lock
from types import SimpleNamespace

import numpy as np
import warp as wp

from ashen_core.scene import unit, vector
from studio.flatten import flatten, mirror, material_row, plain_finish, swarm_materials
import kernels
import film


def device_for(name):
    # stdout belongs to the CLI / stdio MCP, including during first-time JIT.
    wp.config.log_level = wp.LOG_WARNING
    wp.init()
    if name == "cpu":
        return wp.get_device("cpu")
    prefix, _, index = name.partition(":")
    if prefix != "cuda" or not index.isdecimal():
        raise ValueError("Select cuda:N or cpu")
    if int(index) >= wp.get_cuda_device_count():
        raise RuntimeError(f"{name} unavailable. Check nvidia-smi, driver and CUDA_VISIBLE_DEVICES. "
                           "For an explicit CPU reference run use --device cpu.")
    return wp.get_device(name)


def check_atmosphere(scene):
    nature = getattr(scene, "_nature", None) or {}
    world = getattr(scene, "world", None) or {}
    if nature.get("vols"):
        raise ValueError("Use OpenGL or Metal for volumes such as fire, smoke and falling water")
    if nature.get("water"):
        raise ValueError("Use OpenGL or Metal for moving water and waves")
    if nature.get("weather") or world.get("rain") or world.get("snow") or world.get("wet"):
        raise ValueError("Use OpenGL or Metal for weather such as rain, snow and puddles")
    sky = getattr(scene, "atmosphere", ())
    if len(sky) > 10 and sky[10,2] > 0:
        raise ValueError("Use OpenGL or Metal for water, volumes and weather")
    if len(sky) and (sky[0,0] > 1 or sky[0,1] > 0):
        raise ValueError("Use OpenGL or Metal for a second sun or moon and for layers of mist")


def view_for(scene, camera, aspect):
    check_atmosphere(scene)
    vp = camera.matrix(aspect)
    view = kernels.View()
    view.eye = wp.vec3(*camera.eye)
    # A perspective camera's first two rows include the inverse frustum scale.
    view.forward = wp.vec3(*vp[3, :3])
    for name, axis in zip(("right", "up"), vp[:2, :3]):
        setattr(view, name, wp.vec3(*(axis / np.dot(axis, axis))))
    view.near, view.far = camera.near, camera.far
    view.sun = wp.vec3(*unit(scene.sun.direction, "sun direction"))
    view.sunlight = wp.vec3(*vector(scene.sun.color, "sun color"))
    view.horizon = wp.vec3(*vector(scene.horizon, "horizon"))
    view.zenith = wp.vec3(*vector(scene.zenith, "zenith"))
    clouds, stars = getattr(scene, "clouds", 0), getattr(scene, "stars", 0)
    shown = mirror(scene, camera.eye)
    plane = 0.0 if shown is None else shown
    if (not np.isfinite([scene.ambient, scene.fog, scene.surface_time, clouds, stars, plane]).all()
            or min(scene.ambient, scene.fog) < 0):
        raise ValueError("Use finite lighting, time and plane, and nonnegative ambient and fog")
    view.power, view.ambient, view.fog = scene.sun.power, scene.ambient, scene.fog
    view.time, view.clouds, view.stars = scene.surface_time, clouds, stars
    view.mirror, view.plane = int(shown is not None), plane
    return view


def mesh(points, previous=None):
    # Every primitive uses the same linear index order. Refit after motion
    # instead of rebuilding a hierarchy on each shutter step.
    if previous is not None and len(previous.points) == len(points):
        previous.points.assign(np.ascontiguousarray(points))
        previous.refit()
        return previous
    # Warp chooses a parallel LBVH on CUDA and a surface-area hierarchy on CPU.
    return wp.Mesh(points=wp.array(np.ascontiguousarray(points), dtype=wp.vec3),
                   indices=wp.array(np.arange(len(points), dtype=np.int32), dtype=wp.int32))


def lens(view, camera, scene, aperture, focus, i, count):
    """Translate the ray origin on a disk while preserving its point on the focus plane."""
    distance = focus if focus is not None else getattr(scene, "focus_m", None)
    if distance is None:
        distance = np.linalg.norm(np.subtract(camera.target, camera.eye))
    if not np.isfinite(distance) or distance <= 0:
        raise ValueError("Expected a positive finite focus distance")
    radius = .0005 * aperture * np.sqrt((i//2+.5) / ((count+1)//2))
    angle = (i//2)*2.3999632297 + (i%2)*np.pi
    right = np.array(view.right)
    up = np.array(view.up)
    delta = radius * (np.cos(angle)*right/np.linalg.norm(right) + np.sin(angle)*up/np.linalg.norm(up))
    view.eye = wp.vec3(*(np.asarray(camera.eye) + delta))
    view.forward = wp.vec3(*(np.array(view.forward) - delta/distance))
    return float(distance)


def jitter(i, count, samples):
    if count == 1:
        return wp.vec2(0.)
    # Symmetric pairs, keeping the spatial sample pattern inside its own pixel.
    r = (.5 if samples == 1 else .25 if samples == 2 else .125)
    if count % 2 and i == count-1:
        return wp.vec2(0.)
    sign = 1 if i % 2 else -1
    return wp.vec2(*(sign*r*(2*np.mod((i//2+1)*np.array([.75487767, .56984029]), 1.)-1.)))


def _placements(objects):
    """Collect placement views. Snapshot only when storing a new device mesh."""
    parts = []
    for item in objects:
        m = item.mesh
        if (any(hasattr(m, k) for k in ("surface", "smoke", "paint", "rest"))
                or getattr(m, "corners", None) is not None
                or m.positions.flags.writeable or m.normals.flags.writeable):
            return None
        if hasattr(item, "records"):
            if item.records.shape != (item.count, 36):
                return None
            # The last column of each normal row holds material values.
            position = item.records[:, :12]
            transform = item.records[:, 12:24].reshape(-1, 3, 4)[:, :, :3]
        else:
            position, transform = np.asarray(item.position), np.asarray(item.transform)
        parts.append(SimpleNamespace(points=m.positions, normals=m.normals, casts=item.casts_shadow,
                                     position=position, transform=transform))
    return parts or None


def _same_placements(parts, old):
    if parts is None or old is None or len(parts) != len(old):
        return False
    for a, b in zip(parts, old):
        if a.points is not b.points or a.normals is not b.normals or a.casts != b.casts:
            return False
        for x, y in ((a.position, b.position), (a.transform, b.transform)):
            if x.dtype != y.dtype or not np.array_equal(x, y):
                return False
    return True


def _materials(objects):
    """Repack only the nine shading values per triangle in scene order."""
    sizes = [len(item.mesh.positions)//3 * getattr(item, "count", 1) for item in objects]
    rows = np.empty((sum(sizes), 9), "f4")
    start = 0
    for item, size in zip(objects, sizes):
        if not size:
            continue
        out = rows[start:start+size]
        if hasattr(item, "records"):
            finish = plain_finish(item.material) if getattr(item.material, "matter", 0) else None
            swarm_materials(out.reshape(item.count, -1, 9), item.records, finish)
        else:
            out[:] = material_row(item.material, plain=True)
        # Only the first triangle of each copy needs validation.
        if not np.isfinite(out[::len(item.mesh.positions)//3]).all():
            raise ValueError("Expected finite geometry and materials")
        start += size
    return rows.reshape(-1, 3, 3)


class Renderer:
    """One BVH per live scene. Only Studio's immutable geometry token permits reuse."""

    def __init__(self, width=1280, height=720, shadow_size=1536, samples=4, *,
                 source=None, device="cuda:0", lighting="direct", subframes=1,
                 aperture=0, focus=None, exposure=0, bloom=0, detail=0, tone_map="classic",
                 gi_samples=0, ray_depth=0, bounces=1, adaptive=0, denoise=0,
                 memory_mb=None, hdr=False, bit_depth=8, film_mode=False, reuse_meshes=False):
        if source is not None:
            raise ValueError("Custom Metal shaders require the Metal or OpenGL launcher")
        if not all(type(n) is int and 0 < n <= 16384 for n in (width, height, shadow_size)):
            raise ValueError("Dimensions and shadow size must be integers from 1 to 16384")
        if type(samples) is not int or samples not in (1, 2, 4):
            raise ValueError("Expected 1, 2 or 4 samples")
        if not all(type(n) is int and lo <= n <= hi for n, lo, hi in
                   ((subframes, 1, 128), (gi_samples, 0, 64), (ray_depth, 0, 12), (bounces, 1, 4))):
            raise ValueError("Check subframes, GI samples, ray depth and bounce limits")
        if lighting not in ("direct", "reflections", "gi") or (lighting == "gi") != bool(gi_samples):
            raise ValueError("Diffuse rays require GI lighting")
        if lighting == "direct" and ray_depth:
            raise ValueError("Choose reflections or GI to trace secondary rays")
        if adaptive and lighting != "gi":
            raise ValueError("Adaptive sampling needs GI rays")
        if (not 0 <= aperture <= 150 or (aperture and subframes < 2) or
                (focus is not None and (not aperture or not .001 <= focus <= 10000))):
            raise ValueError("Lens focus requires a positive aperture and multiple subframes")
        if (tone_map not in ("classic", "aces") or not -6 <= exposure <= 6 or
                not all(0 <= x <= 1 for x in (bloom, detail, adaptive, denoise)) or
                bit_depth not in (8, 16) or (hdr and tone_map != "classic")):
            raise ValueError("Check the image finish, output bit depth and tone mapping settings")
        if memory_mb is not None and (type(memory_mb) is not int or memory_mb < 1):
            raise ValueError("Use a positive memory budget in MiB")
        self.width, self.height, self.samples = width, height, samples
        self.subframes, self.aperture, self.focus = subframes, aperture, focus
        self.exposure, self.bloom, self.detail = exposure, bloom, detail
        self.tone_map, self.hdr, self.bit_depth = tone_map, hdr, bit_depth
        self.lighting, self.gi_samples, self.ray_depth = lighting, gi_samples, ray_depth
        self.bounces, self.adaptive, self.denoise = bounces, adaptive, denoise
        self.enhanced = bool(film_mode or lighting != "direct" or ray_depth or subframes > 1 or
                             hdr or exposure or bloom or detail or tone_map == "aces" or denoise)
        self._lock = Lock()
        self._reuse_meshes = reuse_meshes
        self._device = device_for(device)
        self.shader_sha256 = sha256(b"".join(Path(module.__file__).read_bytes() for module in (kernels, film))).hexdigest()
        self._geometry = None
        self._token = self._parts = None
        self._focus_m = None
        self._focus_samples = []
        self._stats = dict(geometry_packs=0, geometry_reuses=0, geometry_refits=0, ray_pass_frames=0)
        self._budget = memory_mb*1024**2 if memory_mb is not None else None
        if self._device.is_cuda:
            free = int(.9*self._device.free_memory)
            self._budget = min(free, self._budget) if self._budget else free
        self._buffers = width*height*(24 if self.enhanced else 12)
        self._check_budget(0, 0)
        self._pixels = wp.empty((height, width), dtype=wp.vec3, device=self._device)
        self._linear = wp.empty_like(self._pixels) if self.enhanced else None

    def _check_budget(self, triangles, shadow_triangles):
        # Conservative preflight, including BVH build scratch. Driver/JIT memory
        # and host flattening are independent of this renderer's working set.
        estimate = self._buffers + triangles*(448 if self.enhanced else 352) + shadow_triangles*224
        self._stats["estimated_bytes"] = estimate
        if self._budget is not None and estimate > self._budget:
            raise ValueError(f"Warp estimated {estimate:,} bytes, over budget {self._budget:,}. "
                             "Reduce the size or geometry, or raise memory_mb if memory is available.")

    @property
    def device(self):
        d = self._device
        return dict(backend="CUDA" if d.is_cuda else "CPU", name=d.name, device=d.alias,
                    arch=d.arch if d.is_cuda else None, warp=wp.__version__, samples=self.samples,
                    subframes=self.subframes, effective_msaa=1, lighting=self.lighting,
                    precision="FP32", focus_m=self._focus_m, focus_samples_m=list(self._focus_samples),
                    internal_size=[self.width, self.height], output_size=[self.width, self.height],
                    lighting_method="Warp BVH rays", gi_samples=self.gi_samples, ray_depth=self.ray_depth,
                    bounces=self.bounces if self.gi_samples else 0, budget_bytes=self._budget,
                    pixel_format="RGB32F linear" if self.hdr else f"RGB{self.bit_depth}",
                    **self._stats)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        with self._lock, wp.ScopedDevice(self._device):
            self._pixels = self._linear = self._geometry = self._token = self._parts = None

    def _world(self, scene, shadows, token):
        # A Python shot can add a city at any moment, even without traffic.
        if any(getattr(item.mesh, "alive", 0) == 20 for item in scene.objects):
            raise ValueError("Use the OpenGL or Metal renderer for a city with streets and rooms")
        if any(getattr(item, "light", False) for item in scene.objects):
            raise ValueError("light=True needs ./run.sh on a Mac or Linux. The CUDA backend draws solid things only")
        if token is not None and token is self._token and shadows == self._shadows:
            self._stats["geometry_reuses"] += 1
            return self._geometry
        parts = None
        if self._reuse_meshes and not self.enhanced and getattr(scene, "_static_token", None) is None:
            parts = _placements(scene.objects)
            if self._geometry and shadows == self._shadows and _same_placements(parts, self._parts):
                # Material tracks leave the mesh and its acceleration structure intact.
                if self._geometry[1] is not None:
                    self._geometry[0].materials = wp.array(_materials(scene.objects), dtype=wp.vec3)
                self._token = token
                self._stats["geometry_reuses"] += 1
                return self._geometry
        self._token = self._parts = None
        self._stats["geometry_packs"] += 1
        counts = [len(o.mesh.corners if getattr(o.mesh, "corners", None) is not None else o.mesh.positions)//3 * getattr(o, "count", 1)
                  for o in scene.objects]
        cast_count = sum(n for n,o in zip(counts,scene.objects) if o.casts_shadow) if shadows else 0
        self._check_budget(sum(counts), cast_count if cast_count < sum(counts) else 0)
        if any(getattr(o.mesh, "paint", None) for o in scene.objects):
            raise ValueError("Use the OpenGL or Metal renderer for textured geometry")
        vertices, casters = flatten(scene, shadows, optics=self.enhanced)
        if not np.isfinite(vertices).all():
            raise ValueError("Expected finite geometry and materials")
        previous = self._geometry
        self._geometry = None
        if previous and (previous[1] is None or len(previous[1].points) != len(vertices)):
            previous = None
        world = kernels.World()
        geometry = shadow = optics = None
        translucent = False
        if len(vertices):
            geometry = mesh(vertices[:, :3], previous[1] if previous else None)
            if previous:
                self._stats["geometry_refits"] += 1
            world.mesh = geometry.id
            if casters is not None:
                shadow = geometry if len(casters) == len(vertices) else mesh(casters, previous[2] if previous else None)
                world.casters = shadow.id
            normals = np.ascontiguousarray(vertices[:, 3:6])
            data = vertices[:, 6:15] if self.enhanced else vertices[::3, 6:15]
            materials = np.ascontiguousarray(data).reshape(-1, 3, 3)
            if previous:
                world.normals, world.materials = previous[0].normals, previous[0].materials
                world.normals.assign(normals)
                world.materials.assign(materials)
            else:
                world.normals = wp.array(normals, dtype=wp.vec3)
                world.materials = wp.array(materials, dtype=wp.vec3)
            if self.enhanced:
                packed = vertices[::3,15].astype(np.int32)
                packed = np.where(packed >= 0, packed, -packed-1)
                values = np.column_stack((packed & 255, (packed >> 8) & 255, packed >> 16)).astype("f4")
                values /= (255, 255, 1000)
                if previous:
                    optics = previous[3]
                    optics.assign(values)
                else:
                    optics = wp.array(values, dtype=wp.vec3)
                translucent = bool(np.any(values[:,0]) or np.any(vertices[:,11] > 1.5))
                if translucent and casters is not None:
                    ids = np.flatnonzero(np.repeat([o.casts_shadow for o in scene.objects], counts))
                    world.shadow_faces = wp.array(ids.astype(np.int32), dtype=wp.int32)
        # Mesh IDs alone don't hold references. Keep the meshes and their backing arrays live.
        self._geometry = world, geometry, shadow, optics, translucent
        self._token, self._shadows = token, shadows
        if parts is not None:
            for part in parts:                           # the scene may move them in place later
                part.position, part.transform = part.position.copy(), part.transform.copy()
        self._parts = parts
        return self._geometry

    def _sample(self, scene, camera, shadows, i, static):
        view = view_for(scene, camera, self.width / self.height)
        world, geometry, shadow, optics, translucent = self._world(scene, shadows, static)
        if not self.enhanced:
            wp.launch(kernels.render, dim=self._pixels.shape, inputs=[world, view, self.samples], outputs=[self._pixels])
            return geometry is not None
        cfg = film.Film()
        if not np.isfinite([getattr(scene, name, 0) for name in ("area_radius", "air", "softness")]).all():
            raise ValueError("Use finite lighting and air settings")
        cfg.samples, cfg.subframe, cfg.count = self.samples, i, self.subframes
        cfg.depth, cfg.rays, cfg.bounces = self.ray_depth, self.gi_samples, self.bounces
        cfg.adaptive, cfg.translucent = self.adaptive, int(translucent)
        if optics is not None:
            cfg.optics = optics
        lamps = np.asarray(getattr(scene, "lamps", ()), "f4").reshape(-1, 4, 4)
        if len(lamps) > 64 or not np.isfinite(lamps).all():
            raise ValueError("Use up to 64 finite lamps")
        cfg.lamps = wp.array(lamps, dtype=wp.vec4)
        cfg.area = wp.vec3(*vector(getattr(scene,"area_position",(0,0,0)), "area position"))
        cfg.radius = getattr(scene, "area_radius", 0)
        cfg.air = getattr(scene, "air", 0)
        cfg.softness = float(np.tan(np.radians(getattr(scene, "softness", .27))))
        cfg.jitter = jitter(i, self.subframes, self.samples)
        # Variance of the angular footprint of one lens and subpixel sample,
        # in units of the 184 cells per radian of the procedural star field.
        dx = 368 * np.linalg.norm(np.array(view.right)) / self.width
        dy = 368 * np.linalg.norm(np.array(view.up)) / self.height
        view.star_width = float(1. + 62.*(dx*dx+dy*dy)/(12.*self.subframes*self.samples))
        view.cloud_phase = (i+.5) / self.subframes
        aperture = (self.aperture or getattr(scene, "aperture_mm", 0)) if self.subframes > 1 else 0
        if not 0 <= aperture <= 150:
            raise ValueError("Expected a scene aperture between 0 and 150 mm")
        self._stats["aperture_mm"] = aperture
        self._focus_m = None
        if aperture:
            self._focus_m = lens(view, camera, scene, aperture, self.focus, i, self.subframes)
            self._focus_samples.append(self._focus_m)
        wp.launch(film.accumulate, dim=self._linear.shape, inputs=[world, view, cfg], outputs=[self._linear])
        return geometry is not None

    def _frame(self, poses, shadows, static=None):
        with self._lock, wp.ScopedDevice(self._device):
            if self._pixels is None:
                raise RuntimeError("Renderer has been closed")
            self._focus_samples.clear()
            seen, count = False, 0
            for i,(scene,camera) in enumerate(poses):
                if i >= self.subframes:
                    break
                token = getattr(scene, "_static_token", static)
                seen |= self._sample(scene, camera, shadows, i, token)
                count += 1
            if count != self.subframes:
                raise ValueError("Expected one pose per subframe")
            if self.enhanced:
                scale = 2.**self.exposure / (self.samples*self.subframes)
                wp.launch(film.finish, dim=self._pixels.shape,
                          inputs=[self._linear, scale, self.bloom, self.detail, self.denoise,
                                  int(self.tone_map == "aces"), int(self.hdr), 1./(2**self.bit_depth-1)],
                          outputs=[self._pixels])
            self._stats["ray_pass_frames"] += int(seen)
            rgb = self._pixels.numpy()
            if self.hdr:
                return rgb if self._device.is_cuda else rgb.copy()
            scale = 65535 if self.bit_depth == 16 else 255
            return (np.clip(rgb, 0, 1)*scale + .5).astype(np.uint16 if self.bit_depth == 16 else np.uint8)

    def render(self, scene, camera, *, shadows=True):
        return self._frame([(scene, camera)] * self.subframes, shadows, object())

    def still(self, scene, camera, *, shadows=True):
        rgb = self.render(scene, camera, shadows=shadows)
        return lambda: rgb

    def submit(self, poses, time, *, shadows=True):
        rgb = self._frame(poses, shadows)
        return lambda: rgb
