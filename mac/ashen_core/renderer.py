"""Native Metal port of Ashen Core 0.1.0rc6 renderer.py.

Copyright 2026 Nick, Apache-2.0. See Ashen Core/NOTICE and LICENSE.txt.
Meshes stay on the GPU in their own coordinates. Each pose sends one short
record per object, and the GPU places, shades and traces the shared meshes.
"""
import ctypes as ct
from copy import copy
from functools import cache, lru_cache, partial
from hashlib import sha256
from itertools import product
from pathlib import Path
from threading import RLock
from weakref import finalize, ref

import numpy as np

from .scene import Camera, Scene, unit, vector, view_matrix

_MAC = Path(__file__).resolve().parents[1]


@cache
def _library():
    dylib = _MAC.parent / ".build/ashen.dylib"
    if not dylib.is_file():
        raise RuntimeError("Run the Mac launcher once to build .build/ashen.dylib")
    lib = ct.CDLL(str(dylib))
    ptr, uint, size, char = ct.c_void_p, ct.c_uint, ct.c_size_t, ct.c_char_p
    lib.ashen_core_create.argtypes = [uint, uint, uint, uint, char, char, size, uint, uint, uint]
    lib.ashen_core_create.restype = ptr
    lib.ashen_core_draw.argtypes = [ptr, ptr, ptr, ptr, size, ptr, ptr, ct.c_int, ptr, ptr, char, size]
    lib.ashen_core_draw.restype = ct.c_int
    lib.ashen_core_read.argtypes = [ptr, uint, ptr, char, size]
    lib.ashen_core_read.restype = ct.c_int
    lib.ashen_mesh_create.argtypes = [ptr, ptr, ptr, ptr, ptr, uint, size, size, char, size]
    lib.ashen_mesh_create.restype = ptr
    lib.ashen_mesh_bind.argtypes = [ptr, ptr, ptr, ct.c_int, char, size]
    lib.ashen_mesh_bind.restype = ct.c_int
    lib.ashen_mesh_pose.argtypes = [ptr, ptr, ptr, size, char, size]
    lib.ashen_mesh_pose.restype = ptr
    lib.ashen_mesh_release.argtypes = [ptr, ptr]
    lib.ashen_mesh_release.restype = None
    lib.ashen_mesh_matches.argtypes = [ptr, ptr, ptr, ptr, ptr]
    lib.ashen_mesh_matches.restype = ct.c_int
    lib.ashen_mesh_bounds.argtypes = [ptr, ptr, ptr, size, ptr]
    lib.ashen_mesh_bounds.restype = None
    lib.ashen_core_close.argtypes = [ptr]
    lib.ashen_core_close.restype = None
    lib.ashen_core_features.argtypes = [char, size]
    lib.ashen_core_features.restype = uint
    lib.ashen_core_stats.argtypes = [ptr, ct.POINTER(uint)]
    lib.ashen_core_stats.restype = None
    return lib


@cache
def capabilities():
    name = ct.create_string_buffer(512)
    flags = _library().ashen_core_features(name, len(name))
    return dict(device=name.value.decode(errors="replace"), ray_tracing=bool(flags & 1),
                metalfx_spatial=bool(flags & 2), hevc_hardware_1080p=bool(flags & 4))


@lru_cache(maxsize=4096)
def _finish(mat, casts, alive=0):
    """Material fields in record order, colour in linear light."""
    packed = (round(getattr(mat, 'transmission', 0)*255)
              + 256*round(getattr(mat, 'brush', 0)*255)
              + 65536*round(getattr(mat, 'thickness', 0)*1000))
    return (mat.reflection, getattr(mat, 'emission', 0), getattr(mat, 'tag', 0),
            *mat.linear_rgb(), packed if casts else -packed-1,
            mat.roughness, mat.metallic, -float(alive) if alive else mat.grain, 0)


def _rays(item):
    """Bit 0 casts a sun shadow, bit 1 hides the object from traced rays."""
    return bool(item.casts_shadow) + 2*(not getattr(item, "traced", True))


class _Upload:
    """The GPU copy of one Mesh, and the arrays it was made from."""

    def __init__(self, renderer, mesh, arrays):
        self.arrays = arrays
        points, normals, extra, corners = arrays
        self._read()
        # Read-only arrays cannot change under us. Check the others each pose.
        self.fixed = all(a is None or not a.flags.writeable for a in arrays)
        self.count = len(points)
        detail = 0 if extra is None else (1 if extra.ndim == 1 else 6)
        if extra is not None and self.data[2].size != self.count*detail:
            raise ValueError("Surface detail needs one plume seed or six floats per vertex")
        error = ct.create_string_buffer(1024)
        self.handle = renderer._lib.ashen_mesh_create(
            renderer._handle, *self._pointers(), detail, self.count,
            0 if corners is None else len(corners), error, len(error))
        if not self.handle:
            raise RuntimeError(error.value.decode(errors="replace"))

    def _read(self):
        # Keep the converted arrays. The bounds scan reads the points again.
        self.data = [None if a is None else np.ascontiguousarray(a, kind)
                     for a, kind in zip(self.arrays, ("f4", "f4", "f4", np.uint32))]
        self.address = self.data[0].ctypes.data

    def _pointers(self):
        return [None if a is None else a.ctypes.data for a in self.data]

    def current(self, renderer, arrays):
        if any(a is not b for a, b in zip(arrays, self.arrays)):
            return False
        if self.fixed:
            return True
        self._read()
        return bool(renderer._lib.ashen_mesh_matches(self.handle, *self._pointers()))


class _Posed:
    """A mesh its bones have bent on the GPU. It holds the mesh at rest that it shares."""

    def __init__(self, renderer, mesh):
        rest, self.bones = renderer._mesh(mesh.rest), np.ascontiguousarray(mesh.bones, "f4")
        error, lib, self.rest = ct.create_string_buffer(1024), renderer._lib, rest
        if getattr(rest, "bound", None) is not mesh.bind:
            if len(mesh.bind) != rest.count or mesh.bind.dtype.itemsize != 28 or mesh.bind["bone"].max(initial=0) >= len(self.bones):
                raise ValueError("Every vertex needs a place on the bones")
            if lib.ashen_mesh_bind(renderer._handle, rest.handle, np.ascontiguousarray(mesh.bind).ctypes.data, getattr(mesh, "alive", 0) != 11, error, len(error)):
                raise RuntimeError(error.value.decode(errors="replace"))
            rest.bound = mesh.bind
        self.handle = lib.ashen_mesh_pose(renderer._handle, rest.handle, self.bones.ctypes.data, len(self.bones), error, len(error))
        if not self.handle:
            raise RuntimeError(error.value.decode(errors="replace"))
        # The light only needs to know how far the body reaches.
        self.reach = np.ascontiguousarray(mesh.reach, "f4")
        self.address, self.count = self.reach.ctypes.data, len(self.reach)

    def current(self, renderer, arrays):
        return True


def _count(mesh):
    return len(getattr(mesh, "rest", mesh).positions)


def _sun_matrix(low, high, direction):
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


def _seen(swarm, view, plane):
    """Which copies can touch the frame, directly or in the water below them."""
    p, reach = swarm.records[:, 3:12:4], swarm.reach
    sides = np.array([view[3]+s*view[k] for k in (0, 1) for s in (1, -1)]+[view[3]+view[2]])
    sides = (sides/np.linalg.norm(sides[:, :3], axis=1, keepdims=True)).astype("f4")
    inside = lambda q: ((q @ sides[:, :3].T + sides[:, 3]) > -1.05*reach[:, None]).all(axis=1)
    keep = inside(p)
    if plane is not None:
        keep |= inside(p*np.float32([1, 1, -1])+np.float32([0, 0, 2*plane]))
        keep &= p[:, 2]+reach > plane
    return keep


class Renderer:
    """Offscreen Metal renderer. Returns top-down RGB8, or packed P010 for HDR video."""

    def __init__(self, width=1280, height=720, shadow_size=1536, samples=4, *, source=None,
                 lighting="raster", gi_samples=8, scale="native", hdr=False, exposure=0,
                 subframes=1, aperture=0, focus=None, bloom=None, detail=0):
        if not all(isinstance(n, int) and 0 < n <= 16384 for n in (width, height, shadow_size)):
            raise ValueError("Metal dimensions and shadow size must be integers from 1 to 16384")
        if not isinstance(samples, int) or samples not in (1, 2, 4):
            raise ValueError("Expected 1, 2 or 4 samples")
        if lighting not in ("raster", "reflections", "gi") or scale not in ("native", "quality", "performance"):
            raise ValueError("Unknown lighting or MetalFX mode")
        if type(gi_samples) != int or not 1 <= gi_samples <= 64 or not -6 <= exposure <= 6:
            raise ValueError("Use 1 to 64 diffuse samples and exposure from -6 to 6")
        if hdr and (width % 2 or height % 2):
            raise ValueError("HDR video requires even dimensions")
        factor = {"native": 1, "quality": .75, "performance": .5}[scale]
        self._internal = tuple(max(1, round(n * factor)) for n in (width, height))
        self._size = (width, height)
        self._trace = lighting != "raster"
        self._hdr = hdr
        self._gi = gi_samples if lighting == "gi" else 0
        self._exposure = 2.0**exposure
        if type(subframes)!=int or not 1<=subframes<=32 or not 0<=aperture<=150:
            raise ValueError("Use 1–32 subframes and a lens opening from 0 to 150 mm")
        if (aperture and subframes<2) or (focus is not None and (not aperture or not .001<=focus<=10000)):
            raise ValueError("Lens focus requires a positive aperture and multiple subframes")
        if not 0<=detail<=1 or (bloom is not None and not 0<=bloom<=1):
            raise ValueError("Bloom and detail must be in [0,1]")
        self._subframes, self._aperture, self._focus = subframes, aperture, focus
        rank = np.arange(subframes)
        # Stratify each axis. Scramble both relative to time so motion along
        # a horizontal or vertical edge cannot cancel the pixel jitter.
        order = lambda step: np.argsort(np.argsort((rank*step) % 1))
        self._offsets = (np.column_stack((order(.754877666),order(.569840291)))+.5)/subframes-.5
        self._bloom, self._detail = bloom or 0, detail
        film = subframes>1 or bloom is not None or detail>0
        linear = film or self._trace or hdr or scale != "native" or exposure != 0
        flags = int(self._trace) | (2 if self._gi else 0) | (4 if linear else 0) | (8 if hdr else 0)
        flags |= (16 if film else 0) | (32 if subframes>1 else 0)
        self._lock = RLock()
        self._geometry_key = self._packed = self._uploaded = None
        self._meshes = {}
        self._gone = []
        self._outputs = [0, 1, 2]
        self._lib = _library()
        if source is None:
            source = (_MAC / "metal/Core.metal").read_bytes()
        self.shader_sha256 = sha256(source).hexdigest()
        info = ct.create_string_buffer(16384)
        self._handle = self._lib.ashen_core_create(*self._internal, shadow_size, samples,
                                                   source, info, len(info), width, height, flags)
        name = info.value.decode(errors="replace")
        if not self._handle:
            raise RuntimeError(name)
        self._release = finalize(self, self._lib.ashen_core_close, self._handle)
        self._device = dict(backend="Metal", name=name, samples=samples, shadow_size=shadow_size,
                            lighting=lighting, gi_samples=self._gi, exposure=exposure,
                            scene_format="RGBA16Float" if linear else "RGBA8Unorm",
                            internal_size=self._internal, output_size=self._size,
                            scaler="MetalFX spatial" if self._internal != self._size else "none",
                            pixel_format="P010" if hdr else "RGB8", geometry_packs=0, geometry_reuses=0)
        if film:
            self._device.update(subframes=subframes, aperture_mm=aperture,
                                focus_m=focus or "target", bloom=self._bloom, detail=detail)

    @property
    def width(self):
        return self._size[0]

    @property
    def height(self):
        return self._size[1]

    @property
    def device(self):
        with self._lock:
            if self._release.alive and self._trace:
                stats = (ct.c_uint * 2)()
                self._lib.ashen_core_stats(self._handle, stats)
                self._device.update(acceleration_builds=stats[0], ray_pass_frames=stats[1])
            return self._device.copy()

    def close(self):
        with self._lock:
            self._release()
            self._packed = self._uploaded = None
            self._meshes.clear()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def _mesh(self, mesh):
        """Upload a mesh the first time it appears. It leaves with the object."""
        key = id(mesh)
        bent = hasattr(mesh, "bones")
        arrays = None if bent else (mesh.positions, mesh.normals,
                  getattr(mesh, "surface", None) if hasattr(mesh, "surface") else getattr(mesh, "smoke", None),
                  getattr(mesh, "corners", None))
        entry = self._meshes.get(key)
        if entry is not None:
            if entry.current(self, arrays):
                return entry
            self._lib.ashen_mesh_release(self._handle, entry.handle)
            del self._meshes[key]
        entry = _Posed(self, mesh) if bent else _Upload(self, mesh, arrays)
        gone = self._gone
        # The callback may run on any thread. Free the memory at the next pose.
        entry.watch = ref(mesh, lambda _: gone.append((key, entry_ref())))
        entry_ref = ref(entry)
        self._meshes[key] = entry
        return entry

    def _place(self, scene, shadows):
        while self._gone:
            key, entry = self._gone.pop()
            if entry is not None and self._meshes.get(key) is entry:
                self._lib.ashen_mesh_release(self._handle, entry.handle)
                del self._meshes[key]
        items = scene.objects
        count = len(items)
        direction = unit(scene.sun.direction, "sun direction")
        if not count:
            return np.empty((0, 32), "f4"), None, None, False, np.eye(4), items
        if any(hasattr(item, "records") for item in items):
            return self._crowd(items, shadows, direction)
        records, handles, casts, shaded, box, held = self._singles(items, shadows)
        light = np.eye(4) if box is None else _sun_matrix(*box, direction)
        return records, handles, casts, shaded, light, held

    def _singles(self, items, shadows):
        count = len(items)
        uploads = [self._mesh(item.mesh) for item in items]
        handles = np.array([u.handle for u in uploads], np.uint64)
        casts = np.array([_rays(item) for item in items], np.uint8)
        turns = np.asarray([item.transform for item in items], float)
        places = np.asarray([item.position for item in items], float)
        records = np.empty((count, 32), "f4")
        grid = records[:, :12].reshape(count, 3, 4)
        grid[:, :, :3] = turns
        grid[:, :, 3] = places
        finish = np.array([_finish(item.material, item.casts_shadow, getattr(item.mesh, "alive", 0)) for item in items], "f4")
        grid = records[:, 12:24].reshape(count, 3, 4)
        grid[:, :, :3] = np.linalg.inv(turns).transpose(0, 2, 1)
        grid[:, :, 3] = finish[:, :3]
        records[:, 24:] = finish[:, 3:]
        lit = np.flatnonzero(casts & 1) if shadows else ()
        bounds = None
        if len(lit):
            box = np.empty((len(lit), 6), "f4")
            points = np.array([uploads[i].address for i in lit], np.uint64)
            sizes = np.array([uploads[i].count for i in lit], np.uint64)
            local = np.ascontiguousarray(turns[lit], "f4")
            self._lib.ashen_mesh_bounds(points.ctypes.data, sizes.ctypes.data, local.ctypes.data,
                                        len(lit), box.ctypes.data)
            low = (box[:, :3] + places[lit]).min(axis=0)
            high = (box[:, 3:] + places[lit]).max(axis=0)
            bounds = low, high
        # Hold the objects so their meshes outlive this pose on the GPU.
        return records, handles, casts, len(lit) > 0, bounds, [item.mesh for item in items]

    def _crowd(self, items, shadows, direction):
        """Join swarms, which bring their own records, with single objects."""
        blocks, handles, casts, low, high, start = [], [], [], [], [], 0
        while start < len(items):
            item, end = items[start], start+1
            if hasattr(item, "records"):
                blocks.append(item.records)
                handles.append(np.full(item.count, self._mesh(item.mesh).handle, np.uint64))
                casts.append(np.full(item.count, _rays(item), np.uint8))
                box = item.low, item.high
            else:
                while end < len(items) and not hasattr(items[end], "records"):
                    end += 1
                records, mesh, cast, _, box, _ = self._singles(items[start:end], shadows)
                blocks.append(records)
                handles.append(mesh)
                casts.append(cast)
            if shadows and (casts[-1] & 1).any() and box is not None:
                low.append(box[0])
                high.append(box[1])
            start = end
        light = _sun_matrix(np.min(low, axis=0), np.max(high, axis=0), direction) if low else np.eye(4)
        return (np.concatenate(blocks), np.concatenate(handles), np.concatenate(casts),
                bool(low), light, [item.mesh for item in items])

    def _prepare(self,scene,shadows):
        # Only immutable Studio geometry gets a token. Any moving pose,
        # material change or sun direction change invalidates reuse.
        stamp = getattr(scene,"_static_token",None)
        key = (stamp,shadows,tuple(scene.sun.direction))
        if stamp is not None and self._geometry_key == key:
            return self._packed
        packed = self._place(scene,shadows)
        self._device["geometry_packs"] += 1
        self._geometry_key = key
        self._packed = packed if stamp is not None else None
        return packed

    def render(self, scene: Scene, camera: Camera, *, shadows=True):
        return self.still(scene, camera, shadows=shadows)()

    def still(self, scene, camera, *, shadows=True):
        """Start a frame of one frozen pose. Collect it like submit()."""
        # With a closed shutter only the camera sample changes. Expand the
        # refined meshes once, without caching across edits or moving poses.
        with self._lock:
            geometry = self._prepare(scene,shadows)
            for i in range(self._subframes):
                result = self._sample(scene, camera, shadows, i, scene.surface_time, geometry)
            return result

    def expose(self, poses, frame_time, *, shadows=True):
        """Serialize a complete exposure so two callers cannot mix samples."""
        return self.submit(poses, frame_time, shadows=shadows)()

    def submit(self, poses, frame_time, *, shadows=True):
        """Start a frame and return a function that waits for its pixels.

        Up to three frames can be under way. Collect them in any order.
        """
        with self._lock:
            it = iter(poses)
            for i in range(self._subframes):
                scene, camera = next(it)
                result = self._sample(scene,camera,shadows,i,frame_time,self._prepare(scene,shadows))
            return result

    def sweep(self, opening, closing, frame_time, *, shadows=True):
        """Start a frame from the two poses at either end of its exposure.

        Both poses go up once and the GPU makes every sample between them, so
        32 samples cost the host the same as two. The objects must match one
        to one: the same order, and the same layout in meshes that deform.
        """
        if self._trace:
            raise ValueError("A swept shutter needs raster lighting")
        (first, a), (last, b) = opening, closing
        with self._lock:
            geometry = self._pair(first, last, a, b, shadows)
            # Visit the lens in a scattered order. In step with the shutter it
            # would open as time passed and drag the blur to one end.
            total = self._subframes
            stride = next((n for n in range(max(1, round(total*.382)), total) if np.gcd(n, total) == 1), 1)
            focus = [getattr(x, "focus_m", None) for x in (first, last)]
            for i in range(total):
                k = (i+.5)/self._subframes
                between = lambda x, y: (1-k)*np.asarray(x, float)+k*np.asarray(y, float)
                scene = copy(first)
                scene.surface_time = float(between(first.surface_time, last.surface_time))
                if hasattr(first, "area_position"):
                    scene.area_position = tuple(between(first.area_position, last.area_position))
                if None not in focus:
                    scene.focus_m = float(between(*focus))
                camera = Camera(tuple(between(a.eye, b.eye)), tuple(between(a.target, b.target)),
                                float(between(a.fov, b.fov)), a.near, a.far)
                result = self._sample(scene, camera, shadows, i, frame_time, geometry, k, i*stride % total)
            return result

    def _pair(self, first, last, a, b, shadows):
        starts, ends = list(first.objects), list(last.objects)
        if len(starts) != len(ends):
            raise ValueError("Objects may not appear or leave during a swept exposure")
        plane = first.reflection_z
        views = [c.matrix(self.width/self.height) for c in (a, b)]
        for i, (x, y) in enumerate(zip(starts, ends)):
            if hasattr(x, "records") != hasattr(y, "records") or getattr(x, "count", 1) != getattr(y, "count", 1):
                raise ValueError("Objects may not change count during a swept exposure")
            if _count(x.mesh) != _count(y.mesh) or hasattr(x.mesh, "surface") != hasattr(y.mesh, "surface"):
                raise ValueError("Meshes may not change layout during a swept exposure")
            if hasattr(x, "records") and not x.casts_shadow:
                # Copies outside the frame and its reflection cost a draw each.
                keep = _seen(x, views[0], plane) | _seen(y, views[1], plane)
                starts[i], ends[i] = x.subset(keep), y.subset(keep)
        first, last = copy(first), copy(last)
        first.objects, last.objects = starts, ends
        head, tail = self._place(first, shadows), self._place(last, False)
        self._geometry_key = self._packed = None
        return (*head, tail[0], tail[1], tail[5])

    def _sample(self, scene, camera, shadows, i, frame_time, geometry=None, moment=0, lens=None):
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
            # A centred, fixed pattern avoids introducing noise between frames.
            if total==4:
                offset = ((-.375,-.125),(.125,-.375),(-.125,.375),(.375,.125))[i]
            else:
                offset = self._offsets[i]
            jitter = 2*np.asarray(offset)/self._internal
            if self._aperture:
                # Off-axis thin lens. Translate the pupil and counter-shift
                # projection so all rays agree on the chosen focal plane.
                at = i if lens is None else lens
                radius = .0005*self._aperture*np.sqrt((at//2+.5)/((total+1)//2))
                angle = (at//2)*2.3999632297+(at%2)*np.pi
                pupil = radius*np.array([np.cos(angle),np.sin(angle)])
                distance = self._focus or getattr(scene,"focus_m",None) or np.linalg.norm(np.asarray(camera.target)-eye)
                focal = np.linalg.norm(vp[:2,:3],axis=1)
                delta = (pupil/focal) @ vp[:2,:3]
                eye = eye+delta
                vp[:,3] -= vp[:,:3] @ delta
                vp[:2] += np.outer(pupil*focal/distance,vp[3])
            vp[:2] -= np.outer(jitter,vp[3])
        reflection = scene.reflection_z is not None
        plane = float(scene.reflection_z) if reflection else 0.0
        if not np.isfinite([plane, scene.surface_time]).all():
            raise ValueError("reflection_z and surface_time must be finite")
        records, handles, casts, shaded, light, _, *closing = geometry
        known = self._uploaded is geometry
        if known:
            self._device["geometry_reuses"] += 1
        swept = bool(closing) and not known

        lamps = np.asarray(getattr(scene, "lamps", ()), "f4").reshape(-1, 3, 4)
        if len(lamps) > 16 or not np.isfinite(lamps).all():
            raise ValueError("Use up to 16 lamps with finite settings")

        def view(matrix, position, mirror_mode):
            # Layout matches CoreView in Core.metal, with column-major matrices.
            values = np.zeros((71, 4), "f4")
            values[22, 0] = len(lamps)
            values[23:23+3*len(lamps)] = lamps.reshape(-1, 4)
            values[:4] = matrix.T
            values[4:8] = np.linalg.inv(matrix).T
            values[8:12] = light.T
            values[12:22] = [
                (*position, plane), (*direction, scene.sun.power), (*color, scene.ambient),
                (*horizon, scene.fog), (*zenith, scene.surface_time),
                (*self._internal, shaded, mirror_mode),
                (getattr(scene, 'clouds', 0), getattr(scene, 'stars', 0), self._gi, self._exposure),
                (*jitter, i, total),
                (self._bloom, self._detail, frame_time, moment),
                (*getattr(scene,"area_position",(0,0,0)),getattr(scene,"area_radius",0)),
            ]
            return values

        main = view(vp, eye, int(reflection))
        reflected = None
        if reflection and not self._trace:
            mirror = np.diag([1., 1., -1., 1.])
            mirror[2, 3] = 2 * plane
            mirrored_eye = eye.copy()
            mirrored_eye[2] = 2 * plane - eye[2]
            reflected = view(vp @ mirror, mirrored_eye, -1)

        error = ct.create_string_buffer(4096)
        with self._lock:
            if not self._release.alive:
                raise RuntimeError("Renderer has been closed")
            self._uploaded = None
            output = -1
            if i+1==total:
                if not self._outputs:
                    raise RuntimeError("Collect an earlier frame before starting another")
                output = self._outputs.pop()
            status = self._lib.ashen_core_draw(
                self._handle, None if closing and known else records.ctypes.data,
                None if handles is None else handles.ctypes.data,
                None if casts is None else casts.ctypes.data, len(records),
                main.ctypes.data, None if reflected is None else reflected.ctypes.data,
                output, closing[0].ctypes.data if swept else None,
                closing[1].ctypes.data if swept and closing[1] is not None else None, error, len(error),
            )
        if status:
            if output >= 0:
                self._outputs.append(output)
            raise RuntimeError(error.value.decode(errors="replace"))
        # Retain a reference only when a later sample can reuse this pose.
        if self._packed is geometry or i+1<total:
            self._uploaded = geometry
        return partial(self._collect, output) if output >= 0 else None

    def _collect(self, output):
        rgb = (np.empty((self.height * 3 // 2, self.width), np.uint16) if self._hdr
               else np.empty((self.height, self.width, 3), np.uint8))
        error = ct.create_string_buffer(4096)
        with self._lock:
            if not self._release.alive:
                raise RuntimeError("Renderer has been closed")
            status = self._lib.ashen_core_read(self._handle, output, rgb.ctypes.data, error, len(error))
            self._outputs.append(output)
        if status:
            raise RuntimeError(error.value.decode(errors="replace"))
        return rgb
