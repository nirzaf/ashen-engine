"""Native Metal port of Ashen Core 0.1.0rc6 renderer.py.

Copyright 2026 Nick, Apache-2.0. See Ashen Core/NOTICE and LICENSE.txt.
Meshes stay on the GPU in their own coordinates. Each pose sends one short
record per object, and the GPU places, shades and traces the shared meshes.
"""
import ctypes as ct
from copy import copy
from dataclasses import replace
from functools import cache, lru_cache, partial
from hashlib import sha256
from itertools import product
from pathlib import Path
from threading import RLock
from weakref import finalize, ref

import numpy as np

from .scene import Camera, Scene, Sun, unit, vector, view_matrix

_MAC = Path(__file__).resolve().parents[1]
_SHADOW_WORK = 6e7                                 # triangles the sun may draw for one frame


@cache
def _library():
    dylib = _MAC.parent / ".build/ashen.dylib"
    if not dylib.is_file():
        raise RuntimeError("Run the Mac launcher once to build .build/ashen.dylib")
    lib = ct.CDLL(str(dylib))
    ptr, uint, size, char = ct.c_void_p, ct.c_uint, ct.c_size_t, ct.c_char_p
    lib.ashen_core_create.argtypes = [uint, uint, uint, uint, char, char, size, uint, uint, uint]
    lib.ashen_core_create.restype = ptr
    lib.ashen_core_draw.argtypes = [ptr, ptr, ptr, ptr, size, ptr, ptr, ct.c_int, ptr, ptr, ptr, char, size]
    lib.ashen_core_draw.restype = ct.c_int
    lib.ashen_core_read.argtypes = [ptr, uint, ptr, char, size]
    lib.ashen_core_read.restype = ct.c_int
    lib.ashen_mesh_create.argtypes = [ptr, ptr, ptr, ptr, ptr, uint, size, size, char, size]
    lib.ashen_mesh_create.restype = ptr
    lib.ashen_mesh_bind.argtypes = [ptr, ptr, ptr, ct.c_int, char, size]
    lib.ashen_mesh_bind.restype = ct.c_int
    lib.ashen_mesh_join.argtypes = [ptr, ptr, ptr, size, ptr, char, size]
    lib.ashen_mesh_join.restype = ct.c_int
    lib.ashen_mesh_pose.argtypes = [ptr, ptr, ptr, size, char, size]
    lib.ashen_mesh_pose.restype = ptr
    lib.ashen_paint_create.argtypes = [ptr, ptr, ptr, ptr, char, size]
    lib.ashen_paint_create.restype = ptr
    lib.ashen_paint_release.argtypes = [ptr, ptr]
    lib.ashen_paint_release.restype = None
    lib.ashen_mesh_paint.argtypes = [ptr, ptr]
    lib.ashen_mesh_paint.restype = None
    lib.ashen_worn_create.argtypes = [ptr, ptr, ptr, ct.c_int, ptr, ptr, ptr, char, size]
    lib.ashen_worn_create.restype = ptr
    lib.ashen_worn_release.argtypes = [ptr, ptr]
    lib.ashen_worn_release.restype = None
    lib.ashen_mesh_wear.argtypes = [ptr, ptr, ptr, ptr, ptr, ptr, char, size]
    lib.ashen_mesh_wear.restype = ct.c_int
    lib.ashen_mesh_skin.argtypes = [ptr, ptr, ptr, uint, ptr, size, char, size]
    lib.ashen_mesh_skin.restype = ct.c_int
    lib.ashen_mesh_move.argtypes = [ptr, ptr, ptr, size, ptr, size, char, size]
    lib.ashen_mesh_move.restype = ptr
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
    """Bit 0 casts a sun shadow, bit 1 hides the object from traced rays. Bit 2 is for copies only rays can meet."""
    return bool(item.casts_shadow) + 2*(not getattr(item, "traced", True))


def _wear(renderer, handle, worn, turned, seen=None):
    """Lay the pictures of a figure on a mesh, or tell a pose of it how far head and trunk have turned."""
    error, turned, kind = ct.create_string_buffer(1024), np.ascontiguousarray(turned, "f4"), np.array([worn.cut, worn.features, len(worn.set.pictures), 0], np.int32)
    if turned.shape != (4, 4):
        raise ValueError("A figure that wears pictures needs the middle and the turn of its head and its trunk")
    if seen is not None:
        seen = np.ascontiguousarray(seen)
        if seen.dtype.itemsize != 10 or seen.ndim != 2 or seen.shape[1] != kind[2]:
            raise ValueError("Every vertex needs its place on every picture")
    if renderer._lib.ashen_mesh_wear(renderer._handle, handle, renderer._worn(worn.set), None if seen is None else seen.ctypes.data,
                                     turned.ctypes.data, kind.ctypes.data, error, len(error)):
        raise RuntimeError(error.value.decode(errors="replace"))


class _Upload:
    """The GPU copy of one Mesh, and the arrays it was made from."""

    def __init__(self, renderer, mesh, arrays):
        self.arrays = arrays
        points, normals, extra, corners = arrays
        self._read()
        # Read-only arrays cannot change under us. Check the others each pose.
        self.fixed = all(a is None or not a.flags.writeable for a in arrays)
        self.count = len(points)
        detail = 0 if extra is None else 1 if extra.ndim == 1 else 3 if hasattr(mesh, "wrap") else 6
        if extra is not None and self.data[2].size != self.count*detail:
            raise ValueError("Surface detail needs one plume seed, three floats of a wrap or six floats per vertex")
        error = ct.create_string_buffer(1024)
        self.triangles = (self.count if corners is None else len(corners))//3
        self.handle = renderer._lib.ashen_mesh_create(
            renderer._handle, *self._pointers(), detail, self.count,
            0 if corners is None else len(corners), error, len(error))
        if not self.handle:
            raise RuntimeError(error.value.decode(errors="replace"))
        if hasattr(mesh, "wrap"):
            self.paint = renderer._paint(mesh.paint)
            renderer._lib.ashen_mesh_paint(self.handle, self.paint)
        if getattr(mesh, "worn", None) is not None:
            _wear(renderer, self.handle, mesh.worn, mesh.worn.still, mesh.worn.seen)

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
            if len(mesh.bind) != rest.count or mesh.bind.dtype.itemsize != 32 or mesh.bind["bone"].max(initial=0) >= len(self.bones):
                raise ValueError("Every vertex needs a place on the bones")
            if lib.ashen_mesh_bind(renderer._handle, rest.handle, np.ascontiguousarray(mesh.bind).ctypes.data, getattr(mesh, "alive", 0) != 11, error, len(error)):
                raise RuntimeError(error.value.decode(errors="replace"))
            join = getattr(mesh.rest, "join", None)
            if join is not None and lib.ashen_mesh_join(renderer._handle, rest.handle, join[0], len(join[0]), np.ascontiguousarray(join[1], "u1").ctypes.data, error, len(error)):
                raise RuntimeError(error.value.decode(errors="replace"))
            rest.bound = mesh.bind
        self.handle = lib.ashen_mesh_pose(renderer._handle, rest.handle, self.bones.ctypes.data, len(self.bones), error, len(error))
        if not self.handle:
            raise RuntimeError(error.value.decode(errors="replace"))
        if getattr(mesh.rest, "worn", None) is not None:
            _wear(renderer, self.handle, mesh.rest.worn, getattr(mesh, "turned", mesh.rest.worn.still))
        # The light only needs to know how far the body reaches.
        self.reach = np.ascontiguousarray(mesh.reach, "f4")
        self.address, self.count, self.triangles = self.reach.ctypes.data, len(self.reach), rest.triangles

    def current(self, renderer, arrays):
        return True


class _Moved:
    """A model from a file in one pose. The GPU changes its shapes and bends it by its bones."""

    def __init__(self, renderer, mesh):
        error, lib = ct.create_string_buffer(1024), renderer._lib
        rest = self.rest = renderer._mesh(mesh.rest)
        if getattr(rest, "bound", None) is not mesh.skin or getattr(rest, "looks", None) is not mesh.shapes:
            skin, looks = mesh.skin, mesh.shapes
            if skin is not None and (len(skin) != rest.count or skin.dtype != np.uint16):
                raise ValueError("Every vertex needs a place on the bones")
            if looks is not None and (looks.dtype.itemsize != 28 or looks["at"].max(initial=0) >= rest.count):
                raise ValueError("A shape moves a vertex that is not there")
            skin, looks = (None if a is None else np.ascontiguousarray(a) for a in (skin, looks))
            if lib.ashen_mesh_skin(renderer._handle, rest.handle, None if skin is None else skin.ctypes.data,
                                   0 if skin is None else skin.shape[1]//2, None if looks is None else looks.ctypes.data,
                                   0 if looks is None else len(looks), error, len(error)):
                raise RuntimeError(error.value.decode(errors="replace"))
            rest.bound, rest.looks = mesh.skin, mesh.shapes
            rest.most = 0 if skin is None else int(skin[:, :skin.shape[1]//2].max(initial=0))
        bones = np.empty((0, 3, 4), "f4") if mesh.bones is None else np.ascontiguousarray(mesh.bones, "f4")
        if mesh.bones is not None and rest.most >= len(bones):
            raise ValueError("Every vertex needs a place on the bones")
        moves = np.array([tuple(a) for a in mesh.amounts], [("first", "<u4"), ("count", "<u4"), ("amount", "<f4")])
        self.handle = lib.ashen_mesh_move(renderer._handle, rest.handle, bones.ctypes.data, len(bones),
                                          moves.ctypes.data, len(moves), error, len(error))
        if not self.handle:
            raise RuntimeError(error.value.decode(errors="replace"))
        self.reach = np.ascontiguousarray(mesh.positions, "f4")
        self.address, self.count, self.triangles = self.reach.ctypes.data, len(self.reach), rest.triangles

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


class _Sun:
    """What stands in the light, and up to six maps that show its shadows: the
    whole scene, ever closer looks at what is near the camera, and one for what
    the camera looks at, which nothing far away can blur."""

    def __init__(self, low, high, spheres, triangles):
        self.low, self.high, self.spheres, self.triangles = low, high, spheres, triangles

    def fit(self, scene, eye, target, fov, aspect, size, part=0, parts=1):
        """The light of one part of an exposure, each from its own point of the sun's disc."""
        direction, wide = unit(scene.sun.direction, "sun direction"), .5
        if parts > 1:
            at, side = part*next(n for n in range(max(1, round(parts*.618)), parts+1) if np.gcd(n, parts) == 1) % parts, np.cross(direction, [0, 0, 1] if abs(direction[2]) < .99 else [0, 1, 0])
            side /= np.linalg.norm(side)
            spread = np.tan(np.radians(getattr(scene, "softness", .27)))*min(1, parts/8)*np.sqrt((at+.5)/parts)
            direction = unit(direction+spread*(np.cos(at*2.39996)*side+np.sin(at*2.39996)*np.cross(direction, side)), "sun direction")
            wide = np.array([(part*.7548777+.5) % 1, (part*.5698403+.5) % 1])
        base = _sun_matrix(self.low, self.high, direction)
        stretch = np.linalg.norm(base[:2, :3], axis=1)         # map widths in a metre
        axes, start = base[:2, :3]/stretch[:, None], base[:2, 3]
        levels, within = np.array([[1, 1, 0, 0]]+[[0, 0, 2, 2]]*5, "f4"), np.ones(len(self.spheres), np.uint8)
        centre, reach = self.spheres[:, :3], self.spheres[:, 3]
        look = max(1e-9, np.linalg.norm(np.asarray(target, float)-eye))
        forward = (np.asarray(target, float)-eye)/look
        seen = self.triangles > 0
        # Sum the three squared distances directly, without a second N×3 array.
        delta = centre-eye
        delta *= delta
        away, ball = np.sqrt(delta[:, 0]+delta[:, 1]+delta[:, 2])[seen], reach[seen]
        del delta
        far = max(.1, float((away+ball).max(initial=0)))
        # A room or a floor holds the camera. It is as near as what the camera looks at.
        close = 1.5*float(np.where(away > ball, away-ball, np.minimum(look, away+ball)).min(initial=far))
        near = max(close, far/216)
        rim = np.tan(np.radians(fov)/2)*np.hypot(1, aspect)
        projected, k, last = None, 0, np.inf
        # Three spread evenly, one finer when something stands too close for them, one for what the camera looks at.
        for deep in sorted([near*(far/near)**(n/3) for n in range(3)]+[max(close, far/1296), 1.5*look], reverse=True):
            # A ball round everything seen up to this far. It keeps its size as the
            # camera turns, and moves by whole dots, so that shadows hold still.
            deep = 2**(np.ceil(2*np.log2(deep))/2)
            middle = deep*min(1, (1+rim*rim)/2)
            radius = 2**(np.ceil(8*np.log2(middle if rim < 1 else deep*rim))/8)
            if (radius*stretch > .9).all() or radius == last:
                continue
            k, last = k+1, radius
            dot = 2*radius/size
            place = (np.floor(axes @ (eye+forward*middle)/dot)+wide)*dot
            levels[k] = [*1/(stretch*radius), *(-start/stretch-place)/radius]
            # Only the window moves between levels. Project each centre once
            # per sun sample, and test the two axes without a row reduction.
            if projected is None:
                projected = centre @ axes.T
            limit = radius+reach
            inside = (np.abs(projected[:, 0]-place[0]) < limit) & (np.abs(projected[:, 1]-place[1]) < limit)
            within |= inside.astype(np.uint8) << k
        return base, levels, within


def _seen(swarm, view, plane):
    """Which copies can touch the frame, directly or in the water below them."""
    p, reach = swarm.records[:, 3:12:4], swarm.reach
    sides = np.array([view[3]+s*view[k] for k in (0, 1) for s in (1, -1)]+[view[3]+view[2]])
    sides = (sides/np.linalg.norm(sides[:, :3], axis=1, keepdims=True)).astype("f4")
    inside = lambda q: ((q @ sides[:, :3].T + sides[:, 3]) > -1.05*reach[:, None]).all(axis=1)
    keep = inside(p)
    if plane is not None:                              # only what stands above the water shows in it
        keep |= inside(p*np.float32([1, 1, -1])+np.float32([0, 0, 2*plane])) & (p[:, 2]+reach > plane)
    return keep


def blend(x, y, k):
    """Lamps part of the way from one pose to another. A spotlight that turns keeps its strength."""
    lamps = (1-k)*np.asarray(x, float)+k*np.asarray(y, float)
    lamps[:, 3, :3] /= np.maximum(1e-9, np.linalg.norm(lamps[:, 3, :3], axis=1, keepdims=True))
    return lamps


class Renderer:
    """Offscreen Metal renderer. Returns top-down RGB8, or packed P010 for HDR video."""

    def __init__(self, width=1280, height=720, shadow_size=1536, samples=4, *, source=None,
                 lighting="raster", gi_samples=8, scale="native", hdr=False, exposure=0,
                 subframes=1, aperture=None, focus=None, bloom=None, detail=0):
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
        if type(subframes)!=int or not 1<=subframes<=128 or not 0<=(aperture or 0)<=150:
            raise ValueError("Use 1–128 subframes and a lens opening from 0 to 150 mm")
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
        self._geometry_key = self._packed = self._uploaded = self._sunlit = None
        self._shadow = shadow_size
        self._meshes = {}
        self._paints = {}
        self._gone = []
        self._outputs = [0, 1, 2]
        self._lib = _library()
        if source is None:
            source = (_MAC / "metal/Core.metal").read_bytes()
        self.shader_sha256 = sha256(source).hexdigest()
        # Code of a shot that moves things on the GPU can bring them into the frame from anywhere.
        self._stays = b"// ASHEN_MOVE" in (source.encode() if isinstance(source, str) else source)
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
            self._device.update(subframes=subframes, aperture_mm=aperture or 0,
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
            self._paints.clear()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def _mesh(self, mesh):
        """Upload a mesh the first time it appears. It leaves with the object."""
        key = id(mesh)
        bent = hasattr(mesh, "bones")
        arrays = None if bent else (mesh.positions, mesh.normals,
                  next((getattr(mesh, name) for name in ("wrap", "surface", "smoke") if hasattr(mesh, name)), None),
                  getattr(mesh, "corners", None))
        entry = self._meshes.get(key)
        if entry is not None:
            if entry.current(self, arrays):
                return entry
            self._lib.ashen_mesh_release(self._handle, entry.handle)
            del self._meshes[key]
        entry = _Moved(self, mesh) if hasattr(mesh, "skin") else _Posed(self, mesh) if bent else _Upload(self, mesh, arrays)
        gone = self._gone
        # The callback may run on any thread. Free the memory at the next pose.
        entry.watch = ref(mesh, lambda _: gone.append((key, entry_ref())))
        entry_ref = ref(entry)
        self._meshes[key] = entry
        return entry

    def _paint(self, paint):
        """Pictures go up once and leave with the last thing they cover."""
        key = id(paint)
        if key not in self._paints:
            pictures = [None if a is None else np.ascontiguousarray(a, "u1") for a in paint.pictures]
            for a in pictures:
                if a is not None and (a.ndim != 3 or a.shape[2] != 4 or max(a.shape) > 16384):
                    raise ValueError("A picture needs rows of 8-bit RGBA, up to 16384 across")
            pixels = (ct.c_void_p*4)(*[None if a is None else a.ctypes.data for a in pictures])
            sizes = (ct.c_uint*8)(*[n for a in pictures for n in ((0, 0) if a is None else a.shape[1::-1])])
            # An opacity that equals the cutoff is still seen. Without a cutoff the edge of a hole lies at half.
            edge = paint.cutoff-1e-4 if paint.cutoff >= 0 else .5
            numbers, error = np.array([*paint.numbers, paint.unlit, edge, paint.cutoff >= 0, 0], "f4"), ct.create_string_buffer(1024)
            handle = self._lib.ashen_paint_create(self._handle, pixels, sizes, numbers.ctypes.data, error, len(error))
            if not handle:
                raise RuntimeError(error.value.decode(errors="replace"))
            gone = self._gone
            self._paints[key] = handle, ref(paint, lambda _: gone.append((key, None)))
        return self._paints[key][0]

    def _worn(self, coat):
        """The pictures a figure wears go up once and leave with it."""
        key = id(coat)
        if key not in self._paints:
            pictures = [np.ascontiguousarray(a, "u1") for a in coat.pictures]
            pixels, sizes = (ct.c_void_p*len(pictures))(*[a.ctypes.data for a in pictures]), (ct.c_uint*(2*len(pictures)))(*[n for a in pictures for n in a.shape[1::-1]])
            start, even, rings, error = np.ascontiguousarray(coat.start, "f4"), np.ascontiguousarray(coat.even, "f4"), np.array(coat.rings, np.int32), ct.create_string_buffer(1024)
            handle = self._lib.ashen_worn_create(self._handle, pixels, sizes, len(pictures), start.ctypes.data, even.ctypes.data, rings.ctypes.data, error, len(error))
            if not handle:
                raise RuntimeError(error.value.decode(errors="replace"))
            gone = self._gone
            self._paints[key] = handle, ref(coat, lambda _: gone.append((key, None))), self._lib.ashen_worn_release
        return self._paints[key][0]

    def _place(self, scene, shadows):
        faded = []
        while self._gone:
            key, entry = self._gone.pop()
            if entry is None and key in self._paints and self._paints[key][1]() is None:
                faded.append(self._paints.pop(key))
            if entry is not None and self._meshes.get(key) is entry:
                self._lib.ashen_mesh_release(self._handle, entry.handle)
                del self._meshes[key]
        for paint in faded:                            # after every mesh that wore it
            (paint[2] if len(paint) > 2 else self._lib.ashen_paint_release)(self._handle, paint[0])
        items = scene.objects
        count = len(items)
        if not count:
            return np.empty((0, 32), "f4"), None, None, False, None, items
        if any(hasattr(item, "records") for item in items):
            return self._crowd(items, shadows)
        return self._singles(items, shadows)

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
        sun = None
        if len(lit):
            box = np.empty((len(lit), 6), "f4")
            points = np.array([uploads[i].address for i in lit], np.uint64)
            sizes = np.array([uploads[i].count for i in lit], np.uint64)
            local = np.ascontiguousarray(turns[lit], "f4")
            self._lib.ashen_mesh_bounds(points.ctypes.data, sizes.ctypes.data, local.ctypes.data,
                                        len(lit), box.ctypes.data)
            low, high = box[:, :3]+places[lit], box[:, 3:]+places[lit]
            spheres, triangles = np.zeros((count, 4)), np.zeros(count)
            spheres[lit, :3], spheres[lit, 3] = (low+high)/2, np.linalg.norm(high-low, axis=1)/2
            triangles[lit] = [uploads[i].triangles for i in lit]
            sun = _Sun(low.min(axis=0), high.max(axis=0), spheres, triangles)
        # Hold the objects so their meshes outlive this pose on the GPU.
        return records, handles, casts, len(lit) > 0, sun, [item.mesh for item in items]

    def _crowd(self, items, shadows):
        """Join swarms, which bring their own records, with single objects."""
        blocks, handles, casts, suns, start = [], [], [], [], 0
        while start < len(items):
            item, end = items[start], start+1
            if hasattr(item, "records"):
                upload = self._mesh(item.mesh)
                blocks.append(item.records)
                handles.append(np.full(item.count, upload.handle, np.uint64))
                casts.append(np.full(item.count, _rays(item), np.uint8))
                casts[-1][getattr(item, "shown", item.count):] |= 4
                sun = None
                if shadows and item.casts_shadow and item.count:
                    balls = getattr(item, "balls", None)
                    sun = _Sun(item.low, item.high, np.column_stack((item.records[:, 3:12:4], item.reach)) if balls is None else balls,
                               np.full(item.count, upload.triangles))
            else:
                while end < len(items) and not hasattr(items[end], "records"):
                    end += 1
                records, mesh, cast, _, sun, _ = self._singles(items[start:end], shadows)
                blocks.append(records)
                handles.append(mesh)
                casts.append(cast)
            suns.append(sun or _Sun(np.full(3, np.inf), np.full(3, -np.inf), np.zeros((len(blocks[-1]), 4)), np.zeros(len(blocks[-1]))))
            start = end
        low, high = np.min([s.low for s in suns], axis=0), np.max([s.high for s in suns], axis=0)
        sun = _Sun(low, high, np.concatenate([s.spheres for s in suns]), np.concatenate([s.triangles for s in suns]))
        return (np.concatenate(blocks), np.concatenate(handles), np.concatenate(casts),
                bool(np.isfinite(low).all()), sun if np.isfinite(low).all() else None, [item.mesh for item in items])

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
            geometry = self._prepare(self._framed(scene,camera),shadows)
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
            it, last = iter(poses), None
            for i in range(self._subframes):
                pose = next(it)
                if pose is not last:                  # one that stays for several samples goes up once
                    (scene, camera), last = pose, pose
                    geometry = self._prepare(self._framed(scene,camera),shadows)
                result = self._sample(scene,camera,shadows,i,frame_time,geometry)
            return result

    def sweep(self, opening, closing, frame_time, *, within=1, shadows=True):
        """Start a frame from the two poses at either end of its exposure.

        Both poses go up once and the GPU makes every sample between them, so
        32 samples cost the host the same as two. The objects must match one
        to one: the same order, and the same layout in meshes that deform.
        `within` is the share of the way between them, around its middle, that is exposed.
        """
        (first, a), (last, b) = opening, closing
        with self._lock:
            geometry = self._pair(first, last, a, b, shadows)
            # Visit the lens in a scattered order. In step with the shutter it
            # would open as time passed and drag the blur to one end.
            total = self._subframes
            stride = next((n for n in range(max(1, round(total*.382)), total) if np.gcd(n, total) == 1), 1)
            focus = [getattr(x, "focus_m", None) for x in (first, last)]
            lamps = [np.asarray(getattr(x, "lamps", ()), float) for x in (first, last)]
            if lamps[0].shape != lamps[1].shape:
                raise ValueError("Lamps may not appear or leave during a swept exposure")
            for i in range(total):
                k = .5+within*((i+.5)/self._subframes-.5)
                between = lambda x, y: (1-k)*np.asarray(x, float)+k*np.asarray(y, float)
                scene = copy(first)
                scene.surface_time = float(between(first.surface_time, last.surface_time))
                scene.sun = Sun(tuple(between(first.sun.direction, last.sun.direction)), float(between(first.sun.power, last.sun.power)),
                                tuple(between(first.sun.color, last.sun.color)))
                scene.ambient, scene.fog = float(between(first.ambient, last.ambient)), float(between(first.fog, last.fog))
                scene.horizon, scene.zenith = tuple(between(first.horizon, last.horizon)), tuple(between(first.zenith, last.zenith))
                for word in ("air", "clouds", "stars"):
                    if hasattr(first, word):
                        setattr(scene, word, float(between(getattr(first, word), getattr(last, word))))
                if lamps[0].size:
                    scene.lamps = blend(*lamps, k)
                if hasattr(first, "area_position"):
                    scene.area_position = tuple(between(first.area_position, last.area_position))
                if None not in focus:
                    scene.focus_m = float(between(*focus))
                lean = {"roll": float(between(a.roll, b.roll))} if hasattr(a, "roll") else {}
                camera = replace(a, eye=tuple(between(a.eye, b.eye)), target=tuple(between(a.target, b.target)),
                                 fov=float(between(a.fov, b.fov)), **lean)
                result = self._sample(scene, camera, shadows, i, frame_time, geometry, k, i*stride % total)
            return result

    def _framed(self, scene, camera):
        """The scene without the copies nobody sees. A frozen pose keeps them all for the next camera."""
        if not self._stays or getattr(scene, "_static_token", None) is not None or not any(hasattr(x, "records") and not x.casts_shadow for x in scene.objects):
            return scene
        matrix, scene = camera.matrix(self.width/self.height), copy(scene)
        scene.objects = [self._cut(_seen(x, matrix, scene.reflection_z), x)[0] if hasattr(x, "records") and not x.casts_shadow else x
                         for x in scene.objects]
        return scene

    @staticmethod
    def _cut(keep, *swarms):
        """Swarms without the copies outside the frame and its reflection."""
        shown = int(keep.sum())
        if getattr(swarms[0], "traced", True):         # a mirror can still show them, so they go last and are not drawn
            keep = np.argsort(~keep, kind="stable")
        parts = [x.subset(keep) for x in swarms]
        parts[0].shown = shown
        return parts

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
            if getattr(getattr(x.mesh, "rest", x.mesh), "paint", None) is not getattr(getattr(y.mesh, "rest", y.mesh), "paint", None):
                raise ValueError("Pictures may not change during a swept exposure")
            if self._stays and hasattr(x, "records") and not x.casts_shadow:
                starts[i], ends[i] = self._cut(_seen(x, views[0], plane) | _seen(y, views[1], plane), x, y)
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
            aperture = getattr(scene, "aperture_mm", 0) if self._aperture is None else self._aperture      # a scene can open its own lens
            if aperture:
                # Off-axis thin lens. Translate the pupil and counter-shift
                # projection so all rays agree on the chosen focal plane.
                at = i if lens is None else lens
                radius = .0005*aperture*np.sqrt((at//2+.5)/((total+1)//2))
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
        records, handles, casts, shaded, sun, _, *closing = geometry
        if not i:
            self._sunlit, self._parts = None, 0
        if sun and not self._parts:
            # Draw the shadows again and again through the exposure, each time from another
            # point of the sun and another moment, as often as the size of the scene allows.
            near = sun.fit(scene, eye, camera.target, camera.fov, self.width/self.height, self._shadow)[2]
            work = float((sun.triangles*sum(near >> k & 1 for k in range(6))).sum())
            self._parts = int(np.clip(_SHADOW_WORK/max(1., work), 1, total))
        if sun and (part := i*self._parts//total, id(sun)) != self._sunlit:
            self._light = sun.fit(scene, eye, camera.target, camera.fov, self.width/self.height, self._shadow, part, self._parts)
            self._sunlit = part, id(sun)
        light, levels, within = self._light if sun else (np.eye(4), np.array([[1, 1, 0, 0]]+[[0, 0, 2, 2]]*5), None)
        known = self._uploaded is geometry
        if known:
            self._device["geometry_reuses"] += 1
        swept = bool(closing) and not known

        lamps = np.asarray(getattr(scene, "lamps", ()), "f4").reshape(-1, 4, 4)
        if len(lamps) > 64 or not np.isfinite(lamps).all():
            raise ValueError("Use up to 64 lamps with finite settings")

        def view(matrix, position, mirror_mode):
            # Layout matches CoreView in Core.metal, with column-major matrices.
            values = np.zeros((285, 4), "f4")
            values[22, :2] = len(lamps), getattr(scene, "air", 0)
            values[23:29] = levels
            values[29:29+4*len(lamps)] = lamps.reshape(-1, 4)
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
                closing[1].ctypes.data if swept and closing[1] is not None else None,
                None if within is None else within.ctypes.data, error, len(error),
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
