"""Native Metal port of Ashen Core 0.1.0rc6 renderer.py.

Copyright 2026 Nick, Apache-2.0. See Ashen Core/NOTICE and LICENSE.txt.
Meshes stay on the GPU in their own coordinates. Each pose sends one short
record per object, and the GPU places, shades and traces the shared meshes.
"""
import ctypes as ct
from contextlib import suppress
from copy import copy
from dataclasses import replace
from functools import cache, lru_cache, partial
from hashlib import blake2b, sha256
from itertools import pairwise, product
import os
from pathlib import Path
import shutil
from threading import RLock
import time
from weakref import finalize, ref

import numpy as np

from studio import crew
from studio.matter import mirrors
from studio.flatten import finishes, mirror, motion_ids, packed_optics, same_particles
from .scene import Camera, Scene, Sun, unit, vector, view_matrix

_MAC = Path(__file__).resolve().parents[1]
RECORD = 36                                        # numbers that say how one object is drawn, the first ones of Object in Core.mm
_SHADOW_WORK = 6e7                                 # triangles the sun may draw for one frame
_STILL = .06                                       # metres within which something lies in the mirror, as coreStill in Core.metal


def _path_range(paths, subframes, i):
    """How many paths this look takes, and where they start in the whole exposure."""
    each, more = divmod(paths, subframes)
    return each + (i < more), i*each + min(i, more)


def shutter_moment(paths, subframes, i):
    if not paths: return (i+.5)/subframes
    count, first = _path_range(paths, subframes, i)
    return (first+.5*count)/paths


class _Stopped(Exception):
    """Metal stopped a draw before its last band."""


def _failure(error):
    message = error.value.decode(errors="replace")
    if "SubmissionsIgnored" in message:
        return crew.Refused("macOS takes no more graphics work from this process. Run the same command again.")
    return RuntimeError(message)


@cache
def _library():
    dylib = _MAC.parent / ".build/ashen.dylib"
    if not dylib.is_file():
        raise RuntimeError("Run the Mac launcher once to build .build/ashen.dylib")
    lib = ct.CDLL(str(dylib))
    ptr, uint, size, char = ct.c_void_p, ct.c_uint, ct.c_size_t, ct.c_char_p
    lib.ashen_core_create.argtypes = [uint, uint, uint, uint, char, char, size, uint, uint, uint, char]
    lib.ashen_core_create.restype = ptr
    lib.ashen_matter.argtypes = [ptr, ptr, uint, ptr, uint, char, size]
    lib.ashen_core_draw.argtypes = [ptr, ptr, ptr, ptr, ptr, size, ptr, ptr, ct.c_int, ptr, ptr, ptr, char, size]
    lib.ashen_core_draw.restype = ct.c_int
    lib.ashen_core_gather.argtypes = [ptr, uint, uint, uint, uint, uint, char, size]
    lib.ashen_core_read.argtypes = [ptr, uint, ptr, char, size]
    lib.ashen_core_read.restype = ct.c_int
    lib.ashen_core_forget.argtypes = [ptr, ct.c_int, char, size]
    lib.ashen_core_forget.restype = ct.c_int
    lib.ashen_mesh_create.argtypes = [ptr, ptr, ptr, ptr, ptr, uint, size, size, char, size]
    lib.ashen_mesh_create.restype = ptr
    lib.ashen_mesh_bind.argtypes = [ptr, ptr, ptr, ct.c_int, char, size]
    lib.ashen_mesh_bind.restype = ct.c_int
    lib.ashen_mesh_join.argtypes = [ptr, ptr, ptr, size, ptr, char, size]
    lib.ashen_mesh_join.restype = ct.c_int
    lib.ashen_mesh_pose.argtypes = [ptr, ptr, ptr, size, ptr, size, ptr, size, char, size]
    lib.ashen_mesh_pose.restype = ptr
    lib.ashen_mesh_hair.argtypes = [ptr, ptr, ptr, ptr, size, char, size]
    lib.ashen_mesh_hair.restype = ptr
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
    lib.ashen_mesh_mark.argtypes = [ptr, ptr, ptr, size]
    lib.ashen_mesh_mark.restype = ct.c_int
    lib.ashen_mesh_skin.argtypes = [ptr, ptr, ptr, uint, ptr, size, char, size]
    lib.ashen_mesh_skin.restype = ct.c_int
    lib.ashen_mesh_move.argtypes = [ptr, ptr, ptr, size, ptr, size, char, size]
    lib.ashen_mesh_move.restype = ptr
    lib.ashen_mesh_read.argtypes = [ptr, ptr]
    lib.ashen_mesh_read.restype = None
    lib.ashen_mesh_release.argtypes = [ptr, ptr]
    lib.ashen_mesh_release.restype = None
    lib.ashen_mesh_matches.argtypes = [ptr, ptr, ptr, ptr, ptr]
    lib.ashen_mesh_matches.restype = ct.c_int
    lib.ashen_mesh_bounds.argtypes = [ptr, ptr, ptr, size, ptr]
    lib.ashen_mesh_bounds.restype = None
    lib.ashen_core_started.argtypes = [ptr, char, size]
    lib.ashen_core_close.argtypes = [ptr]
    lib.ashen_core_close.restype = None
    lib.ashen_core_features.argtypes = [char, size]
    lib.ashen_core_features.restype = uint
    lib.ashen_core_hevc.argtypes, lib.ashen_core_hevc.restype = [], uint
    lib.ashen_core_worked.argtypes = [ptr, size]
    lib.ashen_core_worked.restype = size
    lib.ashen_core_stats.argtypes = [ptr, ct.POINTER(uint)]
    lib.ashen_core_stats.restype = None
    return lib


@cache
def capabilities():
    name = ct.create_string_buffer(512)
    flags = _library().ashen_core_features(name, len(name))
    return dict(device=name.value.decode(errors="replace"), ray_tracing=bool(flags & 1),
                metalfx_spatial=bool(flags & 2))


@cache
def hevc():
    """Whether the chip writes HEVC. Tried at 1080p."""
    return bool(_library().ashen_core_hevc())


@cache
def _store():
    """Where built shaders are kept for every later start, of this copy of Ashen or another. They and what earlier versions
    piled up in .build together stay under a twentieth of the free disk, 1.5 GB at most. What was used longest ago goes."""
    build = _MAC.parent/".build"
    folder = Path.home()/"Library/Caches/Ashen/shaders"           # the app keeps its own things beside this
    try:
        folder.mkdir(parents=True, exist_ok=True)
    except OSError:
        folder = build
    files = []
    for path in {*folder.glob("metal-*"), *(p for kind in ("metal", "cut", "stride", "fold") for p in build.glob(kind+"-*"))}:
        with suppress(OSError):                                 # another process may tidy at the same time
            stat = path.stat()
            files.append((stat.st_mtime, stat.st_size, path))
    room = min(1.5e9, shutil.disk_usage(folder).free/20)
    for _, size, path in sorted(files, reverse=True):
        room -= size
        if room < 0:
            with suppress(OSError):
                path.unlink()                                   # one that is being read stays whole for its reader
    return folder


@lru_cache(maxsize=4096)
def _finish(mat, casts, alive=0, holds=0., mixed=False):
    """Material fields in record order, colour in linear light."""
    return (mat.reflection, getattr(mat, 'emission', 0), getattr(mat, 'tag', 0),
            *mat.linear_rgb(), packed_optics(mat, casts),
            mat.roughness, mat.metallic, getattr(mat, "matter", 0) or (-float(alive) if alive else 32. if mixed else mat.grain), holds,
            0,0,0,0)


def _shines(scene):
    """How strongly everything that gives light shines and in what colour, each thing in its place."""
    lamps, glows = (np.asarray(getattr(scene, k, ()), float).reshape(-1, 4, 4)[:, 2, :3].ravel() for k in ("lamps", "glows"))
    def own(x):
        if hasattr(x, "records"):
            r = x.records[x.records[:, 19] > 0]
            return *(r[:, 19:20]*r[:, 24:27]).max(0, initial=0), r[:, 19].max(initial=0)
        glow = getattr(x.material, "emission", 0)
        return *(glow*np.array(x.material.linear_rgb()) if glow else (0, 0, 0)), glow
    each = [(r[:, 19:20]*r[:, 24:27]).ravel() for r in (x.records for x in scene.objects if hasattr(x, "records")) if r[:, 19].any()]
    return (lamps, glows, np.array([own(x) for x in scene.objects], float).ravel(), np.array([*np.multiply(scene.sun.color, scene.sun.power), scene.ambient, *scene.horizon, *scene.zenith], float)), each


def _flashes(a, b):
    """Whether some light shines more than twice as strongly in one of two moments. Where the lights themselves differ nobody can say,
    but the copies in a swarm come and go, and then only the brightest of them counts."""
    far = lambda x, y: np.any(np.maximum(x, y) > 2*np.minimum(x, y)+.05)
    return any(len(x) != len(y) or far(x, y) for x, y in zip(a[0], b[0])) or any(len(x) == len(y) and far(x, y) for x, y in zip(a[1], b[1]))


def _rays(item, mixed=None):
    """Bit 0 casts a sun shadow, bit 1 hides the object from traced rays. Bit 2 is for copies only rays can meet, bit 3 for
    light, and the next two for a material that mirrors."""
    mat = getattr(item, "material", None)
    if mixed is None: mixed = finishes(item.mesh)
    flags = mirrors(mat, mixed) if mixed or getattr(mat, "matter", 0) else 0
    return bool(item.casts_shadow) + 2*(not getattr(item, "traced", True)) + 8*bool(getattr(item, "light", False)) + 16*flags


def _wear(renderer, handle, worn, turned, seen=None, lit=False):
    """Lay the pictures of a figure on a mesh, or tell a pose of it how far head and trunk have turned."""
    more = getattr(worn.set, "raised", None)             # pictures it wears only as an arm goes up
    error, turned, kind = ct.create_string_buffer(1024), np.ascontiguousarray(turned, "f4"), np.array([worn.cut, worn.features, len(worn.set.pictures)+(0 if more is None else len(more.pictures)), getattr(worn.set, "swing", 0), lit], np.int32)
    if turned.shape != (4, 4):
        raise ValueError("A figure that wears pictures needs the middle and the turn of its head and its trunk")
    if seen is not None:
        seen = np.ascontiguousarray(seen if more is None else np.concatenate((seen, more.seen), 1))
        if seen.dtype.itemsize != 10 or seen.ndim != 2 or seen.shape[1] != kind[2]:
            raise ValueError("Every vertex needs its place on every picture")
    if renderer._lib.ashen_mesh_wear(renderer._handle, handle, renderer._worn(worn.set), None if seen is None else seen.ctypes.data,
                                     turned.ctypes.data, kind.ctypes.data, error, len(error)):
        raise _failure(error)


class _Upload:
    """The GPU copy of one Mesh, and the arrays it was made from."""

    def __init__(self, renderer, mesh, arrays):
        self.arrays = arrays
        points, normals, extra, corners = arrays
        self._read()
        # Read-only arrays cannot change under us. Check the others each pose.
        self.fixed = all(a is None or not a.flags.writeable for a in arrays)
        self.count = len(points)
        detail = 0 if extra is None else 1 if extra.ndim == 1 else extra.shape[1]
        if extra is not None and self.data[2].size != self.count*detail:
            raise ValueError("Surface detail needs one plume seed, three floats of a wrap or six floats per vertex")
        error = ct.create_string_buffer(1024)
        self.triangles = (self.count if corners is None else len(corners))//3
        self.handle = renderer._lib.ashen_mesh_create(
            renderer._handle, *self._pointers(), detail, self.count,
            0 if corners is None else len(corners), error, len(error))
        if not self.handle:
            raise _failure(error)
        if hasattr(mesh, "wrap"):
            self.paint = renderer._paint(mesh.paint)
            renderer._lib.ashen_mesh_paint(self.handle, self.paint)
        if getattr(mesh, "worn", None) is not None:
            _wear(renderer, self.handle, mesh.worn, mesh.worn.still, mesh.worn.seen)
        if self.fixed:
            self.data = [self.data[0], None, None, None]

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


def _amounts(rows):
    """How much a pose takes of each shape: its first row in the table, how many, and the amount."""
    return np.array([tuple(a) for a in rows], [("first", "<u4"), ("count", "<u4"), ("amount", "<f4")])


class _Posed:
    """A mesh its bones have bent on the GPU. It holds the mesh at rest that it shares."""

    def __init__(self, renderer, mesh):
        rest, self.bones = renderer._mesh(mesh.rest), np.ascontiguousarray(mesh.bones, "f4")
        error, lib, self.rest = ct.create_string_buffer(1024), renderer._lib, rest
        if getattr(rest, "bound", None) is not mesh.bind:
            if len(mesh.bind) != rest.count or mesh.bind.dtype.itemsize != 36 or mesh.bind["bone"].max(initial=0) >= len(self.bones):
                raise ValueError("Every vertex needs a place on the bones")
            if lib.ashen_mesh_bind(renderer._handle, rest.handle, np.ascontiguousarray(mesh.bind).ctypes.data, getattr(mesh, "alive", 0) != 11, error, len(error)):
                raise _failure(error)
            join = getattr(mesh.rest, "join", None)
            if join is not None and lib.ashen_mesh_join(renderer._handle, rest.handle, join[0], len(join[0]), np.ascontiguousarray(join[1], "u1").ctypes.data, error, len(error)):
                raise _failure(error)
            rest.bound = mesh.bind
        moves = _amounts(getattr(mesh, "amounts", ())); looks = getattr(mesh.rest, "looks", None)      # what its face does
        if len(moves) and getattr(rest, "looks", None) is not looks:
            if looks is None or looks.dtype.itemsize != 28 or looks["at"].max(initial=0) >= rest.count: raise ValueError("A shape moves a vertex that is not there")
            if lib.ashen_mesh_skin(renderer._handle, rest.handle, None, 0, np.ascontiguousarray(looks).ctypes.data, len(looks), error, len(error)): raise _failure(error)
            rest.looks = looks
        bodies = np.flatnonzero(self.bones[:getattr(mesh, "kept", None), 17, 0] > 0).astype("u4")
        self.handle = lib.ashen_mesh_pose(renderer._handle, rest.handle, self.bones.ctypes.data, len(self.bones), bodies.ctypes.data, len(bodies), moves.ctypes.data, len(moves), error, len(error))
        if not self.handle:
            raise _failure(error)
        if getattr(mesh.rest, "worn", None) is not None:
            _wear(renderer, self.handle, mesh.rest.worn, getattr(mesh, "turned", mesh.rest.worn.still), lit=getattr(mesh, "lit", False))
        # The light only needs to know how far the body reaches.
        self.reach = np.ascontiguousarray(mesh.reach, "f4")
        self.address, self.count, self.triangles = self.reach.ctypes.data, len(self.reach), rest.triangles

    def current(self, renderer, arrays):
        return True


class _Hair:
    """A shared cut and the pose of the chest relative to the head, at one end of the shutter."""
    def __init__(self, renderer, mesh):
        rest = self.rest = renderer._mesh(mesh.hair_rest)
        error, pose, ground = ct.create_string_buffer(1024), mesh.pose, mesh.ground
        self.handle = renderer._lib.ashen_mesh_hair(renderer._handle, rest.handle, pose.ctypes.data,
                                                    None if ground is None else ground.ctypes.data, 0 if ground is None else len(ground), error, len(error))
        if not self.handle: raise _failure(error)
        self.reach = mesh.bounds()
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
                raise _failure(error)
            rest.bound, rest.looks = mesh.skin, mesh.shapes
            rest.most = 0 if skin is None else int(skin[:, :skin.shape[1]//2].max(initial=0))
        bones = np.empty((0, 3, 4), "f4") if mesh.bones is None else np.ascontiguousarray(mesh.bones, "f4")
        if mesh.bones is not None and rest.most >= len(bones):
            raise ValueError("Every vertex needs a place on the bones")
        moves = _amounts(mesh.amounts)
        self.handle = lib.ashen_mesh_move(renderer._handle, rest.handle, bones.ctypes.data, len(bones),
                                          moves.ctypes.data, len(moves), error, len(error))
        if not self.handle:
            raise _failure(error)
        self.reach = np.ascontiguousarray(mesh.positions, "f4")
        self.address, self.count, self.triangles = self.reach.ctypes.data, len(self.reach), rest.triangles

    def current(self, renderer, arrays):
        return True


def _detail(mesh):
    """What each vertex of a mesh brings besides its place and normal."""
    return next((getattr(mesh, name) for name in ("wrap", "lying", "surface", "smoke") if hasattr(mesh, name)), None)


def _layout(mesh):
    """How a mesh lies on the chip. Only between two that lie alike does each vertex have a way to go."""
    mesh = getattr(mesh, "hair_rest", getattr(mesh, "rest", mesh))
    more = _detail(mesh)
    return len(mesh.positions), 0 if more is None else 1 if more.ndim == 1 else more.shape[1]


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
        # Hold the wood's shadow maps still through a short move in steady light.
        if parts==1 and hasattr(scene,"wood"):
            start,aim,angle = scene.wood
            if np.linalg.norm(eye-start)+np.linalg.norm(np.subtract(target,aim))<.25*np.linalg.norm(np.subtract(aim,start)):
                eye,target,fov = np.asarray(start),aim,angle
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


def _rows(item):
    """What each copy goes by however many others come, go or are left out, or None for a single thing."""
    ids = motion_ids(item)
    return getattr(item, "rows", None) if ids is None else ids


def _close(size, *moments):
    """The pieces with a finer cut that are seen large enough for it, at either end of an exposure, so that both ends take the same."""
    near, (width, height) = set(), size
    for scene, camera in moments:
        view = None
        for i, item in enumerate(scene.objects):
            for j, (at, dots, _) in getattr(item.mesh, "closer", {}).items():
                if view is None:
                    view = np.asarray(camera.matrix(width/height), float)
                    ahead, off = view[3, :3], view[:2, :3] @ view[3, :3]
                    wide = np.linalg.norm(view[:2, :3]-off[:, None]*ahead, axis=1)                    # half the picture for a metre at a depth of one
                    corner = 1/np.sqrt(1+(((1+abs(off))/wide)**2).sum())
                M = item.records[:, :12].reshape(-1, 3, 4) if hasattr(item, "records") else np.column_stack((item.transform, item.position))[None]
                turn = getattr(item.mesh, "turned", {}).get(j, (np.eye(3),))[0]
                grown = np.linalg.norm(M[:, :, :3] @ turn, ord=2, axis=(1, 2))
                p = M[:, :, :3] @ at+M[:, :, 3]
                # What is in the picture lies no less deep than its corner. Whoever stands behind the lens may still be seen in a mirror.
                deep = np.maximum(p @ ahead+view[3, 3], np.linalg.norm(p-camera.eye, axis=1)*corner)-.42*grown      # the nearest of it is before its middle
                if (height/2*wide[1]*grown > dots*deep).any(): near.add((getattr(item, "known_as", None) or i, j))
    return near


def _pieces(scene, near=(), known=None):
    """The scene with everybody whose skin, eyes and hair have a drawing of their own taken apart, and those `near` in their finer
    cut. The first piece takes the place of the whole and the others come after all else, so everything keeps its number. `known`
    gives the same for the same object."""
    whole = [(i, item) for i, item in enumerate(scene.objects) if getattr(item.mesh, "pieces", None)]
    if not whole: return scene
    known, objects = {} if known is None else known, list(scene.objects)
    finer = {(i, j): cut for i, item in whole if id(item) not in known for j, (*_, cut) in getattr(item.mesh, "closer", {}).items() if (getattr(item, "known_as", None) or i, j) in near}
    finer = dict(zip(finer, crew.several(list(finer.values()))))
    for i, item in whole:
        if id(item) not in known:
            name = getattr(item, "known_as", None) or i
            known[id(item)] = made = []
            for j, mesh in enumerate(item.mesh.pieces):
                piece = copy(item)
                if (i, j) in finer:
                    mesh = mesh.finer(finer[i, j]) if hasattr(mesh, "finer") else finer[i, j]
                piece.mesh, piece.known_as = mesh, f"{name}/{j}" if j else name
                turn, shift = getattr(item.mesh, "turned", {}).get(j, (None, None))
                if hasattr(item, "records"):
                    piece.records = item.records.copy()
                    if not piece.records[:, 30].max(initial=0) >= 32: piece.records[:, 30] = -getattr(mesh, "alive", 0)
                    if turn is not None:
                        place, normal = piece.records[:, :12].reshape(-1, 3, 4), piece.records[:, 12:24].reshape(-1, 3, 4)
                        place[:, :, 3] += place[:, :, :3] @ shift
                        place[:, :, :3], normal[:, :, :3] = place[:, :, :3] @ turn, normal[:, :, :3] @ turn
                elif turn is not None:
                    piece.transform, piece.position = item.transform @ turn, item.position+item.transform @ shift
                made.append(piece)
        objects[i], *rest = known[id(item)]
        objects += rest
    scene = copy(scene)
    scene.objects = objects
    return scene


def _names(items):
    """A number for each copy by which a film finds it again in the pictures around. Few share one, and never for long."""
    out = []
    for i, item in enumerate(items):
        own = int.from_bytes(blake2b(str(getattr(item, "known_as", None) or i).encode(), digest_size=4).digest(), "little")
        rows = _rows(item)
        rows = np.arange(getattr(item, "count", 1)) if rows is None else rows
        if rows.dtype.names:
            # Only the short name in the picture is hashed. Motion itself matches the full pair.
            stamp = rows["born"].view(np.uint64)*0x9e3779b97f4a7c15
            rows = rows["copy"].astype(np.uint64) ^ (stamp >> 32)
        out.append((own+rows.astype(np.uint64)*2654435761 & 0xffffffff)*40503 >> 16)
    return (np.concatenate(out) % 30720).astype(np.uint32)


def _mirror(scene, eye):
    """How high the mirrored picture lies that serves all flat water. Where a stream runs into it, rays follow every slope."""
    return None if getattr(scene, "runs", False) else mirror(scene, eye)


def _sides(swarm, view, plane):
    """Which sides of the frame each copy clears, directly and in the water below it."""
    p, reach = swarm.records[:, 3:12:4], swarm.reach
    sides = np.array([view[3]+s*view[k] for k in (0, 1) for s in (1, -1)]+[view[3]+view[2]])
    sides = (sides/np.linalg.norm(sides[:, :3], axis=1, keepdims=True)).astype("f4")
    inside = lambda q: (q @ sides[:, :3].T + sides[:, 3]) > -1.05*reach[:, None]
    yield inside(p)
    if plane is not None:                              # only what stands above the water shows in it
        yield np.column_stack((inside(p*np.float32([1, 1, -1])+np.float32([0, 0, 2*plane])), p[:, 2]+reach > plane))


def _seen(swarm, view, plane, closing=None):
    # A streak can start off one side and end off the other. Cull only beyond the same edge at both ends.
    sides = _sides(swarm, view, plane)
    if closing:
        sides = (a | b for a, b in zip(sides, _sides(*closing, plane)))
    keep = next(sides).all(axis=1)
    if plane is not None:
        keep |= next(sides).all(axis=1)
    return keep


def blend(x, y, k):
    """Lamps part of the way from one pose to another. A spotlight that turns keeps its strength."""
    lamps = (1-k)*np.asarray(x, float)+k*np.asarray(y, float)
    lamps[:, 3, :3] /= np.maximum(1e-9, np.linalg.norm(lamps[:, 3, :3], axis=1, keepdims=True))
    return lamps


def _redraw(item):
    """The poses are already made, including any edits that have not been saved yet."""
    from studio import matter
    settings, inner, recipes, (method, args, options) = item
    matter.inner.update(inner)
    matter.recipes[:] = recipes
    with Renderer(**settings) as renderer:
        return getattr(renderer, method)(*args, **options)()


class Renderer:
    """Offscreen Metal renderer. Returns top-down RGB8 or RGB16, or packed P010 for HDR video."""

    draws_pieces = True

    @staticmethod
    def remembers(source=None):
        """Whether Film can light a moment once and keep it for the frames around it. Not where a shader drops samples, which
        looks different in each."""
        source = source.encode() if isinstance(source, str) else source
        return bool((source is None or b"// ASHEN_MOVE" in source and b"// ASHEN_VEILED" not in source) and capabilities()["ray_tracing"])

    def __init__(self, width=1280, height=720, shadow_size=1536, samples=4, *, source=None,
                 lighting="raster", gi_samples=8, scale="native", hdr=False, sdr_bits=8, exposure=0,
                 subframes=1, aperture=None, focus=None, bloom=None, detail=0, auto_aperture=False, paths=None):
        if not all(isinstance(n, int) and 0 < n <= 16384 for n in (width, height, shadow_size)):
            raise ValueError("Metal dimensions and shadow size must be integers from 1 to 16384")
        if not isinstance(samples, int) or samples not in (1, 2, 4):
            raise ValueError("Expected 1, 2 or 4 samples")
        if lighting not in ("raster", "reflections", "gi", "paths") or scale not in ("native", "quality", "performance"):
            raise ValueError("Unknown lighting or MetalFX mode")
        if type(subframes)!=int or not 1<=subframes<=128 or not 0<=(aperture or 0)<=150:
            raise ValueError("Use 1–128 subframes and a lens opening from 0 to 150 mm")
        if lighting == "paths":
            if paths is None: paths = 128
            if type(paths) != int or not 2 <= subframes <= paths <= 16384 or samples != 1:
                raise ValueError("Use samples=1, 2 to 128 subframes and one path or more per subframe up to 16384 paths in total")
        elif paths is not None:
            raise ValueError("Omit paths unless lighting=paths")
        if type(gi_samples) != int or not 1 <= gi_samples <= 64 or not -6 <= exposure <= 6:
            raise ValueError("Use 1 to 64 diffuse samples and exposure from -6 to 6")
        if hdr and (width % 2 or height % 2):
            raise ValueError("HDR video requires even dimensions")
        factor = {"native": 1, "quality": .75, "performance": .5}[scale]
        self._internal = tuple(max(1, round(n * factor)) for n in (width, height))
        self._size = (width, height)
        self._trace = lighting != "raster"
        if sdr_bits not in (8, 10, 12) or hdr and sdr_bits != 8:
            raise ValueError("Choose 8, 10 or 12 bits for SDR only")
        self._hdr, self._deep = hdr, sdr_bits > 8
        self._paths = paths
        self._gi = gi_samples if lighting == "gi" else 0
        self._exposure = 2.0**exposure
        if (aperture and subframes<2) or (focus is not None and (not aperture or not .001<=focus<=10000)):
            raise ValueError("Lens focus requires a positive aperture and multiple subframes")
        if not 0<=detail<=1 or (bloom is not None and not 0<=bloom<=1):
            raise ValueError("Bloom and detail must be in [0,1]")
        self._subframes, self._aperture, self._focus = subframes, aperture, focus
        self._auto_aperture = auto_aperture or aperture is None
        rank = np.arange(subframes)
        # Stratify each axis. Scramble both relative to time so motion along
        # a horizontal or vertical edge cannot cancel the pixel jitter.
        order = lambda step: np.argsort(np.argsort((rank*step) % 1))
        self._offsets = (np.column_stack((order(.754877666),order(.569840291)))+.5)/subframes-.5
        self._bloom, self._detail = bloom or 0, detail
        film = self._film = subframes>1 or bloom is not None or detail>0
        linear = film or self._trace or hdr or scale != "native" or exposure != 0
        flags = int(self._trace) | (256 if self._paths else 2 if self._gi else 0) | (4 if linear else 0) | (8 if hdr else 0)
        flags |= (16 if film else 0) | (32 if subframes>1 and not self._paths else 0)
        # Keep Standard’s display curve even when its colour target needs more precision.
        flags |= {8: 0, 10: 64, 12: 128}[sdr_bits]
        self._settings = dict(width=width, height=height, shadow_size=shadow_size, samples=samples, source=source,
                              lighting=lighting, gi_samples=gi_samples, scale=scale, hdr=hdr, sdr_bits=sdr_bits, exposure=exposure,
                              subframes=subframes, aperture=aperture, focus=focus, bloom=bloom, detail=detail, auto_aperture=auto_aperture, paths=paths)
        self._lock = RLock()
        self._geometry_key = self._packed = self._uploaded = self._sunlit = None
        self._shadow = shadow_size
        self._meshes = {}
        self._paints = {}
        self._gone = []
        self._outputs = [0, 1, 2]
        self._ring = {}            # the moment each kept look shows
        self._flight = []          # frames under way: how to draw each, the output it goes to and its pixels once they are here
        self._lib = _library()
        if source is None:
            source = (_MAC / "metal/Core.metal").read_bytes().replace(b"// CORE_NATURE", (_MAC / "metal/Nature.metal").read_bytes()).replace(b"// CORE_FOLDS", (_MAC / "metal/Folds.metal").read_bytes()).replace(b"// CORE_PATHS", (_MAC / "metal/Paths.metal").read_bytes())
        self.shader_sha256 = sha256(source).hexdigest()
        # Code of a shot that moves things on the GPU can bring them into the frame from anywhere.
        self._stays = b"// ASHEN_MOVE" in (source.encode() if isinstance(source, str) else source)
        info = ct.create_string_buffer(16384)
        cache = _store() / ("metal-"+self.shader_sha256[:24])
        self._handle = self._lib.ashen_core_create(*self._internal, shadow_size, samples,
                                                   source, info, len(info), width, height, flags, bytes(cache))
        name = info.value.decode(errors="replace")
        if not self._handle:
            raise _failure(info)
        self._release = finalize(self, self._lib.ashen_core_close, self._handle)
        self._device = dict(backend="Metal", name=name, samples=samples, shadow_size=shadow_size,
                            lighting=lighting, gi_samples=self._gi, exposure=exposure,
                            scene_format="RGBA16Float" if linear or self._deep else "RGBA8Unorm",
                            internal_size=self._internal, output_size=self._size,
                            scaler="MetalFX spatial" if self._internal != self._size else "none",
                            pixel_format="P010" if hdr else "RGB16" if self._deep else "RGB8", geometry_packs=0, geometry_reuses=0)
        if film:
            self._device.update(subframes=subframes, aperture_mm=aperture or 0,
                                focus_m=focus or "target", bloom=self._bloom, detail=detail)
        if self._paths: self._device["paths"] = paths

    def started(self):
        """Wait until the shader is built, or say what is wrong in it."""
        with self._lock:
            if not self._release.alive: raise RuntimeError("Renderer has been closed")
            error = ct.create_string_buffer(4096)
            if self._lib.ashen_core_started(self._handle, error, len(error)):
                raise _failure(error)

    @property
    def width(self):
        return self._size[0]

    @property
    def height(self):
        return self._size[1]

    @property
    def device(self):
        with self._lock:
            if self._release.alive and (self._trace or self._device.get("daylight")):
                stats = (ct.c_uint * 2)()
                self._lib.ashen_core_stats(self._handle, stats)
                self._device.update(acceleration_builds=stats[0], ray_pass_frames=stats[1])
            return self._device.copy()

    @staticmethod
    def worked():
        """When the chip had work of this process since the last call, as pairs of seconds of the monotonic clock."""
        spans = np.empty((4096, 2))
        return [tuple(s) for s in spans[:_library().ashen_core_worked(spans.ctypes.data, len(spans))].tolist()]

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

    def _mesh(self, mesh, marks=None):
        """Upload a mesh the first time it appears. It leaves with the object. What blows have marked has a copy of its own."""
        mesh = getattr(mesh, "geometry", mesh)
        key = id(mesh) if marks is None else (id(mesh), id(marks))
        hair = hasattr(mesh, "hair_rest")
        if hair and mesh.unmoved:
            rest = self._mesh(mesh.hair_rest, marks)
            if mesh.hair_rest.box[:, 2].min() < mesh.pose[3, 3]:
                self._lib.ashen_mesh_hair(self._handle, rest.handle, None, None, 0, None, 0)
            return rest
        bent = hair or hasattr(mesh, "bones")
        arrays = None if bent else (mesh.positions, mesh.normals,
                  _detail(mesh),
                  getattr(mesh, "corners", None))
        entry = self._meshes.get(key)
        if entry is not None:
            if entry.current(self, arrays):
                if isinstance(entry, _Posed): entry.rest.posed = ref(entry)
                return entry
            self._lib.ashen_mesh_release(self._handle, entry.handle)
            del self._meshes[key]
        entry = _Hair(self, mesh) if hair else _Moved(self, mesh) if hasattr(mesh, "skin") else _Posed(self, mesh) if bent else _Upload(self, mesh, arrays)
        if marks is not None and self._lib.ashen_mesh_mark(self._handle, entry.handle, marks.table.ctypes.data, marks.table.nbytes):
            self._lib.ashen_mesh_release(self._handle, entry.handle)
            raise RuntimeError("Not enough memory for the marks on a thing")
        gone = self._gone
        # The callback may run on any thread. Free the memory at the next pose.
        entry.watch = [ref(x, lambda _: gone.append((key, entry_ref()))) for x in (mesh, marks) if x is not None]
        entry_ref = ref(entry)
        self._meshes[key] = entry
        if isinstance(entry, _Posed): entry.rest.posed = entry_ref
        return entry

    def bent(self, rest):
        """Points and normals of a body as the last picture had it, bent by its bones, in the order it has at rest."""
        with self._lock:
            up = self._meshes.get(id(rest))
            one = getattr(up, "posed", lambda: None)()
            if one is None: raise ValueError("No picture of this body has been drawn yet")
            out = np.empty((2, up.count, 3), "f4")
            self._lib.ashen_mesh_read(one.handle, out.ctypes.data)
            return out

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
                raise _failure(error)
            gone = self._gone
            self._paints[key] = handle, ref(paint, lambda _: gone.append((key, None)))
        return self._paints[key][0]

    def _worn(self, coat):
        """The pictures a figure wears go up once and leave with it."""
        key = id(coat)
        if key not in self._paints:
            more = getattr(coat, "raised", None); start, even = coat.start, coat.even
            if more is not None: start, even = np.concatenate((start, more.start)), np.concatenate((even, np.zeros((len(more.pictures)*12, 4), "f4")))
            pictures = [np.ascontiguousarray(a, "u1") for a in (*coat.pictures, *(more.pictures if more is not None else ()))]
            pixels, sizes = (ct.c_void_p*len(pictures))(*[a.ctypes.data for a in pictures]), (ct.c_uint*(2*len(pictures)))(*[n for a in pictures for n in a.shape[1::-1]])
            start, even, rings, error = np.ascontiguousarray(start, "f4"), np.ascontiguousarray(even, "f4"), np.array(coat.rings, np.int32), ct.create_string_buffer(1024)
            handle = self._lib.ashen_worn_create(self._handle, pixels, sizes, len(pictures), start.ctypes.data, even.ctypes.data, rings.ctypes.data, error, len(error))
            if not handle:
                raise _failure(error)
            gone = self._gone
            self._paints[key] = handle, ref(coat, lambda _: gone.append((key, None))), self._lib.ashen_worn_release
        return self._paints[key][0]

    def _place(self, scene, shadows, *, names=True):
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
            return np.empty((0, RECORD), "f4"), None, None, False, None, items, None
        mixed = any(hasattr(item, "records") for item in items)
        if mixed:
            count = sum(item.count if hasattr(item, "records") else 1 for item in items)
        # Fill the final buffers in draw order. Each endpoint owns a separate snapshot.
        records = np.empty((count, RECORD), "f4")
        handles = np.empty(count, np.uint64)
        casts = np.empty(count, np.uint8)
        if mixed:
            sun = self._crowd(items, shadows, getattr(scene,"daylight",0), records, handles, casts)
        else:
            sun = self._singles(items, shadows, records, handles, casts)
        # Hold the objects so their meshes outlive this pose on the GPU.
        return records, handles, casts, sun is not None, sun, [item.mesh for item in items], _names(items) if names else None

    def _bounds(self, uploads, lit, turns):
        """Exact shadow bounds, before translation. Cache one turn per large immutable upload."""
        local = np.ascontiguousarray(turns[lit], "f4")
        box = np.empty((len(lit), 6), "f4")
        missing, save = [], []
        for j, i in enumerate(lit):
            mesh = uploads[i]
            # One full native scan block. Posed, skinned and writable geometry always goes through.
            if mesh.count >= 32768 and isinstance(mesh, _Upload) and mesh.fixed:
                key = local[j].tobytes()
                previous = getattr(mesh, "shadow_box", None)
                if previous is not None and previous[0] == key:
                    box[j] = previous[1]
                    continue
                save.append((mesh, key, j))
            missing.append(j)
        if missing:
            points = np.array([uploads[lit[j]].address for j in missing], np.uint64)
            sizes = np.array([uploads[lit[j]].count for j in missing], np.uint64)
            scan, result = (local, box) if len(missing)==len(lit) else (local[missing], np.empty((len(missing), 6), "f4"))
            self._lib.ashen_mesh_bounds(points.ctypes.data, sizes.ctypes.data, scan.ctypes.data,
                                        len(missing), result.ctypes.data)
            if result is not box: box[missing] = result
            for mesh, key, j in save: mesh.shadow_box = key, box[j].copy()
        return box

    def _singles(self, items, shadows, records, handles, casts):
        count = len(items)
        uploads = [self._mesh(item.mesh, getattr(item, "marks", None)) for item in items]
        handles[:] = [u.handle for u in uploads]
        turns = np.asarray([item.transform for item in items], float)
        places = np.asarray([item.position for item in items], float)
        grid = records[:, :12].reshape(count, 3, 4)
        grid[:, :, :3] = turns
        grid[:, :, 3] = places
        from studio.flatten import holds
        rows = []
        for i, item in enumerate(items):
            mixed = finishes(item.mesh)
            casts[i] = _rays(item, mixed)
            rows.append(_finish(item.material, item.casts_shadow, getattr(item.mesh, "alive", 0), holds(item), bool(mixed)))
        finish = np.array(rows, "f4")
        grid = records[:, 12:24].reshape(count, 3, 4)
        grid[:, :, :3] = np.linalg.inv(turns).transpose(0, 2, 1)
        grid[:, :, 3] = finish[:, :3]
        records[:, 24:] = finish[:, 3:]
        if self._paths:
            for i, item in enumerate(items):
                if hasattr(item, "bulb"):
                    # Rays see the drawn bulb. Its lamp alone lights the scene.
                    casts[i] = 0
                    records[i, 31] = -1-item.bulb
        lit = np.flatnonzero(casts & 1) if shadows else ()
        sun = None
        if len(lit):
            box = self._bounds(uploads, lit, turns)
            low, high = box[:, :3]+places[lit], box[:, 3:]+places[lit]
            spheres, triangles = np.zeros((count, 4)), np.zeros(count)
            spheres[lit, :3], spheres[lit, 3] = (low+high)/2, np.linalg.norm(high-low, axis=1)/2
            triangles[lit] = [uploads[i].triangles for i in lit]
            sun = _Sun(low.min(axis=0), high.max(axis=0), spheres, triangles)
        return sun

    def _crowd(self, items, shadows, daylight, records, handles, casts):
        """Join swarms, which bring their own records, with single objects."""
        suns, start, row = [], 0, 0
        while start < len(items):
            item, end = items[start], start+1
            if hasattr(item, "records"):
                upload = self._mesh(item.mesh)
                block = slice(row, row+item.count)
                records[block] = item.records
                handles[block] = upload.handle
                flags = _rays(item)
                if self._paths and hasattr(item, "bulb"):
                    flags = 0
                    records[block, 31] = -1-item.bulb
                if daylight and hasattr(item,"who"):  # the same moving silhouettes in windows and in the street
                    flags &= 0xfd
                casts[block] = flags
                casts[block][getattr(item, "shown", item.count):] |= 4
                sun = None
                if shadows and item.casts_shadow and item.count:
                    balls = getattr(item, "balls", None)
                    sun = _Sun(item.low, item.high, np.column_stack((item.records[:, 3:12:4], item.reach)) if balls is None else balls,
                               item.records[:, 35]-item.records[:, 29] if hasattr(item, "drawn") else np.full(item.count, upload.triangles))
            else:
                while end < len(items) and not hasattr(items[end], "records"):
                    end += 1
                block = slice(row, row+end-start)
                sun = self._singles(items[start:end], shadows, records[block], handles[block], casts[block])
            if shadows:
                count = block.stop-row
                suns.append(sun or _Sun(np.full(3, np.inf), np.full(3, -np.inf), np.zeros((count, 4)), np.zeros(count)))
            start, row = end, block.stop
        if suns and np.isfinite(low := np.min([s.low for s in suns],axis=0)).all():
            return _Sun(low, np.max([s.high for s in suns],axis=0), np.concatenate([s.spheres for s in suns]), np.concatenate([s.triangles for s in suns]))
        return None

    def _prepare(self,scene,shadows,camera):
        # Only immutable Studio geometry gets a token. Any moving pose,
        # material change or sun direction change invalidates reuse.
        stamp = getattr(scene,"_static_token",None)
        near = _close(self._internal,(scene,camera))
        key = (stamp,shadows,tuple(scene.sun.direction),near)
        if stamp is not None and self._geometry_key == key:
            return self._packed
        packed = self._place(_pieces(scene,near),shadows)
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
        def draw(away=False):
            if away: return "still", (scene, camera), dict(shadows=shadows)
            plane = _mirror(scene, camera.eye)
            geometry = self._prepare(self._framed(scene,camera,plane),shadows,camera)
            for i in range(self._subframes):
                output = self._sample(scene, camera, shadows, i, scene.surface_time, geometry, shown=plane)
            return output
        return self._begin(draw)

    def expose(self, poses, frame_time, *, shadows=True):
        """Serialize a complete exposure so two callers cannot mix samples."""
        return self.submit(poses, frame_time, shadows=shadows)()

    def submit(self, poses, frame_time, *, shadows=True):
        """Start a frame and return a function that waits for its pixels.

        Up to three frames can be under way. Collect them in any order.
        """
        it, taken = iter(poses), []
        def draw(away=False):
            if away:
                while len(taken) < self._subframes: taken.append(next(it))
                return "submit", (taken, frame_time), dict(shadows=shadows)
            last = None
            for i in range(self._subframes):
                if i == len(taken):
                    taken.append(next(it))
                pose = taken[i]
                if pose is not last:                  # one that stays for several samples goes up once
                    (scene, camera), last = pose, pose
                    plane = _mirror(scene, camera.eye)
                    geometry = self._prepare(self._framed(scene,camera,plane),shadows,camera)
                output = self._sample(scene,camera,shadows,i,frame_time,geometry,shown=plane)
            return output
        return self._begin(draw)

    def recall(self, looks, before, span, path):
        """One picture of a film from looks at the frames around it, each its moment and a call for the poses of it and of the
        one after. `before` of them come first. A look that is still here from the last picture is not taken again."""
        total = self._subframes
        if not 0<=before<len(looks)<=total<=9: raise ValueError("Use up to nine looks around a frame")
        if self._device["samples"]!=1: raise ValueError("Looks around a frame need samples=1")
        if any(b[0]!=a[0]+1 for a,b in pairwise(looks)): raise ValueError("Number the looks around a frame one after another")
        def draw(away=False):
            if away: return "recall", (looks, before, span, path), {}
            made = 0
            for number,moment,poses in looks:
                if self._ring.get(number%total,(None,))[0]!=moment:
                    now,later = poses()
                    self._look(now,later,number%total,span,path)
                    self._ring[number%total] = moment,_shines(now[0])
                    made += 1
            if made == len(looks): self._device["temporal_starts"] = self._device.get("temporal_starts", 0)+1
            self._device["temporal_looks"] = self._device.get("temporal_looks", 0)+made
            self._device["temporal_reuses"] = self._device.get("temporal_reuses", 0)+len(looks)-made
            present = self._ring[looks[before][0]%total][1]
            flashes = sum(1<<k for k,look in enumerate(looks) if _flashes(present,self._ring[look[0]%total][1]))
            error = ct.create_string_buffer(4096)
            if not self._outputs: raise RuntimeError("Collect an earlier frame before starting another")
            output = self._outputs.pop()
            if self._lib.ashen_core_gather(self._handle,output,looks[before][0]%total,before,len(looks),flashes,error,len(error)):
                self._outputs.append(output)
                raise _failure(error)
            return output
        return self._begin(draw)

    def _look(self, now, later, slot, span, path):
        """Light the middle of the exposure. The next pose only gives the speed of each vertex."""
        scene, camera = now
        end, view = later
        plane = _mirror(scene, camera.eye)
        if now is later or scene.objects is end.objects:
            geometry = self._prepare(self._framed(scene,camera,plane),True,camera)
        else:
            geometry = self._pair(scene,end,camera,view,True,plane,motion=True)
        lens = self._opening(scene)
        focus = self._focus or getattr(scene,"focus_m",None) or np.linalg.norm(np.subtract(camera.target,camera.eye))
        travel = np.vstack((view.matrix(self.width/self.height).T, (span,end.surface_time,.0005*lens,focus), path))
        self._sample(scene,camera,True,slot,scene.surface_time,geometry,travel=travel,shown=plane)

    def _opening(self, scene):
        """A scene can open its own lens, or have a view with all of it sharp."""
        if self._auto_aperture and getattr(scene, "all_sharp", False): return 0
        return getattr(scene, "aperture_mm", 0) if self._aperture is None else self._aperture

    def sweep(self, opening, closing, frame_time, *, within=1, shadows=True):
        """Start a frame from the two poses at either end of its exposure.

        Both poses go up once and the GPU makes every sample between them, so
        32 samples cost the host the same as two. The objects must match one
        to one: the same order, and the same layout in meshes that deform.
        `within` is the share of the way between them, around its middle, that is exposed.
        """
        (first, a), (last, b) = opening, closing
        if a.near != b.near:
            raise ValueError("the near plane moves during the exposure")
        def draw(away=False):
            if away: return "sweep", (opening, closing, frame_time), dict(within=within, shadows=shadows)
            shares = [.5+within*(shutter_moment(self._paths,self._subframes,i)-.5) for i in range(self._subframes)]
            planes = [_mirror(x, (1-k)*np.asarray(a.eye, float)+k*np.asarray(b.eye, float)) for k in shares for x in (first, last)]
            if len({plane is None for plane in planes}) > 1 or None not in planes and np.ptp(planes) >= _STILL:
                raise ValueError("What the water mirrors changes during the exposure")
            geometry = self._pair(first, last, a, b, shadows, planes[0])
            # Visit the lens in a scattered order. In step with the shutter it
            # would open as time passed and drag the blur to one end.
            total = self._subframes
            stride = next((n for n in range(max(1, round(total*.382)), total) if np.gcd(n, total) == 1), 1)
            focus = [getattr(x, "focus_m", None) for x in (first, last)]
            lamps = [np.asarray(getattr(x, "lamps", ()), float) for x in (first, last)]
            if lamps[0].shape != lamps[1].shape:
                raise ValueError("Lamps may not appear or leave during a swept exposure")
            for i, k in enumerate(shares):
                between = lambda x, y: (1-k)*np.asarray(x, float)+k*np.asarray(y, float)
                scene = copy(first)
                scene.surface_time = float(between(first.surface_time, last.surface_time))
                scene.sun = Sun(tuple(between(first.sun.direction, last.sun.direction)), float(between(first.sun.power, last.sun.power)),
                                tuple(between(first.sun.color, last.sun.color)))
                scene.ambient, scene.fog = float(between(first.ambient, last.ambient)), float(between(first.fog, last.fog))
                if self._paths:
                    scene.softness = float(between(getattr(first,"softness",.27), getattr(last,"softness",.27)))
                scene.horizon, scene.zenith = tuple(between(first.horizon, last.horizon)), tuple(between(first.zenith, last.zenith))
                for word in ("air", "clouds", "stars", "daylight"):
                    if hasattr(first, word) and hasattr(last, word):
                        setattr(scene, word, float(between(getattr(first, word), getattr(last, word))))
                if len(getattr(first,"atmosphere",())) and len(getattr(last,"atmosphere",())):
                    if first.atmosphere.shape==last.atmosphere.shape and np.array_equal(first.atmosphere[0,:2],last.atmosphere[0,:2]):
                        scene.atmosphere = between(first.atmosphere,last.atmosphere)
                if lamps[0].size:
                    scene.lamps = blend(*lamps, k)
                if hasattr(first, "area_position"):
                    scene.area_position = tuple(between(first.area_position, last.area_position))
                if None not in focus:
                    scene.focus_m = float(between(*focus))
                lean = {"roll": float(between(a.roll, b.roll))} if hasattr(a, "roll") else {}
                camera = replace(a, eye=tuple(between(a.eye, b.eye)), target=tuple(between(a.target, b.target)),
                                 fov=float(between(a.fov, b.fov)), near=a.near, **lean)
                output = self._sample(scene, camera, shadows, i, frame_time, geometry, k, i*stride % total, shown=planes[2*i])
            return output
        return self._begin(draw)

    def _framed(self, scene, camera, plane):
        """The scene without the copies nobody sees. A frozen pose keeps them all for the next camera."""
        if not self._stays or getattr(scene, "_static_token", None) is not None or not any(hasattr(x, "records") and not x.casts_shadow for x in scene.objects):
            return scene
        matrix, scene = camera.matrix(self.width/self.height), copy(scene)
        scene.objects = [self._cut(_seen(x, matrix, plane), x)[0] if hasattr(x, "records") and not x.casts_shadow else x
                         for x in scene.objects]
        return scene

    def _cut(self, keep, *swarms):
        """Swarms without the copies outside the frame and its reflection."""
        shown = int(keep.sum())
        traced = getattr(swarms[0], "traced", True) or self._paths and hasattr(swarms[0], "bulb")
        if shown == len(keep) or (traced and not shown):
            # No reordering. Keep the arrays and set the visible count on a private copy.
            parts = [copy(x) for x in swarms]
        else:
            if traced: keep = np.argsort(~keep, kind="stable")  # a mirror can still show the hidden copies
            parts = [x.subset(keep) for x in swarms]
        parts[0].shown = shown
        return parts

    def _pair(self, first, last, a, b, shadows, plane, motion=False):
        known, near = {}, _close(self._internal, (first, a), (last, b))
        first, last = _pieces(first, near, known), _pieces(last, near, known)
        starts, ends = list(first.objects), list(last.objects)
        if motion:
            # A new mesh has no velocity. The rest of the cast can still move.
            named = {(getattr(y,"known_as",None) or i):y for i,y in enumerate(ends)}
            ends = [same_particles(x,named.get(getattr(x,"known_as",None) or i,x)) for i,x in enumerate(starts)]
        if len(starts) != len(ends):
            raise ValueError("Objects may not appear or leave during a swept exposure")
        # Open water comes along with the camera in steps. The water itself goes nowhere by that.
        for i, (x, y) in enumerate(zip(starts, ends)):
            if x is not y and getattr(x.mesh, "wave_surface", False) and getattr(y.mesh, "wave_surface", False):
                ends[i] = y = copy(y)
                y.records = y.records.copy()
                y.records[0,[3,7]] = x.records[0,[3,7]]
        views = [c.matrix(self.width/self.height) for c in (a, b)]
        for i, (x, y) in enumerate(zip(starts, ends)):
            here, there = _rows(x), _rows(y)
            if motion and here is not None and there is not None and here.dtype.names != there.dtype.names:
                ends[i] = y = x
            elif motion and here is not None and there is not None and not np.array_equal(here,there):
                _, before, after = np.intersect1d(here,there,assume_unique=True,return_indices=True)
                part = copy(x)
                if _layout(x.mesh)==_layout(y.mesh): part.mesh = y.mesh
                part.records = x.records.copy()
                part.records[before] = y.records[after]
                ends[i] = y = part
            if motion and (getattr(x,"count",1)!=getattr(y,"count",1) or _layout(x.mesh)!=_layout(y.mesh)
                    or hasattr(x,"records")!=hasattr(y,"records")
                    or (here is None)!=(there is None)):
                ends[i] = y = x
            if hasattr(x, "records") != hasattr(y, "records") or getattr(x, "count", 1) != getattr(y, "count", 1):
                raise ValueError("Objects may not change count during a swept exposure")
            if _layout(x.mesh) != _layout(y.mesh):
                raise ValueError("Meshes may not change layout during a swept exposure")
            if (x.mesh is not y.mesh and hasattr(x.mesh, "hair_rest") and x.mesh.hair_rest is getattr(y.mesh, "hair_rest", None)
                    and np.array_equal(x.mesh.pose, y.mesh.pose) and np.array_equal(x.mesh.ground, y.mesh.ground)):
                ends[i] = y = copy(y)
                y.mesh = x.mesh
            if not motion and getattr(getattr(x.mesh, "rest", x.mesh), "paint", None) is not getattr(getattr(y.mesh, "rest", y.mesh), "paint", None):
                raise ValueError("Pictures may not change during a swept exposure")
            if not motion and getattr(x, "marks", None) is not getattr(y, "marks", None) is not None:
                # What strikes in between. Each mark knows its second, so the opening pose can carry them all.
                starts[i] = x = copy(x)
                x.marks = y.marks
            if self._stays and hasattr(x, "records") and not x.casts_shadow:
                starts[i], ends[i] = self._cut(_seen(x, views[0], plane, (y, views[1])), x, y)
        first, last = copy(first), copy(last)
        first.objects, last.objects = starts, ends
        self._geometry_key = self._packed = None
        head = self._place(first, shadows)
        if motion and all(x is y for x,y in zip(starts,ends)): return head
        tail = self._place(last, False, names=False)  # the GPU uses the opening identifiers throughout
        if all(np.array_equal(a,b) for a,b in zip(head[:3],tail[:3])) and (motion or hasattr(first,"wood")): return head
        return (*head, tail[0], tail[1], tail[5])

    def _sample(self, scene, camera, shadows, i, frame_time, geometry=None, moment=0, lens=None, travel=None, *, shown):
        if not np.isfinite([scene.ambient, scene.fog]).all() or min(scene.ambient, scene.fog) < 0:
            raise ValueError("ambient and fog must be finite and nonnegative")
        if travel is None: self._ring = {}        # a frame of its own draws over the last look kept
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
            aperture = self._opening(scene)
            if aperture and travel is None:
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
        reflection = shown is not None
        shown = shown if reflection else 0.0
        plane = float(scene.reflection_z) if reflection and scene.reflection_z is not None else shown       # the water that wets a shore
        if not np.isfinite([plane, shown, scene.surface_time]).all():
            raise ValueError("reflection_z and surface_time must be finite")
        records, handles, casts, shaded, sun, _, names, *closing = geometry
        if not i: self._sunlit,self._parts = None,0
        # Looks that serve several pictures all take the middle of the sun. From another point of it in each, a shadow thrown
        # far would lie elsewhere in every picture, and its edge would jump.
        if travel is not None or total==1: self._parts,self._sunlit = 1,None
        elif sun and not self._parts:
            # Draw the shadows again and again through the exposure, each time from another
            # point of the sun and another moment, as often as the size of the scene allows.
            near = sun.fit(scene, eye, camera.target, camera.fov, self.width/self.height, self._shadow)[2]
            work = float((sun.triangles*sum(near >> k & 1 for k in range(6))).sum())
            self._parts = 1 if getattr(scene,"daylight",0) and scene.sun.power==0 else int(np.clip(_SHADOW_WORK/max(1., work), 1, total))
        if sun and (part := i*self._parts//total, id(sun)) != self._sunlit:
            self._light = sun.fit(scene, eye, camera.target, camera.fov, self.width/self.height, self._shadow, part, self._parts)
            self._sunlit = part, id(sun)
        light, levels, within = self._light if sun else (np.eye(4), np.array([[1, 1, 0, 0]]+[[0, 0, 2, 2]]*5), None)
        known = self._uploaded is geometry
        if known:
            self._device["geometry_reuses"] += 1
        swept = bool(closing) and not known

        lamps = np.asarray(getattr(scene, "lamps", ()), "f4").reshape(-1, 4, 4)
        if not np.isfinite(lamps).all():
            raise ValueError("Use finite lamp settings")
        traced = getattr(scene,"daylight",0) and self._film and capabilities()["ray_tracing"]
        many = len(lamps)>64
        if many and not (self._paths or traced):
            raise ValueError("For more than 64 lamps use s.light(time=21) and Film on a ray tracing Mac, or use emission")

        # Paths meet glowing geometry itself. Only real lamps go after a Photo view.
        glows = [*(lamps if many else ()),*(getattr(scene,"glows",()) if traced and not self._paths else ())]
        if many: lamps = lamps[:0]

        sky = getattr(scene,"atmosphere",())
        if len(sky):
            bodies,layers = sky[0,:2]
            if min(bodies,layers)<0 or len(sky)!=11+3*int(bodies)+2*int(layers)+int(sky[10,0])+int(sky[10,2]):
                raise ValueError("Sky counts disagree with the rows. Use s.light(bodies=..., layers=...)")

        def view(matrix, position, mirror_mode):
            # Layout matches CoreView in Core.metal, with column-major matrices.
            values = np.zeros((289+max(11,len(sky)),4),"f4")
            values[287,3] = 1
            if hasattr(scene,"world"):
                s = scene.world
                values[285:288] = [(*s["wind"],s["wet"],s["snow"]),
                                   (s["hour"],s["day"],s["temperature"],s["rain"]),
                                   (s["years"],s["people"],s["latitude"],s["lights"])]
            if len(sky):
                values[289:] = sky
                values[288,0],values[299,2] = sky[10,2],0
            values[299,1] = shown
            values[22, :2] = len(lamps), getattr(scene, "air", 0)
            values[22,3] = getattr(scene,"daylight",0)
            if values[22,3]:
                self._device["daylight"] = True
                # Put infinity at zero. Form this row before rounding to float.
                matrix = matrix.copy()
                matrix[2] = .5*(matrix[3]-matrix[2])
            values[23:29] = levels
            values[22,2] = len(glows)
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
            if self._paths:
                # weather.z counts this look. The spare words in nature.yz give its first path and the full count.
                values[18,2], values[288,1] = _path_range(self._paths, total, i)
                values[288,2] = self._paths
                if not len(sky): values[289,3] = np.radians(getattr(scene,"softness",.27))
            if len(sky): values[18,3] *= abs(sky[6,3])
            if travel is not None:
                values[299,2] = len(travel)
                values = np.vstack((values,travel.astype("f4")))
            return np.vstack((values,np.reshape(glows,(-1,4)).astype("f4"))) if glows else values

        main = view(vp, eye, int(reflection))
        reflected = None
        # With rays water finds what it shows by itself. Only the rough film on a road smears a whole picture.
        if reflection and (not self._trace or len(roads := getattr(scene,"mirrors",())) and (abs(roads[:,2]-shown) < _STILL).any()):
            plane = shown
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
            if travel is None and i+1==total:
                if not self._outputs:
                    raise RuntimeError("Collect an earlier frame before starting another")
                output = self._outputs.pop()
            from studio import matter
            finish = records[:,30]
            if np.any((finish>=32) | ((finish<=-20) & (finish>=-22))):
                seen = [np.flatnonzero(np.bincount(f[f>32].astype(int)-32)) for f in (finish,*(end[:,30] for end in closing[:1]))]
                rows = matter.palette((*matter.inner,*np.concatenate(seen).tolist()))
                if rows!=getattr(self,"_rows",None):
                    pieces,curves = matter.layers(rows)
                    if len(pieces)>2048 or len(curves)>16384 or self._lib.ashen_matter(self._handle,pieces.ctypes.data,len(pieces),curves.ctypes.data,len(curves),error,len(error)):
                        if error.value: raise _failure(error)
                        raise ValueError("Matter exceeds the Metal texture space. Reuse a piece with a new color or scale")
                    self._rows = rows
            status = self._lib.ashen_core_draw(
                self._handle, None if known and (closing or i and hasattr(scene,"wood")) else records.ctypes.data,
                None if handles is None else handles.ctypes.data,
                None if casts is None else casts.ctypes.data, None if names is None else names.ctypes.data, len(records),
                main.ctypes.data, None if reflected is None else reflected.ctypes.data,
                output, closing[0].ctypes.data if swept else None,
                closing[1].ctypes.data if swept and closing[1] is not None else None,
                None if within is None else within.ctypes.data, error, len(error),
            )
        if status:
            if output >= 0:
                self._outputs.append(output)
            if status > 0:
                self._stopped = status, error.value.decode(errors="replace")
                raise _Stopped
            raise _failure(error)
        # Retain a reference only when a later sample can reuse this pose.
        if self._packed is geometry or travel is None and i+1<total:
            self._uploaded = geometry
        return output if output >= 0 else None

    def _begin(self, draw):
        """Draw a frame and keep how, until its pixels are here. Returns the function that waits for them."""
        with self._lock:
            try:
                frame = [draw, None, None]
                try: frame[1] = draw()
                except _Stopped:
                    self._flight.append(frame)
                    self._again()
                    return partial(self._collect, frame)
            except crew.Refused:
                if crew.inside or getattr(crew.current, "job", None): raise
                return cache(partial(self._elsewhere, draw))
            self._flight.append(frame)
            return partial(self._collect, frame)

    def _elsewhere(self, draw):
        from studio import matter
        return crew.elsewhere(_redraw, (self._settings, matter.inner, matter.recipes, draw(True)))

    def _collect(self, frame):
        with self._lock:
            if not self._release.alive:
                raise RuntimeError("Renderer has been closed")
            if frame[2] is None:
                try:
                    frame[2] = self._read(frame[1])
                    if frame[2] is None:
                        self._again()
                    else:
                        self._flight.remove(frame)
                        self._outputs.append(frame[1])
                except crew.Refused:
                    if crew.inside or getattr(crew.current, "job", None): raise
                    if frame[2] is None: frame[2] = self._elsewhere(frame[0])
                    if frame in self._flight:
                        self._flight.remove(frame)
                        self._outputs.append(frame[1])
            return frame[2]

    def _read(self, output):
        """The pixels of a frame, or None where macOS stopped it, which then stands in _stopped."""
        rgb = (np.empty((self.height * 3 // 2, self.width), np.uint16) if self._hdr
               else np.empty((self.height, self.width, 3), np.uint16 if self._deep else np.uint8))
        error = ct.create_string_buffer(4096)
        status = self._lib.ashen_core_read(self._handle, output, rgb.ctypes.data, error, len(error))
        if status < 0 or status and b"SubmissionsIgnored" in error.value:
            raise _failure(error)
        if status:
            self._stopped = status, error.value.decode(errors="replace")
            return None
        return rgb

    def _forget(self, shorter):
        error = ct.create_string_buffer(4096)
        if self._lib.ashen_core_forget(self._handle, shorter, error, len(error)):
            raise _failure(error)

    def _again(self):
        """Everything still under way was drawn on top of what was stopped, so it is all drawn once more, one frame at a time."""
        waiting, self._flight, shorter = self._flight, [], False
        self._outputs += [frame[1] for frame in waiting if frame[1] is not None]
        for frame in waiting:
            for tried in range(1, 6):
                status, said = self._stopped
                if tried == 5:
                    raise RuntimeError(f"macOS stopped the graphics chip five times over one frame. Close other heavy work and draw it again. It said: {said}")
                shorter = shorter or tried > 1 or status == 2     # stopped twice, or too long: send it in shorter stretches
                self._forget(shorter)
                time.sleep(.25*2**tried)
                self._uploaded = self._geometry_key = self._packed = None
                self._ring = {}
                try: output = frame[0]()
                except _Stopped: continue
                frame[2] = self._read(output)
                self._outputs.append(output)
                if frame[2] is not None:
                    break
            self._device["redrawn"] = self._device.get("redrawn", 0)+1
        if shorter:
            self._forget(False)
            self._uploaded = self._geometry_key = self._packed = None
