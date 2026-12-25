"""World-space triangles for the renderers that do not place shared meshes on the GPU.

The Metal renderer uploads each mesh once and places it in the vertex stage.
OpenGL and Warp take one packed row per corner instead: position, normal,
albedo, finish, reflection, emission and tag. A swarm becomes one copy after
another. A mesh that moves from inside is posed on the CPU first: figures and
sculptures by the native ashen_bend library, or NumPy where it is not built,
and imported models by ashen_core.deform.
"""
from copy import copy
import ctypes as ct
from functools import cache
from types import SimpleNamespace

import numpy as np

BATCH = 16384  # corners per batch of temporary transforms and normal lengths
EYE = -4  # studio.sculpt surface kinds are negative. An eye runs down to -4.45.
LIMIT = 8_000_000  # triangles, about 1.5 GB of rows


@cache
def _bend_native():
    try:
        from .cloth import LIBRARY
        if not LIBRARY.is_file():
            return None
        lib = ct.CDLL(str(LIBRARY))
        fn = getattr(lib, "ashen_bend", None)
        if fn is None:
            return None
        ptr = ct.c_void_p
        fn.argtypes = [ptr, ptr, ptr, ptr, ct.c_size_t, ct.c_size_t, ptr, ct.c_size_t, ct.c_int, ptr, ptr]
        fn.restype = None
        return fn
    except (OSError, ImportError):
        return None


def _pose_bent(mesh):
    """Evaluate posed (positions, normals) for a Bent skeletal mesh."""
    rest = mesh.rest
    pts = np.ascontiguousarray(rest.positions, "f4")
    nrm = np.ascontiguousarray(rest.normals, "f4")
    bind = np.ascontiguousarray(mesh.bind)
    bones = np.ascontiguousarray(mesh.bones, "f4")
    corners = getattr(rest, "corners", None)
    corner_arr = None if corners is None else np.ascontiguousarray(corners, np.uint32)
    out_p = np.empty_like(pts)
    out_n = np.empty_like(nrm)
    from .bones import BIND
    if (bind.dtype != BIND or bind.shape != (len(pts),) or bones.ndim != 3 or bones.shape[1:] != (18, 4)
            or nrm.shape != pts.shape or pts.shape != (len(pts), 3)
            or bind["bone"].max(initial=0) >= len(bones)
            or (corner_arr is not None and (corner_arr.size % 3 or corner_arr.max(initial=0) >= len(pts)))):
        raise ValueError("Invalid skeletal mesh buffers")
    fn = _bend_native()
    if fn is not None:
        do_faces = int(getattr(mesh, "alive", 0) != 11)
        fn(
            pts.ctypes.data, nrm.ctypes.data, bind.ctypes.data, bones.ctypes.data,
            len(bones), len(pts), 0 if corner_arr is None else corner_arr.ctypes.data,
            0 if corner_arr is None else corner_arr.size, do_faces,
            out_p.ctypes.data, out_n.ctypes.data,
        )
        return out_p, out_n
    # Pure-NumPy fallback when no native library is built.
    from .bones import bent as np_bent
    out_p = np_bent(pts, bind, bones).astype("f4")
    w = bind["weight"] / np.float32(65535)
    b = bones[bind["bone"]]
    q = b[:, :, 3].copy()
    q[(q * q[:, :1]).sum(2) < 0] *= -1
    q = (q * w[..., None]).sum(1)
    q /= np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-9)
    t = 2 * np.cross(q[:, :3], nrm)
    out_n = (nrm + q[:, 3:] * t + np.cross(q[:, :3], t)).astype("f4")
    return out_p, out_n


def posed(scene):
    """The scene with every bent or skinned mesh as it stands in this pose."""
    if not any(hasattr(item.mesh, "rest") for item in scene.objects):
        return scene
    objects = []
    shared = {}
    for item in scene.objects:
        mesh = item.mesh
        if hasattr(mesh, "rest") and hasattr(mesh, "bind"):
            if id(mesh) not in shared:
                shared[id(mesh)] = still = copy(mesh.rest)
                still.positions, still.normals = _pose_bent(mesh)
            item = copy(item)
            item.mesh = shared[id(mesh)]
        objects.append(item)
    scene = copy(scene)
    scene.objects = objects
    if any(hasattr(item.mesh, "rest") for item in objects):
        try:
            from ashen_core.deform import pose_scene
        except ImportError:
            raise ValueError("Models that move need the Linux OpenGL or the Metal renderer") from None
        scene = pose_scene(scene)
    return scene


def _figure(surface):
    """Plain materials for a generated character.

    Its finish holds local coordinates and a negative surface kind that only
    Core.metal shades. Use the matte finish Metal gives figures in reflections
    and colour the pupil and the white of the eye from the iris coordinates.
    """
    out = np.array(surface, "f4")
    kind = out[:, 5]
    figure = kind < 0
    eye = figure & (np.round(kind) == EYE)
    radius = np.hypot(out[eye, 3], out[eye, 4])[:, None]
    colour = np.where(radius < .38, (.003, .002, .005), out[eye, :3])
    out[eye, :3] = np.where(radius > .97, (.54, .50, .47), colour)
    out[figure, 3:] = .57, 0, 0
    return out


def material_row(mat):
    """The nine values shared by every corner of a plain object."""
    return (*mat.linear_rgb(), mat.roughness, mat.metallic, mat.grain, mat.reflection,
            getattr(mat, "emission", 0), getattr(mat, "tag", 0))


def _normalize(normals):
    # Three components in float32, in the same order as the row-wise norm.
    for first in range(0, len(normals), BATCH):
        rows = normals[first:first+BATCH]
        x, y, z = rows.T
        length = x*x + y*y + z*z
        rows /= np.sqrt(length)[:, None]


def _single(chunk, item, pick, optics):
    mesh = item.mesh
    chunk[:, :3] = (mesh.positions @ item.transform.T + item.position)[pick]
    chunk[:, 3:6] = (mesh.normals @ np.linalg.inv(item.transform))[pick]
    _finish(chunk, item, optics)


def _casts(item):
    return item.casts_shadow and not hasattr(item.mesh, "smoke")


def _finish(chunk, item, optics):
    mat = item.material
    chunk[:, 6:15] = material_row(mat)
    if optics:
        # How much light passes, brushing and wall thickness, packed as in a Metal record.
        packed = (round(getattr(mat, "transmission", 0)*255) + 256*round(getattr(mat, "brush", 0)*255)
                  + 65536*round(getattr(mat, "thickness", 0)*1000))
        chunk[:, 15] = packed if _casts(item) else -packed-1
        if getattr(item.mesh, "alive", 0):            # a layer of a place keeps the light of its picture
            chunk[:, 11] = -item.mesh.alive


def _copies(chunk, items, pick, optics):
    """Transform adjacent copies together, keeping the original matrix precision."""
    mesh = items[0].mesh
    transforms = np.stack([item.transform for item in items])
    positions = np.stack([item.position for item in items])
    out = chunk.reshape(len(items), -1, chunk.shape[1])
    out[..., :3] = (mesh.positions @ transforms.transpose(0, 2, 1) + positions[:, None, :])[:, pick]
    out[..., 3:6] = (mesh.normals @ np.linalg.inv(transforms))[:, pick]
    _finish(chunk, items[0], optics)


def swarm_materials(out, rows):
    """Broadcast each record's material over corners or triangles."""
    out[..., :3] = rows[:, None, 24:27]
    out[..., 3:6] = rows[:, None, 28:31]
    out[..., 6:9] = rows[:, None, 15:24:4]


def _swarm(chunk, item, pick, optics):
    """Place every copy from its record. See studio.swarm for the layout."""
    r, mesh = item.records, item.mesh
    copies = chunk.reshape(item.count, -1, chunk.shape[1])
    points, normals = mesh.positions[pick], mesh.normals[pick]
    # Keep each copy intact, even if a single mesh exceeds the target.
    step = max(1, BATCH // len(points))
    for first in range(0, item.count, step):
        out, rows = copies[first:first+step], r[first:first+step]
        # Translations and material fields sit in the last column. When the
        # other columns agree, transform and normalize just one mesh.
        matrices = rows[:, :24].reshape(-1, 6, 4)[:, :, :3]
        if len(rows) > 1 and (matrices == matrices[:1]).all():
            matrices = matrices[:1]
        place, normal = matrices[:, :3], matrices[:, 3:]
        np.add(points @ place.transpose(0, 2, 1), rows[:, None, 3:12:4], out=out[..., :3])
        directions = np.asarray(normals @ normal.transpose(0, 2, 1), "f4")
        _normalize(directions.reshape(-1, 3))
        out[..., 3:6] = directions
        # Assemble the material once per copy before broadcasting to corners.
        material = np.empty((len(rows), 1, 9+optics), "f4")
        swarm_materials(material, rows)
        if optics:
            material[:, 0, 9] = rows[:, 27]
        out[..., 6:15+optics] = material


def flatten(scene, shadows=True, local=False, optics=False, *, figures=None, smoke=None):
    """Return (vertices, casters).

    local adds three columns with each corner's position in its own mesh.
    optics is for a renderer with all of Core.metal's surfaces, such as OpenGL.
    It adds a column for glass and brushed metal, keeps the skin, hair and eyes
    of a generated character and draws smoke. Otherwise characters get plain
    materials and smoke is left out. figures and smoke choose those two alone.
    Smoke never casts a shadow.
    """
    if figures is None: figures = optics
    if smoke is None: smoke = optics
    width = 15+optics+3*local
    items = [item for item in scene.objects if smoke or not hasattr(item.mesh, "smoke")]
    if any(getattr(item.mesh, "worn", None) is not None or
           getattr(getattr(item.mesh, "rest", None), "worn", None) is not None for item in items):
        raise ValueError("Figures textured from multiple photographs require the Metal renderer")
    if not optics and any(getattr(item.mesh, "paint", None) for item in items):
        raise RuntimeError("Pictures need the Metal or the OpenGL renderer")
    items = posed(SimpleNamespace(objects=items)).objects
    if not items:
        return np.empty((0, width), "f4"), None
    corners = [getattr(item.mesh, "corners", None) for item in items]
    sizes = [len(item.mesh.positions if c is None else c)*getattr(item, "count", 1) for item, c in zip(items, corners)]
    if sum(sizes) > 3*LIMIT:
        raise ValueError(f"This scene has {sum(sizes)//3:,} triangles and this renderer draws up to {LIMIT:,}. "
                         "Use fewer or simpler copies, or render it on a Mac")
    vertices = np.empty((sum(sizes), width), "f4")
    start = pending = 0
    stop = 0
    while stop < len(items):
        i = stop
        stop += 1
        item, order, size = items[i], corners[i], sizes[i]
        mesh, count = item.mesh, getattr(item, "count", 1)
        pick = slice(None) if order is None else order
        if not size:
            continue
        swarm = hasattr(item, "records")
        if not swarm and getattr(mesh, "paint", None) is not None:
            # Bound both the transformed vertices and the expanded corners.
            limit = min(len(items), i+BATCH//max(size, len(mesh.positions)))
            while stop < limit:
                other = items[stop]
                if (other.mesh is not mesh or hasattr(other, "records") or other.material is not item.material or
                        other.casts_shadow != item.casts_shadow or other.transform.dtype != item.transform.dtype or
                        np.asarray(other.position).dtype != np.asarray(item.position).dtype):
                    break
                stop += 1
            count = stop-i
        end = start + size*(stop-i)
        chunk = vertices[start:end]
        if swarm:
            # Normalize consecutive single objects together. A swarm already
            # normalizes its directions while they are contiguous in cache.
            _normalize(vertices[pending:start, 3:6])
            _swarm(chunk, item, pick, optics)
            pending = end
        elif stop > i+1:
            _copies(chunk, items[i:stop], pick, optics)
        else:
            _single(chunk, item, pick, optics)
        if hasattr(mesh, "surface"):
            surface = np.asarray(mesh.surface, "f4") if figures else _figure(mesh.surface)
            chunk.reshape(count, -1, width)[..., 6:12] = surface[pick]
        if hasattr(mesh, "smoke"):
            chunk.reshape(count, -1, width)[..., 11] = 2+np.asarray(mesh.smoke, "f4")[pick]
        if local:
            chunk.reshape(count, -1, width)[..., -3:] = mesh.positions[pick]
        start = end
    _normalize(vertices[pending:, 3:6])
    casters = None
    if shadows:
        casts = [_casts(item) for item in items]
        if len(vertices) and all(casts):
            casters = np.ascontiguousarray(vertices[:, :3])
        elif any(casts):
            # Copy adjacent casting objects together. A per-corner mask
            # would also allocate an integer index for every selected row.
            edges = np.flatnonzero(np.diff(np.asarray(casts, bool), prepend=False, append=False))
            spans = np.cumsum([0, *sizes])[edges].reshape(-1, 2)
            if (spans[:, 1] > spans[:, 0]).any():
                casters = np.concatenate([vertices[a:b, :3] for a, b in spans])
    return vertices, casters
