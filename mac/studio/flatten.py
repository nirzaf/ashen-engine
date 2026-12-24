"""World-space triangles for the renderers that do not place shared meshes on the GPU.

The Metal renderer uploads each mesh once and places it in the vertex stage.
OpenGL and Warp take one packed row per corner instead: position, normal,
albedo, finish, reflection, emission and tag. A swarm becomes one copy after
another.
"""
import ctypes as ct
from functools import cache
import numpy as np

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
        fn.argtypes = [ptr, ptr, ptr, ptr, ct.c_size_t, ptr, ct.c_size_t, ct.c_int, ptr, ptr]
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
    fn = _bend_native()
    if fn is not None:
        do_faces = int(getattr(mesh, "alive", 0) != 11)
        fn(
            pts.ctypes.data, nrm.ctypes.data, bind.ctypes.data, bones.ctypes.data,
            len(pts), 0 if corner_arr is None else corner_arr.ctypes.data,
            0 if corner_arr is None else len(corner_arr), do_faces,
            out_p.ctypes.data, out_n.ctypes.data,
        )
        return out_p, out_n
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


def _single(chunk, item, pick, optics, positions=None, normals=None):
    mat = item.material
    pos = item.mesh.positions if positions is None else positions
    nrm = item.mesh.normals if normals is None else normals
    chunk[:, :3] = (pos @ item.transform.T + item.position)[pick]
    chunk[:, 3:6] = (nrm @ np.linalg.inv(item.transform))[pick]
    chunk[:, 6:15] = (*mat.linear_rgb(), mat.roughness, mat.metallic, mat.grain, mat.reflection,
                      getattr(mat, "emission", 0), getattr(mat, "tag", 0))
    if optics:
        # How much light passes, brushing and wall thickness, packed as in a Metal record.
        packed = (round(getattr(mat, "transmission", 0)*255) + 256*round(getattr(mat, "brush", 0)*255)
                  + 65536*round(getattr(mat, "thickness", 0)*1000))
        chunk[:, 15] = packed if item.casts_shadow else -packed-1


def _swarm(chunk, item, pick, optics, positions=None, normals=None):
    """Place every copy from its record. See studio.swarm for the layout."""
    r = item.records
    pos = item.mesh.positions if positions is None else positions
    nrm = item.mesh.normals if normals is None else normals
    copies = chunk.reshape(item.count, -1, chunk.shape[1])
    place, normal = r[:, :12].reshape(-1, 3, 4), r[:, 12:24].reshape(-1, 3, 4)
    copies[..., :3] = pos[pick] @ place[:, :, :3].transpose(0, 2, 1) + place[:, None, :, 3]
    copies[..., 3:6] = nrm[pick] @ normal[:, :, :3].transpose(0, 2, 1)
    copies[..., 6:9], copies[..., 9:12], copies[..., 12:15] = r[:, None, 24:27], r[:, None, 28:31], normal[:, None, :, 3]
    if optics:
        copies[..., 15] = r[:, None, 27]


def flatten(scene, shadows=True, local=False, optics=False):
    """Return (vertices, casters).

    local adds three columns with each corner's position in its own mesh.
    optics is for a renderer with all of Core.metal's surfaces, such as OpenGL.
    It adds a column for glass and brushed metal, keeps the skin, hair and eyes
    of a generated character and draws smoke. Otherwise characters get plain
    materials and smoke is left out.
    """
    width = 15+optics+3*local
    items = [item for item in scene.objects if optics or not hasattr(item.mesh, "smoke")]
    if any(getattr(item.mesh, "worn", None) is not None or
           getattr(getattr(item.mesh, "rest", None), "worn", None) is not None for item in items):
        raise ValueError("Figures textured from multiple photographs require the Metal renderer")
    if not optics and any(getattr(item.mesh, "paint", None) for item in items):
        raise RuntimeError("Pictures need the Metal or the OpenGL renderer")
    if not items:
        return np.empty((0, width), "f4"), None
    corners = [getattr(item.mesh, "corners", None) for item in items]
    bases = [getattr(item.mesh, "rest", item.mesh) for item in items]
    sizes = [len(base.positions if c is None else c)*getattr(item, "count", 1) for item, base, c in zip(items, bases, corners)]
    if sum(sizes) > 3*LIMIT:
        raise ValueError(f"This scene has {sum(sizes)//3:,} triangles and this renderer draws up to {LIMIT:,}. "
                         "Use fewer or simpler copies, or render it on a Mac")
    vertices = np.empty((sum(sizes), width), "f4")
    start = 0
    for item, base, order, size in zip(items, bases, corners, sizes):
        mesh, count = item.mesh, getattr(item, "count", 1)
        pick = slice(None) if order is None else order
        chunk = vertices[start:start+size]
        start += size
        if not size:
            continue
        if hasattr(mesh, "bones"):
            posed_p, posed_n = _pose_bent(mesh)
        else:
            posed_p, posed_n = base.positions, base.normals
        (_swarm if hasattr(item, "records") else _single)(chunk, item, pick, optics, posed_p, posed_n)
        if hasattr(base, "surface"):
            surface = np.asarray(base.surface, "f4") if optics else _figure(base.surface)
            chunk[:, 6:12] = np.tile(surface[pick], (count, 1))
        if hasattr(base, "smoke"):
            chunk[:, 11] = 2+np.asarray(base.smoke, "f4")[pick]
        if local:
            chunk[:, -3:] = np.tile(base.positions[pick], (count, 1))
    normals = vertices[:, 3:6]
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    casters = None
    if shadows:
        mask = np.repeat([item.casts_shadow and not hasattr(base, "smoke") for item, base in zip(items, bases)], sizes)
        if mask.any():
            casters = np.ascontiguousarray(vertices[mask, :3])
    return vertices, casters
