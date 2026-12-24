"""World-space triangles for the renderers that do not place shared meshes on the GPU.

The Metal renderer uploads each mesh once and places it in the vertex stage.
OpenGL and Warp take one packed row per corner instead: position, normal,
albedo, finish, reflection, emission and tag. A swarm becomes one copy after
another.
"""
import numpy as np

EYE = -4  # studio.sculpt surface kinds are negative. An eye runs down to -4.45.
LIMIT = 8_000_000  # triangles, about 1.5 GB of rows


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


def _single(chunk, item, pick, optics):
    mesh, mat = item.mesh, item.material
    chunk[:, :3] = (mesh.positions @ item.transform.T + item.position)[pick]
    chunk[:, 3:6] = (mesh.normals @ np.linalg.inv(item.transform))[pick]
    chunk[:, 6:15] = (*mat.linear_rgb(), mat.roughness, mat.metallic, mat.grain, mat.reflection,
                      getattr(mat, "emission", 0), getattr(mat, "tag", 0))
    if optics:
        # How much light passes, brushing and wall thickness, packed as in a Metal record.
        packed = (round(getattr(mat, "transmission", 0)*255) + 256*round(getattr(mat, "brush", 0)*255)
                  + 65536*round(getattr(mat, "thickness", 0)*1000))
        chunk[:, 15] = packed if item.casts_shadow else -packed-1


def _swarm(chunk, item, pick, optics):
    """Place every copy from its record. See studio.swarm for the layout."""
    r, mesh = item.records, item.mesh
    copies = chunk.reshape(item.count, -1, chunk.shape[1])
    place, normal = r[:, :12].reshape(-1, 3, 4), r[:, 12:24].reshape(-1, 3, 4)
    copies[..., :3] = mesh.positions[pick] @ place[:, :, :3].transpose(0, 2, 1) + place[:, None, :, 3]
    copies[..., 3:6] = mesh.normals[pick] @ normal[:, :, :3].transpose(0, 2, 1)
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
    sizes = [len(item.mesh.positions if c is None else c)*getattr(item, "count", 1) for item, c in zip(items, corners)]
    if sum(sizes) > 3*LIMIT:
        raise ValueError(f"This scene has {sum(sizes)//3:,} triangles and this renderer draws up to {LIMIT:,}. "
                         "Use fewer or simpler copies, or render it on a Mac")
    vertices = np.empty((sum(sizes), width), "f4")
    start = 0
    for item, order, size in zip(items, corners, sizes):
        mesh, count = item.mesh, getattr(item, "count", 1)
        pick = slice(None) if order is None else order
        chunk = vertices[start:start+size]
        start += size
        if not size:
            continue
        (_swarm if hasattr(item, "records") else _single)(chunk, item, pick, optics)
        if hasattr(mesh, "surface"):
            surface = np.asarray(mesh.surface, "f4") if optics else _figure(mesh.surface)
            chunk[:, 6:12] = np.tile(surface[pick], (count, 1))
        if hasattr(mesh, "smoke"):
            chunk[:, 11] = 2+np.asarray(mesh.smoke, "f4")[pick]
        if local:
            chunk[:, -3:] = np.tile(mesh.positions[pick], (count, 1))
    normals = vertices[:, 3:6]
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    casters = None
    if shadows:
        mask = np.repeat([item.casts_shadow for item in items], sizes)
        if mask.any():
            casters = np.ascontiguousarray(vertices[mask, :3])
    return vertices, casters
