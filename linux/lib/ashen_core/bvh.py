"""Build the portable GL 4.1 secondary-ray acceleration texture.

Sort triangle centroids along a Morton curve. A balanced, depth-first tree
over groups of four has an escape index at each node. A missed subtree
costs one jump in GLSL, with no per-fragment stack or recursion.
"""
import numpy as np

# A missing base map contributes alpha one, just like the raster pass.
_WHITE = np.full((1, 1, 4), 255, 'u1')


def mask_cutoff(cutoff):
    """Keep equality opaque after interpolation in both raster and ray passes."""
    if cutoff < 0:
        return cutoff  # Legacy coverage, not a glTF mask.
    return cutoff * (1. - 4 * 2**-23) if cutoff <= 1. else 2.


def _spread(x):
    x = (x | x << 16) & 0x030000ff
    x = (x | x << 8) & 0x0300f00f
    x = (x | x << 4) & 0x030c30c3
    return (x | x << 2) & 0x09249249


def _cutouts(geometry, mask, start):
    """Plan the optional tail before checking the texture and memory limits."""
    if geometry.extra is None:
        return None, {}, start
    from studio.paint import IDENTITY_UV
    # A final empty entry handles the -1 index of unpainted parts.
    materials = np.zeros((len(geometry.paints) + 1, 8), 'f4')
    transforms = None
    images = {}
    for k in np.unique(geometry.paint):
        if k < 0 or geometry.paints[k].veil != 1:
            continue
        paint = geometry.paints[k]
        image = paint.pictures[0]
        cutoff = mask_cutoff(paint.cutoff)
        if cutoff == 0:
            continue
        if image is None:
            image = _WHITE
        # The shader compares with one half. A model's own cutoff scales alpha.
        scale = .5 / cutoff if cutoff > 0 else 1
        h, w = image.shape[:2]
        if id(image) not in images:
            images[id(image)] = (start, image)
            start += (w*h + 3) // 4
        address = images[id(image)][0]
        s, t, _, mag = paint.samplers[0]
        materials[k] = (w, h, address % 65536, address // 65536, paint.numbers[3] * scale, s, t, mag)
        if paint.uv_rows[:2] != IDENTITY_UV:
            if transforms is None:
                transforms = np.tile(np.asarray(IDENTITY_UV, 'f4'), (len(materials), 1, 1))
            transforms[k] = paint.uv_rows[:2]
    if not images:
        return None, {}, start
    owners = np.repeat(geometry.paint, geometry.sizes // 3)
    selected = np.where(mask & (materials[owners, 0] > 0), owners, -1)
    return (selected, materials, transforms, start), images, start + 3 * int(np.count_nonzero(selected >= 0))


def _write_cutouts(data, tri, order, extra, plan, images):
    # Four linear alpha values per texel. Each image is shared by all instances.
    for start, image in images.values():
        alpha = image[:, :, 3]
        dest = data[start:].reshape(-1)[:alpha.size].reshape(alpha.shape)
        np.multiply(alpha, 1/255, out=dest)
    selected, materials, transforms, first = plan
    owners = selected[order]
    slots = np.flatnonzero(owners >= 0)
    info = materials[owners[slots]]
    # Six unused w components hold corner address, dimensions and image address.
    # Split addresses so large textures retain exact integer offsets in float32.
    addresses = first + 3 * np.arange(len(slots))
    tri[slots, 0, 3] = addresses % 65536
    tri[slots, 1, 3] = addresses // 65536
    tri[slots, 2:6, 3] = info[:, :4]
    corners = data[first:first+3*len(slots)].reshape(-1, 3, 4)
    # Models with several UV sets carry them after these three columns.
    wrap = np.ascontiguousarray(extra.reshape(-1, 3, extra.shape[-1])[order[slots], :, :3])
    if transforms is None:
        corners[:, :, :2] = wrap[:, :, :2]
    else:
        # Match surface.vert when the model uses separate map transforms.
        rows = transforms[owners[slots]]
        np.matmul(wrap[:, :, :2], rows[:, :, :2].transpose(0, 2, 1), out=corners[:, :, :2])
        corners[:, :, :2] += rows[:, None, :, 2]
    # The third float is actually four normalized ink bytes in the raster VAO.
    corners[:, :, 2] = wrap.view('u1')[:, :, 11] * (info[:, 4:5] / 255)
    # The three spare components carry wrap S, wrap T and the level-zero filter.
    corners[:, :, 3] = info[:, 5:8]


def pack(geometry, max_side, budget=None):
    """Return RGBA32F rows and the node count. Positions are in world space."""
    vertices = geometry.vertices
    triangles = vertices.reshape(-1, 3, vertices.shape[-1])
    # Stochastically covered smoke is a volume, not a solid blocker.
    mask = triangles[:, 0, 11] <= 1.5
    count = int(mask.sum())
    leaves = max(1, (count + 3) // 4)
    height = (leaves - 1).bit_length()
    base = 1 << height
    nodes = 2 * base - 1
    texels = 2 * nodes + 8 * count
    plan, images, texels = _cutouts(geometry, mask, texels)
    width = min(max_side, max(2048, (texels + max_side - 1) // max_side), texels)
    rows = (texels + width - 1) // width
    if rows > max_side or (budget is not None and width * rows * 16 > budget):
        raise ValueError(f"Ray geometry needs {width * rows * 16 / 2**20:.1f} MiB for the BVH. "
                         "Increase memory_mb or simplify the geometry")
    data = np.zeros((rows * width, 4), 'f4')
    if not count:
        return data.reshape(rows, width, 4), 0
    xyz = triangles[:, :, :3]
    centers = xyz.mean(axis=1)[mask]
    key = _spread(((centers-centers.min(0)) * (1023 / np.maximum(np.ptp(centers, 0), 1e-10))).astype('u4'))
    order = np.flatnonzero(mask)[np.argsort(key[:, 0] | key[:, 1] << 1 | key[:, 2] << 2, kind='stable')]
    tri = data[2*nodes:2*nodes+8*count].reshape(count, 8, 4)
    tri[:, :3, :3] = xyz[order]
    tri[:, 3:6, :3] = triangles[order, :, 3:6]
    tri[:, 6, :3] = triangles[:, :, 6:9].mean(axis=1)[order]
    tri[:, 6, 3] = triangles[order, 0, 13]  # emission
    tri[:, 7] = triangles[order, 0][:, [9, 10, 15, 11]]  # roughness, metal, optics, kind
    if plan is not None:
        _write_cutouts(data, tri, order, geometry.extra, plan, images)
    low = np.full((base, 3), np.inf, 'f4')
    high = -low.copy()
    starts = np.arange(0, count, 4)
    low[:leaves] = np.minimum.reduceat(tri[:, :3, :3].min(1), starts)
    high[:leaves] = np.maximum.reduceat(tri[:, :3, :3].max(1), starts)
    # Compute escape offsets once per node, without a bit loop per level.
    levels = [np.zeros(1, dtype=np.int64)]
    for level in range(height):
        parent = levels[-1]
        levels.append(np.column_stack((parent + 1, parent + (1 << (height-level)))).ravel())
    for level in range(height, -1, -1):
        # Descending left skips one parent. Descending right also skips its left subtree.
        index = levels.pop()
        pos = 2 * index
        data[pos, :3] = low - .00001
        data[pos+1, :3] = high + .00001
        data[pos, 3] = index + (2 << (height-level)) - 1
        data[pos[~np.isfinite(low[:, 0])]+1, 3] = -1
        if level == height:
            data[pos[:leaves], 3] = starts + 1
            data[pos[:leaves]+1, 3] = np.minimum(4, count - starts)
        if level:
            low = low.reshape(-1, 2, 3).min(1)
            high = high.reshape(-1, 2, 3).max(1)
    return data.reshape(rows, width, 4), nodes
