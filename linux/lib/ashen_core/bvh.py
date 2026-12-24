"""Build the portable GL 4.1 secondary-ray acceleration texture.

Sort triangle centroids along a Morton curve. A balanced, depth-first tree
over groups of four has an escape index at each node. A missed subtree
costs one jump in GLSL, with no per-fragment stack or recursion.
"""
import numpy as np


def _spread(x):
    x = (x | x << 16) & 0x030000ff
    x = (x | x << 8) & 0x0300f00f
    x = (x | x << 4) & 0x030c30c3
    return (x | x << 2) & 0x09249249


def pack(vertices, max_side, budget=None):
    """Return RGBA32F rows and the node count. Positions are in world space."""
    triangles = vertices.reshape(-1, 3, vertices.shape[-1])
    # Stochastically covered smoke is a volume, not a solid blocker.
    mask = triangles[:, 0, 11] <= 1.5
    count = int(mask.sum())
    leaves = max(1, (count + 3) // 4)
    height = (leaves - 1).bit_length()
    base = 1 << height
    nodes = 2 * base - 1
    texels = 2 * nodes + 8 * count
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
