"""Evaluate imported model poses before expanding the indexed mesh for OpenGL."""
from copy import copy

import numpy as np


def _cofactors(linear):
    """Signed cofactors give the normal transform even at singular blends."""
    # Keep each component contiguous while forming the nine minors.
    (a, b, c), (d, e, f), (g, h, i) = np.ascontiguousarray(linear.transpose(1, 2, 0))
    cof = np.empty((3, 3, len(linear)), dtype=linear.dtype)
    cof[0] = e*i - f*h, f*g - d*i, d*h - e*g
    cof[1] = h*c - i*b, i*a - g*c, g*b - h*a
    cof[2] = b*f - c*e, c*d - a*f, a*e - b*d
    det = a*cof[0, 0] + b*cof[0, 1] + c*cof[0, 2]
    cof *= np.where(det < 0, -1, 1).astype(linear.dtype)
    return cof.transpose(2, 0, 1)


def pose_scene(scene):
    """Share local deformation within one pose, before applying each placement."""
    from studio.model import Moved
    result = copy(scene)
    result.objects = []
    shared = {}
    for item in scene.objects:
        mesh = item.mesh
        if isinstance(mesh, Moved):
            # Instances share the imported arrays but receive fresh joint
            # matrices. Compare those exactly. The scene keeps the source
            # arrays alive until this per-pose table goes out of scope.
            bones = mesh.bones
            joints = None if bones is None else (bones.shape, bones.dtype, bones.tobytes())
            key = id(mesh.rest), id(mesh.skin), id(mesh.shapes), tuple(mesh.amounts), joints
            if key not in shared:
                shared[key] = posed(mesh)
            item = copy(item)
            item.mesh = shared[key]
        result.objects.append(item)
    return result


def posed(mesh):
    """Apply shape deltas, then skin the vertices and inverse-transpose their normals."""
    out = copy(mesh.rest)
    p, n = out.positions.copy(), out.normals.copy()
    for start, size, weight in mesh.amounts:
        changes = mesh.shapes[start:start+size]
        p[changes["at"]] += weight * changes["p"]
        n[changes["at"]] += weight * changes["n"]
    if mesh.bones is not None:
        ways = mesh.skin.shape[1] // 2
        bone_normals = None
        # Bound temporary storage even for a large skin with many influences.
        for start in range(0, len(p), 16384):
            part = slice(start, start+16384)
            skin = mesh.skin[part]
            # Import sorts weights largest first and quantizes each row to sum
            # to 65535. A rigid batch needs just one transform per bone.
            if np.all(skin[:, ways] == 65535):
                if bone_normals is None:
                    bone_normals = _cofactors(mesh.bones[:, :, :3])
                matrix = np.take(mesh.bones, skin[:, 0], axis=0)
                cof = np.take(bone_normals, skin[:, 0], axis=0)
            else:
                matrix = np.zeros((len(skin), 3, 4), "f4")
                for k in range(ways):
                    weights = skin[:, ways+k]
                    if not weights.any():
                        continue
                    weight = weights.astype("f4") / 65535
                    matrix += np.take(mesh.bones, skin[:, k], axis=0) * weight[:, None, None]
                cof = _cofactors(matrix[:, :, :3])
            p[part] = np.einsum("nij,nj->ni", matrix[:, :, :3], p[part]) + matrix[:, :, 3]
            turned = np.einsum("nij,nj->ni", cof, n[part])
            length = np.sqrt(np.einsum("ij,ij->i", turned, turned))[:, None]
            np.divide(turned, length, out=n[part], where=length > 1e-20)
    out.positions, out.normals = p, n
    return out
