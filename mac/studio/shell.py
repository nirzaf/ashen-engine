"""Write a stage as .obj, .stl or .ply, for printers, scanners' tools and every program that opens nothing newer. Such a file holds
surfaces that keep still, so all stands as it does at one moment: bent by its bones, every copy a shape of its own."""
from copy import copy
from dataclasses import replace

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from .crew import each
from .glb import OF_LOOKS, TURN, eight, linear, outward, spread, srgb
from .lighter import unit
from .schema import Problem
from .usd import stained

KINDS = {"obj": "opens in nearly every 3D program. It counts in metres with Y up. Keep the .mtl file and the pictures beside it",
         "stl": "is for 3D printing and CAD. It counts in millimetres with Z up and holds the bare shape",
         "ply": "opens in MeshLab, Blender and tools for scans. It counts in metres with Z up and has a color at every point"}


CLAMP, MIRROR = 33071, 33648                             # how a picture goes on past its edges, in the numbers of glTF


def worn(stage, clips, at):
    """The materials as they are at a moment."""
    out = [replace(q) for q in stage.looks]
    for k, w, t, v in (row for c in clips for row in c.tracks if row[1] in OF_LOOKS):
        v = np.array([np.interp(at, t, row) for row in np.asarray(v, float).reshape(len(t), -1).T]); setattr(out[k], w, tuple(v) if len(v) > 1 else float(v[0]))
    return out


def standing(stage, clips, at):
    """Every surface where it stands at a moment: a name, its piece, points, normals and triangles."""
    said = {(n, w): (t, v) for c in clips for n, w, t, v in c.tracks if w == "shapes"}
    for i, n in enumerate(stage.nodes):
        if n.mesh is None: continue
        M = np.eye(4)[None] if n.skin is not None else stage.seen(i, at, clips); bent = None
        if n.skin is not None: joints, binds = stage.skins[n.skin]; bent = np.stack([stage.seen(j, at, clips)[0] @ b for j, b in zip(joints, binds)])
        if n.copies is not None:
            C = np.tile(np.eye(4), (len(n.copies[0]), 1, 1)); C[:, :3, :3] = Rotation.from_quat(n.copies[1]).as_matrix()*np.asarray(n.copies[2], float).reshape(len(C), -1)[:, None]; C[:, :3, 3] = n.copies[0]; M = M @ C
        shares = [np.interp(at, said[i, "shapes"][0], v) for v in np.asarray(said[i, "shapes"][1], float).reshape(len(said[i, "shapes"][0]), -1).T] if (i, "shapes") in said else n.shapes
        for q in stage.meshes[n.mesh][1]:
            p, m, f = np.array(q.p, float), np.array(q.n, float), np.asarray(q.f, "i8").reshape(-1, 3)
            for push, much in zip(q.shapes, shares):
                if much: P, N = spread(push, len(p)); p += much*P; m += much*N
            if bent is not None and q.bones is not None:
                w = np.asarray(q.weights, float); w /= np.maximum(w.sum(1, keepdims=True), 1e-12); B = sum(w[:, k, None, None]*bent[q.bones[:, k], :3] for k in range(w.shape[1]))
                p, m = np.einsum("nij,nj->ni", B[:, :, :3], p)+B[:, :, 3], np.einsum("nji,nj->ni", np.linalg.pinv(B[:, :, :3]), m)
                f = outward(p, m, f)
            for one in M:
                A = one[:3, :3]; flat = np.linalg.det(A); tilt = np.linalg.inv(A).T if abs(flat) > 1e-18 else A
                yield n.name, q, p @ A.T+one[:3, 3], unit(m @ tilt.T), f[:, ::-1] if flat < 0 else f


def sampled(a, uv, ways):
    h, w = a.shape[:2]
    at = np.stack([np.clip(v, 0, 1) if way == CLAMP else 1-abs(v % 2-1) if way == MIRROR else v % 1 for v, way in zip(np.nan_to_num(uv).T, ways)], 1)
    return linear(a[np.minimum((at[:, 1]*h).astype(int), h-1), np.minimum((at[:, 0]*w).astype(int), w-1), :3]/255.)


def inked(stage, q):
    """The color at each point as bytes, with what its picture shows there."""
    look = stage.looks[q.look]; c = np.tile(np.asarray(look.color[:3], float), (len(q.p), 1))
    if q.ink is not None: c *= q.ink[:, :3]
    uv = q.dye if q.dye is not None else q.uv
    if look.base is not None and uv is not None: c *= sampled(look.base, uv, look.ways[0])
    glow = np.asarray(look.glow)
    if look.shine is not None and q.uv is not None: glow = glow*sampled(look.shine, q.uv, look.ways[3])
    return eight(srgb(c+glow))


def lines(form, rows): return ("\n".join(map(form.__mod__, map(tuple, rows.tolist())))+"\n").encode() if len(rows) else b""


def write(stage, path, end, clips, at, beside, say):
    """Write the file. `beside` makes a path for a file that goes with it, from how its name ends, and gives the name it will have."""
    stage = copy(stage); stage.looks = worn(stage, clips, at)
    if end == "obj": return obj(stage, path, clips, at, beside, say)
    rows = standing(stage, clips, at)
    if end == "stl":
        count = 0
        with open(path, "wb") as file:
            file.write(b"Ashen, in millimetres, z up".ljust(80)+bytes(4))
            for _, _, p, _, f in rows:
                t = np.zeros(len(f), [("n", "<f4", 3), ("p", "<f4", (3, 3)), ("more", "<u2")]); t["p"] = (p @ TURN*1000)[f]; side = np.cross(t["p"][:, 1]-t["p"][:, 0], t["p"][:, 2]-t["p"][:, 0]); t["n"] = unit(side.astype(float))
                file.write(t[(side*side).sum(1) > 0].tobytes()); count += int(((side*side).sum(1) > 0).sum())      # a printer stumbles over triangles without a surface
            if not count: raise Problem("name", "Nothing in it has a surface at this moment")
            file.seek(80); file.write(count.to_bytes(4, "little"))
        return
    points, faces, base = [], [], 0
    for _, q, p, n, f in rows:
        v = np.empty(len(p), [("p", "<f4", 3), ("n", "<f4", 3), ("c", "u1", 3)]); v["p"], v["n"], v["c"] = p @ TURN, n @ TURN, inked(stage, q); t = np.empty(len(f), [("k", "u1"), ("f", "<i4", 3)]); t["k"], t["f"] = 3, f+base; base += len(p); points.append(v.tobytes()); faces.append(t.tobytes())
    head = ["ply", "format binary_little_endian 1.0", "comment Ashen, in metres, z up", f"element vertex {base}", *(f"property float {k}" for k in ("x", "y", "z", "nx", "ny", "nz")), *(f"property uchar {k}" for k in ("red", "green", "blue")), f"element face {sum(map(len, faces))//13}", "property list uchar int vertex_indices", "end_header"]
    with open(path, "wb") as file: file.write(("\n".join(head)+"\n").encode()); [file.write(b) for b in (*points, *faces)]


def obj(stage, path, clips, at, beside, say):
    """Programs differ in how they read a color written as numbers and hardly any looks at colors on points, so every color is a picture."""
    looks, used, stains, before, base = list(stage.looks), {}, {}, None, 1; word = lambda s: "_".join(str(s).split()) or "thing"; mtl, name = beside(".mtl")
    todo = {id(q): (replace(q, n=np.c_[np.arange(len(q.p)), np.zeros((len(q.p), 2))]), looks[q.look]) for _, some, _ in stage.meshes for q in some if q.ink is not None and looks[q.look].base is None}
    for k, (q, look) in zip(todo, each(stained, todo.values())): stains[k] = q, q.n[:, 0].astype("i8"), len(looks); looks.append(look)      # which point each corner was travels as its normal
    if any(q.ink is not None and looks[q.look].base is not None for _, some, _ in stage.meshes for q in some): say("Colors at the points of a surface that also has a picture stay out of an .obj. A .glb or .ply has them.")
    with open(path, "wb") as file:
        file.write(f"# Ashen, in metres, y up\nmtllib {name}\n".encode())
        for title, q, p, n, f in standing(stage, clips, at):
            k = q.look
            if id(q) in stains:
                back = f[:, 0] != np.asarray(q.f).reshape(-1, 3)[:, 0]
                q, src, k = stains[id(q)]; p, n, f = p[src], n[src], np.where(back[:, None], q.f[:, ::-1], q.f)
            own = q.dye is None or looks[k].base is None; uv = q.uv if own else q.dye; key = used.setdefault((k, own), f"{word(looks[k].name)}_{len(used)}")
            if title != before: file.write(f"o {word(title)}\n".encode()); before = title
            file.write(lines("v %.6g %.6g %.6g", p)); file.write(lines("vt %.6g %.6g", np.c_[uv[:, 0], 1-uv[:, 1]] if uv is not None else np.zeros((len(p), 2)))); file.write(lines("vn %.4g %.4g %.4g", n)); file.write(f"usemtl {key}\ns 1\n".encode())
            file.write(lines("f %d/%d/%d %d/%d/%d %d/%d/%d", np.repeat(f+base, 3, 1))); base += len(p)
    text, known = [], {}
    def picture(a, what, part=slice(3)):
        key = (id(a) if a.ndim == 3 else a.tobytes()), what
        if key not in known: file, known[key] = beside(f"-{len(known)+1}.png"); Image.fromarray(np.ascontiguousarray(a[..., part] if a.ndim == 3 else np.tile(a, (4, 4, 1)))).save(file, "PNG", compress_level=4)
        return known[key]
    for (k, own), key in used.items():
        q = looks[k]; rgb = lambda c: " ".join(f"{v:.4f}" for v in c); tint = np.asarray(q.color[:3], float)
        text += [f"newmtl {key}", "Kd "+(rgb(srgb(tint)) if q.base is not None else "1 1 1"), "Ks "+rgb([.5*q.mirror]*3), "Ke "+rgb(np.asarray(q.glow, float)), f"d {float(q.color[3])*(1-.7*q.clear):.4f}", f"Ns {np.clip(2/max(q.rough, .03)**4-2, 0, 1000):.2f}", f"Pr {q.rough:.4f}", f"Pm {q.metal:.4f}", "illum 2", "map_Kd "+"-clamp on "*(CLAMP in q.ways[0][:2])+picture(q.base if q.base is not None else eight(srgb(tint)), "color")]
        if q.base is not None and q.veil and q.base.shape[2] == 4: text.append("map_d "+picture(q.base, "solid", 3))
        if own and q.finish is not None: text += ["map_Pr "+picture(q.finish, "rough", 1), "map_Pm "+picture(q.finish, "metal", 2)]
        if own and q.normal is not None: text.append("norm "+picture(q.normal, "normal"))
        if own and q.shine is not None and max(q.glow) > 0: text.append("map_Ke "+picture(q.shine, "glow"))
    mtl.write_text("\n".join(text)+"\n")
