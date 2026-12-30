"""World-space triangles for the renderers that do not place shared meshes on the GPU.

The Metal renderer uploads each mesh once and places it in the vertex stage.
OpenGL and Warp take one packed row per corner instead: position, normal,
albedo, finish, reflection, emission and tag. A swarm becomes one copy after
another.
"""
from copy import copy
import weakref

import numpy as np

from .threads import together

BATCH = 16384  # corners per batch of temporary transforms and normal lengths
LIMIT = 8_000_000  # triangles, about 1.5 GB of rows. Where corners share them, more triangles fit


def visible_ranges(scene):
    """Group copies with the same visible triangle range before counting or packing."""
    if not any(hasattr(o, "drawn") for o in scene.objects):
        return scene
    result = copy(scene)
    result.objects = []
    for o in scene.objects:
        if not hasattr(o, "drawn"):
            result.objects.append(o)
            continue
        ranges, level = np.unique(o.records[:, [29,35]].astype(int), axis=0, return_inverse=True)
        for k, (start, end) in enumerate(ranges):
            if start == end:
                continue
            part = o.subset(level.ravel() == k)
            part.records[:,35] = part.records[:,34]*np.linalg.norm(part.records[:,2:12:4], axis=1)
            part.mesh = copy(o.mesh)
            part.mesh.corners = o.mesh.corners[3*start:3*end]
            result.objects.append(part)
    return result


BESIDE = 25                                  # metres from a wet street in which whoever looks stands in its town


def mirror(scene, eye):
    """How high the one flat mirror lies that a picture from here shows, or None. Whatever is left out of a picture and whatever
    is drawn in it go by this, in every renderer.

    `mirrors` are the wet streets and canals of the towns, a row for each piece: its middle in XYZ and half its length and half
    its width in XY. The nearest one below the eye has the picture. Beside other water that is so while the eye is in the town,
    and from anywhere else the picture belongs to that water. What the other one shows is far off then, where a few metres
    between them make no difference."""
    lake, rows = scene.reflection_z, getattr(scene, "mirrors", ())
    if len(rows):
        away = np.asarray(eye, float)-rows[:, :3]
        half = rows[:, 3:].reshape(-1, 2, 2)
        long = np.linalg.norm(half, axis=2)
        aside = np.maximum(0, np.abs((half @ away[:, :2, None])[:, :, 0])/long-long)
        far = np.linalg.norm(aside, axis=1)
        near = np.flatnonzero((away[:, 2] > 0) & ((far < BESIDE) | (lake is None)))
        if len(near): return float(rows[near[np.argmin(np.hypot(far, away[:, 2])[near])], 2])
    return None if lake is None else float(lake)


def filled(item):
    """How many corners an item takes up, in all its copies."""
    order = getattr(item.mesh, "corners", None)
    return (len(item.mesh.positions) if order is None else len(order))*getattr(item, "count", 1)


def dressed(out, surface, records):
    """The same clothes in each wearer's colours."""
    rgb = records[:, 32:36].astype("u4")
    dyes = ((rgb[..., None] >> [16,8,0]) & 255).astype("f4")/255
    for i in range(4):
        use = surface[:,0] == -1-i
        out[:,use] = dyes[:,i:i+1]**2*surface[use,1,None]
    thin = (surface[:,0]==-4)&(surface[:,2]<0)
    if thin.any():
        skin = ((-surface[thin,2,None].astype("i4") >> [16,8,0]) & 255)/255
        out[:,thin] += skin**2


def _figure(surface):
    """Plain materials for a generated character.

    Its finish holds local coordinates and a negative surface kind that only
    Core.metal shades. Use the matte finish Metal gives figures in reflections
    and colour the pupil and the white of the eye from the iris coordinates.
    """
    out = np.array(surface, "f4")
    kind = out[:, 5]
    figure = kind < 0
    from .sculpt import eye_surface
    eye = eye_surface(kind)
    radius = np.hypot(out[eye, 3], out[eye, 4])[:, None]
    colour = np.where(radius < .38, (.003, .002, .005), out[eye, :3])
    out[eye, :3] = np.where(radius > .97, (.54, .50, .47), colour)
    out[figure, 3:] = .57, 0, 0
    return out


def _mean_finish(d):
    """Use the same dye and measured defaults as the material atlas."""
    from .matter import rgb, source
    if "color" not in d or "roughness" not in d:
        curve = source(d["piece"])[1]
    color = rgb(d["color"]) if "color" in d else curve[18,3,:3]
    rough = d["roughness"] if "roughness" in d else float(curve[17,32,0])
    return color*d.get("dye",1), rough, d["metal"]


def _plant(surface):
    """Leaves carry blade coordinates, stems and painted branches carry recipe numbers."""
    out = np.array(surface, "f4")
    kind = out[:, 5]
    stem = kind >= 32
    painted = (kind == .5) & (out[:, 4] >= 32)
    code = np.where(stem, kind, np.where(painted, out[:, 4], 0))
    out[:, 3:] = .57, 0, 0
    return _dyed(out, code, stem | painted)


def _dyed(out, code, some):
    """Give the places a recipe number covers the mean colour and finish of that recipe."""
    from .matter import recipes
    for number in np.unique(code[some]):
        tint, rough, metal = _mean_finish(recipes[round(number)-32][0])
        use = code == number
        out[use, :3] *= tint
        out[use, 3:5] = rough, metal
    return out


class Finishes:
    """The recipes in one surface and the points shared by the two sides of their cuts."""
    seam = None

    @staticmethod
    def kind(code): return np.where(code >= 32, code, 0)

    def __init__(self, surface):
        from .matter import recipes, reflected
        code = surface[:, 5]
        self.split = bool(np.any(code != code[0]))
        self.rows, self.mirrors = {}, 0
        for k in np.unique(self.kind(code)) if self.split else (code[0],):
            use = slice(None) if not self.split else code == k if k else code < 32
            rough, metal = surface[use, 3], surface[use, 4]
            if k:
                _, r, m = self.rows[k] = _mean_finish(recipes[int(k)-32][0])
            else: r, m = .55, 0.
            least = rough.min() if m > .3 else rough.min(where=metal > .3, initial=np.inf)
            self.mirrors |= reflected(least+r-.55)

    def inked(self, surface):
        out = np.array(surface, "f4")
        for k, (tint, rough, metal) in self.rows.items():
            use = surface[:, 5] == k if self.split else slice(None)
            out[use, :3] *= tint
            out[use, 3] = np.clip(out[use, 3]+rough-.55, .05, 1)
            out[use, 4] = np.maximum(out[use, 4], metal)
            out[use, 5] = 0
        return out

    def joined(self, count):
        """One geometric point for each set of copies, in the original order."""
        first = count-len(self.seam)
        same, back = np.unique(self.seam, return_inverse=True)
        return np.r_[np.arange(first), same], np.r_[np.arange(first), first+back]


_once = {}          # (what was worked out, id of the array) -> the array, weakly, and the answer


def _fixed(array):
    """Whether nobody can write to an array, neither itself nor through what it is a view of, down to the bytes, such as
    those of a kept file mapped to be read."""
    while isinstance(array, np.ndarray):
        if array.flags.writeable:
            return False
        array = array.base
    if array is None:
        return True
    try:
        return memoryview(array).readonly
    except TypeError:
        return False


def once_for(array, work):
    """work(array), worked out once for an array nobody can write to, as those of the parts of a sculpture at rest are from
    pose to pose. Other arrays are read every time. The engine repaints colours in such a part by opening it for a moment,
    so work must not read the colours of a surface."""
    key = work, id(array)
    found = _once.get(key)
    if found is not None and found[0]() is array:
        return found[1]
    made = work(array)
    if _fixed(array):
        _once[key] = weakref.ref(array, lambda _: _once.pop(key, None)), made
    return made


def finishes(mesh):
    return getattr(getattr(mesh, "rest", mesh), "mixed", False)


def inked(mesh):
    """Colours and finish of a mesh. What parts and strokes of a sculpture are made of is there in its mean colour."""
    mixed = finishes(mesh)
    return mixed.inked(mesh.surface) if mixed else mesh.surface


def inks(surface):
    """The same for rows away from their mesh."""
    return Finishes(surface).inked(surface) if len(surface) and surface[:, 5].max() >= 32 else surface


def plain_finish(mat):
    """Reduce a recipe to the uniform finish a triangle renderer can carry."""
    from .matter import recipes
    d, cover, wear = recipes[mat.matter-32]
    if cover or wear:
        raise ValueError("Use OpenGL or Metal for material layers and wear")
    if isinstance(d["piece"], tuple) or "." in d["piece"] or d.get("colors") or d["lay"] in ("laid","heap"):
        raise ValueError("Use OpenGL or Metal for mixed, pictured or patterned materials")
    effects = ("through", "moss", "wet", "dust", "rust", "years", "patina", "stain", "peel", "frost", "burn", "bleach")
    if effect := next((k for k in effects if d[k]), None):
        raise ValueError(f"Use OpenGL or Metal for the {effect} material effect")
    tint, rough, metal = _mean_finish(d)
    return tint, min(1.,max(.05,mat.roughness+rough-.55)), max(mat.metallic,metal), mat.grain, d["glow"]


def material_row(mat, plain=False):
    """The nine values shared by every corner of a plain object."""
    if plain and getattr(mat, "matter", 0):
        tint, rough, metal, grain, glow = plain_finish(mat)
        return (*(mat.linear_rgb()*tint), rough, metal, grain, mat.reflection, mat.emission+glow, mat.tag)
    return (*mat.linear_rgb(), mat.roughness, mat.metallic, mat.grain, mat.reflection,
            getattr(mat, "emission", 0), getattr(mat, "tag", 0))


def _normalize(normals):
    # Three components in float32, in the same order as the row-wise norm.
    def measured(first):
        rows = normals[first:first+BATCH]
        x, y, z = rows.T
        length = x*x + y*y + z*z
        rows /= np.sqrt(length)[:, None]

    starts = range(0, len(normals), BATCH)
    if len(normals) <= 16*BATCH:
        for first in starts:
            measured(first)
    else:      # each row by itself, so any thread may take any batch
        together(measured, starts)


def _single(chunk, item, pick, optics):
    mesh = item.mesh
    chunk[:, :3] = (mesh.positions @ item.transform.T + item.position)[pick]
    chunk[:, 3:6] = (mesh.normals @ np.linalg.inv(item.transform))[pick]
    _finish(chunk, item, optics)


def holds(item):
    """What rain finds. 0 is a thing, which drains. On ground, 1 plus how well water stands there."""
    if (said := getattr(item, "holds", None)) is not None:
        return 1+said                                  # a ground layer says
    mat = item.material
    if getattr(item.mesh, "wave_surface", False):
        return 3.                                      # water that has waves
    if getattr(item, "_nature_tag", None) == "water": return 4.   # still water or a stream
    drinks, made = getattr(mat, "drinks", None), getattr(mat, "made", None)
    if drinks is None and isinstance(made, dict): drinks = made.get("drinks")
    if drinks is not None:
        return 2.-drinks                               # its maker says, so it takes rain as ground does
    ground = (getattr(item, "floor", False) or getattr(item, "owner", None) == "floor" or hasattr(item.mesh, "grove")
              or getattr(item, "studio_primitive", (None,))[0] == "terrain")
    return 2. if ground else 0.                        # bare floors, land and terrain are hard


def same_particles(first, other):
    """Sparks and motes share one mesh. Hold all the vertices of a particle together when it starts over."""
    a, b = getattr(first.mesh, "born", None), getattr(other.mesh, "born", None)
    if a is None or b is None or a.shape != b.shape: return other
    changed = a != b
    if not changed.any(): return other
    part = copy(other)
    part.mesh = copy(other.mesh)
    part.mesh.born = a
    for field in ("positions", "normals"):
        values = getattr(other.mesh, field).copy()
        values.reshape(len(a), -1, 3)[changed] = getattr(first.mesh, field).reshape(len(a), -1, 3)[changed]
        setattr(part.mesh, field, values)
    return part


def motion_ids(item):
    """Match a copy and its birth exactly, even when the order or the size of the swarm changes."""
    ids = getattr(item, "ids", None)
    born = getattr(item, "born", None)
    if born is None: return ids
    if born.ndim == 2:
        # Keep the full sequence of births. A sum or hash can join two different lives.
        fields = ["born", *(f"born{i}" for i in range(1, born.shape[1]))]
        keys = np.empty(len(ids), [("copy", ids.dtype), *((k, float) for k in fields)])
        keys["copy"] = ids
        for k, values in zip(fields, born.T): keys[k] = values
        return keys
    keys = np.empty(len(ids), [("copy", ids.dtype), ("born", float)])
    keys["copy"], keys["born"] = ids, born
    return keys


def packed_optics(mat, casts):
    """Keep the three bytes for transmission, brush and whole millimetres. Below one millimetre
    the top byte is free, so even -65536 and its fraction fit exactly in a float at 1/128 mm."""
    mm = getattr(mat, "thickness", 0)*1000
    wall = max(1, round(mm*128))/128 if 0 < mm < 1 else round(mm)
    packed = (round(getattr(mat, "transmission", 0)*255) + 256*round(getattr(mat, "brush", 0)*255)
              + (wall if wall < 1 else 65536*wall))
    return packed if casts else -packed-1


def _finish(chunk, item, optics):
    mat = item.material
    chunk[:, 6:15] = material_row(mat, plain=not optics)
    if optics:
        chunk[:, 15] = packed_optics(mat, item.casts_shadow)
        if not getattr(mat, "emission", 0):           # what does not glow says here what rain finds
            chunk[:, 13] = -holds(item)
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


def swarm_materials(out, rows, finish=None):
    """Broadcast each record's material over corners or triangles."""
    out[..., :3] = rows[:, None, 24:27]
    out[..., 6:9] = rows[:, None, 15:24:4]
    if finish is None:
        out[..., 3:6] = np.minimum(rows[:, None, 28:31], 1)
    else:
        tint, rough, metal, grain, glow = finish
        out[..., :3] *= tint
        out[..., 3:6] = rough, metal, grain
        out[..., 7] += glow


def _rows(item, width, optics, data):
    """The material of an item, or of each copy in a swarm, as it goes into every corner."""
    out = np.zeros((getattr(item, "count", 1), width), "f4")
    if hasattr(item, "records"):
        r = item.records
        swarm_materials(out[:, None, 6:], r)
        if optics:
            out[:, 15] = r[:, 27]
            out[:, 13] = np.where(r[:, 19], r[:, 19], -r[:, 31])
        if data:
            out[:, 15+optics:19+optics] = r[:, 32:36]
    else:
        _finish(out, item, optics)
    return out


def _swarm(chunk, item, pick, optics):
    """Place every copy from its record. See studio.swarm for the layout."""
    r, mesh = item.records, item.mesh
    finish = plain_finish(item.material) if not optics and getattr(item.material, "matter", 0) else None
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
        swarm_materials(material, rows, finish)
        if optics:
            material[:, 0, 9] = rows[:, 27]
            material[:, 0, 7] = np.where(rows[:, 19], rows[:, 19], -rows[:, 31])
        out[..., 6:15+optics] = material


def _strands(chunk, item, pick, surface, strands, start, total):
    """Keep the flat edges for shadows. Turn about the transformed centre line for the camera."""
    kind = surface[:, 5]
    hair = ((np.abs(kind+11.35) < .5) | (kind == -19)) & (surface[:, 4] != 0)
    if not hair.any():
        return
    if not strands:
        strands.append(np.zeros((total, 3), 'f4'))
    offsets = strands[0][start:start+len(chunk)]
    use = hair[pick]
    tangent = item.mesh.normals[hair]
    axis = np.where(abs(tangent[:, 2:]) < .95, np.float32([0,0,1]), np.float32([0,1,0]))
    side = np.cross(tangent, axis)
    _normalize(side)
    indices = np.cumsum(hair)[pick][use]-1
    turns = item.records[:, :12].reshape(-1,3,4)[:, :, :3] if hasattr(item, "records") else [item.transform]
    rows = chunk.reshape(len(turns), -1, chunk.shape[1])
    for out, delta, turn in zip(rows, offsets.reshape(len(turns), -1, 3), turns):
        across = side @ turn.T
        delta[use] = (across*surface[hair, 4:5])[indices]
        out[use, 10] *= np.linalg.norm(across, axis=1)[indices]
        along = np.asarray(tangent @ turn.T, "f4")
        _normalize(along)
        out[use, 3:6] = along[indices]


def flatten(scene, shadows=True, local=False, optics=False, data=False, matter=False, strands=None, fill=None):
    """Return (vertices, casters).

    local adds three columns with each corner's position in its own mesh.
    data adds four before those with the numbers a shot gave each copy of a swarm.
    optics is for a renderer with all of Core.metal's surfaces, such as OpenGL.
    It adds a column for glass and brushed metal, keeps the skin, hair and eyes
    of a generated character and draws smoke. Otherwise characters get plain
    materials and smoke is left out. Pass an empty list as strands to receive
    a buffer of world-space edge offsets only if there are ribbons.
    fill can make the rows and lay out some items faster. It gets the rows,
    where those of an item start and end, the item and one row per copy with
    its material. False leaves the item to this function. Its room says how
    many rows an item gets, for corners that meet in a point can share one.
    """
    own = 15+optics
    width = own+4*data+4*matter+3*local
    if not optics:
        scene = visible_ranges(scene)
    else:
        from .head import held_open, lips
        from .sculpt import Figure
    items = [item for item in scene.objects if optics or not hasattr(item.mesh, "smoke")]
    if not optics and any(getattr(item.mesh, "paint", None) for item in items):
        raise RuntimeError("Pictures need the Metal or the OpenGL renderer")
    if any(hasattr(item.mesh, "rest") for item in items):
        raise ValueError("Places that move are drawn on a Mac, and figures from pictures, sculptures and models that move also with OpenGL on Linux. Everything else in this scene can be drawn here, and so can a place with life 0")
    if not items:
        return np.empty((0, width), "f4"), None
    corners = [getattr(item.mesh, "corners", None) for item in items]
    sizes = [filled(item) for item in items]
    triangles = sum(sizes)//3
    if fill:
        sizes = [fill.room(item, size) for item, size in zip(items, sizes)]
    if sum(sizes) > 3*LIMIT:
        raise ValueError(f"This scene has {triangles:,} triangles and takes {sum(sizes):,} rows of points. This renderer has room for {3*LIMIT:,}. "
                         "Use fewer or simpler copies, or render it on a Mac")
    vertices = fill.rows(sum(sizes), width) if fill else np.empty((sum(sizes), width), "f4")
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
        if optics and isinstance(mesh, Figure) and not hasattr(mesh, "rule") and not hasattr(mesh, "damp"):
            inside = once_for(mesh.surface, lips)
            if inside is not None:
                # Both corner packers lose the indices of the lips. Keep the shared finish for later poses.
                item = copy(item)
                item.mesh = mesh = copy(mesh)
                mesh.surface = mesh.surface.copy()
                held_open(mesh.surface, mesh.positions, inside, .00001)
        if fill and stop == i+1 and fill(vertices, start, end, item, _rows(item, width, optics, data)):
            start = end
            continue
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
        code = getattr(item.material, "matter", 0) if matter else 0
        rest = getattr(mesh,"still",getattr(mesh,"flat",mesh.positions))      # what is painted on a sculpture moves along with it
        if hasattr(mesh, "surface") and not code:
            surface = np.asarray(inked(mesh), "f4")
            if optics:
                selected = surface[pick]
            elif hasattr(mesh, "rule"):
                selected = _plant(surface[pick])
            else:
                selected = _figure(surface)[pick]
            chunk.reshape(count, -1, width)[..., 6:12] = selected
            if strands is not None and not hasattr(mesh, "rule") and not hasattr(mesh, "damp"):
                _strands(chunk, item, pick, surface, strands, start, len(vertices))
            if swarm and count and item.records[0, 30] == -21:
                dressed(chunk.reshape(count, -1, width)[..., 6:9], selected, item.records)
            if swarm and hasattr(mesh,"rule"):
                chunk.reshape(count, -1, width)[..., 6:9] *= item.records[:,None,24:27]
        if hasattr(mesh, "smoke"):
            chunk.reshape(count, -1, width)[..., 11] = 2+np.asarray(mesh.smoke, "f4")[pick]
        if data:
            values = item.records[:, None, 32:36] if swarm else 0
            if hasattr(mesh, "foundation") or hasattr(mesh, "pavement"):
                # A stretched group can give the two walls nonperpendicular normals.
                # Octahedral coordinates keep both in four floats, identity zero for hooks.
                axes = item.records[:, 12:24].reshape(count, 3, 4)[:, :, :2].transpose(0, 2, 1) if swarm else np.linalg.inv(item.transform)[None, :2]
                axes = axes / np.abs(axes).sum(2, keepdims=True)
                xy = axes[:, :, :2]
                folded = (1 - np.abs(xy[:, :, ::-1])) * np.where(xy < 0, -1, 1)
                values = np.where(axes[:, :, 2:] < 0, folded, xy).reshape(count, 1, 4) - [1, 0, 0, 1]
            chunk.reshape(count, -1, width)[..., own:own+4] = values
        if matter and not code:
            chunk[:,own+4*data:own+4*data+4] = 0
        if code:
            chunk[:,11] = 0
            # Like coreGeometry, keep the lengths of the three axes, without their turn.
            axes = item.records[:,:12].reshape(count,3,4)[:,:,:3] if swarm else np.broadcast_to(item.transform,(count,3,3))
            at = own+4*data
            block = chunk.reshape(count,-1,width)[...,at:at+4]
            block[...,:3] = rest[pick]*np.linalg.norm(axes,axis=1)[:,None,:]
            block[...,3] = code
        if local:
            chunk.reshape(count, -1, width)[..., -3:] = rest[pick]
        if code and hasattr(mesh,"surface") and (mesh.surface[:,5] <= -32).any():      # else these are its own colours
            dust = mesh.surface[pick]
            copies = chunk.reshape(count, -1, width)
            if hasattr(mesh,"damp"):
                copies[...,6:9] *= 1-.59*dust[:,3:4]
                copies[...,9] -= .34*dust[:,3]
            copies[...,10:12] = dust[:,[5,4]]
            copies[...,-3:] = dust[:,:3]
        start = end
    _normalize(vertices[pending:, 3:6])
    casters = None
    if shadows:
        casts = [item.casts_shadow for item in items]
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
