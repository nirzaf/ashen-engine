"""Shape Studio text with HarfBuzz and extrude its outlines in the XZ plane."""
import ctypes as ct
from functools import lru_cache
from itertools import groupby
from pathlib import Path
import unicodedata

import numpy as np
import shapely as sh
from shapely.affinity import translate
import uharfbuzz as hb

from ashen_core import Mesh
from .letters import face, instead, opened
from .world import settle


@lru_cache(maxsize=32)
def _font(which):
    if which is None:
        return hb.Font(hb.Face(opened(None, 64).font_bytes))
    path, index, style = which
    font = hb.Font(hb.Face(Path(path).read_bytes(), index))
    if style:
        for i, instance in enumerate(font.face.named_instances):
            if font.face.get_name(instance.subfamily_name_id) == style:
                font.var_named_instance = i
                break
    return font


class _Pen:
    """Approximate curves to within a small fraction of a capital's height."""
    def __init__(self, tolerance):
        self.paths = []
        self.tolerance = tolerance

    def moveTo(self, point):
        self.paths.append([point])

    def lineTo(self, point):
        self.paths[-1].append(point)

    def closePath(self):
        self.lineTo(self.paths[-1][0])

    def _curve(self, *controls):
        points = np.asarray([self.paths[-1][-1], *controls])
        # Bound the chord error using the second differences of the controls.
        bend = np.linalg.norm(np.diff(points, n=2, axis=0), axis=1).max()
        steps = max(1, int(np.ceil(np.sqrt(bend / self.tolerance))))
        t = (np.arange(1, steps + 1) / steps)[:, None, None]
        while points.shape[-2] > 1:
            points = (1-t)*points[..., :-1, :] + t*points[..., 1:, :]
        self.paths[-1].extend(points[:, 0].tolist())

    qCurveTo = curveTo = _curve


@lru_cache(maxsize=1024)
def _glyph(which, glyph):
    font = _font(which)
    pen = _Pen(font.face.upem * .00035)
    font.draw_glyph_with_pen(glyph, pen)
    # Subdivide intersecting contours first. The nonzero winding rule keeps
    # overlapping strokes filled while preserving counters such as the two in B.
    rings = [sh.LinearRing(p) for p in pen.paths if len(p) >= 4]
    if not rings:
        return sh.Polygon()
    regions = sh.get_parts(sh.polygonize(sh.get_parts(sh.unary_union(rings))))
    inside = sh.contains(sh.polygons(rings)[:, None], sh.point_on_surface(regions))
    winding = np.where(sh.is_ccw(rings), 1, -1) @ inside
    return sh.unary_union(regions[winding != 0])


@lru_cache(maxsize=512)
def _cluster(which, scale, glyphs):
    """Keep marks relative to their base glyph, independent of the line origin."""
    pieces = []
    for glyph, x, y in glyphs:
        shape = _glyph(which, glyph)
        if not shape.is_empty:
            pieces.append(sh.transform(shape, lambda p: (p + (x, y))*scale))
    return sh.unary_union(pieces) if pieces else None


@lru_cache(maxsize=4096)
def _script(char):
    """Use the shaper's Unicode data. Common and inherited characters return None."""
    buf = hb.Buffer()
    buf.add_str(char)
    buf.guess_segment_properties()
    return buf.script


def _runs(words, own):
    """Split on font or script changes, with marks and punctuation kept in context."""
    script = which = None
    start = 0
    for i, char in enumerate(words):
        font = which if i and unicodedata.combining(char) else instead(own, char)
        current = _script(char)
        if i and (font != which or (script and current and script != current)):
            yield start, which, words[start:i]
            start = i
            script = None
        script = current or script
        which = font
    if start < len(words):
        yield start, which, words[start:]


@lru_cache(maxsize=1)
def _bidi():
    """Load the same optional system library used for Linux titles."""
    try:
        lib = ct.CDLL("libfribidi.so.0")
    except OSError:
        return None
    u32, index, level = ct.c_uint32, ct.c_int, ct.c_byte
    lib.fribidi_get_bidi_type.argtypes = [u32]
    lib.fribidi_get_bidi_type.restype = u32
    lib.fribidi_log2vis.argtypes = [ct.POINTER(u32), index, ct.POINTER(u32), ct.POINTER(u32),
                                   ct.POINTER(index), ct.POINTER(index), ct.POINTER(level)]
    lib.fribidi_log2vis.restype = level
    return lib


def _visual_runs(words, own):
    """Resolve direction across fonts, then shape logical substrings in visual order."""
    types = {unicodedata.bidirectional(c) for c in words}
    rtl = not types.isdisjoint({"R", "AL", "RLE", "RLO", "RLI"})
    lib = _bidi() if rtl or "AN" in types else None
    if lib is None:
        runs = list(_runs(words, own))
        # HarfBuzz can still shape a single right-to-left run.
        if rtl and (len(runs) > 1 or types.intersection({"L", "EN", "AN", "RLE", "RLO", "RLI"})):
            raise ValueError("Mixed-direction text needs FriBidi. Install libfribidi0 on Debian or Ubuntu")
        for start, which, chars in runs:
            yield start, which, chars, "ltr" if not rtl and "AN" in types else None
        return
    n = len(words)
    text = (ct.c_uint32*n)(*map(ord, words))
    positions, levels = (ct.c_int*n)(), (ct.c_byte*n)()
    # Start neutral so the first strong character determines the line direction.
    base = ct.c_uint32(lib.fribidi_get_bidi_type(ord("!")))
    if not lib.fribidi_log2vis(text, n, ct.byref(base), None, positions, None, levels):
        raise ValueError("Could not resolve text direction")
    runs = []
    offset = 0
    for level, group in groupby(levels):
        end = offset + sum(1 for _ in group)
        direction = "rtl" if level % 2 else "ltr"
        for start, which, chars in _runs(words[offset:end], own):
            runs.append((offset + start, which, chars, direction))
        offset = end
    yield from sorted(runs, key=lambda run: positions[run[0]])


def _layout(text, font, align, spacing, line):
    own = face(font)
    primary = _font(own)
    height = primary.get_glyph_extents(primary.get_nominal_glyph(ord("H")) or 0)
    em = primary.face.upem / height.y_bearing if height and height.y_bearing > 0 else 1.4
    for row, words in enumerate(text.split("\n")):
        placed, x = [], 0.
        for start, which, chars, direction in _visual_runs(words.rstrip(), own):
            f = _font(which)
            scale = em / f.face.upem
            buf = hb.Buffer()
            # Direction controls affect shaping but must not add letter spacing.
            buf.flags = hb.BufferFlags.REMOVE_DEFAULT_IGNORABLES
            buf.add_str(chars)
            buf.guess_segment_properties()
            if direction:
                buf.direction = direction
            hb.shape(f, buf, {"liga": False, "clig": False} if spacing else {})
            pairs = zip(buf.glyph_infos, buf.glyph_positions)
            for cluster, group in groupby(pairs, lambda pair: pair[0].cluster):
                glyphs, advance = [], 0
                for info, pos in group:
                    glyphs.append((info.codepoint, advance + pos.x_offset, pos.y_offset))
                    advance += pos.x_advance
                shape = _cluster(which, scale, tuple(glyphs))
                if shape is not None:
                    placed.append((start + cluster, shape, x))
                x += advance*scale + spacing
        shift = -(x-spacing) * {"left": 0, "center": .5, "right": 1}[align]
        # Position in HarfBuzz visual order, then animate in source order.
        for _, shape, at in sorted(placed, key=lambda item: item[0]):
            yield shape, at + shift, -row*line*em


def _cap(shape, y, back=False):
    triangles = sh.get_parts(sh.constrained_delaunay_triangles(shape))
    flat = sh.get_coordinates(sh.orient_polygons(triangles, exterior_cw=back)).reshape(-1, 4, 2)[:, :3]
    xyz = np.empty((*flat.shape[:2], 3))
    xyz[:, :, [0, 2]] = flat
    xyz[:, :, 1] = y
    return xyz


def _extrude(shape, depth, bevel):
    # Orient all exterior and hole edges with ink on their left.
    rings = sh.get_rings(sh.get_parts(sh.orient_polygons(shape)))
    edges = np.concatenate([np.stack((p[:-1], p[1:]), 1) for p in map(sh.get_coordinates, rings)])
    front, back = -depth/2, depth/2
    parts = [_cap(shape, back, back=True)]
    # Inset the front in three steps. Narrow strokes may end before the
    # requested radius, so limit the bevel to leave a readable front face.
    while bevel > 1e-6 and sh.buffer(shape, -bevel, quad_segs=3).area < .3*shape.area:
        bevel *= .5
    if bevel <= 1e-6:
        bevel = 0
    if bevel < depth:
        sides = np.empty((len(edges), 4, 3))
        sides[:, :, [0, 2]] = edges[:, [0, 0, 1, 1]]
        sides[:, :, 1] = [front+bevel, back, back, front+bevel]
        parts.append(sides[:, [0,1,2,0,2,3]].reshape(-1, 3, 3))
    if bevel:
        outer, y = shape, front+bevel
        for angle in np.linspace(0, np.pi/2, 4)[1:]:
            inner = sh.buffer(shape, -bevel*(1-np.cos(angle)), quad_segs=3)
            next_y = front + bevel*(1-np.sin(angle))
            strip = _cap(outer.difference(inner), y)
            coords = strip[:, :, [0, 2]].reshape(-1, 2)
            on_inner = sh.intersects_xy(inner, coords[:, 0], coords[:, 1])
            strip[:, :, 1][on_inner.reshape(-1, 3)] = next_y
            parts.append(strip)
            outer, y = inner, next_y
        shape = outer
    parts.append(_cap(shape, front))
    xyz = np.concatenate(parts).astype("f4")
    normals = np.cross(xyz[:, 1]-xyz[:, 0], xyz[:, 2]-xyz[:, 0])
    lengths = np.linalg.norm(normals, axis=1)
    keep = lengths > 0
    return settle(Mesh(xyz[keep].reshape(-1, 3), np.repeat(normals[keep]/lengths[keep,None], 3, 0)))


def _batches(shapes):
    """Fuse overlapping strokes, then tessellate disconnected parts in bounded batches."""
    parts = sh.get_parts(sh.disjoint_subset_union_all(shapes))
    batch, count = [], 0
    for polygon in parts:
        batch.append(polygon)
        count += sh.get_num_coordinates(polygon)
        if count >= 4000:
            yield sh.MultiPolygon(batch)
            batch, count = [], 0
    if batch:
        yield sh.MultiPolygon(batch)


@lru_cache(maxsize=128)
def _letter(shape, depth, bevel):
    """One reusable mesh for every occurrence of a separately animated cluster."""
    x, z = np.asarray(shape.bounds).reshape(2, 2).mean(0)
    return _extrude(translate(shape, -x, -z), depth, bevel), x, z


@lru_cache(maxsize=8)
def build(text, font, depth, bevel, align, spacing, line, separate):
    if not isinstance(text, str) or len(text) > 5000:
        raise ValueError("Text is up to 5,000 letters between quotes")
    if align not in ("left", "center", "right"):
        raise ValueError("Align text left, center or right")
    for name, v, lo, hi in (("depth",depth,.001,20), ("bevel",bevel,0,depth),
                            ("spacing",spacing,-1,20), ("line",line,.1,20)):
        if not lo <= v <= hi:
            raise ValueError(f"Choose a {name} from {lo} to {hi}")
    layout = _layout(text, font, align, spacing, line)
    if not separate:
        # A single object must still fuse touching letters before extrusion.
        batches = _batches([translate(shape, x, z) for shape, x, z in layout])
        layout = ((shape, 0, 0) for shape in batches)
    result, total = [], 0
    for shape, x, z in layout:
        if separate:
            mesh, dx, dz = _letter(shape, depth, bevel)
            result.append((mesh, np.array([x + dx, 0., z + dz])))
        else:
            mesh = _extrude(shape, depth, bevel)
            result.append(mesh)
        total += len(mesh.positions)//3
        if total > 750000:
            raise ValueError("Reduce the lettering to 750,000 triangles or fewer. Try bevel=0")
    if separate:
        return result
    if not result:
        return settle(Mesh(np.eye(3, dtype='f4')*1e-6, np.tile([0,-1,0], (3,1))))
    if len(result) == 1:
        return result[0]
    return settle(Mesh(np.concatenate([m.positions for m in result]),
                       np.concatenate([m.normals for m in result])))
