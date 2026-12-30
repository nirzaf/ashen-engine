"""Headless OpenGL port of the Ashen Core Metal renderer (mac/ashen_core/renderer.py).

Copyright 2026 Nick, Apache-2.0. See Ashen Core/NOTICE and LICENSE.txt.
Draws the same passes as the Mac: six sun shadow maps with caster slopes, an
optional half-size mirror view, the multisampled camera view, light in dusty air
and a final per-pixel pass that runs the shot's POST hook.

The Mac traces rays for what OpenGL has to draw first. Lamps and the area light
look at the scene from one of their own points and keep a shadow map of it, from
another point in each part of an exposure. Metal, glass and mirrors are drawn a
second time and look for what they show in the picture without them.

Film settings (subframes, shutter, lens, bloom, detail, exposure) work in linear
light like the Metal renderer. lighting="reflections" and "gi" use screen-space
passes in place of rays: ambient occlusion, reflections of what is on screen and,
for "gi", one or two diffuse bounces. Glass goes over the result just as in film.
lighting="ray" sends the same secondary rays through a BVH of the triangles instead,
so they find what is off screen. Movies keep linear HDR or 16-bit display RGB.
"""
from collections import deque
from contextlib import ExitStack
from copy import copy
from functools import cache, lru_cache, partial
from hashlib import sha256
import importlib.util
import math
from math import gcd
from pathlib import Path
import re
from threading import RLock
from time import monotonic
from types import SimpleNamespace

import moderngl as gl
from weakref import WeakKeyDictionary
import numpy as np
from PIL import Image

from gl import create_standalone_context, describe
from . import bvh
from studio.lifelooks import looks
from studio.flatten import BATCH, LIMIT, finishes, flatten, once_for, visible_ranges
from studio.matter import mirrors
from studio.threads import together
from .scene import Camera, Material, Scene, unit, vector, view_matrix

# How the sun's maps follow the camera is worked out in one place, for the Mac and here.
_spec = importlib.util.spec_from_file_location("ashen_core.metal_renderer", Path(__file__).resolve().parents[3] / "mac/ashen_core/renderer.py")
_metal = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_metal)
_Sun, _SHADOW_WORK, mirror = _metal._Sun, _metal._SHADOW_WORK, _metal._mirror
shutter_moment = _metal.shutter_moment

SOURCE = Path(__file__).resolve().parents[2] / "core.glsl"
PROGRAMS = {"caster": ("caster.vert", "caster.frag"), "sky": ("screen.vert", "sky.frag"),
            "surface": ("surface.vert", "surface.frag"), "post": ("screen.vert", "post.frag")}
EXTRA = {"air": ("screen.vert", "air.frag"), "thick": ("surface.vert", "thick.frag"), "tint": ("caster.vert", "tint.frag"),
         "smoke": ("surface.vert", "smoke.frag")}  # built when a scene has some
FILM = {"integrate": ("screen.vert", "integrate.frag"), "highlights": ("screen.vert", "highlights.frag")}
SCREEN = {"light": ("screen.vert", "light.frag"), "ao": ("screen.vert", "ao.frag"), "ssr": ("screen.vert", "ssr.frag"),
          "gi": ("screen.vert", "gi.frag"), "compose": ("screen.vert", "compose.frag")}
LOOKING = "thickness", "trace", "ground", "looking"  # what a surface needs to look at the picture without it
SHARED = {"ssr.frag": ("trace",), "gi.frag": ("trace",), "compose.frag": ("trace", "ground"), "air.frag": ("shadows",), "surface.frag": ("shadows", "living", *LOOKING)}
LAMPS, ROW, ROWS = 64, 8, 6  # lamps in a scene, and the lamp maps in one picture
# Where CoreView keeps what follows the Metal rows it starts with. From `origin` on it is relative to the camera.
AT = SimpleNamespace(room=22, level=23, lamps=29, shade=29 + 4 * LAMPS)
AT.shades = AT.shade + LAMPS + 1
AT.origin = AT.shades + 1
AT.camera, AT.inverse, AT.eye, AT.area, AT.ends = (AT.origin + k for k in (1, 5, 9, 10, 11))
AT.near_shade = AT.ends + 2 * LAMPS
AT.sun = AT.near_shade + LAMPS + 1
VIEW_VECTORS = AT.sun + 15
VERTEX = "3f 3f 3f 3f 1f 1f 1f 1f"
ATTRIBUTES = ("point", "normal", "albedo", "finish", "reflection", "emission", "tag", "optics")
LOCAL = " 3f", ("local",)  # for city surfaces and hooks that read in.local
DATA = " 4f", ("data",)  # the numbers of each copy
UNITS = dict(shadowMap=0, slopeMap=1, mirrorMap=2, lampMap=16, paintMap=17, litMap=18, depthMap=19, thickMap=20,
             dataMaps=21, glowMap=23, tintMap=27, pieces=22, curves=24)
GL_CLAMP_TO_EDGE, GL_MIRRORED_REPEAT = 33071, 33648
# A GPU may offer a shader only 16 pictures, so finish, normal and occlusion go up as the layers of one.
PAINT_MAPS = ("paintMap", "dataMaps", "glowMap")
# Rows of paint a draw may pick from, as many as the smallest uniform block holds, and where that block is bound.
PALETTE_ROWS, PALETTE_AT = 340, 3


GLASS_UNITS = dict(nearTiles=25, wideTiles=26)
TREE_UNIT, CONTACT_UNIT, FILTER_UNIT = 28, 30, 31
TRACED = "surface.frag", "ssr.frag", "gi.frag"  # what sends rays through the triangles for lighting="ray"


EYE_UNITS = dict(eyeMap=30, eyeFill=31)          # what stands before a face, for its eyes to mirror
EYE_VIEW, EYE_SIDE = 130, 384                       # degrees across it, and dots
FOUR = ((-.375, -.125), (.125, -.375), (-.125, .375), (.375, .125))   # where four subframes look within a dot
def sections(source, kind=()):
    """Split core.glsl into named sections. Returns {name: text}."""
    if isinstance(source, bytes):
        source = source.decode()
    parts, name, lines = {}, None, []
    for line in source.splitlines():
        match = re.match(r"^//// (\S+)\s*$", line)
        if match:
            if name:
                parts[name] = "\n".join(lines) + "\n"
            name, lines = match.group(1), []
        elif name:
            lines.append(line)
    if name:
        parts[name] = "\n".join(lines) + "\n"
    missing = {"prelude", "fragment", "shadows", *LOOKING} | {s for pair in (*PROGRAMS.values(), *EXTRA.values()) for s in pair}
    if "screen" in kind:
        missing |= {s for pair in SCREEN.values() for s in pair}
    if "film" in kind:
        missing |= {s for pair in FILM.values() for s in pair}
    missing -= set(parts)
    if missing:
        raise ValueError(f"Core shader source is missing sections: {sorted(missing)}")
    if "// CORE_DAYLIGHT" in parts["fragment"]:
        from studio.direct import metal_to_glsl
        core = (SOURCE.parent.parent / "mac/metal/Core.metal").read_text()
        for section, name in (("fragment","DAYLIGHT"),("fragment","SEEN"),("fragment","ORAL"),("sky.frag","SKY")):
            sky = core.split("// BEGIN "+name)[1].split("// END "+name)[0]
            sky = sky.replace(", constant CoreView &view","").replace("skyRow(view,","skyRow(").replace(",view)",")").replace(",view,",",")
            sky = sky.replace("view.room.w","view.daylight.x").replace("bool mirrored = false","bool mirrored")
            parts[section] = parts[section].replace("// CORE_"+name,metal_to_glsl(sky))
    return parts


def stage_source(parts, stage, defines=None):
    text = parts["prelude"]
    if defines:
        # Defines must follow the version line, which opens the prelude.
        head, _, rest = text.partition("#version 410 core\n")
        text = head + "#version 410 core\n" + "".join(f"#define {k} {int(v)}\n" for k, v in defines.items()) + rest
    if stage.endswith(".frag"):
        text += parts["fragment"]
    if defines and defines.get("ASHEN_RAY") and stage in TRACED:
        text += parts["rays"]
    for name in SHARED.get(stage, ()):
        if name == "living":
            if not (defines and defines.get("ASHEN_LIFE")):
                continue
            if name not in parts:
                raise ValueError("The core.glsl of this shot is older than sculptures on Linux and has no section living. Bring its changes into today's linux/core.glsl")
        if not (name in LOOKING and stage == "surface.frag" and defines and defines["ASHEN_SCREEN"]):
            text += parts[name]
    text += parts[stage]
    grow = defines and defines.get("ASHEN_GROW")
    if grow or stage=="surface.frag" and defines and (defines.get("ASHEN_MATTER") or defines.get("ASHEN_CITY")):
        from studio.direct import metal_to_glsl
        core = (SOURCE.parent.parent / "mac/metal/Core.metal").read_text()
        def field(name):
            return metal_to_glsl(core.split("// BEGIN "+name)[1].split("// END "+name)[0])
        if stage=="surface.frag":
            text = text.replace("// ASHEN_FIELDS", field("MATTER"))
            if defines.get("ASHEN_CITY"): text = text.replace("// ASHEN_TOWN", field("TOWN"))
            if grow: text = text.replace("// ASHEN_FOLIAGE", field("FOLIAGE"))
        if grow: text = text.replace("// ASHEN_LEAVES", field("LEAVES"))
    nat = defines and defines.get("ASHEN_NATURE")
    if nat:
        from studio.direct import metal_to_glsl
        nat_src = (SOURCE.parent.parent / "mac/metal/Nature.metal").read_text()
        def nat_block(name):
            blk = nat_src.split("// BEGIN "+name)[1].split("// END "+name)[0]
            blk = re.sub(r"\bthread\s+(\w+)\s*&", r"inout \1 ", blk)
            blk = re.sub(r",\s*constant CoreView &view", "", blk)
            blk = re.sub(r"constant CoreView &view\s*,\s*", "", blk)
            blk = blk.replace("constant CoreView &view", "")
            blk = blk.replace("skyRow(view,", "skyRow(").replace("(view, ", "(").replace(", view)", ")").replace(", view,", ",").replace("(view)", "()")
            return metal_to_glsl(blk)
        for tag in ("NATURE_COMMON", "NATURE_SKY", "NATURE_VOLS", "NATURE_WEATHER", "NATURE_SURF"):
            if "// CORE_"+tag in text:
                text = text.replace("// CORE_"+tag, nat_block(tag))
    return text.replace("// ASHEN_DATA ", "") if grow or nat or defines and (defines.get("ASHEN_CITY") or defines.get("ASHEN_MATTER")) else text


def _tube_stride(subframes):
    """Visit every tube stratum once, in a different order from the ray samples."""
    looks = 1 if subframes > 8 else 4 if subframes > 2 else 16
    samples = subframes * looks
    # Preserve the established sequence unless it repeats tube positions.
    if samples % 7:
        return 7
    # Pick a step near the golden angle that is coprime to the sample count.
    return min((k for k in range(1, samples) if gcd(k, samples) == 1),
               key=lambda k: abs(k - .381966*samples))


def _lamp_sample(at, looks):
    """Position along a tube and offset inside a spherical emitter."""
    u, v, w = ((at+1)*np.array([.7548777, .5698403, .6180340])+.5) % 1 if looks > 1 else (.5, 0, 0)
    z = 2*w-1
    ball = np.array([np.sqrt(1-z*z)*np.cos(6.2831853*v), np.sqrt(1-z*z)*np.sin(6.2831853*v), z])*(u*looks % 1)**(1/3)*.9*(looks > 1)
    return u, ball


def _shining(mesh, known=WeakKeyDictionary()):
    """Where a mesh shines from: the middle and the three whole sides of a box round each piece, and how much of that box is
    surface. What bends, branches or stands apart is halved until every piece fills its box. Core.mm says the same on Metal."""
    mesh = getattr(mesh,"rest",mesh)                     # what bones bend shines as it stands at rest
    p,corners = shape = [np.asarray(() if a is None else a) for a in (mesh.positions,getattr(mesh,"corners",None))]
    # A shot may write other points into a mesh it keeps, or give it other arrays. What nobody can write to is the same while it is there.
    if mesh in known and all(a is b or np.array_equal(a,b) for a,b in zip(shape,known[mesh][0])): return known[mesh][1]
    p = p.astype(float).reshape(-1,3)
    q = p[corners.reshape(-1,3)] if len(corners) else p[:len(p)//3*3].reshape(-1,3,3)
    size = .5*np.linalg.norm(np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0]),axis=1)
    def fit(some):
        def boxed(way):
            at = q[some].reshape(-1,3)@way.T
            lo,hi = at.min(0),at.max(0)
            d = hi-lo
            return 2*(d[0]*d[1]+d[1]*d[2]+d[2]*d[0]),(lo+hi)/2@way,way*d[:,None]
        area = size[some].sum()
        middle = (q[some].mean(1)*size[some,None]).sum(0)/area if area else np.zeros(3)
        box = boxed(np.eye(3))
        if area<.24*box[0] and len(some)>1:
            off = q[some]-middle
            box = min(box,boxed(np.linalg.eigh(np.einsum("f,fki,fkj->ij",size[some],off,off))[1].T),key=lambda b: b[0])
        return some,middle,box,area/box[0] if box[0] else 0,box[0]-area if area<.24*box[0] and len(some)>1 else 0
    pieces = [fit(np.arange(len(q)))]
    while len(pieces)<64:
        i = max(range(len(pieces)),key=lambda k: pieces[k][4])
        some,middle,box,share,empty = pieces[i]
        if not empty: break
        left = (q[some].mean(1)-middle)@max(box[2],key=np.linalg.norm)<0
        if left.all() or not left.any(): pieces[i] = some,middle,box,share,0
        else: pieces[i:i+1] = fit(some[left]),fit(some[~left])
    pieces = [(box[1],box[2],share) for _,_,box,share,_ in pieces]
    known[mesh] = [a.copy() if a.flags.writeable else a for a in shape],pieces
    return pieces


def _town_lamps(scene):
    """The lamps a town throws light with and the dozen that matter to each cell of its plan, as rows of the sky's texture."""
    lamps = np.reshape(getattr(scene,"glows",()),(-1,4,4))
    if not len(lamps): return ()
    more = []
    for o in scene.objects:
        glow = getattr(getattr(o,"material",None),"emission",0)
        if not glow or not getattr(o,"traced",True) or hasattr(o,"records"): continue
        for mid,sides,share in _shining(o.mesh):
            sides,mid = sides@o.transform.T,o.position+o.transform@mid
            x,y,z = span = np.linalg.norm(sides,axis=1)
            area = .14*(x*y+y*z+z*x)*min(1,2*share)
            _,wide,long = np.sort(span)
            # What is far longer than it is wide shines along all of its length, anything else from its middle.
            tube = long>3*wide
            end = sides[span.argmax()]*.5*(1-wide/long) if tube else np.zeros(3)
            more.append(((*(mid-end),min(area**.5,.65*wide) if tube else area**.5),(*(mid+end),0),(*(np.array(o.material.linear_rgb())*glow*area),0),(0,0,0,-1)))
    lamps = np.concatenate((lamps,np.reshape(more,(-1,4,4))))
    lamps = lamps[lamps[:,2,:3].any(1)]
    if not len(lamps): return ()
    a,c = lamps[:,0,:2],lamps[:,1,:2]
    low = np.minimum(a,c).min(0)-18
    size = max(6,(np.maximum(a,c).max(0)+18-low).max()/96)
    side = int(np.ceil((np.maximum(a,c).max(0)+18-low).max()/size))
    # Enumerate only cell centres inside each segment's expanded box.
    reach = 18+size*.71
    first = np.ceil((np.minimum(a,c)-reach-low)/size-.5).astype(int).clip(0,side)
    stop = (np.floor((np.maximum(a,c)+reach-low)/size-.5).astype(int)+1).clip(0,side)
    width, height = (stop-first).T
    ends = np.cumsum(width*height)
    begins = ends-width*height
    way = c-a
    length2 = np.maximum(1e-9,(way*way).sum(1))
    power = lamps[:,2,:3].sum(1)
    book = np.full((side*side,12),-1)
    scores = np.zeros_like(book,dtype=float)
    for start in range(0,ends[-1],BATCH):
        pair = np.arange(start,min(start+BATCH,ends[-1]))
        lamp = np.searchsorted(ends,pair,side="right")
        y,x = np.divmod(pair-begins[lamp],width[lamp])
        x += first[lamp,0]
        y += first[lamp,1]
        cell = y*side+x
        delta = low+size*(np.column_stack((x,y))+.5)-a[lamp]
        along = np.clip((delta*way[lamp]).sum(1)/length2[lamp],0,1)
        far = np.maximum(0,np.sqrt(np.square(delta-along[:,None]*way[lamp]).sum(1))-size*.71)
        worth = power[lamp]/(1+far*far)
        # Earlier lamps win ties. Merge only cells where a new lamp can enter the dozen.
        take = (far<18) & (worth>scores[cell,-1])
        if not take.any(): continue
        touched = np.unique(cell[take])
        old,slot = np.nonzero(book[touched]>=0)
        old = touched[old]
        cell = np.r_[old,cell[take]]
        lamp = np.r_[book[old,slot],lamp[take]]
        worth = np.r_[scores[old,slot],worth[take]]
        order = np.lexsort((-worth,cell))
        row = cell[order]
        rank = np.arange(len(row))-np.searchsorted(row,row)
        keep = rank<12
        book[row[keep],rank[keep]] = lamp[order[keep]]
        scores[row[keep],rank[keep]] = worth[order[keep]]
    return np.vstack(((*low,1/size,side),book.reshape(-1,4),lamps.reshape(-1,4))).astype("f4")


def _steady_lamps(sets, maps, room, power):
    """Use spare maps to keep the brightest lamps lit throughout the exposure."""
    order = [k for group in sets for k in group]
    turns = len(sets)
    spare = room*turns - sum(maps[order])
    bulbs = sum(maps[order] == 6)
    steady = []
    # Equal lights benefit equally from taking turns. Only spend extra
    # shadow draws on lights brighter than the mean of the shadowed set.
    mean = power[order].mean(dtype=float)
    for k in order:
        if power[k] <= mean:
            break
        # Each extra copy must fit without splitting a bulb's six faces.
        spare -= maps[k]*(turns-1)
        room -= maps[k]
        bulbs -= int(maps[k] == 6)
        if spare < 0 or bulbs > turns*(room//6):
            break
        steady.append(k)
    if steady:
        # Deal out whole bulbs first, then fill the gaps with spotlights.
        sets = [[] for _ in sets]
        load = [0]*turns
        for k in sorted(order[len(steady):], key=maps.__getitem__, reverse=True):
            j = load.index(min(load))
            sets[j].append(k)
            load[j] += maps[k]
    return steady, sets


def _explain(error, text, stage):
    """Point at the failing lines of a stage, so a shot author can fix their hook."""
    message = str(error).strip()
    lines = text.splitlines()
    numbers = sorted({int(n) for n in re.findall(r"\b\d+:(\d+)\(", message)})[:3]
    context = []
    for n in numbers:
        for k in range(max(1, n - 1), min(len(lines), n + 1) + 1):
            context.append(f"{stage}:{k}: {lines[k-1]}")
    return message + ("\n" + "\n".join(context) if context else "")


def _exact_translations(offset, shifts):
    # If both operands are on the coarsest float32 grid in range, all
    # translated corners are exact. Check each copy and corner just once.
    bound = float(np.abs(offset).max()) + float(np.abs(shifts).max())
    if not 1 <= bound < 2.0**127:
        return False
    step = np.spacing(np.float32(bound))
    return ((offset == np.rint(offset / step) * step).all() and
            (shifts == np.rint(shifts / step) * step).all())


def _position_errors(items, each, vertices, orders=None):
    """Recover the bits lost when distant placements were packed to float32.

    Keep the ordinary world positions for shadows. The extra attribute is
    independent of the eye, so a frozen scene still needs only one upload.
    orders says which points the rows of each item are, if not its corners.
    """
    errors = None
    start = 0
    for k, ((item, count), size) in enumerate(zip(items, each)):
        end = start + count*size
        if not count or not size:
            continue
        # At 128 m the spacing of float32 coordinates exceeds 15 microns.
        if hasattr(item, "records"):
            rows = item.records[:, :12].reshape(count, 3, 4)
            shifts = rows[:, :, 3]
            distant = shifts.max() >= 128 or shifts.min() <= -128
            matrices = rows[:, :, :3]
        else:
            distant = any(abs(x) >= 128 for x in item.position)
            if distant:
                shifts = np.asarray(item.position)[None, :]
                matrices = np.asarray(item.transform)[None, :, :]
        if distant:
            mesh = item.mesh
            order = orders[k] if orders else getattr(mesh, "corners", None)
            packed = vertices[start:end, :3].reshape(count, size, 3)
            # Work in batches for swarms and large indexed meshes alike.
            step = max(1, BATCH // size)
            for first in range(0, count, step):
                copies = slice(first, first+step)
                transforms, places = matrices[copies], shifts[copies]
                if len(transforms) > 1 and (transforms == transforms[:1]).all():
                    transforms = transforms[:1]
                for corner in range(0, size, BATCH):
                    span = slice(corner, corner+BATCH)
                    points = mesh.positions[span if order is None else order[span]]
                    offset = points @ transforms.transpose(0, 2, 1)
                    if len(transforms) == 1 and len(places) >= 16 and _exact_translations(offset, places):
                        continue
                    delta = np.add(offset, places[:, None, :], dtype=float)
                    delta -= packed[copies, span]
                    if errors is None:
                        if not delta.any():
                            continue
                        errors = np.zeros((len(vertices), 3), "f4")
                    target = errors[start:end].reshape(count, size, 3)
                    target[copies, span] = delta
        start = end
    return errors


def _panels(panels):
    """Three rows a panel: way and half its width, up and half its height, light. Angles in radians."""
    rows = []
    for panel in panels:
        way = vector(panel["toward"], "toward")
        if not np.any(way):
            raise ValueError("Point a panel some way other than (0, 0, 0)")
        way = way / np.linalg.norm(way)
        side = np.cross(way, (0, 0, 1) if abs(way[2]) < .999 else (0, 1, 0))
        up = np.cross(side / np.linalg.norm(side), way)
        turn = np.radians(panel.get("turn", 0))
        up = np.cos(turn) * up + np.sin(turn) * np.cross(way, up)
        wide, high = np.radians(panel["size"]) / 2
        color = panel.get("color", (1, 1, 1))
        rows += (*way, wide), (*up, high), (*(np.asarray(color) * panel.get("power", 1)), 0)
    if len(rows) > 48 or not np.isfinite(rows).all():
        raise ValueError("Use up to 16 panels with finite settings")
    return np.array(rows, "f4").reshape(-1, 4)


def _set(program, name, value):
    # The GLSL compiler drops uniforms that a shot's hooks leave unused.
    member = program.get(name, None)
    if member is not None:
        member.value = value


def _short_bounds(points, starts, low, high):
    """Reduce matching corners across copies of triangles and quads."""
    # Keep whole parts together even after an unrelated mesh.
    batch = 1536  # 9216 corners for quads
    for first in range(0, len(starts), batch):
        last = min(first + batch, len(starts))
        start = starts[first]
        stop = starts[last] if last < len(starts) else len(points)
        rows = points[start:stop]
        offsets = starts[first:last] - start
        step, tail = divmod(len(rows), len(offsets))
        uniform = step in (3, 6) and not tail and np.all(np.diff(offsets) == step)
        for op, out in ((np.minimum, low), (np.maximum, high)):
            result = out[first:last]
            if not uniform:
                op.reduceat(rows, offsets, out=result)
                continue
            for axis in range(3):
                column = result[:, axis]
                op(rows[::step, axis], rows[1::step, axis], out=column)
                for corner in range(2, step):
                    op(column, rows[corner::step, axis], out=column)
    return low, high


PIECE = 1 << 18  # vertices that one thread measures at a time


def _bounds(vertices, starts):
    """Exact per-part bounds from the packed positions used by the GPU."""
    points = vertices[:, :3]
    if len(points) <= 2*PIECE:
        return _measured(points, starts)
    # Cut long parts into pieces, give each thread some of them and put the parts together again. Taking the lesser of
    # two lessers gives what one pass over both gives, so the number of threads changes nothing.
    cuts = np.union1d(starts, np.arange(0, len(points), PIECE))
    groups = np.unique(np.r_[0, np.searchsorted(cuts, np.arange(PIECE, len(points), PIECE)), len(cuts)])
    edges = np.r_[cuts, len(points)]

    def some(k):
        a, b = groups[k], groups[k+1]
        return _measured(points[edges[a]:edges[b]], cuts[a:b]-edges[a])

    low, high = (np.concatenate(side) for side in zip(*together(some, range(len(groups)-1))))
    whole = cuts.searchsorted(starts)
    return np.minimum.reduceat(low, whole), np.maximum.reduceat(high, whole)


def _measured(points, starts):
    # Keep the six strided reductions on the same small block of vertex rows.
    block = 9216  # 256 boxes, about 576 KiB at the standard vertex stride
    if len(points) <= block:
        return np.minimum.reduceat(points, starts), np.maximum.reduceat(points, starts)
    low = np.empty((len(starts), 3), points.dtype)
    high = np.empty_like(low)
    # Allow a few larger meshes alongside a swarm of two-triangle parts.
    if len(points) <= 9*len(starts):
        return _short_bounds(points, starts, low, high)
    for start in range(0, len(points), block):
        stop = start + block
        first = starts.searchsorted(start, side="right") - 1
        last = starts.searchsorted(stop)
        # A mesh can span any number of blocks. Merge its leading fragment
        # into the preceding result, leaving all other parts independent.
        split = starts[first] < start
        offsets = starts[first:last] - start
        offsets[0] = 0
        for op, out in ((np.minimum, low), (np.maximum, high)):
            if split:
                previous = out[first].copy()
            op.reduceat(points[start:stop], offsets, out=out[first:last])
            if split:
                op(previous, out[first], out=out[first])
    return low, high


def alive(mesh):
    """Which code lights a surface: 1 for skin, 2 for an eye, 3 for hair and 4 for cloth, or 0 for all others."""
    kind = getattr(mesh, "alive", 0)
    return int(kind) - 8 if 9 <= kind <= 12 else 0


def _runs(chosen, starts, sizes, most=0, eligible=None):
    """Vertex ranges of chosen parts. Only bridge gaps containing eligible parts."""
    at = np.flatnonzero(np.diff(np.r_[False, chosen, False].astype(np.int8)))
    if not len(at):
        return []
    begin, end = at[::2], at[1::2] - 1
    first, last = starts[begin], starts[end] + sizes[end]
    if most and len(first) > most:
        # Off-camera casters may be cheaper to draw than to skip. An object
        # excluded from this light must stay out even if that costs more draws.
        gaps = first[1:] - last[:-1]
        required = np.zeros(len(gaps), bool)
        if eligible is not None and not eligible.all():
            # Interior transitions alternate gap starts and run starts.
            # Reduce each gap without a full integer prefix sum per light.
            required = ~np.logical_and.reduceat(eligible, at[1:-1])[::2]
        room = most - 1 - required.sum()
        if room > 0:
            gaps[required] = -1
            required[np.argpartition(gaps, -room)[-room:]] = True
        keep = np.flatnonzero(required)
        first, last = np.r_[first[0], first[1:][keep]], np.r_[last[:-1][keep], last[-1]]
    return list(zip(first.tolist(), (last - first).tolist()))


# The positive cube faces always use the same (way, right, up) as _axes.
_X, _Y, _Z = np.eye(3)
_BULB_AXES = ((_X, _Y, _Z), (_Y, -_X, _Z), (_Z, _X, _Y))


def _lamp_faces(to, aim):
    """Project caster centers onto one spotlight or the six faces of a bulb."""
    if aim is not None:
        way = aim[:3].astype(float)
        right, up = _axes(way)
        wide = 1.04*np.sqrt(1-aim[3]**2)/aim[3]
        yield way, right, up, wide, to @ way, np.maximum(abs(to @ right), abs(to @ up))
        return
    # The cube faces use signed coordinate axes. Opposite faces share
    # the same transverse extent and have opposite depths.
    for axis, (way, right, up) in enumerate(_BULB_AXES):
        across = np.maximum(abs(to[:, (axis+1)%3]), abs(to[:, (axis+2)%3]))
        depth = to[:, axis]
        yield way, right, up, 1.06, depth, across
        yield -way, -right, up, 1.06, -depth, across


def _axes(way):
    """The same right and up that lampSeen() finds for a way to look."""
    # Expand the two cross products for a single vector. The first
    # uses the Z axis except for near-vertical cones, where it uses Y.
    x, y, z = way
    right = np.array((-y, x, 0.)) if abs(z) < .98 else np.array((z, 0., -x))
    right /= np.linalg.norm(right)
    a, b, c = right
    return right, np.array((y*c-z*b, z*a-x*c, x*b-y*a))


@lru_cache(maxsize=2)
def _texture_parameter(sampler):
    # ModernGL exposes repeat and clamp only. Set MIRRORED_REPEAT on the
    # texture or sampler so anisotropic filtering spans tile edges correctly.
    import ctypes
    try:
        library = ctypes.CDLL("libOpenGL.so.0")
    except OSError:
        library = ctypes.CDLL("libGL.so.1")
    parameter = library.glSamplerParameteri if sampler else library.glTexParameteri
    parameter.restype = None
    parameter.argtypes = (ctypes.c_uint, ctypes.c_uint, ctypes.c_int)
    return parameter


def _mirror(texture, wraps):
    sampler = isinstance(texture, gl.Sampler)
    parameter = _texture_parameter(sampler)
    if sampler:
        target = texture._glo  # ModernGL exposes the sampler name only here.
    else:
        texture.use()
        target = 0x0DE1  # GL_TEXTURE_2D
    for axis, mode in zip((0x2802, 0x2803), wraps):  # GL_TEXTURE_WRAP_S, GL_TEXTURE_WRAP_T
        if mode == GL_MIRRORED_REPEAT:
            parameter(target, axis, GL_MIRRORED_REPEAT)


def _palette(paints, limit):
    """Give opaque paints with the same read-only maps a shared draw key."""
    groups, seen = {}, set()
    for k, paint in enumerate(paints):
        if paint is None or paint.veil or id(paint) in seen:
            continue
        seen.add(id(paint))
        if any(a is not None and a.flags.writeable for a in paint.pictures):
            continue
        groups.setdefault((tuple(map(id, paint.pictures)), paint.samplers, paint.unlit, paint.uv_rows), []).append(k)
    rows = {}
    for group in groups.values():
        if len(group) > 1 and len(rows)+len(group) <= limit:
            for k in group:
                rows[id(paints[k])] = (len(rows), group[0])
    return rows


def _ends(paint):
    """What finish, normal and occlusion all do past their edges, or None where one does something else."""
    ways = {tuple(paint.samplers[i][:2]) for i in (1, 2, 4) if i < len(paint.pictures) and paint.pictures[i] is not None}
    return ways.pop() if len(ways) == 1 else None


def _layers(maps):
    """Data maps as the layers of one texture, all of the largest size. A map that is missing is white."""
    size = max((a.shape[1::-1] for a in maps if a is not None), key=lambda s: s[0]*s[1], default=(1, 1))
    layers = [np.full((size[1], size[0], 4), 255, "u1") if a is None else
              a if a.shape[1::-1] == size else np.asarray(Image.fromarray(a, "RGBA").resize(size, Image.BILINEAR)) for a in maps]
    return (*size, len(layers)), 4, np.ascontiguousarray(np.stack(layers))


def _paint_runs(keys, chosen, starts, sizes):
    """Selected ranges in scene order. A hidden part always breaks a range."""
    if not len(keys):
        return ()
    draw = np.where(chosen, keys, -1)
    edges = np.flatnonzero(draw[1:] != draw[:-1]) + 1
    first, last = np.r_[0, edges], np.r_[edges, len(draw)] - 1
    keep = draw[first] >= 0
    first, last = first[keep], last[keep]
    counts = starts[last] + sizes[last] - starts[first]
    return zip(draw[first].tolist(), starts[first].tolist(), counts.tolist())


SCALES = {"native": 1., "quality": .75, "performance": .5}


def render_size(width, height, scale):
    if scale not in SCALES:
        raise ValueError("Choose native, quality or performance scaling")
    return tuple(max(1, round(n * SCALES[scale])) for n in (width, height))


def capabilities():
    """Query the same OpenGL context used for rendering without allocating targets."""
    context = create_standalone_context(require=410)
    try:
        return dict(device=context.info["GL_RENDERER"], backend="OpenGL", ray_tracing=True,
                    samples=[n for n in (1, 2, 4) if n == 1 or n <= context.max_samples])
    finally:
        context.release()


def _flip_rows(pixels):
    """Reverse a contiguous RGB frame in place with at most 256 KiB or one row of scratch."""
    half = len(pixels) // 2
    rows = max(1, (256 * 1024) // pixels.strides[0])
    scratch = np.empty_like(pixels[:min(rows, half)])
    reverse = pixels[::-1]
    for start in range(0, half, rows):
        stop = min(start + rows, half)
        top, bottom = pixels[start:stop], reverse[start:stop]
        saved = scratch[:len(top)]
        saved[:] = top
        top[:] = bottom
        bottom[:] = saved


def _framebuffer_samples(ctx, target):
    """Read the driver's sample count. ModernGL reports the allocation request."""
    import ctypes
    # Use the active glcontext loader for both EGL and X11, including
    # headless installations without a separate libGL.
    address = ctx.mglo._context.load_opengl_function("glGetIntegerv")
    if not address:
        raise RuntimeError("OpenGL cannot query the framebuffer sample count")
    get = ctypes.CFUNCTYPE(None, ctypes.c_uint, ctypes.POINTER(ctypes.c_int))(address)
    count = ctypes.c_int()
    target.use()
    get(0x80A9, ctypes.byref(count))  # GL_SAMPLES
    return max(1, count.value)


def _baked(surface):
    """Whether a material made the surface. Only column 5 is read, which nothing repaints."""
    return bool(np.any(surface[:,5] < -32))


def _streaked(surface):
    """Whether hair has streaks of its own."""
    return bool((surface[:,5] < -11.42).any())


def focus_distance(override, scene, camera, eye):
    """Re-evaluate at every shutter time, even for a reused static mesh."""
    value = override if override is not None else getattr(scene, "focus_m", None)
    if value is None:
        value = np.linalg.norm(np.asarray(camera.target) - eye)
    if not np.isfinite(value) or value <= 0:
        raise ValueError("Focus distance must be finite and positive")
    return float(value)


class Renderer:
    """Offscreen OpenGL renderer. A render returns a top-down NumPy array: uint8 or uint16 display RGB, or linear float16 for HDR."""
    optional_looks = True

    _spans = deque(maxlen=4096)

    @staticmethod
    def worked():
        """Hardware draw intervals since the crew last asked, across all contexts here."""
        spans = Renderer._spans
        return [spans.popleft() for _ in range(len(spans))]

    supports_models, most = True, LIMIT

    def __init__(self, width=1280, height=720, shadow_size=1536, samples=None, *, source=None,
                 lighting="raster", gi_samples=8, scale="native", hdr=False, exposure=0,
                 subframes=1, aperture=None, focus=None, bloom=None, detail=0, bit_depth=8,
                 tone_map="classic", ray_depth=2, bounces=1, memory_mb=None, denoise=0, lifelike=False, auto_aperture=False):
        if not all(isinstance(n, int) and 0 < n <= 16384 for n in (width, height, shadow_size)):
            raise ValueError("Dimensions and shadow size must be integers from 1 to 16384")
        ray = lighting == "ray"
        if samples is None:
            samples = 4 if lighting == "raster" else 1
        if not isinstance(samples, int) or samples not in (1, 2, 4):
            raise ValueError("Expected 1, 2 or 4 samples")
        if lighting not in ("raster", "reflections", "gi", "ray"):
            raise ValueError("Use lighting raster, reflections, gi or ray")
        if lighting != "raster" and samples != 1:
            raise ValueError("Deferred lighting needs samples=1. Use subframes for antialiasing")
        if bit_depth not in (8, 16) or tone_map not in ("classic", "aces"):
            raise ValueError("Use bit_depth 8 or 16 and tone_map classic or aces")
        if not 1 <= ray_depth <= 6 or not 1 <= bounces <= 4:
            raise ValueError("Use 1–6 specular segments and 1–4 diffuse bounces")
        if hdr and tone_map != "classic":
            raise ValueError("HDR requires the linear output path")
        self._ray, self._ray_depth, self._bounces = ray, ray_depth, bounces
        self._output_type = "f2" if hdr else "u2" if bit_depth == 16 else "f1"
        self._budget = None if memory_mb is None else memory_mb * 2**20
        self._output_size = width, height
        width, height = render_size(width, height, scale)
        self._upscale = (width, height) != self._output_size
        if type(gi_samples) != int or not 1 <= gi_samples <= 64 or not -6 <= exposure <= 6:
            raise ValueError("Use 1 to 64 diffuse samples and exposure from -6 to 6")
        if type(subframes) != int or not 1 <= subframes <= 128 or (aperture is not None and not 0 <= aperture <= 150):
            raise ValueError("Use 1–128 subframes and a lens opening from 0 to 150 mm")
        if (aperture and subframes < 2) or (focus is not None and (not aperture or not .001 <= focus <= 10000)):
            raise ValueError("Lens focus requires a positive aperture and multiple subframes")
        if not 0 <= detail <= 1 or (bloom is not None and not 0 <= bloom <= 1):
            raise ValueError("Bloom and detail must be in [0,1]")
        if type(lifelike) != bool:
            raise ValueError("lifelike is True or False")
        self._size = (width, height)
        self._lifelike = lifelike
        self._screen = {"raster": 0, "reflections": 1, "gi": 2, "ray": 3}[lighting]
        if not 0 <= denoise <= 1 or (denoise and not self._screen):
            raise ValueError("Use denoise from 0 to 1 with deferred lighting")
        self._denoise = denoise
        # Screen-space passes read one depth and normal per pixel. The subframe
        # jitter does the antialiasing there, as on Metal with ray tracing.
        self._samples = 1 if self._screen else samples
        self._rays = gi_samples if self._screen >= 2 else 0
        self._gi_bounces = bounces if ray else (1 + int(gi_samples >= 8) if lighting == "gi" else 0)
        self._exposure = 2.0 ** exposure
        self._subframes, self._aperture, self._focus = subframes, aperture, focus
        self._auto_aperture = auto_aperture or aperture is None
        rank = np.arange(subframes)
        order = lambda step: np.argsort(np.argsort((rank * step) % 1))
        self._offsets = (np.column_stack((order(.754877666), order(.569840291))) + .5) / subframes - .5
        if subframes == 4:
            self._offsets = np.array(FOUR)
        # The optional looks change lifelike pictures only.
        asked = looks() if lifelike else {}
        self._asked, self._taken = asked, {}
        if "ASHEN_SOFT_FILTER" in asked and subframes > 1:      # one look at the middle of a dot has nothing to filter
            wide = asked["ASHEN_SOFT_FILTER"]
            if subframes == 4:
                # Four looks are too few to draw a bell: the same turned square, as wide as a bell cut at 2.5 sigma.
                self._offsets *= .9 * wide / math.sqrt((self._offsets ** 2).mean())
            else:
                # The same even points, thrown into a bell (Box-Muller, cut at 2.5 sigma). Thin strands then give less grain.
                u = self._offsets + .5
                far = wide * np.sqrt(-2 * np.log(1 - u[:, 0] * (1 - math.exp(-3.125))))
                turn = 2 * math.pi * u[:, 1]
                self._offsets = np.column_stack((far * np.cos(turn), far * np.sin(turn)))
                self._offsets -= self._offsets.mean(0)     # no shift of the picture as a whole
            self._taken["ASHEN_SOFT_FILTER"] = wide
        # Spread consecutive poses along the viewing ray. Gray code before
        # bit reversal keeps even and odd poses from occupying separate halves.
        # Rank the keys to cover non-power-of-two exposures too (128 poses max).
        reverse = [int(f"{i ^ (i >> 1):07b}"[::-1], 2) for i in range(subframes)]
        self._air_order = np.argsort(np.argsort(reverse))
        self._bloom, self._detail = bloom or 0, detail
        self._film = subframes > 1 or bloom is not None or detail > 0 or hdr or tone_map == "aces"
        self._linear = self._film or exposure != 0 or bool(self._screen) or self._upscale
        # Bound base render targets and per-pose uploads separately from the driver cache.
        pixel = 8 if self._linear or bit_depth == 16 else 4
        output = 8 if hdr or bit_depth == 16 else 4
        draw = 124 if self._screen else (pixel+4)*self._samples + (pixel if samples > 1 else 0)
        targets = width*height*(draw+16*self._linear) + 32*shadow_size**2
        targets += self.width*self.height*(output+4*self._linear+8*self._upscale)
        if self._screen and not ray:
            targets += width*height*12  # glass thickness and blur
        if self._budget is not None:
            self._budget -= targets
            if self._budget < 0:
                raise ValueError(f"Base targets need about {targets/2**20:.1f} MiB, increase memory_mb")
        self._lock = RLock()
        self._resources = ExitStack()
        self._mirror = self._scratch = self._air = None
        self._uploads = ExitStack()
        self._blocks = {}
        self._geometry_key = self._packed = self._loaded = self._sunlit = self._lamplit = self._seen = None
        self._turns = (None,)                            # the maps each lamp needs, and which lamps share them
        self._kept, self._refilled = {}, {}              # memory that a moving sculpture fills again with every pose
        self._paints = {}
        self._pictures = {}
        self._samplers = {}
        self._bound_samplers = []
        self._white = None
        self._plain = not self._linear and source is None  # may draw plain Core scenes the way rc6 did
        stock = SOURCE.read_bytes()
        if source is None:
            source = stock
        self.shader_sha256 = sha256(source.encode() if isinstance(source, str) else source).hexdigest()
        defines = dict(ASHEN_LINEAR=self._linear, ASHEN_FILM=self._film, ASHEN_SCREEN=bool(self._screen),
                       ASHEN_FILTER=denoise > 0, ASHEN_RAY=ray, ASHEN_HDR=hdr, ASHEN_ACES=tone_map == "aces",
                       ASHEN_LEVELS=2**bit_depth-1)
        if lifelike:
            defines["ASHEN_LIFELIKE"] = True
            if "ASHEN_PEACH_FUZZ" in asked:                          # defines are whole numbers: thousandths
                defines["ASHEN_PEACH_FUZZ"] = round(asked["ASHEN_PEACH_FUZZ"] * 1000)
        programs = dict(PROGRAMS)
        self._wavelet = denoise > 0 and not ray
        if self._screen:
            programs.update(SCREEN)
            if self._wavelet:
                programs["wavelet"] = "screen.vert", "denoise.frag"
        if self._upscale:
            programs["upscale"] = "screen.vert", "upscale.frag"
        kind = (("film",) if self._linear else ()) + (("screen",) if self._screen else ())
        self._parts, default = sections(source, kind), sections(stock)
        self._stays = "// ASHEN_MOVE" in self._parts["surface.vert"]
        builtin = lambda *stages: all(stage_source(self._parts, stage) == stage_source(default, stage) for stage in stages)
        # A Python shot always brings the whole source. Only what changes how things are drawn
        # makes it custom: that code can read gl_PrimitiveID, tags, every map and other uniforms.
        self._custom = not builtin(*(stage for name in ("caster", "surface", *(SCREEN if self._screen else ())) for stage in programs[name]))
        self._reuse_sun = self._batch_paint = not self._custom
        # Corners that share a row share gl_VertexID too. A hook that counts corners gets a row for each.
        counting = lambda parts: {line.strip() for text in parts.values() for line in text.splitlines() if "gl_VertexID" in line or "vTriangle" in line}
        self._share = not self._custom or counting(self._parts) <= counting(default)
        if self._screen and not self._custom:
            defines["ASHEN_COMPACT_HOOKS"] = True
        scene_dtype = "f2" if pixel == 8 else "f1"
        try:
            self.ctx = self._keep(create_standalone_context(require=410))
            self._resources.callback(self._release_paints)
            self._matter = ExitStack()
            self._resources.callback(self._matter.close)
            ctx = self.ctx
            self._lamp_resources = ExitStack()
            self._resources.callback(self._lamp_resources.close)
            self.lamp_maps = None
            self._resources.callback(self._uploads.close)
            self._resources.callback(self._keep_blocks, {})
            self._resources.callback(lambda: [buffer.release() for buffer in self._refilled.values()])
            self._resources.callback(self._kept.clear)
            limit = ctx.info["GL_MAX_TEXTURE_SIZE"]
            self._shadow = shadow_size = min(shadow_size, limit // 3)      # three of its maps lie side by side
            if max(self.width, self.height) > limit:
                raise ValueError(f"This OpenGL device allows targets up to {limit} pixels")
            if self._samples > 1 and self._samples > ctx.max_samples:
                raise ValueError(f"This OpenGL device allows at most {ctx.max_samples} samples")
            self._software = describe(ctx.info)[1]
            self._work = _SHADOW_WORK / (16 if self._software else 1)  # a processor draws far fewer triangles
            self._defines, self.programs = defines, {}
            self._panelled = False
            self._builtin_lighting = self._parts == default
            self._builtin_sky = builtin(*PROGRAMS["sky"])
            # A Python shot supplies the complete source even for a sky-only
            # hook. Compare the actual finish stages, including shared code.
            finish = (*PROGRAMS["post"], "integrate.frag", "highlights.frag") if self._linear else PROGRAMS["post"]
            self._builtin_finish = builtin(*finish)
            # Redirecting the air output also changes the texture seen by
            # the finish. Keep the original targets if either is custom.
            self._builtin_air = self._builtin_finish and builtin("air.frag")
            if self._linear:
                if subframes > 1 or self._samples > 1 or not self._builtin_finish:
                    programs["integrate"] = FILM["integrate"]
                if self._bloom or not self._builtin_finish:
                    programs["highlights"] = FILM["highlights"]
            # Depth-tested multisample sky draws can be slower on llvmpipe.
            self._sky_last = self._builtin_sky and not self._software
            if self._sky_last:
                self._parts["sky.vert"] = "#define ASHEN_FAR_SKY 1\n" + self._parts["screen.vert"]
                programs["sky"] = ("sky.vert", "sky.frag")
            self._sky_key = None
            # A shot's hook can turn anything into metal.
            self._anywhere = self._parts["surface.frag"].count("metalness") > default["surface.frag"].count("metalness")
            for name, stages in programs.items():
                self._program(name, *stages)
            self._local, self._data = (self.programs["surface"].get(name, None) is not None for name in ("local", "data"))
            self.view_buffer = self._keep(ctx.buffer(reserve=VIEW_VECTORS * 16))
            # Only the stock screen-space passes are independent of world
            # coordinates. Replacement passes and hooks retain the main view.
            self._screen_view = None
            if self._screen:
                for name, stages in SCREEN.items():
                    block = self.programs[name].get("CoreView", None)
                    if block is not None and builtin(*stages):
                        block.binding = 1
                if self._wavelet and builtin("screen.vert", "denoise.frag"):
                    self.programs["wavelet"]["CoreView"].binding = 1
            self.empty = self._keep(ctx.vertex_array(self.programs["sky"], []))
            self.vaos = {name: self._keep(ctx.vertex_array(self.programs[name], []))
                         for name in self.programs if name not in ("caster", "surface", "sky")}
            self.post_vao = self.vaos["post"]
            for name in ("post", "integrate", "highlights", "upscale"):
                if name in self.programs:
                    _set(self.programs[name], "coreImage", 3)
            if "integrate" in self.programs:
                _set(self.programs["integrate"], "coreSamples", 5)
            _set(self.programs["post"], "glowMap", 4)
            # Shadow depth plus the caster slope of the winning triangle, for as many maps of the sun as a scene asks for.
            self._lamp_side = max(256, shadow_size // 3)
            self._sun_resources = ExitStack()
            self._resources.callback(self._sun_resources.close)
            self.shadow_target = self.tint_target = None
            if self._reuse_sun:
                # Keep valid sampler bindings until the first sunlit pose.
                self._sun_dummy = self._keep(ctx.texture((2, 2), 1, bytes(4)))
                self.shadow = self.slopes = self._sun_dummy
            else:
                self._sun_atlas(6)  # Custom shaders can inspect the full maps.
            # Camera colour, resolved to a texture that the final pass reads.
            self._scene_dtype = scene_dtype
            self.color = self._keep(ctx.texture((width, height), 4, dtype=scene_dtype))
            self.color.filter = gl.NEAREST, gl.NEAREST
            if self._screen:
                self._make_sky_targets()
            else:
                n = self._samples
                self.depth = depth = self._depth((width, height), 0 if n == 1 else n)
                if n == 1:
                    self.camera_target = self._keep(ctx.framebuffer([self.color], depth))
                    self.resolved = None
                else:
                    self.msaa = self._keep(ctx.texture((width, height), 4, samples=n, dtype=scene_dtype))
                    self.camera_target = self._keep(ctx.framebuffer([self.msaa], depth))
                    # Mesa can round 2x up to 4x. Paint coverage and air
                    # depth lookups must include all allocated samples.
                    self._samples = _framebuffer_samples(ctx, self.camera_target)
                    self.resolved = self._keep(ctx.framebuffer([self.color]))
                    self._meter = None
            if "integrate" in programs:
                _set(self.programs["integrate"], "coverage_", self._samples)
                self.mean = self._keep(ctx.texture((width, height), 4, dtype="f4"))
                self.light = self._keep(ctx.texture((width, height), 4, dtype="f2"))
                self.mean.filter = self.light.filter = gl.NEAREST, gl.NEAREST
                self.mean_target = self._keep(ctx.framebuffer([self.mean, self.light]))
            if "highlights" in programs:
                half = (max(1, self.width // 2), max(1, self.height // 2))
                self.glow = self._keep(ctx.texture(half, 4, dtype="f2"))
                self.glow.repeat_x = self.glow.repeat_y = False
                self.glow_target = self._keep(ctx.framebuffer([self.glow]))
            if self._upscale:
                self.upscaled = self._keep(ctx.texture(self._output_size, 4, dtype="f2"))
                self.upscaled_target = self._keep(ctx.framebuffer([self.upscaled]))
            self._area_filter = self._parts.get("highlights.frag") == default["highlights.frag"]
            self._mip_target = None
            self._mip_resources = ExitStack()
            self._resources.callback(self._mip_resources.close)
            self.output = self._keep(ctx.framebuffer([self._keep(ctx.renderbuffer(self._output_size, 4, dtype=self._output_type))]))
            self.dummy = self._keep(ctx.texture((1, 1), 4, bytes(4)))
            self.dummy.filter = gl.NEAREST, gl.NEAREST
        except BaseException:
            self._resources.close()
            raise
        info = ctx.info
        self._device = dict(backend="OpenGL", name=info["GL_RENDERER"], samples=self._samples,
                            internal_size=list(self._size), output_size=list(self._output_size),
                            scaler="Edge-adaptive spatial" if self._upscale else "none",
                            pixel_format="RGB16Float" if hdr else f"RGB{bit_depth}",
                            cloth=True, living_shaders=True, smoke_blending="alpha", geometry_packs=0,
                            gi_bounces=self._gi_bounces, scale=scale,
                            scene_format="RGBA16Float" if pixel == 8 else "RGBA8",
                            output_format="RGB16Float" if hdr else f"RGB{bit_depth}", tone_map="linear HDR" if hdr else tone_map,
                            shadow_size=shadow_size, geometry_uploads=0, geometry_reuses=0,
                            base_target_estimate=targets,
                            **{k: info[k] for k in ("GL_VENDOR", "GL_RENDERER", "GL_VERSION",
                                                    "GL_MAX_TEXTURE_SIZE", "GL_MAX_SAMPLES")})
        if ray:
            self._device.update(ray_depth=ray_depth, bounces=bounces, bvh_builds=0,
                                secondary_materials="base mesh without shader deformation or textures")
        if lifelike:
            self._device.update(lifelike=True)
        if self._taken:
            self._device.update(looks=dict(self._taken))
        if self._linear:
            self._device.update(lighting=lighting, lighting_method="GLSL BVH" if ray else "screen space" if self._screen else "raster",
                                diffuse_rays=self._rays, denoise=self._denoise, exposure=exposure, scene_format="RGBA16Float",
                                subframes=subframes, aperture_mm=aperture or 0, focus_m=focus or "target",
                                bloom=self._bloom, detail=detail, ray_pass_frames=0)

    def _make_sky_targets(self):
        ctx = self.ctx
        self.depth = self._depth(self._size)
        # The sky alone and the glass over a composed picture go straight into color.
        self.color_target = self._keep(ctx.framebuffer([self.color], self.depth))
        self.resolved = self.camera_target = self.reflections = None
        self.screen_targets = {}
        self._panorama()

    def _panorama(self):
        self.sky_panorama = self._keep(self.ctx.texture((1024, 512) if self._ray else (512, 256), 4, dtype="f2"))
        self.sky_panorama.repeat_x, self.sky_panorama.repeat_y = True, False
        self.sky_panorama.build_mipmaps()
        self.sky_panorama.filter = gl.LINEAR_MIPMAP_LINEAR, gl.LINEAR
        self.sky_target = self._keep(self.ctx.framebuffer([self.sky_panorama]))

    def _reflection_target(self):
        # Air can be the first pass that needs this texture on an empty sky.
        if self.reflections is None:
            self.reflections = self._keep(self.ctx.texture(self._size, 4, dtype="f2"))
            self.reflections.filter = gl.NEAREST, gl.NEAREST
            self.reflections.repeat_x = self.reflections.repeat_y = False
            self.screen_targets["ssr"] = self._keep(self.ctx.framebuffer([self.reflections]))
        return self.reflections, self.screen_targets["ssr"]

    def _make_screen_targets(self):
        ctx, size = self.ctx, self._size

        hook_channels = 4 if self._custom else 1

        def texture(components=4, dtype="f2"):
            t = self._keep(ctx.texture(size, components, dtype=dtype))
            t.filter = gl.NEAREST, gl.NEAREST
            t.repeat_x = t.repeat_y = False
            return t

        self.direct, self.ambient, self.normals, self.material, self.mirror_term, self.hook, self.lean = (
            texture(c) for c in (4, 4, 4, 4, 4, hook_channels, hook_channels))
        if not self._custom:
            # Without a SURFACE hook the additive and multiplicative colors
            # are zero and one. Only the crease varies.
            self.hook.swizzle, self.lean.swizzle = "000R", "111R"
        self.camera_target = self._keep(ctx.framebuffer(
            [self.direct, self.ambient, self.normals, self.material, self.mirror_term, self.hook, self.lean], self.depth))
        # Composition reads only the red channel of ambient occlusion.
        self.occlusion = texture(1, "f1")
        # What stands close by hides from the key light. Rays find that themselves.
        self.contact = None if self._ray else texture(1, "f1")
        if self._wavelet:
            self.wavelet = texture()
            self.wavelet_target = self._keep(ctx.framebuffer([self.wavelet]))
            for uniform, unit_ in (("sourceMap", FILTER_UNIT), ("depthMap", 5), ("normalMap", 8)):
                _set(self.programs["wavelet"], uniform, unit_)
        _set(self.programs["compose"], "denoiseStrength", self._denoise)
        self._reflection_target()
        self.bounce = texture() if self._screen >= 2 else None
        # Composition looks at this light for the ground while it writes color. Once
        # that is done the opaque picture takes its place for glass to look at.
        self.lit = self._scratch = texture()
        self.lit.filter = gl.LINEAR_MIPMAP_LINEAR, gl.LINEAR
        for name, target in (("light", self.lit), ("ao", self.occlusion), ("gi", self.bounce), ("compose", self.color)):
            if target is not None:
                self.screen_targets[name] = self._keep(ctx.framebuffer([target, self.contact] if name == "ao" and self.contact else [target]))
        units = dict(depthMap=5, directMap=6, ambientMap=7, normalMap=8, materialMap=9, mirrorMap=10,
                     occlusionMap=11, reflectionMap=12, bounceMap=13, litMap=14, skyMap=15, hookMap=4, leanMap=3, contactMap=CONTACT_UNIT)
        for name in SCREEN:
            for uniform, unit_ in units.items():
                _set(self.programs[name], uniform, unit_)

    def _glass_depth(self, depth):
        """Capture the nearest opaque surface before glass replaces screen depth."""
        if "nearest.frag" not in self._parts:
            return
        if "nearest" not in self.programs:
            program = self._program("nearest", "screen.vert", "nearest.frag")
            program["opaqueDepth"].value = UNITS["depthMap"]
            self.vaos["nearest"] = self._keep(self.ctx.vertex_array(program, []))
            self._glass_tiles = []
            size = self._size
            for unit in GLASS_UNITS.values():
                size = tuple((n + 7) // 8 for n in size)
                tile = self._keep(self.ctx.texture(size, 1, dtype="f4"))
                tile.repeat_x = tile.repeat_y = False
                tile.filter = gl.NEAREST, gl.NEAREST
                self._glass_tiles.append((tile, self._keep(self.ctx.framebuffer([tile])), unit))
        self.ctx.enable_only(0)
        source = depth
        for tile, target, unit in self._glass_tiles:
            source.use(UNITS["depthMap"])
            target.use()
            self.vaos["nearest"].render(vertices=3)
            tile.use(unit)
            source = tile

    def _mipmaps(self, texture, limit=None):
        last = max(texture.size).bit_length() - 1
        if limit is not None:
            last = min(last, limit)
            if not last:
                return
        texture.build_mipmaps(max_level=last)
        if not self._area_filter or texture.dtype != "f2":
            return
        # The glow gets smoother levels than a driver makes. For the rest, some
        # drivers lose an edge when just one dimension is odd (e.g. 80x45 to
        # 40x22). Replace that level and every level derived from it.
        glides = texture is getattr(self, "glow", None)
        w, h = texture.size
        levels = []
        for level in range(1, last + 1):
            uneven = (w > 1 and w % 2) or (h > 1 and h % 2)
            w, h = max(1, w//2), max(1, h//2)
            if glides or uneven or levels:
                levels.append((level, (0, 0, w, h)))
        if not levels:
            return

        if "highlights" not in self.programs:
            program = self._program("highlights", *FILM["highlights"])
            program["coreImage"].value = 3
            self.vaos["highlights"] = self._keep(self.ctx.vertex_array(program, []))
        # A later pose can introduce a full-size glass pass after bloom
        # has already used a smaller target. Grow once and reuse it.
        _, _, w, h = levels[0][1]
        if self._mip_target is None or w > self._mip_target.width or h > self._mip_target.height:
            self._mip_resources.close()
            scratch = self.ctx.renderbuffer((w, h), 4, dtype="f2")
            self._mip_resources.callback(scratch.release)
            self._mip_target = self.ctx.framebuffer([scratch])
            self._mip_resources.callback(self._mip_target.release)
            self._mip_pixels = self.ctx.buffer(reserve=w*h*8)
            self._mip_resources.callback(self._mip_pixels.release)

        # Never draw into the sampled texture. Transfer through a GPU
        # pixel buffer without a CPU readback.
        self._mip_target.use()
        texture.use(3)
        destination = self.programs["highlights"]["glowLevel"]
        self.programs["highlights"]["glides"].value = glides
        try:
            for level, rect in levels:
                self.ctx.viewport = rect
                destination.value = level
                self.vaos["highlights"].render(vertices=3)
                self._mip_target.read_into(self._mip_pixels, viewport=rect, components=4, dtype="f2")
                texture.write(self._mip_pixels, level=level)
        finally:
            destination.value = 0
            self.programs["highlights"]["glides"].value = False

    def _keep(self, resource):
        self._resources.callback(resource.release)
        return resource

    def _depth(self, size, samples=0, *, resources=None):
        depth = self.ctx.depth_texture(size, samples=samples)
        (self._resources if resources is None else resources).callback(depth.release)
        if not samples:
            depth.compare_func = ""
            depth.filter = gl.NEAREST, gl.NEAREST
            depth.repeat_x = depth.repeat_y = False
        return depth

    def _program(self, name, vertex=None, fragment=None):
        """One pass's program, built when a scene needs it. "surface paint" is the surface with a picture on it
        and "surface glass" the one film draws glass with, for the screen-space modes. "surface life 1" to 4 are the skin,
        the eyes, the hair and the cloth of a sculpture, and "surface life 1 day" lights them by day."""
        if name not in self.programs:
            if vertex is None:
                vertex, fragment = (PROGRAMS | EXTRA)[name.split()[0]]
            defines = self._defines | dict(ASHEN_PAINT="paint" in name, ASHEN_MANY=name.startswith(("air", "integrate")) and self._samples > 1, ASHEN_TINT=name == "tint")
            defines["ASHEN_MATTER"] = "matter" in name or "land" in name
            defines["ASHEN_LAND"] = "land" in name
            defines["ASHEN_GROW"] = "grow" in name
            defines["ASHEN_CITY"] = "city" in name
            defines["ASHEN_NATURE"] = "nature" in name
            defines["ASHEN_SOLAR"] = "day" in name
            defines["ASHEN_LIFE"] = int(name.split("life ")[1][0]) if "life" in name else 0
            if "glass" in name:
                defines["ASHEN_SCREEN"] = False
            if name == "post" and self._builtin_finish:
                defines["ASHEN_TOP_DOWN"] = True
                if self._linear and self._subframes == self._samples == 1:
                    defines["ASHEN_SINGLE_LINEAR"] = True
            texts = stage_source(self._parts, vertex, defines), stage_source(self._parts, fragment, defines)
            try:
                program = self.ctx.program(vertex_shader=texts[0], fragment_shader=texts[1])
            except gl.Error as exc:
                stage = fragment if "FRAGMENT" in str(exc).upper() else vertex
                raise RuntimeError(_explain(exc, texts[1] if stage == fragment else texts[0], stage)) from None
            self.programs[name] = self._keep(program)
            if program.get("CoreView", None) is not None:
                program["CoreView"].binding = 0
            if program.get("PaintRows", None) is not None:
                program["PaintRows"].binding = PALETTE_AT
            _set(program,"skyRows",29)
            _set(program,"skyMap",15)
            for uniform, unit_ in (GLASS_UNITS | EYE_UNITS).items():
                _set(program, uniform, unit_)
            if self._ray:
                for uniform, value in (("treeMap", TREE_UNIT), ("skyMap", 15), ("rayDepth", self._ray_depth), ("diffuseDepth", self._bounces)):
                    _set(program, uniform, value)
            if vertex != "screen.vert" or name.startswith("air"):
                for uniform, unit_ in UNITS.items():
                    _set(program, uniform, unit_)
                if name.startswith("air"):
                    _set(program, "tubeStride", float(_tube_stride(self._subframes)))
                _set(program, "coverage_", self._samples)
                _set(program, "sunTileSize", self._shadow)
        return self.programs[name]

    @property
    def width(self):
        return self._output_size[0]

    @property
    def height(self):
        return self._output_size[1]

    @property
    def device(self):
        return self._device.copy()

    def _clear_samplers(self):
        # A sampler overrides the next texture bound at the same unit too.
        for unit, sampler in self._bound_samplers:
            sampler.clear(unit)
        self._bound_samplers.clear()

    def _release_paints(self, keep=(), settings=()):
        self._clear_samplers()
        for key in self._samplers.keys() - settings:
            self._samplers.pop(key).release()
        self._paints.clear()
        for key in self._pictures.keys() - keep:
            self._pictures.pop(key).texture.release()

    def _load_paints(self, paints):
        # Imported images are read-only. Different material settings can use
        # the same pixels, but color and data maps need different GL formats.
        # Writable images stay scoped to their paint, as for video frames.
        needed, slots, primary = {}, {}, {}
        for paint in paints:
            if paint is None or id(paint) in slots:
                continue
            keys = slots[id(paint)] = []
            data = (*paint.pictures[1:3], paint.pictures[4] if len(paint.pictures) > 4 else None)
            # The layers share the filter of the first map there is. Where they do not end alike the shader takes each past its own edge.
            first = next((i for i, a in zip((1, 2, 4), data) if a is not None), 1)
            for i, image in ((0, paint.pictures[0]), (first, data if any(a is not None for a in data) else None), (3, paint.pictures[3])):
                key = None
                if image is not None:
                    maps = image if i not in (0, 3) else (image,)
                    owner = paint if any(a is not None and a.flags.writeable for a in maps) else None
                    base = tuple(map(id, maps)), i in (0, 3), id(owner)
                    settings = paint.samplers[i] if i in (0, 3) else (*(_ends(paint) or (10497, 10497)), *paint.samplers[i][2:])
                    # A single upload needs mipmaps if any slot uses them.
                    if base not in primary or primary[base][2] in (gl.NEAREST, gl.LINEAR):
                        primary[base] = settings
                    key = base, settings
                    needed[key] = image, owner
                keys.append(key)
        self._release_paints(primary, needed)
        if slots and self._white is None:
            self._white = self._keep(self.ctx.texture((1, 1), 4, bytes([255])*4))
            self._white_layers = self._keep(self.ctx.texture_array(*_layers((None, None, None))))
        # Keep references to the identity keys and publish bindings only
        # after every upload succeeds. A retry can reuse completed uploads.
        for base, settings in primary.items():
            mipmaps = settings[2] not in (gl.NEAREST, gl.LINEAR)
            picture = self._pictures.get(base)
            if picture is None:
                image, owner = needed[base, settings]
                texture = self._picture(image, base[1], settings)
                self._pictures[base] = SimpleNamespace(image=image, owner=owner, texture=texture,
                                                       settings=settings, mipmaps=mipmaps)
            elif mipmaps and not picture.mipmaps:
                # A later pose can request lower levels. ModernGL changes
                # the filter when generating them, so restore the first slot.
                original = picture.texture.filter
                self._smaller(picture.texture, base[1])
                picture.texture.filter = original
                picture.mipmaps = True
        bindings = {None: None}
        for key in needed:
            base, settings = key
            picture = self._pictures[base]
            if settings == picture.settings:
                bindings[key] = picture.texture
                continue
            if key not in self._samplers:
                sampler = self.ctx.sampler(texture=picture.texture)
                try:
                    self._sampling(sampler, settings)
                except BaseException:
                    sampler.release()
                    raise
                self._samplers[key] = sampler
            bindings[key] = self._samplers[key]
        for paint_id, keys in slots.items():
            self._paints[paint_id] = [bindings[k] for k in keys]

    def close(self):
        with self._lock:
            if self.ctx is None:
                return
            self._make_current()
            self._resources.close()
            self.ctx = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def _make_current(self):
        # A film dissolve keeps two standalone contexts on one thread. ModernGL
        # enters by binding this context and exits by clearing the binding.
        # Leave it current for callers using ctx between frames, as at creation.
        if self.ctx is None:
            raise RuntimeError("Renderer has been closed")
        self.ctx.__enter__()

    def _mirror_target(self):
        if self._mirror is None:
            size = tuple(max(1, n // 2) for n in self._size)
            texture = self._keep(self.ctx.texture(size, 4, dtype=self._scene_dtype))
            texture.repeat_x = texture.repeat_y = False
            texture.filter = gl.LINEAR_MIPMAP_LINEAR, gl.LINEAR
            depth = self._keep(self.ctx.depth_renderbuffer(size))
            self._mirror = texture, self._keep(self.ctx.framebuffer([texture], depth))
        return self._mirror

    def _eye_target(self):
        """The scene as a face sees it. The screen-space modes keep the light from all around in a second picture."""
        if not hasattr(self, "_eye"):
            pictures = [self._keep(self.ctx.texture((EYE_SIDE, EYE_SIDE), 4, dtype="f2")) for _ in EYE_UNITS]
            for picture in pictures:
                picture.repeat_x = picture.repeat_y = False
                picture.build_mipmaps()
                picture.filter = gl.LINEAR_MIPMAP_LINEAR, gl.LINEAR
            depth = self._keep(self.ctx.depth_renderbuffer((EYE_SIDE, EYE_SIDE)))
            self._eye = pictures, self._keep(self.ctx.framebuffer(pictures[:1+bool(self._screen)], depth))
        return self._eye

    def _eye_uniforms(self, before):
        for program in (one for name, one in self.programs.items() if name.startswith("surface life 2")):
            _set(program, "eyeSees", before is not None)
            if before is not None:
                _set(program, "eyeView", tuple(before[:4].ravel()))

    def _scratch_color(self):
        # Metal and glass need the opaque picture only until the second
        # surface draw. Air can overwrite it once that draw has finished.
        if self._scratch is None:
            self._scratch = self._keep(self.ctx.texture(self._size, 4, dtype=self._scene_dtype))
            self._scratch.repeat_x = self._scratch.repeat_y = False
        return self._scratch

    def _needs_air(self, main):
        if main[-2,2] > 0: return True
        if main[-1,0] and main[18,0]: return True
        count, air = main[AT.room, :2]
        if not air > 0:
            return False
        # Only the stock linear shader is an exact pass-through without
        # scattering. Check the actual light selection for this subframe.
        if not self._builtin_air or not self._linear:
            return True
        # The sun scatters only with a shadow map and no area emitter.
        shadows, radius = main[17, 2], main[21, 3]
        if shadows and radius <= 0 and main[13, 3] > 0 and (main[14, :3] > 0).any():
            return True
        # Each lamp's third vector holds RGB energy and its air multiplier.
        energy = main[AT.lamps+2:AT.lamps+2+4*int(count):4]
        return ((energy[:, 3] > 0) & (energy[:, :3] > 0).any(axis=1)).any()

    def _air_target(self):
        if self._screen:
            # The camera color is still needed, but reflections have already
            # been composed. The next reflection pass covers every pixel.
            return self._reflection_target()
        if self._air is None:
            texture = self._scratch_color()
            self._air = texture, self._keep(self.ctx.framebuffer([texture]))
        return self._air

    def _seen_target(self):
        """The picture and its depth, for what looks at it while more is drawn."""
        if self._seen is None:
            texture = self._scratch_color()
            depth = self._depth(self._size)
            self._seen = texture, depth, self._keep(self.ctx.framebuffer([texture], depth)), self._keep(self.ctx.framebuffer([self.color]))
        return self._seen

    def render(self, scene: Scene, camera: Camera, *, shadows=True):
        return self.still(scene, camera, shadows=shadows)()

    def still(self, scene, camera, *, shadows=True):
        """Start a frame of one frozen pose. With subframes only the camera sample changes."""
        with self._lock:
            self._make_current()
            shown = mirror(scene, camera.eye)
            geometry = self._geometry(scene, shadows, camera, shown=shown)
            for i in range(self._subframes):
                result = self._sample(scene, camera, shadows, i, scene.surface_time, geometry, shown)
            return lambda: result

    def expose(self, poses, frame_time, *, shadows=True):
        return self.submit(poses, frame_time, shadows=shadows)()

    def submit(self, poses, frame_time, *, shadows=True):
        """Draw one pose per subframe and return a function that gives the pixels."""
        with self._lock:
            it = iter(poses)
            for i in range(self._subframes):
                scene, camera = next(it)
                self._make_current()
                result = self._sample(scene, camera, shadows, i, frame_time, None, mirror(scene, camera.eye))
            return lambda: result

    def _keep_blocks(self, blocks):
        for token in self._blocks.keys()-blocks.keys():
            self._blocks[token].resources.close()
        self._blocks = blocks

    def _block(self, item, size):
        """Keep the city on the GPU. Only the bounds and finishes join traffic for each lighting pass."""
        count = getattr(item, "count", 1)
        vertices = flatten(SimpleNamespace(objects=[item]), False, True, optics=True, data=True)[0]
        errors = _position_errors([(item, count)], [size], vertices)
        starts = np.arange(count)*size
        with ExitStack() as resources:
            def own(obj):
                resources.callback(obj.release)
                return obj
            buffer = own(self.ctx.buffer(vertices))
            correction = [(own(self.ctx.buffer(errors)), "3f", "pointError")] if errors is not None else []
            surface = buffer, VERTEX+DATA[0]+LOCAL[0], *ATTRIBUTES, *DATA[1], *LOCAL[1]
            caster = buffer, f"3f {vertices.strides[0]-12}x", "point"
            kept = resources.pop_all()

            @cache
            def drawn(name):
                """Its corners as a pass reads them. Which passes there are hangs on the rest of the scene."""
                out = self.ctx.vertex_array(self._program(name), [caster if name == "caster" else surface]+correction, skip_errors=True)
                kept.callback(out.release)
                return out
            return SimpleNamespace(first=vertices[starts], bounds=_bounds(vertices, starts), corrected=errors is not None,
                                   drawn=drawn, resources=kept)

    def _geometry(self, scene, shadows, camera=None, view=None, *, shown=None):
        # Only immutable Studio geometry gets a token, as on the Mac. Every other
        # pose is packed again, and a frozen one stays on the GPU between subframes.
        stamp = getattr(scene, "_static_token", None)
        day = " day" if getattr(scene, "daylight", 0) else ""
        key = stamp, shadows, day
        if stamp is not None and self._geometry_key == key:
            return self._packed
        self._device["geometry_packs"] += 1
        # Each shutter sample has its own pose here. Keep shadows, reflections and
        # anything a MOVE hook or a later camera could bring back into view.
        if stamp is None and self._stays and camera is not None and (view is not None or self._subframes == 1):
            scene = copy(scene)
            scene.objects = list(scene.objects)
            for i, item in enumerate(scene.objects):
                if not hasattr(item, "records") or item.casts_shadow or getattr(item.mesh, "alive", 0) == 20:
                    continue
                if view is None:
                    view = camera.matrix(self.width / self.height)
                keep = _metal._seen(item, view, shown)
                if not keep.all():
                    scene.objects[i] = item.subset(keep)
        scene = visible_ranges(scene)
        moving, fixed, blocks = [], [], {}
        for item in scene.objects:
            mesh = item.mesh
            if self._ray or getattr(mesh, "alive", 0) != 20 or getattr(item, "in_pieces", False):
                moving.append(item)
                continue
            if hasattr(mesh, "minimum") and camera is not None:
                # Keep the broad branches everywhere. Only the extra leaves change at the boundary.
                near = np.linalg.norm(item.records[:, 3:12:4]-camera.eye, axis=1) <= 90
                thin = copy(item)
                thin.mesh = copy(mesh)
                thin.mesh.corners = mesh.corners[:3*mesh.minimum]
                fixed.append((thin, mesh, 0))
                if near.any():
                    leaves = item.subset(near)
                    leaves.mesh = copy(mesh)
                    leaves.mesh.corners = mesh.corners[3*mesh.minimum:]
                    fixed.append((leaves, mesh, mesh.minimum))
            else:
                fixed.append((item, mesh, 0))
        if fixed:
            # Lane reservations and detail cuts can leave no copies or no corners.
            fixed = [(o, mesh, at) for o, mesh, at in fixed if getattr(o, "count", 1) and len(o.mesh.corners)]
            scene = copy(scene)
            scene.objects = moving
        from .deform import Spread, fitted, pose_scene
        if any(hasattr(item.mesh, "seen") for item in moving):
            scene = fitted(scene)
        if self._lifelike:
            from .openness import lidded, opened
            opened(scene)
        if any(hasattr(item.mesh, "rest") for item in moving):
            scene = pose_scene(scene)
        if self._lifelike:
            scene = lidded(scene)
        moving = scene.objects
        items = [(item, getattr(item, "count", 1)) for item in moving]
        streets = bool(fixed) or any(getattr(item.mesh, "alive", 0) == 20 for item in moving)
        made = [bool(getattr(o.material,"matter",0)) or (hasattr(o.mesh,"surface") and not hasattr(o.mesh,"damp")
                and not hasattr(o,"drawn") and once_for(o.mesh.surface, _baked)) for o in moving]
        matter = any(made)
        plants = any(hasattr(item,"drawn") for item in moving)
        nat = len(getattr(scene,"atmosphere",())) > 11 and float(scene.atmosphere[10,2]) > 0
        combed = any(alive(o.mesh) == 3 and once_for(o.mesh.surface, _streaked) for o in moving)     # hair with streaks of its own
        local, data = self._local or streets or plants or matter or combed, self._data or streets or matter or plants or nat
        # A picture that is half clear draws lots by the number of the triangle, counted in rows.
        share = not self._ray and self._share and not any(getattr(getattr(o.mesh, "paint", None), "veil", 0) for o in moving)
        strands, fill = [], Spread(scene, self._kept, self._lifelike, share)
        vertices = flatten(scene, False, local, optics=True, data=data, matter=matter, strands=strands, fill=fill)[0]
        batches = []
        for item, mesh, offset in fixed:
            size = len(item.mesh.corners)
            placement = item.records.tobytes() if hasattr(item, "records") else (tuple(item.position), item.transform.tobytes(), item.material)
            token = mesh, offset, size, placement, item.casts_shadow
            batch = blocks[token] = self._blocks.get(token) or blocks.get(token) or self._block(item, size)
            batches.append(batch)
            items.append((item, len(batch.first)))
        self._keep_blocks(blocks)
        made += [False]*len(fixed)
        town = [getattr(item.mesh, "alive", 0) == 20 for item, _ in items]
        each = [len(getattr(item.mesh, "corners", None) if getattr(item.mesh, "corners", None) is not None else item.mesh.positions) for item, _ in items]
        # A part is one object, or one copy in a swarm.
        counts = [n if size else 0 for (_, n), size in zip(items, each)]
        sizes = np.repeat(each, counts).astype(int)
        starts = np.cumsum(sizes) - sizes
        n = sum(counts[:len(moving)])
        # Draws count corners. Where some share a row, the rows of a part start elsewhere.
        shared = fill.index is not None
        room = fill.each if shared else each[:len(moving)]
        heads = np.repeat(room, counts[:len(moving)]).astype(int)
        heads = np.cumsum(heads) - heads
        first = vertices[heads, :16]
        if batches:
            first = np.vstack([first[:,:16], *(b.first[:,:16] for b in batches)])
        # The city mesh carries a finish per corner. Its traffic carries the same
        # surface number in the record instead, including the pools of light.
        grow = np.repeat([hasattr(item,"drawn") for item,_ in items],counts) if plants else None
        city = np.repeat(town, counts) | (first[:, 11] == -20) if streets else None
        clear = (np.where(first[:, 15] < 0, -1 - first[:, 15], first[:, 15]).astype(np.uint32) % 256) / 255
        paints, extra = [getattr(item.mesh, "paint", None) for item, _ in items], None
        palette = {}
        paint_keys = caster_paint = None
        glass = clear > 0
        mirroring = np.repeat([mirrors(item.material, finishes(item.mesh)) > 0 for item, _ in items], counts).astype(bool)
        shiny = (first[:, 11] >= 0) & ((first[:, 10] > 0) | mirroring | (first[:, 12] > 0) | self._anywhere) & ~glass
        if any(paints):
            owner = np.repeat(np.arange(len(items)), counts)
            if self._batch_paint and len(paints) > 1:
                palette = _palette(paints, PALETTE_ROWS)
            multiple = any(getattr(item.mesh, "map_uv", None) is not None for item, _ in items)
            extra = np.zeros((len(vertices), 11 if multiple else 3), "f4")
            # A swarm repeats the same UV and vertex color rows. Expand
            # indexed corners once per item and broadcast to all its copies.
            start = 0
            for (item, count), size, paint in zip(items, room, paints):
                end = start + count*size
                if paint is not None and end > start:
                    mesh = item.mesh
                    rows = mesh.wrap[mesh.corners] if mesh.corners is not None else mesh.wrap
                    block = extra[start:end].reshape(count, size, -1)
                    block[:, :, :3] = rows
                    if multiple:
                        uv = getattr(mesh, "map_uv", None)
                        coords = block[:, :, 3:].reshape(count, size, 4, 2)
                        if uv is None:
                            coords[:] = rows[:, None, :2]
                        else:
                            if mesh.corners is not None:
                                uv = uv[mesh.corners]
                            coords[:, :, :uv.shape[1]] = uv
                            if uv.shape[1] == 3:
                                coords[:, :, 3] = rows[:, :2]
                    if id(paint) in palette:
                        # Only custom hooks use tag. In built-in draws it can
                        # carry the flat row index without disturbing UVs.
                        vertices[start:end, 14] = palette[id(paint)][0]
                start = end
            # MASK compares a cutoff and translucent coverage uses the global
            # triangle index. Only legacy cutouts seed coverage with gl_PrimitiveID,
            # which starts over on every draw. Keep custom draws separate too.
            keys = np.full(len(paints), -1, dtype=int)
            for k, paint in enumerate(paints):
                if paint is not None:
                    merge = (self._batch_paint and k > 0 and paint is paints[k-1]
                             and (paint.veil != 1 or paint.cutoff >= 0))
                    keys[k] = keys[k-1] if merge else k
                    if id(paint) in palette:
                        keys[k] = palette[id(paint)][1]
            paint_keys = keys[owner]
            painted = paint_keys >= 0
            # Only cutouts need texture lookups for shadows. Classify once per
            # item before expanding swarms, then reuse across all lamp faces.
            if any(paint and paint.veil for paint in paints):
                veil = np.array([p is not None and bool(p.veil) for p in paints])
                caster_paint = np.where(veil, keys, -1)[owner]
            glass &= ~painted
            shiny &= ~painted
            metallic = np.array([p is not None and p.numbers[5] > 0 for p in paints], bool)
            shiny |= metallic[owner]
        casts = (first[:, 15] >= 0) & shadows
        # Plain objects and swarm copies have one finish per part. Hooks
        # and per-corner finishes can vary across a draw, so keep all levels.
        glass_levels = picture_levels = None
        if glass.any() and not self._custom and not any(hasattr(item.mesh, "surface") for item, _ in items):
            rough = float(first[glass, 9].max())
            # Match coreThrough, allowing for interpolation. The same picture shows
            # the ground out of view and, more blurred the farther, what glass mirrors.
            levels = lambda n: int(np.ceil(max(0, n) * (1 + np.finfo(np.float16).eps)))
            glass_levels = levels(.7 * np.log2(self._size[1]) * rough)
            mirrored = levels(np.log2(max(1, .35 * rough * rough * np.hypot(*self._size))))
            picture_levels = max(glass_levels, mirrored, levels(np.log2(self._size[1]) - 4))
        sun = spheres = None
        if casts.any():
            low, high = _bounds(vertices, heads) if n else (np.empty((0,3)),)*2
            if batches:
                low, high = (np.vstack([a, *(b.bounds[k] for b in batches)]) for k,a in enumerate((low, high)))
            spheres = np.column_stack(((low + high) / 2, np.linalg.norm(high - low, axis=1) / 2)).astype(float)
            # A zero sphere still counts toward the camera's near and far
            # distances. Fit the sun maps to real casters only.
            pick = slice(None) if casts.all() else casts
            sun = _Sun(low[pick].min(axis=0), high[pick].max(axis=0), spheres[pick], sizes[pick] / 3)
        untraced = np.repeat([not getattr(item, "traced", True) for item, _ in items], counts).astype(bool)
        # Light goes on through glass that rays meet. The sun's maps hold the rest, and lamps still count half-clear things as solid.
        tints = casts & glass & ~untraced
        # Light adds to what is behind it. A picture that shines is still drawn like any other.
        light = np.repeat([bool(getattr(item, "light", False)) for item, _ in items], counts).astype(bool)
        if paint_keys is not None:
            light &= paint_keys < 0
        glass, shiny = glass & ~light, shiny & ~light
        smoky = np.repeat([hasattr(item.mesh, "smoke") for item, _ in items], counts).astype(bool)
        geometry = SimpleNamespace(vertices=vertices, index=fill.index, extra=extra, strands=strands, starts=starts, sizes=sizes, casts=casts, light=light, glass=glass, shiny=shiny, untraced=untraced,
                                   smoky=smoky,
                                   city=city, grow=grow, matter=np.repeat(made,counts) if matter else None,
                                   recipes=[m-32 for item,_ in items if (m := getattr(item.material,"matter",0))], local=local, data=data, nature=nat,
                                   paint=paint_keys, paints=paints, palette=palette, palette_keys={k for _, k in palette.values()},
                                   caster_paint=caster_paint, spheres=spheres, sun=sun,
                                   solid=casts & ~tints, tints=tints, shades=casts & (clear < .5))
        # Land supplies the rock colour. Leave the full material library out of this pass.
        geometry.land = None
        if matter and any(hasattr(item.mesh,"grove") for item,_ in items):
            geometry.land = geometry.matter & np.repeat([hasattr(item.mesh,"grove") for item,_ in items],counts)
            geometry.matter &= ~geometry.land
        geometry.errors = _position_errors(items[:len(moving)], room, vertices, fill.orders)
        geometry.batches = batches
        geometry.corrected = geometry.errors is not None or any(b.corrected for b in batches)
        geometry.life, geometry.eyes = {}, []
        # The older core.glsl of a shot lights the hair of people in its own way, but no sculpture.
        if any(alive(item.mesh) for item, _ in items) and ("living" in self._parts or any(hasattr(item.mesh, "seen") or hasattr(item.mesh, "own") for item in moving)):
            kinds = np.repeat([alive(item.mesh) if paint is None else 0 for (item, _), paint in zip(items, paints)], counts)
            geometry.life = {f"{kind}{day}": kinds == kind for kind in np.unique(kinds[kinds > 0]).tolist()}
        geometry.still = fill.still
        if self._lifelike:
            geometry.eyes = [(a+b)/2 for item in moving if alive(item.mesh) == 2 and not hasattr(item, "records")
                             for a, b in [(p.min(0), p.max(0)) for p in [item.mesh.positions @ np.asarray(item.transform).T + item.position]]]
        self._geometry_key, self._packed = key, geometry if stamp is not None else None
        geometry.glass_levels, geometry.picture_levels = glass_levels, picture_levels
        return geometry

    def _tell_looks(self, life):
        """Report the down of a face once skin that takes it is drawn: that of a sculpture. Generated people of a crowd
        and everything else are drawn as ever."""
        if "ASHEN_PEACH_FUZZ" in self._asked and any(str(name).split()[0] == "1" for name in life):
            self._taken["ASHEN_PEACH_FUZZ"] = self._asked["ASHEN_PEACH_FUZZ"]
            self._device.update(looks=dict(self._taken))

    def _sample(self, scene, camera, shadows, i, frame_time, geometry, shown):
        if not np.isfinite([scene.ambient, scene.fog]).all() or min(scene.ambient, scene.fog) < 0:
            raise ValueError("ambient and fog must be finite and nonnegative")
        horizon = vector(scene.horizon, "horizon")
        zenith = vector(scene.zenith, "zenith")
        direction = unit(scene.sun.direction, "sun direction")
        color = vector(scene.sun.color, "sun color")
        vp = camera.matrix(self.width / self.height)
        eye = vector(camera.eye, "eye")
        total = self._subframes
        jitter = np.zeros(2)
        if total > 1:
            # The same centred patterns and thin-lens model as the Metal renderer.
            offset = self._offsets[i]
            jitter = 2 * np.asarray(offset) / self._size
            # Named subjects and Python focus points can move during the
            # shutter. An explicit diameter (including zero) overrides them.
            aperture = getattr(scene, "aperture_mm", 0) if self._aperture is None else self._aperture
            if self._auto_aperture and getattr(scene, "all_sharp", False): aperture = 0
            if not 0 <= aperture <= 150:
                raise ValueError("Expected a scene aperture between 0 and 150 mm")
            if i == 0:
                self._device["focus_samples_m"] = []
            focus = self._focus or getattr(scene, "focus_m", None)
            self._device.update(aperture_mm=aperture, focus_m=focus if aperture and focus else "target")
            if aperture:
                radius = .0005 * aperture * np.sqrt((i // 2 + .5) / ((total + 1) // 2))
                angle = (i // 2) * 2.3999632297 + (i % 2) * np.pi
                pupil = radius * np.array([np.cos(angle), np.sin(angle)])
                distance = focus_distance(self._focus, scene, camera, eye)
                self._device["focus_samples_m"].append(distance)
                focal = np.linalg.norm(vp[:2, :3], axis=1)
                delta = (pupil / focal) @ vp[:2, :3]
                eye = eye + delta
                vp[:, 3] -= vp[:, :3] @ delta
                vp[:2] += np.outer(pupil * focal / distance, vp[3])
            vp[:2] -= np.outer(jitter, vp[3])
        if geometry is None:
            geometry = self._geometry(scene, shadows, camera, vp, shown=shown)
        if self._asked:
            self._tell_looks(geometry.life)
        reflection = shown is not None
        shown = shown if reflection else 0.0
        plane = shown if scene.reflection_z is None else float(scene.reflection_z)       # the water that wets a shore
        if not np.isfinite([plane, shown, scene.surface_time]).all():
            raise ValueError("reflection_z and surface_time must be finite")
        lamps = np.asarray(getattr(scene, "lamps", ()), "f4").reshape(-1, 4, 4)
        if len(lamps) > LAMPS or not np.isfinite(lamps).all():
            raise ValueError(f"Use up to {LAMPS} lamps with finite settings")
        self._panels = _panels(getattr(scene, "panels", ()))
        # Keep the original endpoints through shadow selection and reordering
        # when the camera grid origin can differ from zero.
        if len(lamps) and (np.abs(eye) >= 8).any():
            lamps = lamps.astype(float)
            lamps[:, :2, :3] = np.asarray(scene.lamps, float).reshape(lamps.shape)[:, :2, :3]
        # Original Core scenes have no Studio surface attributes or light rig.
        # Preserve the rc6 response without suppressing Studio glass and hooks.
        original = (self._plain and not len(lamps) and not getattr(scene, "area_radius", 0)
                    and not getattr(scene, "air", 0) and not getattr(scene, "clouds", 0)
                    and not getattr(scene, "stars", 0) and all(type(getattr(o, "material", None)) is Material
                    and not hasattr(o.mesh, "surface") and not hasattr(o.mesh, "smoke")
                    and not getattr(o.mesh, "paint", None) for o in scene.objects))
        self._device["core_compatibility"] = original
        self._load(geometry)
        if self._plain:
            for name in ("surface", "surface paint"):
                if name in self.programs:
                    _set(self.programs[name], "originalCore", original)
        if self._ray:
            self._tree.use(TREE_UNIT)
            softness = float(np.tan(np.radians(getattr(scene, "softness", .27))))
            for program in self.programs.values():
                _set(program, "nodeCount", self._nodes)
                _set(program, "sunRadius", softness)
        area = *getattr(scene, "area_position", (0, 0, 0)), getattr(scene, "area_radius", 0)
        dark = scene.sun.power == 0 or not color.any()
        if self._builtin_lighting:
            # Even an unlit bulb can take a shadow turn or shift the sample
            # positions of a tube in dusty air. Custom hooks can read every slot.
            if len(lamps):
                active = lamps[:, 2, :3].any(axis=1)
                if not active.all():
                    lamps = lamps[active]
            if area[3] > 0 and dark:
                area = (0, 0, 0, 0)
        # An area emitter uses the lamp atlas instead. Keep geometry.sun
        # intact: it also tells the lamps whether there are shadow casters.
        sun = geometry.sun
        if self._builtin_lighting and (area[3] > 0 or dark):
            sun = None
        if geometry.grow is not None and "caster grow" in self.programs:
            _set(self.programs["caster grow"],"windTime",scene.surface_time)
            if not i and any(getattr(scene,"wind",())): self._sunlit = self._lamplit = None
        light, levels = self._draw_sun(scene, camera, eye, geometry, i, sun)
        self._own = i, total
        lamps, shade, shades, look = self._draw_lamps(lamps, area, geometry, i)

        sky = getattr(scene,"atmosphere",())
        if len(sky) and getattr(scene,"daylight",0) and len(rows:=_town_lamps(scene)):
            town = len(sky)-10                       # where the lamps of a town begin, counted from one, behind the rows of the weather
            sky = np.vstack((sky,rows))
        else: town = 0
        if len(sky)>11:
            n = len(sky)-11
            height = (n+1023)//1024
            if not hasattr(self,"sky_rows") or self.sky_rows.size[1]<height:
                if height>self.ctx.info["GL_MAX_TEXTURE_SIZE"]:
                    raise ValueError("Sky rows exceed this GPU's texture height. Combine nearby bodies or layers")
                self.sky_rows = self._keep(self.ctx.texture((1024,height),4,dtype="f4"))
            width = min(n,1024)
            data = sky[11:] if n==width*height else np.pad(sky[11:],((0,width*height-n),(0,0)))
            self.sky_rows.write(data,viewport=(0,0,width,height))
            self.sky_rows.use(29)
        else:
            self.dummy.use(29)

        def view(matrix, position, mirror_mode):
            # CoreView uses column-major matrices. Linux appends local camera data.
            values = np.zeros((VIEW_VECTORS, 4), "f4")
            state = getattr(scene,"world",{})
            values[AT.sun+1:AT.sun+3] = [(*state.get("wind",(0,0)),state.get("wet",0),state.get("snow",0)),
                                         (state.get("hour",12),state.get("day",172),state.get("temperature",20),state.get("rain",0))]
            values[-1] = getattr(scene,"daylight",0),state.get("years",0),state.get("lights",1),town
            if len(sky): values[-12:-1] = sky[:11]
            values[-2,1] = shown
            values[AT.room] = len(lamps), getattr(scene, "air", 0), look, self._air_order[i]
            values[AT.level:AT.lamps] = levels
            values[AT.lamps:AT.lamps+4*len(lamps)] = lamps.reshape(-1, 4)
            values[AT.shade:AT.shades], values[AT.shades] = shade, shades
            values[:4] = matrix.T
            inverse = np.linalg.inv(matrix)
            values[4:8] = inverse.T
            # Keep world matrices for hooks. Shift the projection origin to
            # within 8 m of the eye before rounding to single precision.
            origin = np.rint(position / 16) * 16
            values[AT.origin] = (*origin, geometry.corrected)
            values[AT.camera:AT.inverse] = matrix.T
            values[AT.inverse-1] = matrix[:, 3] + matrix[:, :3] @ origin
            inverse[:3] -= origin[:, None] * inverse[3]
            values[AT.inverse:AT.eye] = inverse.T
            # Subtract before the float32 upload, including for the reflected eye.
            values[AT.eye] = (*(position - origin), plane - origin[2])
            # Keep the world-space lamp slots for custom hooks.
            values[AT.area] = (*(area[:3] - origin), self._own[0])
            values[AT.sun-1, 3] = self._own[1]
            if shades[1]:
                values[AT.near_shade:AT.sun, :3] = shade[:, :3] - origin
            if len(lamps):
                ends = lamps[:, :2, :3].reshape(-1, 3)
                values[AT.ends:AT.ends+len(ends), :3] = ends - origin
            values[8:12] = light.T
            # Keep the world matrix for custom shaders.
            values[AT.sun] = light[:, 3] + light[:, :3] @ origin
            values[12:22] = [
                (*position, plane), (*direction, scene.sun.power), (*color, scene.ambient),
                (*horizon, scene.fog), (*zenith, scene.surface_time),
                (*self._size, sun is not None and 1+geometry.tints.any(), mirror_mode),
                (getattr(scene, "clouds", 0), getattr(scene, "stars", 0), self._rays, self._exposure),
                (*jitter, i, total),
                (self._bloom, self._detail, frame_time, self._screen),
                area,
            ]
            if len(sky): values[18,3] *= abs(sky[6,3])
            return values

        main = view(vp, eye, int(reflection))
        before = None
        if geometry.eyes and not i:
            # The nearest face looks back over the camera. Its own nose and lashes are too close to be in the way.
            face = min(geometry.eyes, key=lambda p: np.linalg.norm(p-eye))
            if np.linalg.norm(eye-face) > .01:
                before = view(Camera(tuple(face), tuple(eye), EYE_VIEW, .15, 250).matrix(1), face, 0)
        reflected = None
        if reflection:
            plane = shown
            flip = np.diag([1., 1., -1., 1.])
            flip[2, 3] = 2 * plane
            mirrored_eye = eye.copy()
            mirrored_eye[2] = 2 * plane - eye[2]
            reflected = view(vp @ flip, mirrored_eye, -1)
        # The built-in panorama is world-aligned. Only clouds and custom
        # shaders can make it depend on position, time or subframe jitter.
        sky_key = None
        if (self._screen or len(self._panels)) and self._builtin_sky and not len(sky) and not getattr(scene, "clouds", 0):
            sky_key = (tuple(direction), tuple(horizon), tuple(zenith), getattr(scene, "stars", 0),
                       tuple(color), scene.sun.power, total, main[-1,0],
                       (scene.ambient, self._panels.tobytes()) if len(self._panels) else None)
        # Estimate chip occupancy from draw through readback, leaving out pose construction.
        start = monotonic()
        pixels = self._draw(geometry, main, reflected, i, total, sky_key, before, original)
        if not self._software:
            self._spans.append((start, monotonic()))
        return pixels

    def _load(self, geometry):
        """Put a pose on the GPU, once for all subframes that share it."""
        if self._loaded is geometry:
            self._device["geometry_reuses"] += 1
            return
        self._loaded = self._sunlit = self._lamplit = None
        self._uploads.close()
        ctx = self.ctx

        def own(obj):
            self._uploads.callback(obj.release)
            return obj

        remaining = self._budget
        if remaining is not None:
            remaining -= sum(a.nbytes for a in (geometry.vertices, geometry.extra, geometry.errors) if a is not None)
            if remaining < 0:
                raise ValueError("Geometry exceeds memory_mb")
        if self._ray:
            tree, self._nodes = bvh.pack(geometry, ctx.info["GL_MAX_TEXTURE_SIZE"], remaining)
            self._tree = own(ctx.texture(tree.shape[1::-1], 4, tree, dtype="f4"))
            self._tree.filter = gl.NEAREST, gl.NEAREST
            self._device["bvh_builds"] += 1
            self._device.update(bvh_nodes=self._nodes, bvh_bytes=tree.nbytes)
        self._device["geometry_uploads"] += 1
        self._load_paints(geometry.paints)
        if geometry.palette:
            table = np.zeros((PALETTE_ROWS, 12), "f4")
            for paint in geometry.paints:
                if id(paint) in geometry.palette:
                    table[geometry.palette[id(paint)][0]] = paint.numbers[:12]
            self._palette = own(ctx.buffer(table))
        self._vaos = {}
        # ModernGL takes contiguous arrays through the buffer protocol.
        # Keep them until all VAOs succeed so a failed upload can be retried.
        vertices, extra = geometry.vertices, geometry.extra
        if len(vertices):
            buffer = self._refill("vertices", vertices) if geometry.life or geometry.index is not None else own(ctx.buffer(vertices))
            # GLSL can optimise out any input unused by the shot (e.g. tag
            # without a SURFACE hook). Keep its slot in the packed stride.
            more = [one for one, used in ((DATA, geometry.data), ((" 4f",("substance",)), geometry.matter is not None), (LOCAL, geometry.local)) if used]
            layout, names = VERTEX+"".join(f for f, _ in more), ATTRIBUTES+tuple(n for _, name in more for n in name)
            index = None
            if geometry.index is not None:
                index = self._refill("index", geometry.index, not self._kept["sent"])
                self._kept["sent"] = True
            array = partial(ctx.vertex_array, index_buffer=index, skip_errors=True)
            correction = []
            if geometry.errors is not None:
                correction.append((own(ctx.buffer(geometry.errors)), "3f", "pointError"))
            for offsets in geometry.strands:
                correction.append((own(ctx.buffer(offsets)), "3f", "strandOffset"))
            content = [(buffer, layout, *names)] + correction
            still = [(self._refill("still", geometry.still), "4f", "still")] if geometry.life else []
            late = geometry.glass | geometry.light | geometry.smoky if self._screen else None
            for name, mask in (("surface", None), ("surface city", geometry.city), ("surface land", geometry.land),
                               ("surface matter", geometry.matter), ("surface grow", geometry.grow),
                               *((f"surface life {kind}", mask) for kind, mask in geometry.life.items())):
                if name != "surface" and mask is None:
                    continue
                suffixes = ["", " nature"] if geometry.nature else [""]
                if late is not None and (late if mask is None else late & mask).any():
                    suffixes += [" glass"+suffix for suffix in suffixes]
                for suffix in suffixes:
                    if name == "surface" and not suffix:
                        continue
                    self._vaos[name+suffix] = own(array(self._program(name+suffix), content + (still if "life" in name else [])))
            if geometry.grow is not None:
                self._vaos["caster grow"] = own(array(self._program("caster grow"), content))
            if geometry.glass.any():
                for name in ("thick", *(("tint",) if geometry.tints.any() else ())):
                    self._vaos[name] = own(array(self._program(name), content))
            inputs = {"caster": [(buffer, f"3f {vertices.strides[0]-12}x", "point")], "surface": [(buffer, layout, *names)]}
            if extra is not None:
                uv_buffer = own(ctx.buffer(extra))
                multiple = extra.shape[1] == 11
                _set(self._program("surface paint"), "separateUV", multiple)
            for name, content in inputs.items():
                content += correction
                self._vaos[name] = own(array(self._program(name), content))
                if extra is not None and (name == "surface" or geometry.caster_paint is not None):
                    fields = ("2f 4f1", "wrap", "ink")
                    if multiple:
                        # Shadow cutouts only sample base color. Skip the remaining coordinates.
                        fields = (("2f 4f1 32x", "wrap", "ink") if name == "caster" else
                                  ("2f 4f1 4f 4f", "wrap", "ink", "finishAndNormal", "glowAndAO"))
                    self._vaos[name+" paint"] = own(array(self._program(name+" paint"), content+[(uv_buffer, *fields)]))
                    if name == "surface" and geometry.nature:
                        _set(self._program("surface paint nature", "surface.vert", "surface.frag"), "separateUV", multiple)
                        self._vaos["surface paint nature"] = own(array(self._program("surface paint nature", "surface.vert", "surface.frag"), content+[(uv_buffer, *fields)]))
        # A cached pose reuses these GPU buffers. Only the draw ranges,
        # materials and lighting bounds are needed on the CPU from here.
        geometry.vertices = geometry.index = geometry.extra = geometry.still = geometry.palette = geometry.strands = None
        self._loaded = geometry
        geometry.errors = None

    def _refill(self, name, rows, fresh=True):
        """A sculpture that moves brings as many rows with every pose. Writing over them takes a third of a new buffer's time."""
        buffer = self._refilled.get(name)
        if buffer is None or buffer.size != rows.nbytes:
            if buffer is not None:
                buffer.release()
            buffer = self._refilled[name] = self.ctx.buffer(rows)
        elif fresh:
            buffer.write(rows)
        return buffer

    def _bind_paint(self, name, paint, suffix=""):
        program = self._program(name+" paint"+suffix)
        for uniform, at in (("paintColor", 0), ("paintMatter", 4), ("paintLight", 8)):
            _set(program, uniform, tuple(paint.numbers[at:at+4]))
        rows = program.get("paintUV", None)
        if rows is not None:
            uv = paint.uv_rows
            _set(program, "separateAO", len(uv) == 10)
            if rows.array_length > len(uv):
                uv += uv[2:4]
            rows.value = uv[:rows.array_length]
        maps = self._paints[id(paint)]
        if "dataWrap" in program:
            edges = [paint.samplers[i][:2] if i < len(paint.samplers) and not _ends(paint) else () for i in (1, 2, 4)]
            program["dataWrap"].value = [tuple(float(way == kind) for kind in (GL_MIRRORED_REPEAT, GL_CLAMP_TO_EDGE) for way in edge) or (0.,)*4
                                         for edge in edges]
        _set(program, "hasNormalMap", paint.pictures[2] is not None)
        _set(program, "hasAOMap", len(paint.pictures) == 5)
        _set(program, "paintUnlit", paint.unlit)
        _set(program, "paintCutoff", bvh.mask_cutoff(paint.cutoff))
        if self._bound_samplers:
            self._clear_samplers()
        for uniform, texture in zip(PAINT_MAPS, maps):
            if uniform in program:
                unit = UNITS[uniform]
                (texture or (self._white_layers if uniform == PAINT_MAPS[1] else self._white)).use(unit)
                if isinstance(texture, gl.Sampler):
                    self._bound_samplers.append((unit, texture))

    def _smaller(self, texture, srgb):
        """Fill the smaller copies of a picture. NVIDIA's own sRGB copies lose dark tones a little more at every
        level, so 6 of 255 ends as 0. Those are drawn here instead, and all others are left to the driver."""
        texture.build_mipmaps()
        w, h = texture.size[:2]
        if not srgb or max(w, h) < 2:
            return
        if "smaller" not in self.programs:
            program = self._program("smaller", "screen.vert", "smaller.frag")
            program["coreImage"].value = 3
            self.vaos["smaller"] = self._keep(self.ctx.vertex_array(program, []))
        with ExitStack() as made:
            half = max(1, w//2), max(1, h//2)
            scratch = self.ctx.renderbuffer(half, 4)
            made.callback(scratch.release)
            target = self.ctx.framebuffer([scratch])
            made.callback(target.release)
            pixels = self.ctx.buffer(bytes(half[0]*half[1]*4))
            made.callback(pixels.release)
            with self.ctx.scope(target, gl.NOTHING):
                texture.use(3)
                for level in range(1, max(w, h).bit_length()):
                    w, h = max(1, w//2), max(1, h//2)
                    target.viewport = 0, 0, w, h
                    self.programs["smaller"]["level"].value = level-1
                    self.vaos["smaller"].render(vertices=3)
                    target.read_into(pixels, viewport=(0, 0, w, h), components=4)
                    texture.write(pixels, level=level)

    def _picture(self, rgba, srgb, sampler):
        # Base and glow store display colors. Finish and normal maps store linear data.
        if isinstance(rgba, tuple):
            texture = self.ctx.texture_array(*_layers(rgba))
        else:
            texture = self.ctx.texture(rgba.shape[1::-1], 4, np.ascontiguousarray(rgba),
                                       internal_format=0x8C43 if srgb else 0x8058)
        try:
            self._sampling(texture, sampler)
            if texture.filter[0] not in (gl.NEAREST, gl.LINEAR):
                original = texture.filter
                self._smaller(texture, srgb)
                texture.filter = original
            return texture
        except BaseException:
            texture.release()
            raise

    def _sampling(self, texture, sampler):
        wraps, (minimum, maximum) = sampler[:2], sampler[2:]
        # glTF uses the OpenGL enum values. Never pass unknown values to GL.
        if minimum not in (gl.NEAREST, gl.LINEAR, gl.NEAREST_MIPMAP_NEAREST, gl.LINEAR_MIPMAP_NEAREST,
                           gl.NEAREST_MIPMAP_LINEAR, gl.LINEAR_MIPMAP_LINEAR):
            minimum = 0
        if maximum not in (gl.NEAREST, gl.LINEAR):
            maximum = 0
        if GL_CLAMP_TO_EDGE in wraps:
            texture.repeat_x, texture.repeat_y = (mode != GL_CLAMP_TO_EDGE for mode in wraps)
        if GL_MIRRORED_REPEAT in wraps:
            _mirror(texture, wraps)
        texture.filter = minimum or gl.LINEAR_MIPMAP_LINEAR, maximum or gl.LINEAR
        # Anisotropy can blend neighboring texels even for nearest sampling.
        if not minimum and not maximum:
            texture.anisotropy = min(8., self.ctx.max_anisotropy)

    def _render(self, name, geometry, chosen, bridgeable=None):
        """Draw painted ranges exactly, then batch the remaining opaque casters when allowed."""
        if not chosen.any():
            return
        if geometry.batches:
            chosen = chosen.copy()
            end = len(chosen)
            for batch in reversed(geometry.batches):
                start = end-len(batch.first)
                for first, count in _runs(chosen[start:end], geometry.starts[start:end]-geometry.starts[start], geometry.sizes[start:end]):
                    batch.drawn(("surface city nature" if "nature" in name else "surface city") if name.startswith("surface") else name).render(vertices=count, first=first)
                chosen[start:end] = False
                end = start
            if not chosen.any(): return
        suf = name.removeprefix("surface") if name.startswith("surface") else ""
        if geometry.grow is not None and name!="tint":
            program = "caster grow" if name=="caster" else ("surface grow"+suf)
            for first,count in _runs(chosen & geometry.grow,geometry.starts,geometry.sizes):
                self._vaos[program].render(vertices=count, first=first)
            chosen = chosen & ~geometry.grow
            if bridgeable is not None: bridgeable = bridgeable & ~geometry.grow
        if name.startswith("surface"):
            for program, mask in (("surface city"+suf,geometry.city), ("surface land"+suf,geometry.land), ("surface matter"+suf,geometry.matter),
                                  *((f"surface life {kind}"+suf,mask) for kind, mask in geometry.life.items())):
                if mask is None: continue
                for first, count in _runs(chosen & mask, geometry.starts, geometry.sizes):
                    self._vaos[program].render(vertices=count, first=first)
                chosen = chosen & ~mask
        base_name = "surface" if name in ("surface", "surface nature") else name
        keys = geometry.paint if base_name == "surface" else geometry.caster_paint
        if keys is not None:
            bound = None
            for k, first, count in _paint_runs(keys, chosen, geometry.starts, geometry.sizes):
                paint = geometry.paints[k]
                if paint is not bound:
                    self._bind_paint(base_name, paint, suf if base_name == "surface" else "")
                    if base_name == "surface" and self._batch_paint:
                        _set(self.programs["surface paint"+suf], "usePalette", k in geometry.palette_keys)
                    bound = paint
                self._vaos[base_name+" paint"+(suf if base_name == "surface" else "")].render(vertices=count, first=first)
            plain = keys < 0
            chosen = chosen & plain
            if bridgeable is not None:
                # Even a culled cutout must never fill a gap as solid geometry.
                bridgeable = bridgeable & plain
        limit = 48 if bridgeable is not None else 0
        for first, count in _runs(chosen, geometry.starts, geometry.sizes, limit, bridgeable):
            self._vaos[name].render(vertices=count, first=first)

    def _cast(self, geometry, eligible, visible, light, fit=(1, 1, 0, 0), origin=(0., 0., 0.), name="caster"):
        for name_ in (name, name+" paint", name+" grow"):
            if name_ in self.programs:
                _set(self.programs[name_], "casterOrigin", origin)
                _set(self.programs[name_], "correctCaster", geometry.corrected and any(origin))
                self.programs[name_]["light"].write(np.asarray(light, "f4").T.tobytes())
                self.programs[name_]["fit"].value = tuple(map(float, fit))
        if name == "tint":
            # Every face counts once here, so nothing may stand in for a gap.
            return self._render(name, geometry, eligible & visible)
        bridgeable = eligible
        if geometry.paint is not None:
            # Large meshes are expensive gap fillers. Custom model shaders
            # may depend on draw boundaries, so keep their ranges exact.
            bridgeable = eligible & (geometry.sizes <= 3*64) if self._batch_paint else None
        self._render("caster", geometry, eligible & visible, bridgeable)

    def _sun_atlas(self, count):
        """Room for this many maps of the sun, three side by side and then a second row."""
        side = self._shadow
        if self.shadow_target is not None:
            width, height = self.shadow_target.size
            if count <= (width//side)*(height//side):
                return
            self._sunlit = self.shadow_target = self.tint_target = None
            self.shadow = self.slopes = self._sun_dummy
            self._sun_resources.close()
            self.ctx.finish()
        size = min(count, 3)*side, (1+(count > 3))*side
        with ExitStack() as pending:
            depth = self._depth(size, resources=pending)
            slopes = self.ctx.texture(size, 2, dtype="f2")
            pending.callback(slopes.release)
            slopes.filter = gl.NEAREST, gl.NEAREST
            target = self.ctx.framebuffer([slopes], depth)
            pending.callback(target.release)
            self._sun_resources.enter_context(pending.pop_all())
        self.shadow, self.slopes, self.shadow_target, self.tint_target = depth, slopes, target, None
        if self._reuse_sun:
            # Retire temporary driver storage after each allocation.
            self.ctx.finish()

    def _draw_sun(self, scene, camera, eye, geometry, i, sun):
        """The maps of the sun, again and again through the exposure, each time from another
        point of its disc and another moment, as often as the size of the scene allows."""
        total = self._subframes
        if not i:
            self._sun_parts = 0
        if sun is None:
            self._sunlit = None
            return np.eye(4), [(1, 1, 0, 0)]+[(0, 0, 2, 2)]*5
        fit = lambda *part: sun.fit(scene, eye, camera.target, camera.fov, self.width/self.height, self._shadow, *part)
        initial = None
        # When even six full maps per subframe fit the budget, there is
        # no need to fit an extra set just to count the nearby triangles.
        if not self._sun_parts and 6*total*sun.triangles.sum() <= self._work:
            self._sun_parts = total
        if not self._sun_parts:
            initial = fit()
            near = initial[2]
            work = float((sun.triangles*sum(near >> k & 1 for k in range(6))).sum())
            self._sun_parts = int(np.clip(self._work/max(1., work), 1, total))
        part = i*self._sun_parts//total
        # An exposure can move the camera within one sun sample. Refit the
        # close maps for the actual lens position, even on frozen geometry.
        key = (part, tuple(scene.sun.direction), getattr(scene, "softness", .27),
               tuple(eye), tuple(camera.target), camera.fov)
        if not i or self._sunlit != key:
            light, levels, within = initial if initial is not None and self._sun_parts == 1 else fit(part, self._sun_parts)
            if len(within) != len(geometry.casts):
                # Restore draw order for tile reuse and the shared caster pass.
                membership = np.zeros(len(geometry.casts), within.dtype)
                membership[geometry.casts] = within
                within = membership
            active = tuple(k for k, level in enumerate(levels) if level[0])
            self._sun_atlas(len(active))
            # Pack only the view's level rows. Caster masks keep the original
            # bit positions, and custom shaders keep every map in its place.
            slots = active if self._reuse_sun else tuple(range(6))
            # _load invalidates every map when the geometry changes.
            # With the same light matrix, camera motion can move just the
            # closer maps. Check caster membership too at rounded tile edges.
            reuse = (self._reuse_sun and self._sunlit is not None and slots == self._sun_slots
                     and np.array_equal(light, self._light[0]))
            self._sunlit = None
            ctx, size = self.ctx, self._shadow
            ctx.enable_only(gl.DEPTH_TEST)
            ctx.depth_func = "<"
            self.shadow_target.use()
            if not reuse:
                self.shadow_target.clear(0, 0, 0, 0, depth=1)
            # Anchor the caster map to the scene so the same map can serve
            # moving cameras, reflected views and consecutive lens samples.
            origin = np.zeros(3)
            if "casterOrigin" in self.programs["caster"]:
                centre = (sun.low.astype(float) + sun.high) * .5
                origin = np.rint(centre / 16) * 16
            projection = light.copy()
            projection[:, 3] += light[:, :3] @ origin
            fresh = []
            for tile, k in enumerate(slots):
                level = levels[k]
                if not level[0]:
                    continue
                if reuse and np.array_equal(level, self._light[1][k]) and (
                        not k or not np.any((within ^ self._light[2]) & (1 << k))):
                    continue
                ctx.viewport = size*(tile % 3), size*(tile // 3), size, size
                if reuse:
                    self.shadow_target.clear(depth=1, viewport=ctx.viewport)
                self._cast(geometry, geometry.solid, (within >> k & 1) > 0, projection, level, origin=origin)
                fresh.append((tile, k))
            if geometry.tints.any():
                self._tint_sun(geometry, [(tile, (within >> k & 1) > 0, levels[k]) for tile, k in fresh], projection, origin)
            self._light = light, levels, within
            self._sun_slots = slots
            packed = levels.copy()
            packed[:len(slots)] = levels[list(slots)]
            packed[len(slots):] = (0, 0, 2, 2)
            self._sun_view = light, packed
            self._sunlit = key
        return self._sun_view

    def _tint_sun(self, geometry, tiles, projection, origin):
        """What the sun's light keeps on its way through glass, in tiles laid out like its shadow maps at half the size."""
        ctx, side = self.ctx, max(1, self._shadow//2)
        if self.tint_target is None:
            size = tuple(n//self._shadow*side for n in self.shadow_target.size)
            with ExitStack() as pending:
                self.tint = ctx.texture(size, 4, dtype="f4")
                pending.callback(self.tint.release)
                self.tint.filter = gl.NEAREST, gl.NEAREST
                self.tint_target = ctx.framebuffer([self.tint])
                pending.callback(self.tint_target.release)
                self._sun_resources.enter_context(pending.pop_all())
        ctx.enable_only(gl.BLEND)
        ctx.blend_func, ctx.blend_equation = (gl.ONE, gl.ONE), (gl.FUNC_ADD, gl.MIN)
        self.tint_target.use()
        self.shadow.use(UNITS["shadowMap"])
        _set(self.programs["tint"], "tintSize", self.tint_target.size)
        for tile, visible, level in tiles:
            ctx.viewport = side*(tile % 3), side*(tile//3), side, side
            self.tint_target.clear(0, 0, 0, 1, viewport=ctx.viewport)
            self._cast(geometry, geometry.tints, visible, projection, level, origin=origin, name="tint")
        ctx.blend_equation = gl.FUNC_ADD

    def _lamp_atlas(self, count):
        """Grow to fit this pose, keeping the largest layout for later frames."""
        side = self._lamp_side
        if self.lamp_maps is not None:
            width, height = self.lamp_maps.size
            if count <= (width//side)*(height//side):
                return width//side
            self._lamplit = self.lamp_maps = None
            self._lamp_resources.close()
            # On growth only, let the driver retire the old depth storage
            # before allocating the larger atlas.
            self.ctx.finish()
        columns = min(count, ROW)
        size = columns*side, ((count+columns-1)//columns)*side
        with ExitStack() as pending:
            depth = self._depth(size, resources=pending)
            self.lamp_target = self.ctx.framebuffer([], depth)
            pending.callback(self.lamp_target.release)
            self._lamp_resources.enter_context(pending.pop_all())
        self.lamp_maps = depth
        return columns

    def _draw_lamps(self, lamps, area, geometry, i):
        """What the lamps and the area light see. Returns the lamps to light this sample with, where
        each looked from, how to read its maps and how many samples had the same lamps before.

        A spotlight takes one map and any other lamp six. When a scene has more than fit, they take
        turns through the exposure, each time brighter by as much. Lamps past that cast no shadow."""
        shade, total = np.zeros((LAMPS+1, 4), float), self._subframes
        shade[:, 3] = -1
        none = ROW, 0, 1, 2
        if not i:
            self._turns = (None,)
        if geometry.sun is None or not (len(lamps) or area[3] > 0):
            return lamps, shade, none, i
        maps = np.where(lamps[:, 3, 3] >= .5, 1, 6)
        # A cone can widen past the one-map cutoff between subframes.
        layout = maps.tobytes(), area[3] > 0
        room = ROW*ROWS-6*(area[3] > 0)
        turns = max(1, total//4)
        # When every lamp contributes on every sample, let the brightest
        # ones keep the limited shadow slots as they fade up and down.
        # Multi-turn groups must stay stable for their exposure weights.
        if self._builtin_lighting and turns == 1 and 6*len(maps) > room and maps.sum() > room:
            layout += (lamps[:, 2, :3].max(axis=1).tobytes(),)
        if self._turns[0] != layout:
            sets, left = [[]], []
            power = lamps[:, 2, :3].max(axis=1)
            for k in np.argsort(-power, kind="stable"):
                if sum(maps[sets[-1]])+maps[k] > room:
                    if len(sets) == turns:
                        left.append(k)
                        continue
                    sets.append([])
                sets[-1].append(k)
            steady = []
            if self._builtin_lighting and len(sets) > 1:
                steady, sets = _steady_lamps(sets, maps, room, power)
            count = len(steady) + (len(lamps)-len(steady))/len(sets)
            work = 1.5*geometry.sizes[geometry.shades].sum()/3*max(1, count+(area[3] > 0))
            # Lamps that take turns do so many times, or blur would show the light of one turn beside that of the next.
            least = min(total, 4*len(sets)) if len(sets) > 1 else 1
            self._turns = layout, sets, left, int(np.clip(self._work/max(1., work), least, total)), steady
        _, sets, left, parts, steady = self._turns
        part = i*parts//total
        turn = part % len(sets)
        mine = steady + sorted(sets[turn])
        alike = [j for j in range(total) if j*parts//total % len(sets) == turn]
        share = total/len(alike)
        self._own = alike.index(i), len(alike)
        lamps, maps = lamps[mine+left].copy(), maps[mine]
        lamps[len(steady):len(mine), 2, :3] *= share
        # Each sample of a steady lamp needs a place of its own, whichever turn it falls in.
        look = alike.index(i)
        if steady:
            look += sum(j*parts//total % len(sets) < turn for j in range(total))
        # Each look comes from another point of the lamp. What lies between them is softened.
        looks = len(range(turn, parts, len(sets)))
        at = part//len(sets)
        rotating = _lamp_sample(at, looks)
        # A steady lamp and the area emitter have a map on every part,
        # even when the other lamps take turns. Do not repeat their samples.
        full = self._builtin_lighting and len(sets) > 1 and (bool(steady) or area[3] > 0)
        shared = _lamp_sample(part, parts) if full else rotating
        if full:
            # to.w is unused by the built-in lamp model. Keep the wider
            # filter for lamps sampled on only a subset of the parts.
            lamps[len(steady):len(mine), 1, 3] = 1/np.sqrt(looks)
        # Brightness and color affect lighting, not the depth maps. Keep
        # the full key for custom casters and return the current lamp colors.
        sources = lamps if self._custom else lamps[:len(mine), (0, 1, 3)]
        schedule = (part, parts, len(steady)) if full else None
        key = at, looks, schedule, len(mine), id(geometry), sources.tobytes(), area
        if self._lamplit is not None and self._lamplit[0] == key:
            return lamps, self._lamplit[1], self._lamplit[2], look
        lights, first = [], 0
        for k in (*range(len(mine)), *([LAMPS] if area[3] > 0 else [])):
            u, ball = shared if k < len(steady) or k == LAMPS else rotating
            if k == LAMPS:
                point, aim, size = np.array(area[:3])+ball*area[3], None, 6
                radius = area[3]
            else:
                radius = float(lamps[k, 0, 3])
                point = lamps[k, 0, :3]+(lamps[k, 1, :3]-lamps[k, 0, :3])*u+ball*radius
                # Keep the cone width in shader precision even for double-precision endpoints.
                aim, size = (lamps[k, 3].astype("f4", copy=False) if maps[k] == 1 else None), maps[k]
            shade[k] = *point, first
            lights.append((first, point.astype(float), aim, radius))
            first += size
        # Every face of a bulb has the same origin and far plane. Gather
        # eligible spheres once per pose and measure them once per light.
        spheres = geometry.spheres
        casters = spheres if geometry.shades.all() else spheres[geometry.shades]
        # Reuse contiguous coordinate vectors across lights instead of
        # building and reducing an N by 3 displacement matrix for each.
        x, y, z, radii = np.ascontiguousarray(casters.T)
        far, smallest = 1., .02
        for _, (px, py, pz), _, radius in lights:
            smallest = min(smallest, radius)
            distances = np.sqrt((x-px)**2 + (y-py)**2 + (z-pz)**2) + radii
            far = max(far, float(distances.max(initial=1)))
        far *= 1.01
        columns = self._lamp_atlas(first)
        # At the far plane a depth step costs roughly far² / (near * 2^24)
        # metres. Keep several steps within one texel, up to the old 2 cm clip.
        min_near = min(.02, max(.001, smallest, far * self._lamp_side * 2**-21))
        shades = columns, 1/np.sqrt(parts if full else looks), min_near, far
        self._lamplit = None
        ctx, side = self.ctx, self._lamp_side
        ctx.enable_only(gl.DEPTH_TEST)
        ctx.depth_func = "<"
        self.lamp_target.use()
        self.lamp_target.clear(depth=1)
        reach = spheres[:, 3]
        for start, point, aim, radius in lights:
            # A fixed 2 cm clip loses nearby blockers around tiny emitters.
            # Match lampSeen and keep ordinary lights at their original precision.
            near = min(.02, max(min_near, radius))
            # Keep the perspective depth offset separate from large world
            # translations. Older custom caster programs expect world points.
            origin = np.rint(point / 16) * 16 if "casterOrigin" in self.programs["caster"] else np.zeros(3)
            local = point - origin
            faces = _lamp_faces(spheres[:, :3]-point, aim)
            for j, (way, right, up, wide, deep, across) in enumerate(faces, start):
                inside = (deep > near-reach) & (across-wide*deep < reach*np.sqrt(1+wide*wide))
                # The atlas was cleared once above. Empty faces need no
                # viewport, projection or caster uniforms.
                if not (inside & geometry.shades).any():
                    continue
                light = np.zeros((4, 4))
                light[:3, :3] = right/wide, up/wide, way*(far+near)/(far-near)
                light[3, :3] = way
                light[:, 3] = -light[:, :3] @ local
                light[2, 3] -= 2*far*near/(far-near)
                ctx.viewport = side*(j % columns), side*(j//columns), side, side
                self._cast(geometry, geometry.shades, inside, light, origin=origin)
        self._lamplit = key, shade, shades
        return lamps, shade, shades, look

    def _draw(self, geometry, main, reflected, i, total, sky_key, before=None, original=False):
        ctx, programs = self.ctx, self.programs
        # With no surfaces, composition returns the sky unchanged. Draw it
        # straight into color, clearing depth for any subsequent air pass.
        sky_only = self._screen and not self._custom and not len(geometry.starts)
        if self._screen and not sky_only and self.camera_target is None:
            self._make_screen_targets()
        self.view_buffer.bind_to_uniform_block(0)
        ctx.enable_only(gl.DEPTH_TEST)
        ctx.depth_func = "<"
        self.shadow.use(0)
        self.slopes.use(1)
        if any(a is not None for a in (geometry.matter,geometry.city,geometry.grow)):
            from studio import matter
            rows = matter.palette((*matter.inner,*geometry.recipes))
            if rows!=getattr(self,"_rows",None):
                pixels,table = matter.layers(rows)
                # A border on every tile gives the same repeat through the last visible mip.
                w = int(np.ceil(np.sqrt(len(pixels))))
                blocks = np.pad(pixels,((0,w*w-len(pixels)),(32,32),(32,32),(0,0)),mode="wrap")
                sheet = blocks.reshape(w,w,320,320,4).transpose(0,2,1,3,4).copy()
                self._matter.close()
                self._pieces = ctx.texture((320*w,320*w),4,sheet)
                self._matter.callback(self._pieces.release)
                self._pieces.build_mipmaps(max_level=6)
                self._curves = ctx.texture((64,len(table)),4,table,dtype="f4")
                self._matter.callback(self._curves.release)
                self._rows = rows
            self._pieces.use(UNITS["pieces"])
            self._curves.use(UNITS["curves"])
        (self.dummy if self.tint_target is None else self.tint).use(UNITS["tintMap"])
        if self.lamp_maps is not None:
            self.lamp_maps.use(UNITS["lampMap"])
        if geometry.palette_keys:
            self._palette.bind_to_uniform_block(PALETTE_AT)
        light, smoky = geometry.light, geometry.smoky
        behind = ~geometry.glass & ~light & ~smoky

        nat_on = main[-2,2] > 0
        sky_name = "sky nature" if nat_on else "sky"
        if nat_on and sky_name not in programs:
            self.vaos[sky_name] = self._keep(ctx.vertex_array(self._program(sky_name, "sky.vert" if self._sky_last else "screen.vert", "sky.frag"), []))
        sky_vao = self.vaos[sky_name] if nat_on else self.empty
        if self._ray:
            self.sky_panorama.use(15)

        def draw_view(target, size, values, mirror, chosen, *, seen=0, fresh=True, name="surface"):
            if nat_on and name in ("surface", "surface glass"):
                name = name + " nature"
            target.use()
            self.view_buffer.write(values.tobytes())
            for k, prog in programs.items():
                if k.startswith(("sky", "surface")):
                    _set(prog, "targetSize", size)
                    _set(prog, "seen", seen)
                    _set(prog, "shining", 0)
            if fresh:
                target.clear(0, 0, 0, 0, depth=1)
                if not self._sky_last:
                    ctx.disable(gl.DEPTH_TEST)
                    sky_vao.render(vertices=3)
            ctx.enable(gl.DEPTH_TEST)
            mirror.use(2)
            for pk in ("surface paint", "surface paint nature"):
                if pk in programs:
                    # The planar mirror always has one sample per pixel.
                    _set(programs[pk], "coverage_", self._samples if target is self.camera_target else 1)
            self._render(name, geometry, chosen)
            if fresh and self._sky_last:
                # Shade the sky only where no surface wrote depth. Keep custom
                # skies in their original pass so hooks still see the same z.
                ctx.depth_func = "=="
                sky_vao.render(vertices=3)
                ctx.depth_func = "<"

        def mix_puffs(target, size, values, mirror, name="surface"):
            """Smoke comes over what is solid and mixes itself with it. It hides nothing from depth."""
            if not smoky.any():
                return
            if nat_on:
                name += " nature"
            target.use()
            self.view_buffer.write(values.tobytes())
            self.view_buffer.bind_to_uniform_block(0)
            for k, prog in programs.items():
                if k.startswith("surface"):
                    _set(prog, "targetSize", size)
                    _set(prog, "seen", 0)
                    _set(prog, "shining", 0)
            mirror.use(2)
            ctx.enable_only(gl.DEPTH_TEST | gl.BLEND)
            ctx.blend_func = gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA, gl.ZERO, gl.ONE
            target.depth_mask = False
            self._render(name, geometry, smoky)
            target.depth_mask = True
            ctx.enable_only(gl.DEPTH_TEST)

        def shine(target, size, values, mirror):
            """Light comes last, once everything that can stand in its way has."""
            if not light.any():
                return
            name = "surface glass" if self._screen else "surface"
            target.use()
            self.view_buffer.write(values.tobytes())
            self.view_buffer.bind_to_uniform_block(0)
            variants = [k for k in programs if k.startswith("surface") and k.endswith(name[len("surface"):])]
            for k in variants:
                _set(programs[k], "targetSize", size)
                _set(programs[k], "seen", 0)
                _set(programs[k], "shining", 1)
            mirror.use(2)
            ctx.enable_only(gl.DEPTH_TEST | gl.BLEND)
            ctx.blend_func = gl.ONE, gl.ONE, gl.ZERO, gl.ONE
            target.depth_mask = False
            self._render(name, geometry, light)
            target.depth_mask = True
            ctx.enable_only(gl.DEPTH_TEST)
            for k in variants:
                _set(programs[k], "shining", 0)

        panels = self._panels
        if len(panels) or self._panelled:
            for k, prog in programs.items():
                if not k.startswith("sky"):  # it paints them
                    _set(prog, "panelled", float(len(panels) > 0))
            for k in {"sky", sky_name}:
                _set(programs[k], "panelCount", len(panels) // 3)
                if len(panels):
                    _set(programs[k], "panels", [tuple(p) for p in np.vstack((panels, np.zeros((48-len(panels), 4))))])
            self._panelled = len(panels) > 0
        # Trace a missed reflection into one panorama. Drawing every orbit inside every
        # glass ray exceeds the shader budget of some OpenGL drivers.
        panorama = self._screen or main[-1,0]>0 or self._panelled

        def surround():
            if not hasattr(self,"sky_target"): self._panorama()
            self._sky_key = None
            self.sky_target.use()
            _set(programs["sky"], "targetSize", self.sky_panorama.size)
            _set(programs["sky"], "panorama", 1)
            self.view_buffer.write(main.tobytes())
            ctx.disable(gl.DEPTH_TEST)
            self.empty.render(vertices=3)
            _set(programs["sky"], "panorama", 0)
            self.sky_panorama.build_mipmaps()
            self._sky_key = sky_key

        around = panorama and not sky_only and (sky_key is None or self._sky_key != sky_key)
        if around and self._panelled:
            # What stands before an eye mirrors the panels as well.
            surround()
            self.sky_panorama.use(15)
            around = False
        if geometry.eyes:
            pictures, target = self._eye_target()
            if before is not None:
                # No eye may look at this picture while it is drawn.
                self._eye_uniforms(None)
                _set(programs[sky_name], "panorama", 2 if self._panelled else 0)
                draw_view(target, (EYE_SIDE, EYE_SIDE), before, self.dummy, behind & ~light & ~smoky)
                _set(programs[sky_name], "panorama", 0)
                for picture in pictures:
                    picture.build_mipmaps()
                self._before = before
            for picture, unit in zip(pictures, EYE_UNITS.values()):
                picture.use(unit)
            self._eye_uniforms(self._before if hasattr(self, "_before") else None)
        if around:
            surround()
        (self.sky_panorama if panorama and not sky_only else self.dummy).use(15)
        mirrored = self.dummy
        if reflected is not None and not sky_only:
            texture, target = self._mirror_target()
            draw_view(target, texture.size, reflected, self.dummy, ~light & ~smoky)
            mix_puffs(target, texture.size, reflected, self.dummy)
            shine(target, texture.size, reflected, self.dummy)
            texture.build_mipmaps()
            mirrored = texture
        # The screen-space passes find what opaque metal and mirrors show. Glass always looks at the picture without it.
        glass, shiny = geometry.glass, geometry.shiny & (not self._screen and not original)
        name, target = ("surface glass", self.color_target) if self._screen else ("surface", self.camera_target)
        # Smoke, the bulb of a lamp and whatever else rays pass by comes after the picture that metal looks at, but shows through glass.
        apart = behind & geometry.untraced & shiny.any()
        draw_view(self.color_target if sky_only else self.camera_target, self._size, main, mirrored, behind & ~apart)
        if self._screen and not sky_only:
            ctx.disable(gl.DEPTH_TEST)
            # Reconstruct and trace in the same local frame. Adding the
            # world origin and then subtracting it loses short ray offsets.
            screen_view = self.view_buffer
            if main[AT.origin, :3].any() and not self._ray:  # the triangles are in the world
                if self._screen_view is None:
                    self._screen_view = self._keep(ctx.buffer(reserve=VIEW_VECTORS * 16))
                local = main.copy()
                local[:8] = main[AT.camera:AT.eye]
                local[12] = main[AT.eye]
                local[AT.origin, :3] = 0
                screen_view = self._screen_view
                screen_view.write(local.tobytes())
            screen_view.bind_to_uniform_block(1)
            self._screen_passes()
            if len(geometry.sizes) and i + 1 == total:
                # Studio reads this to warn when lighting passes had no geometry.
                self._device["ray_pass_frames"] += 1
        for looking in (shiny, glass):
            if not looking.any():
                continue
            # Resolve the color and depth so far before measuring glass.
            # Both glass thickness and the later refraction use this depth.
            picture, depth, seen, _ = self._seen_target()
            ctx.copy_framebuffer(seen, target)
            depth.use(UNITS["depthMap"])
            if looking is glass:
                # Glass shows what is behind it, smoke too.
                mix_puffs(seen, self._size, main, mirrored, name)
                if not hasattr(self, "thick_target"):
                    self.thick = self._keep(ctx.texture(self._size, 2, dtype="f4"))
                    self.thick_target = self._keep(ctx.framebuffer([self.thick]))
                if geometry.glass_levels != 0:
                    self._glass_depth(depth)
                self.thick_target.use()
                self.thick_target.clear()
                depth.use(UNITS["depthMap"])
                self.view_buffer.write(main.tobytes())
                ctx.enable_only(gl.BLEND)
                ctx.blend_func = gl.ONE, gl.ONE
                self._render("thick", geometry, glass)
                ctx.enable_only(gl.DEPTH_TEST)
                self.thick.use(UNITS["thickMap"])
            self._mipmaps(picture, geometry.picture_levels if looking is glass else None)
            picture.filter = gl.LINEAR_MIPMAP_LINEAR, gl.LINEAR
            picture.use(UNITS["litMap"])
            ctx.depth_func = "<="
            draw_view(target, self._size, main, mirrored, looking, seen=1, fresh=False, name=name)
            ctx.depth_func = "<"
            if looking is shiny and apart.any():
                draw_view(target, self._size, main, mirrored, apart, fresh=False)
        if not sky_only:
            mix_puffs(target, self._size, main, mirrored, name)
        shine(self.color_target if sky_only else target, self._size, main, mirrored)
        exposure, adapts = main[18,3], self._film and main[-1,0] and main[-6,3]>0
        if self.resolved is not None:
            resolve = self.resolved
            if adapts and i in (0, total-1):
                if self._meter is None:
                    self._meter = self._keep(ctx.framebuffer([self.color], self._depth(self._size)))
                resolve = self._meter
            ctx.copy_framebuffer(resolve, self.camera_target)
        ctx.disable(gl.DEPTH_TEST)
        image = self.color
        if self._needs_air(main):
            if not self._builtin_air:
                # A supplied air pass may discard fragments. Preserve the
                # original picture underneath it in that case.
                picture, _, target, finished = self._seen_target()
                ctx.copy_framebuffer(target, finished)
            else:
                picture = self.color
                image, finished = self._air_target()
            air_name = "air nature" if nat_on else "air"
            if air_name not in programs:
                self.vaos[air_name] = self._keep(ctx.vertex_array(self._program(air_name, *EXTRA["air"]), []))
            picture.use(UNITS["litMap"])
            self.depth.use(UNITS["depthMap"])
            finished.use()
            self.vaos[air_name].render(vertices=3)
        # The first look of a picture says how bright white is while the looks are averaged, and their mean how bright it ends up.
        if i == 0:
            self._averaged_at = exposure*self._exposed(image) if adapts else exposure
        if adapts:
            main[18,3] = self._averaged_at
            self.view_buffer.write(main.tobytes())
        light = image
        if "integrate" in programs:
            self.mean_target.use()
            # The first built-in sample covers the whole target. Later
            # samples add to it. A custom shader may discard fragments.
            if i == 0 and not self._builtin_finish:
                self.mean_target.clear(0, 0, 0, 0)
            if i or not self._builtin_finish:
                ctx.enable(gl.BLEND)
                ctx.blend_func = gl.ONE, gl.ONE
            image.use(3)
            if self.resolved is not None:
                self.msaa.use(5)
            self.vaos["integrate"].render(vertices=3)
            ctx.disable(gl.BLEND)
            image, light = self.mean, self.light
        if i + 1 < total:
            return None
        _set(programs["post"], "averagedAt", self._averaged_at)
        if adapts and light is not image:
            main[18,3] = exposure*self._exposed(light)
        if self._upscale:
            self.upscaled_target.use()
            image.use(3)
            self.vaos["upscale"].render(vertices=3)
            image = self.upscaled
            main[17, :2] = self._output_size
            self.view_buffer.write(main.tobytes())
        if hasattr(self, "glow"):
            self.glow_target.use()
            light.use(3)
            self.vaos["highlights"].render(vertices=3)
            self.glow.filter = gl.LINEAR_MIPMAP_LINEAR, gl.LINEAR
            self._mipmaps(self.glow)
        # Film adds the highlights at every size. Without it the finish gathers the light round a pixel itself.
        (light if not self._film else self.glow if hasattr(self, "glow") else self.dummy).use(4)
        self.output.use()
        image.use(3)
        self.post_vao.render(vertices=3)
        pixels = np.empty((self.height, self.width, 3), {"f1": np.uint8, "f2": np.float16, "u2": np.uint16}[self._output_type])
        before = self.ctx.error                    # what was left from earlier says nothing about this read, unless memory ran out
        self.output.read_into(pixels, components=3, alignment=1, dtype=self._output_type)
        # A read that OpenGL refuses leaves in `pixels` whatever lay in that memory before, and says so only here.
        if (error := before if "MEMORY" in before else self.ctx.error) != "GL_NO_ERROR":
            raise RuntimeError(f"OpenGL could not draw this frame ({error}). Try a smaller size, or another device as LINUX.md says")
        # A custom post pass can depend on native gl_FragCoord or ndc.
        if not self._builtin_finish:
            _flip_rows(pixels)
        return pixels

    def _filter_pass(self, name):
        """Smooth one noisy term along its surfaces in two steps, through a second texture and back."""
        program = self.programs["wavelet"]
        mode = ("ao", "ssr", "gi").index(name)
        _set(program, "mode", mode)
        source = (self.occlusion, self.reflections, self.bounce)[mode]
        back = self.screen_targets[name]
        for step, image, target in ((1, source, self.wavelet_target), (2, self.wavelet, back)):
            _set(program, "stepSize", step)
            image.use(FILTER_UNIT)
            target.use()
            if target is back and name == "ao":
                target.color_mask = (True,)*4, (False,)*4  # the contact shadow stays
            self.vaos["wavelet"].render(vertices=3)
            if target is back and name == "ao":
                target.color_mask = (True,)*4, (True,)*4

    def _exposed(self, image):
        """How far the eye opens for a picture."""
        pixels = np.frombuffer(image.read(), image.dtype).reshape(self.height,self.width,4)
        x,y = ((np.arange(n)+.5)*size//n for n,size in ((384,self.width),(216,self.height)))
        luma = pixels[y.astype(int)[:,None],x.astype(int),:3] @ [.2126,.7152,.0722]
        weight = np.exp2(-15*((x/self.width-.5)**2+(y[:,None]/self.height-.46)**2))
        surface = self._meter.depth_attachment if self.depth.samples else self.depth
        depth = np.frombuffer(surface.read(), "f4").reshape(self.height,self.width)
        weight[depth[y.astype(int)[:,None],x.astype(int)] >= 1] *= .06
        mean = np.average(np.log2(luma.clip(.001,2)),weights=weight)
        return np.exp2(np.clip(.61*(np.log2(.15)-mean),-1.55,3.1))

    def _screen_passes(self):
        for unit_, t in ((5, self.depth), (6, self.direct), (7, self.ambient), (8, self.normals),
                         (9, self.material), (10, self.mirror_term), (4, self.hook), (3, self.lean),
                         (11, self.occlusion), (12, self.reflections), (13, self.bounce or self.dummy),
                         (15, self.sky_panorama), (CONTACT_UNIT, self.contact or self.dummy)):
            t.use(unit_)
        steps = [name for name in SCREEN if name in self.screen_targets]
        if self._gi_bounces == 2 and not self._ray:
            # Light the surfaces with the first bounce before collecting the second.
            steps = ["light", "ao", "gi", "relight", "ssr", "gi", "compose"]
        for step in steps:
            name = "light" if step == "relight" else step
            if name == "light":
                _set(self.programs[name], "useIndirect", int(step == "relight"))
            self.screen_targets[name].use()
            self.vaos[name].render(vertices=3)
            if name == "light":
                self._mipmaps(self.lit)
                self.lean.use(3)  # the area filter uses this unit
                self.lit.use(14)
            elif self._wavelet and name != "compose":
                self._filter_pass(name)
            if self._ray:
                # NVIDIA's driver stops waiting for the picture after some ten
                # seconds of queued work and returns nothing, without an error.
                self.ctx.finish()
