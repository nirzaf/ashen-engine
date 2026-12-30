"""Bounded, shot-stable refinement of Studio primitives before Metal upload."""
from copy import copy
from functools import lru_cache
import math
import os

import numpy as np
from ashen_core import Mesh
from .sculpt import triangle_count
from .threads import together
from . import ways
from .world import grid, settle


def rounded_box(scale, steps):
    # Each face owns half of the neighbouring bevels. Project its border
    # onto a sphere swept around a smaller box. Adjacent patch seams match.
    size = np.asarray(scale)
    radius = .045 * min(size)
    core = size * .5 - radius
    edge = np.linspace(0., 1., steps+1)
    axis = np.r_[-edge[::-1], edge]
    sign = np.repeat([-1., 1.], steps+1)
    patches = []
    for k in range(3):
        i, j = (k+1)%3, (k+2)%3
        for side in (-1, 1):
            n = np.empty((len(axis), len(axis), 3))
            c = np.empty_like(n)
            n[...,k], n[...,i], n[...,j] = side, side*axis, axis[:,None]
            c[...,k], c[...,i], c[...,j] = side, side*sign, sign[:,None]
            n /= np.linalg.norm(n, axis=2, keepdims=True)
            # Invert the instance scale here so the fillet is circular in
            # world space. The renderer applies inverse transpose to normals.
            patches.append(grid((c*core+radius*n)/size + (0,0,.5), n*size))
    mesh = Mesh(np.vstack([g.positions for g in patches]), np.vstack([g.normals for g in patches]))
    mesh.bevel = True
    return mesh


def smooth_drum(scale, sides, steps):
    size = np.asarray(scale)
    radius = .065 * min(size)
    # Quarter-circle rims, straight wall and separate flat caps. For an
    # elliptical section, the outward XY normal differs from the radius.
    phi = np.arange(sides+1) * (math.tau/sides)
    circle = np.stack((np.cos(phi), np.sin(phi)), axis=-1)
    out = circle / size[:2]
    out /= np.linalg.norm(out, axis=1, keepdims=True)
    # Inset ellipse keeps even very thin oval caps convex.
    inner = circle * (size[:2]*.5-radius)
    a = np.linspace(0., math.pi*.5, steps+1)
    angle = np.r_[a-math.pi*.5, a]
    n = np.empty((len(angle), sides+1, 3))
    n[...,:2] = np.cos(angle)[:,None,None]*out
    n[...,2] = np.sin(angle)[:,None]
    p = n * radius
    p[...,:2] += inner
    p[...,2] += np.repeat([radius, size[2]-radius], steps+1)[:,None]
    wall = grid(p/size, n*size)
    caps = []
    for z in (0, 1):
        cap = np.zeros((sides, 3, 3))
        cap[...,2] = z
        rim = inner / size[:2]
        if not z:
            rim = rim[::-1]
        cap[:,1,:2], cap[:,2,:2] = rim[:-1], rim[1:]
        caps.append(cap.reshape(-1,3))
    return Mesh(np.vstack([wall.positions, *caps]),
                np.vstack([wall.normals, np.tile((0,0,-1), (3*sides,1)),
                           np.tile((0,0,1), (3*sides,1))]))


@lru_cache(maxsize=32)
def surface(kind, tube, scale, sides, steps):
    if kind == "box":
        return rounded_box(scale, steps)
    if kind == "cylinder":
        return smooth_drum(scale, sides, steps)
    lon = np.linspace(0., math.tau, sides+1)
    lat = (np.linspace(-math.pi/2, math.pi/2, steps+1) if kind=="sphere"
           else np.linspace(0., math.tau, steps+1))
    a, b = np.meshgrid(lon, lat)
    n = np.stack([np.cos(b)*np.cos(a), np.cos(b)*np.sin(a), np.sin(b)], axis=-1)
    if kind == "sphere":
        return grid(n, n)
    p = n*tube
    p[...,0] += np.cos(a)
    p[...,1] += np.sin(a)
    return grid(p, n)


def extent(data, key, height):
    # Bound the entire motion with keyframe ranges, including between keys.
    # A close approach anywhere in the take selects detail for every frame.
    tracks = data.get("tracks", {})
    def values(name, default):
        return np.asarray([v for _, v in tracks[name]] if name in tracks else [default])
    item = data["objects"][key]
    prefix = "objects."+key+"."
    camera = data["camera"]
    eye = values("camera.eye", camera["eye"])
    if "flight_eyes" in data:
        eye = np.vstack((eye, data["flight_eyes"]))
    pos = values(prefix+"position", item.get("position", (0,0,0)))
    low, high = pos.min(0), pos.max(0)
    size = values(prefix+"scale", item.get("scale", (1,1,1))).max(0)
    if key in data.get("layout", {}):                                      # every copy by its own distance
        from .scene import pose
        low, high, size = ways.reaches(data, key, pose)
    gap = np.maximum(0, np.maximum(eye.min(0)-high, low-eye.max(0)))
    fov = values("camera.fov", camera.get("fov",45)).min()
    for name,view in data.get("views",{}).items():
        eye = np.vstack((eye,values(f"views.{name}.eye",view["eye"])))
        fov = min(fov,values(f"views.{name}.fov",view.get("fov",45)).min())
    if data.get("views"):
        gap = np.maximum(0,np.maximum(eye.min(0)-high,low-eye.max(0)))
    radius = max(size)
    if item["shape"] == "cylinder":
        radius = max(size[:2])*.5
    focal = height*.5/math.tan(math.radians(fov*.5))
    return focal*radius/np.maximum(np.minimum(.01, radius), np.linalg.norm(gap, axis=-1)-radius)


def segments(pixels):
    # Approximate chord error R*pi^2/(2*N^2) below 0.12 px, within limits.
    return min(256, max(48, 8*math.ceil(math.sqrt(42*pixels)/8)))


def level(kind, tube, pixels):
    """How finely a shape is cut for its size on screen."""
    count = segments(pixels)
    if kind == "box":
        return 0, 2 if pixels < 120 else 3 if pixels < 500 else 5
    if kind == "cylinder":
        return max(80, count), 2 if pixels < 120 else 3 if pixels < 500 else 5
    if kind == "sphere":
        return max(80, count), max(80, count)//2
    return max(144, count), min(64, max(16, 4*math.ceil(math.sqrt(42*pixels*tube)/4)))


def cost(kind, count, steps):
    """The triangles of a shape cut this finely."""
    return (12*(2*steps+1)**2 if kind=="box" else
            4*count*(steps+1) if kind=="cylinder" else 2*count*steps)


@lru_cache(maxsize=8)
def raised(mesh,code,size,up,eye,reach):
    """Cut both sides of an edge together. Leave fine slopes to the normal map."""
    from .grow import divide
    from .matter import recipes,displacement
    from .sculpt import norm
    d,cap,_ = recipes[code]
    p = mesh.positions*size
    eye = np.array(eye)
    if np.linalg.norm(np.maximum(0,np.maximum(p.min(0)-eye,eye-p.max(0))))>reach: return mesh
    fine = min(.005, .06*max(size))                    # a whole small face still needs room for relief
    def pitch(mid):
        r = np.linalg.norm(mid-eye,axis=2)/reach
        return np.maximum(fine,reach*(.007*r+.097*r**3))
    tri = np.column_stack((p,mesh.normals/size))
    q = divide(tri[getattr(mesh,"corners",slice(None))].reshape(-1,3,6),pitch)
    p,n = q[:,:3].copy(),norm(q[:,3:])
    fade = np.clip(1-np.linalg.norm(p-eye,axis=1)/reach,0,1)
    mask = fade>0
    v = p[mask]
    # The three sides pass into each other as the shader blends them. Picking one for each corner leaves a row of teeth.
    lean = np.abs(n[mask])
    weight = np.maximum(0,lean-.52*lean.max(1,keepdims=True))
    sides = [(weight[:,k]/weight.sum(1),v[:,axes]) for k,axes in enumerate(([1,2],[0,2],[0,1]))]
    if isinstance(d["piece"],str) and "." in d["piece"] and np.allclose(norm(mesh.positions),norm(mesh.normals),atol=.0001):
        sides = [(np.ones(len(v)),v[:,[0,2]]*(1.45/(1+abs(v[:,1])/np.linalg.norm(v,axis=1)))[:,None])]
    def height(law):
        total = np.zeros(len(v))
        for share,uv in sides:
            some = share>0
            if some.any(): total[some] += share[some]*displacement(law,uv[some])
        return total
    h = height(d)
    if cap:
        share = np.clip((n[mask]@up-.37)*3,0,1)
        h += share*(.014+height(recipes[cap][0])-h)
    p[mask] += n[mask]*(np.clip(h,-.06*min(size),.06*min(size))*np.minimum(1,2*fade[mask]))[:,None]
    result = Mesh(p/size,n*size)
    result.flat = (q[:,:3]/size).astype("f4")
    return settle(result)


def far_hair(asked):
    """ASHEN_HAIR_COARSER as (how much, from which dot in metres), or None. "1.5" asks for half as much again of a
    strand part in one dot from 1.2 mm a dot on, where a head is about as large as from the waist up in a Full HD
    picture; "2,2.5" for twice as much from 2.5 mm on. Nearer, strands stay as they are."""
    if not asked:
        return None
    try:
        much, start, *more = (*map(float, asked.split(",")), *([1.2] if "," not in asked else []))
    except ValueError:
        more = [None]
    if more or not (1 <= much < 100 and 0 < start < 1000):
        raise ValueError('ASHEN_HAIR_COARSER is "how much" or "how much,from how many mm a dot", how much at least 1')
    return much, start*.001


class Refinement:
    CROWD = 250000                                  # triangles that finer cuts may add to one swarm. Ray tracing slows with each

    def __init__(self, data, height):
        self.objects = data.get("objects")
        self.radii = {} if not self.objects else {
            key: extent(data,key,height) for key,item in self.objects.items()
            if item["shape"] in ("ring","cylinder","sphere","box")}
        # Arbitrary Python animation has no enumerable camera tracks. Use
        # the target size for a stable detail level without running it ahead.
        self.height = height
        self.coarser = far_hair(os.environ.get("ASHEN_HAIR_COARSER"))
        # Copies near the camera are cut finer than those far away.
        self.levels = {}
        for key, pixels in self.radii.items():
            if np.size(pixels) > 1:
                item, groups = self.objects[key], {}
                for i in np.argsort(-pixels, kind="stable"):
                    groups.setdefault(level(item["shape"], item.get("tube",.035), pixels[i]), []).append(int(i))
                self.levels[key] = [(cut, np.sort(some)) for cut, some in groups.items()]

    def apply(self, scene, names):
        original = sum(triangle_count(obj.mesh) for obj in scene.objects)
        remaining = max(0, 750000-original)
        refined = limited = 0
        many = lambda obj: getattr(obj, "count", 1)                             # the receipt counts every copy
        base = sum(triangle_count(obj.mesh)*many(obj) for obj in scene.objects)
        for place, (key, obj) in enumerate(zip(names if self.objects else range(len(scene.objects)), list(scene.objects))):
            if self.objects:
                item = self.objects[key]
                kind, tube = item["shape"], item.get("tube",.035)
            else:
                kind, tube = getattr(obj,"studio_primitive",(None,None))
            if getattr(obj,"in_pieces",False) or kind not in ("ring","cylinder","sphere","box") or not many(obj):
                continue
            scale, crowd = (), getattr(obj,"covered",False) or not self.objects and hasattr(obj, "records")
            if kind in ("box","cylinder"):
                size = np.linalg.norm(obj.transform, axis=0)
                scale = tuple(np.round(size/size.min(), 7))
                if crowd:                                                      # one cut has to suit them all
                    size = np.linalg.norm(obj.records[:,:12].reshape(-1,3,4)[:,:,:3], axis=1)
                    scale = tuple(np.round(np.median(size/size.min(1, keepdims=True), axis=0), 2))
            if crowd:
                # The finest cut that many copies can bear, by their number alone so that it holds for the whole shot.
                cuts = [level(kind, tube, self.height*.45), level(kind, tube, 0), *{"box":[(0,1)], "cylinder":[(48,1)]}.get(kind, ())]
                fits = [c for c in cuts if (cost(kind, *c)-triangle_count(obj.mesh))*many(obj) <= self.CROWD]
                if not fits:
                    limited += many(obj)
                    continue
                cuts = [(fits[0], obj)]
            elif key not in self.levels:
                cuts = [(level(kind, tube, float(np.max(self.radii.get(key, self.height*.45)))), obj)]
            else:
                cuts = [(cut, obj.subset(some)) for cut, some in self.levels[key]] if len(self.levels[key]) > 1 else [(self.levels[key][0][0], obj)]
                scene.objects[place] = cuts[0][1]
                scene.objects += [part for _, part in cuts[1:]]
            for (count, steps), obj in cuts:
                done, spent = self.cut(obj, kind, tube, scale, count, steps, remaining, many(obj))
                refined, limited, remaining = refined+done*many(obj), limited+(not done)*many(obj), remaining-spent
        return dict(base_triangles=base, refined=refined, budget_limited=limited)

    def nearest(self, obj, across, depth):
        """How much of the nearest of an object one dot of the picture holds, at its own size."""
        box = np.stack(obj.mesh.ends)[[[0,0,0],[0,0,1],[0,1,0],[0,1,1],[1,0,0],[1,0,1],[1,1,0],[1,1,1]],[0,1,2]]
        M = obj.records[:,:12].reshape(-1,3,4) if hasattr(obj, "records") else np.column_stack((obj.transform, obj.position))[None]
        near = ((box @ M[:,:,:3].transpose(0,2,1)+M[:,None,:,3]) @ depth[:3]+depth[3]).min(1)
        return float((np.maximum(near, 0)/np.linalg.norm(M[:,:,:3], axis=1).max(1)).min(initial=np.inf)/across)

    def strand_dot(self, dot):
        """The dot a strand part is made for. ASHEN_HAIR_COARSER takes a larger one far off, growing without a step."""
        if not self.coarser:
            return dot
        much, start = self.coarser
        w = min(max((dot/start-1)/.4, 0), 1)
        return dot*(1+(much-1)*w*w*(3-2*w))

    def finest(self, views):
        """The finest dot every strand part needs in any of some views, each a scene and its camera, by its place
        in the list. A shot that is looked through so keeps the same strands all the way, and they never jump."""
        out = {}
        for scene, camera in views:
            m = camera.matrix(1.)
            across = np.linalg.norm(m[1, :3])*self.height/2
            for k, obj in enumerate(scene.objects):
                if getattr(obj.mesh, "alive", 0) == 11 and hasattr(obj.mesh, "seen"):
                    out[k] = min(out.get(k, np.inf), self.nearest(obj, across, m[3]))
        return out

    def seen(self, scene, camera, chosen, finest=None):
        """Sculptures in as many points as this camera can show. `chosen` keeps what was picked for one frame, so all its poses match.
        `finest` gives strand parts one dot for a whole shot, see Refinement.finest."""
        m = camera.matrix(1.)
        across, depth, ask = np.linalg.norm(m[1, :3])*self.height/2, m[3], {}
        for k, obj in enumerate(scene.objects):
            code = getattr(obj.material,"matter",0)
            if code and hasattr(obj.mesh,"normals") and not hasattr(obj,"records") and not hasattr(obj.mesh,"surface") and not getattr(obj,"floor",False) and not hasattr(obj.mesh,"wrap"):
                size = np.linalg.norm(obj.transform,axis=0)
                turn = obj.transform/size
                eye = (camera.eye-obj.position)@turn
                reach = 2**round(math.log2(across*.003))
                # A broad flat face cannot cut the sky until a second side comes within reach.
                if hasattr(obj.mesh,"bevel"):
                    if np.count_nonzero(abs(abs(eye-size*[0,0,.5])-size*.5)<reach)<2: continue
                focus = tuple(np.round(eye/(.25*reach))*(.25*reach))
                mesh = raised(obj.mesh,code-32,tuple(size),tuple(turn[2]),focus,reach)
                if mesh is not obj.mesh:
                    scene.objects[k] = copy(obj)
                    scene.objects[k].mesh = mesh
            if not hasattr(obj.mesh, "seen"):
                continue
            if k not in chosen:
                chosen[k] = self.nearest(obj, across, depth)
            dot = chosen[k]
            if getattr(obj.mesh,"alive",0)==11:
                if finest: dot = min(dot, finest.get(k, dot))
                dot = self.strand_dot(dot)
            # A ribbon covers several hairs at camera distance. Keep it about one pixel wide.
            strand = getattr(scene,"daylight",0) and getattr(obj.mesh,"alive",0)==11
            ask.setdefault(id(getattr(obj.mesh,"rest",obj.mesh)),[]).append((k,obj,dot*(4 if strand else 1)))
        # The parts of a sculpture side by side, poses of the same part one after another. Once laid out they are only looked up.
        new = any("made" not in vars(getattr(some[0][1].mesh,"rest",some[0][1].mesh)) for some in ask.values())
        for some in (together if new else map)(lambda some: [(k,obj,obj.mesh.seen(dot)) for k,obj,dot in some],ask.values()):
            for k,obj,mesh in some:
                if mesh is not obj.mesh:
                    scene.objects[k] = copy(obj)
                    scene.objects[k].mesh = mesh

    @staticmethod
    def cut(obj, kind, tube, scale, count, steps, remaining, many):
        """Give one object, or the copies of one, its finer mesh. Says whether it did and how many triangles that took."""
        # Reserve every remaining object's base cost. Avoid an allocation
        # if the requested level would exceed the scene triangle budget.
        extra = (cost(kind,count,steps)-len(obj.mesh.positions)//3)*many
        if extra > remaining:
            return False, 0
        obj.mesh = settle(surface(kind,tube,scale,count,steps))
        return True, extra
