"""Data-only shots. No evaluation of user code or paths."""
from copy import deepcopy
from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import product
import math
from weakref import WeakKeyDictionary
import numpy as np

from ashen_core import Scene, Sun, Material
from ashen_core.scene import Instance
from .focus import PARTS, Attention, lacks, part, point, sharp, split
from .schema import check, Problem
from .world import geometry, settle, Sparks
from . import dynamics, ways
from .pictures import MOVIES
from .sculpt import rotate, triangle_count
from .view import Camera


@dataclass(frozen=True)
class Surface(Material):
    emission: float = 0
    tag: float = 0
    transmission: float = 0
    brush: float = 0
    thickness: float = 0

    def __post_init__(self):
        super().__post_init__()
        if not (0<=self.transmission<=1 and 0<=self.brush<=1 and 0<=self.thickness<=.255):
            raise Problem("material","Use transmission and brush in 0..1, thickness in 0..0.255 metres")


def pictured(bright=1., life=1., takes=0.):
    """The finish of a picture that keeps its own light. How metallic it is says how much light runs along its streaks, and how
    rough how it takes a shadow, see `Place.takes`."""
    return Surface("#%02x%02x%02x" % ((round(255*bright),)*3), roughness=takes, metallic=min(1., life))


def sample(keys, t, smooth):
    if isinstance(keys, ways.Track):
        return keys.at(t)
    if t <= keys[0][0]:
        return keys[0][1]
    for (start, a), (end, b) in zip(keys, keys[1:]):
        if t <= end:
            f = (t-start)/(end-start)
            if smooth:
                f = f*f*(3-2*f)
            return (np.asarray(a)*(1-f) + np.asarray(b)*f).tolist()
    return keys[-1][1]


def glow(position, color="#ffd2a0", power=1, radius=.03, to=None, aim=None, spread=60, air=1):
    """Pack one lamp for the renderer: two ends of a capsule, its light, and the way it shines."""
    light = power*np.array(Surface(color).linear_rgb())
    middle = np.asarray(position,float) if to is None else (np.asarray(position,float)+to)/2
    way = (0,0,-1) if aim is None else np.asarray(aim,float)-middle
    way = np.asarray(way,float)/max(1e-9,np.linalg.norm(way))
    return ((*position,radius),(*(position if to is None else to),0),(*light,air),
            (*way,-1 if aim is None else np.cos(np.radians(spread)/2)))


@lru_cache(maxsize=None)
def _bulb(shape):
    return settle(geometry(dict(shape=shape)))


def bulb(position, color="#ffd2a0", power=1, radius=.03, to=None, **_):
    """The glowing thing itself: a mesh, its material, where it is and how it is turned."""
    a = np.asarray(position,float)
    along = np.asarray(position if to is None else to,float)-a
    long = float(np.linalg.norm(along))
    turn = np.eye(3)*radius
    if long > 1e-6:
        z = along/long
        x = np.cross([0,1,0] if abs(z[1]) < .9 else [1,0,0],z)
        x /= np.linalg.norm(x)
        turn = np.column_stack([2*x*radius,2*np.cross(z,x)*radius,along])
    return _bulb("cylinder" if long > 1e-6 else "sphere"),Surface(color,emission=min(12,.5+power)),a,turn


def pose(data, time):
    if not 0 <= time <= data["duration"]:
        raise Problem("at", f"Choose seconds from 0 to {data['duration']}")
    # Only copy the branches we animate. Large lists of actions and
    # speech keys belong to the immutable scene, not to a shutter sample.
    out = dict(data,light=dict(data.get("light",{})))
    if any(item.get("drop") for item in data["objects"].values()):
        out["objects"] = {k:dict(v) for k,v in data["objects"].items()}
    for name, keys in data.get("tracks", {}).items():
        dest,src = out,data
        *parts, field = data.get("split",{}).get(name) or name.split(".", 3 if ".shapes." in name else -1)      # a face shape may have dots in its name
        for key in parts:
            old = src.get(key,{})
            if key not in dest or dest[key] is old:
                dest[key] = dict(old)
            dest,src = dest[key],old
        dest[field] = sample(keys, time, data.get("ease") == "smooth")
    for name, keys in data.get("tracks", {}).items():                   # what goes by a way turns with it
        if isinstance(keys, ways.Track) and name.startswith(("objects.", "groups.")) and (turn := keys.both(time)[1]):
            group, key, _ = data.get("split",{}).get(name) or name.split(".")
            x, y, z = out[group][key].get("rotation", (0, 0, 0))
            out[group][key]["rotation"] = [x, y, z+turn]
    return out


def direction(value, path):
    length = np.linalg.norm(value)
    if length < 1e-7:
        raise Problem(path, "Direction must have nonzero length")
    return value / length


def axes(data):
    view = data["camera"]
    return (np.subtract(view["eye"], view["target"]),
            np.array(data["light"].get("direction", Sun.direction)))


def closest(way, a, b):
    """Where a way comes closest to zero between two moments."""
    for _ in range(24):
        times = np.linspace(a, b, 9)
        spots = np.array([way(t) for t in times])
        far = np.linalg.norm(spots, axis=1)
        k = int(far.argmin())
        if far[k] > np.linalg.norm(np.diff(spots, axis=0), axis=1).max():      # farther off than it goes from one look to the next
            break
        a, b = times[max(k-1, 0)], times[min(k+1, 8)]
    return spots[k]


def check_axes(data):
    # Each interval is a line segment even with smooth timing. Detect a
    # camera passing through its target between keys, before scheduling a film.
    names = ("camera.eye", "camera.target", "light.direction")
    tracks = {k: v for k, v in data.get("tracks", {}).items() if k in names}
    data = dict(data, objects={}, tracks=tracks)
    by_way = any(isinstance(v, ways.Track) for v in tracks.values())
    times = sorted({0, data["duration"], *(t for v in tracks.values() for t, _ in v)})
    ends = [axes(pose(data, t)) for t in times]
    for a, b, *pair in zip(times, times[1:], ends, ends[1:]):
        for i, (field, x, y) in enumerate(zip(("camera.eye", "light.direction"), *pair)):
            d = y-x
            if data.get("ease") == "smooth" and field == "camera.eye" and all(k in tracks for k in names[:2]):
                # Different key times give a cubic relative trajectory. Check
                # its stationary distances as well as both ends.
                samples = [axes(pose(data, a + f*(b-a)))[0] for f in (0, 1/3, 2/3, 1)]
                co = np.polynomial.polynomial.polyfit([0, 1/3, 2/3, 1], samples, 3)
                poly = sum(np.polynomial.Polynomial(c)**2 for c in co.T)
                near = min((np.polynomial.polynomial.polyval(r.real, co) for r in (0, 1, *poly.deriv().roots())
                            if np.isreal(r) and 0 <= r.real <= 1), key=np.linalg.norm)
            else:
                near = x + np.clip(-np.dot(x, d)/max(1e-20, np.dot(d, d)), 0, 1)*d
            if by_way and np.linalg.norm(near) < np.linalg.norm(d):              # a way bends between two looks, so go by the way itself
                near = closest(lambda t: axes(pose(data, t))[i], a, b)
            direction(near, "$." + field)


class Shot:
    def __init__(self, data, ready=None, apart=()):
        self.written, self.asking, self.spots, self.carriers, self.grips = data, [], {}, {}, {}
        self.data = data = check(data, self.where, apart)       # as it is drawn, with every group and copy laid out
        by_way = [v for v in data.get("tracks",{}).values() if isinstance(v,ways.Track)]
        if not by_way:
            self.check_views()
        self.meshes = {}
        self.sculptures = {}
        self.models = {}
        self.places = {}
        self.routes = {}
        self.triangles = 0
        cache, cost = {}, {}
        for key, item in data["objects"].items():
            before = self.triangles
            if item["shape"] == "person":
                from .person import Person, figure_triangles
                from .locomotion import plan_route
                route = plan_route(item.get("person",{}),f"objects.{key}.person")
                if route:
                    self.routes[key] = route
                figure = Person(item, data["materials"][item["material"]]["color"])
                self.meshes[key] = figure
                opts = item.get("person",{})
                self.triangles += figure_triangles(opts.get("cut","swept"),bool(opts.get("coat")),
                                                  bool(opts.get("locks")),bool(opts.get("load_kg")),
                                                  bool(opts.get("tailored")))
            elif item["shape"] == "figure":
                from .figures import load
                self.meshes[key] = load(item["figure"])
                self.meshes[key].mover.at(item.get("do"), 0)
            elif item["shape"] == "sculpture":
                from .sculpture import load
                self.sculptures[key] = (ready or {}).get(item["sculpture"]) or load(item["sculpture"])
                made = self.sculptures[key]
                self.meshes[key] = made.meshes[made.main]
                try:
                    poses = item.get("pose")
                    for q in poses if isinstance(poses,list) else [{"pose":poses}]:
                        made.at(0, item.get("do"), q["pose"], item.get("life"))
                except ValueError as e:
                    raise Problem(f"$.objects.{key}", str(e)) from None
            elif item["shape"] == "model":
                from .models import load
                if "model" not in item:
                    raise Problem(f"$.objects.{key}.model", "Name a model brought in with ./run.sh agent bring FILE.glb")
                made = self.models[key] = load(item["model"])
                self.meshes[key] = list(made.meshes.values())[0]
                try:
                    made.at(0, item.get("clip"), item.get("shapes"), item.get("pose"))
                except (ValueError, TypeError) as e:
                    raise Problem(f"$.objects.{key}", str(e)) from None
                for name in data.get("tracks",{}):                    # a face shape that moves has to be there as well
                    if name.startswith(f"objects.{key}.shapes."):
                        try:
                            made.at(0, "none", {name[len(f"objects.{key}.shapes."):]:0})
                        except ValueError as e:
                            raise Problem("$.tracks."+data.get("said",{}).get(name,name), str(e)) from None
            elif item["shape"] == "place":
                from .places import load
                made = self.places[key] = load(item["place"])
                try:
                    mine = made.parts(item.get("only"), item.get("without",()))
                except ValueError as e:
                    raise Problem(f"$.objects.{key}", str(e)) from None
                if not mine:
                    raise Problem(f"$.objects.{key}.without", "Leave something of it in")
                self.meshes[key] = made.solids[mine[0]["name"],"shut" if mine[0].get("eye") else ""]
            elif item["shape"] == "text":
                from .letters import FONT, face, solid
                try:
                    face(item.get("font",FONT))
                except ValueError as e:
                    raise Problem(f"$.objects.{key}.font", str(e)) from None
                try:
                    mesh = self.meshes[key] = solid(item["text"], **{k:item[k] for k in ("font","depth","bevel","align","spacing","line") if k in item})
                except ValueError as e:
                    raise Problem(f"$.objects.{key}", str(e)) from None
                self.triangles += triangle_count(mesh)
            elif item["shape"] == "picture":
                from .pictures import panel, playing
                look = data["materials"][item["material"]]
                try:
                    mesh = self.meshes[key] = panel(playing(item["picture"],0), **{k:item[k] for k in ("width","height","corner","depth") if k in item},
                                                    **{k:look[k] for k in ("roughness","metallic") if k in look})
                except ValueError as e:
                    raise Problem(f"$.objects.{key}", str(e)) from None
                self.triangles += triangle_count(mesh)
            else:
                signature = (item["shape"],item.get("seed"),item.get("count"),item.get("tube"),
                             repr(item.get("splashes")))
                if signature not in cache:
                    cache[signature] = settle(geometry(item))
                mesh = self.meshes[key] = cache[signature]
                self.triangles += len(mesh.normals)//3
            if self.triangles > 750000:
                raise Problem("$.objects." + key, "Reduce the scene to 750,000 triangles or fewer")
            cost[key] = self.triangles-before
        # A figure that walks and then turns stays where it walked to.
        turns = {k:data.get("tracks",{}).get(f"objects.{k}.rotation") for k in data["objects"]}
        self.headings = {k:(lambda t, keys=keys: sample(keys,t,data.get("ease")=="smooth")[2]) for k,keys in turns.items() if keys}
        brought = [m for k,m in self.meshes.items() if data["objects"][k]["shape"]=="figure"]
        self.coarse = sum(len(m.skins[0]["f"]) for m in brought)>4000000
        self.triangles += sum(len(m.skins[self.coarse]["f"]) for m in brought)
        self.triangles += sum(m.triangles for m in self.sculptures.values())+sum(m.triangles for m in self.models.values())+sum(m.triangles for m in self.places.values())
        for key in data.get("layout",{}).keys() & cost.keys():
            made = self.sculptures.get(key) or self.models.get(key)
            many = np.prod([len(link[0]) for link in data["layout"][key] if isinstance(link,tuple)], dtype=int)
            self.triangles += int(many-1)*(made.triangles if made else len(self.meshes[key].skins[self.coarse]["f"]) if data["objects"][key]["shape"]=="figure" else cost[key])
        self.drops = dynamics.prepare(data,self.meshes)
        if by_way:
            for keys in by_way:
                keys.fill()
            self.check_views()
        moving = any(made.bones and (data["objects"][k].get("do") or isinstance(data["objects"][k].get("pose"),list) or data["objects"][k].get("life",made.living))
                     for k,made in self.sculptures.items()) or any(
                         made.moving and data["objects"][k].get("clip") != "none" for k,made in self.models.items())
        moving = moving or any(made.moving and data["objects"][k].get("life",1) for k,made in self.places.items())
        moving = moving or any(made.bones for made in self.sculptures.values()) and (any(data.get("light",{}).get("wind",())) or "light.wind" in data.get("tracks",{}))
        self.static = (not self.drops and not moving and all(item["shape"] not in ("person","figure","sparks",*dynamics.SHAPES) and not str(item.get("picture","")).lower().endswith(MOVIES)
                       for item in data["objects"].values()) and not any(
                       key.startswith(("objects.","groups.","materials.","light.direction","lamps.")) for key in data.get("tracks",{})))
        self.has_focus = (any(view.get("focus") for view in [data["camera"],*data.get("views",{}).values()])
                          or any(k.endswith(".focus") for k in data.get("tracks",{})))
        words = {path:view["focus"] for path,view in [("camera",data["camera"]),*((f"views.{k}",v) for k,v in data.get("views",{}).items())] if isinstance(view.get("focus"),str)}
        self.soft = bool(words) and not any(k.endswith(".focus") for k in data.get("tracks",{}))      # the lens opens as far as looks right
        if words:
            self.attention = Attention(data)
            scene, camera = self.frame(0)
            for path,word in words.items():
                sharp(self,scene,camera,word,0,f"$.{path}.focus")  # a wrong name is told at once

    def check_views(self):
        data = self.data
        check_axes(data)
        for name,view in data.get("views",{}).items():
            prefix = f"views.{name}."
            tracks = {"camera."+k[len(prefix):]:v for k,v in data.get("tracks",{}).items()
                      if k.startswith(prefix)}
            check_axes(dict(data,camera=view,tracks=tracks))

    def interval(self,time):
        view,lo,hi = "camera",0.,self.data["duration"]
        for cut in self.data.get("cuts",[]):
            if cut["at"]>time:
                hi = math.nextafter(cut["at"],-math.inf)
                break
            view,lo = cut["view"],cut["at"]
        return view,lo,hi

    def frame(self, time, frozen=None):
        p = pose(self.data, time)
        dynamics.apply_drops(self.drops,p,time)
        light = p["light"]
        inside = next((k for k in self.places if (only := p["objects"][k].get("only")) is None or "room" in np.atleast_1d(only)), None)
        if inside and not light.get("area_radius"):                       # what the scene leaves out about its light, the picture tells
            told = self.places[inside].sunlight
            for word, v in dict(told, direction=rotate(*p["objects"][inside].get("rotation",())) @ told["direction"]).items():
                light.setdefault(word, v)
        sun = Sun(**{k: light.pop(k) for k in ("direction", "power", "color") if k in light})
        clouds, stars = light.pop("clouds", 0), light.pop("stars", 0)
        wind = light.pop("wind",[0.,0.])
        lamp = light.pop("area_position",(0,0,0)),light.pop("area_radius",0)
        air, softness = light.pop("air",0), light.pop("softness",.27)
        scene = Scene(sun=sun, surface_time=time, **light)
        scene.clouds, scene.stars = clouds, stars
        scene.area_position,scene.area_radius = lamp
        scene.air, scene.softness = air, softness
        scene.lamps = [glow(**{k:v[k] for k in v if k!="show"}) for v in p.get("lamps",{}).values()]
        view = self.interval(time)[0]
        camera = dict(p["camera"] if view=="camera" else p["views"][view])
        focus = camera.pop("focus",None)
        word = focus if isinstance(focus,str) else None
        scene.focus_m = None if word else focus or None      # false keeps everything sharp
        breathing = 0 if word else camera.pop("breathing",0)
        camera.pop("breathing",None)
        if breathing:
            distance = scene.focus_m or np.linalg.norm(np.subtract(camera["eye"],camera["target"]))
            zoom = 1+breathing/max(.5,distance)
            camera["fov"] = math.degrees(2*math.atan(math.tan(math.radians(camera.get("fov",45))*.5)/zoom))
        if frozen is not None:
            scene.objects = frozen.objects
            scene._static_token = frozen._static_token
        else:
            self.stand(scene, p, time, wind)
        return self.focused(scene, whole_view(scene, self.lens(camera)), word, time)

    def air(self, key, time, wind):
        """The wind as a figure feels it, in its own frame, and what tells where the scene carries it."""
        if key not in self.carriers:
            self.carriers[key] = ways.carrier(self,key)
        carry = self.carriers[key]
        if keys := self.data.get("tracks",{}).get("light.wind"):
            from .bones import blown
            wind = blown(lambda t: sample(keys,t,self.data.get("ease")=="smooth"),time)
        return np.linalg.solve(carry(time)[0],[*wind,0.]) if any(wind) else None, carry if carry.moves else None

    def stand(self, scene, p, time, wind, only=None, asked=False):
        """Put everything into a scene as it is posed at a moment, or only one thing. When `asked`, it ends where a character reaches for something."""
        materials = {k: Surface(**m) for k, m in p["materials"].items()}
        def transform(name):
            prop = p["objects"][name]
            matrix = rotate(*prop.get("rotation",()))*np.asarray(prop.get("scale",1))
            return np.asarray(prop.get("position",[0,0,0])),matrix
        shaped, modeled, shown = {}, {}, {}
        for key, item in p["objects"].items() if only is None else [(only,p["objects"][only])]:
            mesh = self.meshes[key]
            if isinstance(mesh, Sparks):
                mesh = mesh.at(time)
            if item["shape"] == "figure":
                mesh = mesh.mesh(item.get("pose"),time,item.get("life",1),item.get("lit",False),item.get("do"),self.coarse,self.headings.get(key),*self.air(key,time,wind))
            if item["shape"] == "sculpture":
                made = self.sculptures[key]
                parts, places = shaped[key] = made.at(time,item.get("do"),item.get("pose"),item.get("life"),self.headings.get(key),*self.air(key,time,wind))
                mesh = parts[made.main]
            if item["shape"] in dynamics.SHAPES:
                mesh = dynamics.animate(mesh,item,time,wind)
            if item["shape"] == "person":
                opts = item.get("person",{})
                holds = {}
                if opts.get("grasp"):
                    from .grasp import targets
                    holds = targets(opts["grasp"],time,transform,item.get("position",[0,0,0]),
                                    rotate(*item.get("rotation",())),item.get("scale",1))
                ground = opts.get("ground")
                mesh = mesh.build(time,opts,holds,wind=wind,
                                  ground=(self.meshes[ground],*transform(ground)) if ground else None,
                                  position=item.get("position",[0,0,0]),rotation=rotate(*item.get("rotation",())),
                                  scale=item.get("scale",1),grip=None if asked else self.grip(key))
            if item["shape"] == "model":
                made = self.models[key]
                parts, nodes = made.at(time,item.get("clip"),item.get("shapes"),item.get("pose"))
                mesh = parts[made.main][1]
            look = materials[item["material"]]
            if item["shape"] == "place":
                made = self.places[key]
                shown[key] = made.at(time,item.get("life",1),item.get("only"),item.get("without",()),item.get("blinks"))
                (_, mesh, bright, shift), look = shown[key][0], None
                look = pictured(bright, item.get("life",1), mesh.takes)
            if item["shape"] == "model":                                  # it brings its own colours
                look = Surface("#ffffff", emission=look.emission)
            if item["shape"] == "picture":
                from .pictures import panel, playing, shine
                shows = playing(item["picture"],time)
                if shows is not item["picture"] or f"materials.{item['material']}.roughness" in self.data.get("tracks",{}) or f"materials.{item['material']}.metallic" in self.data.get("tracks",{}):
                    mesh = panel(shows, **{k:item[k] for k in ("width","height","corner","depth") if k in item}, roughness=look.roughness, metallic=look.metallic)
                look = Surface(**shine(item.get("glow",0)))
            if item["shape"] == "text":
                item = dict(item, scale=np.multiply(item.get("scale",1),item.get("size",1)))
            instance = scene.add(mesh, look,
                                 **{k: item[k] for k in ("position","rotation","scale","casts_shadow") if k in item})
            if hasattr(mesh, "smoke"):                                    # it is mostly air, so it neither shades nor shows up solid in a mirror
                instance.casts_shadow = instance.traced = False
            if item["shape"] == "model":
                turn, at = instance.transform, instance.position
                modeled[key] = parts, turn, at, look, instance.casts_shadow
                instance.joints = {made.nodes[k]:turn @ nodes[k][:3,3]+at for k in made.bones}
                instance.whole = np.concatenate([(m.positions if hasattr(m,"rest") else m.positions[::max(1,len(m.positions)//2000)]) @ M[:3,:3].T+M[:3,3] for _,m,M in parts]) @ turn.T+at
                instance.transform, instance.position = turn @ parts[made.main][2][:3,:3], turn @ parts[made.main][2][:3,3]+at
            if item["shape"] == "place":
                instance.joints = {k:instance.transform @ v+instance.position for k,v in self.places[key].joints(item.get("only")).items()}
                instance.position, instance.casts_shadow = instance.transform @ shift+instance.position, False
            if item["shape"] == "figure":
                instance.joints = {k:instance.transform @ v+instance.position for k,v in mesh.joints.items()}
            if item["shape"] == "sculpture" and places:
                instance.joints = {k:instance.transform @ v+instance.position for k,v in places.items()}
            if item["shape"] == "sculpture" and len(parts) > 1:
                instance.whole = np.concatenate([m.positions if hasattr(m,"rest") else m.positions[::max(1,len(m.positions)//2000)] for m in parts.values()]) @ instance.transform.T+instance.position
            if item["shape"] == "person":
                from .person import rig
                rig(instance)
                dynamics.wet_shoes(instance,p,lambda k: ways.frames(self.data,k,p),key)
        if only is not None:                                              # one part of it knows where all the joints are
            return ways.put(scene.objects[0],*ways.frames(self.data,only,p))
        for key, lamp in p.get("lamps",{}).items():
            if lamp.get("show"):
                mesh, look, at, turn = bulb(**lamp)
                one = scene.add(mesh,look,at,casts_shadow=False)
                one.owner = "lamp "+key                                  # whose it is, for all that comes after the objects. No object has a space in its name
                one.transform, one.traced = turn, False
        for key, made in self.sculptures.items():                       # the largest part stands in for the whole above
            item = p["objects"][key]
            for part, mesh in shaped[key][0].items():
                if part != made.main:
                    scene.add(mesh, materials[item["material"]], **{k: item[k] for k in ("position","rotation","scale","casts_shadow") if k in item}).owner = key
        for key, made in self.models.items():
            # The main part already validated the placement and material. Keep
            # secondary parts in draw order without rebuilding the same rotation.
            parts, turn, at, look, shadow = modeled[key]
            for k, (_, mesh, M) in enumerate(parts):
                if k != made.main:
                    scene.objects.append(Instance(mesh, look, turn @ M[:3,3]+at, turn @ M[:3,:3], shadow))
                    scene.objects[-1].owner = key
        for key in self.places:
            item = p["objects"][key]
            for _, mesh, bright, shift in shown[key][1:]:
                one = scene.add(mesh, pictured(bright, item.get("life",1), mesh.takes), casts_shadow=False, **{k: item[k] for k in ("position","rotation","scale") if k in item})
                one.position, one.owner = one.transform @ shift+one.position, key
        if "layout" in self.data:
            for i, (key, one) in enumerate(zip([*p["objects"], *(getattr(one, "owner", None) for one in scene.objects[len(p["objects"]):])], scene.objects)):
                if key in self.data["layout"]:
                    scene.objects[i] = ways.put(one, *ways.frames(self.data, key, p))
                    scene.objects[i].owner = key

    def found(self, scene, name):
        """What a name stands for: one thing, or everything in a group."""
        own = ways.members(self.data, name)
        mine = [o for k, o in zip(self.meshes, scene.objects) if any(k == n or k.startswith(n+".") for n in own)]
        return mine[0] if name in self.meshes and len(mine) == 1 else Several(mine)

    def joints(self, name, one, detail, path):
        """The joints of a thing, sure to have this part of it."""
        own = getattr(one, "joints", None) or {}
        if not part(own, detail):
            parts = [k for k in ways.names(self.data) if k.startswith(name+".")]
            raise Problem(path, f"{name} is several things. Say whose {detail}, such as {parts[0]}.{detail}" if name in self.data.get("groups",{}) and parts
                          else f"{name} has copies. Say whose {detail} by its number, such as {name}.0.{detail}" if name in self.data.get("layout",{}) and not own
                          else lacks(name, own, detail))
        return own

    def where(self, name, t):
        """Where something is at a moment, for whatever goes with it: a thing, or a part of somebody such as hero.head."""
        whole, detail = ways.under(name, ways.names(self.data))
        if not detail:
            return ways.whereabouts(self, name, t)
        if (name,t) not in self.spots:
            if whole in self.asking:
                raise Problem("$.tracks", " follows ".join([*self.asking[self.asking.index(whole):],whole])+". Give one of them keys of its own")
            many = ways.members(self.data, whole)
            self.asking.append(whole)
            try:
                if many == [whole] and whole in self.meshes:              # posed with what it stands on and holds, and with nothing that may be following it
                    one = self.alone(whole,t)
                else:
                    one = None
                self.spots[name,t] = point(self.joints(whole,one,detail,"$.tracks"),detail)
            finally:
                self.asking.pop()
        return self.spots[name,t]

    def alone(self, name, t, asked=False):
        """One thing at a moment, with what it stands on and holds posed around it."""
        person = self.data["objects"][name].get("person",{})
        near = [*(f"objects.{k}." for k in (name,person.get("ground"),*(g["prop"] for g in person.get("grasp",[]))) if k),
                *(f"groups.{k}." for k in self.data.get("layout",{}).get(name,()) if isinstance(k,str))]
        p = pose(dict(self.data,tracks={k:v for k,v in self.data.get("tracks",{}).items() if k.startswith(("light.wind",*near))}),t)
        dynamics.apply_drops({k:v for k,v in self.drops.items() if f"objects.{k}." in near},p,t)
        return self.stand(Scene(),p,t,p["light"].get("wind",[0.,0.]),name,asked)

    def grip(self, name):
        """How a character holds things through this shot."""
        from .grasp import Asked, Grip
        def ask(t):
            try:
                self.alone(name,min(max(t,0),self.data["duration"]),True)
            except Asked as found:
                return found.args
        return self.grips.setdefault(name,Grip(ask))

    def focused(self, scene, camera, word, time):
        if word:
            scene.focus_m, scene.aperture_mm = sharp(self,scene,camera,word,time)
        return scene, camera

    def lens(self, camera):
        """A model can be a ring or a harbour, so its shots see as near as they need to. `whole_view` sees to how far."""
        if self.places:
            camera = dict(camera, near=.03, far=max(250.,6*max(m.room.far for m in self.places.values())))
        elif self.models:
            away = float(np.linalg.norm(np.subtract(camera["eye"],camera["target"])))
            camera = dict(camera, near=min(.08,away*.03))
        return Camera(**camera)


_corners = WeakKeyDictionary()


def crate(low, high):
    """The eight corners of a box."""
    return np.array(list(product(*zip(low, high))), float)


def corners(mesh):
    """The eight corners of the box a mesh fills."""
    if mesh in _corners:
        return _corners[mesh]
    p = mesh.positions
    box = crate(p.min(0), p.max(0))
    if not p.flags.writeable:                                              # it stays as it is
        _corners[mesh] = box
    return box


def whole_view(scene, camera, bends=False):
    """The camera with room for all of a large scene. Up to its own far, 250 metres for most, it stays as it is.
    Where a shader `bends` things, they can come nearer than they stand, so its near stays too."""
    eye = np.asarray(camera.eye, float)
    boxes = [crate(o.low, o.high) if hasattr(o, "records") else corners(o.mesh) @ o.transform.T+o.position
             for o in scene.objects if getattr(o, "count", 1)]
    if not boxes:
        return camera
    boxes = np.array(boxes)
    low, high = boxes.min(1), boxes.max(1)
    water = 0 if scene.reflection_z is None else abs(eye[2]-scene.reflection_z)       # a mirror image is seen from as far under the water
    reach = np.linalg.norm(boxes-eye, axis=2).max(1)+2*water
    # The far plane draws a level horizon on a ground or a sea the camera stands over, where its edge would slant.
    # Two degrees under the true one is near enough, so only a high camera sees more of it, or one that looks further.
    size, height = high-low, np.maximum(np.abs(low-eye), np.abs(high-eye))[:, 2]
    sheet = (size[:, 2] <= .02*size[:, :2].min(1)) & (low[:, :2] <= eye[:2]).all(1) & (eye[:2] <= high[:, :2]).all(1)
    far = float(np.where(sheet, np.minimum(reach, np.maximum(25*height, 2*np.linalg.norm(np.subtract(camera.target, eye)))), reach).max())
    if far <= camera.far:
        return camera
    if bends:
        return replace(camera, far=1.01*far)
    # Depth far away is only as fine as the near plane allows. High above everything it can start further off.
    close = float(np.linalg.norm(np.maximum(0, np.maximum(low-eye, eye-high)), axis=1).min())
    return replace(camera, near=max(camera.near, .5*(min(close, water) if water else close)), far=1.01*far)


class Several:
    """The parts of a group as one, for looking at them together."""
    def __init__(self, objects):
        self.whole = np.concatenate([reached(o) for o in objects])


def reached(instance):
    """Points in the world that show how far an object reaches."""
    if hasattr(instance, "whole"):
        return instance.whole
    return instance.mesh.positions @ instance.transform.T + instance.position


def bounds(instance):
    p = reached(instance)
    return p.min(axis=0), p.max(axis=0)


def around(shot, name, item, detail):
    """The middle of a part of somebody and how far it reaches, for a camera to fit."""
    joints, thing = shot.joints(name, item, detail, "subject"), shot.data["objects"].get(name,{})
    if thing.get("shape") == "model" and detail in joints:                # the name of a bone says nothing about its size
        return joints[detail], float(np.ptp(reached(item), axis=0).max())*.17
    mine, word = part(joints, detail), split(detail)[1]
    if f"{detail}.foot" in joints:                                       # all of somebody in a place
        mine = [f"{detail}.middle",f"{detail}.foot"]
        return joints[mine[0]], float(np.linalg.norm(joints[mine[0]]-joints[mine[1]]))*1.05
    if word == "chest":
        mine = [*mine,*part(joints,"head")]
    scale = np.linalg.norm(item.transform,axis=0).max()
    params, wide = thing.get("person",{}), {}
    if thing.get("shape") == "person":
        tall = params.get("height",1.75)*scale
    elif bones := shot.meshes[name] if thing.get("shape") == "figure" else getattr(shot.sculptures.get(name),"bones",None):
        tall = bones.height*scale                                        # its limbs know how thick they are
        wide = {l.name+(f".{k}" if k else ""):r*scale for l in bones.limbs for k,r in enumerate(l.radii)}
    else:
        tall = float(np.ptp(reached(item)[:,2]))
    points, wide = np.array([joints[k] for k in mine]), np.array([[wide.get(k,0)] for k in mine])
    centre = ((points-wide).min(0)+(points+wide).max(0))*.5
    size = PARTS.get(word,(None,.2))[1]*tall/1.75*(1+.2*params.get("style",0)*(word in ("head","chest")))
    return centre, max(size, 1.2*float((np.linalg.norm(points-centre,axis=1)+wide[:,0]).max()))      # and a little for hair and clothes


def reframe(shot, subject, time, occupancy, aspect):
    """Fit a sphere around a subject, preserving the view direction."""
    named, detail = ways.under(subject, ways.names(shot.data))
    if detail and "layout" in shot.data:                                    # one copy of many stands apart to be looked at
        shot = Shot(shot.written, apart=(subject,))
        named, detail = ways.under(subject, ways.names(shot.data))
    subject = named
    if not subject:
        raise Problem("subject", "Choose " + ", ".join(shot.meshes))
    scene, camera = shot.frame(time)
    item = shot.found(scene, subject)
    if detail:
        centre, radius = around(shot, subject, item, detail)
    else:
        lo, hi = bounds(item)
        centre = (lo+hi)*.5
        points = reached(item)
        radius = np.linalg.norm(points-centre, axis=1).max()
    slope = math.tan(math.radians(camera.fov/2)) * occupancy * min(aspect, 1)
    distance = max(radius + camera.near * 2, radius / math.sin(math.atan(slope)))
    eye = centre + distance * direction(np.subtract(camera.eye, camera.target), "camera.eye")
    if np.abs(eye).max() > 10000:
        raise Problem("subject", "Reduce subject scale or increase camera FOV. The camera would stand more than 10 km out")
    data = deepcopy(shot.written)
    data.pop("cuts",None)
    data.pop("views",None)
    data["tracks"] = {k:v for k,v in data.get("tracks",{}).items() if not k.startswith(("views.","camera."))}
    data["camera"] = dict(eye=eye.round(6).tolist(), target=centre.round(6).tolist(), fov=camera.fov, **({"roll": camera.roll} if camera.roll else {}))
    return data


def framing(shot, scene, camera, aspect):
    matrix = camera.matrix(aspect)
    report = {}
    for name, obj in zip(shot.meshes, scene.objects):
        p = (obj.records[:,[3,7,11]] if hasattr(obj,"records") and not hasattr(obj,"whole") else
             reached(obj))
        if not len(p):
            report[name] = {"frame":"outside"}
            continue
        clip = p @ matrix[:, :3].T + matrix[:, 3]
        w = clip[:, 3:]
        state = "inside"
        if np.any(np.all(clip[:, :3] < -w, axis=0) | np.all(clip[:, :3] > w, axis=0)):
            state = "outside"
        elif np.any(np.abs(clip[:, :3]) > w):
            state = "partial"
        record = report[name] = {"frame": state}
        if name in getattr(shot,"drops",{}):
            record["drop"] = shot.drops[name].report(scene.surface_time)
        if hasattr(obj, "joints"):
            record["joints"] = {k:v.round(5).tolist() for k,v in obj.joints.items()}
        if hasattr(obj, "contacts"):
            record["contacts"] = obj.contacts
            record["gait"] = obj.gait
            if getattr(obj,"balance",None):
                record["balance"] = obj.balance
            if hasattr(obj.mesh,"mouth"):
                record["mouth"] = obj.mesh.mouth
            if obj.grasps:
                record["grasps"] = obj.grasps
        if w.min() > 1e-6:
            xy = clip[:, :2] / w * [.5, -.5] + .5
            record["box"] = np.concatenate((xy.min(0), xy.max(0))).round(3).tolist()
    return report
