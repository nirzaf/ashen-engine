"""Data-only shots. No evaluation of user code or paths."""
from copy import deepcopy
from dataclasses import dataclass
from functools import lru_cache
import math
import numpy as np

from ashen_core import Scene, Sun, Material
from .focus import Attention, sharp
from .schema import check, Problem
from .world import geometry, settle, Sparks
from . import dynamics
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


def pictured(bright=1., life=1.):
    """The finish of a picture that keeps its own light. How metallic it is says how much light runs along its streaks."""
    return Surface("#%02x%02x%02x" % ((round(255*bright),)*3), roughness=0, metallic=min(1., life))


def sample(keys, t, smooth):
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
        *parts, field = name.split(".", 3 if ".shapes." in name else -1)      # a face shape may have dots in its name
        for key in parts:
            old = src.get(key,{})
            if key not in dest or dest[key] is old:
                dest[key] = dict(old)
            dest,src = dest[key],old
        dest[field] = sample(keys, time, data.get("ease") == "smooth")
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


def check_axes(data):
    # Each interval is a line segment even with smooth timing. Detect a
    # camera passing through its target between keys, before scheduling a film.
    names = ("camera.eye", "camera.target", "light.direction")
    tracks = data.get("tracks", {})
    times = sorted({0, data["duration"], *(t for k in names for t, _ in tracks.get(k, []))})
    for a, b in zip(times, times[1:]):
        for field, x, y in zip(("camera.eye", "light.direction"), axes(pose(data, a)), axes(pose(data, b))):
            d = y-x
            if data.get("ease") == "smooth" and field == "camera.eye" and all(k in tracks for k in names[:2]):
                # Different key times give a cubic relative trajectory. Check
                # its stationary distances as well as both ends.
                samples = [axes(pose(data, a + f*(b-a)))[0] for f in (0, 1/3, 2/3, 1)]
                co = np.polynomial.polynomial.polyfit([0, 1/3, 2/3, 1], samples, 3)
                poly = sum(np.polynomial.Polynomial(c)**2 for c in co.T)
                for r in (0, 1, *poly.deriv().roots()):
                    if np.isreal(r) and 0 <= r.real <= 1:
                        direction(np.polynomial.polynomial.polyval(r.real, co), "$." + field)
            else:
                f = np.clip(-np.dot(x, d)/max(1e-20, np.dot(d, d)), 0, 1)
                direction(x + f*d, "$." + field)


class Shot:
    def __init__(self, data, ready=None):
        check(data)
        check_axes(data)
        for name,view in data.get("views",{}).items():
            prefix = f"views.{name}."
            tracks = {"camera."+k[len(prefix):]:v for k,v in data.get("tracks",{}).items()
                      if k.startswith(prefix)}
            check_axes(dict(data,camera=view,tracks=tracks))
        self.data = data
        self.meshes = {}
        self.sculptures = {}
        self.models = {}
        self.places = {}
        self.routes = {}
        self.triangles = 0
        cache = {}
        for key, item in data["objects"].items():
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
                from .pictures import panel
                look = data["materials"][item["material"]]
                try:
                    mesh = self.meshes[key] = panel(item["picture"], **{k:item[k] for k in ("width","height","corner","depth") if k in item},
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
        # A figure that walks and then turns stays where it walked to.
        turns = {k:data.get("tracks",{}).get(f"objects.{k}.rotation") for k in data["objects"]}
        self.headings = {k:(lambda t, keys=keys: sample(keys,t,data.get("ease")=="smooth")[2]) for k,keys in turns.items() if keys}
        brought = [m for k,m in self.meshes.items() if data["objects"][k]["shape"]=="figure"]
        self.coarse = sum(len(m.skins[0]["f"]) for m in brought)>4000000
        self.triangles += sum(len(m.skins[self.coarse]["f"]) for m in brought)
        self.triangles += sum(m.triangles for m in self.sculptures.values())+sum(m.triangles for m in self.models.values())+sum(m.triangles for m in self.places.values())
        self.drops = dynamics.prepare(data,self.meshes)
        moving = any(made.bones and (data["objects"][k].get("do") or isinstance(data["objects"][k].get("pose"),list) or data["objects"][k].get("life",made.living))
                     for k,made in self.sculptures.items()) or any(
                         made.moving and data["objects"][k].get("clip") != "none" for k,made in self.models.items())
        moving = moving or any(made.moving and data["objects"][k].get("life",1) for k,made in self.places.items())
        self.static = (not self.drops and not moving and all(item["shape"] not in ("person","figure","sparks",*dynamics.SHAPES)
                       for item in data["objects"].values()) and not any(
                       key.startswith(("objects.","materials.","light.direction","lamps.")) for key in data.get("tracks",{})))
        self.has_focus = (any("focus" in view for view in [data["camera"],*data.get("views",{}).values()])
                          or any(k.endswith(".focus") for k in data.get("tracks",{})))
        words = [view["focus"] for view in [data["camera"],*data.get("views",{}).values()] if isinstance(view.get("focus"),str)]
        self.soft = bool(words) and not any(k.endswith(".focus") for k in data.get("tracks",{}))      # the lens opens as far as looks right
        if words:
            self.attention = Attention(data)
            scene, camera = self.frame(0)
            for word in words:
                sharp(self,scene,camera,word,0)                   # a wrong name is told at once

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
        scene.focus_m = None if word else focus
        breathing = 0 if word else camera.pop("breathing",0)
        camera.pop("breathing",None)
        if breathing:
            distance = scene.focus_m or np.linalg.norm(np.subtract(camera["eye"],camera["target"]))
            zoom = 1+breathing/max(.5,distance)
            camera["fov"] = math.degrees(2*math.atan(math.tan(math.radians(camera.get("fov",45))*.5)/zoom))
        if frozen is not None:
            scene.objects = frozen.objects
            scene._static_token = frozen._static_token
            return self.focused(scene, self.lens(camera), word, time)
        materials = {k: Surface(**m) for k, m in p["materials"].items()}
        def transform(name):
            prop = p["objects"][name]
            matrix = rotate(*prop.get("rotation",()))*np.asarray(prop.get("scale",1))
            return np.asarray(prop.get("position",[0,0,0])),matrix
        shaped, modeled, shown = {}, {}, {}
        for key, item in p["objects"].items():
            mesh = self.meshes[key]
            if isinstance(mesh, Sparks):
                mesh = mesh.at(time)
            if item["shape"] == "figure":
                mesh = mesh.mesh(item.get("pose"),time,item.get("life",1),item.get("lit",False),item.get("do"),self.coarse,self.headings.get(key))
            if item["shape"] == "sculpture":
                made = self.sculptures[key]
                parts, places = shaped[key] = made.at(time,item.get("do"),item.get("pose"),item.get("life"),self.headings.get(key))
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
                                  scale=item.get("scale",1))
            if item["shape"] == "model":
                made = self.models[key]
                parts, nodes = modeled[key] = made.at(time,item.get("clip"),item.get("shapes"),item.get("pose"))
                mesh = parts[made.main][1]
            look = materials[item["material"]]
            if item["shape"] == "place":
                made = self.places[key]
                shown[key] = made.at(time,item.get("life",1),item.get("only"),item.get("without",()),item.get("blinks"))
                (_, mesh, bright, shift), look = shown[key][0], None
                look = pictured(bright, item.get("life",1))
            if item["shape"] == "model":                                  # it brings its own colours
                look = Surface("#ffffff", emission=look.emission)
            if item["shape"] == "picture":
                from .pictures import panel, shine
                if f"materials.{item['material']}.roughness" in self.data.get("tracks",{}) or f"materials.{item['material']}.metallic" in self.data.get("tracks",{}):
                    mesh = panel(item["picture"], **{k:item[k] for k in ("width","height","corner","depth") if k in item}, roughness=look.roughness, metallic=look.metallic)
                look = Surface(**shine(item.get("glow",0)))
            if item["shape"] == "text":
                item = dict(item, scale=np.multiply(item.get("scale",1),item.get("size",1)))
            instance = scene.add(mesh, look,
                                 **{k: item[k] for k in ("position","rotation","scale","casts_shadow") if k in item})
            if item["shape"] == "model":
                turn, at = instance.transform, instance.position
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
            if item["shape"] == "person":
                from .person import rig
                rig(instance)
                dynamics.wet_shoes(instance,p)
        for lamp in p.get("lamps",{}).values():
            if lamp.get("show"):
                mesh, look, at, turn = bulb(**lamp)
                one = scene.add(mesh,look,at,casts_shadow=False)
                one.transform, one.traced = turn, False
        for key, made in self.sculptures.items():                       # the largest part stands in for the whole above
            item = p["objects"][key]
            for part, mesh in shaped[key][0].items():
                if part != made.main:
                    scene.add(mesh, materials[item["material"]], **{k: item[k] for k in ("position","rotation","scale","casts_shadow") if k in item})
        for key, made in self.models.items():
            item = p["objects"][key]
            for k, (_, mesh, M) in enumerate(modeled[key][0]):
                if k != made.main:
                    one = scene.add(mesh, Surface("#ffffff", emission=materials[item["material"]].emission), **{k: item[k] for k in ("position","rotation","scale","casts_shadow") if k in item})
                    one.transform, one.position = one.transform @ M[:3,:3], one.transform @ M[:3,3]+one.position
        for key in self.places:
            item = p["objects"][key]
            for _, mesh, bright, shift in shown[key][1:]:
                one = scene.add(mesh, pictured(bright, item.get("life",1)), casts_shadow=False, **{k: item[k] for k in ("position","rotation","scale") if k in item})
                one.position = one.transform @ shift+one.position
        return self.focused(scene, self.lens(camera), word, time)

    def focused(self, scene, camera, word, time):
        if word:
            scene.focus_m, scene.aperture_mm = sharp(self,scene,camera,word,time)
        return scene, camera

    def lens(self, camera):
        """A model can be a ring or a harbour, so its shots see as near and as far as they need to."""
        if self.places:
            camera = dict(camera, near=.03, far=max(250.,6*max(m.room.far for m in self.places.values())))
        elif self.models:
            away = float(np.linalg.norm(np.subtract(camera["eye"],camera["target"])))
            camera = dict(camera, near=min(.08,away*.03), far=max(250.,away*8))
        return Camera(**camera)


def reached(instance):
    """Points in the world that show how far an object reaches."""
    if hasattr(instance, "whole"):
        return instance.whole
    return instance.mesh.positions @ instance.transform.T + instance.position


def bounds(instance):
    p = reached(instance)
    return p.min(axis=0), p.max(axis=0)


def reframe(shot, subject, time, occupancy, aspect):
    """Fit a sphere around a subject, preserving the view direction."""
    subject, _, detail = subject.partition(".")
    if subject not in shot.meshes:
        raise Problem("subject", "Choose " + ", ".join(shot.meshes))
    scene, camera = shot.frame(time)
    item = scene.objects[list(shot.meshes).index(subject)]
    if detail and subject in shot.models:
        if detail not in item.joints:
            raise Problem("subject", f"{subject} has no bone called {detail}. Here: "+", ".join(list(item.joints)[:40] or ["none"]))
        centre, radius = item.joints[detail], float(np.ptp(reached(item), axis=0).max())*.17
    elif detail:
        if not hasattr(item, "joints") or detail not in ("head","chest","left_hand","right_hand"):
            raise Problem("subject", "Use a whole object, PERSON.head, PERSON.chest, PERSON.left_hand or PERSON.right_hand")
        joints = item.joints
        centre = joints["head"].copy()
        if detail == "chest":
            centre = (centre + joints["chest"])*.5
        params = shot.data["objects"][subject].get("person",{})
        scale = np.linalg.norm(item.transform,axis=0).max()*params.get("height",1.75)/1.75
        radius = (.155 if detail=="head" else .31)*scale*(1+.2*params.get("style",0))
        if detail.endswith("_hand"):
            side = detail.split("_")[0]
            centre = joints[side+"_palm"]
            radius = .138*scale
    else:
        lo, hi = bounds(item)
        centre = (lo+hi)*.5
        points = reached(item)
        radius = np.linalg.norm(points-centre, axis=1).max()
    slope = math.tan(math.radians(camera.fov/2)) * occupancy * min(aspect, 1)
    distance = max(radius + camera.near * 2, radius / math.sin(math.atan(slope)))
    if distance + radius >= camera.far:
        raise Problem("subject", "Reduce subject scale or increase camera FOV to fit inside the far plane")
    eye = centre + distance * direction(np.subtract(camera.eye, camera.target), "camera.eye")
    data = deepcopy(shot.data)
    data.pop("cuts",None)
    data.pop("views",None)
    data["tracks"] = {k:v for k,v in data.get("tracks",{}).items() if not k.startswith(("views.","camera."))}
    data["camera"] = dict(eye=eye.round(6).tolist(), target=centre.round(6).tolist(), fov=camera.fov, **({"roll": camera.roll} if camera.roll else {}))
    return data


def framing(shot, scene, camera, aspect):
    matrix = camera.matrix(aspect)
    report = {}
    for name, obj in zip(shot.meshes, scene.objects):
        p = (obj.records[:,[3,7,11]] if hasattr(obj,"records") else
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
