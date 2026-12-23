"""Small, trusted Python shot interface. Only the local CLI loads scripts."""
from contextlib import redirect_stdout
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np

from ashen_core import Camera, Mesh, Scene, Sun, triangles
from .scene import Surface, glow
from .world import geometry, settle, Sparks
from . import dynamics
from .sculpt import rotate, triangle_count
from .swarm import Swarm

CORE = Path(__file__).resolve().parents[1] / "metal/Core.metal"


@lru_cache(maxsize=24)
def primitive(shape, seed, count, tube):
    item = dict(shape=shape, seed=seed, tube=tube)
    if count is not None:
        item["count"] = count
    return settle(geometry(item))


class Stage:
    def __init__(self, t, duration):
        self.t = t
        self.duration = duration
        self.u = t / duration
        self.scene = Scene(surface_time=t)
        self.meshes = {}
        self.camera((0, -6, 2))

    def camera(self, eye, target=(0, 0, 0), fov=45, near=.08, far=250, *, focus=None):
        if focus is not None and not .001<=focus<=10000:
            raise ValueError("Choose a positive focus distance in metres")
        self.scene.focus_m = focus
        self.view = Camera.look_at(eye, target, fov, near, far)

    def orbit(self, radius, azimuth, elevation=15, target=(0, 0, 0), fov=45):
        self.view = Camera.orbit(target, radius, azimuth, elevation, fov)

    def light(self, direction=Sun.direction, power=2, color=Sun.color,
              ambient=.39, fog=.009, horizon=Scene.horizon, zenith=Scene.zenith,
              clouds=0, stars=0, wind=(0,0), area_position=(0,0,0), area_radius=0):
        s = self.scene
        s.sun = Sun(direction, power, color)
        s.ambient, s.fog, s.horizon, s.zenith = ambient, fog, horizon, zenith
        s.clouds, s.stars = clouds, stars
        s.wind, s.area_position, s.area_radius = wind,area_position,area_radius

    def lamp(self, pos, color="#ffd2a0", power=1, radius=.03, to=None):
        """Light the scene from a glowing ball, or from a tube that ends at `to`. Add the bulb itself separately."""
        ends = np.array([pos, pos if to is None else to], float)
        if ends.shape != (2, 3) or not np.isfinite(ends).all() or not 0 < radius <= 10 or not 0 <= power <= 1e6:
            raise ValueError("A lamp needs finite positions, a radius up to 10 metres and a positive power")
        self.scene.lamps = getattr(self.scene, "lamps", [])+[glow(ends[0], color, power, radius, ends[1])]

    def add(self, shape, color="#ffffff", pos=(0, 0, 0), scale=1, rot=(0, 0, 0),
            *, name=None, tag=0, emission=0, roughness=.55, metallic=0, grain=0,
            reflection=0, shadow=True, seed=0, count=None, tube=.035,
            transmission=0, thickness=0, brush=0, splashes=None, traced=True):
        key = name or f"item{len(self.meshes)}"
        if key in self.meshes:
            raise ValueError(f"Duplicate object name {key}")
        if splashes is not None:
            item = dict(shape=shape,seed=seed,splashes=splashes)
            if count is not None:
                item["count"] = count
            mesh = dynamics.geometry(item)
        else:
            mesh = shape if isinstance(shape, Mesh) else primitive(shape, seed, count, tube)
        if isinstance(shape,str) and shape in dynamics.SHAPES:
            mesh = dynamics.animate(mesh,dict(shape=shape,scale=scale),self.t,getattr(self.scene,"wind",(0,0)))
        if isinstance(mesh, Sparks):
            mesh = mesh.at(self.t)
        mat = Surface(color, roughness, metallic, grain, reflection, emission, tag,transmission,brush,thickness)
        self.meshes[key] = mesh
        instance = self.scene.add(mesh, mat, pos, rot, scale, shadow)
        instance.traced = traced
        if isinstance(shape, str):
            instance.studio_primitive = (shape, tube)
        return instance

    def swarm(self, shape, positions, rotation=None, scale=1, color="#ffffff", *, name=None,
              seed=0, count=None, tube=.035, **material):
        """Draw one shape at N positions. Rotation, scale, color and emission can vary per copy."""
        key = name or f"item{len(self.meshes)}"
        if key in self.meshes:
            raise ValueError(f"Duplicate object name {key}")
        mesh = shape if isinstance(shape, Mesh) else primitive(shape, seed, count, tube)
        crowd = Swarm(mesh, positions, rotation, scale, color, **material)
        self.meshes[key] = mesh
        self.scene.objects.append(crowd)
        return crowd

    def mesh(self, vertices, faces, *args, **kwargs):
        return self.add(triangles(vertices, faces), *args, **kwargs)

    def person(self, pos=(0,0,0), *, color="#286776", heading=0, name=None,
               seed=0, shadow=True, tag=0, **settings):
        """Generate one articulated adult. Local forward is -Y, heading is degrees."""
        from .person import Person, rig
        from .schema import PERSON, SEED, validate, check_performance, Problem
        settings = {k: v.item() if isinstance(v, np.generic) else v for k,v in settings.items()}
        for key in ("gaze", "mouth", "left_wrist", "right_wrist", "left_fingers", "right_fingers",
                    "left_palm", "right_palm"):
            if isinstance(settings.get(key), (tuple, np.ndarray)):
                settings[key] = np.asarray(settings[key], float).tolist()
        validate(settings, PERSON, "person")
        check_performance(settings,self.duration,"person")
        validate(seed, SEED, "seed")
        holds = {}
        if settings.get("grasp"):
            from .schema import check_grasps
            from .grasp import targets
            props = {k:v for k,v in zip(self.meshes,self.scene.objects)
                     if not hasattr(v,"joints") and getattr(v,"studio_primitive",(None,))[0]!="sparks"}
            check_grasps(settings["grasp"],props,self.duration,"person")
            holds = targets(settings["grasp"],self.t,lambda k:(props[k].position,props[k].transform),
                            pos,rotate(z=heading),1)
        ground = None
        if "ground" in settings:
            obj = dict(zip(self.meshes,self.scene.objects)).get(settings["ground"])
            if getattr(obj,"studio_primitive",(None,))[0]!="terrain":
                raise Problem("person.ground","Add a named terrain before this character")
            ground = (obj.mesh,obj.position,obj.transform)
        model = Person({"seed":seed}, color).build(self.t,settings,holds,ground=ground,position=pos,
                    rotation=rotate(z=heading),wind=getattr(self.scene,"wind",(0,0)))
        return rig(self.add(model, color, pos, rot=(0,0,heading), name=name, shadow=shadow, tag=tag))

    def bring(self, figure, pos=(0,0,0), *, do=(), pose=None, life=1, lit=False, heading=0, scale=1,
              coarse=False, name=None, shadow=True, tag=0):
        """Add a figure brought in with `./run.sh agent bring PICTURE`, by its name. `do` is a move such as
        "wave", or a list of moves with `from` and `to` in seconds. `pose` turns single joints in degrees
        and `life=0` holds it still. `lit=True` puts it in the light of the shot."""
        from .bring import bring
        from .figures import load
        figure = load(figure) if isinstance(figure, str) and not figure.endswith(".json") else bring(figure)
        mesh = figure.mesh(pose, self.t, life, lit, do, coarse)
        instance = self.add(mesh, "#ffffff", pos, scale, (0,0,heading), name=name, shadow=shadow, tag=tag)
        instance.joints = {k: instance.transform @ p+instance.position for k,p in mesh.joints.items()}
        return instance

    def sculpt(self, sculpture, pos=(0,0,0), *, do=(), pose=None, life=None, heading=0, scale=1, name=None, shadow=True, tag=0):
        """Add a sculpture made with `./run.sh agent sculpt NAME`, by its name or as its dictionary. `do`, `pose` and
        `life` move its bones as in `bring`. Returns its parts by name, each with the places of its `joints`."""
        from .sculpture import build, load
        made = load(sculpture) if isinstance(sculpture, str) else build(sculpture); name = name or (sculpture if isinstance(sculpture, str) else "sculpture")
        parts, places = made.at(self.t, do, pose, life); out = {part: self.add(mesh, "#ffffff", pos, scale, (0,0,heading), name=f"{name}.{part}", shadow=shadow, tag=tag) for part, mesh in parts.items()}
        for one in out.values(): one.joints = {k: one.transform @ p+one.position for k,p in places.items()}
        return out

    def water(self, z=0, size=120, color="#072439", **kwargs):
        self.scene.reflection_z = z
        return self.add("box", color, (0, 0, z-.05), (size, size, .05),
                        reflection=1, shadow=False, **kwargs)


class Script:
    def __init__(self, path):
        if path == "-":
            filename = "<shot.py>"
            self.text = sys.stdin.buffer.read()
        else:
            file = Path(path).resolve(strict=True)
            if file.suffix != ".py":
                raise ValueError("Pass a trusted .py shot")
            filename = str(file)
            self.text = file.read_bytes()
        module = {"__file__": filename, "__name__": "__shot__"}
        with redirect_stdout(sys.stderr):
            exec(compile(self.text, filename, "exec"), module)
        self.build = module.get("build")
        self.score = module.get("score")
        self.soundtrack = module.get("SOUNDTRACK")
        if not callable(self.build):
            raise ValueError("Define build(s, t) in your shot")
        self.data = dict(duration=module.get("DURATION", 4), aspect=module.get("ASPECT", "wide"))
        if not 0 < self.data["duration"] <= 3600 or self.data["aspect"] not in ("wide", "square", "portrait"):
            raise ValueError("Use 0 < DURATION <= 3600 and wide, square or portrait ASPECT")
        hooks = ("COMMON", "SKY", "MOVE", "MATERIAL", "SURFACE", "POST")
        self.source = None
        if not any(module.get(name) for name in hooks):
            return
        shader = CORE.read_text()
        for name in hooks:
            body = module.get(name, "")
            if not body:
                continue
            if name != "COMMON":
                extra = {"SURFACE": "float tag = CORE_TAG(in.tag);", "MATERIAL": "float tag = CORE_TAG(in.tag);",
                         "MOVE": "float tag = CORE_TAG(o.turn[2].w); float3 local = float3(o.points[i]);"}.get(name, "")
                if name == "POST":
                    extra = "float2 uv = (float2(xy)+.5f)/view.viewportAndFlags.xy;"
                body = "{ float t=view.zenithAndTime.w; " + extra + "\n" + body + "\n}"
            shader = shader.replace("// ASHEN_" + name, f'\n#line 1 "{name}"\n{body}\n#line 1 "Core.metal"')
        self.source = shader.encode()

    def frame(self, time):
        stage = Stage(time, self.data["duration"])
        with redirect_stdout(sys.stderr):
            self.build(stage, time)
        self.meshes = stage.meshes
        self.triangles = sum(triangle_count(o.mesh)*getattr(o,"count",1) for o in stage.scene.objects)
        return stage.scene, stage.view
