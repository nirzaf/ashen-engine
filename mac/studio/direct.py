"""Small, trusted Python shot interface. Only the local CLI loads scripts."""
from contextlib import redirect_stdout
from functools import cached_property, lru_cache
from pathlib import Path
import re
import sys

import numpy as np

from ashen_core import Mesh, Scene, Sun, triangles
from ashen_core.scene import Instance
from .live import ran
from .scene import Shot, Surface, bulb, glow, whole_view
from .world import geometry, settle, Sparks
from . import dynamics
from .sculpt import rotate, triangle_count
from .swarm import Swarm
from .view import Camera

OWN = {"person": "person", "figure": "bring", "sculpture": "sculpt", "model": "model", "place": "place", "text": "text", "picture": "picture"}      # shapes with a call of their own
CORE = Path(__file__).resolve().parents[1] / "metal/Core.metal"


@lru_cache(maxsize=24)
def primitive(shape, seed, count, tube):
    from .schema import SHAPES, Problem
    own = [k for k in SHAPES if k not in OWN]
    if shape not in own:
        raise Problem("shape", f"{shape} comes from s.{OWN[shape]}" if isinstance(shape, str) and shape in OWN else
                      f"No shape called {shape}. Use a mesh or one of "+", ".join(own))
    item = dict(shape=shape, seed=seed, tube=tube)
    if count is not None:
        item["count"] = count
    return settle(geometry(item))


class Placed(Instance):
    """An object of a shot. It says so when a setting has another name, instead of taking it in silence."""
    called = {"shadow": "casts_shadow", "pos": "position", "rot": "transform", "rotation": "transform", "scale": "transform",
              **dict.fromkeys(("color", "emission", "roughness", "metallic", "tag", "reflection", "grain"), "material")}

    def __setattr__(self, name, value):
        if name in self.called:
            instead = self.called[name]
            raise AttributeError(f"Give {name} to s.add, or set {instead}"+(" with dataclasses.replace(o.material, ...)" if instead == "material" else ", a 3x3 matrix," if instead == "transform" else ""))
        super().__setattr__(name, value)


class Stage:
    def __init__(self, t, duration, grip=lambda name: None):
        self.t = t
        self.duration = duration
        self.grip = grip                                # how everybody holds things through the shot, by name
        self.u = t / duration
        self.scene = Scene(surface_time=t)
        self.first_sun = self.scene.sun = Sun()
        self.meshes = {}
        self.sharp = None                               # who the camera keeps sharp, by name
        self.camera((0, -6, 2))

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        from .ask import missing
        raise AttributeError(missing(name))

    def camera(self, eye, target=(0, 0, 0), fov=45, near=.08, far=250, *, focus=None, roll=0):
        """`focus` keeps something sharp while the rest falls soft: what s.add, s.bring or s.person returned, a name
        such as "hero" or "hero.left_hand", a point, or metres. False keeps everything sharp.
        `roll` leans the camera in degrees, to the right above zero, as in a right turn."""
        if focus is False: focus = None
        self.sharp = focus if isinstance(focus, str) else None
        self.scene.focus_m, self.scene.aperture_mm = None if self.sharp else focus, 0
        if focus is None or self.sharp:
            pass
        elif not isinstance(focus, (int, float)):
            from .focus import keen
            if isinstance(focus, dict): focus = next(iter(focus.values()), None)
            point = keen(getattr(focus, "joints", None) or {}, np.asarray(eye, float)) if hasattr(focus, "position") else focus
            point = np.asarray(focus.position, float) if point is None and focus is not None else point
            if np.shape(point) != (3,):
                raise ValueError('Focus on what s.add, s.bring or s.person returned, on a name such as "hero.left_hand", on a point (x, y, z) or give metres')
            ahead = np.subtract(target, eye)/np.linalg.norm(np.subtract(target, eye))
            self.scene.focus_m = max(.02, float((point-np.asarray(eye, float)) @ ahead))
        elif not .001<=focus<=10000:
            raise ValueError("Choose a positive focus distance in metres")
        self.view = Camera(tuple(eye), tuple(target), fov, near, far, roll)
        if self.scene.focus_m:
            from .focus import opened
            self.scene.aperture_mm = opened(self.view, self.scene.focus_m)

    def focused(self):
        """Set the lens on a name, once everything stands."""
        if not self.sharp: return
        from .focus import lacks, part, point
        from .schema import Problem
        words, near = self.sharp.split("."), None
        for n in range(1, len(words)+1):
            name, detail = ".".join(words[:n]), ".".join(words[n:])
            one = next((o for k, o in zip(self.meshes, self.scene.objects) if k == name or k.startswith(name+".")), None)
            joints = getattr(one, "joints", None) or {}
            if one is not None and (not detail or part(joints, detail)):
                view = self.view
                return self.camera(view.eye, view.target, view.fov, view.near, view.far, roll=getattr(view, "roll", 0), focus=point(joints, detail) if detail else one)
            near = (name, joints, detail) if one is not None else near
        raise Problem("s.camera.focus", lacks(*near) if near else f"Nothing here is called {self.sharp}. Give what it looks at a name, as in s.person(name=\"hero\"). There is "+", ".join(dict.fromkeys(k.split(".")[0] for k in self.meshes)))

    def orbit(self, radius, azimuth, elevation=15, target=(0, 0, 0), fov=45):
        self.view = Camera.orbit(target, radius, azimuth, elevation, fov)

    def light(self, direction=Sun.direction, power=2, color=Sun.color,
              ambient=.39, fog=.009, horizon=Scene.horizon, zenith=Scene.zenith,
              clouds=0, stars=0, wind=(0,0), area_position=(0,0,0), area_radius=0, air=0, softness=.27):
        """`air` is dust that shows beams of light, about 1 in a hazy room. `softness` is how wide the sun is, in degrees."""
        if not 0 <= air <= 50 or not 0 <= softness <= 20:
            raise ValueError("Use air from 0 to 50 and softness from 0 to 20 degrees")
        s = self.scene
        s.sun = Sun(direction, power, color)
        s.ambient, s.fog, s.horizon, s.zenith = ambient, fog, horizon, zenith
        s.clouds, s.stars = clouds, stars
        s.wind, s.area_position, s.area_radius = wind,area_position,area_radius
        s.air, s.softness = air, softness

    def lamp(self, pos, color="#ffd2a0", power=1, radius=.03, to=None, aim=None, spread=60, air=1, show=False):
        """Light the scene from a glowing ball, or from a tube that ends at `to`.

        `aim` is a place to point a spotlight at and `spread` how wide it opens, in degrees.
        `show` adds the bulb or tube itself. `air` is how much this lamp shows in dusty air."""
        ends = np.array([pos, pos if to is None else to], float)
        if ends.shape != (2, 3) or not np.isfinite(ends).all() or not 0 < radius <= 10 or not 0 <= power <= 1e6:
            raise ValueError("A lamp needs finite positions, a radius up to 10 metres and a positive power")
        if aim is not None and (np.shape(aim) != (3,) or not np.isfinite(np.asarray(aim, float)).all() or not 1 <= spread <= 175):
            raise ValueError("Aim a lamp at a point (x, y, z) and open it from 1 to 175 degrees")
        if not 0 <= air <= 100:
            raise ValueError("Use air from 0 to 100 for a lamp")
        lamps = getattr(self.scene, "lamps", [])
        self.scene.lamps = lamps+[glow(ends[0], color, power, radius, ends[1], aim, spread, air)]
        if show:
            mesh, look, at, turn = bulb(ends[0], color, power, radius, ends[1])
            one = self.add(mesh, color, at, name=f"lamp{len(lamps)}", emission=look.emission, shadow=False, traced=False)
            one.transform = turn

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
        instance.__class__ = Placed
        instance.traced = traced
        instance.known_as = name
        if hasattr(mesh, "smoke"):
            instance.casts_shadow = instance.traced = False
        if isinstance(shape, str):
            instance.studio_primitive = (shape, tube)
        return instance

    def swarm(self, shape, positions, rotation=None, scale=1, color="#ffffff", *, name=None,
              seed=0, count=None, tube=.035, **material):
        """Draw one shape at N positions. Rotation, scale, color and emission can vary per copy.
        When copies come and go, `ids` with a whole number for each tells which is which, and keeps fast motion fast."""
        key = name or f"item{len(self.meshes)}"
        if key in self.meshes:
            raise ValueError(f"Duplicate object name {key}")
        mesh = shape if isinstance(shape, Mesh) else primitive(shape, seed, count, tube)
        crowd = Swarm(mesh, positions, rotation, scale, color, **material)
        if isinstance(shape, str) and shape in ("sphere", "ring", "box", "cylinder"):
            crowd.studio_primitive = (shape, tube)
        self.meshes[key] = mesh
        crowd.known_as = name
        self.scene.objects.append(crowd)
        return crowd

    def mesh(self, vertices, faces, *args, **kwargs):
        return self.add(triangles(vertices, faces), *args, **kwargs)

    def fresh(self, name, parts):
        """A name none of these parts has yet. The second of its kind is robot-2."""
        plain, k = name, 1
        while any(f"{name}.{part}" in self.meshes for part in parts):
            k += 1; name = f"{plain}-{k}"
        return name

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
        key = name or f"item{len(self.meshes)}"
        model = Person({"seed":seed}, color).build(self.t,settings,holds,ground=ground,position=pos,
                    rotation=rotate(z=heading),wind=getattr(self.scene,"wind",(0,0)),grip=self.grip(key))
        return rig(self.add(model, color, pos, rot=(0,0,heading), name=name, shadow=shadow, tag=tag))

    def breeze(self, heading, scale):
        """The wind in the frame of something that is turned."""
        wind = getattr(self.scene,"wind",(0,0)); return (rotate(z=heading).T @ [*wind,0.])/np.mean(scale) if any(wind) else None

    def bring(self, figure, pos=(0,0,0), do=(), *, pose=None, life=1, lit=False, heading=0, scale=1,
              coarse=False, name=None, shadow=True, tag=0):
        """Add a figure brought in with `./run.sh agent bring PICTURE`, by its name. `do` is a move such as
        "wave", or a list of moves with `from` and `to` in seconds. `pose` turns single joints in degrees
        and `life=0` holds it still. `lit=True` puts it in the light of the shot."""
        from .bring import bring
        from .figures import load
        figure = load(figure) if isinstance(figure, str) and not figure.endswith(".json") else bring(figure)
        mesh = figure.mesh(pose, self.t, life, lit, do, coarse, wind=self.breeze(heading, scale))
        instance = self.add(mesh, "#ffffff", pos, scale, (0,0,heading), name=name, shadow=shadow, tag=tag)
        instance.joints = {k: instance.transform @ p+instance.position for k,p in mesh.joints.items()}
        return instance

    def place(self, place, pos=(0,0,0), only=None, *, without=(), life=1, blinks=None, heading=0, scale=1, name=None, tag=0):
        """Add a picture turned into a place with `./run.sh agent bring PICTURE`, by its name. The camera that took it
        stands at (0, 0, eye) and looks along +y. `only` takes a thing out of it, or a list of them. The first
        then stands on `pos` and the others round it as they were. `without` leaves some out. `blinks` lists the seconds at which eyes close. Returns its parts by name."""
        from .places import load
        made, out = load(place), {}
        if (only is None or "room" in np.atleast_1d(only)) and self.scene.sun is self.first_sun and self.scene.ambient == Scene.ambient:      # a shot that says nothing about its light gets the picture's
            told = made.sunlight
            self.scene.sun = Sun(tuple(rotate(z=heading) @ told["direction"]), told["power"])
            self.scene.ambient, self.scene.softness = told["ambient"], told["softness"]
        shown = made.at(self.t, life, only, without, blinks)
        name = name or self.fresh(place, [part for part, *_ in shown])
        for part, mesh, bright, shift in shown:
            one = out[part] = self.add(mesh, "#%02x%02x%02x" % ((round(255*bright),)*3), pos, scale, (0,0,heading), roughness=mesh.takes, metallic=min(1, life), name=f"{name}.{part}", shadow=False, tag=tag.get(part, 0) if isinstance(tag, dict) else tag)
            one.joints = {k: one.transform @ p+one.position for k,p in made.joints(only).items()}
            one.position = one.transform @ shift+one.position
        return out

    def sculpt(self, sculpture, pos=(0,0,0), do=(), *, pose=None, life=None, heading=0, scale=1, name=None, shadow=True, tag=0):
        """Add a sculpture made with `./run.sh agent sculpt NAME`, by its name or as its dictionary. `do`, `pose` and
        `life` move its bones as in `bring`. `tag` can be a dictionary with one for each part. Returns its parts by name,
        each with the places of its `joints`."""
        from .sculpture import build, load
        made = load(sculpture) if isinstance(sculpture, str) else build(sculpture if "parts" in sculpture else {"parts": sculpture})
        parts, places = made.at(self.t, do, pose, life, wind=self.breeze(heading, scale)); name = name or self.fresh(sculpture if isinstance(sculpture, str) else "sculpture", parts); out = {part: self.add(mesh, "#ffffff", pos, scale, (0,0,heading), name=f"{name}.{part}", shadow=shadow, tag=tag.get(part, 0) if isinstance(tag, dict) else tag) for part, mesh in parts.items()}
        for one in out.values(): one.joints = {k: one.transform @ p+one.position for k,p in places.items()}
        return out

    def model(self, model, pos=(0,0,0), clip=None, *, shapes=None, pose=None, heading=0, scale=1, color="#ffffff",
              emission=0, name=None, shadow=True, tag=0):
        """Add a model from a .glb, .gltf, .fbx, .obj, .stl or .ply file, by its path or by the name `./run.sh agent bring FILE` gave it. It
        plays its first clip unless `clip` names another, or lists some with `from` and `to` in seconds, or is
        "none". `shapes` sets its face shapes from 0 to 1 and `pose` turns bones in degrees on top of the clip.
        Give N positions, and headings if you like, for a crowd that moves as one. Returns its parts by name,
        each with the places of its `joints`."""
        from .models import load
        made, out = load(model), {}
        parts, nodes = made.at(self.t, clip, shapes, pose)
        name = name or self.fresh(re.sub(r"[^\w-]+", "-", Path(str(model)).stem), [parts[0][0]])
        many = np.ndim(pos) == 2
        turn = np.array([rotate(z=float(a)) for a in np.broadcast_to(heading, len(pos))]) if many else rotate(z=heading)
        turn = turn*(np.broadcast_to(np.asarray(scale, float), len(pos))[:, None, None] if many else np.asarray(scale, float))
        for part, mesh, M in parts:
            mark = tag.get(part, 0) if isinstance(tag, dict) else tag
            if many:
                key = f"{name}.{part}"
                if key in self.meshes: raise ValueError(f"Duplicate object name {key}")
                out[part] = Swarm(mesh, pos, color=color, emission=emission, tag=mark, shadow=shadow).placed(turn, M)
                self.meshes[key] = mesh; self.scene.objects.append(out[part]); continue
            one = out[part] = self.add(mesh, color, pos, name=f"{name}.{part}", shadow=shadow, tag=mark, emission=emission)
            one.transform, one.position = turn @ M[:3, :3], turn @ M[:3, 3]+one.position
        if not many:
            joints = {k: turn @ W[:3, 3]+np.asarray(pos, float) for k, W in zip(made.nodes, nodes)}
            for one in out.values(): one.joints = joints
        return out

    def text(self, text, pos=(0,0,0), size=1, font="Helvetica Neue Bold", *, depth=.12, bevel=.012, align="center",
             spacing=0, line=1.25, letters=False, heading=0, rot=(0,0,0), name=None, **look):
        """Stand solid letters in the scene, in any font on this computer by its name. `size` is the height of a capital
        in metres. `depth`, `bevel` and `spacing` are shares of it. Every "\\n" starts a line, `line` font sizes further
        down. `look` is what s.add takes: color, roughness, metallic, emission, shadow, tag. `letters=True` returns a
        list with one object for each letter, turning around its own middle, already where it belongs."""
        from .letters import singles, solid
        settings, turn = dict(font=font, depth=depth, bevel=bevel, align=align, spacing=spacing, line=line), (*rot[:2], rot[2]+heading)
        if not letters:
            return self.add(solid(text, **settings), pos=pos, scale=size, rot=turn, name=name, **look)
        name = name or f"text{len(self.meshes)}"
        return [self.add(mesh, pos=pos+rotate(*turn) @ middle*size, scale=size, rot=turn, name=f"{name}.{k}", **look)
                for k, (mesh, middle) in enumerate(singles(text, **settings))]

    def title(self, text, place="bottom", size=.05, color="#ffffff", opacity=1, **look):
        """Lay words on the finished picture: a title, a name or a caption. `place` is center, top, bottom left and so on,
        or (x, y) from 0 to 1 from the top left. `size` is the height of a capital as a share of the picture. Fade them
        with `opacity`. Also takes font, align, spacing, line and shade, the soft dark behind them."""
        from .titles import title
        self.scene.titles = [*getattr(self.scene, "titles", ()), title(text, place, size, color, opacity=opacity, **look)]

    def picture(self, source, pos=(0,0,0), width=1, glow=0, *, start=0, speed=1, height=None, corner=0, depth=.004, heading=0, rot=(0,0,0),
                roughness=.55, metallic=0, name=None, shadow=True, tag=0, traced=True):
        """Stand a picture in the scene, the middle of its lower edge at `pos`: a PNG or JPEG by its path, a Pillow
        image or a uint8 array of RGB or RGBA. A movie plays, from its second `start`, again and again. Lengths are
        metres and the height follows from the picture. The scene lights it like a print. `glow` makes it a screen, and
        1 shows it about as bright as it is."""
        from .pictures import panel, playing, shine
        source = playing(source, start+self.t*speed)
        return self.add(panel(source, width, height, corner, depth, roughness, metallic), pos=pos, rot=(*rot[:2], rot[2]+heading),
                        name=name, shadow=shadow, tag=tag, traced=traced, **shine(glow))

    def water(self, z=0, size=120, color="#072439", **kwargs):
        self.scene.reflection_z = z
        return self.add("box", color, (0, 0, z-.05), (size, size, .05),
                        reflection=1, shadow=False, **kwargs)


HOOKS = ("COMMON", "SKY", "MOVE", "MATERIAL", "SURFACE", "POST")


class Script:
    interval = Shot.interval                     # a frame beside a cut is drawn from its own side only

    def __init__(self, path, *, sound=False):
        if path == "-":
            file, filename = None, "<shot.py>"
            self.text = sys.stdin.buffer.read()
        else:
            file = Path(path).resolve(strict=True)
            if file.suffix != ".py":
                raise ValueError("Pass a trusted .py shot")
            filename, self.name = str(file), file.stem
            self.text = file.read_bytes()
            if str(file.parent) not in sys.path:
                sys.path.append(str(file.parent))       # a shot can import what lies beside it
        ran(file, self.text)
        module = {"__file__": filename, "__name__": "__shot__"}
        with redirect_stdout(sys.stderr):
            exec(compile(self.text, filename, "exec"), module)
        self.build = module.get("build")
        self.places = b".place(" in self.text           # a place wants more samples for its soft edges
        self.soft = self.has_focus = bool(re.search(rb"\bfocus\s*=(?!=|\s*(False|None)\b)", self.text))      # and so does an open lens
        self.score = module.get("score")
        self.soundtrack = module.get("SOUNDTRACK")
        if sound:
            return
        if not callable(self.build):
            raise ValueError("Define build(s, t) in your shot")
        self.data = dict(duration=module.get("DURATION", 4), aspect=module.get("ASPECT", "wide"))
        if not 0 < self.data["duration"] <= 3600 or self.data["aspect"] not in ("wide", "square", "portrait"):
            raise ValueError("Use 0 < DURATION <= 3600 and wide, square or portrait ASPECT")
        cuts = module.get("CUTS")
        if isinstance(cuts, (list, tuple)) and cuts and all(isinstance(at, (int, float)) for at in cuts):
            self.data["cuts"] = [{"at": float(at), "view": "camera"} for at in sorted(cuts) if 0 < at < self.data["duration"]]
        self.has_glsl = any(module.get("GLSL_"+name) for name in HOOKS)
        self.source, self.grips = self.shader(module), {}

    @staticmethod
    def shader(module):
        """The shader with the shot's own hooks in it, or None for the plain one."""
        if not any(module.get(name) for name in HOOKS):
            return None
        shader = CORE.read_text()
        for name in HOOKS:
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
        if any(re.search(r"\bclear\b", module.get(name) or "") for name in ("MATERIAL", "SURFACE")):
            shader += "\n// ASHEN_VEILED\n"                      # the host draws the depth of what light can pass through with care
        return shader.encode()

    def grip(self, name):
        """How a character holds things through this shot. Asked about another moment, the shot is built up to that character.
        Something may hang from the hand of one who came before, so those are posed as they are. Anybody else is posed
        for that moment alone, or two who are built in turns would ask about each other without end."""
        from .grasp import Asked, Grip
        def ask(t):
            t = min(max(t, 0), self.data["duration"])
            others = lambda k: self.grip(k) if k in self.order[:self.order.index(name) if name in self.order else None] else Grip(lambda t: None)
            with redirect_stdout(sys.stderr):
                try:
                    self.build(Stage(t, self.data["duration"], lambda k: None if k == name else others(k)), t)
                except Asked as found:
                    return found.args
        return self.grips.setdefault(name, Grip(ask))

    @cached_property
    def order(self):
        """The names of a shot as they are built at its start."""
        from .grasp import Grip
        stage = Stage(0, self.data["duration"], lambda k: Grip(lambda t: None))
        with redirect_stdout(sys.stderr):
            self.build(stage, 0)
        return list(stage.meshes)

    def frame(self, time):
        stage = Stage(time, self.data["duration"], self.grip)
        with redirect_stdout(sys.stderr):
            self.build(stage, time)
            stage.focused()
        self.meshes = stage.meshes
        self.triangles = sum(triangle_count(o.mesh)*getattr(o,"count",1) for o in stage.scene.objects)
        # A far that somebody chose stays. The usual one makes room for a large scene.
        return stage.scene, whole_view(stage.scene, stage.view, b"MOVE" in self.text) if stage.view.far == Camera.far else stage.view
