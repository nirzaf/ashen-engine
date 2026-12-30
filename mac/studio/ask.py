"""Answers about Ashen itself: `./run.sh agent describe s.text` or a question in plain words. Everything comes from what
is running here (the methods of a shot, the fields of a scene, the actions, the presets and the examples), so an answer
always fits this copy and nobody has to open the source."""
from collections import Counter, namedtuple
from difflib import get_close_matches
from functools import lru_cache, wraps
from importlib import import_module
import inspect
import json
import math
import re


# Scene fragments used by both the JSON shot and its Python example.
EFFECTS = {
    "weather":dict(weather="storm"),
    "water":dict(water="sea"),
    "volume":dict(volumes=dict(fire=dict(like="campfire",position=[-.7,0,0]))),
    "group":dict(materials=dict(finish=dict(color="#456680")),objects=dict(assembly={"build":1, "break":1.5,
        "objects":dict(block=dict(shape="box",material="finish"))})),
}


def effect(name, scene):
    if name=="group":
        group = scene["objects"]["assembly"]
        block = group["objects"]["block"]
        color = scene["materials"][block["material"]]["color"]
        return f'with s.group(build={group["build"]}, breaks={group["break"]}): s.add("{block["shape"]}", "{color}")'
    if name=="volume":
        return f's.volume({scene["volumes"]["fire"]!r})'
    return f's.{name}({scene[name]!r})'


# One line that works for everything a Python shot can call. s is the shot and t the time in seconds.
EXAMPLES = {
    **{name:effect(name,scene) for name,scene in EFFECTS.items()},
    "camera": "s.camera((0, -5+t, 1.6), (0, 0, 1), 40)",
    "fresh": 's.fresh("model")',
    "breeze": 's.breeze(0, 1)',
    "box": 's.box("#456680")',
    "cylinder": 's.cylinder("#456680")',
    "sphere": 's.sphere("#456680")',
    "ring": 's.ring("#d8a24a", metallic=.9)',
    "fly": 's.fly((-8, -9, 3), (6, 3, 2), "hero", via=[(-2, -6, 2)], at=[1.5])',
    "orbit": "s.orbit(6, 30+12*t, 15, (0, 0, 1))",
    "light": "s.light(time=17.5)",
    "lamp": 's.lamp((1, -1, 2.4), "#ffb070", 12, aim=(0, 0, 1), spread=50, show=True)',
    "add": 's.add("sphere", "#d8a24a", (0, 0, 1), .5, roughness=.2, metallic=1)',
    "blow": 's.blow("desk", at=.5, hit=(0, 0, .75), like="hammer")',
    "marks": 's.marks(3)',
    "swarm": 's.swarm("sphere", [(x, y, .1) for x in range(-5, 6) for y in range(12)], scale=.1, color="#7fd0ff", emission=2)',
    "mesh": 's.mesh([(0, 0, 0), (1, 0, 0), (0, 0, 1)], [(0, 1, 2)], "#ffffff")',
    "crowd": 's.crowd(24, who="winter", path=[[-7,0],[7,0]])',
    "measured": 's.measured("wave")',
    "person": 's.person((0, 0, 0), heading=20, cut="bun", smile=.4)',
    "bring": 's.bring("fox", (0, 0, 0), do=["wave"])',
    "place": 's.place("citadel")',
    "sculpt": 's.sculpt("traveler", do="wave", heading=10)',
    "text": 's.text("ASHEN", (0, 0, 0), .6, color="#ffd9a0", metallic=1, roughness=.25)',
    "title": 's.title("Chapter one", "bottom left", .04)',
    "picture": 's.picture("examples/places/citadel/picture.png", (0, 1, .5), 1.6, glow=1)',
    "floor": 's.floor("#8a8f96")',
    "float": 's.float(boat)',
    "city": 's.land("fjord"); s.city(town="harbour")',
    "building": 's.building(height=120, style="glass", seed=3)',
    "car": 's.car(color="#be1b15")',
    "land": 's.land("alps")',
    "plant": 's.plant("oak")',
    "season": 's.season("autumn")',
    "world": 's.world("after rain")',
    "ground": 's.ground("meadow")',
    "cover": 's.cover(s.plant("fir"), on="floor", count=500, seed=3)',
}
OWN = {"u": ("How far the shot has come, from 0 at its start to 1 at its end.", "s.camera((2-4*s.u, -8, 1.8), (0, 0, 1))"),
       "t": ("The time in seconds, the same t that build gets.", 's.add("sphere", pos=(0, 0, 1+.2*s.t))'),
       "duration": ("How long the shot lasts in seconds, from DURATION.", "left = s.duration-s.t"),
       "scene": ("The Core scene behind the shot, for what has no call of its own. scene.objects lists all that was added.", "s.box(); s.scene.objects[-1].casts_shadow = False"),
       "view": ("The camera as it stands now, with eye, target, fov, near, far and roll.", "x, y, z = s.view.eye"),
       "meshes": ("Every mesh so far by the name of its object.", 's.sphere(name="planet"); points = s.meshes["planet"].positions')}
# What a shot imports for itself: where it lives, what it is for, its calls and a shot that works.
HELPERS = {
    "studio.body": ("Measured people in smooth suits. Try describe body athlete.", ("body","stride","walkers","Body.pose","Body.draw","Body.join","Body.distance"),
                    'from studio.body import body\nDURATION = 3\nb = body("athlete",head=True)\ndef build(s,t):\n    s.camera((1,-4,1),(0,0,.95),31)\n    b.pose(t/1.04,walk=True).draw(s)'),
    "studio.cloth": ("Cloth and strands that hang, blow in the wind and slide over bodies. Simulated once, then posed at any time.",
                     ("sheet", "weave", "rib", "triangles", "Cloth", "Cloth.step", "Cloth.record", "Fabric", "Fabric.mesh"), """from functools import cache
import numpy as np
from studio.cloth import Cloth, Fabric, sheet, triangles, weave

DURATION = 4
POINTS, QUADS = sheet(1.5, 1, 31, 21)

@cache
def banner():
    links, give = weave(POINTS, QUADS)
    free = np.ones(len(POINTS)); free[:31] = 0          # the top row stays where it is
    cloth = Cloth(POINTS+[0, 0, 2], links, faces=triangles(QUADS), freedom=free, give=give, weight=.45/len(POINTS))
    return cloth.record(DURATION, wind=lambda t: (.6, 2+2*np.sin(2*t), 0)), Fabric(QUADS, len(POINTS))

def build(s, t):
    s.camera((-1.5, -4, 1.6), (0, 0, 1.5), 36)
    s.light(time=15)
    pose, fabric = banner()
    s.add(fabric.mesh(pose(t), "#a02018"))"""),
    "studio.swarm": ("A rotation of its own for every copy of s.swarm.", ("turns",), """import numpy as np
from studio.swarm import turns

PLACES = np.array([(x, y, 0) for x in range(-3, 4) for y in range(5)], float)

def build(s, t):
    s.camera((0, -7, 3), (0, 1, 0), 40)
    s.light(time=15)
    s.swarm("box", PLACES, turns((0, 0, 1), np.arange(len(PLACES))*.2+t), scale=.3)"""),
}
SHOT = {
    "DURATION": "How long the shot lasts, in seconds. DURATION = 6",
    "ASPECT": 'wide, square or portrait. ASPECT = "wide"',
    "CUTS": "Movies find camera cuts by themselves. Name the seconds only when the scene changes and the camera stays. CUTS = [2, 4.5]",
    "build": "def build(s, t): draws one moment. It runs for every sample, so make everything from t and nothing from the last frame.",
    "HAND": 'Changes laid over the shot by name, before any call runs. HAND = {"town": {"neon": .6}, "tube-1, tube-2": {"color": "#00c0ff"}, "light": {"haze": .2}, "crowd.12": False}. '
            "A name is what name= says, or camera, light, world, or item3 as the stage counts what has no name. A comma goes between several names and * stands for any part of one. "
            "Something you called light yourself is objects.light. What HAND sets stays still where the script moves it.",
    "SOUNDTRACK": "Sound that belongs to this shot, as in --mix.",
}
ALIKE = {"word": "text title", "words": "text title", "letter": "text", "logo": "picture text", "caption": "title", "subtitle": "title", "credit": "title",
         "dent": "blow marks", "scratch": "blow claw", "scar": "blow marks", "crater": "blow stone", "chip": "blow brittle", "gouge": "blow claw", "strike": "blow", "punch": "blow", "gunshot": "blow bullet", "bullet": "blow", "hammer": "blow",
         "shatter": "break hit", "fracture": "break pieces", "assemble": "build pieces beat", "collapse": "break pieces",
         "photo": "picture", "image": "picture", "jpg": "picture", "png": "picture", "screen": "picture glow", "video": "movie film", "blur": "focus aperture lens",
         "longer": "whole shots", "chrome": "metallic roughness", "bokeh": "focus aperture lens", "dof": "focus aperture lens", "depth": "focus aperture", "glow": "emission bloom", "shine": "emission metallic roughness", "neon": "emission lamp",
         "sky":"light bodies layers", "planet":"bodies ring", "mist":"layers fog", "underwater":"light water", "fog": "fog air", "haze": "light fog", "visibility": "light haze", "daylight": "light time", "cloud": "light clouds", "beam": "air lamp", "hologram": "clear material", "transparent": "transmission clear glass", "see-through": "transmission clear glass",
         "people": "crowd person", "crowd": "crowd", "meadow": "plant grass cover", "grove": "plant cover", "grass": "plant cover wind", "forest":"plant cover", "tree":"plant", "rocks":"plant boulder", "many": "swarm copies", "instance": "swarm copies", "duplicate": "copies", "clone": "copies", "fence": "copies along", "follow": "tracks", "chase": "follow tracks", "human": "person sculpt", "character": "person sculpt bring",
         "waterfall":"land falls", "stream":"land brook", "reed":"ground shore", "leaf":"plant whorl", "mountain":"land alps",
         "flag": "cloth", "banner": "cloth", "curtain": "cloth", "woman": "person sculpt", "man": "person sculpt", "talk": "speech mouth", "lipsync": "speech mouth", "walk": "motion route move", "fbx": "model", "glb": "model export", "gltf": "model export", "usdz": "export", "usd": "export", "blender": "export model", "unity": "export", "unreal": "export", "godot": "export", "threejs": "export", "iphone": "export usdz",
         "musician":"instrument", "foggy":"fog", "lit":"lamp", "shadow":"softness", "cup":"mug", "jog":"run", "sprint":"run", "speak":"speech dialogue", "speaking":"speech dialogue", "bright":"power lamp", "brightness":"power", "dark":"exposure bodies", "lens":"focus camera", "tilt":"roll", "recording":"clips", "effect":"cues impacts", "speaker":"dialogue focus", "moving":"motion follow", "quieter":"gain music", "softer":"softness", "soften":"softness", "shaft":"air", "sideways":"roll", "vertex":"move", "vertices":"move", "flight": "fly camera", "drone": "fly camera bank", "avoid": "fly clearance",
         "orbit": "around way", "circle": "around", "keyframe": "tracks", "row": "copies", "grid": "copies", "blocked": "seen hides", "occluded": "seen hides", "hidden": "seen hides", "cutoff": "found framing",
         "spectacles": "glasses", "eyeglasses": "glasses", "wrinkle": "skin age", "blemish": "skin", "freckle": "skin", "smoke": "smoke plume", "chimney": "smoke",
         "music": "soundtrack sound score", "audio": "sound soundtrack", "song": "sound soundtrack", "voice": "speech dialogue", "slow-motion": "speed fps", "slowmo": "speed fps",
         "sides": "several folder pictures", "angles": "several folder pictures sides", "turnaround": "several folder pictures sides", "4k": "size", "resolution": "size", "fast": "quality draft", "shake": "camera", "zoom": "fov camera", "join": "film shots", "edit": "film patch",
         "transition": "fade dissolve cut film", "folder": "film pictures", "rain": "spray swarm", "snow": "swarm dust", "particle": "sparks swarm dust", "ocean": "water", "sea": "water",
         "cyberpunk": "neon city", "futuristic": "neon glass city", "medieval": "timber gothic town", "skyscraper": "skyline city", "downtown": "city", "suburb": "town village", "lake": "land water fjord", "snowcapped": "land alps snow",
         "mirror": "reflection metallic", "color": "material color", "colour": "material color", "sun": "light", "night": "light stars zenith", "shader": "hook material surface metal"}
PLAIN = set("a an the i to do does how can of in on for and or my me is it its with make want what which use using get have from be that this so at by as add put set "
            "ashen shot scene there some them where you your into out up".split())


def words(text):
    out = []
    for w in re.findall(r"[a-z0-9][a-z0-9-]*", re.sub(r"([a-z])([A-Z])", r"\1 \2", text).lower().replace("_", " ")):
        for end in () if w == "glasses" else ("ings", "ing", "ies", "es", "s", "ed"):
            if len(w) > len(end)+2 and w.endswith(end) and not w.endswith("ss"):
                w = w[:-len(end)]+("y" if end == "ies" else ""); break
        if w.endswith(("nn","pp","tt")): w = w[:-1]
        if w.endswith("y") and len(w) > 3: w = w[:-1]+"i"               # copy and copies, body and bodies
        out.append(w.rstrip("e") if len(w) > 3 and not w.endswith("ee") else w)
    return out


def shown(value):
    return f"({', '.join(f'{v:g}' for v in value)})" if isinstance(value, tuple) and all(isinstance(v, (int, float)) for v in value) else repr(value)


def called(name, f, skip=()):
    """How something is called, with all it takes, and what it says about itself."""
    given, star = [], False
    for p in inspect.signature(f).parameters.values():
        # What is skipped is only ever said by name. Leaving out one that is said by its place would move the rest.
        if p.name == "self" or p.name in skip and p.kind is p.KEYWORD_ONLY:
            continue
        if p.kind is p.KEYWORD_ONLY and not star:
            given.append("*"); star = True
        given.append(("**" if p.kind is p.VAR_KEYWORD else "*" if p.kind is p.VAR_POSITIONAL else "")+p.name+("" if p.default is p.empty else "="+shown(p.default)))
    return f"{name}({', '.join(given)})", " ".join((inspect.getdoc(f) or "").split())


def helper(where):
    """What a shot can import, with every call in it."""
    about, calls, example = HELPERS[where]
    out = []
    for name in calls:
        f = import_module(where)
        for word in name.split("."):
            f = getattr(f, word)
        out.append(". ".join(filter(None, called(name, f))))
    return {"about": about, "import": f"from {where} import "+", ".join(n for n in calls if "." not in n), "calls": out, "example": example}


def method(name, skip=()):
    """How to use something on s, with a line that works."""
    if name in OWN:
        return {"name": "s."+name, "about": OWN[name][0], "example": OWN[name][1]}
    from .direct import Stage
    call, text = called("s."+name, getattr(Stage, name), skip)
    if name=="model":
        line = f's.model({model_name()!r}, (0, 0, 0), heading=30)'
    elif name in EXAMPLES:
        line = EXAMPLES[name]
    else:
        args = [f"{k}=1" for k,p in parameters(name).items() if p.default is p.empty]
        line = f"s.{name}({', '.join(args)})"
    out = {"call": call, "example": line}
    if text:
        out["about"] = text
    if name in ("box","cylinder","sphere","ring"):
        out["about"] = SIZES[name][0]
    if name == "person":
        from .schema import PERSON
        out["settings"] = {k: v.get("default", "auto") for k, v in PERSON["properties"].items()}
        out["motion"] = "idle, walk (1.12 m/s), run (2.53 m/s) or route=[{'walk':2}, {'turn':90}]. See describe person FIELD for ranges."
    if name == "add":
        from .direct import OWN as special
        from .schema import SHAPES
        out["shapes"] = [k for k in SHAPES if k not in special]
    if name in ("floor","water","text","mesh","swarm","title"):
        source = passed(name)
        skip = {"shape","tube","seed","count","splashes","drop"}
        if name != "mesh": skip.update(("pos","scale","rot"))
        if name == "water": skip.update(("shadow","reflection"))
        skip.update(inspect.signature(getattr(Stage, name)).parameters)
        out["options"] = {k: p.default for k,p in inspect.signature(source).parameters.items()
                          if p.default is not p.empty and k not in skip}
    return out


# What fits in a frame: size at scale one, distance back, height of eye and of target.
SIZES = {
    "sphere": ("Ball centred at pos, radius 1 m. Scale is its radius in metres.", 4, 1, 0),
    "ring": ("Flat torus in XY centred at pos, radius 1 m to the tube centre. Scale is that radius. Rotate 90 about X to stand it up.", 3, 2, 0),
    "box": ("1 m cube standing on pos, the centre of its base. Scale is the full size in metres: width X, depth Y, height Z.", 2.6, 1.3, .5),
    "cylinder": ("Upright drum standing on pos, the centre of its base. Scale is the full size in metres: width X, depth Y, height Z, all 1 at first.", 2.4, 1.3, .5),
    "plant": ("An oak stands 10 m tall, its root at position.", 19, 1.6, 5),
    "terrain": ("2 m square, valley along Y at Z=0. Ridges rise toward X=±1. Look along +Y from inside the tile. Start with Z scale below half the X scale for an open sky.", 13, .62, 2.65),
    "building": ("Stands on position. Use build or break, groups and copies.", 202, 42, 58),
    "car": ("4.7 m long, 1.9 m wide. kind takes a name or a row of your own, see describe car sports. Use along on its position track.", 6, 1.4, .77),
    "city": ("In JSON give one of town, size, height, traffic, people, bustle, wet, snow, square or blocks. Without them it is a small tile of plain towers, 2 m square.", 46, 2.1, 6),
    "sparks": ("Looping 1 s fountain from position toward +Z, about .5 m high. Give it emission.", 1.4, .38, .25),
    "mug": ("Hollow cup, base at position, .16 m high, radius .048 m, handle at +X.", .35, .18, .08),
    "carrier": ("Hollow bowl, base at position, .16 m high, radius .15 m, handles at ±X.", .55, .28, .07),
    "bottle": ("Open bottle, base at position, .246 m high, radius .045 m. Neck points up.", .5, .16, .12),
    "key": ("Skeleton key lying flat in XY, .12 m long, teeth toward +X.", .14, .16, 0),
    "pool": ("Rippling square, 3 m across in XY, centred at position. Scale XY for footprint.", 2.5, 1.6, 0),
    "spray": ("Droplets arc up about .2 m from splash XY in local metres. Needs splashes.", .55, .21, .09),
    "reeds": ("Grass rooted on a 1 m square in XY, .16 to .65 m tall. Bends with wind.", 1.4, .45, .29),
    "dust": ("Drifting specks in a 1 m cube rising from position. Wind moves them in XY.", 1.7, .55, .45),
    "smoke": ("Soft plume rising about 1 m along Z, blown by XY wind.", 2.2, .67, .55),
    "crowd": ("", 7, 1.6, 1), "measured": ("", 3.6, 1.2, 1), "person": ("", 3.6, 1.2, .87), "text": ("", 4, .54, .3), "picture": ("", 2.6, 1, .95),
    "figure": ("Height from the picture import, front toward -Y. The fox is .9 m tall.", 2, .6, .44),
    "sculpture": ("Parts in cm, placed in metres. The traveler stands facing -Y.", 3.8, 1.15, .9),
    "model": ("Size and front come from the import. Use the name from ./run.sh agent bring FILE.glb.", 4, 1.4, .85),
    "place": ("Use the picture's eye height in metres. For citadel it is 2.2.", 0, 2.2, 2.2),
}


def with_models(function):
    """A running guide's examples and search index change with the installed models."""
    @lru_cache(maxsize=2)
    def cached(version, *args, **kwargs): return function(*args, **kwargs)
    @wraps(function)
    def current(*args, **kwargs):
        from .models import HOME
        from .once import stamp
        return cached(stamp(HOME), *args, **kwargs)
    return current


@with_models
def model_name():
    from .models import names
    return next(iter(names()), None)


@with_models
def unavailable(backend):
    from .agent import PLACE
    out = {"figure":PLACE, "bring":PLACE} if backend and not getattr(backend,"places",False) else {}
    if not model_name(): out["model"] = "First run ./run.sh agent bring FILE.glb. Use the name it returns."
    return out


def recipe(name):
    """One small scene in each language, with the fields that belong to this shape."""
    from .direct import OWN, Stage
    from .schema import BARE, OBJECT, SHAPES, USED_BY
    shape = next((k for k,v in OWN.items() if v == name), name)
    kind = shape if shape in SHAPES else "sphere"
    about, back, high, aim = SIZES.get(kind, ("", 4, 1, 0))
    call = OWN.get(shape, name if name in methods() else "add")
    skip = {k for k,allowed in USED_BY.items() if kind not in allowed} if shape in SHAPES else set()
    out = method(call, skip if call=="add" or call in ("box","ring","sphere","cylinder") else ())
    if shape in SHAPES:
        params = inspect.signature(getattr(Stage, call)).parameters
        defaults = {k: p.default for k,p in params.items() if p.default is not p.empty}
        defaults.update(position=[0]*3, rotation=[0]*3, scale=[1]*3, casts_shadow=kind!="smoke",
                        count={"city":225,"sparks":512}.get(kind,256), person={}, life=None if kind=="sculpture" else 1)
        out["fields"] = {k: "required" if k in ("shape","material",kind) and k!="person" else defaults.get(k)
                         for k in OBJECT if k!="objects" and k not in skip}
        if kind in BARE:
            out["fields"]["material"] = None
        if kind in unavailable(None):
            out.pop("example",None)
            out["about"] = unavailable(None)[kind]
            return out
        if about: out["about"] = about+(" "+out["about"] if kind in OWN else "")
        if call == "add":
            out.pop("shapes")
            out["example"] = f's.add("{kind}", "#456680")'
    eye, target = (round(.23*back,3), -back, high), (0, 0, aim)
    if kind == "place": target = (0, 8, aim)
    if kind == "city": eye, target = (0,-back,high), (0,0,aim)
    if kind == "terrain": eye, target = (0,-back,high), (0,14,aim)
    material = dict(color="#456680",roughness=.55)
    item = dict(shape=kind, material="finish")
    scene = dict(version="1", duration=2, light=dict(time=15), camera=dict(eye=eye, target=target, fov=38),
                 materials=dict(finish=material), objects=dict(subject=item))
    line, extra = out["example"], ""
    if kind == "land":
        from .land import LANDS
        out["rows"] = list(LANDS)
        out["fields"].update(material=None,land="alps")
        eye,target = (0,-90,3),(0,2600,700)
        scene["camera"].update(eye=eye,target=target)
        scene["light"].update(time=10)
        item.pop("material")
        item.update(land="alps")
    if kind == "plant":
        item.pop("material")
        item.update(kind="oak")
        out["fields"]["material"] = None
        scene["materials"].pop("finish")
    if kind == "terrain":
        item.update(position=[0,6,-.8],scale=[24,30,9],seed=14)
        material.update(color="#274249")
        line = 's.add("terrain", "#274249", (0,6,-.8), (24,30,9), seed=14)'
        extra = EXAMPLES["water"]
        scene.update(EFFECTS["water"])
    if kind == "city":
        item.update(seed=8,wet=True,blocks={"1,1":"park"})
        scene["light"] = dict(time=18.4)
    if kind in ("building","city"):
        from .urban import STYLES,TOWNS,ROOMS,ROOFS,PARTS,DISTRICTS,SIGNS,LIGHTS,ROOFTOP,STACK
        from .schema import WARES,LAID
        from .traffic import FLOW
        out["rows"] = {k:list(v) for k,v in dict(building=STYLES,town=TOWNS,room=ROOMS,roof=ROOFS,part=PARTS,block=DISTRICTS,sign=SIGNS,lights=LIGHTS,rooftop=ROOFTOP,stack=STACK,flow=FLOW,ware=WARES,laid=LAID).items()}
    if kind=="building": item.update(height=120,style="glass",seed=3)
    if kind=="car": item.update(color="#be1b15")
    if kind == "ring": material.update(color="#d8a24a", metallic=.9)
    if kind == "crowd":
        item.pop("material")
        item.update(count=24,who="winter",path=[[-7,0],[7,0]])
        out["fields"].update(material=None,count=40)
    if kind == "measured":
        item.update(goal="wave")
        out["fields"].update(material=None,physique="athlete")
    if kind == "person":
        material.update(color="#286776")
        out["about"] = "Material is optional for a person. "+out["about"]
    if kind == "text": material.update(color="#ffd9a0", metallic=1, roughness=.25)
    if kind in ("mug","carrier","bottle","key"):
        material.update(color="#efa959",metallic=.85,roughness=.22)
        line = f's.add("{kind}", "#efa959", metallic=.85, roughness=.22)'
    if kind in ("sparks","dust"):
        material.update(color="#ffac42", emission=4)
        line = f's.add("{kind}", "#ffac42", emission=4)'
    if kind=="spray": scene["duration"] = .24
    if kind in ("pool","spray"):
        item["splashes"] = [dict(at=0,xy=[0,0])]
        line = f's.add("{kind}", "#456680", splashes=[{{"at":0,"xy":[0,0]}}])'
        out["preview"] = "--at .12"
    if kind in OWN:
        item.update({"person":dict(rotation=[0,0,20],person=dict(cut="bun",smile=.4)), "text":dict(text="ASHEN",size=.6),
                     "picture":dict(picture="examples/places/citadel/picture.png",width=1.6,glow=1,position=[0,1,.5]),
                     "figure":dict(figure="fox",do=["wave"]), "sculpture":dict(sculpture="traveler",do="wave",rotation=[0,0,10]),
                     "place":dict(place="citadel"), "model":dict(model=model_name(),rotation=[0,0,30])}.get(kind,{}))
    if shape not in SHAPES:
        eye, target = (0,-5,1.6), (0,0,1)
        scene["camera"] = dict(eye=eye,target=target,fov=40)
        item.update(position=[0,0,1],scale=[.5]*3)
        material.update(color="#d8a24a",roughness=.2,metallic=1)
        if name=="fly":
            scene["objects"] = dict(hero=scene["objects"].pop("subject"))
            scene["camera"] = dict(eye=(-8,-9,3),target=target,fov=45,fly=dict(to=(6,3,2),subject="hero",via=[(-2,-6,2)],at=[1.5]))
        if name in EFFECTS: scene.update(EFFECTS[name])
        if name not in ("mesh","add","swarm","group"): extra = EXAMPLES["add"]
        if name=="lamp": scene["lamps"] = dict(key=dict(position=[1,-1,2.4],color="#ffb070",power=12,aim=target,spread=50,show=True))
        if name=="light": scene["light"] = dict(time=17.5)
        if name=="orbit": scene["tracks"] = {"camera.eye":[[2,{"around":target,"turn":24}]]}
        if name=="camera": scene["tracks"] = {"camera.eye":[[0,eye],[2,[0,-3,1.6]]]}
        if name=="swarm": item.update(position=[-1,0,1],scale=[.1]*3,copies=dict(count=11,step=[.2,0,0]))
        if name=="title": item.update(shape="text",text="Chapter one")
        if name in ("title","mesh","swarm"):
            out["alternative"] = "Python only. JSON shows "+{"title":"solid letters","mesh":"a stock shape","swarm":"a row with copies"}[name]+"."
    if name in ("plant","ground"):
        from .grow import KINDS,GROUNDS
        out["rows"] = list(KINDS if name=="plant" else GROUNDS)
    if name=="world":
        from .schema import WORLDS
        out["rows"] = list(WORLDS)
        scene.update(world="after rain",camera=dict(eye=(-2,-40,1.9),target=(1,0,5.5),fov=42))
        scene.pop("light")
        scene["objects"]["subject"] = dict(shape="city",material="finish",seed=5,height=22)
        return dict(out,json=scene,python='DURATION = 2\ndef build(s,t):\n    s.camera((-2,-40,1.9),(1,0,5.5),42)\n    '+line+'\n    s.city(seed=5,height=22)')
    if name=="season":
        from .grow import SEASONS
        out["rows"] = list(SEASONS)
        scene["season"] = "autumn"
        scene["objects"]["subject"] = dict(shape="plant",kind="oak",height=2)
        extra = 's.plant("oak", height=2)'
    if name=="ground":
        scene["objects"]["subject"] = dict(shape="box",material="finish",position=[0,0,-.05],scale=[120,120,.05],ground="meadow")
        scene["materials"]["finish"] = dict(made="grass")
    if name=="cover":
        eye,target = (0,-42,14),(0,0,4)
        scene["camera"] = dict(eye=eye,target=target,fov=42)
        scene["objects"]["subject"] = dict(shape="plant",kind="fir",cover=dict(on="base",count=500,seed=3))
        scene["materials"].pop("finish")
        extra = ""
    if name in ("blow","marks"):
        eye, target = (.1,-.4,1), (0,0,.75)
        scene["camera"] = dict(eye=eye,target=target,fov=40)
        scene["light"] = dict(time=17)
        scene["materials"]["finish"] = dict(made="oak")
        scene["objects"] = dict(desk=dict(shape="box",material="finish",scale=[1.2,.8,.75],blows=[{"at":.5,"hit":[0,0,.75],"like":"hammer"}]))
        extra = 's.box(scale=(1.2,.8,.75), made="oak", name="desk")'
        if name=="marks":
            scene["marks"] = 3
            extra += "\n    "+EXAMPLES["blow"]
        out["rows"] = list(books()["blow"])
        out["preview"] = "--at 1"
    if name=="float":
        extra = 's.water("lake")\n    boat = s.box("#d8a24a", scale=(.6,1,.2))'
        out["alternative"] = "Python only. Use s.float after s.water to follow the waves."
    if name=="fly": extra = extra[:-1]+', name="hero")'
    camera = "" if name in ("camera","orbit","fly") else f"s.camera({eye}, {target}, {scene['camera']['fov']})"
    light = "" if name=="light" else f's.light(time={scene["light"]["time"]})'
    grounded = name=="cover" or kind in ("plant","car","building","mug","carrier","bottle","key","box","cylinder","person","measured","crowd","sculpture","figure","reeds","text")
    if grounded or name=="floor":
        scene["objects"]["base"] = dict(shape="box",material="base",position=[0,0,-.05],scale=[120,120,.05],casts_shadow=True)
        scene["materials"]["base"] = dict(color="#384453" if grounded else "#8a8f96",roughness=.55)
    lines = [camera, light, 's.floor("#384453")' if grounded else "", extra, line]
    if name!="float": out["json"] = scene
    out.update(example=line, python=f"DURATION = {scene['duration']}\ndef build(s, t):"+"".join("\n    "+q for q in lines if q))
    return out


def rang(schema):
    if "enum" in schema:
        return "one of "+", ".join(map(str, schema["enum"])) if schema.get("type") != "boolean" else " or ".join(str(q).lower() for q in schema["enum"])
    if "anyOf" in schema:
        return " or ".join(dict.fromkeys(filter(None, map(rang, schema["anyOf"]))))
    if "exclusiveMinimum" in schema:
        return f">{schema['exclusiveMinimum']}"
    if "exclusiveMaximum" in schema:
        return f"{schema.get('minimum','any')} to <{schema['exclusiveMaximum']}"
    if "type" in schema and schema["type"]=="array":
        lo,hi = schema.get("minItems",0),schema.get("maxItems","any")
        return f"{lo}" + (f"..{hi}" if lo!=hi else "")+" × "+(rang(schema.get("items",{})) or "value")
    if "pattern" in schema: return schema["pattern"]
    if "maxLength" in schema: return f"up to {schema['maxLength']} characters"
    if "maxProperties" in schema: return f"{schema.get('minProperties',0)}..{schema['maxProperties']} entries"
    if "minimum" in schema:
        return f"{schema['minimum']} to {schema.get('maximum', 'any')}"
    return schema.get("type", "")


def passed(name):
    """What takes the settings that a call of a shot only passes on."""
    from .direct import Stage
    from .swarm import Swarm
    from .titles import title
    return {"swarm": Swarm, "title": title}.get(name, Stage.add)


def methods():
    from .direct import Stage
    return [k for k in vars(Stage) if not k.startswith("_") and callable(getattr(Stage,k))]


def names():
    """All that a shot can say after s."""
    return [*methods(), *OWN]


def shot(backend=None):
    """Everything a Python shot can use, on one page."""
    from .direct import HOOKS
    about = {}
    absent = unavailable(backend)
    for name in names():
        if name in absent: continue
        about["s."+name] = method(name)["example"]
    return {"file": 'DURATION = 6\n\ndef build(s, t):\n    s.camera((0, -5, 1.6), (0, 0, 1))\n    s.light(time=15)\n    s.add("sphere", "#d8a24a", (0, 0, 1+.2*t), .5, metallic=1)',
            "s": about, "beside build": dict(SHOT, **{n:text for n,(text,_) in HOOKS.items()}), "more": "./run.sh agent describe s.text gives every argument. A question in plain words works too.",
            "draw": "./run.sh shot FILE.py preview --at 0"}


def fields(roots):
    """Visit shared schema nodes at their shortest path, including maps, arrays and alternatives."""
    pending, seen, found = list(roots.items()), set(), {}
    for path, spec in pending:
        if id(spec) in seen: continue
        seen.add(id(spec))
        for key, q in spec.get("properties", {}).items():
            name = path+"."+key
            found.setdefault(name,{})[id(q)] = (q,key in spec.get("required",()))
            pending.append((name,q))
        if isinstance(inner := spec.get("additionalProperties"), dict):
            pending.append((path+".ID", inner))
        if "items" in spec: pending.append((path, spec["items"]))
        pending.extend((path,q) for q in spec.get("anyOf", ()))
        pending.extend((path+"."+str(i),q) for i,q in enumerate(spec.get("prefixItems", ())))
    for path,branches in found.items():
        specs, required = zip(*branches.values())
        yield path, specs[0] if len(specs)==1 else {"anyOf":list(specs)}, all(required)


def short(text, most):
    if len(text) <= most: return text
    return text[:most].rsplit(" ",1)[0]+" …"


def units(key, q):
    if "units" in q: return q["units"]
    if key in ("duration","seconds","release","start","end","at","every","attack") and q.get("type")=="number": return "s"
    if key in ("heading","azimuth","elevation","roll","rotation","rot","sun","fov","tilt","incline"): return "degrees"
    if key in ("position","pos","target","eye","aim","far","clearance","focus","reflection_z","z","area_position"): return "m"
    if key=="near" and not q: return "m"
    if key in ("meet","flight","walk","tread","rise") and q.get("type")!="string": return "m"
    if key in ("kg","load_kg"): return "kg"
    if key=="gravity": return "m/s²"
    if key=="wind": return "m/s"
    if key=="fps": return "frames/s"
    if key in ("hz","end_hz"): return "Hz"
    about = q.get("description","")
    if " in mm" in about: return "mm"
    if " in cm" in about: return "cm"
    if " in degrees" in about: return "degrees"
    if " in metres" in about: return "m"
    if " in seconds" in about: return "s"
    if " in stops" in about: return "stops"
    if q.get("minimum")==0 and q.get("maximum")==1: return "fraction"
    return None


def sample(q, key="", section=""):
    """Start with the schema, preferring a given example over a boundary value."""
    if q.get("examples"): return q["examples"][0]
    if "enum" in q: return q["enum"][0]
    if "default" in q: return q["default"]
    if "anyOf" in q and "properties" not in q: return sample(q["anyOf"][0],key,section)
    kind = q.get("type")
    if kind=="null": return None
    if kind=="boolean": return True
    if kind=="string":
        if pattern := q.get("pattern"):
            if "#" in pattern: return "#ffbb88"
            if m := re.match(r"\^\(([a-z]+)\|",pattern):
                return m[1]+("-aaaaaaaa" if "-" in pattern and "{8}" in pattern else "")
            if pattern.startswith(r"^(\d"): return "1"
        book = section if key in ("like","kind") else key
        if rows := books().get(book): return next(iter(rows))
        return "hero"
    if kind=="object":
        needs = q.get("oneOf",q.get("anyOf",[q]))[0].get("required",())
        return {k:sample(q["properties"][k],k,key) for k in needs}
    if kind=="array":
        if "prefixItems" in q: return list(map(sample,q["prefixItems"]))
        return [sample(q.get("items",{}))]*max(q.get("minItems",0),min(1,q.get("maxItems",1)))
    return max(q.get("minimum",0),min(1,q.get("maximum",1)))


def hit(name, where, names, example, default=None, limits=None, unit=None, about=""):
    out = dict(name=name,where=where,names=names,units=unit,default=default,limits=limits,example=example)
    if about: out["about"] = short(about,112)
    return out


def parameters(name):
    from .direct import Stage
    return {k:p for k,p in inspect.signature(getattr(Stage,name)).parameters.items()
            if k!="self" and p.kind not in (p.VAR_POSITIONAL,p.VAR_KEYWORD)}


@lru_cache(maxsize=1)
def calls():
    return {name:parameters(name) for name in methods()}


@lru_cache(maxsize=2)
def switches(backend=None):
    from .agent import arguments
    return {p.dest:p.option_strings for p in arguments([],backend=backend)._actions if p.option_strings}


@with_models
def shapes():
    from .agent import GUIDE
    from .schema import SHAPES
    fragments = {"scene.tracks":GUIDE["animate"]}
    absent = unavailable(None)
    rows = {name:recipe(name) for name in SHAPES if name not in absent}
    for name,q in rows.items():
        if name=="box":
            for key,value in q["json"].items():
                fragments["scene."+key] = {key:value}
            fragments["object.objects"] = fragments["scene.objects"]
        for obj in q["json"]["objects"].values():
            for key,value in obj.items():
                if key!="material": fragments.setdefault("object."+key,{key:value})
    return rows,fragments


@lru_cache(maxsize=1)
def examples():
    """tools/describe.py keeps the checked fragments that need more than their field schema."""
    from pathlib import Path
    from .agent import ACTIONS, SECTIONS, within
    from .schema import record
    out = {}
    for path,part in json.loads(Path(__file__).with_name("samples.json").read_text()).items():
        head,*words = path.split(".")
        q = SECTIONS.get(head) or record(ACTIONS[head][1])
        for word in words:
            q = next((v for _,v in within(q,word)),None)
            if q is None: break
        if q is not None: out[id(q),words[-1]] = part
    return out


def field(path, q, required, backend=None, *, mapped=False):
    from . import sound
    from .agent import ACTIONS
    from .direct import LAMP_POWER_MAX, OWN as special
    from .nature import WATER_BASE, WEATHER_BASE, VOLUME_BASE
    from .scene import Surface
    from .schema import TOLD, SAID, LAMP_GUIDE, USED_BY
    head, *middle, key = path.split(".")
    section = head if not middle else middle[-1]
    method = {"material":"add","object":"add","town":"city"}.get(section,section)
    option = {"position":"pos","rotation":"rot","casts_shadow":"shadow","break":"breaks"}.get(key,key)
    p = calls().get(method,{}).get(option)
    default = q.get("default")
    limits = rang(q)
    if len(limits)>95: limits = short(limits,75)+" (describe "+path+")"
    example = {key:sample(q,key,section)}
    if head in ("scene","object") and not middle: example = shapes()[1].get(path,example)
    names, where = [path], "JSON"
    if head=="object" and not middle and key in USED_BY:
        for shape in USED_BY[key]:
            call = special.get(shape,shape)
            if option in calls().get(call,{}):
                names.append(f"s.{call}.{option}")
        if len(names)>1: where = "JSON/Python"
        if key=="count":
            limits = "1 to 10,000 for crowd. 1 to 4,000 for "+", ".join(USED_BY[key][1:])+"."
        else:
            limits += " on "+", ".join(USED_BY[key])
    if head=="scene" and key in calls():
        names.append("s."+key)
        where = "JSON/Python"
    if head in ACTIONS:
        flags = switches(backend)
        from .quality import PRESETS
        if head in ("render","preview","board") and not middle:
            default = PRESETS["film"].get(key, default)
            if key=="quality": default = "film"
        if not middle: names.extend(flags.get(key,()))
        if (middle or [key])[0] in (*sound.OPTIONS,*sound.LOCAL):
            where = "JSON/Python"
            names.append("SOUNDTRACK."+path.split(".",1)[1])
        if head in ("render","preview","board") and key in flags and not middle: where = "JSON/Python"
        if key=="soundtrack": example = {key:"auto"}
        if key=="scene": example = {key:"start"}
    elif head not in ("filmed","shot","way"):
        if p or head in ("person","world","town","city","volume","water","weather","season","light","lamp","material") or middle and head=="object":
            where = "JSON/Python"
            if p:
                names.append(f"s.{method}.{option}")
                if default is None and not required and p.default is not p.empty: default = p.default
            elif head=="person": names.append("s."+path)
        if section=="light":
            from .scene import Scene, Sun
            if default is None:
                default = getattr(Sun,key,getattr(Scene,key,None))
            if key=="like": example = {key:next(iter(books()["sky"]))}
        if section=="material":
            default = getattr(Surface,key,default)
            if key=="roughness": default = "JSON .7 (.55 with made), Python .55"
        if section in ("water","weather","volume"):
            base = {"water":WATER_BASE,"volume":VOLUME_BASE,"weather":WEATHER_BASE}[section]
            default = base.get(key,default)
        if section=="lamp":
            if key=="power": limits = f"JSON {limits}, Python 0 to {LAMP_POWER_MAX:g}"
            if key=="radius": limits = "JSON "+limits+", Python (0,10]"
        if section=="town" and key in TOLD: example = {key:TOLD[key][1]}
        if section=="city" and key in SAID: example = {key:SAID[key]}
    if default is None and (m:=re.search(r"\bDefault (\d+(?:\.\d+)?|dry)\.",q.get("description",""))):
        default = "dry" if m[1]=="dry" else float(m[1])
    if required: default = "required"
    entry = hit(path,where,names,example,default,limits,units(key,q),q.get("description",""))
    if path=="lamp.power": entry.update(LAMP_GUIDE)
    if path.endswith("soundtrack.tempo"): entry.update(units="bpm",example={key:100})
    part = examples().get((id(q),"ID" if mapped else key),entry["example"])
    if mapped:
        if key!="ID": part = {key:next(iter(part.values()))}
        elif "ID" in part: part = {"item":part["ID"]}
    entry["example"] = part
    if path=="camera.target": entry.update(default=f"required in JSON, Python {p.default}")
    if path=="light.exposure": entry.update(default="adaptive")
    return entry


Catalogue = namedtuple("Catalogue","rows exact presets")


@with_models
def library(backend=None):
    """One entry per declaration. Keep a direct index and word counts for questions."""
    from .agent import ACTIONS, SECTIONS, inputs, offered, SOUND_FLAGS
    from .direct import HOOKS, OWN as special
    from .schema import SHAPES, SCENE, TOWN, CITY, record, LAMP_GUIDE
    from . import dynamics
    out, exact = [], {}
    split = lru_cache(maxsize=None)(words)
    def add(entry, title, text="", weight=1):
        for name in [entry["name"], *entry["names"]]:
            exact.setdefault(name, entry)
        exact[entry["name"]] = entry
        tokens = split(title)
        out.append((entry,tokens,Counter(tokens*3+split(text)),weight))

    absent = unavailable(backend)
    for name,q in shapes()[0].items():
        if name in absent: continue
        method_name = special.get(name,name if name in calls() else "add")
        names = [name, "s."+method_name if method_name!="add" else f"s.add({name!r})"]
        if name in dynamics.SHAPES+dynamics.RIGID:
            names += [f"s.add({k!r})" for k,v in LIKE.items() if v==name]
        add(hit(name,"JSON/Python",names,q["example"],"scale 1","Z up","m",q.get("about","")),name,q.get("about",""),1.2)
    roots = {**SECTIONS,"town":TOWN,"city":record(CITY),"volume":SCENE["properties"]["volumes"]["additionalProperties"]}
    roots.update({k:SCENE["properties"][k] for k in ("water","weather","world","season")})
    for name, params in calls().items():
        if name in absent: continue
        q = method(name)
        about = q.get("about","")
        both = name in roots or name in special.values() or name in SHAPES or name in EFFECTS or name in ("add","fly","cover","marks","blow","ground","orbit")
        example = q["example"]
        if name=="cover": example = "s.floor(); "+example
        if name in ("fly","blow","float"):
            example = recipe(name)["python"].split("def build(s, t):")[-1].strip().replace("\n    ","; ")
        required = [k for k,p in params.items() if p.default is p.empty]
        defaults = {k:p.default for k,p in params.items() if p.default is not p.empty and p.default is not None}
        if len(defaults)>8: defaults = "describe s."+name
        names = ["s."+name]+([name] if both else [])
        entry = hit("s."+name,"JSON/Python" if both else "Python",names,example,defaults,
                    "requires "+", ".join(required) if required else None,"m, degrees, s",about)
        if name=="lamp":
            entry.update(LAMP_GUIDE)
            entry["names"] = ["s.lamp","lamps.ID"]
        add(entry,name," ".join(params)+" "+about,1.1)
    for name,(about,line) in OWN.items():
        add(hit("s."+name,"Python",["s."+name],line,about=about),name,about,.65)
    for name,(about,line) in HOOKS.items():
        add(hit(name,"Python",[name],f"{name} = {line!r}",None,"Metal","t in s" if name!="COMMON" else None,about),
            name,"Metal shader hook "+about)
    for name,about in SHOT.items():
        line = {"HAND":'HAND = {"light":{"haze":.2}}',"SOUNDTRACK":'SOUNDTRACK = "auto"',
                "build":"def build(s,t): s.box()"}.get(name,about.split(". ")[-1])
        add(hit(name,"Python",[name],line,about=about),name,about,.8)
    for name,(about,items,code) in HELPERS.items():
        add(hit(name,"Python",[name],next(line for line in code.splitlines() if line.startswith("from studio.")),about=about),name,about+" "+" ".join(items))
    for name,(about,_) in offered(backend).items():
        roots[name] = inputs(name,backend=backend)
        add(hit(name,"JSON",[name],"./run.sh agent describe "+name,limits=roots[name]["required"],about=about),name,about,1.2)
    for name,info in SOUND_FLAGS.items():
        add(hit("--"+name,"CLI",["--"+name],"./run.sh agent sound 3 "+info["example"],about=info["about"]),name,info["about"])
    shared = {}
    for path,q,required in fields(roots):
        entry = field(path,q,required,backend)
        if path.startswith("object.") and path[7:] in absent: continue
        if path.split(".")[0] in ACTIONS:
            identity = (path.partition(".")[2],id(q),required)
            if same := shared.get(identity):
                exact[path] = entry
                continue
            shared[identity] = entry
        depth = path.count(".")
        title = path.split(".")[-1]
        text = path.replace("."," ")+" "+q.get("description","")
        if "enum" in q and len(q["enum"])<12: text += " "+" ".join(map(str,q["enum"]))
        add(entry,title,text,1 if depth==1 else .88/depth**.3)
    for name,params in calls().items():
        if name in absent: continue
        for key,p in params.items():
            path = f"s.{name}.{key}"
            if path in exact: continue
            default = "required" if p.default is p.empty else p.default
            line = exact["s."+name]["example"]
            if p.kind==p.KEYWORD_ONLY and default is not None and line.startswith("s."+name+"(") and key+"=" not in line:
                value = not default if isinstance(default,bool) else default
                line = line[:-1]+(", " if line[-2]!="(" else "")+f"{key}={value!r})"
            add(hit(path,"Python",[path],line,default,unit=units(key,{})),key,name,.56)
    presets = preset_index()
    for labels,(rows,_) in shelves().items():
        label = labels.split()[0]
        for name,row in rows.items():
            entry = presets[(label+" "+name).lower()][0]
            add(entry,name,labels+" "+(short(" ".join(row),100) if isinstance(row,dict) else ""),1.5 if label=="verb" else 1)
        if label not in exact:
            first = next(iter(rows))
            one = exact[label+" "+first]
            add(dict(one,name=label,names=labels.split(),about=f"{len(rows)} presets. Try describe {label} {first}."),label,weight=.9)
    return Catalogue(out,exact,presets)


@lru_cache(maxsize=1)
def preset_index():
    presets = {}
    for labels,(rows,form) in shelves().items():
        label = labels.split()[0]
        for name,row in rows.items():
            line = form(name,row) if callable(form) else form.replace("?",repr(name))
            names = [k+" "+name for k in labels.split()]
            if label=="verb" and " " in name: names.append("verb "+name.replace(" ","_"))
            unit = "s" if label in ("verb","cue") else "cm" if label in ("body","hair") else None
            default = row if label=="cue" else row.get("seconds") if label=="verb" else None
            if label=="verb" and row.get("beats"): default = row["beats"][-1]["at"]
            limits = "named preset" if label!="verb" else "person.do"
            if label=="verb":
                if "thing=" in line: limits += ", named prop"
                if "meet=" in line: limits += ", meet XYZ m"
            entry = hit(names[0],"JSON/Python",names,line,default,limits,unit)
            for alias in names:
                presets[alias.lower()] = (entry,label,name,row)
            if label not in ("ware","laid","cue","instrument","soundtrack","fabric","wear","feel","who"):
                presets.setdefault(name.lower(),(entry,label,name,row))
    return presets


def deed(name, row):
    """Supply the partners and props required by the action itself."""
    beats = row.get("beats", [row])
    if any(k.startswith("join_") for k in row):
        return f'for y in (-.45,.45): s.person((0,y,0),heading=180 if y<0 else 0,do=[dict(like={name!r},meet=[0,0,1.1])])'
    setup, fields = "", ""
    if row.get("rungs"):
        prop = row.get("thing","step")
        setup = f's.box(pos=(0,-.4,0),scale=(.5,.1,1),sites=dict(rungs=[[0,0,.3],[0,0,.6],[0,0,.9]]),name={prop!r}); '
        fields = f',thing={prop!r}'
    elif "thing" in row or "transport" in row or "release" in row or any(b.keys() & {"touch","swing","offer","carry"} for b in beats):
        prop = row.get("thing","cup")
        setup = f's.add("mug",pos=(.2,-.4,1),name={prop!r}); '
        fields = f',thing={prop!r}'
        if any(b.get("offer") for b in beats): fields += ',meet=[0,-.55,1.1]'
    move = f'dict(like={name!r}{fields})' if fields else repr(name)
    return f'{setup}s.person(do=[{move}])'


@lru_cache(maxsize=1)
def shelves():
    """Each book with the expression that selects one row. Shared books have several names."""
    from .urban import STYLES, TOWNS, ROOMS, ROOFS, PARTS, DISTRICTS, SIGNS, LIGHTS, ROOFTOP, STACK
    from .schema import WARES, LAID, SKIES, WORLDS, CLOUDS
    from .traffic import FLOW
    from .nature import VOLUMES, WATERS, WEATHERS, VOLUME_BASE, WATER_BASE, WEATHER_BASE
    from .body import PEOPLE, GRIP, GOALS, RIGS, PACES, PADS, UNDER
    from .grow import GROUNDS, SEASONS, KINDS
    from .land import LANDS
    from .marks import STRIKERS
    from .motor import MOTORS
    from .matter import ROWS
    from .act import VERBS
    from .hairwords import CUTS
    from .hair import COATS
    from .cast.people import WHO, PATTERN, CLOTH
    from .head import FEEL
    from . import sound
    def presets(base, rows):
        return {name:{k:v for k,v in {**base,**row}.items() if v is not None} for name,row in rows.items()}
    def actions(rows):
        return {name:dict(like=name,**{k:v for k,v in row.items() if k not in ("play","side")}) if "play" in row else row for name,row in rows.items()}
    return {
        "blow": (STRIKERS, 's.box(name="b"); s.blow("b",.5,[0,0,1],like=?)'),
        "car": (MOTORS, "s.car(kind=?)"),
        "town": (TOWNS, "s.city(town=?)"),
        "building": (STYLES, "s.building(style=?)"),
        "room": (ROOMS, "s.building(style=dict(rooms=[?]))"),
        "roof": (ROOFS, "s.building(style=dict(roof=?))"),
        "part": (PARTS, "s.building(style=dict(parts=[?]))"),
        "block": (DISTRICTS, 's.city(blocks={"1,1":?})'),
        "sign": (SIGNS, "s.building(sign=[?])"),
        "lights": (LIGHTS, "s.building(style=dict(lights=[?]))"),
        "rooftop": (ROOFTOP, "s.building(style=dict(rooftop=[?]))"),
        "stack": (STACK, "s.building(stack=[?])"),
        "flow": (FLOW, "s.city(town=dict(flow=[?]))"),
        "ware": (WARES, 's.building(style=dict(rooms=[dict(goods=[[?,"shelf"]])]))'),
        "laid": (LAID, 's.building(style=dict(rooms=[dict(goods=[["cup",?]])]))'),
        "land": (LANDS, "s.land(?)"),
        "plant": (KINDS, "s.plant(?)"),
        "volume": (presets(VOLUME_BASE,VOLUMES), "s.volume(?)"),
        "water": (presets(WATER_BASE,WATERS), "s.water(?)"),
        "weather": (presets(WEATHER_BASE,WEATHERS), "s.weather(?)"),
        "ground": (GROUNDS, "s.ground(?)"),
        "season": (SEASONS, "s.season(?)"),
        "sky light": (SKIES, "s.light(?)"),
        "world": (WORLDS, "s.world(?)"),
        "cloud clouds": (CLOUDS, "s.light(clouds=?)"),
        "material made": (ROWS, "s.box(made=?)"),
        "body": (PEOPLE, "s.measured(physique=?)"),
        "grip": (GRIP, "s.measured(dict(grip_r=?))"),
        "goal": (actions(GOALS), "s.measured(?)"),
        "rig": (RIGS, "s.person(rig=?)"),
        "gait": (PACES, 's.person(rig=dict(like="dog",gait=?),do=["walk"])'),
        "pad": (PADS, 's.person(rig=dict(like="dog",segments=dict(fore_l=dict(foot=?))))'),
        "under": (UNDER, 's.person(rig=dict(like="dog",segments=dict(fore_l=dict(under={?:1}))))'),
        "verb": (actions(VERBS), deed),
        "hair": (CUTS, "s.person(hair=?)"),
        "coat": (COATS, 's.person(rig=dict(like="dog",coat=?))'),
        "who": (WHO, "s.crowd(2,who=?)"),
        "wear": (PATTERN, "s.person(wear=?)"),
        "fabric": (CLOTH, 's.person(wear=dict(like="cape",made=?))'),
        "feel": (FEEL, "s.person(do=[dict(like='wait',feel=?)])"),
        "soundtrack": (sound.score.ROWS, "SOUNDTRACK = ?"),
        "instrument": (sound.INSTRUMENTS, 'SOUNDTRACK = dict(parts=[dict(voice=?,notes="D3")])'),
        "cue": (sound.LENGTHS, "SOUNDTRACK = dict(cues=[dict(at=0,kind=?)])"),
    }


@lru_cache(maxsize=1)
def books():
    return {name:rows for names,(rows,_) in shelves().items() for name in names.split()}


def props(spec):
    """The fields of a schema, whichever of its forms it takes."""
    out = dict(spec.get("properties", {}))
    for one in spec.get("anyOf", ()):
        out.update(props(one))
    return out


@lru_cache(maxsize=1)
def things():
    """The fields of everything that has a name and fields, from its schema, its rows and its call together."""
    from .agent import SECTIONS
    from .direct import Stage
    from .schema import SCENE, OBJECT, TOWN, CITY, VEHICLE, GROW
    out = {}
    def add(name, more):
        out.setdefault(name, set()).update(more)
    for title, book in books().items():
        for row in book.values():
            add(title, row if isinstance(row, dict) else ())
    for name, spec in (*SECTIONS.items(), *SCENE["properties"].items(), *OBJECT.items(), ("town", TOWN), ("city", TOWN), ("car", VEHICLE), ("plant", GROW)):
        add(name, props(spec))
    add("city", CITY)
    for name in methods():
        add(name, (k for k, p in inspect.signature(getattr(Stage, name)).parameters.items() if k != "self" and p.kind not in (p.VAR_KEYWORD, p.VAR_POSITIONAL)))
    for title, book in books().items():
        for row in book:
            if row not in out:                  # a row has the fields of its kind, as in alps.snow
                out[row] = out[title]
    return out


def unknown(path):
    """Say so when a path such as town.storeys asks for a field that nothing of that name has."""
    head, *rest = path.removeprefix("s.").split(".")
    if rest and rest[0] in books().get(head, ()):      # through a row, as in town.hill.storeys
        head, *rest = rest
    known = things().get(head)
    if not known or not rest or rest[0] in known or rest[0] in books().get(head, ()):
        return
    word = rest[0]
    near = get_close_matches(word, sorted(known), 3, .6)
    elsewhere = sorted(name for name, fields in things().items() if word in fields and name in (*books(), *methods()))[:3]
    from .schema import Problem
    raise Problem("field", f"No field {word} in {head}. "+("Try "+", ".join(near) if near else "It has "+", ".join(sorted(known)))
                  +(f". {word} is a field of {', '.join(elsewhere)}" if elsewhere else ""))


def search(question, most=3, backend=None):
    rows = library(backend).rows
    tokens = words(question)
    alike = words(" ".join(LIKE.get(w,w) for w in re.findall(r"[a-z0-9-]+",question.lower())))
    wanted = {}
    for w in re.findall(r"[a-z0-9][a-z0-9-]*",question.lower().replace("_"," ")):
        if w in PLAIN: continue
        for term in words(w): wanted[term] = 1.
        for other in (ALIKE.get(w,FAMILIES.get(words(w)[0],""))+" "+LIKE.get(w,"")).split():
            for term in words(other): wanted.setdefault(term,.73)
    counts = frequency(backend)
    for term in list(wanted):
        if term not in counts and term not in FAMILIES:
            for near in get_close_matches(term,counts,1,.8): wanted.setdefault(near,.66)
    ranks = []
    lead = words(FAMILIES.get(tokens[0],"")) if tokens and tokens[0] not in books()["verb"] else ()
    for entry,title,text,weight in rows:
        phrase = len(title) if len(title)>1 and any(tokens[i:i+len(title)]==title for i in range(len(tokens)-len(title)+1)) else 0
        score = sum(k*math.log(1+len(rows)/(1+counts[w]))*n*2.2/(n+1+.025*text.total())*
                    (1.65 if w in title else 1) for w,k in wanted.items() if (n:=text[w]))
        if phrase or score:
            if len(title)==1 and title[0] in tokens:
                weight *= 1.12
                if title[0]==tokens[0]: weight *= 1.25
            if len(title)>1 and not phrase: weight *= .68
            full = words(entry["name"])
            if len(full)>len(title):
                if any(tokens[i:i+len(full)]==full for i in range(len(tokens)-len(full)+1)):
                    phrase = len(full)
                elif any(alike[i:i+len(full)]==full for i in range(len(alike)-len(full)+1)):
                    weight *= 2
            if "." in entry["name"] and any(t in wanted for t in words(entry["name"].split(".")[-2])): weight *= 1.45
            if entry["name"].startswith("verb ") and title[0] in lead: weight *= 1.6
            if entry["name"].startswith("s.") and len(full)==2: weight *= 1.25
            ranks.append((phrase,score*weight,entry))
    ranks.sort(key=lambda r:r[:2],reverse=True)
    best, seen = [], set()
    for phrase,score,q in ranks:
        if len(best)==most or not phrase and score<.24*ranks[0][1]: break
        key = q["name"].removeprefix("s.")
        if key in seen or any(a["example"]==q["example"] and a.get("about")==q.get("about") for a in best): continue
        seen.add(key)
        if "grey_card" in q and any("grey_card" in a for a in best):
            q = {k:v for k,v in q.items() if k not in ("grey_card","try_at_1m")}
        best.append(q)
    return dict(asked=question,answers=best)


@with_models
def frequency(backend=None):
    return Counter(w for _,_,text,_ in library(backend).rows for w in text)


def preset(question):
    """Resolve a whole name before a word in it can be taken for a field."""
    text = question.lower().strip()
    head,_,tail = text.partition(".")
    if head in books() and tail: text = head+" "+tail
    if text in names(): return
    index = preset_index()
    for spelling in dict.fromkeys((text,text.replace("_"," "),text.replace(" ","_"))):
        if spelling not in index: continue
        entry,label,key,row = index[spelling]
        use = {"building":"style","part":"parts","room":"rooms","block":"blocks"}.get(label,label)
        result = dict(entry,use=use,name=key,row=row)
        if label in ("land","plant","season","ground","world","material","car","rig"):
            result["python"] = result["example"]
        if label=="material":
            from .matter import resolve
            result.update(row=resolve(key))
        if label in ("sky","cloud"): result["light" if label=="sky" else "clouds"] = result.pop("row")
        if label in ("instrument","soundtrack"): result["fields"] = result.pop("row")
        return result


TIES = ("tie","ties","fringe","fringes")


def named_cut(name):
    from .hairwords import CUTS
    return name in TIES or name in CUTS or name.replace("_"," ") in CUTS


def hairstyle(name,explicit):
    from .hairwords import read
    notice = {}
    row = read(name,notice)
    if explicit or row and not notice: return dict(hair=row,**notice)


def ask(question, most=3, backend=None):
    """The best answers to a question in plain words."""
    head,_,cut = question.lower().partition(" ")
    if head=="hair" and cut and not named_cut(cut): return hairstyle(cut,True)
    from .urban import TOWNS, ROOMS
    from .schema import CITY, TOWN, TOLD, SAID
    from .body import PEOPLE, GRIP, GOALS, kit
    if row := preset(question): return row
    if question in HELPERS and question!="studio.body": return helper(question)
    if question=="verb" or question.startswith("verb "):
        from .act import PACE, read
        from .schema import DEED, SITES
        verbs = books()["verb"]
        if question!="verb":
            notice = {}
            row = read(question[5:],verbs,notice)
            name = max((k for k in verbs if question[5:].replace("_"," ").startswith(k)),key=len,default=None)
            entry = preset("verb "+name) if name else {}
            return dict(entry,row=row,example=deed(question[5:],row),**({"read_as":notice} if notice else {}))
        return dict(schema=DEED,sites=SITES,rows=verbs,pace=PACE,python='s.person(do=["sit on the stool","drink from the cup"])')
    from .body import RIGS, PACES, PADS, UNDER, jointed
    from .schema import RIG, PACE as GAIT, PAD, UNDER as BONED
    from .hair import COATS
    for key,rows,schema in (("rig",RIGS,RIG),("gait",PACES,GAIT),("pad",PADS,PAD),("under",UNDER,BONED)):
        if question==key: return dict(schema=schema,rows=rows,about=jointed.__doc__,python='s.person(rig="dog",do=["walk"])',**(dict(coats=COATS) if key=="rig" else {}))
    if question=="goal":
        from .schema import INTENT
        return dict(schema=INTENT,rows=books()["goal"],python='s.measured("wave")',json=dict(shape="measured",goal="wave"))
    if question in ("body","studio.body"):
        from .schema import PHYSIQUE
        return dict(helper("studio.body"),schema=PHYSIQUE,rows=PEOPLE,grips=GRIP,goals=list(GOALS),bones=kit().bones)
    dotted = re.fullmatch(r"[\w-]+(\.[\w-]+)+", question.strip())      # a path to a field, not words
    where,_,key = re.sub(r"(?<!\d)\.|\.(?!\d)"," ",question.lower()).partition(" ")
    if where=="room" and not key:
        return dict(python='s.building(style=dict(rooms=["shop","flat"]))',names=list(ROOMS),more="describe room shop")
    if where=="town" and not key:
        return dict(python='s.land("fjord"); s.city(town="harbour")',more="describe town harbour",names=list(TOWNS))
    if where in ("town","city") and (dotted or key not in TOWNS):
        # A field of the town itself, or of the city it stands in.
        if where=="city" and key in SAID: about,value,takes,fields_ = "",SAID[key],CITY[key],{key:SAID[key]}
        elif key in TOLD:
            (about,value),takes = TOLD[key],TOWN["anyOf"][1]["properties"][key]
            fields_ = {"town":{key:value} if key=="like" else {"like":"village",key:value}}
        else: takes = None
        if takes is not None: return dict(field=key,about=about or takes["description"],takes=rang(takes),json=fields_,
                              python="s.city("+", ".join(f"{k}={v!r}" for k,v in fields_.items())+")")
    if where=="town" and key not in TOWNS and not dotted:
        wish = set(re.findall(r"\w+",key))-{"a","the","of","by","on","in","for","with","town"}
        changes = {"wet":dict(wet=True),"rich":dict(wealth=1),"poor":dict(wealth=.18),
                   "dense":dict(density=.94),"neon":dict(neon=.86,technology=.94),"shops":dict(trade=1)}
        fields = {k:v for word,d in changes.items() if word in wish for k,v in d.items()}
        for word in ("rich","poor"):
            for end,k in (("above","above"),("below","wealth")):
                if word+" "+end in key: fields[k] = changes[word]["wealth"]
        def score(name):
            town = TOWNS[name]
            return len(wish & {name,*town,*town.get("reasons",{}),*(word.lower() for word in town.get("trades",[]) if isinstance(word,str))})
        name = max(TOWNS,key=score)
        if fields: return dict(use="town",row={**TOWNS[name],**fields})
        if score(name): return preset("town "+name)
        else:
            # A new word is a new town. A word that is a field, or all but one of a town's, is asked for as a field.
            if any(key in fields for fields in things().values()) or get_close_matches(key, things()["town"], 1, .8):
                unknown("town."+key)
            return dict(use="town",row=dict(reasons={key:[0,0]},trades=[key.upper()]))
    from .cast.people import WHO, PATTERN, CLOTH, portrait, person, garment
    from . import hair,haircut,hairwords
    HAIR = haircut.HAIR
    if where=="hair" and not key: return dict(use=hair.__doc__,cuts=list(HAIR)+[k for k in hairwords.CUTS if k not in HAIR],more="describe hair tie, describe hair <any words>")
    if where=="hair" and key in TIES:
        return dict(tie=dict(rows=haircut.KNOTS,at=haircut.PLACES,over=haircut.OVER,take="all top back front left right sides"),fringe=["blunt","curtain","wispy",dict(like="blunt",level=1.5)],
                    about=haircut.ties.__doc__,example=dict(hair=dict(length=30,tie=dict(like="bun",at="high",take="top",lay="braid"),fringe="curtain")))
    patterns = dict(who=WHO,wear=PATTERN,made=CLOTH,hair=HAIR)
    field = "made" if where=="fabric" else where
    name = key.strip() if key and field in patterns else question.lower().strip()
    from .head import FEEL, MEASURES, kit, phrase
    from .face import WISH,condition
    if where=="wish" and key: return dict(wish=condition(key))
    if name=="wish": return dict(rows=WISH,measures=MEASURES,units="First point minus second along X, Y or Z (0, 1, 2), in spreads. Repeat a point for its position. Multi-PIE 0–67, then back, forehead, crown, helix, lobe, pinna, cheek and cheekbone.",example={"wish":{"jaw":1.6,"custom":[27,8,2,-1]}})
    if name=="feel": return dict(use=phrase.__doc__,feel=FEEL,shapes=list(kit()[3]),example={"feel":{"like":"joy","brows":.4}})
    if where=="feel" or name in FEEL: return {"feel":phrase(key if where=="feel" else name)}
    if name in ("who","clothes","garments"):
        from . import sculpture
        people = ["person"]
        for n in sculpture.names():
            try:
                if portrait(n): people.append(n)
            except (ValueError,KeyError,OSError): continue
        return dict({k:list(v) for k,v in patterns.items()},sculptures=people,example="describe who 45",walk='s.crowd(2, path=[[-4,0],[4,0]], together=2, who="coat")',panel='s.sculpt("dragon",do="fly",wear="cape")')
    if name in patterns.get(field,{}): return {field:patterns[field][name]}
    if field=="wear" and any(x in PATTERN for x in name.replace(","," ").split()): return {"wear":garment(name)}
    if rows:={k:v[name] for k,v in patterns.items() if name in v}: return rows
    if where=="who" and name.isdigit():
        return {"who":person(int(name),0)}
    style = {"hair","haircut","hairstyle","ponytail","pigtails","bun","buns","braid","braids","cornrows","dreadlocks",*HAIR}
    if where=="hair" or 1<len(name.split())<9 and style & set(name.split()):
        if result:=hairstyle(name.removeprefix("hair "),where=="hair"): return result
    if " " not in name:
        from . import sculpture
        if (where=="who" and name=="person") or name in sculpture.names():
            if q:=portrait(name): return {"who":q}
    if dotted: unknown(question.strip())
    return search(question, most, backend)


LIKE = {"ground":"floor", "plane":"floor", "cube":"box", "ball":"sphere", "torus":"ring", "disc":"cylinder",
        "waves":"water", "wave":"water", "ocean":"water", "lake":"water", "sea":"water", "grass":"reeds",
        "mountains":"land", "sky":"light", "sun":"light", "fog":"light", "wind":"light",
        "spotlight":"lamp", "point_light":"lamp", "human":"person", "character":"person", "walk":"person",
        "run":"person", "image":"picture", "logo":"picture", "label":"text", "caption":"title", "particles":"swarm"}

FAMILIES = {words(k)[0]:v for k,v in {**LIKE,**ALIKE}.items()}


def nearest(name):
    from .schema import SHAPES
    choices = [*SHAPES, *methods()]
    if name in choices: return name
    if name in LIKE: return LIKE[name]
    near = get_close_matches(name, choices, 1, .55)
    return near[0] if near else None


@lru_cache(maxsize=256)
def missing(name):
    """What to say when a shot calls something s does not have."""
    near = nearest(name)
    if not near:
        answer = ask(name.replace("_", " "), 6)
        if line := answer.get("python") or answer.get("walk"):
            return f"s has no {name}. Try {line.split('; ')[-1]}"
        if answer.get("use") in methods():
            return f"s has no {name}. Try s.{answer['use']}({answer['name']!r})"
        near = next((q["name"][2:] for q in answer.get("answers",()) if q["name"].startswith("s.") and q["name"][2:] in methods()), "add")
    line = {"run": 's.person(motion="run")', "walk": 's.person(motion="walk")',
            "wind": 's.light(wind=(2,0))', "fog": 's.light(fog=.03)'}.get(name) or recipe(near)["example"]
    return f"s has no {name}. Try {line}"
