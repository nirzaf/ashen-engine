"""The same small JSON Schema vocabulary drives tool discovery and validation."""
import difflib
import math
import re
from . import dynamics


class Problem(ValueError):
    def __init__(self, path, message):
        self.path = path
        super().__init__(message)


def number(lo, hi, kind="number"):
    return {"type": kind, "minimum": lo, "maximum": hi}


def choice(*values):
    return {"type": "string", "enum": list(values)}


def array(item, lo=3, hi=3):
    return {"type": "array", "items": item, "minItems": lo, "maxItems": hi}


def record(fields, *required):
    return {"type": "object", "properties": fields, "required": list(required),
            "additionalProperties": False}


ID = r"^[a-z][a-z0-9_-]{0,47}$"


def mapping(item, limit, pattern=ID, minimum=0):
    return {"type": "object", "propertyNames": {"pattern": pattern},
            "additionalProperties": item, "minProperties": minimum, "maxProperties": limit}


def validate(value, spec, path="$"):
    if not spec:
        return
    if "anyOf" in spec:
        for sub in spec["anyOf"]:
            try:
                validate(value, sub, path)
                return
            except Problem:
                continue
        raise Problem(path, spec["description"])
    kind = spec["type"]
    if kind in ("number", "integer"):
        if "enum" in spec:
            if type(value) != int or value not in spec["enum"]:
                raise Problem(path, "Choose " + ", ".join(map(str, spec["enum"])))
            return
        if (type(value) not in (int, float) or (kind == "integer" and type(value) != int)
                or not spec["minimum"] <= value <= spec["maximum"]):
            raise Problem(path, f"Expected {kind} in [{spec['minimum']}, {spec['maximum']}]")
    elif kind == "string":
        if not isinstance(value, str) or ("enum" in spec and value not in spec["enum"]):
            raise Problem(path, "Choose " + ", ".join(spec.get("enum", ["a string"])))
        if "pattern" in spec and not re.fullmatch(spec["pattern"], value):
            raise Problem(path, "Expected a string matching " + spec["pattern"])
    elif kind == "boolean":
        if type(value) != bool:
            raise Problem(path, "Expected true or false")
    elif kind == "array":
        lo, hi = spec["minItems"], spec["maxItems"]
        if type(value) != list or not lo <= len(value) <= hi:
            raise Problem(path, f"Expected an array with {lo} to {hi} entries")
        for i, item in enumerate(value):
            validate(item, spec["items"], f"{path}[{i}]")
    elif kind == "object":
        if type(value) != dict:
            raise Problem(path, "Expected a JSON object")
        if not spec.get("minProperties", 0) <= len(value) <= spec.get("maxProperties", math.inf):
            raise Problem(path, f"Expected {spec['minProperties']} to {spec['maxProperties']} entries")
        props = spec.get("properties", {})
        for k in spec.get("required", []):
            if k not in value:
                raise Problem(path + "." + k, "Missing required field")
        for k, item in value.items():
            sub = props.get(k, spec.get("additionalProperties", {}))
            if sub is False:
                near = difflib.get_close_matches(k, props, n=1)
                raise Problem(path + "." + k, "Unknown field. Try " + ", ".join(near or props))
            if "propertyNames" in spec and not re.fullmatch(spec["propertyNames"]["pattern"], k):
                raise Problem(path + "." + k, "Invalid name. Use " + spec["propertyNames"]["pattern"])
            validate(item, sub, path + "." + k)


UNIT = number(0, 1)
XYZ = array(number(-10000, 10000))
COLOR = array(number(0, 8))
SEED = number(0, 2147483647, "integer")
CAMERA = {"eye": XYZ, "target": XYZ, "fov": number(3, 140),
          "focus": {**number(.001,10000),"description":"Lens focus distance in metres. Animate for a focus pull."},
          "breathing": {**number(-.15,.15),"description":"Fractional focal length change at one metre, default zero."}}
LIGHT = {"direction": array(number(-1, 1)), "power": number(0, 32),
         "area_position":{**XYZ,"description":"Centre of the area light in world metres. Set area_radius above zero."},
         "area_radius":{**number(0,100),"description":"Disk radius in metres. Zero uses the sun. Choose reflections or gi for moving shadows."},
         "wind":{**array(number(-60,60),2,2),"description":"World XY velocity in m/s for hair, coats, reeds, dust, smoke and spray."},
         "color": COLOR, "ambient": number(0, 4), "fog": number(0, 2),
         "horizon": COLOR, "zenith": COLOR, "reflection_z": number(-500, 500),
         "clouds": UNIT, "stars": UNIT}
TRANSFORM = {"position": XYZ, "rotation": array(number(-36000, 36000)),
             "scale": array(number(.001, 500))}
MATERIAL = {"color": {"type": "string", "pattern": "^#[a-fA-F0-9]{6}$"},
            "transmission":{**UNIT,"description":"Glass clarity. Use reflections or gi for refraction through closed geometry."},
            "thickness":{**number(0,.255),"description":"Glass absorption depth in metres, rounded to millimetres. Zero uses traced distance."},
            "brush":{**UNIT,"description":"Strength of directional grooves and elongated highlights on a surface."},
            "roughness": UNIT, "metallic": UNIT, "grain": UNIT, "reflection": UNIT,
            "emission": number(0, 16)}
LAMP = {"position": XYZ, "to": {**XYZ,"description":"Other end of a tube light. Leave out for a round bulb."},
        "color": MATERIAL["color"], "power": number(0,1000),
        "radius": {**number(.001,10),"description":"Bulb or tube radius in metres. Larger gives softer shadows."}}
FINGERS = {**array(UNIT,5,5),"description":"Thumb, index, middle, ring, little. 0 open to 1 closed. Overrides grip on this side."}
PALM = {**array(number(-120,120)),"description":"Hand-local X, Y, Z rotation offsets in degrees. Z twists around the wrist."}
PERFORMANCE = {"look": number(-85,85), "nod": number(-40,40), "smile": number(-1,1),
               "mouth":{**array(UNIT,4,4),"description":"Opening, rounding, teeth and tongue. Overrides speech."},
               "smirk":number(-1,1),
               "gaze": array(number(-.65,.65), 2, 2), "brow": number(-1,1), "blink": UNIT,
               "brow_left": {**number(-1,1),"description":"Raise or lower the left brow alone, added to brow."},
               "brow_right": {**number(-1,1),"description":"Raise or lower the right brow alone, added to brow."},
               "twist": {**number(-60,60),"description":"Turn the shoulders in degrees over planted feet. The hips follow by a third. Look then adds the head's share."},
               "left_grip": UNIT, "right_grip": UNIT,
               "left_fingers": FINGERS, "right_fingers": FINGERS,
               "left_palm": PALM, "right_palm": PALM,
               "left_wrist": array(number(-1,1)), "right_wrist": array(number(-1,1))}
MOVE = {"anyOf":[record({"walk":number(.05,30)}, "walk"),
                 record({"turn":number(-360,360)}, "turn"),
                 record({"wait":number(.01,60)}, "wait"),
                 record({"stairs":number(-40,40,"integer"),"tread":number(.22,.55),
                         "rise":number(.04,.23)}, "stairs"),
                 record({"sit":number(.28,.72)}, "sit"),
                 record({"stand":{"type":"boolean"}}, "stand")],
        "description":"Choose one move, e.g. {\"walk\":1.5}, {\"turn\":90}, {\"stairs\":3}, {\"wait\":1}, {\"sit\":0.45} or {\"stand\":true}."}
GRASP = record({"prop":{"type":"string","pattern":ID}, "start":number(0,3600),
                "end":number(0,3600), "blend":number(.05,10),
                "left":XYZ, "right":XYZ}, "prop","start","end")
PERSON = record({
    "ground":{"type":"string","pattern":ID,"description":"Name of a terrain object to walk on."},
    "load_kg":number(0,35),"coat":UNIT,"locks":UNIT,
    "pushes":array(record({"at":number(0,3600),"impulse":array(number(-60,60),2,2)},"at","impulse"),1,16),
    "speech":{**array(record({"at":number(0,3600),"sound":choice("rest","M","F","A","E","O","U","L","S","T")},"at","sound"),1,128),
              "description":"Timed mouth poses in increasing seconds. Use M for lip closure and rest for silence."},
    "grasp":{**array(GRASP,1,16),"description":"Follow a prop during start..end seconds. Give left and/or right grip centers in prop-local coordinates. Allow blend seconds on either side for reach and release (default 0.55). Mug handle [0.11,0,0.08]."},
    "motion": choice("idle", "walk", "run"), "tempo": number(.1,3),
    "route":{**array(MOVE,1,32),"description":"Ordered moves in metres, degrees and seconds. Ends at rest."},
    "incline":{**number(-18,18),"description":"Uniform slope in degrees for continuous travel. Positive is uphill."},
    "in_place": {"type":"boolean"}, "phase": UNIT, "height": number(1.35,2.25),
    "build": number(.72,1.48), "shoulders": number(.75,1.32), "hips": number(.75,1.32),
    "muscle": UNIT, "waist": number(.8,1.25), "leg_length": number(.94,1.06),
    "stride": number(.65,1.15),
    "jaw": number(-1,1), "style": UNIT, "cut": choice("swept","bun","none"),
    "tailored": {"type":"boolean","description":"Sloped shoulders, a low collar and a shaped neck."},
    **{k:MATERIAL["color"] for k in ("skin","hair","eyes","trousers","shoes")},
    **PERFORMANCE})
SHAPES = ("sphere", "ring", "box", "cylinder", "terrain", "city", "sparks", "person", "mug", "carrier", "bottle", "figure", "sculpture", *dynamics.SHAPES)
MOVES = ("idle", "walk", "run", "turn", "wave", "cheer", "point", "bow", "look", "nod", "hop", "dance", "sway", "flap")
MOVE = {"anyOf":[choice(*MOVES), record({"move":choice(*MOVES), "from":number(0,60), "to":number(0,60), "by":{**number(-1080,1080),"description":"For turn: degrees, counterclockwise from above."}}, "move")]}
OBJECT = {**TRANSFORM, "material": {"type": "string", "pattern": ID},
          "shape": choice(*SHAPES), "casts_shadow": {"type": "boolean"},
          "seed": SEED, "tube": number(.002, .99), "count": number(1, 4000, "integer"),
          "figure": {"type":"string", "pattern":r"^[a-z0-9][a-z0-9_-]{0,39}$", "description":"A figure brought in from a picture with ./run.sh agent bring PICTURE."},
          "sculpture": {"type":"string", "pattern":r"^[a-z0-9][a-z0-9_-]{0,39}$", "description":"A sculpture made with ./run.sh agent sculpt NAME. It keeps its own colours."},
          "do": {"anyOf":[*MOVE["anyOf"], array(MOVE, 1, 12)], "description":"What a figure or sculpture does: one move, or a list of moves with from and to in seconds. They add up."},
          "pose": {**mapping(array(number(-180,180),3,3),64,r"^[a-z][a-z0-9_]*(\.(\d|\*))?$"), "description":"Extra turns for joints of a figure or sculpture, XYZ degrees. Use arm for its first joint, arm.1 for the next and arm.* to bend it evenly."},
          "life": {**UNIT, "description":"How much a figure or sculpture with bones breathes, blinks and shifts while it stands. 0 holds it still."},
          "lit": {"type":"boolean", "description":"Light a figure with the scene instead of showing the picture's own light."},
          "person": PERSON, **dynamics.FIELDS(array,number,record,ID)}
SCENE = record({
    "version": choice("1"), "duration": number(.1, 60), "aspect": choice("wide", "portrait", "square"),
    "camera": record(CAMERA, "eye", "target"), "light": record(LIGHT),
    "lamps":{**mapping(record(LAMP,"position"),16),
             "description":"Bulbs and tubes that light the scene. Choose reflections or gi for their shadows. Add the glowing object separately."},
    "views":mapping(record(CAMERA,"eye","target"),24),
    "cuts":{**array(record({"at":number(0,60),"view":{"type":"string","pattern":ID}},"at","view"),1,128),
            "description":"Switch to a named view or camera at increasing scene times before the end. Tracks use absolute seconds."},
    "materials": mapping(record(MATERIAL, "color"), 64, minimum=1),
    "objects": mapping(record(OBJECT, "shape", "material"), 128, minimum=1),
    "ease": choice("linear", "smooth"),
    "tracks": mapping(array(array({}, 2, 2), 2, 128), 128, r"^[a-z][a-z0-9_.-]{1,80}$")
}, "version", "duration", "camera", "materials", "objects")

ANIMATED = {"camera": CAMERA, "light": LIGHT, "objects": TRANSFORM,
            "materials": {k: v for k, v in MATERIAL.items() if k != "color"},
            "lamps": {k: v for k, v in LAMP.items() if k != "color"}}


def track_spec(name, data):
    parts = name.split(".")
    group = parts[0]
    if group=="views" and len(parts)==3 and parts[1] in data.get("views",{}) and parts[2] in CAMERA:
        return CAMERA[parts[2]]
    if (len(parts)==4 and group=="objects" and parts[2]=="person" and parts[3] in PERFORMANCE
            and data["objects"].get(parts[1],{}).get("shape")=="person"):
        return PERFORMANCE[parts[3]]
    if (group in ANIMATED and parts[-1] in ANIMATED[group]
            and ((group in ("camera", "light") and len(parts) == 2)
                 or (group in ("objects", "materials", "lamps") and len(parts) == 3 and parts[1] in data.get(group,{})))):
        return ANIMATED[group][parts[-1]]
    raise Problem("$.tracks." + name, "Use camera.eye, light.power, objects.ID.rotation or another animatable field")


def check_grasps(entries, props, duration, path):
    spans = {"left":[], "right":[]}
    for i,entry in enumerate(entries):
        name = f"{path}.grasp[{i}]"
        if entry["prop"] not in props:
            raise Problem(name+".prop","Choose a rigid prop in this scene")
        a,b = entry["start"],entry["end"]
        if not a<b<=duration:
            raise Problem(name+".end","Use start < end within the shot")
        blend = entry.get("blend",.55)
        if not spans.keys() & entry.keys():
            raise Problem(name,"Supply left or right coordinates for at least one hand")
        for side in spans.keys() & entry.keys():
            if any(a-blend<hi and b+blend>lo for lo,hi in spans[side]):
                raise Problem(name+"."+side,"Separate holds on this hand, including both blend intervals")
            spans[side].append((a-blend,b+blend))


def check_performance(opts, duration, path):
    for field in ("speech","pushes"):
        last = -1
        for i,event in enumerate(opts.get(field,[])):
            if not last < event["at"] <= duration:
                raise Problem(f"{path}.{field}[{i}].at","Use increasing times within the shot")
            last = event["at"]
    if "ground" in opts and (opts.get("incline") or opts.get("in_place") or
                             any("stairs" in cmd for cmd in opts.get("route",[]))):
        raise Problem(path+".ground","Choose terrain without incline, stairs or in_place")


def check(data):
    validate(data, SCENE)
    previous = -1
    for i,cut in enumerate(data.get("cuts",[])):
        if not previous<cut["at"]<data["duration"]:
            raise Problem(f"$.cuts[{i}].at","Use increasing cut times before the end")
        previous = cut["at"]
        if cut["view"]!="camera" and cut["view"] not in data.get("views",{}):
            raise Problem(f"$.cuts[{i}].view","Select camera or a named entry in views")
    if "camera" in data.get("views",{}):
        raise Problem("$.views.camera","The name camera refers to the primary camera. Choose another name.")
    props = {k for k,v in data["objects"].items() if v["shape"] not in ("person","figure","sculpture","sparks","pool","spray","dust","smoke","reeds")}
    for name, item in data["objects"].items():
        path = "$.objects." + name
        opts = item.get("person",{})
        check_performance(opts,data["duration"],path+".person")
        if "ground" in opts and data["objects"].get(opts["ground"],{}).get("shape")!="terrain":
            raise Problem(path+".person.ground","Choose the ID of a terrain object")
        check_grasps(item.get("person",{}).get("grasp",[]),props,data["duration"],path+".person")
        if item["shape"] == "figure" and "figure" not in item:
            raise Problem(path+".figure", "Name the figure. Bring one in with ./run.sh agent bring PICTURE")
        if item["material"] not in data["materials"]:
            raise Problem(path + ".material", "Choose " + ", ".join(data["materials"]))
        scattered = ("sparks","city","reeds","dust","smoke","spray")
        for key, shapes in (("tube", ("ring",)), ("count", scattered),
                            ("person", ("person",)), ("sculpture", ("sculpture",)), ("figure", ("figure",)), ("lit", ("figure",)), *((k, ("figure","sculpture")) for k in ("do","pose","life")), ("seed", ("terrain", "person", *scattered))):
            if key in item and item["shape"] not in shapes:
                raise Problem(path + "." + key, "Only used by " + ", ".join(shapes))
    for name, keys in data.get("tracks", {}).items():
        spec = track_spec(name, data)
        previous = -1
        for i, (time, val) in enumerate(keys):
            path = f"$.tracks.{name}[{i}]"
            validate(time, number(0, data["duration"]), path + "[0]")
            if time <= previous:
                raise Problem(path, "Put keyframes in strictly increasing time order")
            validate(val, spec, path + "[1]")
            previous = time
    dynamics.check(data)
