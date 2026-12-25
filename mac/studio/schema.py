"""The same small JSON Schema vocabulary drives tool discovery and validation."""
import difflib
import math
import re
from . import dynamics, ways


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
        fits = [sub for sub in spec["anyOf"] if type(value) in (dict, list) and sub.get("type") == ("object" if type(value) == dict else "array")]
        if len(fits) == 1:                                 # only one reading, so its own message says more
            return validate(value, fits[0], path)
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
            raise Problem(path, "Choose " + (", ".join(f'"{word}"' for word in spec["enum"]) if "enum" in spec else "a string"))
        if "pattern" in spec and not re.fullmatch(spec["pattern"], value):
            raise Problem(path, "Expected a string matching " + spec["pattern"])
    elif kind == "boolean":
        if type(value) != bool:
            raise Problem(path, "Expected true or false")
        if value not in spec.get("enum", (value,)):
            raise Problem(path, "Only false goes here")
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
        needs = [one["required"] for one in spec.get("oneOf", [spec]) if "required" in one]
        for k in next((n for n in needs if n and n[0] in value), needs[-1] if needs else []):
            if k not in value:
                raise Problem(path + "." + k, "Missing required field")
        for k, item in value.items():
            sub = props.get(k, spec.get("additionalProperties", {}))
            if sub is False:
                near = sorted((p for p in props if p.startswith(k)), key=len)[-1:] or difflib.get_close_matches(k, props, n=1)      # a short name is more often cut off than mistyped
                raise Problem(path + "." + k, "Unknown field. " + ("Try " + ", ".join(near or props) if props else "Leave it out"))
            if "propertyNames" in spec and not re.fullmatch(spec["propertyNames"]["pattern"], k):
                raise Problem(path + "." + k, "Invalid name. Use " + spec["propertyNames"]["pattern"])
            validate(item, sub, path + "." + k)


UNIT = number(0, 1)
XYZ = array(number(-10000, 10000))
COLOR = array(number(0, 8))
SEED = number(0, 2147483647, "integer")
CAMERA = {"eye": XYZ, "target": XYZ, "fov": number(3, 140),
          "roll": {**number(-3600,3600),"description":"Lean in degrees, to the right above zero. Animate it to bank into a turn. Default 0."},
          "focus": {"anyOf":[number(.001,10000),{"type":"string"},{"type":"boolean","enum":[False]}],"description":"What the lens keeps sharp while the background and all the rest blur. auto follows whoever speaks, else whoever acts, else whoever the camera looks at. A name such as hero or hero.left_hand stays there. Or metres, which can be animated for a focus pull. false keeps everything sharp."},
          "breathing": {**number(-.15,.15),"description":"Fractional focal length change at one metre, default zero."}}
LIGHT = {"direction": array(number(-1, 1)), "power": number(0, 32),
         "area_position":{**XYZ,"description":"Centre of the area light in world metres. Set area_radius above zero."},
         "area_radius":{**number(0,100),"description":"Disk radius in metres. Zero uses the sun. Choose reflections or gi for moving shadows."},
         "wind":{**array(number(-60,60),2,2),"description":"World XY velocity in m/s for hair, clothes, coats, reeds, dust, smoke and spray. 5 lifts long hair."},
         "color": COLOR, "ambient": number(0, 4), "fog": number(0, 2),
         "horizon": COLOR, "zenith": COLOR, "reflection_z": number(-500, 500),
         "clouds": UNIT, "stars": UNIT,
         "air": {**number(0,50),"description":"Dust in the air that shows beams from lamps and shafts of sun. 0 is clear, 1 a hazy room."},
         "softness": {**number(0,20),"description":"Width of the sun in degrees. Wider gives softer shadows, 0.27 is the real one."}}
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
        "radius": {**number(.001,10),"description":"Bulb or tube radius in metres. Larger gives softer shadows."},
        "aim": {**XYZ,"description":"A point to shine at, which makes the lamp a spotlight. Leave out to shine all round."},
        "spread": {**number(1,175),"description":"How wide a spotlight opens, in degrees. Default 60."},
        "air": {**number(0,100),"description":"How much this lamp shows in the air when light.air is above zero. Default 1."},
        "show": {"type":"boolean","description":"Add the glowing bulb or tube itself."}}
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
SHAPES = ("sphere", "ring", "box", "cylinder", "terrain", "city", "sparks", "person", "mug", "carrier", "bottle", "figure", "sculpture", "model", "place", "text", "picture", *dynamics.SHAPES)
MOVES = ("idle", "walk", "run", "turn", "wave", "cheer", "point", "bow", "look", "nod", "hop", "dance", "sway", "flap", "fly")
MOVE = {"anyOf":[choice(*MOVES), record({"move":choice(*MOVES), "from":number(0,60), "to":number(0,60), "by":{**number(-1080,1080),"description":"For turn: degrees, counterclockwise from above."}}, "move")]}
WAY = array(number(-1,1),3,3)
PUT = record({"at":{**array(number(-1000,1000),3,3),"description":"Where the hand (the root of its fingers) or the foot (the floor under its ankle) goes, in centimetres."},
              "fingers":{**WAY,"description":"The way the hand points."}, "palm":{**WAY,"description":"The way the palm faces."}, "elbow":{**WAY,"description":"The way the elbow goes."},
              "grip":{"anyOf":[number(-1,1),mapping(number(-1,1),8,r"^[a-z][a-z0-9_]*$")],"description":"0 is an open hand and 1 a fist. By finger: {\"index\": 0, \"rest\": 0.9} points."},
              "toes":{**WAY,"description":"The way the foot points."}, "sole":{**WAY,"description":"The way the sole faces."}, "knee":{**WAY,"description":"The way the knee goes."}, "bend":{**number(-90,90),"description":"Degrees the toes bend up."},
              "move":{**array(number(-1000,1000),3,3),"description":"For the body: centimetres it moves. Down to sit or kneel."}, "turn":{**array(number(-180,180),3,3),"description":"For the body: XYZ degrees it turns at the hips."}})
POSE = mapping({"anyOf":[array(number(-180,180),3,3), PUT]},64,r"^.{1,80}$")
CLIP = {"anyOf":[{"type":"string"}, array(record({"clip":{"type":"string"}, "from":{**number(0,3600),"description":"Second of the scene it begins."}, "to":number(0,3600), "start":{**number(0,3600),"description":"Second of the clip it begins at."},
                                                  "speed":number(-10,10), "loop":{"type":"boolean"}, "blend":{**number(0,10),"description":"Seconds to ease in from the clip before it. Default 0.3."}}, "clip"),1,24)],
        "description":"What a model plays: the name of a clip in its file, or a list of clips with from in seconds. Leave out for its first clip. none holds it still."}
LETTERING = {
    "text": {"type":"string", "description":"What a text object says, in solid letters that stand on position and face -y. \\n starts a line. Set font, size, depth, bevel, align, spacing and line beside it. The material colours it."},
    "font": {"type":"string", "description":"Any font on this computer by its name, such as Didot Bold, Futura or SF Pro Heavy. Default Helvetica Neue Bold. Another font steps in for letters it does not have."},
    "size": {**number(.001,1000), "description":"Height of a capital letter in metres. Default 1."},
    "bevel": {**number(0,20), "description":"How far the front edge is rounded, as a share of size. Default 0.012."},
    "align": {**choice("left","center","right"), "description":"Which part of each line stands at position. Default center."},
    "spacing": {**number(-1,20), "description":"Extra room between letters, as a share of size."},
    "line": {**number(.1,20), "description":"From one line down to the next, in font sizes. Default 1.25."}}
PANEL = {
    "picture": {"type":"string", "description":"Path of the PNG, JPEG, MP4 or MOV that a picture object shows. A movie plays from its start, again and again. It stands on position and faces -y. Set width, height, corner, depth and glow beside it. It keeps its own colours and takes roughness and metallic from the material. Give paths on the command line. MCP and agent call can draw a revision that was saved there."},
    "width": {**number(.0001,10000), "description":"Metres. Default 1."},
    "height": {**number(.0001,10000), "description":"Metres. Leave out to keep the shape of the picture."},
    "corner": {**number(0,5000), "description":"Radius of rounded corners in metres."},
    "glow": {**number(0,100), "description":"0 is a print, lit by the scene. 1 is a screen about as bright as the picture itself. Can be animated. Choose gi for its light to fall on the room."}}
WAY = {"step": {**XYZ,"description":"Metres [x, y, z] from one to the next."},
       "around": {**XYZ,"description":"Go round the upright line through this point and turn with it. Left out, turn works on the spot."},
       "turn": {**number(-36000,36000),"description":"Degrees from one to the next, counterclockwise from above. With around the default goes all the way round."},
       "along": {**array(XYZ,1,128),"description":"Points of a path that begins where the first one stands. Evenly spaced, each with its front, -y, to the way ahead. End on the first point to close it."},
       "curve": {"type":"boolean","description":"Bend a path smoothly through its points."},
       "face": {"type":"boolean","description":"false keeps everything facing as it did instead of turning with the way."}}
COPIES = record({"count": {**number(1,4000,"integer"),"description":"How many in all, with the first."}, **WAY}, "count")
WAY = record({**WAY, "step": {**XYZ,"description":"Metres [x, y, z] it moves on the way. With around it climbs."},
              "turn": {**WAY["turn"],"description":"Degrees, counterclockwise from above. With around the default is once round, 360."},
              "along": {**WAY["along"],"description":"Points it passes at an even pace, from where it is to the last one. An object turns its front, -y, to the way ahead."},
              "around": {"anyOf":[XYZ,{"type":"string"}],"description":"Go round the upright line through a point, or round an object by name while it moves, such as hero or hero.head."},
              "follow": {"type":"string","description":"Go wherever this object goes, at the distance there was at the key before. Also a part of somebody, such as hero.head."}})
OBJECT = {**TRANSFORM, "material": {"type": "string", "pattern": ID},
          "copies": {"anyOf":[COPIES, array(COPIES,1,3)], "description":"Say a thing once and how it repeats: {\"count\": 7, \"step\": [0, 3.4, 0]} is a row, {\"count\": 12, \"around\": [0, 0, 0]} a ring, {\"count\": 40, \"along\": [[6, 0, 0], [6, 9, 0]]} a path. The first copy, 0, stands as written. A list repeats again what the one before made: a row of rows is a grid. Hundreds cost little."},
          "except": {**mapping({"anyOf":[{"type":"object"},{"type":"boolean","enum":[False]}],"description":"Fields for this copy, or false to leave it out"},128,r"^\d+(\.\d+)*$"), "description":"What is different about single copies, by number from 0: {\"3\": {\"material\": \"red\"}, \"5\": false}. false leaves a copy out. In a list of copies the number is 2.0, the last way last. Write a copy as if it were the first one. Tracks move one copy as objects.NAME.3.position."},
          "objects": {**mapping({},128,minimum=1), "description":"A group: named objects that belong together, instead of shape and material. The position, rotation, scale and copies of the group hold for all of them. A part is called GROUP.PART, and GROUP.3.PART in one copy."},
          "shape": choice(*SHAPES), "casts_shadow": {"type": "boolean"},
          "seed": SEED, "tube": number(.002, .99), "count": number(1, 4000, "integer"),
          "figure": {"type":"string", "pattern":r"^[a-z0-9][a-z0-9_-]{0,39}$", "description":"A figure brought in from a picture with ./run.sh agent bring PICTURE."},
          "sculpture": {"type":"string", "pattern":r"^[a-z0-9][a-z0-9_-]{0,39}$", "description":"A sculpture made with ./run.sh agent sculpt NAME. It keeps its own colours."},
          "model": {"type":"string", "pattern":r"^[a-z0-9][a-z0-9_-]{0,39}$", "description":"A model brought in from its file with ./run.sh agent bring FILE.glb. It keeps its own colours and pictures."},
          "place": {"type":"string", "pattern":r"^[a-z0-9][a-z0-9_-]{0,39}$", "description":"A picture turned into a place with ./run.sh agent bring PICTURE. The camera that took it stands at [0, 0, eye] and looks along +y."},
          "only": {"anyOf":[{"type":"string"}, array({"type":"string"},1,24)], "description":"What to take out of a place by name, such as person_1, or a list of names. The first one stands on position and the others round it as they were."},
          "without": {**array({"type":"string"},1,24), "description":"Parts of a place to leave out."},
          "blinks": {**array(number(0,3600),0,200), "description":"Seconds at which eyes in a place close. Without it they blink by themselves."},
          "clip": CLIP, "shapes": {**mapping(number(-2,2),200,r"^.{1,80}$"),"description":"Face shapes of a model by name, 0 to 1."},
          "do": {"anyOf":[*MOVE["anyOf"], array(MOVE, 1, 12)], "description":"What a figure or sculpture does: one move, or a list of moves with from and to in seconds. They add up."},
          "pose": {"anyOf":[POSE, array(record({"at":number(0,3600), "hold":{**number(0,3600),"description":"Seconds it stays before it goes on."}, "pose":POSE, "heading":{**number(-1080,1080),"description":"Degrees it has turned by then, counterclockwise from above. Its feet step round."}}, "at", "pose"), 1, 40)],
                   "description":"How a figure or sculpture holds itself, on top of what it does. A joint takes XYZ degrees: arm for its first joint, arm.1 for the next, arm.* to bend it evenly. An arm, a leg or the body can be put somewhere instead: left_arm {\"at\": [30, -30, 120], \"palm\": [0, 0, 1]} brings that hand there, in centimetres as the figure stands: x to the right in front view, y away, z up. A list goes from pose to pose, each reached `at` its second."},
          "life": {**UNIT, "description":"How much a figure or sculpture with bones breathes, blinks and shifts while it stands. 0 holds it still."},
          "lit": {"type":"boolean", "description":"Light a figure with the scene instead of showing the picture's own light."},
          **LETTERING, **PANEL,
          "depth": {**number(0,100), "description":"Thickness. For text a share of size, default 0.12. For a picture metres, default 0.004."},
          "person": PERSON, **dynamics.FIELDS(array,number,record,ID)}
thing = {**record(OBJECT), "oneOf": [{"required":["objects"]}, {"required":["shape","material"]}]}
SCENE = record({
    "version": choice("1"), "duration": number(.1, 60), "aspect": choice("wide", "portrait", "square"),
    "camera": record(CAMERA, "eye", "target"), "light": record(LIGHT),
    "lamps":{**mapping(record(LAMP,"position"),64),
             "description":"Bulbs, tubes and spotlights that light the scene and cast soft shadows. Set show to add the glowing bulb itself."},
    "views":mapping(record(CAMERA,"eye","target"),24),
    "cuts":{**array(record({"at":number(0,60),"view":{"type":"string","pattern":ID}},"at","view"),1,128),
            "description":"Switch to a named view or camera at increasing scene times before the end. Tracks use absolute seconds."},
    "materials": mapping(record(MATERIAL, "color"), 64, minimum=1),
    "objects": mapping(thing, 128, minimum=1),
    "ease": choice("linear", "smooth"),
    "tracks": {**mapping(array(array({}, 2, 2), 1, 128), 128, r"^([a-z][a-z0-9_.-]{1,120}|objects\.[a-z][a-z0-9_.-]{0,120}\.shapes\..{1,80})$"),
               "description":"Keys [second, value] by dotted name, such as camera.eye or objects.orb.position. A point can also go by a way: [8, {\"around\": [0, 0, 1]}] orbits until second 8, [8, {\"follow\": \"hero\"}] goes with hero, [6, {\"along\": [[4, 0, 1], [4, 9, 2]]}] flies a path. It begins at the key before, or at second 0 from the field itself. See describe way. A patch changes single keys by their second: {\"tracks\": {\"camera.eye\": {\"2\": [1, -8, 3], \"4\": null}}}."}
}, "version", "duration", "camera", "materials", "objects")

ANIMATED = {"camera": CAMERA, "light": LIGHT, "objects": TRANSFORM,
            "materials": {k: v for k, v in MATERIAL.items() if k != "color"},
            "lamps": {k: v for k, v in LAMP.items() if k not in ("color","show")}}


def track_spec(name, data):
    parts = data.get("split",{}).get(name) or name.split(".")
    group = parts[0]
    if group=="groups" and len(parts)==3 and parts[1] in data.get("groups",{}) and parts[2] in TRANSFORM:
        return TRANSFORM[parts[2]]
    if parts[-1]=="focus" and group in ("camera","views") and len(parts)==(2 if group=="camera" else 3):
        return number(.001,10000)                          # a word in focus moves by itself
    if group=="views" and len(parts)==3 and parts[1] in data.get("views",{}) and parts[2] in CAMERA:
        return CAMERA[parts[2]]
    if (len(parts)==4 and group=="objects" and parts[2]=="person" and parts[3] in PERFORMANCE
            and data["objects"].get(parts[1],{}).get("shape")=="person"):
        return PERFORMANCE[parts[3]]
    if (len(parts)>=4 and group=="objects" and parts[2]=="shapes" and data["objects"].get(parts[1],{}).get("shape")=="model"):
        return number(-2,2)
    if len(parts)==3 and group=="objects" and parts[2]=="glow" and data["objects"].get(parts[1],{}).get("shape")=="picture":
        return PANEL["glow"]
    if (group in ANIMATED and parts[-1] in ANIMATED[group]
            and ((group in ("camera", "light") and len(parts) == 2)
                 or (group in ("objects", "materials", "lamps") and len(parts) == 3 and parts[1] in data.get(group,{})))):
        return ANIMATED[group][parts[-1]]
    raise Problem("$.tracks." + name, "Use camera.eye, light.power, objects.ID.rotation or another animatable field")


def check_way(name, way, data, path):
    field = name.split(".")[-1]
    if field not in ways.POINTS:
        raise Problem(path, "A way moves a point, such as camera.eye or objects.ID.position. Give this track plain values")
    validate(way, WAY, path)
    ways.check(way, None, path)
    parts = data.get("split",{}).get(name) or name.split(".")
    own = parts[1] if parts[0] in ("objects","groups") else ""
    for word in ("around","follow"):
        if isinstance(way.get(word),str):
            whose,_ = ways.under(way[word], ways.names(data))              # hero, or a part of somebody such as hero.head
            if not whose or not {*ways.members(data, whose)}-{own}:
                raise Problem(f"{path}.{word}", "Choose " + ", ".join(k for k in ways.names(data) if k != own))
            if parts[0] in ("objects","groups") and data.get("layout",{}).get(parts[1]):
                raise Problem(f"{path}.{word}", "Inside a group or among copies give a point [x, y, z]. Move the whole group to follow a name")
    if parts[0]=="objects" and data["objects"][parts[1]]["shape"] in dynamics.SHAPES[1:] and "follow" not in way and way.get("face",True):
        raise Problem(path, "Keep weather and water world aligned. Add \"face\": false")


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


def check(data, where=None, apart=()):
    """Check a scene and return it as it is drawn, with groups and copies laid out."""
    keys = data.get("tracks") if isinstance(data, dict) else None
    for name, one in keys.items() if isinstance(keys, dict) else ():
        if isinstance(one, dict):
            raise Problem("$.tracks." + name, "This track has no keys to change yet. Send them all as a list, such as [[0, VALUE], [4, VALUE]]")
    validate(data, SCENE)
    data = ways.lay(data, apart)
    laid, paths, said = (data.get(k,{}) for k in ("layout","paths","said"))
    previous = -1
    for i,cut in enumerate(data.get("cuts",[])):
        if not previous<cut["at"]<data["duration"]:
            raise Problem(f"$.cuts[{i}].at","Use increasing cut times before the end")
        previous = cut["at"]
        if cut["view"]!="camera" and cut["view"] not in data.get("views",{}):
            raise Problem(f"$.cuts[{i}].view","Select camera or a named entry in views")
    if "camera" in data.get("views",{}):
        raise Problem("$.views.camera","The name camera refers to the primary camera. Choose another name.")
    props = {k for k,v in data["objects"].items() if k not in laid and v["shape"] not in ("person","figure","sculpture","model","place","sparks","pool","spray","dust","smoke","reeds")}
    for name, item in data["objects"].items():
        path = paths.get(name, "$.objects." + name)
        opts = item.get("person",{})
        check_performance(opts,data["duration"],path+".person")
        if "ground" in opts and (opts["ground"] in laid or data["objects"].get(opts["ground"],{}).get("shape")!="terrain"):
            raise Problem(path+".person.ground","Choose the ID of a terrain object")
        check_grasps(item.get("person",{}).get("grasp",[]),props,data["duration"],path+".person")
        if item["shape"] == "figure" and "figure" not in item:
            raise Problem(path+".figure", "Name the figure. Bring one in with ./run.sh agent bring PICTURE")
        for shape, missing in (("place","Name the place. Bring one in with ./run.sh agent bring PICTURE --kind place"), ("text","Say what it reads"), ("picture","Give the path of a PNG or JPEG")):
            if item["shape"] == shape and shape not in item:
                raise Problem(f"{path}.{shape}", missing)
        if item["material"] not in data["materials"]:
            raise Problem(path + ".material", "Choose " + ", ".join(data["materials"]))
        scattered = ("sparks","city","reeds","dust","smoke","spray")
        for key, shapes in (("tube", ("ring",)), ("count", scattered),
                            ("person", ("person",)), ("sculpture", ("sculpture",)), ("figure", ("figure",)), ("lit", ("figure",)), ("model", ("model",)), ("clip", ("model",)), ("shapes", ("model",)), ("pose", ("figure","sculpture","model")), ("do", ("figure","sculpture")), ("life", ("figure","sculpture","place")), *((k, ("place",)) for k in ("place","only","without","blinks")), *((k, ("text",)) for k in LETTERING), *((k, ("picture",)) for k in PANEL), ("depth", ("text","picture")), ("seed", ("terrain", "person", *scattered))):
            if key in item and item["shape"] not in shapes:
                raise Problem(path + "." + key, "Only used by " + ", ".join(shapes))
    for name, keys in data.get("tracks", {}).items():
        spec = track_spec(name, data)
        previous = -1
        if len(keys)<2 and not isinstance(keys[0][1],dict):
            raise Problem("$.tracks."+said.get(name,name), "Expected an array with 2 to 128 entries")
        for i, (time, val) in enumerate(keys):
            path = f"$.tracks.{said.get(name,name)}[{i}]"
            validate(time, number(0, data["duration"]), path + "[0]")
            if time <= previous:
                raise Problem(path, "Put keyframes in strictly increasing time order")
            if isinstance(val,dict):
                check_way(name, val, data, path + "[1]")
                if not time:
                    raise Problem(path + "[0]", "A way begins at the key before it, or at second 0. Give the second it arrives")
            else:
                validate(val, spec, path + "[1]")
            previous = time
    dynamics.check(data)
    if any(isinstance(val,dict) for keys in data.get("tracks",{}).values() for _,val in keys):
        data = dict(data, tracks=ways.tracks(data, where))
    return data
