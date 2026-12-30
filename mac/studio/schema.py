"""The same small JSON Schema vocabulary drives tool discovery and validation."""
import difflib
import math
import re
from . import dynamics, ways, face
from .grow import KINDS, GROUNDS, SEASONS, Planting
from .motor import MOTORS
from .nature import VOLUME_SPEC, WATER_SPEC, WEATHER_SPEC


class Unwritten(ValueError):
    """No font on this computer has a letter."""


class Problem(ValueError):
    def __init__(self, path, message):
        self.path = path
        super().__init__(message)


class Single(dict):
    """A field that speaks of single ones of many, each by the name it has in the picture, such as one house of a town."""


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
SPOT = {**array(number(0,1),2,2), "description":"Across and down from the top left of the whole picture, 0 to 1."}
POINT = {"take":{"type":"string","description":"Take ID or film name instead of scene. Give spot too."},
         "spot":SPOT, "to":{**SPOT,"description":"Second spot. Read there beside on."},
         "area":{**array(SPOT,3,128),"description":"Outline of a patch. Read on by share of the patch, largest first."}}


def mapping(item, limit, pattern=ID, minimum=0):
    return {"type": "object", "propertyNames": {"pattern": pattern},
            "additionalProperties": item, "minProperties": minimum, "maxProperties": limit}


def published(spec):
    """Share repeated schema nodes on the wire. Keep the validator's dictionaries intact."""
    seen, definitions = {}, {}
    names = {id(v):k for k,v in globals().items() if k.isupper() and isinstance(v,dict)}

    def copy(value):
        if isinstance(value,list):
            return [copy(v) for v in value]
        if not isinstance(value,dict):
            return value
        key = id(value)
        if key in seen:
            # On the second visit turn the first copy into a reference too.
            ref = seen[key]
            if "$ref" not in ref:
                name = names.get(key, f"s{len(definitions)}")
                definitions[name] = ref.copy()
                ref.clear()
                ref["$ref"] = "#/$defs/"+name
            return ref
        out = {k:copy(v) for k,v in value.items()}
        if isinstance(value.get("type"),str) or isinstance(value.get("anyOf"),list):
            seen[key] = out
        return out

    return {**copy(spec), "$defs":definitions}


def check_paths(value, options, prefix=""):
    photo, tracing = value.get("quality") == "photo", value.get("lighting") == "paths"
    if "paths" not in options:
        if photo or tracing or "paths" in value:
            field = "quality" if photo else "lighting" if tracing else "paths"
            raise Problem(prefix+field, "Photo needs a Mac with ray tracing, so on Linux use quality=high and omit lighting and paths")
    elif "paths" in value and not (tracing or photo and "lighting" not in value):
        raise Problem(prefix+"paths", "Omit paths unless lighting=paths")


def validate(value, spec, path="$"):
    if not spec:
        return
    if "anyOf" in spec and "properties" not in spec:
        fits = [sub for sub in spec["anyOf"] if type(value) in (dict, list) and sub.get("type") == ("object" if type(value) == dict else "array")]
        if len(fits) == 1:                                 # only one reading, so its own message says more
            return validate(value, fits[0], path)
        deepest = None
        for sub in spec["anyOf"]:
            try:
                validate(value, sub, path)
                return
            except Problem as exc:
                if len(exc.path) > len(deepest.path if deepest else path):
                    deepest = exc
        if deepest:
            raise deepest
        raise Problem(path, spec.get("description","Choose one of the listed forms"))
    kind = spec["type"]
    if kind in ("number", "integer"):
        if "enum" in spec:
            if type(value) != int or value not in spec["enum"]:
                raise Problem(path, "Choose " + ", ".join(map(str, spec["enum"])))
            return
        if (not (type(value)==int or isinstance(value,float) and math.isfinite(value)) or (kind == "integer" and type(value) != int)
                or not spec.get("minimum",-math.inf) <= value <= spec.get("maximum",math.inf)):
            if "maximum" not in spec: raise Problem(path, "Give a number"+(" at least "+str(spec["minimum"]) if "minimum" in spec else ""))
            raise Problem(path, f"Expected {kind} in [{spec['minimum']}, {spec['maximum']}]")
        if "exclusiveMinimum" in spec and value<=spec["exclusiveMinimum"]:
            raise Problem(path, f"Give a number greater than {spec['exclusiveMinimum']}")
    elif kind == "string":
        if not isinstance(value, str) or ("enum" in spec and value not in spec["enum"]):
            if isinstance(value, str) and path.endswith(".shape"):
                from .ask import nearest
                if near := nearest(value):
                    raise Problem(path, f"No shape called {value}. Try ./run.sh agent describe object {near}")
            raise Problem(path, "Choose " + (", ".join(f'"{word}"' for word in spec["enum"]) if "enum" in spec else "a string"))
        if "pattern" in spec and not re.fullmatch(spec["pattern"], value):
            raise Problem(path, "Expected a string matching " + spec["pattern"])
    elif kind == "boolean":
        if type(value) != bool:
            raise Problem(path, "Expected true or false")
        if value not in spec.get("enum", (value,)):
            raise Problem(path, "Only false goes here")
    elif kind == "null":
        if value is not None: raise Problem(path, "Only null goes here")
    elif kind == "array":
        lo, hi = spec.get("minItems",0), spec.get("maxItems",math.inf)
        if not isinstance(value,(list,tuple)) or not lo <= len(value) <= hi:
            raise Problem(path, "Give a list of rows" if hi==math.inf else f"Expected an array with {lo} to {hi} entries")
        for i, item in enumerate(value):
            validate(item, spec["prefixItems"][i] if "prefixItems" in spec else spec["items"], f"{path}[{i}]")
    elif kind == "object":
        if type(value) != dict:
            raise Problem(path, "Expected a JSON object")
        if not spec.get("minProperties", 0) <= len(value) <= spec.get("maxProperties", math.inf):
            raise Problem(path, f"Expected {spec['minProperties']} to {spec['maxProperties']} entries")
        props = spec.get("properties", {})
        # A Mac film can split its look across the film and shot. Check those once merged in resolve.
        if "lighting" in props and "quality" in props and ("dry_run" in props or "paths" not in props):
            check_paths(value, props, path+".")
        for form in spec.get("oneOf", ()):
            if form.get("type") == "object" and form.get("required") and form["required"][0] in value:
                return validate(value, form, path)
        forbidden = spec.get("not", {}).get("required")
        if forbidden and all(k in value for k in forbidden):
            raise Problem(path+"."+forbidden[-1], "Choose either "+" or ".join(forbidden))
        needs = [one["required"] for one in spec.get("oneOf", spec.get("anyOf", [spec])) if "required" in one]
        if props is OBJECT and value.get("shape") in ("crowd","measured","person"): needs = [["shape"]]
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
HEX = {"type": "string", "pattern": "^#[a-fA-F0-9]{6}$"}
SEED = number(0, 2147483647, "integer")
FLY = {**record({
    "to": XYZ, "subject": {"type":"string","description":"Keep a moving name such as hero or hero.head in the middle instead of target."},
    "via": {**array(XYZ,1,32),"description":"Places to pass through on the way, in order."},
    "at": {**array(number(0,60),1,32),"description":"A second for each place in via. Leave out for steady speed."},
    "clearance": {**number(.05,100),"description":"Room around the camera in metres. By default it grows with speed."},
    "bank": {**number(0,2),"description":"How far to lean into turns. 1 is usual, 0 keeps the horizon level."}
}, "to"), "description":'Fly from eye to this end, watching target and dodging obstacles, including arriving parts and fragments. Try "fly":{"to":[6,3,2],"subject":"hero"}.'}
ON = {"type":"string","description":"Parent frame, e.g. car, hero.left_palm, flock.3 or flock for every copy. Position, rotation and scale are local."}
CAMERA = {"on":ON, "fly": FLY, "eye": XYZ, "target": XYZ,
          "fov": {**number(3,140),"units":"degrees","default":45,"description":"Vertical field of view. Lower it to zoom in."},
          "near": {**number(.000001,249.999),"units":"m","description":"Near clipping plane in metres. Leave out to follow nearby things."},
          "roll": {**number(-3600,3600),"description":"Lean in degrees, to the right above zero. Animate it to bank into a turn. Default 0."},
          "focus": {"units":"m or subject","examples":[3],"anyOf":[number(.001,10000),{"type":"string"},{"type":"boolean","enum":[False]}],"description":"What the lens keeps sharp. auto follows whoever speaks, else whoever acts, else whoever the camera looks at. A name such as hero or hero.left_hand also tells inspect who matters and stays in focus after frame. Or metres, which can be animated for a focus pull. false keeps everything sharp."},
          "breathing": {**number(-.15,.15),"description":"Fractional focal length change at one metre, default zero."}}
CLOUDS = {name:dict(base=base,height=h,scale=scale,density=d,cover=c,stretch=stretch,detail=detail,wind=[6,1])
          for name,base,h,scale,d,c,stretch,detail in (("cumulus",1400,670,850,10,.49,1,.8),
              ("cirrus",6500,390,680,1.2,.43,6,1),("storm",610,1800,1560,19,.92,1.4,.7))}
SKIES = {name:dict(time=hour,clouds=cover,haze=haze,ground=[0,0,0],aurora=[0,0,0],layers=[],water=0)
         for name,hour,cover,haze in (("earth",12,0,.26),("overcast",11,1,.48),("storm",16.8,.98,.94),("moonlit",22,0,.12))}
ANGLE = {"type":"number"}
POSITIVE = {**ANGLE,"minimum":0}
BODY = record(dict(sun={**array({},2,2),"prefixItems":[ANGLE,number(-90,90)]},color=array(POSITIVE),
                   power=POSITIVE,radius=number(.00001,90),ring={**ANGLE,"minimum":1},tilt=ANGLE,glow=POSITIVE,
                   shade={**UNIT,"description":"0 for a bright disk, 1 for a shaded sphere. Dim lights get more shade."}))
LAYER = record(dict(level=ANGLE,height={**ANGLE,"minimum":.00001},density=POSITIVE,color=array(POSITIVE)))
SPAN = {**ANGLE,"minimum":.00001}
CLOUD = record(dict(like={"type":"string"},base=ANGLE,height=SPAN,scale=SPAN,stretch=SPAN,density=POSITIVE,
                    cover=UNIT,detail=UNIT,wind=array(ANGLE,2,2)))
PANEL = record(dict(toward={**XYZ,"description":"Direction from the scene to the middle of the panel."},
                    size={**array(number(.1,360),2,2),"description":"Width and height in degrees, up to 360 by 180."},
                    turn={**ANGLE,"description":"Degrees it is turned about its middle."},
                    color=HEX,power={**number(0,1000),"description":"How bright it is. 0 for a black flag. Default 1."}),"toward","size")
LIGHT = {"exposure":{"anyOf":[number(-6,6),choice("keep it dark")],"units":"stops","examples":[0],"description":"Lock exposure with a number, or keep it dark to adapt one stop lower."},
         "like":{"type":"string","description":"Start with "+", ".join(SKIES)+". Try describe sky storm for the row."},
         "bodies":{"type":"array","items":BODY,"examples":[[]],"description":"Replace the sun. Give sun [azimuth,elevation], radius and tilt in degrees, linear color, power, glow and outer ring in radii. Each casts a shadow in Film on a ray tracing Mac. [] for dark."},
         "layers":{"type":"array","items":LAYER,"description":"Air thickest at level, thinning over height metres. Give linear color and density per metre."},
         "ground":{**array(POSITIVE),"description":"Linear light rising from the ground."},
         "panels":{"type":"array","items":PANEL,"maxItems":16,"description":"Soft boxes and black flags seen only in what shines: metal, eyes, skin, leather. They light nothing, so keep the lamps. A later one covers those before it. Linux only."},
         "aurora":{**array(POSITIVE),"description":"Linear color and brightness of drifting curtains."},
         "water":{**POSITIVE,"default":0,"units":"m","examples":[3],"description":"Water up to this Z in metres. 0 for air."},
         "time": {**number(0,24),"units":"hours","examples":[17.5],"description":"Solar hour. Sunrise 6, noon 12, sunset 18. Sets sun, sky and air. Metal Film follows surfaces across neighbouring frames."},
         "sun": {**array({},2,2),"prefixItems":[number(-3600,3600),number(-90,90)],"description":"Azimuth from +X toward +Y and height (-90 to 90) in degrees. Overrides time."},
         "real": {"type":"boolean","description":"Use daylight with direction. Already on with time or sun."},
         "haze": {**UNIT,"default":.26,"description":"Daylight visibility. About 200 km at 0, 70 km at .26, 23 km at .5, 5 km at 1."},
         "direction": array(number(-1, 1)), "power": number(0, 32),
         "area_position":{**XYZ,"description":"Centre of the area light in world metres. Set area_radius above zero."},
         "area_radius":{**number(0,100),"description":"Disk radius in metres. Zero uses the sun. Choose reflections or gi for moving shadows."},
         "wind":{**array(number(-60,60),2,2),"description":"World XY velocity in m/s for hair, clothes, coats, reeds, dust, smoke and spray. 5 lifts long hair."},
         "color": COLOR, "ambient": number(0, 4), "fog": number(0, 2),
         "horizon": COLOR, "zenith": COLOR, "reflection_z": number(-500, 500),
         "clouds": {"anyOf":[UNIT,{"type":"string"},CLOUD],"description":"Cover 0 to 1, cloud name or row. Try describe cloud cumulus. Base, height and scale in metres, wind in m/s, density through the whole bank."}, "stars": UNIT,
         "air": {**number(0,50),"units":"relative","description":"Dust in the air that shows beams from lamps and shafts of sun. 0 is clear, 1 a hazy room."},
         "softness": {**number(0,20),"units":"degrees","examples":[1],"description":"Sun radius. Increase to soften shadows. Default .27 by day, .4 for the moon."}}
TRANSFORM = {"position": XYZ, "rotation": array(number(-36000, 36000)),
             "scale": array(number(.001, 500))}
from .matter import ROWS, WISH
MATTER = list(ROWS)
NAMED = {"type":"string","examples":MATTER}              # any word: one with no row of its own takes the nearest
MILLIMETRES = number(0,100)
STUFF = dict(hard={"type":"number","minimum":.001,"maximum":100000,"description":"In megapascals: snow .02, oak 60, concrete 500, steel 1800, granite 4000."},
    brittle={**UNIT,"description":"0 dents and flows, 1 chips and cracks."},spring={**UNIT,"description":"The share of a blow it gives back, as rubber does."},
    heavy={**number(1,30000),"description":"Kilos in a cubic metre."},skin={**MILLIMETRES,"description":"Millimetres of paint or varnish. A mark that goes deeper shows what is under it."},
    under={"anyOf":[HEX,{"type":"string","pattern":"^([^#].*)?$"}],"description":"What lies under the skin: a colour such as #b8bcc0 or a material such as steel."})
INVENT = record(dict(STUFF,like=NAMED,piece={"type":"string","description":"JPEG or PNG, or bed, split, furrow, smooth, soil, litter, sand, snow, cast, fired, grain, oxide, weave or hide."},across={"type":"number","exclusiveMinimum":0},
    lay=choice("free","along","laid","heap"),round=UNIT,shift=UNIT,unit=array({"type":"number","minimum":.000001},2,2),joint=POSITIVE,mortar=HEX,grout=choice(*MATTER),color=HEX,angle=ANGLE,
    crystal=POSITIVE,rise=number(-1,1),relief=POSITIVE,contrast=POSITIVE,years=POSITIVE,scale=number(.01,1000),colors=array(HEX,2,4),glow=number(0,16),
    cells={**array({"type":"number","minimum":.01},2,2),"description":"Width and length in millimetres of the small things it is made of, seen from close by: pores of oak, cuts in steel, crystals of marble, fibres of cloth."},
    dense={**UNIT,"description":"How much of the face they take."},deep={**number(-10,10),"description":"How far they sink in, in millimetres. Below zero they stand out."},
    stray={**number(0,180),"description":"Degrees from one layer of them to the next. 0 keeps to the grain, 90 crosses like thread."},
    **dict.fromkeys("roughness metal cracks moss wet dust rust range through veins patina stain peel frost burn bleach drinks".split(),UNIT)))
INVENT = record(dict(INVENT["properties"],wish={"type":"string"},mix={"anyOf":[NAMED,INVENT],"description":"Give a second name or piece and its fields."},share=UNIT))
MADE = {"anyOf":[NAMED,INVENT], "description":'Try "granite", {"like":"granite","wish":"mossy and old"} or {"piece":"photo.jpg","across":1.2} in metres. Try describe made granite. Give more or less with a field. Wishes include '+", ".join(WISH)+'.'}
MATERIAL = {"color": HEX,
            "made":MADE, "top":MADE,
            "wear":{**UNIT, "description":"Dirt, chips and damp, strongest low down and on edges."},
            "stuff":{"anyOf":[NAMED,record(dict(STUFF,like=NAMED))],"description":'What a blow finds. Without it that follows from made, or from metallic, transmission and roughness. Try "oak" or {"like":"steel","skin":0.1}.'},
            "drinks":{**UNIT,"description":"How much rain soaks in. A solid sheds its rain unless this is given: 0 lets water stand on a flat top, as on a roof with no drain."},
            "transmission":{**UNIT,"description":"Glass clarity. Use reflections or gi for refraction through closed geometry."},
            "thickness":{**number(0,.255),"description":"Glass absorption depth in metres. Steps of 1/128 mm below 1 mm, then whole millimetres. Zero uses traced distance."},
            "brush":{**UNIT,"description":"Strength of directional grooves and elongated highlights on a surface."},
            "roughness": UNIT, "metallic": UNIT, "grain": UNIT, "reflection": UNIT,
            "emission": {**number(0,16),"examples":[4],"description":"Glow. With daylight in Metal Film a glowing solid lights nearby surfaces in its color. Try 4."}}
LAMP_GUIDE = {
    "grey_card":"Grey card facing an unblocked white point lamp, power/max(.01,d*d) at d metres. Power 1 gives 4 at 0.5 m, 1 at 1 m, 0.25 at 2 m before material and exposure. Double power for +1 stop. Radius, tubes and spot edges change this.",
    "try_at_1m": {
        "dark room": dict(power=1,light=dict(bodies=[],ambient=0,exposure=0)),
        "daylight": dict(power=8,light=dict(time=12,exposure=0)),
        "mist": dict(power=2,air=.5,light=dict(time=18,air=1,exposure=0)),
        "under water": dict(power=4,light=dict(time=12,water=3,exposure=0)),
    },
}
LAMP = {"on":ON, "position": XYZ, "to": {**XYZ,"description":"Other end of a tube light. Leave out for a round bulb."},
        "color": MATERIAL["color"], "power": {**number(0,1000),"units":"relative","description":"Lamp brightness at one metre. See describe lamp for grey card and room settings."},
        "radius": {**number(.001,10),"description":"Bulb or tube radius in metres. Try .05 for a sharp shadow or .2 for a soft one. In Metal Film use samples=4 for fine edges."},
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
    "ground":{"type":"string","pattern":ID,"description":"Name of a terrain or land object to walk on."},
    "load_kg":number(0,35),"coat":UNIT,"locks":UNIT,
    "pushes":array(record({"at":number(0,3600),"impulse":array(number(-60,60),2,2)},"at","impulse"),1,16),
    "speech":{**array(record({"at":number(0,3600),"sound":choice("rest","M","F","A","E","O","U","L","S","T")},"at","sound"),1,128),
              "description":"Timed mouth poses in increasing seconds. Use M for lip closure and rest for silence."},
    "grasp":{**array(GRASP,1,16),"description":"Follow a prop during start..end seconds. Give left and/or right grip centers in prop-local coordinates. Allow blend seconds on either side for reach and release (default 0.55). Mug handle [0.11,0,0.08]."},
    "motion": choice("idle", "walk", "run"), "tempo": number(.1,3),
    "route":{**array(MOVE,1,32),"description":"Ordered moves in metres, degrees and seconds. Ends at rest."},
    "incline":{**number(-18,18),"description":"Uniform slope in degrees for continuous travel. Positive is uphill."},
    "in_place": {"type":"boolean"}, "phase": UNIT, "height": dict(number(1.35,2.25),units="m"),
    "build": number(.72,1.48), "shoulders": number(.75,1.32), "hips": number(.75,1.32),
    "muscle": UNIT, "waist": number(.8,1.25), "leg_length": number(.94,1.06),
    "stride": number(.65,1.15),
    "jaw": number(-1,1), "style": UNIT, "cut": {"type":"string","description":"Try bun, swept, none or describe hair."},
    "tailored": {"type":"boolean","description":"Sloped shoulders, a low collar and a shaped neck."},
    **{k:MATERIAL["color"] for k in ("skin","hair","eyes","trousers","shoes")},
    **PERFORMANCE})
EXPRESSION = record({"speech":{**PERSON["properties"]["speech"], "maxItems":1024}, **{k:PERFORMANCE[k] for k in ("mouth","smile","smirk","gaze","brow","brow_left","brow_right","blink")}})
PERSON_DEFAULTS = dict(motion="idle", tempo=1, phase=0, in_place=False, height=1.75, build=1, shoulders=1, hips=1,
                       muscle=.35, waist=1, leg_length=1, stride=1, cut="swept", tailored=False, smile=.16,
                       skin="#b0866c", hair="#34201b", eyes="#57827a", trousers="#263046", shoes="#382827")
for field, spec in PERSON["properties"].items():
    if field in PERSON_DEFAULTS or spec["type"] == "number" and field not in ("blink","left_grip","right_grip"):
        PERSON["properties"][field] = dict(spec, default=PERSON_DEFAULTS.get(field, 0))
SHAPES = ("land", "plant", "sphere", "ring", "box", "cylinder", "terrain", "city", "building", "car", "sparks", "person", "measured", "crowd", "mug", "carrier", "bottle", "figure", "sculpture", "model", "place", "text", "picture", *dynamics.SHAPES)
MOVES = ("idle", "walk", "run", "turn", "wave", "small_wave", "cheer", "point", "beckon", "clap", "shrug", "talk", "bow", "look", "nod", "sit", "rise", "blink", "wink", "glance", "hop", "dance", "groove", "two_step", "salsa", "charleston", "bounce", "sway", "skate", "flap", "fly")
MOVE = {"description":"Choose a move or give its name with from and to.", "anyOf":[choice(*MOVES), record({"move":choice(*MOVES), "from":number(0,60), "to":number(0,60), "by":{**number(-1080,1080),"units":"degrees","description":"For turn: degrees, counterclockwise from above. For glance: degrees the eyes go to its left, below nought to its right."},
    "bpm":{**number(20,300),"description":"For dances, nod, hop, cheer, clap and skate: beats a minute of the music it keeps time with."}, "beat":{**number(-3600,3600),"description":"With bpm: a second at which one of the beats falls. Default from."},
    "speed":{**number(0,12),"description":"For skate: metres a second. 0 stays on the spot."}, "arms":{**choice("with","against"),"description":"For skate: whether each arm swings with the leg on its side or against it. Default with."}}, "move")]}
WAY = array(number(-1,1),3,3)
PUT = record({"at":{**array(number(-1000,1000),3,3),"description":"Where the hand (the root of its fingers) or the foot (the floor under its ankle) goes, in centimetres."},
              "fingers":{**WAY,"description":"The way the hand points."}, "palm":{**WAY,"description":"The way the palm faces."}, "elbow":{**WAY,"description":"The way the elbow goes."},
              "grip":{"anyOf":[number(-1,1),mapping(number(-1,1),8,r"^[a-z][a-z0-9_]*$")],"description":"0 is an open hand and 1 a fist. By finger: {\"index\": 0, \"rest\": 0.9} points. On hands with jointed fingers spread fans them out."},
              "toes":{**WAY,"description":"The way the foot points."}, "sole":{**WAY,"description":"The way the sole faces."}, "knee":{**WAY,"description":"The way the knee goes."}, "bend":{**number(-90,90),"description":"Degrees the toes bend up."},
              "move":{**array(number(-1000,1000),3,3),"description":"For the body: centimetres it moves. Down to sit or kneel."}, "turn":{**array(number(-180,180),3,3),"description":"For the body: XYZ degrees it turns at the hips."}})
POSE = mapping({"anyOf":[array(number(-180,180),3,3), PUT]},64,r"^.{1,80}$")
CLIP = {"anyOf":[{"type":"string"}, array(record({"clip":{"type":"string"}, "from":{**number(0,3600),"description":"Second of the scene it begins."}, "to":number(0,3600), "start":{**number(0,3600),"description":"Second of the clip it begins at."},
                                                  "speed":number(-10,10), "loop":{"type":"boolean"}, "blend":{**number(0,10),"description":"Seconds to ease in from the clip before it. Default 0.3."}}, "clip"),1,24)],
        "description":"What a model plays: the name of a clip in its file, or a list of clips with from in seconds. Leave out for its first clip. none holds it still."}
LETTERING = {
    "text": {"type":"string", "description":"What a text object says, in solid letters that stand on position and face -y. \\n starts a line. Set font, size, depth, bevel, align, spacing and line beside it. The material colours it."},
    "font": {"type":"string", "description":"Any font on this computer by its name, such as Didot Bold, Futura or SF Pro Heavy. Default Helvetica Neue Bold. Another font steps in for letters it does not have."},
    "size": {**number(.001,1000), "description":"Height of a capital letter in metres (1), or width of a city (default 720)."},
    "bevel": {**number(0,20), "description":"How far the front edge is rounded, as a share of size. Default 0.012."},
    "align": {**choice("left","center","right"), "description":"Which part of each line stands at position. Default center."},
    "spacing": {**number(-1,20), "description":"Extra room between letters, as a share of size."},
    "line": {**number(.1,20), "description":"From one line down to the next, in font sizes. Default 1.25."}}
PANEL = {
    "picture": {"type":"string", "description":"Path of the PNG, JPEG, MP4 or MOV that a picture object shows. A movie plays from its start, again and again. It stands on position and faces -y. Set width, height, corner, depth and glow beside it. It keeps its own colours and takes roughness and metallic from the material. Give paths on the command line. MCP and agent call can draw a revision that was saved there."},
    "width": {**number(.0001,10000), "description":"Metres. Default 1. For a building the style gives the default."},
    "height": {**number(.0001,10000), "description":"Metres. For a plant, metres to its top. Leave out to keep the shape of a picture. For a city, skyline height (190). For a building, scale the storeys and roof together."},
    "corner": {**number(0,5000), "description":"Radius of rounded corners in metres."},
    "glow": {**number(0,100), "description":"Light from a plant. For pictures 0 is a print, lit by the scene. 1 is a screen about as bright as the picture itself. Can be animated. Choose gi for its light to fall on the room."}}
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
WORD = {"type":"string"}
METRES = number(.0001,10000)
def series(item,least=0):
    return {"type":"array","items":item,"minItems":least}


def either(about,*specs):
    return {"anyOf":list(specs),"description":about}


def joining(item):
    """A list that joins the one a row has, or one that stands in its place. See grow.added."""
    return either('A list joins what the row has. Give [] to clear that or {"only":[...]} to use yours alone.',series(item),record(dict(only=series(item))))


PHYSIQUE = record(dict(legs=series(array({"type":"number"},2,2)),like=WORD,seed={"type":"integer","minimum":0},shift={"type":"object","additionalProperties":XYZ},age=POSITIVE,sex=UNIT,muscle=UNIT,proportions=UNIT,ancestry=array({"type":"number","minimum":0}),missing=series(WORD),**dict.fromkeys("height weight bmi waist shoulder inseam shoe arms hump".split(),{"type":"number"})))
HOLD = record(dict(center=XYZ,half=XYZ,radius={"type":"number","minimum":0}),"center")
GOAL = record(dict(like=WORD,route=series(PERSON["properties"]["route"]["items"],1),period={"type":"number","exclusiveMinimum":0},
                   lap=UNIT,run=UNIT,tired=UNIT,limp=UNIT,seat=XYZ,to=XYZ,gaze=XYZ,
                   **dict.fromkeys("at travel turn heading lean drop sway beat wave".split(),{"type":"number"}),
                   **{f+"_"+s:XYZ for f in "hand reach foot elbow knee fingers edge".split() for s in "lr"},
                   **{"hold_"+s:HOLD for s in "lr"},
                   **{"grip_"+s:either("Name or five curls from thumb to little finger",WORD,array(UNIT,5,5)) for s in "lr"}))
BEATS = series({**GOAL,"required":["at"]},1)
INTENT = either("Try describe goal wave. Give a name, a goal or rows at increasing seconds. Hand, foot, seat, gaze and to in metres. Reach from shoulder in arm lengths.",WORD,record({**GOAL["properties"],"beats":BEATS}),BEATS)

CONTACT = dict(contacts={"type":"object","additionalProperties":either("World XYZ or a point such as cup.rim",XYZ,WORD)},aside={"type":"number"},join_l=XYZ,join_r=XYZ,**dict.fromkeys("touch grasp sip tilt swing carry lift turns bob offer".split(),{"type":"number"}))
ROUTE_STEP = either("Give a walk in metres, turn in degrees, wait in seconds or stairs with tread and rise",
                    *(record({key:{"type":"number"}},key) for key in ("walk","turn","wait")),
                    record(dict(stairs={"type":"integer"},rise={"type":"number"},tread={"type":"number"}),"stairs"))
DEED = record(dict(GOAL["properties"],**CONTACT,impaired=UNIT,gravity={"type":"number","exclusiveMinimum":0},route=series(ROUTE_STEP,1),
                   release={"type":"number","exclusiveMinimum":0},velocity=XYZ,flight={"type":"number","exclusiveMinimum":0},land=XYZ,rungs={"type":"boolean"},transport={"type":"boolean"},back={"type":"boolean"},handles=array(WORD,2,2),meet=XYZ,thing=WORD,site=WORD,hand=choice("left","right","both"),sitting={"type":"boolean"},
                   bpm={**number(20,300),"description":"For dances, nod, hop, cheer and clap: beats a minute of the music. Without it each dance has a pace of its own. beat is a second of the shot at which one of them falls."},
                   approach={"type":"number"},by={"type":"number","units":"s"},seconds={"type":"number","exclusiveMinimum":0},
                   speed={"type":"number","exclusiveMinimum":0},beats=series(record(GOAL["properties"]|CONTACT,"at"),1)))
DEEDS = either("Try walk 3 m, turn left, wait 2 s or drink from the cup",WORD,DEED)
PERSON["properties"].update(pose={"type":"object","additionalProperties":XYZ,"description":"Local XYZ turns in degrees by bone, as in head or upperarm_l."},
                            verbs={"type":"object","additionalProperties":DEED},do=dict(either("One deed or a list in order",WORD,series(DEEDS,1)),examples=[["wave"]]),
                            physique=either("Try athlete or a row from describe body",WORD,PHYSIQUE))
LENGTH_M = {"type":"number","minimum":0}
CHAIN = series(array({"type":"number"},4,5),2)
TINT = either("A colour as #a0522d or linear [r,g,b]",HEX,array(UNIT))
FUR = either("Try fur, feathers, scales or false for bare skin",{"type":"boolean"},WORD,record(dict(like=WORD,lie=XYZ,length=LENGTH_M,width=LENGTH_M,vane=LENGTH_M,
             count={"type":"integer","minimum":1},curl={"type":"number"},spread=LENGTH_M,color=TINT,tip=TINT,tuft=UNIT,fringe=number(0,3),seed=SEED)))
# What a coat's colours keep to, and what rises or hollows on the skin under it.
MARK = record(dict(color=TINT,on=series(WORD,1),near=array(number(-100,100),4,4),face=XYZ,below=number(-100,100),spots=LENGTH_M,stripes=LENGTH_M,along=XYZ,
                   share=UNIT,soft=UNIT,cover=UNIT),"color")
SEGMENT_ON = either("A segment name such as fore, or several",WORD,series(WORD,1))
FORM = record(dict(path=series(XYZ,1),radius=LENGTH_M,rise=number(-10,10),color=TINT,on=SEGMENT_ON,flat=UNIT,hair=number(0,40),both={"type":"boolean"}),"path")
PLACE = either("A joint counted from 0, as in 2, or at, size, turn and like",{"type":"number"},record(dict(at={"type":"number"},size=LENGTH_M,turn={"type":"number"},like=WORD)))
UNDER = {"type":"object","description":"What shows under the skin and at which joint, as in {\"knee\":2,\"cord\":2}. See describe under.",
         "additionalProperties":either("One place or a list of them",PLACE,series(PLACE,1))}
PAD = either("Try sole, toes, hoof or claw",WORD,record(dict(like=WORD,toes={"type":"integer","minimum":1},
             length=LENGTH_M,width=LENGTH_M,nail=LENGTH_M,color=HEX,pad=LENGTH_M,thick=LENGTH_M,
             wall=either("A hoof wall: true, or its slope and heel in degrees",{"type":"boolean"},record(dict(slope=number(20,89),heel=number(20,89)))))))
PACE = either("Try describe gait",WORD,record(dict(like=WORD,duty={"type":"number","minimum":0,"exclusiveMaximum":1},
              stride=LENGTH_M,offset=UNIT,pair=UNIT,bounce=UNIT,bend=UNIT,wing=UNIT)))
DEED["properties"]["gait"] = PACE
SEGMENT = either("Joint centres, radius and optional depth in metres",CHAIN,record(dict(path=CHAIN,
          foot=either("Try toes or hoof",{"type":"boolean"},PAD),phase=UNIT,kg=LENGTH_M,color=HEX,swing=XYZ,join={"type":"boolean"},level=UNIT,
          coat=FUR,swell=series({"type":"number","minimum":-.9,"maximum":3}),made=MADE,lag=UNIT,flap=UNIT,eye=HEX,lid={"type":"boolean"},
          nostril=number(0,4),mouth={"type":"boolean"},cup=UNIT,open=XYZ,inner=TINT,square=UNIT,wet=UNIT,form=series(FORM),under=UNDER,horn={"type":"boolean"})))
RIG = record(dict(like=WORD,color=HEX,belly=HEX,kg=LENGTH_M,coat=FUR,marks=series(MARK),form=series(FORM),gait=PACE,made=MADE,segments={"type":"object","additionalProperties":SEGMENT}))
PERSON["properties"].update(rig=either("Try describe rig dog or give segments",WORD,RIG),who=PERSON["properties"]["physique"],gravity=DEED["properties"]["gravity"])
SITES = record(dict(rungs=series(XYZ,1),seat=XYZ,opening=XYZ,hinge=XYZ,hold=XYZ,hold_l=XYZ,hold_r=XYZ,kg={"type":"number","minimum":0},radius=METRES,rim=METRES))
SITES["additionalProperties"] = XYZ

XY = array(number(-10000,10000),2,2)
OUTLINE = series(XY,3)
DISTANCE = number(-10000,10000)
FORMS = series(record(dict(boxes=series(array(DISTANCE,6,6),1),tubes=series(series(array(DISTANCE,4,4),2),1),color=HEX,glow=number(0,100),kind={"type":"string","enum":["grass"]})),1)
SIDE = either("A wall as somebody in the street sees the house: street, back, left or right. Or a compass point such as northwest, or its number.",WORD,SEED)
BAY = either("A part or scene object by name, or change a part with like.",WORD,
             record(dict(plant=XYZ,steam=XYZ,ground={"type":"boolean"},opening={"type":"boolean"},entry={"type":"boolean"},like=WORD,object=WORD,size=METRES,out=number(-10000,10000),up=number(-10000,10000),
                         turned=series(array({},5,5)),bay=METRES,reveal=number(0,10000),sag=number(0,10000),cut=array(UNIT,3,3),on={"type":"boolean","description":"Only where there is a balcony to stand on."},under={**UNIT,"description":"Left out where the sill lies lower than this share of the storey."},
                         first={**SEED,"description":"The first storey that has it, 0 for the street."},profile=series(XY,2),side=SIDE,storey=SEED,at=either("Bay number or middle",WORD,SEED),chance=either("A chance or powers of the local factors",UNIT,{"type":"object","additionalProperties":POSITIVE}),
                         color=HEX,ink={**WORD,"description":"What a board without a colour is made as: wall, sash, panel or cap."},made=MATERIAL["made"],rhythm=number(1,2147483647,"integer"),boards=series(array({},6,8)))))
ATTACH = dict(sign=series(either("A sign or its fields. Try describe sign blade.",WORD,record(dict(
    like=WORD,name=WORD,text=either("Words or a choice of words",WORD,series(WORD,1)),font=WORD,spacing=DISTANCE,
    picture=WORD,start=number(0,3600),speed=DISTANCE,tubes=series(series(XY,2)),bulbs=METRES,radius=METRES,fault=UNIT,
    color=HEX,back=either("Colour or colours in bay order",HEX,series(HEX,1)),glow=number(0,100),width=METRES,height=METRES,depth=METRES,
    roof={"type":"boolean"},across=DISTANCE,up=DISTANCE,out={**DISTANCE,"description":"Metres before the wall. A flat sign stands clear of ledges and balconies by itself."},turn=DISTANCE,
    fill={**array(UNIT,2,2),"description":"Size as shares of the whole wall, [across, up]. Then up is a share of the whole height."},drawn={"type":"boolean","description":"Show what the shop sells as a neon drawing."},
    side=SIDE,storey=SEED,at=either("Bay or middle",WORD,SEED),rhythm=number(1,2147483647,"integer"),chance=UNIT)))),
    stack=series(either("A building style with offset XYZ, turn, repeat, step XYZ and chance. Try describe stack bridge.",WORD,{"type":"object"})))
BAY["anyOf"][1]["properties"]["sign"] = ATTACH["sign"]
WARE = record(dict(like=WORD,turned=series(array({},2,3),2),cut=series(XY,3),deep=METRES,boxes=series(array({},7,7)),tubes=series(series(XYZ,2)),
                   thick=METRES,at=series(XYZ,1),colors=series(HEX,1)))
ROOM = either("Room use or fields. Try describe room flat.",WORD,record(dict(like=WORD,bay=METRES,parts=series(BAY),stock=series(series(BAY),1),
              lives={**series(record(dict(often=POSITIVE,parts=series(BAY),chance={"type":"object","additionalProperties":POSITIVE}))),"description":"Who lives there, dealt out flat by flat in a house with balconies of its own: how often against the others, what they put in the window and on the balcony, and chance as powers of wealth, need, climate, freedom, age and density."},
              hours=either("Opens and closes, or [] when it has closed for good",array(number(0,24),2,2),{"type":"array","maxItems":0}),light=HEX,sign=ATTACH["sign"],blade=ATTACH["sign"],tubes={**series(series(XY,2)),"description":"Its neon drawing. Left out, the first ware is drawn."},
              name={"type":"string","description":"What the sign says."},wide={**SEED,"description":"Bays one tenant takes."},people={**SEED,"description":"How many are in it at its fullest, half way through its hours. Two more for each are in the street because of it."},linger={**SEED,"description":"How many stand before its door then."},bright=POSITIVE,walls=HEX,ink={**HEX,"description":"Neon."},
              goods={"type":"array","items":{"type":"array","prefixItems":[either("A ware such as mask, an object in the scene, or its form. Try describe ware mask.",WORD,WARE,series(WARE,1)),
                  either("Try window, shelf, table, counter, wall, floor or hung. See describe laid shelf.",WORD,
                      record(dict(like=WORD,up=series(number(0,100),1),at=DISTANCE,deep=METRES,body={"type":"boolean"},hang={"type":"boolean"},gap={**POSITIVE,"description":"Room one takes as a multiple of its width."},turn=DISTANCE))),SEED],"minItems":2,"maxItems":3},
                  "description":"What is sold, how it is laid out and how many to a bay. The first lies in the window."})))
ROOM["anyOf"][1]["properties"]["inside"] = {"type":"array","minItems":1,"items":{k:v for k,v in ROOM["anyOf"][1]["properties"]["goods"].items() if k!="description"},
    "description":"What stands there when no goods are given. Each house takes one of these."}
ROOM["anyOf"][1]["properties"]["bays"] = {"type":"object","propertyNames":{"pattern":"^[0-9]+$"},
    "additionalProperties":either("Another use in this bay",WORD,record(dict(like=WORD,hours=array(number(0,24),2,2),light=HEX,parts=series(BAY))))}
LINES = dict(like=WORD,up=series(UNIT,1),across=series(UNIT,1),every=number(1,2147483647,"integer"),storey=SEED,span=array(UNIT,2,2),side=SIDE,
             color=either("A colour or colours to pick from",HEX,series(HEX,1)),glow=number(0,100),width=METRES,out=DISTANCE,chance=UNIT)
AFTER = record(dict(like=WORD,many=number(1,100,"integer"),area=array(METRES,2,2),forms=FORMS,grows={**UNIT,"description":"Height as a share of the house, for forms one metre high."},often=UNIT,chance=either("A chance or powers of what the place is like",UNIT,{"type":"object","additionalProperties":POSITIVE})))
LIFE = dict(skyline={**UNIT,"description":"How much a place shows above the street by itself: lines of light, large signs and what stands on its roofs."},
            rooftop={**series(either("What stands on the roof by name or as a row. Try describe rooftop tank.",WORD,AFTER)),"description":"What stands on a flat roof, [] for none. When nobody says it follows technology, wealth, density and height."},
            lights={**series(either("Lines of light by name or by their fields. Try describe lights edges.",WORD,record(LINES))),"description":"Lines of light on a house, [] for none. When nobody says they follow neon, technology and height."},
            rooms=series(either("One use or a choice for this floor",ROOM,series(ROOM,1))),hour=number(0,24),wealth=POSITIVE,above=POSITIVE,density=UNIT,trade=UNIT,neon=UNIT,climate=UNIT,law=UNIT,technology=UNIT)
HOME = dict(width=8,depth=9,storeys=[3.3,3],bay=2.6,wall="plaster",frame="wood",tiles="brick",
            color="#ffebc6",trim="#6b4632",cap="#bb7051",roof="hip",rise=2.4,eaves=.32,
            parts=["window","door"],reveal=.24,lay=[.24,.19],chimney=.55,age=.23,abandoned=0,broken=0,grown=0)
STYLES = dict(
    timber=dict(parts=["window","door","column","beam","brace"],roof="gable",door="#337173",trim="#502e22",tiles="rock",cap="#636975"),
    adobe=dict(roof="flat",lay=[],chimney=0,rise=.48,wall="plaster",tiles="plaster",color="#ffbd83",cap="#ffc393",eaves=.03,parts=["window","studded","joist"]),
    gothic=dict(reveal=.48,chimney=0,storeys=[7,6],width=14,depth=24,bay=4,roof="gable",rise=7,wall="stone",frame="stone",sash="wood",tiles="rock",
                parts=["window","door","arch","buttress"],trim="#decbae",cap="#495668"),
    deco=dict(storeys=[4]+[3.6]*9,setbacks={"5":.85,"8":.66},roof="flat",rise=1.3,parts=["window","door","column","beam"],tiles="concrete"),
    japanese=dict(door="#c16039",wall="wood",tiles="rock",roof="hip",eaves=.89,cap="#485161",parts=["window","lattice","column","beam","shutter","brow"]),
    concrete=dict(lay=[],chimney=0,storeys=[3]*6,width=21,wall="concrete",frame="concrete",sash="wood",tiles="concrete",trim="#c6c5bc",roof="flat",rise=.36,density=.74,technology=.82,parts=["window","door","pipe"]),
    barn=dict(lay=[.56,0],storeys=[5],depth=16,bay=3,wall="wood",color="#a33d2c",roof="gable",rise=4,trim="#ffdead",tiles="rust",parts=["door","beam","column","brace"]),
    stilt=dict(lay=[.033,.52],chimney=0,storeys=[2.9],lift=2,wall="wood",tiles="grass",roof="thatch",eaves=.7,parts=["window","door","balcony","column"]))
DISTRICTS = dict(park=dict(lawn=True,plots=0),square=dict(plots=0),empty=dict(plots=0,paving="#a59a89"),
                 houses=dict(height=18),offices=dict(height=39),towers=dict(height=124))
TOWNS = dict(city=dict(size=720,height=190,grid=True),village=dict(style="timber",winding=6,spacing=15,trees="birch"),
             small_town=dict(motor=.8,style="japanese",spacing=11,lamps=True,rows=3),
             old_town=dict(style="timber",spacing=9,width=4,winding=4,rows=4,lamps=True))

# Locations are metres from the centre. A point or a whole waterfront can earn its own streets.
TOWNS.update(
    neon=dict(extent=130,towers=.24,skyline=1,style="concrete",streets={"arcade":[[0,-60],[0,60],[7,78],[30,88]]},width=8,kerb=2,spacing=13,lamps=True,
              rooms=[["tea","books","bar","bakery"],["flat","hotel","office"],"flat"],density=.94,technology=.94,trade=1,neon=1,wet=True,wealth=.22,above=1,climate=.8,years=38,paving="#303039"),
    block=dict(grid=True,size=88,style="brick",height=15,bank="meadow",trees=True),
    hill=dict(size=240,bank=dict(like="grass",pieces=[
        dict(plant=dict(like="grass",branching=19,color="#92933e"),density=14,size=[.57,1.05],lean=.83),
        dict(plant="boulder",density=.58,size=[.08,.43],patch=2),dict(plant="bush",density=.28,size=[.23,.75],patch=3)]),reasons={"spring":[0,0],"keep":[47,65]},relief=19,incline=[.05,.12],style=["timber","adobe"],trees=dict(like="avenue",spread=.32)),
    harbour=dict(size=320,reasons={"quay":{"at":[[-94,0],[-35,-18],[30,-21],[93,-13]],"weight":2},"market":[0,52],"mill":[73,91]},
        gates={"pass":[-146,155],"road":[161,72],"west":[-170,16]},style=["timber","japanese","timber"],incline=[0,.084],relief=5,
        water=-1.75,shore=["pier","pier",""],roofs=["hip","gable","gable","mansard"],lamps=True,trees=True,spacing=9,colors=["#edd7a7","#d5a46e","#ffedcd","#d78960"],caps=["#983e28","#a9573c","#5e5351","#624c42"]),
    capital=dict(motor=.9,size=276,reasons={"station":[0,0]},style="skyline",height=47,ruler=1,spacing=16,width=9,paving="#535355",trees=True,lamps=True),
    camp=dict(size=136,yard=0,years=15,reasons={"fire":[0,0]},style=dict(storeys=[.82],roof="gable",rise=2,parts=["door"],wall="cloth",tiles="cloth",chimney=0,lay=[],depth=5,width=4),
        width=2,kerb=0,spacing=7,relief=2,wealth=.24,caps=["#a16135","#d1aa74","#76704b"],trees=True),
    abbey=dict(size=201,reasons={"cloister":[0,0],"orchard":[-57,45]},style=["gothic","timber"],spacing=16,width=3,trees=True,
        ruler=.81,relief=4,pitch=48,homes=36,caps=["#686055","#7b4839"]),
    outpost=dict(motor=.9,size=224,reasons={"pit":[-64,-20],"shaft":[57,30]},ruler=.43,relief=10,soil="#a85237",width=7,
        style=["adobe",dict(like="adobe",roof="dome",rise=4,curve=10,cap="#499995",tiles="rust")],colors=["#efbd85","#e1d7ad"]),
    farm=dict(size=132,homes=1,reasons={"well":[0,0]},width=3,kerb=.5,style="barn",trees=True,yard=18),
    yard=dict(motor=1,size=100,homes=1,reasons={"shop":[0,0]},width=6,style="brick",height=12,yard=13,paving="#595655",parking=True))


# The largest shop takes the first good frontage by the strongest draw.
TOWNS["harbour"].update(hall=dict(like="timber",storeys=4,stack=[dict(like="gothic",width=4,depth=4,storeys=2,roof="spire")]),
    trades=["NETS","SAILS","FISH","SALT","FERRY","ROPE"])
TOWNS["abbey"].update(hall=dict(like="gothic",storeys=[11,7,5],roof="spire",rise=14),trades=["BREAD","HONEY","INK"])
TOWNS.update(
    mine=dict(size=216,reasons={"ore":[0,0],"shaft":[-63,16]},style=["barn","timber","adobe"],lamps=True,
        hall=dict(like="barn",storeys=[6,6,6,6],setbacks={"1":.7},stack=[dict(like="shed",cap="#764531")]),trades=["IRON","TOOLS","COAL","ASSAY"]),
    spa=dict(style=["japanese","timber"],reasons={"spring":[0,0]},trees=True,lamps=True,
        hall=dict(like="japanese",storeys=5,eaves=1.6,setbacks={"2":.83,"4":.62},rise=5),trades=["湯","旅館","茶","宿"]),
    caravan=dict(style="adobe",reasons={"well":[0,0]},spokes=6,lamps=True,
        hall=dict(like="adobe",roof="dome",curve=12,rise=7,storeys=4,cap="#408f90"),trades=["TEA","DATES","DYE","SILK"]),
    spire=dict(style=dict(like="stilt",curve=7,cap="#407777",roof="spire",rise=5),reasons={"wind":[0,0]},lamps=True,spokes=7,
        hall=dict(like="stilt",curve=9,storeys=7,roof="spire",rise=16,cap="#dd9949"),trades=["KITES","LOOM","REEDS"]),
    mill=dict(style=["barn","timber"],reasons={"grain":[0,0]},lamps=True,
        hall=dict(like="barn",curve=12,storeys=6,roof="spire",rise=7),trades=["RYE","GRAIN","FLOUR"]),
    observatory=dict(style=["concrete","adobe"],reasons={"lens":[0,0]},lamps=True,
        hall=dict(like="concrete",curve=16,storeys=8,roof="dome",rise=6,cap="#ebede3"),trades=["OPTICS","GLASS","MAPS"]))


# A part is a list of boards in bay coordinates. Centre across, out from the face, up,
# then width, projection and height. Across and up are fractions, out is in metres.
# Keep faces that show off each other's plane by a few millimetres. In one plane, chance says which of the two is seen.
PARTS = dict(
    window=dict(opening=True,cut=[.52,.25,.81],boards=[[0,-.03,.53,.52,.06,.56,"pane"],
                [0,.063,.236,.63,.27,.043],[0,.03,.837,.63,.17,.055],
                *[[s*.27,.019,.53,.034,.12,.59,"sash"] for s in (-1,1)]]),
    door=dict(entry=True,side=0,storey=0,at="middle",cut=[.42,.034,.715],boards=[
              [0,-.03,.364,.43,.06,.697,"panel"],[0,.04,.744,.59,.23,.064],[0,.14,.018,.56,.46,.036,"#958672"],
              [0,.064,.783,.63,.32,.019],*[[k*.232,.03,.36,.05,.16,.72] for k in (-1,1)],
              *[[-.147,.012,h,.12,.024,.024,"#302821"] for h in (.14,.574)],
              [.155,.015,.335,.035,.03,.084,"#423322"],[.155,.063,.351,.017,.11,.015,"#b08037"],
              [.126,.116,.35,.068,.028,.012,"#e5bc69"],[.155,.032,.32,.008,.012,.015,"#231c17"]]),
    cornice=dict(profile=[[.882,0],[.9,.07],[.93,.074],[.963,.16],[.97,.2],[1,.2],[1,0]]),
    vent=dict(boards=[[0,.035,.76,.27,.08,.13,"#292621"],*[[0,.085,.71+.03*i,.28,.08,.014] for i in range(5)]]),
    line=dict(boards=[[0,.49,.72,1.01,.017,.006,"#36251c"],[-.16,.49,.56,.32,.02,.32,"cloth",3],[.19,.49,.6,.22,.02,.24,"#ededcc",-4]]),
    column=dict(boards=[[-.478,.06,.5,.057,.24,1]]),beam=dict(boards=[[0,.06,.956,1.01,.2,.08]]),
    brace=dict(boards=[[.378,.06,.47,.041,.15,.89,None,9]]),joist=dict(boards=[[-.31,.14,.88,.069,.42,.06]]),
    brow=dict(boards=[[0,.32,.9,1.04,.82,.052,"cap"]]),pipe=dict(at=0,boards=[[-.4,.15,.5,.045,.12,1,"#494848"]]),
    shutter=dict(opening=True,boards=[[s*.377,.095,.53,.18,.09,.56,"panel"] for s in (-1,1)]),
    balcony=dict(boards=[[0,.54,.045,.98,1.21,.079],[0,1.09,.32,.98,.066,.033],
                         *[[x,.54,.32,.024,1.1,.033] for x in (-.47,.47)],
                         *[[i*.09,1.09,.19,.014,.036,.26] for i in range(-5,6)]]),
    buttress=dict(boards=[[-.472,.36,.42,.14,1.09,.84],[-.47,.2,.91,.117,.74,.18]]),
    sign=dict(storey=0,boards=[[0,.29,.832,.92,.13,.12,"light"]]),
    shop=dict(ink="sash",storey=0,entry=True,open=True,wide="glazing",bay=5.4,cut=[.92,.024,.72],reveal=.55,boards=[
        [-.31,-.015,.125,.298,.03,.21,"panel"],[-.31,-.015,.70,.298,.03,.05,"panel"],[-.31,.0,.45,.25,.03,.46,"shop"],
        *[[-.31+x,-.015,.372,.026,.03,.70,"panel"] for x in (-.137,.137)],
        [-.18,.064,.29,.013,.073,.15,"#c49554"],[-.31,.04,.58,.29,.05,.018],
        [-.31,.29,.013,.34,.64,.026,"#b4a798"],[.15,-.03,.41,.62,.06,.62,"shop"],
        [.15,.22,.085,.618,.49,.123,"panel"],[.15,.43,.154,.618,.18,.019],[.15,.23,.583,.618,.085,.016],
        *[[x,.25,.37,.027,.16,.70] for x in (-.456,-.16,.456)],
        [0,.059,.84,.99,.21,.211,"panel"],[0,.13,.734,1,.29,.022],[0,.14,.939,1,.34,.022]]),
    glazing=dict(ink="sash",storey=0,entry=True,open=True,cut=[.96,.024,.72],reveal=.55,boards=[
        [0,-.03,.41,.94,.06,.62,"shop"],[0,.22,.085,.96,.49,.123,"panel"],[0,.43,.154,.96,.18,.019],
        [0,.23,.583,.96,.085,.016],*[[x,.25,.37,.02,.16,.70] for x in (-.47,0,.47)],
        [0,.059,.84,.99,.21,.211,"panel"],[0,.13,.734,1,.29,.022],[0,.14,.939,1,.34,.022]]),
    roller=dict(ink="sash",storey=0,entry=True,cut=[.96,.024,.72],reveal=.2,boards=[[0,-.03,.372,.96,.03,.70,"#7d817e"],
        *[[0,-.006,.05+i*.037,.95,.018,.012,"#5d615f"] for i in range(18)],
        [0,.059,.84,.99,.21,.211,"panel"],[0,.13,.734,1,.29,.022],[0,.14,.939,1,.34,.022]]),
    bench=dict(ink="sash",storey=0,at=0,side=0,boards=[[0,.37,.144,.64,.43,.022],[0,.17,.215,.64,.062,.126],
                *[[x,.37,.071,.04,.37,.142] for x in (-.26,.26)]]),
    closed=dict(storey=1,chance=.12,opening=True,boards=[[0,.006,.53,.52,.024,.56,"#997362"]]),
    shade=dict(storey=0,chance=.68,sag=.16,profile=[[.735,.19],[.603,1.74],[.552,1.74]]),
    cable=dict(storey=0,boards=[[0,.26,.97,1,.021,.006,"#211915"]]),
    repair=dict(storey=1,chance=.16,boards=[[-.385,.015,.49,.143,.032,.24,"#aa9784"]]),
    curtain=dict(opening=True,boards=[[-.177,-.019,.50,.12,.018,.48,"cloth",3],[.195,-.019,.51,.08,.018,.5,"#ddd5be",-2]]),
    blind=dict(opening=True,boards=[[0,-.027,.68,.8,.018,.24,"#c6b697"]]),
    transom=dict(ink="sash",cut=[.84,.32,.79],boards=[[0,-.04,.555,.84,.08,.47,"pane"],*[[i*.14,.01,.555,.012,.09,.47] for i in range(-2,3)]]),
    slot=dict(cut=[.26,.16,.87],boards=[[0,-.02,.515,.26,.04,.71,"pane"]]),
    ribbon=dict(ink="sash",cut=[.92,.21,.87],boards=[[0,-.02,.54,.92,.04,.66,"pane"],[0,.08,.192,1,.22,.04]]),
    crate=dict(ground=True,storey=0,at=0,boards=[[0,.29,.091,.27,.42,.18,"#915632"],*[[0,.51,.03+.054*i,.3,.047,.042,"#bb8443"] for i in range(3)]]),
    planter=dict(ground=True,plant=[.25,.27,.135],boards=[[.25,.27,.071,.22,.38,.14,"#934126"],[.25,.27,.137,.25,.43,.027,"#b15f44"]]),
    grate=dict(ground=True,storey=0,side=0,steam=[.39,1.08,.015],at=0,boards=[[.39,1.08,.004,.2,.54,.009,"#34343a"],*[[.39,.88+.081*i,.01,.19,.033,.006,"#756b66"] for i in range(6)]]),
    notice=dict(boards=[[-.385,.024,.54,.152,.033,.18,"#d5c8a2",3],[-.385,.045,.57,.13,.018,.073,"#983d2e",3]]),
    bin=dict(ground=True,at=0,boards=[[-.31,.29,.128,.22,.46,.25,"#264b40"],[-.31,.29,.258,.25,.5,.036,"#34343a"]]),
    cooler=dict(at=0,under=.2,chance=.66,boards=[[.34,.07,.24,.018,.07,.48,"#836653"],[.28,.01,.07,.107,.019,.14,"#766652"],
        [.06,.22,.092,.41,.48,.16,"#b7afa0"],
        *[[.024,.47,.045+i*.021,.27,.034,.01,"#393938"] for i in range(6)]]),
    arch=dict(boards=[[s*(.27-.24*t*t),.09,.798+.168*t,.064,.2,.069,None,s*t*60]
                      for s in (-1,1) for t in (i/6 for i in range(7))]))

# Keep the jambs, head and step when changing the leaf.
jamb = PARTS["door"]["boards"][1:6]
PARTS["lattice"] = dict(PARTS["door"],boards=[*jamb,[0,-.045,.37,.43,.09,.69,"pane"],
    *[[i*.049,.023,.36,.009,.04,.66] for i in range(-4,5)],
    *[[0,.025,.065+i*.098,.4,.05,.012] for i in range(7)],
    [0,.035,.36,.024,.06,.66],[.03,.066,.35,.012,.06,.096,"#a67b3e"]])
PARTS["studded"] = dict(PARTS["door"],boards=[*jamb,
    *[[i*.055,-.058,.371,.062,.117,.69] for i in range(-3,4)],
    *[[0,.027,h,.39,.052,.023,"#40352f"] for h in (.13,.37,.6)],
    *[[i*.079,.06,h,.01,.024,.009,"#b79863"] for h in (.13,.37,.6) for i in range(-2,3)],
    [.13,.071,.335,.019,.075,.073,"#39281d"]])


SIGNS = dict(enamel=dict(text="OPEN",back="#185351",color="#ffedc5",glow=.34),
    blade=dict(text="茶",width=1,height=1.2,turn=90,out=.83,back="#9b3125",glow=1.3),
    lantern=dict(width=.43,height=.74,out=.46,depth=.39,back="#ffb263",glow=3),
    bulbs=dict(text="FILM",bulbs=.18,back="#78292d",glow=2.7),
    neon=dict(tubes=[[[-.72,0],[-.31,.24],[0,-.18],[.42,.22],[.72,0]]],color="#ff442b",glow=6))
# The board over a shop says its trade once, across all the bays it rents.
SIGNS["trade"] = dict(out=.23,up=.835,back=["#233231","#75261e","#29475b","#68452a","#123f31","#252331"],glow=1.1)
# Large ones that say who is in the house, for the whole wall and seen from far away. `fill` is the share of the wall they take.
SIGNS.update(
    wall=dict(fill=[.56,.3],up=.74,back="#12161c",glow=4),
    tall=dict(fill=[.2,.52],up=.6,back="#12161c",glow=4),
    emblem=dict(fill=[.6,.3],up=.72,drawn=True,glow=6),
    rooftop=dict(roof=True,fill=[.72,.09],up=.03,glow=5))
# Which of them a house has when nobody says: how often at most, by powers of what the place is like. `height` is 1 from 45 metres up.
SHOWN = [dict(like="wall",side="left",often=.4,chance={"neon":1,"trade":2,"height":1}),dict(like="wall",side="right",often=.4,chance={"neon":1,"trade":2,"height":1}),
         dict(like="tall",side="street",often=.6,chance={"neon":2,"trade":2,"height":2}),dict(like="emblem",side="back",often=.4,chance={"neon":1,"trade":1,"height":1}),
         dict(like="rooftop",side="street",often=.4,chance={"neon":2,"trade":2,"height":1,"density":2})]
# Lines of light on a house. `up` are heights in shares, 1 the roof, and `across` places along each wall, 0 its corner. `every` is
# a line round the house every so many storeys and `storey` one at the foot of that storey.
LIGHTS = dict(edges=dict(across=[0]),crown=dict(up=[1]),bands=dict(every=6),ribs=dict(across=[.33,.67]),canopy=dict(storey=1,out=.4))
WORN = [dict(like="edges",often=.5,chance={"neon":2,"technology":2,"height":1}),dict(like="crown",often=.7,chance={"technology":2,"height":1}),
        dict(like="bands",often=.3,chance={"neon":2,"technology":2,"height":2}),dict(like="ribs",often=.25,chance={"neon":3,"technology":3,"height":3})]
# What stands on a flat roof, each on a place of its own. `many` is how many there are at most and `area` the ground it needs.
# Its forms are boxes of [x, y, foot, width, depth, height] and tubes of [x, y, z, radius] points, in metres. `glow` lights them.
ROOFTOP = dict(
    units=dict(many=5,area=[2.6,2],chance={"technology":1},forms=[dict(boxes=[[0,0,.25,2.1,1.4,1.15]],color="#a9adab"),dict(boxes=[[-.5,0,1.4,.8,.8,.07],[.5,0,1.4,.8,.8,.07],[0,0,0,1.8,.2,.25]],color="#2c3032")]),
    ducts=dict(many=2,area=[4,1.4],chance={"technology":2},forms=[dict(boxes=[[0,0,.3,3.8,.6,.55],[1.6,0,0,.5,.6,.3],[-1.6,0,0,.5,.6,1.5]],color="#b7bab8")]),
    tank=dict(many=1,area=[2.6,2.6],chance={"density":1,"age":1},forms=[dict(tubes=[[[0,0,1.5,1.1],[0,0,3.5,1.1],[0,0,4.2,.08]]],color="#6e4a33"),dict(tubes=[[[x*.75,y*.75,0,.07],[x*.75,y*.75,1.6,.07]] for x in (-1,1) for y in (-1,1)],color="#33322f")]),
    dish=dict(many=3,area=[1.8,1.8],chance={"technology":2},forms=[dict(tubes=[[[0,0,0,.06],[0,0,1.1,.06]],[[0,-.2,1.35,.05],[0,-.05,1.2,.55],[0,.06,1.09,.06]]],color="#d6d8d4")]),
    panels=dict(many=3,area=[3.4,2.2],chance={"technology":1,"wealth":1},forms=[dict(boxes=[[0,0,.35,3.2,1.7,.06]],color="#101d3a"),dict(boxes=[[-1.3,0,0,.07,1.5,.35],[1.3,0,0,.07,1.5,.35]],color="#8d9194")]),
    skylight=dict(many=2,area=[2.4,3],often=.6,chance={"wealth":1},forms=[dict(boxes=[[0,0,0,2,2.6,.35]],color="#5b5f60"),dict(boxes=[[0,0,.35,1.7,2.3,.12]],color="#ffd9a0",glow=1.6)]),
    garden=dict(many=2,area=[3.4,2.2],often=.5,chance={"wealth":1,"climate":1},forms=[dict(boxes=[[0,0,0,3,1.7,.5]],color="#6b5440"),dict(boxes=[[-.7,.1,.5,1.3,1.3,.7],[.7,-.1,.5,1.2,1.2,.45]],color="#3f5a2c",kind="grass")]),
    mast=dict(many=1,area=[1,1],often=.8,chance={"height":3,"technology":1},grows=.13,forms=[dict(tubes=[[[0,0,0,.16],[0,0,1,.04]]],color="#8b3a30"),dict(tubes=[[[0,0,1,.16],[0,0,1.02,.16]]],color="#ff2a18",glow=9)]))
INKS = ["#ff2f7d","#35e0ff","#ffa42b","#a45cff","#ff3a22","#2ff0a8","#3a6bff"]
PALE = ["#dfeaff","#ffe0b0","#fff2dc"]
STACK = dict(bridge=dict(width=4,depth=12,storeys=[2.8],roof="flat",rise=.19,chimney=0,lay=[],parts=["window"]),
             stair=dict(width=1.4,depth=.33,storeys=[.16],repeat=18,step=[0,.32,.17],parts=[],rise=.01,
                        wall="stone",roof="flat",eaves=0,lay=[],tiles="stone",cap="#908577",color="#908577"),
             shed=dict(like="barn",width=4,depth=5,storeys=[2.8],rise=1.3))


# For a skyline choose the section by height and slenderness. Draw all the lots from
# one stream so a change of address leaves the next corner and its traffic alone.
SLABS = [dict(fins=.73),dict(shift=.09),dict(sides=20),dict(rake=.81)]
CROWNS = [dict(spire=.11),dict(spire=.21)]
TALL = SLABS+[dict(braces=3),dict(sides=8,taper=.21)]
STYLES["pier"] = dict(width=2.8,depth=10,storeys=[.12],parts=[],roof="flat",rise=.065,eaves=.04,lay=[],
    wall="wood",tiles="wood",cap="#75523a",stack=[dict(offset=[2.65,1,-.91],chance=.76,
    footprint=[[-.79,-2.5],[.79,-2.5],[.98,.9],[0,3],[-.98,.9]],parts=[],storeys=[.68],roof="flat",
    wall="wood",color="#b34623",eaves=.05,rise=.06,lay=[],tiles="wood",cap="#644734")])
# What is found where a house came down and nobody built one again.
GAPS = dict(
    deck=dict(STYLES["concrete"],storeys=[2.7]*3,bay=3.2,color="#a5a39b",cap="#77787a",parts=["level",*(dict(like="parked",rhythm=n,color=c) for n,c in ((3,"#8c2f2b"),(2,"#d5d6d2"),(1,"#3f5566")))],rise=.9,eaves=.02,depth=16,rooms=[]),
    shrine=dict(rooms=[],storeys=[.15],parts=[],wall="stone",tiles="stone",color="#a09a8c",cap="#9a9486",roof="flat",rise=.03,eaves=0,lay=[],depth=9,stack=[
        dict(like="japanese",offset=[0,2,.18],width=3.6,depth=3,storeys=[2.3],lift=.6,color="#a8402c",trim="#8c2f22",eaves=1.1,rise=1.7,parts=["lattice","column","beam"],bay=1.8,chimney=0),
        dict(offset=[0,-3.6,.18],width=2.7,depth=.34,storeys=[.24],lift=2.5,parts=[],color="#b23a26",trim="#b23a26",cap="#2f2b2a",roof="flat",rise=.12,eaves=.34,lay=[],wall="paint",frame="paint",tiles="paint"),
        *[dict(offset=[x,-1.4,.18],width=.5,depth=.5,storeys=[.9],parts=[],color="#8d887c",cap="#7d796e",wall="stone",tiles="stone",roof="hip",rise=.5,eaves=.16,lay=[],chimney=0) for x in (-1.7,1.7)]]),
    steps=dict(rooms=[],storeys=[.15],parts=[],wall="stone",tiles="stone",color="#97907f",cap="#8f8877",roof="flat",rise=.03,eaves=0,lay=[],depth=11,stack=[
        dict(like="stair",width=2.2,offset=[0,-4.9,.05],repeat=17,step=[0,.32,.17]),
        dict(offset=[0,2.9,.15],width=9,depth=5,storeys=[2.72],parts=[],wall="stone",color="#8b8474",cap="#97907f",tiles="stone",roof="flat",rise=.05,eaves=0,lay=[]),
        dict(like="timber",offset=[0,3.7,2.92],width=6,depth=3.2,storeys=[2.9],parts=["window","column","beam"])]))
STYLES.update(GAPS)
PARTS["level"] = dict(cut=[.95,.29,.95],reveal=.28,boards=[[0,-2.6,.09,1.02,5,.05,"#6d6b66"],[0,-2.6,.96,1.02,5,.05,"#7b7973"],
    [0,-5.1,.52,1.02,.05,.9,"#4b4a47"],[0,-1.6,.915,.5,.1,.03,"light"]],turned=[])
PARTS["parked"] = dict(chance=.7,boards=[[0,-2.6,.27,.56,4.1,.23,"#7d868c"],[0,-2.8,.46,.5,2.2,.2,"#1d2226"],[0,-2.8,.565,.46,1.9,.02,"#7d868c"]])
STYLES = {k:{**HOME,**s} for k,s in STYLES.items()}
HIGH = dict(width=30,depth=26,height=120,shops=True)
FRONT = dict(bay=2.2,floor=3.85,opening=[.62,.708],sills=True,mirror=False,small=False)
CURTAIN = dict(FRONT,bay=2.15,floor=4,opening=[.912,.778],sills=False,mirror=True)
STYLES.update(brick=dict(HIGH,terrace=9,wings=.4,front=dict(FRONT,bay=2.75,floor=3.7,opening=[.492,.6],small=True),
                         fill=dict(wall="brick",color="#dc9174")),
              stone=dict(HIGH,piers=8,crowns=CROWNS,front=FRONT,fill=dict(wall="stone",color="#f8dfbe")),
              glass=dict(HIGH,crowns=TALL,front=CURTAIN,
                         fill=dict(wall=None,color="#377487")),
              skyline=dict(HIGH,
                  tiers=[dict(below=21,styles=["brick","stone",dict(like="glass",terrace=6)]),dict(below=43,slim=1.12,styles=["stone","brick"]),
                         dict(below=72,slim=1.9,styles=[dict(like="glass",crowns=SLABS)]),
                         dict(styles=[dict(like="glass",crowns=[CROWNS[0],*CROWNS,*SLABS[:3],dict(sides=16,twist=1.5),*TALL[3:]])])]))
TOWNS["city"]["style"] = "skyline"
# The years as they show in a street: what walls were made of, what one could span with a window, what a balcony was fenced with.
# Each is laid over the style, so a house keeps whatever its era has no word on.
for key,eras in dict(
    concrete=[
        dict(wall="brick",colors=["#93513d","#a8674c","#7b4a40","#b58a63"],caps=["#5d5a57","#6b4a3f"],opening=[.42,.2,.85],bay=2.3,reveal=.3,trim="#cdc2ac",parts=["window","door","pipe","beam"],balcony="",eaves=.2),
        dict(wall="plaster",colors=["#d8b888","#c58d6c","#93a596","#d9d2bf","#b36b57","#c9c08f"],caps=["#8a4f3d","#77706a","#9b8f80"],opening=[.5,.19,.82],trim="#ddd6c6",parts=["window","door","pipe","cornice"],balcony="balcony"),
        dict(wall="concrete",colors=["#a7a59d","#8b8c88","#b3a793"],caps=["#5f7f6b","#7c7d7a","#888074"],opening=[.72,.29,.83],bay=3.3,trim="#8a8a86",balcony="parapet",eaves=.06),
        dict(wall="clay",courses=[.16,.08],colors=["#dcdad2","#a9bcb8","#c9b79c","#8b5f52","#6f8791"],caps=["#5f7f6b","#8b8b86"],opening=[.62,.3,.82],trim="#e2e0d8",sash="paint",balcony="slats",eaves=.03,rise=.8),
        dict(wall="concrete",courses=[1.2,1.1],colors=["#3c4246","#d6d5cf","#5d4d43","#8f9698"],caps=["#4a4c4e","#8f908c"],opening=[.86,.07,.88],bay=3,trim="#26292b",sash="paint",reveal=.16,balcony="clear",eaves=.02,rise=.9)],
    timber=[dict(),
        dict(colors=["#f0e2c4","#e2c79a","#d9a679","#c9cdb8","#efe9dc"],caps=["#636975","#8c4a36","#6e5a48"],parts=["window","door","column","beam","shutter"]),
        dict(wall="wood",colors=["#6d4a34","#8a8378","#9c4433","#e3ded0","#5d6f66"],caps=["#4f5359","#6e5a48"],parts=["window","door","column"],balcony=""),
        dict(wall="brick",colors=["#a65a42","#b97a5a","#8d5546"],caps=["#636975","#8c4a36"],trim="#e3dac6",parts=["window","door","shutter","beam"],roof="hip",opening=[.46,.22,.84],balcony="")],
    japanese=[dict(colors=["#5b4334","#6e5646","#4a3a30"],trim="#3a2c24"),
        dict(wall="plaster",colors=["#efe8d8","#d9c08d","#a9563f","#c9b79a"],trim="#4c382c"),
        dict(wall="plaster",colors=["#e6dfcf","#b9b09c","#8e9a92"],caps=["#485161","#7a4034","#3f5a56"],parts=["window","door","shutter","beam"],roof="gable",eaves=.6,balcony="slats"),
        dict(wall="clay",courses=[.16,.08],colors=["#d8d4c8","#8fa0a0","#b98f74"],trim="#6a655e",parts=["window","door","brow"],opening=[.62,.28,.82],balcony="parapet")],
    adobe=[dict(),dict(colors=["#f3ead8","#e9b98a","#d98f63","#f0d9b0"],parts=["window","studded","joist"]),
        dict(colors=["#f2efe6","#7fa6b8","#e6a58c","#d9c27a"],parts=["window","door","shutter"],opening=[.44,.25,.8]),
        dict(wall="concrete",colors=["#cbb99a","#b9ab96"],parts=["window","door","pipe"],opening=[.6,.28,.82])],
    barn=[dict(colors=["#a33d2c","#7c4a32","#8d8a80","#5b4a3c"]),dict(colors=["#d8d2c2","#9a4a34","#6f7a72"])],
    brick=[dict(colors=["#c07a5e","#a85c46","#8a4b3c"]),dict(colors=["#dc9174","#cda07c","#b56a50"]),dict(colors=["#d9c4a4","#9a6a5a","#7d5247"],trim="#d8d0c0")],
    stone=[dict(colors=["#d9c6a4","#b9a88e","#c8b8a0"]),dict(colors=["#f8dfbe","#e6d6c0","#cfc6b8"]),dict(colors=["#a9a6a0","#d8d4cc","#8c847a"])],
    glass=[dict(colors=["#4a4a40","#5c4a3a","#39423f"]),dict(colors=["#377487","#2f5f78","#3f7a78"]),dict(colors=["#5a7f92","#6f8f98","#2c4a5e"])]).items(): STYLES[key]["eras"] = eras


ROOMS = dict(
    flat=dict(hours=[17,24],light="#ffab5c",bays={"0":"stair"},parts=[dict(like="cooler",chance={"heat":1,"technology":1,"age":.5})],
        stock=[["curtain",dict(like="blind",chance=.67)],["shutter","curtain"],[dict(like="glazed",chance={"gallery":1})],
               ["balcony",dict(like="garden",chance=.32)],["balcony",dict(like="line",chance=.53)],["curtain"]]),
    # A shop is its trade. Goods are [what, how it is laid out, how many to a bay], and what comes first lies in the window.
    shop=dict(hours=[8,22],bay=4.75,light="#ffd594",parts=["shop","shade","cable"],stock=[["planter"],["notice","crate"],["bench"],[]],
              goods=[],wide=2,people=2,linger=0,bright=1,walls="#cdbfa6",sign=["trade"],
              # What stands there when nobody says what is sold: things any shop could have.
              inside=[[["carton","window"],["carton","shelf"],["pile","shelf"],["till","counter",1]],
                      [["pile","window"],["pile","shelf"],["parcel","table"],["till","counter",1]],
                      [["parcel","window",5],["carton","shelf"],["pile","table"],["lamp","counter",1]]]),
    workshop=dict(hours=[6,18],bay=3.6,light="#e5f3ff",parts=["door","transom","vent","crate","cable"]),
    stair=dict(hours=[0,24],bay=1.9,light="#ffddad",parts=["slot","pipe"]),
    hotel=dict(hours=[18,2],bay=3.4,light="#ff9452",blade=[dict(text="宿",turn=90,out=.94,width=1.28,height=1.49,back="#472524",glow=4)],parts=["door","curtain",dict(like="balcony",rhythm=2)]),
    office=dict(hours=[7,19],bay=3.8,light="#d3e6fb",parts=["door","ribbon",dict(like="blind",chance=.43)]),
    plant=dict(hours=[0,24],bay=4,light="#c8f0fb",parts=["vent","slot","pipe"]))
# Somebody's front room on the street, among the shops.
ROOMS["home"] = dict(ROOMS["shop"],hours=[17,24],light="#ffbb75",parts=["entrance","cable"],stock=[["planter"],["bench"],[],[]],people=1,bright=.7,sign=[],
    walls="#b9a083",name="",inside=[[["chair","floor",2],["picture","wall",2],["book","shelf",9]],[["chair","floor",1],["lamp","table",1],["picture","wall",3]]])
PARTS["entrance"] = dict({k:v for k,v in PARTS["door"].items() if k not in ("side","at")},wide="parlour")
PARTS["parlour"] = dict(storey=0,entry=True,cut=[.6,.24,.8],reveal=.24,boards=[[0,-.03,.52,.6,.06,.56,"shop"],[0,.063,.226,.71,.27,.043],[0,.03,.827,.71,.17,.055],
    *[[x,.019,.52,w,.12,.58,"sash"] for x,w in ((-.31,.034),(.31,.034),(0,.02))],[-.24,-.1,.52,.11,.018,.56,"cloth"],[.25,-.1,.52,.09,.018,.56,"cloth"]])
# Who lives behind the windows of one flat. A house whose builder decided about balconies deals these out flat by flat:
# `often` weighs one against the others and `chance` moves that with money, heat, freedom, age and the rest.
ROOMS["flat"]["lives"] = [
    dict(often=3,parts=["curtain"]),dict(often=2,parts=["blind"]),dict(often=1.2,parts=["shutter"],chance={"age":1}),dict(often=1.3,parts=[]),
    dict(often=2.4,parts=["curtain",dict(like="garden",on=True)],chance={"wealth":.4}),
    dict(often=5,parts=["curtain","line"],chance={"need":1,"climate":1,"freedom":.5}),
    dict(often=1.2,parts=["blind","bicycle"],chance={"need":.5}),dict(often=1.6,parts=["screen"],chance={"climate":1,"freedom":.5}),
    dict(often=1.8,parts=[dict(like="glazed",on=True)],chance={"density":1,"freedom":1})]
PARTS.update(
    parapet=dict(boards=[[0,.54,.045,.98,1.21,.079],[0,1.1,.2,.98,.09,.29,"wall"],[0,1.1,.352,1,.15,.018],*[[x,.55,.2,.03,1.04,.29,"wall"] for x in (-.475,.475)]]),
    clear=dict(boards=[[0,.54,.045,.98,1.21,.065],[0,1.1,.21,.95,.022,.25,"#6d8583"],[0,1.1,.342,.98,.05,.016],*[[x,.55,.21,.012,1.06,.25,"#6d8583"] for x in (-.482,.482)]]),
    slats=dict(boards=[[0,.54,.045,.98,1.21,.079],*[[0,1.09,.12+i*.055,.98,.03,.036] for i in range(5)],*[[x,.54,.23,.024,1.1,.25] for x in (-.478,.478)]]),
    bicycle=dict(on=True,boards=[[-.02,.86,.2,.36,.03,.012,"#a33b2f"],[.03,.86,.25,.2,.03,.012,"#a33b2f"],[.16,.86,.285,.08,.05,.012,"#201d1b"],
        *[[x+dx,.86,.14+dz,.19,.03,.016,"#201d1b",a] for x in (-.2,.2) for dx,dz,a in ((0,.095,0),(0,-.075,0),(-.085,.01,90),(.085,.01,90))]]),
    screen=dict(on=True,boards=[[0,1.13,.62,.94,.02,.5,"cloth"],[0,1.13,.88,.98,.05,.02]]),
    glazed=dict(boards=[[0,.5,.047,.97,1,.09],[0,1,.48,.94,.046,.79,"pane"],
        *[[x,1.04,.475,.024,.08,.82] for x in (-.47,0,.47)],[0,.52,.88,.97,1.06,.03],*[[x,.5,.48,.012,.98,.79,"#4f6a75"] for x in (-.476,.476)]]),
    garden=dict(plant=[.09,.74,.27],boards=[[.09,.74,.225,.37,.28,.108,"#954833"]]))
# What a ware is cut from: a section turned on a lathe [height, radius], a sheet cut to an outline and `deep`, boxes
# [colour, x, y, width, depth, bottom, top] and tubes, in metres, standing on zero with its face toward -Y. No colour means
# one of `colors`. Repeat it with `at`, or give a list of such forms.
SPOTS = [[x*.09,y*.09,0] for x in (-2,-1,0,1,2) for y in (-1,0,1)]
FACE = [[-.02,.0],[-.075,.05],[-.1,.14],[-.105,.24],[-.07,.31],[0,.33],[.07,.31],[.105,.24],[.1,.14],[.075,.05],[.02,0]]
WARES = dict(
    bottle=dict(turned=[[0,.036],[.19,.038],[.25,.014],[.31,.015]],colors=["#1f3d26","#4b2415","#7a5a1c","#233a45","#5a1420"]),
    jar=dict(turned=[[0,.055],[.13,.057],[.145,.043],[.175,.05,"#c9a24e"]],colors=["#c4552a","#d6a53a","#6d7f3a","#8c2f2b","#e0cfa2"]),
    cup=dict(turned=[[0,.026],[.02,.03],[.075,.044],[.07,.03,"#4a2a18"]],tubes=[[[.036,0,.062],[.068,0,.056],[.066,0,.026],[.03,0,.02]]],thick=.006,colors=["#508987","#f2e3c5","#37494e","#b5563c"]),
    goblet=dict(turned=[[0,.034],[.008,.005],[.09,.006],[.12,.034],[.18,.029]],colors=["#c8dcdc","#a9c6cf"]),
    vase=dict(turned=[[0,.05],[.09,.1],[.19,.075],[.27,.035],[.31,.05]],colors=["#3f8f9c","#c46a3a","#d9d3c2","#6a4a86","#2f6b4c"]),
    can=dict(turned=[[0,.033],[.115,.033],[.12,.028,"#c9c9c5"]],colors=["#c2302c","#2a6fb0","#e3b52c","#2e8b57"]),
    loaf=dict(turned=[[0,.1],[.045,.13],[.09,.11],[.125,.04]],colors=["#b0622a","#c98038","#8f4a20"]),
    cake=dict(turned=[[0,.13,"#d9cfc0"],[.02,.1],[.1,.1],[.115,.06,"#fbeee0"]],colors=["#f2d8c8","#7a4630","#e9b7bd"]),
    pizza=dict(turned=[[0,.16],[.015,.17],[.02,.14,"#d6492a"]],colors=["#d59a50"]),
    book=dict(boxes=[[None,0,0,.034,.17,0,.24]],colors=["#6d3631","#c48b41","#225558","#bc6754","#28405b","#d8cdb4"]),
    parcel=dict(boxes=[[None,0,0,.3,.24,0,.2],["#8a6b42",0,-.001,.05,.244,0,.202]],colors=["#b28a5b","#a37a4a","#c9a678"]),
    carton=dict(boxes=[[None,0,0,.36,.28,0,.2],["#efe9dc",0,0,.375,.295,.17,.215],["#f6f2e8",0,-.143,.14,.004,.05,.13]],colors=["#b9ab93","#7f8d92","#a68c6e","#8d8478"]),
    pile=[dict(boxes=[[None,.006*(-1)**i,0,.32-.01*i,.24,.045*i,.045*i+.04]],colors=[c,d]) for i,(c,d) in enumerate((("#8c8f8a","#c9bda8"),("#cfc4b0","#6f7f86"),("#a59680","#ddd6c8"),("#7c868a","#b7aa94")))],
    till=dict(boxes=[["#3a3c3e",0,0,.42,.4,0,.1],["#8f9294",0,-.202,.36,.006,.02,.08],[None,0,-.06,.34,.24,.1,.16],["#1e2022",0,.1,.3,.04,.16,.42],["#a9d4c9",0,.078,.26,.004,.2,.4]],colors=["#4a4d50","#c8c3b6"]),
    fruit=[dict(boxes=[["#8a5a2e",0,0,.52,.36,0,.09]]),
           dict(turned=[[.08,.02],[.1,.04],[.135,.04],[.155,.015]],at=SPOTS,colors=["#d8481f","#e8a01c","#7fa52a","#a81f2a"])],
    flower=[dict(turned=[[0,.09],[.26,.12]],colors=["#6d7d80","#4c5b57"]),
            dict(turned=[[.26,.01,"#3f6b2f"],[.44,.02,"#3f6b2f"],[.47,.055],[.53,.05],[.55,.01]],at=[[x*.9,y*.9,(x*x-y*y)*4] for x,y,_ in SPOTS],
                 colors=["#e0486a","#f3c02e","#f5efe6","#b45ad0","#ee7a34"])],
    shoe=dict(cut=[[-.13,0],[.14,0],[.15,.03],[.06,.06],[.0,.1],[-.05,.14],[-.13,.13]],deep=.085,colors=["#1f1a19","#6b3a20","#ebe7df","#a3202a"]),
    hat=dict(turned=[[0,.16],[.012,.165],[.02,.095],[.1,.085],[.125,.04]],colors=["#2c2a2b","#8a6a45","#5b2b2b","#38485a"]),
    dress=dict(cut=[[-.27,0],[.27,0],[.13,.55],[.15,.78],[.24,.82],[.2,1.02],[.07,1.05],[-.07,1.05],[-.2,1.02],[-.24,.82],[-.15,.78],[-.13,.55]],
               deep=.1,colors=["#b1303c","#234e6e","#e4d8c4","#2f5d4b","#d2933a","#34283a"]),
    suit=dict(cut=[[-.2,0],[.2,0],[.2,.42],[.27,.12],[.34,.14],[.27,.68],[.08,.76],[-.08,.76],[-.27,.68],[-.34,.14],[-.27,.12],[-.2,.42]],
              deep=.12,colors=["#2a2d38","#4a4038","#5c6068","#1f2a25"]),
    cloth=dict(boxes=[[None,0,0,.56,.2,0,.075]],colors=["#a5243c","#1f6a78","#d8a13a","#5a3a7a","#e8dcc8","#2f6f4a"]),
    radio=dict(boxes=[[None,0,0,.36,.15,0,.22],["#cbb48a",-.06,-.076,.2,.006,.03,.19],["#e8a94c",.11,-.076,.09,.006,.13,.18],["#20201e",.11,-.08,.05,.02,.04,.09]],
               colors=["#5e2f1c","#28292b","#c9c0aa","#7a2a22"]),
    camera=dict(boxes=[[None,0,0,.14,.06,0,.09],["#15161a",0,-.05,.06,.06,.015,.07],["#8fb7c9",0,-.081,.035,.004,.028,.058]],colors=["#26272a","#b7b4ac","#53371f"]),
    picture=dict(boxes=[["#2b2622",0,0,.52,.03,0,.42],[None,0,-.017,.44,.006,.04,.38],["#e9dfc8",.05,-.021,.16,.004,.12,.3]],colors=["#3b6a80","#b9793c","#7f8f5a","#8c3f3a"]),
    glasses=dict(tubes=[[[e*.036+.027*x,0,.03+.02*z] for x,z in ((1,0),(.5,.87),(-.5,.87),(-1,0),(-.5,-.87),(.5,-.87),(1,0))] for e in (-1,1)],
                 thick=.004,colors=["#1d1c1b","#8a4a22","#b9a36a"]),
    clock=dict(cut=[[0,0],[.1,.04],[.14,.14],[.1,.24],[0,.28],[-.1,.24],[-.14,.14],[-.1,.04]],deep=.05,
               boxes=[["#201d1b",0,-.05,.012,.006,.14,.23],["#201d1b",.035,-.05,.07,.006,.134,.146]],colors=["#efe6d2","#c7a14c","#dfe6e4"]),
    mask=dict(cut=FACE,deep=.07,boxes=[*[["#141012",e*.045,-.062,.045,.01,.19,.212] for e in (-1,1)],["#141012",0,-.062,.06,.01,.085,.1]],
              colors=["#f1e7d3","#b3262a","#d9a63a","#2e6a6d","#e8e4e0","#3a2a4a"]),
    guitar=dict(cut=[[-.15,.06],[0,0],[.15,.06],[.17,.18],[.1,.29],[.13,.42],[0,.48],[-.13,.42],[-.1,.29],[-.17,.18]],deep=.08,
                boxes=[["#2f1c12",0,-.03,.05,.03,.4,.98],["#201612",0,-.03,.075,.03,.98,1.09],["#1a100b",0,-.062,.09,.006,.2,.29]],colors=["#b5662a","#d79a4c","#7c2119","#20201f"]),
    chair=dict(boxes=[[None,0,0,.42,.42,.42,.46],[None,0,.2,.42,.035,.46,.88],*[[None,x,y,.04,.04,0,.42] for x in (-.18,.18) for y in (-.18,.18)]],colors=["#7a4c2a","#31586a","#c5b79c","#8e3127"]),
    lamp=dict(turned=[[0,.09],[.015,.09],[.025,.012],[.3,.012],[.3,.14,"#ffe2ae"],[.47,.09,"#ffe2ae"]],colors=["#b08a45","#2d3433"]),
    ball=dict(turned=[[0,.02],[.03,.07],[.09,.095],[.15,.07],[.18,.02]],colors=["#d8342c","#2a72b8","#f0bf2c","#36935a"]),
    robot=dict(boxes=[[None,0,0,.16,.11,.1,.25],[None,0,0,.11,.1,.265,.35],["#141416",0,-.051,.08,.004,.3,.325],*[["#4a4d52",x,0,.05,.09,0,.1] for x in (-.045,.045)],
                      *[["#4a4d52",x,0,.035,.05,.12,.24] for x in (-.105,.105)]],colors=["#c93a2c","#3a7fa0","#d9b23a","#9fa6a8"]),
    ham=dict(turned=[[0,.02],[.05,.085],[.2,.095],[.34,.045],[.42,.015]],colors=["#8c3a2a","#a85a3c","#702a20"]),
    fish=dict(cut=[[-.2,.05],[-.12,.0],[.06,.0],[.15,.05],[.23,-.01],[.21,.06],[.23,.13],[.15,.07],[.06,.12],[-.12,.12]],deep=.05,colors=["#8fa3ab","#c07a62","#6f858c"]),
    tool=dict(boxes=[["#8a5d33",0,0,.03,.03,0,.3],[None,.01,0,.15,.04,.3,.35]],colors=["#5b6166","#8b2f23","#2f3335"]),
    sack=dict(turned=[[0,.2],[.1,.25],[.38,.22],[.5,.1],[.55,.13]],colors=["#b89c6c","#a58a5c","#c9b48a"]),
    rope=dict(turned=[[0,.2],[.05,.23],[.1,.2],[.15,.23],[.2,.2],[.22,.1]],colors=["#c2a56c","#9d8352"]),
    arm=dict(boxes=[["#33373b",0,0,.36,.36,0,.12],[None,0,0,.2,.2,.12,.3],["#33373b",.3,0,.1,.12,.94,1.04]],colors=["#e0781f","#d9d9d2","#c9a21d"],
             tubes=[[[0,0,.28],[-.16,0,.86]],[[-.16,0,.86],[.3,0,1.06]],[[.3,0,.96],[.26,0,.8],[.29,0,.72]],[[.3,0,.96],[.36,0,.8],[.33,0,.72]]],thick=.055))
# How wares are laid out: `up` from the floor, `at` metres behind the glass or, below zero, before the back wall. `deep` is the
# board they lie on and `body` a solid front down to the floor. What hangs is hung by its top.
LAID = dict(
    window=dict(up=[.52],at=.36,deep=.62,body=True,gap=1.3),
    shelf=dict(up=[.1,.5,.88,1.26,1.64,2.02],at=-.19,deep=.34,gap=1.12),
    table=dict(up=[.78],at=1.35,deep=.75,gap=1.5),
    counter=dict(up=[1.02],at=-1.35,deep=.62,body=True,gap=2.2),
    wall=dict(up=[1.15,1.7],at=-.06,gap=1.4),
    floor=dict(up=[0],at=1.05,gap=1.3,turn=28),
    hung=dict(up=[2.05],at=.95,hang=True,gap=.62,turn=62))
RECEIVED = [[["chair","floor",2],["picture","wall",2],["lamp","counter",1]]]      # where people are received and nothing is sold
# One line is a whole shop. Add one, or write the same fields where a trade is asked for.
for key,word,light,goods,more in (
    ("tea","茶","#cae7c5",[["cup","shelf"],["jar","shelf"],["jar","counter",3]],dict(ink="#21ced9",walls="#5d6b57",tubes=[[[-.48,.07],[-.42,-.28],[-.27,-.4],[.15,-.4],[.29,-.29],[.34,.07],[-.48,.07]],
        [[.34,.04],[.53,.03],[.57,-.1],[.49,-.2],[.3,-.24]],*[[[x,.16],[x-.04,.28],[x+.035,.41],[x,.55]] for x in (-.23,0,.16)]])),
    ("books","BOOKS","#ffe5bf",[["book","shelf"],["book","table"]],dict(ink="#ff4866",walls="#6a5238",tubes=[[[-.58,.4],[-.3,.38],[0,.23],[.27,.38],[.57,.4],[.57,-.27],[.28,-.3],[0,-.44],[-.3,-.3],[-.58,-.27],[-.58,.4]],
        [[0,.22],[0,-.44]],[[-.45,.17],[-.24,.12],[-.11,.04]],[[.12,-.16],[.31,-.06],[.46,-.04]]])),
    ("bar","VIN","#ffad80",[["bottle","shelf"],["goblet","counter",6]],dict(ink="#9572ff",hours=[16,2],people=5,linger=6,bright=.75,walls="#54433b",tubes=[[[-.47,.39],[.47,.39],[0,-.09],[-.47,.39]],[[0,-.09],[0,-.48]],[[-.26,-.48],[.26,-.48]],[[.06,.08],[.36,.57]]])),
    ("bakery","PAN","#ffcf95",[["loaf","shelf"],["cake","counter",3]],dict(ink="#ff892a",hours=[6,20],tubes=[[[-.58,-.18],[-.54,.09],[-.38,.28],[-.16,.34],[.29,.33],[.49,.23],[.59,.04],[.59,-.18],[.47,-.26],[-.46,-.26],[-.58,-.18]],
        *[[[x,.28],[x+.1,.11]] for x in (-.34,-.08,.18)]])),
    ("cafe","CAFE","#ffc98a",[["cake","counter",4],["chair","floor",3],["cup","shelf"]],dict(people=4,linger=2,hours=[7,23],walls="#8a5b3c")),
    ("market","MARKET","#fff0cf",[["fruit","table"],["fruit","floor",3],["can","shelf"]],dict(wide=3,people=3,bright=1.4)),
    ("post","POST","#eef0e4",[["parcel","shelf",8]],dict(hours=[8,18],people=2,walls="#b9a24c")),
    ("deli","DELI","#ffe0ae",[["jar","shelf"],["ham","hung",4]],{}),
    ("florist","BLOOM","#f2f6df",[["flower","floor"],["flower","table",3]],dict(hours=[8,20],ink="#ff6fae",walls="#66775a")),
    ("optician","OPTICS","#eaf4ff",[["glasses","shelf"],["glasses","table"]],dict(hours=[9,19],bright=1.5,walls="#e4e6e2")),
    ("printer","PRINT","#f4f1e6",[["picture","wall"]],dict(hours=[8,18])),
    ("shoes","SHOES","#fff2dc",[["shoe","shelf"],["shoe","table"]],dict(bright=1.3)),
    ("bikes","BIKES","#eef5ff",[["bicycle","floor",2],["tool","wall",6]],dict(hours=[9,20],wide=3,walls="#8e979b")),
    ("motel","MOTEL","#ffb56a",[],dict(inside=RECEIVED,hours=[0,24],people=1,ink="#ff5a7a",walls="#7d5a42")),
    ("pizza","PIZZA","#ffb873",[["pizza","counter",3],["can","shelf"]],dict(hours=[11,24],people=4,linger=4,ink="#ff5a2a",walls="#8c3b2a")),
    ("bank","BANK","#e6efff",[],dict(inside=RECEIVED,hours=[9,17],wide=4,people=2,walls="#a99a80")),
    ("silk","SILK","#ffe9c9",[["cloth","shelf"],["dress","hung",4]],dict(hours=[9,19])),
    ("lunch","LUNCH","#ffe2ae",[["cake","counter",3],["chair","floor",3]],dict(hours=[7,16],people=4,linger=3)),
    ("repair","REPAIR","#e6f0f4",[["tool","wall"],["radio","shelf",9]],dict(hours=[8,18],people=1,walls="#77807f")),
    ("pasta","PASTA","#ffd59a",[["jar","shelf"],["chair","floor",3]],dict(hours=[11,23],people=4,linger=2)),
    ("radio","RADIO","#ffe6b4",[["radio","shelf"],["radio","table"]],dict(ink="#5cfcef")),
    ("glass","GLASS","#f0f7ff",[["vase","shelf"],["goblet","table"]],dict(bright=1.4,walls="#7e9196")),
    ("soda","SODA","#d9fbff",[["can","shelf"]],dict(hours=[9,24],linger=2,ink="#3fd0ff",bright=1.3)),
    ("photo","PHOTO","#f6f2ff",[["camera","shelf"],["picture","wall",4]],dict(hours=[9,19])),
    ("tailor","TAILOR","#ffe3b8",[["suit","hung"],["cloth","shelf"]],dict(hours=[9,19],walls="#6b5444")),
    ("music","MUSIC","#ffd9a0",[["guitar","wall"],["radio","table",3]],dict(ink="#ffb52e",walls="#7b4a35")),
    ("furniture","LOFT","#ffe0b0",[["chair","floor"],["lamp","table"]],dict(hours=[10,20],wide=3)),
    ("toys","TOYS","#fff0d2",[["robot","shelf"],["ball","floor",4],["robot","table"]],dict(bright=1.4,ink="#ffe03a")),
    ("salon","SALON","#fbeaff",[["chair","floor",2],["bottle","shelf",12]],dict(hours=[9,21],people=3,ink="#ff7ad0")),
    ("hats","HATS","#ffe6c4",[["hat","shelf"],["hat","table"]],dict(hours=[9,19])),
    ("clocks","CLOCKS","#ffe2b0",[["clock","wall"],["clock","shelf"]],dict(hours=[9,19],walls="#5e4632")),
    ("masks","MASKS","#ffcf98",[["mask","wall"],["mask","shelf"]],dict(ink="#ff4a3a",walls="#4a3540")),
    ("arms","ROBOT ARMS","#dff0ff",[["arm","floor",2],["tool","wall"]],dict(ink="#59e0ff",walls="#5f6a70",bright=1.4)),
    ("fish","FISH","#eaf8ff",[["fish","table"],["fish","counter"]],dict(hours=[6,18],bright=1.4)),
    ("bread","BREAD","#ffd9a0",[["loaf","shelf"]],dict(hours=[6,19])),
    ("honey","HONEY","#ffcf7a",[["jar","shelf"]],dict(hours=[8,18])),
    ("ink","INK","#ffe8c4",[["bottle","shelf",20],["book","table"]],dict(hours=[8,18])),
    ("tools","TOOLS","#fff0d6",[["tool","wall"],["tool","table"]],dict(hours=[7,18])),
    ("iron","IRON","#ffcf9c",[["tool","wall"],["lamp","table"]],dict(hours=[7,18])),
    ("rope","ROPE","#ffe0b0",[["rope","floor"],["rope","shelf",9]],dict(hours=[7,18])),
    *((k,k.upper(),"#ffe0b0",[["sack","floor",4],["jar","shelf"]],dict(hours=[7,18])) for k in ("salt","rye","grain","flour","coal","dates")),
    ("maps","MAPS","#ffeac8",[["picture","wall"],["book","shelf"]],dict(hours=[9,18]))):
    ROOMS[key] = dict(ROOMS["shop"],name=word,light=light,goods=goods,**more)
# What a high street has when nobody says. A town's own `trades` replace it.
TRADES = ("bakery tea books cafe bar market post deli florist optician printer shoes bikes motel pizza bank silk lunch repair pasta "
          "radio glass soda photo tailor music furniture toys salon hats clocks").split()
STYLE = either("A building name or fields. Try describe building timber.",WORD,
    record(dict(**ATTACH,**LIFE,years=DISTANCE,like=WORD,footprint=OUTLINE,court=either("Share of width or an outline",UNIT,OUTLINE),
                curve=number(3,2147483647,"integer"),setbacks={"type":"object","additionalProperties":METRES},
                storeys=either("A count or heights from the ground up",number(1,2147483647,"integer"),series(METRES,1)),
                width=METRES,depth=METRES,height=METRES,bay=METRES,lift=number(0,10000),parts=series(BAY),
                roof=either("Name or [height,radius,depth] points in shares",WORD,series(array(number(-10000,10000),2,3),2)),
                eaves=number(0,10000),rise=number(0,10000),color=HEX,trim=HEX,door=HEX,cap=HEX,awning=HEX,
                opening={**array(UNIT,3,3),"description":"Its windows as [width,sill,head] in shares of a bay and a storey."},
                balcony={**either("A balcony by part name or fields, \"\" for none",WORD,BAY["anyOf"][1]),"description":"What its builder hung before the flats above the street: balcony, parapet, clear, slats, or a part of your own. Who lives there puts something on it."},
                foot=record(dict(wall={},color=HEX,courses=array(number(0,10000),0,2))),
                eras={"type":"array","items":{"type":"object"},"description":"How this style was built from the oldest years to the newest, as fields that replace its own. colors and caps are lists to pick from."},
                reveal=number(0,10000),lay=array(number(0,10000),0,2),courses=array(number(0,10000),0,2),chimney=UNIT,
                wall={},frame={},sash={},tiles={},age=UNIT,broken=UNIT,grown=UNIT,abandoned=UNIT,
                shops={"type":"boolean"},fill=record(dict(wall={},color=HEX)),
                front=record(dict(bay=METRES,floor=METRES,opening=array(UNIT,2,2),sills={"type":"boolean"},
                                  mirror={"type":"boolean"},small={"type":"boolean"})),terrace=METRES,piers=METRES,wings=UNIT,
                sides=SEED,twist=number(-10000,10000),taper=UNIT,fins=UNIT,rake=UNIT,shift=UNIT,spire=UNIT,braces=SEED,
                tiers=series(record(dict(below=METRES,slim=METRES,styles=series({},1)),"styles")),crowns=series({"type":"object"}))))
BLOCK = either("A district or fields for just this address.",WORD,
               record(dict(**ATTACH,**LIFE,years=DISTANCE,variation=UNIT,kind=WORD,like=WORD,style=STYLE,color=HEX,seed=SEED,height=METRES,name=WORD,
                           plots=SEED,paving=HEX,lawn={"type":"boolean"})))
STREET = series(array(number(-10000,10000),2,3),2)
ACT = {"type":"string","pattern":".+","description":"A move, or a clip name for a model."}
ACTS = {"anyOf":[ACT,array(ACT,1,32)],"description":"One crowd action or a list to mix."}
ACTOR = {"anyOf":[number(0,23,"integer"),{"type":"string","pattern":r"^[a-z0-9][a-z0-9_-]{0,39}$"},
                   record({**{k:v for k,v in PERSON["properties"].items() if k not in ("ground","grasp","pushes","speech","motion","route","in_place","incline","phase")},
                           "color":MATERIAL["color"],"seed":SEED})],"description":"Street figure 0 to 23, person settings or a sculpture or model name."}
SPOT = array(number(-10000,10000),2,3)


def several(item):
    return {"type":"array","items":item,"minItems":1}


WORD, CM, LENGTH = {"type":"string"}, number(-10000,10000), number(0,10000)
TWO = array(number(0,100),2,2)
VEHICLE = {"anyOf":[choice(*MOTORS),record(dict(
    **{k:METRES for k in ("length","width","height","wheel","axles")},**{k:number(-20,20) for k in ("nose","low","cowl","deck","lean")},
    bonnet={**TWO,"description":"Height at the nose and at the glass."},boot={**TWO,"description":"Height at the end and at the glass."},
    belt={**TWO,"description":"Height of the line under the windows, in front and behind."},screens={**TWO,"description":"How far the front and rear glass run back and forward. Short is steep."},
    posts=array(number(-20,20),0,24),taper=UNIT,soft=number(0,3),bright={**UNIT,"description":"Chrome. Above .6 it has bumpers of it."},spokes=number(0,40,"integer"),
    doors=number(0,2,"integer"),lamps=choice("slim","round"),sign=choice("TAXI","route"),checks={"type":"boolean"},panes=number(1,24,"integer"),like=choice(*MOTORS)))],
    "description":"A name, or a row in metres such as {\"like\":\"saloon\",\"height\":1.3,\"length\":5.2}. y=0 is between the axles. `cowl` is where the windscreen meets the bonnet, `deck` the length of the boot lid and `posts` where the side glass is divided."}
FRICTION = .3                                            # cloth on skin, or on the layer beneath
DYE = {"anyOf":[HEX,several(HEX)],"description":"A colour or colours to pick from."}
CLOTH_PANEL = record(dict(around={**several(WORD),"minItems":2,"description":"Wrap the skin along joints from top to hem, such as upperarm_l, lowerarm_l, hand_l."},path={**several(XYZ),"minItems":2},length=CM,fall=XYZ,on=WORD,
    outline={**several(XYZ),"minItems":2,"description":"Flat [drop,left,right] rows in cm from 0 down."},
    pins={"type":"array","items":UNIT,"description":"Fractions along the top to pin. Omit for both ends."},
    sew=record(dict.fromkeys(("top","bottom","left","right"),WORD))))
GARMENT = {"anyOf":[WORD,record({
    "pins":CLOTH_PANEL["properties"]["pins"],
    "size":{**POSITIVE,"description":"Finished circumference in cm. Omit to measure the wearer."},
    "wet":{**UNIT,"description":"Water held in cloth from dry to soaked. Adds weight, darkens the dye and softens the folds."},
    "press":{**CM,"description":"Makes a panel with a path a strap, pulled snug over whatever is worn there, and says how many cm it sinks into that. Try 0.5."},
    "gathers":{**several(UNIT),"description":"Where spare thread folds, in fractions down from the top. Try [0.5,0.9] for the knee and ankle."},
    "hang":{**UNIT,"description":"Least fraction of the width above to keep below."},
    "bare":{"type":"boolean","description":"Wear an open jacket or coat with nothing under it. Otherwise it goes over a tee."},
    "panels":{**several(CLOTH_PANEL),"description":"Give a panel a path in cm or wrap it around joints. Pair edges with the same name in sew."},
    "like":WORD,"color":WORD,"made":{"anyOf":[WORD,INVENT,record(dict(like=WORD,weight={"type":"number","minimum":0},stiff=UNIT,stretch=UNIT,friction={**UNIT,"description":f"Grip on skin or the layer beneath, from 0 to 1. Defaults to {FRICTION}."},lining=UNIT,shine=UNIT,rib=UNIT,wear={**UNIT,"description":"Fading at edges and over joints."},weave=POSITIVE,thickness=CM,colors=INVENT["properties"]["colors"],scale=INVENT["properties"]["scale"],veins=UNIT))],"description":"A fabric or its fields."},
    **{k:CM for k in "top length legs shoe sleeve neck ease flare opening side hem seams collar folds belt stripes trim heel sole radius grip brim pleats cuff".split()},
    "wound":{**array(array(CM,3,4),2,200),"description":"Lay a strip of cloth round the body, for a scarf, turban, shawl or sash. Rows of angle from the front in degrees, height from on in cm, the width it takes up there and maybe the width it is cut there. folds says how often it is folded lengthwise. Past 360 it goes round again, over itself."},
    "hood":{**CM,"description":"How far in cm a hood that is down hangs behind. Give it to a garment with a neck, or wear hood."},
    "width":{**POSITIVE,"description":"Width in cm of a wound strip, which its folds take up."},
    "layers":{**number(1,100),"description":"How many times the cloth lies double, with what stiffens it. It gets as much thicker and far stiffer."},
    "span":{**number(.01,10000),"description":"Width of a loose back panel in cm. Try cape."},
    "gap":several(CM),"buttonsColor":WORD,"rubber":WORD,"straps":several(CM),"cord":{**several(XYZ),"minItems":2},"lens":array(CM,2,2),
    "buttons":{"type":"integer","minimum":0},"pockets":{"type":"integer","minimum":0},"laces":{"type":"boolean"},
    "on":WORD,"hold":{**array(XYZ),"description":"Upper arm, forearm and fingers, each [out,forward,up]."},"reading":{"type":"boolean"},"swing":XYZ,"phase":CM,"tube":number(.002,.99),"offset":XYZ,"turn":XYZ,"mirror":{"type":"boolean"},"shape":WORD,"sculpture":WORD,
    "scale":{"anyOf":[XYZ,CM],"description":"One scale or XYZ."},"rows":array(array(CM,4,5),2,10000)
})],"description":"Try a long raincoat, too big, soaked or give measurements in cm. Give length from the shoulders, legs from waist, shoe height or panels."}
CLOTH_PANEL["properties"].update({k:GARMENT["anyOf"][1]["properties"][k] for k in ("made","color","wet","ease","flare","opening","side","pleats","hang","size","folds","gathers","layers")})
MEASURE = {"anyOf":[{"type":"number"},choice("low","small","short","narrow","thin","high","large","long","wide","full")],
           "description":"A number or low/high, narrow/wide, short/long, small/large or thin/full."}
FEEL = either("Try tired but amused, {like:joy,smile:0.6} or describe feel",WORD,
              {"type":"object","properties":{"like":WORD},"additionalProperties":{"type":"number"}})
TIE = either("Words such as \"high ponytail\", or fields. See describe hair tie",WORD,record(dict(like=WORD,at=either("A place in words, degrees [round,up] or a point in cm",WORD,array(CM,2,3)),
    take=either("Which hair: all, top, back, front, left, right, sides, or all above a height",WORD,CM),lay=WORD,strands=number(2,9,"integer"),end=WORD,size=CM,wide=CM,length=CM,raised=CM,
    over=either("back, middle, sides, round, or a line over the head in cm",WORD,array(array(CM,3,3),4,400)),count={"type":"integer","minimum":1},patches=number(1,400,"integer"))))
FRINGE = either("blunt, curtain, wispy, or fields",WORD,{"type":"boolean"},record(dict(like=WORD,level=CM,deep=CM)))
FOLK = dict(wish=either("Try boy of 7 or {like:woman,jaw:1}. See describe wish.",WORD,
    {"type":"object","properties":dict(like=WORD,age=number(0,10000),male=UNIT,weight=MEASURE),
     "additionalProperties":either("Spreads or [landmark, landmark, axis, spreads]",MEASURE,array(CM,4,4))}),
    spread={"type":"number"},tolerance={"type":"number","minimum":0},
    blend={"type":"array","prefixItems":[SEED,UNIT],"minItems":2,"maxItems":2},
    feel=either("A feeling or [seconds, feeling] keys",*FEEL["anyOf"],several({"type":"array","minItems":2,"maxItems":2,"prefixItems":[CM,FEEL]})),
    speech=PERSON["properties"]["speech"],mouth=PERFORMANCE["mouth"],
    like=either("Name or seed",WORD,SEED),weight={**MEASURE,"description":"Kilograms above 2, or thin to full from -1 to 1."},sex=UNIT,ancestry=array({"type":"number","minimum":0},3,3),
    grip=record(dict.fromkeys(("l","r"),either("A hand pose or five curls",WORD,array(UNIT,5,5)))),hurry=number(-10,10),look=XYZ,seed=SEED,age={"anyOf":[number(0,10000),array(number(0,10000),2,2)],"description":"Years or [youngest,oldest]."},
    step=number(.01,10),rhythm=number(.01,10),mood=number(-1,1),
    moves={**several(MOVE),"description":"Play once through the last to time. Try [{\"move\":\"walk\",\"to\":3}]."},
    height=number(.01,10000),build=number(.01,10000),waist=number(.01,10000),male=UNIT,posture=CM,load=number(0,10000),body=record({**PHYSIQUE["properties"],**dict.fromkeys(face.BODY,MEASURE),"waist":CM,"build":CM,"male":UNIT,"full":MEASURE}),
    measures=record({k:CM for k in "male jaw cheeks lips nose build waist hips shoulders bust muscle smile open full age freckles pores oil".split()}),
    shift={"type":"object","additionalProperties":XYZ,"description":"Move named places on the face in cm, as in a sculpture."},
    face=record(dict(eyes=HEX,iris=number(.01,10),**dict.fromkeys(face.FACE,MEASURE))),missing=array(WORD,0,4),prosthesis=mapping(HEX,4),
    skin={"anyOf":[HEX,record(dict(color=HEX,made=MADE,melanin=UNIT,blood=UNIT,freckles=UNIT,spots=UNIT,ears=CM,pores=CM,makeup=HEX,scar=XYZ,paint=several(record(dict(at=XYZ,size=XYZ,color=HEX),"at","size","color"))))],"description":"Melanin and blood from 0 to 1, or a colour. Scar is [x,z,half length] in cm from eye level."},
    hair={"anyOf":[WORD,LENGTH,record(dict(like=either("Words or a length in cm",WORD,LENGTH),color=DYE,density=LENGTH,thickness=LENGTH,wet=UNIT,blunt=UNIT,clump=UNIT,rows={"type":"integer","minimum":0},moustache=LENGTH,hairline=CM,recession=CM,grey=UNIT,gray=UNIT,mustache=LENGTH,stubble=UNIT,beardColor=HEX,length=LENGTH,part=CM,curl=LENGTH,wave=LENGTH,volume=LENGTH,sweep=CM,loose=CM,streaks=CM,ponytail=XYZ,
        tie=either("One tie or several. null lets the hair down",TIE,several(TIE),{"type":"null"}),fringe=FRINGE,fade=UNIT,strip=CM,layers=UNIT,lift=CM,pitch={**number(0,10000),"description":"How long one curl is, in cm."},shavedOn=choice("left","right"),
        bun=either("A bun or several at [x,y,z,radius]",array(CM,4,4),several(array(CM,4,4))),locks=several(several(array(CM,4,4))),beard=LENGTH,shaved=UNIT,braid={"type":"boolean"}))],"description":"Plain words such as \"messy low bun with curtain bangs, dark red\", a length in cm, a colour or fields. Try {like:bob,part:-3,wet:0.6} or describe hair."},
    color=DYE,trousers=DYE,accent=DYE,gloves=HEX,wind=array(CM,2,2),ranks={"type":"boolean"},do=ACT,
    pose={"anyOf":[POSE,several(record(dict(at=number(0,3600),pose=POSE,hold=CM,heading=CM),"at","pose"))],"description":"Joint turns or repeating keys with at and pose."},
    carry=series(GARMENT),wear={"anyOf":[*GARMENT["anyOf"],series(GARMENT)],"description":"One pattern or a list, inside first."})
PERSON["properties"].update(wear=FOLK["wear"],hair={**FOLK["hair"],"default":PERSON_DEFAULTS["hair"]},
                            coat=dict(either("Length from 0 to 1 or a full coat in #rrggbb",UNIT,HEX),default=0))
ACTOR["anyOf"][2]["properties"]["hair"] = PERSON["properties"]["hair"]
DEED["properties"].update(feel=FEEL,speech=PERSON["properties"]["speech"])
DEED["properties"]["beats"]["items"]["properties"]["feel"] = FEEL
ROW = {"anyOf":[WORD,SEED,record(FOLK)],"description":"Name, street number or person fields."}
PERSON["properties"]["head"] = either("A measured head. Try 45 or {like:45,wish:{jaw:2}}.",SEED,
    record({k:FOLK[k] for k in ("like","seed","age","weight","male","skin","hair","face","wish","blend","spread","tolerance","shift")}))
WHO = {"anyOf":[*ROW["anyOf"][:2],record(dict(**FOLK,mix=several(ROW))),several(ROW)],
       "description":"Try 45, a person sculpture, winter, a list, or {\"like\":45,\"face\":{\"jaw\":\"wide\"}}. See describe who 45 and describe winter."}
CROWD = {
    "who":WHO,
    "together":{**number(1,10000,"integer"),"description":"How many walk abreast in step. Give a path or places."},
    "area": {**array(array(number(-10000,10000),2,2),2,2),"description":"Two opposite XY corners. People stand apart in this rectangle."},
    "places": {**array(array(number(-10000,10000),2,4),1,10000),"description":"One [x,y,z,heading] per person. Z and heading in degrees default to zero."},
    "path": {**array(SPOT,2,128),"description":"Walk both ways through XY or XYZ points. End on the first to go round."},
    "toward": {"anyOf":[SPOT,{"type":"string"}],"description":"Face a point or named object."},
    "cast": {**array(ACTOR,1,32),"description":"Omit for 24 sculpted adults. Mix numbers 0 to 23, person settings and names of sculptures or models. Try [0,6,17] for a bag, phone and backpack."}}
FLOW = either("A vehicle or its parts. See describe flow cart.",WORD,record(dict(
    like=WORD,street=WORD,across=CM,speed=CM,gap=METRES,boxes=series(array({},7,7)),shells=series(array({},3,12)),wheels=series(array(CM,3,4)),hold=XY,car=either("A kind of car or several to choose from.",VEHICLE,series(VEHICLE,1)),paint=several(HEX),do=WORD,
    often=number(0,100),stands=number(0,100),motor={"type":"boolean"},wide=METRES,long=METRES,hours=array(CM,2,2),
    seats=series(array(CM,3,4)),pedals=either("Crank or [] to park",array(CM,4,4),array(CM,0,0)),who=WHO,hull=OUTLINE,tubes=series(series(XYZ,2)))))
DRAW = either("Place a draw at XY or along a line of XY pairs.",XY,series(XY,2))
TOWN = either("A settlement name or fields. Try describe town harbour.",WORD,
              record(dict(**ATTACH,**LIFE,wet={"type":"boolean"},hall={**STYLE,"description":"A building beside the strongest draw."},trades={**series(either("What the sign says or a whole trade",WORD,ROOM)),"description":"Shops, as words in the local script or rows such as {\"name\":\"MASKS\",\"goods\":[[\"mask\",\"wall\"]]}."},only={"type":"boolean","description":"Nothing but the shops given in rooms or trades. Otherwise homes, closed shops and other trades live between them."},grid={"type":"boolean"},like=WORD,style=either("One style or a mix",STYLE,series(STYLE,1)),size=METRES,height=METRES,
                          reasons={"type":"object","additionalProperties":either("Named destination",DRAW,record(dict(at=DRAW,weight=METRES),"at"))},
                          gates={"type":"object","additionalProperties":XY},population=SEED,homes=SEED,
                          periods={"type":"object","additionalProperties":STYLE},corner=STYLE,back=STYLE,extent=either("A radius in metres, or the outline of the town as XY pairs",METRES,OUTLINE),towers=UNIT,yard=number(0,10000),parking={"type":"boolean"},
                          grade={**METRES,"description":"Rise per metre of country road. Try .08 for eight percent."},slope=number(0,10000),damp=number(0,10000),altitude=number(0,10000),avoid=series(XYZ),incline=XY,relief=CM,
                          ruler=UNIT,pitch=METRES,spokes=SEED,caps=series(HEX,1),roofs=series(STYLE["anyOf"][1]["properties"]["roof"],1),
                          through=series(record(dict(line=series(XY,2),set=BLOCK),"line","set")),fields=series(HEX,1),soil=HEX,streets={"type":"object","additionalProperties":STREET},rows=SEED,radial=SEED,winding=number(0,10000),
                          years=CM,age=UNIT,broken=UNIT,grown=UNIT,abandoned=UNIT,
                          width=METRES,spacing=METRES,kerb=number(0,1000),paving=HEX,ground={**WORD,"description":"Earlier mesh. Defaults to the last land."},extend=number(0,10000),water=CM,shore=series(STYLE),edge=series(STYLE),trees={},lamps={"type":"boolean"},
                          walkers=record(dict(who=WHO,cast=CROWD["cast"],do=ACTS)),flow=either("Traffic on streets",FLOW,series(FLOW)),
                          motor={**UNIT,"description":"How much of what drives and parks has a motor. 0 is a town of carts and bicycles. Default is its technology."},trams={"type":"boolean"},canal={"type":"boolean"},sides=series(number(-1,1,"integer")),
                          colors=series(HEX,1),variation={**UNIT,"description":"How far neighbours differ, from 0 for all alike to 1 for no two alike. .5 when nobody says. Each plot has its own width, owner, money, year and what was changed since."},
                          gaps={"type":"array","items":STYLE,"description":"What stands on a plot where no house was built again. [] for none."},plots=SEED,terrace=number(-10000,10000))))
CHANGE = record({"who":WHO,"position":SPOT,"heading":number(-3600,3600),"do":ACT,"cast":ACTOR,"toward":CROWD["toward"]})
CITY = {
    "town":TOWN,
    "bustle": {**number(0,4),"description":"One number for how full the streets are, on foot and on wheels. 1 is what the hour and the shops bring, 2 twice that, 0 empties them."},
    "people": {**number(0,2),"description":"People on the pavement whatever the hour, from 0 to 2."},
    "blocks": Single({"type":"object","additionalProperties":BLOCK,"description":'Changes by column,row from the centre. East and north are positive. Use 0,0 for one block. Skip zero on larger grids unless square is true. Try {"1,1":"park","-1,1":{"kind":"houses","style":"brick"}}.'}),
    "size": {**METRES,"description":"Width of the city in metres. Default 720."},
    "height": {**METRES,"description":"Height of the skyline in metres. Default 190."},
    "traffic": {"anyOf":[number(0,2),{"type":"boolean"}],"description":"Moving cars and buses, from 0 for empty streets to 2 for rush hour. Default 1."},
    "wet": {"type":"boolean","description":"Wet asphalt: streaks on the film, sharp puddles in ruts and gutter. world.wet from 0 to 1 says how wet."},
    "snow": {"type":"boolean","description":"Snow on roofs and pavements, tracks on wet streets."},
    "square": {"type":"boolean","description":"Leave the middle block free among its neighbours. Use size 196 or more for nine blocks. Its pavement stands at z = 0.16."}}
# What a field of a town is and in what, with a value to copy. Said when somebody asks for it, so that it costs nothing in the
# schema. Where that already says it there is only the value. SAID has a value for each field of the city itself.
TOLD = dict(
    like=("The town to start from. Everything else changes it.","neon"),
    style=("What the houses are built like: a building style by name, a row of your own, or a list to mix.",["timber","brick"]),
    streets=("Streets by name, each a line of [x, y] or [x, y, z] points in metres from where the town stands. Houses line both sides: mill+ is the left bank along the points, mill- the right.",{"mill":[[-36,0],[0,5],[36,-2]]}),
    width=("Width of the road in metres, without its pavements. 6 when nobody says. Two cars pass from about 5.5.",7),
    kerb=("Width of the pavement on each side in metres. 1.35 when nobody says, 0 for none.",2.4),
    spacing=("Width of a plot along the street in metres, on average. 11 when nobody says.",9),
    plots=("How many plots a street has on each side, in place of spacing.",6),
    sides=("Which sides of a street are built on, looking along its points: 1 is left, -1 right.",[1]),
    paving=("Colour of the road, in hex.","#504a44"),
    trees=("Trees along the street: true, a plant by name or a row of your own.","birch"),
    lamps=("Street lamps at the kerb, lit at night.",True),
    trams=("Rails in the road, and trams on them.",True),
    canal=("Water in place of the road, with walks beside it.",True),
    through=("Lines across the town, in metres, and what changes on the plots they touch.",[{"line":[[-38,0],[38,0]],"set":{"style":"adobe"}}]),
    rows=("How many parallel streets there are, when none are given by points.",3),
    radial=("How many streets leave the middle like spokes, when none are given by points.",5),
    winding=("How far in metres a street swings from side to side.",4),
    terrace=("How many metres each parallel street lies above the one before.",3),
    extend=("How many metres a street runs on past its last plot.",40),
    reasons=("Why people come here: names with a point [x, y] or a line of points in metres. Paths to them wear into streets.",{"well":[0,0],"quay":[[-40,-20],[40,-16]]}),
    gates=("Where the roads out of town begin, by name, as [x, y] in metres.",{"pass":[0,100]}),
    population=("How many people live here. Four to a home.",220),
    homes=("How many homes there are, in place of population.",40),
    ruler=("How straight the streets were laid out, from 0 for trodden paths to 1 for a grid.",.8),
    pitch=("Metres from one street to the next where a town grew by itself. 3.6 plots when nobody says.",32),
    spokes=("Streets run to the middle like the spokes of a wheel, this many, with rings between them.",7),
    slope=("How much people hate to climb, as a cost. 22 when nobody says, 0 for not at all.",40),
    altitude=("How much people stay low, as a cost for each metre above the lowest ground.",.2),
    damp=("How much people keep off wet ground, as a cost. 3 when nobody says.",6),
    avoid=("Circles the streets keep out of, as [x, y, radius] in metres.",[[20,0,8]]),
    periods=("What was built from a given year of the town on: years with a building style.",{"80":"brick","206":"glass"}),
    extent=("How far the town is built: a radius in metres or an outline of [x, y] points. Side and cross streets fill it, and nothing stands beyond.",90),
    towers=("Which share of the plots, the widest first, carries a tower. The neon town has .24, the others none until you say so.",.1),
    size=("How far the town and its land reach across, in metres. 120 when nobody says.",160),
    height=("How tall the houses are in metres, roof and all. The style decides when nobody says.",18),
    years=("How long ago the street was built, in years. It wears walls and paving. Below zero it has stood empty that long.",40),
    age=("How worn everything is, from 0 for new to 1. years says the same in years.",.6),
    broken=("How much is broken, from 0 to 1.",.4),
    grown=("How far plants have climbed the houses, from 0 to 1.",.5),
    abandoned=("How long nobody has lived here, from 0 to 1. Everything ages, breaks and grows over.",.8),
    wealth=("Money, from 0 for poor to 1 for rich and more. .54 when nobody says. It decides upkeep, storeys and what is new.",.2),
    above=("Money on the top floors, where wealth is that of the street floor.",1),
    density=("How close people live, from 0 to 1. Balconies, bins, wires and tall houses come with it.",.9),
    trade=("How much of the street floor is shops, from 0 to 1.",1),
    technology=("How much of the houses is machines, from 0 to 1: air conditioners, wires, aerials, motors in the street.",.9),
    neon=("How often a shop hangs out a lit sign, from 0 to 1. Lines of light and large signs on tall houses follow it as well.",1),
    skyline=("How much the town shows above the street by itself, from 0 to 1: lines of light, large signs and what stands on the roofs. Neon, technology, trade, wealth and height decide where. The neon town has 1.",1),
    rooftop=("What stands on flat roofs, by name or as rows of your own, [] for none. Without it skyline decides.",["units","garden","mast"]),
    lights=("Lines of light on every house, by name or as rows of your own, [] for none. Without it skyline decides.",["edges","crown"]),
    climate=("How hot it is all year, from 0 to 1. .61 when nobody says. Heat brings shutters, balconies and coolers.",.9),
    law=("How strictly building is regulated, from 0 to 1. .35 when nobody says.",.8),
    hour=("The hour of the day from 0 to 24, for what is open. s.world(hour=) sets it for the light as well.",22),
    wet=("Wet roads that mirror the lights.",True),
    rooms=("What each floor is used for, from the street up. The last repeats. A list on a floor is a choice for each house.",["shop","flat"]),
    sign=("Signs on every house, by name or as rows of your own. [] for none.",["blade"]),
    stack=("What stands on the roofs, by name or as rows of your own.",["shed"]),
    colors=("Colours of the walls to choose from, in hex.",["#d8b888","#93a596"]),
    caps=("Colours of the roofs to choose from, in hex.",["#8a4f3d","#55606a"]),
    roofs=("Shapes of roof to choose from.",["hip","gable"]),
    corner=("What stands on the corners of a town that grew by itself: a building style.","brick"),
    back=("What stands behind the houses: a building style.","barn"),
    yard=("Depth of the yard behind each house in metres.",9),
    parking=("Parking spaces and bins in the yards.",True),
    grade=("How steep a road out of town may be, in metres of climb per metre along it. .14 when nobody says.",.08),
    incline=("How the land leans when no ground is given: metres up per metre toward +X and toward +Y.",[0,.12]),
    relief=("How hilly the land is when no ground is given, in metres.",4),
    ground=("What the town stands on: an earlier land or mesh by name. In Python also a function of x and y that gives height. The last land when nobody says.","hills"),
    water=("Height of the water in metres. The land gives its own.",-1.2),
    shore=("What stands at the waterline: building styles, with \"\" for a gap.",["pier","",""]),
    edge=("What the last plots of a street mix in: building styles, with \"\" for a gap.",["barn",""]),
    fields=("Colours of the fields round the town, in hex.",["#625f36","#83793f"]),
    soil=("Colour of bare ground, in hex.","#7a6a4c"),
    walkers=("Who the people in the street are.",{"who":"winter"}),
    flow=("What drives, in place of the usual traffic: a name, a row of your own or a list.","cart"),
    grid=("City blocks with traffic lights in place of streets by name.",True),
    hall=("","barn"),trades=("",["IRON","SALT"]),only=("",True),variation=("",1),gaps=("",[]),motor=("",0),bank=("","meadow"))
SAID = dict(town="harbour",bustle=2,people=1.5,traffic=.5,blocks={"1,1":"park"},size=300,height=90,wet=True,snow=True,square=True)
LEAF = {"anyOf":[{"type":"string"},{"type":"object","properties":{"outline":array(array(UNIT,2,2),2,2147483647),"through":UNIT}}],
        "description":"A name or a row with outline pairs [along,half width], fold, curl, veins, thickness and through."}
BUD = dict(whorl={"type":"integer","minimum":1,"description":"Leaves at one bud. Try 1 for alternate or 2 for opposite."},
           divergence={"type":"number","description":"Degrees to turn between buds. Try 180 for two ranks or 137.51 for a spiral."})
LEVEL = {"type":"object","properties":{**BUD,"heads":{**UNIT,"description":"Share of ribbons with seed heads."},"parent":number(-1,2147483647,"integer"),"count":number(1,2147483647,"integer"),
         "blade":{**POSITIVE,"description":"Scale each leaf in a spray up close. Try .28 for fine needles."},
         "crown":{"type":"boolean","description":"Sample limb length from the lowest branch to the highest."},
         "flare":{**POSITIVE,"description":"Widen the foot into the soil. Try 1."},"loss":{**UNIT,"description":"Chance of shortened growth, strongest low down."},
         "hang":{**POSITIVE,"description":"Hanging length in heights."},"sprays":number(0,2147483647,"integer"),
         "at":{"anyOf":[UNIT,array(UNIT,2,2)],"description":"A fraction or two ends along the parent."},"color":HEX},
         "description":"Parent from zero or -1 for ground, turn and angle in degrees, length and taper as numbers or samples, radius, light, gravity, bend, twist, wander, steps, sides. Give organ a name or an object and size. Sprays count buds along a shoot, pairs make fronds and ring repeats petals at the tip. Lengths in heights."}
GROW = {"type":"object","properties":{**BUD,**dict.fromkeys(("height","spread","leaf_size"),{"type":"number","minimum":0}),"branching":{"type":"integer","minimum":1},"fill":{"type":"boolean"},"like":choice(*KINDS),"levels":array(LEVEL,1,2147483647),
        "evergreen":UNIT,"autumn":HEX,"footprint":METRES,"shelter":either("Favour hollows and thin the stand near the upper height.",{"type":"boolean"},number(0,1,"integer")),"leaf":LEAF,"made":MATERIAL["made"],"bark":HEX,"color":HEX,"colors":array(HEX,1,2147483647),"season":UNIT,
        "body":{"type":"object","properties":{"fractures":{"type":"integer","minimum":0},"wear":POSITIVE,"oval":POSITIVE},
                "description":"Stone splits on fractures and wears round from 0 to 1. Or give profile pairs [height,radius]. Try cut, lean, oval, lay in degrees, ribs, layers, flat, chips or metal."}},
        "description":"Start with like or write levels from the root out. Height in metres, trunk, spread and leaf_size in heights, branching counts limbs. Bark and color are hex. Give a body for stone."}
PLANT = {**BUD,"kind":{"anyOf":[choice(*KINDS),GROW],"description":"Describe a plant name for the whole row, or give a row of your own."},
         "trunk":number(.0001,2), "branching":number(1,2147483647,"integer"), "spread":number(.001,10),
         "droop":number(-2,2), "leaf":LEAF, "leaf_size":number(.0001,3), "color":MATERIAL["color"],
         "season":{**UNIT,"description":"Sample leaf colors in order."},"age":{**UNIT,"description":"Grow a plant from 0 to 1."}}
PIECE = {"type":"object","properties":{"plant":PLANT["kind"],"object":WORD,"shore":{**array(number(-1e9,1e9),2,2),"description":"Metres above the water plane."},"damp":array(UNIT,2,2),"shade":array(UNIT,2,2),
         "plot":array(UNIT,2,2),"wild":array(UNIT,2,2),"edge":array(POSITIVE,2,2),
         "rows":either("Spacing in metres or true for the layer's furrow.",POSITIVE,{"type":"boolean","enum":[True]})},
         "description":"Use plant or object, density per square metre, size range, patch and lift in metres. Path takes points in XY and width. With fields use plot and wild ranges in 0 to 1 or edge distances in metres."}
TOWN["anyOf"][1]["properties"]["bank"] = either("Ground name or a row of plants on the banks. Try meadow or describe town hill.",WORD,
    record(dict(like=WORD,made=MADE,detail=METRES,pieces=series(PIECE))))
TRAIL = record({"points":array(array(number(-3.4e38,3.4e38),2,2),2,2147483647),"width":METRES},"points")
LAYER = {"type":"object","properties":{"made":MATERIAL["made"],"path":TRAIL,"fields":{**POSITIVE,"description":"Field width in metres, as in farmland."},
         "furrow":{**POSITIVE,"description":"Spacing in metres, by default .68."},"crops":series(HEX,1),"drinks":{**UNIT,"description":"How much of the rain soaks away. Water stands where it is 0."},"relief":number(0,3.4e38),"pieces":array(PIECE,0,2147483647)},
         "description":"Relief in metres. Set wave for ripples or cells for hexagons. A path wears a strip through the layer. Each piece takes plant or object and density."}
GROUND = {"anyOf":[choice(*GROUNDS),{"type":"object","properties":{**LAYER["properties"],"pieces":joining(PIECE),"like":choice(*GROUNDS),"layers":array(LAYER,1,2147483647)}}],
          "description":"Try farmland or a row with fields in metres and crops in hex. Give like, detail and layers from below. Each has made, relief and pieces with plant or object, density per square metre, size, patch, slope, height, near, away, damp, shade, path or shore in metres above water."}
DISTANCE = {"anyOf":[{"type":"string"},array({"type":"string"},1,128),mapping(number(0,10000),128)],
            "description":"A name, list of names or names with distances in metres."}
COVER = {**record({"on":{"type":"string"},"count":number(1,2147483647,"integer"),"slope":array(number(0,90),2,2),
                   "height":array(number(-1e9,1e9),2,2),"size":array(number(.001,100),2,2),"seed":SEED,
                   "lean":UNIT,"clumps":UNIT,"near":DISTANCE,"away":DISTANCE},"on"),
         "description":"Scatter copies on a named surface. Try count sites, slope in degrees, height in world metres. Lean 1 follows the slope. Plants mix eight forms. High on a mountain trees thin out."}
PAIR = array({"type":"number"},2,2)
FORM = record(dict(water={"type":"number","description":"Where the water stands, in metres. With level it is a height and lies flat, as in a lake with level=-4 and water=-.6. With height it is measured from the old slope, as in a brook with height=-.6 and water=-.15."},at=PAIR,path=series(PAIR,2),profile={**series(PAIR,2),"description":"Pairs of distance in radii and how much of the form is there, 1 all of it and 0 none."},
    level={"type":"number","description":"Height in metres that the ground is brought to, instead of a height added to it."},
    mix={"type":"boolean","description":"Older than level. Its profile counts the other way, 0 for height and 1 for the old ground."},below={"type":"boolean","description":"Shape the underside above base."},radius=POSITIVE,height={"type":"number"},bend={"type":"number"},spurs={**POSITIVE,"description":"Ridges with valleys between them down the flanks, counted once round a peak. Try 9."}))
LAND = either("Try alps, brook, falls or a row. Describe land brook for a stream bed in metres.",WORD,record(dict(like=WORD,made=MADE,
    **dict.fromkeys("base reach scale relief angle rough rain ice frost wind trees snow sea step spacing detail rise rivers clear green".split(),{"type":"number"}),
    rock=HEX,grass=HEX,wood=HEX,sand=HEX,forest=either("A plant or false",WORD,GROW,{"type":"boolean","enum":[False]}),
    forms=joining(FORM),trail=TRAIL,route=series(array({"type":"number"},3,3),1),
    underfoot=joining(either("A plant or a piece with plant, density, size, slope and shore.",PLANT["kind"],PIECE)),center=PAIR,picture=series(series(UNIT,2),2))))
OBJECT = {"on":ON, "pivot":XYZ, "land":LAND,**TRANSFORM, **PLANT, "ground":GROUND, "cover":COVER, "material": {"type": "string", "pattern": ID},
          "copies": {"anyOf":[COPIES, array(COPIES,1,3)], "description":"Say a thing once and how it repeats: {\"count\": 7, \"step\": [0, 3.4, 0]} is a row, {\"count\": 12, \"around\": [0, 0, 0]} a ring, {\"count\": 40, \"along\": [[6, 0, 0], [6, 9, 0]]} a path. The first copy, 0, stands as written. A list repeats again what the one before made: a row of rows is a grid. Hundreds cost little."},
          "except": Single({**mapping({"anyOf":[{"type":"object"},{"type":"boolean","enum":[False]}],"description":"Fields for this copy, or false to leave it out"},128,r"^\d+(\.\d+)*$"), "description":"Override position, heading, do, cast or toward for one crowd member. For copies give object fields, by number from 0: {\"3\": {\"material\": \"red\"}, \"5\": false}. false leaves a copy out. In a list of copies the number is 2.0, the last way last. Write a copy as if it were the first one. Tracks move one copy as objects.NAME.3.position."}),
          "objects": {**mapping({},128,minimum=1), "description":"A group: named objects that belong together, instead of shape and material. The position, rotation, scale and copies of the group hold for all of them. A part is called GROUP.PART, and GROUP.3.PART in one copy."},
          "shape": {**choice(*SHAPES), "description":"Use describe object NAME for size, axes, defaults and a shot in JSON and Python. A floor is a box with its top at zero."}, "casts_shadow": {"type": "boolean"},
          "seed": SEED, "tube": number(.002, .99), "count": {**number(1,10000,"integer"),"description":"Up to 10000 people in a crowd, 4000 for other shapes."}, **CROWD,
          "figure": {"type":"string", "pattern":r"^[a-z0-9][a-z0-9_-]{0,39}$", "description":"A figure brought in from a picture with ./run.sh agent bring PICTURE."},
          "sculpture": {"type":"string", "pattern":r"^[a-z0-9][a-z0-9_-]{0,39}$", "description":"A sculpture made with ./run.sh agent sculpt NAME. It keeps its own colours unless the material says made."},
          "model": {"type":"string", "pattern":r"^[a-z0-9][a-z0-9_-]{0,39}$", "description":"A model brought in from its file with ./run.sh agent bring FILE.glb. It brings its own colours and pictures. Use made for a surface across all its parts."},
          "place": {"type":"string", "pattern":r"^[a-z0-9][a-z0-9_-]{0,39}$", "description":"A picture turned into a place with ./run.sh agent bring PICTURE. The camera that took it stands at [0, 0, eye] and looks along +y."},
          "only": {"anyOf":[{"type":"string"}, array({"type":"string"},1,24)], "description":"What to take out of a place by name, such as person_1, or a list of names. The first one stands on position and the others round it as they were."},
          "without": {**array({"type":"string"},1,24), "description":"Parts of a place to leave out."},
          "blinks": {**array(number(0,3600),0,200), "description":"Seconds at which eyes in a place close. Without it they blink by themselves."},
          "clip": CLIP, "shapes": {**mapping(number(-2,2),200,r"^.{1,80}$"),"description":"Amounts of a model's face shapes, or of the shapes of a sculpture, by name. 0 is off and 1 as it was made. Up to 2 goes further and below 0 the other way."},
          "do": {"anyOf":[*MOVE["anyOf"], array(MOVE, 1, 12), *ACTS["anyOf"]], "description":"For crowds mix actions by name. For a figure or sculpture: one move, or a list of moves with from and to in seconds. They add up."},
          "pose": {"anyOf":[POSE, array(record({"at":number(0,3600), "hold":{**number(0,3600),"description":"Seconds it stays before it goes on."}, "pose":POSE, "heading":{**number(-1080,1080),"description":"Degrees it has turned by then, counterclockwise from above. Its feet step round."}}, "at", "pose"), 1, 40)],
                   "description":"How a figure or sculpture holds itself, on top of what it does. A joint takes XYZ degrees: arm for its first joint, arm.1 for the next, arm.* to bend it evenly. An arm, a leg or the body can be put somewhere instead: left_arm {\"at\": [30, -30, 120], \"palm\": [0, 0, 1]} brings that hand there, in centimetres as the figure stands: x to the right in front view, y away, z up. A list goes from pose to pose, each reached `at` its second."},
          "life": {**UNIT, "description":"How much a figure or sculpture with bones breathes, blinks and shifts while it stands. 0 holds it still."},
          "face": {**EXPRESSION, "properties":{**EXPRESSION["properties"], "feel":FOLK["feel"]}, "description":"What the face of a sculpture with a mouth part does, or that of a figure from pictures, by the names it has for a person: speech, mouth, smile, smirk, gaze, brow, brow_left, brow_right and blink. All but speech can be animated, as in objects.ID.face.smile. A figure also takes feel: a feeling such as joy, a row of muscles such as {jawOpen: 0.5}, or [seconds, feeling] keys. See describe feel."},
          "lit": {"type":"boolean", "description":"Light a figure with the scene instead of showing the picture's own light."},
          **ATTACH, "style": STYLE, "color": MATERIAL["color"], "kind": either("Give a plant or car name or a row. Try describe plant oak or describe car sports.",choice(*KINDS,*MOTORS),GROW,VEHICLE["anyOf"][1]),
          **LETTERING, **PANEL, **{k:v for k,v in CITY.items() if k not in ("size","height")},
          "depth": {**number(0,100), "description":"For text a share of size, default 0.12. For a picture metres, default 0.004. For a building the style gives the default."},
          "break": {"anyOf":[number(0,60),record({"at":number(0,60),"hit":XYZ},"at")],
                    "description":"Break a solid, text, closed model, copies or group at a second, or {at, hit} with the point of impact in world metres."},
          "build": {"anyOf":[number(.001,60),record({"from":number(0,60),"to":number(.001,60),"beat":number(1,600)},"to"),
                             record({"cues":array(number(.001,60),1,128)},"cues")],
                    "description":"Land the pieces from the ground up. Give the last second, {from, to, beat} in seconds and beats per minute, or {cues: [0.5, 1, 1.5]} for exact landing times."},
          "physique":either("Try athlete or a row from describe body",WORD,PHYSIQUE),"goal":INTENT,
          "person": PERSON, "sites": SITES, **dynamics.FIELDS(array,number,record,ID)}
from .marks import BLOW, MARKS
OBJECT.update(blows=BLOW(array,number,record,XYZ,NAMED,STUFF), marks=MARKS)
SCATTERED = ("crowd","sparks","city","reeds","dust","smoke","spray")
USED_BY = {"land":("land",),**dict.fromkeys(ATTACH, ("building",)),**dict.fromkeys(PLANT, ("plant",)), "tube": ("ring",), "count": SCATTERED, "seed": ("land","plant","terrain","person","building",*SCATTERED),
           "physique":("measured",),"goal":("measured",),"person": ("person",), "sculpture": ("sculpture",), "face": ("sculpture","figure"), "figure": ("figure",), "lit": ("figure",),
           "model": ("model",), "clip": ("model",), "shapes": ("model","sculpture"), "pose": ("figure","sculpture","model"),
           "do": ("figure","sculpture","crowd"), "life": ("figure","sculpture","place"), "depth": ("text","picture","building"),
           **dict.fromkeys(("place","only","without","blinks"), ("place",)),
           **dict.fromkeys(LETTERING, ("text",)), **dict.fromkeys(PANEL, ("picture",)), **dict.fromkeys(CITY, ("city",)),
           "size": ("text","city"), "glow": ("picture","plant"), "height": ("picture","plant","city","building"), "width": ("picture","building","crowd"),
           **{k:("crowd",) for k in CROWD}, "color": ("building","car","plant"), "kind": ("car","plant"), "style": ("building",),
           "drop": dynamics.RIGID, "splashes": ("pool","spray")}
MEANS = {"land":LAND,"ground":GROUND,"plant":PLANT["kind"],"car":VEHICLE}               # what the word kind takes for each
OWN_LOOK = ("crowd","plant","land","measured","person")                                 # these wear no material, and the ones after them can do without
BARE = ("building","car",*OWN_LOOK)
thing = {**record(OBJECT), "oneOf": [{"required":["objects"]}, {"required":["shape"],"anyOf":[{"required":["material"]},{"properties":{"shape":choice(*BARE)}}]}]}
WORLDS = {
    "clear evening":dict(hour=17.8,wind=[1,.3]),
    "after rain":dict(hour=18.2,since=.35,clouds=.46,wind=[1.4,.3]),
    "snowfall":dict(hour=16.5,day=12,temperature=-4,rain=.78,wind=[1,.4]),
    "storm":dict(hour=12,sky="storm",rain=1,wind=[8,3]),
    "3 a.m.":dict(hour=3,sky="moonlit"),
    "festival":dict(hour=18.45,people=2,traffic=.16,lights=1.8,garland=["#ff4026","#ffd63a","#00deb4","#ec5bff"]),
    "abandoned":dict(hour=16,years=-40,wind=[2,.7]),
    "a rainy night in november":dict(hour=20,day=319,rain=.72,wind=[3,1])}
WORLD = dict(like=WORD,hour=LIGHT["time"],day=ANGLE,latitude=number(-90,90),longitude=ANGLE,tilt=ANGLE,
             sky={"anyOf":[record(LIGHT),WORD],"description":"A sky name or the fields of light."},
             wind=LIGHT["wind"],clouds=UNIT,haze=UNIT,temperature=ANGLE,rain=UNIT,since=POSITIVE,
             years=ANGLE,garland=series(HEX,1),bustle={**number(0,4),"description":"How full every town's streets are, on foot and on wheels. 1 is what the hour and the shops bring, 2 twice that, 0 empties them."},people=POSITIVE,traffic=POSITIVE,lights={**POSITIVE,"description":'Give a number or {"tracks":{"world.lights":[[0,0],[4,1]]}}. Python also takes keys directly.'},**dict.fromkeys(SEASONS["summer"],UNIT))
SCENE = record({
    "world":{"anyOf":[WORD,dict(record(WORLD),additionalProperties={})],
             "description":"One place and time. Try storm, or give hour, day, wind, temperature, rain, years and your own fields. Describe world storm for a row."},
    "season":{"anyOf":[choice(*SEASONS),record({"like":choice(*SEASONS),**dict.fromkeys(SEASONS["summer"],UNIT)})],
              "description":"Bud size, turning colour, fallen share, snow and wetness for plants and ground. Describe autumn for a row."},
    "version": choice("1"), "duration": number(.1, 60), "aspect": choice("wide", "portrait", "square"),
    "camera": record(CAMERA, "eye", "target"), "light":{"anyOf":[record(LIGHT),{"type":"string"}],"description":"A sky name such as moonlit or its fields."},
    "lamps":{"type":"object","propertyNames":{"pattern":ID},"additionalProperties":record(LAMP,"position"),
             "description":"Bulbs, tubes and spots. For more than 64 use daylight in Film on a ray tracing Mac. Set show to see the bulb."},
    "views":mapping(record(CAMERA,"eye","target"),24),
    "cuts":{**array(record({"at":number(0,60),"view":{"type":"string","pattern":ID}},"at","view"),1,128),
            "description":"Switch to a named view or camera at increasing scene times before the end. Tracks use absolute seconds."},
    "materials": mapping({**record(MATERIAL), "anyOf":[{"required":["color"]},{"required":["made"]}]}, 64, minimum=1),
    "objects": mapping(thing, 128, minimum=1),
    "volumes": mapping(VOLUME_SPEC, 16),
    "water": WATER_SPEC,
    "weather": WEATHER_SPEC,
    "ease": choice("linear", "smooth"),
    "marks": MARKS,
    "tracks": {**mapping(array(array({}, 2, 2), 1, 128), 128, r"^([a-z][a-z0-9_.-]{1,120}|objects\.[a-z][a-z0-9_.-]{0,120}\.shapes\..{1,80})$"),
               "description":"Keys [second, value] by dotted name, such as camera.eye or objects.orb.position. A point can also go by a way: [8, {\"around\": [0, 0, 1]}] orbits until second 8, [8, {\"follow\": \"hero\"}] goes with hero, [6, {\"along\": [[4, 0, 1], [4, 9, 2]]}] flies a path. It begins at the key before, or at second 0 from the field itself. See describe way. A patch changes single keys by their second: {\"tracks\": {\"camera.eye\": {\"2\": [1, -8, 3], \"4\": null}}}."}
}, "version", "duration", "camera", "materials", "objects")

ANIMATED = {"world":WORLD,"camera": {k:v for k,v in CAMERA.items() if k not in ("fly","on")}, "light": {k:v for k,v in LIGHT.items() if k not in ("real","like","bodies","layers","panels")}, "objects": TRANSFORM,
            "materials": {k: v for k, v in MATERIAL.items() if k not in ("color", "made", "top", "stuff")},
            "lamps": {k: v for k, v in LAMP.items() if k not in ("color","show","on")}}
ANIMATED["light"].update(clouds=UNIT,exposure=number(-6,6))
# What moves only on an object of one kind, by its words after the object's name. NAME is one of the object's own.
OWN = {"person":{"person."+k:v for k,v in PERFORMANCE.items()},"model":{"shapes.NAME":number(-2,2)},**dict.fromkeys(("sculpture","figure"),{"face."+k:PERFORMANCE[k] for k in EXPRESSION["properties"] if k!="speech"}),
       "plant":{k:OBJECT[k] for k in ("age","glow","season")},"picture":{"glow":PANEL["glow"]},"town":{"town.years":CM}}
OWN["sculpture"] = {**OWN["sculpture"],"shapes.NAME":number(-2,2)}


def moving():
    """Every path a track may move, listed from what track_spec reads."""
    return {**{k:list(v) for k,v in ANIMATED.items()},"views.ID":list(ANIMATED["camera"]),"groups.ID":list(TRANSFORM),
            **{("objects.ID with a " if k=="town" else "objects.ID of a ")+k:list(v) for k,v in OWN.items()}}


def track_spec(name, data):
    parts = data.get("split",{}).get(name) or name.split(".")
    group = parts[0]
    if group=="world" and len(parts)==2: return WORLD.get(parts[1],{})
    if group=="groups" and len(parts)==3 and parts[1] in data.get("groups",{}) and parts[2] in TRANSFORM:
        return TRANSFORM[parts[2]]
    if parts[-1]=="focus" and group in ("camera","views") and len(parts)==(2 if group=="camera" else 3):
        return number(.001,10000)                          # a word in focus moves by itself
    if group=="views" and len(parts)==3 and parts[1] in data.get("views",{}) and parts[2] in ANIMATED["camera"]:
        return CAMERA[parts[2]]
    if group=="objects" and len(parts)>2:
        item,said = data.get("objects",{}).get(parts[1],{}),".".join(parts[2:])
        if len(parts)>3 and parts[2]=="shapes": said = "shapes.NAME"
        for kind,moves in OWN.items():
            if (isinstance(item.get("town"),dict) if kind=="town" else item.get("shape")==kind) and said in moves: return moves[said]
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


def ordered(keys, path, duration=math.inf):
    last = -1
    for i,event in enumerate(keys):
        if not last < event["at"] <= duration:
            raise Problem(f"{path}[{i}].at","Use increasing times within the shot")
        last = event["at"]


def check_speech(keys):
    """A Python figure or sculpture can speak without going through a scene."""
    validate(keys,EXPRESSION["properties"]["speech"],"face.speech")
    ordered(keys,"face.speech")


def check_performance(opts, duration, path):
    for field in ("speech","pushes"):
        ordered(opts.get(field,()),path+"."+field,duration)
    for i,deed in enumerate(opts.get("do",())):
        if isinstance(deed,dict) and "speech" in deed:
            ordered(deed["speech"],f"{path}.do[{i}].speech")
    for name,deed in opts.get("verbs",{}).items():
        if "speech" in deed:
            ordered(deed["speech"],f"{path}.verbs.{name}.speech")
    if "ground" in opts and (opts.get("incline") or opts.get("in_place") or
                             any("stairs" in cmd for cmd in opts.get("route",[]))):
        raise Problem(path+".ground","Choose terrain without incline, stairs or in_place")


def check_crowd(item,path):
    if len({"area","path","places"} & item.keys()) > 1:
        raise Problem(path,"Choose area, path or places")
    count = item.get("count",len(item.get("places",())) or 40)
    if "places" in item and len(item["places"]) != count:
        raise Problem(path+".places","Give one place for each person or omit count")
    if "do" in item: validate(item["do"],ACTS,path+".do")
    if "who" in item and "cast" in item: raise Problem(path,"Give who or cast, or change one in except")
    change = item.get("except",{})
    for k,v in change.items():
        if not re.fullmatch(r"0|[1-9][0-9]{0,3}",k) or int(k)>=count: raise Problem(path+".except",f"Choose a number from 0 to {count-1}")
        if v is not False: validate(v,CHANGE,path+".except."+k)
    if sum(v is False for v in change.values())==count: raise Problem(path+".except","Leave someone in the crowd")


def check(data, where=None, apart=()):
    """Check a scene and return it as it is drawn, with groups and copies laid out."""
    keys = data.get("tracks") if isinstance(data, dict) else None
    for name, one in keys.items() if isinstance(keys, dict) else ():
        if isinstance(one, dict):
            raise Problem("$.tracks." + name, "This track has no keys to change yet. Send them all as a list, such as [[0, VALUE], [4, VALUE]]")
    validate(data, SCENE)
    if isinstance(data.get("world"),str): data = dict(data,world={"like":data["world"]})
    if isinstance(data.get("light"),str): data = dict(data,light={"like":data["light"]})
    if data.get("light",{}).get("like","earth") not in SKIES:
        raise Problem("$.light.like","Start from "+", ".join(SKIES)+" or leave out like to write your own")
    written = data
    data = ways.lay(data, apart)
    data["objects"] = dict(data["objects"])
    from .joins import check_links
    check_links(data)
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
    props = {k for k,v in data["objects"].items() if k not in laid and v["shape"] not in ("crowd","person","measured","figure","sculpture","model","place","sparks","pool","spray","dust","smoke","reeds")}
    for name, item in data["objects"].items():
        path = paths.get(name, "$.objects." + name)
        opts = item.get("person",{})
        check_performance(opts,data["duration"],path+".person")
        check_performance(item.get("face",{}),data["duration"],path+".face")
        if item["shape"] == "sculpture" and "feel" in item.get("face",{}):
            raise Problem(path+".face.feel","A sculpture shows what it feels with smile, brow, mouth and its own shapes. feel is for a person or a figure from pictures")
        if "ground" in opts and (opts["ground"] in laid or data["objects"].get(opts["ground"],{}).get("shape") not in ("terrain","land")):
            raise Problem(path+".person.ground","Choose the ID of a terrain or land object")
        check_grasps(item.get("person",{}).get("grasp",[]),props,data["duration"],path+".person")
        if item["shape"] == "figure" and "figure" not in item:
            raise Problem(path+".figure", "Name the figure. Bring one in with ./run.sh agent bring PICTURE")
        for shape, missing in (("sculpture","Name a saved sculpture, such as traveler"), ("place","Name the place. Bring one in with ./run.sh agent bring PICTURE --kind place"), ("text","Say what it reads"), ("picture","Give the path of a PNG or JPEG")):
            if item["shape"] == shape and shape not in item:
                raise Problem(f"{path}.{shape}", missing)
        if item["shape"]=="crowd":
            check_crowd(item,path)
        elif "count" in item:
            validate(item["count"],number(1,4000,"integer"),path+".count")
        for i,blow in enumerate(item.get("blows",())):
            if blow["at"]>=data["duration"]: raise Problem(f"{path}.blows[{i}].at","Strike before the end of the shot")
        if "material" not in item and item["shape"] not in OWN_LOOK:
            if item["shape"] not in BARE:
                raise Problem(path+".material","Missing required field")
            data["objects"][name] = item = dict(item,material=next(iter(data["materials"])))
        if "kind" in item:
            validate(item["kind"],MEANS["plant" if item["shape"]=="plant" else "car"],path+".kind")
        if "material" in item and item["material"] not in data["materials"]:
            raise Problem(path + ".material", "Choose " + ", ".join(data["materials"]))
        if item["shape"]=="city":
            for k in CITY.keys() & item.keys():
                validate(item[k],CITY[k],path+"."+k)
            if CITY.keys() & item.keys() and ("count" in item or "scale" in item or f"objects.{name}.scale" in data.get("tracks",{})):
                raise Problem(path, "Use size and height for a city. Leave out count and scale, which belong to the small tile")
        for key, shapes in USED_BY.items():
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
            if isinstance(val,dict) and not name.startswith("world."):
                check_way(name, val, data, path + "[1]")
                if not time:
                    raise Problem(path + "[0]", "A way begins at the key before it, or at second 0. Give the second it arrives")
            else:
                validate(val, spec, path + "[1]")
            previous = time
    for name,(_,order) in data.get("origins",{}).items():
        item = data["objects"].get(name)
        if not item or item["shape"]!="plant": continue
        # A group repeats the whole row of its child, including gaps left by exceptions.
        sizes,part = [],written
        for word in name.split("."):
            if word.isdigit(): continue
            part = part.get("objects",{}).get(word,{})
            if copies:=part.get("copies"):
                sizes.append(math.prod(w["count"] for w in (copies if isinstance(copies,list) else [copies])))
        if all(len(ids)==size for ids,size in zip(order,sizes)): continue
        ids = [0]
        for rows,size in zip(order,sizes):
            ids = [i*size+j for i in ids for j in rows]
        data["objects"][name] = dict(item,kind=Planting(item.get("kind","oak"),ids))
    dynamics.check(data)
    moving = {k:v for k,v in data.get("tracks",{}).items() if not k.startswith("world.") and any(isinstance(x,dict) for _,x in v)}
    if moving: data = dict(data,tracks={**data["tracks"],**ways.tracks(dict(data,tracks=moving),where)})
    return data
