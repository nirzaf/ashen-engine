"""Local CLI and MCP tools share one operation table and error format."""
import argparse
import base64
from difflib import get_close_matches
from hashlib import sha256
from io import BytesIO
from itertools import groupby
import json
import linecache
import math
import os
from pathlib import Path
import re
import shlex
import stat
import sys
import tempfile
from contextlib import redirect_stdout
import traceback

from PIL import Image
from frame_rates import STUDIO_FPS
from .ask import HELPERS, ask, books, field, library, named_cut, preset, preset_index, search, method, methods, missing, names, nearest, props, recipe, shot, unavailable
from .audio import soundtrack
from . import film as films, point, sound
from .crew import command
from .direct import Script
from .listen import HOW, heard, send, unsaid
from .live import RAN, Live
from .machine import Machine
from .matter import guessed
from .once import fresh
from .notice import look, seen
from .quality import PRESETS, CODECS, OPTIONS, feature_report
from .render import ROOT, TAKES, SIZE, DEFAULT_SIZE, dimensions, render
from .scene import Shot, framing, reframe
from .schema import SCENE, SHAPES, OBJECT, WAY, PERSON, PERFORMANCE, POINT, Problem, moving, published, array, choice, number, record, validate
from .update import LIMIT, SCENE_INPUT, again, changed, notice, use

STORE = TAKES/"scenes"
ENGINE = [Path(k).resolve() for k in (*(ROOT/k for k in ("mac", "linux", "gpu", "Ashen Core", "Ashen Bridge")), sys.prefix, sys.base_prefix)]
REVISION = r"^[a-f0-9]{20}$"
SECOND = r"^(\d+(\.\d*)?|\.\d+)$"
TIMED = ("cuts", "speech", "pushes")                # lists of {"at": second}
BUILTINS = ("start","halo","person","crowd","arrival","pickup","windwalk","dialogue","keyfall","shallows","glass","reverse","daybreak","flight","beacon","metropolis","growth")
SECTIONS = {"person":PERSON, "scene":SCENE,
            "camera":SCENE["properties"]["camera"], "light":SCENE["properties"]["light"],
            "lamp":SCENE["properties"]["lamps"]["additionalProperties"],
            "material":SCENE["properties"]["materials"]["additionalProperties"],
            "object":SCENE["properties"]["objects"]["additionalProperties"],
            "way":WAY, "filmed":films.FILM, "shot":films.SHOT}
SOURCE = {"scene": {"anyOf": [{"type":"string"}, {"type":"object"}], "description": "Scene object, saved revision or "+", ".join(BUILTINS)},
          "patch": {"type": "object", "description": "Optional recursive edit. null deletes a field. Lists are replaced whole, except that keys of a track change by their second: {\"tracks\": {\"camera.eye\": {\"2\": [1,-8,3], \"4\": null}}}."}}
TIME = {"at": number(0, 3600)}
TIMES = {"at": {"anyOf":[number(0, 3600), array(number(0, 3600), 1, 12)],
                "description":"A second, or a list of up to 12, such as [0.5, 2, 3.25], for a still of each and one labelled sheet of all of them. On the command line 0.5,2,3.25."}}
QUALITY = {"size": SIZE, **OPTIONS}
SOUND_FLAGS = {"cue": {"example":"--cue .3:whoosh", "about":"Repeat SECONDS:EFFECT[:GAIN]. List effects with agent capabilities."},
               "mix": {"example":"--mix @examples/dialogue.mix.json", "about":"Sound settings as JSON or @FILE. Direct flags win. See SOUND.md."},
               "clip": {"example":"--clip 0:voice.wav", "about":"Repeat SECONDS:LOCAL_AUDIO_FILE to mix recordings."}}
FPS = {"fps": {"type":"integer", "enum":list(STUDIO_FPS), "default":60,
               "description":"Output frames per second. Sets shutter timing on boards and previews. 120 samples motion twice as often as 60 at the same duration."}}
ACTIONS = {
    "capabilities": ("Check the local rendering device and supported settings.", {}),
    "guide": ("Get a compact authoring guide and a minimal editable scene, or an answer to a question with ask.",
              {"ask":{"type":"string","maxLength":400,"description":"What you want to know, in plain words, such as: how do I make letters glow. A name such as s.text, render quality or camera.focus gives exactly that."}}),
    "schema": ("Read full scene JSON Schema and animation target names.", {}),
    "read": ("Read a scene or revision as JSON.", {}),
    "validate": ("Check structure, camera paths, material references and geometry budget, and look through the shot for what a viewer would notice.", {}),
    "edit": ("Save an immutable scene revision. Use patch to change only selected fields.", {"dry_run":OPTIONS["dry_run"]}),
    "inspect": ("See the shot without rendering. framing has projected bounds, with joints, foot contacts and active grasps of people. seen has how much of each object shows at this time and what hides it. found says what a viewer would notice over the whole shot, such as a face behind a pillar, a cut-off head or feet above the floor, and what to do. "+point.__doc__, {**TIME, "size": SIZE, **POINT}),
    "frame": ("Save a static camera. Use an object ID or a part of somebody, such as hero.head, eyes, chest, pelvis, left_hand or left_foot, or a limb such as dragon.tail. Keeps named focus and breathing, replacing camera tracks in the new revision.",
              {**TIME, "subject": {"type": "string"}, "fill": number(.05, 1), "dry_run":OPTIONS["dry_run"]}),
    "preview": ("Render one still, or one of each second in at with a sheet of all of them. Default 1280x720. FPS sets shutter timing. found says what a viewer would notice over the whole shot. With dry_run it draws nothing and counts what stands there.", {**TIMES, **QUALITY, **FPS}),
    "board": ("Render a six-frame contact sheet in time order. found says what a viewer would notice over the whole shot. Default draft.", {**FPS, **QUALITY}),
    "render": ("Export a movie. Add soundtrack=auto for music and cut detection. Defaults to full HD 60, silent but for wind and rain outdoors.",
               {**QUALITY, **FPS, **sound.OPTIONS, "codec": choice(*CODECS),
                "timings":{"type":"boolean","description":"Say which second of the shot took longest to draw. The receipt has every second."},
                "impacts":{"type":"boolean","description":'Hear blows, dropped props and broken or built pieces land. In Python use s.floor() then s.add("key", pos=(0,0,1), drop={"support":"floor"}).'},
                "reuse":{"type":"boolean","default":True,"description":"Reuse static geometry and shadows across camera samples."},
                "footsteps":{"type":"boolean","description":'Hear the steps of people, figures and sculptures. In Python start with s.person(motion="walk").'}}),
    "bring": ("Bring in a 3D model or a whole scene of another program (.glb, .gltf, .fbx, .usd, .obj, .stl, .ply or any kind Ashen was taught) with its pictures, bones and clips, or what was changed in a scene that Ashen sent out, or turn a picture into a place a camera flies through with everyone in it alive, or a picture of one figure on a plain backdrop into a figure that walks and waves. Pictures of one person or character from several sides become a figure that matches them all: on the command line pass their folder, with every file named by its side, such as front-0.jpg, right-90.jpg and back-180.jpg. A folder whose names say no sides becomes a film, unless kind is person. Pass the file, then run the `next` it answers with until ready is true. Every answer has the same fields.",
              {"picture":{"type":"string","description":"Path of a PNG, JPEG or WebP, on the command line also of a folder of them, or the name of a figure or place already brought in."},
               "model":{"type":"string","description":"Path of a .glb, .gltf, .fbx, .usd, .obj, .stl or .ply file or of any other kind, or the name of a model already brought in. For a kind Ashen does not know yet the answer says how to teach it."},
               "set":{"type":"object","description":"For a picture: parts to correct, such as {\"right_arm\": [[x,y],[x,y],[x,y]]} in pixels, null removes a part. For a folder of pictures: the side each one shows, in degrees, such as {\"back.jpg\": 180}, null leaves one out, and in \"worn\" the things it carries, such as {\"worn\": [{\"name\": \"pouch\", \"deep\": 3, \"faces\": 90, \"seen\": {\"right-90.jpg\": [[x,y],[x,y],[x,y],[x,y]]}}]}, the corners of each face in pixels. For a model: {\"turn\": [90,0,0]}, {\"materials\": {\"Body\": {\"base\": \"skin.png\", \"roughness\": 0.4}}} or {\"keep_origin\": true}."},
               "kind":{**choice("person","animal","thing","place","model","scene"),"description":"What a picture shows, when Ashen takes it for something else. person makes a figure of a folder whose file names say no sides. scene takes a file with a whole world as a scene of its own, with its things, lights, cameras and motion, and model takes it as one thing."}, "height":{**number(.01,100),"description":"How tall it is, in metres."},
               "near":{"anyOf":[{"type":"string"},array(number(-1e5,1e5),3,4)],"description":"A closer look. At a place, with a fine ruler: one of its things by name, or [x, y, width] in pixels of the picture. At a figure from several pictures, laid over them: a part of the body such as face or left hand, a picture by name, or both, such as \"front-0 face\", or everything for each part of the body beside each picture that shows it, the least alike first."}}),
    "sculpt": ("Sculpt anything, from a shoe to a dragon to a person. Pass a name, then follow `do` and `next` until ready is true. Every answer has the same fields.",
               {"sculpture":{"type":"string","description":"A name for it, such as dragon. The same name takes it further."},
                "set":{"type":"object","description":"Parts to add or change, each an object of settings and named strokes, such as {\"body\": {\"color\": \"#7a8f5a\", \"tail\": {\"add\": \"limb\", \"path\": [[0,8,12,4],[0,30,8,1]]}}}. Centimetres. null removes."},
                "start":{"type":"string","description":"person, blank, or a finished sculpture to copy: man, amara, mei, sofia, marcus and rafael are dressed people, and traveler wears a jacket and boots."}, "near":{"anyOf":[{"type":"string"},array(number(-1e5,1e5),4,4)],"description":"Look closer: a part, face, or [x, y, z, width] in centimetres. words answers with the list of words again, which comes with the first answer only."},
                "move":{**OBJECT["do"],"description":"See it do a move, such as walk or wave. `can` in the answer lists what it can do."}}),
    "export": ("Take a sculpture, a figure from pictures, a model or a scene out of Ashen as a file other programs open, with its colors, bones and moves. .glb for Blender, game engines and the web, .stl for 3D printing, .obj and .ply for older programs, .usdz for iPhone and Quick Look. Answers with the file and what could not come along.",
               {"name":{"anyOf":[{"type":"string"},{"type":"object"}],"description":"The name of a sculpture, figure, model or built-in scene, a saved scene revision, or a scene object."},
                "format":{"type":"string","pattern":r"^\.?[A-Za-z0-9_]{1,12}$","default":"glb","description":"glb, usdz, obj, stl, ply, or any other kind of file. For one Ashen does not know yet the answer says how to teach it."},
                "sound":{"type":"string","description":"The sound that goes along with a scene: a take that has it, on the command line also a movie or a sound file."},
                "triangles":{"type":"integer","minimum":500,"maximum":20000000,"description":"About how many triangles it may have. Without it, a sculpture gets 100,000, and as many again for hair."},
                "full":{"type":"boolean","description":"Every triangle and every hair strand. For a person that is about 400 MB and two minutes."},
                "move":{"type":"string","description":"The clip a .usdz plays, such as wave. Default walk. An .stl, .obj or .ply stands as halfway through it. A .glb holds all of them."},
                "kind":{**choice("sculpture","figure","model","scene"),"description":"Which one, when two things here share a name."}}),
    "link": ("Work on a scene in Ashen and in another program at once, such as Blender, Godot, Unity or Unreal. What is moved, turned, resized, tinted, added or taken away on one side changes on the other, and Ashen's picture shows in the other program. Pass a scene to start, then the name it answers with. Answers with what changed on each side.",
             {"link":{"anyOf":[{"type":"string"},{"type":"object"}],"description":"A scene to start with, or the name of a link that is there."},
              "set":{"type":"object","description":"What to change in the scene, as a merge patch. In start try {\"objects\": {\"orb\": {\"position\": [1,0,1.35]}}}."},
              "wait":{**number(0,3600),"description":"Seconds to wait for a change on another side."}}),
    "film": ("Make a whole film from a folder of pictures or from a list of shots. Pass the folder of pictures, or a name, then follow `do` and `next` until ready is true. It draws a small version, watches it, says what a person would notice, and draws the full size when asked. Only what changed is drawn again.",
             {"film":{"type":"string","description":"A name for it, such as harbor. The same name takes it further. It lives in takes/films/NAME. On the command line also a folder of pictures, which become a film with every picture alive, or a folder with a film.json."},
              "set":{"type":"object","description":"Start with {\"shots\":[{\"name\":\"open\",\"scene\":\"halo\",\"seconds\":3}]}. Shorten it by name with {\"shots\":{\"open\":{\"seconds\":2}}}. A list replaces the list. null removes a field. `agent describe filmed` lists all."},
              "final":{"type":"boolean","description":"Draw the full size, add the sound and make a smaller copy for a phone."},
              "near":{"anyOf":[{"type":"string"},number(0,36000)],"description":"Look closer: a shot by name, or a second of the film."},
              "wait":{**number(0,3600),"description":"Seconds to wait for it before answering. It goes on drawing either way."},
              "stop":{"type":"boolean","description":"Stop drawing. Finished pieces are kept."}}),
    "watch": ("Watch any movie from start to end. Answers with one picture of the whole film and a list of what a person would notice: jumps, flicker, black or still stretches, sound that clips, misses its mark or drowns. With beside, at, crop or span it shows only that part.",
              {"movie":{"type":"string","description":"A take ID, a film by name, or on the command line the path of a movie."},
               "near":{"anyOf":[{"type":"string","pattern":SECOND},number(0,36000)],"description":"A second of the movie to look at closely, such as 35.9, nine frames in a row."},
               "beside":{"type":"string","description":"An earlier version, named the same way as movie. Shows the same moments of both side by side."},
               "at":{"anyOf":[number(0,36000),array(number(0,36000),1,12)], "description":"Which moments, up to 12 seconds such as [0.5, 2]. Default six, evenly spaced."},
               "crop":{**array(number(0,65536,"integer"),4,4), "description":"A detail at full size: left, top, width and height in pixels of the movie."},
               "span":{**array(number(0,36000),2,2), "description":"Start and length in seconds, up to 12 s, of a short copy with its sound."}}),
    "score": ("Score a previous movie by take ID without redrawing. Existing sound is mixed unless replace_audio=true.",
              {"take":sound.TAKE, **sound.OPTIONS, "replace_audio":{"type":"boolean"}, "keep_sound":{**sound.TAKE, "description":"Put the sound of this earlier take, exactly as it is, on a new picture of the same length."}, "dry_run":OPTIONS["dry_run"]}),
    "sound": ("Create a stereo WAV. Pass seconds and a soundtrack, musical parts or timed effects.",
              {"seconds":number(.01,3600), **sound.OPTIONS, "dry_run":OPTIONS["dry_run"]}),
}
PLACE = "Building or drawing a figure from pictures needs OpenGL on Linux or a Mac."
IMPORT = ("Bring in a model, a scene or a picture. One figure on a plain backdrop becomes a figure that walks and waves. Use agent bring PICTURE --kind place for a place or agent film FOLDER for a sequence of pictures. A figure from several sides needs a Mac.", {
    **ACTIONS["bring"][1],
    "picture":{"type":"string","description":"A picture or the name of a saved figure or place."},
    "set":{"type":"object","description":"Change a model or a place, or put the joints of a figure right, such as {\"right_arm\": [[x,y],[x,y],[x,y]]} in pixels of the picture."},
    "near":{"anyOf":ACTIONS["bring"][1]["near"]["anyOf"],"description":"A name or [x, y, width] in pixels of the picture."},
    "kind":choice("person","animal","thing","place","model","scene")})

GUIDE = {
    "examples":list(BUILTINS),
    "discover":"Try describe object bottle for a scene in both languages, s.floor for a call, or camera.focus for one field. Separate names with commas.",
    "direct":"Try reverse for cuts and a focus pull, windwalk for terrain, dialogue for speech, keyfall with impacts=true, shallows for wind and water, glass for clear glass and metal.",
    "call": "No plugin required. Run ./run.sh agent describe for actions, describe preview for its schema. Pipe one JSON object to ./run.sh agent call, e.g. {\"action\":\"preview\",\"scene\":\"start\"}.",
    "loop": "capabilities, preview, patch by revision, board, render. Pass quality on each call. File paths are local. read returns editable JSON.",
    "units": "Metres, Z up. XYZ rotation in degrees. Vertical FOV. Seconds. Linear RGB light. Materials take a hex color, made or both. Try describe made.",
    "shapes": "Unit radius sphere/ring, unit box/cylinder based at Z=0, terrain, city, building, car, sparks, person, crowd, mug, carrier, key, bottle, pool, spray, reeds, smoke, dust. Shape model draws a model file brought in with bring. Shape place draws a picture turned into a place. Shape text stands solid letters in any font, shape picture shows a PNG or JPEG as a print or a screen. Use agent describe object city, object text and object picture.",
    "model": "To use a model made elsewhere run bring with its .glb, .gltf, .fbx, .usd, .obj, .stl or .ply file. It finds the pictures and answers with the clips it can play. In a scene use shape model with model and clip. See MODELS.md.",
    "picture": "To bring a drawing or photo to life use bring with its path, look at the sheet, then follow next until ready is true. A whole scene becomes a place to fly through, try bring citadel. One figure on a plain backdrop becomes a figure that walks, try bring fox. In a scene use shape place, or shape figure with do. See PICTURES.md.",
    "sculpture": "To make a person, a creature or any object from scratch use sculpt with a name, and start person for a woman, start man for a man, or start traveler for one in a jacket and boots. Look at the sheet, send set until it looks right. To make it look like a picture send set {\"match\": {\"face\": {\"picture\": \"face.jpg\"}}}, or body with a picture of the whole figure, and follow do. Try sculpt dragon. In a scene use shape sculpture. See SCULPTING.md.",
    "connect": "To work with Blender, Godot or any other program: export SCENE writes a whole scene, bring FILE takes home what was changed in it or a world made elsewhere, link SCENE keeps both programs in step. A kind of file Ashen does not know is taught once, just run bring or export and follow do. See CONNECT.md.",
    "export": "To open something from here in Blender, a game engine, a web page or on an iPhone use export with its name and format glb, usdz, obj, stl or ply. It takes colors, bones and moves along and says what stays. bring takes it home again. See MODELS.md and CONNECT.md.",
    "grasp": "Try pickup. Animate the prop and set person.grasp with prop, start, end and left or right handle coordinates. Inspect framing.hero.grasps during the hold for held and error_m.",
    "crowd": "Try crowd for 400 walkers. Space people in area, along a path or at places. Look at crowd.12. See describe crowd.",
    "person": "Try arrival for a walk, turn, sit and stand. Validate routes for duration and end pose. Render with footsteps=true for contact sounds. Inspect person for gait, soles and fingertips. Try left_fingers and left_palm, frame hero.left_hand. Use agent describe person for ranges. See CHARACTERS.md.",
    "example": {"tool":"ashen_preview","arguments":{"scene":"halo","quality":"cinema","at":1.5}},
    "animate": {"tracks": {"camera.eye": [[0,[1,-8,3]], [4,[-2,-5,1]]]}},
    "ways": "A key can say how it gets there. Orbit: {\"camera.eye\": [[8,{\"around\":[0,0,1]}]]}. Go with something: {\"camera.target\": [[8,{\"follow\":\"hero\"}]]}. Fly a path: [6,{\"along\":[[4,0,1],[4,9,2]],\"curve\":true}]. See describe way.",
    "copies": "Say a thing once: \"copies\": {\"count\":7,\"step\":[0,3.4,0]} for a row, around for a ring, along for a path, a list for a grid. A group is an object with objects in it. \"except\": {\"3\": {\"material\":\"red\"}} changes one copy, a track objects.NAME.3.position moves it. See describe object copies.",
    "patch": {"objects": {"orb": {"position": [0,0,1.5]}}, "tracks": {"camera.eye": [[0,[1,-7,2.1]], [4,[-2,-5,2]]]}},
    "bounds": "Boxes are normalized left/top/right/bottom, 0..1 is on screen. inspect also gives seen, how much of each object shows and what hides it. validate, inspect, preview and board answer with found when a viewer would notice something, such as a hidden face. No found means nothing stood out.",
    "quality": "Sizes draft, hd, full or 4k. Film is the default at every size, for boards and previews too. Standard is the faster single pass. Quick for MetalFX ray drafts, cinema for native GI + HDR (4 subframes), master for 8, photo for close shots that should look like a photograph, where all light follows real paths. Set dry_run=true to plan. On preview and board it also builds the moments, so an error shows without a picture.",
    "geometry": "Automatic smooth curves and bevels on Studio primitives. Choose geometry=original for facets. Check receipt.geometry for refinement and budget limits.",
    "sound": "Use soundtrack=auto on render or ashen_score with the returned take. Use ashen_sound for WAV. Try cues=[{\"at\":1.2,\"kind\":\"reveal\"}] or parts=[{\"voice\":\"strings\",\"notes\":\"D3+A3:2 - Bb3\"}]. Discover names with capabilities. See SOUND.md.",
    "movie": "For more than one shot use film with a name. Try film lightkeeper for a finished example. List the shots with set, look at the sheet, follow next until ready is true, then run it with final. It draws, scores, joins, watches and shrinks by itself. See FILMS.md.",
    "motion": "180 degree shutter. With light.time, Metal Film gathers nearby frames within the cut. For product shots try aperture=4 mm, focus defaults to the camera target. Use shutter=0 for frozen motion. See STUDIO.md.",
    "titles": "Words on the picture: titles in a film or s.title in a Python shot. Letters that stand in the scene: shape text. See FILMS.md.",
    "light": "Try light:{time:17.5} or s.light(time=17.5). Sunrise 6, noon 12, sunset 18. Give lamps beside light. Add to for a tube or aim and spread for a spot. For more than 64 use daylight in Film on a ray tracing Mac. show adds the bulb. light.air is dust that shows the beams. See STUDIO.md.",
    "listen": HOW,
    "custom": "For original Python geometry and Metal use ./run.sh shot FILE.py locally. See AGENTS.md.",
}


def reject_duplicates(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise Problem(key, "Duplicate JSON key")
        result[key] = value
    return result


def decimal(text):
    value = float(text)
    if not math.isfinite(value):
        raise Problem("$", f"Invalid JSON number {text[:40]}")
    return value


def decode(text):
    if len(text) > LIMIT:
        raise Problem("$", "Maximum document size is 1 MiB")
    return json.loads(text, object_pairs_hook=reject_duplicates, parse_constant=decimal, parse_float=decimal)


def digest(data):
    return sha256(json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()[:20]


def local_store():
    if TAKES.is_symlink() or STORE.is_symlink():
        raise Problem("scene", "Use a local, unlinked takes/scenes directory")
    STORE.mkdir(exist_ok=True)


def load(value):
    if isinstance(value, dict):
        return value
    if value in BUILTINS:
        return decode((ROOT/"examples"/(value+".json")).read_bytes())
    if not isinstance(value, str) or not re.fullmatch(REVISION, value):
        raise Problem("scene", "Pass a scene object, revision or "+", ".join(BUILTINS))
    local_store()
    path = STORE/(value+".json")
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 2*LIMIT:
        raise Problem("scene", "Revision unavailable. Use read start to get a new scene")
    data = decode(path.read_bytes())
    if digest(data) != value:
        raise Problem("scene", "Revision changed on disk. Import the edited JSON as a new scene")
    return data


def save(data):
    local_store()
    rev = digest(data)
    target = STORE/(rev+".json")
    content = json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
    if len(content) > LIMIT:
        raise Problem("scene", "Reduce scene size to 1 MiB")
    with tempfile.TemporaryDirectory(dir=STORE) as tmp:
        new = Path(tmp)/"scene.json"
        new.write_bytes(content)
        try:
            os.link(new, target)
        except FileExistsError:
            load(rev)
    return rev


def new_files(data, old, path, what):
    """File names the request adds, including those inside groups and copies."""
    def named(item, where):
        if isinstance(item, dict):
            if isinstance(item.get(what), str):
                yield f"{where}.{what}", item[what]
            for key, inner in item.items():
                yield from named(inner, f"{where}.{key}")
        elif isinstance(item,list):
            for i,inner in enumerate(item): yield from named(inner,f"{where}.{i}")
    known = {name for _, name in named(old, "")}
    for where, name in named(data, path):
        if what == "piece" and not any(c in name for c in "/.\\"): continue
        if name not in known:
            yield where, name


def own_pictures(data, old, path="$"):
    """Data from the wire does not choose which files of this Mac are read. A scene saved here, `old`, already has."""
    for where, _ in new_files(data, old, path, "piece"):
        raise Problem(where,"Add pictures on the command line with ./run.sh agent edit, then use the revision it returns")
    things = data.get("objects") if isinstance(data, dict) else None
    from .models import LOCAL_IMPORT, NAME
    for where, model in new_files(things, old, path+".objects", "model") if LOCAL_IMPORT else ():
        if not re.fullmatch(NAME, model):
            raise Problem(where, "Import files with ./run.sh agent bring, then use the saved model name")
    for where, _ in new_files(things, old, path+".objects", "picture"):
        raise Problem(where, "Add pictures on the command line with ./run.sh agent edit, then use the revision it returns")


def second(key):
    return float(key) if re.fullmatch(SECOND, key) else None


def by_time(keys, patch, path):
    """Change single entries of a list that runs in time, each [second, value] or {"at": second}, by their second."""
    out = {}
    for k in keys:
        out.setdefault(k[0] if isinstance(k, list) else k["at"], []).append(k)
    for key, val in patch.items():
        at = second(key)
        matches = [t for t in out if abs(t-at) < 1e-6]
        if sum(len(out[t]) for t in matches) > 1:
            raise Problem(f"{path}.{key}", "Several entries at this second. Give the whole list to change them")
        if matches: at = matches[0]
        old = out[at][0] if matches else None
        if val is None:
            if not matches:
                raise Problem(f"{path}.{key}", "Nothing at this second. "+("There is "+", ".join(f"{t:g}" for t in sorted(out)) if out else "The list is empty"))
            del out[at]
        elif keys and isinstance(keys[0], list):
            old = old[1] if matches else None
            kinds = [{"along", "around", "follow"} & v.keys() if isinstance(v, dict) else set() for v in (old, val)]
            out[at] = [[at, merge(None if kinds[1]-kinds[0] else old, val, f"{path}.{key}")]]          # another way takes the place of the one before
        else:
            if not isinstance(val, dict):
                hint = ' Try '+json.dumps({"cuts": {key: {"view": "camera"}}}) if path.endswith(".cuts") else ""
                raise Problem(f"{path}.{key}", "Give an object or null."+hint)
            out[at] = [{"at": at, **merge(old, val, f"{path}.{key}")}]
    return [item for t in sorted(out) for item in out[t]]


def merge(data, patch, path="$"):
    if not isinstance(patch, dict):
        return patch
    if patch and all(second(key) is not None for key in patch) and (data is None and path.split(".")[-1] in TIMED or isinstance(data, list) and data and all(
            isinstance(k, list) and len(k) == 2 and type(k[0]) in (int, float) or isinstance(k, dict) and "at" in k for k in data)):
        return by_time(data or [], patch, path)
    updated = dict(data) if isinstance(data, dict) else {}
    for key, val in patch.items():
        if val is None:
            updated.pop(key, None)
        else:
            new = merge(updated.get(key), val, f"{path}.{key}")
            if new == [] and new != val:                                  # the last key went, and the track or the cuts with it
                updated.pop(key, None)
            else:
                updated[key] = new
    return updated


def inputs(action, script=False, local=False, *, backend=None):
    if action == "guide":
        return record(ACTIONS[action][1])
    if action in ("schema", "capabilities"):
        return record({})
    standalone = action in ("score","sound","bring","sculpt","export","link","film","watch")
    fields = {**({} if script or standalone else SOURCE), **offered(backend).get(action,ACTIONS[action])[1]}
    if action in DEFAULT_SIZE: fields["size"] = dict(SIZE,default=DEFAULT_SIZE[action])
    if backend and action in ("preview", "board", "render"):
        fields = {k: v for k, v in fields.items() if k not in OPTIONS}
        fields.update(backend.options)
        if action == "render":
            fields["codec"] = choice(*backend.codecs)
            fields.update(getattr(backend, "export_options", {}))
            if local and not script:
                fields["resume"] = {"type":"boolean", "description":"Keep lossless frames until a successful export"}
            fields.pop("timings", None)
    if local and action == "link": fields["live"] = {"type": "boolean"}
    if local and action in ("score","sound","render"):
        fields.update(sound.LOCAL)
    if local and action == "score": fields["keep_sound"] = {"type": "string"}
    required = [] if script or standalone else ["scene"]
    if action == "inspect":
        view = {**TIME, "size": SIZE}
        if script: return record(view)
        take = {**record({**TIME, **POINT}, "take", "spot"), "not": {"required": ["to", "area"]}}
        return dict(record(fields), oneOf=[take, record({**SOURCE, **view}, "scene")])
    if action=="sound":
        required = ["seconds"]
    elif action in ("sculpt","export","link","film","watch"):
        required = [{"sculpt":"sculpture","export":"name","link":"link","film":"film","watch":"movie"}[action]]
    elif action=="score" and not local:
        required = ["take"]
    if action == "frame":
        required.append("subject")
    spec = record(fields, *required)
    if "paths" in fields:
        spec["dependentSchemas"] = {"paths": {
            "properties": {"lighting": choice("paths")},
            "anyOf": [{"required": ["lighting"]}, {"required": ["quality"], "properties": {"quality": choice("photo")}}]}}
    return spec


def run(action, params, *args, **how):
    """Do one action, let anyone who watches know when it is a long one, and bring along what they said."""
    with use(), command(), Machine() as machine:
        fresh()
        guessed.clear()
        result = watched(action, params, *args, **how)
        if isinstance(result, dict) and guessed:
            result["stood_in"] = [f'No row is called "{word}", so it is drawn as {near}. To change it give made={{"like":"{near}","color":"#8a6f52","roughness":0.6}}, or another row from describe made.' for word,near in guessed.items()]
        if isinstance(result, dict) and action not in ("guide", "schema", "capabilities", "film"):       # a film is drawn by a process of its own
            result.setdefault("machine", machine.told())
    if isinstance(result, dict) and (said := heard(local=how.get("local", False))):
        result["person_watching"] = said
    if isinstance(result, dict) and not how.get("backend") and (said or action == "capabilities"):
        result["listen"] = HOW
    if isinstance(result, dict) and (action == "capabilities" or action in ("render", "film") and ("file" in result or "movie" in result)) and (out := notice()):
        result["update"] = out
    return result


def watched(action, params, *args, **how):
    if args and args[0] or how.get("script"):                               # what a shot reads beside itself comes along with its take
        from .reel import Home
        with Home(): return act(action, params, *args, **how)
    if action not in ("sculpt", "bring", "watch") or not isinstance(params, dict):
        return act(action, params, *args, **how)
    what = next((params[k] for k in ("sculpture", "model", "picture", "movie") if isinstance(params.get(k), str)), None)
    with Live(doing=action, name=what and Path(what).stem):
        return act(action, params, *args, **how)


def streets(scene):
    out = {"cities":{key:town.plan() for key,town in scene.towns.items()}} if hasattr(scene,"towns") else {}
    if getattr(scene,"outdoors",False): out["world"] = scene.world
    return out


def model_file(what):
    from . import blender, into
    end = Path(what).suffix.lower()
    return end in into.kinds() or end in blender.READS


def connect_first(what):
    """Whether this is a file that is no picture, so another program made it."""
    path = Path(what).expanduser(); end = path.suffix.lower()
    if not path.is_file() or end in (".png", ".jpg", ".jpeg", ".webp"): return False
    if model_file(what): return True
    try:
        with Image.open(path): return False
    except Exception: return True


def connected(what, params, way, backend=None):
    from . import connect
    with redirect_stdout(sys.stderr): return connect.bring(what, params.get("kind"), params.get("set"), params.get("height"), way, backend)


def act(action, params, script=None, *, local=False, film=None, backend=None, way="cli", called=None):
    if script and action == "score":
        validate(params, record({"film": {"type":"string"}}, "film"), "arguments")
        original = Path(params["film"]).resolve(strict=True)
        previous = json.loads((original.parent/"receipt.json").read_bytes())
        if previous["action"] not in ("render","score") or original.name not in ("film.mp4","film.mov","scored.mp4","scored.mov"):
            raise Problem("film", "Choose the movie from a completed shot render")
        score = Script(script)
        if score.soundtrack:
            opts = sound.defaults(score.soundtrack)
            return sound.create(TAKES,"score",dict(opts,replace_audio=True),film=original)
        if not callable(score.score):
            raise Problem("score", "Define score(t) in the shot file")
        folder = Path(tempfile.mkdtemp(prefix="score-", dir=TAKES))
        dest = folder/("scored"+original.suffix)
        with redirect_stdout(sys.stderr), Machine() as machine:
            soundtrack(score.score, original, dest, previous["seconds"])
        (folder/"shot.py").write_bytes(score.text)
        receipt = folder/"receipt.json"
        picture = {k:v for k,v in previous.items() if k not in ("sound", "sound_from")}
        if "plan" in picture:
            picture["plan"] = {k:v for k,v in picture["plan"].items() if k not in ("sound", "impact_cues", "footsteps")}
        if "options" in picture:
            audio = {*sound.OPTIONS, *sound.LOCAL, "impacts", "footsteps"}
            picture["options"] = {k:v for k,v in picture["options"].items() if k not in audio}
        report = {**picture, "action":"score", "take":folder.name, "source_film":str(original), "machine":machine.told(), "audio":"AAC stereo 48 kHz", "sound":"Python score(t)",
                  "score_sha256":sha256(score.text).hexdigest(), "file":str(dest), "receipt":str(receipt)}
        receipt.write_text(json.dumps(report, indent=2)+"\n")
        return {k:report[k] for k in ("action","take","file","seconds","audio","machine","receipt")}
    if action not in ACTIONS:
        raise Problem("action", "Choose " + ", ".join(ACTIONS))
    validate(params, inputs(action, script is not None, local, backend=backend), "arguments")
    if action == "inspect" and not script and "take" in params:
        if not local and not re.fullmatch(r"[\w-]+",params["take"]):
            raise Problem("take","Use a take ID or film name")
        return point.point(**params, local=local)
    if action in ("score","sound"):
        if action=="score" and not film and not params.get("take"):
            raise Problem("film","Pass a movie path or the take ID returned by render")
        if "keep_sound" in params:
            if params.keys()-{"take","keep_sound"}: raise Problem("keep_sound","The earlier sound stays as it is, so leave the other sound settings out")
            return sound.keep(TAKES, Path(film).expanduser().resolve(strict=True) if film else sound.from_take(TAKES, params["take"]), films.called(params["keep_sound"], local))
        return sound.create(TAKES,action,params,film=film)
    if action == "bring":
        what = params.get("model") or params.get("picture")
        if backend:
            figures = getattr(backend, "supports_figures", False)
            if not (figures or getattr(backend, "models", False)):
                raise Problem("action", "This backend does not draw imported models or pictures")
            from . import models
            model = what and (what.lower().endswith(models.KINDS) or what in models.names() or not local and model_file(what))
            if local and what and not model and connect_first(what): return connected(what, params, way, backend)
            if model and local and (params.get("kind") == "scene" or not params.get("kind") and what not in models.names()) and Path(what).expanduser().is_file() and (came := connected(what, params, way, backend)): return came
            if not model and not (what and getattr(backend, "places", False) and "model" not in params):
                raise Problem("model", "Give a supported 3D model file or a saved model name"+(". A picture goes in as picture" if getattr(backend, "places", False) else ". Pictures become figures and places with OpenGL on Linux or on a Mac"))
            if model and not local and (not re.fullmatch(models.NAME, what) or params.get("set") or params.get("height")):
                raise Problem("model", "Import or change files with ./run.sh agent bring, then use the saved model name")
        elif what and Path(what).expanduser().is_dir():
            from . import sides
            folder = Path(what).expanduser()
            if params.get("kind") == "person" or sides.called(folder, existing=True) or not (folder/"film.json").is_file() and sides.given(folder):
                from .figures import advance
                return advance(what, params.get("set"), None, params.get("height"), way, params.get("near"))
            if way == "cli":
                from . import live
                what = what if "/" in what else "./"+what
                try:
                    with live.looking(): return films.advance(what, way=way)       # whoever brings pictures has not asked to run anything
                except (live.NotAsked, Problem) as wrong:          # the film may say it in its own words
                    if live.NEW not in str(wrong): raise
                    raise Problem("picture", f"This folder holds a film with Python in it that has {live.NEW} since it came here or changed. Read the Python first, then draw the film with ./run.sh agent film {shlex.quote(what)}") from None
        if not what: raise Problem("picture", "Pass a picture, a model file such as robot.glb, or the name of one that is here")
        from . import models
        if not backend and what not in models.names() and (what.lower().endswith(models.KINDS) and Path(what).expanduser().is_file() or connect_first(what)): return connected(what, params, way)
        if "model" in params or what.lower().endswith(models.KINDS) or what in models.names():
            if params.get("kind") not in (None, "model"): raise Problem("kind", "This is a model. Leave kind out")
            return models.advance(what, params.get("set"), params.get("height"), way)
        from .figures import advance
        return advance(params["picture"], params.get("set"), params.get("kind"), params.get("height"), way, params.get("near"))
    if action == "sculpt":
        if backend and not getattr(backend, "sculptures", False): raise Problem("action", "Sculpt on a Mac or with the Linux OpenGL launcher. This backend does not draw sculptures")
        from .sculpture import advance
        return advance(params["sculpture"], params.get("set"), params.get("start"), params.get("near"), params.get("move"), way)
    if action == "export":
        from .export import export
        with redirect_stdout(sys.stderr): return export(params["name"], **{k: v for k, v in params.items() if k != "name"}, way=way)
    if action == "link":
        from .link import link
        return link(params["link"], params.get("set"), params.get("wait"), params.get("live", False), way)
    if action == "film":
        if backend and not backend.films: raise Problem("action", "Make films on a Mac or with the Linux OpenGL launcher. This backend draws single shots")
        return films.advance(params["film"], params.get("set"), params.get("final", False), params.get("near"), params.get("wait"), params.get("stop", False), way)
    if action == "watch":
        return films.look(params["movie"], way=way, **{k: v for k, v in params.items() if k != "movie"})
    if action == "capabilities":
        caps = backend.capabilities() if backend else feature_report()
        return dict(caps, sound=sound.capabilities())
    if action == "guide" and params.get("ask"):
        return answer(params["ask"], backend=backend)
    if action == "guide":
        guide = backend.guide(GUIDE) if backend else GUIDE
        return {**guide, "scene": dict(load("start"),light=dict(time=16.5,clouds=.3,reflection_z=0))}
    if action == "schema":
        return {"schema": published(SCENE), "point": POINT, "tracks": moving()}
    args = dict(params)
    if script:
        shot = Script(script, check=action=="validate")
        rev = sha256(shot.text).hexdigest()[:20]
        if action == "validate":
            w, h = dimensions(shot.data, "draft")
            return {"seconds": shot.data["duration"], **look(shot, w/h, check=True)}
        if action == "inspect":
            at = args.get("at", 0)
            if at > shot.data["duration"]:
                raise Problem("at", "Choose a time within the shot")
            scene, camera = shot.frame(at)
            w, h = dimensions(shot.data, args.get("size", "draft"))
            flight = shot.flights.get(shot.interval(at)[1])
            return {**streets(scene), **({"flight":flight.inspect(at,camera)} if flight else {}), "focus_m":scene.focus_m, "triangles": shot.triangles, "framing": framing(shot, scene, camera, w/h),
                    "seen": seen(shot, scene, camera, w/h, at), **look(shot, w/h)}
    else:
        source = args.pop("scene")
        old = load(source)
        data = merge(old, args.pop("patch", {}))
        if not local:
            own_pictures(data, None if isinstance(source, dict) else old)
        # Canonical draw order must survive saving and loading a revision.
        if isinstance(data, dict) and isinstance(data.get("objects"), dict):
            data["objects"] = dict(sorted(data["objects"].items()))
        shot = Shot(data, defer=action in ("validate","preview","board","render"), city_pixels=180 if action=="validate" else 1080)
        shot.name = called or (source if source in BUILTINS else None)
        if action == "read":
            return {"scene": data}
        at = args.get("at", 0)
        w, h = dimensions(data, args.get("size", "draft"))
        info = {"objects": len(shot.meshes), "triangles": shot.triangles, "seconds": data["duration"]}
        if data.get("cuts"):
            info["cuts"] = data["cuts"]
        if shot.routes:
            info["routes"] = {name:dict(r.summary,cut_short=r.summary["duration_s"]>data["duration"])
                              for name,r in shot.routes.items()}
        if action == "validate":
            info["budget_triangles"] = info.pop("triangles")
            return {**info, **look(shot, w/h, check=True)}
        if action == "inspect":
            scene,camera = shot.frame(at)
            from .sculpt import triangle_count
            info["triangles"] = sum(triangle_count(o.mesh)*getattr(o,"count",1) for o in scene.objects)
            if flight := shot.flights.get(shot.interval(at)[0]):
                info["flight"] = flight.inspect(at,camera)
            return {**info,**streets(scene),"view":shot.interval(at)[0],"focus_m":scene.focus_m,
                    "framing":framing(shot,scene,camera,w/h),
                    "seen":seen(shot,scene,camera,w/h,at), **look(shot,w/h)}
        if action == "frame":
            data = reframe(shot, args["subject"], at, args.get("fill", .75), w/h)
            Shot(data)
            info.pop("cuts",None)
        rev = digest(data) if args.get("dry_run") else save(data)
        if action in ("frame", "edit"):
            if args.get("dry_run"):                                       # nothing is saved, so no ID to pass on
                return {**info, **({"camera": data["camera"]} if action == "frame" else {})}
            return {**info, "revision": rev, "file": str(STORE/(rev+".json"))}
    draw = backend.render if backend else render
    with sound.for_picture(getattr(shot,"name",None) or rev,shot.data):
        out = draw(shot, action, args, rev)
    if action in ("preview", "board") and not args.get("dry_run"):
        w, h = dimensions(shot.data, args.get("size", "draft"))
        out.update(look(shot, w/h, fps=args.get("fps", 60)))
    if action == "render" and way == "cli" and out.get("file") and not backend:
        out["next"] = f"./run.sh agent watch {shlex.quote(str(out['file']))}"
        out["several shots"] = "./run.sh agent film NAME joins them, adds sound and titles, and checks the whole"
    return out


def own(file):
    """Whether a file belongs to a shot, not to the engine or to Python."""
    return file == "<shot.py>" or os.path.isabs(file) and not any(Path(file).resolve().is_relative_to(place) for place in ENGINE)


def at_call(frame):
    """The part of a line that failed and what follows, so that of several calls on one line the right one is meant."""
    whole = linecache.getline(frame.filename, frame.lineno).encode()
    return whole[getattr(frame, "colno", None) or 0:].decode(errors="ignore")


def way_in(exc):
    """The lines of a shot and of what it imports that led to an error, as (file, line, function, code, failing part), the shot first."""
    while exc:
        lines = [(f.filename, f.lineno, f.name, f.line or "", at_call(f)) for f in traceback.extract_tb(exc.__traceback__) if own(f.filename)]
        if isinstance(exc, SyntaxError) and exc.filename and own(exc.filename):
            lines.append((exc.filename, exc.lineno, "", (exc.text or "").strip(), ""))
        if lines:
            return lines
        exc = exc.__cause__
    return []


def in_hook(message):
    """Which line of a shot's own Metal the compiler stumbled over, and where that line is written."""
    if lost := re.search(r"Core\.metal after (\w+), which (opens \d+ \{ and closes \d+)", message):
        return {"hook": lost[1], "message": f"{lost[1]} {lost[2]}, so the rest of the shader does not compile"}
    if not (found := re.search(r"^([A-Z]+):(\d+):\d+: error: .*\n(.*)", message, re.M)):
        return {}
    hook, line, code = found[1], int(found[2]), found[3].strip()
    out, places = {"hook": hook, "hook_line": line, "code": code}, []
    files = {str(f) for f in (*RAN.values(), *(getattr(m, "__file__", None) for m in list(sys.modules.values()))) if f}
    for file in sorted(f for f in files if f.endswith(".py") and own(f)):
        try:
            text = Path(file).read_text().split("\n")
        except (OSError, ValueError):
            continue
        # Code that is there twice is the one whose text begins as many lines above, beside the name of the hook.
        places += [(k >= line and hook in text[k-line], file, k) for k, one in enumerate(text, 1) if one.strip() == code]
    places = [p for p in places if p[0]] or places
    return {"file": places[0][1], "line": places[0][2], **out} if len(places) == 1 else out


def too_large(exc):
    """NumPy reports a shape for a new array, but only the allocator knows the size of a resize."""
    if hasattr(exc, "reason"): return exc.reason
    import ctypes as ct
    from ready import allocator
    from .machine import affordable, TEST_ROOM

    def amount(n):
        return f"{n/1e9:.3g} GB" if n >= 1e9 else f"{n/1e6:.3g} MB"

    left = ct.c_size_t()
    refused = allocator.ashen_refused(ct.byref(left)) if allocator else 0
    need = getattr(exc, "_total_size", None) or refused
    room = left.value if refused and need == refused else max(0, min(TEST_ROOM, affordable()))
    if need and need > room and amount(need) == amount(room):
        amount = lambda n: f"{n:,} bytes"
    what = f"This needs {amount(need)} in one piece" if need else "There isn’t enough memory for this"
    shape = " × ".join(f"{n:,}" for n in getattr(exc, "shape", ()))
    detail = f" The array has dimensions {shape}." if shape else ""
    return f"{what} and the computer has {amount(room)} free for it. Something in the request is too large.{detail}"


def failure(exc, *, checking=False):
    unsaid()
    result = {"error": type(exc).__name__, "path": getattr(exc, "path", None) or "$", "message": str(exc)[:3000]}
    if isinstance(exc, MemoryError):
        if hasattr(exc, "report"): result.update(exc.report)
        else: result.update(error="MemoryError", message=too_large(exc))
        if getattr(exc, "path", None): result["path"] = exc.path
    if isinstance(exc, (NameError, AttributeError, ImportError)):         # with what Python thinks was meant
        result["message"] = "".join(traceback.format_exception_only(exc)).partition(": ")[2].strip()[:3000] or result["message"]
    if hasattr(exc, "second"):
        result["at"] = exc.second
    if hasattr(exc, "files"):                                             # Python that waits for a yes
        result["asks"] = exc.files
    if lines := way_in(exc):
        file, line, _, code, part = lines[-1]
        result.update(file=file, line=line, **({"code": code} if code else {}))
        home = os.path.dirname(lines[0][0])
        told = [f"{os.path.relpath(f, home) if home and Path(f).is_relative_to(home) else f}:{n}{' in '+name if name else ''}: {text}" for f, n, name, text, _ in lines]
        told = [one+(f" ({n} times)" if n > 1 else "") for one, same in groupby(told) if (n := len(list(same)))]
        if len(told) > 1:
            result["chain"] = told if len(told) < 9 else [*told[:3], f"{len(told)-7} more", *told[-4:]]
        used = re.search(r"\bs\.(\w+)\(", part or code)
        if used and used[1] in methods() and isinstance(exc,(TypeError,ValueError)):
            result["use"] = {k:v for k,v in method(used[1]).items() if k in ("call","example")}
    elif isinstance(exc, RuntimeError):
        result.update(in_hook(result["message"]))
    if not checking: return result
    if hasattr(exc,"declaration"):
        result.update(file=exc.declaration[0], line=exc.declaration[1], fix="Set DURATION in seconds and quote the ASPECT name.")
    elif isinstance(exc,json.JSONDecodeError):
        result.update(line=exc.lineno, fix=f"Check JSON punctuation and quotes near column {exc.colno}.")
    elif isinstance(exc,SyntaxError):
        result["fix"] = "Check the syntax here and on the preceding line."
    elif isinstance(exc,AttributeError) and result["message"].startswith("s has no "):
        result["message"] = result["message"].partition(". Try ")[0]
        result["fix"] = "Choose an available Stage call with ./run.sh agent describe s."
    elif "use" in result:
        result["fix"] = "Match the argument names and order in use.call."
    elif "line" in result:
        result["fix"] = "Check the values on this line"+(f" at {exc.second:g} s." if hasattr(exc,"second") else ".")
    return result


def tool_result(name, args, *, backend=None):
    try:
        if not isinstance(name, str) or not name.startswith("ashen_"):
            raise Problem("name", "Use tools/list to discover Ashen tools")
        action = name[6:]
        with redirect_stdout(sys.stderr):                                 # the wire carries replies only
            result = run(action, args or {}, backend=backend, way="mcp")
        content = [{"type": "text", "text": json.dumps(result, separators=(",", ":"))}]
        shown = result.get("file" if action in ("preview", "board") else "look") if action in ("preview", "board", "bring", "sculpt", "film", "watch") else None
        if shown:
            try:
                with Image.open(shown) as im:
                    im = im.convert("RGB")
                    im.thumbnail((1200, 1600) if action in ("film", "watch") else (1280, 960))
                    buf = BytesIO()
                    im.save(buf, format="JPEG", quality=88)
                    content.append({"type": "image", "mimeType": "image/jpeg",
                                    "data": base64.b64encode(buf.getvalue()).decode()})
            except Exception:
                pass                                      # the text still gives the file and any viewer notes
        return {"content": content, "isError": False}
    except Exception as exc:
        return {"content": [{"type": "text", "text": json.dumps(failure(exc))}], "isError": True}


def serve(*, backend=None):
    """Serial MCP stdio server. Only data tools are reachable from the wire."""
    def reconnect():
        message = "Ashen could not resume after the update. Reconnect and repeat the pending request."
        print(message, file=sys.stderr)
        send(json.dumps({"jsonrpc": "2.0", "id": None, "error": {"code": -32000, "message": message}}))
        return 1

    ready, rest = False, b""
    if left := os.environ.pop("ASHEN_MCP_FD", None):
        try:
            fd = int(left)
            info = os.fstat(fd)
            if fd < 3 or not os.get_inheritable(fd) or not stat.S_ISREG(info.st_mode) or info.st_nlink:
                raise ValueError
            with os.fdopen(fd, "rb") as saved:
                ready, rest = saved.read().split(b"\n", 1)
            if ready not in (b"True", b"False"): raise ValueError
            ready = ready == b"True"
        except (OSError, ValueError, OverflowError):
            return reconnect()
    elif (old := os.environ.get("ASHEN_ASKED")) and os.path.isabs(old) and Path(old).name.startswith("ashen-"):
        # Older releases closed the file before restarting. A path alone cannot tell us who wrote it.
        return reconnect()

    def asked(rest):
        """A line at a time. The engine stays as it is until the next one is asked for."""
        while True:
            line, end, after = rest.partition(b"\n")
            if not end and (more := os.read(0, 1 << 16)):
                rest += more
                continue
            if line.strip():
                with use():
                    if changed():                                        # the server of the new engine answers from here on
                        with tempfile.TemporaryFile() as left:
                            left.write(f"{ready}\n".encode()+rest)
                            left.seek(0)
                            os.set_inheritable(left.fileno(), True)
                            os.environ["ASHEN_MCP_FD"] = str(left.fileno())
                            again(["agent", "serve"])
                    yield line
            if not end:
                return
            rest = after

    for line in asked(rest):
        reply = {"jsonrpc": "2.0", "id": None}
        try:
            request = decode(line)
            if not isinstance(request, dict) or request.get("jsonrpc") != "2.0" or not isinstance(request.get("method"), str):
                reply["error"] = {"code": -32600, "message": "Invalid request"}
            elif "id" not in request:
                if request["method"] == "notifications/initialized":
                    ready = True
                continue
            else:
                reply["id"] = request["id"]
                method = request["method"]
                params = request.get("params") or {}
                if method == "initialize":
                    asked = params.get("protocolVersion") if isinstance(params, dict) else None
                    reply["result"] = {"protocolVersion": asked if asked in ("2025-03-26", "2024-11-05") else "2025-06-18", "capabilities": {"tools": {}},
                                       "serverInfo": {"name": backend.name if backend else "ashen-metal", "version": "1.1.0"}}
                elif method == "ping":
                    reply["result"] = {}
                elif not ready:
                    reply["error"] = {"code": -32600, "message": "Initialize the session first"}
                elif method == "tools/list":
                    reply["result"] = {"tools": [{"name": "ashen_"+k, "description": v[0],
                                                  "inputSchema": inputs(k, backend=backend)} for k,v in offered(backend).items()]}
                elif method == "tools/call" and isinstance(params, dict):
                    reply["result"] = tool_result(params.get("name"), params.get("arguments", {}), backend=backend)
                else:
                    reply["error"] = {"code": -32601, "message": "Method not found"}
        except MemoryError as exc:
            problem = failure(exc)
            reply["error"] = {"code": -32000, "message": problem["message"], "data": problem}
        except Exception as exc:
            reply["error"] = {"code": -32700, "message": str(exc)[:500]}
        if send(json.dumps(reply, separators=(",", ":"))): return 1


def offered(backend):
    """The actions that work here. A backend without the Mac's renderer leaves some out."""
    if not backend: return ACTIONS
    actions = dict(ACTIONS,bring=IMPORT)
    if not getattr(backend,"models",False): actions.pop("bring")
    if not backend.films: actions.pop("film")
    if not getattr(backend,"sculptures",False): actions.pop("sculpt")
    return actions


def members(spec):
    # Groups hold scene objects. The validator checks them as it lays out the group.
    return SECTIONS["object"] if spec is OBJECT["objects"] else spec.get("additionalProperties")


def within(spec, word):
    """Follow a field through every possible row, including rows in lists."""
    if word in spec.get("properties", {}):
        yield spec, spec["properties"][word]
    elif inner := members(spec):
        yield spec, inner
    if word.isdecimal() and int(word)<len(spec.get("prefixItems",())):
        yield spec, spec["prefixItems"][int(word)]
    elif "items" in spec:
        if word.isdecimal(): yield spec, spec["items"]
        yield from within(spec["items"], word)
    for one in spec.get("anyOf", ()):
        yield from within(one, word)


def outline(spec, path):
    """One level of fields, keeping ranges and choices at the leaves."""
    fields = {}
    def shallow(q):
        fields.update(q.get("properties", {}))
        out = {k:v for k,v in q.items() if k not in ("properties","additionalProperties","anyOf","items","prefixItems")}
        for key in ("anyOf","prefixItems"):
            if key in q:
                out[key] = [shallow(v) for v in q[key]]
        if "items" in q:
            out["items"] = shallow(q["items"])
        if members(q):
            key = "0" if q.get("propertyNames",{}).get("pattern","").startswith(r"^\d") else "ID"
            out["values"] = f"describe {path}.{key}"
        return out
    result = {"schema":shallow(spec)}
    if fields:
        result.update(fields=list(fields),more="describe "+path+".FIELD")
    return result


def lookup(spec, name, rest, backend=None):
    path = name
    for word in rest:
        found = list(within(spec, word))
        if not found:
            if not (known := props(spec)):
                return
            close = get_close_matches(word, known, 3, .6)
            raise Problem("field", f"No field {word} in {path}. "+("Try "+", ".join(close) if close else "It has "+", ".join(known)))
        # A named field takes precedence over a free choice of map key.
        found = [(s,q) for s,q in found if word in s.get("properties",{})] or found
        branches = list({id(q):q for _,q in found}.values())
        spec = branches[0] if len(branches)==1 else {"anyOf":branches}
        path += "."+word
    required = all(word in holder.get("required",()) for holder,_ in found)
    entry = field(path,spec,required,backend,mapped=members(found[0][0]) is spec)
    if spec is OBJECT.get(word) and word in unavailable(backend):
        entry.pop("example")
        entry["about"] = unavailable(backend)[word]
    return {**entry,"field":word,"required":required,**outline(spec,path)}


def known(text, backend=None):
    """Only a list of names makes a batch. Descriptions can have commas of their own."""
    if text.lower().startswith("hair "): return named_cut(text[5:].lower())
    if text in SECTIONS or text in ACTIONS or text in SHAPES or text in HELPERS or text in books(): return True
    if text in ("s","s.*","python","point","listen","hooks","shader","shader hooks"): return True
    if text.removeprefix("s.") in names(): return True
    if preset(text): return True
    head,*rest = text.replace(" ",".").split(".")
    if head in ("object","shape") and len(rest)==1 and rest[0] in (*SHAPES,*methods()): return True
    if len(rest)>1 and " " in text: return False
    spec = inputs(head,backend=backend) if head in ACTIONS else SECTIONS.get(head) or SCENE["properties"].get(head) or OBJECT.get(head)
    if rest and spec:
        try:
            if lookup(spec,head,rest,backend): return True
        except Problem: pass
    return text in library(backend).exact


def answer(text, *, backend=None):
    """The same answer to the same words, from describe, guide --ask, agent call and ashen_guide: a name of something here, or a question."""
    text = text.strip()
    if "," in text:
        parts = [s.strip() for s in text.split(",")]
        if not all(known(part,backend) for part in parts): return ask(text,backend=backend)
        result = {}
        for part in parts:
            try: result[part] = answer(part,backend=backend)
            except (ValueError,KeyError) as exc:
                result[part] = {"error":type(exc).__name__,"message":str(exc)}
        return result
    if text.endswith(".") and text.lower() not in preset_index(): text = text.rstrip(".")
    if text in HELPERS or text.lower().startswith("hair "): return ask(text,backend=backend)
    from .direct import HOOKS
    if text in HOOKS or text.isupper() and text in library(backend).exact: return library(backend).exact[text]
    if text in ("shader","hooks","shader hooks"):
        return {"hooks":list(HOOKS),"more":"describe "+next(iter(HOOKS))}
    if text == "point":
        return {"description":point.__doc__, "schema":record({**POINT, **TIME},"take","spot"),
                "example":{"action":"inspect","take":"shot-…","spot":[.5,.5]}}
    if text in ("s","s.*","python"):
        return shot(backend)
    if text == "listen" and not backend:
        return {"description":HOW, "example":"./run.sh agent listen --wait 600"}
    topic = text.replace(" ",".").split(".")
    if len(topic)>1 and (topic[0] in ("s","shape") or text.startswith("object ")):
        if note := unavailable(backend).get(topic[1]): return {"about":note}
    if text in SHAPES and text in unavailable(backend): return {"about":unavailable(backend)[text]}
    def framed(word):
        key = word if word in SHAPES else "s."+word
        entry = library(backend).exact[key]
        return {**entry,**recipe(word),"example":entry["example"]}

    if re.fullmatch(r"s\.\w+",text):
        word = text[2:]
        if word in methods(): return framed(word)
        if word in names(): return {**library(backend).exact[text],**method(word)}
        if word in SHAPES: return {"note":missing(word), **recipe(word)}
        raise Problem("name",missing(word))
    from .schema import ACTS, CHANGE, TOLD, CITY, SAID
    # A dotted path asks for fields. A space can select a preset or a shape recipe.
    if re.fullmatch(r"[\w-]+(?:\.[\w-]+)+",text):
        name,*rest = text.split(".")
        spec = SECTIONS.get(name) or SCENE["properties"].get(name) or OBJECT.get(name)
        if name=="city": spec = record(CITY)
        if name=="volume": spec = SCENE["properties"]["volumes"]["additionalProperties"]
        if spec and next(within(spec, rest[0]),None) and (result := lookup(spec,name,rest,backend)):
            if len(rest)==1 and (name=="town" and rest[0] in TOLD or name=="city" and rest[0] in SAID):
                result.update(ask(text,backend=backend))
            return result

    from .schema import SKIES, CLOUDS, LIGHT
    if text=="world": return {**library(backend).exact["s.world"],**recipe("world"),**outline(SCENE["properties"]["world"],"world")}
    if text in ("cloud","clouds"): return {"clouds":CLOUDS,**outline(LIGHT["clouds"],"light.clouds")}
    if text=="sky": return {"skies":SKIES,**outline(SCENE["properties"]["light"],"light")}
    if text not in (*SECTIONS,*ACTIONS,*SHAPES,*methods(),"made","wear","top","soundtrack","instrument"):
        if row := preset(text): return row
    if "." in text and text.split(".")[0] not in ACTIONS and (entry := library(backend).exact.get(text)):
        return entry
    if text in ("made","wear","top"):
        text = "material."+text
    words = text.split()
    name, *rest = text.replace(" ",".").split(".") if len(words) in (1,2) else [""]
    if not rest and name not in SECTIONS and name not in ACTIONS and name in (*SHAPES,*methods()):
        return framed(name)
    if name in ("soundtrack","instrument") and not rest:
        rows = books()[name]
        return dict(rows=list(rows),schema=sound.score.FIELDS if name=="soundtrack" else sound.VOICE)
    if name in ("render","score","sound") and len(rest)==1 and rest[0] in SOUND_FLAGS:
        return library(backend).exact["--"+rest[0]]
    if name in ("object","shape") and len(rest)==1:
        word = rest[0]
        if word in SHAPES or word in methods():
            return framed(word)
        if word not in OBJECT:
            near = get_close_matches(word, OBJECT, 1, .75)
            if near: raise Problem("field", "Try describe object "+near[0])
            if close := nearest(word):
                if close in unavailable(backend): return {"about":unavailable(backend)[close]}
                return {"note":f"No shape called {word}. Try {close}.", **recipe(close)}
            raise Problem("shape", "Choose "+", ".join(SHAPES))
    if name in SECTIONS or name in ACTIONS:
        fields = SECTIONS[name] if name in SECTIONS else inputs(name, backend=backend)
    elif name=="crowd" and rest:
        fields = record({**OBJECT, "do":ACTS, "except":{**OBJECT["except"],"additionalProperties":CHANGE}})
    elif rest and name in SCENE["properties"]:                            # a field by its path in a scene, such as views.detail.focus
        fields = SCENE["properties"][name]
    else:
        return ask(text,backend=backend)
    if not rest:
        if name=="person":
            return {**library(backend).exact[name],"path":"objects.ID.person", **outline(fields,name),"animatable":list(PERFORMANCE)}
        if name in SECTIONS:
            about = {"about":"One shot in the list of a film, see FILMS.md. For a Python shot use describe s"} if name=="shot" else {}
            return {"section":name,**library(backend).exact.get("s."+name,{}),**about,**outline(fields,name)}
        action = record({"action":choice(name), **fields["properties"]},"action", *fields["required"])
        actions = offered(backend)
        if name not in actions: raise Problem("action", "This backend does not offer "+name)
        about = actions[name][0]
        return {**library(backend).exact[name],"description":about,**outline({**fields, **action},name)}
    if " " in text and not next(within(fields,rest[0]),None):
        return search(text,backend=backend)
    result = lookup(fields,name,rest,backend)
    if not result: return ask(text,backend=backend)
    return result


def direct_request(argv, *, backend=None):
    """One data-only request per process, with the same validation as MCP."""
    if argv[0] == "describe":
        if len(argv) == 1:
            return {"actions": {name: entry[0] for name,entry in offered(backend).items()},
                    "sections":list(SECTIONS),"examples":list(BUILTINS),"shapes":[k for k in SHAPES if not backend or k!="figure" or getattr(backend,"places",False)],"point":point.__doc__,"material":"describe made for rock, wood, cloth and more","shape":"describe object bottle gives size, defaults and both shots",
                    "python shot":"describe s lists all a shot can use, describe s.text one of them","ask":"describe \"how do I make letters glow\" answers a question in plain words",
                    "example": {"action":"preview", "scene":"start"}, **({} if backend else {"listen":HOW})}
        return answer(" ".join(argv[1:]), backend=backend)
    if len(argv) != 1:
        raise Problem("arguments","Pipe one JSON object to ./run.sh agent call on stdin")
    request = decode(sys.stdin.buffer.read(LIMIT+1))
    if not isinstance(request,dict):
        raise Problem("$","Expected a JSON object with an action field")
    action = request.pop("action",None)
    if not isinstance(action,str) or action not in ACTIONS:
        raise Problem("action","Choose " + ", ".join(ACTIONS))
    return run(action, request, backend=backend, way="call")


def opening(text):
    """180 degrees or 1/1200 of a second"""
    return text if "/" in text else float(text)


def seconds(text):
    """2.5 or 0.5,2,3.25"""
    several = [float(part) for part in text.split(",")]
    return several if "," in text else several[0]


class Parser(argparse.ArgumentParser):
    def error(self, message):
        raise Problem("arguments", message)


def arguments(argv, script=False, backend=None, launcher="./run.sh"):
    parser = Parser(prog=launcher + " " + ("shot" if script else "agent"))
    if script:
        parser.add_argument("file")
        parser.add_argument("--film", help="score: the finished movie to put sound on. Every other take gets a folder of its own")
        parser.add_argument("action", choices=["preview","board","inspect","render","score"], nargs="?", default="preview")
    else:
        parser.add_argument("action", choices=[*ACTIONS, "listen","serve","call","describe","point"], nargs="?", default="guide")
        if argv[:1] == ["point"]:
            parser.add_argument("take")
            parser.add_argument("spot", nargs=2, type=float)
            parser.add_argument("--to", nargs=2, type=float)
            parser.add_argument("--area", type=decode)
        else:
            parser.add_argument("scene", nargs="?", help="Scene or revision. Validate also runs trusted .py shots here on the command line. For score use a movie path or take ID. For sound use seconds.")
        parser.add_argument("--ask", help="guide: a question in plain words, or a name such as s.text or camera.focus")
        parser.add_argument("--replace-audio",action="store_true",default=None,help="Replace existing audio instead of mixing it")
        parser.add_argument("--keep-sound", metavar="EARLIER", help="score: put the sound of an earlier movie, exactly as it is, on this new picture")
        parser.add_argument("--beside", metavar="EARLIER", help="watch: the same moments of an earlier version next to it")
        parser.add_argument("--crop", type=int, nargs=4, metavar=("X","Y","WIDTH","HEIGHT"), help="watch: a detail at full size, in pixels of the movie")
        parser.add_argument("--span", type=float, nargs=2, metavar=("START","SECONDS"), help="watch: a short copy with its sound, up to 12 s")
        parser.add_argument("--patch", help="Inline JSON merge patch or @FILE")
        parser.add_argument("--set", help="film, bring and sculpt: what to change as JSON, or @FILE")
        parser.add_argument("--final", action="store_true", default=None, help="film: draw the full size, with sound and a copy for a phone")
        parser.add_argument("--wait", type=float, help="film: seconds to wait before answering. It goes on drawing either way")
        parser.add_argument("--live", action="store_true", default=None, help="link: stay on and say every change until it is stopped")
        parser.add_argument("--stop", action="store_true", default=None, help="film: stop drawing and keep what is finished")
        parser.add_argument("--start", help="sculpt: person, man, blank or a finished sculpture to copy, such as mei or traveler")
        parser.add_argument("--near", help="film: look closer at a shot or a second. sculpt: at a part, face, or [x, y, z, width] in centimetres, or words for the list of words again. bring: at a thing in a place, or [x, y, width] in pixels, or at a part of a figure laid over its pictures, such as face or 'front-0 left hand'")
        parser.add_argument("--move", help="sculpt: see it move, such as walk, or a JSON list of moves with from and to in seconds. export: the clip a .usdz plays")
        parser.add_argument("--kind", choices=["person","animal","thing","place","sculpture","figure","model","scene"], help="bring: what the picture shows, or scene for a file with a whole world. export: which one, when two things share a name")
        parser.add_argument("--format", help="export: glb for Blender, game engines and the web, usdz for iPhone and Quick Look, stl for 3D printing, obj, ply, or any other kind, which Ashen can be taught")
        parser.add_argument("--sound", help="export: a take, a movie or a sound file whose sound goes along with a scene")
        parser.add_argument("--triangles", type=int, help="export: about how many triangles it may have")
        parser.add_argument("--full", action="store_true", default=None, help="export: every triangle and every hair strand")
        parser.add_argument("--height", type=float, help="bring: how tall it stands, in metres")
        parser.add_argument("--model", help="bring: a model file or a model by name, the same as giving it first")
        parser.add_argument("--subject")
        parser.add_argument("--fill", type=float)
    for key in ("footsteps","impacts"):
        parser.add_argument("--"+key, action="store_true", default=None, help=ACTIONS["render"][1][key]["description"])
    parser.add_argument("--no-reuse",dest="reuse",action="store_false",default=None,help="Rebuild static geometry on each pose")
    parser.add_argument("--size", help=SIZE["description"])
    parser.add_argument("--samples", type=int)
    parser.add_argument("--fps", type=int, choices=STUDIO_FPS, help="Output frame rate and shutter timing (default 60)")
    parser.add_argument("--codec", choices=list(backend.codecs if backend else CODECS))
    parser.add_argument("--geometry", choices=OPTIONS["geometry"]["enum"], help=OPTIONS["geometry"]["description"])
    if backend:
        # Let the same schema as JSON explain a photo request on Linux.
        parser.add_argument("--quality", metavar="{"+",".join(backend.options["quality"]["enum"])+"}")
        # A backend lists the film and lighting options it supports.
        for key in ("subframes","shutter","aperture","focus","bloom","detail"):
            if key in backend.options:
                parser.add_argument("--"+key, type=int if key=="subframes" else opening if key=="shutter" else float,
                                    help=backend.options[key].get("description"))
        if "lighting" in backend.options:
            parser.add_argument("--lighting", metavar="{"+",".join(backend.options["lighting"]["enum"])+"}",
                                help=backend.options["lighting"].get("description"))
            parser.add_argument("--paths", help=argparse.SUPPRESS)
        if "gi_samples" in backend.options:
            parser.add_argument("--gi-samples", type=int, help="Diffuse rays per shaded pixel, 1 to 64")
        if "exposure" in backend.options:
            parser.add_argument("--exposure", type=float, help="Exposure in stops, -6 to 6")
        if "lifelike" in backend.options:
            parser.add_argument("--lifelike", action="store_true", default=None, help=backend.options["lifelike"].get("description"))
        for key, spec in {**backend.options, **getattr(backend, "export_options", {})}.items():
            if key in ("geometry","samples","dry_run","quality","subframes","shutter","aperture","focus","bloom","detail","lighting","gi_samples","exposure","lifelike","paths"):
                continue
            kind = {"integer": int, "number": float, "string": str}[spec["type"]]
            parser.add_argument("--"+key.replace("_","-"), type=kind, choices=spec.get("enum"),
                                help=spec.get("description"))
        if not script:
            parser.add_argument("--resume", action="store_true", default=None,
                                help="Keep lossless frames on interruption. Repeat the same command to resume.")
    else:
        parser.add_argument("--quality", choices=list(PRESETS), help=OPTIONS["quality"]["description"])
        for key in ("subframes","shutter","aperture","focus","bloom","detail"):
            parser.add_argument("--"+key, type=int if key=="subframes" else opening if key=="shutter" else float, help=OPTIONS[key]["description"])
        parser.add_argument("--lighting", choices=OPTIONS["lighting"]["enum"])
        parser.add_argument("--scale", choices=OPTIONS["scale"]["enum"])
        parser.add_argument("--gi-samples", type=int, help="Diffuse rays per shaded pixel, 1 to 64")
        parser.add_argument("--paths", type=int, help=OPTIONS["paths"]["description"])
        parser.add_argument("--exposure", type=float, help="Exposure in stops, -6 to 6")
        parser.add_argument("--timings", action="store_true", default=None, help="render: "+ACTIONS["render"][1]["timings"]["description"])
    parser.add_argument("--dry-run", action="store_true", default=None, help="Show the resolved plan without rendering. preview and board also build their moments and count what stands there")
    parser.add_argument("--at", type=seconds, help="A second. preview also takes several, such as 0.5,2,3.25, and answers with a still of each and one sheet")
    parser.add_argument("--sound-name", help="Film name to use for the music")
    parser.add_argument("--soundtrack", help=sound.OPTIONS["soundtrack"]["description"])
    for key, info in SOUND_FLAGS.items():
        parser.add_argument("--"+key, action="store" if key=="mix" else "append", help=info["about"])
    parser.add_argument("--music", type=float, help="Music level 0 to 2")
    parser.add_argument("--effects", type=float, help="Generated effects level 0 to 2")
    parser.add_argument("--sound-seed", type=int)
    return parser


def main(argv, script=False, *, backend=None, launcher="./run.sh"):
    if not script and argv and argv[0] in ("serve","call","describe"):
        action = argv[0]
        help_ = {"serve":"Run the local MCP server over stdio.",
                 "call":"Pipe one JSON object with an action field to stdin.",
                 "describe":"List actions or describe a topic, action or field."}
        if argv[1:] in (["-h"], ["--help"]):
            return send(f"usage: {launcher} agent {action}"+(" [topic ...]" if action == "describe" else "")+"\n"+help_[action])
        if argv == ["serve"]: return serve(backend=backend)
        try:
            if action == "serve": raise Problem("arguments", "serve takes no arguments")
            text = json.dumps(direct_request(argv, backend=backend), separators=(",", ":"))
        except Exception as exc:
            send(json.dumps(failure(exc),separators=(",", ":")))
            return 1
        return send(text)
    parser = arguments(argv,script,backend,launcher)
    try:
        args = {k:v for k,v in vars(parser.parse_args(argv)).items() if v is not None}
        action = args.pop("action")
        if action=="point":
            action = "inspect"
        film = called = None
        if args.get("soundtrack","").lstrip().startswith("{"):
            args["soundtrack"] = decode(args["soundtrack"])
        if "mix" in args:
            raw = args.pop("mix")
            settings = decode(Path(raw[1:]).read_bytes() if raw.startswith("@") else raw)
            validate(settings,record({**sound.OPTIONS,**sound.LOCAL}),"mix")
            args = {**settings,**args}
        if "cue" in args:
            args["cues"] = []
            for cue in args.pop("cue"):
                parts = cue.split(":")
                if len(parts) not in (2,3):
                    raise Problem("cue","Use SECONDS:EFFECT[:GAIN]")
                args["cues"].append(dict(at=float(parts[0]),kind=parts[1],
                                         gain=float(parts[2]) if len(parts)==3 else 1))
        if "clip" in args:
            args["clips"] = []
            for clip in args.pop("clip"):
                at,_,filename = clip.partition(":")
                args["clips"].append(dict(at=float(at),file=filename))
        if not script and action=="score" and "scene" in args:
            value = args.pop("scene")
            if re.fullmatch(sound.TAKE["pattern"],value):
                args["take"] = value
            else:
                film = value
        elif not script and action=="sound" and "scene" in args:
            args["seconds"] = float(args.pop("scene"))
        if "scene" in args:
            value = args["scene"]
            if action == "validate" and value.endswith(".py"):
                args["file"] = args.pop("scene")
            elif value == "-" and action in SCENE_INPUT:
                args["scene"] = decode(sys.stdin.buffer.read(LIMIT+1))
            elif value.endswith(".json") and action not in ("bring","export","link","film","watch"):
                args["scene"], called = decode(Path(value).read_bytes()), Path(value).stem
        if not script and action=="bring" and "scene" in args:
            args["picture"] = args.pop("scene")
        if not script and action in ("sculpt","export","link","film","watch"):
            if "scene" in args:
                args[{"sculpt":"sculpture","export":"name","link":"link","film":"film","watch":"movie"}[action]] = args.pop("scene")
        for key in ("set","patch"):
            if key in args:
                args[key] = decode(Path(args[key][1:]).read_bytes() if args[key].startswith("@") else args[key])
        for key in ("near","move"):
            if args.get(key,"").startswith(("[","{")):
                args[key] = decode(args[key])
        script_file = args.pop("file", None)
        if script and action != "score" and "film" in args:
            raise Problem("film","--film goes with score, where it names the movie to put sound on. Leave it out here: every take gets a folder of its own")
        result = run(action, args, script_file, local=True, film=film, backend=backend, called=called)
        text = json.dumps(result, separators=(",", ":"))
    except Exception as exc:
        send(json.dumps(failure(exc, checking=argv[:1]==["validate"])))
        return 1
    return send(text)
