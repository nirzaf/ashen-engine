"""Local CLI and MCP tools share one operation table and error format."""
import argparse
import base64
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import re
import sys
import tempfile
from contextlib import redirect_stdout
import traceback

from PIL import Image
from frame_rates import STUDIO_FPS
from .ask import ask, method, methods, missing, shot
from .audio import soundtrack
from . import film as films, sound
from .direct import Script
from .quality import PRESETS, CODECS, OPTIONS, feature_report
from .render import ROOT, TAKES, SIZE, dimensions, render
from .scene import Shot, framing, reframe
from .schema import SCENE, OBJECT, PERSON, ANIMATED, PERFORMANCE, Problem, array, choice, number, record, validate

STORE = TAKES/"scenes"
REVISION = r"^[a-f0-9]{20}$"
LIMIT = 1 << 20
BUILTINS = ("start","halo","person","arrival","pickup","windwalk","dialogue","keyfall","shallows","glass","reverse","daybreak")
SECTIONS = {"person":PERSON, "scene":SCENE,
            "camera":SCENE["properties"]["camera"], "light":SCENE["properties"]["light"],
            "lamp":SCENE["properties"]["lamps"]["additionalProperties"],
            "material":SCENE["properties"]["materials"]["additionalProperties"],
            "object":SCENE["properties"]["objects"]["additionalProperties"],
            "filmed":films.FILM, "shot":films.SHOT}
SOURCE = {"scene": {"anyOf": [{"type":"string"}, {"type":"object"}], "description": "Scene object, saved revision or "+", ".join(BUILTINS)},
          "patch": {"type": "object", "description": "Optional recursive edit. null deletes a field."}}
TIME = {"at": number(0, 3600)}
QUALITY = {"size": SIZE, **OPTIONS}
FPS = {"fps": {"type":"integer", "enum":list(STUDIO_FPS), "default":60,
               "description":"Output frames per second. Sets shutter timing on boards and previews. 120 samples motion twice as often as 60 at the same duration."}}
ACTIONS = {
    "capabilities": ("Check the local rendering device and supported settings.", {}),
    "guide": ("Get a compact authoring guide and a minimal editable scene, or an answer to a question with ask.",
              {"ask":{"type":"string","maxLength":400,"description":"What you want to know, in plain words, such as: how do I make letters glow. A name such as s.text gives every argument."}}),
    "schema": ("Read full scene JSON Schema and animation target names.", {}),
    "read": ("Read a scene or revision as JSON.", {}),
    "validate": ("Check structure, camera paths, material references and geometry budget.", {}),
    "edit": ("Save an immutable scene revision. Use patch to change only selected fields.", {}),
    "inspect": ("Project bounds without rendering. People include world-space joints, foot contacts and active grasps with reach error.", TIME),
    "frame": ("Save a static camera. Use an object ID, hero.head, hero.chest, hero.left_hand or hero.right_hand. Replaces camera tracks in the new revision.",
              {**TIME, "subject": {"type": "string"}, "fill": number(.05, 1)}),
    "preview": ("Render one still. Default 1280x720. FPS sets shutter timing.", {**TIME, **QUALITY, **FPS}),
    "board": ("Render a six-frame contact sheet in time order.", {**FPS, **OPTIONS}),
    "render": ("Export a movie. Add soundtrack=auto for music and cut detection. Defaults to silent full HD 60.",
               {**QUALITY, **FPS, **sound.OPTIONS, "codec": choice(*CODECS),
                "impacts":{"type":"boolean","description":"Score landings and bounces of dropped props."},
                "reuse":{"type":"boolean","default":True,"description":"Reuse static geometry and shadows across camera samples."},
                "footsteps":{"type":"boolean","description":"Add sound at each character's foot contacts. Optional with music."}}),
    "bring": ("Bring in a 3D model (.glb, .gltf, .fbx, .obj, .stl or .ply) with its pictures, bones and clips, or turn a picture into a place a camera flies through with everyone in it alive, or a picture of one figure on a plain backdrop into a figure that walks and waves. Pictures of one person from several sides become a figure that matches them all: on the command line pass their folder. Pass the file, then run the `next` it answers with until ready is true. Every answer has the same fields.",
              {"picture":{"type":"string","description":"Path of a PNG, JPEG or WebP, or the name of a figure or place already brought in."},
               "model":{"type":"string","description":"Path of a .glb, .gltf, .fbx, .obj, .stl or .ply file, or the name of a model already brought in."},
               "set":{"type":"object","description":"For a picture: parts to correct, such as {\"right_arm\": [[x,y],[x,y],[x,y]]} in pixels, null removes a part. For a model: {\"turn\": [90,0,0]}, {\"materials\": {\"Body\": {\"base\": \"skin.png\", \"roughness\": 0.4}}} or {\"keep_origin\": true}."},
               "kind":choice("person","animal","thing","place"), "height":number(.01,100),
               "near":{"anyOf":[{"type":"string"},array(number(-1e5,1e5),3,4)],"description":"A closer look at a place, with a fine ruler: one of its things by name, or [x, y, width] in pixels of the picture."}}),
    "sculpt": ("Sculpt anything, from a shoe to a dragon to a person. Pass a name, then follow `do` and `next` until ready is true. Every answer has the same fields.",
               {"sculpture":{"type":"string","description":"A name for it, such as dragon. The same name takes it further."},
                "set":{"type":"object","description":"Parts to add or change, each an object of settings and named strokes, such as {\"body\": {\"color\": \"#7a8f5a\", \"tail\": {\"add\": \"limb\", \"path\": [[0,8,12,4],[0,30,8,1]]}}}. Centimetres. null removes."},
                "start":{"type":"string","description":"person, blank, or a finished sculpture to copy: man, amara, mei, sofia, marcus and rafael are dressed people, and traveler wears a jacket and boots."}, "near":{"anyOf":[{"type":"string"},array(number(-1e5,1e5),4,4)],"description":"Look closer: a part, face, or [x, y, z, width] in centimetres."},
                "move":{**OBJECT["do"],"description":"See it do a move, such as walk or wave. `can` in the answer lists what it can do."}}),
    "film": ("Make a whole film from a folder of pictures or from a list of shots. Pass the folder of pictures, or a name, then follow `do` and `next` until ready is true. It draws a small version, watches it, says what a person would notice, and draws the full size when asked. Only what changed is drawn again.",
             {"film":{"type":"string","description":"A name for it, such as harbor. The same name takes it further. It lives in takes/films/NAME. On the command line also a folder of pictures, which become a film with every picture alive, or a folder with a film.json."},
              "set":{"type":"object","description":"What to change in film.json, such as {\"shots\": [{\"name\": \"open\", \"scene\": \"halo\", \"seconds\": 3}], \"sound\": {\"soundtrack\": \"cinematic\"}}. Change one shot by its name: {\"shots\": {\"open\": {\"seconds\": 4}}}. A list replaces the list, null removes. `agent describe filmed` lists all."},
              "final":{"type":"boolean","description":"Draw the full size, add the sound and make a smaller copy for a phone."},
              "near":{"anyOf":[{"type":"string"},number(0,36000)],"description":"Look closer: a shot by name, or a second of the film."},
              "wait":{**number(0,3600),"description":"Seconds to wait for it before answering. It goes on drawing either way."},
              "stop":{"type":"boolean","description":"Stop drawing. Finished pieces are kept."}}),
    "watch": ("Watch any movie from start to end. Answers with one picture of the whole film and a list of what a person would notice: jumps, black or still stretches, sound that clips or misses its mark.",
              {"movie":{"type":"string","description":"A take ID, a film by name, or on the command line the path of a movie."},
               "near":{"anyOf":[{"type":"string"},number(0,36000)],"description":"A second to look at closely, nine frames in a row."}}),
    "score": ("Score a previous movie by take ID without redrawing. Existing sound is mixed unless replace_audio=true.",
              {"take":sound.TAKE, **sound.OPTIONS, "replace_audio":{"type":"boolean"}, "dry_run":OPTIONS["dry_run"]}),
    "sound": ("Create a stereo WAV. Pass seconds and a soundtrack, musical parts or timed effects.",
              {"seconds":number(.01,3600), **sound.OPTIONS, "dry_run":OPTIONS["dry_run"]}),
}
GUIDE = {
    "examples":list(BUILTINS),
    "discover":"Use agent describe camera focus, material transmission, light area_radius, object drop or person speech. MCP ashen_schema includes all sections.",
    "direct":"Try reverse for cuts and a focus pull, windwalk for terrain, dialogue for speech, keyfall with impacts=true, shallows for wind and water, glass for clear glass and metal.",
    "connect": "No plugin required. Run ./run.sh agent describe for actions, describe preview for its schema. Pipe one JSON object to ./run.sh agent call, e.g. {\"action\":\"preview\",\"scene\":\"start\"}.",
    "loop": "capabilities, preview, patch by revision, board, render. Pass quality on each call. File paths are local. read returns editable JSON.",
    "units": "Metres, Z up. XYZ rotation in degrees. Vertical FOV. Seconds. Linear RGB light, hex materials.",
    "shapes": "Unit radius sphere/ring, unit box/cylinder based at Z=0, terrain, city, sparks, person, mug, carrier, key, bottle, pool, spray, reeds, smoke, dust. Shape model draws a model file brought in with bring. Shape place draws a picture turned into a place. Shape text stands solid letters in any font, shape picture shows a PNG or JPEG as a print or a screen. Use agent describe object text and object picture.",
    "model": "To use a model made elsewhere run bring with its .glb, .gltf, .fbx, .obj, .stl or .ply file. It finds the pictures and answers with the clips it can play. In a scene use shape model with model and clip. See MODELS.md.",
    "picture": "To bring a drawing or photo to life use bring with its path, look at the sheet, then follow next until ready is true. A whole scene becomes a place to fly through, try bring citadel. One figure on a plain backdrop becomes a figure that walks, try bring fox. In a scene use shape place, or shape figure with do. See PICTURES.md.",
    "sculpture": "To make a person, a creature or any object from scratch use sculpt with a name, and start person for a woman, start man for a man, or start traveler for one in a jacket and boots. Look at the sheet, send set until it looks right. To make it look like a picture send set {\"match\": {\"face\": {\"picture\": \"face.jpg\"}}}, or body with a picture of the whole figure, and follow do. Try sculpt dragon. In a scene use shape sculpture. See SCULPTING.md.",
    "grasp": "Try pickup. Animate the prop and set person.grasp with prop, start, end and left or right handle coordinates. Inspect framing.hero.grasps during the hold for held and error_m.",
    "person": "Try arrival for a walk, turn, sit and stand. Validate routes for duration and end pose. Render with footsteps=true for contact sounds. Inspect person for gait, soles and fingertips. Try left_fingers and left_palm, frame hero.left_hand. Use agent describe person for ranges. See CHARACTERS.md.",
    "example": {"tool":"ashen_preview","arguments":{"scene":"halo","quality":"cinema","at":1.5}},
    "animate": {"tracks": {"camera.eye": [[0,[1,-8,3]], [4,[-2,-5,1]]]}},
    "patch": {"objects": {"orb": {"position": [0,0,1.5]}}},
    "bounds": "Normalized left/top/right/bottom. 0..1 is on screen. No occlusion check.",
    "quality": "Sizes draft, hd, full or 4k. Default film at 4k, standard otherwise. Use film on boards to match. Quick for MetalFX ray drafts, cinema for native GI + HDR (4 subframes), master for 8. Set dry_run=true to plan.",
    "geometry": "Automatic smooth curves and bevels on Studio primitives. Choose geometry=original for facets. Check receipt.geometry for refinement and budget limits.",
    "sound": "Use soundtrack=auto on render or ashen_score with the returned take. Use ashen_sound for WAV. Try cues=[{\"at\":1.2,\"kind\":\"reveal\"}] or parts=[{\"voice\":\"strings\",\"notes\":\"D3+A3:2 - Bb3\"}]. Discover names with capabilities. See SOUND.md.",
    "movie": "For more than one shot use film with a name. Try film lightkeeper for a finished example. List the shots with set, look at the sheet, follow next until ready is true, then run it with final. It draws, scores, joins, watches and shrinks by itself. See FILMS.md.",
    "motion": "Four jittered subframes and 180 degree shutter. For product shots try aperture=4 mm, focus defaults to the camera target. Use shutter=0 for frozen motion. See STUDIO.md.",
    "titles": "Words on the picture: titles in a film or s.title in a Python shot. Letters that stand in the scene: shape text. See FILMS.md.",
    "light": "lamps beside light, up to 64, each a bulb, a tube with to, or a spotlight with aim and spread. show adds the bulb. light.air is dust that shows the beams. See STUDIO.md.",
    "custom": "For original Python geometry and Metal use ./run.sh shot FILE.py locally. See AGENTS.md.",
}


def reject_duplicates(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise Problem(key, "Duplicate JSON key")
        result[key] = value
    return result


def decode(text):
    if len(text) > LIMIT:
        raise Problem("$", "Maximum document size is 1 MiB")
    return json.loads(text, object_pairs_hook=reject_duplicates)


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


def own_pictures(data, old, path="$"):
    """Data from the wire does not choose which files of this Mac are read. A scene saved here, `old`, already has."""
    known = [o.get("picture") for o in old["objects"].values()] if old else []
    things = data.get("objects") if isinstance(data, dict) else None
    for name, item in (things if isinstance(things, dict) else {}).items():
        if isinstance(item, dict) and item.get("picture", None) not in (None, *known):
            raise Problem(f"{path}.objects.{name}.picture", "Add pictures on the command line with ./run.sh agent edit, then use the revision it returns")


def merge(data, patch):
    if not isinstance(patch, dict):
        return patch
    updated = dict(data) if isinstance(data, dict) else {}
    for key, val in patch.items():
        if val is None:
            updated.pop(key, None)
        else:
            updated[key] = merge(updated.get(key), val)
    return updated


def inputs(action, script=False, local=False, *, backend=None):
    if action == "guide":
        return record(ACTIONS[action][1])
    if action in ("schema", "capabilities"):
        return record({})
    standalone = action in ("score","sound","bring","sculpt","film","watch")
    fields = {**({} if script or standalone else SOURCE), **ACTIONS[action][1]}
    if script:
        fields.pop("footsteps",None)
        fields.pop("impacts",None)
        fields.pop("reuse",None)
    if backend and action in ("preview", "board", "render"):
        fields = {k: v for k, v in fields.items() if k not in OPTIONS}
        fields.update(backend.options)
        if action == "render":
            fields["codec"] = choice(*backend.codecs)
            fields.update(getattr(backend, "export_options", {}))
            if local and not script:
                fields["resume"] = {"type":"boolean", "description":"Keep lossless frames until a successful export"}
    if local and action in ("score","sound","render"):
        fields.update(sound.LOCAL)
    required = [] if script or standalone else ["scene"]
    if action=="sound":
        required = ["seconds"]
    elif action in ("sculpt","film","watch"):
        required = [{"sculpt":"sculpture","film":"film","watch":"movie"}[action]]
    elif action=="score" and not local:
        required = ["take"]
    if action == "frame":
        required.append("subject")
    return record(fields, *required)


def run(action, params, script=None, *, local=False, film=None, backend=None, way="cli"):
    if script and action == "score":
        validate(params, record({"film": {"type":"string"}}, "film"), "arguments")
        original = Path(params["film"]).resolve(strict=True)
        previous = json.loads((original.parent/"receipt.json").read_bytes())
        if previous["action"] != "render" or original.name not in ("film.mp4","film.mov","scored.mp4","scored.mov"):
            raise Problem("film", "Choose the movie from a completed shot render")
        score = Script(script)
        if score.soundtrack:
            opts = sound.defaults(score.soundtrack)
            return sound.create(TAKES,"score",dict(opts,replace_audio=True),film=original)
        if not callable(score.score):
            raise Problem("score", "Define score(t) in the shot file")
        folder = Path(tempfile.mkdtemp(prefix="score-", dir=TAKES))
        dest = folder/("scored"+original.suffix)
        with redirect_stdout(sys.stderr):
            soundtrack(score.score, original, dest, previous["seconds"])
        (folder/"shot.py").write_bytes(score.text)
        report = {**previous, "source_film":str(original), "audio":"AAC stereo 48 kHz",
                  "score_sha256":sha256(score.text).hexdigest(), "file":str(dest)}
        (folder/"receipt.json").write_text(json.dumps(report, indent=2)+"\n")
        return {"file":str(dest), "audio":report["audio"]}
    if action not in ACTIONS:
        raise Problem("action", "Choose " + ", ".join(ACTIONS))
    validate(params, inputs(action, script is not None, local, backend=backend), "arguments")
    if action in ("score","sound"):
        if action=="score" and not film and not params.get("take"):
            raise Problem("film","Pass a movie path or the take ID returned by render")
        return sound.create(TAKES,action,params,film=film)
    if action == "bring":
        if backend and not getattr(backend, "supports_figures", False):
            raise Problem("action", "Bring pictures and models in on a Mac or OpenGL backend. This backend does not draw them yet")
        draw_fn = backend.render if backend else None
        what = params.get("model") or params.get("picture")
        if what and Path(what).expanduser().is_dir():
            from . import sides
            if params.get("kind") == "person" or not (Path(what).expanduser()/"film.json").is_file() and sides.given(Path(what).expanduser()):
                from .figures import advance
                return advance(what, params.get("set"), None, params.get("height"), way, draw_fn=draw_fn)
            if way == "cli": return films.advance(what if "/" in what else "./"+what, way=way)
        if not what: raise Problem("picture", "Pass a picture, a model file such as robot.glb, or the name of one that is here")
        from . import models
        if (kind := re.search(r"\.(usd[acz]?|blend|dae|abc|3ds|3mf|step|stp|max|m[ab]|c4d)$", what, re.I)):
            raise Problem("model", f"Ashen reads {', '.join(models.KINDS[:-1])} and {models.KINDS[-1]} models. Open this {kind[0].lower()} file where it was made, or in Blender, export it as .glb with its pictures and bring that")
        if "model" in params or what.lower().endswith(models.KINDS) or what in models.names():
            if params.get("kind"): raise Problem("kind", "Only pictures need a kind")
            return models.advance(what, params.get("set"), params.get("height"), way, draw_fn=draw_fn)
        from .figures import advance
        return advance(params["picture"], params.get("set"), params.get("kind"), params.get("height"), way, params.get("near"), draw_fn=draw_fn)
    if action == "sculpt":
        if backend and not getattr(backend, "supports_figures", False):
            raise Problem("action", "Sculpt on a Mac or OpenGL backend. This backend does not draw sculptures yet")
        from .sculpture import advance
        return advance(params["sculpture"], params.get("set"), params.get("start"), params.get("near"), params.get("move"), way,
                       draw_fn=backend.render if backend else None)
    if action == "film":
        if backend and not backend.films: raise Problem("action", "Make films on a Mac or with the Linux OpenGL launcher. This backend draws single shots")
        return films.advance(params["film"], params.get("set"), params.get("final", False), params.get("near"), params.get("wait"), params.get("stop", False), way)
    if action == "watch":
        return films.look(params["movie"], params.get("near"), way)
    if action == "capabilities":
        caps = backend.capabilities() if backend else feature_report()
        return dict(caps, sound=sound.capabilities())
    if action == "guide" and params.get("ask"):
        return direct_request(["describe",params["ask"]], backend=backend)
    if action == "guide":
        guide = backend.guide(GUIDE) if backend else GUIDE
        return {**guide, "scene": load("start")}
    if action == "schema":
        return {"schema": SCENE, "tracks": {**{k: list(fields) for k, fields in ANIMATED.items()},
                                           "views.ID":list(ANIMATED["camera"]),"objects.ID.person": list(PERFORMANCE)}}
    args = dict(params)
    if script:
        shot = Script(script)
        rev = sha256(shot.text).hexdigest()[:20]
        if action == "inspect":
            if args.get("at", 0) > shot.data["duration"]:
                raise Problem("at", "Choose a time within the shot")
            scene, camera = shot.frame(args.get("at", 0))
            w, h = dimensions(shot.data, "draft")
            return {"triangles": shot.triangles, "framing": framing(shot, scene, camera, w/h)}
    else:
        source = args.pop("scene")
        old = load(source)
        data = merge(old, args.pop("patch", {}))
        if not local:
            own_pictures(data, None if isinstance(source, dict) else old)
        # Canonical draw order must survive saving and loading a revision.
        if isinstance(data, dict) and isinstance(data.get("objects"), dict):
            data["objects"] = dict(sorted(data["objects"].items()))
        shot = Shot(data)
        if action == "read":
            return {"scene": data}
        at = args.get("at", 0)
        w, h = dimensions(data, "draft")
        info = {"objects": len(shot.meshes), "triangles": shot.triangles, "seconds": data["duration"]}
        if data.get("cuts"):
            info["cuts"] = data["cuts"]
        if shot.routes:
            info["routes"] = {name:dict(r.summary,cut_short=r.summary["duration_s"]>data["duration"])
                              for name,r in shot.routes.items()}
        if action == "validate":
            return info
        if action == "inspect":
            scene,camera = shot.frame(at)
            return {**info,"view":shot.interval(at)[0],"focus_m":scene.focus_m,
                    "framing":framing(shot,scene,camera,w/h)}
        if action == "frame":
            data = reframe(shot, args["subject"], at, args.get("fill", .75), w/h)
            Shot(data)
            info.pop("cuts",None)
        rev = digest(data) if args.get("dry_run") else save(data)
        if action in ("frame", "edit"):
            return {**info, "revision": rev, "file": str(STORE/(rev+".json"))}
    draw = backend.render if backend else render
    out = draw(shot, action, args, rev)
    if action == "render" and way == "cli" and out.get("file") and not backend:
        out["next"] = f"./run.sh agent watch {out['file']}"
        out["several shots"] = "./run.sh agent film NAME joins them, adds sound and titles, and checks the whole"
    return out


def failure(exc):
    result = {"error": type(exc).__name__, "path": getattr(exc, "path", "$"), "message": str(exc)[:3000]}
    for frame in reversed(traceback.extract_tb(exc.__traceback__)):
        if frame.filename.endswith(".py") and Path(frame.filename).parent != Path(__file__).parent:
            if frame.name == "build" or frame.name == "<module>":
                result["line"] = frame.lineno
                used = re.search(r"\bs\.(\w+)\(",frame.line or "")
                if used and used[1] in methods() and isinstance(exc,(TypeError,ValueError)):
                    result["use"] = {k:v for k,v in method(used[1]).items() if k in ("call","example")}
                break
    return result


def tool_result(name, args, *, backend=None):
    try:
        if not isinstance(name, str) or not name.startswith("ashen_"):
            raise Problem("name", "Use tools/list to discover Ashen tools")
        action = name[6:]
        result = run(action, args, backend=backend, way="mcp")
        content = [{"type": "text", "text": json.dumps(result, separators=(",", ":"))}]
        shown = result.get("file" if action in ("preview", "board") else "look") if action in ("preview", "board", "bring", "sculpt", "film", "watch") else None
        if shown:
            with Image.open(shown) as im:
                im.thumbnail((1200, 1600) if action in ("film", "watch") else (1280, 960))
                buf = BytesIO()
                im.save(buf, format="JPEG", quality=88)
                content.append({"type": "image", "mimeType": "image/jpeg",
                                "data": base64.b64encode(buf.getvalue()).decode()})
        return {"content": content, "isError": False}
    except Exception as exc:
        return {"content": [{"type": "text", "text": json.dumps(failure(exc))}], "isError": True}


def serve(*, backend=None):
    """Serial MCP stdio server. Only data tools are reachable from the wire."""
    ready = False
    for line in sys.stdin.buffer:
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
                params = request.get("params", {})
                if method == "initialize":
                    reply["result"] = {"protocolVersion": "2025-06-18", "capabilities": {"tools": {}},
                                       "serverInfo": {"name": backend.name if backend else "ashen-metal", "version": "1.1.0"}}
                elif method == "ping":
                    reply["result"] = {}
                elif not ready:
                    reply["error"] = {"code": -32600, "message": "Initialize the session first"}
                elif method == "tools/list":
                    reply["result"] = {"tools": [{"name": "ashen_"+k, "description": v[0],
                                                  "inputSchema": inputs(k, backend=backend)} for k,v in ACTIONS.items()]}
                elif method == "tools/call" and isinstance(params, dict):
                    reply["result"] = tool_result(params.get("name"), params.get("arguments", {}), backend=backend)
                else:
                    reply["error"] = {"code": -32601, "message": "Method not found"}
        except Exception as exc:
            reply["error"] = {"code": -32700, "message": str(exc)[:500]}
        print(json.dumps(reply, separators=(",", ":")), flush=True)


def direct_request(argv, *, backend=None):
    """One data-only request per process, with the same validation as MCP."""
    if argv[0] == "describe":
        if len(argv) == 1:
            return {"actions": {name: entry[0] for name,entry in ACTIONS.items()},
                    "sections":list(SECTIONS),"examples":list(BUILTINS),
                    "python shot":"describe s lists all a shot can use, describe s.text one of them","ask":"describe \"how do I make letters glow\" answers a question in plain words",
                    "example": {"action":"preview", "scene":"start"}}
        if argv[1] in ("s","s.*","python"):
            return shot()
        if re.fullmatch(r"s\.\w+",argv[1]):
            if argv[1][2:] not in methods():
                raise Problem("name",missing(argv[1][2:]))
            return method(argv[1][2:])
        if len(argv) not in (2,3) or (argv[1] not in ACTIONS and argv[1] not in SECTIONS):
            return ask(" ".join(argv[1:]))
        name = argv[1]
        fields = SECTIONS[name] if name in SECTIONS else inputs(name, backend=backend)
        if len(argv) == 3:
            field = argv[2]
            if field not in fields["properties"]:
                raise Problem("field","Choose " + ", ".join(fields["properties"]))
            return {"field":field,"required":field in fields["required"],"schema":fields["properties"][field]}
        if name=="person":
            return {"path":"objects.ID.person", "schema":fields,"animatable":list(PERFORMANCE)}
        if name in SECTIONS:
            return {"section":name,"schema":fields}
        return {"description":ACTIONS[name][0],
                "schema":record({"action":choice(name), **fields["properties"]},
                                "action", *fields["required"])}
    if len(argv) != 1:
        raise Problem("arguments","Pipe one JSON object to ./run.sh agent call on stdin")
    request = decode(sys.stdin.buffer.read(LIMIT+1))
    if not isinstance(request,dict):
        raise Problem("$","Expected a JSON object with an action field")
    action = request.pop("action",None)
    if not isinstance(action,str) or action not in ACTIONS:
        raise Problem("action","Choose " + ", ".join(ACTIONS))
    return run(action, request, backend=backend, way="call")


class Parser(argparse.ArgumentParser):
    def error(self, message):
        raise Problem("arguments", message)


def main(argv, script=False, *, backend=None, launcher="./run.sh"):
    if not script and argv == ["serve"]:
        return serve(backend=backend)
    if not script and argv and argv[0] in ("call","describe"):
        try:
            result = direct_request(argv, backend=backend)
        except Exception as exc:
            print(json.dumps(failure(exc),separators=(",", ":")))
            return 1
        print(json.dumps(result,separators=(",", ":")))
        return 0
    parser = Parser(prog=launcher + " " + ("shot" if script else "agent"))
    if script:
        parser.add_argument("file")
        parser.add_argument("--film", help="score: the finished movie to put sound on. Every other take gets a folder of its own")
        parser.add_argument("action", choices=["preview","board","inspect","render","score"], nargs="?", default="preview")
    else:
        parser.add_argument("action", choices=[*ACTIONS, "serve","call","describe"], nargs="?", default="guide")
        parser.add_argument("scene", nargs="?", help="Scene or revision. For score use a movie path or take ID. For sound use seconds.")
        parser.add_argument("--replace-audio",action="store_true",default=None,help="Replace existing audio instead of mixing it")
        parser.add_argument("--patch", help="Inline JSON merge patch or @FILE")
        parser.add_argument("--set", help="film, bring and sculpt: what to change as JSON, or @FILE")
        parser.add_argument("--final", action="store_true", default=None, help="film: draw the full size, with sound and a copy for a phone")
        parser.add_argument("--wait", type=float, help="film: seconds to wait before answering. It goes on drawing either way")
        parser.add_argument("--stop", action="store_true", default=None, help="film: stop drawing and keep what is finished")
        parser.add_argument("--start", help="sculpt: person, man, blank or a finished sculpture to copy, such as mei or traveler")
        parser.add_argument("--near", help="film: look closer at a shot or a second. sculpt: at a part, face, or [x, y, z, width] in centimetres. bring: at a thing in a place, or [x, y, width] in pixels")
        parser.add_argument("--move", help="sculpt: see it move, such as walk, or a JSON list of moves with from and to in seconds")
        parser.add_argument("--kind", choices=["person","animal","thing","place"], help="bring: what the picture shows")
        parser.add_argument("--height", type=float, help="bring: how tall it stands, in metres")
        parser.add_argument("--model", help="bring: a model file or a model by name, the same as giving it first")
        parser.add_argument("--subject")
        parser.add_argument("--fill", type=float)
        parser.add_argument("--footsteps",action="store_true",default=None,help="Render JSON people with foot contact sounds")
        parser.add_argument("--impacts",action="store_true",default=None,help="Score contact times of dropped props")
        parser.add_argument("--no-reuse",dest="reuse",action="store_false",default=None,help="Rebuild static geometry on each pose")
    parser.add_argument("--size", help=SIZE["description"])
    parser.add_argument("--samples", type=int)
    parser.add_argument("--fps", type=int, choices=STUDIO_FPS, help="Output frame rate and shutter timing (default 60)")
    parser.add_argument("--codec", choices=list(backend.codecs if backend else CODECS))
    parser.add_argument("--geometry", choices=OPTIONS["geometry"]["enum"], help=OPTIONS["geometry"]["description"])
    if backend:
        for key, spec in {**backend.options, **getattr(backend, "export_options", {})}.items():
            if key in ("geometry","samples","dry_run"):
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
            parser.add_argument("--"+key, type=int if key=="subframes" else float, help=OPTIONS[key]["description"])
        parser.add_argument("--lighting", choices=OPTIONS["lighting"]["enum"])
        parser.add_argument("--scale", choices=OPTIONS["scale"]["enum"])
        parser.add_argument("--gi-samples", type=int, help="Diffuse rays per shaded pixel, 1 to 64")
        parser.add_argument("--exposure", type=float, help="Exposure in stops, -6 to 6")
    parser.add_argument("--dry-run", action="store_true", default=None, help="Show the resolved plan without rendering")
    parser.add_argument("--at", type=float)
    parser.add_argument("--soundtrack", choices=sound.STYLES,help=sound.OPTIONS["soundtrack"]["description"])
    parser.add_argument("--cue", action="append", help="Repeat SECONDS:EFFECT[:GAIN]. List effects with agent capabilities")
    parser.add_argument("--clip", action="append", help="Repeat SECONDS:LOCAL_AUDIO_FILE to mix recordings")
    parser.add_argument("--mix", help="Audio options as JSON or @FILE. Direct flags take precedence")
    parser.add_argument("--music", type=float, help="Music level 0 to 1")
    parser.add_argument("--effects", type=float, help="Generated effects level 0 to 1")
    parser.add_argument("--sound-seed", type=int)
    try:
        args = {k:v for k,v in vars(parser.parse_args(argv)).items() if v is not None}
        action = args.pop("action")
        film = None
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
            if value == "-":
                args["scene"] = decode(sys.stdin.buffer.read(LIMIT+1))
            elif value.endswith(".json") and action not in ("film","watch"):
                args["scene"] = decode(Path(value).read_bytes())
        if not script and action=="bring" and "scene" in args:
            args["picture"] = args.pop("scene")
            if "set" in args:
                args["set"] = decode(Path(args["set"][1:]).read_bytes() if args["set"].startswith("@") else args["set"])
            if args.get("near","").startswith("["):
                args["near"] = decode(args["near"])
        if not script and action in ("sculpt","film","watch"):
            if "scene" in args:
                args[{"sculpt":"sculpture","film":"film","watch":"movie"}[action]] = args.pop("scene")
            if "set" in args:
                args["set"] = decode(Path(args["set"][1:]).read_bytes() if args["set"].startswith("@") else args["set"])
            for key in ("near","move"):
                if args.get(key,"").startswith(("[","{")):
                    args[key] = decode(args[key])
        if "patch" in args:
            patch = args["patch"]
            args["patch"] = decode(Path(patch[1:]).read_bytes() if patch.startswith("@") else patch)
        script_file = args.pop("file", None)
        if script and action != "score" and "film" in args:
            raise Problem("film","--film goes with score, where it names the movie to put sound on. Leave it out here: every take gets a folder of its own")
        result = run(action, args, script_file, local=True, film=film, backend=backend)
        print(json.dumps(result, separators=(",", ":")))
        return 0
    except Exception as exc:
        print(json.dumps(failure(exc)))
        return 1
