"""A whole film from one list of shots. Every shot is drawn in short pieces by several
helpers at once. A finished piece is kept until something it was made from changes, so a
second look costs only what is new and a stopped film goes on where it was."""
import ast
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from hashlib import sha256
import json
import os
from pathlib import Path
import queue
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time

import numpy as np

from . import quality, sound
from .quality import CODECS, OPTIONS, resolve
from .render import SIZE, dimensions
from .schema import Problem, array, choice, number, record, validate
from .titles import PLACES, over, title

RGB16 = getattr(quality, "RGB16", False)
ROOT = Path(__file__).resolve().parents[2]
FILMS = ROOT/"takes"/"films"
MOVIES = (".mp4", ".mov", ".m4v")
PICTURES = (".jpg", ".jpeg", ".png", ".webp")
SOUNDS = (".wav", ".mp3", ".m4a", ".aiff", ".aif", ".aac", ".flac", ".caf")
LOOK = {k: v for k, v in OPTIONS.items() if k != "dry_run"}
WORD = {"type": "string"}
TITLE = record({
    "text": {"type": "string", "description": "\\n starts a line."},
    "at": {**number(0, 36000), "description": "Second it appears, from the start of the shot, or of the film when it stands beside shots. Default 0."},
    "seconds": {**number(.1, 36000), "description": "How long it stays. Defaults to the end."},
    "place": {"anyOf": [choice(*PLACES), array(number(0, 1), 2, 2)], "description": ", ".join(PLACES)+", or [x, y] from 0 to 1 from the top left. Default bottom."},
    "size": {**number(.002, 1), "description": "Height of a capital as a share of the picture. Default 0.05."},
    "color": {"type": "string", "pattern": "^#[0-9a-fA-F]{6}$"}, "font": {"type": "string", "description": "Any font on this computer by its name."},
    "opacity": number(0, 1), "shade": {**number(0, 1), "description": "The soft dark behind the letters. Default 0.5."},
    "align": choice("left", "center", "right"), "spacing": number(-1, 20), "line": number(.1, 20),
    "fade": {**number(0, 5), "description": "Seconds to come and go. Default 0.35."}}, "text")
FOCUS = {"anyOf": [WORD, {"type": "boolean"}, number(.001, 10000)], "description": "Who stays sharp while the rest falls soft. auto, the default where there are people, follows whoever speaks, else whoever acts, else whoever the camera looks at. A name such as hero stays with them. false keeps everything sharp."}
SHOT = record({
    "name": {"type": "string", "pattern": r"^[A-Za-z0-9][A-Za-z0-9 _.-]{0,47}$"},
    "scene": {"anyOf": [WORD, {"type": "object"}], "description": "A picture, a scene .json, a trusted .py shot, a movie, a built-in scene, a saved revision, or a scene object. A picture comes alive by itself: the camera flies through it, people breathe and blink, and light runs along its streaks. Files are found beside film.json."},
    "camera": {"anyOf": [choice("push", "pull", "drift", "orbit", "rise", "into", "still"), {"type": "object"}], "description": "How the camera goes through a picture: a move, or {\"move\": \"orbit\", \"look\": \"person_1\", \"strength\": 1, \"close\": 0.4}. close runs from 0, the whole picture, to 1, right up to who it looks at."},
    "patch": {"type": "object", "description": "Changes to a JSON scene for this shot alone."},
    "seconds": {**number(.1, 600), "description": "Length in the film. Defaults to what is left of the scene."},
    "from": {**number(0, 3600), "description": "Second of the scene to start at."},
    "fade": {**number(0, 5), "description": "Seconds to blend in over the end of the shot before. The first shot fades in from black."},
    "cues": {**array(sound.CUE, 0, 64), "description": "Sound effects, timed from the start of this shot, so they move along with it."},
    "titles": {**array(TITLE, 0, 32), "description": "Words on the picture: a title, a name, a caption."},
    "focus": FOCUS, "footsteps": {"type": "boolean"}, "impacts": {"type": "boolean"},
    "look": record(LOOK)}, "scene")
FILM = record({
    "title": WORD, "shots": array(SHOT, 0, 200),
    "titles": {**array(TITLE, 0, 64), "description": "Words that stay across cuts, timed from the start of the film."},
    "size": {**SIZE, "description": "Of the finished film: hd, full, 4k, or exact pixels such as 1080x1350. Default full."},
    "aspect": choice("wide", "portrait", "square"),
    "fps": {"type": "integer", "enum": [24, 25, 30, 50, 60, 120], "description": "Default 60."},
    "codec": choice(*(key for key in CODECS if key != "png16")), "look": record(LOOK), "focus": FOCUS,
    "fade_out": {**number(0, 10), "description": "Seconds to go to black at the end."},
    "fine": {**array(WORD, 0, 200), "description": "What `found` names that is meant to be so, by its id, such as \"open jump\". It is not brought up again."},
    "sound": {"anyOf": [WORD, {"type": "boolean"}, record({**sound.OPTIONS, **sound.LOCAL})],
              "description": "Music options such as {\"soundtrack\": \"cinematic\"}, a sound file, a .py file with score(t), or false for a silent film."}}, "shots")
EXAMPLE = {"shots": [{"name": "open", "scene": "open.json", "seconds": 4},
                     {"name": "turn", "scene": "turn.py", "seconds": 6, "fade": 0.5, "cues": [{"at": 2.4, "kind": "impact"}]}],
           "sound": {"soundtrack": "cinematic"}}


# What a piece was made from.

class Seen:
    """Every file this process reads, noticed as Python opens it."""

    def __init__(self):
        self.read, self.wrote = set(), set()
        sys.addaudithook(self.notice)

    def notice(self, event, args):
        if event == "open" and isinstance(args[0], (str, bytes, os.PathLike)):
            mode, flags = args[1], args[2] or 0
            writes = any(c in mode for c in "wax+") if isinstance(mode, str) else flags & (os.O_WRONLY | os.O_RDWR)
            (self.wrote if writes else self.read).add(os.fsdecode(args[0]))
        elif event == "ctypes.dlopen" and isinstance(args[0], str):
            self.read.add(args[0])

    def files(self):
        found = {os.path.abspath(p) for p in list(self.read)}-{os.path.abspath(p) for p in list(self.wrote)}
        found |= {os.path.abspath(m.__file__) for m in list(sys.modules.values()) if getattr(m, "__file__", None)}
        away = tuple(str(Path(p).resolve())+os.sep for p in (sys.prefix, sys.base_prefix))+("/dev/", "/proc/", "/sys/", "/System/", "/usr/", "/Library/", "/private/var/")
        return sorted(p for p in found if not p.endswith(".pyc") and not p.startswith(away) and not os.path.realpath(p).startswith(away)
                      and not os.path.isdir(p))


def mark(path, known={}):
    """What a file holds, read again only when its size or date moved."""
    try:
        s = os.stat(path)
    except OSError:
        return None
    key = path, s.st_size, s.st_mtime_ns
    if key not in known:
        with open(path, "rb") as file:
            known[key] = sha256(file.read()).hexdigest()[:20] if s.st_size < 1 << 28 else f"{s.st_size}:{s.st_mtime_ns}"
    return known[key]


def write(path, data):
    path = Path(path)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, prefix=".", suffix=path.suffix, delete=False) as file:
        file.write(json.dumps(data, indent=2)+"\n")
    os.replace(file.name, path)


def read(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return {}


# The list of shots.

def tell(file):
    """How long a Python shot is, and its shape. Plain values are read from its text. For anything else the shot is asked."""
    told = {"DURATION": 4, "ASPECT": "wide"}
    try:
        for node in ast.parse(file.read_text()).body:
            if isinstance(node, ast.Assign) and [getattr(q, "id", "") in told for q in node.targets] == [True]:
                told[node.targets[0].id] = ast.literal_eval(node.value)
            elif any(getattr(n, "name", "") in ("*", *told) or getattr(n, "id", "") in told and isinstance(n.ctx, ast.Store)
                     for n in ast.walk(node)):
                raise ValueError
        return tuple(told.values())
    except SyntaxError:
        raise
    except ValueError:
        done = subprocess.run(python(f"length; length({str(file)!r})"), capture_output=True, text=True)
    if done.returncode:
        raise ValueError((done.stderr.strip().splitlines() or ["The shot did not start"])[-1])
    return tuple(json.loads(done.stdout.strip().splitlines()[-1]))


def length(file):
    from .direct import Script
    print(json.dumps(list(Script(file).data.values())))


def watched(data, want, chosen=False):
    """Set the lens of a scene for a film. Where a scene has its own focus, only the shot itself can change it."""
    from .focus import PEOPLE
    if not isinstance(data, dict) or not isinstance(data.get("camera"), dict) or not isinstance(data.get("objects"), dict):
        return data
    views = [data["camera"], *(v for v in data.get("views", {}).values() if isinstance(v, dict))]
    own = any("focus" in v for v in views) or any(k.endswith(".focus") for k in data.get("tracks", {}))
    people = any(isinstance(q, dict) and q.get("shape") in PEOPLE for q in data["objects"].values())
    if own and not chosen or want in (True, "auto") and not people:
        return data
    keep = lambda v: {**{k: q for k, q in v.items() if k != "focus"}, **({} if want is False else {"focus": "auto" if want is True else want})}
    out = {**data, "camera": keep(data["camera"])}
    if data.get("views"):
        out["views"] = {k: keep(v) for k, v in data["views"].items()}
    if own:
        out["tracks"] = {k: v for k, v in data["tracks"].items() if not k.endswith(".focus")}
    return out


def alive(file, known={}):
    """The place a picture became."""
    from . import places
    key = mark(file)
    if known.get(key) is None:
        list_ = read(places.HOME/"pictures.json")
        name = list_.get(key)
        if not name or not (places.HOME/name/"reading.json").is_file():
            name = places.take(file)
            write(places.HOME/"pictures.json", {**read(places.HOME/"pictures.json"), key: name})
        known[key] = name
    return known[key]


def awake(files):
    """Read many pictures at once, each with a helper of its own, and build their places."""
    from . import places
    (ROOT/"takes"/"places").mkdir(parents=True, exist_ok=True)
    known = read(places.HOME/"pictures.json")
    new = [f for f in files if not (known.get(mark(f)) and (places.HOME/known[mark(f)]/"built.json").is_file())]
    def one(file):
        done = subprocess.run(python(f"one_place; one_place({str(file)!r})"), capture_output=True, text=True)
        said = (done.stdout.strip().splitlines() or [""])[-1]
        if done.returncode or not said.startswith("{"):
            raise Problem(Path(file).name, (done.stderr.strip().splitlines() or ["This picture could not be read"])[-1])
        return json.loads(said)
    with ThreadPoolExecutor(max(1, min(4, os.cpu_count()//3))) as pool:
        made = list(pool.map(one, new))
    for m in made:
        if "failed" in m:
            raise Problem(m["failed"]["path"], m["failed"]["message"])
    if made:
        write(places.HOME/"pictures.json", {**read(places.HOME/"pictures.json"), **{mark(f): m["place"] for f, m in zip(new, made)}})


def one_place(file):
    from . import places
    try:
        with redirect_stdout(sys.stderr):
            name = places.take(file)
        print(json.dumps({"place": name}))
    except Exception as exc:
        from .agent import failure
        print(json.dumps({"failed": failure(exc)}))


def pictures_in(folder):
    """The pictures of a folder in the order of their names, and what was left out: contact sheets and the like, and
    pictures without a number where most have one."""
    number_ = lambda p: [int(q) if q.isdigit() else q.lower() for q in re.split(r"(\d+)", p.name)]
    every = sorted((p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in PICTURES and not p.name.startswith(".")), key=lambda p: [(isinstance(q, str), q) for q in number_(p)])
    own = [p for p in every if not re.search(r"contact.?sheet|storyboard|thumbnail|preview", p.name, re.I)]
    told_ = [p for p in own if p.name[0].isdigit()]
    if len(told_) >= 3 and 2*len(told_) >= len(own):
        own = told_
    return own, [p.name for p in every if p not in own]


def from_pictures(folder, pictures):
    """A film of every picture: how the camera goes through each, how long, and music that lands on the cuts."""
    from . import places
    awake(pictures)
    names = [alive(p) for p in pictures]
    long = [5.] if len(names) == 1 else [4.5, 5, 4, 5.5, 4, 4.5]
    shots = []
    for i, (p, camera) in enumerate(zip(pictures, places.direct(names))):
        stem = re.sub(r"[^A-Za-z0-9 _.-]+", " ", p.stem).strip(" ._-")[:40] or f"picture {i+1}"
        shots.append({"name": stem, "scene": str(p), "seconds": 6 if 0 < i == len(names)-1 else long[i % len(long)], "camera": camera, **({"fade": .5} if i and i % 4 == 0 else {})})
    shots[0]["fade"] = .6
    return {"title": folder.name.replace("-", " ").replace("_", " ").title(), "shots": shots, "sound": {"soundtrack": "auto"}, "fade_out": 1.2}


def by_name(doc, change):
    """Changes to single shots, given by their names. The rest of the list stays."""
    out = [dict(s) for s in doc.get("shots", [])]
    from .agent import merge
    at = {s.get("name") or (Path(s["scene"]).stem if isinstance(s["scene"], str) else f"shot {i+1}"): i for i, s in enumerate(out)}
    for name, q in change.items():
        near = [n for n in at if n == name] or [n for n in at if n.lower().startswith(str(name).lower())]
        if len(near) == 1:
            out[at[near[0]]] = q if q is None else merge(out[at[near[0]]], q)
        elif near or not isinstance(q, dict) or "scene" not in q:
            raise Problem(f"set.shots.{name}", "Shots here: "+", ".join(at)+". A new one needs a scene")
        else:
            out.append({"name": name, **q})
    return [s for s in out if s is not None]


class Film:
    """film.json, checked and laid out in frames."""

    def __init__(self, folder, final=False, local=True):
        self.folder, self.final, self.local = Path(folder), final, local
        doc = self.doc = json.loads((self.folder/"film.json").read_text())
        validate(doc, FILM, "film")
        self.fps = doc.get("fps", 60) if final else min(30, doc.get("fps", 60)) if doc.get("fps", 60) not in (50, 25) else 25
        self.codec = doc.get("codec", "h264") if final else "h264"
        self.shots, names, at = [], set(), 0
        for i, item in enumerate(doc["shots"]):
            one = self.source(item, f"film.shots[{i}]")
            name = item.get("name") or (Path(item["scene"]).stem if isinstance(item["scene"], str) else f"shot {i+1}")
            one["name"] = next(n for n in (name, *(f"{name} {k}" for k in range(2, 999))) if n not in names)
            names.add(one["name"])
            one["frames"] = max(1, round(one["seconds"]*self.fps))
            before = self.shots[-1] if self.shots else None      # a fade waits for the one before it to end
            fade = one["fade"] = min(round(item.get("fade", 0)*self.fps), one["frames"], before["frames"]-before["fade"] if before else one["frames"])
            one["start"] = max(0, at-fade) if self.shots else 0
            at = one["start"]+one["frames"]
            one["cues"] = [dict(c) for c in item.get("cues", [])]
            for k, cue in enumerate(one["cues"]):
                if cue["at"] >= one["seconds"]:
                    raise Problem(f"film.shots[{i}].cues[{k}].at", f"Choose a time before {one['seconds']:g}, the end of this shot")
            self.shots.append(one)
        self.frames = at
        self.aspect = doc.get("aspect") or next((s["aspect"] for s in self.shots if s["aspect"]), "wide")
        self.size = doc.get("size", "full")
        self.wide, self.high = dimensions(dict(aspect=self.aspect), self.size)
        if not final:                                 # small enough to come quickly, large enough to judge
            small = min(1, 720/min(self.wide, self.high))
            self.wide, self.high = (round(v*small/2)*2 for v in (self.wide, self.high))
        self.seconds = self.frames/self.fps
        for i, item in enumerate([doc, *doc["shots"]]):
            for k, one in enumerate(item.get("titles", [])):
                if one.get("at", 0) >= (self.shots[i-1]["seconds"] if i else self.seconds):
                    raise Problem((f"film.shots[{i-1}]" if i else "film")+f".titles[{k}].at", "Choose a time before the end")
                if self.codec == "hdr":
                    raise Problem("film.codec", "Titles go on SDR films. Choose h264 or hevc")
        if self.codec == "hdr" and (doc.get("fade_out") or any(s["fade"] or s["kind"] == "movie" for s in self.shots)):
            raise Problem("film.codec", "HDR films are made of whole shots. Leave out fades and movies, or choose h264")

        want = doc.get("sound")
        self.heard = [self.find(want, "film.sound")] if isinstance(want, str) else [self.find(c["file"], f"film.sound.clips[{k}].file") for k, c in enumerate(want.get("clips", []))] if isinstance(want, dict) else []
        stem = self.folder.resolve().name
        self.movie = self.folder/(stem+(".mov" if self.codec.startswith("prores") else ".mp4") if final else "draft.mp4")
        self.copies = {word: self.folder/f"{stem}-{word}.mp4" for word in ("share", "phone")} if final else {}
        for out in (self.movie, *self.copies.values()):
            if any(out.resolve() == Path(f).resolve() for f in (*self.heard, *(s["file"] for s in self.shots if "file" in s))):
                raise Problem("film", f"The film itself will be {out.name}, and it uses a file of that name. Rename that file")

    def find(self, name, path):
        file = Path(name).expanduser()
        file = file if file.is_absolute() else self.folder/file
        if not self.local and (file.suffix.lower() == ".py" or not file.resolve().is_relative_to(self.folder.resolve())):
            raise Problem(path, f"Python shots and files outside of {self.folder} are for the command line. Use ./run.sh agent film")
        if not file.is_file():
            raise Problem(path, f"There is no {name} beside film.json. Put it in {self.folder}")
        return file

    def source(self, item, path):
        """How to draw one shot, and how long it is by itself."""
        from .agent import decode, load, merge, own_pictures
        from .schema import SCENE
        scene, start = item["scene"], item.get("from", 0)
        kind = Path(scene).suffix.lower() if isinstance(scene, str) else ""
        one = dict(kind="scene", aspect=None, look={**self.doc.get("look", {}), **item.get("look", {})}, **{"from": start},
                   footsteps=item.get("footsteps", False), impacts=item.get("impacts", False))
        if kind in MOVIES:
            import media
            file = self.find(scene, path+".scene")
            whole = media.info(file)["seconds"]
            one.update(kind="movie", file=str(file))
        elif kind in PICTURES:
            from . import places
            file = self.find(scene, path+".scene")
            one["place"] = alive(file)
            camera = item.get("camera")
            camera = {"move": camera} if isinstance(camera, str) else camera
            if camera:
                reading = json.loads((places.folder(one["place"])/"reading.json").read_text())
                places.edit({"things": {}}, {"camera": camera}, (100, 100))
                if camera.get("look") not in (None, *reading["things"]):
                    raise Problem(path+".camera.look", "This picture has "+(", ".join(reading["things"]) or "nothing that stands in front"))
            lasts = start+item.get("seconds", (camera or {}).get("seconds", 5))
            shape = self.doc.get("aspect") or "wide"
            data = merge(places.shot(one["place"], camera, lasts, shape), item.get("patch", {}))
            data = watched(data, item.get("focus", self.doc.get("focus", True)))
            validate(data, SCENE, path+".scene")
            whole, one["aspect"], one["data"] = lasts, shape, data
        elif kind == ".py":
            file = self.find(scene, path+".scene")
            try:
                whole, one["aspect"] = tell(file)
            except SyntaxError as exc:
                raise Problem(path+".scene", f"{file.name} line {exc.lineno}: {exc.msg}") from None
            except ValueError as exc:
                raise Problem(path+".scene", f"{file.name}: {exc}") from None
            one.update(kind="shot", file=str(file))
        else:
            old = decode(self.find(scene, path+".scene").read_bytes()) if kind == ".json" else load(scene)
            data = merge(old, item.get("patch", {}))
            if not self.local:
                own_pictures(data, None if isinstance(scene, dict) else old, path+".scene")
            data = watched(data, item.get("focus", self.doc.get("focus", True)), chosen="focus" in item)
            validate(data, SCENE, path+".scene")
            data["objects"] = dict(sorted(data["objects"].items()))
            whole, one["aspect"] = data["duration"], data.get("aspect", "wide")
            one["data"] = data
        if "camera" in item and "place" not in one:
            raise Problem(path+".camera", "This moves the camera through a picture. A JSON scene has its own camera, which patch can change")
        if item.get("patch") and one["kind"] != "scene":
            raise Problem(path+".patch", "Only JSON scenes take a patch. Change the file instead")
        if (one["footsteps"] or one["impacts"]) and one["kind"] != "scene":
            raise Problem(path, "Footsteps and impacts are heard from JSON scenes. Give a Python shot its own cues")
        if whole and start >= whole:
            raise Problem(path+".from", f"This shot is {whole:g} seconds long. Start before its end")
        one["seconds"] = item.get("seconds", (whole or start+4)-start)
        if whole and start+one["seconds"] > whole+1e-6 and one["kind"] != "shot":
            raise Problem(path+".seconds", f"Only {whole-start:g} seconds are left from second {start:g}")
        return one

    def draw(self, one):
        """What a helper needs to know to draw a shot. The same words mean the same picture."""
        look = dict(one["look"])
        look.setdefault("quality", "film")
        if self.final:
            if look["quality"] == "film":
                look.setdefault("subframes", 24)
        else:
            look.update(shutter=0, subframes=min(4, look.get("subframes", 4)), scale="native")
            look.setdefault("lighting", "raster")
            if look["lighting"] == "gi":
                look["gi_samples"] = min(4, look.get("gi_samples", 4))
            if look.get("samples") == 1:
                look.pop("samples")
        return {k: one[k] for k in ("kind", "file", "data", "from", "seconds") if k in one} | {"look": look}

    def pieces(self):
        """Frames to draw, in runs of about two seconds that no cut or fade runs through."""
        edges = {0, self.frames}
        for s in self.shots:
            edges |= {s["start"], s["start"]+s["fade"], s["start"]+s["frames"]}
        dim = round(self.doc.get("fade_out", 0)*self.fps)
        edges.add(max(0, self.frames-dim))
        edges = sorted(e for e in edges if 0 <= e <= self.frames)
        out = []
        for a, b in zip(edges, edges[1:]):
            parts = max(1, round((b-a)/(2*self.fps)))
            cuts = [a+(b-a)*k//parts for k in range(parts+1)]
            on = [s for s in self.shots if s["start"] <= a and s["start"]+s["frames"] >= b]
            for c, d in zip(cuts, cuts[1:]):
                layers = [dict(shot=s["name"], at=c-s["start"], fade=[c-s["start"], s["fade"]] if c < s["start"]+s["fade"] else None) for s in on[-2:]]
                out.append(Piece(self, c, d-c, layers, [self.frames-c, dim] if dim and c >= self.frames-dim else None))
        return out

    def words(self, start, frames):
        """The titles that show in some frames, timed from the first of them."""
        out = []
        groups = [(self.doc.get("titles", []), 0, self.frames)]+[(item.get("titles", []), s["start"], s["start"]+s["frames"]) for item, s in zip(self.doc["shots"], self.shots)]
        for titles, a, b in groups:
            for t in titles:
                first = a+round(t.get("at", 0)*self.fps)
                last = min(b, first+round(t["seconds"]*self.fps)) if "seconds" in t else b
                if first < start+frames and last > start:
                    out.append(dict({k: v for k, v in t.items() if k not in ("at", "seconds", "fade")}, show=[first-start, last-start, round(t.get("fade", .35)*self.fps)]))
        return out


class Piece:
    def __init__(self, film, start, frames, layers, dim):
        self.film, self.start, self.frames, self.layers, self.dim = film, start, frames, layers, dim
        shots = {s["name"]: s for s in film.shots}
        self.job = dict(size=[film.wide, film.high], name=film.size, fps=film.fps, codec=film.codec, draws=[film.draw(shots[l["shot"]]) for l in layers])
        if RGB16:
            self.job["rgb16"] = True  # invalidate older RGB8 pieces on Linux
        self.task = dict(frames=frames, layers=[{k: l[k] for k in ("at", "fade")} for l in layers], dim=dim)
        if words := film.words(start, frames):
            self.task["words"] = words
        said = json.dumps([self.job, self.task], sort_keys=True)
        self.group = sha256(json.dumps(self.job, sort_keys=True).encode()).hexdigest()[:20]
        self.key = sha256(said.encode()).hexdigest()[:20]
        self.file = film.folder/"pieces"/f"{self.key}{'.mov' if film.codec.startswith('prores') else '.mp4'}"
        self.shot = layers[-1]["shot"] if layers else ""

    def good(self):
        """Whether it is drawn and everything it was made from is still the same."""
        if not self.file.is_file():
            return False
        note = read(self.file.with_suffix(".json"))
        return bool(note) and all(mark(p) == m for p, m in note["from"].items())


# A helper draws the pieces of one shot and is gone.

def helper():
    """Read one job, then one piece a line. Answer each with a line."""
    seen = Seen()
    out = os.fdopen(os.dup(1), "w")
    os.dup2(2, 1)
    said = lambda **words: print(json.dumps(words), file=out, flush=True)
    open_ = []
    try:
        job = json.loads(sys.stdin.readline())
        from encode import stream
        w, h = job["size"]
        draws = [_Drawn(d, job, open_) for d in job["draws"]]
        said(ready=True, cues=[d.cues for d in draws])
        for line in sys.stdin:
            task = json.loads(line)
            file, start = Path(task["file"]), time.time()
            hdr = job["codec"] == "hdr"
            file.unlink(missing_ok=True)
            def frame(t):
                return _blend(draws, task, round(t*job["fps"]), job["fps"], hdr)
            if job.get("rgb16"):
                from encode import encoding_plan
                frame.plan = {"codec":job["codec"], "encoding":encoding_plan(job["codec"], w, h, job["fps"])}
            stream(file, frame, task["frames"], job["fps"], w, h, **_codec(job["codec"]))
            files = [*(f for f in seen.files() if not Path(f).is_relative_to(file.parent)), *(d.file for d in draws if d.file)]
            write(file.with_suffix(".json"), {"frames": task["frames"], "seconds": round(time.time()-start, 2), "from": {p: mark(p) for p in files}})
            said(done=task["key"], seconds=time.time()-start)
    except Exception as exc:
        from .agent import failure
        import traceback
        traceback.print_exc()
        said(failed=failure(exc))
    finally:
        for one in reversed(open_):
            one.__exit__(None, None, None)


def _codec(name):
    return {"hdr": name == "hdr", **({"hevc": True} if name == "hevc" else {})}


class _Drawn:
    """Frames of a scene, a Python shot or a movie, by number."""

    def __init__(self, draw, job, open_):
        self.first, self.size, self.fps, self.file, self.cues = draw["from"], job["size"], job["fps"], draw.get("file"), []
        self.movie = draw["kind"] == "movie"
        if self.movie:
            self.next, self.frames = None, None
            return
        from .direct import Script
        from .render import Drawing
        from .scene import Shot
        w, h = self.size
        with redirect_stdout(sys.stderr):
            shot = Script(draw["file"]) if draw["kind"] == "shot" else Shot(draw["data"])
        look = dict(draw["look"])
        if getattr(shot, "places", None) and look.get("subframes") == 24:
            look["subframes"] = 48                                             # as many as the glow round a thing cut from a picture wants
        elif getattr(shot, "soft", False) and look.get("subframes") in (4, 24):
            look["subframes"] = 32 if look["subframes"] == 24 else 16 if getattr(shot, "places", None) else 8                   # a soft edge is many sharp ones
        if getattr(shot, "has_focus", False) and not getattr(shot, "soft", False) and look.get("subframes", 4) > 1:
            look.setdefault("aperture", 6)
        plan, settings = resolve(dict(look, codec=job["codec"]), "render", job["name"], w, h, 1, job["fps"])
        shot.data["duration"] = max(shot.data["duration"], self.first+draw["seconds"])
        self.draw = Drawing(shot, plan, settings, (w, h), job["name"])
        self.draw.__enter__()
        open_.append(self.draw)

    def __call__(self, k):
        if not self.movie:
            return self.draw(self.first+k/self.fps)
        if k != self.next:
            self.frames = self.reel(k)
        self.next = k+1
        image = next(self.frames)
        return lambda: image

    def reel(self, k):
        import media
        w, h = self.size
        about = media.info(self.file)
        scale = max(w/about["width"], h/about["height"])
        full = max(w, round(about["width"]*scale)), max(h, round(about["height"]*scale))
        x, y = (full[0]-w)//2, (full[1]-h)//2
        def times():
            i = k
            while True:
                yield min(self.first+i/self.fps, about["seconds"])
                i += 1
        options = {"rgb16":True} if RGB16 else {}
        for image in media.frames(self.file, *full, at=times(), **options):
            yield np.ascontiguousarray(image[y:y+h, x:x+w])


def _blend(draws, task, i, fps, hdr):
    layers = task["layers"]
    started = [draw(l["at"]+i) for draw, l in zip(draws, layers)]
    share = [1.]*len(layers)
    for k, l in enumerate(layers):
        if l["fade"]:
            share[k] = (l["fade"][0]+i+1)/(l["fade"][1]+1)
    dim = min(1., (task["dim"][0]-i-1)/task["dim"][1]) if task["dim"] else 1.
    words = []
    for one in task.get("words", ()):
        first, last, fade = one["show"]
        if first <= i < last:
            part = min(1, (i-first+1)/(fade+1), (last-i)/(fade+1))
            words.append(title(**{**{k: tuple(v) if isinstance(v, list) else v for k, v in one.items() if k != "show"}, "opacity": one.get("opacity", 1)*part}))
    if hdr or (len(layers) == 1 and share[0] == 1 and dim == 1):
        return (lambda: over(started[-1](), words)) if words else started[-1]

    def mixed():
        images = [f() for f in started]
        if len(images) == 2:
            a, b = images
            out = a*np.float32(1-share[1])+b*np.float32(share[1])
        else:
            out = images[0]*np.float32(share[0])
        if words:
            out = over(np.rint(out).astype(images[0].dtype), words)
        return np.rint(out*np.float32(dim)).astype(images[0].dtype)
    return mixed


# The lead hands out the pieces, joins them and looks at what came of it.

START = f"import sys; sys.path[:] = {sys.path!r}; from studio.film import "


def python(call):
    return [sys.executable, "-I", "-B", "-c", START+call]


def hands(film):
    """How many helpers this machine can feed."""
    memory = os.sysconf("SC_PHYS_PAGES")*os.sysconf("SC_PAGE_SIZE")/2**30
    return max(1, min(int(memory//(12 if film.final else 8)), os.cpu_count()//3, 4 if film.final else 5))


class Stopped(Exception):
    pass


def crew(film, pieces, log, progress):
    """Draw what is missing. One helper to a shot first, then more on the longest."""
    waiting = {}
    for p in pieces:
        waiting.setdefault(p.group, []).append(p)
    busy, lock, failed, cues, live = {g: 0 for g in waiting}, threading.Lock(), [], {}, set()
    tempo = []

    def pick():
        with lock:
            free = [g for g, left in waiting.items() if left and not busy[g]]
            shared = [g for g, left in waiting.items() if len(left) > 1]
            if failed or not (free or shared):
                return None
            g = free[0] if free else max(shared, key=lambda g: len(waiting[g])/(1+busy[g]))
            busy[g] += 1
            return g

    def take(g):
        with lock:
            return waiting[g].pop(0) if waiting[g] and not failed else None

    def slot():
        while (g := pick()) is not None:
            first = take(g)
            if first is None:
                with lock:
                    busy[g] -= 1
                continue
            tries = 0
            while first is not None and not failed:
                worker = subprocess.Popen(python("helper; helper()"), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True)
                live.add(worker)
                piece, first = first, None
                try:
                    hello = ask(worker, piece.job)
                    while piece is not None:
                        answer = hello if hello and "failed" in hello else ask(worker, dict(piece.task, file=str(piece.file), key=piece.key)) if hello else None
                        if answer is None:          # it vanished without a word, so one more try
                            tries += 1
                            if tries > 1:
                                raise Problem("film", f"The renderer stopped while drawing {piece.shot}. See {film.folder/'pieces'/'log.txt'}")
                            first = piece
                            break
                        if "failed" in answer:
                            wrong = answer["failed"]
                            raise Problem(f"shot {piece.shot}", wrong["message"]+(f" (line {wrong['line']})" if "line" in wrong else ""))
                        with lock:
                            tempo.append((piece.frames, answer["seconds"], time.time()))
                            progress(piece, tempo)
                        piece = take(g)
                except Exception as exc:
                    with lock:
                        failed.append(exc)
                finally:
                    live.discard(worker)
                    try:
                        worker.stdin.close()
                        worker.wait(20)
                    except (OSError, subprocess.TimeoutExpired):
                        worker.kill()
            with lock:
                busy[g] -= 1

    threads = [threading.Thread(target=slot, daemon=True) for _ in range(min(len(pieces), hands(film)))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if failed:
        raise failed[0]


def ask(worker, words):
    try:
        worker.stdin.write(json.dumps(words)+"\n")
        worker.stdin.flush()
        line = worker.stdout.readline()
    except (BrokenPipeError, OSError):
        return None
    return json.loads(line) if line else None


def heard(film):
    """The cues of every shot in film time. The ones worked out from the motion itself are `exact`."""
    cues = []
    for s in film.shots:
        own = list(s["cues"])
        if s["footsteps"] or s["impacts"]:
            from .scene import Shot
            with redirect_stdout(sys.stderr):
                shot = Shot(s["data"])
            if s["footsteps"]:
                from .locomotion import footstep_cues
                own += footstep_cues(shot, s["from"]+s["seconds"])
            if s["impacts"]:
                from .dynamics import impact_cues
                own += impact_cues(shot.drops, s["from"]+s["seconds"])
        made = s["cues"]
        for c in own:
            for j in range(c.get("count", 1)):
                at = c["at"]+j*c.get("every", 0)-(0 if c in made else s["from"])
                if 0 <= at < s["seconds"]:
                    cues.append({**{k: v for k, v in c.items() if k not in ("count", "every")}, "at": round(at+s["start"]/film.fps, 5), "exact": c not in made})
    return sorted(cues, key=lambda c: c["at"])


def track(film, cues):
    """The whole film's sound in blocks, or None for a silent one."""
    want, cues = film.doc.get("sound"), [{k: v for k, v in c.items() if k != "exact"} for c in cues]
    if want is False or (want is None and not cues):
        return None
    if isinstance(want, str) and Path(want).suffix.lower() == ".py":
        from .audio import scored
        from .direct import Script
        file = film.heard[0]
        with redirect_stdout(sys.stderr):
            score = Script(file, sound=True).score
        if not callable(score):
            raise Problem("film.sound", f"Define score(t) in {file.name}")
        blocks = scored(score, film.seconds)
        return sound.limited(sound.layer(blocks, cues, 1, 633, round(film.seconds*sound.RATE)) if cues else blocks)
    options = dict(want) if isinstance(want, dict) else dict(clips=[dict(file=want, at=0)], soundtrack="effects") if isinstance(want, str) else dict(soundtrack="auto" if want else "effects")
    if "clips" in options:
        options["clips"] = [dict(c, file=str(f)) for c, f in zip(options["clips"], film.heard)]
    if options.get("soundtrack") == "off":
        options["soundtrack"] = "effects"                     # no music, and what happens is still heard
    if options.get("soundtrack") == "effects" and not any(options.get(k) for k in ("cues", "clips", "parts", "dialogue")):
        if not cues:
            return None
        spec = dict(options, seconds=film.seconds, rate=sound.RATE, original="none")
    else:
        spec = sound.plan(options, film.seconds)
    spec["cues"] = sorted([*spec.get("cues", []), *cues], key=lambda c: c["at"])
    whole = list(sound.mixed(spec, [s["start"]/film.fps for s in film.shots[1:]]))
    if isinstance(want, str):
        return sound.limited(whole)
    from .watch import heavy, overall
    # As loud as films online, unless that asks for more than a quiet piece can bear.
    lift = 10**(min(9, -14.5-overall(heavy(whole, sound.RATE)))/20) if any(b.any() for b in whole) else 1
    return sound.limited(b*np.float32(lift) for b in whole)


def lead(folder, final, local):
    """Draw, join and watch one film. Runs on by itself, so nobody has to wait for it."""
    folder, final = Path(folder), final == "final"
    work = folder/"pieces"
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(Stopped()))
    state = dict(pid=os.getpid(), final=final, began=time.time())
    note = work/("final.json" if final else "draft.json")
    try:
        film = Film(folder, final, local)
        state["film"] = plan_key(film)
        pieces = film.pieces()
        todo = list({p.key: p for p in pieces if not p.good()}.values())      # the same picture twice is drawn once
        frames = sum(p.frames for p in todo)
        state.update(pieces=len(pieces), new=len(todo), drawn=0, doing="drawing")
        write(work/"now.json", state)

        def progress(piece, tempo):
            state["drawn"] += 1
            done = sum(n for n, _, _ in tempo)
            state["left"] = round((time.time()-state["began"])/done*(frames-done))
            write(work/"now.json", state)

        with (work/"log.txt").open("w") as log:
            if todo:
                crew(film, todo, log, progress)
        state.update(doing="joining", left=0)
        write(work/"now.json", state)
        result = finish(film, pieces, state)
        write(note, dict(result, film=state["film"], drew=len(todo), pieces=len(pieces), took=round(time.time()-state["began"], 1),
                         made=[p.key for p in pieces]))
        keep = {p.key for p in pieces} | set(read(work/("draft.json" if final else "final.json")).get("made", []))
        for old in work.glob("*.*"):
            if re.fullmatch(r"[0-9a-f]{20}", old.stem) and old.stem not in keep:
                old.unlink()
    except Stopped:
        pass
    except Exception as exc:
        from .agent import failure
        import traceback
        traceback.print_exc()
        write(note, dict(film=state.get("film"), failed=failure(exc)))
    finally:
        if read(work/"now.json").get("pid") == os.getpid():
            (work/"now.json").unlink(missing_ok=True)


def plan_key(film):
    return sha256(json.dumps([{k: v for k, v in film.doc.items() if k != "fine"}, [p.key for p in film.pieces()], film.final], sort_keys=True).encode()).hexdigest()[:20]


def finish(film, pieces, state):
    import media
    from . import watch
    movie, work = film.movie, film.folder/"pieces"
    cues = heard(film)
    with redirect_stdout(sys.stderr):
        blocks = track(film, cues)
        fresh = work/("whole"+movie.suffix)
        fresh.unlink(missing_ok=True)
        media.join([p.file for p in pieces], fresh, blocks)
    os.replace(fresh, movie)
    files = dict(movie=str(movie))
    if film.final:
        state["doing"] = "making copies"
        write(work/"now.json", state)
        files.update(copies(movie, film, media))
    state["doing"] = "watching"
    write(work/"now.json", state)
    seen = watch.film(movie, film.folder/("look-final.jpg" if film.final else "look.jpg"), shots=shown(film), cues=cues, silent=film.doc.get("sound") is False,
                      fade_out=film.doc.get("fade_out", 0), title=film.doc.get("title", movie.stem))
    return dict(files, **seen)


def copies(movie, film, media):
    """One to share if the film itself is too large for that, and one for a phone."""
    made, big = {}, movie.stat().st_size/2**20
    small = film.high*min(1, 1080/min(film.wide, film.high))
    for word, limit, height in (("share", 480, film.high), ("phone", max(6, min(28, film.seconds*.47)), small)):
        if big <= limit and not film.codec.startswith("prores"):
            continue
        to = film.copies[word]
        fresh = film.folder/"pieces"/to.name
        for less in (1, 2/3, 1/2, 1/3):               # a long film fits when it is smaller, or not at all
            fresh.unlink(missing_ok=True)
            try:
                media.copy(movie, fresh, height=round(height*less/2)*2, megabytes=limit)
            except Problem as exc:
                if exc.path != "megabytes":
                    raise
                continue
            os.replace(fresh, to)
            made[word] = str(to)
            break
    return made


# What an agent talks to.

def running(folder):
    now = read(folder/"pieces"/"now.json")
    if not now:
        return None
    try:
        os.kill(now["pid"], 0)
        told = Path(f"/proc/{now['pid']}/cmdline")
        words = told.read_text() if told.exists() else subprocess.run(["ps", "-o", "command=", "-p", str(now["pid"])], capture_output=True, text=True).stdout
    except OSError:
        return None
    return now if "studio.film" in words else None


def validated(doc):
    validate(doc, FILM, "set")
    return doc


def halt(now):
    try:
        os.killpg(now["pid"], signal.SIGTERM)
        for _ in range(40):
            time.sleep(.05)
            os.kill(now["pid"], 0)
        os.killpg(now["pid"], signal.SIGKILL)
    except OSError:
        pass


def place(name, local=True):
    """The folder of a film, from its name, its folder or its film.json."""
    path = Path(name).expanduser()
    if not local:
        pass
    elif path.name == "film.json":
        return path.resolve().parent
    elif path.is_dir() and ("/" in name or (path/"film.json").is_file()):
        path = path.resolve()
        if not (path/"film.json").is_file() and pictures_in(path)[0]:            # pictures stay alone, and their film gets a folder of its own
            return FILMS/(re.sub(r"[^A-Za-z0-9_-]+", "-", path.name).strip("-_")[:47] or "pictures")
        return path
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,47}", name):
        raise Problem("film", "Name the film with letters, digits, - and _, or pass its folder")
    if any(p.is_symlink() for p in (FILMS.parent, FILMS, FILMS/name, FILMS/name/"film.json", FILMS/name/"pieces")):
        raise Problem("film", "A link stands where the film should be. Pass its real folder on the command line")
    return FILMS/name


def advance(name, change=None, final=False, near=None, wait=None, stop=False, way="cli"):
    """Take a film one step further. Every answer has the same fields."""
    from .agent import merge
    local = way == "cli"
    folder = place(name, local)
    given = Path(name).expanduser() if local else None
    given = given.resolve() if given and given.is_dir() and folder != given.resolve() and "/" in name else None
    name = folder.name if given else name
    call = {"film": name}

    def go(**more):
        words = {**call, **more}
        if way == "mcp":
            return {"tool": "ashen_film", "arguments": words}
        if way == "call":
            return {"action": "film", **words}
        flags = "".join(f" --{k}" if v is True else f" --{k} {shlex.quote(v if isinstance(v, str) else json.dumps(v))}" for k, v in more.items())
        return f"./run.sh agent film {shlex.quote(str(name))}{flags}"

    listed = folder/"film.json"
    if local and folder == FILMS/name and not listed.exists() and (ROOT/"examples"/name/"film.json").is_file():
        shutil.copytree(ROOT/"examples"/name, folder, dirs_exist_ok=True, ignore=shutil.ignore_patterns("pieces", "*.mp4", "*.jpg", "__pycache__"))
    (folder/"pieces").mkdir(parents=True, exist_ok=True)
    left_out = None
    if given and not (read(listed).get("shots")):
        found_, left_out = pictures_in(given)
        write(listed, validated(from_pictures(folder, found_[:200])))
    if not listed.exists():
        write(listed, {"title": folder.name.replace("-", " ").replace("_", " ").title(), "shots": []})
    if change:
        before = listed.read_text()
        if isinstance(change.get("shots"), dict):
            change = {**change, "shots": by_name(json.loads(before), change["shots"])}
        beside = [(folder/s["scene"] if not Path(s["scene"]).expanduser().is_absolute() else Path(s["scene"]).expanduser()) for s in change.get("shots") or [] if isinstance(s, dict) and isinstance(s.get("scene"), str) and Path(s["scene"]).suffix.lower() in PICTURES]
        awake([p for p in beside if p.is_file() and (local or p.resolve().is_relative_to(folder.resolve()))])
        write(listed, validated(merge(read(listed), change)))
        try:
            Film(folder, final, local)
        except Problem:
            listed.write_text(before)
            raise
    film = Film(folder, final, local)
    answer = dict(film=folder.name, folder=str(folder), ready=False, seconds=round(film.seconds, 3),
                  shots=[dict(name=s["name"], start=round(s["start"]/film.fps, 3), seconds=round(s["frames"]/film.fps, 3), **({"place": s["place"], "camera": (item["camera"]["move"] if isinstance(item.get("camera"), dict) else item.get("camera")) or "push"} if "place" in s else {})) for s, item in zip(film.shots, film.doc["shots"])])
    if left_out:
        answer["left_out"] = left_out[:20]
    now = running(folder)
    if stop:
        if now:
            halt(now)
        return dict(answer, do="Stopped. Finished pieces are kept, so the next run goes on from here.", next=go(**({"final": True} if final else {})))
    if not film.shots:
        return dict(answer, do=f"Have pictures? Pass their folder, ./run.sh agent film FOLDER, and every one becomes a living shot. Otherwise write the shots as JSON scenes or Python files in {folder}, then list them with set. `example` shows two. "
                    "A scene can also be a built-in such as halo, or a movie.", example=EXAMPLE, next=go(set={"shots": [{"name": "open", "scene": "halo", "seconds": 3}]}))
    key, note = plan_key(film), folder/"pieces"/("final.json" if final else "draft.json")
    more = {"final": True} if final else {}
    if near is not None:
        from . import watch
        if not (seen := film.movie.is_file() and film or latest(folder, local)):
            raise Problem("near", "Draw the film first, then look closer")
        movie = seen.movie
        shot = next((s for s in answer["shots"] if s["name"] == near), None)
        if shot is None and not re.fullmatch(r"\d+(\.\d+)?", str(near)):
            raise Problem("near", "Give a second of the film or a shot: "+", ".join(s["name"] for s in answer["shots"]))
        look = folder/"near.jpg"
        watch.close(movie, look, shot=shot, at=None if shot else float(near))
        return dict(answer, look=str(look), do="Look at the picture, change what is wrong and run next.", next=go(**more))
    done = read(note)
    if now and (now.get("film") not in (None, key) or now["final"] != final):
        halt(now)
        now = None
    if not now and "failed" in done and done.get("film") in (None, key):      # it failed while nobody waited
        told(note, done)
    fresh = done.get("film") == key and film.movie.is_file() and all(p.good() for p in film.pieces()) and max((f.stat().st_mtime for f in film.heard), default=0) <= film.movie.stat().st_mtime
    started = None
    if not now and not fresh:
        mine = read(folder/"pieces"/"made.json").get("files", [])
        for out in (film.movie, *film.copies.values()):
            if out.exists() and out.name not in mine and out.name != "draft.mp4":
                raise Problem("film", f"{out} is already there and was not made here. Move or rename it")
        write(folder/"pieces"/"made.json", {"files": sorted({*mine, film.movie.name, *(c.name for c in film.copies.values())})})
        note.unlink(missing_ok=True)
        with (folder/"pieces"/"lead.txt").open("w") as log:
            started = subprocess.Popen(python(f"lead; lead({str(folder)!r}, {'final' if final else 'draft'!r}, {local})"), stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True)
        time.sleep(.3)
    until = time.time()+(wait if wait is not None else 40 if way == "mcp" else 90)
    while not (done := read(note)) and time.time() < until:
        time.sleep(.2)
        if not running(folder) and not read(note) and (started is None or started.poll() is not None):
            time.sleep(.6)
            if not running(folder) and not read(note):
                raise Problem("film", f"Drawing stopped early. See {folder/'pieces'/'lead.txt'}")
    if not done:
        now = running(folder) or {}
        left = now.get("left")
        return dict(answer, drawing=dict(doing=now.get("doing", "starting"), drawn=now.get("drawn", 0), of=now.get("new", 0), **({"seconds_left": left} if left else {})),
                    do="It goes on drawing by itself"+(f", about {max(1, round(left/60))} min left" if left else "")+". Run next to see how far it is.", next=go(**more))
    if "failed" in done:
        told(note, done)
    fine = set(film.doc.get("fine", []))
    found = [f for f in done["found"] if f["id"] not in fine]
    answer.update({k: done[k] for k in ("movie", "share", "phone", "look", "sound") if k in done}, 
                  drew="nothing, since nothing changed" if fresh else f"{done['drew']} of {done['pieces']} pieces in {done['took']} s")
    if found:
        answer["found"] = found[:12]
    wrong = [f for f in found if f["wrong"]]
    if wrong:
        first = wrong[0]
        do = (f"Look at the sheet. {first['what']} {first['fix']}"+(f" {len(wrong)-1} more in `found`." if len(wrong) > 1 else "")
              + f" If it is meant to be so, set fine to {json.dumps([*film.doc.get('fine', []), first['id']])}.")
        return dict(answer, do=do, next=go(**more))
    lively = next((s for s in answer["shots"] if "place" in s), None)
    if lively:                                                          # what an agent can say about a picture, by the name of its shot
        answer["change"] = go(set={"shots": {lively["name"]: {"camera": {"move": "orbit", "close": .4}, "seconds": 5}}})
        from .place import MOVES
        answer["moves"] = list(MOVES)
        answer["picture"] = {"tool": "ashen_bring", "arguments": {"picture": lively["place"]}} if way == "mcp" else {"action": "bring", "picture": lively["place"]} if way == "call" else f"./run.sh agent bring {lively['place']}"
    if final:
        give = " ".join(f"{answer[k]} is the {w}." for k, w in (("share", "copy to share"), ("phone", "small one for a phone")) if k in answer)
        return dict(answer, ready=True, do=f"Finished. Look at the sheet once more, then give the person {answer['movie']}. {give}".strip(), next=go(final=True))
    return dict(answer, ready=True, do=("Look at the sheet. Change a shot by its name as in `change`: its camera, its length, or null to leave it out. The order is the order of the list. To put right what a picture shows, such as an outline or the eyes, run `picture` with its place. Only what changed is drawn again. " if lively else "Look at the sheet and compare every shot with what you wanted. Change a shot's file and run film again to redraw only that. ")
                + ("Read `found` too. " if found else "")+"When it is right, run next for the full size.", next=go(final=True))


def told(note, done):
    """Say why it failed, once. The next call tries again."""
    note.unlink(missing_ok=True)
    raise Problem(done["failed"]["path"], done["failed"]["message"])


def latest(folder, local):
    """The film as it was last drawn, small or finished."""
    drawn = [f for f in (Film(folder, final, local) for final in (True, False)) if f.movie.is_file()] if (folder/"film.json").is_file() else []
    return max(drawn, key=lambda f: f.movie.stat().st_mtime, default=None)


def look(name, near=None, way="cli"):
    """Watch any movie and say what stands out."""
    import media
    from . import watch
    local, shots, cues, out = way == "cli", None, (), None
    if re.fullmatch(sound.TAKE["pattern"], name):
        movie = sound.from_take(ROOT/"takes", name)
        plan = read(movie.parent/"receipt.json").get("plan") or {}
        music = plan.get("sound")
        cues = [c for k in ("cues", "automatic_cues") for c in music.get(k, [])] if isinstance(music, dict) else []
    elif local and Path(name).suffix.lower() in (*MOVIES, ".mkv", ".webm", ".avi"):
        movie = Path(name).expanduser().resolve()
    else:
        film = latest(place(name, local), local)
        if not film:
            raise Problem("movie", f"There is no film called {name} yet. Pass the path of a movie, a take or a film")
        movie, shots, cues = film.movie, shown(film), heard(film)
    (ROOT/"takes").mkdir(exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix="watch-", dir=ROOT/"takes"))
    about = media.info(movie)
    answer = dict(movie=str(movie), seconds=round(about["seconds"], 3), size=[about["width"], about["height"]], fps=about["fps"])
    if near is not None:
        try:
            at = float(near)
        except ValueError:
            raise Problem("near", "Give a second of the movie") from None
        watch.close(movie, folder/"near.jpg", at=at)
        return dict(answer, look=str(folder/"near.jpg"))
    seen = watch.film(movie, folder/"look.jpg", shots=shots, cues=cues)
    seen["found"] = seen["found"][:12]
    return dict(answer, **seen, do="Look at the sheet. "+(seen["found"][0]["what"]+" "+seen["found"][0]["fix"] if seen["found"] else "Nothing stands out."))


def shown(film):
    return [dict(name=s["name"], start=s["start"]/film.fps, end=(s["start"]+s["frames"])/film.fps, fade=s["fade"]/film.fps) for s in film.shots]
