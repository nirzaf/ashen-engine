"""A whole film from one list of shots. Every shot is drawn in short pieces by several
helpers at once. A finished piece is kept until something it was made from changes, so a
second look costs only what is new and a stopped film goes on where it was."""
import ast
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout, suppress
from functools import cached_property
import fcntl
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
import unicodedata

import numpy as np

from ashen_core import Renderer
from . import live, quality, sound
from .quality import CODECS, OPTIONS, PRESETS, resolve
from .render import SIZE, dimensions
from .schema import Problem, array, choice, number, record, validate
from .shared import NEW, alone, copied, hold, long, put, read, said, short, slug, taken
from .titles import PLACES, alike, over, title

RGB16 = getattr(quality, "RGB16", False)
ROOT = Path(__file__).resolve().parents[2]
FILMS = ROOT/"takes"/"films"
MADE = tuple(os.path.realpath(p)+os.sep for p in (ROOT/".build"/"brought", Path(tempfile.gettempdir())/"ashen-clay"))      # what Ashen made of a figure or a sculpture and can make again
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
    "size": {**number(.002, 1), "description": "Height of a capital as a share of the picture's height. Default 0.05. Words that would leave the picture get smaller or take more lines."},
    "color": {"type": "string", "pattern": "^#[0-9a-fA-F]{6}$"}, "font": {"type": "string", "description": "Any font on this computer by its name."},
    "opacity": number(0, 1), "shade": {**number(0, 1), "description": "The soft dark behind the letters. Default 0.5."},
    "align": choice("left", "center", "right"), "spacing": number(-1, 20), "line": number(.1, 20),
    "fade": {**number(0, 5), "description": "Seconds to come and go. Default 0.35."}}, "text")
FOCUS = {"anyOf": [WORD, {"type": "boolean"}, number(.001, 10000)], "description": "Who stays sharp while the rest falls soft. auto, the default where there are people, follows whoever speaks, else whoever acts, else whoever the camera looks at. A name such as hero stays with them. false keeps everything sharp."}
SHOT = record({
    "name": {"type": "string", "pattern": r"^[^\s\x00-\x1f_.-][^\x00-\x1f]{0,47}$", "description": "Up to 48 letters, in any language."},
    "scene": {"anyOf": [WORD, {"type": "object"}], "description": "A picture, a scene .json, a trusted .py shot, a movie, a built-in scene, a saved revision, or a scene object. A picture comes alive by itself: the camera flies through it, people breathe and blink, and light runs along its streaks. Files are found beside film.json."},
    "camera": {"anyOf": [choice("push", "pull", "drift", "orbit", "rise", "into", "still"), {"type": "object"}], "description": "How the camera goes through a picture: a move, or {\"move\": \"orbit\", \"look\": \"person_1\", \"strength\": 1, \"close\": 0.4}. close runs from 0, the whole picture, to 1, right up to who it looks at."},
    "patch": {"type": "object", "description": "Changes to a JSON scene for this shot alone."},
    "seconds": {**number(.1, 600), "description": "How much of the scene it shows. Defaults to what is left of it."},
    "speed": {**number(.05, 20), "description": "0.5 plays the shot at half speed, so it takes twice as long, and 2 at double speed. Its cues, titles and dialogue go along. Default 1."},
    "from": {**number(0, 3600), "description": "Second of the scene to start at."},
    "fade": {**number(0, 5), "description": "Seconds to blend in over the end of the shot before. The first shot fades in from black."},
    "cues": {**array(sound.CUE, 0, 64), "description": "Sound effects, timed from the start of this shot, so they move along with it."},
    "dialogue": {**array(sound.LINE, 1, 32), "description": "Spoken lines, timed from the start of this shot. A line may run on into the next one."},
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
        self.first, self.wrote, self.came, self.began = {}, set(), set(), time.time_ns()      # each file as it was when it was opened first
        sys.addaudithook(self.notice)

    def add(self, path):
        path = os.path.abspath(os.fsdecode(path))
        if self.first.get(path) is None:
            self.first[path] = stamp(path)
            with suppress(OSError, ValueError):
                if os.stat(path).st_ctime_ns > self.began:
                    self.came.add(path)

    def notice(self, event, args):
        if event == "open" and isinstance(args[0], (str, bytes, os.PathLike)):
            mode, flags = args[1], args[2] or 0
            writes = any(c in mode for c in "wax+") if isinstance(mode, str) else flags & (os.O_WRONLY | os.O_RDWR)
            if writes:
                self.wrote.add(os.path.abspath(os.fsdecode(args[0])))
            else:
                self.add(args[0])
        elif event == "ctypes.dlopen" and isinstance(args[0], str):
            self.add(args[0])
        elif event == "os.rename" and isinstance(args[1], (str, bytes, os.PathLike)):      # written by this process itself
            self.first.pop(os.path.abspath(os.fsdecode(args[1])), None)

    def files(self):
        for m in list(sys.modules.values()):
            if getattr(m, "__file__", None):
                self.add(m.__file__)
        found = set(self.first)-self.wrote
        away = tuple(str(Path(p).resolve())+os.sep for p in (sys.prefix, sys.base_prefix))+("/dev/", "/proc/", "/sys/", "/System/", "/usr/", "/Library/", "/private/var/db/", *MADE)
        return sorted(p for p in found if not p.endswith(".pyc") and not p.startswith(away) and not os.path.realpath(p).startswith(away)
                      and not os.path.isdir(p) and (p not in self.came or os.path.exists(p)))      # what came and went meanwhile is nobody's source

    def marks(self, files, folder):
        """What the files held when they were opened. One that somebody saved since counts as another, so the next run draws again."""
        return {short(p, folder): mark(p) if self.first.get(p) in (None, stamp(p)) else "changed" for p in files}


def stamp(path):
    try:
        s = os.stat(path)
        return s.st_size, s.st_mtime_ns
    except (OSError, ValueError):
        return None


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
    put(path, json.dumps(data, indent=2)+"\n")


# The list of shots.

def names(shots):
    """What each shot is called: its name, else its file. The second of a kind gets a number."""
    out = []
    for i, s in enumerate(shots):
        name = s.get("name") or (Path(s["scene"]).stem if isinstance(s["scene"], str) else f"shot {i+1}")
        out.append(next(n for n in (name, *(f"{name} {k}" for k in range(2, 999))) if n not in out))
    return out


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
    data = Script(file).data
    print(json.dumps([data["duration"], data["aspect"]]))


def watched(data, want, chosen=False):
    """Set the lens of a scene for a film. Where a scene has its own focus, only the shot itself can change it."""
    from .focus import PEOPLE
    if not isinstance(data, dict) or not isinstance(data.get("camera"), dict) or not isinstance(data.get("objects"), dict):
        return data
    views = [data["camera"], *(v for v in data.get("views", {}).values() if isinstance(v, dict))]
    own = any("focus" in v for v in views) or any(k.endswith(".focus") for k in data.get("tracks", {}))
    someone = lambda things: any(isinstance(q, dict) and (q.get("shape") in PEOPLE or isinstance(q.get("objects"), dict) and someone(q["objects"])) for q in things.values())
    people = someone(data["objects"])
    if own and not chosen or want in (True, "auto") and not people:
        return data
    keep = lambda v: {**{k: q for k, q in v.items() if k != "focus"}, **({} if want is False else {"focus": "auto" if want is True else want})}
    out = {**data, "camera": keep(data["camera"])}
    if data.get("views"):
        out["views"] = {k: keep(v) for k, v in data["views"].items()}
    if own:
        left = {k: v for k, v in out.pop("tracks", {}).items() if not k.endswith(".focus")}
        out.update({"tracks": left} if left else {})
    return out


def alive(file, known={}):
    """The place a picture became."""
    from . import places
    key = mark(file)
    if known.get(key) is None:
        name = read(places.HOME/"pictures.json").get(key)
        if not name or not (places.HOME/name/"reading.json").is_file():
            name = remember({key: places.take(file)})[key]
        known[key] = name
    return known[key]


def remember(made):
    """Note which place each picture became. Where another run was quicker, its place stays the one. Gives all that are known."""
    from . import places
    with alone(places.HOME/"pictures.json"):
        known = {**made, **{k: n for k, n in read(places.HOME/"pictures.json").items() if (places.HOME/n/"reading.json").is_file()}}
        write(places.HOME/"pictures.json", known)
    return known


def awake(files):
    """Read many pictures at once, each with a helper of its own, and build their places."""
    from . import places
    (ROOT/"takes"/"places").mkdir(parents=True, exist_ok=True)
    known = read(places.HOME/"pictures.json")
    new = {}
    for f in files:                                  # the same picture twice is one place, under its first name
        if not (known.get(mark(f)) and (places.HOME/known[mark(f)]/"built.json").is_file()):
            new.setdefault(mark(f), f)
    def one(file):
        done = subprocess.run(python(f"one_place; one_place({str(file)!r})"), capture_output=True, text=True)
        said = (done.stdout.strip().splitlines() or [""])[-1]
        if done.returncode or not said.startswith("{"):
            raise Problem(Path(file).name, (done.stderr.strip().splitlines() or ["This picture could not be read"])[-1])
        return json.loads(said)
    with ThreadPoolExecutor(max(1, min(4, os.cpu_count()//3))) as pool:
        made = list(pool.map(one, new.values()))
    for m in made:
        if "failed" in m:
            raise Problem(m["failed"]["path"], m["failed"]["message"])
    if made:
        remember({key: m["place"] for key, m in zip(new, made)})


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
    names = [alive(p) for p in pictures]
    long = [5.] if len(names) == 1 else [4.5, 5, 4, 5.5, 4, 4.5]
    shots = []
    for i, (p, camera) in enumerate(zip(pictures, places.direct(names))):
        stem = re.sub(r"[^\w .-]+", " ", unicodedata.normalize("NFC", p.stem)).strip(" ._-")[:40] or f"picture {i+1}"
        shots.append({"name": stem, "scene": str(p), "seconds": 6 if 0 < i == len(names)-1 else long[i % len(long)], "camera": camera, **({"fade": .5} if i and i % 4 == 0 else {})})
    shots[0]["fade"] = .6
    return {"title": folder.name.replace("-", " ").replace("_", " ").title(), "shots": shots, "sound": {"soundtrack": "auto"}, "fade_out": 1.2}


def by_name(doc, change):
    """Changes to single shots, given by their names. The rest of the list stays."""
    out = [dict(s) for s in doc.get("shots", [])]
    from .agent import merge
    at = {name: i for i, name in enumerate(names(out))}
    for name, q in change.items():
        new = isinstance(q, dict) and "scene" in q                       # the start of a name finds a shot, unless this can be a new one
        near = [n for n in at if n == name] or [n for n in at if not new and n.lower().startswith(str(name).lower())]
        if len(near) == 1:
            out[at[near[0]]] = q if q is None else merge(out[at[near[0]]], q)
        elif not new:
            raise Problem(f"set.shots.{name}", "Shots here: "+", ".join(at)+". A new one needs a scene")
        else:
            out.append({"name": name, **q})
    return [s for s in out if s is not None]


class Film:
    """film.json, checked and laid out in frames."""

    def __init__(self, folder, final=False, local=True, doc=None):
        self.folder, self.final, self.local, self.uses = Path(folder), final, local, []
        doc = self.doc = said(self.folder/"film.json") if doc is None else doc
        validate(doc, FILM, "film")
        self.fps = doc.get("fps", 60) if final else min(30, doc.get("fps", 60)) if doc.get("fps", 60) not in (50, 25) else 25
        codec, self.codec = doc.get("codec", "h264"), doc.get("codec", "h264") if final else "h264"
        # Everything is laid out in seconds and each edge then goes to the nearest frame. So the film is as long at any
        # frame rate, and what a draft was told also holds for the full size.
        frame = lambda t: int(t*self.fps+.5)
        self.shots, at, free = [], 0., 0.
        for i, (item, name) in enumerate(zip(doc["shots"], names(doc["shots"]))):
            one = self.source(item, f"film.shots[{i}]")
            lasts = max(one["seconds"]/one["speed"], 1/self.fps)
            fade = min(item.get("fade", 0), lasts, free if i else lasts)      # a fade waits for the one before it to end
            start = at-fade if i else 0.
            one.update(name=name, start=frame(start), fade=frame(at)-frame(start) if i else frame(fade), frames=frame(start+lasts)-frame(start))
            at, free = start+lasts, lasts-fade
            one["cues"] = [dict(c) for c in item.get("cues", [])]
            for k, cue in enumerate(one["cues"]):
                if cue["at"] >= one["seconds"]:
                    raise Problem(f"film.shots[{i}].cues[{k}].at", f"Choose a time before {one['seconds']:g}, the end of this shot")
                try:                                              # by the rules of any cue. Only at the start of the film nothing can lead up to it
                    sound.plan({"soundtrack": "effects", "cues": [dict(cue, at=cue["at"] or float(one["start"] > 0))]}, 3600)
                except Problem as exc:
                    raise Problem(f"film.shots[{i}].cues[{k}]"+exc.path.removeprefix("cues.0"), str(exc)) from None
            one["dialogue"] = [dict(c) for c in item.get("dialogue", [])]
            for k, line in enumerate(one["dialogue"]):
                if line["at"] >= one["seconds"]:
                    raise Problem(f"film.shots[{i}].dialogue[{k}].at", f"Choose a time before {one['seconds']:g}, the end of this shot")
                try:
                    sound.plan({"soundtrack": "effects", "dialogue": [line]}, 3600)
                except Problem as exc:
                    raise Problem(f"film.shots[{i}].dialogue[{k}]"+exc.path.removeprefix("dialogue.0"), str(exc)) from None
            self.shots.append(one)
        for i, s in enumerate(self.shots):
            for k, line in enumerate(s["dialogue"]):
                if s["start"]/self.fps+(line["at"]+line["duration"])/s["speed"] > at+1/24:
                    raise Problem(f"film.shots[{i}].dialogue[{k}].duration", "This line runs past the end of the film. Start it sooner, or give the last shot more seconds")
        self.frames, self.lasts = frame(at), at
        self.aspect = doc.get("aspect") or next((s["aspect"] for s in self.shots if s["aspect"]), "wide")
        self.size = doc.get("size", "full")
        self.wide, self.high = dimensions(dict(aspect=self.aspect), self.size)
        self.full = dict(wide=self.wide, high=self.high, codec=codec, fps=doc.get("fps", 60))
        if not final:                                 # small enough to come quickly, large enough to judge
            small = min(1, 720/min(self.wide, self.high))
            self.wide, self.high = (round(v*small/2)*2 for v in (self.wide, self.high))
        self.seconds = self.frames/self.fps
        for i, item in enumerate([doc, *doc["shots"]]):
            for k, one in enumerate(item.get("titles", [])):
                if one.get("at", 0) >= (self.shots[i-1]["seconds"] if i else self.lasts):
                    raise Problem((f"film.shots[{i-1}]" if i else "film")+f".titles[{k}].at", "Choose a time before the end")
        if codec == "hdr" and (doc.get("fade_out") or any(s["fade"] or s["kind"] == "movie" for s in self.shots)):
            raise Problem("film.codec", "HDR films are made of whole shots. Leave out fades and movies, or choose h264")

        want = doc.get("sound")
        self.heard = [self.find(want, "film.sound")] if isinstance(want, str) else [self.find(c["file"], f"film.sound.clips[{k}].file") for k, c in enumerate(want.get("clips", []))] if isinstance(want, dict) else []
        stem = self.folder.resolve().name
        whole = self.folder/(stem+(".mov" if codec.startswith("prores") else ".mp4"))
        small_ones = {word: self.folder/f"{stem}-{word}.mp4" for word in ("share", "phone")}
        self.movie, self.copies = (whole, small_ones) if final else (self.folder/"draft.mp4", {})
        self.sheet = self.folder/("look-final.jpg" if final else "look.jpg")
        self.apart(self.movie, whole, *small_ones.values(), self.sheet)
        for f in self.uses:
            if f.resolve().is_relative_to(work := (self.folder/"pieces").resolve()) and re.fullmatch(NOTES, f.resolve().relative_to(work).parts[0], re.I):
                raise Problem("film", f"Ashen keeps notes of its own in {f}, and the film uses that file. Give yours another place")

    def apart(self, *made):
        """Stop where something that Ashen makes would take the place of a file the film is made from."""
        for out in made:
            if out.exists() and any(out.samefile(f) for f in self.uses):
                raise Problem("film", f"Ashen makes {out.name} itself, and the film uses a file of that name. Rename that file")

    def find(self, name, path):
        file = Path(name).expanduser()
        file = file if file.is_absolute() else self.folder/file
        if not self.local and (file.suffix.lower() == ".py" or not file.resolve().is_relative_to(self.folder.resolve())):
            raise Problem(path, f"Python shots and files outside of {self.folder} are for the command line. Use ./run.sh agent film")
        if not file.is_file():
            raise Problem(path, f"There is no {name} beside film.json. Put it in {self.folder}")
        self.uses.append(file)
        return file

    def source(self, item, path):
        """How to draw one shot, and how long it is by itself. All that is said of a shot is in its own time, and `speed` is how fast that passes in the film."""
        from .agent import decode, load, merge, own_pictures
        from .schema import SCENE
        scene, start = item["scene"], item.get("from", 0)
        kind = Path(scene).suffix.lower() if isinstance(scene, str) else ""
        one = dict(kind="scene", aspect=None, look={**self.doc.get("look", {}), **item.get("look", {})}, **{"from": start},
                   speed=item.get("speed", 1), footsteps=item.get("footsteps", False), impacts=item.get("impacts", False))
        if kind in MOVIES:
            import media
            file = self.find(scene, path+".scene")
            about = media.info(file)
            whole = about["seconds"]
            one.update(kind="movie", file=str(file), sound=about["sound"])
        elif kind in PICTURES:
            from . import places
            file = self.find(scene, path+".scene")
            one["place"] = alive(file)
            camera = item.get("camera")
            camera = {"move": camera} if isinstance(camera, str) else camera
            if camera:
                reading = said(places.folder(one["place"])/"reading.json")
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
            one.update(kind="shot", file=str(file), longer=start+item.get("seconds", 0) > whole)
        else:
            try:
                old = decode(self.find(scene, path+".scene").read_bytes()) if kind == ".json" else load(scene)
            except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                raise Problem(path+".scene", f"{scene} is not whole JSON. {exc}") from None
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

    def draw(self, one, final):
        """What a helper needs to know to draw a shot. The same words mean the same picture."""
        look = dict(one["look"])
        look.setdefault("quality", "film")
        if look["quality"] == "film":
            look.setdefault("subframes", 24)
        if not final:
            look.setdefault("lighting", "raster")
            # As much blur as the full size, from fewer samples. Where the GPU makes them between two poses, many cost little.
            swept = hasattr(Renderer, "sweep")
            many = look.get("subframes", PRESETS[look["quality"]].get("subframes"))
            if many:                                  # a lens or a shutter without a number takes the few it needs
                look["subframes"] = min(12 if swept and look["lighting"] == "raster" else 4, many)
            look["scale"] = "native"
            if not swept:
                look["shutter"] = 0
            if look["lighting"] == "gi":
                look["gi_samples"] = min(4, look.get("gi_samples", 4))
            else:
                look.pop("gi_samples", None)
            look.pop("samples", None)
        told = ("kind", "file", "data", "from", *(["speed"] if one["speed"] != 1 else []), *(["seconds"] if one.get("longer") else []))      # its length only matters where it runs on past its own end
        return {k: one[k] for k in told if k in one} | {"look": look} | ({} if final else {"draft": True})

    def check(self):
        """Try what only the full size asks for before anything is drawn, so a draft already says what would stop it."""
        full = self.full
        for s in self.shots:
            if s["kind"] != "movie":
                look = {k: v for k, v in self.draw(s, True)["look"].items() if k not in ("aperture", "focus")}      # these are the same in a draft
                try:
                    resolve(dict(look, codec=full["codec"]), "render", self.size, full["wide"], full["high"], 1, full["fps"])
                except Problem as exc:
                    raise Problem(f"shot {s['name']}", str(exc)) from None
        for path, item in [("film", self.doc), *((f"film.shots[{i}]", s) for i, s in enumerate(self.doc["shots"]))]:
            for k, one in enumerate(item.get("titles", [])):
                try:
                    over(np.zeros((full["high"], full["wide"], 3), np.uint8), [_title(one)])
                except ValueError as exc:
                    raise Problem(f"{path}.titles[{k}]", str(exc)) from None

    def pieces(self):
        """Frames to draw, in runs of two seconds from the start of each shot that no cut or fade runs through. Counted
        that way, a change to one shot or to the end of the film leaves the pieces of the others as they are."""
        edges = {0, self.frames}
        for s in self.shots:
            edges |= {s["start"], s["start"]+s["fade"], s["start"]+s["frames"]}
        dim = round(self.doc.get("fade_out", 0)*self.fps)
        edges.add(max(0, self.frames-dim))
        edges = sorted(e for e in edges if 0 <= e <= self.frames)
        out = []
        for a, b in zip(edges, edges[1:]):
            on = [s for s in self.shots if s["start"] <= a and s["start"]+s["frames"] >= b]
            step = 2*self.fps
            cuts = [a, *range(a+step-(a-on[-1]["start"])%step, b, step), b]
            for c, d in zip(cuts, cuts[1:]):
                layers = [dict(shot=s["name"], at=c-s["start"], fade=[c-s["start"], s["fade"]] if c < s["start"]+s["fade"] else None) for s in on[-2:]]
                out.append(Piece(self, c, d-c, layers, [self.frames-c, dim] if dim and c >= self.frames-dim else None))
        return out

    @cached_property
    def titles(self):
        """The titles of the film and of each shot. In an upright film they are as large as each other where one had to give way."""
        lists = [item.get("titles", []) for item in (self.doc, *self.doc["shots"])]
        if self.full["high"] > self.full["wide"] and any(lists):
            with suppress(ValueError):                    # check() says what is wrong with a title
                laid = iter(alike([_title(t) for one in lists for t in one], self.full["wide"], self.full["high"]))
                return [[t if (f["text"], f["size"]) == (t["text"], t.get("size", .05)) else {**t, "laid": {"text": f["text"], "size": round(f["size"], 6)}} for t, f in zip(one, laid)] for one in lists]
        return lists

    def words(self, start, frames):
        """The titles that show in some frames, timed from the first of them."""
        out = []
        groups = [(self.titles[0], 0, self.frames, 1)]+[(titles, s["start"], s["start"]+s["frames"], s["speed"]) for titles, s in zip(self.titles[1:], self.shots)]
        for titles, a, b, speed in groups:
            for t in titles:
                first = a+round(t.get("at", 0)/speed*self.fps)
                last = min(b, first+round(t["seconds"]/speed*self.fps)) if "seconds" in t else b
                fade = round(t.get("fade", .35)*self.fps)
                if first < start+frames and last > start:             # where it is fully there, it does not matter since when or until when
                    out.append(dict({k: v for k, v in t.items() if k not in ("at", "seconds", "fade")}, show=[max(first-start, -fade), min(last-start, frames+fade), fade]))
        return out


def stands(note, folder):
    """Whether what a note was written about still stands: all that it was made from is as it was."""
    files = read(note).get("from")
    return bool(files) and all(mark(long(p, folder)) == m for p, m in files.items() if not long(p, folder).startswith(MADE))


class Piece:
    def __init__(self, film, start, frames, layers, dim):
        self.film, self.start, self.frames, self.layers, self.dim = film, start, frames, layers, dim
        shots = {s["name"]: s for s in film.shots}
        self.job = dict(size=[film.wide, film.high], name=film.size, fps=film.fps, codec=film.codec, draws=[film.draw(shots[l["shot"]], film.final) for l in layers])
        if RGB16:
            self.job["rgb16"] = True  # invalidate older RGB8 pieces on Linux
        self.task = dict(frames=frames, layers=[{k: l[k] for k in ("at", "fade")} for l in layers], dim=dim)
        if words := film.words(start, frames):
            self.task["words"] = words
        # A film keeps its pieces where the folder it lies in is moved.
        told = dict(self.job, draws=[dict(d, file=short(d["file"], film.folder)) if "file" in d else d for d in self.job["draws"]])
        said = json.dumps([told, self.task], sort_keys=True)
        self.group = sha256(json.dumps(told, sort_keys=True).encode()).hexdigest()[:20]
        self.key = sha256(said.encode()).hexdigest()[:20]
        self.file = film.folder/"pieces"/f"{self.key}{'.mov' if film.codec.startswith('prores') else '.mp4'}"
        self.shot = layers[-1]["shot"] if layers else ""

    def good(self):
        """Whether it is drawn and everything it was made from is still the same."""
        return self.file.is_file() and stands(self.file.with_suffix(".json"), self.film.folder)


# A helper draws the pieces of one shot and is gone.

def helper():
    """Read one job, then one piece a line. Answer each with a line."""
    seen = Seen()
    out = os.fdopen(os.dup(1), "w")
    os.dup2(2, 1)
    said = lambda **words: print(json.dumps(words), file=out, flush=True)
    open_ = []
    try:
        from encode import stream
        ready = []                                    # shots that stand open, for a blend that needs one of them next
        for line in sys.stdin:
            task = json.loads(line)
            if "draws" in task:
                job, (w, h) = task, task["size"]
                draws = []
                for one in job["draws"]:              # each stands for one layer, also where a shot blends into itself
                    k = next((k for k, (q, _) in enumerate(ready) if q == one), None)
                    draws.append(_Drawn(one, job, open_) if k is None else ready.pop(k)[1])
                ready = list(zip(job["draws"], draws))
                for d in draws:
                    if d.file:
                        seen.add(d.file)
                seen.files()
                said(ready=True)
                continue
            file, start = Path(task["file"]), time.time()
            hdr = job["codec"] == "hdr"
            file.with_suffix(".json").unlink(missing_ok=True)
            new = file.parent/WORK/file.name
            new.unlink(missing_ok=True)
            def frame(t):
                return _blend(draws, task, round(t*job["fps"]), job["fps"], hdr)
            shown = {}
            if job.get("rgb16"):
                from encode import encoding_plan
                shown = {"codec": job["codec"], "encoding": encoding_plan(job["codec"], w, h, job["fps"])}
            with live.Live(doing="piece", folder=str(file.parent.parent), piece=task["key"], frames=task["frames"], fps=job["fps"], width=w, height=h) as now:
                watched = now(frame)
                if shown:
                    watched.plan = shown
                stream(new, watched, task["frames"], job["fps"], w, h, **_codec(job["codec"]))
            os.replace(new, file)
            own = {os.path.abspath(d.file) for d in draws if d.file}
            files = [f for f in seen.files() if f in own or not Path(f).is_relative_to(file.parent)]
            write(file.with_suffix(".json"), {"frames": task["frames"], "seconds": round(time.time()-start, 2), "from": seen.marks(files, file.parent.parent)})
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
        self.first, self.size, self.file = draw["from"], job["size"], draw.get("file")
        self.fps = job["fps"]/draw.get("speed", 1)                             # frames in a second of the shot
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
        elif getattr(shot, "soft", False) and look.get("subframes") in (4, 12, 24):
            look["subframes"] = 32 if look["subframes"] == 24 else 16 if getattr(shot, "places", None) else max(8, look["subframes"])                   # a soft edge is many sharp ones
        if getattr(shot, "has_focus", False) and not getattr(shot, "soft", False) and look.get("subframes", 4) > 1:
            look.setdefault("aperture", 6)
        plan, settings = resolve(dict(look, codec=job["codec"]), "render", job["name"], w, h, 1, self.fps)
        shot.data["duration"] = max(shot.data["duration"], self.first+draw.get("seconds", 0))
        self.draw = Drawing(shot, plan, settings, (w, h), job["name"], running=draw.get("draft", False))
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
        index = media.frame_index(self.file) if hasattr(media, "frame_index") else None
        about = index[0] if index is not None else media.info(self.file)
        scale = max(w/about["width"], h/about["height"])
        full = max(w, round(about["width"]*scale)), max(h, round(about["height"]*scale))
        x, y = (full[0]-w)//2, (full[1]-h)//2
        def times():
            i = k
            while True:
                yield min(self.first+i/self.fps, about["seconds"])
                i += 1
        options = {"rgb16": True} if RGB16 else {}
        if index is not None:
            yield from media.frames(self.file, *full, at=times(), index=index, crop=(x, y, w, h), lookahead=True, **options)
            return
        for image in media.frames(self.file, *full, at=times(), **options):
            yield np.ascontiguousarray(image[y:y+h, x:x+w])


def _title(one):
    told = title(**{k: tuple(v) if isinstance(v, list) else v for k, v in one.items() if k not in ("at", "seconds", "fade", "show", "laid")})
    return dict(told, **one.get("laid", {}))


def _fade(images, share, dim):
    """Blend SDR frames in strips so the float32 workspace stays small at 4K."""
    first = images[0]
    out = np.empty(first.shape, first.dtype)
    rows = max(1, 65536 // first.shape[1])
    weight = np.float32(1-share if len(images) == 2 else share)
    for y in range(0, len(first), rows):
        strip = slice(y, y+rows)
        pixels = first[strip]*weight
        if len(images) == 2:
            pixels += images[1][strip]*np.float32(share)
        if dim != 1:
            pixels *= np.float32(dim)
        np.rint(pixels, out=out[strip], casting="unsafe")
    return out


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
            words.append(_title(dict(one, opacity=one.get("opacity", 1)*part)))
    if hdr or (len(layers) == 1 and share[0] == 1 and dim == 1):
        return (lambda: over(started[-1](), words)) if words else started[-1]

    def mixed():
        images = [f() for f in started]
        if not words:
            return _fade(images, share[-1], dim)
        # Titles go on the rounded picture, before the final fade to black.
        out = over(_fade(images, share[-1], 1), words)
        return out if dim == 1 else _fade([out], dim, 1)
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
    shows = {p.group: p.job["draws"] for p in pieces}
    busy, lock, failed, live = {g: 0 for g in waiting}, threading.Lock(), [], set()
    tempo = []

    def pick():
        with lock:
            free = sorted((g for g, left in waiting.items() if left and not busy[g]), key=lambda g: len(shows[g]))      # shots first, then the blends between them
            shared = [g for g, left in waiting.items() if len(left) > 1]
            if failed or not (free or shared):
                return None
            g = free[0] if free else max(shared, key=lambda g: len(waiting[g])/(1+busy[g]))
            busy[g] += 1
            return g

    def take(g):
        with lock:
            return waiting[g].pop(0) if waiting[g] and not failed else None

    def onward(g):
        """The blend into or out of a shot, for the helper that already has the shot open."""
        with lock:
            k = next((k for k, left in waiting.items() if left and not busy[k] and len(shows[k]) > len(shows[g]) and all(d in shows[k] for d in shows[g])), None)
            if k and not failed:
                busy[g] -= 1
                busy[k] += 1
                return k

    def slot():
        while (g := pick()) is not None:
            first = take(g)
            if first is None:
                with lock:
                    busy[g] -= 1
                continue
            tries = 0
            while first is not None and not failed:
                with lock:
                    if failed:
                        break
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
                        if piece is None and (blend := onward(g)):
                            g = blend
                            piece = take(g)
                            hello = ask(worker, piece.job) if piece else None
                except Exception as exc:
                    with lock:
                        failed.append(exc)
                        for other in live:                   # nothing the others draw can finish this film
                            other.kill()
                finally:
                    with lock:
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
                    # A shot's cues were checked with the shot. As `Made` they do not count towards what one list may hold.
                    long_ = {"duration": min(12, c["duration"]/s["speed"])} if "duration" in c else {}
                    cues.append(sound.Made({k: v for k, v in c.items() if k not in ("count", "every")}, **long_, at=min(round(at/s["speed"]+s["start"]/film.fps, 5), film.lasts-.001), exact=c not in made))
    return sorted(cues, key=lambda c: c["at"])


def lines(film):
    """What is spoken in every shot, in film time."""
    return [sound.Made(c, at=round(c["at"]/s["speed"]+s["start"]/film.fps, 5), duration=c["duration"]/s["speed"]) for s in film.shots for c in s["dialogue"]]


def bare(cues):
    """The cues as the mix takes them."""
    return [type(c)({k: v for k, v in c.items() if k != "exact"}) for c in cues]


def planned(film, cues):
    """The film's sound, checked: the plan of a mix, a score(t), or None for a silent film."""
    want, spoken = film.doc.get("sound"), lines(film)
    if want is False or (want is None and not (cues or spoken)):
        return None
    if isinstance(want, str) and Path(want).suffix.lower() == ".py":
        from .direct import Script
        file = film.heard[0]
        with redirect_stdout(sys.stderr):
            score = Script(file, sound=True).score
        if not callable(score):
            raise Problem("film.sound", f"Define score(t) in {file.name}")
        return score
    options = dict(want) if isinstance(want, dict) else dict(clips=[dict(file=want, at=0)], soundtrack="effects") if isinstance(want, str) else dict(soundtrack="auto" if want else "effects")
    if "clips" in options:
        options["clips"] = [dict(c, file=str(f)) for c, f in zip(options["clips"], film.heard)]
    if options.get("soundtrack") == "off":
        options["soundtrack"] = "effects"                     # no music, and what happens is still heard
    options.setdefault("soundtrack", "effects" if any(options.get(k) for k in ("cues", "clips", "parts", "dialogue")) else "auto")
    options["cues"] = [*options.get("cues", []), *bare(cues)]
    if spoken:
        options["dialogue"] = [*options.get("dialogue", []), *spoken]
    if options["soundtrack"] == "effects" and not any(options.get(k) for k in ("cues", "clips", "parts", "dialogue")):
        return None
    spec = sound.plan(options, film.lasts)
    return dict(spec, seconds=film.seconds, cues=sorted(spec["cues"], key=lambda c: c["at"]))


def track(film, plan, cues):
    """The whole film's sound in blocks, or None for a silent one."""
    if plan is None:
        return None
    if callable(plan):
        from .audio import scored
        blocks, spoken = scored(plan, film.seconds), lines(film)
        if spoken:
            blocks = sound.duck(blocks, spoken, .72)
        if cues:
            blocks = sound.layer(blocks, bare(cues), 1, 633, round(film.seconds*sound.RATE))
        return sound.limited(sound.finish(blocks, dict(seconds=film.seconds, dialogue=spoken)) if spoken else blocks)
    cuts = [s["start"]/film.fps for s in film.shots[1:]]
    parts = {"music": [], "effects": []}
    whole = list(sound.mixed(dict(plan), cuts, parts=parts))
    if isinstance(film.doc.get("sound"), str):
        return sound.limited(whole)
    from .watch import heavy, overall
    # As loud as films online, unless that asks for more than a quiet piece can bear. That goes by the mix at its normal
    # strength, so music or effects that are turned down stay down. What is turned up only moves ahead of the rest.
    usual, edges = whole, np.cumsum([len(b) for b in whole])[:-1]      # a mix with clips comes in blocks of its own
    for part, level in ((parts[k], plan.get(k, 1)) for k in parts):
        if part and 0 < level < 1:
            usual = [b+p*np.float32(1/level-1) for b, p in zip(usual, np.split(np.concatenate(part), edges))]
    loud = max(overall(heavy(mix, sound.RATE)) for mix in ((whole,) if usual is whole else (whole, usual)))
    lift = 10**(min(9, -14.5-loud)/20) if any(b.any() for b in whole) else 1
    return sound.limited(b*np.float32(lift) for b in whole)


WORK = ".unfinished"                          # in `pieces`: what a run is making. Only the run that has lead.lock touches it
NOTES = r"(last|now|draft|final)\.json|(lead|log)\.txt|(lead|wanted)\.lock|(seen-)?[0-9a-f]{20}\..+|"+re.escape(WORK)      # all else it writes in there


def made_here(folder):
    """The names of what Ashen put into the folder of a film, which can be somebody's own folder."""
    if note := read(folder/".made.json"):
        return {*note["files"], "pieces"}
    older = read(folder/"pieces"/"made.json").get("files", [])      # an older Ashen noted only its movies
    return {*(name for name in older if (folder/name).exists()), *(["pieces"] if older else [])}


def own(folder, *names, **more):
    """Note what else in the folder of a film is Ashen's."""
    with alone(folder/"pieces"/"made"):
        write(folder/".made.json", {**read(folder/".made.json"), "files": sorted({*made_here(folder), *names}), **more})


def free(file):
    """Stop where something stands that was not made here. In takes/films, or where an older Ashen drew, it can still be one
    of Ashen's that nobody noted, so there a file gets another name and the film goes on."""
    folder = file.parent
    if not file.exists() or file.name in made_here(folder):
        return
    if file.is_dir() or not (folder.resolve().parent == FILMS.resolve() or (folder/"pieces"/"made.json").is_file()):
        raise Problem("film", f"{file} is already there and was not made here. Move or rename it")
    aside = next(q for k in range(1, 9999) if not os.path.lexists(q := file.with_stem(f"{file.stem}-before"+f"-{k}"*(k > 1))))
    file.rename(aside)
    print(f"{file} was there and nothing says that Ashen made it. It is kept as {aside.name}.", file=sys.stderr, flush=True)


def publish(fresh, to):
    """Put something finished into the folder of a film."""
    with alone(to.parent/"pieces"/"made"):
        free(to)
        own(to.parent, to.name)
        os.replace(fresh, to)
    return str(to)


def lead(folder, final, local, run):
    """Draw, join and watch one film, as it is told on stdin. Runs on by itself, so nobody has to wait for it. It was
    started with lead.lock open, which says that it runs for as long as it does."""
    folder, final = Path(folder), final == "final"
    work = folder/"pieces"
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(Stopped()))
    state = dict(run=run, pid=os.getpid(), final=final, began=time.time())
    note = work/("final.json" if final else "draft.json")
    try:
        shutil.rmtree(work/WORK, ignore_errors=True)              # from a film that was stopped
        (work/WORK).mkdir()
        film = Film(folder, final, local, json.load(sys.stdin))
        state["film"] = plan_key(film)
        write(work/"now.json", state)
        film.check()
        cues = heard(film)
        plan = planned(film, cues)
        pieces = film.pieces()
        todo = list({p.key: p for p in pieces if not p.good()}.values())      # the same picture twice is drawn once
        frames = sum(p.frames for p in todo)
        state.update(pieces=len(pieces), new=len(todo), drawn=0, doing="drawing", fps=film.fps, size=[film.wide, film.high],
                     parts=[dict(key=p.key, shot=p.shot, start=p.start, frames=p.frames, done=all(p.key != q.key for q in todo)) for p in pieces])
        write(work/"now.json", state)

        def progress(piece, tempo):
            state["drawn"] += 1
            for part in state["parts"]:
                part["done"] |= part["key"] == piece.key
            done = sum(n for n, _, _ in tempo)
            state["left"] = round((time.time()-state["began"])/done*(frames-done))
            write(work/"now.json", state)

        with (work/"log.txt").open("w") as log:
            looking = threading.Thread(target=glances, args=(film, log), daemon=True)      # while the pictures are drawn
            looking.start()
            if todo:
                crew(film, todo, log, progress)
            looking.join()
        state.update(doing="joining", left=0)
        write(work/"now.json", state)
        result = finish(film, pieces, state, cues, plan)
        write(note, dict(result, run=run, film=state["film"], drew=len(todo), pieces=len(pieces), took=round(time.time()-state["began"], 1),
                         made=[p.key for p in pieces]))
        keep = {p.key for p in pieces} | set(read(work/("draft.json" if final else "final.json")).get("made", []))
        for old in work.glob("*.*"):
            if re.fullmatch(r"[0-9a-f]{20}", old.stem) and old.stem not in keep:
                old.unlink()
        seen = {note for _, _, note in glimpses(film)}
        for old in work.glob("seen-*.json"):
            if re.fullmatch(r"seen-[0-9a-f]{20}", old.stem) and old not in seen:
                old.unlink()
    except Stopped:
        pass
    except Exception as exc:
        from .agent import failure
        import traceback
        traceback.print_exc()
        write(note, dict(run=run, film=state.get("film"), failed=failure(exc)))
    finally:
        live.sweep()
        shutil.rmtree(work/WORK, ignore_errors=True)
        if read(work/"now.json").get("pid") == os.getpid():
            (work/"now.json").unlink(missing_ok=True)


def plan_key(film):
    return sha256(json.dumps([{k: v for k, v in film.doc.items() if k != "fine"}, [p.key for p in film.pieces()], film.final], sort_keys=True).encode()).hexdigest()[:20]


def finish(film, pieces, state, cues, plan):
    import media
    from . import watch
    movie, work = film.movie, film.folder/"pieces"
    with redirect_stdout(sys.stderr):
        blocks = track(film, plan, cues)
        fresh = work/WORK/movie.name
        media.join([p.file for p in pieces], fresh, blocks)
    files = dict(movie=publish(fresh, movie))
    if film.final:
        state["doing"] = "making copies"
        write(work/"now.json", state)
        files.update(copies(movie, film, media))
    state["doing"] = "watching"
    write(work/"now.json", state)
    known = facts(film, cues)
    told_ = watch.film(movie, work/WORK/film.sheet.name, **known)
    return {**files, **told_, "look": publish(work/WORK/film.sheet.name, film.sheet), "known": known}


def facts(film, cues):
    """What is known about a film before it is watched."""
    return dict(shots=shown(film), cues=cues, silent=film.doc.get("sound") is False, fade_out=film.doc.get("fade_out", 0),
                title=film.doc.get("title", film.movie.stem), known=noticed(film))


def copies(movie, film, media):
    """One to share if the film itself is too large for that, and one for a phone."""
    made, big = {}, movie.stat().st_size/2**20
    small = film.high*min(1, 1080/min(film.wide, film.high))
    for word, limit, height in (("share", 480, film.high), ("phone", max(6, min(28, film.seconds*.47)), small)):
        if big <= limit and not film.codec.startswith("prores"):
            made[word] = str(movie)                   # small enough as it is
            continue
        to = film.copies[word]
        fresh = film.folder/"pieces"/WORK/to.name
        for less in (1, 2/3, 1/2, 1/3):               # a long film fits when it is smaller, or not at all
            fresh.unlink(missing_ok=True)
            try:
                media.copy(movie, fresh, height=round(height*less/2)*2, megabytes=limit)
            except Problem as exc:
                if exc.path != "megabytes":
                    raise
                continue
            made[word] = publish(fresh, to)
            break
    return made


# What an agent talks to.

def running(folder):
    """What the run that draws this film says of itself, or None."""
    return (read(folder/"pieces"/"now.json") or None) if taken(folder/"pieces"/"lead.lock") else None


def begin(film, key):
    """Start a run that goes on by itself. It gets the lock from here, so there is no moment in which nobody has it."""
    work, run, final = film.folder/"pieces", os.urandom(6).hex(), film.final
    lock = hold(work/"lead.lock", film.folder.name, 20)
    try:
        for out in (film.movie, film.sheet, *film.copies.values()):
            free(out)
        write(work/"last.json", {"run": run})
        for old in (noted(film), work/"now.json"):
            old.unlink(missing_ok=True)
        # It draws the list as it was checked, whatever somebody writes there from now on.
        with (work/"lead.txt").open("w") as log, tempfile.TemporaryFile("w+") as listed:
            json.dump(film.doc, listed)
            listed.seek(0)
            from .update import locks                                          # nobody exchanges the engine while it starts
            lead_ = subprocess.Popen(python(f"lead; lead({str(film.folder)!r}, {'final' if final else 'draft'!r}, {film.local}, {run!r})"), stdin=listed,
                                     stdout=log, stderr=log, start_new_session=True, pass_fds=[lock.fileno(), *locks()])
        write(work/"now.json", dict(run=run, pid=lead_.pid, final=final, film=key, began=time.time(), doing="starting"))
    finally:
        lock.close()
    return run


def noted(film):
    """Where a run writes what came of it."""
    return film.folder/"pieces"/("final.json" if film.final else "draft.json")


def validated(doc):
    validate(doc, FILM, "set")
    return doc


def halt(folder, now):
    """End a run and all its helpers."""
    for kind, patience in ((signal.SIGTERM, 2), (signal.SIGKILL, 10)):          # the second also finds a helper the first one missed
        with suppress(OSError):
            os.killpg(now["pid"], kind)
        until = time.time()+patience
        while taken(folder/"pieces"/"lead.lock") and time.time() < until:
            time.sleep(.02)


def end(folder, now):
    """Stop a run and leave word of it for whoever waits."""
    halt(folder, now)
    with suppress(OSError):
        write(folder/"pieces"/("final.json" if now.get("final") else "draft.json"), dict(run=now.get("run"), film=now.get("film"), stopped=time.time()))


def current(film):
    """What came of a film, if it is drawn and nothing it was made from has changed since."""
    done = read(noted(film))
    if (done.get("film") == plan_key(film) and "movie" in done and film.movie.is_file() and all(p.good() for p in film.pieces())
            and max((f.stat().st_mtime for f in film.heard), default=0) <= film.movie.stat().st_mtime):
        return done


def gallery(name, listing=False):
    """The folder of pictures a name stands for, or None. A film that already goes by a plain name comes first, and so
    does a list of shots for a folder that has no film of its pictures yet."""
    path = Path(name).expanduser()
    if listing and not read(_shown_as(path)/"film.json").get("shots"):
        return None
    if path.is_dir() and not (path/"film.json").is_file() and pictures_in(path)[0] and (
            "/" in name or not any((home/name/"film.json").is_file() for home in (FILMS, ROOT/"examples"))):
        return path.resolve()


def _shown_as(pictures):
    """Where the film of a folder of pictures lies. The pictures stay alone. Where another film has the name, it gets a longer one."""
    pictures = pictures.resolve()
    name = slug(pictures.name, "pictures", 47, capitals=True)
    longer = FILMS/f"{name[:38]}-{sha256(str(pictures).encode()).hexdigest()[:8]}"
    return longer if (longer/"film.json").is_file() or not _shows(FILMS/name, pictures) else FILMS/name


def _shows(film, pictures):
    """Whether a film is the one of a folder of pictures, or still nobody's. An older one only tells by its shots."""
    if source := read(film/".made.json").get("pictures"):
        return source == str(pictures)
    shots = read(film/"film.json").get("shots")
    return not shots or any(Path(s["scene"]).parent == pictures for s in shots if isinstance(s, dict) and isinstance(s.get("scene"), str))


def place(name, local=True, listing=False):
    """The folder of a film, from its name, its folder or its film.json."""
    path = Path(name).expanduser()
    if not local:
        pass
    elif path.name == "film.json":
        return path.resolve().parent
    elif given := gallery(name, listing):
        return _shown_as(given)
    elif path.is_dir() and ("/" in name or (path/"film.json").is_file()):
        return path.resolve()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,47}", name):
        raise Problem("film", "Name the film with letters, digits, - and _, or pass its folder")
    if any(p.is_symlink() for p in (FILMS.parent, FILMS, FILMS/name, FILMS/name/"film.json", FILMS/name/"pieces")):
        raise Problem("film", "A link stands where the film should be. Pass its real folder on the command line")
    return FILMS/name


def advance(name, change=None, final=False, near=None, wait=None, stop=False, way="cli", begins=True):
    """Take a film one step further. Every answer has the same fields. Without `begins` it only says how the film stands."""
    from .agent import merge, second
    local = way == "cli"
    listing = isinstance((change or {}).get("shots"), list)
    folder = place(name, local, listing)
    given = gallery(name, listing) if local else None
    name = folder.name if given else name
    call = {"film": name}

    def go(**more):
        words = {**call, **more}
        if way == "mcp":
            return {"tool": "ashen_film", "arguments": words}
        if way == "call":
            return {"action": "film", **words}
        flags = "".join(f" --{k}" if v is True else f" --{k} {shlex.quote(v if isinstance(v, str) else json.dumps(v, ensure_ascii=False))}" for k, v in more.items())
        return f"./run.sh agent film {shlex.quote(str(name))}{flags}"

    listed, work = folder/"film.json", folder/"pieces"
    if local and folder.is_dir() and folder.parent != FILMS.resolve() and folder.parent != FILMS and not listed.exists() and not (change or {}).get("shots"):
        raise Problem("film", f"{folder} holds no film.json and no pictures. Pass a folder of pictures, or a name such as harbor for a new film. "
                              "To keep a film in this folder, list its shots with set, such as {\"shots\": [{\"scene\": \"open.json\"}]}")
    if not work.is_dir() or {p.name for p in work.iterdir()}-{".film.lock", ".made.lock", ".DS_Store"}:
        free(work)
    work.mkdir(parents=True, exist_ok=True)
    empty = lambda: not (listed.exists() and said(listed).get("shots"))
    pictures, left_out = pictures_in(given) if given and empty() else (None, None)
    sent = (change or {}).get("shots")
    beside = [Path(s["scene"]).expanduser() for s in (sent.values() if isinstance(sent, dict) else sent if isinstance(sent, list) else []) if isinstance(s, dict) and isinstance(s.get("scene"), str) and Path(s["scene"]).suffix.lower() in PICTURES]
    beside = [p if p.is_absolute() else folder/p for p in beside]
    # Reading pictures is slow, so it is done before the film is held.
    awake((pictures or [])[:200]+[p for p in beside if p.is_file() and (local or p.resolve().is_relative_to(folder.resolve()))])
    until, patience = time.time()+(wait if wait is not None else 40 if way == "mcp" else 90), 30 if way == "mcp" else 600
    run = done = older = None
    fresh = started = False
    asked, wanted = final, None
    with alone(work/"film", patience):                       # whoever changes, starts or stops a film does it by itself
        if given and _shown_as(given) != folder:             # another folder took the name a moment ago
            return advance(str(given), change, final, near, wait, stop, way, begins)
        if not (folder/".made.json").is_file() or given and not read(folder/".made.json").get("pictures"):
            own(folder, **({"pictures": str(given)} if given else {}))
        now = running(folder)
        if stop and now:
            end(folder, now)
        if local and folder == FILMS/name and not listed.exists() and (ROOT/"examples"/name/"film.json").is_file():
            copied(ROOT/"examples"/name, folder, "film.json", "pieces", "*.mp4", "*.jpg")
        if pictures and empty():
            write(listed, validated({**from_pictures(folder, pictures[:200]), **{k: v for k, v in (said(listed) if listed.exists() else {}).items() if k != "shots"}}))
        if not listed.exists():
            write(listed, {"title": folder.name.replace("-", " ").replace("_", " ").title(), "shots": []})
        if change:
            doc = said(listed)
            if isinstance(sent, dict):
                validate(doc, FILM, "film")
                change = {**change, "shots": by_name(doc, sent)}
            doc = validated(merge(doc, change))
            film = Film(folder, final, local, doc)            # whatever is wrong with it, the list stays as it was
            write(listed, doc)
        else:
            film = Film(folder, final, local)
        if film.shots and near is None and not stop:
            soon = time.time()+2
            while (waited := taken(work/"wanted.lock", shared=True)) and not now and begins and time.time() < soon:
                time.sleep(.05)                               # a full size was just finished, and whoever waited for it reads what came of it
            if asked:                                         # held until this returns, so that a change of somebody else lets the full size finish
                wanted = (work/"wanted.lock").open("ab")
                fcntl.flock(wanted, fcntl.LOCK_SH)
            if now:
                full = Film(folder, True, local, film.doc) if now.get("final") else None
                same = now.get("film") == plan_key(full or film)
                if full and (same or waited or not (change or asked)):      # nothing stops a full size that somebody waits for
                    film, final, older = full, True, not same
                elif full or not same:
                    if begins:
                        halt(folder, now)
                    now = None
            if now:
                run = now.get("run")
            else:
                failed = read(noted(film))
                if "failed" in failed and "told" not in failed and failed.get("film") in (None, plan_key(film)):      # it failed while nobody waited
                    told(noted(film), failed)
                done = current(film)
                if not (done or final or change) and (work/"final.json").is_file() and (done := current(full := Film(folder, True, local))):
                    film, final = full, True                  # the full size is there, so nobody asks for a draft of it
                fresh = done is not None
                if not done and begins:
                    run, started = begin(film, plan_key(film)), True
    answer = dict(film=folder.name, folder=str(folder), ready=False, seconds=round(film.seconds, 3),
                  shots=[dict(name=s["name"], start=round(s["start"]/film.fps, 3), seconds=round(s["frames"]/film.fps, 3), **({"place": s["place"], "camera": (item["camera"]["move"] if isinstance(item.get("camera"), dict) else item.get("camera")) or "push"} if "place" in s else {})) for s, item in zip(film.shots, film.doc["shots"])])
    if left_out:
        answer["left_out"] = left_out[:20]
    more = {"final": True} if final else {}
    if stop:
        more = {"final": True} if final or now and now.get("final") else {}
        return dict(answer, do=("Stopped. Finished pieces are kept" if now else "Nothing was being drawn. Finished pieces are kept")+", so the next run goes on from here.", next=go(**more))
    if not film.shots:
        ways = "Have pictures? Pass their folder, ./run.sh agent film FOLDER, and every one becomes a living shot. Otherwise write" if sys.platform == "darwin" else "Write"
        return dict(answer, do=f"{ways} the shots as JSON scenes or Python files in {folder}, then list them with set. `example` shows two. "
                    "A scene can also be a built-in such as halo, or a movie.", example=EXAMPLE, next=go(set={"shots": [{"name": "open", "scene": "halo", "seconds": 3}]}))
    if near is not None:
        from . import watch
        if not (movie := film.movie if film.movie.is_file() else latest(folder)):
            raise Problem("near", "Draw the film first, then look closer")
        shot = next((s for s in answer["shots"] if s["name"] == near), None)
        if shot is None and second(str(near)) is None:
            raise Problem("near", "Give a second of the film or a shot: "+", ".join(s["name"] for s in answer["shots"]))
        look = folder/"near.jpg"
        film.apart(look)
        fresh = work/f"{NEW}{os.urandom(6).hex()}-near.jpg"
        try:
            watch.close(movie, fresh, shot=shot, at=None if shot else second(str(near)))
            publish(fresh, look)
        finally:
            fresh.unlink(missing_ok=True)
        return dict(answer, look=str(look), do="Look at the picture, change what is wrong and run next.", next=go(**more))

    if not (done or run):
        return dict(answer, do="What was drawn is from before its last change. Run next to draw it as it is now.", next=go(**more))

    def again():
        out = advance(name, final=asked, wait=max(0, until-time.time()), way=way, begins=False)
        return out if not begins else dict(out, do="While you waited, another run of Ashen changed this film or asked for its other size. This is how it stands now. "+out["do"])

    try:
        while not done and time.time() < until:
            if (note := read(noted(film))).get("run") == run:
                done = note
            elif (running(folder) or {}).get("run") == run:
                time.sleep(.2)
            else:
                with alone(work/"film", patience):            # so no run is about to start or to stop
                    note, last = read(noted(film)), read(work/"last.json").get("run")
                if note.get("run") == run:
                    done = note
                elif last != run:
                    return again()
                elif (log := work/"lead.txt").is_file() and log.stat().st_size:
                    raise Problem("film", f"Drawing stopped early. See {log}")
                else:
                    raise Problem("film", "Something ended the drawing before it was done. Finished pieces are kept, so run this again to go on")
    except KeyboardInterrupt:
        if way == "mcp":
            raise
        with alone(work/"film"):
            if ours := started and (now := running(folder)) and now.get("run") == run:
                end(folder, now)
        print("Stopped. Finished pieces are kept, so the next run goes on from here." if ours else f"The film goes on drawing by itself. To stop it run {go(stop=True)}", file=sys.stderr)
        signal.signal(signal.SIGINT, signal.SIG_DFL)
        os.kill(os.getpid(), signal.SIGINT)
    if not done:
        now = running(folder) or {}
        left = now.get("left")
        drawing = dict(doing=now.get("doing", "starting"), drawn=now.get("drawn", 0), of=now.get("new", 0), **({"seconds_left": left} if left else {}))
        about = f", about {max(1, round(left/60))} min left" if left else ""
        if older:
            return dict(answer, drawing=drawing, do=f"The full size is being drawn as the film was before its last change{about}. It is left to finish{' for whoever waits for it' if waited else ''}, and after that next draws the change. To draw the change now, run stop first.",
                        next=go(**({"final": True} if asked else {})), stop=go(stop=True))
        return dict(answer, drawing=drawing, do=("The full size is being drawn. " if final else "")+f"It goes on drawing by itself{about}. Run next to see how far it is.", next=go(**more))
    if "stopped" in done:
        return dict(answer, do="This film was stopped by another run of Ashen while you waited. Finished pieces are kept, so next goes on from here.", next=go(**more))
    if older and begins:                                      # now it is the turn of the film as it is
        if wanted:
            wanted.close()
        return advance(name, final=asked, wait=max(0, until-time.time()), way=way)
    if "failed" in done:
        told(noted(film), done)
    if done["film"] != plan_key(film):
        return again()
    fine = set(film.doc.get("fine", []))
    found = [f for f in done["found"] if f["id"] not in fine]
    here = {k: str(folder/Path(done[k]).name) for k in ("movie", "share", "phone", "look") if k in done}      # also when the folder was moved since
    answer.update(here, **({"sound": done["sound"]} if "sound" in done else {}),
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
        answer["picture"] = {"tool": "ashen_bring", "arguments": {"picture": lively["place"]}} if way == "mcp" else {"action": "bring", "picture": lively["place"]} if way == "call" else f"./run.sh agent bring {shlex.quote(str(lively['place']))}"
    if final:
        give = " ".join(f"{answer[k]} is the {w}." for k, w in (("share", "copy to share"), ("phone", "small one for a phone")) if answer.get(k, answer["movie"]) != answer["movie"])
        since = " Another run of Ashen has changed the film since, and next draws it as it is now." if {**read(listed), "fine": 0} != {**film.doc, "fine": 0} else ""
        return dict(answer, ready=True, do=f"Finished. Look at the sheet once more, then give the person {answer['movie']}. {give}".strip()+since, next=go(final=True))
    return dict(answer, ready=True, do=("Look at the sheet. Change a shot by its name as in `change`: its camera, its length, or null to leave it out. The order is the order of the list. To put right what a picture shows, such as an outline or the eyes, run `picture` with its place. Only what changed is drawn again. " if lively else "Look at the sheet and compare every shot with what you wanted. Change a shot's file and run film again to redraw only that. ")
                + ("Read `found` too. " if found else "")+"When it is right, run next for the full size.", next=go(final=True))


def told(note, done):
    """Say why it failed to everyone who waits, or else to the next who asks. The call after that tries again."""
    with suppress(OSError):
        write(note, dict(done, told=True))
    raise Problem(done["failed"]["path"], done["failed"]["message"])


def latest(folder):
    """The movie of a film as it was last drawn, small or finished. It is found by its name, since to lay out the shots can
    mean to run them."""
    noted_ = (read(folder/"pieces"/f"{size}.json").get("movie") for size in ("final", "draft"))
    listed = read(folder/"film.json")
    name, kind = folder.resolve().name, ".mov" if listed.get("codec", "").startswith("prores") else ".mp4"
    for names in ({Path(m).name for m in noted_ if m} | {"draft.mp4", name+".mp4", name+".mov"} & made_here(folder), {"draft.mp4", name+kind}) if listed else ():      # what is noted as drawn comes first
        if drawn := [folder/name for name in names if (folder/name).is_file()]:
            return max(drawn, key=lambda f: f.stat().st_mtime)


def of(movie, seconds):
    """What was known about a movie when it was drawn as a film. It was written down then, so nothing that lies beside
    the movie is run."""
    for note in (read(movie.parent/"pieces"/f"{size}.json") for size in ("final", "draft")):
        known = note.get("known")
        if known and movie.name in {Path(note[k]).name for k in ("movie", "share", "phone") if k in note} and abs(known["shots"][-1]["end"]-seconds) < .2:
            return known


def look(name, near=None, way="cli"):
    """Watch any movie and say what stands out."""
    import media
    from . import watch
    from .agent import second
    local, cues = way == "cli", ()
    if re.fullmatch(sound.TAKE["pattern"], name):
        movie = sound.from_take(ROOT/"takes", name)
        receipt = read(movie.parent/"receipt.json")
        music = receipt.get("sound") or (receipt.get("plan") or {}).get("sound")      # of a score, or of a render
        cues = [c for k in ("cues", "automatic_cues") for c in music.get(k, [])] if isinstance(music, dict) else []
    elif local and Path(name).suffix.lower() in (*MOVIES, ".mkv", ".webm", ".avi"):
        movie = Path(name).expanduser().resolve()
    else:
        movie = latest(place(name, local))
        if not movie:
            raise Problem("movie", f"There is no film called {name} yet. Pass the path of a movie, a take or a film")
    (ROOT/"takes").mkdir(exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix="watch-", dir=ROOT/"takes"))
    about = media.info(movie)
    answer = dict(movie=str(movie), seconds=round(about["seconds"], 3), size=[about["width"], about["height"]], fps=about["fps"])
    if near is not None:
        if (at := second(str(near))) is None:
            raise Problem("near", "Give a second of the movie, such as 6.4")
        watch.close(movie, folder/"near.jpg", at=at)
        return dict(answer, look=str(folder/"near.jpg"))
    known = of(movie, about["seconds"])
    told_ = watch.film(movie, folder/"look.jpg", **(known or {"cues": cues}))
    fine = read(movie.parent/"film.json").get("fine", []) if known else ()
    found = told_["found"] = [f for f in told_["found"] if f["id"] not in fine][:12]
    return dict(answer, **told_, do="Look at the sheet. "+(found[0]["what"]+" "+found[0]["fix"] if found else "Nothing stands out."))


def glimpses(film):
    """The shots that are looked through before they are watched, what to look at and where it is written down what was
    seen. A place made from a picture shows what the picture shows."""
    for s in film.shots:
        if s["kind"] in ("scene", "shot") and "place" not in s:
            words = {k: s[k] for k in ("file", "data", "from", "seconds") if k in s} | {"aspect": round(film.full["wide"]/film.full["high"], 4)}
            told = dict(words, file=short(s["file"], film.folder)) if "file" in s else words
            yield s, words, film.folder/"pieces"/f"seen-{sha256(json.dumps(told, sort_keys=True).encode()).hexdigest()[:20]}.json"


def glances(film, log=None):
    """Look through the shots that nobody looked through as they are now, each in a process of its own."""
    new = {note: words for _, words, note in glimpses(film) if not stands(note, film.folder)}

    def one(note):
        subprocess.run(python("glance; glance()"), input=json.dumps(dict(new[note], note=str(note), folder=str(film.folder))), stdout=log or subprocess.DEVNULL, stderr=log or subprocess.DEVNULL, text=True)
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(one, new))


def glance():
    """Look through one shot for what a person would notice, and write it down with all that the shot was made from."""
    files, words = Seen(), json.loads(sys.stdin.read())
    from .direct import Script
    from .notice import look
    from .scene import Shot
    shot = Script(words["file"]) if "file" in words else Shot(words["data"])
    end = words["from"]+words["seconds"]
    shot.data["duration"] = max(shot.data["duration"], end)
    found = look(shot, words["aspect"], words["from"], end).get("found", [])
    write(words["note"], {"found": found, "from": files.marks(files.files(), words["folder"])})


def noticed(film):
    """What is hidden, cut off or hanging in the air in the shots, by the name of the shot and in film time. Also the
    movies whose sound is not in the film."""
    glances(film)
    found, want = [], film.doc.get("sound")
    clips = want.get("clips", []) if isinstance(want, dict) else []
    for s, item in zip(film.shots, film.doc["shots"]):
        if s["kind"] == "movie" and s["sound"] and s["speed"] == 1 and want is not False and not any(f.resolve() == Path(s["file"]).resolve() for f in film.heard):
            at = round(s["start"]/film.fps, 3)
            clip = {"file": item["scene"], "at": at, "trim": s["from"], "duration": round(s["seconds"], 3)}
            add = {"sound": {**({"soundtrack": "auto"} if want is True else {}), "clips": [*clips, clip]}}
            found.append(dict(id=f"{s['name']} own sound", at=at, shot=s["name"], wrong=False, what=f"{item['scene']} has sound of its own. A movie shot brings only its picture.",
                              fix=f"To hear it, mix it into {want}." if isinstance(want, str) else f"To hear it, set {json.dumps(add)}."))
    for s, _, note in glimpses(film):
        found += [dict(f, id=f"{s['name']} {f['id']}", at=round(s["start"]/film.fps+(f["at"]-s["from"])/s["speed"], 3), shot=s["name"],
                       what=f"In {s['name']}, {f['what']}") for f in read(note).get("found", [])]
    return found


def shown(film):
    return [dict(name=s["name"], start=s["start"]/film.fps, end=(s["start"]+s["frames"])/film.fps, fade=s["fade"]/film.fps) for s in film.shots]
