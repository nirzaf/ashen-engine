"""A whole film from one list of shots. Every shot is drawn in short pieces by several
helpers at once. A finished piece is kept until something it was made from changes, so a
second look costs only what is new and a stopped film goes on where it was."""
import ast
from contextlib import closing, contextmanager, redirect_stdout, suppress
from functools import cached_property
from itertools import chain, count
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unicodedata

import numpy as np

from ashen_core import Renderer
from publish import FinishTimeout
from . import listen, live, sound
from .crew import each, flow
from .effects import duration, late, overlaps, sounds
from .lifelooks import looks as asked_looks
from .machine import Machine, film as turn
from .moves import steady
from .once import film as sharing, fresh, stamp
from .quality import CODECS, OPTIONS, PRESETS, resolve
from .reel import SDR_BITS, Home, Reel, Sources, agreed, digest, glance, lettered, mark, marks, script
from .render import SIZE, dimensions, movie_options, movie_suffix, plain
from .schema import Problem, array, choice, number, record, validate
from .shared import alone, copied, hold, long, put, read, said, short, slug, taken, whole
from .titles import PLACES, alike, over, title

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
    "codec": choice(*CODECS), "look": record(LOOK), "focus": FOCUS,
    "fade_out": {**number(0, 10), "description": "Seconds to go to black at the end."},
    "fine": {**array(WORD, 0, 200), "description": "What `found` names that is meant to be so, by its id, such as \"open jump\". It is not brought up again."},
    "sound": {"anyOf": [WORD, {"type": "boolean"}, record({**sound.OPTIONS, **sound.LOCAL})],
              "description": "Music options such as {\"soundtrack\": \"cinematic\"}, a sound file, a .py file with score(t), or false for a silent film."}}, "shots")
EXAMPLE = {"shots": [{"name": "open", "scene": "open.json", "seconds": 4},
                     {"name": "turn", "scene": "turn.py", "seconds": 6, "fade": 0.5, "cues": [{"at": 2.4, "kind": "impact"}]}],
           "sound": {"soundtrack": "cinematic"}}


def write(path, data):
    put(path, json.dumps(data, indent=2)+"\n")


# The list of shots.

def names(shots):
    """What each shot is called: its name, else its file. The second of a kind gets a number."""
    out, used = [], set()
    for i, s in enumerate(shots):
        name = s.get("name") or (Path(s["scene"]).stem if isinstance(s["scene"], str) else f"shot {i+1}")
        if name in used:
            choices = (f"{name} {k}" for k in count(2))
            name = next(n for n in choices if n not in used)
        used.add(name)
        out.append(name)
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
    if own and not chosen or (want is True or want == "auto") and not people:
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
    made = each(one_place, new.values())
    for m in made:
        if "failed" in m:
            raise Problem(m["failed"]["path"], m["failed"]["message"])
    if made:
        remember({key: m["place"] for key, m in zip(new, made)})


def one_place(file):
    from . import places
    try:
        with redirect_stdout(sys.stderr):
            return {"place": places.take(file)}
    except Exception as exc:
        from .agent import failure
        return {"failed": failure(exc)}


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
        if q is None and name not in at:
            raise Problem(f"set.shots.{name}", "Use the full shot name to delete it. Shots here: "+", ".join(at))
        near = [name] if name in at else [n for n in at if not new and n.lower().startswith(str(name).lower())]
        if len(near) == 1:
            out[at[near[0]]] = q if q is None else merge(out[at[near[0]]], q)
        elif not new:
            raise Problem(f"set.shots.{name}", "Shots here: "+", ".join(at)+". A new one needs a scene")
        else:
            out.append({"name": name, **q})
    return [s for s in out if s is not None]


class Film:
    """film.json, checked and laid out in frames."""

    def __init__(self, folder, final=False, local=True, doc=None, calm=None, looks=None):
        self.folder, self.final, self.local = unlinked(Path(folder)), final, local
        self.calm = steady() if calm is None else calm              # who asks about a film that is there says how that was drawn
        if looks is None:                                           # and which optional looks it was asked for
            looks = asked_looks() if getattr(Renderer, "optional_looks", False) else {}
        self.looks = looks
        self.sources = Sources(self.folder)
        doc = self.doc = said(self.folder/"film.json") if doc is None else doc
        validate(doc, FILM, "film")
        self.fps = doc.get("fps", 60) if final else min(30, doc.get("fps", 60)) if doc.get("fps", 60) not in (50, 25) else 25
        codec, self.codec = doc.get("codec", "h264"), doc.get("codec", "h264") if final else "h264"
        # Everything is laid out in seconds and each edge then goes to the nearest frame. So the film is as long at any
        # frame rate, and what a draft was told also holds for the full size.
        frame = lambda t: int(round(t*self.fps, 9)+.5)       # round half frames alike after adding fractional seconds
        self.shots, at, free = [], 0., 0.
        end = clear = 0
        want = doc.get("sound")
        for i, (item, name) in enumerate(zip(doc["shots"], names(doc["shots"]))):
            one = self.source(item, f"film.shots[{i}]")
            lasts = max(one["seconds"]/one["speed"], 1/self.fps)
            fade = min(item.get("fade", 0), lasts, free if i else lasts)      # a fade waits for the one before it to end
            start = at-fade if i else 0.
            # Carry the actual cut forward. Rounding two half-frame edges can otherwise erase a short shot.
            first = min(end, max(clear, frame(start))) if fade else end
            clear = end if i else frame(fade)
            end = max(end, first+1, frame(start+lasts))
            one.update(name=name, start=first, fade=clear-first, frames=end-first)
            at, free = start+lasts, lasts-fade
            one["cues"] = [] if want is False else [dict(c) for c in item.get("cues", [])]
            for k, cue in enumerate(one["cues"]):
                try:                                              # by the rules of any cue. Only at the start of the film nothing can lead up to it
                    sound.plan({"soundtrack": "effects", "cues": [cue]}, one["seconds"], before=one["start"]/self.fps*one["speed"])
                except Problem as exc:
                    raise Problem(f"film.shots[{i}].cues[{k}]"+exc.path.removeprefix("cues.0"), str(exc)) from None
            one["dialogue"] = [] if want is False else [dict(c) for c in item.get("dialogue", [])]
            for k, line in enumerate(one["dialogue"]):
                if line["at"] >= one["seconds"]:
                    raise Problem(f"film.shots[{i}].dialogue[{k}].at", f"Choose a time before {one['seconds']:g}, the end of this shot")
                try:
                    sound.plan({"soundtrack": "effects", "dialogue": [line]}, 3600)
                except Problem as exc:
                    raise Problem(f"film.shots[{i}].dialogue[{k}]"+exc.path.removeprefix("dialogue.0"), str(exc)) from None
            self.shots.append(one)
        self.frames, self.lasts, self.seconds = end, at, end/self.fps
        self.spoken = []
        for i, s in enumerate(self.shots):
            for k, line in enumerate(s["dialogue"]):
                when = round(s["start"]/self.fps+line["at"]/s["speed"], 5)
                duration = line["duration"]/s["speed"]
                if when >= self.seconds:
                    raise Problem(f"film.shots[{i}].dialogue[{k}].at", f"Start this line before {self.seconds:g}, the end of the film")
                if when+duration > self.seconds+1/24:
                    raise Problem(f"film.shots[{i}].dialogue[{k}].duration", "This line runs past the end of the film. Start it sooner, or give the last shot more seconds")
                self.spoken.append(sound.Made(line, at=when, duration=min(duration, self.seconds-when)))
        self.aspect = doc.get("aspect") or next((s["aspect"] for s in self.shots if s["aspect"]), "wide")
        self.size = doc.get("size", "full")
        self.wide, self.high = dimensions(dict(aspect=self.aspect), self.size)
        self.piece_size = [self.size, self.wide, self.high]       # two different sizes can have the same draft dimensions
        self.full = dict(wide=self.wide, high=self.high, codec=codec, fps=doc.get("fps", 60))
        if not final:                                 # small enough to come quickly, large enough to judge
            small = min(1, 720/min(self.wide, self.high))
            self.wide, self.high = (round(v*small/2)*2 for v in (self.wide, self.high))
        for i, item in enumerate([doc, *doc["shots"]]):
            for k, one in enumerate(item.get("titles", [])):
                if one.get("at", 0) >= (self.shots[i-1]["seconds"] if i else self.lasts):
                    raise Problem((f"film.shots[{i-1}]" if i else "film")+f".titles[{k}].at", "Choose a time before the end")
        if codec == "hdr" and (doc.get("fade_out") or any(s["fade"] or s["kind"] == "movie" for s in self.shots)):
            raise Problem("film.codec", "HDR films are made of whole shots. Leave out fades and movies, or choose h264")

        self.heard = [self.find(want, "film.sound")] if isinstance(want, str) else [self.find(c["file"], f"film.sound.clips[{k}].file") for k, c in enumerate(want.get("clips", []))] if isinstance(want, dict) else []
        self.inputs = tuple(self.sources.files)       # before checking pieces adds their files to the same ledger
        stem = self.folder.resolve().name
        known = read(self.folder/".made.json").get("outputs", {})
        self.roles = {}
        used = set()

        def output(role, name):
            base = self.folder/name
            for k in count(1):
                file = base if k == 1 else base.with_stem(f"{base.stem}-{k}")
                key = unicodedata.normalize("NFC", file.name).casefold()
                if key not in used and available(file, role, known):
                    used.add(key)
                    self.roles[file] = role
                    return file

        draft = output("draft", "draft.mp4")
        whole = output("final", stem+movie_suffix(codec))
        small_ones = {word: output(word, f"{stem}-{word}.mp4") for word in ("share", "phone")}
        self.movie, self.copies = (whole, small_ones) if final else (draft, {})
        self.sheet = output("look-final", "look-final.jpg") if final else output("look", "look.jpg")
        self.apart(*self.roles)
        for f in self.sources.files:
            if f.resolve().is_relative_to(work := (self.folder/"pieces").resolve()) and re.fullmatch(NOTES, f.resolve().relative_to(work).parts[0], re.I):
                raise Problem("film", f"Ashen keeps notes of its own in {f}, and the film uses that file. Give yours another place")

    def apart(self, *made):
        """Stop where something that Ashen makes would take the place of a file the film is made from."""
        for out in made:
            if out.exists() and any(out.samefile(f) for f in self.sources.files):
                raise Problem("film", f"Ashen makes {out.name} itself, and the film uses a file of that name. Rename that file")

    def find(self, name, path):
        file = Path(name).expanduser()
        file = file if file.is_absolute() else self.folder/file
        if not self.local and (file.suffix.lower() == ".py" or not file.resolve().is_relative_to(self.folder.resolve())):
            raise Problem(path, f"Python shots and files outside of {self.folder} are for the command line. Use ./run.sh agent film")
        if not file.is_file():
            raise Problem(path, f"There is no {name} beside film.json. Put it in {self.folder}")
        self.sources.files.setdefault(file, stamp(file))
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
            if "focus" in item or "focus" in self.doc:
                one["focus"] = item.get("focus", self.doc.get("focus")), "focus" in item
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
        if self.doc.get("sound") is False:
            one["footsteps"] = one["impacts"] = False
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
        if not final: plain(look)
        look.setdefault("quality", "film")
        if look["quality"] == "film" and look.get("lighting") != "paths":
            look.setdefault("subframes", 24)
        free = not {"samples", "subframes"} & set(one["look"])                      # where light can be kept from frame to frame, one look each will do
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
        told = ("kind", "file", "data", "focus", "from", *(["speed"] if one["speed"] != 1 else []), *(["seconds"] if one.get("longer") else []))      # its length only matters where it runs on past its own end
        draw = {k: one[k] for k in told if k in one} | {"look": look}
        if not final: draw["draft"] = True
        if "subframes" not in one["look"]: draw["auto"] = True
        if free and look["quality"] == "film": draw["free"] = True
        if one["kind"] != "movie" and self.calm: draw["steady_blend"] = True         # it moves people differently, so what was drawn without it is another picture
        if one["kind"] != "movie" and look.get("lifelike") and self.looks: draw["looks_asked"] = self.looks
        return draw

    def lit(self):
        """The optional looks that some shot of this film is drawn with."""
        return self.looks if any(s["kind"] != "movie" and s["look"].get("lifelike") for s in self.shots) else {}

    def check(self):
        """Try what only the full size asks for before anything is drawn, so a draft already says what would stop it."""
        full = self.full
        for s in self.shots:
            if s["kind"] != "movie":
                look = {k: v for k, v in self.draw(s, True)["look"].items() if k not in ("aperture", "focus")}      # these are the same in a draft
                try:
                    resolve(dict(look, codec=full["codec"]), "render", self.size, full["wide"], full["high"], 1, full["fps"]/s["speed"])
                except Problem as exc:
                    raise Problem(f"shot {s['name']}", str(exc)) from None
        for path, item in [("film", self.doc), *((f"film.shots[{i}]", s) for i, s in enumerate(self.doc["shots"]))]:
            for k, one in enumerate(item.get("titles", [])):
                try:
                    over(np.zeros((full["high"], full["wide"], 3), np.uint8), [lettered(one)])
                except ValueError as exc:
                    raise Problem(f"{path}.titles[{k}]", str(exc)) from None

    @cached_property
    def unique(self):
        """A repeated picture is drawn and checked just once."""
        return {p.key: p for p in self.timeline}

    @cached_property
    def timeline(self):
        """Frames to draw, in runs of two seconds from the start of each shot that no cut or fade runs through. Counted
        that way, a change to one shot or to the end of the film leaves the pieces of the others as they are."""
        edges = {0, self.frames}
        for s in self.shots:
            edges |= {s["start"], s["start"]+s["fade"], s["start"]+s["frames"]}
        dim = round(self.doc.get("fade_out", 0)*self.fps)
        edges.add(max(0, self.frames-dim))
        edges = sorted(e for e in edges if 0 <= e <= self.frames)
        out = []
        shots = {s["name"]: s for s in self.shots}
        for a, b in zip(edges, edges[1:]):
            on = [s for s in self.shots if s["start"] <= a and s["start"]+s["frames"] >= b]
            step = 2*self.fps
            cuts = [a, *range(a+step-(a-on[-1]["start"])%step, b, step), b]
            for c, d in zip(cuts, cuts[1:]):
                layers = [dict(shot=s["name"], at=c-s["start"], fade=[c-s["start"], s["fade"]] if c < s["start"]+s["fade"] else None) for s in on[-2:]]
                out.append(Piece(self, shots, c, d-c, layers, [self.frames-c, dim] if dim and c >= self.frames-dim else None))
        return out

    @cached_property
    def titles(self):
        """The titles of the film and of each shot. In an upright film they are as large as each other where one had to give way."""
        lists = [item.get("titles", []) for item in (self.doc, *self.doc["shots"])]
        if self.full["high"] > self.full["wide"] and any(lists):
            with suppress(ValueError):                    # check() says what is wrong with a title
                laid = iter(alike([lettered(t) for one in lists for t in one], self.full["wide"], self.full["high"]))
                return [[t if (f["text"], f["size"]) == (t["text"], t.get("size", .05)) else {**t, "laid": {"text": f["text"], "size": round(f["size"], 6)}} for t, f in zip(one, laid)] for one in lists]
        return lists

    @cached_property
    def title_groups(self):
        groups = [(self.titles[0], 0, self.frames, 1)]+[(titles, s["start"], s["start"]+s["frames"], s["speed"]) for titles, s in zip(self.titles[1:], self.shots)]
        return [group for group in groups if group[0]]

    def words(self, start, frames):
        """The titles that show in some frames, timed from the first of them."""
        out = []
        for titles, a, b, speed in self.title_groups:
            for t in titles:
                first = min(b-1, a+round(t.get("at", 0)/speed*self.fps))
                last = min(b, first+max(1, round(t["seconds"]/speed*self.fps))) if "seconds" in t else b
                fade = min((last-first)//2, round(t.get("fade", .35)/speed*self.fps))
                if first < start+frames and last > start:             # where it is fully there, it does not matter since when or until when
                    out.append(dict({k: v for k, v in t.items() if k not in ("at", "seconds", "fade")}, show=[max(first-start, -fade), min(last-start, frames+fade), fade]))
        return out


class Piece:
    def __init__(self, film, shots, start, frames, layers, dim):
        self.start, self.frames = start, frames
        self.job = dict(size=[film.wide, film.high], name=film.size, fps=film.fps, codec=film.codec, draws=[film.draw(shots[l["shot"]], film.final) for l in layers])
        self.task = dict(frames=frames, layers=[{k: l[k] for k in ("at", "fade")} for l in layers], dim=dim)
        if words := film.words(start, frames):
            self.task["words"] = words
        # A film keeps its pieces where the folder it lies in is moved.
        told = dict(self.job, draws=[dict(d, file=short(d["file"], film.folder)) if "file" in d else d for d in self.job["draws"]])
        if film.codec in SDR_BITS: told["sdr_bits"] = SDR_BITS[film.codec]
        said = json.dumps([told, self.task], sort_keys=True)
        self.key = sha256(said.encode()).hexdigest()[:20]
        self.file = film.folder/"pieces"/(self.key+movie_suffix(film.codec))
        self.task["layers"] = layers                         # names travel with the work but do not change the picture key
        self.shot = layers[-1]["shot"] if layers else ""

    def good(self, sources):
        """Check the encoded piece too. A copy elsewhere can have a new stamp and identical bytes."""
        note = read(self.file.with_suffix(".json"))
        if not isinstance(note, dict) or note.get("frames") != self.frames:
            return False
        files, saved = note.get("from"), note.get("stamp")
        if not isinstance(files, dict) or not files: return False
        if not (look := matching(self.file, saved, note.get("digest"))): return False
        if not sources.unchanged(files): return False
        sources.files[self.file] = look
        return True


def matching(file, saved, content=None):
    """The stamp of this piece or movie. A copy has another inode but the same bytes."""
    if not isinstance(saved, list) or len(saved) != 4: return
    look = stamp(file)
    if not look or not look[0] or look[0] != saved[0] or file.is_symlink() or not file.is_file(): return
    if list(look) == saved: return look
    with suppress(OSError):
        if content and digest(file, look, whole=True) == content and stamp(file) == look: return look


# The lead writes the pieces, joins them and looks at what came of it.

START = f"import sys; sys.path[:] = {sys.path!r}; import ready; from studio.film import "


def python(call):
    return [sys.executable, "-I", "-B", "-X", "thread_inherit_context=1", "-c", START+call]


class Stopped(BaseException):
    pass


def drawn(film, pieces, progress, came, shown):
    """Draw what is missing, as one run of frames that every core takes from, and write it down piece by piece."""
    from encode import stream
    draws, tasks = [], []
    for p in pieces:
        for one in p.job["draws"]:
            if one not in draws: draws.append(dict(one))
        tasks.append(dict(p.task, start=p.start, layers=[dict(l, draw=draws.index(one)) for l, one in zip(p.task["layers"], p.job["draws"])]))
    for one in draws:                                 # everybody runs the script as it is now
        if one["kind"] == "shot":
            one["source"] = script(one["file"])
    reel, looks = Reel(dict(size=[film.wide, film.high], name=film.size, fps=film.fps, codec=film.codec), draws, tasks), unseen(film)
    items = [[(n, i) for i in range(p.frames)] for n, p in enumerate(pieces)]
    with sharing(), closing(reel), closing(flow(reel, [*items[0], *looks.values(), *chain(*items[1:])])) as frames:
        for n, p in enumerate(pieces):
            began, sources = time.time(), {}

            def picture():
                pixels, files = next(frames)
                if n == len(pieces)-1: shown()    # a later shot may take far more than the first
                sources.update(agreed((sources, files)))
                came()
                return pixels
            new = p.file.parent/WORK/p.file.name
            new.unlink(missing_ok=True)
            try:
                with live.Live(doing="piece", folder=str(film.folder), piece=p.key, frames=p.frames, fps=film.fps, width=film.wide, height=film.high) as now:
                    stream(new, now(lambda t: picture), p.frames, film.fps, film.wide, film.high, **movie_options(film.codec))
            except Exception as exc:
                from .agent import failure
                wrong = failure(exc)
                wrong["path"] = f"shot {getattr(exc, 'shot', p.shot)}"
                if "file" in wrong: wrong["message"] += f" ({Path(wrong['file']).name} line {wrong['line']})"
                raise trouble(wrong) from exc
            os.replace(new, p.file)
            film.sources.files[p.file] = look = stamp(p.file)
            write(p.file.with_suffix(".json"), {"final": film.final, "size": film.piece_size, "frames": p.frames, "seconds": round(time.time()-began, 2),
                                               "stamp": look, "digest": digest(p.file, look, whole=True), "from": film.sources.include(sources)})
            progress(p)
            if not n:                                 # they were asked for once the chip had something to do
                for note in looks: seen(film, note, next(frames))


def heard(film):
    """The cues of every shot in film time. The ones worked out from the motion itself are `exact`."""
    cues = []
    for s in film.shots:
        end = round((s["start"]+s["frames"])/film.fps*sound.RATE)
        own = list(s["cues"])
        if s["footsteps"] or s["impacts"]:
            from .scene import Shot
            with redirect_stdout(sys.stderr):
                shot = Shot(s["data"],defer=True)
            from .render import prepare
            look = film.draw(s, film.final)["look"]
            plan, _ = resolve(dict(look, codec=film.codec), "render", film.size, film.wide, film.high, 1, film.fps/s["speed"])
            prepare(shot,plan)
            if s["footsteps"]:
                from . import feet
                own += feet.cues(shot, s["from"]+s["seconds"])
            if s["impacts"]:
                from .dynamics import impact_cues
                own += impact_cues(shot, s["from"]+s["seconds"])
        speed = s["speed"]
        for k, c in enumerate(own):
            exact = k >= len(s["cues"])
            for item in sound.repeats(c):
                at = item["at"]-(s["from"] if exact else 0)
                if at < 0 or late(item["kind"], at, s["seconds"]): continue
                *lead, cue = [sound.Made(c, at=c["at"]/speed+s["start"]/film.fps, duration=duration(c)/speed, exact=exact)
                              for c in sounds(dict(item, at=at))]
                if lead: cue["lead"] = lead
                if "path" in cue: cue["path"] = [[t/speed, *how] for t, *how in cue["path"]]
                for key in ("attack", "release"):
                    if key in cue: cue[key] /= speed
                if overlaps(cue, end): cues.append(cue)      # a cue may ring past the cut but cannot start there
    return sorted(cues, key=lambda c: c["at"])


def planned(film, cues):
    """The film's sound, checked: the plan of a mix, a score(t), or None for a silent film."""
    film.audio = Home()
    for file in film.heard: film.audio.add(file)
    want, spoken = film.doc.get("sound"), film.spoken
    if want is False or (want is None and not (cues or spoken)):
        return None
    if isinstance(want, str) and Path(want).suffix.lower() == ".py":
        file = film.heard[0]
        with film.audio, redirect_stdout(sys.stderr):
            score = film.audio.run(file, sound=True).score
        if not callable(score):
            raise Problem("film.sound", f"Define score(t) in {file.name}")
        return score
    options = dict(want) if isinstance(want, dict) else dict(clips=[dict(file=want, at=0)], soundtrack="effects") if isinstance(want, str) else dict(soundtrack="auto" if want else "effects")
    if "clips" in options:
        options["clips"] = [dict(c, file=str(f)) for c, f in zip(options["clips"], film.heard)]
    if options.get("soundtrack") == "off" or sound.quiet(options.get("soundtrack")):
        options["soundtrack"] = "effects"                     # no music, and what happens is still heard
    options.setdefault("soundtrack", "effects" if any(options.get(k) for k in ("cues", "clips", "parts", "dialogue")) else "auto")
    options["cues"] = [*options.get("cues", []), *cues]
    if spoken:
        options["dialogue"] = [*options.get("dialogue", []), *spoken]
    if options["soundtrack"] == "effects" and not any(options.get(k) for k in ("cues", "clips", "parts", "dialogue")):
        return None
    # The music goes by this film: its own name and what its first scene is like, so no two films get the same piece.
    shown = next((s["data"] for s in film.shots if s.get("data")), {})
    with film.audio, sound.for_picture(film.folder.resolve().name, shown):
        spec = sound.plan(options, film.seconds)
    return dict(spec, cues=sorted(spec["cues"], key=lambda c: c["at"]))


def track(film, plan, cues, spool):
    """The whole film's sound in blocks, or None for a silent one."""
    if plan is None:
        return None
    if callable(plan):
        from .audio import scored
        blocks, spoken = scored(plan, film.seconds), film.spoken
        if spoken:
            blocks = sound.duck(blocks, spoken, .72)
        if cues:
            blocks = sound.layer(blocks, cues, 1, 633, round(film.seconds*sound.RATE))
        return sound.limited(sound.finish(blocks, dict(seconds=film.seconds, dialogue=spoken)) if spoken else blocks)
    cuts = [s["start"]/film.fps for s in film.shots[1:]]
    if isinstance(film.doc.get("sound"), str):
        return sound.limited(sound.mixed(plan, cuts))
    from .watch import heavy, overall
    parts = {"music": [], "effects": []}
    reduced = {k: np.float32(1/plan[k]-1) for k in parts if 0 < plan.get(k, 1) < 1}
    lengths = []

    def measure():
        """Keep the mix as sent, measure it with any turned-down stems at their usual levels."""
        for block in sound.mixed(plan, cuts, parts=parts if reduced else None):
            lengths.append(len(block))
            spool.write(np.ascontiguousarray(block))
            for k, rows in parts.items():
                if k in reduced and rows:
                    # A limiter can delay the mix by a few samples relative to its stems.
                    p = np.concatenate(rows) if len(rows) > 1 else rows[0]
                    block = block+p[:len(block)]*reduced[k]
                    rows[:] = [p[len(block):].copy()] if len(p) > len(block) else []
                else:
                    rows.clear()
            yield block

    def replay():
        spool.seek(0)
        for n in lengths:
            yield np.frombuffer(spool.read(n*8), np.float32).reshape(n, 2)

    loud = overall(heavy(measure(), sound.RATE))
    if reduced: loud = max(loud, overall(heavy(replay(), sound.RATE)))
    lift = np.float32(10**(min(9, -14.5-loud)/20))
    return sound.limited(b*lift for b in replay())


WORK = ".unfinished"                          # in `pieces`: what a run is making. Only the run that has lead.lock touches it
NOTES = r"(last|now|(draft|final)(-run)?)\.json|(lead|log)\.txt|(lead|wanted)\.lock|(seen-)?[0-9a-f]{20}\..+|"+re.escape(WORK)      # all else it writes in there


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


def fingerprint(file, role):
    if not file.is_symlink() and (look := stamp(file)):
        return [role, *look]


def available(file, role, known):
    return not os.path.lexists(file) or bool(known.get(file.name) and known[file.name] == fingerprint(file, role))


def publish(film, files):
    """Check all the names together and put the movie in place last."""
    hashes = {to.name: digest(source, stamp(source), whole=True) for to, source in files.items() if to.suffix in MOVIES}
    with alone(film.folder/"pieces"/"made"):
        known, published = read(film.folder/".made.json").get("outputs", {}), {}
        if not film.sources.stable(): return
        for to in files:
            if not available(to, film.roles[to], known):
                raise Problem("film", f"{to.name} changed. Run the film again to use another name")
        for to, source in files.items():
            os.replace(source, to)
            published[to.name] = fingerprint(to, film.roles[to])
        own(film.folder, *published, outputs=known | published)
        # Only the run needs the content mark. Ownership still requires the original file.
        for name, value in hashes.items(): published[name].append(value)
        return published


def unlinked(folder):
    if (folder/"pieces").is_symlink():
        raise Problem("film", f"{folder}/pieces is a link. Put a real folder in its place")
    return folder


def lead(folder, final, local, run):
    """Draw, join and watch one film, as it is told on stdin. Runs on by itself, so nobody has to wait for it. It was
    started with lead.lock open, which says that it runs for as long as it does."""
    folder, final = unlinked(Path(folder)), final == "final"
    work = folder/"pieces"
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(Stopped()))
    state = dict(run=run, pid=os.getpid(), final=final, began=time.time())
    note = work/("final.json" if final else "draft.json")
    machine = Machine().__enter__()                               # this process does nothing else
    try:
        shutil.rmtree(work/WORK, ignore_errors=True)              # from a film that was stopped
        (work/WORK).mkdir()
        doc, late = json.load(sys.stdin), []

        def waits(seconds):
            """Other films are being drawn, and there is no room for this one beside them."""
            if seconds is not None: late.append(seconds); machine.waited(seconds)
            state.update(doing="waiting" if seconds is None else "drawing")
            write(work/"now.json", state)

        def one():
            """A picture is in. Every few seconds whoever asks hears how many and how long the rest takes."""
            came[0] += 1
            if time.time()-came[1] < 3: return
            came[1] = time.time()
            state.update(frames=[came[0], frames], left=round((came[1]-state["began"]-sum(late))/came[0]*(frames-came[0])))
            write(work/"now.json", state)

        def progress(piece):
            state["drawn"] += 1
            for part in parts[piece.key]:
                part["done"] = True
            write(work/"now.json", state)

        for _ in range(3):
            fresh()
            film = Film(folder, final, local, doc)
            state.update(film=plan_key(film), **({"steady_blend": True} if film.calm else {}), **({"looks_asked": film.lit()} if film.lit() else {}))
            if final and read(note).get("missing") and (done := current(film)):
                state.update(doing="making copies", new=0, drawn=0)
                write(work/"now.json", state)
                if not retry_copies(film, done): continue
                write(note, dict(done, run=run, machine=machine.told(), drew=0, took=round(time.time()-state["began"], 1)))
                return
            film.check()
            cues = heard(film)
            plan = planned(film, cues)
            pieces, parts, came = film.timeline, {}, [0, 0.]
            missing = {key: p for key, p in film.unique.items() if not p.good(film.sources)}
            todo = list(missing.values())
            frames = sum(p.frames for p in todo)
            state.update(pieces=len(pieces), new=len(todo), drawn=0, doing="drawing", fps=film.fps, size=[film.wide, film.high],
                         parts=[dict(key=p.key, shot=p.shot, start=p.start, frames=p.frames, done=p.key not in missing) for p in pieces])
            for part in state["parts"]: parts.setdefault(part["key"], []).append(part)
            write(work/"now.json", state)
            if todo:
                with turn(waits) as shown:
                    if not film.sources.stable(): continue
                    drawn(film, todo, progress, one, shown)
            if not film.sources.stable(): continue
            state.update(doing="joining", left=0)
            write(work/"now.json", state)
            if result := finish(film, pieces, state, cues, plan): break
        else:
            raise Problem("film", f"{film.sources.changed} kept changing. Run the command again when editing is done")
        if film.calm: result["steady_blend"] = True
        if film.lit(): result["looks_asked"] = film.lit()
        write(note, dict(result, machine=machine.told(), run=run, film=state["film"], drew=len(todo), pieces=len(pieces), took=round(time.time()-state["began"], 1),
                         made=[p.key for p in pieces]))
    except Stopped:
        pass
    except Exception as exc:
        from .agent import failure
        if not isinstance(exc, MemoryError):
            import traceback
            traceback.print_exc()
        write(attempt(work, final), dict(run=run, film=state.get("film"), failed=failure(exc)))
    else:
        retire(film)
    finally:
        live.sweep()
        if not any((work/WORK).glob(".media-*")): shutil.rmtree(work/WORK, ignore_errors=True)
        if read(work/"now.json").get("pid") == os.getpid():
            (work/"now.json").unlink(missing_ok=True)


def retire(film):
    """After success, remove only the original pieces. Identical copies are not ours."""
    work = film.folder/"pieces"
    keep = set(film.unique) | set(read(work/("draft.json" if film.final else "final.json")).get("made", []))
    keep.update(path.stem for _, _, path in glimpses(film))
    for old in work.glob("*.json"):
        if old.stem in keep or old.is_symlink() or not re.fullmatch(r"(seen-)?[0-9a-f]{20}", old.stem): continue
        piece = read(old)
        if not isinstance(piece, dict) or not isinstance(piece.get("from"), dict): continue
        with suppress(OSError, Problem, RuntimeError):
            if old.stem.startswith("seen-"):
                if set(piece) == {"found", "from"}: old.unlink()
                continue
            if piece.get("final") is film.final and piece.get("size") == film.piece_size:
                for file in (old.with_suffix(".mov"), old.with_suffix(".mp4")):
                    if matching(file, piece.get("stamp")):
                        file.unlink()
                        old.unlink()
                        break


def plan_key(film):
    inputs = {}
    for file in film.inputs:
        if file.suffix.lower() == ".py":
            for path, text in live.parts(*live.opened(file)).items():
                inputs[short(path, film.folder)] = sha256(text).hexdigest()[:20]
        else:
            inputs[short(file, film.folder)] = mark(file)
    plan = [{k: v for k, v in film.doc.items() if k != "fine"}, [p.key for p in film.timeline], film.final]
    if inputs: plan.append(inputs)
    return sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()[:20]


def finish(film, pieces, state, cues, plan):
    import media
    from . import watch
    movie, work = film.movie, film.folder/"pieces"
    with film.audio, redirect_stdout(sys.stderr), tempfile.SpooledTemporaryFile(8 << 20, dir=work/WORK) as spool:
        blocks = track(film, plan, cues, spool)
        fresh = work/WORK/movie.name
        media.join([p.file for p in pieces], fresh, blocks)
    inputs = film.sources.include(film.audio.sources()) if plan is not None else {}
    state["doing"] = "watching"
    write(work/"now.json", state)
    known = facts(film, sound.resolved(plan) if isinstance(plan, dict) else cues)
    sheet = work/WORK/film.sheet.name
    result, files = watch.film(fresh, sheet, **known), {}
    if film.final:
        state["doing"] = "making copies"
        write(work/"now.json", state)
        result.update(copies(fresh, film, media, files))
    if published := publish(film, {**files, film.sheet: sheet, movie: fresh}):
        return dict(result, audio=inputs, known=known, published=published, look=str(film.sheet), movie=str(movie))
    fresh.unlink()


def facts(film, cues):
    """What is known about a film before it is watched."""
    return dict(shots=shown(film), cues=cues, silent=film.doc.get("sound") is False, fade_out=film.doc.get("fade_out", 0),
                title=film.doc.get("title", film.movie.stem), known=noticed(film), draft=not film.final)


def retry_copies(film, done):
    """Only the missing copies. Nothing reads or writes a piece of the master."""
    import media
    files = {}
    film.sources.files[film.movie] = tuple(done["published"][film.movie.name][1:5])
    made = copies(film.movie, film, media, files, done.pop("missing"))
    published = publish(film, files)
    if published is None: return False
    done["published"].update(published)
    done.update(made)
    return True


def copies(movie, film, media, files, only=None):
    """One to share if the film itself is too large for that, and one for a phone."""
    made, big = {}, movie.stat().st_size/2**20
    small = film.high*min(1, 1080/min(film.wide, film.high))
    for word, limit, height in (("share", 480, film.high), ("phone", max(6, min(28, film.seconds*.47)), small)):
        if only is not None and word not in only: continue
        if big <= limit and movie.suffix != ".mov":
            made[word] = str(film.movie)              # small enough as it is
            continue
        to = film.copies[word]
        fresh = film.folder/"pieces"/WORK/to.name
        for less in (1, 2/3, 1/2, 1/3):               # a long film fits when it is smaller, or not at all
            fresh.unlink(missing_ok=True)
            try:
                media.copy(movie, fresh, height=round(height*less/2)*2, megabytes=limit)
            except FinishTimeout as exc:
                made.setdefault("missing", {})[word] = str(exc)
                break
            except Problem as exc:
                if exc.path != "megabytes":
                    raise
                why = str(exc)
                continue
            files[to], made[word] = fresh, str(to)
            break
        else:
            made.setdefault("missing", {})[word] = why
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
        write(work/"last.json", {"run": run})
        for old in (attempt(work, final), work/"now.json"):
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


def attempt(work, final):
    """A stopped or failed run leaves the last movie and its cuts together."""
    return work/("final-run.json" if final else "draft-run.json")


def noted(film):
    work = film.folder/"pieces"
    return read(attempt(work, film.final)) or read(work/("final.json" if film.final else "draft.json"))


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
        write(attempt(folder/"pieces", now.get("final")), dict(run=now.get("run"), film=now.get("film"), stopped=time.time()))


def current(film):
    """What came of a film, if it is drawn and nothing it was made from has changed since."""
    done = read(film.folder/"pieces"/("final.json" if film.final else "draft.json"))
    if done.get("film") != plan_key(film) or "movie" not in done: return
    for key in ("movie", "look", "share", "phone"):
        if key not in done: continue
        file = film.folder/Path(done[key]).name
        role = film.roles.get(file)
        if not role or not file.is_file() or done.get("published", {}).get(file.name, [])[:5] != fingerprint(file, role): return
    if (film.movie.name == Path(done["movie"]).name and "audio" in done and film.sources.unchanged(done["audio"])
            and all(p.good(film.sources) for p in film.unique.values()) and film.sources.stable()):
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
    if local and path.name == "film.json":
        folder = path.resolve().parent
    elif local and (given := gallery(name, listing)):
        folder = _shown_as(given)
    elif local and path.is_dir() and ("/" in name or (path/"film.json").is_file()):
        folder = path.resolve()
    else:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,47}", name):
            raise Problem("film", "Name the film with letters, digits, - and _, or pass its folder")
        folder = FILMS/name
        if any(p.is_symlink() for p in (FILMS.parent, FILMS, folder, folder/"film.json")):
            raise Problem("film", "A link stands where the film should be. Pass its real folder on the command line")
    return unlinked(folder)


def advance(name, change=None, final=False, near=None, wait=None, stop=False, way="cli", begins=True):
    """Take a film one step further. Every answer has the same fields. Without `begins` it only says how the film stands."""
    from .agent import merge, second
    local = way == "cli"
    if stop and change: raise Problem("stop", "Stop the film first, then change it with set")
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
        if stop:                                             # nothing of the film is looked at for this, so none of its shots runs
            return dict(film=folder.name, folder=str(folder), ready=False, next=go(**({"final": True} if final or now and now.get("final") else {})),
                        do=("Stopped. Finished pieces are kept" if now else "Nothing was being drawn. Finished pieces are kept")+", so the next run goes on from here.")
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
        if film.shots and near is None:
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
                failed = read(attempt(work, film.final))
                if "failed" in failed and "told" not in failed and failed.get("film") in (None, plan_key(film)):      # it failed while nobody waited
                    told(attempt(work, film.final), failed)
                done = current(film)
                if asked and begins and done and done.get("missing"): done = None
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
    if not film.shots and near is None:
        ways = "Have pictures? Pass their folder, ./run.sh agent film FOLDER, and every one becomes a living shot. Otherwise write" if sys.platform == "darwin" else "Write"
        return dict(answer, do=f"{ways} the shots as JSON scenes or Python files in {folder}, then list them with set. `example` shows two. "
                    "A scene can also be a built-in such as halo, or a movie.", example=EXAMPLE, next=go(set={"shots": [{"name": "open", "scene": "halo", "seconds": 3}]}))
    if near is not None:
        from . import watch
        if not (movie := film.movie if film.movie.is_file() else latest(folder)):
            raise Problem("near", "Draw the film first, then look closer")
        before = stamp(movie)
        saved = published_shots(movie, answer)
        if saved:
            answer.update(shots=saved, seconds=round(saved[-1]["start"]+saved[-1]["seconds"], 3))
        shot = next((s for s in saved if s["name"] == near), None)
        if shot is None and second(str(near)) is None:
            raise Problem("near", "Draw the film again to look up this shot. "+("Shots in this movie: "+", ".join(s["name"] for s in saved) if saved else "Its shot times are missing or out of date"))
        with watch_folder(movie, before) as folder_, whole(look := folder_/"near.jpg") as fresh:
            watch.close(movie, fresh, shot=shot, at=None if shot else second(str(near)))
            if stamp(movie) != before:
                raise Problem("near", "The movie changed. Look closer again")
        return dict(answer, look=str(look), do="Look at the picture, change what is wrong and run next.", next=go(**more))

    if not (done or run):
        return dict(answer, do="What was drawn is from before its last change. Run next to draw it as it is now.", next=go(**more))

    def again():
        out = advance(name, final=asked, wait=max(0, until-time.time()), way=way, begins=False)
        return out if not begins else dict(out, do="While you waited, another run of Ashen changed this film or asked for its other size. This is how it stands now. "+out["do"])

    try:
        while not done and time.time() < until:
            if (note := noted(film)).get("run") == run:
                done = note
            elif (running(folder) or {}).get("run") == run:
                if listen.waiting():                          # a person who watches said something. The answer has it, and the film goes on
                    break
                time.sleep(.2)
            else:
                with alone(work/"film", patience):            # so no run is about to start or to stop
                    note, last = noted(film), read(work/"last.json").get("run")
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
        drawing = dict(doing=now.get("doing", "starting"), drawn=now.get("drawn", 0), of=now.get("new", 0), **({"frames": "%d of %d" % tuple(now["frames"])} if "frames" in now else {}), **({"seconds_left": left} if left else {}))
        about = f", about {max(1, round(left/60))} min left" if left else ""
        if older:
            return dict(answer, drawing=drawing, do=f"The full size {'waits for another film and is then' if now.get('doing') == 'waiting' else 'is being'} drawn as the film was before its last change{about}. It is left to finish{' for whoever waits for it' if waited else ''}, and after that next draws the change. To draw the change now, run stop first.",
                        next=go(**({"final": True} if asked else {})), stop=go(stop=True))
        return dict(answer, drawing=drawing, do=("The full size is being drawn. " if final and now.get("doing") != "waiting" else "")+("It waits for another film to be done, as there is not enough free memory for both, and then begins by itself." if now.get("doing") == "waiting" else f"It goes on drawing by itself{about}.")+" Run next to see how far it is.", next=go(**more))
    if "stopped" in done:
        return dict(answer, do="This film was stopped by another run of Ashen while you waited. Finished pieces are kept, so next goes on from here.", next=go(**more))
    if older and begins:                                      # now it is the turn of the film as it is
        if wanted:
            wanted.close()
        return advance(name, final=asked, wait=max(0, until-time.time()), way=way)
    if "failed" in done:
        told(attempt(work, film.final), done)
    if done["film"] != plan_key(film):
        return again()
    fine = set(film.doc.get("fine", []))
    found = [f for f in done["found"] if f["id"] not in fine]
    here = {k: str(folder/Path(done[k]).name) for k in ("movie", "share", "phone", "look") if k in done}      # also when the folder was moved since
    answer.update(here, **{k: done[k] for k in ("sound", "missing", "steady_blend", "looks_asked", *(() if fresh else ("machine",))) if k in done},
                  drew="nothing, since nothing changed" if fresh else f"{done['drew']} of {done['pieces']} pieces in {done['took']} s")
    if found:
        answer["found"] = found[:12]
    wrong = [f for f in found if f["wrong"]]
    if wrong:
        first = wrong[0]
        do = (f"Look at the sheet. {first['what']} {first['fix']}"+(f" {len(wrong)-1} more, up to 12 of all in `found`." if len(wrong) > 1 else "")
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


def trouble(wrong):
    if wrong.get("error") == "MemoryError":
        problem = MemoryError(wrong["message"])
        problem.report = wrong
    else: problem = Problem(wrong["path"], wrong["message"])
    if "at" in wrong: problem.second = wrong["at"]
    return problem


def told(note, done):
    """Say why it failed to everyone who waits, or else to the next who asks. The call after that tries again."""
    with alone(note.parent/"film"), suppress(OSError):
        if read(note) == done and "told" not in done:
            write(note, dict(done, told=True))
    raise trouble(done["failed"])


def latest(folder):
    """The movie of a film as it was last drawn, small or finished. It is found by its name, since to lay out the shots can
    mean to run them."""
    noted_ = (read(folder/"pieces"/f"{size}.json").get("movie") for size in ("final", "draft"))
    listed = read(folder/"film.json")
    name, kind = folder.resolve().name, movie_suffix(listed.get("codec"))
    for names in ({Path(m).name for m in noted_ if m} | {"draft.mp4", name+".mp4", name+".mov"} & made_here(folder), {"draft.mp4", name+kind}) if listed else ():      # what is noted as drawn comes first
        if drawn := [folder/name for name in names if (folder/name).is_file()]:
            return max(drawn, key=lambda f: f.stat().st_mtime)


def recorded(folder, movie):
    """Which run made this movie, even if its usual name was taken."""
    for size in ("final", "draft"):
        note = read(folder/"pieces"/f"{size}.json")
        if movie.name in {Path(note[k]).name for k in ("movie", "share", "phone") if k in note}:
            return size == "final", note
    return True, {}


def published_movie(movie, saved):
    return isinstance(saved, list) and len(saved) in (5, 6) and matching(movie, saved[1:5], saved[5] if len(saved) == 6 else None)


def published_shots(movie, answer=None):
    """The cuts in these particular bytes, even after film.json changes."""
    final, note = recorded(movie.parent, movie)
    saved = (note.get("published") or {}).get(movie.name)
    if not isinstance(saved, list) or not saved or saved[0] != ("final" if final else "draft"): return []
    known = note.get("known")
    shots = known.get("shots") if isinstance(known, dict) else None
    if not isinstance(shots, list) or not shots or not all(isinstance(s, dict) and isinstance(s.get("name"), str)
            and all(isinstance(s.get(k), (int, float)) for k in ("start", "end")) and 0 <= s["start"] < s["end"] for s in shots):
        return []
    if not published_movie(movie, saved):
        import media
        # Older copies have no digest. Use their cuts alone, never their findings.
        now = fingerprint(movie, saved[0])
        if len(saved) != 5 or not now or now[1] != saved[1] or now[3] == saved[3]: return []
        if read(movie.parent/".made.json").get("outputs", {}).get(movie.name, saved) != saved: return []
        info = media.info(movie)
        if not info["width"] or abs(info["seconds"]-shots[-1]["end"]) > .001: return []
        if answer is not None:
            answer["notice"] = "This older movie has no digest. Using its saved cuts because its byte size and duration agree."
    return [dict(name=s["name"], start=s["start"], seconds=s["end"]-s["start"]) for s in shots]


def of(movie, seconds):
    """What was known about a movie when it was drawn as a film. It was written down then, so nothing that lies beside
    the movie is run."""
    _, note = recorded(movie.parent, movie)
    known = note.get("known")
    if known and published_movie(movie, note.get("published", {}).get(movie.name)) and abs(known["shots"][-1]["end"]-seconds) < .2:
        return known


def called(name, local):
    """A movie by its take, its path or the name of its film."""
    if re.fullmatch(sound.TAKE["pattern"], name): return sound.from_take(ROOT/"takes", name)
    if local and Path(name).suffix.lower() in (*MOVIES, ".mkv", ".webm", ".avi"): return Path(name).expanduser().resolve()
    if movie := latest(place(name, local)): return movie
    raise Problem("movie", f"There is no film called {name} yet. Pass the path of a movie, a take or a film")


@contextmanager
def watch_folder(movie, before):
    (ROOT/"takes").mkdir(exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix="watch-", dir=ROOT/"takes"))
    try:
        write(folder/"source.json", dict(movie=str(movie), stamp=before))
        yield folder
    except BaseException:
        shutil.rmtree(folder, ignore_errors=True)
        raise


def look(name, near=None, way="cli", *, beside=None, **part):
    """Watch any movie and say what stands out, or look at a part of it, on its own or beside an earlier one."""
    local = way == "cli"; movie = called(name, local)
    reference = called(beside, local) if beside else None
    before, other = stamp(movie), reference and stamp(reference)
    with watch_folder(movie, before) as folder:
        answer = watched_movie(movie, folder, near, reference, part)
        if stamp(movie) != before: raise Problem("movie", "The movie changed. Watch it again")
        if reference and stamp(reference) != other: raise Problem("beside", "The other movie changed. Watch them again")
        return answer


def watched_movie(movie, folder, near, beside, part):
    import media
    from . import watch
    from .agent import second
    about = media.info(movie)
    answer = dict(movie=str(movie), seconds=round(about["seconds"], 3), size=[about["width"], about["height"]], fps=about["fps"])
    if near is not None:
        if (at := second(str(near))) is None:
            raise Problem("near", "Give a second of the movie, such as 6.4")
        if beside or part: raise Problem("near", "near shows nine frames around one second by itself. Leave it out, or leave out "+", ".join([*["beside"]*bool(beside), *part]))
        watch.close(movie, folder/"near.jpg", at=at)
        return dict(answer, look=str(folder/"near.jpg"))
    if beside or part:
        from .review import bundle
        seen_ = bundle(movie, folder, reference=beside, **part)
        return dict(answer, look=seen_.pop("sheet"), **seen_)
    known = of(movie, about["seconds"])
    drawn = read(movie.with_name("receipt.json")).get("found", ()) if movie.stem in ("film", "scored") else ()
    told_ = watch.film(movie, folder/"look.jpg", **(known or {"cues": sound.cues(movie), "known": drawn}))
    fine = read(movie.parent/"film.json").get("fine", []) if known else ()
    found = told_["found"] = [f for f in told_["found"] if f["id"] not in fine][:12]
    return dict(answer, **told_, do="Look at the sheet. "+(found[0]["what"]+" "+found[0]["fix"] if found else "Nothing stands out."))


def glimpses(film):
    """The shots that are looked through before they are watched, what to look at and where it is written down what was
    seen. A place made from a picture shows what the picture shows."""
    for s in film.shots:
        if s["kind"] in ("scene", "shot") and "place" not in s:
            words = {k: s[k] for k in ("file", "data", "focus", "from", "seconds") if k in s} | {"aspect": round(film.full["wide"]/film.full["high"], 4)}
            words.update(fps=film.fps/s["speed"], frames=s["frames"])
            told = dict(words, file=short(s["file"], film.folder)) if "file" in s else words
            yield s, words, film.folder/"pieces"/f"seen-{sha256(json.dumps(told, sort_keys=True).encode()).hexdigest()[:20]}.json"


def unseen(film):
    """The shots that nobody looked through as they are now: what to look at, and where it is to be written down."""
    sources = Sources(film.folder)
    return {note: words for _, words, note in glimpses(film) if not (files := read(note).get("from")) or not sources.unchanged(files)}


def seen(film, note, told):
    found, sources = told
    write(note, {"found": found, "from": marks(sources, film.folder)})


def noticed(film):
    """What is hidden, cut off or hanging in the air in the shots, by the name of the shot and in film time. Also the
    movies whose sound is not in the film."""
    new = unseen(film)
    for note, told in zip(new, each(glance, new.values())): seen(film, note, told)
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
