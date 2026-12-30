"""The frames of a film, drawn from its shots by whoever has a hand free. Two shots in one process see nothing of one another,
and with each frame comes what its shots were made from, so a film draws again only what somebody changed."""
from contextlib import contextmanager, redirect_stdout, suppress
from functools import cache, partial
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import re
import sys
import time

import numpy as np
import ready

from ashen_core import Renderer
from . import live, quality
from .crew import Work
from .machine import LEDGER
from .once import LIES, STORE, hangs, stamp, trail, went
from .schema import Problem
from .shared import ENGINE, ROOT, copy, long, read, short
from .titles import over, title

MADE = tuple(os.path.realpath(p)+os.sep for p in (ROOT/".build"/"brought", STORE, LIES.with_name(f"ashen-clay-{os.getuid()}"), LIES, LEDGER, ready.KEPT))      # what Ashen made of a figure, a sculpture or its own code and can make again, and who has which core
SYSTEM = tuple(str(Path(p).resolve())+os.sep for p in (sys.prefix, sys.base_prefix))+("/dev/", "/proc/", "/sys/", "/System/", "/usr/", "/Library/", "/private/var/db/", *MADE)


# What something was made from.

def mark(path):
    return digest(path, stamp(path))


@cache
def digest(path, look, whole=False):
    """Read once per stamp. A copied piece needs its full digest at any size."""
    if look is None: return None
    if not whole and look[0] >= 1 << 28: return str(look)
    if os.path.isdir(path):
        return sha256("\0".join(sorted(os.listdir(path))).encode(errors="surrogateescape")).hexdigest()[:20]
    with open(path, "rb") as file:
        return file_digest(file, "sha256").hexdigest()[:20]


def script(path):
    """The bytes every helper will run, with the stamp from before the read."""
    look, text = stamp(path), live.script(path)
    return text, (look, sha256(text).hexdigest()[:20])


def ours(path):
    """Whether a file is a part of Ashen itself."""
    return path.startswith(ENGINE) and not path.startswith(SYSTEM)


def wanted(frame):
    """Whether a shot looks through a folder, by itself or through a library of Python. Python does so for every import, and
    Ashen for its own ends, and what else lies there is nothing to the film."""
    while frame and (file := frame.f_code.co_filename).startswith(("<frozen", *SYSTEM)) and "importlib" not in file: frame = frame.f_back
    return bool(frame) and "importlib" not in file and not ours(file)


def looked(path):
    """What a file looks like. Whoever asks reads it, or has something that was made from it."""
    look = stamp(path)
    if Home.now: Home.now.files.setdefault(os.path.abspath(path), look)
    return look


class Reader(Work):
    """A look at one item after another, by a function or by a class of this kind. What it reads in another process counts for
    whoever asked, so a film is drawn again when any of it changes."""
    home, sent = None, 0

    def __init__(self, function):
        self.function = function

    def open(self):
        self.home, self.sent = Home(), 0
        self.home.__enter__()

    def close(self):
        self.home.__exit__()

    def read(self):
        """The files it took since the last answer."""
        new = self.home.read(self.sent) if self.home else []
        self.sent += len(new)
        return new

    def start(self, item):
        return lambda: (self.function(item), self.read())

    def take(self, item, answer):
        answer, read = answer
        heard(read)
        return answer


def heard(read):
    """Another process read these files for the shot that lives here now."""
    for file, look in read: Home.now and Home.now.files.setdefault(file, look)


class Home:
    """Where one shot lives: the modules that lie beside it, where it looks for them, and all the files read for it."""
    now, engine, began = None, {}, time.time_ns()

    def __init__(self):
        self.path, self.modules, self.files, self.told, self.count = [], {}, {}, {}, None
        self.wrote, self.met = set(), 0
        if not Home.engine:
            self.loaded()
            sys.addaudithook(Home.notice)

    @staticmethod
    def loaded():
        for m in list(sys.modules.values()):
            file = getattr(m, "__file__", None)
            if file and ours(file := os.path.abspath(file)): Home.engine.setdefault(file, stamp(file))

    def __enter__(self):
        self.before, Home.now = (Home.now, sys.path[:], set(sys.modules)), self
        trail.asked = [*getattr(trail, "asked", ()), {}]
        self.met = len(sys.modules)
        sys.path.extend(self.path)
        sys.modules.update(self.modules)

    def __exit__(self, *problem):
        Home.now, path, known = self.before
        self.read()
        trail.asked = trail.asked[:-1]
        self.path = [p for p in sys.path if p not in path]
        sys.path[:] = path
        for name in [n for n in sys.modules if n not in known]:
            file = getattr(sys.modules[name], "__file__", None)
            if file and not ours(file := os.path.abspath(file)) and not file.startswith(SYSTEM):
                self.modules[name] = sys.modules.pop(name)
                self.add(file)

    def read(self, since=0):
        """The files read so far, past as many as somebody knows. A cached result brings the ones it read with it."""
        for name in [*sys.modules][self.met:]:                   # Python may have kept a module, and then opens no file of that name
            file = name not in self.before[2] and getattr(sys.modules.get(name), "__file__", None)
            if file and not ours(file := os.path.abspath(file)) and not file.startswith(SYSTEM): self.add(file)
        self.met = len(sys.modules)
        for (what, args), look in [*trail.asked[-1].items()]:
            if what in (looked, stamp) and not (file := os.path.abspath(args[0])).startswith(SYSTEM): self.files.setdefault(file, look)
        return [*self.files.items()][since:]

    def add(self, path):
        self.files.setdefault(os.path.abspath(path), stamp(path))

    def run(self, path, source=None, **options):
        from .direct import Script
        text, self.told[os.path.abspath(path)] = source or script(path)
        return Script(path, text=text, **options)

    @staticmethod
    def notice(event, args):
        """Python opens a file, loads a library, gives a file another name or looks through a folder."""
        if event not in ("open", "ctypes.dlopen", "os.rename", "os.listdir", "os.scandir"): return
        path = args[1] if event == "os.rename" else args[0]
        if event in ("os.listdir", "os.scandir"):
            if not Home.now or not wanted(sys._getframe(1)): return
            path = path or "."
        if not isinstance(path, (str, bytes, os.PathLike)): return
        path = os.path.abspath(os.fsdecode(path))
        if path == str(live.ALLOWED): return
        mode, flags = args[1:3] if event == "open" else (None, 0)
        if event == "os.rename" or (any(c in mode for c in "wax+") if isinstance(mode, str) else (flags or 0) & (os.O_WRONLY | os.O_RDWR)):
            if Home.now: Home.now.wrote.add(path)
        elif ours(path):
            Home.engine.setdefault(path, stamp(path))
        elif Home.now and path not in Home.now.wrote and not path.startswith(SYSTEM) and not os.path.realpath(path).startswith(SYSTEM):
            hangs(looked, path)

    def sources(self):
        """Everything this was made from: how each file looked when it was opened first, and what it holds. Of Ashen itself
        all that is loaded here counts."""
        if self.count != (count := (len(self.files), len(Home.engine), len(sys.modules))):
            self.loaded()
            for path, look in {**self.files, **Home.engine}.items():
                if path in self.told or path.endswith(".pyc"): continue
                with suppress(OSError):
                    if look and look[1] > Home.began and not os.path.exists(path): continue        # it came and went
                self.told[path] = look, mark(path)
            self.count = count
        return self.told


def agreed(some):
    """The files of several who read them. Where two saw one differ it counts as one that no file looks like."""
    out = {}
    for sources in some:
        for path, held in sources.items():
            if out.setdefault(path, held) != held: out[path] = 0, None
    return out


def marks(sources, folder):
    """The same as it is written down. A file that somebody saved meanwhile counts as another, so the next run draws again."""
    return {short(p, folder): held if look == stamp(p) else "changed" for p, (look, held) in sorted(sources.items())}


class Sources:
    """Read each source once across all the pieces, then check the stamps together."""

    def __init__(self, folder):
        self.folder, self.files, self.known = folder, {}, {}

    def unchanged(self, files):
        for name, expected in files.items():
            if name not in self.known:
                path = long(name, self.folder)
                if path.startswith(MADE): continue
                self.known[name] = digest(path, self.files.setdefault(path, stamp(path)))
            if self.known[name] != expected: return False
        return True

    def include(self, sources):
        for path, (first, _) in sources.items():
            if self.files.setdefault(path, first) != first: self.files[path] = 0
        return marks(sources, self.folder)

    def stable(self):
        self.changed = None
        for path, look in self.files.items():
            if stamp(path) == look: continue
            if ours(str(path)): raise Problem("film", f"Ashen changed while drawing ({path}). Run the command again")
            self.changed = path
        return self.changed is None


STAYS = {".live", "scenes", "figures", "sculptures", "models", "places", "films", "exports"}      # what Ashen itself keeps in takes, which a shot finds by its name


TAKE = re.compile(r"(shot|sound|score|watch)-[a-z0-9_]{8}")


def along(original, files, folder):
    """Bring the files a shot read beside itself, to the same places in the folder of its take. Gives what the programs among
    them hash to, or None where there is nothing to bring."""
    home, takes, ran = original.parent, ROOT/"takes", None
    for name, look in [*files.items()]:
        path = Path(name)
        if not look or path == original or not path.is_relative_to(home) or path.suffix == ".pyc" or not path.is_file(): continue
        if takes.is_relative_to(home) and path.is_relative_to(takes) and ((top := path.relative_to(takes).parts[0]) in STAYS or TAKE.fullmatch(top) and isinstance(was := read(takes/top/"receipt.json"), dict) and "action" in was): continue
        to = folder/path.relative_to(home)
        if to.exists(): continue
        to.parent.mkdir(parents=True, exist_ok=True)
        copy(path, to)
        ran = ran or []
        if path.suffix == ".py" and live.allowed(text := to.read_bytes(), live.opened(path)[1]): ran.append(sha256(text).hexdigest())
    return ran


# The frames.

def exposure(draw, shot):
    """A soft edge takes more looks unless the film chose how many."""
    look = dict(draw["look"])
    soft, places = getattr(shot, "soft", False), getattr(shot, "places", None)
    if draw.get("auto") and "subframes" in look:
        if draw.get("draft"):
            if soft: look["subframes"] = 16 if places else max(8, look["subframes"])
        elif places or soft:
            look["subframes"] = 48 if places else 32
    return look


# Only the Metal renderer supplies RGB16. A film keeps this in the key of every piece.
SDR_BITS = getattr(quality, "SDR_BITS", {})


class Layer:
    """Frames of a scene, a Python shot or a movie, by number."""

    def __init__(self, draw, job):
        self.first, self.size, self.file, self.home = draw["from"], job["size"], draw.get("file"), Home()
        self.fps = job["fps"]/draw.get("speed", 1)                             # frames in a second of the shot
        self.movie, self.draw, self.next = draw["kind"] == "movie", None, None
        self.deep = job["codec"] in SDR_BITS
        self.frames = None
        self.under, self.over = 0, False                                       # frames begun and not finished, and whether no more will come
        with self.home:
            if self.movie: looked(self.file)
            if not self.movie: self.open(draw, job)

    def open(self, draw, job):
        from .render import Drawing, gathers, optics, prepare
        from .scene import Shot
        w, h = self.size
        with redirect_stdout(sys.stderr):
            shot = self.home.run(self.file, draw["source"]).in_film(draw.get("focus")) if draw["kind"] == "shot" else Shot(draw["data"],defer=True)
        look = exposure(draw, shot)
        plan, settings = optics(shot, dict(look, codec=job["codec"]), "render", job["name"], w, h, 1, self.fps)
        plan["from"] = self.first
        shot.data["duration"] = max(shot.data["duration"], self.first+draw.get("seconds", 0))
        if draw.get("free"):
            prepare(shot, plan)
            gathers(shot, plan, settings, True, draw.get("draft", False))
        self.draw = Drawing(shot, plan, settings, (w, h), job["name"], running=True, draft=draw.get("draft", False))
        self.draw.__enter__()

    def close(self):
        """It goes with its last frame."""
        self.over = True
        if self.frames is not None:
            self.frames.close()
            self.frames = None
        if self.draw and not self.under: self.draw.__exit__(None, None, None)

    def __call__(self, k):
        with self.home:
            if not self.movie:
                picture = self.draw(self.first+k/self.fps)
                self.next = k+1
                return picture
            if k != self.next:
                if self.frames is not None: self.frames.close()
                self.frames = self.film(k)
            self.next = k+1
            image = next(self.frames)
            return lambda: image

    def film(self, k):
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
        options = dict(index=index, lookahead=True, deep=self.deep) if index is not None else dict(deep=self.deep)
        yield from media.frames(self.file, *full, at=times(), crop=(x, y, w, h), **options)


class Reel(Work):
    """All frames of some pieces, one after another. An item is a piece and a frame in it, both by number. A job says how
    large and how fast the film is, `draws` holds what a shot looks like, and the layers of a piece name theirs by number.
    An item can also be a shot to look through: while the chip draws, other cores have time for that."""
    ahead, builds = 3, True

    def __init__(self, job, draws, pieces):
        self.job, self.draws, self.pieces, self.layers = job, draws, pieces, {}
        # Seeking a movie or rebuilding neighbouring exposures at every frame is expensive.
        self.sequence = max(1, round(job["fps"])) if any(d.get("free") or d["kind"] == "movie" for d in draws) else 1
        if hasattr(Renderer, "worked"): self.chip = Renderer.worked

    def __reduce__(self):
        return Reel, (self.job, self.draws, self.pieces)

    def second(self, item):
        piece, i = item
        return (self.pieces[piece]["start"]+i)/self.job["fps"]

    def kin(self, item):
        return json.dumps(item, sort_keys=True) if isinstance(item, dict) else tuple(l["draw"] for l in self.pieces[item[0]]["layers"])

    def start(self, item):
        if isinstance(item, dict): return partial(glance, item)
        went()
        piece, i = self.pieces[item[0]], item[1]
        draws = self.kin(item)
        wanted = [(d, k if d in draws[:k] else 0) for k, d in enumerate(draws)]     # a shot that blends into itself stands open twice
        # After a shot blends into itself the incoming layer has the next
        # exposure (or movie frame). Keep it in the first slot from here on.
        first, other = wanted[0], (draws[0], 1)
        if first in self.layers and other in self.layers:
            at = piece["layers"][0]["at"]+i
            if self.layers[other].next == at and self.layers[first].next != at:
                self.layers[first], self.layers[other] = self.layers[other], self.layers[first]
        for one in [q for q in self.layers if q not in wanted][:-1]:           # one more may stay, as a blend leads on to the next
            self.layers.pop(one).close()
        for one, layer in zip(wanted, piece["layers"]):
            if one not in self.layers:
                draw = self.draws[one[0]]
                with at_shot(layer, i, draw["from"], self.job["fps"]/draw.get("speed", 1)):
                    self.layers[one] = Layer(draw, self.job)
        layers = [self.layers[one] for one in wanted]
        # Only an opened shot knows whether it actually gathered neighbouring views.
        overlap = max((2*l.draw.memory for l in layers if l.draw), default=0)
        finish = blend(layers, piece, i, self.job["codec"] == "hdr")
        for l in layers: l.under += 1

        def picture():
            try:
                return finish(), agreed(l.home.sources() for l in layers), overlap
            finally:
                for l in layers:
                    l.under -= 1
                    if l.over: l.close()
        return picture

    def overlap(self, item, answer):
        return 0 if isinstance(item, dict) else answer[2]

    def take(self, item, answer):
        return answer if isinstance(item, dict) else answer[:2]

    def close(self):
        while self.layers: self.layers.popitem()[1].close()


def glance(words):
    """Look through one shot for what a person would notice. Gives also what the shot was made from."""
    from .notice import look
    from .scene import Shot
    with (home := Home()), redirect_stdout(sys.stderr):
        shot = home.run(words["file"]).in_film(words.get("focus")) if "file" in words else Shot(words["data"])
        end = words["from"]+words["seconds"]
        shot.data["duration"] = max(shot.data["duration"], end)
        found = look(shot, words["aspect"], words["from"], end, fps=words["fps"], frames=words["frames"]).get("found", [])
    return found, home.sources()


def lettered(one):
    told = title(**{k: tuple(v) if isinstance(v, list) else v for k, v in one.items() if k not in ("at", "seconds", "fade", "show", "laid")})
    return dict(told, **one.get("laid", {}))


def fade(images, share, dim):
    """Blend SDR frames in strips so the float32 workspace stays small at 4K."""
    first = images[0]
    out = np.empty_like(first)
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


@contextmanager
def at_shot(layer, i, first, fps):
    try:
        yield
    except Exception as exc:
        if "shot" in layer: exc.shot = layer["shot"]
        if fps and not hasattr(exc, "second"): exc.second = round(first+(layer["at"]+i)/fps, 4)
        raise


def blend(draws, piece, i, hdr):
    """Begin frame i of a piece from its layers, with its titles. Gives a call that finishes it."""
    layers = piece["layers"]
    if not draws:
        raise ValueError("A piece needs a shot")

    def begin(draw, layer):
        where = layer, i, getattr(draw, "first", 0), getattr(draw, "fps", None)
        with at_shot(*where):
            finish = draw(layer["at"]+i)

        def picture():
            with at_shot(*where): return finish()
        return picture

    started = [begin(draw, l) for draw, l in zip(draws, layers)]
    share = [1.]*len(layers)
    for k, l in enumerate(layers):
        if l["fade"]:
            share[k] = (l["fade"][0]+i+1)/(l["fade"][1]+1)
    dim = min(1., (piece["dim"][0]-i-1)/piece["dim"][1]) if piece["dim"] else 1.
    words = []
    for one in piece.get("words", ()):
        first, last, long = one["show"]
        if first <= i < last:
            part = min(1, (i-first+1)/(long+1), (last-i)/(long+1))
            words.append(lettered(dict(one, opacity=one.get("opacity", 1)*part)))
    if hdr or (len(layers) == 1 and share[0] == 1 and dim == 1):
        return (lambda: over(started[-1](), words)) if words else started[-1]

    def mixed():
        images = [f() for f in started]
        if not words:
            return fade(images, share[-1], dim)
        # Titles go on the rounded picture, before the final fade to black.
        out = over(fade(images, share[-1], 1), words)
        return out if dim == 1 else fade([out], dim, 1)
    return mixed
