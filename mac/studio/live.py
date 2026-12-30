"""What is being drawn right now, for anyone who wants to watch. While it runs, a render keeps
takes/.live/PID.json with how far it is and PID.STAMP.jpg with its newest frame. Both go when it ends.
One that was killed leaves its number behind, and the next render clears it away.
A picture that was only drawn to look at once stays a while in takes/.live/past, so that a person can
go back to it. What a person who watches says about a picture waits in takes/.live/said, see listen.py.

A Python shot is a program. Drawing one from a shell is asking for it. Whoever only looks at a film, such as the Mac app, runs
only what somebody asked for before: exactly these bytes at exactly this place. takes/.live/allowed has a line for each, the
SHA-256 of the bytes and the real path. What a shot imports from its own folder or below is a part of it and has its own line."""
import ast
from contextlib import contextmanager
import fcntl
from functools import lru_cache
from hashlib import sha256
from importlib.machinery import EXTENSION_SUFFIXES, ExtensionFileLoader, FileFinder, SourceFileLoader
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading
import time

import numpy as np

from .listen import alive
from .shared import ENGINE, ROOT

FOLDER = ROOT/"takes"/".live"
EVERY, SHARE, LONG = .4, .02, 1920           # seconds between two looks, the part of the time they may take, and the longer side of the picture
PAST = 300                                   # pictures that stay
ALLOWED = FOLDER/"allowed"
MODULES = (".py", *EXTENSION_SUFFIXES)       # what a shot can import from beside it
OWN = (*ENGINE, f"{ROOT/'examples'}{os.sep}", *(os.path.realpath(p)+os.sep for p in (sys.prefix, sys.base_prefix)))
ASKED = "ASHEN_ASKED"                        # set in the environment where only what somebody asked for before may run
RAN = {}                                     # what every Python shot of this process says, and the file it is in


NEW = "not run on this Mac"                 # how that is said


class NotAsked(ValueError):
    """Python that nobody on this Mac has asked for. `files` are the ones that want a yes."""
    def __init__(self, files):
        self.files = [str(f) for f in files]
        names = ", ".join(Path(f).name for f in self.files)
        super().__init__(f"{names} {'has' if len(self.files) == 1 else 'have'} {NEW} since {'it' if len(self.files) == 1 else 'they'} came here or changed")


def sweep():
    """Clear away what a killed render left."""
    try:
        shutil.rmtree(FOLDER/"ran", ignore_errors=True)            # what an older Ashen noted here says too little
        for file in FOLDER.iterdir():
            pid = file.name.partition(".")[0]
            if pid.isdigit() and not alive(int(pid)):
                file.unlink(missing_ok=True)
    except OSError:
        pass


def remember(picture, name):
    """Put a picture with the ones a person can go back to, and let the oldest go."""
    past = FOLDER/"past"
    past.mkdir(parents=True, exist_ok=True)
    word = re.sub(r"[^\w. -]+", "", name or "")[:60]
    kept = past/f"{time.time_ns()//1000000}-{word or 'look'}.jpg"
    os.replace(picture, kept)
    for old in sorted(past.glob("*.jpg"))[:-PAST]:
        old.unlink(missing_ok=True)
    return kept


def pull(path, start=True):
    """Open a film, a picture, a scene or a folder in the Mac app, in the one that runs if one does. It never comes over what somebody does."""
    if sys.platform != "darwin":
        if not start: return
        raise SystemExit("The app that shows this is for the Mac. Here it is: "+str(path))
    def said(*words): return subprocess.run(words, capture_output=True, text=True)
    name = "io.github.embwl0x.ashen"
    runs = re.search(r'(?:bundle path|"LSBundlePath")="([^"]+)"', "".join(said("lsappinfo", "info", "-only", "bundlepath", one).stdout for one in said("lsappinfo", "find", "bundleid="+name).stdout.split()))
    ways = [("-a", runs[1])] if runs else [("-b", name)]
    if not runs and not start: return
    built = ROOT/".build/Ashen.app"
    if not runs and built.is_dir(): ways.insert(0, ("-a", str(built)))
    if not any(said("open", "-g", *way, str(path)).returncode == 0 for way in ways):
        raise SystemExit("Ashen.app is not on this Mac yet. Start it with ./run.sh app, then show this again")


def show(file, name=None):
    """What an agent wants the person at the app to see. A picture also goes to the ones it looked at, where it waits for an app that is not open."""
    file = Path(file).expanduser().resolve(strict=True)
    if file.is_dir() or file.suffix.lower() in (".mp4", ".mov", ".m4v", ".py", ".json"): return pull(file)
    from PIL import Image
    with Image.open(file) as image:
        image = image.convert("RGB")
    image.thumbnail((3840, 3840))
    FOLDER.mkdir(parents=True, exist_ok=True)
    fresh = FOLDER/f"{os.getpid()}.show"
    image.save(fresh, "JPEG", quality=92)
    pull(remember(fresh, name or file.stem), start=False)


def opened(file):
    """What a file holds and where it really lies, both from opening it once."""
    with open(file, "rb") as f:
        text = f.read()
        if hasattr(fcntl, "F_GETPATH"): return text, os.fsdecode(fcntl.fcntl(f.fileno(), fcntl.F_GETPATH, bytes(1024)).partition(b"\0")[0])
        return text, os.readlink(f"/proc/self/fd/{f.fileno()}")


def line(text, path):
    """The line that allows these bytes at this place, or nothing for a path that would be two lines."""
    return b"" if "\n" in path else f"{sha256(text).hexdigest()} ".encode()+os.fsencode(path)


def allowed(text, path):
    try:
        return bool(one := line(text, path)) and one in ALLOWED.read_bytes().split(b"\n")
    except OSError:
        return False


def allow(text, path):
    """Somebody asked for this program."""
    try:
        if allowed(text, path) or not (one := line(text, path)): return
        FOLDER.mkdir(parents=True, exist_ok=True)
        with open(ALLOWED, "ab", buffering=0) as file: file.write(one+b"\n")
    except OSError:
        pass


def own(path):
    """Whether a file came with Ashen or with Python."""
    return path.startswith(OWN)


@lru_cache(256)
def imports(text):
    """The first names of what a program imports."""
    try: nodes = [*ast.walk(ast.parse(text))]
    except (SyntaxError, ValueError): return set()                 # it says so itself when it runs, or it is no Python
    names = [a.name for n in nodes if isinstance(n, ast.Import) for a in n.names]
    names += [n.module for n in nodes if isinstance(n, ast.ImportFrom) and not n.level]
    return {name.split(".")[0] for name in names}


def parts(text, path):
    """A Python shot and all it imports from beside it, by the place where each file lies. A folder counts as a whole."""
    folder, out, left = Path(path).parent, {path: text}, [text]
    while left:
        for name in imports(left.pop()):
            for file in [*(folder/(name+end) for end in MODULES), *(folder/name).rglob("*")]:
                if not file.name.endswith(MODULES) or not file.is_file(): continue
                said, place = opened(file)
                if place in out or own(place): continue
                out[place] = said
                left.append(said)
    return out


def moved(file, ran):
    """Allow a shot that was copied, and what lies beside it, as far as it is what ran before. `ran` has what that hashes to."""
    for place, said in parts(*opened(file)).items():
        if sha256(said).hexdigest() in ran: allow(said, place)


def asked(file):
    """What a Python shot says, read once, if somebody asked for just that before, and for all it imports from beside it."""
    text, path = opened(file)
    if strange := [place for place, said in parts(text, path).items() if not allowed(said, place)]: raise NotAsked(strange)
    return text


class Module(SourceFileLoader):
    """Something a shot imports where people only look. What runs is what somebody asked for, and not what Python kept of it."""
    def get_code(self, name):
        path = self.get_filename(name)
        return self.source_to_code(asked(path), path)


class Library(ExtensionFileLoader):
    def create_module(self, spec):
        asked(self.path)
        return super().create_module(spec)


def beside(folder):
    if not os.environ.get(ASKED) or not os.path.isdir(folder) or own(os.path.realpath(folder)+os.sep): raise ImportError
    return FileFinder(folder, (Library, EXTENSION_SUFFIXES), (Module, [".py"]))


sys.path_hooks.insert(0, beside)


def script(file):
    """What a Python shot says, read once, by whoever is about to run it. Asking for it allows it, but where people only look
    it has to be allowed already."""
    if os.environ.get(ASKED): text = asked(file)
    else:
        text, path = opened(file)
        for place, said in parts(text, path).items(): allow(said, place)
    RAN.setdefault(sha256(text).digest(), file)
    return text


@contextmanager
def looking():
    """In here, and in every process that starts in here, nothing runs that nobody asked for."""
    before = os.environ.get(ASKED)
    os.environ[ASKED] = "1"
    try: yield
    finally:
        if before is None: del os.environ[ASKED]


def shown(pixels):
    """A frame small enough to look at, from RGB or from the P010 of an HDR film."""
    from PIL import Image
    if pixels.ndim == 2 and pixels.dtype == np.uint16:
        high = pixels.shape[0]*2//3
        k = max(2, max(high, pixels.shape[1])//LONG//2*2)
        y = (pixels[:high:k, ::k]/64-64)/876
        c = (pixels[high::k//2].reshape(-1, pixels.shape[1]//2, 2)[:, ::k//2]/64-512)/896
        y, b, r = y[:len(c), :c.shape[1]], c[:len(y), :y.shape[1], 0], c[:len(y), :y.shape[1], 1]
        pq = np.clip(np.stack((y+1.4746*r, y-.16455*b-.57135*r, y+1.8814*b), -1), 0, 1)**(1/78.84375)
        light = (np.maximum(pq-.8359375, 0)/(18.8515625-18.6875*pq))**(1/.1593017578125)*10000/203
        light = np.maximum(light @ np.array([[1.6605, -.1246, -.0182], [-.5876, 1.1329, -.1006], [-.0728, -.0083, 1.1187]]), 0)
        pixels = (np.clip(light/(1+light/4), 0, 1)**(1/2.2)*255).astype(np.uint8)
    if pixels.dtype == np.uint16:
        size = pixels.shape[1::-1]
        if max(size) > LONG:
            small = tuple(max(1, round(n*LONG/max(size))) for n in size)
            def channel(a):
                plane = Image.fromarray(np.ascontiguousarray(a))
                return (np.asarray(plane.resize(small, Image.Resampling.BOX)) >> 8).astype(np.uint8)
            return Image.fromarray(np.stack([channel(a) for a in pixels.transpose(2,0,1)], -1))
        image = Image.frombytes("RGB", size, np.ascontiguousarray(pixels), "raw", "RGB;16L")
    else:
        image = Image.fromarray(pixels)
    image = image.reduce(max(1, max(image.size)//LONG))
    image.thumbnail((LONG, LONG), Image.Resampling.BOX)
    return image


class Live:
    """`with Live(frames=240) as live` and draw with `live(draw)`. Nothing that goes wrong in here reaches the render.
    One inside another, such as the preview a sculptor draws, shows its frames under the name of the whole."""
    now = None
    lock = threading.RLock()                         # one inside another, and the next one, write the same files

    def __init__(self, keep=False, **about):
        self.keep = keep                             # nobody else keeps this picture
        self.about = dict(pid=os.getpid(), began=round(time.time(), 3), frame=0, **{k: v for k, v in about.items() if v is not None})
        self.file, self.newest, self.first, self.next = FOLDER/f"{os.getpid()}.json", None, None, 0
        self.picture = None
        self.wake, self.over, self.gone, self.thread = threading.Event(), False, False, None

    def __enter__(self):
        self.outer, Live.now = Live.now, self
        if self.outer:
            self.about.update({k: self.outer.about[k] for k in ("doing", "name") if k in self.outer.about})
        try:
            (FOLDER/"said").mkdir(parents=True, exist_ok=True)      # who listens watches this one, and not every picture that passes
            sweep()
            self.write()
            self.thread = threading.Thread(target=self.run, daemon=True)
            self.thread.start()
        except Exception:
            self.thread = None
        return self

    def __exit__(self, *problem):
        self.over = True
        self.wake.set()
        if self.thread:
            self.thread.join(2)
        with Live.lock:                              # a picture that takes longer than that comes too late
            self.gone = True
            Live.now = self.outer
            try:
                if self.keep and not problem[0] and self.picture:
                    remember(self.picture, self.about.get("name"))
            except OSError:
                pass
            for file in (self.picture, self.file):
                if file is None: continue
                try:
                    if self.outer and file == self.file:
                        self.outer.write()
                    else:
                        file.unlink(missing_ok=True)
                except OSError:
                    pass

    def __call__(self, draw):
        """The same frames, noticed as they pass."""
        def start(t):
            frame = draw(t)
            def pixels():
                out = frame()
                self.notice(out)
                return out
            return pixels
        return start

    def notice(self, pixels):
        now = time.time()
        self.about["frame"] += 1
        if self.first is None:
            self.first = now
        elif (gone := self.about["frame"]-1) and "frames" in self.about:
            self.about["left"] = round((now-self.first)/gone*(self.about["frames"]-gone-1), 1)
        if self.thread and now >= self.next and not self.wake.is_set():
            self.newest = self.about["frame"]-1, pixels
            self.wake.set()

    def say(self, **more):
        """Something other than a frame happened, such as the sound."""
        self.about.update(more)
        self.newest = None
        self.wake.set()

    def run(self):
        while True:
            self.wake.wait()
            self.next = float("inf")                 # no other frame until this one is done
            self.wake.clear()                        # before anything is read, so that what comes meanwhile wakes it again
            start = time.time()
            index, pixels = self.newest or (None, None)
            self.newest = None
            if self.over and (pixels is None or not self.keep):
                return
            try:
                if pixels is not None:
                    fresh = self.file.with_suffix(f".{id(self)}.new")
                    shown(pixels).save(fresh, "JPEG", quality=82)
                with Live.lock:
                    if self.gone:
                        if pixels is not None:
                            fresh.unlink()
                        return
                    previous = self.picture
                    if pixels is not None:
                        # A decoder reading an older report can never open a newer frame under the same name.
                        stamp = time.time_ns()
                        picture = self.file.with_suffix(f".{stamp}.jpg")
                        os.replace(fresh, picture)
                        self.picture = picture
                        self.about.update(picture=stamp, index=index)
                    self.write()
                    if previous and previous != self.picture:
                        previous.unlink(missing_ok=True)
            except Exception:
                pass
            if self.over:
                return
            pixels = None
            self.next = start+max(EVERY, (time.time()-start)/SHARE)

    def write(self):
        with Live.lock:
            fresh = self.file.with_suffix(".json.new")
            fresh.write_text(json.dumps(self.about))
            os.replace(fresh, self.file)
