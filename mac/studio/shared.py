"""What several runs of Ashen may touch at once.

A file is written beside its place and then put there whole, so a run that is ended halfway ruins nothing that was there.
What is read, changed and written again belongs to one run at a time. The system lets go of it when that run ends, however
it ends, so nothing is ever left locked."""
from contextlib import contextmanager, suppress
from functools import cache
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shutil
import sys
import threading
import time
import unicodedata

from .schema import Problem

ROOT = Path(__file__).resolve().parents[2]
ENGINE = tuple(f"{ROOT/k}{os.sep}" for k in ("mac", "linux", "gpu", "Ashen Core", "Ashen Bridge", ".build"))
NEW = ".new-"
_mine = threading.local()


@contextmanager
def whole(path):
    """A name beside `path` to write to. What stands there at the end takes the place of `path`."""
    path = Path(path)
    new = path.with_name(f"{NEW}{os.urandom(6).hex()}-{path.name}")
    for old in path.parent.glob(NEW+"[0-9a-f]"*12+"-*"):         # left by a run that was ended while it wrote
        with suppress(OSError):
            if time.time()-old.stat().st_mtime > 3600:
                old.unlink()
    try:
        yield new
        os.replace(new, path)
    except BaseException:
        new.unlink(missing_ok=True)
        raise


def put(path, what, **how):
    """Write text, bytes or a picture whole."""
    with whole(path) as new:
        if isinstance(what, str):
            new.write_text(what)
        elif isinstance(what, bytes):
            new.write_bytes(what)
        else:
            if "cells" in what.info and new.suffix == ".png":
                from PIL.PngImagePlugin import PngInfo
                how["pnginfo"] = PngInfo()
                how["pnginfo"].add_text("cells", json.dumps(what.info["cells"]))
            what.save(new, **how)


def copy(path, to):
    """A copy that takes no room of its own where the disk can do that."""
    if sys.platform == "darwin":
        import ctypes
        if ctypes.CDLL(None).clonefile(os.fsencode(Path(path).resolve()), os.fsencode(to), 0) == 0: return
    Path(path).copy(to)


def read(path):
    """JSON that Ashen can make again. What is missing or broken counts as empty."""
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return {}


def said(path):
    """JSON that somebody wrote."""
    try:
        return json.loads(Path(path).read_text())
    except ValueError as exc:
        raise Problem(Path(path).name, f"{path} is not whole JSON. {exc}. Put it right, or delete it to begin again") from None


def hold(file, what, patience=600):
    """Take a lock file and give it open. It is let go when it is closed, or when the last process that has it ends."""
    import fcntl
    file = Path(file)
    file.parent.mkdir(parents=True, exist_ok=True)
    lock, began, told = open(file, "ab+", buffering=0), time.time(), False
    try:
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                waited = time.time()-began
            who = f"Another run of Ashen, process {read(file).get('pid', 'unknown')}, is working on {what}."
            if waited > patience:
                raise Problem(what, f"{who} Nothing was changed here after waiting {waited:.0f} s. Run this again in a moment")
            if waited > 1 and not told:
                told = True
                print(who+" Waiting for it to finish.", file=sys.stderr, flush=True)
            time.sleep(.05)
        with suppress(OSError):                                  # a full disk only loses the name of who has it
            lock.truncate(0)
            lock.write(json.dumps({"pid": os.getpid()}).encode())
        return lock
    except BaseException:
        lock.close()
        raise


def taken(file, shared=False):
    """Whether somebody has a lock file now, or with `shared` whether anybody even shares it."""
    import fcntl
    try:
        with open(file, "rb") as lock:
            fcntl.flock(lock, (fcntl.LOCK_EX if shared else fcntl.LOCK_SH) | fcntl.LOCK_NB)
    except BlockingIOError:
        return True
    except OSError:
        pass
    return False


@contextmanager
def alone(thing, patience=600):
    """One run at a time may work on a file or a folder. Within that run it can be asked for again."""
    thing = Path(thing)
    file = thing.with_name(f".{thing.name}.lock")
    if file in vars(_mine):
        yield
        return
    with hold(file, thing.name, patience):
        vars(_mine)[file] = True
        try:
            yield
        finally:
            del vars(_mine)[file]


def local(here):
    """The folder of one thing under takes, sure to be a real one. Nothing is written through a link to somewhere else."""
    here = Path(here)
    if any(p.is_symlink() for p in (here, here.parent, here.parent.parent)):
        raise Problem(here.parent.name.rstrip("s"), f"Use a local, unlinked takes/{here.parent.name} directory. {here} is behind a link")
    return here


def copied(source, to, last, *leave):
    """Copy a folder that comes with Ashen, and leave what is there already. The file that says the thing is here goes last, so half a copy does not count."""
    one = lambda a, b: os.path.lexists(b) or put(Path(b), Path(a).read_bytes())
    shutil.copytree(source, to, dirs_exist_ok=True, copy_function=one, ignore=shutil.ignore_patterns(last, *leave, "__pycache__", ".*"))
    put(Path(to)/last, (Path(source)/last).read_bytes())


def short(path, home):
    """A path as it is written down: from the folder `home`, or else from Ashen's own, so that it still holds once either
    is moved or has another name. `long` reads it."""
    return next((mark+Path(path).relative_to(base).as_posix() for mark, base in (("@/", home), ("./", ROOT)) if Path(path).is_relative_to(base)), str(path))


def long(path, home):
    base = {"@/": home, "./": ROOT}.get(path[:2])
    return str(Path(base)/path[2:]) if base else path


@cache
def _faces():
    """The fonts of this computer, the ones that know the most scripts first."""
    folders = ("/System/Library/Fonts", "/Library/Fonts", "~/Library/Fonts", "/usr/share/fonts", "/usr/local/share/fonts", "~/.local/share/fonts", "~/.fonts")
    files = [Path(root, f) for folder in folders for root, _, some in os.walk(Path(folder).expanduser()) for f in some if f.lower().endswith((".ttf", ".ttc", ".otf"))]
    known = ("arial unicode", "dejavusans.", "notosanscjk-regular", "notosans-regular")
    return sorted(files, key=lambda f: (next((k for k, word in enumerate(known) if f.name.lower().startswith(word)), len(known)), f.name))


@cache
def _drawing(letters):
    """The first font that has all of some letters. None is the one Pillow carries."""
    from PIL import ImageFont
    for file in (None, *_faces()) if letters else (None,):
        try:
            face = ImageFont.truetype(file, 24) if file else ImageFont.load_default(24)
            none = bytes(face.getmask("\U0010ffff"))
            if all(bytes(face.getmask(c)) != none for c in letters):
                return file
        except (OSError, ValueError):
            pass
    return None


@cache
def font(size, text=""):
    """A plain typeface for the words on a sheet, one that has the letters of `text` in whatever language they are."""
    from PIL import ImageFont
    file = _drawing("".join(sorted({c for c in text if c > "~" and not c.isspace()})))
    return ImageFont.truetype(file, size) if file else ImageFont.load_default(size)


def slug(text, other, most=40, *, capitals=False):
    """The name something goes by, from the name of its file. An accent goes and its letter stays. One in letters that
    have no plain ones is told apart by a number."""
    plain = "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))
    name = re.sub(r"[^A-Za-z0-9_-]+", "-", plain if capitals else plain.lower()).strip("-_")[:most].rstrip("-_")
    lost = any(c.isalnum() and not c.isascii() for c in plain)
    return f"{(name or other)[:most-5]}-{sha256(text.encode()).hexdigest()[:4]}" if lost else name or other


_trimmed = {}


def drop(folder):
    """Take a folder away whole, so nobody who reads it meanwhile finds half of it."""
    with suppress(OSError):                                      # another process was quicker
        shutil.rmtree(folder.rename(folder.with_name(f"old-{os.getpid()}-{time.monotonic_ns()}")), ignore_errors=True)


def trim(folder, room, new=0, ours=".*"):
    """Drop what was used longest ago once a folder holds more than `room` bytes. The newest always stays, and so does what
    has a name unlike `ours`. Looking through it takes a while, so a process does that once, and then every few minutes or
    when the `new` bytes it has put there come to an eighth of the room."""
    now, (then, grown) = time.monotonic(), _trimmed.get(folder, (-1e9, 0))
    if now-then < 300 and grown+new < room/8:
        _trimmed[folder] = then, grown+new
        return
    _trimmed[folder] = now, 0
    found, size = [], 0
    for old in Path(folder).iterdir():
        with suppress(FileNotFoundError):                        # another process may tidy up at the same time
            if re.fullmatch(ours, old.name, re.S):
                found.append((old.stat().st_mtime, sum(q.stat().st_size for q in old.iterdir()) if old.is_dir() else old.stat().st_size, old))
    for k, (_, big, old) in enumerate(sorted(found, reverse=True)):
        size += big
        if size > room and k:
            if old.is_dir():
                drop(old)
            else:
                old.unlink(missing_ok=True)
