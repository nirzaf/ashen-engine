"""Something that is costly to make and wanted again: a house, a tree, a coat. Made one time, whoever asks, in all processes.

    from .crew import every, once
    trunk = once(tree, "oak", 7.2)               # tree("oak", 7.2), or what that gave before
    houses = every(house, rows)                  # [once(house, r) for r in rows], on every core

Use it instead of lru_cache where making takes a millisecond or more. The function belongs to a module and all it needs comes
in as arguments, by which its result is found again. That result is everybody's, so its arrays cannot be written to. Whoever
tries finds out at once, and takes a copy. What cannot be pickled is made once in each process.
It stays as long as it is of use. What no frame has asked for in a while goes, and when memory gets short the oldest goes first.
A number handed out along the way, such as that of a material, is a place in an Agreed list, which is the same in all processes.
What may still differ from one to the other is asked for with hangs().

While helpers draw a film, a result that took longer to make than to fetch lies in a file, which all of them read as one piece
of memory. When memory gets scarce the system drops it by itself. The files go with the process that asked for help, also when
it is killed. Two who want the same do not both make it: one waits, and takes over if the other dies."""
from collections import OrderedDict
from contextlib import contextmanager, suppress
import atexit
import fcntl
from functools import cache, partial, wraps
from gc import get_referents
from hashlib import blake2b
import io
from itertools import pairwise
import os
from pathlib import Path
import shutil
from stat import S_ISDIR
import sys
import tempfile
import threading
from time import monotonic, perf_counter, process_time, sleep
from types import FunctionType, ModuleType
from weakref import WeakValueDictionary

import numpy as np

from . import wire
from .machine import memory, spare

ROOT = Path(__file__).resolve().parents[2]
OURS = (f"{ROOT/"mac"}{os.sep}", f"{ROOT/"linux"}{os.sep}", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))+os.sep, sys.base_prefix, sys.prefix)
STORE = ROOT/".build"/"once"                 # where lasting() results lie from one command to the next
try: LIES = Path(tempfile.gettempdir(), f"ashen-once-{os.getuid()}")
except FileNotFoundError: LIES = Path(f"/tmp/ashen-once-{os.getuid()}")            # nothing can be written now. Whoever has to says so
folder = guard = None                        # where the files lie, and the open file whose bytes stand for what is being made
filing = False                               # whether others are at work who may want what is made here
least = 0.                                   # seconds to file and fetch something small, as measured here
kept, held, room = OrderedDict(), 0, 0       # what this process has, by name, its bytes, and the bytes it filed since it last tidied up
within = {}                                  # id of each object inside a kept value: that value, and the way to it
turn, clock = 0, 0.                          # frames begun here, and how long this process had calculated at the last of them
before = float("inf")                        # the same at the one before that. What was asked for since then the next frame wants, too
may = 0., 0                                  # how much may be kept, after the time that was looked up
known = {}                                   # id of each kept value: what is known of it. Its arguments may be others by now
trunks = []                                  # see packed()
walked = set()                               # lists of others that this process went through
shelf, making, trail = threading.RLock(), WeakValueDictionary(), threading.local()     # a lock is there as long as somebody has it or waits


@cache
def code():
    """Which Ashen this is: what its shapes are made by and made from, and what it calculates with."""
    import PIL
    import scipy
    out = blake2b(f"{sys.version} {np.__version__} {scipy.__version__} {PIL.__version__}".encode(), digest_size=16)
    for some in ("mac/studio/**/*.py", "mac/studio/**/*.npz", "mac/ashen_core/*.py", "mac/metal/Letters.mm", "mac/metal/Fall.*", "linux/lib/**/*.py", "Ashen Core/src/**/*.py"):
        for file in sorted(ROOT.glob(some)): out.update(file.read_bytes())
    return out.digest()


def lasting(function):
    """For a function whose results are wanted by the next command too. They lie in a file by their arguments and by all of
    Ashen's code, so an edit begins anew. A function that opens a file says so with hangs(stamp, path). What a function of
    the shot itself has a part in is made anew by every command, as only running it tells what it does."""
    function.lasts = True
    return function


def lasts(function, key):
    return getattr(function, "lasts", False) and isinstance(key, str) and key[-1] != "x"


def stamp(path):
    with suppress(OSError):
        s = os.stat(path)
        return s.st_size, s.st_mtime_ns, s.st_ino, s.st_ctime_ns


def stays(key):
    """Its file for the next command."""
    return f"{STORE}/{blake2b(key.encode(), digest_size=16, key=code()).hexdigest()}"


def mark(key):
    """What such a file begins with. Goes up when its shape changes."""
    return b"ashen 1\0"+code()+bytes.fromhex(key)


class Kept:
    """A result, the seconds it took, what it hangs on, and the call that makes it, if it lies in a file."""
    def __init__(self, value, took, asked, call=None):
        self.value, self.took, self.asked, self.call, self.packed, self.sealed, self.size = value, took, asked, call, False, False, 0
        self.parts = []
        self.key, self.name, self.holds = None, None, set()      # `holds` are the ids of what is kept by itself and that call needs
        self.wanted()

    def wanted(self):
        self.at = clock                                          # when somebody last asked for it

    def told(self):
        return self.value, self.took, self.asked

    def called(self):
        """What stands for it in the name of whatever is made from it: its key and all it hangs on. A function of the shot
        may do another thing next time, so what it gave is called by what it is."""
        if not self.name:
            self.name = self.key
            if self.key[-1] == "x":
                out = blake2b(digest_size=16)
                raws, rest = wire.words(self.value)
                for part in (*raws, rest): out.update(part)
                self.name = out.hexdigest()
            elif self.asked: self.name += " ".join(sorted(str(name(function, (args, answer))) for (function, args), answer in self.asked.items()))
        return self.name

    def seal(self):
        """Its parts for a file. From now on nobody writes to its arrays. Nothing if it cannot be pickled."""
        with suppress(Exception):
            raws, rest = parts = wire.words(self.told())
            for raw in raws: raw.obj.flags.writeable = False
            self.size, self.sealed = sum(raw.nbytes for raw in raws)+len(rest), True
            return parts
        self.size = bytes_of(self.value)


def bytes_of(thing, holds=None):
    """What something holds. What is kept by itself counts there, and is noted in `holds`."""
    size, todo, seen = 0, [thing], set()
    while todo:
        one = todo.pop()
        if id(one) in seen or isinstance(one, (type, ModuleType, FunctionType)): continue
        seen.add(id(one))
        if id(one) in known:
            if holds is not None: holds.add(id(one))
            continue
        size += one.nbytes if hasattr(type(one), "nbytes") else sys.getsizeof(one)
        todo.extend(get_referents(one))                          # keep the pending objects in place as we walk a large scene
    return size


class ByteCache:
    """Keep the most recently used things that fit, counting shared arrays only once within each."""
    def __init__(self, room):
        self.room, self.size, self.kept = room, 0, OrderedDict()
        self.lock = threading.RLock()

    def get(self, key):
        with self.lock:
            if key in self.kept:
                self.kept.move_to_end(key)
                return self.kept[key][0]

    def forget(self, key):
        with self.lock:
            self.size -= self.kept.pop(key, (None, 0))[1]

    def put(self, key, value):
        size = bytes_of((key, value))
        with self.lock:
            self.forget(key)
            if size <= self.room:
                while self.size+size > self.room:
                    self.size -= self.kept.popitem(last=False)[1][1]
                self.kept[key] = value, size
                self.size += size
        return value


def fits(asked):
    return all(function(*args) == answer for (function, args), answer in asked.items())


class Namer(wire.Pickler):
    foreign = False                              # whether code of the shot itself has a part in it

    def reducer_override(self, thing):
        file = type(thing) in (FunctionType, type) and getattr(sys.modules.get(thing.__module__), "__file__", None)
        if file and not file.startswith(OURS):
            self.foreign = True
            what = f"{thing.__qualname__} {file} {os.stat(file).st_mtime_ns}"               # another shot may have one of the same name
            if type(thing) is type: return str, (what,)
            # Two that one line made differ in what they say and in what each was given.
            def said(c): return [c.co_code, c.co_names, *map(said, c.co_consts)] if hasattr(c, "co_code") else repr(c)
            return tuple, ([what, said(thing.__code__), thing.__defaults__, thing.__kwdefaults__, [c.cell_contents for c in thing.__closure__ or ()]],)
        if type(thing) is ModuleType: return str, (thing.__name__,)
        if one := known.get(id(thing)): return str, (one.called(),)
        one, way = within.get(id(thing), (None, ""))
        return (str, (one.called()+way,)) if one else NotImplemented


def name(function, args):
    """The same for the same call in every process, or for this process only, or None for what nobody could find again. It
    ends in x if a function of the shot has a part in it."""
    args = tuple(args)
    try:
        out = io.BytesIO()
        pickler = Namer(out, 5)
        pickler.fast = True                                      # equal things look equal, whether or not they are one
        pickler.dump((function, args))
        key = blake2b(out.getbuffer(), digest_size=16).hexdigest()
        return key[:-1]+"x" if pickler.foreign else key
    except Exception:
        with suppress(TypeError):
            hash((function, args))
            return function, args


class Agreed:
    """A list of lines that grows alike in every process of a command, so a place in it means the same to all of them."""
    all = []

    def __init__(self, name):
        self.name, self.lines, self.places, self.read, self.apart = name, [], {}, 0, False
        self.all.append(self)

    def add(self, lines):
        for line in lines:
            self.places[line] = len(self.lines)
            self.lines.append(line)

    def place(self, line):
        """Where it stands. What is new comes last, after all that others have added meanwhile."""
        with shelf:
            if line not in self.places and folder and not self.apart: self.meet([line])
            if line not in self.places: self.add([line])
            return self.places[line]

    def meet(self, new):
        try:
            with open(f"{folder}/{self.name}", "a+b") as f:
                fcntl.flock(f, fcntl.LOCK_EX)
                f.seek(self.read)
                theirs = f.read()
                self.add(theirs.decode().split("\n")[:-1])
                self.read += len(theirs)
                new = [line for line in new if line not in self.places]
                try:
                    f.write(told := "".join(line+"\n" for line in new).encode())
                    f.flush()
                except OSError:
                    os.ftruncate(f.fileno(), self.read)
                    raise
                self.read += len(told)
                self.add(new)
        except OSError: self.apart = True                        # no room. From here on it counts alone, and hangs() tells the others

    def begin(self):
        """Its first lines are those of the process that asked for help."""
        lines, self.lines, self.places = self.lines, [], {}
        self.meet(lines)
        if self.apart: self.lines, self.places = lines, {line: k for k, line in enumerate(lines)}


def hangs(function, *args):
    """function(*args), when what is being made now is only right where that gives the same, such as a number each process
    hands out for itself. Whoever fetches the result asks again, and makes its own if the answer differs."""
    return hung(function(*args), function, *args)


def hung(answer, function, *args):
    """The same for something that was read before, when function(*args) gave this answer."""
    if getattr(trail, "asked", None): trail.asked[-1][function, args] = answer
    return answer


def tracked(function, *args):
    """What a call gives, and what that hangs on."""
    trail.asked = [*getattr(trail, "asked", ()), {}]
    try:
        value = function(*args)
    finally:
        *trail.asked, asked = trail.asked
    return value, asked


def taken(value, asked, function, *args):
    """What tracked() gave in another process, or what the call gives here if that hangs on something else."""
    if not fits(asked): return function(*args)
    if getattr(trail, "asked", None): trail.asked[-1].update(asked)
    return value


def reads(function):
    """For a function that opens files and has a cache of another kind. Whoever gets what it kept hangs on those files as well."""
    told = {}

    @wraps(function)
    def again(*args):
        value, asked = tracked(function, *args)
        told[args] = asked or told.get(args, {})
        for what, about in told[args]: hangs(what, *about)
        return value
    return again


@contextmanager
def alone(key, wait, ready=None):
    """Nobody else makes this meanwhile. Gives False if somebody does and it was not to wait. The system frees the place of
    one that dies."""
    with shelf: mine = making.setdefault(key, threading.RLock())
    if not mine.acquire(blocking=wait):
        yield False
        return
    place = guard is not None and isinstance(key, str) and (1, int(key[:14], 16))
    free, outer = True, getattr(trail, "locked", False)
    trail.locked = True
    try:
        if place:
            try:
                # A whole motion may have posted its pieces for us. Never lend while holding another lock.
                if ready and filing and not outer:
                    while True:
                        try:
                            fcntl.lockf(guard, fcntl.LOCK_EX | fcntl.LOCK_NB, *place)
                            break
                        except BlockingIOError:
                            if not lend(ready): sleep(.005)
                else: fcntl.lockf(guard, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB), *place)
            except OSError: free, place = wait, False            # taken, or the system fears two would wait for one another
        yield free
    finally:
        trail.locked = outer
        if place: fcntl.lockf(guard, fcntl.LOCK_UN, *place)
        mine.release()


def once(function, *args):
    return find(name(function, args), function, args)


@contextmanager
def film():
    """A fresh shelf for one run of frames, including the ones before the crew comes."""
    old = getattr(trail, "film", None)
    where = None
    with shelf, suppress(OSError):
        open_folder()
        where = tempfile.mkdtemp(dir=folder)
    trail.film = where
    try: yield
    finally:
        trail.film = old
        if where: shutil.rmtree(where, ignore_errors=True)


def whole(function, *args, local=None):
    """As once(), for something the shot itself holds. Pass every input, including the samples of any
    callbacks. Outside a film the call runs here, with its usual cache if given as local."""
    where = getattr(trail, "film", None)
    key = name(function, (where, *args)) if where else None
    if not isinstance(key, str): return local(function, *args) if local else function(*args)
    path = f"{where}/{key}"

    def read():
        if one := kept.get(key):
            if fits(one.asked):
                one.wanted()
                return one.value, one.asked
            lose(key)
        with suppress(Exception), open(path, "rb") as f:
            value, asked = wire.read(f.fileno())
            if fits(asked): return value, asked

    def make():
        with alone(key, True, partial(os.path.exists, path)):
            if found := read(): return found
            began = perf_counter()
            result = tracked(function, *args)
            took = perf_counter()-began
            if took <= least and not local: return result
            if took > least:
                with suppress(Exception):
                    raws, rest = wire.words(result)
                    if (len(rest)+sum(a.nbytes for a in raws))*8 < shutil.disk_usage(where).free:
                        put(path, (raws, rest))
                        if found := read(): return found
            # Even when a stretch cannot be filed, this process need only solve it once.
            one = Kept(result[0], took, result[1])
            one.seal()
            keep(key, one)
            return result

    value, asked = read() or make()
    if getattr(trail, "asked", None): trail.asked[-1].update(asked)
    return value


def find(key, function, args, wait=True, tell=True):
    """once(), when the name is known. Without waiting it gives nothing if somebody else is making it. What need not be told
    to the others is not filed."""
    if key is None: return function(*args)
    args = tuple(args)
    if not (one := kept.get(key)):
        with alone(key, wait) as free:
            if not free: return None
            one = kept.get(key) or keep(key, fetched(key, (function, *args)) or made(key, (function, *args), tell))
    with shelf:
        for old in (*(known[i].key for i in one.holds if i in known), key):
            if old in kept:
                kept.move_to_end(old)
                kept[old].wanted()
    if getattr(trail, "asked", None): trail.asked[-1].update(one.asked)      # what holds this hangs on the same
    return one.value


def again(key, function, *args):
    """What another process speaks of by its key. Its arguments count only where its file is gone, and if they are still the same."""
    if key not in kept and (one := fetched(key, (function, *args))): keep(key, one)
    if key not in kept and name(function, args) != key: raise LookupError(f"What {function.__qualname__} gave is gone")
    return find(key, function, args)


def made(key, call, tell):
    began = perf_counter()
    value, asked = tracked(*call)
    one = Kept(value, perf_counter()-began, asked)
    parts = one.seal()
    if parts and one.took > .002 and lasts(call[0], key):
        with suppress(OSError):
            if store(key, parts, one.size): return fetched(key, call) or one
    return parts and filing and tell and file(key, one, parts) and fetched(key, call) or one


def store(key, parts, size):
    """Put it where the next command finds it. All of that is a gigabyte at most, and a sixteenth of what the disk has left."""
    from .shared import trim
    def room(): return min(shutil.disk_usage(STORE).free/16, 1e9)
    STORE.mkdir(0o700, parents=True, exist_ok=True)
    STORE.chmod(0o700)
    ours = r"[0-9a-f]{32}(\.\d+)?"
    if size*8 > room(): trim(STORE, room(), size, ours)          # what lies there may be what takes the room
    if size*8 > room(): return False
    put(stays(key), parts, mark(key))
    trim(STORE, room(), size, ours)
    return True


def file(key, one, parts):
    """Put it where others find it, if that is quicker for them than to make it."""
    global room
    if not isinstance(key, str) or one.took <= least or one.size*8 > shutil.disk_usage(folder).free: return False
    try: put(f"{folder}/{key}", parts)
    except OSError: return False
    room += one.size
    if room > limit()/8:
        room, total = 0, 0
        files = []
        for e in os.scandir(folder):
            with suppress(FileNotFoundError):                    # another process may tidy up at the same time
                if len(e.name) == 32: files.append(((s := e.stat()).st_mtime, s.st_size, e.path))
        for _, size, path in sorted(files, reverse=True):
            total += size
            if total > limit():
                with suppress(OSError): os.unlink(path)          # whoever reads it keeps what he has
    return True


def put(path, parts, mark=b""):
    """All of it lies there or nothing."""
    part = f"{path}.{os.getpid()}"
    try:
        wire.lay(*parts, lambda size: wire.whole(part), mark)
        os.replace(part, path)
    except BaseException:
        with suppress(OSError): os.unlink(part)
        raise


def fetched(key, call):
    """What another process made, if it is right here too."""
    if not isinstance(key, str): return None
    stay = call and lasts(call[0], key)
    if not folder and not stay: return None
    with suppress(*((Exception,) if stay else (FileNotFoundError,))), open(stays(key) if stay else f"{folder}/{key}", "rb") as f:
        one = Kept(*wire.read(f.fileno(), mark=mark(key) if stay else b""), call)
        one.size = os.fstat(f.fileno()).st_size
        if stay:
            with suppress(OSError): os.utime(f.fileno())         # what is used stays longest
        if fits(one.asked): return one


def here(key, function):
    return key in kept or isinstance(key, str) and bool(folder and os.path.exists(f"{folder}/{key}")) or lasts(function, key) and os.path.exists(stays(key))


def offered(call):
    """Makes it, and gives whoever asked for it all there is to know. That goes with other answers, which is quicker than a file."""
    function, *args = call
    if function is not once: return function(*args)
    key = name(args[0], args[1:])
    find(key, args[0], args[1:], tell=False)
    one = kept.get(key)
    return one and not one.call and one.told()


def accept(key, told):
    if told and key not in kept:
        one = Kept(*told)
        if one.seal() and fits(one.asked): keep(key, one)


@cache
def limit():
    return memory()[0]//8


def keep(key, one):
    global held
    with shelf:
        if key in kept: return kept[key]
        kept[key], one.key = one, key
        one.wanted()
        # A call can give what another one gave, such as the ground itself where the camera is far from it. That stays the
        # other one's. And nothing hangs on what there is only one of, such as None or ().
        first = id(one.value) not in known and sys.getrefcount(one.value) < 1 << 28
        if not first: one.size = 0
        if one.call:
            if first: wire.names[id(one.value)] = again, (key, *one.call)
            one.size += bytes_of(one.call[1:], one.holds)        # as long as it is kept, so is what it can be made from again
        if first and isinstance(key, str):
            known[id(one.value)] = one
            inner(one, one.value)
        held += one.size
        ease(one)
        return one


def most():
    """How much may be kept now: an eighth of the memory, less if Ashen may not take that much more, but always a little, as
    what makes no frames cannot tell what it still needs."""
    global may
    if monotonic()-may[0] > .1: may = monotonic(), max(limit()//8, min(limit(), held+spare()))
    return may[1]


def ease(new=None):
    """Let go of the oldest when more is kept than may be. What is new stays, and what something was made from is as new as
    that: without the ground under a town all of the town would be made again. What somebody has still would free nothing,
    nor what the next frame would only make again. That goes only when all there is is more than may ever be kept."""
    global may
    with shelf:
        if held <= most(): return
        over, order, old = held-most()*7//8, {}, []
        stays = rooted(one for one in kept.values() if one is new or used(one) or one.at >= before and held <= limit())
        for one in reversed(kept.values()):
            todo = [one]
            while todo:
                if (one := todo.pop()).key in order: continue
                order[one.key] = one
                todo += [known[k] for k in one.holds if k in known]
        for key, one in reversed(order.items()):
            if over <= 0: break
            if key in stays: continue
            old.append(key)
            over -= one.size
        lose(*old)
        if over > 0: may = may[0], held+most()//8                # that is all there is to have for now


def rooted(some):
    """The names of these and of all that they were made from."""
    out, todo = set(), [*some]
    while todo:
        if (one := todo.pop()).key in out: continue
        out.add(one.key)
        todo += [known[k] for k in one.holds if k in known]
    return out


def used(one):
    """Whether somebody else has it too."""
    return hasattr(one.value, "__dict__") and sys.getrefcount(one.value) > 2


def went():
    """Another frame begins. A film goes on, and most of what is long unasked for is never wanted again, such as the ground
    as finely as the camera saw it from a place it has left. To keep a gigabyte while five seconds are calculated is worth
    as much as a second of making it again. What costs more to keep goes, and with it its copy on the chip, unless somebody
    has it still or it is what something was made from that stays."""
    global turn, clock, before
    turn, before, clock = turn+1, clock, process_time()
    ease()
    if turn % 16: return
    with shelf:
        lose(*kept.keys()-rooted(one for one in kept.values() if (one.size+65536)*(clock-one.at) < 5e9*one.took or used(one)))
    # A Mac holds on to the last large pieces of memory it was given back. New ones that nobody writes to take their place.
    if sys.platform == "darwin" and spare() < 0: [np.empty(1 << 22, "u1") for _ in range(100)]


def inner(one, thing, way=""):
    """The ground under a town is called after the town. Reading through it again takes longer than most of what is made with it."""
    for k, part in list(thing.items() if type(thing) is dict else getattr(thing, "__dict__", {}).items()):
        if type(part) is dict and not way and len(part) < 64: inner(one, part, f"/{k!r}")
        elif hasattr(part, "__dict__") and not isinstance(part, (type, ModuleType, FunctionType)) and id(part) not in known and id(part) not in within:
            within[id(part)] = one, f"{way}/{k!r}"
            one.parts.append(id(part))
            inner(one, part, f"{way}/{k!r}")


def lose(*keys):
    """Let go of these, and of what was made from them, or they would stay after all."""
    global held
    with shelf:
        while gone := [kept.pop(key) for key in keys if key in kept]:
            ids = set()
            for old in gone:
                held -= old.size
                if known.get(k := id(old.value), old) is not old: continue       # it is another one's
                ids.add(k)
                known.pop(k, None), wire.names.pop(k, None)
                for part in old.parts: within.pop(part, None)
            keys = [key for key, one in kept.items() if not ids.isdisjoint(one.holds)]


def fresh():
    """Before somebody begins something new: what was made from a file that has changed since is made again."""
    lose(*[key for key, one in list(kept.items()) if not fits(one.asked)])


def open_folder():
    """Where the files of this process lie, once it has helpers."""
    global least
    if not folder:
        LIES.mkdir(0o700, exist_ok=True)
        if (what := LIES.lstat()).st_uid != os.getuid() or not S_ISDIR(what.st_mode): raise PermissionError(f"{LIES} is not ours")
        sweep(LIES)
        while True:
            new = tempfile.mkdtemp(dir=LIES)
            owner = os.open(new, os.O_RDONLY)                    # stays open, and so locked, until this process ends
            fcntl.flock(owner, fcntl.LOCK_EX)
            if os.path.exists(new): break                        # nobody took it for a dead one's before it was locked
            os.close(owner)
        try:
            open(f"{new}/guard", "wb").close()
            os.mkdir(f"{new}/lists")
            with shelf:
                join(new, 0., False)
                for one in Agreed.all: one.begin()
        except OSError:
            os.close(owner)
            shutil.rmtree(new, ignore_errors=True)
            raise
        atexit.register(clear)
        times, small = [perf_counter()], Kept(None, 1., {})
        for _ in range(3):                                       # the first file is always slow
            file("0", small, small.seal())
            fetched("0", None)
            times.append(perf_counter())
        least = min(b-a for a, b in pairwise(times))


def packed():
    """What this process has made, for helpers to take along: files, each with what came since the one before. A new helper
    takes all of them, a warm one those it lacks."""
    global trunks
    if sum(os.fstat(file).st_size for file in trunks) > limit():
        for file in trunks: os.close(file)
        trunks = []                                              # much of it is long gone here. Begin again
        with shelf:
            for one in kept.values(): one.packed = False
    with shelf: mine = [*kept.items()]                           # whoever draws goes on making and letting go
    new = {key: one for key, one in mine
           if one.sealed and one.took > least and isinstance(key, str) and not one.call and not one.packed}
    if new:
        try: trunks.append(wire.pack(new, folder=folder))
        except OSError: return trunks
    for one in new.values(): one.packed = True
    return trunks


def unpack(trunk):
    for key, one in trunk.items():
        if key not in kept and fits(one.asked): keep(key, one)


def join(where, seconds, active=True):
    """Use the files that lie there, as a helper does all its life."""
    global folder, guard, least, filing
    folder, guard, least, filing = where, open(f"{where}/guard", "r+b"), seconds, active


def post(calls, seconds):
    """Lay out a list of calls with their names, for whoever has nothing to do, and say how long it may take one alone. The
    open file is locked as long as whoever wrote the list lives."""
    file, new = tempfile.mkstemp(dir=folder)
    try:
        fcntl.flock(file, fcntl.LOCK_EX)
        wire.lay(*wire.words(calls), lambda size: wire.whole(os.dup(file)))
        path = f"{folder}/lists/{os.path.basename(new)}-{round(seconds*1000)}"
        os.replace(new, path)
    except BaseException:
        os.close(file)
        os.unlink(new)
        raise
    return file, path


def tear(file, path, unwanted):
    """The list is done. Whoever still makes one that nobody wants twice sees that and takes it away himself."""
    with suppress(OSError): os.unlink(path)
    os.close(file)
    for key in unwanted: drop(key)


def posted():
    return os.listdir(f"{folder}/lists") if folder else []


def tidy():
    """Take down the lists of the dead."""
    for name in posted():
        with suppress(OSError), open(f"{folder}/lists/{name}", "rb") as f:
            fcntl.flock(f, fcntl.LOCK_SH | fcntl.LOCK_NB)
            os.unlink(f.name)


def lend(stop, begin=lambda: None):
    """Go through the lists that others have posted, and make and file what nobody is at. Says whether there was one, and
    calls begin() before a piece, if it has not for a while."""
    global walked
    names = set(posted())
    walked &= names
    if not (new := names-walked): return False
    said = 0.
    for file in new:
        there = partial(os.path.exists, path := f"{folder}/lists/{file}")
        with suppress(OSError):
            with open(path, "rb") as f: calls = wire.read(f.fileno())
            first = os.getpid() % len(calls)
            for key, function, args, wanted in calls[first:]+calls[:first]:
                if stop(): return True
                if not there(): break
                if perf_counter()-said > .05: said = begin() or perf_counter()
                with suppress(Exception):                        # whoever asked meets the reason first-hand
                    if not here(key, function): find(key, function, args, wait=False) if wanted else leave(key, function, args)
                if not wanted and not there(): drop(key)
        walked.add(file)
    return True


def leave(key, function, args):
    """Make a piece that nobody wants twice, for whoever asked to pick up."""
    with alone(key, False) as free:
        if not free or here(key, function): return
        put(f"{folder}/{key}", wire.words(tracked(function, *args)))


def begin(key, function, args):
    """The same for whoever asked, if nobody is at it: a list with the piece, or an empty one. An empty file tells the others."""
    with alone(key, False) as free:
        if not free or here(key, function): return []
        made = [function(*args)]
        with suppress(OSError): open(f"{folder}/{key}", "xb").close()
        return made


def pick(key, function, args):
    """What somebody left, once he is done, to be written to as if it had been made here."""
    with alone(key, True):
        with suppress(OSError), open(f"{folder}/{key}", "r+b") as f: return taken(*wire.read(f.fileno(), change=True), function, *args)
        return function(*args)


def drop(key):
    with suppress(OSError): os.unlink(f"{folder}/{key}")


def clear():
    """Only one can take the folder away, and then nobody finds it to put more in."""
    with suppress(OSError):
        os.rename(folder, folder+"-gone")
        shutil.rmtree(folder+"-gone", ignore_errors=True)


def sweep(ours):
    """Files whose process is dead."""
    for old in ours.iterdir():
        with suppress(OSError):
            owner = os.open(old, os.O_RDONLY | os.O_NOFOLLOW)
            try:
                fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
                shutil.rmtree(old, ignore_errors=True)
            finally:
                os.close(owner)
