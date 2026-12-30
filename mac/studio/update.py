"""A newer Ashen. `./run.sh update` gets the newest release and exchanges what belongs to the engine. The Mac app uses the
same exchange. This file needs only Python itself, because it also runs while everything around it is being replaced.

.ashen-app   the version a release put here, which begins with its time
.ashen-files what that release put here, as `shasum` writes it. A file that differs from it was changed by somebody.
.ashen-next  a whole new engine on its way in. While it is there, every command first finishes the exchange.
.ashen-update marks a folder that this file made. Only such a folder is finished or cleared away.

The exchange holds to one law. Only what the list knows as Ashen's is ever removed. Everything else is somebody's, and when
it is in the way it goes to kept/. Each step is a rename on the same disk: what was there steps aside, the new one comes in,
and what stepped aside is looked at last, so what somebody saves meanwhile counts too. What is done is no longer in
.ashen-next, so it can be cut off anywhere and goes on from there. What cannot be done is undone.

Once a day at most, the answer of a render starts a look at the newest release in the background, and a later answer says
what it found. It sends nothing about the person or their work. `./run.sh update off` turns that off, here and in the app."""
from contextlib import contextmanager, nullcontext, redirect_stdout, suppress
import base64
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[2]
HOME = "https://github.com/embwl0x/ashen-engine"
FILES = os.environ.get("ASHEN_RELEASE") or HOME+"/releases/latest/download"          # another place to try a release from
NOTE = Path(os.environ.get("XDG_CACHE_HOME") or Path.home()/".cache")/"ashen"/"update.json"
OFF = Path.home()/".config"/"ashen"/"updates-off"
APP, LIST, NEXT, NEW, MARK = ".ashen-app", ".ashen-files", ".ashen-next", ".ashen-new-", ".ashen-update"
MADE = (".python", ".venv-metal", ".build/ashen.dylib", ".build/compiler.key")     # what setup makes, and what the Mac app brings ready
FIRST = ("mac/studio/update.py", "run.sh")                   # they finish an exchange that was cut off
ENTRY = (*FIRST, "gpu/__main__.py")                         # CUDA is only in the Linux package
# In a Python nobody added to, beside its packages: what is there, and the folders that others put things into as well.
PLAIN = re.compile(r"BUILD|installed\.lock|pyvenv\.cfg|CACHEDIR\.TAG|\.gitignore|\.lock|\.temp|cpython-[^/]*|share/man/man1/python[\d.]*"
                   r"|bin/((python|pip|pydoc|idle)[\d.]*(-config)?|activate(\.[a-z]+\d?|_this\.py)?|(deactivate|pydoc)\.bat)|include/python3[^/]*/([^/]+\.h|cpython|internal)"
                   r"|lib/((libpython3|(lib)?(tcl|tk)\d|itcl\d|thread\d)[^/]*|pkgconfig/python[^/]*|python3[^/]*/(LICENSE\.txt|EXTERNALLY-MANAGED|build-details\.json|lib-dynload|config-3[^/]*|_sysconfig[^/]*|__(phello|hello)__(\.py)?|test"
                   r"|(%s)(\.py)?|site-packages/(README\.txt|_virtualenv\.(py|pth))))" % "|".join(sys.stdlib_module_names))
OPEN = re.compile(r"bin|include(/python3[^/]*)?|share(/man(/man1)?)?|lib(/pkgconfig|/python3[^/]*(/site-packages)?)?")
OURS = re.compile(r"(https?://([^/@]+@)?|(ssh://)?git@)github\.com[:/](embwl0x|nkieswetter)/ashen-engine(\.git)?/?", re.I)
# Who signs the Mac app of a release. The app asks the same of a newer one.
SIGNED = ('identifier "io.github.embwl0x.ashen" and anchor apple generic and certificate 1[field.1.2.840.113635.100.6.2.6] exists'
          ' and certificate leaf[field.1.2.840.113635.100.6.1.13] exists and certificate leaf[subject.OU] = "874CVT94G2"')
DAY = 86400
LIMIT = 1 << 20                                           # JSON request or scene, in bytes
SCENE_INPUT = ("read", "validate", "edit", "inspect", "frame", "preview", "board", "render", "export", "link")


class Stop(Exception):
    """Why nothing was changed, in words for the person."""


def read(file):
    try:
        found = json.loads(file.read_text())
        return found if isinstance(found, dict) else {}
    except (OSError, ValueError):
        return {}


def git(folder, *words, **how):
    with tempfile.TemporaryFile("w+") as said:                # and not a pipe, which would end git with whoever started it
        done = subprocess.run(["git", "-C", str(folder), *words], stdout=subprocess.PIPE, stderr=said, text=True, stdin=subprocess.DEVNULL,
                              env={**os.environ, "GIT_TERMINAL_PROMPT": "0"}, **how)
        said.seek(0)
        done.stderr = said.read()
        return done


def version(folder):
    try:
        return (folder/APP).read_text().strip()
    except OSError:
        return ""


def newer(newest):
    """Whether this folder lacks the release."""
    there = newest.get("version")
    if not isinstance(there, str):
        return False
    if here := version(ROOT):
        return here < there
    if not (ROOT/".git").exists():
        return False                                          # nobody can say how old this folder is
    try:
        return git(ROOT, "merge-base", "--is-ancestor", there.rpartition("-")[2], "HEAD", timeout=5).returncode != 0
    except (OSError, subprocess.SubprocessError):
        return False


def name(newest):
    return "Ashen "+str(newest.get("name") or newest["version"].partition("-")[0])


def fetch(what, to, *how, **more):
    return subprocess.run(["curl", "-fL", "-A", "Ashen", "--connect-timeout", "15", "--speed-limit", "1000", "--speed-time", "30", *how, "-o", str(to), f"{FILES}/{what}"], stdin=subprocess.DEVNULL, **more)


def look():
    """Read what the newest release says about itself, and keep it for the answers of the next day."""
    try:
        newest = json.loads(fetch("Ashen-Mac-App.json", "-", "-sS", "--max-time", "30", stdout=subprocess.PIPE).stdout)
    except ValueError:
        return None
    if isinstance(newest, dict) and isinstance(newest.get("version"), str):
        with suppress(OSError):                               # a full disk only means that it is asked again
            keep({"looked": time.time(), **newest})
        return newest


def keep(note):
    NOTE.parent.mkdir(parents=True, exist_ok=True)
    fresh = NOTE.with_suffix(f".{os.getpid()}")
    try:
        fresh.write_text(json.dumps(note))
        os.replace(fresh, NOTE)
    except OSError:
        fresh.unlink(missing_ok=True)
        raise


def notice():
    """One line for an agent when a newer Ashen is out, or None. It never waits for the network and never fails."""
    try:
        if OFF.exists():
            return None
        note = read(NOTE)
        if not 0 <= time.time()-note.get("looked", 0) < DAY:
            keep({**note, "looked": time.time()})             # first, so that a computer without internet tries once a day too
            subprocess.Popen([sys.executable, "-I", "-B", __file__, "--look"], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL, start_new_session=True)
        return f"{name(note)} is out: ./run.sh update" if newer(note) else None
    except Exception:
        return None


# Who works with the engine. The system lets go of these locks when the last process that has them ends, however it ends.

def generation():
    with suppress(OSError):
        return (ROOT/".build"/"engine.lock").read_text().strip()
    return ""


LAUNCHER = None
STARTED = os.environ.pop("ASHEN_STARTED", None)              # what engine.lock said when run.sh began
HELD = os.environ.get("ASHEN_HELD")                          # the Ashen that whoever started this works with
LOCKS = []
ASKED = sys.argv[1:2] in (["--put"], ["--pull"])                # the app started this and can give it up while it waits


def lock(folder, name, shared=False, told=None):
    """An open lock file, and whether somebody else had it first."""
    import fcntl
    (folder/".build").mkdir(exist_ok=True)
    file, how = open(os.open(folder/".build"/name, os.O_RDWR | os.O_CREAT, 0o644), "rb+", buffering=0), fcntl.LOCK_SH if shared else fcntl.LOCK_EX
    LOCKS[:] = [file, *(f for f in LOCKS if not f.closed)]
    try:
        fcntl.flock(file, how | fcntl.LOCK_NB)
        return file, False
    except BlockingIOError:
        if not shared and HELD == str(folder):
            file.close()
            raise Stop("This update was started by something that works with the same Ashen, such as a script, and each would wait for the other. Run ./run.sh update when that has ended") from None
        if told:
            print(told, file=sys.stderr, flush=True)
        fcntl.flock(file, how)
        return file, True


def locks():
    """For a process that goes on when this one has ended."""
    return [f.fileno() for f in LOCKS if not f.closed]


def bootstrap(words, launcher):
    """Start a direct Python launcher before importing any replaceable modules."""
    global STARTED, LAUNCHER
    LAUNCHER = launcher
    STARTED = generation()
    if (ROOT/NEXT/MARK).is_file():
        with redirect_stdout(sys.stderr):
            if recover(): raise SystemExit(1)
        again(words)
    return use(words)


def use(words=None):
    """Hold on to the engine here until this is closed, so that nobody exchanges it meanwhile. A command gives its words, and
    starts again when the engine is no longer the one it began with."""
    if words and not {"-h", "--help"}.intersection(words) and (
            words[:2] == ["shot", "-"] or words == ["agent", "call"] or
            words[0] == "agent" and words[2:3] == ["-"] and words[1] in SCENE_INPUT):
        try:
            asked = tempfile.TemporaryFile()
        except OSError:
            pass                                             # keep stdin intact for the bounded JSON read after locking
        else:
            with asked:                                      # whoever writes it may take long, and update meanwhile
                left = LIMIT+1 if words[0] == "agent" else sys.maxsize
                while left and (more := os.read(0, min(1 << 16, left))):
                    asked.write(more)
                    left -= len(more)
                asked.seek(0)
                os.dup2(asked.fileno(), 0)
    try:
        file, _ = lock(ROOT, "engine.lock", shared=True)
    except (ImportError, OSError):                            # Windows, or a folder nobody can write to and so nobody updates
        return nullcontext()
    os.environ["ASHEN_HELD"] = str(ROOT)
    if words is not None and changed():
        again(words)
    return file


def changed():
    """Whether this process began with another engine than the one that is here now, or with a half one."""
    if STARTED is None:
        return False
    with suppress(OSError):
        return (ROOT/NEXT/MARK).is_file() or generation() != STARTED
    return False


def again(words):
    os.environ.pop("ASHEN_HELD", None)
    if HELD:
        os.environ["ASHEN_HELD"] = HELD
    if LAUNCHER:
        os.execv(sys.executable, LAUNCHER)
    os.execv(ROOT/"run.sh", ["run.sh", *words])


@contextmanager
def alone(folder):
    """Nobody works with the engine and nobody sets it up. Whoever began before notices by the word in engine.lock."""
    with lock(folder, "engine.lock", told="Something is being drawn. The new engine goes in when that is done…")[0] as engine, lock(folder, "setup.lock")[0]:
        def note():
            os.pwrite(engine.fileno(), os.urandom(8).hex().encode()+b"\n", 0)
        note()
        if ASKED:                                             # from here on it is not given up half way
            before = signal.signal(signal.SIGTERM, signal.SIG_IGN)
            print("The new engine goes in now", file=sys.stderr, flush=True)
        try:
            yield
        finally:
            note()
            if ASKED:
                signal.signal(signal.SIGTERM, before)


@contextmanager
def updating(folder):
    """One update of a folder at a time. It begins with what an earlier one left."""
    if HELD == str(folder):
        lock(folder, "engine.lock")[0].close()                # says so at once when it could only wait for itself
    with lock(folder, "update.lock", told="Another update is at work in this folder. Waiting for it…")[0]:
        for old in folder.glob(NEW+"*"):
            if (old/MARK).is_file() and not old.is_symlink():
                clear(old)
            elif re.fullmatch(r"[0-9a-f]{8}", old.name.removeprefix(NEW)):
                with suppress(OSError):
                    old.rmdir()                               # empty, so it was cut off just before or after it had the mark
        yield finish(folder)


# Exchanging the engine.

def listed(folder):
    return {path: digest for digest, path in (line.split("  ", 1) for line in (folder/LIST).read_text().splitlines())}


def digest(file):
    if file.is_symlink() or not file.is_file():
        return None
    return hashlib.sha256(file.read_bytes()).hexdigest()


def whole(fresh):
    """A package holds what its list says, or it is not used."""
    with suppress(OSError, ValueError):
        new = listed(fresh)
        if version(fresh) and all(path in new for path in FIRST) and all(digest(fresh/path) == has for path, has in new.items()):
            return
    raise Stop("The new engine is damaged")


def put(fresh, folder):
    """Put a new engine where an older one is, with or without a list. Takes, own files and everything Ashen did not bring stay
    where they are. A file of Ashen that somebody changed stays as it is while the new release has the same one. Otherwise the
    new one takes its place and the changed one goes to kept/. For a `whole` engine and whoever has `updating`."""
    (fresh/MARK).touch()
    os.sync()                                                 # the new engine is on the disk before anything makes room for it
    with alone(folder):
        if os.path.lexists(folder/NEXT):                      # `finish` left it, so it is somebody's
            to = spot(folder, NEXT)
            to.parent.mkdir(parents=True, exist_ok=True)
            os.rename(folder/NEXT, to)
            print(f"A folder of yours named {NEXT} was in the way. It is {to} now.", file=sys.stderr)
        os.rename(fresh, folder/NEXT)
        return exchange(folder)


def finish(folder):
    if not (folder/NEXT/MARK).is_file():
        return {"kept": [], "in": None, "changed": []}
    with alone(folder):
        return exchange(folder)


def spot(folder, path):
    """A free place in kept/."""
    to = folder/"kept"/(version(folder) or "before")/path
    while os.path.lexists(to):
        to = to.with_name(to.name+".older")
    return to


def exchange(folder):
    fresh = folder/NEXT
    was = fresh/".ashen-was"                                  # what stepped aside, a folder for each time this began
    resumed = was.exists()
    aside = was/str(len(list(was.iterdir())) if resumed else 0)
    new = listed(fresh) if (fresh/LIST).exists() else {}      # the list goes in when all that is on it has
    old = {}
    with suppress(OSError, ValueError):
        old = listed(folder)
    where = folder/"kept"/(version(folder) or "before")
    kept, stay, undo = [], [], []

    def make(at):
        if not at.is_dir():
            make(at.parent)
            at.mkdir()
            undo.append(lambda: empty(at))

    def empty(at):
        with suppress(OSError):                               # only when nothing is left in it
            at.rmdir()
            return True

    def back(to, there):
        if os.path.lexists(to):                               # it may still have both names
            same = os.path.lexists(there) and os.path.samestat(os.lstat(to), os.lstat(there))
            os.unlink(to) if same else os.replace(to, there)

    def move(there, to):
        make(to.parent)
        undo.append(lambda: back(to, there))
        os.rename(there, to)

    def leave(path, last=False):
        """Step aside. There is no moment without run.sh, nor without the list."""
        there, to = folder/path, aside/path
        if last or path not in (*ENTRY, LIST, APP) or there.is_dir() and not there.is_symlink():
            return move(there, to)
        make(to.parent)
        undo.append(lambda: back(to, there))
        if there.is_symlink():
            os.symlink(os.readlink(there), to)
        else:
            try:
                os.link(there, to)
            except OSError:                                   # this disk has no second names
                shutil.copy2(there, fresh/".ashen-copy")
                os.rename(fresh/".ashen-copy", to)

    def come(path):
        there, coming = folder/path, fresh/path
        make(there.parent)
        undo.append(lambda: os.path.lexists(coming) or os.rename(there, coming))
        os.replace(coming, there)

    def linked(path):
        """The first folder on the way to a file that is a link or no folder. It is somebody's."""
        return next((at for at in reversed(Path(path).parents[:-1]) if (folder/at).is_symlink() or os.path.lexists(folder/at) and not (folder/at).is_dir()), None)

    def place(path):
        if not os.path.lexists(fresh/path):
            return                                            # it went in before the exchange was cut off
        if at := linked(path):
            leave(at)
        if os.path.lexists(folder/path):
            if digest(folder/path) == new[path]:
                return
            if old.get(path) == new[path]:
                stay.append(path)
                return
            leave(path)
        come(path)

    def keep(thing, path):
        move(thing, spot(folder, path))
        kept.append(str(path))

    def sort():
        """Look at all that stepped aside. What is not Ashen's goes to kept/."""
        pins = [folder/"mac-arm64.lock", *was.glob("*/mac-arm64.lock"), *was.glob("*/.venv-metal/installed.lock")]
        for turn in was.iterdir():
            for at, folders, files in os.walk(turn):
                for path in [Path(at, f).relative_to(turn).as_posix() for f in (*folders, *files)]:
                    thing = turn/path
                    if path in MADE[:2]:
                        for more in added(thing, pins):
                            keep(thing/more, Path(path)/more)
                    elif path in (*MADE, LIST, APP):
                        continue
                    elif thing.is_symlink() or not thing.is_dir() or path in new:
                        if (has := digest(thing)) is None or has != old.get(path):
                            keep(thing, path)
                folders[:] = [f for f in folders if (path := Path(at, f).relative_to(turn).as_posix()) not in MADE and path not in new]

    try:
        make(aside)
        if new:
            for path in ENTRY:
                if path in new: place(path)
            gone = [path for path in old if path not in new and not linked(path) and digest(folder/path) == old[path]]
            for path in gone:                                 # the release has no such file any more
                leave(path, last=True)
            if not old:                                       # nobody knows whose a file is, and one among the code can get in its way
                for code in ("mac", "linux"):
                    if (code+"/main.py") in new and not (folder/code).is_symlink():
                        for at, folders, files in os.walk(folder/code):
                            for path in (Path(at, f).relative_to(folder) for f in [*files, *(d for d in folders if Path(at, d).is_symlink())]):
                                if path.as_posix() not in new:
                                    leave(path)
                                    gone.append(path)
            for at in sorted({at for path in gone for at in Path(path).parents[:-1]}, key=lambda at: -len(at.parts)):
                if empty(folder/at):
                    undo.append(lambda at=folder/at: at.mkdir(exist_ok=True))
            for path in new:
                place(path)
            for path in MADE:
                if os.path.lexists(fresh/path):
                    if os.path.lexists(folder/path):
                        leave(path)
                    come(path)
            sort()
        for path in (LIST, APP):                              # the version last. With it the exchange is done
            if os.path.lexists(fresh/path):
                if os.path.lexists(folder/path):
                    leave(path)
                come(path)
    except BaseException:
        for step in reversed(undo):
            step()
        if not resumed:                                       # everything is as it was
            drop(fresh)
        raise
    drop(fresh)
    return {"kept": kept, "in": str(where) if kept else None, "changed": stay}


def added(env, pins):
    """What somebody put into a Python that setup or the app had made. Its own packages list their files, and `pins` say which
    packages those are. A link is kept as a link, and what it leads to is not looked at."""
    if env.is_symlink() or not env.is_dir():
        return [Path()]
    def plain(name):
        return re.sub(r"[-_.]+", "-", name).lower()
    ours = {plain(f"{name}-{number}") for file in pins if file.is_file() for name, number in re.findall(r"^([\w.-]+)==([^\s;]+)", file.read_text(), re.M)}
    found, homes = [], [env, *(at for at in env.glob("cpython*") if at.is_dir() and not at.is_symlink())]
    for home in homes:
        known = {}
        for record in home.glob("lib/python3*/site-packages/*.dist-info/RECORD"):
            package = record.parent.name.removesuffix(".dist-info")
            if plain(package) in ours or package.rpartition("-")[0] == "pip":
                site = record.parent.parent.relative_to(home)
                known |= {os.path.normpath(site/path.strip('"')): sha for path, sha, *_ in (line.rsplit(",", 2) for line in record.read_text(errors="replace").splitlines() if line.count(",") > 1)}
        folders = {str(at) for path in known for at in Path(path).parents}

        def same(there, path):
            """As its package brought it. A library is signed again for the app, so its package cannot say it of that."""
            how, _, sha = known[path].partition("=")
            return there.suffix in (".so", ".dylib") or how != "sha256" or there.is_file() and base64.urlsafe_b64encode(hashlib.sha256(there.read_bytes()).digest()).decode().rstrip("=") == sha

        def look(at):
            for there in sorted(at.iterdir()):
                path, link = there.relative_to(home).as_posix(), there.is_symlink()
                if there in homes or PLAIN.fullmatch(path) or not link and (path in known and same(there, path) or there.name in ("__pycache__", ".DS_Store")):
                    continue
                if (path in folders or OPEN.fullmatch(path)) and there.is_dir() and not link:
                    look(there)
                else:
                    found.append(there.relative_to(env))
        look(home)
    return found


def drop(folder):
    """Half a new engine must never look like a whole one, so it gets another name first."""
    left = folder.with_name(NEW+os.urandom(4).hex())
    os.rename(folder, left)
    clear(left)


def clear(folder):
    """The mark goes last, so that whatever is left of it can still be told from somebody's own."""
    with suppress(OSError):
        for at in list(folder.iterdir()):
            if at.name != MARK:
                shutil.rmtree(at, ignore_errors=True) if at.is_dir() and not at.is_symlink() else at.unlink()
        if [at.name for at in folder.iterdir()] == [MARK]:
            (folder/MARK).unlink()
        folder.rmdir()


def renew(fresh, folder):
    """The app, with an engine it carries, for any folder with an Ashen that is not in git."""
    fresh, folder = Path(fresh).resolve(), Path(folder).resolve()
    if (folder/".git").exists():
        raise Stop("This Ashen is a git checkout, which belongs to whoever works in it")
    if not (folder/"run.sh").is_file() or not (folder/"mac").is_dir():
        raise Stop("There is no Ashen in this folder")
    whole(fresh)
    with updating(folder) as done:
        ready = os.access(folder/".venv-metal"/"bin"/"python", os.X_OK) and (folder/".build"/"ashen.dylib").is_file()       # a ZIP nobody set up is not
        if version(folder) < version(fresh) or version(folder) == version(fresh) and not ready:
            more = put(fresh, folder)
            done = {"kept": done["kept"]+more["kept"], "in": more["in"] or done["in"], "changed": more["changed"]}
        return done


def told(done):
    if done["kept"]:
        some = ", ".join(done["kept"][:3])+(f" and {len(done['kept'])-3} more" if len(done["kept"]) > 3 else "")
        print(f"The new release has its own {some}. What you had there is in {done['in']}.")
    if done["changed"]:
        print(f"What you changed in {', '.join(done['changed'][:3])}{' and more' if len(done['changed']) > 3 else ''} is still there.")


# The command.

def pull(folder, release):
    """A git checkout belongs to whoever works in it. It only moves forward to the release, and only when nothing is open."""
    folder = Path(folder).resolve()
    if not (folder/".git").exists():
        raise Stop("This folder is not a git checkout")

    def ask(*words, **how):
        done = git(folder, *words, **how)
        if done.returncode:
            said = done.stderr.strip().splitlines() or ["nothing"]
            at = next((k for k, line in enumerate(said) if line.startswith(("fatal:", "error:"))), -1)
            files = [line.strip() for line in said[at+1:] if line.startswith("\t")] if at >= 0 else []
            raise Stop("git could not do it and said: "+" ".join([re.sub("^(fatal|error): ", "", said[at]).rstrip("."), ", ".join(files[:4])]).strip())
        return done.stdout

    def has(one, other):
        return git(folder, "merge-base", "--is-ancestor", one, other).returncode == 0

    with updating(folder):
        if changed := [line[3:] for line in ask("status", "--porcelain", "--untracked-files=no").splitlines()]:
            raise Stop(f"There are changes in {', '.join(changed[:4])}{' and more' if len(changed) > 4 else ''} that are not committed")
        branch = lambda: git(folder, "branch", "--show-current").stdout.strip()
        if not (mine := branch()):
            raise Stop("This git checkout is not on a branch")
        head = ask("rev-parse", "HEAD")
        remote = git(folder, "config", f"branch.{mine}.remote").stdout.strip() or "origin"
        if not OURS.fullmatch(git(folder, "config", f"remote.{remote}.url").stdout.strip()):
            raise Stop("This git checkout does not come from github.com/embwl0x/ashen-engine")
        commit = release.rpartition("-")[2]
        if not has(commit, "HEAD"):
            ask("-c", "http.lowSpeedLimit=1000", "-c", "http.lowSpeedTime=30", "fetch", "--no-tags", HOME, "main")
            if not has(commit, "FETCH_HEAD"):
                raise Stop("The release is not in the main branch on GitHub yet")
            if not has("HEAD", commit):
                raise Stop("This git checkout has commits of its own, so it cannot simply move forward")
            with alone(folder):
                # Its own hooks could start a render that waits for this one. It is not cut off with whoever started it, and
                # nobody else begins before it is done. Waiting may have taken long.
                if (branch(), ask("rev-parse", "HEAD")) != (mine, head):
                    raise Stop("This git checkout was changed meanwhile")
                ask("-c", "core.hooksPath=/dev/null", "-c", "gc.auto=0", "-c", "maintenance.auto=false", "merge", "-q", "--ff-only", "--no-overwrite-ignore", commit,
                    start_new_session=True, pass_fds=locks())
    return {"kept": [], "in": None, "changed": []}


def get(newest):
    """Fetch the release beside what is here and exchange the engine."""
    mac = sys.platform == "darwin"
    package = "Ashen-Mac-App.aar" if mac else "Ashen-Linux-Engine.tar.gz"
    with updating(ROOT) as done:
        if not newer(newest):                                 # somebody else was quicker
            return done
        sums = newest.get("sha256")
        if not isinstance(sums, dict) or not sums.get(package):
            raise Stop("The release has no engine for this computer yet")
        work = ROOT/(NEW+os.urandom(4).hex())
        work.mkdir()
        try:
            (work/MARK).touch()
            print(f"Getting {name(newest)}…", flush=True)
            if fetch(package, work/"package", "-#", "--retry", "2").returncode:
                raise Stop("The download did not come through"+room())
            with open(work/"package", "rb") as file:
                if hashlib.file_digest(file, "sha256").hexdigest() != sums[package]:
                    raise Stop("The download is not complete or not the release")
            def unpack(*step):
                if "-d" in step:
                    step[-1].mkdir()
                if subprocess.run(step, stdin=subprocess.DEVNULL).returncode:
                    raise Stop("The download could not be opened"+room())
            if mac:                                           # with its own Python and the renderer already built
                app = work/"app"/"Ashen.app"
                unpack("aa", "extract", "-i", work/"package", "-d", work/"app")
                if subprocess.run(["/usr/bin/codesign", "--verify", "--deep", "--strict", "--all-architectures", "-R="+SIGNED, app], stdin=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode:
                    raise Stop("The download is not signed by the maker of Ashen, so it was thrown away")
                unpack("aa", "extract", "-i", app/"Contents"/"Resources"/"Engine.aar", "-d", work/"ashen-engine")
            else:
                unpack("tar", "-xzf", work/"package", "-C", work)
            fresh = work/"ashen-engine"
            if version(fresh) != newest["version"]:
                raise Stop("The download is another version than the release says")
            whole(fresh)
            return put(fresh, ROOT)
        finally:
            clear(work)


def room():
    free = shutil.disk_usage(ROOT).free//2**20
    return f". This disk has only {free} MB free" if free < 1000 else ""


def why(exc, folder):
    named = isinstance(exc, OSError) and exc.strerror and exc.filename
    return f"{exc.strerror}: {os.path.relpath(exc.filename, folder)}" if named else str(exc)


def recover():
    try:
        with updating(ROOT) as done:
            told(done)
        return 0
    except (Stop, OSError) as exc:
        print(f"{why(exc, ROOT)}. Run ./run.sh update and try again.")
        return 3


def main(words):
    if words[:1] == ["--look"]:
        look()
        return 0
    if words[:1] in (["--put"], ["--pull"]):                  # the app: --put ENGINE FOLDER, or --pull FOLDER for a git checkout
        try:
            print(json.dumps(renew(*words[1:3]) if words[0] == "--put" else pull(words[1], version(ROOT))))
            return 0
        except (Stop, OSError) as exc:
            print(json.dumps({"error": why(exc, words[-1])}))
            return 1
    if words == ["--finish"]:                                 # every command, when an exchange was cut off
        sys.stderr = sys.stdout                               # run.sh hides what a Python says that cannot even start
        return recover()
    if words in (["off"], ["on"]):
        OFF.parent.mkdir(parents=True, exist_ok=True)
        OFF.touch() if words == ["off"] else OFF.unlink(missing_ok=True)
        print("Ashen no longer looks for a newer version by itself. ./run.sh update still does." if words == ["off"] else "Ashen looks for a newer version once a day.")
        return 0
    if words:
        print("Usage: ./run.sh update        Get the newest Ashen. Takes and your own files stay\n"
              "       ./run.sh update off    Do not look for a newer one once a day. on turns it back on")
        return words[0] not in ("-h", "--help", "help")
    checkout = (ROOT/".git").exists()
    if not checkout and not version(ROOT):
        print(f"This folder does not say which Ashen it is. Get the newest one as ONBOARDING.md says, from {HOME}/releases/latest. After that ./run.sh update works.")
        return 1
    if not shutil.which("curl"):
        print("Install curl first.")
        return 1
    try:
        with updating(ROOT) as done:                          # also clears away what a download that was cut off left
            told(done)
        newest = look()
        if not newest:
            print("Could not reach the newest release. Nothing was changed.")
            return 1
        if not newer(newest):
            print("This is the newest Ashen.")
            return 0
        told(pull(ROOT, newest["version"]) if checkout else get(newest))
    except (Stop, OSError) as exc:
        print(f"{why(exc, ROOT)}. "+("What is done so far is finished by the next command here." if (ROOT/NEXT).exists() else "Nothing was changed."))
        if checkout:
            print("Commit your work and extract the newest package over this folder. git then shows what is new." if version(ROOT) else f"To bring the release in yourself: git pull {HOME} main")
        return 1
    if not checkout and subprocess.run([str(ROOT/"run.sh"), "setup"], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL).returncode:
        print("The new engine is in place, but setting it up did not finish. When what it says above is fixed, run ./run.sh setup.")
        return 1
    print(f"\n{name(newest)} is ready."+"".join(f"\n· {line}" for line in newest.get("news", []))+"\n\nIf your agent uses Ashen as MCP tools, restart it once.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
