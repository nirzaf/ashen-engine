"""What the person at the Mac app says about a picture. The app leaves each note in takes/.live/said of the checkout the
picture is from. Every answer of the engine takes along the notes of its own checkout. `./run.sh agent listen` waits for
them in every checkout of this Ashen and ends with the first. A note goes to whoever renames it first, so nobody gets it twice.
It carries the number of that process until the answer is out. Should the process end before, the note waits again.
Only what comes with Python is used here, so that waiting costs next to nothing."""
import argparse
import json
import os
from pathlib import Path
import re
import select
import signal
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
SAID = Path("takes/.live/said")
FIRST = 1                                    # seconds that a note is left to who works in the checkout it is about
HELD = []                                    # notes that this process has and has not given to anybody yet
WEEK = 7*86400                               # seconds that the pictures of a note stay after they were made
ENDS = {signal.SIGTERM, signal.SIGINT, *([signal.SIGHUP] if hasattr(signal, "SIGHUP") else [])}
HOW = ("When a person watches in the Ashen app, run ./run.sh agent listen in the background, while you work and after you are done. "
       "It gives their words, file, second and spot. Read on for what they pointed at and change for where it is written, or only_this for that one copy of a row. "
       "Where a note says that the scene did not answer in time, ask again with ./run.sh agent point TAKE X Y --at S. Do what they say first, then start it again.")


def checkouts():
    """This Ashen, the one it is a worktree of, and all other worktrees of that one, read from the files git keeps about them.
    With them the folders where git writes when another one comes."""
    git = ROOT/".git"
    try:
        link = Path(ROOT, git.read_text().removeprefix("gitdir:").strip())
        if link.parent.name == "worktrees":
            git = link.parent.parent
    except OSError:                          # a folder, or none in a downloaded Ashen
        pass
    all, books = [ROOT, git.parent], [git/"worktrees"] if git.is_dir() else []
    for book in git.glob("worktrees/*"):
        try:
            tree = Path(book, (book/"gitdir").read_text().strip()).parent
        except OSError:                      # git is still at it
            tree = None
        if tree and tree.is_dir():
            all.append(tree)
        elif book.is_dir():
            books.append(book)
    return list(dict.fromkeys(p.resolve() for p in all)), books


def alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except OSError:
        pass
    return True


def waiting(root=ROOT):
    for file in (root/SAID).glob("*.[0-9]*"):
        if (pid := file.suffix[1:]).isdigit() and not alive(int(pid)):
            back(file)
    return sorted((root/SAID).glob("*.json"))


def back(mine):
    try:
        os.replace(mine, mine.with_suffix(".json"))
    except OSError:                          # somebody else put it back
        pass


def take(files):
    """The notes among these that nobody else got, each with the name it has now."""
    out = []
    for file in files:
        mine = file.with_suffix(f".{os.getpid()}")
        try:
            os.replace(file, mine)
        except OSError:
            continue
        try:
            note = json.loads(mine.read_text())
            if not isinstance(note, dict): raise ValueError
            out.append((note, mine))
            HELD.append(mine)
        except OSError:
            back(mine)
        except ValueError:
            os.replace(mine, mine.with_suffix(".invalid"))
    return out


def understood(notes, seconds=1.8, *, local=False):
    """Only after a note arrives, ask in a process we can stop even in the middle of a Python shot. `seconds` is how long
    whoever reads the notes can wait. A whole city takes more than an answer to something else should."""
    if not notes:
        return []
    import subprocess
    notes = [note for note, *_ in notes]
    code = f"import sys; sys.path[:] = {sys.path!r}; import ready; from studio.point import explain; explain(local={local!r})"
    try:
        with subprocess.Popen([sys.executable,"-I","-B","-X","thread_inherit_context=1","-c",code], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              stderr=subprocess.DEVNULL, start_new_session=True) as child:
            try:
                out, _ = child.communicate(json.dumps(notes).encode(), timeout=seconds)
            except subprocess.TimeoutExpired as exc:
                os.killpg(child.pid, signal.SIGKILL)
                out = exc.output or b""
        for line in out.splitlines():
            i, result = json.loads(line)
            notes[i].pop("why", None)
            notes[i].update(result)
    except (OSError, ValueError):
        pass
    for note in notes:
        if "spot" in note and "on" not in note:
            note.update(on=[], why="The scene did not answer in time for the note")
    return notes


def tidy(root=ROOT):
    """Clear away the pictures of notes that were read, once they are a week old. One that nobody wrote a note to goes too."""
    try:
        files = list((root/SAID).iterdir())
        waits = {f.name.partition(".")[0] for f in files if f.suffix not in (".jpg", ".new")}
        for file in files:
            if file.suffix == ".jpg" and re.match(r"\d*", file.name)[0] not in waits and time.time()-file.stat().st_mtime > WEEK: file.unlink(missing_ok=True)
    except OSError:
        pass


def heard(*, local=False):
    """What the person has said about pictures of this checkout since the last time. The app itself draws too, and leaves them."""
    return [] if os.environ.get("ASHEN_NOTES") == "leave" else understood(take(waiting()), local=local)


def given():
    """The answer with the notes is out."""
    for mine in HELD:
        mine.unlink(missing_ok=True)
    for root in {mine.parents[3] for mine in HELD}: tidy(root)
    HELD.clear()


def unsaid():
    """The answer went out without the notes, so they wait for the next."""
    for mine in HELD: back(mine)
    HELD.clear()


def near(path):
    while not path.is_dir():
        path = path.parent
    return path


class Watch:
    """Sleeps until something is put into one of these folders. One that is not there yet is awaited in the nearest that is."""
    def __init__(self, folders):
        self.queue, self.files = select.kqueue(), []
        there = {near(f) for f in folders}
        for folder in there:
            try:
                self.files.append(os.open(folder, os.O_EVTONLY))
            except OSError:
                continue
            self.queue.control([select.kevent(self.files[-1], select.KQ_FILTER_VNODE, select.KQ_EV_ADD | select.KQ_EV_CLEAR,
                                              select.KQ_NOTE_WRITE | select.KQ_NOTE_DELETE | select.KQ_NOTE_RENAME)], 0)
        self.moved = there != {near(f) for f in folders} or len(self.files) < len(there)

    def sleep(self, seconds):
        if not self.moved:
            self.queue.control([], 1, seconds)

    def close(self):
        self.queue.close()
        for file in self.files:
            os.close(file)


def wait(seconds=None):
    """The notes that are here or the first to come, or none when the time is over."""
    end = time.monotonic()+seconds if seconds is not None else None
    while True:
        all, books = checkouts()
        watch = Watch([r/SAID for r in all]+books)      # before the look, so that nothing slips through
        try:
            left = None if end is None else max(0, end-time.monotonic())
            now, soon, due = time.time(), None, []
            if any(file for root in all for file in (root/SAID).glob("*.[0-9]*")): soon = 2      # whoever has it can end without a word
            for root in all:
                for file in waiting(root):
                    try:
                        age = now-file.stat().st_mtime
                    except OSError:
                        continue
                    if root == ROOT or left == 0 or not 0 <= age < FIRST:
                        due.append(file)
                    else:
                        soon = min(FIRST-age, FIRST if soon is None else soon)
            signal.pthread_sigmask(signal.SIG_BLOCK, ENDS)    # whoever ends this now gets the notes or leaves them to others
            if (got := take(sorted(due, key=lambda f: f.name))) or left == 0:
                return got
            signal.pthread_sigmask(signal.SIG_UNBLOCK, ENDS)
            watch.sleep(min((s for s in (left, soon) if s is not None), default=None))
        finally:
            watch.close()


def send(text):
    """A note that could not be printed goes back for somebody else."""
    try:
        print(text, flush=True)
    except OSError:
        unsaid()
        with open(os.devnull, "w") as sink:
            os.dup2(sink.fileno(), 1)
        return 1
    given()
    return 0


def hand(notes, **more):
    return send(json.dumps({"person_watching": understood(notes, 60, local=True), **more}, separators=(",", ":")))


class Parser(argparse.ArgumentParser):
    def error(self, message):
        print(json.dumps({"error": "Problem", "path": "arguments", "message": message}))
        raise SystemExit(1)


def main(words):
    parser = Parser(prog="./run.sh agent listen", description=HOW)
    parser.add_argument("--wait", type=float, help="seconds after which it ends when nobody says anything. Without it, it waits as long as it takes")
    seconds = parser.parse_args(words).wait
    if seconds is not None and not 0 <= seconds <= 1e8:
        parser.error("Give wait in seconds, 0 or more")
    if sys.platform != "darwin":
        print(json.dumps({"error": "Problem", "path": "action", "message": "A person can point at a picture and say something only in the Ashen app on a Mac. There is nobody to listen to here."}))
        return 1
    signal.signal(signal.SIGINT, signal.SIG_DFL)
    notes = wait(seconds)
    if notes:
        return hand(notes, next="Do what they say first. Then run ./run.sh agent listen in the background again to hear what they say next.")
    return hand([], waited=seconds, next="Nobody said anything in this time. Run it again to go on listening.")
