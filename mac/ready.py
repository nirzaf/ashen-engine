"""Ashen's Python code, kept ready to run, so a command starts in a fraction of the time.

`import ready` before anything else of Ashen. Code is kept in the user's cache under the source it came from. New source
finds nothing there and is compiled, so an update or an edit never runs old code. Nothing is written beside the source."""
from contextlib import suppress
from hashlib import blake2b
from importlib.machinery import FileFinder, SourceFileLoader
import marshal
import os
import re
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
OURS = tuple(f"{ROOT/name}{os.sep}" for name in ("mac", "linux", "gpu"))   # Python and its packages lie in the same folder
KEPT = str(Path.home()/"Library/Caches/Ashen/bytecode" if sys.platform == "darwin"
           else Path(os.environ.get("XDG_CACHE_HOME") or Path.home()/".cache")/"ashen/bytecode")
DAYS = 30                                             # unused for this long, it goes


# Work is spread by crew.py and threads.py. A library that starts threads of its own takes cores nobody gave it, and the
# threads of OpenBLAS end whenever a program is started: what they were calculating is then waited for without end.
os.environ["OPENBLAS_NUM_THREADS"] = "1"

spent, since = 0., None                               # seconds that loading took, and when the present module began


def loading():
    """Seconds this process has spent on loading Python code. It happens once and says nothing about the work that asked for it."""
    return spent+(time.monotonic()-now if (now := since) else 0.)


def timed(self, module, load=SourceFileLoader.exec_module):
    global spent, since
    if since: return load(self, module)               # it is part of another
    since = time.monotonic()
    try: load(self, module)
    finally: spent, since = spent+time.monotonic()-since, None


SourceFileLoader.exec_module = timed


class Ready(SourceFileLoader):
    def get_code(self, name):
        path = self.get_filename(name)
        source = self.get_data(path)
        file = f"{KEPT}/{blake2b(source, digest_size=16, key=blake2b(f'{sys.version} {sys.flags.optimize} {path}'.encode()).digest()).hexdigest()}"
        with suppress(OSError, ValueError, EOFError, TypeError):
            with open(file, "rb") as f:
                code = marshal.loads(f.read())
            if time.time()-os.stat(file).st_mtime > 86400:
                os.utime(file)
            return code
        code = self.source_to_code(source, path)
        with suppress(OSError):
            os.makedirs(KEPT, exist_ok=True)
            part = f"{file}.{os.getpid()}"
            with open(part, "wb") as f:
                f.write(marshal.dumps(code))
            os.replace(part, file)                    # whole or not at all, whoever else writes it
            tidy()
        return code


def tidy(done=[]):
    if not done:
        done.append(True)
        for entry in os.scandir(KEPT):
            with suppress(OSError):                   # another process may tidy at the same time
                if not re.fullmatch(r"[0-9a-f]{32}(?:\.\d+)?", entry.name) or not entry.is_file(follow_symlinks=False):
                    continue
                if time.time()-entry.stat().st_mtime > 86400*DAYS:
                    os.unlink(entry.path)


def ours(folder):
    if not os.path.isdir(folder) or not (os.path.realpath(folder)+os.sep).startswith(OURS):
        raise ImportError
    return FileFinder(folder, (Ready, [".py"]))


sys.path_hooks.insert(0, ours)
sys.path_importer_cache.clear()

from studio.native import arrays
allocator, measure, inherit_arrays = arrays()
