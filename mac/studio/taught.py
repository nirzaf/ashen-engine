"""Kinds of files somebody taught Ashen. Each is a small Python file in takes/ways that says how its files end and fills a stage
from one, or writes one from a stage. Whoever needs a kind nobody thought of writes it once, and from then on it is one of
Ashen's own. It is a program, so it runs only from the command line."""
import ast
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
import re
import traceback
import types
import zipfile

from .render import TAKES
from .schema import Problem
from .shared import NEW, alone, local, put

WAYS = TAKES/"ways"
_asked = ContextVar("asked", default=False)
START = '''"""How Ashen {does} {end} files. Fill in, then run the same command again."""
import numpy as np                    # PIL, scipy and all of Python are here too
from studio.glb import Clip, Piece, Sound

ends = ("{end}",)

# A stage is a whole world: metres, seconds, Y up, front +Z, right-handed. Turns are quaternions x y z w. Colors are linear, 0 to 1.
#   i = stage.add(name, up=-1, move=(x,y,z), turn=(x,y,z,w), size=(1,1,1))   a thing. `up` is the thing it hangs on
#   look = stage.look(name, (r,g,b,a), rough, metal, glow=(r,g,b), base=picture)   a material. Pictures are uint8 arrays, rows from the top
#   stage.nodes[i].mesh = stage.put(name, [Piece(p, n, f, look, uv)])        points, normals, triangles as rows of 3 numbers, uv from the top left
#   stage.nodes[i].lamp = dict(kind="point", color=(r,g,b), power=3.14)      also "sun", or "spot" with spread in degrees. Shines along -Z
#   stage.nodes[i].eye = dict(fov=radians, aspect=16/9)                      a camera. Looks along -Z. fov is from bottom to top
#   stage.clips.append(Clip(name, seconds, [(i, "move", times, values)]))    also "turn", "size", "fov", "power"
#   stage.sounds.append(Sound(name, samples, rate))                          what one hears
#   stage.seen(i, times, stage.clips)                                        where a thing is at some times, as 4x4 matrices
'''
READS = '''

def read(path, stage):
    data = open(path, "rb").read()
    raise NotImplementedError("fill the stage from data")
'''
WRITES = '''

def write(stage, path):
    for i, node in enumerate(stage.nodes):
        if node.mesh is None: continue
        place = stage.seen(i, 0)[0]
        for piece in stage.meshes[node.mesh][1]: points = piece.p @ place[:3, :3].T+place[:3, 3]
    raise NotImplementedError("write the stage to path")
'''


@contextmanager
def asking(yes):
    """Whether somebody at a shell asked for this."""
    token = _asked.set(yes)
    try: yield
    finally: _asked.reset(token)


def rows():
    """Every kind that was taught: how its files end, where that lies and whether it reads and writes. Nothing runs for this."""
    out = {}
    for file in sorted(WAYS.glob("*.py")) if WAYS.is_dir() and not WAYS.is_symlink() else ():
        if file.name.startswith(NEW): continue
        try: tree = ast.parse(file.read_bytes()).body
        except (OSError, SyntaxError, ValueError): tree = []
        can = {n.name for n in tree if isinstance(n, ast.FunctionDef)} & {"read", "write"}; ends = ()
        for n in tree:
            if isinstance(n, ast.Assign) and any(getattr(t, "id", None) == "ends" for t in n.targets):
                try: ends = ast.literal_eval(n.value)
                except ValueError: pass
        for end in (ends if isinstance(ends, (tuple, list)) else (ends,)) or ("."+file.stem,):
            if isinstance(end, str): old = out.setdefault("."+end.lower().lstrip("."), {}); old.update({k: file for k in can or ("read", "write") if k not in old})
    return out


def reads(): return tuple(k for k, v in rows().items() if "read" in v)
def writes(): return tuple(k for k, v in rows().items() if "write" in v)


def works(file):
    """A way, ready to use."""
    if not _asked.get(): raise Problem("file", "Python file adapters run only on the command line with ./run.sh agent")
    text = file.read_bytes()
    made = types.ModuleType("way_"+file.stem); made.__file__ = str(file); exec(compile(text, str(file), "exec"), made.__dict__); return made


def wrong(exc, file):
    """What went wrong in a way, at its own line."""
    at = next((q for q in reversed(traceback.extract_tb(exc.__traceback__)) if Path(q.filename).name == file.name), None); line = f" at line {at.lineno}, {at.line}" if at else f" at line {exc.lineno}" if isinstance(exc, SyntaxError) and exc.lineno else ""
    return Problem("way", f"{file}{line}: {type(exc).__name__}: {exc}")


def read(path):
    from .glb import Stage
    file = rows()[path.suffix.lower()]["read"]; stage = Stage(); stage.notes = []
    try: made = works(file).read(path, stage)
    except (Problem, MemoryError): raise
    except Exception as exc: raise wrong(exc, file) from exc
    return sound(made if isinstance(made, Stage) else stage, file)


def sound(stage, file):
    """A stage that was filled by hand, with its numbers in the form the rest of Ashen counts on."""
    import numpy as np
    from .lighter import unit
    for name, pieces, *_ in stage.meshes:
        for q in pieces:
            try: q.p, q.f = np.asarray(q.p, "f4").reshape(-1, 3), np.asarray(q.f, "u4").reshape(-1, 3)
            except (TypeError, ValueError): raise Problem("way", f"{file}: the points and triangles of {name} need three numbers each") from None
            if len(q.f) and int(q.f.max()) >= len(q.p): raise Problem("way", f"{file}: a triangle of {name} asks for point {int(q.f.max())}, and there are {len(q.p)}")
            if not np.isfinite(q.p).all(): raise Problem("way", f"{file}: {name} has points that are no numbers")
            if q.n is None:
                n = np.zeros((len(q.p), 3)); face = np.cross(q.p[q.f[:, 1]]-q.p[q.f[:, 0]], q.p[q.f[:, 2]]-q.p[q.f[:, 0]]); [np.add.at(n, q.f[:, k], face) for k in range(3)]; q.n = unit(n)
            q.n = np.asarray(q.n, "f4").reshape(-1, 3)
            if len(q.n) != len(q.p): raise Problem("way", f"{file}: {name} has {len(q.p)} points and {len(q.n)} normals")
    return stage


def write(stage, path, end):
    file = rows()[end]["write"]
    try: works(file).write(stage, Path(path))
    except (Problem, MemoryError): raise
    except Exception as exc: raise wrong(exc, file) from exc
    if not Path(path).is_file(): raise Problem("way", f"{file}: write left no file at the path it was given")


def begins(path):
    """What a file nobody knows looks like at its start."""
    data = path.open("rb").read(4096)
    if zipfile.is_zipfile(path): return {"is": "a zip", "holds": zipfile.ZipFile(path).namelist()[:40]}
    if data[:2] == b"\x1f\x8b": return {"is": "squeezed with gzip"}
    if data[:15] == b"SQLite format 3": return {"is": "an SQLite database"}
    try: return {"is": "text", "begins": data[:3000].decode()[:1200]}
    except UnicodeDecodeError:
        if sum(b in b"\t\n\r" or 32 <= b < 127 for b in data) > .95*len(data): return {"is": "text", "begins": data[:1200].decode("latin1")}
    return {"is": "binary", "begins": " ".join(f"{b:02x}" for b in data[:64]), "words": [w.decode() for w in re.findall(rb"[ -~]{5,}", data)[:24]]}


def lesson(end, how, again, path=None):
    """The first step for a kind nobody taught yet: a file to fill in, and what is known."""
    if not re.fullmatch(r"\.[a-z0-9_]{1,12}", end): raise Problem("format", "Give the ending of the file, such as glb")
    file = local(WAYS/f"{end[1:]}.py")
    with alone(WAYS):
        WAYS.mkdir(exist_ok=True)
        if how not in rows().get(end, {}):
            start = file.read_text().rstrip()+"\n" if file.exists() else START.format(does=how+"s", end=end)
            put(file, start+(READS if how == "read" else WRITES))
    return {"step": "1 of 2: teach Ashen this kind", "do": f"Ashen does not know {end} yet, and you can teach it. {file} is begun and says what a stage takes. Write `{how}` in it{', from what `looks` shows of the file and what you know of the kind' if path else ''}, then run `next`. It is kept, and from then on Ashen {how}s {end} by itself.", "way": str(file), "next": again, "ready": False, **({"looks": {"bytes": path.stat().st_size, **begins(path)}} if path else {})}
