"""Plug Ashen into anything. Every way in and out goes through one open description of a world, a stage (glb.py): whatever can be
read into one can leave as any other. Kinds Ashen does not know are taught once (taught.py), a scene that comes back brings only
what changed (home.py), and link.py keeps two programs in the same world while both work."""
from hashlib import sha256
import json
import os
from pathlib import Path
import shlex

from . import blender, glb, home, into, taught
from .found import Broken
from .schema import Problem
from .shared import local, slug


def bring(what, kind=None, change=None, height=None, way="cli", backend=None):
    """A file of any program, as one model when it is one thing and as a scene when it is a world."""
    from . import models
    path = Path(what).expanduser(); end = path.suffix.lower(); own = end in models.KINDS

    def again(**q):
        if way == "mcp": return {"tool": "ashen_bring", "arguments": {"model": what, **q}}
        if way == "call": return {"action": "bring", "model": what, **q}
        return " ".join(["./run.sh agent bring", shlex.quote(str(path)), *(f"--{k} {shlex.quote(v if isinstance(v, str) else json.dumps(v))}" for k, v in q.items() if v is not None)])
    if kind not in (None, "model", "scene"): raise Problem("kind", "A file of another program is a model or a scene")
    if own and kind != "scene":
        marks, things = header(path) if end in (".glb", ".gltf") else (False, 0)
        if not marks or kind == "model":
            out = models.advance(what, change, height, way)
            return {**out, "world": again(kind="scene")} if out.get("lights") or out.get("cameras") or things > 1 else out
    with taught.asking(way == "cli"):
        if end in into.kinds() or end in blender.READS and blender.found(): stage = opened(path)
        elif not end: raise Problem("file", "This file has no ending that says what it is. Give it one, such as thing.xyz")
        elif way != "cli": raise Problem("file", f"Ashen does not know {end} yet. Teach it from the command line with ./run.sh agent bring FILE")
        else: return {**taught.lesson(end, "read", again(kind=kind, set=change, height=height), path), **({"or": f"Blender reads {end} files. When it is on this computer Ashen asks it by itself."} if end in blender.READS else {})}
    world = home.worlds(stage)
    if home.ours(stage) and kind != "model" or kind == "scene" or world and not stage.triangles: return home.advance(path, stage, way, backend)
    if not stage.triangles: raise Problem("file", "There is nothing to see in this file: it has no surfaces")
    new = home.CAME/f".{os.urandom(6).hex()}.new"; local(home.CAME).mkdir(parents=True, exist_ok=True)
    try: glb.write(stage, new); file = home.keep(home.CAME/sha256(str(path.resolve()).encode()).hexdigest()[:10], slug(path.stem, "model"), ".glb", new.read_bytes())
    finally: new.unlink(missing_ok=True)
    out = models.advance(str(file), change, height, way)
    if stage.notes: out["notes"] = [*out.get("notes", ()), *stage.notes][:12]
    return {**out, "world": again(kind="scene")} if world or sum(n.mesh is not None for n in stage.nodes) > 1 else out


def opened(what):
    """A file of any program as a stage."""
    path = Path(what).expanduser(); end = path.suffix.lower()
    if end not in into.kinds() and end in blender.READS and blender.found(): return through(path)
    if end not in into.kinds(): raise Problem("name", f"Ashen does not know {end} yet. Teach it first with ./run.sh agent bring {shlex.quote(str(path))}")
    try: return into.read(path)
    except Broken as exc: raise Problem("name", str(exc)) from None


def through(path):
    """A file that only another program on this computer opens, by way of it."""
    home.CAME.mkdir(parents=True, exist_ok=True); file = home.CAME/f".{os.urandom(6).hex()}.glb"; heard = file.with_suffix(".wav")
    try:
        blender.turn(path, file); stage = into.read(file)
        if heard.is_file(): stage.sounds.append(glb.Sound(path.stem, *into.heard_in(heard)))
        return stage
    finally: file.unlink(missing_ok=True); heard.unlink(missing_ok=True)


def header(path):
    """Whether a glTF file is a scene that left Ashen, and how many things are in it, without reading the rest."""
    try:
        with open(path, "rb") as f:
            head = f.read(20); inside = head[:4] == b"glTF"; f.seek(20 if inside else 0); text = f.read(min(int.from_bytes(head[12:16], "little"), 1 << 28) if inside else 1 << 28)
        nodes = json.loads(text).get("nodes", ()); return any(len(str((q.get("extras") or {}).get(home.WORD, ""))) > 200 for q in nodes if isinstance(q.get("extras"), dict)), sum("mesh" in q for q in nodes)
    except (OSError, ValueError, AttributeError, TypeError): return False, 0
