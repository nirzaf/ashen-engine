"""Bring in a model made somewhere else, look at it, and keep it by name.

`./run.sh agent bring robot.glb` reads the file once, finds its pictures, stands it
on the floor and draws a sheet of it from four sides and in each of its clips.
What it made lives in takes/models/NAME and opens in a moment after that."""
from contextlib import suppress
from functools import lru_cache
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import stat
import warnings

import numpy as np
from PIL import Image, ImageDraw
from ashen_core import Renderer

from . import model as model_, paint
from .cloth import LIBRARY
from .found import Broken, beside
from .once import bytes_of, limit, reads
from .render import ROOT, TAKES
from .schema import Problem
from .shared import NEW, alone, font, local, put, said, slug

LOCAL_IMPORT = getattr(Renderer, "supports_models", False)
HOME = TAKES/"models"
NAME = r"^[a-z0-9][a-z0-9_-]{0,39}$"
KINDS = tuple(model_.READERS)                       # how the files end that Ashen reads
FORMAT = 2                                          # goes up when what is kept changes
KNOBS = {"turn", "height", "materials", "pictures", "vertex_colors", "keep_origin", "without_pictures"}
LOOKS = {*paint.ROLES, "color", "roughness", "metallic", "see_through", "glows", "normals"}
HERE, INSIDE = f"{ROOT}{os.sep}", "ashen:/"            # how a path in this copy of Ashen begins, and how it is kept, so the copy can be moved
OURS = re.compile(r"(arrays|paint-\d+-(base|finish|normal|glow|ao))(-[0-9a-f]{12})?\.(npz|png)|sheet\.png")          # what Ashen keeps with a model, which is nothing it was made with
_open = {}


def folder(name):
    if not isinstance(name, str) or not re.fullmatch(NAME, name):
        raise Problem("model", "Name models with small letters, numbers, - and _")
    if not (local(HOME/name)/"model.json").is_file():
        raise Problem("model", f"No model called {name}. Bring one in with ./run.sh agent bring FILE.glb. Here now: "+(", ".join(names()) or "none"))
    return HOME/name


def moved(what, old, new):
    """The same data with every path that begins with `old` beginning with `new`."""
    if isinstance(what, str):
        return new+what[len(old):] if what.startswith(old) else what
    if isinstance(what, dict):
        return {moved(k, old, new): moved(v, old, new) for k, v in what.items()}
    return [moved(v, old, new) for v in what] if isinstance(what, list) else what


def kept(name):
    """What is kept of a model, with its paths as they are now."""
    saved = said(HOME/name/"model.json")
    return {**saved, **{k: moved(saved[k], INSIDE, HERE) for k in ("source", "own")}}


def names():
    return sorted(p.parent.name for p in HOME.glob("*/model.json") if p.parent.name[0] != ".")


def cleared():
    """Throw away what a run left that was ended while it took a model in. Only for who has HOME alone."""
    for left in HOME.glob(NEW+"[0-9a-f]"*12):
        shutil.rmtree(left, ignore_errors=True)


def placed(fresh, name):
    """Put a model that was just read where it is kept. Its files have names nobody had before, and model.json, which says
    them, changes in one go. So the model is there all the time, and what somebody else laid beside it stays."""
    here = local(HOME/name)
    if not here.exists():
        os.replace(fresh, here)
        return
    old, mark = kept(name), (here/"model.json").stat().st_mtime_ns
    for p in sorted(fresh.iterdir(), key=lambda p: p.name == "model.json"):
        os.replace(p, here/p.name)
    for p in {here/n for n in (old.get("arrays", "arrays.npz"), *(n for one in old["paints"] for n in one["pictures"])) if n and OURS.fullmatch(n)}:
        with suppress(FileNotFoundError):
            if p.lstat().st_mtime_ns <= mark:            # what is newer than its model.json was changed by somebody since
                p.unlink()


def stamp(p):
    """How a file is now, None when there is none. Opens it, as a film notes what Python opens,
    to draw a shot again when it changes. What is no file, such as a pipe, is not waited for."""
    try:
        with open(p, "rb", opener=lambda q, how: os.open(q, how | os.O_NONBLOCK)) as file:
            s = os.fstat(file.fileno())
    except (OSError, ValueError):
        return None
    return [s.st_size, s.st_mtime_ns] if stat.S_ISREG(s.st_mode) else None


def same(source, more=False):
    """Whether a file and all that lay beside it are as they were when it was read. There may be `more` beside it now."""
    return all([stamp(p) == m for p, m in {source["path"]: source["mark"], **source.get("beside", {})}.items() if m or not more])


@lru_cache(32)
def contents(path, changed):
    """A replacement can keep both size and modification time. Check once per change."""
    with path.open("rb") as file: return file_digest(file, "sha256").hexdigest()


def reader(path):
    """What reads a file. Goes up when it learns something, so the next use of a model reads its file again.
    The two renderers keep materials in their own ways, so each has its own number."""
    end = Path(path).suffix.lower()
    if end in (".gltf", ".glb"): return 17 if LOCAL_IMPORT else 18
    return 3 if end == ".fbx" else 2


def near(path, own):
    """The pictures that lie where those of a file are looked for."""
    folder = own.get("pictures")
    names = paint.Shelf(Path(path), folder and Path(folder).expanduser().resolve()).names.values()
    return sha256("\n".join(sorted(str(p) for p in names if not OURS.fullmatch(p.name))).encode()).hexdigest()


def turned_up(saved):
    """Whether pictures have come since a file was read that missed some."""
    source = saved["source"]
    return bool(saved["meta"]["lost"]) and Path(source["path"]).is_file() and (
        any([m is None and stamp(p) for p, m in source.get("beside", {}).items()]) or source.get("near") != near(source["path"], saved["own"]))


def current(saved):
    """Whether what is kept is what reading the file would give now."""
    source = saved["source"]
    return saved["format"] == FORMAT and source.get("reader", 1) == reader(source["path"]) and not turned_up(saved)


def stale(saved):
    """Whether to read a file again by itself: this Ashen would make more of it, and it is still the file that was brought in."""
    source = saved["source"]
    # Older OBJ saves cannot tell whether their material library is still there. Wait for an explicit import.
    if Path(source["path"]).suffix.lower() == ".obj" and source.get("reader", 1) < 2: return False
    return not current(saved) and same(source, more=True)


@reads
def load(name):
    """A model by its name, or by the path of its file."""
    if not LIBRARY.exists() and not LOCAL_IMPORT:
        raise RuntimeError("Models from other programs need the Mac renderer. Run ./run.sh setup on an Apple Silicon Mac")
    if str(name).lower().endswith(KINDS):
        name = take_in(Path(name).expanduser(), automatic=True)[0]
    with alone(HOME):                                    # the helpers of a film all come for a changed model at once
        here = folder(name)
        mark = (here/"model.json").stat().st_mtime_ns
        cached = _open.pop(name, None)
        if cached and cached[0] == mark and not (cached[2] and stale(cached[2])):
            _open[name] = cached
            return cached[1]
        saved = kept(name)
        again = stale(saved)
        if again:
            try:
                _, saved = take_in(saved["source"]["path"], name=name, automatic=True)
                again = not current(saved)
            except (Problem, OSError):                   # what is kept still plays, and is not tried again in this run
                pass
            mark = (here/"model.json").stat().st_mtime_ns
        with np.load(here/saved.get("arrays", "arrays.npz"), allow_pickle=False) as z:
            arrays = {k: z[k] for k in z.files}
        paints = paint.restore(here, saved["paints"], share=LOCAL_IMPORT)
        made = model_.Model(saved["meta"], arrays, paints, saved["place"])
        made.report = saved["report"]
        entry = mark, made, None if again else saved
        size, budget = bytes_of(entry), limit()//4
        if size <= budget:
            room = budget-size-sum(q[3] for q in _open.values())
            while room < 0: room += _open.pop(next(iter(_open)))[3]
            _open[name] = *entry, size
        return made


def checked(own):
    """What the user may set, looked over before any work is done."""
    if extra := set(own)-KNOBS:
        raise Problem("set."+sorted(extra)[0], "Unknown setting. Use "+", ".join(sorted(KNOBS)))
    angles = own.get("turn", [0, 0, 0])
    if not isinstance(angles, list) or len(angles) != 3 or not all(isinstance(v, (int, float)) and abs(v) <= 360 for v in angles):
        raise Problem("set.turn", "Give three angles in degrees, such as [90, 0, 0]")
    if not isinstance(own.get("height", 1), (int, float)) or not .001 <= own.get("height", 1) <= 10000:
        raise Problem("set.height", "Give a height in metres from 0.001 to 10000")
    if "pictures" in own and not (isinstance(own["pictures"], str) and Path(own["pictures"]).expanduser().is_dir()):
        raise Problem("set.pictures", "Give the path of the folder the pictures are in")
    for name, looks in own.get("materials", {}).items():
        if not isinstance(looks, dict) or (extra := set(looks)-LOOKS):
            raise Problem(f"set.materials.{name}", "Use "+", ".join(sorted(LOOKS)))
        for k in ("roughness", "metallic", "see_through"):
            if k in looks and not (isinstance(looks[k], (int, float)) and 0 <= looks[k] <= 1):
                raise Problem(f"set.materials.{name}.{k}", "Give a number from 0 to 1")
        if "glows" in looks and not (isinstance(looks["glows"], (int, float)) and 0 <= looks["glows"] <= 100):
            raise Problem(f"set.materials.{name}.glows", "Give a number from 0 to 100")
        if "color" in looks and not re.fullmatch("#[0-9a-fA-F]{6}", str(looks["color"])):
            raise Problem(f"set.materials.{name}.color", "Give a colour such as #7a8f5a")
        if looks.get("normals", "opengl") not in ("opengl", "directx"):
            raise Problem(f"set.materials.{name}.normals", "Choose opengl or directx")
    return own


def stand(made, own):
    """Turn, size and place a model so it stands on the floor over the origin."""
    place = np.eye(4)
    place[:3, :3] = model_.turn(np.array([own.get("turn", [0, 0, 0])], float), "XYZ")[0]
    low, high = made.extremes(place[:3, :3])
    tall = high[2]-low[2]
    if "height" in own and tall > 1e-9:
        scale = own["height"]/tall
        place[:3] *= scale
        low *= scale
        high *= scale
    size = high-low
    moved = np.zeros(3)
    if not own.get("keep_origin"):
        # A model far from its own origin would swing round nothing. One close to it keeps it.
        for k in (0, 1):
            if low[k] > 0 or high[k] < 0:
                moved[k] = -(low[k]+high[k])/2
        if abs(low[2]) > .03*max(size[2], .2*size.max()):
            moved[2] = -low[2]
    place[:3, 3] = moved
    return place, size


def take_in(path, change=None, height=None, name=None, patience=600, *, automatic=False):
    """Read a file, or read it again when it or its settings changed. Returns its name and what was kept."""
    with alone(HOME, patience):
        local(HOME/"any")
        cleared()
        try:
            return taken_in(path, change, height, name, automatic)
        finally:
            cleared()


def taken_in(path, change, height, name, automatic):
    path = Path(path)
    if not path.is_file():
        raise Problem("model", f"No file at {path}")
    path = path.resolve()
    mark, named = stamp(path), name is not None
    if name is None:
        base = slug(path.stem, "model", 36)
        name, n = base, 1
        while (HOME/name).exists() and not ((HOME/name/"model.json").is_file() and kept(name)["source"]["path"] == str(path)):
            n += 1
            name = f"{base}-{n}"
    here = local(HOME/name)
    saved = kept(name) if (here/"model.json").is_file() else None
    own = dict(saved["own"]) if saved else {}
    for k, v in (change or {}).items():
        if k == "materials" and isinstance(v, dict):
            looks = {n: dict(q) for n, q in own.get("materials", {}).items()}
            for n, q in v.items():
                if q is None:
                    looks.pop(n, None)
                elif isinstance(q, dict):
                    looks[n] = {**looks.get(n, {}), **q}
                else:
                    raise Problem(f"set.materials.{n}", "Give an object, such as {\"base\": \"skin.png\"}")
            own["materials"] = looks
        elif v is None:
            own.pop(k, None)
        else:
            own[k] = v
    if height:
        own["height"] = height
    checked(own)
    changed = path.stat().st_ctime_ns
    source = saved and saved["source"]
    unchanged = saved and source["path"] == str(path) and saved["own"] == own and same(source)
    if unchanged and (automatic or saved.get("measured")) and current(saved) and not change:
        if source.get("changed") == changed or contents(path, changed) == source.get("sha256"): return name, saved
    data = path.read_bytes()
    digest = sha256(data).hexdigest()
    if automatic and saved and digest != source.get("sha256") and (named or not current(saved)):
        note = f"The source of {name} no longer matches its saved hash. Keeping the saved model. Bring the file again to replace it."
        if change or height: raise Problem("model", note)
        warnings.warn(note)
        saved["meta"]["notes"].insert(0, note)
        return name, saved
    try:
        beside.asked.clear()
        # Only a change of reader may leave the old measure in place.
        keep = automatic and unchanged and source.get("reader", 1) != reader(path) and source.get("sha256") == digest
        options = {**own, "pictures": Path(own["pictures"]).expanduser().resolve()} if "pictures" in own else own
        meta, arrays, paints = model_.read(data, path, options, map_transforms=LOCAL_IMPORT)
        plain = model_.Model(meta, {k: v.copy() for k, v in arrays.items()}, [None]*len(paints))
        if keep:
            place, size = saved["place"], saved["report"]["size_m"]
        else:
            place, size = stand(plain, own)
            if size.max() == 0:
                raise Broken("There is no surface to see in this file: it has no size")
            place, size = place.tolist(), [round(float(v), 4) for v in size]
        token = os.urandom(6).hex()
        fresh = HOME/f"{NEW}{token}"
        fresh.mkdir(parents=True)
        shared = {} if LOCAL_IMPORT and len(paints) > 1 else None
        packed = []
        for k, (q, tile) in enumerate(paints):
            mask = q["clear"] == "holes"
            maps, numbers = paint.pack(q, tile, raw_mask=mask, raw_blend=q["clear"] == "blend", independent_ao=LOCAL_IMPORT)
            if mask and not LOCAL_IMPORT and maps[0] is not None and maps[0].shape[2] == 4:
                maps[0] = paint.bleed(maps[0])                   # the Mac mixes colors across the edge of a hole
            saved_paint = paint.store(fresh, k, maps, numbers, shared=shared, samplers=q.get("samplers"))
            if q.get("transforms"):
                uses = ("base", "packed" if "packed" in q["pictures"] else "ao", "normal", "glow")
                # One texture can still need two lookups for its finish and occlusion.
                if "packed" in q["pictures"] and "ao" in q["pictures"] and (
                        q["sheets"].get("packed") != q["sheets"].get("ao") or
                        q["transforms"].get("packed") != q["transforms"].get("ao")):
                    uses += ("ao",)
                saved_paint["uv_rows"] = [row for use in uses for row in q["transforms"].get(use, paint.IDENTITY_UV)]
            if mask:
                # Test after texture filtering and vertex alpha interpolation.
                saved_paint["cutoff"] = max(0., q["cutoff"])
                saved_paint["numbers"][3] = numbers[3]
            packed.append(saved_paint)
    except Broken as e:
        raise Problem("model", str(e)) from None
    except ValueError as e:
        raise Problem("set", str(e)) from None
    for (q, _), one in zip(paints, packed):
        if q.get("unlit"):
            one["unlit"] = True
        meta["notes"] += [n for n in dict.fromkeys(f"{q['name']}: {n}" for n in q["notes"]) if n not in meta["notes"]]
    np.savez(fresh/"arrays.npz", **arrays)
    new = {p.name: f"{p.stem}-{token}{p.suffix}" for p in fresh.iterdir()}
    for was, now in new.items():
        os.replace(fresh/was, fresh/now)
    for one in packed:
        one["pictures"] = [n and new[n] for n in one["pictures"]]
    asked = beside.asked | {source for q, _ in paints for source, _ in q["pictures"].values() if isinstance(source, Path)}
    pictures = {}
    for q, _ in paints:
        pictures[q["name"]] = {use: name_ if use != "packed" else f"{source.name if isinstance(source, Path) else name_}" for use, (source, name_) in q["pictures"].items()}
    report = dict(size_m=size, polygons=meta["polygons"], triangles=plain.triangles, parts=len(plain.parts), pictures=pictures)
    saved = dict(format=FORMAT, source=dict(path=str(path), reader=reader(path), mark=mark, changed=changed, beside={str(p): stamp(p) for p in sorted(asked)}, near=near(path, own), sha256=digest), own=own, meta=meta, arrays=new["arrays.npz"], paints=packed, place=place, measured=not keep, report=report)
    (fresh/"model.json").write_text(json.dumps({**saved, **{k: moved(saved[k], HERE, INSIDE) for k in ("source", "own")}}))
    placed(fresh, name)
    return name, saved


def bounds(made, clip=None, times=(0,)):
    p = np.concatenate([made.points(t, clip, 20000) for t in times])
    return p.min(0), p.max(0)


def rests(clip):
    """Seconds a clip stands still before the first of its numbers changes. A jump is seen from half a second before."""
    i = np.setdiff1d(np.arange(len(clip.t)-1), clip.start[1:]-1)
    a, b, t, then, how = clip.v[i], clip.v[i+1], clip.t[i], clip.t[i+1], clip.mode[i]
    swing = (how == 2)*np.abs(clip.slopes[i]).max(1, initial=0)*(then-t)               # a curve can leave and come back between two equal keys
    first = np.where(how == 0, np.maximum(t, then-.5), t-.5*(how == 3))[np.maximum(np.abs(b-a), swing) > 1e-5*np.maximum(1, np.abs(a))]
    return max(0., float(first.min())-clip.begin) if len(first) else 0.


def stage(name, box, looks, aspect="wide", duration=4.):
    """A plain set as an ordinary scene, with the camera where everything in `box` fits."""
    low, high = (np.asarray(v, float) for v in box)
    centre, size = (low+high)/2, np.maximum(high-low, 1e-4)
    around, tall = np.hypot(size[0], size[1]), size[2]
    # Something flat is seen from higher up, someone standing from the height of the waist.
    lift = np.radians(9+24*max(0, 1-1.6*tall/around))
    ratio = {"wide": 16/9, "square": 1, "portrait": 9/16}[aspect]
    need = max(tall*np.cos(lift)+around*np.sin(lift), around*.94/ratio)*1.08
    far = float(need/2/np.tan(np.radians(12))+around/2)
    eye = centre+[0, -far*np.cos(lift), far*np.sin(lift)]
    if not np.abs(eye).max() < 10000:
        raise Problem("height", f"{name} needs {size.max():,.0f} m of room, more than a scene has. Give its height in metres, such as 1.8")
    rnd = lambda v: round(float(v), 5)
    reach = max(far, around)*6
    ground = min(500, max(.001, rnd(reach)))               # a box reaches this far to each side, and a group of one further
    thick = min(500, max(.001, rnd(reach*.01)))
    floor = {"shape": "box", "material": "floor", "casts_shadow": False, "scale": [ground, ground, thick]}
    if reach > 500:
        floor = {"objects": {"floor": floor}, "scale": [rnd(reach/500), rnd(reach/500), 1]}
    return {"version": "1", "duration": duration, "aspect": aspect,
            "camera": {"eye": [rnd(v) for v in eye], "target": [rnd(v) for v in centre], "fov": 24},
            "light": {"direction": [-.5, -.7, .8], "power": 1.7, "ambient": .5, "fog": 0},
            "materials": {"floor": {"color": "#8f9c98", "roughness": .9}},
            "objects": {"ground": {**floor, "position": [rnd(centre[0]), rnd(centre[1]), rnd(min(low[2], 0)-thick-.002*size.max())]},
                        "model": {"shape": "model", "model": name, "material": "floor", **looks}}}


def drawn(name, made):
    """Four sides and up to eight clips, drawn by the engine itself."""
    from .render import glimpses
    from .scene import Shot
    low, high = bounds(made, "none")
    tiles = []
    for angle, word in ((0, "front"), (45, "turned"), (90, "side"), (180, "back")):
        a = np.radians(angle)
        q = made.points(0, "none", 20000) @ np.array([[np.cos(a), np.sin(a), 0], [-np.sin(a), np.cos(a), 0], [0, 0, 1]])
        tiles.append((word, (q.min(0), q.max(0)), {"rotation": [0, 0, angle], "clip": "none"}))
    for c in made.clips[:8]:
        at = round(.6*rests(c)+.4*c.length, 4)
        tiles.append((f"{c.name}  {c.length:.1f} s", bounds(made, c.name, (at,)), {"clip": [{"clip": c.name, "start": at}]}))
    pictures = []
    for (word, _, _), im in zip(tiles, glimpses((Shot(stage(name, box, looks, "square")), dict(size="hd")) for _, box, looks in tiles)):
        im = im.resize((640, 640), Image.LANCZOS)
        ImageDraw.Draw(im).text((320, 626), word if len(word) < 44 else word[:42]+"…", font=font(24, word), fill="white", stroke_width=3, stroke_fill="black", anchor="mb")
        pictures.append(im)
    page = Image.new("RGB", (2560, 640*((len(pictures)+3)//4)), "#8f9c98")
    page.info["cells"] = [(k%4*640,k//4*640,640,640,word) for k,(word,_,_) in enumerate(tiles)]
    for k, im in enumerate(pictures):
        page.paste(im, (k%4*640, k//4*640))
    return page


def sheet(name):
    """A model, what is kept of it and the sheet of the two. Another run may change it meanwhile. Then all three are of the new one."""
    while True:
        with alone(HOME):
            made, saved = load(name), kept(name)
            mark = (HOME/name/"model.json").stat().st_mtime_ns
        still = lambda: (folder(name)/"model.json").stat().st_mtime_ns == mark
        try:
            page = drawn(name, made)
        except Problem:
            if still():
                raise
            continue
        with alone(HOME):
            if still():
                put(HOME/name/"sheet.png", page)
                return made, saved, str(HOME/name/"sheet.png")


def advance(source, change=None, height=None, way="cli"):
    """Bring in a model file or change one that is here, and say what comes next. The same fields as for a picture."""
    fresh, patience = str(source).lower().endswith(KINDS), 30 if way == "mcp" else 600
    if fresh:
        name, saved = take_in(Path(source).expanduser(), change, height, patience=patience)
    else:
        folder(source)
        name, saved = source, kept(source)
        if change or height:
            if not Path(saved["source"]["path"]).is_file():
                raise Problem("model", "Its file is no longer where it was. Run bring with the path of the file")
            name, saved = take_in(saved["source"]["path"], change, height, name, patience, automatic=True)

    def say(**q):
        if way == "mcp" and not LOCAL_IMPORT:
            return {"tool": "ashen_bring", "arguments": {"model": name, **q}}
        if way == "call" and not LOCAL_IMPORT:
            return {"action": "bring", "model": name, **q}
        return f"./run.sh agent bring {shlex.quote(str(name))}"+"".join(f" --{k} {shlex.quote(json.dumps(v))}" for k, v in q.items())


    made, saved, look = sheet(name)
    meta, report = saved["meta"], saved["report"]
    size = report["size_m"]
    clips = [dict(clip=c.name, seconds=round(c.length, 3), **({"start": round(q, 3)} if (q := rests(c)) > .05 else {})) for c in made.clips]
    from .agent import save
    # A film to start from: it plays its first clip, or turns once so every side is seen.
    clip = made.clips[0].name if made.clips else None
    begins = clips[0].get("start", 0) if clips else 0
    first = {"clip": [{"clip": clip, "start": begins}] if begins else clip} if clips else {}
    seconds = round(min(max(made.clips[0].length-begins, 2), 10), 2) if clips else 6
    if clips:
        film = stage(name, bounds(made, clip, begins+np.linspace(0, seconds, 9)), first, duration=seconds)
    else:                                              # turning, it sweeps a circle round its origin
        low, high = bounds(made)
        r = float(np.hypot(*np.maximum(abs(low), abs(high))[:2]))
        film = stage(name, ([-r, -r, low[2]], [r, r, high[2]]), first, duration=seconds)
        film["tracks"] = {"objects.model.rotation": [[0, [0, 0, 0]], [seconds, [0, 0, 360]]]}
    scene = save(film)
    follow = ({"tool": "ashen_render", "arguments": {"scene": scene}} if way == "mcp" else {"action": "render", "scene": scene} if way == "call" else f"./run.sh agent render {shlex.quote(str(scene))}")
    answer = dict(model=name, look=look, size_m=size, polygons=report["polygons"], clips=clips, materials=report["pictures"], bones=len(meta["bones"]))
    for k in ("shapes", "cameras", "lights"):
        if meta[k]:
            answer[k] = meta[k][:80]
    if made.meta["notes"]:
        answer["notes"] = made.meta["notes"][:12]
    lost = [] if saved["own"].get("without_pictures") else meta["lost"]
    use = {"json": {"shape": "model", "model": name, **first, "material": "floor"}, "python": f's.model("{name}"'+(f', clip={first["clip"]!r})' if clips else ")")}
    if lost:
        many = len(lost) > 1
        missing = [dict(material=m, use=use, picture=p) for m, use, p in lost]
        return dict(step="1 of 2: find its pictures", do=f"The file names {len(lost)} picture{'s' if many else ''} that {'are' if many else 'is'} not beside it: {', '.join(dict.fromkeys(p for _, _, p in lost[:8]))}. Say which folder {'they are' if many else 'it is'} in with `change`. To go on without, run `next`.",
                    change=say(set={"pictures": "FOLDER"}), next=say(set={"without_pictures": True}), ready=False, **answer, missing=missing)
    tall = size[2]
    odd = f" It is {tall:.3g} m tall. If that is wrong, send its height in metres with `size`." if not .02 < tall < 60 else ""
    if meta.get("unit") and "height" not in saved["own"]:
        odd = f" This kind of file does not say its unit. Taken as {meta['unit']} it is {round(tall, 4):,g} m tall. If that is wrong, send its height in metres with `size`."
    return dict(step="2 of 2: ready", do="Look at the sheet: the model from four sides"+(" and in its clips" if clips else "")+". If it lies down or faces away, send `change` with other angles. Otherwise it is done, and `next` films it."+odd,
                change=say(set={"turn": [0, 0, 180]}), size=say(height=1.8), next=follow, ready=True, **answer, scene=scene, use=use)
