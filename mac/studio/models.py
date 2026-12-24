"""Bring in a model made somewhere else, look at it, and keep it by name.

`./run.sh agent bring robot.glb` reads the file once, finds its pictures, stands it
on the floor and draws a sheet of it from four sides and in each of its clips.
What it made lives in takes/models/NAME and opens in a moment after that."""
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import tempfile

import numpy as np
from PIL import Image, ImageDraw

from . import model as model_, paint
from .cloth import LIBRARY
from .found import Broken, beside
from .render import TAKES
from .schema import Problem

HOME = TAKES/"models"
NAME = r"^[a-z0-9][a-z0-9_-]{0,39}$"
KINDS = tuple(model_.READERS)                       # how the files end that Ashen reads
FORMAT = 1                                          # goes up when what is kept changes
KNOBS = {"turn", "height", "materials", "pictures", "vertex_colors", "keep_origin", "without_pictures"}
LOOKS = {*paint.ROLES, "color", "roughness", "metallic", "see_through", "glows", "normals"}
_open = {}


def folder(name):
    if not isinstance(name, str) or not re.fullmatch(NAME, name):
        raise Problem("model", "Name models with small letters, numbers, - and _")
    if HOME.is_symlink() or (HOME/name).is_symlink():
        raise Problem("model", "Use a local, unlinked takes/models directory")
    if not (HOME/name/"model.json").is_file():
        raise Problem("model", f"No model called {name}. Bring one in with ./run.sh agent bring FILE.glb. Here now: "+(", ".join(names()) or "none"))
    return HOME/name


def names():
    return sorted(p.parent.name for p in HOME.glob("*/model.json"))


def load(name):
    """A model by its name, or by the path of its file."""
    if not LIBRARY.exists():
        raise RuntimeError("Models from other programs need the Mac renderer. Run ./run.sh setup on an Apple Silicon Mac")
    if str(name).lower().endswith(KINDS):
        name = take_in(Path(name).expanduser())[0]
    here = folder(name)
    stamp = (here/"model.json").stat().st_mtime_ns
    if name in _open and _open[name][0] == stamp:
        return _open[name][1]
    saved = json.loads((here/"model.json").read_text())
    if saved["format"] != FORMAT:
        source = Path(saved["source"]["path"])
        if not source.is_file():
            raise Problem("model", f"{name} was brought in by an earlier Ashen. Run ./run.sh agent bring on its file again")
        take_in(source, name=name)
        return load(name)
    with np.load(here/"arrays.npz", allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    made = model_.Model(saved["meta"], arrays, paint.restore(here, saved["paints"]), saved["place"])
    made.report = saved["report"]
    _open[name] = stamp, made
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
    p = made.points(0, "none")
    place = np.eye(4)
    place[:3, :3] = model_.turn(np.array([own.get("turn", [0, 0, 0])], float), "XYZ")[0]
    p = p @ place[:3, :3].T
    tall = float(np.ptp(p[:, 2]))
    if "height" in own and tall > 1e-9:
        place[:3] *= own["height"]/tall
        p = p*(own["height"]/tall)
    low, high = p.min(0), p.max(0)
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


def take_in(path, change=None, height=None, name=None):
    """Read a file, or read it again when it or its settings changed. Returns its name and what was kept."""
    path = Path(path)
    if not path.is_file():
        raise Problem("model", f"No file at {path}")
    path = path.resolve()
    def stamp(p):
        return [p.stat().st_size, p.stat().st_mtime_ns] if p.is_file() else None

    mark = stamp(path)
    if name is None:
        base = re.sub(r"[^a-z0-9_-]+", "-", path.stem.lower()).strip("-_")[:36] or "model"
        name, n = base, 1
        while (HOME/name).exists() and not ((old := HOME/name/"model.json").is_file() and json.loads(old.read_text())["source"]["path"] == str(path)):
            n += 1
            name = f"{base}-{n}"
    here = HOME/name
    if any(p.is_symlink() for p in (HOME.parent, HOME, here)):
        raise Problem("model", "Use a local, unlinked takes/models directory")
    saved = json.loads((here/"model.json").read_text()) if (here/"model.json").is_file() else None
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
    if saved and saved["format"] == FORMAT and saved["source"]["mark"] == mark and saved["own"] == own and not change \
            and all(stamp(Path(p)) == m for p, m in saved["source"].get("beside", {}).items()):
        return name, saved
    try:
        beside.asked.clear()
        data = path.read_bytes()
        meta, arrays, paints = model_.read(data, path, {**own, "pictures": Path(own["pictures"]).expanduser().resolve()} if "pictures" in own else own)
        plain = model_.Model(meta, {k: v.copy() for k, v in arrays.items()}, [None]*len(paints))
        place, size = stand(plain, own)
        if size.max() == 0:
            raise Broken("There is no surface to see in this file: it has no size")
        HOME.mkdir(parents=True, exist_ok=True)
        fresh = Path(tempfile.mkdtemp(prefix=".new-", dir=HOME))
        kept = [paint.store(fresh, k, *paint.pack(q, tile)) for k, (q, tile) in enumerate(paints)]
    except Broken as e:
        raise Problem("model", str(e)) from None
    except ValueError as e:
        raise Problem("set", str(e)) from None
    for q, _ in paints:                           # pictures that would not open
        meta["notes"] += [n for n in dict.fromkeys(f"{q['name']}: {n}" for n in q["notes"]) if n not in meta["notes"]]
    np.savez(fresh/"arrays.npz", **arrays)
    near = beside.asked | {source for q, _ in paints for source, _ in q["pictures"].values() if isinstance(source, Path)}
    pictures = {}
    for q, _ in paints:
        pictures[q["name"]] = {use: name_ if use != "packed" else f"{source.name if isinstance(source, Path) else name_}" for use, (source, name_) in q["pictures"].items()}
    report = dict(size_m=[round(float(v), 4) for v in size], polygons=meta["polygons"], triangles=plain.triangles, parts=len(plain.parts), pictures=pictures)
    saved = dict(format=FORMAT, source=dict(path=str(path), mark=mark, beside={str(p): stamp(p) for p in sorted(near)}, sha256=sha256(data).hexdigest()), own=own, meta=meta, paints=kept, place=place.tolist(), report=report)
    (fresh/"model.json").write_text(json.dumps(saved))
    if here.exists():
        shutil.rmtree(here)                       # only what this function made
    os.replace(fresh, here)
    return name, saved


def bounds(made, clip=None, times=(0,)):
    p = np.concatenate([made.points(t, clip, 20000) for t in times])
    return p.min(0), p.max(0)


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
    ground = min(500, max(.001, rnd(max(far, around)*6)))  # a box reaches this far to each side
    thick = max(.001, rnd(ground*.01))
    return {"version": "1", "duration": duration, "aspect": aspect,
            "camera": {"eye": [rnd(v) for v in eye], "target": [rnd(v) for v in centre], "fov": 24},
            "light": {"direction": [-.5, -.7, .8], "power": 1.7, "ambient": .5, "fog": 0},
            "materials": {"floor": {"color": "#8f9c98", "roughness": .9}},
            "objects": {"ground": {"shape": "box", "material": "floor", "casts_shadow": False, "position": [rnd(centre[0]), rnd(centre[1]), rnd(min(low[2], 0)-thick-.002*size.max())], "scale": [ground, ground, thick]},
                        "model": {"shape": "model", "model": name, "material": "floor", **looks}}}


def sheet(name, made, draw_fn=None):
    """Four sides and up to eight clips, drawn by the engine itself."""
    from .render import render
    from .scene import Shot
    from .figures import font
    draw = draw_fn or render
    low, high = bounds(made, "none")
    tiles = []
    for angle, word in ((0, "front"), (45, "turned"), (90, "side"), (180, "back")):
        a = np.radians(angle)
        q = made.points(0, "none", 20000) @ np.array([[np.cos(a), np.sin(a), 0], [-np.sin(a), np.cos(a), 0], [0, 0, 1]])
        tiles.append((word, (q.min(0), q.max(0)), {"rotation": [0, 0, angle], "clip": "none"}))
    for c in made.clips[:8]:
        at = round(.4*c.length, 4)
        tiles.append((f"{c.name}  {c.length:.1f} s", bounds(made, c.name, (at,)), {"clip": [{"clip": c.name, "start": at}]}))
    pictures = []
    for word, box, looks in tiles:
        take = draw(Shot(stage(name, box, looks, "square")), "preview", {"at": 0, "size": "hd"}, "0"*20)
        im = Image.open(take["file"]).convert("RGB").resize((640, 640), Image.LANCZOS)
        ImageDraw.Draw(im).text((320, 626), word if len(word) < 44 else word[:42]+"…", font=font(24), fill="white", stroke_width=3, stroke_fill="black", anchor="mb")
        pictures.append(im)
    page = Image.new("RGB", (2560, 640*((len(pictures)+3)//4)), "#8f9c98")
    for k, im in enumerate(pictures):
        page.paste(im, (k%4*640, k//4*640))
    page.save(HOME/name/"sheet.png")
    return str(HOME/name/"sheet.png")


def advance(source, change=None, height=None, way="cli", draw_fn=None):
    """Bring in a model file or change one that is here, and say what comes next. The same fields as for a picture."""
    fresh = str(source).lower().endswith(KINDS)
    if fresh:
        name, saved = take_in(Path(source).expanduser(), change, height)
    else:
        here = folder(source)
        name, saved = source, json.loads((here/"model.json").read_text())
        if change or height:
            if not Path(saved["source"]["path"]).is_file():
                raise Problem("model", "Its file is no longer where it was. Run bring with the path of the file")
            name, saved = take_in(saved["source"]["path"], change, height, name)

    def say(**q):
        if way == "mcp":
            return {"tool": "ashen_bring", "arguments": {"model": name, **q}}
        if way == "call":
            return {"action": "bring", "model": name, **q}
        return f"./run.sh agent bring {name}"+"".join(f" --{k} {shlex.quote(json.dumps(v))}" for k, v in q.items())


    made = load(name)
    meta, report = saved["meta"], saved["report"]
    size = report["size_m"]
    look = sheet(name, made, draw_fn=draw_fn)
    clips = [dict(clip=c.name, seconds=round(c.length, 3)) for c in made.clips]
    from .agent import save
    # A film to start from: it plays its first clip, or turns once so every side is seen.
    first = {"clip": made.clips[0].name} if made.clips else {}
    seconds = round(min(max(made.clips[0].length, 2), 10), 2) if made.clips else 6
    if made.clips:
        film = stage(name, bounds(made, made.clips[0].name, np.linspace(0, seconds, 9)), first, duration=seconds)
    else:                                              # turning, it sweeps a circle round its origin
        low, high = bounds(made)
        r = float(np.hypot(*np.maximum(abs(low), abs(high))[:2]))
        film = stage(name, ([-r, -r, low[2]], [r, r, high[2]]), first, duration=seconds)
        film["tracks"] = {"objects.model.rotation": [[0, [0, 0, 0]], [seconds, [0, 0, 360]]]}
    scene = save(film)
    follow = ({"tool": "ashen_render", "arguments": {"scene": scene}} if way == "mcp" else {"action": "render", "scene": scene} if way == "call" else f"./run.sh agent render {scene}")
    answer = dict(model=name, look=look, size_m=size, polygons=report["polygons"], clips=clips, materials=report["pictures"], bones=len(meta["bones"]))
    for k in ("shapes", "cameras", "lights"):
        if meta[k]:
            answer[k] = meta[k][:80]
    if meta["notes"]:
        answer["notes"] = meta["notes"][:12]
    lost = [] if saved["own"].get("without_pictures") else meta["lost"]
    use = {"json": {"shape": "model", "model": name, **first, "material": "floor"}, "python": f's.model("{name}"'+(f', clip={made.clips[0].name!r})' if made.clips else ")")}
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
