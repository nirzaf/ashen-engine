"""What a person can click and change in a take: the things in its scene, the one under a spot, the fields of one, and a new
take with the changes in it. The Mac app asks for these through closer.py. What can be changed comes from the calls, schemas
and filled rows of Ashen itself."""
from contextlib import suppress
from copy import deepcopy
import fcntl
from hashlib import sha256
import inspect
from itertools import count, product
import json
import math
import os
from pathlib import Path
import re
import shutil
import time
from types import SimpleNamespace
from uuid import uuid4

import numpy as np

from . import hand as hands, live, point
from .direct import Script, Stage
from .schema import BARE, LIFE, MATERIAL, OBJECT, PERSON, TOLD, TRANSFORM

# Where the word in a shot is not the one a person uses.
WORDS = {"fov": "Lens", "pos": "Place", "position": "Place", "rot": "Turn", "rotation": "Turn", "heading": "Turn", "eye": "Where it stands",
         "target": "What it looks at", "roll": "Lean", "emission": "Glow", "metallic": "Metal", "transmission": "Clearness", "scale": "Size",
         "like": "Kind", "kind": "Kind", "made": "Made of", "top": "On top", "bustle": "Life in the streets", "add": "Shape", "swarm": "Many",
         "color": "Color", "azimuth": "Way round", "elevation": "Height", "radius": "Radius", "shadow": "Casts a shadow", "casts_shadow": "Casts a shadow"}
PAIRS = {"sun": ("way round", "height")}
BOOKS = {"style": "building", "town": "town", "parts": "part", "rooms": "room", "blocks": "block", "top": "made"}
UNITS = (("metres per second", "m/s"), ("m/s", "m/s"), ("degrees", "°"), ("metres", "m"), ("seconds", "s"), ("kg", "kg"), (" cm", "cm"))
MOST, FEW = 200, 40                          # things inside one that an answer about it holds, and an answer about all of them
KEPT = live.FOLDER/"kept"                    # where a new take is made before it goes to the others, and what became of each
WEEK = 7*86400


def title(word):
    if word in WORDS: return WORDS[word]
    word = re.sub(r"[_\-. ]+", " ", str(word)).strip()
    return word[:1].upper()+word[1:]


def answer(ready, do, ask):
    told = {"things": things, "pick": pick, "fields": fields, "keep": keep}.get(do)
    if not told: raise ValueError(f"The bench knows things, pick, fields and keep, not {do}")
    if told is keep: return keep(ready, ask)
    with ready.home: return told(ready, ask)


def sheet(ready, ask):
    """The scene at this second with what each thing was called with. It stays until something changes."""
    shot, at, size = ready.open(ask)
    if ready.sheet and ready.sheet.at == at: return ready.sheet
    draw = ready.drawing(next((k[:2] for k in ready.draws), size), quick=next((k[2] for k in ready.draws), True))
    lo, hi = draw.within(at)
    draw.cut, draw.quick = lo, True
    draw.survey(at, lo, hi)                                # the same town as in the picture
    if not shot.data.get("look") and (views := draw.lenses.get(lo)):
        shot.sites["lenses"] = {**views[min(views, key=lambda t: abs(at-t))][0], "still": True}
    if isinstance(shot, Script):
        calls = point.Calls()
        scene, camera = shot.frame(at, calls=calls)
        told, order = calls.told, dict(zip(shot.meshes, scene.objects))
        owner = {key: name for name, one in told.items() for key in one["keys"]}
    else:
        scene, camera = shot.frame(at)
        order = dict(zip(shot.meshes, scene.objects))
        calls, told, owner = None, {}, {}
    ready.sheet = SimpleNamespace(at=at, scene=scene, camera=camera, meshes=shot.meshes, told=told, objects=order, owner=owner, calls=calls,
                                  matrix=camera.matrix(ready.shape))
    return ready.sheet


def boxed(points, seen):
    """Where these points lie in the picture, or None when none of it does."""
    p = np.asarray(points, float).reshape(-1, 3) @ seen.matrix[:, :3].T+seen.matrix[:, 3]
    ahead = p[p[:, 3] > max(1e-4, seen.camera.near)]
    if not len(ahead): return None
    x, y = (ahead[:, :2]/ahead[:, 3:]*[.5, -.5]+.5).T
    box = [0., 0., 1., 1.] if len(ahead) < len(p) and x.min() < 1 and x.max() > 0 and y.min() < 1 and y.max() > 0 else [x.min(), y.min(), x.max(), y.max()]
    return np.clip(box, 0, 1).round(4).tolist() if box[2] > 0 and box[3] > 0 and box[0] < 1 and box[1] < 1 else None


def spread(one):
    """A few points that show how far an object reaches."""
    from .scene import corners
    if hasattr(one, "records"):
        if not one.count: return np.empty((0, 3))
        grid = one.records[:, :12].reshape(-1, 3, 4)
        some = grid[np.linspace(0, len(grid)-1, min(len(grid), 400)).astype(int)]
        return (corners(one.mesh) @ some[:, :, :3].transpose(0, 2, 1)+some[:, None, :, 3]).reshape(-1, 3)
    return corners(one.mesh) @ one.transform.T+one.position if len(one.mesh.positions) else np.empty((0, 3))


class Many:
    """A long row of things that are only made when somebody looks inside."""
    def __init__(self, count, make):
        self.count, self.make = count, make

    def __len__(self):
        return self.count

    def __getitem__(self, some):
        return [self.make(i) for i in range(self.count)[some]]


def entry(name, kind, *, called=None, count=1, inside=(), box=None):
    return {"name": name, "title": called or title(name.removeprefix("objects.")), "kind": kind, "count": count, "inside": inside, "box": box}


def shown(one, first=0, most=MOST, deep=False):
    """An entry as it is sent: with so many of those inside, and whether there are more."""
    some = one["inside"][first:first+most] if deep or len(one["inside"]) <= most else []
    return {**one, "inside": [shown(q, most=0 if deep else FEW) for q in some], "more": len(one["inside"]) > (first+len(some) if deep else len(some))}


def found(name, entries):
    """The entry of this name, however deep it lies."""
    for one in entries:
        if one["name"] == name: return one
        if not isinstance(one["inside"], Many) and (deeper := found(name, one["inside"])): return deeper


def nameless(name):
    """Whether the stage gave a thing its name."""
    return re.fullmatch(r"item\d+", name) is not None


def stem(name):
    """What a name is without the numbers at its end. tube-0-1 is one of the tubes."""
    return re.sub(r"([-_ ]?\d+)+$", "", name) or name


def grouped(entries):
    """Things of one kind that are called alike with a number behind it are one entry with the others inside. Its name holds
    all of theirs, so that a change goes to these and to nothing else."""
    sets = {}
    for one in entries: sets.setdefault((stem(one["name"]), stem(one["name"]) == one["name"], one["kind"]), []).append(one)
    done = []
    for (word, _, kind), some in sets.items():
        if len(some) == 1 or nameless(some[0]["name"]) and len(some) <= 12:
            done += some
            continue
        boxes = [q["box"] for q in some if q["box"]]
        done.append(entry(", ".join(q["name"] for q in some), kind, called=title(kind if nameless(some[0]["name"]) else word.removeprefix("objects.").rpartition(".")[2]), count=len(some), inside=some,
                          box=[min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)] if boxes else None))
    return done


def plot(town, key, address, seen):
    """A plot of a town as a box in the picture."""
    p, size = town.mesh.sites[address]
    known = town.mesh.known.get(address) or {}
    high = known.get("height") or 12
    corners = np.array([[x, y, z] for x in (-size/2, size/2) for y in (-size/2, size/2) for z in (0, high)])+p
    return entry(f"{key}.{address}", "house" if known else "block", called=address_of(town.mesh, address), box=boxed(corners @ town.turn.T+town.origin, seen))


def address_of(mesh, address):
    """arcade+2 as a person says it. A street runs from its first point, so a plus is on its left."""
    if name := mesh.names.get(address): return title(name)
    parts = re.fullmatch(r"(.+?)([+-])(\d*)", address) if mesh.lines else None
    if not parts: return f"Block {address}"
    street, side, number = parts.groups()
    return f"{title(street)} {number or 'all'}, {'left' if side == '+' else 'right'}"


def inside_town(seen, one, town, key):
    """The streets of a town with their houses, and who is in them."""
    mesh, streets = town.mesh, {}
    for address in mesh.sites:
        streets.setdefault(re.sub(r"[+-]\d*$", "", address) if mesh.lines else "blocks", []).append(address)
    people, cars = set(), {}
    for k in one["keys"]:
        o = seen.objects.get(k)
        if hasattr(o, "who"): people |= {(re.sub(r"batch\d+", "", k), w) for w in o.who}
        elif ".flow" in k: cars[k.rpartition(".")[0]] = max(cars.get(k.rpartition(".")[0], 0), o.count)
    return [entry(f"{key}.{street}", "street" if mesh.lines else "blocks", called=title(street), count=len(some), inside=Many(len(some), lambda i, some=some: plot(town, key, some[i], seen)))
            for street, some in streets.items()]+[
        entry(f"{key}.traffic", "traffic", called="Traffic", count=sum(cars.values())), entry(f"{key}.people", "people", called="People", count=len(people))]


def town_of(seen, name):
    towns = getattr(seen.scene, "towns", {})
    return next((towns[k] for k in seen.told[name]["keys"] if k in towns), None) if name in seen.told else None


def ones(name, kind, numbers, called):
    """Single ones of many, by their numbers."""
    return Many(len(numbers), lambda i: entry(f"{name}.{numbers[i]}", kind, called=f"{called} {numbers[i]}")) if len(numbers) > 1 else ()


def python_things(seen):
    out = []
    for key, one in seen.told.items():
        kind, given = one["call"], one["given"]
        parts = [seen.objects[k] for k in one["keys"] if k in seen.objects]
        kind = hands.part_of(kind) or kind
        if kind == "add": kind = given["shape"] if isinstance(given.get("shape"), str) else "shape"
        inside, count, box = (), 1, None
        town = town_of(seen, key)
        if town: inside, count = inside_town(seen, one, town, key), len(town.mesh.known) or len(town.mesh.sites)
        elif kind == "crowd" and parts:
            count = int(max((max(o.who)+1 for o in parts if hasattr(o, "who") and len(o.who)), default=0))
            inside = ones(key, "person", range(count), "Person")
        elif kind == "swarm" and parts: count = parts[0].count
        if points := [spread(o) for o in (parts[:1] if town else parts)]: box = boxed(np.concatenate(points), seen)
        elif "pos" in given and np.shape(given["pos"]) == (3,): box = boxed([given["pos"]], seen)
        called = None
        if nameless(key):
            words = given.get("text") if kind == "text" else None
            called = str(words).split("\n")[0][:32] if words else title(kind)
        out.append(entry(key, kind, called=called, count=count, inside=inside, box=box))
    return out


def json_things(seen, scene):
    from .ask import props
    out = []
    def walk(node, before):
        some = []
        for key, one in node.get("objects", {}).items():
            path = before+key
            points = [spread(o) for k, o in seen.objects.items() if o is not None and (k == path or k.startswith(path+"."))]
            kind, copies = one.get("shape", "group"), one.get("copies")
            numbers = [".".join(map(str, q)) for q in product(*(range(c["count"]) for c in (copies if isinstance(copies, list) else [copies])))] if copies else range(one.get("count", 40) if kind == "crowd" else 1)
            count, name = max(len(numbers), one.get("count", 1)), hands.known_by(path)
            inside = grouped(walk(one, path+".")) if "objects" in one else ones(name, "person" if kind == "crowd" else kind, numbers, title(key))
            some.append(entry(name, kind, called=title(key), count=count, inside=inside, box=boxed(np.concatenate(points), seen) if points else None))
        return some
    for word, spec in hands.sections().items():
        if word == "objects": out += walk(scene, "")
        elif word == "materials": pass                                        # a look is changed on whatever wears it
        elif hands.many(spec) and props(spec["additionalProperties"]):
            out += [entry(f"{word}.{k}", word.removesuffix("s"), called=title(k), box=boxed([v["position"]], seen) if "position" in v else None) for k, v in scene.get(word, {}).items()]
        elif hands.alone(word) and word in scene: out.append(entry(word, word))
    return out


def things(ready, ask):
    seen, name = sheet(ready, ask), ask.get("name")
    some = python_things(seen) if isinstance(ready.shot, Script) else json_things(seen, ready.shot.written)
    top = ("camera", "light", "world")                                        # a hand can set these even where nothing is said of them
    all = [entry(k, k) for k in top]+grouped([one for one in some if one["name"] not in top])
    if name:
        one = found(name, all)
        out = [shown(one, int(ask.get("from") or 0), deep=True)] if one else []
    else: out = [shown(one, most=FEW) for one in all]
    view = seen.camera
    return {"things": out, "changes": True, "view": {"eye": np.round(view.eye, 5).tolist(), "target": np.round(view.target, 5).tolist(), "fov": round(float(view.fov), 4)}}


def pick(ready, ask):
    """What is under a spot, by the name a hand knows it by."""
    seen = sheet(ready, ask)
    shot = ready.shot
    hit = point.pick(shot, seen.at, ready.shape, ready.high, ready.look, np.array([ask["spot"]], float), None, seen=seen)["on"][0]
    key, only = hit.get("owner"), hit.get("one")
    if key is None: return {"name": "light", "title": "Sky", "kind": "sky", "box": hit["box"], "only": None}
    town = None
    if isinstance(shot, Script):
        name = seen.owner.get(key) or max((n for n in seen.told if key.startswith(n.removeprefix("objects.")+".")), key=len, default=key)
        kind = called(seen, name)
        if town := town_of(seen, name):                                       # the sign of a shop is called after its house
            only = only or next((f"{name}.{a}" for a in town.mesh.sites if key.startswith(f"{name.removeprefix('objects.')}.{a}.")), None)
    elif hit["change"].startswith("$.") and not hit["change"].startswith("$.objects."):         # a lamp, the water
        name = hit["change"][2:]
        if hands.alone(name.split(".")[0]): name = name.split(".")[0]
        kind, only = name.split(".")[0].removesuffix("s"), None
    else:
        name = hands.known_by(".".join(w for w in hands.words(key) if not w[0].isdigit()))
        kind, only = hands.shape_at(shot.written, name)[0], hands.known_by(only) if only else None
    said = title(name.removeprefix("objects.").rpartition(".")[2]) if not nameless(name) else title(kind)
    if only == name: only = None
    if only: said = address_of(town.mesh, only[len(name)+1:]) if town else f"{said} {'.'.join(re.findall(r'\d+', only[len(name.split('.')[0]):]))}"
    return {"name": name, "title": said, "kind": kind, "box": hit["box"], "only": only}


def called(seen, name):
    one = seen.told.get(name, {})
    kind = one.get("call", name)
    return one["given"]["shape"] if kind == "add" and isinstance(one["given"].get("shape"), str) else kind


def forms(spec):
    """Every form a field can take."""
    yield spec
    for one in spec.get("anyOf", ()): yield from forms(one)


def nice(x):
    """A round number at or above this one."""
    if x <= 0: return 0
    ten = 10.**math.floor(math.log10(x)+1e-9)
    return next(k*ten for k in (1, 2, 2.5, 5, 10) if k*ten >= x*(1-1e-9))


def reach(value, spec, usual, unit=None):
    """From where to where a slider goes. Where the schema leaves more room than anyone can aim in, it goes by the value there is."""
    lo, hi = spec.get("minimum"), spec.get("maximum")
    size = max(abs(value or 0), abs(usual or 0))
    if unit == "°" and (lo is None or hi is None or hi-lo > 400): lo, hi = (-180, 180) if abs(value or 0) <= 180 else (min(0, value), 360)
    elif value is None and not size and (lo is None or hi is None): return None, None, None              # nothing says how far it goes
    if lo is None or hi is None or hi-lo > 400:
        most = nice(4*size) or 1
        low, high = (-most if value is not None and value < 0 or lo is None and not size else 0), most
        lo, hi = low if lo is None else max(lo, low), high if hi is None else min(hi, high)
    if value is not None: lo, hi = min(lo, value), max(hi, value)
    step = 1 if spec.get("type") == "integer" else nice((hi-lo)/200) or .01
    return lo, hi, step


def words_for(key, name, spec, call, inside=False):
    """What is said about a field: by its schema, by the town, or in the call itself. `inside` a row only what names it as a
    field counts, since the same word may mean something else there."""
    if about := spec.get("description"): return about
    if name == "town" and key in TOLD: return TOLD[key][0]
    if not inside and (about := OBJECT.get(key, {}).get("description") or PERSON["properties"].get(key, {}).get("description")): return about
    if call:
        for line in re.split(r"(?<=[.])\s+", " ".join((inspect.getdoc(call) or "").split())):
            if re.search(rf"\b{re.escape(key)}\b"+(r"[\"']?\s*[=:]" if inside else ""), line, re.I): return line.replace("`", "")
    return ""


def field(path, key, value, spec, usual, about, book, measured=True):
    """One field as something to set, or None when it takes more than one hand can hold."""
    value = short(value)
    given, every = value if value is not None else short(usual), list(forms(spec))
    out = {"path": path, "title": title(key), "about": about, "value": given}
    hexed = next((q for q in every if "pattern" in q and "a-fA-F0-9" in q["pattern"] or q.get("pattern") == "^#[0-9a-fA-F]{6}$"), None)
    three = next((q["items"] for q in every if q.get("type") == "array" and q.get("minItems") == 3 == q.get("maxItems") and q["items"].get("type") == "number"), None)
    shade = hexed or three and three.get("minimum") == 0               # light has no less than none of a colour
    numbers = [q for q in every if q.get("type") in ("number", "integer")]
    choices = list(book) or next((q["enum"] for q in every if q.get("enum") and q.get("type") == "string"), [])
    listed = isinstance(given, (list, tuple))
    if isinstance(given, bool) or given is None and any(q.get("type") == "boolean" for q in every) and not numbers:
        return {**out, "type": "switch"}
    if isinstance(given, str) and re.fullmatch("#[0-9a-fA-F]{6}", given) or given is None and shade or listed and shade and len(given) == 3 and all(isinstance(v, (int, float)) for v in given):
        return {**out, "type": "color"}
    if isinstance(given, (int, float)) or given is None and numbers:
        q = next(iter(numbers), {})
        example = TOLD.get(key, (0, None))[1]
        example = example if type(example) in (int, float) else None
        if isinstance(given, float) and q.get("type") == "integer": q = {**q, "type": "number"}
        unit = "°" if key in ("fov", "heading", "roll", "azimuth", "elevation") else next((u for word, u in UNITS if measured and word in " "+about.split(". ")[0]), None)
        lo, hi, step = reach(given, q, usual if type(usual) in (int, float) else example, unit)
        if lo is None: return None
        return {**out, "type": "number", "low": lo, "high": hi, "step": step, "unit": unit}
    if listed and len(given) == 3 and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in given):
        return {**out, "value": list(given), "type": "place", "unit": unit_of(three, about)}
    if isinstance(given, str) or given is None and any(q.get("type") == "string" for q in every):
        return {**out, "type": "choice", "choices": [*dict.fromkeys([*([given] if given else []), *choices])]} if choices and (given is None or len(str(given)) < 40) else {**out, "type": "text"} if given is not None else None
    if given is None and three and three == TRANSFORM["position"]["items"]: return {**out, "type": "place", "unit": "m"}
    return None


def unit_of(three, about):
    """What the three numbers of a place are counted in."""
    if three == TRANSFORM["rotation"]["items"]: return "°"
    return "m" if "share" not in about and three in (None, TRANSFORM["position"]["items"]) else None


def short(value):
    """A value as a person reads it. What only comes from how a chip counts is left off."""
    value = hands.plain(value)
    if isinstance(value, dict): return {k: short(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)): return type(value)(short(v) for v in value)
    return float(f"{value:.7g}") if isinstance(value, float) else value


def book_of(name, key):
    from .ask import books
    return books().get(name if key in ("kind", "like", "value") else BOOKS.get(key, key), {})


def settled(value, book):
    """A row as it stands: what it starts from with its own fields over that."""
    row = {"like": value} if isinstance(value, (str, int, float)) and not isinstance(value, bool) else dict(value or {})
    base = book.get(row.get("like"), {}) if isinstance(row.get("like"), str) else {}
    return row, {**(base if isinstance(base, dict) else {}), **row}


def fields_of(name, given, moves, scene=False):
    """Everything a thing takes, most useful first: what the shot itself sets, then what the thing starts from, then in the order it is described."""
    from .ask import props
    from .direct import OWN
    call = getattr(Stage, OWN.get(name, "add") if scene and not hasattr(Stage, name) else name, None)
    told, rows, own = " ".join((inspect.getdoc(call) or "").split()) if call else "", [], hands.takes(name, scene)
    def place(key):
        found = re.search(rf"\b{re.escape(key)}\b", told)
        return found.start() if found else len(told)
    def put(tier, path, key, value, spec, usual, whose, book):
        about = words_for(key, whose, spec, call, whose != name)
        measured = spec.get("description") or whose == "town" and key in TOLD         # what a sentence of the call measures may be something else
        if path.split(".")[0] in moves or path in moves: about = (about.rstrip()+" The shot moves this. Set here, it stays still.").strip()
        if isinstance(value, (list, tuple)) and len(value) == 2 and all(type(v) in (int, float) for v in value):
            for i, v in enumerate(value):
                each = [*spec.get("prefixItems", ()), {}, {}][i] or spec.get("items") or {}
                if one := field(f"{path}.{i}", key, v, each, None, about, (), measured): rows.append((tier, place(key), len(rows), {**one, "title": f"{one['title']}, {PAIRS.get(key, ('across', 'along'))[i]}"}))
        elif one := field(path, key, value, spec, usual, about, book, measured): rows.append((tier, place(key), len(rows), one))
    for key, (usual, spec) in own.items():
        if key == "name": continue                                            # the hand knows it by that
        value, book = given.get(key), book_of(name, key)
        inner = props(spec)
        opens = bool(book) and key not in MATERIAL                            # there is a book of these to start from
        # A field that takes a row shows what the row starts from, and each of its fields.
        if inner and not (isinstance(value, (list, tuple)) or callable(value)) and (key in given or book):
            row, whole = settled(value if value is not None else usual, book)
            if book or "like" in row: put(0 if key in given else 2, key, key, row.get("like"), {"type": "string"}, None, name, book)
            if key in given or opens:
                for k, q in inner.items():
                    if k in ("like", "seed", "wish") or k in given and k in own: continue
                    path = k if hands.within(name, k, scene) == key else f"{key}.{k}"
                    put(0 if k in row and key in given else 1 if k in whole else 3, path, k, whole.get(k), q, None, key, book_of("", k))
        else: put(0 if key in given else 2, key, key, value, spec, usual, name, book)
    rows.sort(key=lambda q: q[:3])
    return [one for *_, one in rows]


def moving(ready, seen, name):
    """Which arguments of a call are not the same all through the shot."""
    shot = ready.shot
    if ready.moves is None:
        ready.moves = []
        end, lenses = shot.data["duration"], shot.sites.get("lenses")
        look = shot.data.pop("look", None)
        shot.sites["lenses"] = {**(lenses or {}), "still": True}
        try:
            for t in np.linspace(0, end*.999, 5):
                calls = point.Calls()
                shot.frame(float(t), calls=calls, still=True)
                ready.moves.append(calls.told)
        finally:
            shot.sites.pop("lenses", None)
            if lenses is not None: shot.sites["lenses"] = lenses
            if look: shot.data["look"] = look
    rows = [told[name]["given"] for told in ready.moves if name in told]
    alike = lambda a, b: a is b or repr(hands.plain(a)) == repr(hands.plain(b)) if isinstance(a, (int, float, str, tuple, list, dict, type(None), np.ndarray)) else True
    return {k for row in rows for k in row if not alike(row[k], rows[0].get(k))}


def fields(ready, ask):
    seen, name = sheet(ready, ask), ask["name"]
    shot = ready.shot
    if not isinstance(shot, Script): return json_fields(shot, name)
    names = hands.speaks(name)
    some = [n for n in seen.told if n in names]                               # the ones of a group that are here now
    whole = some[0] if some else max((n for n in seen.told if name.startswith(n+".")), key=len, default=None)
    if whole is None and hands.alone(name) and name in hands.calls():         # the shot says nothing of it, but a hand can
        state = getattr(seen.scene, name, {})
        return {"name": name, "title": title(name), "fields": fields_of(name, {k: v for k, v in state.items() if k in hands.takes(name)} if isinstance(state, dict) else {}, set())}
    if whole is None: raise ValueError(f"Nothing here is called {name}")
    one, moves = seen.told[whole], set().union(*(moving(ready, seen, n) for n in some or [whole]))
    if whole == "world": one = {**one, "given": {**{k: v for k, v in getattr(seen.scene, "world", {}).items() if k in hands.takes("world")}, **one["given"]}}
    rows = fields_of(one["call"], one["given"], moves)
    if not some:                                                              # one of many
        word = name[len(whole)+1:]
        town, held = town_of(seen, whole), hands.holds(one["call"])
        if held and (town is None or any(a == word or a.startswith(word+"/") for a in town.mesh.sites)):      # a house, or a block with all on it
            return {"name": name, "title": address_of(town.mesh, word) if town else f"{title(whole.removeprefix('objects.'))} {word}", "fields": single(one, held, word, town)}
        first = {"people": ("people", "bustle"), "traffic": ("traffic", "bustle", "flow")}.get(word, ())
        rows.sort(key=lambda q: first.index(q["path"]) if q["path"] in first else len(first))
        return {"name": whole, "title": title(word), "fields": rows}
    return {"name": name, "title": title(called(seen, whole)) if nameless(whole) else titled(names), "fields": apart(rows, [seen.told[n]["given"] for n in some])}


def titled(names):
    """What one thing or a group is called."""
    word = names[0].removeprefix("objects.") if len(names) == 1 else stem(names[0].removeprefix("objects."))
    return title(word if word.rpartition(".")[2].isdigit() else word.rpartition(".")[2])


def apart(rows, some):
    """Without the places where these are not the same. One place for all of them would pile them up."""
    return [q for q in rows if q["type"] != "place" or len({repr(hands.plain(one.get(q["path"]))) for one in some}) == 1]


def single(one, holds, word, town):
    """The fields of one house or one person, with what it has now."""
    from .ask import props
    from .schema import BLOCK, CHANGE, STYLE
    given = next((v for k, v in (one["given"].get(holds) or {}).items() if str(k) == word), {})
    if isinstance(given, str): given = {"style": given}
    given = dict(given or {})
    spec, now = (BLOCK, {}) if town else (CHANGE, {})
    if town and word in town.mesh.known:
        now = town.house(word)
        now["style"] = {**now["style"], **settled(given.get("style"), book_of("", "style"))[1]}
    rows = []
    for k, q in props(spec).items():
        value = given.get(k, now.get(k))
        if k == "style":
            row, whole = settled(value, book_of("", "style"))
            if f := field(k, k, row.get("like"), {"type": "string"}, None, "What the house is built like.", book_of("", "style")): rows.append((0, f))
            for key, inner in props(STYLE).items():
                if key != "like" and (f := field(f"style.{key}", key, whole.get(key), inner, None, words_for(key, "town" if key in LIFE else "style", inner, None, True), book_of("", key))):
                    rows.append((0 if key in (now.get("style") or given.get("style") or {}) else 2, f))
        elif f := field(k, k, value, q, None, words_for(k, "town" if town else "", q, None), book_of("", k)): rows.append((0 if k in given else 1, f))
    return [f for _, f in sorted(rows, key=lambda q: q[0])]


def json_fields(shot, name):
    scene, names, some = deepcopy(shot.written), hands.speaks(name), []
    for one in names:
        node, kind, track = hands.at_path(scene, one)
        given, tracks = dict(node), scene.get("tracks", {})
        moves = {t[len(track)+1:].split(".")[0] for t in tracks if t.startswith(track+".")}
        if track.startswith("objects."):
            given = {**hands.shape_at(scene, one)[1], **node}
            if kind != "group" and ("material" in given or kind not in BARE):
                look = given.get("material") or next(iter(scene["materials"]))
                given.update({k: v for k, v in scene["materials"][look].items() if k not in given})
                moves |= {t.split(".")[2] for t in tracks if t.startswith(f"materials.{look}.")}
        if any(w[0].isdigit() for w in hands.words(one)): given.pop("copies", None)                  # one copy has none of its own
        some.append((kind, {k: v for k, v in given.items() if k not in ("shape", "material", "objects", "except")}, moves))
    kind, given, moves = some[0]
    moves = set().union(*(m for *_, m in some))
    if kind == "group": rows = [f for k in TRANSFORM if (f := field(k, k, given.get(k), OBJECT[k], (1, 1, 1) if k == "scale" else (0, 0, 0), words_for(k, "", OBJECT[k], None), ()))]
    else: rows = fields_of(kind, given, moves, True)
    return {"name": name, "title": titled(names), "fields": apart(rows, [g for _, g, _ in some])}


def keep(ready, ask):
    """A new take with the changes in it, and its source beside the takes. What was there before stays as it is. All of it is made
    where nobody sees it and goes to its place when it is whole. Asked again by the same id, it gives the same take."""
    word = str(ask.get("id") or uuid4())
    if not re.fullmatch(r"[\w-]{1,80}", word) or word == "turn": raise ValueError("An id has letters, digits, underscores and dashes, and is not turn")
    KEPT.mkdir(parents=True, exist_ok=True)
    with open(KEPT/"turn", "w") as turn:
        fcntl.flock(turn, fcntl.LOCK_EX)                                      # an engine that was given up on may still be at it
        for old in KEPT.iterdir():
            with suppress(OSError):
                if old.name != "turn" and old.stem != word and time.time()-old.stat().st_mtime > WEEK: shutil.rmtree(old) if old.is_dir() else old.unlink()
        note, work = KEPT/f"{word}.json", KEPT/word
        try:
            if not note.is_file():
                shutil.rmtree(work, ignore_errors=True)
                work.mkdir()
                write(note, prepared(ready, ask, work))
            return {**settle(note, work), "id": word}
        except BaseException:
            note.unlink(missing_ok=True)
            raise
        finally: shutil.rmtree(work, ignore_errors=True)


def write(note, words):
    fresh = note.with_suffix(".new")
    fresh.write_text(json.dumps(words))
    os.replace(fresh, note)


def prepared(ready, ask, work):
    """Make the source and the take in this folder."""
    from .agent import TAKES, digest, save
    from .quality import OPTIONS, PRESETS, STUDIO_FPS, angle
    from .reel import Home, along
    from .render import render
    ready.find(ask)
    with ready.home: shot, at, _ = ready.open({**ask, "view": None})
    hand, python = ask.get("hand") or {}, isinstance(shot, Script)
    kept = Path(ask.get("receipt") or Path(ask["take"])/"receipt.json")
    known = json.loads(kept.read_text()).get("name") if kept.is_file() else None
    word = re.sub(r"[^\w-]+", "-", str(ask.get("name") or known or ready.name or Path(ask.get("scene") or "shot").stem)).strip("-") or "shot"
    file = free(TAKES/(word+(".py" if python else ".json")))
    if python: text = hands.signed(ready.first.text, hand, ready.own)
    else:
        scene = hands.written(ready.first.written, hand)
        text = (json.dumps(scene, indent=2)+"\n").encode()
    (work/"source").write_bytes(text)
    sha = sha256(text).hexdigest()
    with (home := Home()):
        if python:
            original = Path(ready.found[2].file).resolve()
            fresh = Script(original, text=text)
        else:
            fresh = type(shot)(scene)
        fresh.name = file.stem
        look = {k: v for k, v in ready.look.items() if k in OPTIONS and k != "codec"}
        # A film may draw its shot at any rate. The kept one gets a usual one, and stays open just as long.
        fps = max((k for k in STUDIO_FPS if k <= ready.fps+1e-6), default=STUDIO_FPS[0])
        open_ = 0 if look.get("subframes") == 1 else angle(look.get("shutter", PRESETS[look.get("quality", "film")].get("shutter", 0)), ready.fps)
        if open_ and abs(fps-ready.fps) > 1e-6: look["shutter"] = min(360, open_*fps/ready.fps)
        take = render(fresh, "preview", {**look, "at": min(at, fresh.data["duration"]), "size": "hd", "fps": fps}, sha[:20] if python else digest(scene), aside=work)["take"]
    parts = along(original, ready.home.files | home.files, work/take) if python else None
    if parts is not None:
        # Keep the editable copy beside the same files as the take's own shot.py.
        copy = free(work/take/file.name)
        os.link(work/"source", copy)
        file = TAKES/take/copy.name
    receipt = work/take/"receipt.json"
    receipt.write_text(receipt.read_text().replace(json.dumps(str(work/take))[1:-1], json.dumps(str(TAKES/take))[1:-1]))
    if not python: save(scene)
    return {"take": str(TAKES/take), "file": str(file), "ran": [sha, *(parts or ())]}


def free(file):
    """This name, or the next one that nobody has."""
    return next(f for k in count(1) if not os.path.lexists(f := file if k == 1 else file.with_stem(f"{file.stem}-{k}")))


def settle(note, work):
    """Put what is ready in its place. Whoever is interrupted can do it again."""
    said = json.loads(note.read_text())
    source, take, file = work/"source", Path(said["take"]), Path(said["file"])
    if (work/take.name).is_dir():
        while file.parent != take and not (file.exists() and file.samefile(source)):
            try: os.link(source, file)
            except FileExistsError:                                           # somebody else was quicker with this name
                said["file"] = str(file := free(file))
                write(note, said)
        try: os.rename(work/take.name, take)
        except OSError:
            if file.parent != take: file.unlink()
            raise
    elif not take.is_dir(): raise ValueError("This take was thrown away after it was made")
    for one in (file, take/"shot.py"):
        with suppress(OSError):
            if one.suffix == ".py": live.moved(one, said["ran"])              # it is what ran here, with other numbers in one table
    return {k: said[k] for k in ("take", "file")}
