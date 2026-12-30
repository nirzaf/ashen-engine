"""What a hand changes in a shot, as one plain table that the shot itself carries.

    HAND = {"town": {"neon": .6}, "light": {"time": 19.5}, "tube-1, tube-2": {"emission": 2}}

Each row belongs to one thing by its name on the stage and is laid over the arguments of the call that puts it there, before
the call runs. Dictionaries merge, everything else replaces. A thing without a name= has the one the stage gives it, item0,
item3 and so on. What has no place of its own goes by its call: camera, light, world. A row can speak of several, with a comma
and a space between their names, and a star stands for any letters. The row that speaks of fewer wins. One person or one house
is crowd.12 or town.arcade+2, and False there leaves it out. An object that is called like a part of the scene is objects.light,
because light is the light. There is no list of what can be changed. Whatever the call takes, the hand can set, and a field of
the row a call takes, as neon is of a town, needs no more than its own name.
In a JSON scene the same row is written into the scene at its path, so a scene needs no table."""
import ast
from copy import deepcopy
from difflib import get_close_matches
from fnmatch import fnmatchcase
from functools import lru_cache, partial
from inspect import isfunction, signature
from itertools import islice
import pprint
import re


def laid_out(hand):
    """The table of a shot, checked."""
    from .schema import Problem
    if not isinstance(hand, dict) or not all(isinstance(k, str) and (isinstance(v, dict) or v is False and "." in k) for k, v in hand.items()):
        raise Problem("HAND", 'Give a name and what to change of it, as in HAND = {"town": {"neon": .6}}')
    return hand


def merge(old, new):
    """What is new over what was there. A word that stands for a row stays the row it starts from."""
    if isinstance(old, (list, tuple)) and isinstance(new, (list, tuple)) and len(old) == len(new):
        return type(old)(merge(a, b) if isinstance(b, (list, tuple)) else b for a, b in zip(old, new))
    if not isinstance(new, dict):
        return new
    if isinstance(old, (list, tuple)) and new and all(str(k).isdigit() and int(k) < len(old) for k in new):      # {"0": 236} is the first of them
        out = list(old)
        for k, v in new.items(): out[int(k)] = merge(out[int(k)], v)
        return type(old)(out)
    if not isinstance(old, dict):
        old = {} if old is None or isinstance(old, (bool, list, tuple)) or not isinstance(old, (str, int, float)) else {"like": old}
    out = dict(old)
    for k, v in new.items():
        k = next((own for own in out if str(own) == str(k)), k)
        out[k] = merge(out.get(k), v)
    return out


def both(hand, more):
    """One table with another laid over it."""
    return {**hand, **{name: merge(hand.get(name) or {}, row) for name, row in more.items()}}


def speaks(key):
    """The names a row speaks of."""
    return key.split(", ")


def sections():
    from .schema import SCENE
    return SCENE["properties"]


def alone(name):
    """Whether this is a part of the scene that there is only one of, such as its light."""
    from .ask import props
    return bool(props(sections().get(name, {})))


def known_by(name):
    """The name of an object in a hand. One that is called like a part of the scene says that it is an object."""
    return "objects."+name if name.split(".")[0] in sections() else name


def many(spec):
    """Whether a part of a scene holds things by names of their own."""
    return isinstance(spec.get("additionalProperties"), dict) and not spec.get("properties")


@lru_cache(maxsize=None)
def takes(name, scene=False):
    """All that a call of a shot takes, or a kind of thing in a JSON scene, each with what it is when nobody says and its schema."""
    from .ask import props
    from .schema import LAMP, MATERIAL, MEANS, OBJECT, PERSON, SHAPES, USED_BY
    section = sections().get(name) or sections().get(name+"s") or {}
    section = props(section.get("additionalProperties", {}) if many(section) else section)
    if name == "person" and not scene: section = PERSON["properties"]
    about = lambda k: section.get(k) or OBJECT.get(k) or MATERIAL.get(k) or LAMP.get(k) or {}
    means = lambda k: MEANS.get(name) if k == "kind" else None
    if scene:
        if name not in SHAPES: return {k: (None, q) for k, q in section.items()}
        from .direct import OWN
        call = takes(OWN.get(name, "add"))
        usual = lambda k: call.get({"position": "pos", "rotation": "rot"}.get(k, k), (None,))[0]
        mine = {k: q for k, q in OBJECT.items() if name in USED_BY.get(k, SHAPES) and k not in ("shape", "material", "objects", "except", "cover")}
        return {k: (usual(k), means(k) or q) for k, q in {**mine, **{k: q for k, q in MATERIAL.items() if k not in mine}}.items()}
    from .direct import Stage
    from .ask import passed
    method, out, rest = getattr(Stage, name), {}, False
    for k, p in signature(method).parameters.items():
        if p.kind is p.VAR_KEYWORD: rest = True
        elif k != "self" and p.kind is not p.VAR_POSITIONAL: out[k] = None if p.default is p.empty else p.default
    if rest:
        row = section or props(OBJECT.get(name, {}))
        out.update({k: out.get(k) for k in row} if row else {k: p.default for k, p in signature(passed(name)).parameters.items()
                                                             if k not in out and p.default is not p.empty and p.kind is p.KEYWORD_ONLY})
    camera = props(sections()["camera"]) if getattr(method, "called", None) == "camera" else {}
    return {k: (default, means(k) or camera.get(k) or props(camera.get("fly", {})).get(k) or about({"pos": "position", "rot": "rotation"}.get(k, k.rstrip("_"))))
            for k, default in out.items()}


@lru_cache(maxsize=None)
def holds(name):
    """Which argument of a call speaks of single ones of many, if one does."""
    from .schema import Single
    return next((k for k, (_, spec) in takes(name).items() if isinstance(spec, Single)), None)



@lru_cache(maxsize=None)
def within(name, field, scene=False):
    """Which argument of a call takes a row that has this field, as town does for neon."""
    from .ask import props
    own = takes(name, scene)
    return None if field in own else next((k for k, (_, spec) in own.items() if field in props(spec)), None)


def open_ended(name):
    """Whether a call passes on what it does not know, so that somebody else says whether it is right."""
    from .direct import Stage
    return any(p.kind is p.VAR_KEYWORD for p in signature(getattr(Stage, name)).parameters.values())


def lacking(name, field, whose):
    """Say that a thing has no such field, and what it has."""
    from .ask import props
    from .schema import Problem
    own = takes(name)
    known = [*own, *(k for _, spec in own.values() for k in props(spec))]
    near = get_close_matches(str(field), known, 1, .55)
    raise Problem(f"HAND.{whose}.{field}", f"{whose} has no field {field}. "+(f"Try {near[0]}" if near else "It takes "+", ".join(own)))


def laid(name, given, row, whose):
    """The arguments of a call with the row of a hand over them."""
    given, own = dict(given), takes(name)
    if row is False:
        from .schema import Problem
        raise Problem("HAND."+whose, "Only one of many can be left out, such as crowd.12")
    for k, v in sorted(row.items(), key=lambda q: q[0] not in own):              # what a row starts from comes before its fields
        if k in own or (arg := within(name, k)) is None:
            if k not in own and not open_ended(name): lacking(name, k, whose)
            arg = k
        else:
            v = {k: v}
        if k == "color" and isinstance(v, (int, float)):
            from .schema import Problem
            raise Problem(f"HAND.{whose}.color", "Give a colour as #a0522d")
        given[arg] = merge(given[arg] if arg in given else own.get(arg, (None,))[0], v)
    return given


@lru_cache(maxsize=None)
def calls():
    """All that a shot can call."""
    from .direct import Stage
    return frozenset(k for k, one in vars(Stage).items() if isfunction(one) and not k.startswith("_"))


@lru_cache(maxsize=None)
def asked(name):
    """The signature of a call, without the stage."""
    from .direct import Stage
    q = signature(getattr(Stage, name))
    return q.replace(parameters=[p for k, p in q.parameters.items() if k != "self"])


def part_of(name):
    """The part of the scene that a call sets, such as camera for orbit, or None."""
    from .direct import Stage
    how = getattr(getattr(Stage, name, None), "called", name)
    return how if isinstance(how, str) and alone(how) else None


class Door:
    """What a shot calls s while a hand is laid over it or somebody looks at it from the bench. Each call goes through here on
    its way to the stage. `told` is given what each thing was called with. `plain` gives the names of all calls as they are
    without the hand, for once a row is laid what comes after it could be counted differently."""

    def __init__(self, stage, hand=(), told=None, look=None, plain=None):
        rows = [(k, speaks(k), row) for k, row in dict(hand).items()]
        rows.sort(key=lambda q: ("*" not in q[0], -len(q[1])))                       # what speaks of fewer comes later and wins
        self.__dict__.update(_stage=stage, _rows=rows, _told=told, _look=look, _plain=plain, _names=[], _often={}, _met=set(), _known=set())
        if look: stage.camera(**look)

    def __getattr__(self, name):
        out = getattr(self._stage, name)
        return partial(self._call, name, out) if name in calls() else out

    def __setattr__(self, name, value):
        setattr(self._stage, name, value)

    def __dir__(self):
        return dir(self._stage)

    def _call(self, name, method, /, *args, **given):
        stage, bound = self._stage, self._bound(name, args, given)
        if self._told is not None: stage.hang()                                    # so what comes last is of this call
        before, here = len(stage.meshes), len(self._names)
        whose, counted = self._name(name, bound) if bound is not None else ("", False)
        own = whose
        if counted and self._met and self._plain and here < len(names := self._plain()): whose = names[here]
        self._names.append(whose)
        self._known.update([whose, whose+".*"] if holds(name) else [whose])          # crowd.* is anyone in the crowd
        reads = not (args or given) and getattr(method, "reads", False)                 # it only asks, unless the hand has yet to say something here
        rows = self._laid(name, bound, whose) if bound is not None and not (reads and whose in self._met) else False
        if whose != own and "name" in takes(name): bound["name"], rows = whose, True
        out = None if self._look and part_of(name) == "camera" else method(**bound) if rows else method(*args, **given)      # somebody looks around, and the film's own camera waits
        if self._told is not None and bound is not None and (rows or not reads): self._note(name, whose, bound, before)
        return out

    def _bound(self, name, args, given):
        """The arguments by their names, or None when the call itself has to say what is wrong with them."""
        try:
            given = asked(name).bind(*args, **given).arguments
        except TypeError:
            return None
        for k, p in asked(name).parameters.items():
            if p.kind is p.VAR_KEYWORD and k in given: given = {**{q: v for q, v in given.items() if q != k}, **given[k]}
        order = list(asked(name).parameters)
        if "pos" in order and "color" in order[:order.index("pos")] and not isinstance(given.get("color"), (str, type(None))):
            place = given.pop("color")                               # numbers in the color's place are where it stands
            if "pos" in given: given["scale"] = given["pos"]
            given["pos"] = place
        return dict(given)

    def _name(self, name, given):
        """What this call puts here is called this, by the stage or by the call itself, and whether that was counted."""
        if part := part_of(name): return part, False
        if given.get("name"): return known_by(given["name"]), False
        how, own = getattr(getattr(type(self._stage), name), "called", None), asked(name).parameters.get("name")
        if callable(how): return how(self._stage, given), True
        word = how or (own.default if own else "" if "name" in takes(name) else name)
        if not word: return self._stage.unnamed(), True
        self._often[word] = k = self._often.get(word, 0)+1
        return f"{word}{k if k > 1 else ''}", False

    def _laid(self, name, bound, whose):
        """Lay the rows that speak of this over its arguments. Says whether there were any."""
        held, some = holds(name), False
        for key, names, row in self._rows:
            if any(fnmatchcase(whose, one) if "*" in one else whose == one for one in names):
                bound.update(laid(name, bound, row, key))
                self._met.add(whose)
                self._met.update(one for one in names if "*" in one)
                some = True
            for one in names if held else ():
                if one.startswith(whose+"."):
                    bound[held] = merge(bound.get(held), {one[len(whose)+1:]: row})
                    self._met.add(one)
                    some = True
        return some

    def _note(self, name, whose, bound, before):
        self._told[whose] = dict(call=name, given=bound, keys=list(islice(self._stage.meshes, before, None)))

    def first(self, name):
        """Say what the shot leaves unsaid: a light or a world of its own."""
        stage, given = self._stage, {}
        if not self._laid(name, given, name): return
        if missing := [k for k, p in asked(name).parameters.items() if p.default is p.empty and p.kind is not p.VAR_KEYWORD and k not in given]:
            from .schema import Problem
            raise Problem("HAND."+name, f"The shot never calls s.{name}, so give {', '.join(missing)} too")
        getattr(stage, name)(**given)
        stage.unsaid = stage.sky
        if self._told is not None: self._note(name, name, given, len(stage.meshes))

    def left(self):
        """The names in the hand that met nothing at this moment."""
        return {one for _, names, _ in self._rows for one in names}-self._met


def among(name, known):
    """Whether something of this name is among the known ones."""
    return any(name == k or k.endswith(".*") and name.startswith(k[:-1]) or "*" in name and fnmatchcase(k, name) for k in known)


def unknown(name, known):
    from .schema import Problem
    known = sorted({k for k in known if k and not k.endswith(".*")})
    near = get_close_matches(name, known, 1, .6)
    raise Problem("HAND."+name, f"Nothing in this shot is called {name}. "+(f"Try {near[0]}" if near else "There is "+", ".join(known[:40])))


def at_path(scene, name):
    """Where something of a JSON scene is written, as the dictionary there, its kind, and its name in a track. What is only
    said of one copy is made room for."""
    from .schema import Problem
    head, _, rest = name.partition(".")
    if alone(name):
        if isinstance(scene.get(name), str): scene[name] = {"like": scene[name]}
        return scene.setdefault(name, {}), name, name
    if head in sections() and head != "objects":
        if rest not in scene.get(head, {}): raise Problem("HAND."+name, f"Nothing in this scene is called {name}. There is "+", ".join(f"{head}.{k}" for k in scene.get(head, {})))
        return scene[head][rest], head.removesuffix("s"), name
    name = name.removeprefix("objects.")
    node, copied = scene, False                                        # inside a copy only what differs is written
    for word in words(name):
        if word[0].isdigit() and node is not scene:
            node, copied = node.setdefault("except", {}).setdefault(word, {}), True
            continue
        inside = node.setdefault("objects", {}) if copied else node.get("objects", {})
        if word not in inside and not copied:
            near = get_close_matches(word, list(inside), 1, .6)
            raise Problem("HAND."+name, f"Nothing in this scene is called {name}. "+(f"Try {near[0]}" if near else "There is "+", ".join(inside)))
        node = inside.setdefault(word, {})
    return node, shape_at(scene, name)[0], "objects."+name


def words(name):
    """The parts of the name of an object. The number of a copy is one of them, also where it is two such as 2.0."""
    return re.findall(r"\d+(?:\.\d+)*(?=\.|$)|[^.]+", name)


def shape_at(scene, name):
    """The kind of a thing and what is written of it, also of one copy, which is only written where it differs."""
    node, shape = scene, "group"
    for word in words(name.removeprefix("objects.")):
        if word[0].isdigit(): continue
        node = node.get("objects", {}).get(word, {})
        shape = node.get("shape", shape)
    return shape, node


def names_of(scene):
    """The name of every object of a scene, those in groups too."""
    out = []
    def walk(node, before):
        for k, one in node.get("objects", {}).items():
            out.append(known_by(before+k))
            walk(one, before+k+".")
    walk(scene, "")
    return out


def written(scene, hand):
    """A JSON scene with what a hand changed written into it."""
    from .schema import MATERIAL, Problem
    scene, rows = deepcopy(scene), []
    for key, row in hand.items():
        found = [k for one in speaks(key) for k in (names_of(scene) if "*" in one else [one]) if one == k or "*" in one and fnmatchcase(k, one)]
        rows.append(("*" not in key, -len(found), key, found, row))
    for *_, key, names, row in sorted(rows, key=lambda q: q[:2]):                   # what speaks of fewer comes later and wins
        if row is False:
            for one in names:
                whole, _, number = one.rpartition(".")
                node, _, track = at_path(scene, whole)
                node.setdefault("except", {})[number] = False
                still(scene, f"{track}.{number}")
            continue
        places, looks = [at_path(scene, one) for one in names], {}
        for one, (node, kind, track) in zip(names, places):
            objects = track.startswith("objects.")
            whole, own = shape_at(scene, one)[1] if objects else node, takes(kind, True)
            for k, v in sorted(row.items(), key=lambda q: q[0] not in own):
                if objects and k in MATERIAL and (k not in own or "material" in whole and own[k][1] is MATERIAL[k]):
                    paint(scene, one, node, whole, k, v, [q for q, *_ in places], looks)
                    continue
                arg = None if k in own else within(kind, k, True)
                if arg: k, v = arg, {k: v}
                at = node.get(k, whole.get(k))
                node[k] = merge(at if at is not None else own.get(k, (None,))[0] if isinstance(v, dict) else None, v)
                still(scene, f"{track}.{k}", v)
    return scene


def wear(scene, look):
    """Every place in a scene where this material is worn, by its name or because none is given and it is the first."""
    from .schema import OWN_LOOK
    first, out = next(iter(scene["materials"])) == look, []
    def walk(node, copy=False):
        if node.get("material") == look or first and not copy and "shape" in node and "material" not in node and node["shape"] not in OWN_LOOK: out.append(node)
        for one in node.get("objects", {}).values(): walk(one, copy)
        for one in node.get("except", {}).values():
            if isinstance(one, dict): walk(one, True)
    for one in scene.get("objects", {}).values(): walk(one)
    return out


def paint(scene, name, node, whole, k, v, places, looks):
    """Give things another look. A material that others wear too is copied first, once for all these `places`. `looks` keeps
    which one they wear from then on."""
    old = node.get("material") or whole.get("material") or next(iter(scene["materials"]))
    if old not in looks:
        ours, new = {id(q) for q in places}, old
        if node.get("material") != old or any(id(q) not in ours for q in wear(scene, old)):
            new = re.sub(r"[^a-z0-9_-]", "-", name.removeprefix("objects.").lower())[:44]
            while new in scene["materials"]: new += "x"
            scene["materials"][new] = deepcopy(scene["materials"][old])
            for track, keys in list(scene.get("tracks", {}).items()):
                if track.startswith(f"materials.{old}."): scene["tracks"][f"materials.{new}."+track.split(".", 2)[2]] = deepcopy(keys)
        looks[old] = looks[new] = new
    node["material"] = new = looks[old]
    scene["materials"][new][k] = merge(scene["materials"][new].get(k), v)
    still(scene, f"materials.{new}.{k}", v)


def still(scene, name, value=None):
    """A hand on something that moves holds it still. A thing has the same name in a track as in a hand."""
    if isinstance(value, dict) and value:
        for k, v in value.items(): still(scene, f"{name}.{k}", v)
        return
    for track in [t for t in scene.get("tracks", {}) if (t+".").startswith(name+".") or (name+".").startswith(t+".")]:
        del scene["tracks"][track]
    if not scene.get("tracks", True): del scene["tracks"]


NOT_PLAIN = "The HAND of this shot is not one plain table of names and values, so nothing can be written into it. Ask your agent to write it as HAND = {\"town\": {\"neon\": .6}}"


def signed(data, hand, own):
    """The bytes of a Python shot with these changes in its table, which has been `own`. Only what changes is written. All else
    stays as it is, to the letter."""
    try:
        text = data.decode("utf-8")
        tree = ast.parse(text.removeprefix("\ufeff"))
    except (UnicodeDecodeError, SyntaxError):
        raise ValueError("This shot is not plain UTF-8 Python, so nothing can be written into it") from None
    mark = b"\xef\xbb\xbf" if text.startswith("\ufeff") else b""
    data = data[len(mark):]
    starts = [0, *(m.end() for m in re.finditer(rb"\r\n|\r|\n", data))]
    span = lambda n: (starts[n.lineno-1]+n.col_offset, starts[n.end_lineno-1]+n.end_col_offset)
    end = "\r\n" if b"\r\n" in data else "\n"
    olds = [n for n in tree.body if isinstance(n, ast.Assign) and len(n.targets) == 1 and getattr(n.targets[0], "id", "") == "HAND"
            or isinstance(n, ast.AnnAssign) and getattr(n.target, "id", "") == "HAND" and n.value]
    said = sum(isinstance(n, ast.Name) and n.id == "HAND" or "HAND" in getattr(n, "names", ()) or getattr(n, "name", "") == "HAND" or getattr(n, "asname", "") == "HAND" for n in ast.walk(tree))
    if said != len(olds) or len(olds) > 1 or own and not olds: raise ValueError(NOT_PLAIN)
    edits = []
    if olds:
        node = olds[0].value
        try:
            old = laid_out(ast.literal_eval(node))
        except ValueError:
            raise ValueError(NOT_PLAIN) from None
        if old != own: raise ValueError(NOT_PLAIN)
        new = both(old, hand)
        change(node, old, new, edits, lambda n: data[slice(*span(n))], span)
    else:
        new = both({}, hand)
        first = next((n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef, ast.AsyncFunctionDef))), None)
        row = f"HAND = {table(new, 7)}\n".replace("\n", end)
        if first:
            at = min([first.lineno, *(d.lineno for d in first.decorator_list)])-1
            while at and data[starts[at-1]:starts[at]].lstrip().startswith(b"#"): at -= 1             # what is said above a function stays with it
            edits.append((starts[at], starts[at], (row+end+end).encode()))
        else: edits.append((len(data), len(data), (end+row).encode()))
    for a, b, text in sorted(edits, reverse=True): data = data[:a]+text+data[b:]
    now = [n for n in ast.parse(data).body if any(getattr(q, "id", "") == "HAND" for q in getattr(n, "targets", None) or [getattr(n, "target", None)])]
    if len(now) != 1 or ast.literal_eval(now[0].value) != plain(new): raise ValueError(NOT_PLAIN)
    return mark+data


def table(value, inset):
    return pprint.pformat(plain(value), width=118-inset, sort_dicts=False).replace("\n", "\n"+" "*inset)


def change(node, old, new, edits, source, span):
    """What to write where so that a value in a file becomes another one. What stays the same keeps its own words."""
    if type(old) is type(new) and old == new: return
    if isinstance(node, ast.Dict) and isinstance(new, dict):
        if old.keys()-new.keys(): raise ValueError(NOT_PLAIN)
        # Python takes the last spelling of each key.
        entries = {ast.literal_eval(k): v for k, v in zip(node.keys, node.values)}
        for k, one in entries.items(): change(one, old[k], new[k], edits, source, span)
        if more := [f"{k!r}: {table(new[k], 11)}" for k in new if k not in old]:
            at = span(node.values[-1])[1] if node.values else 0
            rest = re.sub(rb"#[^\r\n]*", b"", source(node)[at-span(node)[0]:])
            if node.values and b")" not in rest: edits.append((at, at, (", "+", ".join(more)).encode()))
            else: edits.append((span(node)[0]+1,)*2+((", ".join(more)+(", " if node.values else "")).encode(),))
    elif isinstance(node, (ast.List, ast.Tuple)) and isinstance(new, (list, tuple)) and len(new) == len(node.elts):
        for one, a, b in zip(node.elts, old, new): change(one, a, b, edits, source, span)
    else: edits.append((*span(node), table(new, 11).encode()))


def plain(value):
    """A value as it is written in a file, without arrays."""
    if hasattr(value, "tolist"): value = value.tolist()
    if isinstance(value, dict): return {k: plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)): return type(value)(plain(v) for v in value)
    return value
