"""Ways: how the copies of a thing spread out, and how a key of a track gets to where it goes. One set of words says both.

    "copies": {"count": 7, "step": [0, 3.4, 0]}                     a row
    "copies": [{"count": 9, "step": [1, 0, 0]}, {"count": 5, "step": [0, 2, 0]}]     a grid, which is a row of rows
    "copies": {"count": 12, "around": [0, 0, 0]}                    a ring
    "copies": {"count": 40, "along": [[6, 0, 0], [6, 9, 0]]}        along a path
    "camera.eye": [[8, {"around": [0, 0, 1]}]]                      once round by second 8

The first copy, or the key before, is where a way begins. `lay` opens groups and copies into the flat scene that the
renderer draws. What was written stays as it was written."""
from bisect import bisect_left
from functools import lru_cache, partial
from operator import itemgetter
import re

import numpy as np

from .sculpt import rotate
from .joins import Frame, WORLD, place

MOST, THINGS = 4000, 128
POINTS = ("eye", "target", "position", "to", "aim", "area_position")
PLACED = ("position", "rotation", "scale")
KEY_TIME = itemgetter(0)


def problem(path, message):
    from .schema import Problem
    return Problem(path, message)


def spin(degrees):
    """Turns about the upright axis, one matrix for each angle."""
    a = np.radians(np.asarray(degrees, float))
    c, s, o = np.cos(a), np.sin(a), np.zeros_like(a)
    return np.stack((c, -s, o, s, c, o, o, o, o+1), -1).reshape(*a.shape, 3, 3)


@lru_cache(maxsize=256)
def line(points, curve):
    """A path through points as (corners, how far along each is, the way it heads after each, whether it ends where it began)."""
    p = np.array(points)
    p = p[np.r_[True, np.linalg.norm(np.diff(p, axis=0), axis=1) > 1e-9]]
    if len(p) < 2:
        return None
    closed = len(p) > 3 and np.linalg.norm(p[0]-p[-1]) < 1e-9
    if curve and len(p) > 2:
        # A centripetal spline. It meets every point and never loops between two close ones.
        ends = (p[-2], p[1]) if closed else (2*p[0]-p[1], 2*p[-1]-p[-2])
        q = np.vstack((ends[0], p, ends[1]))
        t = np.r_[0, np.cumsum(np.sqrt(np.linalg.norm(np.diff(q, axis=0), axis=1)))]
        out = []
        for i in range(1, len(q)-2):
            u = np.linspace(t[i], t[i+1], 33)[:-1, None]
            mix = lambda a, b, j, k: ((t[k]-u)*a+(u-t[j])*b)/(t[k]-t[j])
            a, b, c = (mix(q[j], q[j+1], j, j+1) for j in (i-1, i, i+1))
            out.append(mix(mix(a, b, i-1, i+1), mix(b, c, i, i+2), i, i+1))
        p = np.vstack((*out, p[-1:]))
    d = np.diff(p, axis=0)
    flat, heads = np.hypot(d[:, 0], d[:, 1]) > 1e-9, np.degrees(np.arctan2(d[:, 0], -d[:, 1]))      # its front, -y, looks ahead
    last = np.maximum.accumulate(np.where(flat, np.arange(len(d)), -1))
    heads = np.where(last < 0, heads[flat.argmax()] if flat.any() else 0., heads[last])
    return p, np.r_[0, np.cumsum(np.linalg.norm(d, axis=1))], np.degrees(np.unwrap(np.radians(heads))), closed


def path(way, start):
    return line((tuple(map(float, start)), *(tuple(map(float, q)) for q in way["along"])), way.get("curve", False))


def go(way, start, i, whole, centre=None, now=None):
    """Where a way has brought what began at `start` after `i` steps of `whole`, and the degrees it has turned by then."""
    i, start = np.asarray(i, float), np.asarray(start, float)
    turn = way.get("turn", 360/whole if "around" in way else 0)*i
    if "along" in way:
        p, far, heads, _ = path(way, start)
        s = i/whole*far[-1]
        k = np.clip(np.searchsorted(far, s*(1+1e-12), "right")-1, 0, len(heads)-1)
        spot = p[k]+(p[k+1]-p[k])*((s-far[k])/(far[k+1]-far[k]))[..., None]
        if way.get("curve"):                                           # a bend is turned through, a corner is not
            middle = (far[1:]+far[:-1])/2
            turn = turn+np.interp(s, middle, heads)
        else:
            turn = turn+heads[k]
    else:
        centre = start if centre is None else np.asarray(centre, float)
        spot = (spin(turn) @ (start-centre)[..., None])[..., 0]+(centre if now is None else now)
    return spot+np.multiply.outer(i, way.get("step", (0, 0, 0))), turn


def check(way, start, where, copies=False):
    """Say what is missing in a way before anything goes by it."""
    said = [k for k in ("along", "around", "follow") if k in way]
    if len(said) > 1:
        raise problem(where, f"Choose {said[0]} or {said[1]}")
    if not said and not ("step" in way or "turn" in way):
        raise problem(where, "Say where the copies go: step [x, y, z] for a row, around [x, y, z] for a ring or along [[x, y, z], ...] for a path" if copies
                      else "Say how it gets there: around a point or a name, follow a name, along [[x, y, z], ...], step [x, y, z] or turn")
    if "along" in way and isinstance(start, (list, tuple, np.ndarray)) and path(way, start) is None:
        raise problem(where+".along", f"The path begins at {[round(float(v), 4) for v in start]}, where the thing stands. Give a point away from there")


def spread(copies, start, path_):
    """Every copy as a turn, a shift and its number. A second way repeats what the first one made."""
    ways = copies if isinstance(copies, list) else [copies]
    R, T, names = np.eye(3)[None], np.zeros((1, 3)), [""]
    if np.prod([w["count"] for w in ways]) > MOST:
        raise problem(path_, f"Use {MOST} copies or fewer in all")
    for k, way in enumerate(ways):
        check(way, start, path_+(f"[{k}]" if ways is copies else ""), True)
        n, i = way["count"], np.arange(way["count"])
        whole = n if "along" not in way or path(way, start)[3] else max(1, n-1)
        spot, turn = go(way, start, i, whole, way.get("around"))
        r = spin(turn if way.get("face", True) else 0*turn)
        t = spot-r @ np.asarray(start, float)
        R, T = (r @ R[:, None]).reshape(-1, 3, 3), ((r @ T[:, None, :, None])[..., 0]+t).reshape(-1, 3)
        names = [f"{a}.{b}" if a else str(b) for a in names for b in range(n)]
    return R, T, names


def told(change, field):
    """Whether what is said about one copy speaks of this field."""
    from .hand import words
    for word in words(field):
        if not isinstance(change, dict): return True
        inside = "except" if word[0].isdigit() else "objects"
        change = change.get(inside, {}).get(word, change.get(word))
        if change is None:
            return False
    return True


def number(tail):
    """The number of a copy at the start of what is left of a name, and what comes after it."""
    return re.fullmatch(r"(\d+(?:\.\d+)*)(?:\.(.+))?", tail)


def lay(data, apart=()):
    """The flat scene: every part under its full name, with the way to its copies in `layout`. A copy that differs, moves
    by itself or is pointed at becomes an object of its own, such as bay.3.light."""
    tracks = data.get("tracks", {})
    if not any({"copies", "objects", "except"} & item.keys() for item in data["objects"].values()):
        return dict(data)
    from .agent import merge
    from .schema import ID, mapping, thing, validate
    out = dict(data, objects={}, groups={}, layout={}, paths={}, numbers={}, split={}, said={}, tracks={k: v for k, v in tracks.items() if not k.startswith("objects.")})
    views = [data["camera"], *data.get("views", {}).values()]
    named = [*apart, *(v["fly"]["subject"] for v in views if "subject" in v.get("fly",{})),
             *(v["focus"] for v in views if isinstance(v.get("focus"), str)),
             *(w for keys in tracks.values() for _, v in keys if isinstance(v, dict) for w in (v.get("around"), v.get("follow")) if isinstance(w, str))]

    def attachments(item):
        if not isinstance(item, dict): return
        if isinstance(item.get("on"), str): named.append(item["on"])
        for field in ("objects", "except"):
            if isinstance(item.get(field), dict):
                for part in item[field].values(): attachments(part)

    for item in [*views, *data.get("lamps", {}).values(), *data.get("volumes", {}).values(), *data["objects"].values()]:
        attachments(item)

    def track(kind, key, field, said):
        name = f"{kind}.{key}.{field}"
        out["tracks"][name], out["said"][name] = tracks[said], said
        out["split"][name] = [kind, key, *field.split(".", 1 if field.startswith("shapes.") else -1)]

    def place(key, where, item, own, chain, many=1, source=None, order=(), patch=None):
        # Singling out a copy only starts a new event if it says so.
        patch = patch or {}
        if source is None or patch.keys() & {"build","break"}:
            source = key
        if "except" in item and "copies" not in item and item.get("shape")!="crowd":
            raise problem(where+".except", "This speaks of single copies. Give the object copies first")
        if "copies" in item:
            R, T, names = spread(item["copies"], item.get("position", (0, 0, 0)), where+".copies")
            change = item.get("except", {})
            item = {k: v for k, v in item.items() if k not in ("copies", "except")}
            here = f"{key} has copies {names[0]} to {names[-1]}"
            single, shared = {}, {}
            for field, said in own.items():
                one = number(field)
                if one and not one[2]:
                    raise problem("$.tracks."+said, f"Say what of this copy moves, such as {said}.position")
                if one and (one[1] not in names or not isinstance(change.get(one[1], {}), dict)):
                    raise problem("$.tracks."+said, here)
                (single.setdefault(one[1], {}) if one else shared)[one[2] if one else field] = said
            for name in change:
                if name not in names:
                    raise problem(f"{where}.except.{name}", here)
            asked = {one[1] for w in named if (one := number(under(w, (key,))[1]))}
            depth = names[0].count(".")+1
            asked = {".".join(w.split(".")[:depth]) for w in asked}
            apart_ = change.keys() | single.keys() | asked
            rest = [i for i, name in enumerate(names) if name not in apart_]
            for i, name in enumerate(names):
                q = change.get(name, {})
                if name not in apart_ or not isinstance(q, dict):
                    continue
                if q.keys() & {"copies", "except"}:
                    raise problem(f"{where}.except.{name}", "One copy has no copies of its own. Put them in an object beside it")
                there = f"{where}.except.{name}" if q else where
                one = merge(item, q)
                validate(one, thing, there)
                place(f"{key}.{name}", there, one, {**{f: s for f, s in shared.items() if not told(q, f)}, **single.get(name, {})},
                      (*chain, (R[i:i+1], T[i:i+1])), many, source, (*order,[i]), q)
            if not rest:
                return
            out["numbers"][key] = [names[i] for i in rest]       # row numbers change when a copy stands alone
            own, chain, many = shared, (*chain, (R[rest], T[rest])), many*len(rest)
            order = (*order,rest)
        if many > MOST:
            raise problem(where, f"The copies of a group and of its parts multiply. Use {MOST} or fewer in all")
        out["paths"][key] = where
        if order:
            out.setdefault("origins", {})[key] = source,order
        if "objects" not in item:
            out["objects"][key] = item
            if chain:
                out["layout"][key] = chain
            for field, said in own.items():
                track("objects", key, field, said)
            return
        if extra := item.keys()-{"objects", "build", "break", "cover", "pivot", "on", *PLACED}:
            raise problem(f"{where}.{min(extra)}", "A group has objects, copies, except, position, rotation and scale. Put this on its parts")
        validate(item["objects"], mapping(thing, THINGS, ID, 1), where+".objects")
        out["groups"][key] = {k: item[k] for k in (*PLACED,"break","build","cover","pivot","on") if k in item}
        out["layout"][key] = chain
        parts = {}
        for field, said in own.items():
            part, _, field_ = field.partition(".")
            if part in item["objects"] and field_:
                parts.setdefault(part, {})[field_] = said
            elif field in PLACED:
                track("groups", key, field, said)
            else:
                raise problem("$.tracks."+said, f"{key} is a group. Move it by "+", ".join(f"objects.{key}.{k}" for k in PLACED)+", or one of its parts: "+", ".join(item["objects"]))
        for part in sorted(item["objects"]):
            place(f"{key}.{part}", f"{where}.objects.{part}", item["objects"][part], parts.get(part, {}), (*chain, key),
                  many, f"{source}.{part}", order, patch.get("objects",{}).get(part))

    owned = {}
    for name in tracks:
        group, _, rest = name.partition(".")
        if group == "objects":
            key, _, field = rest.partition(".")
            if key not in data["objects"] or not field:
                raise problem("$.tracks."+name, "Use objects.NAME.FIELD with one of "+", ".join(data["objects"]))
            owned.setdefault(key, {})[field] = name
    for key, item in data["objects"].items():
        place(key, "$.objects."+key, item, owned.get(key, {}), ())
    if not 0 < len(out["objects"]) <= THINGS:
        raise problem("$.objects", f"Use 1 to {THINGS} objects, counting the parts of groups and every copy that differs")
    for key, item in out["objects"].items():
        alone(out, key, item)
    return out


def alone(flat, key, item):
    """Some things work with the ground, the wind or a picture around them and stand by themselves."""
    chain, where = flat["layout"].get(key), flat["paths"][key]
    if not chain:
        return
    person = item.get("person", {})
    from .schema import CITY
    for field, word in ((f, w) for f, w in (("drop", "drop" in item), ("splashes", "splashes" in item), ("place", item["shape"] == "place"),
                                          ("city", item["shape"]=="city" and bool(CITY.keys() & item.keys())),
                                          ("person.ground", "ground" in person), ("person.grasp", "grasp" in person)) if w):
        raise problem(f"{where}.{field}", "Put this in an object of its own, outside of groups and copies")
    from .dynamics import SHAPES
    turned = any(np.abs(link[0]-np.eye(3)).max() > 1e-9 if isinstance(link, tuple) else "rotation" in flat["groups"][link] or f"groups.{link}.rotation" in flat["tracks"] for link in chain)
    if item["shape"] in SHAPES[1:] and turned:
        raise problem(where, "Keep weather and water world aligned. Give the copies \"face\": false")


def frames(data, key, posed):
    """The turn and the shift of every copy of a thing, in the pose of one moment."""
    frame = WORLD
    for link in data.get("layout", {}).get(key, ()):
        frame = frame.then(Frame(*link) if isinstance(link,tuple) else Frame(*place(posed["groups"][link])))
    return frame.R,frame.T


def put(one, R, T):
    """A thing in its place in a group, or all of its copies as one swarm."""
    if len(R) > 1:
        from .swarm import Swarm
        return Swarm.of(one, R, T)
    move = lambda p: np.asarray(p) @ R[0].T+T[0]
    if "known" in vars(one):
        one.transform, one.position = R[0] @ one.transform, move(one.position)
        return one
    if hasattr(one, "joints"):
        one.joints = {k: move(v) for k, v in one.joints.items()}
    one.transform, one.position = R[0] @ one.transform, move(one.position)
    if hasattr(one,"joint_axes"):
        one.joint_axes = {k:R[0]@v for k,v in one.joint_axes.items()}
    if hasattr(one, "frames"):
        one.frames = {k: (f := R[0] @ v)/np.linalg.norm(f, axis=0) for k, v in one.frames.items()}
    if hasattr(one, "whole"):
        one.whole = move(one.whole)
    if getattr(one, "balance", None):
        margin = one.balance["support_margin_m"]
        one.balance = {**one.balance, "center_m": one.joints["center_of_mass"].round(6).tolist(),
                       "support_margin_m": margin and round(margin*float(np.linalg.norm(R[0], axis=0).min()), 5)}
    return one


def names(data):
    """Everything somebody can point at in a flat scene. A group with every part left out is nothing."""
    return [*data["objects"], *(g for g in data.get("groups", ()) if any(k.startswith(g+".") for k in data["objects"]))]


@lru_cache(maxsize=1024)
def spelled(name):
    """A name as a pattern. A word stands for all of its copies unless a number says which, so bay.light is also bay.3.light."""
    words = name.split(".")
    return re.compile(r"\.".join(re.escape(w)+("" if w.isdigit() or after.isdigit() else r"(\.\d+)*") for w, after in zip(words, [*words[1:], ""])))


def members(data, name):
    """All that a name stands for: one thing, or it and those of its copies that became things of their own."""
    return [k for k in names(data) if spelled(name).fullmatch(k)]


def under(name, known):
    """What a dotted name points at, and what is left of it: hero.head is the head of hero, bay.3.light a thing itself."""
    words = name.split(".")
    for n in range(len(words), 0, -1):
        key = ".".join(words[:n])
        if any(spelled(key).fullmatch(k) for k in known):
            return key, ".".join(words[n:])
    return "", name


class Track(list):
    """Keys with ways in them. Asked for a moment, it goes the way. As a list it holds enough of it to tell how far it reaches."""

    def __init__(self, keys, start, smooth, where, said):
        self.first = start if isinstance(keys[0][1], dict) else None
        self.keys = [[0, start], *keys] if self.first is not None else keys
        self.smooth, self.where, self.said, self.ends, self.met = smooth, where, said, {}, {}

    def end(self, i):
        if i not in self.ends:
            value = self.keys[i][1]
            before = self.end(i-1)[1] if i else 0.
            if not i and len(self.keys) > 1 and isinstance(way := self.keys[1][1], dict) and "along" in way and way.get("face", True):
                before = self.leg(1, self.keys[0][0])[1]                    # it looks down the path before it sets off
            self.ends[i] = self.leg(i, self.keys[i][0]) if isinstance(value, dict) else (np.asarray(value, float), before)
        return self.ends[i]

    def leg(self, i, t):
        (a, _), (b, way) = self.keys[i-1:i+1]
        (start, faced), f = self.end(i-1) if i > 1 else (np.asarray(self.keys[0][1], float), 0.), (t-a)/(b-a)
        if self.smooth:
            f = f*f*(3-2*f)
        if not isinstance(way, dict):
            return start*(1-f)+np.asarray(way, float)*f, faced
        around = way.get("around", way.get("follow"))
        centre, now = around, None
        if isinstance(around, str):
            if i not in self.met:
                self.met[i] = self.where(around, a)
            centre, now = self.met[i], self.where(around, t)
        check(way, start, f"$.tracks.{self.said}[{i-(self.keys[0][1] is self.first)}][1]")
        spot, turn = go(way, start, f, 1, centre, now)
        if not way.get("face", True) or "follow" in way:
            return spot, faced
        return spot, float(turn if "along" in way else faced+turn)

    def both(self, t):
        """The value at t, and the degrees the ways before it have turned what they carry."""
        i = bisect_left(self.keys, t, key=KEY_TIME)
        if i == len(self.keys):
            return self.end(i-1)
        return self.leg(i, t) if i and t < self.keys[i][0] else self.end(i)

    def at(self, t):
        return self.both(t)[0].tolist()

    def looks(self, i):
        """Moments that tell where the way to a key leads: 48, more when it goes round more than twice, and every corner of a path."""
        (a, _), (b, way) = self.keys[i-1:i+1]
        times = np.linspace(a, b, max(48, int(np.ceil(abs(way.get("turn", 0))/15)))+1)[1:]
        self.end(i)                                                        # says what is wrong with the way
        if "along" in way:
            far = path(way, self.end(i-1)[0])[1]
            f = (far[8:-1:8] if way.get("curve") else far[1:-1])/far[-1]
            times = np.union1d(times, a+(b-a)*(.5-np.sin(np.arcsin(1-2*f)/3) if self.smooth else f))
        return times

    def fill(self):
        times = [t for i, (b, v) in enumerate(self.keys) for t in (self.looks(i) if isinstance(v, dict) else [b])]
        self[:] = [[float(t), self.at(t)] for t in times]


def tracks(data, where):
    """Make tracks of the keys that go by a way."""
    out = {}
    for name, keys in data["tracks"].items():
        if any(isinstance(v, dict) for _, v in keys):
            *parts, field = data.get("split", {}).get(name) or name.split(".")
            start = data
            for word in parts:
                start = start.get(word, {})
            find = partial(where, on=start["on"]) if where and parts[0] in ("camera", "views") and "on" in start else where
            keys = Track(keys, start.get(field, start.get("position", [0, 0, 0]) if field == "to" else [0, 0, 0]), data.get("ease") == "smooth", find, data.get("said", {}).get(name, name))
        out[name] = keys
    return out


def went(shot, name, item, t, turn, posed):
    """How far a character has gone by itself, in metres from where it stands."""
    if item["shape"] == "person":
        from .locomotion import travelled
        opts = item.get("person", {})
        origin, facing, unit = travelled(opts, t)
        if "ground" in opts:
            from .movement import Footing
            ground = posed("objects", opts["ground"])
            at, scale = (item.get(k, d) for k, d in (("position", [0, 0, 0]), ("scale", 1)))
            footing = Footing((shot.meshes[opts["ground"]], np.asarray(ground.get("position", [0, 0, 0])), rotate(*ground.get("rotation", ()))*np.asarray(ground.get("scale", 1))),
                              at, turn, scale, facing, origin, unit)
            origin = origin+[0, 0, footing.root_height()]
        return np.asarray(origin)*unit
    mover = getattr(shot.meshes[name], "mover", None) if item["shape"] == "figure" else getattr(getattr(shot.sculptures.get(name), "bones", None), "mover", None)
    if not mover or not item.get("do"):
        return np.zeros(3)
    from .moves import steered
    do, way = steered(item["do"], item.get("pose"))
    _, gone, face = mover.at(do, t, shot.headings.get(name))
    return rotate(0, 0, face+(way or 0)) @ (gone*[1, 1, 0])


def standing(data, kind, key, t):
    """An object or a group as it is placed at a moment."""
    from .scene import sample
    thing, turn = dict(data[kind][key]), 0.
    for field in PLACED:
        keys = data.get("tracks", {}).get(f"{kind}.{key}.{field}")
        if keys is not None:
            if isinstance(keys, Track):
                thing[field], turn = keys.both(t)
            else:
                thing[field] = sample(keys, t, data.get("ease") == "smooth")
    if turn:
        thing["rotation"] = np.add(thing.get("rotation", (0, 0, 0)), (0, 0, turn))
    return thing


def carrier(shot, name):
    """What tells where the scene has a thing, or the first of its copies, at any time: its turn and size as a matrix, and its place."""
    data = shot.data; groups = [k for k in data.get("layout", {}).get(name, ()) if isinstance(k, str)]

    if shot.joined:
        tracks = shot.near(name)
        def at(t):
            frame = shot.sample(min(max(t,0.),data["duration"]),tracks).origin(name)
            return frame.R[0],frame.T[0]
        at.moves = bool(any(k.startswith(("objects.","groups.","lamps.")) for k in tracks) or name in shot.drops or "on" in data["objects"][name] or
                        any("on" in data["groups"][k] for k in groups))
        return at

    def at(t):
        t = min(max(t, 0.), data["duration"]); item = standing(data, "objects", name, t); R, T = frames(data, name, {"groups": {k: standing(data, "groups", k, t) for k in groups}})
        if name in shot.drops: item["position"] = shot.drops[name].state(t)[0]
        return R[0] @ (rotate(*item.get("rotation", ())).astype(float)*np.asarray(item.get("scale", 1.))), R[0] @ np.asarray(item.get("position", (0, 0, 0)), float)+T[0]
    at.moves = name in shot.drops or any(f"{kind}.{key}.{field}" in data.get("tracks", {}) for kind, key in (("objects", name), *(("groups", k) for k in groups)) for field in PLACED); return at


def whereabouts(shot, name, t, graph=None):
    """Where a thing of the scene is at a moment, for a camera or another thing that goes with it."""
    data, asking = shot.data, shot.asking
    if name in asking:
        raise problem("$.tracks", " follows ".join([*asking[asking.index(name):], name])+". Give one of them keys of its own")
    posed = lambda kind, key: standing(data, kind, key, t)

    def spots(name):
        """Where every copy of it is."""
        kind = "groups" if name in data.get("groups", {}) else "objects"
        item = posed(kind, name)
        if name in shot.drops:
            item["position"] = shot.drops[name].state(t)[0]
        if getattr(shot,"joined",False):
            frame = (graph or shot.sample(t,shot.near(name))).single(name,"")
            if item.get("shape")=="crowd":
                crowd = shot.crowds[name]
                start,_,_ = crowd.places(t,frame.R,frame.T,lambda k:shot.where(k,t))
                return start[:,crowd.present].mean(1)
            if kind=="groups" or item["shape"]=="person": return frame.T
            return frame.point(went(shot,name,item,t,rotate(*item.get("rotation",())),posed))
        at = np.asarray(item.get("position", (0, 0, 0)), float)
        R, T = frames(data, name, {"groups": {k: posed("groups", k) for k in data.get("layout", {}).get(name, ()) if isinstance(k, str)}})
        if kind == "objects":
            turn = rotate(*item.get("rotation", ()))
            if item["shape"] == "crowd":
                crowd = shot.crowds[name]
                start, _, _ = crowd.places(t, R @ (turn*item.get("scale", 1.)), R @ at+T, lambda k: shot.where(k,t))
                return start[:,crowd.present].mean(1)
            at = at+turn @ (went(shot, name, item, t, turn, posed)*np.asarray(item.get("scale", 1.)))
        return R @ at+T
    asking.append(name)
    try:
        return np.concatenate([spots(k) for k in members(data, name)]).mean(0)
    finally:
        asking.pop()


def reaches(data, key, pose):
    """The lowest and the highest place each copy of a laid out thing comes to over a scene, and the largest each of its sides gets."""
    names = [key, *(k for k in data["layout"][key] if isinstance(k, str))]
    times = {t for name, keys in data.get("tracks", {}).items() for t, _ in keys if any(name in (f"objects.{k}.{f}", f"groups.{k}.{f}") for k in names for f in PLACED)}
    low, high, size = np.inf, -np.inf, np.zeros(3)
    for t in sorted(times) or [0]:
        now = pose(data, t)
        item = now["objects"][key]
        R, T = frames(data, key, now)
        at = R @ np.asarray(item.get("position", (0, 0, 0)), float)+T
        low, high = np.minimum(low, at), np.maximum(high, at)
        size = np.maximum(size, np.linalg.norm(R @ (rotate(*item.get("rotation", ()))*np.asarray(item.get("scale", 1.))), axis=1).max(0))
    return low, high, size
