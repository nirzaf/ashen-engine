"""Two programs in one world while both work. The link is a folder, so anything that can read and write a file can be the other end.

Each side writes only in a folder of its own and reads the one called ashen. One law: a side sends edits, Ashen sends how everything is.
A file is written beside itself and then put in place, so nobody reads half of one. Ashen's folder has world-3.glb, the whole world, and
  now.json  {"n": 41, "world": 3, "things": {"objects.crate": {"move": [x,y,z]}}, "seen": {"blender": 17}, "wrong": {}, "names": {}}
`things` has what is not as it is in that world. What is not listed is as it is there. A side writes a
  now.json  {"n": 18, "edits": {"objects.crate": {"move": [18, [x,y,z], 1780000001.4], "turn": [15, [x,y,z,w], 1780000000.3]}}, "world": 0}
`n` goes up with every change, and each edit starts with the `n` it was last made at. The third value is the time of that edit in
Unix seconds. Keep it when sending the edit again. Without it the file time counts. Things go by the name their node has in its extras as
"ashen", and one the side made itself by the name of its node. Places are those of glTF: metres, Y up, each inside its parent. A camera
also has "fov", a lamp "power" and "hue", and "materials.red" has "color", "rough" and "metal", numbers as in the file.
An edit stays listed until `seen` has its `n`. Until then it is newer than what Ashen says of that field. All else is set to what Ashen says.
When more than places changed, a side writes the whole world as world-1.glb, world-2.glb and so on in its folder and gives the number as `world`,
with a new `n`. Only what was added, taken away or given another shape counts of it, as places come as edits. It stays on that one until Ashen's
`world` goes up. Then, once all it had said by that time is seen, it opens that, makes the edits not seen yet once more there and says `world` 0 again. "wrong" has what Ashen could not take, and why.
"names" says for each side what the things it made are called in Ashen's worlds, so an edit of one can go on under that name.
"off": true says goodbye. "at" and "eye" say which moment it looks at and from where.
A side that can only save a whole file just writes world-1.glb, world-2.glb and so on, or .usdz or .usdc, and no now.json. What changed last counts."""
from contextlib import contextmanager
from copy import deepcopy
from itertools import groupby
import json
import os
from pathlib import Path
import re
import shlex
import shutil
from time import monotonic, sleep, time

import numpy as np
from scipy.spatial.transform import Rotation

from . import glb, home, into, ways
from .found import Broken
from .render import ROOT, TAKES
from .schema import Problem
from .shared import alone, local, put, read, slug

LINKS = TAKES/"links"
ENDS = (".glb", ".usdz", ".usdc", ".usda", ".usd")          # what a side may write a whole world as
OURS = "ashen"
SIDES = {"Blender": (ROOT/"connect"/"blender"/"ashen.py", "In Blender install the add-on {side} (Edit > Preferences > Add-ons > Install from Disk), open the sidebar of the 3D view with N, choose Ashen and link this folder"),
         "Godot": (ROOT/"connect"/"godot"/"ashen.gd", "In Godot copy {side} into the project, put it on an empty Node3D, set Folder to this folder"),
         "Unity": (ROOT/"connect"/"unity"/"Ashen.cs", "In Unity install com.unity.cloud.gltfast, copy {side} into Assets, put it on an empty GameObject and set Folder to this folder"),
         "Unreal": (ROOT/"connect"/"unreal"/"ashen.py", "In Unreal Editor 5 enable Python Editor Script, Interchange, glTF Exporter and Procedural Mesh Component, copy {side} into Content/Python and run import ashen; link = ashen.link(r\"PATH\") in Python with this folder for PATH")}


PLACED = {"objects": ("position", "rotation", "scale"), "lamps": ("position", "aim", "power", "color"), "materials": ("color", "roughness", "metallic"), "views": ("eye", "target", "fov", "roll"), "camera": ("eye", "target", "fov", "roll")}      # what an edit can say
POSE = {"objects": ways.PLACED, "lamps": ("position", "aim", "to"), "camera": ("eye", "target", "roll"), "views": ("eye", "target", "roll")}

SUN = "time", "sun", "direction", "power", "color"            # what an edit of the sun can change


def Shot_(data):
    from .scene import Shot
    return Shot(data, defer=True)


def differs(a, b):
    """What makes `b` out of `a`, where None takes something away. Nothing at all is an empty one."""
    return {k: None if k not in b else differs(a[k], b[k]) if isinstance(a.get(k), dict) and isinstance(b[k], dict) else b[k] for k in {**a, **b} if k not in a or k not in b or a[k] != b[k]}


def patched(a, change):
    if not isinstance(change, dict): return deepcopy(change)
    out = dict(a) if isinstance(a, dict) else {}
    for k, v in change.items():
        if v is None: out.pop(k, None)
        else: out[k] = patched(out.get(k), v)
    return out


def unplaced(change, own):
    """What a whole world says beyond where things are. Those come as edits, and a file is always a little older. `own` is the scene it left as."""
    out = deepcopy(change); tracks = [*(change.get("tracks") or {})]
    if isinstance(out.get("light"), dict) and not {f"light.{k}" for k in SUN} & {*tracks, *(own.get("tracks") or {})}: out["light"] = {k: v for k, v in out["light"].items() if k not in SUN}

    def bare(q, path):
        if not isinstance(q, dict) or any(t.startswith(path+".") for t in tracks): return q
        kind = path.partition(".")[0]; words = PLACED[kind]
        if "on" in q and q["on"] is None: words = set(words).difference(POSE[kind])  # now in world coordinates
        return {k: v for k, w in q.items() if (k not in words or k == "scale" and "size" in q) and (v := some(w, path) if k == "objects" and isinstance(w, dict) else w) != {}}      # letters that became a model have their size in the scale

    def some(rows, path, there=None): return {n: v for n, q in rows.items() if (v := bare(q, f"{path}.{n}") if there is None or n in there else q) != {} or q == {}}
    if isinstance(out.get("camera"), dict): out["camera"] = bare(out["camera"], "camera")
    for kind in ("objects", "lamps", "views", "materials"):
        if isinstance(out.get(kind), dict): out[kind] = some(out[kind], kind, own.get(kind) or {})
    return {k: v for k, v in out.items() if v != {}}


def without(change, known, now):
    """A change without what is no longer there. What somebody took away stays away, even when another side still had it."""
    def rest(q, was, here):
        out = {}
        for n, v in q.items():
            if n in was and n not in here: continue
            a, b = ((w.get(n) or {}).get("objects") or {} for w in (was, here))
            if isinstance(v, dict) and isinstance(v.get("objects"), dict) and a: v = {**v, "objects": rest(v["objects"], a, b)}; v = v if v["objects"] else {k: w for k, w in v.items() if k != "objects"}
            if v != {} or q[n] == {}: out[n] = v
        return out

    def there(data, track):
        kind, *way = track.split(".")[:-1]; here = data.get(kind) or {}
        for k, n in enumerate(way):
            if n not in here: return False
            here = (here[n].get("objects") or {}) if k < len(way)-1 else here
        return True
    out = {k: rest(q, known.get(k) or {}, now.get(k) or {}) if k in ("objects", "lamps", "views") and isinstance(q, dict) else {t: v for t, v in q.items() if there(now, t) or not there(known, t)} if k == "tracks" and isinstance(q, dict) else q for k, q in change.items()}
    return {k: v for k, v in out.items() if v != {}}


def shifted(stage, things):
    """A stage with some of its things somewhere else, whatever way they go from there."""
    of = {}; [of.setdefault((n.more or {}).get(home.WORD), i) for i, n in enumerate(stage.nodes)]; [of.setdefault(n.name, i) for i, n in enumerate(stage.nodes)]; looks = {q.name: k for k, q in enumerate(stage.looks)}; [looks.setdefault(re.sub(r"\.\d{3}$", "", q.name), k) for k, q in enumerate(stage.looks)]

    def new(node, what, was, now, by=np.add):
        hit = False
        for c in stage.clips:
            for k, (n, w, t, v) in enumerate(c.tracks):
                if n == node and w == what:
                    v = np.asarray(v, float)
                    if by == "turn": v = (Rotation.from_quat(now)*Rotation.from_quat(v[0]).inv()*Rotation.from_quat(v)).as_quat()
                    else:
                        scale = np.divide(now, v[0], out=np.ones_like(v[0]), where=v[0] != 0) if by == "times" else 1.
                        v = now+(v-v[0])*scale
                    c.tracks[k] = (n, w, t, v.astype("f4")); hit = True
        return hit
    for name, q in things.items():
        if name.startswith("materials."):
            k = looks.get(name.partition(".")[2])
            if k is None: continue
            look = stage.looks[k]
            if "color" in q: look.color = (*map(float, q["color"][:3]), look.color[3]); new(k, "color", None, look.color)
            for w in ("rough", "metal"):
                if w in q: v = float(np.ravel(q[w])[0]); new(k, w, None, v); setattr(look, w, v)
            continue
        i = of.get(name)
        if i is None: continue
        n = stage.nodes[i]
        for w, wide in (("move", 3), ("turn", 4), ("size", 3)):
            v = np.asarray(q.get(w, ()), float)
            if v.shape != (wide,) or not np.isfinite(v).all(): continue
            if w == "turn": v = v/max(np.linalg.norm(v), 1e-9)
            new(i, w, getattr(n, w), v, {"turn": "turn", "size": "times"}.get(w, np.add)); setattr(n, w, tuple(v))
        if n.eye and "fov" in q: v = float(np.ravel(q["fov"])[0]); new(i, "fov", None, v); n.eye = {**n.eye, "fov": v}
        if n.lamp and "power" in q: v = float(np.ravel(q["power"])[0]); new(i, "power", None, v, "times"); n.lamp = {**n.lamp, "power": v}
        if n.lamp and "hue" in q: new(i, "hue", None, q["hue"][:3]); n.lamp = {**n.lamp, "color": tuple(map(float, q["hue"][:3]))}
    return stage


def bent(was, now):
    """Whether an amount that changes in time got another course. Its new beginning alone does not tell it: it may have begun at nothing, or run into its limit."""
    old, new = (q.get("tracks") or {} for q in (was, now)); return any(old.get(k) != new.get(k) for k in {*old, *new} if k.rsplit(".", 1)[-1] in ("power", "scale", "roughness", "metallic"))


def mounted(change, data):
    """A local edit cannot move baked parents or the other copies of a node."""
    moved = set()
    def walk(kind, path, q):
        if not isinstance(q, dict): return
        if any(k in q for k in POSE[kind]): moved.add(path)
        for k, v in (q.get("objects") or {}).items(): walk(kind, path+"."+k, v)
    walk("camera", "camera", change.get("camera"))
    for kind in ("objects", "lamps", "views"):
        for k, v in (change.get(kind) or {}).items(): walk(kind, kind+"."+k, v)
    for name in change.get("tracks") or {}:
        path, _, field = name.rpartition(".")
        if field in POSE.get(name.partition(".")[0], ()): moved.add(path)
    if not moved: return False
    # A reference can be to a part, a numbered copy or a joint. Each group above it moves it too.
    hosts = {p.partition(".")[2] for p in moved if p.startswith(("objects.", "lamps."))}
    def used(path, q):
        if q.keys() & {"on", "pivot", "copies"} and any(k == path or k.startswith(path+".") or path.startswith(k+".") for k in moved): return True
        if "on" in q:
            name = re.sub(r"\.\d+(?=\.|$)", "", q["on"])
            if any(name == k or name.startswith(k+".") for k in hosts): return True
        return any(used(path+"."+k, v) for k, v in q.get("objects", {}).items()) or any(used(path, v) for v in q.get("except", {}).values() if isinstance(v, dict))
    return used("camera", data["camera"]) or any(used(kind+"."+k, q) for kind in ("objects", "lamps", "views", "volumes") for k, q in data.get(kind, {}).items())


class Link:
    def __init__(self, name):
        self.name = name; self.folder = local(LINKS/name); self.own = local(self.folder/OURS); self.file = self.own/"link.json"; self.read_, self.quick_ = {}, {}
        self.state = read(self.file) or {"scene": None, "world": 0, "base": None, "taken": {}, "last": {}, "wrong": {}, "loose": None, "n": 0}; self.said = self.kept = None; self.fresh = False

    def keep(self):
        """What the link knows, and the scene as somebody may open it."""
        now, text = json.dumps(self.state), json.dumps(self.state["scene"], indent=1)+"\n"
        if now != self.kept: put(self.file, now); self.kept = now
        if text != self.said: put(self.folder/"scene.json", text); self.said = text

    def again(self):
        """Another run may have gone on with it meanwhile."""
        self.state = read(self.file) or self.state; self.kept = json.dumps(self.state)

    def things(self):
        """What is not as it is in the world the others have."""
        base, now = (home.values(self.state[k]) for k in ("base", "scene")); out = {k: {w: v for w, v in q.items() if w not in base[k] or np.abs(np.subtract(v, base[k][w])).max() > 1e-6} for k, q in now.items() if k in base and q != base[k]}
        return {k: v for k, v in out.items() if v}

    def names(self, side):
        """What the things a side made are called in our worlds."""
        here = self.state["scene"].get("objects") or {}; rows = [(*k.split(" ", 1), v) for k, v in side.get("had", {}).items()]
        return {node: ("groups." if kind == "thing" and "objects" in (here.get(v) or {}) else home.KINDS[kind]+".")+v for kind, node, v in rows if kind in home.KINDS}

    def tell(self, **more):
        """Say how everything is now."""
        self.state["n"] += 1; put(self.own/"now.json", json.dumps({"n": self.state["n"], "world": self.state["world"], "seen": {k: v["n"] for k, v in self.state["taken"].items()}, "things": self.things(), "wrong": self.state["wrong"], "names": {k: self.names(q) for k, q in self.state["last"].items()}, "duration": self.state["scene"]["duration"], **self.state.get("shown", {}), **more}))

    def build(self):
        """The whole world anew, for all who are on an older one."""
        from .export import Out, radiance
        out = Out(None); out.scene(self.state["scene"], self.name); k = self.state["world"]+1; self.own.mkdir(parents=True, exist_ok=True); file = self.own/f"world-{k}.glb"; new = file.with_suffix(".new"); glb.write(out.stage, new)
        if out.stage.sky is not None: radiance(out.stage.sky, self.own/f"world-{k}.hdr")
        new.replace(file); self.state.update(world=k, loose=None, base=deepcopy(self.state["scene"])); self.left = out.left
        for old in self.own.glob("world-*.*"):               # somebody may still be opening the one before
            if (m := re.fullmatch(r"world-(\d+)\.(glb|hdr)", old.name)) and int(m[1]) < k-1: old.unlink(missing_ok=True)

    def others(self):
        """What each other side says, or only shows by the files it writes."""
        out, published = {}, {}
        for p in self.folder.iterdir() if self.folder.is_dir() else ():
            if not p.is_dir() or p.is_symlink() or p.name == OURS or p.name[0] == ".": continue
            try:
                with (p/"now.json").open() as stream:
                    q = json.load(stream); published[p.name] = os.fstat(stream.fileno()).st_mtime_ns
            except (OSError, ValueError): q = {}
            files = {int(m[1]): f for f in p.iterdir() if (m := re.fullmatch(r"world-(\d{1,9})(\.\w+)", f.name)) and m[2].lower() in ENDS and f.is_file() and not f.is_symlink()}; speaks = isinstance(q, dict) and bool(q)
            if not speaks:
                files = {k: f for k, f in files.items() if time()-f.stat().st_mtime > .5}      # one that is still being written waits
                if not files: continue
                q = {"n": 0, "world": max(files)}
                published[p.name] = files[q["world"]].stat().st_mtime_ns
            whole = lambda q, k: q[k] if isinstance(q.get(k), int) and not isinstance(q[k], bool) else 0
            out[p.name] = {**{k: q[k] for k in ("at", "eye") if k in q}, "n": whole(q, "n"), "world": whole(q, "world"), "published": published[p.name]/1e9, "edits": {str(k): {str(w): e for w, e in v.items() if isinstance(e, list) and len(e) in (2, 3) and isinstance(e[0], int)} for k, v in q["edits"].items() if isinstance(v, dict)} if isinstance(q.get("edits"), dict) else {}, "file": files.get(whole(q, "world")), "speaks": speaks, "off": q.get("off") is True}
        return {k: out[k] for k in sorted(out, key=lambda k: (published[k], k))}

    def set(self, data):
        """What somebody changed on this side."""
        from .agent import digest
        from .scene import Shot
        Shot(data, defer=True); old = self.state["scene"]; self.state["scene"] = data
        if old is None: self.build(); self.tell(); return ["a new world"]
        if digest(old) == digest(data): return []
        light = self.lightly(differs(old, data), old)
        if light and self.state["loose"]: was, now, base = (home.values(q) for q in (old, data, self.state["base"])); light = all(k in base for k in now if now[k] != was.get(k))
        if not light: self.build()
        self.tell(); return ["places and looks" if light else "the world"]

    def lightly(self, change, data):
        """Whether a change only moves, turns, resizes or tints what is there."""
        def placed(kind, q): return isinstance(q, dict) and all(k in PLACED[kind] or k == "objects" and isinstance(v, dict) and all(name in ((data.get("objects") or {}).keys() | names) and placed("objects", w) for name, w in v.items()) for k, v in q.items())
        names = set(re.findall(r'"([\w-]+)":', json.dumps(data.get("objects", {})))); tracked = {k.rsplit(".", 1)[0] for k in data.get("tracks", {})}
        for k, v in change.items():
            if k == "camera":
                if "camera" in tracked or not isinstance(v, dict) or v.keys()-{*PLACED["camera"]}: return False
            elif k in ("objects", "lamps", "materials"):
                if not isinstance(v, dict) or any(q is None or n not in data.get(k, {}) or f"{k}.{n}" in tracked or not placed(k, q) for n, q in v.items()): return False
                if k == "lamps" and any("aim" in q and ("aim" in data[k][n]) != (q["aim"] is not None) for n, q in v.items()): return False
            else: return False
        return not mounted(change, data)

    def stage(self, file):
        """A world from a file, as a stage to change."""
        key = str(file), file.stat().st_mtime_ns
        if key not in self.read_:
            while len(self.read_) > 2: self.read_.pop(next(iter(self.read_)))
            self.read_[key] = into.read(file)
        s = self.read_[key]; new = glb.Stage(); vars(new).update(vars(s)); new.nodes, new.looks = [deepcopy(n) for n in s.nodes], [glb.replace(q) for q in s.looks]; new.clips = [glb.replace(c, tracks=list(c.tracks)) for c in s.clips]; return new

    def back(self, stage, side, quick=False):
        """A stage beside the scene it left as. What a side made goes by one name, whatever others call theirs."""
        had = (self.state["last"].get(side) or {}).get("had", {}); return home.Back(stage, f"{self.name}-{side}", quick, had, {n for kind in ("objects", "lamps", "views", "materials") for n in self.state["scene"].get(kind) or {}}-set(had.values()))

    def places(self, file, things, side):
        """A world with some things elsewhere, as a scene. Only places, light and colors count here, so two of these differ in nothing else."""
        key = str(file), file.stat().st_mtime_ns, side, json.dumps(things, sort_keys=True)
        if key not in self.quick_:
            while len(self.quick_) > 5: self.quick_.pop(next(iter(self.quick_)))
            b = self.back(shifted(self.stage(file), things), side, True); self.quick_[key] = b.compare(), b
        return self.quick_[key]

    def take(self):
        """What the other sides changed since. Gives what to say of it."""
        said, pending = [], []; sides = self.others(); last = self.state["last"]; there = None
        for side, q in sides.items():
            seen = self.state["taken"].get(side) or {"n": 0, "world": 0}; fresh = q["world"] not in (0, seen["world"])
            if fresh and q["file"] is None or not fresh and (q["n"], q["world"]) == (seen["n"], seen["world"]): continue
            since = seen["n"] if q["n"] >= seen["n"] else 0; self.state["taken"][side] = {"n": q["n"], "world": q["world"]}; self.fresh = True; self.state["shown"] = {**self.state.get("shown", {}), **{k: q[k] for k in ("at", "eye") if k in q}}
            if fresh or not q["world"]: self.state["wrong"].pop(side, None)
            if not q["world"]: last.pop(side, None)
            if fresh: pending.append((q["published"], side, False, None, None, None))
            if fresh and q["edits"]:
                if there is None: there = home.values(self.state["scene"])
            for key, fields in q["edits"].items():
                for word, e in fields.items():
                    if e[0] <= since: continue
                    at = e[2] if len(e) == 3 and type(e[2]) in (int, float) and 0 < e[2] < float("inf") else q["published"]
                    if fresh and key not in there: at = max(at, q["published"])
                    pending.append((at, side, True, key, word, e[1]))
        # What goes by the other program's own name must wait for its world. Apply consecutive edits from one side together.
        pending.sort(key=lambda e: (e[0], sides[e[1]]["published"], e[1], e[2]))
        for (side, edits), rows in groupby(pending, lambda e: e[1:3]):
            q = sides[side]
            try: some = self.edited(side, q, rows) if edits else self.whole(side, q)
            except (Problem, Broken, KeyError, TypeError, ValueError, IndexError, OSError) as exc:
                why = f"{exc.path}: {exc}" if isinstance(exc, Problem) else str(exc) or type(exc).__name__; some = {"wrong": why}
                if not edits: self.state["wrong"][side] = {"world": q["world"], "why": why}
            if some: said.append({"side": side, **some})
        loose = self.state["loose"]
        if loose and any([side, q["world"]] != loose for side, q in sides.items() if not q["off"]): self.build(); self.fresh = True
        return said

    def whole(self, side, q):
        """A world somebody wrote: what is in it that was not, and the other way round."""
        from .agent import digest
        last = self.state["last"].get(side) or {}; b = self.back(self.stage(q["file"]), side); data = b.compare()
        if b.foreign: raise Problem("file", "This world does not say which thing is which. Keep the custom properties when you save it, called extras in glTF")
        of = digest(b.said["scene"]); known = last["scene"] if last.get("of") == of else b.said["scene"]; change = differs(known, data)
        if q["speaks"]: change = unplaced(change, b.said["scene"])
        was = self.state["scene"]; out = self.accept(change, known, b); self.state["last"][side] = {"of": of, "scene": data, "had": b.had, "own": {}}
        delta = differs(was, self.state["scene"])
        if mounted(delta, was): self.build()
        elif self.state["loose"] and self.state["loose"][0] == side or not self.lightly(delta, was): self.state["loose"] = [side, q["world"]]
        return out

    def edited(self, side, q, rows):
        """What somebody moved or tinted. It counts from how everything is now, whatever that side knew of it."""
        before = self.state["scene"]; there = home.values(before); ours, own, out = {}, {}, []
        times = self.state.setdefault("times", {}); changed = {}
        for at, _, _, key, word, value in rows:
            if key in there:
                field = key+"."+word
                if at < times.get(field, 0): continue
                changed[field] = at
            (ours if key in there else own).setdefault(key, {})[word] = value
        if ours: file = self.own/f"world-{self.state['world']}.glb"; things = self.things(); was, _ = self.places(file, things, side); data, b = self.places(file, patched(things, ours), side); out.append(self.accept(differs(was, data), was, b))
        last = self.state["last"].get(side)
        if own and last and q["file"]:
            new = patched(last["own"], own); was, _ = self.places(q["file"], last["own"], side); data, b = self.places(q["file"], new, side); last["own"] = new; last["scene"] = patched(last["scene"], differs(was, data)); out.append(self.accept(differs(was, data), was, b))
        times.update(changed)
        if bent(before, self.state["scene"]) or mounted(differs(before, self.state["scene"]), before): self.build(); self.fresh = True
        out = [q for q in out if q]; return {k: [v for q in out for v in q.get(k, ())] for k in ("changed", "notes") if any(k in q for q in out)}

    def accept(self, change, known, b):
        change = without(change, known, self.state["scene"])
        if not change: return None
        new = patched(self.state["scene"], change); Shot_(new); self.state["scene"] = new
        names = {n for kind in ("objects", "lamps", "views", "materials") for n in (change.get(kind) or {})}|{t.split(".")[1] for t in change.get("tracks") or {}}|({"sun"} if "light" in change else set()); every, notes = b.changed, b.notes
        return {"changed": [c for c in every if any(re.search(rf"(?<![\w-]){re.escape(n)}(?![\w-])", c) for n in names) or "camera" in change and "camera" in c] or every or [f"{n} is back as it was" for n in sorted(names)], **({"notes": notes} if notes else {})}

    def draw(self):
        """Ashen's picture of the world, from where the other side looks at it if it says so."""
        from .render import glimpses
        from .scene import Shot
        data, shown = self.state["scene"], self.state.get("shown", {}); at = float(np.clip(shown.get("at", 0) or 0, 0, data["duration"])); eye = shown.get("eye")
        if isinstance(eye, dict) and {"move", "turn", "fov"} <= eye.keys():
            M = glb.TURN.T @ Rotation.from_quat(eye["turn"]).as_matrix(); spot = np.asarray(eye["move"], float) @ glb.TURN; to = spot-M[:, 2]*5; back, right = M[:, 2], M[:, 0]; level = np.cross((0, 0, 1.) if abs(back[2]) < .999 else (0, 1., 0), back); level = level/np.linalg.norm(level); roll = np.degrees(np.arctan2(-right @ np.cross(back, level), right @ level))
            data = {**data, "camera": {"eye": home.rounded(spot), "target": home.rounded(to), "roll": round(float(roll), 3), "fov": round(float(np.clip(np.degrees(np.ravel(eye["fov"])[0]), 3, 140)), 3)}, "tracks": {k: v for k, v in data.get("tracks", {}).items() if not k.startswith("camera.")}}; data.pop("cuts", None); data = data if data["tracks"] else {k: v for k, v in data.items() if k != "tracks"}
        shot = Shot(data); picture = next(iter(glimpses([(shot, dict(size="draft", at=at))]))).convert("RGB"); put(self.own/"look.png", picture); return self.own/"look.png"


@contextmanager
def opened(base, source, new):
    """Keep a separate link for each source, even when two files have the same name."""
    from .agent import digest
    name, k = base, 1
    while True:
        with alone(LINKS/name):
            q = Link(name)
            # Compare the last input. The scene itself may have edits from the other side.
            old = q.state.get("source")
            if source is None or old == source or old is None and (q.state["scene"] is None or digest(q.state.get("given")) == digest(new)):
                if source is not None: q.state["source"] = source
                yield q
                return
        k += 1
        name = f"{base}-{k}"


def link(what, change=None, wait=None, live=False, way="cli", say=lambda q: print(json.dumps(q), flush=True)):
    """Start a link with a scene, or go on with one: take in what others changed, and send what is new here."""
    from .agent import decode, digest, load, merge, own_pictures, save
    if way != "cli" and isinstance(what, dict): own_pictures(what, None)
    begun = monotonic(); local(LINKS/"any"); LINKS.mkdir(parents=True, exist_ok=True); told = []; path = Path(what).expanduser() if isinstance(what, str) else None; here = isinstance(what, str) and re.fullmatch(r"[\w-]+", what) and (LINKS/what/OURS/"link.json").is_file()
    base = what if here else slug(path.stem, "world") if path is not None else "world"; source = new = None
    if not here:
        file = path is not None and path.suffix == ".json" and way == "cli" and path.is_file()
        new = decode(path.read_bytes()) if file else load(what)
        source = str(path.resolve()) if file else what if path is not None else digest(new)
    with opened(base, source, new) as q:
        name = q.name; fresh = q.state["scene"] is None; upto = q.state.get("answered", 0)
        if new is not None: digest(new) != digest(q.state.get("given") or {}) and told.append({"side": OURS, "changed": q.set(patched(q.state["scene"], differs(q.state["given"], new)) if not fresh else new)}); q.state["given"] = new

        def step():
            """Take in what is new, and give all that came since this run last looked, whichever run took it in."""
            nonlocal upto
            q.fresh = False; said = q.take()
            for m in said: q.state["came"] = q.state.get("came", 0)+1; q.state["log"] = [*q.state.get("log", ()), [q.state["came"], m]][-20:]
            if said or q.fresh: q.tell()
            q.keep(); more = [m for k, m in q.state.get("log", ()) if k > upto]; upto = q.state.get("came", 0); return more
        told += step()
        if change:
            new = merge(q.state["scene"], change)
            if way != "cli": own_pictures(new, q.state["scene"])
            told.append({"side": OURS, "changed": q.set(new)})
        look = q.draw(); q.tell(look=round(time(), 3)); q.keep(); shown, drawn = q.state.get("shown"), q.state["n"]
    while (live or wait and monotonic()-begun < wait) and (live or not any(t["side"] != OURS for t in told)):
        sleep(.15)
        with alone(LINKS/name):
            q.again(); more = step()
            if more or q.state.get("shown") != shown or q.state["n"] != drawn:
                try: q.draw(); q.tell(look=round(time(), 3)); q.keep()
                except (Problem, Broken) as exc: more.append({"side": OURS, "wrong": str(exc)})
                shown, drawn = q.state.get("shown"), q.state["n"]
        told += more
        if live: [say(m) for m in more]; told = told[-20:]
        if live and (q.folder/"stop").exists(): (q.folder/"stop").unlink(missing_ok=True); break
    if not live:
        with alone(LINKS/name): q.again(); q.state["answered"] = upto; q.keep()
    scene = save(q.state["scene"]); file = q.folder/"scene.json"; there = sorted(k for k, v in q.others().items() if not v["off"])
    ask = (lambda **p: {"tool": "ashen_link", "arguments": {"link": name, **p}}) if way == "mcp" else (lambda **p: {"action": "link", "link": name, **p}) if way == "call" else (lambda **p: " ".join([f"./run.sh agent link {name}", *(f"--{k}" if v is True else f"--{k} {shlex.quote(v if isinstance(v, str) else json.dumps(v))}" for k, v in p.items())]))
    key, item = next(iter(q.state["scene"]["objects"].items()))
    x, y, z = item.get("position", [0, 0, 0])
    return {"link": name, "folder": str(q.folder), "step": "linked" if there else "1 of 2: connect the other program", "do": "Look at the picture. `changed` has what came from each side since the last time. Send changes with `change`, and `next` waits for theirs." if there else "Connect the other program to `folder`. `sides` says how for each one there is a side for. For any other, write one after `protocol`: it is a folder with files. Then run `next`, which answers when something changed there.",
            "look": str(look), "changed": told, "scene": scene, "file": str(file), "sides": there or {k: say_.format(side=p) for k, (p, say_) in SIDES.items()}, **({} if there else {"protocol": __doc__.partition("\n\n")[2]}), "change": ask(set={"objects": {key: {"position": [x+1 if x <= 0 else x-1, y, z]}}}), "next": ask(wait=60), **({"keep": f"./run.sh agent link {name} --live"} if way == "cli" else {}), "ready": bool(there), **({"left_behind": q.left} if getattr(q, "left", None) else {})}
