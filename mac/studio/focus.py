"""Where the lens looks. `focus: "auto"` keeps whoever matters sharp: the one who speaks, else the one who acts, else the
one the camera looks at. It glides from one to the next as a person would pull it, and the rest falls soft. A name in its
place, such as "hero" or "hero.left_hand", stays there."""
import math

import numpy as np

from .schema import Problem

PEOPLE = ("person", "figure", "sculpture", "model", "place")
GLIDE, LEAD, STAY = .6, .2, .9                     # seconds a pull takes, how early it starts, and the least it rests
SOFT = .012                                       # how wide a far point of light spreads, as a share of the picture's height


def busy(item, tracks, name, length):
    """When a character speaks (3), acts (2) or is on the way somewhere (1), as [from, to, weight]."""
    out, person = [], item.get("person", {})
    said = person.get("speech", [])
    for one, after in zip(said, [*said[1:], {"at": said[-1]["at"]+.3}] if said else []):
        if one["sound"] != "rest":
            out.append([one["at"], after["at"], 3])
    for hold in person.get("grasp", []):
        out.append([hold["start"]-.4, hold["end"], 2])
    for push in person.get("pushes", []):
        out.append([push["at"], push["at"]+1, 2])
    moves = item.get("do") or []
    for move in moves if isinstance(moves, list) else [moves]:
        q = move if isinstance(move, dict) else {"move": move}
        if q["move"] != "idle":
            out.append([q.get("from", 0), q.get("to", length), 1 if q["move"] in ("walk", "run", "sway", "look") else 2])
    if person.get("route") or person.get("motion", "idle") != "idle":
        out.append([0, length, 1])
    for key, keys in tracks.items():
        if key.startswith(f"objects.{name}."):
            field = key.split(".", 2)[2]
            weight = 3 if field in ("person.mouth", "shapes.jawOpen") else 2 if field.startswith(("person.", "pose.")) and not field.endswith(("blink", "gaze", "phase")) else 1 if field == "position" else 0
            for (a, x), (b, y) in zip(keys, keys[1:]):
                if weight and x != y:
                    out.append([a, b, weight])
    return out


class Attention:
    """Who a scene is about at every second, worked out once from what everybody does."""

    def __init__(self, data):
        self.people = [k for k, item in data["objects"].items() if item["shape"] in PEOPLE]
        length, tracks = data["duration"], data.get("tracks", {})
        grid = np.arange(0, length+.05, .05)
        weight = np.zeros((len(self.people), len(grid)))
        for row, name in zip(weight, self.people):
            for a, b, w in busy(data["objects"][name], tracks, name, length):
                row[(grid >= a-1e-6) & (grid <= b+.25)] = np.maximum(row[(grid >= a-1e-6) & (grid <= b+.25)], w)      # a breath between words is no pause
        self.turns, now, since = [(-9., None)], None, -9.
        for t, w in zip(grid, weight.T):
            if not len(w) or w.max() <= 0 or now is not None and w[self.people.index(now)] >= w.max() or t-since < STAY and since >= 0:
                continue
            best = np.flatnonzero(w == w.max())
            now, since = (self.people[best[0]], t) if len(best) == 1 else (None, t)            # when several do the same, the camera decides
            if now != self.turns[-1][1]:
                self.turns.append((float(t) if t > .3 else -9., now))

    def at(self, t):
        """Who, and who before with the share that is left of them."""
        k = max(i for i, (start, _) in enumerate(self.turns) if start-LEAD <= t)
        start, who = self.turns[k]
        u = np.clip((t-start+LEAD)/GLIDE, 0, 1)
        return who, self.turns[k-1][1] if k else None, 1-u*u*(3-2*u) if k else 0.


def spot(joints, end=""):
    """The point of somebody to keep sharp."""
    names = [k for k in joints if k.lower().endswith(end+"head") or k.lower().endswith("head") and end == ""]
    return np.asarray(joints[min(names, key=len)]) if names else None


def places_of(name, item, instance):
    """Everybody an object holds, each with their point. A place may hold several people."""
    joints = getattr(instance, "joints", None) or {}
    if item["shape"] == "place":
        return {f"{name}.{k[:-5]}": np.asarray(v) for k, v in joints.items() if k.endswith(".head")}
    head = spot(joints)
    if head is None:
        from .scene import bounds
        lo, hi = bounds(instance)
        head = (lo+hi)/2
    return {name: head}


def sharp(shot, scene, camera, want, time):
    """How far the lens is set, and how wide it opens, for a word in `focus`."""
    objects = dict(zip(shot.meshes, scene.objects))
    eye = np.asarray(camera.eye, float)
    ahead = np.asarray(camera.target, float)-eye
    ahead /= np.linalg.norm(ahead)
    deep = lambda p: float((np.asarray(p)-eye) @ ahead)
    if want != "auto":
        name, _, part = want.partition(".")
        if name not in objects:
            raise Problem("$.camera.focus", "Use metres, auto, or a name: "+", ".join(shot.meshes))
        joints = getattr(objects[name], "joints", None) or {}
        if part and part not in joints and f"{part}.head" not in joints:
            raise Problem("$.camera.focus", f"{name} has no {part}. Here: "+(", ".join(list(joints)[:24]) or "nothing by name"))
        point = joints.get(part, joints.get(f"{part}.head")) if part else next(iter(places_of(name, shot.data["objects"][name], objects[name]).values()), None)
        if point is None:
            from .scene import bounds
            point = np.mean(bounds(objects[name]), 0)
        near = deep(point)
        return (near, opened(camera, near)) if near > .02 else (None, 0)
    everybody = {k: p for name in shot.attention.people for k, p in places_of(name, shot.data["objects"][name], objects[name]).items()}
    wide = math.tan(math.radians(camera.fov/2))
    seen = {}
    for k, p in everybody.items():
        far = deep(p)
        if far > .05:
            off = np.linalg.norm(np.asarray(p)-eye-ahead*far)/far/wide
            if off < 2.1:
                seen[k] = (1/far, off)
    if not seen:
        return None, 0

    def of(who):
        mine = [v for k, v in seen.items() if who and k.split(".")[0] == who] or list(seen.values())
        weight = np.array([math.exp(-(off/.35)**2)+1e-9 for _, off in mine])
        return float(np.array([v for v, _ in mine]) @ weight/weight.sum())
    who, before, left = shot.attention.at(time)
    near = 1/(of(who)*(1-left)+(of(before)*left if left else 0))
    return near, opened(camera, near, .55*SOFT if len(shot.attention.people) == 1 and shot.places else SOFT)      # a picture has little to lose


def opened(camera, near, soft=SOFT):
    """The aperture in millimetres that lets the far background fall equally soft at any scale."""
    return float(np.clip(soft*2*math.tan(math.radians(camera.fov/2))*near*1000, .05, 150))
