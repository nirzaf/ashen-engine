"""Where the lens looks. `focus: "auto"` keeps whoever matters sharp: the one who speaks, else the one who acts, else the
one the camera looks at. It glides from one to the next as a person would pull it, and the rest falls soft. A name in its
place, such as "hero" or "hero.left_hand", stays there. `part` finds a part of somebody by its name, for every camera."""
import math
import re

import numpy as np

from . import ways
from .schema import Problem

PEOPLE = ("person", "figure", "sculpture", "model", "place")
GLIDE, LEAD, STAY = .6, .2, .9                     # seconds a pull takes, how early it starts, and the least it rests
SOFT = .012                                       # how wide a far point of light spreads, as a share of the picture's height

# Parts of a body, the same words for a person, a figure, a sculpture and a model. For each the words a joint may carry, best
# first, and how far it reaches in metres on somebody 1.75 m tall. What stands in one bracket belongs together.
PARTS = {"head": ([("head",)], .155), "eyes": ([("eyes",), ("eye",)], .075), "chest": ([("chest",), ("spine",)], .31), "pelvis": ([("pelvis",), ("hips",)], .25),
         "hand": ([("palm",), ("hand",)], .138), "foot": ([("foot", "ankle", "heel", "toe")], .17)}
BODY = ("head", "eyes", "chest", "pelvis", "left_hand", "right_hand", "left_foot", "right_foot")


def split(name):
    """A name as (side, part), so left_hand is the hand on the left."""
    side, _, rest = name.partition("_")
    return (side, rest) if side in ("left", "right") else ("", name)


def plain(joint):
    """The side of a joint and the words in its name, whoever named it: mixamorig:LeftHand, hand.L and left_hand are one."""
    found = re.findall(r"[a-z]+|\d+", re.sub(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])", " ", joint.split(":")[-1]).lower())
    sides = {"left": "left", "l": "left", "right": "right", "r": "right"}
    return next((sides[w] for w in found if w in sides), ""), [w for w in found if w not in sides]


def part(joints, name):
    """The joints that make up a part of somebody: one of BODY, a limb with all of its joints, a single joint, or a thing in a place."""
    line = lambda k, dot=".": [k, *(q for i in range(1, len(joints)) if (q := f"{k}{dot}{i}") in joints)] if k else []
    if exact := name if name in joints else next((k for k in joints if k.split(":")[-1].lower() == name.lower()), None):
        return line(exact)
    if thing := next((k for k in (f"{name}.head", f"{name}.middle") if k in joints), None):
        return [thing]
    if name not in BODY:
        return []
    (side, word), known = split(name), [(k, *plain(k)) for k in joints]

    def called(word, side):
        """The plainest name with this word in it, and of a spine the uppermost."""
        fits = [(k, w) for k, s, w in known if s == side and word in w]
        up = lambda w: int(w[-1]) if w[-1].isdigit() else 0
        return min(fits, key=lambda q: -up(q[1]) if word == "spine" else len(q[1]), default=(None,))[0]
    for words in PARTS[word][0]:
        if own := [k for w in words for s in (("", "left", "right") if word == "eyes" else (side,)) if (k := called(w, s))]:
            return line(own[0]) if len(own) == 1 else own
    first = called({"hand": "arm", "foot": "leg"}.get(word, "body"), side) if word not in ("head", "eyes") else None
    limb = max(line(first), line(first, "_"), key=len)            # a figure and a sculpture have limbs, each a line of joints. A model made from one has them too, as left_arm_1
    if len(limb) < 2:
        return []
    spots = np.array([joints[k] for k in limb])
    if side:                                           # the last quarter of an arm or a leg
        left = np.cumsum(np.linalg.norm(np.diff(spots, axis=0), axis=1)[::-1])[::-1]
        return [k for k, far in zip(limb, [*left, 0]) if far <= left[0]/4]
    top = spot(joints)
    upside = spots[0][2] > spots[-1][2] if top is None else np.linalg.norm(spots[0]-top) < np.linalg.norm(spots[-1]-top)
    return [limb[-1 if (word == "chest") != upside else 0]]


def point(joints, name):
    """Where a part of somebody is, or None."""
    own = part(joints, name)
    return np.asarray(joints[name] if name in joints else np.mean([joints[k] for k in own], 0)) if own else None


def lacks(name, joints, word):
    """What to say when somebody has no such part."""
    own = [k[:-7] for k in joints if k.endswith(".middle")] or [*(k for k in BODY if part(joints, k)), *(k for k in joints if k not in BODY and not ((q := re.match(r"(.+)[._]\d+$", k)) and q[1] in joints))]
    return f"{name} has no {word}. "+("It has "+", ".join(own[:40]) if own else f"Nothing of it has a name. Use {name} alone")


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
            field = key[len(f"objects.{name}."):]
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


def keen(joints, eye):
    """The same, seen from somewhere: the eyes, unless the head is turned away."""
    head, eyes = spot(joints), joints.get("eyes")
    return head if head is None or eyes is None or np.linalg.norm(eyes-eye) > np.linalg.norm(head-eye) else np.asarray(eyes)


def places_of(name, item, instance, eye):
    """Everybody an object holds, each with their point. A place may hold several people."""
    joints = getattr(instance, "joints", None) or {}
    if item["shape"] == "place":
        return {f"{name}.{k[:-5]}": np.asarray(v) for k, v in joints.items() if k.endswith(".head")}
    head = keen(joints, eye)
    if head is None:
        from .scene import bounds
        lo, hi = bounds(instance)
        head = (lo+hi)/2
    return {name: head}


def sharp(shot, scene, camera, want, time, path="$.camera.focus"):
    """How far the lens is set, and how wide it opens, for a word in `focus`, which stands at `path`."""
    objects = dict(zip(shot.meshes, scene.objects))
    eye = np.asarray(camera.eye, float)
    ahead = np.asarray(camera.target, float)-eye
    ahead /= np.linalg.norm(ahead)
    deep = lambda p: float((np.asarray(p)-eye) @ ahead)
    if want != "auto":
        name, detail = ways.under(want, ways.names(shot.data))
        if not name:
            raise Problem(path, "Use metres, auto, false or a name: "+", ".join(shot.meshes))
        one = shot.found(scene, name)
        if detail:
            at = point(shot.joints(name, one, detail, path), detail)
        else:
            at = next(iter(places_of(name, shot.data["objects"].get(name, {"shape": "group"}), one, eye).values()), None)
            if at is None:
                from .scene import bounds
                at = np.mean(bounds(one), 0)
        near = deep(at)
        return (near, opened(camera, near)) if near > .02 else (None, 0)
    everybody = {k: p for name in shot.attention.people for k, p in places_of(name, shot.data["objects"][name], objects[name], eye).items()}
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
        mine = [v for k, v in seen.items() if who and (k == who or k.startswith(who+"."))] or list(seen.values())
        weight = np.array([math.exp(-(off/.35)**2)+1e-9 for _, off in mine])
        return float(np.array([v for v, _ in mine]) @ weight/weight.sum())
    who, before, left = shot.attention.at(time)
    near = 1/(of(who)*(1-left)+(of(before)*left if left else 0))
    return near, opened(camera, near, .55*SOFT if len(shot.attention.people) == 1 and shot.places else SOFT)      # a picture has little to lose


def opened(camera, near, soft=SOFT):
    """The aperture in millimetres that lets the far background fall equally soft at any scale."""
    return float(np.clip(soft*2*math.tan(math.radians(camera.fov/2))*near*1000, .05, 150))
