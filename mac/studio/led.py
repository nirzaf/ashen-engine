"""A measured person moved by weight.py. The skeleton of body.py is there first. What nobody holds, seats or walks with goes over to the pose of a phrase."""

import numpy as np
from scipy.spatial.transform import Rotation

from . import doing, weight
from .doing import align
from .body import SIDE, close, frame, goals
from .sculpt import rotate
from .steps import ease, spin

DOWN, I = np.array([0., 0., -1.]), np.eye(3)
BACK = dict(pelvis="pelvis", spine_01="low_back", spine_02="back", spine_03="chest", neck_01="neck", head="head")


def part(R, much):
    return Rotation.from_rotvec(much*Rotation.from_matrix(R).as_rotvec()).as_matrix()


def sizes(b):
    """The lengths of a measured body, as weight.py takes them."""
    j, who = b.joints, b.who; far = lambda a, b: np.linalg.norm(j[a+"_l"]-j[b+"_l"]); size = who["height"]*.01
    fat, child = np.clip([(who["bmi"]-22)/18, (13-who["age"])/11], 0, 1); hip, top, foot, ball, chest = j["thigh_l"], j["neck_01"], j["foot_l"], j["ball_l"], j["upperarm_l"]
    return doing.measures(size, sex="man" if who["sex"] > .5 else "woman", hips=2*hip[0], wide=hip[0]*.35+(.05+.023*fat+.021*child)*size, out=6., thigh=far("thigh", "calf"), shin=far("calf", "foot"), ankle=foot[2],
        ball=foot[1]-ball[1], heel=.036*size, toe=foot[1]-ball[1]+.04*size, neck=np.linalg.norm(j["head"]-top), arm=far("upperarm", "lowerarm"), forearm=far("lowerarm", "hand"), collar=chest[0], drop=top[2]-chest[2], **doing.back(hip[2], top[2]))


def moment(b, plays, t, seed):
    """The pose of weight.py for a measured body, seen from where it stands and faces. `home` says how far a dance has taken it."""
    if not hasattr(b, "sizes"): b.sizes = sizes(b)
    return seen(doing.moment(b.sizes, plays, t, seed))


def seen(q):
    """A pose from where it stands and faces."""
    x, y, h = q["home"]; F = spin([0, 0, -h]); return dict(q, at=dict(zip(weight.PARTS, (q["place"]-[x, y, 0]) @ F.T)), turn=dict(zip(weight.PARTS, F @ q["frame"])), home=(np.array([x, y]), h))


def many(b, word, seed, u, seat):
    """The pose at u of one round of a word that goes on for ever, for somebody who may have a seat at this height and as far behind, in metres."""
    if not hasattr(b, "sizes"): b.sizes = sizes(b)
    long, _, phrases = doing.rounds(word, seed, seat and [float(q/leg(b)) for q in seat]); return seen(doing.seen(doing.laid(b.sizes, doing.written(phrases), seed, 0., long), u*long))


def leg(b):
    """What the ways of phrases are measured in: from the hip to the ankle."""
    j = b.joints; return np.linalg.norm(j["thigh_l"]-j["calf_l"])+np.linalg.norm(j["calf_l"]-j["foot_l"])


def spans(track, u):
    """The words in rows of goals, each from the row before it to the row after, and how much of the body is theirs now."""
    if isinstance(track, dict): return ([(track["play"], None, None, track)], 1.) if track.get("play") else ([], 0.)
    if not isinstance(track, list): return [], 0.
    out, i = [], 0
    while i < len(track):
        word, k = track[i].get("play"), i
        while k+1 < len(track) and track[k+1].get("play") == word: k += 1
        if word: out.append((word, track[i-1]["at"] if i else None, track[k+1]["at"] if k+1 < len(track) else None, track[i]))
        i = k+1
    return out, max(((1. if a is None else float(ease(a, a+.3, u)))*(1. if b is None else 1-float(ease(b-.3, b, u))) for _, a, b, _ in out), default=0.)


def told(b, track, u):
    """What rows of goals ask of weight.py: how much of the body it leads and the pose, or nothing. Where a dance got to the body stays."""
    words, much = spans(track, u)
    if not words: return
    return much, moment(b, tuple((w, x, y, how(q)) for w, x, y, q in words), u, int(b.who.get("seed", 0)*1000) % 9973)


def how(row): return tuple((k, row[k]) for k in ("bpm", "beat", "big", "side") if k in row)


def support(rows, route, seat):
    """What keeps the feet in place at each beat of a deed."""
    if route or seat is not None: return 1.
    return [dict(at=q["at"], fixed=stands(q)) for q in rows] if isinstance(rows, list) else stands(rows)


def influence(t, long, pins, clock):
    """The share of the pose led by the phrase, and how much of the lower body stays put."""
    much = float(ease(0, .3, t)*(1-ease(long-.3, long, t)))
    fixed = sum(w*r["fixed"] for w, r in goals(pins, clock)) if isinstance(pins, list) else pins
    return much, fixed


def share(much, fixed): return much*(1-fixed)


def leads(much, fixed): return share(much, fixed) >= .5


def landings(b, row, long, seed, pins, clock):
    """A contact belongs to the dance only while it leads the feet."""
    if not hasattr(b, "sizes"): b.sizes = sizes(b)
    for t, side, gain, point in doing.landings(b.sizes, ((row["play"], 0., long, how(row)),), long, seed):
        weights = influence(t, long, pins, clock(t))
        if leads(*weights): yield t, side, gain*share(*weights), point


def deed(b, row, t, long, seed, pins, clock):
    """See the pose from the hips and chest so what is held comes along."""
    much, fixed = influence(t, long, pins, clock)
    q = moment(b, ((row["play"], 0., long, how(row)),), t, seed)
    q["fixed"] = fixed
    if fixed == 1: return much, dict(q, home=(np.zeros(2), 0.))
    free = share(much, fixed)
    off, (x, y) = q["at"]["pelvis"]*[free, free, 0], q["turn"]["chest"][:2, 1]; turned = free*np.degrees(np.arctan2(-x, y)); F = spin([0, 0, -turned]); way, h = q["home"]
    return much, dict(q, at={k: F @ (v-off) for k, v in q["at"].items()}, turn={k: F @ v for k, v in q["turn"].items()}, home=(way*(1-fixed)+(spin([0, 0, h]) @ off)[:2], h*(1-fixed)+turned))


def stands(row, sits=False):
    """How far what is asked for says already where the hips and the feet are. Then a phrase has only what is above them, unless it `sits` down by itself."""
    return max(row.get("_walks", 0), float("seat" in row and not sits or any(k in row or k in row.get("contacts", ()) for k in ("route", "foot_l", "foot_r")) or bool(row.get("travel"))))


def lead(b, M, T, much, q, origin, world, turn, keep, ground=None):
    """The bones M, T gone over to the pose q as far as `much`. The hands and the head stay where they were as far as `keep` says.
    So does the `body` that sits or walks: there the back only adds what the phrase does with it, and the arms go along with the chest."""
    j, names = b.joints, list(b.joints); at, W = q["at"], {k: world @ v for k, v in q["turn"].items()}; up = {n: names[h] for n, h in zip(names, b.parent) if h >= 0}
    was, stood = dict(zip(names, M)), {n: M[i] @ j[n]+T[i] for i, n in enumerate(names)}; own = {n: was[h].T @ was[n] for n, h in up.items()}; fixed = keep["body"]; free = share(much, fixed); G, P = {"Root": world}, {"Root": origin+world @ j["Root"]}
    lift = np.array([0, 0, min(ground(*(origin+world @ at[s+"_foot"])[:2]) for s in ("left", "right"))-origin[2]]) if ground else np.zeros(3)

    def towards(n, goal, w):
        """A bone turns from what it had against the one that carries it to what it is to be."""
        R = G[up[n]]; goal = R.T @ goal
        if n in turn: goal = rotate(*turn[n]) @ goal
        G[n] = R @ (goal if w > .9999 else own[n] @ part(own[n].T @ goal, w))

    def follow(n): P[n] = P[up[n]]+G[up[n]] @ (j[n]-j[up[n]])

    def limb(first, second, end, core, goal, w):
        """Two bones bend so that the end comes where it belongs, with the knee or elbow on the side it has there."""
        follow(first)
        for n, tip, k in ((first, second, core[0]), (second, end, core[1])): towards(n, W[k] @ align(DOWN, j[tip]-j[n]).T, w)
        root = P[first]; joint = root+G[first] @ (j[second]-j[first]); far = joint+G[second] @ (j[end]-j[second])-root; pole = joint-root-far*((joint-root) @ far)/max(far @ far, 1e-9)
        P[second], P[end] = weight.bent(root, goal, np.linalg.norm(j[second]-j[first]), np.linalg.norm(j[end]-j[second]), pole)
        for n, tip in ((first, second), (second, end)): G[n] = align(G[n] @ (j[tip]-j[n]), P[tip]-P[n]) @ G[n]

    head = much*(1-keep["head"]); hips = .5*(j["thigh_l"]+j["thigh_r"])-j["pelvis"]
    for n, k in BACK.items():
        w, goal = head if n in ("neck_01", "head") else free if n == "pelvis" else much, W[k]
        if fixed and n != "pelvis": more = G[up[n]] @ own[n] @ q["turn"][BACK[up[n]]].T @ q["turn"][k]; goal = goal @ part(goal.T @ more, fixed)
        towards(n, goal, w)
        if n == "pelvis": P[n] = stood[n]*(1-free)+(origin+lift+world @ at[k]-G[n] @ hips)*free
        else: follow(n)
    aside = part(G["spine_03"] @ W["chest"].T, fixed) if fixed else I
    if fixed: W = {n: aside @ v if n.endswith(("collar", "arm", "hand")) else v for n, v in W.items()}
    for k, s in SIDE:
        side = "left" if s > 0 else "right"; foot, ball, collar, arm, fore, hand = (n+k for n in ("foot", "ball", "clavicle", "upperarm", "lowerarm", "hand")); spot = origin+world @ at[side+"_foot"]
        if ground: spot = spot+[0, 0, ground(*spot[:2])-origin[2]]
        limb("thigh"+k, "calf"+k, foot, (side+"_thigh", side+"_shin"), stood[foot]*(1-free)+spot*free, free); G[foot] = was[foot] @ part(was[foot].T @ W[side+"_foot"], free); towards(ball, W[side+"_toes"], free); follow(ball)
        w = much*(1-keep[hand]); towards(collar, W[side+"_collar"], w); follow(collar)
        there = origin+lift+world @ at[side+"_hand"]
        # A hand that is far out is as far from its own shoulder, a near one where the other hand and the body know it to be. Who sits or walks has only his shoulders to go by.
        way = at[side+"_hand"]-at[side+"_arm"]; far = max(fixed, float(ease(.8, .97, np.linalg.norm(way)/(np.linalg.norm(j[fore]-j[arm])+np.linalg.norm(j[hand]-j[fore]))))); follow(arm); there = there*(1-far)+(P[arm]+aside @ world @ way)*far
        limb(arm, fore, hand, (side+"_arm", side+"_forearm"), stood[hand]*(1-w)+there*w, w)
        G[hand] = was[hand] @ part(was[hand].T @ W[side+"_hand"] @ frame(DOWN, [0, -1, 0]) @ frame(j["middle_01"+k]-j[hand], j["index_01"+k]-j["pinky_01"+k]).T, w)
        along = P[hand]-P[fore]; along = along/np.linalg.norm(along); G[fore] = spin(along*.6*w*doing.twist(G[hand] @ G[fore].T, along, w*s*float(q["twist"][int(s < 0)]))) @ G[fore]      # the forearm does most of the rolling
        if w:
            for n, R in close(j, k, s, G[hand], P[hand], np.clip(q["fingers"][int(s < 0)], 0, 1), None, b.pixels*.025, b.thickness[s]).items(): towards(n, G[up[n]] @ R, w)
    for k in list(b.legs)[2:]: limb("thigh"+k, "calf"+k, "foot"+k, ("pelvis", "pelvis"), stood["foot"+k], 0); G["foot"+k] = was["foot"+k]      # what no phrase knows of stays where it stands
    for n in names[1:]:
        if n not in G: G[n] = G[up[n]] @ own[n]
        if n not in P: follow(n)
    M = np.array([G[n] for n in names]); return M, np.array([P[n]-G[n] @ j[n] for n in names])
