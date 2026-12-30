"""Hairstyles as causes: which hair is how long, how it bends and is combed, and which of it is held where.

Every field of `hair` in a scene is one cause and a cut in HAIR is a row of them. plan() turns fields into what tress.py grows."""
import numpy as np

from .sculpt import xyz

HAIR = dict(bob=dict(length=22,curl=.14,volume=.95,blunt=.94), fade=dict(length=7,curl=.28,shaved=.99),
    buzz=dict(length=.65,curl=.1), afro=dict(length=12,curl=1.24,volume=1.58), locs=dict(length=29,curl=.28,clump=1),
    cornrows=dict(length=9,rows=11,clump=.8,curl=0,volume=.5,loose=.28), braid=dict(length=33,braid=True,curl=.1),
    ponytail=dict(length=29,ponytail=[0,10,161],curl=.25), bun=dict(length=16,bun=[0,8,165,4],curl=.2),
    undercut=dict(length=13,shaved=1,fade=0,sweep=1,curl=.16), bedhead=dict(length=9,curl=.56,loose=2.7,volume=1.6),
    wig=dict(length=25,grey=.98,part=0,curl=.77,clump=.83,volume=1.5), mane=dict(length=38,curl=.48,volume=1.45),
    moustache=dict(length=5,curl=.35,moustache=2.3), beard=dict(length=8,curl=.3,beard=5), stubble=dict(length=3,curl=.1,stubble=1),
    coiled=dict(length=14,curl=1.32,volume=1.15),cropped=dict(length=3,shaved=.88),shaved=dict(length=.45),
    knot=dict(length=13,bun=[0,10,161,4]),tied=dict(length=25,ponytail=[0,10,159]),braided=dict(length=32,braid=True))
HAIR.update({"judge's wig":HAIR["wig"],"full beard":HAIR["beard"]})

# What may be said of hair besides its colour.
FIELDS = {"like","color","length","part","curl","wave","pitch","volume","sweep","loose","wet","clump","blunt","grey","density","thickness","streaks","hairline","recession",
          "shaved","shavedOn","fade","strip","layers","lift","fringe","tie","bun","ponytail","braid","rows","locks","guides"}

# What a tie does with its hair.
KNOTS = dict(tail={}, bun=dict(end="wind"), braid=dict(lay="braid"), twist=dict(lay="twist"),
    rows=dict(over="back",count=9,lay="braid",length=8), locs=dict(patches=130), braids=dict(patches=95,lay="braid"), twists=dict(patches=95,lay="twist"),
    french=dict(over="middle",lay="braid",raised=0.), dutch=dict(over="middle",lay="braid",raised=.75), crown=dict(over="round",lay="braid",end="stop",raised=.1))
# Where one sits, in degrees round the head from the back to the left, and up from the level of the eyes.
PLACES = dict(high=(0,50), crown=(0,62), top=(180,84), middle=(0,24), low=(0,-6), nape=(0,-20), left=(75,20), right=(-75,20), front=(180,58))
OVER = ("back","middle","sides","round")
CLEAR = .16                                         # cm of bare skin either side of a part


def pointed(place, head):
    """The spot on the skin that a word, a pair of degrees or a point in cm means."""
    if len(place) == 3: return head.reach(np.asarray(place, float)-head.mid)
    round_, up = np.radians(place)
    return head.reach([np.sin(round_)*np.cos(up), np.cos(round_)*np.cos(up), np.sin(up)])


def lanes(kind, count, head, edge):
    """Lines over the head from the brow to the nape, and which of them takes up a root."""
    if not isinstance(kind, str): return [np.asarray(kind, float)], lambda r: np.zeros(len(r), int)
    from scipy.spatial import cKDTree
    t = np.linspace(0, np.pi, 160)[:, None]
    if kind == "round":
        a = np.linspace(-np.pi*.97, np.pi*.97, 160)
        up = np.radians(np.interp(np.abs(a), [0, 1.2, np.pi], [50, 30, 6]))
        return [head.reach(xyz(np.sin(a)*np.cos(up), -np.cos(a)*np.cos(up), np.sin(up)))], lambda r: np.zeros(len(r), int)
    if kind == "middle": turn = np.zeros(1)
    elif kind == "sides": turn = np.radians([-27, 27])
    else:
        # Across the crown leave room for hair as well as the part between rows.
        crown = head.reach(xyz(np.cos(t[:, 0]), 0, np.sin(t[:, 0])))
        span = np.linalg.norm(np.diff(crown, axis=0), axis=1).sum()
        count = max(1, min(count, len(t), int(span/(3*CLEAR))))
        turn = np.linspace(-1, 1, count)*np.pi*.5*(1-.6/count)
    lines, sink = [], -np.radians(30)*(t/np.pi)**2                # they end at the nape, below where a half circle would
    for a in turn:
        x, y, z = (-np.cos(t)*[0, 1, 0]+np.sin(t)*[np.sin(a), 0, np.cos(a)]).T[..., None]
        q = head.reach(np.concatenate((x, y*np.cos(sink)-z*np.sin(sink), y*np.sin(sink)+z*np.cos(sink)), 1))
        inn = np.flatnonzero((edge(q) > .35) & ((kind != "sides") | (t[:, 0] < 1.5) | (np.abs(q[:, 0]) > 2.4)))
        lines.append(q[inn[0]:inn[-1]+1] if len(inn) > 8 else q)
    return lines, lambda r: np.stack([cKDTree(q).query(r)[0] for q in lines]).argmin(0)


def parted(r, lines, own, clear=CLEAR):
    """Roots that stand off the lines where one stretch of scalp ends and the next begins, where skin shows."""
    from scipy.spatial import cKDTree
    far, at = (np.stack(k) for k in zip(*(cKDTree(q).query(r) for q in lines)))
    me = own, np.arange(len(r))
    mine, past = far[me], at[me] > np.array([len(q) for q in lines])[own]-9
    far[me] = 1e9
    return (far.min(0)-mine > 2*clear) | past


def ties(h, length):
    """Every tie takes some of the hair and holds it: `like` one of the rows, `at` a place, degrees [round from the back to the left, up from the eyes]
    or [x,y,z] in cm, `take` which hair, `lay` loose, twist or braid of so many `strands`, `end` fall or wind, `size` of a bun, `length` of what falls."""
    out = list(h.get("tie") or ())
    if h.get("bun"): out += [dict(like="bun", at=b[:3], size=.85*b[3]) for b in np.reshape(h["bun"], (-1, 4)).tolist()]
    if h.get("braid"): out.append(dict(like="braid", at=(h.get("ponytail") or [0, 10, 157])[:3], length=length))
    elif h.get("ponytail"): out.append(dict(like="tail", at=h["ponytail"][:3], length=length))
    if h.get("rows"): out.append(dict(like="rows", count=h["rows"]))
    if h.get("clump", 0) >= .95 and not out: out.append(dict(like="locs"))
    return [{**KNOTS[q.get("like", "tail")], **{k: max(v, 1) if k == "patches" else v for k, v in q.items() if k != "like"}} for q in out]


def taken(what, q, edge):
    """Which hair a tie takes, by where it is rooted."""
    x, y, z = q.T
    rough = .25*np.sin(31*x+17*y)*np.sin(23*z+11*x)
    if isinstance(what, (int, float)): return z > what
    return {"all": z > -99, "top": z+rough > 3.4+.1*y+.12*np.sin(5*y)+.1*np.sin(11*y+2), "back": y > 0, "front": y < -2.5, "left": x > 0, "right": x < 0, "sides": np.abs(x) > 3.5}[what or "all"]


def swept(h, usual):
    """How far hair is combed back where nobody said. Beside a blunt fringe it hangs down over the temples and closes with it."""
    f = h.get("fringe")
    return usual if not f or (f if isinstance(f, str) else f.get("like", "blunt") if isinstance(f, dict) else "blunt") != "blunt" or ties(h, 1) else -.5


def plan(h, head, r, edge, inner, seed):
    """The cut of a head, its ropes, its fringe as (Cut, mask) and where skin shows between ropes, for roots `r` that are `edge` cm inside the hairline.
    `inner` says that of any points."""
    from .tress import Cut, Rope, chance, ramp
    # No curl is shorter than a few hairs are thick.
    curl, length, wet = max(h.get("curl", .25), 0), h.get("length", 8), h.get("wet", 0)
    wave = h.get("wave", np.interp(curl, [0, .25, .6, 1, 1.3, 2], [0, .34, .84, .66, .30, .22]))
    pitch = h.get("pitch", np.interp(curl, [0, .25, .6, 1, 1.3, 2], [12, 10, 5.8, 2.4, 1.05, .7]))
    coil = float(ramp(.7, 1.2, curl))
    cut = Cut(length=length, level=12.-length, blunt=h.get("blunt", 0), wave=float(wave), pitch=max(float(pitch), .2), coil=coil, round=coil, volume=h.get("volume", 1),
              clump=min(h.get("clump", .55), .9), loose=h.get("loose", 1), wet=wet, part=h.get("part", h.get("loose_part", 0)), sweep=h.get("sweep", .45),
              face=float(h.get("sweep", .45) >= 0), fade=h.get("fade", 1), strip=h.get("strip", 0), layers=h.get("layers", 0), lift=h.get("lift", 0),
              one=dict(left=1, right=-1).get(h.get("shavedOn"), 0),
              shaved=(1-coil)*float(ramp(16, 6, length)*ramp(0, 3, length))*.7 if h.get("shaved") is None else h["shaved"])
    q, free = r-head.o, np.ones(len(r), bool)
    fringe = None
    if f := h.get("fringe"):
        f = {} if f is True else f
        kind, x, y, z = f.get("like", "blunt"), *q.T
        ragged = chance(seed, "fringe").normal(0, .7, len(r))    # it is never parted off in one line
        some = (y < -2.5) & (np.abs(x)+ragged < 7.2-.6*np.maximum(edge-1, 0)) & (edge+ragged < f.get("deep", 4.6)) & (z > 2.6)
        if kind == "wispy": some &= chance(seed, "wisps").random(len(r)) < .38
        level = f.get("level", dict(blunt=1.5, wispy=1., curtain=.6).get(kind, 1.5))
        slant = (5.5, 1., 7.) if kind == "curtain" else (2., 4.5, 8.5)      # it is longer towards the temples
        at = lambda p: level-slant[0]*ramp(*slant[1:], np.abs(p[..., 0]))
        fringe = Cut(length=14.5 if kind == "curtain" else 16, level=at, blunt=dict(blunt=.96, curtain=.45).get(kind, .8), wave=min(cut.wave, .35), pitch=max(cut.pitch, 7), volume=.7, clump=.5 if kind == "curtain" else .12, loose=.7,
                     wet=wet, part=0, sweep=0, face=.6*(kind == "curtain"), down=.35 if kind == "curtain" else 1), some
        free &= ~some
    held, ropes, bare = ties(h, length), [], np.zeros(len(r), bool)
    loose = cut.loose if held else 0
    if loose > 1.25:                                             # some of it has come out at the temples and the nape
        a = np.degrees(np.arctan2(np.abs(q[:, 0]), -q[:, 1]))
        wisp = np.sin(a*.9+seed+2*np.sign(q[:, 0]))*np.sin(2.1*q[:, 2]+seed)
        free &= ~((edge < 2.4) & (((a > 48) & (a < 78)) | (a > 125)) & (wisp > 1.25-.38*min(loose, 2.6)+.25*(a > 125)))
        cut.nape = 7.                                            # there it slipped out because it is short
    spots = [i for i, one in enumerate(held) if "over" not in one and ("patches" not in one or "at" in one)]
    where = {i: pointed(PLACES[held[i].get("at", "middle")] if isinstance(held[i].get("at", "middle"), str) else held[i]["at"], head) for i in spots}
    for i, one in enumerate(held):
        some = free & taken(one.get("take"), q, edge)
        same = [k for k in spots if held[k].get("take") == one.get("take")]
        if i in same and len(same) > 1: some &= np.array([np.linalg.norm(r-where[k], axis=1) for k in same]).argmin(0) == same.index(i)
        free &= ~some                                           # a later row cannot part roots another tie holds
        keep = {k: one[k] for k in ("lay", "end", "size", "wide", "raised", "patches") if k in one}
        keep |= dict(many=one.get("strands", 3), length=one.get("length", length))
        if one.get("over"):
            lines, own = lanes(one["over"], one.get("count", 9), head, inner)
            own = own(r)
            if len(lines) > 1: bare |= some & ~parted(r, lines, own)
            ropes += [Rope(take=some & (own == k), over=line, **keep) for k, line in enumerate(lines)]
        else: ropes.append(Rope(take=some, at=where.get(i), parted="part" in h and cut.sweep < 1, fan=2*h.get("wave", 0), **keep))
    if fringe: cut.face = min(cut.face, .4*(cut.sweep > 0))
    if held and not any("patches" in one for one in held): cut.face = min(cut.face, .35) if loose > 1.25 else cut.face
    return cut, ropes, fringe, bare


def holds(h, head, edge):
    """The places that hold hair: where each is, as points, how far round it hair is held, and whether all of it is."""
    out = []
    for one in ties(h, h.get("length", 8)):
        if one.get("over"):
            for line in lanes(one["over"], one.get("count", 9), head, edge)[0]: out.append((line, 3., True) if one.get("end") == "stop" else (line[-1:], 3.5, False))
        elif "patches" not in one or "at" in one:
            at = one.get("at", "middle")
            out.append((pointed(PLACES[at] if isinstance(at, str) else at, head)[None], 1.8*(one.get("size") or 4) if one.get("end") == "wind" else 3.5, one.get("end") == "wind"))
    return out
