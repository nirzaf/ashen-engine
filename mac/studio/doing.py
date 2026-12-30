"""What somebody is told to do, as the phrases of phrases.py in time, and the pose that comes out of weight.py on whatever body there is.

A word may say when it starts and ends. Without a start it was already going on, without an end it goes on. One that names a
place in time, as in a dance to music, falls on it."""
from collections import OrderedDict
from functools import lru_cache
import json
from threading import Lock
import zlib

import numpy as np

from . import phrases, weight

EARLY, AFTER = 4., 20.                             # seconds laid out before nought for what was already going on, and how many more at a time
DANCES = ("groove", "two_step", "salsa", "charleston", "bounce", "sway")


def often(pace, off): return lambda long: max(1, round((long-off)/pace))


# A word: how its phrase fills some seconds, and the fewest it takes. One that is shorter than that is done faster.
WORDS = dict(
    idle=(lambda long, seed: phrases.rest(long, seed), 1.), wave=(lambda long, seed: phrases.wave(max(.6, long-1.13)), 2.05), small_wave=(lambda long, seed: phrases.small_wave(max(.5, long-.76)), 1.45),
    cheer=(lambda long, seed: phrases.cheer(long), 2.1), point=(lambda long, seed: phrases.point(hold=max(.2, long-1.3)), 1.5), beckon=(lambda long, seed: phrases.beckon(often(.55, 1.2)(long)), 1.8),
    shrug=(lambda long, seed: [q for i in range(max(1, int(long/4))) for q in phrases.later(phrases.shrug(), 4*i)], 1.3), clap=(lambda long, seed: phrases.clap(often(.356, .95)(long)), 1.7), talk=(phrases.talk, 2.6),
    look=(phrases.look, 1.6), nod=(lambda long, seed: phrases.nod(max(1, int(long/.9))), 1.3), bow=(lambda long, seed: phrases.bow(max(.2, long-2.)), 2.2), hop=(lambda long, seed: phrases.hop(max(1, int(long/.95+.2))), 1.), reach=(lambda long, seed: phrases.reach(hold=max(.1, long-1.7)), 1.8))
LAST = dict(wave=2.8, small_wave=2.2, cheer=3., point=2.2, beckon=2.8, shrug=1.8, clap=3., talk=4., look=4., nod=2., bow=2.6, hop=2.)      # seconds of a word when nobody says how many
PACE = dict(nod=.9, hop=.475)                      # seconds a beat has in those of them that count beats
STRIKE = dict(nod=(1, .43), hop=(1, 1.41), cheer=(.42, .62), clap=(.356, .61))      # how much of their own time a beat of the music takes, and when the first one strikes: the head is down, the feet land, the fists are up, the hands meet
# Seconds after which a crowd begins a word again, and how many times a second it is seen for what moves in it.
ROUND = dict(idle=(3.2, 2.5), sit=(3.2, 2.5), clap=(.712, 14), wave=(2.8, 9), small_wave=(3., 10), cheer=(1.68, 9), talk=(3.2, 6), point=(4., 7), beckon=(3.7, 7), shrug=(4., 6), look=(5., 3), nod=(3.6, 3), bow=(5., 4), hop=(1.9, 10), reach=(4., 5), rise=(5., 5))
SAME = ("bounce", "charleston")                    # those whose second half is the first one again
STAY = tuple(w for w in DANCES if w != "two_step")      # those that need no room beside them
COUNTS = (*DANCES, *PACE, "cheer", "clap")         # what can keep time with music


def danced(word, seed, among=DANCES): return among[zlib.crc32(b"%d" % seed) % len(among)] if word == "dance" else word


def done(word, a, b, end, seed=0, bpm=None, beat=None, by=None, seat=None, side="right", big=1., place=None, facing=None):
    """One word from second a to second b as a phrase. `a` is None where it was already going on, `b` where it goes on; then it is laid out until `end`."""
    word = danced(word, seed); a_, b_ = -EARLY if a is None else a, end+2 if b is None else b; long = b_-a_; keep = dict(name=word, start=a_, beat=1., free=.4, place=place, facing=facing)
    if word in DANCES:
        make, pace, count, free = phrases.ALL[word]; pace = 60/bpm if bpm else pace
        # Leave at least one count before bringing the feet home.
        if b is not None: pace = min(pace, long*2/3)
        close = 0. if b is None else min(1.1, long-pace)
        first = max(a_, 0.) if beat is None else beat; start = first-pace*np.ceil((first-a_)/pace/count-1e-6)*count if a is None or beat is not None else a_
        keys = [k for i in range(int(np.ceil((b_-start)/pace/count))) for k in phrases.later(make(big), i*count)]; stop = (b_-start-close)/pace; keys = [k for k in keys if (a_-start)/pace-.01 <= k["at"] <= stop+1e-6]
        keys = keys if side == "right" else phrases.mirror(keys); return dict(keep, start=start, beat=pace, free=free, keys=keys if b is None else keys+closed(keys, stop, close/pace))
    if word == "turn": keys = phrases.turn(90 if by is None else by); return dict(keep, keys=keys, beat=long/(max(k["at"] for k in keys)+.1))
    if word == "aside": return dict(keep, keys=phrases.aside(.5 if by is None else by), beat=long/2 if b is not None else 1.)
    if word == "sit":
        up, back = seat or (.54, .36); down = phrases.sit(back, up); keys = seated(up, back) if a is None else down; last = .8*min(long/3.2, 1); keep["beat"] = min(1., long/3.2)
        return dict(keep, keys=keys if b is None else keys+phrases.later(phrases.rise(), (long-1.5*keep["beat"])/keep["beat"]))
    if word == "rise": up, back = seat or (.54, .36); return dict(keep, keys=phrases.later(seated(up, back), -3)+phrases.later(phrases.rise(), .1), beat=1. if b is None else min(1., long/1.5))
    make, least = WORDS[word]; own = PACE.get(word, 1.)
    if bpm:
        if word not in STRIKE: raise ValueError(f"{word.replace('_', ' ')} cannot keep time. bpm goes with "+", ".join(("dance", *COUNTS)).replace("_", " "))
        each, hit = STRIKE[word]; beat = max(a_, 0.) if beat is None else beat; keep["beat"] = 60/bpm/each; keep["start"] = a_+((beat-a_)/keep["beat"]-hit) % each*keep["beat"]; keys = make(long/keep["beat"]*own, seed)
    else: pace = min(1., long/least); keep["beat"] = own*pace; keys = make(long/pace, seed)
    return dict(keep, keys=keys if side == "right" else phrases.mirror(keys))


def rounds(word, seed=0, seat=None):
    """One round of a word that goes on for ever, as many people do it at once: its seconds, how many poses show it and its phrases."""
    word = danced(word, seed, STAY); long, often = ROUND.get(word, (0, 8))
    if word in DANCES:
        make, pace, count, free = phrases.ALL[word]; keys = make(1.)
        if word in SAME: count //= 2; keys = [k for k in keys if not k["at"] or 2 <= k["at"] < 2+count]
        return pace*count, round(pace*count*often), [dict(name=word, start=0., beat=pace, free=free, keys=keys)]
    if word == "sit": return long, 8, [dict(name=word, start=0., keys=seated(*(seat or (.54, .36))))]
    if word in ("clap", "cheer"): first, keys = (.61+.356, phrases.clap(5)) if word == "clap" else (.62+.42, phrases.cheer(6.)); return long, round(long*often), [dict(name=word, start=0., free=.4, keys=[dict(k, at=k["at"]-first) for k in keys if first-1e-6 <= k["at"] < first+long-1e-6])]
    rest = phrases.rest(9., seed); there = dict(rest[0] | rest[1], at=0.); return long, round(long*often), [done(word, 0., long-.15, long, seed), dict(name="idle", start=0., keys=[there])]


def closed(keys, stop, counts):
    """The end of a dance: the foot without weight comes beside the other, wherever that is, and the arms fall."""
    feet, way, weight_ = dict(left=(0, 0), right=(0, 0)), dict(to=(0, 0), turn=0.), .5
    for k in keys:
        if "way" in k: way = way | k["way"]
        weight_ = k.get("weight", weight_)
        for n in feet:
            if n in k: a = np.radians(way["turn"]); x, y = (k[n] or {}).get("to", (0, 0)); feet[n] = way["to"][0]+np.cos(a)*x-np.sin(a)*y, way["to"][1]+np.sin(a)*x+np.cos(a)*y
    last, free = ("left", "right") if weight_ >= .5 else ("right", "left"); there = {"at": stop+.45*counts/1.1, "way": dict(to=[float(q) for q in feet[last]], turn=0.), free: {}, "weight": .5, "low": 0, **{n: {} for n in ("chest", "hips", "head", "look")}, "left_hand": None, "right_hand": None}
    return [there]+([{"at": stop+.95*counts/1.1, last: {}}] if way["turn"] else [])


def seated(up, back):
    """Somebody who sits there from the start, with the hands on the knees."""
    on = phrases.sit(back, up)[-1]; return [dict(at=0, seat=dict(to=[0, back], up=up)), dict(on, at=.1)]


# ---- a person laid out in time ---------------------------------------------------------------------
ROOM = 10**9                                       # bytes of worked out motion that stay: seventy dancers a minute and a half in
_laid, _one = OrderedDict(), Lock()


def laid(*said):
    """The whole of it, worked out once and kept as long as there is room. A dance whose beat changes every moment is a new one every time."""
    with _one:
        if said in _laid: _laid.move_to_end(said); return _laid[said]
    move = lay(*said); move.bytes = sum(v.nbytes for v in move.told.values())
    with _one:
        move = _laid.setdefault(said, move); _laid.move_to_end(said); full = sum(m.bytes for m in _laid.values())      # another thread may have been first
        while full > ROOM and len(_laid) > 1: full -= _laid.popitem(last=False)[1].bytes
    return move


def lay(body, told, seed, until, loop=None):
    """`body` is the measures as JSON and `told` the phrases."""
    q = json.loads(body); return weight.Move(weight.Body(q.pop("height"), q.pop("sex", "woman"), **q), json.loads(told), seed, until, loop)


@lru_cache(256)
def said(words, end, seed):
    """Words with what `done` takes of them, as the phrases of one person who is idle in between."""
    return written([*(done(word, a, b, end, seed, **dict(how)) for word, a, b, how in words if a is None or a <= end+2), done("idle", None, None, end, seed)])


def written(phrases): return json.dumps(phrases, default=lambda v: v.tolist())


def until(t): return AFTER*np.ceil((max(t, 0)+4)/AFTER)      # what comes later does not change what came before


def landings(body, words, long, seed=0):
    """Where the feet come down up to second `long`, which is 1 for the left, how hard and where, seen from where it all began. Those it stands on from the start did not land."""
    end = until(long); return [(c["begin"], 1 if c["part"] == "left" else -1, c["strength"], np.array(c["place"], float)) for c in laid(body, said(words, end, seed), seed, end).contacts if c["part"] in weight.FEET and 0 < c["begin"] < long]


def moment(body, words, t, seed=0):
    """What a body does at second t, told some words as `said` takes them."""
    end = until(t); return seen(laid(body, said(words, end, seed), seed, end), t)


def seen(move, t):
    """The pose at second t, with how busy each hand is, which feet bear and whether it sits by itself."""
    return dict(move.at(t), soon=move.soon(t), down=[any(c["part"] == f and c["begin"] <= t < c["end"] for c in move.contacts) for f in weight.FEET], sits=any(c["part"] == "seat" for c in move.contacts))


def measures(height, **sizes): return json.dumps(dict(height=round(float(height), 5), **{k: v if isinstance(v, str) else round(float(v), 5) for k, v in sizes.items()}))


def back(low, top):
    """The stretches of a back from the hips to the root of the neck, as long as this one is."""
    own = [weight.SIZE[k] for k in ("low_back", "back", "chest")]; return dict(zip(("low_back", "back", "chest"), (q/sum(own)*(top-low) for q in own)))


def align(a, b):
    """The smallest turn that takes direction a to direction b, as a matrix."""
    a, b = a/np.sqrt(a @ a), b/np.sqrt(b @ b); c = float(a @ b); x, y, z = a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]
    if c < -.999999: v = np.array([0, 1., 0]) if abs(a[1]) < .9 else np.array([1., 0, 0]); v = v-a*(v @ a); v /= np.sqrt(v @ v); return 2*np.outer(v, v)-np.eye(3)
    k = 1/(1+c); return np.array([[1-k*(y*y+z*z), k*x*y-z, k*x*z+y], [k*x*y+z, 1-k*(x*x+z*z), k*y*z-x], [k*x*z-y, k*y*z+x, 1-k*(x*x+y*y)]])


def twist(R, along, near=0.):
    """How far R turns about a direction, in degrees. Of the turns that come to the same it is the one `near` what is known."""
    v = np.array([R[2, 1]-R[1, 2], R[0, 2]-R[2, 0], R[1, 0]-R[0, 1]]); much = float(np.degrees(2*np.arctan2(v @ along, 1+np.trace(R)+1e-12))); return much+360*round((near-much)/360)


def left(phrase, leg):
    """Where a phrase leaves the body, from where the path of the feet began."""
    way = next((k["way"]["to"] for k in reversed(phrase["keys"]) if "to" in k.get("way", ())), (0, 0)); a = np.radians(phrase.get("facing") or 0.); x, y = np.array(way, float)*leg; return np.array(phrase.get("place") or (0, 0), float)+[np.cos(a)*x-np.sin(a)*y, np.sin(a)*x+np.cos(a)*y]
