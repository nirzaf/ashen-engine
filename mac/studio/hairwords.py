"""Hair in plain words. Each word stands for its cause, so any sentence of them is a haircut nobody had to foresee.

    read("two loose fishtail braids with wispy bangs, dark red")

A word is a length, a bend, a state, a colour, a cut, or something that is tied. Words that go before a noun belong to it."""
from difflib import get_close_matches
import re

from .haircut import FIELDS, HAIR, KNOTS, OVER, PLACES

# How long hair is that ends there, in cm from the root.
ENDS = dict(ear=13, cheek=17, jaw=20, chin=22, neck=26, shoulder=33, collarbone=38, chest=46, bust=46, armpit=44, elbow=62, rib=54, back=56, waist=68, hip=82, thigh=100, knee=128)
# What a word does to the whole head.
CAUSES = {**{k: dict(curl=v) for k, v in dict(straight=0, wavy=.5, waves=.5, curly=.8, curls=.8, coily=1.3, coils=1.3, kinky=1.45, spirals=.95).items()},
    **{k: dict(wave=.85, pitch=3.4, clump=.9, curl=.85) for k in ("ringlets", "ringlet", "corkscrew", "corkscrews", "spiral")}, "crimped": dict(wave=.22, pitch=1.6, curl=.6),
    "sleek": dict(curl=0, loose=.4, volume=.8), "smooth": dict(loose=.4), "neat": dict(loose=.5), "tidy": dict(loose=.5), "messy": dict(loose=2.3), "tousled": dict(loose=2.2, curl=.5),
    "frizzy": dict(loose=2.6), "windswept": dict(loose=2.2, sweep=.8), "wild": dict(loose=2.6, volume=1.5), "bedhead": HAIR["bedhead"], "wet": dict(wet=.65), "damp": dict(wet=.3), "soaked": dict(wet=1), "greasy": dict(wet=.35), "dry": dict(wet=0),
    "slick": dict(sweep=1.05, wet=.5, loose=.3), "slicked": dict(sweep=1.05, wet=.5, loose=.3), "swept": dict(sweep=.95), "combed": dict(sweep=.9, loose=.5),
    "voluminous": dict(volume=1.6), "full": dict(volume=1.4), "bouncy": dict(volume=1.4), "fluffy": dict(volume=1.5, loose=1.8), "flat": dict(volume=.6), "fine": dict(thickness=.8), "sparse": dict(density=.5), "thinning": dict(density=.55, recession=2.2), "receding": dict(recession=2.6),
    "blunt": dict(blunt=.94), "layered": dict(layers=.5), "layers": dict(layers=.5), "feathered": dict(layers=.6, blunt=0), "choppy": dict(layers=.45, clump=.85, loose=1.6),
    "highlights": dict(streaks=.5), "streaks": dict(streaks=.6), "streaked": dict(streaks=.6), "greying": dict(grey=.35), "graying": dict(grey=.35)}
# Cuts, as causes too.
CUTS = {**HAIR, "crop": HAIR["cropped"], "pixie": dict(length=7, layers=.35, shaved=.35, sweep=.2, curl=.2, clump=.7), "lob": dict(length=30, curl=.2, blunt=.9), "shag": dict(length=26, layers=.65, curl=.5, loose=1.7, clump=.75),
    "mullet": dict(length=32, layers=.88, shaved=.3, curl=.35), "mohawk": dict(length=11, strip=4.5, shaved=1, fade=0, sweep=.3, volume=1.6, lift=2.6, curl=.1), "quiff": dict(length=9, sweep=1, volume=1.7, shaved=.7, curl=.2, lift=1.5), "pompadour": dict(length=13, sweep=1.1, volume=2, shaved=.7, curl=.15, lift=1.7),
    "bowl": dict(length=14, blunt=1, curl=0, part=0, fringe=dict(like="blunt")), "pageboy": dict(length=24, blunt=1, curl=.1, fringe=dict(like="blunt")), "crew cut": dict(length=2.4, shaved=.9), "taper": dict(length=6, shaved=.8), "bald": dict(length=0),
    "spiky": dict(length=6, lift=2.2, clump=.9, volume=1.5, curl=0, sweep=.1), "spikes": dict(length=6, lift=2.2, clump=.9, volume=1.5, curl=0, sweep=.1), "undercut": {**HAIR["undercut"], "sweep": .9}}
# What is tied, the words before it saying where and how.
TIED = {**{k: dict(like="tail") for k in ("ponytail", "tail")}, "pigtail": dict(like="tail", two=1), "bunches": dict(like="tail", two=1), "bun": dict(like="bun"), "topknot": dict(like="bun", at="crown"), "knot": dict(like="bun"), "chignon": dict(like="bun", at="low"), "updo": dict(like="bun", size=4.5),
    **{k: dict(like="braid") for k in ("braid", "plait")}, "fishtail": dict(like="braid", strands=5), "twist": dict(like="twist"), "cornrow": dict(like="rows"), "row": dict(like="rows"), **{k: dict(like="locs") for k in ("loc", "dread", "dreadlock")}}
PLACE = dict(high="high", low="low", top="crown", crown="crown", middle="middle", nape="nape", back="middle", left="left", right="right", front="front", centre="middle", center="middle")
COLORS = dict(black="#15110f", brown="#4a2f20", brunette="#3b2519", chestnut="#5d3420", auburn="#6e2f1c", red="#8c2f16", ginger="#a5552a", copper="#a5512a", blond="#c4a06a", blonde="#c4a06a", golden="#c59a50", platinum="#e0d6bf", strawberry="#c07c50", sandy="#a98a5e", honey="#b0824a",
    grey="#8f8d8a", gray="#8f8d8a", silver="#b9b9b8", white="#e2e0da", pink="#d8709a", blue="#2f57b0", navy="#1c2a58", green="#2f7d4a", purple="#69348f", violet="#7443a0", teal="#1f7f84", turquoise="#2b9ea0", orange="#c95a1c", yellow="#d8b32e", lavender="#a78fc4", burgundy="#4f1420")
NUMBER = {**{w: i for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve".split())}, "single": 1, "pair": 2, "double": 2, "twin": 2, "couple": 2, "several": 6, "many": 12}
FILL = set("soft a an the man mans too as i'm dyed pepper mid strand lengths her his their its of hair haircut hairstyle hairdo style cut worn tied tie pulled put up down to at in into is are length long-ish and with on it that each both very really quite so rather some little bit slightly natural hanging falling gathered held set as by like strand strands cm centimetres centimeters inches inch".split())
MUCH = dict(very=1.35, really=1.35, super=1.4, extra=1.35, extremely=1.6, slightly=.55, little=.6, bit=.6, softly=.7, somewhat=.75)


# What grows in the face goes by a length of its own.
FACIAL = dict(beard=("beard", 5), goatee=("beard", 3), moustache=("moustache", 2.3), mustache=("moustache", 2.3), stubble=("stubble", 1), sideburns=("stubble", .8))
SIDES, MIDDLE = {"side", "sides"}, {"middle", "centre", "center", "central"}


class Said:
    """What a sentence, or a part of it, says: the `cuts` it names, what its words bring `along`, the fields said `outright`, how
    much `longer` or `fuller` than usual, the ties and the colours. A cut is only where one starts from. What a word brings along goes over it, and
    what was said outright over both, wherever in the sentence it stands."""
    def __init__(self):
        self.cuts, self.along, self.out, self.more, self.ties, self.colors, self.tone, self.tint, self.half, self.off, self.noun = [], {}, {}, {}, [], [], None, None, False, False, None

    def cause(self, row):
        """The first field of a row is what the word says. A wave comes with its length."""
        for i, (k, v) in enumerate(row.items()): (self.out if not i or {k, *row} >= {"wave", "pitch"} and k in ("wave", "pitch", "curl") else self.along)[k] = v

    def whole(self, words):
        """What is left before a noun is said of the whole head: long, tight, thick, big."""
        if "length" in words: self.more["length"] = words.pop("length")
        if grip := words.pop("grip", None): self.out["loose"] = .5 if grip == "tight" else 1.7
        if heavy := words.pop("heavy", None):
            self.out["density"] = 1.35 if heavy == "thick" else .65
            self.more["volume"] = 1.2 if heavy == "thick" else .8
        if size := words.pop("size", None): self.more["volume"] = size

    def add(self, one):
        """Take in the next part of the sentence. One with a no takes away what it names."""
        if not one.off:
            self.cuts += one.cuts; self.ties += one.ties; self.colors += one.colors
            for k in ("along", "out", "more"): getattr(self, k).update(getattr(one, k))
            self.tone, self.tint, self.half = one.tone or self.tone, one.tint or self.tint, one.half or self.half
            return
        kin = lambda q: q["like"][:5] if q["like"] not in ("french", "dutch", "crown") else "braid"
        names = {n for n, _ in one.cuts}
        self.cuts = [(n, row) for n, row in self.cuts if n not in names]
        self.colors = [c for c in self.colors if c not in one.colors]
        if one.ties:
            gone = {kin(q) for q in one.ties}
            self.ties, self.out["tie"] = [q for q in self.ties if kin(q) not in gone], []
        if one.noun in ("fringe", "part", "sides", "beard"): self.out.update({k: dict(fringe=False, part=0).get(k, 0) for k in one.out if k not in ("fade", "shavedOn", "beardColor")})
        if one.noun == "part": self.out["sweep"] = 1
        if one.noun == "sides": self.out["fade"] = 1
        if one.noun is None:
            usual = dict(loose=1, volume=1, density=1, thickness=1, sweep=.45, blunt=0)
            for k in one.out: self.out[k] = usual.get(k, 0)
            for k in ("wave", "pitch"): self.out.pop(k, None)
            for k in one.more: self.more.pop(k, None)
        if one.noun == "hair" and not one.out: self.out["length"] = 0


def read(text, notice=None):
    """The fields of hair that a sentence means. What nobody understands goes into `notice`, else it is a Problem that names it."""
    text = text.lower().strip()
    if text in HAIR: return dict(HAIR[text])
    told = re.sub(r"(\d+(?:\.\d+)?)[\s-]*(centimet(?:er|re)s?|millimet(?:er|re)s?|cms?|mm|inch(?:es)?|in|\")(?![a-z])", lambda m: f" {float(m[1])*(1 if m[2][0] == 'c' else .1 if m[2][0] == 'm' else 2.54):g}cm ", text)
    told = re.sub(r"\bshort (back|top)? ?(and )?sides\b", "faded", told)
    told = re.sub(r"\bback and sides\b", "sides", told)
    told = re.sub(r"\bcrew[- ]cut\b", "crewcut", re.sub(r"\bhalf[- ]up(?:[ -,]*half[- ]down)?\b", "halfup", told))
    told = re.sub(r"\b(without|no|not|never)\b", r", no ", told)
    while (more := re.sub(r"\bno\b([^,;]*?)\b(?:or|nor)\b", r"no\1, no ", told)) != told: told = more
    whole, lost = Said(), []
    parts = [clause(re.findall(r"#[0-9a-f]{6}|\d+(?:\.\d+)?cm|\d+(?:\.\d+)?|[a-z']+", part), lost) for part in re.split(r"\s*(?:,|;|\.(?!\d)|\bwith\b|\band\b|\bbut\b|\bplus\b)\s*", told)]
    for one in sorted(parts, key=lambda one: one.off): whole.add(one)
    out = finished(whole, lost)
    if lost:
        near = {w: get_close_matches(w, sorted({*CAUSES, *CUTS, *TIED, *COLORS, *ENDS, *PLACE, *FACIAL, "fringe", "bangs", "curtain bangs", "wispy bangs", "part", "long", "short", "french braid", "dutch braid", "box braids"}-{w}), 2, .55) for w in dict.fromkeys(lost)}
        said_ = "; ".join(f"{w}: try {' or '.join(q)}" if q else f"{w}: say it as a length, a bend, a colour, a cut or a tie" for w, q in near.items())
        if notice is None:
            from .schema import Problem
            raise Problem("hair", f"Not understood in \"{text}\": {said_}. See describe hair")
        notice["not_understood"] = said_
    return out


def clause(words, lost):
    """What one part of a sentence says by itself."""
    one, said, much, k, left, sides = Said(), {}, 1., 0, set(words), False      # `said` waits for its noun
    if words[:1] == ["no"]: one.off, words = True, words[1:]
    ringed = lambda w: (w[:-1] if w.endswith("s") else w) in TIED or w in TIED
    while k < len(words):
        w = words[k]
        k += 1
        nxt = words[k] if k < len(words) else ""
        name = w[:-1] if w.endswith("s") and w[:-1] in TIED else w
        if w in MUCH: much = MUCH[w]
        elif w.startswith("#"): one.colors.append(w)
        elif w.endswith("cm") and w[0].isdigit(): said["length"] = float(w[:-2])
        elif w[0].isdigit() or w in NUMBER:
            v = float(NUMBER.get(w, w))                            # only a length has a fraction
            if v.is_integer(): said["strands" if nxt.startswith("strand") else "count"] = int(v)
            else: said["length"] = v
        elif w in ("fringe", "fringes", "bangs", "bang"):
            f = one.out["fringe"] = dict(like=said.pop("fringe", "blunt"))
            long, size = said.pop("length", None), said.pop("size", 1)
            if long is not None or size != 1:                      # it hangs from about 7 cm above the eyes
                f["level"] = round(7-long if isinstance(long, float) else 1.5+(2.5 if long and long[1] < 1 else -1.5 if long else 0)-1.5*(size > 1)+(size < 1), 1)
            said.pop("heavy", None); said.pop("grip", None)
            one.noun = "fringe"
        elif w in ("curtain", "curtains", "wispy"): said["fringe"] = "wispy" if w == "wispy" else "curtain"
        elif w == "blunt" and {"bangs", "fringe"} & left: said["fringe"] = "blunt"
        elif w in ("part", "parting", "parted", "parts"):
            tail = words[k:next((i for i in range(k, len(words)) if ringed(words[i])), len(words))]
            at = {said.pop("at", None), *(q for q in tail if q in PLACE)}
            words[k:k+len(tail)] = [q for q in tail if q not in PLACE and q not in SIDES]
            one.out["part"] = 0 if {"middle", *MIDDLE} & at or "central" in left else (-1 if "right" in at else 1)*(4.6 if "deep" in left else 3.2)
            one.noun = "part"
        elif w == "deep" and {"part", "parting", "parted"} & left: pass
        elif w in ("shaved", "shaven", "bare", "undercut") and (SIDES | {"left", "right"}) & left or w in SIDES and one.noun == "hair" and one.off or w in SIDES and "shaved" in left:
            if one.noun == "hair": one.off = False                 # no hair on the sides
            if w == "undercut": one.cuts.append((w, CUTS[w]))
            one.out.update(shaved=1, fade=0)
            if at := {"left", "right"} & left: one.out["shavedOn"] = min(at)
            words[k:] = [q for q in words[k:] if q not in SIDES | {"left", "right", "back"}]
            for q in ("at",): said.pop(q, None)
            one.noun, sides = "sides", True
        elif w in ("each", "both", "either") and nxt.startswith("side"): said["count"], k = 2, k+1
        elif w in SIDES and "swept" in left:
            one.along["part"] = 3.6
            if {"bangs", "fringe"} & left: said["fringe"] = "curtain"
        elif w in SIDES and (one.noun == "tie" or ringed(nxt)) and not {"left", "right"} & left: said["at"] = "side"
        elif w in SIDES and ({"left", "right", "part", "parting", "parted"} & left): pass
        elif w == "side" and nxt in ("fringe", "bangs"): one.along["part"], said["fringe"] = 3.4, "curtain"
        elif w in ("faded", "tapered"): one.out["shaved"] = .9
        elif w == "crewcut": one.cuts.append((w, CUTS["crew cut"]))
        elif w == "halfup": one.half = True
        elif w == "half" and ringed(nxt): said["take"] = "top"
        elif w == "space" and nxt.startswith("bun"): said.update(count=2, at="space")
        elif w == "box" and nxt.startswith(("braid", "twist")): said["patches"] = 1
        elif w in ("french", "dutch", "crown", "halo", "milkmaid") and nxt.startswith(("braid", "plait", "of")): said["kind"] = {"halo": "crown", "milkmaid": "crown"}.get(w, w)
        elif w in ("braided", "plaited", "twisted", "rope") and (ringed(nxt) or nxt == "into"): said["lay"] = "twist" if w in ("twisted", "rope") else "braid"
        elif w in ("braided", "plaited"): one.ties.append({**dict(like="braid"), **{q: said.pop(q) for q in ("at", "count", "strands", "take") if q in said}}); one.noun = "tie"
        elif w == "fishtail" and nxt.startswith(("braid", "plait")): said["strands"] = 5
        elif name in TIED:
            if grip := said.pop("grip", None): one.along["loose"] = .5 if grip == "tight" else 1.8
            one.ties.append(tied(name, w != name, said))
            said, one.noun = {q: v for q, v in said.items() if q == "length"}, "tie"
        elif w in FACIAL:
            field, long = FACIAL[w]
            much_ = said.pop("length", said.pop("size", 1))
            one.out[field] = round(much_ if isinstance(much_, float) and "cm" in "".join(words) else long*(much_[1] if isinstance(much_, tuple) else much_), 2) if field != "stubble" else long
            if one.colors: one.out["beardColor"], one.colors = one.colors[-1], []
            said, one.noun = {}, "beard"
        elif w == "full" and nxt in FACIAL: pass
        elif w == "facial" and nxt == "hair" and one.off: k += 1; one.out.update(beard=0, moustache=0, stubble=0); one.noun = "beard"
        elif w in ENDS or w.rstrip("s") in ENDS and w != "backs":
            if w == "back" and {"slicked", "slick", "combed", "swept", "brushed", "pulled"} & left: one.out["sweep"] = max(one.out.get("sweep", 0), .95)
            elif w == "back" and not {"mid", "length", "down", "long"} & left: said["at"] = "middle"
            else: one.out["length"] = ENDS.get(w) or ENDS[w.rstrip("s")]
        elif w in ("long", "short"):
            if not isinstance(said.get("length"), float): said["length"], much = ("x", {"long": 1.5, "short": .62}[w]**much), 1.      # "18 cm long" has said it
        elif w in ("tight", "loose"): said["grip"], much = w, 1.
        elif w in ("thick", "thin"): said["heavy"], much = w, 1.
        elif w in ("tiny", "small", "big", "large", "huge"): said["size"], much = dict(tiny=.55, small=.75, big=1.35, large=1.35, huge=1.75)[w], 1.
        elif w in PLACE and (w not in ("top", "crown") or nxt or k > 1): said["at"] = PLACE[w]
        elif w in CUTS:
            one.cuts.append((w, CUTS[w]))
            one.whole(said)
            one.noun = "cut"
        elif w in CAUSES:
            row = {q: 1+(v-1)*much if q in ("loose", "volume", "density", "thickness") else v*much for q, v in CAUSES[w].items()} if much != 1 else dict(CAUSES[w])
            if grip := said.pop("grip", None) if w in ("curls", "waves", "coils", "ringlets", "curly", "wavy") else None:
                if "pitch" in row: row["pitch"] *= .6 if grip == "tight" else 1.5
                else: row["curl"] *= 1.35 if grip == "tight" else .72
            if size := said.pop("size", 0) if w in ("curls", "waves", "ringlets", "coils") else 0: row.update(curl=row["curl"]/size**.5, volume=1.3)
            if w in ("highlights", "streaks") and one.colors: one.tint = one.colors.pop()
            if w in ("layers", "highlights", "streaks"):
                for q in ("length", "heavy", "size"): said.pop(q, None)
            one.cause({q: min(v, 1) if q in ("wet", "layers", "grey", "blunt") else v for q, v in row.items()})
            much = 1.
        elif w in COLORS: one.colors.append(tone(COLORS[w], said.pop("tone", None)))
        elif w in ("dark", "light", "pale", "bright", "ash"): said["tone"] = w
        elif w == "salt": one.out["grey"] = .5; one.colors.append(COLORS["black"])
        elif w == "hair":
            one.whole(said)
            one.noun = one.noun or "hair"
        elif w not in FILL and not (w in SIDES and sides): lost.append(w)
    # What follows a noun still belongs to it, as in "a bun at the nape".
    if one.ties:
        q = one.ties[-1]
        if q["like"] not in ("rows", "crown"): q.update({n: said.pop(n) for n in ("at", "count", "strands") if n in said})
        if "size" in said: q["size"] = 3.4*said.pop("size")
    if said.get("count", 0) > 4 and "length" not in said and one.noun != "tie": said["length"] = float(said.pop("count"))       # a bare number is a length in cm
    if (f := said.pop("fringe", None)) == "curtain": one.out["fringe"] = dict(like=f)
    elif f: one.cause(dict(density=.7, thickness=.9))
    one.tone = said.pop("tone", None)
    one.whole(said)
    if one.off and one.noun == "hair" and (one.out or one.more or one.colors): one.noun = None
    if one.off and one.noun == "cut": one.out = {}
    return one


def finished(whole, lost):
    """A sentence as fields: first the cuts it names, then what its words brought along, then what they said."""
    ties = whole.ties
    if whole.half: ties = [{"take": "top", **q} for q in ties[:1]]+ties[1:] or [dict(like="tail", at="high", take="top")]
    if len(ties) > 1 and "take" not in ties[0]:                    # locs, plaits and rows can be gathered once more
        rows_, *more = ties
        if rows_["like"] in ("locs", "braids", "twists") and more[0]["like"] in ("tail", "bun"): ties = [{**{k_: v for k_, v in q.items() if k_ != "like"}, **rows_, "at": q.get("at", "middle"), "end": "wind" if q["like"] == "bun" else "fall"} for q in spread(more[0])]
        elif rows_["like"] == "rows" and more[0]["like"] == "tail": ties = [rows_]
        elif rows_["like"] == "rows" or more[0]["like"] == "rows" or rows_["like"] in ("french", "dutch", "crown"): lost.append(f"{rows_['like']} with {more[0]['like']}")
    ties = [q for one in ties for q in spread(one)]
    out = {}
    for _, row in whole.cuts: out = {**row, **out}
    if ties:                                                       # a cut that ties has done so by another name
        for k in ("ponytail", "braid", "bun", "rows"): out.pop(k, None)
    known = "length" in out
    out.update(whole.along)
    if isinstance(long := whole.more.get("length"), float): out["length"] = long
    elif long:
        base = out.get("length") if known else 33 if ties else 30 if long[1] > 1 else 13.5
        out["length"] = round(base*long[1], 1)
    if "volume" in whole.more: out["volume"] = round(out.get("volume", 1)*whole.more["volume"], 2)
    said = whole.out
    if 0 < said.get("curl", 0) < out.get("curl", 0) > 1: said = {k: v for k, v in said.items() if k != "curl"}      # a curly afro is no less an afro
    out.update(said)
    if out.get("shaved") == 1 and "strip" not in out: out.setdefault("length", 13)
    if ties:
        out.setdefault("length", 33 if ties[0]["like"] in ("tail", "braid", "twist", "french", "dutch", "braids", "twists", "locs") else 28 if ties[0]["like"] != "rows" else 10)
        out["tie"] = ties
        if ties[0]["like"] == "locs": out["clump"] = .9
    if whole.colors:
        out["color"] = whole.colors[0]
        for c in whole.colors[1:]: out["color"] = mixed(out["color"], c)
        out["color"] = tone(out["color"], whole.tone)
    elif whole.tone: out["color"] = tone(COLORS["brown" if whole.tone == "dark" else "blonde"], whole.tone)
    if whole.tint: out["color"] = mixed(out.get("color", COLORS["brown"]), whole.tint, .3)
    return out


def tied(name, more, said):
    """One tie from its noun and the words before it."""
    q = dict(TIED[name])
    if kind := said.get("kind"): q["like"] = kind
    if q["like"] in ("braid", "twist") and (said.get("patches") or more and said.get("count", 9 if q["like"] == "twist" else 2) > 4): q["like"] += "s"
    if q["like"] in ("locs", "braids", "twists") and "count" in said and said["count"] > 4: q["patches"] = said["count"]
    elif q["like"] == "rows":
        if said.get("count", 1) < 1:
            from .schema import Problem
            raise Problem("hair", "Give at least one cornrow")
        if "count" in said: q["count"] = said["count"]
    elif said.get("count") or q.pop("two", 0) or more and q["like"] in ("bun", "braid", "tail", "twist", "french", "dutch"): q["count"] = said.get("count", 2)
    q.pop("two", None)
    if "at" in said and q["like"] not in ("rows", "crown"): q["at"] = said["at"]
    for k in ("strands", "take", "lay"):
        if k in said: q[k] = said[k]
    if "size" in said and q["like"] == "bun": q["size"] = 3.4*said["size"]
    elif "size" in said or "heavy" in said: q["wide"] = 1.05*(said.get("size") or dict(thick=1.35, thin=.7)[said["heavy"]])
    return q


def spread(q):
    """Two of one kind sit left and right of the head, more go round it."""
    q = dict(q)
    count = q.pop("count", 1) if q["like"] != "rows" else 1
    at = q.get("at")
    if q["like"] in ("french", "dutch") and count > 1: return [{**q, "over": "sides" if count == 2 else "back", **({} if count == 2 else dict(count=count))}]
    if q["like"] in ("locs", "braids", "twists", "crown", "rows"): return [q]
    if at == "side": q["at"] = [60, 5]
    if at == "space": q["at"] = "high"
    if count < 2: return [q]
    up = {"space": 55, "high": 48, "crown": 60, "low": -8, "nape": -16}.get(at, 14)
    if count == 2: ways = (90, -90) if up > 40 else (70, -70) if up > 0 else (38, -38)
    else: ways = [(i-(count-1)/2)*min(70, 260/count) for i in range(count)]
    size = dict(size=2.9) if q["like"] == "bun" and "size" not in q else {}
    return [{**q, **size, "at": [round(a), up]} for a in ways]


def tone(ink, how):
    c = [int(ink[i:i+2], 16) for i in (1, 3, 5)]
    if how == "dark": c = [.5*v for v in c]
    elif how in ("light", "pale", "bright"):                       # hair keeps its hue as it gets lighter, and goes to white only from there
        k = min(1.65, 225/max(c))
        c = [k*v+.45*(1.65/k-1)*(235-k*v) for v in c]
    elif how == "ash": c = [.7*v+.3*sum(c)/3 for v in c]
    return "#%02x%02x%02x" % tuple(int(max(0, min(255, v))) for v in c)


def mixed(a, b, much=.5): return "#%02x%02x%02x" % tuple(int((1-much)*int(a[i:i+2], 16)+much*int(b[i:i+2], 16)) for i in (1, 3, 5))


ALIKE = dict(gray="grey", mustache="moustache")                    # two spellings of one field


def styled(value, notice=None):
    """Hair as somebody gives it, a length, a colour, words or fields, as fields."""
    if isinstance(value, bool) or value is None: return {}
    if isinstance(value, (int, float)): return dict(length=value)
    if isinstance(value, str): return dict(color=value) if value.startswith("#") and len(value) == 7 else read(value, notice)
    q = {ALIKE.get(k, k): v for k, v in value.items() if k != "like"}
    base = styled(value.get("like"), notice)
    if "tie" in q: base = {k: v for k, v in base.items() if k not in HOLDS}
    q = {**base, **q}
    if q.get("tie"): q["tie"] = tie_fields(q["tie"])
    if isinstance(f := q.get("fringe"), str): q["fringe"] = read(f if f.endswith(("fringe", "bangs")) else f+" fringe").get("fringe", False)
    if isinstance(f, dict) and f.get("like", "blunt") not in ("blunt", "curtain", "wispy"):
        from .schema import Problem
        raise Problem("hair.fringe.like", "Choose blunt, curtain or wispy for the fringe")
    return q


HOLDS = {"tie", "bun", "ponytail", "braid", "rows"}                # the ways to say that hair is tied
FACE = {"color", "grey", "beard", "moustache", "stubble", "beardColor", "hairline", "recession"}      # what a haircut leaves alone


def restyled(old, new):
    """What somebody wears once `new` is said of their hair. A field changes that field, one that is None takes it away, and one tie takes
    the place of another. A cut, in words or as `like`, is a new head of hair and leaves only the colour and the beard."""
    old, said = styled(old), styled(new)
    words = new.get("like") if isinstance(new, dict) else new
    if words is not None and "length" in styled(words): old = {k: v for k, v in old.items() if k in FACE}
    elif "tie" in said or any(said.get(k) for k in HOLDS): old = {k: v for k, v in old.items() if k not in HOLDS | {"locks"}}
    return {k: v for k, v in {**old, **said}.items() if v is not None}


def sculpted(doc):
    """What somebody made into a sculpture wears: the hair of its part, as that is now, and of the person only what the part says nothing of."""
    own, part = doc["who"].get("hair", {}), next((q for q in doc["parts"].values() if q.get("grow") == "hair"), dict(length=0))
    return dict(length=8)|{k: v for k, v in own.items() if k not in FIELDS or k in ("color", "hairline", "recession")}|styled({k: v for k, v in part.items() if k in FIELDS | {"count", "width"}})|dict(grey=0)


def tie_fields(value):
    """One tie or several, in words or fields, as rows for plan()."""
    from .schema import Problem
    out = []
    for q in value if isinstance(value, list) else [value] if value else []:
        said = q if isinstance(q, str) else q.get("like", "tail")
        if said in KNOTS: rows = [dict(like=said)]
        else:
            rows = read(said).get("tie")
            if not rows:
                raise Problem("hair.tie", f"\"{said}\" ties nothing. Try high ponytail, low bun, two braids, "+", ".join(KNOTS))
        out += [{**row, **({} if isinstance(q, str) else {k: v for k, v in q.items() if k != "like"})} for row in rows]
    for row in out:
        for key in ("size", "wide", "length"):
            if row.get(key, 0) < 0: raise Problem("hair.tie."+key, f"Give {key} in cm, zero or more")
        if isinstance(line := row.get("over"), list) and all(p == line[0] for p in line):
            raise Problem("hair.tie.over", 'Give a line with distinct points in cm, or try "middle"')
        for key, choices in (("at", PLACES), ("over", OVER), ("take", ("all","top","back","front","left","right","sides")),
                             ("lay", ("loose","twist","braid")), ("end", ("fall","wind","stop"))):
            if isinstance(word := row.get(key), str) and word not in choices:
                raise Problem("hair.tie."+key, f"Unknown {key} \"{word}\". Choose "+", ".join(choices))
        if row.get("end") == "stop" and "over" not in row and "over" not in KNOTS[row["like"]]:
            raise Problem("hair.tie.end", 'Give the line where the hair stops, such as over="middle", or use end="fall"')
    return out
