"""The guide from pictures taken all round someone to a figure that moves. One command does all of it:

    ./run.sh agent bring FOLDER

The names say which side each picture shows, such as `front.jpg`, `right-90.jpg` or `back_left_135.png`. Ashen works out
the rest, says which side it has not seen and hands over the words to have that picture drawn."""
from hashlib import sha256
from io import BytesIO
from itertools import chain, count, islice
import json
from pathlib import Path
import re
from types import SimpleNamespace
import unicodedata

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from . import around, kit, lean, mane, muscles, overlay, sight, touch
from .around import MOST, WORDS, Around, Limb, side_of, tip_of, turned
from .models import HERE, INSIDE, moved
from .pictures import opened
from .schema import Problem
from .shared import font, local, put, said, slug, whole
from .threads import together

VERSION = 22                                     # a figure made by an older one is made again
KINDS = (".png", ".jpg", ".jpeg", ".webp")
ROUND = (0, 45, 90, 135, 180, -135, -90, -45)      # the sides that make a good set
WIDEST, HEADS = 60, 32                            # degrees between two whole pictures, and between two of the head, before one more is worth having

LOOK = re.compile(r"looks?[-_ ]+(?=\w)", re.I)       # look-joy.png is no side but what its face does


def side_name(p):
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", p.stem)+".jpg"


def looks_in(folder, sides=()):
    """The pictures of looks in a folder by their words, `say_A` for a sound."""
    out = {}
    for p in sorted(folder.iterdir()):
        if not p.is_file() or p.suffix.lower() not in KINDS or not (m := LOOK.match(p.stem)) or side_name(p) in sides: continue
        word = unicodedata.normalize("NFC", p.stem[m.end():]).lower()
        w = re.sub("_+", "_", "".join(c if c.isalnum() or unicodedata.category(c).startswith("M") else "_" for c in word)).strip("_")
        if w.startswith("say_"): w = "say_"+w[4:].upper()
        if not w or w in out: raise Problem("picture", f"Give each look a word of its own in {folder.name}. Check {p.name}")
        out[w] = p
    return out


def pictures_in(folder, sides=()):
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in KINDS and not p.name.startswith(".") and (side_name(p) in sides or not LOOK.match(p.stem) and not re.search(r"contact.?sheet|thumbnail|preview|\d.?views?", p.name, re.I)))


def shown(stem):
    """The side a name says. One from straight above needs to say none."""
    return 0. if (a := side_of(stem)) is None and tip_of(stem) > 80 else a


def given(folder):
    """The pictures of a folder when they show one thing from all round, by the sides in their names. None when they do not."""
    files = [p for p in pictures_in(folder) if not p.name.startswith(touch.START)]; sides = {p: shown(p.stem) for p in files}; told = {round(turned(a)/20) % 18 for a in sides.values() if a is not None}
    # A few pictures count when every name says a side. One alone has to say it as a word of its own, or background.jpg would be the back of someone.
    return sides if len(told) > 3 and sum(a is not None for a in sides.values()) >= .7*len(files) or told and None not in sides.values() and (len(told) > 1 or re.search(rf"(?<![a-z])({'|'.join(WORDS)})(?![a-z])", files[0].stem.lower())) else None


def words(side):
    a = abs(round(side)); way = "right" if side > 0 else "left"
    if a < 8: return "straight from the front"
    if a > 172: return "straight from behind"
    if 82 <= a <= 98: return f"in exact side profile, facing the {way} edge of the picture"
    return f"turned {a} degrees from the camera towards the {way} edge of the picture"+(", so we see mostly the back" if a > 98 else "")


def saved(side, close=False):
    """A file name that says its side."""
    a = abs(round(side)); return ("close-" if close else "")+("front-0" if a < 1 else "back-180" if a > 179 else f"{'right' if side > 0 else 'left'}-{a}")+".jpg"


def to_draw(sides, close=False, out=True):
    """One entry for each picture to have drawn: its side, the words for it and the name to save it under."""
    return [dict(side=round(a), save_as=saved(a, close), draw=ask_for(a, close, out)) for a in sides]


def ask_for(side, close=False, out=True):
    """What to tell an image tool so it draws the side that is missing."""
    body = "Head and shoulders, the same size in the frame as the other close pictures." if close else "The whole figure from the hair to the soles with a small margin, portrait format. Standing upright, "+("both arms straight and held out to the sides at 45 degrees, hands open with the palms to the front, fingers together, feet shoulder-width apart, so the backdrop shows between the arms and the body and between the legs." if out else "arms and legs exactly as in the other pictures.")
    return f"The same person as in the pictures I give you, seen {words(side)}. Nothing else changes, as if only the camera walked round: the same face, hair, clothes and light. {body} Level camera far away with a long lens. Plain dark backdrop, no floor, no shadow, no text."


LOOKS = {"closed": "Both eyes gently shut, the mouth unchanged", "joy": "A happy open smile with the upper teeth showing, cheeks up", "surprise": "Astonished, brows up, eyes wide, mouth open", "sad": "Sad, inner brows up, corners of the mouth down", "anger": "Angry, brows down and together, lips pressed",
         "say_A": "In the middle of the word father, as said in a quiet chat, the mouth no wider open than that, never posed, everything above the nose unchanged", "say_E": "In the middle of the word see, as said in a quiet chat, never posed, everything above the nose unchanged", "say_O": "In the middle of the word go, as said in a quiet chat, lips softly round, never posed, everything above the nose unchanged", "say_M": "Saying m, lips gently pressed together, no smile, everything above the nose unchanged"}      # what to ask for first. Any other word works as well


def looks_to_draw(front, has):
    """Pictures an image tool can make of the face from the front, which teach the figure its own looks."""
    return [dict(save_as=f"look-{w.replace('_', '-')}.jpg", over=str(front), draw=f"Edit exactly this picture, and start from this one every time. Only the face moves. {what}. Head, size, framing, camera, hair, glasses, clothes, light and backdrop stay as they are, and it stays the same person.") for w, what in LOOKS.items() if w not in has]


def between(pictures):
    """The widest gaps in the pictures of the head, each with the two it lies between: an image tool draws the middle of two far better than a side it has only words for."""
    near = sorted((q for q in pictures if q["close"]), key=lambda q: q["side"]); out = []
    for a, b in zip(near, near[1:]+near[:1]):
        wide = (b["side"]-a["side"]) % 360 or 360
        if HEADS < wide < 180: side = turned(a["side"]+wide/2); out.append((wide, dict(side=round(side), save_as=saved(side, True), draw=f"The view exactly halfway between {a['name']} and {b['name']}, which I give you. Nothing else changes: the same person, face, hair, clothes, light and backdrop, the same size in the frame, level camera.")))
    return [q for _, q in sorted(out, key=lambda q: -q[0])][:MOST-len(pictures)][:4]


def at_odds(pictures):
    """The pictures that show something else than the rest: other colours or light, or another shape. Each with the two beside it, to have it drawn again to match."""
    out = []
    for close in (False, True):
        some = sorted((q for q in pictures if q["close"] == close and "differ" in q), key=lambda q: q["side"])
        if len(some) < 4: continue
        usual = {k: float(np.median([q["differ"][k] for q in some])) for k in ("colour", "shape")}
        for i, q in enumerate(some):
            what = [word for k, word, least, times in (("colour", "other colours or light", .22, 2.), ("shape", "another pose or shape", .07, 3.)) if q["differ"][k] > max(least, times*usual[k])]
            if what: a, b = some[i-1]["name"], some[(i+1) % len(some)]["name"]; out.append((max(q["differ"].values()), dict(side=round(q["side"]), save_as=q["name"], shows=" and ".join(what), draw=f"Edit {q['name']} so it shows exactly the same person as {a} and {b}, the views to either side of it, which I give you as well: the same face and expression, hair, clothes, pose, colours and light. Keep its angle, its size and its place in the frame.")))
    return [q for _, q in sorted(out, key=lambda q: -q[0])][:4]


def armless(pictures, names):
    """The side views once more without the arms, so that what hangs behind an arm is seen."""
    out = []
    for way in (90, -90):
        some = [q for q in pictures if not q["close"] and abs(turned(q["side"]-way)) < 20]
        if some and not any(re.search(r"bare|no.?arms", q["name"], re.I) for q in some):
            q = min(some, key=lambda q: abs(turned(q["side"]-way))); out.append(dict(side=round(q["side"]), save_as=f"no-arms-{'right' if way > 0 else 'left'}-{abs(round(q['side']))}.jpg", draw=f"Edit {q['name']}. Take both arms and hands away, and draw the clothes, hip and belt that were behind them. Change nothing else: the same figure, angle, size, place in the frame, light and backdrop."))
    return out if len(names)+len(out) <= MOST else []


def sided(here, name):
    """The side a new picture shows. One drawn over a view of Ashen's own has the side of that view."""
    if name.startswith(touch.START):
        if (c := touch.camera(here, name)) is None: raise Problem("picture", f"{name} is not the name of a view to draw over. Give what you had drawn the name in `save_as`, or another one that says its side")
        return float(c["side"])
    return shown(Path(name).stem)


def counted(here, reading):
    """The set without the touch-ups that rest on a whole picture which is gone. They count again when it is back."""
    return {**reading, "around": {n: a for n, a in reading["around"].items() if not touch.gone(here, n, reading["around"])}}


def key(here, reading):
    reading = counted(here, reading); reading = {**reading, "around": {n: a for n, a in reading["around"].items() if n not in touch.posed(here, reading["around"])}}      # an arm that goes up changes nothing of how it stands
    h = sha256(json.dumps([VERSION, reading["around"], *filter(None, [reading.get("worn")])], sort_keys=True).encode()); [h.update((here/"around"/n).read_bytes()) for n in sorted(reading["around"])]; [h.update(json.dumps(c).encode()) for n in sorted(reading["around"]) if (c := touch.camera(here, n))]; return h.hexdigest()


def load(here, reading, tell=lambda *a: None):
    """The figure of a folder, made once and kept."""
    reading = counted(here, reading); code, file = key(here, reading), here/"worn.npz"
    if file.is_file():
        with np.load(file) as z:
            if str(z["key"]) == code: return kept(here, z, reading)
    if (old := here/"before"/"worn.npz").is_file():                      # the one before, when the pictures are as they were then
        with np.load(old) as z: same = str(z["key"]) == code
        if same: swapped(here); return load(here, reading, tell)
    if not hasattr(around.native(), "ashen_picture_notice"): raise Problem("picture", "A figure from several pictures needs a Mac, which finds the figure in each picture by itself. Here bring in one picture at a time")
    names = sorted({*reading["around"]}-{*touch.posed(here, reading["around"])}); some = dict(zip(names, together(lambda n: around.Picture(here/"around"/n, reading["around"][n]), names)))
    for n, q in some.items():
        if (c := touch.camera(here, n)): q.over, q.side, q.tip = c, float(c["side"]), float(c["tip"])
    empty = [n for n, q in some.items() if q.empty]
    if empty: raise Problem("set", f"Nothing stands out from the backdrop in {', '.join(empty)}. Use a plainer picture, or leave it out with set {json.dumps({empty[0]: None})}")
    if all(q.close or q.tip or q.over for q in some.values()): raise Problem("picture", "All of these are cut off below. Add pictures that show the whole figure, from top to toe")
    out, coats, order, found, field = around.dressed(some, tell, reading.get("worn", ())); made = dict(out=out, coats=coats, field=field, bare=any(q.bare for q in some.values())); figure = Around(made, reading.get("height", 1.7))
    if not any(q.found.get("people") or q.found.get("faces") for q in some.values()) and np.median([q["shape"] for q in out["differ"].values()]) > .07:      # of what the pictures show, this much is missing from the solid they make together
        raise Problem("picture", f"There is no person in these pictures, and they do not fit together as one character or thing seen from all round. Use pictures of the same thing, as upright and as large in every one. Put right a side that was read wrong with set, such as {json.dumps({min(names): round(reading['around'][min(names)])})}, with null to leave one out. For a video of these pictures run ./run.sh agent film FOLDER")
    if (here/"overlay.npz").is_file() and (here/"fit.json").is_file() and file.is_file(): swapped(here)      # the one so far stays beside it, so going back takes no time
    file.unlink(missing_ok=True); [old.unlink(missing_ok=True) for old in (here/"fit.json", here/"lean.npz", here/"mane.npz", here/"still.npz", here/"raised.npz", *here.glob("raised-[0-9][0-9].png"), *here.glob("coat-[0-9][0-9].png"))]      # the file that names them goes first and comes last, so half a coat never counts
    overlay.written(here, code, some, found); together(lambda i: put(here/f"coat-{i:02d}.png", Image.fromarray(coats[i]), compress_level=1), range(len(coats))); limbs = [dict(name=l.name, on=l.on, joints=l.joints.tolist(), radii=l.radii.tolist()) for l in out["limbs"]]
    seen = [dict(name=n, side=out["differ"][n].pop("side"), close=bool(some[n].close), differ=out["differ"][n], **({"above": True} if some[n].tip or some[n].over else {}), **({"alone": True} if some[n].bare and n not in found["twins"] else {})) for n in order]
    chin = float(out["face"][:, 2].min()) if len(out["face"]) else np.nan
    join = dict(zip(("join", "tags"), (np.frombuffer(j[0], "u1"), j[1]))) if (j := figure.rest.join) is not None else {}
    with whole(file) as new: np.savez(new, key=code, height=figure.height, by_hand=figure.by_hand, chin=chin, limbs=json.dumps(limbs), pictures=json.dumps(seen), wears=json.dumps(out["wears"]), bind=figure.bind, **join, **({f"cloth.{k}": v for k, v in figure.drape.d.items()} if figure.drape else {}), **{k: out[k] for k in ("p", "n", "f", "colour", "seen", "start", "even", "rings", "skin", "piece")})
    figure.wears = out["wears"]; figure.pictures = seen; figure.chin = chin if chin == chin else None
    return figure


def swapped(here):
    """The figure and the one before it change places. The file that names the coats goes first and comes last."""
    old = here/"before"; old.mkdir(exist_ok=True); names = lambda at: [p.name for p in (at/"worn.npz", at/"still.npz", at/"raised.npz", *sorted(at.glob("raised-[0-9][0-9].png")), at/"overlay.npz", at/"lean.npz", at/"mane.npz", at/"fit.json", at/"overlay.png", *sorted(at.glob("coat-[0-9][0-9].png"))) if p.is_file()]; mine, theirs = names(here), names(old); aside = here/"aside"; aside.mkdir(exist_ok=True)
    for n in mine: (here/n).replace(aside/n)
    for n in reversed(theirs): (old/n).replace(here/n)
    for n in mine: (aside/n).replace(old/n)
    aside.rmdir()


def laid_looks(here, name, figure):
    """Every picture of a look over the figure with that look, from where its face was taken."""
    words_ = list(figure.face.looks); front = figure.face.front; laid = overlay.Laid(here, name, figure); drawn = laid.drawn([front]*len(words_), feel=words_); x, y = laid.marks[front].T; cx, cy, m = x.min()/2+x.max()/2, y.min()/2+y.max()/2, .72*max(np.ptp(x), np.ptp(y)); box = [int(v) for v in (cx-m, cy-1.15*m, cx+m, cy+m)]
    a = min(320, 1900//len(words_)); b = int(a*2.15/2); page = Image.new("RGB", (a*len(words_), 2*b+26)); d = ImageDraw.Draw(page)
    for i, w in enumerate(words_): page.paste(Image.open(here/"looks"/f"{w}.jpg").convert("RGB").resize(laid.picture(front).shape[1::-1], Image.LANCZOS).crop(box).resize((a, b), Image.LANCZOS), (i*a, 0)); page.paste(Image.fromarray(drawn[w][0]).crop(box).resize((a, b), Image.LANCZOS), (i*a, b)); d.text(((i+.5)*a, 2*b+20), w, font=font(15, w), fill="white", anchor="ms")
    return page


def fitted(here, name, figure, say):
    """How well it lies over its pictures, what is off, and whether it was better before."""
    if not (here/"overlay.npz").is_file(): return {}
    file, page = here/"fit.json", here/"overlay.png"; now = said(file) if file.is_file() else None
    if now and not page.is_file(): laid = overlay.Laid(here, name, figure); laid.last = laid.drawn(sorted({q["picture"] for q in now["found"]})) if now["found"] else {}; put(page, laid.page(now["found"]))      # one kept before its page was kept with it
    if now is None:
        if (here/"mane.npz").is_file(): (here/"mane.npz").unlink(); figure = load(here, said(here/"reading.json"))      # what the pictures are held against is the figure as it came from them
        laid = overlay.Laid(here, name, figure)
        shades, even, glow = laid.relit(), laid.lit(), laid.rimmed()
        if shades is not None or even is not None or glow is not None:
            with np.load(here/"worn.npz") as z: all_ = {k: z[k] for k in z.files}
            if shades is not None: all_["seen"]["see"], all_["colour"] = np.round(shades[0]), shades[1]
            if even is not None: all_["even"] = even
            if glow is not None: all_["seen"]["own"][:, 0, 3] = glow
            with whole(here/"worn.npz") as new: np.savez(new, **all_)
        laid.leans(); crisp, swing = laid.crisped(), laid.swung()
        if crisp or swing is not None:
            with np.load(here/"worn.npz") as z: all_ = {k: z[k] for k in z.files}
            if crisp: all_["crisp"] = crisp
            if swing is not None: all_["seen"]["own"][:, 1], all_["swing"] = swing
            with whole(here/"worn.npz") as new: np.savez(new, **all_)
        found, fit = laid.judged(); put(page, laid.page(found)); now = dict(fit=fit, each=laid.each, found=found, around={n: a for n, a in said(here/"reading.json")["around"].items()}); put(file, json.dumps(now)+"\n")
    out = dict(fit=now["fit"], found=[{k: v for k, v in q.items() if k != "at"} | {"closer": say(near=q["near"])} for q in now["found"]], overlay=str(page)); [q.pop("near") for q in out["found"]]; old = here/"before"/"fit.json"
    if old.is_file():
        was = said(old); both = [n for n in now["each"] if n in was["each"]]
        if len(both) > 3:
            a, b = ({k: float(np.mean([e["each"][n][k] for n in both])) for k in ("line", "light", "sharp", "torn") if all(k in o["each"][n] for o in (was, now) for n in both)} for e in (was, now)); value = lambda q: q["line"]+6*q["light"]+1.5*(1-q["sharp"])+.1*q.get("torn", 0); worse = value(b)/max(value(a), 1e-6)-1; out["before"] = {k: round(v, 3) for k, v in a.items()}
            if worse > .02: change = {n: None for n in now["around"] if n not in was["around"]} | {n: q for n, q in was["around"].items() if now["around"].get(n, 999) != q}; out["worse"] = dict(why=f"It lies {worse*100:.0f}% further from the pictures than the figure before did. Look at `overlay`, and if you do not see why this one is better, go back. That one is still here, so it takes no time.", **({"change": say(set=change)} if change else {}))
    return out


def kept(here, z, reading):
    z = mane.worn(here, z)
    out = {k: z[k] for k in ("p", "n", "f", "colour", "seen", "start", "even", "rings", "piece")}; out["skin"] = int(z["skin"]); out["mane"] = int(z["mane"]) if "mane" in z else 0; out["crisp"] = float(z["crisp"]) if "crisp" in z else 0.; out["swing"] = int(z["swing"]) if "swing" in z else 0; out.update({"acts": z["acts"], "does": json.loads(str(z["does"]))} if "acts" in z else {}); out["limbs"] = [Limb(q["name"], {k: q[k] for k in ("on", "as", "goes") if k in q}, np.array(q["joints"]), np.array(q["radii"])) for q in json.loads(str(z["limbs"]))]
    figure = Around(dict(out=out, coats=together(lambda p: np.asarray(Image.open(p)), sorted(here.glob("coat-[0-9][0-9].png"))), bind=z["bind"], height=float(z["height"]) if "height" in z else None, **(dict(by_hand=bool(z["by_hand"])) if "by_hand" in z else {}), **(dict(join=(z["join"].tobytes(), z["tags"])) if "join" in z else {}), cloth={k[6:]: z[k] for k in z if k.startswith("cloth.")}, bare=any(re.search(r"bare|no.?arms", q["name"], re.I) for q in json.loads(str(z["pictures"])))), reading.get("height", 1.7)); figure.pictures = json.loads(str(z["pictures"])); chin = float(z["chin"]) if "chin" in z else np.nan; figure.chin = chin if chin == chin else None
    figure.wears = json.loads(str(z["wears"])) if "wears" in z else None
    figure.coat.raised = touch.kept(here, len(out["p"]), touch.told(here, str(z["key"]), touch.posed(here, reading["around"]))) if figure.rest.join is not None else None
    if (here/"lean.npz").is_file():
        with np.load(here/"lean.npz") as d: figure.lean = lean.Lean({k: d[k] for k in d.files if k != "names"}, figure)
    return figure


def gaps(pictures, close):
    """The sides nobody has seen, widest first: the middle of each gap and how wide it is. One drawn without arms shows no arm from its side, unless the one it was drawn over is there too."""
    a = sorted(q["side"] for q in pictures if q["close"] == close and not q.get("alone"))
    if not a: return []
    return sorted(((turned(x+((y-x) % 360 or 360)/2), (y-x) % 360 or 360) for x, y in zip(a, a[1:]+a[:1])), key=lambda g: -g[1])


def close_to(im):
    """A picture without the empty set above and below what stands in it."""
    a = np.asarray(im, float); lit = np.flatnonzero(np.abs(a-a[:, :3].mean(1, keepdims=True)).sum(2).max(1) > 90); return im.crop((0, max(0, lit[0]-20), im.width, min(im.height, lit[-1]+20))) if len(lit) else im


def beside(name, figure, here, moves):
    """Every whole picture over the figure from the same side, the head large beside its pictures, the arms raised as seen from all round, then the figure in motion."""
    from .figures import stage, views
    from .render import glimpse
    from .scene import Shot
    some = sorted((q for q in figure.pictures if not q["close"] and not q.get("above")), key=lambda q: q["side"]); some = [some[i] for i in np.unique(np.linspace(0, len(some)-1, min(6, len(some))).round().astype(int))]
    plan = stage(name, figure, [{"life": 0} for _ in some]); far = -plan["camera"]["eye"][1]
    for i, q in enumerate(some): item = plan["objects"][f"figure_{i}"]; item["rotation"] = [0, 0, q["side"]-float(np.degrees(np.arctan2(item["position"][0], far)))]      # turned so the lens sees exactly that side
    drawn = close_to(glimpse(Shot(plan), at=0, size="hd", quality="film"))
    wide = drawn.width/len(some); shown = [ImageOps.contain(Image.open(here/"around"/q["name"]).convert("RGB"), (int(wide)-6, 600)) for q in some]; top = Image.new("RGB", (drawn.width, max(i.height for i in shown)+26)); d = ImageDraw.Draw(top)
    for i, (q, im) in enumerate(zip(some, shown)): top.paste(im, (int((i+.5)*wide-im.width/2), 0)); n = Path(q["name"]).stem; d.text(((i+.5)*wide, top.height-6), f"{n if len(n) < 20 else n[:8]+'..'+n[-9:]}, {q['side']:.0f}°", font=font(15, n), fill="white", anchor="mb")
    def drawn_at(spots, step, high, at=0, part=(0, 1)):
        """The figure once for every one of these, side by side and as large as the page is wide, about one height."""
        plan = stage(name, figure, spots); [o.update(position=[round((i-(len(spots)-1)/2)*step, 4), *o["position"][1:]]) for i, (o, q) in enumerate(zip((plan["objects"][f"figure_{i}"] for i in range(len(spots))), spots))]
        far = float(len(spots)*step/(16/9)/2/np.tan(np.radians(6))); z = round(high*figure.height, 4); plan["camera"].update(eye=[0, round(-far, 4), z], target=[0, 0, z], fov=12)
        for i, q in enumerate(spots): plan["objects"][f"figure_{i}"]["rotation"] = [0, 0, q["rotation"][2]-float(np.degrees(np.arctan2((i-(len(spots)-1)/2)*step, far)))]
        im = glimpse(Shot(plan), at=at, size="hd", quality="film"); return im.crop((0, int(im.height*part[0]), im.width, int(im.height*part[1])))
    def named(im, said):
        d = ImageDraw.Draw(im); [d.text((im.width*(i+.5)/len(said), im.height-8), s, font=font(17), fill="white", stroke_width=3, stroke_fill="black", anchor="mb") for i, s in enumerate(said)]; return im
    rows = [top, drawn]
    if "head" in figure.named:
        near = [q for q in figure.pictures if q["close"] and not q.get("above")]; faces = sorted({min(near, key=lambda q: abs(turned(q["side"]-a)))["name"]: 0 for a in (-90, -45, 45, 90)}) if near else []; faces = sorted((q for q in near if q["name"] in faces), key=lambda q: q["side"]); sides = [q["side"] for q in faces] if len(faces) > 2 else [-90, -45, 45, 90]; w = drawn.width/len(sides)
        if len(faces) > 2:
            tiles = Image.new("RGB", (drawn.width, int(w)))
            for i, q in enumerate(faces): im = ImageOps.exif_transpose(Image.open(here/"around"/q["name"])).convert("RGB"); tiles.paste(ImageOps.fit(im, (int(w)-6, int(w)), centering=(.5, .2)), (int(i*w)+3, 0))
            rows.append(named(tiles, [f"your picture, {a:.0f}°" for a in sides]))
        rows.append(named(drawn_at([{"life": 0, "rotation": [0, 0, a]} for a in sides], .27*figure.height, .885, part=(.27, 1)), ["the figure, close"]*len(sides)))
    if "cheer" in figure.mover.can(): rows.append(named(drawn_at([{"life": 0, "rotation": [0, 0, a], "do": "cheer"} for a in (0, 90, 180, -60)], .52*figure.height, .86, .42, (.24, 1)), ["arms up, from the front", "from the right", "from behind", "from the left"]))
    rows.append(views(name, figure, moves)[1]); page = Image.new("RGB", (drawn.width, sum(r.height for r in rows))); y = 0
    for r in rows: page.paste(r, (0, y)); y += r.height
    return page


def known(name):
    """What is written down of a figure from several pictures, with its paths as they are now."""
    from .figures import HOME
    file = HOME/name/"reading.json"; return moved(said(file), INSIDE, HERE) if file.is_file() else None


def called(path, *, existing=False):
    """The name of the figure of a folder: the one it has, or the first that is free. Another folder of the same name keeps its own."""
    from .figures import HOME
    whole = str(path.resolve()); base = slug(path.resolve().name, "figure"); names = [*islice(chain((base, f"{base[:33]}-around"), (f"{base[:30]}-around-{i}" for i in count(2))), 3+sum(1 for _ in HOME.glob("*/reading.json")))]; has = {n: known(n) for n in names}
    found = next((n for n in names if has[n] and "around" in has[n] and has[n].get("from") == whole), None)
    return found if found or existing else next(n for n in names if has[n] is None)


def copied_picture(p):
    try: im = opened(p).convert("RGBA")
    except Exception: raise Problem("picture", f"{p.name} is damaged, or not a picture Ashen can read. Put a PNG, JPEG or WebP in its place, or take it out of the folder") from None
    im = Image.alpha_composite(Image.new("RGBA", im.size, "black"), im).convert("RGB"); im.thumbnail((2048, 2048), Image.LANCZOS)
    data = BytesIO(); im.save(data, "JPEG", quality=96, subsampling=0); return data.getvalue()


def keep_looks(here, looks, was):
    """Only an unchanged copy we wrote can be replaced or taken away. Keep its predecessor."""
    folder = here/"looks"; old = here/"before"/"looks"; copies = {}; save = {}; move = []
    for w, data in zip(looks, together(copied_picture, looks.values())):
        p = folder/f"{w}.jpg"; key = sha256(data).hexdigest()
        if p.is_symlink(): raise Problem("picture", f"{p} is a link. Put a real picture in its place")
        if p.exists():
            now = sha256(p.read_bytes()).hexdigest()
            if now == key: copies[w] = key if was.get(w) == key else None; continue
            if was.get(w) != now: raise Problem("picture", f"{p} is not an unchanged copy. Move it aside or give the new look another name")
        copies[w] = key; save[p] = data
    for p in folder.glob("*.jpg"):
        if p.is_symlink() or not p.is_file() or not (key := was.get(p.stem)) or copies.get(p.stem) == key: continue
        if sha256(p.read_bytes()).hexdigest() == key: move.append(p)
    if move:
        old.mkdir(parents=True, exist_ok=True)
        for p in move:
            to = old/p.name
            if to.exists() or to.is_symlink(): to = next(q for i in count(2) if not (q := old/f"{p.stem}-{i}.jpg").exists() and not q.is_symlink())
            p.replace(to)
    folder.mkdir(exist_ok=True)
    for p, data in save.items(): put(p, data)
    return copies


def advance(source, name, change=None, height=None, way="cli", ask=None, tell=lambda *a: None, near=None):
    """Take a folder of pictures, or the figure made of it, one step further."""
    from .figures import HOME
    path = Path(source).expanduser(); fresh = path.is_dir(); here = local(HOME/name); file = here/"reading.json"; say = lambda **q: ask("bring", picture=name, **q); reading = known(name)
    if near is not None and "hair" in (change or {}): raise Problem("near", "Change the hair first, then bring the figure again with --near")
    if link := next((p for p in (here/"around", here/"over", here/"looks", here/"before", here/"aside", here/"before"/"looks", here/"before-eyes") if p.is_symlink()), None): raise Problem("figure", f"{link} is a link, and Ashen writes its own pictures there. Put a real folder in its place")
    old = dict((reading or {}).get("around", {})); out = (reading or {}).get("without", []); sides = {*old, *out}; was = (reading or {}).get("looks")
    if not fresh and reading and reading.get("from") and Path(reading["from"]).is_dir(): path = Path(reading["from"]); fresh = bool(pictures_in(path, sides))      # by its name, with what has come into its folder since
    pending = {}
    if fresh:
        files = pictures_in(path, sides)
        if not files: raise Problem("picture", f"There are no pictures in {path.name}. Put a PNG, JPEG or WebP of each side in it, named by side, such as front-0.jpg, right-90.jpg and back-180.jpg")
        names = {side_name(p): p for p in files}
        if len(names) < len(files): raise Problem("picture", f"Two pictures in {path.name} have the same name before the ending. Give each a name of its own")
        changed = {n: p for n, p in names.items() if not reading or not (to := here/"around"/n).is_file() or to.stat().st_mtime < p.stat().st_mtime}
        pending = dict(zip(changed, together(copied_picture, changed.values())))
        reading = {"from": str(path.resolve()), "height": (reading or {}).get("height", 1.7), "around": {n: old[n] if n in old else sided(here, n) for n in names if n not in out}, "without": out, **({"worn": worn} if (worn := (reading or {}).get("worn")) else {}), **{k: reading[k] for k in ("hair",) if k in (reading or {})}}
    if height: reading["height"] = height
    if "hair" in (change := dict(change or {})):
        if not isinstance(hair := change.pop("hair"), bool): raise Problem("set.hair", "Use true for hair with a shape of its own, or false for hair as flat as it is painted")
        reading["hair"] = hair
    if "worn" in change: reading["worn"] = kit.rows(change.pop("worn"), reading.get("worn", []), {n: Image.open(BytesIO(pending[n]) if n in pending else here/"around"/n).size for n in reading["around"]})
    for n, q in change.items():
        match = [k for k in [*reading["around"], *reading["without"]] if n in (k, Path(k).stem) or Path(n).stem == Path(k).stem]
        if not match: raise Problem(f"set.{n}", "Name one of the pictures: "+", ".join(sorted(reading["around"])))
        if q is None: reading["around"].pop(match[0], None); reading["without"] = sorted({*reading["without"], match[0]})
        elif isinstance(q, (int, float)) and abs(q) <= 360: reading["around"][match[0]] = turned(q); reading["without"] = [k for k in reading["without"] if k != match[0]]
        else: raise Problem(f"set.{n}", "Give the side in degrees: 0 from the front, 90 facing the right edge of the picture, -90 the left, 180 from behind. null leaves the picture out")
    if not reading["around"]: raise Problem("set", f"That leaves no picture to work from. Take one back by giving its side in degrees, such as set {json.dumps({min(reading['without']): 0})}, or put more sides in the folder first")
    if fresh:
        (here/"around").mkdir(parents=True, exist_ok=True)
        if near is None: reading["looks"] = keep_looks(here, looks_in(path, sides), was or {})
        elif was is not None: reading["looks"] = was
        for n, data in pending.items(): put(here/"around"/n, data)
    if old: touch.dated(here, old)
    put(file, json.dumps(moved(reading, HERE, INSIDE), indent=1)+"\n"); sheet = here/"sheet.png"; unsaid = sorted(n for n, a in reading["around"].items() if a is None); answer = dict(figure=name, look=str(sheet), sides={n: a if a is None else round(a) for n, a in reading["around"].items()})
    if unsaid or len(reading["around"]) < 4 or sum(not n.startswith(touch.START) for n in reading["around"]) > MOST:
        names = sorted(reading["around"]); across = min(6, max(1, len(names))); page = Image.new("RGB", (across*300, -(-len(names)//across)*340)); d = ImageDraw.Draw(page)
        for i, n in enumerate(names): im = ImageOps.contain(Image.open(here/"around"/n), (292, 300)); x, y = i % across*300, i//across*340; page.paste(im, (x+(300-im.width)//2, y)); a = reading["around"][n]; d.text((x+150, y+320), f"{n}: {'which side?' if a is None else f'{a:.0f}°'}", font=font(15, n), fill="#ffd166" if a is None else "white", anchor="mm")
        put(sheet, page); few = len(names) < 4 and not unsaid; far = lambda a: min((abs(turned(a-b)) for b in reading["around"].values() if b is not None), default=180)
        if few: return dict(step="1 of 2: more sides", do=f"A figure takes at least 4 sides, best 8, and here {'is' if len(names) == 1 else 'are'} {len(names)}. Give each `draw` below to an image tool together with your pictures, save what it makes in the folder under `save_as`, and run `next`. If the arms hang in your own whole pictures, have those sides drawn too and leave yours out with null, so the arms are the same in all.",
                            pictures=to_draw([a for a in ROUND if far(a) > 25]), change=say(set={names[0]: None if len(names) > 1 else answer["sides"][names[0]]}), next=say(), ready=False, **answer)
        many = f"A figure takes up to {MOST} pictures and here are {len(names)}. "*(len(names) > MOST)
        return dict(step="1 of 2: say the sides", do=many+(f"Look at the sheet and give the side of {', '.join(unsaid)} in degrees with `change`: 0 from the front, 90 facing the right edge of the picture, -90 facing the left edge, 180 from behind. null leaves one out." if unsaid else "Leave some out with null."),
                    change=say(set={n: 90 if unsaid else None for n in unsaid or names[MOST:]}), next=say(), ready=False, **answer)
    figure = load(here, reading, tell); flat = [q for q in figure.pictures if not q.get("above")]; can = figure.mover.can(); liked = [m for m in ("walk", "wave", "dance", "look", "hop", "sway", "turn") if m in can][:4]
    if near is not None:
        if not (here/"overlay.npz").is_file(): raise Problem("near", "This figure was made before Ashen kept its cameras. Touch its pictures once and bring it in again")
        laid = overlay.Laid(here, name, figure); im, some = laid.closer(near); put(here/"near.png", im); share = getattr(laid, "share", None)
        tale = "Look at it: your picture, the figure from the same place, half of each, and both outlines, yellow for the picture and red for the figure. Lines that do not meet in the third show what is off."+(" Below them is its shape without paint. What is wrong there is shape, and what is wrong only above is paint, which comes from the pictures in the last field."+(" The two between are the figure before the last change." if (here/"before"/"worn.npz").is_file() else "") if share else f" Name one picture too, such as '{Path(some[0]).stem} {near}', to see the shape without paint, the figure before and which picture painted what.")
        parts = getattr(laid, "ranked", None)
        if parts: tale = "Look at all of it: each part of the body on your picture and beside it on the figure, the least alike first, with how unlike they are, from 0 to 1. Mind what is another shape, doubled, cut off or missing. A hand held another way in one picture is no fault. `parts` has a `closer` look at each."
        return dict(step="a closer look", do=tale, change=say(set=dict([min(answer["sides"].items())])), next=say(), ready=True, **{**answer, "look": str(here/"near.png")}, pictures=some, **({"painted": share} if share else {}), **({"parts": [dict(place=a, picture=n, unlike=f, closer=say(near=f"{Path(n).stem} {a}")) for f, n, a, _ in parts[:12]]} if parts else {}))
    fits = fitted(here, name, figure, say)
    if touch.lift(here, name, load(here, reading), key(here, reading), counted(here, reading)["around"], tell): figure = load(here, reading)
    if any([one(here, figure.saved_height, tell) for one in (sight.set_eyes, muscles.set_face)]+[mane.grow(here, reading.get("hair"), tell)]): figure = load(here, reading); can = figure.mover.can()
    put(sheet, beside(name, figure, here, liked)); better = []; odd = at_odds(flat); out = bool(figure.stance.get("turns")); arms = any("arm" in l.name for l in figure.limbs); near = [q for q in flat if q["close"]]
    wide = {c: [a for a, w in gaps(flat, c) if w > WIDEST][:3] for c in (False, True)}
    if odd: better.append(dict(why=f"{', '.join(q['save_as'] for q in odd)} {'does' if len(odd) == 1 else 'do'} not show the same as the pictures beside {'it' if len(odd) == 1 else 'them'}, so a seam can show where they meet. Have {'it' if len(odd) == 1 else 'them'} drawn again to match, or leave {'it' if len(odd) == 1 else 'them'} out with null.", pictures=odd))
    if arms and not out: better.append(dict(why="The arms hang against the body, so what is behind them is guessed when they lift. Have the whole figure drawn anew with the arms held out, and put these in place of the whole pictures you have.", pictures=to_draw(ROUND)))
    elif wide[False]: better.append(dict(why=f"No picture shows the whole figure {' or '.join(words(a) for a in wide[False])}. What only shows from there is guessed from the ones beside it, and can come out blurred or misshapen.", pictures=to_draw(wide[False], out=out)))
    if not near and arms: better.append(dict(why="Close pictures of the head keep the face sharp in a close shot.", pictures=to_draw([a for a in ROUND if abs(a) <= 90], True)))
    elif wide[True]: better.append(dict(why="Nobody has seen these sides of the head.", pictures=to_draw(wide[True], True)))
    elif halfway := between(flat): better.append(dict(why="The head is sharpest where a picture saw it straight on. One more in each of these gaps fills in what lies between.", pictures=halfway))
    if out and (bare := armless(flat, [*reading["around"], *reading["without"]])): better.append(dict(why="In a side view the arm hides the hip. The same picture without arms shows what is behind it.", pictures=bare))
    if idle := {n: q for n in reading["around"] if (q := touch.gone(here, n, reading["around"]))}:
        lost = sorted({n for q in idle.values() for n in q}); one = len(idle) == 1; better.insert(0, dict(why=f"{'A touch-up was' if one else f'{len(idle)} touch-ups were'} drawn with {' and '.join(lost)}, which {'is' if len(lost) == 1 else 'are'} gone, and {'does' if one else 'do'} not count without {'it' if len(lost) == 1 else 'them'}. Put {'it' if len(lost) == 1 else 'them'} back and {'it counts' if one else 'they count'} again. Or take the touch-up{'' if one else 's'} out of the folder and run `next` to have {'it' if one else 'them'} drawn again.", touch_ups=sorted(idle)))
    elif near and not odd and (views := touch.wanted(name, figure, reading, here)): better.insert(0, dict(why="This makes the biggest difference. Where many pictures meet, hair and clothes come out smeared. Ashen has drawn the figure as it is now from its own cameras, one picture for each `over`. Look at them. Have an image tool draw each one again as `draw` says, in this order, giving it the picture in `over` to draw on. Save it in the folder under `save_as` and run `next` with bring again. The face stays as it is.", pictures=views))
    if figure.face:
        if figure.face.looks: answer["looks"] = sorted(figure.face.looks); put(here/"looks.png", laid_looks(here, name, figure)); answer["looks_seen"] = str(here/"looks.png")
        if figure.face.front and (asked := looks_to_draw(here/"around"/figure.face.front, figure.face.looks)) and not odd: better.append(dict(why="It can speak and show feelings already, with the muscles of a measured face. Pictures of its own looks make them its very own. Any other word works too: look-smug.jpg teaches it `smug`.", pictures=asked))
    from .agent import save
    from .figures import stage
    lead = liked[0]; scene = save(dict(stage(name, figure, [{"do": [{"move": lead, "from": .5, "to": 3.5}]}], aspect="square"), duration=4)); notes = figure.report["notes"]
    more = " It will do as it is. `better` lists what would make it better, with the words to give an image tool for each picture and the name to save it under in the folder." if better else ""
    return dict(step="2 of 2: alive", **fits, **({"every_part": say(near="everything")} if fits else {}), do="Look at the sheet: your pictures, the figure from the same sides under them, "+"the head large under its close pictures, "*("head" in figure.named)+"the arms raised as seen from all round, "*("cheer" in can)+"and the figure in motion. "+"Then look at `overlay`: the figure laid over your pictures from the very cameras they were taken with, the places that differ most first. `found` names them, and each has a `closer` look. Then run `every_part`: each part of the body beside each picture that shows it, the least alike first. Look at all of them before you say it is right, for a whole figure can look good while a cuff or a boot is not. "*bool(fits)+"Compare the face from the side with your picture. "*("head" in figure.named)+"Compare the armpits and the back with the arms up. "*("cheer" in can)+"If something it carries, such as a pouch or a holster, came out flat or as a swollen hip, mark its face with `carries` and it gets a shape of its own. "*(not reading.get("worn"))+"It is one solid thing and wears one coat, so nothing changes as a camera goes round it. If a picture was read from the wrong side, send its degrees with `change`. Otherwise it is done, and `next` films it."+(" Worth knowing: "+" ".join(notes) if notes else "")+more,
                change=say(set=dict([min(answer["sides"].items())])), next=ask("render", scene=scene), ready=True, can=can, joints=figure.report["joints"], better=better, **({} if reading.get("worn") else {"carries": say(set={"worn": [{"name": "pouch", "deep": 3, "seen": {n: [[420, 574], [472, 579], [464, 644], [417, 639]] for n in [q["name"] for q in flat if not q["close"]][:2]}}]})}), scene=scene, use={"json": {"shape": "figure", "figure": name, "do": lead, "material": "floor"}, "python": f's.bring("{name}", do="{lead}")'}, **answer)
