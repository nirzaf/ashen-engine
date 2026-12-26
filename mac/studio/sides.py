"""The guide from pictures taken all round someone to a figure that moves. One command does all of it:

    ./run.sh agent bring FOLDER

The names say which side each picture shows, such as `front.jpg`, `right-90.jpg` or `back_left_135.png`. Ashen works out
the rest, says which side it has not seen and hands over the words to have that picture drawn."""
from hashlib import sha256
import json
from pathlib import Path
import re
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from . import around, touch
from .around import MOST, POOL, WORDS, Around, Limb, side_of, tip_of, turned
from .models import HERE, INSIDE, moved
from .pictures import opened
from .schema import Problem
from .shared import font, local, put, said, slug, whole

VERSION = 15                                     # a figure made by an older one is made again
KINDS = (".png", ".jpg", ".jpeg", ".webp")
ROUND = (0, 45, 90, 135, 180, -135, -90, -45)      # the sides that make a good set
WIDEST, HEADS = 60, 32                            # degrees between two whole pictures, and between two of the head, before one more is worth having


def pictures_in(folder):
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in KINDS and not p.name.startswith(".") and not re.search(r"contact.?sheet|thumbnail|preview|\d.?views?", p.name, re.I))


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


def key(here, reading):
    h = sha256(json.dumps([VERSION, reading["around"]], sort_keys=True).encode()); [h.update((here/"around"/n).read_bytes()) for n in sorted(reading["around"])]; [h.update(json.dumps(c).encode()) for n in sorted(reading["around"]) if (c := touch.camera(here, n))]; return h.hexdigest()


def load(here, reading, tell=lambda *a: None):
    """The figure of a folder, made once and kept."""
    code, file = key(here, reading), here/"worn.npz"
    if file.is_file():
        with np.load(file) as z:
            if str(z["key"]) == code: return kept(here, z, reading)
    if not hasattr(around.native(), "ashen_picture_notice"): raise Problem("picture", "A figure from several pictures needs a Mac, which finds the figure in each picture by itself. Here bring in one picture at a time")
    names = sorted(reading["around"]); some = dict(zip(names, POOL.map(lambda n: around.Picture(here/"around"/n, reading["around"][n]), names)))
    for n, q in some.items():
        if (c := touch.camera(here, n)): q.over, q.side, q.tip = c, float(c["side"]), float(c["tip"])
    empty = [n for n, q in some.items() if q.empty]
    if empty: raise Problem("set", f"Nothing stands out from the backdrop in {', '.join(empty)}. Use a plainer picture, or leave it out with set {json.dumps({empty[0]: None})}")
    if all(q.close or q.tip or q.over for q in some.values()): raise Problem("picture", "All of these are cut off below. Add pictures that show the whole figure, from top to toe")
    out, coats, order, found, field = around.dressed(some, tell); made = dict(out=out, coats=coats, field=field, bare=any(q.bare for q in some.values())); figure = Around(made, reading.get("height", 1.7))
    if not any(q.found.get("people") or q.found.get("faces") for q in some.values()) and np.median([q["shape"] for q in out["differ"].values()]) > .07:      # of what the pictures show, this much is missing from the solid they make together
        raise Problem("picture", f"There is no person in these pictures, and they do not fit together as one character or thing seen from all round. Use pictures of the same thing, as upright and as large in every one. Put right a side that was read wrong with set, such as {json.dumps({min(names): round(reading['around'][min(names)])})}, with null to leave one out. For a video of these pictures run ./run.sh agent film FOLDER")
    file.unlink(missing_ok=True); [old.unlink() for old in here.glob("coat-*.png")]      # the file that names them goes first and comes last, so half a coat never counts
    list(POOL.map(lambda i: put(here/f"coat-{i:02d}.png", Image.fromarray(coats[i]), compress_level=1), range(len(coats)))); limbs = [dict(name=l.name, on=l.on, joints=l.joints.tolist(), radii=l.radii.tolist()) for l in out["limbs"]]
    seen = [dict(name=n, side=out["differ"][n].pop("side"), close=bool(some[n].close), differ=out["differ"][n], **({"above": True} if some[n].tip or some[n].over else {})) for n in order]
    chin = float(out["face"][:, 2].min()) if len(out["face"]) else np.nan
    with whole(file) as new: np.savez(new, key=code, chin=chin, limbs=json.dumps(limbs), pictures=json.dumps(seen), bind=figure.bind, **{k: out[k] for k in ("p", "n", "f", "colour", "seen", "start", "even", "rings", "skin", "piece")})
    figure.pictures = seen; figure.chin = chin if chin == chin else None
    return figure


def kept(here, z, reading):
    out = {k: z[k] for k in ("p", "n", "f", "colour", "seen", "start", "even", "rings", "piece")}; out["skin"] = int(z["skin"]); out["limbs"] = [Limb(q["name"], dict(on=q["on"]), np.array(q["joints"]), np.array(q["radii"])) for q in json.loads(str(z["limbs"]))]
    figure = Around(dict(out=out, coats=list(POOL.map(lambda p: np.asarray(Image.open(p)), sorted(here.glob("coat-*.png")))), bind=z["bind"], bare=any(re.search(r"bare|no.?arms", q["name"], re.I) for q in json.loads(str(z["pictures"])))), reading.get("height", 1.7)); figure.pictures = json.loads(str(z["pictures"])); chin = float(z["chin"]) if "chin" in z else np.nan; figure.chin = chin if chin == chin else None; return figure


def gaps(pictures, close):
    """The sides nobody has seen, widest first: the middle of each gap and how wide it is."""
    a = sorted(q["side"] for q in pictures if q["close"] == close)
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


def advance(source, change=None, height=None, way="cli", ask=None, tell=lambda *a: None):
    """Take a folder of pictures, or the figure made of it, one step further."""
    from .figures import HOME
    path = Path(source).expanduser(); fresh = path.is_dir(); name = slug(path.resolve().name, "figure") if fresh else source; here = local(HOME/name); file = here/"reading.json"; say = lambda **q: ask("bring", picture=name, **q)
    known = lambda: moved(said(file), INSIDE, HERE) if file.is_file() else None; reading = known()
    if fresh and (reading is None or "around" not in reading or reading.get("from") != str(path.resolve())):
        if reading is not None: name = f"{name[:33]}-around"; here = local(HOME/name); file = here/"reading.json"; reading = known()
    if not fresh and reading and Path(reading.get("from", "")).is_dir(): path = Path(reading["from"]); fresh = bool(pictures_in(path))      # by its name, with what has come into its folder since
    if link := next((p for p in (here/"around", here/"over") if p.is_symlink()), None): raise Problem("figure", f"{link} is a link, and Ashen writes its own pictures there. Put a real folder in its place")
    if fresh:
        old = (reading or {}).get("around", {}); out = (reading or {}).get("without", []); files = pictures_in(path)
        if not files: raise Problem("picture", f"There are no pictures in {path.name}. Put a PNG, JPEG or WebP of each side in it, named by side, such as front-0.jpg, right-90.jpg and back-180.jpg")
        names = {re.sub(r"[^A-Za-z0-9_.-]+", "-", p.stem)+".jpg": p for p in files}; (here/"around").mkdir(parents=True, exist_ok=True)
        def bring_in(n):
            p, to = names[n], here/"around"/n
            if to.is_file() and to.stat().st_mtime >= p.stat().st_mtime: return
            try: im = opened(p).convert("RGBA")
            except Exception: raise Problem("picture", f"{p.name} is damaged, or not a picture Ashen can read. Put a PNG, JPEG or WebP in its place, or take it out of the folder") from None
            im = Image.alpha_composite(Image.new("RGBA", im.size, "black"), im).convert("RGB"); im.thumbnail((2048, 2048), Image.LANCZOS); put(to, im, quality=96, subsampling=0)
        list(POOL.map(bring_in, names)); reading = {"from": str(path.resolve()), "height": (reading or {}).get("height", 1.7), "around": {n: old.get(n, sided(here, n)) for n in names if n not in out}, "without": out}
    if height: reading["height"] = height
    for n, q in (change or {}).items():
        match = [k for k in [*reading["around"], *reading["without"]] if n in (k, Path(k).stem) or Path(n).stem == Path(k).stem]
        if not match: raise Problem(f"set.{n}", "Name one of the pictures: "+", ".join(sorted(reading["around"])))
        if q is None: reading["around"].pop(match[0], None); reading["without"] = sorted({*reading["without"], match[0]})
        elif isinstance(q, (int, float)) and abs(q) <= 360: reading["around"][match[0]] = turned(q); reading["without"] = [k for k in reading["without"] if k != match[0]]
        else: raise Problem(f"set.{n}", "Give the side in degrees: 0 from the front, 90 facing the right edge of the picture, -90 the left, 180 from behind. null leaves the picture out")
    if not reading["around"]: raise Problem("set", f"That leaves no picture to work from. Take one back by giving its side in degrees, such as set {json.dumps({min(reading['without']): 0})}, or put more sides in the folder first")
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
    figure = load(here, reading, tell); flat = [q for q in figure.pictures if not q.get("above")]; can = figure.mover.can(); liked = [m for m in ("walk", "wave", "dance", "look", "hop", "sway", "turn") if m in can][:4]; put(sheet, beside(name, figure, here, liked)); better = []; odd = at_odds(flat); out = bool(figure.stance.get("turns")); arms = any("arm" in l.name for l in figure.limbs); near = [q for q in flat if q["close"]]
    wide = {c: [a for a, w in gaps(flat, c) if w > WIDEST][:3] for c in (False, True)}
    if odd: better.append(dict(why=f"{', '.join(q['save_as'] for q in odd)} {'does' if len(odd) == 1 else 'do'} not show the same as the pictures beside {'it' if len(odd) == 1 else 'them'}, so a seam can show where they meet. Have {'it' if len(odd) == 1 else 'them'} drawn again to match, or leave {'it' if len(odd) == 1 else 'them'} out with null.", pictures=odd))
    if arms and not out: better.append(dict(why="The arms hang against the body, so what is behind them is guessed when they lift. Have the whole figure drawn anew with the arms held out, and put these in place of the whole pictures you have.", pictures=to_draw(ROUND)))
    elif wide[False]: better.append(dict(why="Nobody has seen these sides.", pictures=to_draw(wide[False], out=out)))
    if not near and arms: better.append(dict(why="Close pictures of the head keep the face sharp in a close shot.", pictures=to_draw([a for a in ROUND if abs(a) <= 90], True)))
    elif wide[True]: better.append(dict(why="Nobody has seen these sides of the head.", pictures=to_draw(wide[True], True)))
    elif halfway := between(flat): better.append(dict(why="The head is sharpest where a picture saw it straight on. One more in each of these gaps fills in what lies between.", pictures=halfway))
    if out and (bare := armless(flat, names)): better.append(dict(why="In a side view the arm hides the hip. The same picture without arms shows what is behind it.", pictures=bare))
    if near and not odd and (views := touch.wanted(name, figure, reading, here)): better.insert(0, dict(why="This makes the biggest difference. Where many pictures meet, hair and clothes come out smeared. Ashen has drawn the figure as it is now from its own cameras, one picture for each `over`. Look at them. Have an image tool draw each one again as `draw` says, in this order, giving it the picture in `over` to draw on. Save it in the folder under `save_as` and run `next` with bring again. The face stays as it is.", pictures=views))
    from .agent import save
    from .figures import stage
    lead = liked[0]; scene = save(dict(stage(name, figure, [{"do": [{"move": lead, "from": .5, "to": 3.5}]}], aspect="square"), duration=4)); notes = figure.report["notes"]
    more = " It will do as it is. `better` lists what would make it better, with the words to give an image tool for each picture and the name to save it under in the folder." if better else ""
    return dict(step="2 of 2: alive", do="Look at the sheet: your pictures, the figure from the same sides under them, "+"the head large under its close pictures, "*("head" in figure.named)+"the arms raised as seen from all round, "*("cheer" in can)+"and the figure in motion. "+"Compare the face from the side with your picture. "*("head" in figure.named)+"Compare the armpits and the back with the arms up. "*("cheer" in can)+"It is one solid thing and wears one coat, so nothing changes as a camera goes round it. If a picture was read from the wrong side, send its degrees with `change`. Otherwise it is done, and `next` films it."+(" Worth knowing: "+" ".join(notes) if notes else "")+more,
                change=say(set=dict([min(answer["sides"].items())])), next=ask("render", scene=scene), ready=True, can=can, joints=figure.report["joints"], better=better, scene=scene, use={"json": {"shape": "figure", "figure": name, "do": lead, "material": "floor"}, "python": f's.bring("{name}", do="{lead}")'}, **answer)
