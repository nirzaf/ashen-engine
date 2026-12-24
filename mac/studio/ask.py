"""Answers about Ashen itself: `./run.sh agent describe s.text` or a question in plain words. Everything comes from what
is running here (the methods of a shot, the fields of a scene, the actions, the guides and the examples), so an answer
always fits this copy and nobody has to open the source."""
from difflib import get_close_matches
from functools import lru_cache
import inspect
import math
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2]

# One line that works for everything a Python shot can call. s is the shot and t the time in seconds.
EXAMPLES = {
    "camera": "s.camera((0, -5+t, 1.6), (0, 0, 1), 40)",
    "orbit": "s.orbit(6, 30+12*t, 15, (0, 0, 1))",
    "light": "s.light((.6, -.5, .6), 2.4, (1, .9, .78), ambient=.4, horizon=(.8, .6, .5), zenith=(.15, .25, .5), stars=.3)",
    "lamp": 's.lamp((1, -1, 2.4), "#ffb070", 12, aim=(0, 0, 1), spread=50, show=True)',
    "add": 's.add("sphere", "#d8a24a", (0, 0, 1), .5, roughness=.2, metallic=1)',
    "swarm": 's.swarm("sphere", [(x, y, .1) for x in range(-5, 6) for y in range(12)], scale=.1, color="#7fd0ff", emission=2)',
    "mesh": 's.mesh([(0, 0, 0), (1, 0, 0), (0, 0, 1)], [(0, 1, 2)], "#ffffff")',
    "person": 's.person((0, 0, 0), heading=20, cut="bun", motion="walk", smile=.4)',
    "bring": 's.bring("fox", (0, 0, 0), do=["wave"])',
    "place": 's.place("citadel")',
    "sculpt": 's.sculpt("traveler", do=[{"move": "walk"}], heading=10)',
    "model": 's.model("/path/to/robot.glb", (0, 0, 0), heading=30)',
    "text": 's.text("ASHEN", (0, 0, 0), .6, color="#ffd9a0", metallic=1, roughness=.25)',
    "title": 's.title("Chapter one", "bottom left", .04, opacity=min(1, t))',
    "picture": 's.picture("/path/to/poster.jpg", (0, 1, .5), 1.6, glow=1)',
    "water": "s.water(0)",
}
SHOT = {
    "DURATION": "How long the shot lasts, in seconds. DURATION = 6",
    "ASPECT": 'wide, square or portrait. ASPECT = "wide"',
    "build": "def build(s, t): draws one moment. It runs for every sample, so make everything from t and nothing from the last frame.",
    "COMMON": "Metal functions the other hooks can call.",
    "SKY": "Metal that paints the sky.",
    "MOVE": "Metal that bends the points of copies on the graphics card, as wind does to grass. tag tells objects apart.",
    "MATERIAL": "Metal that changes color, roughness, glow or clearness of a surface before it is lit. tag tells objects apart.",
    "SURFACE": "Metal that changes the lit color of a surface.",
    "POST": "Metal that changes the finished picture. uv runs from 0 to 1.",
    "SOUNDTRACK": "Sound that belongs to this shot, as in --mix.",
}
ALIKE = {"word": "text title", "words": "text title", "letter": "text", "logo": "text picture", "caption": "title", "subtitle": "title", "credit": "title",
         "photo": "picture", "image": "picture", "jpg": "picture", "png": "picture", "screen": "picture glow", "video": "movie film", "blur": "focus aperture lens",
         "bokeh": "focus aperture lens", "dof": "focus aperture lens", "depth": "focus aperture", "glow": "emission bloom", "shine": "emission metallic roughness", "neon": "emission lamp",
         "fog": "fog air", "haze": "air fog", "beam": "air lamp", "hologram": "clear material", "transparent": "transmission clear glass", "see-through": "transmission clear glass",
         "crowd": "swarm", "grass": "swarm move wind", "many": "swarm", "copies": "swarm", "instance": "swarm", "human": "person sculpt", "character": "person sculpt bring",
         "woman": "person sculpt", "man": "person sculpt", "talk": "speech mouth", "lipsync": "speech mouth", "walk": "motion route move", "fbx": "model", "glb": "model", "gltf": "model",
         "music": "soundtrack sound score", "audio": "sound soundtrack", "song": "sound soundtrack", "voice": "speech dialogue", "slow-motion": "speed fps", "slowmo": "speed fps",
         "sides": "several folder pictures", "angles": "several folder pictures sides", "turnaround": "several folder pictures sides", "4k": "size", "resolution": "size", "fast": "quality draft", "shake": "camera", "zoom": "fov camera", "join": "film shots", "edit": "film patch",
         "transition": "fade dissolve cut film", "folder": "film pictures", "rain": "spray swarm", "snow": "swarm dust", "particle": "sparks swarm dust", "ocean": "water", "sea": "water",
         "mirror": "reflection metallic", "color": "material color", "colour": "material color", "sun": "light", "night": "light stars zenith", "shader": "hook material surface metal"}
PLAIN = set("a an the i to do does how can of in on for and or my me is it its with make want what which use using get have from be that this so at by as add put set "
            "ashen shot scene there some them where you your into out up".split())


def words(text):
    out = []
    for w in re.findall(r"[a-z0-9][a-z0-9-]*", re.sub(r"([a-z])([A-Z])", r"\1 \2", text).lower().replace("_", " ")):
        for end in ("ings", "ing", "ies", "es", "s", "ed"):
            if len(w) > len(end)+3 and w.endswith(end) and not w.endswith("ss"):
                w = w[:-len(end)]+("y" if end == "ies" else ""); break
        out.append(w.rstrip("e") if len(w) > 4 else w)
    return out


def shown(value):
    return f"({', '.join(f'{v:g}' for v in value)})" if isinstance(value, tuple) and all(isinstance(v, (int, float)) for v in value) else repr(value)


def method(name):
    """How to call something on s, with a line that works."""
    from .direct import Stage
    f = getattr(Stage, name)
    given, star = [], False
    for p in list(inspect.signature(f).parameters.values())[1:]:
        if p.kind is p.KEYWORD_ONLY and not star:
            given.append("*"); star = True
        given.append(("**" if p.kind is p.VAR_KEYWORD else "*" if p.kind is p.VAR_POSITIONAL else "")+p.name+("" if p.default is p.empty else "="+shown(p.default)))
    out = {"call": f"s.{name}({', '.join(given)})", "example": EXAMPLES[name]}
    text = " ".join((inspect.getdoc(f) or "").split())
    if text:
        out["about"] = text
    if name == "person":
        from .schema import PERSON
        out["settings"] = {k: v.get("description") or rang(v) for k, v in PERSON["properties"].items()}
    if name == "add":
        from . import schema
        shapes = schema.SCENE["properties"]["objects"]["additionalProperties"]["properties"]["shape"].get("enum", [])
        out["shapes"] = [k for k in shapes if k not in ("person", "figure", "sculpture", "model", "place", "text", "picture")]
    return out


def rang(schema):
    if "enum" in schema:
        return "one of "+", ".join(map(str, schema["enum"]))
    if "minimum" in schema:
        return f"{schema['minimum']} to {schema.get('maximum', 'any')}"
    return schema.get("type", "")


def methods():
    from .direct import Stage
    return [k for k in vars(Stage) if k in EXAMPLES]


def shot():
    """Everything a Python shot can use, on one page."""
    about = {}
    for name in methods():
        q = method(name)
        about["s."+name] = q["example"]
    return {"file": 'DURATION = 6\n\ndef build(s, t):\n    s.camera((0, -5, 1.6), (0, 0, 1))\n    s.light()\n    s.add("sphere", "#d8a24a", (0, 0, 1+.2*t), .5, metallic=1)',
            "s": about, "beside build": SHOT, "more": "./run.sh agent describe s.text gives every argument. A question in plain words works too.",
            "draw": "./run.sh shot FILE.py preview --at 0"}


def fields(schema, path, deep=0):
    """Every described field below a schema with its path."""
    for name, q in schema.get("properties", {}).items():
        yield f"{path}.{name}", q
        if deep < 4:
            for one in (q, q.get("items") or {}, q.get("additionalProperties") if isinstance(q.get("additionalProperties"), dict) else {}, *q.get("anyOf", [])):
                yield from fields(one, f"{path}.{name}"+(".NAME" if one is q.get("additionalProperties") else ""), deep+1)


@lru_cache(maxsize=1)
def library():
    """All there is to know, as (kind, name, words, answer)."""
    from .agent import ACTIONS, SECTIONS, inputs
    out = []
    for name in methods():
        q = method(name)
        out.append(("shot", "s."+name, f"{name} {name} {name} {q['call']} {q.get('about', '')} {' '.join(q.get('settings', ()))}", q))
    for name, text in SHOT.items():
        out.append(("shot", name, f"{name} {name} {text}", {"about": text}))
    for name, entry in ACTIONS.items():
        out.append(("action", name, f"{name} {name} {name} {entry[0]}", {"about": entry[0], "more": f"./run.sh agent describe {name}"}))
        for field, q in inputs(name)["properties"].items():
            if q.get("description") and name in ("render", "film", "bring", "sculpt", "watch", "score"):
                out.append(("action", f"{name} {field}", f"{field} {field} {name} {q['description']}", {"about": q["description"], "more": f"./run.sh agent describe {name} {field}"}))
    seen = set()
    for section in ("scene", "filmed"):
        for path, q in fields(SECTIONS[section], section):
            text = q.get("description")
            if text and (path.split(".")[-1], text) not in seen:
                seen.add((path.split(".")[-1], text))
                out.append(("film.json" if section == "filmed" else "scene.json", path.split(".", 1)[1], f"{path.replace('.', ' ')} {path.split('.')[-1]} {text}", {"about": text, "takes": rang(q)}))
    for file in sorted(ROOT.glob("*.md")):
        if file.stem in ("CONTRIBUTING", "QUALITY", "AGENTS", "README", "LINUX", "WINDOWS"):
            continue
        top, head, lines, fence = file.stem.title(), None, [], False
        for line in [*file.read_text(encoding="utf-8").splitlines(), "# end"]:
            fence ^= line.startswith("```")
            if line.startswith("#") and not fence:
                body = "\n".join(lines).strip()
                if head and body:
                    code = re.search(r"```\w*\n(.*?)```", body, re.S)
                    text = " ".join(re.sub(r"```.*?```|!\[[^\]]*\]\([^)]*\)|<[^>]+>", " ", body, flags=re.S).split())
                    anchor = re.sub(r"[^\w -]", "", head.lower()).strip().replace(" ", "-")
                    q = {"about": re.sub(r"\]\([^)]*\)", "", text).replace("[", "")[:600], **({"example": code[1].strip()[:700]} if code else {}), "read": f"{file.name}#{anchor}"}
                    out.append(("guide", f"{top}: {head}", f"{head} {head} {head} {body}", q))
                head, lines = line.lstrip("# ").strip(), []
            else:
                lines.append(line)
    for file in sorted((ROOT/"examples").glob("*.py")):
        about = re.match(r'\s*"""(.*?)"""', file.read_text(encoding="utf-8"), re.S)
        if about:
            text = " ".join(about[1].split())
            out.append(("example", f"examples/{file.name}", f"{file.stem} {text}", {"about": text[:400], "draw": f"./run.sh shot examples/{file.name} preview --at 1"}))
    return [(kind, name, words(text), answer) for kind, name, text, answer in out]


def ask(question, most=4):
    """The best answers to a question in plain words."""
    known = library()
    wanted = {}
    for w in re.findall(r"[a-z0-9][a-z0-9-]*", question.lower()):
        if w in PLAIN:
            continue
        for one in words(w): wanted[one] = 1.
        for other in ALIKE.get(w, ALIKE.get(w.rstrip("s"), "")).split():
            for one in words(other): wanted.setdefault(one, .55)
    every = {w for _, _, text, _ in known for w in text}
    for w in [w for w in wanted if w not in every]:                     # a slip of the pen
        for near in get_close_matches(w, every, 1, .8): wanted.setdefault(near, .7*wanted[w])
    size = sum(len(text) for *_, text, _ in known)/len(known)
    rare = {w: math.log(1+len(known)/(1+sum(w in text for _, _, text, _ in known))) for w in wanted}
    found = []
    for kind, name, text, answer in known:
        score = sum(k*rare[w]*(n := text.count(w))*2.2/(n+1.2*(.4+.6*len(text)/size)) for w, k in wanted.items())
        title = set(words(name))
        score *= 1+.25*sum(k for w, k in wanted.items() if w in title)
        if score > 0:
            found.append((score*(1.15 if kind == "shot" else 1), kind, name, answer))
    found.sort(key=lambda q: -q[0])
    best, per = [], {}
    for score, kind, name, answer in found:
        if score < .35*found[0][0] or len(best) == most:
            break
        if per.get(kind, 0) < 2:
            per[kind] = per.get(kind, 0)+1
            best.append({"where": kind, "name": name, **{k: v for k, v in answer.items() if k != "settings"}})
    if not best:
        return {"asked": question, "answers": [], "do": "Nothing here is called that. ./run.sh agent describe s lists what a shot can use, ./run.sh agent describe the actions."}
    return {"asked": question, "answers": best}


def missing(name):
    """What to say when a shot calls something s does not have."""
    near = get_close_matches(name, methods(), 1, .6) or [q["name"][2:] for q in ask(name.replace("_", " "), 6)["answers"] if q["name"].startswith("s.")][:1]
    return f"s has no {name}. "+(f"Closest is {method(near[0])['call']}, as in {EXAMPLES[near[0]]}" if near else "It has "+", ".join(methods()))
