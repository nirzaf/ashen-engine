"""Trusted Python shots on Linux. Only the local CLI loads scripts.

Shots written for the Mac may carry Metal snippets in COMMON, SKY, MOVE,
MATERIAL, SURFACE and POST. They are translated to GLSL here: Metal vector and matrix types, saturate,
literal suffixes, in.field and image.read. A shot can instead supply GLSL_COMMON,
GLSL_SKY, GLSL_MOVE, GLSL_MATERIAL, GLSL_SURFACE or GLSL_POST, which are used as written on Linux.
"""
import importlib.util
from pathlib import Path
import re

_MAC = Path(__file__).resolve().parents[3] / "mac" / "studio" / "direct.py"
_spec = importlib.util.spec_from_file_location("studio.metal_direct", _MAC)
_metal = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_metal)
Stage, primitive, Placed, OWN = _metal.Stage, _metal.primitive, _metal.Placed, _metal.OWN
triangles = _metal.triangles
LAMP_POWER_MAX = _metal.LAMP_POWER_MAX

CORE = Path(__file__).resolve().parents[2] / "core.glsl"
HOOKS = _metal.HOOKS
TYPES = [(r"\b(?:float|half)([234])x([234])\b", lambda m: "mat" + (m[1] if m[1] == m[2] else m[1] + "x" + m[2])),
         (r"\b(?:float|half)([234])\b", r"vec\1"), (r"\bint([234])\b", r"ivec\1"),
         (r"\buint([234])\b", r"uvec\1"), (r"\bbool([234])\b", r"bvec\1"), (r"\bhalf\b", "float"),
         (r"\bconstexpr\b", "const"),
         # Keep the macro name, but translate the replacement on the same line.
         (r"(?m)^([ \t]*#[ \t]*\w+[ \t]+\w+)|\b(?:inline|SHARED|WHOLE|constant|thread|device)(?=\s|$)[ \t]*", r"\1"),
         (r"\bmetal::", ""), (r"\batan2\(", "atan("),
         (r"(?<![\w.])in\.", "fragIn."), (r"\bimage\.read\(", "imageRead("),
         (r"\bimage\.get_width\(\)", "uint(textureSize(coreImage, 0).x)"),
         (r"\bimage\.get_height\(\)", "uint(textureSize(coreImage, 0).y)"),
         # GLSL has no scalar-to-vector initialisation such as `float3 bloom = 0;`.
         (r"\b((?:[iub]?vec|mat)[234])\s+(\w+)\s*=\s*([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?[fh]?)\s*;",
          r"\1 \2 = \1(\3);"),
         # GLSL 4.10 spells `int a[2] = {1, 2};` as a constructor.
         (r"\b(\w+)\s+(\w+)\s*\[(\d+)\]\s*=\s*\{([^{}]*)\}", r"\1 \2[\3] = \1[\3](\4)"),
         # A struct is made with braces in Metal and with a call in GLSL.
         (r"\breturn\s+([A-Z]\w*)\{([^{}]*)\};", r"return \1(\2);"),
         # GLSL float literals accept f but not h.
         (r"(\d(?:\.\d*)?|\.\d+)h\b", r"\1")]


def _without_view(text):
    """The helpers of core.glsl read the view themselves. A shot can call something of its own `view`, so only their calls lose it."""
    for call in reversed(list(re.finditer(r"\b(?:onScreen|coreAround|coreEmitter|coreDaylight|coreDaySky|coreAerial)\s*\(", text))):
        depth = 1
        for part in re.finditer(r"[()]", text[call.end():]):
            depth += 1 if part[0] == "(" else -1
            if not depth:
                end = call.end() + part.start()
                text = text[:call.end()]+re.sub(r",\s*view\s*(?=,|$)", "", text[call.end():end])+text[end:]
                break
    return text


def _constants(text, others):
    """What Metal calls const is only never written to. GLSL 4.10 takes the word for what the compiler knows beforehand. So it stays
    for constexpr, and for all that the length of a list or a case is made of, which Metal has to know beforehand as well.
    `others` are the hooks that can use what this one declares."""
    whole = text+"".join("\n{"+other+"\n}" for other in others)
    whole = re.sub(r"//[^\n]*|/\*.*?\*/", lambda m: " "*len(m[0]), whole, flags=re.S)
    said = {m.start(): m[1] for m in re.finditer(r"\bconst[ \t]+(?:constant\s+)?\w+\s+(\w+\s*(?:\[[^]]*\]\s*)*=[^;]*)", whole)}
    names = {at: set(re.findall(r"(\w+)\s*(?:\[[^]]*\]\s*)*=(?!=)", listed)) for at, listed in said.items()}
    asked = [(m.start(), m[0]) for m in re.finditer(r"\b(?:constexpr\b[^;]*|case\b[^:]*)", whole)]
    # A type and then names, some of them lists. What stands in round brackets or behind an equals sign only reads from lists.
    flat, before = whole, None
    while flat != before:
        flat, before = re.sub(r"\([^()]*\)|=\s*\{[^;]*\}", lambda m: "="+")"*(len(m[0])-1) if m[0][0] == "=" else ")"*len(m[0]), flat), flat
    for m in re.finditer(r"\b(?!(?:return|else|do|case)\b)[A-Za-z_]\w*\s+\w+[^,;={}]*(?:=[^,;]*)?(?:,[^,;={}]*(?:=[^,;]*)?)*", flat):
        for one in re.finditer(r"(?:^\w+\s+|,\s*)\w+((?:\s*\[[^]]*\])+)", m[0]):
            asked.append((m.start(), whole[m.start()+one.start(1):m.start()+one.end(1)]))

    def seen(at, place):
        """Whether the block that begins a const is still open at a place further on."""
        depth = 0
        for brace in re.findall("[{}]", whole[at:place]):
            depth += 1 if brace == "{" else -1
            if depth < 0: return False
        return True

    stays = set()
    while asked:
        place, used = asked.pop()
        for name in set(re.findall(r"(?<![\w.])[A-Za-z_]\w*", used))-names.get(place, set()):
            at = next((at for at in reversed(said) if at < place and name in names[at] and seen(at, place)), None)
            if at is not None and at not in stays:
                stays.add(at)
                asked.append((at, said[at]))
    return re.sub(r"\bconst[ \t]+", lambda m: m[0] if m.start() in stays else "", text)


def metal_to_glsl(text, others=()):
    """Translate the Metal snippets that Ashen shots use into GLSL 4.10."""
    text = _constants(_without_view(text), others)
    for pattern, replacement in TYPES:
        text = re.sub(pattern, replacement, text)
    return text


def shader(module, core_text=None):
    """Build the full core.glsl source for a shot module's hooks."""
    source = core_text if core_text is not None else CORE.read_text()
    others = [module.get("GLSL_"+name) or module.get(name) or "" for name in HOOKS if name != "COMMON"]
    for name in HOOKS:
        body = module.get("GLSL_" + name)
        if body is None:
            body = module.get(name, "")
            body = metal_to_glsl(body, others if name == "COMMON" else ()) if body else ""
        if not body:
            continue
        if name != "COMMON":
            extra = ""
            if name in ("MATERIAL", "SURFACE"):
                extra = "float tag = fragIn.tag;"
            elif name == "POST":
                extra = "vec2 uv = (vec2(xy) + .5) / view.viewportAndFlags.xy;"
            body = "{ float t = view.zenithAndTime.w; " + extra + "\n" + body + "\n}"
        source = source.replace("// ASHEN_" + name, f"// {name} from the shot\n{body}\n// end of {name}")
        if name in ("MOVE", "MATERIAL", "SURFACE") and re.search(r"\bdata\b", body):
            source = source.replace("// ASHEN_DATA ", "")
    return source


def opened(file, text, data, sites):
    """A shot as it is, in another process."""
    shot = Script(file, text=text, check=sites.get("checking", False))
    shot.data = data
    shot.sites.update(sites)
    return shot


class Script(_metal.Script):
    def __reduce__(self):
        return opened, *super().__reduce__()[1:]

    @staticmethod
    def shader(module):
        return shader(module).encode()
