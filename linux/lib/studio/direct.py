"""Trusted Python shots on Linux. Only the local CLI loads scripts.

Shots written for the Mac may carry Metal snippets in COMMON, SKY, MOVE,
MATERIAL, SURFACE and POST. They are translated to GLSL here: Metal vector and matrix types, saturate,
literal suffixes, in.field and image.read. A shot can instead supply GLSL_COMMON,
GLSL_SKY, GLSL_MOVE, GLSL_MATERIAL, GLSL_SURFACE or GLSL_POST, which are used as written on Linux.
"""
from contextlib import redirect_stdout
import importlib.util
from pathlib import Path
import re
import sys

_MAC = Path(__file__).resolve().parents[3] / "mac" / "studio" / "direct.py"
_spec = importlib.util.spec_from_file_location("studio.metal_direct", _MAC)
_metal = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_metal)
Stage, primitive = _metal.Stage, _metal.primitive

CORE = Path(__file__).resolve().parents[2] / "core.glsl"
HOOKS = ("COMMON", "SKY", "MOVE", "MATERIAL", "SURFACE", "POST")
TYPES = [(r"\b(?:float|half)([234])x([234])\b", lambda m: "mat" + (m[1] if m[1] == m[2] else m[1] + "x" + m[2])),
         (r"\b(?:float|half)([234])\b", r"vec\1"), (r"\bint([234])\b", r"ivec\1"),
         (r"\buint([234])\b", r"uvec\1"), (r"\bbool([234])\b", r"bvec\1"), (r"\bhalf\b", "float"),
         (r"\bconstexpr\s+(?:constant\s+)?", "const "),
         (r"\b(?:inline|constant|thread|device)\s+", ""), (r"\bmetal::", ""), (r"\batan2\(", "atan("),
         (r",\s*view\s*\)", ")"),  # helpers here read the view themselves
         (r"(?<![\w.])in\.", "fragIn."), (r"\bimage\.read\(", "imageRead("),
         (r"\bimage\.get_width\(\)", "uint(textureSize(coreImage, 0).x)"),
         (r"\bimage\.get_height\(\)", "uint(textureSize(coreImage, 0).y)"),
         # GLSL has no scalar-to-vector initialisation such as `float3 bloom = 0;`.
         (r"\b((?:[iub]?vec|mat)[234])\s+(\w+)\s*=\s*([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?[fh]?)\s*;",
          r"\1 \2 = \1(\3);"),
         # GLSL 4.10 spells `int a[2] = {1, 2};` as a constructor.
         (r"\b(\w+)\s+(\w+)\s*\[(\d+)\]\s*=\s*\{([^{}]*)\}", r"\1 \2[\3] = \1[\3](\4)"),
         # GLSL float literals accept f but not h.
         (r"(\d(?:\.\d*)?|\.\d+)h\b", r"\1")]


def metal_to_glsl(text):
    """Translate the Metal snippets that Ashen shots use into GLSL 4.10."""
    for pattern, replacement in TYPES:
        text = re.sub(pattern, replacement, text)
    return text


def shader(module, core_text=None):
    """Build the full core.glsl source for a shot module's hooks."""
    source = core_text if core_text is not None else CORE.read_text()
    for name in HOOKS:
        body = module.get("GLSL_" + name)
        if body is None:
            body = module.get(name, "")
            body = metal_to_glsl(body) if body else ""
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
    return source


class Script(_metal.Script):
    def __init__(self, path, *, sound=False):
        if path == "-":
            filename = "<shot.py>"
            self.text = sys.stdin.buffer.read()
        else:
            file = Path(path).resolve(strict=True)
            if file.suffix != ".py":
                raise ValueError("Pass a trusted .py shot")
            filename = str(file)
            self.text = file.read_bytes()
            if str(file.parent) not in sys.path:
                sys.path.append(str(file.parent))       # a shot can import what lies beside it
        module = {"__file__": filename, "__name__": "__shot__"}
        with redirect_stdout(sys.stderr):
            exec(compile(self.text, filename, "exec"), module)
        self.build = module.get("build")
        self.score = module.get("score")
        self.soundtrack = module.get("SOUNDTRACK")
        if sound:
            return
        if not callable(self.build):
            raise ValueError("Define build(s, t) in your shot")
        self.data = dict(duration=module.get("DURATION", 4), aspect=module.get("ASPECT", "wide"))
        if not 0 < self.data["duration"] <= 3600 or self.data["aspect"] not in ("wide", "square", "portrait"):
            raise ValueError("Use 0 < DURATION <= 3600 and wide, square or portrait ASPECT")
        self.source = shader(module).encode()
