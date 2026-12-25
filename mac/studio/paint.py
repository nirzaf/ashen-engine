"""The materials of a model: which picture does what, where it is, and how the GPU gets it.

Files name the same thing in many ways, link half of their pictures or none, and
point at folders of another computer. So a picture is looked for in the file, then
where the file says, then by its name beside the model, and last by its set: a
material that has Robot_BaseColor also gets Robot_Normal and Robot_Roughness.
"""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
from pathlib import Path, PureWindowsPath
import re

import numpy as np
from PIL import Image

from .found import beside

KINDS = (".png", ".jpg", ".jpeg", ".tga", ".tif", ".tiff", ".bmp", ".webp", ".psd", ".dds", ".gif")
ROLES = ("base", "normal", "rough", "gloss", "metal", "ao", "glow", "opacity", "packed")
WORDS = {                                            # how pictures of a set end
    "base": "basecolor basecolour basemap albedo diffuse diff color colour col dif bc alb d c",
    "normal": "normal normals nrm norm nor nml normalgl normaldx normalopengl normaldirectx bump n",
    "rough": "roughness rough rgh r", "gloss": "glossiness gloss smoothness smooth",
    "metal": "metallic metalness metal mtl met m", "ao": "ao occlusion ambientocclusion mixedao",
    "glow": "emissive emission emit emis glow selfillum e", "opacity": "opacity alpha transparency cutout",
    "packed": "orm arm rma mra occlusionroughnessmetallic metallicroughness metallicsmoothness metalrough"}
ENDS = {w: role for role, words in WORDS.items() for w in words.split()}
CHANNELS = {"orm": "arm", "arm": "arm", "occlusionroughnessmetallic": "arm", "metallicroughness": "-rm", "metalrough": "-rm",
            "rma": "rma", "mra": "mra", "metallicsmoothness": "m--g", "specularglossiness": "---g"}
OPENS = ("PNG", "JPEG", "MPO", "TGA", "TIFF", "BMP", "DIB", "WEBP", "PSD", "DDS", "GIF", "JPEG2000", "AVIF", "PPM", "SGI", "PCX")
MOST, ROOM = 8192, 3 << 29                          # pixels across, and bytes for all pictures of a model


def words(stem):
    stem = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", stem)
    return [w for w in re.split(r"[^a-zA-Z0-9]+", stem.lower()) if w and not re.fullmatch(r"\d+k|1\d\d\d|\d{3,5}x\d{3,5}|t|tex|texture|map", w)]


def told(stem):
    """The set a picture belongs to and what it is for, from its name."""
    w = words(stem)
    for n in (3, 2, 1):
        if len(w) >= n and (role := ENDS.get("".join(w[-n:]))) and (len(w) > n or len("".join(w[-n:])) > 1):
            return "".join(w[:-n]), role, "".join(w[-n:])
    return "".join(w), None, ""


class Shelf:
    """The pictures lying beside a model."""

    def __init__(self, file, folder=None, closed=False, *, map_transforms=False):
        self.map_transforms = map_transforms
        here = file.parent
        near, self.closed, self.folder = [here], closed, folder
        if folder is not None:                             # the user said where they are
            near = [folder, *(d for d in sorted(folder.rglob("*"))[:20000] if d.is_dir()), here]
        try:
            near += [d for d in here.iterdir() if d.is_dir() and re.search(r"tex|map|mat|image|\.fbm$", d.name, re.I) or d.is_dir() and d.stem.lower() == file.stem.lower()]
            near += [] if closed else [d for d in here.parent.iterdir() if d != here and d.is_dir() and re.search(r"^(tex|map|mat|image)", d.name, re.I)]
        except OSError:
            pass
        self.names, self.stems, self.sets, self.here = {}, {}, {}, here
        for folder in near:
            try:
                files = sorted(folder.iterdir())
            except OSError:
                continue
            for p in files[:4000]:
                if p.suffix.lower() in KINDS and p.is_file() and self.ours(p):
                    self.names.setdefault(p.name.lower(), p)
                    self.stems.setdefault(p.stem.lower(), p)
                    name, use, word = told(p.stem)
                    if use:
                        self.sets.setdefault(name, {}).setdefault(use, (p, word))

    def ours(self, p):
        """A closed shelf holds what lies in the model's own folder and in the one the user named."""
        return not self.closed or any(p.resolve().is_relative_to(d.resolve()) for d in (self.here, self.folder) if d is not None)

    def find(self, paths, chosen=False):
        """The first of some paths that leads to a picture. The user may have `chosen` it from anywhere."""
        missed = set()
        for path in filter(None, paths):
            name = PureWindowsPath(path).name
            for p in (self.here/path.replace("\\", "/"), Path(path)):
                try:
                    if p.suffix.lower() in KINDS and (chosen or self.ours(p)):
                        if p.is_file():
                            return p
                        if p.is_absolute():
                            missed.add(p)
                except (OSError, ValueError):
                    pass
            if found := self.names.get(name.lower()) or self.stems.get(PureWindowsPath(name).stem.lower()):
                return found
        beside.asked |= missed                              # so the next run sees when it is there
        return None


def pixels(source, notes, name):
    """A picture as rows of 8-bit L, RGB or RGBA, or None."""
    try:
        with Image.open(BytesIO(source) if isinstance(source, bytes) else source, formats=OPENS) as im:
            if im.mode.startswith("I;16") or im.mode == "I":
                wide = np.asarray(im).astype("f4")
                return np.clip(wide/(257 if wide.max(initial=0) > 255 else 1)+.5, 0, 255).astype("u1")[..., None]
            if max(im.size) > MOST:
                im.draft(None, (MOST, MOST))
                im.thumbnail((MOST, MOST), Image.BOX)
            alpha = im.mode in ("RGBA", "LA", "PA") or "transparency" in im.info
            im = im.convert("RGBA" if alpha else "L" if im.mode in ("1", "L") else "RGB")
            out = np.asarray(im)
            return out if out.ndim == 3 else out[..., None]
    except Exception:
        notes.append(f"{name} could not be read and is left out")
        return None


def sized(a, shape):
    if a.shape[:2] == shape:
        return a
    return np.stack([np.asarray(Image.fromarray(a[..., k]).resize(shape[::-1], Image.BILINEAR)) for k in range(a.shape[-1])], -1)


def grey(a):
    return a[..., 0] if a.shape[-1] < 3 else (a[..., :3] @ np.float32([.299, .587, .114])+.5).astype("u1")


def upside(a):
    """Whether green points down in a normal map. Bumps are heights, and heights cannot curl:
    going right then up must climb as much as going up then right, and only one sign lets it."""
    if a.shape[-1] < 3:
        return False
    step = max(1, max(a.shape[:2])//1024)
    n = a[::step, ::step, :3].astype("f4")/127.5-1
    z = np.maximum(n[..., 2], .2)
    p, q = -n[..., 0]/z, -n[..., 1]/z
    along = np.gradient(p, axis=0)*-1                 # rows go down and green goes up
    across = np.gradient(q, axis=1)
    near = (np.abs(along) < .5) & (np.abs(across) < .5)
    return float((along*across)[near].sum()) < 0


def bleed(a):
    """Give clear pixels the colour beside them, so no dark line shows round a leaf or a strand."""
    rgb, w = a[..., :3].astype("f4"), (a[..., 3:].astype("f4")/255)
    if (w > .02).all() or not (w > .5).any():
        return a
    stack = [(rgb*w, w)]
    while min(stack[-1][0].shape[:2]) > 1:
        c, k = stack[-1]
        h, v = c.shape[0]//2*2, c.shape[1]//2*2
        half = lambda x: (x[:h:2, :v:2]+x[1:h:2, :v:2]+x[:h:2, 1:v:2]+x[1:h:2, 1:v:2])/4
        stack.append((half(c), half(k)))
    fill = stack[-1][0]/np.maximum(stack[-1][1], 1e-6)
    for c, k in stack[-2::-1]:
        up = np.repeat(np.repeat(fill, 2, 0), 2, 1)
        up = np.pad(up, ((0, max(0, c.shape[0]-up.shape[0])), (0, max(0, c.shape[1]-up.shape[1])), (0, 0)), "edge")[:c.shape[0], :c.shape[1]]
        near = np.clip(k*8, 0, 1)
        fill = np.where(k > 1e-4, c/np.maximum(k, 1e-4), up)*near+up*(1-near)
    out = a.copy()
    clear = w[..., 0] < .98
    out[..., :3][clear] = np.clip(fill[clear]+.5, 0, 255).astype("u1")
    return out


def straight(rgb):
    rgb = np.clip(np.asarray(rgb, float), 0, None)
    return np.where(rgb <= .04045, rgb/12.92, ((rgb+.055)/1.055)**2.4)


def gather(name, look, shelf, alone, own):
    """Everything known about one material: its pictures by role, and its numbers.
    `look` is what the file says and `own` what the user set.

    A look has pictures, missing ones, color, opacity, rough, metal and glow. It may also say what those
    are multiplied by where a picture covers them (tint, times, bright), which layer of places the pictures
    use (sheet, scale), whether they can be seen through (clear, cutoff, least), how strong the bumps are,
    which way green points in them, and that it is exact, so that nothing has to be guessed."""
    look = {"sheet": "", "scale": (np.eye(2), np.zeros(2)), "tint": np.ones(3), "times": {}, "bumps": 1., "green": None,
            "clear": None, "cutoff": .5, "least": 0, "exact": False, "notes": [], **look}
    pictures, sets, beside = dict(look["pictures"]), {} if look["exact"] else shelf.sets, {}
    # The rest of a set often lies beside the picture that is linked.
    if "base" in pictures:
        beside = sets.get(told(Path(pictures["base"][1]).stem)[0], {})
    elif sets:
        plain = "".join(words(name or ""))
        near = [k for k in sets if k and plain and (k == plain or k.endswith(plain) or plain.endswith(k))]
        beside = sets[max(near, key=len)] if near else next(iter(sets.values())) if alone and len(sets) == 1 else {}
    for use, (p, word) in beside.items():
        if use in ("rough", "gloss") and ("rough" in pictures or "gloss" in pictures):
            continue
        if use == "packed":
            pictures["packed"] = (p, word)
        elif use not in pictures:
            pictures[use] = (p, p.name)
    for use, path in own.items():
        if use in ROLES:
            if path is None:
                pictures.pop(use, None)
            else:
                p = shelf.find([path], True)
                if p is None:
                    raise ValueError(f"No picture at {path}")
                pictures[use] = (p, told(p.stem)[2] if use == "packed" else p.name)
    # What the user set, as a picture or a number, is not missed any more.
    numbers = {"base": "color", "rough": "roughness", "gloss": "roughness", "metal": "metallic", "opacity": "see_through", "glow": "glows"}
    here = {*pictures, *({"rough", "gloss"} if {"rough", "gloss", "packed"} & {*pictures} else ()), *({"metal", "ao"} if "packed" in pictures else ())}
    lost = [(use, m) for use, m in look["missing"] if use not in here and numbers.get(use) not in own]
    # Numbers. A picture takes the place of the colour it is linked to.
    linked = lambda use: use in look["pictures"] and pictures.get(use) is look["pictures"][use]
    color, glow = look["color"], np.asarray(look["bright"] if "glow" in pictures else look["glow"], float)
    if "base" in pictures:
        color = look["tint"] if linked("base") else np.ones(3)
    if isinstance(own.get("color"), str):
        h = own["color"].lstrip("#")
        color = straight([int(h[k:k+2], 16)/255 for k in (0, 2, 4)])
    rough, metal, opacity = (float(own.get(k, v)) for k, v in (("roughness", look["rough"]), ("metallic", look["metal"]), ("see_through", 1-look["opacity"])))
    if "glows" in own:
        glow = np.full(3, float(own["glows"])) if "glow" in pictures or not glow.any() else glow/glow.max()*float(own["glows"])
    # A chosen picture repeats and never takes the wrapping of the map it is packed beside.
    samplers = {use: settings if linked(use) else DEFAULT_SAMPLER for use, settings in look.get("samplers", {}).items() if use in pictures}
    # A picture the user chose lies where the file's own did. A new one follows the first map.
    # A finish made of single pictures is placed as "ao".
    ways = look.get("transforms")
    transforms = {use: ways.get(use, ways["way"]) for use in (*pictures, "ao")} if ways else {}
    sheets = {use: sheet for use, sheet in look.get("sheets", {}).items() if use in pictures}
    return dict(unlit=look.get("unlit", False), sheets=sheets, transforms=transforms, samplers=samplers, name="plain" if name is None else name, pictures=pictures, lost=lost, color=[float(v) for v in color], opacity=1-opacity, rough=float(np.clip(rough, .03, 1)), metal=float(np.clip(metal, 0, 1)),
                glow=[float(v) for v in glow], sheet=look["sheet"], scale=look["scale"], notes=list(look["notes"]), set={k: own[k] for k in ("roughness", "metallic") if k in own},
                flip=own.get("normals", look["green"] if linked("normal") else None), bumps=look["bumps"] if linked("normal") else 1.,
                times={c: v for c, v in look["times"].items() if not {"packed", *{"r": ("rough", "gloss"), "m": ("metal",), "a": ("ao",)}[c]} & {*own}}, exact=look["exact"],
                **({"clear": None, "least": 0} if {"opacity", "see_through"} & {*own} or "base" in pictures and not linked("base") else {k: look[k] for k in ("clear", "least")}), cutoff=look["cutoff"])


def pack(q, tile=None, *, raw_mask=False, raw_blend=False, independent_ao=False):
    """Pack color, finish, normals and glow. Keep separate occlusion pixels when sizes differ."""
    notes = q["notes"]

    def load(use):
        source, name = q["pictures"][use]
        if tile is not None and isinstance(source, Path):
            source = tiles(source).get(tile, source)
        return pixels(source, notes, name)

    got = dict.fromkeys(ROLES)
    linked = [use for use in ROLES if use in q["pictures"]]
    # glTF can address the red channel of the same image with its own UVs.
    shared_ao = ("ao" in linked and "packed" in linked and q["exact"] and
                 q["pictures"]["ao"][0] == q["pictures"]["packed"][0])
    if shared_ao:
        linked.remove("ao")
    if len(linked) == 1:
        got[linked[0]] = load(linked[0])
    elif linked:
        with ThreadPoolExecutor(8) as pool:
            got.update(zip(linked, pool.map(load, linked)))
    if shared_ao:
        got["ao"] = got["packed"]
    base, opacity = got["base"], got["opacity"]
    alpha = None
    if opacity is not None:
        whole = opacity.shape[-1] == 4 and opacity[..., 3].min() < 250
        alpha = opacity[..., 3] if whole else grey(opacity)
        if not whole and re.search(r"transparen", q["pictures"]["opacity"][1], re.I):
            alpha = 255-alpha
    elif base is not None and base.shape[-1] == 4:
        a = base[..., 3]
        # Many files leave out that a picture of leaves or hair has holes. Some hide other data there.
        if q["clear"] in ("holes", "soft", "blend") or q["clear"] is None and ((a < 13) | (a > 242)).mean() > .85 and .01 < (a < 13).mean() < .995:
            alpha = a
    solid = q["opacity"]
    if q["clear"] == "holes" and not raw_mask:               # legacy half-opacity threshold
        x, c = np.arange(256)/255*solid, min(max(q["cutoff"], 1e-3), 1)
        cut = (np.where(x < c-1e-6, .499*x/c, .5+.5*(x-c)/max(1-c, 1e-3)).clip(0, 1)*255+.5).astype("u1")
        solid = 1. if alpha is not None or cut[255] > 127 else 0.
        alpha = cut[alpha] if alpha is not None else None
    if alpha is not None and not raw_mask and alpha.min() > (254 if raw_blend else 250):
        alpha = None
    if base is not None:
        base = np.repeat(base, 3, -1) if base.shape[-1] == 1 else base[..., :3]
    if alpha is not None:
        shape = max(alpha.shape, base.shape[:2]) if base is not None else alpha.shape
        flat = np.full((*shape, 3), 255, "u1") if base is None else sized(base, shape)
        base = np.dstack((flat, sized(alpha[..., None], shape)))
        if not raw_mask:
            base = bleed(base)
    veil = 0
    if raw_mask:
        veil = 1
    elif alpha is not None:
        soft = ((alpha > 13) & (alpha < 242)).sum()/max(1, (alpha > 13).sum())
        veil = {"holes": 1, "soft": 2, "blend": 2}.get(q["clear"], 2 if soft > .35 else 1)
    veil = max(veil, q["least"])
    if solid < 1 and not raw_mask:
        veil = 2
    if raw_blend and veil:
        veil = 3  # Straight alpha. Keep reflectance separate from coverage.
    # One picture for the finish, with a channel for each part of it.
    parts = {}
    if got["packed"] is not None:
        a = got["packed"]
        for k, c in enumerate(CHANNELS.get(q["pictures"]["packed"][1], "arm")):
            if c != "-" and k < a.shape[-1]:
                parts[c] = a[..., k]
    for use, c in (("rough", "r"), ("gloss", "g"), ("metal", "m"), ("ao", "a")):
        if got[use] is not None:
            parts[c] = got[use][..., 0] if use == "ao" and q["exact"] else grey(got[use])
    if "g" in parts:
        g = 255-parts.pop("g")
        parts.setdefault("r", g)
    if "roughness" in q["set"]:
        parts.pop("r", None)
    if "metallic" in q["set"]:
        parts.pop("m", None)
    # Resampling a smaller map changes its texel boundaries even with nearest filtering.
    ao = None
    separate = independent_ao and "packed" in q["samplers"] and "ao" in q["samplers"] and "a" in parts
    if separate and any(channel.shape != parts["a"].shape for channel in parts.values()):
        ao = parts.pop("a")
    finish = None
    if parts:
        shape = max(p.shape for p in parts.values())
        finish = np.stack([sized(parts[c][..., None], shape)[..., 0] if c in parts else np.full(shape, 255, "u1") for c in "rma"], -1)
    normal, flip = got["normal"], False
    if normal is not None and normal.shape[-1] == 1:           # a height map
        h = normal[..., 0].astype("f4")/255
        dx, dy = np.gradient(h, axis=1)*h.shape[1]*.01, -np.gradient(h, axis=0)*h.shape[0]*.01
        n = np.dstack((-dx, -dy, np.ones_like(h)))
        normal = ((n/np.linalg.norm(n, axis=-1, keepdims=True)*.5+.5)*255+.5).astype("u1")
    elif normal is not None:
        normal = normal[..., :3]
        if np.abs(normal[..., 2].mean()-normal[..., 0].mean()) < 6:          # grey in three channels is a height map too
            q["pictures"]["normal"], got["normal"] = q["pictures"]["normal"], None
            return pack(dict(q, pictures={**q["pictures"], "normal": (Image_bytes(normal), q["pictures"]["normal"][1])}), tile,
                        raw_mask=raw_mask, raw_blend=raw_blend, independent_ao=independent_ao)
        flip = q["flip"] == "directx" if q["flip"] else upside(normal)
        if q["bumps"] != 1:
            n = normal.astype("f4")/127.5-1
            n[..., :2] *= q["bumps"]
            normal = ((n/np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-6)*.5+.5)*255+.5).astype("u1")
    glow = got["glow"]
    if glow is not None:
        glow = np.repeat(glow, 3, -1) if glow.shape[-1] == 1 else glow[..., :3]
        if glow.max() < 4:
            glow = None
            q = dict(q, glow=[0., 0., 0.])
    times = [q["times"].get(c, 1.) for c in "rma"]
    numbers = [*q["color"], solid,
               times[0] if "r" in parts else q["rough"], times[1] if "m" in parts else q["metal"], times[2] if "a" in parts or ao is not None else 0., -1. if flip else 1.,
               *q["glow"], float(veil), 0., 0., 0., 0.]
    maps = [base, finish, normal, glow]
    if ao is not None:
        maps.append(ao)
    elif separate and q["samplers"]["ao"] != q["samplers"]["packed"]:
        maps.append(finish)  # Same storage, independent sampler.
    return maps, numbers


def Image_bytes(a):
    out = BytesIO()
    Image.fromarray(grey(a)).save(out, "PNG", compress_level=1)
    return out.getvalue()


def tiles(path):
    """The files of a picture that is spread over numbered squares, 1001 and up."""
    m = re.search(r"(?<!\d)(1\d\d\d)(?!\d)", path.stem)
    if not m:
        return {}
    pattern = re.compile(re.escape(path.name[:m.start()])+r"(1\d\d\d)"+re.escape(path.name[m.end():])+"$", re.I)
    try:
        home = path.resolve().parent                            # a link to somewhere else is not one of them
        return {int(f[1]): p for p in path.parent.iterdir() if (f := pattern.match(p.name)) and p.resolve().parent == home}
    except OSError:
        return {}


# glTF wrapS, wrapT, minFilter, magFilter. Zero selects the renderer's filter.
DEFAULT_SAMPLER = (10497, 10497, 0, 0)
IDENTITY_UV = ((1., 0., 0.), (0., 1., 0.))


class Paint:
    """What covers a solid: four pictures and optional occlusion, 16 numbers, and how light passes through it
    (0 not at all, 1 through holes, 2 like glass or gauze, 3 straight alpha)."""

    def __init__(self, pictures, numbers, samplers=None, unlit=False, cutoff=-1., uv_rows=None):
        self.uv_rows = tuple(map(tuple, uv_rows)) if uv_rows else IDENTITY_UV*4
        self.cutoff = cutoff
        self.unlit = unlit
        # Saved imports before filter support only have the two wrap modes.
        self.samplers = tuple(tuple(s) + DEFAULT_SAMPLER[len(s):] for s in samplers) if samplers else (DEFAULT_SAMPLER,)*4
        self.pictures, self.numbers, self.veil = pictures, np.asarray(numbers, "f4"), int(numbers[11])


def store(here, k, pictures, numbers, *, shared=None, samplers=None):
    """Write the packed pictures of one paint. Returns what brings them back."""
    names = []
    for word, a in zip(("base", "finish", "normal", "glow", "ao"), pictures):
        if word == "ao" and a is pictures[1]:
            names.append(names[1])
            continue
        if a is None:
            names.append(None)
            continue
        name = f"paint-{k}-{word}.png"
        if shared is not None:
            # Compare packed pixels, since cutoffs and normal strength can
            # produce different maps from the same input file.
            a = np.ascontiguousarray(a)
            key = a.shape, a.dtype, sha256(a).digest()
            if key in shared:
                names.append(shared[key])
                continue
            shared[key] = name
        names.append(name)
        Image.fromarray(a).save(here/names[-1], compress_level=1)
    saved = dict(pictures=names, numbers=[round(float(v), 6) for v in numbers])
    if samplers:
        saved["samplers"] = [samplers.get(use, DEFAULT_SAMPLER) for use in
                          ("base", "packed" if "packed" in samplers else "ao", "normal", "glow")]
        if len(names) == 5:
            saved["samplers"].append(samplers["ao"])
    return saved


def _merge_duplicate_maps(here, jobs):
    """Older imports saved the same PNG under a different name for every paint."""
    from hashlib import file_digest

    # Only read encoded bytes when another file of the same size could match.
    groups = {}
    for name, color in jobs:
        groups.setdefault((color, (here/name).stat().st_size), []).append(name)
    for (color, _), names in groups.items():
        if len(names) < 2:
            continue
        seen = {}
        for name in names:
            with (here/name).open("rb") as file:
                digest = file_digest(file, "sha256").digest()
            first = seen.setdefault(digest, name)
            if first != name:
                jobs[first, color].extend(jobs.pop((name, color)))


def _map_plan(here, jobs):
    """Budget RGBA pixels from headers before keeping any decoded images."""
    import heapq

    sizes = []
    for index, job in enumerate(jobs):
        with Image.open(here/job[0]) as image:
            w, h = image.size
        sizes.append((-w*h, index, w, h))
    pixels = -sum(item[0] for item in sizes)
    steps = [0]*len(sizes)
    if len(sizes)*4 > ROOM:
        raise ValueError("The model has too many maps to fit even at one pixel each")
    if not sizes:
        return steps, 1
    heapq.heapify(sizes)
    # Leave space for conversion and reduction copies. Allow one very large
    # source even if its decoded pixels alone exceed a quarter of the budget.
    largest_bytes = -4*sizes[0][0]
    workers = max(1, min(8, ROOM // (4*largest_bytes)))
    while pixels*4 > ROOM:
        # Reduce every tie together, even when the first would free enough.
        largest = -sizes[0][0]
        while -sizes[0][0] == largest:
            _, index, w, h = heapq.heappop(sizes)
            w, h = (w+1)//2, (h+1)//2
            pixels -= largest - w*h
            steps[index] += 1
            heapq.heappush(sizes, (-w*h, index, w, h))
    return steps, workers


def restore(here, saved, *, share=False):
    """Read each texture once when the renderer can share it between paints."""
    jobs = {}
    # The Metal renderer takes exactly four pictures, including for a Linux import.
    table = [[None]*(len(s["pictures"]) if share else 4) for s in saved]
    for i, s in enumerate(saved):
        for j, name in enumerate(s["pictures"][:len(table[i])]):
            if name:
                # Color and data use separate GPU formats. Other renderers
                # may allocate a texture for every slot, even for the same file.
                key = (name, j in (0, 3)) if share else (name, i, j)
                jobs.setdefault(key, []).append((i, j))

    if share and len(jobs) > 1:
        _merge_duplicate_maps(here, jobs)

    steps, workers = _map_plan(here, jobs) if share else ([0]*len(jobs), 8)

    def one(job, count):
        with Image.open(here/job[0]) as im:
            image = im.convert("RGBA")
        # Repeated halvings preserve Pillow's rounding and alpha handling.
        for _ in range(count):
            image = image.reduce(2)
        return np.asarray(image)

    with ThreadPoolExecutor(workers) as pool:
        read = list(pool.map(one, jobs, steps))
    # Other renderers budget per slot after loading. Also cover files
    # replaced between the header pass and decode.
    while sum(a.nbytes for a in read) > ROOM:
        big = max(a.size for a in read)
        read = [np.asarray(Image.fromarray(a).reduce(2)) if a.size == big else a for a in read]
    for slots, a in zip(jobs.values(), read):
        for i, j in slots:
            table[i][j] = a
    return [Paint(p, s["numbers"], s.get("samplers", s.get("wraps")), s.get("unlit", False), s.get("cutoff", -1.), s.get("uv_rows"))
            for p, s in zip(table, saved)]
