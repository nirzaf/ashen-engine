"""Read a file of any program into a stage, the one open description of a world in glb.py.

`read` takes whatever Ashen knows how to open: glTF here, USD in usd_read.py, models of the other kinds by way of models.py,
and every kind somebody taught it in ways of their own, see taught.py. What stays out is a sentence in `stage.notes`."""
from io import BytesIO
from pathlib import Path
import wave as waves

import numpy as np
from PIL import Image

from . import gltf
from .found import Broken, careful
from .glb import OF_LOOKS, WATT, Clip, Look, Piece, Sound, Stage, linear

USD = (".usd", ".usda", ".usdc", ".usdz")
WORDS = {"translation": "move", "rotation": "turn", "scale": "size", "weights": "shapes"}
RATE = 30


def kinds():
    from . import models, taught
    return (*models.KINDS, *USD, *taught.reads())


def read(path):
    path = Path(path).expanduser(); end = path.suffix.lower()
    from . import taught
    if not path.is_file(): raise Broken(f"No file at {path}")
    if end in taught.reads(): stage = taught.read(path)
    elif end in (".glb", ".gltf"): stage = opened(path.read_bytes(), path)
    elif end in USD:
        from . import usd_read
        stage = usd_read.read(path)
    else: stage = modelled(path)
    stage.notes = list(dict.fromkeys(getattr(stage, "notes", ()))); return stage


def modelled(path):
    """A model of a kind that holds no world, as a stage."""
    from . import models
    from .export import Out
    name, _ = models.take_in(path); out = Out(None); out.model(models.load(name), name); out.stage.notes = out.left
    if path.suffix.lower() == ".fbx": watched(path, models.load(name), out.stage)
    return out.stage


def watched(path, M, stage):
    """The cameras and lamps of an .fbx, each where it is at every moment."""
    from .fbx import views
    from .glb import TURN, apart, quaternions
    rows, sure = views(path.read_bytes()); whole = np.eye(4); whole[:3, :3] = TURN; whole = whole @ M.place @ M.axes; rows = [q for q in rows if q[0] < len(M.nodes) and M.nodes[q[0]] == q[1]]
    if not rows: return
    if not sure and any("lamp" in q[2] for q in rows): stage.notes.append("This kind of file has no unit for the strength of its lamps. Compare the picture and change `power` where it is off.")
    def ways(t, clip): T, L, S, _ = M.settings(t, clip); W = whole @ M.tree.stand(T, L, S); return [W[i] for i, *_ in rows]
    def stood(W, fix):
        t, R, size = apart(W); view = R @ fix
        if size[0] < 0: view[:, 1:] *= -1       # keep up and aim, leaving the reflection on the right
        return t, quaternions(view[None])[0]
    for n in stage.nodes: n.name += "_stand" if n.mesh is None and n.name in {q[1] for q in rows} else ""
    still = ways(0, "none"); nodes = [stage.add(name, 0 if len(stage.nodes) else -1, move=tuple(stood(W, fix)[0]), turn=tuple(stood(W, fix)[1]), **what) for (_, name, what, fix), W in zip(rows, still)]
    for i, (_, name, *_) in zip(nodes, rows): stage.nodes[i].name = name
    for q in M.clips:
        times = np.linspace(0, q.length, min(int(np.ceil(q.length*RATE)), 3600)+1); moved = [ways(float(t), [dict(clip=q.name, loop=False)]) for t in times]; clip = next((c for c in stage.clips if c.name == q.name), None); tracks = []
        for k, (node, (*_, fix)) in enumerate(zip(nodes, rows)):
            both = [stood(W[k], fix) for W in moved]; at, turn = np.array([b[0] for b in both]), np.array([b[1] for b in both]); turn = turn*np.cumprod(np.r_[1, np.where((turn[1:]*turn[:-1]).sum(1) < 0, -1, 1)])[:, None]
            tracks += [(node, w, times.astype("f4"), v.astype("f4")) for w, v in (("move", at), ("turn", turn)) if np.ptp(v, axis=0).max() > 1e-5]
        if tracks and clip: clip.tracks += tracks
        elif tracks: stage.clips.append(Clip(q.name, float(q.length), tracks))


@careful
def opened(data, path, light=WATT):
    """A .glb or .gltf file as a stage. The checks are those of gltf.py."""
    file = gltf.File(data, Path(path)); stage = Stage(); stage.notes = notes = []; one, all_ = file.one, file.all; asked = file.root.get("extensions", {}); numbers = gltf.numbers
    nodes = all_("nodes"); n = len(nodes); above = [-1]*n
    for i, q in enumerate(nodes):
        for k in q.get("children", ()):
            if gltf.whole(k) >= n or above[k] >= 0 or k == i: raise Broken("The file is damaged: a node hangs from two others or is not there")
            above[k] = i
    scenes = all_("scenes"); tops = [gltf.whole(k) for k in one("scenes", gltf.whole(file.root.get("scene"), 0)).get("nodes", ())] if scenes else [i for i in range(n) if above[i] < 0]; order, todo = [], list(tops)[::-1]
    while todo:
        k = todo.pop()
        if k >= n or len(order) > n: raise Broken("The file is damaged: a node stands on itself or is not there")
        order.append(k); todo += list(nodes[k].get("children", ()))[::-1]
    if len(set(order)) < len(order): raise Broken("The file is damaged: a node stands on itself")

    def picture(info):
        """The dots of a texture, how it goes on past its edges and how it lies on the surface."""
        if not info: return None, None, None
        tex = one("textures", info["index"]); inner = tex.get("extensions", {}); k = tex.get("source", next((e["source"] for e in inner.values() if isinstance(e, dict) and "source" in e), None))
        if k is None: notes.append("A picture of a kind Ashen does not open is left out"); return None, None, None
        if k not in seen:
            row = one("images", k); source = bytes(file.view(row["bufferView"])[0]) if "bufferView" in row else file.link(row["uri"], "picture")
            try: im = Image.open(BytesIO(source) if isinstance(source, bytes) else source); im.load(); seen[k] = np.asarray(im.convert("RGBA" if "A" in im.getbands() or "transparency" in im.info else "RGB"))
            except (OSError, ValueError, Image.DecompressionBombError): notes.append(f"The picture {row.get('name') or k} cannot be opened"); seen[k] = None
        s = one("samplers", tex["sampler"]) if "sampler" in tex else {}; lies = info.get("extensions", {}).get("KHR_texture_transform")
        return seen[k], (s.get("wrapS", 10497), s.get("wrapT", 10497), s.get("minFilter", 0), s.get("magFilter", 0)), (str(lies.get("texCoord", info.get("texCoord", 0))) if lies else str(info.get("texCoord", 0)), *((tuple(lies.get("offset", (0, 0))), tuple(lies.get("scale", (1, 1))), float(lies.get("rotation", 0))) if lies else ((0, 0), (1, 1), 0.)))
    seen, lie, looks, emission = {}, {}, {}, {}; plain = None

    def material(j):
        """Only open pictures of materials used by visible meshes."""
        if j in looks: return looks[j]
        m = one("materials", j)
        more, pbr = m.get("extensions", {}), m.get("pbrMetallicRoughness", {}); f = lambda v, d=1.: float(numbers(v, d, 0)); places = {}; ways = [(10497, 10497, 0, 0)]*4; q = {}
        for word, slot, info in (("base", 0, pbr.get("baseColorTexture")), ("finish", 1, pbr.get("metallicRoughnessTexture")), ("normal", 2, m.get("normalTexture")), ("shade", 1, m.get("occlusionTexture")), ("shine", 3, m.get("emissiveTexture"))):
            a, way, at = picture(info)
            if a is None: continue
            if places.setdefault("lies", at) != at: notes.append(f"A picture of {m.get('name') or j} lies on the shape in another way than the others and is left out"); continue
            q[word] = a if word == "base" else a[..., :3]
            if word == "shade" and "finish" in q and way != ways[1]: ways.append(way)
            elif way: ways[slot] = way
        color = tuple(numbers(pbr.get("baseColorFactor"), (1, 1, 1, 1), 4)); body = more.get("KHR_materials_volume", {})
        factor = numbers(m.get("emissiveFactor"), (0, 0, 0), 3)
        if "Godot" in str(file.root.get("asset", {}).get("generator")): factor = linear(linear(factor))
        strength = f(more.get("KHR_materials_emissive_strength", {}).get("emissiveStrength"))
        emission[j] = factor, strength
        glow = factor*strength
        known = {"KHR_materials_unlit", "KHR_materials_emissive_strength", "KHR_materials_transmission", "KHR_materials_volume", "KHR_materials_specular", "KHR_materials_ior"}
        if extra := sorted(set(more)-known): notes.append(f"{m.get('name') or j}: left out {', '.join(e.rsplit('_', 1)[-1] for e in extra)}")
        far = f(body.get("attenuationDistance"), np.inf) if "attenuationDistance" in body else np.inf; tint = numbers(body.get("attenuationColor"), (1, 1, 1), 3)
        looks[j] = stage.look(str(m.get("name") or f"material {j+1}"), color, f(pbr.get("roughnessFactor")), f(pbr.get("metallicFactor")), tuple(glow), unlit="KHR_materials_unlit" in more, veil={"MASK": 1, "BLEND": 2}.get(m.get("alphaMode"), 0), cutoff=f(m.get("alphaCutoff"), .5),
                   clear=f(more.get("KHR_materials_transmission", {}).get("transmissionFactor"), 0.), thick=f(body.get("thicknessFactor"), 0.), tint=tuple(np.maximum(tint, 1e-4)**(.1/far)) if np.isfinite(far) and far > 0 else (1., 1., 1.), mirror=f(more.get("KHR_materials_specular", {}).get("specularFactor")), ways=tuple(ways), **q)
        lie[looks[j]] = places.get("lies")
        return looks[j]

    def piece(part, given):
        nonlocal plain
        has = part["attributes"]; p = np.array(file.rows(has["POSITION"], 3)); count = len(p); f = gltf.corners(file, part, count).astype("u4"); look = part.get("material")
        if not np.isfinite(p).all(): raise Broken("The file is damaged: a point is nowhere")
        if look is None: plain = stage.look("plain", (.5, .5, .5, 1.), .65, 0.) if plain is None else plain; look = plain
        else: look = material(gltf.whole(look))
        way = lie.get(look) or ("0", (0, 0), (1, 1), 0.); uv = np.array(file.rows(has["TEXCOORD_"+way[0]], 2, count)) if "TEXCOORD_"+way[0] in has else None
        if uv is not None and way[1:] != ((0, 0), (1, 1), 0.): c, s = np.cos(way[3]), np.sin(way[3]); uv = uv*np.float32(way[2]); uv = (uv @ np.array([[c, -s], [s, c]])+way[1]).astype("f4")
        ink = None
        if "COLOR_0" in has: ink = file.rows(has["COLOR_0"], (3, 4), count); ink = np.clip(np.nan_to_num(np.c_[ink, np.ones((count, 4-ink.shape[1]), "f4")]), 0, 1)
        at = None
        if "NORMAL" in has: normal = np.nan_to_num(np.array(file.rows(has["NORMAL"], 3, count)))
        else: at = f.reshape(-1); a, b, c = p[f[:, 0]], p[f[:, 1]], p[f[:, 2]]; full = np.cross(b-a, c-a); normal = np.repeat(full/np.maximum(np.linalg.norm(full, axis=1, keepdims=True), 1e-20), 3, 0).astype("f4"); p, f = p[at], np.arange(len(at), dtype="u4").reshape(-1, 3)
        own = lambda v: v if v is None or at is None else v[at]; bones = weights = None
        if (table := gltf.weights(file, has, count)) is not None:
            bones, weights = np.split(own(table), 2, axis=1)
        shapes = []
        for to in part.get("targets", ()):
            move, tilt = (np.nan_to_num(np.array(file.rows(to[k], 3, count))) if k in to else np.zeros((count, 3), "f4") for k in ("POSITION", "NORMAL")); move, tilt = own(move), own(tilt); index = np.flatnonzero(move.any(1) | tilt.any(1)); shapes.append((index, move[index], tilt[index]))
        return Piece(p, normal, f, int(look), own(uv), own(ink), bones, weights, shapes)
    made = {}

    def mesh(k):
        if k not in made:
            m = one("meshes", k); parts = [q for q in m["primitives"] if q.get("mode", 4) in gltf.DRAWN and "POSITION" in q["attributes"]]
            if len(parts) < len(m["primitives"]): notes.append("Points and lines are left out")
            for q in parts:
                if "KHR_draco_mesh_compression" in q.get("extensions", {}): raise Broken(gltf.CLOSED["KHR_draco_mesh_compression"])
            given = next((x["targetNames"] for x in (m.get("extras"), *(q.get("extras") for q in parts)) if isinstance(x, dict) and isinstance(x.get("targetNames"), list)), []); count = max((len(q.get("targets", ())) for q in parts), default=0)
            pieces = [piece(q, given) for q in parts]; pieces = [q for q in pieces if len(q.f)]
            for q in pieces: q.shapes += [(np.zeros(0, int), np.zeros((0, 3), "f4"), np.zeros((0, 3), "f4"))]*(count-len(q.shapes))
            made[k] = stage.put(str(m.get("name") or f"mesh {k+1}"), pieces, [str(given[j]) if j < len(given) and given[j] else f"shape {j+1}" for j in range(count)]) if pieces else None
        return made[k]
    spot, eyes, shines = {}, {}, {}; lamps = asked.get("KHR_lights_punctual", {}).get("lights", []); voices = asked.get("KHR_audio_emitter", {}); heard = {}

    def sound(k):
        """The first source of an emitter."""
        if k not in heard:
            heard[k] = None; e = voices["emitters"][k]
            for s in e.get("sources", ())[:1]:
                s = voices["sources"][s]; a = voices["audio"][s["audio"]]; source = bytes(file.view(a["bufferView"])[0]) if "bufferView" in a else file.link(a["uri"], "sound")
                try: samples, rate = heard_in(source)
                except (waves.Error, EOFError, OSError): notes.append(f"The sound {a.get('name') or k} is no .wav and is left out"); break
                stage.sounds.append(Sound(str(s.get("name") or a.get("name") or f"sound {k+1}"), samples, rate, float((s.get("extras") or {}).get("at", 0)), float(s.get("gain", 1)), bool(s.get("loop")))); heard[k] = len(stage.sounds)-1
        return heard[k]
    for i in order:
        q = nodes[i]; more = q.get("extensions", {})
        if "matrix" in q: t, r, s, lean = gltf.apart(numbers(q["matrix"], 0, 16).reshape(4, 4).T); lean and notes.append("A node leans to one side, which is left out")
        else: t, r, s = numbers(q.get("translation"), (0, 0, 0), 3), numbers(q.get("rotation"), (0, 0, 0, 1), 4), numbers(q.get("scale"), (1, 1, 1), 3)
        r = r/np.linalg.norm(r) if np.linalg.norm(r) > 1e-9 else np.array([0, 0, 0, 1.])
        spot[i] = k = stage.add(q.get("name") or f"node {i+1}", spot.get(above[i], -1), move=tuple(t), turn=tuple(r), size=tuple(s)); node = stage.nodes[k]
        node.hides = more.get("KHR_node_visibility", {}).get("visible", True) is False or node.up >= 0 and stage.nodes[node.up].hides
        if node.hides:                                    # a visible skin may still need this transform
            notes.append("Things hidden in the file stay out.")
            continue
        node.more = q["extras"] if isinstance(q.get("extras"), dict) else None
        if "mesh" in q: node.mesh = mesh(q["mesh"]); w = q.get("weights") or one("meshes", q["mesh"]).get("weights"); node.shapes = tuple(numbers(w, None, len(w))) if w and any(w) else ()
        if "camera" in q:
            c = one("cameras", q["camera"]); see = c.get("perspective")
            if see: node.eye = {"fov": float(see["yfov"]), "aspect": float(see.get("aspectRatio", 16/9))}; eyes.setdefault(q["camera"], []).append(k)
            else: notes.append(f"{node.name} is a camera without perspective and is left out")
        if "KHR_lights_punctual" in more:
            j = gltf.whole(more["KHR_lights_punctual"]["light"]); v = lamps[j]; shines.setdefault(j, []).append(k); radius = (v.get("extras") or {}).get("radius"); cone = v.get("spot", {})
            node.lamp = {"kind": {"directional": "sun"}.get(v["type"], v["type"]), "color": tuple(numbers(v.get("color"), (1, 1, 1), 3)), "power": float(v.get("intensity", 1))/light, **({"spread": float(np.degrees(2*cone.get("outerConeAngle", np.pi/4)))} if v["type"] == "spot" else {}), **({"radius": float(radius)} if isinstance(radius, (int, float)) else {})}
        if gltf.INSTANCES in more and node.mesh is not None:
            count, rows = gltf.instances(file, q, notes); node.copies = tuple(np.asarray(rows.get(word, np.tile(np.float32(d), (count, 1)))) for word, d in (("TRANSLATION", (0, 0, 0)), ("ROTATION", (0, 0, 0, 1)), ("SCALE", (1, 1, 1))))
        if "KHR_audio_emitter" in more: node.sound = sound(more["KHR_audio_emitter"]["emitter"])
    for i in order:
        if "skin" in nodes[i] and stage.nodes[spot[i]].mesh is not None:
            s = one("skins", nodes[i]["skin"]); joints = [gltf.whole(j) for j in s["joints"]]
            if not joints or any(p.bones is not None and p.bones.max() >= len(joints) for p in stage.meshes[stage.nodes[spot[i]].mesh][1]):
                raise Broken("The file is damaged: a point hangs from a bone that is not there")
            if any(j not in spot for j in joints): notes.append("A skin hangs on bones outside the scene and keeps still"); continue
            binds = file.binds(s, len(joints))
            stage.nodes[spot[i]].skin = len(stage.skins); stage.skins.append(([spot[j] for j in joints], binds))
    for q in (scenes[gltf.whole(file.root.get("scene"), 0)].get("extensions", {}).get("KHR_audio_emitter", {}).get("emitters", ()) if scenes else ()): sound(q)

    names = [str(a.get("name") or f"clip {k+1}") for k, a in enumerate(all_("animations"))]
    for a, name in zip(all_("animations"), names):
        clip = Clip(name, 0., loop=bool((a.get("extras") or {}).get("loop", False))); stage.clips.append(clip)
        for c in a["channels"]:
            node, path = gltf.aim(c); to = c["target"].get("extensions", {}).get("KHR_animation_pointer", {}).get("pointer", ""); way = str(to).split("/"); s = a["samplers"][gltf.whole(c["sampler"])]; scale = 1.
            if node is not None and path in WORDS:
                if node not in spot: continue
                targets, what = [spot[node]], WORDS[path]; own = stage.nodes[spot[node]]; wide = {"move": 3, "turn": 4, "size": 3}.get(what) or (len(stage.meshes[own.mesh][2]) if own.mesh is not None else 0)
                if not wide: continue
            elif len(way) > 3 and way[1] == "cameras" and way[-1] == "yfov" and int(way[2]) in eyes: targets, what, wide = eyes[int(way[2])], "fov", 1
            elif len(way) == 6 and way[2] == "KHR_lights_punctual" and way[5] in ("intensity", "color") and int(way[4]) in shines: targets, what, wide, scale = shines[int(way[4])], *(("power", 1, 1/light) if way[5] == "intensity" else ("hue", 3, 1.))
            elif len(way) > 3 and way[1] == "materials" and ("/".join(way[3:]) in OF_LOOKS.values() or way[-1] == "emissiveStrength"):
                j = int(way[2])
                if j not in looks: continue
                targets = [looks[j]]; factor, strength = emission[j]
                if way[-1] == "emissiveStrength": what, wide, scale = "glow", 1, factor
                else: what = {v: k for k, v in OF_LOOKS.items()}["/".join(way[3:])]; wide = {"color": 4, "glow": 3}.get(what, 1); scale = strength if what == "glow" else 1.
            else: notes.append("A clip changes something Ashen has no place for, which keeps still"); continue
            t, v = steady(*gltf.curves(file, s, wide)[:4]); v = v*scale
            if what == "power" and "Blender" in str(file.root.get("asset", {}).get("generator")) and stage.nodes[targets[0]].lamp["kind"] != "sun":      # Blender writes the strength of a lamp that changes 4 pi times too high
                now = stage.nodes[targets[0]].lamp["power"]; v = v/(4*np.pi) if not v.min()*.99 <= now <= v.max()*1.01 and v.min()*.99 <= now*4*np.pi <= v.max()*1.01 else v
            wide = 3 if what == "glow" else wide
            if what == "turn": v = v/np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
            clip.seconds = max(clip.seconds, float(t[-1]))
            t, v = t.astype("f4"), (v[:, 0] if wide == 1 and what != "shapes" else v).astype("f4")
            clip.tracks.extend((k, what, t, v) for k in targets)
    told = (scenes[gltf.whole(file.root.get("scene"), 0)].get("extras") or {}) if scenes else {}; named = {q.name: k for k, q in enumerate(stage.nodes) if q.eye}
    if isinstance(told, dict) and isinstance(told.get("cuts"), (list, tuple)):
        cuts = [(float(c["at"]), named[c["camera"]]) for c in told["cuts"] if isinstance(c, dict) and c.get("camera") in named]
        if len(cuts) == len(told["cuts"]): stage.cuts, stage.cuts_given = cuts, True
    if isinstance(told, dict) and isinstance(told.get("sky"), (list, tuple)) and len(told["sky"]) == 3 and all(isinstance(v, (int, float)) and 0 <= v < 1e4 for v in told["sky"]): stage.sky = np.tile(np.float32(told["sky"]), (2, 4, 1))
    if isinstance(told, dict) and isinstance(told.get("exposure"), (int, float)): stage.exposure = float(told["exposure"])
    return stage


def heard_in(source):
    """The samples of a .wav file, a column for each ear, and how many there are to a second."""
    with waves.open(BytesIO(source) if isinstance(source, bytes) else str(source)) as w:
        wide, count, rate = w.getsampwidth(), w.getnchannels(), w.getframerate(); raw = np.frombuffer(w.readframes(w.getnframes()), "u1")
    raw = raw[:len(raw)//(wide*count)*wide*count]
    if wide == 1: a = raw.astype("f4")/128-1
    elif wide == 3: b = np.zeros((len(raw)//3, 4), "u1"); b[:, 1:] = raw.reshape(-1, 3); a = b.view("<i4")[:, 0].astype("f4")/2**31
    else: a = raw.view(f"<i{wide}").astype("f4")/2**(8*wide-1)
    return a.reshape(-1, count), rate


def steady(t, v, mode, slopes):
    """Keys with a straight way from each to the next, whatever way the file went: a jump is two keys close together, and a curve is many."""
    if len(t) < 2 or mode == 1: return t, v
    if mode == 0:
        late = np.nextafter(t[1:].astype("f4"), np.float32(-np.inf)).astype(float); return np.insert(t, np.arange(1, len(t)), late), np.insert(v, np.arange(1, len(t)), v[:-1], 0)
    out, rows = [t[:1]], [v[:1]]
    for k, wide in enumerate(np.diff(t)):
        u = np.linspace(0, 1, max(2, int(np.ceil(wide*RATE))+1))[1:, None]; a, b, c, d = v[k], v[k+1], slopes[k, 0]*wide, slopes[k, 1]*wide
        out.append(t[k]+u[:, 0]*wide); rows.append((2*u**3-3*u*u+1)*a+(u**3-2*u*u+u)*c+(3*u*u-2*u**3)*b+(u**3-u*u)*d)
    return np.concatenate(out), np.concatenate(rows)
