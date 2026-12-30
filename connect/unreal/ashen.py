"""Ashen Engine in Unreal Editor 5. In Content/Python, with Python Editor Script, Interchange, glTF Exporter and Procedural Mesh Component enabled.
    import ashen
    link = ashen.link("/path/to/the/link")
Work in the new Ashen folder in the Outliner. What lies in it belongs to both programs. link.through takes a camera actor, link.look is Ashen's picture.
In a commandlet use link = ashen.Link(folder) and call link.tick() to open and between edits. Finish with link.leave().

Copyright 2026 the makers of Ashen Engine. Apache License 2.0."""
from bisect import bisect_right
from copy import deepcopy
import json
import math
from pathlib import Path
import re
import struct
from tempfile import TemporaryDirectory
import time
from uuid import uuid4

import unreal as ue

SIDE, LIGHT, COPIES, FULL = "unreal", "KHR_lights_punctual", "EXT_mesh_gpu_instancing", 683.     # a GLB counts candela and lux, now.json counts them in 683s
TRS = {"translation": "move", "rotation": "turn", "scale": "size"}
PBR = {"baseColorFactor": "color", "roughnessFactor": "rough", "metallicFactor": "metal", "emissiveFactor": "glow"}
MAKER = {"color": "BaseColorFactor", "rough": "RoughnessFactor", "metal": "MetallicFactor", "glow": "EmissiveFactor"}     # the same in the materials Interchange makes
MAT = ue.MaterialEditingLibrary
KINDS = ue.StaticMeshActor, ue.CameraActor, ue.PointLight, ue.SpotLight, ue.DirectionalLight


def read(file):
    with file.open("rb") as f:
        magic, version, size, n, kind = struct.unpack("<4sIII4s", f.read(20))
        if (magic, version, kind) != (b"glTF", 2, b"JSON"): raise ValueError(f"Not a GLB: {file}")
        doc = json.loads(f.read(n)); f.read(8)
        return doc, f.read()


def write(file, doc, data):
    text = json.dumps(doc, separators=(",", ":")).encode(); text += b" "*(-len(text) % 4)
    with file.open("wb") as f:
        f.write(struct.pack("<4sIII4s", b"glTF", 2, 28+len(text)+len(data), len(text), b"JSON")); f.write(text)
        f.write(struct.pack("<I4s", len(data), b"BIN\0")); f.write(data)


def apart(a, b, by=1e-5):
    by *= max(1, *(abs(x)*.02 for x in a))
    return max(abs(x-y) for x, y in zip(a, b)) > by and (len(a) != 4 or max(abs(x+y) for x, y in zip(a, b)) > by)


def product(a, b):
    x, y, z, w = a; X, Y, Z, W = b
    return [w*X+x*W+y*Z-z*Y, w*Y-x*Z+y*W+z*X, w*Z+x*Y-y*X+z*W, w*W-x*X-y*Y-z*Z]


def along(w, v, old, new):
    """Where a track is at a moment when what was `old` in it is `new`. This is how Ashen moves one too."""
    if w == "turn": x, y, z, s = old; return product(product(new, (-x, -y, -z, s)), v)
    return [a*(c/(b or 1)) if w in ("size", "power") else a+c-b for a, b, c in zip(v, old, new)]


def begun(w, old, now, new):
    """What a track has to begin with to be `new` where it is `now`. The way back of the one above."""
    return [(a or 1)*c/b if b else c for a, b, c in zip(old, now, new)] if w in ("size", "power") else along(w, old, now, new)


def alive(a):
    try: return ue.SystemLibrary.is_valid(a)
    except TypeError: return False                              # what was thrown away for good can no longer be asked


def rgb(c): return [c.r, c.g, c.b]


def lens(a): return a.get_component_by_class(ue.CameraComponent)


def lamp(a): return a.get_component_by_class(ue.LightComponent)


def aimed(a): return isinstance(a, (ue.CameraActor, ue.Light))


def turn(q, parent, child, sign=1):
    """Exchange Y and Z (a reflection). A camera or lamp looks down -Z in the file and along +X here."""
    x, y, z, w = q; h = math.sqrt(.5)
    if parent: x, y, z, w = (x-sign*y)*h, (y+sign*x)*h, (z+sign*w)*h, (w-sign*z)*h
    if child: x, y, z, w = (x-sign*y)*h, (y+sign*x)*h, (z-sign*w)*h, (w+sign*z)*h
    return x, y, z, w


def strength(c):
    v = c.get_editor_property("intensity")
    if isinstance(c, ue.DirectionalLightComponent): return v
    unit = c.get_editor_property("intensity_units")
    if unit == ue.LightUnits.CANDELAS: return v
    if unit == ue.LightUnits.UNITLESS: return v/16
    if unit == ue.LightUnits.LUMENS:
        cone = math.cos(math.radians(c.get_editor_property("outer_cone_angle"))) if isinstance(c, ue.SpotLightComponent) else -1
        return v/(2*math.pi*(1-cone))
    return 2**v/8


def depth(a):
    n = 0
    while a := a.get_attach_parent_actor(): n += 1
    return n


def where(a, up):
    """How a thing stands seen from `up`, or in the level without one."""
    root = a.root_component; parent = aimed(up)
    if up == a.get_attach_parent_actor(): p, r, s = (root.get_editor_property("relative_"+k) for k in ("location", "rotation", "scale3d")); r = r.quaternion()
    else:
        T = a.get_actor_transform()
        if up: T = T.make_relative(up.get_actor_transform())
        p, r, s = T.translation, T.rotation, T.scale3d
    x, y, z, w = turn((r.x, r.y, r.z, r.w), parent, aimed(a), -1)
    q = dict(move=[p.y/100, p.z/100, -p.x/100] if parent else [p.x/100, p.z/100, p.y/100], turn=[-x, -z, -y, w])
    if isinstance(a, ue.CameraActor):
        c = lens(a); q["fov"] = [2*math.atan(math.tan(math.radians(c.get_editor_property("field_of_view"))/2)/c.get_editor_property("aspect_ratio"))]
    elif isinstance(a, ue.Light):
        c = lamp(a); q.update(power=[strength(c)], hue=rgb(c.get_light_color()))
    else: q["size"] = [s.y, s.z, s.x] if parent else [s.x, s.z, s.y]
    return q


def place(a, q, up):
    root = a.root_component; parent = aimed(up); near = up == a.get_attach_parent_actor(); new = {}
    if "move" in q: x, y, z = (v*100 for v in q["move"]); new["translation"] = ue.Vector(-z, x, y) if parent else ue.Vector(x, z, y)
    if "turn" in q: x, y, z, w = q["turn"]; new["rotation"] = ue.Quat(*turn((-x, -z, -y, w), parent, aimed(a)))
    if "size" in q: x, y, z = q["size"]; new["scale3d"] = ue.Vector(z, x, y) if parent else ue.Vector(x, z, y)
    if new and not near:                                          # it hangs elsewhere now
        T = a.get_actor_transform(); T = T.make_relative(up.get_actor_transform()) if up else T
        for k, v in new.items(): T.set_editor_property(k, v)
        a.set_actor_transform(T.multiply(up.get_actor_transform()) if up else T, False, True)
    elif new:
        if "translation" in new: root.set_relative_location(new["translation"], False, True)
        if "rotation" in new: root.set_relative_rotation(new["rotation"].rotator(), False, True)
        if "scale3d" in new: root.set_relative_scale3d(new["scale3d"])
    if "fov" in q:
        c = lens(a); c.set_field_of_view(math.degrees(2*math.atan(math.tan(q["fov"][0]/2)*c.get_editor_property("aspect_ratio"))))
    if "power" in q:
        c = lamp(a)
        if not isinstance(c, ue.DirectionalLightComponent): c.set_editor_property("intensity_units", ue.LightUnits.CANDELAS)
        c.set_intensity(q["power"][0])
    if "hue" in q: lamp(a).set_light_color(ue.LinearColor(*q["hue"], 1.), True)


def painted(m):
    return dict(color=rgb(MAT.get_material_instance_vector_parameter_value(m, MAKER["color"])), **{w: [MAT.get_material_instance_scalar_parameter_value(m, MAKER[w])] for w in ("rough", "metal")})


def paint(m, q):
    for w, v in q.items():
        if len(v) > 1: MAT.set_material_instance_vector_parameter_value(m, MAKER[w], ue.LinearColor(*v[:3], 1.))
        else: MAT.set_material_instance_scalar_parameter_value(m, MAKER[w], v[0])
    MAT.update_material_instance(m)


def task(file, path):
    t = ue.AssetImportTask()
    for k, v in dict(filename=str(file), destination_path=path, automated=True, replace_existing=False, save=False).items(): t.set_editor_property(k, v)
    return t


def heaven(tools, path, cube, power):
    """The sky itself. It lights nothing, the sky light does."""
    m = tools.create_asset("Heaven", path, ue.Material, ue.MaterialFactoryNew()); new = lambda kind, **q: [e := MAT.create_material_expression(m, kind), [e.set_editor_property(k, v) for k, v in q.items()]][0]
    for k, v in dict(shading_model=ue.MaterialShadingModel.MSM_UNLIT, two_sided=True, is_sky=True).items(): m.set_editor_property(k, v)
    way, back = new(ue.MaterialExpressionCameraVectorWS), new(ue.MaterialExpressionMultiply, const_b=-1.); MAT.connect_material_expressions(way, "", back, "A")
    seen, bright = new(ue.MaterialExpressionTextureSampleParameterCube, texture=cube, parameter_name="sky"), new(ue.MaterialExpressionMultiply, const_b=power)
    MAT.connect_material_expressions(back, "", seen, "UVs"); MAT.connect_material_expressions(seen, "RGB", bright, "A"); MAT.connect_material_property(bright, "", ue.MaterialProperty.MP_EMISSIVE_COLOR); MAT.recompile_material(m)
    return m


_tinted = {}


def tinted(tools, parent):
    """Unreal's own material for a GLB leaves out the colors that points have. The same one with them."""
    if parent not in _tinted:
        path = "/Game/Ashen/Tinted"+uuid4().hex; root = parent.get_base_material(); m = tools.duplicate_asset(root.get_name(), path, root); way = ue.MaterialProperty.MP_BASE_COLOR
        old, word = MAT.get_material_property_input_node(m, way), MAT.get_material_property_input_node_output_name(m, way); ink, both = (MAT.create_material_expression(m, k) for k in (ue.MaterialExpressionVertexColor, ue.MaterialExpressionMultiply))
        if not all((MAT.connect_material_expressions(old, word, both, "A"), MAT.connect_material_expressions(ink, "", both, "B"), MAT.connect_material_property(both, "", way))): raise ValueError("Unreal's material for a GLB is not as it was, so colors on points are lost")
        MAT.recompile_material(m); new = tools.duplicate_asset(parent.get_name(), path, parent); MAT.set_material_instance_parent(new, m); MAT.update_material_instance(new); _tinted[parent] = new
    return _tinted[parent]


def assets(folder, file, doc, data):
    """Interchange makes the shapes, the materials and whatever bends. Where things stand, their names and all other motion stay with us."""
    path = "/Game/Ashen/W"+uuid4().hex; tools = ue.AssetToolsHelpers.get_asset_tools(); rows = doc["nodes"]; sky = file.with_suffix(".hdr"); up = {c: i for i, q in enumerate(rows) for c in q.get("children", ())}
    soft = [i for i, q in enumerate(rows) if "skin" in q or "mesh" in q and "targets" in doc["meshes"][q["mesh"]]["primitives"][0]]; firm = sorted({q["mesh"] for i, q in enumerate(rows) if "mesh" in q and i not in soft})
    meshes = [{**doc["meshes"][k], "name": f"AshMesh{k}X"} for k in firm]; nodes = [dict(name=f"AshMesh{k}X", mesh=at) for at, k in enumerate(firm)]; roots = list(range(len(nodes))); skins = []; new = {}

    def carry(i, own):
        """A bone with what hangs on it."""
        at = own[i] = len(nodes); new.setdefault(i, []).append(at); q = {k: v for k, v in rows[i].items() if k in ("name", *TRS)}; nodes.append(q); q["children"] = [carry(c, own) for c in rows[i].get("children", ())]
        if not q["children"]: del q["children"]
        return at
    for i in soft:                                                # each on its own, so that its bones bend it and nothing carries it
        root = len(nodes); roots.append(root); nodes.append(dict(name=f"AshRoot{i}X", children=[])); under = nodes[root]["children"]
        if "skin" in rows[i]:
            skin = doc["skins"][rows[i]["skin"]]; own = {}; under += [carry(j, own) for j in skin["joints"] if up.get(j) not in skin["joints"]]; skins.append({**{k: v for k, v in skin.items() if k != "skeleton"}, "joints": [own[j] for j in skin["joints"]]})
        new.setdefault(i, []).append(len(nodes)); under.append(len(nodes)); nodes.append(dict(name=f"AshBody{i}X", mesh=len(meshes), **({"skin": len(skins)-1} if "skin" in rows[i] else {}))); meshes.append({**doc["meshes"][rows[i]["mesh"]], "name": f"AshSoft{i}X"})
    clips = [dict(name="AshClip", samplers=c["samplers"], channels=[{**h, "target": {**h["target"], "node": k}} for h in c["channels"] for k in new.get(h["target"].get("node"), ())]) for c in doc.get("animations", ())]; clips = [c for c in clips if c["channels"]]
    whole = {**{k: v for k, v in doc.items() if k not in ("cameras", "extensions", "extensionsUsed")}, "meshes": meshes, "nodes": nodes, "skins": skins, "animations": clips, "materials": [{**m, "name": f"AshPaint{i}X"} for i, m in enumerate(doc.get("materials", ()))],
             "extensionsUsed": [e for e in doc.get("extensionsUsed", ()) if e.startswith("KHR_materials")], "scenes": [dict(nodes=roots)]}
    with TemporaryDirectory(dir=folder) as tmp:
        source = Path(tmp)/"Shapes.glb"; write(source, {k: v for k, v in whole.items() if v or k == "scene"}, data)
        shapes = task(source, path); air = task(sky, path) if sky.is_file() else None; tools.import_asset_tasks([shapes, *([air] if air else [])]); came = shapes.get_objects()
    named = lambda word, kind: {int(m[1]): o for o in came if isinstance(o, kind) and (m := re.search(rf"{word}(\d+)X", o.get_name()))}
    got, colors, bodies = named("AshMesh", ue.StaticMesh), named("AshPaint", ue.MaterialInstanceConstant), named("Ash(?:Soft|Body)", ue.SkeletalMesh); moves = {o.get_editor_property("skeleton"): o for o in came if isinstance(o, ue.AnimSequence)}
    if len(got) != len(firm) or len(bodies) != len(soft) or len(colors) != len(doc.get("materials", ())): raise ValueError(f"Unreal took {len(got)} of {len(firm)} shapes, {len(bodies)} of {len(soft)} bodies and {len(colors)} of {len(doc.get('materials', ()))} materials")
    for m in got.values(): m.set_editor_property("allow_cpu_access", True)
    for i in {p["material"] for q in doc["meshes"] for p in q["primitives"] if "COLOR_0" in p["attributes"] and "material" in p}: MAT.set_material_instance_parent(colors[i], tinted(tools, colors[i].get_editor_property("parent"))); MAT.update_material_instance(colors[i])
    for m in came:                                                # many parts share a picture, and small ones of it would mix them
        if isinstance(m, ue.Texture2D): m.set_editor_property("never_stream", True)
    cube = air.get_objects()[0] if air and air.get_objects() else None; power = 2**doc["scenes"][0].get("extras", {}).get("exposure", 0)
    return got, [colors[i] for i in range(len(colors))], {i: (m, moves.get(m.get_editor_property("skeleton"))) for i, m in bodies.items()}, cube and (cube, power, heaven(tools, path, cube, power))


def surface(m):
    """A dent need not change the bounds or the number of faces. Compare Unreal arrays, never walk the vertices in Python. A mesh whose points Unreal will not show tells less. Of a thing that is there many times it is where each one stands."""
    if isinstance(m, ue.InstancedStaticMeshComponent): return m.get_editor_property("per_instance_sm_data").copy()      # the list itself goes on changing
    if not m.get_editor_property("allow_cpu_access"): b = m.get_bounding_box(); return m.get_num_triangles(0), b.min, b.max
    return tuple(ue.ProceduralMeshLibrary.get_section_from_static_mesh(m, 0, j)[:2] for j in range(m.get_num_sections(0)))


def shape(a):
    if isinstance(a, ue.StaticMeshActor):
        many = a.get_component_by_class(ue.InstancedStaticMeshComponent); c = many or a.static_mesh_component; m = c.get_editor_property("static_mesh")
        if many and not many.get_instance_count(): return ()
        if m: return (m, tuple(c.get_materials()), *([many.get_instance_count(), many] if many else []))
    if isinstance(a, ue.SpotLight):
        c = lamp(a); return c.get_editor_property("inner_cone_angle"), c.get_editor_property("outer_cone_angle")
    return ()


def append(doc, data, file, asset):
    """Export just this asset. No world export, selection changes or matching by actor label."""
    options = ue.GLTFExportOptions(); options.set_editor_property("export_uniform_scale", .01); options.set_editor_property("bake_material_inputs", ue.GLTFMaterialBakeMode.DISABLED)
    ue.GLTFExporter.export_to_gltf(asset, str(file), options, set())
    other, raw = read(file); file.unlink()
    for v in other.get("bufferViews", ()): v["byteOffset"] = len(data)+v.get("byteOffset", 0)
    data.extend(raw); doc["buffers"][0]["byteLength"] = len(data)
    for key, rows, field in (("bufferViews", "accessors", "bufferView"), ("bufferViews", "images", "bufferView"), ("images", "textures", "source"), ("samplers", "textures", "sampler")):
        for v in other.get(rows, ()):
            if field in v: v[field] += len(doc.get(key, ()))
    for m in other.get("materials", ()):
        for group in (m, m.get("pbrMetallicRoughness", {}), *m.get("extensions", {}).values()):
            for k, v in group.items():
                if k.endswith("Texture"): v["index"] += len(doc.get("textures", ()))
    for mesh in other.get("meshes", ()):
        for p in mesh["primitives"]:
            for k in p["attributes"]: p["attributes"][k] += len(doc["accessors"])
            if "indices" in p: p["indices"] += len(doc["accessors"])
            if "material" in p: p["material"] += len(doc.get("materials", ()))
    for k in ("bufferViews", "accessors", "images", "textures", "samplers", "materials", "meshes"):
        if other.get(k): doc.setdefault(k, []).extend(other[k])
    for ext in other.get("extensionsUsed", ()):
        if ext not in doc.setdefault("extensionsUsed", []): doc["extensionsUsed"].append(ext)
    return other


def copies(doc, data, row):
    """Where each copy of a shape stands that is there many times, or None."""
    q = row.get("extensions", {}).get(COPIES, {}).get("attributes")
    if not q: return None
    def rows(k, n):
        if k not in q: return None
        r = doc["accessors"][q[k]]; b = doc["bufferViews"][r["bufferView"]]; v = struct.unpack_from(f"<{n*r['count']}f", data, b.get("byteOffset", 0)+r.get("byteOffset", 0)); return [v[i:i+n] for i in range(0, len(v), n)]
    at, way, wide = rows("TRANSLATION", 3), rows("ROTATION", 4), rows("SCALE", 3); many = len(at or way or wide)
    out = []
    for (x, y, z), (a, b, c, w), (i, j, k) in zip(at or [(0, 0, 0)]*many, way or [(0, 0, 0, 1)]*many, wide or [(1, 1, 1)]*many):
        T = ue.Transform(); T.translation = ue.Vector(100*x, 100*z, 100*y); T.rotation = ue.Quat(-a, -c, -b, w); T.scale3d = ue.Vector(i, k, j); out.append(T)
    return out


def spread(doc, data, row, c):
    """The way back: where every copy stands."""
    T = [c.get_instance_transform(i, False) for i in range(c.get_instance_count())]; told = {}
    for k, kind, v in (("TRANSLATION", "VEC3", [(q.x/100, q.z/100, q.y/100) for t in T for q in (t.translation,)]), ("ROTATION", "VEC4", [(-q.x, -q.z, -q.y, q.w) for t in T for q in (t.rotation,)]), ("SCALE", "VEC3", [(q.x, q.z, q.y) for t in T for q in (t.scale3d,)])):
        data.extend(b"\0"*(-len(data) % 4)); raw = struct.pack(f"<{len(v)*len(v[0])}f", *(x for q in v for x in q)) if v else b""; told[k] = len(doc["accessors"])
        doc["accessors"].append(dict(bufferView=len(doc["bufferViews"]), componentType=5126, count=len(v), type=kind)); doc["bufferViews"].append(dict(buffer=0, byteOffset=len(data), byteLength=len(raw))); data.extend(raw)
    doc["buffers"][0]["byteLength"] = len(data); row.setdefault("extensions", {})[COPIES] = dict(attributes=told)
    if COPIES not in doc.setdefault("extensionsUsed", []): doc["extensionsUsed"].append(COPIES)


def light(row): return row.get("extensions", {}).get(LIGHT, {}).get("light")


def record(doc, row, a, q):
    for k, w in TRS.items():
        if w in q: row[k] = q[w]
    if "fov" in q:
        eyes = doc.setdefault("cameras", [])
        if "camera" not in row: row["camera"] = len(eyes); eyes.append(dict(type="perspective", perspective=dict(znear=.05)))
        eyes[row["camera"]]["perspective"].update(yfov=q["fov"][0], aspectRatio=lens(a).get_editor_property("aspect_ratio"))
    if "power" in q:
        lights = doc.setdefault("extensions", {}).setdefault(LIGHT, dict(lights=[]))["lights"]
        if LIGHT not in doc.setdefault("extensionsUsed", []): doc["extensionsUsed"].append(LIGHT)
        if light(row) is None:
            row.setdefault("extensions", {})[LIGHT] = dict(light=len(lights))
            lights.append(dict(type="spot" if isinstance(a, ue.SpotLight) else "directional" if isinstance(a, ue.DirectionalLight) else "point"))
        v = lights[light(row)]; v.update(intensity=q["power"][0]*FULL, color=q["hue"])
        if isinstance(a, ue.SpotLight):
            inner, outer = shape(a); v["spot"] = dict(innerConeAngle=math.radians(inner), outerConeAngle=math.radians(outer))


def clear(actors, owned):
    for a in reversed(owned):
        if alive(a): actors.destroy_actor(a)


class World:
    def __init__(self, link, k):
        self.link = link; self.owned = []; self.nodes = {}; self.keys = {}; self.names = {}; self.paints = {}; self.base = {}; self.tracks = []; self.members = {}; self.up = {}
        file = link.theirs/f"world-{k}.glb"; self.doc, self.data = read(file)
        self.meshes, self.colors, self.bodies, sky = assets(link.own, file, self.doc, self.data)
        try:
            self.paints = {"materials."+m["name"]: a for m, a in zip(self.doc.get("materials", ()), self.colors)}
            self.bones = {j for q in self.doc.get("skins", ()) for j in q["joints"]}; self.bent = []
            for i in self.doc["scenes"][0]["nodes"]: self.bring(i, None)
            if sky:
                c = self.spawn(ue.SkyLight, "Sky").get_component_by_class(ue.SkyLightComponent); cube, power, paint_ = sky
                c.set_editor_property("source_type", ue.SkyLightSourceType.SLS_SPECIFIED_CUBEMAP); c.set_editor_property("lower_hemisphere_is_black", False); c.set_cubemap(cube); c.set_intensity(power); c.recapture_sky()
                a = self.spawn(ue.StaticMeshActor, "Heaven"); a.set_actor_scale3d(ue.Vector(40000, 40000, 40000)); c = a.static_mesh_component; c.set_static_mesh(ue.load_asset("/Engine/BasicShapes/Sphere")); c.set_material(0, paint_)
                c.set_cast_shadow(False); c.set_collision_enabled(ue.CollisionEnabled.NO_COLLISION)
            self.animate(); self.members = self.first = self.present(); self.surfaces = {m: surface(m) for m in (*self.meshes.values(), *self.shapes())}; self.original = dict(self.surfaces); self.next = 0
            self.was = self.values(); self.base = dict(self.was); self.parts = self.inner()
        except Exception:
            clear(link.actors, self.owned); raise

    def spawn(self, kind, name):
        a = self.link.actors.spawn_actor_from_class(kind, ue.Vector(), ue.Rotator(), transient=True)
        self.owned.append(a); a.set_folder_path(self.link.outliner); a.set_actor_label(name); a.root_component.set_mobility(ue.ComponentMobility.MOVABLE)
        return a

    def bring(self, i, parent):
        if i in self.bones: return
        row = self.doc["nodes"][i]; j = light(row); q = {w: row[k] for k, w in TRS.items() if k in row}
        kind = ue.SkeletalMeshActor if i in self.bodies else ue.StaticMeshActor
        if j is not None:
            v = self.doc["extensions"][LIGHT]["lights"][j]; kind = {"spot": ue.SpotLight, "point": ue.PointLight, "directional": ue.DirectionalLight}[v["type"]]
            q.update(power=[v.get("intensity", 1)/FULL], hue=v.get("color", [1, 1, 1]))
        if "camera" in row:
            kind = ue.CameraActor; eye = self.doc["cameras"][row["camera"]]["perspective"]; q["fov"] = [eye["yfov"]]
        a = self.spawn(kind, row["name"]); self.nodes[a] = i; self.up[a] = parent; key = row.get("extras", {}).get("ashen", "")
        if key and len(key) < 200: self.keys[a] = key
        if parent:
            keep = ue.AttachmentRule.KEEP_RELATIVE; a.attach_to_actor(parent, "None", keep, keep, keep, False)
        if i in self.bodies:
            c = a.skeletal_mesh_component; body, clip = self.bodies[i]; c.set_skinned_asset_and_update(body)
            if clip: c.set_update_animation_in_editor(True); self.bent.append((c, clip)); self.bend(0.)
        elif "mesh" in row and (stand := copies(self.doc, self.data, row)):
            kit = ue.get_engine_subsystem(ue.SubobjectDataSubsystem); root = kit.k2_gather_subobject_data_for_instance(a)[0]
            new, why = kit.add_new_subobject(ue.AddNewSubobjectParams(parent_handle=root, new_class=ue.HierarchicalInstancedStaticMeshComponent)); c = a.get_component_by_class(ue.HierarchicalInstancedStaticMeshComponent)
            if not c: raise ValueError(f"Unreal took no copies of {row['name']}: {why}")
            c.set_mobility(ue.ComponentMobility.MOVABLE); c.set_static_mesh(self.meshes[row["mesh"]]); c.add_instances(stand, False)
        elif "mesh" in row: a.static_mesh_component.set_static_mesh(self.meshes[row["mesh"]])
        if "camera" in row:
            c = lens(a); c.set_aspect_ratio(eye["aspectRatio"]); q_ = c.get_editor_property("post_process_settings")
            for k, v in dict(auto_exposure_method=ue.AutoExposureMethod.AEM_MANUAL, auto_exposure_apply_physical_camera_exposure=False, auto_exposure_bias=0.).items(): q_.set_editor_property("override_"+k, True); q_.set_editor_property(k, v)      # one is white
            c.set_editor_property("post_process_settings", q_)
        if j is not None and kind != ue.DirectionalLight:
            c = lamp(a); c.set_attenuation_radius(100*v.get("range", 60)); c.set_source_radius(100*v.get("extras", {}).get("radius", .05))
            if kind == ue.SpotLight:
                cone = v["spot"]; c.set_outer_cone_angle(math.degrees(cone["outerConeAngle"])); c.set_inner_cone_angle(math.degrees(cone["innerConeAngle"]))
        if aimed(a): q.setdefault("turn", [0, 0, 0, 1])
        place(a, q, parent)
        for child in row.get("children", ()): self.bring(child, a)

    def present(self):
        """What is in our folder of the Outliner or hangs on something of ours. All of it belongs to both programs."""
        here = {a: (up if alive(up := self.up[a]) else None, shape(a)) for a in self.nodes if alive(a)}     # Ashen's own stay under what they came with
        for a in self.link.actors.get_all_level_actors() if self.members else ():
            if a in here or a in self.owned or not isinstance(a, KINDS): continue
            up = a
            while up and up not in here: up = up.get_attach_parent_actor()
            if up or str(a.get_folder_path()).split("/")[0] == self.link.outliner: here[a] = a.get_attach_parent_actor(), shape(a)
        return here

    def shapes(self):
        return list(dict.fromkeys(m for a, (_, form) in self.members.items() if form and isinstance(a, ue.StaticMeshActor) for m in (form[0], *form[3:])))

    def reshaped(self):
        meshes = self.shapes()
        if not meshes: return False
        m = meshes[self.next % len(meshes)]; self.next += 1
        now = surface(m)
        if m in self.surfaces and self.surfaces[m] == now: return False
        self.surfaces[m] = now; return True

    def where(self, a):
        up = self.members[a][0]
        return where(a, up if up in self.members else None)

    def still(self, a, key=None):
        """The same, with what a track moves as it was before."""
        edits = self.link.edits.get(key, {}); now = painted(a) if key in self.paints else self.where(a)
        return {w: edits[w][1] if w in edits else self.rest.get((a, w), v) for w, v in now.items()}

    def inner(self):
        """Moving a piece of a model changes the shape of the model."""
        return {a: self.where(a) for a in self.members if a in self.nodes and a not in self.keys}

    def values(self):
        return {**{k: self.where(a) for a, k in self.keys.items() if a in self.members}, **{k: painted(m) for k, m in self.paints.items()}}

    def change(self, key, obj, q):
        if key in self.paints: paint(obj, q); self.was[key] = painted(obj)
        else: place(obj, q, self.members[obj][0]); self.was[key] = self.where(obj)

    def whole(self):
        doc = deepcopy(self.doc); data = bytearray(self.data); nodes = doc["nodes"]; scene = doc["scenes"][0]; scene["nodes"] = []
        taken = {r["name"] for r in nodes} | set(self.names.values()) | set(self.base); index = {}; meshes = {}; colors = {m: i for i, m in enumerate(self.colors)}
        for row in nodes: row["children"] = [c for c in row.get("children", ()) if c in self.bones]
        for a in self.members:
            if a in self.nodes: index[a] = self.nodes[a]; continue
            if a not in self.names:
                name = a.get_actor_label(); word = name; i = 1
                while word in taken: i += 1; word = f"{name}_{i}"
                self.names[a] = word; taken.add(word)
            index[a] = len(nodes); nodes.append(dict(name=self.names[a], children=[]))
        for i, row in enumerate(nodes):
            if len(row.get("extras", {}).get("ashen", "")) > 200 and i not in index.values(): scene["nodes"].append(i)
        for i, m in enumerate(self.colors):
            p = doc["materials"][i]["pbrMetallicRoughness"]; q = self.still(m, "materials."+doc["materials"][i]["name"])
            p.update(baseColorFactor=[*q["color"], p["baseColorFactor"][3]], roughnessFactor=q["rough"][0], metallicFactor=q["metal"][0])
        with TemporaryDirectory(dir=self.link.own) as tmp:
            file = Path(tmp)/"asset.glb"
            for a, (parent, form) in self.members.items():
                i = index[a]; row = nodes[i]
                if parent in index: nodes[index[parent]]["children"].append(i)
                else: scene["nodes"].append(i)
                record(doc, row, a, self.still(a, self.keys.get(a)))
                if not isinstance(a, ue.StaticMeshActor): continue
                if a in self.first and form == self.first[a][1] and all(self.original[m] == self.surfaces[m] for m in (*form[:1], *form[3:])): continue
                for k in ("mesh", "skin", "weights"): row.pop(k, None)
                row.get("extensions", {}).pop(COPIES, None)
                if not form: continue
                mesh, slots = form[:2]
                if mesh not in meshes: meshes[mesh] = append(doc, data, file, mesh)["meshes"][0]
                new = deepcopy(meshes[mesh])
                for p, m in zip(new["primitives"], slots):
                    if m and m not in colors:
                        colors[m] = len(doc["materials"]); append(doc, data, file, m)
                    if m: p["material"] = colors[m]
                if len(form) > 2: spread(doc, data, row, form[3])
                row["mesh"] = len(doc["meshes"]); doc["meshes"].append(new)
        for row in nodes: row["children"] or row.pop("children")
        new = self.link.own/"world.new"; write(new, doc, data); new.replace(self.link.own/f"world-{self.link.last+1}.glb"); self.link.last += 1
        for a, name in self.names.items():
            if a in index and a not in self.keys: self.keys[a] = name; self.was[name] = self.where(a)

    def animate(self):
        """Ashen writes tightly packed floats and linear keys, including KHR_animation_pointer."""
        def rows(i):
            r = self.doc["accessors"][i]; b = self.doc["bufferViews"][r["bufferView"]]; start = b.get("byteOffset", 0)+r.get("byteOffset", 0)
            return memoryview(self.data)[start:start+b["byteLength"]].cast("f")
        actors = {i: a for a, i in self.nodes.items()}; eyes = {}; lights = {}
        for i, r in enumerate(self.doc["nodes"]):
            if "camera" in r: eyes[r["camera"]] = actors[i]
            if light(r) is not None: lights[light(r)] = actors[i]
        for clip in self.doc.get("animations", ()):
            for ch in clip["channels"]:
                t = ch["target"]; s = clip["samplers"][ch["sampler"]]; path = t["path"]
                if t.get("node") in self.bones: continue               # the clip has these
                if path in TRS: a, w = actors[t["node"]], TRS[path]
                elif path == "pointer":
                    p = t["extensions"]["KHR_animation_pointer"]["pointer"].split("/")
                    if p[1] == "materials" and p[-1] in PBR: a, w = self.colors[int(p[2])], PBR[p[-1]]
                    elif p[1] == "cameras": a, w = eyes[int(p[2])], "fov"
                    elif p[2] == LIGHT: a, w = lights[int(p[4])], "power" if p[-1] == "intensity" else "hue"
                    else: continue
                else: continue
                times, values = rows(s["input"]), rows(s["output"]); n = len(values)//len(times); v = [*values[:n]]
                self.tracks.append((a, w, times, values, [v[0]/FULL] if w == "power" else v[:3] if w == "color" else v))
        self.at = 0.; self.moved = {}; keys = self.called(); self.begin = {(k, w): v for a, w, _, _, v in self.tracks if (k := keys.get(a))}; self.animated = dict(self.begin); self.rest = {(a, w): v for a, w, *_ in self.tracks if (v := (where(a, self.up[a]) if a in self.up else painted(a)).get(w))}

    def bend(self, at):
        """The editor moves no clip while its views stand still. One that begins shows its first moment at once."""
        for c, clip in self.bent:
            if alive(c): c.set_animation_mode(ue.AnimationMode.ANIMATION_BLUEPRINT); c.override_animation_data(clip, False, True, at, 0.)

    def called(self): return {**self.keys, **{m: k for k, m in self.paints.items()}}

    def shifted(self, key, w):
        """Where a track is now, with what somebody moved of it."""
        v = self.animated[key, w]; return along(w, v, self.begin[key, w], self.moved[key, w]) if (key, w) in self.moved else v

    def seek(self, at):
        if at == self.at: return
        self.at = at; keys = self.called()
        for a, w, times, values, _ in self.tracks:
            if not alive(a): continue
            j = min(bisect_right(times, at), len(times)-1); i = max(0, j-1); n = len(values)//len(times)
            u = min(1., (at-times[i])/(times[j]-times[i])) if j > i else 0.
            left, right = values[i*n:i*n+n], values[j*n:j*n+n]
            sign = -1 if w == "turn" and sum(x*y for x, y in zip(left, right)) < 0 else 1
            v = [(1-u)*x+u*sign*y for x, y in zip(left, right)]
            if w == "turn": v = [x/math.hypot(*v) for x in v]
            if w == "power": v[0] /= FULL
            if key := keys.get(a): self.animated[key, w] = v[:3] if w == "color" else v; v = self.shifted(key, w)
            if a in self.up: place(a, {w: v}, self.up[a])
            else: paint(a, {w: v})
        self.bend(at)
        self.was = {**self.was, **self.values()}; self.parts = self.inner()


class Link:
    def __init__(self, folder):
        self.theirs, self.own = (Path(folder).expanduser().resolve()/k for k in ("ashen", SIDE)); self.own.mkdir(exist_ok=True)
        self.actors = ue.get_editor_subsystem(ue.EditorActorSubsystem); self.editor = ue.get_editor_subsystem(ue.UnrealEditorSubsystem); self.level = self.editor.get_editor_world()
        self.outliner = "Ashen_"+uuid4().hex[:8]
        self.start = self.last = max((int(m[1]) for p in self.own.iterdir() if (m := re.fullmatch(r"world-(\d+)\.glb", p.name))), default=0)
        file = self.own/"now.json"; was = json.loads(file.read_bytes()) if file.exists() else {}
        self.n = was.get("n", 0); self.edits = was.get("edits", {}); self.world = was.get("world", 0); self.made = self.n*bool(self.world); self.on = 0;     # what Ashen has not heard yet counts
        self.here = self.mark = self.asked = self.wrong = None; self.dirty = 0.; self.due = self.busy = False
        self.old = {}; self.through = self.shown = self.look = self.drawn = self.handle = None; self.at = self.next = 0.

    def gather(self, off=False):
        h = self.here; now = time.monotonic(); at = time.time(); members = h.present()
        if members != h.members: h.members = members; self.dirty = now
        inner = h.inner()
        if inner != h.parts: h.parts = inner; self.dirty = now
        if h.reshaped(): self.dirty = now
        for key, q in h.values().items():
            new = {w: [self.n+1, v, at] for w, v in q.items() if apart(v, h.was[key][w])}
            for w, e in new.items():                              # Ashen counts what is on a track from where that begins
                if (key, w) in h.begin: e[1] = h.moved[key, w] = begun(w, h.begin[key, w], h.animated[key, w], e[1])
            if new: h.was[key] = q; self.edits.setdefault(key, {}).update(new); self.due = True
        if self.dirty and (off or now-self.dirty > .8):
            self.dirty = now+5; h.whole(); self.world, self.made = self.last, self.n+1; self.dirty = 0.; self.due = True

    def load(self, k, called):
        old = self.here; h = World(self, k)
        try:
            for a, name in old.keys.items() if old else ():        # an edit of something new, which may hang elsewhere there
                key = called.get(name); b = next((b for b, q in h.keys.items() if q == key), None)
                if b and alive(a) and (own := self.edits.get(name, {}).keys() & set(TRS.values())):
                    b.set_actor_transform(a.get_actor_transform(), False, True); now = where(b, h.up[b]); self.edits[name].update({w: [self.edits[name][w][0], now[w], *self.edits[name][w][2:]] for w in own}); place(b, h.base[key], h.up[b])
            mine = {a: old.names.get(a) for a in old.members if a not in old.nodes} if old else {a: n for a, n in self.old.items() if called.get(n) in h.base}
            clear(self.actors, [*(old.owned if old else ()), *mine]); self.old = {}      # what somebody made is in the new world
        except Exception:
            clear(self.actors, h.owned); raise
        self.here, self.on = h, k; self.world = self.made = 0; self.wrong = self.asked = None; self.due = True
        self.edits = {key: q for name, q in self.edits.items() if (key := name if name in h.base else called.get(name)) in h.base}
        ue.log(f"Ashen world {k} in {self.outliner}")

    def hear(self):
        file = self.theirs/"now.json"; mark = file.stat().st_mtime_ns
        if mark == self.mark: return
        q = json.loads(file.read_bytes()); seen = q.get("seen", {}).get(SIDE, 0); wrong = q.get("wrong", {}).get(SIDE, {})
        self.n = max(self.n, seen)
        self.edits = {key: new for key, fields in self.edits.items() if (new := {w: e for w, e in fields.items() if e[0] > seen})}
        reason = wrong.get("why") if self.world and wrong.get("world") == self.world else None
        if reason and reason != self.wrong: ue.log_warning("Ashen: "+reason)
        self.wrong = reason
        if q["world"] != self.on:
            if not self.asked or self.asked[0] != q["world"]: self.asked = q["world"], self.n+self.due
            if self.made > seen or self.on and (self.asked[1] > seen or self.dirty or self.wrong): return
            self.load(q["world"], q.get("names", {}).get(SIDE, {}))
        h = self.here
        for _ in range(8):                                        # what hangs on something else now stays where Ashen says, so go round until nothing moves any more
            again = False; placed = sorted(((k, a) for a, k in h.keys.items() if a in h.members and a in h.nodes), key=lambda q: depth(q[1]))
            for key, a in (*placed, *h.paints.items()):
                if key not in h.base: continue
                told = {**q.get("things", {}).get(key, {}), **{w: e[1] for w, e in self.edits.get(key, {}).items()}}; now = h.where(a) if a in h.up else painted(a)
                for w in h.base[key]:
                    if (key, w) not in h.begin: told.setdefault(w, h.base[key][w]); continue
                    if w in told: h.moved[key, w] = told[w]
                    else: h.moved.pop((key, w), None)
                    told[w] = h.shifted(key, w)
                new = {w: v for w, v in told.items() if w in now and apart(v, now[w], 6e-3 if w in ("hue", "color") else 1e-5)}
                if new: h.change(key, a, new); again = True
            if not again: break
        if "look" in q and q["look"] != self.drawn:
            self.look = ue.RenderingLibrary.import_file_as_texture2d(self.level, str(self.theirs/"look.png")); self.drawn = q["look"]
        self.mark = mark

    def speak(self, off=False):
        eye = where(self.through, None) if self.through and alive(self.through) else None
        shown = dict(at=round(self.at, 3), eye=eye)
        if not self.due and shown == self.shown and not off: return
        new = self.own/"now.json.new"; new.write_text(json.dumps(dict(n=self.n+1, edits=self.edits, world=self.world, off=off, **shown)), encoding="utf8"); new.replace(self.own/"now.json")
        self.n += 1; self.due = False; self.shown = shown
        if self.world and self.made == self.n and self.last > self.start+1: (self.own/f"world-{self.last-1}.glb").unlink(missing_ok=True)

    def tick(self):
        if self.busy: return
        if self.editor.get_editor_world() != self.level: self.leave(); return
        self.busy = True
        try:
            if self.here: self.gather()
            self.hear()
            if self.here: self.here.seek(self.at)
            self.speak()
        finally: self.busy = False

    def beat(self, delta):
        if time.monotonic() < self.next: return
        self.next = time.monotonic()+.15
        try: self.tick()
        except Exception as exc: self.next += 5; ue.log_warning(f"Ashen: {exc}")

    def leave(self, last=False):
        """Say goodbye, and take Ashen's things along. What somebody made here stays."""
        if self.handle is not None: ue.unregister_slate_post_tick_callback(self.handle); self.handle = None
        if self.on:
            here = self.editor.get_editor_world() == self.level
            try:
                if here: self.gather(True)
            finally:
                self.on = 0
                try: self.speak(True)
                finally:
                    if here and not last: clear(self.actors, self.here.owned)


_active = None


def link(folder):
    global _active
    was = _active
    if was: was.leave()
    _active = Link(folder)
    if was and was.here and was.own == _active.own: _active.old = {a: n for a, n in was.here.names.items() if alive(a) and a in was.here.members}
    _active.tick(); _active.handle = ue.register_slate_post_tick_callback(_active.beat)
    return _active


def goodbye():
    if _active: _active.leave(True)


ue.register_python_shutdown_callback(goodbye)
