"""Ashen Engine in Blender. Put this in with Edit > Preferences > Add-ons > Install from Disk, then find Ashen in the sidebar of the
3D view (N). Link a folder that `./run.sh agent link SCENE` made and both programs stay in the same world: move a thing here and it
moves there, and Ashen's picture of it comes back.

Copyright 2026 the makers of Ashen Engine. Apache License 2.0."""
import json
import math
import os
import re
import sys
import time

import bpy
from mathutils import Euler, Matrix, Quaternion, Vector

bl_info = {"name": "Ashen Engine", "author": "Ashen Engine", "version": (1, 0, 0), "blender": (4, 2, 0), "location": "3D View > Sidebar > Ashen", "description": "Work in the same world as Ashen Engine", "category": "Import-Export"}
WORD, FULL = "ashen", 683.
UP = Matrix(((1, 0, 0, 0), (0, 0, -1, 0), (0, 1, 0, 0), (0, 0, 0, 1)))            # from Y up, as files have it, to Z up


# ---- whole worlds ------------------------------------------------------------------------------------------------
def curves(what):
    """Every curve that moves something, in any version of Blender."""
    data = getattr(what, "animation_data", None); action = data and data.action
    if not action: return []
    if hasattr(action, "layers"): return [c for layer in action.layers for strip in layer.strips for bag in strip.channelbags if bag.slot == data.action_slot for c in bag.fcurves]
    return list(action.fcurves)


def take(path, sky=None):
    """Bring a .glb in as it looks and moves in Ashen. Gives what came."""
    before, moves = set(bpy.data.objects), set(bpy.data.actions); bpy.ops.import_scene.gltf(filepath=path); new = [o for o in bpy.data.objects if o not in before]; s = bpy.context.scene
    for o in new:
        if o.type != "LIGHT" or o.data.type == "SUN": continue
        for c in curves(o.data):                           # Blender takes the strength of a lamp for another one when it changes in time
            if c.data_path == "energy" and c.keyframe_points:
                off = 4*math.pi if abs(c.evaluate(0)*4*math.pi-still(path, o.name)) < .02*max(1e-6, still(path, o.name)) else 1
                for k in c.keyframe_points: k.co.y *= off; k.handle_left.y *= off; k.handle_right.y *= off
        if not o.data.shadow_soft_size: o.data.shadow_soft_size = float(o.get("radius", .05))
    for m in {m.material for o in new for m in o.material_slots if m.material and m.material.node_tree}:      # clear things need to be told so in the quick renderer
        if any(n.type == "BSDF_PRINCIPLED" and n.inputs["Transmission Weight"].default_value > 0 for n in m.node_tree.nodes) and hasattr(m, "use_raytrace_refraction"): m.use_raytrace_refraction = True; s.eevee.use_raytracing = True
    eyes = [o for o in new if o.type == "CAMERA"]
    if eyes: s.camera = next((o for o in eyes if re.sub(r"\.\d+$", "", o.name) == "camera"), eyes[0])
    if eyes and any(WORD in o for o in new): s.render.resolution_x, s.render.resolution_y = shape(path)
    ends = [k for a in bpy.data.actions if a not in moves for k in a.frame_range]; s.frame_start, s.frame_end = 0, max(1, math.ceil(max(ends, default=1)))
    if new and any(WORD in o for o in new): s.view_settings.view_transform = "Khronos PBR Neutral" if "Khronos PBR Neutral" in s.view_settings.bl_rna.properties["view_transform"].enum_items else "Standard"
    still(path, ""); s.view_settings.exposure = _told[path].get("exposure", 0); beat = s.render.fps/s.render.fps_base
    for q in _told[path].get("cuts", ()):                  # a marker on the timeline changes the camera, as a cut does
        eye = next((o for o in eyes if re.sub(r"\.\d+$", "", o.name) == q["camera"]), None)
        if eye: s.timeline_markers.new(q["camera"], frame=round(q["at"]*beat)).camera = eye
    heard = os.path.splitext(path)[0]+".wav"
    if os.path.isfile(heard): line = s.sequence_editor_create(); (line.strips if hasattr(line, "strips") else line.sequences).new_sound("Ashen", heard, 1, 0)
    if sky and os.path.isfile(sky): heaven(sky)
    return new


_files, _shapes, _told = {}, {}, {}


def still(path, name):
    """How strong a lamp is at the start, as the file has it."""
    if path not in _files:
        with open(path, "rb") as f: head = f.read(20); text = f.read(int.from_bytes(head[12:16], "little")) if head[:4] == b"glTF" else head+f.read()
        root = json.loads(text); _told[path] = root.get("scenes", [{}])[0].get("extras") or {}; _shapes[path] = next((q["perspective"].get("aspectRatio") for q in root.get("cameras", []) if "perspective" in q), None); lamps = root.get("extensions", {}).get("KHR_lights_punctual", {}).get("lights", []); _files[path] = {q.get("name"): lamps[q["extensions"]["KHR_lights_punctual"]["light"]].get("intensity", 1)/FULL*4*math.pi for q in root.get("nodes", []) if "KHR_lights_punctual" in q.get("extensions", {})}
    return _files[path].get(re.sub(r"\.\d+$", "", name), 0)


def shape(path):
    """The size of a picture that has the shape the camera of a file sees."""
    still(path, ""); wide = _shapes.get(path) or 16/9; return (1920, round(1920/wide)) if wide >= 1 else (round(1920*wide), 1920)


def heaven(path):
    """The sky of Ashen all round, which lights the scene too."""
    s = bpy.context.scene; world = bpy.data.worlds.new("Ashen sky"); s.world = world
    if hasattr(world, "use_nodes") and not world.node_tree: world.use_nodes = True
    tree = world.node_tree; tree.nodes.clear(); out, back, picture, place, where = (tree.nodes.new(k) for k in ("ShaderNodeOutputWorld", "ShaderNodeBackground", "ShaderNodeTexEnvironment", "ShaderNodeMapping", "ShaderNodeTexCoord"))
    picture.image = bpy.data.images.load(path, check_existing=True); place.inputs["Rotation"].default_value[2] = math.pi/2
    for a, b in ((where.outputs["Generated"], place.inputs["Vector"]), (place.outputs[0], picture.inputs[0]), (picture.outputs[0], back.inputs[0]), (back.outputs[0], out.inputs[0])): tree.links.new(a, b)


def give(path):
    """Everything in the scene as a .glb that Ashen takes back."""
    s = bpy.context.scene; cuts = [{"at": m.frame/(s.render.fps/s.render.fps_base), "camera": m.camera.name} for m in sorted(s.timeline_markers, key=lambda m: m.frame) if m.camera]
    s["cuts"] = cuts
    air = background(s.world)
    if air: s["sky"] = air
    wide = {o: o.data for o in s.objects if o.type == "LIGHT" and o.data.type == "AREA"}      # files have no lamps with a surface, so each goes as a wide spot as strong
    for o, lamp in wide.items(): new = bpy.data.lights.new(lamp.name, "SPOT"); new.energy, new.color, new.spot_size, new.spot_blend, new.shadow_soft_size = lamp.energy*4, lamp.color, math.radians(160), 1, lamp.size/2; o.data = new
    known = bpy.ops.export_scene.gltf.get_rna_type().properties.keys(); want = dict(filepath=path, export_format="GLB", use_active_scene=True, export_extras=True, export_cameras=True, export_lights=True, export_yup=True, export_apply=False, export_animations=True, export_animation_mode="SCENE", export_anim_scene_split_object=False, export_pointer_animation=True, export_convert_animation_pointer=True, export_force_sampling=True, export_frame_range=True, export_import_convert_lighting_mode="SPEC", export_morph=True, export_skins=True)
    try: bpy.ops.export_scene.gltf(**{k: v for k, v in want.items() if k in known})
    finally:
        for o, lamp in wide.items(): new = o.data; o.data = lamp; bpy.data.lights.remove(new)
    line = s.sequence_editor; strips = () if not line else line.strips_all if hasattr(line, "strips_all") else line.sequences_all
    if any(q.type == "SOUND" for q in strips) and path.endswith(".glb"): bpy.ops.sound.mixdown(filepath=path[:-3]+"wav", container="WAV", codec="PCM", format="S16", relative_path=False)


def background(world):
    """The one color a world has all round, if it has one."""
    if not world or world.name.startswith("Ashen sky"): return None
    node = next((n for n in world.node_tree.nodes if n.type == "BACKGROUND"), None) if world.node_tree else None
    if not node: return [*world.color]
    return None if node.inputs[0].is_linked else [v*node.inputs[1].default_value for v in [*node.inputs[0].default_value][:3]]


def turn(source, file, sky=None):
    """Open one file and keep it as another, without a window."""
    end, other = os.path.splitext(source)[1].lower(), os.path.splitext(file)[1].lower()
    if end == ".blend": bpy.ops.wm.open_mainfile(filepath=source, use_scripts=False)
    else:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        ways = {".glb": lambda: take(source, sky), ".gltf": lambda: take(source, sky), ".abc": lambda: bpy.ops.wm.alembic_import(filepath=source), ".bvh": lambda: bpy.ops.import_anim.bvh(filepath=source), ".dae": lambda: bpy.ops.wm.collada_import(filepath=source), ".svg": lambda: bpy.ops.import_curve.svg(filepath=source), ".x3d": lambda: bpy.ops.import_scene.x3d(filepath=source), ".3mf": lambda: bpy.ops.import_mesh.threemf(filepath=source)}
        try: ways[end]()
        except (AttributeError, KeyError) as exc:
            if end in (".glb", ".gltf"): raise
            raise SystemExit(f"This Blender does not open {end} files") from exc
    s = bpy.context.scene
    if other == ".blend":
        bpy.ops.file.pack_all(); bpy.ops.wm.save_as_mainfile(filepath=file, compress=True)
    elif other == ".abc": bpy.ops.wm.alembic_export(filepath=file, start=s.frame_start, end=s.frame_end)
    elif other == ".fbx": bpy.ops.export_scene.fbx(filepath=file, path_mode="COPY", embed_textures=True, bake_anim=True)
    else: give(file)


# ---- both at once --------------------------------------------------------------------------------------------------------
class Link:
    """This side of a link. See `./run.sh agent link` for what the folder holds. The world of the link is a scene of its own in the file."""

    def __init__(self, folder):
        self.folder = bpy.path.abspath(folder).rstrip("/\\"); self.theirs, self.own = (os.path.join(self.folder, k) for k in (WORD, "blender")); os.makedirs(self.own, exist_ok=True)
        self.last = max((int(m[1]) for f in os.listdir(self.own) if (m := re.fullmatch(r"world-(\d+)\.glb", f))), default=0); self.on = self.world = self.made = 0; self.n = int(time.time()*10) % 10**9; self.mark = self.look = self.eye = self.stuck = self.asked = None; self.called = {}; self.known, self.paints, self.names = {}, {}, set()
        self.edits, self.base, self.first, self.brought = {}, {}, {}, set(); self.dirty = 0.; self.due = False; self.said = "Linked"; self.busy = self.deaf = False; s = bpy.data.scenes.new("Ashen"); self.uid = uid(s); bpy.context.window.scene = s

    @property
    def scene(self): return next((s for s in bpy.data.scenes if uid(s) == self.uid), None)

    # places as files have them
    def where(self, o):
        M = UP.inverted() @ o.matrix_local if o.type in ("CAMERA", "LIGHT") else UP.inverted() @ o.matrix_local @ UP; at, turn, size = M.decompose(); out = {"move": [*at], "turn": [turn.x, turn.y, turn.z, turn.w], "size": [*size]}
        if o.type == "CAMERA": del out["size"]; out["fov"] = [upright(o.data)]
        if o.type == "LIGHT": del out["size"]; out["power"] = [o.data.energy/(1 if o.data.type == "SUN" else 4*math.pi)]; out["hue"] = [*o.data.color]
        return out

    def place(self, o, q):
        now = self.where(o); at, turn, size = (q.get(k, now.get(k, d)) for k, d in (("move", 0), ("turn", 0), ("size", (1, 1, 1)))); M = Matrix.LocRotScale(Vector(at), Quaternion((turn[3], *turn[:3])), Vector(size)); o.matrix_local = UP @ M if o.type in ("CAMERA", "LIGHT") else UP @ M @ UP.inverted()
        if o.type == "CAMERA" and "fov" in q: upright(o.data, q["fov"][0])
        if o.type == "LIGHT":
            if "power" in q: o.data.energy = q["power"][0]*(1 if o.data.type == "SUN" else 4*math.pi)
            if "hue" in q: o.data.color = q["hue"][:3]

    def moves(self, o): return bool(curves(o) or curves(o.data) if o.data else curves(o))

    def paint(self, m):
        node = next((n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None) if m.node_tree else None
        if not node: return None, {}
        rows = {"color": "Base Color", "rough": "Roughness", "metal": "Metallic"}; return node, {k: [*node.inputs[v].default_value][:3] if k == "color" else [node.inputs[v].default_value] for k, v in rows.items() if not node.inputs[v].is_linked}

    def load(self, k):
        """The world anew, in place of what the link brought before. Nothing else in the file is touched."""
        self.deaf = True                                    # what this itself does is no change
        try: self.loaded(k)
        finally: self.deaf = False

    def loaded(self, k):
        s = self.scene; file = os.path.join(self.theirs, f"world-{k}.glb"); old, marks = list(s.objects), [m for m in s.timeline_markers if m.camera]; at = s.frame_current; stood = {row[0]: o.matrix_world.copy() for u, row in self.known.items() if row[0] in self.edits and row[0] in self.called and (o := self.at(u))}; chosen = {str(o.get(WORD) or o.name) for o in old if o.select_get()}; before = {uid(d) for some in kinds() for d in some}
        take(file, file[:-3]+"hdr"); fresh = [(some, d) for some in kinds() for d in some if uid(d) not in before]
        for m in marks: s.timeline_markers.remove(m)
        self.clear(old)
        for some in kinds()[1:]:
            for d in [d for d in some if uid(d) in self.brought and not d.users]: some.remove(d)
        for some, d in fresh:                               # its own name is free again by now
            name = re.sub(r"\.\d{3}$", "", d.name)
            if name != d.name and name not in some: d.name = name
        self.brought = {uid(d) for _, d in fresh}; self.on = k; self.world = self.made = 0; self.stuck = self.asked = None; s.frame_set(at); [o.select_set(True) for o in s.objects if str(o.get(WORD) or o.name) in chosen]
        self.first = {}; [self.first.setdefault(str(o.get(WORD)), uid(o)) for o in s.objects if o.get(WORD)]; self.base = {}; self.learn(); self.base = {row[0]: dict(row[1]) for row in (*self.known.values(), *self.paints.values())}; self.said = "Linked"
        self.edits = {n: e for k, e in self.edits.items() if (n := k if k in self.base else self.called.get(k)) in self.base}      # what Ashen has not seen yet is made once more
        stood = {self.called[k]: M for k, M in stood.items()}
        for u, row in self.known.items():
            if row[0] in stood and row[0] in self.edits:      # it may hang under something else now
                o = self.at(u); was = o.matrix_local.copy(); o.matrix_world = stood[row[0]]; bpy.context.view_layer.update(); now = self.where(o); o.matrix_local = was; bpy.context.view_layer.update(); mine = self.edits[row[0]]; mine.update({w: [mine[w][0], now[w], *mine[w][2:]] for w in ("move", "turn", "size") if w in mine and w in now})
            if row[0] in self.edits: self.change(row, self.at(u), {w: e[1] for w, e in self.edits[row[0]].items()})
        for name, row in self.paints.items():
            if row[0] in self.edits: self.change(row, bpy.data.materials.get(name), {w: e[1] for w, e in self.edits[row[0]].items()})

    def at(self, u): return next((o for o in self.scene.objects if uid(o) == u), None)

    def change(self, row, d, new):
        """Set some values of a thing or a material, and know them."""
        if isinstance(d, bpy.types.Object): self.place(d, new); bpy.context.view_layer.update(); row[1] = self.where(d)
        elif d and (node := self.paint(d)[0]):
            for w, slot in (("color", "Base Color"), ("rough", "Roughness"), ("metal", "Metallic")):
                if w in new and not node.inputs[slot].is_linked: node.inputs[slot].default_value = (*new[w][:3], 1) if w == "color" else new[w][0]
            row[1] = self.paint(d)[1]

    def clear(self, old):
        """Take the world before out of the scene. What other scenes show too, or something else still needs, stays in the file."""
        s = self.scene; others = {c for q in bpy.data.scenes if q != s for c in (q.collection, *q.collection.children_recursive)}
        for home in [*(c for c in s.collection.children_recursive if c not in others), s.collection]:
            for c in [c for c in home.children if c in others or uid(c) in self.brought and not any(o not in old for o in c.all_objects)]: home.children.unlink(c)
            for o in [o for o in home.objects if o in old]: home.objects.unlink(o)
        rest = [o for o in old if not o.users_scene and not o.users_collection]
        by = bpy.data.user_map(subset=rest) if rest else {}; gone = {o for o in rest if not o.use_fake_user}
        while kept := {o for o in gone if any(u != s and u not in gone for u in by.get(o, ()))}: gone -= kept      # a constraint elsewhere does not count as a user, but looks at it all the same
        bpy.data.batch_remove(gone)

    def learn(self):
        """How everything is now, to see what changes from here. A copy goes by its own name, as the first of them has the one Ashen gave."""
        bpy.context.view_layer.update(); s = self.scene; self.names = {o.name for o in s.objects}; self.known = {}
        for o in s.objects:
            key = str(o.get(WORD, "")); own = key and self.first.get(key) == uid(o)
            if len(key) < 200 and (own or self.world) and not self.moves(o): self.known[uid(o)] = [key if own else o.name, self.where(o), self.wear(o)]
        worn = {m.material.name for o in s.objects for m in o.material_slots if m.material}; base = lambda n: n if re.sub(r"\.\d{3}$", "", n) in worn else re.sub(r"\.\d{3}$", "", n)
        self.paints = {n: ["materials."+base(n), self.paint(m)[1]] for n in worn if not curves((m := bpy.data.materials[n]).node_tree)}; self.dirty = 0.

    def wear(self, o): return [m.material.name if m.material else "" for m in o.material_slots]

    def tick(self):
        """See what is new here, take in what is new there, and tell."""
        if self.busy or not self.scene or bpy.context.mode != "OBJECT": return
        if bpy.context.scene != self.scene: self.said = "Go to the scene Ashen to go on"; return
        self.busy = True
        try:
            self.due |= self.gather()
            if not any(q.bl_idname.startswith("TRANSFORM") for w in bpy.context.window_manager.windows for q in getattr(w, "modal_operators", ())): self.hear()      # nothing moves under somebody's hand
            self.speak()
        finally: self.busy = False

    def gather(self):
        """What somebody changed here since the last time."""
        s = self.scene; tell = False; at = time.time(); bpy.context.view_layer.update(); here = {uid(o): o for o in s.objects}; rows = [(row, self.where(here[u])) for u, row in self.known.items() if u in here]+[(row, self.paint(m)[1]) for name, row in self.paints.items() if (m := bpy.data.materials.get(name))]
        for row, now in rows:
            new = {k: v for k, v in now.items() if off(v, row[1].get(k, v))}
            if not new: continue
            row[1] = now
            if row[0].startswith("materials.") and row[0] not in self.base: self.dirty = time.time()      # one that was made here goes with its world
            else: self.edits.setdefault(row[0], {}).update({k: [self.n+1, v, at] for k, v in new.items()}); tell = True
        for u, row in self.known.items():
            if u in here and self.wear(here[u]) != row[2]: row[2] = self.wear(here[u]); self.dirty = time.time()
        if self.on and {o.name for o in s.objects} != self.names: self.names, self.dirty = {o.name for o in s.objects}, time.time()
        if self.dirty and self.on and time.time()-self.dirty > QUIET: self.dirty = time.time()+5; self.whole(); tell = True      # should it fail, once more after a while
        return tell

    def whole(self):
        """The world as it is here, as a file."""
        s = self.scene; file, new = (os.path.join(self.own, k) for k in (f"world-{self.last+1}.glb", "new.glb")); at = s.frame_current; self.deaf = True
        try: s.frame_set(s.frame_start); give(new); os.replace(new, file)
        finally: s.frame_set(at); self.deaf = False
        self.last += 1; self.world, self.made = self.last, self.n+1; self.learn()

    def hear(self):
        file = os.path.join(self.theirs, "now.json")
        try:
            mark = os.stat(file).st_mtime_ns
            if mark == self.mark: return
            with open(file, encoding="utf-8") as f: q = json.load(f)
        except (OSError, ValueError): return
        seen, wrong = q.get("seen", {}).get("blender", 0), q.get("wrong", {}).get("blender") or {}; self.edits = {k: new for k, e in self.edits.items() if (new := {w: v for w, v in e.items() if v[0] > seen})}; self.stuck = wrong.get("why") if self.world and wrong.get("world") == self.world else None; self.said = f"Ashen can not take this: {self.stuck}" if self.stuck else "Linked"
        if q["world"] != self.on:
            if not self.asked or self.asked[0] != q["world"]: self.asked = q["world"], self.n+self.due
            if self.on and (self.asked[1] > seen or self.dirty or self.stuck or self.made > seen): return      # first Ashen takes in what was new here by then
            self.called = q.get("names", {}).get("blender", {}); self.load(q["world"]); self.due = True
        self.mark = mark; things = q.get("things", {}); s = self.scene
        for name, row in (*self.known.items(), *self.paints.items()):      # everything is as Ashen says, but for what it has not seen yet
            key = row[0]
            if key not in self.base: continue
            mine = self.edits.get(key, {}); told = {**self.base[key], **things.get(key, {})}; new = {w: v for w, v in told.items() if w not in mine and w in row[1] and off(v, row[1][w], 6e-3 if w in ("color", "hue") else 1e-4)}
            if new: self.change(row, bpy.data.materials.get(name) if key.startswith("materials.") else self.at(name), new)
        if q.get("look") != self.look: self.look = q.get("look"); show(os.path.join(self.theirs, "look.png"))

    def speak(self, **more):
        s = self.scene; eye = {"at": round(s.frame_current/(s.render.fps/s.render.fps_base), 3), "eye": self.view()} if s else self.eye
        if eye != self.eye and not getattr(bpy.context.screen, "is_animation_playing", False): self.eye = eye; self.due = True
        if self.due or more:
            file = os.path.join(self.own, "now.json")
            with open(file+".new", "w", encoding="utf-8") as f: json.dump({"n": self.n+1, "world": self.world, "edits": self.edits, **(self.eye or {}), **more}, f)
            os.replace(file+".new", file); self.n += 1; self.due = False; old = os.path.join(self.own, f"world-{self.last-1}.glb"); os.path.exists(old) and os.remove(old)

    def view(self):
        """How somebody looks at it in the 3D view, if Ashen shall look the same way."""
        if not getattr(bpy.context.window_manager, "ashen_through", False): return None
        for a in getattr(bpy.context.screen, "areas", ()):
            if a.type == "VIEW_3D" and a.spaces.active.region_3d.view_perspective != "CAMERA":
                r = a.spaces.active; at, turn, _ = (UP.inverted() @ r.region_3d.view_matrix.inverted()).decompose(); return {"move": [round(v, 4) for v in at], "turn": [round(v, 5) for v in (turn.x, turn.y, turn.z, turn.w)], "fov": [2*math.atan(36/r.lens*9/16)]}


def uid(d): return getattr(d, "session_uid", None) or d.as_pointer()


def kinds():
    """Where Blender keeps what a file brings, those that use others first."""
    d = bpy.data; return d.objects, d.collections, d.meshes, d.curves, d.cameras, d.lights, d.armatures, d.actions, d.worlds, d.materials, d.node_groups, d.images


QUIET = .8
_link = None


def off(a, b, by=1e-5):
    """Whether two values differ. A turn is the same with all its signs the other way."""
    by = by*max(1, *(abs(x)*.02 for x in a)); return max((abs(x-y) for x, y in zip(a, b)), default=0) > by and (len(a) != 4 or max(abs(x+y) for x, y in zip(a, b)) > by)


def upright(eye, new=None):
    """How far a camera sees from bottom to top, read or set."""
    r = bpy.context.scene.render; wide = r.resolution_x*r.pixel_aspect_x/(r.resolution_y*r.pixel_aspect_y); across = eye.sensor_fit == "HORIZONTAL" or eye.sensor_fit == "AUTO" and wide >= 1
    if new is not None: eye.angle = 2*math.atan(math.tan(new/2)*(wide if across else 1))
    return 2*math.atan(math.tan(eye.angle/2)/(wide if across else 1))


def show(path):
    """Ashen's picture, in every image editor that shows it and in the sidebar."""
    if not os.path.isfile(path): return
    im = bpy.data.images.get("Ashen") or bpy.data.images.load(path); im.name = "Ashen"; im.filepath = path; im.reload(); im.preview_ensure() and im.preview.reload()
    for w in bpy.context.window_manager.windows: [a.tag_redraw() for a in w.screen.areas if a.type in ("IMAGE_EDITOR", "VIEW_3D")]


@bpy.app.handlers.persistent
def changed(scene, graph):
    if not _link or _link.deaf or scene != _link.scene: return
    for u in graph.updates:
        if isinstance(u.id, bpy.types.Action) or u.is_updated_geometry and isinstance(u.id, (bpy.types.Mesh, bpy.types.Curve)): _link.dirty = time.time()


def beat():
    if not _link: return None
    try: _link.tick()
    except Exception as exc: _link.said = f"{type(exc).__name__}: {exc}"; print("Ashen:", _link.said)
    return .2


class ASHEN_OT_link(bpy.types.Operator):
    bl_idname, bl_label, bl_description = "ashen.link", "Link", "Work in the same world as Ashen, in a new scene of this file"
    def execute(self, context):
        global _link
        folder = context.window_manager.ashen_folder
        if not os.path.isfile(os.path.join(bpy.path.abspath(folder), WORD, "now.json")): self.report({"ERROR"}, "Choose the folder that ./run.sh agent link answered with"); return {"CANCELLED"}
        _link = Link(folder); bpy.app.timers.register(beat, first_interval=.01); return {"FINISHED"}


class ASHEN_OT_unlink(bpy.types.Operator):
    bl_idname, bl_label, bl_description = "ashen.unlink", "Unlink", "Stop working together. Everything stays as it is here"
    def execute(self, context):
        global _link
        try: _link.speak(off=True)
        except OSError: pass
        _link = None; return {"FINISHED"}


class ASHEN_PT_side(bpy.types.Panel):
    bl_idname, bl_label, bl_space_type, bl_region_type, bl_category = "ASHEN_PT_side", "Ashen Engine", "VIEW_3D", "UI", "Ashen"
    def draw(self, context):
        w, at = context.window_manager, self.layout
        if not _link: at.prop(w, "ashen_folder", text=""); at.operator("ashen.link"); return
        im = bpy.data.images.get("Ashen")
        if im and im.preview: at.template_icon(im.preview.icon_id, scale=12)
        at.label(text=_link.said); at.prop(w, "ashen_through"); at.operator("ashen.unlink")


OWN = (ASHEN_OT_link, ASHEN_OT_unlink, ASHEN_PT_side)


def register():
    for k in OWN: bpy.utils.register_class(k)
    bpy.types.WindowManager.ashen_folder = bpy.props.StringProperty(name="Folder", description="The folder of the link", subtype="DIR_PATH"); bpy.types.WindowManager.ashen_through = bpy.props.BoolProperty(name="Ashen looks through this view", description="Ashen draws what the 3D view shows, and otherwise what the camera sees")
    bpy.app.handlers.depsgraph_update_post.append(changed)


def unregister():
    global _link
    _link = None; bpy.app.handlers.depsgraph_update_post.remove(changed)
    for k in reversed(OWN): bpy.utils.unregister_class(k)
    del bpy.types.WindowManager.ashen_folder, bpy.types.WindowManager.ashen_through


if __name__ == "__main__" and "--" in sys.argv:
    said = sys.argv[sys.argv.index("--")+1:]
    try: turn(*said[1:4])
    except SystemExit as exc: print("ASHEN", exc, flush=True); os._exit(3)
    except RuntimeError as exc: print("ASHEN", str(exc).strip().replace("\n", " "), flush=True); os._exit(3)
