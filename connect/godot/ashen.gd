@tool
## Ashen Engine in Godot 4. Put this on an empty Node3D and set Folder to the folder that `./run.sh agent link SCENE` answers with.
## Both programs then stay in the same world, in the editor and in a running game: what moves here moves there and the other way round.
## Copyright 2026 the makers of Ashen Engine. Apache License 2.0.
extends Node3D

const WORD := "ashen"
const FULL := 683.0
## The folder of the link.
@export_global_dir var folder := "":
	set(value):
		if value != folder: leave(); folder = value; forget()
## Let Ashen draw what this camera sees. Without one it draws what its own camera sees.
@export var through: Camera3D
## Tell Ashen of things that were added or taken away too. Then the whole world goes over once nothing was added for a moment.
@export var things := true
## Ashen's newest picture of the world, for a TextureRect or anything else.
@export var look: Texture2D

var world: Node3D
var player: AnimationPlayer
var known := {}
var edits := {}
var base := {}
var members := {}
var own := 0
var made := 0
var stuck := false
var asked := Vector2i.ZERO
var last := 0
var dirty := 0.0
var due := false
var paints := {}
var on := 0
var count := int(Time.get_unix_time_from_system() * 10) % 1000000000
var mark := ""
var drawn := 0.0
var seen := ""
var wait := 0.0
var strength := 1.0


func forget() -> void:
	mark = ""; on = 0; known = {}; edits = {}; paints = {}; base = {}; members = {}; own = 0; last = 0; made = 0; stuck = false; asked = Vector2i.ZERO; dirty = 0.0; due = false


## An editor and the game it runs are two sides.
func side() -> String: return "godot" if Engine.is_editor_hint() else "godot-game"


func _process(delta: float) -> void:
	wait += delta
	if folder == "" or wait < 0.1: return
	wait = 0.0
	gather(); hear(); speak()


func _enter_tree() -> void: due = true


func _exit_tree() -> void: leave()


## Say goodbye, so that nobody waits for this side.
func leave() -> void:
	if on > 0: due = true; speak({"off": true})


## While the scene is saved in the editor, what came from Ashen stays out of it.
func _notification(what: int) -> void:
	if world and what == NOTIFICATION_EDITOR_PRE_SAVE: owned(null)
	if world and what == NOTIFICATION_EDITOR_POST_SAVE: owned(get_tree().edited_scene_root)


func owned(who: Node) -> void:
	if not Engine.is_editor_hint(): return
	world.owner = who
	for n: Node in world.find_children("*", "", true, false): n.owner = who


## Everything Ashen says: a new world, or how all things are now.
func hear() -> void:
	var text := FileAccess.get_file_as_string(folder.path_join(WORD).path_join("now.json"))
	if text == "" or text == mark: return
	var now: Variant = JSON.parse_string(text)
	if not now is Dictionary: return
	var seen_ := int(now.get("seen", {}).get(side(), 0)); var wrong: Dictionary = now.get("wrong", {}).get(side(), {})
	for key: String in edits.keys():
		for field: String in edits[key].keys():
			if edits[key][field][0] <= seen_: edits[key].erase(field)
		if edits[key].is_empty(): edits.erase(key)
	var no := own > 0 and int(wrong.get("world", 0)) == own
	if no and not stuck: push_warning("Ashen can not take this: %s" % wrong.get("why", ""))
	stuck = no
	if int(now.world) != on:
		if asked.x != int(now.world): asked = Vector2i(int(now.world), count + int(due))
		if on > 0 and (asked.y > seen_ or dirty > 0.0 or stuck or made > seen_): return      # first Ashen takes in what was new here by then
		var mine := edits; var called: Dictionary = now.get("names", {}).get(side(), {}); var stood := {}
		for old: String in mine:
			if called.has(old) and known.has(old) and is_instance_valid(known[old].is): stood[called[old]] = known[old].is.global_transform
		load_world(int(now.world))
		if int(now.world) != on: return
		due = true
		for old: String in mine:                    # what it has not seen yet is made once more
			var key: String = old if base.has(old) else called.get(old, "")
			if not base.has(key): continue
			var new := {}; edits[key] = mine[old]
			if stood.has(key):                      # it may hang under something else now
				var node: Node3D = known[key].is; var first := node.transform; node.global_transform = stood[key]; var there := where(node); node.transform = first
				for field: String in ["move", "turn", "size"]:
					if edits[key].has(field) and there.has(field): edits[key][field][1] = there[field]
			for field: String in mine[old]: new[field] = mine[old][field][1]
			if key.begins_with("materials."): paint(paints[key.substr(10)].is, new); paints[key.substr(10)].was = painted(paints[key.substr(10)].is)
			else: place(known[key].is, new); known[key].was = where(known[key].is)
	mark = text
	var things_: Dictionary = now.get("things", {})
	for key: String in known:                       # everything is as Ashen says, but for what it has not seen yet
		if base.has(key) and is_instance_valid(known[key].is) and not known[key].get("moves", false):
			var new := news(key, things_, known[key].was)
			if not new.is_empty(): place(known[key].is, new); known[key].was = where(known[key].is)
	for word: String in paints:
		if base.has("materials." + word):
			var new := news("materials." + word, things_, paints[word].was)
			if not new.is_empty(): paint(paints[word].is, new); paints[word].was = painted(paints[word].is)
	if float(now.get("look", 0)) != drawn:
		drawn = float(now.get("look", 0))
		var im := Image.load_from_file(folder.path_join(WORD).path_join("look.png"))
		if im: look = ImageTexture.create_from_image(im)


## What Ashen says of a thing that is not so here.
func news(key: String, things_: Dictionary, was: Dictionary) -> Dictionary:
	var out := {}; var told: Dictionary = base[key].merged(things_.get(key, {}), true)
	for field: String in told:
		if was.has(field) and not edits.get(key, {}).has(field) and apart(told[field], was[field], 0.006 if field in ["color", "hue"] else 0.0001): out[field] = told[field]
	return out


func load_world(k: int) -> void:
	var file := folder.path_join(WORD).path_join("world-%d.glb" % k)
	var from := GLTFDocument.new(); var state := GLTFState.new(); state.set_handle_binary_image(GLTFState.HANDLE_BINARY_EMBED_AS_UNCOMPRESSED)
	if from.append_from_file(file, state) != OK: push_warning("Ashen: %s does not open" % file); return
	var new := from.generate_scene(state, 60.0)
	if world: world.get_parent().remove_child(world); world.queue_free()
	forget(); world = new; world.name = "Ashen"; add_child(world); on = k
	var told: Variant = state.json.get("scenes", [{}])[0].get("extras", {}); strength = pow(2.0, float(told.get("exposure", 0.0)))
	for i: int in state.json.get("nodes", []).size():
		var row: Dictionary = state.json.nodes[i]; var said: Variant = row.get("extras", {}).get(WORD, ""); var node: Node = world.find_child(state.nodes[i].resource_name, true, false)
		if node == null: node = world.find_child(String(row.get("name", "")).validate_node_name(), true, false)
		if node is Light3D: lamp(node, row, state.json)
		if node is Node3D and said is String and said != "" and said.length() < 200 and not known.has(said): known[said] = {"is": node}
		if node is Camera3D and said == "camera": node.current = true
	for m: Material in state.materials:
		if m is BaseMaterial3D and m.resource_name != "": paints[m.resource_name] = {"is": m, "was": painted(m)}
	heaven(file.get_basename() + ".hdr")
	player = world.find_children("*", "AnimationPlayer", true, false).front() if world.find_children("*", "AnimationPlayer", true, false) else null
	var moved := {}
	if player:
		for word in player.get_animation_list():
			var a := player.get_animation(word); a.loop_mode = Animation.LOOP_LINEAR
			for t in a.get_track_count():
				if String(a.track_get_path(t)).ends_with(":light_energy"):
					for key in a.track_get_key_count(t): a.track_set_key_value(t, key, float(a.track_get_key_value(t, key)) / FULL / PI)
				if not ":" in String(a.track_get_path(t)) or a.track_get_type(t) != Animation.TYPE_VALUE or String(a.track_get_path(t)).get_slice(":", 1) in ["light_energy", "light_color", "fov"]: moved[player.get_node(player.root_node).get_node_or_null(NodePath(a.track_get_path(t).get_concatenated_names()))] = true
		if not Engine.is_editor_hint(): player.play(player.get_animation_list()[0])
	for key: String in known: known[key].was = where(known[key].is); known[key].moves = moved.has(known[key].is); base[key] = known[key].was
	for word: String in paints: base["materials." + word] = paints[word].was
	members = present(); owned(get_tree().edited_scene_root if Engine.is_editor_hint() else null)


## All there is in the world, apart from what Godot needs to show it.
func present() -> Dictionary:
	var out := {}
	for n: Node in world.find_children("*", "Node3D", true, false): out[n.get_instance_id()] = true
	return out


## The whole world as a file, with light counted as files do. What is new here goes by the name it has in there.
func give() -> bool:
	var sky := world.get_node_or_null("Sky"); var lamps := world.find_children("*", "Light3D", true, false)
	var at := player.current_animation_position if player and player.is_playing() else -1.0
	if at >= 0.0: player.seek(0.0, true)
	if sky: world.remove_child(sky)
	shine(lamps, FULL * PI)
	var to := GLTFDocument.new(); var state := GLTFState.new(); var place := folder.path_join(side()); DirAccess.make_dir_recursive_absolute(place)
	for f in DirAccess.get_files_at(place): last = maxi(last, int(f.trim_prefix("world-").get_basename()) if f.begins_with("world-") else 0)
	var fine := to.append_from_scene(world, state) == OK and to.write_to_filesystem(state, place.path_join("new.glb")) == OK
	if fine: fine = DirAccess.rename_absolute(place.path_join("new.glb"), place.path_join("world-%d.glb" % (last + 1))) == OK
	shine(lamps, 1.0 / FULL / PI)
	if sky: world.add_child(sky)
	if at >= 0.0: player.seek(at, true)
	if not fine: push_warning("Ashen: the world could not be written"); return false
	last += 1; own = last; made = count + 1; var there := {}; var rows: Array = state.json.get("nodes", [])
	for key: String in known: there[known[key].is] = true
	for i: int in rows.size():
		var node: Node = state.get_scene_node(i); var word := String(rows[i].get("name", ""))
		if node is Node3D and node != world and not there.has(node) and word != "" and not known.has(word): known[word] = {"is": node, "was": where(node)}
	for m: Material in state.materials:
		if m is BaseMaterial3D and not paints.values().any(func(q: Dictionary) -> bool: return q.is == m): paints["%s %d" % [m.resource_name, m.get_instance_id()]] = {"is": m, "was": painted(m)}
	return true


func shine(lamps: Array, much: float) -> void:
	for l: Light3D in lamps: l.light_energy *= much
	for word in (player.get_animation_list() if player else []):
		var a := player.get_animation(word)
		for t in a.get_track_count():
			if String(a.track_get_path(t)).ends_with(":light_energy"):
				for key in a.track_get_key_count(t): a.track_set_key_value(t, key, float(a.track_get_key_value(t, key)) * much)


## Files count light in candela and lux. Godot counts what a white wall sends back.
func lamp(node: Light3D, row: Dictionary, root: Dictionary) -> void:
	var q: Dictionary = root.extensions.KHR_lights_punctual.lights[int(row.extensions.KHR_lights_punctual.light)]
	node.light_energy = float(q.get("intensity", 1.0)) / FULL / PI; node.shadow_enabled = true
	if node is OmniLight3D: node.omni_range = 60.0; node.omni_attenuation = 2.0
	if node is SpotLight3D: node.spot_range = 60.0; node.spot_attenuation = 2.0


func heaven(file: String) -> void:
	var im := Image.load_from_file(file) if FileAccess.file_exists(file) else null
	if im == null: return
	var sky := Sky.new(); var over := PanoramaSkyMaterial.new(); over.panorama = ImageTexture.create_from_image(im); sky.sky_material = over
	var air := Environment.new(); air.background_mode = Environment.BG_SKY; air.sky = sky; air.ambient_light_source = Environment.AMBIENT_SOURCE_SKY; air.tonemap_mode = Environment.TONE_MAPPER_FILMIC; air.tonemap_exposure = strength; air.tonemap_white = 4.0
	var one := WorldEnvironment.new(); one.environment = air; one.name = "Sky"; world.add_child(one)


func painted(m: BaseMaterial3D) -> Dictionary:
	var c := m.albedo_color.srgb_to_linear(); return {"color": [c.r, c.g, c.b], "rough": [m.roughness], "metal": [m.metallic]}


func paint(m: BaseMaterial3D, q: Dictionary) -> void:
	if q.has("color"): m.albedo_color = Color(q.color[0], q.color[1], q.color[2], m.albedo_color.srgb_to_linear().a).linear_to_srgb()
	if q.has("rough"): m.roughness = q.rough[0]
	if q.has("metal"): m.metallic = q.metal[0]


## Where a thing is, the way files say it.
func where(node: Node3D) -> Dictionary:
	var at := node.position; var turn := node.quaternion; var size := node.scale; var out := {"move": [at.x, at.y, at.z], "turn": [turn.x, turn.y, turn.z, turn.w]}
	if node is Camera3D: out["fov"] = [deg_to_rad(node.fov)]
	elif node is Light3D: var c: Color = node.light_color.srgb_to_linear(); out["power"] = [node.light_energy * PI]; out["hue"] = [c.r, c.g, c.b]
	else: out["size"] = [size.x, size.y, size.z]
	return out


func place(node: Node3D, q: Dictionary) -> void:
	if q.has("move"): node.position = Vector3(q.move[0], q.move[1], q.move[2])
	if q.has("turn"): var size := node.scale; node.quaternion = Quaternion(q.turn[0], q.turn[1], q.turn[2], q.turn[3]).normalized(); node.scale = size
	if q.has("size") and not node is Light3D and not node is Camera3D: node.scale = Vector3(q.size[0], q.size[1], q.size[2])
	if node is Camera3D and q.has("fov"): node.fov = rad_to_deg(q.fov[0])
	if node is Light3D and q.has("power"): node.light_energy = q.power[0] / PI
	if node is Light3D and q.has("hue"): node.light_color = Color(q.hue[0], q.hue[1], q.hue[2]).linear_to_srgb()


func apart(a: Array, b: Array, by := 1e-4) -> bool:
	var most := 0.0; var other := 0.0; var wide := 1.0
	for i in a.size(): most = maxf(most, absf(a[i] - b[i])); other = maxf(other, absf(a[i] + b[i])); wide = maxf(wide, absf(a[i]) * 0.02)
	return most > by * wide and (a.size() != 4 or other > by * wide)


## Everything that is not as it was when it came or was last told.
func gather() -> void:
	if world == null or on == 0: return
	var rows := {}; var now_ := Time.get_unix_time_from_system()
	for key: String in known:
		if is_instance_valid(known[key].is) and known[key].is.is_inside_tree() and not known[key].get("moves", false): rows[key] = [known[key], where(known[key].is)]
	for word: String in paints: rows["materials." + word] = [paints[word], painted(paints[word].is)]
	for key: String in rows:
		var was: Dictionary = rows[key][0].was; var now: Dictionary = rows[key][1]; var new := {}
		for field: String in now:
			if apart(now[field], was[field], 1e-5): new[field] = now[field]
		if new.is_empty(): continue
		rows[key][0].was = now
		if key.begins_with("materials.") and not base.has(key): dirty = now_ if things else 0.0      # one that was made here goes with its world
		else:
			if not edits.has(key): edits[key] = {}
			for field: String in new: edits[key][field] = [count + 1, new[field], now_]
			due = true
	if not things: dirty = 0.0; return
	var there := present()
	if there != members: members = there; dirty = now_
	elif dirty > 0.0 and now_ - dirty > 0.8:
		if give(): dirty = 0.0; due = true
		else: dirty = now_ + 5.0


func speak(more := {}) -> void:
	if world == null or on == 0: return
	var eye: Variant = null
	if through and through.is_inside_tree(): var t := through.global_transform; var r := t.basis.get_rotation_quaternion(); eye = {"move": [t.origin.x, t.origin.y, t.origin.z], "turn": [r.x, r.y, r.z, r.w], "fov": [deg_to_rad(through.fov)]}
	var shown := {"eye": eye, "at": snappedf(player.current_animation_position, 0.001) if player and player.is_playing() and Engine.is_editor_hint() else 0.0}
	if JSON.stringify(shown) != seen: seen = JSON.stringify(shown); due = true
	if not due: return
	var place_ := folder.path_join(side()); DirAccess.make_dir_recursive_absolute(place_); var file := place_.path_join("now.json")
	var out := FileAccess.open(file + ".new", FileAccess.WRITE)
	if out == null: return
	out.store_string(JSON.stringify({"n": count + 1, "world": own, "edits": edits}.merged(shown).merged(more))); out.close()
	if DirAccess.rename_absolute(file + ".new", file) != OK: return
	count += 1; due = false; var old := place_.path_join("world-%d.glb" % (last - 1))
	if FileAccess.file_exists(old): DirAccess.remove_absolute(old)
