// Ashen Engine in Unity 6 (URP, linear). Put this on an empty GameObject and set Folder to the answer of ./run.sh agent link SCENE.
// What hangs under it belongs to both programs and is made anew with every world. Keep your own scripts beside it.
// Copyright 2026 the makers of Ashen Engine. Apache License 2.0.
using System;
using System.Collections;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Text;
using System.Threading.Tasks;
using UnityEngine;
using Object = UnityEngine.Object;
using Fields = System.Collections.Generic.Dictionary<string, float[]>;

[ExecuteAlways]
public sealed class Ashen : MonoBehaviour
{
    public string Folder;
    public Camera Through;
    public bool Things = true;
    public Texture2D Look { get; private set; }
    Link link;
    double next;
    bool busy;

    void OnEnable()
    {
        next = 0;
#if UNITY_EDITOR
        UnityEditor.EditorApplication.update += EditorTick;
        UnityEditor.EditorApplication.quitting += Leave;
#endif
    }

#if UNITY_EDITOR
    void EditorTick() { if (this && !Application.isPlaying && gameObject.scene.IsValid() && !UnityEditor.SceneManagement.EditorSceneManager.IsPreviewScene(gameObject.scene)) Tick(); }
#endif
    void Update()
    {
        if (!Application.IsPlaying(gameObject)) return;
        Tick();
        link?.world?.Play(Time.time);
    }

    void OnDisable()
    {
#if UNITY_EDITOR
        UnityEditor.EditorApplication.update -= EditorTick;
        UnityEditor.EditorApplication.quitting -= Leave;
#endif
        Leave();
    }

    void Leave()
    {
        try { link?.Gather(true); }
        finally { link?.Speak(true); }
        var old = link; link = null;
        old?.world?.Clear(); Drop(Look); Look = null;
    }

    async void Tick()
    {
        double time = Time.realtimeSinceStartupAsDouble;
        if (busy || time < next) return;
        next = time + .1; busy = true;
        try {
            string side = Application.isPlaying ? "unity-game" : "unity";
            if (link != null && (link.folder != Folder || link.side != side)) Leave();
            if (string.IsNullOrWhiteSpace(Folder)) return;
            link ??= new Link(this, side);
            if (link.ready) await link.Step();
        } catch (Exception e) { Debug.LogWarning("Ashen: " + e.GetBaseException().Message, this); }
        finally { busy = false; }
    }

    static void Drop(Object o)
    {
        if (!o) return;
        if (Application.isPlaying) Destroy(o); else DestroyImmediate(o);
    }

    class Link
    {
        readonly Ashen host;
        public readonly string folder, side;
        public readonly bool ready;
        readonly string mine, theirs, file;
        public World world;
        Dictionary<(string key, string field), (long n, float[] value, double time)> edits = new();
        long n, made, wait;
        int on, last, own, asked;
        bool due, stuck;
        string mark, shown, sent, previous;
        double dirty, drawn;

        public Link(Ashen host, string side)
        {
            this.host = host; this.side = side; folder = host.Folder;
            ready = Fast.Import != null && Fast.Export != null;
            if (!ready) { Debug.LogError("Ashen: install Unity glTFast (com.unity.cloud.gltfast) with import and export in Package Manager.", host); return; }
            mine = Path.Combine(folder, side); theirs = Path.Combine(folder, "ashen"); file = Path.Combine(mine, "now.json");
            if (File.Exists(file)) {
                var saved = Read(File.ReadAllText(file)); n = saved.Long("n"); own = saved.Int("world");
                if (own > 0) { made = n; sent = Path.Combine(mine, $"world-{own}.glb"); }
                foreach (var (key, fields) in saved.At("edits")) foreach (var (field, pair) in (Map)fields) {
                    var e = (List<object>)pair;
                    edits[(key, field)] = (Convert.ToInt64(e[0]), ((List<object>)e[1]).Select(x => Convert.ToSingle(x)).ToArray(),
                        e.Count > 2 ? Convert.ToDouble(e[2]) : (File.GetLastWriteTimeUtc(file) - DateTime.UnixEpoch).TotalSeconds);
                }
            }
            if (Directory.Exists(mine)) foreach (string path in Directory.GetFiles(mine, "world-*.glb"))
                if (int.TryParse(Path.GetFileNameWithoutExtension(path).Substring(6), out int k)) last = Math.Max(last, k);
        }

        bool Here => host && host.link == this && host.Folder == folder && (side == "unity-game") == Application.isPlaying;

        public async Task Step()
        {
            Gather();
            string now = Path.Combine(theirs, "now.json");
            if (File.Exists(now)) {
                string text = File.ReadAllText(now);
                if ((text != mark || world == null || !world.root) && await Hear(Read(text))) mark = text;
            }
            if (Here) Speak(false);
        }

        public void Gather(bool off = false)
        {
            if (world == null || !world.root) return;
            bool changed = false;
            double at = (DateTime.UtcNow - DateTime.UnixEpoch).TotalSeconds;
            foreach (var (key, row) in world.known) {
                if (!row.Alive(world.root)) continue;
                if (row.node && row.first != null && (!row.parent || !row.parent.IsChildOf(world.root))) row.parent = world.root;
                foreach (var (field, value) in row.Where()) {
                    if (row.Playing(field) || !row.was.TryGetValue(field, out var was) || !Apart(value, was)) continue;
                    if (row.first == null && row.paint) changed = true;
                    else { edits[(key, field)] = (n + 1, value, at); due = true; }
                    row.was[field] = value;
                }
            }
            if (!host.Things) { dirty = 0; return; }
            double time = Time.realtimeSinceStartupAsDouble;
            if (world.Changed() || changed) dirty = time;
            if (dirty <= 0 || !off && time - dirty <= .8) return;
            Directory.CreateDirectory(mine); dirty = time + 5;
            var path = Path.Combine(mine, $"world-{last+1}.glb");
            world.Give(path + ".new");
            File.Move(path + ".new", path); previous = sent; sent = path;
            own = ++last; made = n + 1; due = true; dirty = 0;
        }

        async Task<bool> Hear(Map now)
        {
            long seen = now.At("seen").Long(side);
            n = Math.Max(n, seen);
            foreach (var k in edits.Keys.ToArray()) if (edits[k].n <= seen) edits.Remove(k);
            var wrong = now.At("wrong").At(side);
            bool no = own > 0 && wrong.Int("world") == own;
            if (no && !stuck) Debug.LogWarning("Ashen cannot take this: " + wrong.Str("why"), host);
            stuck = no;
            int kWorld = now.Int("world");
            if (kWorld != on || world == null || !world.root) {
                if (asked != kWorld) { asked = kWorld; wait = n + (due ? 1 : 0); }
                if (on > 0 && (wait > seen || stuck) || dirty > 0 || made > seen) return false;
                var fresh = new World();
                try {
                    await fresh.Load(Path.Combine(theirs, $"world-{kWorld}.glb"));
                    if (!Here) return false;
                    Gather();                                  // a hand could have moved while the file opened
                    if (dirty > 0 || made > seen) return false;
                    fresh.root.SetParent(host.transform, false);
                    var names = now.At("names").At(side);
                    var pending = new Dictionary<(string key, string field), (long n, float[] value, double time)>();
                    foreach (var (id, edit) in edits) {
                        string key = fresh.known.ContainsKey(id.key) ? id.key : names.Str(id.key);
                        if (!fresh.known.TryGetValue(key, out var row)) { pending[id] = edit; continue; }
                        var value = edit.value;
                        if (key != id.key && world != null && world.known.TryGetValue(id.key, out var old) && old.node &&
                            id.field is "move" or "turn" or "size") value = old.Where(row.node.parent)[id.field];
                        pending[(key, id.field)] = (edit.n, value, edit.time); row.Set(id.field, value);
                    }
                    world?.Clear(); world = fresh; fresh = null; edits = pending; world.root.gameObject.SetActive(true);
                    world.start = Time.time; on = kWorld; own = asked = 0; made = 0; due = true;
                } finally { fresh?.Clear(); }
            }
            var things = now.At("things");
            // What hangs on something else now stays where Ashen says, so go round until nothing moves any more.
            var order = world.known.OrderBy(p => p.Value.Depth).ToArray(); bool again = true;
            for (int round = 0; again && round < 8; round++) { again = false; foreach (var (key, row) in order) {
                if (row.first == null || !row.Alive(world.root)) continue;
                var told = things.At(key); var stands = row.Where();
                foreach (var (field, first) in row.first) {
                    if (edits.ContainsKey((key, field)) || row.Playing(field)) continue;
                    float[] value = told.ContainsKey(field) ? told.Floats(field) : first;
                    if (!stands.TryGetValue(field, out var here) || !Apart(value, here, field is "color" or "hue" ? .006f : .0001f)) continue;
                    row.Set(field, value); again = true;
                }
            } }
            if (now.TryGetValue("look", out var look) && drawn != Convert.ToDouble(look)) {
                var png = File.ReadAllBytes(Path.Combine(theirs, "look.png"));
                if (!host.Look) host.Look = new Texture2D(2, 2) { hideFlags = HideFlags.DontSave };
                host.Look.LoadImage(png); drawn = Convert.ToDouble(look);
            }
            return true;
        }

        public void Speak(bool off)
        {
            if (world == null) return;
            var c = host.Through; var eye = c && world.root ? new Row(c.transform).Where(world.root) : null;
            double at = c ? Math.Round(world.at, 3) : 0;
            string view = Json(new object[] { eye, at });
            if (!due && !off && shown == view) return;
            var rows = new Map();
            foreach (var (id, edit) in edits) rows.Need(id.key)[id.field] = new object[] { edit.n, edit.value, edit.time };
            var outbox = new Map { ["n"] = n + 1, ["world"] = own, ["edits"] = rows, ["eye"] = eye, ["at"] = at, ["off"] = off };
            Directory.CreateDirectory(mine); File.WriteAllText(file + ".new", Json(outbox));
            if (File.Exists(file)) File.Replace(file + ".new", file, null); else File.Move(file + ".new", file);
            n++; due = false; shown = view;
            if (previous != null) { File.Delete(previous); previous = null; }
        }
    }

    static bool Apart(float[] a, float[] b, float by = 1e-5f)
    {
        float most = 0, other = 0, wide = 1;
        for (int i = 0; i < a.Length; i++) {
            most = Mathf.Max(most, Mathf.Abs(a[i] - b[i])); other = Mathf.Max(other, Mathf.Abs(a[i] + b[i]));
            wide = Mathf.Max(wide, .02f * Mathf.Abs(a[i]));
        }
        return most > by * wide && (a.Length != 4 || other > by * wide);
    }

    // glTFast reflects X. Cameras and lights also look down -Z instead of +Z.
    static readonly Quaternion Back = new(0, 1, 0, 0);
    static Fields Place(Vector3 p, Quaternion q) => new() { ["move"] = new[] { -p.x, p.y, p.z }, ["turn"] = new[] { q.x, -q.y, -q.z, q.w } };
    static Quaternion Turn(float[] a) => new Quaternion(a[0], -a[1], -a[2], a[3]).normalized;
    static float[] RGB(Color c) => new[] { c.r, c.g, c.b };
    static Color Ink(float[] a, float alpha = 1) => new Color(a[0], a[1], a[2], alpha).gamma;
    const float Full = 683;                                    // glb.write multiplies live power by this for cd and lux
    const string Lamps = "KHR_lights_punctual";
    static float Glow(float v, int up = -1) => UnityEngine.Rendering.GraphicsSettings.lightsUseLinearIntensity ? v : Mathf.Pow(v, up > 0 ? 1/2.2f : 2.2f);      // a project may count its lamps in gamma

    class Row
    {
        public Transform node, parent;
        public Camera camera;
        public Light lamp;
        public Material paint;
        public Fields first, was;
        public HashSet<string> moves = new();
        string color, metal, rough;
        public float strength = 1;

        public Row(Transform t) { node = t; camera = t.GetComponent<Camera>(); lamp = t.GetComponent<Light>(); if (camera || lamp) looking.GetValue(t, _ => looking); }
        public Row(Material m)
        {
            paint = m;
            color = m.HasProperty("baseColorFactor") ? "baseColorFactor" : "_BaseColor";
            metal = m.HasProperty("metallicFactor") ? "metallicFactor" : "_Metallic";
            rough = m.HasProperty("roughnessFactor") ? "roughnessFactor" : "_Smoothness";
        }
        public bool Alive(Transform root) => paint || node && node.IsChildOf(root);
        public bool Playing(string field) => moves.Contains(field);
        public int Depth { get { int n = 0; for (var t = node; t; t = t.parent) n++; return n; } }
        // Seen from a camera or a lamp, too, all is as in the file, also when somebody took its component away.
        static readonly System.Runtime.CompilerServices.ConditionalWeakTable<Transform, object> looking = new();
        static Quaternion Facing(Transform t) => t && (looking.TryGetValue(t, out _) || t.GetComponent<Camera>() || t.GetComponent<Light>()) ? Back : Quaternion.identity;
        public void Remember(bool brought)
        {
            if (brought && node) parent = node.parent;
            was = Where();
            if (brought) first = new Fields(was);
        }

        public Fields Where(Transform frame = null)
        {
            if (paint) {
                var q = new Fields();
                if (paint.HasProperty(color)) q["color"] = RGB(paint.GetColor(color).linear);
                if (paint.HasProperty(metal)) q["metal"] = new[] { paint.GetFloat(metal) };
                if (paint.HasProperty(rough)) q["rough"] = new[] { rough == "_Smoothness" ? 1 - paint.GetFloat(rough) : paint.GetFloat(rough) };
                return q;
            }
            if (!frame) frame = parent;
            bool other = frame && frame != node.parent;
            var p = other ? frame.InverseTransformPoint(node.position) : node.localPosition;
            var r = other ? Quaternion.Inverse(frame.rotation) * node.rotation : node.localRotation;
            var from = Quaternion.Inverse(Facing(frame ? frame : node.parent));
            var v = Place(from * p, from * r * Facing(node));
            if (camera) v["fov"] = new[] { camera.fieldOfView * Mathf.Deg2Rad };
            else if (lamp) { v["power"] = new[] { Glow(lamp.intensity) * Mathf.PI }; v["hue"] = RGB(lamp.color.linear); }
            else { var s = other ? (frame.worldToLocalMatrix * node.localToWorldMatrix).lossyScale : node.localScale; v["size"] = new[] { s.x, s.y, s.z }; }
            return v;
        }

        public void Set(string field, float[] a) { Apply(field, a); was = Where(); }

        public void Apply(string field, float[] a)
        {
            bool other = parent && parent != node.parent;
            switch (field) {
                case "move":
                    var p = Facing(parent ? parent : node.parent) * new Vector3(-a[0], a[1], a[2]);
                    if (other) node.position = parent.TransformPoint(p); else node.localPosition = p; break;
                case "turn": Rotate(Turn(a)); break;
                case "size":
                    var s = new Vector3(a[0], a[1], a[2]);
                    if (other) {                               // how long each side of a cube of one metre is there
                        node.localScale = Vector3.one; var one = (parent.worldToLocalMatrix * node.localToWorldMatrix).lossyScale;
                        s = new Vector3(s.x / one.x, s.y / one.y, s.z / one.z);
                    }
                    node.localScale = s; break;
                case "fov": if (camera) camera.fieldOfView = a[0] * Mathf.Rad2Deg; break;
                case "power": if (lamp) lamp.intensity = Glow(a[0] / Mathf.PI, 1); break;
                case "hue": if (lamp) lamp.color = Ink(a); break;
                case "glow": paint.SetColor("emissiveFactor", new Color(a[0]*strength, a[1]*strength, a[2]*strength)); break;
                case "color": if (paint.HasProperty(color)) paint.SetColor(color, Ink(a, paint.GetColor(color).a)); break;
                case "rough": if (paint.HasProperty(rough)) paint.SetFloat(rough, rough == "_Smoothness" ? 1 - a[0] : a[0]); break;
                case "metal": if (paint.HasProperty(metal)) paint.SetFloat(metal, a[0]); break;
            }
        }

        public void Rotate(Quaternion r)
        {
            r = Facing(parent ? parent : node.parent) * r;
            r *= Facing(node);
            if (parent && parent != node.parent) node.rotation = parent.rotation * r; else node.localRotation = r;
        }
    }

    class World
    {
        public Transform root;
        public Dictionary<string, Row> known = new();
        readonly Dictionary<Transform, int> index = new();
        readonly Dictionary<Transform, Row> rows = new();
        readonly Dictionary<Transform, (int node, int[] slots, Material[] was)> assigned = new();
        readonly Dictionary<Material, string> paints = new();
        readonly Dictionary<Transform, string> names = new();
        readonly HashSet<Transform> brought = new();
        readonly List<Action<float>> tracks = new();
        readonly Dictionary<Transform, Hash128> original = new();
        Dictionary<Transform, Hash128> members;
        IDisposable import;
        byte[] source;
        Material sky;
        Texture2D panorama;
        public float start, at;
        float duration;

        public void Clear()
        {
            // Meshes and paints stay while something that was moved out of here wears them.
            bool worn = brought.Any(t => t && (!root || !t.IsChildOf(root)));
            if (root) Drop(root.gameObject);
            if (!worn) import?.Dispose();
            Drop(sky); Drop(panorama);
        }

        public async Task Load(string path)
        {
            source = File.ReadAllBytes(path);
            var file = new Glb(source); var doc = file.doc;
            var nodes = doc.Rows("nodes").ToArray(); var materials = doc.Rows("materials").ToArray();
            var copy = new Map(doc);
            // Join by index even with duplicate names. Leave optics, photometry and pointer tracks to the link.
            copy["nodes"] = nodes.Select((q, i) => {
                var row = new Map(q) { ["name"] = "N" + i };
                row.Remove("camera");
                var more = new Map(q.At("extensions")); more.Remove(Lamps);
                if (more.Count == 0) row.Remove("extensions"); else row["extensions"] = more;
                return row;
            }).ToArray();
            copy.Remove("animations"); copy.Remove("cameras");
            import = (IDisposable)Fast.Make(Fast.Import, null, Fast.Make(Fast.Agent));      // the agent it takes by itself works in play mode only
            // glTFast can split one mesh across several renderers.
            var slots = new Dictionary<(int mesh, int part), int[]>();
            Action<int, int, int[]> assignedSlots = (part, mesh, ids) => slots[(mesh, part)] = ids;
            Fast.Import.GetEvent("MeshResultAssigned").AddEventHandler(import, assignedSlots);
            if (!await Fast.Run(import, "Load", file.Bytes(copy), new Uri(Path.GetFullPath(path)))) throw new IOException("Cannot open " + path);
            root = new GameObject("Ashen").transform; root.gameObject.hideFlags = HideFlags.HideAndDontSave; root.gameObject.SetActive(false);
            if (!await Fast.Run(import, "InstantiateMainSceneAsync", root)) throw new IOException("Cannot instantiate " + path);
            var all = root.GetComponentsInChildren<Transform>(true);
            var byName = all.ToLookup(t => t.name);
            var lamps = doc.At("extensions").At(Lamps).Rows("lights").ToArray();
            var eyes = doc.Rows("cameras").ToArray();
            var scene = doc.Rows("scenes").First().At("extras");
            Heaven(Path.ChangeExtension(path, ".hdr"), scene.Float("exposure"));
            var targets = new Dictionary<string, Row>();
            for (int i = 0; i < nodes.Length; i++) {
                var q = nodes[i]; var t = byName["N" + i].Single();
                index[t] = i; t.name = q.Str("name");
                string key = q.At("extras").Str("ashen");
                if (q.ContainsKey("camera")) {
                    var lens = eyes[q.Int("camera")].At("perspective");
                    var camera = t.gameObject.AddComponent<Camera>(); camera.enabled = key == "camera";
                    camera.fieldOfView = lens.Float("yfov") * Mathf.Rad2Deg; camera.nearClipPlane = lens.Float("znear"); camera.farClipPlane = lens.Float("zfar");
                    if (sky) t.gameObject.AddComponent<Skybox>().material = sky;
                    t.localRotation *= Back;
                }
                if (q.At("extensions").ContainsKey(Lamps)) {
                    var v = lamps[q.At("extensions").At(Lamps).Int("light")]; var lamp = t.gameObject.AddComponent<Light>();
                    lamp.type = v.Str("type") switch { "directional" => LightType.Directional, "spot" => LightType.Spot, _ => LightType.Point };
                    lamp.intensity = Glow(v.Float("intensity") / (Full * Mathf.PI), 1); lamp.color = Ink(v.Floats("color"));
                    lamp.shadows = LightShadows.Soft; lamp.range = 60;
                    if (lamp.type == LightType.Spot) {
                        lamp.spotAngle = v.At("spot").Float("outerConeAngle") * 2 * Mathf.Rad2Deg;
                        lamp.innerSpotAngle = v.At("spot").Float("innerConeAngle") * 2 * Mathf.Rad2Deg;
                    }
                    t.localRotation *= Back;
                }
                var row = rows[t] = new Row(t); targets["nodes/" + i] = row;
                if (row.camera) targets["cameras/" + q.Int("camera")] = row;
                if (row.lamp) targets["extensions/" + Lamps + "/lights/" + q.At("extensions").At(Lamps).Int("light")] = row;
                if (key.Length > 0 && key.Length < 200) known.TryAdd(key, row);
            }
            for (int i = 0; i < materials.Length; i++) {
                var m = (Material)Fast.Call(import, "GetMaterial", i);
                if (!m) continue;
                var row = new Row(m); paints[m] = materials[i].Str("name"); targets["materials/" + i] = row;
                row.strength = materials[i].At("extensions").At("KHR_materials_emissive_strength").Float("emissiveStrength", 1);
                known["materials." + materials[i].Str("name")] = row;
            }
            var parts = new int[nodes.Length];
            foreach (var t in all) {
                t.gameObject.hideFlags = HideFlags.DontSave; brought.Add(t);
                if (t == root) continue;
                if (!index.ContainsKey(t)) rows[t] = new Row(t);
                if (t.TryGetComponent(out Renderer r) && (index.TryGetValue(t, out int i) || index.TryGetValue(t.parent, out i)) &&
                    slots.TryGetValue((nodes[i].Int("mesh"), parts[i]++), out var ids)) assigned[t] = (i, ids, r.sharedMaterials);
            }
            foreach (var row in known.Values) row.Remember(true);
            if (Application.isPlaying) Animate(file, targets);
            Changed();
            foreach (var t in all) original[t] = Shape(t);
        }

        // Ashen writes uncompressed RGBE, top row first. A sky on these cameras leaves the project's environment alone.
        void Heaven(string path, float exposure)
        {
            if (!File.Exists(path)) return;
            var bytes = File.ReadAllBytes(path); int p = 0;
            string Line() { int from = p; p = Array.IndexOf(bytes, (byte)10, p) + 1; return Encoding.ASCII.GetString(bytes, from, p - from - 1); }
            while (Line() != "") {}
            var size = Line().Split(' '); int w = int.Parse(size[3]), h = int.Parse(size[1]);
            panorama = new Texture2D(w, h, TextureFormat.RGBAHalf, false, true) { hideFlags = HideFlags.DontSave };
            var pixels = new Color[w*h];
            for (int y = h - 1; y >= 0; y--) for (int x = 0; x < w; x++, p += 4) {
                float f = Mathf.Pow(2, bytes[p+3] - 136);
                pixels[y*w+x] = new Color(bytes[p]*f, bytes[p+1]*f, bytes[p+2]*f);
            }
            panorama.SetPixels(pixels); panorama.Apply();
            sky = new Material(Shader.Find("Skybox/Panoramic")) { hideFlags = HideFlags.DontSave };
            sky.SetTexture("_MainTex", panorama); sky.SetFloat("_Exposure", Mathf.Pow(2, exposure));
        }

        // Ashen writes one looping clip with packed float samples and LINEAR interpolation.
        void Animate(Glb file, Dictionary<string, Row> targets)
        {
            var clip = file.doc.Rows("animations").FirstOrDefault();
            if (clip == null) return;
            var samplers = clip.Rows("samplers").ToArray();
            foreach (var channel in clip.Rows("channels")) {
                var target = channel.At("target"); string key = "nodes/" + target.Int("node"), path = target.Str("path");
                if (path == "pointer") {
                    string pointer = target.At("extensions").At("KHR_animation_pointer").Str("pointer");
                    path = pointer.Substring(pointer.LastIndexOf('/') + 1);
                    key = pointer.Substring(1, pointer.LastIndexOf('/') - 1).Replace("/perspective", "").Replace("/pbrMetallicRoughness", "");
                }
                string field = path switch {
                    "translation" => "move", "rotation" => "turn", "scale" => "size", "weights" => "weights",
                    "yfov" => "fov", "intensity" => "power", "color" => "hue", "baseColorFactor" => "color",
                    "roughnessFactor" => "rough", "metallicFactor" => "metal", "emissiveFactor" => "glow", _ => null
                };
                if (field == null || !targets.TryGetValue(key, out var row)) continue;
                var sampler = samplers[channel.Int("sampler")]; var times = file.Data(sampler.Int("input")); var values = file.Data(sampler.Int("output"));
                var v = new float[values.Length / times.Length]; duration = Mathf.Max(duration, times[times.Length-1]);
                var skins = field == "weights" ? row.node.GetComponentsInChildren<SkinnedMeshRenderer>(true) : null;
                if (field == "glow" && !row.paint.HasProperty("emissiveFactor")) continue;
                if (field == "glow") row.paint.EnableKeyword("_EMISSIVE");
                row.moves.Add(field);
                tracks.Add(time => {
                    if (!row.Alive(root)) return;
                    int b = Array.BinarySearch(times, time); b = Mathf.Min(b < 0 ? ~b : b, times.Length - 1);
                    int a = Mathf.Max(0, b-1); float u = Mathf.InverseLerp(times[a], times[b], time);
                    int i = a*v.Length, j = b*v.Length;
                    if (field == "turn") {
                        Quaternion Q(int k) => new(values[k], -values[k+1], -values[k+2], values[k+3]);
                        row.Rotate(Quaternion.Slerp(Q(i), Q(j), u));
                        return;
                    }
                    for (int k = 0; k < v.Length; k++) v[k] = Mathf.Lerp(values[i+k], values[j+k], u);
                    if (field == "power") v[0] /= Full;
                    if (skins == null) row.Apply(field, v);
                    else foreach (var s in skins) if (s && s.sharedMesh && s.sharedMesh.blendShapeCount == v.Length)
                        for (int k = 0; k < v.Length; k++) s.SetBlendShapeWeight(k, 100*v[k]);
                });
            }
        }

        public void Play(float time)
        {
            if (duration <= 0 || !root) return;
            at = (time - start) % duration;
            foreach (var track in tracks) track(at);
        }

        static Mesh MeshOf(Transform t) => t.TryGetComponent(out MeshFilter filter) ? filter.sharedMesh :
            t.TryGetComponent(out SkinnedMeshRenderer skin) ? skin.sharedMesh : null;

        readonly Dictionary<Mesh, Hash128> hashes = new();
        Hash128 Shape(Transform t)
        {
            var mesh = MeshOf(t); var h = new Hash128();
            if (!mesh || hashes.TryGetValue(mesh, out h)) return h;
            h.Append(mesh.GetHashCode()); h.Append(mesh.vertexCount); h.Append(mesh.subMeshCount);
            if (mesh.isReadable) {
                using var data = Mesh.AcquireReadOnlyMeshData(mesh);
                var part = data[0];
                for (int i = 0; i < part.vertexBufferCount; i++) h.Append(part.GetVertexData<byte>(i));
                if (mesh.indexFormat == UnityEngine.Rendering.IndexFormat.UInt16) h.Append(part.GetIndexData<ushort>());
                else h.Append(part.GetIndexData<uint>());
                for (int i = 0; i < part.subMeshCount; i++) {
                    var sub = part.GetSubMesh(i); h.Append(sub.indexStart); h.Append(sub.indexCount); h.Append(sub.baseVertex); h.Append((int)sub.topology);
                }
            }
            return hashes[mesh] = h;
        }

        public bool Changed()
        {
            hashes.Clear();
            var now = new Dictionary<Transform, Hash128>();
            foreach (var t in root.GetComponentsInChildren<Transform>(true)) {
                if (t == root) continue;
                var h = Shape(t); h.Append(t.parent.GetHashCode()); h.Append(t.name);
                if (t.TryGetComponent(out Renderer r)) foreach (var m in r.sharedMaterials) h.Append(m ? m.GetHashCode() : 0);
                if (t.TryGetComponent(out Camera c)) h.Append(c.GetHashCode());
                if (t.TryGetComponent(out Light l)) { h.Append(l.GetHashCode()); h.Append((int)l.type); h.Append(l.spotAngle); }
                // Moving a piece inside an object reshapes the object.
                if (rows.TryGetValue(t, out var row) && row.first == null) foreach (var (field, values) in row.Where())
                    if (!row.Playing(field)) foreach (float f in values) h.Append(f);
                now[t] = h;
            }
            bool changed = members == null || members.Count != now.Count || now.Any(p => !members.TryGetValue(p.Key, out var h) || h != p.Value);
            members = now; return changed;
        }

        string Name(Transform t, HashSet<string> used)
        {
            if (names.TryGetValue(t, out var name)) return name;
            string word = t.name.Length > 0 ? t.name : "thing"; name = word;
            for (int i = 2; !used.Add(name); i++) name = word + " " + i;
            var row = new Row(t); row.Remember(false); known[name] = row;
            return names[t] = name;
        }

        // Keep the original indices, skins, clips, pictures and extras (including the folded scene at the top).
        // Only new or reshaped meshes need another trip through glTFast.
        public void Give(string path)
        {
            var file = new Glb(source); var doc = file.doc;
            var nodes = doc.List("nodes"); var scene = doc.Rows("scenes").First();
            var used = new HashSet<string>(nodes.Cast<Map>().Select(q => q.Str("name")).Concat(names.Values).Concat(known.Keys));
            var here = new Dictionary<Transform, int>(); var shapes = new Dictionary<int, Transform>();
            var swaps = new Dictionary<Map, Material>(); var meshes = doc.List("meshes"); int count = meshes.Count;
            var roots = new List<object>(); scene["nodes"] = roots;
            foreach (var q in nodes.Cast<Map>()) q.Remove("children");
            // Keep Ashen's own things under their original parents. Only keep new containers that still hold something.
            Transform Up(Transform t) => rows.TryGetValue(t, out var row) && row.parent ? row.parent : t.parent;
            foreach (var t in members.Keys) {
                if (!brought.Contains(t) && !MeshOf(t) && !t.GetComponent<Camera>() && !t.GetComponent<Light>()) continue;
                for (var k = t; k != root && !here.ContainsKey(k); k = Up(k)) {
                    if (!index.TryGetValue(k, out int id)) { id = nodes.Count; nodes.Add(new Map()); }
                    here[k] = id;
                }
            }
            foreach (var (t, i) in here) {
                var q = (Map)nodes[i]; var row = new Row(t); var up = Up(t);
                if (rows.TryGetValue(t, out var was)) row.moves = was.moves;
                if (up == root) roots.Add(i); else ((Map)nodes[here[up]]).List("children").Add(i);
                if (!index.ContainsKey(t)) {
                    if (brought.Contains(t)) { q["name"] = t.name; q.Need("extras")["ashen_part"] = true; }
                    else q["name"] = Name(t, used);
                }
                var v = row.Where(up);
                if (!row.Playing("move")) q["translation"] = v["move"];
                if (!row.Playing("turn")) q["rotation"] = v["turn"];
                if (!row.Playing("size") && v.TryGetValue("size", out var size)) q["scale"] = size;
                if (row.camera) {
                    var cameras = doc.List("cameras");
                    if (!q.ContainsKey("camera")) { q["camera"] = cameras.Count; cameras.Add(new Map { ["type"] = "perspective" }); }
                    var lens = ((Map)cameras[q.Int("camera")]).Need("perspective");
                    if (!row.Playing("fov")) lens["yfov"] = v["fov"][0];
                    lens["znear"] = row.camera.nearClipPlane; lens["zfar"] = row.camera.farClipPlane;
                } else q.Remove("camera");
                if (row.lamp) {
                    var lights = doc.Need("extensions").Need(Lamps).List("lights");
                    var ref_ = q.Need("extensions").Need(Lamps);
                    if (!ref_.ContainsKey("light")) { ref_["light"] = lights.Count; lights.Add(new Map()); }
                    if (!doc.List("extensionsUsed").Contains(Lamps)) doc.List("extensionsUsed").Add(Lamps);
                    var l = (Map)lights[ref_.Int("light")];
                    l["type"] = row.lamp.type == LightType.Directional ? "directional" : row.lamp.type == LightType.Spot ? "spot" : "point";
                    if (!row.Playing("power")) l["intensity"] = v["power"][0] * Full;
                    if (!row.Playing("hue")) l["color"] = v["hue"];
                    if (row.lamp.type == LightType.Spot) l["spot"] = new Map { ["outerConeAngle"] = row.lamp.spotAngle * Mathf.Deg2Rad / 2, ["innerConeAngle"] = row.lamp.innerSpotAngle * Mathf.Deg2Rad / 2 };
                    else l.Remove("spot");
                } else q.At("extensions").Remove(Lamps);
                if (!original.TryGetValue(t, out var first) || first != Shape(t)) {
                    q.Remove("mesh"); q.Remove("skin"); q.Remove("weights");
                    if (MeshOf(t)) shapes[i] = t;
                } else if (assigned.TryGetValue(t, out var a) && t.TryGetComponent(out Renderer r)) {
                    var now = r.sharedMaterials; var owner = (Map)nodes[a.node];
                    if (now.SequenceEqual(a.was) || !owner.ContainsKey("mesh")) continue;
                    int m = owner.Int("mesh"); var mesh = (Map)meshes[m];
                    if (m < count) { // Another character may still wear the original.
                        owner["mesh"] = meshes.Count; meshes.Add(mesh = new Map(mesh));
                        mesh["primitives"] = mesh.Rows("primitives").Select(p => (object)new Map(p)).ToList();
                    }
                    for (int j = 0; j < a.slots.Length; j++) swaps[(Map)mesh.List("primitives")[a.slots[j]]] = now.ElementAtOrDefault(j);
                }
            }
            if (shapes.Count > 0 || swaps.Count > 0) Export(file, shapes, swaps, Path.Combine(Path.GetDirectoryName(path), Guid.NewGuid() + ".glb"));
            File.WriteAllBytes(path, file.Bytes(doc));
        }

        void Export(Glb file, Dictionary<int, Transform> shapes, Dictionary<Map, Material> swaps, string path)
        {
            var proxies = new List<GameObject>();
            var copies = new Dictionary<Material, Material>();
            Material Copy(Material m)
            {
                if (!m) return null;
                if (copies.TryGetValue(m, out var copy)) return copy;
                if (!paints.TryGetValue(m, out var name)) {
                    name = m.name;
                    for (int i = 2; known.ContainsKey("materials." + name); i++) name = m.name + " " + i;
                    var row = new Row(m); row.Remember(false); known["materials." + name] = row; paints[m] = name;
                }
                return copies[m] = new Material(m) { name = name, hideFlags = HideFlags.HideAndDontSave };
            }
            void Proxy(string name, Mesh mesh, Material[] paints)
            {
                var g = new GameObject(name) { hideFlags = HideFlags.HideAndDontSave }; proxies.Add(g);
                g.AddComponent<MeshFilter>().sharedMesh = mesh;
                var renderer = g.AddComponent<MeshRenderer>(); renderer.forceRenderingOff = true;
                renderer.sharedMaterials = paints.Select(Copy).ToArray();
            }
            try {
                var materials = file.doc.List("materials");
                int Id(Material m) => paints.TryGetValue(m, out var name) ? materials.FindIndex(q => ((Map)q).Str("name") == name) : -1;
                foreach (var (i, t) in shapes) Proxy("M" + i, MeshOf(t), t.TryGetComponent(out Renderer r) ? r.sharedMaterials : Array.Empty<Material>());
                var added = swaps.Values.Distinct().Where(m => m && Id(m) < 0).ToArray();
                if (added.Length > 0) Proxy("Materials", null, added);
                if (proxies.Count > 0) {
                    var settings = Fast.Make(Fast.Settings); Fast.Binary(settings);
                    var writer = Fast.Make(Fast.Export, settings);
                    // OnDisable cannot wait for another frame.
                    if (!(bool)Fast.Call(writer, "AddScene", proxies.ToArray(), "Ashen") || !Fast.Run(writer, "SaveToFileAndDispose", path, true).GetAwaiter().GetResult())
                        throw new IOException("glTFast could not write the world");
                    file.Append(new Glb(File.ReadAllBytes(path)));
                    if (shapes.Keys.Any(i => !((Map)file.doc.List("nodes")[i]).ContainsKey("mesh"))) throw new IOException("glTFast left a mesh out");
                }
                foreach (var (part, m) in swaps) {
                    if (!m) { part.Remove("material"); continue; }
                    int id = Id(m); part["material"] = id >= 0 ? id : throw new IOException("glTFast left a material out");
                }
            } finally {
                foreach (var g in proxies) Drop(g);
                foreach (var m in copies.Values) Drop(m);
                File.Delete(path);
            }
        }
    }

    class Glb
    {
        public Map doc;
        byte[] bin;

        public Glb(byte[] data)
        {
            int length = BitConverter.ToInt32(data, 12), start = Math.Min(data.Length, 28 + length);
            doc = Read(Encoding.UTF8.GetString(data, 20, length));
            bin = new byte[data.Length - start]; Buffer.BlockCopy(data, start, bin, 0, bin.Length);
        }

        public byte[] Bytes(Map json)
        {
            byte[] text = Encoding.UTF8.GetBytes(Json(json)); int length = (text.Length + 3) & ~3;
            using var bytes = new MemoryStream(); using var w = new BinaryWriter(bytes);
            w.Write(0x46546c67); w.Write(2); w.Write(28 + length + bin.Length); w.Write(length); w.Write(0x4e4f534a); w.Write(text);
            for (int i = text.Length; i < length; i++) w.Write((byte)32);
            w.Write(bin.Length); w.Write(0x004e4942); w.Write(bin);
            return bytes.ToArray();
        }

        public float[] Data(int i)
        {
            var a = (Map)doc.List("accessors")[i]; var view = (Map)doc.List("bufferViews")[a.Int("bufferView")];
            string type = a.Str("type"); int width = type == "SCALAR" ? 1 : type[3] - '0';
            var values = new float[a.Int("count") * width];
            Buffer.BlockCopy(bin, view.Int("byteOffset") + a.Int("byteOffset"), values, 0, values.Length * 4);
            return values;
        }

        public void Append(Glb more)
        {
            var extra = more.doc;
            int view = doc.List("bufferViews").Count, accessor = doc.List("accessors").Count, mesh = doc.List("meshes").Count;
            int image = doc.Rows("images").Count(), texture = doc.Rows("textures").Count(), sampler = doc.Rows("samplers").Count();
            foreach (var q in extra.Rows("bufferViews")) q["byteOffset"] = bin.Length + q.Int("byteOffset");
            foreach (var q in extra.Rows("accessors")) q["bufferView"] = view + q.Int("bufferView");
            foreach (var q in extra.Rows("images")) q["bufferView"] = view + q.Int("bufferView");
            foreach (var q in extra.Rows("textures")) {
                q["source"] = image + q.Int("source");
                if (q.ContainsKey("sampler")) q["sampler"] = sampler + q.Int("sampler");
            }
            var materials = doc.List("materials"); var indices = new List<int>();
            foreach (var q in extra.Rows("materials")) {
                int i = materials.FindIndex(m => ((Map)m).Str("name") == q.Str("name"));
                if (i < 0) {
                    foreach (var part in new[] { q, q.At("pbrMetallicRoughness") })
                        foreach (var slot in part.Values.OfType<Map>()) if (slot.ContainsKey("index")) slot["index"] = texture + slot.Int("index");
                    i = materials.Count; materials.Add(q);
                }
                indices.Add(i);
            }
            foreach (var q in extra.Rows("meshes").SelectMany(m => m.Rows("primitives"))) {
                var attributes = q.At("attributes");
                foreach (string key in attributes.Keys.ToArray()) attributes[key] = accessor + attributes.Int(key);
                if (q.ContainsKey("indices")) q["indices"] = accessor + q.Int("indices");
                if (q.ContainsKey("material")) q["material"] = indices[q.Int("material")];
            }
            foreach (var q in extra.Rows("nodes")) if (q.ContainsKey("mesh"))
                ((Map)doc.List("nodes")[int.Parse(q.Str("name").Substring(1))])["mesh"] = mesh + q.Int("mesh");
            foreach (string key in new[] { "bufferViews", "accessors", "images", "samplers", "textures", "meshes" })
                if (extra.ContainsKey(key)) doc.List(key).AddRange(extra.List(key));
            foreach (var word in extra.List("extensionsUsed")) if (!doc.List("extensionsUsed").Contains(word)) doc.List("extensionsUsed").Add(word);
            int start = bin.Length; Array.Resize(ref bin, start + more.bin.Length); Buffer.BlockCopy(more.bin, 0, bin, start, more.bin.Length);
            doc.Rows("buffers").First()["byteLength"] = bin.Length;
        }
    }

    // A direct reference would break compilation of the project before we could tell someone to install the package.
    static class Fast
    {
        static Type Find(string name) => AppDomain.CurrentDomain.GetAssemblies().Select(a => a.GetType("GLTFast." + name)).FirstOrDefault(t => t != null);
        public static readonly Type Import = Find("GltfImport"), Agent = Find("UninterruptedDeferAgent"), Export = Find("Export.GameObjectExport"), Settings = Find("Export.ExportSettings");

        static object Invoke(Type type, object target, string name, object[] args)
        {
            IEnumerable<MethodBase> methods = target == null ? type.GetConstructors() : type.GetMethods().Where(m => m.Name == name && !m.IsGenericMethod);
            foreach (var method in methods) {
                var p = method.GetParameters();
                if (p.Length < args.Length || p.Skip(args.Length).Any(a => !a.IsOptional)) continue;
                if (args.Where((a, i) => a != null && !p[i].ParameterType.IsInstanceOfType(a)).Any()) continue;
                var values = args.Concat(p.Skip(args.Length).Select(a => a.DefaultValue)).ToArray();
                return method is ConstructorInfo c ? c.Invoke(values) : method.Invoke(target, values);
            }
            throw new MissingMethodException(type.FullName, name);
        }

        public static object Make(Type type, params object[] args) => Invoke(type, null, ".ctor", args);
        public static object Call(object target, string name, params object[] args) => Invoke(target.GetType(), target, name, args);
        public static Task<bool> Run(object target, string name, params object[] args) => (Task<bool>)Call(target, name, args);
        public static void Binary(object settings)
        {
            var member = Settings.GetMember("Format").Single();
            if (member is PropertyInfo p) p.SetValue(settings, Enum.Parse(p.PropertyType, "Binary"));
            else { var f = (FieldInfo)member; f.SetValue(settings, Enum.Parse(f.FieldType, "Binary")); }
        }
    }

    // JsonUtility cannot read maps keyed by scene names or preserve unknown glTF extras.
    class Map : Dictionary<string, object>
    {
        public Map() {}
        public Map(Map other) : base(other) {}
        public string Str(string k) => TryGetValue(k, out var v) && v is string s ? s : "";
        public int Int(string k) => TryGetValue(k, out var v) ? Convert.ToInt32(v) : 0;
        public long Long(string k) => TryGetValue(k, out var v) ? Convert.ToInt64(v) : 0;
        public float Float(string k, float fallback = 0) => TryGetValue(k, out var v) ? Convert.ToSingle(v) : fallback;
        public Map At(string k) => TryGetValue(k, out var v) ? (Map)v : new Map();
        public Map Need(string k) => TryGetValue(k, out var v) ? (Map)v : (Map)(this[k] = new Map());
        public List<object> List(string k) => TryGetValue(k, out var v) ? (List<object>)v : (List<object>)(this[k] = new List<object>());
        public IEnumerable<Map> Rows(string k) => ContainsKey(k) ? List(k).Cast<Map>() : Enumerable.Empty<Map>();
        public float[] Floats(string k) => List(k).Select(x => Convert.ToSingle(x)).ToArray();
    }

    const string Escaped = "\"\\/bfnrt", Plain = "\"\\/\b\f\n\r\t";
    static Map Read(string text)
    {
        int p = 0;
        char Next() { while (char.IsWhiteSpace(text[p])) p++; return text[p]; }
        string Word()
        {
            var s = new StringBuilder(); p++;
            while (text[p] != '"') {
                char c = text[p++];
                if (c != '\\') s.Append(c);
                else if (text[p] != 'u') s.Append(Plain[Escaped.IndexOf(text[p++])]);
                else { s.Append((char)Convert.ToInt32(text.Substring(p+1, 4), 16)); p += 5; }
            }
            p++; return s.ToString();
        }
        object Value()
        {
            char c = Next();
            if (c == '"') return Word();
            if (c == '{') {
                var m = new Map(); p++;
                while (Next() != '}') {
                    string k = Word(); if (Next() != ':') throw new FormatException("Expected :"); p++;
                    m[k] = Value(); if (Next() != ',') break; p++;
                }
                p++; return m;
            }
            if (c == '[') {
                var a = new List<object>(); p++;
                while (Next() != ']') { a.Add(Value()); if (Next() != ',') break; p++; }
                p++; return a;
            }
            if (c == 't') { p += 4; return true; }
            if (c == 'f') { p += 5; return false; }
            if (c == 'n') { p += 4; return null; }
            int start = p;
            while (p < text.Length && "-+.0123456789eE".IndexOf(text[p]) >= 0) p++;
            return double.Parse(text.Substring(start, p-start), CultureInfo.InvariantCulture);
        }
        return (Map)Value();
    }

    static string Json(object value)
    {
        var s = new StringBuilder();
        void Write(object v)
        {
            bool comma = false;
            if (v == null) s.Append("null");
            else if (v is string text) {
                s.Append('"');
                foreach (char c in text) {
                    int i = Plain.IndexOf(c);
                    if (i >= 0) s.Append('\\').Append(Escaped[i]);
                    else if (c < 32) s.Append("\\u").Append(((int)c).ToString("x4"));
                    else s.Append(c);
                }
                s.Append('"');
            } else if (v is IDictionary map) {
                s.Append('{');
                foreach (DictionaryEntry pair in map) { if (comma) s.Append(','); comma = true; Write(pair.Key); s.Append(':'); Write(pair.Value); }
                s.Append('}');
            } else if (v is IEnumerable list) {
                s.Append('[');
                foreach (var item in list) { if (comma) s.Append(','); comma = true; Write(item); }
                s.Append(']');
            } else if (v is bool yes) s.Append(yes ? "true" : "false");
            else s.Append(((IFormattable)v).ToString(v is float or double ? "R" : null, CultureInfo.InvariantCulture));
        }
        Write(value); return s.ToString();
    }
}

#if UNITY_EDITOR
[UnityEditor.CustomEditor(typeof(Ashen))]
sealed class AshenInspector : UnityEditor.Editor
{
    public override void OnInspectorGUI()
    {
        DrawDefaultInspector();
        var look = ((Ashen)target).Look;
        if (look) GUI.DrawTexture(GUILayoutUtility.GetAspectRect((float)look.width / look.height), look);
    }
    public override bool RequiresConstantRepaint() => ((Ashen)target).Look;
}
#endif
