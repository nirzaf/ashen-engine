"""Linux Studio imports, poses and paints files with the shared model reader."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image


def full_path():
    """The stock shader with a SURFACE hook that does nothing. It keeps the path without shortcuts as a reference."""
    from studio.direct import shader
    return shader({"GLSL_SURFACE": "// nothing"})


def panel(folder, vertex_alpha=None):
    """A textured square with a single joint that moves to the right."""
    data, views, accessors = bytearray(), [], []

    def store(rows, kind='f4'):
        values = np.asarray(rows, dtype=kind)
        views.append(dict(buffer=0, byteOffset=len(data), byteLength=values.nbytes))
        data.extend(values.tobytes())
        accessors.append(dict(bufferView=len(views)-1, count=len(values),
                              type={1:'SCALAR', 2:'VEC2', 3:'VEC3', 4:'VEC4'}[values.shape[1]],
                              componentType=5126 if kind=='f4' else 5123))
        return len(accessors)-1

    attributes = dict(POSITION=store([[-1,0,0],[1,0,0],[1,2,0],[-1,2,0]]),
                      NORMAL=store([[0,0,1]]*4), TEXCOORD_0=store([[0,1],[1,1],[1,0],[0,0]]),
                      JOINTS_0=store([[0,0,0,0]]*4,'u2'), WEIGHTS_0=store([[1,0,0,0]]*4))
    if vertex_alpha is not None:
        attributes["COLOR_0"] = store([[1,1,1,v] for v in vertex_alpha])
    part = dict(attributes=attributes, indices=store([[i] for i in [0,1,2,0,2,3]],'u2'), material=0)
    animation = dict(name="slide", samplers=[dict(input=store([[0],[1]]), output=store([[0,0,0],[1,0,0]]))],
                     channels=[dict(sampler=0,target=dict(node=1,path="translation"))])
    maps = []
    for name, left, right in [('base',(240,30,20),(20,45,250)), ('finish',(255,190,0),(255,190,0)),
                              ('normal',(128,128,255),(128,128,255)), ('glow',(30,0,0),(0,0,30))]:
        pixels = np.empty((8,16,3),'u1')
        pixels[:, :8], pixels[:, 8:] = left, right
        Image.fromarray(pixels).save(folder/(name+'.png'))
        maps.append(dict(uri=name+'.png'))
    material = dict(name='panel', pbrMetallicRoughness=dict(baseColorTexture=dict(index=0),
                    metallicRoughnessTexture=dict(index=1)), normalTexture=dict(index=2),
                    emissiveTexture=dict(index=3), emissiveFactor=[1,1,1])
    doc = dict(asset=dict(version='2.0'),scene=0,scenes=[dict(nodes=[0,1])],
               nodes=[dict(mesh=0,skin=0),dict(name='joint')], skins=[dict(joints=[1])],
               meshes=[dict(primitives=[part])], animations=[animation], materials=[material],
               images=maps,textures=[dict(source=i) for i in range(4)],accessors=accessors,
               bufferViews=views,buffers=[dict(uri='panel.bin',byteLength=len(data))])
    (folder/'panel.bin').write_bytes(data)
    path = folder/'panel.gltf'
    path.write_text(json.dumps(doc))
    return path


class ImportedModels(unittest.TestCase):
    def setUp(self):
        from studio import models
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        for name, value in (("HOME", self.folder/"models"), ("_open", {})):
            stub = patch.object(models, name, value)
            stub.start()
            self.addCleanup(stub.stop)

    def test_gltf_instances_share_a_mesh_and_follow_the_parent(self):
        from ashen_core import Renderer
        from studio import models
        from studio.scene import Shot
        shots = []
        for mode in ("copies", "nodes"):
            folder = self.folder/mode
            folder.mkdir()
            path = panel(folder)
            doc = json.loads(path.read_text())
            del doc["skins"]
            doc["nodes"] = [dict(mesh=0, name="panel", scale=[.5,1,1]), dict(children=[0])]
            doc["scenes"][0]["nodes"] = [1]
            positions = [[-2,0,0], [2,0,0]]
            rotations = [[0,0,0,127], [0,0,127,0]]
            scales = [[1,.5,1], [1.5,.75,1]]
            if mode == "copies":
                ext = "EXT_mesh_gpu_instancing"
                doc["extensionsUsed"] = doc["extensionsRequired"] = [ext]
                attrs = {}
                doc["nodes"][0]["extensions"] = {ext: dict(attributes=attrs)}
                with (folder/"panel.bin").open("ab") as raw:
                    for key, data in (("TRANSLATION", positions), ("ROTATION", rotations), ("SCALE", scales)):
                        turn = key == "ROTATION"
                        values = np.asarray(data, "i1" if turn else "<f4")
                        doc["bufferViews"].append(dict(buffer=0, byteOffset=raw.tell(), byteLength=values.nbytes))
                        raw.write(values.tobytes())
                        attrs[key] = len(doc["accessors"])
                        doc["accessors"].append(dict(bufferView=len(doc["bufferViews"])-1, count=2, normalized=turn,
                                                     type="VEC4" if turn else "VEC3", componentType=5120 if turn else 5126))
                    doc["buffers"][0]["byteLength"] = raw.tell()
            else:
                del doc["nodes"][0]["mesh"]
                doc["nodes"][0]["children"] = [2,3]
                for t, r, s in zip(positions, rotations, scales):
                    doc["nodes"].append(dict(mesh=0, translation=t, rotation=(np.array(r)/127).tolist(), scale=s))
            path.write_text(json.dumps(doc))
            name, saved = models.take_in(path, change={"keep_origin": True})
            if mode == "copies":
                saved["source"]["reader"] = 10                  # the last one that showed a single copy
                (models.folder(name)/"model.json").write_text(json.dumps(saved))
                with patch.object(models.model_, "read", wraps=models.model_.read) as read:
                    models.take_in(path)
                    models.take_in(path)
                    self.assertEqual(read.call_count, 1)
            made = models.load(name)
            self.assertEqual((len(made.meshes), made.triangles, saved["report"]["polygons"]), (1,4,4))
            parts, _ = made.at(.5, "slide")
            self.assertIs(parts[0][1], parts[1][1])
            np.testing.assert_allclose([m[0,3] for _, _, m in parts], [-.5,1.5])
            shots.append(Shot(models.stage(name, ([-2,-.1,-2],[3,.1,2]), {"clip":"slide"})))
        with Renderer(192,108,128,1) as r:
            for t in (0, .5):
                actual, reference = [r.render(*s.frame(t)) for s in shots]
                np.testing.assert_array_equal(actual, reference)
            self.assertEqual(r.ctx.error, "GL_NO_ERROR")

    def test_gltf_instances_defaults_and_bad_attributes(self):
        from studio import gltf, model
        path = panel(self.folder)
        doc = json.loads(path.read_text())
        node = doc["nodes"][0]
        ext = "EXT_mesh_gpu_instancing"
        attrs = {"TRANSLATION": doc["animations"][0]["samplers"][0]["output"]}
        node["extensions"] = {ext: dict(attributes=attrs)}
        found = gltf.read(json.dumps(doc).encode(), path)           # it can do without its copies, so it opens with one
        self.assertEqual(found.instances, {})
        self.assertTrue([n for n in found.notes if "skinned" in n and n.endswith("Only one of each is here")])
        doc["extensionsRequired"] = [ext]
        with self.assertRaisesRegex(gltf.Broken, "skinned"):
            gltf.read(json.dumps(doc).encode(), path)
        del node["skin"], doc["animations"]
        meta, arrays, _ = model.read(json.dumps(doc).encode(), path)
        self.assertEqual(len(meta["parts"]), 2)
        np.testing.assert_array_equal(arrays["instances.0"][:, :3, 3], [[0,0,0], [1,0,0]])
        np.testing.assert_array_equal(arrays["instances.0"][1, :3, :3], np.eye(3))
        attrs["_ID"] = 0
        with self.assertRaisesRegex(gltf.Broken, "same positive number"):
            gltf.read(json.dumps(doc).encode(), path)
        del attrs["_ID"]
        attrs["ROTATION"] = attrs["TRANSLATION"]
        with self.assertRaisesRegex(gltf.Broken, "unsupported format"):
            gltf.read(json.dumps(doc).encode(), path)

    def test_gltf_validates_each_table_once_per_file(self):
        from studio.gltf import File, Broken

        class Table(list):
            scans = 0

            def __iter__(self):
                self.scans += 1
                return super().__iter__()

        path = panel(self.folder)
        source = path.read_bytes()
        file = File(source, path)
        for key in ("accessors", "bufferViews"):
            table = file.root[key] = Table(file.root[key])
            for i in range(len(table)):
                self.assertIs(file.one(key, i), table[i])
            self.assertEqual(table.scans, 1)
            with self.assertRaises(Broken):
                file.one(key, len(table))
            # Even an unreferenced invalid entry in a second file must fail.
            damaged = json.loads(source)
            damaged[key].append(None)
            other = File(json.dumps(damaged).encode(), path)
            with self.assertRaises(Broken):
                other.one(key, 0)

    def test_tinted_materials_share_saved_maps_and_texture_budget(self):
        from studio import models, paint
        from ashen_core import Renderer
        path = panel(self.folder)
        doc = json.loads(path.read_text())
        part = doc["meshes"][0]["primitives"][0]
        material = doc["materials"][0]
        tint = dict(material["pbrMetallicRoughness"], baseColorFactor=[.25, .5, .75, 1])
        doc["materials"].append(dict(material, name="tinted", pbrMetallicRoughness=tint))
        doc["meshes"][0]["primitives"].append(dict(part, material=1))
        path.write_text(json.dumps(doc))
        name, saved = models.take_in(path)
        first, second = saved["paints"]
        self.assertNotEqual(first["numbers"], second["numbers"])
        self.assertEqual(first["pictures"], second["pictures"])
        self.assertEqual(len(list(models.folder(name).glob("paint-*.png"))), 4)
        # Exactly four RGBA maps fit. Counting both uses would halve resolution.
        with patch.object(paint, "ROOM", 4*16*8*4):
            made = models.load(name)
        a, b = [mesh.paint for mesh in made.meshes.values()]
        for x, y in zip(a.pictures, b.pictures):
            self.assertEqual(x.shape, (8, 16, 4))
            self.assertIs(x, y)
            self.assertFalse(x.flags.writeable)
        with Renderer(64, 36, 128, 1) as r:
            r._load_paints([a, b])
            self.assertEqual(len(r._pictures), 3)       # finish, relief and shading go up as one

    def test_legacy_map_copies_share_before_budgeting(self):
        from studio import paint
        # Older imports wrote a separate PNG per slot, even for equal pixels.
        a = np.arange(256, dtype='u1').reshape(8, 8, 4)
        b = a.copy()
        b[0, 0, 0] += 1
        first = paint.store(self.folder, 0, [a, a, None, None], np.zeros(16))
        second = paint.store(self.folder, 1, [a, b, None, a], np.zeros(16))
        # Equal file sizes alone cannot identify a texture.
        for path in self.folder.glob("paint-*.png"):
            data = b if path.name == second["pictures"][1] else a
            Image.fromarray(data).save(path, compress_level=0)
        self.assertEqual((self.folder/first["pictures"][1]).stat().st_size,
                         (self.folder/second["pictures"][1]).stat().st_size)
        with patch.object(paint, "ROOM", 3*a.nbytes), \
             patch.object(Image.Image, "convert", autospec=True, side_effect=Image.Image.convert) as converted:
            left, right = paint.restore(self.folder, [first, second], share=True)
        self.assertEqual(converted.call_count, 3)
        self.assertIs(left.pictures[0], right.pictures[0])
        self.assertIs(left.pictures[0], right.pictures[3])
        self.assertIsNot(left.pictures[0], left.pictures[1])
        np.testing.assert_array_equal(left.pictures[0], a)
        np.testing.assert_array_equal(left.pictures[1], a)
        np.testing.assert_array_equal(right.pictures[1], b)

    def test_texture_budget_reduces_before_retaining_arrays(self):
        from studio import paint
        rng = np.random.default_rng(42)
        # Equal areas with different odd dimensions, a thin strip and alpha.
        sizes = [(5, 9), (15, 3), (1, 11), (2, 2)]
        saved = [paint.store(self.folder, i, [rng.integers(256, size=(h, w, 4), dtype='u1'),
                                             None, None, None], np.zeros(16))
                 for i, (w, h) in enumerate(sizes)]
        for pixels in (100, 35, 10, 4):
            with patch.object(paint, "ROOM", 4*pixels):
                expected = paint.restore(self.folder, saved)
                # The old path rebuilt Pillow images from full-size arrays.
                with patch.object(Image, "fromarray", side_effect=AssertionError("late reduction")):
                    actual = paint.restore(self.folder, saved, share=True)
            for a, b in zip(actual, expected):
                np.testing.assert_array_equal(a.pictures[0], b.pictures[0])
                self.assertFalse(a.pictures[0].flags.writeable)
        with patch.object(paint, "ROOM", 12), self.assertRaisesRegex(ValueError, "one pixel"):
            paint.restore(self.folder, saved, share=True)

    def test_texture_workers_allow_room_for_decode_copies(self):
        from studio import paint
        Image.new("RGBA", (8, 4)).save(self.folder/"large.png")
        Image.new("RGBA", (2, 2)).save(self.folder/"small.png")
        jobs = [("small.png", True), ("large.png", False)]
        for room, limit in ((128, 1), (1024, 2), (8192, 16)):
            with patch.object(paint, "ROOM", room):
                _, most = paint._map_plan(self.folder, jobs)
                self.assertEqual(most, limit)

    def test_packed_map_identity_and_color_spaces(self):
        from studio import paint
        shared = {}
        rgb = np.arange(48, dtype="u1").reshape(2, 6, 4)[:, :, :3]
        other = rgb.copy()
        other[0, 0, 0] += 1
        maps = [rgb, rgb.copy(), other, rgb.reshape(3, 4, 3)]
        saved = paint.store(self.folder, 0, maps, np.zeros(16), shared=shared)
        base, finish, normal, glow = saved["pictures"]
        self.assertEqual(base, finish)
        self.assertEqual(len({base, normal, glow}), 3)
        restored = paint.restore(self.folder, [saved], share=True)[0].pictures
        self.assertIsNot(restored[0], restored[1])
        for expected, actual in zip(maps, restored):
            np.testing.assert_array_equal(actual[:, :, :3], expected)
        # A renderer allocating every slot must still budget each separately.
        with patch.object(paint, "ROOM", 4*2*6*4):
            first, second = paint.restore(self.folder, [saved, saved])
            self.assertIsNot(first.pictures[0], second.pictures[0])
            self.assertEqual(first.pictures[0].shape, (1, 3, 4))

    def test_vertex_color_lookup_visits_meshes_once(self):
        from studio import gltf

        class Meshes(list):
            scans = 0

            def __iter__(self):
                self.scans += 1
                return super().__iter__()

        path = panel(self.folder)
        doc = json.loads(path.read_text())
        # The fixture's VEC4 weights have zero alpha when read as colors.
        colors = doc["meshes"][0]["primitives"][0]["attributes"]["WEIGHTS_0"]
        colored = dict(attributes={"COLOR_0": colors})
        doc["meshes"] = [dict(primitives=[dict(material=0, attributes={}), dict(colored, material=1)]),
                         dict(primitives=[colored, dict(colored, material=0)])]
        doc["materials"] = [dict(alphaMode="MASK"), dict(alphaMode="BLEND"), dict(alphaMode="MASK")]
        file = gltf.File(json.dumps(doc).encode(), path)
        meshes = file.root["meshes"] = Meshes(file.root["meshes"])
        self.assertEqual([gltf.look(file, k, None)["least"] for k in range(3)], [1, 2, 0])
        np.testing.assert_array_equal(gltf.look(file, None, None)["color"], np.ones(3))
        self.assertEqual(meshes.scans, 2)  # one validation and one color index

    def test_plain_and_single_map_materials_need_no_loader_threads(self):
        from studio import gltf, paint, threads
        path = panel(self.folder)
        file = gltf.File(path.read_bytes(), path)
        plain = paint.gather(None, gltf.look(file, None, None), None, True, {})
        with patch.object(threads, "ThreadPoolExecutor", side_effect=AssertionError("unexpected pool")):
            pictures, numbers = paint.pack(plain)
            self.assertEqual(pictures, [None]*4)
            plain["pictures"]["base"] = (self.folder/"base.png", "base.png")
            pictures, tinted = paint.pack(plain)
            self.assertEqual(pictures[0].shape, (8, 16, 3))
            self.assertEqual(pictures[1:], [None]*3)
            self.assertEqual(numbers, tinted)

    def test_gltf_distinct_wrapping_on_shared_images(self):
        from ashen_core import Renderer
        from ashen_core.renderer import _palette
        from studio import models
        path = panel(self.folder)
        doc = json.loads(path.read_text())
        doc["samplers"] = [dict(wrapS=33071), dict(wrapT=33648), dict(wrapS=33648, wrapT=33071)]
        for i in range(3):
            doc["textures"][i]["sampler"] = i
        doc["textures"].append(dict(source=0))
        material = doc["materials"][0]
        other = dict(material["pbrMetallicRoughness"], baseColorTexture=dict(index=4))
        doc["materials"].append(dict(material, name="tile", pbrMetallicRoughness=other))
        parts = doc["meshes"][0]["primitives"]
        parts.append(dict(parts[0], material=1))
        path.write_text(json.dumps(doc))
        name, _ = models.take_in(path)
        a, b = [mesh.paint for mesh in models.load(name).meshes.values()]
        self.assertEqual(tuple(s[:2] for s in a.samplers), ((33071,10497), (10497,33648), (33648,33071), (10497,10497)))
        self.assertEqual(b.samplers[0][:2], (10497,10497))
        self.assertIs(a.pictures[0], b.pictures[0])
        self.assertFalse(_palette([a, b], 128))
        with Renderer(64,36,128,1) as r:
            r._load_paints([a, b])
            self.assertEqual(len(r._pictures), 3)
            self.assertEqual(len(r._samplers), 1)
            self.assertFalse(r._paints[id(a)][0].repeat_x)
            self.assertTrue(r._paints[id(b)][0].repeat_x)

    def test_gltf_mask_combines_opacity_before_cutoff(self):
        from ashen_core import Renderer
        from studio import models
        from studio.scene import Shot

        def shot(index, cutoff, opacity, vertex, alpha):
            folder = self.folder/str(index)
            folder.mkdir()
            # A vertex gradient with a midpoint cutoff should match a
            # half-panel texture even at multisampled repeating edges.
            path = panel(folder, [0,1,1,0] if vertex is None else [vertex/255]*4)
            doc = json.loads(path.read_text())
            material = doc["materials"][0]
            material.update(alphaMode="MASK", alphaCutoff=cutoff)
            material["pbrMetallicRoughness"]["baseColorFactor"] = [1,1,1,opacity]
            doc["samplers"] = [dict(minFilter=9728, magFilter=9728)]
            doc["textures"][0]["sampler"] = 0
            pixels = np.full((8,16,4), [232,88,42,255], "u1")
            pixels[:,:8,3], pixels[:,8:,3] = alpha
            Image.fromarray(pixels).save(folder/"base.png")
            path.write_text(json.dumps(doc))
            name, _ = models.take_in(path)
            paint = next(iter(models.load(name).meshes.values())).paint
            self.assertEqual(paint.veil, 1)
            self.assertEqual(paint.cutoff, cutoff)
            data = models.stage(name, ([-1,-.1,0],[2,.1,2]), {"clip":"slide"})
            data["light"].update(direction=[-.8,-.3,.7], power=3)
            return Shot(data)

        # A hard right half, a full panel and an empty one. Compare the
        # floor shadow as well as the surface against binary reference masks.
        # A shared diagonal must neither open at equality nor leave a line
        # just below the cutoff, even at partially covered MSAA pixels.
        cases = [(.3,1,102,(128,255)), (.5,.5,255,(254,255)), (.999,1,255,(253,255)),
                 (0,0,0,(0,0)), (1.01,1,255,(255,255)), (.999,1,254,(255,255)),
                 (.3,.6,None,(255,255)), (.4,1,102,(0,255)), (.5,.49999,255,(254,255))]
        references = [shot(i,.5,1,255,alpha) for i,alpha in enumerate(((0,255),(255,255),(0,0)))]
        trials = [shot(i+3,*params) for i,params in enumerate(cases)]
        with Renderer(192,108,256,4,subframes=2) as r:
            expected = [r.render(*s.frame(.35)) for s in references]
            self.assertGreater(np.count_nonzero(expected[0] != expected[1]), 1000)
            self.assertGreater(np.count_nonzero(expected[0] != expected[2]), 1000)
            for i, (s, k) in enumerate(zip(trials, (0,0,0,1,2,2,0,0,2), strict=True)):
                with self.subTest(case=cases[i]):
                    actual = r.render(*s.frame(.35))
                    if cases[i][2] is None:
                        # Nearest texture addressing and an interpolated gradient
                        # can disagree at a single boundary sample on llvmpipe.
                        self.assertLessEqual(np.count_nonzero((actual != expected[k]).any(2)), 1)
                    else:
                        np.testing.assert_array_equal(actual, expected[k])

    def test_gltf_blend_coverage_uses_alpha_only(self):
        from ashen_core import Renderer
        from studio import models
        from studio.direct import Stage

        def coverage(tag, factor=1, vertex=255, texture=255, rough=1, heading=0, glass=False):
            folder = self.folder/tag
            folder.mkdir()
            path = panel(folder, [vertex/255]*4)
            doc = json.loads(path.read_text())
            material = dict(alphaMode="BLEND", pbrMetallicRoughness=dict(
                baseColorFactor=[1,0,0,factor], roughnessFactor=rough, baseColorTexture=dict(index=0)))
            if glass:
                material["extensions"] = {"KHR_materials_transmission": {"transmissionFactor": .6}}
            doc["materials"] = [material]
            Image.fromarray(np.full((8,16,4), [255,255,255,texture], "u1")).save(folder/"base.png")
            path.write_text(json.dumps(doc))
            name, _ = models.take_in(path)
            s = Stage(0,1)
            s.camera((0,-4,1), (0,0,1), 42)
            s.model(name, heading=heading, clip="none")
            r.render(s.scene, s.view)
            # Depth isolates coverage from the lighting change due to roughness.
            return np.frombuffer(r.depth.read(), "f4") < 1

        with Renderer(320,180,128,1,subframes=4) as r:
            opaque = coverage("opaque")
            for label, vertex, texture, factor in (("vertex",254,255,1), ("texture",255,251,1), ("both",253,251,.75)):
                with self.subTest(source=label):
                    actual = coverage(label, factor, vertex, texture)
                    expected = coverage(label+"-ref", factor*vertex*texture/255**2)
                    self.assertLess(expected.sum(), opaque.sum())
                    np.testing.assert_array_equal(actual, expected)
            matte = coverage("matte", .5, heading=82)
            smooth = coverage("smooth", .5, rough=.03, heading=82)
            np.testing.assert_array_equal(smooth, matte)
            glass = coverage("glass", rough=.03, heading=82, glass=True)
            self.assertGreater(glass.sum(), 1.2*matte.sum())

    def test_stacked_blend_panels_have_independent_coverage(self):
        from ashen_core import Renderer
        from studio import models
        from studio.direct import Stage

        def sheet(tag, rgb, alpha):
            folder = self.folder/tag
            folder.mkdir()
            path = panel(folder)
            doc = json.loads(path.read_text())
            doc["materials"] = [dict(name=tag, extensions={"KHR_materials_unlit": {}}, alphaMode="BLEND",
                                     pbrMetallicRoughness=dict(baseColorFactor=[*rgb, alpha]))]
            path.write_text(json.dumps(doc))
            return models.take_in(path)[0]

        red = sheet("red", [1,0,0], .5)
        green = sheet("green", [0,1,0], .5)
        opaque = sheet("opaque", [0,1,0], 1)
        black = sheet("black", [0,0,0], 1)

        def measure(layers):
            s = Stage(0, 1)
            s.light(direction=(0,-1,.05), softness=0)
            s.camera((0,-4,1), (0,0,1), 42)
            for i, name in enumerate([*layers, black]):
                s.model(name, (0,i*.06,0), clip="none", shadow=name != black)
            r.render(s.scene, s.view)
            # Average linear green on the panel interior and count covered
            # texels on the first sun map, relative to an opaque panel.
            rgb = np.frombuffer(r.mean_target.read(components=3, dtype="f4"), "f4").reshape(90,160,3)
            depth = np.frombuffer(r.shadow.read(), "f4").reshape(r.shadow.size[::-1])
            return np.array([rgb[28:62,63:97,1].mean(), np.count_nonzero(depth[:128,:128] < 1)])

        for samples in (1, 4):
            with self.subTest(samples=samples), Renderer(160,90,128,samples,subframes=8) as r:
                full = measure([opaque])
                for n in (1, 2, 3):
                    # Each red layer halves the remaining green light.
                    actual = measure([red]*(n-1) + [green])/full
                    np.testing.assert_allclose(actual, [2.**-n, 1-2.**-n], atol=.035)

    def test_gltf_unlit_keeps_color_and_coverage(self):
        from ashen_core import Renderer
        from studio import models
        from studio.scene import Shot
        path = panel(self.folder)
        doc = json.loads(path.read_text())
        doc["extensionsUsed"] = doc["extensionsRequired"] = ["KHR_materials_unlit"]
        material = doc["materials"][0]
        material.update(extensions={"KHR_materials_unlit": {}}, alphaMode="MASK")
        material["pbrMetallicRoughness"]["baseColorFactor"] = [.45,.74,.92,1.]
        # PBR fallback pictures should neither be opened nor reported missing.
        (self.folder/"normal.png").unlink()
        with Image.open(self.folder/"base.png") as image:
            pixels = image.convert("RGBA")
        pixels.paste((0,0,0,0), (2,2,7,5))
        pixels.save(self.folder/"base.png")
        path.write_text(json.dumps(doc))
        name, saved = models.take_in(path)
        self.assertFalse(saved["meta"]["lost"])
        self.assertNotIn("lit like everything else", str(saved["meta"]["notes"]))
        paint = next(iter(models.load(name).meshes.values())).paint
        self.assertTrue(paint.unlit)
        self.assertEqual(paint.veil, 1)
        self.assertEqual(paint.pictures[1:], [None]*3)
        shots = []
        for direction, power, ambient in (([0,-1,.4],4,.9), ([0,1,.1],.1,.01)):
            data = models.stage(name, ([-1,-.1,0],[2,.1,2]), {"clip":"slide"})
            data["light"].update(direction=direction, power=power, ambient=ambient)
            shots.append(Shot(data))
        for lighting in ("raster", "gi"):
            with Renderer(320,180,128,1,subframes=2,lighting=lighting,gi_samples=1) as r:
                bright, dark = [r.render(*shot.frame(.35)) for shot in shots]
                # The color stays put, while the floor visible in the hole changes.
                np.testing.assert_array_equal(bright[80:100,165:188], dark[80:100,165:188])
                self.assertGreater(int(dark[90,175,2]), int(dark[90,175,0])+60)
                self.assertGreater(int(bright[83,123,0]), int(dark[83,123,0])+50)

    def test_unlit_and_lit_maps_keep_separate_draws(self):
        from ashen_core.renderer import _palette
        from studio import models
        from studio.paint import Paint
        name, _ = models.take_in(panel(self.folder))
        a = next(iter(models.load(name).meshes.values())).paint
        b = Paint(a.pictures, a.numbers, unlit=True)
        c = Paint(a.pictures, a.numbers, unlit=True)
        palette = _palette([a,b,c], 128)
        self.assertNotIn(id(a), palette)
        self.assertEqual(palette[id(b)][1], palette[id(c)][1])

    def test_gltf_filters_on_shared_pixels(self):
        from ashen_core import Renderer
        from ashen_core.renderer import _palette
        from studio import models
        path = panel(self.folder)
        doc = json.loads(path.read_text())
        doc["samplers"] = [dict(minFilter=9728, magFilter=9728), dict(minFilter=9986),
                           dict(magFilter=9728), dict(minFilter=7777, magFilter=9985)]
        for i, texture in enumerate(doc["textures"]):
            texture["sampler"] = i
        doc["textures"].append(dict(source=0, sampler=1))
        material = doc["materials"][0]
        other = dict(material["pbrMetallicRoughness"], baseColorTexture=dict(index=4))
        doc["materials"].append(dict(material, name="smooth", pbrMetallicRoughness=other))
        parts = doc["meshes"][0]["primitives"]
        parts.append(dict(parts[0], material=1))
        path.write_text(json.dumps(doc))
        name, _ = models.take_in(path)
        a, b = [mesh.paint for mesh in models.load(name).meshes.values()]
        self.assertIs(a.pictures[0], b.pictures[0])
        self.assertFalse(_palette([a, b], 128))
        with Renderer(64,36,128,1) as r:
            r._load_paints([a, b])
            self.assertEqual(len(r._pictures), 3)
            self.assertEqual(len(r._samplers), 1)
            self.assertEqual([t.filter for t in r._paints[id(a)]],
                             [(9728,9728), (9986,9729), (9987,9729)])
            self.assertEqual(r._paints[id(b)][0].filter, (9986,9729))
            self.assertEqual(r.ctx.error, "GL_NO_ERROR")

    def test_base_and_glow_can_sample_shared_pixels_differently(self):
        from ashen_core import Renderer
        from studio import models
        from studio.paint import Paint, DEFAULT_SAMPLER
        from studio.scene import Shot
        name, _ = models.take_in(panel(self.folder))
        shot = Shot(models.stage(name, ([-1,-.1,0],[2,.1,2]), {"clip":"none"}))
        mesh = next(iter(models.load(name).meshes.values()))
        pixels = mesh.paint.pictures[0]
        separate = pixels.copy()
        separate.flags.writeable = False
        nearest = (33648, 33071, 9728, 9728)
        smooth = (10497, 10497, 9987, 9729)

        def draw(glow, base_filter):
            paint = Paint([pixels, None, None, glow], mesh.paint.numbers,
                          [base_filter, DEFAULT_SAMPLER, DEFAULT_SAMPLER, smooth])
            with patch.object(mesh, "paint", paint):
                return r.render(*shot.frame(0))

        with Renderer(192,108,128,1) as r:
            reference = draw(separate, nearest)
            self.assertEqual(len(r._pictures), 2)
            shared = draw(pixels, nearest)
            self.assertEqual(len(r._pictures), 1)
            self.assertEqual(len(r._samplers), 1)
            np.testing.assert_array_equal(shared, reference)
            # Both slots can switch to the same smooth sampler.
            smooth_frame = draw(pixels, smooth)
            self.assertEqual(len(r._samplers), 1)
            self.assertGreater(np.count_nonzero(smooth_frame != shared), 50)
            np.testing.assert_array_equal(draw(pixels, nearest), reference)
            self.assertEqual(r.ctx.error, "GL_NO_ERROR")
        self.assertFalse(r._samplers)
        self.assertFalse(r._pictures)

    def test_reordered_samplers_extend_one_upload(self):
        from ashen_core import Renderer
        from studio.paint import Paint
        pixels = np.arange(16*16*4, dtype="u1").reshape(16, 16, 4)
        pixels.flags.writeable = False

        def paint(minimum):
            return Paint([pixels, None, None, None], np.ones(16), [(10497, 10497, minimum, 9728)])

        nearest, mip = paint(9728), paint(9987)
        with Renderer(64,36,128,1) as r, patch.object(r, "_picture", wraps=r._picture) as upload:
            r._load_paints([nearest])
            texture = r._paints[id(nearest)][0]
            with patch.object(texture, "build_mipmaps", wraps=texture.build_mipmaps) as build:
                r._load_paints([mip, nearest])
                sampler = r._paints[id(mip)][0]
                self.assertIs(sampler.texture, texture)
                self.assertEqual(sampler.filter, (9987, 9728))
                self.assertEqual(texture.filter, (9728, 9728))
                r._load_paints([nearest, mip])
                self.assertIs(r._paints[id(mip)][0], sampler)
                r._load_paints([nearest])
                self.assertFalse(r._samplers)
                r._load_paints([mip])
                self.assertIs(r._paints[id(mip)][0].texture, texture)
                self.assertEqual(build.call_count, 1)
            self.assertEqual(upload.call_count, 1)
            self.assertEqual(r.ctx.error, "GL_NO_ERROR")

    def test_smaller_copies_keep_dark_tones(self):
        """The copies NVIDIA makes of an sRGB picture turned 4 of 255 into 2, then into 0."""
        from ashen_core import Renderer
        w = 13                                        # odd on the way down as well
        pixels = np.repeat(np.repeat(np.arange(24, dtype="u1"), w)[None, :, None], 50, 0).repeat(4, 2)
        light = lambda c: np.where(c <= .04045, c/12.92, ((c+.055)/1.055)**2.4)
        with Renderer(64, 36, 128, 1) as r:
            texture = r._picture(pixels, True, (10497, 10497, 9987, 9729))
            self.assertEqual(texture.filter, (9987, 9729))
            x, y = texture.size
            for level in range(max(x, y).bit_length()):
                copy = np.frombuffer(texture.read(level=level, alignment=1), "u1").reshape(y, x, 4)
                if level < 3:                         # a column still holds one tone in its middle
                    middle = ((np.arange(24)+.5)*x/24).astype(int)
                    np.testing.assert_array_equal(copy[:, middle, 0], np.broadcast_to(np.arange(24), (y, 24)))
                np.testing.assert_allclose(light(copy[..., :3]/255).mean(), light(pixels[..., :3]/255).mean(), atol=light(1/255))
                x, y = max(1, x//2), max(1, y//2)
            texture.release()
            self.assertEqual(r.ctx.error, "GL_NO_ERROR")

    def test_gltf_nearest_keeps_pixel_edges(self):
        from ashen_core import Renderer
        from studio import models
        from studio.scene import Shot
        shots = []
        for mode in (9728, 9729):
            folder = self.folder/str(mode)
            folder.mkdir()
            path = panel(folder)
            doc = json.loads(path.read_text())
            doc["textures"][0]["sampler"] = 0
            doc["samplers"] = [dict(magFilter=mode)]
            path.write_text(json.dumps(doc))
            name, _ = models.take_in(path)
            shots.append(Shot(models.stage(name, ([-1,-.1,0],[2,.1,2]), {"clip":"slide"})))
        with Renderer(192,108,128,1) as r:
            nearest, linear = [r.render(*shot.frame(.35)) for shot in shots]
            self.assertGreater(np.count_nonzero(np.abs(nearest.astype(int)-linear) > 20), 50)

    def test_gltf_mirror_and_clamp_match_padded_image(self):
        from ashen_core import Renderer
        from studio import models
        from studio.scene import Shot
        shots = []
        for baked in (True, False):
            folder = self.folder/str(int(baked))
            folder.mkdir()
            path = panel(folder)
            doc = json.loads(path.read_text())
            material = doc["materials"][0]
            del material["emissiveTexture"], material["emissiveFactor"]
            pixels = np.zeros((64,64,3), "u1")
            pixels[:32,:32], pixels[:32,32:] = [245,12,16], [30,200,20]
            pixels[32:,:32], pixels[32:,32:] = [24,28,225], [242,214,50]
            pixels[12:24,12:48] = [90,40,140]
            raw = bytearray((folder/"panel.bin").read_bytes())
            uv = np.ndarray((4,2), "<f4", raw, offset=doc["bufferViews"][2]["byteOffset"])
            uv[:] = uv*2.5-.75
            if baked:
                pixels = np.pad(pixels, ((96,96),(0,0),(0,0)), mode="edge")
                pixels = np.pad(pixels, ((0,0),(96,96),(0,0)), mode="symmetric")
                uv[:] = (uv+1.5)/4
            else:
                doc["textures"][0]["sampler"] = 0
                doc["samplers"] = [dict(wrapS=33648, wrapT=33071)]
            (folder/"panel.bin").write_bytes(raw)
            Image.fromarray(pixels).save(folder/"base.png")
            path.write_text(json.dumps(doc))
            name, _ = models.take_in(path)
            shots.append(Shot(models.stage(name, ([-1,-.1,0],[2,.1,2]), {"clip":"slide"})))
        with Renderer(320,180,256,1) as r:
            reference, actual = [r.render(*shot.frame(.35)) for shot in shots]
            self.assertEqual(r.ctx.error, "GL_NO_ERROR")
            self.assertLess(np.abs(actual.astype(int)-reference).mean(), .1)

    def test_gltf_texture_rotation_and_reimport(self):
        from studio import models
        path = panel(self.folder)
        doc = json.loads(path.read_text())
        mat = doc["materials"][0]
        pbr = mat["pbrMetallicRoughness"]
        doc["extensionsUsed"] = ["KHR_texture_transform"]
        # In glTF's top-down UVs a positive quarter turn maps (u, v)
        # to (v, -u) after scaling. See KhronosGroup/glTF issue 1563.
        transform = dict(rotation=np.pi/2, scale=[.5, .25], offset=[.125, .75])
        for info in (pbr["baseColorTexture"], pbr["metallicRoughnessTexture"],
                     mat["normalTexture"], mat["emissiveTexture"]):
            info["extensions"] = {"KHR_texture_transform": transform}
        path.write_text(json.dumps(doc))
        name, saved = models.take_in(path)
        mesh = next(iter(models.load(name).meshes.values()))
        np.testing.assert_allclose(mesh.wrap[:, :2], [[.375,.75], [.375,.25], [.125,.25], [.125,.75]], atol=1e-6)
        # A source reimport must refresh UVs saved by the old reader once.
        saved["source"]["reader"] = 7
        (models.folder(name)/"model.json").write_text(json.dumps(saved))
        with patch.object(models.model_, "read", wraps=models.model_.read) as read:
            models.take_in(path)
            models.take_in(path)
            self.assertEqual(read.call_count, 1)

    def test_independent_glow_transform_and_palette(self):
        from ashen_core import Renderer
        from ashen_core.renderer import _palette
        from studio import models
        from studio.scene import Shot
        shots = []
        for mode in ("plain", "transform", "baked"):
            folder = self.folder/mode
            folder.mkdir()
            path = panel(folder)
            doc = json.loads(path.read_text())
            material = doc["materials"][0]
            material["pbrMetallicRoughness"]["baseColorFactor"] = [.05, .05, .05, 1]
            colors = np.zeros((16, 16, 3), "u1")
            colors[:8] = [230, 25, 10]
            colors[8:] = [10, 80, 230]
            if mode == "transform":
                doc["extensionsUsed"] = ["KHR_texture_transform"]
                material["emissiveTexture"]["extensions"] = {
                    "KHR_texture_transform": dict(rotation=np.pi/2, offset=[0, 1])}
            elif mode == "baked":
                colors = np.rot90(colors, -1)
            Image.fromarray(colors).save(folder/"glow.png")
            path.write_text(json.dumps(doc))
            name, saved = models.take_in(path)
            shots.append(Shot(models.stage(name, ([-1,-.1,0],[2,.1,2]), {"clip":"slide"})))
            if mode == "transform":
                from copy import copy
                paint = next(iter(models.load(name).meshes.values())).paint
                other = copy(paint)
                other.uv_rows = paint.uv_rows[:2]*4
                self.assertFalse(_palette([paint, other], 128))
                self.assertIsNotNone(paint.pictures[3])
                np.testing.assert_allclose(paint.uv_rows[6:], [[0,1,0],[-1,0,1]], atol=1e-6)
        with Renderer(192,108,128,1) as r:
            plain, actual, expected = [r.render(*shot.frame(.35)) for shot in shots]
            self.assertGreater(np.count_nonzero(actual != plain), 100)
            self.assertLess(np.abs(actual.astype(int)-expected).mean(), .1)

    def test_independent_uv_sets_survive_pose_and_static_join(self):
        from studio import models, model
        from studio.scene import Shot
        from ashen_core import Renderer
        shots = []
        for mode in ("baked", "skinned", "flat", "joined"):
            folder = self.folder/mode
            folder.mkdir()
            path = panel(folder)
            doc = json.loads(path.read_text())
            part = doc["meshes"][0]["primitives"][0]
            attrs = part["attributes"]
            if mode == "baked":
                with Image.open(folder/"glow.png") as im:
                    im.transpose(Image.Transpose.FLIP_LEFT_RIGHT).save(folder/"glow.png")
            else:
                # A separate set overrides the texture info's default set.
                coords = np.array([[1,1],[0,1],[0,0],[1,0]], "<f4")
                with (folder/"panel.bin").open("ab") as raw:
                    doc["bufferViews"].append(dict(buffer=0, byteOffset=raw.tell(), byteLength=coords.nbytes))
                    raw.write(coords.tobytes())
                    doc["buffers"][0]["byteLength"] = raw.tell()
                attrs["TEXCOORD_7"] = len(doc["accessors"])
                doc["accessors"].append(dict(bufferView=len(doc["bufferViews"])-1, count=4, type="VEC2", componentType=5126))
                doc["extensionsUsed"] = ["KHR_texture_transform"]
                doc["materials"][0]["emissiveTexture"]["extensions"] = {"KHR_texture_transform": {"texCoord": 7}}
            if mode == "flat":
                del attrs["NORMAL"]
            if mode == "joined":
                del doc["nodes"][0]["skin"], doc["skins"], doc["animations"]
                doc["meshes"][0]["primitives"].append(part)
            path.write_text(json.dumps(doc))
            with patch.object(model, "MANY", 1):
                name, _ = models.take_in(path)
            made = models.load(name)
            mesh = next(iter(made.meshes.values()))
            if mode == "baked":
                self.assertIsNone(mesh.map_uv)
            else:
                self.assertEqual(mesh.map_uv.shape, (8 if mode == "joined" else 4, 3, 2))
                np.testing.assert_array_equal(mesh.map_uv[:, 2, 0], 1-mesh.wrap[:, 0])
            if mode != "joined":
                shots.append(Shot(models.stage(name, ([-1,-.1,0],[2,.1,2]), {"clip":"slide"})))
        with Renderer(192,108,128,1) as r:
            expected, skinned, flat, again = [r.render(*shot.frame(.35)) for shot in shots + shots[:1]]
            self.assertEqual(r.ctx.error, "GL_NO_ERROR")
            np.testing.assert_array_equal(expected, again)
            for actual in (skinned, flat):
                self.assertLess(np.abs(actual.astype(int)-expected).mean(), .1)

    def test_chosen_picture_keeps_the_place_of_the_one_it_replaces(self):
        from studio import models
        path = panel(self.folder)
        doc = json.loads(path.read_text())
        doc["extensionsUsed"] = ["KHR_texture_transform"]
        material = doc["materials"][0]
        way = {"KHR_texture_transform": dict(rotation=np.pi/2, offset=[0, 1])}
        material["pbrMetallicRoughness"]["baseColorTexture"]["extensions"] = way
        path.write_text(json.dumps(doc))
        _, saved = models.take_in(path)
        rows = saved["paints"][0]["uv_rows"]
        self.assertFalse(np.allclose(rows[:2], [[1, 0, 0], [0, 1, 0]]))
        Image.new("RGB", (4, 4), "red").save(self.folder/"mine.png")
        mine = str(self.folder/"mine.png")
        _, saved = models.take_in(path, {"materials": {material["name"]: {"base": mine}}})
        np.testing.assert_allclose(saved["paints"][0]["uv_rows"], rows)
        # Finish and occlusion do not take each other's wrapping.
        both = json.loads(path.read_text())
        both["samplers"] = [dict(wrapS=33071), dict(wrapS=33648)]
        both["textures"][1]["sampler"] = 0
        both["textures"].append(dict(source=1, sampler=1))
        both["materials"][0]["occlusionTexture"] = dict(index=len(both["textures"])-1)
        path.write_text(json.dumps(both))
        for use, wraps in (("packed", [10497, 33648]), ("ao", [33071, 10497])):
            _, saved = models.take_in(path, {"materials": {material["name"]: {use: mine}}}, name=f"own-{use}")
            self.assertEqual([saved["paints"][0]["samplers"][k][0] for k in (1, 4)], wraps)
        # A finish the file never had lies with the first map.
        del material["pbrMetallicRoughness"]["metallicRoughnessTexture"]
        path.write_text(json.dumps(doc))
        _, saved = models.take_in(path, {"materials": {material["name"]: {"base": None, "rough": mine}}})
        np.testing.assert_allclose(saved["paints"][0]["uv_rows"][2:4], rows[:2])

    def test_missing_uv_set_does_not_discard_transformed_occlusion(self):
        from studio import models
        path = panel(self.folder)
        doc = json.loads(path.read_text())
        material = doc["materials"][0]
        material["normalTexture"]["texCoord"] = 1
        material["occlusionTexture"] = dict(index=1, extensions={"KHR_texture_transform": {"scale": [2, 2]}})
        path.write_text(json.dumps(doc))
        _, saved = models.take_in(path)
        self.assertIsNone(saved["paints"][0]["pictures"][2])
        notes = " ".join(saved["meta"]["notes"])
        self.assertIn("bump picture", notes)
        self.assertNotIn("shading picture", notes)
        self.assertEqual(saved["paints"][0]["uv_rows"][8:], [(2,0,0), (0,2,0)])

    def test_packed_occlusion_uses_its_own_coordinates(self):
        from ashen_core import Renderer
        from studio import models
        from studio.scene import Shot
        shots = []
        for mode in ("baked", "mirror", "second", "missing"):
            folder = self.folder/mode
            folder.mkdir()
            path = panel(folder)
            doc = json.loads(path.read_text())
            material = doc["materials"][0]
            info = dict(index=1, strength=.85)
            if mode != "missing":
                material["occlusionTexture"] = info
            if mode == "mirror":
                doc["extensionsUsed"] = ["KHR_texture_transform"]
                info["extensions"] = {"KHR_texture_transform": dict(scale=[-1,1], offset=[1,0])}
            if mode == "second":
                info["texCoord"] = 2
                coords = np.array([[1,1],[0,1],[0,0],[1,0]], "<f4")
                with (folder/"panel.bin").open("ab") as raw:
                    doc["bufferViews"].append(dict(buffer=0, byteOffset=raw.tell(), byteLength=coords.nbytes))
                    raw.write(coords.tobytes())
                    doc["buffers"][0]["byteLength"] = raw.tell()
                doc["meshes"][0]["primitives"][0]["attributes"]["TEXCOORD_2"] = len(doc["accessors"])
                doc["accessors"].append(dict(bufferView=len(doc["bufferViews"])-1, count=4, type="VEC2", componentType=5126))
            data = np.empty((16,16,3), "u1")
            data[:, :8], data[:, 8:] = [0,50,220], [255,185,25]
            if mode == "baked":
                data[:,:,0] = data[:,::-1,0].copy()
            Image.fromarray(data).save(folder/"finish.png")
            path.write_text(json.dumps(doc))
            name, _ = models.take_in(path)
            shots.append(Shot(models.stage(name, ([-1,-.1,0],[2,.1,2]), {"clip":"slide"})))
        with Renderer(192,108,128,1) as r:
            baked, mirror, second, missing, again = [r.render(*shot.frame(.35)).astype(int) for shot in shots + shots[:1]]
            self.assertEqual(r.ctx.error, "GL_NO_ERROR")
            self.assertGreater(np.count_nonzero(abs(baked-missing) > 1), 100)
            np.testing.assert_array_equal(baked, again)
            for actual in (mirror, second):
                self.assertLess(np.abs(actual-baked).mean(), .1)

    def test_occlusion_sampler_and_resolution(self):
        from ashen_core import Renderer
        from studio import models, paint
        from studio.scene import Shot
        shots, paints = [], []
        for mode in ("reference", "shared", "small"):
            folder = self.folder/mode
            folder.mkdir()
            path = panel(folder)
            doc = json.loads(path.read_text())
            doc["samplers"] = [dict(wrapS=33071, minFilter=9728, magFilter=9728), dict(magFilter=9729)]
            doc["textures"][1]["sampler"] = 0 if mode == "reference" else 1
            doc["textures"].append(dict(source=4 if mode == "small" else 1, sampler=0))
            doc["materials"][0]["occlusionTexture"] = dict(index=4, extensions={
                "KHR_texture_transform": {"scale": [3,1], "offset": [-1,0]}})
            doc["extensionsUsed"] = ["KHR_texture_transform"]
            data = np.full((8,16,3), [255,140,175], "u1")
            data[:, :8, 0] = 0
            if mode == "small":
                doc["images"].append(dict(uri="ao.png"))
                Image.fromarray(data[::2, ::2, 0]).save(folder/"ao.png")
                data[:,:,0] = 255
            Image.fromarray(data).save(folder/"finish.png")
            path.write_text(json.dumps(doc))
            name, saved = models.take_in(path)
            self.assertFalse(any("filtering" in note for note in saved["meta"]["notes"]))
            paints.append(next(iter(models.load(name).meshes.values())).paint)
            shots.append(Shot(models.stage(name, ([-1,-.1,0],[2,.1,2]), {"clip":"slide"})))
            legacy = paint.restore(models.HOME/name, saved["paints"])[0]
            self.assertEqual(len(legacy.pictures), 4)
        self.assertEqual(len(paints[0].pictures), 4)
        self.assertIs(paints[1].pictures[1], paints[1].pictures[4])
        self.assertEqual(paints[2].pictures[4].shape[:2], (4,8))
        with Renderer(192,108,128,1) as r:
            r._load_paints([paints[1]])
            self.assertEqual(len(r._pictures), 3)       # finish, relief and shading go up as one
            self.assertFalse(r._samplers)               # each layer keeps its own edges in the shader
            frames = [r.render(*s.frame(.35)).astype(int) for s in shots + shots[:1]]
            self.assertEqual(r.ctx.error, "GL_NO_ERROR")
            for frame in frames[1:]:
                self.assertLess(abs(frame-frames[0]).mean(), 1)       # joined pictures share one filter, so a hard edge may be soft

    def test_textured_joint_clip(self):
        from ashen_core import Renderer
        from studio import models
        from studio.scene import Shot
        name, saved = models.take_in(panel(self.folder))
        self.assertEqual(len(saved["meta"]["bones"]), 1)
        made = models.load(name)
        self.assertTrue(all(p is not None for p in next(iter(made.meshes.values())).paint.pictures))
        shot = Shot(models.stage(name, ([-1,-.1,0],[2,.1,2]), {"clip":"slide"}))
        with Renderer(160,90,128,1) as renderer:
            centers = []
            for at in (0, .75, 0):
                scene, camera = shot.frame(at)
                frame = renderer.render(scene, camera).astype(int)
                red = np.where(frame[:,:,0]-frame[:,:,2] > 80)[1]
                blue = np.where(frame[:,:,2]-frame[:,:,0] > 80)[1]
                self.assertGreater(min(len(red), len(blue)), 100)
                self.assertLess(red.mean(), blue.mean())
                centers.append(red.mean())
        self.assertGreater(centers[1] - centers[0], 10)
        self.assertEqual(centers[0], centers[2])

    def test_secondary_parts_reuse_model_placement(self):
        from ashen_core import Scene
        from studio import models
        from studio.scene import Shot, Surface
        path = panel(self.folder)
        doc = json.loads(path.read_text())
        del doc["skins"]
        doc["nodes"] = [dict(mesh=0, translation=[i,0,0]) for i in range(4)]
        doc["scenes"][0]["nodes"] = list(range(4))
        path.write_text(json.dumps(doc))
        name, _ = models.take_in(path)
        placement = dict(position=[1,-2,3], rotation=[18,30,65], scale=[.5,2,1], casts_shadow=False)
        data = models.stage(name, ([-1,-.1,0],[4,.1,2]), dict(clip="slide", **placement))
        data["materials"]["floor"]["emission"] = .15
        shot = Shot(data)
        for at in (0, .5):
            scene, _ = shot.frame(at)
            parts, _ = shot.models["model"].at(at, "slide")
            self.assertEqual(len(scene.objects), 1+len(parts))
            for actual, (_, mesh, transform) in zip(scene.objects[1:], parts):
                ref = Scene().add(mesh, Surface("#ffffff", emission=.15), **placement)
                self.assertIs(actual.material, scene.objects[1].material)
                self.assertEqual(actual.material, ref.material)
                self.assertFalse(actual.casts_shadow)
                np.testing.assert_array_equal(actual.position, ref.transform @ transform[:3,3]+ref.position)
                np.testing.assert_array_equal(actual.transform, ref.transform @ transform[:3,:3])

    def test_model_swarm_preserves_uvs_colors_and_shadow_membership(self):
        from ashen_core import Renderer
        from studio import models
        from studio.direct import Stage
        name, _ = models.take_in(panel(self.folder))
        places = np.array([[-1.5,0,.2], [-.5,0,.2], [.5,0,.2], [1.5,0,.2]])
        crowd, separate = Stage(.3, 1), Stage(.3, 1)
        for stage in (crowd, separate):
            stage.camera((0,-5,1), (0,0,1), 40)
            stage.add("box", "#405080", (0,.4,1), (3,.05,2), shadow=False)
        crowd.model(name, places[:3], scale=.4, clip="slide", name="group")
        for i, place in enumerate(places[:3]):
            separate.model(name, place, scale=.4, clip="slide", name=f"part{i}")
        for stage in (crowd, separate):
            stage.add("box", "#223344", (0,0,-.1), (3,2,.1))
            stage.model(name, places[3], scale=.4, clip="slide", shadow=False, name="last")
        with Renderer(160,90,128,1,lighting="gi",gi_samples=1,subframes=2) as r:
            packed, reference = (r._geometry(s.scene, True) for s in (crowd, separate))
            # The third float stores four packed color bytes and can encode a NaN.
            np.testing.assert_array_equal(packed.extra.view("u4"), reference.extra.view("u4"))
            np.testing.assert_array_equal(packed.shiny, reference.shiny)
            np.testing.assert_array_equal(packed.casts, [False, True, True, True, True, False])
            a, b = (r.render(s.scene, s.view).astype(int) for s in (crowd, separate))
            self.assertGreater(a.std(), 10)
            self.assertLess(np.abs(a-b).mean(), .1)

    def test_opaque_model_shadows_batch_only_eligible_parts(self):
        from ashen_core import Renderer
        from studio import models
        from studio.direct import Stage
        name, _ = models.take_in(panel(self.folder))
        stage = Stage(0, 1)
        stage.model(name, np.zeros((201, 3)), scale=.4)
        with Renderer(96, 54, 128, 1) as r:
            g = r._geometry(stage.scene, True)
            r._load(g)
            # Simulate a large culled mesh between two visible panels.
            g.sizes[51] = 30000
            g.starts = g.sizes.cumsum() - g.sizes
            visible = np.arange(len(g.starts)) % 2 == 0
            eligible = g.casts.copy()
            eligible[99] = False
            with patch.object(r._vaos["caster"], "render") as draw:
                r._cast(g, eligible, visible, np.eye(4))
            self.assertLessEqual(draw.call_count, 48)
            self.assertNotIn("caster paint", r._vaos)
            drawn = np.zeros_like(visible)
            for call in draw.call_args_list:
                first = call.kwargs["first"]
                drawn |= (g.starts >= first) & (g.starts < first + call.kwargs["vertices"])
            self.assertTrue(drawn[visible].all())
            self.assertFalse(drawn[99])
            self.assertFalse(drawn[51])

    def test_shadow_batches_never_fill_a_cutout_as_solid(self):
        from ashen_core import Renderer
        from studio import models
        from studio.direct import Stage
        name, _ = models.take_in(panel(self.folder))
        stage = Stage(0, 1)
        stage.model(name, np.zeros((101, 3)), scale=.4, name="before")
        pixels = np.full((32, 32, 4), 255, "u1")
        pixels[8:24, 8:24, 3] = 0
        stage.picture(pixels, (0, -1, 0), 2)
        stage.model(name, np.zeros((101, 3)), scale=.4, name="after")
        with Renderer(96, 54, 128, 1) as r:
            g = r._geometry(stage.scene, True)
            r._load(g)
            visible = np.arange(len(g.starts)) % 2 == 0
            # Make the cutout the shortest gap, the first one the batcher
            # would fill if it considered only visible cutouts.
            g.sizes[101] = 3
            g.starts = g.sizes.cumsum() - g.sizes
            for show in (False, True):
                visible[101] = show
                with patch.object(r._vaos["caster"], "render") as solid, \
                     patch.object(r._vaos["caster paint"], "render") as cutout:
                    r._cast(g, g.casts, visible, np.eye(4))
                self.assertLessEqual(solid.call_count, 48)
                drawn = np.zeros_like(visible)
                for call in solid.call_args_list:
                    first = call.kwargs["first"]
                    drawn |= (g.starts >= first) & (g.starts < first + call.kwargs["vertices"])
                self.assertFalse(drawn[101])
                self.assertTrue(drawn[visible & (g.caster_paint < 0)].all())
                if show:
                    cutout.assert_called_once_with(vertices=g.sizes[101], first=g.starts[101])
                else:
                    cutout.assert_not_called()

    def test_mixed_swarm_shadows_sample_only_cutouts(self):
        from ashen_core import Renderer
        from ashen_core.renderer import _paint_runs
        from studio import models
        from studio.direct import Stage
        name, _ = models.take_in(panel(self.folder))
        stage = Stage(.2, 1)
        stage.add("box", "#ffffff", (0, 0, -.1), (3, 3, .1))
        stage.model(name, np.array([[-1., 0, 0], [1., 0, 0]]), scale=.4, name="pair")
        with Renderer(160, 90, 128, 1) as r:
            self.assertIsNone(r._geometry(stage.scene, True).caster_paint)
            pixels = np.full((32, 32, 4), 255, "u1")
            pixels[8:24, 8:24, 3] = 0
            stage.picture(pixels, (0, -1, 0), 2)
            stage.model(name, (0, 1, 0), scale=.4, name="last")
            g = r._geometry(stage.scene, True)
            np.testing.assert_array_equal(g.paint, [-1, 1, 1, 2, 3])
            np.testing.assert_array_equal(g.caster_paint, [-1, -1, -1, 2, -1])
            self.assertEqual(list(_paint_runs(g.caster_paint, g.casts, g.starts, g.sizes)),
                             [(2, g.starts[3], g.sizes[3])])
            hidden = g.casts.copy()
            hidden[3] = False
            self.assertFalse(list(_paint_runs(g.caster_paint, hidden, g.starts, g.sizes)))

    def test_paint_runs_break_at_hidden_and_unpainted_parts(self):
        from ashen_core.renderer import _paint_runs
        keys = np.array([0, 0, 0, 0, -1, 5, 6, 6])
        sizes = np.array([3, 6, 3, 3, 9, 3, 3, 6])
        starts = np.cumsum(sizes) - sizes
        chosen = np.ones(len(keys), bool)
        chosen[2] = False
        self.assertEqual(list(_paint_runs(keys, chosen, starts, sizes)),
                         [(0, 0, 9), (0, 12, 3), (5, 24, 3), (6, 27, 9)])
        self.assertEqual(list(_paint_runs(keys, ~chosen, starts, sizes)), [(0, 9, 3)])

    def test_shared_material_preserves_animated_poses_and_draw_boundaries(self):
        from ashen_core import Renderer
        from ashen_core.renderer import _paint_runs
        from studio import models
        from studio.direct import Stage
        name, _ = models.take_in(panel(self.folder))

        def pose(at):
            s = Stage(at, 1)
            s.camera((0,-5,1), (0,0,1), 40)
            for i in range(4):
                s.model(name, (i*1.25-2, 0, .5), scale=.5, clip="slide",
                        shadow=i != 2, emission=i*.2, name=f"copy{i}")
            return s

        def ranges(renderer, stage):
            g = renderer._geometry(stage.scene, True)
            return list(_paint_runs(g.paint, ~g.glass, g.starts, g.sizes))

        stages = [pose(t) for t in (0, .7, 0)]
        # Custom GLSL can use per-draw primitive indices, so it keeps separate draws.
        with Renderer(160,90,128,1,source=full_path()) as renderer:
            self.assertEqual(len(ranges(renderer, stages[0])), 4)
            expected = [renderer.render(s.scene, s.view) for s in stages]
        self.assertFalse(np.array_equal(expected[0], expected[1]))
        with Renderer(160,90,128,1) as renderer:
            self.assertEqual(ranges(renderer, stages[0]), [(0, 0, 24)])
            for stage, reference in zip(stages, expected):
                np.testing.assert_array_equal(renderer.render(stage.scene, stage.view), reference)
            # Legacy soft cutouts still depend on the per-draw primitive index.
            paint = next(iter(models.load(name).meshes.values())).paint
            with patch.object(paint, "veil", 1):
                self.assertEqual(len(ranges(renderer, pose(.3))), 4)

    def test_repeated_alpha_materials_keep_coverage_and_shadow_gaps(self):
        from ashen_core import Renderer
        from ashen_core.renderer import _paint_runs
        from studio import models
        from studio.direct import Stage

        stages = []
        for mode in ("MASK", "BLEND"):
            folder = self.folder/mode
            folder.mkdir()
            path = panel(folder)
            doc = json.loads(path.read_text())
            mat = doc["materials"][0]
            mat.update(alphaMode=mode, alphaCutoff=.45)
            mat["pbrMetallicRoughness"]["baseColorFactor"] = [1,1,1,.65]
            path.write_text(json.dumps(doc))
            with Image.open(folder/"base.png") as source:
                image = source.convert("RGBA")
            image.putalpha(Image.fromarray(np.tile(np.arange(16, dtype="u1")*17, (8,1))))
            image.save(folder/"base.png")
            name, _ = models.take_in(path)
            stage = Stage(.3, 1)
            stage.camera((0,-5,2), (0,0,.7), 40)
            for i in range(5):
                stage.model(name, (i*.55-1.3, i*.08, .1), scale=.65, clip="slide", shadow=i != 2)
            stage.add("box", "#ababab", (0,0,-.1), (4,3,.1))
            stages.append(stage)

        def ranges(r, stage):
            g = r._geometry(stage.scene, True)
            return (list(_paint_runs(g.paint, ~g.glass, g.starts, g.sizes)),
                    list(_paint_runs(g.caster_paint, g.casts, g.starts, g.sizes)))

        with Renderer(192,108,128,1,subframes=4,source=full_path()) as r:
            for stage in stages:
                self.assertEqual([len(group) for group in ranges(r, stage)], [5,4])
            expected = [r.render(s.scene, s.view) for s in stages]
        self.assertFalse(np.array_equal(*expected))
        with Renderer(192,108,128,1,subframes=4) as r:
            for stage, reference in zip(stages, expected):
                self.assertEqual(ranges(r, stage), ([(0,0,30)], [(0,0,12), (0,18,12)]))
                np.testing.assert_array_equal(r.render(stage.scene, stage.view), reference)
            self.assertEqual(r.ctx.error, "GL_NO_ERROR")

    def test_plain_palette_keeps_texture_and_coverage_boundaries(self):
        from copy import copy
        from ashen_core import Renderer
        from ashen_core.renderer import _paint_runs
        from studio import models
        from studio.direct import Stage
        from studio.paint import Paint
        name, _ = models.take_in(panel(self.folder))
        mesh = next(iter(models.load(name).meshes.values()))

        def stage(mixed):
            s = Stage(0, 1)
            s.camera((0, -6, .6), (0, 0, .6), 40)
            for i in range(6):
                part = copy(mesh)
                if i != 2 and mixed:
                    numbers = mesh.paint.numbers.copy()
                    numbers[:3] = [.1+i*.12, .3, .9-i*.15]
                    numbers[4:6] = [.1+i*.15, i%2]
                    numbers[8:11] = [.02*i, 0, 0]
                    if i == 4:
                        numbers[3], numbers[11] = .4, 2
                    part.paint = Paint([None]*4, numbers)
                s.add(part, "#ffffff", (i-2.5, 0, 0), scale=.45)
            return s

        mixed, textured = stage(True), stage(False)
        poses = (mixed, textured, mixed)
        for lighting in ("raster", "gi"):
            options = dict(lighting=lighting, subframes=2, gi_samples=1)
            with Renderer(160, 90, 128, 1, source=full_path(), **options) as r:
                reference = [r.render(s.scene, s.view) for s in poses]
            with Renderer(160, 90, 128, 1, **options) as r:
                g = r._geometry(mixed.scene, True)
                draws = list(_paint_runs(g.paint, ~g.glass, g.starts, g.sizes))
                self.assertEqual([count for _, _, count in draws], [12, 6, 6, 6, 6])
                np.testing.assert_array_equal(g.caster_paint, [-1, -1, -1, -1, 4, -1])
                for s, expected in zip(poses, reference):
                    np.testing.assert_array_equal(r.render(s.scene, s.view), expected)

    def test_palette_groups_only_matching_read_only_maps(self):
        from copy import copy
        from ashen_core import Renderer
        from ashen_core.renderer import _paint_runs
        from studio import models
        from studio.direct import Stage
        from studio.paint import Paint
        name, _ = models.take_in(panel(self.folder))
        mesh = next(iter(models.load(name).meshes.values()))
        maps = mesh.paint.pictures
        other = [maps[3], *maps[1:]]
        video = [maps[0].copy(), *maps[1:]]
        s = Stage(0, 1)
        s.camera((0, -7, .5), (0, 0, .5), 40)
        for i, images in enumerate((maps, maps, other, other, video, video, maps, maps)):
            part = copy(mesh)
            numbers = mesh.paint.numbers.copy()
            numbers[:3] = [.2+.1*i, .5, 1-.1*i]
            numbers[4:8] = [.1*i, i%2, .3, (-1)**i]
            numbers[8:11] = [.1*i, .2, .3]
            if i == 6:
                numbers[11] = 1
            part.paint = Paint(images, numbers)
            s.add(part, "#ffffff", (i-3.5, 0, 0), scale=.45, tag=11+i)

        def draws(r):
            g = r._geometry(s.scene, True)
            return [n for _, _, n in _paint_runs(g.paint, ~g.glass, g.starts, g.sizes)]

        with Renderer(192, 108, 128, 1, subframes=2, source=full_path()) as r:
            self.assertEqual(draws(r), [6]*8)
            vertices = r._geometry(s.scene, True).vertices
            np.testing.assert_array_equal(vertices[::6, 14], np.arange(11, 19))
            expected = r.render(s.scene, s.view)
        with Renderer(192, 108, 128, 1, subframes=2) as r:
            self.assertEqual(draws(r), [12, 12, 6, 6, 6, 6])
            np.testing.assert_array_equal(r.render(s.scene, s.view), expected)

    def test_maps_change_shading(self):
        from ashen_core import Renderer
        from studio import models
        from studio.paint import Paint
        from studio.scene import Shot
        name, _ = models.take_in(panel(self.folder))
        shot = Shot(models.stage(name, ([-1,-.1,0],[2,.1,2]), {"clip":"none"}))
        mesh = next(iter(models.load(name).meshes.values()))
        original = mesh.paint
        with Renderer(128,80,128,1) as renderer:
            reference = renderer.render(*shot.frame(0)).astype(int)
            for index, rgb in enumerate([(0,255,0), (10,255,255), (255,128,128), (0,255,0)]):
                with self.subTest(map=index):
                    maps = list(original.pictures)
                    maps[index] = np.full((4,4,4), (*rgb,255), 'u1')
                    mesh.paint = Paint(maps, original.numbers)
                    changed = renderer.render(*shot.frame(0)).astype(int)
                    self.assertGreater(np.count_nonzero(abs(reference-changed) > 8), 100)
            mesh.paint = original
            np.testing.assert_array_equal(renderer.render(*shot.frame(0)), reference)

    def test_cached_pose_releases_host_arrays_only_after_successful_upload(self):
        from weakref import ref
        from ashen_core import Renderer
        from studio import models
        from studio.direct import Stage
        name, _ = models.take_in(panel(self.folder))
        stage = Stage(0, 1)
        stage.camera((0,-5,1), (0,0,1), 40)
        stage.model(name)
        stage.scene._static_token = object()
        with Renderer(96,54,128,1,lighting="gi",gi_samples=1,subframes=2) as r:
            geometry = r._geometry(stage.scene, True)
            vertices, wrap = ref(geometry.vertices), ref(geometry.extra)
            upload = r.ctx.buffer

            def interrupt(data):
                if data is wrap():
                    raise RuntimeError("interrupted UV upload")
                return upload(data)

            with patch.object(r.ctx, "buffer", interrupt):
                with self.assertRaisesRegex(RuntimeError, "interrupted UV upload"):
                    r.render(stage.scene, stage.view)
            self.assertIsNotNone(vertices())
            self.assertIsNotNone(wrap())
            first = r.render(stage.scene, stage.view)
            self.assertIsNone(vertices())
            self.assertIsNone(wrap())
            self.assertIs(r._geometry(stage.scene, True), geometry)
            np.testing.assert_array_equal(r.render(stage.scene, stage.view), first)
            self.assertEqual(r.device["ray_pass_frames"], 2)
            empty = Stage(0, 1)
            empty.camera((0,-5,1), (0,0,1), 40)
            r.render(empty.scene, empty.view)
            self.assertEqual(r.device["ray_pass_frames"], 2)
            np.testing.assert_array_equal(r.render(stage.scene, stage.view), first)

    def test_retry_partial_upload_and_reuse_maps_across_tints(self):
        from ashen_core import Renderer
        from studio import models
        from studio.paint import Paint
        from studio.scene import Shot
        name, _ = models.take_in(panel(self.folder))
        shot = Shot(models.stage(name, ([-1,-.1,0],[2,.1,2]), {"clip":"none"}))
        mesh = next(iter(models.load(name).meshes.values()))
        original = mesh.paint
        with Renderer(128,80,128,1) as r:
            upload = r._picture

            def interrupt(image, srgb, sampler):
                if isinstance(image, tuple):
                    raise RuntimeError("interrupted upload")
                return upload(image, srgb, sampler)

            with patch.object(r, "_picture", side_effect=interrupt):
                with self.assertRaisesRegex(RuntimeError, "interrupted upload"):
                    r.render(*shot.frame(0))
            with patch.object(r, "_picture", wraps=upload) as uploads:
                reference = r.render(*shot.frame(0))
                self.assertEqual(uploads.call_count, 2)
                tint = original.numbers.copy()
                tint[:3] *= .1
                with patch.object(mesh, "paint", Paint(original.pictures, tint)):
                    darker = r.render(*shot.frame(0))
                self.assertGreater(np.count_nonzero(reference != darker), 100)
                np.testing.assert_array_equal(reference, r.render(*shot.frame(0)))
                self.assertEqual(uploads.call_count, 2)
                self.assertEqual(r.ctx.error, "GL_NO_ERROR")

    def test_map_color_space_lifetime_and_writable_frames(self):
        from ashen_core import Renderer
        from studio.paint import Paint
        image = np.full((8,8,4), 128, "u1")
        image.flags.writeable = False
        paint = Paint([image]*4, np.ones(16))
        with Renderer(64,36,128,1) as r, patch.object(r, "_picture", wraps=r._picture) as upload:
            r._load_paints([paint])
            base, data, glow = r._paints[id(paint)]
            self.assertIs(base, glow)
            self.assertIsNot(base, data)
            self.assertEqual([call.args[1] for call in upload.call_args_list], [True, False])
            r._load_paints([])
            self.assertFalse(r._pictures)
            pixels = image.copy()
            for value in (20, 240):
                pixels[:] = value
                frame = Paint([pixels, None, None, None], paint.numbers)
                r._load_paints([frame])
                self.assertEqual(r._paints[id(frame)][0].read(), pixels.tobytes())
            self.assertEqual(upload.call_count, 4)
        self.assertFalse(r._pictures)

    def test_plain_obj_and_saved_name(self):
        from ashen_core import Renderer
        from studio import agent, models
        from studio.opengl import OpenGLStudio
        from studio.scene import Shot
        path = self.folder/"flag.obj"
        path.write_text("mtllib flag.mtl\nv -1 0 0\nv 1 0 0\nv 0 2 0\nusemtl red\nf 1 2 3\n")
        (self.folder/"flag.mtl").write_text("newmtl red\nKd 1 0.01 0.01\n")
        backend = OpenGLStudio()
        with patch.object(models, "drawn", return_value=Image.new("RGB", (8, 8))), patch.object(agent, "save", return_value="revision"):
            result = agent.run("bring", {"picture":str(path)}, local=True, backend=backend)
            self.assertTrue(result["ready"])
            path.unlink()
            self.assertEqual(agent.run("bring", {"model":"flag"}, backend=backend)["model"], "flag")
        shot = Shot(models.stage("flag", models.bounds(models.load("flag")), {}))
        with Renderer(128,80,128,1) as renderer:
            frame = renderer.render(*shot.frame(0)).astype(int)
        self.assertGreater(np.count_nonzero(frame[:,:,0]-frame[:,:,1] > 80), 100)

    def test_remote_requests_use_saved_models(self):
        from studio import agent
        from studio.opengl import OpenGLStudio
        from studio.schema import Problem
        backend = OpenGLStudio()
        with self.assertRaisesRegex(Problem, "saved model"):
            agent.run("bring", {"model":"elsewhere.obj"}, backend=backend)
        with self.assertRaisesRegex(Problem, "saved model"):
            agent.run("validate", {"scene":{"objects":{"thing":{"shape":"model","model":"other.glb"}}}}, backend=backend)

    def test_deformation_shared_only_for_matching_inputs_in_one_pose(self):
        from types import SimpleNamespace
        from ashen_core import deform
        from studio.model import Moved, Solid
        rest = Solid(np.array([[1,0,0]], 'f4'), np.array([[1,0,0]], 'f4'), None, None, None)
        skin = np.array([[0,65535]], 'u2')
        shapes = np.zeros(1, [('at','u4'), ('p','f4',3), ('n','f4',3)])
        shapes["p"] = [0,2,0]
        other = shapes.copy()
        other["p"] *= 3
        bones = np.tile(np.eye(3, 4, dtype="f4"), (2,1,1))
        bones[1, 0, 3] = 4

        def item(weight=.5, shift=0, table=shapes, binding=skin, rig=bones):
            joints = None if rig is None else rig.copy()
            if shift:
                joints[0, 0, 3] = shift
            return SimpleNamespace(mesh=Moved(rest, binding, joints, table, [(0,1,weight)], None))

        scene = SimpleNamespace(objects=[item(), item(shift=1), item(), item(weight=.25),
                                         item(table=other), item(binding=np.array([[1,65535]], 'u2')),
                                         item(rig=None), item(rig=None)])
        with patch.object(deform, "posed", wraps=deform.posed) as evaluate:
            parts = deform.pose_scene(scene).objects
        self.assertEqual(evaluate.call_count, 6)
        self.assertIs(parts[0].mesh, parts[2].mesh)
        self.assertIs(parts[6].mesh, parts[7].mesh)
        for part, source in zip(parts, scene.objects):
            self.assertIsInstance(source.mesh, Moved)
            np.testing.assert_array_equal(part.mesh.positions, deform.posed(source.mesh).positions)
        scene.objects[0].mesh.bones[0, 0, 3] = 2
        later = deform.pose_scene(scene).objects
        np.testing.assert_array_equal(later[0].mesh.positions, [[3,1,0]])
        np.testing.assert_array_equal(parts[0].mesh.positions, [[1,1,0]])

    def test_normal_transforms_for_mirrored_and_singular_blends(self):
        from ashen_core.deform import _cofactors
        # Use the same strided linear view as a batch of 3 by 4 transforms.
        matrices = np.array([[[1,2,0,7], [0,1,3,8], [4,0,1,9]],
                             [[1,2,0,7], [4,0,1,9], [0,1,3,8]],
                             [[1,2,0,7], [0,1,3,8], [1,3,3,9]],
                             [[0,0,0,7], [0,0,0,8], [0,0,0,9]]], "f4")
        linear = matrices[:, :, :3]
        cof = _cofactors(linear)
        self.assertEqual(cof.dtype, linear.dtype)
        for m, result in zip(linear[:2], cof[:2]):
            expected = np.linalg.inv(m.T) * abs(np.linalg.det(m))
            np.testing.assert_allclose(result, expected, atol=1e-6)
        # At rank two the surviving normal is the cross product of the
        # independent rows. A fully collapsed transform has none.
        normal = np.cross(linear[2, 0], linear[2, 1])
        np.testing.assert_array_equal(cof[2], [-normal, -normal, normal])
        np.testing.assert_array_equal(cof[3], 0)

    def test_rigid_batches_and_blended_tail(self):
        from ashen_core import deform
        from studio.model import Moved, Solid, bent
        count = 2*16384 + 2
        rest = Solid(np.ones((count, 3), "f4"), np.tile(np.float32([1, 1, 0]), (count, 1)), None, None, None)
        bones = np.array([[[-2,0,0,3], [0,1,0,1], [0,0,1,0]],
                          [[1,0,0,0], [0,2,0,0], [0,0,1,0]]], "f4")
        skin = np.zeros((count, 8), "u2")
        skin[1::2, 0] = 1
        skin[:, 4] = 65535
        skin[-1, 4:6] = [49151, 16384]
        moved = Moved(rest, skin, bones, None, [], None)
        with patch.object(deform, "_cofactors", wraps=deform._cofactors) as cofactors:
            result = deform.posed(moved)
        # Two rigid batches share the two bone transforms. Only the mixed
        # tail needs per-vertex cofactors.
        self.assertEqual([len(c.args[0]) for c in cofactors.call_args_list], [2, 2])
        np.testing.assert_allclose(result.positions, bent(rest.positions, skin, bones), atol=1e-6)
        for i in (0, 1, count-1):
            matrix = np.average(bones[skin[i, :4], :, :3], axis=0, weights=skin[i, 4:])
            expected = np.linalg.solve(matrix.T, rest.normals[i])
            np.testing.assert_allclose(result.normals[i], expected/np.linalg.norm(expected), atol=1e-6)

    def test_shape_before_skin_and_normal_transform(self):
        from ashen_core.deform import posed
        from studio.model import Moved, Solid
        rest = Solid(np.array([[1,0,0]],'f4'), np.array([[1,0,0]],'f4'), None, None, None)
        changes = np.zeros(1, [('at','u4'), ('p','f4',3), ('n','f4',3)])
        changes["p"], changes["n"] = [0,2,0], [0,2,0]
        bones = np.array([[[-2,0,0,3],[0,1,0,1],[0,0,1,0]]], 'f4')
        moved = Moved(rest, np.array([[0,65535]],'u2'), bones, changes, [(0,1,.5)], None)
        result = posed(moved)
        np.testing.assert_allclose(result.positions, [[1,2,0]])
        np.testing.assert_allclose(result.normals, np.array([[-1,2,0]])/np.sqrt(5), atol=1e-6)
        np.testing.assert_array_equal(rest.positions, [[1,0,0]])
