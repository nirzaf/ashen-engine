"""Sculptures on Linux: the shapes, the bones and the looks of what is sculpted."""
from contextlib import nullcontext
from copy import copy
import json
from pathlib import Path
import shutil
from types import SimpleNamespace
import tempfile
import unittest
from unittest import mock

import numpy as np

# A stalk of skin with a cloth collar, an eye, a lump of leather and long loose fur. It bends in the middle.
STALK = {"parts": {
    "skin": {"look": "skin", "color": "#c98f72", "stem": {"add": "limb", "path": [[0, 0, 0, 2], [0, 0, 10, 2], [0, 0, 20, 2]]}},
    "collar": {"look": "cloth", "color": "#2f6d83", "ring": {"add": "limb", "path": [[0, 0, 5, 2.5], [0, 0, 8, 2.5]]}},
    "strap": {"look": "leather", "color": "#6b4a30", "ring": {"add": "limb", "path": [[0, 0, 2, 2.4], [0, 0, 3, 2.4]]}},
    "ball": {"look": "eye", "color": "#5a7078", "ball": {"add": "ball", "at": [0, -2, 16], "size": 1}},
    "fur": {"grow": "fur", "on": "skin", "length": 3, "color": "#8a5a30"}},
    "bones": {"body": [[0, 0, 0], [0, 0, 5], [0, 0, 10]], "neck": {"points": [[0, 0, 10], [0, 0, 15], [0, 0, 20]], "on": "body", "as": "neck"}}}
BENT = {"neck": [0, 50, 0]}


class Sculpted(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from studio import clay
        kept = tempfile.TemporaryDirectory()
        cls.addClassCleanup(kept.cleanup)
        change = mock.patch.object(clay, "KEPT", Path(kept.name))
        change.start()
        cls.addClassCleanup(change.stop)
        from studio.sculpture import build
        cls.made = build(STALK)

    def posed(self, wind=(3, 1, 0)):
        return self.made.at(1.3, pose=BENT, wind=wind)[0]


class Shapes(Sculpted):
    def clay(self, *strokes):
        from studio.clay import Clay
        return Clay({"thing": {"look": "matte", "strokes": list(strokes)}})

    def test_strokes_land_where_they_say(self):
        # Two strokes in a row also show that both sides agree on how long one is.
        p, n, look, corners = self.clay({"add": "ball", "at": [1, 2, 3], "size": 2, "color": "#ff0000"},
                                        {"add": "ball", "at": [11, 2, 3], "size": 1, "color": "#0000ff"}).raw("thing")
        left = p[:, 0] < 6
        for part, at, size, channel in ((left, [1, 2, 3], 2, 0), (~left, [11, 2, 3], 1, 2)):
            away = p[part] - np.float32(at)
            np.testing.assert_allclose(np.linalg.norm(away, axis=1), size, atol=.01)
            np.testing.assert_allclose((away * n[part]).sum(1) / size, 1, atol=.01)
            self.assertTrue((look[part][:, :3].argmax(1) == channel).all())
        self.assertLess(corners.max(), len(p))
        # Closed and facing out: the volume comes from the triangles alone.
        a, b, c = p[corners.reshape(-1, 3)].transpose(1, 0, 2)
        self.assertAlmostEqual((np.cross(a, b) * c).sum() / 6, 4/3*np.pi*(8+1), delta=.6)

    def test_cuts_and_distances(self):
        made = self.clay({"add": "ball", "at": [0, 0, 0], "size": 3}, {"cut": "plane", "at": [0, 0, 1], "away": [0, 0, -1]})
        p = made.raw("thing")[0]
        self.assertAlmostEqual(p[:, 2].max(), 1, delta=.02)
        far = made.distance("thing", np.float32([[0, 0, 0], [0, 0, 2], [0, -4, 0]]))
        self.assertLess(far[0], 0)
        np.testing.assert_allclose(far[1:], 1, atol=.05)

    def test_threads_do_not_change_the_shape(self):
        from studio import clay
        strokes = {"add": "ball", "at": [0, 0, 0], "size": 3}, {"rough": .1, "grain": .6, "shape": "ball", "at": [0, 0, 0], "size": 4}
        first = self.clay(*strokes).raw("thing")
        with tempfile.TemporaryDirectory() as empty, mock.patch.object(clay, "KEPT", Path(empty)):
            again = self.clay(*strokes).raw("thing")
        for a, b in zip(first, again):
            np.testing.assert_array_equal(a, b)

    def test_threads_follow_the_free_cores(self):
        import ctypes as ct
        import subprocess
        from studio import cloth, threads
        source = Path(__file__).resolve().parents[1]/"native/dispatch"
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "loop.cpp").write_text("""#include "dispatch.h"
#include <chrono>
#include <set>
extern "C" int spread(int n) {
    struct Seen { std::mutex door; std::set<std::thread::id> who; } seen;
    dispatch_apply_f(n, nullptr, &seen, [](void *at, size_t) {
        auto &s = *static_cast<Seen *>(at);
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        std::lock_guard<std::mutex> lock(s.door);
        s.who.insert(std::this_thread::get_id());
    });
    return int(seen.who.size());
}""")
            made = Path(tmp, "loop.so")
            subprocess.run([shutil.which("c++") or "g++", "-std=c++17", "-shared", "-fPIC", "-pthread", f"-I{source}", str(Path(tmp, "loop.cpp")), "-o", str(made)], check=True)
            self.assertEqual(ct.CDLL(str(made)).spread(100), 1)
            library = threads.Library(made)
            for free, items, most in ((0, 100, 1), (3, 100, 4), (3, 1, 1), (3, 2, 2)):
                with self.subTest(free=free, items=items), mock.patch.object(threads, "held", lambda _: nullcontext(free)):
                    self.assertEqual(library.spread(items), most)

    def test_a_damaged_kept_part_is_made_again(self):
        from studio import clay
        made = self.clay({"add": "ball", "at": [0, 0, 0], "size": 3})
        first = made.raw("thing")
        for name, change in (("i", lambda a: np.where(a == 5, a.max()+1, a)), ("p", lambda a: a[:-1])):
            with self.subTest(file=name):
                file = max(clay.KEPT.glob(f"*/{name}.npy"), key=lambda f: f.stat().st_mtime_ns)
                np.save(file, change(np.load(file)))
                for a, b in zip(first, made.raw("thing")):
                    np.testing.assert_array_equal(a, b)
                self.assertTrue(np.array_equal(np.load(file), first["pqsi".index(name)]))

    def test_strokes_that_cannot_be_built_say_so(self):
        from studio.clay import Clay
        ball, rows = {"add": "ball", "at": [0, 0, 0], "size": 5}, [[0, 2, -2, 2], [9, 2, -2, 2]]
        for stroke, says in (({**ball, "color": [1, 0]}, "three numbers"), ({**ball, "color": [1, 0, float("nan")]}, "three numbers"),
                             ({"add": "loft", "rows": rows, "per": 1}, "per from 2"), ({"add": "loft", "rows": [rows[0], rows[0]]}, "two or more heights")):
            with self.subTest(stroke=stroke), self.assertRaisesRegex(ValueError, says):
                self.clay(stroke)
        with self.assertRaisesRegex(ValueError, "Set its coarse to"):
            Clay({"thing": {"look": "matte", "coarse": .001, "strokes": [ball]}})

    def test_a_compiler_is_needed_once(self):
        from studio import cloth
        source = cloth.LIBRARY.parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            for name in ("linux", "mac"):
                (Path(tmp) / name).symlink_to(source / name)
            with mock.patch.object(cloth, "LIBRARY", Path(tmp) / ".build/ashen.dylib"), mock.patch("shutil.which", return_value=None):
                self.assertEqual(cloth.linux_status("sculpting")["status"], "compiler_required")
                with self.assertRaisesRegex(RuntimeError, "sculpting needs a C[+][+]17"):
                    cloth._linux_library("sculpting")
        self.made.meshes
        self.assertEqual(cloth.linux_status("sculpting")["status"], "cached")


class Bones(Sculpted):
    def test_every_point_goes_where_the_reference_has_it(self):
        from ashen_core.deform import bent
        from studio import bones
        parts = dict(self.posed())
        # Long hair swings behind what holds it, in the wind and round the body.
        fur = parts["swinging"] = copy(parts["fur"])
        fur.rest = copy(fur.rest)
        fur.rest.bind = fur.rest.bind.copy()
        fur.rest.bind["loose"], fur.rest.bind["fall"] = .8, np.linspace(.01, .3, len(fur.rest.bind))
        self.assertGreater(np.abs(bent(fur).positions - bent(parts["fur"]).positions).max(), .02)
        for name, mesh in parts.items():
            with self.subTest(part=name):
                out = bent(mesh)
                np.testing.assert_allclose(out.positions, bones.bent(mesh.rest.positions, mesh.bind, mesh.bones), atol=2e-6)
                self.assertGreater(np.abs(out.positions - mesh.rest.positions).max(), .01 if name in ("skin", "fur", "ball") else 0)
                self.assertTrue(np.isfinite(out.normals).all())

    def test_bent_skin_faces_as_its_triangles_do(self):
        from ashen_core.deform import bent
        from studio.clay import normals
        out = bent(self.posed()["skin"])
        true = normals(out.positions, out.corners.reshape(-1, 3))
        self.assertGreater(np.quantile((true * out.normals).sum(1), .01), .97)

    def test_pose_leaves_the_scene_alone(self):
        from ashen_core.deform import pose_scene
        parts = self.posed()
        item = SimpleNamespace(mesh=parts["skin"])
        scene = SimpleNamespace(objects=[item, copy(item)])
        out = pose_scene(scene)
        self.assertIs(scene.objects[0].mesh, parts["skin"])
        self.assertIs(out.objects[0].mesh, out.objects[1].mesh)
        np.testing.assert_array_equal(out.objects[0].mesh.still, parts["skin"].rest.positions)


class Drawing(Sculpted):
    def stage(self, parts=None, eye=(.5, -.6, .16), **light):
        from studio.direct import Stage
        stage = Stage(0, 1)
        stage.camera(eye, (0, 0, .1), 25)
        stage.light((.3, -1, .8), ambient=.35, fog=0, **light)
        for name, mesh in (self.made.meshes if parts is None else parts).items():
            stage.add(mesh, name=name)
        return stage

    def shoot(self, stage, **options):
        from ashen_core import Renderer
        with Renderer(192, 192, 512, 1, **options) as renderer:
            return renderer.render(stage.scene, stage.view).astype(int), renderer

    def test_a_posed_sculpture_is_drawn(self):
        from ashen_core import Renderer
        with Renderer(192, 192, 512, 1) as renderer:
            still, bent = (renderer.render(s.scene, s.view).astype(int) for s in (self.stage(), self.stage(self.posed())))
        self.assertGreater(np.count_nonzero(np.abs(still-bent).max(2) > 20), 300)

    def test_rows_match_the_shared_layout(self):
        from ashen_core.deform import Spread, pose_scene
        from studio.flatten import flatten
        from studio.swarm import Swarm
        stage = self.stage(self.posed())
        one = stage.scene.objects[0]
        one.position, one.casts_shadow = np.array([.3, -.2, .1]), False
        turns = np.stack([np.eye(3), np.diag([-1., -1, 1])*1.5])
        stage.scene.objects.append(Swarm.of(one, turns, np.array([[1., 0, 0], [0, 1, 0]])))
        stage.scene.objects[-1].records[:, 32:36] = .7, -3, 0, 11
        scene = pose_scene(stage.scene)
        for more in ({}, {"local": True}, {"data": True, "matter": True}, {"local": True, "data": True, "matter": True}):
            with self.subTest(**more):
                plain = flatten(scene, False, optics=True, **more)[0]
                native = flatten(scene, False, optics=True, fill=Spread(scene, {}), **more)[0]
                np.testing.assert_allclose(native, plain, atol=2e-6)
                fill = Spread(scene, {}, share=True)
                shared = flatten(scene, False, optics=True, fill=fill, **more)[0]
                self.assertLess(len(shared), len(native)/2)
                np.testing.assert_array_equal(shared[fill.index], native)

    def test_corners_share_the_points_they_meet_in(self):
        """The picture is the same to the last bit, also for a point without a side and a cut-down copy."""
        from ashen_core import Renderer
        parts = dict(self.posed())
        parts["bare"] = bare = copy(self.made.meshes["skin"])
        bare.positions, bare.normals = bare.positions + np.float32([.12, 0, 0]), bare.normals.copy()
        bare.normals[::5], bare.corners = 0, bare.corners[:len(bare.corners)//6*3]
        far = self.stage(parts, (.7, -.8, .16))
        far.scene.objects[0].position = np.array([200.1, 0, .03])
        for scene, options in ((self.stage(parts), {}), (self.stage(parts), {"lifelike": True}), (self.stage(parts), {"subframes": 4, "lighting": "reflections"}), (far, {})):
            seen = []
            for share in (True, False):
                with self.subTest(**options), Renderer(192, 192, 512, 1, **options) as renderer:
                    self.assertTrue(renderer._share)
                    renderer._share = share
                    seen.append(renderer.render(scene.scene, scene.view))
                    self.assertEqual("index" in renderer._refilled, share)
            np.testing.assert_array_equal(*seen)

    def test_corners_go_to_the_card_only_when_they_change(self):
        from ashen_core import Renderer
        parts = dict(self.posed())
        cut = {**parts, "skin": copy(parts["skin"])}
        cut["skin"].rest = copy(cut["skin"].rest)
        cut["skin"].rest.corners = np.roll(cut["skin"].rest.corners, 300)
        with Renderer(192, 192, 512, 1) as renderer:
            sent, refill = [], renderer._refill
            def noted(name, rows, fresh=True):
                if name == "index":
                    sent.append(fresh)
                return refill(name, rows, fresh)
            with mock.patch.object(renderer, "_refill", noted):
                first, again, changed, back = (renderer.render(s.scene, s.view) for s in map(self.stage, (parts, parts, cut, parts)))
        self.assertEqual(sent, [True, False, True, True])
        np.testing.assert_array_equal(first, again)
        np.testing.assert_array_equal(first, back)
        np.testing.assert_array_equal(first, changed)

    def test_the_limit_counts_rows(self):
        from ashen_core import Renderer, deform         # deform takes the limit as it is when it is first read
        from studio import flatten
        stage = self.stage()
        for item in stage.scene.objects:            # nothing here can be drawn in fewer points
            item.mesh = copy(item.mesh)
            item.mesh.__dict__.pop("own", None)
        corners = sum(map(flatten.filled, stage.scene.objects))
        with mock.patch.object(flatten, "LIMIT", corners//6), Renderer(64, 64, 256, 1) as renderer:
            renderer.render(stage.scene, stage.view)
            renderer._share = False
            with self.assertRaisesRegex(ValueError, f"This scene has {corners//3:,} triangles"):
                renderer.render(stage.scene, stage.view)

    def test_a_crowd_that_is_refused_takes_no_memory(self):
        from ashen_core.deform import Spread, filled
        from studio.swarm import Swarm
        one = max(self.stage().scene.objects, key=filled)
        many = Swarm.of(one, np.stack([np.eye(3)]*4000), np.zeros((4000, 3)))
        fill = Spread(SimpleNamespace(objects=[many]), {}, share=True)
        self.assertGreater(fill.room(many, filled(many)), 3*8_000_000)
        self.assertFalse(fill.index[filled(one):].any())

    def test_a_hook_that_counts_corners_gets_them_all(self):
        from ashen_core import Renderer
        from ashen_core.renderer import SOURCE
        text = SOURCE.read_text()
        self.assertIn("    vLocal =", text)
        with Renderer(64, 64, 256, 1, source=text.replace("    vLocal =", "    vEmission += float(gl_VertexID % 3) * 1e-9;\n    vLocal =")) as renderer:
            self.assertFalse(renderer._share)

    def test_each_look_has_its_own_light(self):
        from ashen_core.deform import bent
        for name, mesh in self.posed().items():
            with self.subTest(part=name):
                alive = bent(mesh)
                plain = copy(alive)
                plain.alive = 0
                plain.surface = np.array(alive.surface)
                plain.surface[:, 3:] = .57, 0, 0
                (a, first), (b, second) = (self.shoot(self.stage({name: m})) for m in (alive, plain))
                kind = {"skin": 1, "ball": 2, "fur": 3, "collar": 4}.get(name)
                self.assertEqual([k for k in first.programs if "life" in k], [f"surface life {kind}"] if kind else [])
                self.assertFalse([k for k in second.programs if "life" in k])
                self.assertGreater(np.count_nonzero(np.abs(a-b).max(2) > 4), 20)

    def test_strands_face_the_camera(self):
        # A flat ribbon seen on edge would vanish. Turned to the eye it covers as much from every side.
        from studio.sculpt import Figure
        run = np.linspace(.02, .18, 9)
        p = np.repeat(np.column_stack((run*0, run*0, run)), 2, 0).astype("f4")
        n = np.tile(np.float32([0, 0, 1]), (18, 1))
        half = np.tile(np.float32([-.004, .004]), 9)
        p += np.outer(half, [0, 1, 0]).astype("f4")
        i = 2*np.arange(8)[:, None] + [0, 1, 2, 2, 1, 3]
        look = np.column_stack((np.tile(np.float32([.02, .02, .02]), (18, 1)), np.zeros(18), half, np.full(18, -11))).astype("f4")
        # finish.y is measured along cross(run, y), which is -x here.
        p[:, 1], p[:, 0] = 0, -half
        strand = Figure(p, n, look, i.ravel().astype("u4"))
        strand.alive = 11
        seen = []
        for eye in ((0, -.8, .1), (.8, 0, .1), (.55, .55, .1)):
            stage = self.stage({"strand": strand}, eye)
            empty = self.stage({}, eye)
            seen.append(np.count_nonzero(np.abs(self.shoot(stage)[0] - self.shoot(empty)[0]).max(2) > 20))
        self.assertGreater(min(seen), 300)
        self.assertLess(max(seen)/min(seen), 1.15)

    def test_lamps_and_later_passes(self):
        parts = self.posed()
        lit = self.stage(parts, power=0)
        dark = self.shoot(lit)[0]
        lit.lamp((.4, -.5, .3), power=.3, color="#ff4020")
        warm = self.shoot(lit)[0]
        gain = (warm - dark).reshape(-1, 3).sum(0)
        self.assertGreater(gain[0], 20000)
        self.assertGreater(gain[0], 3*gain[2])
        for options in (dict(subframes=2, bloom=.05), dict(subframes=2, lighting="gi", gi_samples=1)):
            with self.subTest(**options):
                image, renderer = self.shoot(lit, **options)
                self.assertGreater(image.std(), 5)
                self.assertEqual(renderer.ctx, None)

    def test_a_sculpture_stands_in_a_place(self):
        # Layers of a place are cut out of their picture, so their shadows need its colours. Those of a sculpture do not.
        from PIL import Image
        from studio import places
        picture = np.full((108, 192, 3), 150, "u1")
        picture[54:] = 90
        picture[35:75, 75:115] = 190, 30, 25
        reading = {"horizon": 54, "fov": 40., "eye": 1.6, "floor": [[0, 55], [192, 55]], "far": 60, "camera": {"move": "push", "look": "block"},
                   "things": {"block": {"outline": [[75, 35], [115, 35], [116, 55], [115, 75], [75, 75], [74, 55]]}}}
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(places, "HOME", Path(tmp)):
            here = Path(tmp)/"stand"
            here.mkdir()
            Image.fromarray(picture).save(here/"picture.png")
            (here/"reading.json").write_text(json.dumps(reading))
            stage, alone = self.stage(), self.stage({})
            for s in (stage, alone):
                s.place("stand", (0, 3, -1.6))
            image, renderer = self.shoot(stage)
            empty = self.shoot(alone)[0]
        self.assertIn("caster paint", renderer.programs)
        self.assertEqual(sorted(k for k in renderer.programs if "life" in k), [f"surface life {k}" for k in (1, 2, 3, 4)])
        self.assertGreater(np.count_nonzero(np.abs(image-empty).max(2) > 20), 1000)

    def test_too_many_triangles_become_fewer(self):
        from ashen_core import deform
        stage = self.stage()
        count = lambda scene: sum(len(o.mesh.corners) for o in scene.objects)//3
        full = count(stage.scene)
        with mock.patch.object(deform, "LIMIT", full//2):
            less = deform.fitted(stage.scene)
        self.assertLessEqual(count(less), full//2)
        self.assertEqual(count(stage.scene), full)
        self.assertIs(deform.fitted(stage.scene), stage.scene)

    def test_triangles_without_corners_count_too(self):
        from ashen_core import Mesh, deform
        stage = self.stage()
        full = sum(len(o.mesh.corners) for o in stage.scene.objects)//3
        stage.add(Mesh(np.zeros((3*full, 3), "f4"), np.tile(np.float32([0, 0, 1]), (3*full, 1))), name="loose")
        with mock.patch.object(deform, "LIMIT", full+full//2):
            less = deform.fitted(stage.scene)
        self.assertLessEqual(sum(len(o.mesh.corners) for o in less.objects[:-1])//3, full//2)

    def test_by_day_light_comes_from_the_sky(self):
        for name, mesh in self.posed().items():
            if name not in ("skin", "ball", "fur", "collar"): continue
            with self.subTest(part=name):
                stage = self.stage({name: mesh})
                stage.light(time=17.6)
                stage.lamp((.4, -.5, .3), power=.3, color="#ff4020")
                image, renderer = self.shoot(stage)
                self.assertTrue(any(k.startswith("surface life") and k.endswith("day") for k in renderer.programs))
                self.assertGreater(image.std(), 5)

    def test_the_order_of_lamps_does_not_matter(self):
        red, blue = [((x, -1.2, .3), color, 3) for x, color in ((-.3, "#ff2010"), (.3, "#1020ff"))]
        for name, mesh in self.posed().items():
            if name not in ("skin", "ball", "fur", "collar"): continue
            with self.subTest(part=name):
                seen = []
                for lamps in ((red, blue), (blue, red)):
                    stage = self.stage({name: mesh})
                    stage.light(power=0, ambient=0)
                    stage.lamp((0, 3, .1), power=.5) # behind, where it lights nothing in view
                    for lamp in lamps:
                        stage.lamp(*lamp)
                    seen.append(self.shoot(stage)[0])
                empty = self.stage({})
                empty.light(power=0, ambient=0)
                there = np.abs(seen[0]-self.shoot(empty)[0]).max(2) > 20
                self.assertGreater(np.count_nonzero(there), 50)
                self.assertLess(np.abs(seen[0][there].mean(0)-seen[1][there].mean(0)).max(), 6)

    def test_closing_lets_go_of_all_points(self):
        self.assertFalse(self.shoot(self.stage())[1]._kept)

    def test_an_older_shader_draws_what_it_knows(self):
        import ashen_core
        source = Path(ashen_core.__file__).parents[2].joinpath("core.glsl").read_text()
        at = source.index("//// living\n")
        source = source[:at] + source[source.index("\n//// ", at)+1:]
        with self.assertRaisesRegex(ValueError, "no section living"):
            self.shoot(self.stage(), source=source)
        stage = self.stage({})
        stage.sphere((0, 0, .1), .05)
        self.assertGreater(self.shoot(stage, source=source)[0].std(), 5)


class Forms(Sculpted):
    """Shapes a sculpture was given, blended under its bones."""
    PUSH = {"at": [0, -2, 6], "size": 1.5, "soft": 1.5, "move": [0, -1, 0]}

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        from studio.sculpture import build
        cls.plain = cls.made
        cls.made = build({**STALK, "shapes": {
            "bump": {"push": {"bump": cls.PUSH}},
            "flush": {"tint": {"spot": {"at": [0, -2, 6], "size": 1, "color": "#ff0000", "strength": .5}}},
            "both": {"moves": {"at": [[0, -2, 6], [0, -2, 7]], "move": [[0, -1, 0], [0, -1, 0]], "colour": [[.5, 1, 1]]*2, "reach": 2}}}})

    def points(self, shapes, part="skin", **how):
        return self.made.at(.4, shapes=shapes, **how)[0][part].rest

    def test_without_an_amount_nothing_changes(self):
        for shapes in (None, {}, {"bump": 0}):
            for part, mesh in self.made.at(.4, shapes=shapes)[0].items():
                self.assertIs(mesh.rest, self.made.meshes[part])
        with self.assertRaisesRegex(ValueError, "No shape called grin. Here: bump, flush, both"):
            self.made.at(0, shapes={"grin": 1})
        with self.assertRaisesRegex(ValueError, "has none"):
            self.plain.at(0, shapes={"bump": 1})

    def test_amounts_scale_and_add_up(self):
        rest = self.made.meshes["skin"].positions
        whole, half = (self.points({"bump": k}).positions-rest for k in (1, .5))
        self.assertAlmostEqual(whole[:, 1].min(), -.01, 4)       # a centimetre towards the front
        self.assertLess(np.abs(whole[:, [0, 2]]).max(), 1e-6)
        np.testing.assert_allclose(half, whole/2, atol=1e-6)
        far = np.abs(rest-np.array([0, -.02, .06+self.made.lift/100])).max(1) > .035
        self.assertEqual(np.abs(whole[far]).max(), 0)
        two = self.points({"bump": .5, "both": 1}).positions-rest
        np.testing.assert_allclose(two, half+self.points({"both": 1}).positions-rest, atol=1e-6)

    def test_what_faces_a_way_turns_along(self):
        from studio.shapes import facing
        mesh = self.points({"bump": 1})
        moved = np.linalg.norm(mesh.positions-self.made.meshes["skin"].positions, axis=1) > 1e-3
        close = (mesh.normals*facing(mesh.positions.astype(float), np.asarray(mesh.corners))).sum(1)[moved]
        self.assertGreater(np.quantile(close, .02), .97)
        np.testing.assert_allclose(np.linalg.norm(mesh.normals[moved], axis=1), 1, atol=1e-5)

    def test_colours_change_where_they_should(self):
        base = self.made.meshes["skin"]
        near = np.linalg.norm(base.positions-[0, -.02, .06+self.made.lift/100], axis=1).argmin()
        was = base.surface[near, :3]
        for name, wanted in (("flush", (was+[1, 0, 0])/2), ("both", was*[.5, 1, 1])):
            look = self.points({name: 1}).surface
            np.testing.assert_allclose(look[near, :3], wanted, atol=.02)
            np.testing.assert_array_equal(look[:, 3:], base.surface[:, 3:])
        self.assertIs(self.points({"bump": 1}).surface, base.surface)

    def test_eyes_stay_and_what_grows_goes_along(self):
        parts = self.made.at(.4, shapes={"bump": 1})[0]
        self.assertIs(parts["ball"].rest, self.made.meshes["ball"])
        self.assertGreater(np.abs(parts["fur"].rest.positions-self.made.meshes["fur"].positions).max(), .005)

    def test_bones_bend_what_shapes_made(self):
        from ashen_core.deform import bent
        plain, shaped = (bent(self.made.at(0, pose=BENT, life=0, shapes=k)[0]["skin"]) for k in (None, {"bump": 1}))
        step = np.linalg.norm(shaped.positions-plain.positions, axis=1)
        self.assertAlmostEqual(step.max(), .01, 3)
        np.testing.assert_array_equal(shaped.still, plain.still)     # pores stay where they are on the skin
        few = self.made.at(0, pose=BENT, life=0, shapes={"bump": 1})[0]["skin"].seen(.002)
        self.assertLess(len(few.rest.positions), len(plain.positions))
        self.assertGreater(np.abs(few.rest.positions-few.rest.base.positions).max(), .009)

    def test_a_scene_blends_them_over_time(self):
        from studio.schema import Problem
        from studio.scene import Shot
        from studio.sculpture import scene
        said = scene("stalk", self.made, 0, duration=2)
        said["objects"]["stalk"]["shapes"] = {"both": 0}
        said["tracks"] = {"objects.stalk.shapes.bump": [[0, 0], [1, 1]]}
        shot, base = Shot(said, {"stalk": self.made}), self.made.meshes["skin"]
        deep = [max(np.abs(o.mesh.rest.positions-base.positions).max() for o in shot.frame(t)[0].objects if len(o.mesh.corners) == len(base.corners)) for t in (0, 1)]
        self.assertAlmostEqual(deep[0], 0, 6)
        self.assertAlmostEqual(deep[1], .01, 4)
        said["tracks"] = {"objects.stalk.shapes.grin": [[0, 0], [1, 1]]}
        with self.assertRaisesRegex(Problem, "No shape called grin"):
            Shot(said, {"stalk": self.made})

    def test_lips_part(self):
        from studio.shapes import Moves, upper
        mouth = SimpleNamespace(at=np.zeros(3), turn=np.eye(3), size=2., middle=lambda u: 0*u)
        places = np.array([[x, 0, z] for x in (-1., 0, 1) for z in (-.1, .1)])
        moves = Moves({"at": np.concatenate((places, places)), "move": [[0, 0, 1]]*6+[[0, 0, -1]]*6, "side": [1]*6+[2]*6, "reach": 3})
        lips = np.array([[0, 0, .05], [0, 0, -.05]])
        np.testing.assert_allclose(moves(lips, upper(mouth, lips))[0], [[0, 0, 1], [0, 0, -1]], atol=1e-6)
        cheek = np.column_stack((np.full(60, 3.5), np.zeros(60), np.linspace(-.6, .6, 60)))      # past the corner nothing tears
        self.assertLess(np.abs(np.diff(moves(cheek, upper(mouth, cheek))[0][:, 2])).max(), .06)

    def test_moves_come_from_a_file(self):
        from studio.schema import Problem
        from studio.sculpture import merge
        with tempfile.TemporaryDirectory() as home:
            file = Path(home)/"smile.npz"
            np.savez(file, at=np.zeros((4, 3)), move=np.ones((4, 3)))
            doc, _ = merge(STALK, {"shapes": {"smile": {"moves": str(file)}}})
            self.assertEqual(doc["shapes"], {"smile": {"moves": str(file.resolve())}})
            self.assertNotIn("shapes", merge(doc, {"shapes": {"smile": None}})[0])
            np.savez(file, at=np.zeros((4, 3)), move=np.ones((3, 3)))
            for wrong in ({"moves": str(file)}, {"moves": str(file)+"x"}, {"stretch": {}}, {"tint": {"a": {"at": [0, 0, 0]}}}, {"shift": {"chin": [0, 1]}}, 3):
                with self.subTest(wrong), self.assertRaises(Problem):
                    merge(STALK, {"shapes": {"smile": wrong}})


class Pictured(unittest.TestCase):
    """A figure from a picture is bent by the same bones as a sculpture. Its mesh brings its places on them along."""

    def stage(self, mesh, **place):
        from studio.direct import Stage
        stage = Stage(0, 1)
        stage.camera((3, -2, 1), (0, 0, .5), 30)
        stage.light((1, -.6, .8), 2, fog=0)
        stage.add(mesh, "#ffffff", **place)
        return stage

    def figure(self, angle):
        """A coloured tube turned as a whole, and what it is made of."""
        from studio.bones import BIND, Bent, outer, told
        from studio.sculpt import Figure, indices, rotate
        a, z = (m.ravel() for m in np.meshgrid(np.linspace(-np.pi, np.pi, 16), np.linspace(0, 1, 21)))
        normals = np.stack((np.cos(a), np.sin(a), 0*a), -1).astype("f4")
        points = normals*np.float32(.1); points[:, 2] = z
        rest = Figure(points, normals, np.tile(np.array([.8, .3, .1, 0, 0, -8], "f4"), (len(points), 1)), indices(21, 16).astype("u4").ravel())
        bind = np.zeros(len(points), BIND)
        bind["weight"][:, 0], bind["middle"][:, 2] = 65535, z
        turn, pivot = rotate(angle).astype(float), np.array([0, 0, .5])
        return Bent(rest, bind, told(turn[None], (pivot-turn@pivot)[None]), outer(points, bind, 1)), rest, pivot-turn@pivot

    def test_a_turned_figure_draws_like_its_mesh_turned(self):
        from ashen_core import Renderer
        figure, rest, moved = self.figure(50)
        pictures = []
        with Renderer(160, 90, 256, 1) as renderer:
            for mesh, place in ((figure, {}), (rest, dict(pos=moved, rot=(50, 0, 0))), (rest, {})):
                stage = self.stage(mesh, **place)
                pictures.append(renderer.render(stage.scene, stage.view).astype(int))
        bent, turned, still = pictures
        self.assertLess(np.abs(bent-turned).mean(), .1)
        self.assertGreater(np.abs(bent-still).mean(), 1)

    def test_its_corners_share_points_and_its_poses_one_buffer(self):
        """A film of one large figure filled a card of 8 GB. The picture is the same to the last bit."""
        from ashen_core import Renderer
        poses = [self.stage(self.figure(angle)[0]) for angle in (0, 25, 50)]
        for options in ({}, {"subframes": 4, "lighting": "reflections"}):
            seen = []
            for share in (True, False):
                with self.subTest(share=share, **options), Renderer(160, 90, 256, 1, **options) as renderer:
                    renderer._share = share
                    buffers = set()
                    for stage in poses:
                        seen.append(renderer.render(stage.scene, stage.view))
                        buffers.add(renderer._refilled.get("vertices"))
                    self.assertEqual(len(buffers), 1)
                    self.assertEqual(buffers != {None}, share)
                    if share:
                        self.assertLess(buffers.pop().size, renderer._refilled["index"].size*16/3)
            np.testing.assert_array_equal(seen[:3], seen[3:])
            self.assertTrue((seen[0] != seen[2]).any())


class Hairs(unittest.TestCase):
    def test_width_and_count_are_apart(self):
        from studio import hair as strands
        seen = []

        def ribbons(path, wide, color, **how):
            seen.append((len(path), float(np.mean(wide))))
            return SimpleNamespace(normals=np.zeros(3))

        locks = [[[0, 0, 0, .5], [0, 0, -5, .4], [0, 0, -9, .1]]]
        flat = lambda clay, part, q: (np.insert(q, 1, 0, axis=1), np.tile([0., -1, 0], (len(q), 1)))
        scalp = np.array([[-1., -6, 172], [1, -6, 172], [0, -4, 173]]), np.tile([0., 0, 1], (3, 1)), None, np.arange(3)
        with mock.patch.multiple(strands, ribbons=ribbons, faced=flat, clear=lambda clay, path, *more: path):
            for how in ({}, {"count": 300}, {"count": 300, "width": .005}):
                strands.brows(None, [.2, .1, .05], **how)
            for how in ({"count": 40000}, {"count": 10000}, {"count": 10000, "width": .01}):
                strands.hair(True, scalp, [.2, .1, .05], length=0, locks=locks, **how)
        brows, hair = np.array(seen[:3]), np.array(seen[3:])
        np.testing.assert_allclose(brows, [[5200, .0098], [600, .0098], [600, .005]])
        self.assertAlmostEqual(hair[1, 1]/hair[0, 1], 4**.82, 1)  # fewer strands are wider
        self.assertAlmostEqual(hair[2, 1]/.01, hair[0, 1]/.0145, 1)  # unless told how wide

    def test_guides_lead_the_hair(self):
        from studio import hair as strands
        from studio.schema import Problem
        from studio.sculpture import settings
        rng = np.random.default_rng(0)
        roots = np.column_stack((rng.uniform(-6, 6, 3000), rng.uniform(-2, 2, 3000), np.zeros(3000)))
        # Left of the middle it is drawn to the left, right of it to the right.
        lines = [[[x, 0, 0], [x*1.5, 0, 2], [x*3, 0, -8], [x*3, 0, -20]] for x in (-5, -2, 2, 5)]
        path, wide, tone = strands.guided(lines, roots, np.random.default_rng(1), wave=.3)
        np.testing.assert_allclose(path[:, 0], roots, atol=1e-6)
        self.assertEqual((len(wide), len(tone)), (3000, 3000))
        side = np.abs(roots[:, 0]) > 2
        self.assertGreater((np.sign(path[side, -1, 0]) == np.sign(roots[side, 0])).mean(), .97)
        self.assertLess(np.median(path[:, -1, 2]), -10)
        self.assertGreater(np.ptp(path[:, -1, 2]), 5)  # ends of many lengths
        step = np.linalg.norm(np.diff(path, axis=1), axis=2)
        self.assertLess(step.max(), 3*np.median(step)+.5)  # no strand jumps
        again = strands.guided(lines, roots, np.random.default_rng(1), wave=.3)[0]
        np.testing.assert_array_equal(path, again)
        for wrong in ([[[0, 0, 0]]], [[[0, 0], [1, 1]]], [[[0, 0, 0], [0, 0, 0]]], [3]):
            with self.subTest(wrong), self.assertRaises(Problem):
                settings("hair", {"grow": "hair", "guides": wrong})


class Actions(unittest.TestCase):
    def test_only_backends_that_draw_sculptures_offer_them(self):
        from studio.agent import GUIDE, act, offered
        from studio.headless import HeadlessStudio
        from studio.opengl import OpenGLStudio
        from studio.schema import Problem
        here = OpenGLStudio()
        self.assertIn("sculpt", offered(here))
        self.assertIn("sculpture", here.guide(GUIDE))
        self.assertIn("status", here.capabilities()["sculpting"])
        other = HeadlessStudio(None, None)
        self.assertNotIn("sculpt", offered(other))
        with self.assertRaisesRegex(Problem, "does not draw sculptures"):
            act("sculpt", {"sculpture": "cup"}, backend=other)

    def test_a_cup_from_words_to_sheet(self):
        from PIL import Image
        from studio import clay, sculpture
        from studio.agent import act
        from studio.opengl import OpenGLStudio
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(clay, "KEPT", Path(tmp) / "kept"), mock.patch.object(sculpture, "HOME", Path(tmp) / "made"):
            cup = {"cup": {"look": "gloss", "color": "#c24a3a", "wall": {"add": "limb", "path": [[0, 0, 4, 4], [0, 0, 9, 4.4]]},
                           "flat": {"cut": "plane", "at": [0, 0, 1], "away": [0, 0, -1]}}}
            out = act("sculpt", {"sculpture": "cup", "set": cup}, backend=OpenGLStudio())
            self.assertIn("step", out)
            json.dumps(out)
            with Image.open(out["look"]) as sheet:
                self.assertGreater(np.asarray(sheet.convert("RGB")).std(), 5)
