"""Checks for the headless Linux backend. Run with ./run.sh test."""
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

LINUX = Path(__file__).resolve().parents[1]
ROOT = LINUX.parent
ORIGINAL = ROOT / "Ashen Core" / "src" / "ashen_core"


REFERENCE = """
import sys
sys.path[:0] = [sys.argv[1], sys.argv[2]]
import gl
gl.install()
import numpy as np
from ashen_core import Renderer
from ashen_core.examples import SCENES
with Renderer(320, 180) as r:
    np.save(sys.argv[3], r.render(*SCENES["meridian"](2.5)))
"""


def original_render(path):
    """Render with the untouched rc6 Core package in a separate interpreter."""
    import subprocess
    subprocess.run([sys.executable, "-I", "-B", "-c", REFERENCE, str(LINUX), str(ORIGINAL.parent), str(path)],
                   check=True)
    return np.load(path)


def full_path():
    """The stock shader with a SURFACE hook that does nothing. It keeps the path without shortcuts as a reference."""
    from studio.direct import shader
    return shader({"GLSL_SURFACE": "// nothing"})


class Translation(unittest.TestCase):
    def test_metal_snippets(self):
        from studio.direct import metal_to_glsl
        text = metal_to_glsl("float3 bloom = 0; float2 q = in.position.xy; "
                             "float3 c = image.read(uint2(1,2)).rgb; half h = .5h; float4x4 m;")
        self.assertIn("vec3 bloom = vec3(0);", text)
        self.assertIn("vec2 q = fragIn.position.xy;", text)
        self.assertIn("imageRead(uvec2(1,2))", text)
        self.assertIn("float h = .5;", text)
        self.assertIn("mat4 m;", text)
        # GLSL 4.10 lets a const begin only with what the compiler knows. Metal's may be worked out while it draws.
        text = metal_to_glsl("const float near = view.a.x; const int n = 3; float w[n]; constexpr float k = 2.f;")
        self.assertNotIn("const float near", text)
        self.assertIn("const int n = 3;", text)
        self.assertIn("const float k = 2.f;", text)

    def test_glsl_hooks_win(self):
        from studio.direct import shader
        source = shader({"SKY": "sky = float3(1);", "GLSL_SKY": "sky = vec3(0.5);"})
        self.assertIn("sky = vec3(0.5);", source)
        self.assertNotIn("float3(1)", source)


class CoreRenderer(unittest.TestCase):
    def test_doctor(self):
        from ashen_core.cli import main
        self.assertEqual(main(["doctor"]), 0)

    def test_matches_original_renderer(self):
        """Plain Core scenes keep the rc6 shading and shadow filter."""
        from ashen_core import Renderer
        from ashen_core.examples import SCENES
        with Renderer(320, 180) as linux:
            ours = linux.render(*SCENES["meridian"](2.5)).astype(float)
        with tempfile.TemporaryDirectory() as folder:
            theirs = original_render(Path(folder) / "rc6.npy").astype(float)
        self.assertEqual(ours.shape, (180, 320, 3))
        self.assertLess(np.abs(ours - theirs).mean(), .5)

    def test_interleaved_film_layers(self):
        """Live dissolves start both frames before collecting either image."""
        from ashen_core import Renderer
        s = lighting_stage()
        pose = s.scene, s.view
        size = (96, 54, 128, 1)
        with Renderer(*size, lighting="gi", subframes=2) as reference:
            high = reference.render(*pose)
        with Renderer(*size, lighting="raster", subframes=2) as a:
            film = a.render(*pose)
            with Renderer(*size, lighting="gi", subframes=2) as b:
                for _ in range(2):
                    first = a.still(*pose)
                    second = b.submit([pose, pose], s.scene.surface_time)
                    np.testing.assert_array_equal(first(), film)
                    np.testing.assert_array_equal(second(), high)
                # Close the second renderer while the first is current.
                np.testing.assert_array_equal(a.render(*pose), film)
            b.close()
            with self.assertRaisesRegex(RuntimeError, "Renderer has been closed"):
                b.still(*pose)
            with self.assertRaisesRegex(RuntimeError, "Renderer has been closed"):
                b.submit([pose, pose], s.scene.surface_time)
            np.testing.assert_array_equal(a.render(*pose), film)

    def test_reflection_and_samples(self):
        from ashen_core import Renderer
        from ashen_core.examples import SCENES
        scene, camera = SCENES["meridian"](1.0)
        with Renderer(64, 36, 256, samples=1) as r:
            single = r.render(scene, camera)
        with Renderer(64, 36, 256, samples=4) as r:
            multi = r.render(scene, camera)
            self.assertEqual(r.device["backend"], "OpenGL")
        self.assertGreater(np.ptp(single), 32)
        self.assertLess(np.abs(single.astype(float) - multi).mean(), 12)

    def test_paint_uses_allocated_samples(self):
        from ashen_core import Renderer
        from studio.direct import Stage

        def draw(alpha):
            s = Stage(0,1)
            s.camera((0,-4,1), (0,0,1), 42)
            s.add("box", "#111177", (0,1,-1), (4,.1,3), emission=1)
            picture = np.full((16,16,4), [250,60,20,255], "u1")
            picture[:,:3,3] = alpha
            s.picture(picture, width=2, depth=0, glow=1)
            return r.render(s.scene, s.view, shadows=False)

        with Renderer(160,90,128,2,subframes=4) as r:
            opaque, cut = draw(255), draw(0)
            # Even if the driver promotes 2x to 4x, the solid portion of
            # the cutout must cover every sample of the blue background.
            center = np.s_[35:55,73:87]
            np.testing.assert_allclose(cut[center], opaque[center], atol=1)
            self.assertGreater(np.count_nonzero(cut != opaque), 100)
            # Independently count the samples passed by a fullscreen triangle.
            r.camera_target.use()
            query = r.ctx.query(samples=True)
            with query:
                r.empty.render(vertices=3)
            self.assertEqual(query.samples, r.width*r.height*r.device["samples"])
            self.assertEqual(r.ctx.error, "GL_NO_ERROR")

    def test_planar_mirror_keeps_single_sample_paint(self):
        from ashen_core import Renderer
        from studio.direct import Stage
        s = Stage(0,1)
        s.camera((0,-4,1.5), (0,0,.3), 52)
        s.water()
        s.picture(np.full((32,32,4), [250,60,20,128], "u1"), width=2, depth=0, glow=1)
        mirrors = []
        for samples in (1,4):
            with Renderer(160,90,128,samples,subframes=4) as r:
                r.render(s.scene, s.view, shadows=False)
                mirrors.append(r._mirror[0].read())
        self.assertTrue(mirrors[0] == mirrors[1])


class ShadowBatches(unittest.TestCase):
    def test_shadow_bounds_across_packed_meshes(self):
        from ashen_core.renderer import _bounds
        rng = np.random.default_rng(51)
        for width in (16, 19):
            # A grid of boxes, a mesh spanning several blocks, then short parts.
            # Put extrema on both ends of the long mesh and in its middle.
            sizes = [36]*256 + [3, 40002, 6, 36, 3]
            starts = np.cumsum(sizes) - sizes
            vertices = rng.random((sum(sizes), width), dtype=np.float32)
            vertices[starts[257], 0] = -10
            vertices[starts[257]+20000, 1] = 20
            vertices[starts[258]-1, 2] = -30
            for layout in (starts, np.array([0]), np.arange(0, len(vertices), 3)):
                with self.subTest(width=width, parts=len(layout)):
                    low, high = _bounds(vertices, layout)
                    np.testing.assert_array_equal(low, np.minimum.reduceat(vertices[:, :3], layout))
                    np.testing.assert_array_equal(high, np.maximum.reduceat(vertices[:, :3], layout))

    def test_shadow_bounds_for_short_swarms(self):
        from ashen_core.renderer import _bounds
        # Include a mixed batch averaging six corners and a partial final batch.
        sizes = [3]*1536 + [3, 9]*768 + [6]*1536 + [36] + [3]*1600
        starts = np.cumsum(sizes) - sizes
        for width in (16, 19):
            vertices = np.random.default_rng(width).normal(size=(sum(sizes), width)).astype("f4")
            for result, op in zip(_bounds(vertices, starts), (np.minimum, np.maximum)):
                expected = op.reduceat(vertices[:, :3], starts)
                self.assertEqual(result.tobytes(), expected.tobytes())

    def test_only_culled_casters_can_fill_gaps(self):
        from ashen_core.renderer import _runs
        sizes = np.array([3, 3, 3, 9, 3, 6, 3])
        starts = sizes.cumsum() - sizes
        visible = np.array([True, False, True, False, True, False, True])
        eligible = np.ones(7, bool)
        eligible[1] = False
        # The smallest gap is forbidden. Merge across the next smallest.
        self.assertEqual(_runs(visible, starts, sizes, 3, eligible), [(0, 3), (6, 3), (18, 12)])
        self.assertEqual(_runs(visible, starts, sizes, 1, eligible), [(0, 3), (6, 24)])
        self.assertEqual(_runs(visible, starts, sizes, 1, visible), _runs(visible, starts, sizes))

    def test_gap_boundaries_with_hidden_first_and_last_parts(self):
        from ashen_core.renderer import _runs
        sizes = np.full(15, 3)
        starts = sizes.cumsum() - sizes
        chosen = np.zeros(len(sizes), bool)
        chosen[[1, 2, 6, 9, 13]] = True
        eligible = np.ones_like(chosen)
        # The first and third gaps contain excluded parts. The middle
        # gap can be bridged, even with exclusions outside the draw.
        eligible[[0, 4, 12, 14]] = False
        self.assertEqual(_runs(chosen, starts, sizes, 1, eligible),
                         [(3, 6), (18, 12), (39, 3)])
        eligible[[4, 12]] = True
        self.assertEqual(_runs(chosen, starts, sizes, 1, eligible), [(3, 39)])

    def test_sun_membership_matches_map_windows(self):
        from ashen_core import Scene
        from ashen_core.renderer import _Sun
        rng = np.random.default_rng(42)
        spheres = rng.uniform((-40, -40, 0, .1), (40, 40, 4, 1), (500, 4))
        spheres[0] = (0, -2, 1, .2)
        sun = _Sun(np.array([-42, -42, -1]), np.array([42, 42, 5]), spheres, np.ones(len(spheres)))
        for eye in ((0, -3, 1), (5, -6, 3), (0, -200, 3)):
            base, levels, within = sun.fit(Scene(), np.array(eye), (0, 0, 0), 44, 16/9, 512, 1, 4)
            # Independently test each sphere against the final clip-space windows.
            xy = spheres[:, :3] @ base[:2, :3].T + base[:2, 3]
            reach = spheres[:, 3:] * np.linalg.norm(base[:2, :3], axis=1)
            expected = np.ones(len(spheres), np.uint8)
            for k, level in enumerate(levels[1:], 1):
                at = xy * level[:2] + level[2:]
                hit = (np.abs(at) < 1 + reach * level[:2]).all(axis=1)
                expected[hit] |= 1 << k
            np.testing.assert_array_equal(within, expected)

    def test_sun_budget_skips_only_redundant_fit(self):
        from unittest.mock import patch
        from ashen_core import Renderer
        s = lighting_stage()
        s.scene._static_token = object()
        with Renderer(96, 54, 128, 1, subframes=4) as r:
            sun = r._geometry(s.scene, True).sun
            with patch.object(sun, "fit", wraps=sun.fit) as fit:
                r._work = 4 * 6 * sun.triangles.sum()
                r.render(s.scene, s.view)
                self.assertEqual(r._sun_parts, 4)
                self.assertEqual(fit.call_count, 4)
                fit.reset_mock()
                r._work = 1
                r.render(s.scene, s.view)
                self.assertEqual(r._sun_parts, 1)
                self.assertEqual(fit.call_count, 1)

    def test_sun_maps_follow_emitter_and_shadow_settings(self):
        from ashen_core import Renderer
        token = object()

        def pose(power=2, radius=0):
            s = lighting_stage()
            s.light(power=power, area_radius=radius, area_position=(-2,-1,3), air=.75)
            s.lamp((.9,-.6,1.4), "#fb8533", 4)
            s.scene._static_token = token
            return s.scene, s.view

        lamp, area, sun = pose(0), pose(radius=.2), pose()
        sequence = [(lamp,lamp), (area,area), (lamp,sun), (sun,area), (sun,sun), (area,lamp)]
        source = full_path()
        for mode in ("raster", "gi"):
            options = dict(lighting=mode, gi_samples=1, subframes=2)
            with self.subTest(mode=mode):
                with Renderer(97,55,128,1,source=source,**options) as full:
                    self.assertEqual(full.shadow.size, (384,256))
                    full._work = 1
                    reference = [full.expose(poses, 0.) for poses in sequence]
                with Renderer(97,55,128,1,**options) as r:
                    r._work = 1
                    r.render(*sun, shadows=False)
                    self.assertIsNone(r.shadow_target)
                    self.assertIsNone(r.lamp_maps)
                    atlas = None
                    for i, (poses, expected) in enumerate(zip(sequence, reference)):
                        np.testing.assert_array_equal(r.expose(poses, 0.), expected)
                        self.assertIsNotNone(r.lamp_maps)
                        if i < 2:
                            self.assertIsNone(r.shadow_target)
                        elif i == 2:
                            atlas = r.shadow_target
                            self.assertEqual(atlas.size, (384,128))
                        else:
                            self.assertIs(r.shadow_target, atlas)
                    self.assertEqual(r.ctx.error, "GL_NO_ERROR")

    def test_sun_tiles_follow_camera_and_reuse_larger_layout(self):
        from ashen_core import Renderer
        s = lighting_stage()
        s.scene._static_token = object()
        s.light(air=.75, softness=0)
        poses = []
        for distance in (8, 4, 3, 2, 8, 1.5, 1, 4):
            s.camera((0,-distance,1.2), (0,.6,.4), 50)
            poses.append(s.view)
        source = full_path()
        for mode in ("raster", "gi"):
            options = dict(lighting=mode, gi_samples=1, subframes=2)
            with self.subTest(mode=mode):
                with Renderer(160,90,128,1,source=source,**options) as full:
                    expected = [full.render(s.scene, camera) for camera in poses]
                with Renderer(160,90,128,1,**options) as r:
                    for i, camera in enumerate(poses):
                        actual = r.render(s.scene, camera)
                        shape = ((1,1),(2,1),(3,1),(3,1),(3,1),(3,1),(3,2),(3,2))[i]
                        self.assertEqual(r.shadow.size, tuple(128*n for n in shape))
                        self.assertEqual(r.slopes.size, r.shadow.size)
                        np.testing.assert_array_equal(actual, expected[i])
                    self.assertEqual(r.ctx.error, "GL_NO_ERROR")

    def test_frozen_geometry_follows_moving_sun(self):
        from ashen_core import Renderer
        from studio.direct import Stage
        token = object()
        poses = []
        for sign in (-1, 1):
            s = Stage(0, 1)
            s.camera((0, -7, 4), (0, 0, .5), 45)
            s.add("box", "#cccccc", (0, 0, -.1), (5, 5, .1))
            s.add("box", "#dd7111", (0, 0, .7), (.22, .22, .7))
            s.light(direction=(sign*1.5, -.8, 1), power=3, softness=0, ambient=.14)
            s.scene._static_token = token
            poses.append((s.scene, s.view))
        with Renderer(160, 90, 256, 1, subframes=2) as r:
            r._work = 1  # Force both subframes into one shadow budget interval.
            actual = r.expose(poses, 0)
            for scene, _ in poses:
                scene._static_token = None
            np.testing.assert_array_equal(actual, r.expose(poses, 0))

    def test_noncasters_do_not_move_sun_maps(self):
        from ashen_core import Renderer
        from studio.direct import Stage

        def pose(x, extra):
            s = Stage(0, 1)
            s.camera((x, -.1, 0), (x, 3.9, -1.35), 44)
            s.light(direction=(.7, -.3, .8), power=3, ambient=.14, fog=0, softness=0)
            s.add("box", "#e9e5db", (x, 3.9, -2.1), (80, 80, .2))
            if extra:
                # Behind the camera, between the floor and posts in draw order.
                s.add("box", "#ffffff", (x, -12, 1), 1, shadow=False)
            for i in range(-4, 5):
                s.add("box", "#843812", (x+i*.53, 3.9, -1.9), (.14, .14, 2.0))
            return s.scene, s.view

        with Renderer(160, 90, 128, 1, subframes=4) as r:
            for x in (0, 5000):
                with self.subTest(x=x):
                    expected = r.render(*pose(x, False))
                    np.testing.assert_array_equal(r.render(*pose(x, True)), expected)

    def test_camera_changes_within_one_sun_sample(self):
        from unittest.mock import patch
        from ashen_core import Renderer
        s = lighting_stage()
        s.add("box", "#555555", (60, 60, 0), 1)
        s.light(direction=(1.5, -.8, 1), power=3, softness=0, ambient=.14, air=.25)

        def pose(distance=3, fov=50):
            s.camera((0, -distance, 1.2), (0, .6, .4), fov)
            return s.scene, s.view

        with Renderer(320, 180, 128, 4, subframes=4) as r:
            r._work = 1  # One sun sample spans both views.
            for first, second in [(pose(9), pose()), (pose(fov=95), pose(fov=24))]:
                poses = [first, first, second, second]
                s.scene._static_token = object()
                with patch.object(r, "_cast", wraps=r._cast) as cast:
                    actual = r.expose(poses, 0)
                    cached = cast.call_count
                    cast.reset_mock()
                    s.scene._static_token = None
                    np.testing.assert_array_equal(actual, r.expose(poses, 0))
                    self.assertLess(cached, cast.call_count)

    def test_camera_move_reuses_only_unchanged_sun_maps(self):
        from unittest.mock import patch
        from ashen_core import Renderer
        s = lighting_stage()
        s.add("box", "#555555", (80, 80, 0), 1)
        s.scene._static_token = object()
        with Renderer(160, 90, 256, 1) as r, patch.object(r, "_cast", wraps=r._cast) as cast:
            r.render(s.scene, s.view)
            count = cast.call_count
            self.assertGreater(count, 1)
            s.camera((2, -3, 1.2), (0, .6, .4), 50)
            moved = r.render(s.scene, s.view)
            self.assertGreater(cast.call_count, count)
            self.assertLess(cast.call_count, 2*count)
            s.scene._static_token = None
            np.testing.assert_array_equal(moved, r.render(s.scene, s.view))

    def test_bulb_faces_match_individual_projections(self):
        from ashen_core.renderer import _lamp_faces
        to = np.random.default_rng(172).normal(size=(1024, 3))
        directions = [axis*sign for axis in np.eye(3) for sign in (1, -1)]
        for aim in (None, np.array([.36, .48, -.8, .7]), np.array([0., .28, .96, .8]),
                    np.array([.12, -.04, -np.sqrt(.984), .6]), np.array([0., 0., 1., .9])):
            faces = list(_lamp_faces(to, aim))
            expected = directions if aim is None else [aim[:3]]
            self.assertEqual(len(faces), len(expected))
            for (way, right, up, wide, depth, across), direction in zip(faces, expected):
                np.testing.assert_array_equal(way, direction)
                pole = (0., 0., 1.) if abs(direction[2]) < .98 else (0., 1., 0.)
                horizontal = np.cross(pole, direction)
                horizontal /= np.linalg.norm(horizontal)
                np.testing.assert_array_equal((right, up), (horizontal, np.cross(direction, horizontal)))
                np.testing.assert_array_equal(depth, to @ direction)
                np.testing.assert_array_equal(across, np.maximum(abs(to @ right), abs(to @ up)))

    def test_lamp_far_plane_encloses_only_shadow_casters(self):
        from ashen_core import Renderer
        stage = lighting_stage()
        stage.light(power=0)
        stage.add("box", "#ffffff", (2000, 0, 0), (1, 1, 1), shadow=False)
        stage.add("box", "#ffffff", (-20, 3, 5), (.25, .75, 2))
        stage.lamp((0, 0, 2), aim=(0, 0, 0))
        stage.lamp((4, -2, 3))
        stage.scene._static_token = object()
        with Renderer(96, 54, 128, 1) as r:
            r.render(stage.scene, stage.view)
            geometry = r._geometry(stage.scene, True)
            casters = geometry.spheres[geometry.shades]
            _, shade, settings = r._lamplit
            expected = max((np.linalg.norm(casters[:, :3]-p, axis=1) + casters[:, 3]).max()
                           for p in shade[:2, :3])
            self.assertAlmostEqual(settings[3], 1.01*expected)

    def test_empty_bulb_faces_clear_without_caster_draws(self):
        from unittest.mock import patch
        from ashen_core import Renderer
        from studio.direct import Stage

        def draw(z):
            stage = Stage(0, 1)
            stage.camera((0, -5, 2), (0, 0, 0), 40)
            stage.light(power=0)
            stage.lamp((0, 0, z), power=4)
            stage.add("box", "#ffffff", (0, 0, 0), (.5, .5, .5))
            stage.add("box", "#ffffff", (3, 0, 3), (.5, .5, .5), shadow=False)
            r.render(stage.scene, stage.view)
            depth = np.frombuffer(r.lamp_maps.read(), "f4").reshape(r._lamp_side, 6, r._lamp_side)
            return (depth < 1).any(axis=(0, 2)).tolist()

        with Renderer(96, 54, 128, 1, subframes=4) as r:
            # Move the bulb from below to above. The old +Z map must clear,
            # and the excluded box on +X should never start a caster pass.
            self.assertEqual(draw(-3), [False]*4+[True, False])
            with patch.object(r, "_cast", wraps=r._cast) as cast:
                self.assertEqual(draw(3), [False]*5+[True])
                self.assertEqual(cast.call_count, 4)

    def test_lamp_depth_survives_large_world_translations(self):
        from ashen_core import Renderer
        from studio.direct import Stage

        def draw(k, spot):
            # Binary fractions keep the mesh coordinates exact after translation.
            s = Stage(0, 1)
            s.camera((k, k-4, k+3), (k, k, k), 45)
            s.light(power=0, ambient=.015, fog=0)
            s.lamp((k-2, k, k+2), "#ffffff", power=8, radius=.03125,
                   aim=(k, k, k) if spot else None, spread=85)
            s.add("box", "#bbbbbb", (k, k, k-.125), (8, 8, .125), roughness=.95)
            s.add("box", "#ff9900", (k-1, k, k), (.25, .5, 1))
            r.render(s.scene, s.view)
            return np.frombuffer(r.lamp_maps.read(), "f4")

        with Renderer(160, 90, 256, 1, subframes=4) as r:
            for spot in (False, True):
                with self.subTest(spot=spot):
                    reference = draw(0, spot)
                    self.assertLess(reference.min(), .999)
                    np.testing.assert_array_equal(draw(16384, spot), reference)

    def test_small_lights_keep_nearby_blockers(self):
        from ashen_core import Renderer
        from studio.direct import Stage

        def draw(kind, casts):
            s = Stage(0, 1)
            s.camera((0, -3, 2.7), (0, 0, 0), 40)
            if kind == "area":
                s.light(power=3, ambient=.015, fog=0, area_position=(0, 0, 1), area_radius=.001)
            else:
                s.light(power=0, ambient=.015, fog=0)
                s.lamp((0, 0, 1), "#ffffff", power=1.2, radius=.001,
                       aim=(0, 0, 0) if kind == "spot" else None, spread=95)
            # A larger bulb shares the atlas but uses its own clipping distance.
            s.lamp((2, 1, 1.5), "#6699ff", power=.6, radius=.04)
            s.add("box", "#bbbbbb", (0, 0, -.1), (6, 6, .1), roughness=.95)
            s.add("box", "#555555", (0, 0, .987), (.005, .005, .001), shadow=casts)
            return r.render(s.scene, s.view).astype(float)

        with Renderer(160, 90, 256, 1, lighting="gi", gi_samples=4, subframes=4) as r:
            for kind in ("bulb", "spot", "area"):
                with self.subTest(kind=kind):
                    difference = draw(kind, False) - draw(kind, True)
                    self.assertGreater(difference[42:48, 75:85].mean(), 80)
                    self.assertLess(np.abs(difference[42:48, 30:40]).mean(), 1)

    def test_small_lamp_preserves_depth_precision_at_distance(self):
        from ashen_core import Renderer
        from studio.direct import Stage
        s = Stage(0, 1)
        s.camera((0, -100, 100), (0, 0, 0), 38, near=10, far=2000)
        s.light(power=0, ambient=.02, fog=0)
        s.lamp((0, 0, 100), "#ffffff", power=10000, radius=.001)
        floor = s.add("box", "#bbbbbb", (0, 0, -10), (300, 300, 10), roughness=.95)
        s.add("box", "#111111", (0, 1000, 0), (.1, .1, .1))
        with Renderer(160, 90, 256, 1, lighting="gi", gi_samples=4, subframes=4) as r:
            lit = r.render(s.scene, s.view).astype(float)
            floor.casts_shadow = False
            reference = r.render(s.scene, s.view)
            self.assertLess(np.abs(lit - reference).mean(), .1)

    def test_lamp_color_reuses_depth_but_motion_redraws(self):
        from unittest.mock import patch
        from ashen_core import Renderer
        stage = lighting_stage()
        stage.light(power=0, ambient=.02)
        stage.scene._static_token = object()

        def draw(x, color, power):
            stage.scene.lamps = []
            stage.lamp((x,-.5,1.5), color, power=power)
            return r.render(stage.scene, stage.view)

        with Renderer(160,90,128,1,subframes=2) as r, patch.object(r, "_cast", wraps=r._cast) as cast:
            r._work = 1  # Both subframes share one shadow sample.
            first = draw(1, "#ff8822", 1)
            self.assertEqual(cast.call_count, 6)
            changed = draw(1, "#22ccff", 5)
            self.assertEqual(cast.call_count, 6)
            self.assertGreater(np.abs(first.astype(int)-changed).mean(), 1)
            moved = draw(-1, "#22ccff", 5)
            self.assertEqual(cast.call_count, 12)
            stage.scene._static_token = None
            np.testing.assert_array_equal(changed, draw(1, "#22ccff", 5))
            np.testing.assert_array_equal(moved, draw(-1, "#22ccff", 5))

    def test_lamp_maps_follow_the_pose(self):
        from ashen_core import Renderer
        from ashen_core.renderer import ROW, ROWS

        def pose(count, spot, area=False):
            s = lighting_stage()
            s.light(power=1, area_position=(0, -1, 3), area_radius=.2 if area else 0)
            for j in range(count):
                s.lamp((j*.2-1, -1, 2), aim=(0, 0, 0) if spot else None)
            return s.scene, s.view

        with Renderer(96, 54, 128, 1, subframes=2) as r:
            spot = pose(1, True)
            first = r.render(*spot)
            self.assertEqual(r.lamp_maps.size, (r._lamp_side, r._lamp_side))
            r.render(*pose(1, False))
            self.assertEqual(r.lamp_maps.size, (6*r._lamp_side, r._lamp_side))
            for a, b in ((pose(9, True), pose(9, False)), (pose(8, False), pose(8, False, True))):
                r.expose([a, b], 0)
                # The last pose needs 54 maps. One bulb must remain unshadowed.
                self.assertEqual(len(r._turns[2]), 1)
                self.assertEqual(r.lamp_maps.size, (ROW*r._lamp_side, ROWS*r._lamp_side))
            full = r.lamp_maps
            np.testing.assert_array_equal(first, r.render(*spot))
            self.assertIs(full, r.lamp_maps)

    def test_spotlight_motion_and_flashes_in_dust(self):
        from ashen_core import Renderer
        from studio.direct import Stage

        def pose(x, power):
            s = Stage(0, 1)
            s.camera((0, -3, 1), (0, 0, 1), 42)
            s.light(power=0, ambient=0, fog=0, horizon=(0,)*3, zenith=(0,)*3, air=4)
            if power:
                s.lamp((-.7, 0, 1.9), "#44b5ff", power=power, radius=.04,
                       aim=(x, 0, 0), spread=42, air=3)
            return s.scene, s.view

        off, flash, steady = pose(.6, 0), pose(.6, 10), pose(.6, 5)
        for count in (8, 24):
            with self.subTest(count=count), Renderer(96, 54, 256, 1, lighting="gi",
                                                     gi_samples=2, bloom=0, subframes=count) as r:
                def draw(poses):
                    return r.expose(poses, 0, shadows=False).astype(int)

                # Equal energy over the exposure, including alternating flashes.
                reference = draw([steady]*count)
                self.assertGreater(reference.mean(), 10)
                for poses in ([flash]*(count//2) + [off]*(count//2), [flash, off]*(count//2)):
                    self.assertLess(np.abs(draw(poses)-reference).mean(), .9)
                # Reversing the same sweep should keep its integrated shape.
                sweep = [pose(x, 5) for x in np.linspace(-1.3, 1.3, count)]
                self.assertLess(np.abs(draw(sweep)-draw(sweep[::-1])).mean(), 1.6)

    def test_tube_samples_cover_the_exposure(self):
        from ashen_core.renderer import _tube_stride
        for count in range(1, 129):
            samples = count * (16 if count <= 2 else 4 if count <= 8 else 1)
            stride = _tube_stride(count)
            self.assertEqual(len({i*stride % samples for i in range(samples)}), samples)
            if samples % 7:
                self.assertEqual(stride, 7)

    def test_tube_in_dust_avoids_repeated_positions(self):
        from ashen_core import Renderer
        from studio.direct import Stage

        def pose(extra=False):
            s = Stage(0, 1)
            s.camera((0, -3, 1), (0, 0, 1), 42)
            s.light(power=0, ambient=0, fog=0, horizon=(0,)*3, zenith=(0,)*3, air=7)
            if extra:
                s.lamp((3, -1, 2), power=4, air=0)
            s.lamp((-1.7, 0, 1.4), "#44b5ff", power=.65, radius=.03, to=(1.7, 0, 1.4), air=2)
            return s.scene, s.view

        def renderer(count):
            return Renderer(96, 54, 256, 1, lighting="gi", gi_samples=2, bloom=0, subframes=count)

        with renderer(32) as r:
            reference = r.render(*pose(), shadows=False).astype(int)
            self.assertGreater(reference.mean(), 30)
        # A fixed step of seven sampled only two positions with 14 subframes
        # and four positions with seven subframes and four looks per subframe.
        for count in (7, 14):
            with self.subTest(count=count), renderer(count) as r:
                actual = r.render(*pose(), shadows=False)
                self.assertLess(np.abs(actual-reference).mean(), 3)
                np.testing.assert_array_equal(actual, r.render(*pose(True), shadows=False))

    def test_dark_lamps_do_not_take_shadow_turns(self):
        from ashen_core import Renderer
        from studio.direct import shader

        def pose(extra, power):
            s = lighting_stage()
            s.light(power=0, area_radius=.4 if extra else 0, air=.3)
            if extra:
                for i in range(7):
                    s.lamp((i-3, -1, 2), power=0)
                s.lamp((0, 0, 1), "#000000", power=3)
            if power:
                s.lamp((-.8, -.5, 2), "#ff9123", power, radius=.12, to=(.5, .2, 1.8))
            return s.scene, s.view

        for source in (None, shader({}).encode()):
            with self.subTest(script=source is not None), Renderer(96, 54, 128, 1, subframes=8, source=source) as r:
                r.render(*pose(True, 0))
                self.assertIsNone(r.lamp_maps)
                powers = (3, 2, 1, 0, 0, 1, 2, 3)
                expected = r.expose([pose(False, p) for p in powers], 0)
                actual = r.expose([pose(True, p) for p in powers], 0)
                np.testing.assert_array_equal(actual, expected)
                self.assertEqual(r.lamp_maps.size, (6*r._lamp_side, r._lamp_side))

    def test_shadow_priority_follows_brightness_within_one_turn(self):
        from ashen_core import Renderer

        def pose(bright, order=(0, 1)):
            s = lighting_stage()
            s.light(power=0, ambient=.025)
            for i in range(7):
                s.lamp((i-3, 2, 2), power=.08)
            for j in order:
                s.lamp((1.65 if j else -1.65, -.7, 2.4), power=9 if j == bright else .001)
            return s.scene, s.view

        a, b = pose(0), pose(1)
        with Renderer(96, 54, 128, 1, subframes=2) as r:
            # Listing the brighter bulb first should give the same shadows.
            expected = r.expose([a, pose(1, (1, 0))], 0)
            actual = r.expose([a, b], 0)
            np.testing.assert_array_equal(actual, expected)
            self.assertEqual(r._turns[2], [7])
        with Renderer(96, 54, 128, 1, subframes=8) as r:
            # Each group is weighted for its share of the whole exposure.
            r.expose([a, b]*4, 0)
            self.assertIn(8, r._turns[1][1])
            self.assertEqual(r._turns[4], [7])

    def test_faint_lamp_switch_does_not_pulse_the_key_light(self):
        from ashen_core import Renderer

        def pose(extra):
            s = lighting_stage()
            s.light(power=0, ambient=.025)
            s.lamp((-1.65, -.7, 2.4), "#4099ff", power=6, radius=.001)
            for j in range(8):
                s.lamp((j-3, 2, 2), power=.00001 if j < 7 or extra else 0)
            return s.scene, s.view

        a, b = pose(False), pose(True)
        with Renderer(96, 54, 128, 1, subframes=8) as r:
            reference = r.render(*a).astype(float)
            for pair in ([a, b], [b, a]):
                actual = r.expose(pair*4, 0)
                # Slight differences remain in the sampled shadow edges.
                self.assertLess(np.abs(actual-reference).mean(), .1)

    def test_steady_soft_shadows_keep_all_sample_positions(self):
        from ashen_core import Renderer
        from studio.direct import Stage

        def pose(kind, extra):
            s = Stage(0, 1)
            s.camera((0, -6, 4), (0, 0, .25), 42)
            pos = (-1.65, -.7, 2.4)
            area = kind == "area"
            s.light(power=6 if area else 0, ambient=.025, fog=0,
                    area_radius=.48 if area else 0, area_position=pos)
            s.add("box", "#bdc5d6", (0, 0, -.125), (5, 5, .125), roughness=.92)
            s.add("box", "#b94e18", (0, 0, .8), (.3, .32, .8), roughness=.8)
            if not area:
                s.lamp(pos, "#6ecbff", power=6, radius=.04 if kind == "tube" else .48,
                       to=(-1.65, 1.9, 2.4) if kind == "tube" else None)
            # Identical dim bulbs give both turns the same lamp bytes. The
            # shadow cache must still distinguish the steady emitter's poses.
            for _ in range(7 + extra):
                s.lamp((0, 2, 2), power=.00001, radius=.001)
            s.scene._static_token = object()
            return s.scene, s.view

        with Renderer(128, 72, 256, 1, lighting="gi", gi_samples=2, subframes=8) as r:
            for kind in ("tube", "bulb", "area"):
                with self.subTest(kind=kind):
                    reference = r.render(*pose(kind, False)).astype(int)
                    actual = r.render(*pose(kind, True))
                    self.assertEqual(len(r._turns[1]), 2)
                    # The turns visit the points of a lamp in another order. Repeating them gives .04 or more.
                    self.assertLess(np.abs(actual-reference).mean(), .035)

    def test_steady_lamps_leave_room_for_whole_bulbs(self):
        from ashen_core.renderer import _steady_lamps
        # Two bright spots, fourteen bulbs and ten dim spots fill two
        # turns exactly. Removing two dim spots lets both bright ones repeat.
        maps = np.array([1]*2 + [6]*14 + [1]*8)
        power = np.array([8, 7]+[1]*22)
        sets = [list(range(9))+[16, 17, 18, 19], list(range(9, 16))+[20, 21, 22, 23]]
        steady, groups = _steady_lamps(sets, maps, 48, power)
        self.assertEqual(steady, [0, 1])
        self.assertEqual(sorted(steady+groups[0]+groups[1]), list(range(24)))
        for group in groups:
            self.assertEqual(maps[steady+group].sum(), 48)
        self.assertEqual(_steady_lamps(sets, maps, 48, np.ones(24)), ([], sets))
        # One extra six-face bulb leaves no room for even one steady spot.
        maps = np.array([1]+[6]*15)
        sets = [list(range(8)), list(range(8, 16))]
        self.assertEqual(_steady_lamps(sets, maps, 48, power), ([], sets))

    def test_custom_shader_keeps_dark_lamp_slots(self):
        from ashen_core import Renderer
        from studio.direct import shader
        s = lighting_stage()
        s.light(power=0, ambient=0)
        source = shader({"GLSL_MATERIAL": "aglow = vec3(view.room.x);"})
        with Renderer(96, 54, 128, 1, subframes=4, source=source) as r:
            empty = r.render(s.scene, s.view)
            s.lamp((0, 0, 2), power=0)
            lit = r.render(s.scene, s.view)
            self.assertGreater(lit.mean(), empty.mean()+10)

    def test_shadow_flags_survive_draw_order(self):
        from ashen_core import Renderer
        from studio.direct import Stage

        def draw(order, lamp):
            s = Stage(0, 1)
            s.camera((0, -8, 5), (0, 0, .25), 38)
            s.light(direction=(.55, .35, 1), power=0 if lamp else 3, ambient=.12, fog=0, softness=0)
            if lamp:
                s.lamp((2, 1, 5), "#ffffff", power=30, radius=.02)
            s.add("box", "#ececec", (0, 0, -.1), (12, 10, .1))
            for j in order:
                pos = ((j % 15 - 7)*.5, (j // 15 - 3.5)*.65, 0)
                s.add("box", "#245387" if j % 2 else "#ec8032", pos, (.105, .105, .46), shadow=j % 2 == 0)
            return renderer.render(s.scene, s.view).astype(float)

        # Alternating casters and non-casters gives 60 ranges, above the batching target of 48.
        with Renderer(160, 90, 512, 1, subframes=2) as renderer:
            for lamp in (False, True):
                with self.subTest(lamp=lamp):
                    grouped = draw(sorted(range(120), key=lambda j: j % 2), lamp)
                    interleaved = draw(range(120), lamp)
                    self.assertLess(np.abs(grouped - interleaved).max(), 3)

    def test_low_lamp_does_not_shadow_the_floor_with_itself(self):
        from ashen_core import Renderer
        from studio.direct import Stage

        def draw(aim, casts, box=False):
            s = Stage(0, 1)
            s.camera((0, -4, 3), (0, 0, 0), 45)
            s.light(power=0, ambient=.015, fog=0)
            s.lamp((-3, 0, .35), "#ffffff", power=12, radius=.025, aim=aim, spread=85)
            s.add("box", "#bbbbbb", (0, 0, -.1), (12, 12, .1), roughness=.95, shadow=casts)
            # Keep the same lamp maps and far plane even without the floor caster.
            s.add("box", "#111111", (0, 30, 0), (.1, .1, .1))
            if box:
                s.add("box", "#777777", (-1, 0, 0), (.18, .4, .6))
            return r.render(s.scene, s.view).astype(float)

        with Renderer(160, 90, 256, 1, lighting="gi", gi_samples=4, subframes=4) as r:
            for aim in (None, (0, 0, 0)):
                with self.subTest(aim=aim):
                    reference = draw(aim, False)
                    floor = draw(aim, True)
                    self.assertLess(np.abs(floor - reference).mean(), .1)
                    # The region right of the box must still fall in shadow.
                    blocked = draw(aim, True, box=True)
                    self.assertGreater((floor - blocked)[40:50, 80:105].mean(), 15)


class Shots(unittest.TestCase):
    def test_observatory_hooks_compile_and_draw(self):
        from ashen_core import Renderer
        from studio.direct import Script
        shot = Script(str(ROOT / "examples" / "observatory.py"))
        scene, camera = shot.frame(3.0)
        with Renderer(160, 90, 256, 1, source=shot.source) as r:
            rgb = r.render(scene, camera)
        luma = rgb @ [.2126, .7152, .0722]
        self.assertGreater(luma.std(), 10)
        self.assertGreater(np.percentile(luma, 95), 80)

    def test_swarm_matches_single_objects(self):
        """A swarm draws like the same copies added one by one, and hooks can read in.local."""
        from ashen_core import Renderer
        from studio.direct import Stage, shader
        from studio.swarm import turns
        places = np.array([(-1.2, 0, .6), (0, .5, .9), (1.3, -.2, .5)])
        sizes, angles = np.array([(.5, .4, .6), (.7, .7, .3), (.3, .6, .5)]), np.radians([10, 75, 200])
        spin = turns(np.tile([0, 0, 1.], (3, 1)), angles)
        crowd, single = Stage(0, 1), Stage(0, 1)
        crowd.swarm("box", places, spin, sizes, "#cc7722", name="crowd", metallic=.3, emission=.1)
        for place, size, angle in zip(places, sizes, np.degrees(angles)):
            single.add("box", "#cc7722", place, size, (0, 0, angle), metallic=.3, emission=.1)
        for stage in (crowd, single):
            stage.camera((0, -5, 2), (0, 0, .5), 45)
            stage.water(0, 20)
        source = shader({"SURFACE": "rgb *= .5+.5*abs(in.local);"})
        for options in ({}, {"source": source}):
            with Renderer(160, 90, 256, 1, **options) as r:
                a, b = (r.render(s.scene, s.view).astype(int) for s in (crowd, single))
            self.assertGreater(a.std(), 10)
            self.assertLess(np.abs(a-b).mean(), .05)

    def test_move_hook_moves_only_its_tag(self):
        """Lifting tag 1 in the vertex shader matches lifting the object itself."""
        from ashen_core import Renderer
        from studio.direct import Stage, shader
        def stage(height):
            s = Stage(0, 1)
            s.camera((0, -5, 2), (0, 0, .5), 45)
            s.add("box", "#cc7722", (-.8, 0, height), .5, tag=1, shadow=False)
            s.add("box", "#2277cc", (.8, 0, .2), .5, tag=2, shadow=False)
            return s.scene, s.view
        source = shader({"MOVE": "if (tag == 1.f) at += float3(0, 0, .6f);"})
        with Renderer(160, 90, 256, 1) as r:
            low, high = (r.render(*stage(z)).astype(int) for z in (.2, .8))
        with Renderer(160, 90, 256, 1, source=source) as r:
            moved = r.render(*stage(.2)).astype(int)
        self.assertGreater(np.abs(high-low).mean(), 1)
        self.assertLess(np.abs(moved-high).mean(), .05)

    def test_material_hook_lamps_and_mark(self):
        """MATERIAL runs before the light, lamps reach a dark room and POST reads the mask."""
        from ashen_core import Renderer
        from studio.direct import Stage, shader
        def draw(hooks=None, power=0, **options):
            s = Stage(0, 1)
            s.camera((0, -5, 1), (0, 0, 1), 40)
            s.light(power=0, ambient=0, fog=0, horizon=(0, 0, 0), zenith=(0, 0, 0))
            s.add("box", "#ffffff", (0, 1, 0), (4, .1, 3), tag=1)
            if power:
                s.lamp((0, -1, 1), "#ff8000", power)
            with Renderer(96, 54, 256, 1, source=shader(hooks) if hooks else None, **options) as r:
                return r.render(s.scene, s.view).astype(float)[27, 48]
        self.assertLess(draw().max(), 8)
        lit = draw(power=2)
        self.assertGreater(lit[0], lit[2]+40)
        for options in ({}, dict(subframes=2, bloom=0), dict(subframes=2, lighting="gi", gi_samples=1)):
            glow = draw({"MATERIAL": "if (tag == 1.f) { unlit = true; base = onScreen(float3(.2f, .5f, .1f), view); }"}, **options)
            self.assertLess(np.abs(glow-255*np.array([.2, .5, .1])**(1/2.2)).max(), 4)
            mask = draw({"SURFACE": "mark = 1.f;", "POST": "color = float3(mark, 1.f-image.read(xy).a, 0);"}, **options)
            self.assertLess(np.abs(mask-(255, 255, 0)).max(), 2)

    def test_focus_and_area_light_follow_the_scene(self):
        from ashen_core import Renderer
        from studio.direct import Stage
        def draw(focus=None, radius=0, **options):
            s = Stage(0, 1)
            s.camera((0, -4, 1), (0, 0, 1), 40, focus=focus)
            s.light(area_position=(2, -2, 3), area_radius=radius, power=2)
            for k in range(9):
                s.add("box", "#ffffff" if k % 2 else "#202020", (.25*k-1, 0, 0), (.125, .1, 2))
            with Renderer(160, 90, 256, 1, **options) as r:
                return r.render(s.scene, s.view).astype(float)
        lens = dict(subframes=8, aperture=80)
        pinhole = draw(subframes=8)
        blur = lambda focus: np.abs(draw(focus, **lens)-pinhole).mean()
        self.assertLess(3*blur(3.9), blur(1.2))
        self.assertGreater(np.abs(draw()-draw(radius=.5)).mean(), 5)

    def test_hook_errors_point_at_the_line(self):
        from ashen_core import Renderer
        from studio.direct import shader
        source = shader({"GLSL_SKY": "sky = undefinedThing;"})
        with self.assertRaises(RuntimeError) as caught:
            Renderer(8, 8, 8, 1, source=source)
        self.assertIn("undefinedThing", str(caught.exception))


class Studio(unittest.TestCase):
    def test_subject_focus_opens_the_lens_unless_overridden(self):
        import json
        from studio import render
        from studio.opengl import OpenGLStudio
        from studio.scene import Shot
        from unittest.mock import patch
        from PIL import Image

        data = json.loads((ROOT/"examples/start.json").read_text())
        data["camera"]["focus"] = "orb"
        data["objects"]["orb"]["position"] = [.7,-4,1.8]
        shot = Shot(data)
        scene, _ = shot.frame(0)
        backend = OpenGLStudio()

        def preview(**options):
            args = dict(size="160x90", at=0, quality="film", subframes=4, shutter=0,
                        samples=1, geometry="original", **options)
            result = backend.render(shot, "preview", args, "focus")
            receipt = json.loads(Path(result["receipt"]).read_text())
            with Image.open(result["file"]) as image:
                return np.array(image), receipt

        with tempfile.TemporaryDirectory() as folder, patch.object(render, "TAKES", Path(folder)):
            automatic, report = preview()
            explicit, _ = preview(aperture=scene.aperture_mm, focus=scene.focus_m)
            sharp, closed = preview(aperture=0)
        self.assertEqual(report["plan"]["aperture"], "scene")
        self.assertEqual(report["device"]["aperture_mm"], scene.aperture_mm)
        self.assertEqual(report["device"]["focus_m"], scene.focus_m)
        self.assertEqual(closed["device"]["aperture_mm"], 0)
        np.testing.assert_array_equal(automatic, explicit)
        self.assertGreater(np.count_nonzero(automatic != sharp), 50)

    def test_python_camera_can_open_and_close_the_lens(self):
        from ashen_core import Renderer
        from studio.direct import Stage
        s = Stage(0, 1)
        for k in range(9):
            s.add("box", "#ffffff" if k % 2 else "#202020", (.25*k-1, 0, 0), (.125, .1, 2))
        def draw(r, point):
            s.camera((0,-4,1), (0,0,1), 40, focus=point)
            return r.render(s.scene, s.view, shadows=False)

        near = (0,-3,1)
        with Renderer(160,90,128,1,subframes=8) as r:
            focused = draw(r, near)
            sharp = draw(r, None)
            self.assertEqual(r.device["aperture_mm"], 0)
            self.assertGreater(np.count_nonzero(focused != sharp), 100)
            np.testing.assert_array_equal(draw(r, near), focused)
        with Renderer(160,90,128,1,subframes=8,aperture=80,focus=2) as r:
            np.testing.assert_array_equal(draw(r, near), draw(r, None))

    def test_render_plan_does_not_write_a_take_or_revision(self):
        from unittest.mock import patch
        from studio import agent, render
        from studio.opengl import OpenGLStudio
        args = {"scene": "start", "size": "4k", "fps": 60, "dry_run": True}
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with patch.object(render, "TAKES", root), patch.object(agent, "STORE", root / "scenes"):
                result = agent.run("render", args, backend=OpenGLStudio())
            self.assertEqual(list(root.iterdir()), [])
        self.assertTrue(result["dry_run"])
        self.assertEqual(result["plan"]["internal"], [3840, 2160])
        self.assertEqual(result["plan"]["fps"], 60)
        self.assertEqual(result["plan"]["codec"], "h264")

    def test_soundtrack_plan_and_local_only_clip_paths(self):
        from studio import agent
        from studio.opengl import OpenGLStudio
        backend = OpenGLStudio()
        args = {"scene": "start", "dry_run": True, "soundtrack": "ambient"}
        plan = agent.run("render", args, backend=backend)["plan"]
        self.assertIn("sound", plan)
        for action in ("render", "score", "sound"):
            self.assertNotIn("clips", agent.inputs(action, backend=backend)["properties"])
            self.assertIn("clips", agent.inputs(action, local=True, backend=backend)["properties"])
        args["clips"] = [{"file": "local.wav", "at": 0}]
        self.assertTrue(agent.tool_result("ashen_render", args, backend=backend)["isError"])

    def test_quick_cli_scale_override(self):
        import contextlib
        import io
        import json
        from studio import agent
        from studio.opengl import OpenGLStudio
        args = ["render", "start", "--quality", "quick", "--scale", "quality", "--size", "320x180", "--dry-run"]
        with contextlib.redirect_stdout(io.StringIO()) as output:
            status = agent.main(args, backend=OpenGLStudio())
        self.assertEqual(status, 0, output.getvalue())
        plan = json.loads(output.getvalue())["plan"]
        self.assertEqual(plan["internal"], [240, 135])
        self.assertEqual(plan["output"], [320, 180])

    def test_opengl_capabilities_and_mcp_options(self):
        from studio import agent
        from studio.opengl import OpenGLStudio
        backend = OpenGLStudio()
        caps = agent.run("capabilities", {}, backend=backend)
        self.assertEqual(caps["backend"], "OpenGL")
        self.assertIn(caps["cloth"]["status"], ("build_on_use", "cached"))
        self.assertEqual(caps["presets"], ["draft", "standard", "film", "quick", "high", "cinema", "master"])
        self.assertTrue(caps["models"])
        options = agent.inputs("render", backend=backend)["properties"]
        self.assertEqual(set(options["codec"]["enum"]), {"h264", "hevc", "hdr", "prores", "prores_hq", "png16"})
        self.assertTrue(caps["cloth"] and caps["bring"] and caps["sculpt"])
        self.assertEqual(caps["scales"], ["native", "quality", "performance"])
        self.assertEqual(options["scale"]["enum"], caps["scales"])
        self.assertIn("encoder", options)
        self.assertNotIn("encoder",agent.inputs("preview", backend=backend)["properties"])
        self.assertNotIn("resume",options)
        for option in ({"codec": "hdr", "tone_map": "aces"},
                       {"ray_depth": 2}, {"scale": "ultra"}, {"quality": "unknown"}):
            args = {"scene": "start", "dry_run": True, **option}
            self.assertTrue(agent.tool_result("ashen_render", args, backend=backend)["isError"])


def lighting_stage(reflection=0):
    """A glossy floor with a raised wall and a bright box floating above it."""
    from studio.direct import Stage
    stage = Stage(0, 1)
    stage.add("box", "#5b6068", (0, 0, -.1), (4, 4, .1), roughness=.04, metallic=0, reflection=reflection)
    stage.add("box", "#9aa3ad", (0, 1.5, 1.5), (4, .1, 1.5), roughness=.9)
    stage.add("box", "#ffb347", (0, .6, .4), (.4, .4, .4), emission=1.5, roughness=.5)
    stage.camera((0, -3, 1.2), (0, .6, .4), 50)
    return stage


class FilmTargets(unittest.TestCase):
    def test_telephoto_spotlights_keep_their_beams(self):
        from ashen_core import Renderer
        from studio.direct import Stage

        def draw(distance):
            s = Stage(0, 1)
            # Dolly back with matching framing on the plane of the two beams.
            fov = np.degrees(2*np.arctan(np.tan(np.radians(22))/distance))
            s.camera((0, -distance, .25), (0, 0, .25), fov, near=.25*distance, far=4*distance)
            s.light(power=0, ambient=0, fog=0, horizon=(0,)*3, zenith=(0,)*3, air=5)
            for k, color in ((-1, "#ff9620"), (1, "#208bff")):
                s.lamp((k*.45, 0, .39), color, power=320, radius=.006,
                       aim=(-k*.46, 0, .095), spread=2, air=2)
            return r.render(s.scene, s.view, shadows=False).max(axis=2) > 5

        for mode in ("raster", "gi"):
            with self.subTest(mode=mode), Renderer(240, 135, 256, 1, lighting=mode,
                                                   gi_samples=2, bloom=0, subframes=4) as r:
                reference = draw(4)
                self.assertGreater(reference.sum(), 1000)
                for distance in (16, 32, 44):
                    self.assertLess(np.count_nonzero(draw(distance) != reference), .03*reference.sum())

    def test_short_haze_paths_under_distant_lamps(self):
        from ashen_core import Renderer
        from studio.direct import Stage

        def draw(distance, spot):
            s = Stage(0, 1)
            s.camera((0, 0, 0), (0, 1, 0), 2, near=.0005, far=1000)
            s.light(power=0, ambient=0, fog=0, horizon=(0,)*3, zenith=(0,)*3, air=35)
            # A sphere cuts the visible dust path from 10 mm to about 3 mm.
            s.add("box", "#000000", (0, .0105, -.05), (.1, .001, .1))
            s.add("sphere", "#000000", (0, .003, 0), .00002)
            s.lamp((0, distance, 0), "#70ceff", power=3*distance**2, radius=.01,
                   air=90, aim=(0, 0, 0) if spot else None, spread=20)
            return r.render(s.scene, s.view, shadows=False).astype(int)

        for mode in ("raster", "gi"):
            with Renderer(160, 90, 256, 1, lighting=mode, gi_samples=2, bloom=0, subframes=4) as r:
                for spot in (False, True):
                    with self.subTest(mode=mode, spot=spot):
                        # Scale power with distance squared to hold irradiance steady.
                        reference = draw(5, spot)
                        distant = draw(500, spot)
                        self.assertGreater(reference[10, 10, 2], reference[45, 80, 2] + 30)
                        self.assertLess(np.abs(distant-reference).max(), 4)

    def test_spotlight_near_the_eye_only_lights_the_forward_cone(self):
        from ashen_core import Renderer
        from studio.direct import Stage

        def draw(x, direction):
            s = Stage(0, 1)
            s.camera((0, 0, 0), (0, 1, 0), 50)
            s.light(power=0, ambient=0, fog=0, horizon=(0,)*3, zenith=(0,)*3, air=.5)
            s.lamp((x, 0, 0), "#66bcff", radius=.02, aim=(x, direction, 0), spread=35)
            return r.render(s.scene, s.view, shadows=False).max(axis=2) > 5

        with Renderer(160, 90, 256, 1, lighting="gi", gi_samples=2, bloom=0, subframes=4) as r:
            self.assertGreater(draw(.03, 1).sum(), 2000)
            self.assertFalse(draw(.03, -1).any())
            # Inside the bulb the camera carries the light and sees no beam.
            for x in (0, .00001, .015):
                self.assertFalse(draw(x, 1).any())

    def test_distant_spotlight_beams_keep_their_shape(self):
        from ashen_core import Renderer
        from studio.direct import Stage

        def draw(k, blocked):
            s = Stage(0, 1)
            s.camera((k, k-1, k+.25), (k, k, k+.25), 44, near=.015625, far=32)
            s.light(power=0, ambient=0, fog=0, horizon=(0,)*3, zenith=(0,)*3, air=9)
            s.add("box", "#000000", (k, k+.5, k-1), (4, .125, 3))
            s.lamp((k-.45, k, k+.39), "#ff9620", power=18, radius=.006,
                   aim=(k+.46, k, k+.095), spread=10, air=2)
            if blocked:
                s.add("box", "#000000", (k-.125, k, k), (.03125, .125, .27))
            else:
                s.lamp((k+.45, k, k+.39), "#208bff", power=18, radius=.006,
                       aim=(k-.46, k, k+.095), spread=10, air=2)
            # Dust brightness varies with world position. Compare the beam
            # footprints against a black background instead of matching RGB.
            return r.render(s.scene, s.view, shadows=blocked).max(axis=2) > 5

        for mode in ("raster", "gi"):
            with Renderer(160, 90, 256, 1, lighting=mode, gi_samples=2, bloom=0, subframes=4) as r:
                for blocked in (False, True):
                    with self.subTest(mode=mode, blocked=blocked):
                        reference = draw(0, blocked)
                        self.assertGreater(reference.sum(), 500)
                        self.assertLess((draw(262144, blocked) != reference).mean(), .005)
                self.assertEqual(r.ctx.error, "GL_NO_ERROR")

    def test_top_down_frames_have_independent_storage(self):
        from ashen_core import Renderer
        from unittest.mock import patch
        s = lighting_stage()
        with Renderer(99, 57, 128, 1, subframes=2, bloom=.1) as r:
            with patch.object(r.output, "read_into", wraps=r.output.read_into) as read:
                collect = r.still(s.scene, s.view)
                first = collect().copy()
                later = r.submit([(s.scene, s.view)]*2, 0.)()
                self.assertEqual(read.call_count, 2)
                self.assertTrue(later.flags.c_contiguous and later.flags.writeable)
                np.testing.assert_array_equal(later, first)
                later[:] = 0
                self.assertGreater(first.std(), 10)
        np.testing.assert_array_equal(collect(), first)

    def test_bloom_keeps_opposite_edges_at_every_level(self):
        from ashen_core import Renderer
        from studio.direct import Stage, shader
        s = Stage(0, 1)
        s.camera((0, -4, 2), (0, 0, .5), 44)
        source = shader({"GLSL_SKY": """
            vec2 edge = min(gl_FragCoord.xy, targetSize - gl_FragCoord.xy);
            sky = vec3(min(edge.x, edge.y) < 1.0 ? 2.0 : 0.0);
        """})
        # 320x180 also reaches an 80x45 to 40x22 reduction in the mip chain.
        for w, h in ((97, 55), (320, 180), (65, 64), (1, 33), (32, 1)):
            with self.subTest(size=(w, h)), Renderer(w, h, 128, 1, source=source, subframes=2, bloom=.4) as r:
                image = r.render(s.scene, s.view, shadows=False)
                np.testing.assert_array_equal(image, r.render(s.scene, s.view, shadows=False))
                expected = np.frombuffer(r.light.read(), "f2")[::4].mean(dtype=float)
                self.assertGreater(expected, 0)
                x, y = r.glow.size
                for level in range(max(x, y).bit_length()):
                    data = np.frombuffer(r.glow.read(level), "f2").reshape(y, x, 4)
                    red = data[:, :, 0].astype(float)
                    self.assertAlmostEqual(red.mean(), expected, delta=.006*expected)
                    np.testing.assert_allclose(red, red[::-1], atol=.005)
                    np.testing.assert_allclose(red, red[:, ::-1], atol=.005)
                    x, y = max(1, x//2), max(1, y//2)
                self.assertEqual(r.ctx.error, "GL_NO_ERROR")

    def test_frosted_glass_excludes_thin_foreground_posts(self):
        from ashen_core import Renderer
        from studio.direct import Stage

        def draw(y):
            s = Stage(0, 1)
            s.camera((0, -4, 0), (0, 0, 0), 40)
            s.light(power=0, ambient=0, fog=0, horizon=(0,)*3, zenith=(0,)*3)
            s.add("box", "#001563", (0, 2, -4), (12, .1, 8), emission=1)
            s.add("box", "#ff0000", (0, y, -2), (.023, .05, 4), emission=12)
            s.add("box", "#ffffff", (0, 0, -3), (12, .1, 6), roughness=.95, transmission=1)
            red = r.render(s.scene, s.view, shadows=False)[..., 0]
            self.assertGreater(red[:, 120].max(), 80)
            # Exclude the post itself and allow a few reflected highlights.
            return np.count_nonzero(red[:, np.abs(np.arange(241) - 120) > 4] > 100)

        for mode in ("raster", "gi"):
            with self.subTest(mode=mode), Renderer(241, 135, 128, 1, lighting=mode,
                                                   gi_samples=2, subframes=2, bloom=0) as r:
                self.assertLess(draw(-2), 500)
                self.assertGreater(draw(1.6), 1000)
                self.assertLess(draw(-2), 500)
                self.assertEqual(r.ctx.error, "GL_NO_ERROR")

    def test_glass_builds_only_the_background_levels_it_samples(self):
        from ashen_core import Renderer
        from studio.direct import Stage
        from unittest.mock import patch

        def pose(roughness):
            s = Stage(0, 1)
            s.camera((0, -4, 0), (0, 0, 0), 40)
            s.light(power=0, ambient=0, fog=0, horizon=(0,)*3, zenith=(0,)*3)
            s.add("box", "#001563", (0, 2, -4), (12, .1, 8), emission=1)
            s.add("box", "#ff0000", (0, 1.6, -2), (.08, .05, 4), emission=2)
            s.add("box", "#ffffff", (0, 0, -3), (12, .1, 6), roughness=roughness, transmission=1)
            return s.scene, s.view

        poses = [pose(x) for x in (0, .065, .95, .065, 0)]
        options = dict(lighting="gi", gi_samples=2, subframes=2, bloom=0)
        # An explicit source can change roughness in a material hook.
        with Renderer(161, 91, 128, 1, source=full_path(), **options) as r:
            expected = [r.render(*p, shadows=False) for p in poses]
            self.assertIn("nearest", r.programs)
        self.assertFalse(np.array_equal(expected[0], expected[2]))
        with Renderer(161, 91, 128, 1, **options) as r:
            np.testing.assert_array_equal(r.render(*poses[0], shadows=False), expected[0])
            self.assertNotIn("nearest", r.programs)
            with patch.object(r, "_mipmaps", wraps=r._mipmaps) as build, \
                    patch.object(r, "_glass_depth", wraps=r._glass_depth) as tiles:
                for p, frame in zip(poses[1:], expected[1:]):
                    np.testing.assert_array_equal(r.render(*p, shadows=False), frame)
                self.assertEqual(tiles.call_count, 6)
                # The light for the screen passes keeps every level. Glass also shows the
                # ground out of view, and rough glass mirrors through a wider blur still.
                limits = [call.args[1:] for call in build.call_args_list]
                self.assertEqual(limits[::2], [()] * 8)
                self.assertEqual(limits[1::2], [(3,), (3,), (6,), (6,), (3,), (3,), (3,), (3,)])
            self.assertEqual(r.ctx.error, "GL_NO_ERROR")

    def test_glass_depth_tiles_include_partial_rows_and_columns(self):
        from ashen_core import Renderer
        with Renderer(129, 67, 128, 1) as r:
            z = np.random.default_rng(11).random((67, 129), dtype=np.float32)
            depth = r.ctx.texture(r._size, 1, z.tobytes(), dtype="f4")
            try:
                depth.repeat_x = depth.repeat_y = False
                r._glass_depth(depth)
            finally:
                depth.release()
            for tile, _, _ in r._glass_tiles:
                h, w = z.shape
                z = np.minimum.reduceat(z, np.arange(0, h, 8), axis=0)
                z = np.minimum.reduceat(z, np.arange(0, w, 8), axis=1)
                np.testing.assert_array_equal(np.frombuffer(tile.read(), "f4").reshape(z.shape), z)
            self.assertEqual(r.ctx.error, "GL_NO_ERROR")

    def test_frosted_glass_preserves_both_edges(self):
        from ashen_core import Renderer
        from studio.direct import Stage, shader
        s = Stage(0, 1)
        s.camera((0, -4, 0), (0, 0, 0), 45)
        s.light(power=0, ambient=0, fog=0, horizon=(0, 0, 0), zenith=(0, 0, 0))
        s.add("box", "#ffffff", (0, 0, -5), (12, .1, 10), roughness=.95, transmission=1, shadow=False)
        source = shader({"GLSL_SKY": """
            sky = vec3(min(gl_FragCoord.x, targetSize.x - gl_FragCoord.x) < 1.0 ? 6.0 : 0.0);
        """, "GLSL_SURFACE": "// nothing"})  # keeps every level of the blur
        for mode in ("raster", "gi"):
            with self.subTest(mode=mode), Renderer(320, 180, 128, 1, source=source, lighting=mode,
                                                   gi_samples=2, subframes=2, bloom=0) as r:
                image = r.render(s.scene, s.view, shadows=False)
                left, right = image[:, 0, 0].mean(), image[:, -1, 0].mean()
                self.assertGreater(left, 5)
                self.assertAlmostEqual(left, right, delta=1)
                texture = r._seen_target()[0]
                expected = np.frombuffer(texture.read(), "f2")[::4].mean(dtype=float)
                for level in range(1, 9):
                    red = np.frombuffer(texture.read(level), "f2")[::4]
                    self.assertAlmostEqual(red.mean(dtype=float), expected, delta=.006*expected)
                self.assertEqual(r.ctx.error, "GL_NO_ERROR")

    def test_glass_after_bloom_grows_the_filter_target(self):
        from ashen_core import Renderer
        from studio.direct import Stage
        s = Stage(0, 1)
        s.camera((0, -4, 0), (0, 0, 0), 45)
        with Renderer(99, 57, 128, 1, subframes=2, bloom=.1) as r:
            r.render(s.scene, s.view, shadows=False)
            s.add("sphere", "#ffffff", (0, 0, 0), 1, transmission=1, roughness=.8)
            result = r.render(s.scene, s.view, shadows=False)
            self.assertEqual(r.ctx.error, "GL_NO_ERROR")
        with Renderer(99, 57, 128, 1, subframes=2, bloom=.1) as r:
            np.testing.assert_array_equal(result, r.render(s.scene, s.view, shadows=False))

    def test_air_reuses_color_after_lighting(self):
        from ashen_core import Renderer
        from unittest.mock import patch
        # A changed air stage uses the copy path, even for a comment.
        source = (LINUX / "core.glsl").read_text().replace("//// air.frag", "//// air.frag\n// reference")
        poses = []
        for air, glass in ((0,False), (1,False), (1,True), (0,True)):
            s = lighting_stage()
            s.light(air=air)
            s.lamp((.85,-.55,1.6), "#ffc36a", 3)
            if glass:
                s.add("sphere", "#ffffff", (-.5,-.5,.6), .43, transmission=1, roughness=.12)
            poses.append((s.scene, s.view))

        def frames(r):
            # Air can change between exposures and within one exposure.
            return [r.render(*pose) for pose in poses] + [
                r.expose([poses[2], poses[0]], 0.), r.expose([poses[0], poses[1]], 0.)]

        for mode in ("raster", "gi"):
            options = dict(lighting=mode, gi_samples=1, subframes=2, bloom=.1)
            with self.subTest(mode=mode):
                with Renderer(97, 55, 128, 1, source=source, **options) as full:
                    reference = frames(full)
                    self.assertFalse(np.array_equal(reference[0], reference[1]))
                with Renderer(97, 55, 128, 1, **options) as r:
                    with patch.object(r.ctx, "copy_framebuffer", wraps=r.ctx.copy_framebuffer) as copies:
                        r.render(*poses[1])
                        self.assertEqual(copies.call_count, 0)
                        self.assertIsNone(r._seen)
                    for actual, expected in zip(frames(r), reference):
                        np.testing.assert_array_equal(actual, expected)
                    if mode == "gi":
                        self.assertIsNone(r._air)
                    else:
                        self.assertIs(r._air[0], r._seen[0])
                    self.assertEqual(r.ctx.error, "GL_NO_ERROR")

    def test_air_skips_only_samples_without_scattering(self):
        from ashen_core import Renderer
        from studio.direct import shader
        from unittest.mock import patch
        source = shader({"GLSL_SURFACE": "rgb *= vec3(.25, .75, .95);"})

        def pose(sun=0, beam=0):
            s = lighting_stage()
            s.light(air=1.25, power=sun)
            s.lamp((0, 0, 2), power=0)
            s.lamp((.85, -.55, 1.6), "#ffc36a", 3, air=beam)
            return s.scene, s.view

        off, on, sun = pose(), pose(beam=1), pose(sun=3)
        for mode in ("raster", "gi"):
            with self.subTest(mode=mode), Renderer(96, 54, 128, 1, source=source,
                    lighting=mode, gi_samples=1, subframes=2, bloom=0) as r:
                with patch.object(r.ctx, "copy_framebuffer", wraps=r.ctx.copy_framebuffer) as copies:
                    base = r.render(*off, shadows=False)
                    r.render(*sun, shadows=False)
                    self.assertNotIn("air", r.programs)
                    self.assertIsNone(r._air)
                    lit = r.render(*on, shadows=False)
                    self.assertFalse(np.array_equal(base, lit))
                    self.assertEqual(copies.call_count, 0)
                    self.assertIsNone(r._seen)
                with patch.object(r.vaos["air"], "render", wraps=r.vaos["air"].render) as draw:
                    r.expose((off, on), 0, shadows=False)
                    self.assertEqual(draw.call_count, 1)
                    r.render(*sun)
                    self.assertEqual(draw.call_count, 3)
                np.testing.assert_array_equal(base, r.render(*off, shadows=False))

    def test_custom_air_keeps_discarded_pixels(self):
        from ashen_core import Renderer
        source = (LINUX / "core.glsl").read_text()
        start = source.index("void main() {", source.index("//// air.frag"))
        end = source.index("\n//// integrate.frag", start)
        source = source[:start] + """
            void main() {
                if (gl_FragCoord.x < 48.0) discard;
                fragColor = vec4(1.0);
            }
        """ + source[end:]
        s = lighting_stage()
        with Renderer(96, 54, 128, 1, source=source, subframes=2, bloom=0) as r:
            base = r.render(s.scene, s.view, shadows=False)
            s.light(air=1)
            changed = r.render(s.scene, s.view, shadows=False)
            np.testing.assert_array_equal(base[:, :48], changed[:, :48])
            self.assertFalse(np.array_equal(base[:, 48:], changed[:, 48:]))

    def test_optional_passes_match_full_pipeline(self):
        from ashen_core import Renderer
        from studio.direct import shader
        source = shader({"GLSL_POST": "color = color;"})
        stage = lighting_stage()
        for options in (dict(exposure=.5), dict(bloom=0, detail=.4), dict(bloom=.6),
                        dict(subframes=4, bloom=0), dict(subframes=2, bloom=.2),
                        dict(lighting="reflections")):
            with self.subTest(options=options):
                # A no-op POST hook keeps the full path as a reference.
                with Renderer(97, 55, 128, 1, source=source, **options) as full:
                    self.assertTrue(hasattr(full, "mean"))
                    self.assertTrue(hasattr(full, "glow"))
                    reference = full.render(stage.scene, stage.view)
                with Renderer(97, 55, 128, 1, **options) as r:
                    self.assertEqual(hasattr(r, "mean"), options.get("subframes", 1) > 1)
                    self.assertEqual(hasattr(r, "glow"), bool(options.get("bloom")))
                    for _ in range(2):
                        np.testing.assert_array_equal(r.render(stage.scene, stage.view), reference)
                    self.assertEqual(r.ctx.error, "GL_NO_ERROR")


    def test_scene_hooks_reuse_standard_finish(self):
        from unittest.mock import patch
        from ashen_core import Renderer
        from studio.direct import shader
        stage = lighting_stage()
        hooks = {"GLSL_SURFACE": "rgb *= vec3(.25, .75, .95);"}
        for options in (dict(bloom=0), dict(subframes=2, bloom=0),
                        dict(lighting="gi", gi_samples=1, subframes=2, bloom=.2)):
            with self.subTest(options=options):
                full = shader(dict(hooks, GLSL_POST="color = color;"))
                with Renderer(97, 55, 128, 1, source=full, **options) as r:
                    reference = r.render(stage.scene, stage.view)
                with Renderer(97, 55, 128, 1, source=shader(hooks), **options) as r:
                    self.assertEqual(hasattr(r, "mean"), options.get("subframes", 1) > 1)
                    self.assertEqual(hasattr(r, "glow"), bool(options["bloom"]))
                    with patch.object(r.output, "read_into", wraps=r.output.read_into) as read:
                        np.testing.assert_array_equal(r.render(stage.scene, stage.view), reference)
                        self.assertEqual(read.call_count, 1)

    def test_row_flip_preserves_partial_blocks_and_middle_row(self):
        from ashen_core.renderer import _flip_rows
        for height in (1, 2, 97, 98):
            with self.subTest(height=height):
                pixels = np.arange(height * 1921 * 3, dtype=np.uint8).reshape(height, 1921, 3)
                expected = pixels[::-1].copy()
                _flip_rows(pixels)
                np.testing.assert_array_equal(pixels, expected)

    def test_custom_post_keeps_native_coordinates_and_disabled_bloom_input(self):
        from unittest.mock import patch
        from ashen_core import Renderer
        from studio.direct import shader
        stage = lighting_stage()
        source = shader({"GLSL_POST": """
            color = vec3(gl_FragCoord.y / view.viewportAndFlags.y,
                         textureLod(glowMap, uv, 0.0).r, 0.0);
        """})
        with Renderer(96, 54, 128, 1, source=source, bloom=0) as r:
            with patch.object(r.output, "read_into", wraps=r.output.read_into) as read:
                pixels = r.render(stage.scene, stage.view)
                read.assert_called_once()
                self.assertIs(read.call_args.args[0], pixels)
            self.assertTrue(pixels.flags.c_contiguous and pixels.flags.writeable)
            self.assertGreater(pixels[0, :, 0].min(), 250)
            self.assertLess(pixels[-1, :, 0].max(), 5)
            self.assertGreater(pixels[:, :, 1].max(), 100)


class ScreenLighting(unittest.TestCase):
    """The high setting: film finish plus screen-space occlusion, reflections and bounce light."""

    def render(self, reflection=0, **options):
        from ashen_core import Renderer
        stage = lighting_stage(reflection)
        with Renderer(192, 108, 512, 1, **options) as r:
            pixels = r.render(stage.scene, stage.view).astype(float)
            device = r.device
            occlusion = None
            if hasattr(r, "occlusion"):
                raw = np.frombuffer(r.occlusion.read(), np.uint8).reshape(108, 192)[::-1]
                occlusion = raw / 255
        return pixels, device, occlusion

    def test_gpu_sky_only_passes_uncovered_samples(self):
        from unittest.mock import patch
        from ashen_core import Renderer
        from studio.direct import Stage, shader
        stage = Stage(0, 1)
        stage.light(clouds=.8, stars=.9)
        stage.add("sphere", "#886644", (0, 0, 1), .8)
        stage.camera((0, -4, 1), (0, 0, 1.5), 45)
        # A no-op sky hook keeps the original sky-first path and fragment depth.
        custom = shader({"GLSL_SKY": "if (fragIn.position.z != .5) sky = vec3(1.0);"})
        for samples in (1, 4):
            # Exercise both draw orders even on software-only CI.
            with self.subTest(samples=samples), patch("ashen_core.renderer.describe", return_value=("GPU", False)):
                with Renderer(96, 54, 128, samples, source=custom, bloom=0) as reference:
                    expected = reference.render(stage.scene, stage.view)
                with Renderer(96, 54, 128, samples, bloom=0) as r:
                    query = r.ctx.query(samples=True)
                    draw = r.empty.render

                    def count(**kwargs):
                        with query:
                            draw(**kwargs)

                    with patch.object(r.empty, "render", count):
                        actual = r.render(stage.scene, stage.view)
                    self.assertGreater(query.samples, 0)
                    self.assertLess(query.samples, 96*54*samples)
                    np.testing.assert_array_equal(actual, expected)

    def test_light_storage_survives_air_glass_and_sky_transitions(self):
        from ashen_core import Renderer
        from studio.direct import Stage

        sky, haze, solid, glass = Stage(0, 1), Stage(0, 1), lighting_stage(), lighting_stage()
        for s in (sky, haze):
            s.camera((0, -3, 1.2), (0, .6, .4), 50)
            s.light(stars=1, air=.7 if s is haze else 0)
        glass.add("sphere", "#a3deff", (-.55, 0, .45), .45, transmission=1, roughness=.18)
        glass.light(air=.7)
        for s in (haze, glass):
            s.lamp((.5, -.5, 1.6), "#ffbf70", power=3, aim=(0, 0, 0))
        poses = [(s.scene, s.view) for s in (sky, haze, solid, glass, solid, haze, sky)]
        for mode in ("reflections", "gi"):
            options = dict(lighting=mode, gi_samples=2, subframes=2, bloom=.1)
            with Renderer(97, 55, 128, 1, source=full_path(), **options) as full:
                expected = [full.render(*p) for p in poses]
                mixed = full.expose(poses[2:4], 0.)
            with self.subTest(mode=mode), Renderer(97, 55, 128, 1, **options) as r:
                np.testing.assert_array_equal(r.render(*poses[0]), expected[0])
                self.assertIsNone(r.reflections)
                np.testing.assert_array_equal(r.render(*poses[1]), expected[1])
                air, target = r._air_target()
                self.assertIsNot(air, r.color)
                for pose, frame in zip(poses[2:], expected[2:]):
                    np.testing.assert_array_equal(r.render(*pose), frame)
                # Composition reads the light while it writes color. Glass then looks
                # at the finished picture in the storage of that light.
                self.assertIsNot(r.lit, r.color)
                self.assertIs(r.lit, r._seen[0])
                self.assertIs(air, r.reflections)
                self.assertIs(target, r.screen_targets["ssr"])
                np.testing.assert_array_equal(r.expose(poses[2:4], 0.), mixed)
                self.assertEqual(r.ctx.error, "GL_NO_ERROR")

    def test_sky_only_until_first_surface(self):
        from ashen_core import Renderer
        from studio.direct import Stage
        sky, solid = Stage(0, 1), lighting_stage()
        sky.camera((0, -4, 1), (0, 0, 1.5), 45)
        sky.light(clouds=.8, stars=.9, air=.5)
        a, b = (sky.scene, sky.view), (solid.scene, solid.view)
        for mode in ("reflections", "gi"):
            options = dict(lighting=mode, gi_samples=1, subframes=2, bloom=.1)
            # Supplying the complete shader keeps the original full pipeline.
            with Renderer(97, 55, 128, 1, source=full_path(), **options) as full:
                expected = [full.expose(pair, 0.) for pair in ((a, a), (a, b), (b, a), (a, a))]
            with self.subTest(mode=mode), Renderer(97, 55, 128, 1, **options) as r:
                np.testing.assert_array_equal(r.expose((a, a), 0.), expected[0])
                self.assertIsNone(r.camera_target)
                self.assertEqual(r.device["ray_pass_frames"], 0)
                for pair, frame in zip(((a, b), (b, a), (a, a)), expected[1:]):
                    np.testing.assert_array_equal(r.expose(pair, 0.), frame)
                self.assertIsNotNone(r.camera_target)
                self.assertEqual(r.device["ray_pass_frames"], 1)
                self.assertEqual(r.ctx.error, "GL_NO_ERROR")

    def test_panorama_reuse_and_sky_changes(self):
        from unittest.mock import patch
        from ashen_core import Renderer
        s = lighting_stage()
        with Renderer(96, 54, 128, 1, lighting="gi", gi_samples=1, subframes=2) as r:
            sky = r.sky_panorama
            with patch.object(sky, "build_mipmaps", wraps=sky.build_mipmaps) as builds:
                r.render(s.scene, s.view)
                s.scene.surface_time = 3
                s.camera((1, -4, 2))
                r.render(s.scene, s.view)
                self.assertEqual(builds.call_count, 1)
                light = {}
                for field, value in (("stars", 1), ("direction", (1, 1, 1)),
                                     ("horizon", (.9, .1, .1)), ("zenith", (.1, .9, .1))):
                    previous = sky.read()
                    light[field] = value
                    s.light(**light)
                    r.render(s.scene, s.view)
                    self.assertTrue(sky.read() != previous, field)
                self.assertEqual(builds.call_count, 5)
                clear = sky.read()
                s.light(**light, clouds=.8)
                r.render(s.scene, s.view)
                self.assertEqual(builds.call_count, 7)
                s.light(**light)
                r.render(s.scene, s.view)
                self.assertEqual(builds.call_count, 8)
                self.assertTrue(sky.read() == clear)

    def test_metal_and_glass_reflections_need_light_in_each_channel(self):
        from ashen_core import Renderer
        from studio.direct import Stage

        def draw(r, env=(0, 0, 0), lamp=False, ambient=0, glass=False):
            s = Stage(0, 1)
            s.camera((0, -5, 1.7), (0, 0, .5), 43)
            s.light(power=0, ambient=ambient, fog=0, horizon=env, zenith=env)
            if lamp:
                s.lamp((-1, -2, 2.5), "#ff0000", power=4)
            for x, rough in ((-1.6, .02), (0, .55), (1.6, 1)):
                s.add("sphere", "#ffffff", (x, 0, .95), .71, roughness=rough,
                      transmission=float(glass), metallic=float(not glass))
            s.water(color="#000000")
            return r.render(s.scene, s.view, shadows=False)

        for mode in ("raster", "reflections", "gi"):
            with self.subTest(mode=mode), Renderer(160, 90, 128, 1, lighting=mode, gi_samples=1,
                                                   subframes=2, bloom=0) as r:
                for glass in (False, True):
                    with self.subTest(glass=glass):
                        # Allow one level of dither, including in the planar mirror.
                        self.assertLessEqual(draw(r, glass=glass).max(), 1)
                        for image in (draw(r, lamp=True, glass=glass), draw(r, env=(.62, 0, 0), glass=glass)):
                            self.assertLessEqual(image[..., 1:].max(), 1)
                            if not glass and mode != "raster":
                                self.assertGreater(image[30, 80, 0], 20)
                            self.assertGreater(image[:55, :, 0].max(), 20)
                            self.assertGreater(image[71:, :, 0].max(), 20)
                # Metal has no colour but what it mirrors, so little of the fill shows.
                self.assertGreater(draw(r, ambient=.12)[30, 80, 1], 10)
                self.assertEqual(r.ctx.error, "GL_NO_ERROR")

    def test_sun_disk_fades_in_sky_and_reflection_panorama(self):
        from ashen_core import Renderer
        from studio.direct import Stage

        s = Stage(0, 1)
        s.camera((0, -4, 0), (0, 0, 0), 45)
        # Keep a reflective surface in frame so High needs the panorama.
        s.add("sphere", "#ffffff", (1, 0, 0), .4, metallic=1, roughness=.05)
        for mode in ("raster", "gi"):
            with self.subTest(mode=mode), Renderer(160, 90, 128, 1, lighting=mode, gi_samples=1,
                                                   subframes=2, bloom=0) as r:
                def draw(power, color=(1, 1, 1), direction=(0, 1, 0)):
                    s.light(direction=direction, power=power, color=color, ambient=0, fog=0,
                            horizon=(0, 0, 0), zenith=(0, 0, 0))
                    image = r.render(s.scene, s.view, shadows=False)
                    peaks = [image[45, 80, 0]]
                    if mode == "gi":
                        peaks.append(np.frombuffer(r.sky_panorama.read(), "f2")[::4].max())
                    return image, peaks

                lit, full = draw(2)
                _, dim = draw(.4)
                off, dark = draw(0)
                for a, b, c in zip(full, dim, dark):
                    self.assertGreater(a, b)
                    self.assertGreater(b, c)
                np.testing.assert_array_equal(draw(2, color=(0, 0, 0))[0], off)
                np.testing.assert_array_equal(draw(0, direction=(0, -1, 0))[0], off)
                np.testing.assert_array_equal(draw(2)[0], lit)
                self.assertEqual(r.ctx.error, "GL_NO_ERROR")

    def test_animated_sky_hook_refreshes_panorama(self):
        from ashen_core import Renderer
        from studio.direct import shader
        s = lighting_stage()
        source = shader({"GLSL_SKY": "sky = vec3(t, 0.0, 0.0);"})
        with Renderer(96, 54, 128, 1, lighting="reflections", source=source) as r:
            r.render(s.scene, s.view)
            first = r.sky_panorama.read()
            s.scene.surface_time = 1
            r.render(s.scene, s.view)
            self.assertTrue(r.sky_panorama.read() != first)

    def test_high_lighting_reports_screen_space(self):
        pixels, device, _ = self.render(lighting="gi", gi_samples=2, subframes=2)
        self.assertEqual(device["lighting_method"], "screen space")
        self.assertEqual(device["diffuse_rays"], 2)
        self.assertGreater(device["ray_pass_frames"], 0)
        self.assertGreater(pixels.std(), 10)

    def test_builtin_hook_targets_keep_the_crease(self):
        from ashen_core import Renderer
        stage = lighting_stage()
        # Solid and hollow glass go over the composed picture.
        for x, wall in ((-.5, 0), (.5, .01)):
            stage.add("sphere", "#ddeeff", (x, -.5, .5), .45, roughness=.15,
                      transmission=.85, thickness=wall)
        for mode in ("reflections", "gi"):
            with self.subTest(mode=mode):
                options = dict(lighting=mode, gi_samples=1, subframes=2, bloom=.085)
                with Renderer(128, 72, 128, 1, source=full_path(), **options) as full:
                    expected = full.render(stage.scene, stage.view, shadows=False)
                    self.assertEqual((full.hook.components, full.lean.components), (4, 4))
                with Renderer(128, 72, 128, 1, **options) as compact:
                    actual = compact.render(stage.scene, stage.view, shadows=False)
                    self.assertEqual((compact.hook.components, compact.lean.components), (1, 1))
                    self.assertFalse(np.frombuffer(compact.hook.read(), np.float16).any())
                    self.assertEqual(np.frombuffer(compact.lean.read(), np.float16).max(), 1)
                    np.testing.assert_allclose(actual, expected, atol=1)
                    self.assertEqual(compact.ctx.error, "GL_NO_ERROR")

    def test_screen_targets_follow_lighting_and_glass(self):
        from ashen_core import Renderer
        opaque, clear = lighting_stage(), lighting_stage()
        # Exercise both sides of the reflection filter cutoff in one pass.
        for x, roughness in ((-.55, .2), (.55, .85)):
            clear.add("sphere", "#ffffff", (x, -.5, .55), .45, roughness=roughness, transmission=1)
        for mode in ("reflections", "gi"):
            with self.subTest(mode=mode), Renderer(97, 55, 128, 1, lighting=mode, gi_samples=1, subframes=2) as r:
                base = r.render(opaque.scene, opaque.view)
                self.assertEqual(r.occlusion.components, 1)
                self.assertEqual(r.bounce is not None, mode == "gi")
                self.assertEqual("gi" in r.screen_targets, mode == "gi")
                self.assertIsNone(r._seen)
                first = r.render(clear.scene, clear.view)
                for half in np.array_split(np.abs(first.astype(float) - base), 2, axis=1):
                    self.assertGreater(half.max(), 10)
                background = r._seen[0]
                self.assertEqual(background.size, (97, 55))
                np.testing.assert_array_equal(r.render(opaque.scene, opaque.view), base)
                np.testing.assert_array_equal(r.render(clear.scene, clear.view), first)
                self.assertIs(r._seen[0], background)
                self.assertEqual(r.ctx.error, "GL_NO_ERROR")

    def test_occlusion_darkens_where_box_meets_floor(self):
        from ashen_core import Renderer
        stage = lighting_stage()
        # Studio boxes start at their base. Lower the floating box to the floor.
        with Renderer(192, 108, 512, 1, lighting="reflections") as r:
            for height in (.4, 0.):
                stage.scene.objects[-1].position[2] = height
                r.render(stage.scene, stage.view)
                ao = np.frombuffer(r.occlusion.read(), np.uint8).reshape(108, 192)[::-1]
                self.assertGreater(np.median(ao), .99*255)
                footing = ao[62:72, 84:108]
                if height:
                    self.assertEqual(footing.min(), 255)
                else:
                    self.assertLess(footing.min(), .9*255)

    def test_flat_floor_does_not_occlude_itself(self):
        from ashen_core import Renderer
        from studio.direct import Stage
        with Renderer(160, 90, 128, 1, lighting="gi", subframes=4, gi_samples=4) as r:
            for k, roll in ((1, 0), (.125, 23)):
                stage = Stage(0, 1)
                stage.camera((0, -4*k, k), (0, 0, 0), 80, near=.05*k, far=100*k, roll=roll)
                stage.add("box", "#eeeeee", (0, 0, -.125*k), (60*k, 60*k, .125*k))
                r.render(stage.scene, stage.view, shadows=False)
                floor = np.frombuffer(r.occlusion.read(), np.uint8)
                self.assertEqual(floor.min(), 255)
                stage.add("box", "#504741", (0, 0, 0), (.64*k, .64*k, .7*k))
                r.render(stage.scene, stage.view, shadows=False)
                contact = np.frombuffer(r.occlusion.read(), np.uint8)
                self.assertLess(contact.min(), 230)

    def test_occlusion_follows_scene_scale(self):
        from ashen_core import Renderer
        from studio.direct import Stage
        maps = []
        with Renderer(192, 108, 128, 1, lighting="reflections", subframes=2) as r:
            for k in (1, .125):
                s = Stage(0, 1)
                s.camera((0, -3*k, 1.2*k), (0, .6*k, .4*k), 50, near=.08*k, far=50*k)
                s.add("box", "#808080", (0, 0, -.1*k), (4*k, 4*k, .1*k))
                s.add("box", "#ffb347", (0, .6*k, 0), (.4*k, .4*k, .4*k))
                r.render(s.scene, s.view, shadows=False)
                maps.append(np.frombuffer(r.occlusion.read(), np.uint8).astype(int))
        for occlusion in maps:
            self.assertLess(occlusion.min(), 230)
        self.assertLess(np.abs(maps[0] - maps[1]).mean(), .1)

    def test_film_floor_reflects_only_objects_above_it(self):
        from ashen_core import Renderer
        from ashen_core.renderer import SOURCE
        from studio.direct import Stage
        shader = SOURCE.read_text()
        # Keep the sky fallback, suppressing only hits on the opaque image.
        missed = shader.replace("sum += mix(missed, coreTaken(hit.xy, lod), hit.z);", "sum += missed;")
        self.assertNotEqual(shader, missed)
        for samples in (1, 4):
            frames = []
            for source in (shader, missed):
                stage = Stage(0, 1)
                stage.camera((0, -4, .2), (0, 0, 0), 110, near=.05, far=200)
                stage.light(direction=(0, 0, 1), power=1.7, ambient=0, fog=0,
                            horizon=(.05,)*3, zenith=(.05,)*3, softness=0)
                stage.add("box", "#aaaacc", (0, 0, -.1), (120, 120, .1), metallic=.95, roughness=.07)
                with Renderer(160, 90, 128, samples, subframes=4, source=source) as r:
                    bare = r.render(stage.scene, stage.view, shadows=False)
                    stage.add("box", "#ff450a", (0, .6, 0), (1.2, .22, 1.4), emission=2)
                    lit = r.render(stage.scene, stage.view, shadows=False)
                    frames.append((bare.astype(float), lit[47:].astype(float)))
            (bare, lit), (sky, missed_box) = frames
            self.assertLess(np.abs(bare - sky).mean(), .05)
            self.assertGreater(np.abs(lit - missed_box).max(), 30)

    def test_flat_floor_cannot_reflect_or_bounce_its_own_light(self):
        from ashen_core import Renderer
        from studio.direct import Stage
        stage = Stage(0, 1)
        stage.camera((0, -4, .2), (0, 0, 0), 110, near=.05, far=200)
        stage.light(direction=(0, 0, 1), power=1.7, ambient=0, fog=0, softness=0)
        stage.add("box", "#aaaacc", (0, 0, -.1), (120, 120, .1), metallic=.65, roughness=.07)
        with Renderer(160, 90, 128, 1, lighting="gi", gi_samples=4, subframes=4) as r:
            r.render(stage.scene, stage.view, shadows=False)
            # A bare plane has no surfaces above it. Zero ambient also
            # removes the sky contribution from diffuse rays that miss.
            hits = np.frombuffer(r.reflections.read(), np.float16).reshape(-1, 4)[:, 3]
            bounce = np.frombuffer(r.bounce.read(), np.float16).reshape(-1, 4)[:, :3]
            self.assertEqual(hits.max(), 0)
            self.assertEqual(bounce.max(), 0)

    def test_close_reflections_and_bounce_follow_scene_scale(self):
        from ashen_core import Renderer
        from studio.direct import Stage
        samples = []
        with Renderer(160, 90, 128, 1, lighting="gi", gi_samples=4, subframes=4, bloom=0, detail=0) as r:
            for k in (.5, .03125):
                s = Stage(0, 1)
                s.camera((0, -4*k, 2*k), (0, 0, .6*k), 44, near=.08*k, far=50*k)
                s.light(power=0, ambient=.005, fog=0, horizon=(.01,)*3, zenith=(.01,)*3)
                s.add("box", "#bbbbbb", (0, 0, -.1*k), (6*k, 6*k, .1*k), metallic=.7, roughness=.06)
                for i in range(-3, 4):
                    s.add("box", "#ff450a" if i % 2 else "#125bff", (i*.55*k, .6*k, 0),
                          (.14*k, .22*k, 1.4*k), emission=2)
                floor = r.render(s.scene, s.view, shadows=False)[51:].astype(float)
                # Read the floor below the bars. GL stores the bottom row first.
                maps = [np.frombuffer(t.read(), np.float16).reshape(90, 160, 4)[:39, :, :3].astype(float)
                        for t in (r.reflections, r.bounce)]
                samples.append((*maps, floor))
        for a, b, tolerance in zip(*samples, (.001, .001, .5)):
            self.assertGreater(a.max(), .1)
            self.assertLess(np.abs(a - b).mean(), tolerance)

    def test_trace_requires_a_front_to_back_crossing(self):
        from ashen_core import Renderer
        from ashen_core.renderer import SOURCE
        from studio.direct import Stage
        # Probe the shared march against real depth, varying the first step
        # across the row. The first ray goes behind the left edge and comes
        # out toward the eye. The second strikes the front. The third passes
        # behind the box, clears its right edge and strikes the side wall.
        source = SOURCE.read_text()
        start = source.index("void main()", source.index("//// ssr.frag"))
        end = source.index("//// gi.frag", start)
        probe = """
void main() {
    float jitter = gl_FragCoord.x / view.viewportAndFlags.x;
    vec3 toEye = coreTrace(vec3(-.9, .4, 0.), normalize(vec3(1., -1., 0.)), 3., 64, jitter);
    vec3 away = coreTrace(vec3(.3, -1.6, 0.), vec3(0., 1., 0.), 3., 64, jitter);
    vec3 later = coreTrace(vec3(-.9, .4, 0.), vec3(1., 0., 0.), 6., 64, jitter);
    fragColor = vec4(toEye.z, away.z, later.z, 1.);
}
"""
        with Renderer(128, 72, 128, 1, lighting="reflections", subframes=2,
                      source=source[:start] + probe + source[end:]) as r:
            # Move the wall from a clear opening to a slit smaller than
            # half a march step, then fully behind the foreground box.
            for x, visible in ((3.1, True), (2.94, True), (2.6, False)):
                with self.subTest(wall=x):
                    s = Stage(0, 1)
                    s.camera((0, -4, 0), (0, 0, 0), 60)
                    s.add("box", "#ffffff", (1, -.7, -1), (2, .2, 2))
                    s.add("box", "#ffffff", (x, .4, -1), (.2, 2, 2))
                    r.render(s.scene, s.view, shadows=False)
                    hits = np.frombuffer(r.reflections.read(), np.float16).reshape(-1, 4)
                    self.assertEqual(hits[:, 0].max(), 0)
                    self.assertGreater(hits[:, 1].min(), .99)
                    if visible:
                        self.assertGreater(hits[:, 2].min(), .99)
                    else:
                        self.assertEqual(hits[:, 2].max(), 0)

    def test_extra_filter_preserves_silhouettes_and_flat_light(self):
        from studio.opengl import OpenGLStudio
        from studio import agent
        settings = dict(lighting="gi",gi_samples=1,subframes=2)
        raw, _, _ = self.render(**settings)
        filtered, device, _ = self.render(**settings, denoise=1)
        self.assertEqual(device["denoise"],1)
        self.assertGreater(np.abs(filtered-raw).max(),0)
        self.assertLess(abs(filtered.mean()-raw.mean()),2)
        # The orange box should stay distinct from the floor.
        self.assertGreater(filtered[48:72,84:108,0].mean(),filtered[76:96,20:44,0].mean())
        args = dict(scene="halo",quality="film",denoise=.4,dry_run=True)
        self.assertTrue(agent.tool_result("ashen_preview",args,backend=OpenGLStudio())["isError"])
        args.update(quality="high")
        self.assertEqual(agent.run("preview",args,backend=OpenGLStudio())["plan"]["denoise"],.4)

    def test_glossy_floor_reflects_the_box(self):
        """Paint alone mirrors nothing, as on the Mac. `reflection` makes it a mirror."""
        film, _, _ = self.render(subframes=2)
        paint, _, _ = self.render(lighting="reflections", subframes=2)
        mirror, _, _ = self.render(.5, lighting="reflections", subframes=2)
        below = (slice(80, 96), slice(80, 112))  # floor in front of the bright box
        self.assertLess(paint[below].mean(), film[below].mean() + 1)
        self.assertGreater(mirror[below].mean(), paint[below].mean() + 4)

    def test_hooks_work_on_the_finished_colour(self):
        """A replaced colour stays exact, a tint keeps the reflections and a glow adds to them."""
        from studio.direct import shader
        def draw(body, **options):
            return self.render(source=shader({"SURFACE": body}), **options)[0]
        flat = "rgb = float3(.7, .4, .2);"
        high = dict(lighting="gi", gi_samples=2)
        self.assertLessEqual(np.abs(draw(flat, **high)-draw(flat, exposure=1e-9)).max(), 1)
        plain, half = draw("", **high), draw("rgb *= .5;", **high)
        floor = (slice(80, 96), slice(80, 112))
        self.assertGreater(half[floor].std(), .3*plain[floor].std())
        self.assertLess(half[floor].mean(), .7*plain[floor].mean())

    def test_lamps_leave_clear_glass_transparent_but_keep_highlights(self):
        from ashen_core import Renderer
        from studio.direct import Stage

        def red(transmission, lamp, **settings):
            s = Stage(0, 1)
            s.camera((0, -4, 0), (0, 0, 0), 40)
            s.light(power=0, ambient=0, fog=0, horizon=(.01,)*3, zenith=(.01,)*3)
            s.add("box", "#ffffff", (0, 0, -1.1), (3, .08, 2.2), roughness=.03, transmission=transmission)
            if lamp:
                s.lamp(lamp, "#ff0000", power=9, **settings)
            image = r.render(s.scene, s.view, shadows=False)
            return image[39:51, 74:86, 0].mean()

        side = (2.5, -1, 0)
        for mode in ("raster", "gi"):
            with self.subTest(mode=mode), Renderer(160, 90, 128, 1, lighting=mode, subframes=4, bloom=0) as r:
                dark = red(1, None)
                for lamp in ({}, dict(aim=(0, 0, 0), spread=70), dict(to=(2.5, -1, 1))):
                    # Side lighting misses the narrow highlight at the center.
                    self.assertLess(abs(red(1, side, **lamp) - dark), 3)
                    partial = red(.5, side, **lamp)
                    self.assertGreater(partial, dark + 50)
                    self.assertGreater(red(0, side, **lamp), partial + 20)
                self.assertGreater(red(1, (0, -1.7, 0)), dark + 80)

    def test_glass_does_not_refract_foreground_posts(self):
        from ashen_core import Renderer
        from studio.direct import Stage

        def draw(y, roughness):
            s = Stage(0, 1)
            s.camera((0, -4, 0), (0, 0, 0), 40)
            s.light(power=0, ambient=.05, fog=0, horizon=(.05,)*3, zenith=(.05,)*3)
            s.add("box", "#1252b8", (0, 2, -4), (12, .1, 8), emission=1)
            s.add("box", "#ff0000", (0, y, -2), (.09, .05, 4), emission=2)
            if roughness is not None:
                s.add("sphere", "#ffffff", (0, 0, 0), .95, roughness=roughness, transmission=1)
            image = r.render(s.scene, s.view, shadows=False).astype(int)
            return image[..., 0] - image[..., 2] > 50

        for mode in ("raster", "reflections", "gi"):
            with self.subTest(mode=mode), Renderer(160, 90, 128, 1, lighting=mode, subframes=2, bloom=0) as r:
                front = draw(-2, None)
                self.assertGreater(front.sum(), 300)
                for roughness in (0, .5):
                    # Allow a few samples on the silhouette and in specular reflections.
                    self.assertLess(np.count_nonzero(draw(-2, roughness) & ~front), 40)
                # A post behind the sphere must still be magnified.
                self.assertGreater(draw(1.6, 0).sum(), draw(1.6, None).sum() + 50)

    def test_glass_refraction_tracks_scene_scale_and_wall_thickness(self):
        from ashen_core import Renderer
        from studio.direct import Stage

        def draw(renderer, scale, wall=0, hidden=False):
            s = Stage(0, 1)
            s.camera((0, -4*scale, 0), (0, 0, 0), 40, near=.08*scale, far=50*scale)
            s.scene.fog = 0
            for i in range(-9, 10):
                s.add("box", "#ec5020" if i % 2 else "#175cfa", (i*.24*scale, 2*scale, -scale),
                      (.12*scale, .1*scale, 2*scale), emission=1, shadow=False)
            # A solid backing closes even the tiny gaps between the stripes.
            s.add("box", "#888888", (0, 2.2*scale, -4*scale), (12*scale, .1*scale, 8*scale), shadow=False)
            if hidden:
                s.add("sphere", "#ffffff", (0, 4*scale, 0), 1.4*scale, transmission=1, shadow=False)
            if wall is not None:
                s.add("sphere", "#ffffff", (0, 0, 0), .85*scale, roughness=.02, transmission=1, thickness=wall*scale)
            return renderer.render(s.scene, s.view, shadows=False)[30:60, 63:97].astype(float)

        with Renderer(160, 90, 256, 1, lighting="gi", gi_samples=1, subframes=2) as r:
            background = draw(r, 1, None)
            solid = draw(r, 1)
            small = draw(r, .125)
            hidden = draw(r, 1, hidden=True)
            thin = draw(r, 1, .008)
            thick = draw(r, 1, .12)
        # White glass isolates distortion from absorption. A fixed offset fails
        # the scale check. Changing only absorption depth must leave stripes in place.
        self.assertLess(np.abs(solid - small).mean(), 3)
        np.testing.assert_array_equal(solid, hidden)
        self.assertLess(np.abs(thin - thick).mean(), 1)
        self.assertGreater(np.abs(solid - background).mean(), 15)

        # Raster modes read the resolved opaque depth, including with MSAA.
        for samples, options in ((1, {}), (4, dict(subframes=2, bloom=.1))):
            with self.subTest(samples=samples), Renderer(160, 90, 128, samples, **options) as r:
                np.testing.assert_array_equal(draw(r, 1), draw(r, 1, hidden=True))
                self.assertEqual(r.ctx.error, "GL_NO_ERROR")

    def test_glass_and_floor_far_from_the_origin(self):
        from ashen_core import Renderer
        from studio.direct import Stage

        def draw(k):
            s = Stage(0, 1)
            s.camera((k, k-4, k+2), (k, k, k+.5), 44, near=.0625, far=128)
            s.light(power=0, ambient=.1, fog=0, horizon=(.01,)*3, zenith=(.01,)*3)
            s.add("box", "#bbbbbb", (k, k, k-.125), (6, 6, .125), metallic=.75, roughness=.05)
            for i in range(-3, 4):
                s.add("box", "#ff450a" if i % 2 else "#125bff", (k+i*.5, k+.5, k),
                      (.125, .25, 1.5), emission=2)
            s.add("sphere", "#ffffff", (k, k-.5, k+.625), .625, roughness=.02, transmission=1)
            return r.render(s.scene, s.view, shadows=False).astype(float)

        for mode in ("raster", "gi"):
            with self.subTest(mode=mode), Renderer(160, 90, 256, 1, lighting=mode, gi_samples=4, subframes=4) as r:
                reference = draw(0)
                self.assertGreater(reference[55:75].std(), 15)
                limit = .05 if mode == "raster" else .15
                self.assertLess(np.abs(draw(16384) - reference).mean(), limit)
                # The next upload has no correction attribute.
                np.testing.assert_array_equal(draw(0), reference)

        # Lens shifts and short outgoing rays are smaller than a world-space
        # float step here. Exercise both the opaque and glass lighting passes.
        for mode in ("reflections", "gi"):
            with self.subTest(mode=mode), Renderer(160, 90, 256, 1, lighting=mode, gi_samples=4,
                                                   subframes=4, aperture=8) as r:
                reference = draw(0)
                for k in (65536, -65536, 0):
                    self.assertLess(np.abs(draw(k) - reference).mean(), .005)
                self.assertEqual(r.ctx.error, "GL_NO_ERROR")

    def test_sun_shadows_keep_detail_far_from_origin(self):
        from ashen_core import Renderer
        from studio.direct import Stage

        def draw(k):
            s = Stage(0, 1)
            s.camera((k, k-1, k+.5), (k, k, k+.125), 44, near=.015625, far=32)
            s.light(direction=(-.65, -.4, .6), power=2.8, ambient=.2, fog=0)
            s.add("box", "#d3c4af", (k, k, k-.125), (2, 2, .125), roughness=.75)
            for j in range(-4, 5):
                s.add("box", "#417a94", (k+j*.125, k+.25, k), (.03125, .0625, .3125), roughness=.45)
            s.add("sphere", "#cf592a", (k-.1875, k-.125, k+.15625), .15625, roughness=.29, metallic=.12)
            s.add("box", "#ad8152", (k+.125, k-.125, k), (.15625, .15625, .1875), roughness=.5)
            return r.render(s.scene, s.view, shadows=True).astype(int)

        for mode in ("raster", "gi"):
            with self.subTest(mode=mode), Renderer(160, 90, 256, 1, lighting=mode, gi_samples=2,
                                                   bloom=0, subframes=4) as r:
                reference = draw(0)
                # The close maps still snap to whole texels in world space.
                for k in (262144, -262144):
                    self.assertLess(np.abs(draw(k) - reference).mean(), .4)
                self.assertEqual(r.ctx.error, "GL_NO_ERROR")

    def test_end_on_tube_brightness(self):
        from ashen_core import Renderer
        from studio.direct import Stage

        def draw(start, end=None, spot=False):
            s = Stage(0, 1)
            s.camera((0, -1.5, 2.5), (0, 0, 0), 42)
            s.light(power=0, ambient=0, fog=0, horizon=(0,)*3, zenith=(0,)*3)
            s.add("box", "#eeeeee", (0, 0, -.1), (10, 10, .1), roughness=1)
            s.lamp((0, 0, start), "#ffffff", power=2500, radius=.002,
                   to=(0, 0, end) if end else None, aim=(0, 0, 0) if spot else None, spread=2)
            return r.render(s.scene, s.view, shadows=False).astype(int)

        for mode in ("raster", "gi"):
            with self.subTest(mode=mode), Renderer(160, 90, 256, 1, lighting=mode,
                                                   gi_samples=2, bloom=0, subframes=4) as r:
                reference = draw(100, spot=True)
                self.assertGreater(reference.mean(), 20)
                for length in (.001, .005, .01):
                    actual = draw(100-length/2, 100+length/2, spot=True)
                    self.assertLess(np.abs(actual-reference).mean(), .25)
                # On axis the average of 1/z² along a tube is 1/(start*end).
                # Check both orders near the axis against the equivalent bulb.
                center = np.s_[40:50, 75:85]
                bulb = draw(100)[center]
                for start, end in ((50, 200), (200, 50)):
                    self.assertLess(np.abs(draw(start, end)[center]-bulb).max(), 4)

    def test_local_lamps_and_shadow_maps_move_with_camera(self):
        from ashen_core import Renderer
        from studio.direct import Stage

        def draw(k, kind, shadows):
            s = Stage(0, 1)
            s.camera((k, k-1, k+.5), (k, k, k+.125), 44, near=.015625, far=32)
            # Off-grid endpoints and a glossy surface expose rounding in both
            # the shadow projection and the apparent length of a tube.
            point = (k-.213, k-.35, k+.49)
            s.light(power=.12 if kind == "area" else 0, area_position=point,
                    area_radius=.022 if kind == "area" else 0, ambient=.012, fog=0,
                    horizon=(.01,)*3, zenith=(.01,)*3)
            if kind != "area":
                s.lamp(point, "#ff9821", power=.12, radius=.022, spread=47,
                       to=(k+.36, k+.12, k+.422) if kind == "tube" else None,
                       aim=(k, k, k) if kind == "spot" else None)
            s.add("box", "#999999", (k, k, k-.125), (3, 3, .125), roughness=.4)
            s.add("sphere", "#efefef", (k, k, k+.15625), .15625, roughness=.11, metallic=.85)
            return r.render(s.scene, s.view, shadows=shadows).astype(int)

        for mode in ("raster", "gi"):
            with Renderer(160, 90, 128, 1, lighting=mode, gi_samples=2, bloom=0, subframes=4) as r:
                for kind in ("bulb", "spot", "area", "tube"):
                    for shadows in (False, True):
                        with self.subTest(mode=mode, kind=kind, shadows=shadows):
                            reference = draw(0, kind, shadows)
                            self.assertGreater(reference.max(), 80)
                            self.assertLess(np.abs(draw(262144, kind, shadows) - reference).mean(), .01)
                self.assertEqual(r.ctx.error, "GL_NO_ERROR")

    def test_custom_composition_keeps_world_camera(self):
        from ashen_core import Renderer
        from studio.direct import Stage

        source = (LINUX / "core.glsl").read_text()
        start, rest = source.split("//// compose.frag")
        _, end = rest.split("//// air.frag")
        source = start + """//// compose.frag
out vec4 fragColor;
void main() {
    fragColor = vec4(view.eyeAndPlane.x > 1000.0 && view.lamps[0].from.x > 1000.0 && view.lamp.x > 1000.0 ? 1.0 : 0.0, 0.0, 0.0, 1.0);
}
//// air.frag""" + end
        with Renderer(96, 54, 128, 1, lighting="gi", gi_samples=1, source=source, bloom=0) as r:
            for k in (0, 16384, 0):
                s = Stage(0, 1)
                s.camera((k, -4, 1), (k, 0, 0), 44)
                s.add("box", "#ffffff", (k, 0, 0))
                s.light(area_position=(k, -1, 2), area_radius=.1)
                s.lamp((k, -2, 1), "#ffffff", power=.2)
                red = r.render(s.scene, s.view, shadows=False)[..., 0]
                self.assertEqual(red.mean() > 100, k > 0)
            self.assertEqual(r.ctx.error, "GL_NO_ERROR")

    def test_planar_mirror_keeps_small_and_distant_objects(self):
        from ashen_core import Renderer
        from studio.direct import Stage

        def draw(height, scale):
            s = Stage(0, 1)
            s.camera((0, -4*scale, height + 1.37*scale), (0, 0, height), 44,
                     near=.08*scale, far=128*scale)
            s.light(direction=(0, -1, 1), power=0, ambient=0, fog=0, horizon=(0,)*3, zenith=(0,)*3)
            s.scene.reflection_z = height
            s.add("box", "#000000", (0, 0, height - .125*scale), (20*scale, 20*scale, .125*scale),
                  roughness=.01, reflection=1, shadow=False)
            for i in range(-2, 3):
                s.add("box", "#ff4000", (i*.74*scale, 0, height), (.32*scale, .25*scale, 1.2*scale),
                      emission=2)
            return r.render(s.scene, s.view, shadows=False).astype(int)

        for mode in ("raster", "gi"):
            with self.subTest(mode=mode), Renderer(161, 91, 128, 1, lighting=mode, gi_samples=1,
                                                   subframes=4, bloom=0) as r:
                reference = draw(0, 1)
                for height, scale in ((0, .001), (65536, 1/32), (65536.003, 1/32)):
                    with self.subTest(height=height, scale=scale):
                        image = draw(height, scale)
                        self.assertGreater(np.count_nonzero(image[50:, :, 0] > 50), 900)
                        if mode == "raster":
                            self.assertLess(np.abs(image - reference).mean(), .05)
                self.assertEqual(r.ctx.error, "GL_NO_ERROR")

    def test_distant_swarm_only_uploads_lost_precision(self):
        from unittest.mock import patch
        from ashen_core import renderer
        from studio.direct import Stage
        from studio.flatten import flatten

        s = Stage(0, 1)
        places = np.zeros((32, 3))
        places[:, 0] = 16384 + np.arange(32)
        s.swarm("box", places, scale=.5, color="#555555")
        swarm = s.scene.objects[0]

        def pack():
            rows = flatten(s.scene, False, optics=True)[0]
            size = len(rows) // swarm.count
            with patch.object(renderer, "BATCH", 16 * size):
                return renderer._position_errors([(swarm, swarm.count)], [size], rows)

        self.assertIsNone(pack())
        # The final batch straddles a power of two. A step just below
        # 16384 can disappear when a positive corner crosses that boundary.
        swarm.records[-1, 3] = 16384 - 1/1024
        errors = pack().reshape(swarm.count, -1, 3)
        self.assertFalse(errors[:-1].any())
        self.assertEqual(np.abs(errors[-1]).max(), 1/1024)

    def test_distant_indexed_swarm_positions(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from ashen_core import renderer
        from studio.swarm import Swarm
        from studio.flatten import flatten

        points = np.array([[0,0,0], [.321,0,0], [.321,0,.987], [0,0,.987]], "f4")
        order = np.array([0,1,2,0,2,3])
        mesh = SimpleNamespace(positions=points, normals=np.ones_like(points), corners=order)
        places = np.array([[16384., -16384., i] for i in range(5)])
        objects = [Swarm(mesh, [[0,0,0]]), Swarm(mesh, []), Swarm(mesh, places)]
        vertices = flatten(SimpleNamespace(objects=objects), False, optics=True)[0]
        items = [(obj, obj.count) for obj in objects]
        each = [len(order)] * len(items)
        for batch in (4, 13):
            with patch.object(renderer, "BATCH", batch):
                errors = renderer._position_errors(items, each, vertices)
                self.assertFalse(errors[:each[0]].any())
                restored = vertices[:, :3].astype(float) + errors
                copies = restored[each[0]:].reshape(len(places), -1, 3)
                np.testing.assert_allclose(copies, places[:, None, :] + points[order], rtol=0, atol=1e-8)

    def test_film_tint_stops_inside_curved_glass(self):
        from ashen_core import Renderer
        from studio.direct import Stage
        with Renderer(160, 90, 128, 1, subframes=2, bloom=0) as r:
            reds = []
            for wall in (-.2, .6):
                s = Stage(0, 1)
                s.camera((0,-4,0), (0,0,0), 40)
                s.scene.fog = 0
                s.add("box", "#ffffff", (0,wall+.05,-4), (12,.1,8), emission=1, shadow=False)
                s.add("sphere", "#f4f8ff", (0,0,0), 1, roughness=.02, transmission=1, shadow=False)
                rgb = r.render(s.scene, s.view, shadows=False)
                reds.append(int(rgb[45,80,0]))
        # Moving the wall deeper into the sphere must increase absorption.
        # Treating the occluded back face as a visible exit gives equal reds.
        self.assertGreater(reds[0] - reds[1], 20)

    def test_camera_inside_glass_sees_tinted_wall(self):
        from ashen_core import Renderer
        from studio.direct import Stage

        def draw(r, distance, wall=4, color="#ffffff"):
            s = Stage(0, 1)
            s.camera((0,0,0), (0,4,0), 75, near=.025, far=50)
            s.light(direction=(.2,-1,.5), ambient=0, power=0, fog=0)
            s.add("box", color, (0,wall,-6), (14,.1,12), emission=1, shadow=False)
            s.add("box", "#f4f8ff", (0,0,-4), (8,2*distance,8), transmission=1, roughness=.02, shadow=False)
            return r.render(s.scene, s.view, shadows=False)[27].astype(int)

        for mode in ("raster", "gi", "reflections"):
            with self.subTest(mode=mode), Renderer(96,54,128,1,lighting=mode,gi_samples=1,subframes=2,bloom=0) as r:
                near = draw(r, .25)
                far = draw(r, 2)
                self.assertGreater(near[48,0]-far[48,0], 40)
                self.assertGreater(far[48,2]-far[48,0], 50)
                # Moving a uniform wall beyond the exit cannot change the glass path.
                np.testing.assert_allclose(far[48], draw(r, 2, wall=6)[48], atol=2)
                red = draw(r, .25, color="#ff0000")
                self.assertGreater(near[48,2]-red[48,2], 80)
                # Beyond the critical angle only internal reflection remains.
                np.testing.assert_allclose(near[:6], red[:6], atol=2)

    def test_glass_exit_fades_before_total_internal_reflection(self):
        from ashen_core import Renderer
        from studio.direct import Stage

        s = Stage(0, 1)
        s.camera((0,0,0), (0,4,0), 75, near=.025, far=50)
        s.light(direction=(.2,-1,.5), ambient=0, power=0, fog=0, horizon=(0,0,0), zenith=(0,0,0))
        s.add("box", "#ffffff", (0,4,-10), (24,.1,20), emission=1, shadow=False)
        s.add("box", "#ffffff", (0,0,-4), (8,2,8), transmission=1, roughness=.02, shadow=False)
        for mode in ("raster", "gi", "reflections"):
            with self.subTest(mode=mode), Renderer(160,90,128,1,lighting=mode,gi_samples=1,subframes=4,bloom=0) as r:
                row = r.render(s.scene, s.view, shadows=False)[45,:,0].astype(int)
                # The critical angle (asin(1/1.5)) lands near column 27.
                # Both 28 and 34 transmit, but less wall light reaches 28.
                self.assertLess(row[25], 5)
                self.assertGreater(row[28], 100)
                self.assertGreater(row[34] - row[28], 12)
                self.assertGreater(row[80], 200)

    def test_film_glass_exit_keeps_broad_backdrop_without_stretching_stripes(self):
        from ashen_core import Renderer
        from studio.direct import Stage

        with Renderer(160, 90, 128, 1, subframes=4, bloom=0) as r:
            def upper_wall(stripe=False):
                s = Stage(0, 1)
                s.camera((0,0,0), (0,4,0), 75, near=.025, far=100)
                s.light(ambient=0, power=0, fog=0, horizon=(0,)*3, zenith=(0,)*3)
                s.add("box", "#0044ff" if stripe else "#ffffff", (0,4,-50), (100,.1,100), emission=1)
                if stripe:
                    # A red stripe just in front of the blue wall fills the top few rows.
                    s.add("box", "#ff0000", (0,3.94,2.79), (30,.01,.27), emission=1)
                s.add("box", "#ffffff", (0,0,-4), (8,2,8), transmission=1, roughness=.02)
                image = r.render(s.scene, s.view, shadows=False)
                return image[6:12,65:95].mean(axis=(0, 1))

            # These rays leave the top of the picture before reaching the wall.
            self.assertGreater(upper_wall()[0], 190)
            stripe = upper_wall(stripe=True)
            self.assertLess(stripe[0], 5)
            self.assertGreater(stripe[2], 190)

    def test_glass_path_ends_at_opaque_surface(self):
        from ashen_core import Renderer
        from studio.direct import Stage
        with Renderer(96, 54, 128, 1, lighting="reflections") as r:
            for wall, expected in ((-3, 0), (-1, 1), (1, 3), (3, 4)):
                s = Stage(0, 1)
                s.camera((0, -4, 0), (0, 0, 0), 40)
                s.add("box", "#888888", (0, wall + .05, -4), (12, .1, 8), shadow=False)
                # The slab spans y = -2 to +2. Only the part in front of the wall counts.
                s.add("box", "#ffffff", (0, 0, -1), (2, 4, 2), transmission=1, shadow=False)
                r.render(s.scene, s.view, shadows=False)
                thick = np.frombuffer(r.thick.read(), np.float32).reshape(54, 96, 2)
                self.assertAlmostEqual(thick[27, 48, 0], expected, delta=.002)

    def test_glass_shows_what_is_behind_it(self):
        from ashen_core import Renderer
        from studio.direct import Stage
        def draw(wall):
            stage = Stage(0, 1)
            stage.camera((0, -4, 1), (0, 0, 1), 40)
            stage.add("box", wall, (0, 2, -2), (6, .1, 6), emission=1, shadow=False)
            stage.add("sphere", "#ffffff", (0, 0, 1), .6, roughness=.05, transmission=1)
            with Renderer(96, 54, 256, 1, lighting="gi", gi_samples=1, subframes=2) as r:
                return r.render(stage.scene, stage.view).astype(float)[27, 48]
        red, blue = draw("#ff2000"), draw("#0020ff")
        self.assertGreater(red[0]-red[2], 40)
        self.assertGreater(blue[2]-blue[0], 40)

    def test_ray_traced_names_need_no_metal(self):
        from ashen_core import Renderer
        with self.assertRaises(ValueError):
            Renderer(8, 8, 8, 1, lighting="path")
        with self.assertRaises(ValueError):
            Renderer(8, 8, 8, 1, hdr=True, tone_map="aces")

        with self.assertRaises(ValueError):
            Renderer(8, 8, 8, 1, scale="ultra")
        with self.assertRaises(ValueError):
            Renderer(8, 8, 8, 1, bit_depth=12)

    def test_presets_resolve(self):
        from studio.opengl import OpenGLStudio
        from studio.schema import Problem
        backend = OpenGLStudio()
        plan, settings = backend.resolve({"quality": "quick"}, "render", "full", 1920, 1080, 60, 60)
        self.assertEqual((settings["lighting"], settings["gi_samples"], settings["scale"]), ("gi", 2, "performance"))
        self.assertEqual((plan["internal"], plan["output"]), ([960, 540], [1920, 1080]))
        plan, settings = backend.resolve({"quality": "high"}, "render", "hd", 1280, 720, 60, 60)
        self.assertEqual((settings["lighting"], settings["gi_samples"], settings["subframes"]), ("gi", 4, 4))
        self.assertEqual(plan["lighting_method"], "screen space")
        self.assertEqual(settings["bit_depth"], 16)
        self.assertEqual((plan["samples"], settings["samples"]), (1, 1))
        plan, settings = backend.resolve({"lighting": "reflections", "samples": 2}, "preview", "hd", 1280, 720, 1, 60)
        self.assertEqual((plan["samples"], settings["samples"]), (1, 1))
        plan, settings = backend.resolve({"quality": "film"}, "preview", "draft", 640, 360, 1, 60)
        self.assertEqual((settings["lighting"], settings["subframes"]), ("raster", 4))
        self.assertEqual(plan["quality"], backend.resolve({}, "preview", "draft", 640, 360, 1, 60)[0]["quality"])
        plan, settings = backend.resolve({"quality": "standard"}, "preview", "draft", 640, 360, 1, 60)
        self.assertEqual(settings, {"lighting": "raster", "exposure": 0, "samples": 1})
        with self.assertRaises(Problem):
            backend.resolve({"gi_samples": 4}, "preview", "draft", 640, 360, 1, 60)


    def test_hooks_keep_their_colour(self):
        from studio.direct import shader
        source = shader({"SURFACE": "if (in.tag == 0.0) rgb = float3(1, 0, 0);"})
        hooked, _, _ = self.render(lighting="gi", gi_samples=1, subframes=2, source=source)
        self.assertGreater(hooked[..., 0].mean() - hooked[..., 1].mean(), 60)

    def test_contact_shadow_darkens_near_object(self):
        from ashen_core import Renderer
        from studio.direct import Stage
        stage = Stage(0, 1)
        stage.add("box", "#606670", (0, 0, -.1), (4, 4, .1), roughness=.6)
        stage.add("box", "#ffb347", (0, .6, 0), (.5, .5, .6), roughness=.5)
        stage.light((0.0, 0.85, 0.35), power=2.0, ambient=0.3)
        stage.camera((0, -3, 1.2), (0, .6, .3), 50)
        with Renderer(192, 108, 512, 1, lighting="reflections") as r:
            r.render(stage.scene, stage.view)
            raw = np.frombuffer(r.occlusion.read(), np.uint8).reshape(108, 192)[::-1]
            ao = raw / 255.0
            contact = np.frombuffer(r.contact.read(), np.uint8) / 255.0
        self.assertGreater(np.median(ao), .95)
        self.assertLess(contact.min(), .75)


class ProductionFeatures(unittest.TestCase):
    """Glass refraction, brushed metal, lamps, area lights, smoke, focus, hooks and caching."""

    def test_glass_refraction_and_brushed_metal(self):
        import json
        from ashen_core import Renderer
        from studio.scene import Shot
        data = json.loads((ROOT / "examples" / "glass.json").read_text())
        shot = Shot(data)
        scene, camera = shot.frame(1.0)
        with Renderer(256, 144, 512, 1, lighting="gi", gi_samples=4, subframes=2) as r:
            glass_img = r.render(scene, camera).astype(float)
            self.assertEqual(r.device["pixel_format"], "RGB8")
        # Compare against the same scene with the decanter made opaque.
        opaque_data = json.loads((ROOT / "examples" / "glass.json").read_text())
        opaque_data["materials"]["sea"]["transmission"] = 0.0
        opaque_scene, opaque_camera = Shot(opaque_data).frame(1.0)
        with Renderer(256, 144, 512, 1, lighting="gi", gi_samples=4, subframes=2) as r:
            opaque_img = r.render(opaque_scene, opaque_camera).astype(float)
        diff = np.abs(glass_img - opaque_img).mean()
        self.assertGreater(diff, 2.0)

    def test_lamps_and_area_light(self):
        from ashen_core import Renderer
        from studio.direct import Stage
        def make_stage(with_lamp=False, area_radius=0.0):
            s = Stage(0, 1)
            s.light((0, 0, 1), power=0.0, ambient=0.0, fog=0.0,
                    horizon=(0, 0, 0), zenith=(0, 0, 0),
                    area_position=(0.8, -0.5, 1.8), area_radius=area_radius)
            s.add("box", "#cccccc", (0, 0, -.1), (3, 3, .1), roughness=.6)
            s.add("sphere", "#eeeeee", (0, 0, .5), .5, roughness=.4)
            if with_lamp:
                s.lamp((-.6, -.8, 1.1), "#ffaa55", power=6.0, radius=.08)
            s.camera((0, -3.5, 1.3), (0, 0, .5), 45)
            return s.scene, s.view

        with Renderer(128, 72, 256, 1, subframes=2) as r:
            dark = r.render(*make_stage(with_lamp=False))
            lit = r.render(*make_stage(with_lamp=True))
        self.assertLess(dark.mean(), 2.0)
        self.assertGreater(lit.mean(), 15.0)

        # Area light moves shadow and highlights vs zero-power sun.
        s_area = Stage(0, 1)
        s_area.light((0, 0, 1), power=4.0, ambient=0.05, fog=0.0,
                     horizon=(0, 0, 0), zenith=(0, 0, 0),
                     area_position=(1.2, -0.8, 1.6), area_radius=0.25)
        s_area.add("box", "#cccccc", (0, 0, -.1), (3, 3, .1), roughness=.6)
        s_area.add("sphere", "#eeeeee", (0, 0, .5), .5, roughness=.4)
        s_area.camera((0, -3.5, 1.3), (0, 0, .5), 45)
        with Renderer(128, 72, 256, 1, subframes=2) as r:
            area_img = r.render(s_area.scene, s_area.view)
        self.assertGreater(area_img.std(), 10.0)

    def test_volumetric_smoke_renders(self):
        import json
        from ashen_core import Renderer
        from studio.flatten import flatten
        from studio.scene import Shot
        data = json.loads((ROOT / "examples" / "shallows.json").read_text())
        scene, camera = Shot(data).frame(0.6)
        verts_no_smoke, _ = flatten(scene, shadows=False, optics=False)
        verts_smoke, _ = flatten(scene, shadows=False, optics=True)
        self.assertGreater(len(verts_smoke), len(verts_no_smoke))
        with Renderer(160, 90, 512, 1, subframes=2) as r:
            img = r.render(scene, camera)
        self.assertGreater(img.std(), 10.0)

    def test_scene_focus_m_depth_of_field(self):
        from ashen_core import Renderer
        from studio.direct import Stage
        def stage(focus):
            s = Stage(0, 1)
            s.camera((0, -4.0, 1.2), (0, 0, .5), 40, focus=focus)
            s.add("box", "#ffffff", (-.7, -2.0, .5), (.25, .25, .5))
            s.add("box", "#cc4422", (.7, 2.5, .5), (.25, .25, .5))
            return s.scene, s.view
        with Renderer(160, 90, 256, 1, subframes=4, aperture=50) as r:
            near = r.render(*stage(2.0)).astype(float)
            far = r.render(*stage(6.5)).astype(float)
        self.assertGreater(np.abs(near - far).max(), 20.0)

    def test_material_hook_clear_and_mark(self):
        from ashen_core import Renderer
        from studio.direct import Stage, shader
        s = Stage(0, 1)
        s.camera((0, -4, 1), (0, 0, .5), 45)
        s.add("box", "#3366cc", (0, 0, .5), .6, tag=1)
        s.add("box", "#cccccc", (0, 2.5, .5), (2, .1, 2), tag=2)
        source = shader({
            "MATERIAL": "if (tag == 1.f) { clear = 0.3f; }",
            "SURFACE": "if (tag == 1.f) { mark = 1.f; }",
            "POST": "if (mark > .25f) color = float3(0, 1, 0);",
        })
        with Renderer(128, 72, 256, 1, subframes=2, source=source) as r:
            rgb = r.render(s.scene, s.view)
        green_dominant = (rgb[:, :, 1].astype(int) - rgb[:, :, 0].astype(int)) > 40
        self.assertGreater(green_dominant.sum(), 50)

    def test_static_geometry_caching(self):
        from ashen_core import Renderer
        from studio.direct import Stage
        s = Stage(0, 1)
        s.camera((0, -4, 1.5), (0, 0, .5), 45)
        s.add("box", "#aa8844", (0, 0, .5), .5)
        s.scene._static_token = object()
        with Renderer(96, 54, 256, 1, subframes=4) as r:
            r.still(s.scene, s.view)()
            r.still(s.scene, s.view)()
            self.assertEqual(r.device["geometry_packs"], 1)
            self.assertGreaterEqual(r.device["geometry_reuses"], 1)

    def test_cloth_banner_renders(self):
        from ashen_core import Renderer
        from studio.direct import Script
        shot = Script(str(ROOT / "examples" / "standard.py"))
        scene, camera = shot.frame(2.5)
        with Renderer(192, 108, 256, 1, subframes=2) as r:
            rgb = r.render(scene, camera)
            self.assertTrue(r.device["cloth"])
        self.assertEqual(rgb.shape, (108, 192, 3))
        self.assertGreater(rgb.std(), 10.0)

    def test_bring_fox_figure_renders(self):
        from ashen_core import Renderer
        from studio.direct import Stage
        def render_fox(t, do=()):
            s = Stage(t, 2.0)
            s.camera((0, -2.5, 0.55), (0, 0, 0.45), 32)
            s.bring("fox", (0, 0, 0), do=do)
            with Renderer(160, 120, 256, 1, subframes=2) as r:
                return r.render(s.scene, s.view).astype(float)
        still = render_fox(0.0)
        waved = render_fox(0.5, do="wave")
        self.assertGreater(still.std(), 8.0)
        self.assertGreater(np.abs(waved - still).mean(), 0.5)

    def test_native_posing_matches_the_shared_formula(self):
        from types import SimpleNamespace
        from scipy.spatial.transform import Rotation
        from studio import bones
        from ashen_core.deform import bent
        rng = np.random.default_rng(3)
        points = rng.uniform(-.3, .3, (400, 3)).astype("f4")
        bind = np.zeros(400, bones.BIND)
        share = rng.dirichlet(np.ones(4), 400)
        bind["weight"], bind["bone"] = np.round(share*65535), rng.integers(0, 3, (400, 4))
        bind["middle"], bind["own"] = points*.5, rng.integers(0, 65535, 400)
        bind["loose"][::2], bind["fall"][::2] = rng.uniform(.2, 1, 200), rng.uniform(.02, .5, 200)
        turns = Rotation.from_rotvec(rng.uniform(-.5, .5, (3, 3))).as_matrix()
        rows = bones.told(turns, rng.uniform(-.2, .2, (3, 3)), rng.uniform(-.05, .05, (3, 3, 3, 4)), np.full(3, .02))
        rows[:, 14] = 2, 1, 0, 1.3
        rows[:, 15:17, :3], rows[:, 15:17, 3] = rng.uniform(-.2, .2, (3, 2, 3)), .08
        rows[:, 17, :2] = .8, .3
        rest = SimpleNamespace(positions=points, normals=np.tile(np.float32([0, 0, 1]), (400, 1)),
                               corners=np.arange(399, dtype="u4"))
        for loose in (False, True):
            if not loose:
                held = bind.copy()
                held["loose"] = 0
            mesh = SimpleNamespace(rest=rest, bind=bind if loose else held, bones=rows)
            posed = bent(mesh)
            places, normals = posed.positions, posed.normals
            np.testing.assert_allclose(places, bones.bent(points, mesh.bind, rows), atol=2e-4)
            self.assertTrue(np.isfinite(normals).all())

    def test_sculpt_and_living_shaders(self):
        from ashen_core import Renderer
        from studio.clay import Clay, coat
        from studio.direct import Stage
        from studio.sculpt import Figure
        # Build a compact sculpted body with native ashen_clay (ball + plates).
        clay = Clay({"body": {"look": "skin", "color": "#c98f72", "strokes": [
            {"add": "ball", "at": [0, 0, 12], "size": [6, 5, 6]},
            {"add": "limb", "path": [[0, 0, 6, 3], [0, 0, 0, 2.5]], "soft": 1.5},
        ]}}, fine=0.6)
        p, q, s, i = clay.raw("body")
        body_mesh = Figure(p*np.float32(.01), q, coat(p, s), i)
        # Build a minimal mesh carrying every living surface kind: skin, lip, eye, hair, cloth.
        def quad(center, half, kind, color):
            cx, cy, cz = center
            pos = np.array([
                [cx - half, cy, cz - half], [cx + half, cy, cz - half], [cx + half, cy, cz + half],
                [cx - half, cy, cz - half], [cx + half, cy, cz + half], [cx - half, cy, cz + half],
            ], "f4")
            nrm = np.tile([0.0, -1.0, 0.0], (6, 1)).astype("f4")
            surf = np.zeros((6, 6), "f4")
            surf[:, :3] = color
            surf[:, 3] = [-0.5, 0.5, 0.5, -0.5, 0.5, -0.5]
            surf[:, 4] = [-0.5, -0.5, 0.5, -0.5, 0.5, 0.5] if kind != -11.0 else 0.004
            surf[:, 5] = kind
            return Figure(pos, nrm, surf, np.arange(6, dtype=np.uint32))

        st = Stage(0.0, 1.0)
        st.camera((0, -1.6, 0.16), (0, 0, 0.14), 38)
        st.add(body_mesh, "#ffffff", (0, 0.1, 0))
        st.add(quad((-0.24, 0, 0.14), 0.06, -9.3, (0.7, 0.25, 0.22)))   # lip
        st.add(quad((-0.08, 0, 0.14), 0.06, -10.0, (0.2, 0.45, 0.7)))   # eye
        st.add(quad((0.08, 0, 0.14), 0.06, -11.0, (0.25, 0.16, 0.1)))   # hair
        st.add(quad((0.24, 0, 0.14), 0.06, -12.0, (0.2, 0.35, 0.55)))   # cloth
        with Renderer(192, 128, 256, 1, lighting="gi", gi_samples=2, subframes=2) as r:
            rgb = r.render(st.scene, st.view)
            self.assertTrue(r.device["living_shaders"])
        self.assertEqual(rgb.shape, (128, 192, 3))
        self.assertTrue(np.isfinite(rgb).all())
        self.assertGreater(rgb.std(), 10.0)

    def test_quick_preset_and_spatial_upscaling(self):
        from ashen_core import Renderer
        from studio.direct import Stage
        s = Stage(0, 1)
        s.camera((0, -4, 1.5), (0, 0, .5), 45)
        s.add("box", "#cc8844", (0, 0, .5), .6)
        for scale, expected in (("performance", [160, 90]), ("quality", [240, 135])):
            with Renderer(320, 180, 256, 1, lighting="gi", gi_samples=2, scale=scale) as r:
                rgb = r.render(s.scene, s.view)
                self.assertEqual(rgb.shape, (180, 320, 3))
                self.assertEqual(r.device["internal_size"], expected)
                self.assertEqual(r.device["output_size"], [320, 180])
                self.assertEqual(r.device["scaler"], "Edge-adaptive spatial")
                self.assertGreater(rgb.std(), 8.0)

    def test_smooth_alpha_smoke_and_two_bounce_gi(self):
        import json
        from ashen_core import Renderer
        from studio.scene import Shot
        shallows = json.loads((ROOT / "examples" / "shallows.json").read_text())
        scene, camera = Shot(shallows).frame(0.6)
        with Renderer(192, 108, 256, 1, lighting="gi", gi_samples=2, subframes=1) as r:
            rgb = r.render(scene, camera)
            self.assertEqual(r.device["smoke_blending"], "alpha")
            self.assertGreater(rgb.std(), 10.0)

        glass = json.loads((ROOT / "examples" / "glass.json").read_text())
        g_scene, g_camera = Shot(glass).frame(1.0)
        with Renderer(192, 108, 256, 1, lighting="gi", gi_samples=8, subframes=2) as r:
            rgb = r.render(g_scene, g_camera)
            self.assertEqual(r.device["gi_bounces"], 2)
            self.assertGreater(rgb.std(), 10.0)


class Cinematic(unittest.TestCase):
    def test_preset_metadata(self):
        from studio.opengl import OpenGLStudio
        backend = OpenGLStudio()
        for quality, lighting, subframes, rays in (("draft","raster",1,0), ("high","gi",4,4),
                                                   ("cinema","ray",4,8), ("master","ray",8,24)):
            plan, settings = backend.resolve(dict(quality=quality), "preview", "full", 1920,1080,1,60)
            self.assertEqual((plan["lighting"], plan["subframes"], plan["gi_samples"]), (lighting,subframes,rays))
            self.assertEqual(plan["effective_msaa"],1)
            self.assertEqual(settings["samples"],1)
        plan, _ = backend.resolve({}, "render", "4k",3840,2160,60,60)
        self.assertEqual((plan["quality"],plan["scene_samples"]),("film",240))
        self.assertEqual(plan["encoding"]["color_space"],"BT.709 SDR")

    def test_focus_changes_per_sample_and_respects_cuts(self):
        from studio.render import Drawing
        from studio.scene import Shot
        from studio.quality import resolve
        data = dict(version="1", duration=1, camera=dict(eye=[0,-3,1],target=[0,0,1],focus=2),
                    views=dict(next=dict(eye=[0,-5,1],target=[0,0,1],focus=4)),
                    cuts=[dict(at=.5,view="next")], tracks={"camera.focus":[[0,1],[.5,2]]},
                    materials={"paint":{"color":"#ffaa00"}},objects={"ball":{"shape":"sphere","material":"paint"}})
        shot = Shot(data)
        args = dict(quality="film", subframes=4, aperture=4, shutter=360, shadow_size=128)
        plan, settings = resolve(args, "render", "draft",96,64,24,24)
        with Drawing(shot,plan,settings,(96,64)) as draw:
            draw(.3)()
            earlier = draw.renderer.device["focus_samples_m"]
            self.assertEqual(len(set(earlier)),4)
            draw(.499)()
            self.assertLessEqual(max(draw.renderer.device["focus_samples_m"]),2)
            draw(.5)()
            self.assertEqual(draw.renderer.device["focus_samples_m"],[4]*4)
        with Drawing(shot,plan,dict(settings,focus=1.5),(96,64)) as draw:
            draw(.5)()
            self.assertEqual(draw.renderer.device["focus_samples_m"],[1.5]*4)
        from ashen_core.renderer import focus_distance
        scene, camera = shot.frame(.5)
        scene.focus_m = None
        self.assertEqual(focus_distance(None,scene,camera,camera.eye),5)
        scene.focus_m = 0
        with self.assertRaises(ValueError):
            focus_distance(None,scene,camera,camera.eye)

    def test_named_focus_opens_lens_and_resets_on_cut(self):
        from ashen_core import Renderer
        from studio.scene import Shot
        data = dict(version="1", duration=1, camera=dict(eye=[0,-3,1],target=[0,0,1],focus="ball"),
                    views=dict(wide=dict(eye=[0,-5,1],target=[0,0,1])),
                    cuts=[dict(at=.5,view="wide")], materials={"paint":{"color":"#ffaa00"}},
                    objects={"ball":{"shape":"sphere","material":"paint","position":[0,-1,1]}})
        shot = Shot(data)
        scene, camera = shot.frame(.25)
        self.assertGreater(scene.aperture_mm,0)
        self.assertAlmostEqual(scene.focus_m,2)
        with Renderer(96,64,128,1,subframes=2) as r:
            r.render(scene,camera)
            self.assertEqual(r.device["aperture_mm"],scene.aperture_mm)
            self.assertEqual(r.device["focus_samples_m"],[scene.focus_m]*2)
            r.render(*shot.frame(.5))
            self.assertEqual(r.device["focus_samples_m"],[])
            self.assertEqual(r.device["aperture_mm"],0)

    @staticmethod
    def _mask(mesh, uv):
        from studio.paint import Paint
        mesh.corners = None
        mesh.wrap = np.empty((len(uv), 3), 'f4')
        mesh.wrap[:, :2] = uv
        mesh.wrap.view('u1')[:, 8:] = 255
        image = np.full((5, 17, 4), 255, 'u1')
        image[:, :8, 3] = 0
        mesh.paint = Paint([image, None, None, None],
                           [1,1,1,1, .5,0,0,1, 0,0,0,1, 0,0,0,0])

    def _cutout_panel(self):
        from studio.direct import Stage
        s = Stage(0, 1)
        s.light(direction=(0,1.5,1), power=4, ambient=.04, fog=0)
        s.camera((0,-5,4), (0,0,0), 44)
        s.add("box", "#ffffff", (0,0,-.1), (10,10,.1))
        mesh = s.mesh([(-1,0,1),(1,0,1),(1,2,1),(-1,2,1)], [(0,1,2),(0,2,3)]).mesh
        # Negative U must repeat, even across the BVH's Morton sort.
        self._mask(mesh, mesh.positions[:, :2]/2 + (-.5, 0))
        return s, mesh

    def test_ray_cutout_shadow(self):
        from ashen_core import Renderer
        s, mesh = self._cutout_panel()
        with Renderer(160,90,256,1,lighting="ray",subframes=2,gi_samples=1) as r:
            frame = r.render(s.scene, s.view)
            self.assertGreater(frame[48:56,68:74].mean(), 190)
            self.assertLess(frame[48:56,86:92].mean(), 90)
            # A model's own cutoff counts, and other UV sets change nothing.
            mesh.map_uv = np.zeros((len(mesh.wrap), 4, 2), 'f4')
            mesh.paint.pictures[0][:, 8:, 3] = 100
            for cutoff, solid in ((.3, True), (.45, False)):
                mesh.paint.cutoff = cutoff
                level = r.render(s.scene, s.view)[48:56,86:92].mean()
                (self.assertLess if solid else self.assertGreater)(level, 90 if solid else 190)
            del mesh.map_uv
            mesh.paint.cutoff = -1
            mesh.paint.pictures[0][:, 8:, 3] = 255
            mesh.wrap.view('u1')[:, 11] = 0
            self.assertGreater(r.render(s.scene, s.view)[48:56,86:92].mean(), 190)

    def test_ray_cutout_sampling(self):
        from ashen_core import Renderer
        from studio.paint import IDENTITY_UV
        s, mesh = self._cutout_panel()
        paint = mesh.paint
        paint.cutoff = .5
        with Renderer(160,90,256,1,lighting="ray",subframes=2,gi_samples=1) as r:
            def check(left, right):
                frame = r.render(s.scene, s.view)
                for x, blocked in ((68, left), (86, right)):
                    level = frame[48:56, x:x+6].mean()
                    (self.assertLess if blocked else self.assertGreater)(level, 90 if blocked else 190)

            # U runs from -1 to 0. Reflecting it should swap the lit half.
            with self.subTest("base map transform"):
                paint.uv_rows = ((-1,0,0), (0,1,0)) + paint.uv_rows[2:]
                check(True, False)
            paint.uv_rows = IDENTITY_UV * 4
            for mode, left in ((33648, True), (33071, False)):
                with self.subTest(wrap=mode):
                    paint.samplers = ((mode,10497,0,0),) + paint.samplers[1:]
                    check(left, False)
            with self.subTest("nearest"):
                # Just inside texel 8, linear filtering would mix in transparent texel 7.
                paint.samplers = ((10497,10497,9728,9728),) + paint.samplers[1:]
                paint.cutoff = .8
                mesh.wrap[:, 0] = 8.05/17
                check(True, True)
            with self.subTest("material alpha only"):
                paint.pictures[0] = None
                paint.numbers[3] = .25
                check(False, False)

    def test_ray_cutout_at_threshold(self):
        from ashen_core import Renderer
        s, mesh = self._cutout_panel()
        paint = mesh.paint
        paint.pictures[0][:, :, 3] = 255
        paint.cutoff = .5
        with Renderer(160,90,256,1,lighting="ray",subframes=2,gi_samples=1) as r:
            solid = r.render(s.scene, s.view)
            for opacity, alpha, cutoff in ((.5,255,.5), (1,102,.4)):
                with self.subTest(opacity=opacity, alpha=alpha):
                    paint.numbers[3] = opacity
                    paint.pictures[0][:, :, 3] = alpha
                    paint.cutoff = cutoff
                    np.testing.assert_array_equal(r.render(s.scene, s.view), solid)

    def test_ray_cutout_storage(self):
        from types import SimpleNamespace
        from ashen_core.bvh import pack
        # Two instances share a single image whose tail crosses 2**16 texels.
        mesh = SimpleNamespace()
        self._mask(mesh, np.zeros((6, 2)))
        image = np.full((513, 513, 4), 255, 'u1')
        mesh.paint.pictures[0] = image
        g = SimpleNamespace(vertices=np.zeros((6, 16), 'f4'), sizes=np.array([3, 3]),
                            paint=np.array([0, 1]), paints=[mesh.paint]*2, extra=mesh.wrap)
        tree, nodes = pack(g, 2048)
        first = 2*nodes + 16 + (513*513 + 3)//4
        self.assertEqual(tree.shape[0], (first + 6 + 2047)//2048)
        data = tree.reshape(-1, 4)
        for i in range(2):
            at = 2*nodes + 8*i
            self.assertEqual(int(data[at, 3]) + 65536*int(data[at+1, 3]), first + 3*i)
        with self.assertRaisesRegex(ValueError, "BVH"):
            pack(g, 2048, budget=tree.nbytes-1)

    def test_ray_cutout_reflection(self):
        from ashen_core import Renderer
        from studio.direct import Stage
        s = Stage(0, 1)
        s.light(power=0, ambient=0, fog=0, horizon=(0,0,0), zenith=(0,0,0))
        s.camera((0,-3,1), (0,0,1), 40)
        s.add("box", "#ffffff", (0,1,0), (4,.1,3), metallic=1, roughness=.04)
        # Two emitters behind the eye. The near red one has a hole on the left.
        s.add("box", "#0012ff", (0,-6,-3), (12,.1,10), emission=2)
        mesh = s.mesh([(-6,-5,-4),(6,-5,-4),(6,-5,6),(-6,-5,6)],
                      [(0,2,1),(0,3,2)], "#ff1200", emission=2).mesh
        self._mask(mesh, mesh.positions[:, [0,2]]/(12,10) + (.5,.4))
        with Renderer(96,64,128,1,lighting="ray",subframes=2,gi_samples=1) as r:
            frame = r.render(s.scene, s.view).astype(int)
            self.assertGreater(frame[32,30,2] - frame[32,30,0], 100)
            self.assertGreater(frame[32,66,0] - frame[32,66,2], 100)
            # Vertex alpha alone can cut a hole, without a base texture.
            mesh.paint.pictures[0] = None
            mesh.paint.cutoff = .5
            mesh.wrap.view("u1")[:, 11] = (mesh.positions[:, 0] < 0) * 255
            frame = r.render(s.scene, s.view).astype(int)
            self.assertGreater(frame[32,30,0] - frame[32,30,2], 100)
            self.assertGreater(frame[32,66,2] - frame[32,66,0], 100)

    def test_offscreen_emission_and_static_bvh(self):
        from ashen_core import Renderer
        from studio.direct import Stage
        # The red panel is behind the eye and can only be visible in the mirror.
        def mirror(panel):
            s = Stage(0,1)
            s.light(power=0,ambient=0,fog=0,horizon=(0,0,0),zenith=(0,0,0))
            s.camera((0,-3,1),(0,0,1),40)
            s.add("box","#ffffff",(0,1,0),(4,.1,3),metallic=1,roughness=.04)
            s.add("box",panel,(0,-5,-3),(8,.1,10),emission=2)
            s.scene._static_token = object()
            return s

        s, control = mirror("#ff1200"), mirror("#0012ff")
        with Renderer(96,64,128,1,lighting="ray",subframes=2,gi_samples=1,bounces=2) as r:
            a = r.render(s.scene,s.view)
            b = r.render(s.scene,s.view)
            np.testing.assert_array_equal(a,b)
            self.assertEqual(r.device["bvh_builds"],1)
            self.assertEqual(r.device["geometry_uploads"],1)
            self.assertGreater(int(a[32,48,0])-int(a[32,48,1]),100)
            blue = r.render(control.scene,control.view)
            self.assertGreater(int(blue[32,48,2])-int(blue[32,48,0]),100)
        with Renderer(96,64,128,1,lighting="gi",subframes=2,gi_samples=1) as r:
            # Screen space has the same environment for either off-camera panel.
            np.testing.assert_array_equal(r.render(s.scene,s.view),r.render(control.scene,control.view))

    def test_ray_miss_sees_sky_hook_and_glass_uses_one_material_share(self):
        from ashen_core import Renderer
        from studio.direct import Stage, shader
        def sample(sky, transmission=None):
            s = Stage(0,1)
            s.light(power=0,ambient=0,fog=0,horizon=(0,0,0),zenith=(0,0,0))
            s.camera((0,-3,1),(0,0,1),40)
            if transmission is None:
                s.add("box","#ffffff",(0,1,0),(4,.1,3),metallic=1,roughness=.04)
            else:
                s.add("box","#ffffff",(0,1,0),(4,.1,3),transmission=transmission,roughness=.04)
                s.add("box","#ffffff",(0,2,0),(4,.1,3),emission=1)
            source = shader({"GLSL_SKY":"sky = vec3(" + sky + ");"})
            with Renderer(64,36,128,1,source=source,lighting="ray",hdr=True,gi_samples=1) as r:
                return r.render(s.scene,s.view)[18,32].astype(float)
        red = sample("1,0,0")
        blue = sample("0,0,1")
        self.assertGreater(red[0]-red[2],.5)
        self.assertGreater(blue[2]-blue[0],.5)
        full = sample("0",1)
        half = sample("0",.5)
        self.assertGreater(full.min(),.7)
        np.testing.assert_allclose(half/full, .5, atol=.04)

    def test_precision_and_budget(self):
        from ashen_core import Renderer
        from studio.direct import Stage
        s = Stage(0,1)
        s.camera((0,-4,1),(0,0,1),45)
        s.add("sphere","#ffeedd",(0,0,1),.4,emission=5)
        with Renderer(128,72,128,1,bit_depth=16,subframes=2,tone_map="aces") as r:
            full = r.render(s.scene,s.view)
            self.assertEqual(full.dtype,np.uint16)
            self.assertGreater(np.unique(full).size,256)
            self.assertTrue((full % 257 != 0).any())
        with Renderer(96,64,128,1,hdr=True) as r:
            hdr = r.render(s.scene,s.view)
            self.assertEqual(hdr.dtype,np.float16)
            self.assertGreater(hdr.max(),1)
            self.assertTrue(np.isfinite(hdr).all())
        with self.assertRaisesRegex(ValueError,"memory_mb"):
            Renderer(1920,1080,memory_mb=1)
        with self.assertRaisesRegex(ValueError,"samples"):
            Renderer(128,72,128,4,lighting="gi")

    def test_two_live_draws_keep_their_context(self):
        from ashen_core import Renderer
        from ashen_core.renderer import capabilities
        from studio.direct import shader
        from studio.reel import blend
        s = lighting_stage()
        def layer(color):
            source = shader({"GLSL_POST": "color = vec3(" + color + ");"})
            return Renderer(64,36,128,1,source=source,bit_depth=16,subframes=2)

        task = dict(layers=[dict(at=0,fade=None),dict(at=0,fade=(0,1))],dim=None)
        with layer("1,0,0") as first:
            red = first.render(s.scene,s.view)
            with layer("0,0,1") as second:
                blue = second.render(s.scene,s.view)
                capabilities()  # A plan can also create and release a context.
                draws = [lambda t: first.still(s.scene,s.view),
                         lambda t: second.submit([(s.scene,s.view)]*2,t)]
                mixed = blend(draws,task,0,False)()
                np.testing.assert_allclose(mixed[12,24],[32768,0,32768],atol=2)
                np.testing.assert_array_equal(second.render(s.scene,s.view),blue)
            np.testing.assert_array_equal(first.render(s.scene,s.view),red)
        first.close()

    def test_sdr_fade_and_title_preserve_rgb16(self):
        from studio.reel import blend
        from studio.titles import _lay
        def draw(level):
            return lambda i: lambda: np.full((2,3,3),level,np.uint16)

        task = dict(layers=[dict(at=0,fade=None),dict(at=0,fade=(0,1))],dim=None)
        frame = blend([draw(100),draw(60000)],task,0,False)()
        self.assertEqual(frame.dtype,np.uint16)
        np.testing.assert_array_equal(frame,30050)
        _lay(frame,np.array([[1,.5,0]],np.float32),0,0,(255,0,0),1)
        np.testing.assert_array_equal(frame[0,0],[65535,0,0])
        np.testing.assert_array_equal(frame[0,1],[47792,15025,15025])
        np.testing.assert_array_equal(frame[0,2],30050)

    def test_static_light_does_not_reseed(self):
        from ashen_core import Renderer
        s = lighting_stage()
        with Renderer(128,72,128,1,lighting="gi",gi_samples=3,subframes=2) as r:
            a = r.render(s.scene,s.view)
            s.scene.surface_time = .731
            b = r.render(s.scene,s.view)
            np.testing.assert_array_equal(a,b)


class Export(unittest.TestCase):
    def test_h264_16bit(self):
        import encode
        with tempfile.TemporaryDirectory() as folder:
            frames = (np.full((36, 64, 3), i * 10000, np.uint16) for i in range(6))
            path = encode.write(Path(folder) / "film16.mp4", frames, 30, 64, 36, "h264")
            self.assertGreater(path.stat().st_size, 0)

    def test_prores_hq_16bit(self):
        import encode
        with tempfile.TemporaryDirectory() as folder:
            frames = (np.full((36, 64, 3), i * 10000, np.uint16) for i in range(6))
            path = encode.write(Path(folder) / "film.mov", frames, 30, 64, 36, "prores_hq")
            self.assertGreater(path.stat().st_size, 0)

    def test_hdr10_hevc_16bit(self):
        import encode
        if not encode.supports_hdr():
            self.skipTest("FFmpeg lacks 10-bit libx265")
        with tempfile.TemporaryDirectory() as folder:
            frames = (np.full((36, 64, 3), i * 10000, np.uint16) for i in range(6))
            path = encode.write(Path(folder) / "hdr.mp4", frames, 30, 64, 36, "hdr")
            self.assertGreater(path.stat().st_size, 0)


    def test_h264_and_hevc(self):
        import encode
        with tempfile.TemporaryDirectory() as folder:
            for codec in ("h264", "hevc"):
                frames = (np.full((36, 64, 3), i * 40, np.uint8) for i in range(6))
                path = encode.write(Path(folder) / f"{codec}.mp4", frames, 30, 64, 36, codec)
                self.assertGreater(path.stat().st_size, 0)


class NvidiaEgl(unittest.TestCase):
    """An NVIDIA GPU whose EGL driver is not registered should get a clear hint, nothing else."""

    def test_hint_only_when_software_and_unregistered(self):
        from unittest import mock
        if str(LINUX) not in sys.path:
            sys.path.insert(0, str(LINUX))
        import gl
        with mock.patch.object(gl.shutil, "which", return_value="/usr/bin/nvidia-smi"), \
                mock.patch.object(gl.os.path, "exists", return_value=False), \
                mock.patch.object(gl.os.path, "isfile", side_effect=lambda p: p == gl.NVIDIA_EGL[0]):
            with mock.patch.object(gl.Path, "glob", side_effect=AssertionError("Fallback scan ran")):
                hint = gl.nvidia_egl_hint("llvmpipe (LLVM 20.1, 256 bits)")
            self.assertIn("register-nvidia-egl.sh", hint)
            self.assertIn(gl.NVIDIA_EGL[0], hint)
            self.assertIsNone(gl.nvidia_egl_hint("NVIDIA L4/PCIe/SSE2"))
        with mock.patch.object(gl.shutil, "which", return_value=None):
            self.assertIsNone(gl.nvidia_egl_hint("llvmpipe (LLVM 20.1, 256 bits)"))


if __name__ == "__main__":
    unittest.main()
