"""Run Ashen's original renderer tests and headless-specific checks on one device."""
import argparse
from functools import partial
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "gpu"), str(ROOT / "mac"), str(ROOT / "Ashen Core/tests")]

from ashen_core import Camera, Material, Scene, box
import test_core
import test_shadow_receivers
import backend
import video
from video import stream
from studio import agent
from studio_backend import WarpStudio
from studio.scene import Surface, glow


class HeadlessTests(unittest.TestCase):
    def test_empty_scene_clipping_and_lifetime(self):
        s = Scene()
        cam = Camera.look_at((0, -2, 1), (0, 0, 1), near=1, far=3)
        with self.renderer(41, 27, samples=2) as r:
            sky = r.render(s, cam)
            self.assertEqual(sky.dtype, np.uint8)
            self.assertFalse(np.array_equal(sky[0], sky[-1]))
            s.add(box(.2, .2, 2), Material("#dd3300"), (0, -1.6, 0))
            s.add(box(.2, .2, 2), Material("#dd3300"), (0, 2, 0))
            np.testing.assert_array_equal(sky, r.render(s, cam))
            s.add(box(.2, .2, 2), Material("#dd3300"))
            self.assertFalse(np.array_equal(sky, r.render(s, cam)))
        with self.assertRaisesRegex(RuntimeError, "closed"):
            r.render(s, cam)

    def test_frozen_geometry_tracks_camera_light_and_shadows(self):
        from copy import copy
        scene = Scene()
        scene.add(box(9, 9, .2), Material("#927b60"), (0, 0, -.2), casts_shadow=False)
        scene.add(box(2, 2, 2), Material("#af8058"))
        camera = Camera.look_at((5, -7, 4), (0, 0, 1))
        other = Camera.look_at((6, -4, 5), (0, 0, 1))
        later = copy(scene)
        later.ambient = .12
        with self.renderer(96, 54, samples=1) as r:
            first = r.render(scene, camera)
            moved = r.render(later, other)
            unshadowed = r.render(later, other, shadows=False)
            self.assertFalse(np.array_equal(first, moved))
            self.assertFalse(np.array_equal(moved, unshadowed))
            scene._static_token = later._static_token = object()
            with patch.object(backend, "mesh", wraps=backend.mesh) as build:
                np.testing.assert_array_equal(r.render(scene, camera), first)
                np.testing.assert_array_equal(r.render(later, other), moved)
                self.assertEqual(build.call_count, 2)  # geometry and the one caster
                np.testing.assert_array_equal(r.render(later, other, shadows=False), unshadowed)
                self.assertEqual(build.call_count, 3)
                np.testing.assert_array_equal(r.render(scene, camera), first)
                self.assertEqual(build.call_count, 5)
                empty = Scene()
                empty._static_token = object()
                sky = r.render(empty, camera)
                self.assertFalse(np.array_equal(first, sky))
                np.testing.assert_array_equal(r.render(scene, camera), first)
                self.assertEqual(build.call_count, 7)
        self.assertIsNone(r._geometry)

    def test_material_tracks_refresh_without_rebuilding_fixed_meshes(self):
        from studio.scene import Shot
        data = dict(version="1", duration=1, camera=dict(eye=[2,-6,3], target=[0,0,0], fov=40),
                    materials=dict(gold=dict(color="#fa8030"), blue=dict(color="#1266aa")),
                    objects=dict(a=dict(shape="box", material="gold", position=[-.8,0,0]),
                                 b=dict(shape="box", material="blue", position=[.8,0,0])),
                    tracks={"materials.gold.emission": [[0,0], [1,2]],
                            "materials.blue.roughness": [[0,.1], [1,.9]]})
        shot = Shot(data)
        self.assertFalse(shot.static)
        frames = [shot.frame(t) for t in (0, .5, 1, 0)]
        studio = WarpStudio(self.device)
        with self.renderer(96,54,samples=1) as fresh:
            expected = [fresh.render(*frame) for frame in frames]
        self.assertFalse(np.array_equal(expected[0], expected[2]))
        for reuse in (True, False):
            _, settings = studio.resolve(dict(reuse=reuse, samples=1), "render", "draft", 96,54,4,24)
            settings["bit_depth"] = 8  # movies use RGB16
            with self.renderer(96,54,**settings) as r, patch.object(backend, "mesh", wraps=backend.mesh) as build:
                for frame, pixels in zip(frames, expected):
                    np.testing.assert_array_equal(r.render(*frame), pixels)
                self.assertEqual(build.call_count, 1 if reuse else 4)

    def test_mesh_reuse_checks_placement_order_and_shadow_membership(self):
        from studio.world import settle
        scene = Scene()
        cam = Camera.look_at((1,-6,3), (0,0,0))
        shape = settle(box(1,1,1))
        a = scene.add(shape, Material("#fa8030"), (-1,0,0))
        scene.add(shape, Material("#1266aa"), (1,0,0))
        with self.renderer(80,48,reuse_meshes=True) as r, patch.object(backend, "flatten", wraps=backend.flatten) as pack:
            first = r.render(scene, cam)
            a.position[2] += .5
            moved = r.render(scene, cam)
            self.assertFalse(np.array_equal(first, moved))
            a.transform[0,0] *= .5
            r.render(scene, cam)
            scene.objects.reverse()
            r.render(scene, cam)
            a.casts_shadow = False
            r.render(scene, cam)
            self.assertEqual(pack.call_count, 5)
            a.mesh = box(1,1,1)
            r.render(scene, cam)
            r.render(scene, cam)
            self.assertEqual(pack.call_count, 7)

    def test_swarm_material_changes_and_in_place_motion(self):
        from studio.swarm import Swarm
        from studio.world import settle
        cam = Camera.look_at((0,-5,2), (0,0,.3))
        scene = Scene()
        shape = settle(box(.4,.4,.4))
        scene.add(shape, Material("#1266aa"), (1.5,0,.4), casts_shadow=False)
        crowd = Swarm(shape, [[-1,0,.4],[0,0,.4]], color="#ee5500")
        scene.objects.extend([Swarm(shape, []), crowd])
        with self.renderer(96,54,samples=1) as fresh, self.renderer(96,54,samples=1,reuse_meshes=True) as r:
            def check():
                expected = fresh.render(scene, cam)
                with patch.object(backend, "mesh", wraps=backend.mesh) as build:
                    np.testing.assert_array_equal(r.render(scene, cam), expected)
                    return build.call_count, expected

            count, first = check()
            self.assertEqual(count, 2)
            crowd.records[0,24:27] = (0,1,0)
            crowd.records[1,19] = .8
            crowd.records[1,28:31] = (.2,.8,.1)
            count, lit = check()
            self.assertFalse(np.array_equal(first, lit))
            self.assertEqual(count, 0)
            crowd.records[1,19] = np.nan
            with self.assertRaisesRegex(ValueError, "finite"):
                r.render(scene, cam)
            crowd.records[1,19] = .8
            self.assertEqual(check()[0], 0)
            crowd.records[1,3] += .4
            self.assertEqual(check()[0], 2)
            crowd.records[0,12] *= -1
            self.assertEqual(check()[0], 2)
            crowd.casts_shadow = False
            self.assertEqual(check()[0], 1)
            scene.objects[-1] = crowd.subset([1])
            self.assertEqual(check()[0], 1)

    def test_device_and_shader_boundaries(self):
        with self.assertRaisesRegex(RuntimeError, "unavailable"):
            backend.device_for("cuda:999999")
        with self.assertRaisesRegex(ValueError, "Metal"):
            self.renderer(source=b"custom Metal code")
        with self.assertRaises(ValueError):
            self.renderer(samples=8)

    def test_missing_packages_report_setup(self):
        result = subprocess.run([sys.executable, "-I", "-S", "-B", str(ROOT / "gpu"), "agent", "capabilities"],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 1)
        error = json.loads(result.stdout)
        self.assertEqual(error["path"], "dependency")
        self.assertIn("gpu/requirements", error["message"])

    def test_missing_ffmpeg_keeps_previews_available(self):
        studio = WarpStudio(self.device)
        args = dict(scene="start", dry_run=True)
        with patch.object(video._encode, "ffmpeg", side_effect=RuntimeError("FFmpeg is unavailable")):
            caps = studio.capabilities()
            self.assertEqual((caps["codecs"], caps["nvenc"]), ({}, {}))
            plan = agent.run("preview", args, backend=studio)["plan"]
            self.assertEqual(plan["output_precision"], "RGB8")
            with self.assertRaisesRegex(ValueError, "h264 unavailable.*FFmpeg"):
                agent.run("render", args, backend=studio)

    def test_python_and_mcp_plans_and_unsupported_hooks(self):
        studio = WarpStudio(self.device)
        settings = dict(dry_run=True, quality="high", subframes=7, gi_samples=3, aperture=10, focus=2.)
        call = agent.tool_result("ashen_preview", dict(settings, scene="start"), backend=studio)
        self.assertFalse(call["isError"])
        json_plan = json.loads(call["content"][0]["text"])["plan"]
        with tempfile.TemporaryDirectory() as directory, patch.object(sys, "path", list(sys.path)):
            script = Path(directory) / "shot.py"
            source = "def build(s, t): pass\n"
            script.write_text(source)
            plan = agent.run("preview", settings, script=script, backend=studio)["plan"]
            for key in ("quality", "subframes", "gi_samples", "aperture", "focus", "effective_msaa", "precision"):
                self.assertEqual(plan[key], json_plan[key])
            for hook in ("GLSL_MOVE", "POST"):
                script.write_text(source + f'{hook} = "// custom hook"\n')
                with self.assertRaisesRegex(ValueError, "OpenGL.*Metal"):
                    agent.run("preview", settings, script=script, backend=studio)

    def test_studio_plan_and_capabilities(self):
        studio = WarpStudio(self.device)
        caps = agent.run("capabilities", {}, backend=studio)
        self.assertEqual(caps["backend"], "CPU" if self.device == "cpu" else "CUDA")
        args = {"scene": "start", "size": "4k", "fps": 60, "dry_run": True}
        plan = agent.run("render", args, backend=studio)["plan"]
        self.assertEqual(plan["internal"], [3840, 2160])
        self.assertEqual((plan["quality"], plan["codec"], plan["samples"]), ("film", "h264", 1))
        for quality, expected in {"draft":(1,0), "standard":(1,0), "film":(4,0), "high":(4,4),
                                  "cinema":(4,8), "master":(8,24)}.items():
            plan = agent.run("render", dict(args, quality=quality, codec="h264"), backend=studio)["plan"]
            self.assertEqual((plan["subframes"],plan["gi_samples"]), expected)
            self.assertEqual(plan["quality"], quality)
            self.assertEqual(plan["effective_msaa"], 1)
        for option in ({"quality":"film","gi_samples":2}, {"lighting":"direct","ray_depth":2},
                       {"codec":"hdr","tone_map":"aces"}, {"scale": "performance"}):
            result = agent.tool_result("ashen_render", {**args, **option}, backend=studio)
            self.assertTrue(result["isError"])
        self.assertIn("hdr", agent.inputs("render", backend=studio)["properties"]["codec"]["enum"])

    def test_optical_paths_and_lamps(self):
        scene = Scene(ambient=.03, fog=0)
        cam = Camera.look_at((0,-2,.5),(0,0,.5), fov=35)
        glass = scene.add(box(.75,.2,.8), Surface("#87babc", transmission=.98), (0,0,.1))
        scene.add(box(3,.04,2), Surface("#ff6222", emission=1.8), (0,.7,-.2))
        scene.add(box(2,.1,2), Surface("#444444"), (.8,.35,-.2))
        with self.renderer(96,64,samples=1,lighting="reflections",subframes=2,ray_depth=4) as r:
            before = r.render(scene,cam)
            self.assertEqual((r.device["geometry_packs"],r.device["geometry_reuses"]), (1,1))
            glass.material = Surface("#87babc", transmission=.98, thickness=.002)
            thin = r.render(scene,cam)
            self.assertGreater(thin[32,48,0], int(before[32,48,0])+15)
            glass.material = Surface("#87babc")
            scene.area_position, scene.area_radius = (1.,-.8,2.), .45
            plain = r.render(scene,cam)
            scene.lamps = [glow((0.,-.5,.5),power=1.,radius=.04,aim=(0.,0.,.5))]
            lit = r.render(scene,cam)
            self.assertGreater(lit[32,48,:].mean(), plain[32,48,:].mean()+10)
            np.testing.assert_array_equal(lit,r.render(scene,cam))

    def test_focus_resolved_for_every_pose(self):
        cam = Camera.look_at((0,-3,1),(0,0,1))
        def pose(distance):
            s = Scene()
            s.focus_m = distance
            s.add(box(.5,.3,1), Material("#ffeedd"), (0,-1,.5))
            return s,cam
        with self.renderer(96,64,samples=1,aperture=120,subframes=2) as r:
            mixed = r.submit(iter([pose(.8),pose(2.)]), 0)()
            self.assertEqual(r.device["focus_m"], 2.)
            self.assertEqual(r.device["focus_samples_m"], [.8, 2.])
            self.assertEqual(r.device["geometry_refits"], 1)
            flat = r.render(*pose(2.))
            self.assertGreater(np.abs(flat.astype(int)-mixed).max(),20)
            r.render(*pose(None))
            self.assertEqual(r.device["focus_m"], 3.)
        with self.renderer(96,64,samples=1,aperture=120,subframes=2,focus=2.) as r:
            fixed = r.submit(iter([pose(.8),pose(2.)]), 0)()
            np.testing.assert_array_equal(flat,fixed)
            self.assertEqual(r.device["focus_samples_m"], [2., 2.])

        with self.renderer(96,64,samples=1,subframes=2) as r:
            scene, camera = pose(2.)
            scene.aperture_mm = 120
            np.testing.assert_array_equal(r.render(scene,camera), flat)
            self.assertEqual(r.device["focus_samples_m"], [2., 2.])
            r.render(*pose(None))
            self.assertEqual(r.device["focus_samples_m"], [])
            self.assertIsNone(r.device["focus_m"])

    def test_hdr_precision_and_gi(self):
        scene = Scene()
        scene.add(box(1,1,1), Surface("#ffbb88",emission=5))
        scene.add(box(5,5,.1), Surface("#c7bfa0"), (0,0,-.1))
        cam = Camera.look_at((0,-3,1.3),(0,0,.5))
        opts = dict(samples=1,lighting="gi",ray_depth=2,gi_samples=5,bounces=2,adaptive=.01,denoise=.2)
        with self.renderer(96,64,**opts,hdr=True) as r:
            linear = r.render(scene,cam)
            self.assertEqual(linear.dtype,np.float32)
            self.assertGreater(linear.max(), 1.)
            self.assertTrue(np.isfinite(linear).all())
        with self.renderer(96,64,**opts,bit_depth=16,tone_map="aces") as r:
            deep = r.render(scene,cam)
            self.assertEqual(deep.dtype,np.uint16)
            self.assertGreater(np.unique(deep).size,256)
            self.assertTrue((deep%257 != 0).any())
        with self.assertRaisesRegex(ValueError, "budget"):
            self.renderer(1920,1080,memory_mb=1)

    def test_failed_stream_does_not_publish(self):
        def broken(t):
            raise ValueError("invalid frame")
        with tempfile.TemporaryDirectory() as folder:
            movie = Path(folder) / "film.mp4"
            with self.assertRaisesRegex(ValueError, "invalid frame"):
                stream(movie, broken, 2, 24, 16, 16)
            self.assertEqual(list(Path(folder).iterdir()), [])

    def test_movies_keep_their_colors(self):
        """A player that takes HD video as BT.709 shows the color that was drawn, and the file names it."""
        red = np.full((64, 64, 3), (200, 30, 0), np.uint8)
        for name in ("film.mp4", "film.mov"):
            with self.subTest(name), tempfile.TemporaryDirectory() as folder:
                movie = Path(folder) / name
                stream(movie, lambda t: lambda: red, 3, 24, 64, 64)
                shown = subprocess.run(["ffmpeg", "-nostdin", "-hide_banner", "-i", str(movie), "-frames:v", "1",
                                        "-f", "rawvideo", "-pix_fmt", "yuv444p", "-"], capture_output=True)
                y, u, v = np.frombuffer(shown.stdout, np.uint8).reshape(3, 64, 64)[:, 32, 32].astype(float)
                y, u, v = (y - 16) / 219, (u - 128) / 224, (v - 128) / 224
                rgb = 255 * np.array([y + 1.5748 * v, y - .1873 * u - .4681 * v, y + 1.8556 * u])
                np.testing.assert_allclose(rgb, (200, 30, 0), atol=3)
                # Named once, bt709 covers the matrix, the primaries and the transfer.
                self.assertRegex(shown.stderr.decode(), r"Stream #0:0.*[( ]bt709, progressive\)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    renderer = partial(backend.Renderer, device=args.device)
    # Bind the shared contract tests without changing the release trees.
    test_core.Renderer = test_shadow_receivers.Renderer = renderer
    HeadlessTests.renderer = staticmethod(renderer)
    HeadlessTests.device = args.device
    suite = unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromModule(m)
                               for m in (test_core, test_shadow_receivers, sys.modules[__name__]))
    raise SystemExit(not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful())
