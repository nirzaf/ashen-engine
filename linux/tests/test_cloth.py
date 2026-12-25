"""Exercise the shared native solver through Studio's Linux entry point."""
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

from studio import cloth


class LinuxCloth(unittest.TestCase):
    def test_compiler_only_needed_on_cache_miss(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = cloth.LIBRARY.parents[1]
            with mock.patch.object(cloth, "LIBRARY", root / ".build/ashen.dylib"):
                self.assertEqual(cloth.linux_status()["status"], "source_unavailable")
            (root / "linux").symlink_to(source / "linux")
            (root / "mac").symlink_to(source / "mac")
            with mock.patch.object(cloth, "LIBRARY", root / ".build/ashen.dylib"):
                with mock.patch("shutil.which", return_value=None):
                    self.assertEqual(cloth.linux_status()["status"], "compiler_required")
                    with self.assertRaisesRegex(RuntimeError, "C[+][+]17"):
                        cloth._linux_library()
                with mock.patch("shutil.which", return_value="/usr/bin/clang++"):
                    self.assertEqual(cloth.linux_status(), {"status": "build_on_use", "compiler": "clang++"})
                self.assertFalse((root / ".build").exists())
                library = cloth._linux_library()
                self.assertTrue(library.is_file())
                with mock.patch("shutil.which", return_value=None):
                    self.assertEqual(cloth.linux_status()["status"], "cached")
                    self.assertEqual(cloth._linux_library(), library)

    def test_pins_wind_and_fabric(self):
        from ashen_core import Renderer
        from studio.direct import Stage
        points, quads = cloth.sheet(1, 1, 7, 7)
        links, give = cloth.weave(points, quads)
        free = np.ones(len(points))
        free[:7] = 0
        fabric = cloth.Fabric(quads, len(points), rounds=1)
        panel = cloth.Cloth(points, links, faces=cloth.triangles(quads), freedom=free,
                            give=give, gust=0, weight=.005)
        pins = points + [.1, 0, 0]
        for i in range(24):
            pose = panel.step(i/60, 1/60, wind=(0, 4, 0), pins=pins)
        np.testing.assert_allclose(pose[:7], pins[:7], atol=1e-6)
        self.assertGreater(pose[-7:, 1].mean(), .1)
        lengths = np.linalg.norm(pose[links[:, 0]]-pose[links[:, 1]], axis=1)
        self.assertLess(np.max(abs(lengths - panel.rest)), .01)

        stage = Stage(0, 1)
        stage.camera((0,-2,-.5), (0,0,-.5), 45)
        stage.light((0,-1,1), ambient=.5, fog=0)
        stage.add(fabric.mesh(pose, (.9,.02,.01)))
        with Renderer(128, 96, 128, 1) as renderer:
            rgb = renderer.render(stage.scene, stage.view).astype(int)
        self.assertGreater(np.count_nonzero(rgb[:, :, 0] - rgb[:, :, 1] > 50), 300)

    def test_record_without_settling_uses_initial_pose(self):
        strand = cloth.Cloth([[0,0,1], [1,0,1]], [[0,1]], freedom=[0,0])
        def pins(t):
            return [[0,0,1+t], [1,0,1+t]]

        # Make an unwritten interpolation sample observable on every allocator.
        allocate = np.empty
        def empty(shape, *args, **kwargs):
            a = allocate(shape, *args, **kwargs)
            if a.shape == (5, 2, 3):
                a.fill(np.nan)
            return a

        with mock.patch.object(np, "empty", empty):
            pose = strand.record(1, rate=2, settle=0, pins=pins)
        np.testing.assert_allclose(pose(.25)[:, 2], 1.21875)
        np.testing.assert_array_equal(pose(1), pins(1))
        np.testing.assert_array_equal(pose(2), pins(1))

    def test_zero_duration_holds_both_sides(self):
        points = [[0,0,1], [1,0,1]]
        pose = cloth.Cloth(points, [[0,1]], freedom=[0,0]).record(0, settle=0)
        for t in (-1, 0, 1):
            np.testing.assert_array_equal(pose(t), points)

    def test_short_record_and_reused_pin_buffer(self):
        pins = np.array([[0,0,1], [1,0,1]], "f4")
        strand = cloth.Cloth(pins, [[0,1]], freedom=[0,0])
        times = []
        def move(t):
            times.append(t)
            pins[:, 2] = 1 + t
            return pins

        pose = strand.record(.01, rate=10, settle=0, pins=move)
        self.assertEqual(times, [0, .01])
        np.testing.assert_allclose(pose(.005)[:, 2], 1.005)
        np.testing.assert_array_equal(pose(.01), pins)
        pins[:, 2] = 1
        strand.step(0, .1, pins=pins)
        pins[:, 2] = 3
        np.testing.assert_array_equal(strand.pins[:, 2], 1)

    def test_changing_capsule_count(self):
        strand = cloth.Cloth([[.1,0,0], [2,0,.01]], [[0,1]], give=1)
        capsule = [0,0,-1,.5, 0,0,1,.5]
        bodies = np.array([[5,0,-1,.5, 5,0,1,.5]], "f4")
        strand.step(0, .01, bodies=bodies)
        bodies[0, 0] = 6
        self.assertEqual(strand.bodies[0, 0], 5)
        pose = strand.step(.01, .01, bodies=[bodies[0], capsule])
        self.assertGreaterEqual(pose[0, 0], .5)
        strand.step(.02, .01, bodies=[])
        strand.step(.03, .01, bodies=[capsule])
        with self.assertRaisesRegex(ValueError, "capsule"):
            strand.step(.04, .01, bodies=[[0, 0, 0]])
        with self.assertRaisesRegex(ValueError, "pin"):
            strand.step(.04, .01, pins=[[0, 0, 0]])

    def test_capsule_and_floor(self):
        strand = cloth.Cloth([[.1,0,0], [2,0,.01]], [[0,1]], give=1, floor=0)
        pose = strand.step(0, .1, bodies=[[0,0,-1,.5, 0,0,1,.5]])
        self.assertAlmostEqual(pose[0, 0], .5, places=4)
        self.assertEqual(pose[1, 2], 0)
