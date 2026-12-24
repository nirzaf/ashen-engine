"""Run Ashen's original renderer tests and headless-specific checks on one device."""
import argparse
from functools import partial
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "gpu"), str(ROOT / "mac"), str(ROOT / "Ashen Core/tests")]

from ashen_core import Camera, Material, Scene, box
import test_core
import test_shadow_receivers
import backend
from video import stream
from studio import agent
from studio_backend import WarpStudio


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

    def test_device_and_shader_boundaries(self):
        with self.assertRaisesRegex(RuntimeError, "unavailable"):
            backend.device_for("cuda:999999")
        with self.assertRaisesRegex(ValueError, "Metal"):
            self.renderer(source=b"custom Metal code")
        with self.assertRaises(ValueError):
            self.renderer(samples=8)

    def test_studio_plan_and_capabilities(self):
        studio = WarpStudio(self.device)
        caps = agent.run("capabilities", {}, backend=studio)
        self.assertEqual(caps["backend"], "CPU" if self.device == "cpu" else "CUDA")
        args = {"scene": "start", "size": "4k", "fps": 60, "dry_run": True}
        plan = agent.run("render", args, backend=studio)["plan"]
        self.assertEqual(plan["internal"], [3840, 2160])
        self.assertEqual((plan["quality"], plan["codec"], plan["samples"]), ("standard", "h264", 4))
        for option in ({"quality": "cinema"}, {"codec": "hdr"}, {"scale": "performance"}):
            result = agent.tool_result("ashen_render", {**args, **option}, backend=studio)
            self.assertTrue(result["isError"])
        self.assertIn("hdr", agent.inputs("render")["properties"]["codec"]["enum"])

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
