"""Places from pictures on Linux: the native painting of hidden parts, and a place built and drawn from its picture."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image


def stripes(h, w, seed=3):
    """Vertical bands of three colours with a little grain, so that only a fill that copies patches continues them."""
    x = np.arange(w)
    band = np.array([[.8, .2, .1], [.1, .6, .2], [.15, .2, .7]])[(x//6) % 3]
    rng = np.random.default_rng(seed)
    return np.clip(np.broadcast_to(band, (h, w, 3))+rng.normal(0, .02, (h, w, 3)), 0, 1)


class NativePictureHelpers(unittest.TestCase):
    def test_fill_continues_what_surrounds_a_hole(self):
        from studio.place import fill
        rgb = stripes(96, 120)
        hole = np.zeros((96, 120), bool); hole[36:60, 46:76] = True
        painted = fill(rgb*~hole[..., None], hole, ~hole)
        self.assertEqual(painted.shape, rgb.shape)
        self.assertTrue(np.array_equal(painted[~hole], (rgb*~hole[..., None])[~hole]), "known pixels changed")
        inside = painted[hole]
        self.assertTrue(np.isfinite(inside).all())
        # The bands run on through the hole. A flat or smeared guess sits near the mean colour everywhere.
        err = np.abs(inside-rgb[hole]).mean()
        flat = np.abs(rgb[~hole].mean(0)-rgb[hole]).mean()
        self.assertLess(err, .35*flat, f"fill error {err:.3f} against {flat:.3f} for the mean colour")
        again = fill(rgb*~hole[..., None], hole, ~hole)
        self.assertTrue(np.array_equal(painted, again), "the same picture filled differently")

    def test_sharpen_pulls_a_soft_edge_tight(self):
        import ctypes as ct
        from scipy.ndimage import gaussian_filter
        from studio.place import native
        light = np.zeros((64, 64), "f4"); light[:, 32:] = 1
        light = np.ascontiguousarray(gaussian_filter(light, 3), "f4"); before = np.abs(np.diff(light[32])).max()
        native().ashen_picture_sharpen(light.ctypes.data_as(ct.c_void_p), 64, 64, 6, ct.c_float(.4), ct.c_float(900.))
        after = np.abs(np.diff(light[32])).max()
        self.assertTrue(np.isfinite(light).all())
        self.assertGreater(after, 1.2*before)
        self.assertAlmostEqual(float(light[:, :8].mean()), 0, delta=.02)
        self.assertAlmostEqual(float(light[:, -8:].mean()), 1, delta=.02)

    def test_no_first_look_without_vision(self):
        from studio.place import notice
        masks, seen = notice(stripes(40, 50))
        self.assertEqual(masks.shape, (0, 40, 50))
        self.assertEqual(seen, {"people": [], "faces": []})

    def test_several_pictures_say_they_need_a_mac(self):
        from studio import around, sides
        from studio.schema import Problem
        with tempfile.TemporaryDirectory() as tmp, patch.object(around, "native", object):      # on a Mac too
            here = Path(tmp); (here/"around").mkdir()
            Image.fromarray(np.uint8(stripes(64, 48)*255)).save(here/"around"/"front-0.jpg")
            with self.assertRaisesRegex(Problem, "several pictures needs a Mac"):
                sides.load(here, {"around": {"front-0.jpg": 0}})


class PlaceFromPicture(unittest.TestCase):
    def test_a_place_builds_and_looks_like_its_picture(self):
        from studio import places
        from studio.render import glimpse
        from studio.scene import Shot
        h, w = 216, 384
        y = np.arange(h)[:, None, None]/h
        sky = np.array([.35, .55, .85])*(1-y)+np.array([.85, .8, .7])*y
        floor = np.broadcast_to(np.array([.42, .35, .25]), (h, w, 3))*(1+.25*np.sin(np.arange(w)/5.)[None, :, None])
        rgb = np.where(y < .5, sky, floor)
        rgb[70:150, 150:230] = [.75, .12, .1]                       # a red block standing on the floor
        picture = Image.fromarray(np.uint8(np.clip(rgb, 0, 1)*255+.5))
        reading = {"horizon": 108, "fov": 40.0, "eye": 1.6, "floor": [[0, 110], [w, 110]], "far": 60,
                   "camera": {"move": "push", "look": "block"},
                   "things": {"block": {"outline": [[150, 70], [230, 70], [232, 110], [230, 150], [150, 150], [148, 110]]}}}
        with tempfile.TemporaryDirectory() as tmp, patch.object(places, "HOME", Path(tmp)):
            here = Path(tmp)/"stand"; here.mkdir()
            picture.save(here/"picture.png"); (here/"reading.json").write_text(json.dumps(reading))
            place = places.load("stand")
            self.assertEqual(sorted(q["name"] for q in json.loads((here/"built.json").read_text())["layers"]), ["block", "room"])
            q = places.film("stand", place, {"move": "still", "aspect": "wide"}, 2)
            drawn = np.asarray(glimpse(Shot(q), at=0, size=f"{w}x{h}", quality="standard").convert("RGB"), float)
        seen = np.asarray(picture, float)
        self.assertLess(np.abs(drawn-seen).mean(), 10, "the place seen from where the picture was taken should be the picture")
        red = drawn[85:135, 165:215].mean((0, 1)); self.assertGreater(red[0], 150); self.assertLess(red[1], 70)

    def test_dark_and_light_tones_come_out_as_in_the_picture(self):
        """A picture keeps its own light. Its sRGB colours went through a 2.2 power at the end, which lifted 20 to 27."""
        from studio import places
        from studio.render import glimpse
        from studio.scene import Shot
        h, w = 216, 384
        levels = np.array([8, 20, 45, 90, 160, 230])
        rgb = np.repeat(np.repeat(levels, w//6)[None, :], h, 0)
        rgb = np.dstack((rgb, rgb*.9, rgb*.8)).round().astype("u1")
        rgb[:h//2] = np.clip(rgb[:h//2].astype(int)+np.arange(h//2)[:, None, None]//18, 0, 255)      # enough change to read as a picture
        picture = Image.fromarray(rgb)
        reading = {"horizon": 108, "fov": 40.0, "eye": 1.6, "floor": [[0, 110], [w, 110]], "far": 60, "camera": {"move": "push"}, "things": {}}
        with tempfile.TemporaryDirectory() as tmp, patch.object(places, "HOME", Path(tmp)):
            here = Path(tmp)/"tones"; here.mkdir()
            picture.save(here/"picture.png"); (here/"reading.json").write_text(json.dumps(reading))
            place = places.load("tones")
            q = places.film("tones", place, {"move": "still", "aspect": "wide"}, 2)
            for quality in ("standard", "film"):
                drawn = np.asarray(glimpse(Shot(q), at=0, size=f"{w}x{h}", quality=quality).convert("RGB"), float)
                for i, level in enumerate(levels):
                    x0 = i*(w//6)+16; patch_ = drawn[150:200, x0:x0+(w//6)-32].mean((0, 1)); want = rgb[150:200, x0:x0+(w//6)-32].mean((0, 1))
                    if quality == "film" and level > 200:
                        continue                                  # bloom adds a little light round the brightest band
                    with self.subTest(quality=quality, level=int(level)):
                        np.testing.assert_allclose(patch_, want, atol=1 if quality == "standard" else 1.5)

    def test_colours_a_figure_carries_come_out_as_they_were(self):
        """A figure from a picture has its colours in its vertices, in the finish's 2.2 power and not as an sRGB texture."""
        from ashen_core import Renderer
        from studio.direct import Stage
        from studio.sculpt import Figure
        levels = np.array([8, 20, 45, 90, 160]); n = len(levels)
        points, surface = [], []
        for i, level in enumerate(levels):
            a, b = i-n/2, i-n/2+1
            points += [(a, 0, -2), (b, 0, -2), (b, 0, 2), (a, 0, 2)]
            surface += [[*[(level/255)**2.2]*3, 0, 0, -8]]*4
        corners = (np.array([0, 1, 2, 0, 2, 3])+4*np.arange(n)[:, None]).reshape(-1).astype("u4")
        panel = Figure(points, np.tile([0, -1, 0], (4*n, 1)), np.array(surface, "f4"), corners)
        with Renderer(200, 60, 64, 1) as r:
            for beside in (False, True):                          # alone, and with a textured picture in the same scene
                s = Stage(0, 1); s.camera((0, -6, 0), (0, 0, 0), 18); s.scene.fog = 0; s.add(panel, "#ffffff")
                if beside: s.picture(np.full((8, 8, 3), 200, "u1"), pos=(0, 2, -6), width=1)
                drawn = r.render(s.scene, s.view, shadows=False)[..., :3].astype(float)
                for i, level in enumerate(levels):
                    x = (i-n/2+.5)/(6*np.tan(np.radians(9)))*30+100       # the middle of the band, 30 pixels to half the height
                    with self.subTest(beside=beside, level=int(level)):
                        np.testing.assert_allclose(drawn[30, round(x)], level, atol=1)


class BringOnLinux(unittest.TestCase):
    def test_a_picture_is_no_model(self):
        from studio import agent
        from studio.opengl import OpenGLStudio
        from studio.schema import Problem
        backend = OpenGLStudio()
        self.assertTrue(backend.capabilities()["places"])
        with self.assertRaisesRegex(Problem, "saved model name. A picture goes in as picture"):
            agent.act("bring", {"model": "fox"}, local=True, backend=backend)


if __name__ == "__main__":
    unittest.main()
