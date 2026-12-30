"""Lamps on sculptures in Metal. Run with .venv-metal/bin/python -I -B mac/tests/test_lamps.py after ./run.sh setup."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# A stalk of skin with a cloth collar, an eye and long loose fur.
STALK = {"parts": {
    "skin": {"look": "skin", "color": "#c98f72", "stem": {"add": "limb", "path": [[0, 0, 0, 2], [0, 0, 10, 2], [0, 0, 20, 2]]}},
    "collar": {"look": "cloth", "color": "#b0b0b0", "ring": {"add": "limb", "path": [[0, 0, 5, 2.5], [0, 0, 8, 2.5]]}},
    "ball": {"look": "eye", "color": "#5a7078", "ball": {"add": "ball", "at": [0, -2, 16], "size": 1}},
    "fur": {"grow": "fur", "on": "skin", "length": 3, "color": "#8a5a30"}}}
RED, BLUE = [((x, -1.2, .3), color, 3) for x, color in ((-.3, "#ff2010"), (.3, "#1020ff"))]


class Lamps(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from studio import clay
        from studio.sculpture import build
        kept = tempfile.TemporaryDirectory()
        cls.addClassCleanup(kept.cleanup)
        with mock.patch.object(clay, "KEPT", Path(kept.name)):
            cls.parts = build(STALK).meshes

    def shoot(self, name, *lamps):
        from ashen_core import Renderer
        from studio.direct import Stage
        stage = Stage(0, 1)
        stage.camera((.5, -.6, .16), (0, 0, .1), 25)
        stage.light((.3, -1, .8), power=0, ambient=0, fog=0)
        if name:
            stage.add(self.parts[name], name=name)
        stage.lamp((0, 3, .1), power=.5)        # behind, where it lights nothing in view
        for lamp in lamps:
            stage.lamp(*lamp)
        with Renderer(192, 192, 512, 4) as renderer:
            return renderer.render(stage.scene, stage.view).astype(int)

    def test_every_lamp_gives_its_part_in_any_order(self):
        empty = self.shoot(None, RED, BLUE)
        for name in self.parts:
            with self.subTest(part=name):
                one, other = self.shoot(name, RED, BLUE), self.shoot(name, BLUE, RED)
                there = np.abs(one-empty).max(2) > 20
                self.assertGreater(np.count_nonzero(there), 50)
                one, other = one[there].mean(0), other[there].mean(0)
                self.assertLess(np.abs(one-other).max(), 6, "the order of the lamps shows")
                # Red comes from the red lamp alone and blue from the blue one.
                for lamp, channel in ((RED, 0), (BLUE, 2)):
                    alone = self.shoot(name, lamp)[there].mean(0)
                    self.assertGreater(one[channel], .8*alone[channel], "a lamp is left out")


if __name__ == "__main__":
    unittest.main()
