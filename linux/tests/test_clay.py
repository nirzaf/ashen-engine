"""What a sculpting stroke's own colour reaches."""
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

BASE, RED, BLUE = "#808080", "#ff0000", "#0000ff"


class Colors(unittest.TestCase):
    def setUp(self):
        from studio import clay
        try:
            clay._native()
        except RuntimeError as e:
            self.skipTest(str(e))
        kept = tempfile.TemporaryDirectory()
        self.addCleanup(kept.cleanup)
        change = mock.patch.object(clay, "KEPT", Path(kept.name))
        change.start()
        self.addCleanup(change.stop)

    def raw(self, *strokes, finest=None):
        from studio.clay import Clay
        p, _, look, _ = Clay({"thing": {"look": "matte", "color": BASE, "strokes": list(strokes)}}).raw("thing", finest=finest)
        return p, look[:, :3]

    def assert_color(self, found, color):
        from studio.clay import Clay
        self.assertGreater(len(found), 50)
        np.testing.assert_allclose(found, np.broadcast_to(np.float32(Clay.tint(color)), found.shape), atol=1e-3)

    def test_a_mirrored_pair_wears_the_same_colors(self):
        # A sole with its own colour, on one shoe and on the other.
        shoe = {"at": [2.3, 0, 0], "mirror": True, "strokes": [
            {"add": "limb", "path": [[0, 0, 1.5, 1.5], [0, 0, 8, 1.5]]},
            {"add": "block", "at": [0, -1, .3], "size": [2.2, 3, .3], "color": RED}]}
        p, color = self.raw(shoe, finest=.15)      # coarse cells feel both shoes at once
        for side in (p[:, 0] > 0, p[:, 0] < 0):
            self.assert_color(color[side & (p[:, 2] > .8)], BASE)
            self.assert_color(color[side & (p[:, 2] < .4)], RED)
        p, color = self.raw(dict(shoe, alone=True, strokes=[*shoe["strokes"], {"keep": "block", "size": [2, 5, 10]}]))
        for side in (p[:, 0] > 0, p[:, 0] < 0): self.assert_color(color[side & (p[:, 2] < .4)], RED)

    def test_a_color_stays_with_its_stroke(self):
        p, color = self.raw({"add": "ball", "at": [0, 0, 0], "size": 2, "color": RED}, {"add": "ball", "at": [4.4, 0, 0], "size": 2})
        self.assert_color(color[p[:, 0] < 2.2], RED)
        self.assert_color(color[p[:, 0] > 2.2], BASE)

    def test_later_strokes_still_join_what_was_painted(self):
        p, color = self.raw({"add": "ball", "at": [0, 0, 0], "size": 2, "color": RED},
                            {"paint": BLUE, "shape": "ball", "at": [4.4, 0, 0], "size": 2.1, "width": .1},
                            {"add": "ball", "at": [4.4, 0, 0], "size": 2})
        self.assert_color(color[p[:, 0] > 2.2], BLUE)


if __name__ == "__main__":
    unittest.main()
