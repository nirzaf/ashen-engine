"""How finely strand parts are asked for: one choice for a whole shot, and coarser far off. Both off unless asked for."""
import os
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

from studio import surfaces
from studio.render import Drawing


class Part:
    """A part that only says how finely it was asked for."""

    def __init__(self, alive, place):
        self.alive, self.asked = alive, []
        self.ends = np.array(place, float)-.1, np.array(place, float)+.1

    def seen(self, dot):
        self.asked.append(dot)
        return self


def scene(*places, alive=11):
    return SimpleNamespace(objects=[SimpleNamespace(mesh=Part(alive, p), material=SimpleNamespace(), transform=np.eye(3),
                                                    position=np.zeros(3)) for p in places])


class Camera:
    """Looks along y from the origin, with a lens that shows 1 m of width per metre of distance."""

    def matrix(self, aspect):
        return np.array([[2., 0, 0, 0], [0, 0, 2., 0], [0, 1., 0, -.1], [0, 1., 0, 0]])


class HairDetail(unittest.TestCase):
    def refinement(self, **env):
        with mock.patch.dict(os.environ, {"ASHEN_HAIR_COARSER": "", **env}):
            return surfaces.Refinement({}, 1000)

    def asked(self, refinement, made, finest=None):
        refinement.seen(made, Camera(), {}, *(() if finest is None else (finest,)))
        return [o.mesh.asked[-1] for o in made.objects]

    def test_one_dot_is_as_far_as_the_part_is(self):
        near, far = self.asked(self.refinement(), scene((0, 1.1, 0), (0, 4.1, 0)))
        self.assertAlmostEqual(near, .001)
        self.assertAlmostEqual(far, .004)

    def test_coarser_is_off_unless_asked_for_and_leaves_what_is_near(self):
        for alive in (11, 9):
            made = scene((0, 1.1, 0), (0, 1.6, 0), (0, 1.7, 0), (0, 4.1, 0), alive=alive)
            r = self.refinement(ASHEN_HAIR_COARSER="1.5,1.5")
            dots = self.asked(r, made)
            self.assertAlmostEqual(dots[0], .001)
            self.assertAlmostEqual(dots[1], .0015)          # where it starts it is still as usual
            self.assertGreater(dots[2], .0016-1e-9)
            self.assertAlmostEqual(dots[3], .006 if alive == 11 else .004)
        self.assertEqual(self.asked(self.refinement(), scene((0, 4.1, 0)))[0], self.asked(self.refinement(), scene((0, 4.1, 0)), {})[0])

    def test_coarser_grows_without_a_step(self):
        r = self.refinement(ASHEN_HAIR_COARSER="2,1")
        dots = [self.asked(r, scene((0, d+.1, 0)))[0] for d in np.linspace(.5, 3, 200)]
        self.assertTrue(all(b >= a for a, b in zip(dots, dots[1:])))
        self.assertLess(max(np.diff(dots)), .0001)
        self.assertAlmostEqual(dots[-1], .006)

    def test_wrong_settings_are_refused(self):
        for wrong in ("x", "0.5", "1.5,-1", "1.5,1,2"):
            with self.assertRaises(ValueError):
                self.refinement(ASHEN_HAIR_COARSER=wrong)

    def test_the_finest_of_a_shot_holds_for_every_frame_of_it(self):
        r = self.refinement()
        frames = [(scene((0, d, 0)), Camera()) for d in (4.1, 2.1, 3.1)]
        finest = r.finest(iter(frames))
        self.assertAlmostEqual(finest[0], .002)
        for d, got in ((4.1, .002), (2.1, .002), (1.1, .001)):       # nearer than looked at is still as fine as it needs
            self.assertAlmostEqual(self.asked(r, scene((0, d, 0)), finest)[0], got)

    def test_a_drawing_looks_through_the_shot_from_end_to_end(self):
        times = []

        def frame(t):
            times.append(t)
            return scene((0, 5.1-t, 0)), Camera()

        drawing = SimpleNamespace(shot=SimpleNamespace(frame=frame), refine=self.refinement())
        finest = Drawing.finest(drawing, 1., 4.)
        self.assertEqual(times[0], 1.)
        self.assertAlmostEqual(times[-1], 4., places=3)
        self.assertLess(max(np.diff(times)), .51)
        self.assertAlmostEqual(finest[0], .001, places=6)

    def test_a_shot_is_looked_through_even_where_the_camera_is_already_surveyed(self):
        # A helper is given the survey of the camera, and the first pose of a shot is made within the survey.
        drawing = SimpleNamespace(steady={}, refine=True, paths={1.: []}, finest=lambda lo, hi: {0: hi-lo})
        Drawing.survey(drawing, 2., 1., 4.)
        self.assertEqual(drawing.steady, {1.: {0: 3.}})


if __name__ == "__main__":
    unittest.main()
