"""Optional looks for lifelike pictures: the down of a face and a softer pixel filter."""
import contextlib
import io
import os
import tempfile
import unittest
from unittest import mock

import numpy as np

from test_lifelike import Pictures, lock, patch

NONE = {name: "" for name in ("ASHEN_PEACH_FUZZ", "ASHEN_SOFT_FILTER")}


def asking(**values):
    return mock.patch.dict(os.environ, {**NONE, **{name: str(value) for name, value in values.items()}})


def tube(radius=.03):
    a, y = (v.ravel() for v in np.meshgrid(np.linspace(0, 2*np.pi, 193), np.linspace(-.1, .1, 9), indexing="ij"))
    k = (np.arange(192)[:, None]*9+np.arange(8)).ravel()[:, None]
    normals = np.column_stack((np.cos(a), 0*a, np.sin(a)))
    return patch(9, normals*radius+np.column_stack((0*a, y, 0*a)), k+[0, 1, 9, 1, 10, 9], normals)


class Asked(unittest.TestCase):
    def test_nothing_is_asked_for_by_default(self):
        from studio.lifelooks import looks
        with asking():
            self.assertEqual(looks(), {})
        with asking(ASHEN_PEACH_FUZZ=0, ASHEN_SOFT_FILTER=0):
            self.assertEqual(looks(), {})

    def test_a_wrong_number_is_left_off_and_said_once(self):
        from studio import lifelooks
        for name, value in (("ASHEN_PEACH_FUZZ", 3), ("ASHEN_SOFT_FILTER", -1), ("ASHEN_SOFT_FILTER", .2), ("ASHEN_SOFT_FILTER", "soft"), ("ASHEN_PEACH_FUZZ", "nan")):
            said = io.StringIO()
            with self.subTest(name=name, value=value), asking(**{name: value}), contextlib.redirect_stderr(said), mock.patch.object(lifelooks, "told", set()):
                self.assertEqual(lifelooks.looks(), {})
                self.assertEqual(lifelooks.looks(), {})
                self.assertEqual(said.getvalue().count(name), 1)

    def offsets(self, subframes, asked, lifelike=True):
        from ashen_core import Renderer
        with asking(**asked), Renderer(16, 16, 64, 1, subframes=subframes, lifelike=lifelike) as renderer:
            return renderer._offsets.copy(), renderer.device.get("looks")

    def test_the_soft_filter_throws_the_same_points_into_a_bell(self):
        square, bell = (self.offsets(48, asked)[0] for asked in ({}, {"ASHEN_SOFT_FILTER": .4}))
        self.assertLessEqual(np.abs(square).max(), .5)
        self.assertEqual(bell.shape, square.shape)
        np.testing.assert_allclose(bell.mean(0), 0, atol=1e-12)
        np.testing.assert_allclose(bell.std(0), .4*.9, atol=.05)    # a bell cut at 2.5 sigma is a little narrower
        self.assertLess(np.linalg.norm(bell, axis=1).max(), 2.7*.4)

    def test_the_soft_filter_widens_the_four_looks_of_film(self):
        square, soft = (self.offsets(4, asked) for asked in ({}, {"ASHEN_SOFT_FILTER": .5}))
        self.assertIsNone(square[1])
        self.assertEqual(soft[1], {"ASHEN_SOFT_FILTER": .5})
        np.testing.assert_allclose(soft[0].mean(0), 0, atol=1e-12)
        np.testing.assert_allclose(np.sqrt((soft[0]**2).mean()), .9*.5)
        np.testing.assert_allclose(soft[0]/np.abs(soft[0]).max(), square[0]/np.abs(square[0]).max())    # the same turned square

    def test_one_look_has_nothing_to_filter_and_other_pictures_stay(self):
        for subframes, lifelike in ((1, True), (4, False), (48, False)):
            with self.subTest(subframes=subframes, lifelike=lifelike):
                usual, asked = (self.offsets(subframes, values, lifelike) for values in ({}, {"ASHEN_SOFT_FILTER": .5}))
                np.testing.assert_array_equal(usual[0], asked[0])
                self.assertIsNone(asked[1])


class Told(unittest.TestCase):
    """A film knows which looks it was drawn with."""
    scene = {"version": "1", "duration": 1, "materials": {"m": {"color": "#bb7744"}}, "camera": {"eye": [0, -3, 1], "target": [0, 0, 1]},
             "objects": {"a": {"shape": "sphere", "material": "m"}}}

    def doc(self, lifelike):
        return {"shots": [{"name": "a", "scene": self.scene, **({"look": {"lifelike": True}} if lifelike else {})}], "sound": False}

    def seen(self, folder, lifelike, **asked):
        from studio import film, render
        from studio.scene import Shot
        with asking(**asked):
            one = film.Film(film.Path(folder), False, True, self.doc(lifelike))
            plan = render.planned(Shot(self.scene), "render", {"lifelike": True} if lifelike else {}, "draft", (640, 360), 60, 60)[0]
            return film.plan_key(one), [p.key for p in one.timeline], plan.get("looks_asked")

    def test_a_film_is_drawn_again_and_a_receipt_says_so(self):
        with tempfile.TemporaryDirectory() as folder:
            off, on, other = (self.seen(folder, True, **asked) for asked in ({}, {"ASHEN_PEACH_FUZZ": .03}, {"ASHEN_PEACH_FUZZ": .05}))
        self.assertIsNone(off[2])
        self.assertEqual(on[2], {"ASHEN_PEACH_FUZZ": .03})
        self.assertEqual(len({off[0], on[0], other[0]}), 3)
        self.assertFalse(set(off[1]) & set(on[1]) | set(on[1]) & set(other[1]))

    def test_a_film_without_lifelike_shots_is_not_drawn_again(self):
        with tempfile.TemporaryDirectory() as folder:
            off, on = (self.seen(folder, False, **asked) for asked in ({}, {"ASHEN_PEACH_FUZZ": .03}))
        self.assertEqual(off, on)

    def test_a_film_that_was_drawn_with_one_can_be_pointed_at_without(self):
        from studio import closer, film
        for value in (.03, 0):
            with self.subTest(value=value), tempfile.TemporaryDirectory() as folder:
                folder = film.Path(folder).resolve(); (folder/"pieces").mkdir()
                doc = self.doc(True); (folder/"film.json").write_text(film.json.dumps(doc))
                with asking(ASHEN_PEACH_FUZZ=value):
                    drawn = film.Film(folder, False, True, doc)
                    note = {"movie": "draft.mp4", "film": film.plan_key(drawn), **({"looks_asked": drawn.lit()} if drawn.lit() else {})}
                (folder/"pieces"/"draft.json").write_text(film.json.dumps(note))
                with asking(), mock.patch.object(film.Piece, "good", lambda *_: True):
                    self.assertEqual(closer.source(folder, folder/"draft.mp4", .5, point={})[0], "a")


def blades():
    """Six narrow bright blades, each edge at its own slant."""
    points, corners = [], []
    for k, angle in enumerate(np.radians((3, 11, 23, 37, 52, 71))):
        along = np.array([np.cos(angle), np.sin(angle), 0.])
        across = np.array([-along[1], along[0], 0.])
        base = np.array([-.055, -.06+.017*k, 0.])
        points += [base-across*.003, base+along*.07-across*.0004, base+along*.07+across*.0004, base+across*.003]
        corners += [4*k, 4*k+1, 4*k+2, 4*k, 4*k+2, 4*k+3]
    return patch(0, np.array(points), corners, color=(.8, .8, .8), finish=(0, 0, 0))


def roughness(picture):
    """How much the picture bends from one dot to the next: stairs along an edge add to it, a smooth slope does not."""
    p = picture @ [.3, .59, .11]
    bend = np.abs(4*p[1:-1, 1:-1]-p[:-2, 1:-1]-p[2:, 1:-1]-p[1:-1, :-2]-p[1:-1, 2:])
    return bend[bend > 2].sum()


class Looks(Pictures):
    """Every test of the usual lifelike look is not run again here."""

    def test_no_width_that_is_allowed_makes_edges_rougher(self):
        from studio.lifelooks import LOOKS
        how = dict(sun=(0, 0, 1), eye=(0, 0, .8), power=1.5, sky=[0, 0, 0])
        low, high = LOOKS["ASHEN_SOFT_FILTER"]
        for subframes in (4, 8, 48):
            usual = roughness(self.looked({"blades": blades()}, {}, subframes=subframes, **how))
            for wide in (low, .5, .7, high):
                with self.subTest(subframes=subframes, wide=wide):
                    soft = self.looked({"blades": blades()}, {"ASHEN_SOFT_FILTER": wide}, subframes=subframes, **how)
                    self.assertLess(roughness(soft), usual)

    def looked(self, parts, asked, **how):
        with asking(**asked):
            return self.shoot(parts, lifelike=True, **how)

    def device(self, parts, asked, **options):
        from ashen_core import Renderer
        from studio.direct import Stage
        stage = Stage(0, 1)
        stage.camera((0, -.01, .8), (0, 0, 0), 10)
        stage.light((.3, .2, -1), power=2., color=(1, 1, 1), ambient=.5, fog=0)
        for name, mesh in parts.items():
            stage.add(mesh, name=name)
        with asking(**asked), Renderer(64, 64, 256, 1, subframes=4, lifelike=True, **options) as renderer:
            renderer.render(stage.scene, stage.view)
            return renderer.device.get("looks")

    def test_the_down_is_reported_only_where_skin_takes_it(self):
        asked = {"ASHEN_PEACH_FUZZ": .03}
        other = tube()
        other.alive = 0                                     # as a generated person of a crowd, or a thing
        self.assertIsNone(self.device({"other": other}, asked))
        self.assertIsNone(self.device({"hair": lock(low=.031, high=.05)}, asked))
        self.assertEqual(self.device({"tube": tube()}, asked), asked)

    def test_pictures_that_are_not_lifelike_stay_the_same_to_the_last_bit(self):
        parts = {"tube": tube(), "hair": lock(low=.031, high=.05)}
        how = dict(sun=(.3, .2, -1), ambient=.5, eye=(0, -.01, .8))
        with asking():
            usual = self.shoot(parts, **how)
        with asking(ASHEN_PEACH_FUZZ=.05, ASHEN_SOFT_FILTER=.5):
            np.testing.assert_array_equal(self.shoot(parts, **how), usual)

    def test_the_soft_filter_shows_in_film(self):
        parts = {"hair": lock(low=.031, high=.05)}
        how = dict(sun=(.3, .2, -1), ambient=.5, eye=(0, -.01, .8))
        usual, soft = (self.looked(parts, asked, **how) for asked in ({}, {"ASHEN_SOFT_FILTER": .6}))
        self.assertGreater(np.abs(soft-usual).max(), 8)

    def test_a_wrong_number_does_not_stop_the_picture(self):
        parts = {"hair": lock(low=.031, high=.05)}
        with contextlib.redirect_stderr(io.StringIO()):
            np.testing.assert_array_equal(self.looked(parts, {"ASHEN_PEACH_FUZZ": "soft", "ASHEN_SOFT_FILTER": 9}), self.looked(parts, {}))

    def test_without_them_the_picture_is_the_same_to_the_last_bit(self):
        parts = {"tube": tube(), "hair": lock(low=.031, high=.05)}
        how = dict(sun=(.3, .2, -1), ambient=.5, eye=(0, -.01, .8))
        np.testing.assert_array_equal(self.looked(parts, {"ASHEN_PEACH_FUZZ": 0}, **how), self.looked(parts, {}, **how))

    def test_down_lights_the_rim_against_the_sun_and_hardly_anything_with_it(self):
        parts = {"tube": tube()}
        for sun, least, most in (((.5, .2, -1), 5, 255), ((0, 0, 1), -1, 3)):
            with self.subTest(sun=sun):
                how = dict(sun=sun, power=3., eye=(0, -.001, .5), sky=[0, 0, 0])
                usual, fuzzy = (self.looked(parts, asked, **how) for asked in ({}, {"ASHEN_PEACH_FUZZ": .03}))
                more = (fuzzy-usual)[70:90].mean((0, 2))
                self.assertGreaterEqual(more.min(), -1)          # it only adds
                if least > 0:
                    self.assertGreater(more.max(), least)
                self.assertLess(more[75:85].max(), most)         # the middle of what faces the eye


for name in [name for name in vars(Pictures) if name.startswith("test_")]:
    setattr(Looks, name, None)
del Pictures


if __name__ == "__main__":
    unittest.main()
