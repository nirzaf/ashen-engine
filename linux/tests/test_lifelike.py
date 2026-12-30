"""Lifelike people: light that wanders through skin, hair that darkens inside and a sky that colors what it lights."""
from types import SimpleNamespace
import unittest

import numpy as np


def patch(alive, points, corners, normals=None, color=(.6, .35, .25), finish=(0, 0, -9)):
    """A piece of a sculpture straight from its triangles."""
    from studio.sculpt import Figure
    points = np.asarray(points, "f4")
    normals = np.tile(np.float32([0, 0, 1]), (len(points), 1)) if normals is None else np.asarray(normals, "f4")
    mesh = Figure(points, normals, np.tile(np.float32([*color, *finish]), (len(points), 1)), np.asarray(corners, "u4").ravel())
    mesh.alive = alive
    return mesh


def sheet(z, half=.1, n=24, up=1, **how):
    """A flat square that looks up or down."""
    x, y = np.meshgrid(*2*[np.linspace(-half, half, n)], indexing="ij")
    points = np.column_stack((x.ravel(), y.ravel(), np.full(n*n, z)))
    k = (np.arange(n-1)[:, None]*n+np.arange(n-1)).ravel()[:, None]
    corners = k + ([0, n, 1, 1, n, n+1] if up > 0 else [0, 1, n, 1, n+1, n])
    return patch(how.pop("alive", 9), points, corners, np.tile(np.float32([0, 0, up]), (n*n, 1)), **how)


def lock(count=6000, half=.03, low=0., high=.06, seed=1, wide=.00012):
    """Straight strands along x that fill a box."""
    rng = np.random.default_rng(seed)
    y, z = rng.uniform(-half, half, count), rng.uniform(low, high, count)
    x = np.linspace(-half, half, 5)
    line = np.stack(np.broadcast_arrays(x, y[:, None], z[:, None]), -1)
    side = np.float32([0, 1, 0])*wide/2
    points = np.stack((line+side, line-side), 2).reshape(-1, 3)
    at = (np.arange(count)[:, None]*10+np.arange(4)*2).reshape(-1, 1)
    mesh = patch(11, points, at + [0, 1, 2, 2, 1, 3], np.tile(np.float32([1, 0, 0]), (len(points), 1)))
    mesh.surface = np.array(mesh.surface)
    mesh.surface[:, 3:] = np.column_stack((np.tile(np.repeat(np.linspace(0, 1, 5), 2), count), np.tile([wide/2, -wide/2], 5*count), np.full(10*count, -11)))
    return mesh


class Openness(unittest.TestCase):
    def test_without_hair_everything_is_open(self):
        from ashen_core.openness import openness
        for share in openness([sheet(0), sheet(.02)]):
            np.testing.assert_array_equal(share, 1)

    def test_a_lock_is_darker_inside(self):
        from ashen_core.openness import openness
        hair = lock()
        share, = openness([hair])
        self.assertEqual(share.shape, (len(hair.positions),))
        self.assertTrue(((share >= 0) & (share <= 1)).all())
        away = np.minimum.reduce([.03-np.abs(hair.positions[:, 0]), .03-np.abs(hair.positions[:, 1]), .03-np.abs(hair.positions[:, 2]-.03)])
        self.assertLess(share[away > .02].mean(), .6*share[away < .004].mean())

    def test_hair_shades_the_skin_below_and_not_beside_it(self):
        from ashen_core.openness import openness
        skin = sheet(0, half=.15, n=60)
        share = openness([skin, lock(low=.004)])[0]
        across = np.abs(skin.positions[:, :2]).max(1)
        self.assertLess(share[across < .015].mean(), .6)
        self.assertGreater(share[across > .13].min(), .85)

    def test_fewer_and_wider_strands_shade_alike(self):
        from ashen_core.openness import openness
        skin = sheet(0)
        many, few = (openness([skin, lock(count=n, low=.004, wide=w)])[0] for n, w in ((8000, .0001), (2000, .0004)))
        np.testing.assert_allclose(few, many, atol=.06)

    def test_threads_do_not_change_it(self):
        from unittest import mock
        from contextlib import nullcontext
        from ashen_core import openness
        from studio import threads
        parts, seen = [lock(low=.004), sheet(0)], []
        for free in (0, 5):
            with mock.patch.object(threads, "held", lambda _: nullcontext(free)), mock.patch.object(openness, "batches", lambda n: threads.batches(n, 500)):
                seen.append(openness.openness(parts))
        for one, many in zip(*seen):
            np.testing.assert_array_equal(one, many)

    def test_a_sculpture_keeps_it_for_its_poses(self):
        from unittest import mock
        from ashen_core import openness
        item = lambda mesh, x: SimpleNamespace(mesh=mesh, transform=np.eye(3), position=np.array([x, 0., 0.]))
        skin, hair, other = sheet(0), lock(low=.004), sheet(0)
        scene = SimpleNamespace(objects=[item(skin, 0), item(hair, 0), item(other, 1)])
        openness.opened(scene)
        self.assertLess(skin.open[1].min(), .7)
        self.assertEqual(other.open[1].min(), 1)      # it stands elsewhere
        with mock.patch.object(openness, "openness", side_effect=AssertionError("counted again")):
            openness.opened(SimpleNamespace(objects=[item(SimpleNamespace(rest=m), x) for m, x in ((skin, .2), (hair, .2), (other, 3))]))


    def test_an_eye_knows_how_far_its_lids_are(self):
        from ashen_core.openness import lidded
        item = lambda mesh: SimpleNamespace(mesh=mesh, transform=np.eye(3), position=np.zeros(3))
        eye, lid = sheet(0, half=.01, alive=10, finish=(0, 0, -10)), sheet(.001, half=.01)
        lid.positions = np.array(lid.positions) + np.float32([.01, 0, 0])
        before = scene = SimpleNamespace(objects=[item(eye), item(lid)])
        far = lidded(scene).objects[0].mesh.open[1]
        self.assertIs(before.objects[0].mesh, eye)
        self.assertFalse(hasattr(eye, "open"))
        np.testing.assert_allclose(far[eye.positions[:, 0] > .0005], .001, atol=2e-4)
        np.testing.assert_allclose(far[eye.positions[:, 0] < -.005], .004, atol=1e-6)


class Pictures(unittest.TestCase):
    def shoot(self, parts, sun=(0, 0, 1), eye=(0, -.01, .8), power=2., ambient=0., sky=None, lens=10, **options):
        from ashen_core import Renderer
        from studio.direct import Stage
        stage = Stage(0, 1)
        stage.camera(eye, (0, 0, 0), lens)
        stage.light(sun, power=power, color=(1, 1, 1), ambient=ambient, fog=0, **({} if sky is None else dict(horizon=sky, zenith=sky)))
        for name, mesh in parts.items():
            stage.add(mesh, name=name)
        with Renderer(160, 160, 1024, 1, **{"subframes": 4, **options}) as renderer:
            return renderer.render(stage.scene, stage.view).astype(float)

    def middle(self, picture):
        return picture[70:90, 70:90].mean((0, 1))

    def slab(self, thick):
        return {"near": sheet(0), "far": sheet(-thick, up=-1)}

    def test_light_behind_glows_red_through_thin_places(self):
        ear, cheek = (self.middle(self.shoot(self.slab(d), sun=(.1, .1, -1), lifelike=True)) for d in (.0015, .02))
        self.assertGreater(ear[0], cheek[0]+40)
        self.assertGreater(ear[0], 2*ear[1])
        self.assertGreater(ear[0], self.middle(self.shoot(self.slab(.0015), sun=(.1, .1, -1)))[0]+40)

    def test_light_fades_evenly_where_a_round_place_turns_away(self):
        # A finger, the bridge of a nose and a forehead, with the sun from the side: nothing glows again behind the edge.
        for wide in (.008, .02, .07):
            with self.subTest(radius=wide):
                a, y = (v.ravel() for v in np.meshgrid(np.linspace(0, 2*np.pi, 193), np.linspace(-.1, .1, 9), indexing="ij"))
                k = (np.arange(192)[:, None]*9+np.arange(8)).ravel()[:, None]
                normals = np.column_stack((np.cos(a), 0*a, np.sin(a)))
                tube = patch(9, normals*wide+np.column_stack((0*a, y, 0*a)), k+[0, 1, 9, 1, 10, 9], normals)
                shown = min(1., wide/.07)
                row = self.shoot({"tube": tube}, sun=(1, 0, .15), eye=(0, -.01, .8*shown+wide), power=1.5, sky=[0, 0, 0], lifelike=True)[70:90].mean((0, 2))
                tube_ = np.flatnonzero(row > 0)
                row = row[tube_[0]+len(tube_)//10:]  # the very rim mirrors a little
                away = row[row.argmax()::-1]
                self.assertLess((away-np.minimum.accumulate(away)).max(), 15)

    def test_shadow_edges_on_skin_are_red(self):
        cover = sheet(.02, alive=12, finish=(0, 0, -12))
        cover.positions = np.array(cover.positions) + np.float32([.1, 0, 0])
        across = self.shoot({**self.slab(.03), "cover": cover}, sun=(.5, 0, 1), power=.6, lifelike=True)[60:100].mean(0)
        lit, edge = across[20:50].mean(0), across[64:79]
        ratio = lambda c: (c[..., 0]+1)/(c[..., 1]+1)
        self.assertGreater(ratio(edge).max(), 1.15*ratio(lit))

    def test_the_sky_colors_what_it_lights(self):
        red, blue = ([.9, .35, .2], [.2, .4, .9])
        for options in ({}, {"lighting": "gi", "gi_samples": 1}):
            with self.subTest(**options):
                a, b = (self.middle(self.shoot(self.slab(.02), power=0, ambient=.8, sky=sky, lifelike=True, **options)) for sky in (red, blue))
                self.assertGreater(a[0]/a[2], 1.5*b[0]/b[2])
        a, b = (self.middle(self.shoot(self.slab(.02), power=0, ambient=.8, sky=sky)) for sky in (red, blue))
        np.testing.assert_allclose(a, b, atol=1)

    def test_a_black_backdrop_does_not_blacken_people(self):
        dark, usual = (self.middle(self.shoot(self.slab(.02), power=0, ambient=.8, sky=[0, 0, 0], lifelike=on)).mean() for on in (True, False))
        self.assertGreater(dark, .75*usual)

    def test_less_sun_comes_through_more_hair(self):
        thin, thick = (self.middle(self.shoot({"hair": lock(count=n, high=h)}, sun=(.1, .1, -1), lifelike=True)).mean() for n, h in ((3000, .01), (18000, .06)))
        self.assertGreater(thin, 1.3*thick)

    def test_eyes_mirror_what_stands_before_them(self):
        # The board stands behind the camera, so nothing but the eye can show it.
        eye = sheet(0, alive=10)
        eye.surface = np.array(eye.surface)
        eye.surface[:, 3:] = np.column_stack((eye.positions[:, :2]*8, np.full(len(eye.positions), -10)))  # its middle is the pupil
        board = sheet(1.5, half=1.2, alive=0, up=-1, color=(.9, .02, .02), finish=(.6, 0, 0))
        dark = {"ambient": 1., "power": 0, "sky": [.02, .02, .02]}
        for options in ({}, {"lighting": "gi", "gi_samples": 1}):
            with self.subTest(**options):
                empty, full = (self.middle(self.shoot(parts, lifelike=True, exposure=3, **dark, **options)) for parts in ({"eye": eye}, {"eye": eye, "board": board}))
                self.assertGreater(full[0]-empty[0], 3*max(1, full[1]-empty[1]))
                self.assertGreater(full[0], empty[0]+5)

    def test_the_usual_look_stays_as_it_was(self):
        from ashen_core import Renderer
        parts = {**self.slab(.02), "hair": lock(low=.004)}
        first = self.shoot(parts, ambient=.4)
        self.shoot(parts, ambient=.4, lifelike=True)  # leaves its openness on the figures
        np.testing.assert_array_equal(self.shoot(parts, ambient=.4), first)
        with self.assertRaisesRegex(ValueError, "lifelike"):
            Renderer(16, 16, 64, 1, lifelike=1)

    def test_skin_that_faces_the_eye_has_no_holes(self):
        # Every normal points at the eye, and by the last bit some of them do so more than exactly.
        eye = np.array([.3, -.5, .8])
        skin = sheet(0, half=.1, n=60)
        way = eye-skin.positions
        skin.normals = (way/np.linalg.norm(way, axis=1, keepdims=True)).astype("f4")
        for lifelike in (False, True):
            with self.subTest(lifelike=lifelike):
                picture = self.shoot({"skin": skin}, eye=eye, lens=4, subframes=1, lifelike=lifelike).mean(2)
                self.assertGreater(picture.min(), .6*np.median(picture))

    def test_it_is_an_option_of_a_picture(self):
        from studio.opengl import OpenGLStudio
        here = OpenGLStudio()
        self.assertIn("lifelike", here.options)
        for asked, given in (({}, None), ({"lifelike": False}, None), ({"lifelike": True}, True)):
            plan, settings = here.resolve(asked, "preview", "draft", 64, 36, 1, 24)
            self.assertEqual(settings.get("lifelike"), given)
            self.assertEqual(plan.get("lifelike"), given)


if __name__ == "__main__":
    unittest.main()
