"""Panels: soft boxes and black flags that only shiny things see."""
import unittest

import numpy as np


def ball(light, mode="gi", **look):
    from ashen_core import Renderer
    from studio.direct import Stage
    stage = Stage(0, 1)
    stage.camera((0, -4, 0), (0, 0, 0), 30)
    stage.light((0, -1, 1), power=1, ambient=.5, fog=0, horizon=(.5, .5, .5), zenith=(.5, .5, .5), **light)
    stage.add("sphere", "#ffffff", (0, 0, 0), .8, **look)
    with Renderer(160, 160, 256, 1, lighting=mode, gi_samples=1, subframes=2, bloom=0) as renderer:
        return renderer.render(stage.scene, stage.view).astype(int)[..., :3]


STEEL = dict(roughness=.1, metallic=1)
# On a ball seen from the front, a mirror halfway between middle and edge looks 60 degrees away from the camera.
LEFT = dict(toward=(-.866, -.5, 0), size=(40, 40), color="#ff0000", power=4)
LEFT_SPOT, RIGHT_SPOT, LOW_SPOT = (slice(74, 86), slice(44, 54)), (slice(74, 86), slice(106, 116)), (slice(106, 116), slice(74, 86))


class Panels(unittest.TestCase):
    def test_metal_shows_a_panel_where_it_stands(self):
        for mode in ("raster", "reflections", "gi"):
            with self.subTest(mode=mode):
                a, b = ball({}, mode, **STEEL), ball({"panels": [LEFT]}, mode, **STEEL)
                red = lambda picture, at: picture[at][..., 0].mean() - picture[at][..., 2].mean()
                self.assertGreater(red(b, LEFT_SPOT), red(a, LEFT_SPOT)+100)
                self.assertLess(abs(red(b, RIGHT_SPOT)-red(a, RIGHT_SPOT)), 12)
                np.testing.assert_array_equal(b[:12], a[:12])  # nobody sees the panel itself

    def test_panels_stand_below_too_and_a_later_one_covers(self):
        low = dict(toward=(0, -.5, -.866), size=(60, 60), color="#00ff00", power=4)
        flag = {**low, "power": 0}
        lit, dark = (ball({"panels": p}, **STEEL)[LOW_SPOT].mean((0, 1)) for p in ([low], [low, flag]))
        self.assertGreater(lit[1], lit[0]+100)
        self.assertLess(dark.max(), 40)

    def test_paint_shines_a_little_and_matte_things_stay(self):
        change = lambda **look: np.abs(ball({"panels": [{**LEFT, "power": 20}]}, **look)-ball({"panels": [{**LEFT, "power": 0}]}, **look))[LEFT_SPOT].mean()
        self.assertGreater(change(roughness=.1), 5)
        self.assertLess(change(roughness=1.), .3*change(roughness=.1))

    def test_a_floor_with_a_mirrored_view_gets_no_second_sky(self):
        from ashen_core import Renderer
        from studio.direct import Stage
        for mode in ("raster", "gi"):
            for reflection in (0, 1):
                with self.subTest(mode=mode, reflection=reflection):
                    seen = []
                    for power in (0, 20):
                        stage = Stage(0, 1)
                        stage.camera((0, -4, 1.5), (0, 0, 0), 30)
                        stage.light(power=0, ambient=.5, fog=0, panels=[dict(toward=(0, 1, .4), size=(60, 40), power=power)])
                        stage.scene.reflection_z = 0.
                        stage.add("box", "#000000", (0, 0, -.1), (8, 8, .1), roughness=.2, reflection=reflection)
                        with Renderer(160, 160, 256, 1, lighting=mode, gi_samples=1, subframes=2, bloom=0) as renderer:
                            seen.append(renderer.render(stage.scene, stage.view)[70:90, 70:90].astype(int).mean())
                    change = abs(seen[1]-seen[0])
                    self.assertLess(change, 2) if reflection else self.assertGreater(change, 10)

    def test_skin_and_eyes_mirror_panels(self):
        from ashen_core import Renderer
        from studio.direct import Stage
        from test_lifelike import sheet
        eye = sheet(0, alive=10)
        eye.surface = np.array(eye.surface)
        eye.surface[:, 3:] = np.column_stack((eye.positions[:, :2]*8, np.full(len(eye.positions), -10)))
        for name, mesh in (("skin", sheet(0)), ("eye", eye)):
            for lifelike in (False, True):
                with self.subTest(name, lifelike=lifelike):
                    seen = []
                    for power in (0, 30):
                        stage = Stage(0, 1)
                        stage.camera((0, -.01, .8), (0, 0, 0), 10)
                        stage.light(power=0, ambient=.3, fog=0, panels=[dict(toward=(0, 0, 1), size=(30, 30), power=power)])
                        stage.add(mesh, name=name)
                        with Renderer(160, 160, 256, 1, lighting="gi", gi_samples=1, subframes=4, bloom=0, exposure=0, **({"lifelike": True} if lifelike else {})) as renderer:
                            seen.append(renderer.render(stage.scene, stage.view)[70:90, 70:90].mean())
                    self.assertGreater(seen[1], seen[0]+15)

    def test_taking_the_panels_away_leaves_no_trace(self):
        from ashen_core import Renderer
        from studio.direct import Stage
        shots = []
        for panels in (None, [LEFT], None):
            stage = Stage(0, 1)
            stage.camera((0, -4, 0), (0, 0, 0), 30)
            stage.light(power=1, ambient=.5, fog=0, panels=panels)
            stage.add("sphere", "#ffffff", (0, 0, 0), .8, **STEEL)
            shots.append(stage)
        with Renderer(160, 160, 256, 1, lighting="gi", gi_samples=1, subframes=2) as renderer:
            a, b, c = (renderer.render(s.scene, s.view) for s in shots)
        self.assertGreater(np.abs(a.astype(int)-b).max(), 50)
        np.testing.assert_array_equal(a, c)

    def test_a_scene_file_takes_panels(self):
        from studio.schema import LIGHT, Problem, validate
        validate([{"toward": [0, -1, 1], "size": [40, 30]}], LIGHT["panels"], "light.panels")
        for wrong in ({"toward": [0, -1, 1]}, {"toward": [0, -1, 1], "size": [0, 30]}, {"toward": [0, -1, 1], "size": [40, 30], "glow": 1}):
            with self.assertRaises(Problem):
                validate([wrong], LIGHT["panels"], "light.panels")
        with self.assertRaisesRegex(ValueError, "way"):
            ball({"panels": [{**LEFT, "toward": (0, 0, 0)}]})


if __name__ == "__main__":
    unittest.main()
