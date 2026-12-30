"""Linux titles and solid type through the same JSON and Python entry points as a shot."""
import unittest
from unittest.mock import patch

import numpy as np

from studio import letters


class FlatTitles(unittest.TestCase):
    def test_spaced_visual_order(self):
        from studio import type_mesh
        if type_mesh._bidi() is None:
            self.skipTest("Needs libfribidi0")

        def parts(text):
            return [piece for _, piece, _ in letters._parts(text, None, .12)]

        with patch.object(type_mesh, "instead", return_value=None):
            self.assertEqual(parts("אב12 XYZ"), list("XYZ 12בא"))
            self.assertEqual(parts("שָׁלוֹם"), ["ם", "וֹ", "ל", "שָׁ"])
            self.assertEqual(parts("سلام ١٢٣"), ["١", "٢", "٣", " ", "سلام"])
            self.assertEqual(parts("A\u2067אב\u2069"), list("Aבא"))
            self.assertEqual(parts("\u2067\u2069"), [])
            self.assertEqual(letters._parts("(אב)", None, .12)[0][1:], (")", "rtl"))

    def test_fallback_fonts_follow_line_direction(self):
        from studio import type_mesh
        if type_mesh._bidi() is None:
            self.skipTest("Needs libfribidi0")

        def choose(own, c):
            return "fallback" if c in "אב" else own

        with patch.object(type_mesh, "instead", choose), patch.object(letters, "instead", choose):
            runs = letters._parts("אב12", "main", 0)
            self.assertEqual(runs, [("main", "12", "ltr"), ("fallback", "אב", "rtl")])

    def test_fallback_preserves_explicit_direction_overrides(self):
        from studio import type_mesh
        if type_mesh._bidi() is None or not letters.features.check("raqm"):
            self.skipTest("Needs FriBidi and RAQM")
        font = "DejaVu Serif"
        primary = letters.fonts()[0].get(letters.plain(font))
        fallback = letters.fonts()[0].get(letters.plain("DejaVu Sans"))
        if not primary or not fallback or not all(letters.draws(fallback, c) for c in "אבג"):
            self.skipTest("Needs DejaVu Serif and Hebrew outlines in DejaVu Sans")

        def choose(own, c):
            return fallback if c in "אבג" else own

        def mask(text, spacing):
            return letters.cover(text, font, "center", spacing, 1.3, 42)[0]

        # The Hebrew letter changes fonts after the Latin override has ended.
        # The override must also survive when its own contents use a fallback.
        pairs = (("X \u202eABC\u202c Y א", "X CBA Y א"),
                 ("X \u202eA(12)B\u202c Y א", "X B(21)A Y א"),
                 ("X \u202dאבג\u202c Y", "X גבא Y"))
        with patch.object(type_mesh, "instead", choose), patch.object(letters, "instead", choose):
            for text, expected in pairs:
                for spacing in (0, .12):
                    with self.subTest(text=text, spacing=spacing):
                        np.testing.assert_array_equal(mask(text, spacing), mask(expected, spacing))

    def test_mixed_directions_without_a_font_of_its_own(self):
        from studio import type_mesh
        if type_mesh._bidi() is None or not letters.features.check("raqm"):
            self.skipTest("Needs FriBidi and RAQM")
        # Pillow's own font draws the Latin part on a computer without any other.
        with patch.object(type_mesh, "instead", return_value=None), patch.object(letters, "instead", return_value=None), \
                patch.object(letters, "face", return_value=None):
            for spacing in (0, .12):
                self.assertGreater(letters.cover("Shalom אב 12", letters.FONT, "center", spacing, 1.3, 42)[0].max(), .9)

    def test_spaced_arabic_word_keeps_its_joins(self):
        font = "DejaVu Sans"
        which = letters.fonts()[0].get(letters.plain(font))
        if not letters.features.check("raqm") or not which or not all(letters.draws(which, c) for c in "سلام"):
            self.skipTest("Needs Arabic outlines and RAQM")

        def mask(spacing):
            return letters.cover("سلام", font, "center", spacing, 1.3, 42)[0]

        np.testing.assert_array_equal(mask(.12), mask(0))


class SolidType(unittest.TestCase):
    def test_closed_bevel_with_counter(self):
        # Pillow carries this font even on a worker with no system fonts.
        with patch("studio.type_mesh.face", return_value=None):
            mesh = letters.solid("O", font="bundled", depth=.2, bevel=.025)
        self.assertFalse(mesh.positions.flags.writeable)
        np.testing.assert_allclose(np.ptp(mesh.positions[:, 1]), .2, atol=1e-6)
        np.testing.assert_allclose(np.linalg.norm(mesh.normals, axis=1), 1, atol=1e-5)
        self.assertTrue(np.any((mesh.normals[:, 1] < -.1) & (mesh.normals[:, 1] > -.99)))
        # Weld by position. Each edge must have exactly one opposite and the
        # Euler characteristic of an extruded O (a torus) must be zero.
        vertices, ids = np.unique(mesh.positions, axis=0, return_inverse=True)
        faces = ids.reshape(-1, 3)
        edges = np.stack((faces, np.roll(faces, -1, axis=1)), axis=2).reshape(-1, 2)
        forward = np.unique(edges, axis=0)
        self.assertEqual(len(forward), len(edges))
        np.testing.assert_array_equal(forward, np.unique(edges[:, ::-1], axis=0))
        self.assertEqual(len(vertices) - len(edges)//2 + len(faces), 0)

    def test_layout_and_pivots(self):
        from studio.direct import Stage
        stage = Stage(0, 1)
        a, b, c = stage.text("H H\nH", align="left", letters=True, spacing=.15, bevel=0)
        self.assertEqual([o.letter for o in (a, b, c)], ["H", "H", "H"])
        self.assertGreater(b.position[0] - a.position[0], 1)
        self.assertLess(c.position[2], a.position[2] - 1)
        self.assertAlmostEqual(a.position[0], c.position[0])
        np.testing.assert_allclose(a.mesh.positions.max(0) + a.mesh.positions.min(0), 0, atol=1e-5)
        left = letters.solid("H", align="left")
        right = letters.solid("H", align="right")
        self.assertGreater(left.positions[:, 0].mean(), 0)
        self.assertLess(right.positions[:, 0].mean(), 0)
        self.assertIs(left, letters.solid("H", align="left"))
        self.assertEqual(letters.singles("   "), [])
        with self.assertRaisesRegex(ValueError, "bevel"):
            letters.solid("H", depth=.1, bevel=.2)

    def test_changing_digits_reuse_meshes_with_independent_pivots(self):
        from studio import type_mesh
        type_mesh.build.cache_clear()
        type_mesh._letter.cache_clear()
        with patch("studio.type_mesh.face", return_value=None), \
             patch.object(type_mesh, "_extrude", wraps=type_mesh._extrude) as extrude:
            # The same digit shifts when the line is realigned or the timer ticks.
            first = letters.singles("00", font="bundled", spacing=.04, depth=.17)
            second = letters.singles("01", font="bundled", align="left", depth=.17)
            self.assertEqual(extrude.call_count, 2)
            self.assertIs(first[0][0], first[1][0])
            self.assertIs(first[0][0], second[0][0])
            self.assertIsNot(first[0][0], second[1][0])
            self.assertLess(first[0][1][0], second[0][1][0])
            first[0][1][:] = 42
            repeat = letters.singles("00", font="bundled", spacing=.04, depth=.17)
            self.assertLess(repeat[0][1][0], 0)
            for settings in ({"depth": .23}, {"depth": .17, "bevel": 0}):
                other = letters.singles("0", font="bundled", **settings)
                self.assertIsNot(first[0][0], other[0][0])

    def test_script_boundaries_with_one_font(self):
        from studio.type_mesh import _runs
        # Exercise Unicode itemization even on systems with no installed fonts.
        with patch("studio.type_mesh.instead", return_value=None):
            runs = list(_runs("A\u0301 ກຳ אב", None))
        self.assertEqual(runs, [(0, None, "A\u0301 "), (3, None, "ກຳ "), (6, None, "אב")])

    def test_animated_lao_syllable_and_hebrew_order(self):
        from studio.direct import Stage
        font = "DejaVu Sans"
        which = letters.fonts()[0].get(letters.plain(font))
        if not which or not all(letters.draws(which, c) for c in "ກຳאב"):
            self.skipTest("Needs a font with both Lao and Hebrew outlines")
        stage = Stage(0, 1)
        latin, lao = stage.text("A ກຳ", font=font, spacing=.2, letters=True)
        self.assertLess(latin.position[0], lao.position[0])
        self.assertIs(lao.mesh, letters.singles("ກຳ", font=font, spacing=.2)[0][0])
        aleph, bet = stage.text("אב", font=font, letters=True)
        self.assertGreater(aleph.position[0], bet.position[0])
        self.assertIs(aleph.mesh, letters.singles("א", font=font)[0][0])
        self.assertIs(bet.mesh, letters.singles("ב", font=font)[0][0])

    def test_direction_without_fribidi(self):
        from studio import type_mesh
        with patch.object(type_mesh, "_bidi", return_value=None), patch.object(type_mesh, "instead", return_value=None):
            for text in ("ABC 12", "אב"):
                self.assertEqual(list(type_mesh._visual_runs(text, None)), [(0, None, text, None)])
            with self.assertRaisesRegex(ValueError, "FriBidi"):
                list(type_mesh._visual_runs("אב12", None))

    def test_mixed_direction_pivots(self):
        from studio import type_mesh
        if type_mesh._bidi() is None:
            self.skipTest("Needs libfribidi0")
        # Check placement without depending on installed Hebrew fonts.
        with patch.object(type_mesh, "instead", return_value=None):
            def order(words):
                runs = type_mesh._visual_runs(words, None)
                return [i for start, _, chars, direction in runs
                        for i in (range(start+len(chars)-1, start-1, -1) if direction == "rtl"
                                  else range(start, start+len(chars)))]
            self.assertEqual(order("אב12 XYZ"), [5,6,7,4,2,3,1,0])
            self.assertEqual(order("A אב12 B"), [0,1,4,5,3,2,6,7])
            self.assertEqual(order("אב 12.5"), [3,4,5,6,2,1,0])
            self.assertEqual(order("سلام ١٢٣"), [5,6,7,4,3,2,1,0])
            self.assertEqual(order("A (אב) 12"), [0,1,2,4,3,5,6,7,8])
        with patch.object(type_mesh, "instead", side_effect=lambda _, c: c):
            self.assertEqual(order("אב12 XYZ"), [5,6,7,4,2,3,1,0])

        font = "DejaVu Sans"
        which = letters.fonts()[0].get(letters.plain(font))
        if which and all(letters.draws(which, c) for c in "אב"):
            items = letters.singles("אב12 XYZ", font=font, spacing=.05)
            self.assertEqual(np.argsort([p[0] for _, p, _ in items]).tolist(), [4,5,6,2,3,1,0])
            for (mesh, _, own), char in zip(items, "אב12XYZ"):
                self.assertEqual(own, char)
                self.assertIs(mesh, letters.singles(char, font=font, spacing=.05)[0][0])

            def pivots(text):
                return [p for _, p, _ in letters.singles(text, font=font, spacing=.15)]
            np.testing.assert_allclose(pivots("A \u2067אב12\u2069 B"), pivots("A אב12 B"))

    def test_json_text_draws(self):
        from ashen_core import Renderer
        from studio.scene import Shot
        shot = Shot(dict(version="1", duration=1,
                         camera=dict(eye=[0,-3,.5], target=[0,0,.5], fov=40),
                         materials={"red": dict(color="#ff1800", emission=1)},
                         objects={"word": dict(shape="text", text="OH", material="red")}))
        with Renderer(128, 80, 128, 1) as renderer:
            frame = renderer.render(*shot.frame(0)).astype(int)
        self.assertGreater(np.count_nonzero(frame[:, :, 0] - frame[:, :, 1] > 80), 150)
