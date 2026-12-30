"""One picture becomes a figure that walks on Linux, with nothing but this computer's processor and its OpenGL."""
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw


def doll():
    """Somebody in blue with a red cap who holds the arms out, on a plain backdrop."""
    im = Image.new("RGB", (200, 230), (225, 222, 210))
    d = ImageDraw.Draw(im)
    for (a, b), wide in ((((100, 85), (55, 112)), 17), (((100, 85), (145, 112)), 17), (((90, 150), (85, 202)), 20), (((110, 150), (115, 202)), 20)):
        d.line([a, b], (40, 70, 160), wide)
        d.ellipse([b[0]-wide/2, b[1]-wide/2, b[0]+wide/2, b[1]+wide/2], (60, 40, 30))
    d.rounded_rectangle([77, 70, 123, 160], 15, (40, 70, 160))
    d.ellipse([77, 22, 123, 75], (230, 180, 150))
    d.pieslice([76, 20, 124, 70], 180, 360, (200, 30, 30))
    return im


JOINTS = {"body": [[100, 150], [100, 115], [100, 82]], "head": [[100, 72], [100, 47]],
          "right_arm": [[85, 89], [69, 104], [56, 112]], "left_arm": [[115, 89], [131, 104], [144, 112]],
          "right_leg": [[90, 152], [87, 180], [85, 202]], "left_leg": [[110, 152], [112, 180], [115, 202]]}


def blue(im):
    """Where the blue of the doll's clothes is."""
    shown = np.asarray(im.convert("RGB")).astype(int)
    return shown[..., 2]-shown[..., 0] > 60


class FiguresFromAPicture(unittest.TestCase):
    def setUp(self):
        from studio import agent, bring, figures, places, render
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        for module, name, value in ((render, "TAKES", self.folder/"takes"), (agent, "TAKES", self.folder/"takes"),
                                    (agent, "STORE", self.folder/"scenes"), (bring, "STORE", self.folder/"built"),
                                    (figures, "HOME", self.folder/"figures"), (places, "HOME", self.folder/"places")):
            change = patch.object(module, name, value)
            change.start()
            self.addCleanup(change.stop)
        (self.folder/"takes").mkdir()

    def picture(self, name, im):
        im.save(self.folder/name)
        return self.folder/name

    def reading(self, *without):
        return {"kind": "person", "height": 1.7, "parts": {name: {"points": points} for name, points in JOINTS.items() if name not in without}}

    def bring(self, what, way="cli", **more):
        from studio import agent
        from studio.opengl import OpenGLStudio
        return agent.run("bring", {"picture": str(what), **more}, backend=OpenGLStudio(), local=way == "cli", way=way)

    def kept(self):
        """What somebody would find there. The hidden locks do not count."""
        return sorted(str(p.relative_to(self.folder)) for home in ("figures", "places") for p in (self.folder/home).glob("[!.]*"))

    def test_from_a_picture_to_a_figure_that_walks(self):
        from studio import agent, figures
        from studio.opengl import OpenGLStudio
        with patch.object(figures, "draft", return_value=self.reading("left_arm")):       # finding the joints has its own test
            first = self.bring(self.picture("My Doll.png", doll()))
        self.assertEqual((first["figure"], first["ready"], first["kind"]), ("my-doll", False, "person"))
        self.assertTrue(Path(first["look"]).is_file())
        # From here on a client goes on with the name alone.
        less = self.bring("my-doll", "mcp")
        self.assertIn("2 of 3", less["step"])
        self.assertEqual(less["next"]["tool"], "ashen_bring")
        last = self.bring("my-doll", "mcp", set={"left_arm": JOINTS["left_arm"]})
        self.assertTrue(last["ready"], last["do"])
        self.assertGreater(last["match"], .85)
        self.assertLessEqual({"walk", "wave"}, set(last["can"]))
        with Image.open(last["look"]) as im:
            sides = blue(im)[:720, -1280:]
        self.assertGreater(min(sides[:, k:k+320].sum() for k in range(0, 1280, 320)), 1000)      # from the front, turned, beside and behind
        scene = agent.load(last["scene"])
        scene["objects"]["figure_0"].update(do=[{"move": "walk"}], rotation=[0, 0, 90], life=0)
        across = []
        for at in (0, .5):
            take = agent.run("preview", {"scene": scene, "at": at, "size": "160x160", "quality": "standard"}, backend=OpenGLStudio())
            with Image.open(take["file"]) as im:
                across.append(np.flatnonzero(blue(im).any(0)).mean())
        self.assertGreater(across[1]-across[0], 5)

    def test_the_joints_are_found_without_a_mac_or_a_model(self):
        from studio import figures
        found = figures.draft(np.asarray(doll().convert("RGBA"), float)/255, None)
        self.assertEqual(found["kind"], "person")
        parts = {name: np.array(q["points"], float) for name, q in found["parts"].items()}
        for name, near in (("head", (100, 47)), ("right_arm", (56, 112)), ("left_arm", (144, 112)), ("right_leg", (85, 202)), ("left_leg", (115, 202))):
            with self.subTest(name):
                self.assertLess(np.hypot(*(parts[name]-near).T).min(), 14)

    def test_a_plain_backdrop_shows_all_of_the_figure_and_no_more(self):
        """The head has other colours than the body, and the backdrop shows between the legs. A shadow on the floor is no limb."""
        from studio import figures
        im = Image.new("RGB", (200, 230), (225, 222, 210))
        ImageDraw.Draw(im).ellipse([60, 198, 180, 216], fill=(170, 168, 159))
        shaded = np.asarray(Image.composite(doll(), im, Image.fromarray((np.abs(np.asarray(doll(), int)-(225, 222, 210)).sum(2) > 9).astype("u1")*255)).convert("RGBA"), float)/255
        figure = np.abs(np.asarray(doll(), int)-(225, 222, 210)).sum(2) > 60
        _, mask = figures.measure(self.reading(), shaded)
        mask = mask > .5
        self.assertGreater((mask & figure).sum()/figure.sum(), .99)
        self.assertGreater(mask[24:70, 80:120][figure[24:70, 80:120]].mean(), .99)
        self.assertFalse(mask[180:195, 99:102].any())
        self.assertFalse(mask[206, 150:178].any())

    def test_a_mac_reads_a_picture_as_before(self):
        from studio import figures
        rgba = np.asarray(doll().convert("RGBA"), float)/255
        here = figures.measure(self.reading(), rgba)[1]
        with patch.object(figures, "HERE", False), patch.object(figures, "unlike", side_effect=AssertionError("asked")), patch.object(figures, "trimmed", lambda mask, clear, parts: self.assertIsNone(clear) or mask):
            there = figures.measure(self.reading(), rgba)[1]
        self.assertGreater((np.abs(here-there) > .5).sum(), 100)

    def test_a_busy_backdrop_is_not_taken_for_a_plain_one(self):
        from studio import figures
        busy = np.random.default_rng(0).random((60, 50, 3))
        self.assertIsNone(figures.unlike(busy, figures.rim_of(60, 50)))

    def test_clothes_in_the_colour_of_the_backdrop_stay_on(self):
        from studio import figures
        mask, bare = np.zeros((90, 60)), np.zeros((90, 60), bool)
        mask[10:80, 20:40], bare[:, :] = 1, True
        parts = {"body": {"points": [[30, 20, 10], [30, 70, 10]]}}
        kept = figures.trimmed(mask, (np.zeros_like(bare), bare, bare, np.zeros_like(bare)), parts)
        self.assertGreater(kept[20:70, 24:36].min(), .9)

    def test_a_picture_that_cannot_be_read_says_why_and_leaves_nothing(self):
        from studio import figures
        from studio.schema import Problem
        dot = Image.new("RGB", (300, 400), "white")
        ImageDraw.Draw(dot).ellipse([140, 190, 165, 215], fill="black")
        (self.folder/"words.png").write_text("no picture")
        for what, words in ((self.picture("blank.png", Image.new("RGB", (300, 400), "white")), "Nothing stands out"),
                            (self.picture("clear.png", Image.new("RGBA", (300, 400))), "Nothing stands out"),
                            (self.picture("tiny.png", Image.new("RGB", (40, 50), "white")), "too small to read"),
                            (self.picture("dot.png", dot), "only 2[0-9] pixels tall.*600"),
                            (self.folder/"words.png", "not a picture Ashen can read. Use PNG, JPEG or WebP"),
                            (self.folder/"none.png", "No picture at")):
            with self.subTest(what.name), self.assertRaisesRegex(Problem, words):
                self.bring(what, kind="person")
        with patch.object(figures, "draft", return_value=self.reading()), patch.object(figures, "cut_out", side_effect=ValueError("The circles cover all")), \
                self.assertRaisesRegex(Problem, "cannot tell the figure from its background"):
            self.bring(self.picture("doll.png", doll()))
        self.assertEqual(self.kept(), [])

    def test_several_sides_still_need_a_mac(self):
        from studio.schema import Problem
        sides = self.folder/"anna"
        sides.mkdir()
        doll().save(sides/"front-0.png")
        with patch("studio.figures.sys", SimpleNamespace(platform="linux")), self.assertRaisesRegex(Problem, "several pictures needs a Mac.*one picture at a time"):
            self.bring(sides)
        self.assertEqual(self.kept(), [])

    def test_a_figure_from_several_sides_is_refused_by_name(self):
        """It may have been copied over from a Mac. Drawn here it would be wrong without a word."""
        import json
        from studio import figures
        from studio.schema import Problem
        (figures.HOME/"anna").mkdir(parents=True)
        (figures.HOME/"anna/reading.json").write_text(json.dumps({"around": {}, "kind": "person"}))
        with patch.object(figures, "HERE", True), self.assertRaisesRegex(Problem, "anna was made from several pictures and needs a Mac"):
            figures.load("anna")

    def test_a_part_inside_another_needs_a_colour_of_its_own(self):
        """Nobody sees any of it. With a `back` colour the figure is built, and without one it says which part is missing."""
        from studio import figures
        from studio.schema import Problem
        rgba = np.asarray(doll().convert("RGBA").resize((600, 690)), float)/255
        reading = self.reading()
        for q in reading["parts"].values():
            q["points"] = [[3*x, 3*y] for x, y in q["points"]]
        for back in ({"back": "#223344"}, {}):
            full, mask = figures.measure(reading, rgba)
            full["parts"]["gem"] = {"points": [[300, 345, 2.], [301, 346, 2.]], "on": "body", "near": 0, **back}
            here = self.folder/("with" if back else "without")
            here.mkdir()
            Image.fromarray((rgba*255).round().astype("u1")).save(here/"picture.png")
            if back:
                figure = figures.build(here, reading, full, mask)
                self.assertEqual([l.name for l in figure.limbs][-1], "gem")
                self.assertGreater(len(figure.skins[0]["f"]), 1000)
            else:
                with self.assertRaisesRegex(Problem, "Nothing in the picture was found for gem"):
                    figures.build(here, reading, full, mask)

    def test_too_little_memory_is_said_and_the_figure_stays(self):
        from moderngl import Error
        from studio import figures
        from studio.schema import Problem
        picture = self.picture("doll.png", doll())
        with patch.object(figures, "draft", return_value=self.reading()):
            self.bring(picture)
        card = RuntimeError("OpenGL could not draw this frame (GL_OUT_OF_MEMORY). Try a smaller size, or another device as LINUX.md says")
        for wrong, words in ((card, "built and kept.*graphics card has not enough memory.*another device"), (MemoryError(), "built and kept.*there is not enough memory to draw it"),
                             (Error("the framebuffer is not complete (UNSUPPORTED)"), "built and kept.*gave no room.*UNSUPPORTED.*another device"), (Error("cannot create texture"), "built and kept.*gave no room")):
            with self.subTest(words), patch.object(figures, "views", side_effect=wrong), self.assertRaisesRegex(Problem, words):
                self.bring("doll")
        self.assertTrue((self.folder/"figures/doll/built.json").is_file())
        for wrong in (RuntimeError("Another reason"), Error("cannot create program")):
            with self.subTest(str(wrong)), patch.object(figures, "views", side_effect=wrong), self.assertRaisesRegex(type(wrong), str(wrong)):
                self.bring("doll")
        with patch.object(figures, "views", side_effect=card), patch.object(figures, "HERE", False), self.assertRaisesRegex(RuntimeError, "OpenGL could not draw"):
            self.bring("doll")

    def test_many_figures_come_in_their_coarser_skin(self):
        """Every corner is laid out in main memory here. The four foxes of a sheet took 7.8 GB in their fine skin."""
        from studio import figures, scene
        lone, several = scene.FINE
        self.assertEqual((lone, several), (2_000_000, 1_000_000))
        fine = {}
        for count, each, copies in ((2, several//2, 1), (2, several//2+1, 1), (1, 3*several//2, 1), (1, 3*several//2, 2), (1, lone+1, 1)):
            fox = SimpleNamespace(skins=[{"f": range(each)}, {"f": range(1000)}], report={}, height=1., mover=SimpleNamespace(at=lambda *a: None))
            objects = {f"fox_{k}": {"shape": "figure", "figure": "fox", "material": "fur"} for k in range(count)}
            if copies > 1:
                objects["fox_0"]["copies"] = {"count": copies, "step": [1, 0, 0]}
            with patch.object(figures, "load", return_value=fox):
                shot = scene.Shot({"version": "1", "duration": 1, "materials": {"fur": {"color": "#bb7744"}},
                                   "camera": {"eye": [0, -4, 1], "target": [0, 0, .5]}, "objects": objects})
            fine[count, each, copies] = not shot.coarse, shot.triangles
        self.assertEqual(fine, {(2, several//2, 1): (True, several), (2, several//2+1, 1): (False, 2000),
                                (1, 3*several//2, 1): (True, 3*several//2), (1, 3*several//2, 2): (False, 2000),
                                (1, lone+1, 1): (False, 1000)})

    def test_a_client_learns_what_works_here(self):
        from studio import agent
        from studio.opengl import OpenGLStudio
        backend = OpenGLStudio()
        self.assertTrue(backend.capabilities()["figures"])
        told = agent.run("guide", {}, backend=backend)["picture"]
        self.assertRegex(told, "bring fox.*several sides need a Mac")
        kind = agent.inputs("bring", backend=backend)["properties"]["kind"]["enum"]
        self.assertLessEqual({"person", "animal", "thing", "place"}, set(kind))
        for asked in ("figure", "s.bring"):
            told = agent.answer(asked, backend=backend)
            self.assertIn("example", told)
            self.assertNotIn("needs a Mac", str(told))
        # CUDA draws no pictures and says where to go instead.
        other = type("Plain", (), dict(films=False))()
        self.assertRegex(agent.answer("object figure", backend=other)["about"], "OpenGL on Linux or a Mac")


if __name__ == "__main__":
    unittest.main()
