"""Sculpted faces that speak, blink and frown."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

# A round head with a mouth, two eyes with lids and two brows, on a body with legs.
HEAD = {"parts": {
    "head": {"look": "matte", "color": "#e0a884", "finest": .08, "skull": {"add": "ball", "at": [0, 0, 46], "size": [8, 7.5, 8.5]}, "chin": {"add": "ball", "at": [0, -3.5, 40.5], "size": [4, 3.5, 3], "soft": 2}},
    "mouth": {"mouth": [0, -7, 41.5], "size": 2.2, "on": "head"},
    "eyes": {"eye": [2.7, -5.9, 47.5], "size": 1.7, "mirror": True, "on": "head", "lids": .2, "blink": True},
    "brows": {"brow": [2.7, -7.4, 50.6], "size": 1.7, "on": "head", "line": {"add": "limb", "path": [[1.2, -7.7, 50.3, .35], [4.4, -6.5, 50.4, .2]], "mirror": True}},
    "torso": {"trunk": {"add": "ball", "at": [0, 0, 26], "size": [7, 5, 12]}, "leg": {"add": "limb", "path": [[3, 0, 14, 2.4], [3.4, -.3, 7, 2], [3.4, 0, 1.4, 1.8]], "mirror": True, "soft": 1}}}}


class Faces(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from studio import clay
        try:
            clay._native()
        except RuntimeError as e:
            raise unittest.SkipTest(str(e))
        kept = tempfile.TemporaryDirectory()
        cls.addClassCleanup(kept.cleanup)
        change = mock.patch.object(clay, "KEPT", Path(kept.name))
        change.start()
        cls.addClassCleanup(change.stop)
        from studio.sculpture import build
        cls.made = build(HEAD)
        p = cls.made.made["head"][0]
        c, _, z = cls.made.made["mouth"][0].mean(0)
        middle = (np.abs(p[:, 0]) < .1) & (p[:, 1] < -6) & (np.abs(p[:, 2]-41.5) < .6)
        cls.upper, cls.lower = middle & (p[:, 2] > 41.5), middle & (p[:, 2] < 41.5)

    def points(self, part="head", t=0., **face):
        from studio.bones import bent
        self.made.at(0)
        skin = self.made.meshes[part]
        mesh = self.made.at(t, life=0, face=face or None)[0][part]
        return bent(skin.positions, skin.bind, mesh.bones)*100

    def gap(self, **face):
        """How far the lips are apart in the middle, in centimetres."""
        p = self.points(**face)
        return p[self.upper, 2].min()-p[self.lower, 2].max()

    def test_lips_meet_and_open(self):
        shut, f, u, e, a = (self.gap(speech=[{"at": 0, "sound": k}]) for k in "MFUEA")
        self.assertLess(shut, .02)
        self.assertLess(f, u)
        self.assertLess(u, e)
        self.assertLess(e, a)
        self.assertGreater(a, 1.)

    def test_fur_grows_beside_a_mouth(self):
        from studio.sculpture import build
        parts = {**{k: copy.deepcopy(HEAD["parts"][k]) for k in ("head", "mouth")}, "coat": {"grow": "fur", "on": "head", "length": 1, "count": 400}}
        self.assertGreater(len(build({"parts": parts}).meshes["coat"].positions), 1000)

    def test_speech_follows_its_seconds(self):
        speech = [{"at": .2, "sound": "M"}, {"at": .6, "sound": "A"}, {"at": 1., "sound": "M"}]
        gaps = [self.gap(speech=speech, t=t) for t in (.1, .4, .6, 1.2)]
        self.assertGreater(gaps[2], gaps[1])
        self.assertGreater(gaps[1], gaps[0]+.2)
        self.assertAlmostEqual(gaps[0], gaps[3], places=3)

    def test_the_shape_is_made_once(self):
        with mock.patch("studio.clay.Clay.raw", side_effect=AssertionError("meshed again")):
            self.points(speech=[{"at": 0, "sound": "O"}], smile=.4)

    def test_round_lips_come_forward_and_closer(self):
        p, q = self.points(mouth=[0, 0, 0, 0]), self.points(mouth=[.3, 1, 0, 0])
        x, y, z = self.made.made["head"][0].T
        corners = (np.abs(np.abs(x)-2.1) < .15) & (np.abs(z-41.7) < .2) & (y < -5)
        self.assertLess(np.abs(q[corners, 0]).mean(), np.abs(p[corners, 0]).mean()-.6)
        self.assertLess(q[self.upper, 1].min(), p[self.upper, 1].min()-.3)

    def test_the_rest_of_the_head_stays(self):
        still, now = self.points(), self.points(mouth=[1, 0, 1, 1], smile=1., blink=1., brow=1.)
        back = self.made.made["head"][0][:, 1] > 1
        np.testing.assert_allclose(now[back], still[back], atol=1e-3)

    def test_lids_close_over_the_eyes(self):
        front = lambda p: p[(np.abs(p[:, 0]-2.7) < .3) & (p[:, 1] < -7)]
        inside = lambda p: ((front(p)[:, 2] > 46.6) & (front(p)[:, 2] < 48.2)).sum()      # skin before the iris
        self.assertEqual(inside(self.points(blink=0.)), 0)
        self.assertGreater(inside(self.points(blink=1.)), 20)

    def test_brows_move_by_themselves(self):
        left = self.made.made["brows"][0][:, 0] > 0
        off = (self.points("brows", brow_left=1.)-self.points("brows", brow_left=0.))[:, 2]
        self.assertGreater(off[left].mean(), .4)
        self.assertAlmostEqual(np.abs(off[~left]).max(), 0, places=3)

    def test_a_face_keeps_to_a_head_that_turns(self):
        here = lambda pose, face: (self.made.at(0, life=0, pose=pose, face=face), self.made.last[1][1])[1]
        self.assertEqual(set(here({"head": [0, 0, 40]}, {"smile": 1.})), set(here({"head": [0, 0, 40]}, None)))
        a, b = (here({"head": [0, 0, 40]}, q)["mouth_tongue"] for q in ({"mouth": [0, 0, 0, 0]}, None))
        np.testing.assert_allclose(a, b, atol=1e-6)

    def test_it_says_what_is_missing(self):
        from studio.schema import Problem
        from studio.sculpture import build
        plain = copy.deepcopy(HEAD)
        for n in ("mouth", "brows"):
            del plain["parts"][n]
        plain["parts"]["eyes"].pop("blink")
        made = build(plain)
        for face, word in (({"smile": 1.}, "a mouth"), ({"brow": 1.}, "brows"), ({"blink": 1.}, "lids")):
            with self.subTest(face=face), self.assertRaisesRegex(ValueError, word):
                made.at(0, face=face)
        plain["parts"]["mouth"] = {"mouth": True, "on": "head"}
        with self.assertRaisesRegex(Problem, "person"):
            build(plain)

    def test_strokes_may_still_be_called_mouth_or_lips(self):
        from studio.sculpture import build
        made = build({"parts": {"body": {"trunk": {"add": "ball", "at": [0, 0, 5], "size": 5}, "mouth": {"cut": "ball", "at": [0, -5, 4], "size": 1}, "lips": {"paint": "#aa3333", "shape": "ball", "at": [0, -5, 4], "size": 1.2}}}})
        self.assertEqual(list(made.meshes), ["body"])

    def test_a_scene_animates_a_face(self):
        from studio.scene import Shot
        from studio.schema import Problem
        data = {"version": "1", "duration": 2, "aspect": "square", "camera": {"eye": [0, -2, .4], "target": [0, 0, .4], "fov": 20}, "light": {"direction": [0, -1, 1], "power": 2, "ambient": .3, "fog": 0},
                "materials": {"plain": {"color": "#ffffff"}}, "objects": {"hero": {"shape": "sculpture", "sculpture": "hero", "material": "plain", "life": 0, "face": {"speech": [{"at": .5, "sound": "M"}, {"at": 1, "sound": "A"}]}}},
                "tracks": {"objects.hero.face.smile": [[0, 0], [2, 1]]}}
        shot = Shot(data, {"hero": self.made})
        self.assertFalse(shot.static)
        for path, value in (("smile", [[0, 0], [2, 3]]), ("speech", [[0, 0], [2, 1]])):
            odd = json.loads(json.dumps(data))
            odd["tracks"] = {f"objects.hero.face.{path}": value}
            with self.subTest(track=path), self.assertRaises(Problem):
                Shot(odd, {"hero": self.made})


if __name__ == "__main__":
    unittest.main()
