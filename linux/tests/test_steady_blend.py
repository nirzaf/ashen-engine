"""Poses given every few milliseconds must not shake the body between them."""
import os
import unittest
from unittest import mock

import numpy as np

from test_moves import person

STEP = 1/120


class SteadyBlend(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.body = person()
        s = cls.body
        cls.trunk = s.named[s.mover.trunk]
        cls.feet = [(s.named[leg.name], leg.ankle) for leg in s.mover.walkers]

    def places(self, poses, t, steady):
        """Where the hips and both ankles are, in millimetres."""
        with mock.patch.dict(os.environ, {"ASHEN_STEADY_BLEND": "1" if steady else ""}):
            R, T = self.body.standing(float(t), pose=poses)
        s = self.body
        def at(limb, joint):
            joints = s.limbs[limb].joints
            bone = s.start[limb]+min(joint, max(len(joints)-2, 0))
            return (R[bone] @ joints[joint]+T[bone])*1000
        return np.array([at(self.trunk, 0), *(at(i, ankle) for i, ankle in self.feet)])

    def dense(self, turn):
        return [{"at": i*STEP, "pose": {"head": [0, 0, turn*i]}} for i in range(9)]

    def test_close_poses_hold_the_body_still_between_them(self):
        poses = self.dense(.05)
        times = np.linspace(2*STEP, 5*STEP, 61)
        hips = np.array([self.places(poses, t, True)[0, 2] for t in times])
        self.assertLess(np.ptp(hips), .05)

    def test_without_the_option_nothing_changes(self):
        poses = self.dense(.05)
        hips = np.array([self.places(poses, t, False)[0, 2] for t in np.linspace(2*STEP, 5*STEP, 61)])
        self.assertGreater(np.ptp(hips), .5)

    def test_at_a_pose_both_ways_agree_to_the_last_bit(self):
        poses = self.dense(.05)
        for i in (0, 3, 8):
            np.testing.assert_array_equal(self.places(poses, i*STEP, True), self.places(poses, i*STEP, False))

    def test_the_feet_stay_where_they_were(self):
        poses = self.dense(.05)
        for t in np.linspace(2*STEP, 5*STEP, 13):
            np.testing.assert_allclose(self.places(poses, t, True)[1:], self.places(poses, t, False)[1:], atol=.5)

    def turning(self, gap, steady):
        """The head over one gap between poses that turn it steadily."""
        poses = [{"at": i*gap, "pose": {"head": [0, 0, 10*i]}} for i in range(5)]
        s = self.body; limb = s.named["head"]; out = []
        for u in np.linspace(0, 1, 9):
            with mock.patch.dict(os.environ, {"ASHEN_STEADY_BLEND": "1" if steady else ""}):
                R, T = s.standing(float((2+u)*gap), pose=poses)
            out.append(np.degrees(np.arctan2(R[s.start[limb], 1, 0], R[s.start[limb], 0, 0])))
        return np.array(out)

    def test_close_poses_are_passed_through_evenly(self):
        turned = self.turning(STEP, True)
        np.testing.assert_allclose(turned, np.linspace(turned[0], turned[-1], 9), atol=.1)
        self.assertAlmostEqual(turned[-1]-turned[0], 10, delta=.5)

    def test_poses_far_apart_still_ease(self):
        steady, today = self.turning(.5, True), self.turning(.5, False)
        np.testing.assert_array_equal(steady, today)
        self.assertGreater(np.abs(today-np.linspace(today[0], today[-1], 9)).max(), 1)

    def shares(self, times, value="1"):
        """How far the head is halfway and a quarter through each gap, of the way it goes there."""
        poses = [{"at": t, "pose": {"head": [0, 0, 5*i]}} for i, t in enumerate(times)]
        s = self.body; limb = s.start[s.named["head"]]
        def turned(t):
            with mock.patch.dict(os.environ, {"ASHEN_STEADY_BLEND": value}):
                R, T = s.standing(float(t), pose=poses)
            return np.degrees(np.arctan2(R[limb, 1, 0], R[limb, 0, 0]))
        return np.array([[(turned(a+(b-a)*u)-turned(a))/(turned(b)-turned(a)) for u in (.25, .5)] for a, b in zip(times, times[1:])])

    def test_every_gap_of_a_film_rate_is_passed_through_evenly(self):
        for rate in (24, 24000/1001, 25, 30):
            for digits in (None, 4, 3):
                with self.subTest(rate=rate, digits=digits):
                    times = [i/rate if digits is None else round(i/rate, digits) for i in range(12)]
                    np.testing.assert_allclose(self.shares(times), np.tile([.25, .5], (11, 1)), atol=.01)

    def test_poses_further_apart_than_a_frame_of_film_ease(self):
        for rate in (22, 20, 12):
            with self.subTest(rate=rate):
                times = [i/rate for i in range(6)]
                np.testing.assert_array_equal(self.shares(times), self.shares(times, ""))
                self.assertGreater(np.abs(self.shares(times)[:, 1]-.5).min(), .2)

    def test_only_one_turns_it_on(self):
        times = [i*STEP for i in range(4)]
        off = self.shares(times, "")
        for value in ("0", "false", "no", " "):
            with self.subTest(value=value):
                np.testing.assert_array_equal(self.shares(times, value), off)
        self.assertGreater(np.abs(self.shares(times)-off).max(), .05)

    def test_a_film_is_drawn_again_and_a_receipt_says_so(self):
        import tempfile
        from studio import film, render
        from studio.scene import Shot
        scene = {"version": "1", "duration": 1, "materials": {"m": {"color": "#bb7744"}}, "camera": {"eye": [0, -3, 1], "target": [0, 0, 1]},
                 "objects": {"a": {"shape": "sphere", "material": "m"}}}
        with tempfile.TemporaryDirectory() as folder:
            def seen(value):
                with mock.patch.dict(os.environ, {"ASHEN_STEADY_BLEND": value}):
                    one = film.Film(film.Path(folder), False, True, {"shots": [{"name": "a", "scene": scene}], "sound": False})
                    plan = render.planned(Shot(scene), "render", {}, "draft", (640, 360), 60, 60)[0]
                    return film.plan_key(one), [p.key for p in one.timeline], plan.get("steady_blend")
            off, zero, on = seen(""), seen("0"), seen("1")
        self.assertEqual(off, zero)
        self.assertIsNone(off[2])
        self.assertIs(on[2], True)
        self.assertNotEqual(off[0], on[0])
        self.assertFalse(set(off[1]) & set(on[1]))

    def test_a_film_that_was_drawn_with_it_can_be_pointed_at_without(self):
        import tempfile
        from studio import closer, film
        scene = {"version": "1", "duration": 1, "materials": {"m": {"color": "#bb7744"}}, "camera": {"eye": [0, -3, 1], "target": [0, 0, 1]},
                 "objects": {"a": {"shape": "sphere", "material": "m"}}}
        for value in ("1", ""):
            with self.subTest(value=value), tempfile.TemporaryDirectory() as folder:
                folder = film.Path(folder).resolve(); (folder/"pieces").mkdir()
                doc = {"shots": [{"name": "a", "scene": scene}], "sound": False}; (folder/"film.json").write_text(film.json.dumps(doc))
                with mock.patch.dict(os.environ, {"ASHEN_STEADY_BLEND": value}):
                    note = {"movie": "draft.mp4", "film": film.plan_key(film.Film(folder, False, True, doc)), **({"steady_blend": True} if value else {})}
                (folder/"pieces"/"draft.json").write_text(film.json.dumps(note))
                with mock.patch.dict(os.environ, {"ASHEN_STEADY_BLEND": ""}), mock.patch.object(film.Piece, "good", lambda *_: True):
                    self.assertEqual(closer.source(folder, folder/"draft.mp4", .5, point={})[0], "a")

    def test_legs_still_reach_between_poses_far_apart(self):
        # One foot goes far out: halfway the body must come down for the legs as it does without the option.
        apart = [{"at": 0., "pose": {}}, {"at": 1., "pose": {"left_leg": [0, -35, 0], "right_leg": [0, 35, 0]}}]
        for t in (.25, .5, .75):
            steady, today = self.places(apart, t, True), self.places(apart, t, False)
            np.testing.assert_allclose(steady[1:], today[1:], atol=.5)
            self.assertLess(steady[0, 2]-today[0, 2], 4)


if __name__ == "__main__":
    unittest.main()
