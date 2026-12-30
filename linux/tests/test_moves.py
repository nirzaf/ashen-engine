"""Moves that keep time with music, and skating."""
import unittest

import numpy as np


def person():
    """The bones of a person in metres, without any skin."""
    from studio import human, rig
    m = human.settled(dict(human.MEASURES))
    return rig.skeleton(human.bones(m), .01, 0., human.stance(m), human.palms(m))


class Time(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.body = person()

    def low(self, do, times):
        return np.array([self.body.mover.at(do, float(t))[1][2] for t in times])

    def test_a_dance_keeps_the_beat(self):
        # 90 beats a minute from .3 s on: a beat every 2/3 s. Where a foot lands, it lands on the beat and the knees give after it.
        # Where none does, the knees are the beat.
        for name, after in (("bounce", 0.), ("two_step", .1)):
            do = [{"move": name, "bpm": 90, "beat": .3}]
            for beat in (.3+2/3, .3+4*2/3):
                t = np.linspace(beat-.3, beat+.3, 121)
                with self.subTest(move=name, beat=beat):
                    self.assertAlmostEqual(t[self.low(do, t).argmin()], beat+after, delta=.03 if not after else .06)

    def repeats(self, do, t, long):
        one, two, part = (self.body.mover.at(do, x)[0] for x in (t, t+long, t+.31*long))
        change = lambda other: max(np.abs(one[k]-other[k]).max() for k in one)
        self.assertLess(change(two), 1e-6)
        self.assertGreater(change(part), .01)

    def test_skating_repeats_after_its_round(self):
        from studio.moves import TIMES
        self.repeats([{"move": "skate", "bpm": 100, "beat": 1, "speed": 0}], 2.2, TIMES["skate"][0]*.6)

    def test_each_phrase_with_a_beat_repeats_after_its_round(self):
        from studio import doing
        for name in doing.COUNTS:
            with self.subTest(move=name):
                long = doing.rounds(name)[0]
                self.repeats([{"move": name, "around": True}], .23*long, long)

    def test_a_long_turn_keeps_its_time(self):
        do = [{"move": "turn", "from": 0, "to": 40, "by": 360}]
        for t in (15.99999, 16.00001):
            self.assertAlmostEqual(self.body.mover.at(do, t)[2], 126.72, delta=.001)

    def test_turns_add_up_with_or_without_a_rotation_track(self):
        do = [{"move": "turn", "from": a, "to": a+3, "by": 90} for a in (0, 4)]
        for heading in (None, lambda t: 0.):
            self.assertAlmostEqual(self.body.mover.at(do, 7., heading)[2], 180.)

    def test_a_contact_can_move_somebody_without_a_prop(self):
        from studio import act
        def pelvis(to):
            do = [{"by": 2, "beats": [{"at": 0}, {"at": 1, "contacts": {"to": to}}]}]
            bones = act.act(2., {"do": do}, 0, None, [0, 0, 0], 0, {})[3]
            return bones[1][1]
        np.testing.assert_allclose(pelvis([1, 2, 0])-pelvis([0, 0, 0]), [1, 2, 0], atol=1e-6)

    def test_every_dance_has_its_own_pace(self):
        for name, bpm in (("sway", 96), ("salsa", 167), ("charleston", 178)):
            one, two, other = (self.body.mover.at([{"move": name, **q}], 1.37)[0] for q in ({}, {"bpm": bpm, "beat": 0}, {"bpm": 120, "beat": 0}))
            with self.subTest(move=name):
                for k in one:
                    np.testing.assert_allclose(one[k], two[k], atol=1e-6)
                self.assertGreater(max(np.abs(one[k]-other[k]).max() for k in one), .01)

    def test_what_has_no_beat_says_so(self):
        for item, word in (({"move": "walk", "bpm": 120}, "dance"), ({"move": "dance", "beat": 1}, "needs bpm"), ({"move": "dance", "speed": 2}, "skate")):
            with self.subTest(item=item), self.assertRaisesRegex(ValueError, word):
                self.body.mover.at([item], 1.)


class Skating(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.body = person()

    def feet(self, do, t):
        R, T = self.body.standing(t, do)
        at = self.body.places(R, T)
        return np.array([at["left_leg.2"], at["right_leg.2"]]), at["body"]

    def test_it_covers_ground_at_its_speed(self):
        do = [{"move": "skate", "speed": 3}]
        self.assertAlmostEqual(np.linalg.norm(self.feet(do, 4.)[1][:2]-self.feet(do, 0.6)[1][:2]), 3*3.4, delta=.15)

    def test_one_foot_always_carries_the_body(self):
        do, rest = [{"move": "skate"}], self.feet((), 0.)[0][:, 2]
        up = np.array([self.feet(do, t)[0][:, 2]-rest for t in np.linspace(0, 1.7, 60)])
        self.assertLess(np.abs(up.min(1)).max(), .01)
        self.assertGreater(up.max(), .05)
        self.assertGreater(up.min(), -.01)

    def test_it_leans_into_the_bend(self):
        # To the left, counterclockwise from above: the body is on the left of its feet.
        do = [{"move": "skate"}, {"move": "turn", "from": 1, "to": 4, "by": 180}]
        t = 2.5
        feet, body = self.feet(do, t)
        ahead = self.feet(do, t+.02)[1]-self.feet(do, t-.02)[1]
        left = np.array([-ahead[1], ahead[0]])/np.linalg.norm(ahead[:2])
        self.assertGreater((body-feet.mean(0))[:2] @ left, .1)

    def swing(self, do, times):
        """How far each wrist and each ankle is ahead of the hips."""
        got = []
        for t in times:
            at = self.body.places(*self.body.standing(float(t), do))
            got.append([at["body"][1]-at[k][1] for k in ("left_arm.2", "right_arm.2", "left_leg.2", "right_leg.2")])
        return np.array(got).T

    def test_arms_can_go_against_the_legs(self):
        do, t = [{"move": "skate", "speed": 0, "arms": "against"}], np.linspace(4, 5.7, 60, endpoint=False)
        left, right, left_leg, right_leg = self.swing(do, t)
        self.assertLess(np.corrcoef(left, left_leg)[0, 1], -.85)
        self.assertLess(np.corrcoef(right, right_leg)[0, 1], -.85)
        self.assertGreater(np.ptp(left), .2)

    def test_arms_stay_as_they_were_unless_asked(self):
        for t in (.4, 2.3, 5.1):
            one, two = (self.body.mover.at([{"move": "skate", **q}], t)[0] for q in ({}, {"arms": "with"}))
            for k in one:
                np.testing.assert_array_equal(one[k], two[k])

    def test_arms_go_over_from_one_skate_to_the_next_without_a_jump(self):
        do = [{"move": "skate", "speed": 0, "to": 5}, {"move": "skate", "speed": 0, "from": 4, "arms": "against"}]
        t = np.arange(3.5, 6, 1/120)
        self.assertLess(np.abs(np.diff(self.swing(do, t)[:2])).max(), .02)

    def together(self, do, begin):
        """How far the left wrist goes with the left ankle through one round: 1 is with it, -1 against it."""
        wrist, _, ankle, _ = self.swing(do, np.linspace(begin, begin+1.7, 60, endpoint=False))
        return np.corrcoef(wrist, ankle)[0, 1]

    def test_skates_can_be_listed_in_any_order(self):
        one, two = {"move": "skate", "speed": 3, "to": 5}, {"move": "skate", "speed": 3, "from": 4, "arms": "against"}
        for music in ({}, {"bpm": 96, "beat": .3}):
            for t in (2., 4.4, 5.3, 8.1):
                with self.subTest(music=music, t=t):
                    a, b = (self.body.mover.at(do, t) for do in ([one, {**two, **music}], [{**two, **music}, one]))
                    for k in a[0]:
                        np.testing.assert_array_equal(a[0][k], b[0][k])
                    np.testing.assert_array_equal(a[1], b[1])
        self.assertLess(self.together([two, one], 6.5), -.85)

    def test_of_two_skates_that_begin_at_once_the_last_one_listed_moves_the_arms(self):
        plain, against = {"move": "skate", "speed": 0}, {"move": "skate", "speed": 0, "arms": "against"}
        self.assertLess(self.together([plain, against], 4), -.85)
        self.assertGreater(self.together([against, plain], 4), .3)
        both = [{**q, "from": 1, "to": 6} for q in (plain, against)]
        self.assertLess(np.abs(np.diff(self.swing(both, np.arange(.5, 6.5, 1/120))[:2])).max(), .02)

    def test_a_skate_inside_another_gives_the_arms_back(self):
        for long, short in (("with", "against"), ("against", "with")):
            do = [{"move": "skate", "speed": 0, "to": 12, "arms": long}, {"move": "skate", "speed": 0, "from": 4, "to": 8, "arms": short}]
            with self.subTest(long=long):
                before, during, after = (self.together(do, t) > 0 for t in (1.5, 5.2, 9))
                self.assertEqual((before, during, after), (long == "with", short == "with", long == "with"))

    def test_changing_arms_adds_no_jerk_to_short_skates(self):
        # Short skates one after the other are quick by themselves. Changing arms between them makes no wrist quicker.
        times = [(0, 3), (3, 3.5), (3.5, 4), (4, 4.25), (4.25, 4.5), (4.5, 8)]
        def quickest(*arms):
            do = [{"move": "skate", "speed": 0, "from": a, "to": b, "arms": arms[i % len(arms)]} for i, (a, b) in enumerate(times)]
            return np.abs(np.diff(self.swing(do, np.arange(2.5, 6, 1/240))[:2])).max()
        most = max(quickest("with"), quickest("against"))
        for arms in (("with", "against"), ("against", "with")):
            self.assertLess(quickest(*arms), 1.02*most)

    def test_arms_belong_to_skate(self):
        for item, word in (({"move": "walk", "arms": "against"}, "skate"), ({"move": "skate", "arms": "up"}, "against")):
            with self.subTest(item=item), self.assertRaisesRegex(ValueError, word):
                self.body.mover.at([item], 1.)

    def test_it_begins_and_ends_standing(self):
        do = [{"move": "skate", "from": 1, "to": 4}]
        for t in (.9, 4.6):
            still, now = self.feet((), 0.), self.feet(do, t)
            np.testing.assert_allclose(now[0][:, 2], still[0][:, 2], atol=.03)
        before, after = (self.feet(do, t)[1] for t in (4.5, 5.5))
        np.testing.assert_allclose(before, after, atol=.01)


if __name__ == "__main__":
    unittest.main()
