"""Spoken lines on Linux, read by eSpeak NG. Skipped where espeak-ng is not installed."""
import shutil
import unittest

import numpy as np


@unittest.skipUnless(shutil.which("espeak-ng"), "espeak-ng is not installed")
class SpokenLines(unittest.TestCase):
    def test_capabilities_offer_dialogue(self):
        from studio import sound
        self.assertTrue(sound.capabilities()["dialogue"])

    def test_a_line_is_spoken_in_its_window(self):
        from studio import sound
        spec = sound.plan({"dialogue": [{"at": .4, "duration": .8, "text": "Meet me at the lake."}]}, 2.)
        audio = np.concatenate(list(sound.mixed(spec)))
        self.assertEqual(audio.shape, (96000, 2))
        rms = lambda a, b: float(np.sqrt(np.mean(audio[round(a*48000):round(b*48000)]**2)))
        self.assertGreater(rms(.45, 1.15), .03)
        self.assertLess(rms(0, .35), .002)
        self.assertLess(rms(1.35, 2), .002)

    def test_voices_by_language_name_and_variant(self):
        from studio import sound
        from studio.dialogue import voiced
        from studio.schema import Problem
        self.assertEqual(voiced("en-us", "v"), "en-us")
        self.assertEqual(voiced("English (America)", "v"), "en-us")
        self.assertEqual(voiced("alex", "v"), "en+Alex")
        self.assertEqual(voiced("Mr serious", "v"), "en+Mr serious")
        self.assertNotEqual(voiced("Chinese (Cantonese, latin as Jyutping)", "v"), voiced("Chinese (Cantonese)", "v"))
        heard = [np.concatenate(list(sound.mixed(sound.plan({"dialogue": [{"at": .1, "duration": .6, "text": "Hello", **v}]}, 1.))))
                 for v in ({}, {"voice": "Mr serious"})]
        self.assertGreater(float(np.abs(heard[0]-heard[1]).max()), .05)     # not the plain voice in its place
        lines = [{"at": .1, "duration": .6, "text": "Hello", "voice": v} for v in ("en-gb", "Alicia")]
        for line in lines:
            audio = np.concatenate(list(sound.mixed(sound.plan({"dialogue": [line]}, 1.))))
            self.assertGreater(float(np.abs(audio).max()), .05)
        with self.assertRaisesRegex(Problem, "No voice called Danyel"):
            sound.plan({"dialogue": [{"at": 0, "duration": .5, "text": "Hi", "voice": "Danyel"}]}, 1.)

    def test_text_is_never_an_option(self):
        from studio import sound
        audio = np.concatenate(list(sound.mixed(sound.plan({"dialogue": [{"at": 0, "duration": .8, "text": "--version -w /tmp/x"}]}, 1.))))
        self.assertGreater(float(np.abs(audio).max()), .05)


if __name__ == "__main__":
    unittest.main()
