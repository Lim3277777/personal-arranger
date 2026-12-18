from copy import deepcopy
from unittest import TestCase

import numpy as np

import piano_touch as pt


def score():
    notes = [
        [1, 2, 41, 38],
        [1.05, 1.95, 57, 34],
        [1.13, 1.87, 60, 35],
        [1.21, 1.79, 64, 33],
        [1.8, 0.95, 69, 41],
        [2.14, 0.95, 64, 39],
        [2.5, 0.9, 60, 37],
        [3, 1, 40, 38],
        [3.02, 1, 55, 36],
        [3.04, 1, 59, 38],
    ]
    return {
        "bpm": 120,
        "duration": 6,
        "tracks": [
            {"instrument": "pf", "notes": notes, "piano_phrases": {"rolled": [1.0]}}
        ],
    }


class KeyBalance(TestCase):
    def test_release_and_pitch(self):
        s = score()
        orig = deepcopy(s)
        for mode in ["release", "compact", "voiced"]:
            tr, r = pt.revise(s, 1, mode)
            self.assertEqual(r["before"]["restrikes"], 2)
            self.assertEqual(r["after"]["restrikes"], 0)
            self.assertEqual(
                [n[2] for n in tr["notes"]], [n[2] for n in s["tracks"][0]["notes"]]
            )
            self.assertEqual(len(tr["notes"]), 10)
            self.assertEqual(s, orig)
        self.assertLess(tr["notes"][3][0] - 1, 0.03)
        self.assertGreater(tr["notes"][3][3], tr["notes"][1][3])
        self.assertLess(tr["notes"][4][1], 0.4)
        self.assertLess(tr["notes"][0][1], 2)
        self.assertEqual(r["lines"], 1)
        self.assertEqual(pt.revise(s, 1, "spare")[1]["omitted"], 1)

    def test_written_arpeggio_and_pedal(self):
        for pedal in [False, True]:
            s = score()
            if pedal:
                s["tracks"][0]["cc"] = [[1.1, 64, 127], [1.9, 64, 0]]
            else:
                s["tracks"][0].pop("piano_phrases")
            t, _ = pt.revise(s, 1, "compact")
            self.assertEqual(t["notes"][3][0], 1.21)
            self.assertEqual(t.get("cc"), s["tracks"][0].get("cc"))

    def test_prevent_duplicate_processing(self):
        s = score()
        s["tracks"][0] = pt.revise(s, 1, "voiced")[0]
        with self.assertRaises(ValueError):
            pt.revise(s, 1, "voiced")
        s["tracks"][0] = {"instrument": "vn"}
        with self.assertRaises(ValueError):
            pt.revise(s, 1, "release")

    def test_damping(self):
        sample = np.ones((44100, 2), "f")
        x = pt.damp(sample, 45, 43, 0.6, "release")
        y = pt.damp(sample, 45, 70, 0.6, "release")
        self.assertLess(len(x), len(y))
        self.assertLess(abs(x[-1]).max(), 1e-6)
        self.assertTrue(np.all(np.diff(x[:, 0]) <= 0))
        self.assertEqual(sample.min(), 1)


class PedalPass(TestCase):
    def example(self):
        return {
            "bpm": 120,
            "duration": 6,
            "tracks": [
                {
                    "instrument": "pf",
                    "touchup": 0.4,
                    "cc": [[1.0, 64, 110], [3.3, 64, 0]],
                    "notes": [
                        [0.1, 0.5, 64, 59],
                        [1.1, 2.0, 45, 58],
                        [1.2, 0.82, 67, 64],
                        [2.0, 0.64, 66, 56],
                    ],
                }
            ],
        }

    def test_refresh_keeps_low_key_and_pitch(self):
        import studio
        import touchup

        s = self.example()
        orig = deepcopy(s)
        mode = pt.PedalPlan(mode="pedal", begin=1.0, backing_end=3.0)
        u, report = pt.revise(s, 1, mode)
        self.assertEqual(orig, s)
        self.assertEqual(report["pedal_refresh"], [2.0])
        self.assertEqual(
            u["cc"], [[1.0, 64, 110], [1.955, 64, 0], [2.047, 64, 110], [3.3, 64, 0]]
        )
        self.assertEqual(u["notes"][0], orig["tracks"][0]["notes"][0])
        self.assertEqual(
            [n[::2] for n in u["notes"]], [n[::2] for n in orig["tracks"][0]["notes"]]
        )
        ev = touchup.pedal_events(u, studio.notes(u), 6)
        self.assertGreater(ev[1][0] + ev[1][1], 2.1)
        self.assertLess(ev[2][0] + ev[2][1], 2.0)
        with self.assertRaises(ValueError):
            pt.revise(dict(s, tracks=[u]), 1, mode)

    def test_no_unanchored_or_protected_lift(self):
        mode = pt.PedalPlan(mode="pedal", begin=1.0, backing_end=3.0, voice=False)
        s = self.example()
        with self.assertRaises(ValueError):
            pt.revise(s, 1, mode.model_copy(update={"begin": 1.5}))
        s["tracks"][0]["notes"][1][1] = 0.3
        with self.assertRaises(ValueError):
            pt.revise(s, 1, mode)
        with self.assertRaises(ValueError):
            pt.revise(s, 1, mode.model_copy(update={"solo": (2.1, 4.0)}))
