"""Local Strat regression tests. No exports, user projects or sample edits."""

from copy import deepcopy
from io import BytesIO
from unittest import TestCase, main

import numpy as np
import soundfile as sf
import guitar
import guitar_touch
import performance as perf
import sound as fx

S = fx.s


def render(tr, dry=False):
    fx.rng = np.random.default_rng(119)
    end = max(e[0] + e[1] for e in tr["notes"]) + 0.5
    x = np.zeros((round(end * S), 2), "f")
    perf.play(x, tr)
    if dry:
        return x
    y = guitar.amp(x, tr["amp"], True, touch=tr.get("guitar_touch", False))
    return fx.balance(y, -22)


def audit(tr):
    wav = BytesIO()
    sf.write(wav, render(tr), S, format="WAV", subtype="FLOAT")
    wav.seek(0)
    return perf.inspect(tr, wav)


class Guitar(TestCase):
    def test_plain_lead(self):
        tr = dict(
            amp="lead",
            instrument="lead",
            notes=[
                [0, 0.3, 64, 84],
                [0.3, 0.3, 66, 80],
                [0.6, 0.3, 64, 77],
                [0.9, 0.3, 64, 77],
                [1.2, 0.3, 66, 104],
                [1.5, 0.3, 67, 93, "mute"],
                [1.8, 0.4, 69, 85],
            ],
        )
        old = deepcopy(tr)
        direct = render(dict(tr, guitar_touch=True))
        self.assertEqual(old, tr)
        self.assertEqual(perf.enable_touch(tr)["legato"], 2)
        self.assertEqual(tr["flow"]["strokes"][0]["moves"], ["pick", "hammer", "pull"])
        self.assertEqual(tr["flow"]["strokes"][-2]["stop"], "damp")
        self.assertEqual(old["notes"], tr["notes"])
        self.assertTrue(np.array_equal(direct, render(tr)))
        self.assertTrue(np.isfinite(direct).all())

    def test_same_string_swell(self):
        tr = dict(
            amp="glass",
            instrument="clean",
            notes=[
                [0, 0.41, 67, 71],
                [0.41, 0.56, 69, 68, "swell"],
                [0.97, 0.96, 72, 74, "swell"],
            ],
            flow=dict(
                guitar=True,
                strokes=[
                    dict(at=a, string=1, moves=["pick"], stop="ring")
                    for a in (0, 0.41, 0.97)
                ],
            ),
            phrased_amp=True,
        )
        original = deepcopy(tr["flow"]["strokes"])
        old = audit(tr)
        perf.enable_touch(tr)
        self.assertEqual(original, tr["flow"]["strokes"])
        new = audit(tr)
        self.assertEqual(new["flag_count"], 0)
        self.assertLess(new["worst_dip_db"], old["worst_dip_db"] - 10)
        self.assertFalse(new["exits"][0]["abrupt"])

    def test_chords_mute_and_rests(self):
        for amp, kind in [("glass", "clean"), ("crunch", "power")]:
            tr = dict(
                amp=amp,
                instrument=kind,
                notes=[
                    [0, 0.46, 50, 99],
                    [0.007, 0.45, 57, 83],
                    [0.012, 0.443, 62, 76],
                    [0.49, 0.19, 50, 87, "mute"],
                    [0.5, 0.18, 57, 80, "mute"],
                    [1, 0.52, 50, 81],
                ],
                flow=dict(rests=[[0.46, 0.49], [0.68, 1]]),
            )
            self.assertEqual(perf.enable_touch(tr)["mode"], "strum")
            x = render(tr, dry=True)
            wet = render(tr)
            self.assertTrue(np.isfinite(wet).all())
            self.assertGreater(wet.std(), 0.005)
            for a, b in tr["flow"]["rests"]:
                self.assertFalse(x[round(a * S) : round(b * S)].any())
            self.assertLess(
                x[round(0.61 * S) : round(0.67 * S)].std(),
                0.4 * x[round(0.51 * S) : round(0.57 * S)].std(),
            )
            self.assertGreater(x[round(1.54 * S) : round(1.58 * S)].std(), 0.004)
            self.assertFalse(x[round(1.81 * S) :].any())

    def test_no_bridge_across_rest(self):
        tr = dict(
            amp="lead",
            instrument="lead",
            notes=[[0, 0.495, 64, 80], [0.5, 0.4, 65, 78]],
            flow=dict(rests=[[0.495, 0.5]]),
        )
        self.assertEqual(perf.enable_touch(tr)["picks"], 2)
        x = render(tr, dry=True)
        self.assertFalse(x[round(0.495 * S) : round(0.5 * S)].any())
        tr["notes"][0][1] = 0.497
        self.assertRaises(ValueError, perf.enable_touch, tr)

    def test_repeats_are_picked(self):
        tr = dict(
            amp="lead",
            instrument="lead",
            notes=[[i * 0.25, 0.25, 71, 83] for i in range(8)],
        )
        self.assertEqual(perf.enable_touch(tr)["picks"], 8)
        x = render(tr)
        self.assertTrue(np.array_equal(x, render(tr)))
        attacks = np.array(
            [x[round(i * S * 0.25) : round(i * S * 0.25) + 2100, 0] for i in range(8)]
        )
        self.assertLess(np.max(np.abs(np.diag(np.corrcoef(attacks), 1))), 0.94)
        self.assertLess(audit(tr)["worst_dip_db"], 8)
        self.assertGreater(guitar_touch.attack_offset(False, 71), round(0.008 * S))

    def test_authored_phrasing(self):
        tr = dict(
            amp="lead",
            instrument="lead",
            notes=[
                [0, 0.5, 64, 80],
                [0.5, 0.5, 66, 82],
                [1, 0.4, 64, 73],
                [1.4, 0.8, 69, 75],
            ],
            flow=dict(
                strokes=[
                    dict(
                        at=0,
                        string=2,
                        moves=["pick", "bend", "release", "slide"],
                        stop="ring",
                        vibrato=0,
                    )
                ]
            ),
        )
        self.assertEqual(perf.enable_touch(tr)["picks"], 1)
        x = render(tr, dry=True)
        self.assertGreater(x[round(2.2 * S) : round(2.26 * S)].std(), 0.002)
        self.assertFalse(x[round(2.42 * S) :].any())
        self.assertLess(audit(tr)["worst_dip_db"], 8)


if __name__ == "__main__":
    main()
