"""Lead trials must protect the line the listener kept and the original rests."""

from copy import deepcopy
from unittest import TestCase

import numpy as np

import guitar_motion as gm
import lead_arc as arc
import lead_trials as lt
import mixdesk as md
import string_line as gl
from reaper_media import S


def example(n=6):
    strokes = [
        gl.Stroke(
            string=1,
            tones=[
                gl.Touch(pitch=67 + i % 2, seconds=length, move="pick", force=80 - i)
            ],
        )
        for i, length in enumerate([0.85, 0.36] + [0.135] * n + [0.72])
    ]
    line = gl.Line(at=3, level_db=-29, strokes=strokes)
    track = {
        "instrument": "lead",
        "performance": "recorded_contacts",
        "solo_arc": {"start": 2, "end": 8, "drive": 3.4},
        "string_lines": [line.model_dump()],
        "notes": [[x, 0.1, 67, 83] for x in [3, 3.85, 4.22, 5.04, 6.5]],
        "cc": [[3, 11, 120], [4.22, 11, 106], [6.5, 11, 100], [6.5, 64, 0]],
    }
    plan = md.MixPlan(
        buses=[md.Bus(name="lead", parts=[1])],
        rides=[
            md.Ride(
                part=1,
                points=[
                    (0, 0),
                    (0.3, -120),
                    (1, -120),
                    (1.5, 0),
                    (3, 0),
                    (4.3, 1.5),
                    (5.2, 1),
                    (7, 0),
                    (9, 0),
                ],
            )
        ],
    )
    s = {
        "duration": 10,
        "tracks": [track],
        "mixdesk": {"base_lanes": {}, "plan": plan.model_dump()},
    }
    md.annotate_rests(s, plan)
    return s


from pathlib import Path as FixturePath
from unittest import skipUnless


class LeadTrials(TestCase):
    def test_quick_fader_and_guide(self):
        s = example()
        orig = deepcopy(s)
        pp, insert = lt.proposal(s, 1, "quick")
        self.assertIsNone(insert)
        self.assertEqual(orig, s)
        span = lt.describe(s, 1)["fast"][0]
        a, b = span["start"], span["end"]
        x = np.r_[0:0.99:0.01, a:b:0.001, 8:9:0.01]
        old = md.MixPlan.model_validate(s["mixdesk"]["plan"]).rides[0]
        np.testing.assert_allclose(
            np.interp(x, *pp.rides[0].lane().T), np.interp(x, *old.lane().T), atol=1e-9
        )
        md.annotate_rests(s, pp)
        md.midi_view(s)
        self.assertEqual([r[0] for r in s["tracks"][0]["notes"]], [3.85, 4.22, 5.04])
        self.assertEqual(s["tracks"][0]["cc"], [[4.22, 11, 106], [6.5, 64, 0]])

    def test_rest_and_rejection(self):
        s = example(4)
        self.assertNotIn("quick", lt.describe(s, 1)["compare"])
        pp, _ = lt.proposal(s, 1, "rest")
        md.annotate_rests(s, pp)
        md.midi_view(s)
        self.assertEqual(s["tracks"][0]["notes"], [])
        self.assertEqual(lt.describe(s, 1)["compare"], [])
        s = example()
        s["tracks"][0]["guitar_rests"].append([4.35, 4.45])
        with self.assertRaisesRegex(ValueError, "reviving"):
            lt.proposal(s, 1, "quick")
        s["tracks"][0]["muted"] = True
        with self.assertRaises(ValueError):
            lt.saved(s, 1)

    @skipUnless(
        (FixturePath(__file__).parent / "bridge/index.json").is_file(),
        "Optional external fixture: bridge/index.json",
    )
    def test_input_and_fast_samples(self):
        take = lt.saved(example(), 1)
        _, a, b, _ = lt.runs(take)[0]

        def render(mode):
            return arc.play(
                take.lines, take.start, take.end, take.drive, delivery=mode, dry=True
            )

        original = render("classic")
        y = render("phrase")
        self.assertTrue(np.isfinite(y).all())
        self.assertGreater(abs(y - original).max(), 0.00001)
        sl = slice(round((a - 2) * S), round((b - 2) * S))
        self.assertGreater(abs(y[sl]).max(), 0.00001)
        np.testing.assert_array_equal(y[sl], original[sl])

    def test_no_false_di_comparison(self):
        s = example()
        s["tracks"][0]["solo_arc"]["delivery"] = "touch"
        with self.assertRaisesRegex(ValueError, "amp and fader"):
            lt.listen(None, s, None, 1, "phrase", "di", 3, 5)
        with self.assertRaisesRegex(ValueError, "in the mix"):
            lt.listen(None, s, None, 1, "rest", "lead", 3, 5)

    def test_bend_change_opt_in(self):
        st = gl.Stroke(
            string=1,
            tones=[
                gl.Touch(pitch=67, seconds=0.32, move="pick", force=78),
                gl.Touch(pitch=69, seconds=0.74, move="bend", force=88),
            ],
        )
        t = np.arange(0, 1.06, 0.001)
        x = gm.contour(st, t, 1, True, True)
        np.testing.assert_array_equal(
            x, gm.contour(st, t, 1, True, True, expressive=False)
        )
        y = gm.contour(st, t, 1, True, True, expressive=True)
        self.assertGreater(abs(y[0] - x[0]).max(), 0.05)
        self.assertAlmostEqual(y[0][-1], 69, delta=0.08)

    def test_handoff_only_when_melodies_meet(self):
        s = example()
        t = s["tracks"][0]
        t["notes"].insert(3, [4.35, 0.13, 68, 82])
        t["notes"][4][1] = 0.72
        s["tracks"].extend(
            [
                {"instrument": "vn", "notes": [[4.18, 0.4, 67, 75]]},
                {"instrument": "ondes", "notes": [[5.05, 0.84, 79, 63]]},
            ]
        )
        saved = deepcopy(s)
        h = lt.describe(s, 1)["exchanges"]
        self.assertEqual(h[0]["unison"], [2])
        self.assertEqual(h[0]["answer"], [3])
        q, _ = lt.proposal(s, 1, "quick")
        v, _ = lt.proposal(s, 1, "handoff")
        self.assertEqual(saved, s)
        a, b = q.rides[0].lane(), v.rides[0].lane()
        self.assertLess(np.interp(4.22, *b.T), np.interp(4.22, *a.T))
        self.assertAlmostEqual(np.interp(4.88, *b.T), np.interp(4.88, *a.T))
        self.assertGreater(np.interp(5.64, *b.T), np.interp(5.64, *a.T))
        self.assertEqual(np.interp(6.5, *b.T), 0)
        s["tracks"][1]["muted"] = True
        self.assertNotIn("handoff", lt.describe(s, 1)["compare"])
