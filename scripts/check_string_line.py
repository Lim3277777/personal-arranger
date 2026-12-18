import unittest
import numpy as np
import mido, io
import performance_review as qa, string_line as g, score_session, refrain, lead


from pathlib import Path as FixturePath
from unittest import skipUnless


class Guitar(unittest.TestCase):
    def test_long_solo_review_omits_rests_and_silent_takes(self):
        import review

        stroke = g.Stroke(
            string=1,
            tones=[
                g.Touch(pitch=69, seconds=0.2, move="pick", force=64),
                g.Touch(pitch=71, seconds=0.7, move="bend", force=75),
            ],
        )
        lines = [
            g.Line(at=t, level_db=-23, strokes=[stroke]).model_dump() for t in (0, 2, 4)
        ]
        tr = {
            "performance": "recorded_contacts",
            "string_lines": lines,
            "guitar_rests": [[0, 1]],
        }
        audio = np.ones((6 * g.S, 2), "f") * 0.02
        audio[4 * g.S :] = 0
        self.assertEqual(
            review.sustain_review(tr, audio),
            [{"at": 2.2, "move": "bend", "pitch": 71, "seconds": 0.7}],
        )

    def setUp(self):
        self.st = g.Stroke(
            string=1,
            tones=[
                g.Touch(pitch=p, seconds=0.24, move=op, force=70)
                for p, op in [
                    (69, "pick"),
                    (71, "hammer"),
                    (73, "bend"),
                    (71, "return"),
                    (69, "pull"),
                ]
            ],
        )
        self.l = g.Line(at=0.2, level_db=-27, strokes=[self.st])
        self.plan = g.GuitarPlan(
            snapshot="test",
            track=1,
            intent="return",
            lines=[self.l],
            comparisons=[(0.0, 2.0)],
        )
        self.t = g.score("吉他", self.plan)

    def test_solo_requires_no_chord_doubles(self):
        import ensemble_session

        track = dict(self.t, strums=[], solo_arc={"start": 0, "end": 3})
        self.assertEqual(ensemble_session.role(track), "lead")

    def test_solo_rejects_collisions_and_cut_releases(self):
        from lead_arc import Solo

        for lines, end in (([self.l, self.l], 4), ([self.l], 1.6)):
            with self.assertRaises(ValueError):
                Solo(support=1, start=0, end=end, lines=lines)

    @skipUnless(
        (FixturePath(__file__).parent / "bridge/index.json").is_file(),
        "Optional external fixture: bridge/index.json",
    )
    def test_solo_replay_retains_the_same_string(self):
        import lead_arc

        a = lead_arc.Solo(support=1, start=0, end=3, lines=[self.l])
        x = lead_arc.play(a.lines, 0, 3, a.drive)
        saved = dict(self.t, solo_arc=dict(start=0, end=3, drive=a.drive))
        left, right, y = lead_arc.prepare_render(saved)
        self.assertEqual((left, right), (0, 3 * g.S))
        self.assertGreater(np.max(abs(x)), 0.01)
        self.assertTrue(np.allclose(x, y, rtol=0, atol=1e-6))
        self.assertEqual(np.max(abs(y[-1])), 0.0)

    def test_invalid(self):
        for pos, pitch in [(0, 60), (1, 68), (2, 75), (3, 72)]:
            st = self.st.model_copy(deep=True)
            st.tones[pos].pitch = pitch
            with self.assertRaises(ValueError):
                g.validate(st)
        with self.assertRaises(ValueError):
            lead.enable(self.t)

    def test_grouped(self):
        data, rows = score_session.sequence(dict(tracks=[self.t], duration=3, bpm=120))
        t = mido.MidiFile(file=io.BytesIO(data), charset="utf8").tracks[1]
        self.assertEqual(sum(e.type == "note_on" and e.velocity > 0 for e in t), 1)
        self.assertEqual(
            [x.value for x in t if x.type == "control_change" and x.control == 6], [12]
        )
        bends = [e.pitch for e in t if e.type == "pitchwheel"]
        self.assertEqual(bends[-1], 0)
        self.assertGreater(max(bends), 2500)
        self.assertGreater(len(rows[1]), 200)

    @skipUnless(
        (FixturePath(__file__).parent / "green/index.json").is_file(),
        "Optional external fixture: green/index.json",
    )
    def test_audio(self):
        y = np.zeros((3 * g.S, 2), "f")
        g.play(y, self.t)
        self.assertTrue(np.isfinite(y).all())
        self.assertLess(abs(y).max(), 1)
        self.assertTrue(all(r["passed"] for r in qa.guitar(self.t, y)))
        y[:] = 0
        self.assertFalse(any(r["passed"] for r in qa.guitar(self.t, y)))
        with self.assertRaises(ValueError):
            g.play(y, dict(self.t, string_lines=self.t["string_lines"] * 2))

    def test_control(self):
        a = [[0, 0], [1, -1], [2, 0]]
        b = [[2, 0], [3, -2], [4, 0]]
        self.assertEqual(len(refrain.combine_envelopes(a, b)), 5)
        with self.assertRaises(ValueError):
            refrain.combine_envelopes(a, a)

    def test_return(self):
        l = self.t["string_lines"][0]
        v = np.zeros((5 * g.S, 2), "f")
        v[2 * g.S : 3 * g.S] = 0.2
        report = qa.replies([l, dict(l, at=2.3)], v)
        self.assertEqual(report[0]["picks_over_voice"], [])
        self.assertEqual(report[1]["picks_over_voice"], [2.3])
        self.assertEqual(report[1]["prior_three_note_intervals_at"], [0.2])
        self.assertEqual(
            qa.tally({str(i): {"passed": True} for i in range(8)})["verified_percent"],
            80,
        )
        self.assertFalse(qa.hits(dict(notes=[]), v, "hat")["passed"])


class ContactTests(unittest.TestCase):
    def test_original_decay_bounds(self):
        import live_string as live

        np.testing.assert_allclose(
            live.fall(np.array([0, 0.075, 0.475, 0.975, 3.0])), [0, 0, -4, -8.2, -8.2]
        )

    @skipUnless(
        (FixturePath(__file__).parent / "green/index.json").is_file(),
        "Optional external fixture: green/index.json",
    )
    def test_contact_and_bend(self):
        import live_string as live

        st = g.Stroke(
            string=4,
            tones=[
                g.Touch(pitch=n, seconds=0.27, move=m, force=73)
                for n, m in (
                    (57, "pick"),
                    (60, "hammer"),
                    (62, "bend"),
                    (60, "return"),
                    (57, "pull"),
                )
            ],
        )
        y = live.voice(st, 1.0, 0.36, False)
        self.assertTrue(np.all(np.isfinite(y)))
        self.assertGreater(np.std(y[: g.S]), 0.05)
        self.assertLess(np.std(y[-450:]), 0.005)
        self.assertFalse(np.allclose(y, g.note(st, 1.0, 0.36, False)))
        np.testing.assert_array_equal(y, live.voice(st, 1.0, 0.36, False))

    @skipUnless(
        (FixturePath(__file__).parent / "green/index.json").is_file(),
        "Optional external fixture: green/index.json",
    )
    def test_long_note(self):
        import live_string as live

        st = g.Stroke(
            string=2, tones=[g.Touch(pitch=62, seconds=2.7, move="pick", force=58)]
        )
        self.assertTrue(np.isfinite(live.voice(st, 0.1, 1.29, False)).all())
