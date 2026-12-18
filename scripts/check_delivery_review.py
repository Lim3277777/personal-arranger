from unittest import TestCase
from tempfile import TemporaryDirectory
from pathlib import Path
import numpy as np
import delivery_review as dr, stage_brass


class Gate(TestCase):
    def setUp(self):
        self.rounds = [
            dict(
                stage=k,
                revision="A",
                start=0,
                end=8,
                heard="reviewed",
                **{"pass": True},
            )
            for k in dr.ROUNDS
        ]

    def test_open_issue_blocks(self):
        self.assertTrue(dr.decide("A", 8, self.rounds, [])["ready"])
        problem = dict(start=1, end=2, problem="late", revision="A", resolved=True)
        self.assertFalse(dr.decide("A", 8, self.rounds, [problem])["ready"])
        problem.update(change="rescore", recheck="listened")
        self.assertTrue(dr.decide("A", 8, self.rounds, [problem])["ready"])
        problem["resolved"] = False
        self.assertFalse(dr.decide("A", 8, self.rounds, [problem])["ready"])

    def test_changed_take_invalidates(self):
        self.assertFalse(dr.decide("B", 8, self.rounds, [])["ready"])
        next(r for r in self.rounds if r["stage"] == "full_playback")["end"] = 7
        self.assertFalse(dr.decide("A", 8, self.rounds, [])["ready"])
        with TemporaryDirectory() as f:
            p = Path(f) / "stem.wav"
            p.write_bytes(b"a")
            before = dr.fingerprint(f)
            p.write_bytes(b"b")
            self.assertNotEqual(dr.fingerprint(f), before)

    def test_lift(self):
        notes = [[n, 0.3, 60 + n % 4 + n // 4, 80] for n in range(8)]
        s = dict(duration=8, tracks=[dict(instrument="vn", notes=notes)])

        def scan():
            return dr.repetition(s, [(0, 4), (4, 8)])["pairs"][0]["pitched"]

        self.assertEqual(scan(), [1])
        notes[6][0] += 0.12
        self.assertEqual(scan(), [])

    def test_drum(self):
        x = np.zeros((9000, 2))
        x[2000] = [0.7, 0.35]
        x[6100] = 0.12
        stage_brass.control_transient(x, 0.32, 44100)
        self.assertLessEqual(x.max(), 0.321)
        self.assertAlmostEqual(x[2000, 0], 2 * x[2000, 1])
        self.assertAlmostEqual(x[6100, 0], 0.12)
        for midi in [28, 48, 65, 76]:
            for func in (stage_brass.strike, stage_brass.bass):
                y = func(midi, 0.6, 99, 44100)
                self.assertTrue(
                    np.isfinite(y).all()
                    and abs(y).max() < 1
                    and abs(y[-1]).max() < 0.004
                )

    def test_sources(self):
        s = dict(
            source_policy="voice_only",
            tracks=[
                dict(instrument="vn", origin="new_score", notes=[[0, 1, 64, 92]]),
                dict(audio="lead.wav", origin="isolated_vocal"),
            ],
        )

        def passed():
            return dr.decide("A", 8, self.rounds, [], s)["ready"]

        self.assertFalse(passed())
        for k in ("sources", "instrumental"):
            self.rounds.append(dict(self.rounds[0], stage=k))
        self.assertTrue(passed())
        self.rounds[-1]["start"] = 1
        self.assertFalse(passed())
        self.rounds[-1]["start"] = 0
        s["tracks"][1]["origin"] = "backing"
        self.assertFalse(passed())
        s["source_policy"] = "authorized_backing"
        self.assertFalse(passed())
        s["source_note"] = "User supplied stems for remix"
        self.assertTrue(passed())
        del s["source_policy"]
        self.assertFalse(passed())

    def test_pluck_drum(self):
        for f in (stage_brass.lute, stage_brass.frame):
            x = f(62, 0.55, 87, 44100)
            self.assertTrue(
                np.isfinite(x).all()
                and np.std(x[:3000]) > 0.03
                and np.std(x[-300:]) < 0.005
            )
            np.testing.assert_equal(x, f(62, 0.55, 87, 44100))
