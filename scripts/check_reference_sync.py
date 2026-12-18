import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import reference_sync as r
import soundfile as sf
import timing_review as tr


class ReferenceTests(unittest.TestCase):
    def test_known_stroke_and_trim(self):
        sr = 44100
        z = np.zeros(sr * 4)
        noise = np.random.default_rng(19).normal(size=3400)
        for t in (0.10, 1.6, 3.1):
            a = round(t * sr)
            z[a : a + len(noise)] = noise
        ref = r.hits(z, sr, 0.1, "snare")
        np.testing.assert_allclose(ref, [0.1, 1.6, 3.1], atol=1 / sr)
        self.assertFalse(
            r.compare(ref, [0, 1.502, 3], 0, 4, trim=0.1, beat=0.75)["review"]
        )

    def test_half_beat(self):
        beat = 60 / 110
        a = np.array([0.5, 2.5, 4.5, 6.5]) * beat
        data = r.compare(a, a - beat / 2, 0, 4, trim=0, beat=beat)
        self.assertEqual((data["on"], data["half_early"]), (0, 4))
        self.assertTrue(data["review"])

    def test_no_evidence_or_double_counting(self):
        self.assertTrue(r.compare([], [], 0, 4, trim=0, beat=0.5)["review"])
        self.assertEqual(r.compare([1, 1.02], [1.01], 0, 4, trim=0, beat=0.5)["on"], 1)
        with self.assertRaises(ValueError):
            r.hits(np.zeros(44100), 44100, 0.1, "kick")

    def test_dense_pattern_and_half_late(self):
        cue = np.arange(0.5, 4, 1.0)
        for actual, state in [
            (cue + 0.25, "half_beat_late"),
            (np.sort(np.r_[cue - 0.25, cue + 0.25]), "check_phase_or_pattern"),
            (cue, "aligned"),
        ]:
            y = np.zeros((tr.S * 4, 2), "f")
            y[np.round(actual * tr.S).astype(int)] = 1
            from types import SimpleNamespace

            f = SimpleNamespace(total=len(y), muted=False, gain=1)
            p = tr.TimingPlan(
                drums=[
                    {
                        "kind": "snare",
                        "beat": 0.5,
                        "start": 0,
                        "end": 4,
                        "track": 1,
                        "anchors": cue.tolist(),
                    }
                ]
            )
            with (
                patch.object(tr.media, "tracks", return_value=[f]),
                patch.object(tr.media, "read", return_value=y),
            ):
                row = tr.inspect(None, "mock", {"duration": 4}, p)["windows"][0]
                self.assertEqual(row["state"], state)
                self.assertEqual(row["review"], state != "aligned")

    def test_internal_gaps_only(self):
        z = np.ones((44100, 2))
        z[:5000] = z[-5000:] = z[10000:11000] = 0
        self.assertEqual(r.interruptions(z, 44100, 2, 0.065), [])
        z[22050:26460] = 0
        a, b = r.interruptions(z, 44100, 2, 0.065)[0]
        self.assertAlmostEqual(a, 2.5, delta=0.006)
        self.assertAlmostEqual(b, 2.6, delta=0.006)
        self.assertIsNone(r.interruptions(z * 0, 44100, 0, 0.065))

    def test_voice_lag_drift_and_unmeasured(self):
        sr = 8000
        x = np.random.default_rng(58).normal(size=(5, sr * 3))
        for offsets, review in [
            ([0] * 5, False),
            ([-30] * 5, True),
            ([0, 4, 8, 12, 16], True),
        ]:
            y = np.concatenate([np.roll(v, k * 8) for v, k in zip(x, offsets)])
            info = r.vocal_offsets(x.flatten(), y, sr, 3.0)
            self.assertEqual(info["review"], review)
            self.assertEqual([pair[1] for pair in info["offsets"]], offsets)
            self.assertAlmostEqual(info["drift_ms"], offsets[-1] - offsets[0])
        info = r.vocal_offsets(x.flatten(), np.zeros(x.size), sr, 0)
        self.assertEqual(info["state"], "unmeasured")
        self.assertTrue(info["review"])

    def test_guarded_reference(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            sf.write(root / "voice.wav", np.ones(1000), 44100)
            self.assertEqual(len(tr.reference(root, "voice.wav")), 1000)
            for name in (
                "../voice.wav",
                "voice.mp3",
                "..\\voice.wav",
                str(root / "voice.wav"),
            ):
                with self.assertRaises(ValueError):
                    tr.reference(root, name)
        with self.assertRaises(ValueError):
            tr.TimingPlan()
        with self.assertRaises(ValueError):
            tr.Drum(track=0, kind="kick", beat=0.5, start=0, end=5, anchors=[1, 2])

    def test_gate_requires_evidence_for_each_flag(self):
        def decide(rows, report):
            return tr.verify({"blockers": [], "revision": "B"}, rows, report, 9)[
                "ready"
            ]

        report = {
            "timing_id": "t",
            "windows": [
                {"start": 2, "end": 5, "review": True},
                {"start": 6, "end": 8, "review": True},
            ],
        }
        row = dict(
            revision="B",
            stage="timing",
            timing_id="t",
            start=0,
            end=9,
            heard="test",
            **{"pass": True},
        )
        self.assertFalse(decide([row], report))
        row.update(decisions={"1": "fill"})
        self.assertFalse(decide([row], report))
        row["decisions"]["2"] = "rest"
        self.assertTrue(decide([row], report))
        for change in (
            {"timing_id": "stale"},
            {"revision": "A"},
            {"end": 7},
            {"end": 10},
        ):
            self.assertFalse(decide([dict(row, **change)], report))
        self.assertFalse(decide([row], None))
        self.assertTrue(decide([dict(row, manual_reason="original composition")], None))


if __name__ == "__main__":
    unittest.main()
