import unittest
import tempfile
from pathlib import Path
import numpy as np
import soundfile as sf
import ear
import phrase_core as pc
import reaper_media as rm
import refrain
import score_session

S = pc.S


from pathlib import Path as FixturePath
from unittest import skipUnless


class TestHearing(unittest.TestCase):
    def setUp(self):
        self.s = dict(
            bpm=120,
            duration=8,
            title="新编曲一",
            tracks=[
                dict(name="钢琴", instrument="pf", notes=[[0.5, 0.3, 60, 80]]),
                dict(name="人声", audio="Media/人声.wav"),
                dict(name="电吉他", instrument="clean", notes=[], muted=True),
            ],
        )
        self.plan = refrain.Plan(
            snapshot=pc.digest(self.s),
            intent="句尾接唱",
            name="合成器",
            entries=[
                dict(
                    at=1,
                    durations=[0.67, 0.64, 0.55],
                    pitches=[69, 73, 72],
                    pressure=[62, 81, 72],
                    level_db=-30,
                )
            ],
            comparisons=[[0, 4]],
        )

    def test_probe(self):
        a = ear.probe("HLLHHL", 2)
        self.assertEqual(a.shape[1], 2)
        self.assertGreater(np.std(a[round(0.8 * S) : round(0.95 * S)]), 0.1)
        self.assertRaises(ValueError, ear.probe, "HHHHHH", 2)

    def test_blind_aa(self):
        t = np.arange(2 * S) / S
        x = np.stack([np.sin(440 * np.pi * t)] * 2, 1).astype("f") * 0.25
        y = x * 0.5
        z, stats = ear.pair(x, y, "AA")
        np.testing.assert_array_equal(z[: len(x)], z[-len(x) :])
        self.assertAlmostEqual(stats["trim_db"][0], -6, delta=0.15)
        self.assertEqual(stats["trim_db"][1], 0)
        r, _ = ear.pair(x, y, "BA", False)
        self.assertAlmostEqual(
            pc.db(r[-len(x) :]) - pc.db(r[: len(x)]), 6.02, delta=0.01
        )
        self.assertRaises(ValueError, ear.pair, x, y, "AC")
        self.assertRaises(ValueError, ear.pair, x, np.zeros_like(y))

    def test_answer(self):
        s, lanes, scopes, x = refrain.layer(Path("safe"), self.s, self.plan)
        self.assertEqual(self.plan.snapshot, pc.digest(self.s))
        self.assertEqual(len(s["tracks"]), 4)
        self.assertAlmostEqual(pc.db(x[S : round(2.86 * S)]), -30, delta=0.05)
        self.assertLess(abs(x[6 * S :]).max(), 1e-6)
        self.assertTrue(s["tracks"][-1]["cc"])
        self.assertEqual(list(score_session.sequence(s)[1]), [1, 4])
        for sec in (1.67, 2.31):
            t = round(sec * S)
            self.assertGreater(pc.db(x[t - 440 : t + 440]), -50)

    def test_guards(self):
        for i in [2, 3]:
            test = self.plan.model_copy(
                update=dict(
                    rides=[pc.Ride(track=i, points=[(1, 0), (1.5, -1), (2, 0)])]
                )
            )
            self.assertRaises(ValueError, refrain.material, self.s, test)
        self.plan.entries[0].pitches.pop()
        self.assertRaises(ValueError, refrain.material, self.s, self.plan)
        self.plan.snapshot = "outdated"
        self.assertRaises(ValueError, refrain.material, self.s, self.plan)

    def test_masks(self):
        with tempfile.TemporaryDirectory() as tmp:
            v = rm.Placed(Path(tmp) / "人声.wav")
            x = np.full((S * 5, 2), 0.1, "f")
            x[S : 3 * S] = 0
            sf.write(v, x, S)
            v.gain = 1
            v.total = v.frames = len(x)
            v.muted = False
            v.offset = 0
            found = ear.gaps(self.s, [v, v], 2, 1.5)["pauses"]
            self.assertEqual([(x["start"], x["end"]) for x in found], [(1, 3)])

    @skipUnless(
        (FixturePath(__file__).parent / "../assets/nmp.onnx").is_file(),
        "Optional external fixture: ../assets/nmp.onnx",
    )
    def test_note_recovery(self):
        x = np.zeros((S * 3, 2), "f")
        t = np.arange(S) / S
        x[S : 2 * S] = (0.1 * np.sin(880 * np.pi * t) * np.sin(np.pi * t))[:, None]
        found = ear.check(x, x, None, [[1, 1, 69, 64], [1, 1, 71, 64]], 0)
        self.assertEqual(found["distinct_in_mix"], [1])
        self.assertEqual(found["without"], [])
