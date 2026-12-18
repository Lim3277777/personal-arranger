import unittest
from types import SimpleNamespace
import numpy as np
import guitar_take as gt
import string_line as gl


from pathlib import Path as FixturePath
from unittest import skipUnless


class Instrumental(unittest.TestCase):
    def test_source_graph(self):
        plan = SimpleNamespace(voice_tracks=[3], lead_track=1, support=[2])
        score = dict(
            tracks=[
                dict(instrument="lead"),
                dict(instrument="clean", notes=[[0, 1, 55, 65]]),
                dict(audio="voice.wav"),
                dict(voice_design=dict(source=5)),
                dict(voice_design=dict(source=3)),
                dict(voice_design=dict(source=7)),
                dict(instrument="vc"),
                dict(name="歌声"),
            ]
        )
        self.assertEqual(gt.routed(score, plan), [6, 7])
        plan.support = [3]
        with self.assertRaises(ValueError):
            gt.routed(score, plan)

    @skipUnless(
        (FixturePath(__file__).parent / "bridge/index.json").is_file(),
        "Optional external fixture: bridge/index.json",
    )
    def test_attacks(self):
        t = np.arange(12000) / gt.S
        a, b = [gt.pick(64, t * 0, 91, i) for i in (0, 1)]
        self.assertTrue(np.isfinite(a).all())
        self.assertFalse(np.allclose(a, b))

    @skipUnless(
        (FixturePath(__file__).parent / "bridge/index.json").is_file(),
        "Optional external fixture: bridge/index.json",
    )
    def test_boundaries(self):
        line = gl.Line(
            at=0.2,
            level_db=-27,
            tail=0.28,
            strokes=[
                gl.Stroke(
                    string=2,
                    tones=[
                        gl.Touch(pitch=64, seconds=0.24, move="pick", force=67),
                        gl.Touch(pitch=65, seconds=0.28, move="hammer", force=79),
                    ],
                )
            ],
        )
        y = gt.solo([line], 2.5, 0.85)
        self.assertGreater(np.std(y[12000:30000]), 0.002)
        self.assertLess(np.max(abs(y[:8500])), 1e-6)
        with self.assertRaises(ValueError):
            gt.solo([line, line], 3, 0.8)

    @skipUnless(
        (FixturePath(__file__).parent / "bridge/index.json").is_file(),
        "Optional external fixture: bridge/index.json",
    )
    def test_repeated_picks(self):
        a = gl.Stroke(
            string=2,
            tones=[
                gl.Touch(pitch=64, seconds=0.3, move="pick", force=78),
                gl.Touch(pitch=65, seconds=0.22, move="hammer", force=86),
            ],
        )
        b = gl.Stroke(
            string=2, tones=[gl.Touch(pitch=65, seconds=0.3, move="pick", force=78)]
        )
        seen = {}
        self.assertEqual(list(gt.alternates([a, b], seen)), [0, 0])
        self.assertEqual(list(gt.alternates([a], seen)), [1])
        self.assertEqual(list(gt.alternates([a])), [0])
        soft = a.model_copy(deep=True)
        soft.tones[1].force = 54
        x, y = [gt.attack(st, 0.25, 0.18, False) for st in (a, soft)]
        j = round(0.30 * gt.S)
        np.testing.assert_allclose(x[: j - 500], y[: j - 500], atol=0.0001)
        self.assertGreater(np.linalg.norm(x[j : j + 1000] - y[j : j + 1000]), 0.01)

    def test_continuous_damping(self):
        def fade(d, f):
            a, b = [
                gl.Stroke(
                    string=2,
                    tones=[gl.Touch(pitch=64, seconds=t, move="pick", force=v)],
                )
                for t, v in ((d, 70), (0.4, f))
            ]
            return gt.damping(a, b)

        np.testing.assert_allclose(fade(0.519, 72), fade(0.521, 72), atol=0.01)
        np.testing.assert_allclose(fade(0.3, 79), fade(0.3, 80), atol=0.07)
        self.assertGreater(fade(0.95, 90)[1], fade(0.18, 65)[1] + 0.5)

    @skipUnless(
        (FixturePath(__file__).parent / "bridge/index.json").is_file(),
        "Optional external fixture: bridge/index.json",
    )
    def test_impulse_and_tail(self):
        y = gt.load_speaker(np.r_[np.zeros(12), 1.0])
        np.testing.assert_allclose(y[12:], gt.speaker(), atol=1e-6)
        self.assertTrue(np.isfinite(y).all())
        self.assertAlmostEqual(np.linalg.norm(y), 1.0, places=5)
        x = np.zeros((gt.S, 2))
        x[0] = 1
        dry = gt.room(x.copy(), 0.0, 0.0)
        wet = gt.room(x.copy(), 0.0, 0.05)
        self.assertLess(np.max(abs(dry[gt.S // 4 :])), 0.00001)
        self.assertAlmostEqual(np.max(abs(wet[gt.S // 4 :])), 0.05, places=5)

    def test_new_take_keeps_older_folder(self):
        from pathlib import Path
        import tempfile

        with tempfile.TemporaryDirectory() as td:
            parent = Path(td)
            first = gt.destination(parent)
            first.mkdir()
            gt.destination(parent).symlink_to(parent / "absent")
            self.assertEqual(gt.destination(parent).name, "吉他试听 3")
            self.assertTrue(first.is_dir())

    @skipUnless(
        (FixturePath(__file__).parent / "bridge/index.json").is_file(),
        "Optional external fixture: bridge/index.json",
    )
    def test_anchored_motion(self):
        import guitar_motion as motion

        a = gl.Stroke(
            string=2, tones=[gl.Touch(pitch=62, seconds=0.3, move="pick", force=58)]
        )
        b = gl.Stroke(
            string=2,
            tones=[
                gl.Touch(pitch=65, seconds=0.44, move="pick", force=99),
                gl.Touch(pitch=62, seconds=0.32, move="pull", force=55),
            ],
        )
        line = gl.Line(at=0.4, level_db=-24, tail=0.33, strokes=[a, b, a])
        points, peak = motion.schedule(line)
        self.assertEqual(peak, 1)
        self.assertGreater(points[1], 0.30)
        self.assertAlmostEqual(points[-1], 1.36)
        self.assertTrue((np.diff(points) > 0).all())
        y = gt.solo([line], 2.5, 0.81, playing="phrase")
        self.assertTrue(np.isfinite(y).all())
        self.assertGreater(np.std(y[53000:61000]), 0.001)
        np.testing.assert_array_equal(y, gt.solo([line], 2.5, 0.81, playing="phrase"))
        self.assertFalse(np.allclose(y, gt.solo([line], 2.5, 0.81, playing="classic")))

    def test_bend_release(self):
        import guitar_motion as motion

        st = gl.Stroke(
            string=2,
            vibrato=0,
            tones=[
                gl.Touch(pitch=n, seconds=0.35, move=k, force=80)
                for n, k in [(67, "pick"), (69, "bend"), (67, "return")]
            ],
        )
        curve, _ = motion.contour(st, np.arange(1100) * 0.001, 1, True, False)
        self.assertAlmostEqual(curve[500], 69, places=2)
        self.assertAlmostEqual(curve[950], 67, places=2)
        self.assertLess(np.max(np.abs(np.diff(curve))), 0.06)

    def test_pick_decay(self):
        import guitar_motion as motion
        from scipy.signal import fftconvolve

        held = gl.Stroke(
            string=3, tones=[gl.Touch(pitch=60, seconds=1.0, move="pick", force=72)]
        )
        line = gl.Line(at=0, level_db=-24, tail=0.3, strokes=[held])
        t = np.arange(round(1.3 * gt.S)) / gt.S
        x = np.sin(2 * np.pi * 235 * t) + 0.48 * np.sin(2 * np.pi * 2300 * t)
        np.testing.assert_array_equal(x, motion.pick_decay(x, line, 0.0))
        y = motion.pick_decay(x, line, 1.18)
        np.testing.assert_array_equal(x[:1100], y[:1100])
        low = fftconvolve(y, motion._PICK_LOW, mode="same")
        high = y - low
        self.assertLess(np.std(y[28000:33000]), 0.65 * np.std(y[1200:3600]))
        self.assertLess(np.std(high[28000:33000]) / np.std(low[28000:33000]), 0.34)
        self.assertGreater(np.std(y[40000:44000]), 0.10)
        fast = x * np.exp(-3.5 * t)
        after = motion.pick_decay(fast, line, 1.18)
        self.assertGreater(np.std(after[28000:33000]), 0.84 * np.std(fast[28000:33000]))
        with self.assertRaises(ValueError):
            motion.pick_decay(x[:12000], line, 1)
        with self.assertRaises(ValueError):
            motion.pick_decay(x, line, -1)

    def test_decay_clock_is_per_pick(self):
        import guitar_motion as motion

        n = gl.Touch(pitch=62, seconds=0.50, move="pick", force=72)
        bend = gl.Touch(pitch=64, seconds=0.50, move="bend", force=72)
        one = gl.Line(
            at=0, level_db=-24, tail=0.3, strokes=[gl.Stroke(string=3, tones=[n, bend])]
        )
        two = gl.Line(
            at=0, level_db=-24, tail=0.3, strokes=[gl.Stroke(string=3, tones=[n])] * 2
        )
        t = np.arange(round(1.3 * gt.S)) / gt.S
        x = np.sin(2 * np.pi * 253 * t)
        cont = motion.pick_decay(x, one, 1.18)
        repeat = motion.pick_decay(x, two, 1.18)
        self.assertGreater(
            np.std(repeat[23600:25700]), 1.25 * np.std(cont[23600:25700])
        )
        self.assertTrue(np.isfinite(repeat).all())
