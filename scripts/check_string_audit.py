from unittest import TestCase
import tempfile
from pathlib import Path
import numpy as np
import soundfile as sf
import guitar_take as g
import guitar_sweep as sw
import guitar_motion as gm
import string_line as gl
import string_audit as sa
from reaper_media import S


from pathlib import Path as FixturePath
from unittest import skipUnless


class ArticulationAudit(TestCase):
    def test_not_three_pick_attacks(self):
        e = sw.Sweep(
            track=15,
            at=0.15,
            hold=0.6,
            force=75,
            spread=0.042,
            frets=[-1, -1, -1, 2, 1, 0],
            way="up",
        )
        t = dict(
            strums=[e.model_dump()],
            notes=[[round(float(at), 6), 0.4, p, 70] for _, p, at, _ in sw.events(e)],
        )
        self.assertEqual(len(sa.gestures(t)[0]), 1)
        self.assertEqual(sa.gestures(t)[0][0][-1], "up")

    def test_repeated_attack(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "aa.wav"
            w = np.zeros((S, 2))
            for i in [0, 22050]:
                w[i : i + 6615] = np.random.default_rng(3).normal(0, 0.1, (6615, 2))
            sf.write(f, w, S)
            y = sa.audit(dict(notes=[[0, 0.3, 64, 72], [0.5, 0.3, 64, 70]]), f)
            self.assertEqual(len(y["repeated_attacks"]), 1)
            sf.write(f, w * 0, S)
            self.assertEqual(
                sa.audit(dict(notes=[[0, 0.3, 64, 72], [0.5, 0.3, 64, 70]]), f)[
                    "repeated_attacks"
                ],
                [],
            )

    def test_hold(self):
        t = np.arange(1600) * 0.001
        st = gl.Stroke(
            string=2,
            vibrato=0,
            tones=[gl.Touch(move="pick", pitch=64, seconds=0.81, force=60)],
        )
        a, l = gm.contour(st, t, 1, False, True, 0)
        b, r = gm.contour(st, t, 1, False, True)
        self.assertAlmostEqual(a[950] - b[950], 0.45)
        np.testing.assert_array_equal(l, r)
        with self.assertRaises(ValueError):
            g.solo([], 2, 0.6, release_cents=[102])

    @skipUnless(
        (FixturePath(__file__).parent / "bridge/index.json").is_file(),
        "Optional external fixture: bridge/index.json",
    )
    def test_no_cap(self):
        t = dict(instrument="power", notes=[[0.1, 3.4, 40, 83]])
        a = g.backing(t, 4, -30)
        b = g.backing(t, 4, -30, legacy=True)
        self.assertGreater(
            np.std(a[round(S * 3.31) : round(S * 3.43)]),
            2 * np.std(b[round(S * 3.31) : round(S * 3.43)]),
        )

    @skipUnless(
        (FixturePath(__file__).parent / "alternates/index.json").is_file(),
        "Optional external fixture: alternates/index.json",
    )
    def test_alternate(self):
        for n in g.clean_bank():
            x, y = [
                g.clean_pick("soft", int(n), np.zeros(12000), 60, i) for i in (0, 1)
            ]
            self.assertTrue(np.isfinite(y).all())
            self.assertGreater(np.std(y), 0.01)
            self.assertFalse(np.allclose(x, y))
