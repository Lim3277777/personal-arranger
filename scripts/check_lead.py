from unittest import TestCase
import numpy as np
import soundfile as sf
from tempfile import TemporaryDirectory
from pathlib import Path
import foreground as fg, lead, performance


from pathlib import Path as FixturePath
from unittest import skipUnless


class Playing(TestCase):
    @skipUnless(
        (FixturePath(__file__).parent / "green/index.json").is_file(),
        "Optional external fixture: green/index.json",
    )
    def test_left_hand(self):
        notes = [
            [0.03, 0.24, 69, 88],
            [0.27, 0.25, 71, 76],
            [0.52, 0.26, 69, 79],
            [1.2, 0.35, 73, 80],
        ]
        t = dict(
            amp="lead", instrument="lead", notes=notes, flow=dict(rests=[[0.81, 1.18]])
        )
        original = [n[:] for n in notes]
        r = lead.enable(t)
        self.assertEqual(r["finger_contacts"], 2)
        self.assertFalse(lead.enable(t)["changed"])
        x = np.zeros((88200, 2), "f")
        performance.play(x, t)
        self.assertEqual(t["notes"], original)
        self.assertFalse(x[36000:50000].any())
        y = lead.amp(x)
        lead.settle(y, t)
        self.assertTrue(np.isfinite(y).all())
        self.assertGreater(y[10500:13400].std(), 0.05)
        z = np.zeros_like(x)
        performance.play(z, t)
        np.testing.assert_array_equal(x, z)

    @skipUnless(
        (FixturePath(__file__).parent / "green/index.json").is_file(),
        "Optional external fixture: green/index.json",
    )
    def test_sample_lengths(self):
        for key in lead.index():
            y, d = lead.take(key)
            self.assertTrue(np.isfinite(y).all() and abs(d) < 0.3)
        v = lead.play_sample("hard", 75, np.full(44100 * 7, 75.0))
        self.assertTrue(v[-10000:].std() > 0.1)

    def test_protect_chords(self):
        with self.assertRaises(ValueError):
            lead.enable(
                dict(
                    amp="lead",
                    instrument="lead",
                    notes=[[0, 0.3, 69, 88], [0, 0.3, 71, 76]],
                )
            )

    def test_curves(self):
        s = dict(duration=5, tracks=[{}, dict(audio="a")])
        cue = fg.Cue(tracks=[1], start=1, end=2, db=3)
        self.assertEqual(fg.apply(s, [cue]), [1])
        self.assertEqual(fg.apply(s, [cue]), [])
        with self.assertRaises(ValueError):
            fg.apply(s, [cue, cue])
        with self.assertRaises(ValueError):
            fg.apply(s, [fg.Cue(tracks=[2], start=1, end=2, db=1)])

    def test_section(self):
        with TemporaryDirectory() as f:
            s = dict(
                duration=4, stem_names="plain", tracks=[dict(name="a"), dict(name="b")]
            )
            for name in ["a", "b"]:
                x = np.ones((44100 * 4, 2), "f") * 0.1
                if name == "a":
                    x[44100:88200] = 0
                sf.write(Path(f) / (name + ".wav"), x, 44100)
            r = fg.report(s, Path(f), 1, 4)
            self.assertEqual(r["answer_spaces"], [[1, 2]])
            self.assertEqual(r["sections"][0]["voice_minus_backing_db"], [0, 0, 0])
