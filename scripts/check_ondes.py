from unittest import TestCase
import numpy as np, ondes


class VoiceTests(TestCase):
    def test_continuity(self):
        t = dict(notes=[[0.1, 0.6, 64, 66], [0.7, 0.5, 69, 81], [1.5, 0.35, 65, 52]])
        self.assertEqual(len(ondes.phrases(t)), 2)
        ondes.controls(t)
        self.assertEqual(t["pitch_bends"][-1][1], 0)
        self.assertEqual(t["cc"][-1][2], 0)
        x = np.zeros((2 * 44100, 2), "f")
        ondes.play(x, t)
        self.assertTrue(np.isfinite(x).all())
        self.assertFalse(x[:4300].any())
        self.assertGreater(x[30500:31200].std(), 0.1)

    def test_protect(self):
        with self.assertRaises(ValueError):
            ondes.controls(dict(notes=[[0.2, 0.6, 60, 55], [0.7, 0.2, 61, 25]]))


class PhraseTests(TestCase):
    def test_joins_and_pause(self):
        import synth_touch as st

        t = dict(
            instrument="ondes",
            notes=[
                [0.2, 0.5, 60, 65],
                [0.7, 0.5, 67, 88],
                [1.2, 0.4, 69, 79],
                [1.8, 0.45, 60, 55],
            ],
        )
        s = dict(tracks=[t], duration=3)
        changed = st.shape(s, 1, 0, 2.5, "reed")
        self.assertEqual(changed, dict(phrases=2, crossfades=1, steps=1))
        line = ondes.phrases(t)[0]
        times, pitch, env = st.motion(line, 44100, "reed")
        dry = st.motion(line, 44100, "reed", True)
        self.assertGreater(np.min(pitch[(times > 0.7) & (times < 0.71)]), 66.8)
        self.assertLess(np.max(pitch[(times > 0.69) & (times < 0.7)]), 60.2)
        self.assertGreater(np.std(dry[abs(times - 0.70) < 0.018]), 0.15)
        self.assertTrue(np.isfinite(dry).all())
        self.assertEqual(t["cc"][-1][2], 0)
        self.assertEqual(t["pitch_bends"][-1][1], 0)
        with self.assertRaises(ValueError):
            st.shape(s, 1, 0.5, 2.5, "air")

    def test_pulse_has_body(self):
        import sound_scene as sc

        x = np.zeros((44100 * 3, 2), "f")
        sc.play(
            x,
            dict(
                voice_design=dict(tone="drift", tempo=120), notes=[[0.25, 2.5, 55, 66]]
            ),
            [],
            [],
        )
        self.assertLess(abs(x[:10500]).max(), 1e-7)
        rms = np.std(x[44100:88200].reshape(20, -1), axis=1)
        self.assertGreater(rms.min(), rms.max() * 0.38)
        self.assertLess(rms.min(), rms.max() * 0.95)

    def test_saved_position(self):
        import tempfile, reaper_export as rp, continuity as c, soundfile as sf
        from pathlib import Path

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "a.RPP"
            (p.parent / "Media").mkdir()
            s = dict(tracks=[dict(name="音色")], duration=2, stem_names="plain")
            sf.write(p.parent / "Media/音色.wav", np.ones((44100, 2), "f") * 0.5, 44100)
            p.write_text(
                '<REAPER_PROJECT 0.1 "7.86" 0\n  MASTER_VOLUME 1 0 -1 -1 1\n'
                + rp.item("音色", False, 0.5, 22050, 44100)
                + ">\n"
            )
            f = c.printed(s, p)[0]
            y = c.read_mix(s, f, 22000, 22100)
            self.assertTrue((y[:50] == 0).all())
            self.assertTrue((y[50:] == 0.25).all())
            self.assertTrue((c.read_mix(s, f, 70000, 80000) == 0).all())
            p.write_text(p.read_text().replace("Media/", "../"))
            with self.assertRaises(ValueError):
                c.printed(s, p)

    def test_solo_default_and_partial_revision(self):
        from unittest.mock import patch
        import music_mcp as m, synth_touch

        s = dict(tracks=[], duration=4)
        with (
            patch.object(m, "get", return_value=(None, s)),
            patch.object(m, "draft", return_value="draft"),
        ):
            m.write_ribbon_solo(
                "a",
                "合成器",
                [
                    (0.2, 0.3, 60, 80),
                    (0.5, 0.41, 67, 96),
                    (1.4, 0.4, 64, 66),
                    (2, 0.7, 62, 83),
                ],
            )
        t = s["tracks"][0]
        self.assertEqual(t["synth_touch"][0]["colour"], "reed")
        synth_touch.shape(s, 1, 1, 1.9, "air")
        self.assertEqual(
            [synth_touch.mode(t, line) for line in ondes.phrases(t)],
            ["reed", "air", "reed"],
        )
