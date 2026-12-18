import tempfile, unittest, os
from pathlib import Path
from unittest.mock import patch
import numpy as np
import soundfile as sf
import splice_bank as sp, sound_scene as sc, mix_audit as ma, mixdesk as md

S = 44100


class Workflow(unittest.TestCase):
    def test_palette(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(os.environ, PHRASEWEAVE_SPLICE=tmp),
        ):
            p = Path(tmp)
            t = np.arange(S) / S
            for name, f in [("Oud_soft", 400), ("Oud_sharp", 4600), ("Oud_Loop", 500)]:
                sf.write(p / (name + ".wav"), np.sin(2 * np.pi * f * t) * 0.4, S)
            (p / "oud_link.wav").symlink_to(p / "Oud_soft.wav")
            hits = sp.search("拨弦", 1, "bright")["local"]
            self.assertEqual(len(hits), 2)
            self.assertEqual(hits[0]["sample"], "splice/Oud_sharp.wav")
            for bad in (
                "splice/../x.wav",
                "splice/oud_link.wav",
                "splice//outside.wav",
            ):
                with self.assertRaises(ValueError):
                    sc.one_shot(bad)
            score = dict(title="demo", bpm=100, duration=3, meter=[4, 4], tracks=[])
            spec = sc.Layer(
                tone="sample",
                root=60,
                db=-26,
                notes=[(0.2, 0.5, 60, 80)],
                sample=hits[0]["sample"],
                expected_sha256=hits[0]["sha256"],
            )
            sc.add(score, [spec], [])
            x = np.zeros((S * 3, 2), "f")
            sc.play(x, score["tracks"][0], [], [])
            self.assertGreater(np.std(x), 0.001)
            sf.write(p / "Oud_sharp.wav", np.cos(2 * np.pi * 440 * t) * 0.2, S)
            with self.assertRaises(ValueError):
                sc.play(x, score["tracks"][0], [], [])
            with self.assertRaises(ValueError):
                sc.add(score, [spec], [])

    def test_window(self):
        x = np.tile(
            (0.12 * np.sin(2 * np.pi * 2000 * np.arange(S * 6) / S))[:, None], (1, 2)
        )
        y = x.copy()
        y[: 3 * S] *= 0.5
        y[3 * S :] *= 2
        m = next(h for h in ma.assess(y, x, [], 0) if h["hz"] == [1600, 3600])
        self.assertGreaterEqual(m["dominant_at"], 3)
        self.assertLess(m["review_at"], 3)
        self.assertGreater(m["overlap_windows"], 100)
        key = x.copy()
        key[: 2 * S] = key[4 * S :] = 0
        strip = md.Strip(hz=2000, dynamic=2, onset=-39, attack=14, release=132)
        z = sum(md.process(x, strip, key)[0] for _ in range(2))
        for a, b, db in [(0.4, 1.9, 0), (2.5, 3.5, 2), (5.2, 5.9, 0)]:
            cut = slice(round(a * S), round(b * S))
            self.assertAlmostEqual(
                20 * np.log10(np.std(2 * x[cut]) / np.std(z[cut])), db, places=2
            )
