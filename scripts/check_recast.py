import tempfile
import unittest
from pathlib import Path
import numpy as np
import reaper_export
import recast
import signal_voice


class Recast(unittest.TestCase):
    def test_independent_numbering(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for title in ["新编曲一", "新编曲一 V15", "新编曲二", "新编曲二 V1"]:
                (root / title).mkdir()
            self.assertEqual(reaper_export.numbered(root), "新编曲一 V16")
            self.assertEqual(reaper_export.numbered(root, "新编曲二 V1"), "新编曲二 V2")

    def test_combined_fades(self):
        a = np.array([[0, 1], [0.5, 0.1], [1, 1]])
        times = np.linspace(0, 1, 2000)
        line = recast.multiply(a, [(0, -120), (0.8, 0), (1, 0)], 1)
        exact = np.interp(times, *a.T) * np.minimum(1, times / 0.8)
        np.testing.assert_allclose(np.interp(times, *line.T), exact, atol=0.000101)
        with self.assertRaises(ValueError):
            recast.multiply(None, [(0, 0), (1, 10)], 1)

    def test_reprint(self):
        for k in ("wire", "ribbon"):
            t = dict(
                synthesis=dict(seed=4, voice=k, gain=0.1),
                notes=[[0.03, 0.3, 76, 80], [0.33, 0.6, 71, 79]],
            )
            x = signal_voice.perform(t, 88200)
            self.assertTrue(0.02 < abs(x).max() < 0.99)
            self.assertLess(abs(x[:1000]).max(), 1e-6)
            np.testing.assert_allclose(x, signal_voice.perform(t, 88200), atol=1e-6)
