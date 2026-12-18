import unittest
from unittest.mock import patch
import numpy as np
from types import SimpleNamespace
import listening_lab as lab


class ListeningTests(unittest.TestCase):
    def test_roles(self):
        tracks = [SimpleNamespace(muted=False)] * 2
        s = dict(duration=10, tracks=[{}, {}])

        def mix(f, a, b, include=None):
            return np.ones((b - a, 2)) * (0.2 if include else 0.6)

        with patch.object(lab.pc, "mix", mix):
            t = lab.checkpoints(s, tracks, [1], 2, [0, 5])
            self.assertIsNone(t["windows"][0]["before"])
            seg = [
                lab.audition(s, tracks, [1], 1, 4, k)
                for k in ["mix", "solo", "without"]
            ]
            np.testing.assert_allclose(seg[0], seg[1] + seg[2])
            with self.assertRaises(ValueError):
                lab.checkpoints(s, tracks, [1], 1, [5])
