import unittest

import numpy as np
import guitar_take as g
import guitar_sweep as sweep


from pathlib import Path as FixturePath
from unittest import skipUnless


class Articulation(unittest.TestCase):
    @skipUnless(
        (FixturePath(__file__).parent / "bridge/index.json").is_file(),
        "Optional external fixture: bridge/index.json",
    )
    def test_contacts(self):
        for force in (51, 89):
            for pitch in range(40, 77):
                with self.subTest(force=force, pitch=pitch):
                    pair = [g.pick(pitch, np.zeros(16000), force, k) for k in (0, 1)]
                    self.assertFalse(np.array_equal(*pair))
                    for y in pair:
                        level = abs(y[: round(0.10 * g.S)])
                        self.assertTrue(np.isfinite(y).all())
                        self.assertGreater(level.max(), 0.01)
                        self.assertLess(
                            np.argmax(level > 0.165 * level.max()), 0.003 * g.S
                        )

    @skipUnless(
        (FixturePath(__file__).parent / "green/index.json").is_file(),
        "Optional external fixture: green/index.json",
    )
    def test_stop(self):
        st = sweep.Sweep(
            track=15,
            at=0.2,
            hold=1.73,
            frets=[-1, 0, 2, 2, 1, 0],
            way="down",
            spread=0.07191,
            force=81,
            ring=0.192,
        )
        a, b, c, d = [
            sweep.string_sound(g, st, 2, 60, 0.94, 0.5, 0, kind)
            for kind in ("repick", "choke", "shift", "release")
        ]
        for y in (a, b, c, d):
            np.testing.assert_allclose(
                y[: round(0.24 * g.S)], a[: round(0.24 * g.S)], atol=1e-6
            )
            self.assertLess(abs(y[-1]), 0.001)

        def energy(y):
            return np.linalg.norm(y[round(0.475 * g.S) : round(0.485 * g.S)])

        self.assertGreater(energy(a), energy(b))
        self.assertGreater(energy(b), energy(c))
        self.assertGreater(energy(c), energy(d) * 2)
