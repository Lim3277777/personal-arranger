import unittest
import numpy as np
import guitar_take as g
import guitar_sweep as gs
import resonance as r
from types import SimpleNamespace


from pathlib import Path as FixturePath
from unittest import skipUnless


class SweepTests(unittest.TestCase):
    def stroke(self, **options):
        return gs.Sweep(
            **(
                dict(
                    track=3,
                    at=0.2,
                    hold=0.6,
                    frets=[-1, 0, 2, 2, 1, 0],
                    way="down",
                    spread=0.05,
                    force=84,
                )
                | options
            )
        )

    def test_order(self):
        for way, strings in [("up", [1, 2, 3, 4, 5]), ("down", [5, 4, 3, 2, 1])]:
            notes = list(gs.events(self.stroke(way=way)))
            self.assertEqual([a[0] for a in notes], strings)
            self.assertEqual(sorted(a[1] for a in notes), [45, 52, 57, 60, 64])
            self.assertAlmostEqual(notes[-1][2] - notes[0][2], 0.05)
            self.assertTrue(np.all(np.diff([n[2] for n in notes]) > 0))

    def test_limits(self):
        for option in [
            dict(frets=[0, -1, 2, 2, 1, 0]),
            dict(frets=[1, 9, 3, 2, 1, 0]),
            dict(hold=0.05),
        ]:
            with self.assertRaises(ValueError):
                self.stroke(**option)
        with self.assertRaises(ValueError):
            gs.track(g, [self.stroke(), self.stroke(at=0.21)], 0, g.S, "clean", -29, 0)

    @skipUnless(
        (FixturePath(__file__).parent / "green/index.json").is_file(),
        "Optional external fixture: green/index.json",
    )
    def test_release(self):
        def sound(**kw):
            return gs.track(g, [self.stroke(**kw)], 0, g.S, "clean", -29, 0)

        y = sound()
        self.assertTrue(np.all(np.isfinite(y)))
        self.assertLess(abs(y[:7500]).max(), 1e-5)
        self.assertGreater(
            y[16000:24000].std(), 4 * sound(mute=True)[16000:24000].std()
        )
        self.assertGreater(
            sound(ring=0.18)[36000:40000].std(), sound(ring=0)[36000:40000].std()
        )

    def test_routing(self):
        spec = SimpleNamespace(
            strums=[self.stroke()], lead_track=1, support=[2], band_window="solo"
        )
        with self.assertRaises(ValueError):
            gs.perform(g, spec, 0, g.S, {2: "clean"})
        spec.lead_track = 3
        spec.lines = [SimpleNamespace(at=0.4, strokes=[])]
        with self.assertRaises(ValueError):
            gs.perform(g, spec, 0, g.S, {2: "clean"})

    def test_energy(self):
        a = r.evolve(1, 10, 0.5)
        b = r.evolve(a, 10, 0.5)
        self.assertAlmostEqual(float(b), 0.1)
        self.assertLess(r.evolve(1, 10, 0.5, damping=2), a)
        self.assertAlmostEqual(float(r.evolve(0, 0, 0.5, drive=2)), 1)
        with self.assertRaises(ValueError):
            r.evolve(1, -1, 1)

    def test_models(self):
        y = r.inspect("guitar", -1, 64)
        self.assertTrue(all(np.diff(y["dry_guitar_db"]) < 0))
        self.assertGreater(r.inspect("arco", 1)["energy_db"][-1], 1)
        self.assertLess(r.inspect("pizz", -1)["energy_db"][-1], -1)
        with self.assertRaises(ValueError):
            r.inspect("guitar", None, 91)
