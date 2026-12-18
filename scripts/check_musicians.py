"""Performance regression tests. No user projects, network or saved bounces."""

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
import numpy as np
import soundfile as sf
import musicians as m
import guitar_touch
import performance
import workbench as wb
import sound
import studio


def song():
    return dict(
        title="合奏测试",
        bpm=120,
        duration=5,
        story=[dict(at=0, lead=1), dict(at=2, lead=2)],
        tracks=[
            dict(
                name="电吉他",
                instrument="lead",
                amp="lead",
                notes=[
                    [0, 0.35, 65, 76],
                    [0.35, 0.4, 67, 85],
                    [0.75, 0.45, 69, 72],
                    [2, 0.5, 71, 88],
                ],
                flow=dict(
                    strokes=[
                        dict(
                            at=0,
                            moves=["pick", "hammer", "slide"],
                            stop="ring",
                            string=1,
                        ),
                        dict(at=2, moves=["pick"], stop="damp", string=1),
                    ],
                    rests=[[1.4, 1.95]],
                ),
            ),
            dict(
                name="长笛",
                instrument="fl",
                notes=[[0, 1.5, 72, 80], [2, 0.7, 76, 80], [2.7, 0.6, 74, 80]],
            ),
            dict(
                name="镲",
                instrument="hat",
                notes=[[i * 0.25, 0.1, 42, 72, "hat"] for i in range(12)]
                + [[3.4, 0.12, 64, 60, "arp"]],
            ),
            dict(
                name="小提琴",
                instrument="vn",
                notes=[[0, 0.5, 66, 72], [0.5, 0.5, 68, 78], [1, 0.5, 71, 84]],
            ),
        ],
    )


class Players(TestCase):
    def test_boundaries(self):
        s = song()
        r = m.shape(s)
        wb.check(s)
        tr = s["tracks"][0]
        self.assertEqual(r["guitars"][1]["finger_changes"], 2)
        self.assertNotEqual(tr["notes"][1][0], 0.35)
        groups = performance.groups(tr)
        self.assertAlmostEqual(groups[0][2], 1.2)
        self.assertEqual(groups[1][1][0][0], 2)
        self.assertEqual(groups[1][0]["stop"], "damp")
        self.assertEqual(tr["flow"]["rests"], [[1.4, 1.95]])
        self.assertGreater(max(v for t, v in tr["focus_db"]), 0)
        self.assertLess(min(v for t, v in tr["focus_db"]), 0)
        self.assertRaises(ValueError, m.shape, s)

    def test_protect(self):
        s = song()
        t = s["tracks"][1]
        t["cc"] = [[0.0, 11, 85], [1.0, 11, 95]]
        s["tracks"].append(dict(name="人声", audio="external.wav", db=-15))
        copy = deepcopy(s)
        m.shape(s)
        m.arc(s, 0, 4, [-100, 0] * 4)
        self.assertEqual(t["cc"], copy["tracks"][1]["cc"])
        self.assertEqual(s["tracks"][-1], copy["tracks"][-1])
        self.assertLessEqual(max(abs(v) for _, v in t["scene_db"]), 2.5)
        self.assertRaises(ValueError, m.arc, s, 1, 6, [1] * 8)
        self.assertRaises(ValueError, m.arc, s, 1, 4, [float("nan")] * 8)

    def test_colour(self):
        src = np.ones((44100, 2), dtype="f")
        soft = m.colour(src, "pf", 32, 1)
        hard = m.colour(src, "pf", 113, 1)
        self.assertGreater(hard[-1, 0], soft[-1, 0])
        self.assertTrue((src == 1).all())
        self.assertEqual(
            guitar_touch.source(
                65, "lead", 78, dict(rep=0, musicians=0.85, connected=True)
            ),
            guitar_touch.source(
                65, "lead", 78, dict(rep=1, musicians=0.85, connected=True)
            ),
        )

    def test_fretted(self):
        u = np.arange(22050) / sound.s
        g = dict(musicians=0.9, rank=0, string=1, seed=10)
        self.assertTrue((m.finger(u, [[0, 0.5, 64, 80]], g, False) == 0).all())
        a = m.finger(u, [[0, 0.5, 65, 80]], g, False)
        self.assertGreater(a.std(), 0.005)
        np.testing.assert_array_equal(a, m.finger(u, [[0, 0.5, 65, 80]], g, False))

    def test_phrases(self):
        s = song()
        m.shape(s)
        g, w, d, b = s["tracks"]
        self.assertTrue(b["bow"])
        self.assertEqual({1, 11}, {e[1] for e in b["cc"]})
        self.assertTrue(w["breath_cc"])
        self.assertGreater(len({v for _, c, v in w["cc"]}), 2)
        self.assertGreater(len({e[3] for e in d["notes"][:-1]}), 3)
        self.assertEqual(d["notes"][-1], [3.4, 0.12, 64, 60, "arp"])
        other = song()
        m.shape(other)
        self.assertEqual(s, other)

    def test_bounce(self):
        s = song()
        m.shape(s)
        wb.check(s)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            studio.render(root / "source.json", root, s)
            a = m.transitions(s, root / "stems")
            self.assertEqual(a[0]["legato"], 2)
            y, _ = sf.read(next((root / "stems").glob("*电吉他.wav")))
            self.assertLess(abs(y[65000:83000]).max(), 1e-6)
            ref = m.reference(next(root.glob("*.wav")), 0, 4)
            self.assertEqual(len(ref["relative_arc_db"]), 8)
            self.assertLessEqual(ref["contrast"], 1.15)
            self.assertRaises(ValueError, m.reference, next(root.glob("*.wav")), 50, 4)
