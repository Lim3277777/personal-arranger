"""Quick regression checks, using made-up notes, the installed libraries and temporary audio."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np
import soundfile as sf
import mido
import groove
import ingest
import phrasing as ph
import continuity as ct
import notes_index as notes
import studio
import sound as fx


class Check(unittest.TestCase):
    def test_guitar_gestures(self):
        import performance as p

        tr = dict(
            amp="lead",
            notes=[
                [0, 0.498, 64, 85],
                [0.5, 0.5, 66, 80],
                [1, 0.498, 65, 72],
                [1.5, 0.45, 65, 78],
                [2, 0.5, 67, 76],
            ],
        )
        self.assertEqual(
            [g["moves"] for g in p.plan(tr)],
            [["pick", "hammer", "pull"], ["pick"], ["pick"]],
        )
        tr["flow"]["rests"] = [[0.498, 0.5]]
        self.assertRaises(ValueError, p.groups, tr)
        self.assertEqual(len(p.plan(tr)), 4)
        tr["flow"]["strokes"][1]["moves"][1] = "hammer"
        self.assertRaises(ValueError, p.groups, tr)

    def test_ride(self):
        import performance as p

        src = np.ones((44100, 2), dtype="float32") * 0.12
        y = src.copy()
        cv = [[0, 0], [0.34, -6], [0.5, 3], [0.99, 0]]
        p.ride(y, dict(ride_db=cv))
        self.assertLess(y[15000, 0], 0.062)
        self.assertGreater(y[22050, 0], 0.16)
        y *= 0.71
        p.ride(y, dict(audio="print.wav", printed_source=dict(ride_db=cv, gain=0.71)))
        self.assertTrue(np.allclose(src, y))
        self.assertRaises(ValueError, p.curve, [[0.5, 0], [0.501, 1]], 1)

    def test_guitar_and_dynamics_prints(self):
        import performance as p

        tr = dict(
            name="电吉他 1",
            instrument="lead",
            amp="lead",
            notes=[[0, 0.5, 64, 72], [0.5, 0.5, 66, 80]],
        )
        p.plan(tr)
        with TemporaryDirectory() as raw:
            folder = Path(raw)
            f = folder / "电吉他 1.wav"
            x = np.ones((44100, 2), dtype="float32") * 0.12
            x[22050:] *= 2
            sf.write(f, x, 44100, "FLOAT")
            s = dict(stem_names="plain", tracks=[tr], duration=1, bpm=120)
            self.assertAlmostEqual(
                ct.story(s, folder, 0.5, 0.25)["mix"]["change_db"], 6.02, places=1
            )
            self.assertEqual(p.inspect(tr, f)["flag_count"], 0)
            x[21610:22490] = 0
            sf.write(f, x, 44100, "FLOAT")
            self.assertEqual(p.inspect(tr, f)["flag_count"], 1)
            self.assertRaises(ValueError, ct.story, s, folder, 0.1, 0.25)

    def test_clean_repick_and_chords(self):
        import performance as p

        tr = dict(
            amp="glass", notes=[[0, 0.51, 69, 69, "clean"], [0.5, 0.6, 64, 55, "swell"]]
        )
        self.assertEqual(len(p.plan(tr)), 2)
        tr["notes"][0][1] = 0.68
        self.assertRaises(ValueError, p.plan, tr)

    def test_grid(self):
        base = dict(duration=300, bpm=120)
        self.assertEqual(ct.time_at(base, 114), 226)
        self.assertEqual(ct.time_at(dict(base, meter=[6, 8]), 2, 3), 2)
        with self.assertRaises(ValueError):
            ct.time_at(base, 0)
        with self.assertRaises(ValueError):
            ct.time_at(base, 1, 5)
        with self.assertRaises(ValueError):
            ct.time_at(base, 151)

    def test_held_notes(self):
        t = dict(
            name="a",
            notes=[[1, 0.99, 40, 70], [1.99, 0.41, 39, 60], [2.2, 0.31, 41, 80]],
        )
        r = ct.measure(dict(duration=10, bpm=120, tracks=[t]), None, 2)["tracks"][0]
        self.assertEqual((r["attacks"], r["held_at_start"]), (1, 1))

    def test_only_written_sustain(self):
        tr = {
            "name": "a",
            "instrument": "power",
            "amp": "crunch",
            "notes": [
                [0, 0.75, 40, 73],
                [0.01, 0.74, 47, 58],
                [1, 0.75, 43, 60],
                [2, 0.76, 45, 60, "mute"],
                [3, 0.73, 40, 65],
                [4, 0.74, 45, 65],
                [5, 0.74, 48, 65],
            ],
        }
        self.assertEqual(ph.connect(tr, 120), 0)
        tr["flow"] = dict(guitar=True, sustain=[[0, 3.9]], rests=[[3.96, 3.99]])
        ph.validate(tr, 6)
        self.assertEqual(ph.connect(tr, 120), 2)
        self.assertEqual(
            [e[1] for e in tr["notes"]], [0.998, 0.988, 0.75, 0.76, 0.73, 0.74, 0.74]
        )
        self.assertEqual(ph.connect(tr, 120), 0)
        tr["flow"]["rests"] = [[0.91, 0.98]]
        with self.assertRaises(ValueError):
            ph.validate(tr, 6)

    def test_kit_and_rest(self):
        s = dict(
            duration=3,
            bpm=120,
            tracks=[
                dict(
                    name="Drums",
                    instrument="hat",
                    notes=[
                        [0, 0.14, 42, 48],
                        [0.5, 0.14, 42, 55],
                        [1.5, 0.12, 42, 61],
                        [2, 0.15, 42, 44],
                    ],
                    flow={"anchors": [[0, 2, 0.5, "hat"]], "rests": [[2, 2.5]]},
                ),
                dict(name="Clock", instrument="hat", notes=[[0.511, 0.26, 42, 63]]),
            ],
        )
        r = ct.audit(s)
        for k in (
            "missing_authored_pulses",
            "events_in_authored_rests",
            "paired_hat_attacks",
        ):
            self.assertEqual(r[k]["count"], 1)
        x = np.ones((3 * fx.s, 2), "f")
        ph.after_fx(x, s["tracks"][0])
        self.assertEqual(abs(x[2 * fx.s : round(2.5 * fx.s)]).max(), 0)
        self.assertAlmostEqual(float(x[2 * fx.s - 1, 0]), 0, places=6)
        self.assertTrue(0 < x[2 * fx.s - 2700, 0] < 1)

    def test_right_articulation(self):
        with TemporaryDirectory() as t:
            file = Path(t) / "swing.mid"
            ev = [
                [0, 0.1, 51, 67],
                [0.5, 0.13, 44, 55],
                [1, 0.1, 49, 63],
                [1.5, 0.1, 37, 59],
                [2, 0.08, 39, 56],
            ]
            studio.midi(
                file,
                dict(
                    title="test",
                    bpm=120,
                    tracks=[dict(name="kit", instrument="ride", notes=ev)],
                ),
            )
            self.assertEqual(
                [n[4] for n in ingest.read_midi(file)["tracks"][0]["notes"]],
                ["ride", "pedhat", "cy", "rim", "clap"],
            )
            self.assertTrue(
                all(e.channel == 9 for e in mido.MidiFile(file) if e.type == "note_on")
            )
        z = groove.close_hats(
            [(0, 0.08, 46, 72, "openhat", 0), (0.225, 0.15, 44, 47, "pedhat", 0)]
        )
        self.assertAlmostEqual(z[0][1], 0.225)
        for k in groove.PROGRAMS:
            if k in groove.FILES and not groove.ROOT.is_dir():
                continue
            x = groove.note(k, 48, 0.32, 71)
            self.assertTrue(np.isfinite(x).all() and x.std() > 0.0001)

    def test_bad_stem_refused(self):
        with TemporaryDirectory() as t:
            sf.write(Path(t) / "01 test.wav", np.zeros((16000, 1)), 16000)
            with self.assertRaises(ValueError):
                ct.printed(dict(duration=1, tracks=[{"name": "test"}]), Path(t))

    def test_chinese_queries(self):
        for q, doc in [
            ("爵士一点，别把吉他每个音都拉长", "styles.md"),
            ("参考唐达，鼓别停但给人声留空间", "tat-tong.md"),
            ("哼一句", "production.md"),
            ("听起来断断续续", "continuity.md"),
            ("人性与机械", "emotion.md"),
        ]:
            self.assertIn(doc, [r["reference"] for r in notes.search(q, 3)["sections"]])


class BandCheck(unittest.TestCase):
    def score(self):
        return dict(
            title="Check",
            bpm=120,
            duration=4,
            seed=65,
            tracks=[
                dict(
                    name="弦",
                    instrument="vc",
                    notes=[[0, 0.96, 48, 66], [1, 0.93, 50, 81], [2.5, 0.62, 52, 60]],
                ),
                dict(
                    name="鼓",
                    instrument="kick",
                    notes=[
                        [0, 0.3, 36, 85],
                        [0.5, 0.28, 38, 73, "sn"],
                        [2, 0.3, 36, 88],
                    ],
                    flow={"anchors": [[0, 3, 2, "kick"]]},
                ),
                dict(
                    name="钢琴",
                    instrument="pf",
                    notes=[[0, 0.3, 61, 55], [0, 0.3, 70, 81]],
                ),
                dict(
                    name="贝斯",
                    instrument="low",
                    notes=[[0, 1.80, 38, 88], [2, 0.7, 40, 70]],
                ),
                dict(
                    name="吉他",
                    amp="crunch",
                    instrument="power",
                    notes=[[0, 0.91, 45, 80], [0.007, 0.88, 52, 75]],
                ),
                dict(name="人声", audio="test.wav"),
            ],
        )

    def test_keep_origins(self):
        import ensemble as e

        s = self.score()
        t = e.core_view(s)
        self.assertEqual(len(t["tracks"]), 4)
        for tr in t["tracks"]:
            self.assertEqual(s["tracks"][tr["take_seed"]]["name"], tr["name"])
        self.assertNotIn("take_seed", s["tracks"][1])
        s["tracks"].pop(4)
        self.assertRaises(ValueError, e.core_view, s)

    def test_replay(self):
        import ensemble as e

        s = self.score()
        q = self.score()
        e.select_band(s, "soft", 0.9, [[2, "drive"]])
        e.select_band(q, "soft", 0.9, [[2, "drive"]])
        self.assertEqual(s, q)
        self.assertEqual(s["tracks"][0], self.score()["tracks"][0])
        self.assertEqual(s["tracks"][-1], self.score()["tracks"][-1])
        self.assertEqual(ct.audit(s, None)["missing_authored_pulses"]["count"], 0)
        self.assertRaises(ValueError, e.feel, s)
        self.assertRaises(ValueError, e.feel, self.score(), "wrong")
        self.assertRaises(ValueError, e.feel, dict(self.score(), meter=[3, 4]))
        self.assertEqual(e.report(s)["kick_bass_pairs"], 2)

    def test_bows(self):
        import bowing

        s = self.score()
        r = bowing.arrange(s)
        self.assertEqual(r[1]["legato"], 1)
        tr = s["tracks"][0]
        self.assertTrue(tr["notes"][0][1] > 1)
        self.assertLess(tr["notes"][1][1], 1.1)
        self.assertEqual(set(j for t, j, v in tr["cc"]), {1, 11})
        self.assertRaises(ValueError, bowing.arrange, s)
        tr = self.score()["tracks"][0]
        tr["bow_breaks"] = [0.99]
        self.assertEqual(bowing.plan(tr, 0.5, 4, [], 1)["legato"], 0)

    def test_cc_render(self):
        import bowing, copy

        s = self.score()
        bowing.arrange(s)
        tr = s["tracks"][0]

        def get_y(control, dyn):
            t = copy.deepcopy(tr)
            t["cc"] = [[0, 1, dyn], [0, 11, control]]
            y = np.zeros((4 * fx.s, 2), np.float32)
            bowing.play(y, t, studio.notes(t))
            return y

        a = get_y(100, 40)
        self.assertTrue(np.allclose(0.5 * a, get_y(50, 40), atol=1.0e-6))
        self.assertLess(np.corrcoef(a.ravel(), get_y(100, 110).ravel())[0, 1], 0.85)
        with TemporaryDirectory() as d:
            f = Path(d) / "check.mid"
            studio.midi(f, s)
            self.assertEqual(
                {
                    m.control
                    for m in mido.MidiFile(f, charset="utf8")
                    if m.type == "control_change"
                },
                {1, 11},
            )

    def test_varied_take(self):
        import ensemble

        obj = ensemble.Kit([])
        a, b = (obj.note("sn", 0, 0.25, 80) for _ in range(2))
        self.assertFalse(np.array_equal(a, b))
        for name in sorted(ensemble.ACOUSTIC):
            for vel in (22, 47, 70, 104):
                x = ensemble.Kit([(0, 0.125, 42, vel, name, 0)]).note(
                    name, 0, 0.125, vel
                )
                self.assertGreater(abs(x).max(), 0.005)

    def test_drums_link(self):
        import ensemble

        with TemporaryDirectory() as d:
            folder = Path(d)
            rows = []
            tracks = []
            y = np.zeros((44100, 2), "f")
            y[500:14000] = 0.23
            for i in range(2):
                rows.append({"file": str(i) + ".wav"})
                sf.write(folder / rows[-1]["file"], y * (i + 1), 44100, "FLOAT")
                tracks.append(dict(instrument="kick", flow={"live_kit": True}))
            mix = 3 * y
            r = ensemble.drum_bus(folder, rows, dict(tracks=tracks, ensemble={}), mix)
            a, b = [sf.read(folder / x["file"])[0] for x in rows]
            self.assertTrue(np.allclose(a + b, mix, atol=1e-6))
            self.assertTrue(np.allclose(2 * a, b))
            self.assertTrue(0 < r["maximum_reduction_db"] <= 4)

    def test_landing(self):
        import ensemble

        with TemporaryDirectory() as d:
            folder = Path(d)
            s = self.score()
            s.update(stem_names="plain", tracks=s["tracks"][:2])
            for i, tr in enumerate(s["tracks"]):
                sf.write(
                    folder / (tr["name"] + ".wav"),
                    np.full((176400, 2), 0.01 * (i + 1), "f"),
                    44100,
                    "FLOAT",
                )
            self.assertAlmostEqual(
                ensemble.last_note(s, folder, 1, 3)["landing"]["relative_db"],
                -6.02,
                places=1,
            )

    def test_retrieval(self):
        self.assertEqual(
            notes.search("四大件", 1)["sections"][0]["reference"], "ensemble.md"
        )


if __name__ == "__main__":
    unittest.main()
