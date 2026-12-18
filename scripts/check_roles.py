from unittest import TestCase
from pathlib import Path
import tempfile
import numpy as np
import soundfile as sf
import space_cues, lead_roles, lead, daw


from pathlib import Path as FixturePath
from unittest import skipUnless


class RoleCheck(TestCase):
    def test_tails(self):
        x = np.zeros((88200, 2), "f")
        space_cues.play(
            x,
            [
                ["reverse", 1.2, 1, 60, -30, 0, 0],
                ["glass", 1.3, 0.5, 76, -30, 0.3, -22],
                ["breath", 0.2, 0.9, 40, -32, 0, -5],
            ],
        )
        self.assertTrue(np.isfinite(x).all())
        self.assertGreater(np.std(x), 0.0001)
        self.assertFalse(x[:8800].any() or x[80000:].any())
        with self.assertRaises(ValueError):
            space_cues.validate([["reverse", 0.3, 1, 60, -30, 0, 0]], 2)

    @skipUnless(
        (FixturePath(__file__).parent / "green/index.json").is_file(),
        "Optional external fixture: green/index.json",
    )
    def test_performance(self):
        tr = dict(
            amp="lead",
            instrument="lead",
            notes=[
                [0.03, 0.24, 69, 88],
                [0.27, 0.25, 71, 76],
                [0.52, 0.26, 69, 79],
                [1.2, 0.35, 73, 80],
            ],
            flow=dict(rests=[[0.81, 1.18]]),
        )
        lead.enable(tr)
        anchors = lead_roles.simplify(tr)
        self.assertLess(len(anchors), 4)
        tr["answer_notes"] = anchors
        x = np.zeros((88200, 2), "f")
        lead_roles.play(x, tr)
        self.assertFalse(x[36000:50000].any())
        self.assertTrue(x[:34000].any())
        for rows in (
            [[0.03, 0.96, 69, 84]],
            [[0.03, 0.4, 72, 80]],
            [[0.03, 0.7, 69, 70], [0.27, 0.25, 71, 75]],
        ):
            with self.assertRaises(ValueError):
                lead_roles.part(tr, rows)
        self.assertEqual(len(tr["notes"]), 4)

    def test_staging(self):
        with tempfile.TemporaryDirectory() as td:
            import reaper_export

            b = Path(td) / "demo.RPP"
            b.write_text(
                '<REAPER_PROJECT 0.1 "7.86" 0\n  MASTER_VOLUME 1 0 -1 -1 1\n'
                + reaper_export.item("a", True, 10 ** (-8 / 20), 0, 44100)
                + ">\n"
            )
            d = b.parent / "Media"
            d.mkdir(parents=True)
            sf.write(d / "a.wav", np.full((44100, 2), 0.5, "f"), 44100, "PCM_24")
            score = dict(
                stem_names="plain",
                duration=1,
                tracks=[dict(name="a", muted=True)],
            )
            r = daw.measure(score, b)
            self.assertFalse(r["live_mixer_verified"])
            a = r["tracks"][0]
            self.assertEqual(a["stored_peak_dbfs"], -6.02)
            self.assertEqual(a["peak_dbfs"], -14.02)
            self.assertEqual(a["suggested_file_change_db"], 0.0)

    def test_off_does_not_resurface_in_midi(self):
        import studio, mido

        with tempfile.TemporaryDirectory() as td:
            f = Path(td) / "take.mid"
            t = dict(instrument="lead", notes=[[0.3, 0.3, 69, 70]], muted=True)
            studio.midi(
                f,
                dict(
                    bpm=120,
                    tracks=[
                        t,
                        dict(
                            t, instrument="pf", muted=False, notes=[[0.1, 0.2, 55, 64]]
                        ),
                    ],
                ),
            )
            self.assertEqual(
                [
                    e.note
                    for e in mido.MidiFile(f)
                    if e.type == "note_on" and e.velocity
                ],
                [55],
            )
            self.assertEqual(t["notes"][0][2], 69)
