"""Regression coverage for scoped updates, real REAPER save conventions and listening."""

import copy
import tempfile
import unittest
from pathlib import Path
import numpy as np
import soundfile as sf
import phrase_core as pc
import phrase_studio as ps
import score_session as ss
import reaper_media as media


class PhraseCase(unittest.TestCase):
    def setUp(self):
        self.s = {
            "bpm": 120,
            "duration": 4,
            "title": "新编曲一",
            "tracks": [
                {
                    "name": "钢琴",
                    "instrument": "pf",
                    "notes": [[0.5, 0.4, 60, 70], [1, 0.3, 64, 82]],
                },
                {
                    "name": "电吉他",
                    "instrument": "pf",
                    "muted": True,
                    "notes": [[1, 0.4, 60, 55]],
                },
            ],
        }
        self.key = pc.digest(self.s)
        self.mod = pc.NoteEdit(note_id="n1", velocity=50)

    def test_snapshot(self):
        self.assertRaises(
            ValueError, pc.revise, self.s, "stale", 1, 0, 2, [self.mod], []
        )
        self.assertRaises(
            ValueError, pc.revise, self.s, self.key, 1, 0.6, 2, [self.mod], []
        )
        self.assertRaises(
            ValueError, pc.revise, self.s, self.key, 1, 0, 2, [self.mod] * 2, []
        )
        self.assertRaises(
            ValueError, pc.revise, self.s, self.key, 2, 0, 2, [self.mod], []
        )
        out, tracks, _ = pc.revise(self.s, self.key, 1, 0, 2, [self.mod], [])
        self.assertEqual(tracks, [1])
        self.assertEqual(out["tracks"][0]["notes"][0][3], 50)
        self.assertEqual(self.key, pc.digest(self.s))

    def test_gain(self):
        t = {"ride_db": [[0, 1], [4, -1]]}
        pts = [[1, 0], [2, 3], [3, 0]]
        pc.adjust(t, pts, 0, 4)
        self.assertEqual(t["ride_db"], [[0, 1], [1, 0.5], [2, 3], [3, -0.5], [4, -1]])
        self.assertRaises(ValueError, pc.adjust, t, [[0, 0], [1, 1], [2, 1]], 0, 4)
        self.assertAlmostEqual(ss.envelope(pts)[-1][1], 1)

    def test_session(self):
        _, rows = ss.sequence(self.s)
        self.assertEqual(list(rows), [1])
        text = "  TEMPO 120 4 4 0\n  <TEMPOENVEX\n    ACT 1 -1\n  >\n" + ss.guide(
            self.s, rows
        )
        text = text.replace("c0 00\n", "c0 00 00\n").replace("90 3c 46", "90 3c 32")
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "制作.RPP"
            p.write_text(text)
            self.assertEqual(
                ss.diff(p, self.s, 1, 0, 2)["edits"],
                [{"note_id": "n1", "velocity": 50}],
            )
            for bad in [
                text.replace("ACT 1 -1", "PT 0 90 0"),
                text.replace("LOOP 0", "LOOP 1"),
                text.replace("c0 00", "c0 03"),
            ]:
                p.write_text(bad)
                self.assertRaises(ValueError, ss.diff, p, self.s, 1, 0, 2)

    def test_coverage(self):
        t = copy.deepcopy(self.s["tracks"][0])
        t["notes"] = t["notes"][:1] * 8
        self.assertEqual(pc.expression(t, 0, 2)["inspect_flat"], ["pf"])
        t["cc"] = [[0.2, 11, 30], [0.8, 11, 80]]
        self.assertFalse(pc.expression(t, 0, 2)["inspect_flat"])

    def test_trace(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = media.Placed(Path(tmp) / "钢琴.wav")
            q = np.arange(4 * pc.S) / pc.S
            y = 0.1 * np.sin(q * 440 * 2 * np.pi) + 0.05 * np.sin(
                q * 7000 * 2 * np.pi
            ) * (q < 2)
            sf.write(f, np.stack([y, y], 1), pc.S, subtype="PCM_24")
            f.muted = False
            f.gain = 1
            f.offset = 0
            f.frames = f.total = len(q)
            found = pc.trace(self.s, [f], 2, 1)
            self.assertEqual(found["events"][0]["tracks"][0]["track"], 1)
            self.assertEqual(ps.audition(self.s, [f], 1, 2, [])[:4], b"RIFF")
