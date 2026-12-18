"""Exercise the writer with original synthetic guides, including actual temporary bounces."""

import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

import bandwriter as bw
import ensemble
import mido
import numpy as np
import performance
import soundfile as sf
import studio


def original():
    line = [[60, 64, 67, 64], [57, 60, 64, 60], [59, 62, 67, 71], [60, 64, 67, 72]]
    melody = [
        [2 * j + i * 0.5, 0.48, p, 80]
        for j, pp in enumerate(line)
        for i, p in enumerate(pp)
    ]
    return dict(
        title="旋律",
        bpm=120,
        seed=13,
        duration=9.5,
        tracks=[dict(name="钢琴", instrument="pf", notes=melody)],
    )


def varied():
    score = dict(title="乐段", bpm=128, seed=48, tracks=[], bars=6)
    chords = ["Dbmaj7", "Ab/C", "Bbm9", "Gbadd9", "Absus4", "Db"]
    sections = [
        dict(bar=1, style="soft", energy=0.34),
        dict(bar=3, style="pocket"),
        dict(bar=5, style="drive", energy=0.9),
    ]
    report = bw.write(score, chords, sections)
    return score, report


class Check(unittest.TestCase):
    def test_guide(self):
        score = original()
        before = deepcopy(score["tracks"])
        report = bw.write(score)
        self.assertEqual(before, score["tracks"][:1])
        self.assertEqual(report["tracks"][0], "钢琴 2")
        self.assertEqual(report["chords"], ["C", "Am", "G", "C"])
        self.assertEqual(report["melody_track"], 1)
        self.assertEqual(report["feel"]["sources"]["keys"], [2])
        self.assertGreater(report["guitar"]["legato"], 2)
        performance.groups(score["tracks"][2])
        json.dumps([score, report], allow_nan=False)

    def test_auto_selection(self):
        score = original()
        score["tracks"].insert(
            0,
            dict(
                name="钢琴 2", instrument="pf", notes=[[1, 1, 57, 70], [1, 1, 60, 72]]
            ),
        )
        score["tracks"].insert(0, dict(name="音频", audio="unused.wav"))
        self.assertRaises(ValueError, bw.write, score, melody_track=2)
        report = bw.write(score)
        self.assertEqual(report["melody_track"], 3)
        self.assertEqual(report["tracks"][0], "钢琴 3")

    def test_sections(self):
        score, report = varied()
        self.assertEqual(varied(), (score, report))
        self.assertEqual(report["chords"][1], "Ab/C")
        self.assertEqual(report["feel"]["sections"][-1], (7.5, "drive"))
        self.assertEqual(report["guitar"]["mode"], "strum")
        self.assertEqual(len(score["tracks"]), 4)
        self.assertTrue(all("." not in tr["name"] for tr in score["tracks"]))
        self.assertEqual(score["tracks"][2]["notes"][2][2] % 12, 0)
        stats = ensemble.report(score)
        self.assertGreater(stats["kick_bass_pairs"], 8)
        self.assertGreater(stats["distinct_strum_widths"], 3)

    def test_styles(self):
        for style in bw.ENERGY:
            for bpm in (5.5, 12, 60, 126.27, 480):
                score = dict(bpm=bpm)
                chords = ["F#m7b5", "B7", "Em", "C#dim7", "D/F#", "A5"]
                bw.write(score, chords, style=style, amount=0.95)
                for tr in score["tracks"]:
                    self.assertTrue(studio.notes(tr))
                    self.assertTrue(
                        all(t + d <= score["duration"] for t, d, *_ in tr["notes"])
                    )
                if style != "drive":
                    performance.groups(score["tracks"][1])

    def test_invalid_atomic(self):
        for options in (
            dict(chords=[]),
            dict(chords=["H7"]),
            dict(chords="Am"),
            dict(style="unknown"),
            dict(amount=1.2),
            dict(melody_track=0),
            dict(sections=[dict(bar=0)]),
            dict(sections=[dict(bar=5)]),
            dict(sections=[dict(bar=1, energy=2)]),
            dict(sections=[dict(bar=1), dict(bar=1)]),
        ):
            score = original()
            self.assertRaises(ValueError, bw.write, score, **options)
            self.assertEqual(score, original())
        for score in (
            dict(bpm=90, meter=[3, 4]),
            dict(bpm=120, bars=2),
            dict(bpm=120, source_tempos_us=[[2, 600000]]),
        ):
            self.assertRaises(ValueError, bw.write, score, ["Dm"])

    def test_print_length(self):
        score = dict(
            bpm=120,
            duration=4,
            tracks=[dict(name="人声", audio="v.wav", printed_source={"gain": 1})],
        )
        self.assertRaises(ValueError, bw.write, score, ["G", "G7", "C"])
        bw.write(score, ["G7", "C"])
        self.assertEqual(score["duration"], 4)
        self.assertNotIn("ensemble", score)

    def test_render(self):
        guide = original()
        bw.write(guide)
        pocket = dict(title="切分", bpm=123, seed=6)
        bw.write(pocket, ["Em7", "A9", "Dmaj7"], style="pocket")
        for score in [varied()[0], guide, pocket]:
            with tempfile.TemporaryDirectory() as raw:
                folder = Path(raw)
                report = studio.render(folder / "score.json", folder, score)
                self.assertLess(report["sum_error"], 1e-5)
                self.assertTrue(0.01 < report["peak"] <= 0.851)
                midi = mido.MidiFile(folder / (score["title"] + ".mid"), charset="utf8")
                self.assertEqual(
                    [tr.name for tr in midi.tracks[-4:]],
                    [tr["name"] for tr in score["tracks"][-4:]],
                )
                self.assertTrue((folder / (score["title"] + ".m4a")).stat().st_size)
                for tr in score["tracks"]:
                    audio, sr = sf.read(folder / "stems" / (tr["name"] + ".wav"))
                    self.assertEqual(audio.shape, (round(score["duration"] * sr), 2))
                    self.assertGreater(np.std(audio), 0.001)
                print(
                    score["title"],
                    "peak",
                    report["peak"],
                    "sum_error",
                    report["sum_error"],
                    "events",
                    [len(tr["notes"]) for tr in score["tracks"]],
                    flush=True,
                )


if __name__ == "__main__":
    unittest.main(verbosity=2)
