"""Offline checks with synthesized signals only. No DAW or recordings needed."""

import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import mido
import numpy as np
import soundfile as sf

import ensemble_timing as et
from reaper_media import S, Placed


def demo():
    # One beat map drives the MIDI and both dry renders. Only pre-roll differs.
    grid = [[0, 0], [0.75, 0.762], [1, 1], [1.5, 1.491], [2.5, 2.5]]
    notes = [
        [et.phrase_clock(t, grid), 0.18, p, v]
        for t, p, v in [
            (0.25, 65, 66),
            (0.75, 62, 91),
            (1.125, 67, 78),
            (1.5, 63, 72),
            (2, 70, 88),
        ]
    ]
    score = dict(duration=2.5, tracks=[dict(name="test", notes=notes)])
    midi = mido.MidiFile(ticks_per_beat=960)
    track = midi.add_track()
    track.append(mido.MetaMessage("set_tempo", tempo=500000))
    now = 0
    audio = np.zeros((2, round(S * score["duration"])))
    for n, (at, d, p, v) in enumerate(notes):
        start = round(1920 * at)
        track.append(mido.Message("note_on", time=start - now, note=p, velocity=v))
        now = start + round(1920 * d)
        track.append(mido.Message("note_off", time=now - start, note=p, velocity=0))
        x = np.arange(round(S * d)) / S
        env = (
            np.sin(np.pi / 2 * np.minimum(1, x / 0.018)) ** 2
            * np.exp(-22 * x)
            * np.clip((d - x) / 0.03, 0, 1)
        )
        tone = np.sin(2 * np.pi * x * 440 * 2 ** ((p - 69) / 12)) * env * v / 127
        shot = np.pad(tone, (round(S * (0.024 + n * 0.006)), 0))
        for row, offset in zip(audio, [0, et.advance(shot, S, "cs", 0, at)]):
            a = round((at - offset) * S)
            row[a : a + len(shot)] += shot
    stream = io.BytesIO()
    midi.save(file=stream)
    stream.seek(0)
    source = mido.MidiFile(file=stream)
    elapsed = 0
    decoded = []
    for msg in source:
        elapsed += msg.time
        if msg.type == "note_on":
            decoded.append((elapsed, msg.note, msg.velocity))
    np.testing.assert_allclose(
        decoded, [(a, p, v) for a, d, p, v in notes], atol=0.5 / 1920, rtol=0
    )
    results = []
    with TemporaryDirectory() as tmp:
        for i, row in enumerate(audio):
            f = Placed(Path(tmp) / f"{i}.wav")
            sf.write(f, np.column_stack([row, row]), S)
            f.muted = False
            f.frames = f.total = len(row)
            f.gain = 1.0
            f.offset = 0
            result = et.inspect(score, [f], [1], 0, score["duration"])["tracks"][0]
            if result["isolated"] != len(notes):
                raise AssertionError(result)
            results.append(result["median_abs_ms"])
    return results


class Timing(unittest.TestCase):
    def test_round_trip(self):
        before, after = demo()
        self.assertLess(after, before / 2)

    def test_silence(self):
        for x in [np.zeros(S), np.ones(2), np.full(S, np.nan)]:
            self.assertIsNone(et.crossing(x, S))
            self.assertEqual(et.advance(x, S, "vs", 0, 1), 0)

    def test_tail_is_skipped(self):
        with TemporaryDirectory() as tmp:
            f = Placed(Path(tmp) / "tail.wav")
            sf.write(f, np.full((S, 2), 0.12), S)
            f.muted = False
            f.frames = f.total = S
            f.gain = 1.0
            f.offset = 0
            s = dict(duration=1, tracks=[dict(notes=[[0.5]], name="tail")])
            r = et.inspect(s, [f], [1], 0, 1)["tracks"][0]
            self.assertEqual((r["excluded"], r["isolated"]), (1, 0))

    def test_limits(self):
        x = np.r_[np.zeros(5000), np.ones(2000)]
        self.assertAlmostEqual(et.advance(x, S, "vs", 0, 1), 0.075)
        self.assertEqual(et.advance(x, S, "vc", 0, 1), 0)
        self.assertLessEqual(et.advance(x, S, "cs", 0.01, 0.015), 0.005)
        self.assertEqual(et.advance(x, S, "cs", 0.01, 0.002), 0)
        self.assertAlmostEqual(
            et.crossing(x, S), et.crossing(np.column_stack([x, -x]), S)
        )

    def test_anchors(self):
        grid = [[0, 0], [0.5, 0.512], [1, 1]]
        y = [et.phrase_clock(t, grid) for t in np.linspace(0, 1, 201)]
        self.assertTrue(np.all(np.diff(y) > 0))
        self.assertEqual(y[100], 0.512)
        for t, g in [
            (2, grid),
            (0.5, [[0, 0], [1, 1.2]]),
            (0.3, [[0, 0], [1, 1], [1, 1]]),
            (np.nan, grid),
        ]:
            with self.assertRaises(ValueError):
                et.phrase_clock(t, g)

    def test_close_neighbors_outside_window(self):
        f = Placed("unreadable")
        f.muted = False
        s = dict(duration=2, tracks=[dict(notes=[[0.46], [0.52], [0.59]], name="busy")])
        r = et.inspect(s, [f], [1], 0.5, 0.55)["tracks"][0]
        self.assertEqual((r["excluded"], r["isolated"], r["median_ms"]), (1, 0, None))
        f.muted = True
        self.assertFalse(et.inspect(s, [f], [1], 0, 2)["tracks"])
        with self.assertRaises(ValueError):
            et.inspect(s, [f], [0], 0, 2)


if __name__ == "__main__":
    print("Synthetic median absolute offset (ms), before and after", demo(), flush=True)
    unittest.main()
