"""Isolate changes in playing from composition and timing."""

from copy import deepcopy
from pathlib import Path
import tempfile, unittest
import mido, numpy as np
import studio, sound, performance, touchup


def song(k="lead"):
    tr = dict(
        name="测试",
        instrument=k,
        notes=[
            [0, 0.22, 65, 80],
            [0.25, 0.22, 67, 80],
            [0.5, 0.2, 69, 82],
            [1, 0.22, 70, 86],
        ],
    )
    if k == "lead":
        tr["amp"] = "lead"
    return dict(title="试演", bpm=120, duration=2, tracks=[tr])


class Touch(unittest.TestCase):
    def test_onsets(self):
        s = song()
        tr = s["tracks"][0]
        old = deepcopy(tr)
        st = touchup.polish(s, [1])[0]
        self.assertEqual(st["longer"], 2)
        self.assertEqual(
            [(x[0], x[2]) for x in old["notes"]], [(x[0], x[2]) for x in tr["notes"]]
        )
        self.assertEqual(tr["notes"][-2][1], 0.2)
        self.assertLess(st["picking"]["picks"], 4)
        performance.groups(tr)
        self.assertRaises(ValueError, touchup.polish, s, [1])

    def test_exceptions(self):
        s = song()
        tr = s["tracks"][0]
        tr["flow"] = dict(rests=[[0.224, 0.241]])
        tr["notes"][2].extend(["mute"])
        self.assertEqual(touchup.polish(s, [1])[0]["longer"], 0)
        self.assertEqual(tr["notes"][2][3], 82)
        s = song()
        s["tracks"][0].update(audio="x.wav")
        self.assertRaises(ValueError, touchup.polish, s, [1])

    def test_pedal(self):
        s = song("pf")
        tr = s["tracks"][0]
        old = deepcopy(tr["notes"])
        self.assertEqual(touchup.polish(s, [1])[0]["pedal_spans"], 2)
        self.assertEqual(old, tr["notes"])
        es = touchup.pedal_events(tr, studio.notes(tr), s["duration"])
        self.assertGreater(es[0][1], old[0][1])
        self.assertLess(es[0][1], es[1][0])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.mid"
            studio.midi(path, s)
            self.assertEqual(
                [
                    e.value
                    for e in mido.MidiFile(path)
                    if e.type == "control_change" and e.control == 64
                ],
                [127, 0, 127, 0],
            )

    def test_written(self):
        s = song("pf")
        tr = s["tracks"][0]
        tr["notes"][1][2] = 65
        tr["cc"] = [[0, 64, 127], [1.12, 64, 0]]
        tr["flow"] = dict(rests=[[0.74, 0.97]])
        old = deepcopy(tr["cc"])
        self.assertEqual(touchup.polish(s, [1])[0]["pedal_spans"], "preserved")
        self.assertEqual(tr["cc"], old)
        e = touchup.pedal_events(tr, studio.notes(tr), 2)
        self.assertAlmostEqual(e[0][1], 0.25)
        self.assertAlmostEqual(e[2][1], 0.24)

    def test_level(self):
        s = song("pf")
        tr = s["tracks"][0]
        touchup.polish(s, [1])
        x = np.ones((sound.s * 2, 2), dtype="f") * 0.1
        x[10600:11400] *= 2
        x[14000:16000] = 0
        x[:, 1] *= 0.4
        y = x.copy()
        touchup.even(y, tr)
        self.assertLess(y[11025, 0], x[11025, 0])
        np.testing.assert_array_equal(x[14000:16000], y[14000:16000])
        np.testing.assert_allclose(y[:, 0] * 0.4, y[:, 1], atol=1e-7)
        np.testing.assert_array_equal(y[45000:], x[45000:])

    def test_hats(self):
        s = song("hat")
        tr = s["tracks"][0]
        tr["notes"][1][3] = 107
        self.assertEqual(touchup.polish(s, [1])[0]["velocity_changes"], 1)
        self.assertEqual(tr["notes"][0][3], 80)
        self.assertLess(tr["notes"][1][3], 107)

    def test_repeated_kit(self):
        tr = dict(
            instrument="kick",
            notes=[[0.25 * i, 0.14, 42, 60, "hat"] for i in range(16)]
            + [[0.25 * i, 0.14, 36, 82, "kick"] for i in range(8)]
            + [[0, 0.1, 66, 10, "arp"]],
        )
        old = deepcopy(tr)
        result = touchup.kit_dynamics(tr, 0.5, 0.85)
        self.assertEqual(set(result), {"hat", "kick"})
        self.assertEqual(tr["notes"][-1], old["notes"][-1])
        for voice in ("hat", "kick"):
            self.assertGreater(len({e[3] for e in tr["notes"] if e[4] == voice}), 3)

    def test_support(self):
        s = song()
        tr = s["tracks"][0]
        touchup.polish(s, [1])
        x = np.full((2 * sound.s, 2), 0.1, dtype="f")
        ix = round(0.25 * sound.s)
        x[ix - 600 : ix + 600] *= 0.7
        self.assertGreaterEqual(touchup.support_fingers(x, tr), 1)
        self.assertGreater(x[ix, 0], 0.07)
        self.assertLess(x[ix, 0], 0.082)
        x[ix - 800 : ix + 800] = 0
        touchup.support_fingers(x, tr)
        self.assertEqual(x[ix, 0], 0)

    def test_finish(self):
        import finish

        s = song("pf")
        s["tracks"].append(
            dict(
                name="提琴",
                instrument="vn",
                notes=[[0, 0.5, 64, 80], [0.5, 0.5, 65, 83], [1, 0.4, 67, 92]],
            )
        )
        old = finish.signature(s)
        finish.prepare(s, 0.85)
        self.assertEqual(old, finish.signature(s))
        self.assertEqual({c for t, c, v in s["tracks"][1]["cc"]}, {1, 11})
        self.assertRaises(ValueError, finish.prepare, s, 0.85)

    def test_repicks(self):
        s = song()
        tr = s["tracks"][0]
        tr["notes"] = [[0, 0.25, 65, 60], [0.25, 0.5, 66, 62]]
        tr["touchup"] = 0.85
        tr["flow"] = {
            "strokes": [
                dict(at=0, moves=["pick"], stop="touch", string=1),
                dict(at=0.25, moves=["pick"], stop="ring", string=1),
            ]
        }
        x = np.ones((sound.s, 2), dtype="f") * 0.09
        idx = sound.s // 4
        x[idx : idx + 1000] = 0.3
        y = x.copy()
        self.assertEqual(touchup.soften_repicks(y, tr), 1)
        self.assertLess(y[idx + 440, 0], 0.26)
        np.testing.assert_array_equal(x[idx + 5400 :], y[idx + 5400 :])
        tr["notes"][1][3] = 95
        self.assertEqual(touchup.soften_repicks(x, tr), 0)
