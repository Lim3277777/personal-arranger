"""Small synthetic contrasts for the editable session and the print path."""

import copy
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

import ensemble
import guitar_motion
import mix_audit
import mix_session as session
import mixdesk as md
import string_line
from reaper_media import S


def tone(hz, level=0.2, duration=1):
    x = np.sin(np.arange(round(duration * S)) * (2 * np.pi * hz / S)) * level
    return np.c_[x, x].astype("f")


class Mix(unittest.TestCase):
    def test_sidechain_no_leak_and_antiphase(self):
        band = tone(2000)
        k = tone(2000)
        fx = md.Strip(hz=2000, dynamic=3.2, onset=-40)
        self.assertTrue(np.array_equal(md.process(band, fx, k * 0)[0], band))
        self.assertFalse(md.process(band * 0, fx, k)[0].any())
        a, c = md.process(band, fx, k)
        k[:, 1] *= -1
        b, _ = md.process(band, fx, k)
        self.assertTrue(np.array_equal(a, b))
        self.assertLess(np.linalg.norm(a), 0.75 * np.linalg.norm(band))
        self.assertLessEqual(c.carve.max(), 3.2)

    def test_nonoverlap_and_off_band(self):
        fx = md.Strip(hz=2200, dynamic=5, onset=-35)
        x = tone(2200)
        k = x.copy()
        x[S // 2 :] = 0
        k[: S // 2] = 0
        a, _c = md.process(x, fx, k)
        np.testing.assert_allclose(a[: S // 2], x[: S // 2], atol=1e-6)
        low = tone(75)
        y, _ = md.process(low, fx, tone(2200))
        self.assertLess(abs(np.linalg.norm(y) / np.linalg.norm(low) - 1), 0.002)

    def test_center_only(self):
        x = tone(1400)
        x[:, 1] *= -1
        np.testing.assert_array_equal(
            md.process(x, md.Strip(hz=1400, cut=5, sides=0))[0], x
        )

    def test_group_gain_recomposes_and_releases(self):
        z = tone(2280) * 0.4
        x = tone(90)
        x[S // 2 :] = 0
        fx = md.Strip(threshold=-40, ratio=3.2, dynamic=2, limit=1.9, release=72)
        comp = md.Strip(threshold=-40, ratio=3.2, limit=1.9, release=72)
        y, c = md.process(x + z, fx)
        np.testing.assert_allclose(c.apply(x) + c.apply(z), y, atol=2e-6)
        _, b = md.process(x, comp)
        self.assertGreater(b.comp.max(), 1.8)
        self.assertLessEqual(b.comp.max(), 1.9)
        self.assertLess(b.comp[-1], 0.02)

    def test_attack_group_offsets(self):
        a = tone(1000)
        a[:1921] = 0
        y, c = md.process(a, md.Strip(hz=1000, dynamic=2, threshold=-35, ratio=2))
        np.testing.assert_allclose(c.apply(a[1921:], 1921), y[1921:], atol=1e-6)

    def test_true_peak_guard(self):
        a = tone(85, 0.1, duration=4)
        self.assertFalse(session.protect(a, -1.2))
        a[2 * S] = 0.975
        lane = session.protect(a, -1.2)
        self.assertTrue(lane)
        b = session.mastered(a, 0, lane)
        self.assertLess(b[2 * S, 0], 0.88)
        np.testing.assert_array_equal(a[:S], b[:S])
        self.assertLessEqual(session.review.volume(b)["true_peak_dbtp"], -1.2)

    def test_duplicate_send(self):
        with self.assertRaises(ValueError):
            md.MixPlan(buses=[{"name": "重复", "parts": [1, 1]}])
        with self.assertRaises(ValueError):
            md.MixPlan(buses=[{"name": "循环", "parts": [1], "key": 1}])
        with self.assertRaises(ValueError):
            md.Ride(part=1, points=[(2, 0), (1, 0)])
        with self.assertRaises(ValueError):
            md.Strip(dynamic=float("nan"))

    def test_silent_track_does_not_compress(self):
        tracks = [{}, {"muted": True}]
        score = {"duration": 1, "tracks": tracks}
        fx = md.Strip(threshold=-26, ratio=3)
        plan = md.MixPlan(buses=[{"name": "测试", "parts": [1, 2], "fx": fx}])
        x = tone(3200, 0.01)
        y = tone(63, 0.75)
        a, _, _, _ = md.control_room(score, lambda j, s, t: [x, y][j - 1], plan, 0, S)
        np.testing.assert_array_equal(a, x)
        active = {"chair": "drums", "flow": {"live_kit": True}}
        score = {
            "tracks": [active, dict(active, muted=True)],
            "ensemble": {"threshold_db": -22},
        }
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            sf.write(folder / "a.wav", x, S, subtype="FLOAT")
            sf.write(folder / "b.wav", y, S, subtype="FLOAT")
            mix = x + y
            report = ensemble.drum_bus(
                folder, [{"file": "a.wav"}, {"file": "b.wav"}], score, mix
            )
            self.assertEqual(report["linked_stems"], 1)
            self.assertLess(report["maximum_reduction_db"], 0.01)
            np.testing.assert_allclose(sf.read(folder / "b.wav")[0], y)

    def test_counterfactual(self):
        x = tone(450)
        a = tone(525)
        b = tone(750, 0.008)
        info = mix_audit.assess(x, a + b, [(1, a), (2, b)], 0)
        focus = next(w for w in info if w["hz"][0] == 360)
        self.assertEqual(focus["contributors"][0]["track"], 1)

    def test_linked_contact_keeps_age(self):
        st = string_line.Stroke(
            string=4,
            tones=[
                {"pitch": 59, "seconds": 0.45, "move": "pick", "force": 55},
                {"pitch": 60, "seconds": 0.38, "move": "hammer", "force": 70},
            ],
        )
        y = tone(248)[:, 0].copy()
        before = y.copy()
        guitar_motion.left_contact(
            None, y, np.zeros_like(y), round(0.45 * S), st.tones[1], 0, st, True
        )
        np.testing.assert_array_equal(y, before)

    def test_midi_guide_does_not_revive_fill(self):
        t = {
            "notes": [[1, 0.5, 60, 70], [4, 0.5, 70, 55]],
            "guitar_rests": [[0.8, 1.8]],
            "cc": [[1, 11, 90], [1, 101, 127]],
        }
        z = copy.deepcopy(t)
        md.midi_view({"tracks": [z]})
        self.assertEqual(z["notes"], [t["notes"][1]])
        self.assertEqual(z["cc"], [[1, 101, 127]])
        self.assertEqual(len(t["notes"]), 2)

    def test_visible_notes_keep_ids_and_match_silent_rides(self):
        import phrase_core as pc

        score = {
            "duration": 4,
            "tracks": [
                {
                    "name": "吉他",
                    "notes": [
                        [0.7, 0.35, 63, 40],
                        [1.2, 0.5, 67, 92],
                        [2.0, 0.3, 69, 80],
                    ],
                    "cc": [[0.9, 11, 110], [1.2, 11, 40]],
                    "guitar_rests": [[1.2, 2.0]],
                }
            ],
        }
        rows = pc.phrase(score, 1, 0, 3)
        self.assertEqual([n["note_id"] for n in rows["notes"]], ["n1", "n3"])
        self.assertEqual(rows["mix_rests"], [[1.2, 2.0]])
        self.assertEqual(rows["expression"]["controllers"]["11"], [110, 110])
        self.assertEqual(len(score["tracks"][0]["notes"]), 3)
        self.assertEqual(pc.digest(score), rows["snapshot"])

    def test_solo_follows_full_bus_and_master(self):
        from unittest.mock import patch

        guide = tone(2180, 0.09, 2)
        key = tone(2180, 0.32, 2)
        key[S:] = 0
        settings = md.MixPlan(
            buses=[
                {
                    "name": "乐器",
                    "parts": [1],
                    "key": 2,
                    "fx": {"hz": 2180, "dynamic": 4},
                }
            ],
            master={"threshold": -29, "ratio": 2, "limit": 1.7},
        )
        desk = {"safety_trim": -0.55, "safety_lane": [[0.0, 1.0], [2.0, 0.92]]}
        score = {"duration": 2, "tracks": [{}, {}], "mixdesk": desk}

        def read(j, a, b):
            return (guide if j == 1 else key)[a:b].copy()

        stage = {"score": score, "read": read, "plan": settings, "files": []}
        with patch.object(session.pc, "mix", return_value=0):
            _, all_audio = session.audition(stage, 0.25, 1.75)
            _, lead = session.audition(stage, 0.25, 1.75, [1])
            _, source = session.audition(stage, 0.25, 1.75, [2])
        np.testing.assert_allclose(lead + source, all_audio, atol=1e-6)
        self.assertLess(np.std(lead[: S // 2]), 0.7 * np.std(guide[: S // 2]))
        self.assertLess(np.std(lead[-S // 5 :]), np.std(guide[: S // 5]))

    def test_frequency_bounds_are_half_open(self):
        spectrum = np.zeros((1, 2, 30), dtype=np.complex64)
        spectrum[0, 0, [4, 14, 15]] = [2, 3, 5]
        self.assertAlmostEqual(
            float(mix_audit.level(spectrum, 45, 145)[0]), 10 * np.log10(9), places=5
        )
