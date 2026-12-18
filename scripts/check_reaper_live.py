"""Verify host readback and the boundary between a cue and a command."""

from unittest import TestCase
from pathlib import Path
import tempfile
import reaper_live as live


class LiveTests(TestCase):
    def test_snapshot(self):
        text = "OK\t7.86\t1\t12.0\t0\t0\t4.6\t44100\t1\t0\n琴\t1\t0\t0.5\t-0.1\t1\t0\t1"
        score = {"tracks": [{"name": "琴", "muted": True}]}
        state = live.parse(text, score)
        self.assertTrue(state["names_match"])
        self.assertEqual(state["muted_tracks"], [1])
        self.assertEqual(state["mute_differences"], [])
        self.assertEqual(state["tracks"][0]["fader_db"], -6.021)
        score["tracks"][0]["muted"] = False
        self.assertEqual(live.parse(text, score)["mute_differences"], [1])
        score["tracks"][0]["name"] = "鼓"
        self.assertIsNone(live.parse(text, score)["mute_differences"])

    def test_idle_device_is_not_a_lost_file(self):
        text = "OK 7.86 1 12 0 0 4 0 1 0 0 - 1 0 0\n琴 0 0 1 0 1 0 1 1".replace(
            " ", "\t"
        )
        state = live.parse(text, {"tracks": [{"name": "琴"}]})
        self.assertEqual(state["missing_files"], 0)
        self.assertEqual(state["offline_items"], 1)
        self.assertEqual(state["device_outputs"], 0)
        self.assertIsNone(state["master_peak_dbfs"])

    def test_playback_meters(self):
        text = "OK 7.86 1 12 0 1 4 44100 1 0 2 CoreAudio 1 0.5 0.25\n琴 0 0 1 0 1 1 0 0".replace(
            " ", "\t"
        )
        state = live.parse(text, {"tracks": [{"name": "琴"}]})
        self.assertEqual(state["missing_files"], 1)
        self.assertEqual(state["offline_items"], 0)
        self.assertEqual(state["master_peak_dbfs"], [-6.021, -12.041])

    def test_mismatch(self):
        for msg in [
            "Different project active",
            "Transport must be stopped",
            "OK\t7.86\t1\t12.0\t0\t0\t4.6\t44100\t1\t0",
        ]:
            with self.assertRaises(ValueError):
                live.parse(msg, {"tracks": []})

    def test_limits(self):
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp) / "score.json"
            p.with_suffix(".RPP").touch()
            for x in (-1.0, 1.0, float("nan")):
                with self.assertRaisesRegex(ValueError, "outside"):
                    live.inspect(p, {"duration": 1}, x)
            (p.parent / "other.rpp").touch()
            with self.assertRaisesRegex(ValueError, "one local RPP"):
                live.inspect(p, {})
