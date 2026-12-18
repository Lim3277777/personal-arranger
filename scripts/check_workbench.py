"""Use only a temporary project library. No external audio or network required."""

import asyncio, unittest, zipfile
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from xml.etree import ElementTree as ET
import mido
import numpy as np
import soundfile as sf
import music_mcp as m
import workbench as w
import daw, studio


def part(instrument="pf"):
    return w.Part(
        instrument=instrument,
        notes=[
            [1, 1, 1, 60, 92],
            [1, 2, 1, 62, 79],
            [1, 3, 2, 64, 83],
            [2, 1, 2, 67, 80],
            [2, 3, 1.9, 65, 72],
        ],
    )


class Editor(unittest.TestCase):
    def setUp(self):
        td = TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.root = Path(td.name).resolve() / "songs"
        self.root.mkdir()
        changed = patch.object(m, "ROOT", self.root)
        changed.start()
        self.addCleanup(changed.stop)
        self.v = asyncio.run(m.new_project("临时谱", 120, 2, parts=[part()]))["version"]

    def test_window(self):
        self.assertEqual(len(m.score_view(self.v, 2, 1, [1])["tracks"][0]["events"]), 2)
        self.assertRaises(ValueError, m.score_view, self.v, 3, 1, [2])

    def test_guard(self):
        self.assertRaises(
            ValueError, asyncio.run, m.new_project("../离开", parts=[part()])
        )
        self.assertRaises(ValueError, asyncio.run, m.new_project("空"))
        self.assertEqual(len(m.versions()["scores"]), 1)

    def test_edit(self):
        old = m.get(self.v)[0].read_bytes()
        ops = [
            w.Change(op="velocity", tracks=[1], value=0.8, end_bar=2),
            w.Change(op="transpose", tracks=[1], value=3, start_bar=2),
            w.Change(op="gain", tracks=[1], start_bar=2, end_bar=3, value=-4),
        ]
        after = m.edit_passage(self.v, ops)["version"]
        t = m.get(after)[1]["tracks"][0]
        self.assertEqual([e[2] for e in t["notes"]], [60, 62, 64, 70, 68])
        self.assertEqual([e[3] for e in t["notes"]], [74, 63, 66, 80, 72])
        self.assertEqual(min(p[1] for p in t["ride_db"]), -4)
        self.assertEqual(m.undo_edit(after)["version"], self.v)
        self.assertEqual(m.get(self.v)[0].read_bytes(), old)

    def test_rollback(self):
        count = len(list(self.root.rglob("*")))
        with self.assertRaises(ValueError):
            m.edit_passage(
                self.v,
                [
                    w.Change(op="mute", tracks=[1]),
                    w.Change(op="transpose", tracks=[1], value=180),
                ],
            )
        with (
            self.assertRaises(RuntimeError),
            patch.object(studio, "midi", side_effect=RuntimeError("test")),
        ):
            m.write_parts(self.v, [part("vc")])
        self.assertEqual(count, len(list(self.root.rglob("*"))))

    def test_add_rewrite(self):
        after = m.write_parts(self.v, [part("vn"), part("vc")])["version"]
        self.assertTrue(m.get(after)[1]["tracks"][1]["bow"])
        aft = m.edit_passage(
            after,
            [w.Change(op="replace", tracks=[1], end_bar=2, notes=[[1, 2, 1, 66, 88]])],
        )["version"]
        self.assertEqual(len(m.get(aft)[1]["tracks"][0]["notes"]), 3)

    def test_harmony(self):
        a = m.compose_band(self.v, melody_track=1)["version"]
        s = m.get(a)[1]
        self.assertEqual(len(s["tracks"]), 5)
        self.assertEqual(len(w.ensemble.core_view(s)["tracks"]), 4)
        self.assertEqual(
            s["tracks"][0]["notes"], m.get(self.v)[1]["tracks"][0]["notes"]
        )
        self.assertRaises(ValueError, m.compose_band, a, melody_track=1)

    def test_compare(self):
        after = m.edit_passage(
            self.v, [w.Change(op="instrument", tracks=[1], instrument="clean")]
        )["version"]
        result = asyncio.run(m.audition(after, 1, 2, self.v, [1]))
        self.assertEqual(result["second_clip_at"], 4.75)
        self.assertTrue(Path(result["path"]).stat().st_size > 5000)
        self.assertFalse(list(self.root.rglob("stems")))

    def test_calibrated(self):
        x = np.linspace(-0.043, 0.043, 88200, dtype="float32").reshape(-1, 2)
        y, row = daw.stage(x)
        self.assertTrue(abs(row["staged_peak_dbfs"] + 9.33) < 0.15)
        self.assertLess(abs(x - y * 10 ** (row["fader_db"] / 20)).max(), 1e-6)
        with self.assertRaises(ValueError):
            daw.stage(x, 5)

    def test_project(self):
        a = m.write_parts(self.v, [part("vn")])["version"]
        a = m.edit_passage(a, [w.Change(op="mute", tracks=[1])])["version"]
        r = asyncio.run(m.export_project(a))
        self.assertLess(r["sum_error"], 1e-5)
        with zipfile.ZipFile(r["path"]) as z:
            doc = ET.fromstring(z.read("project.xml"))
            self.assertEqual(
                [t.get("value") for t in doc.findall("Structure/Track/Channel/Mute")],
                ["true", "false", "true", "true", "false"],
            )
            self.assertEqual(len(doc.findall(".//Audio/File")), 2)
            self.assertEqual(len(doc.findall(".//Note")), 10)
            self.assertGreater(len(doc.findall(".//RealPoint")), 2)

    def test_midi_import(self):
        p = m.get(self.v)[0].with_suffix(".mid")
        src = next(p.parent.glob("*.mid"))
        midi = mido.MidiFile(src, charset="utf8")
        midi.tracks[1].insert(2, mido.Message("control_change", control=11, value=90))
        midi.tracks[1].insert(3, mido.Message("pitchwheel", pitch=210))
        midi.save(p)
        z = asyncio.run(
            m.new_project(
                "读谱", source=str(p.relative_to(self.root.parent)), kind="midi"
            )
        )
        t = m.get(z["version"])[1]["tracks"][0]
        self.assertEqual(t["cc"][0], [0, 11, 90])
        self.assertEqual(t["pitch_bends"][0], [0, 210])
        self.assertEqual(len(t["notes"]), 5)

    def test_audio_import(self):
        t = np.arange(44100) / 44100
        sf.write(
            self.root.parent / "voice.wav", 0.3 * np.sin(2 * np.pi * 330 * t), 44100
        )
        z = asyncio.run(m.new_project("演唱", source="voice.wav", kind="audio"))
        p, s = m.get(z["version"])
        self.assertTrue((p.parent / s["tracks"][0]["audio"]).is_file())
        self.assertRaises(
            ValueError,
            m.edit_passage,
            z["version"],
            [w.Change(op="transpose", tracks=[1], value=1)],
        )
        self.assertTrue(asyncio.run(m.inspect_levels(z["version"]))["tracks"])

    def test_review(self):
        a = m.write_parts(self.v, [part("vc")])["version"]
        r = asyncio.run(m.review_mix(a, 1))
        self.assertIsInstance(r["mix"]["integrated_lufs"], float)
        self.assertIsInstance(r["mix"]["true_peak_dbtp"], float)
        self.assertTrue(r["vocal_balance"]["seconds"] > 0)
        self.assertEqual(len(r["parts"]), 2)

    def test_rephrase(self):
        a = m.write_parts(self.v, [part("lead"), part("vc")])["version"]
        v = m.edit_passage(
            a,
            [
                w.Change(
                    op="replace",
                    tracks=[2, 3],
                    end_bar=2,
                    notes=[[1, 1, 1, 64, 75], [1, 2, 3, 67, 79]],
                )
            ],
        )["version"]
        _, s = m.get(v)
        self.assertTrue(s["tracks"][2]["bow"])
        self.assertEqual(s["tracks"][1]["notes"][0][2], 64)
        w.performance.groups(s["tracks"][1])

    def test_tied_tail(self):
        v = m.write_parts(
            self.v,
            [w.Part(instrument="vn", notes=[[1, 1, 5, 61, 71], [2, 2, 1, 63, 75]])],
        )["version"]
        self.assertRaises(
            ValueError,
            m.edit_passage,
            v,
            [w.Change(op="replace", tracks=[2], end_bar=2, notes=[[1, 1, 1, 64, 72]])],
        )

    def test_player(self):
        import base64, io, json
        import listening

        v = m.edit_passage(self.v, [w.Change(op="swell", tracks=[1], value=5)])[
            "version"
        ]
        r = asyncio.run(
            m.listening_test(
                self.v,
                v,
                [listening.Excerpt(label="片段</script>", start=0.1, end=3.1)],
            )
        )
        data = Path(r["path"]).read_text()
        self.assertNotIn("片段</script>", data)
        rows = json.JSONDecoder().raw_decode(data.split("const data=", 1)[1])[0]
        clips = [sf.read(io.BytesIO(base64.b64decode(x)))[0] for x in rows[0]["files"]]
        self.assertEqual(clips[0].shape, (44100 * 3, 2))
        self.assertLess(abs(w.c.level(clips[0]) - w.c.level(clips[1])), 0.1)
        self.assertGreater(abs(clips[0] - clips[1]).max(), 0.01)

    def test_meter(self):
        a = asyncio.run(
            m.new_project(
                "三拍",
                90,
                2,
                meter=[3, 4],
                parts=[
                    w.Part(
                        instrument="ep", notes=[[1, 1, 2, 65, 71], [2, 1, 2, 68, 89]]
                    )
                ],
            )
        )["version"]
        self.assertEqual(m.get(a)[1]["tracks"][0]["notes"][1][0], 2)
        self.assertRaises(ValueError, m.compose_band, a, ["Fm", "C"])


if __name__ == "__main__":
    unittest.main()
