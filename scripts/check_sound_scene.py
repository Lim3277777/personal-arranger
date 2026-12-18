from unittest import TestCase
from unittest.mock import patch
from pathlib import Path
import tempfile
import numpy as np
import soundfile as sf
import mido
import sound_scene as sc, studio

S = sc.S


def song():
    return dict(
        title="试验",
        bpm=98,
        duration=3,
        stem_names="plain",
        tracks=[
            dict(
                name="钢琴",
                instrument="pad",
                db=-23,
                room=0,
                notes=[[1.2, 1.1, 60, 82]],
            )
        ],
    )


class TestScene(TestCase):
    def test_guard(self):
        for layer in [
            dict(tone="vocoder", source=2),
            dict(tone="bell", source=1),
            dict(tone="sample"),
            dict(tone="vocoder", source=1, lookahead=3),
        ]:
            with self.assertRaises(ValueError):
                sc.add(
                    song(), [sc.Layer(**layer, notes=[[0.1, 0.6, 55, 58]], db=-29)], []
                )
        m = sc.Move(tracks=[1], points=[[0.3, 0, 0], [0.5, -5, 0.4], [2, 0, 0]])
        with self.assertRaises(ValueError):
            sc.add(song(), [], [m, m])
        s = song()
        s["tracks"][0]["audio"] = "test.wav"
        with self.assertRaises(ValueError):
            sc.add(s, [], [m])

    def test_filter(self):
        x = np.sin(5500 * 2 * np.pi * np.arange(3 * S) / S)[:, None].repeat(2, axis=1)
        prev = x.copy()
        sc.shape(
            x,
            [dict(cutoff=700, points=[[0.5, 0, 0], [1, 0, 1], [2, 0, 1], [2.5, 0, 0]])],
        )
        self.assertLess(x[S : 2 * S].std(), 0.003)
        np.testing.assert_array_equal(prev[: S // 2], x[: S // 2])
        np.testing.assert_array_equal(prev[-S // 2 :], x[-S // 2 :])

    def test_bank(self):
        with tempfile.TemporaryDirectory() as td, patch.object(sc, "BANK", Path(td)):
            f = Path(td) / "bell.wav"
            sf.write(f, np.sin(np.arange(16000) * 440 * 2 * np.pi / 32000) * 0.2, 32000)
            with self.assertRaises(ValueError):
                sc.one_shot("../bell.wav")
            self.assertLess(
                abs(sc.inventory("BELL", 1)["local"][0]["centroid_hz"] - 440), 50
            )
            s = song()
            sc.add(
                s,
                [
                    sc.Layer(
                        tone="sample",
                        root=69,
                        sample="bell.wav",
                        notes=[[0.1, 0.7, 81, 72]],
                        db=-28,
                    )
                ],
                [],
            )
            x = np.zeros((3 * S, 2), "f")
            sc.play(x, s["tracks"][1], [], [])
            self.assertEqual(np.argmax(abs(np.fft.rfft(x[:S, 0]))), 880)
            sf.write(f, np.ones(16000) * 0.2, 32000)
            with self.assertRaises(ValueError):
                sc.play(x, s["tracks"][1], [], [])

    def test_end_to_end(self):
        s = song()
        layers = [
            sc.Layer(
                tone=t,
                notes=[[0.2, 1.2, 57, 68], [0.35, 0.7, 64, 52]],
                db=-29,
                **(dict(source=1, lookahead=1) if t == "vocoder" else {}),
            )
            for t in ("bell", "analog", "vocoder")
        ]
        sc.add(
            s,
            layers,
            [sc.Move(tracks=[2], points=[[0.2, 0, 0], [0.4, -2, 0.72], [1, 0, 0]])],
        )
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            rep = studio.render(d / "s.json", d, s)
            self.assertLess(rep["sum_error"], 1e-5)
            self.assertEqual(
                len(mido.MidiFile(next(d.glob("*.mid")), charset="utf8").tracks), 5
            )
            v = sf.read(d / "stems/合成器 3.wav")[0]
            self.assertGreater(v[S // 3 : S].std(), 0.001)
            self.assertLessEqual(abs(v[: S // 6]).max(), 2**-23)
            self.assertFalse(sf.read(d / "stems/钢琴.wav")[0][:S].any())

    def test_long_modulator(self):
        with tempfile.TemporaryDirectory() as td:
            f = Path(td) / "mod.wav"
            sf.write(f, 0.3 * np.sin(np.arange(9 * S) * 226 * 2 * np.pi / S), S)
            tr = dict(
                voice_design=dict(tone="vocoder", source=1, lookahead=0),
                notes=[[0, 9, 57, 70]],
            )
            x = np.zeros((9 * S, 2), "f")
            sc.play(x, tr, [f], [{}])
            d = np.diff(x[:, 0])
            self.assertLess(
                abs(d[8 * S - 1]), 1.1 * max(abs(d[8 * S - 1000 : 8 * S - 2]))
            )

    def test_glass_breaths(self):
        notes = [[0, 0.4, 69, 77], [0.4, 0.4, 71, 92], [0.9, 0.3, 72, 56]]
        self.assertEqual(len(list(sc.breaths(notes))), 2)
        with self.assertRaises(ValueError):
            sc.add(
                song(),
                [
                    sc.Layer(
                        tone="glass", db=-26, notes=[[0, 0.3, 60, 70], [0, 0.4, 62, 77]]
                    )
                ],
                [],
            )
        x = np.zeros((2 * S, 2), "f")
        sc.glass(x, dict(notes=notes))
        self.assertGreater(x[round(0.39 * S) : round(0.41 * S)].std(), 0.1)
        self.assertTrue(np.all(x[round(0.80 * S) : round(0.90 * S)] == 0))

    def test_native_project(self):
        import reaper_export as rp
        import asyncio, music_mcp

        with (
            tempfile.TemporaryDirectory() as temp,
            patch.object(music_mcp, "ROOT", Path(temp).resolve()),
        ):
            root = Path(temp) / "试验"
            p = root / "草稿"
            p.mkdir(parents=True)
            s = song()
            sc.add(
                s,
                [
                    sc.Layer(
                        tone="glass",
                        db=-26,
                        notes=[[0, 0.4, 69, 77], [0.4, 0.4, 71, 92]],
                    )
                ],
                [],
            )
            studio.dump(p / "试验源谱.json", s)
            result = asyncio.run(music_mcp.export_reaper("试验/草稿/试验源谱.json"))
            self.assertLess(result["sum_error"], 1e-5)
            self.assertEqual(rp.numbered(root), "新编曲一 V1")
            (root / "新编曲一 V1").mkdir()
            self.assertEqual(rp.numbered(root), "新编曲一 V2")
            (root / "新编曲一 V10").mkdir()
            self.assertEqual(rp.numbered(root), "新编曲一 V11")
            self.assertEqual(Path(result["path"]).read_text().count('FILE "Media/'), 2)
            self.assertEqual(music_mcp.get(result["version"])[1]["title"], "新编曲一")
            with self.assertRaises(ValueError):
                rp.label('鼓" >')
