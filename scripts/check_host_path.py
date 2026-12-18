import unittest
from pathlib import Path
from host_path import candidates


class HostPathTest(unittest.TestCase):
    def test_windows(self):
        paths = list(candidates("win32", {"ProgramFiles": "Apps"}))
        self.assertEqual(paths[0], Path("Apps") / "REAPER (x64)" / "reaper.exe")

    def test_explicit_setting_is_authoritative(self):
        self.assertEqual(list(candidates("win32", {"PHRASEWEAVE_REAPER": "x"})), [Path("x")])

    def test_mac(self):
        self.assertEqual(next(candidates("darwin", {})).name, "REAPER")
