"""Check the tracked publication boundary without reading untracked media."""

from pathlib import Path
import re
import subprocess
import unittest


class PublicTree(unittest.TestCase):
    def test_index(self):
        root = Path(__file__).resolve().parents[1]
        if not (root / ".git").exists():
            self.skipTest("Run in a Git checkout to verify the publication manifest")
        manifest = (
            subprocess.check_output(["git", "ls-files", "-z"], cwd=root)
            .decode()
            .split("\0")
        )
        for name in filter(None, manifest):
            p = root / name
            self.assertFalse(p.is_symlink(), name)
            if name == "assets/logo.png":
                self.assertLess(p.stat().st_size, 1_000_000)
                self.assertEqual(p.read_bytes()[:8], bytes.fromhex("89504e470d0a1a0a"))
                continue
            self.assertTrue(
                name
                in {
                    ".gitignore",
                    ".github/workflows/windows.yml",
                    "Windows.cmd",
                    "LICENSE",
                    "assets/groove/LICENSE",
                    "assets/dawproject/LICENSE",
                    "assets/groove/feel.json",
                    "scripts/string_stats.json",
                    "scripts/mcp-reqs.txt",
                }
                or p.suffix in {".md", ".py", ".js", ".jsfx", ".html", ".xsd"},
                name,
            )
            self.assertLess(p.stat().st_size, 300000, name)
            s = p.read_text(encoding="utf-8")
            self.assertNotRegex(
                s,
                r"(?i)/(?:users|home)/[^/\s\"']+/|gh[pousr]_[A-Za-z0-9]{25,}|-----BEGIN [A-Z ]*PRIVATE KEY-----",
                name,
            )
            if name.endswith(".md"):
                for target in re.findall(r'(?:\]\(|(?:src|href)=")([^)"]+)[)"]', s):
                    if not target.startswith(("http:", "https:", "#")):
                        self.assertTrue(
                            (p.parent / target.split("#")[0]).exists(), (name, target)
                        )
