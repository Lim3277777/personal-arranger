"""Resolve REAPER only when a render is requested."""
import os
from pathlib import Path
import sys


def candidates(platform, env):
    if env.get("PHRASEWEAVE_REAPER"):
        yield Path(env["PHRASEWEAVE_REAPER"])
    elif platform == "win32":
        for key in ("ProgramW6432", "ProgramFiles", "ProgramFiles(x86)"):
            if env.get(key):
                yield Path(env[key]) / "REAPER (x64)" / "reaper.exe"
                yield Path(env[key]) / "REAPER" / "reaper.exe"
        yield Path(r"C:\Program Files\REAPER (x64)\reaper.exe")
    elif platform == "darwin":
        yield Path("/Applications/REAPER.app/Contents/MacOS/REAPER")


def executable():
    for path in candidates(sys.platform, os.environ):
        if path.is_absolute() and path.is_file():
            return str(path)
    raise FileNotFoundError("Set PHRASEWEAVE_REAPER to the absolute path of REAPER.")
