"""Search licensed local one-shots. Never contact Splice or inspect app caches."""

from pathlib import Path
import os
import re
import numpy as np

PREFIX = "splice/"
TAGS = {
    "手鼓": ["darbuka", "doumbek", "tabla", "frame", "bongo", "conga"],
    "拨弦": ["oud", "lute", "pluck", "saz", "qanun"],
    "弦乐": ["violin", "cello", "viola", "strings"],
    "鼓": ["drum", "kick", "snare", "tom"],
    "吉他": ["guitar", "gtr"],
    "钢琴": ["piano", "keys"],
    "人声": ["vox", "vocal", "choir"],
    "氛围": ["atmo", "texture", "ambient", "pad"],
    "铜管": ["horn", "brass", "trumpet"],
}


def root():
    return Path(
        os.getenv("PHRASEWEAVE_SPLICE") or Path.home() / "Splice" / "sounds"
    ).expanduser()


def path_for(key):
    directory = root()
    name = Path(key.removeprefix(PREFIX))
    if (
        not key.startswith(PREFIX)
        or name.is_absolute()
        or ".." in name.parts
        or not name.parts
        or not directory.is_absolute()
        or directory.is_symlink()
    ):
        raise ValueError("Expected splice/ and a relative WAV name")
    path = directory
    for part in name.parts:
        path = path / part
        if path.is_symlink() or part.startswith("."):
            raise ValueError("Hidden or linked sample")
    return path


def search(query="", seconds=1.0, brightness="any", limit=8):
    from sound_scene import one_shot, S

    if (
        not 1 <= limit <= 24
        or not 0.04 <= seconds <= 12
        or brightness not in ("dark", "any", "bright")
    ):
        raise ValueError("Check duration, brightness and limit")
    directory = root()
    out = dict(
        local=[],
        cloud=False,
        available=directory.is_dir() and not directory.is_symlink(),
        scanned=0,
        truncated=False,
    )
    if not out["available"]:
        return out
    groups = [TAGS.get(word, [word]) for word in query.casefold().split()]
    # Cheap name filtering before reading PCM. Exclude obvious loops from one-shot use.
    for file in sorted(directory.rglob("*")):
        if file.is_symlink() or file.suffix.lower() != ".wav":
            continue
        key = file.relative_to(directory).as_posix()
        if not all(any(tag in key.casefold() for tag in group) for group in groups):
            continue
        if re.search(r"(?i)(?:^|[ _/-])(?:loops?|[0-9]{2,3}bpm)(?:[ _/.-]|$)", key):
            continue
        if out["scanned"] >= 120:
            out["truncated"] = True
            break
        out["scanned"] += 1
        try:
            x, digest = one_shot(PREFIX + key)
        except (OSError, RuntimeError, ValueError):
            continue
        n = min(len(x), S)
        mag = np.abs(np.fft.rfft(x[:n] * np.hanning(n)[:, None], axis=0)).mean(axis=1)
        hz = float(np.average(np.fft.rfftfreq(n, 1 / S), weights=mag + 1e-10))
        dur = len(x) / S
        cost = abs(np.log2(dur / seconds))
        if brightness != "any":
            cost += 0.5 * abs(
                np.log2(max(50, hz) / (950 if brightness == "dark" else 4200))
            )
        entry = dict(
            sample=PREFIX + key,
            sha256=digest,
            seconds=round(dur, 3),
            centroid_hz=round(hz),
            distance=round(float(cost), 3),
        )
        out["local"].append(entry)
    out["local"].sort(key=lambda x: (x["distance"], x["sample"]))
    out["local"] = out["local"][:limit]
    return out
