"""Reduce GuitarSet v1.1.0 annotation.zip to aggregate statistics. Never reads audio."""

import hashlib
import json
import sys
import zipfile
from pathlib import Path

import numpy as np


def fit(rows):
    curves = []
    files = []
    players = set()
    # Balance the cohort before retaining any long notes.
    counts = {}
    for name, an in rows:
        if name.endswith("_solo.jams"):
            player = name[:2]
            if counts.get(player, 0) >= 10:
                continue
            counts[player] = counts.get(player, 0) + 1
        if not name.endswith("_solo.jams"):
            continue
        before = len(curves)
        for pitch, notes in zip(an[:12:2], an[1:12:2]):
            if (
                pitch["namespace"] != "pitch_contour"
                or notes["namespace"] != "note_midi"
            ):
                continue
            ts = np.array(pitch["data"]["time"])
            hz = np.array(
                [x["frequency"] if x["voiced"] else 0 for x in pitch["data"]["value"]]
            )
            for note in notes["data"]:
                if note["duration"] < 0.41:
                    continue
                a = note["time"]
                lo, hi = ts.searchsorted([a, a + 0.39])
                h = hz[lo:hi]
                t = ts[lo:hi] - a
                if (
                    len(h) < 60
                    or min(h) <= 0
                    or np.diff(t).max() > 0.016
                    or t[0] > 0.018
                ):
                    continue
                cents = 1200 * np.log2(h / 440) + 100 * (69 - note["value"])
                if abs(cents).max() > 55:
                    continue
                y = np.interp(np.arange(0.02, 0.381, 0.02), t, cents)
                curves.append(y - np.median(y[4:]))
        if len(curves) > before:
            files.append(name)
            players.add(name[:2])
    if len(curves) < 24:
        raise ValueError("Need more complete annotations")
    x = np.array(curves)
    centre = np.median(x, axis=0)
    _u, s, v = np.linalg.svd(np.clip(x - centre, -15, 15), full_matrices=False)
    return {
        "source": "GuitarSet v1.1.0, Xi et al., https://doi.org/10.5281/zenodo.3371780, CC BY 4.0. Centered and aggregated solo note pitch deviations in cents.",
        "files": len(files),
        "players": len(players),
        "notes": len(x),
        "median_cents": centre.round(3).tolist(),
        "components": (s[:5, None] * v[:5] / np.sqrt(len(x))).round(3).tolist(),
    }


def main(path):
    if hashlib.md5(path.read_bytes()).hexdigest() != "b39b78e63d3446f2e54ddb7a54df9b10":
        raise ValueError("Expected GuitarSet v1.1.0 annotation.zip")
    with zipfile.ZipFile(path) as z:
        return fit(
            (n, json.loads(z.read(n))["annotations"])
            for n in z.namelist()
            if n.endswith("_solo.jams")
        )


if __name__ == "__main__":
    print(json.dumps(main(Path(sys.argv[1])), indent=2))
