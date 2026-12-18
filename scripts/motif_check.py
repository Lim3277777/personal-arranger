"""Read-only phrase comparison of pitched parts in the local score collection."""

from collections import defaultdict
from pathlib import Path
import json, sys


def windows(score, n):
    table = defaultdict(list)
    for t in score["tracks"]:
        if (
            t.get("muted")
            or "audio" in t
            or t.get("instrument")
            in {
                "kick",
                "sn",
                "hat",
                "tomlo",
                "tomhi",
                "tommid",
                "rim",
                "gi",
                "cy",
                "ti",
                "bd",
                "rise",
                "fall",
                "closedhat",
                "openhat",
                "pedhat",
                "ride",
                "clap",
            }
        ):
            continue
        groups = []
        for x in sorted(t.get("notes", [])):
            if groups and x[0] - groups[-1][0] < 0.065:
                groups[-1][1] = max(groups[-1][1], x[2])
            else:
                groups.append([x[0], x[2]])
        for i in range(len(groups) - n + 1):
            run = groups[i : i + n]
            key = tuple(p - run[0][1] for _, p in run)
            ticks = tuple(round((at - run[0][0]) * score["bpm"] / 15) for at, _ in run)
            table[key].append((t["name"], round(run[0][0], 3), ticks))
    return table


def report(src, others, n):
    here = windows(json.loads(src.read_text()), n)
    result = {"notes": n, "contours": len(here), "within": [], "other_songs": {}}
    for hits in here.values():
        seen = {}
        for name, start, rhythm in hits:
            if rhythm in seen:
                result["within"].append([seen[rhythm], (name, start)])
            seen[rhythm] = (name, start)
    for path in others:
        if path.resolve() == src.resolve():
            continue
        prev = windows(json.loads(path.read_text()), n)
        shared = sorted(here.keys() & prev.keys())
        exact = [
            (a[:2], b[:2])
            for k in shared
            for a in here[k]
            for b in prev[k]
            if a[2] == b[2]
        ]
        result["other_songs"][str(path)] = dict(
            relative_pitch_matches=len(shared),
            pitch_and_rhythm=exact,
            review=[(here[k][0][:2], prev[k][0][:2]) for k in shared[:6]],
        )
    return result


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("motif_check.py NEW_SCORE [PRIOR_SCORE ...]")
    new = Path(sys.argv[1]).resolve()
    old = list(map(Path, sys.argv[2:])) or sorted(
        (__import__("music_mcp").ROOT).glob("*/*/* 源谱.json")
    )
    print(
        json.dumps([report(new, old, n) for n in [6, 8]], ensure_ascii=False, indent=2)
    )
