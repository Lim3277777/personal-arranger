"""Triage simultaneous thirds above an actual bass note, without rewriting the score."""

from collections import defaultdict
import numpy as np
import phrase_core as pc
import reaper_media as rm
import studio


def scan(score, files, bass, start=0.0, end=None):
    end = score["duration"] if end is None else end
    pc.span(score, start, end, 900)
    low = pc.part(score, bass)
    if not low.get("notes") or files[bass - 1].muted:
        raise ValueError("Choose an audible, pitched bass with written notes")
    # Index notes on quarter-second buckets, then intersect their exact durations.
    buckets = defaultdict(set)

    def bins(a, b):
        return range(int(max(a, start) * 4), int(np.ceil(min(b, end) * 4)))

    for i, (track, f) in enumerate(zip(score["tracks"], files, strict=True), 1):
        if (
            i == bass
            or f.muted
            or studio.GM.get(track.get("instrument"), 0) in (-1, None)
            or track.get("instrument") == "ti"
        ):
            continue
        for at, d, p, *_ in track.get("notes", []):
            if d >= 0.18 and pc.active_attack(track, at):
                for bucket in bins(at, at + d):
                    buckets[bucket].add((i, at, at + d, p))
    candidates = []
    for at, d, root, *_ in low["notes"]:
        if d < 0.18 or at + d <= start or at >= end:
            continue
        parts = set().union(*(buckets[j] for j in bins(at, at + d)))
        maj = [x for x in parts if (x[3] - root) % 12 == 4]
        for i, a, b, n in parts:
            if (n - root) % 12 != 3:
                continue
            for j, c, h, m in maj:
                lo, hi = max(at, start, a, c), min(at + d, end, b, h)
                if i == j or hi - lo < 0.18:
                    continue

                def level(k):
                    clip = rm.read(files[k - 1], round(lo * rm.S), round(hi * rm.S))
                    return round(float(10 * np.log10(1e-12 + np.mean(clip**2))), 1)

                levels = [level(k) for k in (bass, i, j)]
                if min(levels) < -48:
                    continue
                candidates.append(
                    dict(
                        start=round(lo, 4),
                        end=round(hi, 4),
                        bass_midi=root,
                        minor=[i, n],
                        major=[j, m],
                        track_rms_db=levels,
                    )
                )
    candidates.sort(key=lambda r: (r["start"], r["minor"], r["major"], r["end"]))
    return dict(
        total=len(candidates),
        pairs=candidates[:100],
        interpretation="以贝斯音为假定根音，列不同轨同时写出大小三度的前100对。各项为轨号与MIDI音高，电平依次为贝斯、小三度轨、大三度轨的整轨窗口RMS。只提示复听，转位、蓝调、滑音、低电平及复调需分轨判断，不自动改音。",
    )
