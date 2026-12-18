"""Acoustic attack diagnostics. The energy crossing is not a perceptual center."""

import numpy as np


def crossing(samples, sr, fraction=0.4):
    """First sustained rise in the first 180 ms. Return seconds or None."""
    if not 0 < fraction <= 1 or not np.isfinite(sr) or sr <= 0:
        raise ValueError("Invalid sample rate or crossing fraction")
    x = np.asarray(samples[: round(sr * 0.18)], dtype=float)
    w = max(2, round(0.010 * sr))
    if len(x) < 2 * w or not np.isfinite(x).all():
        return None
    power = np.mean(x.reshape(len(x), -1) ** 2, axis=1)
    c = np.cumsum(np.r_[0.0, power])
    energy = (c[w:] - c[:-w]) / w
    peak = energy.max()
    if peak < 1e-10:
        return None
    up = energy >= peak * fraction**2
    stay = max(1, round(0.004 * sr))
    votes = np.cumsum(np.r_[0, up])
    edges = np.flatnonzero(votes[stay:] - votes[:-stay] == stay)
    if not len(edges):
        return None
    return (int(edges[0]) + w / 2) / sr


def advance(samples, sr, kind, pre, at):
    """Conservative per-shot pre-roll. Keep notes and the DAW grid unchanged."""
    if kind not in ("cs", "vs", "low", "hp", "ti"):
        return 0.0
    mark = crossing(samples, sr)
    if mark is None:
        return 0.0
    cap = {"cs": 0.060, "vs": 0.075, "low": 0.020, "hp": 0.025, "ti": 0.035}[kind]
    return max(0.0, min(at - pre, cap, 0.86 * (mark - pre - 0.004)))


def phrase_clock(t, landmarks):
    """A shared, monotonic piecewise map. All parts use the same arrival anchors."""
    a = np.array(landmarks, float)
    if a.ndim != 2 or a.shape[1] != 2 or len(a) < 2 or not np.isfinite(a).all():
        raise ValueError("Check timing anchors")
    if np.any(np.diff(a, axis=0) <= 0) or np.max(np.abs(a[:, 0] - a[:, 1])) > 0.08:
        raise ValueError("Invalid phrase map")
    if not np.isfinite(t) or t < a[0, 0] or t > a[-1, 0]:
        raise ValueError("Outside the timing map")
    return float(np.interp(t, *a.T))


def inspect(score, files, ids, start, end):
    import reaper_media as rm

    if not (
        0 <= start < end <= score["duration"]
        and 1 <= len(ids) <= 24
        and all(1 <= i <= len(files) for i in ids)
    ):
        raise ValueError("Check time span and tracks")
    result = []
    for i in dict.fromkeys(ids):
        f = files[i - 1]
        if f.muted:
            continue
        track = score["tracks"][i - 1]
        points = []
        skipped = 0
        times = sorted(event[0] for event in track.get("notes", []))
        for n, t in enumerate(times):
            if not start <= t < end:
                continue
            if (
                (n and t - times[n - 1] < 0.19)
                or (n + 1 < len(times) and times[n + 1] - t < 0.15)
                or t < 0.10
            ):
                skipped += 1
                continue
            a = round(t * rm.S)
            x = rm.read(f, max(0, a - round(0.10 * rm.S)), a + round(0.145 * rm.S))
            if len(x) < round(0.24 * rm.S):
                skipped += 1
                continue
            if np.mean(x[: round(0.03 * rm.S)] ** 2) > 0.04 * np.mean(
                x[round(0.10 * rm.S) :] ** 2
            ):
                skipped += 1
                continue
            mark = crossing(x[round(0.045 * rm.S) :], rm.S)
            if mark is None:
                skipped += 1
                continue
            points.append([round(t, 4), round((mark - 0.055) * 1000, 1)])
        result.append(
            dict(
                track=i,
                name=track["name"],
                isolated=len(points),
                excluded=skipped,
                median_abs_ms=float(np.median([abs(q[1]) for q in points]))
                if points
                else None,
                median_ms=float(np.median([q[1] for q in points])) if points else None,
                examples=points[:8],
            )
        )
    return dict(
        tracks=result,
        measure="10 ms RMS, 40% relative rise. Excludes busy entries. Use for listening cues only.",
    )
