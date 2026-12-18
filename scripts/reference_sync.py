"""Measure transfer from independently labelled original drums to printed stems.

Fixed-tempo diagnostic, no DAW actions. Supply an isolated original drum take and
a separately labelled kick or snare exemplar (seconds on the original clock).
A pattern change is a review cue. Do not quantize the singer to these markers.
"""

import numpy as np
from scipy import signal as sg
from scipy.stats import theilslopes


def hits(audio, sr, exemplar, kind, similarity=0.82):
    """Find repetitions of a known stroke in the *reference*, without a grid."""
    lo, hi = {"kick": (42, 285), "snare": (1350, 9500)}[kind]
    if not 0 < similarity <= 1 or sr <= hi * 2 or exemplar < 0:
        raise ValueError("Check matching parameters")
    x = np.asarray(audio, dtype=float)
    if x.ndim == 2:
        x = x.mean(1)
    a = round(sr * exemplar)
    n = round(sr * 0.091)
    if x.ndim != 1 or a + n > len(x) or not np.isfinite(x).all():
        raise ValueError("Expected a finite reference and an in-range example")
    x = sg.sosfilt(sg.butter(3, (lo, hi), fs=sr, btype="bandpass", output="sos"), x)
    cue = x[a : a + n]
    power = np.dot(cue, cue)
    if power < 1e-8:
        raise ValueError("Silent reference")
    energy = np.cumsum(np.r_[0.0, x * x])
    energy = np.maximum(energy[n:] - energy[:-n], 0.0)
    sim = sg.oaconvolve(x, cue[::-1], mode="valid") / np.sqrt(
        power * np.maximum(energy, 1e-14)
    )
    sim[energy < power * 0.02] = 0
    peaks = (
        sg.find_peaks(
            np.r_[0.0, sim, 0.0], distance=round(sr * 0.14), height=similarity
        )[0]
        - 1
    )
    return peaks / sr


def compare(reference, actual, begin, end, *, trim, beat, tolerance=0.025):
    """Compare per instrument in project seconds, retaining unmatched strokes.

    A half-beat hypothesis competes with zero offset. Unmatched, anticipated
    and delayed markers are returned separately. One peak earns one match.
    """
    if not 0 <= begin < end or not 0 < tolerance < beat / 4:
        raise ValueError("Check analysis window or beat length")
    r = np.asarray(reference, float) - trim
    a = np.sort(np.asarray(actual, float))
    r = np.sort(r[(r >= begin - 0.0001) & (r < end - 0.0001)])
    a = a[(a >= begin - beat * 0.6) & (a < end + beat * 0.6)]

    def match(offset):
        pairs, used, missing = [], set(), []
        for t in r:
            idx = np.searchsorted(a, t + offset)
            viable = [
                k
                for k in (idx - 1, idx)
                if 0 <= k < len(a)
                and k not in used
                and abs(a[k] - t - offset) <= tolerance
            ]
            if not viable:
                missing.append(round(float(t), 4))
                continue
            k = min(viable, key=lambda j: abs(a[j] - t - offset))
            used.add(k)
            pairs.append([round(float(t), 4), round(float((a[k] - t) * 1000), 2)])
        return pairs, missing

    aligned, missing = match(0)
    early, late = [len(match(x * beat)[0]) for x in (-0.5, 0.5)]
    return {
        "total": len(r),
        "on": len(aligned),
        "half_early": early,
        "half_late": late,
        "review": not len(r) or bool(missing) or max(early, late) >= len(aligned),
        "missing": missing,
        "pairs": aligned,
    }


def attacks(audio, sr):
    """Detect printed single-drum attacks independently of the MIDI events."""
    x = np.asarray(audio)
    if x.ndim == 2:
        x = np.max(np.abs(x), axis=1)
    else:
        x = np.abs(x)
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite audio")
    threshold = max(1e-6, float(x.max(initial=0)) * 0.08)
    crossings = np.flatnonzero(np.diff(np.r_[False, x >= threshold].astype(int)) == 1)
    return crossings[np.diff(np.r_[-sr, crossings]) > sr * 0.054] / sr


def interruptions(audio, sr, start, minimum):
    """Only inspect explicitly continuous passages, never infer legato from meter."""
    x = np.asarray(audio, dtype=float)
    hop = round(0.005 * sr)
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite audio")
    rms = np.sqrt(
        np.mean(x[: len(x) // hop * hop].reshape(len(x) // hop, -1) ** 2, axis=1)
    )
    limit = max(1e-6, float(np.percentile(rms, 95)) * 0.018)
    silent = rms < limit
    if silent.all():
        return None
    edges = np.flatnonzero(np.diff(np.r_[False, silent, False].astype(int))).reshape(
        -1, 2
    )
    return [
        [round(start + i * hop / sr, 4), round(start + j * hop / sr, 4)]
        for i, j in edges
        if i and j < len(silent) and (j - i) * hop >= sr * minimum
    ]


def vocal_offsets(raw, printed, sr, start):
    """Correlate independent 3 s windows. Positive lag means the print is late."""
    step = 3 * sr
    points = []
    skipped = []
    for a in range(0, min(len(raw), len(printed)), step):
        n = min(step, len(raw) - a, len(printed) - a)
        if n < sr // 2:
            break
        t = round(start + a / sr, 4)
        x = raw[a : a + n].astype(float)
        y = printed[a : a + n].astype(float)
        x -= x.mean()
        y -= y.mean()
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError("Nonfinite audio")
        if min(x.std(), y.std()) < 1e-5:
            skipped.append(t)
            continue
        radius = min(sr // 2, n // 3)
        c = sg.correlate(y, x, method="fft")[n - 1 - radius : n + radius] / np.sqrt(
            np.sum(x * x) * np.sum(y * y)
        )
        k = int(c.argmax())
        # Reject a competing repetition, not just silence.
        rival = np.max(np.where(np.abs(np.arange(len(c)) - k) > sr * 0.025, c, 0))
        if c[k] < 0.45 or c[k] - rival < 0.06 or k in (0, len(c) - 1):
            skipped.append(t)
            continue
        points.append([t, round(1000 * (k - radius) / sr, 3)])
    if not points:
        return {
            "state": "unmeasured",
            "offsets": [],
            "skipped": skipped,
            "review": True,
        }
    times, lag = np.array(points).T
    enough = len(points) >= 3 and times[-1] - times[0] >= max(6, len(raw) / sr * 0.5)
    drift = (
        round(float(theilslopes(lag, times).slope * (times[-1] - times[0])), 3)
        if enough
        else None
    )
    flagged = not enough or abs(drift) > 12 or abs(lag).max() > 20
    return {
        "state": "review" if flagged else "measured",
        "offsets": points,
        "skipped": skipped,
        "drift_ms": drift,
        "review": bool(flagged),
    }
