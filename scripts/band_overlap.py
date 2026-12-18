"""Contrast midrange attacks on matched audio, never infer musical intent from a meter."""

import numpy as np
import phrase_core as pc
import reaper_media as rm
from scipy.fft import rfft

S = rm.S
H = S // 50
RHYTHM = {"kick", "hat", "low", "ti", "cy", "sn", "bd"}


def features(y):
    """40 ms stereo power with 20 ms hops; retain both channels to avoid antiphase cancellation."""
    if y.ndim != 2 or y.shape[1] != 2 or len(y) < H * 10 or not np.isfinite(y).all():
        raise ValueError("Need stereo 44100 Hz PCM, >=200 ms")
    w = np.hanning(2 * H).astype("f4")
    frames = np.lib.stride_tricks.sliding_window_view(y, len(w), axis=0)[::H]
    bank = []
    for start in range(0, len(frames), 512):
        power = np.sum(abs(rfft(w * frames[start : start + 512], axis=-1)) ** 2, axis=1)
        bank.append(
            np.column_stack(
                [power[:, a:b].sum(axis=1) for a, b in [(8, 40), (40, 80), (80, 160)]]
            )
        )
    p = np.vstack(bank) / (len(w) * np.sum(w**2))
    lo = 10 * np.log10(1e-14 + p[:, 0])
    hi = 10 * np.log10(1e-14 + p[:, 1:].sum(axis=1))
    prev = np.median(np.column_stack([np.roll(hi, k) for k in (3, 4, 5, 6, 7)]), axis=1)
    prev[:7] = hi[:7]
    return hi - prev, lo, hi


# Exploratory onset prior measured on a small private mix, not a hearing threshold.
DEFAULT_RISE_DB = 4.10


def fit(y):
    """Calibrate on a matched rendered mix. Validate separately on another song."""
    a, b, c = features(y)
    active = (b > -48) & (c > -48)
    if active.sum() < 500:
        raise ValueError("Supply at least 10 seconds of active reference")
    return float(np.percentile(a[active], 90))


def inspect(score, files, focus, start, end, protect=None, rise_db=DEFAULT_RISE_DB):
    """Return suggested relative rides only. Do not duck a solo simply for being loud."""
    lo, hi = pc.span(score, start, end, 32)
    ids = set(range(1, len(files) + 1))
    if not 1 <= rise_db <= 12 or len(files) != len(score["tracks"]):
        raise ValueError("Check reference and track count")
    if not focus or set(focus) - ids or len(set(focus)) != len(focus):
        raise ValueError("Select distinct focus tracks, numbered from 1")
    if protect is None:
        protect = [
            j
            for j, t in enumerate(score["tracks"], 1)
            if j not in focus
            and t.get("instrument") not in RHYTHM
            and not files[j - 1].muted
        ]
    if (
        not protect
        or set(protect) - ids
        or set(protect) & set(focus)
        or len(set(protect)) != len(protect)
    ):
        raise ValueError("Select distinct competing tracks outside the focus group")
    if any(files[j - 1].muted for j in [*focus, *protect]):
        raise ValueError("Do not include muted parts")
    begin = max(0, lo // H - 8) * H
    stop = min(files[0].total, hi + H * 2)
    focused = pc.mix(files, begin, stop, focus)
    protected = pc.mix(files, begin, stop, protect)
    rest = pc.mix(files, begin, stop, ids - set(focus) - set(protect)) + protected
    mix = rest + focused
    rise, low, high = features(mix)
    _, _, fc = features(focused)
    _, _, bc = features(protected)
    _, _, other = features(rest)
    times = (np.arange(len(rise)) + 1) * H / S + begin / S
    eligible = (times >= start) & (times < end) & (low > -48) & (high > -48)
    # Require simultaneous competing energy and causal level contribution.
    # Suppress quiet bridges and let intentionally sparse solo entries breathe.
    gain = high - other
    mask = (
        eligible
        & (bc > -45)
        & (fc > bc - 3)
        & (fc > high - 6)
        & (gain > 1.5)
        & (rise > rise_db + 1)
    )
    severity = np.where(mask, np.minimum(rise - rise_db, gain), 0)
    events = []
    for idx in np.argsort(-severity):
        if not severity[idx] or len(events) >= 21:
            break  # 6 knots per event, 128-knot MCP limit
        sec = round(float(times[idx]), 5)
        if (
            sec < start + 0.09
            or sec > end - 0.20
            or any(abs(sec - e["at"]) < 0.34 for e in events)
        ):
            continue
        trim = -min(2.5, 0.45 * severity[idx])
        events.append(
            {
                "at": sec,
                "rise_db": round(float(rise[idx]), 2),
                "focus_db": round(float(fc[idx]), 2),
                "protect_db": round(float(bc[idx]), 2),
                "contribution_db": round(float(gain[idx]), 2),
                "trim_db": round(float(trim), 2),
            }
        )
    events.sort(key=lambda e: e["at"])
    points = []
    for event in events:
        x, g = event["at"], event["trim_db"]
        for dt, w in (
            (-0.08, 0),
            (-0.045, 0.5),
            (-0.012, 1),
            (0.04, 1),
            (0.11, 0.5),
            (0.19, 0),
        ):
            points.append([round(x + dt, 5), round(g * w, 3)])
    trial = mix
    if points:
        db = np.interp((np.arange(len(mix)) + begin) / S, *np.asarray(points).T)
        trial = rest + focused * (10 ** (db / 20))[:, None].astype("f4")
        after = features(trial)[0]
        for event in events:
            idx = np.argmin(np.abs(times - event["at"]))
            event["trial_rise_db"] = round(float(after[idx]), 2)
    return {
        "focus": list(focus),
        "protect": list(protect),
        "rise_reference_db": float(rise_db),
        "events": events,
        "points": points,
        "stats": {
            "active_frames": int(eligible.sum()),
            "before": pc.stats(mix[lo - begin : hi - begin]),
            "trial": pc.stats(trial[lo - begin : hi - begin]),
        },
        "caution": "候选点需等响试听。同一曲线作用于焦点组一次。保护主奏的有意重音。",
    }
