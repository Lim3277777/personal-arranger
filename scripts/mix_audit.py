"""Locate possible interference. These are level differences, never a masking threshold."""

import numpy as np

import phrase_core as pc
import reaper_media as rm
from reaper_media import S

BANDS = (
    (45, 145),
    (150, 360),
    (360, 860),
    (860, 1600),
    (1600, 3600),
    (3600, 6800),
    (6800, 11800),
)


def spectrum(x):
    n = S // 10
    frames = np.lib.stride_tricks.sliding_window_view(x, n, axis=0)[:: n // 2]
    return np.fft.rfft(frames * np.hanning(n).astype("f"), axis=2).astype(
        np.complex64
    ) / (n * np.sqrt(0.375))


def level(z, lo, hi):
    return 10 * np.log10(
        np.sum(abs(z[:, :, (lo + 9) // 10 : (hi + 9) // 10]) ** 2, axis=(1, 2)) + 1e-14
    )


def assess(target, rest, parts, start, top=2):
    k = spectrum(target)
    bed = spectrum(rest)
    metrics = []
    for lo, hi in BANDS:
        voice = level(k, lo, hi)
        music = level(bed, lo, hi)
        active = voice > max(-65, voice.max() - 26)
        if active.sum() < 2:
            continue
        overlap = active & (music > max(-65, music.max() - 26))
        if not overlap.any():
            continue
        diff = voice[overlap] - music[overlap]
        idx = np.flatnonzero(overlap)[np.argmin(diff)]
        dominant = np.flatnonzero(overlap)[
            np.argmin(abs(diff - np.percentile(diff, 90)))
        ]
        metrics.append(
            (
                overlap,
                music,
                {
                    "hz": [lo, hi],
                    "overlap_pct": round(float(100 * overlap.sum() / active.sum()), 1),
                    "target_minus_bed_db": np.percentile(diff, [10, 50, 90])
                    .round(2)
                    .tolist(),
                    "review_at": round(start + 0.05 * idx + 0.05, 3),
                    "dominant_at": round(start + 0.05 * dominant + 0.05, 3),
                    "active_windows": int(active.sum()),
                    "overlap_windows": int(overlap.sum()),
                    "exposed_pct": round(
                        float(100 * (active.sum() - overlap.sum()) / active.sum()), 1
                    ),
                    "contributors": [],
                },
            )
        )
    for j, x in parts:
        if np.max(abs(x)) < 0.00005:
            continue
        z = spectrum(x)
        without = bed - z
        for active, music, m in metrics:
            lo, hi = m["hz"]
            part = level(z, lo, hi)
            use = active & (part > max(-70, part.max() - 28))
            if use.sum() < 2:
                continue
            change = (music - level(without, lo, hi))[use]
            m["contributors"].append(
                {
                    "track": j,
                    "active_pct": round(float(100 * use.sum() / active.sum()), 1),
                    "drop_db_p50": round(float(np.median(change)), 2),
                    "drop_db_p90": round(float(np.percentile(change, 90)), 2),
                }
            )
    for _, _, m in metrics:
        m["contributors"].sort(
            key=lambda x: x["drop_db_p50"] * x["active_pct"], reverse=True
        )
        m["contributors"] = m["contributors"][:top]
    return [m for _, _, m in metrics]


def inspect(score, files, target, start, end):
    a, b = pc.span(score, start, end, 15)
    pc.part(score, target)
    x = rm.read(files[target - 1], a, b)
    if pc.db(x) < -65:
        raise ValueError("Choose a window where the target plays")
    y = pc.mix(files, a, b) - x
    parts = (
        (j, rm.read(f, a, b))
        for j, f in enumerate(files, 1)
        if j != target and not f.muted
    )
    return {
        "target": target,
        "band_windows": assess(x, y, parts, start),
        "interpretation": "100 毫秒立体声窗，每 50 毫秒计算一次。目标减其余各轨之和为 P10/50/90。撤轨后其余声部频带电平的下降量可为负。只筛选合奏复听点，不表示人耳听不见。",
    }


def keyed_balance(session, key, start, end, exclude):
    """Hold faders and compression fixed. Sum all non-vocal parts before mastering."""
    import mixdesk as md

    a, b = pc.span(session["score"], start, end, 12)
    muted = set([key, *exclude])
    for j in muted:
        if pc.part(session["score"], j).get("muted"):
            raise ValueError("Select active tracks")
    lo = max(0, (a - 5 * S) // md.BLOCK * md.BLOCK)
    buses = [bus for bus in session["plan"].buses if bus.key == key and bus.fx.dynamic]
    if not buses:
        raise ValueError("No dynamic buses keyed by this track")
    _, ctrl, _, _ = md.control_room(
        session["score"], session["read"], session["plan"], lo, b
    )
    from dataclasses import replace

    off = {j for bus in buses for j in bus.parts}
    enabled = np.zeros((b - lo, 2), "f")
    bypass = enabled.copy()
    for j, t in enumerate(session["score"]["tracks"], 1):
        if j in muted or t.get("muted"):
            continue
        x = session["read"](j, lo, b)
        wet = ctrl[j].apply(x) if j in ctrl else x
        enabled += wet
        bypass += (
            replace(ctrl[j], carve=np.zeros_like(ctrl[j].carve)).apply(x)
            if j in off
            else wet
        )
    dry = spectrum(bypass[a - lo :])
    wet = spectrum(enabled[a - lo :])
    out = []
    for low, high in BANDS:
        base = level(dry, low, high)
        use = base > max(-65, base.max() - 30)
        if not use.any():
            continue
        delta = (base - level(wet, low, high))[use]
        out.append(
            dict(
                hz=[low, high],
                windows=int(use.sum()),
                loss_db_p50_p90=np.percentile(delta, [50, 90]).round(3).tolist(),
            )
        )
    return dict(
        excluded=sorted(muted),
        buses=[bus.name for bus in buses],
        bands=out,
        scope="Pre-master summed bed, keyed dynamic EQ bypassed in memory. Positive means attenuation. 100 ms windows, not LUFS.",
    )
