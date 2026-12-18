"""Review an actual sung handoff and reconcile saved gain nodes before reprinting."""

import numpy as np
import scipy.signal as sig
import performance
import phrase_core as pc
import reaper_media as rm


def reconcile(points, duration, tolerance=0.025):
    """Drop only redundant close nodes, bounding dB error at every original knot."""
    x = np.array(points, dtype=float)
    if (
        x.ndim != 2
        or x.shape[1] != 2
        or not 1 <= len(x) <= 4096
        or not np.isfinite(x).all()
        or np.any(np.diff(x[:, 0]) <= 0)
    ):
        raise ValueError("Expected distinct ordered time/gain pairs")
    y = x.copy()
    error = 0.0
    while True:
        ix = np.flatnonzero(np.diff(y[:, 0]) < 0.00999)
        if not len(ix):
            break
        choices = []
        for k in (ix[0], ix[0] + 1):
            if k == 0 or k == len(y) - 1:
                continue
            z = np.delete(y, k, axis=0)
            loss = float(abs(np.interp(x[:, 0], *z.T) - x[:, 1]).max())
            choices.append((loss, z))
        if not choices or min(v for v, _ in choices) > tolerance:
            raise ValueError(
                "Nearby gain nodes make an audible-risk step. Revise the lane."
            )
        error, y = min(choices, key=lambda item: item[0])
    return performance.curve(y.tolist(), duration), error


def audit(score, files, voice, at, detail=None):
    """No ASR. Compare printed foreground movement with a user-identified boundary."""
    pc.part(score, voice)
    if files[voice - 1].muted:
        raise ValueError("Select an active vocal stem")
    if not 0.6 <= at <= score["duration"] - 0.6:
        raise ValueError("Place the cue inside the song")
    if detail is not None:
        for j in detail:
            pc.part(score, j)
    rate = rm.S
    hop = round(0.05 * rate)
    center = round(at * rate)
    half = min(60, center // hop, (round(score["duration"] * rate) - center) // hop)
    a, b = center - half * hop, center + half * hop
    bp = sig.butter(3, [1350, 5700], btype="bandpass", fs=rate, output="sos")

    def power(x):
        return (x.reshape(-1, hop, 2).astype(float) ** 2).mean((1, 2))

    def db(p):
        return 10 * np.log10(1e-12 + p)

    def levels(y):
        return [
            round(float(db(seg.mean())), 1)
            for seg in np.split(y[half - 10 : half + 10], 4)
        ]

    paths = []
    holes = []
    labels = []
    for j, f in enumerate(files, 1):
        if f.muted or (detail is not None and j != voice and j not in detail):
            continue
        x = rm.read(f, a, b)
        en = power(x)
        if j != voice and en.max() < 1e-7:
            continue
        strength = levels(en)
        row = dict(
            track=j, db=strength, band_db=levels(power(sig.sosfilt(bp, x, axis=0)))
        )
        if j == voice:
            singer = row
            continue
        if max(strength) > -50:
            paths.append(row)
        y = db(en)
        # Interior dips only. Display their duration without assuming bad articulation.
        idx = np.flatnonzero(y < y.max() - 14)
        for g in np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1):
            if not 2 <= len(g) <= 10 or g[0] < 4 or g[-1] + 5 >= len(y):
                continue
            flank = min(y[g[0] - 4 : g[0]].max(), y[g[-1] + 1 : g[-1] + 5].max())
            if flank > -44 and flank - y[g].min() > 17:
                holes.append(
                    dict(
                        track=j,
                        at=round((a + int(g[0]) * hop) / rate, 4),
                        seconds=round(0.05 * len(g), 3),
                        floor_db=round(float(y[g].min()), 1),
                    )
                )
        for stroke in score["tracks"][j - 1].get("strums", []):
            if abs(stroke["at"] - at) < 0.65:
                labels.append((j, stroke["at"]))
    pairs = [
        (i, j, round(1000 * abs(x - y), 2))
        for k, (i, x) in enumerate(labels)
        for j, y in labels[k + 1 :]
        if i != j and abs(x - y) < 0.085
    ]
    paths.sort(key=lambda r: max(r["db"]), reverse=True)
    return dict(
        at=at,
        vocal=singer,
        parts=paths[:20],
        close_sweeps_ms=pairs[:20],
        dips=holes[:25],
        interpretation="四窗各250毫秒，从标记前半秒开始。db 是分轨 RMS，band_db 是 1350–5700 Hz 内能量。扫弦接近、前后较强的短空隙只提示复听。频带能量不代表歌词可懂度，不推断字界或自动补音。",
    )
