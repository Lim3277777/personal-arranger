"""Short, level-controlled listening trials and MIDI-independent pitch checks."""

import base64
import io
import numpy as np
import soundfile as sf
import soxr
import review
import phrase_core as pc
from phrase_core import S


def pair(left, right, order="AB", match=True):
    if (
        order not in ("AB", "BA", "AA", "BB")
        or left.shape != right.shape
        or not S <= len(left) <= 12 * S
    ):
        raise ValueError("Compare 1–12 seconds on the same timeline")
    takes = [x.copy() for x in (left, right)]
    for y in takes:
        ramp = np.sin(np.linspace(0, np.pi / 2, 750))[:, None] ** 2
        y[:750] *= ramp
        y[-750:] *= ramp[::-1]
    measures = [review.volume(t) for t in takes]
    levels = [x["integrated_lufs"] for x in measures]
    if any(x is None or x <= -65 for x in levels):
        raise ValueError("Choose a non-silent full phrase")
    trims = [min(levels) - x if match else 0 for x in levels]
    margin = min(
        0, -1.2 - max(m["true_peak_dbtp"] + t for m, t in zip(measures, trims))
    )
    for clip, g in zip(takes, trims):
        clip *= 10 ** ((g + margin) / 20)
    result = np.concatenate(
        [
            takes[int(order[0] == "B")],
            np.zeros((round(0.45 * S), 2), "f"),
            takes[int(order[1] == "B")],
        ]
    )
    return result, dict(
        start_second=len(left) / S + 0.45,
        input_lufs=levels,
        trim_db=[round(g + margin, 3) for g in trims],
        match=match,
    )


def wav(y):
    from mcp.types import AudioContent

    out = io.BytesIO()
    x = soxr.resample(y, S, 24000)
    sf.write(
        out,
        x / max(1, float(abs(x).max()) / 0.99),
        24000,
        format="WAV",
        subtype="PCM_16",
    )
    return [
        AudioContent(
            type="audio",
            mimeType="audio/wav",
            data=base64.b64encode(out.getvalue()).decode(),
        )
    ]


def detect(y, targets, start):
    """Transcribe first. Only then match event pitch & temporal overlap."""
    import ingest

    if pc.db(y) < -70:
        return []
    try:
        events = ingest.poly(y, "pf", 120)["tracks"][0]["notes"]
    except ValueError as exc:
        if "No pitched notes" not in str(exc):
            raise
        return []
    hit = []
    for i, (a, d, k, *_) in enumerate(targets, 1):
        a -= start
        if any(
            p == k and min(a + d, t + u) - max(a, t) >= min(0.16, d * 0.45)
            for t, u, p, *_ in events
        ):
            hit.append(i)
    return hit


def check(mix, stem, voice, targets, start):
    if not 1 <= len(targets) <= 48:
        raise ValueError("Choose 1–48 notes")
    own = detect(stem, targets, start)
    all_hits = detect(mix, targets, start)
    rest = detect(mix - stem, targets, start)
    return dict(
        notes=len(targets),
        isolated=own,
        full=all_hits,
        without=rest,
        distinct_in_mix=sorted((set(own) & set(all_hits)) - set(rest)),
        mix=review.volume(mix),
        stem_db=pc.db(stem),
        others_db=pc.db(mix - stem),
        vocal_db=pc.db(voice) if voice is not None else None,
        basis="Basic Pitch on solo, mix, mix minus solo. IDs start at 1. A recovered pitch is not a listener memory score.",
    )


def gaps(s, files, voice, seconds):
    import reaper_media

    t = pc.part(s, voice)
    if "audio" not in t or files[voice - 1].muted or not 1 <= seconds <= 10:
        raise ValueError("Choose a playing vocal audio track and 1–10 seconds")
    f = files[voice - 1]
    step = S // 20
    power = []
    for lo in range(0, f.total, 20 * S):
        y = reaper_media.read(f, lo, min(lo + 20 * S, f.total))
        power.extend(
            np.mean(y[: len(y) // step * step].reshape(-1, step * 2) ** 2, axis=1)
        )
    level = 10 * np.log10(np.asarray(power) + 1e-14)
    if max(level) < -60:
        raise ValueError("Silent source")
    threshold = max(-64, float(np.percentile(level, 97)) - 19)
    pauses = np.flatnonzero(np.diff(np.r_[False, level < threshold, False])).reshape(
        -1, 2
    )
    windows = []
    for a, b in pauses:
        if b - a < 20 * seconds:
            continue
        lo, hi = int(a * step), int(b * step)
        focus = []
        for i, q in enumerate(files, 1):
            if i != voice and not q.muted:
                rms = pc.db(reaper_media.read(q, lo, hi))
                if rms > -68:
                    focus.append((rms, i, s["tracks"][i - 1]["name"]))
        windows.append(
            dict(start=a / 20, end=b / 20, foreground=sorted(focus, reverse=True)[:3])
        )
    return dict(
        vocal_threshold_db=round(threshold, 1),
        pauses=windows,
        note="Active-track RMS, not a judgment of importance. Check breaths and harmonic fit.",
    )


def probe(sequence, held):
    """A known-answer stimulus for the same transport as the music."""
    if len(sequence) != 6 or set(sequence) != {"L", "H"} or not 1 <= held <= 6:
        raise ValueError("Use six mixed L/H tones and a one-based position")
    pieces = [np.zeros(round(0.25 * S))]
    for j, c in enumerate(sequence, 1):
        x = np.arange(round(S * (0.73 if j == held else 0.31))) / S
        tone = np.sin(x * 2 * np.pi * (280 if c == "L" else 860))
        signal = 0.24 * tone * np.minimum(1, 110 * np.minimum(x, x[-1] - x))
        pieces.extend([signal, np.zeros(round((0.67 if j in (3, 6) else 0.22) * S))])
    return np.repeat(np.concatenate(pieces)[:, None], 2, axis=1).astype("f")
