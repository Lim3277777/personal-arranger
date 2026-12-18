"""Sectional vocal balance and non-destructive, phrase-length orchestral rides."""

import numpy as np
import continuity as c
import workbench as wb
from pydantic import BaseModel, Field


class Cue(BaseModel):
    tracks: list[int] = Field(min_length=1, max_length=100)
    start: float = Field(ge=0)
    end: float = Field(gt=0)
    db: float = Field(ge=-5, le=5)
    fade: float = Field(default=0.45, ge=0.06, le=8)


def apply(score, cues):
    if not 1 <= len(cues) <= 128:
        raise ValueError("Choose 1–128 phrases")
    data = {}
    for q in cues:
        if q.end > score["duration"] or q.end - q.start < 0.16:
            raise ValueError("Cue outside song or too short")
        for i, t in zip(q.tracks, wb.resolve_ids(score, q.tracks)):
            if "audio" in t or t.get("muted"):
                raise ValueError("Choose active scored instruments")
            w = min(q.fade, (q.end - q.start) * 0.49)
            data.setdefault(i, []).append(
                [(q.start, 0), (q.start + w, q.db), (q.end - w, q.db), (q.end, 0)]
            )
    curves = {}
    for i, rows in data.items():
        knots = sorted(set(a for row in rows for a, _ in row))
        gains = sum(np.interp(knots, *zip(*row)) for row in rows)
        if np.max(abs(gains)) > 5.00001:
            raise ValueError("Overlapping rides exceed 5 dB")
        curves[i] = [[round(a, 6), round(float(b), 4)] for a, b in zip(knots, gains)]
    changed = []
    for i, cv in curves.items():
        t = score["tracks"][i - 1]
        if cv != t.get("spotlight_db"):
            t["spotlight_db"] = cv
            changed.append(i)
    return changed


def report(score, folder, voice, seconds=16):
    wb.resolve_ids(score, [voice])
    if not 4 <= seconds <= 60:
        raise ValueError("Section length 4–60 seconds")
    if score["tracks"][voice - 1].get("muted"):
        raise ValueError("Voice muted")

    def levels(x):
        return 10 * np.log10(
            1e-12 + np.mean(x[: len(x) // 8820 * 8820].reshape(-1, 17640) ** 2, axis=1)
        )

    files = c.printed(score, folder)
    if len(files) < 2:
        raise ValueError("Need a vocal and accompaniment")
    v = levels(c.read_mix(score, files[voice - 1]))
    if v.max() < -90:
        raise ValueError("Voice is silent")
    total = 0
    parts = {}
    for i, f in enumerate(files, 1):
        if i == voice:
            continue
        y = c.read_mix(score, f)
        total = total + y
        parts[i] = levels(y)
    b = levels(total)
    sections = []
    for j in range(0, len(v), seconds * 5):
        sel = slice(j, j + seconds * 5)
        mask = (v[sel] > v.max() - 24) & (b[sel] > -85)
        delta = (v[sel] - b[sel])[mask]
        front = sorted(
            ((i, round(float(np.percentile(w[sel], 80)), 1)) for i, w in parts.items()),
            key=lambda x: -x[1],
        )
        sections.append(
            dict(
                start=j / 5,
                end=min(len(v), j + seconds * 5) / 5,
                voice_seconds=round(0.2 * len(delta), 1),
                voice_minus_backing_db=[
                    round(float(a), 2) for a in np.percentile(delta, [15, 50, 85])
                ]
                if len(delta) >= 5
                else None,
                front_p80_dbfs=[r for r in front[:4] if r[1] > -85],
            )
        )
    silent = np.r_[False, v < v.max() - 20, False]
    edges = np.flatnonzero(silent[1:] != silent[:-1]).reshape(-1, 2)
    spaces = [
        [a / 5.0, z / 5.0] for a, z in edges if z - a >= 3 and a > 0 and z < len(v)
    ]
    return dict(
        sections=sections,
        answer_spaces=spaces,
        basis="200 ms stereo RMS, active voice within 24 dB of peak block. P15/50/85. Instrument P80 by score ID. Gaps below -20 dB relative for >=0.6 s. Inspect spill, rests and masking by ear.",
    )
