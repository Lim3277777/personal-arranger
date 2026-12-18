"""Read-only inspection of printed, polyphonic guitar parts. No inferred re-plucks on left-hand gestures."""

import numpy as np
from scipy.signal import correlate
import soundfile as sf
import guitar_sweep as sweep
import guitar_motion as motion
import string_line as line
from collections import Counter
from reaper_media import S


def gestures(track):
    explicit = []
    printed = set()
    for raw in track.get("strums", []):
        e = sweep.Sweep(**raw)
        notes = list(sweep.events(e))
        for _, p, t, _ in notes:
            printed.add((round(t, 6), p))
        explicit.append(
            (
                e.at,
                e.at + e.hold,
                tuple(n[1] for n in notes),
                e.way if not e.mute else "mute",
            )
        )
    joins = []
    if track.get("string_lines"):
        for raw in track["string_lines"]:
            l = line.Line(**raw)
            times, _ = motion.schedule(l)
            for j, st in enumerate(l.strokes):
                at = l.at + times[j]
                stop = l.at + times[j + 1]
                explicit.append((at, stop, (st.tones[0].pitch,), "pick"))
                if j:
                    joins.append(
                        (
                            at,
                            "repick"
                            if st.string == l.strokes[j - 1].string
                            else "cross",
                        )
                    )
                cur = at
                for h, n in enumerate(st.tones):
                    if h:
                        joins.append((cur, n.move))
                    cur += n.seconds * (stop - at) / line.duration(st)
    else:
        rows = []
        for n in sorted(track["notes"]):
            if (round(n[0], 6), n[2]) in printed:
                continue
            if not rows or n[0] - rows[-1][0][0] > 0.045:
                rows.append([])
            rows[-1].append(n)
        for group in rows:
            explicit.append(
                (
                    group[0][0],
                    max(n[0] + n[1] for n in group),
                    tuple(n[2] for n in group),
                    "chord" if len(group) > 1 else "pick",
                )
            )
    return sorted(explicit), joins


def audit(tr, wav):
    rows, joins = gestures(tr)
    warnings = []
    previous = {}
    duplicates = []
    early = []
    tested = 0
    rests = tr.get("flow", {}).get("rests", [])
    stale = [
        round(float(x[0]), 4)
        for x in rows
        if x[3] in ("up", "down", "mute") and any(a <= x[0] < b for a, b in rests)
    ]
    with sf.SoundFile(wav) as src:
        if src.samplerate != S:
            raise ValueError("Expected 44100 Hz")

        def block(at, n):
            pos = round(at * S) - getattr(wav, "offset", 0)
            if pos < 0 or pos + n > len(src):
                return None
            src.seek(pos)
            return src.read(n, always_2d=True) * getattr(wav, "gain", 1)

        def db(x):
            return float(10 * np.log10(1.0e-14 + np.mean(x * x)))

        for i, (at, end, key, kind) in enumerate(rows):
            if end - at < 0.15 or kind == "mute":
                continue
            x = block(at, 6615)
            if x is None or db(x) < -65:
                continue
            k = (key, kind)
            x = x.mean(axis=1)
            x -= x.mean()
            if k in previous:
                before, v = previous[k]
                tested += 1
                corr = correlate(x, v, mode="full", method="fft")
                lag = round(0.004 * S)
                peak = float(np.max(corr[len(x) - 1 - lag : len(x) + lag])) / max(
                    1e-12, float(np.linalg.norm(x) * np.linalg.norm(v))
                )
                if peak >= 0.985:
                    duplicates.append(
                        dict(
                            first=round(before, 4),
                            second=round(at, 4),
                            similarity=round(min(1.0, peak), 5),
                        )
                    )
            previous[k] = (at, x)
            if end - at >= 0.85 and (
                i + 1 == len(rows) or rows[i + 1][0] >= end - 0.015
            ):
                tail = block(end - 0.50, round(0.48 * S))
                if tail is not None:
                    drop = db(tail[:5292]) - db(tail[-5292:])
                    if drop >= 15 and db(tail[-5292:]) < -50:
                        early.append(dict(stop=round(end, 4), drop_db=round(drop, 2)))
        for at, move in joins:
            x = block(at - 2640 / S, 5280)
            if x is None:
                continue
            levels = 10 * np.log10(1e-14 + np.mean(x.reshape(24, -1) ** 2, axis=1))
            ref = float(min(np.median(levels[:6]), np.median(levels[-6:])))
            dip = ref - float(min(levels[7:17]))
            if dip > 8 and ref > -60:
                warnings.append(
                    dict(second=round(float(at), 4), move=move, dip_db=round(dip, 2))
                )
    return dict(
        notes=len(tr["notes"]),
        picks=len(rows),
        contacts=dict(Counter(r[3] for r in rows)),
        joins=len(joins),
        legato=sum(m not in ("repick", "cross") for _, m in joins),
        flags=warnings[:24],
        similar_pairs_tested=tested,
        repeated_attacks=duplicates[:24],
        early_release_candidates=early[:24],
        rest_conflict_count=len(stale),
        rest_conflicts=stale[:8],
        muted=bool(getattr(wav, "muted", False)),
        guidance="起音比较前150毫秒，允许4毫秒偏移。尾音、连奏低谷和旧休止冲突仅供定位。请听原轨和合奏，不要自动补音。",
    )
