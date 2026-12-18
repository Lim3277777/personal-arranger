"""Evidence from the saved plain RPP, score and separate drum re-render. Keep human votes open."""

from pathlib import Path
import tempfile
import numpy as np
import soundfile as sf
import ensemble, studio, review, phrase_core as pc, reaper_media as rm

S = 44100


def levels(y, secs):
    n = round(S * secs)
    a = y[: len(y) // n * n].reshape(-1, n, 2)
    return 10 * np.log10(1e-14 + np.mean(a * a, axis=(1, 2), dtype=np.float64))


def window(y, a, b):
    lo = round(a * S)
    hi = round(b * S)
    if not 0 <= lo < hi <= len(y):
        raise ValueError("Invalid event or missing release")
    return pc.db(y[lo:hi])


def spread(x):
    return (
        round(float(np.percentile(x, 90) - np.percentile(x, 10)), 2)
        if len(x) > 1
        else 0.0
    )


def hits(t, y, kind):
    events = [
        n
        for n in t["notes"]
        if len(n) >= 5 and n[4] == kind and n[0] + 0.06 <= len(y) / S
    ]
    strength = {n[3] for n in events}
    power = [window(y, n[0], n[0] + 0.06) for n in events]
    return dict(
        hits=len(events),
        velocities=len(strength),
        range_db=spread(power),
        passed=len(strength) >= 8
        and spread(power) >= 3
        and min(power, default=-140) > -90,
    )


def guitar(t, y):
    notches = []
    fades = []
    peaks = []
    for a, _, _ in t.get("fret_changes", []):
        v = window(y, a - 0.015, a + 0.015)
        peaks.append(v)
        notches.append(
            min(window(y, a - 0.055, a - 0.025), window(y, a + 0.025, a + 0.055)) - v
        )
    for line in t.get("string_lines", []):
        end = line["at"] + sum(
            n["seconds"] for st in line["strokes"] for n in st["tones"]
        )
        off = end + line["tail"]
        fades.append(
            round(
                window(y, max(line["at"], end - 0.4), end) - window(y, off - 0.05, off),
                2,
            )
        )
    count = len(t.get("midi_strokes", []))
    valid = bool(
        notches
        and count
        and len(notches) + count == len(t["notes"])
        and min(peaks) > -80
    )
    return (
        dict(
            passed=valid and max(notches) < 9,
            changes=len(notches),
            picks=count,
            worst_dip_db=round(max([0] + notches), 2),
        ),
        dict(passed=bool(fades and min(fades) >= 12), release_db=fades),
    )


def bowed(t, y):
    cc = [len({v for a, k, v in t.get("cc", []) if k == c}) for c in (1, 11)]
    db = levels(y, 0.1)
    r = spread(db[db > -60])
    return dict(
        track=t["name"],
        cc1=cc[0],
        cc11=cc[1],
        range_db=r,
        passed=min(cc) >= 8 and r >= 3,
    )


def bus(p, s, ids, files):
    if not s.get("ensemble") or len(ids) < 2:
        return dict(passed=False)
    with tempfile.TemporaryDirectory() as td:
        rows = [{} for _ in files]
        mix = np.zeros((files[0].total, 2), "f")
        for i in ids:
            x = studio.render_part(p, s, i)
            rows[i]["file"] = str(i) + ".wav"
            mix += x
            sf.write(Path(td) / rows[i]["file"], x, S, "FLOAT")
        result = ensemble.drum_bus(Path(td), rows, s, mix)
        rooms = [float(s["tracks"][i].get("room", 0)) for i in ids]
        correlations = []
        for i in ids:
            x = sf.read(Path(td) / rows[i]["file"], dtype="float32")[0][::16].astype(
                float
            )
            y = rm.read(files[i], 0, None)[::16].astype(float)
            correlations.append(
                round(
                    float(
                        np.sum(x * y)
                        / max(1e-14, np.sqrt(np.sum(x * x) * np.sum(y * y)))
                    ),
                    5,
                )
            )
        return dict(
            **result,
            room=rooms,
            print_correlation=correlations,
            passed=bool(
                min(rooms) > 0
                and min(correlations) > 0.95
                and 0 < result.get("maximum_reduction_db", 0) <= 4
            ),
        )


def tally(checks):
    passed = sum(bool(c["passed"]) for c in checks.values())
    return dict(
        confirmed=passed,
        criteria=len(checks) + 2,
        verified_percent=round(100 * passed / (len(checks) + 2), 1),
        technical=checks,
        listening_pending=[
            "吉他换音、收尾是否像真人演奏",
            "整体平衡、能否记住伴奏并听清原唱",
        ],
        scope="等权工程清单，未评听感不计分，不代表逼真度。",
    )


def audit(p, s, rpp, voice, gtr):
    f = rm.tracks(s, rpp)
    vt = pc.part(s, voice)
    gt = pc.part(s, gtr)
    if voice == gtr or "audio" not in vt or f[voice - 1].muted:
        raise ValueError("Select an audible printed voice and a different lead track")
    if not 1 <= s["duration"] <= 600:
        raise ValueError("Review at most ten minutes")
    n = f[0].total
    allmix = np.zeros((n, 2), "f")
    raw = []
    bow = []
    kit = []
    checks = {}
    for i, (t, file) in enumerate(zip(s["tracks"], f)):
        if t.get("flow", {}).get("live_kit"):
            kit.append(i)
        if file.muted:
            continue
        y = rm.read(file, 0, None)
        if not np.isfinite(y).all() or file.gain <= 0:
            raise ValueError("Invalid levels")
        allmix += y
        if i == voice - 1:
            v = y
        else:
            raw.append(float(abs(y).max()) / file.gain)
        if t.get("bow"):
            bow.append(bowed(t, y))
        if i in kit:
            for k in ("kick", "hat"):
                if t.get("instrument") == k:
                    checks[k] = hits(t, y, k)
    for k in ("kick", "hat"):
        checks.setdefault(k, dict(passed=False))
    checks["strings"] = dict(
        tracks=bow, passed=bool(bow and all(q["passed"] for q in bow))
    )
    good = sum(10 ** (-12 / 20) <= a < 1 for a in raw)
    checks["print"] = dict(
        stems=len(raw),
        in_range=good,
        passed=bool(raw and good >= 0.95 * len(raw) and max(raw) < 1),
    )
    a = levels(v, 0.2)
    b = levels(allmix - v, 0.2)
    active = a > max(-50, float(np.max(a)) - 24)
    diff = round(float(np.median((a - b)[active])), 2) if active.any() else None
    master = review.volume(allmix)
    checks["balance"] = dict(
        **master,
        voice_minus_band_db=diff,
        passed=bool(
            diff is not None
            and abs(diff) <= 3
            and master["true_peak_dbtp"] is not None
            and master["true_peak_dbtp"] <= -1
        ),
    )
    checks["joins"], checks["tails"] = guitar(gt, rm.read(f[gtr - 1], 0, None))
    checks["bus"] = bus(p, s, kit, f)
    result = tally(checks)
    result["phrases"] = replies(gt.get("string_lines", []), v)
    return result


def replies(lines, v):
    """Descriptive cues. No preference model or automatic filling of rests."""
    report = []
    prior = []
    last = 0
    gate = max(-50, float(np.max(levels(v, 0.2))) - 24)
    for l in lines:
        a = l["at"]
        start = a
        notes = []
        picks = []
        patterns = []
        for stroke in l["strokes"]:
            picks.append(a)
            for n in stroke["tones"]:
                notes.append(n["pitch"])
                a += n["seconds"]
        for i in range(len(notes) - 2):
            shape = tuple(np.diff(notes[i : i + 3]).tolist())
            if shape != (0, 0):
                patterns.append(shape)
        matches = [at for at, other in prior if set(patterns).intersection(other)]
        db = window(v, start, min(a, start + 0.2))
        overlap = [round(t, 3) for t in picks if window(v, t, t + 0.08) > gate]
        report.append(
            dict(
                at=start,
                voice_at_entry_db=db,
                picks=len(picks),
                picks_over_voice=overlap,
                prior_three_note_intervals_at=matches,
                lead_rest_s=round(start - last, 3),
            )
        )
        prior.append((start, patterns))
        last = a + l["tail"]
    return report
