"""Read-only A/B model test. Only substitute reproducible, isolated guitar parts."""

import numpy as np
import guitar_take as gt, reaper_media as rm
from reaper_media import S
import phrase_core as pc


def backing_pair(s, files, index):
    if not 1 <= index <= len(files):
        raise ValueError("Invalid track")
    t = s["tracks"][index - 1]
    plan = s.get("revision", {}).get("plan", {})
    if (
        plan.get("engine") != "guitar_take 5.9"
        or t.get("instrument") not in ("clean", "power", "double")
        or not t.get("strums")
    ):
        raise ValueError(
            "Select a printed 5.9 accompaniment with a dedicated strum window"
        )
    lo, hi = pc.span(s, *plan["solo"], 120)
    dur = s["duration"]
    if not 1 < dur <= 600:
        raise ValueError("Invalid duration")
    notes = [n for n in t["notes"] if not lo <= round(n[0] * S) < hi]
    if any(lo - 2 * S < n[0] * S < lo and (n[0] + n[1]) * S > lo for n in notes):
        raise ValueError("Overlapping voices")
    stem = files[index - 1]
    if stem.muted:
        raise ValueError("Select an active guitar")
    original = rm.read(stem, 0, None)
    candidate = original.copy()
    if not notes:
        raise ValueError("Missing accompaniment")
    part = dict(t, notes=notes)
    legacy = gt.backing(part, dur, plan["support_db"], legacy=True)
    fresh = gt.backing(part, dur, plan["support_db"])
    for start, end in ((0, lo), (hi + 2 * S, len(original))):
        if start >= end:
            continue
        span = slice(start, end)
        if abs(legacy[span] - original[span]).max() > 2.0e-5:
            raise ValueError("Printed media differs from 5.9. Do not substitute.")
        candidate[span] = fresh[span]
    return original, candidate


def compare(s, files, tracks, start, end, context, order):
    import ear

    a, b = pc.span(s, start, end, 12)
    if not 1 <= len(tracks) <= 4 or len(set(tracks)) != len(tracks):
        raise ValueError("Use 1–4 distinct guitars")
    if b - a < S:
        raise ValueError("Use at least one second")
    left = pc.mix(files, a, b, None if context else tracks)
    right = left.copy()
    for i in tracks:
        x, y = (
            lead_pair if pc.part(s, i).get("instrument") == "lead" else backing_pair
        )(s, files, i)
        right += y[a:b] - x[a:b]
    if np.max(abs(right - left)) < 1.0e-5:
        raise ValueError("Select a changed passage outside the preserved solo")
    return ear.pair(left, right, order)[0]


def lead_pair(s, files, index):
    import string_line as gl

    t = pc.part(s, index)
    plan = s.get("revision", {}).get("plan", {})
    if (
        plan.get("engine") != "guitar_take 5.9"
        or plan.get("playing") != "phrase"
        or not t.get("string_lines")
        or t.get("instrument") != "lead"
        or files[index - 1].muted
    ):
        raise ValueError("Select an active grouped 5.9 solo")
    a, b = pc.span(s, *plan["solo"], 120)
    dur = s["duration"]
    if not 1 < dur <= 600:
        raise ValueError("Invalid duration")
    lines = [gl.Line(**l) for l in t["string_lines"]]
    inside = [l for l in lines if a <= l.at * S < b]
    outside = [l for l in lines if not a <= l.at * S < b]

    def render(seq, legacy):
        return gt.solo(
            seq,
            dur,
            plan["drive"],
            plan["cabinet"],
            plan["echo"],
            plan["playing"],
            plan["pick_decay"],
            legacy=legacy,
            release_cents=None if legacy else [0] * len(seq),
        )

    # 5.9 printed its outer phrases separately. Keep the exact strums and
    # reverberation left when subtracting that reproduction.
    x = rm.read(files[index - 1], 0, None)
    old = render(inside, True) + render(outside, True)
    residual = x - old
    if (
        max(abs(residual[:a]).max(initial=0), abs(residual[b + 2 * S :]).max(initial=0))
        > 2.0e-5
    ):
        raise ValueError("Original 5.9 lead could not be verified")
    # Verify the centre too, excluding the printed sweep responses.
    import guitar_sweep as sw

    seq = [sw.Sweep(**st) for st in t["strums"]]

    def chords(n):
        return sw.track(
            gt, seq, a / S, n, "lead", plan["strum_db"] + 0.5, -0.065, inside
        )

    ref = chords(b - a)
    ext = chords(b - a + 2 * S)
    sl = slice(5000, len(ref) - 12000)
    scale = np.sum(ref[sl] * ext[sl], dtype=np.float64) / np.sum(
        ext[sl] * ext[sl], dtype=np.float64
    )
    edge = round(0.014 * S)
    ref[:edge] *= np.sin(np.linspace(0, np.pi / 2, edge))[:, None] ** 2
    expected = np.concatenate([ref[:-edge], ext[len(ref) - edge :] * scale])
    if (
        b + 2 * S > len(x)
        or not np.isfinite(expected).all()
        or abs(residual[a : b + 2 * S] - expected).max() > 2.0e-5
    ):
        raise ValueError("Could not isolate the 5.9 strums")
    return x, residual + render(lines, False)
