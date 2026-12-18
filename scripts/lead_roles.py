"""Audition a different role for a soloist without losing the source part."""

import copy
import numpy as np
import sound as fx
import performance, lead, guitar_touch


S = fx.s


def active(score):
    return dict(
        score,
        tracks=[
            part(t, t["answer_notes"]) if t.get("answer_notes") else t
            for t in score["tracks"]
        ],
    )


def part(track, notes):
    """Validate a playable interpretation against its original pitch/time anchors."""
    if track.get("amp") != "lead" or "audio" in track or not notes:
        raise ValueError("Expected a scored electric lead")
    orig = {(round(e[0], 6), e[2]): e for e in track["notes"]}
    t = copy.deepcopy(track)
    t.pop("answer_notes", None)
    t["notes"] = []
    t["flow"] = dict(track.get("flow", {}))
    t["flow"].pop("strokes", None)
    t["flow"].pop("strum", None)
    last = -1
    stop = max(e[0] + e[1] for e in track["notes"])
    for a, d, n, v in notes:
        if (
            (round(a, 6), n) not in orig
            or not 0.06 <= d <= 6
            or a < last - 1e-6
            or not 1 <= v <= 127
            or int(v) != v
        ):
            raise ValueError(
                "Use ordered anchors from this part, durations 0.06–6s and velocity 1–127"
            )
        src = orig[round(a, 6), n]
        last = a + d
        if last > stop + 0.001:
            raise ValueError("Beyond the last release")
        t["notes"].append(
            [a, d, n, int(v), "lead", src[5] if len(src) > 5 else t.get("pan", 0)]
        )
    lead.enable(t)
    return t


def simplify(tr):
    """Retain held notes, phrase openings and crests. Never sound through a written break."""
    t = copy.deepcopy(tr)
    lead.enable(t)
    kept = []
    for g, ns, end in performance.groups(t):
        for i, e in enumerate(ns):
            if (
                i
                and e[1] < 0.33
                and e[3] < ns[i - 1][3] + 12
                and e[2] <= max(n[2] for n in ns[:i]) + 2
                and e[0] + e[1] - kept[-1][0] < 2.8
            ):
                kept[-1][1] = round(e[0] + e[1] - kept[-1][0], 6)
            else:
                kept.append(list(e[:4]))
    part(t, kept)
    return kept


def play(x, tr):
    t = part(tr, tr["answer_notes"])
    groups = performance.groups(t)
    for g, es, k, tail in guitar_touch.contacts(t, groups):
        first = es[0]
        g.update(musicians=tr.get("musicians", 0.85), seed=tr.get("hand_seed", 0))
        # The vibrato belongs to the landing, and dies out before the next voice.
        g["vibrato"] = float(
            np.clip(0.038 + 0.0013 * (max(e[3] for e in es) - 53), 0.035, 0.115)
        )
        tail = (
            min(0.37, tail * 1.55) if g["stop"] == "ring" and not g["handoff"] else tail
        )
        next_at = min(
            [
                a
                for a, _ in t["flow"].get("rests", [])
                if a >= es[-1][0] + es[-1][1] - 1e-6
            ]
            + [r[0]["at"] for r in groups if r[0]["at"] > first[0]]
            + [float("inf")]
        )
        if not g["handoff"]:
            tail = min(tail, max(0, next_at - es[-1][0] - es[-1][1]))
        y = lead.gesture(es, g, k, tail)
        age = np.arange(len(y)) / S
        length = es[-1][0] + es[-1][1] - first[0]
        # Pick before opening the pedal. Retain definition on short answers.
        opening = min(
            0.32 * length,
            0.024
            if g["connected"]
            else 0.055 + 0.115 * np.clip((length - 0.3) / 1.2, 0, 1),
        )
        y *= np.sin(np.minimum(1, age / opening) * np.pi / 2) ** 1.3
        if not g["handoff"] and g["stop"] != "damp":
            y *= (
                0.36
                + 0.64
                * np.sin(
                    np.minimum(1, (age[-1] - age) / min(0.53, 0.52 * length))
                    * np.pi
                    / 2
                )
                ** 2
            )
        fx.put(x, first[0], y, 1, first[5])


def cabinet(x):
    # Low-gain parallel breakup with a little stereo time separation.
    clean = fx.filt(fx.filt(x, 105, "highpass"), 3150, order=3)
    wet = lead.amp(clean * 0.48)
    out = 0.53 * clean + 0.55 * wet
    for chan, dt in enumerate((0.174, 0.267)):
        n = round(dt * S)
        out[n:, chan] += 0.119 * fx.filt(clean[:-n, 1 - chan], 1700)
    return out


def lift(x, points):
    if points:
        vals = np.asarray(points, float)
        if (
            vals.ndim != 2
            or vals.shape[1] != 2
            or not np.isfinite(vals).all()
            or np.any(np.diff(vals[:, 0]) <= 0)
            or vals[0, 0] < 0
            or np.max(abs(vals[:, 1])) > 6
        ):
            raise ValueError("Ordered, finite mix moves within 6 dB required")
        fx.amp(x, [(a, 10 ** (v / 20)) for a, v in points])


def compare(ground, old, answer, dest):
    """Identical backing and timing. Loudness-match the three mixes, no upward normalization."""
    import review, subprocess, imageio_ffmpeg

    if (
        ground.shape != old.shape
        or old.shape != answer.shape
        or ground.ndim != 2
        or ground.shape[1] != 2
    ):
        raise ValueError("Mismatched clips")
    clips = [ground + old, ground + answer, ground.copy()]
    for x in clips:
        width = min(int(0.065 * S), len(x) // 4)
        fade = np.sin(np.linspace(0, np.pi / 2, width)) ** 2
        x[:width] *= fade[:, None]
        x[-width:] *= fade[::-1, None]
    pre = [review.volume(x) for x in clips]
    if any(
        v["integrated_lufs"] is None
        or v["integrated_lufs"] < -60
        or v["true_peak_dbtp"] is None
        for v in pre
    ):
        raise ValueError("Select a passage with audible accompaniment")
    level = min(
        min(v["integrated_lufs"], v["integrated_lufs"] - v["true_peak_dbtp"] - 1.7)
        for v in pre
    )
    for x, v in zip(clips, pre):
        x *= 10 ** ((level - v["integrated_lufs"]) / 20)
    gap = np.zeros((round(0.75 * S), 2), "f")
    y = np.concatenate([clips[0], gap, clips[1], gap, clips[2]])
    subprocess.run(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-nostdin",
            "-n",
            "-loglevel",
            "error",
            "-f",
            "f32le",
            "-ar",
            str(S),
            "-ac",
            "2",
            "-i",
            "-",
            "-c:a",
            "aac",
            "-b:a",
            "288k",
            str(dest),
        ],
        input=y.astype("<f4").tobytes(),
        check=True,
    )
    return dict(
        levels=[review.volume(x) for x in clips],
        start_seconds=[j * (len(old) / S + 0.75) for j in range(3)],
        order=["原主音", "减少主音", "撤下主音"],
    )
