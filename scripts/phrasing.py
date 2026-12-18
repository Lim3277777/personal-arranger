"""Opt-in performance instructions. All windows are in seconds, [start, stop).
Never fill unlabelled rests. Keep the notes in the score and MIDI in agreement.
"""

import numpy as np
import sound as fx

GUITAR = {"power", "double", "clean", "lead", "slide", "bend", "release", "swell"}
DRUM = {"hat", "sn", "bd", "gi", "cy", "kick", "ti"}
S = 44100


def spans(tr, key):
    return tr.get("flow", {}).get(key, [])


def validate(tr, length):
    for key in ["sustain", "rests"]:
        stop = 0
        for a, b in spans(tr, key):
            if not stop <= a < b <= length:
                raise ValueError(f"{tr['name']}: check {key} bounds and order")
            stop = b
    if any(
        max(a, c) < min(b, d)
        for a, b in spans(tr, "sustain")
        for c, d in spans(tr, "rests")
    ):
        raise ValueError("Sustain and rest windows must not overlap")


def clusters(notes, spread=0.034):
    """Group a strummed chord by its first attack, not the last note of the preceding chord."""
    groups = []
    for e in sorted(notes):
        if not groups or e[0] - groups[-1][0][0] > spread:
            groups.append([])
        groups[-1].append(e)
    return groups


def articulation(e, tr):
    return e[4] if len(e) > 4 else tr.get("instrument")


def connect(tr, bpm):
    """Rewrite only expressly selected phrases. Stop at muted strokes or a new phrase."""
    ev = tr["notes"]
    groups = clusters(ev)
    beat = 60 / bpm
    edits = 0
    for x, y in zip(groups, groups[1:]):
        a = x[0][0]
        b = y[0][0]
        if not any(lo <= a < b < hi for lo, hi in spans(tr, "sustain")):
            continue
        if any(articulation(e, tr) not in GUITAR for e in x + y):
            continue
        if any(u <= b and v > a for u, v in spans(tr, "rests")):
            continue
        if tr.get("amp") == "lead" and (len(x) > 1 or len(y) > 1):
            continue
        for e in x:
            gap = b - e[0] - e[1]
            # Keep repeated pitches as distinct strikes. Don't move any note-on.
            if (
                0.004
                < gap
                <= min(beat * tr.get("flow", {}).get("max_gap_beats", 0.62), 0.36)
            ):
                d = b - e[0] - 0.002
                if d > e[1] and e[1] >= min(0.12, beat * 0.23):
                    e[1] = round(d, 6)
                    edits += 1
    return edits


def guitar_edges(events, tr):
    """Look ahead across strums, with separate handling for a new pick and a phrase ending."""
    groups = clusters(events)
    for i, g in enumerate(groups):
        t = g[0][0]
        prev = groups[i - 1] if i else []
        leg = bool(
            prev
            and t - max(q[0] + q[1] for q in prev) < 0.052
            and any(a <= prev[0][0] < t < b for a, b in spans(tr, "sustain"))
        )
        nxt = groups[i + 1][0][0] if i + 1 < len(groups) else np.inf
        for e in g:
            a, d, p, v, k, pan = e
            # The held part can cross a chord by a few ms, but the distorted tails mustn't run under it.
            tail = 0.035 if k == "mute" else 0.050 if nxt - a - d < 0.080 else 0.135
            if tr.get("amp") == "glass":
                tail = 0.12 if nxt - a - d < 0.08 else 0.21
            yield e, leg, tail


def kit(k, p, d, v):
    """Shape acoustic tails separately from beat precision. Use velocity for colour."""
    if k in ("bd", "cy", "ti", "gi"):
        y, pre = fx.sample(k, p, d, v / 90)
        dur = {"bd": 1.34, "cy": 3.35, "gi": 0.78, "ti": min(1.65, d + 0.37)}[k]
        t = np.arange(len(y)) / S
        e = np.cos(np.pi * 0.5 * np.clip((t - 0.11) / (dur - 0.11), 0, 1)) ** 2
        if k == "ti" and d < 0.55:
            e *= np.exp(-1.75 * t)
        return (y * e[:, None]).astype("f"), pre
    rand = fx.rng
    if k == "hat":
        t = fx.clock(0.28)
        z = rand.standard_normal(len(t), dtype="f")
        # Light metal wash with a short contact and softer, longer air. No stereo ping-pong repeats.
        contact = fx.filt(z, [5480, 12000], "bandpass")
        air = fx.filt(z, [3720, 9700], "bandpass")
        y = 0.48 * contact * np.exp(-44 * t) + 0.47 * air * np.exp(
            -(20 + rand.uniform(-2, 2)) * t
        )
        return (y * fx.gate(t, 0.004, 0.064)).astype("f"), 0
    if k == "sn":
        t = fx.clock(0.46)
        body = (
            0.41
            * np.sin(2 * np.pi * (177 * t + 1.23 * (1 - np.exp(-67 * t))))
            * np.exp(-15 * t)
        )
        z = fx.filt(rand.standard_normal(len(t), dtype="f"), [970, 8400], "bandpass")
        y = body + z * (0.51 * np.exp(-12.6 * t) + 0.21 * np.exp(-42 * t))
        return (y * fx.gate(t, 0.0023, 0.10)).astype("f"), 0
    if k == "kick":
        t = fx.clock(0.61)
        phase = 2 * np.pi * (48 * t + 2.12 * (1 - np.exp(-47 * t)))
        y = (np.sin(phase) + 0.16 * np.sin(2 * phase + 0.2)) * np.exp(-7.95 * t)
        y += (
            0.054
            * fx.filt(rand.standard_normal(len(t), dtype="f"), 2700)
            * np.exp(-80 * t)
        )
        return (y * fx.gate(t, 0.002, 0.081)).astype("f"), 0
    return fx.synth(k, p, d), 0


def after_fx(x, tr):
    """Taper a full return, including room and delay. No amplitude-dependent gating."""
    for a, b in spans(tr, "rests"):
        left, right = round(a * S), round(b * S)
        before = min(left, round(S * tr.get("flow", {}).get("fade", 0.12)))
        if before > 1:
            x[left - before : left] *= (np.cos(np.linspace(0, np.pi / 2, before)) ** 2)[
                :, None
            ]
        x[left:right] = 0
        n = min(len(x) - right, round(0.007 * S))
        if n > 1:
            x[right : right + n] *= (np.sin(np.linspace(0, np.pi / 2, n)) ** 2)[:, None]
