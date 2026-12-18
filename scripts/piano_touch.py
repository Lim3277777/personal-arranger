"""Acoustic piano retakes, keeping a shared audio/MIDI release and a single fader pass."""

import itertools
from bisect import bisect_right
from copy import deepcopy
from typing import Literal

import numpy as np
from pydantic import Field

import mixdesk as md
import phrase_core as pc
import reaper_media as rm
from reaper_media import S
from workbench import Strict


class PedalPlan(Strict):
    """Use the actual pedal lane for broken chords. Times are absolute seconds."""

    mode: Literal["pedal"]
    begin: float = Field(ge=0, le=600)
    backing_end: float = Field(ge=0, le=600)
    intimate: list[tuple[float, float]] = Field(default_factory=list, max_length=48)
    solo: tuple[float, float] | None = None
    voice: bool = True


Style = Literal["release", "compact", "voiced", "spare"] | PedalPlan


def pedal_pass(score, tr, mode):
    import studio
    import touchup

    if (
        not (mode.begin <= mode.backing_end <= score["duration"])
        or any(
            not mode.begin <= lo < hi <= mode.backing_end for lo, hi in mode.intimate
        )
        or (
            mode.solo
            and not mode.backing_end <= mode.solo[0] < mode.solo[1] <= score["duration"]
        )
    ):
        raise ValueError("Use ordered ranges within the song")
    notes = tr["notes"]
    if (
        not tr.get("touchup")
        or audit(notes)["restrikes"]
        or notes != sorted(notes, key=lambda n: n[0])
    ):
        raise ValueError(
            "Use a sorted piano with pedal playback and no overlapping keys"
        )
    pedal = sorted(n for n in tr.get("cc", []) if n[1] == 64)
    if len(pedal) < 2:
        raise ValueError("Supply the actual pedal changes")
    times = [a for a, _, _ in pedal]
    ev = touchup.pedal_events(tr, studio.notes(tr), score["duration"])
    before = deepcopy(notes)
    moves = {}
    beat = 60 / score["bpm"]
    # Catch only adjacent tones that carry into one another under the pedal.
    # A held left hand must bridge each lift, including near the closing cadence.
    for i, (a, d, p, *_) in enumerate(ev):
        key_off = a + notes[i][1]
        if a < mode.begin or p < 57 or a + d - key_off < 0.16:
            continue
        for b, _, q, *_ in ev[i + 1 :]:
            if a + d - b < 0.25:
                break
            if abs(p - q) not in (1, 2) or b - a < 0.30 or key_off > b + 0.085:
                continue
            k = bisect_right(times, b) - 1
            if (
                k < 0
                or k + 1 >= len(times)
                or pedal[k][2] < 64
                or min(b - times[k], times[k + 1] - b) < 0.12
            ):
                continue
            if not any(
                r <= p - 7 and x < b - 0.05 and x + y > b + 0.10
                for x, y, r, *_ in notes
            ):
                continue
            if any(abs(b - other) < 0.15 for other in moves):
                continue
            if key_off > b - 0.03:
                notes[i][1] = round(b - a - 0.035, 6)
            moves[b] = pedal[k][2]
            break
    for at, v in sorted(moves.items()):
        tr["cc"].extend([[round(at - 0.045, 6), 64, 0], [round(at + 0.047, 6), 64, v]])
    tr["cc"].sort()
    if mode.voice:
        for g in groups(tr, beat):
            if g[0][0] < mode.begin:
                continue
            hi = max(n[2] for n in g)
            for n in g:
                x, d, p, v = n[:4]
                factor = 1.0
                if x < mode.backing_end:
                    soft = any(lo <= x < end for lo, end in mode.intimate)
                    if len(g) > 1:
                        factor = 1.02 if p == hi else 0.89 if soft else 0.94
                    elif p <= 59 and d < 2.5 * beat:
                        factor = 0.79 if soft else 0.87
                    elif p < 56:
                        factor = 0.92
                elif mode.solo and mode.solo[0] <= x < mode.solo[1]:
                    factor = (
                        0.91 if p <= 57 else 1.045 if p >= 69 and d > 0.55 else 0.98
                    )
                n[3] = min(127, max(1, round(v * factor)))
    report = {
        "before": audit(before),
        "after": audit(notes),
        "pedal_refresh": sorted(moves),
        "velocities": sum(x[3] != y[3] for x, y in zip(before, notes, strict=True)),
        "releases": sum(x[1] != y[1] for x, y in zip(before, notes, strict=True)),
    }
    if not moves and not report["velocities"]:
        raise ValueError("No matching piano movements")
    tr["key_balance"] = mode.model_dump(mode="json")
    return tr, report


def audit(notes):
    last = {}
    excess = []
    for a, d, p, *_ in sorted(notes):
        if last.get(p, 0) > a + 1e-6:
            excess.append(last[p] - a)
        last[p] = a + d
    return {
        "restrikes": len(excess),
        "worst_ms": round(1000 * max(excess, default=0), 1),
    }


def groups(part, beat):
    rolls = part.get("piano_phrases", {}).get("rolled", [])
    result = []
    for n in sorted(part["notes"]):
        if result:
            g = result[-1]
            width = n[0] - g[0][0]
            # Expand only machine-marked rolls. Preserve a written arpeggio or cue.
            if width <= min(0.09, 0.18 * beat) or (
                width <= 0.46 * beat
                and n[0] - g[-1][0] <= 0.12
                and any(abs(g[0][0] - at) < 0.001 for at in rolls)
            ):
                g.append(n)
                continue
        result.append([n])
    return result


def revise(s, j, mode):
    tr = deepcopy(pc.part(s, j))
    if (
        (
            not isinstance(mode, PedalPlan)
            and mode not in ("release", "compact", "voiced", "spare")
        )
        or tr.get("key_balance")
        or tr.get("instrument") != "pf"
        or tr.get("audio")
        or tr.get("muted")
        or not tr.get("notes")
    ):
        raise ValueError("Use a written, untreated active piano")
    if any(len(n) > 4 and n[4] != "pf" for n in tr["notes"]):
        raise ValueError("Split mixed instruments before retaking the piano")
    if isinstance(mode, PedalPlan):
        return pedal_pass(s, tr, mode)
    beat = 60 / s["bpm"]
    gs = groups(tr, beat)
    changes = {"before": audit(tr["notes"]), "chords": 0, "lines": 0, "omitted": 0}
    pedal = [a for a, k, _ in tr.get("cc", []) if k == 64]
    active = []
    # Long-held inner parts should not become equally prominent second melodies.
    for g in gs:
        at = g[0][0]
        width = g[-1][0] - at
        if (
            mode != "release"
            and len(g) >= 3
            and width > 0.045
            and min(n[1] for n in g) > 0.45
            and all(a[2] < b[2] for a, b in itertools.pairwise(g))
            and not any(at < x < at + width for x in pedal)
        ):
            span = g[-1][2] - g[0][2]
            spread = min(0.056 * beat, 0.011 + 0.00052 * span)
            for k, n in enumerate(g):
                off = n[0] + n[1]
                n[0] = round(at + spread * (k / (len(g) - 1)) ** 0.85, 6)
                n[1] = round(off - n[0], 6)
            changes["chords"] += 1
        active.extend(g)
    if mode in ("voiced", "spare"):
        i = 0
        while i < len(gs):
            g = gs[i]
            if len(g) < 3:
                i += 1
                continue
            a = g[0][0]
            end = i + 1
            while (
                end < len(gs) and len(gs[end]) == 1 and gs[end][0][0] - a < 4.3 * beat
            ):
                end += 1
            line = [r[0] for r in gs[i + 1 : end]]
            keys = {n[2] for n in g}
            answer = bool(
                line
                and line[-1][2] in keys
                and line[0][0] - a > beat
                and all(x[2] > y[2] for x, y in itertools.pairwise(line))
            )
            # Only adapt supporting chords with a recurring answer or a wide low hand.
            if answer or (
                len(g) >= 4 and g[-1][2] - g[0][2] >= 16 and max(n[3] for n in g) < 60
            ):
                top = max(g, key=lambda n: n[2])
                for n in g:
                    factor = 1.07 if n is top else 0.91 if n[2] == min(keys) else 0.72
                    n[3] = max(1, min(127, round(n[3] * factor)))
                if answer:
                    changes["lines"] += 1
                    # If the answer ends by repeating an inner voice, let it ring in spare mode.
                    if (
                        mode == "spare"
                        and len(line) >= 3
                        and line[-1][0] - a <= 3.3 * beat
                        and any(
                            n[2] == line[-1][2] and n[0] + n[1] >= line[-1][0] + 0.12
                            for n in g
                        )
                    ):
                        active.remove(line.pop())
                        changes["omitted"] += 1
                    for k, n in enumerate(line):
                        n[3] = max(
                            1,
                            min(
                                127,
                                round(
                                    n[3]
                                    * (
                                        0.72
                                        if len(line) == 1
                                        else 1.02 - 0.34 * k / (len(line) - 1)
                                    )
                                ),
                            ),
                        )
                        if k + 1 < len(line):
                            n[1] = min(n[1], round(line[k + 1][0] - n[0] + 0.036, 6))
            i = end
    # Clear the harmony at each new bass + chord, not at every passing note.
    next_chord = None
    for g in reversed(gs):
        if mode in ("voiced", "spare") and next_chord is not None:
            for n in g:
                gap = next_chord - n[0]
                if gap > 0.16 and n[1] > gap - 0.018:
                    n[1] = round(gap - (0.07 if n[2] < 55 else 0.027), 6)
        if len(g) >= 3:
            next_chord = g[0][0]
    following = {}
    for n in reversed(active):
        a, d, p = n[:3]
        if p in following:
            space = following[p] - a
            if space < 0.04:
                raise ValueError("Resolve double key attacks before retaking")
            n[1] = min(d, round(space - min(0.064, 0.18 * space), 6))
        following[p] = a
    tr["notes"] = active
    changes["after"] = audit(active)
    tr["key_balance"] = {"mode": mode}
    if mode in ("voiced", "spare"):
        tr["echo"] = 0
        tr["room"] = min(0.145, tr.get("room", 0.16))
    return tr, changes


def damp(y, v, p, d, mode):
    """After key-up, damp the remaining sample. Keep early resonance and the room return."""
    length = len(y)
    tail = min(length, round((d + (0.09 if p < 55 else 0.126)) * S))
    release = min(tail, round(0.16 * S), round(0.44 * tail))
    z = y[:tail].copy()
    if release > 1:
        z[-release:] *= np.cos(np.linspace(0, np.pi / 2, release))[:, None] ** 2
    if mode in ("voiced", "spare"):
        import sound

        # Softer hammer contact on the inner keys. Same sample and original stereo image.
        lift = float(np.clip((68 - v) / 48, 0, 1))
        z += lift * 0.65 * (sound.filt(z, 1750 + 13 * v) - z)
        m = min(tail, round(0.042 * S))
        z[:m] *= (1 - 0.24 * lift * np.cos(np.linspace(0, np.pi / 2, m)) ** 2)[:, None]
    return z


def render(path, score, base, lanes, track, mode):
    """Reproduce the archived part first. Some earlier prints include the fader moves."""
    import ensemble_session as es

    f = base[track - 1]
    if f.muted:
        raise ValueError("Select a playing piano")
    tr, report = revise(score, track, mode)
    original = es._render(path, score, base, track, {})
    dry = rm.read(f, 0, f.total)
    lane = md.lane_gain(lanes[track], 0, f.total) if track in lanes else None
    energy = np.vdot(original, original)
    if energy < 1e-8:
        raise ValueError("No reference piano")

    def match(y, original):
        scalar = float(np.vdot(original, y) / energy)
        error = float(
            np.linalg.norm(y - original * scalar) / max(np.linalg.norm(y), 1e-9)
        )
        return error, scalar

    err, scale = match(dry, original)
    baked = False
    if lane is not None and np.min(lane) > 0.05:
        other, g = match(dry * lane[:, None], original)
        if other < err:
            err, scale, baked = other, g, True
    if not (0.01 < scale < 10 and err < 0.0005):
        raise ValueError(
            "The saved piano differs from the score. Keep the existing take."
        )
    del original
    candidate = deepcopy(score)
    candidate["tracks"][track - 1] = tr
    x = es._render(path, candidate, base, track, {})
    # Anchor trimmed legacy prints to the protected intro. Crossfade before the first
    # changed onset so the pickup transient is never spliced in the middle.
    if isinstance(mode, PedalPlan) and lane is None and mode.begin > 0:
        a = max(0, round((mode.begin - 0.020) * S))
        b = max(0, a - round(0.12 * S))
        if np.vdot(x[:a], x[:a]) > 1e-6:
            scale = float(np.vdot(x[:a], dry[:a]) / np.vdot(x[:a], x[:a]))
            if not 0.01 < scale < 10 or np.max(abs(x[:a] * scale - dry[:a])) > 0.001:
                raise ValueError("Intro cannot serve as an unmodified level reference")
            w = np.linspace(0, 1, a - b)[:, None]
            x[b:a] = dry[b:a] / scale * (1 - w) + x[b:a] * w
            x[:b] = dry[:b] / scale
    x *= scale
    if baked:
        x /= lane[:, None]
    if (
        not np.isfinite(x).all()
        or np.max(abs(x)) >= f.gain - 0.000001
        or np.max(abs(x[: f.offset]), initial=0) > 1e-6
        or np.max(abs(x[f.offset + f.frames :]), initial=0) > 1e-6
    ):
        raise ValueError("Piano exceeds original print bounds or headroom")
    x[: f.offset] = 0
    x[f.offset + f.frames :] = 0
    report.update(parent_error=err, scale=scale, lane_compensated=baked)
    return tr, x, report
