"""Non-compositional piano-roll editing. Times and pitches are immutable."""

import itertools
from bisect import bisect_right

import bowing
import ensemble
import numpy as np
import performance
import phrasing
import sound
from scipy.ndimage import gaussian_filter1d


def free(tr, a, b):
    return not any(a < y and b > x for x, y in tr.get("flow", {}).get("rests", []))


def lengthen(tr, beat, amount):
    chords = phrasing.clusters(tr["notes"])
    flow = tr.get("flow", {})
    authored = "strokes" in flow and not tr.get("auto_touch")
    locked = set()
    if authored:
        for stroke, ns, _ in performance.groups(tr):
            if stroke["stop"] != "touch":
                locked.add(id(ns[-1]))
    changed = []
    for current, nxt in itertools.pairwise(chords):
        target = nxt[0][0]
        if not free(tr, current[0][0], target) or any(
            phrasing.articulation(e, tr) == "mute" for e in current + nxt
        ):
            continue
        for e in current:
            t, d, p, v = e[:4]
            gap = target - t - d
            if (
                id(e) in locked
                or not 0.004 < gap <= min(0.14, 0.28 * beat, 0.45 * d)
                or d < 0.09
            ):
                continue
            if tr.get("amp") != "crunch" and (
                gap > 0.085 or abs(p - nxt[0][2]) > 7 or nxt[0][3] - v > 17
            ):
                continue
            # An explicit articulation boundary is never erased, including a re-pick.
            hold = min(0.15 * beat, 0.24 * d, gap - 0.003) * amount
            if hold <= 0.001:
                continue
            e[1] = round(d + hold, 6)
            changed.append(e[1] - d)
    if changed and tr.get("auto_touch") and "strokes" in flow:
        flow.pop("strokes")
    return len(changed), round(1000 * max(changed, default=0), 1)


def pedal(tr, beat, amount):
    # Short pedal windows follow actual held keys. Release before the next
    # attack group and lift on silence, even when it is inside the same bar.
    if any(c == 64 for _, c, _ in tr.get("cc", [])):
        return "preserved"
    groups = phrasing.clusters(tr["notes"], 0.045)
    points = []
    for left, right in itertools.pairwise(groups):
        a = min(e[0] for e in left)
        b = right[0][0]
        if not free(tr, a, b) or b - a < 0.145:
            continue
        ends = [
            e[0] + e[1]
            for e in left
            if e[1] >= 0.096
            and 0.018 < b - e[0] - e[1] <= min(0.32, 0.64 * beat, 0.86 * e[1])
        ]
        if not ends:
            continue
        on = max(a + 0.015, min(ends) - 0.052)
        off = min(b - 0.009, min(ends) + 0.31 * amount)
        if off <= min(ends) + 0.008:
            continue
        points.extend([[round(on, 6), 64, 127], [round(off, 6), 64, 0]])
    if points:
        tr["cc"] = sorted(tr.get("cc", []) + points)
    return len(points) // 2


def pedal_events(tr, events, duration):
    """Keep MIDI key lengths. Let released samples ring only where CC64 is down."""
    pedal = sorted((a, v) for a, c, v in tr.get("cc", []) if c == 64)
    if not pedal:
        return events
    times = [a for a, v in pedal]
    offs = [a for a, v in pedal if v < 64]
    result = []
    upcoming = {}
    for a, d, p, v, k, pan in reversed(events):
        end = a + d
        idx = bisect_right(times, end) - 1
        if k == "pf" and idx >= 0 and pedal[idx][1] >= 64:
            j = bisect_right(offs, end)
            limit = min(
                offs[j] if j < len(offs) else duration,
                upcoming.get(p, duration),
                duration,
            )
            limit = min(
                [limit]
                + [x for x, y in tr.get("flow", {}).get("rests", []) if x >= end]
            )
            if free(tr, end, limit) and limit > end:
                d = limit - a
        result.append((a, d, p, v, k, pan))
        upcoming[p] = a
    return result[::-1]


def polish(score, indices, amount=0.85):
    if not 0.1 <= amount <= 1 or not indices or len(indices) != len(set(indices)):
        raise ValueError("Select distinct tracks and strength 0.1 to 1")
    report = []
    beat = 60 / score["bpm"]
    for idx in indices:
        if not 1 <= idx <= len(score["tracks"]):
            raise ValueError("Check track number")
        tr = score["tracks"][idx - 1]
        if "audio" in tr or tr.get("touchup") or not tr.get("notes"):
            raise ValueError("Select an untreated instrument part, not recorded audio")
        events = tr["notes"]
        k = tr["instrument"]
        before = sorted((e[0], e[2]) for e in events)
        stats = {"track": idx, "notes": len(events), "longer": 0, "velocity_changes": 0}
        old = [e[3] for e in sorted(events, key=lambda e: (e[0], e[2]))]
        if tr.get("amp") in ("lead", "glass", "crunch"):
            stats["longer"], stats["longest_extension_ms"] = lengthen(tr, beat, amount)
            auto = "strokes" not in tr.get("flow", {})
            stats["picking"] = performance.enable_touch(tr)
            if auto:
                tr["auto_touch"] = True
            for e in events:
                if phrasing.articulation(e, tr) == "mute":
                    continue
                # One scale factor per part. Keep the relative emphasis of each pick.
                e[3] = max(
                    1,
                    round(
                        e[3] * (1 - amount * (0.115 if tr["amp"] == "lead" else 0.061))
                    ),
                )
        elif k == "pf":
            stats["pedal_spans"] = pedal(tr, beat, amount)
        elif bowing.eligible(tr):
            manual = any(c in (1, 11) for _, c, _ in tr.get("cc", []))
            if not tr.get("bow") and not manual:
                tr["written_durations"] = [e[1] for e in sorted(events)]
                bowing.arrange(score, amount, [idx])
                tr["auto_bow"] = True
            stats["bow_joins"] = sum(bool(n) for p, n in tr.get("bow", []))
        elif ensemble.role(tr) == "drums":
            # Only level conspicuous spikes in a run of the same cymbal.
            hats = [
                e
                for e in sorted(events)
                if phrasing.articulation(e, tr) in ("hat", "closedhat", "ride")
            ]
            changes = []
            for a, e, b in zip(hats, hats[1:], hats[2:]):
                if (
                    not phrasing.articulation(a, tr)
                    == phrasing.articulation(e, tr)
                    == phrasing.articulation(b, tr)
                ):
                    continue
                if max(b[0] - e[0], e[0] - a[0]) > beat * 0.81 or not free(
                    tr, a[0], b[0]
                ):
                    continue
                if abs(e[0] / beat - round(e[0] / beat)) < 0.055:
                    continue
                excess = e[3] - max(a[3], b[3]) - 12
                if excess > 0:
                    changes.append((e, min(8, round(amount * excess * 0.56))))
            for e, delta in changes:
                e[3] -= delta
            stats["kit"] = kit_dynamics(tr, beat, amount)
            if not any(d for e, d in changes) and not any(stats["kit"].values()):
                stats["unchanged"] = True
                report.append(stats)
                continue
        else:
            raise ValueError(
                "Choose electric guitar, acoustic piano, long strings or kit"
            )
        if before != sorted((e[0], e[2]) for e in tr["notes"]):
            raise ValueError("Onset or pitch changed")
        stats["velocity_changes"] = sum(
            v != e[3]
            for v, e in zip(old, sorted(tr["notes"], key=lambda e: (e[0], e[2])))
        )
        tr["touchup"] = amount
        report.append(stats)
    return report


def even(x, tr):
    """Soften uneven note boundaries, never normalize every attack or fill a rest."""
    depth = tr.get("touchup")
    if not depth or ensemble.role(tr) == "drums" or "audio" in tr:
        return
    if not 0.1 <= depth <= 1:
        raise ValueError("Invalid smoothing depth")
    block = round(sound.s * 0.005)
    n = len(x) // block
    if n < 12:
        return
    power = np.mean(x[: n * block].reshape(n, -1) ** 2, axis=1, dtype=np.float64)
    times = (np.arange(n) + 0.5) * block / sound.s
    fast = 10 * np.log10(1e-12 + gaussian_filter1d(power, 1.65))
    # Don't let the silence before a phrase drag down its first connection.
    active = np.clip((fast - fast.max() + 39) / 12, 0, 1)
    slow = gaussian_filter1d(fast * active, 12) / np.maximum(
        gaussian_filter1d(active, 12), 1e-8
    )
    mask = np.zeros(n)
    chords = phrasing.clusters(tr["notes"])
    for one, two in itertools.pairwise(chords):
        a = one[0][0]
        b = two[0][0]
        end = max(e[0] + e[1] for e in one)
        if (
            b - end > 0.046
            or not free(tr, a, b)
            or any(phrasing.articulation(e, tr) == "mute" for e in one + two)
        ):
            continue
        if max(e[3] for e in two) > max(e[3] for e in one) + 16:
            continue
        width = min(0.118, 0.38 * (b - a), 0.5 * max(e[1] for e in two))
        i, j = np.searchsorted(times, [b - width, b + width])
        mask[i:j] = np.maximum(
            mask[i:j], 0.5 + 0.5 * np.cos(np.pi * (times[i:j] - b) / width)
        )
    # Conservative, linked stereo gain near transitions only, limited to -2.8/+1.6 dB.
    correction = (
        mask
        * depth
        * np.clip((slow - fast) * 0.69, -2.8, 1.6)
        * np.clip((fast - fast.max() + 42) / 14, 0, 1)
    )
    gain = 10 ** (gaussian_filter1d(correction, 1.8) / 20)
    for i in range(0, len(x), sound.s * 4):
        z = x[i : i + sound.s * 4]
        z *= np.interp((np.arange(len(z)) + i) / sound.s, times, gain)[:, None]


def support_fingers(x, tr):
    """A fast left-hand gesture has no new pick. Support only a local loss in energy."""
    if not tr.get("touchup") or not tr.get("flow", {}).get("strokes"):
        return 0
    count = 0
    for stroke, notes, _ in performance.groups(tr):
        for left, right, move in zip(notes, notes[1:], stroke["moves"][1:]):
            if (
                move not in ("pull", "hammer", "slide", "bend", "release")
                or min(left[1], right[1]) < 0.1
            ):
                continue
            mid = round(right[0] * sound.s)
            n = round(min(0.064, left[1] * 0.43, right[1] * 0.43) * sound.s)
            if mid < n or mid + n > len(x):
                continue
            frag = x[mid - n : mid + n]
            power = np.mean(frag.astype(float) ** 2, axis=1)
            flank = n // 2
            top = power[:flank].mean()
            tail = power[-flank:].mean()
            if min(top, tail) < 1e-7 or max(top, tail) > 5 * min(top, tail):
                continue
            core = power[n - n // 5 : n + n // 5].mean()
            if core < 1e-8:
                continue
            loss = 10 * np.log10((0.5 * top + 0.5 * tail) / core)
            if loss <= 0.1:
                continue
            # Replace a fraction of the missing energy, with a continuous, bounded contour.
            gain = min(1.2, 0.81 * (loss - 0.1)) * tr["touchup"]
            frag *= np.exp(
                (np.log(10) / 20) * gain * np.sin(np.linspace(0, np.pi, len(frag))) ** 2
            )[:, None]
            count += 1
    return count


def kit_dynamics(tr, beat, amount):
    """Only vary flat or highly repetitive kit voices. Preserve guide, click and backbeats."""
    by = {}
    for e in sorted(tr["notes"]):
        k = phrasing.articulation(e, tr)
        if k in (*ensemble.ACOUSTIC, "cy", "bd", "gi", "ride"):
            by.setdefault(k, []).append(e)
    changed = {}
    for k, events in by.items():
        if len(events) < 4:
            continue
        velocities = [e[3] for e in events]
        flat = np.ptp(np.percentile(velocities, [10, 90])) < 7 or len(
            set(velocities)
        ) <= max(2, len(events) * 0.09)
        if not flat:
            continue
        for i, e in enumerate(events):
            if e[3] < 18:
                continue
            pos = e[0] / beat
            emphasis = np.cos(pos * np.pi * 2)
            weight = 0.5 * np.cos(pos * np.pi / 2) + 0.5 * emphasis
            if k in ("sn", "rim"):
                weight = 0.6 * np.cos((pos - 1) * np.pi) + 0.4 * emphasis
            # Vary the second stroke in a repeated pair but keep its metrical place.
            delta = amount * (
                7 * weight + 4.5 * np.sin(0.72 * pos + 0.48 * i) + (-3 if i % 2 else 2)
            )
            old = e[3]
            e[3] = max(1, min(127, round(old + delta)))
            changed[k] = changed.get(k, 0) + int(e[3] != old)
    return changed


def soften_repicks(x, tr):
    """Tame a hot attack after a quiet slur only when both gestures belong together."""
    if not tr.get("touchup") or not tr.get("flow", {}).get("strokes"):
        return 0
    count = 0
    for (stroke, ns, end), (_, notes, _) in itertools.pairwise(performance.groups(tr)):
        e = notes[0]
        at = e[0]
        if (
            stroke["stop"] != "touch"
            or abs(at - end) > 0.035
            or e[3] - ns[-1][3] >= 16
            or min(e[1], ns[-1][1]) < 0.135
            or not free(tr, ns[-1][0], at)
        ):
            continue
        if phrasing.articulation(e, tr) in ("mute", "swell"):
            continue
        idx = round(at * sound.s)
        n = round(sound.s * 0.012)
        if idx < 5 * n or idx + 10 * n > len(x):
            continue
        prev = np.mean(x[idx - 4 * n : idx - n] ** 2)
        transient = max(
            np.mean(x[idx + j * n : idx + (j + 1) * n] ** 2) for j in range(3)
        )
        if prev < 1e-7 or transient < prev * 3.16:
            continue
        cut = min(3.0, (10 * np.log10(transient / prev) - 3.5) * tr["touchup"])
        t = np.arange(-n, 10 * n) / n
        ramp = np.minimum(np.clip((t + 1) / 1.5, 0, 1), np.clip((10 - t) / 7, 0, 1))
        x[idx - n : idx + 10 * n] *= np.exp(
            -np.log(10) / 20 * cut * np.sin(ramp * np.pi / 2) ** 2
        )[:, None]
        count += 1
    return count
