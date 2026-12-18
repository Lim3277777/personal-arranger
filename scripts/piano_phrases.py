"""Phrase piano chords around the written outer voices. No global time jitter."""

from bisect import bisect_left
from collections import Counter
from math import isfinite


def apply(score, track=7):
    """Edit a copy once, then commit only the selected piano part. Times in seconds."""
    if not 1 <= track <= len(score["tracks"]):
        raise ValueError("Unknown piano track")
    part = score["tracks"][track - 1]
    if part.get("instrument") != "pf" or part.get("muted") or part.get("audio"):
        raise ValueError("Select a playing acoustic piano from the written score")
    if part.get("piano_phrases"):
        return dict(track=track, changed=0, already_applied=True)
    notes = sorted([list(n) for n in part["notes"]])
    beat = 60.0 / score["bpm"]
    duration = score["duration"]
    cues = [a for title, a in score.get("markers", []) if title == "Freefall"]
    pedal = sorted(a for a, cc, value in part.get("cc", []) if cc == 64)
    chords = []
    for n in notes:
        if not chords or n[0] - chords[-1][0][0] > min(0.09, 0.18 * beat):
            chords.append([])
        chords[-1].append(n)
    # Recurrences need not be identical. Keep bass attacks and all releases fixed.
    seen = Counter()
    rolled, shaded = [], []
    felt = [[0, 0]]
    for i, group in enumerate(chords):
        if len(group) < 3 or any(len(n) > 4 and n[4] != "pf" for n in group):
            continue
        at = group[0][0]
        pitches = tuple(n[2] for n in group)
        if any(b <= a for a, b in zip(pitches, pitches[1:])):
            continue
        width = group[-1][0] - at
        if width < 0.008 or min(n[1] for n in group) < 0.50:
            continue
        free = (chords[i + 1][0][0] if i + 1 < len(chords) else duration) - at
        accent = max(n[3] for n in group)
        seen[pitches] += 1
        # A written response one bar into the interlude. Bound the cue to its
        # original pitch and metric context; never transplant it to another song.
        reply = (
            pitches == (53, 60, 69)
            and abs(beat - 0.5) < 1e-6
            and any(abs(at - a - 4 * beat) < 0.015 for a in cues)
            and [n[3] for n in group] == [45, 45, 57]
            and free > 1.0
        )
        if reply:
            offsets = [0, 0.130, 0.310]
            weights = [37, 34, 43]
            colour = 0.48
        else:
            if accent >= 70 or free < beat or seen[pitches] < 2:
                continue
            # Retain the top melody and downbeat on large ensemble gestures.
            # In soft repeating accompaniment, let the right hand follow the
            # bass by an amount proportional to the available space and span.
            room = min(free * 0.27, min(n[1] for n in group) * 0.25, 0.48 * beat)
            span = pitches[-1] - pitches[0]
            roll = (
                accent < 55
                and span >= 12
                and seen[pitches] % 3 != 1
                and room > width + 0.055
                and free >= 1.35 * beat
            )
            spread = min(room, 0.012 * span, 0.43 * beat) - width if roll else 0.0
            offsets = [
                max(0.0, spread) * (k / (len(group) - 1)) ** 1.35
                for k in range(len(group))
            ]
            weights = [
                max(1, round(n[3] * (0.89 if 0 < k < len(group) - 1 else 0.97)))
                for k, n in enumerate(group)
            ]
            colour = 0.31 if roll else 0.19
        # Do not slip attacks past an existing pedal change or the next key.
        ix = bisect_left(pedal, at)
        if ix < len(pedal) and pedal[ix] < group[-1][0] + offsets[-1]:
            continue
        if any(
            n[1] - delay < 0.12 or n[0] + delay >= at + free - 0.035
            for n, delay in zip(group, offsets)
        ):
            continue
        for n, delay, force in zip(group, offsets, weights):
            end = n[0] + n[1]
            n[0] = round(n[0] + delay, 6)
            n[1] = round(end - n[0], 6)
            n[3] = force
        (rolled if offsets[-1] else shaded).append(round(at, 3))
        # Felt follows these attacks only. Leave existing custom timbres intact.
        previous = chords[i - 1][-1][0] if i else 0.0
        before = max(0.5 * (previous + at), at - 0.16)
        after = min(group[-1][0] + 0.15, 0.5 * (group[-1][0] + at + free))
        if felt[-1][0] < before < at and after > group[-1][0]:
            felt.extend([[before, 0], [at, colour], [group[-1][0], colour], [after, 0]])
    count = len(rolled) + len(shaded)
    if count:
        if not all(
            isfinite(a + d) and a >= 0 and d >= 0.025 and 1 <= v <= 127
            for a, d, p, v, *_ in notes
        ):
            raise ValueError("Invalid key interval or velocity")
        part["notes"] = notes
        if "piano_colour" not in part and len(felt) > 1:
            part["piano_colour"] = dict(felt=felt, tine=[[0, 0]])
        part["piano_phrases"] = dict(rolled=rolled, shaded=shaded)
    return dict(track=track, changed=count, rolled=len(rolled), shaded=len(shaded))
