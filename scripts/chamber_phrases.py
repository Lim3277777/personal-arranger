"""Small, score-local pressure changes on an already performed chamber part.

Keep the original fingering, harmonic timing, recorded variant and reverb.
The profiles below are musical voicing choices, not audibility thresholds.
"""

from collections import defaultdict
from math import sin, pi
from statistics import median


def _cap(x, lo, hi):
    return max(lo, min(hi, x))


def _contour(notes):
    # One pressure trajectory per player even on double stops.
    by_time = defaultdict(list)
    for n in notes:
        by_time[n[0]].append(n)
    events = []
    for t, chord in sorted(by_time.items()):
        events.append(
            (
                t,
                max(n[1] for n in chord),
                max(chord, key=lambda n: n[3])[2],
                max(n[3] for n in chord),
                len(chord),
            )
        )
    return events


def _string(tr, notes, beat):
    kind = tr["instrument"]
    fast = median(e[1] for e in notes) < 1.45 * beat
    inner = sum(e[4] > 1 for e in notes) > len(notes) * 0.28
    # Depth, attack support, lead into the following pitch and tail support.
    if kind == "vn" and fast:
        role, depth, attack, lead, tail = "violin_reply", 3.2, -1.5, 0.16, -2.2
    elif kind == "vn" and inner and median(e[2] for e in notes) < 65:
        role, depth, attack, lead, tail = "violin_harmony", 2.0, -0.8, 0.10, 1.6
    elif kind == "vn":
        role, depth, attack, lead, tail = "violin_cantabile", 3.3, -1.7, 0.19, -1.0
    elif kind == "va":
        role, depth, attack, lead, tail = "viola_inner", 2.2, -1.1, 0.105, 1.2
    elif fast:
        role, depth, attack, lead, tail = "cello_answer", 3.2, -0.75, 0.17, -1.7
    else:
        role, depth, attack, lead, tail = "cello_bass", 1.55, 0.45, 0.085, -0.75
    out = []
    modified = 0
    j = 0
    for t, cc, v in tr["cc"]:
        while j + 1 < len(notes) and notes[j + 1][0] <= t:
            j += 1
        a, d, p, vel, _ = notes[j]
        if cc in (1, 11) and a <= t <= a + d:
            n = notes[j + 1] if j + 1 < len(notes) else None
            b = notes[j - 1] if j else None
            prev = b and a - b[0] - b[1] <= 0.135
            gap = n and n[0] - a - d <= 0.135
            u = _cap((t - a) / d, 0, 1)
            slope = _cap((n[2] - p) / 6, -1, 1) if gap else 0.0
            apex = 0.49 + lead * slope
            arch = (
                sin(0.5 * pi * u / apex)
                if u < apex
                else sin(0.5 * pi * (1 - u) / (1 - apex))
            )
            # Handoff pressure mostly remains across a finger change. A true
            # phrase end releases pressure instead of bumping the next rest.
            initial = 0.25 if prev else attack
            last = 0.3 if gap else tail - 1.0
            edge = initial * (1 - u) + last * u
            # Zero adjustment at the exact boundaries avoids tiny CC steps.
            w = min(1.0, u * 7, (1 - u) * 7)
            change = depth * (arch - 0.65) + edge
            if cc == 1:
                change = 0.72 * change - 0.6 * max(0, (p - 72) / 6)
            elif vel > 86 and p >= 72:
                change -= 1.4
            nv = _cap(round(v + w * change), 1, 127) if v else 0
            modified += int(nv != v)
            v = nv
        out.append([t, cc, v])
    tr["cc"] = out
    return role, modified


def _wind(tr, notes):
    # Maximum connected rest, breath length, pressure crest, entry and release.
    kind = tr["instrument"]
    gap, span, apex, opening, end, amount = {
        "hn": (0.22, 6.0, 0.61, 83, 77, 0.49),
        "ob": (0.10, 5.5, 0.39, 89, 74, 0.44),
        "fl": (0.07, 4.0, 0.48, 77, 69, 0.51),
        "cl": (0.12, 5.8, 0.55, 86, 82, 0.44),
        "tp": (0.09, 4.7, 0.37, 91, 73, 0.48),
    }[kind]
    old = [(a, v) for a, c, v in tr["cc"] if c == 11]
    if not old:
        return "no_expression", 0
    import numpy as np

    groups = []
    for n in notes:
        if (
            not groups
            or n[0] - sum(groups[-1][-1][:2]) > gap
            or n[0] - groups[-1][0][0] >= span
        ):
            groups.append([])
        groups[-1].append(n)
    targets = {}
    for ns in groups:
        a = ns[0][0]
        b = max(n[0] + n[1] for n in ns)
        length = b - a
        slope = _cap((ns[-1][2] - ns[0][2]) / 7, -1.0, 1.0)
        crest = apex + 0.075 * slope
        height = 104 + _cap((max(n[3] for n in ns) - 70) * 0.13, -4, 4)
        knots = [
            a,
            a + 0.45 * crest * length,
            a + crest * length,
            a + (0.65 + 0.35 * crest) * length,
            b,
        ]
        values = [opening, 96, height, 98, end]
        times = {round(u, 6) for u in knots}
        times.update(u for u, v in old if a <= u <= b)
        for t, d, p, v, _ in ns:
            times.update([t, round(t + 0.42 * d, 6)])
        for u in sorted(times):
            current = np.interp(u, *zip(*old))
            target = np.interp(u, knots, values)
            targets[u] = int(_cap(round(current + amount * (target - current)), 1, 127))
    # Keep deliberate silence controllers. The gain is rendered by musicians.air.
    for u, v in old:
        if v == 0 or u not in targets:
            targets[u] = v
    tr["cc"] = sorted(
        [e for e in tr["cc"] if e[1] != 11] + [[u, 11, v] for u, v in targets.items()]
    )
    return {
        "hn": "horn_bloom",
        "ob": "oboe_reply",
        "fl": "flute_air",
        "cl": "clarinet_legato",
        "tp": "trumpet_tongue",
    }[kind], len(groups)


def apply(score, track):
    """Refine one supported part. Do not invent expression on raw MIDI or audio."""
    if type(track) is not int or not 1 <= track <= len(score["tracks"]):
        raise ValueError("Select a 1-based chamber track")
    tr = score["tracks"][track - 1]
    if (
        tr.get("chamber_phrase")
        or not tr.get("notes")
        or not tr.get("cc")
        or tr.get("muted")
        or "audio" in tr
    ):
        return {"track": track, "changed": False}
    notes = _contour(tr["notes"])
    if tr.get("instrument") in ("vn", "va", "vc") and tr.get("bow"):
        role, count = _string(tr, notes, 60.0 / score["bpm"])
        summary = {"cc_changes": count}
    elif tr.get("instrument") in ("hn", "ob", "fl", "cl", "tp") and tr.get("breath_cc"):
        role, count = _wind(tr, notes)
        summary = {"groups": count}
    else:
        return {"track": track, "changed": False}
    if count:
        tr["chamber_phrase"] = role
    return dict(track=track, changed=bool(count), role=role, **summary)


def restore(score, old_score, old_prod_txt, current_prod_txt, index):
    """Migrate an inherited print once. Return the unautomated base dB curve.

    A copy used to generate production source WAVs must use base_db. The
    published score carries base_db plus the currently active volume envelope.
    """
    import numpy as np
    import re
    from handoff import reconcile

    if (
        type(index) is not int
        or index < 1
        or index > min(len(score["tracks"]), len(old_score["tracks"]))
    ):
        raise ValueError("Unknown track for ride migration")
    tr = score["tracks"][index - 1]
    before = old_score["tracks"][index - 1]
    if tr["name"] != before["name"] or tr.get("instrument") != before.get("instrument"):
        raise ValueError("Track identities changed")

    def lane(txt):
        block = txt.split("  <TRACK ")[index]
        if f'    NAME "{tr["name"]}"' not in block:
            raise ValueError("Production lane does not belong to this track")
        if "<VOLENV2" not in block:
            return None
        env = block.split("<VOLENV2", 1)[1].split("\n    >", 1)[0]
        nodes = np.array(re.findall(r" PT ([\d.]+) ([\d.]+) 0", env), float)
        if (
            len(nodes) < 2
            or not np.all(np.diff(nodes[:, 0]) > 0)
            or np.any(nodes[:, 1] <= 0)
        ):
            raise ValueError("Use plain increasing volume nodes")
        return nodes

    old, current = lane(old_prod_txt), lane(current_prod_txt)
    if old is None and current is None:
        return dict(track=index, restored=False, base_db=tr.get("ride_db", []))
    if old is None or current is None:
        raise ValueError("Expected inherited native lanes on both versions")
    base = np.array(before["ride_db"], float)
    base[:, 1] -= 20 * np.log10(np.interp(base[:, 0], *old.T))
    duration = score["duration"]
    base, loss = reconcile(base.tolist(), duration)
    union = np.union1d(np.asarray(base)[:, 0], current[:, 0])
    merged = np.interp(union, *zip(*base)) + 20 * np.log10(np.interp(union, *current.T))
    combined, err = reconcile(np.column_stack((union, merged)), duration)
    tr["ride_db"] = combined
    return dict(track=index, restored=True, base_db=base, max_db_error=max(err, loss))
