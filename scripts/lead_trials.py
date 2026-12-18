"""Matched lead trials. Never insert a replacement after the shared dynamics."""

from typing import Literal

import numpy as np

import lead_arc
import mix_session as ms
import mixdesk as md
import phrase_core as pc
from reaper_media import S

Choice = Literal["handoff", "quick", "rest", "touch", "amp", "phrase", "classic"]
Scope = Literal["mix", "lead", "di"]


def saved(score, j):
    t = pc.part(score, j)
    arc = t.get("solo_arc")
    if not (
        arc
        and score.get("mixdesk")
        and t.get("performance") == "recorded_contacts"
        and not t.get("muted")
        and t.get("instrument") == "lead"
    ):
        raise ValueError("Select an active, recorded lead insert in a saved mix")
    a, b = arc["start"], arc["end"]
    return lead_arc.Solo(
        support=j,
        start=a,
        end=b,
        drive=arc["drive"],
        delivery=arc.get("delivery", "classic"),
        lines=[x for x in t["string_lines"] if a <= x["at"] < b],
    )


def runs(take):
    return lead_arc.fast_runs(take.lines, take.start, take.end)


def region_plan(score, plan, take, keep):
    """Write a fader mask only over the lead insert. Respect all old mutes."""
    j = take.support
    t = pc.part(score, j)
    if str(j) in score["mixdesk"]["base_lanes"]:
        raise ValueError("The source already has a native volume lane")
    r = next((r for r in plan.rides if r.part == j), None)
    old = r.points if r else []

    def value(x):
        if not r:
            return 0.0
        a = np.interp(x, *r.lane().T)
        return float(max(-120, 20 * np.log10(max(a, 1e-6))))

    a, b = take.start, take.end
    events = [v for v in runs(take) if pc.active_attack(t, v[1])] if keep else []
    if keep and not events:
        raise ValueError(
            "No exposed complete fast run. Compare rest or another instrument."
        )
    if old and any(
        abs(x - a) < 0.01 or abs(x - b) < 0.01 for x, _ in old if x < a or x > b
    ):
        raise ValueError("Insert too close to an existing ride boundary")
    if (not any(x < a for x, _ in old) and value(a) != 0) or (
        not any(x > b for x, _ in old) and value(b) != 0
    ):
        raise ValueError("Check the insert boundaries")
    points = [v for v in old if v[0] < a] + [(a, value(a)), (a + 0.035, -120.0)]
    for begin, left, right, stop in events:
        # Preserve the samples and old fader's linear interpolation across the run.
        up = left - 0.025
        down = right + min(0.22, (stop - right) * 0.30)
        if begin <= points[-1][0] + 0.012 or up <= begin + 0.01 or stop >= b - 0.05:
            raise ValueError("Need space for a separate attack and tail")
        if any(lo < stop and hi > begin for lo, hi in t.get("guitar_rests", [])):
            raise ValueError("Avoid reviving an earlier rest")
        points.extend([(begin, -120.0), (up, value(up))])
        points.extend((x, y) for x, y in old if up + 0.01 <= x <= down - 0.01)
        points.extend([(down, value(down)), (stop, -120.0)])
    points.extend([(b - 0.035, -120.0), (b, value(b))])
    points.extend(v for v in old if v[0] > b)
    ride = md.Ride(part=j, points=points)
    data = plan.model_dump()
    data["rides"] = [v for v in data["rides"] if v["part"] != j] + [ride.model_dump()]
    return md.MixPlan.model_validate(data)


def exchanges(score, take):
    """Find a shared attack with a pitched part and the next resolution in another register."""
    guitar = pc.part(score, take.support)
    others = [
        (j, n)
        for j, t in enumerate(score["tracks"], 1)
        if j != take.support
        and not t.get("muted")
        and t.get("instrument")
        in {"vn", "va", "vc", "ondes", "hn", "fl", "cl", "ob", "pf", "tp", "tb"}
        for n in t.get("notes", [])
        if take.start <= n[0] < take.end and pc.active_attack(t, n[0])
    ]
    for begin, a, b, stop in runs(take):
        if not pc.active_attack(guitar, a):
            continue
        notes = [
            n
            for n in guitar.get("notes", [])
            if begin <= n[0] < stop and pc.active_attack(guitar, n[0])
        ]
        if not notes:
            continue
        first = min(notes, key=lambda n: abs(n[0] - a))
        last = notes[-1]
        if abs(first[0] - a) > 0.05:
            continue
        same = [
            j
            for j, n in others
            if n[2] == first[2] and abs(n[0] - first[0]) <= 0.11 and n[1] >= 0.20
        ]
        answer = [
            j
            for j, n in others
            if (n[2] - last[2]) % 12 == 0
            and abs(n[0] - last[0]) <= 0.11
            and n[1] >= 0.30
        ]
        if not same:
            continue
        change = next(
            (n[0] for n in notes if n[0] > first[0] and n[2] != first[2]), None
        )
        if not change or change >= b - 0.18:
            continue
        yield {
            "at": a,
            "unison": sorted(set(same)),
            "depart": change,
            "arrival": last[0],
            "answer": sorted(set(answer)),
            "end": min(last[0] + last[1], b + 1.18),
        }


def handoff(score, plan, take, depth=6.0):
    """Let the other player articulate a shared onset. Restore level as pitches separate."""
    hints = list(exchanges(score, take))
    if not hints:
        raise ValueError("No simultaneous melody attack. Use quick instead.")
    masked = region_plan(score, plan, take, True)
    ride = next(r for r in masked.rides if r.part == take.support)
    t = pc.part(score, take.support)
    points = ride.points.copy()
    bounds = {a: (lo, hi, end) for lo, a, hi, end in runs(take)}
    for event in hints:
        a = event["at"]
        start, b, stop = bounds[a]
        lo = next(i for i, v in enumerate(points) if v[0] == start)
        hi = next(i for i, v in enumerate(points) if v[0] == stop)
        depart = event["depart"]
        restore = min(depart + 0.29, b - 0.05)
        launch = a - 0.025
        if depart <= launch + 0.012 or restore <= depart + 0.012:
            continue
        lane = ride.lane()

        def level(x, db, lane=lane):
            return float(20 * np.log10(max(1e-6, np.interp(x, *lane.T)))) - db

        head = [
            (launch, max(-110.0, level(launch, depth + 1.5))),
            (depart, max(-110.0, level(depart, depth))),
            (restore, max(-110.0, level(restore, 0))),
        ]
        mid = [v for v in points[lo + 1 : hi] if v[0] > restore + 0.01]
        if event["answer"] and b <= event["arrival"] < stop and event["end"] > stop:
            next_time = min(
                (n[0] for n in t.get("notes", []) if n[0] >= stop), default=take.end
            )
            extended = min(
                next_time - 0.07, event["end"] + 0.15, points[hi + 1][0] - 0.05
            )
            if extended > stop + 0.05 and not any(
                l < extended and r > stop for l, r in t.get("guitar_rests", [])
            ):
                points[hi] = (extended, -120.0)
        points[lo + 1 : hi] = head + mid
    if points == ride.points:
        raise ValueError("Insufficient room for a handoff")
    replacement = md.Ride(part=take.support, points=points)
    data = masked.model_dump()
    data["rides"] = [r for r in data["rides"] if r["part"] != take.support] + [
        replacement.model_dump()
    ]
    return md.MixPlan.model_validate(data)


def proposal(s, j, mode):
    take = saved(s, j)
    plan = md.MixPlan.model_validate(s["mixdesk"]["plan"])
    t = pc.part(s, j)
    if not any(
        take.start <= n[0] < take.end and pc.active_attack(t, n[0])
        for n in (t.get("midi_strokes") or t.get("notes", []))
    ):
        raise ValueError("No active lead attacks. Review the saved fader mask first.")
    if mode == take.delivery:
        raise ValueError("Already using this delivery")
    if mode == "handoff":
        return handoff(s, plan, take), None
    if mode in ("quick", "rest"):
        changed = region_plan(s, plan, take, mode == "quick")
        if sorted(changed.rides, key=lambda r: r.part) == sorted(
            plan.rides, key=lambda r: r.part
        ):
            raise ValueError("Already using this fader mask")
        return changed, None
    return plan, lead_arc.Solo.model_validate({**take.model_dump(), "delivery": mode})


def listen(path, s, project, j, mode, scope, start, end):
    a, b = pc.span(s, start, end, 12)
    take = saved(s, j)
    if not (take.start <= start < end <= take.end and end - start >= 1):
        raise ValueError("Use 1–12 seconds inside the solo")
    plan, candidate = proposal(s, j, mode)
    if scope == "lead" and mode == "rest":
        raise ValueError("Compare the rest in the mix")
    if scope == "di":
        gestures = ("touch", "phrase")
        if candidate is None or (candidate.delivery in gestures) == (
            take.delivery in gestures
        ):
            raise ValueError(
                "For amp and fader changes compare the printed lead or mix"
            )

        def dry(x):
            z = lead_arc.play(
                x.lines,
                x.start,
                x.end,
                x.drive,
                linked=pc.part(s, j).get("linked_frets", False),
                delivery=x.delivery,
                dry=True,
            )
            origin = round(x.start * S)
            y = z[a - origin : b - origin].copy()
            for lo, hi in pc.part(s, j).get("guitar_rests", []):
                y[max(0, round(lo * S) - a) : max(0, round(hi * S) - a)] = 0
            return y

        x, y = dry(take), dry(candidate)
        if np.array_equal(x, y):
            raise ValueError(
                "This dry excerpt is unchanged. Choose a longer note outside the protected run."
            )
        return x, y
    stage = ms.prepare(path, s, project, plan, insert=candidate)
    return ms.audition(stage, start, end, [j] if scope == "lead" else None)


def describe(s, j):
    take = saved(s, j)
    spans = [
        {"fade_in": a, "start": b, "end": c, "fade_out": d}
        for a, b, c, d in runs(take)
        if pc.active_attack(pc.part(s, j), b)
    ]
    choices = []
    blocked = {}
    for mode in ("handoff", "quick", "rest", "touch", "amp", "phrase", "classic"):
        try:
            proposal(s, j, mode)
        except ValueError as e:
            blocked[mode] = str(e)
        else:
            choices.append(mode)
    return {
        "snapshot": pc.digest(s),
        "track": j,
        "window": [take.start, take.end],
        "delivery": take.delivery,
        "fast": spans,
        "exchanges": list(exchanges(s, take)),
        "compare": choices,
        "blocked": blocked,
    }
