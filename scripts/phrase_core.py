"""Addressed edits and local audio diagnostics. No host or file mutations."""

import copy
import hashlib
import json
import math
import numpy as np
import scipy.signal as signal
from pydantic import Field
import reaper_media as media
from workbench import Strict

S = 44100


class NoteEdit(Strict):
    note_id: str = Field(pattern=r"^n[0-9]+$")
    pitch: int | None = Field(default=None, ge=1, le=127, strict=True)
    velocity: int | None = Field(default=None, ge=1, le=127, strict=True)
    start: float | None = Field(default=None, ge=0)
    duration: float | None = Field(default=None, ge=0.025)


class Entrance(Strict):
    foreground: int = Field(ge=1, le=100, strict=True)
    support: int = Field(ge=1, le=100, strict=True)
    start: float = Field(ge=0)
    end: float = Field(gt=0)


class Ride(Strict):
    track: int = Field(ge=1, le=100, strict=True)
    points: list[tuple[float, float]] = Field(min_length=3, max_length=128)


def digest(x):
    return hashlib.sha256(
        json.dumps(
            x,
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        ).encode()
    ).hexdigest()


def span(s, start, end, limit=32):
    if not (0 <= start < end <= s["duration"] <= 900 and 0.2 <= end - start <= limit):
        raise ValueError(f"Use a 0.2 to {limit} second passage within this score")
    return round(start * S), round(end * S)


def part(s, track):
    if not 1 <= track <= len(s["tracks"]):
        raise ValueError("Unknown track")
    return s["tracks"][track - 1]


def row(i, n):
    return dict(
        note_id=f"n{i + 1}", start=n[0], duration=n[1], pitch=n[2], velocity=n[3]
    )


def active_attack(t, at):
    """A fader rest suppresses this attack without deleting the source gesture."""
    return not any(a <= at < b for a, b in t.get("guitar_rests", ()))


def expression(t, start, end):
    """Inspect existing phrasing before proposing any extra variation."""
    groups = {}
    for n in t.get("notes", []):
        if start <= n[0] < end and active_attack(t, n[0]):
            key = n[4] if len(n) > 4 else t.get("instrument", "notes")
            groups.setdefault(key, []).append(n[3])
    cc = {}
    for num in (1, 11, 64):
        points = [
            (a, v)
            for a, k, v in t.get("cc", [])
            if k == num and a < end and (k != 11 or active_attack(t, a))
        ]
        prior = [v for a, v in points if a < start]
        values = prior[-1:] + [v for a, v in points if a >= start]
        if values:
            cc[str(num)] = [min(values), max(values)]
    return dict(
        controllers=cc,
        by_articulation={
            k: dict(count=len(v), velocity=[min(v), max(v)], distinct=len(set(v)))
            for k, v in groups.items()
        },
        inspect_flat=[
            k
            for k, v in groups.items()
            if len(v) >= 6
            and max(v) - min(v) < 3
            and not any(hi - lo >= 4 for key, (lo, hi) in cc.items() if key != "64")
        ],
    )


def phrase(s, track, start, end):
    span(s, start, end)
    t = part(s, track)
    notes = [
        row(i, n)
        for i, n in enumerate(t.get("notes", []))
        if n[0] < end and n[0] + n[1] > start and active_attack(t, n[0])
    ]
    return dict(
        snapshot=digest(s),
        track=track,
        name=t["name"],
        start=start,
        end=end,
        expression=expression(t, start, end),
        **(
            {
                "mix_rests": [
                    [a, b] for a, b in t["guitar_rests"] if a < end and b > start
                ]
            }
            if t.get("guitar_rests")
            else {}
        ),
        audio="audio" in t,
        muted=bool(t.get("muted")),
        notes=notes,
        controls=[p for p in t.get("ride_db", []) if start <= p[0] <= end],
    )


def adjust(t, points, start, end):
    if (
        points[0][1] != 0
        or points[-1][1] != 0
        or points[0][0] < start
        or points[-1][0] > end
        or any(not math.isfinite(a + v) or abs(v) > 9 for a, v in points)
        or any(b[0] - a[0] < 0.00999 for a, b in zip(points, points[1:]))
    ):
        raise ValueError(
            "Rides start and end at 0 dB in scope. Use ±9 dB and 10 ms spacing."
        )
    old = t.get("ride_db") or [[0, 0]]
    grid = sorted({x for x, _ in old} | {x for x, _ in points})
    from handoff import reconcile

    combined = [
        [x, float(np.interp(x, *zip(*old)) + np.interp(x, *zip(*points)))] for x in grid
    ]
    # Only reconcile nearly coincident nodes when all original knot levels survive.
    t["ride_db"], _ = reconcile(combined, end + max(1, grid[-1]))


def revise(s, snapshot, track, start, end, edits, rides):
    """Apply the whole patch to a copy, never to a published or stale take."""
    span(s, start, end)
    if snapshot != digest(s):
        raise ValueError("Stale score. Read the phrase again.")
    if len(edits) > 512 or len(rides) > 32 or not (edits or rides):
        raise ValueError("Send 1–512 notes or 1–32 rides")
    out = copy.deepcopy(s)
    t = part(out, track)
    if edits and (
        "audio" in t
        or t.get("voice_design")
        or t.get("answer_notes")
        or t.get("string_lines")
        or t.get("lead_di")
        or t.get("guitar_touch")
        or "strokes" in t.get("flow", {})
    ):
        raise ValueError(
            "Use a gain ride or the dedicated voice or guitar performance editor"
        )
    changed = []
    seen = set()
    for op in edits:
        i = int(op.note_id[1:]) - 1
        if i in seen or not 0 <= i < len(t["notes"]):
            raise ValueError("Duplicate or unknown note")
        seen.add(i)
        n = t["notes"][i]
        before = row(i, n)
        if n[0] < start or n[0] + n[1] > end + 1e-6:
            raise ValueError("Include the complete note and its release in the passage")
        if (op.start is not None or op.duration is not None) and (
            t.get("bow") or t.get("instrument") == "ondes" or t.get("written_durations")
        ):
            raise ValueError(
                "Preserve linked gestures. Use the phrase planner to retime a bow or ribbon."
            )
        if op.pitch is not None and (
            t.get("flow", {}).get("live_kit")
            or (len(n) > 4 and n[4] != t.get("instrument"))
            or t.get("instrument") in ("kick", "hat", "sn", "cy", "bd", "ondes")
        ):
            raise ValueError("Changing pitch would remap the articulation or drum")
        for j, v in enumerate([op.start, op.duration, op.pitch, op.velocity]):
            if v is not None:
                n[j] = v
        if n[0] < start or n[0] + n[1] > end + 1e-6 or row(i, n) == before:
            raise ValueError("Note outside scope or no change")
        changed.append(dict(before=before, after=row(i, n)))
    if edits:
        if any(b[0] < a[0] for a, b in zip(t["notes"], t["notes"][1:])):
            raise ValueError("A note overtook another note. Split the edit.")
        for i in seen:
            a, d, p, *_ = t["notes"][i]
            for j, n in enumerate(t["notes"]):
                if (
                    j != i
                    and n[2] == p
                    and min(n[0] + n[1], a + d) > max(n[0], a) + 0.00001
                ):
                    u, v = part(s, track)["notes"][i], part(s, track)["notes"][j]
                    if u[:3] != t["notes"][i][:3] or v[:3] != n[:3]:
                        raise ValueError("New overlap on one key")
        if t.get("instrument") == "ondes":
            import ondes

            ondes.controls(t)
    selected = {track} if edits else set()
    if len({r.track for r in rides}) != len(rides):
        raise ValueError("One continuous ride per track")
    for r in rides:
        adjust(part(out, r.track), r.points, start, end)
        selected.add(r.track)
    if any(part(out, j).get("muted") for j in selected):
        raise ValueError("Do not change hidden parts or unmute instruments implicitly")
    return out, sorted(selected), changed


def db(y):
    return round(float(10 * np.log10(1e-14 + np.mean(y * y, dtype=np.float64))), 3)


def stats(y):
    if not len(y) or not np.isfinite(y).all():
        raise ValueError("Empty or invalid audio")
    return dict(
        rms_db=db(y),
        peak_db=round(20 * math.log10(max(1e-7, float(abs(y).max()))), 3),
        side_db=db((y[:, 0] - y[:, 1]) * 0.5),
        mono_db=db(y.mean(axis=1)),
    )


def mix(files, lo, hi, include=None):
    x = np.zeros((hi - lo, 2), "f")
    for i, f in enumerate(files, 1):
        if include is None or i in include:
            x += media.read(f, lo, hi)
    return x


def trace(s, files, second, radius):
    if not 0.6 <= radius <= 12 or not 0 <= second <= s["duration"]:
        raise ValueError("Choose a point in the song and radius 0.6–12 s")
    lo, hi = span(s, max(0, second - radius), min(s["duration"], second + radius))
    step = S // 10
    n = (hi - lo) // step
    hi = lo + step * n
    total = np.zeros((hi - lo, 2), "f")
    hp = signal.butter(3, [4500, 14000], fs=S, btype="band", output="sos")

    def energy(y):
        z = signal.sosfilt(hp, y, axis=0)
        return np.mean(z.reshape(n, -1) ** 2, axis=1)

    def log(v):
        return round(float(10 * np.log10(1e-14 + v)), 2)

    rows = {}
    for i, f in enumerate(files, 1):
        if not f.muted:
            q = media.read(f, lo, hi)
            total += q
            rows[i] = energy(q)
    e = energy(total)
    power = np.mean(total.reshape(n, -1) ** 2, axis=1)
    events = []
    for i in range(3, n - 2):
        a, b = slice(i - 3, i), slice(i, i + 2)
        if max(power[b]) < 1e-7 or e[a].mean() < 1e-7:
            continue
        drop = log(e[a].mean()) - log(e[b].mean())
        wide = log(power[a].mean()) - log(power[b].mean())
        if drop < 3 or drop - wide < 2:
            continue
        sources = sorted(
            ((float(q[a].mean() - q[b].mean()), k) for k, q in rows.items()),
            reverse=True,
        )
        events.append(
            dict(
                second=round(lo / S + i * 0.1, 3),
                high_drop_db=round(drop, 2),
                full_drop_db=round(wide, 2),
                tracks=[
                    dict(
                        track=k,
                        name=part(s, k)["name"],
                        before=log(rows[k][a].mean()),
                        after=log(rows[k][b].mean()),
                    )
                    for v, k in sources[:4]
                    if v > 1e-12
                ],
            )
        )
    events.sort(key=lambda x: (abs(x["second"] - second), -x["high_drop_db"]))
    return dict(
        mix=stats(total),
        events=events[:6],
        basis="4.5–14 kHz, preceding 300 ms vs 200 ms. Candidates, not proof. Check breaths and score rests.",
    )
