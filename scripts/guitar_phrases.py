"""Optional print colour for four distinct guitar roles, after amp/room and rides.

Timing is read from actual pick gestures. Never retrigger a filter at every
MIDI tone in a hammer-on, pull-off, slide or bend. No invented note tails.
"""

import numpy as np
from scipy import signal
from reaper_media import S


_VOICES = {
    # corner, sustained shade, extra shade on bright phrases, pick, compensation cap
    "lead": (1250, 2.1, 4.3, 1.65, 1.90),
    "clean": (1350, 1.5, 3.6, 2.20, 1.25),
    "power": (1460, 1.3, 3.8, 1.45, 0.95),
    "double": (1650, 1.1, 4.0, 2.15, 1.10),
}


def settings(track):
    role = track["instrument"]
    if role not in _VOICES:
        raise ValueError("Expected lead, clean, power or double guitar")
    corner, body, edge, attack, cap = _VOICES[role]
    return dict(
        method="pick_colour_1",
        role=role,
        corner_hz=corner,
        body_db=body,
        edge_db=edge,
        attack_db=attack,
        makeup_db=cap,
    )


def _chords(track):
    """Separate plain accompaniment chords from their MIDI sweep guides."""
    import guitar_sweep as sw

    contacts = set()
    for row in track.get("strums", []):
        for _, pitch, at, _ in sw.events(sw.Sweep(**row)):
            contacts.add((round(float(at), 5), pitch))
            contacts.add((round(round(float(at), 6), 5), pitch))
    pending = []
    for n in track.get("notes", []):
        if (round(n[0], 5), n[2]) in contacts or "swell" in n[4:]:
            continue
        if pending and n[0] - pending[0][0] > 0.055:
            yield pending
            pending = []
        pending.append(n)
    if pending:
        yield pending


def _rhythm(track):
    # Only the non-sweep double is delayed by the backing player.
    double = track["instrument"] == "double"
    rows = []
    for group in _chords(track):
        start = group[0][0] + (0.009 if double else 0.0)
        key = tuple(sorted(n[2] for n in group))
        rows.append(
            (
                start,
                group[-1][0] - group[0][0],
                max(n[3] for n in group),
                key,
                max(n[1] for n in group),
                False,
            )
        )
    for st in track.get("strums", []):
        rows.append(
            (
                st["at"],
                st["spread"],
                st["force"],
                tuple(st["frets"]),
                st["hold"],
                st["way"] == "up",
            )
        )
    prev = None
    for a, span, force, key, hold, up in sorted(rows):
        repeat = prev is not None and a - prev[0] < 2.2 and prev[1] == key
        if double:
            # Recede behind the low-string player on downbeats. Keep the
            # returning upstroke audible unless it repeats the identical shape.
            touch = (0.73 if up else 1.08) + (0.17 if repeat else 0.0)
        else:
            # Keep the stronger, longer root stroke. Secondary taps lighter.
            touch = (0.68 if hold > 0.55 and force >= 73 else 0.96) + (
                0.29 if repeat else 0.0
            )
        yield a, span, force, touch
        prev = (a, key)


def _gestures(track):
    """One shape per right-hand motion, keeping the spread of a sweep."""
    import guitar_motion as gm
    import string_line as gl

    if track["instrument"] in ("power", "double"):
        yield from _rhythm(track)
        return
    for row in track.get("string_lines", []):
        line = gl.Line(**row)
        times, peak = gm.schedule(line)
        for j, st in enumerate(line.strokes):
            yield (
                line.at + times[j],
                0.0,
                st.tones[0].force,
                0.8 if j == peak else 1.0,
            )
    if track["instrument"] == "clean":
        for group in _chords(track):
            yield group[0][0], group[-1][0] - group[0][0], max(n[3] for n in group), 0.8
    for row in track.get("strums", []):
        amount = 0.66 if row["mute"] else (0.82 if row["way"] == "up" else 1.0)
        yield row["at"], row["spread"], row["force"], amount


def process(audio, track, plan):
    """Return new stereo float32 audio. Numbers tune timbre, never timing."""
    if (
        plan.get("method") != "pick_colour_1"
        or plan.get("role") != track["instrument"]
        or track["instrument"] not in _VOICES
    ):
        raise ValueError("Mismatched guitar colour settings")
    corner, body, edge, attack = (
        float(plan[k]) for k in ("corner_hz", "body_db", "edge_db", "attack_db")
    )
    cap = float(plan["makeup_db"])
    if not (
        0 <= cap <= 3
        and 700 <= corner <= 4000
        and 0 <= body <= 5
        and 0 <= edge <= 7
        and 0 <= attack <= 5
    ):
        raise ValueError("Unsafe pick colour settings")
    x = np.asarray(audio, dtype=np.float32)
    if x.ndim != 2 or x.shape[1] != 2 or not np.isfinite(x).all():
        raise ValueError("Expected finite stereo PCM")
    if not len(x) or not (body or edge or attack):
        return x.copy()
    # Bound allocations. Each frame estimates the stereo energy ratio above
    # 2.1 kHz, then a wider time window prevents modulation by string beating.
    hop = 210
    frames = (len(x) + hop - 1) // hop
    e = np.zeros((frames, 2))
    probe = signal.butter(2, 2100, btype="highpass", fs=S, output="sos")
    state = np.zeros((len(probe), 2, 2))
    for i in range(0, len(x), 4 * S):
        y = x[i : i + 4 * S]
        z, state = signal.sosfilt(probe, y, axis=0, zi=state)
        for col, samples in enumerate((y, z)):
            idx = np.arange(0, len(samples), hop)
            e[i // hop : i // hop + len(idx), col] = np.add.reduceat(
                np.sum(samples * samples, axis=1, dtype=float), idx
            )
    if e[:, 0].max() < 1e-15:
        return x.copy()
    k = np.hanning(49)
    ratio = signal.convolve(e[:, 1], k, mode="same") / (
        signal.convolve(e[:, 0], k, mode="same") + 1e-12
    )

    def ease(u):
        f = np.clip(u, 0.0, 1.0)
        return f * f * (3.0 - 2.0 * f)

    bright = ease((10 * np.log10(ratio + 1e-12) + 15) / 11)
    pressure = np.zeros(frames)
    for at, spread, force, weight in _gestures(track):
        begin = max(0, int((at - 0.016) * S / hop))
        end = min(frames, int((at + spread + 0.19) * S / hop) + 1)
        u = (np.arange(begin, end) + 0.5) * (hop / S) - at
        depth = weight * (1.13 - 0.36 * ease((force - 45) / 50))
        curve = ease((u + 0.016) / 0.019) * (1 - ease((u - spread - 0.021) / 0.163))
        pressure[begin:end] = np.maximum(pressure[begin:end], curve * depth)
    # A common, continuously running one-pole shelf. Both stereo channels
    # share one attenuation curve to preserve pan and avoid image shifts.
    split = signal.butter(1, corner, btype="highpass", fs=S, output="sos")
    state = np.zeros((len(split), 2, 2))
    trim = 1.0 - 10 ** (-(body + edge * bright + attack * pressure) / 20)
    # Let the power part retain its bass and the double hold the backbeat.
    direct = {"power": 0.10, "double": 0.28, "clean": 0.39, "lead": 0.39}
    gain = 10 ** (-pressure * attack * direct[track["instrument"]] / 20)
    out = np.empty_like(x)
    grid = (np.arange(frames) + 0.5) * hop
    before = after = 0.0
    for i in range(0, len(x), 4 * S):
        y = x[i : i + 4 * S]
        hi, state = signal.sosfilt(split, y, axis=0, zi=state)
        ix = np.arange(i, i + len(y))
        z = (y - hi * np.interp(ix, grid, trim)[:, None]) * np.interp(ix, grid, gain)[
            :, None
        ]
        out[i : i + len(y)] = z
        before += np.sum(y * y, dtype=float)
        after += np.sum(z * z)
    # Bounded compensation, never a boost on silence or automatic per-note gain.
    out *= min(
        10 ** (cap / 20),
        (before / max(after, 1e-16)) ** (0.57 if plan["role"] == "lead" else 0.5),
    )
    return out
