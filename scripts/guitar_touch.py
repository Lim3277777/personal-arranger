"""Per-pick decisions for the opt-in Strat player. No timing jitter or note edits."""

from functools import lru_cache
import numpy as np
from scipy.ndimage import uniform_filter1d
import guitar
from phrasing import articulation, clusters
from sound import s as S, filt


def contacts(tr, lines):
    """Each row is a monophonic gesture or one spread chord, in score time."""
    single = lines is not None
    rows = (
        lines
        if single
        else [
            ({}, chord, max(e[0] + e[1] for e in chord))
            for chord in clusters(tr["notes"])
        ]
    )
    rests = tr["flow"].get("rests", [])
    last_pick = {}
    alternating = 0
    carry = {}
    for i, (stroke, notes, finish) in enumerate(rows):
        prev = rows[i - 1] if i else None
        nxt = rows[i + 1] if i + 1 < len(rows) else None
        start = notes[0][0]
        linked = (
            prev
            and -0.035 <= start - prev[2] <= 0.035
            and prev[0].get("stop") != "damp"
            and articulation(prev[1][-1], tr) != "mute"
            and not any(prev[2] - 1e-5 <= a < start for a, _ in rests)
        )
        alternating = alternating + 1 if prev and start - prev[1][0][0] < 0.45 else 0
        for j, e in enumerate(notes[:1] if single else notes):
            kind = articulation(e, tr)
            es = notes if single else [e]
            end = finish if single else e[0] + e[1]
            gap = nxt[1][0][0] - end if nxt else np.inf
            same = single and nxt and stroke["string"] == nxt[0]["string"]
            limit = min((a for a, _ in rests if a >= end - 1e-5), default=np.inf)
            join = -0.035 <= gap <= 0.035 and limit > end + gap
            stop = stroke.get(
                "stop", "touch" if join else "damp" if gap < 0.18 else "ring"
            )
            if kind == "mute":
                stop = "damp"
            clean = tr["amp"] == "glass"
            if stop == "damp":
                tail = 0.003
            elif join:
                swell = articulation(nxt[1][0], tr) == "swell"
                overlap = (
                    (0.048 if same else 0.105)
                    if swell
                    else (0.021 if same else 0.056 if clean else 0.032)
                )
                if articulation(nxt[1][0], tr) == "mute":
                    overlap = 0.008
                tail = max(0, gap + overlap)
            elif stop == "touch":
                tail = 0.023
            else:
                # Leave air before the next phrase, even without a written rest.
                tail = min(0.28 if clean else 0.21, 0.68 * max(0, gap), es[-1][1] * 0.6)
            tail = min(tail, max(0, limit - end))
            key = e[2]
            rep = last_pick.get(key, -1) + 1
            last_pick[key] = rep
            # Alternate pick direction on quick strokes, retain the written strum.
            g = dict(
                stroke,
                moves=stroke.get("moves", ["pick"]),
                stop=stop,
                handoff=bool(join),
                rep=rep,
                up=alternating % 2,
                connected=bool(linked and kind != "mute"),
                rank=j,
            )
            if tr.get("touchup"):
                # Crossfade from the ringing string only on a real, connected pick.
                # Leave muted and isolated notes alone. Track each strum string by rank.
                g["smooth"] = tr["touchup"]
                # Batch velocity edits should change pressure, not swap the entire string sample.
                scale = 1 - tr["touchup"] * (0.115 if tr["amp"] == "lead" else 0.061)
                g["layer_velocity"] = e[3] if kind == "mute" else round(e[3] / scale)
                g["carry"] = (
                    max(0, carry.get(j, 0) - e[0]) if linked and kind != "mute" else 0
                )
                carry[j] = end + tail if stop != "damp" and join else 0
            yield g, es, kind, tail


def source(center, kind, velocity, g):
    """Rotate real takes on repeated pitches, with nearby roots as a third colour."""
    light = kind in ("clean", "swell", "double") or (velocity < 69 and kind != "mute")
    rep = g["rep"]
    if g.get("musicians") or g.get("smooth"):
        # A new velocity layer should reflect a deliberate attack.
        light = kind in ("clean", "swell", "double") or (
            kind != "mute"
            and g.get("layer_velocity", velocity) < (73 if g["connected"] else 62)
        )
        return light, min(
            guitar.soft if light else guitar.starts, key=lambda root: abs(root - center)
        )
    if rep % 4 in (1, 3) and center >= 45 and 54 <= velocity <= 108:
        light = not light
    bank = guitar.soft if light else guitar.starts
    roots = sorted(bank, key=lambda q: abs(q - center))
    b = roots[0]
    if rep % 4 >= 2 and abs(roots[1] - center) <= 2.1:
        b = roots[1]
    return light, b


@lru_cache(64)
def attack_offset(soft, root):
    # The bank's first threshold crossing can be a scrape 40 ms before the note.
    bank = guitar.soft if soft else guitar.starts
    x, _ = guitar.pick(bank[root], root)
    power = uniform_filter1d(x[: int(S * 0.075)] ** 2, round(S * 0.004))
    found = np.flatnonzero(power > 0.28**2)
    return max(0, int(found[0]) - round(S * 0.002)) if len(found) else 0


def shape(y, t, es, g, kind, tail):
    """Darken the sustain independently of the attack. Relax before lifting a finger."""
    clean = kind in ("clean", "swell")
    rhythm = kind in ("power", "double", "mute")
    d = es[-1][0] + es[-1][1] - es[0][0]
    soft = g["connected"]
    up = g["up"]
    velocity = es[0][3]
    weight = np.clip(
        0.08
        + (90 - velocity) * 0.005
        + 0.036 * (g.get("string", 3) - 1)
        + 0.07 * up
        + 0.14 * soft
        + 0.25 * (1 - np.exp(-t * 2.7)),
        0.03,
        0.73,
    )
    y += (filt(y, 1960 if rhythm else 2390) - y) * weight
    attack = 0.003 + 0.001 * up + (0.005 if soft else 0)
    if g.get("carry") and kind not in ("mute", "swell"):
        attack += g["smooth"] * (min(0.021, 0.26 * d, g["carry"] * 0.61) - attack)
    if kind == "swell":
        attack = min(0.041 if soft else 0.25, 0.43 * d)
    if kind == "mute":
        y = filt(y, 1640) * np.exp(-t * (14 + 2 * up))
    # Keep enough energy for the last note of a long slur. A finger strike feeds
    # the string without restarting the sample or triggering another pick.
    age = t.copy()
    for e, m in zip(es[1:], g["moves"][1:]):
        if m in ("hammer", "pull"):
            at = e[0] - es[0][0]
            depth = 0.40 if m == "hammer" else 0.24
            age -= depth * np.minimum(age, at) * np.clip((t - at) / 0.04, 0, 1)
    damping = 1.0
    if g.get("musicians"):
        damping += g["musicians"] * (
            0.16 * up
            + 0.21 * (84 - velocity) / 48
            + 0.5 * (g["stop"] == "damp")
            - 0.23 * g["handoff"]
        )
        if g["handoff"] and kind != "mute":
            attack = min(attack, 0.7 * tail + 0.002)
    body = 0.36 + 0.64 * np.exp(-age * (0.66 if clean else 0.45) * damping)
    body *= 1 - (0.24 * soft + 0.08 * up + 0.025 * min(4, g["rank"])) * np.exp(-25 * t)
    if g["stop"] == "damp":
        release = min(0.045, 0.33 * d) + tail
    elif g["handoff"]:
        release = min(0.004, d * 0.1) + tail
    elif g["stop"] == "ring":
        release = min(0.38, es[-1][1] * 0.54) + tail
        # Ease the playing pressure before the release, even at a hard rest.
        body *= 1 - 0.17 * np.clip((t - d + release) / release, 0, 1)
    else:
        release = min(0.038, 0.30 * d) + tail
    # Equal-power handoff to another pick. An isolated end fades to silence.
    fade = np.sin(np.pi * 0.5 * np.clip((t[-1] - t) / release, 0, 1))
    onset = np.sin(np.pi * 0.5 * np.clip(t / attack, 0, 1))
    return y * body * onset * (fade if g["handoff"] else fade**2)
