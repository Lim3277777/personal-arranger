"""Continuous guitar gestures and repeatable gain rides. Times are in seconds."""

from functools import lru_cache
import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import correlate
import sound as fx
import guitar
import guitar_touch

S = fx.s
OPEN = {1: 64, 2: 59, 3: 55, 4: 50, 5: 45, 6: 40}


def curve(points, length):
    if not points or len(points) > 4096:
        raise ValueError("Provide points in [seconds, dB]")
    prev = -1
    for t, v in points:
        if not 0 <= t <= length or t - prev < 0.00999 or not -30 <= v <= 9:
            raise ValueError("Use increasing times at least 10 ms apart and -30..+9 dB")
        prev = t
    return points


def ride(x, tr):
    """A baked stem is already balanced. Undo only its old ride and print gain."""
    ref = tr.get("printed_source", {})
    if ref:
        if "audio" not in tr or not 0.0001 <= ref["gain"] <= 2:
            raise ValueError("Expected a reference WAV and its print gain")
        x /= ref["gain"]
    old, new = ref.get("ride_db", []), tr.get("ride_db", [])
    if not old and not new:
        return

    def cv(points):
        return tuple(zip(*curve(points or [[0, 0]], len(x) / S + 0.0001)))

    old, new = cv(old), cv(new)
    if old == new:
        return
    for i in range(0, len(x), 4 * S):
        y = x[i : i + 4 * S]
        t = (np.arange(len(y)) + i) / S
        y *= np.exp(
            (np.interp(t, *new) - np.interp(t, *old)) * (np.log(10) / 20)
        ).astype("f")[:, None]


def moves_ok(p, q, move):
    n = q - p
    return {
        "hammer": 1 <= n <= 4,
        "pull": -4 <= n <= -1,
        "slide": 1 <= abs(n) <= 7,
        "bend": 1 <= n <= 2,
        "release": -2 <= n <= -1,
    }.get(move, False)


def on_string(pitches):
    return [k for k, p in OPEN.items() if min(pitches) >= p and max(pitches) <= p + 22]


def groups(tr):
    notes = sorted(tr["notes"])
    out = []
    i = 0
    flow = tr["flow"]
    for g in flow["strokes"]:
        moves = g["moves"]
        es = notes[i : i + len(moves)]
        i += len(moves)
        if (
            not es
            or len(es) != len(moves)
            or moves[0] != "pick"
            or abs(g["at"] - es[0][0]) > 0.0001
        ):
            raise ValueError("Stroke does not match notes")
        if g["string"] not in on_string([e[2] for e in es]) or g["stop"] not in (
            "damp",
            "ring",
            "touch",
        ):
            raise ValueError("Unplayable string or invalid release")
        if not 0 <= g.get("vibrato", 0.11) <= 0.35:
            raise ValueError("Vibrato in semitones")
        start = es[0][0]
        end = es[-1][0] + es[-1][1]
        if end - start > 12 or any(
            max(a, start) < min(b, end) - 1e-5 for a, b in flow.get("rests", [])
        ):
            raise ValueError("Gesture crosses rest or is too long")
        # A ten millisecond release overlap is common in old single-line MIDI.
        # It is still a new stroke, never a reason to join two pitches.
        if out and out[-1][2] > start + 0.01201:
            raise ValueError("Use one voice per lead line")
        for a, b, m in zip(es, es[1:], moves[1:]):
            if (
                not -0.012 <= b[0] - a[0] - a[1] <= 0.035
                or b[0] - a[0] < 0.025
                or not moves_ok(a[2], b[2], m)
            ):
                raise ValueError(f"Unplayable articulation at {b[0]}")
        out.append((g, es, end))
    if i != len(notes):
        raise ValueError("Every note needs an articulation")
    return out


def _kind(e, tr):
    return e[4] if len(e) > 4 else tr.get("instrument")


def _can_slur(a, e, tr):
    if not tr.get("guitar_touch"):
        return len(e) < 5 or e[4] not in ("swell", "mute", "bend", "release")
    # A written accent, pan change or new pitch gesture needs its own pick.
    return (
        _kind(a, tr) != "mute"
        and _kind(e, tr) in ("clean", "lead")
        and e[3] - a[3] < 16
        and e[0] - a[0] >= 0.025
        and (e[5] if len(e) > 5 else tr.get("pan", 0))
        == (a[5] if len(a) > 5 else tr.get("pan", 0))
    )


def plan(tr, limit_ms=18):
    """Conservative draft. Keep gaps and repeated pitches as re-picks."""
    if (
        tr.get("amp") not in ("lead", "glass")
        or not tr.get("notes")
        or not 0 <= limit_ms <= 35
    ):
        raise ValueError("Select a monophonic lead and a gap of 0–35 ms")
    flow = tr.setdefault("flow", {})
    touch = tr.get("guitar_touch", False)
    rows = []
    previous = 7
    for e in sorted(tr["notes"]):
        if rows:
            ns, ms = rows[-1]
            a = ns[-1]
            dt = e[0] - a[0] - a[1]
            step = e[2] - a[2]
            m = "slide" if abs(step) > 3 else "hammer" if step > 0 else "pull"
            if (
                len(ns) < 4
                and _can_slur(a, e, tr)
                and -0.001 <= dt <= limit_ms * 0.001
                and moves_ok(a[2], e[2], m)
                and e[0] + e[1] - ns[0][0] < 4
                and on_string([n[2] for n in ns] + [e[2]])
                and not any(a[0] < j and e[0] >= h for h, j in flow.get("rests", []))
            ):
                ns.append(e)
                ms.append(m)
                continue
        rows.append(([e], ["pick"]))
    strokes = []
    for i, (ns, ms) in enumerate(rows):
        p = [n[2] for n in ns]
        avg = sum(p) / len(p)
        st = min(
            on_string(p),
            key=lambda j: abs(avg - OPEN[j] - previous) + 0.4 * abs(avg - OPEN[j] - 8),
            default=None,
        )
        if st is None:
            raise ValueError("Out of range")
        previous = avg - OPEN[st]
        gap = rows[i + 1][0][0][0] - ns[-1][0] - ns[-1][1] if i + 1 < len(rows) else 1
        stop = "touch" if gap < 0.035 else "damp" if gap < 0.25 else "ring"
        if touch and _kind(ns[-1], tr) == "mute":
            stop = "damp"
        strokes.append(
            dict(
                at=ns[0][0],
                string=st,
                moves=ms,
                stop=stop,
            )
        )
    flow.update(strokes=strokes, guitar=True)
    groups(tr)
    return strokes


def enable_touch(tr):
    """Opt in on a scored guitar track. Retain every onset, note and authored stroke."""
    if (
        tr.get("amp") not in ("glass", "lead", "crunch")
        or "audio" in tr
        or not tr.get("notes")
    ):
        raise ValueError("Select a scored electric guitar")
    notes = sorted(tr["notes"])
    flow = dict(tr.get("flow", {}), guitar=True)
    for e in notes:
        if _kind(e, tr) not in (
            "clean",
            "swell",
            "lead",
            "bend",
            "release",
            "slide",
            "double",
            "power",
            "mute",
        ):
            raise ValueError("Expected a guitar articulation")
        if any(
            max(e[0], a) < min(e[0] + e[1], b) - 1e-5 for a, b in flow.get("rests", [])
        ):
            raise ValueError("Guitar note crosses a written rest")
    draft = dict(tr, flow=flow, guitar_touch=True)
    if "strokes" in flow:
        groups(draft)
    elif (
        not flow.get("strum")
        and tr["amp"] != "crunch"
        and all(_kind(e, tr) not in ("power", "double") for e in notes)
        and all(a[0] + a[1] <= b[0] + 0.012 for a, b in zip(notes, notes[1:]))
    ):
        plan(draft)
    else:
        flow["strum"] = True
    tr.update(flow=flow, guitar_touch=True)
    picks = len(flow.get("strokes", notes))
    return dict(
        notes=len(notes),
        picks=picks,
        legato=len(notes) - picks,
        mode="strokes" if "strokes" in flow else "strum",
    )


def transition(es, j, m):
    t = es[j][0]
    duration = min(es[j][1], es[j - 1][1])
    w = min(
        {
            "slide": 0.076,
            "hammer": 0.009,
            "pull": 0.012,
            "bend": 0.171,
            "release": 0.129,
        }[m],
        duration * 0.69,
    )
    return t - w * (
        {"slide": 0.73, "hammer": 0.25, "pull": 0.35, "bend": 0.5, "release": 0.42}[m]
    ), w


def midi_cc(tr):
    for g, ns, end in groups(tr):
        if len(ns) > 1:
            yield ns[0][0], 68, 127
            yield end - 0.004, 68, 0


@lru_cache(96)
def sustained(soft, b):
    """Match two phases in a recorded sustain and splice with a raised cosine."""
    x, dev = guitar.pick((guitar.soft if soft else guitar.starts)[b], b)
    x = x.astype(float)
    env = uniform_filter1d(x * x, round(0.105 * S), mode="reflect")
    x *= np.minimum(10.0, np.maximum(env, 1.0e-6) ** (-0.46))
    a = int(0.54 * S)
    w = int(0.055 * S)
    lo = int(0.99 * S)
    hi = int(1.53 * S)
    ref = x[a : a + w]
    pool = x[lo:hi]
    power = np.r_[0, np.cumsum(pool**2)]
    r = correlate(pool, ref, mode="valid", method="fft") / np.sqrt(
        np.maximum(1e-7, power[w:] - power[:-w])
    )
    z = lo + int(np.argmax(r))
    ramp = np.sin(np.linspace(0, np.pi / 2, w)) ** 2
    x[z : z + w] += ramp * (ref - x[z : z + w])
    return x[: z + w], a + w, dev


def voice(es, g, kind, tail, expressive=False, touch=False):
    start = es[0][0]
    d = es[-1][0] + es[-1][1] - start
    rhythm = kind in ("double", "power", "mute")
    clean = kind in ("clean", "swell")
    bank = guitar.soft if clean or kind == "double" else guitar.starts
    center = 0.65 * es[0][2] + 0.35 * np.mean([e[2] for e in es])
    if touch:
        light, b = guitar_touch.source(center, kind, es[0][3], g)
    else:
        light, b = bank is guitar.soft, min(bank, key=lambda q: abs(q - center))
    x, loop, dev = sustained(light, b)
    t = np.arange(round((d + tail) * S)) / S
    p = np.full(len(t), float(es[0][2]))
    v = np.full(len(t), float(es[0][3]) / 90)
    if kind in ("bend", "slide", "release"):
        w = min(es[0][1] * 0.52, 0.19 if kind != "slide" else 0.067)
        p -= (-2 if kind == "release" else 2) * (
            0.5 + 0.5 * np.cos(np.pi * np.clip((t - 0.012) / w, 0, 1))
        )
    for j, m in enumerate(g["moves"][1:], 1):
        a, w = transition(es, j, m)
        q = 0.5 - 0.5 * np.cos(np.pi * np.clip((t + start - a) / w, 0, 1))
        if expressive and m in ("bend", "release", "slide"):
            # A finger sets off, crosses frets, then settles. Preserve the target and onset.
            u = np.clip((t + start - a) / w, 0, 1)
            if m == "slide":
                steps = abs(es[j][2] - es[j - 1][2])
                q -= 0.28 * np.sin(2 * np.pi * q * steps) / (2 * np.pi * steps)
            elif m == "bend":
                q = 1 - (1 - q) ** 1.36
                q += 0.023 * np.sin(np.pi * u) ** 2
            else:
                q = q**1.25
        p += (es[j][2] - es[j - 1][2]) * q
        v += (
            (es[j][3] - es[j - 1][3])
            / 90
            * (
                0.5
                - 0.5
                * np.cos(np.pi * np.clip((t + start - a + 0.018) / max(w, 0.053), 0, 1))
            )
        )
        if m in ("hammer", "pull"):
            v *= 1 + (0.13 if m == "hammer" else 0.075) * np.exp(
                -(((t + start - a - w) / 0.022) ** 2)
            )
    wobble = fx.rng.uniform(4.65, 5.55)
    if g.get("musicians") and not rhythm:
        import musicians

        p += musicians.finger(t, es, g, clean)
    elif not rhythm:
        vib = g.get("vibrato", 0.048 if clean else 0.118)
        # Vibrato grows on a sustained finger, never between fast notes.
        for j, e in enumerate(es):
            if e[1] < 0.30:
                continue
            u = t + start - e[0]
            p += (
                vib
                * np.sin(2 * np.pi * (wobble * t + 0.11 * t**2))
                * np.clip((u - 0.145) * 3.3, 0, 1)
                * np.clip((e[1] + 0.03 - u) / 0.105, 0, 1)
            )
    if expressive and not rhythm and not g.get("musicians"):
        depth = g.get("vibrato", 0.048 if clean else 0.118)
        p += (
            0.19
            * depth
            * np.sin(2 * np.pi * (wobble * 0.61 * t + 0.04 * t * t))
            * np.clip((t - 0.086) / 0.36, 0, 1)
        )
    if not g.get("musicians") or rhythm:
        p += (
            fx.rng.uniform(-0.019, 0.019)
            + (0.032 if kind == "double" else -0.012 if rhythm else 0)
            + 0.043 * np.exp(-19 * t)
        )
    if touch:
        # A light upstroke stretches the string less than a hard downstroke.
        p += (
            0.00055 * (g.get("layer_velocity", es[0][3]) - 82) - 0.017 * g["up"]
        ) * np.exp(-t * 25)
    u = np.cumsum(np.exp2((p - b - dev) / 12))
    if touch:
        u += guitar_touch.attack_offset(light, b)
    n = len(x)
    q = u >= n - 1
    u[q] = loop + (u[q] - n) % (n - loop)
    y = np.interp(u, np.arange(n + 1), np.r_[x, x[loop]])
    if touch:
        y = guitar_touch.shape(y, t, es, g, kind, tail)
        return (y * v * (0.67 if clean else 0.39)).astype("f")
    if expressive:
        # More resistance on a lower string. The bite softens as the hand lets go.
        weight = np.clip(
            0.11
            + 0.005 * (91 - es[0][3])
            + 0.044 * (g.get("string", 3) - 1)
            + 0.18 * (1 - np.exp(-1.6 * t)),
            0.05,
            0.62,
        )
        y = y + (fx.filt(y, 2300) - y) * weight
    if kind == "mute":
        y = fx.filt(y, 1580) * np.exp(-13 * t)
    attack = min(0.25, d * 0.43) if kind == "swell" else 0.004 if rhythm else 0.0055
    rel = min(
        0.42 * d + tail,
        min(0.059, tail + 0.003)
        if g["stop"] == "touch"
        else tail + (0.05 if g["stop"] == "ring" else 0.034),
    )
    body = np.exp(-t * (0.41 if clean else 0.295 if rhythm else 0.236))
    if expressive and g["stop"] == "ring" and not g.get("handoff", False):
        # Leave the final fretted pitch audible, then release and let the room decay.
        if len(es) > 1:
            body = np.maximum(body, 0.57 if clean else 0.66)
        rel = min(0.43 * d + tail, 0.65 * es[-1][1] + 0.7 * tail, 0.38)
    return (
        y * fx.gate(t, attack, rel) * body * v * (0.39 if not clean else 0.67)
    ).astype("f")


def play(x, tr):
    if tr.get("guitar_touch"):
        # A flag in a hand-written score is sufficient. Never edit the score on playback.
        draft = dict(tr)
        enable_touch(draft)
        lines = groups(draft) if "strokes" in draft["flow"] else None
        for g, es, kind, tail in guitar_touch.contacts(draft, lines):
            e = es[0]
            if tr.get("musicians"):
                g.update(musicians=tr["musicians"], seed=tr.get("hand_seed", 0))
            if tr.get("lead_di"):
                import lead

                g.update(
                    musicians=tr.get("musicians", 0.85), seed=tr.get("hand_seed", 0)
                )
                y = lead.gesture(es, g, kind, tail)
            else:
                y = voice(es, g, kind, tail, expressive=True, touch=True)
            fx.put(x, e[0], y, 1, e[5] if len(e) > 5 else tr.get("pan", 0))
        return
    flow = tr["flow"]
    clean = tr["amp"] == "glass"
    shaped = tr.get("phrased_amp", False)
    if "strokes" in flow:
        lines = groups(tr)
        for i, (g, es, end) in enumerate(lines):
            e = es[0]
            kind = e[4] if len(e) > 4 else tr["instrument"]
            tail = {"ring": 0.16 if clean else 0.115, "touch": 0.054, "damp": 0.009}[
                g["stop"]
            ]
            if shaped and g["stop"] == "ring":
                tail = 0.235 if clean else 0.185
            if i + 1 < len(lines):
                nex = lines[i + 1][0]
                overlap = (
                    0.016
                    if nex["string"] == g["string"]
                    else 0.055
                    if not clean
                    else 0.13
                )
                tail = min(tail, max(0.004, nex["at"] - end + overlap))
            for a, z in flow.get("rests", []):
                if a >= end - 0.00001:
                    tail = min(tail, max(0, a - end))
            if shaped and i + 1 < len(lines) and lines[i + 1][0]["at"] - end < 0.075:
                g = dict(g, handoff=True)
            y = voice(es, g, kind, tail, shaped)
            if shaped and clean and i and -0.012 <= e[0] - lines[i - 1][2] < 0.035:
                # A nearby string still rings under the next light pick.
                age = np.arange(len(y)) / S
                y *= 1 - 0.36 * np.exp(-age / 0.042)
            fx.put(x, e[0], y, 1, e[5] if len(e) > 5 else tr.get("pan", 0))
    else:
        for e in sorted(tr["notes"]):
            kind = e[4] if len(e) > 4 else tr["instrument"]
            if kind not in ("power", "mute", "double"):
                raise ValueError("Strum requires chord tones")
            mute = kind == "mute"
            y = voice(
                [e],
                dict(moves=["pick"], stop="damp" if mute else "touch"),
                kind,
                0.01 if mute else 0.068 if shaped else 0.043,
                shaped,
            )
            fx.put(
                x,
                e[0] if shaped else e[0] + fx.rng.uniform(-0.002, 0.002),
                y,
                1,
                e[5] if len(e) > 5 else tr.get("pan", 0),
            )


def inspect(tr, wav):
    """Measure the actual bounce, relative to the adjacent sustained sound."""
    import soundfile as sf

    if tr.get("answer_notes"):
        import lead_roles

        tr = lead_roles.part(tr, tr["answer_notes"])
    if tr.get("guitar_touch") and "strokes" not in tr.get("flow", {}):
        tr = dict(tr)
        enable_touch(tr)
    notes = sorted(tr["notes"])
    flow = tr.get("flow", {})
    moves = (
        {e[0]: m for g, es, _ in groups(tr) for e, m in zip(es, g["moves"])}
        if "strokes" in flow
        else {}
    )
    joins = [
        (b[0], moves.get(b[0], "candidate"))
        for a, b in zip(notes, notes[1:])
        if -0.0121 <= b[0] - a[0] - a[1] <= 0.0351
    ]
    exits = []
    rows = []
    offset = getattr(wav, "offset", 0)
    with sf.SoundFile(wav) as f:
        for at, move in joins:
            if at < 0.065:
                continue
            f.seek(max(0, round(at * S) - 2640 - offset))
            y = f.read(5280, dtype="float32") * getattr(wav, "gain", 1)
            if len(y) < 5280:
                continue
            z = 10 * np.log10(1.0e-12 + np.mean(y.reshape(24, -1) ** 2, axis=1))
            ref = np.median(np.r_[z[0:6], z[-6:]])
            rows.append(
                dict(
                    second=at,
                    move=move,
                    dip_db=round(float(max(0, ref - min(z[7:17]))), 2),
                    jump_db=round(float(max(z[12:18]) - np.median(z[3:10])), 2),
                    floor_dbfs=round(float(min(z[7:17])), 2),
                )
            )
        for i, e in enumerate(notes):
            stop = e[0] + e[1]
            gap = (
                notes[i + 1][0] if i + 1 < len(notes) else (len(f) + offset) / S
            ) - stop
            if gap < 0.34 or stop < 0.36 or e[1] < 0.25:
                continue
            f.seek(max(0, round(stop * S) - 15435 - offset))
            y = f.read(28665, dtype="float32") * getattr(wav, "gain", 1)
            if len(y) < 28665:
                continue
            lv = 10 * np.log10(1.0e-12 + np.mean(y.reshape(13, -1) ** 2, axis=1))
            fall = float(np.median(lv[:3]) - lv[6])
            exits.append(
                dict(
                    second=round(stop, 4),
                    approach_db=round(fall, 2),
                    tail_dbfs=round(float(lv[-1]), 2),
                    abrupt=bool(fall < 2 and lv[6] > -46 and lv[6] - lv[8] > 15),
                )
            )
    flags = [
        r for r in rows if r["dip_db"] > 8 or r["jump_db"] > 7 or r["floor_dbfs"] < -70
    ]
    return dict(
        notes=len(notes),
        picks=len(flow.get("strokes", notes)),
        joins=len(rows),
        legato=sum(r["move"] not in ("pick", "candidate") for r in rows),
        exits=exits[:60],
        worst_dip_db=max([r["dip_db"] for r in rows], default=None),
        flags=flags[:40],
        flag_count=len(flags),
        points=rows[:200],
    )
