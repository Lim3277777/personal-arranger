"""Write a four-piece backing in 4/4. Bar numbers and optional guide index start at one."""

import itertools
import math
import random
import re
from statistics import median

import ensemble
import numpy as np
import performance

ENERGY = {"soft": 0.45, "pocket": 0.65, "drive": 0.84}
NAMES = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"]
INTERVALS = {
    "": (0, 4, 7),
    "m": (0, 3, 7),
    "5": (0, 7),
    "7": (0, 4, 7, 10),
    "maj7": (0, 4, 7, 11),
    "m7": (0, 3, 7, 10),
    "6": (0, 4, 7, 9),
    "m6": (0, 3, 7, 9),
    "9": (0, 4, 7, 10, 14),
    "maj9": (0, 4, 7, 11, 14),
    "m9": (0, 3, 7, 10, 14),
    "add9": (0, 4, 7, 14),
    "madd9": (0, 3, 7, 14),
    "sus2": (0, 2, 7),
    "sus4": (0, 5, 7),
    "7sus4": (0, 5, 7, 10),
    "dim": (0, 3, 6),
    "dim7": (0, 3, 6, 9),
    "m7b5": (0, 3, 6, 10),
    "aug": (0, 4, 8),
}
ALIASES = {
    "min": "m",
    "maj": "",
    "M": "",
    "M7": "maj7",
    "M9": "maj9",
    "min7": "m7",
    "min9": "m9",
    "+": "aug",
    "sus": "sus4",
    "ø7": "m7b5",
}


def pc(name):
    natural = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
    return (natural[name[0].upper()] + {"b": -1, "#": 1, "": 0}[name[1:]]) % 12


def parse(symbol):
    if isinstance(symbol, str):
        symbol = symbol.strip().replace("♯", "#").replace("♭", "b")
        m = re.fullmatch(r"([A-Ga-g][b#]?)([^/]*)(?:/([A-Ga-g][b#]?))?", symbol)
        if m and (quality := ALIASES.get(m[2], m[2])) in INTERVALS:
            return pc(m[1]), INTERVALS[quality], pc(m[3] or m[1])
    raise ValueError(f"Unsupported chord {symbol!r}. Use e.g. C, Am7, Fmaj9, G/B")


def guide(tracks, index):
    if index is not None and (type(index) is not int or not 1 <= index <= len(tracks)):
        raise ValueError("melody_track is a one-based track number")
    candidates = []
    for i, tr in enumerate(tracks, 1):
        if index is not None and i != index:
            continue
        if "audio" in tr or not tr.get("notes") or ensemble.role(tr) == "drums":
            continue
        ns = sorted(tr["notes"])
        if any(
            a[0] + a[1] > b[0] + 0.045 or a[0] == b[0]
            for a, b in itertools.pairwise(ns)
        ):
            continue
        if any(
            t < 0
            or d <= 0
            or not math.isfinite(t + d)
            or not 0 <= p <= 127
            or int(p) != p
            for t, d, p, *_ in ns
        ):
            raise ValueError("Invalid melody notes")
        named = re.search(
            r"melody|vocal|主旋律|人声|导唱|主唱", tr["name"], re.IGNORECASE
        )
        rank = (
            bool(named),
            ensemble.role(tr) != "bass",
            median(e[2] for e in ns) >= 48,
            len(ns),
        )
        candidates.append((rank, i, ns))
    if not candidates:
        raise ValueError("Provide chords or a scored monophonic melody track")
    return max(candidates, key=lambda v: v[0])[1:]


def harmonize(notes, bars, beat, key):
    """Estimate one key, then optimize the path of chord functions over the whole phrase."""
    weights = np.zeros((bars, 12))
    for t, d, p, *_ in notes:
        start, end = t / beat, (t + d) / beat
        for j in range(int(start // 4), min(bars, math.ceil(end / 4))):
            a, z = max(start, j * 4), min(end, j * 4 + 4)
            emphasis = (
                1.45 if a - j * 4 < 0.11 else 1.2 if abs(a - j * 4 - 2) < 0.11 else 1
            )
            weights[j, int(p) % 12] += (z - a) * emphasis
    if key:
        if not re.fullmatch(r"[A-G][b#]?m?", key):
            raise ValueError("Expected a key such as C, Bb or F#m")
        tonic, minor = pc(key.rstrip("m")), key.endswith("m")
    else:
        profile = weights.sum(axis=0)
        profile /= profile.sum()

        # Tonic, third and fifth, with a bonus for phrase resolution.
        def fit(option):
            root, minor = option
            shape = (
                [5, -4, 1, 3, -4, 2, -4, 4, 1, -4, 2, -1]
                if minor
                else [5, -4, 2, -4, 3, 2, -4, 4, -4, 1, -4, 1]
            )
            return profile @ np.roll(shape, root) + 0.85 * (notes[-1][2] % 12 == root)

        tonic, minor = max(((r, m) for r in range(12) for m in (False, True)), key=fit)
    palette = (
        [(0, "m"), (2, "dim"), (3, ""), (5, "m"), (7, "7"), (8, ""), (10, ""), (7, "m")]
        if minor
        else [(0, ""), (2, "m"), (4, "m"), (5, ""), (7, ""), (9, "m"), (11, "dim")]
    )
    labels = [NAMES[(tonic + d) % 12] + q for d, q in palette]
    evidence = weights / np.maximum(1, weights.sum(axis=1, keepdims=True))
    fit = np.zeros((bars, len(labels)))
    changes = np.zeros((len(labels), len(labels)))
    for i, (degree, quality) in enumerate(palette):
        root = (tonic + degree) % 12
        members = [(root + p) % 12 for p in INTERVALS[quality]]
        fit[:, i] = evidence[:, members].sum(axis=1) * 4 + evidence[:, root] * 0.42
        if quality == "dim":
            fit[:, i] -= 0.42
        for j, (other, _) in enumerate(palette):
            changes[i, j] = {0: -0.24, 5: 0.32, 7: 0.18, 2: 0.17, 9: 0.16}.get(
                (other - degree) % 12, 0
            )
    fit[0, 0] += 0.49
    fit[-1, 0] += 0.85
    path = []
    for j in range(1, bars):
        scores = fit[j - 1, :, None] + (
            changes if weights[j].any() else np.eye(len(labels)) * 1.2
        )
        path.append(scores.argmax(axis=0))
        fit[j] += scores.max(axis=0)
    route = [fit[-1].argmax()]
    for back in reversed(path):
        route.append(back[route[-1]])
    return [labels[i] for i in reversed(route)], NAMES[tonic] + ("m" if minor else "")


def sections_for(style, sections, bars):
    if style not in ENERGY or (sections is not None and not isinstance(sections, list)):
        raise ValueError("Choose soft, pocket or drive and a list of sections")
    rows = []
    for row in sections or []:
        if not isinstance(row, dict) or set(row) - {"bar", "style", "energy"}:
            raise ValueError("Each section takes bar, style and energy")
        bar = row.get("bar")
        if type(bar) is not int or not (rows[-1]["bar"] if rows else 0) < bar <= bars:
            raise ValueError("Use increasing, one-based section starts inside the song")
        if not rows and bar > 1:
            rows.append(dict(bar=1, style=style, energy=ENERGY[style]))
        style = row.get("style", style)
        if style not in ENERGY:
            raise ValueError("Unknown section style")
        energy = row.get("energy", ENERGY[style])
        if type(energy) not in (int, float) or not 0 <= energy <= 1:
            raise ValueError("Section energy must be 0–1")
        rows.append(dict(bar=bar, style=style, energy=energy))
    return rows or [dict(bar=1, style=style, energy=ENERGY[style])]


def parts(tracks, styles):
    used = {t["name"].casefold() for t in tracks}
    if len(used) < len(tracks):
        raise ValueError("Existing tracks must have unique names")
    used.update(t.get("midi_name", "").casefold() for t in tracks)

    def part(name, instrument, pan, db, room, **kw):
        number = 1
        while name in used or any(re.fullmatch(name + r" [0-9]+", s) for s in used):
            number += 1
            if f"{name} {number}" not in used:
                name = f"{name} {number}"
                break
        used.add(name)
        return dict(
            name=name,
            midi_name=name,
            instrument=instrument,
            notes=[],
            pan=pan,
            db=db,
            room=room,
            humanize=0,
            **kw,
        )

    ep = styles == {"pocket"}
    keys = part(
        "电钢琴" if ep else "钢琴", "ep" if ep else "pf", -0.23, -23, 0.18, highpass=92
    )
    clean = "drive" not in styles
    guitar = part(
        "电吉他",
        "clean" if clean else "power",
        0.27,
        -25,
        0.17,
        amp="glass" if clean else "crunch",
        phrased_amp=True,
        flow=dict(guitar=True, strum=not clean),
    )
    bass = part("贝斯", "finger", 0, -22, 0.04)
    drums = part(
        "架子鼓",
        "kick",
        0,
        -20,
        0.11,
        flow=dict(balance_db={"sn": -1.6, "closedhat": -2, "openhat": -3}),
    )
    return [keys, guitar, bass, drums]


def voicing(root, steps, previous):
    # Invert the upper voices to keep common notes. Let the bass cover low roots.
    tones = [(root + x) % 12 for x in steps if not (len(steps) > 4 and x == 7)]
    options = []
    for bottom in range(49, 61):
        if bottom % 12 in tones:
            options.append(sorted(bottom + (p - bottom) % 12 for p in tones))

    def cost(chord):
        return abs(sum(chord) / len(chord) - 59) + sum(
            min(abs(p - q) for q in previous) for p in chord
        )

    return min(options, key=cost)


DRUMS = {
    "kick": 36,
    "rim": 37,
    "sn": 38,
    "closedhat": 42,
    "openhat": 46,
    "pedhat": 44,
    "tomhi": 48,
    "tommid": 45,
    "tomlo": 41,
}


def arrange(parts, harmony, sections, beat, rng, busy):
    keys, guitar, bass, drums = parts
    prior = [53, 59, 64]
    starts = {s["bar"] - 1: s for s in sections}
    for i, (root, steps, bottom) in enumerate(harmony):
        if i in starts:
            section = starts[i]
        style = section["style"]
        pos = i - section["bar"] + 1
        soft, pocket = style == "soft", style == "pocket"
        last = i == len(harmony) - 1
        landing = last and pos > 0
        # Vary the answer every other four bars, even over a repeated progression.
        answer = pos % 8 >= 4 and not busy[i]
        turn = not last and (i + 1 in starts or pos % 4 == 3 or i == len(harmony) - 2)
        rising = turn and starts.get(i + 1, section)["energy"] >= section["energy"]
        e = section["energy"] + (0, 0.025, 0.075, -0.02)[pos % 4]
        level = 0.58 + 0.52 * e
        notes = voicing(root, steps, prior)
        prior = notes

        def play(
            tr, at, length, pitch, velocity, kind=None, spread=0, *, i=i, level=level
        ):
            start = (4 * i + at) * beat + spread
            d = max(0.026, min(length, 4 - at) * beat - spread)
            v = ensemble.strength((velocity + rng.uniform(-3, 3)) * level)
            tr["notes"].append(
                [round(start, 6), round(d, 6), pitch, v, kind or tr["instrument"]]
            )

        def drum(at, kind, velocity):
            play(drums, at, 0.22, DRUMS[kind], velocity, kind)

        # Feet and bass share starts. The last pickup anticipates the next bass note.
        if landing:
            feet = [0]
        elif soft:
            feet = [0, 2] if e < 0.58 or pos % 2 == 0 else [0, 1.5, 2.5]
        elif pocket:
            feet = [0, 1.75, 2.5] if pos % 2 else [0, 0.75, 2.5]
        else:
            feet = [0, 1.5, 2, 2.5] if pos % 2 or e > 0.86 else [0, 1.5, 2]
        if answer and not landing and pos % 4 == 0:
            if soft:
                feet = [0, 2.5]
            elif pocket:
                feet = [0, 1.25, 2.75]
            else:
                feet = [0, 0.75, 2, 2.5]
        if not last and not turn and e > 0.72 and pos % 2:
            feet.append(3.5)
        for at in feet:
            drum(at, "kick", 99 if at in (0, 2) else 78)
        low = 28 + (bottom - 28) % 12
        fifth = 33 + (root + (steps[2] if len(steps) > 2 else 7) - 33) % 12
        line = [
            (at, low if at in (0, 2) else low + 12 if j % 2 == 0 else fifth)
            for j, at in enumerate(feet)
        ]
        if not last and (turn or (pocket and pos % 2 == 0)):
            target = 28 + (harmony[i + 1][2] - 28) % 12
            line.append((3.5, target + (1 if target <= low else -1)))
        for j, (at, pitch) in enumerate(line):
            end = line[j + 1][0] if j + 1 < len(line) else 3.34 if landing else 4
            gate = 0.75 if pocket and not landing else 0.965
            play(bass, at, (end - at) * gate, pitch, 90 if at in (0, 2) else 74)

        if not landing:
            for at in (1, 3):
                drum(at, "rim" if soft and e < 0.67 else "sn", 84 if at == 1 else 92)
            if pocket:
                drum(1.5 if pos % 2 else 2.75, "sn", 32)
            if turn and rising:
                if soft:
                    drum(3.5, "tomlo", 66)
                else:
                    drum(3.25, "tomhi", 62)
                    drum(3.5, "tommid", 68)
                    drum(3.75, "tomlo", 77)
        for j in range(1 if landing else 7 if turn else 8):
            if soft and e < 0.5 and j % 2 and j != 5:
                continue
            hat = (
                "openhat"
                if (j == 7 and e > 0.69 and pos % 2)
                or (j == 0 and not soft and pos == 0)
                else "closedhat"
            )
            drum(j / 2, hat, (71 if hat == "openhat" else 56 if j % 2 == 0 else 38))
        if pocket and not landing and e >= 0.55:
            drum(0.75 if pos % 2 else 1.75, "closedhat", 31)

        # Leave room for the guide. Keys take the end of a line when the guitar lets go.
        if landing:
            comp = [(0, 3.74)]
        elif soft:
            comp = [(0, 2.38), (2.5, 1.45)] if pos % 2 else [(0, 3.91)]
        elif pocket:
            comp = [(0 if not pos % 2 else 0.5, 1.14), (1.75, 0.48), (2.75, 1.12)]
        else:
            comp = [(0, 1.88), (2, 1.83)] if e > 0.65 else [(0, 3.8)]
        for at, length in comp:
            for j, p in enumerate(notes):
                play(
                    keys,
                    at,
                    length,
                    p,
                    (74 if at == 0 else 62) - (4 if j == 1 else 0),
                    spread=j * min(beat * 0.025, 0.009),
                )
        if not busy[i] and not landing and (turn or pos % 2 == 1):
            reply = notes[0] + 12
            if answer:
                # A shared chord tone can foreshadow the next bar without dissonance.
                next_root, next_steps, _ = harmony[min(i + 1, len(harmony) - 1)]
                common = [
                    p
                    for p in notes
                    if (p - next_root) % 12 in [step % 12 for step in next_steps]
                ]
                if common:
                    reply = common[0] + 12
            play(keys, 3.25 if pocket else 3, 0.69, reply, 57)

        if guitar["flow"]["strum"]:
            # Standard-tuning root, fifth, octave on adjacent strings.
            base = 40 + (root - 40) % 12
            shape = [base, base + (steps[2] if len(steps) > 2 else 7), base + 12]
            attacks = (
                [0]
                if landing
                else [0, 2.5]
                if soft
                else [0.5, 1.75, 2.5]
                if pocket
                else [0, 0.5, 1.5, 2, 2.5, 3.5]
                if e > 0.74
                else [0, 1.5, 2.5]
            )
            if answer and not landing and pos % 4 == 1:
                attacks = (
                    [0.5, 2]
                    if soft
                    else [0, 1.25, 2.5]
                    if pocket
                    else [0, 1, 1.5, 2.5, 3]
                )
            if turn:
                attacks = [a for a in attacks if a < 3]
            for j, at in enumerate(attacks):
                stop = (
                    attacks[j + 1]
                    if j + 1 < len(attacks)
                    else 3.28
                    if turn or landing
                    else 3.99
                )
                mute = not soft and not landing and at == 0.5 and not pocket
                kind = (
                    "mute"
                    if mute
                    else "double"
                    if soft or pocket or at % 1
                    else "power"
                )
                for p in shape[: 2 if mute or soft or pocket else 3]:
                    play(
                        guitar,
                        at,
                        0.35 if mute else stop - at,
                        p,
                        64 if kind == "double" else 80,
                        kind,
                    )
        else:
            # Fingerboard phrases alternate re-picks and same-string changes.
            upper = [p + 12 if p < 55 else p for p in notes]
            upper = sorted(upper)
            rhythm = (
                [0, 0.5, 1]
                if landing
                else [0.5, 1, 1.75, 2.5]
                if pocket
                else [0, 1, 1.5, 2.5]
                if not pos % 2
                else [0.5, 1.5, 2]
            )
            if not busy[i] and not (landing or turn) and e > 0.47:
                rhythm.append(3.5)
            release = 3.23 if turn else 3.61 if landing else 3.98
            for j, at in enumerate(rhythm):
                stop = rhythm[j + 1] if j + 1 < len(rhythm) else release
                contour = (
                    (-1, 1, 0, 1, -1) if answer and not landing else (0, 1, -1, 1, 0)
                )
                p = upper[contour[j]]
                # Re-pick instead of holding a single finger gesture over twelve seconds.
                repeats = math.ceil((stop - at) * beat / 11.9)
                span = (stop - at) / repeats
                for rep in range(repeats):
                    play(
                        guitar,
                        at + span * rep,
                        span,
                        p,
                        71 if j == 0 and rep == 0 else 63,
                    )


def write(
    score, chords=None, sections=None, melody_track=None, style="soft", amount=0.8
):
    """Append keys, guitar, bass and kit. Mutate the draft only after the new parts validate."""
    bpm = score.get("bpm")
    if (
        score.get("meter", [4, 4]) != [4, 4]
        or type(bpm) not in (float, int)
        or not 5 < bpm <= 480
    ):
        raise ValueError("Use fixed tempo 4/4, 5 < bpm <= 480")
    if any(
        tempo <= 0 or abs(60_000_000 / tempo - bpm) > 0.01
        for _, tempo in score.get("source_tempos_us", [])
    ):
        raise ValueError("Variable-tempo MIDI needs a fixed beat grid first")
    if type(amount) not in (int, float) or not 0 <= amount <= 1:
        raise ValueError("Use a feel amount from 0 to 1")
    beat = 60 / bpm
    tracks = score.get("tracks", [])
    seed = score.get("seed", 1130)
    if type(seed) is not int or seed < 0 or not isinstance(tracks, list):
        raise ValueError("Use a nonnegative integer seed and a list of tracks")
    if chords is not None and (not isinstance(chords, list) or not chords):
        raise ValueError("Provide a nonempty chord list, one symbol per bar")
    melody = []
    if chords is None or melody_track is not None:
        melody_track, melody = guide(tracks, melody_track)
    melody_bars = max(
        1, math.ceil(max((t + d for t, d, *_ in melody), default=0) / (beat * 4) - 1e-6)
    )
    bars = score.get("bars", len(chords) if chords else melody_bars)
    if type(bars) is not int or bars < 1 or bars > 1800 / (4 * beat):
        raise ValueError("Use a positive integer number of bars within 30 minutes")
    if chords and len(chords) != bars:
        raise ValueError("Provide exactly one chord per bar")
    if melody_bars > bars:
        raise ValueError("The selected melody extends beyond the specified bars")
    duration = score.get("duration", 0)
    if type(duration) not in (int, float) or not 0 <= duration <= 1800:
        raise ValueError("Check score duration")
    if any(t.get("printed_source") for t in tracks):
        if duration < max(1, bars * 4 * beat - 1e-6):
            raise ValueError("The band would outlast an aligned audio print")
    else:
        duration = max(duration, min(1800, bars * 4 * beat + 1.5))
    sections = sections_for(style, sections, bars)
    source, key = "provided", score.get("key")
    if chords is None:
        source = "inferred"
        chords, key = harmonize(melody, bars, beat, key)
    harmony = [parse(chord) for chord in chords]
    new = parts(tracks, {s["style"] for s in sections})
    busy = [False] * bars
    for t, d, *_ in melody:
        for i in range(int(t / (4 * beat)), min(bars, math.ceil((t + d) / (4 * beat)))):
            if t + d > (i * 4 + 3) * beat:
                busy[i] = True
    arrange(new, harmony, sections, beat, random.Random(seed), busy)
    draft = dict(bpm=bpm, seed=seed, duration=duration, tracks=new)
    changes = [((row["bar"] - 1) * 4 * beat, row["style"]) for row in sections[1:]]
    feel = ensemble.feel(draft, sections[0]["style"], amount, changes)
    feel["sources"] = {
        role: [n + len(tracks) for n in indexes]
        for role, indexes in feel["sources"].items()
    }
    # Clean strokes follow the nearest kick's timing. Preserve the joins between
    # fingers in one phrase and the written breath before the next phrase.
    if not new[1]["flow"]["strum"] and amount:
        kicks = {
            round(t / beat * 4): t for t, _, _, _, k in new[3]["notes"] if k == "kick"
        }
        picked = new[1]["notes"]
        offsets = []
        for t, *_ in picked:
            foot = kicks.get(round(t / beat * 4), t)
            offsets.append(max(0, foot - t + 0.004 * amount))
        for j, note in enumerate(picked):
            t, d = note[:2]
            tied = j + 1 < len(picked) and abs(picked[j + 1][0] - t - d) < 0.00001
            note[0] = round(t + offsets[j], 6)
            note[1] = round(d - offsets[j] + (offsets[j + 1] if tied else 0), 6)
    touch = performance.enable_touch(new[1])
    report = dict(
        source=source,
        key=key,
        bars=bars,
        chords=list(chords),
        sections=sections,
        melody_track=melody_track,
        tracks=[t["name"] for t in new],
        feel=feel,
        guitar=touch,
    )
    # Avoid changing any pre-existing track's room or bus processing.
    if not tracks:
        score.setdefault(
            "ensemble",
            dict(room_seed=1921, decay=1.92, predelay=0.027, threshold_db=-22),
        )
    score.setdefault("rhythm_pass", feel)
    score.setdefault("tracks", []).extend(new)
    score.update(bars=bars, duration=duration, stem_names="plain")
    return report
