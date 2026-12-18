"""Offline repick control. Seconds refer to the performed stroke schedule, not MIDI ticks."""

import numpy as np
import string_line as gl
from reaper_media import S


def energy(x):
    return float(10 * np.log10(1e-14 + np.mean(np.square(x, dtype=np.float64))))


def contact(y, t):
    """Stereo is measured without channel cancellation. Return dB, not perceptual ratings."""

    def window(a, b):
        return y[round((t + a) * S) : round((t + b) * S)]

    if t < 0.09 or t + 0.09 > len(y) / S:
        return None
    left, right = window(-0.09, -0.045), window(0.045, 0.09)
    l, r = energy(left), energy(right)
    if min(l, r) < -72:
        return None
    slices = [window(a, a + 0.015) for a in np.arange(-42, 29, 2) / 1000]

    def tilt(x):
        return energy(np.diff(x, axis=0)) - energy(x)

    h = max(tilt(x) for x in slices) - 0.5 * (tilt(left) + tilt(right))
    # Fit on EGDB RealData clips 1/3/5. Offline cue for dry DI only.
    valley = float(np.clip(3.22666 + 1.16627 * h, 0, 20))
    e = [energy(window(a - 0.0075, a + 0.0075)) for a in np.arange(-35, 36, 2) / 1000]
    return dict(
        step_db=r - l,
        depth_db=(l + r) * 0.5 - min(e),
        crest_db=max(e) - (l + r) * 0.5,
        di_estimate_db=valley,
    )


def repicks(y, line, slots, raw):
    """Only re-attacks inside one line, before any room return or sweep is mixed in."""
    if len(line.strokes) < 2:
        return y
    # Guard the natural decay of held notes. A force peak already has DI,
    # amp and velocity emphasis. Do not reinforce it a fourth time.
    out = y.copy()
    for i, a in enumerate(slots[1:-1], 1):
        prev, cur = line.strokes[i - 1 : i + 1]
        length = slots[i + 1] - a
        if min(length, a - slots[i - 1]) < 0.157 or prev.tones[-1].seconds < 0.107:
            continue
        m = contact(out, a)
        if m is None:
            continue
        dry = contact(raw, a)
        # A deep break that was already present in the dry take may be intentional.
        if dry and dry["depth_db"] > max(19.0, dry["di_estimate_db"] + 10):
            continue
        # Shrink only the high tail. P75 of the ap3 exercise and RealData,
        # with more room for an accented leap. No lifting of the noise floor.
        shoulder = (4.49 + 5.82) / 2
        force = cur.tones[0].force - prev.tones[-1].force
        budget = shoulder + 0.57 * np.tanh(force / 20)
        # For an isolated held note the verification stage can leave a softer
        # tail. Reserve room for that decay before the next pick.
        if len(prev.tones) == 1 and prev.tones[0].seconds > 0.75:
            budget -= 1.35
        diff = m["step_db"] - budget
        if diff <= 0:
            continue
        cut = min(6.0, 0.89 * diff)
        start = round((a - 0.010) * S)
        end = min(len(y), round((a + length + 0.026) * S))
        u = np.arange(start, end) / S - a
        # Stay down through the next sustain, then free the gain only as the
        # string loses energy. Explicitly limit how fast that release can rise.
        release = np.minimum(0.85 * cut, np.maximum(u - 0.10, 0) * 9.0)
        gain = (cut - release) * gl.ease((u + 0.010) / 0.015)
        if i + 1 < len(line.strokes):
            gain *= 1 - gl.ease((u - length + 0.070) / 0.068)
        else:
            gain *= 1 - gl.ease((u - length + 0.06) / 0.085)
        out[start:end] *= 10 ** (-gain / 20)
    return out


def sweep_mix(audio, seq, origin, lines, companions, role):
    """Leave the strum to a supporting hand when it already plays the same downbeat."""
    if role not in ("lead", "clean") or not seq:
        return audio
    others = [e for e in companions if e.track != seq[0].track]
    intervals = [(l.at, l.at + sum(gl.duration(st) for st in l.strokes)) for l in lines]
    for e in seq:
        hits = sum(1 for m in others if abs(m.at - e.at) < 0.065)
        if role == "lead":
            space = min(
                (max(a - e.at - e.hold, e.at - b) for a, b in intervals), default=1.0
            )
            if hits:
                cut = 11 if hits >= 2 else 7
            elif space < 0.035:
                cut = 8
            elif space < 0.10:
                cut = 4
            else:
                continue
        elif hits and any(a - 0.55 <= e.at <= b + 0.10 for a, b in intervals):
            cut = 3.5 if hits >= 2 else 2.0
        else:
            continue
        lo = max(0, round((e.at - origin - 0.018) * S))
        hi = min(len(audio), round((e.at - origin + e.hold + e.ring + 0.06) * S))
        u = np.arange(lo, hi) / S + origin - e.at
        shape = gl.ease((u + 0.018) / 0.018) * (
            1 - gl.ease((u - max(0.05, e.hold - 0.04)) / (0.10 + e.ring))
        )
        audio[lo:hi] *= (10 ** (-cut * shape / 20))[:, None]
    return audio


def options(lines):
    """Suggest playable same-string joins. Never silently rewrite the fretting or MIDI."""
    import guitar_motion

    result = []
    for l in lines:
        slots, _ = guitar_motion.schedule(l)
        for i, (a, b) in enumerate(zip(l.strokes, l.strokes[1:]), 1):
            if a.string != b.string:
                continue
            step = b.tones[0].pitch - a.tones[-1].pitch
            if not 1 <= abs(step) <= 4 or b.tones[0].force > a.tones[-1].force + 5:
                continue
            tones = (
                a.tones
                + [
                    b.tones[0].model_copy(
                        update={"move": "pull" if step < 0 else "hammer"}
                    )
                ]
                + b.tones[1:]
            )
            if len(tones) > 10:
                continue
            hand = [n.pitch for n in tones]
            # A slide resets the left hand. Reject wide static stretches.
            if any(n.move == "slide" for n in tones):
                hand = hand[max(k for k, n in enumerate(tones) if n.move == "slide") :]
            if max(hand) - min(hand) > 5:
                continue
            try:
                gl.validate(a.model_copy(update={"tones": tones}))
            except ValueError:
                continue
            result.append(
                dict(
                    line=l.at,
                    stroke=i + 1,
                    at=round(float(l.at + slots[i]), 4),
                    move="pull" if step < 0 else "hammer",
                    span=max(hand) - min(hand),
                )
            )
    return result


def articulate(lines):
    """A/B-only re-fingering of a same-string descending reply; don't change note times."""
    changes = options(lines)
    out = [l.model_copy(deep=True) for l in lines]
    for l in out:
        candidates = [r for r in changes if r["line"] == l.at and r["move"] == "pull"]
        # One join per phrase. Avoid compound stretches from greedy merging.
        if not candidates:
            continue
        i = min(candidates, key=lambda r: r["span"])["stroke"] - 2
        a, b = l.strokes[i : i + 2]
        b.tones[0].move = "pull"
        a.tones.extend(b.tones)
        gl.validate(a)
        del l.strokes[i + 1]
    return out


def inspect(track, file, start, end):
    import guitar_motion, reaper_media, phrase_core

    if not track.get("string_lines") or file.muted:
        raise ValueError("Select an active performed lead")
    lines = [gl.Line(**e) for e in track["string_lines"]]
    rows = []
    for line in lines:
        slots, _ = guitar_motion.schedule(line)
        for i, st in enumerate(line.strokes):
            a = line.at + slots[i]
            for j, n in enumerate(st.tones):
                if (
                    (i or j)
                    and start <= a < end
                    and phrase_core.active_attack(track, a)
                ):
                    move = (
                        n.move
                        if j
                        else "same_string_pick"
                        if st.string == line.strokes[i - 1].string
                        else "cross_string_pick"
                    )
                    center = round(a * S)
                    clip = reaper_media.read(file, center - 8820, center + 8820)
                    if center < 8820:
                        clip = np.pad(clip, ((8820 - center, 0), (0, 0)))
                    measured = contact(clip, 0.2)
                    if measured:
                        from scipy.signal import butter, sosfilt

                        high = sosfilt(
                            butter(4, 1850, "high", fs=S, output="sos"), clip, axis=0
                        )

                        def step(y):
                            return energy(y[9967:12083]) - energy(y[5557:7673])

                        prev = st.tones[j - 1] if j else line.strokes[i - 1].tones[-1]
                        measured.update(
                            interval=n.pitch - prev.pitch,
                            since_pick_s=float(a - line.at - slots[i if j else i - 1]),
                            high_share_step_db=step(high) - step(clip),
                        )
                    if measured:
                        measured.pop("di_estimate_db")
                        rows.append(
                            dict(
                                at=round(float(a), 5),
                                move=move,
                                string=st.string,
                                pitch=n.pitch,
                                **{k: round(v, 3) for k, v in measured.items()},
                            )
                        )
                a += n.seconds * (slots[i + 1] - slots[i]) / gl.duration(st)
    return dict(
        events=rows,
        alternatives=[
            r
            for r in options(lines)
            if start <= r["at"] < end and phrase_core.active_attack(track, r["at"])
        ],
        note="45–90 ms 电平。另列上次拨弦至今秒数、跨越半音、前后 26–74 ms 内 1.85 kHz 以上能量占比之差。音高也影响高频，结合快句对照，不当作听觉阈值。",
    )


def shift_reply(track, at):
    """Try a wide up-slide as a position change followed by descending legato."""
    from types import SimpleNamespace

    lines = [gl.Line(**e) for e in track["string_lines"]]
    (line,) = [l for l in lines if abs(l.at - at) < 0.0001]
    if len(line.strokes) != 2:
        raise ValueError("Expected a two-stroke answer")
    a, b = line.strokes
    if (
        a.string != b.string
        or len(a.tones) != 2
        or a.tones[-1].move != "slide"
        or a.tones[-1].pitch - a.tones[0].pitch < 4
        or a.string <= 1
        or not 1 <= a.tones[-1].pitch - b.tones[0].pitch <= 4
    ):
        raise ValueError("Expected a wide slide and descending same-string reply")
    target = a.tones.pop()
    target.move = "pick"
    target.force = round(0.82 * target.force)
    b.tones[0].move = "pull"
    b.tones.insert(0, target)
    if len(b.tones) > 10 or any(n.move != "pull" for n in b.tones[1:]):
        raise ValueError("Use a descending line")
    b.string -= 1
    a.vibrato = min(0.045, a.vibrato)
    gl.validate(a)
    gl.validate(b)
    pressed = [
        n.pitch - gl.OPEN[b.string] for n in b.tones if n.pitch > gl.OPEN[b.string]
    ]
    if not pressed or max(pressed) - min(pressed) > 4:
        raise ValueError("Unplayable shift")
    new = gl.score(
        track["name"],
        SimpleNamespace(
            lines=lines, drive=track["drive"], performance=track["performance"]
        ),
    )
    stop = round(line.at + gl.duration(a) + gl.duration(b), 6)

    def inside(e):
        return line.at - 1e-6 <= e[0] <= stop + 1e-6

    if [e[:3] for e in track["notes"] if inside(e)] != [
        e[:3] for e in new["notes"] if inside(e)
    ]:
        raise ValueError("Unexpected competing notes")
    for k in ("fret_changes", "pitch_bends", "cc", "midi_strokes", "notes"):
        track[k] = sorted(
            [e for e in track[k] if not inside(e)] + [e for e in new[k] if inside(e)]
        )
    track["string_lines"] = new["string_lines"]


def revise(score, files, tracks, rides, work, phrase=None):
    import copy, guitar_print, decay_control
    from ensemble_session import attenuation

    data = copy.deepcopy(score)
    plan = data["revision"]["plan"]
    if plan.get("join_model") or plan["playing"] != "phrase":
        raise ValueError("Use unprocessed phrase takes")
    if (
        not tracks
        or set(rides) - set(tracks)
        or any(not 1 <= j <= len(files) or files[j - 1].muted for j in tracks)
    ):
        raise ValueError("Select valid performed guitars")
    plan["join_model"] = True
    data["revision"]["join_model"] = "5.15"
    (lead,) = [
        u for u in data["tracks"] if u.get("string_lines") and not u.get("muted")
    ]
    if phrase is not None:
        shift_reply(lead, phrase)
    report = {}

    def parts():
        for j in tracks:
            t = data["tracks"][j - 1]
            if t["instrument"] not in ("lead", "clean") or t.get("join_db"):
                raise ValueError("Expected a fresh lead or clean guitar")
            if j in rides:
                t["join_db"] = attenuation(rides[j], data["duration"]).tolist()
            rec = []
            y = guitar_print.print_part(data, j, decay_report=rec)
            report[j] = (
                decay_control.summary(rec) if rec else dict(sweeps=len(t["strums"]))
            )
            yield j, y

    return data, report, parts()
