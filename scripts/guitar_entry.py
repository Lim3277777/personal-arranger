"""An optional monophonic pedal response. Keep the picked melody on its owner."""

import itertools
from copy import deepcopy

import decay_control
import guitar_take as gt
import numpy as np
import phrase_core as pc
import reaper_media as rm
import soundfile as sf
from reaper_media import S
from scipy import signal


def _c_power(x):
    # Digital C approximation, relative levels only. Not a perceptual threshold.
    f, h = 2 * np.pi * np.array([20.598997, 12194.217])
    z, p, k = signal.bilinear_zpk([0, 0], [-f, -f, -h, -h], h * h, S)
    y = signal.sosfilt(signal.zpk2sos(z, p, k), x, axis=0)
    return np.column_stack((y, y.mean(axis=1)))


def _mean(x, step):
    # 400 ms running power for both channels and mono.
    n = round(0.4 * S)
    s = np.cumsum(np.pad(x, ((1, 0), (0, 0))), axis=0)
    return (s[n::step] - s[:-n:step]) / n


def _fit(bed, line, limit=0.45):
    """One gain for the phrase. Solve both bounds with real phase, avoid pumping."""
    b, y = _c_power(bed), _c_power(line)
    m, u, q = (_mean(x, round(0.005 * S)) for x in (b * b, y * y, b * y))
    ok = (u > 1e-13) & (m > 1e-9)
    if not ok.any():
        raise ValueError("No audible backing to fit")
    m, u, q = m[ok], u[ok], q[ok]
    hi, lo = 10 ** (limit / 10) - 1, 1 - 10 ** (-limit / 10)
    gain = np.min((np.sqrt(q * q + hi * m * u) - q) / u)
    cancel = (q < 0) & (q * q >= lo * m * u)
    if cancel.any():
        m, u, q = m[cancel], u[cancel], q[cancel]
        gain = min(gain, np.min((-q - np.sqrt(q * q - lo * m * u)) / u))
    if not 0 < gain < 1 or pc.db(line * gain) < pc.db(bed) - 32:
        raise ValueError(
            "Too quiet or unstable. Reconsider the phrase instead of hiding it."
        )
    return float(gain)


def change(bed, line):
    b = _c_power(bed)
    m = _mean(b * b, 1)
    p = _mean((b + _c_power(line)) ** 2, 1)
    active = m > 1.0e-9
    if not active.any():
        raise ValueError("Silent accompaniment")
    delta = 10 * np.log10(np.maximum(1e-15, p[active]) / m[active])
    return round(float(np.max(abs(delta))), 4)


def _dupes(lead, notes):
    for n in notes:
        peers = [v for v in lead if v[2] == n[2] and abs(v[0] - n[0]) <= 0.20]
        if peers:
            yield n, min(peers, key=lambda v: abs(v[0] - n[0]))


def _proposal(t, lead, start, end):
    old = [n for n in t["notes"] if start <= n[0] < end]
    if (
        not 4 <= len(old) <= 12
        or any(len(n) < 5 for n in old)
        or old[0][4] != "swell"
        or old[-1][4] != "swell"
    ):
        raise ValueError("Need an isolated clean line between two swells")
    first, last = deepcopy(old[0]), deepcopy(old[-1])
    if (
        first[0] - start < 0.4
        or end - sum(last[:2]) < 2.35
        or any(abs(sum(n[:2]) - m[0]) > 0.06 for n, m in itertools.pairwise(old))
        or any(n[4] != "clean" for n in old[1:-1])
        or len(list(_dupes(lead, old[1:-1]))) != len(old) - 2
        or any(n[0] < start and sum(n[:2]) + 2.0 > start for n in t["notes"])
    ):
        raise ValueError(
            "Preserve rests, harmonies and releases. Use a complete doubled phrase with room for tails."
        )
    # Keep the harmony notes. A late pedal opens behind the owner's last note.
    finish = sum(last[:2])
    partner = next(_dupes(lead, [last]), None)
    if partner:
        last[0] = max(last[0], partner[1][0] + 0.015)
    first[1] = round(last[0] - first[0] - 0.14, 6)
    last[1] = round(finish - last[0], 6)
    if not all(
        1 <= n[1] <= 3.1 and 38 <= n[2] <= 88 and 1 <= n[3] <= 127
        for n in (first, last)
    ):
        raise ValueError("Use sustained chord notes in the recorded range")
    return old, [first, last]


def _pedal(n):
    # Pedal changes the attack only. The recording supplies the decay.
    return min(0.6, 0.30 + n[1] * 0.16)


def controls(notes):
    for n in notes:
        a, d = n[:2]
        for t in np.linspace(0, 1, 17):
            yield [float(a + t * _pedal(n)), 11, round(127 * float(gt.live.ease(t)))]
        # MIDI note-off marks the release. Reset to neutral for the next phrase.
        yield [a + d, 11, 127]


def _drift(dry, wet):
    """Spread of relative gain in overlapping 64 ms windows. Exclude silence."""
    n = round(0.064 * S)

    def power(x):
        total = np.cumsum(np.r_[0.0, x.astype(float) ** 2])
        return np.maximum(1.0e-15, (total[n:] - total[:-n]) / n)

    x, y = power(dry), power(wet)
    active = x > max(x.max() * 1.0e-7, 1.0e-10)
    if not active.any():
        raise ValueError("No clean guitar body")
    return float(np.ptp(10 * np.log10(x[active] / y[active])))


def clean_phrase(dry):
    """Choose one chain per phrase. Never ride the level of individual samples."""
    standard = [gt.colour(y, 0.35, True) for y in dry]

    # Local engineering tolerance. Keep recorded body if stacked high-passes
    # change the balance between early and late harmonics.
    def stable(x, y):
        ref = decay_control.measure(
            decay_control.levels(x, S), decay_control.levels(y, S)
        )
        return _drift(x, y) <= 0.5 and (not ref["reference"]["valid"] or ref["inside"])

    if all(stable(x, y) for x, y in zip(dry, standard, strict=True)):
        return standard, "clean"
    # Direct-compatible roll-off keeps the harmonics in high-register attacks.
    return [gt.fx.filt(x, 12000, order=2) for x in dry], "gentle"


def play(notes, a, b):
    unit = np.zeros((b - a, 2), "f")
    dry = []
    for n in notes:
        at, d, p, v = n[:4]
        if not 1 <= d <= 3.1 or not a <= round(at * S) < b - round((d + 1.94) * S):
            raise ValueError("Expected the full swell and its decay")
        dry.append(gt.clean_pick("soft", p, np.zeros(round((d + 0.27) * S)), v, 1))
    tones, _ = clean_phrase(dry)
    for n, y in zip(notes, tones, strict=True):
        at, d, p, v = n[:4]
        t = np.arange(len(y)) / S
        y *= gt.live.ease(t / _pedal(n)) * (1 - gt.live.ease((t - d + 0.04) / 0.30))
        gt.fx.put(unit, at - a / S, y, (v / 65) ** 1.45, 0.28)
    return gt.room(unit, 0.13, 0.0)


def _replace(values, start, end, new):
    return sorted(
        [v for v in values if not start <= v[0] < end] + new, key=lambda v: v[0]
    )


def preview(score, files, request):
    j, k = request.support, request.foreground
    start, end = request.start, request.end
    a, b = pc.span(score, start, end, 12)
    tr = pc.part(score, j)
    leader = pc.part(score, k)
    plan = score.get("revision", {}).get("plan", {})
    solo = plan.get("solo", [])
    cc = tr.get("cc", [])

    def state(index, at, default):
        return next(
            (val for time, key, val in reversed(cc) if time < at and key == index),
            default,
        )

    if (
        j == k
        or not leader.get("notes")
        or state(11, start, 127) != 127
        or state(68, start, 0) != 0
        or state(68, end, 0) != 0
        or plan.get("engine") not in ("guitar_take 5.11", "guitar_take 5.13")
        or files[j - 1].muted
        or files[k - 1].muted
        or tr.get("instrument") != "clean"
        or tr.get("entry")
        or not tr.get("strums")
        or len(solo) != 2
        or (start < solo[1] + 2 and end > solo[0])
        or any(start <= v[0] < end and v[1] != 68 for v in tr.get("cc", []))
    ):
        raise ValueError(
            "Use a scored foreground and one clean support outside the solo, with neutral controller state and no prior insert"
        )
    for key in ("join_db", "ensemble_db", "printed_rides"):
        move = tr.get(key)
        if move and move[0][0] < end and move[-1][0] > start:
            p = np.array(move)
            if np.max(abs(np.interp(np.arange(a, b) / S, *p.T))) > 1e-6:
                raise ValueError("Resolve existing rides before changing the entrance")
    old, notes = _proposal(tr, leader["notes"], start, end)
    orig = rm.read(files[j - 1], a, b)
    if max(abs(orig[: S // 10]).max(), abs(orig[-S // 10 :]).max()) > 1e-6:
        raise ValueError("The passage touches other audio")
    bed = pc.mix(files, a, b, [i for i in range(1, len(files) + 1) if i != j])
    x = play(notes, a, b)
    gain = _fit(bed, x)
    y = x * gain
    delta = change(bed, y)
    before = change(bed, orig)
    if delta > 0.5 or delta >= before:
        raise ValueError("No clear benefit. Compare a rest or retain the original")
    part = deepcopy(tr)
    part["entry"] = {
        "start": start,
        "end": end,
        "foreground": k,
        "source": old,
        "gain": gain,
    }
    part["notes"] = _replace(tr["notes"], start, end, notes)
    part["cc"] = _replace(tr.get("cc", []), start, end, list(controls(notes)))
    report = {
        "track": j,
        "foreground": k,
        "span": [start, end],
        "notes": [n[:4] for n in notes],
        "max_change_db_400ms": {"before": before, "after": delta},
        "note": "相对撤下此轨的伴奏，左右声道和单声道的近似 C 计权最大变化。仅作工程对照。",
    }
    return part, y, report


def prepare_render(part):
    """Reserve original pick order and track-wide normalisation outside a local insert."""
    edit = part["entry"]
    start, end = edit["start"], edit["end"]
    a, b = round(start * S), round(end * S)
    notes = [v for v in part["notes"] if start <= v[0] < end]
    if not 0 < b - a <= 12 * S or a < 0 or len(notes) != 2 or not 0 < edit["gain"] < 1:
        raise ValueError("Invalid pedal entrance")
    local = play(notes, a, b) * edit["gain"]
    return dict(part, notes=_replace(part["notes"], start, end, edit["source"])), (
        a,
        b,
        local,
    )


def revise(score, files, request):
    import guitar_print

    j = request.support
    new = deepcopy(score)
    new["tracks"][j - 1], line, report = preview(score, files, request)
    a, b = pc.span(score, request.start, request.end, 12)
    source = files[j - 1]
    if (
        not source.offset <= a < b <= source.offset + source.frames
        or sf.info(source).subtype != "PCM_24"
    ):
        raise ValueError("Expected a saved 24-bit clean guitar print")
    original = guitar_print.print_part(score, j)
    if np.max(abs(rm.read(source, 0, None) - original)) > 2e-5:
        raise ValueError("Source no longer matches the saved performance")
    return new, report, [(j, line)]


def write_insert(source, path, line, request):
    """Write the requested samples only. Keep fader, tails and 24-bit PCM elsewhere exact."""
    offset = round(request.start * S) - source.offset
    size = round(request.end * S) - round(request.start * S)
    if not source.gain > 0 or line.shape != (size, 2) or not np.isfinite(line).all():
        raise ValueError("Invalid audio patch")
    pcm = np.rint(line.astype(np.float64) / source.gain * 2**23)
    if np.max(abs(pcm)) >= 2**23:
        raise ValueError("Insufficient headroom")
    raw, rate = sf.read(source, dtype="int32")
    raw[offset : offset + size] = pcm.astype("int32") * 256
    sf.write(path, raw, rate, subtype="PCM_24")


def check(score, src, new, dst, request, report):
    """Reject changes to any other part before publishing the branch."""
    import reaper_export as rp

    import lead_arc

    solo = isinstance(request, lead_arc.Solo)
    j = request.support
    a, b = pc.span(score, request.start, request.end, 90 if solo else 12)
    for i, (f, h) in enumerate(zip(src, dst, strict=True), 1):
        if (f.offset, f.frames, f.gain, f.muted) != (
            h.offset,
            h.frames,
            h.gain,
            h.muted,
        ):
            raise ValueError("Routing or timing changed")
        if i != j and (pc.part(score, i) != pc.part(new, i) or not rp.same_bytes(f, h)):
            raise ValueError(f"Unexpected change on part {i}")
    old, now = pc.part(score, j), pc.part(new, j)
    frozen = (set(old) | set(now)) - (
        lead_arc.EDITABLE if solo else {"entry", "cc", "notes"}
    )
    if any(old.get(k) != now.get(k) for k in frozen):
        raise ValueError("Unexpected part edits")
    for k in lead_arc.EVENTS if solo else ("notes", "cc"):

        def outside(t, k=k):
            return [v for v in t.get(k, []) if not request.start <= v[0] < request.end]

        if outside(old) != outside(now):
            raise ValueError("MIDI changed outside insert")
    f, h = src[j - 1], dst[j - 1]
    for lo, hi in ((0, a - f.offset), (b - f.offset, f.frames)):
        if hi > lo and not np.array_equal(
            sf.read(f, start=lo, stop=hi, dtype="int32")[0],
            sf.read(h, start=lo, stop=hi, dtype="int32")[0],
        ):
            raise ValueError("PCM outside insert changed")
    left, right, x = lead_arc.prepare_render(now) if solo else prepare_render(now)[1]
    y = rm.read(h, a, b)
    if (left, right) != (a, b) or np.max(abs(x - y)) > 1e-6:
        raise ValueError("New phrase did not reproduce")
    if solo:
        report.update(unchanged_parts=len(dst) - 1, unchanged_outside=True)
        return
    bed = pc.mix(dst, a, b, [i for i in range(1, len(dst) + 1) if i != j])
    actual = change(bed, y)
    if actual > 0.5:
        raise ValueError("Printed backing changed too much")
    report.update(
        printed_change_db=actual, unchanged_parts=len(dst) - 1, unchanged_outside=True
    )
