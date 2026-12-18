"""Continuous left hand, phrase accents and right-hand articulation for DI solos."""

from functools import lru_cache

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.signal import fftconvolve, firwin

import string_line as gl
from live_string import ease

S = 44100


def accent(st):
    return max(n.force + 14 * min(n.seconds, 1) for n in st.tones)


def schedule(line):
    # Keep bar references fixed. Approach the phrase apex, lean on it and
    # borrow the small delay back from the next interval, without drift.
    seq = line.strokes
    times = np.r_[0, np.cumsum([gl.duration(st) for st in seq])]
    peaks = np.array([accent(st) for st in seq])
    k = int(np.argmax(peaks))
    delta = np.zeros(len(times))
    for j in range(1, len(seq)):
        space = min(times[j] - times[j - 1], times[j + 1] - times[j])
        lean = 0.019 if j == k else -0.012 if j < k else 0.008
        delta[j] = np.clip(
            lean + 0.009 * np.tanh((peaks[j] - peaks[j - 1]) / 17),
            -0.14 * space,
            0.14 * space,
        )
    return times + delta, k


def contour(st, t, scale, apex, last, release_cents=None, *, expressive=False):
    # Use the prior, current and following finger action. No clocked LFO.
    root = st.tones[0]
    pitch = np.full_like(t, float(root.pitch))
    level = np.ones_like(t)
    start = 0.0
    for i, n in enumerate(st.tones):
        length = n.seconds * scale
        u = t - start
        if i:
            before = st.tones[i - 1]
            step = n.pitch - before.pitch
            span = before.seconds * scale
            if n.move in ("hammer", "pull"):
                transition = ease(
                    (u + 0.002) / (0.006 if n.move == "hammer" else 0.009)
                )
                pinch = 0.17 if n.move == "hammer" else 0.29
                level *= 1 - pinch * ease((u + 0.009) / 0.009) * np.exp(
                    -np.maximum(u, 0) / 0.036
                )
                atk = 0.105 if n.move == "hammer" else -0.048
                pitch += atk * transition * np.exp(-np.maximum(u, 0) / 0.042)
            elif n.move == "slide":
                width = min(0.57 * span, 0.72 * length, 0.054 + 0.022 * abs(step))
                shift = ease(u / width + 0.68)
                transition = shift - 0.70 * np.sin(2 * np.pi * abs(step) * shift) / (
                    2 * np.pi * abs(step)
                )
                level *= 1 - 0.25 * np.sin(shift * np.pi) ** 2
            else:
                # A short hold under pressure, fast travel, small overshoot
                # and slow correction. Releasing a bend has a different curve.
                width = min(
                    0.68 * span, 0.68 * length, 0.187 if n.move == "bend" else 0.144
                )
                z = np.clip(u / width + (0.48 if n.move == "bend" else 0.63), 0, 1)
                profile = (
                    [0, 0.018, 0.23, 0.78, 1.044, 1]
                    if n.move == "bend"
                    else [0, 0.08, 0.45, 0.85, 0.98, 1]
                )
                if expressive and n.move == "bend" and length >= 0.42:
                    # Let the pick settle. A short setup pushes into the beat;
                    # with more space we can lean in before the target.
                    lead = min(
                        0.54 * span, 0.05 + 0.075 * (not apex) + 0.038 * (1 - length)
                    )
                    settle = min(0.38 * length, 0.068 + 0.085 * length)
                    z = np.clip((u + lead) / (lead + settle), 0, 1)
                    push = np.clip((n.force - 72) / 32 + span - 0.25, 0.0, 1.0)
                    profile = [
                        0,
                        0.04 + 0.035 * push,
                        0.24 + 0.18 * push,
                        0.70 + 0.13 * push,
                        0.946 + 0.081 * push,
                        1.0,
                    ]
                transition = PchipInterpolator([0, 0.14, 0.36, 0.59, 0.81, 1], profile)(
                    z
                )
                level *= 1 + 0.11 * np.sin(np.pi * z) ** 2
            pitch += step * transition
            level *= 1 + ((n.force / before.force) ** 0.52 - 1) * ease(
                (u + 0.003) / 0.034
            )
        # Restrict the wrist movement to expressive notes. Keep the string
        # still while a new fret is engaged and let the depth grow unevenly.
        if (
            expressive
            and length >= 0.42
            and st.vibrato > 0
            and n.move in ("slide", "bend", "pick")
        ):
            # Decouple pitch center and vibrato width. Let pressure relax before
            # changing fret. A slide arrives later than a stationary finger.
            bent = n.move == "bend"
            delay = min(0.49 * length, (0.235 if bent else 0.14) + 0.06 * (not apex))
            x = np.maximum(0.0, u - delay)
            env = ease(x / min(0.18, length * 0.26)) * (
                1 - ease((u - length + 0.12) / 0.12)
            )
            cycles = (
                x * (3.8 + 0.018 * (n.force - 60) + 0.09 * st.string) + 0.65 * x * x
            )
            wave = -np.cos(2 * np.pi * cycles + 0.23 * np.sin(12 * x))
            width = st.vibrato * (0.51 if bent else 0.34 if n.move == "slide" else 0.42)
            center = (0.12 if bent else 0.31) - 0.27 * ease(x / (0.55 * length))
            pitch += width * env * (center + wave * (0.86 + 0.14 * np.sin(7 * x)))
            level *= 1 + 0.055 * env * wave - 0.095 * ease(x / length)
        elif length > 0.36 and st.vibrato > 0 and n.move not in ("slide", "return"):
            age = max(0.145, length * (0.28 if apex else 0.44))
            active = ease((u - age) / min(0.24, 0.35 * length)) * (
                1 - ease((u - length + 0.061) / 0.078)
            )
            depth = (1.39 if apex else 0.97 if last else 0.59) * st.vibrato
            x = np.maximum(u - age, 0)
            phase = (
                (4.17 + 0.022 * (n.force - 64)) * x
                + 0.46 * x * x
                + 0.079 * np.sin(9 * x)
            )
            wobble = (0.47 - 0.53 * np.cos(2 * np.pi * phase)) * (
                0.83 + 0.17 * np.sin(x * 10.2)
            )
            pitch += depth * active * wobble
            level *= 1 + 0.10 * active * wobble
        start += length
    # Small pressure drift and a muted departure at the phrase end.
    pitch += 0.054 * np.exp(-t / 0.046)
    if last and st.tones[-1].seconds > 0.29:
        end = ease((t - start + 0.062) / 0.14)
        # Plain releases lose energy, not a fixed fraction of a semitone.
        # Leave pitch motion to the recorded tail or an explicit bend/slide.
        default = 45 if st.tones[-1].force < 68 else 19
        drop = default if release_cents is None else release_cents
        pitch -= 0.01 * drop * end
        level *= 1 - 0.52 * end
    return pitch, level


def revoice(g, y, pitch, a, n, k):
    # On a new fret, merge a NEW sustaining resonance without another pick.
    # Phase-align on the first few cycles after the contact. Search only
    # the sustain, never the hard transient. Keep the old string under it.
    count = len(y) - a
    if count < 2000:
        return
    period = round(S / (440 * 2 ** ((n.pitch - 69) / 12)))
    width = min(4 * period, count - 900)
    off = pitch[a:] - n.pitch
    ref = g.pick(n.pitch, np.r_[np.zeros(4200 + 2 * period), off], n.force, k + 1)
    # Compare the stable target in the actual incoming DI, after the fret clicks.
    start = round(0.016 * S)
    template = y[a + start : a + start + width]
    ref0 = ref[4200 + start : 4200 + start + width + 2 * period]
    corr = np.correlate(ref0, template, mode="valid")
    lag = int(
        np.argmax(
            corr / np.sqrt(np.convolve(ref0 * ref0, np.ones(width), "valid") + 1e-8)
        )
    )
    # Restore offset alignment after lag search, allowing future bends to remain on time.
    prefix = 4200 + lag
    new = g.pick(n.pitch, np.r_[np.zeros(prefix), off], n.force, k + 1)[prefix:]
    before = np.sqrt(np.mean(template**2))
    after = np.sqrt(np.mean(new[start : start + width] ** 2))
    volume = np.clip(0.55 * before + 0.45 * (n.force / 90), 0.27, 0.98)
    wet = 0.76 * ease((np.arange(count) / S - 0.005) / 0.029)
    y[a:] += wet * (new * volume / max(1e-4, after) - y[a:])


def left_contact(g, y, pitch, a, n, k, st, linked):
    """The right hand owns the pickup layer. A fret change retains string age.

    Keep the legacy fast gesture continuously below 180 ms. For a sustained
    string the original read pointer already traverses the new pitch, so no
    second sample is needed at nearby positions. A wider shift can contribute
    a little phase-matched colour, with a ceiling on added energy.
    """
    if not linked or a <= round(0.18 * S):
        return revoice(g, y, pitch, a, n, k)
    root = st.tones[0]
    age = ease((a / S - 0.18) / 0.22)
    distance = ease((abs(n.pitch - root.pitch) - 3) / 4)
    weight = (1 - age) + age * (0.22 * distance)
    if weight < 1e-6 or len(y) - a < 2000:
        return
    before = y[a:].copy()
    target = n.model_copy(update={"force": root.force})
    revoice(g, y, pitch, a, target, k)
    stop = min(len(before), round(S * min(n.seconds, 0.14)))
    rms = lambda x: np.sqrt(np.mean(x[:stop] ** 2) + 1e-12)
    limit = min(1.0, 1.18 * rms(before) / rms(y[a:]))
    blend = ease(np.arange(len(before)) / (S * 0.032))
    y[a:] = before + weight * (y[a:] * (1 + (limit - 1) * blend) - before)


def body(
    g,
    line,
    seen,
    legacy=False,
    release_cents=None,
    join_model=False,
    linked=False,
    *,
    expressive=False,
):
    slots, peak = schedule(line)
    if slots[-1] > 18:
        raise ValueError("Separate phrases exceeding 18 s")
    seq = line.strokes
    raw = np.zeros(round((slots[-1] + line.tail + 0.034) * S))
    gain = np.ones_like(raw)
    for i, (st, k) in enumerate(zip(seq, g.alternates(seq, seen, legacy=legacy))):
        gl.validate(st)
        nxt = seq[i + 1] if i + 1 < len(seq) else None
        last = nxt is None
        prev = seq[i - 1] if i else None
        dur = slots[i + 1] - slots[i]
        scale = dur / gl.duration(st)
        tail = line.tail if last else (0.036 if nxt.string == st.string else 0.075)
        t = np.arange(round((dur + tail) * S)) / S
        pitch, level = contour(
            st, t, scale, peak == i, last, release_cents, expressive=expressive
        )
        root = st.tones[0]
        y = g.pick(root.pitch, pitch - root.pitch, root.force, k)
        y *= level * (root.force / 82) ** 1.24
        u = 0
        for j, n in enumerate(st.tones):
            if n.move in ("hammer", "pull"):
                a = round(u * S)
                left_contact(g, y, pitch, a, n, k, st, linked)
                dt = t[: min(round(0.080 * S), len(t) - a)]
                hit = g.live.source("finger", n.pitch, dt * 0, n.force)
                y[a : a + len(dt)] += (
                    0.27
                    * g.fingering(st, j)
                    * g.fx.filt(hit, 1250, "highpass")
                    * np.exp(-dt / 0.020)
                    * ease(dt / 0.001)
                )
            elif (
                join_model
                and n.move == "slide"
                and n.seconds * scale > 0.18
                and abs(n.pitch - st.tones[j - 1].pitch) >= 4
            ):
                # The new fret no longer has the old formants after a wide position change.
                left_contact(g, y, pitch, round((u + 0.060) * S), n, k, st, linked)
            u += n.seconds * scale
        y *= ease(t / 0.0013)
        # Release with reduced treble before the finger leaves the string.
        if last:
            gap = min(0.085, dur * 0.15)
            depth = 0.51
        else:
            gap, depth, _ = g.damping(st, nxt)
            # A melodic accent does not necessarily require a break.
            # On a new string, allow the old string to ring under the pick.
            if nxt.string == st.string:
                gap = min(gap, 0.018)
                depth = max(depth, 0.92)
            else:
                gap = min(0.026, gap)
                jump = abs(nxt.tones[0].pitch - st.tones[-1].pitch)
                depth = min(depth, 0.46 + 0.23 * ease((jump - 2) / 5))
                if i + 1 == peak:
                    depth = min(0.75, depth + 0.06)
        mute = ease((t - dur + gap) / max(0.008, gap))
        y -= 0.76 * g.fx.filt(y, 1450, "highpass") * mute
        y *= (1 - depth * mute) * (1 - ease((t - dur) / tail)) ** 1.65
        v = round(slots[i] * S)
        if prev and prev.string != st.string:
            noise, _ = g.lead.take(
                "lift-" + str(g.lead.closest("lift", prev.tones[-1].pitch))
            )
            m = min(v, len(noise), round(0.056 * S))
            raw[v - m : v] += 0.129 * noise[:m] * np.sin(np.linspace(0, np.pi, m)) ** 2
        raw[v : v + len(y)] += y
        # The amplifier compresses the attack. Ride the melodic line after it.
        amp = (1.09 if i == peak else 0.86 if last else 0.91) * (
            root.force / 78
        ) ** 0.34
        slope = min(0.08, dur * 0.31)
        gain[v : v + len(y)] = (
            amp
            * (1 - 0.26 * ease((t - slope) / 0.53))
            * (1 - 0.22 * ease((t - dur + 0.08) / 0.13))
        )
    return raw, g.fx.filt(gain - 1, 19, order=1) + 1


@lru_cache(1)
def network(path):
    import onnxruntime as ort

    cfg = ort.SessionOptions()
    cfg.intra_op_num_threads = cfg.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), cfg, providers=["CPUExecutionProvider"])


def amplify(g, x, drive, model):
    data = np.r_[np.zeros(3000), g.fx.filt(x, 80, "highpass") * 0.069 * drive].astype(
        "f"
    )[:, None, None]
    z = network(model).run(None, {"x": data})[0][3000:, 0, 0]
    return g.fx.filt(z, 82, "highpass")


# Split into time-aligned bands. Keep the original string phase and bending.
_PICK_LOW = firwin(129, 1360, fs=S)


def _level_db(x):
    return 10 * np.log10(1e-14 + np.mean(np.square(x, dtype=float)))


def _fall_rate(x, horizon):
    # Median of overlapping short windows avoids tracking tremolo and beating.
    times = np.linspace(0.031, horizon - 0.055, 9)
    p = np.array([_level_db(x[round(t * S) : round((t + 0.055) * S)]) for t in times])
    return (np.median(p[:3]) - np.median(p[-3:])) / max(0.06, times[-2] - times[1])


def dry_fall(di):
    """Use the trajectory of the actual selected dry sample, never a fixed MIDI slope."""
    from resonance import next_window, tail_guard

    n = round(0.064 * S)
    rates = []
    # Stay beyond the transient and away from the damper. Validate against
    # already available dry audio before guiding downstream compression.
    blocks = [
        _level_db(di[i : i + n]) for i in range(round(0.076 * S), len(di) - n + 1, n)
    ]
    if len(blocks) < 5 or tail_guard(blocks) != "steady":
        return None
    for i in range(len(blocks) - 3):
        levels = blocks[i : i + 4]
        pred = next_window(levels[:3])["next_db"]
        if pred is None or abs(levels[3] - pred) > 0.6:
            return None
        rates.append((levels[2] - pred) / 0.064)
    return float(np.median(rates)) if len(rates) >= 2 else None


def pick_decay(x, line, amount, *, dry=None):
    """Post-cabinet decay before the room. One clock per pick, in seconds."""
    if not 0 <= amount <= 1.6:
        raise ValueError("Pick decay must be in [0,1.6]")
    if amount == 0:
        return x
    slots, _ = schedule(line)
    if len(x) < round(slots[-1] * S):
        raise ValueError("Incomplete phrase")
    delta = np.zeros((2, len(x)))
    low = fftconvolve(x, _PICK_LOW, mode="same")
    bright = x - low
    for j, st in enumerate(line.strokes):
        dur = slots[j + 1] - slots[j]
        # Never count final muting as an intrinsic decay. Likewise a left-hand
        # re-excitation is not a new right-hand attack.
        span = min(dur - 0.086, 0.78)
        a = round(slots[j] * S)
        b = round(slots[j + 1] * S) if j + 1 < len(line.strokes) else len(x)
        end = a + round(span * S)
        t = np.arange(b - a) / S
        force = st.tones[0].force
        strong = ease((force - 48) / 55)
        sustain = any(n.move == "bend" for n in st.tones)
        # Long bends and upper-register melody should keep singing.
        # Musical targets in dB/s. These are tunable preferences, not physical constants.
        rate = 11.5 - 1.8 * strong - 1.45 * sustain
        if (
            dry is not None
            and span > 0.40
            and len(st.tones) == 1
            and st.tones[0].move == "pick"
        ):
            local = dry_fall(dry[a:end])
            if local is not None:
                # A compressed amp should retain its character. Blend, never
                # chase individual fluctuations or cancel a performed mute.
                rate += float(np.clip(0.42 * (local - rate), -2.4, 2.4))
        extra = 8.0 + 2.6 * strong
        obs, hi = 6.0, 8.0
        if span > 0.24:
            conf = ease((span - 0.24) / 0.27)
            obs += conf * (np.clip(_fall_rate(x[a:end], span), 0, 16) - obs)
            hi += conf * (np.clip(_fall_rate(bright[a:end], span), 0, 28) - hi)
        # Use remaining headroom for decay. Never amplify a quiet tail.
        loss = np.clip(rate - obs, 0, 7.6)
        tilt = np.clip(rate + extra - hi - loss, 0, 11.5)
        # The pick flash is short. The remaining body settles more gradually.
        age = np.maximum(0, t - 0.043)
        base = 0.90 * (1 - np.exp(-age / 0.107)) + loss * 0.89 * (
            1 - np.exp(-age / 0.83)
        )
        treble = 1.25 * (1 - np.exp(-age / 0.068)) + tilt * 0.83 * (
            1 - np.exp(-age / 0.66)
        )
        # Relieve part of the damping when a finger puts energy back into
        # the string. Bends and slides keep the elapsed age of the stroke.
        start = 0
        for n in st.tones:
            if n.move in ("hammer", "pull"):
                dt = np.maximum(0, t - start)
                contact = ease(dt / 0.021) * np.exp(-dt / 0.20)
                base *= 1 - (0.52 if n.move == "hammer" else 0.32) * contact
                treble *= 1 - 0.51 * contact
            start += n.seconds * dur / gl.duration(st)
        # Preserve quicker natural decays. No attack boost on already dark notes.
        guard = 1 - 0.87 * ease((obs - 9.4) / 4.3)
        base *= guard
        treble *= (0.42 + 0.58 * guard) * (1 - 0.75 * ease((hi - 14) / 8))
        delta[0, a:b] = base
        delta[1, a:b] = treble
    # Smoothly reopen only at pick time, not on the previous note.
    for point in slots[1:-1]:
        i = round(point * S)
        m = round(0.006 * S)
        delta[:, i : i + m] = delta[:, i - 1 : i] * (1 - ease(np.arange(m) / m))
    db = delta * amount
    return 10 ** (-db[0] / 20) * (x + bright * (10 ** (-db[1] / 20) - 1))


def phrase(
    g,
    line,
    drive,
    cabinet,
    seen,
    model,
    pick_decay_strength=1.18,
    legacy=False,
    release_cents=None,
    follow_dry=False,
    verify_decay=False,
    decay_report=None,
    join_model=False,
    linked=False,
):
    raw, gain = body(
        g, line, seen, legacy, release_cents, join_model and not legacy, linked
    )
    z = amplify(g, raw, drive, model) if model else g.colour(raw, drive)
    z *= gain
    z[-600:] *= ease(np.linspace(1, 0, 600))
    if cabinet == "studio":
        z = g.load_speaker(z)
    z = pick_decay(z, line, pick_decay_strength, dry=raw if follow_dry else None)
    if join_model and not legacy:
        import guitar_join

        z = guitar_join.repicks(z, line, schedule(line)[0], raw)
    if verify_decay and pick_decay_strength > 0:
        import decay_control

        z = decay_control.verify_line(raw, z, line, schedule(line)[0], S, decay_report)
    length = round(sum(gl.duration(st) for st in line.strokes) * S)
    return z * 10 ** ((line.level_db - g.pc.db(z[:length])) / 20)
