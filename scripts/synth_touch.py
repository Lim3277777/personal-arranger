"""Legato articulation for ribbon synths and a tempo-synced, ungated harmonic bed."""

import numpy as np
from scipy.interpolate import PchipInterpolator
import sound as fx

S = fx.s


def ease(x):
    a = np.clip(x, 0, 1)
    return a * a * (3 - 2 * a)


def shape(score, index, start, end, colour):
    import ondes

    if (
        not 1 <= index <= len(score["tracks"])
        or not 0 <= start < end <= score["duration"]
        or colour not in ("reed", "air")
    ):
        raise ValueError("Check part, phrase range and colour")
    tr = score["tracks"][index - 1]
    if "audio" in tr or tr.get("muted"):
        raise ValueError("Choose an audible synth part")
    glass = tr.get("voice_design", {}).get("tone") == "glass"
    if not glass and tr.get("instrument") != "ondes":
        raise ValueError("Select a ribbon solo or monophonic glass part")
    if glass:
        if any(a < start or a + d > end + 1e-6 for a, d, *_ in tr["notes"]):
            raise ValueError("Convert a whole glass part at once")
        import sound_scene

        notes = []
        for line in sound_scene.breaths(tr["notes"]):
            for i, (a, d, k, v, *_) in enumerate(line):
                notes.append(
                    [a, round(line[i + 1][0] - a, 7) if i + 1 < len(line) else d, k, v]
                )
        tr.update(instrument="ondes", notes=notes, room=0)
        tr.pop("voice_design")
    counts = dict(phrases=0, crossfades=0, steps=0)
    for ns in ondes.phrases(tr):
        a = ns[0][0]
        b = sum(ns[-1][:2])
        if a >= end or b <= start + 1e-6:
            continue
        if a < start or b > end + 1e-6 or b - a > 32:
            raise ValueError("Select complete phrases, up to 32 seconds each")
        counts["phrases"] += 1
        for l, r in zip(ns, ns[1:]):
            counts["crossfades" if abs(l[2] - r[2]) > 2 else "steps"] += 1
    if not counts["phrases"]:
        raise ValueError("No synth phrases in window")
    windows = []
    for w in tr.get("synth_touch", []):
        if start >= w["end"] or end <= w["start"]:
            windows.append(w)
        else:
            if w["start"] < start:
                windows.append(dict(w, end=start))
            if w["end"] > end:
                windows.append(dict(w, start=end))
    windows.append(dict(start=start, end=end, colour=colour))
    tr["synth_touch"] = sorted(windows, key=lambda w: w["start"])
    ondes.controls(tr)
    score.get("finish_pass", {}).pop("checks", None)
    return counts


def mode(track, ns):
    for w in track.get("synth_touch", []):
        if w["start"] <= ns[0][0] < w["end"]:
            return w["colour"]


def motion(ns, rate, colour, render=False):
    # One pressure arc per breath. The phase of the vibrato moves independently of key changes.
    a = ns[0][0]
    end = sum(ns[-1][:2])
    d = end - a
    if not 0 < d <= 32:
        raise ValueError("Unsupported phrase duration")
    t = np.arange(round(a * rate), round(end * rate)) / rate
    u = t - a
    air = colour == "air"
    beats = [b + min(0.42, 0.47 * dur) for b, dur, *_ in ns]
    force = np.array([n[3] / 118 for n in ns]) ** 1.12
    amp = PchipInterpolator(
        [a, *beats, end], [force[0] * 0.39, *force, force[-1] * 0.15]
    )(np.clip(t, a, end))
    amp *= ease(u / min(0.23 if air else 0.128, ns[0][1] * 0.67)) * ease(
        (end - t) / min(0.51, ns[-1][1] * 0.78)
    )
    arc = np.sin(np.pi * u / d)
    amp *= 0.86 + 0.16 * arc + 0.027 * np.sin(5.7 * t + 0.9) + 0.016 * np.sin(9.33 * t)
    vib = 2 * np.pi * (4.56 * u + 0.107 * np.sin(3.66 * t) + 0.063 * np.sin(6.42 * t))
    bend = 0.026 * np.sin(3.31 * t) + 0.012 * np.sin(9.41 * t)
    bend -= 0.085 * (1 - ease(u / 0.13)) + 0.08 * ease((t - end + 0.29) / 0.29)
    bend += ease(u / 0.39) * (0.022 + 0.04 * amp) * np.sin(vib)
    tone = np.full_like(u, ns[0][2])
    jumps = []
    for l, r in zip(ns, ns[1:]):
        delta = r[2] - l[2]
        b = r[0]
        if abs(delta) > 2:
            # Change register by overlapping two resonances, never sweeping through intervening pitches.
            w = min(0.084 if air else 0.064, 0.34 * l[1], 0.34 * r[1])
            jumps.append((b, w, delta))
            tone[t >= b] += delta
        else:
            w = min(0.019 + 0.009 * abs(delta), 0.26 * l[1], 0.27 * r[1])
            tone += delta * ease((t - b) / w + 0.64)
    pitch = tone + bend
    if not render:
        return t, pitch, amp
    # Separate oscillators only on leaps. Cumulative phase stays intact on steps.
    stereo = np.zeros((len(t), 2))
    limits = [(a, 0, 0), *jumps, (end, 0, 0)]
    for (lo, w0, k0), (hi, w1, k1) in zip(limits, limits[1:]):
        sl = slice(*np.searchsorted(t, [lo - w0, hi + w1]))
        tt = t[sl]
        p = pitch[sl].copy()
        p[tt < lo] += k0
        p[tt >= hi] -= k1
        gain = amp[sl].copy()
        if w0:
            gain *= np.sin(np.pi / 2 * ease((tt - lo + w0) / (2 * w0)))
        if w1:
            gain *= np.cos(np.pi / 2 * ease((tt - hi + w1) / (2 * w1)))
        hz = 440 * np.exp2((p - 69) / 12)
        ph = np.cumsum(hz) * (2 * np.pi / rate)
        bright = amp[sl] * (0.72 + 0.28 * arc[sl])
        # A moving spectral centre, with the fundamental shared by both channels.
        sig = np.sin(ph + 0.12 * bright * np.sin(2 * ph))
        for h, g in enumerate(
            (0.19, 0.11, 0.055, 0.027)
            if air
            else (0.32, 0.25, 0.114, 0.082, 0.046, 0.023),
            2,
        ):
            form = 0.49 + 0.61 * np.exp(-(((h * hz - 900 - 620 * bright) / 570) ** 2))
            sig += g * form * (0.19 + bright) * np.sin(h * ph + 0.27 * h)
        for ch, side in enumerate((-1, 1)):
            det = np.cumsum(hz * (0.00087 + 0.00047 * np.sin(2.8 * tt + ch))) * (
                2 * np.pi / rate
            )
            sideband = np.sin(ph + side * det + 0.2 * side)
            stereo[sl, ch] = stereo[sl, ch] + gain * (440 / hz) ** 0.27 * (
                sig + (0.21 if air else 0.13) * sideband
            )
    return fx.filt(stereo, 3700 if air else 4650, order=3)


def drift(x, tr):
    """Change brightness on the shared beat while keeping the body of each chord open."""
    bpm = tr["voice_design"]["tempo"]
    if not 5 < bpm <= 480:
        raise ValueError("Check pulse tempo")
    for a, d, k, v, *_ in tr["notes"]:
        if not (
            0 <= a
            and 0.07 <= d <= 24
            and a + d <= len(x) / S + 1e-5
            and 28 <= k <= 98
            and 1 <= v <= 127
        ):
            raise ValueError("Check drift notes")
        u = np.arange(round(d * S)) / S
        t = u + a
        env = fx.gate(u, min(0.64, 0.38 * d), min(0.94, 0.49 * d))
        pulse = 0.5 + 0.5 * np.cos(
            2 * np.pi * t * bpm / 60 + 1.3 + 0.31 * np.sin(2.67 * t)
        )
        bright = 0.12 + 0.88 * pulse**2
        ph = 2 * np.pi * 440 * 2 ** ((k - 69) / 12) * u
        stereo = []
        for side in (-1, 1):
            z = ph * (1 + side * 0.0017) + 0.12 * np.sin(t * 4.21 + side)
            y = 0.72 * np.sin(ph) + 0.28 * np.sin(z)
            for h in range(2, 9):
                y += np.sin(h * z + 0.19 * h) * bright ** (0.4 + h / 6) / h**1.21
            stereo.append(env * (0.81 + 0.19 * pulse) * y)
        fx.put(x, a, np.column_stack(stereo), (v / 105) ** 1.38, tr.get("pan", 0))
