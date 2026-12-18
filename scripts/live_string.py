"""DI performance using fresh left-hand contact samples. All times in seconds."""

import numpy as np
import soundfile as sf
from scipy.ndimage import uniform_filter1d
from functools import lru_cache
import scipy.signal as sg
import lead, json
import sound as fx

S = 44100


# Pooled median of two calibration guitars, rounded to a tenth of a dB.
# Correct only broad drift. Do not extrapolate the fit into the release.
def fall(t):
    return np.interp(t, [0.075, 0.475, 0.975], [0.0, -4.0, -8.2])


def ease(u):
    x = np.clip(u, 0, 1)
    return x * x * (3 - 2 * x)


@lru_cache(maxsize=1)
def contacts():
    return json.loads((lead.LIB / "contact" / "index.json").read_text())["samples"]


@lru_cache(maxsize=36)
def take(name):
    x, sr = sf.read(lead.LIB / (name + ".flac"))
    if sr != S or x.ndim != 1:
        raise ValueError("Expected mono DI")
    x = fx.filt(x, 64, "highpass").astype(float)
    env = np.sqrt(np.maximum(1e-12, uniform_filter1d(x * x, round(0.052 * S))))
    level = np.median(env[2205:4410])
    if level < 1e-7:
        raise ValueError("Bad DI level")
    t = np.arange(len(x)) / S
    # Pull only the long-term trend toward the reference. Preserve the
    # original onset, beating and decay differences across notes.
    knots = np.array([0.075, 0.475, 0.975])
    actual = np.array(
        [np.median(env[round((k - 0.025) * S) : round((k + 0.025) * S)]) for k in knots]
    )
    delta = fall(knots) - 20 * np.log10(np.maximum(1e-5, actual / level))
    trim = np.interp(t, knots, np.clip(0.50 * delta, -2.0, 2.0))
    return (x / level * 10 ** (trim / 20)).astype("f")


def source(kind, target, offset, force):
    key = lead.closest(kind, target)
    name = f"{kind}-{key}"
    dev = lead.index()[name][0]
    variant = ("quiet" if kind == "soft" and force <= 61 else kind) + "-" + str(target)
    if variant in contacts() and len(offset) < S * 1.68:
        name = "contact/" + variant
        key = target
        dev = contacts()[variant][0]
    x = take(name)
    steps = np.exp2((target - key - 0.86 * dev + offset) / 12)
    pos = np.cumsum(steps) - steps
    if pos[-1] > len(x) - 2:
        # Long holds use a phase-matched sustain loop. Keep its amplitude on
        # the same scale as the original take across the whole stroke.
        z = lead.play_sample(kind, target, offset + target)
        return (
            z
            / np.maximum(1e-6, np.sqrt(np.mean(z[2205:4410] ** 2)))
            * 10 ** (fall(np.arange(len(z)) / S) / 20)
        )
    return np.interp(pos, np.arange(len(x)), x)


def gestures(st, at, tail, rate):
    import string_line as gl

    t, p, weight = gl.path(st.model_copy(update={"vibrato": 0}), at, tail, rate)
    # Reconstruct target path without carrying the uniform synthetic LFO.

    cur = 0
    for j, n in enumerate(st.tones):
        u = t - cur
        if n.move in ("pick", "hammer", "pull"):
            next_idx = j + 1
            held = n.seconds
            while next_idx < len(st.tones) and st.tones[next_idx].move in (
                "bend",
                "slide",
                "return",
            ):
                held += st.tones[next_idx].seconds
                next_idx += 1
            active = (u >= -1e-8) & (u < held - 1e-8)
            factor = {"hammer": 0.835, "pull": 0.74, "pick": 1.0}[n.move]
            weight[active] = (
                (n.force / 90) ** 1.19 * factor * 10 ** (fall(u[active]) / 20)
            )
        if n.seconds > 0.30 and n.move != "slide":
            age = ease((u - 0.18) / 0.24)
            phase = (
                (4.55 + 0.29 * np.sin(at + cur)) * u
                + 0.12 * np.sin(u * 5.7)
                + 0.26 * u * u
            )
            depth = st.vibrato * age * (0.68 + 0.23 * np.sin(8.8 * u + at))
            p += (
                depth
                * (0.41 - 0.53 * np.cos(2 * np.pi * phase))
                * (1 - ease((u - n.seconds + 0.052) / 0.060))
            )
        cur += n.seconds
    # Simulate intentional articulation only. Raw DI retains attack pitch drift.
    return t, p, weight


def voice(st, at, tail, repluck):
    import string_line as gl

    t, p, _ = gestures(st, at, tail, S)
    y = np.zeros(len(t))
    d = gl.duration(st)
    t0 = 0
    starts = []
    for j, n in enumerate(st.tones):
        if n.move in ("pick", "hammer", "pull"):
            starts.append((t0, n))
        t0 += n.seconds
    for j, (a, n) in enumerate(starts):
        contact = j > 0
        b = starts[j + 1][0] if j + 1 < len(starts) else d
        # Redraw the new string length at a fret contact. The old sounding
        # length and the incoming finger strike cross over for only a few ms.
        u = max(0, round((a - (0.002 if contact else 0)) * S))
        v = min(len(t), round((b + 0.009) * S)) if j + 1 < len(starts) else len(t)
        times = t[u:v]
        off = p[u:v].copy() - n.pitch
        if contact:
            off[times < a + 0.003] = off[min(len(off) - 1, round(0.005 * S))]
        if j + 1 < len(starts):
            k = np.searchsorted(times, b - 0.002)
            off[k:] = off[max(0, k - 1)]
        kind = "finger" if contact else "hard" if n.force >= 81 else "soft"
        z = source(kind, n.pitch, off, n.force)
        attack = 0.0014 if not contact else 0.0036
        z *= ease((times - times[0]) / attack)
        if j + 1 < len(starts):
            z *= 1 - ease((times - b + 0.004) / 0.013)
        gain = (n.force / 79) ** 1.19
        if contact:
            gain *= 0.74 if n.move == "pull" else 0.835
        z *= gain
        if n.move == "pull":
            z -= 0.29 * fx.filt(z, 2050, "highpass")
        y[u:v] += z
    # Taper the bright harmonics before stopping the string. Keep the
    # sustained component alive under the finger lift.
    rel = np.clip((t - d) / tail, 0, 1)
    y -= 0.82 * fx.filt(y, 1700, "highpass") * ease(rel * 2.35)
    y *= (1 - ease(rel)) ** 1.54
    if tail > 0.1:
        key = lead.closest("lift", st.tones[-1].pitch)
        noise, _ = lead.take(f"lift-{key}")
        k = round((d + 0.31 * tail) * S)
        size = min(len(y) - k, len(noise), round(0.115 * S))
        y[k : k + size] += (
            0.042 * noise[:size] * np.sin(np.linspace(0, np.pi, size)) ** 2
        )
    return y


def amp(y, drive):
    # Preserve pick transients. Low drive, keep part of the DI in parallel.
    x = fx.filt(y, 91, "highpass").astype(float)
    x += 0.15 * fx.filt(x, [680, 1300], "bandpass")
    up = sg.resample_poly(x, 3, 1)
    k = 0.28 * drive
    z = sg.resample_poly((np.tanh(up * k + 0.07) - np.tanh(0.07)) / k, 1, 3)[: len(y)]
    z = fx.filt(0.73 * z + 0.27 * x, 5280, order=3)
    z -= 0.25 * fx.filt(z, [2500, 4100], "bandpass")
    return z
