"""Offline mono ribbon and struck-wire instruments. Times in seconds, stereo at 44.1 kHz."""

import numpy as np
from scipy import signal as dsp
from reaper_media import S


def ease(x):
    return 0.5 - 0.5 * np.cos(np.pi * np.clip(x, 0, 1))


def ribbon(notes, rng):
    # A phrase has one vibrating air column. Slide through a change of pitch
    # without retriggering the air or resetting the oscillator phase.
    a = np.array(notes, float)
    t = np.arange(round(S * (a[-1, 0] + a[-1, 1] - a[0, 0] + 0.34))) / S
    p = a[0, 2] - 0.58 * np.exp(-t / 0.048)
    lip = np.zeros_like(t)
    for i, (on, length, key, v) in enumerate(a):
        dt = t - (on - a[0, 0])
        width = np.clip(length * 0.22, 0.037, 0.091)
        j = np.searchsorted(dt, -width)
        if i:
            p[j:] += (key - a[i - 1, 2]) * ease(dt[j:] / width + 0.56)
        lip[j:] += (
            np.exp(-np.maximum(dt[j:], 0) / 0.068)
            * ease(dt[j:] / 0.016 + 0.44)
            * (0.30 if i else 1)
            * v
            / 85
        )
    starts = a[:, 0] - a[0, 0]
    age = t - starts[np.searchsorted(starts, t + 0.00001, side="right") - 1]
    arc = np.interp(t, starts, a[:, 3] / 88)
    flutter = np.sin(2 * np.pi * (4.86 * t - 0.112 * np.sin(3 * t)) + 0.58)
    p += 0.015 * np.sin(9 * t) + (0.012 + 0.109 * ease((age - 0.13) / 0.45)) * flutter
    f = 440 * 2 ** ((p - 69) / 12)
    ph = np.cumsum(f) * (2 * np.pi / S)
    env = ease(t / 0.085) * ease((t[-1] - t) / 0.60) * arc**1.32
    env *= 0.91 + 0.095 * np.sin(np.pi * t / t[-1]) + 0.024 * flutter
    air = dsp.sosfilt(
        dsp.butter(2, [1300, 4900], fs=S, btype="bandpass", output="sos"),
        rng.standard_normal(len(t)),
    )
    # A hollow reed at low pressure opens into an 'ah' on the crest.
    opening = ease((arc - 0.56) / 0.58) * (0.69 + 0.3 * np.sin(np.pi * t / t[-1]))
    x = (
        np.sin(ph)
        + (0.18 + 0.29 * opening) * np.sin(2 * ph + 0.16)
        + (0.105 + 0.18 * opening) * np.sin(3 * ph + 0.6)
    )
    x += (0.048 + 0.085 * opening) * np.sin(4 * ph + 0.55) + 0.042 * np.sin(5 * ph)
    x += (
        lip * (0.28 * np.sin(2.012 * ph) + 0.136 * np.sin(4.14 * ph))
        + (0.023 + 0.15 * lip) * air
    )
    x += 0.10 * np.sin(0.5 * ph + 0.18) + 0.087 * np.sin(ph + 0.69 * np.sin(12 * t))
    # Transition between glass transients and a resonant vowel as pressure rises.
    low = np.sin(ph * 0.5 + 0.008 * np.sin(15 * t))
    chime = np.sin(2.006 * ph) + 0.47 * np.sin(4.09 * ph) + 0.23 * np.sin(5.83 * ph)
    velvet = np.sin(
        ph
        + 0.42 * np.sin(ph * 0.5 + 0.025 * np.sin(t * 12))
        + 0.12 * np.sin(ph * 2 + 0.4)
    )
    body = (
        0.52 * x
        + 0.39 * velvet
        + 0.33 * low
        + 0.14 * np.sin(ph * 0.5 + 1.71 * np.sin(t * 4.26))
    )
    body += (
        0.036 * np.sin(3.006 * ph + 0.11)
        + 0.098 * chime * np.exp(-age / 0.33)
        + 0.06 * air
    )
    body += 0.123 * np.sin(ph * 1.004 + 0.21 * np.sin(6 * t))
    body *= np.clip((585 / f) ** 0.48, 0.72, 1.26)
    return body * env


def wire(key, length, v, rng):
    t = np.arange(round((length + 0.24) * S)) / S
    f = 440 * 2 ** ((key - 69) / 12)
    ph = 2 * np.pi * f * (t + 0.00031 * (1 - np.exp(-t / 0.025)))
    x = np.zeros(len(t))
    for k, amp, tau in [
        (1, 1, 1.15),
        (2, 0.52, 0.46),
        (3, 0.21, 0.29),
        (4.021, 0.235, 0.20),
        (6.18, 0.165, 0.12),
        (8.3, 0.089, 0.09),
    ]:
        x += (
            amp
            * np.sin(k * ph + 0.09 * k)
            * np.exp(-t / tau)
            * (1 + 0.14 * np.cos((7 + 0.6 * k) * t))
        )
    return x * (v / 86) ** 1.55 * ease(t / 0.004) * ease((t[-1] - t) / 0.31)


def perform(part, frames):
    kind = part["synthesis"]["voice"]
    rng = np.random.default_rng(part["synthesis"]["seed"])
    dry = np.zeros((frames, 2), np.float32)
    notes = part["notes"]
    groups = []
    for n in notes:
        if not groups or kind == "wire" or n[0] - sum(groups[-1][-1][:2]) > 0.021:
            groups.append([])
        groups[-1].append(n)
    for group in groups:
        at, length, key, v = group[0]
        start = round(at * S)
        if kind == "wire":
            x = wire(key, length, v, rng)
            pan = 0.21 * np.sin(at * 2.5) + (0.18 if key > 65 else -0.19)
        elif kind == "ribbon":
            x = ribbon(group, rng)
            pan = 0.055 * np.sin(at)
        else:
            raise ValueError("Unknown instrument")
        end = min(frames, start + len(x))
        dry[start:end] += x[: end - start, None] * np.sqrt([1 - pan, 1 + pan])
    # Early reflections remain intelligible in mono. Filter echoes, not the lead.
    wet = np.zeros_like(dry)
    for ch in (0, 1):
        rt = 3.95 if kind == "ribbon" else 1.48
        t = np.arange(round(S * rt)) / S
        impulse = (
            rng.standard_normal(len(t))
            * np.exp(-6.91 * t / rt)
            * ease((t - 0.034) / 0.054)
        )
        impulse = dsp.sosfilt(
            dsp.butter(2, [250, 4700], fs=S, btype="bandpass", output="sos"), impulse
        )
        impulse *= (0.36 if kind == "ribbon" else 0.24) / np.linalg.norm(impulse)
        for dt, gain in [
            (0.027 + 0.014 * ch, 0.11),
            (0.375 + 0.125 * ch, 0.18),
            (0.75 + 0.016 * ch, 0.095),
        ]:
            impulse[round(dt * S)] += gain
        z = dsp.sosfilt(dsp.butter(2, 3300, fs=S, output="sos"), dry[:, 1 - ch])
        wet[:, ch] = dsp.oaconvolve(z.astype("f"), impulse.astype("f"))[:frames]
    return (dry + wet) * np.float32(part["synthesis"]["gain"])
