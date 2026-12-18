"""Detuned, band-limited brass attacks for an independent synth chord layer."""

import numpy as np


def strike(midi, duration, velocity, rate):
    f = 440 * 2 ** ((midi - 69) / 12)
    t = np.arange(round((duration + 0.21) * rate)) / rate
    out = np.zeros((len(t), 2))
    # Slight settling at the beginning of a breath, with faster upper partials.
    bend = t + 0.00088 * (1 - np.exp(-39 * t))
    bright = (velocity / 127) ** 1.35
    for cents, side in [(-8, 0), (7, 1), (0, None)]:
        p = 2 * np.pi * f * 2 ** (cents / 1200) * bend
        x = np.zeros_like(t)
        for h in range(1, min(18, int(rate * 0.45 / (f * 1.02))) + 1):
            x += (
                np.sin(p * h + 0.13 * h)
                * np.exp(
                    -h * (0.12 + 0.34 * (1 - bright) + 0.36 * (1 - np.exp(-4 * t)))
                )
                / h**0.64
            )
        if side is None:
            out += x[:, None] * 0.65
        else:
            out[:, side] += x
    env = (
        (1 - np.exp(-88 * t))
        * (0.58 + 0.42 * np.exp(-5 * t))
        * np.exp(-np.maximum(0, t - duration) * 30)
    )
    return (np.tanh(out * 0.9) * env[:, None]).astype("f")


def bass(midi, duration, velocity, rate):
    f = 440 * 2 ** ((midi - 69) / 12)
    t = np.arange(round((duration + 0.035) * rate)) / rate
    phase = 2 * np.pi * f * (t + 0.0007 * (1 - np.exp(-130 * t)))
    growl = sum(
        np.sin(h * phase) * np.exp(-(h - 2) * 2.9 * t) / h**1.13 for h in range(2, 12)
    )
    bright = np.clip(velocity / 110, 0.22, 1.1)
    env = (
        (1 - np.exp(-182 * t))
        * (0.74 + 0.26 * np.exp(-4 * t))
        * np.clip((duration + 0.035 - t) / 0.088, 0, 1) ** 1.6
    )
    return (np.tanh(np.sin(phase) * 0.91 + bright * growl) * env).astype("f")


def control_transient(stereo, ceiling, rate):
    """Stereo-linked lookahead on isolated drum attacks, without reshaping each cycle."""
    from scipy.ndimage import maximum_filter1d, gaussian_filter1d

    if not 0.1 <= ceiling <= 1 or stereo.ndim != 2 or stereo.shape[1] != 2:
        raise ValueError("Expected a stereo drum track and a peak target in 0.1..1")
    peak = np.max(np.abs(stereo), axis=1)
    w = max(1, round(rate * 0.001))
    held = maximum_filter1d(peak, 14 * w + 1, origin=4 * w, mode="nearest")
    gain = gaussian_filter1d(ceiling / np.maximum(ceiling, held), float(w), truncate=3)
    stereo *= gain[:, None]


def lute(midi, duration, velocity, rate):
    """Paired strings with inharmonic upper partials and a short pitch release."""
    f = 440 * 2 ** ((midi - 69) / 12)
    t = np.arange(round((duration + 0.31) * rate)) / rate
    y = np.zeros((len(t), 2))
    for n, detune in enumerate((0.9981, 1.0021)):
        phase = 2 * np.pi * f * detune * (t + 0.00045 * (1 - np.exp(-56 * t)))
        for h in range(1, min(21, int(0.45 * rate / f))):
            amp = np.sin(h * np.pi * 0.178) * np.exp(-(0.9 + h * 0.84) * t) / h**0.8
            y[:, n] += (
                amp
                * np.sin(phase * h * np.sqrt(1 + 0.000095 * h * h))
                * (velocity / 96) ** (h * 0.055)
            )
    env = (1 - np.exp(-620 * t)) * np.exp(-np.maximum(0, t - duration) * 21)
    return (y * env[:, None]).astype("f")


def frame(midi, duration, velocity, rate):
    rng = np.random.default_rng(215 * midi + int(velocity))
    t = np.arange(round(rate * 0.47)) / rate
    f = {60: 327, 61: 249, 62: 381, 63: 208, 64: 149}.get(midi, 180)
    p = 2 * np.pi * f * (t + 0.0016 * (1 - np.exp(-118 * t)))
    x = sum(
        np.sin(p * h) * np.exp(-k * t) * amp
        for h, k, amp in [
            (1, 14, 0.76),
            (1.47, 25, 0.27),
            (2.13, 49, 0.15),
            (3.63, 87, 0.31),
        ]
    )
    x += rng.normal(size=len(x)) * 0.15 * np.exp(-92 * t)
    return (x * (1 - np.exp(-2000 * t))).astype("f")
