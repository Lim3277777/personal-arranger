"""Synthetic plucks through the pitch, amp and cabinet stages."""

from pathlib import Path
from functools import lru_cache
import hashlib
import numpy as np
import soundfile as sf
import scipy.signal as sg
from sound import filt, gate, s

starts = {m: m for m in range(40, 86)}
soft = {m: -m for m in range(40, 86)}


@lru_cache(80)
def pick(offset, p):
    # Use a synthetic DI seed for development. Keep the later phrase and amp stages.
    t = np.arange(3 * s) / s
    f = 440 * 2 ** ((p - 69) / 12)
    light = offset == soft.get(p)
    delay = 0.014 if light else 0.016
    u = np.maximum(0, t - delay)
    y = sum(
        np.sin(2 * np.pi * n * f * u + (0.87 if light else 0))
        * np.exp(-(0.74 + n * 0.32) * u)
        * np.sin(n * (0.51 if light else 0.89))
        / n
        for n in range(1, min(25, int(0.45 * s / f)))
    )
    y *= np.minimum(1, u * 980)
    return y / max(0.001, y[1200:16000].std()), 0


def guitar(k, p, d, v, rng, leg=False, tail=None):
    clean = k in ("clean", "swell")
    rhythm = k in ("power", "mute", "double")
    bank = soft if k in ("double", "clean", "swell") else starts
    b = min(bank, key=lambda q: abs(p - q))
    x, dev = pick(bank[b], b)
    t = np.arange(int((d + (min(0.14, d * 0.38) if tail is None else tail)) * s)) / s
    detune = rng.uniform(-0.022, 0.022) + (
        0.037 if k == "double" else -0.016 if rhythm else 0
    )
    rate = p - b - dev + detune + 0.051 * np.exp(-t * 17)
    if k in ("bend", "slide", "release"):
        width = {"bend": 2, "slide": 4, "release": -2}[k]
        phase = np.clip(
            (t - (0.037 if k == "bend" else 0))
            / min(0.22 if k != "slide" else 0.093, d * 0.6),
            0,
            1,
        )
        rate -= width * (0.5 + 0.5 * np.cos(np.pi * phase))
    if not rhythm:
        rate += (
            np.sin((rng.uniform(4.7, 5.85) * t + 0.46 * t * t) * 2 * np.pi)
            * np.clip((t - 0.115) * 3.3, 0, 1)
            * (0.075 if clean else 0.165)
        )
        rate -= np.maximum(0, t - d) * 1.6
    u = np.cumsum(2 ** (rate / 12))
    # Crossfade to a continuous, reversed sustain before any sample boundary.
    r = len(x) - 2
    idx = r - abs(u % (2 * r) - r)
    y = np.interp(idx, np.arange(len(x)), x)
    if k == "mute":
        y = filt(y, 1570) * np.exp(-14 * t)
    if k in ("slide", "release"):
        y *= 1 - 0.64 * np.exp(-32 * t)
    if tail is not None:
        # Carry the previous note under a softened pick. Lift the decay of sustained chords
        # before distortion, rather than stretching noise or chopping a finished mix.
        if leg and not rhythm:
            y *= 1 - 0.59 * np.exp(-42 * t)
        if rhythm and k != "mute":
            y *= 1 + 0.70 * np.minimum(t / 1.6, 1)
        start = (0.008 if rhythm else 0.014) if leg else 0.0035
        if k == "swell":
            start = min(0.30, d * 0.4)
        release = min(0.15 * d + tail, tail + (0.018 if leg else 0.035))
        return (y * gate(t, start, release)).astype("f")
    return (
        y
        * gate(t, min(0.45, d * 0.55) if k == "swell" else 0.0025, min(0.19, d * 0.53))
    ).astype("f")


def amp(x, style, smooth=False, *, touch=False):
    # Two-stage saturation, oversampled, then cabinet contours. Process in blocks with overlap.
    drive, cut, body = {
        "glass": (0.49, 6600, 0.24),
        "lead": (2.05, 4880, 0.38),
        "crunch": (1.45, 4250, 0.48),
    }[style]
    if touch:
        smooth = True
        # Tame low-end intermodulation before clipping. Let loud chords ease
        # the drive on both channels together without disturbing stereo balance.
        x = filt(x, 68 if style == "crunch" else 77, "highpass")
        sag = 0.14 if style == "glass" else 0.36
        state = [0.0]
        for i in range(0, len(x), 6 * s):
            block = x[i : i + 6 * s]
            power = block**2 if block.ndim == 1 else np.mean(block**2, axis=1)
            env, state = sg.lfilter([0.001], [1, -0.999], power, zi=state)
            gain = 1 / (1 + sag * np.sqrt(env))
            block *= gain if block.ndim == 1 else gain[:, None]
        drive *= 0.91
    source = x.copy() if smooth else x
    for a in range(0, len(x), s * 6):
        b = min(len(x), a + 6 * s)
        start = max(0, a - 64) if smooth else a
        y = source[start : b + 64 if smooth else b]
        if not y.any():
            continue
        z = sg.resample_poly(y, 2, 1, axis=0)
        z = np.tanh(z * drive + 0.12) - np.tanh(0.12)
        z = np.tanh(z * (1.04 if style == "glass" else 1.75))
        result = sg.resample_poly(z, 1, 2, axis=0)[: len(y)]
        if not touch:
            env = np.minimum(1, np.abs(y) * 18)
            result *= 0.84 + 0.16 * env
        x[a:b] = result[a - start : b - start]
    x = filt(x, 84 if style == "crunch" else 107, "highpass")
    x = filt(x, cut, order=5)
    presence = 0.15 if touch else 0.24
    x += body * filt(x, [145, 460], "bandpass") + presence * filt(
        x, [1550, 2700], "bandpass"
    )
    return x
