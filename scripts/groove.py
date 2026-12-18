"""Additional articulations for swing, funk and R&B. Uses a local kit or synthesized percussion."""

from pathlib import Path
from functools import lru_cache
import numpy as np
import sound as fx
import soundfile as sf
import soxr
from scipy.signal import sosfilt, butter

ROOT = fx.ASSETS / "kit"
S = fx.s
FILES = {
    "ride": ("Ride", 0.068),
    "pedhat": ("Pedal_Hat_1", 0.064),
    "openhat": ("Open_Hat_1", 0.072),
    "rim": ("Rim", 0.108),
    "clap": ("Clap", 0.125),
    "tomlo": ("Tom_Low", 0.16),
    "tommid": ("Tom_Mid", 0.16),
    "tomhi": ("Tom_Hi", 0.16),
    "closedhat": ("Closed_Hat_1", 0.068),
}
# MIDI standard drum pitches. Retain original note numbers, even for approximations.
PERC = {
    35: "kick",
    36: "kick",
    37: "rim",
    38: "sn",
    39: "clap",
    40: "sn",
    41: "tomlo",
    43: "tomlo",
    45: "tommid",
    47: "tommid",
    48: "tomhi",
    50: "tomhi",
    42: "closedhat",
    44: "pedhat",
    46: "openhat",
    49: "cy",
    51: "ride",
    53: "ride",
    57: "cy",
    59: "ride",
}
PROGRAMS = {"ep": 4, "upright": 32, "finger": 33, **{k: -1 for k in FILES}}


@lru_cache(16)
def shot(k):
    base, rms = FILES[k]
    p = ROOT / f"SS_Kit05_{base}.aif"
    if not p.is_file():
        from palette import drum

        return drum(k)
    y, sr = sf.read(p, always_2d=True, dtype="float32")
    if sr != S:
        y = soxr.resample(y, sr, S)
    if y.shape[1] == 1:
        y = np.repeat(y, 2, axis=1)
    y = y[:, :2]
    y = fx.filt(y, 38, "highpass")
    # Normalize the loudest 80 ms, rather than the entire tail.
    mx = max(
        np.sqrt((q * q).mean())
        for q in np.array_split(y, max(1, round(len(y) / (0.08 * S))))
    )
    return y * (rms / max(mx, 1e-7))


def close_hats(events):
    """A struck open hi-hat is stopped by physical closure, not by MIDI key-up."""
    closed = float("inf")
    for i in range(len(events) - 1, -1, -1):
        a, d, p, v, k, pan = events[i]
        if k in ("hat", "closedhat", "pedhat"):
            closed = a
        if k == "openhat":
            events[i] = (a, max(0.006, min(0.65, closed - a)), p, v, k, pan)
    return events


def note(k, p, d, v):
    vel = min(1.0, v / 112)
    if k in FILES:
        y = shot(k)
        if k == "openhat":
            y = y[: round(d * S)]
        if k == "ride" and v < 82:
            y = sosfilt(
                butter(2, 5200 + 6800 * vel, fs=S, output="sos"), y, axis=0
            ).astype("f")
        t = np.arange(len(y), dtype="f") / S
        return y * fx.gate(t, 0.0004, min(0.034, t[-1] * 0.45))[:, None]
    # Locally generated timbres, independent of any Apple software instrument.
    f = 440.0 * 2 ** ((p - 69) / 12)
    if k == "ep":
        t = np.arange(round(S * (d + 0.29))) / S
        phase = 2 * np.pi * f * t
        mod = (0.07 + 1.18 * vel**2) * np.sin(3.005 * phase) * np.exp(-4.6 * t)
        bell = (0.02 + 0.28 * vel**2) * np.sin(7.019 * phase) * np.exp(-6 * t)
        y = (
            np.sin(phase + mod)
            + 0.165 * np.sin(2.002 * phase) * np.exp(-2.3 * t)
            + bell
        ) * np.exp(-(0.64 + f * 0.0008) * t)
        y *= np.exp(-13.3 * np.maximum(0, t - d)) * fx.gate(t, 0.0027, 0.090)
        return (
            y[:, None]
            * (1 + np.sin(2 * np.pi * 3.25 * t[:, None] + np.array([0, 1.7])) * 0.062)
        ).astype("f")
    if k not in ("finger", "upright"):
        raise ValueError("Unknown instrument")
    wood = k == "upright"
    t = np.arange(round(S * (d + 0.09))) / S
    phase = (
        2
        * np.pi
        * f
        * (t + (0.00057 if wood else 0.00034) * vel * (1 - np.exp(-48 * t)))
    )
    y = np.zeros_like(t)
    pluck = 0.23 if wood else 0.16
    for i in range(1, 16):
        if f * i > S * 0.44:
            break
        a = np.sin(pluck * np.pi * i) / (i ** (1.49 if wood else 1.55))
        y += (
            a
            * np.sin(phase * i * (1 + 0.000024 * i * i))
            * np.exp(-((1.86 if wood else 0.86) + i * i * (0.109 - 0.051 * vel)) * t)
        )
    y += (
        fx.filt(fx.rng.standard_normal(len(t), dtype="f"), [400, 3400], "bandpass")
        * (0.13 if wood else 0.055)
        * vel
        * np.exp(-61 * t)
    )
    return (
        y
        * fx.gate(t, 0.008 if wood else 0.004, 0.086)
        * np.exp(-23 * np.maximum(0, t - d))
    ).astype("f")
