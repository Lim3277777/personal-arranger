"""Optional piano voicing per note. Preserve the acoustic stereo phase and release."""

import numpy as np
from scipy.fft import rfft, irfft, rfftfreq, next_fast_len
import sound as fx


def voice(y, p, v, at, settings):
    amount, tine = (
        np.interp(at, *zip(*pairs)) for pairs in (settings["felt"], settings["tine"])
    )
    if not 0 <= amount <= 1 or not 0 <= tine <= 0.65:
        raise ValueError("piano voicing range")
    if amount + tine < 1e-4:
        return y
    f = 440 * 2 ** ((p - 69) / 12)
    t = np.arange(len(y)) / fx.s
    if amount:
        # Smooth harmonic mask with wider bands on the inharmonic upper partials.
        size = next_fast_len(len(y) + 8192)
        hz = rfftfreq(size, 1 / fx.s)
        h = np.maximum(1, np.rint(hz / f))
        offset = hz - h * f * np.sqrt(1 + 0.000046 * (h * h - 1))
        near = np.exp(-0.5 * (offset / (5.7 + 0.0095 * hz)) ** 2)
        bright = 1130 + 6.5 * v + (f - 160) * 0.75
        weight = (0.21 + 0.79 * near) / np.sqrt(1 + (hz / bright) ** 3.6)
        clean = irfft(rfft(y, size, axis=0) * weight[:, None], n=size, axis=0)[: len(y)]
        clean *= fx.gate(t, 0.012, 0.026)[:, None]
        z = y + (clean - y) * amount
        z *= (1 - amount * 0.38 * np.exp(-t / 0.032))[:, None]
    else:
        z = y.copy()
    if tine:
        q = 2 * np.pi * f * t
        bell = (
            np.sin(q + 0.49 * np.exp(-t * 5.8) * np.sin(2.002 * q))
            + 0.21 * np.sin(2 * q + 0.3)
            + 0.071 * np.sin(3 * q)
        )
        bell *= np.exp(-t * 1.47) * fx.gate(t, 0.019, min(0.32, t[-1] * 0.49))
        u = bell[:, None] * np.array([1.04, 0.96])
        z = z * (1 - tine) + u * (tine * np.linalg.norm(y) / (np.linalg.norm(u) + 1e-9))
    gain = np.clip(np.sqrt(np.mean(y * y) / (np.mean(z * z) + 1e-8)), 0.73, 1.42)
    return (z * gain).astype("f")
