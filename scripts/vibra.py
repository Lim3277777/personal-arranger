"""Resonant bars with continuous slow rotor phase and MIDI damper releases."""

import numpy as np
import sound as fx


def note(f, velocity, at, d, gap):
    ring = max(0.15, min(0.68, gap + 0.16))
    t = fx.clock(d + ring).astype(float)
    r = 2 * np.pi * (at + t) * 3.35
    q = 2 * np.pi * f * t
    y = (
        np.sin(q + 0.035 * np.sin(r)) + 0.135 * np.sin(2 * q) * np.exp(-3.2 * t)
    ) * np.exp(-t * 1.32)
    y *= 0.91 + 0.09 * np.sin(r)
    y += velocity * (
        0.105 * np.sin(3.994 * q) * np.exp(-7 * t)
        + 0.053 * np.sin(9.91 * q) * np.exp(-34 * t)
    )
    return y * fx.gate(t, 0.014, ring + 0.075)
