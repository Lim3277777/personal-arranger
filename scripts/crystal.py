"""A felt excitation and a soft, bowed glass body. Short damping before the next strike."""

import numpy as np
import sound as fx


def ring(f, d, strength, tail):
    t = fx.clock(d + tail).astype(float)
    # Bend follows the start of the sound; the very small oscillation grows only on held notes.
    phi = (
        2
        * np.pi
        * f
        * (
            t
            + 0.00034 * np.exp(-t * 46)
            + 0.00008 * (1 - np.exp(-3 * t)) * np.sin(29 * t)
        )
    )
    e = fx.gate(t, 0.017, tail + 0.025)
    body = np.exp(-t / (0.43 + d * 0.48)) * 0.68 + 0.29 * (
        1 - np.exp(-13 * t)
    ) * np.exp(-0.47 * t)
    wave = (
        np.sin(phi)
        + 0.39 * np.sin(2 * phi + 0.25 * np.sin(2.8 * t))
        + 0.14 * np.sin(3 * phi + 0.4)
    )
    wave = wave * body + 0.071 * np.sin(phi * 1.0028) * np.exp(-0.56 * t)
    mallet = 0.32 * np.exp(-t * 7) * np.sin(3.031 * phi) + 0.096 * np.exp(
        -16 * t
    ) * np.sin(5.44 * phi)
    breath = fx.filt(fx.rng.normal(0, 1, len(t)), [720, 3110], "bandpass")
    return e * (wave + strength * mallet + 0.058 * breath * np.exp(-4 * t))
