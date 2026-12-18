"""Continuous detuned MIDI pads with rising partials, plus slow brass swells."""

import numpy as np
import sound as fx


def voice(mode, t, f, velocity):
    rng = fx.rng
    peak = t[-1]
    brass = mode == "horizon"
    length = peak - (0.86 if brass else 1.46)
    attack = min(length * 0.54, 1.18 if brass else 2.18)
    arc = fx.gate(t, attack + 0.02, 0.93 if brass else 1.94)
    motion = 0.5 - 0.5 * np.cos(np.pi * 2 * np.clip(t / (length + 0.74), 0, 1))
    out = np.zeros((len(t), 2))
    for m, side in enumerate((-0.82, 0.82, 0)):
        detune = (side * (0.0055 if brass else 0.0043)) if f > 127 else side * 0.0028
        phase = rng.uniform(0, 6.28)
        q = (
            2
            * np.pi
            * f
            * (
                (1 + detune) * t
                + (0.00046 if brass else 0.00026) * np.sin(1.6 * t + phase)
            )
            + phase
        )
        if brass:
            # Harmonics emerge at different rates as the low register opens.
            wave = np.sin(q)
            timbre = (0.16 + 0.72 * motion) * velocity
            for h in range(2, 11):
                wave += (
                    (1.08 / h) * np.sin(q * h) * (0.18 + timbre ** (0.54 + 0.13 * h))
                )
            wave = np.tanh(1.08 * wave)
            if f < 96 and not side:
                wave += 0.48 * np.sin(q / 2)
            pan = side * (0.29 if f < 120 else 0.75)
        else:
            travel = phase + t * 0.84
            wave = (
                np.sin(q)
                + 0.39 * np.sin(2 * q + 0.22 * np.sin(travel))
                + 0.21 * np.sin(3 * q)
            )
            wave += motion * (
                0.17 * np.sin(4 * q) + 0.16 * np.sin(6 * q) + 0.08 * np.sin(8 * q)
            )
            wave *= 0.86 + 0.14 * np.sin(travel * 1.3)
            pan = side
        out[:, 0] += wave * np.sqrt(1 - pan)
        out[:, 1] += wave * np.sqrt(1 + pan)
    return out * (arc * (0.76 + 0.24 * motion))[:, None]
