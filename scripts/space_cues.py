"""Generate sparse acoustic illusions. All times are absolute seconds."""

import numpy as np
import scipy.signal as sg
import sound as fx

S = fx.s


def validate(cues, duration):
    if len(cues) > 128:
        raise ValueError("Use at most 128 cues per part")
    for mode, at, length, midi, db, pan, drift in cues:
        if not (
            0 <= at <= duration
            and 0.3 <= length <= 14
            and 30 <= midi <= 92
            and -64 <= db <= -22
            and abs(pan) <= 0.85
            and abs(drift) <= 65
        ):
            raise ValueError("Check cue time, pitch, peak, position and drift")
        if (
            mode not in ("glass", "breath", "reverse")
            or not np.isfinite([at, length, midi, db, pan, drift]).all()
            or (mode == "reverse" and (at < length or drift != 0))
            or (mode != "reverse" and at + length > duration + 1e-5)
        ):
            raise ValueError("Invalid cue or outside song")


def play(x, cues):
    validate(cues, len(x) / S)
    for mode, at, length, midi, db, pan, drift in cues:
        rng = np.random.default_rng(round(at * S) + int(midi))
        t = np.arange(round(length * S)) / S
        u = t / length
        freq = 440 * 2 ** ((midi - 69) / 12)
        start = at
        if mode == "reverse":
            start -= length
            # A reflected piano chord precedes its dry attack.
            dry, _ = fx.sample("pf", int(midi), min(length, 1.35), 0.56)
            if dry.ndim == 2:
                dry = dry.mean(axis=1)
            ir = fx.filt(rng.normal(size=len(t)), [180, 2450], "bandpass") * np.exp(
                -4 * u
            )
            a = sg.fftconvolve(dry, ir)[: len(t)][::-1]
            y = a * fx.gate(t, 0.28, 0.046)
        else:
            bend = 2 ** ((drift * u**1.8 + 2.2 * np.sin(2 * np.pi * 0.43 * t)) / 1200)
            phase = np.cumsum(bend) * (2 * np.pi * freq / S)
            if mode == "glass":
                y = sum(
                    w * np.sin(phase * k) * np.exp(-t * r)
                    for k, w, r in [
                        (1, 1, 1.2),
                        (1.004, 0.34, 1.35),
                        (2.69, 0.19, 2.5),
                        (5.12, 0.07, 5),
                    ]
                )
                y *= fx.gate(t, 0.005, 0.34)
            elif mode == "breath":
                wind = fx.filt(
                    rng.normal(size=len(t)), [0.95 * freq, 1.05 * freq], "bandpass"
                )
                y = (
                    np.sin(phase)
                    + 0.35 * np.sin(phase * 2.006)
                    + 0.52 * wind / (wind.std() + 1e-8)
                ) * np.sin(np.pi * u) ** 1.6
            else:
                raise ValueError("Expected glass, breath or reverse")
        if start < 0 or start + length > len(x) / S + 1e-5:
            raise ValueError("Cue outside part")
        y = fx.filt(y, 4600)
        peak = np.max(abs(y))
        if not np.isfinite(peak) or peak < 1e-8:
            raise ValueError("Empty cue")
        fx.put(x, start, y, 10 ** (db / 20) / peak, pan)
