"""Stereo partial resynthesis for MIDI parts. The analysis source is our local piano."""

from functools import lru_cache
import numpy as np
import sound as fx


@lru_cache(maxsize=96)
def profile(pitch):
    # Magnitudes only, no recorded attacks or ambience in the resynthesis.
    base, file = min(fx.bank["pf"], key=lambda q: abs(q[0] - pitch))
    a = fx.read(file)[: fx.s].mean(axis=1)
    spectrum = abs(np.fft.rfft(a * np.hanning(len(a)), fx.s))
    f = 440 * 2 ** ((base - 69) / 12)
    amps = []
    for i in range(1, 10):
        k = round(f * i)
        band = max(3, round(k * 0.009))
        amps.append(max(spectrum[k - band : k + band + 1], default=0.0))
    w = (np.asarray(amps) / max(amps)) ** 0.64
    w[0] = max(w[0], 0.85)
    return w / np.linalg.norm(w)


def play(x, tr, events):
    mode = tr["partial_voice"]
    rng = fx.rng
    for i, (a, d, p, v, k, pan) in enumerate(events):
        f = 440 * 2 ** ((p - 69) / 12)
        strength = v / 100
        if mode == "vibra":
            import vibra

            gap = events[i + 1][0] - a - d if i + 1 < len(events) else 2.0
            y = vibra.note(f, strength, a, d, gap)
        elif mode == "glasskey":
            import crystal

            gap = events[i + 1][0] - a - d if i + 1 < len(events) else 1
            y = crystal.ring(f, d, strength, min(0.42, max(0.115, gap + 0.115)))
        elif mode in ("horizon", "aurora"):
            import tide

            t = fx.clock(d + (0.86 if mode == "horizon" else 1.46)).astype(float)
            y = tide.voice(mode, t, f, strength)
        elif mode == "bass":
            t = fx.clock(d + 0.11).astype(float)
            q = 2 * np.pi * f * (t + 0.0017 * (1 - np.exp(-41 * t)))
            edge = 0.48 * np.exp(-3 * t) * strength + 0.17
            y = np.tanh(
                1.19
                * (
                    np.sin(q)
                    + edge * np.sin(2 * q + 0.6)
                    + 0.18 * np.sin(3 * q + 0.21)
                    + 0.08 * np.sin(5 * q)
                )
            )
            y *= fx.gate(t, 0.017, 0.127) * (0.79 + 0.21 * np.exp(-3.8 * t))
        elif mode == "wire":
            t = fx.clock(d + 0.46).astype(float)
            q = 2 * np.pi * f * t
            mod = (0.48 + 1.35 * strength) * np.exp(-13 * t)
            y = (
                np.sin(q + mod * np.sin(2.001 * q))
                + 0.26 * np.sin(2 * q + 0.31 * np.sin(3 * q))
                + 0.08 * np.sin(5.01 * q)
            )
            y *= fx.gate(t, 0.008, 0.33) * np.exp(-t / (0.102 + d * 0.54))
        elif mode in ("bloom", "refraction"):
            rev = mode == "refraction"
            t = fx.clock(d + (0.86 if rev else 1.45)).astype(float)
            y = np.zeros((len(t), 2))
            start = rng.uniform(0, 2 * np.pi)
            for j, w in enumerate(profile(p)):
                h = j + 1
                if f * h > 6400:
                    break
                phase = rng.uniform(0, 6.28)
                # Each partial drifts separately, the bottom octave stays centered.
                r = (0.62 if f * h > 240 else 0.16) * np.sin(
                    t * (0.32 + 0.075 * h) + start + j * 2.4
                )
                q = (
                    2
                    * np.pi
                    * f
                    * h
                    * (t * (1 + 0.000021 * j * j) + 0.00024 * np.sin(1.32 * t + phase))
                )
                grain = np.sin(q + phase) + 0.38 * np.sin(
                    q + phase + t * (1.1 + 0.46 * h)
                )
                filt = 0.48 + 0.52 * np.sin(0.7 * t + phase) ** 2
                if rev:
                    filt *= 0.23 + 0.77 * np.exp(-abs(t - d * 0.86) * 0.58 * j)
                grain *= w * filt / (1 + 0.23 * j)
                y[:, 0] += grain * np.sqrt(1 - r)
                y[:, 1] += grain * np.sqrt(1 + r)
            y *= fx.gate(
                t, d * 0.88 if rev else min(2, d * 0.41), 1.16 if rev else 1.88
            )[:, None]
        else:
            raise ValueError("Unknown partial voice")
        fx.put(x, a, y.astype("f"), strength**1.38, pan)
