"""Ribbon-style monophonic electronic voice. Phase and pressure belong to a phrase."""

import numpy as np
from scipy import signal
from scipy.interpolate import PchipInterpolator
import sound as fx
import synth_touch as touch

S = fx.s


def phrases(t):
    rows = []
    for n in sorted(t["notes"]):
        a, d, k, v = n[:4]
        if not (
            d >= 0.07
            and 32 <= k <= 94
            and int(k) == k
            and 1 <= v <= 127
            and np.isfinite(a + d)
            and a >= 0
        ):
            raise ValueError("Check ribbon timing, range and pressure")
        if rows:
            prev = rows[-1][-1]
            gap = a - (prev[0] + prev[1])
            if gap < -1e-6:
                raise ValueError("One pitch at a time for ribbon lead")
        if not rows or gap > 0.00001:
            rows.append([])
        rows[-1].append(n)
    return rows


def smooth(u):
    v = np.clip(u, 0.0, 1.0)
    return v * v * (3 - 2 * v)


def gesture(ns, rate):
    a = ns[0][0]
    end = ns[-1][0] + ns[-1][1]
    t = np.arange(round(a * rate), round(end * rate), dtype=float) / rate
    age = t - a
    pitch = np.zeros_like(t) + ns[0][2]
    pressure, at = [], []
    vib = np.zeros_like(t)
    lift = np.ones_like(t)
    for i, n in enumerate(ns):
        b, d, k, v = n[:4]
        if not i:
            pitch -= 0.22 * (1 - smooth(age / min(0.16, d * 0.6)))
        else:
            interval = k - ns[i - 1][2]
            w = min(0.055 + 0.016 * abs(interval), 0.58 * d, 0.6 * ns[i - 1][1])
            pitch += interval * smooth((t - b) / w + 0.43)
            lift *= 1 - (0.075 + 0.009 * abs(interval)) * np.exp(
                -(((t - b) / (0.035 + w * 0.28)) ** 2)
            )
        vib += (
            (0.034 + 0.001 * (v - 30))
            * smooth((t - b - 0.12) / 0.38)
            * (1 - smooth((t - b - d + 0.19) / 0.22))
        )
        at.append(b + min(0.45, 0.48 * d))
        pressure.append((v / 115) ** 1.25)
    wave = (
        2
        * np.pi
        * (
            5.23 * age
            + 0.081 * np.sin(age * 3.72)
            + 0.038 * np.cos(7.91 * age)
            + a * 0.153
        )
    )
    pitch += (
        vib * np.sin(wave)
        + 0.016 * np.sin(2.35 * t)
        + 0.009 * np.sin(11.87 * t)
        - 0.13 * smooth((t - end + 0.28) / 0.28)
    )
    # The left hand controls the whole arc, including a long, asymmetric release.
    env = PchipInterpolator(
        [a] + at + [end], [pressure[0] * 0.42] + pressure + [pressure[-1] * 0.24]
    )(np.clip(t, a, end))
    env *= smooth(age / min(0.18, ns[0][1] * 0.62)) * smooth(
        (end - t) / min(0.52, ns[-1][1] * 0.81)
    )
    env *= lift * (1 + 0.016 * np.sin(wave - 0.7) + 0.028 * np.sin(6.6 * t))
    return t, pitch, env


def controls(t):
    """MIDI twin for synths using a two-semitone pitch bend range."""
    bends = []
    cc = []
    for ns in phrases(t):
        colour = touch.mode(t, ns)
        times, pres, amp = touch.motion(ns, 120, colour) if colour else gesture(ns, 120)
        prev = None
        last = None
        for b, d, k, v, *_ in ns:
            # Include the exact boundary to reset the bend before the new key.
            selected = np.r_[b, times[(times > b + 0.001) & (times < b + d - 0.001)]]
            for u, power, tone in zip(
                selected,
                np.interp(selected, times, amp),
                np.interp(selected, times, pres),
            ):
                dt = float(round(u, 6))
                value = int(np.clip(round(127 * power), 0, 127))
                wheel = int(np.clip(round(4096 * (tone - k)), -8192, 8191))
                if wheel != prev:
                    bends.append([dt, wheel])
                if value != last:
                    cc.append([dt, 11, value])
                prev = wheel
                last = value
        end = round(ns[-1][0] + ns[-1][1], 6)
        bends.append([end, 0])
        cc.append([end, 11, 0])
    t.update(pitch_bends=bends, cc=cc)


def play(x, t):
    for ns in phrases(t):
        at = ns[0][0]
        if ns[-1][0] + ns[-1][1] > len(x) / S + 1e-5:
            raise ValueError("Ribbon solo exceeds song")
        colour = touch.mode(t, ns)
        if colour:
            y = touch.motion(ns, S, colour, True)
        else:
            times, pitch, amp = gesture(ns, S)
            freq = 440 * np.exp2((pitch - 69) / 12)
            phase = 2 * np.pi * np.cumsum(freq) / S
            # Rounded reed and hollow upper partials emerge together with the swell.
            y = np.sin(phase)
            for h, weight in [
                (2, 0.33),
                (3, 0.27),
                (4, 0.095),
                (5, 0.11),
                (6, 0.044),
                (7, 0.027),
            ]:
                partial = 0.63 + 0.47 * np.exp(
                    -(((h * freq - 1160 - 240 * amp) / 690) ** 2)
                )
                y += weight * partial * (0.16 + amp) * np.sin(h * phase + 0.37 * h)
            y *= amp * (440 / freq) ** 0.29
            y = fx.filt(y, 4950, order=3)
        if t.get("resonances") and colour:
            # A brief struck overtone shares the continuous pitch bed. The first
            # note rings longer, passing notes keep the original legato.
            amount = dict(t["resonances"]).get(at, 0)
            for j, (b, d, k, v, *_) in enumerate(ns):
                start = round(b * S) - round(at * S)
                age = np.arange(min(len(y) - start, round(0.83 * S))) / S
                phase = 2 * np.pi * 440 * 2 ** ((k - 69) / 12) * age
                strike = (1 - np.exp(-age / 0.008)) * np.exp(
                    -age / (0.17 if j == 0 else 0.103)
                )
                strike *= smooth((age[-1] - age) / 0.06)
                partial = (
                    0.65 * np.sin(2 * phase)
                    + 0.28 * np.sin(3.006 * phase)
                    + 0.1 * np.sin(5.01 * phase)
                )
                y[start : start + len(age)] += (amount * (v / 100) * strike * partial)[
                    :, None
                ]
        fx.put(x, at, y, 1, t.get("pan", 0))
        # Diffuse reflection with a common centre, different early reflections.
        for ch in (0, 1):
            rng = np.random.default_rng(1207 + ch)
            u = np.arange(round(S * 2.95)) / S
            ir = (
                fx.filt(rng.normal(size=len(u)), [220, 3850], "bandpass")
                * np.exp(-u * 2.65)
                * smooth(u / 0.048)
            )
            ir /= np.linalg.norm(ir)
            source = y[:, ch] if colour else y
            wet = signal.fftconvolve(source, ir)
            start = round((at + 0.036 + 0.011 * ch) * S)
            n = min(len(wet), len(x) - start)
            if n > 0:
                x[start : start + n, ch] += (0.146 if colour else 0.068) * wet[:n]
            if colour:
                continue
            for offset, g in ((0.372 + 0.009 * ch, 0.099), (0.741 + 0.019 * ch, 0.054)):
                start = round((at + offset) * S)
                n = min(len(y), len(x) - start)
                if n > 0:
                    x[start : start + n, ch] += g * y[:n]
