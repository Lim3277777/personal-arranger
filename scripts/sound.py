import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import scipy.signal as sg
import soundfile as sf

s = 44100
N = 0
rng = np.random.default_rng(305)


def blank():
    return np.zeros((N, 2), np.float32)


def filt(x, f, kind="lowpass", order=2):
    return sg.sosfilt(
        sg.butter(order, f, fs=s, output="sos", btype=kind), x, axis=0
    ).astype("f")


def put(x, t, y, level=1, pan=0):
    i = round(t * s)
    j = min(len(x), i + len(y))
    if j <= i or j < 1:
        return
    y = y[max(0, -i) : j - i]
    if y.ndim == 1:
        y = y[:, None]
    x[max(0, i) : j] += y * (level * np.sqrt(np.array([1 - pan, 1 + pan], dtype="f")))


def clock(d):
    return np.arange(int(d * s), dtype="f") / s


def gate(t, a=0.01, r=0.03):
    return np.sin(1.5708 * np.clip(np.minimum(t / a, (t[-1] - t) / r), 0, 1)) ** 2


def amp(x, points):
    t, v = zip(*points)
    for i in range(0, len(x), s * 4):
        y = x[i : i + s * 4]
        y *= np.interp((i + np.arange(len(y))) / s, t, v).astype("f")[:, None]
    return x


def level(x):
    return np.sqrt((x[: len(x) // 4410 * 4410].reshape(-1, 8820) ** 2).mean(1))


def balance(x, target, clip=True):
    if np.max(abs(x)) < 1.0e-5:
        raise ValueError("Silent track")
    g = 10 ** (target / 20) / (np.quantile(level(x)[level(x) > 1.0e-6], 0.965) + 1e-8)
    x *= g
    if clip and np.max(abs(x)) > 0.83:
        x[:] = np.tanh(x)
    return x


def room(x, wet=0.24, rt=2.6, pre=0.024):
    for c in [0, 1]:
        t = clock(rt)
        h = (
            rng.standard_normal(len(t), dtype="f")
            * np.exp(-6.91 * t / rt)
            * np.minimum(1, t / 0.045)
        )
        h = filt(h, 6600)
        h /= np.linalg.norm(h)
        h = np.pad(h, (round(pre * s), 0))
        for q, r in zip([0.018, 0.036, 0.055, 0.071], [0.24, -0.15, 0.16, 0.08]):
            h[int((q + c * 0.005) * s)] += r
        w = sg.oaconvolve(x[:, c] * 0.71 + x[:, 1 - c] * 0.29, h)[:N]
        x[:, c] += wet * w
    return x


def delay(x, seconds=0.375, wet=0.14):
    for j in range(3, 0, -1):
        n = round(seconds * j * s)
        x[n:] += x[:-n, :: (-1 if j % 2 else 1)] * (wet * 0.44 ** (j - 1))
    return x


from collections import defaultdict

ASSETS = Path(__file__).resolve().parents[1] / "assets"
import palette

bank = defaultdict(list, {k: [] for k in palette.NAMES})
for f in sorted((ASSETS / "samples").glob("*/*.wav")):
    k = f.parent.name
    if k not in {
        "tb",
        "fl",
        "cl",
        "ob",
        "hp",
        "tp",
        "ti",
        "cy",
        "gi",
        "bd",
        "cs",
        "vc",
        "vn",
        "vs",
        "va",
        "vt",
        "hn",
        "gl",
        "pf",
    } or (k == "cy" and "FX" in f.name):
        continue
    q = re.search("_([A-G]#?[0-9])", f.name)
    if q:
        n = q[1]
        p = 12 * (int(n[-1]) + (1 if k in ("pf", "hp") else 2)) + [
            "C",
            "C#",
            "D",
            "D#",
            "E",
            "F",
            "F#",
            "G",
            "G#",
            "A",
            "A#",
            "B",
        ].index(n[:-1])
    else:
        p = 0
    if k == "ti":
        p = [0, 29.8, 34.3, 37.35, 40.5, 42.2][int(f.name[7])]
    bank[k].append((p, f))


@lru_cache(None)
def read(f):
    k = f.parent.name
    x, sr = sf.read(f, always_2d=True, dtype="float32")
    x = x[: int(sr * 8)]
    if sr != s:
        import soxr

        x = soxr.resample(x, sr, s)
    if x.shape[1] == 1:
        x = np.repeat(x, 2, axis=1)
    x = filt(x, 39 if k not in ["bd", "gi"] else 26, "highpass")
    rms = level(x)
    r = np.quantile(rms, 0.83) if k in ["vn", "va", "vc", "hn", "vt"] else rms.max()
    x = x / (r + 1e-8)
    q = np.where(np.max(abs(x), axis=1) > 0.105)[0]
    return x[max(0, int(q[0]) - 220) :] if len(q) else x


@lru_cache(260)
def resamp(f, p, base):
    x = read(f)
    u = 2 ** ((p - base) / 12)
    if p == base:
        return x
    import soxr

    return soxr.resample(x, s * u, s)


def sample(k, p, d, v):
    opts = bank[k]
    if not opts:
        return palette.pitched(k, p, d, v)
    if k in ["vn", "hn"]:
        opts = [
            (b, f)
            for b, f in opts
            if (
                "_v1"
                if k == "vn" and v < 0.56
                else "_v3"
                if k == "hn" and v > 0.88
                else "_v2"
            )
            in f.name
        ]
    if k == "gi" and v < 0.58:
        opts = [a for a in opts if "mf" in a[1].name or "pp" in a[1].name]
    base, f = (
        opts[rng.integers(len(opts))]
        if k in ["gi", "bd", "cy"]
        else min(opts, key=lambda a: abs(a[0] - p) + rng.uniform(0, 0.4))
    )
    y = resamp(f, p if base else base, base)
    if k in ("vn", "va", "vc", "vt", "hn", "fl", "cl", "ob", "tp", "tb"):
        z = int(s * rng.uniform(0.31, 0.73))
        pre = min(0.15, 0.21 * d)
        rel = min(0.32, d * 0.28)
        target = int(s * (d + pre + rel))
        if len(y) - z < target:
            z = 0
        y = y[z : target + z]
        if len(y) < target:
            part = y[: int(0.74 * len(y))]
            y = np.tile(
                np.concatenate([part, part[::-1]]), (1 + target // (2 * len(part)), 1)
            )[:target]
        t = clock(len(y) / s + 0.00001)[: len(y)]
        swell = 0.78 + 0.22 * np.sin(np.pi * t / t[-1]) + 0.045 * np.sin(3.65 * t)
        env = gate(t, pre * 1.66, rel * 1.45) * swell
        if len(y) > s * 0.5:
            y = y / max(0.48, y.std())
        return y * env[:, None], pre
    dur = {
        "vs": 0.42,
        "cs": 0.44,
        "gl": 3.68,
        "hp": min(d + 0.75, 2.3),
        "ti": min(d + 0.58, 2.7),
        "pf": d + 0.27,
        "cy": 5,
        "bd": 2.6,
        "gi": 1.3,
    }[k]
    y = y[: int(dur * s)]
    t = np.arange(len(y), dtype="f") / s
    return y * gate(t, 0.002, min(t[-1] * 0.52, 0.49))[:, None], 0.005


def synth(k, p, d):
    f = 440 * 2 ** ((p - 69) / 12)
    t = clock(d + (0.23 if k == "arp" else 0.44 if k == "pad" else 0.04))
    tau = 2 * np.pi * t
    ph = f * tau
    noise = lambda: rng.standard_normal(len(t), dtype="f")
    if k == "low":
        y = (np.sin(ph) + 0.22 * np.sin(2 * ph) + 0.13 * np.sin(3 * ph)) * (
            0.86 - 0.14 * np.cos(2 * tau)
        )
        return y * gate(t, 0.047, 0.089)
    if k == "arp":
        return (
            (
                np.sin(ph + 1.25 * np.sin(ph * 2.002) * np.exp(-11 * t))
                + 0.3 * np.sin(2.004 * ph)
            )
            * np.exp(-6.2 * t)
            * gate(t, 0.021, 0.13)
        )
    if k == "pad":
        return np.stack(
            [
                (
                    0.5 * np.sin(ph * r + 0.25 * np.sin(0.31 * tau))
                    + 0.4 * np.sin(ph / r)
                    + 0.12 * np.sin(2.003 * ph)
                    + 0.13 * np.sin(3.002 * ph)
                )
                * gate(t, 0.42, 0.56)
                for r in [0.996, 1.003]
            ],
            axis=1,
        )
    if k == "kick":
        return (
            (
                np.sin(2 * np.pi * (47 * t + 3.55 * (1 - np.exp(-39 * t))))
                + 0.14 * noise() * np.exp(-144 * t)
            )
            * np.exp(-7.1 * t)
            * gate(t, 0.0015, 0.03)
        )
    if k == "sn":
        return (
            0.32 * np.sin(185 * tau) * np.exp(-18 * t)
            + filt(noise(), [650, 10300], "bandpass") * 0.7 * np.exp(-13 * t)
        ) * gate(t, 0.0015, 0.06)
    if k == "hat":
        return filt(noise(), 8100, "highpass") * np.exp(-34 * t) * gate(t, 0.001, 0.032)
    if k == "rise":
        a = np.clip(t / (d * 0.8), 0, 1)
        return (
            (
                filt(noise(), [590, 8000], "bandpass")
                + 0.31 * np.sin(245 * tau + 166 * t * t)
                + 0.12 * np.sin(544 * tau + 329 * t * t)
            )
            * a**2
            * gate(t, 0.19, 1.15)
        )
    if k == "fall":
        return (
            (
                0.6 * np.sin(2 * np.pi * (36.7 * t + 7.1 * (1 - np.exp(-4 * t))))
                + filt(noise(), 450) * 2.1
            )
            * np.exp(-0.79 * t)
            * gate(t, 0.018, 1.1)
        )


mult = {
    "cs": 1,
    "vs": 0.82,
    "vt": 0.47,
    "pf": 1,
    "gl": 0.31,
    "kick": 1.7,
    "sn": 0.84,
    "hat": 0.43,
    "bd": 0.68,
    "cy": 0.41,
    "gi": 0.61,
    "pad": 1,
    "arp": 0.64,
    "fall": 1.3,
    "rise": 0.69,
}
