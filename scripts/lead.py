"""Continuous bends, separate left-hand contacts and a dynamic, band-limited amp."""

from pathlib import Path
from functools import lru_cache
import json
import numpy as np
import scipy.signal as sig
from scipy.ndimage import uniform_filter1d
import soundfile as sf
import sound as fx
import performance as perf
import musicians

S = fx.s
LIB = Path(__file__).with_name("green")


def enable(tr):
    if tr.get("string_lines"):
        raise ValueError("This track already contains grouped guitar strokes")
    if tr.get("amp") != "lead" or "audio" in tr:
        raise ValueError("Choose a monophonic electric lead")
    draft = dict(tr)
    stats = perf.enable_touch(draft)
    if stats["mode"] != "strokes" or any(
        perf._kind(n, tr) not in ("bend", "lead", "slide", "release")
        for n in tr["notes"]
    ):
        raise ValueError("Expected a single-note lead part")
    stats["finger_contacts"] = sum(
        m in ("hammer", "pull") for g in draft["flow"]["strokes"] for m in g["moves"]
    )
    stats["changed"] = not tr.get("lead_di", False)
    tr.update(flow=draft["flow"], guitar_touch=True, lead_di=True)
    return stats


@lru_cache(None)
def index():
    return json.loads((LIB / "index.json").read_text())["samples"]


@lru_cache(80)
def take(key):
    x, r = sf.read(LIB / (key + ".flac"))
    assert r == S
    x = fx.filt(x, 75, "highpass").astype(float)
    if key.startswith("lift"):
        return x / max(abs(x).max(), 1e-6), 0
    # Level the different pickups slowly. Retain the transient and natural decay.
    env = np.sqrt(np.maximum(1e-12, uniform_filter1d(x * x, round(0.085 * S))))
    base = np.median(env[1800:8000])
    x /= base**0.29 * np.maximum(0.12 * base, env) ** 0.71
    return x, index()[key][0]


def closest(k, p):
    return min(
        (int(q.split("-")[1]) for q in index() if q.startswith(k + "-")),
        key=lambda n: abs(n - p),
    )


def play_sample(k, target, p):
    root = closest(k, target)
    x, dev = take(f"{k}-{root}")
    speed = np.exp2((p - root - dev) / 12)
    pos = np.cumsum(speed) - speed
    if pos[-1] >= len(x) - 1:
        # Stable, phase-correlated loop only on unusually long holds.
        a = int(0.58 * S)
        w = int(0.065 * S)
        ref = x[a : a + w]
        z = x[int(0.96 * S) : int(1.6 * S)]
        ss = np.r_[0, np.cumsum(z * z)]
        end = int(0.96 * S) + np.argmax(
            sig.correlate(z, ref, "valid", method="fft")
            / np.sqrt(np.maximum(1e-8, ss[w:] - ss[:-w]))
        )
        x = x[: end + w].copy()
        x[end:] += np.sin(np.linspace(0, np.pi / 2, w)) ** 2 * (ref - x[end:])
        mask = pos >= len(x)
        pos[mask] = a + w + (pos[mask] - len(x)) % (end - a)
        x = np.r_[x, x[a + w]]
    return np.interp(pos, np.arange(len(x)), x)


def gesture(es, g, kind, tail):
    start = es[0][0]
    d = es[-1][0] + es[-1][1] - start
    t = np.arange(max(2, round((d + tail) * S))) / S

    def ease(a, w):
        u = np.clip((t - a) / w, 0, 1)
        return u * u * (3 - 2 * u)

    p = np.full_like(t, float(es[0][2]))
    v = np.full_like(t, es[0][3] / 90.0)
    if kind in ("slide", "bend", "release"):
        r = ease(0.01, min(0.52 * es[0][1], 0.063 if kind == "slide" else 0.158))
        p -= (2 if kind != "release" else -2) * (1 - r) ** 1.35
    layers = [
        (
            0,
            "hard"
            if g.get("layer_velocity", es[0][3])
            + 4 * (g["rep"] % 2)
            - 6 * g["connected"]
            >= 79
            else "soft",
            es[0][2],
        )
    ]
    for j, m in enumerate(g["moves"][1:], 1):
        n = es[j]
        prev = es[j - 1]
        a, w = perf.transition(es, j, m)
        at = n[0] - start
        delta = n[2] - prev[2]
        if m in ("hammer", "pull"):
            # The finger strikes/releases the fret. Old string rings under the
            # short left-hand attack. No ascending synthesizer pitch ramp here.
            layers.append((at, "finger", n[2]))
            p += delta * (t >= at)
        else:
            if m == "slide":
                w = min(w, 0.024 + 0.008 * abs(delta))
                u = ease(at - 0.81 * w, w)
                u -= (
                    0.68 * np.sin(2 * np.pi * u * abs(delta)) / (2 * np.pi * abs(delta))
                )
            else:
                u = ease(a - start, w)
                u = 1 - (1 - u) ** 1.45 if m == "bend" else u**1.35
            p += delta * u
        v += (n[3] - prev[3]) / 90 * ease(at - 0.043, 0.113)
    p += musicians.finger(t, es, g, False)
    y = np.zeros_like(t)
    for j, (at, k, key) in enumerate(layers):
        i = round(at * S)
        stop = layers[j + 1][0] if j + 1 < len(layers) else t[-1] + 1
        edge = round(stop * S)
        width = min(round(0.021 * S), max(2, (edge - i) // 3))
        z = min(len(t), edge + width)
        pitch = p[i:z].copy()
        if edge < z:
            pitch[edge - i :] = pitch[edge - i - 1]
        val = play_sample(k, key, pitch)
        u = t[i:z] - at
        if j:
            w = min(
                round(0.021 * S),
                max(2, (i - round(layers[j - 1][0] * S)) // 3),
                len(val),
            )
            angle = np.linspace(0, np.pi / 2, w)
            y[i : i + w] *= np.cos(angle)
            val[:w] *= np.sin(angle)
            val *= 0.96 - 0.32 * np.exp(-21 * u)
        val *= 0.68 + 0.32 * np.exp(-1.7 * u)
        y[i:z] += val
    atk = min(0.33 * d, 0.012 if g["connected"] else 0.0035 + 0.001 * g["up"])
    rel = tail + min(
        0.31 * es[-1][1],
        0.006
        if g["handoff"]
        else {"damp": 0.039, "touch": 0.058, "ring": 0.33}[g["stop"]],
    )
    fade = np.sin(0.5 * np.pi * np.clip((t[-1] - t) / max(0.001, rel), 0, 1))
    y *= np.sin(0.5 * np.pi * np.clip(t / atk, 0, 1)) * fade ** (
        1 if g["handoff"] else 2
    )
    if not g["handoff"] and tail > 0.035:
        noise, _ = take(f"lift-{closest('lift', es[-1][2])}")
        i = int(max(0, d - 0.008) * S)
        n = min(len(y) - i, len(noise))
        y[i : i + n] += (
            0.055
            * noise[:n]
            * np.sin(np.pi * np.clip(np.arange(n) / (0.004 * S), 0, 1) * 0.5)
            * fade[i : i + n]
        )
    return (0.35 * y * v**0.83).astype("f")


def amp(x):
    # Keep pick dynamics through one asymmetric soft stage. Continuous filters
    # across blocks, independent of stereo channel count.
    x = fx.filt(fx.filt(x, 95, "highpass"), 3900)
    out = np.zeros_like(x)
    for a in range(0, len(x), 4 * S):
        b = min(len(x), a + 4 * S)
        start = max(0, a - 96)
        block = x[start : b + 96]
        if not block.any():
            continue
        u = sig.resample_poly(block, 2, 1, axis=0)
        z = np.tanh(2.14 * u + 0.10) - np.tanh(0.10)
        out[a:b] = sig.resample_poly(z, 1, 2, axis=0)[a - start : b - start]
    y = fx.filt(fx.filt(out, 94, "highpass"), 4150, order=4)
    return (
        y
        + 0.16 * fx.filt(y, [270, 900], "bandpass")
        - 0.09 * fx.filt(y, [2150, 3650], "bandpass")
    )


def settle(x, tr):
    """Follow local energy only around a left-hand change, never across a rest."""
    for g, ns, _ in perf.groups(tr):
        for a, b, m in zip(ns, ns[1:], g["moves"][1:]):
            radius = round(S * min(0.074, 0.42 * a[1], 0.42 * b[1]))
            i = round(b[0] * S)
            if radius < 500 or i < radius or i + radius > len(x):
                continue
            y = x[i - radius : i + radius]
            power = (
                np.mean(y.astype(float) ** 2, axis=1)
                if y.ndim == 2
                else y.astype(float) ** 2
            )
            env = np.maximum(1e-8, uniform_filter1d(power, round(S * 0.007)))
            side = radius // 3
            a1, b1 = np.median(env[:side]), np.median(env[-side:])
            if min(a1, b1) < 1e-6:
                continue
            u = np.linspace(-1, 1, len(y))
            line = np.interp(u, [-0.66, 0.66], [a1, b1])
            gain = np.clip(10 * np.log10(line / env) * 0.86, -4.3, 3.4) * np.clip(
                (1 - abs(u)) * 2.5, 0, 1
            )
            gain = 10 ** (uniform_filter1d(gain, round(0.005 * S)) / 20)
            y *= gain[:, None] if y.ndim == 2 else gain
