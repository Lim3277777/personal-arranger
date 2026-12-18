"""Procedural audition voices for a clean checkout. No recorded material."""

import numpy as np

S = 44100
NAMES = "tb fl cl ob hp tp ti cy gi bd cs vc vn vs va vt hn gl pf".split()


def drum(kind, variant=0):
    noise = np.random.default_rng(133 + variant)
    life = dict(
        kick=0.45,
        sn=0.32,
        rim=0.13,
        clap=0.21,
        openhat=0.62,
        ride=1.2,
        cy=1.8,
        bd=1.2,
        gi=0.8,
    )
    t = np.arange(round(S * life.get(kind, 0.36 if "tom" in kind else 0.14))) / S
    low = dict(kick=54, bd=43, sn=185, tomlo=95, tommid=137, tomhi=187, rim=466, gi=110)
    white = noise.normal(size=t.shape)
    air = np.diff(white, prepend=0) * np.exp(-6 * t / t[-1])
    if kind in low:
        f = low[kind] * (1 + noise.uniform(-0.008, 0.008))
        phase = 2 * np.pi * f * (t + 0.009 * (1 - np.exp(-100 * t)))
        y = np.sin(phase) * np.exp(-5 * t / t[-1]) + air * (
            0.29 if kind in ("sn", "rim") else 0.028
        )
    else:
        y = air * 0.24
    return np.repeat((y * np.minimum(t * 1600, 1))[:, None], 2, axis=1).astype("f")


def sustained(midi, seconds, bright=False):
    t = np.arange(round(S * seconds)) / S
    f = 440 * 2 ** ((midi - 69) / 12)
    w = 2 * np.pi * f * (t + 0.00008 * np.sin(31 * t))
    parts = range(1, min(13, int(0.45 * S / f) + 1))
    y = sum(
        np.sin(n * w + (1.25 if bright else 0)) * n ** (-0.83 if bright else -1.7)
        for n in parts
    )
    return np.column_stack((y, np.roll(y, 4))).astype("f")


def pitched(kind, midi, duration, velocity):
    if kind in {"bd", "cy", "gi"}:
        return drum(kind), 0
    percussive = kind in {"pf", "gl", "hp", "ti", "cs", "vs"}
    pre = min(0.07, duration * 0.14) if not percussive else 0.002
    tail = 0.19 if percussive else 0.12
    x = sustained(midi, pre + duration + tail, velocity > 0.88)
    t = np.arange(len(x)) / S
    env = np.minimum(t / max(0.001, pre), 1) * np.clip((t[-1] - t) / tail, 0, 1) ** 2
    if percussive:
        env *= np.exp(-t * (7 if kind in {"cs", "vs"} else 2.9))
    return x * env[:, None], pre
