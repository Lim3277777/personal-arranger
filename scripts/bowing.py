"""String phrase planner and player. CC1 crossfades real dynamics, CC11 shapes the phrase."""

import itertools
from functools import lru_cache
from pathlib import Path

import numpy as np
import phrasing as ph
import sound as fx
from ensemble import lim, strength
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d

S = fx.s
QUIET = Path(__file__).resolve().parents[1] / "assets/quiet"
KINDS = ("vn", "va", "vc")


def eligible(tr):
    return (
        tr.get("instrument") in KINDS
        and bool(tr.get("notes"))
        and all(ph.articulation(e, tr) == tr["instrument"] for e in tr["notes"])
    )


def plan(tr, beats, seconds, section, chair, amt=0.9):
    if not eligible(tr) or not 0 < amt <= 1 or not 0 < seconds <= 1800:
        raise ValueError("Select a sustained string part and depth in (0,1]")
    if tr.get("bow") or any(c in (1, 11) for _, c, v in tr.get("cc", [])):
        raise ValueError(
            "Existing performance protected. Start from an unphrased string part."
        )
    notes = sorted(tr["notes"])
    if any(e[0] < 0 or e[1] < 0.025 or e[0] + e[1] > seconds + 0.002 for e in notes):
        raise ValueError("Invalid duration")
    tr["notes"] = notes
    # Match top voices to top voices in adjacent chords. A re-bow, a release and a tie differ.
    clusters = ph.clusters(notes, 0.048)
    index = {id(n): j for j, n in enumerate(notes)}
    bow = [[0, 0] for e in notes]
    for a, b in itertools.pairwise(clusters):
        for x, y in zip(sorted(a, key=lambda e: -e[2]), sorted(b, key=lambda e: -e[2])):
            gap = y[0] - x[0] - x[1]
            step = abs(x[2] - y[2])
            if (
                not 0 < step <= 7
                or not -0.073 <= gap <= min(0.131, 0.28 * beats, 0.24 * x[1])
                or min(x[1], y[1]) < 0.188
            ):
                continue
            if any(
                x[0] < end and y[0] >= start
                for start, end in tr.get("flow", {}).get("rests", [])
            ):
                continue
            if any(x[0] < cut <= y[0] for cut in tr.get("bow_breaks", [])):
                continue
            if any(abs(y[0] - t) < 0.04 for t in section) and y[3] > x[3] + 14:
                continue
            blend = min(0.045 if step < 4 else 0.031, 0.16 * x[1], 0.16 * y[1])
            x[1] = round(min(seconds - x[0], y[0] - x[0] + blend), 6)
            bow[index[id(x)]][1] = round(blend, 6)
            bow[index[id(y)]][0] = round(blend, 6)
    tr["notes"] = sorted(notes)
    tr["bow"] = [bow[index[id(n)]] for n in tr["notes"]]
    # Independent phrase crests. Velocity articulates the attack, dynamics travel through the held pitch.
    att = {"vn": 0.58, "va": 0.49, "vc": 0.40}[tr["instrument"]]
    offset = (chair * 0.173) % 1
    peaks = []
    g = 0
    end = -10
    first = 0
    for group in clusters:
        t = group[0][0]
        if (
            t > end + 0.18
            or t - first >= beats * (7 + int(offset * 4))
            or any(abs(t - p) < 0.028 for p in section)
        ):
            g += 1
            first = t
        end = max(end, max(x[0] + x[1] for x in group))
        height = max(x[3] for x in group)
        peaks.append([g, t, end, height])
    cc = list(tr.get("cc", []))
    phase = offset * 6.28
    # Thirty-millisecond interpolation; remove repeated values before MIDI serialization.
    dyn = []
    ex = []
    for part in sorted({p[0] for p in peaks}):
        group = [x for x in peaks if x[0] == part]
        t0 = group[0][1]
        t1 = min(group[-1][2], seconds)
        if t1 - t0 < 0.02:
            continue
        apex = lim(att + 0.14 * np.sin(phase + part * 0.88), 0.26, 0.8)
        hh = np.array([h for j, t, b, h in group])
        tt = np.array([t for j, t, b, h in group])
        cut = round(min(1430, max(2, (t1 - t0) / 0.03)))
        t = np.linspace(t0, t1, cut + 1)
        u = (t - t0) / (t1 - t0)
        contour = PchipInterpolator(
            [0, apex * 0.58, apex, 0.88 + 0.11 * apex, 1],
            [-0.60, 0.47, 1.0, -0.22, -0.82],
        )(u)
        accent = np.interp(t, tt, hh)
        accent = gaussian_filter1d(accent, min(6, max(1, 0.15 * cut)))
        wave = np.sin(2.22 * t + phase) * 0.68 + np.sin(3.94 * t - 0.3 * phase) * 0.32
        # When a phrase ends inside the next one the new attack takes precedence.
        energy = amt * (14 * contour + 2.8 * wave + 3.4 * np.sin(phase + part * 1.27))
        drive = np.clip(19 + 0.68 * accent + energy, 26, 119)
        expr = np.clip(
            95
            + amt
            * (
                12 * contour
                + 3 * wave
                + 0.135 * (accent - 73)
                + 2 * np.cos(phase + t * 0.62)
            ),
            63,
            121,
        )
        for j, f in enumerate(t):
            secs = round(float(f), 5)
            for key, line, seq in [(1, drive, dyn), (11, expr, ex)]:
                v = strength(line[j])
                while seq and seq[-1][0] >= secs:
                    seq.pop()
                if not seq or v != seq[-1][-1] or j in (0, cut):
                    seq.append([secs, key, v])
    if not ex:
        raise ValueError("No playable phrase")
    tr["cc"] = sorted(cc + dyn + ex)
    tr["humanize"] = 0
    tr["bow_chair"] = chair
    anchor_sources(tr)
    return {
        "phrases": g,
        "legato": sum(bool(a) for a, b in bow),
        "cc1": len(dyn),
        "cc11": len(ex),
    }


def arrange(score, amount=0.9, selection=None):
    selected = (
        selection
        if selection is not None
        else [i for i, t in enumerate(score["tracks"], 1) if eligible(t)]
    )
    if not selected or any(i < 1 or i > len(score["tracks"]) for i in selected):
        raise ValueError("Check string instruments")
    sections = [m[1] for m in score.get("markers", [])]
    return {
        i: plan(
            score["tracks"][i - 1],
            60 / score["bpm"],
            score["duration"],
            sections,
            i,
            amount,
        )
        for i in selected
    }


@lru_cache(maxsize=128)
def layers(k, p):
    if k == "vn":
        opts = [(b, f) for b, f in fx.bank[k] if "_v2." in f.name]
    else:
        opts = fx.bank[k]
    if not opts:
        from palette import sustained

        return sustained(p, 3.5), sustained(p, 3.5, True)
    base, loud = min(opts, key=lambda r: abs(p - r[0]))
    soft = (loud.parent if k == "vn" else QUIET / k) / loud.name.replace(
        "_v3_", "_v1_"
    ).replace("_v2_", "_v1_").replace("_v2.", "_v1.")
    if not soft.is_file():
        raise ValueError(f"Missing soft layer: {soft.name}")
    return fx.resamp(soft, p, base), fx.resamp(loud, p, base)


def fragment(x, start, n):
    # Stay within the sustain and reflect only for a note longer than the recorded material.
    a = int(S * start)
    if len(x) - a < n:
        a = int(S * 0.23)
    y = x[a : a + n]
    if len(y) < n:
        y = np.pad(y, ((0, n - len(y)), (0, 0)), mode="reflect")
    return y / max(0.43, float(y.std()))


def anchor_sources(tr):
    """Keep the original sample offsets for surviving pitches after ties/deletions."""
    old = tr.get("bow_sources", {})
    anchors = {}
    for i, n in enumerate(tr["notes"]):
        key = f"{n[0]:.6f}/{n[2]}"
        anchors[key] = old.get(key, i)
    tr["bow_sources"] = anchors


def play(x, tr, events):
    if len(events) != len(tr["bow"]) or not eligible(tr):
        raise ValueError("Rebuild bow directions after editing pitches")
    curves = {}
    for cc in (1, 11):
        points = [(t, v) for t, j, v in tr["cc"] if j == cc]
        if not points or any(
            not 0 <= v <= 127 or not np.isfinite(t) for t, v in points
        ):
            raise ValueError("Invalid string controller")
        curves[cc] = tuple(zip(*sorted(points)))
    z = tr["bow_chair"]
    shift = 0.0
    for i, ((a, d, p, v, k, pan), (prev, nxt)) in enumerate(zip(events, tr["bow"])):
        if not 0 <= prev <= 0.07 or not 0 <= nxt <= 0.07:
            raise ValueError("Invalid bow blend")
        pre = prev if prev else min(d * 0.135, 0.075)
        fall = 0 if nxt else min(0.175, d * 0.24)
        size = round((d + pre + fall) * S)
        t = np.arange(size) / S
        abs_t = t + a - pre
        b1 = np.clip((np.interp(abs_t, *curves[1]) - 26) / 88, 0, 1)
        b2 = np.interp(abs_t, *curves[11]) / 100
        low, high = layers(k, p)
        variant = tr.get("bow_sources", {}).get(f"{a:.6f}/{p}", i)
        if type(variant) is not int or not 0 <= variant < 1000000:
            raise ValueError("Invalid bow sample index")
        start = 0.38 + 0.59 * (0.5 + 0.5 * np.sin(variant * 2.28 + z))
        y = (
            fragment(low, start, size) * np.cos(b1 * np.pi / 2)[:, None]
            + fragment(high, start * 0.83, size) * np.sin(b1 * np.pi / 2)[:, None]
        )
        attack = 2 * prev if prev else min(0.165, d * 0.31)
        release = 2 * nxt if nxt else min(d * 0.37, 0.245)
        # Equal-power overlap centered on the new pitch, both sides of the same bow.
        A = np.sin(np.pi * 0.5 * np.minimum(1, t / attack))
        B = np.sin(np.pi * 0.5 * np.clip((t[-1] - t) / release, 0, 1))
        if not prev:
            A = A**1.58
        if not nxt:
            B = B**1.56
        env = (A * B * b2 * (0.825 + 0.32 * b1)).astype("f")
        # One amplitude law for the velocity and the bow, avoiding a double fade.
        # Shift the complete connected gesture. Never separate a pair of tied bows.
        if not prev:
            shift = min(max(0.0, a - pre), float(tr.get("bow_lead_ms", 0)) / 1000)
            if not 0 <= shift <= 0.045:
                raise ValueError("Check bow pre-roll")
        fx.put(
            x, a - pre - shift, (y * env[:, None]).astype("f"), (v / 90) ** 0.84, pan
        )
