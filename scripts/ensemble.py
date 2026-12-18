"""Phrase-aware rhythm section. Work on a new score, never an earlier recording."""

import json
import math
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
import phrasing as ph
import sound as fx
import soundfile as sf
import soxr

ASSETS = Path(__file__).resolve().parents[1] / "assets"
S = fx.s
ROLE = {
    **dict.fromkeys(
        [
            "kick",
            "hat",
            "sn",
            "bd",
            "cy",
            "gi",
            "closedhat",
            "pedhat",
            "openhat",
            "rim",
            "ride",
            "tomhi",
            "tomlo",
            "tommid",
        ],
        "drums",
    ),
    **dict.fromkeys(["low", "finger", "upright"], "bass"),
    **dict.fromkeys(["pf", "ep"], "keys"),
    **dict.fromkeys(
        [
            "lead",
            "glass",
            "power",
            "mute",
            "double",
            "swell",
            "clean",
            "slide",
            "bend",
            "release",
        ],
        "guitar",
    ),
}


def role(tr):
    return tr.get("chair") or ROLE.get(tr.get("instrument"), "other")


def four(score):
    members = defaultdict(list)
    for i, tr in enumerate(score["tracks"], 1):
        if role(tr) in ("drums", "keys", "bass", "guitar"):
            members[role(tr)].append(i)
    return dict(members)


@lru_cache(None)
def library():
    return json.loads((ASSETS / "groove/feel.json").read_text())


def lim(x, low, high):
    return min(high, max(low, x))


def strength(x):
    return round(lim(x, 1, 127))


def feel(score, profile="soft", amount=0.8, swaps=None):
    """Share a pulse across instruments, keeping the singer and the electronic clock fixed."""
    if score.get("rhythm_pass"):
        raise ValueError("Already phrased. Start from the source for a different feel.")
    if not 0 <= amount <= 1 or profile not in library():
        raise ValueError("Check feel 0–1 and profile")
    if score.get("meter", [4, 4]) != [4, 4]:
        raise ValueError("The GMD profiles require 4/4")
    if not 5 < score["bpm"] <= 480 or not 1 <= score["duration"] <= 1800:
        raise ValueError("Check grid")
    changes = {0.0: profile}
    for at, p in swaps or []:
        if not 0 <= at < score["duration"] or p not in library():
            raise ValueError("Check section")
        changes[at] = p
    times = sorted(changes)
    n = 60 / score["bpm"]
    scale = min(n, 0.58)
    rng = np.random.default_rng(int(score.get("seed", 0)) + 1509)
    # A drummer's hand and foot drift together. A bar has a direction, not independent errors.
    knots = np.arange(0, score["duration"] + n * 4, n * 2)
    motion = rng.normal(0, 0.005, len(knots))

    def shape(a):
        idx = max(0, np.searchsorted(times, a + 0.001, side="right") - 1)
        sec = times[idx]
        end = times[idx + 1] if idx + 1 < len(times) else score["duration"]
        step = round(2 * a / n)
        phrase = ((step - round(2 * sec / n)) % 32) / 32
        pull = min(1, max(0, (a - end + 3 * n) / (3 * n)))
        nod = math.sin(math.pi * phrase)
        sway = np.interp(a, knots, motion) + 0.009 * pull - 0.004 * nod
        return (
            library()[changes[sec]]["grid"],
            step % 8,
            scale * amount * sway,
            amount * (0.073 * nod - 0.087 * pull - 0.022),
        )

    def move(e, dt, weight, tr, keep=True):
        old, d = e[:2]
        t = max(0, old + dt)
        end = old + d if keep else t + d
        for a, b in tr.get("flow", {}).get("rests", []):
            if old >= b - 0.00001:
                t = max(b, t)
            if old < a:
                end = min(end, a)
        end = min(end, score["duration"])
        if end - t < 0.0251:
            return
        e[0] = round(t, 6)
        e[1] = round(end - t, 6)
        e[3] = strength(e[3] * weight)

    feet = {}
    for tr in score["tracks"]:
        if role(tr) != "drums" or "audio" in tr:
            continue
        tr["humanize"] = 0
        flow = tr.setdefault("flow", {})
        flow.update(kit=True, live_kit=True)
        for e in sorted(tr["notes"]):
            a = e[0]
            k = ph.articulation(e, tr)
            family = {
                "kick": "kick",
                "sn": "sn",
                "hat": "hat",
                "closedhat": "hat",
                "openhat": "hat",
                "pedhat": "hat",
            }.get(k)
            if not family:
                continue
            grid, i, base, arc = shape(a)
            row = grid[family][i]
            dt_bias = (
                lim(row[1], -0.038, 0.038) * 0.18 + lim(row[2], -0.034, 0.034) * 0.51
            )
            personal = lim(rng.normal(), -1.4, 1.4)
            # keep quantized synth stream and written rests intact
            phase = scale * (dt_bias + 0.22 * min(0.06, row[4]) * personal)
            w = (
                1
                + arc
                + amount
                * (
                    0.36 * lim(row[3] - 1, -0.46, 0.36)
                    + min(0.60, row[5]) * rng.normal(0, 0.146)
                )
            )
            if family == "kick":
                delta = base + 0.52 * phase * amount
                w = 1 + (w - 1) * 0.6
            elif family == "sn":
                delta = base + 0.82 * phase * amount
                w *= 1 + amount * (0.045 if e[3] > 65 else -0.055)
            else:
                delta = base + phase * amount
                w *= 1 + amount * (
                    (0.06 if i in (0, 4) else -0.135 if i % 2 else -0.055)
                    + 0.041 * personal
                )
            move(
                e,
                lim(delta, -min(0.016, n * 0.045), min(0.016, n * 0.045)),
                lim(w, 0.58, 1.32),
                tr,
                False,
            )
            if family == "kick":
                feet[round(a / n * 4)] = e[0]
        tr["notes"].sort()
    for tr in score["tracks"]:
        if not tr.get("notes") or "audio" in tr:
            continue
        k = role(tr)
        if k == "bass":
            tr["humanize"] = 0
            for e in tr["notes"]:
                a = e[0]
                _, i, base, arc = shape(a)
                foot = feet.get(round(a / n * 4))
                if foot is not None and abs(a - foot) < 0.035:
                    dt = amount * (
                        foot - a + 0.005 + float(rng.uniform(-0.0025, 0.0035))
                    )
                else:
                    dt = base + amount * float(rng.normal(0.004, 0.002))
                move(e, dt, 1 + arc + amount * (0.018 if i == 0 else -0.085), tr)
            tr["notes"].sort()
            for a, b in zip(tr["notes"], tr["notes"][1:]):
                if b[0] - a[0] > 0.06:
                    a[1] = round(min(a[1], b[0] - a[0] - 0.004), 6)
        if k == "keys" or (k == "guitar" and tr.get("amp") == "crunch"):
            keys = k == "keys"
            tr["humanize"] = 0
            for group in ph.clusters(tr["notes"], 0.065 if keys else 0.034):
                t = group[0][0]
                _, i, base, arc = shape(t)
                width = lim(
                    (0.010 if keys else 0.008)
                    * rng.uniform(0.56, 1.63)
                    * (1.14 if i % 4 else 0.84),
                    0.004,
                    0.017,
                )
                dt = base + amount * float(rng.normal(0.002 if keys else 0.001, 0.003))
                direction = (
                    1
                    if keys or i % 4 == 0 or ph.articulation(group[0], tr) == "mute"
                    else -1
                )
                by = sorted(group, key=lambda u: direction * u[2])
                for j, e in enumerate(by):
                    if keys:
                        offset = (
                            dt + (e[0] - t) * amount * (width / 0.011 - 0.95) * 0.55
                        )
                        w = (
                            1
                            + arc
                            + amount
                            * (
                                (
                                    0.089
                                    if j == len(by) - 1
                                    else -0.105
                                    if j > 0
                                    else -0.04
                                )
                                + rng.normal(0, 0.028)
                            )
                        )
                    else:
                        offset = dt + amount * (
                            j * width + (0.001 * rng.normal() if j else 0) - (e[0] - t)
                        )
                        w = (
                            1
                            + arc
                            + amount * (0.039 - 0.041 * j + rng.normal(0, 0.034))
                        )
                    move(e, offset, w, tr)
            tr["notes"].sort()
    score["rhythm_pass"] = {
        "profile": profile,
        "amount": amount,
        "sections": sorted(changes.items()),
        "basis": "groove-v1.0.0 MIDI timing and velocity summaries",
        "sources": four(score),
    }
    return score["rhythm_pass"]


# Only original, hash-verified multi-samples kept in assets. Alternate recordings by hand.
@lru_cache(maxsize=96)
def shot(f):
    x, sr = sf.read(f, always_2d=True, dtype="float32")
    if sr != S:
        x = soxr.resample(x, sr, S)
    peak = np.max(abs(x))
    if peak < 0.0001:
        raise ValueError("Empty drum sample")
    idx = max(0, np.argmax(np.max(abs(x), axis=1) > 0.046 * peak) - round(0.0015 * S))
    x = x[idx:]
    rms = np.sqrt(np.mean(x[: int(0.080 * S)] ** 2))
    return x / max(rms, peak / 11)


@lru_cache(maxsize=32)
def take_list(name, layer):
    paths = sorted((ASSETS / "salamander").glob(f"{name}_OH_{layer}_*.flac"))
    if not paths:
        raise ValueError(f"Missing kit layer {name} {layer}")
    return paths


ACOUSTIC = (
    "kick",
    "sn",
    "hat",
    "rim",
    "tomlo",
    "tommid",
    "tomhi",
    "pedhat",
    "openhat",
    "closedhat",
)


class Kit:
    def __init__(self, events):
        self.count = Counter()
        self.hats = {}
        close = 1e6
        for t, d, p, v, k, pan in reversed(events):
            if k not in ("hat", "pedhat", "openhat", "closedhat"):
                continue
            self.hats[t] = min(close - t if close > t else d, 0.72)
            close = t

    def note(self, k, t, d, v):
        bound = None
        if k == "kick":
            name = "kick"
            layer = "P" if v < 64 else "F" if v < 100 else "FF"
            level = 0.275
        elif k == "sn":
            name = "snare"
            layer = "Ghost" if v < 38 else "MP" if v < 68 else "F" if v < 94 else "FF"
            level = 0.334
        elif k in ("tomlo", "tommid", "tomhi"):
            name = "loTom" if k == "tomlo" else "hiTom"
            layer = (
                ("PP" if name == "loTom" else "P")
                if v < 50
                else ("MP" if name == "loTom" else "F")
                if v < 88
                else "FF"
            )
            level = 0.32
        elif k == "rim":
            name = "snareStick"
            layer = "F"
            level = 0.265
        elif k == "pedhat":
            name = "hihatFoot"
            layer = "MP"
            level = 0.125
        else:
            name = "hihatClosed"
            if k == "openhat":
                name = "hihatOpen"
            if k == "hat" and v >= 63 and self.hats[t] < 0.39:
                name = "hihatSemiOpen1"
            if k == "hat" and v >= 76:
                name = "hihatSemiOpen3"
            layer = "FF" if name == "hihatOpen" and v > 92 else "F" if v >= 54 else "P"
            level = 0.156 if name == "hihatClosed" else 0.179
            bound = self.hats[t] if name != "hihatClosed" else None
        count = self.count[name, layer]
        self.count[name, layer] += 1
        if (ASSETS / "salamander").is_dir():
            pool = take_list(name, layer)
            y = shot(pool[count % len(pool)])
        else:
            from palette import drum

            y = drum(k, count % 8) * 2.7
        if bound is not None:
            y = y[: max(32, round(S * bound))]
        if k == "tommid":
            y = soxr.resample(y, S * 0.88, S)
        time = np.arange(len(y)) / S
        fade = (
            0.038
            if k in ("hat", "openhat", "closedhat", "kick")
            else min(0.32, len(y) / S * 0.32)
        )
        y = y * (level * fx.gate(time, 0.00035, min(fade, time[-1] * 0.55)))[:, None]
        if k == "kick":
            # A small, phase-continuous electronic sub under the recorded drum.
            a = np.exp(-8 * time) * np.sin(
                2 * np.pi * (47 * time + 1.02 * (1 - np.exp(-34 * time)))
            )
            y = 0.84 * y + 0.16 * (a * fx.gate(time, 0.003, 0.045))[:, None]
        return y.astype("f")


def core_view(s):
    import copy

    out = copy.deepcopy(s)
    members = four(out)
    missing = {"drums", "bass", "guitar", "keys"} - members.keys()
    if missing:
        raise ValueError("Missing rhythm section: " + ", ".join(sorted(missing)))
    kept = []
    for i, tr in enumerate(out["tracks"], 1):
        if role(tr) in members and (
            not out.get("band_indices") or i in out["band_indices"]
        ):
            tr["take_seed"] = tr.get("take_seed", i - 1)
            kept.append(tr)
    out["tracks"] = kept
    out["title"] += " 四大件"
    out.pop("story", None)
    return out


def report(score):
    grid = 60 / score["bpm"]
    width = grid * 16
    hats = defaultdict(list)
    all_cc = {}
    goals = []
    feet = []
    bass = []
    sw = []
    for tr in score["tracks"]:
        k = role(tr)
        for e in tr.get("notes", []):
            typ = ph.articulation(e, tr)
            if typ in ("hat", "pedhat", "openhat", "closedhat", "kick", "sn"):
                unit = round(e[0] / grid * 4)
                hats[typ, unit // 64].append((unit % 64, e[3]))
                if typ == "kick":
                    feet.append(e[0])
            if k == "bass":
                bass.append(e[0])
        if tr.get("amp") == "crunch":
            sw.extend(
                round(1000 * (g[-1][0] - g[0][0]), 1)
                for g in ph.clusters(tr["notes"])
                if len(g) > 1
            )
        if tr.get("bow"):
            c = Counter(j for _, j, v in tr.get("cc", []))
            all_cc[tr["name"]] = {
                "cc1": c[1],
                "cc11": c[11],
                "joins": sum(bool(a[0]) for a in tr["bow"]),
            }
    dup = []
    for (k, j), ev in hats.items():
        other = hats.get((k, j - 1), [])
        if len(ev) >= 3 and other:
            same = len(set(ev) & set(other)) / max(len(ev), len(other))
            if same > 0.75:
                dup.append([k, j * width, round(same, 2)])
    for t in bass:
        delta = min([t - x for x in feet], key=abs, default=99)
        if abs(delta) < 0.06:
            goals.append(delta * 1000)
    return {
        "roles": four(score),
        "repeated_accent_blocks": dup[:30],
        "repeats": len(dup),
        "distinct_strum_widths": len(set(sw)),
        "kick_bass_pairs": len(goals),
        "bass_lag_ms": round(float(np.median(goals)), 2) if goals else None,
        "strings": all_cc,
    }


def room(x, tr, params):
    """Distribute an identical linear stereo return to the contributing stems."""
    saved = fx.rng
    try:
        fx.rng = np.random.default_rng(params["room_seed"])
        fx.room(
            x,
            tr.get("room", 0.16),
            params.get("decay", 1.96),
            params.get("predelay", 0.024),
        )
    finally:
        fx.rng = saved


def drum_bus(stems, rows, score, mix):
    """Linked RMS detector. Apply the same gain reduction to every drum stem, preserving their sum."""
    indices = [
        i
        for i, tr in enumerate(score["tracks"])
        if role(tr) == "drums"
        and tr.get("flow", {}).get("live_kit")
        and not tr.get("muted")
    ]
    if not indices:
        return {}
    bus = np.zeros_like(mix)
    for i in indices:
        bus += sf.read(stems / rows[i]["file"], dtype="float32")[0]
    block = 128
    p = np.mean(bus**2, axis=1)
    p = np.pad(p, (0, (-len(p)) % block))
    level = 10 * np.log10(1.0e-12 + np.mean(p.reshape(-1, block), axis=1))
    threshold = float(score["ensemble"].get("threshold_db", -21))
    if not -44 <= threshold <= 0:
        raise ValueError("Check drum threshold")
    target = np.minimum(4, np.logaddexp(0, (level - threshold) * 0.6) * 0.95)
    reduction = np.zeros(len(target))
    for j, v in enumerate(target):
        prior = reduction[j - 1]
        reduction[j] = v + (prior - v) * math.exp(
            -block / S / (0.017 if v > prior else 0.126)
        )
    gain = (10 ** ((0.46 - reduction) / 20)).astype("f")
    for i in indices:
        path = stems / rows[i]["file"]
        y = sf.read(path, dtype="float32")[0]
        mix -= y
        for j in range(0, len(y), 4 * S):
            z = y[j : j + 4 * S]
            lo = max(0, j // block - 1)
            hi = (j + len(z)) // block + 2
            z *= np.interp(
                np.arange(j, j + len(z)) / block,
                np.arange(lo, min(hi, len(gain))),
                gain[lo:hi],
            )[:, None]
        mix += y
        sf.write(path, y, S, "FLOAT")
    return {
        "linked_stems": len(indices),
        "maximum_reduction_db": round(float(max(reduction)), 3),
    }


def select_band(score, profile="soft", amount=0.8, swaps=None):
    view = core_view(score)
    if not view["tracks"]:
        raise ValueError("No foundation")
    feel(score, profile, amount, swaps)
    score["ensemble"] = {
        "room_seed": 1921,
        "decay": 1.92,
        "predelay": 0.027,
        "threshold_db": -22,
    }
    for tr in score["tracks"]:
        if tr.get("amp") in ("lead", "glass", "crunch") and tr.get("flow", {}).get(
            "guitar"
        ):
            tr["phrased_amp"] = True
    return report(score)


def last_note(s, folder, track, near):
    """Compare a phrase landing with its lead-in and the rest of the band, also when a reverb hides a gap."""
    import continuity as c

    if not 0 <= near < s["duration"] or not 1 <= track <= len(s["tracks"]):
        raise ValueError("Check track and second")
    files = c.printed(s, folder)
    if not files:
        raise ValueError("Embedded WAVs required")
    target = s["tracks"][track - 1]
    if not target.get("notes"):
        raise ValueError("Need a scored instrumental part")
    events = sorted(target["notes"])
    landings = [
        e
        for i, e in enumerate(events)
        if i + 1 == len(events) or events[i + 1][0] - e[0] - e[1] > 0.23
    ]
    e = min(landings, key=lambda n: abs(n[0] + n[1] - near))
    a, d = e[:2]
    z = a + d
    if abs(z - near) > 6:
        raise ValueError("No release near that time. Check a closer position.")
    first = max(0, a - 0.72)
    lo = round(first * S)
    hi = min(round(s["duration"] * S), round((z + 0.56) * S))
    rest = np.zeros((hi - lo, 2), dtype="f")
    for i, f in enumerate(files, 1):
        w = c.read_mix(s, f, lo, hi)
        if i == track:
            lead = w
        else:
            rest += w

    def stats(left, right):
        interval = slice(
            max(0, round(left * S) - lo), min(hi - lo, round(right * S) - lo)
        )
        if not lead[interval].size:
            return {}
        one = c.level(lead[interval])
        other = c.level(rest[interval])
        return {
            "lead_dbfs": one,
            "others_dbfs": other,
            "relative_db": round(one - other, 2) if min(one, other) > -89 else None,
        }

    return {
        "name": target["name"],
        "at": a,
        "end": round(z, 5),
        "before": stats(first, a),
        "landing": stats(a, z),
        "after": stats(z, z + 0.5),
        "basis": "RMS on stored prints. Context for listening only, not a masking threshold.",
    }
