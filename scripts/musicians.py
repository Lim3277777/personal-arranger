"""One shared phrase clock, instrument-specific articulation and a bounded foreground ride."""

import json
import math
from functools import lru_cache
from pathlib import Path

import bowing
import ensemble
import numpy as np
import performance
import phrasing
import sound

WINDS = {"hn", "tb", "tp", "ob", "fl", "cl"}


@lru_cache(1)
def calibration():
    return json.loads(Path(__file__).with_name("string_stats.json").read_text())


def finger(t, es, g, clean):
    # Only deviations around a stationary fretted note. Never infer bends from acoustic data.
    data = calibration()
    depth = g.get("vibrato", 0.048 if clean else 0.118)
    strength = g["musicians"]
    seconds = es[0][0] + t
    y = np.zeros_like(t)
    for e in es:
        if e[1] < 0.12 or e[2] == performance.OPEN.get(g.get("string")):
            continue
        age = seconds - e[0]
        take = (age >= 0) & (age < e[1])
        x = age[take]
        if not len(x):
            continue
        # Use a local stream so one new note cannot change every following take.
        gen = np.random.default_rng(
            [int(e[0] * 1000), int(e[2]), g.get("string", 0), g["rank"], g["seed"]]
        )
        shape = np.array(data["median_cents"]) + gen.normal(0, 0.57, 5) @ np.array(
            data["components"]
        )
        drift = np.interp(x, 0.02 * np.arange(1, 20), np.clip(shape, -9, 9)) * np.exp(
            -np.maximum(0, x - 0.38) * 7
        )
        phase = (
            gen.uniform(-1, 1)
            + 2
            * np.pi
            * (gen.uniform(4.4, 5.15) * x + 0.36 * (x + np.expm1(-3 * x) / 3))
            + 0.17 * np.sin(9 * x)
        )
        onset = min(0.32, 0.14 + 0.1 * gen.random())
        window = np.clip((x - onset) / 0.28, 0, 1) * np.clip((e[1] - x) / 0.12, 0, 1)
        y[take] = strength * 0.01 * drift * np.clip(x / 0.018, 0, 1) * np.clip(
            (e[1] - x) / 0.06, 0, 1
        ) + depth * window * np.sin(phase) * (1 + 0.13 * np.sin(7 * x))
    return y


def phrases(notes, beat, breaks):
    # Chords share one breath. Segment on actual silence or a marked handoff.
    groups = []
    end = -1e6
    for e in sorted(notes):
        a, d = e[:2]
        if (
            not groups
            or a - end > min(0.32, 0.52 * beat)
            or any(groups[-1][-1][0] < b <= a for b in breaks)
            or (a - groups[-1][0][0] >= 8 * beat and a - end >= -0.025)
        ):
            groups.append([])
            end = 0
        groups[-1].append(e)
        end = max(end, a + d)
    return groups


def breath(tr, groups, amount, duration):
    points = {}
    for group in groups:
        a = group[0][0]
        b = min(duration, max(e[0] + e[1] for e in group))
        length = b - a
        peak = max(group, key=lambda e: e[3] + 0.3 * e[2] + 4 * min(e[1], 1))
        apex = max(0.28, min(0.77, (peak[0] + 0.48 * peak[1] - a) / length))
        for x, v in (
            (0, 79),
            (0.42 * apex, 94),
            (apex, 111),
            (0.65 + 0.35 * apex, 100),
            (1, 77),
        ):
            points[round(a + x * length, 6)] = round(96 + (v - 96) * amount)
    tr["cc"] = sorted(tr.get("cc", []) + [[t, 11, v] for t, v in points.items()])
    tr["breath_cc"] = True


def ride(s, i, leaders, amount):
    # Keep the same contour through sustaining notes, including the lead handoff.
    tr = s["tracks"][i - 1]
    if not leaders or ensemble.role(tr) in ("drums", "bass"):
        return
    values = {}
    for j, (a, idx) in enumerate(leaders):
        b = leaders[j + 1][0] if j + 1 < len(leaders) else s["duration"]
        if a >= b:
            continue
        leader = s["tracks"][idx - 1]
        if leader.get("muted"):
            continue
        spans = [(a, b)] if "audio" in leader else []
        for e in sorted(leader.get("notes", [])):
            x, y = max(e[0], a), min(e[0] + e[1], b)
            if x >= y:
                continue
            if spans and x - spans[-1][1] < 0.36:
                spans[-1] = (spans[-1][0], max(y, spans[-1][1]))
            else:
                spans.append((x, y))
        gain = (
            1.35
            if idx == i
            else -2.4
            if tr.get("amp") == "lead" or tr["instrument"] in WINDS
            else -1.15
        )
        for x, y in spans:
            ramp = min(0.33, (y - x) * 0.42)
            for time, db in [(x, 0), (x + ramp, gain), (y - ramp, gain), (y, 0)]:
                values[round(time, 6)] = round(db * amount, 3)
    if values:
        tr["focus_db"] = sorted(values.items())


def shape(s, amount=0.85, lead=None, style="soft", contrast=1.0):
    if s.get("musicians"):
        raise ValueError("Use the parent score to avoid processing twice")
    if not 0.1 <= amount <= 1 or not 0.75 <= contrast <= 1.25:
        raise ValueError("Check strength and contrast")
    tracks = s["tracks"]
    beat = 60 / s["bpm"]
    leaders = (
        [(0, lead)]
        if lead is not None
        else sorted((m["at"], m["lead"]) for m in s.get("story", []) if m.get("lead"))
    )
    if any(
        not 1 <= idx <= len(tracks) or not 0 <= at <= s["duration"]
        for at, idx in leaders
    ):
        raise ValueError("Invalid lead")
    breaks = sorted(set([a for a, i in leaders] + [m[1] for m in s.get("markers", [])]))
    report = {
        "strength": amount,
        "contrast": contrast,
        "leaders": leaders,
        "foundation": ensemble.four(s),
        "guitars": {},
        "bows": [],
        "breaths": [],
        "accents": {},
        "timing": "preserved",
    }
    if (
        not s.get("rhythm_pass")
        and s.get("meter", [4, 4]) == [4, 4]
        and report["foundation"]
    ):
        # Existing strokes, explicit anchors and printed recordings keep their exact times.
        eligible = [
            t
            for t in tracks
            if "audio" not in t
            and not any(k in t.get("flow", {}) for k in ("anchors", "strokes"))
        ]
        view = dict(s, tracks=eligible)
        s["rhythm_pass"] = ensemble.feel(view, style, amount)
        s["rhythm_pass"]["sources"] = ensemble.four(s)
        report["timing"] = style
    s.setdefault(
        "ensemble",
        {"room_seed": 1921, "decay": 1.78, "predelay": 0.024, "threshold_db": -22},
    )
    for i, tr in enumerate(tracks, 1):
        if "audio" in tr or not tr.get("notes"):
            continue
        k = tr["instrument"]
        role = ensemble.role(tr)
        if role == "other" and k not in WINDS | set(bowing.KINDS) | {
            "hp",
            "ti",
            "cs",
            "vs",
            "gl",
        }:
            continue
        if role == "drums":
            tr.setdefault("flow", {}).update(kit=True, live_kit=True)
        if role == "guitar" and tr.get("amp") in ("glass", "crunch", "lead"):
            auto = "strokes" not in tr.get("flow", {})
            report["guitars"][i] = performance.enable_touch(tr)
            if auto:
                tr["auto_touch"] = True
            report["guitars"][i]["finger_changes"] = rubato(tr, amount, beat)
            tr["hand_seed"] = (int(s.get("seed", 0)) + i) % 2**32
        manual = any(c in (1, 11) for _, c, _ in tr.get("cc", []))
        if bowing.eligible(tr) and not tr.get("bow") and not manual:
            tr["written_durations"] = [e[1] for e in sorted(tr["notes"])]
            bowing.arrange(s, amount, [i])
            tr["auto_bow"] = True
            report["bows"].append(i)
        groups = phrases(tr["notes"], beat, breaks)
        if k in WINDS and not manual:
            breath(tr, groups, amount, s["duration"])
            report["breaths"].append(i)
            tr["humanize"] = 0
        tr["musicians"] = amount
        ride(s, i, leaders, amount)
        if tr.get("bow"):
            continue
        count = 0
        for group in groups:
            begin = group[0][0]
            end = max(e[0] + e[1] for e in group)
            for e in group:
                a, _d, _p, v = e[:4]
                pos = (a - begin) / (end - begin)
                # Same direction across parts. Secondary subdivisions answer the accent.
                section = max((b for b in breaks if b <= a), default=0)
                shared = math.sin(math.pi * ((a - section) / beat % 16) / 16)
                accent = math.cos(2 * math.pi * a / beat)
                change = (shared - 0.5) * 0.095 + 0.046 * accent
                if role == "drums":
                    part = phrasing.articulation(e, tr)
                    if part == "arp":
                        continue
                    if part in ("hat", "closedhat", "ride", "cy", "openhat", "pedhat"):
                        change += (
                            0.082 * accent + 0.061 * math.cos(math.pi * a / beat) - 0.05
                        )
                    elif part == "sn":
                        change += 0.061 * math.cos(math.pi * (a / beat - 1)) - 0.024
                    elif part == "kick":
                        change *= 0.6
                elif role != "bass":
                    change += 0.15 * (math.sin(math.pi * pos) - 0.56) - 0.072 * pos**3
                new = max(1, min(127, round(v * (1 + amount * contrast * change))))
                count += int(v != new)
                e[3] = new
        report["accents"][i] = count
    if not any(t.get("musicians") for t in tracks):
        raise ValueError("Need at least one supported scored instrument")
    s["musicians"] = report
    return report


def colour(y, k, v, depth):
    if k not in (
        "pf",
        "ep",
        "hp",
        "sn",
        "kick",
        "cy",
        "hat",
        "closedhat",
        "openhat",
        "ride",
        "rim",
        "ti",
        "pedhat",
    ):
        return y
    age = np.arange(len(y), dtype="f") / sound.s
    light = np.clip((114 - v) / 104, 0.03, 1)
    keys = k in ("pf", "ep", "hp")
    weight = depth * light * (0.48 if keys else 0.35)
    z = y + weight * (sound.filt(y, 2350 if keys else 5700) - y)
    return z * np.exp(-age * depth * light * (0.53 if keys else 1.23)).reshape(
        (-1,) + (1,) * (y.ndim - 1)
    )


def air(x, tr):
    if tr.get("breath_cc"):
        sound.amp(x, [(t, v / 96) for t, c, v in tr["cc"] if c == 11])


def focus(x, tr):
    for key in ("focus_db", "scene_db", "spotlight_db"):
        points = tr.get(key)
        if not points:
            continue
        if any(not -6 <= v <= 6 for t, v in points):
            raise ValueError("Invalid foreground ride")
        sound.amp(x, [(t, 10 ** (v / 20)) for t, v in points])


def rubato(tr, amount, beat):
    """Move only interior finger changes. Pin pick positions, release and actual gaps."""
    if "strokes" not in tr.get("flow", {}):
        return 0
    count = 0
    for g, ns, end in performance.groups(tr):
        for j in range(1, len(ns)):
            a, b = ns[j - 1 : j + 1]
            if abs(a[0] + a[1] - b[0]) > 1e-5 or min(a[1], b[1]) < 0.08:
                continue
            # A slide leans toward its destination. A bend takes time.
            delay = {
                "bend": 0.012,
                "release": 0.008,
                "hammer": -0.006,
                "slide": -0.009,
                "pull": 0.004,
            }[g["moves"][j]]
            weight = math.sin(math.pi * j / len(ns))
            dt = round(
                amount
                * weight
                * min(1, beat / 0.5)
                * (delay + 0.004 * math.sin(math.pi * b[0] / beat)),
                6,
            )
            a[1] = round(a[1] + dt, 6)
            b[0] = round(b[0] + dt, 6)
            b[1] = round(b[1] - dt, 6)
            count += int(bool(dt))
    performance.groups(tr)
    return count


def reference(path, start, seconds):
    """Local mixed-audio descriptors only, with no transcription or remote media."""
    import subprocess

    import imageio_ffmpeg
    from scipy.signal import find_peaks

    if not 0 <= start <= 43200 or not 2 <= seconds <= 90:
        raise ValueError("Use 2–90 seconds")
    cmd = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-nostdin",
        "-v",
        "error",
        "-protocol_whitelist",
        "file",
        "-format_whitelist",
        "mov,mp4,m4a,3gp,3g2,mj2,matroska,webm,mp3,wav,aiff,ogg,flac,aac,caf",
        "-ss",
        str(start),
        "-i",
        str(path),
        "-t",
        str(seconds),
        "-map",
        "0:a:0",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-f",
        "f32le",
        "pipe:1",
    ]
    r = subprocess.run(cmd, capture_output=True, timeout=45, check=False)
    x = np.frombuffer(r.stdout, dtype="<f4")
    if (
        r.returncode
        or len(x) < 31000
        or not np.isfinite(x).all()
        or abs(x).max() < 1e-5
    ):
        raise ValueError("Need at least 2 seconds of audible local audio")
    frames = np.lib.stride_tricks.sliding_window_view(x, 640)[::160]
    db = 10 * np.log10(np.mean(frames**2, axis=1) + 1e-12)
    active = db[db > np.percentile(db, 99) - 36]
    if len(active) < 25:
        raise ValueError("Too little active audio")
    low, high = np.percentile(active, [10, 90])
    spec = np.log1p(abs(np.fft.rfft(frames * np.hanning(640), axis=1)))
    flux = np.maximum(0, np.diff(spec, axis=0)).mean(axis=1)
    hits = (
        find_peaks(flux, distance=9, prominence=max(0.001, np.median(flux) * 1.8))[0]
        + 1
    )
    drops = [
        float(db[i : i + 7].max() - db[i + 20 : i + 26].mean())
        for i, j in zip(hits, [*hits[1:], len(db)])
        if j - i > 27
    ]
    # Quantize and cap contrast. No individual onset or pitch is transferred.
    return {
        "seconds": round(len(x) / 16000, 2),
        "active_range_db": round(float(high - low), 2),
        "attack_candidates": len(hits),
        "isolated_candidates": len(drops),
        "median_drop_220ms_db": round(float(np.median(drops)), 2)
        if len(drops) >= 3
        else None,
        "relative_arc_db": [
            round(float(np.percentile(a, 75) - high), 1) for a in np.array_split(db, 8)
        ],
        "contrast": round(float(np.clip(1 + (high - low - 10) / 50, 0.85, 1.15)), 3),
        "limits": "混合音频的变化，解说、人声和母带都会影响结果。不能推断单件乐器的力度、奏法、轨道推子或原始 MIDI。",
    }


def arc(s, start, end, relative_arc_db):
    """Use only large-scale contrast, with unity at entry and exit, centered and limited."""
    if (
        not 0 <= start < end <= s["duration"]
        or end - start < 2
        or len(relative_arc_db) != 8
        or not np.isfinite(relative_arc_db).all()
    ):
        raise ValueError(
            "Use an in-score span of at least two seconds and eight finite dB values"
        )
    points = [[start, 0.0]]
    values = np.clip(np.array(relative_arc_db, dtype=float), -30, 10)
    for i, v in enumerate(np.clip((values - np.mean(values)) * 0.32, -2.5, 2.5)):
        points.append(
            [round(start + (end - start) * (i + 0.5) / 8, 6), round(float(v), 3)]
        )
    points.append([end, 0.0])
    for t in s["tracks"]:
        if t.get("musicians") and "audio" not in t:
            t["scene_db"] = points
    s["musicians"]["scene_db"] = points


def transitions(s, folder):
    import continuity

    result = []
    for i, (tr, wav) in enumerate(zip(s["tracks"], continuity.printed(s, folder)), 1):
        if tr.get("muted") or not tr.get("flow", {}).get("strokes"):
            continue
        info = performance.inspect(tr, wav)
        result.append(
            {
                "track": i,
                "joins": info["joins"],
                "legato": info["legato"],
                "worst_dip_db": info["worst_dip_db"],
                "flag_count": info["flag_count"],
                "listen": info["flags"][:8],
                "abrupt": [e for e in info["exits"] if e["abrupt"]][:8],
            }
        )
    return result
