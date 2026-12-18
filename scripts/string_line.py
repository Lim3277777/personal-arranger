"""A monophonic electric-guitar performance: one continuous DI read per right-hand attack."""

from typing import Literal
import copy
import numpy as np
import scipy.signal as sig
import soundfile as sf
from scipy.ndimage import uniform_filter1d
from pydantic import Field
import lead
import sound as fx
import phrase_core as pc
from workbench import Strict

S = 44100
OPEN = (0, 64, 59, 55, 50, 45, 40)


class Touch(Strict):
    pitch: int = Field(ge=40, le=88, strict=True)
    seconds: float = Field(ge=0.09, le=2.7)
    move: Literal["pick", "slide", "hammer", "pull", "bend", "return"]
    force: int = Field(ge=12, le=125, strict=True)


class Stroke(Strict):
    string: int = Field(ge=1, le=6, strict=True)
    tones: list[Touch] = Field(min_length=1, max_length=10)
    vibrato: float = Field(default=0.14, ge=0, le=0.46)


class Line(Strict):
    at: float = Field(ge=0)
    level_db: float = Field(ge=-44, le=-20)
    tail: float = Field(default=0.48, ge=0.14, le=1.3)
    strokes: list[Stroke] = Field(min_length=1, max_length=24)


class GuitarPlan(Strict):
    mode: Literal["restore", "revise_grouped"] = "restore"
    performance: Literal["original", "recorded_contacts"] = "original"
    snapshot: str
    intent: str = Field(min_length=2, max_length=240)
    track: int = Field(ge=1, le=100, strict=True)
    lines: list[Line] = Field(min_length=1, max_length=24)
    drive: float = Field(default=1.0, ge=0.15, le=3)
    rides: list[pc.Ride] = Field(default_factory=list, max_length=8)
    comparisons: list[tuple[float, float]] = Field(min_length=1, max_length=4)


def ease(u):
    x = np.clip(u, 0, 1)
    return x * x * (3 - 2 * x)


def duration(st):
    return sum(n.seconds for n in st.tones)


def validate(st):
    if st.tones[0].move != "pick" or duration(st) > 3.25:
        raise ValueError("Start with a pick and give long holds a new stroke")
    root = st.tones[0].pitch
    bent = 0
    for i, n in enumerate(st.tones):
        fret = n.pitch - OPEN[st.string]
        if not 0 <= fret <= 24 or abs(n.pitch - root) > 9:
            raise ValueError("Unreachable fret or pitch drift beyond a single sample")
        if not i:
            continue
        jump = n.pitch - st.tones[i - 1].pitch
        ok = (
            n.move == "slide"
            and 1 <= abs(jump) <= 7
            and not bent
            or n.move == "hammer"
            and 1 <= jump <= 4
            and not bent
            or n.move == "pull"
            and -4 <= jump <= -1
            and not bent
            or n.move == "bend"
            and 1 <= jump <= 2
            and fret > jump
            and not bent
            or n.move == "return"
            and bent
            and jump == -bent
        )
        if not ok:
            raise ValueError("Invalid same-string articulation or bend release")
        bent = jump if n.move == "bend" else 0


def path(st, at, tail, rate):
    validate(st)
    d = duration(st)
    t = np.arange(round((d + tail) * rate)) / rate
    n = st.tones[0]
    pitch = n.pitch + 0.035 * np.exp(-t / 0.035)
    weight = np.full_like(t, n.force / 90)
    vibrato = np.zeros_like(t)
    phase = 2 * np.pi * (4.77 * t + 0.12 * np.sin(4.1 * t) + 0.23 * at + 0.16 * t * t)
    offset = 0.0
    for j, n in enumerate(st.tones):
        if j:
            last = st.tones[j - 1]
            jump = n.pitch - last.pitch
            if n.move in ("hammer", "pull"):
                shape = ease((t - offset + 0.002) / 0.005)
            elif n.move == "slide":
                w = min(
                    0.53 * last.seconds, 0.45 * n.seconds, 0.039 + 0.016 * abs(jump)
                )
                u = ease((t - offset) / w + 0.78)
                shape = u - 0.38 * np.sin(2 * np.pi * u * abs(jump)) / (
                    2 * np.pi * abs(jump)
                )
            else:
                w = min(
                    0.76 * last.seconds,
                    0.65 * n.seconds,
                    0.245 if n.move == "bend" else 0.185,
                )
                u = ease((t - offset) / w + 0.71)
                shape = 1 - (1 - u) ** 1.45 if n.move == "bend" else u**1.36
            pitch += jump * shape
            weight += (n.force - last.force) / 90 * ease((t - offset + 0.035) / 0.098)
        age = t - offset
        end = offset + n.seconds
        rise = ease((age - 0.135) / 0.26)
        smooth_end = (
            ease((end - t) / 0.145)
            if j + 1 < len(st.tones)
            else 1 - ease((t - end) / tail)
        )
        vibrato += st.vibrato * rise * smooth_end * (0.5 + 0.5 * np.sin(phase))
        offset = end
    pitch += vibrato + 0.012 * np.sin(12 * t + at) - 0.12 * ease((t - d) / tail)
    weight *= 0.76 + 0.24 * np.exp(-1.3 * t)
    return t, pitch, weight


def note(st, at, tail, repluck):
    t, pitch, weight = path(st, at, tail, S)
    root = st.tones[0]
    k = "hard" if root.force >= 79 else "soft"
    sample = lead.closest(k, root.pitch)
    name = f"{k}-{sample}"
    x, sr = sf.read(lead.LIB / (name + ".flac"))
    if sr != S:
        raise ValueError("Unexpected DI rate")
    x = fx.filt(x, 63, "highpass").astype(float)
    pos = np.cumsum(np.exp2((pitch - sample - lead.index()[name][0]) / 12))
    if pos[-1] >= len(x) - 2:
        # Preserve a correlated sustain loop only for unusually long/slid notes.
        z = lead.play_sample(k, root.pitch, pitch)
    else:
        power = np.sqrt(np.maximum(1e-11, uniform_filter1d(x * x, round(0.068 * S))))
        ref = max(1e-6, np.median(power[1300:5500]))
        z = np.interp(
            pos - 1,
            np.arange(len(x)),
            x / (ref**0.62 * np.maximum(0.17 * ref, power) ** 0.38),
        )
    # The pick sample never restarts at a fret change. Contact noise has no pitched sustain.
    offset = 0
    for j, n in enumerate(st.tones):
        if j and n.move in ("hammer", "pull"):
            u = t - offset
            hit = lead.closest("finger", n.pitch)
            tap, _ = lead.take(f"finger-{hit}")
            h = fx.filt(tap[: round(0.045 * S)], 1750, "highpass")
            m = round(offset * S)
            gain = 0.105 if n.move == "hammer" else 0.07
            z[m : m + len(h)] += h * gain * np.sin(np.linspace(0, np.pi, len(h))) ** 2
            z *= 1 + 0.13 * np.exp(-(((u - 0.009) / 0.016) ** 2))
        offset += n.seconds
    start = ease(t / (0.0016 if not repluck else 0.003))
    u = np.maximum(0, (t - duration(st)) / tail)
    bright = fx.filt(z, 1450, "highpass")
    z -= bright * ease(u * 1.85) * 0.78
    return z * weight * start * (1 - ease(u)) ** 1.75


def stage(y, drive):
    # Preserve the pick transient in parallel with an oversampled amp.
    dry = fx.filt(y, 100, "highpass")
    high = fx.filt(dry, 1650, "highpass")
    up = sig.resample_poly(dry + 0.47 * high, 3, 1)
    amp = 0.83 * drive
    wet = sig.resample_poly(np.tanh(up * amp + 0.08) - np.tanh(0.08), 1, 3)[: len(y)]
    cabinet = fx.filt(0.8 * wet + 0.18 * dry, 4850, order=4)
    return fx.filt(
        cabinet + 0.24 * fx.filt(cabinet, [620, 1790], "bandpass"), 93, "highpass"
    )


def play(x, track):
    import live_string

    live = track.get("performance") == "recorded_contacts"
    end = -1
    for data in track["string_lines"]:
        line = Line(**data)
        length = sum(duration(st) for st in line.strokes)
        if length > 16 or line.at < end or line.at + length + line.tail > len(x) / S:
            raise ValueError("Leave room for the previous release")
        end = line.at + length + line.tail
        di = np.zeros(round((length + line.tail + 0.01) * S))
        at = 0
        for j, st in enumerate(line.strokes):
            last = j == len(line.strokes) - 1
            tail = (
                line.tail
                if last
                else (0.021 if st.string == line.strokes[j + 1].string else 0.059)
            )
            k = round(at * S)
            y = (live_string.voice if live else note)(st, at + line.at, tail, j > 0)
            di[k : k + len(y)] += y
            at += duration(st)
        z = (live_string.amp if live else stage)(di, track["drive"])
        z *= 10 ** ((line.level_db - pc.db(z[: round(length * S)])) / 20)
        fx.put(x, line.at, z, 1, track["pan"])
        for c, (delay, gain) in enumerate(((0.317, 0.114), (0.464, 0.097))):
            tap = fx.filt(fx.filt(z, 2450), 300, "highpass")
            if live:
                tap *= 0.46
            for j in range(1, 4):
                i = round((line.at + j * delay) * S)
                size = min(len(z), len(x) - i)
                if size > 0:
                    x[i : i + size, c] += tap[:size] * gain * (0.32 ** (j - 1))
        # Short, diffuse reflections. The dry note and delay share one release.
        for c in range(2):
            t = np.arange(S) / S
            ir = fx.filt(
                np.random.default_rng(711 + c).normal(size=S), [280, 3700], "bandpass"
            )
            ir *= np.exp(-6 * t) * ease(t / 0.04)
            wet = sig.fftconvolve(z, ir / np.linalg.norm(ir))
            i = round((line.at + 0.031 + c * 0.008) * S)
            size = min(len(wet), len(x) - i)
            if size > 0:
                x[i : i + size, c] += wet[:size] * 0.108


def score(name, plan):
    import live_string

    gesture = live_string.gestures if plan.performance == "recorded_contacts" else path
    notes = []
    strokes = []
    bends = []
    joins = []
    cc = [
        [0, 101, 0],
        [0.003, 100, 0],
        [0.006, 6, 12],
        [0.009, 38, 0],
        [0.012, 101, 127],
        [0.015, 100, 127],
    ]
    for line in plan.lines:
        if line.at < 0.02:
            raise ValueError("Allow time to set bend range")
        at = line.at
        for j, st in enumerate(line.strokes):
            d = duration(st)
            root = st.tones[0]
            strokes.append([at, d, root.pitch, root.force])
            t, pitch, weight = gesture(st, at, line.tail, 200)
            ix = np.flatnonzero(t < d - 0.003)
            for i in ix:
                bends.append(
                    [
                        round(at + t[i], 6),
                        round(float(pitch[i] - root.pitch) * 8192 / 12),
                    ]
                )
                if i % 4 == 0:
                    cc.append(
                        [
                            round(at + t[i], 6),
                            round(11),
                            round(min(127, weight[i] * 95)),
                        ]
                    )
            local = at
            for k, n in enumerate(st.tones):
                notes.append([round(local, 6), n.seconds, n.pitch, n.force])
                if k:
                    joins.append([round(local, 6), st.string, n.move])
                local += n.seconds
            at = round(at + d, 6)
        bends.append([at, 0])
    return dict(
        name=name,
        midi_name=name,
        instrument="lead",
        room=0,
        pan=-0.075,
        notes=notes,
        string_lines=[l.model_dump(mode="json") for l in plan.lines],
        drive=plan.drive,
        performance=plan.performance,
        fret_changes=joins,
        midi_strokes=strokes,
        pitch_bends=bends,
        cc=cc,
    )


def layer(p, s, plan):
    import studio

    if pc.digest(s) != plan.snapshot:
        raise ValueError("Stale source")
    new = copy.deepcopy(s)
    t = pc.part(new, plan.track)
    if t.get("instrument") != "lead" or "audio" in t:
        raise ValueError("Select a scored lead")
    old = []
    if plan.mode == "restore":
        if not t.get("muted"):
            raise ValueError("Expected a muted lead")
    else:
        if t.get("muted") or not t.get("string_lines") or t.get("ride_db"):
            raise ValueError("Revise only a previously grouped lead without rides")
        old = [Line(**l) for l in t["string_lines"]]
        if len(old) != len(plan.lines):
            raise ValueError("Retain each phrase when revising")
        if (
            old == plan.lines
            and t.get("drive") == plan.drive
            and t.get("performance", "original") == plan.performance
        ):
            raise ValueError("No guitar change")
    tr = score(t["name"], plan)
    new["tracks"][plan.track - 1] = tr
    scopes = [
        (l.at, l.at + sum(duration(x) for x in l.strokes) + l.tail + 1.5)
        for l in old + plan.lines
    ]
    lanes = {}
    for r in plan.rides:
        z = pc.part(new, r.track)
        if r.track in lanes or r.track == plan.track or z.get("muted") or "audio" in z:
            raise ValueError("Use one envelope per audible supporting instrument")
        pc.adjust(z, r.points, 0, s["duration"])
        lanes[r.track] = r.points
        scopes.extend(
            (a, b) for (a, x), (b, y) in zip(r.points, r.points[1:]) if x or y
        )
    for a, b in plan.comparisons:
        pc.span(s, a, b, 12)
        if b - a < 1:
            raise ValueError("Include the lead-in")
    return new, lanes, scopes, studio.render_part(p, new, plan.track - 1)
