"""A timed pick travels over a fretted shape, muting only touched strings."""

from pathlib import Path
from typing import Literal
from functools import lru_cache
import numpy as np
import soundfile as sf
from pydantic import Field, model_validator
from workbench import Strict
import sound as fx
from live_string import ease
from string_line import OPEN

S = 44100


class Sweep(Strict):
    track: int = Field(ge=1, le=128)
    at: float = Field(ge=0, le=600)
    hold: float = Field(ge=0.05, le=3.5)
    frets: list[int] = Field(
        min_length=6, max_length=6, description="六弦到一弦，-1 表示不扫"
    )
    way: Literal["down", "up"] = "down"
    spread: float = Field(ge=0.009, le=0.092)
    force: int = Field(ge=12, le=120)
    mute: bool = False
    ring: float = Field(default=0.105, ge=0, le=0.35)

    @model_validator(mode="after")
    def playable(self):
        if any(n < -1 or n > 21 for n in self.frets):
            raise ValueError("Invalid fret")
        fretted = [n for n in self.frets if n > 0]
        if fretted and max(fretted) - min(fretted) > 4:
            raise ValueError("Excessive reach")
        keys = [i for i, f in enumerate(self.frets) if f >= 0]
        if len(keys) < 2 or max(keys) - min(keys) + 1 != len(keys):
            raise ValueError("Sweep adjacent strings")
        if self.spread >= self.hold - 0.015:
            raise ValueError("Stroke cannot end before crossing all strings")
        return self


def events(st):
    pairs = [(6 - i, f) for i, f in enumerate(st.frets) if f >= 0]
    up = st.way == "up"
    if up:
        pairs.reverse()
    for j, (string, fret) in enumerate(pairs):
        x = j / (len(pairs) - 1)
        # Near the middle of its arc the pick speeds up slightly.
        timing = x + 0.039 * np.sin(x * 2 * np.pi)
        emphasis = 1 - 0.26 * x if up else 0.91 + 0.17 * np.sin(x * np.pi) - 0.10 * x
        yield string, OPEN[string] + fret, st.at + timing * st.spread, emphasis


@lru_cache(12)
def contact(string, alt):
    y, sr = sf.read(
        Path(__file__).with_name("green") / "brush" / f"{string}-{alt}.flac"
    )
    if sr != S or y.ndim != 1:
        raise ValueError("Invalid pick contact")
    return y / np.sqrt(np.mean(y[:1900] ** 2) + 1e-8)


def string_sound(g, st, string, pitch, weight, d, variant, stop_kind="release"):
    n = round(S * d)
    if n < 80:
        raise ValueError("Overlapping pick contacts")
    t = np.arange(n) / S
    up = st.way == "up"
    force = st.force / 90
    hit = contact(string, 1 + variant % 2)
    z = np.zeros(n)
    q = min(n, len(hit))
    if st.mute:
        z[:q] = (0.85 * fx.filt(hit, 480, "highpass") + 0.15 * hit)[:q] * np.exp(
            -t[:q] / 0.023
        )
    else:
        drift = (
            (0.045 * force + 0.022) * np.exp(-t / 0.054)
            + (0.006 * (3 - string))
            + (0.011 if up else -0.007)
        )
        # g.pick already aligned the source. Don't trim time from the pitch contour.
        y = g.pick(pitch, drift, round(st.force * weight), variant)
        high = fx.filt(y, 1330, "highpass")
        softness = ease((st.spread - 0.02) / 0.05)
        z = y - high * (0.09 + 0.28 * softness + 0.39 * ease(t / 0.38))
        z *= 0.71 + 0.29 * np.exp(-t / 0.12)
        z[:q] += (
            (0.36 if up else 0.52)
            * fx.filt(hit, 1230, "highpass")[:q]
            * np.exp(-t[:q] / 0.010)
        )
    # Damping begins just before a re-strike. No global chord gate.
    release = min(d * 0.47, (0.034 if st.mute else 0.075 + st.ring * 0.81))
    if not st.mute:
        if stop_kind == "repick":
            release = min(release, 0.016 + 0.008 * ease((80 - st.force) / 40))
        elif stop_kind == "shift":
            release = min(release, 0.041)
        elif stop_kind == "choke":
            release = min(release, 0.026)
    damp = ease((t - d + release) / release)
    z -= 0.70 * fx.filt(z, 1180, "highpass") * damp
    z *= ease(t / 0.0008) * (1 - damp) ** 1.2
    return z * weight * force**1.37 * (0.335 if st.mute else 1) * (0.87 if up else 1)


def track(g, seq, origin, length, style, db, pan, lead_lines=()):
    if length < S // 10:
        raise ValueError("Strum preview is too short")
    if not seq:
        return np.zeros((length, 2), "f")
    seq = sorted(seq, key=lambda e: e.at)
    if any(a.at + a.spread + 0.016 > b.at for a, b in zip(seq, seq[1:])):
        raise ValueError("Intersecting strums")
    raw = np.zeros(length)
    contacts = {k: [] for k in range(1, 7)}
    for st in seq:
        if st.at < origin - 0.00001 or st.at + st.hold > origin + length / S + 0.00001:
            raise ValueError("Strum outside selected window")
        for string, pitch, start, w in events(st):
            contacts[string].append((st, pitch, start, w))
    for string, rows in contacts.items():
        for j, (st, pitch, start, w) in enumerate(rows):
            # Strings released in sequence. Unplayed bass notes may ring
            # through a partial upstroke. A new strike on the same string wins.
            residue = 0 if st.mute else st.ring * (0.78 + 0.22 * string / 6)
            stop = min(origin + length / S, st.at + st.hold + residue)
            stop_kind = "release"
            if j + 1 < len(rows):
                following, note, contact_at, _ = rows[j + 1]
                if contact_at - 0.001 < stop:
                    stop = contact_at - 0.001
                    stop_kind = (
                        "choke"
                        if following.mute
                        else "repick"
                        if note == pitch
                        else "shift"
                    )
            # A fretting finger cannot keep sustaining through a new position.
            for phrase in lead_lines:
                if st.at < phrase.at < stop:
                    stop = phrase.at
                    stop_kind = "shift"
            k = round((start - origin) * S)
            y = string_sound(
                g, st, string, pitch, w, stop - start, j + string + st.track, stop_kind
            )
            size = min(len(y), length - k)
            raw[k : k + size] += y[:size]
    # Shared pickup and amplification, with headroom for chords.
    y = g.colour(
        raw * 0.375, 0.54 if style == "clean" else 1.12, clean=style == "clean"
    )
    if style != "clean":
        y = g.load_speaker(y)[:length]
    # Let the pick contact cut through the cabinet without adding white noise.
    air = fx.filt(raw, [2650, 6700], "bandpass")
    y += (0.26 if style == "clean" else 0.17) * air
    y = fx.filt(y, 117 if style == "power" else 155, "highpass")
    frames = length // 4410
    power = np.mean(y[: frames * 4410].reshape(frames, 4410) ** 2, 1)
    if not frames or power.max() < 1e-10:
        raise ValueError("Silent sweep")
    active = power[power > power.max() * 0.012]
    ref = 10 * np.log10(np.percentile(active, 70))
    dst = np.zeros((length, 2), "f")
    fx.put(dst, 0, y, 10 ** ((db - ref) / 20), pan)
    return g.room(dst, 0.157, 0.022)


def perform(g, plan, origin, length, styles):
    indices = {e.track for e in plan.strums}
    if not indices.issubset({plan.lead_track, *plan.support}):
        raise ValueError("Strum only on assigned guitars")
    if plan.band_window != "solo":
        raise ValueError("Use matched excerpts for strummed previews")
    primary = np.zeros((length, 2), "f")
    support = np.zeros_like(primary)
    for i in sorted(indices):
        seq = [e for e in plan.strums if e.track == i]
        if i == plan.lead_track:
            for st in seq:
                if any(
                    st.at
                    < l.at + sum(sum(n.seconds for n in v.tones) for v in l.strokes)
                    and l.at < st.at + st.hold
                    for l in plan.lines
                ):
                    raise ValueError("Lead hand occupied")
            part = track(
                g, seq, origin, length, "lead", plan.strum_db + 0.5, -0.065, plan.lines
            )
            if getattr(plan, "join_model", False):
                import guitar_join

                guitar_join.sweep_mix(
                    part, seq, origin, plan.lines, plan.strums, "lead"
                )
            primary += part
        else:
            style = styles[i]
            offset, pan = {
                "power": (-1, -0.60),
                "double": (-2, 0.63),
                "clean": (0, 0.26),
            }[style]
            part = track(g, seq, origin, length, style, plan.strum_db + offset, pan)
            if getattr(plan, "join_model", False):
                import guitar_join

                guitar_join.sweep_mix(part, seq, origin, plan.lines, plan.strums, style)
            support += part
    return primary, support
