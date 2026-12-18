"""Stereo-linked dynamics. The same control law is used by the editable JSFX.

Keyed cuts apply to the instrument bus, never to the key itself. Compress the
summed bus, then reuse its exact control signals for individually editable prints.
"""

import math
from dataclasses import dataclass
from typing import Annotated

import numpy as np
from pydantic import Field, model_validator
from scipy import signal

from reaper_media import S
from workbench import Strict

BLOCK = 128
Index = Annotated[int, Field(strict=True, ge=1, le=100)]


class Strip(Strict):
    hz: float = Field(default=2300, ge=45, le=13000)
    q: float = Field(default=0.83, ge=0.35, le=5)
    cut: float = Field(default=0, ge=0, le=6)
    dynamic: float = Field(default=0, ge=0, le=6)
    onset: float = Field(default=-39, ge=-70, le=-10)
    sides: float = Field(default=1, ge=0, le=1)
    threshold: float = Field(default=-22, ge=-55, le=-5)
    ratio: float = Field(default=1, ge=1, le=5)
    limit: float = Field(default=2, ge=0, le=6)
    attack: float = Field(default=14, ge=1, le=90)
    release: float = Field(default=132, ge=30, le=650)
    detector_hp: float = Field(default=90, ge=0, le=300)
    trim: float = Field(default=0, ge=-9, le=6)

    def sliders(self, keyed):
        return [
            self.hz,
            self.q,
            self.cut,
            self.dynamic,
            self.onset,
            int(keyed),
            self.sides,
            self.threshold,
            self.ratio,
            self.limit,
            self.attack,
            self.release,
            self.detector_hp,
            self.trim,
        ]


class Bus(Strict):
    name: str = Field(min_length=1, max_length=32, pattern=r"^[\p{L}\p{N} ]+$")
    parts: list[Index] = Field(min_length=1, max_length=100)
    key: Index | None = None
    fx: Strip = Field(default_factory=Strip)


class Ride(Strict):
    part: Index
    # dB endpoints, linear amplitude between knots. -120 denotes a true rest.
    points: list[tuple[float, float]] = Field(min_length=2, max_length=256)

    @model_validator(mode="after")
    def ordered(self):
        a = np.asarray(self.points)
        if (
            not np.isfinite(a).all()
            or a[0, 0] < 0
            or np.min(np.diff(a[:, 0])) < 0.009
            or a[0, 1] != 0
            or a[-1, 1] != 0
            or np.min(a[:, 1]) < -120
            or np.max(a[:, 1]) > 5
        ):
            raise ValueError(
                "Use ordered rides between -120 and +5 dB, returning to unity"
            )
        return self

    def lane(self):
        return np.array(
            [(x, 10 ** (y / 20) if y > -120 else 0.0) for x, y in self.points]
        )


class MixPlan(Strict):
    buses: list[Bus] = Field(min_length=1, max_length=18)
    master: Strip = Field(default_factory=Strip)
    rides: list[Ride] = Field(default_factory=list, max_length=100)
    linked_frets: Index | None = None
    # Optional, bounded loudness matching to an approved reference.
    reference_lufs: float | None = Field(default=None, ge=-24, le=-12)
    ceiling: float = Field(default=-1.2, ge=-4, le=-0.6)

    @model_validator(mode="after")
    def unique(self):
        for seq in (
            [j for b in self.buses for j in b.parts],
            [b.name.strip().casefold() for b in self.buses],
            [r.part for r in self.rides],
        ):
            if len(set(seq)) != len(seq):
                raise ValueError("Duplicate bus, route or ride")
        if any(b.key in b.parts or not b.name.strip() for b in self.buses):
            raise ValueError("Use an independent detector source and a bus name")
        if self.master.dynamic or self.master.cut:
            raise ValueError("Make spectral changes on the instrument buses only")
        return self

    def check(self, score):
        tracks = score["tracks"]
        if score.get("tempo_map") or not 1 <= score["duration"] <= 600:
            raise ValueError("Use a saved fixed-tempo mix up to 10 minutes")
        used = {j for b in self.buses for j in b.parts} | {r.part for r in self.rides}
        keys = {b.key for b in self.buses if b.key}
        if self.linked_frets:
            used.add(self.linked_frets)
        if max(used | keys) > len(tracks) or any(
            r.points[-1][0] > score["duration"] for r in self.rides
        ):
            raise ValueError("Unknown source or ride beyond the song")
        if any(tracks[j - 1].get("muted") for j in keys):
            raise ValueError("Choose an audible sidechain")
        if (
            self.linked_frets
            and tracks[self.linked_frets - 1].get("instrument") != "lead"
        ):
            raise ValueError("Select a performed lead for linked frets")


def band(x, fx):
    w = 2 * math.pi * fx.hz / S
    alpha = math.sin(w) / (2 * fx.q)
    return signal.lfilter(
        [alpha, 0.0, -alpha], [1 + alpha, -2 * math.cos(w), 1 - alpha], x, axis=0
    ).astype("f")


def power(x):
    # Per-channel energy, including anti-correlated keys. Causal rectangular frames.
    n = len(x) // BLOCK
    z = x[: n * BLOCK].reshape(n, BLOCK, 2)
    return 10 * np.log10(np.einsum("ijk,ijk->i", z, z, dtype="d") / (2 * BLOCK) + 1e-15)


def smooth(target, fx):
    # Update at the end of each detector block. Interpolate at audio rate.
    ca = math.exp(-BLOCK * 1000 / (S * fx.attack))
    cr = math.exp(-BLOCK * 1000 / (S * fx.release))
    prev = 0.0
    result = np.empty(len(target) + 2)
    result[:2] = 0.0
    for i, v in enumerate(target, 2):
        prev = v + (prev - v) * (ca if v > prev else cr)
        result[i] = prev
    return result


def expand(values, start, n):
    return np.interp(
        np.arange(start, start + n, dtype="d") / BLOCK, np.arange(len(values)), values
    ).astype("f")


@dataclass
class Controls:
    fx: Strip
    carve: np.ndarray
    comp: np.ndarray

    def apply(self, x, start=0, filtered=None):
        fx = self.fx
        y = x.copy()
        if fx.cut or fx.dynamic:
            z = band(x, fx) if filtered is None else filtered
            depth = 1 - 10 ** (-(fx.cut + expand(self.carve, start, len(x))) * 0.05)
            if fx.sides < 1:
                mid = z.mean(axis=1)
                z = fx.sides * z + (1 - fx.sides) * mid[:, None]
            y -= depth[:, None] * z
        if fx.trim or fx.ratio > 1:
            y *= (10 ** ((fx.trim - expand(self.comp, start, len(x))) * 0.05))[:, None]
        return y

    def stats(self):
        return {
            "peak_compression_db": round(float(self.comp.max()), 3),
            "peak_dynamic_eq_db": round(float(self.carve.max()), 3),
            "compression_time_pct": round(float(100 * np.mean(self.comp > 0.3)), 2),
            "dynamic_eq_time_pct": round(float(100 * np.mean(self.carve > 0.3)), 2),
        }


def process(x, fx, key=None):
    if (
        x.ndim != 2
        or x.shape[1] != 2
        or not np.isfinite(x).all()
        or (key is not None and (key.shape != x.shape or not np.isfinite(key).all()))
    ):
        raise ValueError("Expected finite, aligned stereo inputs")
    zeros = np.zeros(len(x) // BLOCK + 2)
    carve = comp = zeros
    if fx.dynamic or fx.cut:
        z = band(x, fx)
        if fx.dynamic:
            local = power(z)
            trigger = local if key is None else power(band(key, fx))
            gate = np.clip((local + 64) / 14, 0, 1)
            u = np.clip((trigger - fx.onset) / 12, 0, 1)
            carve = smooth(fx.dynamic * u * u * (3 - 2 * u) * gate, fx)
    else:
        z = None
    if fx.ratio > 1 and fx.limit:
        # A separate detector keeps sub-bass out of the gain control only.
        if fx.detector_hp:
            g = math.exp(-2 * math.pi * fx.detector_hp / S)
            inp = signal.lfilter([g, -g], [1, -g], x, axis=0)
        else:
            inp = x
        over = power(inp) - fx.threshold
        knee = np.where(over >= 3, over, np.maximum(0, over + 3) ** 2 / 12.0)
        comp = smooth(np.minimum(fx.limit, knee * (1 - 1 / fx.ratio)), fx)
    c = Controls(fx, carve, comp)
    return c.apply(x, filtered=z), c


def control_room(score, read, plan, start, stop):
    """Calculate group detectors from audible members, once, in routing order."""
    plan.check(score)
    if start % BLOCK:
        raise ValueError("Start on an aligned control block")
    yes = lambda j: not score["tracks"][j - 1].get("muted")
    stereo = lambda: np.zeros((stop - start, 2), "f")
    stage = stereo()
    controls = {}
    report = {}
    for bus in plan.buses:
        members = [j for j in bus.parts if yes(j)]
        if not members:
            continue
        x = stereo()
        for j in members:
            x += read(j, start, stop)
        key = read(bus.key, start, stop) if bus.key and yes(bus.key) else None
        y, c = process(x, bus.fx, key)
        stage += y
        for j in members:
            controls[j] = c
        report[bus.name] = c.stats()
        del x, y, key
    for j in range(1, len(score["tracks"]) + 1):
        if j not in controls and yes(j):
            stage += read(j, start, stop)
    y, master = process(stage, plan.master)
    report["master"] = master.stats()
    return y, controls, master, report


def lane_gain(lane, a, b):
    return np.interp(np.arange(a, b) / S, *np.asarray(lane).T).astype("f")


def midi_view(score):
    """A muted guitar phrase must not come back when the MIDI guide is imported.

    Preserve the source gestures under the fader for reversible re-mixing. Skip
    only whole attacks within an explicit silent region in the portable MIDI.
    """
    for t in score["tracks"]:
        for start, end in t.get("guitar_rests", []):
            for k in ("notes", "midi_strokes", "fret_changes", "pitch_bends"):
                if k in t:
                    t[k] = [v for v in t[k] if not start <= v[0] < end]
            if "cc" in t:
                t["cc"] = [
                    v for v in t["cc"] if not (start <= v[0] < end and v[1] == 11)
                ]


def annotate_rests(score, plan):
    for t in score["tracks"]:
        t.pop("guitar_rests", None)
    for ride in plan.rides:
        t = score["tracks"][ride.part - 1]
        if t.get("instrument") not in ("lead", "clean", "power", "double"):
            continue
        rests = [
            [a, b]
            for (a, x), (b, y) in zip(ride.points, ride.points[1:])
            if x == y == -120
        ]
        if rests:
            t["guitar_rests"] = rests
