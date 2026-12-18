"""Read-only comparisons against an independent recording or labelled cues."""

import hashlib
from pathlib import Path
from typing import Literal

import numpy as np
import reaper_media as media
import reference_sync as sync
import soundfile as sf
from pydantic import BaseModel, ConfigDict, Field, model_validator

S = media.S


class Model(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, strict=True)


class Window(Model):
    track: int = Field(ge=1, le=100)
    start: float = Field(ge=0)
    end: float = Field(gt=0)

    @model_validator(mode="after")
    def length(self):
        if not 0.1 <= self.end - self.start <= 600:
            raise ValueError("Window must span 0.1 to 600 seconds")
        return self


class Drum(Window):
    kind: Literal["kick", "snare"]
    beat: float = Field(ge=0.15, le=2, description="Seconds per reference beat")
    anchors: list[float] = Field(default_factory=list, max_length=2048)
    exemplar: float | None = Field(
        default=None, ge=0, description="Stroke time in untrimmed reference WAV"
    )

    @model_validator(mode="after")
    def independent(self):
        if bool(self.anchors) == (self.exemplar is not None):
            raise ValueError("Choose anchors or exemplar")
        if self.anchors and (
            min(self.anchors) < 0 or self.anchors != sorted(set(self.anchors))
        ):
            raise ValueError("Use strictly increasing original seconds")
        return self


class Phrase(Window):
    minimum: float = Field(default=0.065, ge=0.02, le=0.5)


class Voice(Window):
    reference: str


class TimingPlan(Model):
    trim: float = Field(
        default=0, ge=0, le=600, description="Seconds cut from reference start"
    )
    drums: list[Drum] = Field(default_factory=list, max_length=48)
    drum_reference: str | None = None
    voice: Voice | None = None
    phrases: list[Phrase] = Field(default_factory=list, max_length=48)

    @model_validator(mode="after")
    def check_plan(self):
        if not (self.drums or self.voice or self.phrases):
            raise ValueError("No timing checks selected")
        if any(d.exemplar is not None for d in self.drums) != (
            self.drum_reference is not None
        ):
            raise ValueError("Supply drum_reference only with a drum exemplar")
        if sum(w.end - w.start for w in self.drums + self.phrases) > 3600:
            raise ValueError("Use shorter windows")
        if (
            len({(d.kind, d.exemplar) for d in self.drums if d.exemplar is not None})
            > 6
        ):
            raise ValueError("Reuse stroke exemplars")
        return self


def reference(root, name):
    # Only sibling files at the library root, outside every version.
    if (
        not name
        or any(c in name for c in "/\\:\0")
        or Path(name).suffix.lower() != ".wav"
    ):
        raise ValueError("Use a plain reference WAV filename")
    p = root / name
    if p.is_symlink() or not p.is_file() or p.resolve().parent != root.resolve():
        raise ValueError("Expected a local reference WAV in the projects root")
    with sf.SoundFile(p) as f:
        if (
            f.format not in ("WAV", "WAVEX")
            or f.samplerate != S
            or f.channels not in (1, 2)
            or not 0 < len(f) <= 600 * S
        ):
            raise ValueError("Use a 44.1 kHz mono/stereo WAV up to 10 minutes")
        x = f.read(dtype="float32", always_2d=True).mean(axis=1)
    if not np.isfinite(x).all():
        raise ValueError("Invalid reference samples")
    return x


def inspect(root, project, score, plan):
    if project is None:
        raise ValueError("Export a printed project first")
    files = media.tracks(score, project)
    fingerprint = hashlib.sha256(plan.model_dump_json().encode())
    rows = []

    def take(w, pad=0):
        if w.track > len(files) or w.end > score["duration"]:
            raise ValueError("Outside the project")
        f = files[w.track - 1]
        if f.muted or f.gain == 0:
            raise ValueError("Select an audible track")
        a = max(0, round((w.start - pad) * S))
        b = min(f.total, round((w.end + pad) * S))
        return media.read(f, a, b), a / S

    def row(w, kind, **data):
        rows.append(dict(track=w.track, kind=kind, start=w.start, end=w.end, **data))

    templates = {}
    if plan.drum_reference:
        source = reference(root, plan.drum_reference)
        fingerprint.update(source)
    for d in plan.drums:
        ref = d.anchors
        if d.exemplar is not None:
            key = (d.kind, d.exemplar)
            if key not in templates:
                templates[key] = sync.hits(source, S, d.exemplar, d.kind)
            ref = templates[key]
        y, offset = take(d, d.beat)
        printed = offset + sync.attacks(y, S)
        data = sync.compare(ref, printed, d.start, d.end, trim=plan.trim, beat=d.beat)
        best = max(data["half_early"], data["half_late"])
        observed = int(
            np.sum((printed >= d.start - 0.0001) & (printed < d.end - 0.0001))
        )
        data["printed"] = observed
        if min(data["total"], len(printed)) < 3:
            state = "insufficient"
        elif (
            best == data["total"]
            and data["on"] == 0
            and min(data["half_early"], data["half_late"]) == 0
        ):
            state = "half_beat_early" if data["half_early"] else "half_beat_late"
        elif best > data["on"]:
            state = "check_phase_or_pattern"
        elif best == data["on"]:
            state = "ambiguous"
        elif data["missing"] or observed != data["on"]:
            state = "check_variation"
        else:
            state = "aligned"
        data.update(state=state, review=state != "aligned")
        row(d, d.kind, **data)
    if plan.voice:
        w = plan.voice
        y, _ = take(w)
        x = reference(root, w.reference)
        fingerprint.update(x)
        i = round((w.start + plan.trim) * S)
        if i + len(y) > len(x):
            raise ValueError("Voice window exceeds reference after trim")
        row(
            w,
            "voice",
            **sync.vocal_offsets(x[i : i + len(y)], y.mean(axis=1), S, w.start),
        )
    for w in plan.phrases:
        y, _ = take(w)
        gaps = sync.interruptions(y, S, w.start, w.minimum)
        row(
            w,
            "phrase",
            gaps=gaps,
            review=gaps != [],
            state="silent" if gaps is None else "check_gap" if gaps else "continuous",
        )
    return {
        "timing_id": fingerprint.hexdigest(),
        "windows": rows,
        "review": [i for i, r in enumerate(rows, 1) if r["review"]],
        "scope": "Seconds, 1-based tracks and windows. Listen to every flagged window. Changes in groove and deliberate rests can be valid. No edits performed.",
    }


def verify(status, rounds, report, duration):
    """Link listening decisions to both the musical revision and its reference."""
    reasons = status["blockers"]
    entries = [
        r
        for r in rounds
        if r.get("stage") == "timing"
        and r.get("pass") is True
        and r.get("revision") == status["revision"]
        and type(r.get("start")) in (int, float)
        and type(r.get("end")) in (int, float)
        and 0 <= r["start"] < r["end"] <= duration + 0.001
    ]

    def text(value):
        return isinstance(value, str) and bool(value.strip())

    if report is None:
        if not any(
            text(r.get("manual_reason")) and text(r.get("heard")) for r in entries
        ):
            reasons.append(
                "Supply timing or document the manual timing comparison in manual_reason"
            )
        status["timing"] = {"mode": "manual", "measured": False}
    else:
        status["timing"] = report
        entries = [
            r
            for r in entries
            if r.get("timing_id") == report["timing_id"] and text(r.get("heard"))
        ]
        for i, w in enumerate(report["windows"], 1):
            candidates = [
                r for r in entries if r["start"] <= w["start"] and w["end"] <= r["end"]
            ]
            if not candidates:
                reasons.append(
                    f"Timing window {i}: listen again with the current timing_id"
                )
            elif w["review"] and not any(
                isinstance(r.get("decisions"), dict)
                and text(r["decisions"].get(str(i)))
                for r in candidates
            ):
                reasons.append(
                    f"Timing window {i}: explain the recheck or intentional change"
                )
    status["ready"] = not reasons
    return status
