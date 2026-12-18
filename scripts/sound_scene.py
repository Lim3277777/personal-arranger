"""Reversible orchestration. A separate carrier part follows an earlier track's envelopes.
Absolute seconds, no vocal edits, no imported arrangements or online services."""

from pathlib import Path
from typing import Literal
import hashlib
import numpy as np
import scipy.signal as sg
import soundfile as sf
import soxr
from pydantic import BaseModel, ConfigDict, Field
import sound as fx

S = fx.s
import os

BANK = (
    Path(os.getenv("ARRANGER_HOME") or Path.home() / "Music" / "personal-arranger")
    .expanduser()
    .resolve()
    / "samples"
)


class Params(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Layer(Params):
    tone: Literal["bell", "analog", "vocoder", "glass", "drift", "sample"]
    notes: list[tuple[float, float, int, int]] = Field(min_length=1, max_length=512)
    db: float = Field(ge=-52, le=-19)
    source: int | None = Field(default=None, ge=1)
    lookahead: float = Field(default=0, ge=-8, le=8)
    sample: str | None = None
    expected_sha256: str | None = Field(None, pattern=r"^[a-f0-9]{64}$")
    root: int | None = Field(default=None, ge=24, le=96)
    pan: float = Field(default=0, ge=-0.75, le=0.75)


class Move(Params):
    tracks: list[int] = Field(min_length=1, max_length=100)
    # seconds, relative dB, fraction of upper spectrum to remove
    points: list[tuple[float, float, float]] = Field(min_length=3, max_length=64)
    cutoff: float = Field(default=950, ge=160, le=6400)


def one_shot(key):
    if BANK.is_symlink() or Path(key).is_absolute() or ".." in Path(key).parts:
        raise ValueError("Use a relative sample path")
    import splice_bank

    external = key.startswith(splice_bank.PREFIX)
    root = splice_bank.root() if external else BANK
    p = (splice_bank.path_for(key) if external else BANK / key).resolve(strict=True)
    if (
        not p.is_relative_to(root.resolve())
        or not p.is_file()
        or p.suffix.lower() != ".wav"
        or p.stat().st_size > 16500000
    ):
        raise ValueError("Expected a local WAV in 音色库")
    meta = sf.info(p)
    if (
        meta.format not in ("WAV", "WAVEX")
        or not 0.04 <= meta.duration <= 12
        or meta.channels > 2
        or not 8000 <= meta.samplerate <= 96000
    ):
        raise ValueError("Use a mono/stereo one-shot from 40 ms to 12 s")
    x, sr = sf.read(p, dtype="float32", always_2d=True)
    if not np.isfinite(x).all() or np.max(abs(x)) < 1e-6:
        raise ValueError("Empty sample")
    return soxr.resample(x, sr, S), hashlib.sha256(p.read_bytes()).hexdigest()


def inventory(query, limit):
    if not 1 <= limit <= 48:
        raise ValueError("Limit 1–48")
    hits = []
    if BANK.is_dir() and not BANK.is_symlink():
        for p in sorted(BANK.rglob("*")):
            if p.suffix.lower() != ".wav" or p.is_symlink():
                continue
            key = str(p.relative_to(BANK))
            if not all(q in key.casefold() for q in query.casefold().split()):
                continue
            try:
                x, digest = one_shot(key)
            except (ValueError, OSError, RuntimeError):
                continue
            mag = np.abs(
                np.fft.rfft(x[:S] * np.hanning(min(len(x), S))[:, None], axis=0)
            ).mean(axis=1)
            hz = np.fft.rfftfreq(min(len(x), S), 1 / S)
            hits.append(
                dict(
                    sample=key,
                    seconds=round(len(x) / S, 3),
                    centroid_hz=round(float(np.average(hz, weights=mag + 1e-10))),
                    sha256=digest,
                )
            )
            if len(hits) >= limit:
                break
    return dict(
        folder=str(BANK),
        local=hits,
        built_in=["bell", "analog", "vocoder", "glass", "drift"],
        cloud=False,
    )


def add(s, layers, moves):
    import workbench as wb

    if not (layers or moves) or len(layers) > 12 or len(moves) > 48:
        raise ValueError("One scene accepts up to 12 layers and 48 moves")
    count = len(s["tracks"])
    for spec in layers:
        rows = [list(n) for n in sorted(spec.notes)]
        data = spec.model_dump(exclude={"notes", "pan", "db"})
        if any(
            not (
                0 <= a
                and 0.07 <= d <= 24
                and a + d <= s["duration"]
                and 28 <= k <= 98
                and 1 <= v <= 127
            )
            for a, d, k, v in rows
        ):
            raise ValueError("Check score bounds, notes or velocities")
        if spec.tone == "drift":
            data["tempo"] = s["bpm"]
        if spec.tone == "glass":
            for line in breaths(rows):
                if sum(line[-1][:2]) - line[0][0] > 32:
                    raise ValueError("Use glass phrases up to 32 s")
        if spec.tone == "vocoder":
            if (
                not spec.source
                or spec.source > count
                or s["tracks"][spec.source - 1].get("muted")
            ):
                raise ValueError("Select an existing audible modulator")
            if any(
                a + spec.lookahead < 0 or a + d + spec.lookahead > s["duration"]
                for a, d, *_ in rows
            ):
                raise ValueError("Modulator outside score")
        elif spec.source or spec.lookahead:
            raise ValueError("Only vocoder takes a source")
        if spec.tone == "sample":
            if (
                not spec.sample
                or not spec.root
                or any(abs(n[2] - spec.root) > 12 for n in rows)
            ):
                raise ValueError("Supply sample and MIDI root, within one octave")
            data["sha256"] = one_shot(spec.sample)[1]
            if (
                spec.expected_sha256 or spec.sample.startswith("splice/")
            ) and spec.expected_sha256 != data["sha256"]:
                raise ValueError("Recheck local sample and pass its expected_sha256")
            if spec.sample.startswith("splice/"):
                data["provider"] = "splice"
        elif spec.sample or spec.root:
            raise ValueError("Only sample takes a local WAV")
        name = wb.unique(s, "合成器")
        s["tracks"].append(
            dict(
                name=name,
                midi_name=name,
                instrument={"analog": "arp", "bell": "gl"}.get(spec.tone, "pad"),
                notes=rows,
                voice_design=data,
                origin="new_score",
                **(
                    {
                        "source_note": "Local licensed sample required. Do not redistribute raw audio."
                    }
                    if spec.tone == "sample"
                    else {}
                ),
                pan=spec.pan,
                db=spec.db,
                room=0.10 if spec.tone == "vocoder" else 0.18,
            )
        )
    edited = []
    for m in moves:
        if (
            m.points[0][1:] != (0, 0)
            or m.points[-1][1:] != (0, 0)
            or any(
                not (0 <= a <= s["duration"] and -24 <= db <= 5 and 0 <= depth <= 1)
                for a, db, depth in m.points
            )
            or any(b[0] - a[0] < 0.02999 for a, b in zip(m.points, m.points[1:]))
        ):
            raise ValueError(
                "Use increasing knots >=30 ms apart and return to unity/open at both ends"
            )
        for i, t in zip(m.tracks, wb.resolve_ids(s, m.tracks)):
            if "audio" in t or t.get("muted"):
                raise ValueError("Moves apply to active instruments only")
            lanes = t.setdefault("tone_moves", [])
            if any(
                max(o["points"][0][0], m.points[0][0])
                < min(o["points"][-1][0], m.points[-1][0])
                for o in lanes
            ):
                raise ValueError("Merge overlapping moves on a track")
            lanes.append(m.model_dump(exclude={"tracks"}))
            edited.append(i)
    wb.check(s)
    s.get("finish_pass", {}).pop("checks", None)
    return dict(
        added=list(range(count + 1, len(s["tracks"]) + 1)), shaped=sorted(set(edited))
    )


def shape(x, moves):
    for m in moves:
        ts, db, depth = zip(*m["points"])
        start = round(ts[0] * S)
        end = round(ts[-1] * S)
        if start < 0 or end > len(x) or end <= start:
            raise ValueError("Bad filter window")
        y = x[start:end]
        # Parallel dry / zero-phase muffled path keeps the downbeat in place.
        pad = max(0, start - S // 10)
        sos = sg.butter(2, m["cutoff"], fs=S, output="sos")
        dark = sg.sosfiltfilt(sos, x[pad : end + S // 10], axis=0)[
            start - pad : end - pad
        ]
        a = np.arange(start, end) / S
        mix = np.interp(a, ts, depth)[:, None]
        y[:] = (y + (dark - y) * mix) * 10 ** (np.interp(a, ts, db)[:, None] / 20)


def speak(carrier, mod):
    """18 speech bands. Use the moving envelopes only. No dry speech added."""
    if np.max(abs(mod)) < 1e-5:
        raise ValueError("Silent modulator")
    out = np.zeros_like(carrier)
    edges = np.geomspace(112, 7600, 19)
    smooth = sg.butter(2, 15, fs=S, output="sos")
    for lo, hi in zip(edges, edges[1:]):
        filt = sg.butter(2, [lo, hi], fs=S, btype="bandpass", output="sos")
        envelope = np.maximum(0, sg.sosfiltfilt(smooth, np.abs(sg.sosfilt(filt, mod))))
        out += (
            sg.sosfilt(filt, carrier, axis=0)
            * (envelope**0.72 * (lo / 500) ** 0.42)[:, None]
        )
    return out


def breaths(rows):
    """One voice. Ties connect, rests stay rests. Polyphony needs a second part."""
    line = []
    for n in sorted(rows):
        if line:
            a, d, *_ = line[-1]
            if n[0] - a < 0.025 or a + d - n[0] > min(0.065, n[1] * 0.45):
                raise ValueError("Glass is monophonic. Use separate parts for a chord")
            if n[0] > a + d + 0.5 / S:
                yield line
                line = []
        line.append(n)
    if line:
        yield line


def glass(x, tr):
    """A struck resonator turns into a bowed electronic voice across tied notes."""
    for line in breaths(tr["notes"]):
        start = line[0][0]
        end = sum(line[-1][:2])
        if start < 0 or end > len(x) / S + 1e-5 or end - start > 32:
            raise ValueError("Use glass phrases up to 32 s inside the project")
        knots, pitches, levels = [0.0], [line[0][2]], [line[0][3]]
        for left, right in zip(line, line[1:]):
            a = right[0] - start
            w = min(0.038, 0.38 * (right[0] - left[0]), 0.33 * right[1])
            knots.extend([a - w, a + w])
            pitches.extend([left[2], right[2]])
            levels.extend([left[3], right[3]])
        d = end - start
        t = np.arange(round(d * S)) / S

        def smooth(values):
            pos = np.interp(t, knots, np.arange(len(knots)))
            u = pos % 1
            return np.interp(
                np.floor(pos) + u * u * (3 - 2 * u), np.arange(len(knots)), values
            )

        bow = 1 - np.exp(-t / 0.53)
        pitch = smooth(pitches) + bow * 0.085 * np.sin(
            2 * np.pi * 4.77 * t + 0.37 * np.sin(5 * t)
        )
        ph = (2 * np.pi * 440 / S) * np.cumsum(2 ** ((pitch - 69) / 12))
        ring = np.exp(-t / 0.32)
        # A single attack per phrase. The top partials die into a vowel-like pair.
        air = np.sin(ph + 0.34 * bow * np.sin(2 * ph))
        y = (
            air
            + 0.23 * bow * np.sin(2 * ph + 0.2)
            + ring * (0.51 * np.sin(2.011 * ph) + 0.27 * np.sin(3.94 * ph))
        )
        y *= (
            fx.gate(t, min(0.019, d * 0.2), min(0.32, d * 0.4))
            * (smooth(levels) / 100) ** 1.4
        )
        y *= 0.73 + 0.28 * ring + 0.14 * bow * np.sin(np.pi * t / d)
        stereo = np.column_stack(
            [y * (1 + 0.23 * np.sin(3 * t)), y * (1 - 0.23 * np.sin(3 * t))]
        )
        fx.put(x, start, stereo, 1, tr.get("pan", 0))


def play(x, tr, files, tracks):
    p = tr["voice_design"]
    kind = p["tone"]
    if kind == "drift":
        import synth_touch

        return synth_touch.drift(x, tr)
    if kind == "glass":
        return glass(x, tr)
    if kind == "sample":
        sample, h = one_shot(p["sample"])
        if h != p["sha256"]:
            raise ValueError("Sample changed. Re-audition before use")
    for a, d, k, v, *_ in tr["notes"]:
        if not (
            28 <= k <= 98 and 0.07 <= d <= 24 and a >= 0 and a + d <= len(x) / S + 1e-5
        ):
            raise ValueError("Check timbre part")
        t = np.arange(round(d * S)) / S
        f = 440 * 2 ** ((k - 69) / 12)
        phase = 2 * np.pi * t * f
        if kind == "bell":
            y = sum(
                w * np.sin(phase * r) * np.exp(-t * decay)
                for r, w, decay in [
                    (1, 1, 1.55),
                    (2.003, 0.43, 2.3),
                    (3.012, 0.23, 3.9),
                    (4.74, 0.19, 7),
                    (6.81, 0.15, 10),
                ]
                if r * f < 17500
            )
            y *= fx.gate(t, 0.006, min(0.42, d * 0.48))
        elif kind == "sample":
            if abs(k - p["root"]) > 12:
                raise ValueError("Stay within one octave")
            y = soxr.resample(sample, S, S * 2 ** ((p["root"] - k) / 12))[: len(t)]
            y *= fx.gate(t[: len(y)], 0.002, min(0.075, len(y) / S * 0.35))[:, None]
        elif kind in ("analog", "vocoder"):
            # Detuned band-limited oscillator pair, slowly opening on sustained notes.
            y = np.zeros((len(t), 2))
            for ch, det in enumerate([0.9983, 1.0018]):
                ph = phase * det + 0.038 * np.sin(2 * np.pi * 4.8 * t + ch)
                for h in range(1, min(44, int(15300 / f)) + 1):
                    y[:, ch] += np.sin(ph * h + 0.21 * ch) / h ** (
                        0.81 if kind == "vocoder" else 1.17
                    )
            if kind == "analog":
                dark = fx.filt(y, min(5200, f * 2.3))
                opening = (
                    0.22 + 0.62 * np.sin(np.pi * np.minimum(t / d * 1.2, 1.0)) ** 2
                )
                y = dark + (y - dark) * opening[:, None]
            y *= fx.gate(t, min(0.11, d * 0.38), min(0.22, d * 0.42))[:, None]
        else:
            raise ValueError("Unknown tone")
        fx.put(x, a, y, (v / 100) ** 1.3, tr.get("pan", 0))
    if kind == "vocoder":
        j = p["source"] - 1
        if not 0 <= j < len(files) or tracks[j].get("muted"):
            raise ValueError("Vocoder needs a live earlier modulator")
        shift = round(p["lookahead"] * S)
        spans = []
        for a, d, *_ in sorted(tr["notes"]):
            i, b = round(a * S), round((a + d) * S)
            if spans and i <= spans[-1][1] + S // 5:
                spans[-1][1] = max(b, spans[-1][1])
            else:
                spans.append([i, b])
        for i, b in spans:
            if i + shift < 0 or b + shift > len(x):
                raise ValueError("Modulation outside score")
            # Read only the phrase plus filter history. Preserve natural silence between phrases.
            history = x[i:i]
            for u in range(i, b, 8 * S):
                v = min(u + 8 * S, b)
                l = max(i, u - S // 5)
                r = min(b, v + S // 5)
                mod = sf.read(
                    files[j],
                    start=l + shift,
                    stop=r + shift,
                    dtype="float32",
                    always_2d=True,
                )[0].mean(axis=1)
                dry = np.concatenate((history, x[u:r]))
                history = x[max(i, v - S // 5) : v].copy()
                if np.max(abs(mod)) < 1e-5:
                    x[u:v] = 0
                else:
                    part = speak(dry, mod)[u - l : v - l]
                    env = np.clip(
                        np.minimum(np.arange(u, v) - i, b - 1 - np.arange(u, v))
                        / (S * 0.024),
                        0,
                        1,
                    )
                    x[u:v] = part * env[:, None]
        if np.max(abs(x)) < 1e-6:
            raise ValueError("No modulator at the carrier notes")
