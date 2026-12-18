"""Replace the lead in a saved solo window. No chord doubles or parent media needed."""

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from typing import Literal

import numpy as np
import soundfile as sf
from pydantic import Field, model_validator
from scipy import signal

import guitar_motion as gm
import guitar_take as gt
import phrase_core as pc
import reaper_media as rm
import string_line as gl
from reaper_media import S
from workbench import Strict

EVENTS = ("notes", "cc", "midi_strokes", "pitch_bends", "fret_changes")
EDITABLE = set(EVENTS) | {"strums", "string_lines", "release_cents", "solo_arc"}


class Solo(Strict):
    support: int = Field(ge=1, le=100, strict=True, description="主音吉他轨号")
    start: float = Field(ge=0)
    end: float = Field(le=600)
    drive: float = Field(default=3.4, ge=0.3, le=5)
    delivery: Literal["classic", "touch", "amp", "phrase"] = "classic"
    lines: list[gl.Line] = Field(min_length=1, max_length=24)

    @model_validator(mode="after")
    def playable(self):
        if not 1 < self.end - self.start <= 90:
            raise ValueError("Use an isolated solo of up to 90 seconds")
        prev = self.start
        for line in self.lines:
            for st in line.strokes:
                gl.validate(st)
            length = sum(gl.duration(st) for st in line.strokes)
            if line.at < prev - 1e-6 or length > 18:
                raise ValueError("Separate overlapping or long lead phrases")
            prev = line.at + length
            if prev + line.tail + 0.55 > self.end:
                raise ValueError("Allow room for the last release and ambience")
        return self


def fast_runs(lines, start, end):
    """Keep complete picked gestures. Include a pickup and a resolving stroke if short."""
    found = []
    for line in lines:
        slots, _ = gm.schedule(line)
        times = line.at + slots
        seq = line.strokes
        i = 0

        def quick(k, slots=slots, seq=seq):
            scale = (slots[k + 1] - slots[k]) / gl.duration(seq[k])
            return all(
                n.seconds * scale <= 0.205 and n.move not in ("bend", "return")
                for n in seq[k].tones
            )

        while i < len(seq):
            if not quick(i):
                i += 1
                continue
            left = i
            while i < len(seq) and quick(i):
                i += 1
            if sum(len(v.tones) for v in seq[left:i]) < 5:
                continue
            a, b = map(float, (times[left], times[i]))
            pickup = (
                left
                and slots[left] - slots[left - 1] < 0.58
                and all(n.move not in ("bend", "return") for n in seq[left - 1].tones)
            )
            begin = float(times[left - 1]) if pickup else a - 0.08
            tail = (
                min(0.88, max(0.2, line.tail))
                if i == len(seq)
                else min(0.85, float(times[i + 1] - times[i]) * 0.93)
            )
            found.append((max(start, begin - 0.045), a, b, min(end, b + tail)))
    return found


def dynamic_amp(raw, exp, line, drive, model):
    """Use one amp nonlinearity. Shape the pickup before driving the cabinet."""
    clean = gt.fx.filt(gt.fx.filt(raw, 108, "highpass"), 4750)
    clean = 0.58 * clean + 0.42 * gt.fx.filt(clean, 1600)
    z = gm.amplify(gt, clean, drive * 0.67, model)
    z *= exp**0.67
    z[-700:] *= gl.ease(np.linspace(1, 0, 700))
    z = gt.fx.filt(gt.load_speaker(z), 4850)
    z = 0.76 * z + 0.24 * gt.fx.filt(z, 1500)
    return gm.pick_decay(z, line, 0.65, dry=raw)


def play(lines, start, end, drive, *, linked=False, delivery="classic", dry=False):
    model = Path(gt.__file__).with_name("bridge") / "MesaBoogieMk2b_Crunch.onnx"
    out = np.zeros((round(end * S) - round(start * S), 2), "f")
    seen = {}
    for l in lines:
        raw, exp = gm.body(
            gt,
            l,
            seen,
            join_model=True,
            linked=linked,
            expressive=delivery in ("touch", "phrase"),
        )
        if dry:
            i = round(l.at * S) - round(start * S)
            n = min(len(raw), len(out) - i)
            out[i : i + n] += raw[:n, None]
            continue
        if delivery in ("amp", "phrase"):
            z = dynamic_amp(raw, exp, l, drive, model)
        else:
            # Limit pick peaks into the amplifier. Carry one gain state through the slur.
            raw = gt.fx.filt(raw, 150, "highpass")
            raw = gt.fx.filt(raw, 4800)
            up = signal.resample_poly(raw, 3, 1)
            hit = signal.resample_poly(np.tanh(up * drive * 0.57), 1, 3)[: len(raw)]
            z = gm.amplify(gt, hit, 4.2, model)
            hot = signal.resample_poly(z, 3, 1)
            z = signal.resample_poly(np.tanh(1.08 * hot / (np.std(z) + 1e-6)), 1, 3)[
                : len(z)
            ]
            z *= np.sqrt(np.clip(exp, 0.05, 2))
            z[-700:] *= gl.ease(np.linspace(1, 0, 700))
            z = gt.load_speaker(z)
            z = gt.fx.filt(z, 5550)
            z = (
                0.64 * z
                + 0.37 * gt.fx.filt(z, 940)
                + 0.18 * gt.fx.filt(z, 2600, "highpass")
            )
        n = round(sum(gl.duration(st) for st in l.strokes) * S)
        gt.fx.put(
            out,
            (round(l.at * S) - round(start * S)) / S,
            z,
            10 ** ((l.level_db - pc.db(z[:n])) / 20),
            -0.065,
        )
    if not dry:
        gt.room(out, 0.199, 0.158)
        out[-S // 4 :] *= gl.ease(np.linspace(1, 0, S // 4))[:, None]
    # Match at the printed (or DI) stage, including the original room response.
    spans = fast_runs(lines, start, end) if delivery != "classic" else []
    if spans:
        ref = play(lines, start, end, drive, linked=linked, dry=dry)
        for begin, left, right, stop in spans:
            i, j, k, h = [
                round(x * S) - round(start * S) for x in (begin, left, right, stop)
            ]
            for lo, hi, first, last in ((i, j, 0, 1), (k, h, 1, 0)):
                w = gl.ease(np.linspace(first, last, hi - lo))[:, None]
                out[lo:hi] = ref[lo:hi] * w + out[lo:hi] * (1 - w)
            out[j:k] = ref[j:k]
    return out


def original(part):
    # Pick rotation, the global cabinet trim and clean-guitar ducking were calibrated
    # on the first take. Only retain its gestures, never chain revisions or audio.
    edit = part.get("solo_arc")
    return dict(part, **edit["calibration"]) if edit else part


def prepare_render(part):
    edit = part["solo_arc"]
    start, end = edit["start"], edit["end"]
    lines = [v for v in part["string_lines"] if start <= v["at"] < end]
    req = Solo(
        support=1,
        start=start,
        end=end,
        lines=lines,
        drive=edit["drive"],
        delivery=edit.get("delivery", "classic"),
    )
    return (
        round(start * S),
        round(end * S),
        play(
            req.lines,
            start,
            end,
            req.drive,
            linked=part.get("linked_frets", False),
            delivery=req.delivery,
        ),
    )


def preview(score, files, request):
    from guitar_entry import _replace

    j = request.support
    tr = pc.part(score, j)
    start, end = request.start, request.end
    a, b = pc.span(score, start, end, 90)
    f = files[j - 1]
    plan = score.get("revision", {}).get("plan", {})
    if (
        tr.get("instrument") != "lead"
        or tr.get("performance") != "recorded_contacts"
        or f.muted
        or tr.get("muted")
        or tr.get("audio")
        or tr.get("entry")
        or not f.offset <= a < b <= f.offset + f.frames
        or sf.info(f).subtype != "PCM_24"
        or plan.get("engine") not in ("guitar_take 5.11", "guitar_take 5.13")
    ):
        raise ValueError("Use a saved, active, recorded-contact lead")
    left, right = plan["solo"]
    if not start <= left < right <= end or any(
        not left <= l.at or l.at + sum(gl.duration(st) for st in l.strokes) > right
        for l in request.lines
    ):
        raise ValueError("Enclose the original solo and keep the melody within it")
    prior = tr.get("solo_arc")
    if prior and (prior["start"], prior["end"]) != (start, end):
        raise ValueError("Reuse the same insert boundaries")
    if not prior and any(
        not start <= v["at"] or v["at"] + v["hold"] > end for v in tr["strums"]
    ):
        raise ValueError("Sweep outside the isolated solo")
    if any(
        lo < at < lo + dur for lo, dur, *_ in tr["midi_strokes"] for at in (start, end)
    ):
        raise ValueError("Cut through an active stroke")
    for i in (a, b):
        if np.max(abs(rm.read(f, max(0, i - 441), i + 441)), initial=0) > 1e-5:
            raise ValueError("Choose silence at both insert boundaries")
    patch = gl.score(
        tr["name"],
        SimpleNamespace(
            lines=request.lines, performance=tr["performance"], drive=request.drive
        ),
    )
    result = dict(tr, strums=[])
    for key in EVENTS:
        result[key] = _replace(
            tr[key], start, end, [v for v in patch[key] if start <= v[0] < end]
        )
    pairs = [
        (v, r)
        for v, r in zip(tr["string_lines"], tr["release_cents"], strict=True)
        if not start <= v["at"] < end
    ]
    pairs.extend((v, None) for v in patch["string_lines"])
    pairs.sort(key=lambda pair: pair[0]["at"])
    result["string_lines"] = [v for v, _ in pairs]
    result["release_cents"] = [r for _, r in pairs]
    base = original(tr)
    result["solo_arc"] = {
        "start": start,
        "end": end,
        "drive": request.drive,
        "delivery": request.delivery,
        "calibration": {
            k: base[k] for k in ("strums", "string_lines", "release_cents")
        },
    }
    x = prepare_render(result)[2]
    if not np.isfinite(x).all() or np.max(abs(x)) >= f.gain:
        raise ValueError("Reduce lead levels for the current fader")
    return (
        result,
        x,
        {
            "lines": len(request.lines),
            "picks": len(patch["midi_strokes"]),
            "left_hand": len(patch["fret_changes"]),
            "removed_strums": len(tr["strums"]),
        },
    )


def revise(score, files, request):
    import guitar_print

    j = request.support
    new = deepcopy(score)
    new["tracks"][j - 1], x, report = preview(score, files, request)
    original_audio = guitar_print.print_part(score, j)
    if np.max(abs(original_audio - rm.read(files[j - 1], 0, None))) > 2e-5:
        raise ValueError("Original lead print has changed")
    return new, report, [(j, x)]
