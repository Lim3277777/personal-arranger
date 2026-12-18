"""Versioned, song-independent editing. Public musical positions start at bar 1, beat 1."""

import os, re, json, tempfile, subprocess
from pathlib import Path
from typing import Literal
import numpy as np
import soundfile as sf
import imageio_ffmpeg
import mido
from pydantic import BaseModel, ConfigDict, Field
import continuity as c, studio, performance, bowing, groove, phrasing, ensemble

NAMES = dict(
    pf="钢琴",
    ep="电钢琴",
    vn="小提琴",
    va="中提琴",
    vc="大提琴",
    vs="小提琴短弓",
    cs="大提琴短弓",
    vt="弦乐",
    fl="长笛",
    cl="单簧管",
    ob="双簧管",
    hp="竖琴",
    hn="圆号",
    tp="小号",
    tb="长号",
    ti="定音鼓",
    gl="钟琴",
    low="电子贝斯",
    finger="电贝斯",
    upright="低音提琴",
    kick="架子鼓",
    lead="电吉他",
    clean="电吉他",
    power="电吉他",
    pad="合成器",
    arp="合成器",
)
AMPS = dict(lead="lead", clean="glass", power="crunch")
GM_IN = {
    0: "pf",
    4: "ep",
    10: "gl",
    24: "clean",
    25: "clean",
    26: "clean",
    27: "clean",
    28: "clean",
    29: "lead",
    30: "power",
    32: "upright",
    33: "finger",
    34: "finger",
    38: "low",
    39: "low",
    40: "vn",
    41: "va",
    42: "vc",
    45: "vt",
    46: "hp",
    47: "ti",
    48: "vn",
    49: "vn",
    56: "tp",
    57: "tb",
    60: "hn",
    68: "ob",
    71: "cl",
    73: "fl",
    81: "arp",
    89: "pad",
}


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Part(Strict):
    instrument: str = Field(
        description="如 pf 钢琴、ep 电钢琴、lead/clean/power 电吉他、vn/va/vc 提琴、kick 架子鼓、finger 贝斯。全部代码见 score_view。"
    )
    notes: list[list[float]] = Field(
        min_length=1,
        max_length=20000,
        description="每音 [小节, 拍, 拍数, MIDI音高, 力度1到127]，小节与拍从1算，拍可有小数。鼓音高按GM。",
    )
    expression: bool = True
    db: float = Field(-24, ge=-48, le=-12)
    pan: float = Field(0, ge=-1, le=1)


class Section(Strict):
    bar: int = Field(ge=1)
    style: Literal["soft", "pocket", "drive"]
    energy: float = Field(ge=0, le=1)


class Change(Strict):
    op: Literal[
        "gain",
        "swell",
        "velocity",
        "transpose",
        "replace",
        "instrument",
        "guitar_touch",
        "bow",
        "mute",
        "unmute",
    ]
    tracks: list[int] = Field(min_length=1, max_length=100)
    start_bar: int = Field(1, ge=1)
    start_beat: float = Field(1, ge=1)
    end_bar: int | None = Field(None, ge=1)
    end_beat: float = Field(1, ge=1)
    value: float | None = Field(
        None, description="gain/swell 分贝，velocity 倍率，transpose 半音数"
    )
    instrument: str | None = None
    notes: list[list[float]] | None = None


def musical_notes(s, instrument, rows):
    n, beat = c.grid(s)
    out = []
    for row in rows:
        if len(row) != 5:
            raise ValueError("Expect [bar,beat,beats,pitch,velocity]")
        bar, b, length, key, vel = row
        if (
            not all(float(k).is_integer() for k in (bar, key, vel))
            or not 1 <= vel <= 127
            or not 0 <= key <= 127
        ):
            raise ValueError("Invalid bar, pitch or velocity")
        a = c.time_at(s, int(bar), b)
        dur = length * beat
        if dur < 0.025 or a + dur > s["duration"] + 0.00001:
            raise ValueError("Note ends outside the project")
        e = [round(a, 7), round(dur, 7), int(key), int(vel)]
        if instrument == "kick":
            if key not in groove.PERC:
                raise ValueError("Unsupported GM percussion key")
            e.append(groove.PERC[key])
        out.append(e)
    return sorted(out)


def tune(tr, express=True):
    kind = tr["instrument"]
    if not tr.get("notes"):
        raise ValueError("No notes in part")
    if kind == "kick":
        tr.setdefault("flow", {}).update(kit=True, live_kit=True)
    if kind in AMPS:
        tr["amp"] = AMPS[kind]
        if express:
            performance.enable_touch(tr)
            tr["auto_touch"] = True
    return tr


def add_part(s, part):
    kind = part.instrument
    if kind not in NAMES:
        raise ValueError("Unknown instrument. Call score_view() for available codes.")
    name = unique(s, NAMES[kind])
    tr = dict(
        instrument=kind,
        name=name,
        midi_name=name,
        db=part.db,
        pan=part.pan,
        notes=musical_notes(s, kind, part.notes),
    )
    s["tracks"].append(tune(tr, part.expression))
    if part.expression and kind in bowing.KINDS:
        tr["written_durations"] = [e[1] for e in tr["notes"]]
        bowing.arrange(s, 0.9, [len(s["tracks"])])
        tr["auto_bow"] = True


def unique(s, name):
    used = {t["name"] for t in s["tracks"]}
    if name not in used and name + " 1" not in used:
        return name
    if name in used:
        t = next(t for t in s["tracks"] if t["name"] == name)
        if name + " 1" not in used:
            t["midi_name"] = t["name"] = name + " 1"
    return next(
        name + " " + str(k) for k in range(2, 105) if name + " " + str(k) not in used
    )


def check(s):
    c.grid(s)
    if not 1 <= len(s["tracks"]) <= 100 or s["duration"] > 900:
        raise ValueError("Use 1–100 parts, up to 15 minutes.")
    if len({t["name"].casefold() for t in s["tracks"]}) != len(s["tracks"]):
        raise ValueError("Duplicate track name")
    for tr in s["tracks"]:
        studio.safe(tr["name"])
        if "audio" in tr:
            continue
        if not tr["notes"] or any(
            e[0] + e[1] > s["duration"] + 0.002 for e in studio.notes(tr)
        ):
            raise ValueError("Part outside project")
        if "strokes" in tr.get("flow", {}):
            performance.groups(tr)
        phrasing.validate(tr, s["duration"])


def resolve_ids(s, ids):
    if (
        not ids
        or len(set(ids)) != len(ids)
        or min(ids) < 1
        or max(ids) > len(s["tracks"])
    ):
        raise ValueError("Check one-based track numbers")
    return [s["tracks"][i - 1] for i in ids]


def overview(s, start=1, bars=4, tracks=None):
    if s is None:
        return dict(
            instruments=NAMES,
            gm_drums=groove.PERC,
            grid="[bar,beat,duration in beats,MIDI note,velocity]",
            styles=["soft", "pocket", "drive"],
        )
    if not 1 <= bars <= 16:
        raise ValueError("Choose up to 16 bars")
    n, b = c.grid(s)
    lo = c.time_at(s, start)
    hi = min(lo + bars * n * b, s["duration"])
    if tracks:
        resolve_ids(s, tracks)

    def event(e):
        pos = round(e[0] / b, 5)
        return [1 + int(pos // n), round(1 + pos % n, 5), round(e[1] / b, 5), *e[2:5]]

    rows = []
    for i, t in enumerate(s["tracks"], 1):
        ev = t.get("notes", [])
        row = dict(
            track=i,
            name=t["name"],
            instrument=t.get("instrument", "audio"),
            role=ensemble.role(t),
            notes=len(ev),
            muted=t.get("muted", False),
            touch=bool(t.get("guitar_touch")),
            bow=bool(t.get("bow")),
        )
        if tracks and i in tracks:
            notes = [event(e) for e in ev if e[0] < hi and e[0] + e[1] > lo]
            row.update(
                events=notes[:256],
                truncated=len(notes) > 256,
                ride_db=[p for p in t.get("ride_db", []) if lo <= p[0] < hi][:50],
                rests=t.get("flow", {}).get("rests", []),
            )
        rows.append(row)
    return dict(
        title=s["title"],
        bpm=s["bpm"],
        meter=s.get("meter", [4, 4]),
        seconds=s["duration"],
        markers=s.get("markers", []),
        band=s.get("band_indices", []),
        history=s.get("revision"),
        chords=s.get("chords", [])[start - 1 : start + bars - 1],
        tracks=rows,
    )


def local_gain(tr, a, b, db, rise, duration):
    if db is None or not -24 <= db <= 9 or b - a < 0.12:
        raise ValueError("Choose -24 to +9 dB and at least 120 ms")
    old = tr.get("ride_db") or [[0, 0]]
    ramp = min((b - a) / 4, 0.19)
    pts = (
        [[a, 0], [a + (b - a) * 0.71, db], [b, 0]]
        if rise
        else [[a, 0], [a + ramp, db], [b - ramp, db], [b, 0]]
    )
    # Keep all existing breakpoints. Snap added knots to avoid duplicate automation steps.
    times = {t for t, _ in old}
    for t, v in pts:
        if not any(abs(t - y) < 0.01001 for y in times):
            times.add(t)
    ot, ov = zip(*old)
    dt, dv = zip(*pts)
    cv = [
        [float(t), round(float(np.interp(t, ot, ov) + np.interp(t, dt, dv)), 6)]
        for t in sorted(times)
    ]
    tr["ride_db"] = performance.curve(cv, duration)


def edit(s, ops):
    if not 1 <= len(ops) <= 64:
        raise ValueError("Provide 1–64 changes")
    for op in ops:
        what = op.op
        whole = what in ("instrument", "bow", "guitar_touch", "mute", "unmute")
        if whole and (
            op.start_bar != 1
            or op.start_beat != 1
            or op.end_bar is not None
            or op.end_beat != 1
        ):
            raise ValueError("This action changes a whole part")
        if (
            (op.notes is not None) != (what == "replace")
            or (op.instrument is not None) != (what == "instrument")
            or (op.value is not None)
            != (what in ("gain", "swell", "velocity", "transpose"))
        ):
            raise ValueError("Check fields for this operation")
        if op.end_bar is None and op.end_beat != 1:
            raise ValueError("Provide an end bar")
        a = c.time_at(s, op.start_bar, op.start_beat)
        n, unit = c.grid(s)
        if op.end_bar is not None and op.end_beat >= n + 1:
            raise ValueError("Check end beat")
        b = (
            ((op.end_bar - 1) * n + op.end_beat - 1) * unit
            if op.end_bar is not None
            else s["duration"]
        )
        if not a < b <= s["duration"] + 0.000001:
            raise ValueError("Bad time range")
        for idx, tr in zip(op.tracks, resolve_ids(s, op.tracks)):
            if what in ("gain", "swell"):
                local_gain(tr, a, b, op.value, what == "swell", s["duration"])
                continue
            if what in ("mute", "unmute"):
                tr["muted"] = what == "mute"
                continue
            if "audio" in tr:
                raise ValueError("Preserve original audio; use gain, swell or mute")
            if what == "guitar_touch":
                performance.enable_touch(tr)
                continue
            if what == "bow":
                bowing.arrange(s, 0.9, [idx])
                continue
            notes = tr["notes"]
            # Retract only overlaps the automatic bow planner itself added. A tied
            # note in the written score is still protected across the edit boundary.
            if tr.get("auto_bow") and tr.get("written_durations"):
                for note, duration in zip(notes, tr["written_durations"], strict=True):
                    note[1] = duration
            hits = [e for e in notes if a <= e[0] < b]
            if not hits and what != "replace":
                raise ValueError("No attacks here")
            if what == "velocity":
                if not 0.1 <= op.value <= 2:
                    raise ValueError("Use velocity ratio 0.1–2")
                for e in hits:
                    e[3] = int(np.clip(round(e[3] * op.value), 1, 127))
            elif what == "transpose":
                if (
                    ensemble.role(tr) == "drums"
                    or not op.value.is_integer()
                    or abs(op.value) > 24
                ):
                    raise ValueError("Transpose pitched notes by at most two octaves")
                for e in hits:
                    e[2] += int(op.value)
                if "strokes" in tr.get("flow", {}) and not tr.get("auto_touch"):
                    performance.groups(tr)
            elif what == "instrument":
                k = op.instrument
                if k not in NAMES or k == "kick" or ensemble.role(tr) == "drums":
                    raise ValueError("Select a pitched instrument")
                keep = {
                    k0: tr[k0]
                    for k0 in ["pan", "db", "room", "ride_db", "muted", "take_seed"]
                    if k0 in tr
                }
                if "cc" in tr and not tr.get("bow"):
                    keep["cc"] = tr["cc"]
                name = (
                    unique(s, NAMES[k])
                    if NAMES[k] != NAMES.get(tr["instrument"])
                    else tr["name"]
                )
                tr.clear()
                tr.update(
                    keep,
                    instrument=k,
                    name=name,
                    midi_name=name,
                    notes=[e[:4] for e in notes],
                )
                tune(tr)
                if k in bowing.KINDS and not tr.get("cc"):
                    tr["written_durations"] = [e[1] for e in tr["notes"]]
                    bowing.arrange(s, 0.9, [idx])
                    tr["auto_bow"] = True
                s.pop("band_indices", None)
            elif what == "replace":
                if any(e[0] + e[1] > b + 0.0001 for e in hits):
                    raise ValueError(
                        "Include the whole final note to preserve tied tails"
                    )
                if (tr.get("bow") and not tr.get("auto_bow")) or (
                    "strokes" in tr.get("flow", {}) and not tr.get("auto_touch")
                ):
                    raise ValueError(
                        "Write notes on the source before adding hand-authored bows/strokes"
                    )
                new = musical_notes(s, tr["instrument"], op.notes)
                if any(e[0] < a - 0.00001 or e[0] + e[1] > b + 0.00001 for e in new):
                    raise ValueError("Stay inside the passage")
                if any(
                    max(u, e[0]) < min(z, e[0] + e[1])
                    for u, z in tr.get("flow", {}).get("rests", [])
                    for e in new
                ):
                    raise ValueError("Keep written rests")
                tr["notes"] = sorted([e for e in notes if not a <= e[0] < b] + new)
            if what in ("transpose", "replace", "velocity"):
                if tr.get("auto_touch"):
                    tr["flow"].pop("strokes", None)
                    tr["flow"].pop("strum", None)
                    performance.enable_touch(tr)
                if tr.get("auto_bow"):
                    tr.pop("bow", None)
                    tr["cc"] = [e for e in tr.get("cc", []) if e[1] not in (1, 11)]
                    tr["written_durations"] = [e[1] for e in tr["notes"]]
                    bowing.arrange(s, 0.9, [idx])
    check(s)


def read_input(source, kind, root, folder, s, voice):
    if Path(source).is_absolute():
        raise ValueError("Use a relative file inside the music folder")
    p = (root.parent / source).resolve(strict=True)
    if (
        not p.is_relative_to(root.parent)
        or p.is_relative_to(root.parent / "编曲工具")
        or not p.is_file()
    ):
        raise ValueError("Choose a local music file")
    if kind == "midi":
        import ingest

        if p.suffix.lower() not in (".mid", ".midi") or p.stat().st_size > 8_000_000:
            raise ValueError("Use a standard MIDI file")
        data = ingest.read_midi(p)
        if (
            data["unclosed_notes"]
            or data.get("meter_changes")
            or any(
                abs(mido.tempo2bpm(v) - data["bpm"]) > 0.001
                for _, v in data["source_tempos_us"]
            )
        ):
            raise ValueError("Use fixed meter and tempo MIDI without stuck notes")
        if data["duration"] > 900:
            raise ValueError("MIDI too long")
        s.update(bpm=data["bpm"], meter=data["meter"], duration=data["duration"])
        for row in data["tracks"]:
            k = (
                "kick"
                if row["instrument"] == "kick"
                else GM_IN.get(row.get("program", 0), "pf")
            )
            name = unique(s, NAMES[k])
            row.update(instrument=k, name=name, midi_name=name)
            if k == "kick":
                row.pop("program", None)
            s["tracks"].append(tune(row, False))
        return
    if (
        p.suffix.lower()
        not in (
            ".wav",
            ".m4a",
            ".mp3",
            ".aiff",
            ".aif",
            ".flac",
            ".caf",
            ".mp4",
            ".mov",
        )
        or p.stat().st_size > 2_000_000_000
    ):
        raise ValueError("Select a local music recording")
    with tempfile.TemporaryDirectory(dir=folder) as td:
        temp = Path(td)
        wav = temp / "input.wav"
        subprocess.run(
            [
                imageio_ffmpeg.get_ffmpeg_exe(),
                "-nostdin",
                "-v",
                "error",
                "-protocol_whitelist",
                "file,pipe",
                "-i",
                str(p),
                "-map",
                "0:a:0",
                "-t",
                "901",
                "-ac",
                "2",
                "-ar",
                "44100",
                "-c:a",
                "pcm_f32le",
                str(wav),
            ],
            check=True,
            timeout=150,
        )
        length = sf.info(wav).duration
        if not 0.23 < length < 898 or kind == "hum" and length > 180:
            raise ValueError(
                "Use up to 3 minutes of humming or a recording under 898 seconds."
            )
        s["duration"] = length + 1.5
        if kind == "audio":
            y = sf.read(wav, dtype="float32")[0]
            if not np.isfinite(y).all() or y.std() < 1e-6:
                raise ValueError("Silent recording")
            wav.rename(folder / "录音.wav")
            s["tracks"].append(dict(name="人声", audio="录音.wav", db=-18, room=0))
            return
        if kind != "hum" or voice not in NAMES or voice == "kick":
            raise ValueError("Use midi, hum or audio")
        target = temp / "pitched"
        subprocess.run(
            [
                str(Path(__file__).with_name("run").resolve()),
                "hum",
                str(wav),
                str(target),
                "--bpm",
                str(s["bpm"]),
            ],
            env=dict(os.environ, UV_OFFLINE="1"),
            check=True,
            timeout=240,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        melody = json.loads((target / "legato.json").read_text())["tracks"][0]
        name = NAMES[voice]
        melody.update(instrument=voice, name=name, midi_name=name)
        s["tracks"].append(tune(melody))


def compose(s, chords, sections, melody_track, style, amount):
    import bandwriter

    if s.get("band_indices"):
        raise ValueError("A band is already present. Branch from the melody version.")
    start = len(s["tracks"])
    report = bandwriter.write(s, chords, sections, melody_track, style, amount)
    guitar = s["tracks"][start + 1]
    if "strokes" in guitar.get("flow", {}):
        guitar["auto_touch"] = True
    for k in NAMES.values():
        pair = [
            t
            for t in s["tracks"]
            if t["name"] == k
            or t["name"].startswith(k + " ")
            and t["name"][len(k) + 1 :].isdigit()
        ]
        if len(pair) > 1 and k + " 1" not in [t["name"] for t in pair]:
            for tr in pair:
                if tr["name"] == k:
                    tr["name"] = tr["midi_name"] = k + " 1"
    if not s.get("markers"):
        s["markers"] = [
            [x["style"], (x["bar"] - 1) * 240 / s["bpm"]] for x in report["sections"]
        ]
    s.update(
        chords=report["chords"],
        sections=report["sections"],
        band_indices=list(range(start + 1, start + 5)),
    )
    return report


def build(
    root,
    title,
    bpm,
    bars,
    meter,
    parts,
    source,
    kind,
    voice,
    seed,
    chords,
    sections,
    style,
):
    studio.safe(title)
    if (
        len(title.encode()) > 128
        or not 10 <= bpm <= 400
        or not 1 <= bars <= 512
        or not 0 <= seed < 2**32
    ):
        raise ValueError("Check title, tempo, bars or seed")
    if len(meter) != 2:
        raise ValueError("Use [numerator, denominator]")
    s = dict(
        title=title,
        bpm=bpm,
        meter=meter,
        seed=seed,
        tracks=[],
        duration=2,
        stem_names="plain",
    )
    n, beat = c.grid(s)
    if chords is not None:
        bars = len(chords)
    if not source:
        s.update(bars=bars, duration=n * beat * bars + 1.5)
    if s["duration"] > 900 or not bars:
        raise ValueError("Use at most 15 minutes")
    number = (
        max(
            [int(m[1]) for x in root.iterdir() if (m := re.match(r"^(\d+) ", x.name))]
            + [0]
        )
        + 1
    )
    final = root / f"{number:03d} {title}"
    with tempfile.TemporaryDirectory(dir=root, prefix=".new-") as tmp:
        folder = Path(tmp) / "01 V1"
        folder.mkdir()
        if source:
            read_input(source, kind, root, folder, s, voice)
        for part in parts or []:
            add_part(s, part)
        result = {}
        if chords is not None or sections:
            result = compose(s, chords, sections, None, style, 0.8)
        check(s)
        if not source:
            s["source_policy"] = "voice_only"
            for track in s["tracks"]:
                if "audio" not in track and track.get("notes"):
                    track["origin"] = "new_score"
        dst = folder / (title + " 源谱.json")
        studio.midi(folder / (title + ".mid"), s)
        studio.dump(dst, s)
        final.mkdir()
        try:
            folder.rename(final / folder.name)
        except Exception:
            final.rmdir()
            raise
    return dict(path=final / folder.name / dst.name, band=result)


def mix_excerpt(score, paths, indices, start, end):
    lo = round(start * c.S)
    hi = round(end * c.S)
    out = np.zeros((hi - lo, 2), np.float32)
    if indices:
        resolve_ids(score, indices)
    for i, p in enumerate(paths, 1):
        if indices and i not in indices:
            continue
        if score["tracks"][i - 1].get("muted"):
            continue
        y = c.read_mix(score, p, lo, hi)
        out[: len(y)] += y
    if not np.isfinite(out).all():
        raise ValueError("Invalid audio")
    return out


def listen(clips, output, match=True):
    levels = [c.level(x) for x in clips]
    minimum = min(levels)
    gains = []
    for level, x in zip(levels, clips):
        if level <= -88:
            raise ValueError("No audible notes here. Try a wider passage")
        db = max(-18, minimum - level) if match else 0
        ramp = np.sin(np.linspace(0, np.pi / 2, min(1323, len(x) // 2)))[:, None] ** 2
        x[: len(ramp)] *= ramp
        x[-len(ramp) :] *= ramp[::-1]
        x *= 10 ** (db / 20)
        gains.append(db)
    z = (
        np.concatenate([clips[0], np.zeros((round(c.S * 0.75), 2), "f"), clips[1]])
        if len(clips) == 2
        else clips[0]
    )
    common = min(4.0, 0.84 / float(abs(z).max()))
    subprocess.run(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-v",
            "error",
            "-nostdin",
            "-n",
            "-f",
            "f32le",
            "-ar",
            str(c.S),
            "-ac",
            "2",
            "-i",
            "-",
            "-c:a",
            "aac",
            "-b:a",
            "256k",
            str(output),
        ],
        input=(z * common).astype("<f4").tobytes(),
        check=True,
    )
    return dict(
        path=str(output),
        source_rms_dbfs=levels,
        match_db=gains,
        playback_gain=common,
        second_clip_at=(len(clips[0]) / c.S + 0.75 if len(clips) == 2 else None),
    )
