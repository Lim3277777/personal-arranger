"""Independent guitar takes. No vocal, printed guide or vocal-controlled effects in the band."""

from typing import Literal
from pathlib import Path
import tempfile
import sys
import guitar_motion
import guitar_sweep
import numpy as np
from scipy import signal
from pydantic import Field
import sound as fx
import live_string as live
import string_line as gl
from functools import lru_cache
import json, soundfile as sf
import lead, phrase_core as pc, reaper_media as rm, phrase_studio as ps, review
from workbench import Strict

S = 44100


class Take(Strict):
    snapshot: str
    lead_track: int = Field(ge=1)
    voice_tracks: list[int] = Field(min_length=1, max_length=12)
    support: list[int] = Field(min_length=1, max_length=6)
    lines: list[gl.Line] = Field(min_length=1, max_length=160)
    solo: tuple[float, float]
    drive: float = Field(default=1.0, ge=0.2, le=2.2)
    cabinet: Literal["studio", "original"] = "studio"
    playing: Literal["phrase", "classic"] = "phrase"
    join_model: bool = Field(
        default=True,
        description="按实际拨片换音前后的力度修整突跳，并检查主奏和支撑扫弦。旧处理用 false。",
    )
    verify_decay: bool = Field(
        default=True,
        description="离线复核长单拨干声和箱体后的整体衰减，跳过短音与连奏。",
    )
    follow_dry: bool = Field(
        default=True,
        description="按实际干声引导持续单拨的衰减，跳过短音、推弦和连音。关闭可复现旧处理。",
    )
    pick_decay: float = Field(
        default=1.18,
        ge=0,
        le=1.6,
        description="主奏拨弦后的衰减强度，仅用于 phrase。0 复现 5.6。",
    )
    release_cents: list[float | None] = Field(
        default_factory=list,
        max_length=160,
        description="phrase 逐句收音的下滑音分，0 平收，空值沿用原曲线。只处理末音超过 290 毫秒的乐句。",
    )
    band_window: Literal["full", "solo"] = "full"
    echo: float = Field(default=0.049, ge=0, le=0.16)
    strums: list[guitar_sweep.Sweep] = Field(
        default_factory=list,
        max_length=800,
        description="扫弦取代指定节奏轨在试听段内的原弹法。主奏仅在留白中扫弦。需 band_window=solo。",
    )
    strum_db: float = Field(default=-29.4, ge=-46, le=-22)
    support_db: float = Field(default=-33, ge=-48, le=-24)


def routed(s, plan):
    n = len(s["tracks"])
    ids = [plan.lead_track, *plan.support, *plan.voice_tracks]
    if len(set(ids)) != len(ids) or max(ids) > n or min(ids) < 1:
        raise ValueError("Verify track IDs")
    if pc.part(s, plan.lead_track).get("instrument") != "lead":
        raise ValueError("Choose a lead")
    if any(
        pc.part(s, i).get("instrument") not in ("power", "double", "clean")
        for i in plan.support
    ):
        raise ValueError("Expected scored guitar parts")
    reject = set(plan.voice_tracks)
    for i, t in enumerate(s["tracks"], 1):
        if (
            "audio" in t
            or t.get("vocal_guide")
            or any(
                k in t.get("name", "").lower()
                for k in ("人声", "和声人声", "原唱", "vocals", "vocal", "歌声")
            )
        ):
            reject.add(i)
    while True:
        prior = len(reject)
        for i, t in enumerate(s["tracks"], 1):
            if (t.get("voice_design") or {}).get("source") in reject:
                reject.add(i)
        if len(reject) == prior:
            break
    if any(not pc.part(s, i).get("notes") for i in plan.support):
        raise ValueError("Missing scored accompaniment")
    if reject.intersection([plan.lead_track, *plan.support]):
        raise ValueError("Vocal dependency on a selected track")
    return sorted(set(range(1, n + 1)) - reject - set(ids))


def colour(x, drive, clean=False):
    # A soft parallel path keeps transient/pitch detail through both gain stages.
    src = fx.filt(x, 94, "highpass")
    pre = src - 0.54 * fx.filt(src, 370) + 0.26 * fx.filt(src, [1100, 2800], "bandpass")
    z = signal.resample_poly(pre, 3, 1)
    k = (0.33 if clean else 1.02) * drive
    z = (np.tanh(z * k + 0.11) - np.tanh(0.11)) / k
    z = signal.resample_poly(z, 1, 3)[: len(x)]
    z = fx.filt(z, 85, "highpass")
    y = fx.filt(
        0.73 * z + 0.27 * src if clean else 0.90 * z + 0.10 * src,
        5250 if clean else 4270,
        order=4,
    )
    y -= 0.06 * fx.filt(y, [360, 660], "bandpass")
    y += 0.17 * fx.filt(y, [1470, 2180], "bandpass")
    y -= 0.31 * fx.filt(y, [2670, 3620], "bandpass")
    return fx.filt(y, 76, "highpass")


@lru_cache(1)
def bank():
    return json.loads((Path(__file__).with_name("bridge") / "index.json").read_text())[
        "samples"
    ]


@lru_cache(64)
def wav(key):
    y, r = sf.read(Path(__file__).with_name("bridge") / (key + ".flac"))
    if r != S or y.ndim != 1:
        raise ValueError("Expected a guitar DI")
    y = fx.filt(y, 68, "highpass")
    return y / max(np.sqrt(np.mean(y[1900:4200] ** 2)), 1e-6)


@lru_cache(64)
def preroll(key):
    # Measure on the dry take, before mapping pitch. Preserve 1.7 ms
    # of the real pick motion, including the quiet part before contact.
    y = np.abs(wav(key)[: round(0.10 * S)])
    crossing = np.flatnonzero(y >= 0.165 * np.max(y))
    return max(0, int(crossing[0]) - round(0.0017 * S)) if len(crossing) else 0


def pick(p, offset, force, idx):
    # Alternate actual pick attacks, always preferring nearby frets.
    group = "p" if force < 65 else "f"

    def cost(k):
        return (
            abs(p - bank()[k][0])
            + (0.83 if k[0] != group else 0)
            + (0.29 if k[-1] != str(1 + idx % 2) else 0)
        )

    key = min(bank(), key=cost)
    # D5 has only one soft take. Use a real alternate at the same
    # pitch on the second pass and tame its brighter pick transient.
    tame = group == "p" and key.startswith("p") and idx % 2 and key.endswith("-1")
    if tame:
        key = "f" + key[1:-1] + "2"
    n, dev, _ = bank()[key]
    y = wav(key)[preroll(key) :]
    step = np.exp2((p - n + offset - dev * 0.92) / 12)
    loc = np.cumsum(step) - step
    if loc[-1] > len(y) - 2 or abs(p - n) > 3:
        return live.source("soft" if force < 82 else "hard", p, offset, force)
    result = np.interp(loc, np.arange(len(y)), y)
    if tame:
        result -= 0.53 * fx.filt(result, 1250, "highpass")
    return result


def fingering(st, j):
    tone = st.tones[j]
    # Relative strength of the fretting hand. Avoid applying a second decay.
    delta = tone.force - st.tones[j - 1].force
    return float(
        np.clip(
            (0.89 if tone.move == "pull" else 1.02)
            * (1 + 0.32 * np.tanh(delta / 28) + 0.12 * np.tanh((tone.force - 72) / 23)),
            0.52,
            1.39,
        )
    )


def damping(st, nxt):
    # Continuously choose how much of the previous string remains underneath a new pick.
    a, b = st.tones[-1], nxt.tones[0]
    emphasis = live.ease((b.force - a.force + 1) / 22)
    held = live.ease((a.seconds - 0.33) / 0.39)
    crossing = (
        live.ease((abs(b.pitch - a.pitch) - 1) / 4) if st.string != nxt.string else 0.0
    )
    depth = 1 - (1 - 0.83 * held) * (1 - 0.90 * emphasis) * (1 - 0.87 * crossing)
    gap = min(0.32 * a.seconds, 0.010 + 0.018 * depth + 0.006 * emphasis)
    return gap, float(depth), float(0.051 - 0.029 * depth)


def alternates(strokes, seen=None, legacy=False):
    if seen is None:
        seen = {}
    for st in strokes:
        root = st.tones[0]
        # This DI bank is indexed by note, not by fretboard position.
        key = (st.string if legacy else None), root.pitch, root.force >= 65
        seq = seen.get(key, 0)
        yield seq
        seen[key] = seq + 1


@lru_cache(1)
def speaker():
    h, r = sf.read(Path(__file__).with_name("bridge") / "cabinet.wav", dtype="float32")
    if r != S or h.ndim != 1 or not np.isfinite(h).all():
        raise ValueError("Invalid speaker response")
    return h


def load_speaker(y):
    # Apply once, after the two gain stages are combined. Preserve an unbroken decay.
    h = speaker()
    return signal.oaconvolve(y, h, mode="full")


def attack(st, at, tail, again, variant=0):
    t, p, _ = live.gestures(st, at, tail, S)
    root = st.tones[0]
    # Keep the vibrating tail across a left hand contact, with a shorter,
    # locally recorded fret transient. Re-picking starts a fresh DI.
    # Playing pressure settles after striking a fret.
    detune = 0.074 * np.exp(-t / 0.059) + 0.016 * np.sin(t * 10 + at)
    detune -= 0.16 * live.ease((t - gl.duration(st) + 0.044) / max(0.10, tail * 0.61))
    y = pick(root.pitch, p - root.pitch + detune, root.force, variant)
    shape = np.ones_like(t)
    t0 = 0
    for j, n in enumerate(st.tones):
        if j and n.move in ("hammer", "pull"):
            energy = fingering(st, j)
            a = round(t0 * S)
            size = min(len(y) - a, round(0.115 * S))
            dt = np.arange(size) / S
            h = live.source("finger", n.pitch, dt * 0, n.force)
            shape *= 1 - 0.17 * live.ease((t - t0 + 0.013) / 0.014) * np.exp(
                -np.maximum(t - t0, 0) / 0.074
            )
            y[a : a + size] += (
                0.32
                * energy
                * fx.filt(h, 1020, "highpass")
                * np.exp(-dt / 0.023)
                * live.ease(dt / 0.0013)
            )
            shape *= 1 + 0.38 * energy * live.ease((t - t0) / 0.004) * np.exp(
                -np.maximum(t - t0, 0) / 0.055
            )
        t0 += n.seconds
    # Articulation is event dependent: re-excite the target harmonic at a contact,
    # without transplanting the original pick or flattening the release.
    age = t.copy()
    tc = 0
    for ii, note in enumerate(st.tones):
        if ii and note.move in ("hammer", "pull"):
            age += live.ease((t - tc) / 0.003) * (t - tc + 0.058 - age)
        tc += note.seconds
    shape *= 0.88 + 0.35 * np.exp(-age / 0.080)
    y = y * shape * (root.force / 80) ** 1.01
    low = fx.filt(y, 1180, order=1)
    y = low + (y - low) * (0.53 + 0.47 * np.exp(-age / 0.088))
    y *= 1 - 0.08 * live.ease((t - 0.11) / 0.66)
    if again:
        tap, _ = lead.take(f"lift-{lead.closest('lift', root.pitch)}")
        size = min(len(y), round(0.038 * S))
        y[:size] += 0.105 * tap[:size] * np.sin(np.linspace(0, np.pi, size)) ** 2

    y *= live.ease(t / 0.001)
    y += fx.filt(y, 1800, "highpass") * (0.45 * np.exp(-t / 0.020))
    u = (t - gl.duration(st)) / tail
    y -= 0.77 * fx.filt(y, 1550, "highpass") * live.ease(u * 1.9)
    y *= (1 - live.ease(u)) ** 1.45
    if tail > 0.12:
        tap, _ = lead.take(f"lift-{lead.closest('lift', st.tones[-1].pitch)}")
        a = round((gl.duration(st) + tail * 0.19) * S)
        size = min(len(y) - a, len(tap), round(0.106 * S))
        y[a : a + size] += 0.067 * tap[:size] * np.sin(np.linspace(0, np.pi, size)) ** 2
    return y


def phrase(line, drive, cabinet="studio", seen=None):
    dur = sum(gl.duration(k) for k in line.strokes)
    if dur > 18:
        raise ValueError("Separate phrases exceeding 18 s")
    di = np.zeros(round((dur + line.tail + 0.025) * S))
    pos = 0
    for j, (st, variant) in enumerate(
        zip(line.strokes, alternates(line.strokes, seen))
    ):
        length = gl.duration(st)
        nxt = line.strokes[j + 1] if j + 1 < len(line.strokes) else None
        gap, depth, tail = damping(st, nxt) if nxt else (0, 0, line.tail)
        y = attack(st, line.at + pos, tail, j > 0, variant)
        if depth:
            u = np.arange(len(y)) / S
            pre = live.ease((u - length + gap) / min(0.014, gap))
            y *= 1 - depth * pre
        a = round(pos * S)
        di[a : a + len(y)] += y
        pos += length
    body = colour(di, drive)
    # Parallel, sustained overdrive under the direct attack.
    boost = fx.filt(di, 180, "highpass")
    wet = signal.resample_poly(boost, 3, 1)
    wet = np.tanh(wet * (3.55 * drive) + 0.14) - np.tanh(0.14)
    wet = np.tanh(2.75 * wet - 0.05) + np.tanh(0.05)
    wet = signal.resample_poly(wet, 1, 3)[: len(di)]
    wet = fx.filt(fx.filt(wet, 3870, order=4), 135, "highpass")
    wet -= 0.47 * fx.filt(wet, [690, 1130], "bandpass")
    out = 0.58 * body + 0.34 * wet
    if cabinet == "studio":
        out = load_speaker(out)
    # Keep accent differences after the nonlinear stages, tied tones share one pick.
    shape = np.ones(len(out))
    cursor = 0
    for idx, st in enumerate(line.strokes):
        for j, touch in enumerate(st.tones):
            pos = int(round(cursor * S))
            size = min(len(shape) - pos, round(S * 0.14))
            age = np.arange(size) / S
            accent = (
                (0.18 * fingering(st, j) if j else 0.31)
                if touch.move in ("hammer", "pull", "pick")
                else 0.0
            )
            shape[pos : pos + size] += (
                accent * live.ease(age / 0.004) * np.exp(-age / 0.040)
            )
            cursor += touch.seconds
    out *= shape
    # Level each phrase while preserving internal dynamics.
    out *= 10 ** ((line.level_db - pc.db(out[: round(dur * S)])) / 20)
    return out


def room(x, amount, echo):
    for i in range(2):
        y = x[:, i]
        t = np.arange(round(1.65 * S)) / S
        h = fx.filt(
            np.random.default_rng(470 + i).normal(size=len(t)), [240, 4340], "bandpass"
        )
        h *= np.exp(-4.2 * t) * live.ease((t - 0.022) / 0.044)
        h *= amount / np.linalg.norm(h)
        for dt, v in [
            (0.014 + i * 0.004, 0.10),
            (0.038 - i * 0.006, -0.052),
            (0.362 + i * 0.128, echo),
            (0.725 + i * 0.236, echo * 0.28),
        ]:
            h[round(dt * S)] += v
        y += signal.oaconvolve(y, h, mode="full")[: len(y)]
    return x


def solo(
    lines,
    duration,
    drive,
    cabinet="studio",
    echo=0.049,
    playing="phrase",
    pick_decay=1.18,
    *,
    legacy=False,
    release_cents=None,
    follow_dry=False,
    verify_decay=False,
    decay_report=None,
    join_model=False,
    linked=False,
):
    out = np.zeros((round(duration * S), 2), "f")
    prev = -1
    seen = {}
    if release_cents and (
        playing != "phrase"
        or len(release_cents) != len(lines)
        or any(val is not None and not 0 <= val <= 100 for val in release_cents)
    ):
        raise ValueError("Use one 0–100 cent drop or null per phrase")
    for pos, line in enumerate(lines):
        if line.at < prev - 0.01:
            raise ValueError("Do not stack lead attacks")
        if playing == "phrase":
            model = Path(__file__).with_name("bridge") / "MesaBoogieMk2b_Crunch.onnx"
            y = guitar_motion.phrase(
                sys.modules[__name__],
                line,
                drive,
                cabinet,
                seen,
                model,
                pick_decay,
                legacy,
                release_cents[pos] if release_cents else None,
                follow_dry=follow_dry,
                verify_decay=verify_decay,
                decay_report=decay_report,
                join_model=join_model,
                linked=linked,
            )
        else:
            y = phrase(line, drive, cabinet, seen)
        prev = line.at + sum(gl.duration(st) for st in line.strokes)
        if prev + line.tail > duration:
            raise ValueError("Missing release")
        fx.put(out, line.at, y, 1, -0.065)
    return room(out, 0.163, echo)


@lru_cache(1)
def clean_bank():
    return json.loads(
        (Path(__file__).with_name("alternates") / "index.json").read_text()
    )["samples"]


@lru_cache(12)
def clean_take(p):
    x, rate = sf.read(Path(__file__).with_name("alternates") / f"{int(p)}.flac")
    if rate != S or x.ndim != 1 or len(x) < 4410:
        raise ValueError("Invalid clean alternate")
    x = fx.filt(x, 64, "highpass")
    return x / max(1.0e-8, np.sqrt(np.mean(x[2205:4410] ** 2)))


def clean_pick(kind, p, pitch, v, occurrence):
    if occurrence % 2 and str(p) in clean_bank():
        y = clean_take(p)
        offset = clean_bank()[str(p)][0]
        step = np.exp2((pitch - 0.86 * offset) / 12)
        loc = np.cumsum(step) - step
        if loc[-1] < len(y) - 1:
            return np.interp(loc, np.arange(len(y)), y)
    return live.source(kind, p, pitch, v)


def backing(t, duration, db, *, legacy=False):
    inst = t["instrument"]
    clean = inst == "clean"
    right = inst == "double"
    out = np.zeros(round(S * duration), "f")
    history = {}
    for j, n in enumerate(t["notes"]):
        a, d, p, v = n[:4]
        if not 38 <= p <= 88 or d <= 0.03 or d > 12 or a < 0 or a >= duration:
            raise ValueError("Invalid guitar accompaniment")
        kind = (
            "hard"
            if (right and v > 79) or (not right and not clean and v > 98)
            else "soft"
        )
        dur = min(d, 2.98) if legacy and not clean else d
        alternate = history.get(p, 0)
        history[p] = alternate + 1
        tail = 0.28 if clean else min(0.16, d * 0.26)
        time = np.arange(round((dur + tail) * S)) / S
        pitch = (0.018 if right else -0.012) + (0.064 if right else 0.042) * np.exp(
            -time / 0.043
        )
        if clean:
            if legacy:
                pitch += 0.037 * np.sin(29 * time) * live.ease((time - 0.22) / 0.21)
            else:
                # Follow the note length. Avoid restarting the very same vibrato
                # oscillator on every short arpeggio. Preserve recorded beating.
                onset = min(0.38, 0.16 + 0.13 * dur)
                pressure = np.clip((v - 40) / 55, 0, 1)
                pitch += (
                    (0.012 + 0.028 * pressure)
                    * np.sin((25 + 5 * pressure) * time + 1.6 * time * time)
                    * live.ease((time - onset) / 0.28)
                    * live.ease((dur - 0.36) / 0.32)
                )
        y = (
            pick(int(p), pitch, v if not right else max(73, v), j + int(right))
            if not clean
            else clean_pick(kind, int(p), pitch, v, 0 if legacy else alternate)
        )
        y *= live.ease(
            time / (0.18 if clean and len(n) > 4 and n[4] == "swell" else 0.0014)
        )
        y *= (1 - live.ease((time - dur + 0.012) / tail)) ** 1.6
        y *= 10 ** (-1.8 * time / 20) * (v / 92) ** 1.45
        start = round(S * (a + (0.009 if right else 0)))
        size = min(len(y), len(out) - start)
        if size > 0:
            out[start : start + size] += y[:size]
    # Process only active sections, with silence for filter tails.
    y = np.zeros_like(out)
    for i in range(0, len(y), 4 * S):
        a = max(0, i - 4096)
        b = min(len(y), i + 4 * S + 4096)
        if np.max(abs(out[a:b])) > 1e-7:
            y[i : i + 4 * S] = colour(out[a:b], 0.58 if clean else 0.91, clean)[
                i - a : i - a + min(4 * S, len(y) - i)
            ]
    power = np.mean(y[: len(y) // 4410 * 4410].reshape(-1, 4410) ** 2, 1)
    if max(power) < 1e-12:
        raise ValueError("Silent guitar")
    loud = 10 * np.log10(np.percentile(power[power > max(power) * 0.012], 65))
    y = fx.filt(y, 160 if clean else 129, "highpass")
    pan = 0.36 if clean else 0.68 if right else -0.66
    dst = np.zeros((len(y), 2), "f")
    fx.put(dst, 0, y, 10 ** ((db - loud) / 20), pan)
    return room(dst, 0.13 if clean else 0.089, 0.12 if clean else 0.025)


def _parts(s, files, plan, decay_report=None):
    if plan.snapshot != pc.digest(s):
        raise ValueError("Stale source")
    if not 1 < s["duration"] <= 600:
        raise ValueError("Use a project under 10 minutes")
    a, b = pc.span(s, *plan.solo, 120)
    chosen = routed(s, plan)
    main = solo(
        plan.lines,
        s["duration"],
        plan.drive,
        plan.cabinet,
        plan.echo,
        plan.playing,
        plan.pick_decay,
        release_cents=plan.release_cents,
        follow_dry=plan.follow_dry,
        verify_decay=plan.verify_decay,
        decay_report=decay_report,
        join_model=plan.join_model,
    )
    short = plan.band_window == "solo"
    start, end = (a, b) if short else (0, len(main))
    layers = pc.mix(files, start, end, chosen)
    assigned = {stroke.track for stroke in plan.strums}
    rhythm = None
    if assigned:
        styles = {i: pc.part(s, i)["instrument"] for i in plan.support}
        chords, body = guitar_sweep.perform(
            sys.modules[__name__], plan, a / S, b - a, styles
        )
        main[a:b] += chords
        if assigned.intersection(plan.support):
            rhythm = body
            layers += rhythm
    for i in plan.support:
        if i not in assigned:
            layers += backing(pc.part(s, i), s["duration"], plan.support_db)[start:end]
    clip = main[a:b].copy()
    if abs(clip).max() < 1e-5:
        raise ValueError("Pick a solo window with music")
    band = layers + main[start:end]
    edge = min(len(clip) // 3, round((0.11 if assigned else 0.26) * S))
    for audio in (clip, band if short else None, rhythm):
        if audio is None:
            continue
        ramp = live.ease(np.arange(edge) / edge)[:, None]
        audio[:edge] *= ramp
        audio[-edge:] *= ramp[::-1]
    return clip, band, rhythm


def render(s, files, plan):
    return _parts(s, files, plan)[:2]


def decay_profile(clip, plan):
    """Relative RMS in dB, measured after the room. Exclude changes of contact."""
    from guitar_motion import schedule
    import string_line as gl

    mono = clip.mean(axis=1)
    bright = signal.sosfilt(
        signal.butter(3, 1600, "highpass", fs=S, output="sos"), mono
    )
    starts = (0.038, 0.135, 0.26, 0.40, 0.48, 0.615, 0.675)
    samples = []
    for line in plan.lines:
        slots, _ = schedule(line)
        for j, st in enumerate(line.strokes):
            pos = line.at + slots[j] - plan.solo[0]
            duration = st.tones[0].seconds * (slots[j + 1] - slots[j]) / gl.duration(st)
            if pos < 0.11 or pos + 0.74 > len(clip) / S - 0.11 or duration < 0.75:
                continue
            # Do not include the muted end of single notes or the onset of a slide.
            safe = (
                0.10
                if len(st.tones) == 1
                else (0.19 if st.tones[1].move in ("slide", "bend", "return") else 0.01)
            )
            if duration - safe < 0.74:
                continue
            values = np.array(
                [
                    [
                        pc.db(x[round((pos + t) * S) : round((pos + t + 0.064) * S)])
                        for t in starts
                    ]
                    for x in (mono, bright)
                ]
            )
            if values[0, 0] < -60:
                continue
            samples.append(values - values[:, :1])
    out = dict(
        count=len(samples),
        centers_ms=[round(1000 * (t + 0.032)) for t in starts],
        window_ms=64,
    )
    if samples:
        full, hi = np.median(samples, axis=0).round(2).tolist()
        out.update(relative_db=full, above_1600_db=hi)
    return out


def master(y, lufs):
    if not np.isfinite(y).all():
        raise ValueError("Check source")
    a = review.volume(y)
    if a["integrated_lufs"] is None or a["integrated_lufs"] < -60:
        raise ValueError("Unexpected silence")
    return y * 10 ** (
        min(lufs - a["integrated_lufs"], -1.55 - a["true_peak_dbtp"]) / 20
    )


def destination(parent):
    for i in range(1, 1001):
        path = parent / ("吉他试听" if i == 1 else f"吉他试听 {i}")
        if not path.exists() and not path.is_symlink():
            return path
    raise ValueError("No free audition slot")


def export(p, s, project, plan):
    f = rm.tracks(s, project)
    baseline = ps.stamp([p, project, *f])
    folder = destination(p.parent)
    records = []
    clip, band, rhythm = _parts(s, f, plan, records)
    with tempfile.TemporaryDirectory(dir=p.parent) as td:
        dest = Path(td) / folder.name
        dest.mkdir()
        items = [("电吉他独奏", clip), ("电吉他合奏 无人声", band)]
        if rhythm is not None:
            items.append(("电吉他扫弦", rhythm))
        metrics = {}
        if records:
            import decay_control

            window = [x for x in records if plan.solo[0] <= x["at"] < plan.solo[1]]
            metrics["dry_decay_check"] = decay_control.summary(window)
        if plan.strums:
            metrics["strokes"] = len(plan.strums)
            metrics["upstrokes"] = sum(e.way == "up" for e in plan.strums)
            metrics["median_spread_ms"] = round(
                1000 * float(np.median([e.spread for e in plan.strums])), 2
            )
            if plan.playing == "phrase":
                metrics["decay"] = decay_profile(clip, plan)
        for filename, y in items:
            ps.encode(dest / (filename + ".m4a"), master(y, -16.5))
        if (
            baseline != ps.stamp([p, project, *f])
            or folder.exists()
            or folder.is_symlink()
        ):
            raise ValueError("Source changed")
        dest.rename(folder)
    return dict(
        folder=folder.name,
        solo_seconds=len(clip) / S,
        band_seconds=len(band) / S,
        **metrics,
    )
