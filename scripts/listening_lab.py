"""Read-only checks and reversible accompaniment proposals for saved sessions."""

import numpy as np
from reaper_media import S
import phrase_core as pc


def objective(x):
    return round(
        float(10 * np.log10(1.0e-12 + np.mean(np.square(x, dtype=np.float64)))), 2
    )


def checkpoints(s, files, focus, voice=None, selected=None):
    if not focus or len(set(focus)) != len(focus) or len(focus) > 12 or voice in focus:
        raise ValueError(
            "Choose distinct target parts and a separate vocal if available"
        )
    for i in [*focus] + ([] if voice is None else [voice]):
        pc.part(s, i)
    cues = (
        selected if selected is not None else [n[1] for n in s.get("markers", [])][:32]
    )
    if not cues or len(cues) > 32 or not all(0 <= a < s["duration"] for a in cues):
        raise ValueError("Select 1–32 timestamps")
    out = []
    for at in cues:
        start = max(0, round((at - 4) * S))
        end = min(round(s["duration"] * S), round((at + 6) * S))
        k = round(at * S) - start
        x = pc.mix(files, start, end)
        y = pc.mix(files, start, end, focus)
        v = pc.mix(files, start, end, [voice]) if voice is not None else None

        def section(i, j):
            if j - i < S // 10:
                return None
            r = dict(
                mix_dbfs=objective(x[i:j]),
                target_dbfs=objective(y[i:j]),
                without_dbfs=objective(x[i:j] - y[i:j]),
            )
            if v is not None:
                r["vocal_dbfs"] = objective(v[i:j])
            return r

        out.append(
            dict(
                at=at,
                from_s=start / S,
                to_s=end / S,
                before=section(0, k),
                after=section(k, len(x)),
            )
        )
    return dict(
        parts=focus,
        muted=[i for i in focus if files[i - 1].muted],
        windows=out,
        units="RMS dBFS，最低显示 -120。包含静音，不能跨不同长度的窗口判定喜好。",
        protocol=[
            "先听含人声混音，不提前指明乐器。记录愿意继续听的位置和想跳过的位置。",
            "间隔后先无提示哼唱，再听原音色做再认。",
            "最后才用全混、撤下目标、目标独奏查掩蔽。一次只改一个变量。",
            "隐藏版本和热度，分别记录自然度、记忆和重听意愿，首听与熟听分开。",
        ],
    )


def audition(s, files, focus, start, end, mode):
    a, b = pc.span(s, start, end, 12)
    if not focus or len(set(focus)) != len(focus):
        raise ValueError("Choose distinct tracks")
    for i in focus:
        pc.part(s, i)
    target = pc.mix(files, a, b, focus)
    whole = pc.mix(files, a, b)
    y = {"mix": whole, "without": whole - target, "solo": target}[mode]
    if abs(y).max() < 1.0e-6:
        raise ValueError("Silent selection")
    # Common protection factor across all three conditions.
    gain = 0.90 / max(
        0.90, abs(whole).max(), abs(whole - target).max(), abs(target).max()
    )
    return y * gain


def _line(notes, start, end):
    # Top voice of each onset group, never claim this is the heard melody.
    groups = []
    for n in sorted(notes, key=lambda n: n[0]):
        if not start <= n[0] < end:
            continue
        if not groups or n[0] - groups[-1][0][0] > 0.085:
            groups.append([])
        groups[-1].append(n)
    return [max(g, key=lambda x: x[2]) for g in groups]


def _shape(notes, beat):
    intervals = np.diff([int(n[2]) for n in notes])
    gaps = np.diff([n[0] for n in notes])
    # Describe the contour and articulation without rating the hook.
    return dict(
        onsets=len(notes),
        intervals=intervals.tolist(),
        steps=np.sign(intervals).astype(int).tolist(),
        spacing_beats=(gaps / beat).round(3).tolist(),
        breathing_after_s=[
            round(n[0] + n[1], 3)
            for n, other in zip(notes, notes[1:])
            if other[0] - n[0] - n[1] >= beat * 0.5
        ],
    )


def _returns(notes, phrase, start, end, beat):
    if len(phrase) < 4:
        return []
    k = min(len(phrase), 6)
    sig = _shape(phrase[:k], beat)
    hits = []
    for j in range(len(notes) - k + 1):
        w = notes[j : j + k]
        if w[-1][0] >= start and w[0][0] < end:
            continue
        # A gap must not create an accidental motif spanning two scenes.
        if w[-1][0] - w[0][0] > 1.8 * (phrase[k - 1][0] - phrase[0][0]):
            continue
        if np.sign(np.diff([n[2] for n in w])).tolist() != sig["steps"]:
            continue
        info = _shape(w, beat)
        same_time = bool(
            np.allclose(info["spacing_beats"], sig["spacing_beats"], atol=0.10)
        )
        hits.append(
            dict(
                at=round(w[0][0], 3),
                notes=k,
                same_spacing=same_time,
                same_intervals=info["intervals"] == sig["intervals"],
            )
        )
        if len(hits) == 10:
            break
    return hits


def _rhythm(s, files, start, end, beat):
    kick, bass = [], []
    for t, f in zip(s["tracks"], files):
        if f.muted:
            continue
        for n in t.get("notes", []):
            if not start <= n[0] < end:
                continue
            kind = n[4] if len(n) > 4 else t.get("instrument")
            if kind == "kick":
                kick.append(n[0])
            if kind == "low":
                bass.append(n[0])
    offsets = []
    for b in sorted(set(bass)):
        if kick:
            d = b - min(kick, key=lambda k: abs(k - b))
            if abs(d) < 0.20 * beat:
                offsets.append(round(d * 1000, 2))
    return dict(
        kicks=len(kick),
        bass_attacks=len(set(bass)),
        bass_minus_kick_ms=offsets,
        scope="仅配对相距不到 0.2 拍的谱面起音。正数为贝斯稍后进入，不自动量化。",
    )


def focus_plan(s, files, lead, bed, voice, start, end, trim):
    """Find a single answer window without ducking the vocalist or beat."""
    a, b = pc.span(s, start, end, 12)
    if end - start < 1 or not 0.5 <= trim <= 3 or not 1 <= len(bed) <= 6:
        raise ValueError("Use 1–12 seconds, 1–6 supporting parts and 0.5–3 dB")
    ids = [lead, *bed, voice]
    if len(set(ids)) != len(ids):
        raise ValueError("Select distinct lead, accompaniment and vocal tracks")
    for i in ids:
        t = pc.part(s, i)
        if files[i - 1].muted:
            raise ValueError("Select unmuted sources")
        if i in bed and (
            "audio" in t
            or t.get("voice_design")
            or t.get("instrument") in ("low", "kick", "hat", "snare")
            or any(k in t["name"] for k in ("人声", "主唱", "和声", "歌声", "声码器"))
        ):
            raise ValueError("Protect vocal sources and the rhythm foundation")
    beat = 60 / s["bpm"]
    notes = pc.part(s, lead).get("notes", [])
    phrase = _line(notes, start, end)
    target, backing, singing = (pc.mix(files, a, b, g) for g in ([lead], bed, [voice]))
    hop = round(0.05 * S)

    def levels(x):
        y = x[: len(x) // hop * hop].reshape(-1, hop, 2)
        return 10 * np.log10(1e-12 + np.mean(np.square(y, dtype=float), axis=(1, 2)))

    x, y, v = map(levels, (target, backing, singing))
    overlap = (x > max(-64, x.max() - 20)) & (y > max(-64, y.max() - 22))
    # The relative vocal gate only proposes gaps. It does not classify words.
    quiet = v < max(-55.0, v.max() - 23.0)
    width = min(len(v), max(10, round(beat * 2 / 0.05)))
    eligible = overlap & quiet
    count = np.convolve(eligible.astype(float), np.ones(width), "valid")
    energy = np.convolve(np.minimum(x, y) * eligible, np.ones(width), "valid")
    i = int(np.argmax(count + 0.001 * (energy + 64 * count) / width))
    window = slice(i, i + width)
    out = dict(
        snapshot=pc.digest(s),
        lead=lead,
        start=start,
        end=end,
        shape=_shape(phrase, beat),
        returns=_returns(_line(notes, 0, s["duration"]), phrase, start, end, beat),
        groove=_rhythm(s, files, start, end, beat),
        interpretation="85 毫秒起音组取最高音。回归只比同轨前 4–6 音的升降。需复听人声、和声和实际演奏。",
        rides=[],
    )
    if count[i] < 0.65 * width or not np.all(quiet[window]):
        # Find a fully quiet gap if the highest-ranked window was interrupted.
        safe = np.convolve(quiet.astype(int), np.ones(width), "valid") == width
        if not np.any(safe & (count >= 0.65 * width)):
            out["reason"] = "未找到主奏与伴奏同时活跃且人声较弱的完整窗口，保留原混音。"
            return out
        i = int(np.argmax(np.where(safe, count, -1)))
    lo = round(start + i * 0.05, 4)
    hi = min(end, round(lo + width * 0.05, 4))
    ramp = round(min(0.25, (hi - lo) * 0.25), 4)
    points = [[lo, 0.0], [lo + ramp, -trim], [hi - ramp, -trim], [hi, 0.0]]
    for j in bed:
        if objective(pc.mix(files, round(lo * S), round(hi * S), [j])) > -64:
            out["rides"].append(dict(track=j, points=points))
    out["intent"] = (
        "仅在回答句暂收伴奏，让主奏轮廓浮现。先听等响对照，保留原唱和鼓贝斯。"
    )
    return out


def hear_focus(s, files, lead, bed, voice, start, end, trim, order):
    import ear

    plan = focus_plan(s, files, lead, bed, voice, start, end, trim)
    if not plan["rides"]:
        raise ValueError("No suitable gap in this passage")
    a, b = pc.span(s, start, end, 12)
    original = pc.mix(files, a, b)
    adjusted = original.copy()
    for item in plan["rides"]:
        tt, db = zip(*item["points"])
        change = 10 ** (np.interp(np.arange(a, b) / S, tt, db) / 20) - 1
        adjusted += pc.mix(files, a, b, [item["track"]]) * change[:, None]
    if abs(original - adjusted).max() < 1e-6:
        raise ValueError("Choose active supporting parts")
    return ear.pair(original, adjusted, order)[0]
