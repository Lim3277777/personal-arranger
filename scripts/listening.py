"""Offline audition bench. Two aligned clips share a clock and a short switching ramp."""

from pathlib import Path
from io import BytesIO
import base64, json, html
import numpy as np
import soundfile as sf
import workbench as w, continuity as c


class Excerpt(w.Strict):
    start: float = w.Field(ge=0, description="起始秒数")
    end: float = w.Field(gt=0, description="结束秒数")
    tracks: list[int] | None = None
    label: str = w.Field(min_length=1, max_length=32)


def encode(x):
    b = BytesIO()
    sf.write(b, x, c.S, format="WAV", subtype="PCM_16")
    return base64.b64encode(b.getvalue()).decode()


def roll(a, b, ids, lo, hi):
    if not ids or len(ids) != 1:
        return None
    notes = []
    pedal = []
    pitch = []
    for s in (a, b):
        t = s["tracks"][ids[0] - 1]
        if "audio" in t:
            return None
        events = [
            [e[0], e[0] + e[1], e[2], e[3]]
            for e in t["notes"]
            if e[0] < hi and e[0] + e[1] > lo
        ]
        notes.append(events)
        pitch.extend(e[2] for e in events)
        spans = []
        on = None
        for at, k, v in sorted(t.get("cc", [])) + [[s["duration"], 64, 0]]:
            if k != 64:
                continue
            if v >= 64:
                if on is None:
                    on = at
            elif on is not None:
                if at > lo and on < hi:
                    spans.append([max(lo, on), min(hi, at)])
                on = None
        pedal.append(spans)
    if not pitch:
        return None
    return dict(
        notes=notes,
        cc=pedal,
        lo=min(pitch) - 1,
        hi=max(pitch) + 1,
        name=t["name"],
        beat=c.grid(a)[1],
        pedal=any(pedal),
    )


def save(a, b, windows, output, match=True):
    if not 1 <= len(windows) <= 8 or sum(v.end - v.start for v in windows) > 90:
        raise ValueError("Use 1–8 passages, 90 seconds total")
    if c.grid(a[0]) != c.grid(b[0]) or a[0]["bpm"] != b[0]["bpm"]:
        raise ValueError("Use the same pulse")
    paths = [c.printed(s, folder) for s, folder in [a, b]]
    result = []
    for window in windows:
        lo, hi = window.start, window.end
        if hi > min(a[0]["duration"], b[0]["duration"]) or not 0.5 <= hi - lo <= 40:
            raise ValueError("Use 0.5–40 seconds per excerpt")
        if window.tracks and [
            t["name"] for t in w.resolve_ids(a[0], window.tracks)
        ] != [t["name"] for t in w.resolve_ids(b[0], window.tracks)]:
            raise ValueError("Select matching track names for solo comparison")
        clips = [
            w.mix_excerpt(s, g, window.tracks, lo, hi)
            for (s, _), g in zip([a, b], paths)
        ]
        rms = [c.level(q) for q in clips]
        if min(rms) < -85:
            raise ValueError("Silent passage; include the phrase")
        gains = [max(-20, min(rms) - v) if match else 0 for v in rms]
        for x, g in zip(clips, gains):
            x *= 10 ** (g / 20)
            ramp = np.sin(np.linspace(0, np.pi / 2, 960))[:, None] ** 2
            x[:960] *= ramp
            x[-960:] *= ramp[::-1]
        shared = min(
            0.86 / max(float(abs(q).max()) for q in clips),
            0.105 / max(float(np.std(q)) for q in clips),
            12,
        )
        result.append(
            dict(
                label=window.label,
                start=lo,
                end=hi,
                tracks=window.tracks,
                roll=roll(a[0], b[0], window.tracks, lo, hi),
                levels=rms,
                trim=gains,
                files=[encode(q * shared) for q in clips],
            )
        )
    template = (Path(__file__).resolve().parents[1] / "assets/listen.html").read_text()
    if any(clip["roll"] for clip in result):
        js = Path(__file__).with_name("roll.js").read_text()
        template = template.replace(
            "function draw(){", js + "\nfunction draw(){"
        ).replace("slider.value=f*10000", "paintRoll(f);slider.value=f*10000")
    raw = json.dumps(result, ensure_ascii=False, separators=(",", ":")).replace(
        "<", "\\u003c"
    )
    page = (
        template.replace(
            "__MODE__", "已按片段平均电平匹配" if match else "保留原始音量差"
        )
        .replace("__SONG__", html.escape(b[0]["title"]))
        .replace("__SOUNDS__", raw)
    )
    with output.open("x", encoding="utf8") as f:
        f.write(page)
    return dict(
        path=str(output),
        clips=[
            {k: v for k, v in x.items() if k not in ("files", "roll")} for x in result
        ],
    )
