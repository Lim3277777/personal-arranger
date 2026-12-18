"""Make an A/B listening excerpt. Match timing and apply one linked peak-safety gain."""

from pathlib import Path
import subprocess, tempfile
import imageio_ffmpeg
import numpy as np
from continuity import printed, grid, time_at, S, level
from continuity import read_mix


def compare(old, new, destination, bar, before=3, after=3):
    a, b = old[0], new[0]
    if grid(a) != grid(b) or a["bpm"] != b["bpm"]:
        raise ValueError("Check time signatures and tempo")
    if not 0 <= before <= 8 or not 0 <= after <= 8:
        raise ValueError("Choose 0 to 8 bars either side")
    target = time_at(a, bar)
    time_at(b, bar)
    n, beat = grid(a)
    lo = max(0, target - before * n * beat)
    hi = min(target + (1 + after) * n * beat, a["duration"], b["duration"])
    if not 0.5 <= hi - lo <= 45:
        raise ValueError("Choose an excerpt between 0.5 and 45 seconds")
    start, end = round(lo * S), round(hi * S)
    clips = []
    for s, directory in (old, new):
        paths = printed(s, directory)
        if not paths:
            raise ValueError("Both versions must have embedded WAVs")
        x = np.zeros((end - start, 2), np.float32)
        for p in paths:
            y = read_mix(s, p, start, end)
            x[: len(y)] += y
        if not np.isfinite(x).all() or abs(x).max() < 1.0e-7:
            raise ValueError("Silent or invalid excerpt")
        ramp = np.sin(np.linspace(0, np.pi / 2, 4410))[:, None] ** 2
        x[:4410] *= ramp
        x[-4410:] *= ramp[::-1]
        clips.append(x)
    gap = round(0.75 * S)
    z = np.concatenate([clips[0], np.zeros((gap, 2), np.float32), clips[1]])
    g = min(1.0, 0.87 / float(abs(z).max()))
    directory = Path(tempfile.mkdtemp(dir=destination, prefix="对比-"))
    output = directory / f"第{bar}小节对比 - 先旧后新.m4a"
    try:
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
                str(S),
                "-ac",
                "2",
                "-i",
                "-",
                "-c:a",
                "aac",
                "-b:a",
                "288k",
                str(output),
            ],
            input=(z * g).astype("<f4").tobytes(),
            check=True,
        )
    except Exception:
        output.unlink(missing_ok=True)
        directory.rmdir()
        raise
    return dict(
        path=str(output),
        start=round(lo, 4),
        end=round(hi, 4),
        second_clip_at=(len(clips[0]) + gap) / S,
        bar_in_each_clip=round(target - lo, 4),
        common_gain=g,
        source_rms_dbfs=[level(x) for x in clips],
    )
