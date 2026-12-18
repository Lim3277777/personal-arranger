"""Saved, fixed-tempo audio-only projects emitted by reaper_export. No executing RPP content."""

from pathlib import Path
import math
import re
import soundfile as sf
import numpy as np

S = 44100


class Placed(type(Path())):
    """A media path and its position in the saved timeline."""


def tracks(score, project):
    if project.is_symlink() or project.stat().st_size > 8_000_000:
        raise ValueError("Expected a local audio RPP")
    txt = project.read_text()
    header, *parts = re.split(r"(?m)^  <TRACK ", txt)
    if (
        len(parts) != len(score["tracks"])
        or not header.startswith("<REAPER_PROJECT ")
        or not re.search(r"(?m)^  MASTER_VOLUME 1(?:\.0+)? 0(?:\.0+)? ", header)
        or re.search(
            r"(?m)^\s*(?:<[^\n]*(?:ENV|FXCHAIN)|AUXRECV |<VST |<JS |<AU )", txt
        )
    ):
        raise ValueError(
            "Use a plain exported RPP for saved stem analysis. Bounce projects with effects, sends or automation first."
        )
    result = []

    def field(chunk, key):
        values = re.findall(r"(?m)^ *" + key + r" +([^\n]+)", chunk)
        if len(values) != 1:
            raise ValueError("Expected one " + key + " per part")
        return values[0].strip()

    for t, part in zip(score["tracks"], parts):
        if part.count("<ITEM") != 1 or part.count("<SOURCE WAVE") != 1:
            raise ValueError("Expected one WAV item per part")
        track, item = part.split("<ITEM")
        name = t["name"]
        if (
            not name
            or any(c in name for c in '/\\:"\n\r')
            or field(track, "NAME") != '"' + name + '"'
            or field(item, "FILE") != '"Media/' + name + '.wav"'
        ):
            raise ValueError("REAPER media name or order differs")
        file = Placed(project.parent / "Media" / (name + ".wav"))
        if file.is_symlink() or file.parent.is_symlink() or not file.is_file():
            raise ValueError("Missing local media")
        info = sf.info(file)
        file.total = round(S * score["duration"])
        file.offset = round(S * float(field(item, "POSITION")))
        file.frames = round(S * float(field(item, "LENGTH")))
        volume, pan = map(float, field(track, "VOLPAN").split()[:2])
        mute, solo = map(int, field(track, "MUTESOLO").split()[:2])
        if (
            not 0 <= volume <= 8
            or pan != 0
            or solo
            or info.samplerate != S
            or info.channels != 2
            or file.offset < 0
            or file.frames != info.frames
            or file.frames + file.offset > file.total
            or float(field(item, "SOFFS")) != 0
            or float(field(item, "PLAYRATE").split()[0]) != 1
            or list(map(float, field(item, "VOLPAN").split()[:2])) != [1, 0]
            or int(field(item, "MUTE").split()[0])
            or any(float(field(item, k).split()[1]) != 0 for k in ("FADEIN", "FADEOUT"))
            or field(track, "MAINSEND").split()[0] != "1"
        ):
            raise ValueError(
                "Unsupported edited item or routing. Render the edited project for analysis."
            )
        file.gain = volume
        file.muted = bool(mute)
        file.trim = 20 * math.log10(max(volume, 1e-9))
        result.append(file)
    return result


def read(file, start, stop, include_muted=False):
    stop = file.total if stop is None else min(stop, file.total)
    start = max(0, start)
    result = np.zeros((max(0, stop - start), 2), "f")
    lo = max(start, file.offset)
    hi = min(stop, file.offset + file.frames)
    if hi > lo and (include_muted or not file.muted):
        result[lo - start : hi - start] = (
            sf.read(
                file, start=lo - file.offset, stop=hi - file.offset, dtype="float32"
            )[0]
            * file.gain
        )
    return result
