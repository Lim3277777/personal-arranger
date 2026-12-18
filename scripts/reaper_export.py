"""Create a portable REAPER tab from a verified full-length studio render."""

import copy
import shutil
import subprocess
import sys
import uuid

import numpy as np
import soundfile as sf
import continuity
import daw
import studio

SR = 44100


def numbered(root, parent="新编曲一"):
    """Keep one arrangement title, then use a numeric revision tag without overwrites."""
    import re

    branch = re.fullmatch(r"(新编曲[一二三四五六七八九十])(?: V[0-9]+)?", parent)
    base = branch.group(1) if branch else "新编曲一"
    highest = -1
    for entry in root.iterdir():
        m = re.fullmatch(base + r"(?: V([0-9]{1,12}))?", entry.name, re.I)
        if m:
            highest = max(highest, int(m.group(1) or 0))
    return base if highest < 0 else f"{base} V{highest + 1}"


def guid():
    return "{" + str(uuid.uuid4()).upper() + "}"


def label(value):
    if any(c in value for c in '"\r\n\0'):
        raise ValueError("Invalid REAPER label")
    return studio.safe(value)


def clone(src, dest):
    if dest.exists() or not src.is_file() or src.is_symlink():
        raise ValueError("Expected one local file and a fresh output")
    if sys.platform == "darwin":
        subprocess.run(["/bin/cp", "-c", str(src), str(dest)], check=True)
    else:
        shutil.copyfile(src, dest)


def item(name, mute, fader, start, length):
    uid = guid()
    return f'''  <TRACK {uid}
    NAME "{name}"
    VOLPAN {fader:.13f} 0 -1 -1 1
    MUTESOLO {int(bool(mute))} 0 0
    TRACKID {uid}
    MAINSEND 1 0
    <ITEM
      POSITION {start / SR:.12f}
      LENGTH {length / SR:.12f}
      LOOP 0
      FADEIN 1 0 0 1 0 0 0
      FADEOUT 1 0 0 1 0 0 0
      MUTE 0 0
      IGUID {guid()}
      NAME "{name}"
      VOLPAN 1 0 1 -1
      SOFFS 0
      PLAYRATE 1 1 0 -1 0 0.0025
      GUID {guid()}
      <SOURCE WAVE
        FILE "Media/{name}.wav"
      >
    >
  >
'''


def header(s):
    continuity.grid(s)
    n, d = s.get("meter", [4, 4])
    if s.get("tempo_map"):
        raise ValueError("This export supports fixed tempo only")
    text = f"""<REAPER_PROJECT 0.1 "7.86/OSX64" 0
  RIPPLE 0
  GROUPOVERRIDE 0 0 0
  TIMELOCKMODE 0
  PANLAW 1
  SAMPLERATE 44100 1 0
  TEMPO {float(s["bpm"])} {int(n)} {int(d)}
  MASTER_VOLUME 1 0 -1 -1 1
  CURSOR 0
  ZOOM 5 0 0
  VZOOMEX 5 0
  RECORD_PATH "Media" ""
"""
    for i, (mark, when) in enumerate(s.get("markers", []), 1):
        if not 0 <= float(when) <= s["duration"]:
            raise ValueError("Marker outside the song")
        text += f'  MARKER {i} {float(when)} "{label(mark)}" 0 0 1 B 0 0 {guid()}\n'
    return text


def package(src, score, render, out):
    s = copy.deepcopy(score)
    s.pop("revision", None)
    s.pop("daw_trim_db", None)
    title = label(s["title"])
    text = header(s)
    media = out / "Media"
    media.mkdir()
    mix = np.zeros((round(s["duration"] * SR), 2), dtype="f")
    reuse = 0
    for i, tr in enumerate(s["tracks"], 1):
        name = label(tr["name"])
        stem = name if s.get("stem_names") == "plain" else f"{i:02} {name}"
        target = media / (name + ".wav")
        if target.exists():
            raise ValueError("Duplicate track name")
        x, sr = sf.read(
            render / "stems" / (stem + ".wav"), dtype="float32", always_2d=True
        )
        if sr != SR or x.shape != mix.shape or not np.isfinite(x).all():
            raise ValueError("Unaligned stem")
        ref = None
        if "audio" in tr:
            ref = (src.parent / tr["audio"]).resolve(strict=True)
            if (
                not ref.is_relative_to(src.parent.parent.resolve())
                or ref.suffix.lower() != ".wav"
            ):
                raise ValueError("Audio must stay in this song folder")
        a, b, g = 0, len(x), 1.0
        if ref is None:
            nz = np.flatnonzero(np.maximum(abs(x[:, 0]), abs(x[:, 1])) > 2**-23)
            if len(nz):
                a, b = (
                    max(0, int(nz[0]) - SR // 4),
                    min(len(x), int(nz[-1]) + SR // 4 + 1),
                )
                y, info = daw.stage(x)
                g = 10 ** (info["fader_db"] / 20)
                x = y
        # Use a copy-on-write clone only after matching the PCM, including the tails.
        candidate = ref if ref else src.parent / "Media" / target.name
        if (
            not candidate.is_symlink()
            and candidate.is_file()
            and candidate.resolve().is_relative_to(src.parent.parent.resolve())
            and candidate.stat().st_size <= 8 * (b - a) + 65536
        ):
            info = sf.info(candidate)
            if (
                info.frames == b - a
                and info.channels == 2
                and info.samplerate == SR
                and info.subtype == "PCM_24"
            ):
                old = sf.read(candidate, dtype="float32")[0]
                if np.max(abs(old - x[a:b])) <= 2**-23:
                    clone(candidate, target)
                    reuse += 1
        if not target.exists():
            sf.write(target, x[a:b], SR, "PCM_24")
        if ref:
            source = target
            if not tr.get("printed_source") or not (
                candidate.is_file()
                and target.stat().st_size == ref.stat().st_size
                and same_bytes(ref, target)
            ):
                source = out / "Sources" / target.name
                source.parent.mkdir(exist_ok=True)
                clone(ref, source)
            tr["audio"] = source.relative_to(out).as_posix()
        if not tr.get("muted"):
            mix[a:b] += g * sf.read(target, dtype="float32")[0]
        text += item(name, tr.get("muted"), g, a, b - a)
    master = sf.read(render / (title + ".wav"), dtype="float32")[0]
    delta = float(np.max(abs(mix - master)))
    if not delta < 1e-5:
        raise ValueError(f"Bad project sum {delta}")
    for ext in [".m4a", ".mid"]:
        shutil.copyfile(render / (title + ext), out / (title + ext))
    studio.dump(out / (title + " 源谱.json"), s)
    (out / (title + ".RPP")).write_text(text + ">\n")
    return dict(title=title, tracks=len(s["tracks"]), reused=reuse, sum_error=delta)


def same_bytes(a, b):
    with a.open("rb") as l, b.open("rb") as r:
        while True:
            data = l.read(1024 * 1024)
            if data != r.read(1024 * 1024):
                return False
            if not data:
                return True
