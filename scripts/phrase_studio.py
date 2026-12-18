"""Local print, offline REAPER confirmation and immutable, scoped revisions."""

import copy
import io
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import imageio_ffmpeg
import numpy as np
import soundfile as sf
import soxr
import phrase_core as pc
import reaper_export as rp
import reaper_media as media
import score_session as ss
import studio
from phrase_core import S


def stamp(paths):
    return [(x.stat().st_ino, x.stat().st_mtime_ns, x.stat().st_size) for x in paths]


def audition(s, files, start, end, tracks):
    lo, hi = pc.span(s, start, end, 12)
    for i in tracks:
        pc.part(s, i)
    y = pc.mix(files, lo, hi, tracks or None)
    if abs(y).max() < 1e-6:
        raise ValueError("Silent passage or muted selection")
    buf = io.BytesIO()
    y = soxr.resample(y, S, 24000)
    sf.write(
        buf,
        y / max(1, float(abs(y).max()) / 0.99),
        24000,
        format="WAV",
        subtype="PCM_16",
    )
    return buf.getvalue()


def host(tmp, s, files, guides="", lanes=None, reference=None):
    """Rebuild only a trusted subset. No FX, user Lua, project actions or in-place edits."""
    tmp.mkdir()
    (tmp / "Media").mkdir()
    for f in files:
        rp.clone(f, tmp / "Media" / f.name)
    rp.label(tmp.name)
    if any(c in str(tmp) for c in '"\n\r'):
        raise ValueError("Unsupported path")
    header, body = ss.audio_body(s, files, lanes).split("\n", 1)
    config = f'''  RENDER_FILE "{tmp}"
  RENDER_PATTERN "check"
  RENDER_RANGE 0 0 {s["duration"]:.12f} 0 1000
  RENDER_FMT 0 2 44100
  <RENDER_CFG
    ZXZhdxgAAA==
  >
'''
    session = tmp / "check.RPP"
    session.write_text(header + "\n" + config + body + guides + ">\n")
    subprocess.run(
        [
            "/Applications/REAPER.app/Contents/MacOS/REAPER",
            "-newinst",
            "-nosplash",
            "-renderproject",
            str(session),
        ],
        check=True,
        timeout=150,
        stdout=subprocess.DEVNULL,
    )
    y, sr = sf.read(tmp / "check.wav", dtype="float32", always_2d=True)
    total = round(s["duration"] * S)
    if sr != S or y.shape[1] != 2 or abs(len(y) - total) > 1:
        raise ValueError(f"REAPER returned {len(y)} frames instead of {total}")
    y = np.pad(y[:total], ((0, max(0, total - len(y))), (0, 0)))
    err = 0.0
    for lo in range(0, total, 12 * S):
        clip = y[lo : lo + 12 * S]
        err = max(
            err, float(abs(clip - pc.mix(reference or files, lo, lo + len(clip))).max())
        )
    if not np.isfinite(y).all() or err > 1e-5 or abs(y).max() >= 0.9999:
        raise ValueError(f"Clipped or mismatched REAPER print ({err})")
    return y, err


def perform(p, s, track, tmp):
    import ensemble

    score = copy.deepcopy(s)
    idx = track - 1
    t = pc.part(score, track)
    if t.get("flow", {}).get("live_kit") and score.get("ensemble"):
        rows = []
        for i, tr in enumerate(score["tracks"]):
            rows.append({"file": f"kit{i}.wav"})
            if tr.get("flow", {}).get("live_kit"):
                if "audio" in tr or tr.get("voice_design"):
                    raise ValueError("Use full render for a hybrid kit")
                y = studio.render_part(p, score, i)
                sf.write(tmp / rows[i]["file"], y, S, "FLOAT")
        ensemble.drum_bus(tmp, rows, score, np.zeros_like(y))
        return sf.read(tmp / rows[idx]["file"], dtype="float32")[0]
    return studio.render_part(p, score, idx)


def replace(p, s, new, track, edits, r, lo, hi, file, target, tmp):
    if file.muted or file.gain < 1e-5 or sf.info(file).subtype != "PCM_24":
        raise ValueError("Use a playing 24-bit stem with a nonzero fader")
    base = media.read(file, lo, hi)
    report = {}
    if edits:
        old = perform(p, s, track, tmp)[lo:hi].copy()
        gain = np.vdot(old, base) / max(1e-12, np.vdot(old, old))
        mismatch = float(
            np.linalg.norm(old * gain - base) / max(1e-9, np.linalg.norm(base))
        )
        if not (gain > 0 and mismatch < 0.035):
            raise ValueError(
                f"Source performance cannot reproduce this print ({mismatch:.3f}). Use a ride or a fresh export."
            )
        report["relative_residual"] = mismatch
        after = perform(p, new, track, tmp)[lo:hi].copy()
        delta = (after - old) * gain
        fade = min(round(0.04 * S), (hi - lo) // 4)
        ease = np.sin(np.linspace(0, np.pi / 2, fade))[:, None] ** 2
        delta[:fade] *= ease
        delta[-fade:] *= ease[::-1]
    else:
        curve = np.interp(np.arange(lo, hi) / S, *zip(*ss.envelope(r.points)))
        delta = base * (curve[:, None] - 1)
    if not np.isfinite(delta).all() or abs(delta).max() < 1e-5:
        raise ValueError("No measurable change on " + file.name)
    left = max(lo, file.offset)
    right = min(hi, file.offset + file.frames)
    if (
        right <= left
        or np.any(abs(delta[: left - lo]) > 2e-6)
        or np.any(abs(delta[right - lo :]) > 2e-6)
    ):
        raise ValueError(
            "Passage would extend beyond the trimmed item. Use a full export"
        )
    raw = sf.read(file, dtype="float32")[0]
    a, b = left - file.offset, right - file.offset
    raw[a:b] += delta[left - lo : right - lo] / file.gain
    if abs(raw).max() >= 1:
        raise ValueError("Would clip " + file.name)
    sf.write(target, raw, S, "PCM_24")
    check = sf.read(target, dtype="float32")[0]
    if not np.array_equal(raw[:a], check[:a]) or not np.array_equal(raw[b:], check[b:]):
        raise ValueError("Out-of-scope sample changed")
    return dict(track=track, delta=pc.stats(delta), **report)


def encode(path, y):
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
            "pipe:0",
            "-c:a",
            "aac",
            "-b:a",
            "288k",
            str(path),
        ],
        input=np.asarray(y, dtype="<f4").tobytes(),
        check=True,
    )


def branch(
    root, version, p, s, project, track, start, end, snapshot, edits, rides, intent
):
    if not 1 <= len(intent.strip()) <= 240:
        raise ValueError("Specify the intended listening change")
    lo, hi = pc.span(s, start, end)
    new, selected, changes = pc.revise(s, snapshot, track, start, end, edits, rides)
    files = media.tracks(s, project)
    paths = [p, project, *files]
    for t in s["tracks"]:
        if "audio" in t:
            a = p.parent / t["audio"]
            if (
                not a.resolve(strict=True).is_relative_to(p.parent)
                or a.suffix.lower() != ".wav"
            ):
                raise ValueError("Use portable audio sources")
            paths.append(a)
    initial = stamp(paths)
    title = rp.numbered(p.parent.parent)
    dest = p.parent.parent / title
    new["title"] = title
    new["revision"] = dict(
        parent=version,
        edit=intent,
        snapshot=snapshot,
        track=track,
        start=start,
        end=end,
        changes=changes,
        rides=[r.model_dump(mode="json") for r in rides],
    )
    with TemporaryDirectory(dir=p.parent.parent, prefix=".edit-") as scratch:
        tmp = Path(scratch)
        out = tmp / title
        (out / "Media").mkdir(parents=True)
        a, err_a = host(tmp / "before", s, files)
        reports = []
        for i, f in enumerate(files, 1):
            t = pc.part(new, i)
            if f.muted != bool(t.get("muted")):
                raise ValueError("Resolve score and session mute differences first")
            target = out / "Media" / f.name
            if i in selected:
                ride = next((r for r in rides if r.track == i), None)
                reports.append(
                    replace(
                        p, s, new, i, edits and i == track, ride, lo, hi, f, target, tmp
                    )
                )
            else:
                rp.clone(f, target)
                if not rp.same_bytes(f, target):
                    raise ValueError("Unchanged media mismatch")
            if "audio" in t:
                source = p.parent / t["audio"]
                if source == f and (i not in selected or t.get("printed_source")):
                    if i in selected:
                        t["printed_source"]["ride_db"] = copy.deepcopy(t["ride_db"])
                else:
                    (out / "Sources").mkdir(exist_ok=True)
                    rp.clone(source, out / "Sources" / f.name)
                    t["audio"] = "Sources/" + f.name
        score = out / (title + " 源谱.json")
        studio.dump(score, new)
        output = out / (title + ".RPP")
        output.write_text(ss.audio_body(new, files) + ">\n")
        after = media.tracks(new, output)
        data, rows = ss.sequence(new)
        (out / (title + ".mid")).write_bytes(data)
        lanes = {r.track: r.points for r in rides if not (edits and r.track == track)}
        source = [files[i - 1] if i in lanes else f for i, f in enumerate(after, 1)]
        ss.write(out, new, source, rows, lanes)
        b, err_b = host(tmp / "after", new, source, ss.guide(new, rows), lanes, after)
        outside = max(
            float(abs(a[:lo] - b[:lo]).max(initial=0)),
            float(abs(a[hi:] - b[hi:]).max(initial=0)),
        )
        change = b[lo:hi] - a[lo:hi]
        if outside > 1e-6 or abs(change).max() < 1e-5:
            raise ValueError("Change not isolated to this passage")
        encode(out / (title + ".m4a"), b)
        # Identical context, no loudness normalization across deliberate gain edits.
        x, y = max(0, lo - S), min(len(a), hi + S)
        clips = [a[x:y].copy(), b[x:y].copy()]
        for clip in clips:
            ramp = np.sin(np.linspace(0, np.pi / 2, 1100))[:, None] ** 2
            clip[: len(ramp)] *= ramp
            clip[-len(ramp) :] *= ramp[::-1]
        compare = np.concatenate(
            (clips[0], np.zeros((round(0.6 * S), 2), "f"), clips[1])
        )
        encode(out / "对照.m4a", compare)
        if stamp(paths) != initial or dest.exists() or dest.is_symlink():
            raise ValueError("Source or destination changed during rendering")
        out.rename(dest)
        return dict(
            version=str((dest / score.name).relative_to(root)),
            parent=version,
            path=str(dest / output.name),
            session=str(dest / "制作/制作.RPP"),
            audition=str(dest / "对照.m4a"),
            second_take_at=(y - x) / S + 0.6,
            tracks=reports,
            untouched_tracks=len(files) - len(selected),
            native_envelopes=list(lanes),
            max_outside_delta=outside,
            host_error=[err_a, err_b],
            before=pc.stats(a[lo:hi]),
            after=pc.stats(b[lo:hi]),
            difference=pc.stats(change),
        )
