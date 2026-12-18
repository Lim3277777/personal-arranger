"""Measure note decisions, real stem dynamics, group balance, stereo and loudness separately."""

from collections import defaultdict
import re, subprocess
import numpy as np
import imageio_ffmpeg
import continuity as c, ensemble, phrasing, daw


def volume(audio):
    r = subprocess.run(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-hide_banner",
            "-nostats",
            "-nostdin",
            "-f",
            "f32le",
            "-ar",
            str(c.S),
            "-ac",
            "2",
            "-i",
            "-",
            "-af",
            "ebur128=peak=true:framelog=verbose",
            "-f",
            "null",
            "-",
        ],
        input=audio.astype("<f4", copy=False).tobytes(),
        capture_output=True,
        check=True,
    )
    text = r.stderr.decode(errors="replace").split("Summary:")[-1]

    def metric(label):
        m = re.search(r"\b" + label + r":\s+([-+0-9.]+)\s", text)
        return float(m[1]) if m else None

    return dict(
        integrated_lufs=metric("I"),
        range_lu=metric("LRA") if len(audio) > c.S * 3 else None,
        true_peak_dbtp=metric("Peak"),
    )


def sustain_review(track, audio):
    """Find exposed techniques for listening. Durations are review filters, not JNDs."""
    import guitar_motion
    import phrase_core as pc
    import string_line

    cues = []
    if track.get("performance") != "recorded_contacts":
        return cues
    for raw in track.get("string_lines", []):
        line = string_line.Line.model_validate(raw)
        slots, _ = guitar_motion.schedule(line)
        for i, stroke in enumerate(line.strokes):
            scale = (slots[i + 1] - slots[i]) / string_line.duration(stroke)
            at = line.at + slots[i]
            for note in stroke.tones:
                duration = note.seconds * scale
                if (
                    duration >= 0.45
                    and note.move in ("slide", "bend")
                    and pc.active_attack(track, at)
                ):
                    x = audio[round(at * c.S) : round((at + duration) * c.S)]
                    if len(x) and pc.db(x) > -65:
                        cues.append(
                            dict(
                                at=round(float(at), 3),
                                move=note.move,
                                seconds=round(float(duration), 3),
                                pitch=note.pitch,
                            )
                        )
                at += duration
    return cues


def review(s, folder, voice_track=None):
    import phrase_core as pc

    if any(t.get("answer_notes") for t in s["tracks"]):
        import lead_roles

        s = lead_roles.active(s)
    files = c.printed(s, folder)
    if not files:
        raise ValueError("Need printed stems")
    if voice_track is not None and not 1 <= voice_track <= len(files):
        raise ValueError("Check vocal track")
    if voice_track is None:
        auto = [
            i
            for i, t in enumerate(s["tracks"], 1)
            if "audio" in t and ("人声" in t["name"] or "原唱" in t["name"])
        ]
        if len(auto) == 1:
            voice_track = auto[0]
    total = None
    voice = None
    flags = []
    parts = []
    for i, (tr, p) in enumerate(zip(s["tracks"], files), 1):
        x = c.read_mix(s, p)
        if total is None:
            total = np.zeros_like(x)
        if tr.get("muted"):
            continue
        total += x
        if i == voice_track:
            voice = x
        stats = daw.profile(x)
        role = ensemble.role(tr)
        item = dict(track=i, name=tr["name"], role=role, **stats)
        if stats["hits_at_full_scale"]:
            flags.append([i, "分轨触及满幅，排查削波"])
        by_voice = defaultdict(list)
        for e in tr.get("notes", []):
            if pc.active_attack(tr, e[0]):
                by_voice[phrasing.articulation(e, tr)].append(float(e[3]))
        item["articulation"] = {}
        for kind, hits in by_voice.items():
            a, b = np.percentile(hits, [10, 90])
            item["articulation"][kind] = dict(
                hits=len(hits),
                velocity_p10=round(float(a), 1),
                velocity_p90=round(float(b), 1),
            )
            if (
                len(hits) >= 8
                and b - a < 5
                and role in ("keys", "drums", "guitar", "bass")
            ):
                flags.append([i, kind + " 力度变化很小，核对是否刻意机械化"])
        if (
            tr.get("instrument") in ("vn", "vc", "va")
            and not any(cc == 11 for _, cc, v in tr.get("cc", []))
            and not tr.get("ride_db")
        ):
            flags.append([i, "长弓没有表情或音量曲线，检查换弓与起伏"])
        if (
            role == "guitar"
            and tr.get("performance") == "recorded_contacts"
            and tr.get("string_lines")
        ):
            cues = sustain_review(tr, x)
            if cues:
                item["sustain_review"] = cues[:24]
                flags.append(
                    [
                        i,
                        "复听长推弦和滑音落点，比较撤下主奏、只留快句和完整独奏。位置见 sustain_review，非故障判定。",
                    ]
                )
        elif role == "guitar" and not tr.get("guitar_touch"):
            flags.append([i, "可对比触弦演奏与当前奏法"])
        parts.append(item)
    if not parts or not np.isfinite(total).all() or np.max(abs(total)) < 1e-7:
        raise ValueError("No audible parts")
    loud = volume(total)
    if loud["true_peak_dbtp"] is not None and loud["true_peak_dbtp"] > -0.8:
        flags.append([0, "真峰值接近满幅，请核对有损编码余量"])
    mono = total.mean(1)
    change = round(c.level(mono) - c.level(total), 2)
    if change < -5:
        flags.append([0, "单声道折叠损失较多，检查左右声道相位"])
    balance = None
    if voice is not None and len(parts) > 1:

        def rms(x):
            z = x[: len(x) // 8820 * 8820].reshape(-1, 17640)
            return np.sqrt(np.mean(z * z, axis=1))

        v = rms(voice)
        back = rms(total - voice)
        active = (v > v.max() * 0.0631) & (back > 1e-5)
        if active.any():
            delta = c.db(v[active]) - c.db(back[active])
            balance = dict(
                track=voice_track,
                voice_minus_backing_db=[
                    round(float(v), 2) for v in np.percentile(delta, [10, 50, 90])
                ],
                seconds=round(float(active.sum()) * 0.2, 2),
            )
    feel = ensemble.report(s)
    return dict(
        mix=dict(**loud, mono_change_db=change, rms_dbfs=c.level(total)),
        vocal_balance=balance,
        ensemble=feel,
        parts=parts,
        listen_for=flags,
        basis="200 ms active vocal vs summed backing RMS P10, median, P90. Offline print, before live plug-ins. Flags prompt listening, not a quality grade.",
    )
