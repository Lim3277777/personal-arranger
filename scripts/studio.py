"""Local arrangement tools. Each operation writes to a new, empty directory."""

import argparse
import json
import math
import re
import subprocess
from pathlib import Path

import imageio_ffmpeg
import mido
import numpy as np
import sound as fx
import soundfile as sf
from input_audio import analyze, audio, hum, separate
from phrases import mono

S = 44100
import guitar
import phrasing as phr
import groove
import performance as perf
import ensemble
import musicians
import touchup

GUITARS = {
    "clean": 27,
    "swell": 27,
    "lead": 29,
    "slide": 29,
    "bend": 29,
    "release": 29,
    "power": 30,
    "double": 30,
    "mute": 30,
}
GM = {
    **GUITARS,
    **groove.PROGRAMS,
    "fl": 73,
    "ob": 68,
    "cl": 71,
    "tb": 57,
    "tp": 56,
    "hp": 46,
    "ti": 47,
    "vn": 48,
    "va": 41,
    "vc": 42,
    "vs": 48,
    "cs": 42,
    "vt": 44,
    "hn": 60,
    "pf": 0,
    "gl": 10,
    "pad": 89,
    "arp": 81,
    "ondes": 85,
    "low": 38,
    "kick": -1,
    "hat": -1,
    "sn": -1,
    "bd": -1,
    "cy": -1,
    "gi": -1,
    "rise": None,
    "fall": None,
}


def dump(path, data):
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )


def safe(s):
    if (
        not isinstance(s, str)
        or not s.strip()
        or re.search(r"[/\\:\x00-\x1f]", s)
        or s.startswith(".")
    ):
        raise ValueError("Use a plain file name")
    return s


def notes(track):
    r = []
    for e in track["notes"]:
        a, d, p, v = e[:4]
        k = e[4] if len(e) > 4 else track["instrument"]
        pan = e[5] if len(e) > 5 else track.get("pan", 0)
        if (
            k not in GM
            or not 0 <= a
            or not d >= 0.025
            or not 0 <= p <= 127
            or int(p) != p
            or not 0 < v <= 127
            or not -1 <= pan <= 1
            or not math.isfinite(a + d)
        ):
            raise ValueError(f"Invalid note {e}")
        r.append((a, d, int(p), v, k, pan))
    return sorted(r)


def midi(path, score):
    if any(t.get("guitar_rests") for t in score["tracks"]):
        import copy, mixdesk

        score = copy.deepcopy(score)
        mixdesk.midi_view(score)
    if any(t.get("answer_notes") for t in score["tracks"]):
        import lead_roles

        score = lead_roles.active(score)
    bpm = score["bpm"]
    sec = 60 / bpm
    m = mido.MidiFile(ticks_per_beat=480, charset="utf8")
    head = mido.MidiTrack()
    m.tracks.append(head)
    head.extend(
        [
            mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(bpm)),
            mido.MetaMessage(
                "time_signature",
                numerator=score.get("meter", [4, 4])[0],
                denominator=score.get("meter", [4, 4])[1],
            ),
        ]
    )
    if score.get("key"):
        head.append(mido.MetaMessage("key_signature", key=score["key"]))
    for name, t in score.get("markers", []):
        if t < 0:
            raise ValueError("Negative marker")
    last = 0
    for name, t in sorted(score.get("markers", []), key=lambda x: x[1]):
        now = round(t * 480 / sec)
        head.append(mido.MetaMessage("marker", text=name, time=now - last))
        last = now
    ch = 0
    for j, tr in enumerate(score["tracks"]):
        if "audio" in tr or tr.get("muted"):
            continue
        pr = tr.get("program", GM[tr["instrument"]])
        if pr is None:
            continue
        if ch == 9:
            ch += 1
        if pr >= 0 and ch > 15:
            ch += int(ch % 16 == 9)
        port = 0 if pr < 0 else ch // 16
        c = 9 if pr < 0 else ch % 16
        ch += int(pr >= 0)
        t = mido.MidiTrack()
        m.tracks.append(t)
        if port:
            t.append(mido.MetaMessage("midi_port", port=port))
        t.name = tr.get("midi_name", f"{j + 1:02} " + tr["instrument"])
        t.append(mido.Message("program_change", channel=c, program=max(pr, 0)))
        q = []
        prev = {}
        voice = dict(tr, notes=tr["midi_strokes"]) if tr.get("string_lines") else tr
        for a, d, p, v, k, pan in notes(voice):
            a0 = round(a * 480 / sec)
            if k in ("bend", "release", "slide") and tr.get("amp") == "lead":
                bend = 8191 if k == "release" else -8191
                for h in range(17):
                    q.append(
                        [
                            a0
                            + round(
                                min(0.22 if k != "slide" else 0.093, d * 0.6)
                                * 480
                                * h
                                / 16
                                / sec
                            ),
                            -201,
                            round(bend * (0.5 + 0.5 * math.cos(math.pi * h / 16))),
                            0,
                        ]
                    )
            b = round((a + d) * 480 / sec)
            if p in prev and prev[p][0] >= a0:
                if a0 == prev[p][3]:
                    prev[p][0] = max(b, prev[p][0])
                    continue
                prev[p][0] = max(prev[p][3] + 1, a0 - 1)
            q.append([a0, p, round(v), a0])
            prev[p] = [max(a0 + 1, b), p, 0, a0]
            q.append(prev[p])
        extra = list(perf.midi_cc(tr)) if "strokes" in tr.get("flow", {}) else []
        for at, val in tr.get("pitch_bends", []):
            q.append([round(at * 480 / sec), -201, val, 0])
        for at, cc, val in tr.get("cc", []) + extra:
            q.append([round(at * 480 / sec), -cc - 1, val, 0])
        last = 0
        for tm, p, v, _ in sorted(q):
            if p == -201:
                event = mido.Message("pitchwheel", channel=c, pitch=v, time=tm - last)
            elif p < 0:
                event = mido.Message(
                    "control_change", control=-p - 1, value=v, channel=c, time=tm - last
                )
            else:
                event = mido.Message(
                    "note_on" if v else "note_off",
                    note=p,
                    velocity=v,
                    channel=c,
                    time=tm - last,
                )
            t.append(event)
            last = tm
    if len(m.tracks) > 1:
        if hasattr(path, "write"):
            m.save(file=path)
        else:
            m.save(path)


def render_part(path, score, i, stems=None, report=None):
    """The same performance path for a whole session and an isolated edit.
    Returns pre-bus, pre-master PCM. Caller holds the studio render lock.
    """
    duration = score["duration"]
    fx.N = round(duration * S)
    tr = score["tracks"][i]
    if report is None:
        report = {"tracks": []}
    if stems is None and tr.get("voice_design"):
        raise ValueError("Render source-dependent timbres in the full session")
    fx.rng = np.random.default_rng(score.get("seed", 1130) + tr.get("take_seed", i))
    if tr.get("answer_notes") and not (
        tr.get("lead_di")
        and tr.get("guitar_touch")
        and tr.get("amp") == "lead"
        and not tr.get("bow")
        and "audio" not in tr
    ):
        raise ValueError("Prepare an electric solo before changing its role")
    name = safe(tr["name"])
    phr.validate(tr, duration)
    flow = tr.get("flow", {})
    played = "strokes" in flow or flow.get("strum") or tr.get("guitar_touch", False)
    x = fx.blank()
    if "audio" in tr:
        if tr.get("printed_source"):
            y, sr = sf.read(path.parent / tr["audio"], dtype="float32", always_2d=True)
            if (
                sr != S
                or y.shape != x.shape
                or tr.get("offset")
                or tr.get("pan")
                or tr.get("room", 0.16)
                or tr.get("curve")
                or tr.get("highpass")
                or tr.get("echo")
                or tr.get("presence_cut")
                or tr.get("amp")
                or flow.get("rests")
            ):
                raise ValueError(
                    "Expected unchanged aligned stereo print and dB automation only"
                )
        else:
            y = audio(path.parent / tr["audio"])
        offset = tr.get("offset", 0)
        if len(y) / S + offset > duration + 0.05 and not tr.get("trim"):
            raise ValueError(
                f"{name} exceeds arrangement. Extend duration or set trim explicitly"
            )
        fx.put(x, offset, y, 1, tr.get("pan", 0))
    elif tr.get("string_lines"):
        import string_line

        string_line.play(x, tr)
        perf.ride(x, tr)
        if not np.isfinite(x).all() or not 1e-6 < abs(x).max() < 1:
            raise ValueError("Check guitar signal")
        return x
    elif tr.get("partial_voice"):
        import orbit

        orbit.play(x, tr, notes(tr))
    elif tr.get("voice_design"):
        import sound_scene

        sound_scene.play(
            x, tr, [stems / r["file"] for r in report["tracks"]], score["tracks"]
        )
    elif tr.get("instrument") == "ondes":
        import ondes

        ondes.play(x, tr)
    elif tr.get("bow"):
        import bowing

        bowing.play(x, tr, notes(tr))
    elif played:
        if any(
            a + d > duration + 0.002 or k not in GUITARS
            for a, d, p, v, k, pan in notes(tr)
        ):
            raise ValueError("Expected guitar performance inside song")
        if tr.get("answer_notes"):
            import lead_roles

            lead_roles.play(x, tr)
        else:
            perf.play(x, tr)
    else:
        events = groove.close_hats(notes(tr))
        if tr.get("touchup") and tr.get("instrument") == "pf":
            events = touchup.pedal_events(tr, events, duration)
        smooth_guitar = flow.get("guitar")
        kit = ensemble.Kit(events) if flow.get("live_kit") else None
        parts = (
            phr.guitar_edges(events, tr)
            if smooth_guitar
            else ((e, False, None) for e in events)
        )
        for (a, d, p, v, k, pan), leg, tail in parts:
            if a + d > duration + 0.002:
                raise ValueError(f"{name} note ends outside song: {a + d}")
            if kit and k in ensemble.ACOUSTIC:
                y, pre = kit.note(k, a, d, v), 0
                balance = flow.get("balance_db", {}).get(k, 0)
                if not -18 <= balance <= 9:
                    raise ValueError("Kit balance")
                y *= 10 ** (balance / 20)
            elif k in GUITARS:
                y, pre = guitar.guitar(k, p, d, v, fx.rng, leg, tail), 0
            elif k == "rim" and tr.get("frame_drum"):
                import stage_brass

                y, pre = stage_brass.frame(p, d, v, S), 0
            elif k in groove.PROGRAMS:
                y, pre = groove.note(k, p, d, v), 0
                balance = flow.get("balance_db", {}).get(k, 0)
                if not -18 <= balance <= 9:
                    raise ValueError("Kit balance in dB")
                if balance:
                    y = y * 10 ** (balance / 20)
            elif flow.get("kit") and k in phr.DRUM:
                y, pre = phr.kit(k, p, d, v)
                balance = flow.get("balance_db", {}).get(k, 0)
                if not -18 <= balance <= 9:
                    raise ValueError("Kit balance in dB")
                if balance:
                    y = y * 10 ** (balance / 20)
            elif k in ("cs", "vs") and tr.get("phrase_bows"):
                import ensemble_phrases

                y, pre = ensemble_phrases.short_bow(fx, p, d, v, k)
            elif k == "arp" and tr.get("stage_lute"):
                import stage_brass

                y, pre = stage_brass.lute(p, d, v, S), 0
            elif k == "low" and tr.get("stage_bass"):
                import stage_brass

                y, pre = stage_brass.bass(p, d, v, S), 0
            elif k == "arp" and tr.get("stage_brass"):
                import stage_brass

                y, pre = stage_brass.strike(p, d, v, S), 0
            elif k in fx.bank:
                y, pre = fx.sample(k, p, d, v / 90)
                if k == "pf" and tr.get("piano_colour"):
                    import piano_colour

                    y = piano_colour.voice(y, p, v, a, tr["piano_colour"])
            else:
                y, pre = fx.synth(k, p, d), 0
            if tr.get("musicians"):
                y = musicians.colour(y, k, v, tr["musicians"])
            if (
                k == "pf"
                and tr.get("key_balance")
                and tr["key_balance"]["mode"] != "pedal"
            ):
                import piano_touch

                y = piano_touch.damp(y, v, p, d, tr["key_balance"]["mode"])
            if tr.get("attack_alignment") == "measured":
                import ensemble_timing

                pre += ensemble_timing.advance(y, S, k, pre, a)
            jitter = tr.get(
                "humanize",
                0.012 if k in ("vn", "va", "vc", "vs", "cs", "hn", "vt") else 0,
            )
            fx.put(
                x,
                a - pre + fx.rng.uniform(-jitter, jitter),
                y,
                (v / 90) * fx.mult.get(k, 1),
                pan,
            )
    musicians.air(x, tr)
    if tr.get("lead_di"):
        import lead

        if not tr.get("guitar_touch") or tr.get("amp") != "lead":
            raise ValueError("Expected a prepared lead track")
        x = lead_roles.cabinet(x) if tr.get("answer_notes") else lead.amp(x)
    elif tr.get("amp"):
        x = guitar.amp(
            x,
            tr["amp"],
            flow.get("guitar", False),
            touch=tr.get("guitar_touch", False),
        )
        if tr["amp"] == "lead" and not played:
            shape = []
            for a, d, p, v, k, pan in notes(tr):
                shape.extend(
                    [
                        (a, min(1.1, v / 90)),
                        (a + d * 0.27, 0.86 * v / 90),
                        (a + d * 0.73, (0.98 if k == "bend" else 0.8) * v / 90),
                        (a + d, (0.86 if flow.get("guitar") else 0.57) * v / 90),
                    ]
                )
            fx.amp(x, sorted(shape))
    touchup.even(x, tr)
    if tr.get("highpass"):
        x = fx.filt(x, tr["highpass"], "highpass")
    if tr.get("presence_cut"):
        x -= tr["presence_cut"] * fx.filt(x, [1050, 3600], "bandpass")
    if tr.get("echo"):
        fx.delay(x, tr.get("delay", 45 / score["bpm"]), tr["echo"])
    if tr.get("room", 0.16):
        if score.get("ensemble"):
            ensemble.room(x, tr, score["ensemble"])
        else:
            fx.room(x, tr.get("room", 0.16), tr.get("rt", 2.35), 0.03)
    if not tr.get("printed_source"):
        fx.balance(x, tr.get("db", -24))
        curve = tr.get("curve")
        if curve:
            fx.amp(x, curve)
        fx.amp(x, [(0, 0), (0.008, 1), (duration - 0.12, 1), (duration, 0)])
        phr.after_fx(x, tr)
    musicians.focus(x, tr)
    if tr.get("answer_notes"):
        tr = lead_roles.part(tr, tr["answer_notes"])
    helped = touchup.support_fingers(x, tr)
    helped += touchup.soften_repicks(x, tr)
    if helped:
        report.setdefault("supported_joins", {})[name] = helped
    if tr.get("lead_di"):
        lead.settle(x, tr)
    perf.ride(x, tr)
    if tr.get("mix_moves") and not tr.get("printed_source"):
        import lead_roles

        lead_roles.lift(x, tr["mix_moves"])
    if tr.get("space_cues"):
        if "audio" in tr:
            raise ValueError("Use an instrumental track for space cues")
        import space_cues

        space_cues.play(x, tr["space_cues"])
    if tr.get("tone_moves"):
        import sound_scene

        sound_scene.shape(x, tr["tone_moves"])
    if "drum_peak" in tr:
        if (
            tr.get("instrument") not in ("sn", "kick", "tomlo", "tommid", "tomhi")
            or "audio" in tr
        ):
            raise ValueError("Drum peak control requires a scored drum part")
        import stage_brass

        stage_brass.control_transient(x, tr["drum_peak"], S)
    if not np.isfinite(x).all() or abs(x).max() < 1e-6:
        raise ValueError(f"Bad track: {name}")
    return x


def render(path, out, score=None):
    if score is None:
        score = json.loads(path.read_text())
    title = safe(score["title"])
    duration = score["duration"]
    if not 1 <= duration <= 1800 or not 5 < score["bpm"] <= 480:
        raise ValueError("Check length and tempo")
    fx.N = round(duration * S)
    mix = fx.blank()
    stems = out / "stems"
    stems.mkdir()
    report = {"seconds": duration, "bpm": score["bpm"], "tracks": []}
    plain = score.get("stem_names") == "plain"
    if plain and len({safe(t["name"]).casefold() for t in score["tracks"]}) != len(
        score["tracks"]
    ):
        raise ValueError("Use unique instrument names")
    peak = 0
    for i, tr in enumerate(score["tracks"]):
        name = safe(tr["name"])
        x = render_part(path, score, i, stems, report)
        peak = max(peak, float(abs(x).max()))
        mix += x
        fn = stems / (f"{name}.wav" if plain else f"{i + 1:02} {name}.wav")
        sf.write(fn, x, S, "FLOAT")
        report["tracks"].append({"file": fn.name, "notes": len(tr.get("notes", []))})
    if score.get("ensemble"):
        report["bus"] = ensemble.drum_bus(stems, report["tracks"], score, mix)
        report["ensemble"] = ensemble.report(score)
    for item, tr in zip(report["tracks"], score["tracks"]):
        if tr.get("muted"):
            item["muted"] = True
            mix -= sf.read(stems / item["file"], dtype="float32")[0]
    peak = max(peak, float(abs(mix).max()))
    if mix.std() < 1e-7:
        raise ValueError("Silent or cancelling mix")
    if not 0 < score.get("max_gain", 1.5) <= 1.5:
        raise ValueError("max_gain must be in (0,1.5]")
    gain = min(0.85 / peak, score.get("max_gain", 1.5))
    report["print_gain"] = gain
    check = fx.blank()
    for row in report["tracks"]:
        fn = stems / row["file"]
        x = sf.read(fn, dtype="float32")[0] * gain
        sf.write(fn, x, S, "PCM_24")
        if not row.get("muted"):
            check += sf.read(fn, dtype="float32")[0]
    report.update(
        gain=gain,
        peak=float(abs(check).max()),
        sum_error=float(abs(check - mix * gain).max()),
    )
    if report["sum_error"] > 1e-5:
        raise ValueError("Stem check failed")
    sf.write(out / (title + ".wav"), check, S, "PCM_24")
    subprocess.run(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-v",
            "error",
            "-nostdin",
            "-n",
            "-i",
            str(out / (title + ".wav")),
            "-c:a",
            "aac",
            "-b:a",
            "288k",
            str(out / (title + ".m4a")),
        ],
        check=True,
    )
    midi(out / (title + ".mid"), score)
    if any("flow" in tr for tr in score["tracks"]):
        import continuity

        report["continuity"] = continuity.audit(score, stems)
    return report


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    for cmd in [
        "render",
        "analyze",
        "split",
        "hum",
        "legato",
        "poly",
        "from-midi",
        "audit",
        "bar",
        "connect",
    ]:
        p = sp.add_parser(cmd)
        p.add_argument("source", type=Path)
        p.add_argument("out", type=Path)
        if cmd in ("audit", "bar"):
            p.add_argument("--stems", type=Path)
        if cmd == "bar":
            p.add_argument("--bar", type=int, required=True)
            p.add_argument("--beat", type=float, default=1.0)
            p.add_argument("--bars", type=int, default=1)
        if cmd == "split":
            p.add_argument("--mode", choices=["voice", "six"], default="voice")
            p.add_argument("--shifts", type=int, choices=range(1, 6), default=1)
        if cmd == "poly":
            p.add_argument(
                "--instrument",
                choices=["vn", "va", "vc", "hn", "pf", "pad", "arp", "gl", "low"],
                default="pf",
            )
        if cmd in ("hum", "poly"):
            p.add_argument("--bpm", type=float, default=100)
        if cmd == "legato":
            p.add_argument(
                "--tracks",
                required=True,
                help="1-based monophonic track numbers counting all tracks, e.g. 1,3",
            )
    a = ap.parse_args()
    src = a.source.resolve(strict=True)
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError("Use a new or empty destination")
    if a.cmd == "render":
        r = render(src, out)
    elif a.cmd in ("bar", "audit", "connect"):
        import continuity as review
        import os

        score = json.loads(src.read_text())
        if a.cmd == "bar":
            r = review.measure(score, a.stems, a.bar, a.beat, a.bars)
        elif a.cmd == "audit":
            r = review.audit(score, a.stems)
        else:
            r = {}
            for i, tr in enumerate(score["tracks"], 1):
                phr.validate(tr, score["duration"])
                if "audio" in tr:
                    tr["audio"] = os.path.relpath(
                        (src.parent / tr["audio"]).resolve(), out
                    )
                elif phr.spans(tr, "sustain"):
                    r[i] = phr.connect(tr, score["bpm"])
            dump(out / "score.json", score)
            midi(out / "joined.mid", score)
    elif a.cmd in ("poly", "from-midi"):
        from ingest import read_midi, poly

        score = (
            read_midi(src)
            if a.cmd == "from-midi"
            else poly(audio(src), a.instrument, a.bpm)
        )
        dump(out / "score.json", score)
        if a.cmd == "poly":
            midi(out / "draft.mid", score)
        r = {
            "notes_by_track": [len(tr["notes"]) for tr in score["tracks"]],
            "unclosed_notes": score.get("unclosed_notes", 0),
        }
    elif a.cmd == "legato":
        score = json.loads(src.read_text())
        r = {}
        for j in map(int, a.tracks.split(",")):
            if not 1 <= j <= len(score["tracks"]):
                raise ValueError("Invalid track number")
            tr = score["tracks"][j - 1]
            ev = notes(tr)
            if any(len(e) != 4 for e in tr["notes"]) or any(
                u[0] + u[1] > v[0] + 0.045 for u, v in zip(ev, ev[1:])
            ):
                raise ValueError(
                    "Select a single unlayered four-field melody or bass part"
                )
            fixed = mono(
                [[t, t + d, p, v] for t, d, p, v, _, _ in ev], tr["instrument"] == "low"
            )
            tr["notes"] = [
                [round(t, 5), round(min(end, score["duration"]) - t, 5), p, v]
                for t, end, p, v in fixed
            ]
            r[j] = [len(ev), len(fixed)]
        import os

        for tr in score["tracks"]:
            if "audio" in tr:
                tr["audio"] = os.path.relpath((src.parent / tr["audio"]).resolve(), out)
        dump(out / "score.json", score)
        midi(out / "legato.mid", score)
    elif a.cmd == "analyze":
        r = analyze(audio(src))
    elif a.cmd == "split":
        r = separate(audio(src), out, a.mode, a.shifts)
    else:
        x = audio(src)
        raw, events = hum(x)
        r = {"raw": len(raw), "legato": len(events)}
        for label, ev in [("raw", raw), ("legato", events)]:
            score = {
                "title": label,
                "duration": len(x) / S + 1,
                "bpm": a.bpm,
                "tracks": [
                    {
                        "name": "Melody",
                        "instrument": "va",
                        "notes": [
                            [round(t, 4), round(end - t, 4), p, v]
                            for t, end, p, v in ev
                        ],
                    }
                ],
            }
            dump(out / (label + ".json"), score)
            midi(out / (label + ".mid"), score)
    dump(out / "report.json", r)
    print(out, flush=True)


if __name__ == "__main__":
    main()
