"""Gain staging, printed-track measurements and self-contained DAWproject interchange."""

from pathlib import Path
from collections import defaultdict
from xml.etree import ElementTree as et
import math, tempfile, subprocess, zipfile
import numpy as np
import soundfile as sf
import continuity as c
import studio, performance

SCHEMA = Path(__file__).resolve().parents[1] / "assets/dawproject"


def profile(x):
    peak = float(np.max(np.abs(x)))
    if not math.isfinite(peak) or peak < 1e-8:
        raise ValueError("Silent or invalid track")
    blocks = x[: len(x) // 4410 * 4410].reshape(-1, 8820)
    rms = np.sqrt(np.mean(blocks * blocks, axis=1))
    active = rms >= max(float(rms.max()) * 10 ** (-24 / 20), 1e-9)
    return dict(
        peak_dbfs=round(float(c.db(peak)), 2),
        active_rms_dbfs=round(float(c.db(np.median(rms[active]))), 2),
        active_percent=round(float(np.mean(active)) * 100, 1),
        hits_at_full_scale=int((abs(x) >= 0.999999).sum()),
    )


def stage(x, target=-6.0):
    """Independent linear trims only, with the inverse placed at the DAW fader."""
    if not -15 <= target <= -3:
        raise ValueError("Target between -15 and -3 dBFS")
    info = profile(x)
    diff = target - float(c.db(np.max(abs(x))))
    boost = max(-15, min(18, math.floor(diff * 10) / 10))
    if abs(boost) < 0.75:
        boost = 0.0
    y = x * 10 ** (boost / 20)
    info.update(
        file_gain_db=boost,
        fader_db=-boost,
        staged_peak_dbfs=round(float(c.db(np.max(abs(y)))), 2),
    )
    return y, info


def measure(score, folder, target=-6):
    paths = c.printed(score, folder)
    if not paths:
        raise ValueError("Need printed tracks")
    rows = []
    for i, p in enumerate(paths):
        x = c.read_mix(score, p, include_muted=True)
        _, row = stage(x, target)
        stored = profile(sf.read(p, dtype="float32")[0])
        trim = getattr(p, "trim", 0)
        row.update(
            track=i + 1,
            name=score["tracks"][i]["name"],
            muted=bool(score["tracks"][i].get("muted")),
            stored_peak_dbfs=stored["peak_dbfs"],
            stored_active_rms_dbfs=stored["active_rms_dbfs"],
            stored_full_scale_samples=stored["hits_at_full_scale"],
            recorded_fader_db=trim,
            suggested_file_change_db=round(row["file_gain_db"] + trim, 2),
            suggested_fader_db=row["fader_db"],
        )
        rows.append(row)
    return dict(
        tracks=rows,
        target_dbfs=target,
        live_mixer_verified=False,
        basis="stored values measure the WAV before trim. recorded_fader_db comes from the saved RPP. peak_dbfs and active_rms_dbfs include that trim before mute. file_gain_db and fader_db are a proposed pair relative to the mix. No changes were applied.",
    )


def recalc(source, files, score, dest, target=-6):
    """Calibrate files for manual import. Source mix never overwritten."""
    dest.mkdir()
    total = None
    rows = []
    for i, p in enumerate(files):
        x = c.read_mix(score, p, include_muted=True)
        y, row = stage(x, target)
        row.update(name=score["tracks"][i]["name"], file=p.name)
        sf.write(dest / p.name, y, c.S, "PCM_24")
        got = sf.read(dest / p.name, dtype="float32")[0] * 10 ** (row["fader_db"] / 20)
        if np.max(abs(got - x)) > 1e-6:
            raise ValueError("Unexpected fader gain")
        if total is None:
            total = np.zeros_like(x)
        if not score["tracks"][i].get("muted"):
            total += got
        rows.append(row)
    master = (
        sf.read(source, dtype="float32")[0]
        if source
        else sum(c.read_mix(score, p) for p in files)
    )
    error = float(np.max(abs(total - master)))
    if error > 1e-5 or not np.isfinite(error):
        raise ValueError("Failed compensated stem check")
    return dict(rows=rows, sum_error=error, peak=float(abs(total).max()))


def fmt(x):
    return f"{x:.11f}".rstrip("0").rstrip(".") or "0"


def xmlroot(s, staged):
    e = et.SubElement
    root = et.Element("Project", version="1.0")
    e(root, "Application", name="Music Arranger", version="2.0")
    n, d = s.get("meter", [4, 4])
    t = e(root, "Transport")
    e(t, "Tempo", value=fmt(s["bpm"]), unit="bpm", id="bpm")
    e(t, "TimeSignature", numerator=str(n), denominator=str(d), id="meter")
    bank = e(root, "Structure")
    arr = e(root, "Arrangement", id="arr")
    lanes = e(arr, "Lanes", timeUnit="beats", id="lanes")
    beat = lambda v: fmt(v * s["bpm"] / 60)

    def lane(id, title, kind, vol=1.0):
        tr = e(bank, "Track", contentType=kind, loaded="true", id=id, name=title)
        channel = e(
            tr,
            "Channel",
            audioChannels="2",
            role="master" if id == "mix" else "regular",
            id=id + "c",
            solo="false",
        )
        if id != "mix":
            channel.set("destination", "mixc")
        e(
            channel,
            "Mute",
            value="true"
            if kind == "notes"
            or (kind == "audio" and s["tracks"][int(id[1:])].get("muted"))
            else "false",
            id=id + "m",
        )
        e(channel, "Pan", unit="normalized", value="0.5", min="0", max="1", id=id + "p")
        e(
            channel,
            "Volume",
            unit="linear",
            value=fmt(vol),
            min="0",
            max="2",
            id=id + "v",
        )
        line = e(lanes, "Lanes", track=id, id=id + "l")
        clips = e(line, "Clips", id=id + "s")
        if id == "mix":
            return
        clip = e(
            clips,
            "Clip",
            time="0",
            duration=beat(s["duration"]),
            playStart="0",
            name=title,
            contentTimeUnit="seconds" if kind == "audio" else "beats",
        )
        return line, clip

    for i, row in enumerate(staged["rows"]):
        ident = f"a{i}"
        line, clip = lane(ident, row["name"], "audio", 10 ** (row["fader_db"] / 20))
        a = e(
            clip,
            "Audio",
            id=ident + "a",
            duration=fmt(s["duration"]),
            channels="2",
            sampleRate=str(c.S),
        )
        e(a, "File", path="audio/" + row["file"])
    data = dict(note_tracks=0, notes=0, controls=0)
    for i, tr in enumerate(s["tracks"]):
        if tr.get("answer_notes"):
            import lead_roles

            tr = lead_roles.part(tr, tr["answer_notes"])
        if "audio" in tr or studio.GM[tr["instrument"]] is None:
            continue
        ident = f"n{i}"
        line, clip = lane(ident, tr["name"], "notes")
        notes = e(clip, "Notes", id=ident + "n")
        data["note_tracks"] += 1
        ch = "9" if studio.GM[tr["instrument"]] == -1 else "0"
        for a, dur, p, v, kind, pan in studio.notes(tr):
            e(
                notes,
                "Note",
                time=beat(a),
                duration=beat(dur),
                channel=ch,
                key=str(p),
                vel=fmt(v / 127),
            )
            data["notes"] += 1
        if tr.get("pitch_bends"):
            points = e(
                line, "Points", id=ident + "pb", unit="normalized", timeUnit="beats"
            )
            e(points, "Target", expression="pitchBend", channel=ch)
            for at, v in tr["pitch_bends"]:
                e(
                    points,
                    "RealPoint",
                    time=beat(at),
                    value=fmt((v + 8192) / 16383),
                    interpolation="linear",
                )
                data["controls"] += 1
        controllers = defaultdict(dict)
        extra = list(performance.midi_cc(tr)) if "strokes" in tr.get("flow", {}) else []
        for at, cc, v in tr.get("cc", []) + extra:
            controllers[cc][at] = v
        for cc, values in controllers.items():
            points = e(
                line,
                "Points",
                id=ident + "cc" + str(cc),
                unit="normalized",
                timeUnit="beats",
            )
            e(
                points,
                "Target",
                expression="channelController",
                controller=str(cc),
                channel=ch,
            )
            for at, val in sorted(values.items()):
                e(
                    points,
                    "RealPoint",
                    time=beat(at),
                    value=fmt(val / 127),
                    interpolation="linear",
                )
                data["controls"] += 1
    lane("mix", "Master", "audio notes")
    if s.get("markers"):
        markers = e(arr, "Markers", id="markers", timeUnit="beats")
        for name, at in sorted(s["markers"], key=lambda v: v[1]):
            e(markers, "Marker", time=beat(at), name=name)
    meta = et.Element("MetaData")
    e(meta, "Title").text = s["title"]
    return root, meta, data


def package(score, folder, output, master=None, target=-6):
    files = c.printed(score, folder)
    if not files:
        raise ValueError("Need printed WAVs")
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        tmp = Path(tmp)
        staged = recalc(master, files, score, tmp / "audio", target)
        root, meta, report = xmlroot(score, staged)
        with zipfile.ZipFile(
            tmp / "ready", "x", zipfile.ZIP_DEFLATED, compresslevel=2, allowZip64=True
        ) as z:
            for name, tree in [("Project", root), ("MetaData", meta)]:
                xml = et.tostring(tree, encoding="UTF-8", xml_declaration=True)
                subprocess.run(
                    [
                        "/usr/bin/xmllint",
                        "--nonet",
                        "--noout",
                        "--schema",
                        str(SCHEMA / (name + ".xsd")),
                        "-",
                    ],
                    input=xml,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    check=True,
                )
                z.writestr(name.lower() + ".xml", xml)
            for p in sorted((tmp / "audio").glob("*.wav")):
                z.write(p, "audio/" + p.name)
        with zipfile.ZipFile(tmp / "ready") as z:
            if z.testzip():
                raise ValueError("CRC failed")
            doc = et.fromstring(z.read("project.xml"))
            ids = {e.get("id") for e in doc.iter() if "id" in e.attrib}
            if any(
                e.get(k) not in ids
                for e in doc.iter()
                for k in ["track", "destination"]
                if k in e.attrib
            ):
                raise ValueError("Missing destination")
            lanes = doc.findall(".//Audio/File")
            if len(lanes) != len(files) or any(
                el.get("path") not in z.namelist() for el in lanes
            ):
                raise ValueError("Missing audio clip")
            for tr, row in zip(doc.findall("Structure/Track"), staged["rows"]):
                gain = float(tr.find("Channel/Volume").get("value"))
                if abs(gain * 10 ** (row["file_gain_db"] / 20) - 1) > 1e-7:
                    raise ValueError("Invalid fader")
        if output.exists():
            raise FileExistsError(output)
        (tmp / "ready").rename(output)
    return dict(
        path=str(output),
        **report,
        audio_tracks=len(files),
        sum_error=staged["sum_error"],
        peak=staged["peak"],
        schema_valid=True,
    )
