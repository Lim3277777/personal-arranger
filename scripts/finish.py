"""Prepare an independent, calibrated performance without changing orchestration."""

import copy
import os
import tempfile
from pathlib import Path

import bowing
import daw
import ensemble
import musicians
import review
import studio
import touchup
import workbench as wb


def signature(score):
    return [
        (
            t["name"],
            t.get("instrument"),
            sorted((e[0], e[2]) for e in t.get("notes", [])),
        )
        for t in score["tracks"]
    ]


def prepare(s, amount):
    if not 0.1 <= amount <= 1:
        raise ValueError("Use strength 0.1 to 1")
    if s.get("finish_pass"):
        raise ValueError("Use the previous score for another take")
    old = signature(s)
    changes = []
    if not s.get("ensemble"):
        s["ensemble"] = dict(
            room_seed=1921, decay=1.78, predelay=0.024, threshold_db=-22
        )
    for i, tr in enumerate(s["tracks"], 1):
        if tr.get("muted") or "audio" in tr or not tr.get("notes"):
            continue
        role = ensemble.role(tr)
        if role == "drums":
            tr.setdefault("flow", {}).update(kit=True, live_kit=True)
        if tr.get("touchup"):
            continue
        if (
            tr.get("amp") in ("lead", "glass", "crunch")
            or tr.get("instrument") == "pf"
            or bowing.eligible(tr)
            or role == "drums"
        ):
            changes.extend(touchup.polish(s, [i], amount))
    if not changes and not any(t.get("touchup") for t in s["tracks"]):
        raise ValueError("Need playable instrument notes")
    import lead

    for tr in s["tracks"]:
        if (
            tr.get("amp") == "lead"
            and tr.get("flow", {}).get("strokes")
            and "audio" not in tr
            and not tr.get("muted")
            and all(
                (n[4] if len(n) > 4 else tr.get("instrument"))
                in ("lead", "bend", "release", "slide")
                for n in tr["notes"]
            )
        ):
            lead.enable(tr)
    if signature(s) != old:
        raise ValueError("Pitch or note onset changed")
    wb.check(s)
    s["finish_pass"] = dict(strength=amount, edits=changes)
    return changes


def verify(s, mix, td, voice_track):
    stems = td / "stems"
    analysis = review.review(s, stems, voice_track)
    joined = musicians.transitions(s, stems)
    if any(t["hits_at_full_scale"] for t in analysis["parts"]):
        raise ValueError("Clipped stem")
    controls = []
    for i, t in enumerate(s["tracks"], 1):
        if not bowing.eligible(t):
            continue
        motion = {}
        for cc in (1, 11):
            values = [v for _, k, v in t.get("cc", []) if k == cc]
            motion[str(cc)] = [min(values), max(values)] if values else None
        controls.append(
            dict(
                track=i,
                joins=sum(bool(out) for _, out in t.get("bow", [])),
                range=motion,
            )
        )
    drums = [
        dict(track=x["track"], voices=x["articulation"])
        for x in analysis["parts"]
        if x["role"] == "drums"
    ]
    warnings = analysis["listen_for"][:]
    for r in joined:
        if r["flag_count"] or r["abrupt"]:
            warnings.append([r["track"], "听辨吉他触弦及句尾"])
    for r in controls:
        if any(not v or v[0] == v[1] for v in r["range"].values()):
            warnings.append([r["track"], "检查弦乐表情映射"])
    peak = analysis["mix"].get("true_peak_dbtp")
    if peak is None or peak > -0.9:
        warnings.append([0, "复核真峰值"])
    return dict(
        master=analysis["mix"],
        voice=analysis["vocal_balance"],
        kit=drums,
        bus=mix.get("bus"),
        room=s.get("ensemble"),
        sends=[
            [i, t.get("room", 0.16)]
            for i, t in enumerate(s["tracks"], 1)
            if "audio" not in t
        ],
        strings=controls,
        guitars=joined,
        assisted=mix.get("supported_joins", {}),
        listen_for=warnings,
    )


def run(path, source, root, checked_audio, amount=0.85, voice_track=None, ab=None):
    wb.check(source)
    s = copy.deepcopy(source)
    for t in s["tracks"]:
        if "audio" in t:
            checked_audio(path, t)
    edits = prepare(s, amount)
    name = studio.safe(s["title"])
    with tempfile.TemporaryDirectory(
        dir=path.parent.parent, prefix=".finish-"
    ) as scratch:
        tmp = Path(scratch)
        out = tmp / "take"
        out.mkdir()
        final = tmp.with_name("演奏润色-" + tmp.name[-7:])
        if final.exists():
            raise FileExistsError(final)
        s.pop("daw_trim_db", None)
        mix = studio.render(path, tmp, s)
        qa = verify(s, mix, tmp, voice_track)
        package = daw.package(
            s, tmp / "stems", out / (name + ".dawproject"), tmp / (name + ".wav"), -6
        )
        package.pop("path")
        qa["export"] = package
        for suffix in [".mid", ".m4a"]:
            (tmp / (name + suffix)).rename(out / (name + suffix))
        if ab is not None:
            ab(s, tmp / "stems", out)
        for t in s["tracks"]:
            if "audio" in t:
                t["audio"] = os.path.relpath(
                    (path.parent / t["audio"]).resolve(), final
                )
        s["revision"] = {"parent": str(path.relative_to(root)), "edit": "演奏润色"}
        s["finish_pass"]["checks"] = qa
        dst = out / (name + " 源谱.json")
        studio.dump(dst, s)
        if dst.stat().st_size > 40_000_000:
            raise ValueError("Score exceeds 40 MB")
        out.rename(final)
    return dict(
        version=str((final / dst.name).relative_to(root)),
        path=str(final),
        edits=edits,
        checks=qa,
    )
