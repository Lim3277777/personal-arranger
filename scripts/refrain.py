"""Compose a distinct monophonic answer and make room for it in a saved session."""

from pathlib import Path
import copy
from tempfile import TemporaryDirectory
import numpy as np
import soundfile as sf
from pydantic import Field
from workbench import Strict
import phrase_core as pc
from phrase_core import S
import reaper_export as rp
import reaper_media as media
import score_session as ss
import phrase_studio as ps
import studio
import ondes
import ear


class Entry(Strict):
    at: float = Field(ge=0)
    durations: list[float] = Field(min_length=2, max_length=12)
    pitches: list[int] = Field(min_length=2, max_length=12)
    pressure: list[int] = Field(min_length=2, max_length=12)
    level_db: float = Field(ge=-46, le=-20)
    chime: float = Field(default=0.25, ge=0, le=1)


class Plan(Strict):
    snapshot: str
    intent: str = Field(min_length=2, max_length=240)
    name: str = Field(min_length=1, max_length=40)
    entries: list[Entry] = Field(min_length=1, max_length=12)
    rides: list[pc.Ride] = Field(default_factory=list, max_length=15)
    comparisons: list[tuple[float, float]] = Field(min_length=1, max_length=4)


def material(s, plan):
    if plan.snapshot != pc.digest(s):
        raise ValueError("Read the current score first")
    if len(s["tracks"]) >= 100 or any(
        t["name"].casefold() == plan.name.casefold() for t in s["tracks"]
    ):
        raise ValueError("Choose a unique instrument and number")
    name = rp.label(plan.name)
    t = dict(
        name=name,
        midi_name=name,
        notes=[],
        instrument="ondes",
        room=0,
        db=-26,
        pan=0.03,
        synth_touch=[],
        resonances=[],
    )
    scopes = []
    end = -4
    for e in plan.entries:
        at = e.at
        if at < end + 3.1 or not 0.4 <= sum(e.durations) <= 12:
            raise ValueError("Keep answers 3.1 s apart with 0.4–12 s of sound")
        for d, k, v in zip(e.durations, e.pitches, e.pressure, strict=True):
            if not 0.09 <= d <= 5 or not 40 <= k <= 88 or not 1 <= v <= 127:
                raise ValueError("Choose playable notes and durations")
            t["notes"].append([at, d, k, v])
            at = round(at + d, 7)
        end = at
        if end + 0.4 > s["duration"]:
            raise ValueError("Leave time for the release")
        scopes.append((e.at, min(end + 3.1, s["duration"])))
        t["synth_touch"].append(dict(start=e.at, end=end, colour="air"))
        t["resonances"].append([e.at, e.chime])
    ondes.controls(t)
    new = copy.deepcopy(s)
    lanes = {}
    for r in plan.rides:
        tr = pc.part(new, r.track)
        if r.track in lanes or "audio" in tr or tr.get("muted"):
            raise ValueError(
                "Keep vocals, printed audio and muted instruments protected"
            )
        pc.adjust(tr, r.points, 0, s["duration"])
        lanes[r.track] = r.points
        scopes.extend(
            (a, b) for (a, x), (b, y) in zip(r.points, r.points[1:]) if x or y
        )
    for a, b in plan.comparisons:
        pc.span(s, a, b, 12)
        if b - a < 1:
            raise ValueError("Include musical context")
    new["tracks"].append(t)
    return new, lanes, scopes


def layer(p, s, plan):
    new, lanes, scopes = material(s, plan)
    x = studio.render_part(p, new, len(s["tracks"]))
    # Measure the current preset, then set the relative ride on the entire breath.
    t = new["tracks"][-1]
    points = []
    for e in plan.entries:
        end = e.at + sum(e.durations)
        a, b = round(e.at * S), round(end * S)
        trim = round(e.level_db - pc.db(x[a:b]), 4)
        points.extend([[e.at, trim], [min(end + 2.8, s["duration"]), trim]])
    shift = max(0, max(v for _, v in points) - 8)
    if shift:
        t["db"] += shift
        points = [[a, v - shift] for a, v in points]
    t["ride_db"] = points
    x = studio.render_part(p, new, len(s["tracks"]))
    if abs(x).max() >= 0.9:
        raise ValueError("Lead too hot")
    return new, lanes, scopes, x


def render_plan(p, s, plan):
    if isinstance(plan, Plan):
        return layer(p, s, plan)
    import string_line

    if isinstance(plan, string_line.GuitarPlan):
        return string_line.layer(p, s, plan)
    raise TypeError("Unknown performance")


def combine_envelopes(existing, added):
    # Interleaving is safe only across stretches of unity on both curves.
    def active(points):
        return [(a, b) for (a, x), (b, y) in zip(points, points[1:]) if x or y]

    if any(
        max(a, c) < min(b, d) for a, b in active(existing) for c, d in active(added)
    ):
        raise ValueError("Conflicting native envelopes")
    grid = {}
    for at, v in [*existing, *added]:
        if at in grid and grid[at] != v:
            raise ValueError("Conflicting automation point")
        grid[at] = v
    return sorted(grid.items())


def preview(p, s, files, plan, start, end):
    lo, hi = pc.span(s, start, end, 12)
    new, lanes, _, x = render_plan(p, s, plan)
    a = pc.mix(files, lo, hi)
    b = a + x[lo:hi]
    if getattr(plan, "mode", None) == "revise_grouped":
        b -= media.read(files[plan.track - 1], lo, hi)
    for i, points in lanes.items():
        curve = np.interp(np.arange(lo, hi) / S, *zip(*ss.envelope(points)))
        b += media.read(files[i - 1], lo, hi) * (curve[:, None] - 1)
    return a, b


def publish(root, version, p, s, project, plan):
    files = media.tracks(s, project)
    paths = [p, project, *files]
    initial = ps.stamp(paths)
    if any(
        bool(t.get("muted")) != f.muted
        or ("audio" in t and t["audio"] != "Media/" + f.name)
        for t, f in zip(s["tracks"], files)
    ):
        raise ValueError("Use a self-contained print with matching mutes")
    new, lanes, scopes, x = render_plan(p, s, plan)
    slot = getattr(plan, "track", None)
    lead_name = new["tracks"][slot - 1 if slot else -1]["name"]
    rp.label(lead_name)
    title = rp.numbered(p.parent.parent)
    dest = p.parent.parent / title
    new["title"] = title
    with TemporaryDirectory(dir=p.parent.parent, prefix=".phrase-") as scratch:
        tmp = Path(scratch)
        out = tmp / title
        (out / "Media").mkdir(parents=True)
        before, err_a = ps.host(tmp / "before", s, files)
        for i, f in enumerate(files, 1):
            if i == slot:
                if not f.muted and plan.mode != "revise_grouped":
                    raise ValueError("Slot must be muted before replacement")
                continue
            target = out / "Media" / f.name
            if i in lanes:
                r = next(r for r in plan.rides if r.track == i)
                ps.replace(
                    p,
                    s,
                    new,
                    i,
                    False,
                    r,
                    round(r.points[0][0] * S),
                    round(r.points[-1][0] * S),
                    f,
                    target,
                    tmp,
                )
            else:
                rp.clone(f, target)
                if not rp.same_bytes(f, target):
                    raise ValueError("Unrelated track changed")
        hook = media.Placed(out / "Media" / (lead_name + ".wav"))
        hook.offset = 0
        hook.frames = hook.total = len(x)
        hook.gain = float(abs(x).max() / 0.5)
        hook.muted = False
        sf.write(hook, x / hook.gain, S, "PCM_24")
        output = out / (title + ".RPP")
        placed = list(files)
        if slot is None:
            placed.append(hook)
        else:
            placed[slot - 1] = hook
        output.write_text(ss.audio_body(new, placed) + ">\n")
        after = media.tracks(new, output)
        source = [files[i - 1] if i in lanes else f for i, f in enumerate(after, 1)]
        # Keep existing editable rides when changes occupy disjoint time spans.
        old = s.get("revision", {})
        old_lanes = old.get("native_lanes")
        if old_lanes is None:
            old_lanes = {
                str(r["track"]): r["points"]
                for r in old.get("rides", [])
                if not (old.get("changes") and r["track"] == old.get("track"))
            }
        for key, points in old_lanes.items():
            i = int(key)
            base = source[i - 1]
            src = media.Placed(p.parent / "制作" / "基础" / base.name)
            if (
                not src.is_file()
                or src.is_symlink()
                or not src.resolve().is_relative_to(p.parent)
            ):
                raise ValueError("Missing automation media")
            if i == slot:
                raise ValueError("Cannot restore over an existing manual envelope")
            lanes[i] = combine_envelopes(points, lanes.get(i, []))
            for key in ("offset", "frames", "total", "gain", "muted"):
                setattr(src, key, getattr(base, key))
            source[i - 1] = src
        new["revision"] = dict(
            parent=version,
            edit=plan.intent,
            plan=plan.model_dump(mode="json"),
            native_lanes={str(i): pts for i, pts in lanes.items()},
        )
        score = out / (title + " 源谱.json")
        studio.dump(score, new)
        data, rows = ss.sequence(new)
        (out / (title + ".mid")).write_bytes(data)
        ss.write(out, new, source, rows, lanes)
        result, err_b = ps.host(
            tmp / "after", new, source, ss.guide(new, rows), lanes, after
        )
        protected = np.ones(len(result), bool)
        for a, b in scopes:
            protected[round(a * S) : round(b * S)] = False
        outside = float(np.max(abs(result[protected] - before[protected]), initial=0))
        if outside > 1e-6:
            raise ValueError(f"Change outside approved passages {outside}")
        ps.encode(out / (title + ".m4a"), result)
        montages = []
        clips = []
        for a, b in plan.comparisons:
            lo, hi = round(a * S), round(b * S)
            audio, meta = ear.pair(before[lo:hi], result[lo:hi])
            clips.append(dict(start=a, end=b, **meta))
            if montages:
                montages.append(np.zeros((round(0.85 * S), 2), "f"))
            montages.append(audio)
        ps.encode(out / "对照.m4a", np.concatenate(montages))
        if ps.stamp(paths) != initial or dest.exists() or dest.is_symlink():
            raise ValueError("Version changed")
        out.rename(dest)
        return dict(
            version=str((dest / score.name).relative_to(root)),
            audio_tracks=len(after),
            midi_tracks=len(rows),
            native_envelopes=len(lanes),
            unchanged_tracks=len(files) - len(plan.rides) - int(slot is not None),
            max_outside_delta=outside,
            render_errors=[err_a, err_b],
            comparisons=clips,
        )
