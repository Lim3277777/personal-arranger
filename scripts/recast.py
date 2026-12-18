"""Create a new arrangement from verified dry takes, not a stack of mastered prints."""

import re
from copy import deepcopy

import numpy as np
import soundfile as sf

import mix_session as ms
import mixdesk as md
import reaper_media as rm
import signal_voice
from reaper_media import S


def multiply(lane, shape, duration):
    if not shape:
        return lane
    a = np.asarray(shape, float)
    if (
        a.ndim != 2
        or a.shape[1] != 2
        or not np.isfinite(a).all()
        or a[0, 0] < 0
        or a[-1, 0] > duration
        or np.any(np.diff(a[:, 0]) <= 0)
        or a[:, 1].max() > 9
        or a[:, 1].min() < -120
    ):
        raise ValueError("Check arrangement automation")
    a[:, 1] = np.where(a[:, 1] <= -120, 0, 10 ** (a[:, 1] / 20))
    if lane is None:
        return a
    # The product of linear gain ramps is quadratic. Subdivide only where both move.
    t = np.union1d(a[:, 0], lane[:, 0])
    x = np.interp(t, *lane.T)
    y = np.interp(t, *a.T)
    count = np.maximum(
        1, np.ceil(np.sqrt(abs(np.diff(x) * np.diff(y)) / 0.0004)).astype(int)
    )
    t = np.concatenate(
        [np.linspace(l, h, n, endpoint=False) for l, h, n in zip(t, t[1:], count)]
        + [t[-1:]]
    )
    return np.column_stack((t, np.interp(t, *lane.T) * np.interp(t, *a.T)))


def arrange(path, source, project, layout, work, verify=False):
    name = layout["title"]
    if (
        not re.fullmatch(r"新编曲[一二三四五六七八九十]", name)
        or name == source["title"]
    ):
        raise ValueError("Choose a distinct arrangement")
    old = md.MixPlan.model_validate(source["mixdesk"]["plan"])
    parent = ms.prepare(path, source, project, old, verify=verify)
    if parent["linked"] or ms.pc.digest(source) != layout["snapshot"]:
        raise ValueError("Save pending takes and check the source")
    chosen = layout["keep"]
    ids = {i: j for j, i in enumerate(chosen, 1)}
    if len(ids) != len(chosen) or not set(ids) <= set(
        range(1, len(source["tracks"]) + 1)
    ):
        raise ValueError("Check take list")
    s = {
        k: deepcopy(source[k])
        for k in ("duration", "key", "bpm", "meter", "seed", "stem_names")
        if k in source
    }
    s.update(
        title=name,
        tracks=[deepcopy(source["tracks"][i - 1]) for i in chosen],
        revision=dict(
            parent=str(path.relative_to(path.parent.parent.parent)),
            edit="reorchestrate",
        ),
        markers=layout["markers"],
        theme_development=layout["theme"],
        story=layout["story"],
    )
    base = [parent["base"][i - 1] for i in chosen]
    lanes = {j: parent["lanes"][i] for i, j in ids.items() if i in parent["lanes"]}
    frames = round(s["duration"] * S)
    for part in layout["voices"]:
        label = ms.rp.label(part["name"])
        if label != part["name"] or label in [t["name"] for t in s["tracks"]]:
            raise ValueError("Check new label")
        ms.studio.notes(part)
        g = rm.Placed(work / (label + ".wav"))
        if g.exists() or g.is_symlink():
            raise ValueError("Use an empty private render folder")
        y = signal_voice.perform(part, frames)
        if y.shape != (frames, 2) or not 0 < np.max(np.abs(y)) < 0.97:
            raise ValueError("Check instrument headroom")
        g.gain, g.offset, g.frames, g.total, g.muted = 1.0, 0, frames, frames, False
        sf.write(g, y, S, subtype="PCM_24")
        base.append(g)
        s["tracks"].append(deepcopy(part))
    for j, t in enumerate(s["tracks"], 1):
        a = multiply(lanes.get(j), layout["levels"].get(t["name"]), s["duration"])
        if a is not None:
            lanes[j] = a
    if set(layout["levels"]) - {t["name"] for t in s["tracks"]}:
        raise ValueError("Unknown part in shape")
    buses = []
    for b in old.buses:
        parts = [ids[i] for i in b.parts if i in ids]
        if parts:
            buses.append(
                dict(
                    name=b.name, parts=parts, key=ids[b.key] if b.key else None, fx=b.fx
                )
            )
    plan = md.MixPlan(
        buses=buses + layout["buses"],
        master=old.master,
        reference_lufs=old.reference_lufs,
        ceiling=old.ceiling,
    )
    plan.check(s)
    paths = parent["paths"] + base[len(ids) :]

    def read(j, a, b):
        x = rm.read(base[j - 1], a, b)
        if j in lanes:
            x *= md.lane_gain(lanes[j], a, b)[:, None]
        return x

    return dict(
        score=s,
        base=base,
        files=base,
        read=read,
        paths=paths,
        stamp=parent["stamp"] + ms.ps.stamp(paths[len(parent["paths"]) :]),
        lanes=lanes,
        raw_lanes=lanes,
        linked={},
        plan=plan,
    )


def publish(path, source, project, layout):
    with ms.TemporaryDirectory() as tmp:
        session = arrange(path, source, project, layout, ms.Path(tmp), verify=True)
        return ms._publish(session, path.parent.parent / layout["title"], source)
