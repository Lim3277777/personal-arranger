"""Coordinate prepared instrument parts once. Times are in seconds, tracks start at 1."""

import copy
import numpy as np
import phrase_core as pc
import electronic_phrases as ep
import reaper_media as rm


def role(t):
    k = t.get("instrument")
    if t.get("audio") or t.get("muted") or not t.get("notes"):
        return "locked"
    if t.get("voice_design"):
        return ep.role(t) or "unsupported"
    if k == "lead" and t.get("solo_arc") and t.get("string_lines"):
        return k
    if k in ("lead", "power", "double", "clean"):
        return k if t.get("strums") else "unsupported"
    if k in (
        "vn",
        "va",
        "vc",
        "hn",
        "ob",
        "fl",
        "cl",
        "tp",
        "cs",
        "vs",
        "tb",
        "pf",
        "hp",
        "ti",
        "gl",
    ):
        return k
    if (t.get("flow") or {}).get("live_kit"):
        return k
    return ep.role(t) or "unsupported"


def attenuation(points, duration):
    a = np.asarray(points, float)
    if (
        a.ndim != 2
        or a.shape[1] != 2
        or not 3 <= len(a) <= 512
        or not np.isfinite(a).all()
        or a[0, 0] < 0
        or a[-1, 0] > duration
        or min(np.diff(a[:, 0])) < 0.00999
        or a[0, 1] != 0
        or a[-1, 1] != 0
        or min(a[:, 1]) < -12
        or max(a[:, 1]) > 0
    ):
        raise ValueError(
            "Use ordered 10ms or longer moves from and back to unity, -12..0 dB"
        )
    return a


def attenuate(audio, points):
    a = attenuation(points, (len(audio) + 1) / rm.S)
    l, r = np.rint(a[[0, -1], 0] * rm.S).astype(int)
    audio[l:r] *= (10 ** (np.interp(np.arange(l, r) / rm.S, *a.T) / 20))[:, None]


def prepare(score, tracks, rides=None):
    import chamber_phrases, piano_phrases, guitar_phrases, attack_phrases, ensemble_phrases

    t = copy.deepcopy(score)
    rides = rides or {}
    if not tracks or len(set(tracks)) != len(tracks) or set(rides) - set(tracks):
        raise ValueError("Select unique parts, including those with rides")
    report = {}
    for j in tracks:
        u = pc.part(t, j)
        k = role(u)
        if k in ("locked", "unsupported") or u.get("ensemble_pass"):
            raise ValueError(f"Part {j} is protected, unsupported or already processed")
        old = copy.deepcopy(u)
        if k in ("vn", "va", "vc", "hn", "ob", "fl", "cl", "tp"):
            chamber_phrases.apply(t, j)
        elif k in ("cs", "vs", "tb"):
            ensemble_phrases.apply(
                t, None if k == "tb" else j, j if k == "tb" else None
            )
        elif k == "pf":
            piano_phrases.apply(t, j)
        elif k in ("lead", "power", "double", "clean"):
            u["performance_colour"] = guitar_phrases.settings(u)
        elif k in ("kick", "hat", "gl", "ti", "hp"):
            attack_phrases.apply(t, j)
        elif k == "carrier":
            u["carrier_db"] = ep.carrier_curve(t, j)
        else:
            ep.apply(t, j)
        if j in rides:
            curve = attenuation(rides[j], t["duration"]).tolist()
            if k == "carrier":
                raise ValueError("Use the aligned carrier envelope")
            if u.get("performance_colour"):
                u["ensemble_db"] = curve
            else:
                pc.adjust(u, curve, 0, t["duration"])
        report[j] = dict(
            role=k, changes=sorted(key for key in u if u[key] != old.get(key))
        )
        u["ensemble_pass"] = "5.14"
    return t, report


def inspect(s, files, tracks, start, end):
    """Cluster score starts by instrument; confirm in audio, don't infer a cut from a note-off."""
    a, b = pc.span(s, start, end)
    if not tracks:
        tracks = list(range(1, len(files) + 1))
    if len(set(tracks)) != len(tracks):
        raise ValueError("Duplicate part")
    rows = []
    events = []
    for j in tracks:
        t = pc.part(s, j)
        f = files[j - 1]
        y = rm.read(f, a, b)
        row = dict(
            track=j,
            name=t["name"],
            role=role(t),
            processed=t.get("ensemble_pass"),
            level=pc.stats(y),
            muted=f.muted,
        )
        if t.get("solo_arc"):
            arc = t["solo_arc"]
            row["lead_insert"] = dict(
                start=arc["start"], end=arc["end"], drive=arc["drive"]
            )
        # Inspect 20 ms energy holes bounded by active 80 ms neighbours.
        hop = rm.S // 50
        frames = y[: len(y) // hop * hop].reshape(-1, hop, 2)
        e = 10 * np.log10(1e-14 + np.mean(frames.astype(float) ** 2, axis=(1, 2)))
        dips = []
        for i in range(4, len(e) - 4):
            mid = min(np.mean(e[i - 4 : i]), np.mean(e[i + 1 : i + 5]))
            if mid > -52 and e[i] < mid - 12 and e[i] <= min(e[i - 1], e[i + 1]):
                dips.append(round((a + i * hop) / rm.S, 3))
        row.update(review_dips=dips[:8], dip_count=len(dips))
        rows.append(row)
        if f.muted:
            continue
        for n in t.get("notes", []):
            if start <= n[0] < end and pc.active_attack(t, n[0]):
                events.append((n[0], j, n[2]))
    clusters = []
    for sec, j, pitch in sorted(events):
        if not clusters or sec - clusters[-1][0] > 0.10:
            clusters.append((sec, {}))
        clusters[-1][1].setdefault(j, []).append(pitch)
    out = []
    for sec, group in clusters:
        if len(group) < 2:
            continue
        contact = round(sec * rm.S)
        levels = {
            j: pc.db(
                rm.read(
                    files[j - 1],
                    contact,
                    min(files[j - 1].total, contact + round(0.13 * rm.S)),
                )
            )
            for j in group
            if contact < files[j - 1].total
        }
        out.append(dict(at=round(sec, 4), parts=group, post_db=levels))
    return dict(
        snapshot=pc.digest(s),
        parts=rows,
        clusters=out[:80],
        count=len(out),
        note="100 ms 内谱面落点，含连奏换音。20 ms 能量凹口只用于定位，鼓点和换气需听辨。",
    )


def overlap_review(score, files, foreground, tracks, start, end):
    """Separate attacks from held common tones. A hit is not a request to delete a note."""

    def pitched(j):
        t = pc.part(score, j)
        if files[j - 1].muted or t.get("instrument") in {
            None,
            "kick",
            "hat",
            "sn",
            "cy",
            "bd",
            "rise",
            "fall",
        }:
            return []
        return [
            n
            for n in t.get("notes", [])
            if n[0] < end
            and pc.active_attack(t, n[0])
            and (sum(n[:2]) > start or n[0] >= start - 0.20)
        ]

    lead = pitched(foreground)
    if not lead:
        raise ValueError("Choose an active pitched foreground in this passage")
    groups = {"unisons": [], "octaves": [], "held": []}
    scanned = []
    for j in tracks or range(1, len(files) + 1):
        if j == foreground:
            continue
        notes = pitched(j)
        if not notes:
            continue
        scanned.append(j)
        for n in notes:
            for p in lead:
                offset = n[2] - p[2]
                if offset % 12:
                    continue
                onset = max(n[0], p[0])
                at = max(start, onset)
                overlap = min(end, sum(n[:2]), sum(p[:2])) - at
                lag = n[0] - p[0]
                if abs(lag) <= 0.2 and onset >= start:
                    group = "octaves" if offset else "unisons"
                elif overlap >= 0.08 and not offset:
                    group = "held"
                else:
                    continue
                groups[group].append(
                    dict(
                        track=j,
                        pitch=n[2],
                        foreground_pitch=p[2],
                        at=at if group == "held" else n[0],
                        lag_ms=round(1000 * lag, 2),
                        support_at=n[0],
                        foreground_at=p[0],
                        overlap_s=round(max(0.0, overlap), 4),
                        gesture=n[4] if len(n) > 4 else None,
                    )
                )

    counts = {k: len(v) for k, v in groups.items()}
    for key, hits in groups.items():
        # Limit supporting detail. A long tutti should not fill the response.
        hits.sort(key=lambda h: (h["at"], h["track"]))
        del hits[8:]
        for hit in hits:
            a = round(max(start, hit["at"]) * rm.S)
            for field, j in [("part_db", hit["track"]), ("foreground_db", foreground)]:
                hit[field] = pc.db(rm.read(files[j - 1], a, a + rm.S // 10))
    return dict(
        foreground=foreground,
        checked_tracks=scanned,
        count=counts["unisons"],
        counts=counts,
        **groups,
        note="同音与八度按 200 ms 内先后起奏分列。held 含窗前已起奏且窗内重叠至少 80 ms 的同音。电平是标记后 100 ms 整轨 RMS，各列最多展示 8 处。保留有意齐奏。",
    )


def printed_pair(a, fa, b, fb, tracks, start, end, order):
    import ear

    if abs(a["duration"] - b["duration"]) > 0.001 or a["bpm"] != b["bpm"]:
        raise ValueError("Use versions on the same timeline")
    for j in tracks or []:
        if pc.part(a, j)["name"] != pc.part(b, j)["name"]:
            raise ValueError("Part order changed")
    lo, hi = pc.span(a, start, end, 12)
    pc.span(b, start, end, 12)
    return ear.pair(
        pc.mix(fa, lo, hi, tracks or None), pc.mix(fb, lo, hi, tracks or None), order
    )[0]


def _render(path, score, files, j, kit):
    import guitar_print, studio

    t = pc.part(score, j)
    if j in kit:
        return kit.pop(j)
    if role(t) in ("lead", "power", "double", "clean"):
        return guitar_print.print_part(score, j)
    return studio.render_part(
        path,
        copy.deepcopy(score),
        j - 1,
        stems=path.parent,
        report={"tracks": [{"file": str(f)} for f in files[: j - 1]]},
    )


def revoice(path, score, files, tracks, rides, work):
    """Fit just a scalar to a reproducible parent. Never re-synthesise a vocal print."""
    import attack_phrases

    new, report = prepare(score, tracks, rides)
    kit = [
        j
        for j, u in enumerate(score["tracks"], 1)
        if (u.get("flow") or {}).get("live_kit")
    ]
    old_bus = new_bus = {}
    if set(kit) & set(tracks):
        if set(kit) - set(tracks):
            raise ValueError(f"Select the entire linked drum bus {kit}")
        old_bus = attack_phrases.render_kit(path, copy.deepcopy(score), work)
        new_bus = attack_phrases.render_kit(path, copy.deepcopy(new), work)

    def parts():
        for j in tracks:
            f = files[j - 1]
            u = pc.part(new, j)
            if f.muted or not report[j]["changes"]:
                raise ValueError(f"No active changes on part {j}")
            y = rm.read(f, 0, f.total)
            if role(u) == "carrier":
                attenuate(y, u["carrier_db"])
                yield j, y
                continue
            raw = _render(path, score, files, j, old_bus)
            if raw.shape != y.shape:
                raise ValueError("Different parent duration")
            scale = float(np.vdot(raw, y) / max(1e-12, np.vdot(raw, raw)))
            error = float(
                np.linalg.norm(y - scale * raw) / max(1e-12, np.linalg.norm(y))
            )
            if not (0.01 < scale < 10 and error < 0.002):
                raise ValueError(
                    f"Part {j} parent mismatch {error:.5g}. Reconcile inherited envelopes before rendering."
                )
            report[j].update(parent_error=error, scale=scale)
            del raw, y
            x = _render(path, new, files, j, new_bus)
            if not np.isfinite(x).all() or x.shape != (f.total, 2):
                raise ValueError("Invalid print")
            yield j, x * scale

    return new, report, parts()


def render_branch(
    path,
    score,
    project,
    version,
    tracks,
    rides,
    snapshot,
    *,
    guitar=False,
    phrase=None,
    entrance=None,
):
    """Fresh numbered REAPER project. Copy old prints byte-for-byte unless selected."""
    from tempfile import TemporaryDirectory
    from pathlib import Path
    import re
    import soundfile as sf
    import phrase_studio as ps, studio, score_session as ss, reaper_export as rp, review

    if snapshot != pc.digest(score):
        raise ValueError("Stale score")
    files = rm.tracks(score, project)
    root = path.parent.parent
    title = rp.numbered(root)
    dest = root / title
    prod = path.parent / "制作" / "制作.RPP"
    if prod.exists() and (
        prod.is_symlink() or prod.parent.is_symlink() or prod.stat().st_size > 32000000
    ):
        raise ValueError("Use a local production session")
    old = prod.read_text().split("  <TRACK ") if prod.exists() else None
    paths = [path, project, *files] + ([prod] if old else [])
    initial = ps.stamp(paths)
    for f, t in zip(files, score["tracks"], strict=True):
        if f.muted != bool(t.get("muted")) or (
            t.get("audio") and t["audio"] != "Media/" + f.name
        ):
            raise ValueError("Resolve mute state and use portable Media prints first")
    with TemporaryDirectory(dir=root, prefix=".players-") as work:
        if entrance is not None:
            if guitar or phrase is not None or tracks != [entrance.support] or rides:
                raise ValueError(
                    "Use one support and no simultaneous whole-track changes"
                )
            import guitar_entry, lead_arc

            arc = isinstance(entrance, lead_arc.Solo)
            new, report, prints = (lead_arc if arc else guitar_entry).revise(
                score, files, entrance
            )
        elif guitar:
            import guitar_join

            new, report, prints = guitar_join.revise(
                score, files, tracks, rides, work, phrase
            )
        else:
            new, report, prints = revoice(path, score, files, tracks, rides, work)
        new["title"] = title
        edit, engine = (
            ("guitar joins", "5.15") if guitar else ("instrument pass", "5.14")
        )
        if entrance is not None:
            edit, engine = (
                ("lead solo", "5.17") if arc else ("clean guitar entrance", "5.16")
            )
        new.setdefault("revision", {}).update(
            parent=version, edit=edit, ensemble_version=engine
        )
        out = Path(work) / title
        media = out / "Media"
        base = out / "制作" / "基础"
        for folder in (media, base):
            folder.mkdir(parents=True)
        lanes = {}
        if old:
            for j, f in enumerate(files, 1):
                part = old[j]
                if "<VOLENV2" not in part:
                    continue
                if (
                    f'    NAME "{f.stem}"' not in part
                    or f'FILE "基础/{f.name}"' not in part
                ):
                    raise ValueError("Production order or media changed")
                rows = re.findall(r"(?m)^ +PT ([\d.]+) ([\d.]+) 0$", part)
                a = np.asarray(rows, float)
                # Older sessions rounded nearly coincident knots to the same
                # printed time. Collapse only equal gains, reject conflicting steps.
                if rows:
                    dup = np.flatnonzero(np.diff(a[:, 0]) == 0)
                    if np.any(abs(a[dup, 1] - a[dup + 1, 1]) > 1e-9):
                        raise ValueError("Two different gains at the same time")
                    a = np.delete(a, dup, axis=0)
                if (
                    len(rows) != part.count(" PT ")
                    or not rows
                    or not np.isfinite(a).all()
                    or min(a[:, 1]) < 0.03
                    or max(a[:, 1]) > 8
                    or np.any(np.diff(a[:, 0]) <= 0)
                ):
                    raise ValueError(
                        "Unsupported automation. Use positive linear gains."
                    )
                lanes[j] = a
        revised = {}
        for j, x in prints:
            f = files[j - 1]
            u = pc.part(new, j)
            lo, hi = f.offset, f.offset + f.frames
            if entrance is not None:
                if j in lanes:
                    raise ValueError(
                        "Resolve active volume automation before inserting a phrase"
                    )
                guitar_entry.write_insert(f, media / f.name, x, entrance)
                revised[j] = (f.gain, lo, f.frames)
                continue
            if np.max(abs(x[:lo]), initial=0) > 1e-6:
                lo = 0
            if np.max(abs(x[hi:]), initial=0) > 1e-6:
                hi = len(x)
            y = x[lo:hi]
            if u.get("carrier_db"):
                cv = np.array(u["carrier_db"])
                a = lanes.get(j, np.array([[0.0, 1.0]]))
                grid = np.unique(
                    np.r_[a[:, 0], cv[:, 0], np.arange(cv[0, 0], cv[-1, 0], 0.05)]
                )
                lanes[j] = np.array(
                    [grid, np.interp(grid, *a.T) * 10 ** (np.interp(grid, *cv.T) / 20)]
                ).T
            raw = (
                y / np.interp(np.arange(lo, hi) / rm.S, *lanes[j].T)[:, None]
                if j in lanes
                else y
            )
            peak = max(float(abs(y).max()), float(abs(raw).max()))
            if not 1e-7 < peak < 6:
                raise ValueError("Invalid source peak")
            gain = max(f.gain, peak / 0.94)
            sf.write(media / f.name, y / gain, rm.S, subtype="PCM_24")
            if j in lanes:
                sf.write(base / f.name, raw / gain, rm.S, subtype="PCM_24")
            revised[j] = (gain, lo, hi - lo)
        main = rp.header(new)
        companion = main.replace('RECORD_PATH "Media"', 'RECORD_PATH "../Media"')
        for j, f in enumerate(files, 1):
            if j not in revised:
                rp.clone(f, media / f.name)
                if j in lanes:
                    original = prod.parent / "基础" / f.name
                    if original.parent.is_symlink():
                        raise ValueError("Expected local base")
                    rp.clone(original, base / f.name)
            item = rp.item(
                rp.label(f.stem), f.muted, *revised.get(j, (f.gain, f.offset, f.frames))
            )
            main += item
            if j in lanes:
                pts = "".join(f"      PT {a:.12f} {b:.12f} 0\n" for a, b in lanes[j])
                env = f"    <VOLENV2\n      EGUID {rp.guid()}\n      ACT 1 -1\n      VIS 1 1 1\n      LANEHEIGHT 48 0\n      ARM 0\n      DEFSHAPE 0 -1 -1\n      VOLTYPE 0\n{pts}    >\n"
                item = item.replace("    <ITEM", env + "    <ITEM").replace(
                    'FILE "Media/', 'FILE "基础/'
                )
            companion += item.replace('FILE "Media/', 'FILE "../Media/')
        midi, rows = ss.sequence(new)
        (out / (title + ".mid")).write_bytes(midi)
        studio.dump(out / (title + " 源谱.json"), new)
        rpp = out / (title + ".RPP")
        rpp.write_text(main + ">\n")
        production = base.parent / "制作.RPP"
        production.write_text(companion + ss.guide(new, rows) + ">\n")
        if any(ss.extract(production, new, j) != rows[j] for j in rows):
            raise ValueError("MIDI mismatch")
        nf = rm.tracks(new, rpp)
        if entrance is not None:
            guitar_entry.check(score, files, new, nf, entrance, report)
        audio, err = ps.host(Path(work) / "check", new, nf)
        for j, a in lanes.items():
            f = nf[j - 1]
            y, rate = sf.read(base / f.name, dtype="float32")
            if rate != rm.S or y.shape != (f.frames, 2):
                raise ValueError("Base timeline mismatch")
            y *= (
                np.interp(np.arange(f.frames) / rm.S + f.offset / rm.S, *a.T)[:, None]
                * f.gain
            )
            if not f.muted and not np.allclose(
                y, rm.read(f, f.offset, f.offset + f.frames), atol=1e-5, rtol=0
            ):
                raise ValueError(f"Envelope mismatch on part {j}")
        levels = review.volume(audio)
        if levels["true_peak_dbtp"] >= 0:
            raise ValueError("True peak too high")
        ps.encode(out / (title + ".m4a"), audio)
        if ps.stamp(paths) != initial or dest.exists() or dest.is_symlink():
            raise ValueError("Project changed")
        out.rename(dest)
        return dict(
            project=str(dest / rpp.name), parts=report, levels=levels, host_error=err
        )
