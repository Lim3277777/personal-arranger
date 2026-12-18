"""Reversible mixing on top of saved instrument takes. No arbitrary project code."""

import hashlib
import re
import subprocess
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import imageio_ffmpeg
import numpy as np
import soundfile as sf

import mixdesk as md
import phrase_core as pc
import phrase_studio as ps
import reaper_export as rp
import reaper_media as rm
import review
import score_session as ss
import studio
from reaper_media import S

FX = Path(__file__).resolve().parent.parent / "assets" / "ArrangementDesk518.jsfx"


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def old_lanes(project, files):
    if not project.exists():
        return {}
    if (
        project.is_symlink()
        or project.parent.is_symlink()
        or project.stat().st_size > 32000000
    ):
        raise ValueError("Expected a local companion")
    raw = project.read_text()
    if re.search(r"(?m)^\s*(?:<FXCHAIN|<MASTERFXLIST|<AU |<JS |<VST |AUXRECV )", raw):
        raise ValueError("Do not discard live FX. Print an edited mix first.")
    chunks = raw.split("  <TRACK ")[1:]
    if len(chunks) < len(files):
        raise ValueError("Missing audio tracks")
    result = {}
    for j, f in enumerate(files, 1):
        part = chunks[j - 1]
        if f'    NAME "{f.stem}"' not in part:
            raise ValueError("Production order differs")
        if "<VOLENV2" not in part:
            continue
        if f'FILE "基础/{f.name}"' not in part:
            raise ValueError("Expected pre-envelope media")
        rows = re.findall(r"(?m)^ +PT ([\d.]+) ([\d.]+) 0$", part)
        if len(rows) < 2 or len(rows) != part.count(" PT "):
            raise ValueError("Unsupported envelope")
        points = np.asarray(rows, float)
        same = np.flatnonzero(np.diff(points[:, 0]) == 0)
        if np.any(abs(points[same, 1] - points[same + 1, 1]) > 1e-9):
            raise ValueError("Ambiguous envelope")
        result[j] = np.delete(points, same, axis=0)
    return result


def read_input(path, f, meta):
    if path.is_symlink() or path.parent.is_symlink() or not path.is_file():
        raise ValueError("Missing premix take")
    g = rm.Placed(path)
    g.gain, g.offset, g.frames = meta
    g.muted, g.total = f.muted, f.total
    info = sf.info(g)
    if (
        info.channels != 2
        or info.samplerate != S
        or info.frames != g.frames
        or not 0 <= g.offset < g.offset + g.frames <= g.total
        or not 0 < g.gain <= 8
    ):
        raise ValueError("Unexpected premix format")
    return g


def material(path, score, project):
    files = rm.tracks(score, project)
    prod = path.parent / "制作" / "制作.RPP"
    if prod.parent.is_symlink() or prod.is_symlink():
        raise ValueError("Unsafe production path")
    saved = score.get("mixdesk")
    if saved:
        effect = prod.parent / "Effects" / FX.name
        if (
            not effect.is_file()
            or effect.is_symlink()
            or effect.parent.is_symlink()
            or sha(effect) != saved["effect_sha256"]
            or sha(FX) != saved["effect_sha256"]
        ):
            raise ValueError("Check live effect version before remixing")
        if (
            not prod.exists()
            or sha(prod) != saved["production_sha256"]
            or sha(project) != saved["main_sha256"]
        ):
            raise ValueError(
                "Host mix changed after publication. Preserve edits before remixing."
            )
        lanes = {
            int(j): np.asarray(rows, float) for j, rows in saved["base_lanes"].items()
        }
    else:
        lanes = old_lanes(prod, files)
    base = []
    for j, f in enumerate(files, 1):
        if bool(score["tracks"][j - 1].get("muted")) != f.muted:
            raise ValueError("Resolve mute state before mixing")
        if saved or j in lanes:
            meta = saved["inputs"][j - 1] if saved else [f.gain, f.offset, f.frames]
            base.append(read_input(prod.parent / "基础" / f.name, f, meta))
        else:
            base.append(f)
        if j in lanes:
            a = lanes[j]
            if (
                a.ndim != 2
                or a.shape[1] != 2
                or not np.isfinite(a).all()
                or np.any(np.diff(a[:, 0]) <= 0)
                or a[:, 1].min() < 0
                or a[:, 1].max() > 8
            ):
                raise ValueError("Check source volume lane")
    paths = [path, project, *files, *base, FX] + ([prod] if prod.exists() else [])
    return files, base, lanes, paths


def patch_take(score, base, request, verify):
    """Change the performance *before* its fader, effects and shared detectors."""
    import guitar_entry
    import lead_arc

    j = request.support
    part = pc.part(score, j)
    render = lead_arc if isinstance(request, lead_arc.Solo) else guitar_entry
    lo, hi = pc.span(
        score, request.start, request.end, 90 if render is lead_arc else 12
    )
    f = base[j - 1]
    if not f.offset <= lo < hi <= f.offset + f.frames or sf.info(f).subtype != "PCM_24":
        raise ValueError("Insert needs a 24-bit take covering the whole phrase")
    if any(
        a <= request.start and b >= request.end for a, b in part.get("guitar_rests", [])
    ):
        raise ValueError("The fader mutes this phrase. Review the saved rides first.")
    if verify:
        new, report, [(index, clip)] = render.revise(score, base, request)
        if index != j:
            raise ValueError("Unexpected insert track")
        updated = pc.part(new, j)
    else:
        updated, clip, report = render.preview(score, base, request)
    if (
        clip.shape != (hi - lo, 2)
        or not np.isfinite(clip).all()
        or abs(clip).max() >= f.gain
    ):
        raise ValueError("Invalid pre-fader insert")
    return updated, (lo, hi, clip), report


def prepare(path, score, project, plan, *, verify=False, insert=None, piano=None):
    plan.check(score)
    files, base, lanes, paths = material(path, score, project)
    stamp = ps.stamp(paths)
    saved = score.get("mixdesk")
    if saved and verify and [sha(g) for g in base] != saved["base_sha256"]:
        raise ValueError("Premix media changed after publication")
    out = deepcopy(score)
    src_lanes = dict(lanes)
    linked = {}
    if verify and not score.get("mixdesk"):
        for j, lane in lanes.items():
            f = base[j - 1]
            for a in range(f.offset, f.offset + f.frames, 15 * S):
                b = min(f.offset + f.frames, a + 15 * S)
                y = rm.read(f, a, b) * md.lane_gain(lane, a, b)[:, None]
                if np.max(abs(y - rm.read(files[j - 1], a, b))) > 1e-5:
                    raise ValueError("Unmatched original volume lane " + str(j))
    for ride in plan.rides:
        j = ride.part
        if j in lanes:
            raise ValueError(
                "Keep existing volume automation intact. Use group controls for part "
                + str(j)
            )
        lanes[j] = ride.lane()
    if plan.linked_frets:
        import guitar_print

        j = plan.linked_frets
        t = pc.part(out, j)
        if j in src_lanes or base[j - 1].muted:
            raise ValueError("Use a dry active performed lead")
        if not t.get("linked_frets"):
            if verify:
                dry = guitar_print.print_part(out, j)
                if abs(dry - rm.read(base[j - 1], 0, None)).max() > 2e-5:
                    raise ValueError("Unmatched lead score")
            t["linked_frets"] = True
            linked[j] = guitar_print.print_part(out, j)
            f = base[j - 1]
            if (
                abs(linked[j]).max() >= f.gain
                or np.max(abs(linked[j][: f.offset]), initial=0) > 1e-6
                or np.max(abs(linked[j][f.offset + f.frames :]), initial=0) > 1e-6
            ):
                raise ValueError("Incompatible lead placement")
    patch, report = None, None
    if insert is not None:
        if not saved or plan != md.MixPlan.model_validate(saved["plan"]) or linked:
            raise ValueError("Change one performance under the existing mix first")
        part, patch, report = patch_take(score, base, insert, verify)
        out["tracks"][insert.support - 1] = part
    if piano is not None:
        import piano_touch

        if (
            insert is not None
            or linked
            or (saved and plan != md.MixPlan.model_validate(saved["plan"]))
            or (not saved and (plan.rides or plan.linked_frets))
        ):
            raise ValueError("Edit one piano performance under the original mix")
        j, mode = piano
        part, linked[j], report = piano_touch.render(
            path, score, base, src_lanes, j, mode
        )
        out["tracks"][j - 1] = part
    md.annotate_rests(out, plan)

    def read(j, a, b):
        x = linked[j][a:b].copy() if j in linked else rm.read(base[j - 1], a, b)
        if patch is not None and j == insert.support:
            lo, hi, clip = patch
            left, right = max(lo, a), min(hi, b)
            if left < right:
                x[left - a : right - a] = clip[left - lo : right - lo]
        if j in lanes:
            x *= md.lane_gain(lanes[j], a, b)[:, None]
        return x

    return {
        "score": out,
        "files": files,
        "base": base,
        "raw_lanes": src_lanes,
        "insert": insert,
        "patch": patch,
        "report": report,
        "lanes": lanes,
        "linked": linked,
        "paths": paths,
        "stamp": stamp,
        "read": read,
        "plan": plan,
    }


def preview(session, start, end, tracks=None):
    a, b = pc.span(session["score"], start, end, 12)
    # Prime the detectors on preceding music. Begin on the same block grid as the DAW.
    lo = max(0, (a - 5 * S) // md.BLOCK * md.BLOCK)
    y, buses, master, stats = md.control_room(
        session["score"], session["read"], session["plan"], lo, b
    )
    if tracks:
        # Solo after processing. Do not remove the rest of the band from the
        # sidechain or restart the master compressor when auditioning a stem.
        selected = np.zeros_like(y)
        for j in set(tracks):
            if pc.part(session["score"], j).get("muted"):
                continue
            x = session["read"](j, lo, b)
            selected += buses[j].apply(x) if j in buses else x
        y = master.apply(selected)
    return pc.mix(session["files"], a, b, tracks or None), y[a - lo :], stats


def audition(session, start, end, tracks=None):
    x, y, _ = preview(session, start, end, tracks)
    saved = session["score"].get("mixdesk")
    if saved:
        y = mastered(y, saved["safety_trim"], saved["safety_lane"], round(start * S))
    return x, y


def sidechain(source, key=False):
    """Zero-based source, post fader. Feed sidechain to 3/4 only."""
    return f"    AUXRECV {source} 0 1 0 0 0 0 0 {2 if key else 0} -1:U 0 -1 ''\n"


def bus_track(name, parts, fx, key=None, master=False):
    uid = rp.guid()
    state = " ".join(format(v, ".12g") for v in fx.sliders(key is not None))
    inputs = "".join(sidechain(i) for i in parts)
    if key is not None:
        inputs += sidechain(key, True)
    return f'''  <TRACK {uid}
    NAME "{rp.label(name)}"
    VOLPAN 1 0 -1 -1 1
    MUTESOLO 0 0 0
    TRACKID {uid}
    NCHAN 4
    MAINSEND {int(master)} 0
{inputs}    <FXCHAIN
      SHOW 0
      LASTSEL 0
      DOCKED 0
      BYPASS 0 0 0
      <JS "{FX.name}" ""
        {state} - - -
      >
      FLOATPOS 0 0 0 0
      FXID {rp.guid()}
      WAK 0 0
    >
  >
'''


def volume_lane(points):
    pts = "".join(f"      PT {a:.12f} {b:.12f} 0\n" for a, b in points)
    return f"""    <VOLENV2
      EGUID {rp.guid()}
      ACT 1 -1
      VIS 1 1 1
      LANEHEIGHT 48 0
      ARM 0
      DEFSHAPE 0 -1 -1
      VOLTYPE 0
{pts}    >
"""


def production(session, rows, trim, guard):
    score, base, plan = session["score"], session["base"], session["plan"]
    text = rp.header(score).replace('RECORD_PATH "Media"', 'RECORD_PATH "基础"')
    for j, f in enumerate(base, 1):
        item = rp.item(rp.label(f.stem), f.muted, f.gain, f.offset, f.frames)
        item = item.replace('FILE "Media/', 'FILE "基础/').replace(
            "MAINSEND 1 0", "MAINSEND 0 0"
        )
        if j in session["lanes"]:
            item = item.replace(
                "    <ITEM", volume_lane(session["lanes"][j]) + "    <ITEM"
            )
        text += item
    free = set(range(len(base)))
    for b in plan.buses:
        ids = [j - 1 for j in b.parts]
        text += bus_track("总线 " + b.name, ids, b.fx, b.key - 1 if b.key else None)
        free.difference_update(ids)
    routes = sorted(free) + list(range(len(base), len(base) + len(plan.buses)))
    stage = plan.master.model_copy(update={"trim": plan.master.trim + trim})
    if not -9 <= stage.trim <= 6:
        raise ValueError("Trim outside live range")
    output = bus_track("母带", routes, stage, master=True)
    if guard:
        output = output.replace("    <FXCHAIN", volume_lane(guard) + "    <FXCHAIN")
    text += output
    # MIDI guides stay editable but never double the performance in playback.
    guide = ss.guide(score, rows).replace(
        "    MUTESOLO 1 0 0",
        "    SHOWINMIX 0 0.6667 0.5 0 0.5 0 0 0\n    MUTESOLO 1 0 0",
    )
    return text + guide + ">\n"


def codec(path):
    raw = subprocess.check_output(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-v",
            "error",
            "-nostdin",
            "-i",
            str(path),
            "-ar",
            str(S),
            "-ac",
            "2",
            "-f",
            "f32le",
            "-",
        ],
        timeout=90,
    )
    return np.frombuffer(raw, dtype="<f4").reshape(-1, 2)


def protect(audio, target):
    """An offline, stereo-linked safety ride, exposed on the master bus.
    Oversample only for detection. A short hold, pre-roll and longer release
    prevent isolated peaks from determining the level of the entire record.
    A final true-peak measurement handles intersample and AAC overshoots.
    """
    import soxr

    hop = S // 100
    peaks = []
    for i in range(0, len(audio), 5 * S):
        a, b = max(0, i - 4 * hop), min(len(audio), i + 5 * S + 4 * hop)
        y = soxr.resample(audio[a:b], S, 4 * S, quality="HQ")
        y = y[4 * (i - a) : 4 * (i - a + 5 * S)]
        y = np.pad(y, ((0, (-len(y)) % (4 * hop)), (0, 0)))
        # Resampling alone can attenuate an isolated sample. Keep the larger
        # measurement so the guard covers both native and intersample peaks.
        source = audio[i : i + 5 * S]
        source = np.pad(source, ((0, (-len(source)) % hop), (0, 0)))
        peaks.extend(
            np.maximum(
                np.max(abs(y.reshape(-1, 4 * hop, 2)), axis=(1, 2)),
                np.max(abs(source.reshape(-1, hop, 2)), axis=(1, 2)),
            )
        )
    peak_db = 20 * np.log10(np.maximum(peaks, 1e-9))
    over = np.maximum(0.0, peak_db - target + 0.12)
    if not np.any(over):
        return []
    # No sustained loudness pushing. Let the final fixed trim handle hard cases.
    if (over > 0).mean() > 0.02 or over.max() > 1.8:
        return []
    shape = np.r_[np.linspace(0, 1, 6), np.ones(5), np.linspace(1, 0, 23)]
    attenuation = np.zeros(len(over) + len(shape))
    for j in np.flatnonzero(over):
        dest = attenuation[j : j + len(shape)]
        np.maximum(dest, shape * over[j], out=dest)
    envelope = 10 ** (-attenuation[7 : 7 + len(over)] / 20)
    used = np.flatnonzero(envelope < 1)
    ix = np.unique(
        np.clip(
            np.r_[0, used - 1, used, used + 1, len(envelope) - 1], 0, len(envelope) - 1
        )
    )
    return [(int(i) * hop / S, float(envelope[i])) for i in ix]


def mastered(audio, trim, guard, offset=0):
    y = audio * 10 ** (trim / 20)
    if guard:
        y *= md.lane_gain(guard, offset, offset + len(y))[:, None]
    return y


def master_margin(audio, plan, work):
    result = review.volume(audio)
    target = plan.ceiling
    if result["integrated_lufs"] is None:
        raise ValueError("Choose a non-silent mix")
    trim = (
        0.0
        if plan.reference_lufs is None
        else round(
            float(np.clip(plan.reference_lufs - result["integrated_lufs"], -2.0, 2.0)),
            4,
        )
    )
    guard = protect(audio * 10 ** (trim / 20), target)
    if not guard:
        trim = min(trim, target - result["true_peak_dbtp"] - 0.1)
    for i in range(4):
        wave = mastered(audio, trim, guard)
        aac = work / f"probe{i}.m4a"
        ps.encode(aac, wave)
        check = review.volume(codec(aac))
        peak = max(check["true_peak_dbtp"], review.volume(wave)["true_peak_dbtp"])
        if peak <= target + 1e-6:
            return round(trim, 5), guard
        trim -= peak - target + 0.15
    raise ValueError("Reduce master level and repeat the encoded check")


def print_stems(session, folder, controls, master, trim, guard):
    """Keep dry files and guide lanes. Derive prints using the linked bus gains."""
    media, inputs = folder / "Media", folder / "制作" / "基础"
    for path in (media, inputs):
        path.mkdir(parents=True, exist_ok=True)
    text = rp.header(session["score"])
    for j, g in enumerate(session["base"], 1):
        raw = inputs / g.name
        if session.get("insert") is not None and j == session["insert"].support:
            import guitar_entry

            guitar_entry.write_insert(g, raw, session["patch"][2], session["insert"])
        elif j in session["linked"]:
            original = session["linked"][j][g.offset : g.offset + g.frames] / g.gain
            sf.write(raw, original, S, subtype="PCM_24")
        else:
            rp.clone(g, raw)
        dest = media / g.name
        if g.muted:
            rp.clone(raw, dest)
            text += rp.item(g.stem, True, g.gain, g.offset, g.frames)
            continue
        # Read a short zero tail to capture any remaining EQ state.
        a, b = g.offset, min(g.total, g.offset + g.frames + S // 2)
        x = session["read"](j, a, b)
        if j in controls:
            x = controls[j].apply(x, a)
        x = master.apply(x, a)
        x = mastered(x, trim, guard, a)
        gain = max(g.gain, float(abs(x).max()) / 0.965)
        if gain > 8:
            raise ValueError("Stem requires excessive fader offset")
        sf.write(dest, x / gain, S, subtype="PCM_24")
        text += rp.item(g.stem, False, gain, a, b - a)
    return text + ">\n"


def bounce(folder, text, duration, target):
    """Only called on fresh, generated projects with trusted local effects."""
    header, body = text.split("\n", 1)
    if any(q in str(target) for q in '"\n\r') or target.exists():
        raise ValueError("Invalid render destination")
    session = folder / ("render-" + target.stem + ".RPP")
    config = f'''  RENDER_FILE "{target.parent}"
  RENDER_PATTERN "{target.stem}"
  RENDER_RANGE 0 0 {duration:.12f} 0 1000
  RENDER_FMT 0 2 44100
  <RENDER_CFG
    ZXZhdxgAAA==
  >
'''
    with session.open("x") as f:
        f.write(header + "\n" + config + body)
    try:
        subprocess.run(
            [
                "/Applications/REAPER.app/Contents/MacOS/REAPER",
                "-newinst",
                "-nosplash",
                "-renderproject",
                str(session),
            ],
            check=True,
            timeout=230,
            stdout=subprocess.DEVNULL,
        )
    finally:
        session.unlink(missing_ok=True)
    y, r = sf.read(target, dtype="float32", always_2d=True)
    n = round(duration * S)
    if (
        r != S
        or y.shape[1] != 2
        or abs(len(y) - n) > 1
        or not np.isfinite(y).all()
        or abs(y).max() >= 0.99999
    ):
        raise ValueError("Invalid host print")
    return np.pad(y[:n], ((0, max(0, n - len(y))), (0, 0)))


def export(
    path,
    score,
    project,
    plan,
    snapshot,
    *,
    trial=None,
    insert=None,
    piano=None,
    unnumbered=False,
):
    if snapshot != pc.digest(score):
        raise ValueError("Stale score")
    root = path.parent.parent
    title = "新编曲一" if unnumbered else rp.numbered(root, score["title"])
    dest = root / title if trial is None else trial / title
    if dest.is_symlink() or dest.exists():
        raise ValueError("Destination exists")
    bundle = prepare(
        path, score, project, plan, verify=True, insert=insert, piano=piano
    )
    new = bundle["score"]
    new["title"] = title
    new.setdefault("revision", {}).update(
        edit="piano retake"
        if piano is not None
        else "mixed guitar insert"
        if insert is not None
        else "mix",
        ensemble_version="5.18",
        parent=str(path.relative_to(root.parent)),
    )
    return _publish(
        bundle,
        dest,
        score,
        insert=insert,
        piano=piano,
        numbered=trial is None and not unnumbered,
    )


def _publish(bundle, dest, score, *, insert=None, piano=None, numbered=False):
    """Print the same checked session for a local edit or an independent arrangement."""
    new, plan = bundle["score"], bundle["plan"]
    title = new["title"]
    if not title or title != dest.name or dest.is_symlink() or dest.exists():
        raise ValueError("Check arrangement destination")
    plan.check(new)
    n = round(new["duration"] * S)
    y, ctrl, master, stats = md.control_room(new, bundle["read"], plan, 0, n)
    with TemporaryDirectory(dir=dest.parent, prefix=".desk-") as tmp:
        work = Path(tmp)
        folder = work / title
        production_path = folder / "制作" / "制作.RPP"
        main = folder / (title + ".RPP")
        trim, guard = master_margin(y, plan, work)
        reference = mastered(y, trim, guard)
        text = print_stems(bundle, folder, ctrl, master, trim, guard)
        if insert is not None:
            import guitar_entry

            reread = [
                read_input(
                    production_path.parent / "基础" / g.name,
                    g,
                    [g.gain, g.offset, g.frames],
                )
                for g in bundle["base"]
            ]
            guitar_entry.check(
                score, bundle["base"], new, reread, insert, bundle["report"]
            )
        if piano is not None:
            selected = piano[0]
            for j, old in enumerate(bundle["base"], 1):
                target = production_path.parent / "基础" / old.name
                if j != selected:
                    if not rp.same_bytes(old, target) or pc.part(new, j) != pc.part(
                        score, j
                    ):
                        raise ValueError(f"Unexpected change on track {j}")
                else:
                    g = read_input(target, old, [old.gain, old.offset, old.frames])
                    if abs(rm.read(g, 0, None) - bundle["linked"][j]).max() > 1e-6:
                        raise ValueError("Piano failed PCM round trip")
        main.write_text(text)
        effect = production_path.parent / "Effects" / FX.name
        effect.parent.mkdir()
        rp.clone(FX, effect)
        midi, rows = ss.sequence(new)
        (folder / (title + ".mid")).write_bytes(midi)
        live = production(bundle, rows, trim, guard)
        production_path.write_text(live)
        if any(ss.extract(production_path, new, j) != rows[j] for j in rows):
            raise ValueError("MIDI mismatch")
        prints = rm.tracks(new, main)
        m = bounce(folder, text, new["duration"], work / "main.wav")
        u = bounce(production_path.parent, live, new["duration"], work / "live.wav")
        errors = {
            "print": float(abs(reference - m).max()),
            "production": float(abs(m - u).max()),
        }
        if max(errors.values()) > 1e-5:
            i = np.unravel_index(abs(m - u).argmax(), u.shape)[0]
            raise ValueError(f"Host difference {errors} near {i / S:.5f}s")
        pcm = review.volume(m)
        out = folder / (title + ".m4a")
        ps.encode(out, m)
        decoded = codec(out)
        if abs(len(m) - len(decoded)) > 1024:
            raise ValueError("Check AAC length")
        aac = review.volume(decoded)
        if (
            max(pcm["true_peak_dbtp"], aac["true_peak_dbtp"]) > plan.ceiling + 1e-6
            or abs(pcm["integrated_lufs"] - aac["integrated_lufs"]) > 0.3
        ):
            raise ValueError("Host or AAC missed mastering checks")
        if not np.isfinite(decoded).all() or pcm["integrated_lufs"] is None:
            raise ValueError("Invalid output")
        new["mixdesk"] = {
            "engine": "5.18",
            "plan": plan.model_dump(mode="json"),
            "safety_trim": trim,
            "safety_lane": guard,
            "inputs": [[g.gain, g.offset, g.frames] for g in bundle["base"]],
            "base_lanes": {str(j): a.tolist() for j, a in bundle["raw_lanes"].items()},
            "base_sha256": [
                sha(production_path.parent / "基础" / g.name) for g in bundle["base"]
            ],
            "main_sha256": sha(main),
            "production_sha256": sha(production_path),
            "effect_sha256": sha(effect),
        }
        studio.dump(folder / (title + " 源谱.json"), new)
        if (
            ps.stamp(bundle["paths"]) != bundle["stamp"]
            or dest.exists()
            or dest.is_symlink()
            or (numbered and title != rp.numbered(dest.parent, score["title"]))
        ):
            raise ValueError("Source or version changed")
        folder.rename(dest)
        return {
            "project": str(dest / main.name),
            "live": str(dest / "制作" / production_path.name),
            "tracks": len(prints),
            "host_error": errors,
            "pcm": pcm,
            "encoded": aac,
            "trim_db": trim,
            "guard_points": len(guard),
            "buses": stats,
            **(
                {"premix_insert": bundle["report"]}
                if insert is not None or piano is not None
                else {}
            ),
        }
