"""Compare printed stems with score events at beat boundaries. dBFS = stereo RMS.
Assumes fixed tempo, same start/length, unity gain printed stems (not live mixer settings).
"""

from collections import defaultdict
from pathlib import Path
from itertools import combinations
import numpy as np
import soundfile as sf
from scipy.ndimage import maximum_filter1d, uniform_filter1d
from phrasing import clusters, spans, articulation, validate, GUITAR, S


def grid(score):
    n, d = score.get("meter", [4, 4])
    if not (
        isinstance(n, int)
        and 0 < n <= 64
        and d in (1, 2, 4, 8, 16, 32)
        and 5 < score["bpm"] <= 480
        and 1 <= score["duration"] <= 1800
    ):
        raise ValueError("Invalid meter, tempo or duration")
    return n, 60 / score["bpm"] * 4 / d


def stamp(sec, score):
    n, beat = grid(score)
    pos = max(0, sec / beat)
    return dict(second=round(sec, 4), bar=1 + int(pos // n), beat=round(1 + pos % n, 3))


def time_at(score, bar, beat=1):
    n, d = grid(score)
    if bar < 1 or not 1 <= beat < n + 1:
        raise ValueError("Bars and beats start at 1")
    sec = ((bar - 1) * n + beat - 1) * d
    if sec >= score["duration"]:
        raise ValueError("Position after song end")
    return sec


def db(rms):
    return np.maximum(-120, 20 * np.log10(np.maximum(1.0e-8, rms)))


def level(x):
    return round(float(db(np.sqrt(np.mean(x * x)))), 2) if x.size else None


def envelope(x, n):
    return db(
        np.sqrt(np.mean(np.square(x[: len(x) // n * n].reshape(-1, 2 * n)), axis=1))
    )


def printed(score, folder):
    if folder is None:
        return []
    folder = Path(folder)
    if folder.suffix.lower() == ".rpp":
        import reaper_media

        return reaper_media.tracks(score, folder)
    files = sorted(folder.glob("*.wav"))
    if not files or len(files) != len(score["tracks"]):
        raise ValueError("Need one WAV per score track")
    plain = score.get("stem_names") == "plain"
    expected = [
        (("" if plain else f"{i:02} ") + tr["name"] + ".wav")
        for i, tr in enumerate(score["tracks"], 1)
    ]
    if set(expected) != {p.name for p in files}:
        raise ValueError("Expected a unique WAV for every instrument")
    files = [folder / name for name in expected]
    for f in files:
        if f.is_symlink():
            raise ValueError("Check stem order and names")
        meta = sf.info(f)
        if (
            meta.channels != 2
            or meta.samplerate != S
            or abs(meta.frames - round(score["duration"] * S)) > 1
        ):
            raise ValueError("Mismatch in channels, length or sample rate")
    return files


def read_mix(score, path, start=0, stop=None, include_muted=False):
    """Apply only faders recorded for an embedded, calibrated set. Normal prints stay at unity."""
    import reaper_media

    if isinstance(path, reaper_media.Placed):
        return reaper_media.read(path, start, stop, include_muted)
    x = sf.read(path, start=start, stop=stop, dtype="float32")[0]
    if not include_muted:
        for i, t in enumerate(score["tracks"], 1):
            if (
                t.get("muted")
                and path.stem
                == ("" if score.get("stem_names") == "plain" else f"{i:02} ")
                + t["name"]
            ):
                x.fill(0)
    return x


def measure(score, folder, bar, beat=1, bars=1):
    n, b = grid(score)
    start = time_at(score, bar, beat)
    if not 1 <= bars <= 8:
        raise ValueError("Choose one to eight bars")
    end = min(start + bars * n * b, score["duration"])
    if end - start > 32:
        raise ValueError("Inspect a shorter range (32 seconds maximum)")
    a = round(start * S)
    z = round(end * S)
    mix = np.zeros((z - a, 2), dtype="float32")
    rows = []
    printed_files = printed(score, folder)
    for i, tr in enumerate(score["tracks"]):
        events = tr.get("notes", [])
        hit = [q for q in events if start <= q[0] < end]
        hold = [q for q in events if q[0] < start < q[0] + q[1]]
        row = dict(
            track=i + 1, name=tr["name"], attacks=len(hit), held_at_start=len(hold)
        )
        if hit or hold:
            row["last_note_end"] = round(max(q[0] + q[1] for q in hit + hold), 3)
        if printed_files:
            x = read_mix(score, printed_files[i], a, z)
            mix[: len(x)] += x
            row.update(dbfs=level(x))
            if x.size and row["dbfs"] > -60:
                row["by_beat"] = [
                    level(x[round(j * S * b) : round((j + 1) * S * b)])
                    for j in range(min(n * bars, 32))
                    if round(j * S * b) < len(x)
                ]
        rows.append(row)
    result = dict(
        **stamp(start, score), end=round(end, 4), bpm=score["bpm"], tracks=rows
    )
    if printed_files and mix.size:
        nwin = min(len(mix), round(0.2 * S))
        meters = envelope(mix, nwin)
        result.update(
            mix_dbfs=level(mix),
            window_seconds=nwin / S,
            quietest_dbfs=round(float(meters.min()), 2),
            quietest_at=round(start + int(meters.argmin()) * nwin / S, 4),
            windows_dbfs=meters.round(2).tolist(),
        )
    return result


def audit(score, folder=None):
    if any(t.get("answer_notes") for t in score["tracks"]):
        import lead_roles

        score = lead_roles.active(score)
    n, b = grid(score)
    report = {
        "basis": "Stored score plus summed aligned printed WAVs"
        if folder
        else "Score only",
        "tracks": len(score["tracks"]),
        "bpm": score["bpm"],
    }
    gaps = []
    simultaneous = []
    hat = defaultdict(list)
    missed = []
    forbidden = []
    tails = []
    sustain_dips = []
    paths = printed(score, folder)
    total = round(score["duration"] * S)
    mix = np.zeros((total, 2), np.float32) if paths else None
    for i, tr in enumerate(score["tracks"], 1):
        validate(tr, score["duration"])
        if tr.get("muted"):
            continue
        events = tr.get("notes", [])
        byart = defaultdict(list)
        for e in sorted(events):
            k = articulation(e, tr)
            byart[k].append(e[0])
            if k in ("hat", "closedhat", "openhat", "pedhat"):
                hat[i].append(e[0])
            if any(
                e[0] < hi - 0.001 and e[0] + e[1] > lo + 0.001
                for lo, hi in spans(tr, "rests")
            ):
                forbidden.append(dict(track=i, **stamp(e[0], score)))
        for lo, hi, step, voice in spans(tr, "anchors"):
            if not 0 <= lo < hi <= score["duration"] or not 0.04 <= step <= 32:
                raise ValueError("Invalid anchor range or spacing")
            seq = np.array(byart[voice])
            for t in np.arange(lo, hi - 0.001, step):
                if not np.any(abs(seq - t) < min(0.04, 0.12 * step)):
                    missed.append(dict(track=i, kind=voice, **stamp(float(t), score)))
        chords = clusters(
            [
                e
                for e in events
                if articulation(e, tr) in GUITAR or articulation(e, tr) == "mute"
            ]
        )
        for left, right in zip(chords, chords[1:]):
            last = max(q[0] + q[1] for q in left)
            at = right[0][0]
            if any(lo < at and hi > last for lo, hi in spans(tr, "rests")):
                continue
            if min(0.20, 0.40 * b) - 0.001 <= at - last <= min(0.48, 0.98 * b):
                gaps.append(
                    dict(
                        track=i,
                        gap_ms=round(1000 * (at - last)),
                        type="rhythm" if tr.get("amp") == "crunch" else "melodic",
                        **stamp(at, score),
                    )
                )
        if paths:
            x = read_mix(score, paths[i - 1])
            mix[: min(total, len(x))] += x[:total]
            for lo, hi in spans(tr, "rests"):
                y = x[round(lo * S) : round(hi * S)]
                if y.size and abs(y).max() > 1.0e-4:
                    tails.append(
                        dict(
                            track=i,
                            peak_dbfs=round(float(db(abs(y).max())), 2),
                            **stamp(lo, score),
                        )
                    )
            if tr.get("amp") == "crunch":
                for left, right in zip(chords, chords[1:]):
                    at = right[0][0]
                    if at - left[0][0] > 4.2 * b or at - left[0][0] < b:
                        continue
                    if any(
                        lo < at and hi > left[0][0] for lo, hi in spans(tr, "rests")
                    ):
                        continue
                    if at < 0.4:
                        continue
                    head = level(x[round((at - 0.4) * S) : round((at - 0.24) * S)])
                    edge = level(x[round((at - 0.13) * S) : round((at - 0.02) * S)])
                    if (
                        head is not None
                        and edge is not None
                        and head > -45
                        and head - edge > 12
                    ):
                        sustain_dips.append(
                            dict(
                                track=i,
                                drop_db=round(head - edge, 1),
                                **stamp(at, score),
                            )
                        )
    for a, c in combinations(hat, 2):
        arr = np.array(hat[c])
        simultaneous.extend(
            dict(tracks=[a, c], **stamp(t, score))
            for t in hat[a]
            if np.any(np.abs(arr - t) < 0.018)
        )

    if paths:
        from performance import inspect

        report["guitar_joins"] = {}
        for t, f in zip(score["tracks"], paths):
            if t.get("amp") in ("lead", "glass"):
                result = inspect(t, f)
                result.pop("points")
                result["abrupt_exits"] = [e for e in result.pop("exits") if e["abrupt"]]
                report["guitar_joins"][t["name"]] = result

    def record(k, data):
        report[k] = {"count": len(data), "examples": data[:6]}

    record("paired_hat_attacks", simultaneous)
    record("rhythm_guitar_gaps", [x for x in gaps if x["type"] == "rhythm"])
    record("melody_breaths_for_review", [x for x in gaps if x["type"] == "melodic"])
    record("missing_authored_pulses", missed)
    record("events_in_authored_rests", forbidden)
    if paths:
        record("tails_in_authored_rests", tails)
        record("rhythm_level_dips", sustain_dips)
        e = envelope(mix, S // 10)
        width = 2 * max(3, min(40, round(10 * b * n))) + 1
        ref = np.minimum(
            maximum_filter1d(e, width, origin=width // 2),
            maximum_filter1d(e, width, origin=-(width // 2)),
        )
        z = uniform_filter1d(ref - e, 6)
        idx = np.flatnonzero((z == maximum_filter1d(z, 21)) & (z >= 9))
        limit = score["duration"] - max(2, n * b)
        dips = [
            dict(depth_db=round(float(z[i]), 2), **stamp(int(i) / 10, score))
            for i in idx
            if max(2, n * b) < i / 10 < limit
        ]
        record("mix_dips_for_review", sorted(dips, key=lambda w: -w["depth_db"]))
        report.update(peak=round(float(abs(mix).max()), 6), mix_dbfs=level(mix))
    report["note"] = (
        "Coincidence, drop and breathing counts are listening prompts. Respect intentional breaks. Beat checks run only on declared anchor spans."
    )
    return report


def story(score, folder, at, window=0.5):
    """Compare symmetric windows on the same timeline. Never equate RMS with emotion."""
    n, beat = grid(score)
    if not 0.1 <= window <= 8 or not window <= at <= score["duration"] - window:
        raise ValueError("Use windows of 0.1–8 s entirely inside the piece")
    paths = printed(score, folder)
    if not paths:
        raise ValueError("Need aligned audio")
    center = round(at * S)
    length = round(window * S)
    mix = np.zeros((length * 2, 2), np.float32)
    rows = []

    def pair(y):
        left = level(y[:length])
        right = level(y[length:])
        return dict(
            before_dbfs=left,
            after_dbfs=right,
            change_db=round(right - left, 2) if min(left, right) > -90 else None,
        )

    for i, (tr, f) in enumerate(zip(score["tracks"], paths), 1):
        x = read_mix(score, f, center - length, center + length)
        mix[: len(x)] += x
        hits = [
            (round(e[0], 4), articulation(e, tr))
            for e in tr.get("notes", [])
            if at - window <= e[0] < at + window
            and articulation(e, tr)
            in (
                "kick",
                "sn",
                "tomlo",
                "tommid",
                "ti",
                "rim",
                "bd",
                "cy",
                "hat",
                "closedhat",
            )
        ]
        result = pair(x)
        if max(result["before_dbfs"], result["after_dbfs"]) > -76 or hits:
            rows.append(dict(track=i, name=tr["name"], **result, hits=hits[:64]))
    cues = sorted(score.get("story", []), key=lambda c: c["at"])
    return dict(
        **stamp(at, score),
        window=window,
        beat_seconds=beat,
        active_cue=next((c for c in reversed(cues) if c["at"] <= at), None),
        next_cue=next((c for c in cues if c["at"] > at), None),
        mix=pair(mix),
        tracks=rows,
    )
