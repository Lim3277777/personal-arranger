"""Shape related attacks while keeping the played beat, instrument and sample layers."""

from pathlib import Path
from tempfile import TemporaryDirectory
from bisect import bisect_left
import hashlib
import json
import re


def _clusters(notes, gap):
    batch = []
    for n in notes:
        if batch and n[0] - batch[-1][0] > gap:
            yield batch
            batch = []
        batch.append(n)
    if batch:
        yield batch


def _touch(n, velocity, minimum=1, length=None):
    n[3] = min(127, max(minimum, round(velocity)))
    if length is not None:
        n[1] = min(n[1], round(length, 6))


def _harp(notes):
    # Damp the prior string before re-plucking. Avoid masking when sweeps cross.
    for run in _clusters(notes, 0.21):
        if len(run) < 4:
            continue
        strings = {}
        strongest = max(n[3] for n in run)
        for i, n in enumerate(run):
            last = strings.get(n[2])
            strings[n[2]] = n
            if last is not None and 0.05 < n[0] - last[0] < last[1]:
                _touch(last, last[3], length=n[0] - last[0] - 0.014)
            if i in (0, len(run) - 1):
                continue
            close = min(n[0] - run[i - 1][0], run[i + 1][0] - n[0]) < 0.055
            step = abs(n[2] - run[i - 1][2]) <= 2
            if close and n[3] < strongest:
                _touch(n, n[3] * (0.82 if last else 0.90), length=0.62)
            elif step and n[3] < strongest:
                _touch(n, n[3] * 0.95, length=0.92)


def _timpani(notes):
    # Alternate mallets within short rolls, taper the ring before a pitch change.
    for run in _clusters(notes, 0.18):
        if len(run) < 4:
            continue
        target = run[-1]
        for i, n in enumerate(run[:-1]):
            if n[1] > 0.42 or n[2] != run[0][2]:
                continue
            length = None
            if target[2] != n[2] and target[1] > 0.5:
                length = max(0.12, 0.48 * (target[0] - n[0]))
            _touch(n, n[3] * (0.93 if i % 2 else 1.0), length=length)


def _bells(notes):
    # Let the response settle under the head of a repeated motif. Ring is fixed
    # by the sampled bell, so note length does not shape the printed sustain.
    for run in _clusters(notes, 2.3):
        if len(run) < 6:
            continue
        for i, n in enumerate(run[1:], 1):
            dt = n[0] - run[i - 1][0]
            if not 0.16 < dt < 2.3 or n[3] > 90:
                continue
            if abs(n[2] - run[i - 1][2]) <= 2:
                _touch(n, n[3] * 0.94)
            elif i == len(run) - 1 or n[3] > run[i - 1][3] + 7:
                _touch(n, n[3] * 0.92)


def _drums(score, notes):
    # Keep sampled layers and groove, accents and backbeats. Treat a quiet
    # pickup, a ghost against a kick and a coincident hat as separate gestures.
    backbeats = sorted(
        n[0]
        for tr in score["tracks"]
        if (tr.get("flow") or {}).get("live_kit")
        for n in tr.get("notes", [])
        if len(n) > 4 and n[4] == "sn" and n[3] >= 68
    )
    for kind in ("kick", "sn", "hat", "closedhat"):
        group = [n for n in notes if n[4] == kind]
        for i, n in enumerate(group):
            t, _, _, v = n[:4]
            after = group[i + 1] if i + 1 < len(group) else None
            before = group[i - 1] if i else None
            if kind == "kick":
                if after and 0.07 < after[0] - t < 0.54 and v < min(78, after[3] - 10):
                    _touch(n, v * 0.94, 64 if v >= 64 else 1)
            elif kind == "sn":
                if v < 38 and after and after[0] - t < 0.55 and after[3] >= 68:
                    _touch(n, v * 0.90)
                elif 68 < v < 90 and before and before[3] < 38 and t - before[0] < 0.35:
                    _touch(n, v - 1, 68)
            elif v < 63:
                idx = bisect_left(backbeats, t - 0.027)
                on_snare = idx < len(backbeats) and backbeats[idx] <= t + 0.027
                if on_snare:
                    _touch(n, v * 0.92, 54 if v >= 54 else 1)
                elif (
                    before
                    and after
                    and max(t - before[0], after[0] - t) < 0.31
                    and v < min(before[3], after[3])
                ):
                    _touch(
                        n,
                        v * (0.91 if after[3] > before[3] else 0.96),
                        54 if v >= 54 else 1,
                    )


def apply(score, track):
    """Shape one 1-based track, once per source note sequence."""
    if not 1 <= track <= len(score["tracks"]):
        raise ValueError("Invalid track number")
    tr = score["tracks"][track - 1]
    inst = tr.get("instrument")
    kit = (tr.get("flow") or {}).get("live_kit")
    handlers = {"hp": _harp, "ti": _timpani, "gl": _bells}
    raw = tr.get("notes") or []

    def digest():
        return hashlib.sha256(
            json.dumps(raw, separators=(",", ":")).encode()
        ).hexdigest()[:20]

    result = dict(track=track, instrument=inst, changed=0)
    if not raw or not (kit or inst in handlers) or tr.get("attack_phrases") == digest():
        return result
    notes = sorted(
        (
            n
            for n in raw
            if len(n) >= 4 and ((len(n) > 4) if kit else (len(n) == 4 or n[4] == inst))
        ),
        key=lambda n: n[0],
    )
    old = [(n[1], n[3]) for n in notes]
    if kit:
        _drums(score, notes)
    else:
        handlers[inst](notes)
    result["changed"] = sum(a != (n[1], n[3]) for a, n in zip(old, notes))
    if result["changed"]:
        tr["attack_phrases"] = digest()
    return result


def remove_pt(score, track, production_rpp):
    """Subtract only the editable REAPER volume ride on a throwaway render copy."""
    import numpy as np

    tr = score["tracks"][track - 1]
    section = Path(production_rpp).read_text().split("  <TRACK ")[track]
    env = re.search(r"<VOLENV2?\s*\n(.*?)\n\s*>", section, re.S)
    if not env or not tr.get("ride_db"):
        return 0
    pts = re.findall(r"^\s*PT (\S+) (\S+) 0(?:\s|$)", env.group(1), re.M)
    if not pts:
        return 0
    times, levels = np.asarray(pts, dtype=float).T
    if np.min(levels) <= 0 or np.any(np.diff(times) < 0):
        raise ValueError("Invalid volume envelope")
    orig = np.asarray(tr["ride_db"], dtype=float)
    orig[:, 1] -= np.interp(orig[:, 0], times, 20 * np.log10(levels))
    if np.max(abs(orig[:, 1])) < 1e-5:
        tr.pop("ride_db")
    else:
        tr["ride_db"] = orig.tolist()
    return len(pts)


def render_kit(path, score, tmp):
    """Return unscaled, linked kit audio keyed by 1-based track, no persistent files."""
    import numpy as np
    import soundfile as sf
    import ensemble, studio

    ids = [
        i
        for i, tr in enumerate(score["tracks"], 1)
        if (tr.get("flow") or {}).get("live_kit")
    ]
    if not ids:
        return {}
    rows = [dict(file=f"{i}.wav") for i in range(1, len(score["tracks"]) + 1)]
    Path(tmp).mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=tmp) as work:
        root = Path(work)
        for j in ids:
            audio = studio.render_part(
                Path(path), score, j - 1, stems=Path(path).parent
            )
            sf.write(root / rows[j - 1]["file"], audio, ensemble.S, "FLOAT")
        mix = np.zeros_like(audio)
        del audio
        ensemble.drum_bus(root, rows, score, mix)
        del mix
        return {j: sf.read(root / rows[j - 1]["file"], dtype="float32")[0] for j in ids}
