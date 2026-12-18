"""Revision-bound listening decisions. No audio or private logs stored here."""

from pathlib import Path
from collections import Counter
import hashlib
import itertools
import math

ROUNDS = ("timing", "arrangement", "balance", "full_playback", "host")


def fingerprint(folder):
    """Include rendered media and production assets, ignore transient peak caches."""
    folder = Path(folder)
    if folder.is_symlink() or not folder.is_dir():
        raise ValueError("Expected a project folder")
    h = hashlib.sha256()
    for p in sorted(folder.rglob("*")):
        if p.is_symlink():
            raise ValueError("Unexpected link in project")
        if p.suffix.lower() not in {
            ".json",
            ".rpp",
            ".mid",
            ".m4a",
            ".jsfx",
            ".wav",
            ".flac",
        }:
            continue
        h.update(p.relative_to(folder).as_posix().encode() + b"\0")
        with p.open("rb") as f:
            h.update(hashlib.file_digest(f, "sha256").digest())
    return h.hexdigest()


def repetition(score, spans):
    """Identify repeated event sequences, including copies shifted by one key."""
    if len(spans) > 12 or any(not 0 <= a < b <= score["duration"] for a, b in spans):
        raise ValueError("Check review windows")
    import studio

    entries = []
    for (a, b), (c, d) in itertools.combinations(spans, 2):
        if abs((b - a) - (d - c)) > 0.05:
            continue
        copies = []
        rhythm = []
        for i, tr in enumerate(score["tracks"], 1):
            if tr.get("muted") or not tr.get("notes"):
                continue

            def seq(start, stop):
                return sorted(
                    (t - start, p)
                    for t, _, p, *_ in tr["notes"]
                    if start - 0.001 <= t < stop - 0.001
                )

            x = seq(a, b)
            y = seq(c, d)
            if len(x) < 4 or len(x) != len(y):
                continue
            steps = {p - q for (t, p), (u, q) in zip(x, y)}
            if len(steps) == 1 and all(
                abs(t - u) < 0.025 for (t, p), (u, q) in zip(x, y)
            ):
                (
                    rhythm if studio.GM.get(tr.get("instrument")) == -1 else copies
                ).append(i)
        entries.append(dict(starts=[a, c], pitched=copies, percussion=rhythm))
    motifs = []
    for i, tr in enumerate(score["tracks"], 1):
        if tr.get("muted") or studio.GM.get(tr.get("instrument")) in (-1, None):
            continue
        rows = sorted(tr.get("notes", []))
        if len(rows) < 12 or any(y[0] - x[0] < 0.035 for x, y in zip(rows, rows[1:])):
            continue
        phrases = Counter(
            tuple(e[2] for e in rows[j : j + 6]) for j in range(len(rows) - 5)
        )
        item = next(
            ((k, n) for k, n in phrases.most_common() if len(set(k)) >= 3), None
        )
        if item and item[1] >= 3:
            k, n = item
            motifs.append(
                dict(
                    track=i,
                    count=n,
                    pitches=list(k),
                    times=[
                        row[0]
                        for j, row in enumerate(rows)
                        if tuple(e[2] for e in rows[j : j + 6]) == k
                    ][:20],
                )
            )
    return dict(
        pairs=entries,
        recurrences=motifs,
        limits="Review cues only. Audio-only parts, dynamics and tone require listening.",
    )


def source_check(score):
    policy = score.get("source_policy")
    if policy == "authorized_backing" and str(score.get("source_note") or "").strip():
        return []
    if policy != "voice_only":
        return ["Declare voice_only or document authorized_backing"]
    audio = {
        "isolated_vocal",
        "vocal_fx",
        "local_clap",
        "cc0_percussion",
        "generated_noise",
        "original_recording",
        "licensed_sample",
    }
    problems = []
    for j, t in enumerate(score["tracks"], 1):
        origin = t.get("origin")
        if t.get("audio"):
            ok = origin in audio and not t.get("notes")
            if origin in ("original_recording", "licensed_sample"):
                ok = ok and bool(str(t.get("source_note") or "").strip())
        else:
            ok = origin == "new_score" and t.get("instrument") and t.get("notes")
        if not ok:
            problems.append(f"Track {j}: verify source")
    return problems


def decide(revision, duration, rounds, issues, score=None):
    """The caller supplies listening evidence. An open issue always blocks handoff."""
    reasons = source_check(score) if score is not None else []
    required = ROUNDS
    if score is not None and score.get("source_policy") == "voice_only":
        required += ("sources", "instrumental")
    passed = set()

    def described(x):
        return isinstance(x, str) and bool(x.strip())

    def valid(row):
        a, b = row.get("start"), row.get("end")
        return (
            all(type(v) in (int, float) and math.isfinite(v) for v in (a, b))
            and 0 <= a < b <= duration + 0.001
        )

    for item in issues:
        if not (
            valid(item)
            and all(described(item.get(k)) for k in ("problem", "change", "recheck"))
            and item.get("resolved") is True
            and item.get("revision") == revision
        ):
            reasons.append(
                "Reopen: " + str(item.get("problem", "missing review detail"))
            )
    for item in rounds:
        name = item.get("stage")
        if item.get("revision") != revision:
            continue
        if item.get("pass") is not True:
            reasons.append("Failed pass: " + str(name))
            continue
        if not (valid(item) and described(item.get("heard"))):
            continue
        if name in ("full_playback", "instrumental") and (
            item["start"] != 0 or item["end"] < duration - 0.001
        ):
            continue
        passed.add(name)
    reasons.extend("Missing: " + name for name in required if name not in passed)
    return dict(
        revision=revision,
        ready=not reasons,
        blockers=reasons,
        scope="Listening records are supplied by the reviewer. No automatic certification of musical quality.",
    )


def review(path, s, rounds, issues, spans=None):
    import mix_session as ms, mixdesk as md

    d = path.parent
    project = path.with_name(d.name + ".RPP")
    session = ms.prepare(
        path, s, project, md.MixPlan.model_validate(s["mixdesk"]["plan"]), verify=True
    )
    midi, events = ms.ss.sequence(s)
    if (
        not midi
        or not events
        or not session["files"]
        or (d / (d.name + ".mid")).read_bytes() != midi
        or any(ms.ss.extract(d / "制作/制作.RPP", s, j) != v for j, v in events.items())
    ):
        raise ValueError("Mismatch in MIDI or missing stems")
    p = d / (d.name + ".m4a")
    if not p.is_file() or p.is_symlink():
        raise ValueError("Missing listening copy")
    status = decide(fingerprint(d), s["duration"], rounds, issues, s)
    status["arrangement"] = repetition(
        s, s.get("choruses", []) if spans is None else spans
    )
    return status
