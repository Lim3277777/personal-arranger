"""Rebuild a full take from its saved gestures, never from a discarded parent."""

from reaper_media import S
import phrase_core as pc
import guitar_take as gt
import guitar_sweep as sw
import string_line as gl
import numpy as np


def print_part(s, index, *, releases=None, decay_report=None):
    import lead_arc

    selected = pc.part(s, index)
    tr = lead_arc.original(selected)
    plan = s.get("revision", {}).get("plan", {})
    if (
        plan.get("engine") not in ("guitar_take 5.11", "guitar_take 5.13")
        or s["duration"] > 600
    ):
        raise ValueError("Expected a complete 5.11 or 5.13 guitar score")
    insert = lead_arc.prepare_render(selected) if selected.get("solo_arc") else None
    if tr.get("entry"):
        import guitar_entry

        tr, insert = guitar_entry.prepare_render(tr)
    seq = [sw.Sweep(**e) for e in tr["strums"]]
    if not seq or any(e.track != index for e in seq):
        raise ValueError("Missing or mismatched string assignment")
    a, b = pc.span(s, *plan["solo"], 120)
    dur = s["duration"]
    mode = tr["instrument"]
    if mode == "lead":
        lines = [gl.Line(**e) for e in tr["string_lines"]]
        if releases is None:
            releases = tr["release_cents"]
        audio = gt.solo(
            lines,
            dur,
            plan["drive"],
            plan["cabinet"],
            plan["echo"],
            plan["playing"],
            plan["pick_decay"],
            release_cents=releases,
            follow_dry=plan.get("follow_dry", False),
            verify_decay=plan.get("verify_decay", False),
            decay_report=decay_report,
            join_model=plan.get("join_model", False),
            linked=selected.get("linked_frets", False),
        )
        offset, pan = 0.5, -0.065
        active = [e for e in lines if a <= S * e.at < b]
        for stroke in seq:
            if any(
                stroke.at < l.at + sum(gl.duration(st) for st in l.strokes)
                and l.at < stroke.at + stroke.hold
                for l in lines
            ):
                raise ValueError("Lead hand busy during sweep")
    else:
        offset, pan = {"power": (-1, -0.60), "double": (-2, 0.63), "clean": (0, 0.26)}[
            mode
        ]
        part = dict(tr, notes=[n for n in tr["notes"] if not a <= round(n[0] * S) < b])
        audio = (
            gt.backing(part, dur, plan["support_db"])
            if part["notes"]
            else np.zeros((round(dur * S), 2), "f")
        )
        active = []

    def voice(n):
        return sw.track(gt, seq, a / S, n, mode, plan["strum_db"] + offset, pan, active)

    # Preserve original window gain, but render through the room tail.
    n = b - a
    ext = min(len(audio) - b, 2 * S)
    y = voice(n + ext)
    if ext:
        ref = voice(n)
        sl = slice(5000, n - 12000) if n > 24000 else slice(n // 10, 9 * n // 10)
        scale = np.sum(ref[sl] * y[sl], dtype=np.float64) / max(
            1.0e-10, np.sum(y[sl] ** 2, dtype=np.float64)
        )
        if not 0.25 < scale < 4:
            raise ValueError("Invalid sweep gain")
        y *= scale
        # The longer render must not change the final fretting gesture.
        edge = round(0.014 * S)
        if mode == "clean" or mode == "lead":
            y[: n - edge] = ref[:-edge]
        else:
            y[:n] = ref
            y[n - edge : n] *= np.cos(np.linspace(0, np.pi / 2, edge))[:, None] ** 2
            y[n:] = 0
    edge = round(0.014 * S)
    y[:edge] *= np.sin(np.linspace(0, np.pi / 2, edge))[:, None] ** 2
    y[-edge:] *= np.cos(np.linspace(0, np.pi / 2, edge))[:, None] ** 2
    if plan.get("join_model") and mode in ("lead", "clean"):
        import guitar_join

        context = [lead_arc.original(t) for t in s["tracks"]]
        support = [
            sw.Sweep(**e)
            for u in context
            if not u.get("muted")
            for e in u.get("strums", [])
            if e.get("track") != index
        ]
        lead = [
            gl.Line(**e)
            for u in context
            if not u.get("muted")
            for e in u.get("string_lines", [])
        ]
        guitar_join.sweep_mix(y, seq, a / S, lead, support, mode)
    audio[a : b + ext] += y
    if tr.get("printed_rides"):
        curve = np.asarray(tr["printed_rides"], dtype=float)
        if (
            curve.ndim != 2
            or curve.shape[1] != 2
            or not 2 <= len(curve) <= 128
            or not np.isfinite(curve).all()
            or np.any(np.diff(curve[:, 0]) <= 0)
            or curve[0, 0] < 0
            or curve[-1, 0] > dur
            or abs(curve[:, 1]).max() > 12
            or curve[0, 1]
            or curve[-1, 1]
        ):
            raise ValueError(
                "Expected ordered dB moves within the take, starting and ending at unity"
            )
        lo, hi = round(curve[0, 0] * S), round(curve[-1, 0] * S)
        db = np.interp(np.arange(lo, hi) / S, *curve.T)
        audio[lo:hi] *= (10 ** (db / 20))[:, None]
    if tr.get("performance_colour"):
        import guitar_phrases

        audio = guitar_phrases.process(audio, tr, tr["performance_colour"])
    if tr.get("ensemble_db"):
        from ensemble_session import attenuate

        attenuate(audio, tr["ensemble_db"])
    if tr.get("join_db"):
        from ensemble_session import attenuate

        attenuate(audio, tr["join_db"])
    if insert is not None:
        left, right, response = insert
        audio[left:right] = response
    return audio


def compare(s, files, tracks, start, end, context, order):
    import ear, reaper_media

    a, b = pc.span(s, start, end, 12)
    if len(tracks) != 1 or pc.part(s, tracks[0])["instrument"] != "lead":
        raise ValueError("Choose one saved lead part for the phrase release comparison")
    i = tracks[0]
    if files[i - 1].muted:
        raise ValueError("Select an active lead")
    orig = reaper_media.read(files[i - 1], a, b)
    check = print_part(s, i)[a:b]
    if np.max(abs(orig - check)) > 2.0e-5:
        raise ValueError("Current stem differs from the saved performance")
    reference = print_part(s, i, releases=[None] * len(pc.part(s, i)["string_lines"]))[
        a:b
    ]
    if np.max(abs(reference - check)) < 1.0e-5:
        raise ValueError("Choose an audible release")
    x = pc.mix(files, a, b) if context else orig
    return ear.pair(x, x + (reference - check), order)[0]
