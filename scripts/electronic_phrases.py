"""Score-aware articulation for pitched electronics. Never retune the singer."""

import math
import numpy as np
import ondes
import phrase_core as pc


def role(t):
    kind = t.get("instrument")
    if t.get("partial_voice"):
        return None
    design = t.get("voice_design", {}).get("tone")
    if design == "vocoder":
        return "carrier"
    if design == "drift":
        return "drift"
    if design == "bell":
        return "bell"
    if design == "analog":
        lengths = [n[1] for n in t["notes"]]
        return (
            "analog_pad"
            if np.median(lengths) > 1.45
            else "analog_line"
            if len(lengths) < 12
            else "analog_pulse"
        )
    if kind == "ondes":
        return (
            "resonant"
            if t.get("resonances")
            else "reed"
            if any(m["colour"] == "reed" for m in t.get("synth_touch", []))
            else "air"
        )
    return {"pad": "bed", "rise": "swell", "low": "bass", "arp": "pulse"}.get(kind)


def shade(n, ratio):
    n[3] = min(127, max(1, round(n[3] * ratio)))


def apply(score, track):
    tr = pc.part(score, track)
    k = role(tr)
    if not k or not tr.get("notes") or tr.get("audio") or tr.get("muted"):
        raise ValueError("Choose an active supported electronic voice")
    if tr.get("electronic_phrasing"):
        return dict(role=k, already_applied=True)
    ns = sorted(tr["notes"])
    old = [n[:] for n in ns]
    beat = 60 / score["bpm"]
    if k == "bass":
        # Protect articulation at repeated pitches. Only join isolated long tones
        # that would die just before a new beat; never touch intentional silent bars.
        kicks = [
            n[0]
            for q in score["tracks"]
            if q.get("instrument") == "kick" and not q.get("muted")
            for n in q.get("notes", [])
            if n[2] in (35, 36)
        ]
        for i, (n, r) in enumerate(zip(ns, ns[1:])):
            a, d, p, v = n[:4]
            gap = r[0] - a - d
            if d > 2.6 * beat and 0.064 < gap < min(0.15, 0.31 * beat):
                n[1] = round(r[0] - a + (0.017 if p != r[2] else -0.006), 6)
            if any(abs(a - t) < 0.046 for t in kicks) and v > 72 and p <= 36:
                shade(n, 0.955)
    if k in ("bed", "pulse"):
        pads = [n for n in ns if (n[4] if len(n) > 4 else tr["instrument"]) == "pad"]
        pulses = [n for n in ns if (n[4] if len(n) > 4 else tr["instrument"]) == "arp"]
        # Distinguish deliberate pulses from the slow pad on a shared channel.
        for n in pulses:
            phase = n[0] / beat
            if abs(phase - round(phase)) > 0.18:
                shade(n, 0.925 if n[2] > 63 else 0.965)
        for n in pads:
            if n[2] < 50 and n[1] > beat:
                shade(n, 0.955)
    if k == "swell":
        # End of a rise / front of a fall. Pull back only where a new section starts.
        marks = [m[1] for m in score.get("markers", [])]
        for n in ns:
            is_up = (n[4] if len(n) > 4 else tr["instrument"]) == "rise"
            focus = n[0] + n[1] if is_up else n[0]
            if any(abs(a - focus) < 1.5 * beat and a > 0 for a in marks):
                shade(n, 0.88 if is_up else 0.92)
    if k in ("reed", "air", "resonant"):
        for group in ondes.phrases(tr):
            if len(group) < 2:
                continue
            for i, n in enumerate(group):
                if k == "reed":
                    # Short turns do not get a fresh tongued accent.
                    shade(
                        n,
                        0.92
                        if n[1] < 0.62 * beat
                        else 0.97
                        if i == len(group) - 1
                        else 1,
                    )
                elif k == "air":
                    # Give a lengthened arrival more weight than the approach.
                    if n[1] < 0.66 * beat:
                        shade(n, 0.92)
                    elif i == 0 and n[1] > 1.5 * beat:
                        shade(n, 1.025)
                elif i > 0 and n[1] < beat:
                    shade(n, 0.94)
        ondes.controls(tr)
    if k == "bell":
        # Soften upper metallic contacts when the previous bell is still ringing.
        for i, n in enumerate(ns):
            overlap = sum(1 for m in ns[:i] if m[0] + m[1] > n[0])
            shade(n, 1 - min(0.19, 0.055 * overlap + max(0, n[2] - 76) * 0.009))
    if k == "analog_line":
        for n, r in zip(ns, ns[1:]):
            gap = r[0] - sum(n[:2])
            if -0.04 <= gap < 0.06 and n[2] != r[2]:
                n[1] = round(r[0] - n[0] + min(0.096, 0.22 * r[1]), 6)
                shade(r, 0.96)
    if k == "analog_pulse":
        for n, r in zip(ns, ns[1:]):
            # Pair a short pickup and its answer, without a periodic tremolo.
            if r[0] - n[0] < beat and r[2] != n[2]:
                shade(n, 0.94)
                if n[0] + n[1] < r[0] + 0.075:
                    n[1] = round(r[0] - n[0] + 0.075, 6)
    if k == "analog_pad":
        # Common tones were already tied. Avoid rearticulating the entire chord
        # through a periodic low-pass cut on every interior beat.
        for lane in tr.get("tone_moves", []):
            for pt in lane["points"]:
                if pt[1] < -0.35 and any(
                    n[0] + 0.18 < pt[0] < sum(n[:2]) - 0.15 for n in ns
                ):
                    pt[1] *= 0.77
                    pt[2] *= 0.82
    if k == "drift":
        for n in ns:
            # Keep slow-moving inner voices out of the bass register's crest.
            if n[1] > 4 * beat and n[2] < 57:
                shade(n, 0.935)
    if k == "carrier":
        raise ValueError("Use carrier_curve on the existing aligned print")
    if any(
        n[1] <= 0
        or sum(n[:2]) > score["duration"] + 0.001
        or not math.isfinite(n[0] + n[1])
        for n in ns
    ):
        raise ValueError("Electronic gesture outside project")
    tr["electronic_phrasing"] = k
    return dict(role=k, changed=sum(a != b for a, b in zip(old, ns)))


def carrier_curve(score, track):
    """Keep the historical modulator print; its alignment may differ from today's dry take."""
    t = pc.part(score, track)
    v = t["voice_design"]
    src = pc.part(score, v["source"])
    a = min(n[0] for n in t["notes"])
    b = max(sum(n[:2]) for n in t["notes"])
    d = b - a
    if not src.get("audio"):
        nodes = [(0, 0), (0.15, -0.85), (0.43, -1.45), (0.87, -0.5), (1, 0)]
    elif v.get("lookahead", 0) > 0:
        shift = min(0.90, max(0.35, v["lookahead"] / d))
        nodes = [(0, 0), (0.14, -0.65), (shift * 0.8, -0.9), (shift, -2.25), (1, 0)]
    else:
        nodes = [(0, 0), (0.07, -2.1), (0.35, -1.5), (0.78, -0.7), (1, 0)]
    return [[round(a + d * u, 6), g] for u, g in nodes]
