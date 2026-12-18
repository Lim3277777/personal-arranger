"""Duration-sensitive spiccato tails and brass breath groups.

The original player is still used for legacy scores and long tremolos.
Design background: KTH QPSR 1997 38(2-3), pp. 47-52 and Dannenberg &
Derenyi, Trumpet Envelopes (1998). Times and levels are rendering choices.
"""

import math
import numpy as np


def short_bow(fx, p, d, v, k="cs"):
    """Let the recorded bow bounce and resonance survive after bow contact."""
    if k not in ("cs", "vs") or not 0.025 <= d:
        raise ValueError("Expected a short bow")
    # Keep sample selection and RNG consumption identical to fx.sample.
    base, path = min(fx.bank[k], key=lambda a: abs(a[0] - p) + fx.rng.uniform(0, 0.4))
    grain = fx.resamp(path, p, base)
    low = k == "cs"
    touch = min(1.0, max(0.0, (v - 30) / 70))
    decay = (0.199 if low else 0.172) + 0.030 * (1 - touch)
    end = min(0.735 if low else 0.655, d + decay)
    grain = grain[: round(fx.s * end)]
    t = np.arange(len(grain), dtype="f") / fx.s
    attack = 0.007 + 0.012 * (1 - touch)
    release = min(0.57 * t[-1], decay + 0.035)
    env = fx.gate(t, attack, release)
    # Round off the click on weak returns, leaving the pitch transient in place.
    env *= 1 - 0.19 * (1 - touch) * np.exp(-t / 0.072)
    return grain * env[:, None], 0.005


def _bows(tr, beat):
    changes = 0
    for kind, rest in (("cs", 0.44), ("vs", 0.42)):
        ns = [
            n for n in tr["notes"] if (n[4] if len(n) > 4 else tr["instrument"]) == kind
        ]
        for i, n in enumerate(ns):
            a, d, p, v = n[:4]
            if d > 0.48:
                continue
            prev = ns[i - 1] if i else None
            after = ns[i + 1] if i + 1 < len(ns) else None
            space = after[0] - a if after else math.inf
            strong = abs(a / beat - round(a / beat / 2) * 2) < 0.045
            arrival = prev is None or a - prev[0] > 1.7 * beat
            upward = after is not None and after[2] > p
            speed = space / beat
            # Half-beat punctuation stays detached. Longer gaps are deliberate.
            if speed > 1.65:
                length = min(d, rest - (0.225 if kind == "cs" else 0.201))
            elif speed < 0.72:
                length = min(d, space * 0.83)
            else:
                target = (0.86 if strong else 0.735) if kind == "cs" else 0.64
                target += 0.04 if upward else -0.018
                length = min(0.48, space * 0.89, max(d, beat * target))
            if length >= 0.06:
                n[1] = round(length, 6)
            weight = 1 if arrival else 0.982 if strong else 0.934
            if speed > 1.65:
                weight *= 0.951
            if prev and not arrival and prev[2] > p and not strong:
                weight *= 0.969
            n[3] = max(1, round(v * weight))
            changes += int(n[1] != d or n[3] != v)
    tr["phrase_bows"] = True
    return changes


def _brass(tr, beat):
    ns = tr["notes"]
    if any(n[0] + n[1] > m[0] + 1e-6 for n, m in zip(ns, ns[1:])):
        raise ValueError("Breath groups require one non-overlapping brass voice")
    # Preserve rests and section ends. A large jump can take an extra breath.
    cc = {}
    joins = 0
    age = 0.0
    for i, n in enumerate(ns):
        a, d, p, v = n[:4]
        prev = ns[i - 1] if i else None
        nxt = ns[i + 1] if i + 1 < len(ns) else None
        space = nxt[0] - a if nxt else math.inf
        gap = space - d
        link = (
            gap <= min(0.43, 0.84 * beat)
            and d > 0.38
            and space <= 4.2 * beat
            and age + d < 6.3
            and abs(nxt[2] - p) <= 7
        )
        if link:
            # Connect by shifting the release. Never stack two tongued attacks.
            d = round(
                max(d, space - min(0.137, beat * (0.142 + 0.019 * abs(nxt[2] - p)))), 6
            )
            n[1] = d
            joins += 1
        coming = prev is not None and a - prev[0] - prev[1] < 0.15
        rise = (nxt[2] - p) if link else 0
        slope = np.clip(rise / 5, -1, 1)
        apex = 0.49 + 0.13 * slope if link else 0.414
        energy = min(1.0, max(0.0, (v - 45) / 60))
        emphasis = 104 + 6 * energy + (2 if coming else 0)
        if coming:
            n[3] = max(1, round(v * 0.954))
        profile = (
            (0, 94 if coming else 81),
            (0.43 * apex, 98 if coming else 93),
            (apex, emphasis),
            (0.68 + 0.3 * apex, 101 + 3 * slope if link else 95),
            (1, 94 + 3 * slope if link else 71),
        )
        for u, y in profile:
            cc[round(a + d * u, 6)] = int(round(y))
        age = age + space if link else 0.0
    tr["cc"] = sorted(
        [e for e in tr.get("cc", []) if e[1] != 11]
        + [[a, 11, v] for a, v in cc.items()]
    )
    tr["breath_cc"] = True
    tr["phrase_brass"] = True
    return joins


def apply(score, strings=5, brass=20):
    """Apply once to prepared cs/vs and tb parts by 1-based track index."""
    tracks = score["tracks"]
    if not all(
        i is None or (type(i) is int and 1 <= i <= len(tracks))
        for i in (strings, brass)
    ):
        raise ValueError("Choose valid string and brass tracks")
    st = tracks[strings - 1] if strings is not None else None
    br = tracks[brass - 1] if brass is not None else None
    if (st is not None and st.get("instrument") not in ("cs", "vs")) or (
        br is not None and br.get("instrument") != "tb"
    ):
        raise ValueError("Expected staccato strings and trombone")
    beat = 60 / float(score["bpm"])
    joins = 0 if br is None or br.get("phrase_brass") else _brass(br, beat)
    changed = 0 if st is None or st.get("phrase_bows") else _bows(st, beat)
    return dict(bows_changed=changed, brass_links=joins)
