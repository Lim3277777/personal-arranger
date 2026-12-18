"""Offline protection of a sustained pick after the amplifier and cabinet."""

import numpy as np
from scipy.interpolate import PchipInterpolator
from resonance import MEASURE

_TIMES = MEASURE[1:]
_CENTER = _TIMES - _TIMES.mean()


def levels(x, rate):
    h = round(0.032 * rate)
    if x.ndim != 1 or len(x) < round(0.7 * rate) + h:
        raise ValueError("Need at least 732 ms of mono sustain")
    return np.array(
        [
            10 * np.log10(1.0e-16 + np.mean(x[k - h : k + h].astype(float) ** 2))
            for k in np.rint(_TIMES * rate).astype(int)
        ]
    )


def fit(db):
    loss = -float(_CENTER @ db / (_CENTER @ _CENTER))
    spread = db - np.mean(db)
    r2 = float(loss**2 * (_CENTER @ _CENTER) / max(1e-12, spread @ spread))
    valid = bool(loss * (_TIMES[-1] - _TIMES[0]) >= 2.0 and r2 >= 0.9)
    return dict(db_s=loss, r2=r2, valid=valid)


def measure(dry, wet):
    ref, printed = fit(dry), fit(wet)
    delta = wet - dry
    delta -= delta[0]
    ratio = ref["db_s"] / printed["db_s"] if ref["valid"] and printed["valid"] else None
    return dict(
        reference=ref,
        processed=printed,
        tau_ratio=ratio,
        inside=None if ratio is None else 0.75 <= ratio <= 1.4,
        contour_error_db=float(np.max(np.abs(delta))),
    )


def protect(dry, wet, rate):
    """Measure actual samples. Never reclassify an unsupported reference as a pass."""
    ref = levels(dry, rate)
    raw = levels(wet, rate)
    initial = measure(ref, raw)
    if not np.isfinite(np.r_[ref, raw]).all():
        raise ValueError("Nonfinite audio")

    def result(state, audio, after):
        return audio, dict(state=state, before=initial, after=after)

    if not initial["reference"]["valid"]:
        return result("non_exponential", wet, initial)
    if initial["inside"] and initial["contour_error_db"] <= 1.5:
        return result("unchanged", wet, initial)
    # No attempt to manufacture new audio from missing or gated data.
    if min(raw) < -105 or min(ref) < -105:
        return result("low_signal", wet, initial)
    t = np.minimum(0.7, np.arange(len(wet)) / rate)
    dy = np.zeros(4)
    now = raw
    for step in range(8):
        # Compare relative decay, independent of the amplifier's overall gain.
        error = ref - now
        dy += error - error[0]
        # Prefer an anchored attack. At low drive the wet sustain sometimes
        # falls too fast to restore under the +6 dB ceiling. Only then
        # share correction with the earlier body, keeping the pick intact.
        if step >= 4:
            dy -= min(max(0.0, float(dy.max()) - 6.0), max(0.0, 6.0 + dy[0]))
        dy = np.clip(dy, -18.0, 6.0)
        curve = PchipInterpolator(np.r_[0.0, 0.080, _TIMES], np.r_[0.0, 0.0, dy])(t)
        candidate = wet * 10.0 ** (curve / 20)
        now = levels(candidate, rate)
        after = measure(ref, now)
        if after["inside"] and (
            after["contour_error_db"] <= 0.45
            or (step == 3 and after["contour_error_db"] < initial["contour_error_db"])
        ):
            return result("adjusted", candidate, after)
    if after["inside"] and after["contour_error_db"] < initial["contour_error_db"]:
        return result("adjusted", candidate, after)
    return result("review", wet, initial)


def verify_line(raw, processed, line, slots, rate, report):
    """Protect isolated long picks. Leave legato, mutes and intended bends alone."""
    result = processed.copy()
    for j, stroke in enumerate(line.strokes):
        begin = round(slots[j] * rate)
        finish = round(slots[j + 1] * rate)
        info = dict(at=round(float(line.at + slots[j]), 4), string=stroke.string)
        if (
            len(stroke.tones) != 1
            or stroke.tones[0].move != "pick"
            or finish - begin < round(0.84 * rate)
        ):
            info.update(state="short_or_gesture")
        else:
            last = j == len(line.strokes) - 1
            end = len(processed) if last else finish
            clip = processed[begin:end]
            adjusted, detail = protect(raw[begin:finish], clip, rate)
            if detail["state"] == "adjusted":
                # Reopen in the release before the next stroke, not at its attack.
                if not last:
                    n = min(round(0.085 * rate), len(clip) - round(0.734 * rate))
                    blend = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, n))
                    adjusted[-n:] += blend * (clip[-n:] - adjusted[-n:])
                result[begin:end] = adjusted
            info.update(detail)
        if report is not None:
            report.append(info)
    return result


def summary(records):
    valid = [x for x in records if "before" in x and x["before"]["reference"]["valid"]]
    return dict(
        stage="主奏箱体后、混响前。仅对照干声整体衰减，不能判定听觉等效。",
        examined=len(records),
        eligible=len(valid),
        before=sum(bool(x["before"]["inside"]) for x in valid),
        after=sum(bool(x["after"]["inside"]) for x in valid),
        adjusted=sum(x["state"] == "adjusted" for x in valid),
        non_exponential=sum(x["state"] == "non_exponential" for x in records),
        short_or_gesture=sum(x["state"] == "short_or_gesture" for x in records),
        review_at=[x["at"] for x in valid if not x["after"]["inside"]],
    )
