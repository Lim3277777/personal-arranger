"""Energy-envelope models, not audio waveform or performance generators."""

import numpy as np


MEASURE = np.array([0.070, 0.166, 0.300, 0.500, 0.700])


def evolve(energy, rate, dt, drive=0.0, impulse=0.0, damping=1.0):
    """Exponential loss in dB/s. Drive has units of energy/second."""
    e, b, u, j, m = np.broadcast_arrays(
        *[np.asarray(v, float) for v in (energy, rate, drive, impulse, damping)]
    )
    if (
        dt < 0
        or not np.isfinite(dt)
        or any(np.any((a < 0) | ~np.isfinite(a)) for a in (e, b, u, j, m))
    ):
        raise ValueError("Invalid state")
    k = np.log(10) * 0.1 * b * m
    survival = np.exp(-dt * k)
    area = np.divide(-np.expm1(-dt * k), k, out=np.full_like(k, dt), where=k > 0)
    return (e + j) * survival + u * area


def predict(params, times):
    # Two positive reservoirs in each measured band. One decays faster.
    result = []
    for speed, extra, share in params:
        rate = np.array([speed, speed + extra])
        if not 0 <= share <= 1:
            raise ValueError("Invalid energy partition")
        state = np.array([1 - share, share])
        start = 0
        values = []
        for t in times:
            state = evolve(state, rate, t - start)
            values.append(10 * np.log10(max(1e-14, state.sum())))
            start = t
        result.append(values)
    return np.asarray(result)


def forecast(kind, early):
    # Input: relative level at 166 ms vs 70 ms. Energy at 166 ms is the state.
    dt = MEASURE[2:] - 0.166
    if kind == "arco":
        rise = np.clip(early, -2, 6)
        level = 10 ** (rise / 10)
        # A bow can sustain and add energy. Predict the equilibrium under
        # continuous input. Dynamics settle instead of growing indefinitely.
        k = 1 / 0.165
        power = max(0.1, 1 + (level - 1) / (-np.expm1(-0.096 * k)))
        return 10 * np.log10(
            [evolve(level, k * 10 / np.log(10), t, drive=k * power) for t in dt]
        )
    rate, prior, fast, weight = {
        "pizz": (60, 34, 18, 0.25),
        "piano": (36, 14, 14, 0.30),
        "guitar": (24, 8, 14, 0.18),
        "drum": (96, 39, 35, 0.38),
        "mallet": (60, 16, 25, 0.32),
    }[kind]
    slope = np.clip(-early / 0.096, 0, rate)
    adjusted = 0.55 * slope + 0.45 * prior
    slow = max(1.0, adjusted * 0.86 - weight * fast * 0.5)
    return np.clip(early, -11, 4) + predict([[slow, fast, weight]], dt)[0]


# 88 dry FreePats FSBS and Karoryfer Green sustained notes. Each band holds
# (slow dB/s, extra fast dB/s, initial fast energy share). No evaluation recordings.
PITCHES = [40, 46, 52, 58, 64, 70, 76]
COEFFICIENTS = np.array(
    [
        [[6.95155, 140.0, 0.0367], [14.4969, 42.20502, 0.3711]],
        [[7.02861, 140.0, 0.04344], [14.09418, 35.87778, 0.37589]],
        [[7.70376, 48.36386, 0.07721], [13.88024, 34.20423, 0.30762]],
        [[8.78257, 26.60034, 0.15282], [13.91463, 27.73303, 0.25845]],
        [[9.17323, 19.51093, 0.257], [13.39566, 15.02456, 0.38976]],
        [[9.10899, 14.61001, 0.3745], [11.43849, 10.74913, 0.70988]],
        [[9.7208, 14.85346, 0.36907], [15.12249, 13.77549, 0.38255]],
    ]
)


def inspect(kind, early_db=None, midi=None):
    """Offline comparison only. Relative RMS, 64ms windows centered on each marker."""
    if kind not in ("arco", "piano", "pizz", "guitar"):
        raise ValueError("Unknown excitation")
    if early_db is None and kind != "guitar":
        raise ValueError("Give the measured change from 70 to 166 ms")
    if early_db is None and midi is None:
        raise ValueError("Supply a known pitch or a measured change")

    def rounded(x):
        return np.asarray(x).round(3).tolist()

    result = dict(
        reference_ms=70,
        observation_ms=166,
        forecast_ms=[300, 500, 700],
        window_ms=64,
        unit="relative dB",
        mode="diagnostic only",
    )
    if midi is not None:
        if kind != "guitar" or not 40 <= midi <= 76:
            raise ValueError("Pitch calibration covers electric guitar E2 to E5")
        interp = [
            [np.interp(midi, PITCHES, c) for c in band.T]
            for band in COEFFICIENTS.transpose(1, 0, 2)
        ]
        full, high = predict(interp, MEASURE - MEASURE[0])[:, 2:]
        result.update(
            dry_guitar_db=rounded(full), dry_guitar_above_1600_db=rounded(high)
        )
    if early_db is not None:
        if not np.isfinite(early_db) or not -60 <= early_db <= 30:
            raise ValueError("Check relative level")
        result.update(
            energy_db=rounded(forecast(kind, early_db)),
            flat_db=[early_db] * 3,
            linear_db=rounded(early_db * (MEASURE[2:] - 0.07) / 0.096),
        )
    return result


def assess_guitar_tail(early_db, observed_db, midi=None, examples=None, string=None):
    """Assess an isolated sustained dry note. Never infer listener responses.

    For a single exponential amplitude envelope, the dB slope equals
    -20*log10(e)/tau. Here the fit is local, with a free intercept. Do not
    interpret the effective time constant as a physical pole of the string.
    """
    info = (
        calibrated_guitar(early_db, midi, examples, string)
        if examples is not None
        else dict(
            source="general", prediction_db=inspect("guitar", early_db)["energy_db"]
        )
    )
    predicted = info["prediction_db"]
    observed = np.asarray(observed_db, dtype=float)
    if (
        observed.shape != (3,)
        or not np.all(np.isfinite(observed))
        or (np.any(observed < -100) or np.any(observed > 30))
    ):
        raise ValueError("Expected three relative levels for 300, 500, 700 ms")
    t = MEASURE[1:]
    tc = t - t.mean()

    def fit(tail):
        y = np.r_[early_db, tail]
        centered = y - y.mean()
        rate = -float(tc @ centered / (tc @ tc))
        ss = float(centered @ centered)
        r2 = rate**2 * (tc @ tc) / ss if ss > 1e-12 else 0.0
        # Engineering guardrails for ill-conditioned ratios, not hearing limits.
        valid = rate * (t[-1] - t[0]) >= 2 and r2 >= 0.90
        return dict(
            loss_db_per_s=round(rate, 4),
            r2=round(float(r2), 4),
            tau_ms=round(20000 * np.log10(np.e) / rate, 2) if valid else None,
        ), rate

    ref, r = fit(observed)
    pred, p = fit(predicted)
    diff = predicted - observed
    result = dict(
        source=info["source"],
        times_ms=[300, 500, 700],
        predicted_db=predicted,
        error_pred_minus_observed_db=diff.round(3).tolist(),
        worst_ms=int(round(1000 * MEASURE[2 + np.argmax(abs(diff))])),
        measured_fit=ref,
        predicted_fit=pred,
        tau_ratio=None,
        comparison="inspect_shape",
        scope="仅检查单拨干声。166–700 ms 近似指数时才对照合成拨弦研究范围。无法判定是否可闻。",
    )
    if ref["tau_ms"] is not None and pred["tau_ms"] is not None:
        ratio = r / p
        result.update(
            tau_ratio=round(ratio, 4),
            comparison="faster"
            if ratio < 0.75
            else "slower"
            if ratio > 1.40
            else "within_study_range",
        )
    if "string_support" in info:
        result["string_support"] = info["string_support"]
    if "guidance" in info:
        result["guidance"] = info["guidance"]
    result["local_range_db"] = info.get("local_range_db")
    if result["local_range_db"] and max(result["local_range_db"]) > 5:
        result["guidance"] = "同弦近邻差异大，只供排查，保留录音实际起伏。"
    result["worst_absolute_db"] = float(np.round(np.max(np.abs(diff)), 3))
    return result


def calibrated_guitar(early_db, midi, examples, string=None):
    """Robust local prior. Rows = [midi, d166, d300, d500, d700] relative to 70 ms.
    Neighbours must be sustained, isolated notes of the same recording chain.
    Exclude all matching pitches, even other takes, before constructing the prior.
    """
    if early_db is None or midi is None:
        raise ValueError("Supply the pitch and the measured early level")
    if string is not None:
        return by_string(early_db, midi, examples, string)
    base = inspect("guitar", early_db, midi)["energy_db"]
    rows = np.asarray(examples, float)
    if (
        early_db is None
        or midi is None
        or rows.ndim != 2
        or rows.shape[1] != 5
        or not 6 <= len(rows) <= 512
        or not np.isfinite(rows).all()
        or not np.all((40 <= rows[:, 0]) & (rows[:, 0] <= 76))
        or rows[:, 1:].min() < -60
        or rows[:, 1:].max() > 10
    ):
        raise ValueError("Use 6–512 dry reference notes at MIDI 40–76")
    # Equal influence per fret, even if one has many alternate takes.
    keys = np.unique(rows[rows[:, 0] != midi, 0])
    if len(keys) < 5 or min(abs(keys - midi)) > 4:
        return dict(source="fallback", prediction_db=base)
    x = np.array([np.median(rows[rows[:, 0] == k, 1:], axis=0) for k in keys])
    w = np.exp(-0.5 * ((keys - midi) / 4) ** 2)

    def med(v):
        idx = np.argsort(v)
        return v[idx[np.searchsorted(np.cumsum(w[idx]), w.sum() / 2)]]

    offset = np.array([med(y) for y in (x[:, 1:] - x[:, :1]).T])
    typical = med(x[:, 0])
    # Keep the actual attack. Blend the local median with half the deviation
    # of the physical forecast from its prediction for a typical excitation.
    relative = lambda e: forecast("guitar", e) - e
    estimate = early_db + offset + 0.5 * (relative(early_db) - relative(typical))
    estimate = np.minimum.accumulate(np.r_[early_db, estimate])[1:]
    return dict(
        source="same_instrument",
        reference_pitches=len(keys),
        prediction_db=estimate.round(3).tolist(),
    )


def follow_guitar(early_db, midi=None, examples=None, heard_db=(), string=None):
    """Update only remaining windows. First usable sample time is center + 32ms."""
    if early_db is None or (examples is not None and midi is None):
        raise ValueError("Supply early_db, and a pitch for local calibration")
    info = (
        calibrated_guitar(early_db, midi, examples, string)
        if examples is not None
        else dict(
            source="general",
            prediction_db=inspect("guitar", early_db, midi)["energy_db"],
        )
    )
    history = np.asarray(heard_db, float)
    if (
        history.ndim != 1
        or history.size > 2
        or not np.isfinite(history).all()
        or (np.any(history < -100) or np.any(history > 30))
    ):
        raise ValueError("Supply prior 300 ms and optionally 500 ms levels only")
    n = len(history)
    pred = np.array(info.pop("prediction_db"))
    future = pred[n:]
    if n:
        # A local level error can represent both a new offset and a slope change.
        # Shrink the latter and limit extrapolation beyond the last observation.
        correction = history[-1] - pred[n - 1]
        strength = np.array([1.5, 1.5]) if n == 1 else np.array([1.35])
        future = np.minimum.accumulate(
            np.r_[history[-1], future + correction * strength]
        )[1:]
    return dict(
        **info,
        available_after_ms=[198, 332, 532][n],
        forecast_ms=[300, 500, 700][n:],
        prediction_db=future.round(3).tolist(),
    )


def next_window(history_db):
    """Predict one disjoint 64 ms block from the preceding three, oldest first.
    For sustained DI only. Apply no gain here. An abrupt change needs the
    recorded release or a new attack, not a continuation of this trend.
    """
    h = np.asarray(history_db, dtype=float)
    if h.shape != (3,) or not np.isfinite(h).all() or max(abs(h)) > 160:
        raise ValueError("Provide three consecutive 64 ms RMS levels")
    change = np.diff(h)
    if max(abs(change)) > 4.0 or max(change) > 1.5:
        return dict(next_db=None, state="keep_recording", window_ms=64)
    # 60% local two-step slope, 40% regularisation toward ~8.6 dB/s.
    slope = 0.5 * (h[0] - h[2])
    # Trust a steady slope more than a pair of contrasting steps. Interpolate
    # the weight to avoid switching abruptly during a decaying note.
    stability = np.clip(1.0 - abs(change[0] - change[1]) / 0.5, 0.0, 1.0)
    weight = 0.6 + 0.2 * stability
    loss = np.clip(weight * slope + (1.0 - weight) * 0.55, 0, 2.4)
    return dict(next_db=round(float(h[-1] - loss), 5), state="sustain", window_ms=64)


def by_string(early_db, midi, examples, string):
    """Per-string prior over differences in fret position. Rows contain
    [string, MIDI, d166, d300, d500, d700]. No target pitch enters the fit.
    Standard string numbers, 1 is high E. Distances use semitones so alternate
    tunings are possible if consistent throughout the recording session.
    """
    rows = np.asarray(examples, dtype=float)
    if (
        rows.ndim != 2
        or rows.shape[1] != 6
        or not 6 <= len(rows) <= 512
        or not np.isfinite(rows).all()
        or string not in range(1, 7)
        or not np.isin(rows[:, 0], np.arange(1, 7)).all()
    ):
        raise ValueError("Use string 1–6 and six fields per reference")
    general = calibrated_guitar(early_db, midi, rows[:, 1:])
    # Gate using references only. The target's later decay must not decide
    # whether we will make a prediction. Report all fallback errors too.
    rows = rows[rows[:, 1] != midi]
    changes = np.diff(rows[:, 2:], axis=1)
    unusual = np.any((changes > 1.0) | (changes < -10.0), axis=1)
    if len(rows) < 5 or np.mean(unusual) >= 0.20:
        return dict(
            general,
            string_support="variable_or_short",
            guidance="保留实录，参考音反复回升或急落，预测仅供对照。",
        )
    rows = rows[rows[:, 0] == string, 1:]
    keys = np.unique(rows[:, 0])
    dist = np.abs(keys - midi)
    if len(keys) < 3 or min(dist) > 3:
        return dict(general, string_support="insufficient")

    # One vote per fret. Do not count five velocity layers as five neighbours.
    x = np.array([np.median(rows[rows[:, 0] == k, 1:], axis=0) for k in keys])
    weight = (1 + (dist / 2.0) ** 2) ** (-1.5)
    weight /= weight.sum()
    offsets = x[:, 1:] - x[:, :1]
    typical = weight @ x[:, 0]
    loss = forecast("guitar", early_db) - early_db
    prior = forecast("guitar", typical) - typical
    # Bound the influence of an anomalous transient. Cap in dB per second,
    # independent of pitch, player, or which time point is being predicted.
    limit = 2.25 * (MEASURE[2:] - MEASURE[1])
    estimate = (
        early_db + weight @ offsets + np.clip(0.5 * (loss - prior), -limit, limit)
    )
    mix = 0.85 * estimate + 0.15 * np.array(general["prediction_db"])
    tail = np.minimum.accumulate(np.r_[early_db, mix])[1:]
    nearby = offsets[np.argsort(dist)[:3]]
    return dict(
        source="same_string",
        string=int(string),
        reference_pitches=len(keys),
        nearest_semitones=float(min(dist)),
        local_range_db=np.ptp(nearby, axis=0).round(3).tolist(),
        prediction_db=tail.round(3).tolist(),
    )


def tail_guard(levels):
    """Post-recording check only. Never feed the result to the forecaster."""
    db = np.asarray(levels, dtype=float)
    if db.ndim != 1 or not 4 <= db.size <= 64 or not np.isfinite(db).all():
        raise ValueError("Provide 4–64 consecutive measured RMS blocks")
    steps = np.diff(db)
    if np.min(steps) < -4:
        return "rapid_loss"
    if np.max(steps) > 1.5 or np.max(db - np.minimum.accumulate(db)) > 2:
        return "rebound"
    return "steady"
