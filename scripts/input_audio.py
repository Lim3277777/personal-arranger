"""Local ingest, source estimates and monophonic pitch paths. Times in seconds."""

import hashlib
import subprocess
from pathlib import Path

import imageio_ffmpeg
import numpy as np
import scipy.signal as sg
import sound
import soundfile as sf
from phrases import mono
from scipy.ndimage import median_filter

S = 44100


def audio(path):
    cmd = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-v",
        "error",
        "-nostdin",
        "-i",
        str(Path(path).resolve(strict=True)),
        "-map",
        "0:a:0",
        "-ar",
        str(S),
        "-ac",
        "2",
        "-f",
        "f32le",
        "-",
    ]
    x = np.frombuffer(subprocess.check_output(cmd), dtype="<f4").reshape(-1, 2).copy()
    if len(x) < S // 8 or not np.isfinite(x).all() or x.std() < 1e-6:
        raise ValueError("Audio is empty, silent or too short")
    return x


def analyze(x):
    # Search for recurring attacks. Keep half/double candidates for meter checks.
    z = sg.resample_poly(x.mean(1), 1, 4)
    f, t, D = sg.stft(z, S / 4, nperseg=1024, noverlap=914)
    flux = np.maximum(0, np.diff(np.log1p(420 * np.abs(D)), axis=1)).mean(0)
    flux -= flux.mean()
    size = max(32768, 2 ** int(np.ceil(np.log2(len(flux) * 5))))
    spec = np.fft.rfft(flux, n=size)
    bpms = np.fft.rfftfreq(size, 110 / (S / 4)) * 60
    ix = sg.find_peaks(np.abs(spec), distance=max(1, int(3 / bpms[1])))[0]
    ix = ix[(bpms[ix] >= 52) & (bpms[ix] <= 200)]
    cand = ix[np.argsort(-abs(spec[ix]))[:5]]

    def names(w):
        w = w[: int(S * 2)]
        a = np.abs(np.fft.rfft(w * np.hanning(len(w)), S * 2))
        p = sg.find_peaks(a, distance=6)[0]
        p = p[(p > 69) & (p < 3100)]
        p = p[np.argsort(-a[p])[:20]]
        if not len(p):
            return []
        idx = np.round(69 + 12 * np.log2(p / 880)).astype(int) % 12
        c = np.bincount(idx, weights=np.sqrt(a[p]), minlength=12)
        return [
            ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"][i]
            for i in np.argsort(-c)[:4]
            if c[i] > 0
        ]

    return {
        "seconds": len(x) / S,
        "sample_rate": S,
        "peak": float(abs(x).max()),
        "tempo_candidates_bpm": [round(float(bpms[i]), 2) for i in cand],
        "windows": [
            {
                "s": i,
                "db": round(
                    float(20 * np.log10(1e-9 + x[i * S : (i + 2) * S].std())), 1
                ),
                "pitch_classes": names(x[i * S : (i + 2) * S].mean(1)),
            }
            for i in range(0, int(len(x) / S + 0.99999), 2)
        ],
    }


def separate(x, out, mode, shifts):
    import torch
    from demucs.apply import apply_model
    from demucs.states import load_model

    torch.set_num_threads(5)
    torch.manual_seed(31)

    def estimate(name, sha):
        f = sound.ASSETS / name
        if hashlib.sha256(f.read_bytes()).hexdigest() != sha:
            raise ValueError("Model checksum mismatch")
        model = load_model(f).eval()
        if model.samplerate != S:
            raise ValueError("unexpected sample rate")
        a = torch.tensor(x.T)
        ref = a.mean(0)
        sd = ref.std()
        if sd < 1e-7:
            raise ValueError("Check the polarity of the input")
        a = (a - ref.mean()) / sd
        for dev in ["mps", "cpu"] if torch.backends.mps.is_available() else ["cpu"]:
            try:
                with torch.inference_mode():
                    y = (
                        apply_model(
                            model,
                            a[None],
                            shifts=shifts,
                            overlap=0.43,
                            device=dev,
                            progress=True,
                        )[0].cpu()
                        * sd
                    )
                if not y.isfinite().all():
                    raise ValueError("Audio model produced nonfinite samples")
                return {k: v.numpy().T for k, v in zip(model.sources, y)}
            except (RuntimeError, ValueError) as exc:
                if dev == "cpu":
                    raise
                print("Retrying on CPU", str(exc)[:100])

    if mode == "six":
        parts = estimate(
            "5c90dfd2-34c22ccb.th",
            "34c22ccb381c6f9fdbf324f04e1e2fe21aaaf293f5ded163a162697ff9a02ddd",
        )
        parts["other"] += x - sum(parts.values())
    else:
        v = estimate(
            "04573f0d-f3cf25b2.th",
            "f3cf25b222c4eed7cd49dd8b2c9597d50c18bd154090f7b919cfa5f93cf22c49",
        )["vocals"]
        parts = {"vocals": v, "instrumental": x - v}
    for k, b in parts.items():
        sf.write(out / (k + ".wav"), b, S, "FLOAT")
    return {
        "tracks": list(parts),
        "seconds": len(x) / S,
        "max_residual": float(np.max(abs(x - sum(parts.values())))),
    }


def hum(x):
    import torch
    import torchfcpe

    torch.set_num_threads(4)
    model = torchfcpe.spawn_bundled_infer_model("cpu")
    y = sg.resample_poly(x.mean(1), 160, 441)
    y *= 0.82 / max(1e-6, abs(y).max())
    f = []
    for i in range(0, len(y), 240000):
        l = max(0, i - 16000)
        buf = y[l : i + 256000]
        with torch.inference_mode():
            a = (
                model.infer(
                    torch.tensor(buf)[None],
                    16000,
                    interp_uv=False,
                    threshold=0.075,
                    f0_min=61,
                    f0_max=1100,
                )
                .flatten()
                .numpy()
            )
        f.extend(a[(i - l) // 160 : (i - l) // 160 + 1500])
    n = min(len(y) // 160, len(f))
    f = np.array(f[:n])
    rms = np.sqrt(np.mean(y[: n * 160].reshape(-1, 160) ** 2, axis=1))
    pp = median_filter(
        np.where(
            (f > 60) & (rms > 0.01),
            np.rint(69 + 12 * np.log2(np.maximum(1, f) / 440)),
            0,
        ),
        size=9,
    )
    idx = np.r_[0, 1 + np.where(np.diff(pp) != 0)[0], n]
    raw = [
        [
            a / 100,
            b / 100,
            int(pp[a]),
            int(np.clip(48 + 130 * rms[a:b].mean(), 38, 104)),
        ]
        for a, b in zip(idx, idx[1:])
        if b - a >= 7 and pp[a]
    ]
    if not raw:
        raise ValueError("No sustained pitched notes found")
    return raw, mono(raw)
