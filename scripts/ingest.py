"""Make an editable draft from pitched stems or a standard MIDI file."""

from collections import defaultdict, deque
from pathlib import Path
import numpy as np
import scipy.signal as sg
from scipy.ndimage import binary_closing
import mido


def poly(x, instrument, bpm):
    import onnxruntime as rt

    opts = rt.SessionOptions()
    opts.intra_op_num_threads = 3
    ses = rt.InferenceSession(
        str(Path(__file__).resolve().parents[1] / "assets/nmp.onnx"),
        opts,
        providers=["CPUExecutionProvider"],
    )
    z = sg.resample_poly(x.mean(axis=1), 1, 2)
    z *= min(12, 0.85 / np.max(np.abs(z)))
    # 15 frames of overlap on each side. Scale time to the actual stride.
    padded = np.pad(z, (3840, 43844))
    dt = 36164 / (142 * 22050)
    vals = []
    for i in range(0, len(z), 36164):
        data = ses.run(
            ["StatefulPartitionedCall:1", "StatefulPartitionedCall:2"],
            {ses.get_inputs()[0].name: padded[None, i : i + 43844, None]},
        )
        vals.append([m[0, 15:-15] for m in data])
    frames, attacks = np.concatenate(vals, axis=1)
    events = []
    for i, y in enumerate(frames.T):
        mask = binary_closing(np.pad(y > 0.27, 3), structure=np.ones(5))[3:-3]
        hits = sg.find_peaks(attacks[:, i], height=0.47, distance=9)[0]
        for a, b in np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2):
            cuts = [a, *hits[(hits > a + 7) & (hits < b - 6)], b]
            for start, end in zip(cuts, cuts[1:]):
                t = float(start * dt)
                d = min(float(end * dt), len(z) / 22050) - t
                strength = y[start:end]
                if d < 0.085 or strength.max() < 0.44:
                    continue
                if (
                    np.sqrt(np.mean(z[int(t * 22050) : int((t + d) * 22050)] ** 2))
                    < 0.003
                ):
                    continue
                events.append(
                    [
                        round(t, 5),
                        round(d, 5),
                        i + 21,
                        round(28 + 80 * float(strength.mean())),
                    ]
                )
    if not events:
        raise ValueError("No pitched notes detected. Check the isolated stem.")
    return dict(
        title="draft",
        bpm=bpm,
        duration=len(x) / 44100 + 1,
        tracks=[dict(name="Part", instrument=instrument, notes=sorted(events))],
    )


def read_midi(path):
    from groove import PERC

    try:
        m = mido.MidiFile(path, charset="utf8")
    except UnicodeDecodeError:
        m = mido.MidiFile(path)
    if m.type == 2 or m.ticks_per_beat <= 0:
        raise ValueError("Use PPQ format 0 or 1")
    timeline = []
    for i, tr in enumerate(m.tracks):
        tick = 0
        for j, msg in enumerate(tr):
            tick += msg.time
            timeline.append((tick, i, j, msg))
    clock = 0
    prev = 0
    tempo = 500000
    changes = []
    meter = [4, 4]
    pending = defaultdict(deque)
    programs, controllers, bends = {}, defaultdict(list), defaultdict(list)
    meter_changes = []
    parts = defaultdict(list)
    for tick, i, j, msg in sorted(timeline):
        clock += mido.tick2second(tick - prev, m.ticks_per_beat, tempo)
        prev = tick
        if msg.type == "set_tempo":
            tempo = msg.tempo
            changes.append([clock, tempo])
        if msg.type == "time_signature" and tick == 0:
            meter = [msg.numerator, msg.denominator]
        if (
            msg.type == "time_signature"
            and tick
            and [msg.numerator, msg.denominator] != meter
        ):
            meter_changes.append([clock, msg.numerator, msg.denominator])
        if msg.type == "control_change":
            controllers[i, msg.channel].append([clock, msg.control, msg.value])
        if msg.type == "pitchwheel":
            bends[i, msg.channel].append([clock, msg.pitch])
        if msg.type == "program_change":
            if (i, msg.channel) in programs and programs[i, msg.channel] != msg.program:
                raise ValueError("Split program changes into separate MIDI tracks")
            programs[i, msg.channel] = msg.program
        if msg.type not in ("note_on", "note_off"):
            continue
        k = (i, msg.channel, msg.note)
        if msg.type == "note_on" and msg.velocity:
            pending[k].append((clock, msg.velocity))
        elif pending[k]:
            begin, v = pending[k].popleft()
            parts[i, msg.channel].append(
                [round(begin, 6), max(0.025, round(clock - begin, 6)), msg.note, v]
            )
    if not parts:
        raise ValueError("No complete MIDI notes")
    tracks = []
    for (i, ch), notes in sorted(parts.items()):
        tr = dict(name=f"T{i + 1} Ch{ch + 1}", instrument="pf", notes=sorted(notes))
        if (i, ch) in programs:
            tr["program"] = programs[i, ch]
        if (i, ch) in controllers:
            tr["cc"] = controllers[i, ch]
        if (i, ch) in bends:
            tr["pitch_bends"] = bends[i, ch]
        if ch == 9:
            tr["instrument"] = "kick"
            for event in tr["notes"]:
                p = event[2]
                event.append(PERC.get(p, "hat"))
        tracks.append(tr)
    return dict(
        title="draft",
        bpm=mido.tempo2bpm(changes[0][1] if changes and changes[0][0] == 0 else 500000),
        duration=clock + 1.5,
        meter=meter,
        tracks=tracks,
        source_tempos_us=changes,
        meter_changes=meter_changes,
        unclosed_notes=sum(map(len, pending.values())),
    )
