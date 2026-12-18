"""REAPER native guide tracks. Parse data only, never run an edited project."""

import copy
import io
import re
import mido
import reaper_export as rp
import phrase_core as pc
import studio


def sequence(s):
    source = copy.deepcopy(s)
    for j, t in enumerate(source["tracks"]):
        if t.get("vocal_guide") and not t.get("muted"):
            source["tracks"][j] = t["vocal_guide"]
    stream = io.BytesIO()
    studio.midi(stream, source)
    if not stream.tell():
        raise ValueError("No active MIDI part")
    stream.seek(0)
    song = mido.MidiFile(file=stream, charset="utf8")
    indices = [
        j
        for j, t in enumerate(source["tracks"], 1)
        if "audio" not in t
        and not t.get("muted")
        and t.get("program", studio.GM[t["instrument"]]) is not None
    ]
    rows = {}
    for i, track in zip(indices, song.tracks[1:], strict=True):
        now = 0
        rows[i] = []
        for msg in track:
            now += msg.time
            if not msg.is_meta:
                rows[i].append((now, bytes(msg.bytes())))
    return stream.getvalue(), rows


def guide(s, rows):
    pieces = []
    for i, events in rows.items():
        uid = rp.guid()
        name = rp.label(pc.part(s, i)["name"])
        pieces.append(f'''  <TRACK {uid}
    NAME "MIDI {i} {name}"
    MUTESOLO 1 0 0
    TRACKID {uid}
    MAINSEND 0 0
    <ITEM
      POSITION 0
      LENGTH {s["duration"]:.12f}
      LOOP 0
      MUTE 0 0
      IGUID {rp.guid()}
      NAME "{name}"
      SOFFS 0
      PLAYRATE 1 1 0 -1 0 0.0025
      GUID {rp.guid()}
      <SOURCE MIDI
        HASDATA 1 480 QN
        CCINTERP 32
''')
        last = 0
        for tick, data in events:
            pieces.append(f"        E {tick - last} {data.hex(' ')}\n")
            last = tick
        end = max(last, round(s["duration"] * s["bpm"] * 8))
        pieces.append(f"        E {end - last} b0 7b 00\n      >\n    >\n  >\n")
    return "".join(pieces)


def envelope(points):
    import math

    line = []
    for (a, x), (b, y) in zip(points, points[1:]):
        n = max(1, math.ceil(abs(y - x) / 0.5))
        for i in range(n):
            line.append((a + (b - a) * i / n, 10 ** ((x + (y - x) * i / n) / 20)))
    line.append((points[-1][0], 1.0))
    return line


def audio_body(s, files, lanes=None):
    if s.get("tempo_map") or not 5 < float(s["bpm"]) <= 480:
        raise ValueError("Use a fixed-tempo score")
    text = rp.header(s)
    for i, (t, f) in enumerate(zip(s["tracks"], files, strict=True), 1):
        item = rp.item(rp.label(t["name"]), f.muted, f.gain, f.offset, f.frames)
        if lanes and i in lanes:
            pts = "".join(
                f"      PT {sec:.12f} {value:.12f} 0\n"
                for sec, value in envelope(lanes[i])
            )
            env = f"    <VOLENV2\n      EGUID {rp.guid()}\n      ACT 1 -1\n      VIS 1 1 1\n      LANEHEIGHT 48 0\n      ARM 0\n      DEFSHAPE 0 -1 -1\n      VOLTYPE 0\n{pts}    >\n"
            item = item.replace("    <ITEM", env + "    <ITEM")
        text += item
    return text


def write(folder, s, files, rows, lanes=None):
    target = folder / "制作"
    target.mkdir()
    data = (
        audio_body(s, files, lanes)
        .replace('FILE "Media/', 'FILE "../Media/')
        .replace('RECORD_PATH "Media"', 'RECORD_PATH "../Media"')
    )
    if lanes:
        (target / "基础").mkdir()
        for i in lanes:
            f = files[i - 1]
            rp.clone(f, target / "基础" / f.name)
            data = data.replace(f'FILE "../Media/{f.name}"', f'FILE "基础/{f.name}"')
    (target / "制作.RPP").write_text(data + guide(s, rows) + ">\n")


def extract(path, s, index):
    if (
        path.is_symlink()
        or path.parent.is_symlink()
        or path.stat().st_size > 32_000_000
    ):
        raise ValueError("Use a local companion session")
    head, *chunks = re.split(r"(?m)^  <TRACK(?: |$)", path.read_text())
    tempo = re.findall(r"(?m)^  TEMPO ([\d.]+)", head)
    if (
        len(tempo) != 1
        or abs(float(tempo[0]) - s["bpm"]) > 1e-6
        or any("    PT " in env for env in re.findall(r"<TEMPOENV[^>]*>", head))
    ):
        raise ValueError("Tempo changes cannot be imported")
    name = f"MIDI {index} {rp.label(pc.part(s, index)['name'])}"
    (chunk,) = [c for c in chunks if f'    NAME "{name}"\n' in c]
    if (
        chunk.count("<ITEM") != 1
        or chunk.count("<SOURCE") != 1
        or "<SOURCE MIDI" not in chunk
    ):
        raise ValueError("One untouched MIDI item required")
    for key, val in dict(
        POSITION=0, SOFFS=0, PLAYRATE=1, LOOP=0, LENGTH=s["duration"]
    ).items():
        (f,) = re.findall(r"(?m)^      " + key + r" (\S+)", chunk)
        if abs(float(f) - val) > 1e-6:
            raise ValueError("Item position, rate, loop and length must stay fixed")
    body = chunk.split("<SOURCE MIDI", 1)[1].split("\n      >", 1)[0]
    if re.search(
        r"(?m)^      (?:CHANMODE [1-9]|PLAYRATE \S+ \S+ (?!0(?:\.0*)?\s))", chunk
    ):
        raise ValueError("Pitch/Channel changes cannot be imported")
    if "HASDATA 1 480 QN" not in body or re.search(
        r"(?m)^\s*(?:[xXmM]|<|POOLEDEVTS .*\n.*POOLEDEVTS)", body
    ):
        raise ValueError("Use unmuted 480 PPQ MIDI without extended events")
    now = 0
    rows = []
    for line in body.splitlines():
        fields = line.split()
        if fields and fields[0] in ("E", "e"):
            now += int(fields[1])
            data = bytes.fromhex("".join(fields[2:]))
            if data[0] >> 4 in (12, 13) and data[2:] == b"\x00":
                data = data[:2]
            rows.append((now, data))
    if rows and rows[-1][1] == b"\xb0\x7b\x00":
        rows.pop()
    return rows


def split(rows):
    notes = []
    other = []
    down = {}
    for tick, data in rows:
        op = data[0] >> 4
        if op not in (8, 9):
            other.append((tick, data))
            continue
        key = (data[0] % 16, data[1])
        if op == 9 and data[2]:
            if key in down:
                raise ValueError("Ambiguous unison")
            down[key] = len(notes)
            notes.append([tick, None, data[1], data[2], key[0]])
        else:
            if key not in down:
                raise ValueError("Orphan note")
            notes[down.pop(key)][1] = tick
    if down:
        raise ValueError("Unreleased note")
    return sorted(notes, key=lambda n: (n[0], n[2])), other


def diff(path, s, index, start, end):
    info = pc.phrase(s, index, start, end)
    old, controls = split(sequence(s)[1][index])
    new, actual = split(extract(path, s, index))
    if controls != actual or len(old) != len(new):
        raise ValueError(
            "Change existing notes only. Keep CC, bends, channels and programs."
        )
    rate = 8 * s["bpm"]
    ids = {}
    for i, n in enumerate(pc.part(s, index)["notes"]):
        key = round(n[0] * rate), n[2]
        if key in ids:
            raise ValueError("Stacked notes require an explicit note ID")
        ids[key] = i
    if len(ids) != len(old):
        raise ValueError("Use explicit note IDs for transformed scores")
    changes = []
    for a, b in zip(old, new):
        if a == b:
            continue
        if (
            a[4] != b[4]
            or (a[0] != b[0] and a[2] != b[2])
            or (a[2] != b[2] and (b[0], b[2]) in ids)
        ):
            raise ValueError("Ambiguous note identity. Use an explicit note ID")
        edit = {"note_id": "n" + str(ids[(a[0], a[2])] + 1)}
        if a[2] != b[2]:
            edit["pitch"] = b[2]
        if a[3] != b[3]:
            edit["velocity"] = b[3]
        if a[0] != b[0]:
            edit["start"] = b[0] / rate
        if a[1] - a[0] != b[1] - b[0]:
            edit["duration"] = (b[1] - b[0]) / rate
        changes.append(pc.NoteEdit(**edit))
    if changes:
        proposed, _, _ = pc.revise(s, info["snapshot"], index, start, end, changes, [])
        if split(sequence(proposed)[1][index]) != (new, actual):
            raise ValueError(
                "The change cannot round-trip without altering other notes or controllers"
            )
    return dict(
        snapshot=info["snapshot"],
        track=index,
        edits=[x.model_dump(exclude_none=True) for x in changes],
    )
