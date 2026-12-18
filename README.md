# PhraseWeave · Personal Music Studio

[中文](README.zh-CN.md) · [Windows and macOS setup](docs/SETUP.md) · [Workflow](WORKFLOW.md) · [Mix notes](docs/MIX.md)

Arrange music with Astra and edit the result in REAPER. Start by describing what you hear.

> The singer sounds too close in the first verse. Bring the voice back into the band, but keep the breaths. Leave the chorus alone and let me hear both versions.

With PhraseWeave connected, you can ask Astra to find the lines that stand out and adjust them in a separate project. Open it in REAPER to solo the vocal, mute an instrument, or switch between the two takes.

## Hear the demo

Install Python 3.12, [download the project](https://github.com/Lim3277777/PhraseWeave/archive/refs/heads/main.zip), and unzip it. The first run needs an internet connection to install dependencies.

- **Windows x64** — Double-click [Windows.cmd](Windows.cmd). Install the Python launcher (py) with Python.
- **macOS** — Open Terminal in the project folder and run these commands.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r scripts/mcp-reqs.txt
.venv/bin/python scripts/demo.py
```

The demo creates four bars of electric piano, bass, and kick with local synths. Play the M4A in the output folder or open the matching RPP in REAPER to hear each part. The folder also contains a MIDI file, the score, and a second REAPER project with muted MIDI guides.

## Arrange with Astra

[Connect the local MCP server](docs/SETUP.md) to your client and ask Astra to read [SKILL.md](SKILL.md). The demo runs on its own. Astra, REAPER, and commercial sounds are separate.

Try one change at a time.

1. “In Night Ferry, lock the bass to the kick for two bars. Leave more space in the last two.”
2. “Keep the notes. Try a darker plucked sound and let me hear it with the bass.”
3. “Match the loudness and compare the first eight seconds. Keep the original project.”

If you sync samples from Splice, PhraseWeave can search short WAV files by duration and brightness. It never signs in, downloads sounds, or spends credits. Only use material you have permission to use.

## What still needs work

**Slow electric guitar solos are the hardest part.** A note can ring out beautifully on its own and still sound disconnected from the next one. We listen for changes in pick attack, slides, string crossings, and the way a player mutes a note just before the singer returns. The public guitar uses synthesized plucks. Some experiments require separate recordings.

We also listen for piano notes that linger across chord changes, late entrances on wind instruments, and vocals that jump forward when the band drops out. If you hear one of these problems, [send a short original example](CONTRIBUTING.md) and tell us where to listen.

Keep songs, sample packs, and credentials outside the repository. Your AI client may send file paths, analysis, or audio excerpts to its provider. Original code is available under the [MIT license](LICENSE). See [credits](NOTICE.md) for third-party terms.
