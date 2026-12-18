# PhraseWeave · 织句

**A local arrangement and mix-review toolkit for REAPER, with a Python engine, a stdio MCP server and an agent skill.**

[中文说明](README.zh-CN.md) · [Studio workflow](WORKFLOW.md) · [Mix research](docs/MIX.md) · [License and credits](NOTICE.md)

Start with a musical complaint. “The singer jumps out on the first line.” Listen to the line against the band, pull one layer out, then audition one change at the same loudness. Keep the version that makes the phrase work. PhraseWeave gives an agent the score, isolated parts, listening tests and a way to write the chosen change to a new project.

| Question | First check | What to hear |
| --- | --- | --- |
| Does a melody land late? | `inspect_rhythm_alignment` | Compare the acoustic attack to the intended beat. Preserve pickups and rests. |
| Is the singer too far forward? | `inspect_mix_session` → `inspect_keyed_balance` | Compare lead level and the actual loss across the summed backing. |
| Is the solo helping? | `hear_role` with and without the part | Listen through the handoff to the next line. |
| Did the fix survive export? | `delivery_check` | Reopen the print and editable session. Record what changed and what still fails. |

## Known weaknesses and ongoing research

**Exposed electric guitar is the hardest case.** A convincing isolated decay can still turn into a row of disconnected notes. We are testing repeated picks, string changes, slide timing, muting and phrase endings. Short rhythm parts can disguise these faults. Compare a complete slow line against a version with the lead muted. The public instrument uses synthesized plucks. Advanced recorded-contact experiments depend on absent external recordings.

Piano sustain across harmony changes, breath and attack timing in winds, and vocal distance against a sparse arrangement also need listening tests. Do not interpret a clean meter, a low timing error or a passed review as evidence of human realism. [How to contribute a counterexample](CONTRIBUTING.md).

## Try it with no recordings

Use Python 3.12 and a POSIX shell. The verified desktop target is macOS on Apple silicon with REAPER 7.86. Initial dependency installation needs internet access. The example uses three synthesized parts and takes no user input.

```sh
git clone https://github.com/Lim3277777/PhraseWeave.git
cd PhraseWeave
python3.12 -m venv .venv
.venv/bin/python -m pip install -r scripts/mcp-reqs.txt
.venv/bin/python scripts/demo.py
```

The demo sends a four-bar electric piano, bass and kick sketch over MCP, exports a main RPP, an editable production RPP with muted MIDI guides, MIDI, M4A, score and stems, then checks their overlapping bands. It prints the paths. Open the main RPP first. Run again to create a separate project. For a second mix with actual REAPER render checks, install REAPER at its standard macOS location and run `.venv/bin/python scripts/demo.py --mix`. A pending review at the end is expected.

## Connect an agent

Use the following stdio configuration with absolute paths. Choose an empty dedicated music directory. If omitted, the workspace defaults to `~/Music/PhraseWeave`. Projects live in its `projects` subdirectory. Pass source file names relative to the workspace.

```json
{
  "mcpServers": {
    "phraseweave": {
      "command": "/absolute/path/PhraseWeave/.venv/bin/python",
      "args": ["-I", "-B", "/absolute/path/PhraseWeave/scripts/music_mcp.py"],
      "env": {"PHRASEWEAVE_HOME": "/absolute/path/my-music-workspace"}
    }
  }
}
```

Open [SKILL.md](SKILL.md) as agent instructions. Try “Use PhraseWeave to compare the electric piano with the band over seconds 0–8. Audition the mix without the piano before changing anything.” The catalog has English tool names, bilingual guidance and some Chinese parameter descriptions and output labels. Keep the exact version IDs returned by `versions`.

```sh
.venv/bin/python scripts/client.py versions
.venv/bin/python scripts/client.py production_workflow '{"section":4,"language":"en"}'
.venv/bin/python scripts/verify_portable.py
.venv/bin/python -B -m unittest discover -s scripts -p 'check_*.py'
```

## Scope and privacy

- **Included** — score and phrase editing, synthetic audition voices, timing analysis, local sample ranking, A/B listening, REAPER export and mix checks. See [workflow and dependencies](WORKFLOW.md).
- **Optional** — REAPER for host operations. Specific guitar banks, source separation, pitch models and realistic sample libraries are external. Fixture-dependent tests report skips. No proprietary audio, weights or DAW binaries ship here.
- **Splice** — `find_splice_sounds` searches synced local short WAVs. The agent can choose a candidate for an original line. No account access, downloads or credit spending. [How to audition](WORKFLOW.md#2-choose-a-sound).
- **Trust boundary** — operate on trusted scores in a dedicated workspace. The server runs with your local user permissions. A connected AI client may send returned paths, metadata and audio previews to its provider. Review client permissions before using personal material. Keep media, licenses, credentials and song projects out of commits.

Original code is MIT licensed. See [NOTICE.md](NOTICE.md) for attribution and separate terms.
