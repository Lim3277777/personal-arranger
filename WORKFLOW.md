# Studio workflow

Work on one audible decision at a time. Keep the source score, preview and printed mix distinct. Pass `language="zh"` to `production_workflow` for [中文](WORKFLOW.zh-CN.md).

## 1 Choose the input

Use `versions` to identify a project. New writing starts from an empty score. Carry only approved audio and timeline anchors. A branch starts from selected parts. A repair preserves notes, lyric timing, rests and all unrelated layers. Never print a reference backing into a new arrangement without explicit permission.

For `new_project`, supply fixed tempo, meter and `parts`. Note rows are [bar, beat, length in beats, MIDI pitch, velocity], indexed from 1. Audio input preserves the supplied recording, including any backing it contains. Use an isolated vocal when needed. Check breaths, consonants, pickup notes and the final vowel. Document the origin of every external part before a release review.

## 2 Choose a sound

Write down the role, register, attack and space left by the singer. Try a part already in the session. For other colours, search `find_scene_sounds` in the workspace samples directory or `find_splice_sounds` under `~/Splice/sounds`. Set `PHRASEWEAVE_SPLICE` to a dedicated absolute alternative. Narrow the query if `truncated` is true. The search ranks up to 120 candidate files by duration and first-second spectral centroid. It cannot infer permission, exact pitch or musical fit. Filename filters omit obvious loops only.

```sh
.venv/bin/python scripts/client.py find_splice_sounds '{"query":"oud","seconds":0.8,"brightness":"dark"}'
```

Use Splice Desktop to audition, verify the root by ear and check the license. Accept mono or stereo WAV of 0.04–12 s at 8–96 kHz. Use an unmixed draft. Replace both placeholders with the chosen result. Timbre layer times are seconds, and pitch must stay within one octave of the root.

```json
{"version":"<draft ID>","layers":[{"tone":"sample","sample":"<sample>","expected_sha256":"<sha256>","root":60,"db":-28,"notes":[[0.5,0.4,60,80],[1.25,0.5,63,65]]}],"moves":[]}
```

Pass this object to `write_timbre_scene`. Audition with and without the new layer. If no licensed candidate improves the phrase, leave it out. Keep the original WAV and its receipt private. [Sync](https://support.splice.com/en/articles/8652631-where-do-splice-sounds-download-to) · [License FAQ](https://support.splice.com/en/articles/8652642-splice-sounds-licensing-faq)

## 3 Perform and arrange

Start with the pulse and bass. Add chords, a response and silence. Let a returning idea change its ending, register or role. Use `score_view` before `edit_passage`. When notes feel detached, inspect actual attacks and listen across the next downbeat. Preserve intentional separation. Choose one instrumental foreground, then compare with that part muted. Mark any note crossings that still fail when isolated.

Guitar research separates re-picks, hammer-ons, string changes and endings. Test slow phrases with a dry sound before adding distortion. For piano, listen across a pedal change. For winds, check the length of the breath. Strings can hide poor timing with their slow attacks. Use [mix review](docs/MIX.md) before changing parts to compensate for balance.

## 4 Mix and release

1. Compare the same phrase in context, solo and muted. Try the smallest change against the current mix and a second treatment. Match the complete mixes. Inspect vocal prominence, summed dynamic EQ and mono compatibility. Do not infer preference from a graph.
2. `export_reaper` writes a new version. `write_mix_session` takes a complete mix plan and the snapshot from `inspect_mix_session`. It starts from the base tracks, then renders print and editable sessions. Check MIDI readback, paths, decoded AAC and true peaks. Reopen the intended tab, verify no missing media, play through the issue and reset the cursor. Keep unresolved issues open.
3. For a mixed project call `delivery_check` with `version`. Use its `revision` for every record. Each `rounds` entry has `revision, stage, start, end, pass, heard`. Include `arrangement, balance, full_playback, host`. Each `issues` entry has `revision, start, end, problem, change, recheck, resolved`. Use seconds. Play the complete song from zero to its end. An edit invalidates old evidence. Report blockers and repeat after each repair.
4. For `source_policy=voice_only` add `sources` and a full-length `instrumental` review without any vocal returns. Declare scored tracks `new_score`. For audio use `isolated_vocal, vocal_fx, local_clap, cc0_percussion, generated_noise` or documented `original_recording, licensed_sample` with `source_note`. Only authorized reuse permits `authorized_backing` plus a scope note. Check sources independently. A declaration and a digest alone cannot prove provenance. Repetition flags are listening prompts.

## 5 Reproduce the checks

The [demo](scripts/demo.py) uses a real stdio client. `verify_portable.py` isolates the timing example in a temporary directory. The fixture-free tests build synthetic audio. Run optional recorded-contact and pitch tests only with compatible external assets. The checks do not establish musical appeal or imperceptibility.

## 6 Share safely

Keep the public tree separate from your workspace. Submit code, attribution and reproducible synthetic cases. Exclude generated projects, recordings, sample packs, credentials, private notes and personal file paths. Describe the audible result separately from the measured result. See [contributing](CONTRIBUTING.md).
