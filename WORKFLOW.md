# Studio workflow

Work on one audible decision at a time. Keep the source score, preview and printed mix distinct. Pass `language="zh"` to `production_workflow` for [中文](WORKFLOW.zh-CN.md).

## 1 Choose the input

Use `versions` to identify a project. New writing starts from an empty score. Carry only approved audio and timeline anchors. A branch starts from selected parts. A repair preserves notes, lyric timing, rests and all unrelated layers. Never print a reference backing into a new arrangement without explicit permission.

For `new_project`, supply fixed tempo, meter and `parts`. Note rows are [bar, beat, length in beats, MIDI pitch, velocity], indexed from 1. Audio input preserves the supplied recording, including any backing it contains. Use an isolated vocal when needed. Check breaths, consonants, pickup notes and the final vowel. Document the origin of every external part before a release review.

## 2 Choose a sound

Write down the role, register, attack and space left by the singer. Try a part already in the session. For other colours, search `find_scene_sounds` in the workspace samples directory or `find_splice_sounds` under `~/Splice/sounds`. Set `ARRANGER_SPLICE` to a dedicated absolute alternative. Narrow the query if `truncated` is true. The search ranks up to 120 candidate files by duration and first-second spectral centroid. It cannot infer permission, exact pitch or musical fit. Filename filters omit obvious loops only.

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
3. For a mixed project call `delivery_check` with `version`. Use its `revision` for every record. Each `rounds` entry has `revision, stage, start, end, pass, heard`. Include `timing, arrangement, balance, full_playback, host`. Each `issues` entry has `revision, start, end, problem, change, recheck, resolved`. Use seconds. Play the complete song from zero to its end. An edit invalidates old evidence. Report blockers and repeat after each repair.
4. For `source_policy=voice_only` add `sources` and a full-length `instrumental` review without any vocal returns. Declare scored tracks `new_score`. For audio use `isolated_vocal, vocal_fx, local_clap, cc0_percussion, generated_noise` or documented `original_recording, licensed_sample` with `source_note`. Only authorized reuse permits `authorized_backing` plus a scope note. Check sources independently. A declaration and a digest alone cannot prove provenance. Repetition flags are listening prompts.

### Check timing

Mark pickups, drum entries, vocal phrases and endings on the original recording before scoring. Label kick and snare separately. After export, call `inspect_reference_sync` on the printed tracks. Substitute actual track numbers and times. Check both sides of a transition and use separate windows when the beat or pattern changes.

```json
{"version":"<version>","timing":{"trim":0.1,"drums":[{"kind":"kick","track":2,"start":0,"end":8,"beat":0.5,"anchors":[0.1,2.1,4.1,6.1]}],"phrases":[{"track":4,"start":4,"end":6,"minimum":0.065}]}}
```

- Tracks and windows start at 1. Use project seconds for `start/end`, seconds per reference beat for `beat` and untrimmed recording times for `anchors`. Set `trim` to the seconds cut from the start. Keep reference cues independent of the new score.
- Optionally add `"drum_reference":"drums.wav"` to `timing` and replace anchors with `"exemplar":4.1` for a recurring drum stroke. Add `"voice":{"track":1,"start":0,"end":30,"reference":"voice.wav"}` for a vocal check. Use untrimmed 44.1 kHz mono or stereo WAVs up to ten minutes long in the projects root. Compare individual drum stems and the same vocal take. Remove temporary stems after review and keep them out of Git.
- Compare matches on time and half a beat early or late within 25 ms. Three-second vocal windows report positive lag for a late print. Review absolute offsets over 20 ms and estimated drift over 12 ms. Treat `skipped` as unknown. Only mark sustained `phrases`. The default flags internal near-silence of at least 65 ms. These are screening settings. Reverb can hide gaps. Preserve deliberate syncopation, breaths and rests.
- Pass the same `timing` to `delivery_check` for the mixed version. Use its `revision` and `timing.timing_id`. Include `timing_id` in the `stage=timing` records covering all windows. Explain each flagged number in `review`, for example `"decisions":{"1":"Downbeats agree on both sides. Keep the fill."}`. Fix problems and rerun. Only omit the plan for original work or when no usable reference exists. Document `manual_reason` and what you heard in that round. Manual checks remain unmeasured. In REAPER use Computer Use to verify the path and output, play across each change and return to zero.

## 5 Reproduce the checks

The [demo](scripts/demo.py) uses a real stdio client. `verify_portable.py` isolates the timing example in a temporary directory. The fixture-free tests build synthetic audio. Run optional recorded-contact and pitch tests only with compatible external assets. The checks do not establish musical appeal or imperceptibility.

## 6 Share safely

Keep the public tree separate from your workspace. Submit code, attribution and reproducible synthetic cases. Exclude generated projects, recordings, sample packs, credentials, private notes and personal file paths. Describe the audible result separately from the measured result. See [contributing](CONTRIBUTING.md).
