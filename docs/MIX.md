# Is the singer sitting above the band?

[中文](MIX.zh-CN.md) · [Workflow](../WORKFLOW.md)

A few syllables may be too strong, a competing group may duck too far, or the arrangement may simply leave space. Test these separately on the same verse entrance, dense chorus and exposed transition.

1. **Solo, mute, restore.** Mark the lead, doubles and vocal returns. Keep the entire line and the next attack. `inspect_mix_session` computes stereo 100 ms windows every 50 ms. `review_at` locates the smallest lead-to-bed difference. `dominant_at` identifies a window near the 90th percentile. Low overlap calls for checking the silence. Entirely nonoverlapping bands are omitted.
2. **Isolate the fader.** Start with an independent lead bus and change only its `fx.trim`. In this engine the key reads the track after the ride and before bus processing. Moving a ride can also change how far the backing retreats. Keep the baseline.
3. **Measure the bed.** In a saved mix, call `inspect_keyed_balance` with the lead as `key`, the other vocal track numbers in `exclude` and a window up to 12 seconds. The engine warms the detectors, holds compression, faders and static cuts fixed, and bypasses keyed dynamic EQ in memory. It measures the summed band before mastering. A positive value means attenuation. Phase cancellation can produce negative values.
4. **Listen under control.** Match the loudness of entire excerpts, preserving internal balance. Include AA or BB catches. Ask separately whether there is a difference, which words are clear, and which take you prefer. Confirm on speakers, in mono and quietly. The short-window analysis is not a LUFS reading. This preference exercise has no claim to laboratory double-blind validation.

### Reproducible test

`.venv/bin/python -m unittest discover -s scripts -p 'check_workflow.py'`

Two equal, in-phase 2 kHz sources reduced by 2 dB each produce a 2 dB change in their sum. Check the return to baseline after the key stops. A second test switches the target from half to twice the bed amplitude and verifies that both listening cues are returned. These fixtures exercise arithmetic. A real voice, diffuse reverb and competing notes require listening.

### Reading and implementation

- [Vocal processing, Sound On Sound](https://www.soundonsound.com/techniques/vocal-processing) and [group masking research](https://arxiv.org/abs/1803.09960) inform the separation of level and masking experiments.
- [ITU BS.1770](https://www.itu.int/rec/R-REC-BS.1770-5-202311-I/en) and [EBU Tech 3341](https://tech.ebu.ch/docs/tech/tech3341.pdf) provide context for loudness. The export meter uses FFmpeg ebur128. Band calculations live in [mix_audit.py](../scripts/mix_audit.py).
- Compare the host-control approach in [ReaMCP](https://github.com/danielkinahan/ReaMCP) and [REAPER DAW MCP](https://github.com/shvaykovski/reaper-daw-mcp-server). Here edits normally produce a separate score or render. Active-tab controls inspect and cue the selected project.
