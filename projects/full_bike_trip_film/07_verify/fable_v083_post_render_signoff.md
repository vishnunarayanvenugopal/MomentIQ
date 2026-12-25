**Verdict: v0.8.3 is a real step up (about 3.8 to 5.5 out of 10 on average), but I can't sign it off as passed.** Its own fail-closed gate failed on visual grounding (`v083_5min_gate_summary.json`), and three narrated moments still play over the wrong picture.

I did not watch the mp4 or hear the audio. Picture findings come from the 16-frame packet, the low-resolution cut-verify sheet and the VLM report; audio findings come from code and telemetry.

## 1. Scorecard

| Subsystem | v0.8.2 | v0.8.3 | What improved | What still limits it |
|---|---|---|---|---|
| Voice dataset / QLoRA | 3.5 | 4.5 | Benchmark with a calibrated speaker gate (x-vector ≥ 0.9653) and WER ≤ 0.15 | Adapter gain is inside the benchmark's own noise band (4.40 / 4.73 / 5.12, noise ~0.5); 3 of 6 moods run at alpha 0 |
| TTS inference / prosody | 4 | 5.5 | Explicit per-beat emotion, at most one time-stretch, raises instead of truncating; all 23 post-VO gaps are positive | F0 drift is 5.4 semitones (was ~5); 5 of 23 lines miss their own mood's F0 range |
| Audio mastering | 5 | 6.5 | Continuous ambience bed, denoise, 3-band ducking, Whisper-aligned captions; −14.02 LUFS / −1.98 dBTP | No audio rubric anywhere; compiler and audio stage disagree on VO lead-in |
| Reframe / stabilisation / intel | 3.5 | 4 | Lens-order root cause diagnosed; stabilised streams on 18 segments | The fix is not applied (`reframe.py:165` is unchanged); 8 timeline clips are 720p / 25 fps exports |
| Story compilation | 3 | 6 | Real compiler: voice-first sizing, frame-grid snap, duration delta 0.001 s | Still 54 hand-typed beats with no retrieval; the mismatches below were authored into the YAML |
| Color / VFX / captions / render | 5 | 6.5 | Grade before VFX, sub-pixel title zoom, sky matte removed, dusk grade | VFX clips are still encoded twice; HUD, disclosure and map text are tiny; night frames very dark |
| Verify / judge | 2.5 | 5.5 | Real VLM gate on rendered frames with exit code 2; verify checks silence, captions and VO overflow | The gate failed, yet the packet and telemetry exist, so they came from a separate stage run; the judge still passes at 4.73 with 5.0 for story cohesion |

## 2. Frame and telemetry verification

| v0.8.2 defect | Status | Evidence |
|---|---|---|
| Caption over map panel (00:53) | Fixed | Cell 8: caption sits below the elevation panel |
| Headless torso (01:15) | Fixed | Cell 11: both riders fully in frame |
| Sunrise title invisible (04:28) | Fixed | Cell 15: "6:45 AM / WAYANAD SUNRISE RELIEF" readable |
| Day-for-dusk (03:02) | Mostly fixed | Cell 12: dark dusk grade, though blue sky and sunlit grass still show |
| Near-black "SEA OF STARS" (03:45) | Improved | Cell 13: title, fire and a person readable; still very dark |
| Empty shop under "her eyes" | Not fixed | Now a man instead of an empty shop (see below) |
| Rolled / bad frame at 00:10 (seg_002) | Not fixed | VLM fails it on all four checks: "Fairy-lit railing, no people visible" |

Remaining issues:

- **`ch2_47` and `ch2_48`:** "Her unspoken dreams shone in her eyes" plays over a man at the shop, and "Chechi's eyes filled with tears" over a man on a road. The VLM passes both because `subjects` is only `[person]` and the prompt is fed the editor's own description, which it echoes back.
- **The packet hides this.** Cell 16, labelled "Chechi's eyes", is mapped to `ch2_45`, and there is no cell for seg_002, seg_047 or seg_048.
- **"seg_014 night tent":** that is packet cell 14, which is seg_038 (`act2_38_tent_wall_wind`). The frame shows a distant campfire with people under "neither of us dared unzip the tent". Not fixed.
- **F0 outliers:** seg_047 ("unspoken dreams") is again the highest line in the film at 190.8 Hz (189 in v0.8.2). Both campfire-intimacy lines (179.6 and 190.8 Hz) miss their own 146–168 Hz target at `storyteller_tts.py:468`, and nothing fails.
- **WPM outliers:** seg_027 is the slowest line (127 WPM) on "panic hit, and I sprinted". Three gritty lines land at exactly 144.2 WPM, which looks like the tempo clamp rather than performance.
- **Cushion:** seg_038 has 0.31 s after the VO against a 0.55 s target. The compiler sizes with a 0.36 s lead-in while `audio.py:867-869` uses 0.62 s after a `breath_silence_cut`.
- **Smaller items:** cells 10 and 15 show no caption mid-VO (worth a look; may be a gap between cues). The "15 FT" elephant label sits on an elephant that looks much further away.

## 3. Drive reprocessing plan

- **Lens order:** the diagnosis holds for what was tested. All 101 local pairs point the same way, with NCC around 0.96–0.99 for the swapped order against −0.36 to 0.08 for the current one.
- **Coverage gap:** the evidence covers Dec 16, 21 and 22 only. Clip #209 (Dec 26), the source of the failing seg_001/002 cold open, is outside that set.
- **Flip risk:** the library mixes clips probed on LRV and on INSV, so a global flip alone would break one group. Roles must be reassigned from content.
- **Disk:** the 30 GiB risk is real. Mode 2's own ledger bottoms out near 10 GB free against an 8 GB floor, before swap from VLM plus Whisper. Its runtimes are extrapolated from 5–52 s micro-benchmarks.

**Recommendation: Mode 1 now, Mode 2 later.** Mode 1 replaces the 720p / 25 fps hero shots and proves the lens fix on 45 clips without touching the disk margin. Mode 2's dense index has no consumer yet, because the compiler does not query one.

Conditions for Mode 1:

1. Commit first. All v0.8.x work is uncommitted or untracked.
2. Apply the hstack fix and check clips #036, #089 and #065 by eye before the batch.
3. Write to a new versioned directory. Overwriting `01_flat_streams` would silently repoint the YAML's 54 hand-picked windows at other hemispheres.
4. Start with the 38 local clips (24.9 GB, no download). The 7 remote clips need `gdrive` authentication.
5. Settle the frame-rate policy. The compiler only accepts a 30.0 fps grid (`v083_declarative_compiler.py:668-669`), while masters are 29.97 and 25.

Expect roughly 2.5–3 hours end to end rather than 41 minutes, once intel, repointing and re-render are included (my estimate). Run Mode 2 chapter by chapter once there is an external SSD.

## 4. Surgical fixes

I have read-only tools here, so none of these are applied. Each is a few minutes of editing plus a re-render.

1. **Make the gate honest** (`src/vidx/m09_judge/visual_grounding.py`):
   - Line 169: delete the `The editor's description of the moment: ...` sentence, so the story check compares the frame to the narration only.
   - Line 181: change `true ONLY if horizon and people are upright` to "true unless clearly rotated; true if too dark to tell".
   - Expected effect: the three likely night false positives (seg_029/034/035) clear, and seg_047/048 start failing, which is correct.

2. **The "her eyes" beats** (`configs/story_v083_first_5min.yaml`):
   - Line 846: change `emotion` to `hushed_wonder_tension`, which measures 141–159 Hz in this film.
   - Line 844: either rewrite the line so it does not point at her eyes, or re-source lines 839-841 to footage where she is visible and set line 850 to `[woman]`. Candidates I have not viewed: `fs_a_8928943247` `rear_right`, or `front_pov` around 21–35 s. A third `front_pov` window trips the judge's same-angle rule (`edit_judge.py:207-217`).
   - Lines 853-882: put `ch2_49` (the embrace, Chechi in frame) before `ch2_48`. Move `vo`, `vo_span: 2` and `breath_sec: 1.35` (859-861) onto it, and keep the `xfade_fade` (878-879) on whichever beat ends up last.

3. **Railing tail** (same YAML, `cold_02`):
   - Line 116: `out_sec: 11.0`. Line 128: `window_limits: [8.0, 11.2]`.
   - The police cutaway absorbs the rest with about 0.16 s to spare.
   - I could not see whether people are still in frame at source 11.2 s, so the VLM must re-judge it.

Two things I would not do in five minutes:

- **seg_038 (lines 687-701):** it needs a real tent-wall or dark-exterior source chosen by eye. The VO is too long for `act2_39` to carry alone.
- **`edit_judge.py:270`:** switching the night test to the median would lift the judge from 4.73 to about 4.91. That would be score-chasing, because frame 1 really is soft.
