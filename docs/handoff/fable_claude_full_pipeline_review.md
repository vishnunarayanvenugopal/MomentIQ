# VidX / MomentIQ v0.8.2 review

**Verdict:** the film is carried by a well-written, hand-authored script. The pipeline around it is mostly declared intelligence that is switched off, bypassed, or scored by a judge that cannot see the defects. In the 16-frame packet, 6 of 16 frames have a visible defect, while the judge scored story cohesion 5.0 and caption/VFX craft 5.0.

**Limits of this review:**
- I read code and JSON plus the one storyboard image. I did not hear the audio or watch the video, so audio claims are inferred from code and telemetry arithmetic.
- Two listed files do not exist. `m04_edit/edit.py` is actually `src/vidx/m04_director/` (`director.py`, `story_film.py`, `full_trip_odyssey.py`). `m06_render/captions.py` does not exist; captions live in `render.py:63` and `audio.py:107`.
- I read `director.py:380-662` only. `story_film.py` and `full_trip_odyssey.py` were skimmed by function map and grep, and the plan JSON by key fields.

## 1. Executive scorecard

| Subsystem | Score | One-line reason |
|---|---|---|
| Voice dataset and QLoRA training | 3.5 | One 21-minute tech talk, speed baked in with `atempo`, train/inference mismatch, no evaluation for the 1.1x adapter |
| TTS inference, prosody, emotion | 4 | "Emotion" is EQ, gain and keyword matching; the take selector maximises pitch variance |
| Audio mastering, dialogue, music | 5 | Loudness targets met (−14.03 LUFS, −2.18 dBTP); ambience pumps at every cut, no denoise, captions not aligned to speech |
| 360° reframe, stabilisation, scene intel | 3.5 | One static keyframe per clip, gyro located but unused, roles named by yaw rather than content |
| Story compilation, pacing, alignment | 3 | Editor is a 1,222-line scratch script outside the repo; m03 outputs are not consumed |
| Color, VFX, captions, render | 5 | Solid plumbing; grade applied on top of burned-in titles, layout collisions, unreadable HUD text |
| Verify and judge loop | 2.5 | Vision-language model (VLM) gate disabled and tautological; judge scores are issue counts; failure does not stop the pipeline |

## 2. Deep Audit 1 — voice and audio

### Dataset and QLoRA
- **Single register.** The whole dataset is one calm explainer video (`train_vishnu_11x_full_pipeline.py:53`). No adapter can produce hushed, exhausted or tearful delivery it never heard from this speaker.
- **Speed baked into targets.** `atempo=1.10` is applied before training (L53), so time-stretch artifacts are what the model learns to reproduce. Inference then adds a WPM clamp of 0.84–1.14 (`storyteller_tts.py:1028-1044`) and a fit stretch of up to 1.06 (L1254-1326). That is three stacked time-stretches.
- **Train/inference format mismatch.** Training uses x-vector-conditioned non-ICL samples (`train_vishnu_12x_qwen3_qlora.py:125-169`); inference uses ICL with reference audio codes. The adapter is never trained in the conditioning it is deployed in.
- **Alpha mismatch.** Trained at alpha 32 (scale 2.0), deployed at alpha 14 (scale 0.875), per L411-418. Running at 44% of the learned delta is a sign the full-strength adapter was unstable, patched by ear.
- **Weak model selection.** The validation set is 4–8 utterances, the best checkpoint is step 75, and validation loss moves 4.10 to 3.69. With 10.45M trainable parameters on roughly 15–19 minutes of audio, that selection is noise.
- **Reference leakage.** The 6 ICL reference clips are added to the training set (L331-332), so at inference the prompt is a memorised sample.
- **No evidence it helps.** The 1.1x pipeline has a single sanity line (L422-436); no WER or speaker-similarity A/B against plain ICL. The speaker filter is MFCC-centroid cosine ≥ 0.972 (L187), not a speaker-verification model.
- **Architecture choices.** `start_layer=12` is defensible, since the upper talker layers carry prosody and timbre. `loss_cb0 + 0.45 * loss_cp` on 24 subsampled frames is an untested constant.
- **Bugs.** A wasted forward pass at 12x L187-188 roughly doubles step cost. The validation `if` at L419 sits outside the inner loop, so the 1.2x script validates once per epoch.

### The emotion-reference domain mismatch
This is the root cause of flat acting.
- **Selection is acoustic, not emotional.** The six references are chosen by F0 and dynamic-range statistics from the same tech talk (L229-245), then "sculpted" with EQ and `atempo=0.94–0.96` (L247-254).
- **The content is wrong.** "Hushed wonder" is "Psychology, human behavior, health and some of my personal priorities as well." "Warm gratitude" is "So this video is about my current perspective…". ICL copies the prosody of its prompt, so every mood inherits explainer cadence.
- **Telemetry confirms it.** "Hushed" beats sit at F0 152–170 Hz with 9.5–13.3 semitone span; euphoria sits at 175 Hz and 13.7 semitones. Only "gritty" separates (143–150 Hz, 5–7 semitones).
- **Timbre drift.** Median F0 wanders from 143 to 190 Hz across beats, about 5 semitones, which reads as different takes or speakers.
- **Hand edits.** Two manifest entries lack the span fields the script writes, so the manifest no longer matches the script's output.

### `storyteller_tts.py`
- **Keyword hijack (L348-398).** Ordered substring matching: `"tea"` matches "steaming"; `"full"` matches "beautiful" and "carefully"; `"police station"` maps to euphoria. Result: seg_002, the drunk-stranger breakdown, is read as `open_road_euphoria`. seg_040, the "unspoken dreams" line, gets the campfire mood and the highest pitch in the film (189 Hz).
- **Per-sentence reference switching (L913-934).** Mood is re-inferred per sentence, so the ICL reference and its EQ change inside one beat.
- **Take selector rewards the wrong thing (L986-993).** `p_score = span_st + 1.35*std_st + 0.18*dyn_db − …` picks the most animated of two takes. It rewards octave errors and has no clarity, speaker-similarity or mood-fit term. It is backwards for hushed and gritty lines.
- **Emotion as gain (L997-1007).** Multipliers of 0.83–1.06 are then flattened by single-pass `loudnorm` and the compressor downstream.
- **Clarity gate fails open (L547-573).** Bag-of-words at 55% with whisper-small, returning `True` on any exception.
- **Silent fallbacks.** The adapter attach swallows exceptions (L632-706) and a cache hit always labels the output as QLoRA (L878). The Chatterbox branch uses 1.2x references and a `vishnu_1.2x` label even in 1.1x mode (L1058). You cannot currently prove which engine voiced a beat.
- **Breaths and pauses.** Trimming at −44 dBFS removes natural breaths (L526-544); pauses are filled with seeded white noise (L576-588, L1018). `split_into_expressive_breath_clauses` (L481-523) is dead code.
- **Truncation.** After the 1.06 cap, overflow is cut with `-t` and a fade. By telemetry arithmetic, seg_007 (10.58 s VO in a 9.43 s clip) loses about 1 s, and seg_033 and seg_040 are at or over the limit. The builder's comment says the voice "NEVER touches a cut" (L1031), but its source-length clamp (L1079-1081) breaks that and also shifts hand-picked in-points. Needs a listen to confirm.

### Unlocking real acting, at $0
1. **Record real references (20 minutes, DJI Mic, quiet room).** Three or four lines per mood in the true register, with exact transcripts, at native pace. This beats every model change below.
2. **Performance-guide track for the 5–6 hero lines.** You perform the line, or a sibling line in that emotion, and it becomes that beat's ICL reference. For the hero film itself, simply using your real recording for those lines is the honest best option.
3. **Field-emotion references.** `_CREATOR_MOOD_REFS` (L238-302) already point at DJI clips but have `ref_text=None`, so they bypass ICL. Harvest clean 6–10 s windows using `analyze_audio_forensics` SNR and wind gating, transcribe them, and they become usable.
4. **Mood-target take selection.** Reject on WER and speaker similarity, then choose the take nearest a per-mood target (F0 median, span, WPM, energy) measured from the real references. Use 4–6 takes for hero lines and add a chapter-level F0 anchor.
5. **Chatterbox A/B.** The current dial is narrow (exaggeration 0.64–0.76, L224-234). Test 0.3–1.0 on real references before investing more in QLoRA. Check the current mlx-audio docs for what style controls the Qwen3 clone path exposes; I did not verify that.
6. **Retrain only if a benchmark says so.** Native speed, several videos plus field speech, ICL-format samples, deployed at the trained scale.

### `audio.py`
- **Ambience pumps.** Each clip's ambience fades in and out up to 0.42 s at every cut (L477-510), and the stems are butt-joined (L589-598). There is no continuous bed.
- **Dialogue is undenoised.** The chain is highpass, lowpass, compressor, `loudnorm` (L387-416). The wind and SNR forensics in m03 are never consulted. The dialogue "ambience" is a band-passed copy of the dialogue itself at −22 dB (L454-475), which only adds comb filtering.
- **J-cuts are unreachable.** The path needs `audio_pre_lap_sec ≥ 0.15` (L418-452). `director.py:614` sets it; the v0.8.2 builder never does, and every clip in the plan has 0.0.
- **Captions are not aligned.** VO captions are spread by character count (L107-164). Dialogue captions are split at the word midpoint and shown at 50% of clip time (builder L1088-1112). Neither uses Whisper word timestamps, which you already run.
- **Ducking is crude.** The "3-band" split uses plain 12 dB/oct `lowpass`/`highpass` (L613-630), not a phase-coherent crossover. The key is the full vox bus including wind noise at threshold 0.018, so noise holds the music down. Release is 820–860 ms and the ambience bus is not ducked.
- **Music.** Per-movement single-pass `loudnorm I=-18.5` (L213-338) pumps and flattens the swells the cues ask for. Crossfades ignore beats and key. A `swell:X` cue after `X` crossfades the track with itself from a new offset.
- **No Foley layer.** Muted clips are digital silence.
- **Side effect.** The audio pass rewrites the plan JSON (L573-587), so reruns are not idempotent.

## 3. Deep Audit 2 — 360° video, story and edit

### Reframing and stabilisation
- **Static camera.** `_extract_flat_clip` uses only `recipe.keyframes[0]` (`reframe.py:342-399`), and recipes are `locked_angle` with a single keyframe (L565-580). There are no pans, tracking or reveals.
- **Lens inversion: likely root cause, unverified.** Probing runs on the LRV proxy as single-stream dfisheye, while extraction uses the master as dual-stream `hstack` (L431-441). If lens order differs, yaw 0 on the proxy is yaw 180 on the master. This is a ten-minute test: extract yaw 0 from both at one timestamp and compare.
- **Roles are yaw names, not content.** `view_role` is the compass direction (`reframe_presets.yaml:24-72`). "Front" depends on mount orientation, which changes between stick, handlebar and chest. The fix is content-relative roles: forward from optical-flow focus of expansion, selfie from face detection. Evidence:
  - seg_012 is a `front_pov` file labelled `rear_selfie`.
  - `rear_selfie` clips are described as sheep, terraces and forest road.
  - At 01:15 the frame is a torso with the head cropped off.
- **Horizon lock is a label.** `horizon_lock=True` is set but `estimate_horizon_roll_deg` (L54-80) is never called. The 00:10 frame is visibly rolled.
- **Scoring is low-level.** `score_frame_bgr` (L83-159) uses sharpness, entropy and skin fraction on one 320×180 frame per window. The atlas has no object detector, so "wildlife" can never ground (`spatial_atlas.py:194-199`).
- **Stabilisation is at the wrong stage.** `stabilize_clip_2pass` (`stabilize.py:569-746`) does 2D affine on an already rectilinear crop. It costs a 7.5% crop and mirrors edges, and cannot fix rotational shake. The builder blacklists three clips for exactly this (L152-167). The IMU trailer is parsed (L29-66) and never used.

### VLM grounding
- **Disabled and tautological.** The builder passes `use_vlm=False, auto_fix_sibling_angles=False` (L1177-1178). In that mode `score_single_frame` returns all-true (`visual_grounding.py:111-112`), so `passed_visual_grounding` can only fail on pillarboxing.
- **Hard-coded success string.** The builder then prints "(39/39 upright 16:9)" as a literal (L1181) for a 44-clip plan.
- **Design gaps even when enabled.** It checks one midpoint frame of the source, not the render. The parse fallback defaults to pass (L66-79). The sibling swap rewrites filenames by role (L157-162), which fails for `_stab` files and mislabelled roles.
- **Consequence.** seg_040 narrates "…shining in her eyes" over an empty shopfront. `expected_visual_subjects` is populated on every clip and checked by nothing.

### Story and edit engine
- **The editor is a script.** About 44 hand-typed dicts (builder L374-1008) with absolute paths across two projects, hand-typed in/out, grades and HUD coordinates. It lives in the Antigravity scratch directory, outside git.
- **The in-repo engine is the same pattern.** `_odyssey_beats_spec` spans `full_trip_odyssey.py:206-1481`. The generic `compile_edit_plan` is a round-robin over roles with uniform bar-length clips, capped at 18 (`director.py:450-486`).
- **m03 is audit-only.** `story_essence.py` is schemas plus a keyword detector. `multimodal_enrichment.py` computes pacing tiers of 2.6–7.5 s, peak windows and action/reaction pairs (L724-1253). The builder ignores all of it.
- **Pacing.** 44 shots in 344 s gives a mean of 7.8 s; most shots are 6–12 s, and 39 of 44 transitions are hard cuts on sentence ends.
- **Reuse.** Five sources are used twice; the judge cannot see non-adjacent reuse.
- **Synthetic plates presented as real.** An AI-generated image is stamped "6:52 AM · BENGALURU HIGHWAY" and described as "real riders"; another is "EXHIBIT #360 · POLICE DESK". In a documentary this is a credibility risk, and YouTube expects disclosure of realistic synthetic content. Label them as reconstructions or cut them.

## 4. Deep Audit 3 — color, VFX, captions, render, gates

### `color.py`
- **The four looks are near-identical.** Chromatic shifts are at most ±0.014 (L129-165) on a 1.05–1.07 contrast curve. The work that matters is exposure and white-balance matching, which is missing.
- **Probe blind spots.** Two frames at 30% and 70% produce one static filter per clip (L195). Hard thresholds (`p02 ≥ 34`, L263) mean adjacent shots of one scene can land on opposite sides and pop at the cut.
- **No cross-cut matching.** The white-balance nudge has a dead zone of −11 to +19 Lab-b and a ±0.045 cap (L276-282). The judge found jumps of +18.95 and −17.95 that this cannot correct. The estimate is a gray-world mean, so foliage or a blue shutter reads as a cast.
- **No dusk grade.** `twilight_astro_indigo` is a toe curve plus denoise, with no exposure pull or cooling. A daytime check-post clip graded "twilight" stays daytime. At 03:02 "spinning horror stories" plays over noon sun.
- **Night handling.** Shadows below 3% are scaled by 0.82 (L147-151), `hqdn3d` is added (L256), and saturation is cut to as low as 0.35 on high-saturation frames (L292-294), which removes firelight warmth. The 03:45 frame is near-black with a small fire and no stars under "SEA OF STARS"; the judge measured lap 5.85 there.
- **Grade order bug.** The grade is built from, and applied to, the VFX-composited clip (`render.py:277`). Titles and HUD get LUT, sharpen and temporal denoise. The dark route-map card probably trips the underexposure branch (L271-273) and gets a gamma lift; I did not confirm that from the filter graph.

### `vfx.py`
- **Depth titles disappear.** Text alpha is multiplied by a luminance sky matte with a fixed horizon prior and per-frame percentile threshold (L133-151). Over dark trees the title is erased: "WAYANAD SUNRISE" at 04:28 is nearly invisible.
- **Only people are segmented.** The docstring claims tents and trees; the mask is person-only (L88-130).
- **Flicker.** Smoothing is a one-pole filter with 0.28 memory (L287-289) on a 384×512 mask, and the matte threshold moves with exposure.
- **Zoom jitter.** The font is re-instantiated per frame at `int(round(px * scale))` (L291-293), so the zoom stair-steps and re-centres.
- **Pin tracking.** The anchor is a hand-typed `anchor_xy`; tracked points decay and re-seed wherever the smoothed point drifted (L464-479).
- **Type too small.** Dossier and map body text is 19–21 px at 1080p (L898-899, L1000). Aim for at least about 3.3% of frame height for phone viewing.
- **Freeze-pop sync risk.** `subject_pop_freeze_cutout` inserts a 1.35 s hold (L654-737) while audio is mastered from the continuous source. On a dialogue clip, lip-sync is off by the hold afterwards.
- **Generation loss.** VFX clips are encoded twice with libx264 before the final VideoToolbox pass (L163-222); stabilised clips have one more.

### Captions and `render.py`
- **Collisions.** Captions sit at a fixed 0.87 of height (L135). They collide with the map's elevation panel at 00:53 and sit over handlebars and mirrors at 01:36 and 01:58.
- **Caption plumbing.** Every cue is a full-frame PNG input with its own `overlay` (L317-326). This will not scale to 22 minutes; use one ASS track or one pre-rendered alpha overlay.
- **Timeline drift.** Clips are chained by pairwise `concat`/`xfade` with offsets from nominal durations (L296-314), while each clip is quantised by `fps=30`. Audio is sample-accurate, so video drifts against it; worst case is about 33 ms per clip. Snap all in/out points to the frame grid at plan time. Also confirm sources are 30.00 fps rather than 29.97.
- **Chunking is sound.** Cut-aligned chunks of 14 or more clips with stream-copy concat (L405-483) is the right shape for long form.

### Verify and judge
- **`verify.py`.** Silence events are counted but never become defects (L116, L124-132). Duration tolerance is 0.6 s (L125). Black detection needs 99.8% black pixels (L33). There are no checks for VO truncation, caption timing or freeze frames.
- **`edit_judge.py`.**
  - Scores are `5 − k × issues` (L184-193).
  - Caption/VFX craft is `3.6 + 0.35 × modes used` (L190-192), so seven modes score 5.0 regardless of quality.
  - Story cohesion only looks for camera-junk strings.
  - Chronology only compares consecutive clips of the same file (L78).
  - The density check is a no-op here, because the builder's `stream_id=f"stream_{seg_id}"` never matches the manifest (L63-66).
  - It samples one frame per clip (L139).
- **No gate.** `passed_cinema_bar` was false at 4.18, and the builder printed the result and shipped (L1213).

## 5. Prioritised action plan

### Tier 1 (P0) — v0.8.3 five-minute cut
Each agent owns separate files so they can run in parallel.

| Agent | Files | Work |
|---|---|---|
| A. Timeline | builder beats / plan | Fix the six visible defects: seg_040 empty shop, 01:15 torso, 03:45 black frame, 03:02 day-for-dusk, 04:28 title and framing, 00:10 rolled frame. Correct role labels. Remove the five reuses. Split the five holds over 11 s. |
| B. TTS correctness | `storyteller_tts.py` | Make explicit `scene_emotion` authoritative and delete the keyword matcher. One reference per beat. Replace `p_score` with mood-target selection. Fail-closed per-sentence WER. One time-stretch at most. Never truncate; raise instead. Log the engine actually used. |
| C. Mix | `audio.py` | Continuous cross-faded ambience bed. Denoise dialogue (`arnndn` or `afftdn`) driven by m03 wind flags. `acrossover` for the band split. Duck ambience. Static gain instead of per-movement `loudnorm`. Whisper word-timestamp captions. Stop mutating the plan. |
| D. Gates | `m07`, `m09`, builder tail | Run the VLM on rendered frames at 10/50/90% against `expected_visual_subjects` and the VO line. Fail closed on parse errors. Remove the hard-coded print. Add VO-overflow and silence defects. Exit non-zero when the bar is missed. |
| E. Picture | `render.py`, `color.py`, `vfx.py` | Grade before VFX compositing. Add caption safe zones that know about VFX panels and faces. Scale titles by affine, not font size. Raise HUD type size. Add a real dusk preset and stop desaturating fire. |
| You | 20 minutes | Record the emotional references and the hero lines. |

If only one day is available: the six frame fixes, the VLM gate, explicit emotions with real references, the ambience bed, and aligned captions.

### Tier 2 (P1) — voice and audio
1. **Benchmark harness first.** Twenty held-out film lines; base ICL against QLoRA at alpha 0, 8, 14, 24 and 32; WER, a real speaker-verification similarity, F0 statistics, and a blind listen. Delete the adapter if it does not win.
2. **Reference library.** Studio and field references per mood with transcripts, plus per-chapter F0 anchors.
3. **Performance-guide ICL** for hero lines, and the Chatterbox A/B on the same references.
4. **Retrain only if step 1 justifies it.** Native speed, 60–90 minutes across sources, ICL-format samples, larger validation set, saved history.
5. **Sound design.** Beat and downbeat tracking so cuts and crossfades land on the grid. Diegetic camera audio as Foley with a wind gate. J/L-cuts set by the compiler. Real room tone and kept breaths.

### Tier 3 (P2) — the 22-minute, 200-clip film
1. **Stabilised sphere as the master.** Either FlowState equirect exports from Insta360 Studio, or gyro-based stabilisation from the trailer you already parse. Gyroflow is the open-source candidate; I did not verify X5 support. This retires `stabilize.py`.
2. **Keyframed virtual camera.** Per-frame yaw, pitch, roll and FOV splines from the sphere, driven by direction-of-travel, face and subject tracks. A calibration unit test per camera model locks lens order.
3. **Shot index.** VLM captions and tags plus local image-text embeddings per 2 s window per angle, with quality metrics, time of day and location. This runs at ingest, not at audit.
4. **Declarative story file.** Chapters and beats carrying intent, narration, emotion, required subjects, time of day and pinned dialogue. Human choices become `pin` entries in data, with relative paths, in git.
5. **Compiler and solver.** Synthesize VO first so picture conforms to voice. Retrieve candidates by embedding and constraints. Solve the assignment with costs for relevance, reuse, Lab continuity, angle diversity and pacing tier (dynamic programming or OR-tools). Emit frame-quantised plans.
6. **Mandatory gates.** Grounding, shot-match deltas, VO fit, caption alignment and A/V drift each block the render. The judge should be calibrated against your own ratings of a labelled defect set before its score is trusted.
