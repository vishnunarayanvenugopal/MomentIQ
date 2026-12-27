# Claude Fable — End-to-End VidX / MomentIQ Pipeline Review (`v0.8.2`)

> [!IMPORTANT]
> **Reviewer:** Claude Code `v2.1.352` (`--model fable --effort high`) · **Scope:** End-to-end audit of `1.10x` voice dataset & QLoRA training, `storyteller_tts.py`, `audio.py`, `m01`–`m04` 360° reframe/stabilize/intel/director modules, `m06` Color Grading 3.0 & 2.5D VFX, `m07`/`m09` verification & judge gates, and rendered storyboard [v082_16frame_judge_packet.jpg](file:///Users/vishnunarayanvenugopal/Desktop/VidX/projects/full_bike_trip_film/07_verify/v082_16frame_judge_packet.jpg).
> Raw output also archived in workspace at [fable_claude_full_pipeline_review.md](file:///Users/vishnunarayanvenugopal/Desktop/VidX/projects/full_bike_trip_film/07_verify/fable_claude_full_pipeline_review.md).

**Verdict:** The film is carried by a well-written, hand-authored script. The pipeline around it is mostly declared intelligence that is switched off, bypassed, or scored by a judge that cannot see the defects. In the 16-frame packet, 6 of 16 frames have a visible defect, while the judge scored story cohesion `5.0` and caption/VFX craft `5.0`.

**Limits of this review:**
- Reviewed code, JSON manifests/telemetry, and the 16-frame rendered storyboard image (audio claims are derived from code paths and telemetry arithmetic rather than direct waveform playback).
- Module layout notes: edit compilation lives in `src/vidx/m04_director/` (`director.py`, `story_film.py`, `full_trip_odyssey.py`) plus the scratch builder script; caption generation & rendering live in `audio.py:107` and `render.py:63`.

---

## 1. Executive Architecture Scorecard

| Subsystem | Score (`/10`) | One-Line Root-Cause Diagnosis |
|---|---:|---|
| **Voice Dataset & QLoRA Training** | **3.5** | One 21-minute tech talk, speed baked in with `atempo=1.10`, train/inference conditioning mismatch, no held-out benchmark for the `1.1x` adapter |
| **TTS Inference, Prosody & Emotion** | **4.0** | "Emotion" is EQ, gain, and substring keyword matching; the take selector blindly maximises pitch variance |
| **Audio Mastering, Dialogue & Music** | **5.0** | Loudness targets met (`-14.03 LUFS`, `-2.18 dBTP`); ambience pumps at every cut, no dialogue denoise, captions not word-aligned |
| **360° Reframe, Stabilisation & Scene Intel** | **3.5** | One static keyframe per clip, gyro trailer parsed but unused, roles named by fixed yaw rather than visual content |
| **Story Compilation, Pacing & Alignment** | **3.0** | Editor is a 1,221-line scratch script outside git; `m03` multimodal enrichment outputs are not consumed |
| **Color Grading 3.0, 2.5D VFX, Captions & Render** | **5.0** | Solid plumbing; color grade is applied *on top of* burned-in VFX titles, caption/map layout collisions, small HUD text |
| **Verification & Automated Judge Loop** | **2.5** | VLM grounding gate disabled and tautological; judge scores are formulaic issue counts; failure does not halt shipping |

---

## 2. Deep Audit 1 — How We Trained Voice & Synthesize Audio

### A. Dataset & QLoRA Training (`train_vishnu_11x_full_pipeline.py`, `train_vishnu_12x_qwen3_qlora.py`)
- **Single acoustic register:** The entire training corpus is one calm tech-explainer video (`train_vishnu_11x_full_pipeline.py:53`). No LoRA adapter can invent hushed dread, exhausted desperation, or tearful gratitude it never observed from this speaker.
- **Triple-stacked time-stretching:** `atempo=1.10` is baked into the training targets (`L53`), teaching the model WSOLA time-stretch phase artifacts. Inference then adds a WPM clamp of `0.84–1.14` ([storyteller_tts.py](file:///Users/vishnunarayanvenugopal/Desktop/VidX/src/vidx/m05_audio/storyteller_tts.py#L1028-L1044)) and a clip-fit stretch up to `1.06` (`L1254-1326`) — three stacked time-stretches.
- **Train/inference conditioning mismatch:** Training uses x-vector-conditioned non-ICL samples (`train_vishnu_12x_qwen3_qlora.py:125-169`), whereas inference uses ICL with reference audio codes. The adapter is never trained in the conditioning mode it runs in.
- **Alpha instability (`32 -> 14`):** Trained at `alpha=32` (`scale 2.0`), deployed at `alpha=14` (`scale 0.875`). Running at 44% of the learned delta indicates the full-strength adapter degraded prosody/stability and was dialed back by ear.
- **Small validation set & reference leakage:** Validation is 4–8 utterances (best checkpoint step 75, val loss `4.10 -> 3.69` on `10.45M` trainable parameters over ~10–15 min of audio). Moreover, the 6 ICL reference clips are injected into the training set (`L331-332`), so inference prompts are memorised training examples.
- **Missing A/B proof:** No held-out WER or neural speaker-verification A/B comparing `alpha=0` (base Qwen3 ICL) vs `alpha=8/14/32` QLoRA (filtering used MFCC-centroid cosine `>= 0.972`, not a speaker-verification embedding).
- **Training script bugs:** A redundant forward pass in the `1.2x` trainer (`L187-188`) doubles step compute, and the validation `if` (`L419`) sits outside the inner batch loop.

### B. The Emotion-Reference Domain Mismatch (Root Cause of Flat Acting)
> [!WARNING]
> **Why emotional acting still feels constrained:** In-Context Learning (ICL) copies the prosodic cadence of its reference prompt. Because all 6 prompts in [exp_manifest_1_1x.json](file:///Users/vishnunarayanvenugopal/Desktop/VidX/assets/voice_refs/creator_youtube_1_1x/exp_manifest_1_1x.json) are calm tech-explainer sentences sculpted only with EQ and `atempo=0.94–0.96`, every scene inherits calm explainer cadence.

- **Wrong semantic content in prompts:** `"hushed_wonder_tension"` is prompted with *"Psychology, human behavior, health and some of my personal priorities as well."* `"warm_smiling_gratitude"` is prompted with *"So this video is about my current perspective..."*
- **Telemetry proof ([v082_beat_pitch_story_telemetry.json](file:///Users/vishnunarayanvenugopal/Desktop/VidX/projects/full_bike_trip_film/07_verify/v082_beat_pitch_story_telemetry.json)):** `"hushed"` beats sit at `F0 = 152–170 Hz` (`9.5–13.3 st` span), nearly indistinguishable from `"euphoria"` (`175 Hz`, `13.7 st`), while median F0 drifts `143 -> 190 Hz` (~5 semitones) across beats.

### C. `storyteller_tts.py` Inference & Prosody Bugs
- **Substring keyword hijack ([storyteller_tts.py](file:///Users/vishnunarayanvenugopal/Desktop/VidX/src/vidx/m05_audio/storyteller_tts.py#L348-L398)):** Ordered substring matching causes `"tea"` to match `"steaming"`, `"full"` to match `"beautiful"`/`"carefully"`, and `"police station"` to map to `open_road_euphoria` (making `seg_002`'s midnight cliff crisis read as cheerful daytime euphoria, and `seg_040`'s tender Chechi tribute spike to `189 Hz`).
- **Mid-beat reference switching (`L913-934`):** Re-inferring mood per sentence switches ICL reference WAVs and EQ chains mid-thought.
- **Inverted take selector (`L986-993`):** `p_score = span_st + 1.35*std_st + 0.18*dyn_db - ...` always picks the higher-variance take — rewarding octave glitches, missing WER/speaker-similarity terms, and actively sabotaging hushed/exhausted intimacy.
- **Gain-based "emotion" erased downstream (`L997-1007`):** Multipliers (`0.83–1.06`) are immediately normalized away by single-pass `loudnorm` and compression.
- **Chopped breaths & synthetic noise pauses (`L526-544`, `L1018`):** Trimming at `-44 dBFS` cuts natural inhalations and fills pauses with seeded white noise; `split_into_expressive_breath_clauses` (`L481-523`) is dead code.
- **Silent VO truncation (`L1254-1326`):** Overflow past `1.06x` is cut with `-t` and faded — clipping ~1.0s off `seg_007` (`10.58s` VO inside `9.43s` net clip) when the builder's source-length clamp (`L1079-1081`) shrinks clips.

### D. Unlocking Real Acting at \$0
1. ** Option 1 (Highest ceiling — 20 min DJI Mic recording):** Record 3–4 short lines per mood in your real emotional register (or perform the 5–6 hero lines directly as performance-guide tracks / live VO).
2. **Option 2 (Zero-recording immediate upgrade — Field-Emotion ICL Bank):** `_CREATOR_MOOD_REFS` (`L238-302`) already has real DJI Mic field recordings (`assets/voice_refs/creator_dji_mic/`) that currently bypass ICL because `ref_text=None`! Transcribe & harvest clean 6–10s high-SNR DJI Mic field windows from the trip itself so ICL conditions on genuine lived outdoor emotion.
3. **Mood-target take selection + Chatterbox A/B:** Score 4–6 candidate takes by distance to each mood's target `(F0_median, span_st, WPM)` + fail-closed Whisper WER + speaker similarity, and benchmark `Qwen3` (`alpha=0` vs `alpha=8/14`) against `Chatterbox` (`exaggeration 0.3–1.0`) on a 20-line held-out harness.

### E. `audio.py` Mastering & Mixing Fixes
- **Eliminate ambience pumping ([audio.py](file:///Users/vishnunarayanvenugopal/Desktop/VidX/src/vidx/m05_audio/audio.py#L477-L510)):** Replace butt-joined `0.42s` fade-in/out per-clip ambience stems with a true continuous overlapping crossfaded ambience bed.
- **Denoise live dialogue & delete `-22 dB` self-copy (`L387-416`, `L454-475`):** Apply `afftdn` / `arnndn` driven by `m03` wind forensics, and remove the `-22 dB` band-passed copy of dialogue that causes comb filtering.
- **Enable real J-cuts (`audio_pre_lap_sec >= 0.15`), phase-coherent `acrossover` ducking, static movement gain (preserving swells instead of per-movement `loudnorm` flattening), Whisper word-timestamped captions, and non-mutating plan output.**

---

## 3. Deep Audit 2 — 360° Video, Stabilization, Story & Edit Engine

- **Static 1-keyframe 360° camera & yaw-named roles ([reframe.py](file:///Users/vishnunarayanvenugopal/Desktop/VidX/src/vidx/m01_reframe/reframe.py#L342-L399)):** Only `keyframes[0]` is extracted (`locked_angle`, zero dynamic virtual-camera pans/reveals), `estimate_horizon_roll_deg` (`L54-80`) is never called (`00:10` is visibly rolled), and `view_role` names fixed yaw angles rather than optical-flow direction-of-travel vs face-detected selfie (plus potential LRV single-stream vs `.insv` dual-stream `hstack` lens-order inversion — verifiable in 10 minutes!).
- **Post-projection 2D stabilization ([stabilize.py](file:///Users/vishnunarayanvenugopal/Desktop/VidX/src/vidx/m01_reframe/stabilize.py#L569-L746)):** 2D affine stabilization on rectilinear crops costs a `7.5%` zoom and cannot fix 3D rotational shake, while the parsed Insta360 IMU/gyro trailer (`L29-66`) goes unused.
- **Disabled & tautological VLM grounding ([visual_grounding.py](file:///Users/vishnunarayanvenugopal/Desktop/VidX/src/vidx/m09_judge/visual_grounding.py#L111-L112)):** Passing `use_vlm=False` returns all-true, ignoring `expected_visual_subjects` and printing a hardcoded `"(39/39 upright 16:9)"` string on a 44-clip plan — allowing empty shop shutters (`seg_040`) and headless crops (`seg_012`) straight through.
- **Scratch script vs Declarative Story Engine:** Move out of 1,200-line hardcoded scratch scripts into a git-tracked declarative story spec + shot-matching compiler that consumes `multimodal_enrichment.py` pacing tiers, peak action/reaction windows, and mandatory VLM verification. Label realistic AI memory reconstructions transparently on screen (`MEMORY RECONSTRUCTION`) for documentary integrity and YouTube compliance.

---

## 4. Deep Audit 3 — Color Grading, 2.5D VFX, Captions, Render & Quality Gates

- **Grade-After-VFX Order Bug ([render.py](file:///Users/vishnunarayanvenugopal/Desktop/VidX/src/vidx/m06_render/render.py#L277)):** Color LUTs, gamma lifts, `hqdn3d`, and `cas` sharpening are currently applied *on top of* burned-in VFX titles, frosted HUDs, and dark topographic route maps! **Fix:** Color-grade source video *before* VFX compositing.
- **Cross-cut WB/exposure continuity & true dusk grade ([color.py](file:///Users/vishnunarayanvenugopal/Desktop/VidX/src/vidx/m06_render/color.py#L250-L298)):** Add cross-cut Lab/luma continuity smoothing (fixing `+18.95` / `-17.95` jumps), add a true day-for-dusk exposure/cooling preset (`03:02` temple dread), and stop clamping night saturation to `0.35` so campfire warmth survives (`03:45`).
- **2.5D VFX visibility, smooth affine zoom & mobile legibility ([vfx.py](file:///Users/vishnunarayanvenugopal/Desktop/VidX/src/vidx/m06_render/vfx.py)):** Stop multiplying title alpha by a dark-erasing luma sky matte (`04:28` `"WAYANAD SUNRISE"` vanished over trees); scale rendered text smoothly via sub-pixel affine transform instead of per-frame integer font re-instantiation; raise HUD/map body font sizes to `>= 3.3%` frame height (`>= 34–36px` at 1080p); and enforce caption safe-zones (`render.py:135` vs `route_elevation_map_card` at `00:53`).
- **Frame-grid quantization & scalable `.ass` captions (`render.py`):** Quantize all `in_sec`/`out_sec` to the exact `30fps` frame grid (eliminating `<=33ms/clip` cumulative A/V drift) and replace 1-PNG-per-cue FFmpeg inputs with a single scalable subtitle/overlay stream before rendering the 22-minute cut.
- **Fail-closed verification & real VLM judge (`verify.py`, `edit_judge.py`):** Turn VO truncation, silence events, caption collisions, and VLM rendered-frame mismatches (`10% / 50% / 90%` of each clip) into hard non-zero exit blockers, and replace `3.6 + 0.35 * modes_used` vanity scoring with true visual/narrative defect checks.

---

## 5. Prioritized Action Plan (Mapped to Parallel Claude Agents)

```mermaid
flowchart LR
    subgraph P0["Tier 1 (P0): Immediate v0.8.3 5-Min Master"]
        A["Claude Agent A\nTimeline & 6 Visual Fixes"]
        B["Claude Agent B\nTTS Prosody & Field Refs"]
        C["Claude Agent C\nContinuous Mix & Word Captions"]
        D["Claude Agent D\nFail-Closed VLM & Verify Gates"]
        E["Claude Agent E\nGrade-Before-VFX, Dusk & Safe-Zones"]
    end
    A & B & C & D & E --> R["Orchestrator Render & Fable Re-Audit\nplan_v083_first_5min_demo_1_1x_16x9.mp4"]
    R --> P1["Tier 2 (P1): 20-Line Voice Benchmark\nQLoRA Alpha Sweep vs Chatterbox + Beat Grid"]
    P1 --> P2["Tier 3 (P2): 22-Min 200-Clip Engine\nKeyframed 360 Cam + Declarative Story Solver"]
```

| Parallel Claude Agent | Exclusive File Ownership | Concrete Engineering Scope |
|---|---|---|
| **Agent A — Timeline & Story Spec** | Declarative plan builder + `04_plan/plan_v083_*.json` | Fix all 6 visual defects (Bandipur elephant in `flowstate_042`, Chechi real faces in `8928943247`, golden sunrise lens swap, real nylon tent `064_sub01`, full riders `043`/`019_rear`, rapid Ch.3–5 cliffhanger montage), remove clip reuses, split all `>10s` holds, frame-quantize timestamps. |
| **Agent B — TTS & Emotion Engine** | `src/vidx/m05_audio/storyteller_tts.py` + `assets/voice_refs/` | Delete substring keyword hijack (make `scene_emotion` authoritative, 1 ref/beat), transcribe & enable real DJI Mic field-emotion ICL references + mood-target `(F0, span, WPM)` take selector, preserve breaths, single time-stretch max, zero VO truncation (raise on overflow). |
| **Agent C — Studio Audio & Word Captions** | `src/vidx/m05_audio/audio.py` | Continuous overlapping ambience bed (zero cut pumping), wind-aware `afftdn` dialogue denoise (delete `-22 dB` comb copy), `acrossover` ducking, static movement gain preserving swells, real J-cuts (`audio_pre_lap_sec`), Whisper word-timestamped captions, idempotent plan handling. |
| **Agent D — Fail-Closed VLM & Verify Gates** | `src/vidx/m07_verify/verify.py`, `src/vidx/m09_judge/` | Enable Qwen3-VL rendered-frame checks (`10/50/90%`) against `expected_visual_subjects` & VO semantics, fail closed on parse errors/VO overflow/silence, replace vanity VFX count formula, block shipping when cinema bar is missed. |
| **Agent E — Grade-Before-VFX & Layout Polish** | `src/vidx/m06_render/render.py`, `color.py`, `vfx.py` | Apply Color Grading *before* VFX compositing, add cross-cut Lab WB smoothing + true `twilight_dusk_dread` preset + warm campfire protection, fix sky-matte title erasure, smooth affine title scaling, mobile-legible HUD text, and caption safe-zones. |
