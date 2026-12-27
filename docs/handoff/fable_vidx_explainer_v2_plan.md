# MomentIQ Technical Explainer v2 — Presenter, Real Proof and Architecture Blueprint

> **Architect:** Claude Fable · **Date:** 2026-12-26 · **Brand on screen:** MomentIQ (never "VidX")
> **Workspace:** `/Users/vishnunarayanvenugopal/Desktop/VidX/projects/momentiq_tech_explainer/`
> **Output (unchanged name):** `projects/momentiq_tech_explainer/momentiq_tech_explainer_1080p.mp4`
> **Predecessor:** `fable_tech_explainer_blueprint.md` (v1 animatic: 3:06.9, 0/10 Veo plates, all gates passed)

---

## 0. Decisions in one screen

1. **Lip-sync engine: Wav2Lip (GAN checkpoint) on a real, ping-pong-looped clip of Vishnu.** About 0.55 GB on disk, pure PyTorch convolutions that run on MPS. It re-draws only the mouth, so the real head motion, blinks and lighting survive.
2. **Why not a "better" model:** the source face is only about 170 px wide (measured, section 1.2). MuseTalk's 256 px output cannot add detail the source does not have, and it needs 4 GB+ and an `mmcv`/`mmpose` build. SadTalker and LivePortrait throw away the real motion or are not audio-driven.
3. **The presenter is already a circle.** The YouTube video is a screen recording with a circular webcam inset, about 372 px across. The PiP displays at 296 px (docked) and 440 px (two hero moments), so there is almost no upscaling.
4. **The presenter is one continuous 186.93 s track composited on top of the finished scene chain**, not baked into scenes. Baking it in would double-expose the face during each of the nine 0.5 s dissolves.
5. **Narration and timeline are frozen** (v1 audio, byte for byte). That is what lets the three tracks run in parallel with no hand-offs. Runtime stays 3:06.9.
6. **Every scene becomes "metaphor, then proof":** at least 3 s of clean Veo plate, then a rounded "proof window" plays an animated architecture diagram and real footage or real pipeline output, with callouts on the right.
7. **Three disjoint tracks, three new or owned folders:** A owns `presenter/`, B owns `inserts/`, C owns the stitcher, the YAML and `work/`. C builds against stubs from minute one, so nobody waits.
8. **Disk:** about 3 GB of new files in total against 24 GiB free; every track stops if free space is under 14 GiB. Cloud cost: $0.00.

Four things need Vishnu's answer before publishing (section 9): the Wav2Lip weights licence, two on-screen claims the on-disk artifacts no longer support, and the synthetic-content disclosure.

---

## 1. Ground truth measured today

### 1.1 Machine and tools

| Item | Finding |
|---|---|
| Hardware / OS | Apple M4 Pro, 12 cores, 24 GB RAM, macOS 27.2.1 |
| Free disk | 24 GiB of 460 GiB (`df -g /`). SSD floor stays 10 GiB |
| `ffmpeg` / `ffprobe` | 8.1 (Homebrew). `h264_videotoolbox`, `hevc_videotoolbox`, `libx264`, `prores_ks`, `v360`, `xfade`, `lut3d`, `alphamerge`, `overlay`, `xstack` present |
| **`drawtext`, `subtitles`** | **Not available** (build has no libfreetype). All text must be Pillow PNGs, as v1 already does |
| `yt-dlp` | Not on `PATH`. Version 2026.12.12 is in the uv cache, so `uvx yt-dlp` or a venv install works offline-fast. It listed formats and resolved a playable stream URL today |
| Python | 3.13.3 (default), 3.11.15, 3.14.10, `uv` 0.11.6. No conda |
| Repo `.venv` (py3.13) | `torch 2.15.0` with **MPS available**, `mlx 0.32.5`, `mlx-whisper`, `mlx-vlm`, `mlx-audio`, `cv2 5.1.0`, `numpy 2.5.5`, `Pillow 13.0.0`, `scipy 1.18.1`, `transformers`, `numba`, **Apple Vision via pyobjc** (face boxes, landmarks, capture quality at zero bytes) |
| Missing in `.venv` | `torchvision`, `torchaudio`, `librosa`, `onnxruntime`, `mediapipe`, `insightface`, `face_alignment`, `diffusers`, `mmpose`, `gfpgan`, `basicsr` |
| Diagram tools | None (`manim`, `d2`, `dot`, `mmdc`, ImageMagick all absent). Chrome and Node exist. Diagrams are drawn with Pillow |
| Model cache | `~/.cache/huggingface` 23 GB (Qwen3-TTS, Whisper, Qwen3-VL already local) |

### 1.2 The YouTube source (`https://youtu.be/0M7NYwJRL5E`)

Probed without downloading: metadata plus nine frames read straight from the stream and measured in memory with Apple Vision.

| Item | Finding |
|---|---|
| Title / channel | "AI Is Changing How We Build Software. What Actually Matters Now?" · Vishnu Narayan Venugopal · uploaded 2026-12-20 |
| Length / picture | 1254 s · **1664×1080, 60 fps** |
| Best formats | `299` (avc1 1080p60 DASH, 84.5 MiB, **565 kbps**) and `312` (avc1 1080p60 HLS, about 3.4 Mbps peak) |
| What it is | A **slide/screen recording with a circular webcam inset at top right**. It is not a full-frame talking head |
| Face box (9 samples, t = 20 s to 1235 s) | x 1322–1361, y 132–153, **155–172 px square**, roll 0.00, yaw 0.00, confidence 1.00 in all nine |
| Inset circle | About 372 px diameter, centre near (1428, 236). Static for the whole video. Estimated from a contact sheet; Track A measures it exactly |
| Audio | Already local: `projects/voice_lab/06_youtube_creator_voice/yt_0M7NYwJRL5E_raw.wav` (48 kHz stereo, 1253.5 s). No audio download needed |

Consequences: frontal and steady is ideal for Wav2Lip; the low bitrate is the main quality limit; "high-res keyframes" top out at about 372 px native.

### 1.3 Real footage and pipeline artifacts on disk (all read-only for v2)

| Need | Real source | Note |
|---|---|---|
| Raw dual-fisheye | `samples_drive/LRV_20251221_065700_01_019.lrv` (1664×832, 29.97 fps, 57.5 s) | Verified by eye: left circle = rear lens (rider), right circle = front lens (road). File ends with the Insta360 trailer magic, so the IMU record is probably readable. **No `.insv` master is on disk** (0 found; they are purged after crawling) |
| Reframed streams, same clip | `projects/full_bike_trip_film/01_flat_streams/trip_20251221_019_sub01_{front_pov,rear_selfie}_16x9.mp4`, plus `_stab` versions in `01_stabilized_5min/` | Older two-angle pipeline |
| 4-direction crawl frames | `projects/full_bike_trip_film/03_intel/frames/<clip>/wNNNN_y{000,090,180,270}.jpg` for 7 clips (`20251225_184` … `20251226_209`) | Per-direction scores in `03_intel/shot_windows_v2/<clip>.jsonl` (`clarity`, `lap_var`, `faces`, `people_count`, `best_yaw`, `roll_deg`) |
| Kept best-angle clips | `01_flat_streams_v2/<clip>_wAAAA-BBBB_yYYY.mp4` (328 files) | |
| Real IMU roll | `03_intel/gyro_roll_cmds/<clip>.cmd` (342 files; e.g. clip 184 swings −3.2° to −6°) | |
| Index | `03_intel/shot_window_index.sqlite`: **735 windows, 2,940 directions** | Open with `file:…?immutable=1`. Another worker has it open |
| Film v0.9.0 | `06_render/plan_v090_full_6ch_film_1_1x_16x9.mp4` (1.8 GB), plan JSON in `04_plan/` (179 clips with `source_path`, `in_sec`, `out_sec`, `color_grade_preset`), exact grade chains in `06_render/…_filter_graph.txt` | |
| Chechi's shop | `01_stabilized_5min/fs_a_8928943247_front_pov_s00_16x9_stab.mp4`, 18.5–27.2 s (`seg_048`, her face) and 34.5–41.9 s (`seg_049`, farewell). Grade `morning_kodak_warmth` | Film time about 4:46 and 4:54 |
| Poondi campfire | `01_flat_streams/trip_20251225_192_rear_selfie_16x9.mp4` 2.0–8.0 s (`seg_138`); `01_flat_streams_v2/20251225_201_w0120-0123_y000.mp4` (`seg_147`). Grade `campfire_night_sparkle` | |
| Poondi dance | `01_flat_streams_v2/20251226_209_w0000-0004_y180.mp4` (`seg_149`, "silhouettes swayed under the fairy lights") | |
| Real dialogue | `01_flat_streams/trip_20251223_124_sub00_rear_selfie_16x9.mp4` 1.5–8.5 s (`seg_071`, the white-shawled elder, `has_original_speech: true`); 12 `conversation` caption cues in the plan JSON | |
| Grade LUTs | `assets/luts/*_v3.cube` (6 looks) | |
| Gate artifacts | `07_verify/v090_full_film_gate_summary.json`, `…_visual_grounding.json`, `…_judge_report.json`, `…_cut_verify_sheet.jpg`, `…_timeline_ascii.txt` | |
| Cost ledger | `projects/full_bike_trip_film/cost_ledger.jsonl` | |

**Do not use as "real footage":** anything in `01_memory_cinema/` (the gaur flash and waterfall walk are disclosed AI reconstructions).

### 1.4 Two findings that contradict v1's on-screen claims

- **Scene 05** shows "Closed vocabulary: road_ahead, rider_selfie, wildlife, camp_night" and "query: {role, date, people_min}". In the current index `directions.role` is `NULL` for 2,857 of 2,940 rows (the other 83 are `unusable`), and `gpu_queue` holds 2,857 `vlm_frame` and 7 `whisper_flac` jobs, all `pending`. Real Qwen3-VL output does exist in the film plan (`whats_happening` captions) and in `v090_full_film_visual_grounding.json` (179 beats audited). v2 demos use those.
- **Scene 08** says "scored 4.46, against a 4.7 bar. Rejected." The gate summary on disk now reads judge `4.63` with `passed_cinema_bar: true`, and visual grounding `passed: false` (1 framing failure). v1 already flagged this as volatile. v2 shows the real current artifact and keeps 4.46 as a text callout only.

### 1.5 Not verified today

Web search and web fetch were denied in this session. Everything about third-party lip-sync models in section 3 (weight sizes, download URLs, licences, Apple Silicon status) is from memory. Track A's preflight checks each one before relying on it. Also not run: any lip-sync inference (speeds are estimates), and IMU decoding on the `.lrv`.

---

## 2. Creative design v2

### 2.1 Scene grammar: metaphor, then proof

| Act | When | What is on screen |
|---|---|---|
| A · Metaphor | scene start to at least 3.0 s | Veo plate, clean and sharp. Badge and headline. Presenter |
| B · Proof | until the scene's tail | Plate blurs and dims. **Proof window** plays inserts in order: animated diagram, real footage reel, or real pipeline output. Callouts rise in the right column |

An 8 s Veo clip now plays its main action once in focus, then becomes ambience. That removes v1's weakness of ping-ponging an 8 s clip in full view for 19 s.

### 2.2 Layout zones (1920×1080; Track C enforces these with a lint)

| Zone | Rect (x, y, w, h) | Content |
|---|---|---|
| Top bar | 0, 0, 1920, 96 | MomentIQ wordmark, `NN / 10` |
| Badge | 64, 112, auto, 56 | Phase pill |
| **Stage** (proof window) | 64, 188, 1040, 585 | Insert at 16:9, 28 px corner radius, 2 px accent edge, shadow, provenance tag strip along its top |
| **Pip** (small proof) | 696, 554, 432, 243 | Optional small real-footage window, 18 px radius. May overlap the stage's lower-right corner |
| Stat card | 64, 286 (v1 position) | Never visible at the same time as a stage insert |
| Headline | 64, up to y 968 | As v1 |
| Callouts | 1176, 128, 680, up to y 650 | At most 3 cards visible; 4-callout scenes use the compact style (tag + title) |
| **Presenter dock** | circle Ø 296, centre (1708, 822) | Global overlay |
| **Presenter hero** | circle Ø 440, centre (1500, 470) | Scenes 01 and 07 only |
| Rail | y 990–1060 | As v1 |

Presenter dressing: 4 px accent ring with soft glow; a mono chip below reading `VISHNU · AI LIP-SYNC`, visible whenever the presenter is; a small live voice waveform (ffmpeg `showwaves` from the voice stem) beside the chip.

### 2.3 Presenter choreography

| Scene | Narration fraction | State |
|---|---|---|
| 01 | scene start to 0.08 | Hero (fades in over 0.4 s at 0.3 s) |
| 01 | 0.08 to 0.115 | Glide and shrink to dock (0.6 s ease, finished before the first callout at 0.12) |
| 01–06 | | Dock |
| 07 | 0.06 to 0.25 | Hero (docked again before the first callout at 0.30), with three reveal labels rising beside it: `VOICE · Qwen3-TTS clone`, `LIPS · Wav2Lip, driven by that clone`, `FACE · 15 s of my own YouTube video` |
| 07–10 | | Dock |
| 10 | last 1.2 s | Fade out before the end card |

The scene-07 reveal is the honest disclosure and the best beat in the video: the narration says "this voice is a clone" while the face owns up to the same trick.

### 2.4 Insert schedule (fractions of each scene's narration; durations from the frozen timeline)

`D` = animated diagram, `R` = real footage, `S` = real pipeline output on a screen card. Slot is `stage` unless marked. "Render" is the length Track B delivers.

| Scene | Insert id | From–to | Shown | Render | Tier | Content |
|---|---|---|---:|---:|---|---|
| 01 | `R01_ride_montage` | 0.12–0.46 | 5.8 s | 6.3 s | P1 | Six fast real ride shots, dawn highway to Poondi terraces |
| 01 | `R01b_raw_fisheye_pip` (pip) | 0.50–0.84 | 5.8 s | 6.3 s | P2 | Raw dual-fisheye beside the 200.66 GB counter |
| 01 | `D00_pipeline_overview` | 0.86–1.00 | 3.0 s | 4.0 s | P0 | Six phases light up left to right |
| 02 | `R02_raw_dual_fisheye` | 0.20–0.54 | 5.6 s | 6.1 s | P0 | The `.lrv` exactly as shot: two lens circles |
| 02 | `S02_drive_audit_and_disk` | 0.55–0.79 | 4.0 s | 4.5 s | P2 | Real audit rows (353 files, 200.66 GB, 105 remote) and a disk gauge |
| 02 | `D00b_local_only_rail` | 0.80–1.00 | 3.9 s | 4.4 s | P2 | Overview with a "100% local" lock |
| 03 | `R03a_lens_order_ab` | 0.16–0.50 | 5.8 s | 6.3 s | P1 | Same real frame reframed with the wrong and the fixed lens order; the one-line fix types on |
| 03 | `D01_phase1_lens_gyro` | 0.51–0.70 | 3.2 s | 4.0 s | P0 | `.insv` → hstack → `v360`; IMU 1 kHz → roll → `sendcmd` |
| 03 | `R03b_raw_vs_leveled_4angle` | 0.71–1.00 | 5.5 s | 6.0 s | P0 | **Split-screen: raw dual-fisheye left, gyro-leveled 2×2 of yaw 0/90/180/270 right, with the live roll trace** |
| 04 | `R04_four_direction_scan` | 0.16–0.58 | 6.5 s | 7.0 s | P0 | Real crawl frames stepping through windows, real scores under each, `best_yaw` ringed, then the kept clip plays |
| 04 | `D02_phase2_rolling_crawl` | 0.59–1.00 | 6.9 s | 7.4 s | P0 | Drive → ≤5 GB batch → MD5 → index → purge, with the 10 GB floor line |
| 05 | `D03_phase3_asr_vlm` | 0.14–0.30 | 2.9 s | 4.0 s | P0 | Audio → Whisper → words; frames → Qwen3-VL → captions → SQLite |
| 05 | `R05a_whisper_dialogue` | 0.31–0.54 | 4.2 s | 4.7 s | P1 | The elder's real dialogue with the real transcript ticking on under a waveform |
| 05 | `R05b_vlm_grounding` | 0.55–0.83 | 5.1 s | 5.6 s | P0 | Three real shots (rider, campfire, Chechi's shop), each with its real Qwen3-VL caption and grounding verdict |
| 05 | `S05_sqlite_query` | 0.85–1.00 | 3.3 s | 4.0 s | P2 | Real query, real result: 735 windows, 2,940 directions |
| 06 | `S06_story_yaml` | 0.14–0.47 | 5.7 s | 6.2 s | P1 | Real lines of the Chechi beat from the story YAML in an editor card |
| 06 | `D04_phase4_compiler` | 0.48–0.65 | 2.9 s | 4.0 s | P0 | `story.yaml` → compiler → voice-first sizing → EditPlan → approval |
| 06 | `R06_yaml_to_shot_chechi` | 0.66–1.00 | 6.5 s | 7.0 s | P0 | The YAML lines on the left, the graded Chechi's-shop shot they produced on the right |
| 07 | `D05_phase5_voice_master` | 0.34–0.60 | 4.2 s | 4.7 s | P0 | Refs + QLoRA → Qwen3-TTS → clarity check; music → ducking → −14 LUFS |
| 07 | `R07_ducking_and_lufs` | 0.61–1.00 | 6.8 s | 7.3 s | P1 | This explainer's own voice and music envelopes, the duck visible, meter at −14.05 |
| 08 | `D06_phase6_gates` | 0.12–0.47 | 7.6 s | 8.1 s | P0 | Three gates light at 0.20, 0.32, 0.44; the reject loop |
| 08 | `S08_gate_summary_and_packet` | 0.48–1.00 | 11.9 s | 12.4 s | P1 | Real judge packet image, then the real gate summary with gate 3 failing |
| 09 | `R09_film_sizzle` | 0.18–0.60 | 5.9 s | 6.4 s | P0 | Six beats of the finished film: sunrise, Chechi's shop, Nilgiri road, terraces, **Poondi campfire, the dance** |
| 09 | `R09b_grade_before_after` | 0.62–0.96 | 4.7 s | 5.2 s | P0 | Wipe between the ungraded source and the real LUT chain |
| 10 | `S10_cost_ledger` | 0.13–0.30 | 3.2 s | 4.0 s | P1 | Real ledger rows scrolling, running total $0.00 |
| 10 | `D07_open_stack` | 0.31–0.47 | 3.0 s | 4.0 s | P2 | Whisper · Qwen3-VL · Qwen3-TTS on Apple Silicon |
| 10 | `R10_memories_montage` | 0.60–0.97 | 7.0 s | 7.5 s | P1 | Chechi's farewell and the campfire under "they are waiting for a director" |

27 inserts (14 P0, 8 P1, 5 P2). A missing insert never blocks a build: that slice of the scene simply stays on the Veo plate.

Stat cards: scene 01's counter stays at 0.50 with the pip beside it; scene 09's `18:43` counter moves into the top slot of the callout column; scene 10's `$0.00` moves to 0.05–0.12, before `S10`.

---

## 3. Talking-head pipeline ($0.00, about 0.55 GB of weights)

### 3.1 Options weighed for this exact source

Figures marked ≈ are from memory and unverified today (section 1.5).

| Option | What it does | Weights | Apple Silicon | Fit for a 170 px face in a ≤440 px PiP | Verdict |
|---|---|---|---|---|---|
| **Wav2Lip (GAN ckpt)** | Re-synthesises the lower face of a real video at 96×96 | ≈0.44 GB + S3FD ≈0.09 GB | Plain convs, runs on MPS | Keeps real motion. Mouth is soft at full screen, but here it is upscaled only about 1.8× and then shown at or below native size | **Chosen** |
| MuseTalk 1.5 | Latent inpainting of the mouth at 256×256 | ≈4.3 GB+ (UNet, VAE, Whisper, DWPose, face-parse) | No official MPS; needs `mmcv`/`mmpose`/`mmdet` built from source | Sharper teeth, but the source has no detail above 170 px to match | Rejected: over the 4 GB cap, high install risk, no visible gain. Keep as the commercial-licence fallback |
| LivePortrait | Animates a face from a **driving video** | ≈0.6–1 GB | Officially supported with MPS fallback, slow | Not audio-driven. Real lip-sync needs a second audio-to-motion model | Rejected for lip-sync. Not needed for idle motion because real video exists |
| SadTalker | One still + audio → 3DMM-driven head | ≈1.5–2.5 GB | Partial MPS, old dependencies | Synthetic head bob and warping; discards the real clip | Rejected |
| LatentSync | Diffusion video-to-video | ≈5 GB+ | CUDA-oriented | Out of budget and very slow on MPS | Rejected |
| Still + voice ring | Poster frame, no mouth motion | 0 | n/a | Honest, safe, dull | **Guaranteed fallback** (`mode: still`) |

Speed estimate for the chosen path: 5,608 frames at 96×96 on MPS, roughly 3 to 10 minutes including face detection on the loop. Unmeasured.

### 3.2 Pipeline

```
YouTube 299 (video only) ──▶ find inset circle ──▶ score every 15 s window (Apple Vision + local audio)
                                                   └─▶ best window ──▶ crop S×S, 30 fps ──▶ ping-pong loop (30 s, seamless)
narration/scene_NN.wav ──▶ place on frozen timeline ──▶ 16 kHz voice stem (186.93 s, silence between scenes)
loop + stem ──▶ Wav2Lip-GAN on MPS (S3FD boxes on the loop once, feathered lower-face blend)
            ──▶ presenter_full.mp4 (5,608 frames) ──▶ QC ──▶ manifest ──▶ Track C masks it to a circle and overlays it
```

Design points that matter:

- **One loop, played forward then backward.** Wav2Lip already takes frame `i mod N`, and a ping-pong loop has no seam. Thirty seconds of real motion repeating is not noticeable in a small circle whose mouth is always new.
- **Silence is handled by the model.** The stem has real silence in the gaps, so the mouth rests between scenes without a separate idle clip.
- **Feathered blend.** Paste only a soft ellipse over the lower 55% of the face box. This removes Wav2Lip's well-known rectangular chin seam and costs no weights.
- **S3FD is the primary face detector** because the checkpoint was trained on its crops. Apple Vision boxes (extended 10% downward) are the fallback if the S3FD weight cannot be fetched.
- **Circle mask** at radius r − 4 with a 2 px feather, so no slide content bleeds in from the square crop's corners.

---

## 4. Shared contracts (frozen; all three tracks code against these)

### 4.1 Rules for every worker

1. Write **only** inside your own folder (section 5). `narration/` and `veo_clips/` are read-only for everyone.
2. Never touch `src/vidx/`, `configs/`, `tests/`, `pyproject.toml`, `uv.lock`, `assets/`, or anything under `projects/full_bike_trip_film/`. Worker `task-4160` is building v0.9.1 there.
3. **No git commands that change state** (no add, commit, stash, checkout, clean). The tree holds another worker's uncommitted edits.
4. **No `uv run`, `uv sync`, `uv add`, `uv lock`.** Call `/Users/vishnunarayanvenugopal/Desktop/VidX/.venv/bin/python` directly, with `PYTHONDONTWRITEBYTECODE=1`. Track A uses its own venv.
5. Prefix heavy jobs with `nice -n 10` so the film render keeps priority.
6. Stop if `df -g /` shows under **14 GiB** free at start, or under **12 GiB** at any later check.
7. No paid API keys, no cloud calls except the one YouTube download in Track A.
8. On-screen brand text is **MomentIQ**. "vidx" may appear only inside a real file path or command shown verbatim.
9. All text is Pillow-rendered. `drawtext` does not exist in this ffmpeg.

### 4.2 Frozen timeline v1 (30 fps, 0.5 s dissolves, 5,608 frames, 186.9332 s)

| Scene | Start | Dur | Lead | Voice | Tail | Voice start | Voice end | `narration/scene_NN.wav` sha256 prefix |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| 01 | 0.0000 | 19.3000 | 1.2 | 17.002 | 1.1 | 1.200 | 18.202 | `ce280d2e472c` |
| 02 | 18.8000 | 18.2333 | 0.6 | 16.530 | 1.1 | 19.400 | 35.930 | `4b697bc35cad` |
| 03 | 36.5333 | 18.7333 | 0.6 | 17.044 | 1.1 | 37.133 | 54.177 | `86a1181ae77c` |
| 04 | 54.7666 | 17.1000 | 0.6 | 15.388 | 1.1 | 55.367 | 70.755 | `c33ca65e93f8` |
| 05 | 71.3666 | 19.9333 | 0.6 | 18.239 | 1.1 | 71.967 | 90.206 | `e42e39522709` |
| 06 | 90.7999 | 19.0000 | 0.6 | 17.287 | 1.1 | 91.400 | 108.687 | `1bd9a74f772e` |
| 07 | 109.2999 | 17.7000 | 0.6 | 15.999 | 1.1 | 109.900 | 125.899 | `40da9c83c371` |
| 08 | 126.4999 | 23.4000 | 0.6 | 21.704 | 1.1 | 127.100 | 148.804 | `b1a99f528818` |
| 09 | 149.3999 | 15.6333 | 0.6 | 13.946 | 1.1 | 150.000 | 163.946 | `c82b13d3ea2a` |
| 10 | 164.5332 | 22.4000 | 0.6 | 18.815 | 3.0 | 165.133 | 183.948 | `33b255d16a27` |

Formula (same as `build_timeline` in `assemble_explainer.py`): `dur = round(round((lead + voice + tail) × 30) / 30, 4)`; `start` accumulates `dur − 0.5`. Track C must not change `lead_in_sec`, `tail_sec`, `crossfade_sec`, `fps`, any `narration`/`tts_text`, or re-synthesise audio. Tracks A and C each recompute this table from the WAVs and assert it matches to within one frame.

### 4.3 Presenter contract (A writes, C reads)

`presenter/out/presenter_full.mp4`: square S×S (S even, about 380), 30 fps CFR, exactly 5,608 frames, H.264 `yuv420p`, no audio.

`presenter/out/presenter_manifest.json`:

```json
{
  "version": "presenter-1.0",
  "mode": "lipsync",
  "file": "presenter_full.mp4",
  "poster": "poster.png",
  "size": 380, "fps": 30, "frames": 5608, "duration_sec": 186.9332,
  "mask": {"cx": 190, "cy": 190, "r": 182, "feather_px": 2},
  "timeline_sha256": "<sha256 of the 10 lines 'scene_id start dur lead voice' at 4 decimals>",
  "narration_sha256": {"scene_01": "<full sha256>", "...": "..."},
  "engine": "wav2lip_gan", "weights_sha256": {"wav2lip_gan.pth": "...", "s3fd.pth": "..."},
  "reference": {"url": "https://youtu.be/0M7NYwJRL5E", "format": "299", "t0": 0.0, "t1": 0.0, "loop_frames": 900},
  "qc": {"passed": true, "report": "qc_report.json"}
}
```

`mode` is `lipsync`, `still` (C shows `poster.png` in the same circle) or `none`. C fails closed if a hash does not match its own timeline or the narration files.

### 4.4 Insert contract (B writes, C reads)

Each insert: `inserts/out/<id>.mp4`, **1280×720**, 30 fps CFR, H.264 `yuv420p`, no audio, opaque, background `#05070D` where it has one, duration at least the "Render" value in section 2.4 and at most 1.0 s longer. C trims, or holds the last frame.

`inserts/out/manifest.json`:

```json
{"version": "inserts-1.0", "inserts": [{
  "id": "R06_yaml_to_shot_chechi", "file": "R06_yaml_to_shot_chechi.mp4", "kind": "real",
  "tier": "P0", "duration_sec": 7.0, "sha256": "...",
  "tag": "REAL FOOTAGE · Chechi's shop, Wayanad · graded by the pipeline",
  "provenance": [{"path": "projects/full_bike_trip_film/01_stabilized_5min/fs_a_8928943247_front_pov_s00_16x9_stab.mp4", "in_sec": 18.5, "out_sec": 25.5}],
  "status": "final"
}]}
```

`kind` is `diagram`, `real` or `screen`. `tag` is the provenance strip C draws on the window. `status` is `final` or `stub`. Every `real` and `screen` insert must list the files it was built from.

### 4.5 Look (copy these values; do not import the stitcher, it is being edited)

- Colours: background `#05070D`, navy `#0A1226`; cyan `(79,216,255)`, amber `(255,198,90)`, violet `(167,139,250)`, mint `(94,234,212)`, coral `(255,122,144)` for gates only; white `(245,247,252)`.
- Fonts: `/System/Library/Fonts/SFNS.ttf` (variable; Regular, Semibold, Bold), mono `/System/Library/Fonts/SFNSMono.ttf`, fallbacks `HelveticaNeue.ttc`, `Menlo.ttc`.
- Glass card: fill white at 6–8% alpha over the background, 1–2 px edge in the accent at 55% alpha, 22 px radius, soft drop shadow.
- Diagram text is at least 26 px at 1280×720 (it is shown at 0.81× in the stage).

---

## 5. The three tracks

Common variables for all commands:

```bash
REPO=/Users/vishnunarayanvenugopal/Desktop/VidX
X=$REPO/projects/momentiq_tech_explainer
PY="env PYTHONDONTWRITEBYTECODE=1 $REPO/.venv/bin/python"
FILM=$REPO/projects/full_bike_trip_film
cd $REPO
```

### 5.1 Track A — YouTube face extraction and lip-sync

**Owns (creates):** `projects/momentiq_tech_explainer/presenter/**` and nothing else.
**Reads:** `narration/scene_NN.wav`, `projects/voice_lab/06_youtube_creator_voice/yt_0M7NYwJRL5E_raw.wav`.

```
presenter/
  .venv/                     isolated Python 3.13
  vendor/Wav2Lip/            third-party code, import-only
  weights/                   wav2lip_gan.pth, s3fd.pth
  source/                    YouTube video-only download, formats.txt
  ref/                       vishnu_ref_15s.mp4, vishnu_loop_pingpong.mp4, keyframes/*.png, selection_report.json, ref_sheet.jpg
  scripts/                   a2_select_reference.py, a3_lipsync_wav2lip.py, a4_qc.py
  work/                      voice_timeline_16k.wav, temp frames
  out/                       presenter_full.mp4, presenter_manifest.json, poster.png, qc_report.json, qc_sheet.jpg, preview_scene_{01,07,10}.mp4
```

**A0 · Preflight and environment**

```bash
P=$X/presenter
test "$(df -g / | awk 'NR==2{print $4}')" -ge 14 || { echo "STOP: under 14 GiB free"; exit 2; }
mkdir -p $P/{source,ref/keyframes,weights,vendor,scripts,work,out}
uv venv --python 3.13 $P/.venv
uv pip install --python $P/.venv/bin/python "torch==2.15.0" numpy scipy librosa opencv-python-headless pillow tqdm \
    pyobjc-framework-Vision pyobjc-framework-Quartz yt-dlp
$P/.venv/bin/python -c "import torch; assert torch.backends.mps.is_available(); print(torch.__version__)"
```

`torch 2.15.0` for cp313 is already in the uv cache, so this mostly links rather than downloads. `uv venv <path>` and `uv pip install --python <path>` do not touch the repo's lock file.

**A1 · Fetch the source (about 85 MiB)**

```bash
YT="$P/.venv/bin/yt-dlp --no-playlist --no-mtime"
URL="https://youtu.be/0M7NYwJRL5E"        # tracking parameter dropped on purpose
$YT -F "$URL" | tee $P/source/formats.txt
$YT -f 299 -o "$P/source/yt_0M7NYwJRL5E_299.mp4" "$URL"
ffprobe -v error -show_entries stream=width,height,r_frame_rate:format=duration -of default=nw=1 $P/source/yt_0M7NYwJRL5E_299.mp4
```

Expect 1664×1080, 60 fps, about 1254 s. If format `299` is gone, take the best `avc1` 1080p video-only format in `formats.txt`.

**Override:** if `presenter/source/override.mp4` exists (Vishnu's original recording or a fresh webcam clip), use it instead and skip the download. It will look better than any YouTube stream.

**A2 · Select the reference (`scripts/a2_select_reference.py`)**

1. Take 30 frames spread over the video. Find the inset with `cv2.HoughCircles` on their median, searching x > 1100, y < 480, radius 150–220. Expect about (1428, 236, 186). If no circle is found within ±25 px of that, stop and report.
2. Sample at 5 fps. For each frame run Apple Vision `VNDetectFaceLandmarksRequest` and `VNDetectFaceCaptureQualityRequest` on the inset crop. Record box, roll, yaw, capture quality and inner-lip opening.
3. Score every 15 s window on a 1 s stride. Hard requirements: face found in every sample; face width ≥ 150 px; median |roll| and |yaw| ≤ 0.15 rad; box-centre standard deviation ≤ 6 px; no intrusion in the ring between the face box and the circle edge (mean absolute difference from the window median under a threshold you calibrate on the first 60 s; this catches the mouse cursor and hands). Rank the survivors by mean capture quality, minus 0.15 × normalised speech RMS of the local WAV in that window (quieter passages leave less jaw motion behind).
4. Write the top three windows to `ref/selection_report.json` and a 16-frame `ref/ref_sheet.jpg` of the winner.
5. Cut the winner and build the loop (S = even side just covering the circle; X0, Y0 = its top-left):

```bash
ffmpeg -y -ss $T0 -t 15 -i $P/source/yt_0M7NYwJRL5E_299.mp4 -an \
  -vf "crop=$S:$S:$X0:$Y0,fps=30,format=yuv420p" -c:v libx264 -crf 10 -preset slow $P/ref/vishnu_ref_15s.mp4
ffmpeg -y -i $P/ref/vishnu_ref_15s.mp4 -filter_complex "[0:v]split[f][r0];[r0]reverse[r];[f][r]concat=n=2:v=1:a=0[v]" \
  -map "[v]" -c:v libx264 -crf 10 -preset slow $P/ref/vishnu_loop_pingpong.mp4
```

6. Optional sharpness check: fetch the same window from the HLS variant and keep whichever has the higher Laplacian variance inside the face box.

```bash
$YT -f 312 --download-sections "*${T0}-${T1}" --force-keyframes-at-cuts -o "$P/source/win312.%(ext)s" "$URL"
```

7. Keyframes: the 8 frames with the highest capture quality, eyes open, lips nearly closed, at least 2 s apart. Save each as the native crop and as a 2× Lanczos copy in `ref/keyframes/`. Copy the best to `out/poster.png`. No AI upscaler: it would add 0.3 GB+ and invent detail.

**A3 · Lip-sync (`scripts/a3_lipsync_wav2lip.py`)**

Weights and code (unverified today; check before trusting):

```bash
git clone --depth 1 https://github.com/Rudrabha/Wav2Lip $P/vendor/Wav2Lip
# Candidates, in order. Accept the first that answers 200 with a plausible size, then record its sha256.
for u in \
  https://huggingface.co/numz/wav2lip_studio/resolve/main/Wav2lip/wav2lip_gan.pth \
  https://huggingface.co/camenduru/Wav2Lip/resolve/main/checkpoints/wav2lip_gan.pth \
  https://huggingface.co/Nekochu/Wav2Lip/resolve/main/wav2lip_gan.pth ; do
  curl -sIL "$u" | grep -iE "^HTTP|content-length"; done          # expect about 400-450 MB
curl -L --fail -o $P/weights/wav2lip_gan.pth "<first good URL>"
curl -L --fail -o $P/weights/s3fd.pth https://www.adrianbulat.com/downloads/python-fan/s3fd-619a316812.pth   # about 86 MB
shasum -a 256 $P/weights/*.pth
```

Safety: read `vendor/Wav2Lip/models/wav2lip.py`, `models/conv.py` and `face_detection/` before importing them. Load both checkpoints with `torch.load(..., map_location="cpu", weights_only=True)`. If that fails, **stop and report**; do not fall back to unrestricted unpickling of a file from an unverified mirror. Import only `models.Wav2Lip` and `face_detection`; do not run the vendor's `inference.py` or `audio.py` (hard-coded CUDA, old librosa call signatures).

Driver steps:

1. Build `work/voice_timeline_16k.wav`: 186.9332 s of silence at 16 kHz mono with each `narration/scene_NN.wav` resampled and placed at its "Voice start" from section 4.2. Assert the table first.
2. Mel spectrogram with Wav2Lip's training settings: pre-emphasis 0.97; STFT `n_fft=800`, `hop_length=200`, `win_length=800`; 80 mel bands, `fmin=55`, `fmax=7600`; `20·log10(max(1e-5, x)) − 20`; normalise symmetric to ±4 with `min_level_db=−100`. Use `librosa.stft` and `librosa.filters.mel` with keyword arguments.
3. For output frame `i` of 5,608: mel chunk `[:, int(i·80/30) : +16]` (pad the end by repeating the last chunk); video frame `i mod N` of the loop.
4. Face boxes: S3FD once over the loop's N frames, pads (top 0, bottom 10, left 0, right 0), 5-frame moving average.
5. Batch 32 on `mps`: crop → 96×96; input = lower half zeroed, concatenated with the original on channels, scaled to 0–1; output → resize to the box → blend through a soft ellipse over the lower 55% of the box (Gaussian feather about 9 px).
6. Pipe frames to ffmpeg:

```bash
nice -n 10 $P/.venv/bin/python $P/scripts/a3_lipsync_wav2lip.py \
  --loop $P/ref/vishnu_loop_pingpong.mp4 --audio $P/work/voice_timeline_16k.wav \
  --ckpt $P/weights/wav2lip_gan.pth --s3fd $P/weights/s3fd.pth --fps 30 --frames 5608 --batch 32 --device mps \
  --out $P/out/presenter_full.mp4          # writer: libx264 -crf 12 -preset slow -pix_fmt yuv420p, no audio
```

Run scene 09's 15 s first as a smoke test and look at it before the full pass. Set `PYTORCH_ENABLE_MPS_FALLBACK=1`.

**A4 · QC, previews, manifest (`scripts/a4_qc.py`)**

- Lip–audio agreement, per scene: Apple Vision inner-lip opening per frame against the 30 fps RMS envelope of the voice stem, cross-correlated over ±6 frames. First measure the same statistic on `vishnu_ref_15s.mp4` against its own real audio (cut from the local WAV) as the baseline.
- `qc_sheet.jpg`: 16 mouth crops per scene. `preview_scene_{01,07,10}.mp4`: the presenter with that scene's narration muxed in, for a human to watch.
- Write `presenter_manifest.json` (section 4.3). If QC fails after two retries with the second- and third-ranked windows, write `mode: "still"` and say so plainly in the hand-back.

**Acceptance (all must hold)**

| # | Check |
|---|---|
| A-1 | `presenter_full.mp4` is S×S, 30/1 fps, exactly 5,608 frames, no audio stream |
| A-2 | Manifest hashes equal the hashes Track A computed from `narration/` and the section 4.2 table |
| A-3 | Face detected in ≥ 99.5% of output frames; no consecutive-frame box jump over 3 px |
| A-4 | Per scene: correlation peak lies within ±2 frames of zero lag, and the peak is ≥ 0.6 × the real-speech baseline |
| A-5 | Mean absolute difference between output and loop over the top 45% of the face box is under 2.0 (8-bit): the upper face is untouched |
| A-6 | In silent gaps longer than 0.8 s the lip opening stays under the 20th percentile of speech frames |
| A-7 | `du -sh presenter` ≤ 1.5 GB, weights ≤ 0.7 GB; free disk still ≥ 12 GiB |
| A-8 | `ref/vishnu_ref_15s.mp4` (15 s), ≥ 8 keyframes, `ref_sheet.jpg`, `selection_report.json` and three previews exist |

Estimated worker time 60–90 minutes.

### 5.2 Track B — Architecture diagrams and real-footage demo reels

**Owns (creates):** `projects/momentiq_tech_explainer/inserts/**` and nothing else.
**Reads:** the sources in section 1.3; `narration/` only for durations.

```
inserts/
  scripts/   diagram_kit.py, build_diagrams.py, build_real.py, build_screens.py, verify_inserts.py
  work/      intermediates (delete when done)
  out/       <id>.mp4 × up to 27, manifest.json, contact_sheet.jpg
```

Build order: all P0 (14), then P1, then P2. Update `manifest.json` after each insert so Track C can pick them up as they land.

**B1 · Diagram kit (`diagram_kit.py`) and the 9 diagrams**

Pillow, drawn at 2560×1440 and reduced to 1280×720 with Lanczos. Cache the static layer once per diagram; redraw only the moving layer (edge packets, node glow, typed-on labels) per frame; pipe raw frames:

```bash
nice -n 10 $PY $X/inserts/scripts/build_diagrams.py --only D01_phase1_lens_gyro
# writer inside the script:
# ffmpeg -y -f rawvideo -pix_fmt rgb24 -s 1280x720 -r 30 -i - -an -c:v libx264 -preset medium -crf 14 -pix_fmt yuv420p out/<id>.mp4
```

Primitives: `node(id, label, sublabel, accent, icon)`, `edge(a, b, label)`, `packet(edge, t0, t1)`, `highlight(node, t)`, `type_on(text, t0)`. Every diagram builds left to right in its first 60% and holds a complete, readable state for the rest.

| Id | Nodes and flow (labels are the real names) |
|---|---|
| `D00_pipeline_overview` | `200 GB · 353 files` → P1 Lens + Gyro → P2 4-direction crawl → P3 ASR + VLM → P4 Story compiler → P5 Voice + master → P6 Gates → `Film`. Phases light in order |
| `D00b_local_only_rail` | D00 at rest with a "100% local · $0.00" lock, and a cloud icon dimming out |
| `D01_phase1_lens_gyro` | `.insv (2 streams)` → `[0:v:1][0:v:0]hstack` → `v360 dfisheye → flat`; branch: `0x0300 trailer · 1 kHz IMU` → `gravity → roll` → `sendcmd keyframes` → into `v360`; badge `-hwaccel videotoolbox` |
| `D02_phase2_rolling_crawl` | `Google Drive · 105 remote masters` → `batch ≤ 5 GB` → `MD5 verify` → `yaw 0/90/180/270` → `score` → `best angle · 1080p HEVC` → `shot_window_index.sqlite` → `purge`; a disk gauge that never crosses the `10 GB floor` line |
| `D03_phase3_asr_vlm` | `audio` → `mlx-whisper large-v3-turbo` → `words + timestamps`; `frames` → `Qwen3-VL-4B (4-bit MLX)` → `captions + grounding`; both → `SQLite` → `query` → `.lock.yaml` |
| `D04_phase4_compiler` | `story.yaml` → `declarative compiler` → `voice-first sizing · 30 fps grid` → `EditPlan` → `human approval` → `render` |
| `D05_phase5_voice_master` | `6 reference clips + QLoRA` → `Qwen3-TTS 1.7B` → `Whisper clarity check` → `voice`; `music vault` → `sidechain duck` → `2-pass loudnorm` → `−14.0 LUFS · −1.5 dBTP` |
| `D06_phase6_gates` | `render` → `Gate 1 · technical` → `Gate 2 · edit judge ≥ 4.70` → `Gate 3 · visual grounding` → `ship`; coral `reject` loop from any gate back to `fix`. Gates light at 23%, 57%, 91% of the clip (these map to narration 0.20, 0.32, 0.44) |
| `D07_open_stack` | Three model cards (Whisper, Qwen3-VL, Qwen3-TTS) seated on an `Apple Silicon · M4 Pro · MLX` base |

**B2 · Real-footage reels (`build_real.py`)**

Plain ffmpeg for picture, Pillow PNG overlays for labels. Do not import `src/vidx`, with the single guarded exception in `R03b`. Open the SQLite index only as `sqlite3.connect("file:<path>?immutable=1", uri=True)`. Cut film beats from each clip's `source_path` with its `in_sec`/`out_sec` in `04_plan/plan_v090_full_6ch_film_1_1x_16x9.json`, not from the rendered film (which has captions burned in).

`R02_raw_dual_fisheye` (base layer; add the label overlay after):

```bash
nice -n 10 ffmpeg -y -ss 10 -t 6.2 -i $REPO/samples_drive/LRV_20251221_065700_01_019.lrv -an \
  -vf "scale=1280:640:flags=lanczos,pad=1280:720:0:40:color=0x05070D,fps=30,format=yuv420p" \
  -c:v libx264 -preset medium -crf 14 $X/inserts/work/R02_base.mp4
```

`R03b_raw_vs_leveled_4angle` (the hero demo). Left 640×720: the raw `.lrv`. Right: 2×2 of 320×180 flat views from the same `.lrv`, using the pipeline's own numbers from `src/vidx/m01_reframe/reframe.py` (`input=dfisheye:ih_fov=193:iv_fov=193`, `output=flat:h_fov=82`):

```bash
LRV=$REPO/samples_drive/LRV_20251221_065700_01_019.lrv
nice -n 10 ffmpeg -y -ss 10 -t 6.1 -i $LRV -an -filter_complex "
 [0:v]fps=30,split=5[raw][a][b][c][d];
 [a]v360=input=dfisheye:ih_fov=193:iv_fov=193:output=flat:h_fov=82:yaw=0:w=640:h=360[v0];
 [b]v360=input=dfisheye:ih_fov=193:iv_fov=193:output=flat:h_fov=82:yaw=90:w=640:h=360[v1];
 [c]v360=input=dfisheye:ih_fov=193:iv_fov=193:output=flat:h_fov=82:yaw=180:w=640:h=360[v2];
 [d]v360=input=dfisheye:ih_fov=193:iv_fov=193:output=flat:h_fov=82:yaw=270:w=640:h=360[v3];
 [v0][v1][v2][v3]xstack=inputs=4:layout=0_0|w0_0|0_h0|w0_h0,scale=640:360[grid];
 [raw]scale=640:320,pad=640:720:0:200:color=0x05070D[l];
 [grid]pad=640:720:0:180:color=0x05070D[r];[l][r]hstack,format=yuv420p[v]" \
 -map "[v]" -c:v libx264 -preset medium -crf 14 $X/inserts/work/R03b_base.mp4
```

Check by eye which yaw shows the road and which the rider; label the four panels from what they show (`FRONT`, `RIGHT`, `REAR`, `LEFT`), never from an assumption. Leveling, in this order of preference:

1. Real: in a subprocess, `PYTHONPATH=$REPO/src $PY -c "from vidx.m01_reframe.imu_gyro import has_imu; print(has_imu('<lrv>'))"`. If true, generate the roll `sendcmd` file with that module's `write_gyro_roll_sendcmd` into `inserts/work/` and apply it with `sendcmd=f=…,v360@lvl=…:roll=0` as the pipeline does. Render the grid twice, unleveled and leveled, and wipe between them. Tag: `REAL · clip 019 · IMU-leveled`.
2. If the import or decode fails: keep the unleveled 2×2 from clip 019 and add, underneath, the real roll trace from `03_intel/gyro_roll_cmds/20251225_184.cmd` drawn as a moving graph. Tag: `REAL · 4-direction reframe (clip 019) · IMU roll trace (clip 184)`. Do not synthesise a fake "before".

`R09b_grade_before_after` (Chechi's shop; take the complete grade chain for that segment from `06_render/plan_v090_full_6ch_film_1_1x_16x9_filter_graph.txt`, the LUT alone is shown here):

```bash
SRC=$FILM/01_stabilized_5min/fs_a_8928943247_front_pov_s00_16x9_stab.mp4
LUT=$REPO/assets/luts/morning_kodak_warmth_v3.cube
nice -n 10 ffmpeg -y -ss 18.5 -t 5.3 -i $SRC -an -filter_complex "
 [0:v]fps=30,scale=1280:720:flags=lanczos,split[a][b0];
 [b0]lut3d=file='$LUT':interp=tetrahedral[b];
 [a][b]blend=all_expr='if(lt(X,W*(0.5+0.38*sin(2*PI*T/5.2))),A,B)',format=yuv420p[v]" \
 -map "[v]" -c:v libx264 -preset medium -crf 14 $X/inserts/work/R09b_base.mp4
```

Add a 3 px white wipe line and `SOURCE` / `GRADED` labels as an overlay.

The other reels:

| Id | Recipe |
|---|---|
| `R01_ride_montage` | Six 1.0 s cuts from `01_stabilized_5min/` and `01_flat_streams/`: `trip_20251221_019_sub01_front_pov`, `trip_20251222_085_front_pov`, `trip_20251225_179_front_pov`, `trip_20251225_181_rear_selfie`, `trip_20251225_182_rear_selfie_16x9_stab`, one of your choice. Hard cuts |
| `R01b_raw_fisheye_pip` | The `.lrv` from 25 s, 6.3 s, fitted to 1280×720 |
| `R03a_lens_order_ab` | One real `.lrv` moment reframed at yaw 0 twice: halves in file order, and halves swapped. Left `FRONT? (bug)`, right `FRONT (fixed)`. The string `[0:v:1][0:v:0]hstack` types on in mono. Tag: `REPRODUCED ON REAL CLIP 019` |
| `R04_four_direction_scan` | Clip `20251225_184`: 2×2 of `frames/20251225_184/wNNNN_y*.jpg`, 4 windows per second for the first 4 s; under each, real `clarity` and `faces` from the JSONL; ring the real `best_yaw`. Last 3 s: play `01_flat_streams_v2/20251225_184_w0013-0048_y180.mp4` full-window with `KEPT · 1080p HEVC` |
| `R05a_whisper_dialogue` | `trip_20251223_124_sub00_rear_selfie_16x9.mp4` 1.5–6.2 s. Lower third: the real `conversation` caption text for that beat from the plan JSON, revealed word by word across its real cue times; a waveform strip from the clip's own audio. Tag: `REAL DIALOGUE · transcript by local Whisper` |
| `R05b_vlm_grounding` | Three shots, about 1.8 s each: a rider selfie, `20251225_201_w0120-0123_y000.mp4` (campfire), Chechi `seg_048`. On each: the clip's real `whats_happening` text and its real verdict from `v090_full_film_visual_grounding.json`. No invented tags; no wildlife shot unless a real, non-reconstructed one is in the plan |
| `R06_yaml_to_shot_chechi` | Left 520 px: the real YAML lines of beat `ch2_45_thanking_chechi` (or the beat that maps to `seg_048`), key lines highlighted. Right: `seg_048` graded as in `R09b`. A connector animates from the `vo:` and `grade:` lines to the picture |
| `R07_ducking_and_lufs` | From `$X/work/audio/master.wav` and the narration WAVs: two filled envelopes over scene 07's time span (voice in cyan, residual music in amber), playhead moving, a meter reading the real `−14.05 LUFS` from `build_report.json`. Read those files; do not write there |
| `R09_film_sizzle` | Six cuts of about 1.05 s, each with its real grade applied: `seg_041` sunrise, `seg_048` Chechi, `seg_051` Nilgiri road, `seg_118` terraces, `seg_138` campfire, `seg_149` the dance |
| `R10_memories_montage` | `seg_049` (farewell, 3.7 s) dissolving to `seg_138` (campfire, 3.8 s), graded, slow 3% push-in |

**B3 · Real pipeline output on screen cards (`build_screens.py`)**

A card is drawn window chrome around **verbatim real content**. Read the file once, copy the exact text, and record the path and line range in `provenance`. Never retype or tidy numbers.

| Id | Content |
|---|---|
| `S02_drive_audit_and_disk` | Rows from `03_intel/drive_200gb_audit_and_reprocess_plan.md` (353 files, 200.66 GB, 192 masters, 105 remote); a disk gauge at the audit's 30 GiB free |
| `S05_sqlite_query` | Terminal card: `SELECT clip_key, COUNT(*) FROM windows GROUP BY 1;` with its real seven rows, then the totals 735 and 2,940. Do not show a `role` query |
| `S06_story_yaml` | Editor card, 12–16 real lines of the Chechi beat from `configs/story_v090_full_6ch_film.yaml` (read once; do not hold the file open) |
| `S08_gate_summary_and_packet` | 0–5 s: `07_verify/plan_v090_full_6ch_film_1_1x_16x9_cut_verify_sheet.jpg`, slow pan. 5–12.4 s: the real `v090_full_film_gate_summary.json` as a three-row card (verify PASS, judge value as written, visual grounding FAIL with `framing_failures: 1`), then a coral `DOES NOT SHIP` stamp. Show the judge score exactly as the file has it; do not print 4.46 |
| `S10_cost_ledger` | Terminal card scrolling the real rows of `cost_ledger.jsonl` (stage name and `estimated_usd`), running total pinned at `$0.00`, final line with the real row count |

**B4 · Verify (`verify_inserts.py`)**

```bash
$PY $X/inserts/scripts/verify_inserts.py     # ffprobe each file, hash it, write manifest.json and contact_sheet.jpg
```

**Acceptance**

| # | Check |
|---|---|
| B-1 | All 14 P0 inserts exist with `status: final`; P1 and P2 are either final or absent, never half-built |
| B-2 | Every file: 1280×720, 30/1 fps, H.264 `yuv420p`, no audio, duration within [Render, Render + 1.0 s] |
| B-3 | Every `real` and `screen` insert lists provenance, every listed path exists, and none is under `01_memory_cinema/` |
| B-4 | No frame is black or frozen: mean luma > 12 on 5 sampled frames, and first and last sampled frames differ |
| B-5 | Diagram text ≥ 26 px; the word "VidX" appears nowhere except inside a verbatim path |
| B-6 | `contact_sheet.jpg` (3 frames per insert) exists; numbers on screen cards match their source files exactly |
| B-7 | `du -sh inserts` ≤ 0.8 GB after `work/` is cleared; nothing written outside `inserts/` |

Estimated worker time 2–2.5 hours; P0 alone about 75 minutes.

### 5.3 Track C — Compositor upgrade and Veo prompt sync

**Owns:** `assemble_explainer.py`, `explainer_plan.yaml`, `veo_prompts.md`, `work/**`, `build_report*.json`, `momentiq_tech_explainer_1080p.mp4` and `.srt`, plus new `archive/v1/` and `tests_explainer/` (all under `projects/momentiq_tech_explainer/`).
**Reads:** `presenter/out/**`, `inserts/out/**`, `narration/**`, `veo_clips/**`.

**C0 · Preserve v1 (APFS clones, no extra disk)**

```bash
mkdir -p $X/archive/v1 && for f in momentiq_tech_explainer_1080p.mp4 momentiq_tech_explainer_1080p.srt build_report.json \
  explainer_plan.yaml assemble_explainer.py veo_prompts.md; do cp -c $X/$f $X/archive/v1/; done
cp -c $X/work/audio/master.wav $X/archive/v1/master_v1.wav && shasum -a 256 $X/archive/v1/master_v1.wav
```

**C1 · YAML schema v2 (`explainer_plan.yaml`)**

Leave every `narration`, `tts_text`, `mood`, `lead_in_sec`, `tail_sec` and the whole `render` timing block untouched. Add:

```yaml
version: 2
layout:
  stage: {x: 64, y: 188, w: 1040, h: 585, radius: 28}
  pip:   {x: 696, y: 554, w: 432, h: 243, radius: 18}
  callouts: {x: 1176, top: 128, w: 680, max_bottom: 650, max_visible: 3}
  act_a_min_sec: 3.0
presenter:
  manifest: presenter/out/presenter_manifest.json
  dock: {cx: 1708, cy: 822, d: 296}
  hero: {cx: 1500, cy: 470, d: 440}
  chip: "VISHNU · AI LIP-SYNC"
  keys:                      # scene id + narration fraction -> state; eased over 0.6 s
    - {scene: scene_01, at: -1.0, state: hero}     # -1.0 = scene start
    - {scene: scene_01, at: 0.08, state: dock}
    - {scene: scene_07, at: 0.06, state: hero}
    - {scene: scene_07, at: 0.25, state: dock}
  fade_out_before_end_sec: 1.2
inserts:
  manifest: inserts/out/manifest.json
  required_tier: P0
veo:
  tiers: {P0: [scene_01, scene_02, scene_10], P1: [scene_09, scene_03, scene_08], P2: [scene_04, scene_05, scene_06, scene_07]}
```

Per scene, add the rows of section 2.4:

```yaml
    inserts:
      - {id: R03a_lens_order_ab, from: 0.16, to: 0.50, slot: stage}
      - {id: D01_phase1_lens_gyro, from: 0.51, to: 0.70, slot: stage}
      - {id: R03b_raw_vs_leveled_4angle, from: 0.71, to: 1.00, slot: stage}
```

Copy changes required by the facts in section 1.4 and the brand rule:

- Scene 01 callout tag `MomentIQ / VidX` → `MomentIQ`. Fix the YAML header comment the same way.
- Scene 05: replace the callout detail `Closed vocabulary: road_ahead, rider_selfie, wildlife, camp_night.` with `Captions and grounding verdicts for every shot.`; replace the third callout's tag with `shot_window_index.sqlite · 735 windows`.
- Scene 07: add the three reveal labels (section 2.3) as `presenter_labels`.
- Scenes 02, 04, 08 (four callouts): `callout_style: compact`.
- Stat moves from section 2.4. Add the new facts (735 windows, 2,940 directions, presenter provenance) to the `facts` ledger with sources.

**C2 · Stitcher changes (`assemble_explainer.py`, bump `VERSION = "explainer-2.0"`)**

| Area | Change |
|---|---|
| `load_plan` | Validate v2 keys. Lint: Act A ≥ 3.0 s per scene; inserts in one slot do not overlap in time; stat and stage never coincide; callout column bottom ≤ 650; no drawn string contains "VidX" unless it is a file path |
| Timeline guard | Recompute section 4.2 and compare with a constant table; fail closed on any drift over one frame |
| `prepare_plate` | New mode `ambient`: the plate plays sharp for Act A, then cross-fades over 0.4 s to a `gblur=sigma=14`, 55%-brightness copy. If the Veo clip is shorter than Act A plus 1 s it holds its last frame instead of ping-ponging in focus |
| `build_elements` / `render_scene` | New `window` element: insert video → scale to slot → rounded-corner alpha (Pillow mask + `alphamerge`) → accent edge and shadow PNG → fade and 26 px rise in, fade out, at its `from`/`to`. Draws the insert's `tag` strip. `-ss 0 -t` trim, or `tpad=stop_mode=clone` when short. Cache key adds each insert's sha256 and the layout block |
| Callouts | `max_visible` rolling stack, and the `compact` style |
| `assemble_final` | After the `xfade` chain: presenter overlay. `[pres]fps=30,format=rgba` + circle mask `alphamerge` → ring PNG → `scale=w='D(t)':h='D(t)':eval=frame:flags=lanczos` → `overlay=x='CX(t)-w/2':y='CY(t)-h/2':eval=frame`. `D`, `CX`, `CY` are piecewise eased expressions generated from `presenter.keys` on the global timeline. Then the chip PNG and a `showwaves` strip from the voice stem. `mode: still` loops `poster.png` through the same graph |
| Audio | **No change.** Rebuild as v1 does and assert the result measures −14.0 ± 0.6 LUFS; report whether its sha256 equals `archive/v1/master_v1.wav` |
| Stubs | `--allow-stubs`: for any missing insert or presenter, generate a flat-colour clip with a Pillow label PNG (id, size, duration) into `work/stubs/`, output `*_DRAFT.mp4` only |
| New flags | `--lint`, `--layout-debug` (10 PNGs with zone boxes drawn), `--allow-stubs`, `--require-inserts {P0,P1,P2}`, `--require-presenter {lipsync,still,any}`, `--require-veo {none,P0,P1,all}` (keep the bare flag as `all`) |
| `run_qa` additions | Presenter manifest hashes match; all required inserts are `final` and their sha256 match; one frame grabbed at each insert's midpoint is non-black and differs from the same frame of a no-insert render inside the slot rect; a frame at t = 2.0 s and t = 115 s contains the presenter (mean luma inside the hero circle above background); no stub in a final build; free disk ≥ 10 GiB |
| `build_report.json` | Add `presenter` (mode, engine, QC numbers), `inserts` (id, tier, kind, provenance count), `veo_tiers_present`, `layout_lint: passed` |

**C3 · Veo prompt sync**

1. Append to `veo.composition`: `The lower-right corner of the frame stays empty and dark.`
2. Add one timing clause per scene, in `veo.prompt`, matching its extend mode: for hold scenes (08, 09, 10) `The main action completes within the first five seconds, then the scene settles into a slow, almost still hold.`; for the others `The main action plays out clearly in the first four seconds and then continues as gentle, loopable motion.`
3. Check each `visual_intent` against the diagram that follows it and align the objects: scene 03 gyroscope rings ↔ `D01` IMU node; scene 04 four screens ↔ `R04` 2×2; scene 08 three arches ↔ `D06` three gates. Change wording only where they disagree.
4. `--export-prompts` writes `veo_prompts.md` with, per scene: tier, the Act A length in seconds, and "followed by: <insert ids>". Put the three P0 scenes first so limited Flow credits go to the plates that are seen longest.
5. Scene `extend` values become `ambient` (01–07) and `hold` (08–10).

**C4 · Commands**

```bash
$PY $X/assemble_explainer.py --lint
$PY $X/assemble_explainer.py --plan-only                       # must print the section 4.2 table
$PY $X/assemble_explainer.py --layout-debug                    # work/layout_debug/scene_NN.png
$PY $X/assemble_explainer.py --export-prompts
nice -n 10 $PY $X/assemble_explainer.py --vo draft --allow-stubs               # C-only smoke build -> *_DRAFT.mp4
nice -n 10 $PY $X/assemble_explainer.py --require-inserts P0 --require-presenter any   # integration build
nice -n 10 $PY $X/assemble_explainer.py --require-inserts P1 --require-presenter lipsync --require-veo P0   # publishable
$PY -m pytest -q -p no:cacheprovider $X/tests_explainer
```

Check before the first real build that `narrate()` in cached mode reuses `work/vo_cache/` and does not re-synthesise. If any narration hash changes, stop: the presenter would be out of sync.

**Acceptance**

| # | Check |
|---|---|
| C-1 | `--lint` passes; `--plan-only` reproduces section 4.2 exactly (total 186.9332 s) |
| C-2 | Stub build completes with zero real inputs from A or B, and writes only `*_DRAFT.mp4` |
| C-3 | Integration build: H.264 1920×1080 30 fps, duration 186.93 ± 0.25 s, −14.0 ± 0.6 LUFS, true peak ≤ −0.5 dBTP, all v1 gates still pass |
| C-4 | Presenter is one continuous overlay: frames at each of the nine dissolve midpoints show a single sharp face (no double exposure) |
| C-5 | `--layout-debug` shows no overlapping zones in any scene; callouts never enter the presenter circle |
| C-6 | A final build refuses stubs, a hash mismatch, a missing required tier, or a missing P0 Veo plate when `--require-veo P0` is set |
| C-7 | Tests in `tests_explainer/` cover: timeline table, lint rules, presenter keyframe expressions, insert trim/hold, brand lint |
| C-8 | `veo_prompts.md` regenerated with tiers and both new clauses; all on-screen brand text reads MomentIQ |
| C-9 | A re-run with nothing changed re-renders no scene; changing one insert re-renders only its scene |

Estimated worker time 2 hours.

---

## 6. Integration order

```
T0   launch A, B, C together
     C: C0 → C1 → C2 with stubs → C-2 passes            (needs nothing from A or B)
     B: P0 inserts land one by one in inserts/out/
     A: A0 → A2 → scene-09 smoke test → full pass → QC
I1   B reports "P0 final"            → C integration build with --require-presenter any (stub or still)
I2   A reports manifest + QC         → C build with --require-presenter lipsync
I3   Orchestrator review (section 7) → fixes go back to the owning track only
I4   B P1/P2 land                    → C rebuild with --require-inserts P1
I5   Vishnu drops Veo plates         → C build with --require-veo P0 (then P1, all)
I6   Publishable build, v1 gates + v2 gates green, report written
```

Nothing in I1 to I4 waits on Veo. If Track A ends in `mode: still`, the video still ships with a still presenter and can be upgraded later by re-running A and one C build.

After v0.9.1 lands: if the film's numbers change, re-voicing scene 08 or 09 is a v2.1 job. Re-synthesise that one line, re-run Track A's A3 and A4 (minutes), update the frozen table in C, rebuild.

## 7. Orchestrator review at I3 (things only eyes and ears can judge)

1. Watch `presenter/out/preview_scene_01.mp4`, `_07`, `_10` with sound. Are the lips believable on "motorcycle", "five", "MomentIQ"? Is any chin seam visible?
2. Watch the full build once at 1× on a laptop screen. Does the presenter at 296 px look like Vishnu talking, or like a mask?
3. In scenes 03, 05, 06, 09: does each insert appear on the word it illustrates?
4. Is any diagram text too small to read at normal viewing size?
5. Listen once for how the voice says "Qwen three V L", "LUFS" and "Moment I Q" (still unheard since v1).

## 8. Budgets

| Track | New disk (cap) | Biggest items |
|---|---:|---|
| A | 1.5 GB | weights about 0.55 GB, source 0.09 GB, venv (mostly cache-linked), outputs under 0.1 GB |
| B | 0.8 GB | 27 inserts at 1280×720, temporary work files |
| C | 1.2 GB | scene intermediates (replace v1's 0.45 GB), final about 0.3 GB, v1 archive is cloned |
| **Total** | **≤ 3.5 GB** | 24 GiB free today, so at least 20 GiB remains; floor is 10 GiB |

Lip-sync weights on disk: about 0.55 GB against the 4 GB limit. Cloud cost: $0.00. The only network traffic is one 85 MiB YouTube download, two weight files and one small git clone.

## 9. Open decisions for Vishnu

| # | Question | Default if unanswered |
|---|---|---|
| D1 | **Wav2Lip weights are, as I recall, licensed for research and non-commercial use** (trained on LRS2). Fine for a personal channel video; a problem if this explainer is monetised or used to sell MomentIQ. The alternatives are MuseTalk (over the 4 GB cap, hard install) or a real recorded clip | Build with Wav2Lip, mark the presenter `AI LIP-SYNC`, do not publish commercially until confirmed |
| D2 | The source is a 372 px inset from a 565 kbps stream. Do you have the original recording, or 20 seconds to record a fresh webcam clip? Either goes to `presenter/source/override.mp4` and will look clearly better | Use YouTube |
| D3 | Scene 08 says the first cut "scored 4.46 … Rejected"; the file on disk now says 4.63, with gate 3 failing. v2 shows the real file and keeps 4.46 as text | Keep narration; revisit in v2.1 after v0.9.1 |
| D4 | Scene 05's "closed vocabulary" role tags are not in the current index (the VLM queue is all pending). v2 rewords two callouts and demos real captions and grounding verdicts instead | Reword as in C1 |
| D5 | A realistic synthetic face and voice needs YouTube's "altered or synthetic content" disclosure switched on at upload. The video also discloses itself in scene 07 and on the chip | Disclose |
| D6 | Flow credits: only scenes 01, 02 and 10 are required for a publishable build; the rest improve it | Generate P0 first |

## 10. Risks

| Risk | Sign | Response |
|---|---|---|
| Weight mirrors moved or sizes differ | A3 `curl -I` returns 404 or an odd size | Try the next candidate; search Hugging Face for `wav2lip_gan.pth`; record the sha256 actually used |
| Checkpoint will not load with `weights_only=True` | `UnpicklingError` | Stop and escalate. Do not unpickle unrestricted from an unverified mirror |
| MPS operator gap or slowness | Errors or under 5 frames/s | `PYTORCH_ENABLE_MPS_FALLBACK=1`; then CPU (12 cores; slower but small model) |
| Mouth looks soft or seams show | A-4 passes but the preview looks wrong | Tune pads and feather; try the second window; as a last resort accept `mode: still` |
| Jaw of the original speech shows through | Chin moves off-beat | Prefer the quietest window (already in the score); raise the blend ellipse to 60% |
| Cursor crosses the inset in the chosen window | Visible in `ref_sheet.jpg` | Next-ranked window |
| `.lrv` IMU not decodable | `has_imu` false or import error | R03b fallback 2 (no fake "before") |
| Other worker changes a read-only source mid-build | Missing file or changed numbers | Tracks read v0.9.0 artifacts only, snapshot text once, and record provenance; re-run the one insert |
| GPU and encoder contention with the film render | Slow builds | `nice -n 10`; B uses `libx264`; run A's full pass after its smoke test, not alongside a C final encode |
| Disk falls toward the floor | `df` under 12 GiB | Stop, clear own `work/`, report |

## 11. Launch briefs (paste one per `sonnet` worker)

**Track A**

> You are Track A of the MomentIQ explainer v2 build. Read `/Users/vishnunarayanvenugopal/.gemini/antigravity/brain/f941d749-6962-4201-92f4-a667eb5ba12a/fable_vidx_explainer_v2_plan.md`, sections 1.2, 3, 4 and 5.1, and follow 5.1 exactly. Goal: `projects/momentiq_tech_explainer/presenter/out/presenter_full.mp4` (a 186.9332 s, 5,608-frame lip-synced circular-inset clip of Vishnu) plus its manifest, QC report, reference clip, keyframes and three previews. You may write only inside `projects/momentiq_tech_explainer/presenter/`. Obey every rule in section 4.1: no `uv run`/`sync`/`add`, no state-changing git, nothing in `src/vidx`, `configs`, `tests` or `projects/full_bike_trip_film`. Use your own venv at `presenter/.venv`. The model facts in section 3 are unverified: check each weight URL and size before downloading, load checkpoints with `weights_only=True`, and stop and report if that fails. Smoke-test scene 09 before the full pass. Finish by reporting each acceptance check A-1 to A-8 with its measured value, the manifest `mode`, anything you could not verify, and disk used.

**Track B**

> You are Track B of the MomentIQ explainer v2 build. Read the plan at `/Users/vishnunarayanvenugopal/.gemini/antigravity/brain/f941d749-6962-4201-92f4-a667eb5ba12a/fable_vidx_explainer_v2_plan.md`, sections 1.3, 1.4, 2.4, 4 and 5.2, and follow 5.2 exactly. Goal: up to 27 insert clips (1280×720, 30 fps, silent) and `manifest.json` in `projects/momentiq_tech_explainer/inserts/out/`, built in tier order P0, P1, P2. You may write only inside `projects/momentiq_tech_explainer/inserts/`. Everything else is read-only; another worker is actively editing `src/vidx`, `configs` and `projects/full_bike_trip_film`, so never write there, never import `src/vidx` except the one guarded call described for `R03b`, open the SQLite index only with `immutable=1`, and use v0.9.0 artifacts, not v0.9.1. Obey section 4.1. Real inserts must use real footage and verbatim real numbers with provenance recorded; never use `01_memory_cinema/`. All text is Pillow (this ffmpeg has no `drawtext`). Brand text is MomentIQ. Update the manifest after each insert. Finish by reporting B-1 to B-7 with measured values, which inserts are final, which fallback R03b used, and any source that did not match the plan.

**Track C**

> You are Track C of the MomentIQ explainer v2 build. Read the plan at `/Users/vishnunarayanvenugopal/.gemini/antigravity/brain/f941d749-6962-4201-92f4-a667eb5ba12a/fable_vidx_explainer_v2_plan.md`, sections 2, 4 and 5.3, and follow 5.3 exactly. Goal: upgrade `projects/momentiq_tech_explainer/assemble_explainer.py` and `explainer_plan.yaml` to v2 (proof windows, global presenter overlay, ambient Veo plates, new lints, flags and QA), regenerate `veo_prompts.md`, and produce builds as inputs arrive. You own only: `assemble_explainer.py`, `explainer_plan.yaml`, `veo_prompts.md`, `work/`, `build_report*.json`, the output MP4 and SRT, `archive/v1/`, `tests_explainer/` (all under `projects/momentiq_tech_explainer/`). `presenter/`, `inserts/`, `narration/`, `veo_clips/` are read-only. Start with C0 (archive v1). The narration and timeline are frozen: do not change any narration text, lead-in, tail, crossfade or fps, and do not re-synthesise audio. Build against stubs first (`--allow-stubs`) so you never wait for Tracks A or B. Obey section 4.1: call `.venv/bin/python` directly, no `uv run`, no state-changing git, nothing outside your files. Finish by reporting C-1 to C-9 with measured values, the exact command for the integration build, and anything you could not verify.
