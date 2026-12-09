# MomentIQ (`VidX`) `v0.5.0` Release Notes — 5-Summit Full Bike Trip Odyssey, Expressive `Qwen3-TTS 1.7B` Creator Voice & Color Grading 3.0

## Highlights (`$0.00` Cloud Spend)

1. **Full 8-Day Bike Trip Library Processed (`198` Trip Clips, `28` Christmas/Unrelated Files Excluded)**:
   - Stream-processed `2025-12-21` through `2025-12-28` (`#018..#220`) from `My Drive/insta360/Originals` + `Camera-DCIM`, extracting `392` native `1080p` (`1920x1080` & `1080x1920`) `lanczos` streams and 4-direction 360° compass atlases while keeping temporary disk usage under `4 GB`.
   - Re-architected the storyline into a unified **5-Chapter South India Mountain Odyssey**: **Bengaluru & Wayanad → Ooty & The Nilgiris → Kinnakorai Ridge → Kodaikanal Pine Cathedral & Highland Camp → Poondi Misty Village & Terraced Valley** (`src/vidx/m04_director/full_trip_odyssey.py`).

2. **Expressive Clause-Paced `Qwen3-TTS 1.7B` Creator Voice Clone (`src/vidx/m05_audio/storyteller_tts.py`)**:
   - Upgraded primary TTS engine to `mlx-community/Qwen3-TTS-12Hz-1.7B-Base-8bit` conditioned on studio-cleaned DJI Mic Mini creator voice references (`assets/voice_refs/creator_dji_mic/`).
   - Added Clause-Level Human Breath Architecture (`5–13` word breath clauses joined by `280–440 ms` studio room-tone breath pauses) and mood-adaptive emotional temperature (`0.75–0.83`), delivering calm `~130–142 WPM` documentary narration with zero formant pitch warping.

3. **Color Grading 3.0 — Neutral-Axis-Locked Optical Naturalism (`src/vidx/m06_render/color.py`)**:
   - Rebuilt all four `33x33x33` `.cube` 3D LUTs (`*_v3.cube`) with strict neutral-axis invariance (`R == G == B -> out_R == out_G == out_B`), gentle Rec.709-native `1.05–1.07` contrast, subtractive Helmholtz-Kohlrausch sky/foliage depth, YCbCr skin-tone protection, `2200K` tungsten fairy-light white-balance taming, and subtle `cas=0.10–0.12` optical micro-clarity.

## Verified `v0.5.0` Master Renders

- **`plan_full_bike_trip_odyssey_16x9.mp4`**: `1920x1080`, `329.23s` (`5m 29s`), `47` beats, `4` live DJI Mic Mini dialogue beats, `43` expressive `Qwen3-TTS 1.7B` creator VO beats, `-14.00 LUFS`, `Verify = PASS`, **`EditJudge = 4.83 / 5.00` (`5.0/5.0` Clarity, Continuity, Pacing, Story, VFX)**.
- **`plan_full_bike_trip_reel_9x16.mp4`**: `1080x1920`, `158.42s` (`2m 38s`), `22` native-vertical beats, `3` live dialogue beats, `19` expressive creator VO beats, `-14.00 LUFS`, `Verify = PASS`, **`EditJudge = 4.83 / 5.00` (`5.0/5.0` Clarity, Continuity, Pacing, Story, VFX)**.
