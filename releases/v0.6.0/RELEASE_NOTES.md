# MomentIQ (`VidX`) `v0.6.0` Release Notes — 100% Full-Duration Multimodal Story Mining, 6-Emotion Scene-Coupled `Qwen3-TTS 1.7B` Voice Engine 2.0 & 16m 37s Long-Form 5-Summit Documentary

## Highlights (`$0.00` Cloud Spend)

1. **100% Full-Duration Multimodal Pass Across All `200 / 200` Bike Trip Recordings (`3h 50m` Raw Footage, Zero Shortcuts)**:
   - Completed full-duration end-to-end audio/dialogue (`mlx-community/whisper-large-v3-turbo`, uncapped sliding VAD + Indic-to-English translation) and multi-window 360° visual storyboard + `Qwen3-VL-4B-Instruct-4bit` + Apple Neural Engine `ocrmac` analysis across all `200` bike trip recordings (`2025-12-21` through `2025-12-28`, `#018..#220`) from `My Drive/insta360/Originals` + `Camera-DCIM` + root FlowState exports, strictly excluding all `Dec 16` Christmas and `Jan 24` unrelated files.
   - Uncovered **`904` spoken dialogue nuggets** and major real trip chapters previously hidden inside mid/late clip windows:
     - **Wayanad Unplanned Bus-Stop & ChatGPT Search (`20251222_071`)** -> calling packed resorts -> **Rs. 500** Edakkal clifftop lifeline (`#055`) -> windy tent staking (`#057/#058`) -> **3-Maggi** camp stove morning & **Chechi's Kitchen** (`#069..#083`).
     - **Kinnakorai Villager Tea & Homemade Chai Powder Invite (`#124`)** + Night **`POLICE CHECK POST`** wild-elephant warning (`#129`).
     - **Palani Windmill Plains & Green-Mango Stop (`#140..#145`)** -> 2,000m Kodaikanal fog & waterfall climb -> Christmas morning Pine Cathedral -> Forest Dept wildlife camping restriction (`#184/#199`) -> uncle's fairy-lit highland river camp with camp dogs **Tundra & Leo**, wood-fire cooking history (`#200`), and **carbon-fiber composite** fire talks with a solo Chennai cyclist (`#204/#205`).
     - **Post-Midnight (`12:15 AM`) Freezing Camp Banter (`#209`)** -> Poondi painted tea shed & **mountain puppy** (`#212/#213`) -> 10-minute wooden homestay cabin & hot **chicken curry** banter (`#215/#216`) -> sunlit terraced valley finale (`#218..#220`).

2. **6-Emotion Scene-Coupled `Qwen3-TTS 1.7B` Creator Voice Engine 2.0 (`src/vidx/m05_audio/storyteller_tts.py`)**:
   - Curated `6` speaker-verified (`MFCC cosine >= 0.965`, `SNR 39.6–49.4 dB`, `0.52s` clean silence tail, `0.0%` reference word spillover) real DJI Mic Mini emotional voice references (`assets/voice_refs/creator_dji_mic/v06_six_emotion_manifest.json`):
     `dawn_anticipation`, `open_road_euphoria`, `hushed_wonder_tension`, `gritty_tired_honesty`, `warm_smiling_gratitude`, and `midnight_campfire_intimacy`.
   - Upgraded synthesis to **Full-Thought Prosody** (`split_into_full_thought_sentences`, zero mid-sentence comma-chopping) + pitch-invariant WSOLA `atempo` pace governing (`127–139 WPM`, zero formant warp) + `-2.2 dBTP` EBU R128 / brickwall true-peak safety ceiling for clean AAC mastering.

3. **Cut-Aligned Chunked Long-Form Renderer & Color Grading 3.1 Natural Chroma Guard (`src/vidx/m06_render/`)**:
   - Scaled `m06_render/render.py` to 140+ clip long-form films via cut-aligned VideoToolbox chunk encoding (`0.002s` A/V delta over `16m 37s`) and fresh per-run caption PNG regeneration.
   - Added a post-LUT Natural Chroma Guard in `m06_render/color.py` that proportionally tames extreme `2200K` tungsten fairy-light casts and camera Vivid profiles into natural `106–134` HSV cinema saturation while preserving neutral-axis invariance.

## Verified `v0.6.0` Master Renders

- **`plan_full_bike_trip_odyssey_16x9.mp4`**: `1920x1080`, **`997.13s` (`16m 37s`)**, `144` beats (`70` 6-emotion `Qwen3-TTS 1.7B` creator VO + `27` live DJI Mic Mini conversations + `47` ambient mountain breathing swells), `-14.11 LUFS`, `Verify = PASS (0 defects)`, **`EditJudge = 4.83 / 5.00` (`5.0/5.0` Continuity, Pacing, Story/Dialogue, VFX/Captions)**.
- **`plan_full_bike_trip_reel_9x16.mp4`**: `1080x1920`, **`187.46s` (`3m 07s`)**, `25` native-vertical beats (`21` 6-emotion creator VO + `4` live conversations), `-14.02 LUFS`, `Verify = PASS (0 defects)`, **`EditJudge = 5.00 / 5.00` (`5.0/5.0` across all 6 rubrics)**.
