# MomentIQ (VidX) `v0.3.0` — Release Notes (2026-12-08)

## Highlights Shipped in `v0.3.0` (`M1 → M2 → M3`)

1. **`v0.3-M1` — 360° Spatial Scene Atlas, Deep Insta360 Binary Telemetry, Posing Stills & Conversation Nuggetizer**
   - **`SpatialSceneAtlas` (`m03_intel/spatial_atlas.py`)**: Documents every reframed 360° compass angle (`road_ahead`, `rider_selfie`, `companion_or_group`, `campfire_or_activity`, `landscape_vista`, `occluded_torso_or_mount`, `pitch_dark_empty`) using Apple Vision Neural Engine face detection (`VNDetectFaceRectanglesRequest`), night-star vs torso-occlusion detection, and deictic speech-to-yaw linking (`160` spatial windows across Wayanad).
   - **13-Stream Insta360 Binary Trailer Telemetry (`m01_ingest/telemetry.py`)**: Extracts binary `0x0700` GPS (`lat`, `lon`, `altitude_m`, `speed_kmh_mean`), `0x0300` 1000 Hz IMU motion state (`stationary_camp`, `highway_cruise`, `walking_handheld`, `cornering_action`, `offroad_climb`), `0x0a00` camera highlight marks, local IST solar phase, and offline South-India route gazetteer across all `50` parent assets.
   - **Conversation Nuggetizer & Posing-Still Photo Extractor (`m03_intel/nuggets_and_stills.py`)**: Slices long takes into tight `<=8.5s` `ConversationNugget`s (`61` nuggets classified into `punchline_banter`, `awe_reaction`, `local_hospitality`, `story_exposition`, and quarantined `camera_meta_junk`), polishes Manglish subtitles, scores `EditorialSignals` (`95` `HERO_MOMENT`s), and auto-extracts `40` crisp high-resolution `PosingStillMoment` photo JPEGs.

2. **`v0.3-M2` — `Rumik-OSS-1` Expressive Indian-English Storyteller + Natural Rider Script (`m05_audio/storyteller_tts.py`)**
   - Upgraded primary TTS from `Kokoro-82M` (`lang_code="h"`) to **`rumik-ai/rumik-oss-1-mlx-8bit`** (`voice="Aisha"`, `24 kHz` Mimi neural codec) with native `"Indian English accent"` conditioning, per-beat emotional delivery (`happy`, `sad`, `excited`, `professional` + pace control), inline `<sigh>` / `<chuckle>` human vocalizations (stripped cleanly from on-screen karaoke captions), `18 ms` raised-cosine micro-fades, and `-52 dBFS` warm studio room-tone joins.
   - Wired pluggable `VIDX_TTS_ENGINE=chatterbox` + `VIDX_VOICE_REF_WAV` hook ready for weekend `Chatterbox-Turbo` zero-shot creator voice cloning.

3. **`v0.3-M3` — 4-Stage Automated Cinema Color Grading (`.cube` 3D LUTs), 75.7% Hard-Cut + J-Cut Grammar & 1080p Masters**
   - **4-Stage Color Grading (`m06_render/color.py`)**: Generates 4 calibrated tetrahedral `.cube` 3D Film LUTs (`dawn_highway_gold`, `forest_reserve_emerald`, `twilight_astro_indigo`, `morning_kodak_warmth`) combined with per-clip soft-knee sky highlight recovery (`clipped_white_pct > 18%` reduced from **`11` beats in `v0.2` down to `0` beats in `v0.3`**), Stage-2 LAB white-balance normalization (`seg_36` icy-cyan shutter cast improved from `-21.04` to `-5.93`), and skin-protected night campfire grading (`0` crushed-black dead frames).
   - **Cinema Cut Grammar & 1080p Renders (`m04_director/story_film.py`, `m05_audio/audio.py`, `m06_render/render.py`)**:
     - Replaced `36/37` dissolves with **`28/37` (`75.7%`) crisp hard cuts** + **`5` (`0.42s`) Cinema J-Cut audio pre-laps** + `minterpolate=mi_mode=blend` smooth slow-motion.
     - **Wayanad `v0.3` Master Film (`1920x1080`, `16:9` @ `12 Mbps`)**: `403.0s` (`6m 43.0s`), `38` beats (`26` `Rumik-OSS-1` VO + `8` live conversations + `4` musical/2.5D VFX swells), `-13.98 LUFS`, `PASS = True`, `defects = []`.
     - **Wayanad `v0.3` Highlight Reel (`1080x1920`, `9:16` @ `12 Mbps`)**: `209.9s` (`3m 29.9s`), `20` beats (`12` `Rumik-OSS-1` VO + `6` live conversations + `2` musical/2.5D VFX swells), `-13.97 LUFS`, `PASS = True`, `defects = []`.

4. **Test Suite & Cloud Spend**
   - `25/25` unit & end-to-end integration tests passing (`uv run pytest`).
   - Total GCP / API spend: **`$0.0000 USD`**.
