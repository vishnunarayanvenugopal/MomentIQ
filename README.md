# VidX — Local-First AI Video Intelligence, Story Director & Deterministic Editing Engine

VidX transforms raw **Insta360** (`.insv`/`.lrv` + FlowState `.mp4`) and smartphone/action-cam footage into beat-synced, narrated, and captioned **16:9 YouTube Story Films** and **9:16 Instagram Reels**.

## Frozen Baseline: `v0.1.0`

- **Phase 1 (`m01_ingest`, `m01_reframe`)**: Insta360 `.insv`/`.lrv` pairing, Google Drive FlowState-first batch discovery (`m08_catalog`), VLM-assisted multi-view extraction, and 2-pass affine horizon-lock stabilization (`stabilize.py`) + embedded Insta360 `0x0300` IMU trailer parser.
- **Phase 2 (`m02_triage`)**: Scene cut detection, blur/exposure/occlusion VQA scoring, quarantine filtering, and contact-sheet generation.
- **Phase 3 (`m03_intel`)**: Local Apple Silicon `Qwen3-VL-4B-Instruct-4bit` visual analysis, `ocrmac` text detection, `mlx-whisper` parent-level speech transcription with wind-burst rejection, and date/gap episode clustering.
- **Phase 4 (`m04_director`)**: Audio-first elastic timeline planning, user story-outline enhancer (`story_enhancer.py`), 32-beat Extended Director's Cut compiler (`story_film.py`), and teacher-to-student pacing distillation log (`datasets/sft_director_pacing.jsonl`).
- **Phase 5 (`m05_audio`)**: Local `Kokoro-82M` calm Indian-accented neural storyteller (`hm_psi,hm_omega` on native `lang_code='h'` G2P at `0.88x` speed), live conversation priority, 3-movement crossfaded mood soundtrack, 4-guard `sidechaincompress` ducking, and 2-pass `-14.0 LUFS` EBU R128 mastering.
- **Phase 6 & 7 (`m06_render`, `m07_verify`)**: Deterministic FFmpeg `xfade` rendering, 5-word kinetic karaoke captions with speaker-aware gold/cyan accents, chapter stamps, starry-night-safe `blackdetect`/`freezedetect` QA, and automated cut verification contact sheets.
- **Cost Guard (`core/cost_guard.py`)**: Strict `$0.00` unapproved cloud spend enforcement with itemized ledger receipts.

## Quick Verification

```bash
uv run pytest
```
