# MomentIQ / VidX: Handoff Guide

Read this first if you cloned `github.com/vishnunarayanvenugopal/MomentIQ` and want to understand or continue the work.
The raw footage, rendered videos, model weights and music are **not** in git (see "What is not in git"). Everything needed to
re-create them (code, configs, plans, prompts, checks) is.

Last updated: 2026-12-27. Last committed film: **v0.9.2** (4K YouTube master, Vishnu 4-emotion voice),
published at https://youtu.be/BdevWvdxwDE. Security and fresh-clone audit: section 13.

---

## 1. Purpose

MomentIQ (repo and Python package name: **VidX**, `src/vidx`) is a local-first video intelligence and story-editing engine.
It takes a large Google Drive trip archive (Insta360 360° footage, DJI Mic Mini audio, phone clips), understands it with local
models on Apple Silicon, writes a story, narrates it in the author's own cloned voice, edits it deterministically with FFmpeg,
and refuses to ship unless automated gates pass. Cloud spend is **$0.00**: `GEMINI_API_KEY` must stay unset (a cost guard in
`src/vidx/core/cost_guard.py` enforces it).

Deliverables built so far:

| Deliverable | What it is | Where the recipe lives |
| --- | --- | --- |
| **v0.9.2 "Five Summits Unplanned"** | 15 min, 3840x2160, 6-chapter bike-trip film, -14 LUFS, Vishnu 4-emotion voice | `configs/story_v092_final_4k_youtube.yaml`, `src/vidx/m04_director/build_v090_full_film.py`, `build_v092_vishnu_4emo_vo.py` |
| **MomentIQ promo v3** | Faceless 1080p tech explainer for the project | `projects/momentiq_tech_explainer/build_promo_v3.py`, `build_promo_v3_vishnu.py` |
| **Vantage LinkedIn video** | 163 s explainer (16:9 and 4:5) for the separate "Vantage" app repo | `projects/vantage_linkedin_video/` |
| **VFX / B-roll vault** | 30 reusable Veo clips (wipes, overlays, plates) on Drive | `projects/momentiq_broll_vault/` |

## 2. Architecture and pipeline phases

Module map (`src/vidx/`), in pipeline order:

| Phase | Module | Job |
| --- | --- | --- |
| 1 Ingest and reframe | `m01_ingest`, `m01_reframe` | Pair `.insv`/`.lrv`, read Insta360 IMU trailer, project 360° to flat views (lens-order fix, VideoToolbox hwaccel), 2-pass stabilizer, X5 IMU gyro roll (`imu_gyro.py`) |
| 2 Triage | `m02_triage` | Scene cuts, blur/exposure/occlusion quarantine, contact sheets |
| 3 Intelligence | `m03_intel` | Qwen3-VL shot understanding, `ocrmac` signs, `mlx-whisper` speech, episode clustering, story essence, **shot-window SQLite index** (`shot_window_index.py`) and disk-safe rolling crawler (`rolling_batch_crawler.py`) |
| 4 Director | `m04_director` | Declarative story compiler (`v083_declarative_compiler.py`), story enhancer, full-film runner (`build_v090_full_film.py`), orientation audit, v0.9.2 voice builders |
| 5 Audio | `m05_audio` | Qwen3-TTS / Chatterbox / Kokoro narration with a content-addressed cache, music vault with downbeat snapping, mid-band ducking, 2-pass -14 LUFS master |
| 6 Render | `m06_render` | Grade-before-VFX, 2.5D text, chunked `h264_videotoolbox`/HEVC render, kinetic captions |
| 7 Verify and judge | `m07_verify`, `m09_judge` | Black/freeze/loudness QA, edit judge, Qwen3-VL visual grounding. The **3 gates are fail-closed**: any failure blocks the release |
| Catalog | `m08_catalog` | Drive FlowState-first batch discovery (uses the `gdrive` CLI), CSV feedback loop |

How a film is declared: a story YAML in `configs/` (`story_v083_first_5min.yaml` -> `story_v090_full_6ch_film.yaml` ->
`story_v091_feelgood_6ch_film.yaml` -> `story_v092_final_4k_youtube.yaml`) lists chapters, beats, narration lines, emotion tags and
**queries** against the shot-window index. The compiler resolves them to a plan JSON in `projects/full_bike_trip_film/04_plan/`.
Narration is synthesized **before** cutting, so each clip is sized as `lead_in + speech + payoff hold` (no `atempo` squeezing).
Each film stage reads the previous stage's JSON, so any stage can be re-run alone.

Design lessons recorded in the plans (read `docs/handoff/fable_*.md`): audio-first pacing, one voice reference per mood, no
invented numbers on screen, cache digests must match exactly or TTS is silently re-run, and render in cut-aligned chunks.

## 3. Environment setup

Requirements: Apple Silicon Mac (MLX, VideoToolbox), Python 3.11+ (3.13 used), FFmpeg 7+, `uv`.
**This Mac's FFmpeg has no `drawtext`, `subtitles` or `ass` filters**, so all on-video text is Pillow PNG overlays. Do not try
`drawtext`.

```bash
git clone git@github.com:vishnunarayanvenugopal/MomentIQ.git && cd MomentIQ
uv sync --extra dev                  # creates .venv from pyproject.toml / uv.lock
unset GEMINI_API_KEY                   # must stay unset; scripts also strip it
.venv/bin/pytest -q                  # whole suite should pass
```

What to expect from the tests: on the author's Mac (all local media present) 286 pass. On a fresh clone 264 pass and
22 skip, because those 22 need footage, music or voice clips that are not in git. A skip is not a failure; a fail is.

Two optional environment variables make the project scripts work on another machine:

| Variable | Used by | Default |
| --- | --- | --- |
| `MOMENTIQ_REVIEW_DIR` | `build_promo_v3*.py`, `build_vantage_linkedin.py` (where review contact sheets are written) | the author's local review folder if it exists, otherwise inside the project folder |
| `VANTAGE_REPO` | `build_vantage_linkedin.py`, `render_cards.py` | `meta.vantage_repo` in `plan.yaml` (`~/Desktop/Vantage` on the author's Mac) |

Run scripts with `.venv/bin/python` (or `env -u GEMINI_API_KEY PYTHONPATH=src .venv/bin/python -m ...`), not bare `uv run`,
inside the long builds (they call into subprocess FFmpeg and rely on the repo venv).

Models (all local, auto-downloaded to the Hugging Face cache on first use):

| Use | Model |
| --- | --- |
| Narration (primary, Vishnu clone) | `mlx-community/Qwen3-TTS-12Hz-1.7B-Base-8bit` (ICL with reference clip, QLoRA alpha 0) |
| Narration (neutral fallback) | `mlx-community/chatterbox-turbo-8bit`, `mlx-community/Chatterbox-TTS-8bit`; Kokoro-82M-bf16 (original calm narrator) |
| Speech recognition / read-back | `mlx-community/whisper-large-v3-turbo` (also `whisper-small-mlx`) |
| Visual understanding and grounding | `mlx-community/Qwen3-VL-4B-Instruct-4bit` (via `mlx-vlm`) |
| OCR | `ocrmac` (Apple Vision) |

Other local tools: `gdrive` CLI (authenticated to Drive; used by `m08_catalog/drive_batch.py`) and `rclone` (backup route).
Planning/review documents in this repo were written by Claude Fable via the Claude CLI (see section 9).

## 4. Where the raw data lives (Google Drive)

| Folder | Drive folder ID |
| --- | --- |
| Insta360 root | `1pt9IrIW5iYnKtvgIKC1kUePIoYjnFa4g` |
| Originals (`.insv` / `.lrv`) | `1euaqaE_VspC2PpfCUUm23W32EnOshTux` |
| Camera DCIM | `18AJ2M0vAF105ZJsZKD7Rdz66DkG8j-EQ` |
| MomentIQ VFX & B-roll vault | `1D6aUsRS8UeA5ALeN9tEPviN31zsdJqjo` |

These IDs are not secrets on their own: an ID only opens a folder for an account that has been given access. All four
are private. Checked on 2026-12-27 without a login: the three footage folders return "not found" and the vault folder and
all 30 vault files redirect to sign-in. **Keep them private. Do not switch any of them to "anyone with the link"**, because
the IDs are published here. To continue the work on the author's footage you need the author to share the folders with
your Google account, then run `gdrive auth login` (or configure `rclone`) yourself.

Known issue (2026-12-27): with the credentials currently on the author's Mac, `gdrive readonly ls <id>` and `rclone lsf`
list the vault folder but return an empty list for the three footage folders. The IDs match the earlier crawl dumps, so
the likely causes are a different Google account or a narrower OAuth scope. Confirm in the Drive web UI and re-authenticate
before running the crawler. Also note that `rclone` warns its shared Google client ID is being retired; create your own
client ID (https://rclone.org/drive/#making-your-own-client-id).

Trip archive is about 200 GB; the local SSD cannot hold it, so the crawler streams one batch at a time with a **10 GB free-space
hard floor** (see `docs/handoff/drive_200gb_audit_and_reprocess_plan.md`, `fable_full_film_master_plan.md`). Local working data
sits under `projects/` (git-ignored): `full_bike_trip_film/{01_flat_streams,01_flat_streams_v2,01_memory_cinema,03_intel,04_plan,05_audio,06_render,07_verify}`,
`wayanad_story_film`, `voice_lab`, and so on. `media_sets/`, `samples_*`, `assets/music_*` are also local-only.

## 5. Rebuild the v0.9.2 4K film

Prerequisites: flat streams extracted under `projects/full_bike_trip_film/01_flat_streams*` and the shot-window index
(`03_intel/shot_window_index.sqlite`) built by the crawler; music vault in `assets/music_vault/` (local); and the memory
cutaway plate image (below).

Memory cutaway plate: the story YAMLs point `memory_cutaways.real_riders_axe.plate_image` (and, in v0.8.3 / v0.9.0,
`police_pip.evidence_image`) at an absolute path in the author's local review folder
(`~/.gemini/antigravity/brain/<session>/mem_real_02_both_riders_axe_pack_dawn_*.jpg`). That image is **not in git** (it
shows two people's faces, so committing it is the author's call). It is only read when the rendered cutaway
`projects/full_bike_trip_film/01_memory_cinema/mem_v083_02_real_riders_axe.mp4` is missing or stale. On another machine,
either copy the rendered cutaway into `01_memory_cinema/`, or get the plate from the author and change `plate_image` to
its new path (a repo-relative path works).

```bash
cd MomentIQ
# 1. compile plan + preflight + plan-level judge, synthesize narration (cache), audio master, orientation audit
env -u GEMINI_API_KEY PYTHONPATH=src .venv/bin/python -m vidx.m04_director.build_v090_full_film \
  --story-yaml configs/story_v092_final_4k_youtube.yaml --stages compile,orient,audio
# 2. chunked VideoToolbox render (3840x2160) then fail-closed gates and the 16-frame packet
env -u GEMINI_API_KEY PYTHONPATH=src .venv/bin/python -m vidx.m04_director.build_v090_full_film \
  --story-yaml configs/story_v092_final_4k_youtube.yaml --stages render,gates,packet
# (optional) neutral Chatterbox narration cache used by the original v0.9.2 audio:
env -u GEMINI_API_KEY PYTHONPATH=src .venv/bin/python -m vidx.m04_director.build_v092_chatterbox_vo
# 3. Vishnu 4-emotion narration: re-voice, re-master, remux onto the existing 4K picture (no re-render), verify
env -u GEMINI_API_KEY PYTHONPATH=src .venv/bin/python -m vidx.m04_director.build_v092_vishnu_4emo_vo \
  --stages vo,fit,master,remux,verify
```

Outputs land in `projects/full_bike_trip_film/06_render/` (picture) and `05_audio/` (masters). The Vishnu build uses the four
references tracked in `assets/voice_refs/vishnu_emotions/` (`01_excited_thrilled`, `02_warm_nostalgic`, `03_playful_amused`,
`04_tense_fearful_excitement`, each `.wav` plus verbatim `.txt` transcript). Reference audio must keep its transcript; the model
conditions on both. Release gates: m07 verify, m09 edit judge, m09 visual grounding. A failed gate means fix the plan and
re-render; never waive.

## 6. Rebuild MomentIQ promo v3

```bash
.venv/bin/python projects/momentiq_tech_explainer/build_promo_v3.py voice && \
.venv/bin/python projects/momentiq_tech_explainer/build_promo_v3.py build && \
.venv/bin/python projects/momentiq_tech_explainer/build_promo_v3.py qa
# Vishnu-voice version (routes every line to one of the 4 emotion refs, -18 LUFS per line, -14 LUFS master):
.venv/bin/python projects/momentiq_tech_explainer/build_promo_v3_vishnu.py voice
.venv/bin/python projects/momentiq_tech_explainer/build_promo_v3_vishnu.py build
.venv/bin/python projects/momentiq_tech_explainer/build_promo_v3_vishnu.py qa
```

Inputs not in git: the 10 Veo scene clips in `projects/momentiq_tech_explainer/veo_clips/` (prompts: `veo_prompts.md`, blueprint:
`docs/handoff/fable_tech_explainer_blueprint.md`) and trip footage under `projects/full_bike_trip_film/`. Why v3 replaced v2
(no presenter, no slide-deck look, one voice config): `docs/handoff/fable_explainer_v2_postmortem.md`. Tests:
`projects/momentiq_tech_explainer/tests_explainer/`. The `presenter/` Wav2Lip track is abandoned; its small scripts are kept for
history only (the vendored Wav2Lip tree is not committed).

## 7. Rebuild the Vantage LinkedIn video

The subject is the separate Vantage app (expected at `~/Desktop/Vantage`, set by `meta.vantage_repo` in `plan.yaml`).

1. Flow (Google Flow / Veo) clips: prompts in `projects/vantage_linkedin_video/flow_prompts.md`, saved to `flow_clips/scene_NN.mp4`.
2. Google Vids scenes: follow `vids_build_steps.md`, export 1080p to `vids/vantage_explainer_scenes_1080p.mp4` and keep
   `vids/vids_scene_map.json` (scene start/end seconds) in sync. Scenes V1..V5 are about 12 s each.
3. Build and QA:

```bash
env -u GEMINI_API_KEY .venv/bin/python projects/vantage_linkedin_video/build_vantage_linkedin.py all
# stages: preflight facts voice build captions qa   (add --stub to build with placeholder media)
```

Outputs in `projects/vantage_linkedin_video/out/`: `vantage_linkedin_16x9_1080p.mp4`, `vantage_linkedin_4x5_1080x1350.mp4`,
`vantage_linkedin.srt`, `qa_report.json`. The `facts` stage re-counts every number shown in the video against the Vantage repo
and fails if it drifted (it caught the registry growing from 53 to 54 tools on 2026-12-27). LinkedIn copy:
`projects/vantage_linkedin_video/linkedin_post.md`. Plan rationale: `docs/handoff/fable_vantage_linkedin_video_plan.md`.
Final-build notes: the Vids export in use was patched so V3 shows "54"; the untouched export is kept beside it as
`*_vids_original.mp4` (local only). If you re-export from Vids, change the number in the Vids project and drop the patch.

## 8. VFX / B-roll vault usage

30 clips (Veo 3.1 / Flow, 8 s, 1080p, no text/faces) generated from `projects/momentiq_broll_vault/fable_broll_vault_prompts.md`.
`projects/momentiq_broll_vault/vault_index.json` maps each asset (`A01`..`E0x`) to its Drive file id, tier (P0/P1/P2), category
(`transition_wipe`, `vfx_overlay_loop`, `establishing_plate`, `story_cutaway`, `brand_stinger`, `brand_backdrop`) and recommended
`blend_mode` (`screen`, `luma_matte`, `cut_through`).

```bash
gdrive readonly ls 1D6aUsRS8UeA5ALeN9tEPviN31zsdJqjo --json                 # list
gdrive readonly download <drive_id> --out projects/momentiq_broll_vault/veo_clips/<filename>
```

Use: `screen` overlays are blended over the graded shot (`blend=all_mode=screen`), `luma_matte` wipes use the clip's luma as
the transition mask, `cut_through` hides a hard cut under motion blur. Grade first, then VFX. **Status: the vault is generated
and indexed but not yet wired into `m06_render/vfx.py` or any story YAML.**

## 9. Orchestration rule (Claude CLI workers)

Work is split between one orchestrator and short-lived Claude CLI workers:

* **Fable (`--model fable --effort high`)** writes plans and reviews (`docs/handoff/fable_*.md`) and signs off finished renders. It
  does not edit code.
* **Workers (`sonnet` for code, `haiku` for mechanical steps)** are launched as non-interactive Claude CLI processes
  (for example `claude -p "$(cat prompt.txt)" --model sonnet`; check `claude --help` for current flags), each with a **prompt file that states exclusive file ownership** ("you may only
  create or edit these files"), exact deliverables, and hard constraints. Real examples: `docs/handoff/worker_prompts/`.
* Standing constraints in every worker prompt: `GEMINI_API_KEY` unset, $0.00 spend, never touch frozen baselines
  (`v081`/`v082`/`v083` outputs, `DCIM`), free SSD never below 10 GB, no re-render when only audio changed.
* The orchestrator integrates, runs the full pytest suite, runs the gates, and only then commits. Workers do not commit or push.
* Go/no-go checkpoints per phase are in `docs/handoff/fable_full_film_master_plan.md` section 4.

## 10. Current status (2026-12-27)

* v0.9.2 4K YouTube master: rendered, gates passed, Vishnu 4-emotion narration remuxed (see `docs/handoff/fable_v092_final_story_review.md`).
* Promo v3 (neutral voice and Vishnu voice): built and QA-passed.
* Vantage LinkedIn video: built, `qa_report.json` all checks true, final_ready true (163.2 s, -14.0 LUFS, 16:9 and 4:5).
* Test suite: green at the time of this commit (see the commit message for the count).
* Repo layout: `projects/` is git-ignored; only whitelisted text/config files from three projects were force-added. When adding
  a new text file there use `git add -f`.

## 11. Known gaps and next steps

1. **Wire the B-roll vault** into `m06_render/vfx.py` and story YAML (transitions and overlays by `blend_mode`).
2. Ship the rest: v0.9.2 is on YouTube (https://youtu.be/BdevWvdxwDE). Still to post: the Vantage video and the MomentIQ
   architecture thumbnail on LinkedIn. That thumbnail (`docs/handoff/thumbnails/linkedin_momentiq_architecture_thumbnail.jpg`)
   has an "OPEN SOURCE" chip, and the repo has no LICENSE yet: add a license first or regenerate the image without the chip.
   The README uses a cropped copy without it (`docs/assets/momentiq_hero_pipeline.jpg`).
3. Remaining 200 GB of Drive footage is only partly indexed; run `rolling_batch_crawler.py` batches (newest dates first) and confirm
   the Poondi Christmas jeep-dance contact sheet.
4. Voice: the 1.1x/1.2x YouTube-trained QLoRA adapters and extra field-emotion refs exist locally (`assets/voice_refs/creator_*`,
   not committed; adapters are about 42 MB each). The shipped voice uses ICL with the 4 tracked refs (alpha 0).
5. No `LICENSE` file. Until one is added the code is "all rights reserved" by default, and nothing should call the project
   open source. Recommended: MIT or Apache-2.0 for the code, with the voice recordings excluded from the grant.
6. Google Vids export is manual (no API); Flow clips are manual downloads.
7. No CI; run `.venv/bin/pytest -q` before every commit.

## 12. What is not in git (and how to get it)

| Item | Why | How to recover |
| --- | --- | --- |
| Raw footage, `projects/*` renders, `*.mp4/*.wav` | size | Drive folders in section 4; rebuild with section 5-7 commands |
| Music (`assets/music_vault`, `music_library`) | licensing/size | CC BY 4.0 tracks (e.g. Scott Buckley); rebuild `music_catalog.json` with `m05_audio/music_vault.py` |
| `assets/luts/*.cube` | local grading LUTs | recreate or re-author (`m06_render/color.py` applies them) |
| Voice adapters and extra refs (`assets/voice_refs/creator_youtube_*`, `creator_field_emotions_v083`, `creator_dji_mic` audio; `*.safetensors`) | personal voice data, 40 MB+ | local backup only; `.gitignore` blocks `*.safetensors`. Tests that need them skip |
| Memory cutaway plate images (`mem_real_02_*.jpg`, `mem_01_police_evidence_*.jpg`) | personal photo with faces; lives in the author's review folder | ask the author; see section 5 |
| Review contact sheets and thumbnails | generated | regenerated by the `qa` / `packet` stages; README copies are in `docs/assets/` |
| The Vantage app repo | separate project | needed only for section 7; set `VANTAGE_REPO` |
| Model weights | size | auto-download from Hugging Face |
| Vendored Wav2Lip | third party, abandoned | `git clone` upstream if you need it |
| Secrets | none are stored; `.gitignore` blocks `.env*`, `*credentials*.json`, `*token*.json` | n/a |


## 13. Security and privacy audit (2026-12-27)

Scope: every tracked file and the full history of every ref (15 commits, 6 tags, 2 local branches), scanned with
`git log --all -p` and pattern searches. The repository is **public**.

| Check | Result |
| --- | --- |
| API keys, OAuth secrets, tokens, private keys, cookies, service-account JSON, `.env` files | none, in the tree or in history. The only key-shaped string is the test dummy `sk-should-never-be-used` in `tests/test_v090_shot_window_index.py` |
| How keys are used | read from the environment only (`GEMINI_API_KEY`), or from `gcloud auth print-access-token` at run time. Nothing is hard-coded |
| Email addresses and phone numbers | the commit author email (normal git metadata, visible to anyone). None in file contents. No phone numbers |
| Deleted-but-still-in-history files | none; every path ever committed is still in the tree |
| Largest file | `assets/voice_refs/vishnu_emotions/raw_combined.wav`, 2.8 MB. Nothing near the 50 MB limit |
| Image metadata | no EXIF or GPS in any tracked image |
| Absolute local paths | about 330 occurrences of `/Users/<mac-username>/...` in plans, prompts, manifests and reports. They reveal the macOS username (the same as the public GitHub handle) and folder names, nothing else. Left as they are; the ones that broke scripts on other machines were made portable |
| Drive IDs | 4 folder IDs (section 4) and 30 file IDs (`projects/momentiq_broll_vault/vault_index.json`). All private; see section 4 |
| Health or financial data, government IDs, home address, GPS tracks | none |

Things to be aware of (no action was forced, these are the author's choices):

* **Voice recordings are biometric data.** `assets/voice_refs/vishnu_emotions/` is public on purpose. See
  `assets/voice_refs/README.md` for the notice and what withdrawal would involve.
* **Other people appear in the material.** The story YAMLs, plans and reviews describe a co-rider, a shop owner (by the
  honorific "Chechi", no name), villagers and one anecdote about a drunk stranger. The README contact sheet shows the
  author and co-rider. All of it is also in the published film; none of it includes names, contacts or addresses.
* **Never commit** `gdrive` / `rclone` credentials, `.env` files or the voice adapters. `.gitignore` now blocks the
  common key and credential file types, but `git add -f` bypasses it.
* If a secret is ever committed: rotate it first, then remove it. Do not rely on a history rewrite alone, because a
  public repo may already have been cloned.
