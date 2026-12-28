<div align="center">

# MomentIQ

### Turn a 200 GB pile of raw 360° trip footage into a narrated 4K documentary, entirely on one Mac.

[![Watch the film](https://img.shields.io/badge/Watch-Five%20Summits%20Unplanned-FF0000?logo=youtube&logoColor=white)](https://youtu.be/BdevWvdxwDE)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)
![Apple Silicon](https://img.shields.io/badge/Apple%20Silicon-MLX%20%2B%20VideoToolbox-000000?logo=apple&logoColor=white)
![Cloud spend](https://img.shields.io/badge/cloud%20spend-%240.00-2EA44F)
![Output](https://img.shields.io/badge/output-4K%20UHD%20%C2%B7%20%E2%88%9214%20LUFS-0A7BBB)
![License](https://img.shields.io/badge/license-not%20chosen%20yet-lightgrey)

![MomentIQ pipeline: 360° lens and IMU, 4-angle reframe, Whisper and Qwen3-VL, story compiler, 4-emotion voice, 3 quality gates to 4K](docs/assets/momentiq_hero_pipeline.jpg)

**[Watch the film](https://youtu.be/BdevWvdxwDE)** · **[Quickstart](#quickstart)** · **[How it works](#how-it-works)** · **[Project map](#project-map)** · **[Continue the work: HANDOFF](docs/HANDOFF.md)**

</div>

---

## What it is

MomentIQ (Python package name: **`vidx`**) is a local-first video intelligence and story-editing engine. Point it at a trip
archive of Insta360 360° footage, DJI Mic audio and phone clips, and it:

1. understands every shot with local models (speech, vision, on-screen text),
2. compiles a plain-text story file into an exact edit plan,
3. narrates it in the author's own cloned voice,
4. renders it with FFmpeg, and
5. **refuses to ship** unless three automated quality gates pass.

Nothing is sent to a paid API. A cost guard keeps cloud spend at $0.00.

## See the result

<div align="center">

[![Five Summits Unplanned on YouTube](docs/assets/five_summits_youtube_thumbnail.jpg)](https://youtu.be/BdevWvdxwDE)

**▶ [Five Summits Unplanned: 200GB Western Ghats Bike Trip](https://youtu.be/BdevWvdxwDE)**
15 minutes · 3840×2160 · a cold open and 6 chapters · 147 beats · mastered to −14 LUFS

</div>

Twelve frames sampled across the finished 4K master, straight from the automated review sheet:

![Contact sheet of the v0.9.2 4K film](docs/assets/v092_4k_film_contact_sheet.jpg)

<details>
<summary><b>More visuals:</b> the project explainer video and the VFX vault</summary>

<br/>

**MomentIQ promo v3**, a faceless 1080p explainer of the six pipeline phases, built by `projects/momentiq_tech_explainer/build_promo_v3.py`:

![Contact sheet of the MomentIQ promo v3](docs/assets/promo_v3_contact_sheet.jpg)

**VFX and B-roll vault**: 30 reusable 8-second clips (wipes, overlay loops, plates, cutaways, brand backdrops) indexed in
`projects/momentiq_broll_vault/vault_index.json`.

Overlay loops and wipes (generated on black so they can be screen-blended):

![VFX vault overlay loops](docs/assets/vfx_vault_overlays_strip.jpg)

Establishing plates and brand backdrops:

![VFX vault plates](docs/assets/vfx_vault_plates_strip.jpg)

</details>

### Before and after: a vault overlay on a graded shot

Left is the shot on its own. Right is the same frame with an ember overlay from the vault screen-blended on top
(`blend=all_mode=screen`). In the pipeline the order is always grade first, then VFX.

![Before and after: ember overlay screen-blended over a graded shot](docs/assets/vfx_vault_blend_before_after.jpg)

> The vault is generated and indexed, but not yet wired into the renderer. See the [roadmap](#roadmap).

## Features

| | Feature | What it does | Where |
| --- | --- | --- | --- |
| 🎥 | **360° ingest and reframe** | Pairs `.insv`/`.lrv`, reads the Insta360 IMU trailer, projects 360° to flat views, 2-pass stabilizer, gyro roll correction | `m01_ingest`, `m01_reframe` |
| ✂️ | **Triage** | Scene cuts, blur / exposure / occlusion quarantine, contact sheets | `m02_triage` |
| 🧠 | **Local intelligence** | Qwen3-VL shot understanding, Apple Vision OCR for signs, Whisper speech, episode clustering | `m03_intel` |
| 🗂️ | **Shot-window index** | SQLite index of every usable window, filled by a disk-safe crawler that streams Drive one batch at a time (10 GB free-space floor) | `m03_intel` |
| 📝 | **Declarative story compiler** | A story YAML lists chapters, beats, narration and *queries*; the compiler resolves them to an exact plan JSON | `m04_director` |
| ⏱️ | **Audio-first pacing** | Narration is synthesized *before* cutting, so each clip is `lead-in + speech + payoff hold`. No speed-squeezed voice | `m04_director`, `m05_audio` |
| 🎙️ | **Cloned-voice narration** | Qwen3-TTS conditioned on one reference clip per emotion (excited, warm, playful, tense), with a content-addressed cache | `m05_audio` |
| 🎵 | **Music and mastering** | Music vault with downbeat snapping, mid-band ducking under voice, 2-pass −14 LUFS master | `m05_audio` |
| 🎨 | **Grade, then VFX** | Colour grade before effects, 2.5D text, kinetic captions as Pillow PNG overlays | `m06_render` |
| 🖥️ | **Chunked 4K render** | Cut-aligned chunks through VideoToolbox (H.264 / HEVC) | `m06_render` |
| 🚦 | **Three fail-closed gates** | Black / freeze / loudness QA, an edit judge, and Qwen3-VL visual grounding. Any failure blocks the release | `m07_verify`, `m09_judge` |
| 💸 | **$0 cost guard** | Paid API keys are stripped from the environment and a guard refuses unapproved spend | `core/cost_guard.py` |

## How it works

### Architecture

```mermaid
flowchart LR
    subgraph IN["Inputs"]
        DRIVE[("Google Drive<br/>trip archive, about 200 GB")]
        STORY["Story YAML<br/>configs/story_*.yaml"]
        REFS["4 voice references<br/>wav + transcript"]
        MUSIC["Music vault<br/>local, CC BY tracks"]
    end

    subgraph MAC["One Apple Silicon Mac, no paid APIs"]
        direction LR
        M1["m01 ingest + reframe<br/>360° to flat views"]
        M2["m02 triage<br/>cuts + quarantine"]
        M3["m03 intel<br/>Whisper · Qwen3-VL · OCR"]
        IDX[("shot-window index<br/>SQLite")]
        M4["m04 director<br/>story compiler"]
        M5["m05 audio<br/>voice · music · master"]
        M6["m06 render<br/>grade · VFX · captions"]
        GATE{"3 fail-closed gates<br/>m07 verify · m09 judge"}
    end

    OUT(["4K master<br/>3840×2160, −14 LUFS"])

    DRIVE --> M1 --> M2 --> M3 --> IDX
    STORY --> M4
    IDX --> M4
    REFS --> M5
    MUSIC --> M5
    M4 --> M5 --> M6 --> GATE
    GATE -- pass --> OUT
    GATE -- "fail: fix the plan, re-render" --> M4
```

### Building a film, stage by stage

Each stage reads the previous stage's JSON, so any stage can be re-run on its own.

```mermaid
flowchart TD
    A["compile<br/>story YAML to plan JSON, preflight, plan-level judge"] --> B["orient<br/>orientation audit of every clip"]
    B --> C["audio<br/>narration from cache, music, −14 LUFS master"]
    C --> D["render<br/>chunked VideoToolbox, 3840×2160"]
    D --> E{"gates"}
    E -- "all 3 pass" --> F["packet<br/>16-frame review sheet"]
    E -- "any fails" --> X["blocked: fix the plan"]
    X --> A
    F --> G["re-voice (optional)<br/>vo · fit · master · remux · verify"]
    G --> H(["final master<br/>new audio on the same picture, no re-render"])
```

### Why narration comes first

```mermaid
sequenceDiagram
    participant Y as Story YAML
    participant D as Director (m04)
    participant T as Voice (m05, Qwen3-TTS)
    participant R as Renderer (m06)
    participant G as Gates (m07, m09)

    Y->>D: beats, narration lines, emotion tags, shot queries
    D->>T: synthesize each line with its emotion reference
    T-->>D: measured speech duration (cached by content digest)
    D->>D: size each clip = lead-in + speech + payoff hold
    D->>R: plan JSON (exact in/out points)
    R->>G: rendered film
    G-->>D: pass, or a list of defects to fix
```

## Quickstart

You need an **Apple Silicon Mac**, **Python 3.11+**, **FFmpeg 7+** and [`uv`](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/vishnunarayanvenugopal/MomentIQ.git
cd MomentIQ
uv sync --extra dev          # creates .venv from pyproject.toml / uv.lock
unset GEMINI_API_KEY         # must stay unset; the cost guard enforces $0.00
.venv/bin/pytest -q          # the suite should pass (media-dependent tests skip on a fresh clone)
.venv/bin/vidx --help        # list the CLI commands
```

Try it on a folder of your own clips:

```bash
.venv/bin/vidx phase1 /path/to/raw_videos -p mytrip -a 16:9   # ingest + reframe 360° to flat views
.venv/bin/vidx triage -p mytrip -a 16:9                       # cut into shots, quarantine bad ones
.venv/bin/vidx enrich-local -p mytrip                         # local OCR + vision model + episodes
.venv/bin/vidx run-from-triage -p mytrip -s "Morning ride into the hills"   # plan, audio, render, verify
```

Everything a run produces lands under `projects/<name>/`, which is git-ignored.

<details>
<summary><b>Setup details and gotchas</b></summary>

<br/>

- Run long builds with `.venv/bin/python` (or `env -u GEMINI_API_KEY PYTHONPATH=src .venv/bin/python -m ...`), not bare `uv run`.
- Text on video is drawn as **Pillow PNG overlays**. The pipeline does not use FFmpeg's `drawtext`, `subtitles` or `ass`
  filters, so a minimal FFmpeg build is fine.
- Hardware encode uses VideoToolbox, so the render stages are macOS-only.
- The Drive catalog commands use a `gdrive` CLI that you authenticate yourself. No credentials are stored in this repo.
- Two optional environment variables help on a machine that is not the author's:
  `MOMENTIQ_REVIEW_DIR` (where review contact sheets are written) and `VANTAGE_REPO` (path to the separate Vantage app,
  only needed for the Vantage video).

</details>

<details>
<summary><b>Models (all local, downloaded from Hugging Face on first use)</b></summary>

<br/>

| Use | Model |
| --- | --- |
| Narration (primary, cloned voice) | `mlx-community/Qwen3-TTS-12Hz-1.7B-Base-8bit` |
| Narration (neutral fallback) | `mlx-community/chatterbox-turbo-8bit`, `mlx-community/Chatterbox-TTS-8bit`, Kokoro-82M |
| Speech recognition and read-back | `mlx-community/whisper-large-v3-turbo` (also `whisper-small-mlx`) |
| Visual understanding and grounding | `mlx-community/Qwen3-VL-4B-Instruct-4bit` (via `mlx-vlm`) |
| OCR | `ocrmac` (Apple Vision) |

</details>

<details>
<summary><b>Commands: rebuild the v0.9.2 4K film</b></summary>

<br/>

This needs the author's footage and index, which are not in git (see [what is not in this repo](#what-is-not-in-this-repo)).

```bash
# 1. compile plan + preflight + judge, synthesize narration, audio master, orientation audit
env -u GEMINI_API_KEY PYTHONPATH=src .venv/bin/python -m vidx.m04_director.build_v090_full_film \
  --story-yaml configs/story_v092_final_4k_youtube.yaml --stages compile,orient,audio

# 2. chunked 4K render, then the fail-closed gates and the review packet
env -u GEMINI_API_KEY PYTHONPATH=src .venv/bin/python -m vidx.m04_director.build_v090_full_film \
  --story-yaml configs/story_v092_final_4k_youtube.yaml --stages render,gates,packet

# 3. re-voice with the 4 emotion references and remux onto the existing picture (no re-render)
env -u GEMINI_API_KEY PYTHONPATH=src .venv/bin/python -m vidx.m04_director.build_v092_vishnu_4emo_vo \
  --stages vo,fit,master,remux,verify
```

Full walkthrough: [docs/HANDOFF.md, section 5](docs/HANDOFF.md#5-rebuild-the-v092-4k-film).

</details>

<details>
<summary><b>Commands: rebuild the promo and the Vantage video</b></summary>

<br/>

```bash
# MomentIQ promo v3 (neutral voice)
.venv/bin/python projects/momentiq_tech_explainer/build_promo_v3.py voice
.venv/bin/python projects/momentiq_tech_explainer/build_promo_v3.py build
.venv/bin/python projects/momentiq_tech_explainer/build_promo_v3.py qa

# MomentIQ promo v3 (cloned voice, 4 emotion references)
.venv/bin/python projects/momentiq_tech_explainer/build_promo_v3_vishnu.py voice
.venv/bin/python projects/momentiq_tech_explainer/build_promo_v3_vishnu.py build
.venv/bin/python projects/momentiq_tech_explainer/build_promo_v3_vishnu.py qa

# Vantage LinkedIn video (16:9 and 4:5); add --stub to build with placeholder media
env -u GEMINI_API_KEY .venv/bin/python projects/vantage_linkedin_video/build_vantage_linkedin.py all
```

Inputs, manual steps and outputs: [docs/HANDOFF.md, sections 6 and 7](docs/HANDOFF.md#6-rebuild-momentiq-promo-v3).

</details>

<details>
<summary><b>What a story file looks like</b></summary>

<br/>

A film is declared in YAML. This is a shortened excerpt of `configs/story_v092_final_4k_youtube.yaml`:

```yaml
version: "0.9.2"

plan:
  title: "Five Summits Unplanned (v0.9.2 Final 4K YouTube Master)"
  format_preset: youtube_vlog_16x9
  width: 3840
  height: 2160
  fps: 30.0
  target_lufs: -14.0
  music_mood: multi_movement_vault

roots:                      # aliases for footage folders (local, not in git)
  full: projects/full_bike_trip_film/01_flat_streams
  v2: projects/full_bike_trip_film/01_flat_streams_v2

defaults:
  vo_wpm: 140
  vo_lead_in_sec: 0.36
  max_clip_sec: 9.8

beats:
  - id: cold_01_checkpost   # 147 beats follow: cold open, then chapters 1 to 6
    ...
```

</details>

## v1.0 Auto-Scaling Generic Pipeline

The ingest and render stages now size themselves to the machine they run on, instead of assuming one Mac.

**What runs end to end today**

1. **Probe.** `python -m vidx.core.hardware_profile` reads CPU, RAM, GPU, free space and power state with the standard library only, then smoke-tests each FFmpeg encoder and hardware decoder (it does not trust `ffmpeg -encoders`). A probe that fails is recorded and the machine falls back to the `eco` tier. It never crashes.
2. **Tier.** The probe picks one of four tiers (`eco`, `balanced`, `pro_m4`, `workstation_max`) and resolves the knobs: hardware decode, the codec ladder, ingest workers, scratch cap, and render chunks. Thresholds and encoder lists live in [`configs/hardware_profiles.yaml`](configs/hardware_profiles.yaml).
3. **Ingest.** `RollingBatchCrawler` takes the profile through `--hw-profile`. When an extract fails, it retries down the profile's codec ladder and finally uses software. With `--ingest-workers N > 1` it runs N clips at once, but only when the free space above the floor covers them. Every `clip_verified` row now carries `md5_sec`, `index_sec`, `score_sec`, `extract_sec` and `total_sec`, and each `scratch_purged` row carries `purge_sec`, so download time can be separated from compute later.
4. **Reframe.** Every FFmpeg call in `reframe.py` carries `-nostdin` and gets `stdin=DEVNULL`. This stops the macOS `STAT=T` freeze when ffmpeg tries to read the terminal.
5. **Render.** Long-form chunks can encode in parallel (`render_workers`, default 1). Each chunk writes captions to its own directory, so a cue that straddles a chunk boundary cannot collide. VFX cache files are written to a temp file and then moved into place, so no worker reads a half-written clip.
6. **Scratch safety.** `DiskGuard` measures the volume that holds `scratch_root`, so an external scratch SSD is checked, not the internal disk.

**How it scales**

| Machine | Tier | Ingest workers |
| --- | --- | --- |
| 8–16 GB laptop (Apple Silicon or CPU-only) | `eco` | 1 |
| 24 GB MacBook Air M3/M4 (4 performance cores) | `balanced` | 1 |
| 24 GB M4 Pro, 12-core (8P + 4E): **this Mac** | `pro_m4` | 2 (pinned in YAML) |
| 36 GB M4 Max | `pro_m4` | 3 |
| 64 GB M4 Max, or Linux with 64 GB and a 24 GB NVENC GPU | `workstation_max` | 4 |
| 128 GB Ultra | `workstation_max` | 6 (capped) |

On this M4 Pro the probe resolves to `pro_m4` with VideoToolbox HEVC. The scratch cap is clamped to about 11 GB, because 24 GB free minus the 10 GB floor and a 3 GB output reserve leaves 11 GB. That is enough for two 5 GB masters with no look-ahead. An external scratch SSD lifts the clamp.

**Overrides** (lowest to highest): built-in defaults < YAML tier < YAML `machines` pin < YAML `overrides` < `VIDX_HW_<KNOB>` env (plus `VIDX_HW_TIER` or `MOMENTIQ_PROFILE`) < CLI flags. `VIDX_RENDER_WORKERS` sets the render worker count. `VIDX_HW_NO_CLAMP=1` turns off the runtime clamps. Run `python -m vidx.core.hardware_profile --text` to see every knob and which layer set it.

**Timing estimate for the 200 GB archive on the M4 Pro** (projections, not measurements)

Baseline today: 4.93 min per GB, serial, so about 16.4 h. The estimates below assume ≈30 MB/s sustained download. That is an assumption, not a measurement; the download probe decides it.

| Mode | Estimate at ≈30 MB/s | What must exist first |
| --- | --- | --- |
| Full 200 GB raw | ≈ 2.1 h (about 8× faster) | Parallel ingest on this build. Download and compute overlap. |
| Proxy-first hero | ≈ 0.5 h (about 30× faster) | Proxy-first index and hero-pull (not built in this change). Proxy LRVs for the remote masters. Only 1 of 104 remote masters has an LRV on Drive today. |

At today's measured ≈4.2 MB/s, full raw is network-bound at ≈13.5 h on every tier, so hardware alone does not change the result. The 30 MB/s rows only hold if the network gets there. Two things are still open: the Drive re-authentication and rclone client ID (blocking any remote measurement), and the 1-frame `rorder` check for side yaws (decision D4 in the [plan](docs/handoff/fable_v10_autoscaling_ingest_plan.md)).

Full plan: [`docs/handoff/fable_v10_autoscaling_ingest_plan.md`](docs/handoff/fable_v10_autoscaling_ingest_plan.md).

## Project map

```text
MomentIQ/
├── README.md
├── pyproject.toml, uv.lock      # package "vidx", CLI entry point `vidx`
├── src/vidx/
│   ├── core/                    # schemas, $0 cost guard, cost ledger
│   ├── m01_ingest/              # .insv/.lrv pairing, telemetry
│   ├── m01_reframe/             # 360° projection, stabilizer, IMU gyro roll
│   ├── m02_triage/              # scene cuts, quality quarantine, contact sheets
│   ├── m03_intel/               # Whisper, Qwen3-VL, OCR, shot-window index, crawler
│   ├── m04_director/            # declarative compiler, full-film runner, voice builders
│   ├── m05_audio/               # narration (TTS), music vault, ducking, mastering
│   ├── m06_render/              # colour, VFX, memory cutaways, chunked render
│   ├── m07_verify/              # black / freeze / loudness QA
│   ├── m08_catalog/             # Drive batch discovery, CSV feedback loop
│   ├── m09_judge/               # edit judge, visual grounding
│   └── cli.py                   # `vidx` commands
├── configs/                     # story YAMLs (v0.8.3 to v0.9.2), reframe presets, triage thresholds
├── tests/                       # 22 test files, run with .venv/bin/pytest -q
├── projects/                    # git-ignored working data; only these recipes are tracked:
│   ├── momentiq_tech_explainer/ #   promo v3 build scripts, plan, tests
│   ├── vantage_linkedin_video/  #   Vantage video build, plan, prompts, tests
│   ├── momentiq_broll_vault/    #   VFX vault index and prompts
│   └── full_bike_trip_film/     #   plans and reviews only (footage and renders stay local)
├── assets/
│   ├── voice_refs/              # 4 emotion references (wav + transcript) and manifests
│   └── music_vault/             # LICENSES.json only; audio is local
├── datasets/                    # director pacing few-shots (.jsonl)
├── releases/                    # frozen storylines and QA reports, v0.1.0 to v0.6.0
└── docs/
    ├── HANDOFF.md               # start here to continue the work
    ├── handoff/                 # plans, reviews, worker prompts, thumbnails
    └── assets/                  # images used by this README
```

## What is not in this repo

The code, configs, plans and prompts are here. The heavy or personal inputs are not:

| Not in git | Why | How to get it |
| --- | --- | --- |
| Raw footage, renders, `*.mp4` / `*.wav` | size (about 200 GB) | The author's private Google Drive; see [HANDOFF section 4](docs/HANDOFF.md#4-where-the-raw-data-lives-google-drive) |
| Music tracks | licensing and size | CC BY 4.0 tracks listed in `assets/music_vault/LICENSES.json` |
| Model weights | size | Downloaded from Hugging Face on first use |
| Voice adapters and extra voice references | personal voice data | Local backup only |
| Secrets | none are stored | `.gitignore` blocks `.env*`, key and credential files |

With your own footage the pipeline runs from a clone. Rebuilding the author's exact film needs access to their Drive.
The full list with recovery steps is in [HANDOFF section 12](docs/HANDOFF.md#12-what-is-not-in-git-and-how-to-get-it).

## Roadmap

- [x] v0.9.2 4K master rendered, gates passed, [published on YouTube](https://youtu.be/BdevWvdxwDE)
- [x] Cloned-voice narration with one reference per emotion
- [x] Promo v3 and Vantage LinkedIn video built and QA-passed
- [x] 30-clip VFX and B-roll vault generated and indexed
- [ ] Wire the vault into `m06_render/vfx.py` and the story YAML (transitions and overlays by blend mode)
- [ ] Index the rest of the Drive archive with the rolling batch crawler
- [ ] Add CI (tests currently run locally before each commit)
- [ ] Choose a license (see below)
- [ ] Automate the manual Google Vids and Flow export steps

<details>
<summary><b>Release history</b></summary>

<br/>

| Version | Highlight |
| --- | --- |
| v0.9.2 | 4K YouTube master, 4-emotion cloned voice, promo v3 |
| v0.9.0 | 360° lens-order fix, VideoToolbox hardware decode, IMU gyro roll, disk-safe SQLite crawler |
| v0.8.3 | Declarative story compiler, grade-before-VFX, fail-closed 3-gate QA |
| v0.1.0 to v0.6.0 | Earlier Wayanad and full-trip cuts; frozen storylines and QA reports in [`releases/`](releases/) |

</details>

## Privacy and voice data

- `assets/voice_refs/vishnu_emotions/` holds recordings of the author's own voice, committed on purpose so the narration can
  be rebuilt. A voice recording is biometric data. **Do not use these files to clone or imitate the author's voice outside
  this project.** Details: [`assets/voice_refs/README.md`](assets/voice_refs/README.md).
- The film and the contact sheets above show real people from the trip. They are part of the published video.
- No API keys, tokens or credentials are stored in this repository or its history
  (audited 2026-12-27; see [HANDOFF section 13](docs/HANDOFF.md#13-security-and-privacy-audit-2026-12-27)).

## License

**No license has been chosen yet.** The repository is public so you can read it, but without a `LICENSE` file the default is
"all rights reserved": you may view and fork it on GitHub, but you do not have permission to reuse, modify or redistribute it.

A license is on the roadmap. A permissive one such as MIT or Apache-2.0 would suit the code; the voice recordings should stay
excluded from any grant. If you want to use something from here before then, open an issue.

---

<div align="center">

**Continuing this project?** Read **[docs/HANDOFF.md](docs/HANDOFF.md)** first: environment, data locations, rebuild commands, status and next steps.

</div>
