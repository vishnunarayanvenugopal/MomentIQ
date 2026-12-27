# MomentIQ (VidX) — Local-First AI Video Intelligence, Story Director & 360° Editing Engine

> **Continuing this project? Start with [docs/HANDOFF.md](docs/HANDOFF.md)** (architecture, environment, Drive folder IDs, rebuild commands for the v0.9.2 4K film, promo v3, the Vantage video and the VFX vault, status and next steps). Planning and review artifacts are in [docs/handoff/](docs/handoff/).

![VidX Hero Showcase](docs/assets/vidx_hero_banner.jpg)

**VidX** is an end-to-end, local-first AI video understanding, narrative story-planning, and deterministic editing engine built for **Insta360** (`.insv` / `.lrv` + native FlowState `.mp4` exports), action cameras, and **DJI Mic Mini** creator workflows.

Running 100% locally on Apple Silicon Metal (`mlx-vlm`, `mlx-whisper`, `mlx-audio` `Kokoro-82M`, `ocrmac`, OpenCV, and FFmpeg) with **\$0.00 unapproved cloud spend**, VidX turns massive Google Drive trip folders into emotionally paced, narrated, conversation-aware **16:9 YouTube Story Films** and **9:16 Instagram Highlight Reels**.

---

## Visual & Audio Capabilities

![Multi-Cam, Speaker-Aware Karaoke & Audio Mastering](docs/assets/vidx_multicam_and_captions.jpg)

- **FlowState-First 360° Ingestion & Horizon-Lock Stabilization (`m01_ingest`, `m01_reframe`, `m08_catalog`)**:
  - Automatically pairs raw `.insv` + `.lrv` files and prioritizes pre-exported native Insta360 FlowState `.mp4` streams from Google Drive so downstream re-edits never re-decode raw 360° footage.
  - Parses Insta360's embedded `0x0300` 1000 Hz IMU trailer (`8db42d694ccc418790edff439fe026bf`) and applies a 2-pass affine sub-pixel trajectory stabilizer to shaky multi-view crops.
- **Multimodal Local Intelligence (`m02_triage`, `m03_intel`)**:
  - Scene boundary detection, VQA blur/exposure/occlusion quarantine, contact-sheet auditing, local `Qwen3-VL-4B-Instruct-4bit` shot understanding, `ocrmac` signboard reading, parent-level `mlx-whisper` speech extraction with 1-word wind-burst rejection, and date/gap episode clustering.
- **Audio-First Elastic Story Director (`m04_director`)**:
  - Expands rough creator notes into multi-act narrative arcs (`story_enhancer.py`, `story_film.py`), pre-synthesizing calm speech *before* timeline cutting so every clip holds (`lead_in + natural_speech + visual_payoff_hold`) without rushed `atempo` speed-ups or premature scene cuts.
  - Supports synchronized multi-cam 360° cutaways (e.g., cutting from `front_pov` speaking inside a tent directly to `rear_selfie` tapping a camping lantern on the exact timestamp).
- **Calm Indian Neural Storyteller + Live Conversation Mastering (`m05_audio`)**:
  - Synthesizes warm, unhurried Indian-accented narration via local **`Kokoro-82M`** (`hm_psi,hm_omega` on native `lang_code='h'` Indian G2P at `0.88x` speed, ~132 WPM).
  - Prioritizes real recorded dialogue whenever present, layers multi-movement mood soundtracks, applies 4-guard `sidechaincompress` music ducking, and masters to **`-14.0 LUFS`** (`-1.5 dBTP`).
- **Speaker-Aware Kinetic Karaoke & Automated QA (`m06_render`, `m07_verify`)**:
  - Renders 3–5 word kinetic karaoke captions with **Creator Gold** highlights for Storyteller narration and **Cyan** highlights for live human conversations, chapter badges, starry-night-safe `blackdetect`/`freezedetect` verification, and pre/at/post-cut contact sheets.

---

## System Architecture

### 1. End-to-End 7-Phase Pipeline

```mermaid
flowchart TD
    subgraph Source["Google Drive / Local Raw Media"]
        GD["Google Drive Trip Folder\n(FlowState .mp4 + Originals .insv/.lrv)"]
    end

    subgraph Phase1["Phase 1: Ingest, Multi-View & Stabilization"]
        ING["m01_ingest + m08_catalog\nFlowState-First Discovery & Pairing"]
        REF["m01_reframe + stabilize.py\nVLM View Selection + 2-Pass Horizon Lock"]
    end

    subgraph Phase2_3["Phases 2 & 3: Triage & Multimodal Intelligence (Apple Silicon MLX)"]
        TRI["m02_triage\nPySceneDetect + Blur/Occlusion Quarantine"]
        VLM["Qwen3-VL-4B-4bit + ocrmac\nVisual Action, Emotion & Signboard Tags"]
        ASR["mlx-whisper ASR\nParent-Level Dialogue + Wind-Noise Filter"]
        EPI["Episode Clustering\nSeparates Distinct Trips & Dates"]
    end

    subgraph Phase4["Phase 4: Audio-First Story Director"]
        ENH["story_enhancer.py\nUser Story Outline -> Multi-Act Arc"]
        TTS_PRE["Kokoro-82M Pre-Timing\nExact Calm Indian Speech Duration"]
        DIR["story_film.py / director.py\nElastic Clip Sizing + Payoff Holds + Multi-Cam Cuts"]
    end

    subgraph Phase5_7["Phases 5-7: Audio Mastering, Render & Automated QA"]
        AUD["m05_audio\nLive Voice Priority + 3-Movement Score\nSidechain Ducking + 2-Pass -14 LUFS"]
        REN["m06_render\nFFmpeg xfade + Kinetic Karaoke PNG Overlays"]
        VER["m07_verify\nBlack/Freeze/Loudness QA + Cut Verify Sheets"]
    end

    GD --> ING --> REF --> TRI
    TRI --> VLM & ASR --> EPI --> ENH
    ENH --> TTS_PRE --> DIR --> AUD --> REN --> VER
```

### 2. Audio-First Elastic Pacing & Mastering Signal Flow

```mermaid
sequenceDiagram
    participant Dir as Phase 4 Director
    participant Kokoro as Kokoro-82M (hm_psi,hm_omega, lang='h')
    participant Mix as Phase 5 Audio Engine
    participant FF as Phase 6 FFmpeg Renderer

    Dir->>Kokoro: Pre-synthesize calm narration (0.88x speed)
    Kokoro-->>Dir: Exact natural speech duration (e.g. 6.40s)
    Dir->>Dir: Size clip = lead_in (0.32s) + speech (6.40s) + visual_payoff_hold (2.50s)
    Dir->>Mix: EditPlan JSON (Dialogue windows + Storyteller lines + Scenic Swells)
    Mix->>Mix: Branch A (Live Conversation) -> Bandpass + Dynamic Compression
    Mix->>Mix: Branch B (Silent Visual) -> Cached Kokoro VO + (-11 dB) Native Ambience
    Mix->>Mix: 3-Movement Music Score -> Sidechain Duck (-14 dB under voice, full swell on scenic)
    Mix->>FF: 2-Pass EBU R128 Master WAV (-14.0 LUFS) + Frame-Synced Karaoke Cues
    FF-->>FF: Render 16:9 Film & 9:16 Reel + Run Phase 7 Verification
```

---

## Repository Structure

```text
VidX/
├── configs/                        # Reframe presets, triage thresholds & local MLX config
├── datasets/                       # Teacher-to-student director pacing distillation logs (.jsonl)
├── docs/assets/                    # Architecture & visual showcase banners
├── releases/v0.1.0/                # Frozen v0.1.0 verified storylines & QA reports
├── src/vidx/
│   ├── core/                       # Pydantic schemas, strict $0 GCP cost guard & ledger
│   ├── m01_ingest/                 # .insv/.lrv pairing, metadata & timestamp extraction
│   ├── m01_reframe/                # 360° v360 projection, VLM angle selector & 2-pass stabilizer
│   ├── m02_triage/                 # Cut detection, VQA scoring, quarantine & contact sheets
│   ├── m03_intel/                  # Qwen3-VL, ocrmac, mlx-whisper ASR & episode clustering
│   ├── m04_director/               # Elastic story compiler, user outline enhancer & 32-beat film director
│   ├── m05_audio/                  # Kokoro-82M Indian TTS, mood score composer & -14 LUFS mastering
│   ├── m06_render/                 # FFmpeg xfade graph, slow-mo setpts & kinetic karaoke renderer
│   ├── m07_verify/                 # Automated black/freeze/overlap detector & cut verify sheets
│   ├── m08_catalog/                # Google Drive FlowState-first batch runner & CSV human feedback loop
│   └── m09_judge/                  # Automated rubric judge & scorecard generator
└── tests/                          # 16 unit & full end-to-end integration tests
```

---

## Verified Release Benchmarks (`v0.2.0` & Frozen `v0.1.0`)

![MomentIQ v0.2.0 Live Showcase](docs/assets/vidx_v02_live_showcase.jpg)

| Deliverable | Release | Format | Duration | Structure | Master Loudness | Automated QA |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Wayanad Ultimate Cut** | **`v0.2.0`** | `16:9` (`1280x720` @ `30fps`) | **`6m 40.6s`** (`400.6s`) | `38` beats (`26` calm Indian VO + `8` live conversations + `4` 2.5D VFX/scenic swells + 4-movement studio score) | `-14.04 LUFS` | `PASS` (`0` defects) |
| **Wayanad Highlight Reel** | **`v0.2.0`** | `9:16` (`720x1280` @ `30fps`) | **`3m 10.5s`** (`190.5s`) | `19` beats (`12` calm Indian VO + `5` live conversations + `2` 2.5D VFX/scenic swells) | `-14.04 LUFS` | `PASS` (`0` defects) |
| **Wayanad Extended Cut** | `v0.1.0` | `16:9` (`1280x720` @ `30fps`) | `5m 30.7s` (`330.7s`) | `32` beats (`24` calm Indian VO + `5` live conversations + `3` scenic swells) | `-13.97 LUFS` | `PASS` (`0` defects) |
| **Mall of Asia Christmas Night** | `v0.1.0` | `16:9` & `9:16` | `44.2s` / `35.8s` | Separate auto-clustered Dec 16 episode | `-14.22 LUFS` | `PASS` (`0` defects) |

---

## Upcoming `v0.2` Roadmap: Mesmerising 360° VFX, Real Music Vault & Bilingual Camp Audio

![VidX v0.2 VFX Roadmap](docs/assets/vidx_vfx_roadmap_preview.jpg)

- **Phase A — Missing Drive Footage & Bilingual Camp Conversations**: Ingest remaining night-star & morning outside-tent clips from Google Drive + upgrade ASR to bilingual Malayalam/Manglish + Indian-English dual-pass (`whisper-large-v3-turbo`) so every candid outside-tent laugh and Maggi debate plays live with cinema subtitles.
- **Phase B — Real Music Vault, Downbeat Snapping & Mid-Band Stem Ducking**: Replace synthetic pads with real acoustic/indie/cinematic tracks indexed by `librosa` bar-1 downbeats and `CLAP` mood embeddings, ducking only the `300 Hz–4 kHz` vocal pocket so rhythm and bass groove stay alive.
- **Phase C — Night-Star Astro Enhancement & Dynamic 360° Virtual Cameraman**: Dedicated night-sky/valley star-glow lifting, campfire ember slow-motion, smooth spline `(yaw, pitch, fov, roll)` 360° camera moves, Tiny-Planet-to-Horizon unwraps, speed-ramp whip-pans, and dual-lens live reaction PiP.
- **Phase D — Hero Compositing VFX (`SAM 2` + `Depth Anything V2`)**:
  - **2.5D Text Behind & Over Subject**: Giant location titles (`WAYANAD`, `6:57 AM`) masked cleanly behind moving riders, tents, and mountain ridges.
  - **Locked-Plate 3× Clone Multiplicity**: Same person appearing 3–4 times simultaneously in one campsite scene interacting and talking across zones.

---

## Quick Start & Verification

```bash
# Run full unit & end-to-end integration test suite (20 tests)
uv run pytest

# Inspect CLI commands
uv run vidx --help
```
