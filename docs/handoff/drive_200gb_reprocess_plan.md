# Google Drive 200.7 GB Audit & Disk-Safe Reprocessing Plan

> [!IMPORTANT]
> **Audited by:** Claude Agent F (`--model sonnet`) · **Full technical report & batch manifests:** [drive_200gb_audit_and_reprocess_plan.md](file:///Users/vishnunarayanvenugopal/Desktop/VidX/projects/full_bike_trip_film/03_intel/drive_200gb_audit_and_reprocess_plan.md) and [drive_200gb_audit_and_reprocess_plan.json](file:///Users/vishnunarayanvenugopal/Desktop/VidX/projects/full_bike_trip_film/03_intel/drive_200gb_audit_and_reprocess_plan.json).
> *(Note: `gdrive` OAuth is already connected as `<redacted-email>` inside the Antigravity Orchestrator layer, so the Orchestrator handles all `gdrive readonly download` / `ls` steps while Claude workers run local extraction & indexing.)*

---

## 1. Major Root-Cause Breakthroughs Found During the 200+ GB Audit

1. **180° Lens-Order Bug Proven Across `101 / 101` `.insv` + `.lrv` Pairs (`NCC = 0.96–0.99`):**
   - In Insta360 X5 `.lrv` single-stream `dfisheye`, the **left half is `.insv` stream 1** and the **right half is `.insv` stream 0**.
   - Because [reframe.py](file:///Users/vishnunarayanvenugopal/Desktop/VidX/src/vidx/m01_reframe/reframe.py#L165) scored compass angles on `.lrv` and then extracted `.insv` with `[0:v:0][0:v:1]hstack`, **`yaw = 0°` on `.lrv` extracted `yaw = 180°` on `.insv`** — explaining every `front_pov` ↔ `rear_selfie` swap across the 87 paired clips!
   - **One-line permanent fix:** Canonicalize `.insv` dual-stream input as **`[0:v:1][0:v:0]hstack`** + assign roles by visual content (`road_ahead`, `rider_selfie`, `companion_group`, `landscape_vista`, `wildlife`) rather than fixed yaw.
2. **Free `3.0× – 3.7×` Extraction Speedup (`-hwaccel videotoolbox`) + Per-Frame Gyro Roll (`sendcmd`):**
   - Adding `-hwaccel videotoolbox` before `-i` cuts `.insv` 1080p extraction from `24.8s` down to **`6.7–8.4s` per 30s clip** on your M4 Pro, and FFmpeg 8.1 `sendcmd` feeds parsed Insta360 `0x0300` IMU gyro roll (`100/101` clips have live IMU trailers!) and smooth virtual-camera pans directly into `v360`.
3. **Frame-Rate Discovery (`25.0 fps` vs `29.97 fps`):**
   - `Dec 21 #022–#047` (`25` clips) were recorded at **`25.0 fps`**, while the remaining `76+` masters are **`29.97 fps`**, and `#018` & `#070` are **`3840×3840` per lens (`7.6K`)**.

---

## 2. Reconciled 200.66 GB Inventory & Excluded Non-Trip Clips

| Storage Bucket / Cluster | Files | Size (GB) | Status & Verification |
|---|---:|---:|---|
| **`My Drive/insta360/Originals`** | `255` | `179.98 GB` | `198 .insv` + `47 .lrv` + `5 .insp` (`72 MP` 360° photos!) + `3 .jpg` + `1 .mp4` (`#071` `1.85 GB`) |
| **`My Drive/insta360/Camera-DCIM`** | `74` | `5.29 GB` | **100% uploaded (`74/74` complete, `+48` files since Dec 9)** — unlocks new masters for `#018, #048, #049, #067, #072, #080` |
| **`My Drive/insta360/` (Root Stitched)** | `24` | `15.39 GB` | High-bitrate stitched `.mp4` exports |
| **Total Drive `insta360/` Library** | **`353`** | **`200.66 GB`** | `87` trip masters (`62.31 GB`) already on local `Desktop/DCIM`; `105` masters (`110.95 GB`) remote on Drive |
| **Excluded: Dec 16 Christmas (`#004–#017`)** | `28` | `4.14 GB` | **0% leakage** into flat streams, catalog, or story plans |
| **Excluded: Jan 24 Post-Trip (`#112, #116–#118`)** | `7` | `0.23 GB` | **0% leakage** (joined strictly on `(date, seq)` so Jan 24 `#112/#116–118` never collide with Dec 23 Kinnakorai `#112/#116–118`) |

### Coverage & Quality Gaps Found in Current `01_flat_streams/`
- **9 LRV-Only Clips Where Full Masters Exist (`3.74 GB`):** `#018, #032, #037, #040, #051, #067, #080` (`5.7K/7.6K .insv`) + `#071, #072` (`.mp4` masters).
- **Zero / Single-Angle Clips:** `#048, #049` (0 streams, newly uploaded masters), `#111` (`0 B` aborted 1:25 AM recording), and single-angle `#018, #060, #061, #067`.
- **24 Sub-1080p / 720p FlowState-Only Clips (`9.18 GB`):** Including `#020, #022, #036, #042, #043, #047, #055, #057`.
- **58 Clips Whose `v06` Story Dossier Was Computed on `.lrv` Proxies** (all `56` dual-lens masters sit locally in `Desktop/DCIM`!).

---

## 3. Two Disk-Safe Reprocessing Options (`30 GiB` Free Local SSD Guardrail)

> [!WARNING]
> `/System/Volumes/Data` currently has **`30 GiB` (`~32 GB`) free** (`93%` full). All `171.4 GB` of trip masters is `5.3×` free disk space — so raw `.insv` masters must **never** be bulk-downloaded at once.

```mermaid
flowchart LR
    DCIM["87 Local DCIM Masters\n(62.3 GB · Read In-Place, 0 GB Copy)"] --> P1
    DRV["105 Remote Drive Masters\n(111.0 GB · 30 Batches <= 5 GB)"] --> SCR["Bounded Scratch Buffer\n(<= 5 GB · MD5 Verified)"]
    SCR --> P1["Pass 1: -hwaccel videotoolbox\n[0:v:1][0:v:0]hstack + 0.5fps 4-Dir Index\n+ Qwen3-VL-4B + Whisper-Turbo"]
    P1 --> P2["Pass 2: Gyro-Leveled 1080p\n+ Keyframed Hero Virtual-Cam Pans"]
    P2 --> DEL["Verify & Purge Scratch .insv\n(Keep >= 12-20 GB Free SSD Floor)"]
```

| Reprocessing Mode | Scope | Local SSD Needed | Measured M4 Pro Wall Time | Best When |
|---|---|---:|---:|---|
| **Mode 1 — Targeted Delta Upgrade** | **45 priority clips** (`41.6 GB` total; only `16.7 GB` / 7 clips downloaded from Drive; upgrades all `.lrv`-only, `720p`-only, missing, single-angle & 16 hero pans with `[1][0]hstack` + gyro roll) | **`~5.8 GB`** net output (fits easily inside current `30 GiB` free space!) | **`~32 – 54 mins`** (`~41 min` mid) | Immediately after approving `v0.8.3` 5-min demo to unlock crisp 1080p multi-angle masters fast |
| **Mode 2 — Full Clean 200 GB Master Re-Ingest** | **All 192 trip masters (`173.3 GB`, `3.9–4.4 hrs` raw footage)** in `30` rolling `<= 5 GB` Drive batches + `2` in-place DCIM batches, dense 2s VLM + Whisper-Turbo word index + selective 1080p/HEVC extraction | Needs **`>= 20 GB` freed** (or an external SSD path) to keep comfortable safety margin above `8 GB` floor | **`~4.5 – 5.7 hrs`** overlapped (`~7–8 hrs` overnight `/goal` run) | Complete ground-up archival re-index & 22-minute 6-chapter master documentary |
