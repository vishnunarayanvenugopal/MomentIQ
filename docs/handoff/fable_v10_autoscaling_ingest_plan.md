# MomentIQ v1.0 — Hardware-Aware, Auto-Configuring Parallel Ingest & Render

**Author:** Claude Fable (architecture + Haiku implementation blueprint) · **Date:** 2026-12-28 · **Repo state:** `main` @ `ea0f8c0`, read-only. No repo code was changed.

**Evidence tags used throughout**

| Tag | Meaning |
|---|---|
| **[M]** | Measured: read from `crawler_v2_ledger.jsonl`, the shot-window JSONL, the audit JSON, or the audit's micro-benchmarks on this M4 Pro |
| **[I]** | Inferred from measured data (stated reasoning, could be wrong) |
| **[E]** | Modeled estimate, not run |
| **[U]** | Unverified assumption that needs a spike test before anyone relies on it |

**Path correction.** The brief names `src/vidx/m01_ingest/{rolling_batch_crawler,reframe,shot_window_index}.py`. Those paths do not exist. The files read for this plan are:

- `src/vidx/m03_intel/rolling_batch_crawler.py` (1,100 lines)
- `src/vidx/m01_reframe/reframe.py` (960 lines)
- `src/vidx/m03_intel/shot_window_index.py` (1,105 lines)
- `src/vidx/m06_render/render.py` (684 lines)

Supporting reads: `m01_reframe/imu_gyro.py`, `m06_render/vfx.py`, `m06_render/color.py`, `m08_catalog/drive_batch.py`, `tests/test_v090_shot_window_index.py`, `docs/HANDOFF.md`, `docs/handoff/drive_200gb_audit_and_reprocess_plan.md`, and `projects/full_bike_trip_film/03_intel/{crawler_v2_ledger.jsonl, drive_200gb_audit_and_reprocess_plan.json, shot_windows_v2/*.jsonl}`.

---

## 0. Three findings that change the plan

1. **The 4.9 min/GB baseline is about 80 % byte-proportional, which points at the Drive download, not at FFmpeg.** [I] A two-parameter fit of the six timed ledger clips gives `wall ≈ 240 s/GB + 0.8 s per footage-second`. The compute term matches the audit's micro-benchmarks. The byte term implies about 4.2 MB/s end to end. The ledger has one timestamp per clip, so this split is an inference. Step 0 of the implementation adds per-stage timers to settle it.
2. **Proxy-First cannot help the remote archive as it stands today.** [M] Of the 104 remote `.insv` masters (109.08 GB), 103 have `lrv_on_drive: false`. All 87 masters that are already local have an LRV on Drive. The proxies sit next to the masters that need no download. Section 3.1 gives three ways to close this gap; the cheapest is a user action (upload the missing LRVs from the SD card or Insta360 app if they still exist).
3. **Full-raw speed-up is capped by the network.** [E] If roughly 4 MB/s is the real line rate, no architecture gets full-raw 200 GB past about 1.2×. A 3× result needs about 11 MB/s sustained; 8× needs about 30 MB/s. A 10-minute download probe (Section 5, WP0) decides which world we are in.

Two blockers sit outside the code. Drive credentials on this Mac currently list the three footage folders as empty (`docs/HANDOFF.md:107-111`). The data volume has 24 GB free of 460 GB [M, `df` today], which is 14 GB above the 10 GB floor, so two concurrent 5 GB masters plus look-ahead do not fit without an external scratch SSD or freed space.

---

## 1. Bottleneck analysis (grounded in current code)

### 1.1 What the ledger actually measures

`crawler_v2_ledger.jsonl` holds 14 rows: 7 `clip_verified` + 7 `scratch_purged`, all `mode: remote_drive_batch`, all `roll_source: imu`, sources under `/tmp/vidx_phase2_scratch/`. The "gap" below is the time from the previous clip's purge row to this clip's verified row. It therefore includes the Orchestrator's `gdrive readonly download`, any idle time between clips, and the whole crawl. Sizes come from `insv_gb` in the audit JSON.

| Clip | GB | Footage s | Gap s | min/GB | Wall ÷ footage | Extract launches | 2-yaw windows | Lens px |
|---|---|---|---|---|---|---|---|---|
| 20251225_187 | 0.274 | 16.9 | first row, no start | – | – | 8 | 5 / 8 | 3840 |
| 20251225_184 | 1.783 | 98.5 | 479 | 4.48 | 4.86 | 7 | 5 / 49 | 3840 |
| 20251225_206 | 1.966 | 206.6 | 625 | 5.30 | 3.03 | ~43 | 74 / 103 | below 3840 |
| 20251226_209 | 2.368 | 271.5 | 777 | 5.47 | 2.86 | ~81 | 24 / 136 | below 3840 |
| 20251225_199 | 4.056 | 268.8 | 1,184 | 4.87 | 4.40 | ~61 | 76 / 134 | 3840 |
| 20251225_200 | 4.092 | 265.9 | 1,171 | 4.77 | 4.40 | ~51 | 75 / 133 | 3840 |
| 20251225_201 | 5.295 | 343.4 | 1,548 | 4.87 | 4.51 | ~77 | 114 / 172 | 3840 |
| **Six timed clips** | **19.56** | **1,454.7** | **5,784** | **4.93** | **3.98** | **~320** | | |

Launch counts are hand-counted from each row's `outputs` list. Lens px for 206 and 209 is "not 3840"; the exact value was not read.

- **[M] 4.93 min/GB** over 19.56 GB and 96.4 min. This confirms the 4.9 figure.
- **[M] kept_windows is 96–100 % on six of seven clips** (49/49, 102/103, 131/136, 133/134, 131/133, 172/172). On this Dec 25 night footage the "greedy" policy keeps essentially everything, so extraction decodes the whole master again, and a second time wherever two yaws are chosen.
- **[I] Time tracks bytes, not extraction work.** Among the four 3840-px clips, min/GB stays within 4.5–4.9 while the extraction load varies from 1.10 to 1.66 angles per window. Clip 184 has the least extraction work and the highest bitrate, and it is the slowest per footage-second.
- **[I] Fit: `gap ≈ 240 s/GB + 0.8 s/footage-s`**, residuals within about 7 % on all six clips. Byte term ≈ 81 % of the 5,784 s; duration term ≈ 20 %.
- **[I] The duration term agrees with the audit's micro-benchmarks** (`drive_200gb_audit_and_reprocess_plan.md:332-340`): index 0.183 s/s, plus about 1.5 angles × 0.22–0.28 s/s, plus per-launch overhead ≈ 0.6–0.8 s/s.
- **Caveat.** Six points; GB and duration are partly collinear (the two low-bitrate clips also have smaller lens streams); Orchestrator idle time would also land in the byte term if it scaled with file size. Treat 80/20 as the working hypothesis, not a result.

### 1.2 `rolling_batch_crawler.py` + `shot_window_index.py`: causes, ranked by estimated share

| # | Cause | Where | Effect | Tag |
|---|---|---|---|---|
| 1 | Download is outside the crawler and strictly serial with compute. `remote_drive_batch` only accepts files already in scratch. | docstring `:21-22`; `crawl()` `:1067-1070`; `run_remote_drive_batch` `:1012-1024` | Download never overlaps decode. Probably the ~240 s/GB term. | [I] |
| 2 | One clip at a time. | `_batch` `:998-1003` is a list comprehension over `process_clip` | No parallelism across clips at any stage. | [M] |
| 3 | Scratch cap makes look-ahead impossible. `DiskGuard(max_scratch_gb=5.0)` is the default and the crawler never passes another value. | `shot_window_index.py:928`, `:1008-1016`; `rolling_batch_crawler.py:774` | A second 4–5 GB master is refused while the first is in scratch. | [M] |
| 4 | One FFmpeg launch per (segment, yaw), each with an input seek into dual 3840² HEVC, a new hardware decode session, a new encoder session and a `v360` init. | loop `:916-930`; `build_extract_cmd` `:373-396` | ~320 launches for 24 minutes of footage; many are single 2 s windows. | [M] count, [E] cost |
| 5 | Overlapping yaws decode the same master time range again. Each launch decodes for exactly one yaw. | `plan_segments` `:673-692`; chosen yaws `:647-653` | 1.10–1.66 full decodes for extraction on top of the index decode. Clip 201: about 2.66 master decodes in total. | [M] |
| 6 | IMU trailer is re-read, re-decoded and re-filtered once per segment. | `:921` → `imu_gyro.write_gyro_roll_sendcmd` `:221-262` → `read_imu_samples` `:107-126` | ~77 repeats on clip 201. | [M] count |
| 7 | `ffprobe` after every segment. | `_verify_output` `:927`, `:963-971` | One more process per segment. | [M] |
| 8 | Index pass decodes every frame to keep one per 2 s. No `-skip_frame nokey`. | `build_index_decode_cmd` `:347-370` | 0.183 s/s measured; a keyframe-only decode should be several times cheaper. | [M] rate, [U] gain |
| 9 | Master is md5-hashed twice. `_process` calls `swi.md5_file`; `safe_purge` calls `verify_md5`, whose cache was never primed. | `rolling_batch_crawler.py:825`; `shot_window_index.py:1054-1062`, `:1095` | ~1.4 s/GB each at 713 MB/s, about 1 % of the baseline. Purge rows trail verified rows by 0–9 s, consistent with this. | [M] |
| 10 | Scoring is single-threaded: `cv2.imread` + stats + Apple Vision faces for 4 frames per window, plus audio forensics per 10 s. | `score_windows` `:504-654`, inner loop `:542-575` | Unmeasured. | [U] |
| 11 | GPU queue is filled one row per SQLite connection, and every connection re-runs the full DDL and a commit. | `_enqueue_gpu` `:973-983`; `enqueue_gpu_task` `:514-533`; `connect` `:349-369` | Up to ~690 connections for clip 201. Seconds, not minutes. | [M] count |
| 12 | Output-size estimate is about 3× low for this footage: it assumes 40 % kept × 1.3 angles; the ledger shows ~97–100 % kept × 1.1–1.7 angles. | `estimate_output_gb` `:428-433` | Harmless serially. With parallel workers on a disk 14 GB above the floor it under-reserves. | [M] |

Items 4–7 together are the launch overhead inside the ~0.8 s/s compute term. Items 1–3 are the byte term.

### 1.3 `reframe.py`

- **One FFmpeg process per 5 s compass window.** `run_reframe_pipeline` calls `probe_compass_window` inside `for w_idx in range(n_windows)` (`:806-818`); each call seeks and grabs one frame for 8 directions (`:205-249`). A 343 s clip costs 69 launches. When no `.lrv` exists the probe source is the full master (`:751`).
- **One full decode per (direction, span, aspect).** The triple loop at `:872-909` calls `_extract_flat_clip` (`:491-566`) once per output. With `max_views_per_window: 3` and two aspects that is up to six decodes of the same footage.
- **Up to four attempts per extraction.** Two encoders × two hwaccel attempts (`:546-565`, `:186-202`).
- **IMU re-read per extraction** (`:527-531`), then **another decode per output** for `measure_stream_shake_jerk`, and a re-encode if it trips (`:912-915`).
- **No `-nostdin` on any FFmpeg call in this file** (`:238`, `:428`, `:552`, `:631`, `:674`). The crawler and renderer already have it. The v0.9.2 hardening did not reach `reframe.py`.
- **Two divergent builders for the same 4-way graph.** `extract_4dir_index_frames_and_flac` (`:569-644`) and the crawler's `build_index_decode_cmd` differ in three ways: filter order (`sendcmd` before `fps` here, after `fps` in the crawler), instance naming (shared `v360@lvl` here, `v360@lvl0..3` plus `fanout_sendcmd` in the crawler), and `rorder=rpy` (set here at `:534/:605/:613`, absent from the crawler's `_v360_flat` at `rolling_batch_crawler.py:341-344`). The `rorder` difference changes how roll is applied to side yaws, so the crawler's existing `y090`/`y270` extracts may be levelled differently from reframe's. This needs a visual check before the two are unified (open item D4).

### 1.4 `render.py`

- **Chunks render one after another.** The loop at `:590-627` runs `_render_video_slice` per chunk. Chunks are cut-aligned, frame-exact and carry no audio, and the final mux is a stream copy (`:630-653`), so they are independent and can run in parallel.
- **Colour pre-probe is serial**: `_preprobe_grade_context` `:304-318` calls `probe_clip_color_metrics` per clip (OpenCV `VideoCapture`, `color.py:230-257`).
- **Two things break if chunks are simply run concurrently:**
  - Caption PNGs are written to `cap_dir / f"{cue.cue_id}.png"` (`:479`). A cue that straddles a chunk boundary is rendered by both chunks to the same path.
  - `ensure_rendered_vfx_clip` treats a cache file as valid when it exists and exceeds 10 kB (`vfx.py:993`). A file another chunk is still writing passes that test.
- **Encoder ladder is hard-coded** to VideoToolbox then `libx264` (`:37-49`). No NVENC, VAAPI, QSV or AMF path.

### 1.5 Why none of this runs on another machine today

| Blocker | Where |
|---|---|
| Crawler defaults `hwaccel="videotoolbox"`, `vcodec="hevc_videotoolbox"` with no fallback; a non-zero exit fails the clip | `rolling_batch_crawler.py:751-752`, `:783-787` |
| Reframe hard-codes VideoToolbox decode and `h264_videotoolbox` | `reframe.py:172`, `:195`, `:547` |
| `DiskGuard` measures `/System/Volumes/Data`, then `/`, never the volume that holds `scratch_root`, so an external scratch SSD is invisible | `shot_window_index.py:830`, `:966-971` |
| Protected roots and caption fonts are macOS paths | `shot_window_index.py:898-905`; `render.py:60-72` |
| VLM and ASR are MLX-only (`mlx_vlm`, `mlx_whisper`) | `m03_intel/intel.py:150`, `asr_local.py:256`, `deep_local_context.py:185` |
| The GPU queue has no consumer in `src/`: `pending_gpu_tasks` / `mark_gpu_task` are called only from tests | `shot_window_index.py:536-553` |

v1.0 therefore scopes cross-platform support to the FFmpeg stages (ingest, reframe, render). On non-Apple machines `gpu_backend` resolves to `none`: the queue fills and the enrichment pass is skipped with a warning.

---

## 2. `hardware_profile.py` auto-detection spec

**File:** `src/vidx/core/hardware_profile.py`. Standard library + `pyyaml` only (already a dependency). No `psutil`. Every probe runs through an injectable `run` callable with a 5 s timeout, never raises, and records failures in `probe_errors`.

### 2.1 Probes

| Field | macOS | Linux | Windows |
|---|---|---|---|
| `os`, `arch` | `platform.system()`, `platform.machine()` | same | same |
| `cpu_brand` | `sysctl -n machdep.cpu.brand_string` | `model name` in `/proc/cpuinfo` | `platform.processor()`, else `wmic cpu get name` |
| `apple_chip`, `apple_variant` | regex `Apple (M\d+)(?: (Pro\|Max\|Ultra))?`; no suffix → `base` | – | – |
| `logical_cores` | `os.cpu_count()` | `len(os.sched_getaffinity(0))` (honours cgroups/taskset) | `os.cpu_count()` |
| `physical_cores` | `sysctl -n hw.physicalcpu` | unique `(physical id, core id)` pairs in `/proc/cpuinfo`, else logical ÷ 2 | `NumberOfCores` via `wmic`, else logical ÷ 2 |
| `perf_cores` | `sysctl -n hw.perflevel0.physicalcpu` | `physical_cores` | `physical_cores` |
| `ram_gb` (GiB) | `sysctl -n hw.memsize` | `SC_PAGE_SIZE × SC_PHYS_PAGES`, capped by `/sys/fs/cgroup/memory.max` when numeric | `GlobalMemoryStatusEx` via `ctypes` |
| `gpu_vendor`, `gpu_name`, `gpu_vram_gb` | `apple`, chip name, `ram_gb` (unified) | `nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits`; else `/dev/dri/renderD128` → `intel`/`amd` by `vainfo`; else `none` | `nvidia-smi` as left; else `none` |
| `encode_engines`, `decode_engines` | lookup by variant: base/Pro 1 / 1, Max 2 / 1, Ultra 4 / 2 | NVIDIA: 1 / 1 if VRAM < 12 GB, else 2 / 1; otherwise 1 / 1 | as Linux |
| `on_battery` | `pmset -g batt` contains `Battery Power` | `/sys/class/power_supply/AC*/online == 0` | `GetSystemPowerStatus` |
| `free_gb{scratch,project,output}` | `shutil.disk_usage(nearest existing parent)` per path | same | same |
| `ffmpeg_version` | first line of `ffmpeg -hide_banner -version` | same | same |

The Apple engine counts come from Apple's published chip specifications, not from a probe: no public API exposes them. They and the NVIDIA defaults are overridable per machine in YAML. NVENC session limits depend on GPU model and driver version, so the NVIDIA numbers are deliberately conservative. [U]

**Codec capability is tested, not looked up.** `ffmpeg -encoders` lists what was compiled in, not what works on this host (`hevc_nvenc` appears on machines with no NVIDIA GPU).

1. `ffmpeg -hide_banner -filters` must contain `v360`, `hstack`, `split`, `sendcmd`, `trim`. If not, raise `HardwareProfileError` with an install hint. This is the only hard failure.
2. For each candidate encoder, in the platform order from YAML `codecs`, run a smoke encode: `ffmpeg -nostdin -v error -f lavfi -i testsrc2=s=1920x1080:r=30 -frames:v 8 -c:v <enc> -f null -`. Exit 0 puts it in `encoders_ok`. VAAPI adds `-vaapi_device /dev/dri/renderD128 -vf format=nv12,hwupload`.
3. For each candidate hwaccel (`videotoolbox`, `cuda`, `vaapi`, `qsv`, `d3d11va`), encode a 0.3 s HEVC sample with the chosen encoder (or `libx265`/`libx264`), then decode it with `-hwaccel <name>`. Exit 0 puts it in `hwaccels`.
4. Hardware frames are always downloaded to system memory (no `-hwaccel_output_format`). `hstack` and `v360` are CPU filters on every platform, so the same graph works everywhere.

The synthetic source is `testsrc2`. Do not use `drawtext`: this Mac's FFmpeg build has no text filters.

**Cache.** The probe is written to `~/.cache/vidx/hardware_probe.json`, keyed by hostname + OS version + ffmpeg path and mtime, with a 7-day TTL. `free_gb` and `on_battery` are always re-read. `--reprobe` and `VIDX_HW_REPROBE=1` bypass the cache.

### 2.2 Deterministic tier selection

A pure function of the probe. First match wins; thresholds live in YAML `selection`.

```
hw_hevc      = any(e in encoders_ok for e in (hevc_videotoolbox, hevc_nvenc, hevc_vaapi, hevc_qsv, hevc_amf))
hw_any       = hw_hevc or any(h264_* hardware encoder in encoders_ok)
strong_media = apple_variant in {max, ultra} or encode_engines >= 2 or (gpu_vendor == nvidia and gpu_vram_gb >= 12)

workstation_max : ram_gb >= 56 and perf_cores >= 10 and hw_hevc and strong_media
pro_m4          : ram_gb >= 22 and perf_cores >= 8  and hw_hevc
balanced        : ram_gb >= 20 and perf_cores >= 4  and hw_any
eco             : everything else

if on_battery and tier != eco and not VIDX_HW_IGNORE_BATTERY: move one tier down
```

RAM thresholds sit below the nominal sizes (22 for "24 GB", 56 for "64 GB") because Linux and Windows report less than the sticker value.

| Machine | Tier |
|---|---|
| M4 Pro, 12-core (8P + 4E), 24 GB — this Mac | `pro_m4` |
| MacBook Air M2/M3, 8–16 GB | `eco` |
| MacBook Air M3/M4, 24 GB (4P) | `balanced` |
| M4 Max 16-core, 64 GB | `workstation_max` |
| M4 Max 14-core, 36 GB | `pro_m4` |
| M-series Ultra, 128 GB | `workstation_max` |
| Linux, 16-core, 64 GB, RTX with 24 GB VRAM, working NVENC | `workstation_max` |
| Linux, 8-core, 16 GB, Intel iGPU with VAAPI | `eco` |
| Any machine with no working hardware encoder | `eco` (software `libx264`) |

`pro_m4` is the user's name for the tier; it is the general "24–48 GB, 8+ performance cores, hardware HEVC" class and also matches a 32 GB NVENC desktop.

**Worker count is a formula inside the tier, not a constant:**

```
ingest_workers = max(1, min(
    tier.ingest_workers_max,
    floor((ram_gb - os_reserve_gb - (gpu_reserve_gb if gpu_overlap else 0)) / worker_ram_gb),
    perf_cores // 3,
    max(2, 2 * encode_engines),
))
```

With the defaults (`os_reserve_gb 6`, `gpu_reserve_gb 6`, `worker_ram_gb 4`) this gives: M4 Pro 24 GB → 2; 16 GB laptop → 1; M4 Max 16-core 64 GB → 4; Ultra 128 GB → 6. `worker_ram_gb` and `gpu_reserve_gb` are estimates [E]; the WP0 benchmark records peak RSS so they can be corrected.

### 2.3 Knobs per tier (built-in defaults, mirrored in YAML)

| Knob | eco | balanced | pro_m4 | workstation_max |
|---|---|---|---|---|
| `ingest_workers_max` | 1 | 1 | 3 (M4 Pro resolves to 2) | 6 (Max resolves to 4) |
| `ffmpeg_threads` per worker | `auto` = `max(2, perf_cores // ingest_workers)` | auto | auto | auto |
| `score_threads` | 2 | 4 | 4 | 8 |
| `prefetch_depth` (ready files queued ahead) | 1 | 1 | 2 | 4 |
| `max_prefetch_gb` (all scratch bytes: in flight + queued) | 6 | 8 | 16 | 48 |
| `min_free_disk_gb` | 10 | 10 | 10 | 20 |
| `download_parallel_files` | 1 | 1 | 2 | 4 |
| `download_streams` per file | 2 | 4 | 4 | 8 |
| `fanout_max_outputs` per FFmpeg graph | 2 | 4 | 6 | 8 |
| `bridge_gap_windows` | 2 | 1 | 1 | 0 |
| `index_decode` | `auto` | `auto` | `auto` | `auto` |
| `vlm_batch_size` | 1 | 2 | 4 | 8 |
| `gpu_overlap` (run VLM/Whisper during ingest) | false | false | true | true |
| `render_chunks` | 1 | 2 | 2 | 4 |
| `ingest_mode` | `proxy_first` | `proxy_first` | `proxy_first` | `proxy_first` |

`vlm_batch_size` is the number of frames handed to the model per request. The worker uses true batched generation only if the installed `mlx_vlm` exposes it (feature-detected at runtime); otherwise it loops inside one loaded-model session. No throughput gain is claimed for it. [U]

**Runtime clamps**, applied last on every run and recorded in `profile.source[knob]` as `clamp:<reason>`:

- `max_prefetch_gb = min(value, free_gb[scratch] - min_free_disk_gb - output_reserve_gb)`
- `prefetch_depth` and `ingest_workers` are reduced until `ingest_workers × largest_master_gb ≤ max_prefetch_gb`. A single oversize master still uses the existing "admitted alone" rule (`shot_window_index.py:1011-1015`).
- `ingest_workers` is re-evaluated with the RAM formula.

On this Mac today: 24 GB free − 10 floor − 3 output reserve = **11 GB** of scratch, so `pro_m4` clamps to 2 workers with no look-ahead on 5 GB masters, or 1 worker + 1 prefetched. An external scratch SSD removes the clamp.

### 2.4 `configs/hardware_profiles.yaml` schema

```yaml
schema: vidx.hardware_profiles/v1

selection:                      # thresholds for select_tier(); first match top-down
  workstation_max: {min_ram_gb: 56, min_perf_cores: 10, require_hw_hevc: true, require_strong_media: true}
  pro_m4:          {min_ram_gb: 22, min_perf_cores: 8,  require_hw_hevc: true}
  balanced:        {min_ram_gb: 20, min_perf_cores: 4,  require_hw_any: true}
  eco:             {}
  demote_on_battery: true

safety:
  clamp: true                   # false = trust the numbers below even if disk/RAM say otherwise
  os_reserve_gb: 6
  gpu_reserve_gb: 6
  worker_ram_gb: 4
  output_reserve_gb: 3

codecs:                         # ordered candidates; first one that passes the smoke test wins
  darwin:
    hwaccel: [videotoolbox, none]
    extract: [hevc_videotoolbox, h264_videotoolbox, libx264]
    render:  [h264_videotoolbox, libx264]          # VIDX_VIDEO_CODEC=hevc still switches to the HEVC ladder
  linux:
    hwaccel: [cuda, vaapi, qsv, none]
    extract: [hevc_nvenc, hevc_vaapi, hevc_qsv, h264_nvenc, h264_vaapi, libx264]
    render:  [h264_nvenc, h264_vaapi, h264_qsv, libx264]
  windows:
    hwaccel: [cuda, d3d11va, qsv, none]
    extract: [hevc_nvenc, hevc_amf, hevc_qsv, h264_nvenc, h264_amf, libx264]
    render:  [h264_nvenc, h264_amf, h264_qsv, libx264]
  encoder_args:                 # appended after -c:v <name>; {bitrate_k} is substituted
    hevc_videotoolbox: ["-b:v", "{bitrate_k}k", "-tag:v", "hvc1"]
    h264_videotoolbox: ["-b:v", "{bitrate_k}k", "-pix_fmt", "yuv420p"]
    hevc_nvenc:        ["-preset", "p5", "-b:v", "{bitrate_k}k", "-tag:v", "hvc1"]
    h264_nvenc:        ["-preset", "p5", "-b:v", "{bitrate_k}k", "-pix_fmt", "yuv420p"]
    hevc_vaapi:        ["-b:v", "{bitrate_k}k"]
    libx264:           ["-preset", "veryfast", "-crf", "19", "-pix_fmt", "yuv420p"]

tiers:
  eco:
    ingest_workers_max: 1
    ffmpeg_threads: auto
    score_threads: 2
    prefetch_depth: 1
    max_prefetch_gb: 6
    min_free_disk_gb: 10
    download_parallel_files: 1
    download_streams: 2
    fanout_max_outputs: 2
    bridge_gap_windows: 2
    index_decode: auto          # auto | keyframes | full
    vlm_batch_size: 1
    gpu_overlap: false
    render_chunks: 1
    ingest_mode: proxy_first    # proxy_first | full_masters
  balanced:        {ingest_workers_max: 1, score_threads: 4, prefetch_depth: 1, max_prefetch_gb: 8,  min_free_disk_gb: 10, download_parallel_files: 1, download_streams: 4, fanout_max_outputs: 4, bridge_gap_windows: 1, vlm_batch_size: 2, gpu_overlap: false, render_chunks: 2}
  pro_m4:          {ingest_workers_max: 3, score_threads: 4, prefetch_depth: 2, max_prefetch_gb: 16, min_free_disk_gb: 10, download_parallel_files: 2, download_streams: 4, fanout_max_outputs: 6, bridge_gap_windows: 1, vlm_batch_size: 4, gpu_overlap: true,  render_chunks: 2}
  workstation_max: {ingest_workers_max: 6, score_threads: 8, prefetch_depth: 4, max_prefetch_gb: 48, min_free_disk_gb: 20, download_parallel_files: 4, download_streams: 8, fanout_max_outputs: 8, bridge_gap_windows: 0, vlm_batch_size: 8, gpu_overlap: true,  render_chunks: 4}
  # keys omitted in a tier inherit from eco

machines:                       # optional pins; first match wins (fnmatch on cpu_brand and/or hostname)
  - match: {cpu_brand: "Apple M4 Pro*"}
    tier: pro_m4                # optional: force the tier
    set:  {ingest_workers: 2}   # optional: exact knob values (bypasses the worker formula)
    probe: {encode_engines: 1, decode_engines: 1}   # optional: correct a table-derived probe value

overrides: {}                   # global knob overrides, e.g. {scratch_root: /Volumes/T7/vidx_scratch, max_prefetch_gb: 60}
```

Unknown keys, unknown tiers, a wrong `schema`, or out-of-range values (`ingest_workers < 1`, negative GB) raise `HardwareProfileError` naming the key and the allowed values. A missing file is not an error: the built-in table (identical to the file above) is used.

### 2.5 Override precedence

Lowest to highest. Each resolved knob records its winner in `profile.source[knob]`.

1. Built-in defaults in code
2. YAML `tiers.<selected tier>`
3. YAML `machines[*].set` (first matching entry)
4. YAML `overrides`
5. Environment: `VIDX_HW_<KNOB>` in upper case, e.g. `VIDX_HW_TIER`, `VIDX_HW_INGEST_WORKERS`, `VIDX_HW_VLM_BATCH_SIZE`, `VIDX_HW_RENDER_CHUNKS`, `VIDX_HW_MAX_PREFETCH_GB`, `VIDX_HW_MIN_FREE_DISK_GB`, `VIDX_HW_INGEST_MODE`, `VIDX_HW_PROFILE_YAML`
6. CLI flags: `--hw-tier`, `--ingest-workers`, `--vlm-batch-size`, `--render-chunks`, `--max-prefetch-gb`, `--min-free-disk-gb` (the existing `--min-free-gb` stays as an alias), `--full-masters`, `--no-fanout`, `--hw-profile-yaml`
7. Runtime clamps (Section 2.3), unless `safety.clamp: false`, `VIDX_HW_NO_CLAMP=1` or `--no-hw-clamp`

Every performance knob is overridable, including the clamps. Two things are not performance knobs and stay fixed: `DiskGuard.safe_purge` rules (scratch-only, md5 + probed outputs) and the `$0` cloud-key scrub. The existing `VIDX_VIDEO_CODEC` / `VIDX_VIDEO_BITRATE` keep their current meaning in `render.py`.

`vidx hw-profile [--json] [--reprobe]` prints the probe, the tier, every knob with its source, and any clamps with their reasons.

---

## 3. Four high-speed optimizations (configurable per tier)

### 3.1 Proxy-First Smart Hero Pull

**Flow**

1. **Index from the proxy.** For each clip with a proxy, run the existing 4-direction index pass on the `.lrv` (single-stream dual fisheye, `[0:v:0]` instead of `hstack`; `reframe.py:180-181`). Windows are written with `master.where = "proxy:lrv"`, `extract.status = "deferred"`, `provenance.index_source = "lrv"`. The ledger gets a new event, `clip_indexed_proxy`, so `Ledger.is_done` (which only matches `clip_verified`) never mistakes a proxy index for a finished master.
2. **Enrich and select.** Frames and FLAC go to `gpu_queue` as today. The Story Compiler's existing resolver, `resolve_query_yaml_to_lock` (`shot_window_index.py:768-823`), already emits `window_id, clip_key, t0, t1, yaw, master_file` per pick. No resolver change is needed.
3. **Plan hero spans.** Group picks by clip, pad each by `hero_pad_sec` (default 2.0), merge spans closer than `hero_merge_gap_sec` (default 4.0), union the yaws.
4. **Pull only those spans from the master**, one fan-out FFmpeg run per span (Section 3.2):
   - master is local → read in place;
   - ranged access works → `ffmpeg -ss t0 -t dur -i <range URL>` so only the `moov` atom and the span's bytes are fetched;
   - otherwise, or when spans cover more than `hero_full_threshold` (default 35 %) of the clip → full download through the prefetch queue (Section 3.3), extract, purge.
5. **Write back.** Outputs keep today's names (`{clip_key}_w{first:04d}-{last:04d}_y{yaw:03d}.mp4`); windows become `extract.status = "hero_kept"`; a `hero_pulled` ledger row keyed by `(lock sha256, clip_key, t0, t1, yaws)` makes the pull resumable.

`--full-masters` (or `ingest_mode: full_masters`) skips steps 2–4 and runs the current greedy path on every master, with optimizations 3.2–3.4 applied.

**Why yaw choices transfer from proxy to master.** [M] `.lrv` yaw 0 equals `.insv` yaw 0 under the canonical `[0:v:1][0:v:0]` stack, verified on 101 of 101 local pairs (`reframe.py:168-171`).

**What does not transfer.** Clarity (`lap_var`) measured on low-resolution proxy frames is not comparable with master-derived values, and the usability floor `_MIN_USABLE_LAP_VAR` was tuned on master frames. Proxy-indexed windows carry `index_source` so queries can tell them apart, and the hero pull re-measures clarity on one master frame per span.

**The proxy gap.** [M] From the audit JSON `clip_table`:

| Masters | Count | GB | LRV on Drive |
|---|---|---|---|
| Local (read in place) | 87 | 62.31 | 87 of 87 |
| Remote | 104 | 109.08 | 1 of 104 |

As audited, proxy-first reaches none of the bytes that need downloading. Three ways to close the gap, cheapest first:

| Option | What it takes | Status |
|---|---|---|
| **A. Upload the missing LRVs** | The camera writes one `.lrv` per `.insv`. If the SD card or the Insta360 app still has them, uploading ~104 files (≈ 8 GB at the audit's ≈ 76 MB mean) makes proxy-first fully effective. | User decision D1 |
| **B. Ranged sparse index** | Serve Drive over local HTTP with range support (`rclone serve http … --read-only`, no FUSE needed) and index the master with keyframes only: `-skip_frame nokey -discard nokey` before `-i`. Only the `moov` atom, keyframes and audio are fetched. | [U] Needs spike S1: GOP length of X5 files, bytes actually fetched, seconds per range request, whether `fps=0.5` still lands on a 2 s grid |
| **C. Backfill on first contact** | The first time a master is downloaded, also write a local proxy (side-by-side 1440×720 HEVC ≈ 2 Mbps + AAC) and an IMU sidecar. No gain on the first pass. Every later re-index, new story or `PIPELINE_VERSION` bump (which invalidates ledger rows, `rolling_batch_crawler.py:279`) then costs minutes instead of a 109 GB re-download. | Design ready, WP6 |

Per clip, the orchestrator picks the first available source in the order local LRV → Drive LRV → backfilled proxy → ranged sparse (if enabled and proven) → full master, and logs `proxy_source` in the ledger.

The keyframe-only decode in option B is also worth testing locally: it would cut the 0.183 s/s index pass for in-place masters. `index_decode: auto` enables it per file only when `ffprobe` shows keyframes at most 2 s apart; otherwise it falls back to the full decode.

### 3.2 Single-decode fan-out (`reframe.py`)

One canonical builder replaces the per-(segment, yaw) launches in the crawler and the per-(direction, span, aspect) launches in `run_reframe_pipeline`.

```
ffmpeg -hide_banner -nostdin -y -v error -hwaccel <hw> -ss <t0> -t <dur> -i <src>
  -filter_complex "
    [0:v:1][0:v:0]hstack[i];
    [i]sendcmd=f=<roll.fanN.cmd>,split=N[s0]…[sN-1];
    [s0]trim=start=<a0>:duration=<d0>,setpts=PTS-STARTPTS,
        v360@lvl0=input=dfisheye:ih_fov=193:iv_fov=193:output=flat:h_fov=82:yaw=<y0>:w=1920:h=1080:interp=lanczos[o0];
    …
    [0:a:0]asplit=N[a0]…[aN-1];
    [a0]atrim=start=<a0>:duration=<d0>,asetpts=PTS-STARTPTS[ao0]; …"
  -map "[o0]" -map "[ao0]" <vcodec args> -c:a aac -b:a 192k -movflags +faststart <out0>
  …
```

- **One decode and one `hstack` per group**, N ≤ `fanout_max_outputs` outputs. For the standard four-angle case N = 4 with yaws `0 / 90 / 180 / −90` (270 is normalised by the existing `ffmpeg_yaw`).
- **`trim` sits before `v360`** in each branch, so frames outside an output's sub-range are dropped before the expensive remap. Whole-group outputs omit `trim`.
- **Roll levelling** uses the convention already proven in production: distinct instance names `v360@lvl{k}` and `fanout_sendcmd(text, "v360@lvl", N)` (`rolling_batch_crawler.py:298-315`; all seven ledger rows show `roll_source: imu`). The IMU is read once per clip and re-based per group with `format_roll_sendcmd(start_sec=…)`; no file re-read.
- **`rorder`** is a builder parameter. Its default stays at the crawler's current behaviour (unset) until D4 is decided, so existing output geometry does not change silently.
- **`-nostdin` and `stdin=DEVNULL`** are added in `_run_ffmpeg_hwaccel_fallback` (`reframe.py:186-202`), which fixes all five call sites at once.
- **Codec arguments come from the profile** (`hw_args`, `vcodec_args`), with the profile's ordered fallbacks replacing the hard-coded ladders.

**Grouping** (`plan_fanout_groups`, pure, deterministic):

1. *Bridge.* Per yaw, merge segments whose gap is ≤ `bridge_gap_windows`. The bridged windows are extracted but their `extract.yaws` is unchanged.
2. *Components.* Sort by `(first_idx, yaw)`; a component is a maximal set of segments whose window ranges overlap or touch.
3. *Pack.* A component with ≤ `fanout_max_outputs` segments is one group. Otherwise walk it in start order; when adding a segment would exceed the cap, cut at that segment's `first_idx`. Any open segment that crosses the cut is split there, and its tail starts the next group.
4. Each group's `[t0, t1)` is the union of its members; each member becomes a `FanoutOutput(rel_start, dur, yaw)`.

Effect on the ledger clips [E]: clip 201 goes from ~77 launches and about 1.66 extraction decodes to roughly 5–8 launches and exactly one. Fan-out removes the repeated decode, not the per-angle remap and encode, so at the observed ~1.5 angles per window the extraction stage speeds up by about 1.3×, plus the launch overhead removed. When all four angles are wanted the audit's 41.6 s per 30 s (four separate runs) is the comparison point, and the modeled gain is 2.5–3×.

**Tiering.** `fanout_max_outputs` bounds simultaneous encoder sessions and memory: 2 on `eco`, 8 on `workstation_max`. `--no-fanout` restores the legacy one-launch-per-segment path for A/B runs.

**Not in v1.0.** A true single-pass `--full-masters` mode (index JPEGs + FLAC + four 1080p streams from one decode, then deleting unkept 2 s chunks) would bring the whole pipeline to one decode per master. It needs forced 2 s keyframes and the segment muxer, and at four angles the full archive is ≈ 48 GB of output, which does not fit this disk. Candidate for v1.1 with an external output volume.

### 3.3 Producer–consumer prefetch queue

The crawler stays free of network code: `test_crawler_source_has_no_cloud_clients` (`tests/test_v090_shot_window_index.py:787-790`) scans `rolling_batch_crawler.py` and `shot_window_index.py` for client imports. The queue lives in a new module and feeds `ClipSource` objects to the crawler.

```
Drive listing ──► producer threads (download_parallel_files)
                    reserve(file_gb, est_out_gb)  ── blocks while it would break a bound
                    download to scratch/<name>.part  (download_streams per file)
                    md5 == Drive md5Checksum  → rename → ready queue (≤ prefetch_depth)
ready queue ──► ingest workers ──► process_clip ──► verify ──► safe_purge ──► release(reservation)
```

**Bounds**, all enforced by `DiskGuard`, all from the resolved profile:

- `reserved_scratch_gb + file_gb ≤ max_prefetch_gb`. This counts every scratch byte: in-flight downloads, ready files, and masters being processed.
- `free_gb − pending_reserved_gb − file_gb − est_out_gb ≥ min_free_disk_gb`, measured on the volume that holds `scratch_root`, and separately on the output volume when it is a different device.
- At most `prefetch_depth` files ready and unclaimed.
- A file larger than `max_prefetch_gb` is admitted only alone and only with ≥ `oversize_min_free_gb` free. This is the existing rule (`shot_window_index.py:1011-1015`), now applied to reservations.

**`DiskGuard` additions** (backward compatible; existing tests inject `usage_fn` and are unaffected):

| Addition | Why |
|---|---|
| `volume_path` constructor argument | Measure the scratch volume instead of `/System/Volumes/Data`. Default `None` keeps today's behaviour. |
| `reserve()` / `release()` with a lock and an in-memory reserved total | Two concurrent downloads must not both be admitted against the same free space; `scratch_used_gb()` only sees bytes already written. |
| `prime_md5(path, md5)` | The md5 computed once after download is reused by `safe_purge`, removing the second full read. |
| `discard_partial(path)` | Deletes only `*.part` files strictly under `scratch_root` (crash cleanup). `safe_purge` itself is unchanged. |

**Output reservation** uses the rolling mean of `output_gb ÷ footage-second` from the last 20 `clip_verified` rows, and falls back to `estimate_output_gb` × 3 when there is no history, because the current estimate is about 3× low on this footage (Section 1.2, row 12).

**Downloaders** sit behind a small protocol. `RcloneDownloader` (`rclone copyto --multi-thread-streams N`, plus `rclone serve http` for ranged reads) is preferred; `GdriveDownloader` wraps the current `gdrive readonly download` (`drive_batch.py:123`) as the single-stream fallback. Both are subprocess-only. Whether multiple streams raise throughput on this connection is unknown [U]; WP0's download probe measures it. `docs/HANDOFF.md:110-111` notes that rclone's shared Google client ID is being retired; the user should create their own client ID before relying on rclone.

**Failure handling.** An md5 mismatch deletes the `.part`, appends `clip_failed / md5_mismatch`, and continues. A `DiskFloorError` stops the producers, lets workers finish their current FFmpeg run, and re-raises (exit code 3, as today). On restart, leftover `.part` files are discarded and verified files are re-admitted through the ledger.

### 3.4 Parallel worker pool

**Ingest (`ingest_workers`).** A `ThreadPoolExecutor` runs `process_clip` on N clips at once. Threads are sufficient because the heavy work is in FFmpeg subprocesses. Shared-state rules:

| Shared thing | Rule |
|---|---|
| `Ledger` | Already serialised by its own lock (`rolling_batch_crawler.py:250`, `:271`). |
| SQLite | One `db_lock` around `_persist` and the new bulk enqueue. WAL plus the 30 s busy timeout stay as the second line of defence. |
| GPU enqueue | New `swi.enqueue_gpu_tasks(db, rows)`: one connection, one transaction per clip. |
| Apple Vision faces | Serialised behind a `vision_lock`; its thread safety is unknown [U]. |
| Frame scoring | The four yaw chains of one clip run on `score_threads` threads. Each chain keeps its own previous-frame state, so results are unchanged. |
| FFmpeg threads | Each worker passes `-filter_complex_threads <ffmpeg_threads>` so N workers do not each claim every core. Confirm the flag on FFmpeg 8.1 first. [U] |
| Disk floor | `_run` already checks `guard.breached` before every launch (`:790-792`); the pool cancels queued clips and re-raises. |
| Result order | Returned in input order, regardless of completion order. |

Expected scaling [E]: the M4 Pro has one hardware decode engine, so two workers share it and the gain comes from the CPU side (`hstack`, `v360`, scoring). The model uses 1.45× for two workers (range 1.2–1.8) and 2.3× for four on a Max-class machine. These are the least certain numbers in this plan; the benchmark's `fanout+pool` variant replaces them.

**GPU enrichment (`vlm_batch_size`, `gpu_overlap`).** A queue consumer does not exist yet and must be written (WP7): it claims `pending` rows in priority order, runs the closed-vocabulary VLM prompt per frame, calls `apply_vlm_result`, and marks rows done. With `gpu_overlap: true` it runs while ingest is still producing frames; with `false` (eco, balanced) it runs after ingest so the model and FFmpeg do not compete for 16 GB. The audit already identified this pass as the critical path (≈ 3.5 h VLM + 0.6–1.7 h Whisper for 4.4 h of footage on this Mac).

**Render (`render_chunks`).** In `run_render_pipeline`'s chunked branch (`render.py:570-653`):

1. *Prepare, serial:* compute chunk ranges; run the colour pre-probe on `score_threads` threads; pre-render every declarative VFX clip once so the cache is complete and never written concurrently.
2. *Encode, parallel:* `ThreadPoolExecutor(render_chunks)` over `_render_video_slice`, each chunk with its own caption directory `cap_dir/ch{idx:03d}/`.
3. *Mux, serial:* unchanged stream-copy concat, in chunk order.

The chunk boundaries and filtergraphs are the same as today, so output frames are identical; only wall time changes. The encoder ladder comes from the profile. Gain is unmeasured [U]; with one encode engine on the M4 Pro the expectation is 1.3–1.7× on the encode phase.

---

## 4. Realistic projected timings

### 4.1 Assumptions

| Item | Value | Tag |
|---|---|---|
| Baseline | 4.93 min/GB end to end, serial, download included, GPU pass excluded (6 clips, 19.56 GB, 96.4 min) | [M] |
| Nominal archive | 200 GB of remote `.insv`, ≈ 4.6 h of footage at 82 s/GB (ledger clips 74 s/GB; audit totals 79–91 s/GB) | [M] range, [E] midpoint |
| Baseline for 200 GB | 200 × 4.93 min = **16.4 h** | [M] rate × size |
| Network "today" | 4.2 MB/s, the byte term of the fit, assumed to be a line or API cap that parallel streams do not lift | [I] |
| Network "30 MB/s" | The audit's middle sensitivity value, assumed reachable with multi-stream rclone | [U] |
| Compute, v1.0, one M4 Pro worker | 0.55 s per footage-second: index 0.18 [M] + fan-out extraction ≈ 0.29 [E] + overhead ≈ 0.08 [E] (today: 0.8, fit) | mixed |
| Parallel scaling | M4 Pro 2 workers ×1.45; workstation 4 workers ×2.3; eco 1 worker on cores ≈ 1.8× slower | [E] |
| Resulting compute for 4.6 h | eco ≈ 4.6 h · M4 Pro ≈ 1.75 h · workstation ≈ 1.1 h | [E] |
| Wall rule | Download and compute overlap: `wall ≈ max(download, compute)` + ≈ 5–10 % coupling loss | [E] |
| Proxy size | 8 % of master bytes assumed → 16 GB. The audit gives a rough 8–11 %: 107 LRVs = 8.11 GB (≈ 76 MB each) against a ≈ 716 MB mean local master, and the two file sets do not pair one to one. | [M] sizes, [E] ratio |
| Proxy index compute | ≈ 0.05 s/s on the M4 Pro, 0.10 eco, 0.02 workstation. Never measured. | [U] |
| Hero selection | 10 % of footage including handles (a ≈ 25-minute film) → ≈ 12 % of bytes = 24 GB, pulled by ranged reads | [E] |
| Eco machine | 16 GB Apple Silicon with hardware HEVC decode. A 16 GB x86 laptop decoding 8K HEVC in software would be 2–3× slower again (0.83 s/s was measured on this 12-core M4 Pro in software). | [E] |
| Workstation | M4 Max 64 GB, or 16-core + NVENC with 64 GB | [E] |

Nothing in the v1.0 rows has been run. They are projections to be replaced by the WP0 and WP8 benchmark output.

### 4.2 Ingest wall time for 200 GB (download + decode + extract; GPU pass excluded on both sides)

| Mode | Network | `eco` (16 GB) | **M4 Pro (12-core, 24 GB)** | `workstation_max` (64+ GB) |
|---|---|---|---|---|
| **Today, serial** (measured rate) | as measured | – | **16.4 h** | – |
| **Full 200 GB raw**, v1.0 | today, ≈ 4.2 MB/s | ≈ 13.5 h (1.2×) | **≈ 13.5 h (1.2×)** | ≈ 13.5 h (1.2×) |
| **Full 200 GB raw**, v1.0 | 30 MB/s | ≈ 4.8 h (3.4×) | **≈ 2.1 h (≈ 8×)** | ≈ 1.9–2.0 h (≈ 8×), download-bound |
| **Proxy-First Hero**, v1.0, proxies exist | today, ≈ 4.2 MB/s | ≈ 2.8 h (≈ 6×) | **≈ 2.7 h (≈ 6×)** | ≈ 2.7 h (≈ 6×) |
| **Proxy-First Hero**, v1.0, proxies exist | 30 MB/s | ≈ 0.8 h (≈ 20×) | **≈ 0.5 h (≈ 30×)** | ≈ 0.4 h (≈ 40×) |
| **Proxy-First Hero**, as audited (no proxies for remote masters, ranged index unproven) | any | same as Full raw | **same as Full raw** | same as Full raw |

How to read it:

- **Full raw at today's network rate is download-bound on every tier**: 200 GB ÷ 4.2 MB/s = 13.2 h. Hardware does not matter until the network does better. A 3× result needs about 11 MB/s sustained.
- **At 30 MB/s the M4 Pro is balanced**: 1.85 h of download against ≈ 1.75 h of compute. The eco laptop becomes compute-bound (≈ 4.6 h). The workstation stays download-bound and reaches ≈ 1.2 h (≈ 13×) at 60 MB/s.
- **Hero mode moves 40 GB instead of 200 GB** (16 GB proxies + 24 GB hero ranges), which is where the ≈ 6× at today's rate comes from. It scales with the hero fraction: a 5-minute short needs about a fifth of the hero bytes.
- **Disk on this Mac**: the M4 Pro full-raw row assumes scratch for two masters plus look-ahead (≈ 16 GB). Today's 11 GB of usable scratch clamps that; expect the two-worker gain to shrink until scratch moves to an external SSD or ≈ 10 GB is freed.

### 4.3 The audited archive on this Mac

171.4 GB across 191 `.insv` masters: 109.08 GB remote (104 files), 62.31 GB local (87 files, read in place). [M] The audit's headline of 192 masters / 173.26 GB also counts one `.mp4`.

| | Today | v1.0, ≈ 4.2 MB/s | v1.0, 30 MB/s |
|---|---|---|---|
| Full raw | ≈ 9.0 h remote (109.08 × 4.93 min) + ≈ 1.3–1.5 h local compute ≈ **10.4 h** | ≈ 7.2 h, download-bound; local masters are processed in its shadow (≈ 1.4×) | ≈ 1.8 h, compute-bound (≈ 6×) |

### 4.4 What these tables leave out

- **GPU enrichment is the next critical path.** VLM + Whisper for 4.4 h of footage is estimated at 4.1–5.2 h on this Mac (audit §9), and hero selection cannot start until it has run. "Time to hero masters on disk" in hero mode is therefore ≈ index + 4–5 h GPU + pull, not the 0.5 h in the table. The same pass is also outside the 4.9 min/GB baseline, so the ingest comparison is like for like.
- **No measurement exists** for: multi-stream Drive throughput, ranged-read latency, LRV index speed, two-worker scaling on one decode engine, per-worker RAM, parallel chunk rendering, or sustained thermal behaviour over hours.

---

## 5. Step-by-step implementation plan for Claude Haiku (`--model haiku`)

### 5.1 Rules for every work package

1. Touch only the files listed for your package. The lists are disjoint.
2. Do not bump `PIPELINE_VERSION` (`shot_window_index.py:40`). It invalidates every ledger row.
3. Keep `build_index_decode_cmd` and `build_extract_cmd` with their current signatures and output; `tests/test_v090_shot_window_index.py:441-460` asserts them.
4. Do not add `import`/`from` lines for `google`, `genai`, `openai`, `anthropic`, `requests`, `httpx` or `urllib.request` to `rolling_batch_crawler.py` or `shot_window_index.py` (`tests/…:787-790`).
5. Do not change `DiskGuard.safe_purge` or `_scratch_check`. Additions only.
6. Every new or edited FFmpeg invocation carries `-nostdin` and is launched with `stdin=subprocess.DEVNULL`.
7. No `drawtext`, `subtitles` or `ass` filters anywhere, including tests and benchmarks.
8. New behaviour is off by default wherever an existing test would otherwise change: `CrawlerConfig.fanout=False`, `ingest_workers=1`, `render_chunks=1` unless a profile is passed in.
9. Done means `uv run pytest -q` is green, including every pre-existing test, plus the package's own acceptance command.

### 5.2 Work packages

Order: **WP0 → (WP1, WP2, WP3 in parallel) → WP4 → (WP5, WP6, WP7 in parallel) → WP8.**

| WP | Goal | Files owned (create = +, edit = ~) |
|---|---|---|
| WP0 | Stage timers + benchmark harness, before any optimisation | ~`m03_intel/rolling_batch_crawler.py` (timers only), +`core/bench_ingest.py`, +`tests/test_v10_bench_and_timers.py` |
| WP1 | Hardware profile | +`core/hardware_profile.py`, +`configs/hardware_profiles.yaml`, +`tests/test_hardware_profile.py` |
| WP2 | Fan-out builder and planner, `-nostdin` fix | ~`m01_reframe/reframe.py`, +`tests/test_v10_fanout.py` |
| WP3 | Prefetch queue, downloaders, `DiskGuard` additions | +`m03_intel/prefetch.py`, ~`m03_intel/shot_window_index.py` (section 8 additions + `enqueue_gpu_tasks`), +`tests/test_v10_prefetch.py` |
| WP4 | Crawler integration: fan-out, worker pool, profile, md5 priming | ~`m03_intel/rolling_batch_crawler.py`, +`tests/test_v10_crawler_pool.py` |
| WP5 | Parallel render chunks | ~`m06_render/render.py`, +`tests/test_v10_render_chunks.py` |
| WP6 | Proxy-first index + hero pull + orchestrator | +`m03_intel/hero_pull.py`, +`m03_intel/ingest_orchestrator.py`, +`tests/test_v10_hero_pull.py` |
| WP7 | GPU queue consumer | +`m03_intel/gpu_queue_worker.py`, +`tests/test_v10_gpu_queue_worker.py` |
| WP8 | CLI wiring, docs, benchmark run | ~`cli.py`, ~`docs/HANDOFF.md`, ~`README.md` |

`rolling_batch_crawler.py` is owned by WP0 and then by WP4; they never run at the same time.

#### WP0 — timers and benchmark (do this first)

In `_process` / `_process_inner`, wrap each stage with `time.perf_counter()` and add to the `clip_verified` row:

```python
"bytes": int, "n_ffmpeg_launches": int, "download_s": float | None,   # download_s from ClipSource, None for local
"timings_s": {"md5": f, "probe": f, "imu": f, "index_decode": f, "score": f,
              "extract": f, "verify": f, "persist": f, "enqueue": f, "purge": f, "total": f}
```

Add `download_s: Optional[float] = None` to `ClipSource`. No behaviour change. Existing rows without these keys must still read.

`core/bench_ingest.py` (`python -m vidx.core.bench_ingest`):

| Flag | Behaviour |
|---|---|
| `--clip PATH --seconds N` | Benchmark on a local master, read in place, never purged. With `--seconds`, first cut a stream-copy excerpt into the bench dir. |
| `--synthetic` | Build a dual-video-stream test clip with `testsrc2` (same recipe as the existing synthetic end-to-end test at `tests/…:826`) so the harness runs on any machine. |
| `--variants legacy,fanout,fanout+pool` | Run each variant into its own project dir and report per-stage seconds, seconds per footage-second, launches, output GB, peak child RSS (`resource.getrusage(RUSAGE_CHILDREN)`). |
| `--min-speedup X` | Exit 1 if `fanout` is not at least X× faster than `legacy` on `extract + verify`. |
| parity check (always) | Same window count; same `extract.yaws` per window; every (window, yaw) covered by an output; durations within one frame; mean absolute pixel difference ≤ 3/255 on three sampled frames per output pair (OpenCV). |
| `--download-probe FILE_ID --streams 1,4,8 --probe-seconds 60` | Download the same Drive file with each stream count for 60 s, report MB/s, delete the partial. |
| `--ledger PATH --report` | Print min/GB and the stage breakdown from `timings_s` for every verified row. |

Tests: timer keys present and summing to `total` within tolerance (fake runner); old ledger rows still parse; `--synthetic --variants legacy` runs end to end when `ffmpeg` is on PATH (skip otherwise).

#### WP1 — `core/hardware_profile.py`

```python
TIERS: tuple[str, ...] = ("eco", "balanced", "pro_m4", "workstation_max")
class HardwareProfileError(ValueError): ...

@dataclass(frozen=True)
class HardwareProbe:
    os: str; arch: str; cpu_brand: str
    apple_chip: Optional[str]; apple_variant: Optional[str]
    logical_cores: int; physical_cores: int; perf_cores: int
    ram_gb: float
    gpu_vendor: str; gpu_name: str; gpu_vram_gb: float
    encode_engines: int; decode_engines: int
    hwaccels: tuple[str, ...]; encoders_ok: tuple[str, ...]
    filters_ok: bool; ffmpeg_version: str
    on_battery: Optional[bool]
    free_gb: Mapping[str, float]
    probe_errors: tuple[str, ...] = ()

@dataclass(frozen=True)
class HardwareProfile:
    tier: str
    hwaccel: Optional[str]
    extract_vcodec: str; extract_vcodec_fallbacks: tuple[str, ...]
    render_vcodecs: tuple[str, ...]
    gpu_backend: str                      # "mlx" | "none"
    ingest_workers: int; ffmpeg_threads: int; score_threads: int
    prefetch_depth: int; max_prefetch_gb: float; min_free_disk_gb: float
    download_parallel_files: int; download_streams: int
    fanout_max_outputs: int; bridge_gap_windows: int; index_decode: str
    vlm_batch_size: int; gpu_overlap: bool; render_chunks: int
    ingest_mode: str                      # "proxy_first" | "full_masters"
    scratch_root: Optional[str]
    source: Mapping[str, str]             # knob -> builtin | yaml:tiers | yaml:machines | yaml:overrides | env | cli | clamp:<why>
    def hw_args(self) -> list[str]: ...                       # [] or ["-hwaccel", name]
    def vcodec_args(self, codec: str, bitrate_k: int) -> list[str]: ...
    def to_json(self) -> str: ...                             # sorted keys, stable

Runner = Callable[[Sequence[str], float], tuple[int, str, str]]   # (cmd, timeout_s) -> (returncode, stdout, stderr)

def probe_hardware(*, run: Runner = default_runner, paths: Mapping[str, Path] | None = None,
                   smoke: bool = True, use_cache: bool = True, system: str | None = None) -> HardwareProbe
def select_tier(probe: HardwareProbe, selection: Mapping[str, Any] | None = None, *, ignore_battery: bool = False) -> str
def load_profiles_yaml(path: Path | None = None) -> dict[str, Any]          # validates; built-in table when missing
def resolve_profile(probe: HardwareProbe, *, yaml_path: Path | None = None,
                    env: Mapping[str, str] | None = None, cli: Mapping[str, Any] | None = None) -> HardwareProfile
def clamp_to_runtime(profile: HardwareProfile, *, free_scratch_gb: float, largest_master_gb: float,
                     ram_gb: float, clamp: bool = True) -> HardwareProfile
def describe(profile: HardwareProfile, probe: HardwareProbe) -> str
```

`select_tier`, `resolve_profile` and `clamp_to_runtime` are pure: no subprocess, no file reads beyond the YAML path. `system` lets tests exercise the Linux and Windows branches on macOS.

**`tests/test_hardware_profile.py`** uses a fake `Runner` keyed by command prefix and never calls a real binary.

| # | Test | Asserts |
|---|---|---|
| 1 | `test_m4_pro_24gb_is_pro_m4_with_two_workers` | brand `Apple M4 Pro`, 8P+4E, 24 GiB, VideoToolbox OK → tier `pro_m4`, `ingest_workers == 2`, `hwaccel == "videotoolbox"`, `extract_vcodec == "hevc_videotoolbox"` |
| 2 | `test_16gb_laptop_is_eco_single_worker` | M2, 4P, 16 GiB → `eco`, 1 worker, `gpu_overlap is False`, `vlm_batch_size == 1` |
| 3 | `test_8gb_laptop_is_eco_and_valid` | 8 GiB → `eco`, 1 worker, every knob ≥ its minimum |
| 4 | `test_air_24gb_four_perf_cores_is_balanced` | M3, 4P, 24 GiB → `balanced`, 1 worker |
| 5 | `test_m4_max_64gb_is_workstation_four_workers` | `Apple M4 Max`, 12P, 64 GiB → `workstation_max`, 4 workers |
| 6 | `test_ultra_128gb_gets_six_workers` | 20P, 128 GiB → 6 workers (cap) |
| 7 | `test_m4_max_36gb_stays_pro_tier` | 10P, 36 GiB → `pro_m4`, 3 workers |
| 8 | `test_linux_nvenc_workstation` | `system="Linux"`, 16 cores, 62.7 GiB, `nvidia-smi` → 24 GB, NVENC smoke OK → `workstation_max`, `hwaccel == "cuda"`, `extract_vcodec == "hevc_nvenc"`, `gpu_backend == "none"` |
| 9 | `test_nvenc_listed_but_smoke_fails_is_excluded` | encoder in `-encoders`, smoke exit 1 → not in `encoders_ok`; falls to `libx264`; tier `eco` |
| 10 | `test_linux_vaapi_laptop` | 8 cores, 15.5 GiB, `hevc_vaapi` smoke OK → `eco`, `hwaccel == "vaapi"` |
| 11 | `test_cpu_only_box_is_eco_with_libx264` | 16 cores, 32 GiB, no hardware encoder → `eco`, `hwaccel is None`, `extract_vcodec == "libx264"` |
| 12 | `test_windows_branch_parses_ram_and_cores` | `system="Windows"` with stubbed memory/cores → sane probe, no exception |
| 13 | `test_missing_v360_filter_raises` | `-filters` lacks `v360` → `HardwareProfileError` mentioning `v360` |
| 14 | `test_probe_never_raises_when_tools_missing` | every command fails or times out → probe returned, `probe_errors` non-empty, resolves to `eco` |
| 15 | `test_apple_brand_parsing` | `Apple M1`, `Apple M2 Pro`, `Apple M3 Max`, `Apple M1 Ultra`, unknown `Apple M9` → chip and variant; engine table values |
| 16 | `test_battery_demotes_one_tier_and_can_be_ignored` | `on_battery=True` turns `pro_m4` into `balanced`; `VIDX_HW_IGNORE_BATTERY=1` restores it; `eco` stays `eco` |
| 17 | `test_precedence_builtin_yaml_machine_overrides_env_cli` | one knob set at every layer → CLI wins; remove layers one by one → next layer wins; `profile.source[knob]` names the winner each time |
| 18 | `test_env_and_cli_can_force_tier` | `VIDX_HW_TIER=eco` on M4 Pro → eco knobs; `cli={"tier": "workstation_max"}` beats the env |
| 19 | `test_invalid_values_rejected` | `ingest_workers=0`, unknown knob, unknown tier, wrong `schema` → `HardwareProfileError` naming the key |
| 20 | `test_missing_yaml_equals_shipped_yaml` | built-in table and `configs/hardware_profiles.yaml` resolve to identical profiles for three probes |
| 21 | `test_runtime_clamp_disk_matches_this_mac` | free 24, floor 10, output reserve 3, largest master 5.3 → `max_prefetch_gb == 11`, workers 2, `prefetch_depth == 0`, `source` shows `clamp:disk` |
| 22 | `test_runtime_clamp_ram_reduces_workers` | 6 workers requested on 24 GiB → reduced, `clamp:ram` |
| 23 | `test_no_clamp_leaves_values_untouched` | `clamp=False` → identical profile |
| 24 | `test_profile_is_deterministic` | same probe twice → equal objects, byte-identical `to_json()` |
| 25 | `test_probe_cache_roundtrip_and_invalidation` | cache hit skips smoke commands; changed ffmpeg mtime forces a re-probe; `free_gb` is always fresh |
| 26 | `test_vcodec_args_substitute_bitrate` | `vcodec_args("hevc_videotoolbox", 6000)` contains `-b:v 6000k` and `-tag:v hvc1` |

Acceptance: `uv run pytest tests/test_hardware_profile.py -q` passes with no network and no real `ffmpeg`.

#### WP2 — fan-out in `reframe.py`

```python
@dataclass(frozen=True)
class FanoutOutput:
    path: Path; yaw: float
    rel_start: float = 0.0; dur: Optional[float] = None       # None = whole group
    pitch: float = 0.0; width: int = 1920; height: int = 1080
    h_fov: float = 82.0; v_fov: Optional[float] = None

@dataclass(frozen=True)
class FanoutGroup:
    t0: float; t1: float; first_idx: int; last_idx: int
    members: tuple[tuple[int, int, int], ...]                 # (yaw, first_idx, last_idx)

def build_fanout_extract_cmd(src, outputs: Sequence[FanoutOutput], *, t0: float, dur: float,
        projection: ProjectionType = ProjectionType.DFISHEYE_DUAL_STREAM,
        ih_fov: float = 193.0, iv_fov: float = 193.0,
        roll_cmd_path: Optional[Path] = None, rorder: Optional[str] = None,
        hw_args: Sequence[str] = ("-hwaccel", "videotoolbox"),
        vcodec_args: Sequence[str] = ("-c:v", "hevc_videotoolbox", "-b:v", "6000k", "-tag:v", "hvc1"),
        has_audio: bool = True, filter_threads: Optional[int] = None) -> list[str]

def plan_fanout_groups(segments: Sequence[tuple[int, int, int, float, float]], *,   # (yaw, first_idx, last_idx, t0, t1)
        max_outputs: int, bridge_gap_windows: int, window_sec: float = 2.0) -> list[FanoutGroup]
```

Also: add `-nostdin` + `stdin=DEVNULL` inside `_run_ffmpeg_hwaccel_fallback`; give it an optional `hw_args` parameter (default unchanged). Leave `run_reframe_pipeline`'s control flow alone in this package.

Tests (`tests/test_v10_fanout.py`), all on command strings:

- four outputs → exactly one `-i`, one `hstack`, `split=4`, four `v360@lvl{k}`, four `-map "[o…]"`, yaw 270 rendered as `-90`;
- a sub-range output has `trim=start=…:duration=…` before its `v360`, and a matching `atrim`; a whole-group output has neither;
- `-nostdin` present; `-ss` before `-i`; `has_audio=False` → no `asplit`, no audio maps;
- `roll_cmd_path` set → one `sendcmd` before `split`; unset → none;
- single-stream projection → `[0:v:0]` and no `hstack`;
- `plan_fanout_groups`: bridging merges a one-window gap when allowed and not when `bridge_gap_windows=0`; disjoint components become separate groups; a component over the cap is cut at a window boundary and the crossing segment is split with no window lost or duplicated; the result is identical on repeated calls;
- replay of the real clip-201 segment list (fixture copied from the ledger): every original (window, yaw) is covered, and the group count is ≤ 10 with `max_outputs=6, bridge_gap_windows=1`;
- all five existing reframe FFmpeg call sites now include `-nostdin` (patch `subprocess.run`, capture commands).

#### WP3 — `prefetch.py` and `DiskGuard` additions

```python
@dataclass(frozen=True)
class RemoteItem: name: str; file_id: str; size_bytes: int; md5: str

class Downloader(Protocol):
    def list_folder(self, folder_id: str) -> list[RemoteItem]: ...
    def download(self, item: RemoteItem, dest: Path, *, streams: int) -> None: ...
    def range_url(self, item: RemoteItem) -> Optional[str]: ...      # None = ranged reads unsupported

class RcloneDownloader(Downloader): ...    # subprocess only
class GdriveDownloader(Downloader): ...    # subprocess only; range_url() -> None

class PrefetchQueue:
    def __init__(self, items: Sequence[RemoteItem], downloader: Downloader, guard: DiskGuard, *,
                 scratch_root: Path, depth: int, parallel_files: int, streams: int,
                 est_out_gb: Callable[[RemoteItem], float], on_event: Callable[[dict], None] = ...) -> None
    def start(self) -> None
    def get(self, timeout: Optional[float] = None) -> Optional[ClipSourceSpec]   # None when exhausted
    def release(self, name: str) -> None                                         # after purge or failure
    def stop(self) -> None

# shot_window_index.py additions
class DiskGuard:
    def __init__(..., volume_path: Path | str | None = None) -> None
    def reserve(self, file_gb: float, est_out_gb: float = 0.0, *, timeout: Optional[float] = None) -> "Reservation"
    def release(self, reservation: "Reservation") -> None
    def prime_md5(self, path: Path | str, md5: str) -> None
    def discard_partial(self, path: Path | str) -> bool
def enqueue_gpu_tasks(db_path, rows: Iterable[Mapping[str, Any]]) -> int       # one connection, one transaction
```

`ClipSourceSpec` is a plain dataclass (`path, name, md5, download_s`) so `prefetch.py` does not import the crawler.

Tests, with a fake downloader that writes N bytes and a fake `usage_fn`:

- total reserved scratch never exceeds `max_prefetch_gb` under four producer threads (assert on a high-water mark);
- the producer blocks at the bound and resumes after `release()`;
- projected free space below the floor → nothing is downloaded and `DiskFloorError` surfaces;
- an oversize file is admitted only when nothing else is reserved and free ≥ `oversize_min_free_gb`;
- md5 mismatch → `.part` removed, failure event emitted, the queue continues;
- `discard_partial` refuses anything that is not `*.part` strictly under scratch, including symlinks and protected roots;
- after `prime_md5`, `safe_purge` does not re-read the file (count `md5_file` calls);
- `volume_path` is what gets passed to `usage_fn`; with `volume_path=None` behaviour is identical to today;
- `enqueue_gpu_tasks` is idempotent and returns the number of new rows;
- every pre-existing `DiskGuard` test still passes unmodified.

#### WP4 — crawler integration

- `CrawlerConfig` gains `profile: Optional[HardwareProfile] = None`, `fanout: bool = False`, `ingest_workers: int = 1`. With a profile, `hwaccel`, `vcodec`, `min_free_gb`, `fanout`, `ingest_workers` and the fan-out caps default from it.
- `_process_inner`: read the IMU once and keep the roll series in memory; when `fanout` is on, replace the per-segment loop with `plan_fanout_groups` → `build_fanout_extract_cmd` → one `_run` per group → `_verify_output` per file. Output names and the window → path mapping are unchanged.
- On an FFmpeg failure with the primary codec, retry the group with each `extract_vcodec_fallbacks` entry, then without hwaccel.
- Use `guard.prime_md5` right after the first md5; use `swi.enqueue_gpu_tasks`.
- `_batch`: `ThreadPoolExecutor(ingest_workers)`; `db_lock`; `vision_lock`; results in input order; a `DiskFloorError` cancels pending clips and re-raises.
- `main()`: add the Section 2.5 flags and `--print-hw-profile`.

Tests (`tests/test_v10_crawler_pool.py`), using the existing `FakeFfmpeg` pattern:

- `fanout=True` produces the same windows, the same `extract.yaws` and the same set of covered (window, yaw) pairs as `fanout=False`, with fewer runner calls;
- `ingest_workers=3` over six clips returns results in input order, writes six `clip_verified` rows and the correct window count in SQLite;
- the IMU roll function is called once per clip in fan-out mode;
- a simulated floor breach in one worker stops the batch and no further FFmpeg launches occur;
- a primary-codec failure falls through to the next codec and the clip still verifies;
- `profile=None` reproduces today's command lines exactly (the existing tests remain the oracle).

#### WP5 — parallel render chunks

- `run_render_pipeline(plan, project_dir, master_audio_path=None, *, profile: Optional[HardwareProfile] = None)`; `render_chunks = profile.render_chunks if profile else 1`.
- Split the chunk loop into prepare / encode / mux as in Section 3.4. `_render_video_slice` takes its caption directory from the caller.
- `video_encoder_attempts(v_bitrate, profile=None)`: with a profile, build the ladder from `profile.render_vcodecs`; `VIDX_VIDEO_CODEC=hevc` keeps selecting the HEVC ladder.

Tests: with a fake `subprocess.run`, `render_chunks=3` yields the same concat list, the same per-chunk filtergraph text and the same combined filter-graph file as `render_chunks=1`; a cue that spans two chunks produces two distinct PNG paths; each VFX digest is rendered once and before any chunk encode starts; one failing chunk raises and names the chunk; `profile=None` is byte-identical to today's commands.

#### WP6 — proxy-first and hero pull

```python
@dataclass(frozen=True)
class HeroSpan: clip_key: str; master_file: str; t0: float; t1: float; yaws: tuple[int, ...]; window_ids: tuple[str, ...]

def index_proxy(crawler: RollingBatchCrawler, clip: ClipSource, proxy_path: Path) -> ClipResult
def plan_hero_spans(picks: Sequence[Mapping[str, Any]], durations: Mapping[str, float], *,
                    pad_sec: float = 2.0, merge_gap_sec: float = 4.0, min_span_sec: float = 4.0) -> list[HeroSpan]
def choose_pull_strategy(span_fraction: float, *, local: bool, ranged: bool, full_threshold: float = 0.35) -> str   # "local" | "ranged" | "full"
def pull_heroes(spans: Sequence[HeroSpan], *, crawler, profile, resolve_source, lock_sha256: str) -> list[dict]
# ingest_orchestrator.py
def run_ingest(project_dir, *, profile, downloader, folder_ids, mode: str, lock_yaml: Path | None = None) -> dict
```

Tests: padding clamps to `[0, duration]`; adjacent picks merge and yaws union; the strategy table (local / ranged / full, including the 35 % threshold); proxy-indexed windows validate against `validate_window`, carry `index_source`, and produce no `clip_verified` row; a later full-master run on the same clip is not skipped; `pull_heroes` is idempotent on a second call (ledger `hero_pulled`); `--full-masters` routes every clip to the full path; a clip with no proxy source falls back to full and logs `proxy_unavailable`.

#### WP7 — GPU queue consumer

`run_gpu_queue(db_path, *, batch_size, kinds, vlm_fn, asr_fn, limit=None) -> dict`. Claims rows by priority, marks them `running`, calls the injected functions, applies results with `apply_vlm_result`, marks `done` or `failed`, and re-exports the clip JSONL at the end. Model loading is behind `vlm_fn` / `asr_fn` so tests need no MLX. When `profile.gpu_backend == "none"` it returns immediately with a warning. Tests: priority order, batch boundaries, crash-resume (`running` rows are reset to `pending` on start), fail-closed on a role outside the vocabulary.

#### WP8 — CLI, docs, verification

- `cli.py`: `vidx hw-profile [--json] [--reprobe]` and `vidx ingest-remote` (wraps `run_ingest`), passing the profile through to reframe and render commands.
- `docs/HANDOFF.md` and `README.md`: the tier table, the override order, and the two commands below.

### 5.3 Benchmark verification commands

Compute path, on a master that is already local (no Drive access needed; never purges):

```bash
uv run python -m vidx.core.bench_ingest \
  --clip "$HOME/Desktop/DCIM/<any local 3840-px .insv>" --seconds 120 \
  --project-dir /tmp/vidx_bench_v10 \
  --variants legacy,fanout,fanout+pool \
  --min-speedup 1.25 \
  --json /tmp/vidx_bench_v10/report.json
```

Pass criteria: the parity check holds; `fanout` is at least 1.25× faster than `legacy` on `extract + verify`; `n_ffmpeg_launches` drops by at least 5×; peak RSS per worker is written to the report so `worker_ram_gb` can be corrected.

Network path, after Drive re-authentication (decides which column of Section 4.2 applies):

```bash
uv run python -m vidx.core.bench_ingest --download-probe <drive_file_id> --streams 1,4,8 --probe-seconds 60
```

End-to-end, after the next real remote batch:

```bash
uv run python -m vidx.core.bench_ingest \
  --ledger projects/full_bike_trip_film/03_intel/crawler_v2_ledger.jsonl --report
```

This prints min/GB per clip next to the 4.93 baseline and the measured stage split, replacing the inference in Section 1.1.

Any-machine smoke test (CI, Linux, Windows): `uv run python -m vidx.core.bench_ingest --synthetic --variants legacy,fanout`.

---

## 6. Decisions and open items for the user

| ID | Question | Why it matters |
|---|---|---|
| D1 | Do the `.lrv` files for the 104 remote masters still exist (SD card, Insta360 app, another disk)? | If yes, uploading ≈ 8 GB makes Proxy-First work for the whole archive with no new code path. If no, the choice is spike S1 (ranged sparse index) or accepting one full download with proxy backfill. |
| D2 | Re-authenticate `gdrive` / `rclone` with the account that owns the footage folders, and create a private rclone client ID. | Every remote number in this plan is blocked on it (`docs/HANDOFF.md:107-111`). |
| D3 | External scratch SSD, or free ≈ 10 GB on the internal disk? | With 24 GB free, two workers plus look-ahead do not fit above the 10 GB floor. |
| D4 | Should side-yaw roll use `rorder=rpy` (reframe) or the crawler's current default? | The two builders disagree. Unifying them changes the geometry of new `y090`/`y270` extracts relative to the existing ones. Compare one frame from each before choosing. |
| S1 | Spike: ranged sparse index on one 4 GB master. | Unproven; could turn "no proxies" from 13 h into a few hours. |
| S2 | Spike: does the installed `mlx_vlm` support batched generation? | Decides whether `vlm_batch_size` buys anything on the stage that becomes the critical path. |
