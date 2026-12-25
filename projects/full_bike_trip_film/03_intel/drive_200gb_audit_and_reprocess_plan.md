# Drive 200 GB Reconciliation Audit & Full-Library Reprocessing Plan

*Agent F · 2026-12-25 · audit only (no Drive writes, DCIM read-only, no `src/` edits) · machine-readable twin: `drive_200gb_audit_and_reprocess_plan.json`*

## 1. Executive summary

- **Library:** Dec 21–27 trip = **198 clips**: 191 dual-lens `.insv` masters (**171.387 GB**, ≈3.78–4.44 h of footage), 2 single-lens `.mp4`, 5 `.insp` stills. Whole Drive `insta360/` = **200.663 GB / 353 files** (Originals 179.98 GB, Camera-DCIM 5.29 GB, root stitched exports 15.39 GB).
- **Camera-DCIM upload is now complete by count and bytes:** 74 / 74 files, 5.286 GB (Dec 9: 26 files, 2.43 GB). **48 new files, 2.851 GB** — of which 41 are trip files absent from `full_trip_catalog.json` (6 `.insv`, 34 `.lrv`, 1 `.mp4`). Masters now exist for **#018, #048, #049, #067**, which the catalog only knew as LRV; **#080, #072, #111 are missing from the catalog entirely**.
- **Lens-order hypothesis: CONFIRMED, 101 / 101.** `yaw=0` on `.lrv` is `yaw=180` on `.insv` with `hstack([0:v:0][0:v:1])`. LRV left half = INSV stream 1; right half = stream 0. Swapping to `[0:v:1][0:v:0]` reproduces LRV yaw 0 (NCC 0.96–0.99).
- **Coverage gaps (trip clips):** 9 with LRV-tagged streams (7 have a 5.7K+ master: **1.87 GB**), 3 with zero streams, 4 single-angle, 8 flowstate-only at 720p, 24 with no stream ≥ 1080p, 20 under 25 % time coverage, 58 whose story intel was computed on LRV proxies.
- **Disk:** the Data volume is **93 % full, 30 GiB (≈32 GB) free**. All 171 GB of masters = 5.3× free space. A rolling batch pipeline is mandatory; so is freeing space for Mode 2.
- **Runtime (M4 Pro, measured):** Mode 1 ≈ **41 min (32–54)**, or 22–44 min without hero pans. Mode 2 ≈ **4.5–5.7 h overlapped, 7–8 h serial** (budget 8 h overnight). The GPU (VLM + Whisper), not extraction, is the critical path.
- **Free speed-up found:** no ffmpeg call in `src/vidx` uses `-hwaccel videotoolbox`; measured **3.0–3.7× faster** with it (24.8 s → 6.7–8.4 s per 30 s clip).

**Needs you:** (1) `gdrive auth login` (CLI says *Not logged in*; I could not make any live Drive call). (2) Free ≥ 20 GB or give an external SSD for Mode 2. (3) Decide on Dec 28 photos (#218–#220), #111, and the 25 fps block (§10).

## 2. What I could and could not verify

- LIVE DUMP IS PARTIAL: Originals and Camera01 listings are single 20-row pages and the tree text stops inside Originals at #054. Originals #055..#220 are reconciled against the Dec 9 snapshot only. Evidence of no change: Originals folder mtime 2026-12-06T08:12:28Z identical in both listings; all 20+20 paged rows match the snapshot name+size. This is not proof.
- Sizes of the 48 files new in Camera-DCIM are in no Drive listing; they come from same-named local DCIM files (all 48 names match). Result: Camera-DCIM = 74 files / 5.286 GB = the 74 / 5.29 GB target, but that match is partly circular and needs a Drive-side size/md5 check.
- gdrive CLI says "Not logged in"; OAuth is impossible in this non-interactive session, so NO live Drive call was made. Drive ids of the new Camera-DCIM files are unknown (tree is names only).
- No listing carries md5Checksum, so local-vs-Drive identity is name+size only (168 local files matched to Dec 9 snapshot sizes, 0 mismatches; the 48 new Camera-DCIM files cannot be compared because their sizes come from the local copy).
- Per-stream provenance (LRV vs INSV) is not recorded anywhere: flat_manifest parent_assets point at the already-flat output mp4s (labelled dfisheye_dual_stream 2880x2880, has_imu_telemetry=false). LRV classification therefore uses three tiers: filename tag _lrv_ (definite), dossier source_kind (analysis input), catalog mode.
- Runtime numbers are extrapolated from 5-52 s micro-benchmarks on this M4 Pro (24 GB). Drive download throughput was not measurable; it is a sensitivity parameter.
- `search_insta360.json` does not exist in the dump.
- Clip numbers are not unique: `#112`, `#116–#118` also occur on 2026-01-24, so every join keys on (date, seq).

## 3. Drive inventory and diff vs Dec 9

| Folder | Ext | Files | GB |
|---|---|---|---|
| Camera-DCIM | insv | 7 | 0.354 |
| Camera-DCIM | jpg | 1 | 0.002 |
| Camera-DCIM | list | 2 | 0.0 |
| Camera-DCIM | lrv | 60 | 4.704 |
| Camera-DCIM | mp4 | 4 | 0.226 |
| Originals | bin | 1 | 0.021 |
| Originals | insp | 5 | 0.111 |
| Originals | insv | 198 | 174.585 |
| Originals | jpg | 3 | 0.012 |
| Originals | lrv | 47 | 3.409 |
| Originals | mp4 | 1 | 1.845 |
| insta360_root | (none; gdrive "vid" doc) | 1 | 0.078 |
| insta360_root | mp4 | 23 | 15.317 |


Totals: Originals **255 files / 179.983 GB**, Camera-DCIM **74 / 5.286 GB**, root **24 / 15.394 GB**. `Originals/zz_upload_test.bin` (0.021 GB) is a test artefact. 199 `*-Original/` subfolders; `#071` holds only a single-lens mp4.

**Dec 9 → today (Camera-DCIM):**

|  | Dec 9 snapshot | Live Dec 25 | Δ |
|---|---|---|---|
| files | 26 | 74 | +48 |
| GB | 2.43 | 5.286 | +2.851 |
| `.insv` | 0 | 7 | +7 |
| `.lrv` | 23 | 60 | +37 |
| `.mp4` | 0 | 4 | +4 |
| removed |  |  | 0 |


**New masters (trip):** `VID_20251221_065607_00_018.insv` (82.0 MB, 3840² per lens), `…123206_00_048` (17.0), `…123526_00_049` (19.3), `…201323_00_067` (83.5), `…20251222_111113_00_080` (135.7), `…20251223_012528_00_111` (**0 bytes**). Dec 16: `VID_20251216_233927_00_017.insv` (16.2 MB, excluded). New mp4: `VID_20251222_072033_10_072.mp4` (28.4 MB, trip) and Jan 24 `#116–#118` (excluded).

`#111` is 0 bytes on the local card copy too, so its Drive size is unknown rather than proven zero. The Dec 23 01:25 timestamp suggests an aborted recording.

<details><summary>All 48 new files</summary>

| File | MB | Cluster | Clip in catalog* |
|---|---|---|---|
| LRV_20251221_195639_01_060.lrv | 23.5 | trip | True |
| LRV_20251221_195759_01_063.lrv | 101.1 | trip | True |
| LRV_20251221_200404_01_066.lrv | 62.3 | trip | True |
| LRV_20251222_064721_01_069.lrv | 58.1 | trip | True |
| LRV_20251222_064827_01_070.lrv | 20.4 | trip | True |
| LRV_20251222_065702_11_071.lrv | 167.1 | trip | True |
| LRV_20251222_072033_11_072.lrv | 7.7 | trip | False |
| LRV_20251222_072243_01_073.lrv | 252.6 | trip | True |
| LRV_20251222_073310_01_075.lrv | 21.2 | trip | True |
| LRV_20251222_075540_01_078.lrv | 19.8 | trip | True |
| LRV_20251222_111113_01_080.lrv | 28.5 | trip | False |
| LRV_20251222_115340_01_082.lrv | 49.2 | trip | True |
| LRV_20251222_141605_01_087.lrv | 66.2 | trip | True |
| LRV_20251222_142259_01_088.lrv | 19.8 | trip | True |
| LRV_20251222_142308_01_089.lrv | 70.7 | trip | True |
| LRV_20251222_145637_01_090.lrv | 107.7 | trip | True |
| LRV_20251222_145825_01_091.lrv | 25.9 | trip | True |
| LRV_20251222_145855_01_092.lrv | 39.5 | trip | True |
| LRV_20251222_145958_01_093.lrv | 95.1 | trip | True |
| LRV_20251222_150246_01_094.lrv | 81.2 | trip | True |
| LRV_20251222_151056_01_095.lrv | 66.0 | trip | True |
| LRV_20251222_151606_01_096.lrv | 160.1 | trip | True |
| LRV_20251222_152713_01_097.lrv | 47.9 | trip | True |
| LRV_20251222_153152_01_098.lrv | 55.8 | trip | True |
| LRV_20251222_153238_01_099.lrv | 39.0 | trip | True |
| LRV_20251222_160204_01_100.lrv | 127.8 | trip | True |
| LRV_20251222_160955_01_101.lrv | 89.1 | trip | True |
| LRV_20251222_161332_01_102.lrv | 83.8 | trip | True |
| LRV_20251222_161636_01_103.lrv | 62.1 | trip | True |
| LRV_20251222_163644_01_104.lrv | 39.8 | trip | True |
| LRV_20251222_164247_01_105.lrv | 46.8 | trip | True |
| LRV_20251222_165211_01_109.lrv | 29.8 | trip | True |
| LRV_20251222_165245_01_110.lrv | 80.4 | trip | True |
| LRV_20251223_012528_01_111.lrv | 0.0 | trip | False |
| LRV_20260124_225217_01_116.lrv | 9.3 | post_trip_jan24_EXCLUDED | False |
| LRV_20260124_225236_01_117.lrv | 8.2 | post_trip_jan24_EXCLUDED | False |
| LRV_20260124_225347_01_118.lrv | 8.0 | post_trip_jan24_EXCLUDED | False |
| VID_20251216_233927_00_017.insv | 16.2 | christmas_dec16_EXCLUDED | False |
| VID_20251221_065607_00_018.insv | 82.0 | trip | True |
| VID_20251221_123206_00_048.insv | 17.0 | trip | True |
| VID_20251221_123526_00_049.insv | 19.3 | trip | True |
| VID_20251221_201323_00_067.insv | 83.5 | trip | True |
| VID_20251222_072033_10_072.mp4 | 28.4 | trip | False |
| VID_20251222_111113_00_080.insv | 135.7 | trip | False |
| VID_20251223_012528_00_111.insv | 0.0 | trip | False |
| VID_20260124_225217_00_116.mp4 | 86.9 | post_trip_jan24_EXCLUDED | False |
| VID_20260124_225236_00_117.mp4 | 67.5 | post_trip_jan24_EXCLUDED | False |
| VID_20260124_225347_00_118.mp4 | 42.8 | post_trip_jan24_EXCLUDED | False |

\*The clip is known to the catalog, but none of these 48 files is named in it.

</details>

Originals: no change detected (folder mtime identical, 40 paged rows identical), but the dump only names Originals through #054; #055–#220 rest on the Dec 9 snapshot.

**Local DCIM vs Drive:** 168 local files matched against Dec 9 snapshot sizes, 168 equal, 0 mismatches (name+size only, no md5; the 48 new files can't be compared independently). Local covers Dec 16/21/22 only: **87 trip masters (62.31 GB) local, 105 items (110.95 GB) Drive-only** (Dec 23–27 plus part of Dec 21–22).

## 4. Date and chapter segmentation

**Excluded — Dec 16, 2025 (Christmas):** clips `#004–#017`, 28 files (14 `.insv` + 14 `.lrv`, 4.137 GB). Matches the catalog's `excluded_christmas_files = 28`; zero leakage into streams, catalog, or dossier.

```
VID_20251216_214902_00_004.insv
LRV_20251216_214902_01_004.lrv
VID_20251216_214932_00_005.insv
LRV_20251216_214932_01_005.lrv
VID_20251216_215024_00_006.insv
LRV_20251216_215024_01_006.lrv
VID_20251216_215243_00_007.insv
LRV_20251216_215243_01_007.lrv
VID_20251216_215324_00_008.insv
LRV_20251216_215324_01_008.lrv
VID_20251216_215405_00_009.insv
LRV_20251216_215405_01_009.lrv
VID_20251216_215441_00_010.insv
LRV_20251216_215441_01_010.lrv
VID_20251216_220435_00_011.insv
LRV_20251216_220435_01_011.lrv
VID_20251216_220704_00_012.insv
LRV_20251216_220704_01_012.lrv
VID_20251216_222429_00_013.insv
LRV_20251216_222429_01_013.lrv
VID_20251216_222520_00_014.insv
LRV_20251216_222520_01_014.lrv
VID_20251216_223057_00_015.insv
LRV_20251216_223057_01_015.lrv
VID_20251216_223232_00_016.insv
LRV_20251216_223232_01_016.lrv
VID_20251216_233927_00_017.insv
LRV_20251216_233927_01_017.lrv
```

**Excluded — Jan 24, 2026:** `#112` (jpg), `#116–#118` (single-lens 4K mp4 + LRV), 7 files, 0.225 GB, zero leakage.

```
IMG_20260124_225014_00_112.jpg
LRV_20260124_225217_01_116.lrv
VID_20260124_225217_00_116.mp4
LRV_20260124_225236_01_117.lrv
VID_20260124_225236_00_117.mp4
LRV_20260124_225347_01_118.lrv
VID_20260124_225347_00_118.mp4
```

**Included — trip, per day** (GB = `.insv` masters; LRV/exports listed separately):

| Date | Clip # | Clips | `.insv` | insv GB | LRV GB | Export GB | Hours* | Have streams |
|---|---|---|---|---|---|---|---|---|
| 2025-12-21 | #018–#068 | 51 | 50 | 37.39 | 4.42 | 12.11 | 0.99 | 49/51 |
| 2025-12-22 | #069–#110 | 41 | 39 | 24.97 | 3.09 | 3.21 | 0.7 | 41/41 |
| 2025-12-23 | #111–#139 | 29 | 29 | 22.46 | 0.0 | 0.0 | 0.59 | 28/29 |
| 2025-12-24 | #140–#168 | 29 | 29 | 38.88 | 0.0 | 0.0 | 0.61 | 29/29 |
| 2025-12-25 | #169–#208 | 39 | 37 | 32.96 | 0.0 | 0.0 | 0.72 | 39/39 |
| 2025-12-26 | #209–#216 | 8 | 6 | 13.8 | 0.0 | 0.0 | 0.25 | 8/8 |
| 2025-12-27 | #217–#217 | 1 | 1 | 0.93 | 0.0 | 0.0 | 0.01 | 1/1 |
| **Total** |  | 198 | 191 | 171.39 | 7.51 | 15.32 | 3.87 |  |

\*Hours: ffprobe where local, dossier otherwise; the bytes-based total is 4.44 h (dossier undercounts remote clips).

**Per chapter** (odyssey structure; the seven places collapse to five chapters):

| Chapter | Clips | `.insv` | insv GB | Hours |
|---|---|---|---|---|
| CH1 Bengaluru→Bandipur→Wayanad (+Chechi/Wayanad morning) | 67 | 64 | 51.07 | 1.37 |
| CH2 Ooty & Nilgiris | 25 | 25 | 11.3 | 0.32 |
| CH3 Kinnakorai ridge | 29 | 29 | 22.46 | 0.59 |
| CH4 Kodaikanal pines & camp | 68 | 66 | 71.83 | 1.33 |
| CH5 Poondi highlands | 9 | 7 | 14.73 | 0.27 |


Derived from clip refs in full_trip_odyssey.py beats: CH1 = Dec 21 + Dec 22 #069-#084 (Bengaluru→Bandipur→Wayanad, Chechi morning); CH2 = Dec 22 #085-#110 (Ooty & Nilgiris); CH3 = Dec 23 (Kinnakorai); CH4 = Dec 24-25 (Kodaikanal + camp); CH5 = Dec 26-27 (Poondi). The odyssey also cites Dec 25 #184/#185 under CH5, so the CH4/CH5 boundary on Dec 25 is soft. The seven named places collapse into five odyssey chapters.

**Dec 28 (outside the stated window):** `IMG_20251228_093756_00_218.jpg`, `…093810_00_219.jpg`, `…093823_00_220.jpg` (3.8–4.1 MB each). They are in the catalog and anchor chapter 6, so you need to decide whether they stay. Never-seen clip numbers: #001–#003, **#106 (Dec 22)**, **#186 (Dec 25)**.

## 5. Quality and coverage gaps (trip clips)

Per-stream provenance is not recorded, so I used three tiers. Only the first is a definite LRV-only extraction.

| Gap | Clips | Master GB | Meaning |
|---|---|---|---|
| LRV-tagged streams (`*_lrv_*`) | 9 | 3.74 | definite; 7 have a 5.7K+ `.insv`, 2 are single-lens |
| Zero streams | 3 | 0.04 | #048, #049 (tiny, new), #111 (0 B) |
| Single angle | 4 | 0.39 | only front or only rear |
| Flowstate-only 720p | 8 | 5.52 | 1280×720 streams, apparently from root exports |
| No stream ≥ 1080p | 24 | 9.18 | superset of the row above |
| < 25 % time covered | 20 | 46.77 | front-angle seconds / clip seconds |
| Intel from LRV proxy | 58 | 47.96 | dossier `source_kind` contains lrv; 56 have an `.insv`, all 56 local |


**Q1 — LRV-only streams although a master exists on Drive:**

| Clip | Master | Where | GB | Local | Streams | Roles |
|---|---|---|---|---|---|---|
| 20251221_018 | VID_20251221_065607_00_018.insv | Camera-DCIM | 0.082 | True | 1 | front_pov |
| 20251221_032 | VID_20251221_082221_00_032.insv | Originals | 0.392 | True | 3 | front_pov, rear_selfie |
| 20251221_037 | VID_20251221_101532_00_037.insv | Originals | 0.282 | True | 3 | front_pov, rear_selfie |
| 20251221_040 | VID_20251221_112914_00_040.insv | Originals | 0.38 | True | 3 | front_pov, rear_selfie |
| 20251221_051 | VID_20251221_165212_00_051.insv | Originals | 0.515 | True | 3 | front_pov, rear_selfie |
| 20251221_067 | VID_20251221_201323_00_067.insv | Camera-DCIM | 0.084 | True | 1 | front_pov |
| 20251222_071 | VID_20251222_065702_10_071.mp4 | Originals | 1.845 | False | 4 | busstop_flowstate, chatgpt_flowstate, front_pov, tigers_flowstate |
| 20251222_072 | VID_20251222_072033_10_072.mp4 | Camera-DCIM | 0.028 | False | 1 | front_pov |
| 20251222_080 | VID_20251222_111113_00_080.insv | Camera-DCIM | 0.136 | True | 3 | front_pov, rear_selfie |


**7 clips / 1.871 GB of `.insv`** (#018, #032, #037, #040, #051, #067, #080), plus #071 (mp4 1.845 GB in Originals) and #072 (mp4 in Camera-DCIM). #018, #067, #080 masters arrived after the Dec 9 catalog; #032/#037/#040/#051 had masters all along.

**Q2 — zero or under-extracted:**

- Zero streams: **#048** (17 MB), **#049** (19 MB), **#111** (0 B). Both small ones are new masters, extractable immediately.
- Single angle: **#018** (front only), **#067** (front only), **#060** (`front_right` only), **#061** (`front_pov`+`front_right`, no rear).
- Flowstate-only 720p: **#020, #022, #036, #042, #043, #047, #055, #057** (5.52 GB). All have a stitched export in the Drive root (0.27–1.71 GB each; resolution not probed), which may be the better source.
- Under 25 % front-angle time coverage (20 clips, 46.8 GB). Ten are the 0 % flowstate-only / LRV-single cases listed above; the ten genuinely partial are #045 (12%), #058 (22%), #073 (19%), #122 (20%), #134 (24%), #199 (21%), #200 (21%), #201 (16%), #215 (15%), #216 (25%) (long continuous rides with only short windows extracted).
- The catalog says `processed: true` for all 198 and lists empty `flat_16x9` for 119; it is stale. 195 / 198 clips have at least one stream when the dossier and directory are used.

**Q3 — photos on Drive for Dec 21–27:** 5 `.insp` (111 MB): `IMG_20251221_112838_00_039`, `IMG_20251225_200143_00_194`, `…200157_00_195`, `IMG_20251226_142806_00_212`, `…142841_00_213`. The one local `.insp` probes as **11904×5952** (72 MP, 2:1), so it can be reprojected with `v360 input=e` into real plates instead of the current 1080p ken-burns `vista` renders. #039 has only a `still` stream.

## 6. Root-cause verification

### 6.1 Lens order (Fable's 10-minute test)

**Answer: inverted by 180°.** LRV left half == INSV stream 1 and LRV right half == INSV stream 0 (stream order swapped). hstack([0:v:0][0:v:1]) therefore places the opposite lens in the left half.

| Clip | LRV yaw0 vs INSV `hstack[0:v:0][0:v:1]` yaw0 | …vs INSV yaw180 |
|---|---|---|
| 20251221_100845_00_036 | -0.363 | 0.972 |
| 20251222_142308_00_089 | -0.252 | 0.96 |
| 20251221_200229_00_065 | 0.077 | 0.99 |


101 / 101 local dual-lens pairs show swapped order (Dec 16: 14, Dec 21: 50, Dec 22: 37); median NCC margin 0.76. Four dark/featureless frames (#035, #038, #048, #049) had margins < 0.2 but still point the same way. Visual check on #036 (riding): INSV yaw 0 = helmeted rider, yaw 180 = road ahead, LRV yaw 0 = road ahead.

**Consequences:** (1) reframe.py probes compass windows on LRV (L431-441) then extracts from INSV with the same yaw: every clip that had a local LRV at ingest (up to 87 trip clips have both files locally) is exposed to being cut from the opposite hemisphere to the one that scored best -> front_pov/rear_selfie swapped and clips where the "forest road" is called a selfie. (2) Clips with no local LRV were probed on the INSV itself, so they use the INSV convention; the library therefore mixes two conventions under the same role names. (3) Role names are yaw names, not content, so the swap is not detectable from filenames.

**Fix:** Canonicalise INSV input as [0:v:1][0:v:0]hstack (LRV convention) AND assign roles from content (flow focus-of-expansion, face detection, VLM), never from yaw. Add a per-camera-model calibration unit test (the NCC test above, 101/101).

### 6.2 Streams, frame rates, audio, IMU

| Item | Finding |
|---|---|
| Masters (local, n=101) | 2 × HEVC per file; 2880×2880 per lens (99 files), **3840×3840 for #018 and #070** |
| Frame rate | **25.0 fps: 25 clips (Dec 21 #022–#047)**; 29.97 fps: 76; no 30.00 or 59.94 masters. Existing streams: 801 @ 29.97, 148 @ 25, 61 @ 30.0 |
| LRV | 1664×832 H.264 (two 832² lenses = 8.3 % of master pixels per lens), same fps as master in all pairs; 720p single-lens proxies for #071/#072/#116–#118 |
| Audio | one stereo AAC 48 kHz track on every master except #070 (none) |
| IMU trailer | magic `8db42d69…26bf` on 101/101; IMU record `0x0300` on **100/101** (missing: #070); lens calibration `0x0101` and exposure `0x0400` on all |
| Horizon lock | `estimate_horizon_roll_deg` is defined (`reframe.py:54`) and never called |
| Hardware decode | no `-hwaccel` anywhere in `src/vidx` |
| Manifest | `parent_assets` point at output mp4s mislabelled dfisheye 2880², no IMU: provenance is lost |
| ASR | `asr_local.py` defaults to whisper-small; large-v3-turbo is already cached |


## 7. Disk

`local_disk_df.txt` shows `/` at 13 Gi used, which is the sealed system snapshot. The user volume is `/System/Volumes/Data`: **460 Gi, 403 Gi used, 30 Gi free, 93 %**.

- All Dec 21–27 masters: **171.387 GB = 5.3× free** (175 GB with Christmas). Drive-only masters: **110.9 GB = 3.4×**. It does not fit, before a single intermediate.
- Existing footprint: DCIM 71 GB, `full_bike_trip_film` 22 GB (`01_flat_streams` 16 GB + 142 symlinks into `wayanad_story_film` 9 GB).
- Safe reclaim is small: 58 unreferenced orphan `fs_a_*` streams = **2.38 GB** (16 more, 1.54 GB, are cited by plans/src).
- Mode 2 ledger (GB): 32.2 free − 10 scratch − 9.7 selective HEVC − 0.8 index − 1.7 FLAC = **≈10.0 free at the worst moment**, floor 8. Marginal: free ≥ 20 GB first or use an external SSD.

## 8. Rolling Chapter-Batch Streaming Pipeline ($0)

```mermaid
flowchart TD
  P0["Preflight: gdrive auth, full re-crawl with ids + md5, df guard 8 GB"] --> PL["Plan batches per chapter, raw <= 5 GB, prefetch cap 10 GB"]
  PL --> SRC{"Master local in DCIM?"}
  SRC -- "yes, 87 clips 62 GB" --> RIP["Read in place, 0 scratch"]
  SRC -- "no, 105 items 111 GB" --> DL["gdrive readonly download --out scratch"]
  DL --> MD5["size + md5 vs Drive"]
  MD5 -- "fail" --> DL
  MD5 -- "ok" --> PR
  RIP --> PR["ffprobe + IMU trailer + lens-order test vs LRV"]
  PR --> P1["Pass 1 index: hwaccel decode, hstack 1-0, 4 directions at 0.5 fps, 0.18 s per s"]
  P1 --> VLM["Qwen3-VL-4B tags per 2 s window"]
  P1 --> ASR["whisper-large-v3-turbo word timestamps, VAD gated"]
  VLM --> ROLE["Content roles: road_ahead, rider_selfie, companion_group, landscape_vista, wildlife"]
  ASR --> ROLE
  ROLE --> P2["Pass 2 extract selected windows: h264/hevc_videotoolbox, gyro roll keyframes, hero pans per frame, 48 kHz WAV"]
  P2 --> VER["Verify: duration, frames, freeze/black, A/V drift, role spot-check"]
  VER -- "fail" --> P2
  VER -- "ok" --> PURGE["Purge scratch raw only; keep Drive, 01_flat_streams, 03_intel"]
  PURGE --> NEXT["Next batch (prefetch overlapped)"]
```

Per-batch rules: purge only paths under `$SCRATCH` (never DCIM); resume is idempotent by `(clip, md5, pipeline_version)`; one oversized clip (7.09 GB) runs alone with prefetch off.

**Core command (measured working on this machine):**
```bash
ffmpeg -hwaccel videotoolbox -i VID_….insv -filter_complex \
 "[0:v:1][0:v:0]hstack[i];[i]sendcmd=f=gyro_roll.cmd,v360@lvl=input=dfisheye:ih_fov=193:iv_fov=193:output=flat:h_fov=82:yaw=0:w=1920:h=1080:interp=lanczos" \
 -c:v h264_videotoolbox -b:v 12000k out.mp4    # or hevc_videotoolbox -b:v 6000k
```
FFmpeg 8.1's `v360` has no `eval=frame`; yaw/pitch/roll are runtime-commandable, so keyframes go through `sendcmd`.

**Batch plan:** 30 download batches (≤ 5 GB, chapter-aligned; ids for all but #072's mp4 known from the Dec 9 snapshot) + 2 read-in-place batches (CH1 64 clips 51.06 GB, CH2 23 clips 11.24 GB). Full manifests are in the JSON.

**Why two passes:** full-length 2-angle 1080p of 4.4 h would be 24.3 GB (HEVC 6 Mbps) or 48.3 GB (H.264 12 Mbps). Pass 1 indexes everything cheaply; pass 2 masters only the ≈40 % of windows the index selects.

## 9. Runtime estimates (M4 Pro, 12 cores, 24 GB)

**Measured (5–52 s clips):**

| Operation | Result |
|---|---|
| 1 angle 1080p, software HEVC decode (current code) | 24.8 s per 30 s clip (0.83 s/s) |
| 1 angle, `-hwaccel videotoolbox` | 6.7 / 8.4 s per 30 s (0.22–0.28 s/s) |
| 2 angles / 4 angles (hw decode) | 16.3–25.4 s / 41.6 s per 30 s |
| v360 keyframe cost (5 s clip) | static 2.4 s · every 0.5 s 3.3 s · every 0.1 s 11.4 s · every frame 20.6 s |
| Pass-1 index, 4 directions at 0.5 fps | 9.6 s per 52.5 s (0.183 s/s) |
| whisper-large-v3-turbo, word timestamps | 2.3–3.0× realtime on wind-heavy audio (9.9 s / 30 s; 20.1 s / 46 s) |
| Qwen3-VL-4B-4bit, 1 frame, 60 tokens | 1.5–1.6 s warm, 3.9 s cold |
| HEVC VT 1080p 6 Mbps / H.264 12 Mbps | 9.7 s per 30 s, 0.76 / 1.51 MB per s of output |
| md5 | 713 MB/s (111 GB ≈ 2.6 min) |


### Mode 1 — Targeted Delta Upgrade

**45 clips, 41.57 GB**: 24.91 GB read from local DCIM, **16.66 GB to download (7 clips)**. Scope: 9 LRV-tagged + 2 zero-stream + 4 single-angle + 24 sub-1080p + 16 hero anchors (union).

| Case | Base 2-angle | Hero extra angles | Hero pans (12×12 s) | Verify/md5 | Total |
|---|---|---|---|---|---|
| low | 12.9 | 5.7 | 9.9 | 3.0 | 31.5 |
| mid | 19.3 | 8.6 | 9.9 | 3.0 | 40.8 |
| high | 28.3 | 12.6 | 9.9 | 3.0 | 53.8 |


Download 16.66 GB takes 18.5 / 9.3 / 4.6 min at 15 / 30 / 60 MB/s and overlaps extraction. **Expect 41 min (32–54); 22–44 min without hero pans.** Output ≈ 5.8 GB. Adding VLM + Whisper for these clips adds ≈ 45–70 min of overlappable GPU time.

### Mode 2 — Full clean master re-ingest

**192 masters, 173.26 GB**: 87 local (62.31 GB, read in place), **105 remote (110.95 GB)**. Download 2.05 / 1.03 / 0.51 h at 15 / 30 / 60 MB/s.

| Stage | 3.8 h footage | 4.4 h footage |
|---|---|---|
| Pass-1 index decode (CPU/VT) | 0.69 h | 0.81 h |
| Pass-2 selective 2-angle extraction (40 %) | 1.36 h | 1.6 h |
| Hero pans (≈40 × 12 s) | 0.55 h | 0.55 h |
| **CPU/VT total** | **2.6 h** | **2.96 h** |
| Whisper turbo (VAD-gated → ungated) | 0.5–1.43 h | 0.59–1.68 h |
| Qwen3-VL (adaptive, 8,132 calls) | 2.98 h | 3.5 h |
| **GPU total** | **3.48–4.41 h** | **4.09–5.18 h** |
| **Wall, CPU ‖ GPU overlapped** | 3.8–4.8 h | **4.5–5.7 h** |
| Wall, serial | 6.1–7.0 h | 7.0–8.1 h |


**Budget 8 h overnight.** The literal "2 s window × 2 angles" VLM index would be 6.88 h instead of 3.5 h; the adaptive policy (riding = 65.5 % of windows → 1 angle per 4 s) is what keeps it feasible. Full-length 2-angle masters on an external SSD would add ≈ 4.0 h CPU and 24.3 GB.

**Caveats:** extrapolated from short clips; the footage duration is a range because the dossier undercounts remote clips; download speed is unmeasured; CPU/GPU overlap and thermals under 5 h of sustained load are not tested; the current v06 index has only 909 motion windows (one per ~16 s), so the 2 s index is ≈ 9× denser.

## 10. Decisions and open items

| ID | Type | Issue | Action |
|---|---|---|---|
| B1 | blocker | gdrive not authenticated; Camera-DCIM new-file ids and all md5s unknown | user runs gdrive auth login, then full re-crawl |
| B2 | blocker-for-mode2 | Data volume 93% full (30 GiB free) | free >=20 GB or direct outputs to an external SSD; do not rely on reclaim (only 2.38 GB safe) |
| D1 | decision | Dec 28 photos #218-#220 are outside Dec 21-27 but anchor chapter 6 | include as epilogue or exclude |
| D2 | decision | #111 (Dec 23 01:25) is 0 bytes locally | confirm on Drive; if 0 bytes, drop from catalog |
| D3 | decision | 25 fps block #022-#047 vs 29.97 majority | choose frame-rate conform policy before re-ingest |
| V1 | verify | Originals #055..#220 not re-listed in the live dump | full re-crawl; compare to Dec 9 |
| V2 | verify | Root stitched exports (15.3 GB) resolution unknown; 8 flowstate-only clips appear to be 1280x720 downscales of them | probe export via first-range download; may substitute for INSV on those 8 clips |


**Changes for the code owners (not made by me):**

- reframe.py:165 (_v360_input_prefix): use [0:v:1][0:v:0]hstack for DFISHEYE_DUAL_STREAM INSV (LRV convention) or add +180 yaw offset; add calibration test
- reframe.py:_extract_flat_clip: add -hwaccel videotoolbox before -i (3.0-3.7x faster measured)
- reframe.py:54 estimate_horizon_roll_deg and stabilize.py trailer parser: feed gyro roll into v360 via sendcmd (v360 in ffmpeg 8.1 has no eval=frame; yaw/pitch/roll are runtime-commandable)
- ingest/manifest: record source_kind (insv|lrv|mp4|export) and source path per FlatStream; parent_assets currently point at outputs
- asr_local.py: default model -> mlx-community/whisper-large-v3-turbo (already cached)
- catalog: refresh from Drive; 3 clips missing, 4 LRV-only entries now have masters, flat lists stale on 119 clips

## 11. Reproduce

All tests are read-only on `~/Desktop/DCIM`: `ffprobe -show_entries …` on every `.insv/.lrv/.mp4`; lens test = one frame per file at `t=min(3 s, dur/2)`, normalised cross-correlation of each LRV half against each INSV lens stream, and `v360 … yaw=0/180` renders of both containers; trailer check = repo's `parse_insta360_trailer_directory`; speed tests on `VID_20251222_142308_00_089.insv` (30 s) with outputs in `/tmp`.
