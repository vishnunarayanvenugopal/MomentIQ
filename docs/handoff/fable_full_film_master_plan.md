# Five Summits Unplanned — Claude Fable Full-Film Master Plan (`~28 min`)

> [!IMPORTANT]
> **Architect:** Claude Fable (`--model fable --effort high`) · **Workspace Archive:** [fable_full_film_master_plan.md](file:///Users/vishnunarayanvenugopal/Desktop/VidX/projects/full_bike_trip_film/03_intel/fable_full_film_master_plan.md)
> *(Note: `gdrive` OAuth is already authenticated in Antigravity as `<redacted-email>`, so Drive downloads are handled cleanly by the Orchestrator layer while Claude `sonnet`/`haiku` workers run local extraction & indexing.)*

---

## Key Discoveries From Fable's Pre-Plan Audit
- **Poondi Christmas Jeep Dance Leads:** `20251225_187` (foggy village, Santa hats, stalls, holiday community event) + Dec 25 night block `#199–#201` (`20:08–20:24`, where only `16–21%` was previously extracted!) + `#206`.
- **Horse Meadow Already Filmed:** `20251225_184` already shows horses grazing in misty hills — no synthetic cutaway needed!
- **Poondi Waterfall Check:** `72 MP` `.insp` stills `#212/#213` (`Dec 26 14:28`) may cover that walk at `\$0`.
- **Dec 24 (`#140–#168`, `38.9 GB` remote):** Currently has only proxy-level intel — Phase 2's dense all-angle crawl will surface the gaur, elephant-dung hairpins, and forest guards.
- **Kinnakorai Villagers:** `20251223_124` already shows local villagers beside vintage Jeeps (so the Jeep Dance query strictly requires `date = Dec 25–26` + `people >= 3` + `activity = dancing` + music score).

---

## 1. Redefined Disk-Safe 360° All-Angle Meta-Extraction (`10 GB` Free Floor)

```mermaid
flowchart LR
    SRC["87 Local DCIM (In-Place)\n+ 105 Remote Drive (<=5GB Rolling)"] --> DEC["Pass 1: -hwaccel videotoolbox\n[0:v:1][0:v:0]hstack + IMU Gyro Roll\n4 Views (0/90/180/270 deg) @ 0.5fps + FLAC"]
    DEC --> GREEDY["Greedy 1080p HEVC 6Mbps Extract\n(Best 1-2 Angles into 01_flat_streams_v2/)"]
    GREEDY --> PURGE["Verify MD5 + ffprobe\nPurge Scratch Master Only"]
    PURGE --> GPU["Decoupled GPU Queue\nQwen3-VL-4B (Closed-Vocab JSON)\n+ Whisper-large-v3-turbo Words"]
    GPU --> DB["Shot-Window SQLite Index\n(Query-Driven .lock.yaml Compiler)"]
```

- **Hard Disk Safety:** `10 GB` free floor checked before every download and every FFmpeg launch + 30s watchdog; `5 GB` rolling scratch cap (single `7.09 GB` master runs alone); writes to **`01_flat_streams_v2/`** so `v0.8.3` is never broken.
- **Content-Relative Semantic Roles:** Never named by fixed yaw — assigned per window & direction from visual content: `road_ahead`, `rider_selfie`, `companion_group`, `jeep_dance_party`, `wildlife`, `landscape_vista`, `camp_night`, `village_people`, `checkpost_officials`, `interior`, `unusable`.
- **Query-Driven Declarative Compiler:** Beats declare `query: {role, date, people_min, min_clarity, prefer}` instead of hardcoded filenames, resolving to a reproducible `.lock.yaml` + per-chapter contact sheet.

---

## 2. Zero-Overage Google Free Credits & Local Hybrid (`\$0.00` Extra Billing)
- **100% Local on M4 Pro MLX (`\$0`):** `Qwen3-TTS 1.7B` (`1.10x` Vishnu voice + field refs), `Qwen3-VL-4B`, `whisper-large-v3-turbo`, `VideoToolbox` decode/encode, Color Grading 3.1, 2.5D VFX, all 3 fail-closed gates. Keep `GEMINI_API_KEY` unset and `selector_backend: heuristic` so zero paid API calls ever fire.
- **Google Flow (Veo) Free Web Credits Only (Max 12 generations total = up to 4 shots × 4–5s, objects/landscapes only, no identifiable real faces, clearly badged `MEMORY RECONSTRUCTION`):**
  - Generate: Bengaluru axe pack (from plate), Police-desk flash (objects only).
  - Hold until Phase 2 crawl: Poondi waterfall walk (check `#212/#213` 72 MP `.insp` first).
  - Skip: Horse meadow (`#184` already has real horses!).
  - Fallback if credits run out: local `\$0` `render_living_memory_cutaway_mp4`.

---

## 3. Full-Length Modern-Edited 6-Chapter Architecture (`~28 Minutes`)

| Part | Target Runtime | Core Story Beats | Anchor Clips |
|---|---:|---|---|
| **Cold Open** | `1:10` | 12:15 AM stranger grabs camera, police flash, Bandipur elephant, Chechi tease, Poondi Bali terraces, `FIVE SUMMITS` 2.5D title | `#209`, `#042`, `#084`, `#182` |
| **Ch.1 Overpacked Into Wayanad** | `4:20` | Axe pack, Bandipur tusker silence, 7-hr exhaustion, 2-hr hunt, Chechi lunch, 5 PM temple caretaker, locked-house panic sprint, 5:45 PM resort stall | `#019–#058` |
| **Ch.2 Rs. 500 & Sea of Stars** | `4:30` | Compound offer, valley starlight, campfire, midnight nylon-tent wind terror, 6:45 AM sunrise, guilt Maggi, the Permanent Rule, Chechi's tears | `#056–#084`, `#071` |
| **Ch.3 Ooty Burnout & The Village That Said No** | `4:00` | `12°C` ride-ride-ride burnout, Kinnakorai route, private village gate refusal, tea with innocent villagers, 5:30 PM forest escape, night checkpost, Ooty town | `#085–#139`, `#124`, `#129` |
| **Ch.4 Elephant-Dung Hairpins** | `4:30` | Remote forest loop, elephant, black gaur blast-past, fresh steaming elephant-dung hairpins, amused forest guards' spark, crowded Kodaikanal | Dec 24 `#140–#168` (surfaced in Phase 2) |
| **Ch.5 Poondi: Tearing Up the Map** | `6:00` | Bali-like terraces, striking through Athirappilly/Kochi/Alappuzha/Varkala on topo map, **Poondi Christmas village & Jeep dance**, mountaintop tent (Rule payoff!), campfire, 12:15 AM drama *(stranger's face blurred, focus on camera panic + safety outcome + brief helpline card)* | `#181–#182`, `#187`, `#188–#209` |
| **Ch.6 Gratitude** | `3:30` | Sunrise, Poondi's mystical forest magic *(YouTube-safe)*, laughing/crying & ego dissolution, waterfall, horse meadow (`#184`), forest flowers, remote villages, ride back to Bengaluru | `#184`, `#210–#220` |

**Modern Editing Grammar Enforced Across All 6 Chapters:**
- Pattern interrupt every `60–90s` (topo map, 2.5D title, live dialogue, `breath_silence_cut`, memory flash, or eased `>=6s` 360° virtual-camera pan — max 2 pans/chapter).
- No more than 3 narrated beats in a row without `>= 2s` of live sound; J/L-cuts (`0.3–0.5s`) into dialogue.
- 7 distinct music movements (Chechi's theme returns only for the forest guards' spark & finale); pacing-tier shot lengths (`2.6–3.4s` montage, `~4.5s` cruise, `6–7.5s` linger).

---

## 4. 4-Phase Execution Roadmap (Lightweight Claude `sonnet`/`haiku` Workers)

| Phase | Scope & Worker Tier | Estimated Wall Time | Go / No-Go Checkpoint |
|---|---|---|---|
| **Phase 1: Commit, Lens Fix & Crawler** | Commit `v0.8.3` (`haiku`); apply `reframe.py` `[0:v:1][0:v:0]hstack` + `-hwaccel videotoolbox` + `sendcmd` IMU gyro roll decoder + 1080p (`sonnet`); build 4-direction Shot-Window SQLite crawler (`sonnet`); run Mode 1 on 38 local clips | `~2.5–3 hrs` machine | `pytest` green; `101/101` NCC test; visual check on `#036/#089/#065`; crawler finds `>=10/12` known moments; free SSD unchanged |
| **Phase 2: Rolling 200 GB Extraction & Index** | Orchestrator streams Drive batches (`Dec 25–27` first -> `Dec 24` -> `Dec 23` -> local `Dec 21–22`) with `10 GB` free floor (`haiku` ledger monitor, `sonnet` error handler) | `~6–10 hrs` (ideal overnight `/goal` run) | After Batch 1 (`~2 hrs`): confirm **Poondi Christmas Jeep Dance** contact sheet! Auto-abort if free SSD `< 10 GB` |
| **Phase 3: Story Bible, Query YAML & Flow Shots** | Add Ch.3–5 to story bible; resolve query-driven YAML per chapter into `.lock.yaml` + contact sheets (`sonnet`); draft full narration (`sonnet`); optional free Google Flow web cutaways | `~2–3 hrs` machine | You approve the full script & per-chapter contact sheets before TTS/render |
| **Phase 4: Full-Length Audio, Render & 3-Gate Sign-Off** | Synthesize `~125` lines (`1.10x` Vishnu voice), per-chapter chunked VideoToolbox render, stream-copy concat, `-14.0 LUFS` master, all 3 fail-closed gates + Fable final sign-off | `~6–9 hrs` | All 3 gates pass with zero waivers + final Fable audit |
