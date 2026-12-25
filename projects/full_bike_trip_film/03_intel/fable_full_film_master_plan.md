# Five Summits Unplanned: master architecture and execution plan

This plan is not saved to disk: this session has read-only tools, and `03_intel/fable_full_film_master_plan.md` exists but is empty. Nothing was run; timings come from the Dec 25 audit's 5–52 s micro-benchmarks unless marked as my estimate. Your brief asks for five sections and lists four, so section 5 is the decisions I need from you.

## What I found that changes the brief

- **Jeep dance:** it is not in any existing index. The best lead is `20251225_187` (foggy village, people in Santa hats, stalls, "holiday-themed community event"). The second is the Dec 25 night block `#199–#201` (20:08–20:24), of which only 16–21% was ever extracted, alongside `#206` (20:41).
- **Horse meadow:** probably filmed. `20251225_184` shows horses grazing in misty hills, so the story bible's "unrecorded" label looks wrong.
- **Poondi waterfall:** not in the index, but `.insp` stills `#212/#213` (Dec 26, 14:28, 72 MP) may cover that walk at $0.
- **Gaur, dung hairpins, forest guards:** zero hits. Dec 24 (`#140–#168`, 38.9 GB, all remote) has only proxy-level intel.
- **Kinnakorai villagers:** `20251223_124` has a local man in a white shawl gesturing beside parked vintage Jeeps. A bare "jeep" query would return this clip, not Poondi.
- **Story bible:** `creator_story_bible_v08.json` has chapters 1, 2 and 6 only; chapters 3–5 are missing.
- **Code state:**
  - `reframe.py:165` still has the wrong lens order.
  - `configs/reframe_presets.yaml:12-13` extracts at 1280×720, and its fisheye FOV is 196 where the audit's tested command used 193.
  - Whisper still defaults to `whisper-small` (`asr_local.py:185`).
  - The compiler hard-fails off a 30.0 fps grid (`v083_declarative_compiler.py:668-670`).

## 1. All-angle meta-extraction pipeline (disk-safe)

**Flow per master, one at a time**

1. **Source.** The 87 local masters are read in place from DCIM. The 105 remote ones are downloaded one by one to `$SCRATCH` with a read-only Drive scope, then checked for size and md5 against Drive.
2. **Index decode (one ffmpeg pass).** `-hwaccel videotoolbox`, `[0:v:1][0:v:0]hstack`, `sendcmd` roll keyframes every 0.5 s, `fps=0.5`, `split=4`, four `v360` views at yaw 0/90/180/270. Frames are 640×360 with `h_fov=100` so adjacent views overlap, plus a 48 kHz FLAC of the audio. Measured cost is 0.18 s per second of footage.
3. **Gyro roll.** Decode trailer record `0x0300` into a gravity vector, low-pass it, and write `gyro_roll.cmd`. Only the trailer directory parser exists today (`stabilize.py:29`), so this decoder is new work. Clip `#070` has no IMU and falls back to `estimate_horizon_roll_deg`.
4. **Greedy 1080p extraction while the master is on scratch.** Keep a window if cheap local signals fire: faces or people, motion peaks, laughter, music score ≥ 0.48, speech, novelty, fire. These reuse `multimodal_enrichment.py`. Output is HEVC 6 Mbps, best one or two directions, into a new `01_flat_streams_v2/`.
5. **Verify, then purge the scratch master.**
6. **GPU queue, decoupled from scratch.** Whisper and Qwen3-VL run later on the saved frames and FLAC, so the GPU never holds a 5 GB master on disk.

**Discovery of hidden gems**

- **Sampling.** Adaptive by default (riding windows get one direction per 4 s). All four directions are tagged on any window with people ≥ 2, music, laughter, a novelty spike or night fire. Dec 25 16:30 to Dec 26 15:00 and all of Dec 24 are always dense.
- **Prompt.** Frame only, closed vocabulary, JSON, fail-closed. The existing free-text summaries hallucinate ("Himalayan"), so no editor description is fed in.
- **Roles.** Assigned per window and direction from content, never from yaw: `road_ahead`, `rider_selfie`, `companion_group`, `jeep_dance_party`, `wildlife`, `landscape_vista`, `camp_night`, plus `village_people`, `checkpost_officials`, `interior`, `unusable`.
- **Jeep dance rule.** A conjunction: people ≥ 3, vehicle is a jeep, activity is dancing or standing on the vehicle, date Dec 25–26, boosted by music score.

**Shot-Window Index schema** (one JSONL per clip, compiled to SQLite; values illustrative)

```jsonc
{
  "window_id": "20251225_199#w0042",      // (date, seq) key: clip numbers alone are not unique
  "clip_key": "20251225_199", "t0": 84.0, "t1": 87.5,   // 2–4 s, snapped to motion/speech-valley changes
  "wall_clock": "2025-12-25T20:10:07+05:30", "chapter_hint": "ch5",
  "master": {"file": "VID_20251225_200843_00_199.insv", "source_kind": "insv", "where": "drive:Originals",
             "md5": "…", "fps": 29.97, "lens_px": 2880, "has_imu": true, "hstack": "1-0"},
  "directions": [                         // always 4: yaw 0, 90, 180, 270 (camera-relative)
    {"yaw": 0, "role": "jeep_dance_party", "role_conf": 0.81,
     "tags": {"subjects": ["people","jeep"], "people_count": 5, "faces": 2, "activity": "dancing",
              "vehicle": "jeep", "animal": null, "setting": "campsite", "time_of_day": "night"},
     "caption": "≤ 20 words, from the frame only",
     "clarity": 0.62, "lap_var": 310.4, "exposure": {"luma": 41.2, "clip_lo": 0.31, "clip_hi": 0.0},
     "roll_deg": -1.4, "frame": "frames/20251225_199/w0042_y000.jpg", "usable": true}],
  "best_yaw": 0,
  "motion": {"speed": 0.08, "turn": 0.02, "pacing_tier": "serene_linger"},
  "audio": {"speech_snr_db": 14.2, "wind_ratio": 0.06, "music_score": 0.61,
            "laughter_peaks": [85.3], "breath_cuts": [86.9]},
  "dialogue": [{"t0": 84.6, "t1": 86.8, "lang": "ml", "text": "…", "text_en": "…", "avg_logprob": -0.31,
                "words": [{"w": "…", "t0": 84.6, "t1": 84.9, "p": 0.93}]}],
  "arousal": {"visual": 0.44, "audio": 0.71, "speech": 0.38, "combined": 0.58},
  "geo": {"place": "Poondi", "lat": null, "lon": null, "elev_m": 2000, "source": "route_inferred",
          "conf": 0.7, "weather": null, "fact_card_id": "poondi_01"},
  "extract": {"status": "kept", "path": "01_flat_streams_v2/…", "yaws": [0, 180]},
  "provenance": {"pipeline": "idx-1.0", "vlm": "Qwen3-VL-4B-Instruct-4bit", "asr": "whisper-large-v3-turbo"}
}
```

- **Geo.** The audit found IMU, lens and exposure records but no GPS, so position is inferred from wall-clock time against a route waypoint table and marked as such.
- **Facts.** History and weather come only from sourced fact cards. The VLM must not invent them, and existing HUD claims such as "Asia's largest wild elephant corridor" need a source.
- **Compiler contract.** A beat declares `query: {role, date, people_min, min_clarity, prefer}` instead of `src:`. The resolver writes a `.lock.yaml` with the chosen clip, yaw and window, plus a contact sheet, so renders are reproducible.

**SSD guardrails**

- **Hard floor: 10 GB free** on `/System/Volumes/Data`. It is checked before every download and every ffmpeg launch, and by a 30 s watchdog that aborts the batch.
- **Admission rule.** Download only if free space minus file size minus estimated outputs stays at or above 10 GB.
- **Scratch cap: 5 GB rolling.** The single 7.09 GB master is the one exception: it runs alone, and only with ≥ 20 GB free.
- **Purge.** Only after the md5 matches, outputs pass ffprobe, the window count matches and the ledger row is fsynced. Only paths that resolve under `$SCRATCH` are deleted, never DCIM or Drive.
- **Worst case (my estimate).** 32.2 free, minus 5 scratch, 9.7 extractions, 0.8 frames and 1.7 FLAC, leaves about 15 GB (about 13 during the big clip).
- **Mode 1** (45 clips, 38 local): run first to prove the lens fix and replace the 720p/25 fps hero shots. Use it again for top-ups and re-render fixes.
- **Mode 2** (all 192): needed for the full film, because Dec 23–27 has no usable index. Run it chapter by chapter after the Phase 1 gate and `gdrive` auth.

## 2. Zero-overage Google credits and local hybrid

**Stays local on the M4 Pro ($0)**

- Qwen3-TTS 1.7B (1.10x voice with the verified field refs).
- Qwen3-VL-4B, whisper-large-v3-turbo, VideoToolbox decode and encode.
- Color Grading 3.1, 2.5D VFX, stabilisation and all gates.

**$0 guardrails**

- Keep `selector_backend: heuristic`; the `gemini_flash` path in `reframe.py:537` would call an API once per clip.
- Leave `GEMINI_API_KEY` unset for every pipeline run (`vlm_selector.py:37` reads it).
- Use Flow only through its web UI, where credits simply run out. Never use an API key on a billing-enabled project.

**Flow (Veo) cutaways**

- I can't see your credit balance, so I budget in generations: at most 4 final shots of 4–5 s, 3 attempts each, 12 generations total, on the cheaper model.
- Use image-to-video from your own frames, objects and landscapes only. No identifiable real people (Chechi, the stranger, villagers).
- Keep the on-screen `MEMORY RECONSTRUCTION` label and tick YouTube's altered-content disclosure at upload.

| Memory | Recommendation |
|---|---|
| Bengaluru axe pack | Generate from the existing plate |
| Police-desk flash | Generate, objects only |
| Poondi waterfall walk | Hold until the crawl and stills `#212/#213` are checked |
| Horse meadow | Don't generate; `#184` likely has it |

**Fallback.** If credits run out, use `render_living_memory_cutaway_mp4` (`memory_cinema.py:81`) on the `.insp` stills or existing plates.

## 3. Storyline and retention architecture (about 28 minutes)

| Part | Length | Content | Known anchors |
|---|---|---|---|
| Cold open | 1:10 | Stranger grabs the camera, police flash, elephant, Chechi tease, Bali terraces, title | `#209`, `#042`, `#182` |
| Ch1 Overpacked into Wayanad | 4:20 | Axe pack, Bandipur tusker, 7 hours riding, 2-hour hunt, Chechi's lunch, temple caretaker, locked-house sprint, resort stall, stuck | `#019–#058` |
| Ch2 Rs. 500 and a sea of stars | 4:30 | Compound offer, valley lights, campfire, wind terror, sunrise, guilt Maggi, the Rule, Chechi's tears | `#056–#084`, `#071` dialogue |
| Ch3 Ooty burnout and the village that said no | 4:00 | 12°C ride-ride-ride, Kinnakorai route, gate refusal, tea with villagers, leave by 5:30, night check-post, Ooty town | `#085–#139`, `#124`, `#129` |
| Ch4 Elephant-dung hairpins | 4:30 | Forest loop, elephant, gaur blast-past, dung hairpins, amused forest guards, Kodaikanal crowds | Dec 24, `#165/#166` crowds; rest to be surfaced |
| Ch5 Poondi: tearing up the map | 6:00 | Bali terraces, cancelled route, Christmas village and Jeep dance, mountaintop tent, campfire, 12:15 AM drama | `#181/#182`, `#187`, `#188–#208`, `#209` |
| Ch6 Gratitude | 3:30 | Sunrise, mystical forest magic, laughed and cried, waterfall, horse meadow, flowers, villages, ride home | `#184`, `#210–#217`, stills |

**Editing grammar, as checkable rules**

- **Causal bridges.** Every chapter ends on the reason the next begins. Example for 3 to 4: one village shut its gate, so the route ahead had no gates at all, only forest.
- **The Rule pays off.** "Unless someone hands you a safe spot" is exactly what happens on the Poondi mountaintop, so Ch5 calls back to Ch2.
- **Motifs.** The axe appears in the cold open, Ch1, Ch2 and Ch6. "The spark in their eyes" runs from Chechi to the villagers to the guards to the finale.
- **Open loops.** Planted in the cold open and closed in order: elephant (Ch1), Chechi (Ch2), Bali village and police station (Ch5).
- **Pattern interrupt every 60–90 s.** Map, title, live dialogue, silence drop, memory flash or pan. No more than three narrated beats in a row without at least 2 s of live sound.
- **360° pans.** At most two per chapter, at least 6 s, eased, on hero moments: the star horizon, the terraces, a Jeep dance orbit, and a whip between the stranger and you at 12:15.
- **J/L-cuts.** 0.3–0.5 s pre-lap into dialogue; laughter tails run under the next line.
- **Silence.** One `breath_silence_cut` per chapter, with music off at the temple, the wind, the gaur and 12:15.
- **Chapter transitions.** A 2.5D depth title plus the animated topo card with the cumulative route. The Ch5 card strikes through Athirappilly, Kochi, Alappuzha and Varkala.
- **Music.** Seven movements with distinct tempo and instrumentation, no cue reused except Chechi's theme, which returns for the forest guards and the finale.
- **Shot length.** By pacing tier: 2.6–3.4 s montage, about 4.5 s cruise, 6–7.5 s linger.

## 4. Phased roadmap

| Phase | Work (worker) | Wall-clock | Go/no-go checkpoint |
|---|---|---|---|
| 1. Commit, fix, crawler | Run tests and commit v0.8.3 (haiku). Gate honesty fixes at `visual_grounding.py:169,181` (haiku). `reframe.py` lens order, hwaccel, sendcmd, 1080p, provenance, NCC test (sonnet). IMU decoder (sonnet, riskiest item). Crawler, schema, SQLite, query API (sonnet). Mode 1 on the 38 local clips. | About 1 day; the Mode 1 run is 2.5–3 h of it | Tests green; NCC 101/101; you eyeball `#036`, `#089`, `#065`; crawler finds at least 10 of 12 known moments (elephant `#042`, campfire `#064`, tent `#068`); free disk unchanged |
| 2. Rolling extraction and index | `gdrive` re-crawl with ids and md5. Batches in order: Dec 25–27, Dec 24, Dec 23, then local Dec 21–22. Haiku monitors the ledger and writes gem reports; sonnet handles failures. | Overnight; budget 10 h (audit: 4.5–5.7 h overlapped, plus dense tagging) | After the first batch (about 2–2.5 h): you confirm Jeep dance candidates from a contact sheet. Abort on free < 10 GB, md5 failing twice, lens-order failure on any Dec 23–27 clip, or > 5% unparseable VLM replies |
| 3. Story and YAML | Add Ch3–5 to the story bible. Query-driven YAML per chapter, resolve, lock, top-up extraction (sonnet). Draft narration (sonnet). You generate the Flow shots from prompts I supply. | About 1 day elapsed, 2–3 h machine | You approve the script, the per-chapter contact sheets (every named-person beat shows that person), and the cutaway list |
| 4. Audio, render, verify | TTS for roughly 125 lines; time one chapter first, since full-length TTS speed is unmeasured. Per-chapter render chunks, stream-copy concat, one final loudness pass to −14 LUFS. Three gates. | 6–9 h (my estimate) | Technical verify, VLM grounding with exit code 2 actually stopping the build, and EditJudge plus a new audio rubric all pass with no waivers; then the final sign-off reviews the real mp4, which the v0.8.3 sign-off did not |

Phase 4 needs at least 20 GB free at the start; after Phase 2 you will have about 15.

## 5. Decisions I need from you

1. **Drive auth.** Run `gdrive auth login`. It blocks Phase 2 and the lens-order check on `#209`; that order is only verified for Dec 16, 21 and 22.
2. **Disk.** Provide an external SSD, or approve removing the superseded v1 streams (16 GB) once the lock file no longer references them. Nothing gets deleted without your say.
3. **Frame rate.** For the 25 fps block (`#022–#047`) I recommend a 1.2× speed-up on dialogue-free riding shots and frame duplication where live audio is used. Everything conforms to 30.0.
4. **The 12:15 AM scene.** It shows an identifiable stranger in a suicidal crisis. I recommend blurring his face, keeping the comedy on your camera panic rather than his distress, showing that he was safe, and adding a helpline card. YouTube may still age-restrict it.
5. **Flow balance.** Read the credit counter and confirm the 12-generation cap fits.
6. **Dec 28 photos and `#111`.** I recommend keeping the photos as the epilogue and dropping the 0-byte `#111`.
7. **Jeep dance timing.** Dec 25 evening or Dec 26 afternoon? Not required, but it halves the search.
