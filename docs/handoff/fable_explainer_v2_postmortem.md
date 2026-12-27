# MomentIQ Tech Explainer v2 — Post-Mortem and v3 Fix Plan

**Reviewed:** `projects/momentiq_tech_explainer/momentiq_tech_explainer_1080p.mp4` (3:06.9, 1920×1080, built 2026-12-26 09:35)
**Reviewer:** Claude Fable, 2026-12-26
**User verdict being investigated:** "ai lipsync and that video is not correct and not good"

**Verdict: the user is right on both counts.** The lip-sync is uncanny and cannot be tuned into something good from this source. Separately, the video shipped with developer placeholder text on screen in every scene, zero of the ten planned Veo animations, and a slide-deck layout in which the trip footage never once fills the frame. The build report says `final: true`, `gates_passed: true`, `failures: []`. Those gates measured whether pixels were composited, not whether the result is watchable.

One thing to own up front: the Wav2Lip presenter was not a worker mistake. It was specified in `fable_vidx_explainer_v2_plan.md` (written by an earlier Fable session), which predicted the 30-second loop "is not noticeable in a small circle" and that the soft mouth would be hidden at PiP size. Both predictions were wrong.

## How this was checked

- Viewed `presenter/out/qc_sheet.jpg` and `inserts/out/contact_sheet.jpg`.
- Extracted 30 frames from the final MP4 (every ~6 s, all ten scenes) plus eight native-size presenter frames paired with the matching untouched source frames. All temp files in `/tmp` were deleted afterwards.
- Read `build_report.json`, `presenter/out/qc_report.json`, `presenter_manifest.json`, `explainer_plan.yaml`, and the relevant parts of `assemble_explainer.py`.
- Measured mouth sharpness, loop repetition, stage occupancy, and narration pauses and pace.
- **Not done:** I did not listen to the audio. Every audio statement below comes from measurements and metadata, not from hearing it. Nothing was rebuilt and no file outside this report was written.

---

## 1. Why the AI lip-sync looks bad

### 1.1 The source cannot support a face on screen

| Fact | Value | Source |
|---|---|---|
| Source video | YouTube screen recording, 1664×1080, about 284 kbps for the whole frame | `presenter/source/`, ffprobe |
| Webcam inset inside that recording | circle, radius 187 px, so a 376×376 crop | `presenter/work/circle.json` |
| Face box inside the crop | 135×196 px on average | `loop_boxes_final.npy` |
| Wav2Lip output | 96×96 px for the whole face, stretched to that 135×196 box | `presenter_manifest.json` |
| Display size | 296 px circle (docked), 440 px circle (scenes 1 and 7, a 1.17× upscale) | `explainer_plan.yaml` |

The mouth the viewer sees is a few dozen generated pixels stretched about 1.4× wide and 2× tall, pasted onto a face that was already a heavily compressed thumbnail of a webcam.

### 1.2 Five separate defects, all visible in the frames

1. **Soft mouth on a sharp face.** Across 151 sampled frames, the lower half of the face keeps **44%** of the source's sharpness (Laplacian variance) while the upper half keeps **98%**. In the frames this shows as a waxy, smoothed band: the moustache and beard lose their texture, teeth turn into a pale smear, and the chin edge wobbles. The feathered ellipse hides the rectangular seam but not the difference in sharpness.
2. **The rest of the face is saying something else.** The 15-second reference was chosen for *high* speech energy (`speech_rms_norm` 0.64), so the real jaw, cheeks, eyebrows and head nods are articulating a different sentence from the original YouTube video. Only the lips were replaced. The viewer sees emphasis and nods that do not line up with the words.
3. **A visible loop.** 15 s of real motion is played forward then backward (30 s) and repeated **6.2 times**. The upper face at time *t* and *t*+30 s differs by 0.78 on a 0–255 scale, which is identical apart from codec noise. Every other pass plays the head motion in reverse, which reads as unnatural even when the viewer cannot say why.
4. **No eye contact.** In the original he is reading his screen. In three of the eight presenter frames I pulled, the eyes are closed or cast down while the mouth is wide open mid-word.
5. **It is never off screen.** The circle is present for the entire runtime, in the same corner, under a permanent chip reading "VISHNU · AI LIP-SYNC". The video points at its weakest element for three minutes.

### 1.3 The QC was tuned until it passed

- `qc_report.json` has top-level `"passed": false` (check A6, mouth closed during silence, failed strict). `build_report.json` records `qc.passed: true` with `strict_passed: false`.
- A3 (stability) is judged against the pipeline's own smoothed compositing box. An independent re-detection jitters more than the untouched source.
- A4 (sync) switched metric after the first one showed no correlation with speech at this resolution. A metric that cannot detect lips at this size is itself evidence the face is too small.
- The plan's own review step (section 7: watch at 1× and ask "does it look like Vishnu talking, or like a mask?") is the only check that mattered. The user has now done it, and the answer is "mask".

### 1.4 Licence

`presenter_manifest.json` carries the warning that the Wav2Lip code and weights are research and non-commercial only. This video cannot go on a monetised channel or be used to promote MomentIQ with that layer in it. This was open decision D1 in the v2 plan and was never answered.

### 1.5 Why a better lip-sync model does not fix this

MuseTalk or LatentSync would sharpen the teeth. They would not fix the mismatched upper face, the reversed loop, the downcast eyes, or the 135 px source. Any lip-sync result worth showing needs a new, sharp, front-facing source clip. If Vishnu is recording a new clip anyway, he should say the real lines in it.

### 1.6 The two alternatives, ranked

**Option 1 — real A-roll (best result, about 5 minutes of Vishnu's time).**
Record three short pieces to camera and use them full screen, not in a circle. Everything else stays voice-over on full-screen visuals.

| Slot | Line (about 45 s in total, 2–3 takes each) | File |
|---|---|---|
| Hook | "A year ago I rode a motorcycle across five summits in South India. I came home with 200 GB of 360 footage and never edited a second of it. So I built an AI director." | `presenter/source/aroll_hook.mov` |
| Reveal (Phase 5) | "By the way, the voice you've been hearing for the last minute wasn't me. This is me." | `presenter/source/aroll_reveal.mov` |
| Close | "If you have a hard drive full of memories you never edited, they're not lost. They're waiting for a director." | `presenter/source/aroll_close.mov` |

Recording notes: iPhone rear camera, 4K or 1080p at 30 fps, landscape, lens at eye level, about one metre away, facing a window, looking into the lens. Use the real recorded audio for these three pieces.

The reveal is the reason this option ranks first. The clone narrates the middle of the video, then the real person appears and says so. The synthetic voice stops being something to disguise and becomes the strongest beat in the film.

**Option 2 — no face at all (zero recording, fully automated).**
Delete the presenter layer. Fireship-style explainers carry three minutes on voice, full-screen footage and motion graphics alone. Vishnu is still present, because he is in the trip footage:

- In Phase 3, let the real dialogue clip (`R05a`) play with its original sound for 2–3 seconds, so the viewer hears his real voice.
- In Phase 5, replace the talking head with a full-screen waveform A/B: two seconds of the real YouTube voice, then the clone saying the same sentence.
- An audio-reactive portrait badge is possible but unnecessary. If used, keep it to Phase 5 only, static photo, no mouth motion.

**Recommendation:** build v3 as Option 2 now, with three marked A-roll slots that fall back to trip footage. If Vishnu records the clips, they drop into those slots without rebuilding anything else. Either way the Wav2Lip layer, its chip, and the licence problem are gone.

---

## 2. Why the whole video feels "not correct and not good"

Ranked by how much each one hurts.

### 2.1 Placeholder text shipped in the final cut

Every scene opens with a glass card that reads, for example:

> `ANIMATIC PLATE · veo_clips/scene_01.mp4 not generated yet`
> A tiny toy-like motorcycle rides a glowing ribbon road over five rounded peaks…

That is a file path, a to-do note, and the Veo prompt text. It is on screen for **26.1 s in total, in 10 of 10 scenes**. It appears 0.9 s into the video, so it is the first thing a viewer reads. In scene 7 it stays up for 5.1 s.

Cause: `veo_clips/` is empty. `build_report.json` shows `veo_scenes: []` and all ten scenes in `fallback_scenes`. The plan has `fallback_show_pending_tag: true`, and the build ran with `require.veo: none`, so the gate allowed it. The v2 plan's own decision D6 said scenes 01, 02 and 10 were required for a publishable build.

### 2.2 The main stage is empty for long stretches

Beyond the placeholder time, the stage shows nothing but a dark gradient for another **26.0 s** (7.9 s in scene 1, 6.2 s in scene 10, 1–2 s in each of the others). Together that is 52 s, or **28% of the runtime**, with no picture in the area where the picture should be. The last frames of the video are a title, an empty box area, and the lip-sync circle.

### 2.3 The trip footage is never full screen

The stage window is 1040×585 px, which is **29% of the frame**. Real footage is on stage for 67.6 s (36% of the runtime). So the project's best asset, a 360° ride over five summits, gets about **10% of the video's pixel-seconds**. The inserts are also rendered at 1280×720 and scaled down, so they cannot simply be enlarged.

### 2.4 It is a slide deck

Every scene uses the same template for 15–23 seconds. On screen at once:

- logo and "how it works"
- slide counter ("03 / 10")
- phase pill and badge text in capitals
- stage window with its own provenance strip
- up to four callout cards (32 across the video), each with a monospace tag, a title and a detail line
- a headline and a subline that sit static for the whole scene
- a ten-node progress rail with labels
- the presenter circle, its chip and a waveform strip

That is eight or nine separate elements and roughly 60–90 words at a time. Much of the text is developer shorthand (`[0:v:1][0:v:0]hstack`, `0x0300 trailer · 1 kHz IMU`, `m09 edit judge`), and the screen-capture inserts (`S05` SQLite output, `S10` cost ledger) are monospace text that will be unreadable on a phone. A slide counter tells the viewer how much is left to sit through.

The diagrams add to this. Their boxes start as near-invisible ghosts and light up one by one, but most diagrams are on screen for only 2.4–4 s, so several sampled frames show a panel of dim, unreadable boxes that looks like a rendering fault.

### 2.5 No rhythm

- Nine transitions, all the same 0.5 s dissolve with a whoosh. No hard cuts, no push-ins, no change of scale.
- 27 inserts in 187 s, all in the same box.
- One synthesised music loop (`highway_ride_pulse_108bpm.wav`) for the full three minutes. Loudness range is 2.5 LU, so nothing builds or drops. The result scene, which should be the payoff with music up, gets the same bed as the SQLite query.

### 2.6 Narration (measured, not heard)

| Measure | Value | Why it matters |
|---|---|---|
| Overall pace | 384 words in 187 s, about 123 wpm | Tech explainers in this style run 170–200 wpm |
| Per-scene pace | 125 to 156 wpm | A 25% tempo swing from scene to scene |
| Pauses of 0.25 s or more inside the narration | 66 pauses, 33.4 s, 19% of the narration | Script is 56 short sentences ("Phase one. Fix the camera's eyes."), each followed by a full stop pause |
| Voice engine | 5 scenes QLoRA, 5 scenes in-context cloning, 3 different reference clips, alternating | Timbre and register likely shift at scene boundaries |
| Emotion presets | `dawn_anticipation`, `open_road_euphoria`, `warm_smiling_gratitude` | These are travel-film moods applied to a technical explanation |
| Whisper read-back | 0.77 in scene 9, 0.81 in scene 2 | About one word in five was not recognised in those scenes; both are number-heavy |

Including scene lead-ins and tails, nobody is speaking for roughly a quarter of the video.

### 2.7 The story contradicts itself

- In scene 8 the voice says the first cut "scored 4.46, against a 4.7 bar" while the artifact on screen at that moment reads `overall: 4.63`.
- The same screen shows the film's real gate summary: JUDGE **FAIL**, VISUAL GROUNDING **FAIL**, and (in the insert) "DOES NOT SHIP". Scene 9 follows immediately with "So what came out the other side? An 18-minute documentary", presented as a success. The viewer has just been shown that this film failed two of three gates. The video never says a later cut passed.
- The video's thesis is "100% local, $0.00, no cloud". The planned fix for the empty plates is cloud-generated Google Veo clips. If Veo is used, the claim needs a caveat or the plates need to stay out of the "how the pipeline works" sections.

This was open decision D3 in the v2 plan ("revisit after v0.9.1"). It should be resolved against the v0.9.1 result that `task-4160` is producing, not papered over.

### 2.8 The gates certified the wrong thing

`layout_lint: passed`, `gates_passed: true`, 27 of 27 inserts "passed" with correlation ≥ 0.987. All of that proves the right pixels were composited in the right rectangles. None of it asks whether a developer string is on screen, whether the stage is empty, or whether a person would keep watching. No one watched the output at 1× before it was marked final.

### What is good and should be kept

- The real-footage demos are strong: the four-direction crawl grid with the BEST pick, the lens-order A/B, the dual-fisheye frames, the grade before/after, the live Whisper transcript on the dialogue clip.
- The narrative arc (problem, six phases, result, bill) is sound, and the closing line is good.
- The numbers are real and traceable to files.
- Loudness is on target (−14.0 LUFS, −1.3 dBTP).

---

## 3. v3 action plan

Target: **2:20–2:40**, full-screen throughout, no synthetic face, watchable with the sound on or off.

### 3.1 Cut

| # | Cut | Why |
|---|---|---|
| 1 | The Wav2Lip presenter layer, the "VISHNU · AI LIP-SYNC" chip, the waveform strip, and the scene 7 "LIPS" and "FACE" labels | Section 1; also removes the licence blocker |
| 2 | The "ANIMATIC PLATE" fallback card and the `fallback_show_pending_tag` option entirely | No build should be able to print a to-do note |
| 3 | The slide chrome: "how it works" header, slide counter, ten-node rail, phase pill | Slide-deck signals |
| 4 | The right-hand callout column (all 32 cards) | Replace with at most one short lower-third at a time |
| 5 | The persistent headline and subline | Replace with 1.5–2.5 s title hits |
| 6 | Diagrams `D01`–`D05` and `D07`; screens `S02`, `S05`, `S10` | Keep only `D00` (pipeline overview, as a 3 s full-screen chapter strip) and `D06` (gates) |
| 7 | The stage window as a layout concept | Everything is full-bleed |
| 8 | Mixed voice engines and travel-mood presets | One engine, one neutral-confident register |
| 9 | The 4.46 line and the unexplained FAIL-then-victory sequence | Section 2.7 |

### 3.2 Replace

| Beat (approx.) | v2 | v3 |
|---|---|---|
| 0:00–0:08 Hook | Empty plate, placeholder card, lip-sync circle at 440 px | Three best graded shots full screen with natural sound, then big type: "200 GB." "353 files." Option 1: real A-roll hook |
| 0:08–0:15 Turn | Stat card in a box | Raw dual-fisheye full screen (deliberately ugly), then the title "So I built an AI director." |
| 0:15–0:38 Phases 1–2, merged as "Make it watchable" | Two scenes, two diagrams, seven callouts | Fisheye unwrapping to flat, full screen. Lens-swap A/B as a split wipe. Four-direction grid full screen; the BEST tile pushes in to fill the frame |
| 0:38–0:58 Phase 3 "Understand it" | Diagram, small dialogue clip, SQLite text | Dialogue clip full screen with its real sound and word-by-word transcript. Then the vision model's tags drawn onto a full-screen frame |
| 0:58–1:16 Phase 4 "I direct" | YAML screenshot in a box | Split screen: one YAML line types on the left third, the shot it produced plays on the right two-thirds |
| 1:16–1:34 Phase 5 "The voice" | Lip-sync circle at hero size | Full-screen waveform A/B, real versus clone. Option 1: cut to the real A-roll reveal |
| 1:34–1:52 Phase 6 "Trust nothing" | JSON panel | Gate stamps (PASS, FAIL) landing on real rendered frames, then one honest line about what failed and what was fixed, taken from the v0.9.1 gate summary |
| 1:52–2:20 Result | 11 s of film in a box | 20–25 s of the film full screen, music up, almost no voice. Three numbers as large type: 18:43, 179 shots, $0.00 |
| 2:20–2:30 Close | Empty stage and lip-sync circle | Last shot of the film, closing line, logo. Option 1: real A-roll close |

Other replacements:

- **Voice:** one engine for all scenes; rewrite the script into longer sentences (about 330–360 words); trim internal pauses longer than 0.3 s to about 0.18 s; aim for 160–170 wpm. Re-synthesise any scene whose Whisper read-back is under 0.90.
- **Music:** two cues instead of one loop. A restrained pulse under the explanation, and a fuller cue that enters at the result section. Cut picture on the beat.
- **Transitions:** hard cuts by default. Reserve one dissolve for the entry into the result section.
- **Veo:** optional, at most three clips (hook, problem, finale), 3–4 s each, full screen. v3 must look finished with none of them. Without a clip, the scene simply opens on real footage.

### 3.3 Architecture and build commands

The v2 compositor is built around the stage window, the chrome and the presenter overlay, and the inserts are hard-coded to 1280×720 in `inserts/scripts/build_real.py`. Patching v2 (hiding the tag, dropping the circle) would leave the same slide deck with a hole in it. v3 should be a new, smaller renderer in its own folder. This keeps it clear of `src/vidx/`, `configs/` and `projects/full_bike_trip_film/` (read-only inputs).

**New files (none exist yet; these are proposals):**

```
projects/momentiq_tech_explainer/v3/
  explainer_v3.yaml     # beats -> ordered full-screen shots, word-anchored cut points, overlays
  build_shots.py        # cuts 1920x1080 shots from 01_flat_streams_v2 (already 1080p) and 06_render
  assemble_v3.py        # full-bleed timeline, three overlay types, audio, gates
```

**Scene grammar in `explainer_v3.yaml`:** each beat is a list of `shots` (full-screen clips, cut on narration word timings from the existing local Whisper word timestamps) plus overlays of only three kinds: `title` (five words or fewer, 1.5–2.5 s), `lower_third` (one at a time), and `annot` (a box, arrow or tag drawn on the footage). A-roll slots are declared as `aroll: {file: ..., fallback_shot: ...}`.

**Build sequence:**

```bash
cd /Users/vishnunarayanvenugopal/Desktop/VidX

# 0. Freeze v2 next to v1 (move, do not delete)
mkdir -p projects/momentiq_tech_explainer/archive/v2
mv projects/momentiq_tech_explainer/momentiq_tech_explainer_1080p*.{mp4,srt} \
   projects/momentiq_tech_explainer/build_report*.json \
   projects/momentiq_tech_explainer/archive/v2/

# 1. Cut full-screen shots at 1920x1080
.venv/bin/python projects/momentiq_tech_explainer/v3/build_shots.py \
  --plan projects/momentiq_tech_explainer/v3/explainer_v3.yaml --size 1920x1080

# 2. Lint: text budget, banned strings, claims versus artifacts
.venv/bin/python projects/momentiq_tech_explainer/v3/assemble_v3.py --lint

# 3. Final build: no synthetic presenter, Veo optional, fail-closed gates
.venv/bin/python projects/momentiq_tech_explainer/v3/assemble_v3.py \
  --presenter none --veo optional \
  --min-fullbleed 0.90 --max-static-sec 6 --max-words-on-screen 12 \
  --out projects/momentiq_tech_explainer/momentiq_tech_explainer_v3_1080p.mp4
```

Step 0 moves files the user may still want to open in place; confirm with them before running it.

**Gates v3 must enforce (each one would have failed v2):**

| Gate | Rule | v2 result |
|---|---|---|
| No developer strings | Fail if any drawn text contains `not generated`, `ANIMATIC`, `STUB`, `veo_clips`, or a file path that is not a deliberate code demo | Fail, 26.1 s |
| Full-bleed coverage | At least 90% of the runtime has full-screen picture; 0 s of empty plate | Fail, 0% |
| Text budget | 12 words or fewer on screen at once; no element static for more than 6 s | Fail, 60–90 words, 15–23 s |
| Shot length | Mean shot 4 s or less outside the result section | Fail, about 5 s per insert inside a 19 s static template |
| No synthetic face | Presenter is `none`, or real A-roll at 1080p with a face at least 400 px wide | Fail, 135 px |
| Claims match | Every narrated number equals the number in the artifact shown with it | Fail, 4.46 versus 4.63 |
| Voice consistency | One engine; per-scene pace within ±8%; read-back 0.90 or higher | Fail |
| Human watch | `final: true` can only be set after someone watches the file at 1× | Not done |

### 3.4 Order of work

1. Decide Option 1 or Option 2 for the face (v3 can start as Option 2 either way).
2. Wait for or read the v0.9.1 gate result, then fix the Phase 6 and result script lines to match it.
3. Rewrite the script (about 350 words, longer sentences) and re-synthesise with one engine.
4. Write `explainer_v3.yaml`, `build_shots.py` and `assemble_v3.py`; cut the 1080p shots.
5. Build, then watch at 1× on a laptop and on a phone before marking it final.

### 3.5 Decisions needed from Vishnu

| # | Question | Default if unanswered |
|---|---|---|
| 1 | Record the three A-roll clips (about 5 minutes), or go faceless? | Faceless (Option 2), with A-roll slots left open |
| 2 | Is this video going on a monetised channel or used to promote MomentIQ? | Assume yes; no Wav2Lip anywhere |
| 3 | Use Veo clips at all, given the "100% local, $0.00" claim? | No Veo in v3; revisit after the real-footage cut is approved |
| 4 | Did a v0.9.1 cut pass all three gates? | Script says honestly that it has not yet, until it has |
