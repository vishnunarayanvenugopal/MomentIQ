# MomentIQ Technical Explainer — Fable Blueprint (`3:06.9`, 16:9 1080p)

> [!IMPORTANT]
> **Director:** Claude Fable · **Workspace:** [projects/momentiq_tech_explainer/](file:///Users/vishnunarayanvenugopal/Desktop/VidX/projects/momentiq_tech_explainer/)
> **Plan (single source of truth):** [explainer_plan.yaml](file:///Users/vishnunarayanvenugopal/Desktop/VidX/projects/momentiq_tech_explainer/explainer_plan.yaml) · **Stitcher:** [assemble_explainer.py](file:///Users/vishnunarayanvenugopal/Desktop/VidX/projects/momentiq_tech_explainer/assemble_explainer.py) · **Copy-paste prompts:** [veo_prompts.md](file:///Users/vishnunarayanvenugopal/Desktop/VidX/projects/momentiq_tech_explainer/veo_prompts.md)
>
> **State on 2026-12-26:** the stitcher has already run end to end with the real local `1.10x` Vishnu voice. The result is a watchable **animatic** at [momentiq_tech_explainer_1080p.mp4](file:///Users/vishnunarayanvenugopal/Desktop/VidX/projects/momentiq_tech_explainer/momentiq_tech_explainer_1080p.mp4): `3:06.9`, `1920×1080` `30 fps`, `-14.05 LUFS`, `-1.31 dBTP`, `283.4 MB`, all QA gates passed.
> **It is not the finished video yet:** `0 / 10` Veo plates exist, so every scene still shows its animated fallback card. Generate the 10 clips in section 4, drop them into `veo_clips/`, re-run, and only the changed scenes re-render.

---

## 1. Narrative Arc (10 scenes, `3:06.9`)

The story is told in the first person, in Vishnu's own cloned voice, and the voice itself becomes the Phase 5 reveal. Phase 6 uses the real, slightly uncomfortable fact that the pipeline rejected its own first full cut.

| # | Starts | Length | Arc beat | Headline on screen | Stat and architecture callouts |
|---|---:|---:|---|---|---|
| 01 | `0:00.0` | `19.3s` | Hook | **200 GB of raw 360° footage.** Too much to ever edit by hand. So I built an AI director. | **200.66 GB** counter; `5 summits · South India`; `Insta360 X5 · dual fisheye`; `MomentIQ / VidX` |
| 02 | `0:18.8` | `18.2s` | The 200 GB Problem | **353 files of fisheye circles, and a nearly full laptop.** One rule: everything runs locally. | `353 files · 200.66 GB`; `.insv · dual fisheye`; `30 GiB free SSD`; `$0.00 cloud compute` |
| 03 | `0:36.5` | `18.7s` | Phase 1 — 360° Lens Fix & Native X5 IMU Gyro-Leveling | **Fix the camera's eyes.** Right lens order, level horizon, hardware decode. | `[0:v:1][0:v:0]hstack`; `0x0300 trailer · 1 kHz IMU`; `-hwaccel videotoolbox` |
| 04 | `0:54.8` | `17.1s` | Phase 2 — 4-Direction Reframing & Disk-Safe Rolling Crawl | **Look everywhere at once.** Four views per moment. Keep the best. Never fill the disk. | `yaw 0° / 90° / 180° / 270°`; `1080p HEVC · 6 Mbps`; `≤ 5 GB scratch · 10 GB floor`; `shot_window_index.sqlite` |
| 05 | `1:11.4` | `19.9s` | Phase 3 — Local Whisper ASR + Qwen3-VL-4B Visual Grounding | **Understand every moment.** Words from Whisper. Meaning from a local vision model. | `mlx-whisper · large-v3-turbo`; `Qwen3-VL-4B · 4-bit MLX`; `query: {role, date, people_min}` |
| 06 | `1:30.8` | `19.0s` | Phase 4 — Declarative Story Compiler & Human-in-the-Loop Direction | **The AI proposes. I direct.** The story lives in a text file, not on a timeline. | `story.yaml → EditPlan`; `voice-first sizing · 30 fps grid`; `human-in-the-loop` |
| 07 | `1:49.3` | `17.7s` | Phase 5 — Local 1.10x Voice Cloning + -14.0 LUFS Audio Mastering | **This voice is a clone.** Synthesized on the laptop. Mastered like a broadcast. | `Qwen3-TTS 1.7B + QLoRA`; `sidechain ducking`; `-14.0 LUFS · -1.5 dBTP` |
| 08 | `2:06.5` | `23.4s` | Phase 6 — 3 Fail-Closed Quality Gates | **Trust nothing.** If one gate fails, the film does not ship. | `gate 1 · m07 verify`; `gate 2 · m09 edit judge`; `gate 3 · Qwen3-VL on rendered frames`; `first full cut · 4.46 vs 4.70` |
| 09 | `2:29.4` | `15.6s` | Finale — From Raw 200 GB to Cinema (the film) | **An 18-minute, six-chapter documentary.** Narrated, scored and colour graded on one laptop. | **18:43 min** counter; `179 shots · 6 chapters`; `h264_videotoolbox`; `200.66 GB → 1.8 GB` |
| 10 | `2:44.5` | `22.4s` | Finale — From Raw 200 GB to Cinema (the bill) | **MomentIQ** Your footage is waiting for a director. | **$0.00** counter; `Apple Silicon · M4 Pro · MLX`; `open models` |

Scenes overlap by a `0.5 s` dissolve; the last scene holds `3.0 s` after the final word for the end card and fade-out.

---

## 2. Visual System

- **Look:** dark-mode glassmorphic 3D, rounded science-explainer shapes lit like a product keynote. Palette: cyan `#4FD8FF`, amber `#FFC65A`, violet `#A78BFA`, mint `#5EEAD4`, coral `#FF7A90` (gates only) on near-black navy.
- **Division of labour:** Veo draws the *picture* and never any text. Pillow draws every letter and number; FFmpeg animates them. No garbled AI typography can reach the screen.
- **Layout zones (1920×1080):** brand and scene counter along the top; phase badge at top-left; big-number stat card at left-centre; headline and subline at bottom-left; architecture callouts stacked in the right column; a 10-step pipeline rail along the bottom that advances one node per scene. Every Veo prompt keeps its subject centre-left and the right third dark, so the callouts land on calm space.
- **Two acts per scene:** the plate plays clean with only the badge and headline, then a scrim dims it (deepest on the right) as the first callout arrives.

---

## 3. Narration Script (10 timed segments, measured from the real synthesis)

Synthesized locally by `Qwen3-TTS 1.7B` (MLX, 8-bit) with the `1.10x` Vishnu references; `dawn_anticipation` lines use the Vishnu QLoRA adapter at α=8, the others use in-context cloning from the same reference set. `$0.00`, `GEMINI_API_KEY` removed, Hugging Face hub forced offline. The YAML also carries a spoken-form `tts_text` for each line (numbers spelled out, `Qwen three V L`, `Moment I Q`).

### 01 · Hook

`0:01.2 → 0:18.2` · 17.0 s · register `dawn_anticipation` (QLoRA α=8) · 148 WPM · clarity 0.90

> One year ago, I rode a motorcycle across five summits in South India, with a 360° camera recording everything. I came home with 200 GB of raw footage. Too much to ever edit by hand. So I built an AI director.

### 02 · The 200 GB Problem

`0:19.4 → 0:35.9` · 16.5 s · register `dawn_anticipation` (QLoRA α=8) · 138 WPM · clarity 0.81

> The problem? 353 files, and every clip is two fisheye circles, not a video you can watch. My laptop had barely 30 GB free. So I set one rule. Everything runs locally, for zero dollars.

### 03 · Phase 1 — 360° Lens Fix & Native X5 IMU Gyro-Leveling

`0:37.1 → 0:54.2` · 17.0 s · register `open_road_euphoria` (ICL reference) · 144 WPM · clarity 0.97

> Phase one. Fix the camera's eyes. A lens-order bug had swapped front and back on every clip we tested. One line fixed it. Then we decoded the camera's own motion sensor, a thousand samples a second, to keep every horizon level.

### 04 · Phase 2 — 4-Direction Reframing & Disk-Safe Rolling Crawl

`0:55.4 → 1:10.8` · 15.4 s · register `open_road_euphoria` (ICL reference) · 156 WPM · clarity 0.93

> Phase two. Look everywhere at once. Every few seconds of footage is unwrapped into four directions and scored. Only the best angles are kept, in full HD. A rolling crawler works in small batches, so the disk never fills up.

### 05 · Phase 3 — Local Whisper ASR + Qwen3-VL-4B Visual Grounding

`1:12.0 → 1:30.2` · 18.2 s · register `dawn_anticipation` (QLoRA α=8) · 125 WPM · clarity 0.93

> Phase three. Understand it. Whisper runs locally and transcribes every word we spoke. A vision model, Qwen3-VL, tags what is really in each moment. Riders, wildlife, campfires. Now the whole trip is a searchable database.

### 06 · Phase 4 — Declarative Story Compiler & Human-in-the-Loop Direction

`1:31.4 → 1:48.7` · 17.3 s · register `warm_smiling_gratitude` (ICL reference) · 142 WPM · clarity 0.96

> Phase four is where I come in. I don't drag clips on a timeline. I write the story in a plain text file. A compiler turns it into a frame-accurate edit, sized around the voice first. The AI proposes. I direct.

### 07 · Phase 5 — Local 1.10x Voice Cloning + -14.0 LUFS Audio Mastering

`1:49.9 → 2:05.9` · 16.0 s · register `dawn_anticipation` (QLoRA α=8) · 146 WPM · clarity 0.85

> Phase five. The voice. What you're hearing right now is not me in a studio. It's a clone of my voice, trained on this laptop. Music ducks under every word, and the mix is mastered to -14 LUFS.

### 08 · Phase 6 — 3 Fail-Closed Quality Gates

`2:07.1 → 2:28.8` · 21.7 s · register `dawn_anticipation` (QLoRA α=8) · 130 WPM · clarity 0.90

> Phase six. Trust nothing. Three gates inspect every render. Technical defects. Edit quality. And whether each shot truly shows what the story says. If one fails, the film does not ship. Our first full cut scored 4.46, against a 4.7 bar. Rejected.

### 09 · Finale — From Raw 200 GB to Cinema (the film)

`2:30.0 → 2:43.9` · 13.9 s · register `open_road_euphoria` (ICL reference) · 142 WPM · clarity 0.77

> So what came out the other side? 200 GB became an 18-minute, six-chapter documentary. 179 shots, narrated, scored and colour graded, rendered in under nine minutes on one laptop.

### 10 · Finale — From Raw 200 GB to Cinema (the bill)

`2:45.1 → 3:03.9` · 18.8 s · register `warm_smiling_gratitude` (ICL reference) · 140 WPM · clarity 0.88

> Total cloud bill? Zero dollars. No render farm. No paid APIs. Just Apple Silicon and open models. This is MomentIQ. If you have a hard drive full of memories you never edited, they are not lost. They are waiting for a director.

**Total:** 403 words · 172.0 s of speech · finished runtime `3:06.9`.

---

## 4. The 10 Google Flow (Veo) Prompts

**Settings:** Veo 3.1 (Google Flow) · 16:9 landscape · 8 s · 1 output per prompt · download 1080p.

- Paste each prompt exactly as written. Each one already ends with the shared composition, style and no-text clauses, so the ten clips match.
- Reject any take that shows letters, numbers or a face, and regenerate.
- For tighter consistency, generate `scene_01` first and, if your Flow tier offers it, reuse a frame from it as a style reference for the other nine.
- Veo's own audio is discarded by the stitcher.
- **Credit budget:** the film master plan caps Flow at 12 free generations in total. Ten explainer clips would use most of that, so check the remaining balance before starting; any scene left without a clip simply keeps its fallback card.

### scene_01 · Hook

Save as `veo_clips/scene_01.mp4` · extend mode `pingpong` · covers a 19.3 s scene

```text
A small toy-like adventure motorcycle with a helmeted rider, dark visor closed, rides along a glowing ribbon road that winds over five rounded low-poly mountain peaks floating in the void. A tiny spherical camera on a short pole behind the rider sends out a soft cyan ring of light that expands in every direction, once per second. As the motorcycle rides, small glowing amber glass cubes stream out behind it and drift upward, gathering into a slowly growing cloud of cubes above the mountains. Camera: slow sideways tracking shot with a gentle push-in. The main subject sits in the centre-left of the frame; the right third of the frame stays dark, calm, softly out of focus and uncluttered. Stylized 3D motion-graphics animation with a premium dark-mode look: a deep midnight-navy void with a faint horizon glow, soft volumetric light, frosted-glass translucent panels with thin glowing edges, and smooth rounded matte shapes in the friendly simplified style of a science-explainer cartoon, lit like a high-end product keynote. Limited palette of electric cyan, warm amber and soft violet on near-black navy. Shallow depth of field, a few slow floating dust particles, one slow smooth continuous camera move, 16:9 widescreen. Absolutely no text, no letters, no numbers, no symbols, no logos, no captions, no subtitles, no interface labels and no watermarks anywhere in the frame. No human faces. No dialogue, no voice-over.
```

### scene_02 · The 200 GB Problem

Save as `veo_clips/scene_02.mp4` · extend mode `pingpong` · covers a 18.2 s scene

```text
A towering, slightly swaying stack of hundreds of glowing amber glass cubes looms over a small slim silver laptop on a dark reflective floor. Inside the nearest cubes float two side-by-side round fisheye bubbles with warped swirls of landscape colour. Beside the laptop stands a small glass cylinder almost completely filled with liquid light, a thin band of empty space at the top. High in the background a translucent cloud shape drifts slowly away and dims. Camera: slow low-angle tilt upward from the laptop to reveal the height of the stack. The main subject sits in the centre-left of the frame; the right third of the frame stays dark, calm, softly out of focus and uncluttered. Stylized 3D motion-graphics animation with a premium dark-mode look: a deep midnight-navy void with a faint horizon glow, soft volumetric light, frosted-glass translucent panels with thin glowing edges, and smooth rounded matte shapes in the friendly simplified style of a science-explainer cartoon, lit like a high-end product keynote. Limited palette of electric cyan, warm amber and soft violet on near-black navy. Shallow depth of field, a few slow floating dust particles, one slow smooth continuous camera move, 16:9 widescreen. Absolutely no text, no letters, no numbers, no symbols, no logos, no captions, no subtitles, no interface labels and no watermarks anywhere in the frame. No human faces. No dialogue, no voice-over.
```

### scene_03 · Phase 1 — 360° Lens Fix & Native X5 IMU Gyro-Leveling

Save as `veo_clips/scene_03.mp4` · extend mode `pingpong` · covers a 18.7 s scene

```text
A slim pill-shaped 360-degree action camera with two bulging glass fisheye lenses floats upright. Two round fisheye image bubbles float out of its lenses and hover side by side, crossed over in the wrong order. They glide past each other and swap places, then merge and unroll into one wide panoramic ribbon of stylized mountain road. The ribbon hangs tilted. A cyan gyroscope of three nested rings spins up around the camera, and the tilted ribbon smoothly rotates until its horizon is perfectly level, settling with a soft pulse of light. Camera: slow gentle orbit around the camera. The main subject sits in the centre-left of the frame; the right third of the frame stays dark, calm, softly out of focus and uncluttered. Stylized 3D motion-graphics animation with a premium dark-mode look: a deep midnight-navy void with a faint horizon glow, soft volumetric light, frosted-glass translucent panels with thin glowing edges, and smooth rounded matte shapes in the friendly simplified style of a science-explainer cartoon, lit like a high-end product keynote. Limited palette of electric cyan, warm amber and soft violet on near-black navy. Shallow depth of field, a few slow floating dust particles, one slow smooth continuous camera move, 16:9 widescreen. Absolutely no text, no letters, no numbers, no symbols, no logos, no captions, no subtitles, no interface labels and no watermarks anywhere in the frame. No human faces. No dialogue, no voice-over.
```

### scene_04 · Phase 2 — 4-Direction Reframing & Disk-Safe Rolling Crawl

Save as `veo_clips/scene_04.mp4` · extend mode `pingpong` · covers a 17.1 s scene

```text
A glowing glass sphere floats in the centre-left. It opens like a flower and projects four rectangular frosted-glass screens around itself in a cross formation, each showing a different simple stylized view: a road ahead, a helmeted rider, a mountain landscape, a forest. A thin line of scanning light sweeps across the four screens; two of them glow bright cyan and grow slightly while the other two dim. In the background a slow conveyor carries amber glass cubes through a glowing ring gate a few at a time, and each small group emerges as a compact cyan crystal. Camera: slow push-in. The main subject sits in the centre-left of the frame; the right third of the frame stays dark, calm, softly out of focus and uncluttered. Stylized 3D motion-graphics animation with a premium dark-mode look: a deep midnight-navy void with a faint horizon glow, soft volumetric light, frosted-glass translucent panels with thin glowing edges, and smooth rounded matte shapes in the friendly simplified style of a science-explainer cartoon, lit like a high-end product keynote. Limited palette of electric cyan, warm amber and soft violet on near-black navy. Shallow depth of field, a few slow floating dust particles, one slow smooth continuous camera move, 16:9 widescreen. Absolutely no text, no letters, no numbers, no symbols, no logos, no captions, no subtitles, no interface labels and no watermarks anywhere in the frame. No human faces. No dialogue, no voice-over.
```

### scene_05 · Phase 3 — Local Whisper ASR + Qwen3-VL-4B Visual Grounding

Save as `veo_clips/scene_05.mp4` · extend mode `pingpong` · covers a 19.9 s scene

```text
On the left, a flowing ribbon of audio waveform passes through a glowing glass ring and comes out as a neat row of small blank rounded glass tiles. In the centre, a large translucent glass camera-lens orb with a mechanical iris hovers over a horizontal strip of film frames. A soft violet scanning beam from the orb sweeps each frame in turn, and from every scanned frame a small blank glowing coloured pill-shaped tag pops up. Thin threads of light connect the tags to one another, forming a growing constellation of nodes above the strip. Camera: slow glide from left to right. The main subject sits in the centre-left of the frame; the right third of the frame stays dark, calm, softly out of focus and uncluttered. Stylized 3D motion-graphics animation with a premium dark-mode look: a deep midnight-navy void with a faint horizon glow, soft volumetric light, frosted-glass translucent panels with thin glowing edges, and smooth rounded matte shapes in the friendly simplified style of a science-explainer cartoon, lit like a high-end product keynote. Limited palette of electric cyan, warm amber and soft violet on near-black navy. Shallow depth of field, a few slow floating dust particles, one slow smooth continuous camera move, 16:9 widescreen. Absolutely no text, no letters, no numbers, no symbols, no logos, no captions, no subtitles, no interface labels and no watermarks anywhere in the frame. No human faces. No dialogue, no voice-over.
```

### scene_06 · Phase 4 — Declarative Story Compiler & Human-in-the-Loop Direction

Save as `veo_clips/scene_06.mp4` · extend mode `pingpong` · covers a 19.0 s scene

```text
A sheet of frosted glass covered in soft blank horizontal bars of light floats above a dark glass desk. One by one the bars peel off the sheet, flow downward and turn into small film-frame blocks on a long glowing timeline track. A small rounded robot arm arranges the blocks in a row. A warm amber stylized gloved hand enters from the left, gently slides one block to a new position and taps it; the whole row then snaps into perfect alignment on an evenly spaced grid of light, with a soft pulse travelling along the track. Camera: slow overhead-to-eye-level arc. The main subject sits in the centre-left of the frame; the right third of the frame stays dark, calm, softly out of focus and uncluttered. Stylized 3D motion-graphics animation with a premium dark-mode look: a deep midnight-navy void with a faint horizon glow, soft volumetric light, frosted-glass translucent panels with thin glowing edges, and smooth rounded matte shapes in the friendly simplified style of a science-explainer cartoon, lit like a high-end product keynote. Limited palette of electric cyan, warm amber and soft violet on near-black navy. Shallow depth of field, a few slow floating dust particles, one slow smooth continuous camera move, 16:9 widescreen. Absolutely no text, no letters, no numbers, no symbols, no logos, no captions, no subtitles, no interface labels and no watermarks anywhere in the frame. No human faces. No dialogue, no voice-over.
```

### scene_07 · Phase 5 — Local 1.10x Voice Cloning + -14.0 LUFS Audio Mastering

Save as `veo_clips/scene_07.mp4` · extend mode `pingpong` · covers a 17.7 s scene

```text
A frosted-glass studio microphone stands in the centre-left. A warm amber waveform ribbon flows in from the left and enters a glowing violet cube made of a fine lattice of connected nodes. From the far side of the cube an identically shaped cyan waveform ribbon flows out, mirroring the amber one pulse for pulse. Six small differently coloured orbs orbit the cube in a slow ring. Along the bottom of the frame a wide bed of soft equalizer bars gently dips each time the cyan ribbon pulses and rises again in between, while a thin horizontal line above the bars settles perfectly steady. Camera: slow push-in. The main subject sits in the centre-left of the frame; the right third of the frame stays dark, calm, softly out of focus and uncluttered. Stylized 3D motion-graphics animation with a premium dark-mode look: a deep midnight-navy void with a faint horizon glow, soft volumetric light, frosted-glass translucent panels with thin glowing edges, and smooth rounded matte shapes in the friendly simplified style of a science-explainer cartoon, lit like a high-end product keynote. Limited palette of electric cyan, warm amber and soft violet on near-black navy. Shallow depth of field, a few slow floating dust particles, one slow smooth continuous camera move, 16:9 widescreen. Absolutely no text, no letters, no numbers, no symbols, no logos, no captions, no subtitles, no interface labels and no watermarks anywhere in the frame. No human faces. No dialogue, no voice-over.
```

### scene_08 · Phase 6 — 3 Fail-Closed Quality Gates

Save as `veo_clips/scene_08.mp4` · extend mode `hold` · covers a 23.4 s scene

```text
A glowing strip of film glides along a track of light toward three tall frosted-glass gate arches standing in a row in the void. The strip passes through the first arch, which flashes a calm cyan. It passes through the second arch, which also flashes cyan. As it reaches the third arch, a coral-red barrier of light closes across the opening; the film strip stops just in front of it and eases gently backward, and the barrier keeps glowing steadily. Camera: slow sideways tracking shot following the film strip, ending still on the third arch. The main subject sits in the centre-left of the frame; the right third of the frame stays dark, calm, softly out of focus and uncluttered. Stylized 3D motion-graphics animation with a premium dark-mode look: a deep midnight-navy void with a faint horizon glow, soft volumetric light, frosted-glass translucent panels with thin glowing edges, and smooth rounded matte shapes in the friendly simplified style of a science-explainer cartoon, lit like a high-end product keynote. Limited palette of electric cyan, warm amber and soft violet on near-black navy. Shallow depth of field, a few slow floating dust particles, one slow smooth continuous camera move, 16:9 widescreen. Absolutely no text, no letters, no numbers, no symbols, no logos, no captions, no subtitles, no interface labels and no watermarks anywhere in the frame. No human faces. No dialogue, no voice-over.
```

### scene_09 · Finale — From Raw 200 GB to Cinema (the film)

Save as `veo_clips/scene_09.mp4` · extend mode `hold` · covers a 15.6 s scene

```text
A chaotic cloud of hundreds of glowing amber glass cubes swirls into a vortex and pours through a bright ring of light. On the other side the stream condenses into a single elegant floating widescreen cinema screen made of frosted glass, showing a stylized sunrise over a winding mountain road with a tiny motorcycle riding along it. Six small glowing glass tiles slide into a neat row beneath the screen. Warm light blooms outward from the screen. Camera: slow pull-back that ends on a calm, steady view of the finished screen. The main subject sits in the centre-left of the frame; the right third of the frame stays dark, calm, softly out of focus and uncluttered. Stylized 3D motion-graphics animation with a premium dark-mode look: a deep midnight-navy void with a faint horizon glow, soft volumetric light, frosted-glass translucent panels with thin glowing edges, and smooth rounded matte shapes in the friendly simplified style of a science-explainer cartoon, lit like a high-end product keynote. Limited palette of electric cyan, warm amber and soft violet on near-black navy. Shallow depth of field, a few slow floating dust particles, one slow smooth continuous camera move, 16:9 widescreen. Absolutely no text, no letters, no numbers, no symbols, no logos, no captions, no subtitles, no interface labels and no watermarks anywhere in the frame. No human faces. No dialogue, no voice-over.
```

### scene_10 · Finale — From Raw 200 GB to Cinema (the bill)

Save as `veo_clips/scene_10.mp4` · extend mode `hold` · covers a 22.4 s scene

```text
A slim silver laptop sits alone on a dark reflective floor, lid open and softly glowing, with a small frosted-glass cinema screen showing a sunrise floating just above it. Far in the background a translucent cloud shape fades and powers down to darkness. Beside the laptop a small rounded external hard drive begins to glow warm amber from within, light leaking from its seams, and tiny glowing particles rise slowly from it. Camera: very slow push-in, ending on a calm, balanced, premium hero composition with generous dark empty space above. The main subject sits in the centre-left of the frame; the right third of the frame stays dark, calm, softly out of focus and uncluttered. Stylized 3D motion-graphics animation with a premium dark-mode look: a deep midnight-navy void with a faint horizon glow, soft volumetric light, frosted-glass translucent panels with thin glowing edges, and smooth rounded matte shapes in the friendly simplified style of a science-explainer cartoon, lit like a high-end product keynote. Limited palette of electric cyan, warm amber and soft violet on near-black navy. Shallow depth of field, a few slow floating dust particles, one slow smooth continuous camera move, 16:9 widescreen. Absolutely no text, no letters, no numbers, no symbols, no logos, no captions, no subtitles, no interface labels and no watermarks anywhere in the frame. No human faces. No dialogue, no voice-over.
```

---

## 5. Stitching, Audio and Motion-Overlay Spec

```mermaid
flowchart LR
    Y["explainer_plan.yaml"] --> T["Narration\nQwen3-TTS 1.10x Vishnu\n10 cached WAVs"]
    T --> TL["Timeline\nscene = lead-in + voice + tail"]
    V["veo_clips/scene_NN.mp4\n(or fallback card)"] --> SC["10 scene renders\nPillow overlays + FFmpeg"]
    TL --> SC
    TL --> AU["Audio master\nvoice + ducked BGM + whoosh\n2-pass loudnorm -14.0 LUFS"]
    SC --> F["xfade dissolves\nh264_videotoolbox"]
    AU --> F
    F --> Q["QA gates\n+ build_report.json + .srt"]
```

### Timeline
- Scene length = `lead_in` + measured narration + `tail`, snapped to the 30 fps grid. Defaults: lead-in `0.6 s`, tail `1.1 s` (which contains the `0.5 s` dissolve). Scene 1 leads in for `1.2 s` so the music lands first; scene 10 tails for `3.0 s`.
- Every overlay time in the YAML is a fraction of that scene's narration (`at: 0.0` first word, `1.0` last word), so callouts stay locked to the voice if a line is re-written or re-synthesized.

### Picture plates (8 s Veo clip → ~19 s scene)
- Each clip is normalized once to `1920×1080` `30 fps` (Lanczos scale, centre crop) and cached.
- `extend: pingpong` (scenes 1–7): forward then reversed, looped seamlessly. Those prompts use continuous, reversible motion.
- `extend: hold` (scenes 8–10): plays once and holds the last frame, because a gate closing or a screen forming must not run backwards.
- A clip longer than its scene is simply trimmed, so a longer Flow "extend" take also works. `veo_speed` and `motion_interpolation` in the YAML give slow motion and 24→30 fps interpolation if a plate judders.
- **No clip yet:** an animated fallback card (drifting dark gradient, soft accent glow, faint grid, and an `ANIMATIC PLATE` strip describing the intended shot).

### Motion overlays (Pillow PNGs, animated by FFmpeg `fade` + eased `overlay` expressions)
| Layer | Content | Motion |
|---|---|---|
| HUD | brand, `NN / 10` counter, 10-node pipeline rail, top and bottom legibility gradients | present from frame 1; the rail's active node cross-dissolves at each scene change |
| Phase badge | accent pill (`PHASE 3 / 6`) + topic | slides in from the left at `0.25 s` |
| Headline | 62 px bold + subline with accent tick | rises 26 px with a `0.5 s` fade at `0.55 s` (scene 10: on "This is MomentIQ") |
| Stat card | `200.66 GB`, `18:43 min`, `$0.00` | 1.3 s eased count-up as an image sequence, timed to the spoken number |
| Callouts | mono tag pill, title, one-line detail on a glass card | staggered rise-and-fade in the right column, each on its narration cue |
| Scrim | full-frame dim, deeper on the right | fades in `0.3 s` before the first callout |

Only dissolves are used between scenes, because the HUD is baked into each scene and a slide or wipe would drag it across the frame.

### Audio
- **Voice:** each line high-passed at 70 Hz, lightly compressed (2:1), placed at its scene start + lead-in.
- **Music:** `library: assets/music_library/highway_ride_pulse_108bpm.wav`, looped, levelled to `-21.0 LUFS` in the gaps, ducked by `sidechaincompress` keyed from the voice (threshold `0.03`, ratio `8:1`, attack `20 ms`, release `600 ms`, about 10 dB of dip), `1.0 s` fade-in, `2.4 s` fade-out. Any file dropped into `bgm/` replaces it; with no music file at all the stitcher synthesizes a 112 BPM bed.
- **Transitions:** a soft pink-noise whoosh at `-21 dB` under every dissolve.
- **Master:** two-pass linear EBU R128 `loudnorm` to `-14.0 LUFS`, `-1.5 dBTP`, 48 kHz. Measured on this build: master `-14.05 LUFS`, final MP4 `-14.05 LUFS` / `-1.31 dBTP`.

### Encode and QA
- Scenes: `h264_videotoolbox` `20M` intermediates, cached by content hash. Final: `xfade=fade` chain, `h264_videotoolbox` `12M` High profile, BT.709 tags, AAC 192 kbps, `+faststart`.
- The build **fails closed** (exit code 2) if: video is not H.264 `1920×1080` `30 fps`; duration drifts more than `0.25 s` from the timeline; loudness is outside `-14.0 ± 0.6 LUFS`; true peak is above `-0.5 dBTP`; runtime leaves the `150–210 s` window; any narration line did not come from `qwen3_1.7b_vishnu_1.1x*`; free disk is under `10 GiB`; or `--require-veo` is set and a clip is missing.
- Outputs: the MP4, a sentence-level `.srt`, `narration/scene_NN.wav`, and `build_report.json` (which scenes are Veo and which are fallback, per-line engine, WPM and clarity).

---

## 6. Run It

```bash
cd /Users/vishnunarayanvenugopal/Desktop/VidX
uv run python projects/momentiq_tech_explainer/assemble_explainer.py --export-prompts   # refresh veo_prompts.md
uv run python projects/momentiq_tech_explainer/assemble_explainer.py --plan-only        # timing table only
uv run python projects/momentiq_tech_explainer/assemble_explainer.py --vo draft         # quick test with macOS `say` -> *_DRAFT.mp4
uv run python projects/momentiq_tech_explainer/assemble_explainer.py                    # real voice, uses whatever clips exist
uv run python projects/momentiq_tech_explainer/assemble_explainer.py --require-veo      # publishable build: all 10 clips required
```

Narration is cached, so a re-run after dropping in clips takes about a minute and a half. A full cold build with synthesis took about nine minutes on this machine.

---

## 7. Confirm Before Publishing

1. **"Our first full cut scored 4.46 against a 4.7 bar. Rejected."** True as read from `v090_full_film_gate_summary.json` at about 08:00 IST today. That file was overwritten at 08:07 by a re-run that scored `4.63` (still below the bar, one framing failure left in visual grounding). If v0.9.1 passes before you publish, the line still holds as history, but you may want a closing callout that says so.
2. **Scene 9 numbers** (`18:43`, `179` shots, `8 min 50 s` render, `1.8 GB`) describe the v0.9.0 render. Update `explainer_plan.yaml` if v0.9.1 changes them.
3. **"A clone of my voice, trained on this laptop."** The QLoRA adapter and its metadata are local, but I could not verify where the training run happened. If it was not on this machine, change "trained" to "running".
4. **"`$0.00` cloud compute"** refers to the documentary pipeline (79 ledger rows, all `0.0`). The explainer's own Veo plates are cloud-generated on free Flow credits; the narration never claims otherwise, but keep that distinction in the video description.
5. **Music:** the default bed is the repo's own generated `highway_ride_pulse_108bpm.wav`, which I could not audition. If it does not feel like an upbeat tech-explainer track, drop a licensed one into `bgm/`.
6. **Listen once.** The lines passed the Whisper clarity check (`0.77`–`0.97`), but nobody has heard how the voice says `Qwen three V L`, `LUFS` or `Moment I Q`.

The full fact ledger, with a source file for every number spoken or shown, is at the bottom of `explainer_plan.yaml`.
