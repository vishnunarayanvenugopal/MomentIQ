# Google Vids build steps: Vantage LinkedIn video

Source of truth: `plan.yaml` (`vids:` section). This file is the step-by-step version for the browser agent.

Google Vids owns two things in this video:

| Job | What | Who | Output |
|---|---|---|---|
| **A** | Five silent typographic explainer scenes, 12 s each, one 60 s export | browser agent | `vids/vantage_explainer_scenes_1080p.mp4` + `vids/vids_scene_map.json` |
| **B** (optional) | A real 8 to 10 s closing piece to camera, recorded in the Vids studio with the teleprompter | Vishnu, about 3 minutes | `aroll/aroll_close.mp4` |

All paths are relative to `/Users/vishnunarayanvenugopal/Desktop/VidX/projects/vantage_linkedin_video/`.

**Not used, on purpose:** AI avatars, Vids AI voiceover, Vids music, stock footage. The narrator is Vishnu's own cloned voice, added locally. A stock face with a different voice would undercut a founder video, and the earlier lip-synced presenter was rejected for the same reason (`fable_explainer_v2_postmortem.md`).

> The Vids interface changes often and these steps were written without being able to open it. Menu names below are the ones known at the time of writing. Where a label differs, do the closest equivalent that reaches the stated **end state**, and write the real label into `vids_scene_map.json` under `ui_notes`.

---

## Job A: explainer scenes

### A1. Create the project

1. Open https://vids.google.com with the Google AI Ultra account.
2. Start a new video and choose **Help me create** (the Gemini "create a first draft" entry point).
3. Paste this prompt exactly:

```text
Create a 5-scene, 60-second, 16:9 typographic explainer. Each scene is exactly 12 seconds. No presenter, no avatar, no stock footage, no photos, no voiceover, no script narration and no music. Style: minimal, calm, modern software-engineering look with large bold sans-serif text and generous spacing. Colours only: deep navy #0F172A, off-white #F8FAFC, indigo-violet #5B4FD6, light violet #A5B4FC, mint green #10B981, grey #94A3B8. Backgrounds alternate: scene 1 navy, scene 2 off-white, scene 3 navy, scene 4 off-white, scene 5 navy. Text animates in with simple fade-up motions during the first 3 seconds of each scene and then stays on screen; no exit animations. Keep the bottom quarter of every frame empty. Hard cuts between scenes.
Scene 1: two big lines, "Code knows shapes." and "Data knows subjects.", with a small footnote "Vantage · the one rule".
Scene 2: a two-column comparison. Left column "A typical assistant": "Talks about your data", "Guesses the numbers", "Says “saved”". Right column "An agent you own": "Works on stored data", "An engine does the math", "The server checks every claim".
Scene 3: title "A deliberately small agent loop" with three big number tiles: "54" "tools in the registry"; "8" "steps per turn, at most"; "4" "tools in parallel"; footer "propose → check → yes → store".
Scene 4: title "Not everything needs a model" with three cards: "Typed memory" "strengthen · weaken · archive"; "Nightly audit" "rules first, then one model call"; "Morning brief" "zero model calls".
Scene 5: title "How it's built", a line "Node 22 · TypeScript (strict) · PostgreSQL 16 · Vertex AI · MCP", three stats "379 blocks", "156 test files", "11-gate release check, zero tokens", and a footer "AGENTS.md: one rule for people and coding agents".
```

4. If Vids shows an outline first, check it has exactly 5 scenes in the order above, then continue. If it asks for a style or template, pick the plainest text-first one (solid backgrounds, no photo placeholders).
5. Rename the project to `Vantage LinkedIn explainer scenes`.

**End state:** a 16:9 project with exactly 5 scenes.

### A2. Strip everything that is not text

For every scene:

1. Delete any stock video, photo, illustration, icon, sticker or avatar that Vids added.
2. Delete any voiceover and any script text attached to the scene (the script or voiceover panel must be empty).
3. Remove the background music track for the whole video.
4. Set the transition into the scene to **None** (hard cut).

**End state:** the timeline has no audio at all, and each scene contains only a background colour, text, and plain shapes (rectangles or lines).

### A3. Set the exact copy and colours

Replace the text in each scene so it matches the tables below **character for character** (including the middle dots `·`, the arrows `→` and the curly quotes). Delete any text that is not in the table. Nothing may sit in the bottom quarter of the frame.

Colour names: ink `#0F172A`, paper `#F8FAFC`, violet `#5B4FD6`, light violet `#A5B4FC`, mint `#10B981`, grey `#94A3B8`, white `#FFFFFF`.

**Scene V1: background ink**

| Element | Text | Colour | Size and place |
|---|---|---|---|
| Headline 1 | `Code knows shapes.` | white | very large, bold, left-aligned, upper third |
| Headline 2 | `Data knows subjects.` | light violet | same size, directly below headline 1 |
| Footnote | `Vantage · the one rule` | grey | small, below headline 2 |

Animation: headline 1 fades up at about 0.3 s, headline 2 at about 1.4 s, footnote at about 2.2 s.

**Scene V2: background paper**

| Element | Text | Colour | Size and place |
|---|---|---|---|
| Left header | `A typical assistant` | grey | medium, top of left column |
| Left row 1 | `Talks about your data` | ink | large |
| Left row 2 | `Guesses the numbers` | ink | large |
| Left row 3 | `Says “saved”` | ink | large |
| Right header | `An agent you own` | violet | medium, bold, top of right column |
| Right row 1 | `Works on stored data` | ink | large, bold |
| Right row 2 | `An engine does the math` | ink | large, bold |
| Right row 3 | `The server checks every claim` | ink | large, bold |

A thin vertical grey line may separate the columns. Animation: headers at about 0.2 s, then one left-and-right pair of rows at about 0.8 s, 1.4 s and 2.0 s.

**Scene V3: background ink**

| Element | Text | Colour | Size and place |
|---|---|---|---|
| Title | `A deliberately small agent loop` | white | medium, top left |
| Number 1 | `54` | light violet | huge |
| Label 1 | `tools in the registry` | white | small, under number 1 |
| Number 2 | `8` | light violet | huge |
| Label 2 | `steps per turn, at most` | white | small, under number 2 |
| Number 3 | `4` | light violet | huge |
| Label 3 | `tools in parallel` | white | small, under number 3 |
| Footer | `propose → check → yes → store` | mint | medium, under the tiles, still above the bottom quarter |

Animation: title at about 0.2 s, the three tiles at about 0.8 s, 1.4 s and 2.0 s, footer at about 2.6 s.

**Scene V4: background paper**

| Element | Text | Colour | Size and place |
|---|---|---|---|
| Title | `Not everything needs a model` | ink | large, top left |
| Card 1 title | `Typed memory` | violet | medium, bold |
| Card 1 body | `strengthen · weaken · archive` | ink | small |
| Card 2 title | `Nightly audit` | violet | medium, bold |
| Card 2 body | `rules first, then one model call` | ink | small |
| Card 3 title | `Morning brief` | violet | medium, bold |
| Card 3 body | `zero model calls` | ink | small |

Three equal cards in a row (white rectangles with a thin grey border are fine). Animation: title at about 0.2 s, cards at about 0.8 s, 1.5 s and 2.2 s.

**Scene V5: background ink**

| Element | Text | Colour | Size and place |
|---|---|---|---|
| Title | `How it's built` | white | large, top left |
| Stack line | `Node 22 · TypeScript (strict) · PostgreSQL 16 · Vertex AI · MCP` | light violet | medium, one line |
| Stat 1 | `379 blocks` | white | large, bold |
| Stat 2 | `156 test files` | white | large, bold |
| Stat 3 | `11-gate release check, zero tokens` | white | large, bold |
| Footer | `AGENTS.md: one rule for people and coding agents` | mint | small, still above the bottom quarter |

Animation: title at about 0.2 s, stack line at about 0.8 s, stats at about 1.4 s, 1.9 s and 2.4 s, footer at about 2.9 s.

### A4. Set durations

1. Set every scene to **12.0 s** (drag the scene edge in the timeline or type the duration, whichever Vids offers).
2. Confirm the total length reads **1:00**.
3. Play the whole video once. Every entrance animation must have finished by 3 s into its scene, and nothing may animate out.

### A5. Export

1. **File → Download → MP4**, resolution **1080p** (full HD). If Vids offers a frame rate, choose 30 fps.
2. Save the file as `vids/vantage_explainer_scenes_1080p.mp4`.
3. Write `vids/vids_scene_map.json`:

```json
{
  "export_file": "vids/vantage_explainer_scenes_1080p.mp4",
  "scenes": [
    {"id": "V1", "start": 0.0,  "end": 12.0},
    {"id": "V2", "start": 12.0, "end": 24.0},
    {"id": "V3", "start": 24.0, "end": 36.0},
    {"id": "V4", "start": 36.0, "end": 48.0},
    {"id": "V5", "start": 48.0, "end": 60.0}
  ],
  "ui_notes": []
}
```

Use the real start and end times shown in the Vids timeline if they differ from these.

### A6. Acceptance for Job A (the assembler re-checks all of these)

- The file exists, is 1920x1080, and is 60 s long (58 to 62 s accepted).
- It has no audio stream, or a silent one.
- There are exactly 4 hard cuts, each within 0.5 s of a scene boundary in the map. Because backgrounds alternate ink and paper, the assembler finds them by brightness.
- A frame taken 4 s into each scene shows exactly the copy in the tables above, with no other text, no "Untitled", no template placeholder such as "Click to add text", and no image.
- The bottom quarter of every frame is empty background.

If two attempts fail any point, stop and report what Vids produced. Do not improvise different copy.

---

## Job B (optional): real closing piece to camera

This replaces the cloned voice for the last line only. Skip it and the video still builds; the end card then plays over Flow scene 16 with the cloned line.

1. In the same Vids project list, start a new video and open the **recording studio** (Record). Choose camera only, landscape.
2. Paste this into the **teleprompter**:

```text
Vantage is on my GitHub. The link is in the post. Go build yours.
```

3. Recording notes: lens at eye level, about one metre away, facing a window, plain background, look into the lens, speak at normal pace. Record 2 or 3 takes.
4. Keep the best take, trim the dead air at both ends to about 0.3 s, and export **MP4 1080p**.
5. Save it as `aroll/aroll_close.mp4`.

Acceptance: 6 to 12 s long, 1080p landscape, face sharp and well lit, speech clear, no background music.
