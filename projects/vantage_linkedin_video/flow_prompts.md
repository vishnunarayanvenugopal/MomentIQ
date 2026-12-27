# Google Flow prompts: Vantage LinkedIn video (20 plates)

Source of truth: `plan.yaml` (`flow:` section). This file is the copy-paste version for the browser agent.

## Settings

- Tool: Google Flow, https://labs.google/fx/tools/flow (signed in with the Google AI Ultra account).
- Mode: **Text to Video**. Aspect ratio: **16:9 landscape**. Clip length: **8 s**.
- Default model: **Veo 3.1 Lite** (5 credits per clip), **2 outputs per prompt**.
- Hero scenes (01, 09, 14, 16): also generate **1 output on Omni 1.2 Flash** (24 credits) and keep whichever take is best.
- Download each accepted take as **1080p MP4** (the upscaled download if Flow offers one at no extra credit cost; otherwise the original, the assembler scales it).
- The assembler discards Flow's audio. All typography is added locally, so **reject any take that shows text, letters, digits, logos, a screen or a human face**.

## Credit plan (about 9,000 available)

| Item | Clips | Credits |
|---|---|---|
| 20 scenes x 2 takes on Veo 3.1 Lite | 40 | 200 |
| 4 hero scenes x 1 take on Omni 1.2 Flash | 4 | 96 |
| Re-roll reserve (Veo 3.1 Lite only) | up to 40 | up to 200 |
| **Planned total / hard cap** | | **296 / 700** |

Stop and report if the running total reaches 700 credits. Never re-roll on Omni 1.2 Flash.

## Steps for the browser agent

1. Open Flow and create a new project named `Vantage LinkedIn plates`.
2. In the prompt box settings choose Text to Video, 16:9, the model named for the scene, and the number of outputs named for the scene. If a label differs from the one written here, pick the closest equivalent and note the real label in the manifest.
3. Work in tier order: all **P0** scenes first (01, 09, 12, 14, 16, 19), then **P1** (02, 06, 08, 10, 11, 13, 18, 20), then **P2** (03, 04, 05, 07, 15, 17).
4. For each scene: paste the whole prompt from the code block exactly as written (each prompt is a single line), generate, and wait for every output to finish.
5. Review each take against the acceptance list below. Pick the best accepted take. If none passes, generate again on Veo 3.1 Lite (at most 3 re-rolls per scene).
6. Download the chosen take as 1080p MP4 and save it as `flow_clips/scene_NN.mp4` inside `/Users/vishnunarayanvenugopal/Desktop/VidX/projects/vantage_linkedin_video/`. For hero scenes, also save the runner-up (if it passes) as `flow_clips/takes/scene_NN_b.mp4`.
7. After each scene, append an entry to `flow_clips/flow_manifest.json` (schema below) and update the running credit total.
8. If a scene still fails after 3 re-rolls, do not keep trying: record `"status": "substituted"` and move on. The assembler uses the substitution table at the end of this file.
9. When all 20 are done, report: credits spent, scenes substituted, and any label that differed from this file.

## Acceptance list (every take)

- 8 s long, 16:9, one continuous shot with no cut.
- No text, letters, digits, symbols, logos, screens or user-interface elements anywhere in the frame.
- No human face. Hands are allowed only where the prompt asks for one, with five natural fingers and no morphing.
- The described action happens, in the described order, at roughly the described times (within 1 second).
- The look matches the style lock: bright off-white set, matte white blocks, indigo-violet accent, soft daylight. Scene 13 is the only night scene and must still be clearly visible, not dark.
- The blocks have no studs and no brand marks.
- No flicker, warping or objects popping in and out.

## Manifest schema: `flow_clips/flow_manifest.json`

```json
{
  "credits_spent": 0,
  "scenes": [
    {"scene": 1, "file": "flow_clips/scene_01.mp4", "status": "accepted", "model": "Veo 3.1 Lite",
     "takes_generated": 2, "rerolls": 0, "credits": 10, "runner_up": "flow_clips/takes/scene_01_b.mp4",
     "reject_reasons": [], "notes": ""}
  ]
}
```

`status` is one of `accepted` or `substituted`.

## Shared prompt parts (already included in every prompt below)

**Style lock (prefix):** Miniature tabletop workshop, macro product-photography look, 90mm macro lens. A bright, airy set with a seamless warm off-white surface and backdrop. Everything is built from smooth matte white modular building blocks with softly rounded edges and no studs. One accent colour: saturated indigo-violet. One secondary accent: soft mint green, used sparingly. Soft natural daylight from the upper left, gentle long shadows, shallow depth of field, subtle film grain. Calm, precise, handcrafted, premium. Slow, smooth, stabilised camera movement.

**Negative (suffix):** No text, no letters, no numbers, no symbols, no logos, no screens, no user interfaces, no human faces. One continuous shot, no cuts.

---

## scene_01: workshop_hook

- Tier: **P0** · hero · Model: Veo 3.1 Lite x 2 takes, plus Omni 1.2 Flash x 1 take
- Save as `flow_clips/scene_01.mp4`
- Plays under g01 (L01): "Everyone is building AI agents for work. I built one for my own life." · overlay T01

```text
Miniature tabletop workshop, macro product-photography look, 90mm macro lens. A bright, airy set with a seamless warm off-white surface and backdrop. Everything is built from smooth matte white modular building blocks with softly rounded edges and no studs. One accent colour: saturated indigo-violet. One secondary accent: soft mint green, used sparingly. Soft natural daylight from the upper left, gentle long shadows, shallow depth of field, subtle film grain. Calm, precise, handcrafted, premium. Slow, smooth, stabilised camera movement. A wide establishing shot of a tidy workbench covered with hundreds of identical matte white blocks sorted in neat rows. In the centre stands a small half-built structure of white blocks. Beside it stands a small white desktop robot arm with rounded joints, a two-finger gripper and a thin glowing indigo-violet ring around its wrist, the ring softly pulsing. A natural adult human hand with a plain charcoal knit sleeve enters from the right and sets a single indigo-violet block on top of the structure; as it touches, a soft ripple of violet light travels through the whole structure. Camera: slow push-in from wide to medium. Timing: the hand enters at 1.5 seconds, the block is placed by 3.5 seconds, then the ripple and a gentle hold to the end. No text, no letters, no numbers, no symbols, no logos, no screens, no user interfaces, no human faces. One continuous shot, no cuts.
```

## scene_02: shapes_get_subjects

- Tier: **P1** · Model: Veo 3.1 Lite x 2 takes
- Save as `flow_clips/scene_02.mp4`
- Plays under g02 (L02): "It's called Vantage. It runs on one rule." · overlay T02
- Plays under g07 (L07): "So here's the architecture." · overlay T05

```text
Miniature tabletop workshop, macro product-photography look, 90mm macro lens. A bright, airy set with a seamless warm off-white surface and backdrop. Everything is built from smooth matte white modular building blocks with softly rounded edges and no studs. One accent colour: saturated indigo-violet. One secondary accent: soft mint green, used sparingly. Soft natural daylight from the upper left, gentle long shadows, shallow depth of field, subtle film grain. Calm, precise, handcrafted, premium. Slow, smooth, stabilised camera movement. A straight line of eight identical blank matte white blocks on the off-white surface. One after another, from left to right, each block fills from within with a different soft colour of light (violet, mint, warm amber, coral, sky blue) as if liquid light were being poured into it, while its shape stays exactly the same. Camera: slow lateral dolly from left to right, following the colour. Timing: the first block lights at 0.5 seconds, then one more block about every second, still continuing at the end of the shot. No text, no letters, no numbers, no symbols, no logos, no screens, no user interfaces, no human faces. One continuous shot, no cuts.
```

## scene_03: silos_jars

- Tier: **P2** · Model: Veo 3.1 Lite x 2 takes
- Save as `flow_clips/scene_03.mp4`
- Plays under g04 (L04): "Most personal apps hardcode one subject. Calories. Money. Habits." · overlay T03

```text
Miniature tabletop workshop, macro product-photography look, 90mm macro lens. A bright, airy set with a seamless warm off-white surface and backdrop. Everything is built from smooth matte white modular building blocks with softly rounded edges and no studs. One accent colour: saturated indigo-violet. One secondary accent: soft mint green, used sparingly. Soft natural daylight from the upper left, gentle long shadows, shallow depth of field, subtle film grain. Calm, precise, handcrafted, premium. Slow, smooth, stabilised camera movement. A long white shelf holding seven sealed clear glass jars in a row. Each jar contains a small cluster of matte blocks in one single colour: one jar all coral, one all amber, one all sky blue, one all mint. The lids are closed and nothing connects the jars. Fine dust motes drift in the light. Camera: slow lateral dolly along the shelf at jar height with gentle parallax. Mood: tidy but lonely. No text, no letters, no numbers, no symbols, no logos, no screens, no user interfaces, no human faces. One continuous shot, no cuts.
```

## scene_04: bluff_ghost

- Tier: **P2** · Model: Veo 3.1 Lite x 2 takes
- Save as `flow_clips/scene_04.mp4`
- Plays under g05 (L05): "Most assistants just talk. They guess your numbers. They say “saved” when nothing was." · overlay T04

```text
Miniature tabletop workshop, macro product-photography look, 90mm macro lens. A bright, airy set with a seamless warm off-white surface and backdrop. Everything is built from smooth matte white modular building blocks with softly rounded edges and no studs. One accent colour: saturated indigo-violet. One secondary accent: soft mint green, used sparingly. Soft natural daylight from the upper left, gentle long shadows, shallow depth of field, subtle film grain. Calm, precise, handcrafted, premium. Slow, smooth, stabilised camera movement. Close-up of a white tray with one empty square slot. A small white desktop robot arm with rounded joints, a two-finger gripper and a thin glowing indigo-violet ring around its wrist moves over the slot and mimes placing a block: a faint translucent violet outline of a block flickers into the slot for a moment, then dissolves into fine sparkling dust and drifts away, leaving the slot empty. The wrist ring blinks confidently, as if the job were done. Camera: locked-off close-up with a very slow push-in. Timing: the outline appears at 2 seconds and has dissolved by 4.5 seconds; the slot stays clearly empty to the end. No text, no letters, no numbers, no symbols, no logos, no screens, no user interfaces, no human faces. One continuous shot, no cuts.
```

## scene_05: own_box_key

- Tier: **P2** · Model: Veo 3.1 Lite x 2 takes
- Save as `flow_clips/scene_05.mp4`
- Plays under g06 (L06): "I wanted an agent I own. One that can't bluff about what it did."
- Plays under g20 (L21): "Trust here is architecture. Not a promise." · overlay T08

```text
Miniature tabletop workshop, macro product-photography look, 90mm macro lens. A bright, airy set with a seamless warm off-white surface and backdrop. Everything is built from smooth matte white modular building blocks with softly rounded edges and no studs. One accent colour: saturated indigo-violet. One secondary accent: soft mint green, used sparingly. Soft natural daylight from the upper left, gentle long shadows, shallow depth of field, subtle film grain. Calm, precise, handcrafted, premium. Slow, smooth, stabilised camera movement. A small handcrafted light-wood box with a simple brass lock sits on the off-white surface. A natural adult human hand with a plain charcoal knit sleeve lifts the lid: inside, neatly arranged matte white and indigo-violet blocks glow softly. Then the hand gently closes the lid and turns a small brass key in the lock, and a tiny mint-green light beside the lock turns on. Camera: slow arc from the front to a three-quarter view. Timing: the lid opens between 0.5 and 2.5 seconds, the lid is closed by 5 seconds, the key turns at 6 seconds, then hold. No text, no letters, no numbers, no symbols, no logos, no screens, no user interfaces, no human faces. One continuous shot, no cuts.
```

## scene_06: ribbons_converge

- Tier: **P1** · Model: Veo 3.1 Lite x 2 takes
- Save as `flow_clips/scene_06.mp4`
- Plays under g08 (L08): "Web, voice, Telegram, Siri and Alexa all hit one TypeScript runtime, on one Postgres database."
- Plays under g08 (L08): "Web, voice, Telegram, Siri and Alexa all hit one TypeScript runtime, on one Postgres database." · overlay AD01a
- Plays under g08 (L08): "Web, voice, Telegram, Siri and Alexa all hit one TypeScript runtime, on one Postgres database." · overlay AD01b

```text
Miniature tabletop workshop, macro product-photography look, 90mm macro lens. A bright, airy set with a seamless warm off-white surface and backdrop. Everything is built from smooth matte white modular building blocks with softly rounded edges and no studs. One accent colour: saturated indigo-violet. One secondary accent: soft mint green, used sparingly. Soft natural daylight from the upper left, gentle long shadows, shallow depth of field, subtle film grain. Calm, precise, handcrafted, premium. Slow, smooth, stabilised camera movement. Five thin glowing ribbons of light (violet, mint, amber, coral and sky blue) fly in from different edges of the frame, curving gracefully just above the off-white surface, and all flow into one white hub structure made of blocks that stands on a round indigo-violet base plate. With each ribbon that arrives the hub glows a little brighter. Camera: slow descending crane move that ends on a centred, balanced composition of the hub and its base plate. Timing: the first ribbon arrives at 1 second, all five are connected by 5 seconds, then steady gentle pulses of light to the end. No text, no letters, no numbers, no symbols, no logos, no screens, no user interfaces, no human faces. One continuous shot, no cuts.
```

## scene_07: five_shapes

- Tier: **P2** · Model: Veo 3.1 Lite x 2 takes
- Save as `flow_clips/scene_07.mp4`
- Plays under g09 (L09): "That runtime only knows shapes. A table. A field. A goal. A formula. A chart block." · overlay PC01

```text
Miniature tabletop workshop, macro product-photography look, 90mm macro lens. A bright, airy set with a seamless warm off-white surface and backdrop. Everything is built from smooth matte white modular building blocks with softly rounded edges and no studs. One accent colour: saturated indigo-violet. One secondary accent: soft mint green, used sparingly. Soft natural daylight from the upper left, gentle long shadows, shallow depth of field, subtle film grain. Calm, precise, handcrafted, premium. Slow, smooth, stabilised camera movement. Five small white pedestals in a row, each presenting one simple matte white form: a flat square tile, a long bar, a ring, a cube and an arch. Each form rotates slowly in place. A soft violet light sweeps across them from left to right, briefly outlining each shape. Camera: slow lateral dolly at eye level with shallow depth of field, each shape passing through focus in turn. No text, no letters, no numbers, no symbols, no logos, no screens, no user interfaces, no human faces. One continuous shot, no cuts.
```

## scene_08: dashboard_wall

- Tier: **P1** · Model: Veo 3.1 Lite x 2 takes
- Save as `flow_clips/scene_08.mp4`
- Plays under g10 (L10): "379 reusable blocks. And an engine that isn't allowed to know what I track." · overlay PC02

```text
Miniature tabletop workshop, macro product-photography look, 90mm macro lens. A bright, airy set with a seamless warm off-white surface and backdrop. Everything is built from smooth matte white modular building blocks with softly rounded edges and no studs. One accent colour: saturated indigo-violet. One secondary accent: soft mint green, used sparingly. Soft natural daylight from the upper left, gentle long shadows, shallow depth of field, subtle film grain. Calm, precise, handcrafted, premium. Slow, smooth, stabilised camera movement. Dozens of matte white and indigo-violet blocks slide across the surface and rise up, snapping into place on an upright white panel to form an abstract dashboard made only of blocks: a row of bar-chart columns of different heights, a ring shape, and a stepped ascending line. Each block lands with a tiny bounce. Camera: slow push-in, straight on. Timing: the first blocks land at 0.5 seconds, the dashboard is complete by 5.5 seconds, then a soft violet pulse runs across it to the end. No text, no letters, no numbers, no symbols, no logos, no screens, no user interfaces, no human faces. One continuous shot, no cuts.
```

## scene_09: ghost_block_yes

- Tier: **P0** · hero · Model: Veo 3.1 Lite x 2 takes, plus Omni 1.2 Flash x 1 take
- Save as `flow_clips/scene_09.mp4`
- Plays under g12 (L12, L13): "The model never writes code. Never SQL. It only proposes data." / "I say yes once, and it's stored." · overlay T06
- Plays under g12 (L12, L13): "The model never writes code. Never SQL. It only proposes data." / "I say yes once, and it's stored." · overlay PC03

```text
Miniature tabletop workshop, macro product-photography look, 90mm macro lens. A bright, airy set with a seamless warm off-white surface and backdrop. Everything is built from smooth matte white modular building blocks with softly rounded edges and no studs. One accent colour: saturated indigo-violet. One secondary accent: soft mint green, used sparingly. Soft natural daylight from the upper left, gentle long shadows, shallow depth of field, subtle film grain. Calm, precise, handcrafted, premium. Slow, smooth, stabilised camera movement. Medium close-up of a small structure of matte white blocks with one gap in it. A small white desktop robot arm with rounded joints, a two-finger gripper and a thin glowing indigo-violet ring around its wrist carefully lowers a translucent, softly glowing violet outline of a block into the gap, a proposal that is not yet real, and withdraws. Beside the structure sits one round mint-green button. A natural adult human hand with a plain charcoal knit sleeve enters from the right and presses the button once with the index finger. Instantly the translucent outline becomes a solid matte white block that seats with a small click, and a ring of mint light pulses outward. Camera: locked-off with a very slow push-in. Timing: the translucent block is in place by 3 seconds, the finger presses at 5 seconds, the block is solid and the pulse fires by 6 seconds, then hold. No text, no letters, no numbers, no symbols, no logos, no screens, no user interfaces, no human faces. One continuous shot, no cuts.
```

## scene_10: marble_engine

- Tier: **P1** · Model: Veo 3.1 Lite x 2 takes
- Save as `flow_clips/scene_10.mp4`
- Plays under g13 (L14): "It never does the math either. A deterministic engine computes every number I see." · overlay PC04

```text
Miniature tabletop workshop, macro product-photography look, 90mm macro lens. A bright, airy set with a seamless warm off-white surface and backdrop. Everything is built from smooth matte white modular building blocks with softly rounded edges and no studs. One accent colour: saturated indigo-violet. One secondary accent: soft mint green, used sparingly. Soft natural daylight from the upper left, gentle long shadows, shallow depth of field, subtle film grain. Calm, precise, handcrafted, premium. Slow, smooth, stabilised camera movement. A precise marble run built from matte white blocks: small polished indigo-violet glass marbles roll down a track, through a spiral, across a tiny see-saw, and drop one by one into a row of clear tubes, filling them to different heights. The mechanism is purely mechanical, exact and satisfying. At the side stands a small white desktop robot arm with rounded joints and a thin indigo-violet ring around its wrist, idle, the ring dim, only watching. Camera: slow tracking shot following one marble down the run and ending on the tubes. No text, no letters, no numbers, no symbols, no logos, no screens, no user interfaces, no human faces. One continuous shot, no cuts.
```

## scene_11: arm_declares

- Tier: **P1** · Model: Veo 3.1 Lite x 2 takes
- Save as `flow_clips/scene_11.mp4`
- Plays under g14 (L15): "My favourite part. Every turn, the model must declare what it did." · overlay T07
- Plays under g16 (L17): "Chat is not the table." · overlay PC06

```text
Miniature tabletop workshop, macro product-photography look, 90mm macro lens. A bright, airy set with a seamless warm off-white surface and backdrop. Everything is built from smooth matte white modular building blocks with softly rounded edges and no studs. One accent colour: saturated indigo-violet. One secondary accent: soft mint green, used sparingly. Soft natural daylight from the upper left, gentle long shadows, shallow depth of field, subtle film grain. Calm, precise, handcrafted, premium. Slow, smooth, stabilised camera movement. A small white desktop robot arm with rounded joints, a two-finger gripper and a thin glowing indigo-violet ring around its wrist stands at a small white inspection desk, facing the camera. It raises a small blank mint-green card in its gripper and holds it up steadily, as if making a declaration. A soft spotlight warms the card. Behind it, out of focus, a narrow strip of white paper tape slowly feeds out of a small white machine. Camera: slow push-in from medium to close on the raised card. Timing: the card is fully raised by 2.5 seconds and held still until 5.5 seconds, then the arm slowly lowers it. No text, no letters, no numbers, no symbols, no logos, no screens, no user interfaces, no human faces. One continuous shot, no cuts.
```

## scene_12: trace_gate

- Tier: **P0** · Model: Veo 3.1 Lite x 2 takes
- Save as `flow_clips/scene_12.mp4`
- Plays under g15 (L16): "The server checks that against the real tool trace. Claim a save that never happened, and it gets sent back." · overlay PC05

```text
Miniature tabletop workshop, macro product-photography look, 90mm macro lens. A bright, airy set with a seamless warm off-white surface and backdrop. Everything is built from smooth matte white modular building blocks with softly rounded edges and no studs. One accent colour: saturated indigo-violet. One secondary accent: soft mint green, used sparingly. Soft natural daylight from the upper left, gentle long shadows, shallow depth of field, subtle film grain. Calm, precise, handcrafted, premium. Slow, smooth, stabilised camera movement. Macro shot of a narrow white paper tape feeding out of a small white machine; the tape carries a row of small embossed dots, a purely mechanical record. A thin line of violet light scans along the tape and then across a blank mint-green card lying beside it, comparing the two. The scanning light turns amber, and a small white paddle gently slides the card back across the desk toward a small white robot arm waiting at the edge of the frame. Camera: slow lateral macro dolly along the tape that settles on the card. Timing: the scan runs from 1 to 4 seconds, the light turns amber at 4.5 seconds, the card has been pushed back by 6.5 seconds. No text, no letters, no numbers, no symbols, no logos, no screens, no user interfaces, no human faces. One continuous shot, no cuts.
```

## scene_13: night_audit

- Tier: **P1** · Model: Veo 3.1 Lite x 2 takes
- Save as `flow_clips/scene_13.mp4`
- Plays under g18 (L19): "Every night, it audits my data. Rules first. Then one small model call. It flags. I decide." · overlay PC07

```text
Miniature tabletop workshop, macro product-photography look, 90mm macro lens. A bright, airy set with a seamless warm off-white surface and backdrop. Everything is built from smooth matte white modular building blocks with softly rounded edges and no studs. One accent colour: saturated indigo-violet. One secondary accent: soft mint green, used sparingly. Soft natural daylight from the upper left, gentle long shadows, shallow depth of field, subtle film grain. Calm, precise, handcrafted, premium. Slow, smooth, stabilised camera movement. The same workshop at night, in deep blue ambient light, with long rows of matte white blocks on shelves. A tiny rolling lantern robot with a warm glowing light travels slowly along one row, its light passing over each block. It stops at one block and a small amber flag rises beside that block. The lantern rolls on. By the end, the first pale light of dawn begins to warm the backdrop. Camera: slow tracking shot alongside the lantern. Timing: the flag rises at 4 seconds. Night mood, but the whole image stays clearly visible and well exposed. No text, no letters, no numbers, no symbols, no logos, no screens, no user interfaces, no human faces. One continuous shot, no cuts.
```

## scene_14: glass_sandbox

- Tier: **P0** · hero · Model: Veo 3.1 Lite x 2 takes, plus Omni 1.2 Flash x 1 take
- Save as `flow_clips/scene_14.mp4`
- Plays under g21 (L22): "The model runs in a subprocess with an allow-listed environment. My database credentials never reach it." · overlay PC09

```text
Miniature tabletop workshop, macro product-photography look, 90mm macro lens. A bright, airy set with a seamless warm off-white surface and backdrop. Everything is built from smooth matte white modular building blocks with softly rounded edges and no studs. One accent colour: saturated indigo-violet. One secondary accent: soft mint green, used sparingly. Soft natural daylight from the upper left, gentle long shadows, shallow depth of field, subtle film grain. Calm, precise, handcrafted, premium. Slow, smooth, stabilised camera movement. A small white desktop robot arm with rounded joints, a two-finger gripper and a thin glowing indigo-violet ring around its wrist works calmly inside a clear glass cube enclosure, assembling a few white blocks. Outside the glass, on a small hook mounted on a white post, hangs a ring of three brass keys, softly lit. The arm pauses, turns and reaches toward the keys; its gripper meets the glass and stops. It returns to its blocks and carries on working. The keys sway very slightly, untouched. Camera: slow arc around the glass cube with the keys in the foreground passing through focus. Timing: the arm reaches at 3 seconds, touches the glass at 4 seconds, and is back at work by 6 seconds. No text, no letters, no numbers, no symbols, no logos, no screens, no user interfaces, no human faces. One continuous shot, no cuts.
```

## scene_15: one_small_box

- Tier: **P2** · Model: Veo 3.1 Lite x 2 takes
- Save as `flow_clips/scene_15.mp4`
- Plays under g23 (L24): "And it self-hosts on one small VM." · overlay T09

```text
Miniature tabletop workshop, macro product-photography look, 90mm macro lens. A bright, airy set with a seamless warm off-white surface and backdrop. Everything is built from smooth matte white modular building blocks with softly rounded edges and no studs. One accent colour: saturated indigo-violet. One secondary accent: soft mint green, used sparingly. Soft natural daylight from the upper left, gentle long shadows, shallow depth of field, subtle film grain. Calm, precise, handcrafted, premium. Slow, smooth, stabilised camera movement. A single small matte white box, about the size of a paperback book, sits on the tidy off-white workbench beside a small green plant and a plain ceramic mug. One steady indigo-violet light glows on its front. Thin ribbons of violet and mint light flow gently into the back of the box. Morning sunlight moves slowly across the bench. Camera: slow push-in at bench height. Quiet, humble, reliable. No text, no letters, no numbers, no symbols, no logos, no screens, no user interfaces, no human faces. One continuous shot, no cuts.
```

## scene_16: finale_city

- Tier: **P0** · hero · Model: Veo 3.1 Lite x 2 takes, plus Omni 1.2 Flash x 1 take
- Save as `flow_clips/scene_16.mp4`
- Plays under g28 (L29): "Vantage is on my GitHub. Link in the post. Go build yours." · overlay EC01

```text
Miniature tabletop workshop, macro product-photography look, 90mm macro lens. A bright, airy set with a seamless warm off-white surface and backdrop. Everything is built from smooth matte white modular building blocks with softly rounded edges and no studs. One accent colour: saturated indigo-violet. One secondary accent: soft mint green, used sparingly. Soft natural daylight from the upper left, gentle long shadows, shallow depth of field, subtle film grain. Calm, precise, handcrafted, premium. Slow, smooth, stabilised camera movement. A wide reveal of an entire miniature city built from matte white blocks with indigo-violet accents: towers, bridges and terraces covering the workbench, glowing softly from within. Warm sunrise light spreads from the left. In the foreground a natural adult human hand with a plain charcoal knit sleeve places one last violet block on the nearest tower, then withdraws. Beside the city stands a small white desktop robot arm, its indigo-violet wrist ring softly pulsing. Camera: slow pull-back and rise from the tower to the full city, ending on a calm, balanced wide composition with clean empty space in the upper right. Timing: the block is placed by 2.5 seconds; the rest of the shot is the reveal. No text, no letters, no numbers, no symbols, no logos, no screens, no user interfaces, no human faces. One continuous shot, no cuts.
```

## scene_17: morning_tray

- Tier: **P2** · Model: Veo 3.1 Lite x 2 takes
- Save as `flow_clips/scene_17.mp4`
- Plays under g19 (L20): "My morning brief uses no model at all." · overlay PC08

```text
Miniature tabletop workshop, macro product-photography look, 90mm macro lens. A bright, airy set with a seamless warm off-white surface and backdrop. Everything is built from smooth matte white modular building blocks with softly rounded edges and no studs. One accent colour: saturated indigo-violet. One secondary accent: soft mint green, used sparingly. Soft natural daylight from the upper left, gentle long shadows, shallow depth of field, subtle film grain. Calm, precise, handcrafted, premium. Slow, smooth, stabilised camera movement. Early morning light. A small white tray carrying three neatly stacked blocks (white, indigo-violet and mint) glides smoothly across the off-white workbench and comes to rest beside a steaming ceramic mug. Steam curls in the sunlight. In the soft-focus background a small white desktop robot arm stands still and dim, at rest. Camera: slow lateral follow of the tray, then settle. Timing: the tray stops at 4 seconds. No text, no letters, no numbers, no symbols, no logos, no screens, no user interfaces, no human faces. One continuous shot, no cuts.
```

## scene_18: vault_drawers

- Tier: **P1** · Model: Veo 3.1 Lite x 2 takes
- Save as `flow_clips/scene_18.mp4`
- Plays under g22 (L23): "Every workspace sits behind Postgres row-level security. Secrets are sealed with AES-256." · overlay PC10

```text
Miniature tabletop workshop, macro product-photography look, 90mm macro lens. A bright, airy set with a seamless warm off-white surface and backdrop. Everything is built from smooth matte white modular building blocks with softly rounded edges and no studs. One accent colour: saturated indigo-violet. One secondary accent: soft mint green, used sparingly. Soft natural daylight from the upper left, gentle long shadows, shallow depth of field, subtle film grain. Calm, precise, handcrafted, premium. Slow, smooth, stabilised camera movement. A wall of small identical white drawers in a grid, five wide and four high, each with its own tiny brass lock. A natural adult human hand with a plain charcoal knit sleeve enters with a small brass key, unlocks one drawer and slides it open: inside, indigo-violet blocks glow softly. All the other drawers stay closed. The hand closes the drawer again. Camera: slow push-in toward the open drawer, then hold. Timing: the drawer opens at 2.5 seconds and is closed by 6.5 seconds. No text, no letters, no numbers, no symbols, no logos, no screens, no user interfaces, no human faces. One continuous shot, no cuts.
```

## scene_19: gate_test

- Tier: **P0** · Model: Veo 3.1 Lite x 2 takes
- Save as `flow_clips/scene_19.mp4`
- Plays under g25 (L26): "Put a word like “calorie” in the generic engine, and the tests go red." · overlay PC11

```text
Miniature tabletop workshop, macro product-photography look, 90mm macro lens. A bright, airy set with a seamless warm off-white surface and backdrop. Everything is built from smooth matte white modular building blocks with softly rounded edges and no studs. One accent colour: saturated indigo-violet. One secondary accent: soft mint green, used sparingly. Soft natural daylight from the upper left, gentle long shadows, shallow depth of field, subtle film grain. Calm, precise, handcrafted, premium. Slow, smooth, stabilised camera movement. A slow conveyor of identical blank matte white blocks passes under a small white arch with a soft mint-green light on top. One block arrives carrying a bright blank amber paper tag. As it reaches the arch, the arch light turns red, the conveyor pauses, and a small paddle slides the tagged block off the belt into a side tray. The light returns to mint green and the white blocks continue. Camera: three-quarter view with a slow push-in on the arch. Timing: the tagged block enters at 2 seconds, the light turns red at 3.5 seconds, the block is pushed off by 5 seconds, then the belt resumes. No text, no letters, no numbers, no symbols, no logos, no screens, no user interfaces, no human faces. One continuous shot, no cuts.
```

## scene_20: glass_box_reveal

- Tier: **P1** · Model: Veo 3.1 Lite x 2 takes
- Save as `flow_clips/scene_20.mp4`
- Plays under g27 (L28): "A personal agent isn't a chatbot with your data. It's a system you can read, test, and own." · overlay T10

```text
Miniature tabletop workshop, macro product-photography look, 90mm macro lens. A bright, airy set with a seamless warm off-white surface and backdrop. Everything is built from smooth matte white modular building blocks with softly rounded edges and no studs. One accent colour: saturated indigo-violet. One secondary accent: soft mint green, used sparingly. Soft natural daylight from the upper left, gentle long shadows, shallow depth of field, subtle film grain. Calm, precise, handcrafted, premium. Slow, smooth, stabilised camera movement. A compact white machine made of blocks sits under a frosted cover. A natural adult human hand with a plain charcoal knit sleeve lifts the cover away to reveal a clear glass casing: inside, every gear, belt and marble track of the mechanism is visible and gently moving, lit in violet and mint. The hand comes to rest beside it, open and relaxed. Camera: slow push-in toward the visible mechanism. Timing: the cover is lifted away by 3 seconds. No text, no letters, no numbers, no symbols, no logos, no screens, no user interfaces, no human faces. One continuous shot, no cuts.
```

---

## Substitution table (only if a scene fails after 3 re-rolls)

| Failed scene | Use instead | From second |
|---|---|---|
| scene_03 | scene_07 | 3.0 |
| scene_04 | scene_11 | 0.0 |
| scene_05 | scene_18 | 0.0 |
| scene_07 | scene_02 | 0.0 |
| scene_15 | scene_06 | 4.0 |
| scene_17 | scene_01 | 4.0 |
| scene_20 | scene_10 | 0.0 |

Scenes not in this table (01, 02, 06, 08, 09, 10, 11, 12, 13, 14, 16, 18, 19) have no substitute: keep re-rolling within the reserve, and if the reserve runs out, stop and report.
