# Vantage LinkedIn technical video: complete plan

**Working title:** "I built my own personal AI agent. Here's the architecture."
**Written:** 2026-12-27 by Claude Fable, from a read-only review of `/Users/vishnunarayanvenugopal/Desktop/Vantage` at commit `6e29715`.
**Status:** plan only. Nothing has been generated, voiced or rendered yet.

Files that go with this plan, all in `/Users/vishnunarayanvenugopal/Desktop/VidX/projects/vantage_linkedin_video/`:

| File | What it is |
|---|---|
| `plan.yaml` | Machine-readable source of truth: facts, narration, Flow scenes, Vids copy, overlays, timeline, QA limits, tasks |
| `flow_prompts.md` | The 20 Flow prompts alone, copy-paste ready, `scene_01.mp4` to `scene_20.mp4` |
| `vids_build_steps.md` | The Google Vids steps alone, for the browser agent |
| `linkedin_post.md` | Post copy, short variant, first comment |

---

## 1. Decisions at a glance

| Decision | Choice | Why |
|---|---|---|
| Length | About 2:28 (accepted window 2:05 to 2:50) | Long enough to show a real architecture to engineers, short enough for a feed. The first 12 seconds carry the hook and the rule on their own. |
| Formats | 16:9 master (1920x1080) and a 4:5 feed cut (1080x1350) from the same timeline | 4:5 takes more of a phone screen on LinkedIn. The 4:5 cut stacks a title band, the 16:9 picture and large captions, so diagrams stay readable. |
| Captions | Burned into both outputs, plus an `.srt` | Most LinkedIn video starts muted. |
| Look | A bright miniature workshop: matte white building blocks, one indigo-violet accent | It is Vantage's own palette (`#5B4FD6` on off-white) and its own metaphor (reusable blocks). It also looks nothing like the dark neon "AI" videos in the feed, and nothing like the MomentIQ promo. |
| Three visual registers | Metaphor (Flow), explanation (Vids), proof (real code and docs from the repo) | Each claim gets a picture, then a plain statement, then evidence an engineer can check. |
| Google Flow | 20 text-free metaphor plates, 8 s each | Flow is best at cinematic motion that cannot be built locally. |
| Google Vids | 5 silent typographic scenes in one 60 s export, plus an optional real closing piece recorded in the Vids studio | Vids is best at clean animated text layouts. |
| No AI avatar | Deliberate | The narrator is your own cloned voice. A stock face with another voice would undercut a founder video, and the earlier lip-synced presenter was rejected. |
| Running example on screen | The "Reading / pages" table from `governance/data-driven-design.md` | It is the repo's own example and contains no health or money data. |
| Voice | Local Qwen3-TTS with the three Vishnu emotion clips: 01 excited, 02 warm, 04 tense | Same engine and settings that passed in `build_promo_v3_vishnu.py`. |
| Music | "Signal To Noise" (no-melody cello and piano stem), Scott Buckley, CC BY 4.0, already in `assets/music_vault/` | Calm and confident. Needs a credit line, which is in the post. |
| Cost | About 296 Flow credits planned, hard cap 700 of the 9,000 available. Everything else is local or included in the plan. | |

---

## 2. What Vantage actually is

Everything in this section was read in the repo. File paths are relative to the Vantage repo root. Items I could not verify are in 2.5.

### 2.1 In one paragraph

Vantage is a self-hosted personal agent for your own data. You talk to it (web, voice, Telegram, Siri, Alexa) and it keeps tables, goals, formulas and dashboards for anything you choose to track. The runtime is deliberately generic: it understands a table, a field, a field type, a goal, a calculation and a chart block, and nothing about what those are *for*. Everything specific to you is stored data that you approved. The README calls it "a generic, data-driven personal intelligence and visualisation platform" (`README.md:5`); the governance file states the rule as "Code knows shapes. Data knows subjects." (`governance/data-driven-design.md:11`, `AGENTS.md:10`).

### 2.2 Architecture

```
Clients            Web / PWA · voice · Telegram adapter · Siri Shortcuts · Alexa skill
                        │  HTTP (cookie or 30-day Bearer token)
Runtime            apps/health-web/src/server.ts          gateway, auth, SSE streaming
(Node 22, strict   conversation-runtime.ts                 the agent loop, row guards, claim check
 TypeScript)       tool-registry.ts                        53 tools, each typed read or propose
                   calculation-run.ts                      the one engine that computes numbers
                   blocks.json + public/legos/*.js         379 chart blocks drawn from stored config
                   daily-audit.ts · daily-rhythm.ts        nightly audit, proactive briefs
                        │                                   │
Storage            PostgreSQL 16, row-level security       Model: a child process with an allow-listed
                   tracker_contracts, tracker_entries,     environment (apps/builder/src/command-provider.ts)
                   table_goals, table_settings, …          → Vertex AI adapter (tooling/vertex-zero-training-adapter.mjs)
```

- **Monorepo:** pnpm workspace with `apps/*` and `packages/*` (`pnpm-workspace.yaml`). The product lives in `apps/health-web` (about 270 files). `packages/kernel-*` and `packages/lego-*` hold contracts, a policy check, a registry and a router for bundled modules.
- **Data flow** (`governance/data-driven-design.md:48-54`): the person says what they want → the model returns a proposal as data → the server checks it and shows every line → the person says yes once → the server stores it → every later view is drawn from what is stored. A save or a view never calls the model for numbers (`:57`).
- **Agent loop** (`apps/health-web/src/conversation-runtime.ts:2632-3200`): the model must answer in JSON, either tool calls or a final action. At most 8 steps per turn and 4 tools in parallel (`assistant-config.json`). Read tools run in parallel; a batch that stages a change runs in order. The model cannot confirm a change it staged in the same message (`:3017`).
- **Deployment** (`deploy/gcp/`): one GCP `e2-small` VM, PostgreSQL 16, Caddy for HTTPS, systemd, nightly `pg_dump` backups, and a budget function that stops the VM if spend hits the limit.

### 2.3 Governance, in the repo's own terms

- `AGENTS.md` and `.cursor/rules/data-driven.mdc` address "any model or agent working in this repo" and say: "A change that breaks these rules is wrong even if its tests pass."
- `tests/no-subject-in-generic-code.test.ts` fails when a subject word (`kcal`, `protein`, `meal`, `food`, `weight`, `spend`, `budget`, `calorie`, …) appears in a generic file. Its exception list is an empty array (`:18`, `:33`).
- The governance file ends with a "Known gaps" table that lists where the code still breaks its own rule. That honesty is worth showing.
- Release checks run without a model: `tooling/eval-phase-m1.mjs` blanks every model API key and runs 11 gates.

### 2.4 The seven features the video is built on

| # | Feature | What is true | Where |
|---|---|---|---|
| 1 | **One rule, enforced by a test** | The generic engine may not know a subject; a test fails if it does | `governance/data-driven-design.md`, `tests/no-subject-in-generic-code.test.ts:18` |
| 2 | **The model proposes data, never code** | Only a table, a calculation, a goal or a block. "Never code, never SQL, never a number it worked out itself." One yes stores it | `governance/data-driven-design.md:63`, `tool-registry.ts:9` |
| 3 | **A deterministic calculation engine** | Formulas are stored arithmetic expressions, read by a tokenizer and parser. "No code is run." A link between tables is just a calculation that reads two tables | `apps/health-web/src/calculation-run.ts:1-7` |
| 4 | **Claim versus trace** | The model declares what it did (read, staged, saved). The server compares that with the tool trace of the turn and sends the reply back if they disagree. "Chat is not the table." | `apps/health-web/src/turn-claim.ts:60-82`, `conversation-runtime.ts:3115-3165` |
| 5 | **Not everything needs a model** | Nightly audit: deterministic rules first (0 tokens), then one small model call; findings wait for approve or dismiss. The morning brief calls no model. Memory is typed notes with a strength | `daily-audit.ts:1126`, `:1367`; `daily-rhythm.ts:11`; `user-memory.ts:4-11` |
| 6 | **Trust is structural** | The model runs in a child process with an allow-listed environment, so the database URL and keys are not inherited. Workspaces are isolated by row-level security. Stored secrets use AES-256-GCM | `apps/builder/src/command-provider.ts:25-53`; `governance/personal-stable/004-trackers.sql:35-44`; `statement-import.ts:1185` |
| 7 | **Many doors, one runtime, one small box** | Web, voice, Telegram, Siri and Alexa all reach the same server and database, which self-hosts on one VM | `README.md:46-81`, `tooling/telegram-adapter/index.mjs:35`, `deploy/gcp/provision-vm.sh:38-42` |

### 2.5 What I could not verify, and what the video leaves out

- **Repo visibility and licence.** I could not check whether the GitHub repo is public (no `gh`, and I did not send your username to an outside service). There is no `LICENSE` file. The video and post never say "open source". **Check the link signed-out before posting.**
- **Tool count.** I first counted 45 tools and the plan's own recheck caught it: the registry has **53** entries, one of them marked retired (`tool-registry.ts:19-74`). The narration says "about fifty"; the on-screen number is 53 and the build recounts it.
- **"Zero-training" and "80 to 90 % cache hit".** Both are stated in `README.md` and `HANDOFF.md`. Neither can be confirmed from code, so the video says only "Vertex AI".
- **Daily model caps.** The adapter's header comment and its code defaults disagree (40/300 versus 160/350). No number is quoted.
- **"Zero hardcoded subjects".** Not true as an absolute; the repo lists its own gaps. The narration says the engine "isn't allowed to know what I track".
- **Siri and Alexa.** The code is there (`siri-voice.ts`, `alexa-bridge.ts`). I did not verify that each channel is live in your deployment. The line is accurate at code level.
- **The signed, sandboxed self-building lane** (`apps/agent-runtime`, `apps/sandbox-runner`, `apps/phase2-builder`). It is real and careful work (Ed25519-signed manifests, a separate verifier process, Docker with no network), but it only handles synthetic jobs today. It is not in the video.
- **Mobile apps.** A Capacitor iOS project is scaffolded in `apps/mobile`. Not shipped, not in the video.
- **Screenshots.** The repo has no real UI screenshots. `docs/assets/vantage-hero.jpg` (1376x768) is an illustrative render, so it is used only on the optional cover image, never presented as a capture. Other brand assets: `apps/health-web/public/favicon.svg` (the mark, redrawn for the end card) and `tooling/telegram-adapter/vantage-bot-avatar.jpg`. Capturing the real app would mean running Vantage, which was out of scope; the proof beats use real code and docs instead.
- **Privacy.** No personal health, finance or location values, usernames, hostnames or live URLs appear anywhere. The build has a secret-pattern lint.

---

## 3. Narrative arc

| Act | Est. time | Lines | What the viewer gets |
|---|---|---|---|
| Hook | 0:00 to 0:12 | L01 to L03 | "Everyone is building agents for work. I built one for my life." Then the rule. |
| Why personal agents | 0:12 to 0:28 | L04 to L06 | Apps hardcode one subject; assistants bluff. "I wanted an agent I own." |
| Architecture | 0:28 to 0:49 | L07 to L10 | Five doors, one runtime, one database. The runtime knows only shapes. |
| The agent loop | 0:49 to 1:08 | L11 to L14 | Small loop. The model proposes data; one yes stores it; an engine does the math. |
| Proof beat | 1:08 to 1:24 | L15 to L17 | Claim versus trace. "Chat is not the table." |
| Beyond chat | 1:24 to 1:39 | L18 to L20 | Typed memory, nightly audit, a morning brief with no model. |
| Governance, trust, privacy | 1:39 to 1:58 | L21 to L24 | Allow-listed subprocess, row-level security, AES-256, one small VM. |
| How it's built | 1:58 to 2:13 | L25 to L27 | The rule is a test. Coding agents work under it too. |
| Close and CTA | 2:13 to 2:28 | L28 to L29 | "A system you can read, test, and own." Repo link. |

Times are estimates at 2.6 words per second. The real timeline is driven by the synthesized voice, as in the MomentIQ promo build.

---

## 4. Timed narration script

Tone: warm, confident founder-builder. Short sentences. 29 lines, 337 words. Each line is tagged with one of the three emotions, which selects the reference clip in `assets/voice_refs/vishnu_emotions/` (excited → `01_excited_thrilled`, warm → `02_warm_nostalgic`, tense → `04_tense_fearful_excitement`).

Where the spoken text differs from the caption (numbers and acronyms spelled out for the TTS), the spoken form is in `plan.yaml` under `say`.

| Line | Est. start | Emotion | Narration (caption text) |
|---|---|---|---|
| L01 | 0:00.4 | excited | Everyone is building AI agents for work. I built one for my own life. |
| L02 | 0:06.1 | warm | It's called Vantage. It runs on one rule. |
| L03 | 0:09.6 | warm | Code knows shapes. Data knows subjects. |
| L04 | 0:12.7 | tense | Most personal apps hardcode one subject. Calories. Money. Habits. |
| L05 | 0:16.5 | tense | Most assistants just talk. They guess your numbers. They say “saved” when nothing was. |
| L06 | 0:22.3 | warm | I wanted an agent I own. One that can't bluff about what it did. |
| L07 | 0:28.0 | excited | So here's the architecture. |
| L08 | 0:29.9 | warm | Web, voice, Telegram, Siri and Alexa all hit one TypeScript runtime, on one Postgres database. |
| L09 | 0:36.0 | warm | That runtime only knows shapes. A table. A field. A goal. A formula. A chart block. |
| L10 | 0:42.5 | excited | 379 reusable blocks. And an engine that isn't allowed to know what I track. |
| L11 | 0:49.4 | warm | The agent loop is small. About fifty tools. Eight steps, at most. |
| L12 | 0:54.4 | tense | The model never writes code. Never SQL. It only proposes data. |
| L13 | 0:59.7 | warm | I say yes once, and it's stored. |
| L14 | 1:02.8 | tense | It never does the math either. A deterministic engine computes every number I see. |
| L15 | 1:08.5 | excited | My favourite part. Every turn, the model must declare what it did. |
| L16 | 1:13.5 | tense | The server checks that against the real tool trace. Claim a save that never happened, and it gets sent back. |
| L17 | 1:21.5 | warm | Chat is not the table. |
| L18 | 1:24.2 | warm | Memory is small, typed notes that strengthen, weaken, and get archived. *(optional)* |
| L19 | 1:28.8 | warm | Every night, it audits my data. Rules first. Then one small model call. It flags. I decide. |
| L20 | 1:35.6 | warm | My morning brief uses no model at all. *(optional)* |
| L21 | 1:39.1 | tense | Trust here is architecture. Not a promise. |
| L22 | 1:42.1 | tense | The model runs in a subprocess with an allow-listed environment. My database credentials never reach it. |
| L23 | 1:48.6 | warm | Every workspace sits behind Postgres row-level security. Secrets are sealed with AES-256. |
| L24 | 1:55.1 | warm | And it self-hosts on one small VM. |
| L25 | 1:58.5 | excited | The rule isn't a guideline. It's a test. |
| L26 | 2:02.0 | tense | Put a word like “calorie” in the generic engine, and the tests go red. |
| L27 | 2:07.7 | warm | Coding agents work in this repo with me. The same rule binds them. |
| L28 | 2:13.1 | warm | A personal agent isn't a chatbot with your data. It's a system you can read, test, and own. |
| L29 | 2:20.3 | excited | Vantage is on my GitHub. Link in the post. Go build yours. |

If the finished voice runs past 2:45, drop L20 and then L18 (both are marked optional, with their shots) and rebuild. A 40-second teaser can be cut from L01, L02, L03, L12, L13, L15, L16, L17, L29 (`teaser_cut` in `plan.yaml`).

---

## 5. Shot map: who owns which beat

One row per shot. "Flow n" is `flow_clips/scene_NN.mp4`; "Vids Vn" is a scene inside the single Vids export. Overlays are rendered locally. At most one overlay per shot.

| Group | Lines | Est. | Source | From | Overlay |
|---|---|---|---|---|---|
| g01 | L01 | 5.7 s | Flow 01 `workshop_hook` | 0.0 s | T01 title: I built my own personal AI agent. · Here's the architecture. |
| g02 | L02 | 3.4 s | Flow 02 `shapes_get_subjects` | 0.0 s | T02 title: Vantage · runs on one rule |
| g03 | L03 | 3.2 s | **Vids V1** | 0.0 s | own text |
| g04 | L04 | 3.8 s | Flow 03 `silos_jars` | 0.0 s | T03 title: One app per subject |
| g05 | L05 | 5.7 s | Flow 04 `bluff_ghost` | 0.0 s | T04 title: “Saved.” Nothing was. |
| g06 | L06 | 2.4 s | Flow 05 `own_box_key` | 0.0 s | none (captions only) |
| g06 | L06 | 3.3 s | **Vids V2** | 0.0 s | own text |
| g07 | L07 | 1.9 s | Flow 02 `shapes_get_subjects` | 4.4 s | T05 title: ARCHITECTURE · One runtime. One database. |
| g08 | L08 | 1.6 s | Flow 06 `ribbons_converge` | 0.0 s | none (captions only) |
| g08 | L08 | 2.3 s | Flow 06 `ribbons_converge` | continues | AD01a diagram: clients → gateway → runtime |
| g08 | L08 | 2.3 s | Flow 06 `ribbons_converge` | continues | AD01b diagram: adds database, engine, blocks, model subprocess |
| g09 | L09 | 6.5 s | Flow 07 `five_shapes` | 0.0 s | PC01 proof: `README.md · field types` |
| g10 | L10 | 6.9 s | Flow 08 `dashboard_wall` | 0.0 s | PC02 proof: `blocks.json · 379 entries` |
| g11 | L11 | 5.0 s | **Vids V3** | 0.0 s | own text |
| g12 | L12, L13 | 5.3 s | Flow 09 `ghost_block_yes` | 0.0 s at 0.9x | T06 title: Proposes data. Never code. Never SQL. |
| g12 | L12, L13 | 3.0 s | Flow 09 `ghost_block_yes` | continues at 0.9x | PC03 proof: `governance/data-driven-design.md` |
| g13 | L14 | 5.7 s | Flow 10 `marble_engine` | 0.0 s | PC04 proof: `calculation-run.ts` |
| g14 | L15 | 5.0 s | Flow 11 `arm_declares` | 0.0 s | T07 title: CLAIM vs TRACE · Declared, then verified. |
| g15 | L16 | 8.0 s | Flow 12 `trace_gate` | 0.0 s at 0.9x | PC05 proof: `turn-claim.ts` |
| g16 | L17 | 2.7 s | Flow 11 `arm_declares` | 5.0 s | PC06 proof: `turn-claim.ts` |
| g17 | L18 | 4.6 s | **Vids V4** | 0.0 s | own text |
| g18 | L19 | 6.9 s | Flow 13 `night_audit` | 0.0 s | PC07 proof: `daily-audit.ts` |
| g19 | L20 | 3.4 s | Flow 17 `morning_tray` | 0.0 s | PC08 proof: `daily-rhythm.ts` |
| g20 | L21 | 3.0 s | Flow 05 `own_box_key` | 4.2 s | T08 title: TRUST · Enforced in code. |
| g21 | L22 | 6.5 s | Flow 14 `glass_sandbox` | 0.0 s | PC09 proof: `command-provider.ts` |
| g22 | L23 | 6.5 s | Flow 18 `vault_drawers` | 0.0 s | PC10 proof: `004-trackers.sql · statement-import.ts` |
| g23 | L24 | 3.4 s | Flow 15 `one_small_box` | 0.0 s | T09 title: One small VM · PostgreSQL 16 · Caddy |
| g24 | L25 | 3.4 s | **Vids V1** | 5.0 s | own text |
| g25 | L26 | 5.7 s | Flow 19 `gate_test` | 0.0 s | PC11 proof: `tests/no-subject-in-generic-code.test.ts` |
| g26 | L27 | 5.3 s | **Vids V5** | 0.0 s | own text |
| g27 | L28 | 7.3 s | Flow 20 `glass_box_reveal` | 0.0 s at 0.95x | T10 title: Read it. Test it. Own it. |
| g28 | L29 | 8.2 s | Flow 16 `finale_city` | 0.0 s at 0.9x | EC01 end card: mark, rule, repo URL |

If `aroll/aroll_close.mp4` exists, g28 becomes the real piece to camera followed by 4 s of Flow 16 with the end card.

Screen-time split by estimate: Flow plates about 123 s and Vids scenes about 25 s, of about 148 s in total. Every Flow scene and every Vids scene is used at least once.

---

## 6. Google Flow: 20 plates

The same content is in `flow_prompts.md`, which is the file to hand to the browser agent.

### Settings

- Tool: Google Flow, https://labs.google/fx/tools/flow (signed in with the Google AI Ultra account).
- Mode: **Text to Video**. Aspect ratio: **16:9 landscape**. Clip length: **8 s**.
- Default model: **Veo 3.1 Lite** (5 credits per clip), **2 outputs per prompt**.
- Hero scenes (01, 09, 14, 16): also generate **1 output on Omni 1.2 Flash** (24 credits) and keep whichever take is best.
- Download each accepted take as **1080p MP4** (the upscaled download if Flow offers one at no extra credit cost; otherwise the original, the assembler scales it).
- The assembler discards Flow's audio. All typography is added locally, so **reject any take that shows text, letters, digits, logos, a screen or a human face**.

### Credit plan (about 9,000 available)

| Item | Clips | Credits |
|---|---|---|
| 20 scenes x 2 takes on Veo 3.1 Lite | 40 | 200 |
| 4 hero scenes x 1 take on Omni 1.2 Flash | 4 | 96 |
| Re-roll reserve (Veo 3.1 Lite only) | up to 40 | up to 200 |
| **Planned total / hard cap** | | **296 / 700** |

Stop and report if the running total reaches 700 credits. Never re-roll on Omni 1.2 Flash.

### Steps for the browser agent

1. Open Flow and create a new project named `Vantage LinkedIn plates`.
2. In the prompt box settings choose Text to Video, 16:9, the model named for the scene, and the number of outputs named for the scene. If a label differs from the one written here, pick the closest equivalent and note the real label in the manifest.
3. Work in tier order: all **P0** scenes first (01, 09, 12, 14, 16, 19), then **P1** (02, 06, 08, 10, 11, 13, 18, 20), then **P2** (03, 04, 05, 07, 15, 17).
4. For each scene: paste the whole prompt from the code block exactly as written (each prompt is a single line), generate, and wait for every output to finish.
5. Review each take against the acceptance list below. Pick the best accepted take. If none passes, generate again on Veo 3.1 Lite (at most 3 re-rolls per scene).
6. Download the chosen take as 1080p MP4 and save it as `flow_clips/scene_NN.mp4` inside `/Users/vishnunarayanvenugopal/Desktop/VidX/projects/vantage_linkedin_video/`. For hero scenes, also save the runner-up (if it passes) as `flow_clips/takes/scene_NN_b.mp4`.
7. After each scene, append an entry to `flow_clips/flow_manifest.json` (schema below) and update the running credit total.
8. If a scene still fails after 3 re-rolls, do not keep trying: record `"status": "substituted"` and move on. The assembler uses the substitution table at the end of this file.
9. When all 20 are done, report: credits spent, scenes substituted, and any label that differed from this file.

### Acceptance list (every take)

- 8 s long, 16:9, one continuous shot with no cut.
- No text, letters, digits, symbols, logos, screens or user-interface elements anywhere in the frame.
- No human face. Hands are allowed only where the prompt asks for one, with five natural fingers and no morphing.
- The described action happens, in the described order, at roughly the described times (within 1 second).
- The look matches the style lock: bright off-white set, matte white blocks, indigo-violet accent, soft daylight. Scene 13 is the only night scene and must still be clearly visible, not dark.
- The blocks have no studs and no brand marks.
- No flicker, warping or objects popping in and out.

### Manifest schema: `flow_clips/flow_manifest.json`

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

### Shared prompt parts (already included in every prompt below)

**Style lock (prefix):** Miniature tabletop workshop, macro product-photography look, 90mm macro lens. A bright, airy set with a seamless warm off-white surface and backdrop. Everything is built from smooth matte white modular building blocks with softly rounded edges and no studs. One accent colour: saturated indigo-violet. One secondary accent: soft mint green, used sparingly. Soft natural daylight from the upper left, gentle long shadows, shallow depth of field, subtle film grain. Calm, precise, handcrafted, premium. Slow, smooth, stabilised camera movement.

**Negative (suffix):** No text, no letters, no numbers, no symbols, no logos, no screens, no user interfaces, no human faces. One continuous shot, no cuts.

---

### scene_01: workshop_hook

- Tier: **P0** · hero · Model: Veo 3.1 Lite x 2 takes, plus Omni 1.2 Flash x 1 take
- Save as `flow_clips/scene_01.mp4`
- Plays under g01 (L01): "Everyone is building AI agents for work. I built one for my own life." · overlay T01

```text
Miniature tabletop workshop, macro product-photography look, 90mm macro lens. A bright, airy set with a seamless warm off-white surface and backdrop. Everything is built from smooth matte white modular building blocks with softly rounded edges and no studs. One accent colour: saturated indigo-violet. One secondary accent: soft mint green, used sparingly. Soft natural daylight from the upper left, gentle long shadows, shallow depth of field, subtle film grain. Calm, precise, handcrafted, premium. Slow, smooth, stabilised camera movement. A wide establishing shot of a tidy workbench covered with hundreds of identical matte white blocks sorted in neat rows. In the centre stands a small half-built structure of white blocks. Beside it stands a small white desktop robot arm with rounded joints, a two-finger gripper and a thin glowing indigo-violet ring around its wrist, the ring softly pulsing. A natural adult human hand with a plain charcoal knit sleeve enters from the right and sets a single indigo-violet block on top of the structure; as it touches, a soft ripple of violet light travels through the whole structure. Camera: slow push-in from wide to medium. Timing: the hand enters at 1.5 seconds, the block is placed by 3.5 seconds, then the ripple and a gentle hold to the end. No text, no letters, no numbers, no symbols, no logos, no screens, no user interfaces, no human faces. One continuous shot, no cuts.
```

### scene_02: shapes_get_subjects

- Tier: **P1** · Model: Veo 3.1 Lite x 2 takes
- Save as `flow_clips/scene_02.mp4`
- Plays under g02 (L02): "It's called Vantage. It runs on one rule." · overlay T02
- Plays under g07 (L07): "So here's the architecture." · overlay T05

```text
Miniature tabletop workshop, macro product-photography look, 90mm macro lens. A bright, airy set with a seamless warm off-white surface and backdrop. Everything is built from smooth matte white modular building blocks with softly rounded edges and no studs. One accent colour: saturated indigo-violet. One secondary accent: soft mint green, used sparingly. Soft natural daylight from the upper left, gentle long shadows, shallow depth of field, subtle film grain. Calm, precise, handcrafted, premium. Slow, smooth, stabilised camera movement. A straight line of eight identical blank matte white blocks on the off-white surface. One after another, from left to right, each block fills from within with a different soft colour of light (violet, mint, warm amber, coral, sky blue) as if liquid light were being poured into it, while its shape stays exactly the same. Camera: slow lateral dolly from left to right, following the colour. Timing: the first block lights at 0.5 seconds, then one more block about every second, still continuing at the end of the shot. No text, no letters, no numbers, no symbols, no logos, no screens, no user interfaces, no human faces. One continuous shot, no cuts.
```

### scene_03: silos_jars

- Tier: **P2** · Model: Veo 3.1 Lite x 2 takes
- Save as `flow_clips/scene_03.mp4`
- Plays under g04 (L04): "Most personal apps hardcode one subject. Calories. Money. Habits." · overlay T03

```text
Miniature tabletop workshop, macro product-photography look, 90mm macro lens. A bright, airy set with a seamless warm off-white surface and backdrop. Everything is built from smooth matte white modular building blocks with softly rounded edges and no studs. One accent colour: saturated indigo-violet. One secondary accent: soft mint green, used sparingly. Soft natural daylight from the upper left, gentle long shadows, shallow depth of field, subtle film grain. Calm, precise, handcrafted, premium. Slow, smooth, stabilised camera movement. A long white shelf holding seven sealed clear glass jars in a row. Each jar contains a small cluster of matte blocks in one single colour: one jar all coral, one all amber, one all sky blue, one all mint. The lids are closed and nothing connects the jars. Fine dust motes drift in the light. Camera: slow lateral dolly along the shelf at jar height with gentle parallax. Mood: tidy but lonely. No text, no letters, no numbers, no symbols, no logos, no screens, no user interfaces, no human faces. One continuous shot, no cuts.
```

### scene_04: bluff_ghost

- Tier: **P2** · Model: Veo 3.1 Lite x 2 takes
- Save as `flow_clips/scene_04.mp4`
- Plays under g05 (L05): "Most assistants just talk. They guess your numbers. They say “saved” when nothing was." · overlay T04

```text
Miniature tabletop workshop, macro product-photography look, 90mm macro lens. A bright, airy set with a seamless warm off-white surface and backdrop. Everything is built from smooth matte white modular building blocks with softly rounded edges and no studs. One accent colour: saturated indigo-violet. One secondary accent: soft mint green, used sparingly. Soft natural daylight from the upper left, gentle long shadows, shallow depth of field, subtle film grain. Calm, precise, handcrafted, premium. Slow, smooth, stabilised camera movement. Close-up of a white tray with one empty square slot. A small white desktop robot arm with rounded joints, a two-finger gripper and a thin glowing indigo-violet ring around its wrist moves over the slot and mimes placing a block: a faint translucent violet outline of a block flickers into the slot for a moment, then dissolves into fine sparkling dust and drifts away, leaving the slot empty. The wrist ring blinks confidently, as if the job were done. Camera: locked-off close-up with a very slow push-in. Timing: the outline appears at 2 seconds and has dissolved by 4.5 seconds; the slot stays clearly empty to the end. No text, no letters, no numbers, no symbols, no logos, no screens, no user interfaces, no human faces. One continuous shot, no cuts.
```

### scene_05: own_box_key

- Tier: **P2** · Model: Veo 3.1 Lite x 2 takes
- Save as `flow_clips/scene_05.mp4`
- Plays under g06 (L06): "I wanted an agent I own. One that can't bluff about what it did."
- Plays under g20 (L21): "Trust here is architecture. Not a promise." · overlay T08

```text
Miniature tabletop workshop, macro product-photography look, 90mm macro lens. A bright, airy set with a seamless warm off-white surface and backdrop. Everything is built from smooth matte white modular building blocks with softly rounded edges and no studs. One accent colour: saturated indigo-violet. One secondary accent: soft mint green, used sparingly. Soft natural daylight from the upper left, gentle long shadows, shallow depth of field, subtle film grain. Calm, precise, handcrafted, premium. Slow, smooth, stabilised camera movement. A small handcrafted light-wood box with a simple brass lock sits on the off-white surface. A natural adult human hand with a plain charcoal knit sleeve lifts the lid: inside, neatly arranged matte white and indigo-violet blocks glow softly. Then the hand gently closes the lid and turns a small brass key in the lock, and a tiny mint-green light beside the lock turns on. Camera: slow arc from the front to a three-quarter view. Timing: the lid opens between 0.5 and 2.5 seconds, the lid is closed by 5 seconds, the key turns at 6 seconds, then hold. No text, no letters, no numbers, no symbols, no logos, no screens, no user interfaces, no human faces. One continuous shot, no cuts.
```

### scene_06: ribbons_converge

- Tier: **P1** · Model: Veo 3.1 Lite x 2 takes
- Save as `flow_clips/scene_06.mp4`
- Plays under g08 (L08): "Web, voice, Telegram, Siri and Alexa all hit one TypeScript runtime, on one Postgres database."
- Plays under g08 (L08): "Web, voice, Telegram, Siri and Alexa all hit one TypeScript runtime, on one Postgres database." · overlay AD01a
- Plays under g08 (L08): "Web, voice, Telegram, Siri and Alexa all hit one TypeScript runtime, on one Postgres database." · overlay AD01b

```text
Miniature tabletop workshop, macro product-photography look, 90mm macro lens. A bright, airy set with a seamless warm off-white surface and backdrop. Everything is built from smooth matte white modular building blocks with softly rounded edges and no studs. One accent colour: saturated indigo-violet. One secondary accent: soft mint green, used sparingly. Soft natural daylight from the upper left, gentle long shadows, shallow depth of field, subtle film grain. Calm, precise, handcrafted, premium. Slow, smooth, stabilised camera movement. Five thin glowing ribbons of light (violet, mint, amber, coral and sky blue) fly in from different edges of the frame, curving gracefully just above the off-white surface, and all flow into one white hub structure made of blocks that stands on a round indigo-violet base plate. With each ribbon that arrives the hub glows a little brighter. Camera: slow descending crane move that ends on a centred, balanced composition of the hub and its base plate. Timing: the first ribbon arrives at 1 second, all five are connected by 5 seconds, then steady gentle pulses of light to the end. No text, no letters, no numbers, no symbols, no logos, no screens, no user interfaces, no human faces. One continuous shot, no cuts.
```

### scene_07: five_shapes

- Tier: **P2** · Model: Veo 3.1 Lite x 2 takes
- Save as `flow_clips/scene_07.mp4`
- Plays under g09 (L09): "That runtime only knows shapes. A table. A field. A goal. A formula. A chart block." · overlay PC01

```text
Miniature tabletop workshop, macro product-photography look, 90mm macro lens. A bright, airy set with a seamless warm off-white surface and backdrop. Everything is built from smooth matte white modular building blocks with softly rounded edges and no studs. One accent colour: saturated indigo-violet. One secondary accent: soft mint green, used sparingly. Soft natural daylight from the upper left, gentle long shadows, shallow depth of field, subtle film grain. Calm, precise, handcrafted, premium. Slow, smooth, stabilised camera movement. Five small white pedestals in a row, each presenting one simple matte white form: a flat square tile, a long bar, a ring, a cube and an arch. Each form rotates slowly in place. A soft violet light sweeps across them from left to right, briefly outlining each shape. Camera: slow lateral dolly at eye level with shallow depth of field, each shape passing through focus in turn. No text, no letters, no numbers, no symbols, no logos, no screens, no user interfaces, no human faces. One continuous shot, no cuts.
```

### scene_08: dashboard_wall

- Tier: **P1** · Model: Veo 3.1 Lite x 2 takes
- Save as `flow_clips/scene_08.mp4`
- Plays under g10 (L10): "379 reusable blocks. And an engine that isn't allowed to know what I track." · overlay PC02

```text
Miniature tabletop workshop, macro product-photography look, 90mm macro lens. A bright, airy set with a seamless warm off-white surface and backdrop. Everything is built from smooth matte white modular building blocks with softly rounded edges and no studs. One accent colour: saturated indigo-violet. One secondary accent: soft mint green, used sparingly. Soft natural daylight from the upper left, gentle long shadows, shallow depth of field, subtle film grain. Calm, precise, handcrafted, premium. Slow, smooth, stabilised camera movement. Dozens of matte white and indigo-violet blocks slide across the surface and rise up, snapping into place on an upright white panel to form an abstract dashboard made only of blocks: a row of bar-chart columns of different heights, a ring shape, and a stepped ascending line. Each block lands with a tiny bounce. Camera: slow push-in, straight on. Timing: the first blocks land at 0.5 seconds, the dashboard is complete by 5.5 seconds, then a soft violet pulse runs across it to the end. No text, no letters, no numbers, no symbols, no logos, no screens, no user interfaces, no human faces. One continuous shot, no cuts.
```

### scene_09: ghost_block_yes

- Tier: **P0** · hero · Model: Veo 3.1 Lite x 2 takes, plus Omni 1.2 Flash x 1 take
- Save as `flow_clips/scene_09.mp4`
- Plays under g12 (L12, L13): "The model never writes code. Never SQL. It only proposes data." / "I say yes once, and it's stored." · overlay T06
- Plays under g12 (L12, L13): "The model never writes code. Never SQL. It only proposes data." / "I say yes once, and it's stored." · overlay PC03

```text
Miniature tabletop workshop, macro product-photography look, 90mm macro lens. A bright, airy set with a seamless warm off-white surface and backdrop. Everything is built from smooth matte white modular building blocks with softly rounded edges and no studs. One accent colour: saturated indigo-violet. One secondary accent: soft mint green, used sparingly. Soft natural daylight from the upper left, gentle long shadows, shallow depth of field, subtle film grain. Calm, precise, handcrafted, premium. Slow, smooth, stabilised camera movement. Medium close-up of a small structure of matte white blocks with one gap in it. A small white desktop robot arm with rounded joints, a two-finger gripper and a thin glowing indigo-violet ring around its wrist carefully lowers a translucent, softly glowing violet outline of a block into the gap, a proposal that is not yet real, and withdraws. Beside the structure sits one round mint-green button. A natural adult human hand with a plain charcoal knit sleeve enters from the right and presses the button once with the index finger. Instantly the translucent outline becomes a solid matte white block that seats with a small click, and a ring of mint light pulses outward. Camera: locked-off with a very slow push-in. Timing: the translucent block is in place by 3 seconds, the finger presses at 5 seconds, the block is solid and the pulse fires by 6 seconds, then hold. No text, no letters, no numbers, no symbols, no logos, no screens, no user interfaces, no human faces. One continuous shot, no cuts.
```

### scene_10: marble_engine

- Tier: **P1** · Model: Veo 3.1 Lite x 2 takes
- Save as `flow_clips/scene_10.mp4`
- Plays under g13 (L14): "It never does the math either. A deterministic engine computes every number I see." · overlay PC04

```text
Miniature tabletop workshop, macro product-photography look, 90mm macro lens. A bright, airy set with a seamless warm off-white surface and backdrop. Everything is built from smooth matte white modular building blocks with softly rounded edges and no studs. One accent colour: saturated indigo-violet. One secondary accent: soft mint green, used sparingly. Soft natural daylight from the upper left, gentle long shadows, shallow depth of field, subtle film grain. Calm, precise, handcrafted, premium. Slow, smooth, stabilised camera movement. A precise marble run built from matte white blocks: small polished indigo-violet glass marbles roll down a track, through a spiral, across a tiny see-saw, and drop one by one into a row of clear tubes, filling them to different heights. The mechanism is purely mechanical, exact and satisfying. At the side stands a small white desktop robot arm with rounded joints and a thin indigo-violet ring around its wrist, idle, the ring dim, only watching. Camera: slow tracking shot following one marble down the run and ending on the tubes. No text, no letters, no numbers, no symbols, no logos, no screens, no user interfaces, no human faces. One continuous shot, no cuts.
```

### scene_11: arm_declares

- Tier: **P1** · Model: Veo 3.1 Lite x 2 takes
- Save as `flow_clips/scene_11.mp4`
- Plays under g14 (L15): "My favourite part. Every turn, the model must declare what it did." · overlay T07
- Plays under g16 (L17): "Chat is not the table." · overlay PC06

```text
Miniature tabletop workshop, macro product-photography look, 90mm macro lens. A bright, airy set with a seamless warm off-white surface and backdrop. Everything is built from smooth matte white modular building blocks with softly rounded edges and no studs. One accent colour: saturated indigo-violet. One secondary accent: soft mint green, used sparingly. Soft natural daylight from the upper left, gentle long shadows, shallow depth of field, subtle film grain. Calm, precise, handcrafted, premium. Slow, smooth, stabilised camera movement. A small white desktop robot arm with rounded joints, a two-finger gripper and a thin glowing indigo-violet ring around its wrist stands at a small white inspection desk, facing the camera. It raises a small blank mint-green card in its gripper and holds it up steadily, as if making a declaration. A soft spotlight warms the card. Behind it, out of focus, a narrow strip of white paper tape slowly feeds out of a small white machine. Camera: slow push-in from medium to close on the raised card. Timing: the card is fully raised by 2.5 seconds and held still until 5.5 seconds, then the arm slowly lowers it. No text, no letters, no numbers, no symbols, no logos, no screens, no user interfaces, no human faces. One continuous shot, no cuts.
```

### scene_12: trace_gate

- Tier: **P0** · Model: Veo 3.1 Lite x 2 takes
- Save as `flow_clips/scene_12.mp4`
- Plays under g15 (L16): "The server checks that against the real tool trace. Claim a save that never happened, and it gets sent back." · overlay PC05

```text
Miniature tabletop workshop, macro product-photography look, 90mm macro lens. A bright, airy set with a seamless warm off-white surface and backdrop. Everything is built from smooth matte white modular building blocks with softly rounded edges and no studs. One accent colour: saturated indigo-violet. One secondary accent: soft mint green, used sparingly. Soft natural daylight from the upper left, gentle long shadows, shallow depth of field, subtle film grain. Calm, precise, handcrafted, premium. Slow, smooth, stabilised camera movement. Macro shot of a narrow white paper tape feeding out of a small white machine; the tape carries a row of small embossed dots, a purely mechanical record. A thin line of violet light scans along the tape and then across a blank mint-green card lying beside it, comparing the two. The scanning light turns amber, and a small white paddle gently slides the card back across the desk toward a small white robot arm waiting at the edge of the frame. Camera: slow lateral macro dolly along the tape that settles on the card. Timing: the scan runs from 1 to 4 seconds, the light turns amber at 4.5 seconds, the card has been pushed back by 6.5 seconds. No text, no letters, no numbers, no symbols, no logos, no screens, no user interfaces, no human faces. One continuous shot, no cuts.
```

### scene_13: night_audit

- Tier: **P1** · Model: Veo 3.1 Lite x 2 takes
- Save as `flow_clips/scene_13.mp4`
- Plays under g18 (L19): "Every night, it audits my data. Rules first. Then one small model call. It flags. I decide." · overlay PC07

```text
Miniature tabletop workshop, macro product-photography look, 90mm macro lens. A bright, airy set with a seamless warm off-white surface and backdrop. Everything is built from smooth matte white modular building blocks with softly rounded edges and no studs. One accent colour: saturated indigo-violet. One secondary accent: soft mint green, used sparingly. Soft natural daylight from the upper left, gentle long shadows, shallow depth of field, subtle film grain. Calm, precise, handcrafted, premium. Slow, smooth, stabilised camera movement. The same workshop at night, in deep blue ambient light, with long rows of matte white blocks on shelves. A tiny rolling lantern robot with a warm glowing light travels slowly along one row, its light passing over each block. It stops at one block and a small amber flag rises beside that block. The lantern rolls on. By the end, the first pale light of dawn begins to warm the backdrop. Camera: slow tracking shot alongside the lantern. Timing: the flag rises at 4 seconds. Night mood, but the whole image stays clearly visible and well exposed. No text, no letters, no numbers, no symbols, no logos, no screens, no user interfaces, no human faces. One continuous shot, no cuts.
```

### scene_14: glass_sandbox

- Tier: **P0** · hero · Model: Veo 3.1 Lite x 2 takes, plus Omni 1.2 Flash x 1 take
- Save as `flow_clips/scene_14.mp4`
- Plays under g21 (L22): "The model runs in a subprocess with an allow-listed environment. My database credentials never reach it." · overlay PC09

```text
Miniature tabletop workshop, macro product-photography look, 90mm macro lens. A bright, airy set with a seamless warm off-white surface and backdrop. Everything is built from smooth matte white modular building blocks with softly rounded edges and no studs. One accent colour: saturated indigo-violet. One secondary accent: soft mint green, used sparingly. Soft natural daylight from the upper left, gentle long shadows, shallow depth of field, subtle film grain. Calm, precise, handcrafted, premium. Slow, smooth, stabilised camera movement. A small white desktop robot arm with rounded joints, a two-finger gripper and a thin glowing indigo-violet ring around its wrist works calmly inside a clear glass cube enclosure, assembling a few white blocks. Outside the glass, on a small hook mounted on a white post, hangs a ring of three brass keys, softly lit. The arm pauses, turns and reaches toward the keys; its gripper meets the glass and stops. It returns to its blocks and carries on working. The keys sway very slightly, untouched. Camera: slow arc around the glass cube with the keys in the foreground passing through focus. Timing: the arm reaches at 3 seconds, touches the glass at 4 seconds, and is back at work by 6 seconds. No text, no letters, no numbers, no symbols, no logos, no screens, no user interfaces, no human faces. One continuous shot, no cuts.
```

### scene_15: one_small_box

- Tier: **P2** · Model: Veo 3.1 Lite x 2 takes
- Save as `flow_clips/scene_15.mp4`
- Plays under g23 (L24): "And it self-hosts on one small VM." · overlay T09

```text
Miniature tabletop workshop, macro product-photography look, 90mm macro lens. A bright, airy set with a seamless warm off-white surface and backdrop. Everything is built from smooth matte white modular building blocks with softly rounded edges and no studs. One accent colour: saturated indigo-violet. One secondary accent: soft mint green, used sparingly. Soft natural daylight from the upper left, gentle long shadows, shallow depth of field, subtle film grain. Calm, precise, handcrafted, premium. Slow, smooth, stabilised camera movement. A single small matte white box, about the size of a paperback book, sits on the tidy off-white workbench beside a small green plant and a plain ceramic mug. One steady indigo-violet light glows on its front. Thin ribbons of violet and mint light flow gently into the back of the box. Morning sunlight moves slowly across the bench. Camera: slow push-in at bench height. Quiet, humble, reliable. No text, no letters, no numbers, no symbols, no logos, no screens, no user interfaces, no human faces. One continuous shot, no cuts.
```

### scene_16: finale_city

- Tier: **P0** · hero · Model: Veo 3.1 Lite x 2 takes, plus Omni 1.2 Flash x 1 take
- Save as `flow_clips/scene_16.mp4`
- Plays under g28 (L29): "Vantage is on my GitHub. Link in the post. Go build yours." · overlay EC01

```text
Miniature tabletop workshop, macro product-photography look, 90mm macro lens. A bright, airy set with a seamless warm off-white surface and backdrop. Everything is built from smooth matte white modular building blocks with softly rounded edges and no studs. One accent colour: saturated indigo-violet. One secondary accent: soft mint green, used sparingly. Soft natural daylight from the upper left, gentle long shadows, shallow depth of field, subtle film grain. Calm, precise, handcrafted, premium. Slow, smooth, stabilised camera movement. A wide reveal of an entire miniature city built from matte white blocks with indigo-violet accents: towers, bridges and terraces covering the workbench, glowing softly from within. Warm sunrise light spreads from the left. In the foreground a natural adult human hand with a plain charcoal knit sleeve places one last violet block on the nearest tower, then withdraws. Beside the city stands a small white desktop robot arm, its indigo-violet wrist ring softly pulsing. Camera: slow pull-back and rise from the tower to the full city, ending on a calm, balanced wide composition with clean empty space in the upper right. Timing: the block is placed by 2.5 seconds; the rest of the shot is the reveal. No text, no letters, no numbers, no symbols, no logos, no screens, no user interfaces, no human faces. One continuous shot, no cuts.
```

### scene_17: morning_tray

- Tier: **P2** · Model: Veo 3.1 Lite x 2 takes
- Save as `flow_clips/scene_17.mp4`
- Plays under g19 (L20): "My morning brief uses no model at all." · overlay PC08

```text
Miniature tabletop workshop, macro product-photography look, 90mm macro lens. A bright, airy set with a seamless warm off-white surface and backdrop. Everything is built from smooth matte white modular building blocks with softly rounded edges and no studs. One accent colour: saturated indigo-violet. One secondary accent: soft mint green, used sparingly. Soft natural daylight from the upper left, gentle long shadows, shallow depth of field, subtle film grain. Calm, precise, handcrafted, premium. Slow, smooth, stabilised camera movement. Early morning light. A small white tray carrying three neatly stacked blocks (white, indigo-violet and mint) glides smoothly across the off-white workbench and comes to rest beside a steaming ceramic mug. Steam curls in the sunlight. In the soft-focus background a small white desktop robot arm stands still and dim, at rest. Camera: slow lateral follow of the tray, then settle. Timing: the tray stops at 4 seconds. No text, no letters, no numbers, no symbols, no logos, no screens, no user interfaces, no human faces. One continuous shot, no cuts.
```

### scene_18: vault_drawers

- Tier: **P1** · Model: Veo 3.1 Lite x 2 takes
- Save as `flow_clips/scene_18.mp4`
- Plays under g22 (L23): "Every workspace sits behind Postgres row-level security. Secrets are sealed with AES-256." · overlay PC10

```text
Miniature tabletop workshop, macro product-photography look, 90mm macro lens. A bright, airy set with a seamless warm off-white surface and backdrop. Everything is built from smooth matte white modular building blocks with softly rounded edges and no studs. One accent colour: saturated indigo-violet. One secondary accent: soft mint green, used sparingly. Soft natural daylight from the upper left, gentle long shadows, shallow depth of field, subtle film grain. Calm, precise, handcrafted, premium. Slow, smooth, stabilised camera movement. A wall of small identical white drawers in a grid, five wide and four high, each with its own tiny brass lock. A natural adult human hand with a plain charcoal knit sleeve enters with a small brass key, unlocks one drawer and slides it open: inside, indigo-violet blocks glow softly. All the other drawers stay closed. The hand closes the drawer again. Camera: slow push-in toward the open drawer, then hold. Timing: the drawer opens at 2.5 seconds and is closed by 6.5 seconds. No text, no letters, no numbers, no symbols, no logos, no screens, no user interfaces, no human faces. One continuous shot, no cuts.
```

### scene_19: gate_test

- Tier: **P0** · Model: Veo 3.1 Lite x 2 takes
- Save as `flow_clips/scene_19.mp4`
- Plays under g25 (L26): "Put a word like “calorie” in the generic engine, and the tests go red." · overlay PC11

```text
Miniature tabletop workshop, macro product-photography look, 90mm macro lens. A bright, airy set with a seamless warm off-white surface and backdrop. Everything is built from smooth matte white modular building blocks with softly rounded edges and no studs. One accent colour: saturated indigo-violet. One secondary accent: soft mint green, used sparingly. Soft natural daylight from the upper left, gentle long shadows, shallow depth of field, subtle film grain. Calm, precise, handcrafted, premium. Slow, smooth, stabilised camera movement. A slow conveyor of identical blank matte white blocks passes under a small white arch with a soft mint-green light on top. One block arrives carrying a bright blank amber paper tag. As it reaches the arch, the arch light turns red, the conveyor pauses, and a small paddle slides the tagged block off the belt into a side tray. The light returns to mint green and the white blocks continue. Camera: three-quarter view with a slow push-in on the arch. Timing: the tagged block enters at 2 seconds, the light turns red at 3.5 seconds, the block is pushed off by 5 seconds, then the belt resumes. No text, no letters, no numbers, no symbols, no logos, no screens, no user interfaces, no human faces. One continuous shot, no cuts.
```

### scene_20: glass_box_reveal

- Tier: **P1** · Model: Veo 3.1 Lite x 2 takes
- Save as `flow_clips/scene_20.mp4`
- Plays under g27 (L28): "A personal agent isn't a chatbot with your data. It's a system you can read, test, and own." · overlay T10

```text
Miniature tabletop workshop, macro product-photography look, 90mm macro lens. A bright, airy set with a seamless warm off-white surface and backdrop. Everything is built from smooth matte white modular building blocks with softly rounded edges and no studs. One accent colour: saturated indigo-violet. One secondary accent: soft mint green, used sparingly. Soft natural daylight from the upper left, gentle long shadows, shallow depth of field, subtle film grain. Calm, precise, handcrafted, premium. Slow, smooth, stabilised camera movement. A compact white machine made of blocks sits under a frosted cover. A natural adult human hand with a plain charcoal knit sleeve lifts the cover away to reveal a clear glass casing: inside, every gear, belt and marble track of the mechanism is visible and gently moving, lit in violet and mint. The hand comes to rest beside it, open and relaxed. Camera: slow push-in toward the visible mechanism. Timing: the cover is lifted away by 3 seconds. No text, no letters, no numbers, no symbols, no logos, no screens, no user interfaces, no human faces. One continuous shot, no cuts.
```

---

### Substitution table (only if a scene fails after 3 re-rolls)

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

---

## 7. Google Vids: explainer scenes and optional A-roll

The same content is in `vids_build_steps.md`, which is the file to hand to the browser agent.

Google Vids owns two things in this video:

| Job | What | Who | Output |
|---|---|---|---|
| **A** | Five silent typographic explainer scenes, 12 s each, one 60 s export | browser agent | `vids/vantage_explainer_scenes_1080p.mp4` + `vids/vids_scene_map.json` |
| **B** (optional) | A real 8 to 10 s closing piece to camera, recorded in the Vids studio with the teleprompter | Vishnu, about 3 minutes | `aroll/aroll_close.mp4` |

All paths are relative to `/Users/vishnunarayanvenugopal/Desktop/VidX/projects/vantage_linkedin_video/`.

**Not used, on purpose:** AI avatars, Vids AI voiceover, Vids music, stock footage. The narrator is Vishnu's own cloned voice, added locally. A stock face with a different voice would undercut a founder video, and the earlier lip-synced presenter was rejected for the same reason (`fable_explainer_v2_postmortem.md`).

> The Vids interface changes often and these steps were written without being able to open it. Menu names below are the ones known at the time of writing. Where a label differs, do the closest equivalent that reaches the stated **end state**, and write the real label into `vids_scene_map.json` under `ui_notes`.

---

### Job A: explainer scenes

#### A1. Create the project

1. Open https://vids.google.com with the Google AI Ultra account.
2. Start a new video and choose **Help me create** (the Gemini "create a first draft" entry point).
3. Paste this prompt exactly:

```text
Create a 5-scene, 60-second, 16:9 typographic explainer. Each scene is exactly 12 seconds. No presenter, no avatar, no stock footage, no photos, no voiceover, no script narration and no music. Style: minimal, calm, modern software-engineering look with large bold sans-serif text and generous spacing. Colours only: deep navy #0F172A, off-white #F8FAFC, indigo-violet #5B4FD6, light violet #A5B4FC, mint green #10B981, grey #94A3B8. Backgrounds alternate: scene 1 navy, scene 2 off-white, scene 3 navy, scene 4 off-white, scene 5 navy. Text animates in with simple fade-up motions during the first 3 seconds of each scene and then stays on screen; no exit animations. Keep the bottom quarter of every frame empty. Hard cuts between scenes.
Scene 1: two big lines, "Code knows shapes." and "Data knows subjects.", with a small footnote "Vantage · the one rule".
Scene 2: a two-column comparison. Left column "A typical assistant": "Talks about your data", "Guesses the numbers", "Says “saved”". Right column "An agent you own": "Works on stored data", "An engine does the math", "The server checks every claim".
Scene 3: title "A deliberately small agent loop" with three big number tiles: "53" "tools in the registry"; "8" "steps per turn, at most"; "4" "tools in parallel"; footer "propose → check → yes → store".
Scene 4: title "Not everything needs a model" with three cards: "Typed memory" "strengthen · weaken · archive"; "Nightly audit" "rules first, then one model call"; "Morning brief" "zero model calls".
Scene 5: title "How it's built", a line "Node 22 · TypeScript (strict) · PostgreSQL 16 · Vertex AI · MCP", three stats "379 blocks", "156 test files", "11-gate release check, zero tokens", and a footer "AGENTS.md: one rule for people and coding agents".
```

4. If Vids shows an outline first, check it has exactly 5 scenes in the order above, then continue. If it asks for a style or template, pick the plainest text-first one (solid backgrounds, no photo placeholders).
5. Rename the project to `Vantage LinkedIn explainer scenes`.

**End state:** a 16:9 project with exactly 5 scenes.

#### A2. Strip everything that is not text

For every scene:

1. Delete any stock video, photo, illustration, icon, sticker or avatar that Vids added.
2. Delete any voiceover and any script text attached to the scene (the script or voiceover panel must be empty).
3. Remove the background music track for the whole video.
4. Set the transition into the scene to **None** (hard cut).

**End state:** the timeline has no audio at all, and each scene contains only a background colour, text, and plain shapes (rectangles or lines).

#### A3. Set the exact copy and colours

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
| Number 1 | `53` | light violet | huge |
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

#### A4. Set durations

1. Set every scene to **12.0 s** (drag the scene edge in the timeline or type the duration, whichever Vids offers).
2. Confirm the total length reads **1:00**.
3. Play the whole video once. Every entrance animation must have finished by 3 s into its scene, and nothing may animate out.

#### A5. Export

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

#### A6. Acceptance for Job A (the assembler re-checks all of these)

- The file exists, is 1920x1080, and is 60 s long (58 to 62 s accepted).
- It has no audio stream, or a silent one.
- There are exactly 4 hard cuts, each within 0.5 s of a scene boundary in the map. Because backgrounds alternate ink and paper, the assembler finds them by brightness.
- A frame taken 4 s into each scene shows exactly the copy in the tables above, with no other text, no "Untitled", no template placeholder such as "Click to add text", and no image.
- The bottom quarter of every frame is empty background.

If two attempts fail any point, stop and report what Vids produced. Do not improvise different copy.

---

### Job B (optional): real closing piece to camera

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

---

## 8. Overlay and graphics spec (rendered locally with Pillow)

This FFmpeg build has no `drawtext` or `subtitles` filter, so every piece of text is a Pillow PNG, as in the MomentIQ build. All overlays are full-frame 1920x1080 RGBA files in `cards/png/<id>.png`. Nothing may sit below y = 840 (caption zone) or within 64 px of the edge.

**Palette:** ink `#0F172A`, paper `#F8FAFC`, violet `#5B4FD6`, light violet `#A5B4FC`, mint `#10B981`, amber `#F59E0B`, grey `#94A3B8`. **Fonts:** SF (`/System/Library/Fonts/SFNS.ttf` through `bp.font()`), SF Mono for code. DM Sans, the product font, is not installed; do not download it.

| Kind | Ids | Look |
|---|---|---|
| Titles | T01 to T10 | `big`: 96 px semibold white with soft shadow, upper left. `lower`: 44 px white on an ink pill, lower left at y 740. `phase`: 26 px violet-light kicker with wide tracking above a 64 px white line. `mark`: the Vantage mark and wordmark, lower left. |
| Proof cards, `code` | PC03, PC04, PC05, PC07, PC09, PC10, PC11 | Ink card, 24 px radius, 92 % opaque, right half of frame (x 860 to 1860). Violet pill at the top with the file path. Code in SF Mono 34 px, off-white, comments in grey, strings in mint. Optional one-line caption under the code in 30 px light violet. |
| Proof cards, `chips` | PC01, PC02 | A row or two of rounded chips (paper fill, ink text, SF Mono 32 px) under a violet path pill, upper third of the frame. |
| Proof cards, `quote` | PC06, PC08 | PC06: "Chat is not the table." in 120 px white semibold, centred at y 420, with the path pill beneath. PC08: the same style at 64 px, lower left. |
| Architecture diagram | AD01a, AD01b | Paper panel, 94 % opaque, 1600x700, centred. Step a: client chips → gateway → runtime. Step b adds PostgreSQL, the calculation engine, the 379 blocks, and the model subprocess box in mint outline. Node text is in `plan.yaml`. |
| End card | EC01 | Paper panel with the redrawn Vantage mark, the wordmark, the rule in violet, the repo URL in mono, and a small credit line. Holds for the last 3 seconds over Flow scene 16. |
| Captions | generated | 16:9: white 46 px on an ink pill, centred, y 900 to 1010, at most 2 lines of 38 characters. 4:5: white 60 px in the lower band. Timed from Whisper word timestamps of each line. |
| 4:5 frame | generated | Ink canvas 1080x1350. Title band (y 0 to 250): "I built my own personal AI agent." with a violet accent bar. Picture at y 250 to 858. Captions at y 880 to 1230. Repo URL in grey at y 1290. |
| Cover image (optional) | `cards/png/cover_4x5.jpg` | Title, mark, and `docs/assets/vantage-hero.jpg` as an inset, for the LinkedIn thumbnail. |

**Every proof card is checked against the repo.** Each card lists one or more `needles` in `plan.yaml`: exact strings that must be found in the named source file when the cards are rendered. All of them were found today. If the repo changes and a needle disappears, the build stops instead of showing a stale quote.

---

## 9. Audio

- **Voice:** each line normalized to -18 LUFS with 25 ms fades, 48 kHz mono, 0.35 s between lines.
- **Music:** `assets/music_vault/scott_buckley_signal_to_noise_nomelody.wav` from 20 s in, 17 LU under the voice before ducking, side-chain ducked by the voice, +4 dB swells at "So here's the architecture" and under the end card. Fallback: `assets/music_library/conversational_lofi_86bpm.wav`.
- **Flow and Vids audio:** discarded.
- **Master:** two-pass loudnorm to -14.0 LUFS, true peak at or below -1.5 dBTP.
- **If the optional A-roll exists:** its own audio replaces the cloned L29.

---

## 10. Execution plan for small Claude models

Everything below is written so a Haiku-class worker can do one task without knowing the others. Paths are relative to `projects/vantage_linkedin_video/` unless they start with `/`.

### 10.1 Rules for every worker

1. `/Users/vishnunarayanvenugopal/Desktop/Vantage` is **read-only**. Never write, install, build or run anything there.
2. Write only inside the paths your task owns.
3. Use the repo venv: `/Users/vishnunarayanvenugopal/Desktop/VidX/.venv/bin/python`. Never `uv run`. Every `ffmpeg` call gets `-nostdin`.
4. No paid APIs. The build removes `GEMINI_API_KEY`, `GOOGLE_API_KEY`, `OPENAI_API_KEY`, `ANTHROPIC_API_KEY` and `ELEVENLABS_API_KEY` from its environment, as `bp.zero_cost_env()` does.
5. Read `plan.yaml` for every string, number and path. Do not retype copy from this document.
6. If a check fails, stop and report the output. Do not loosen a threshold.

### 10.2 Tasks, owners and order

| Task | Worker | Owns (may write) | Depends on | Done when |
|---|---|---|---|---|
| **T0** Preflight | Haiku | `build/preflight.json` | none | Free disk at least 12 GiB (18 GiB on 2026-12-27, so clear `build/shots` between runs); venv imports `yaml`, `PIL`, `numpy`, `scipy`, `mlx_whisper`; the three voice refs and the music file exist; the Vantage repo is readable |
| **T1** Flow plates | browser agent | `flow_clips/**` | none | 20 accepted clips or recorded substitutions; `flow_clips/flow_manifest.json`; credits at or under 700 |
| **T2** Vids scenes | browser agent | `vids/**` | none | Section A6 of `vids_build_steps.md` passes |
| **T2b** A-roll close (optional) | Vishnu | `aroll/**` | none | `aroll/aroll_close.mp4`, 6 to 12 s |
| **T3** Cards renderer | Haiku A | `render_cards.py`, `cards/**` | none | Every overlay id in `plan.yaml` has a PNG; provenance lint passes; `cards/contact_sheet.jpg` reviewed |
| **T4** Build script | Haiku B | `build_vantage_linkedin.py` | none | `facts` stage passes; `--dry-run` prints a timeline using estimated durations |
| **T5** Plan lint tests | Haiku C | `tests/**` | none | `pytest` passes |
| **T6** Voice | Haiku B | `build/vo_cache/**`, `build/vo_final/**`, `build/voice_*.json` | T4, T5 | 29 lines, read-back at least 0.90 each, every line within 0.5 LU of -18 |
| **T7** Assemble and QA | Haiku B | `build/**`, `out/**`, the two contact sheets | T1, T2, T3, T6 | `out/qa_report.json` has `"pass": true` |
| **T8** Post copy check | Haiku C | `linkedin_post.md` | T7 | Numbers in the post match `qa_report.json` and `plan.yaml` facts |

T1, T2, T3, T4 and T5 can all run at the same time. T6 can start as soon as T4 and T5 are done; it does not need any clip.

### 10.3 Commands

```bash
cd /Users/vishnunarayanvenugopal/Desktop/VidX
P=projects/vantage_linkedin_video

.venv/bin/python -m pytest $P/tests -q                      # T5
.venv/bin/python $P/render_cards.py                         # T3  -> cards/png/*.png, cards/manifest.json, cards/contact_sheet.jpg
.venv/bin/python $P/build_vantage_linkedin.py facts         # T4  recounts every facts[].recheck against the Vantage tree
.venv/bin/python $P/build_vantage_linkedin.py build --dry-run
.venv/bin/python $P/build_vantage_linkedin.py voice         # T6
.venv/bin/python $P/build_vantage_linkedin.py build         # T7  -> build/clean_16x9.mp4, build/timeline.json
.venv/bin/python $P/build_vantage_linkedin.py captions      #     -> out/*_16x9_1080p.mp4, out/*_4x5_1080x1350.mp4, out/*.srt
.venv/bin/python $P/build_vantage_linkedin.py qa            #     -> out/qa_report.json, both contact sheets
```

### 10.4 T3: `render_cards.py`

Input: `plan.yaml` only. Output: `cards/png/<id>.png` for T01 to T10, PC01 to PC11, AD01a, AD01b and EC01; `cards/manifest.json` (`[{id, png, kind, words}]`); `cards/contact_sheet.jpg` (every card over a mid-grey background, labelled with its id).

- Load the base module by path for the font and shadow helpers, the way `build_promo_v3_vishnu.py:74-78` does: `bp.font(px, weight)`, `bp.shadowed(...)`, `bp.spaced(...)`, `bp.text_w(...)`. Do not call `bp.title_png`; its colours are MomentIQ's.
- **Provenance lint, before drawing anything:** for every proof card, read `source` (and each `extra_sources[].source`) from the Vantage repo and assert every needle is in the file text. On a miss, exit 1 and print the card id and the needle.
- Draw only the strings in `show`, `caption`, `path_chip`, and the title fields. Never a string that is not in `plan.yaml`.
- Assert for each PNG: size 1920x1080, mode RGBA, no non-transparent pixel below y = 840 or within 64 px of an edge (the paper and ink panels count as non-transparent).
- The Vantage mark for T02 and EC01 is drawn from the geometry in `plan.yaml` (`overlays.end_card.elements[0]`), scaled from its 32-unit grid.
- Acceptance: the worker opens `cards/contact_sheet.jpg` and confirms every card is legible, nothing is clipped, and code lines do not wrap.

### 10.5 T4: `build_vantage_linkedin.py`

Model it on `projects/momentiq_tech_explainer/build_promo_v3_vishnu.py`, which imports `build_promo_v3.py` as `bp` and overrides parts of it. Read both files first. Stages: `facts`, `voice`, `build`, `captions`, `qa`, `all`.

**Set-up (same pattern as `build_promo_v3_vishnu.py:74-93`):**

```python
bp.V3 = HERE / "build";  bp.WORK = bp.V3 / "work";  bp.SHOTS = bp.V3 / "shots"
bp.VEO = HERE / "flow_clips"
bp.OUT_MP4 = bp.V3 / "clean_16x9.mp4"          # clean master, no captions
bp.LINES = [(l["id"], l.get("say") or l["text"]) for l in plan["lines"]]
bp.VOICE_ENV = plan["voice"]["env"];  bp.VOICE_MOOD = plan["voice"]["mood_profile"]
BUCKET = {l["id"]: plan["voice"]["emotion_to_ref"][l["emotion"]] for l in plan["lines"]}
bp.build_groups = build_groups                 # bp.resolve_timeline() calls this by name
```

**What to reuse unchanged:** `bp.run`, `bp.probe`, `bp.disk_guard`, `bp.zero_cost_env`, `bp.readback_ratio`, `bp.norm_words`, `bp.lufs_of`, `bp.resolve_timeline`, `bp.anchor_time`, `bp.title_segments`, `bp.render_shot`, `bp.final_render`, `bp.font`, `bp.FPS`, `bp.COVER`, `bp.VT`.

**What to copy and adapt:**

| Stage | Copy from | Change |
|---|---|---|
| `voice` | `build_promo_v3_vishnu.py:108-179` (`stage_voice`) | Paths under `build/`. Nothing else. |
| voice finalize | `build_promo_v3_vishnu.py:185-239` (`finalize_voice_vishnu`) | Replace the hard-coded "22 lines" in the log with `len(bp.LINES)`. Assign it to `bp.finalize_voice`. |
| shot fit | `build_promo_v3_vishnu.py:253-273` (`_render_shot_fit`) | Keep the 6 % cap on extra slow-down. |
| build | `build_promo_v3.py:849-885` (`stage_build`) | Do **not** call `bp.stage_build`: it requires exactly ten Veo clips and a montage group. Write your own with the same order of steps and `extra_montage = 0.0`. |
| audio | `build_promo_v3.py:758-769` (voice bus) and `:814-826` (two-pass loudnorm) | Do **not** call `bp.build_audio`: it looks for a montage group and two cues. Use one music bed as described below. |
| QA | `build_promo_v3_vishnu.py:279-362` (`stage_qa`) | New limits from `plan.yaml` `qa:`; remove the "all 10 Veo" and "Moment I Q" parts. |

**`build_groups(extra_montage)`**: turn each `plan.yaml` group into the dict shape `bp.resolve_timeline` expects (`id`, `lines`, `pre`, `post`, `shots`).

- `flow:<n>` → `dict(kind="veo", src=flow_clips/scene_NN.mp4, ss=…, fixed=…, w=…, speed=…, tag=f"flow{n:02d}")`. If `flow_manifest.json` marks the scene `substituted`, use the source and `ss` from `plan.yaml` `flow.substitutions`.
- `vids:<id>` → `dict(kind="vids", src=<export file>, ss=<scene start from vids_scene_map.json> + ss, …, tag=f"vids{id}")`.
- `fixed: "L12"` → `lambda b: b["L12"]` (the base passes the beat table to callables).
- Default `w` is 1.0 and default `speed` is 1.0.
- Drop groups whose lines were trimmed (`voice.trim_order_if_over_165s`).
- If `aroll/aroll_close.mp4` exists, replace g28 as described in `aroll_variant`. The base already supports `aroll` groups (`build_promo_v3.py:438-440`).

**After `bp.resolve_timeline`**, resolve `cont: true`: for each such shot, `ss = previous.ss + previous.dur * previous.speed`, where "previous" is the shot before it in the same group.

**Overlays**: build the list `bp.title_segments` needs. For each shot with an overlay: `a = shot.t0 + off`, `b = min(a + dur, shot.t0 + shot.dur)` (so `dur: 99` means "to the end of the shot"); for EC01, `b = tl["total"]`. Each entry is `dict(group, type, png=cards/png/<id>.png, a, b, text, words)`. Title lint: titles at most 12 words, proof cards at most 45; no banned string.

**Rendering shots**: loop as `bp.render_all_shots` does (`build_promo_v3.py:600-622`), but dispatch on kind. Flow shots go through `_render_shot_fit`. Vids shots have no overlay and use this filter, which adds a slow 3 % push-in so a held text card never reads as a frozen frame (`n` = frame count of the shot):

```
fps=30,scale=3840:2160:flags=lanczos,zoompan=z='1+0.03*on/{n}':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d=1:s=1920x1080:fps=30,setsar=1,format=yuv420p
```

**If a shot does not fit its clip:** the fit wrapper stops when a shot would need more than 6 % extra slow-down. At the estimated pace every shot fits with room to spare; the tightest are g12 (Flow 09), g15 (Flow 12) and g28 (Flow 16). If the real voice runs slower and one of them stops the build, lower that shot's `speed` in `plan.yaml` (not below 0.85), or for g28 lower `post` from 3.2 to 2.6, and rebuild. Do not raise the 6 % cap.

**Source checks before rendering** (fail with a clear message):

- Each Flow clip exists, is at least 7.5 s long and at least 1280 px wide; mean luma (`signalstats` YAVG at 2 s and 6 s) above 40, or above 22 for scene 13.
- The Vids export is 1920x1080 and 58 to 62 s long; at each scene boundary in the map, the mean luma 0.75 s before and 0.75 s after differs by more than 60.

**Audio**: voice bus as in the base. Music: measure with `bp.lufs_of`, set gain so it sits 17 LU under the voice bus, start 20 s in, fade in 1.2 s, fade out 2.5 s. Swells: multiply by up to 1.585 (+4 dB) with a 1.2 s ramp at the start of g07 for 3.7 s, and from the start of g28 to the end (`volume=…:eval=frame`). Duck with the base's `sidechaincompress` line. Sum, trim to the timeline length, then the base's two-pass loudnorm to -14.0 LUFS and `alimiter=limit=0.84`.

**`captions` stage**:

1. For each line, get word timestamps from `mlx_whisper` (`word_timestamps=True`, model `mlx-community/whisper-large-v3-turbo`) on `build/vo_final/<id>.wav`. Map them in order onto the words of the caption `text`. If the counts differ by more than 2, split the line's duration in proportion to character count instead.
2. Chunk: break at sentence ends first, then greedily so each chunk is 3 to 7 words and fits 2 lines of 38 characters. Chunk start = `voice_start[line]` + first word start. Chunk end = the next chunk's start, or the line's end + 0.15 s. Minimum 0.7 s.
3. Write `out/vantage_linkedin.srt`.
4. Render one transparent PNG per chunk for each format, plus `blank.png`.
5. Build an `ffconcat` list (blank and chunk PNGs with `duration` lines, last file repeated) and encode it to `build/work/captions_16x9.mov` with an alpha codec (`-c:v qtrle`, or `-c:v png` if that fails), 30 fps constant. Assert its duration is within one frame of the timeline length. Same for `captions_4x5.mov`, whose frames also carry the static title band and footer.
6. 16:9: `[clean][captions]overlay=0:0:eof_action=pass,format=yuv420p`, video `h264_videotoolbox` at 12M, audio copied.
7. 4:5: `[clean]scale=1080:608,setsar=1,pad=1080:1350:0:250:color=0x0F172A[bg];[bg][captions4x5]overlay=0:0:eof_action=pass,format=yuv420p`, 10M, audio copied.

One overlay input per pass, never more. The base script notes that several looped PNG overlays in one graph can stall FFmpeg.

**`facts` stage**: run every `facts[].recheck` in `plan.yaml` against the Vantage tree (`count_regex`, `json_path`, `json_len`, `count_glob`). Exit 1 on any mismatch and print the fact id, the expected value and the value found.

### 10.6 T5: `tests/test_plan_lint.py`

Pure checks on `plan.yaml`, no media needed:

- Line ids are unique and in order; every group's lines exist; group order covers every line exactly once.
- Every overlay id used by a shot is defined; every defined overlay is used.
- Flow scenes 1 to 20 are each used by at least one shot; Vids scenes V1 to V5 too.
- No shot has more than one overlay; no Vids shot has an overlay.
- No on-screen string (captions, titles, Vids copy, proof-card `show` and `caption`) contains a banned string, apart from the listed exemption.
- No string anywhere in the file matches a secret pattern in `qa.secret_patterns`.
- The joined Flow prompt for each scene contains the style lock and the negative, and does not contain the element shorthand names in capitals.
- Every caption `text` and its `say` form have the same number of sentences.

### 10.7 T7 acceptance: what `qa_report.json` must show

| Check | Limit |
|---|---|
| Duration | 125 to 170 s, and within 0.15 s of `timeline.json` |
| 16:9 format | 1920x1080, 30 fps, h264, AAC 48 kHz stereo |
| 4:5 format | 1080x1350, 30 fps, h264 |
| Loudness | -14.0 LUFS ± 0.5, true peak at or below -1.5 dBTP, on both outputs |
| Black frames | 0 (`blackdetect=d=0.04:pic_th=0.98:pix_th=0.10`) |
| Frozen segments | 0 on the clean master (`freezedetect=n=-55dB:d=0.5`) |
| Placeholder text | 0 hits across captions, titles, Vids copy and proof cards |
| Secret patterns | 0 hits |
| Proof-card provenance | every needle found |
| Facts recheck | every recheck passes |
| Sources used | all 20 Flow scenes and all 5 Vids scenes, apart from trimmed optional groups and recorded substitutions |
| Voice | 29 lines (or fewer after a recorded trim), 3 reference clips used, each line read-back at least 0.90 and within 0.5 LU of -18; final mix read-back at least 0.92 |
| Captions | at most 2 lines of 38 characters; every spoken word in exactly one chunk |
| Contact sheets | 16 frames for 16:9 at `…/brain/f941d749-…/vantage_linkedin_contact_sheet.jpg`; 12 frames for 4:5 at `…/vantage_linkedin_4x5_contact_sheet.jpg`; time stamped on each tile |
| Visual review | The worker opens both sheets and a 5-frame Vids sheet and confirms: no stray text in any Flow plate; Vids copy matches `plan.yaml` exactly; no overlay touches the caption zone; the end card URL reads `github.com/vishnunarayanvenugopal/Vantage` |

The final report to you should give the two output paths, the duration, the loudness, the credits spent, any substitution or trim, and both contact sheets.

---

## 11. LinkedIn post copy

Also in `linkedin_post.md`, with a short variant and a first comment.

### Video title (LinkedIn "title" field)

I built my own personal AI agent. Here's the architecture.

### Post

Everyone is building AI agents for work. I built one for my own life.

It's called Vantage, and the whole system runs on one rule:

Code knows shapes. Data knows subjects.

The runtime only understands generic things: a table, a field, a goal, a formula, a chart block. Everything about me (what I track, my targets, my formulas, my dashboards) is stored data that I approved with a single "yes".

The design decisions I'd defend in any review:

→ The model proposes data. Never code, never SQL.
→ The model never does arithmetic that reaches the screen. A deterministic engine parses each stored formula and computes the number.
→ Every turn, the model declares what it did: read, staged, or saved. The server compares that claim with the real tool trace. If they disagree, the reply is sent back. There is a line in the code I'm fond of: "Chat is not the table."
→ The model runs in a subprocess with an allow-listed environment, so database credentials never reach it.
→ Each workspace sits behind Postgres row-level security. Stored secrets are encrypted with AES-256-GCM.
→ Not everything needs a model. The nightly audit runs deterministic rules first, then one small model call, and only flags things for me to approve. The morning brief uses no model at all.
→ The rule is a test, not a guideline. Put a subject word like "calorie" in the generic engine and the suite fails. The same rule file binds the coding agents that work in the repo with me.

Stack: Node 22, strict TypeScript, PostgreSQL 16, Vertex AI, one small VM. About fifty tools, 379 reusable chart blocks, 150+ test files.

It's a personal project and it has gaps. They're written down in the repo, right next to the rule.

My takeaway: a personal agent isn't a chatbot with your data. It's a system you can read, test, and own.

Repo: https://github.com/vishnunarayanvenugopal/Vantage

What is the one thing your own agent should never be allowed to do?

P.S. The narration is my own voice, cloned and synthesized locally. Visuals: Google Flow and Google Vids, assembled with FFmpeg. Music: "Signal To Noise" by Scott Buckley, CC BY 4.0.

#AIAgents #PersonalAI #AgenticAI #SoftwareArchitecture #TypeScript #PostgreSQL #LLM #BuildInPublic

---

### Shorter variant (about 600 characters, for a repost or the teaser cut)

Everyone is building AI agents for work. I built one for my own life.

One rule runs the whole thing: code knows shapes, data knows subjects.

The model can only propose data. A deterministic engine does the math. And every turn, the server checks what the model claims it did against the real tool trace.

"Chat is not the table."

Architecture walkthrough in the video. Repo: https://github.com/vishnunarayanvenugopal/Vantage

#AIAgents #PersonalAI #SoftwareArchitecture #BuildInPublic

---

### First comment (optional)

Rules file the agents and I both work under: governance/data-driven-design.md in the repo. The "Known gaps" table at the bottom is the honest part.

---

## 12. Open items and risks

| Item | Risk | What the plan does about it |
|---|---|---|
| Repo may be private; no licence file | The CTA points nowhere | Check the link signed-out before posting. The copy never says "open source". |
| Google Vids steps were written blind | A menu name may differ | Steps state the end state for each step; the agent records real labels; the assembler re-checks the export. I could not open Vids or search the web from this session. |
| "Omni 1.2 Flash" is a model I have no reference for | It may not suit this look | It is used only as one extra take on four hero scenes; Veo 3.1 Lite carries the rest. |
| Hands in generated video | Extra or fused fingers | Acceptance list rejects them; re-roll reserve; substitution table. Six of the 20 scenes include a hand. |
| TTS pronunciation of "Vantage", "Siri", "Postgres", "allow-listed" | A misread word | Every line has a Whisper read-back gate at 0.90 with up to three synthesis rounds. |
| Disk: 18 GiB free today, the guard is 12 GiB | A build stops midway | Preflight checks it; shots are deleted after each render, as in the base script. |
| Voice-driven length | The cut runs long | Two optional lines with a fixed trim order. |
| Flow scene 13 is a night scene | Could trip the black-frame check | The prompt asks for a well-exposed image; the source check requires a minimum mean luma before it is used. |
