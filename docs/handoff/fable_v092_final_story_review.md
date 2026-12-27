# VidX v0.9.2 — Final Storyline & Showrunner Review

**Reviewed:** `configs/story_v091_feelgood_6ch_film.yaml` (2,393 lines, 147 beats, 51 narration lines)
**For:** the final 4K YouTube master (`v0.9.2`, 3840×2160, Chatterbox-Turbo neutral narration)
**Reviewer:** Claude Fable, 2026-12-26

**How to read this review**

- I read only the YAML. I did not watch footage or open any other repo file, so every story-to-visual finding compares the narration with the beat's `whats` metadata. Items that need eyes on the clip are marked **verify**.
- Durations are hand-computed from `in_sec`/`out_sec` at the config's `vo_wpm: 140` plus the 0.36 s lead-in. They are nominal and will shift once Chatterbox-Turbo lines are measured.
- `L123` means line 123 of the YAML.
- Where I suggest a key the YAML does not already use, I say so. I could not check what the compiler supports.

---

## Verdict

The feel-good rewrite worked. There is no "strangers", "stuck", "nowhere to sleep", police, crime-scene or suicide content left in any narration line, caption or card, and no dread track is assigned anywhere.

The film is not ready to render as-is. Four things stand between this config and a clean master:

1. **A new repetition problem replaced the old one.** "Grinning" (6×), "pure" (8×), "whole" (12×), "two friends / one bike" (5×) and "a thousand laughs" in two consecutive lines will read as the same tic the viewer complained about.
2. **Three narration lines run into live-audio beats** where no narration is allowed, and seven more overrun their clips.
3. **About a dozen lines promise something the clip metadata does not show**, most seriously in Chapter 6, where the ride-home narration plays over forest-trail footage and the morning-terraces line plays over a hut interior.
4. **The config is still 1920×1080** and the disk cannot hold a 4K master plus intermediates until the v090 render is removed.

Nominal runtime is 15:11 before narration-driven expansion. Narration is about 1,344 words, which covers roughly 63% of the runtime. Live and native audio covers about 77 s (8%). Cutting narration to about 1,200 words, as proposed in Appendix A, fixes most overruns and gives the real audio room.

---

## Must-fix before the 4K render

| # | Fix | Where |
|---|-----|-------|
| 1 | Trim narration that collides with live audio: tent-staking, Chechi, Santa party | L472, L685, L1730 |
| 2 | Add captions to the two uncaptioned live conversations | L1935 (`ch5_17`), L2193 (`ch6_09`) |
| 3 | Rebuild Chapter 6 so narration matches clips (hut vs terraces, trail vs ride home) | L2075–L2319 |
| 4 | Remove the duplicated ending ("five summits… a thousand laughs" twice in a row) | L2270, L2327 |
| 5 | Break the new word tics (grin, pure, whole, two friends, hairpin) | Appendix A |
| 6 | Reorder the coconut-country montage so each named thing is on screen when named | L1205–L1277 |
| 7 | Merge the two Chapter 4 thrill runs into one build that pays off on the gaur | L1322–L1409 |
| 8 | Replace "a village famous for its mystical forest magic" | L2081, L2070 |
| 9 | Introduce Chechi before the narration relies on her name | L685 |
| 10 | Add a Chapter 2 marker; rename the second "POONDI" title | L611–L614, L2069 |
| 11 | Clone the config to v092 at 3840×2160 with a new `outputs.tag` so v091 is not overwritten | L32–L33, L41 |
| 12 | Free disk to at least 25 GiB before starting; run a 20 s 4K smoke test of every VFX type | Section 4 |

---

## 1. Feel-good, exciting, happy-memory arc

### Remnant scan

| Banned motif | Narration hits | Notes |
|---|---|---|
| strangers | 0 | Clean. |
| stuck / nowhere to sleep | 0 | "trails with nowhere to be" (L2215) is benign but reuses the word; swap to "no schedule". |
| no plan to stay | 0 direct | One soft echo: "We ended up staying two, three unhurried days" (L2215). Fine once. |
| police / crime / suicide / heartbreak | 0 | Only in header comments (L8–L9, L79). `memory_cutaways` holds the axe plate only. |
| dread music | 0 | Only never_alone, the_farmer, landforms, distant_sun are assigned. |
| "plan" wording | 3 + title | "funnier plan" (L233), "other plans" (L1005), "can't plan" (L1096), plus "UNPLANNED" on the end card (L2362). Keep the title and L1096, which earns it; reword the other two. |

Three lines carry a faintly downbeat note. None is bleak, but each is cheap to brighten:

- **L1005** "The upper village is private land, so we paused at the gate" is the one "we weren't let in" moment in the film. Reframe as a stop, not a barrier.
- **L755** "Chechi's eyes filled with tears" cuts straight to a clip described as her "smiling out front" (L776). Say "happy tears" so words and picture agree.
- **L427** "Dead silence" is fine for a thrill beat; "Total silence" reads better in a neutral voice.

### The new repetition tics

This is the main arc risk. Counts are across all 51 narration lines.

| Word or phrase | Count | Lines |
|---|---|---|
| whole | 12 | L188, L472, L522, L790, L875, L1125, L1430, L1730, L1832, L1970, L2081, L2169 |
| "the whole mountain" / "half the mountain" | 4 | L1430, L1896, L2081, L2169 |
| laugh / laughter / laughing | 9 | three consecutive lines in Ch.5: L1896, L1970, L2014 |
| pure / purely | 8 | L285, L352, L625, L755, L833, L1211, L1472, L2014 (plus "PURE GRATITUDE" at L2070) |
| grin / grinned / grinning | 6 | L875, L1430, L1472, L1514, L1631, L1673, all within about four minutes |
| hairpin | 6 | L1125 (×2), L1285, L1328, L1472, L1556 |
| two friends | 5 | L135, L188, L555, L1430, L2327 (plus the hero subtitle at L172) |
| "pure postcard" | 2 | L833, L1472 |
| "a thousand laughs" | 2 | L2270 and L2327, back to back |
| whooping / "like kids" | 2 each | L1125, L1386 / L1386, L1673 |
| gift / gratitude / magic | 2 each | L2081 and L2215 / L2081 and L2270 / L2014 and L2081 |

Targets: "grin" at most twice, "pure" at most twice, "whole" at most four, "two friends" in the cold open and epilogue only. The rewrites in Appendix A meet these.

Two structural repeats to fix:

- **Ooty and Kodaikanal are the same joke.** L875: horns, crowd, "grinned the whole way through". L1472: horns, hairpins, "rolled right through it, grinning". Give Kodaikanal its waterfall instead (it is on screen at L1482 and never mentioned).
- **Superlatives contradict each other.** Wayanad's card says "BEST VIEW OF THE TRIP" (L495), the narration says "Best five hundred rupees of the whole trip" (L472), and Poondi is "the best campsite of the whole trip" (L1832). Keep "best" for Poondi.

### Chapter by chapter

| Chapter | Nominal length | Feel | Notes |
|---|---|---|---|
| Cold open | 0:26 | Strong hook | The narration runs over the hero title reveal (33 words against 15.7 s). End the line before `cold_05` so the title lands on music alone. |
| 1. Bengaluru to Wayanad | 2:23 | Thrilling and funny | Best chapter. The elephant reveal is talked over (L321 spans into `ch1_19`). The heartbeat keeps running over the ride back to the gate (L461) after the narration has already laughed. |
| 2. Sunrise, Maggi, Chechi | 1:14 | The heart of the film | Shortest chapter and it has no on-screen chapter marker, so viewers see "CHAPTER 1" then "CHAPTER 3". Chechi is never introduced. |
| 3. Ooty and Kinnakorai | 2:46 | Warm | "Day two" (L932) is day three of the trip. The elder's captions read like raw machine translation (L1066, L1082). |
| 4. Forest loop to Kodaikanal | 3:05 | Exciting but choppy | Seven music states in about 64 s (L1322–L1466). The first thrill run builds to nothing. |
| 5. Poondi Christmas | 2:56 | Festive | The real party music works. The second native-music beat is too short to register (4.8 s with 1.5 s fades each side). |
| 6. Poondi days and home | 2:22 | Weakest | Narration and pictures drift apart; about 42 s of dim hut interior; the ending says the same thing twice. |

The running axe gag (L135 "ridiculous pile of luggage", L198, L233, L625, L654) is a proper setup and payoff that ends in Chapter 2. It does not repeat the way the old lines did. A one-line callback in the epilogue would close it.

"Five summits" is never counted for the viewer. Listing the five names on the end card eyebrow (L2361) would pay off the title: `WAYANAD · OOTY · KINNAKORAI · KODAIKANAL · POONDI`.

The hero title says "FIVE SUMMITS" (L171) and the end card says "FIVE SUMMITS UNPLANNED" (L2362). Pick one.

---

## 2. Connected voice flow, fades and native audio

### Narration that does not fit its clips

Margin is clip time minus estimated narration time. Negative means the compiler must stretch the clip or the line spills into the next beat.

| Line | Beat | Words | Est. | Clip time | Margin | Next beat |
|---|---|---|---|---|---|---|
| L472 | `act2_31_cliff_offer` | 33 | 14.5 s | 11.1 s | **−3.4 s** | **live dialogue** |
| L685 | `ch2_45_thanking_chechi` | 31 | 13.6 s | 13.55 s | **−0.1 s** | **live dialogue** |
| L1730 | `ch5_08_christmas_selfie` | 25 | 11.1 s | 10.7 s (3 locked) | **−0.4 s** | **native music** |
| L1172 | `ch4_01_topo_route_card` | 37 | 16.2 s | 12.4 s | −3.8 s | narration |
| L321 | `ch1_18_bandipur_silent_approach` | 32 | 14.1 s | 11.2 s | −2.9 s | narration |
| L790 | `ch3_01_topo_route_card` | 28 | 12.4 s | 9.9 s (1 locked) | −2.5 s | narration |
| L368 | `act2_22_wayanad_hills` | 29 | 12.8 s | 10.4 s | −2.4 s | narration |
| L625 | `ch2_41_maggi_stove` | 30 | 13.2 s | 11.0 s | −2.2 s | narration |
| L1430 | `ch4_14_forest_guards_cheer` | 42 | 18.4 s | 16.6 s (1 locked) | −1.8 s | narration |
| L555 | `act2_36_campfire_pit` | 26 | 11.5 s | 10.9 s | −0.6 s | narration |

Under 0.6 s of margin, so at risk once the voice changes: L135, L233, L427, L585, L755, L1386, L2081.

Re-measure every line after Chatterbox-Turbo synthesis and reset `vo_wpm` (L53) to the measured mean before compiling. These budgets were tuned for a different voice.

### Live and native audio handoffs

Fade values below are starting points to tune by ear, not measured settings.

| Beat | Nominal time | Length | Now | Recommended |
|---|---|---|---|---|
| `cold_01_checkpost` (L92) | 0:00 | 6.6 s | Pre-lap 0.33 s on the first beat of the film | There is nothing to pre-lap over. Check the compiler clamps this. Open on a 0.5 s fade from black and silence. Drop the heartbeat for 0.4 s on the cut to the elephant. |
| `act2_33_tent_staking` (L501) | 2:16 | 3.65 s | Pre-lap 0.30 s; narration overruns into it | Trim L472 to 24 words. Start the score duck 0.5 s before the cut. Let the staking chatter tail 0.5 s under the distant_sun swell at L527. |
| `ch2_46a/b` Chechi (L716, L733) | 3:32 | 18.4 s | Pre-lap 0.4 s; score ducked 12–14 dB; hard cut out; track changes on the same cut | See the Chechi plan below. |
| `ch3_17/18` elder (L1058, L1074) | 6:00 | 13.5 s | Pre-lap 0.3 s each | Raise the first pre-lap to 0.6 s. Leave 0.6 s of room tone after "Your name is Vishnu" before L1096 starts. Move the track change at L1130 off the narration start. |
| `ch5_09/09b` Santa party (L1781, L1796) | 11:01 | 15.1 s | Fade 1.6 s; narration overruns into it | See the Poondi plan below. |
| `ch5_13` ridge party music (L1873) | 11:44 | 4.8 s | Fade 1.5 s each side, leaving about 1.8 s at full level | Extend `out_sec` to about 9.0 (the comment at L1872 says the music runs all 14 s) or cut the fade to 0.8 s. |
| `ch5_17_fireside_local_chat` (L1935) | 12:04 | 7.5 s | Pre-lap 0.3 s; **no caption** | Add a caption. Bring the fire crackle up 0.5 s before the cut. |
| `ch6_09_hut_locals_chat` (L2193) | 13:44 | 7.0 s | Pre-lap 0.3 s; **no caption**; the first half of the same take was used seven beats earlier | Add captions from the transcript in the comment at L2192. Play the take continuously (see section 3). |

**Chechi plan (L679–L779).** This is the most important audio moment in the film.

1. Shorten L685 to about 20 words so it ends at least 3 s before `ch2_46a`. The table sound of `ch2_46` then carries the gap.
2. Start ducking the_farmer 0.8 s before the cut to `ch2_46a`. Raise the pre-lap at L723 from 0.4 to about 0.7 s so her shop is heard before it is seen.
3. During `ch2_46b`, fade the_farmer fully out rather than holding it at −14 dB. Chechi's shy laugh should sit on room tone alone.
4. Caption what Chechi says. Both current captions (L724, L740) are the riders' words. If she answers in `ch2_46b`, subtitle it; if her answer runs past 55.4 s, extend `out_sec`.
5. On the cut to `ch2_48`, let the laughter tail about 0.6 s under the new shot, bring distant_sun in from silence over 1.5 s, and start L755 no sooner than 1.0 s after the cut. That turns the current hard track switch (L743 to L760) into a clean handoff.
6. Time L755 so "we still message her" lands on `ch2_49`, the shot of her smiling at the shop front.

**Poondi Christmas plan (L1724–L1840).**

1. Trim L1730 to 21 words so it ends about 1.3 s before `ch5_09`.
2. The three Santa stills (`ch5_08b/c/d`) come from the same recording (#187) as the party music. A true J-cut is available: move `ch5_09` `in_sec` from 0.4 to about 4.0 and start the #187 audio at 0.4 underneath the stills, low and rising. Picture and sound then join in sync at the cut with no repeated music. This needs a pre-lap of about 3.6 s on a native-music beat and some overlap with the narration tail; **verify** the compiler and the "no narration may touch" gate allow it. The safe version is a 1.2 s pre-lap that starts after the narration ends.
3. Add an on-screen label during `ch5_09`, such as "REAL SOUND · POONDI VILLAGE, 25 DEC". Fifteen seconds with no narration is right, but viewers should know the music is real.
4. The comment at L1779–L1780 promises a front-then-rear angle change, but both beats use the front lens (L1782, L1797). Switch `ch5_09b` to the rear lens of #187 if it exists, or correct the comment. Fifteen seconds on one angle is long.
5. On the exit, the film jumps from misty afternoon to night on a 0.4 s crossfade (L1810–L1811). Let the party music tail 2.0–2.5 s over the fairy-light shot (`ch5_10`) as the score returns. Start L1832 with "When night fell" so the narration bridges the jump.
6. `ch5_20` and `ch5_21` (15 s, no narration) are a good place to lift the real campfire sound and drop the score about 6 dB.
7. **Verify** whether the midnight party clips (#192 at L2009, #204 at L2026) have party music on the camera audio. If they do, `ch5_23` deserves the native-music treatment more than `ch5_13` does.

### Sentences that should flow across cuts

| Cut | Recommendation |
|---|---|
| `ch1_18` to `ch1_19` | Narration should finish before the elephant appears. Play the elephant on heartbeat alone for 5 s. Set `vo_span: 1` on L322 with the shorter line. |
| `ch1_19` to `ch1_20` | Start "Goosebumps" about 0.4 s before the cut and slam the music back on the cut. |
| `act2_28` to `act2_29` | End the heartbeat at `act2_28`. `act2_29` is the release: remove `thrill` (L461) and bring the_farmer back there. |
| `act2_29` to `act2_31` | "Back at the gate…" describes `act2_29`. Start the line over its last second. |
| `ch2_49` to `ch3_01` | Start "Chechi's blessing carried us…" during the 0.75 s crossfade so her name lands on her face and the rest on the map. |
| `ch3_08` to `ch3_09b` | Day change with no bridge. "The next morning…" is enough. |
| `ch4_10` to `ch4_11` | Start "And then, out of the mist" over the last 2 s of the fog shot so "a black gaur" hits as the image appears. At present the word "gaur" lands as the 4.1 s plate leaves. |
| `ch5_23` to `ch6_01` | Let the fire and night air tail out under `ch5_25`, hold half a second of near-silence, then bring in morning ambience before the title. |

### Music state changes

There are 25 music state changes in about 15 minutes. Three are too busy or too abrupt:

- **Chapter 4, L1322–L1466.** Off, landforms, off, never_alone, distant_sun, never_alone in about 64 s. After the single thrill run (section 3), stay on never_alone through the guards and Kodaikanal. Drop the 17 s distant_sun island at L1435–L1461.
- **Chapter 5, L1678–L1719.** A 17 s island of the_farmer inside never_alone. Remove it, or use the_farmer for the whole fireside block (L1890–L2001) and bring never_alone back for the midnight party.
- **Track changes that land on a narration start with a hard cut:** L373, L966, L1130. Give each a 1.5 s crossfade that finishes before the voice enters.

The heartbeat bed is used five times (cold open, Bandipur, tiger walk, dung hairpins, gaur). Merging the two Chapter 4 runs brings it to four.

End of film: hold the end card at least 10 s and fade the music over about 3 s. YouTube end-screen elements need the last 5–20 s, so keep that stretch free of narration and important text in the lower corners.

### Chatterbox-Turbo neutral narration

I have not tested this engine against this script, so treat these as checks to run.

- **One voice throughout.** The `emotion` keys previously selected different voice references. With a neutral voice, use one reference clip and one fixed seed for all 51 lines, or the timbre will drift from line to line.
- **Excitement now has to come from the writing.** Lines that leaned on a thrilled delivery will sound flat if shouted in a neutral voice: "Don't even breathe!" (L321), "Pure goosebumps!" (L352), "whooping like kids!" (L1386). The rewrites use short declarative sentences instead. Keep to one exclamation mark per line at most.
- **Punctuation.** Replace "..." (L321, L427, L755) with a full stop. One-word questions ("Honestly?" at L2014, "The axe?" at L654) are a known weak spot for flat voices; audition them.
- **Pronunciation.** Audition these before the full run and respell in the text sent to the voice only, never in captions: Chechi, Kinnakorai, Poondi, Kodaikanal, Wayanad, Bandipur, Nilgiris, Ooty, Bengaluru, Maggi, gaur, tusker.
- **Round-trip check.** Transcribe each synthesized line and compare with the script to catch dropped or mangled words.
- **Level.** Normalize every line to the same loudness before the mix so narration does not jump between beats, then mix to −14 LUFS (L35) with true peak at or below −1 dB.

---

## 3. Story-to-visual match

| Line | Beat | Narration says | Clip metadata says | Fix |
|---|---|---|---|---|
| L135 | `cold_03/04` | "One white bike… a ridiculous pile of luggage" | Poondi terraces | Point at what is on screen ("views like this"). The title card supplies bike and friends. |
| L188 | `ch1_10` | "the whole route on one map"; "five mountain ranges" | Card shows the Chapter 1 leg only | "First leg… five summits still ahead". They are summits, not ranges. |
| L285 | `ch1_16` | "river bridges" | One bridge | Singular. |
| L321 | `ch1_18/19` | "a massive wild tusker could step out" | Elephant already on screen for the second half of the line | End the line before the reveal. **Verify** the animal has tusks, or say "elephant". |
| L368, L398 | `act2_22`–`26` | "the road ran out at a lone forest temple", then the road narrows again | No clip shows a temple; the road ends twice | Drop the temple from L368; mention it once in L398 as where the lane leads. |
| L427 | `act2_27`–`29` | "I sprinted back down" | `act2_29` is "rolling up to the hillside gate" | "I was back at the bike in record time". **Verify** the clips read as on foot. This is also the only "I" in a "we" film. |
| L555 | `act2_36` | "our tiny campfire" | "A roaring orange campfire pit" | Drop "tiny". |
| L654 | `ch2_43` | Narrator delivers the axe verdict | Vishnu "close to the lens as he talks" | A narrator over visibly moving lips. Use his real audio if it is usable, or pick a window where he is not speaking. **Verify.** |
| L685 | `ch2_45` | Chechi named with no introduction | Freeze-frame cutout of a "person" | Introduce her. **Verify** the frozen cutout (L691–L696) is Chechi and not a rider. |
| L755 | `ch2_48/49` | "eyes filled with tears" | Riders gearing up; then owner "smiling out front" | "happy tears". |
| L904 | `ch3_08` | "One very confident monkey" | "Monkeys" (plural) | "some very confident monkeys". |
| L932 | `ch3_09b` | "Day two" | Clip dated Dec 23, the third day | "The next morning". |
| L1005 | `ch3_13` | "paused at the gate" | No gate in the description | "stopped where the lane meets the colourful houses". |
| L1096 | `ch3_19` | "a promise of tea next time" | They were given tea two beats earlier (L1034) | "a promise to come back for tea". |
| L1125 | `ch3_21`–`23` | "tea hills turned gold… valley glowing" | "misty" hillside, "misty hills" | **Verify.** If the footage is misty, use the mist version in Appendix A. |
| L1172 | `ch4_01` | "the wild forest loop" | A one-way route, Ooty to Kodaikanal | "the wildest ride of the trip". The card title at L1180 has the same issue. |
| L1211 | `ch4_02`–`05` | Turbines, horse, buffaloes, vendors, in that order | Vendor, turbines, horse, buffalo, vendor. Narration ends during the horse; buffalo and vendor then play silent for 14 s | Reorder to turbines, horse, buffalo, vendor, vendor and split into two lines. "Hacking… open for us" is not confirmed by the metadata. |
| L1328 | `ch4_08` | "fresh elephant dung on the tarmac" | Winding road; no dung mentioned | If visible, add a pin callout. If not, say "you'll have to take our word for it". |
| L1348 | `ch4_09` | Heartbeat bed | A dark SUV on a hairpin | Not a thrill image. Drop the beat or take it out of the thrill run. |
| L1386 | `ch4_10c/11` | "out of the mist" | Preceding shot is a rocky bend, not fog. "Half a ton" undersells a gaur | Put the fog shot (`ch4_10`) directly before the gaur and move `ch4_10c` up with the climb beats. "Nearly a ton". |
| L1430 | `ch4_14`–`16` | Forest guards flag the riders down | A motorcyclist on a road; no guards in any of the three clips | Acceptable as a told story, but shorten it so it does not promise a scene. |
| L1472 | `ch4_17/18` | Tour vans, horns, hairpins | A waterfall at dusk with people walking, never mentioned | Mention the waterfall. Move the selfie (`ch4_16`, same master #167) after it. |
| L1566, L1584 | `ch4_25`, `ch5_01`, `ch5_01b` | Arrival, map, forest ride, arrival again | Clip #180 (village entrance) closes Ch.4; #174 (forest road) follows the map | Swap `ch4_25` and `ch5_01b` so the forest ride ends Ch.4 and the arrival follows the map. |
| L1590 | `ch5_01` | "we happily swapped four big stops for it" | Unexplained; the decision to stay comes later, at L2215 | Introduce Poondi instead. Change `stat_note` at L1600 to match. |
| L1631 | `ch5_02` | "emerald stepped terraces and flower-painted houses" | First shot is "Village entrance with parked cars" | Lead with `ch5_03` and `ch5_04`, then the parked-vehicles shot on "We parked the bike and just stared". "Flower-painted" is not in the metadata. |
| L1749 | `ch5_08b` | "Santa hats everywhere" | "Person drinks water outdoors" | **Verify** or replace with a frame that shows a Santa hat. |
| L2081 | `ch6_02` | "Morning… golden over the terraces. We unzipped the tent" | Men sitting inside a wooden hut. The tent-door shot is the title beat (L2071). `ch6_04` has a "foggy sky" | Anchor the line to `ch6_03` and `ch6_04`. Describe what is there: flowering trees, tea shack, dogs. |
| L2087, L2193 | `ch6_02`, `ch6_09` | — | The same take is split: 0–6.5 s at `ch6_02`, 6.5–13.5 s seven beats later | Move `ch6_02`'s clip to sit directly before `ch6_09` so the hut scene plays once. |
| L2169 | `ch6_07/08` | "village horses plodded through the fog" | `ch6_08` caption mentions motorcyclists, no horses | **Verify** horses are in `ch6_08`, or set `vo_span: 1`. |
| L2215 | `ch6_10`–`12` | "trails with nowhere to be" | Three hut interiors, then a fourth with no narration | Put the Dec 27 forest-trail clips (`ch6_14`–`16`) under this line. Drop `ch6_12` or `ch6_13`. |
| L2270 | `ch6_14`–`16b` | "the road called us home… the same road" | A forest trail and a narrow footpath | There appears to be no ride-home footage. Shorten the line and play it over the last forest path and the closing vistas. |

**Disclosed reconstructions.** `ch4_11` (L1380) and `ch6_05` (L2117) use pre-rendered files and are not listed in `memory_cutaways` (L80–L86), so this config does not add a stamp to them. **Verify** that "IMAGINED FLASH · MEMORY RECONSTRUCTION" is burned into both files. L2123 ("a walk nobody filmed") is honest and good; keep it.

---

## 4. 4K YouTube export readiness

### What must change in the config

- `width: 1920`, `height: 1080` (L32–L33) need to become 3840×2160 in a v092 copy.
- `outputs.tag: v091` (L41), `plan_id` and `story_id` (L28–L29) need v092 names so the v091 render stays intact as the fallback until v092 passes QA.
- `format_preset: youtube_vlog_16x9` (L31) may pin its own resolution. **Verify.**

### Source resolution

The header (L13) says the flat-stream reframes probe as 1080p. A 4K master is therefore an upscale. It is still worth doing: YouTube gives 2160p uploads a much higher-bitrate stream, which matters most for the fog, fairy-light and campfire scenes that break up badly at 1080p.

- Upscale footage once, late, with a Lanczos scale and at most a light sharpen. Do not sharpen the night clips; a light denoise before upscaling helps them more.
- Render titles, route cards, HUD cards, callouts, captions and memory stamps natively at 2160p. If any VFX uses pixel sizes fixed for 1080p (font size, stroke width, card padding), everything will come out half size. Coordinates in the YAML are normalized (L122, L200), which is a good sign, but the sizes live in code I did not read.
- **Run a 20-second 4K smoke test first** with one beat of each type: route card, depth title, dossier HUD, pin callout, freeze cutout, bokeh title, kinetic callout, a caption, and a memory plate.
- Check the source frame rate. If the clips are 29.97 fps and the master is 30.0 (L34), the render duplicates a frame about every 33 s. Match the source.

### Disk

`df` shows about 18 GiB free on a 96%-full volume. With the 10 GiB floor, only 8 GiB is usable. That is not enough.

Sizes for a 17-minute film (nominal 15:11 plus expansion):

| Video bitrate | Master size |
|---|---|
| 35 Mbps | 4.2 GiB |
| 40 Mbps | 4.8 GiB |
| 45 Mbps | 5.3 GiB |
| 60 Mbps | 7.1 GiB |

Per-beat intermediates at 4K will be at least as large as the master, and larger if encoded at a higher bitrate to survive a second encode. A 40 Mbps master plus 60 Mbps intermediates is about 12 GiB at peak.

- Delete the superseded v090 render and any v090 segment caches before starting. Aim for at least 25 GiB free.
- I did not measure the v090 render or check for local Time Machine snapshots. On APFS, deleted files can stay held by a snapshot, so confirm with `df` that the space actually came back.
- If Chatterbox-Turbo weights are not already cached, their download counts against the floor too.
- If space stays tight, render chapter by chapter and delete each chapter's segments once its chapter file is verified.
- Do not use ProRes intermediates at 4K on this disk. A 17-minute 4K ProRes 422 HQ file is on the order of 90 GB.

### Codec and bitrate

**Recommended: `hevc_videotoolbox` at 40 Mbps average, 55 Mbps peak.** YouTube's guidance for 2160p SDR at 30 fps is 35–45 Mbps. YouTube re-encodes everything, so the aim is a clean source, and HEVC from the hardware encoder holds dark gradients better than H.264 at the same bitrate.

```
-c:v hevc_videotoolbox -profile:v main -pix_fmt yuv420p \
-b:v 40M -maxrate 55M -bufsize 80M -g 15 -bf 2 -tag:v hvc1 \
-color_primaries bt709 -color_trc bt709 -colorspace bt709 -color_range tv \
-c:a aac -b:a 384k -ar 48000 -ac 2 -movflags +faststart
```

- Use `main10` with `p010le` only if the grade chain is 10-bit from start to finish. Encoding 8-bit frames as 10-bit adds size and fixes nothing.
- Set the colour tags explicitly. Missing tags are the usual cause of washed-out uploads.
- **Fallback: `h264_videotoolbox`**, High profile, level 5.1, at 50–60 Mbps (about 6–7 GiB). Use it only if the HEVC upload misbehaves; it needs more bits for the same quality.
- These flags are from memory of ffmpeg's VideoToolbox options, not tested on this machine. Confirm them on the smoke-test clip.

### Upload checklist

- Upload unlisted and wait for the 2160p stream to finish processing before publishing.
- Tick YouTube's "altered or synthetic content" disclosure. The riders-with-axe plate, the gaur and the waterfall are realistic generated images of events that were not filmed.
- Credit the music in the description. Scott Buckley's tracks are CC-BY and require attribution; check the terms for the Infraction tracks.
- Chapter timestamps for the description, to be re-timed from the final render: 0:00 Cold open · 0:26 Bengaluru to Wayanad · 2:49 Sunrise and Chechi's shop · 4:03 Ooty and Kinnakorai · 6:48 The forest road to Kodaikanal · 9:54 Christmas in Poondi · 12:49 Poondi days and home.

---

## Appendix A — Proposed narration

Each line keeps the author's facts unless marked. "Budget" is the clip time available after the suggested structure changes.

| Line | Beat | Proposed text | Words | Budget |
|---|---|---|---|---|
| L135 | `cold_03` (set `vo_span: 2`) | Eight days through the Western Ghats. Wild elephants, tea-stall laughter, a Christmas party we never saw coming — and views like this. | 21 | 10.7 s |
| L188 | `ch1_10` | First leg: Bengaluru to a cliff edge in Wayanad — two hundred and eighty-five kilometres, with five summits still ahead. | 19 | 12.4 s |
| L233 | `ch1_12` | We packed like survival experts — a stove, torches, camp lights, even an axe. In our heads we were wild-camping legends. Reality had other ideas. | 25 | 11.5 s |
| L285 | `ch1_16` | Over a sunlit river bridge the morning felt wide open — and the green forests of Bandipur Tiger Reserve were just a short ride ahead. | 24 | 12.9 s |
| L321 | `ch1_18` (set `vo_span: 1`) | Inside a tiger reserve, you don't own the road. Everything goes quiet. You watch the bamboo. | 16 | 6.2 s + stretch |
| L352 | `ch1_20` | Goosebumps. And we hadn't even reached Wayanad yet. | 8 | 5.6 s |
| L368 | `act2_22` | Then Wayanad unrolled, ridge after ridge of misty green, and we climbed higher and higher, chasing the last golden light. | 20 | 10.4 s |
| L398 | `act2_25` | The tarmac narrowed to a forest lane leading to a lone temple — and everyone gave us the same warning: tigers and wild boar, after dark. | 25 | 12.2 s |
| L427 | `act2_27` | So of course I marched ahead alone. Total silence. Every rustle was a tiger, every shadow a wild boar. Then a branch snapped — and I was back at the bike in record time, laughing. | 34 | 18.1 s |
| L472 | `act2_31` | Back at the gate, the temple caretaker burst out laughing — and offered us a tent spot on the cliff edge, for five hundred rupees. | 24 | 11.1 s |
| L495 | `act2_32` HUD | `history: "RS. 500 · CLIFF-EDGE ROOM WITH A VIEW"` | — | — |
| L555 | `act2_36` | We lit a campfire and swapped silly stories for an hour, under the biggest sky either of us had ever seen. | 21 | 10.9 s |
| L585 | `act2_38` | Past midnight we were still at the embers, making tiger jokes, until sleep won. | 14 | 6.9 s |
| L625 | `ch2_41` | Staring at our giant bag, we cooked Maggi purely out of guilt — to justify hauling a stove and an axe all the way from Bengaluru. | 25 | 11.0 s |
| L685 | `ch2_45` | Real breakfast was waiting at Chechi's little shop. Chechi means big sister — and she fed us like her own sons. | 20 | 13.5 s |
| L755 | `ch2_48` | When we geared up to leave, Chechi's eyes filled with happy tears. We still message her today — because it was never just food. It was love. | 26 | 12.2 s |
| L790 | `ch3_01` | Chechi's blessing carried us up into the Nilgiris — to Ooty, at over twenty-two hundred metres, where the air turns crisp. | 20 | 9.9 s |
| L875 | `ch3_06` | Ooty greeted us with a symphony of horns and signboards. We waved at everyone and threaded the crowd with frozen fingers. | 21 | 12.4 s |
| L904 | `ch3_08` | The only roadblock all day: some very confident monkeys. | 9 | 5.0 s |
| L932 | `ch3_09b` | The next morning began crisp and sparkling, with a winding mountain road and one name on the map — Kinnakorai. | 19 | 13.5 s |
| L1005 | `ch3_13` | We stopped where the lane meets the colourful houses of the upper village — and the villagers just below waved us straight in. | 22 | 13.4 s |
| L1034 | `ch3_15` | Within minutes we had hot tea, crunchy snacks and a bench inside a little wooden shack — as if we were old friends. | 22 | 14.0 s |
| L1096 | `ch3_19` | Nobody asked for a thing — just our names, and a promise to come back for tea. Some welcomes you simply can't plan. | 22 | 13.5 s |
| L1125 | `ch3_21` (if misty) | Then the afternoon light went soft over the tea hills. We wound out of Kinnakorai bend after bend, singing into the wind, with the valley fading into mist behind us. | 30 | 21.0 s |
| L1172 | `ch4_01` | Next came the wildest ride of the trip — from Ooty's cold peaks down to the sun-baked plains, then all the way back up to Kodaikanal. | 25 | 12.4 s |
| L1211 | turbine + horse | We tumbled out of the hills into coconut country — wind turbines spinning over empty roads, and a lone horse strolling along as if it owned the highway. | 27 | 15.0 s |
| new | buffalo + vendor | Buffaloes dozed beside the stalls while we stopped for fresh green coconuts. Happiness, served in a shell. | 17 | 13.0 s |
| L1285 | `ch4_07` | Then the road tipped upward again, into hazy forest ridges — and every bend felt like the opening scene of an adventure film. | 22 | 12.0 s |
| L1328 | `ch4_08` | Up here the bends got serious — thick forest, first gear, wide eyes — and, you'll have to take our word for it, fresh elephant dung on the tarmac. | 27 | 13.5 s |
| L1386 | `ch4_11` | And then, out of the mist — a black gaur. Nearly a ton of wild bison, right at the road's edge. We shot past, yelling like kids. | 26 | 11.6 s + lead |
| L1430 | `ch4_14` | Near the top, forest guards flagged us down just to ask where we were headed — and when we told them, they cheered as if they were coming along. | 28 | 16.6 s |
| L1472 | `ch4_17` | Kodaikanal met us at dusk with a waterfall beside the road and a parade of tour vans. We parked, posed for a helmet selfie, and called it a day. | 29 | 20.4 s |
| L1514 | `ch4_21` | By morning the pine forests were buzzing with tour buses and selfie sticks. We looked at the map, then at each other — and went looking for somewhere wilder. | 28 | 21.0 s |
| L1556 | `ch4_24` | We left the main road for a lane no guidebook had heard of — and a few bends later, the map stopped mattering. | 22 | 13.0 s |
| L1590 | `ch5_01` | Thirty-eight kilometres past Kodaikanal, two thousand metres up, sits a village most maps barely notice: Poondi. | 16 | 12.9 s |
| L1600 | `ch5_01` card | `stat_note: "38 KM OFF THE TOURIST TRAIL"` | — | — |
| L1631 | `ch5_02` (reordered) | Poondi appeared like Bali dropped into the Western Ghats — emerald stepped terraces, painted houses, flowers along the path. We parked the bike and just stared. | 25 | 19.5 s |
| L1673 | `ch5_05` | By late afternoon the mist drifted over the terraces, and we rolled into the village like kids on a school trip. | 21 | 13.0 s |
| L1730 | `ch5_08` | And it was Christmas evening. Santa hats everywhere, fog rolling over the terraces — we had wandered straight into the village party. | 21 | 10.7 s |
| L1832 | `ch5_11` | When night fell, Poondi handed us the best campsite of the trip: a ledge with fairy lights strung along the railing and the village glowing below. | 26 | 20.6 s |
| L1970 | `ch5_19` | Music drifted up from the village, the fire popped and glowed, and for one night the ridge felt like a giant living room. | 23 | 21.0 s |
| L2014 | `ch5_22` | By midnight the fairy lights still glowed, and nobody wanted to say goodnight first. | 14 | 7.5 s |
| L2070 | `ch6_01` title | `title: "THREE GOLDEN DAYS"`, `subtitle: "CHAPTER 6 | POONDI MORNINGS"` | — | — |
| L2081 | `ch6_03` + `ch6_04` | Morning came soft and misty over the terraces. We unzipped the tent to white-flowering trees, a bright little tea shack, and the village dogs on patrol — and felt completely alive. | 30 | 13.6 s |
| L2169 | `ch6_07` | And along the misty ridge road, the village horses plodded through the fog as if the ridge had always belonged to them. | 22 | 15.5 s |
| L2215 | hut ×2 + trail ×2 | We stayed three unhurried days — tea in smoky wooden huts, new friends around a red table, forest trails with no schedule at all. Everything we never knew we wanted. | 29 | 27 s |
| L2270 | last forest path | Eventually the road called us home to Bengaluru. Same bike, same overloaded bags — not quite the same two riders. | 19 | 8.8 s + |
| L2327 | `ch6_17` | We went chasing five summits. We came home with a thousand laughs, friends in every valley, and a story we will never stop telling. | 24 | 13.8 s |

Facts I could not confirm from the YAML and that the author should check before recording:

- L685: that everyone calls her Chechi as a title. The gloss "big sister" is the standard Malayalam meaning.
- L1005: that the villagers waved the riders in (the original says they "pulled us in right away").
- L1386: "nearly a ton" for the gaur.
- L1472: that the selfie at `ch4_16` was taken at the waterfall. Both clips share master #167.
- L1970: that the village music was audible from the camp.
- L2215: three days rather than "two, three". Clip dates run Dec 25–28.
- An optional epilogue tag, "And the axe? Never left the bag.", only if true.

Live-dialogue captions to polish, with a speaker of the language checking them: L1066 ("If you'd like to come to the house, come — you're welcome") and L1082 ("Next time, come for tea. Your name is… Vishnu?"). The current versions read as raw machine translation.

---

## Appendix B — Config hygiene

- **L1221–L1223.** The "SWAP FIX" comment sits between `ch4_02`'s keys. The two `transition_out` lines under it parse as part of `ch4_02_windmill_highway`, not as orphans, but the comment describes `ch4_02b`. Move the comment down to L1225.
- **L1205 / L1217.** The id says "windmill_highway"; the clip description says coconut vendor.
- **L1192 / L1201.** The id says "misty_ridge_climb"; the description says an open highway rolling down to sunlit plains.
- **L1740 / L1749.** The id says "santa_by_jeep"; the description says a person drinking water.
- **L579 / L592.** The id says "tent_giggles"; the description says a campfire.
- **L1779–L1780.** The comment says front lens then rear lens; both beats use the front lens.
- **L99.** A pre-lap on the first beat of the film has nothing before it.
- **L600.** Chapter 2 has no chapter card or title. Chapters 5 and 6 are both titled "POONDI" (L1598, L2069).
- Chapter 1 beat ids switch from `ch1_` to `act2_` at L362. Cosmetic only.
