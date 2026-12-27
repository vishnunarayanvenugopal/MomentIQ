# MomentIQ B-Roll Vault: summary (30 Veo 3.1 Quality prompts)

Full copy-paste prompts, FFmpeg recipes and reject checklist:
`/Users/vishnunarayanvenugopal/Desktop/VidX/projects/momentiq_broll_vault/fable_broll_vault_prompts.md`

Flow settings: Veo 3.1 - Quality · Text to Video · 16:9 · 8 s · 1 output per prompt · download 1080p. Save clips to `projects/momentiq_broll_vault/veo_clips/`.

Every prompt bans text, letters, logos, watermarks, faces and dialogue. Category B and five of the six Category A clips are isolated on pure `#000000` for Screen or Add blending.

## Generate first: the 10 P0 assets

1. `A01_anamorphic_flare_wipe.mp4`: Anamorphic golden-hour flare wipe
2. `A02_mountain_mist_cloud_wipe.mp4`: Mountain mist cloud wipe
3. `B01_golden_campfire_embers.mp4`: Rising golden campfire embers
4. `B02_sunlit_dust_motes.mp4`: Floating sunlit dust motes
5. `B05_vintage_film_light_leak.mp4`: Warm 35mm vintage film light leak
6. `C01_aerial_misty_hairpin_road.mp4`: Aerial golden-hour misty hairpin road
7. `C02_glowing_tent_milky_way.mp4`: Glowing tent under Milky Way stars
8. `D01_glass_camera_lens_intro.mp4`: Dark-mode 3D glass camera lens intro
9. `D06_end_screen_backdrop.mp4`: Next-chapter / end-screen motion backdrop
10. `E02_contour_map_route_pulse.mp4`: Glowing mountain contour map route-pulse

## Budget

Assumes about 100 credits per Quality generation (confirm on Flow's generate button): P0 up to 4 takes each (4,000), P1 up to 3 (3,000), P2 up to 2 (2,000), 1,000 in reserve. Credits expire Jan 1, so run P0, then P1, then P2.

## All 30 assets

### Category A: Cinematic Transition Wipes & Light Leaks

| File | Tier | Type | Usage tip |
|---|---|---|---|
| `A01_anamorphic_flare_wipe.mp4` | P0 | Black overlay · Screen | Screen-blend over a hard cut at 4x speed with the brightest frame on the cut (recipe R2). Resolve: Composite Mode Screen, retime 400%. |
| `A02_mountain_mist_cloud_wipe.mp4` | P0 | Black-to-white matte · Luma / Screen | Use as a luma matte to wipe shot A into shot B (recipe R4), or Screen it over the outgoing shot for a white-out and cut at full white. |
| `A03_highway_speed_blur_whip_pan.mp4` | P1 | Full-frame plate · cut-through | Cut any 8 to 12 frame slice between two shots as a whip-pan bridge (`-ss 2 -t 0.4`); one clip yields about 15 different whips, `hflip` for right-to-left. |
| `A04_campfire_ember_sweep.mp4` | P2 | Black overlay · Screen | Screen over a cut at 3x to 4x speed with the densest frame on the cut (recipe R2); best into and out of night, camp and fire scenes. |
| `A05_cyan_tech_grid_wipe.mp4` | P2 | Black overlay · Screen | Screen over `xfade=transition=wiperight` timed so the light bar rides the wipe edge; the chapter change for MomentIQ tech videos. |
| `A06_sunrise_light_bloom.mp4` | P1 | Black overlay · Screen | Screen at 2x to 3x speed with the peak on the cut (recipe R2): a dip-to-gold for time jumps and next-morning transitions. |

### Category B: Pure-Black Blendable VFX Overlay Loops

| File | Tier | Type | Usage tip |
|---|---|---|---|
| `B01_golden_campfire_embers.mp4` | P0 | Black overlay loop · Screen | Loop with R3, then Screen at `all_opacity=0.7` over campfire, night-ride and title shots (recipe R1). |
| `B02_sunlit_dust_motes.mp4` | P0 | Black overlay loop · Screen | Screen at 0.4 to 0.6 opacity over forest, interior and golden-hour shots for instant depth (recipe R1); also lifts the D backdrops. |
| `B03_starry_night_twinkle.mp4` | P1 | Black overlay loop · Screen | Screen over dusk and night skies on locked-off shots only (recipe R1); in Resolve mask it to the sky with a gradient window. |
| `B04_raindrop_bokeh.mp4` | P2 | Black overlay loop · Screen | Screen at 0.5 to 0.8 over rain-ride, chai-stop and monsoon moments (recipe R1); slow to 50% for a dreamier feel. |
| `B05_vintage_film_light_leak.mp4` | P0 | Black overlay loop · Screen / Add | Screen at 0.3 to 0.5 over memory and nostalgia montages (recipe R1); switch to `all_mode=addition` for a hotter look, `hflip` for variety. |
| `B06_mountain_fog_wisps.mp4` | P1 | Black overlay loop · Screen | Screen at 0.5 over ridge and valley wides (recipe R1); scale to 120% and offset to hide repeats, `hflip` to match wind direction. |

### Category C: Western Ghats / Travel Documentary Establishing & Mood Loops

| File | Tier | Type | Usage tip |
|---|---|---|---|
| `C01_aerial_misty_hairpin_road.mp4` | P0 | Photoreal plate | Cold-open or chapter establishing shot; hold 3 to 4 s in the cut and run it through the same grade as your footage. |
| `C02_glowing_tent_milky_way.mp4` | P0 | Photoreal plate · loopable | Night-chapter opener or outro bed; loop with R3 and add a slow 105% zoom for long narration holds. |
| `C03_campfire_closeup_night.mp4` | P1 | Photoreal plate · keep audio | Cutaway for campfire stories; keep Veo's fire crackle as an ambience bed under narration (`-map 0:a`, about -24 LUFS). |
| `C04_forest_waterfall_mist.mp4` | P2 | Photoreal plate · keep audio | Breather cutaway between ride segments; keep the waterfall ambience and slow to 50% for calm. |
| `C05_monsoon_clouds_green_ridges.mp4` | P1 | Photoreal plate | Weather-turn beat before rain riding; speed to 200% for a stronger time-lapse feel. |
| `C06_sunrise_terraced_hills.mp4` | P2 | Photoreal plate | Day-start chapter opener; pairs with A06 as the incoming shot after the bloom. |

### Category D: MomentIQ & YouTube Channel Brand Stingers / Backdrops

| File | Tier | Type | Usage tip |
|---|---|---|---|
| `D01_glass_camera_lens_intro.mp4` | P0 | Brand stinger | Channel intro sting: land your logo or title in post on the light pulse near 5 s (`overlay` with a 0.4 s `fade=in:alpha=1`). |
| `D02_sphere_unwrap_four_screens.mp4` | P2 | Brand stinger | MomentIQ explainer opener for one 360° file becoming four reframed angles; trim to the first 5 s for a sting. |
| `D03_cyan_amber_waveform_backdrop.mp4` | P1 | Brand backdrop · loopable | Backdrop for narration-only and voice-lab segments; put titles in the calm upper two thirds, loop with R3. |
| `D04_midnight_navy_keynote_grid.mp4` | P1 | Brand backdrop · loopable | Universal title-card, chapter and stats backdrop; loop with R3, then `-stream_loop -1 -t N -c copy` to any length. |
| `D05_cinema_frame_outro_backdrop.mp4` | P2 | Brand backdrop | Outro: composite your final shot or next-video preview inside the glass frame (`scale` + `overlay` picture-in-picture), then hold. |
| `D06_end_screen_backdrop.mp4` | P0 | Brand backdrop · loopable | End screen: loop with R3, then `-stream_loop -1 -t 20 -c copy`; place the YouTube video cards on the dark left and right thirds. |

### Category E: Emotional & Storytelling Cutaways

| File | Tier | Type | Usage tip |
|---|---|---|---|
| `E01_misty_forest_trail_suspense.mp4` | P2 | Photoreal plate | Tension beat before a breakdown, wrong turn or weather change; grade cooler and hold under narration with a slow 103% zoom. |
| `E02_contour_map_route_pulse.mp4` | P0 | Motion-graphics plate | Route and where-we-go-next cutaway: add real place names in post with `drawtext`; doubles as a backdrop for trip stats. |
| `E03_dawn_horizon_golden_reveal.mp4` | P1 | Photoreal plate | Payoff or cold-open beat: time the sun cresting the ridge to the music swell. |
| `E04_sun_flare_road_shimmer.mp4` | P2 | Photoreal plate | Reflective narration and memory beats; stack B05 on top at 0.3 for a full vintage look. |
| `E05_mountain_road_speed_rush.mp4` | P1 | Photoreal plate | Energy burst for montage intros and beat drops; cut into 1 to 2 s chunks, ramp to 150% and lay your real engine audio over it. |
| `E06_misty_valley_reflection.mp4` | P2 | Photoreal plate | Closing-thought breathing space before the outro; slow to 50% and crossfade into D05 or D06. |

## Recipes in the full file

- R1: Screen a black-background overlay over a shot (RGB blend, black crush, looped).
- R2: Light-leak transition with its brightest frame auto-aligned to a cut.
- R3: Turn any 8 s clip into a seamless 7 s loop, then extend to any length.
- R4: Luma-matte wipe from shot A to shot B (for A02).
- R5: Check that a black-background take is really black before keeping it.
