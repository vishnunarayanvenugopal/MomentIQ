# MomentIQ (`VidX`) `v0.4.0` Release Notes — Native Clarity Gate, Color Grading 2.0, 5-Mode Cinema 2.5D VFX & Higher-LLM EditJudge

## Highlights (`$0.00` Unapproved Cloud Spend)

1. **Native-Resolution ROI Clarity Gate & `5.7K .insv` → `1080p` Upgrade (`m01_reframe`, `m02_triage`)**:
   - Eliminated `.lrv` (`1664x832`) proxy leaks from Phase 1B final stream extraction (`reframe.py` now strictly restricts `.lrv` to compass probing and extracts master `FlatStream`s from full-resolution `.insv` with `interp=lanczos` at `12–14 Mbps`).
   - Added native-resolution caption-safe ROI clarity evaluation (`measure_native_roi_clarity`, `compute_effective_density_ratio`) in `triage.py` (`1280x720` evaluation floor + night lit-patch sharpness), raising previously soft shots (`LAP = 16–47`) to **`335–3,615`** (`100%` clarity pass across all `36` `16:9` beats).

2. **Color Grading 2.0 (`m06_render/color.py`)**:
   - Rebuilt all 4 act `.cube` LUTs at `33x33x33` precision (`*_v2.cube`) with strictly endpoint-anchored `_anchored_filmic_curve` (`f(0.0) == 0.0`), per-clip `p02` black-point dehaze + `p98` ceiling stretch, YCbCr **Skin-Hue Protection Vector `skin_w`**, HSV `96°` Kerala emerald foliage enhancement, velvet-black night sky pinning (`luma < 0.035 -> 0.68x`), and Stage-4 FFmpeg `cas` Contrast-Adaptive Sharpening.

3. **5-Mode Declarative Cinema 2.5D Text & Spatial VFX Engine (`m06_render/vfx.py`)**:
   - `depth_title_behind_subject`: Neural person segmentation (`VNGeneratePersonSegmentationRequest`) + LAB sky-horizon depth occlusion (`WAYANAD`).
   - `depth_kinetic_split_callout`: Two-tier 2.5D depth-occluded kinetic split headline & cubic ease-out numeric counter (`6:57 AM`, `RS. 0 → RS. 500`).
   - `horizon_tracked_pin_callout`: Lucas-Kanade optical-flow (`cv2.calcOpticalFlowPyrLK`) motion-tracked gold reticle & HUD card (`WILD ELEPHANT`).
   - `starlight_bokeh_parallax_title`: Wide-tracked night cinema title occluded behind roaring campfire flames, sparks, and silhouettes (`S E A   O F   S T A R S`).
   - `subject_pop_freeze_cutout`: Documentary hero freeze-stamp (`1.25s`) with dimmed/defocused background, `1.045x` razor-sharp person cutout pop, warm rim highlight, and sliding typography (`CHECHI'S KITCHEN`).

4. **Higher-LLM Judge Audit & Automated 6-Rubric `EditJudge` (`m09_judge/edit_judge.py`)**:
   - Codified 6 automated quality rubrics (Visual Clarity & Density, Color Continuity & Exposure, Chronology & Continuity, Angle Diversity & Pacing, Story Cohesion & Dialogue Cleanliness, Caption & VFX Craft).
   - Fixed chronology jump-cuts, morning-tent angle repetition, river crosstalk, boxless narrator lower-thirds, and `Svara-TTS v1` (`English (Indian) (Male)`, `~138 Hz` baritone) Whisper-verified narration.

## Verified `v0.4.0` Master Renders

- **`plan_wayanad_story_film_16x9.mp4`**: `1920x1080`, `313.8s` (`5m 14s`), `36` beats, `6` bilingual Malayalam→English live conversation beats, `25` Indian Male narrator VO beats, `-14.05 LUFS`, `Verify = PASS`, **`EditJudge = 4.83 / 5.00` (`CINEMA_BAR = PASS`)**.
- **`plan_wayanad_reel_9x16.mp4`**: `1080x1920`, `171.0s` (`2m 51s`), `19` beats, `5` live conversation beats, `12` Indian Male narrator VO beats, `-14.03 LUFS`, `Verify = PASS`, **`EditJudge = 4.45 / 5.00` (`CINEMA_BAR = PASS`)**.
- **Test Suite**: `28/28` automated pytest checks passing.
