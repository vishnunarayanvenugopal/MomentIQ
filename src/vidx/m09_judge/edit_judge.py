"""Module 09B — Automated 6-Rubric EditPlan & Post-Render Quality Judge (`m09_judge/edit_judge.py`, $0.00 GCP).

Audits any `(EditPlan, FlatManifest, rendered_mp4)` across the 6 Principal Editor & Colorist Rubrics (`0.0..5.0`):
1. `visual_clarity_density`: Flags `.lrv` low-res proxies (`density_ratio < 0.45`) & blurry daytime/night shots. FlatStream lookup falls
   back from `stream_id` to the normalized (`_stab`-stripped) source filename stem, so the density check really runs.
2. `color_continuity_and_exposure`: Flags milky lifted blacks, blown skies (`>18%`), and WB jumps (2 rendered frames per clip).
3. `chronology_and_continuity`: Flags backwards-timestamp jump cuts within the same source file (e.g. `15s -> 0s` or `168s -> 117s`).
4. `angle_diversity_and_pacing`: Flags `>10.2s` static single-angle holds, `>=3x` same-asset same-angle fatigue, and
   `duplicate_clip_window_reuse` — NON-adjacent clips overlapping `>=1.5s` on the same source file.
5. `story_cohesion_and_dialogue_cleanliness`: Flags leaked `<tag>` markers, camera-meta junk, or unpolished stutters.
6. `caption_and_vfx_craft`: starts at `5.0` and subtracts MEASURED layout defects (chapter/hook badge vs 2.5D VFX collisions,
   lower-third captions over route-map chart clutter, illegible depth titles, missing VFX variety in long plans) — no vanity credit
   for merely using many VFX modes.

`passed_cinema_bar` = `overall >= 4.50` AND no continuity issues AND no pacing issues AND no VFX/caption issues.
"""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np

from vidx.core.schemas import EditPlan, FlatManifest
from vidx.m02_triage.triage import compute_effective_density_ratio, measure_native_roi_clarity
from vidx.m03_intel.nuggets_and_stills import is_camera_or_setup_junk
from vidx.m06_render.vfx import DECLARATIVE_VFX_MODES

MAX_SINGLE_CLIP_NET_SEC = 10.2
DUPLICATE_WINDOW_OVERLAP_SEC = 1.5
RENDER_SAMPLE_FRACTIONS: tuple[float, float] = (0.25, 0.70)
TITLE_BAND_Y: tuple[float, float] = (0.18, 0.48)
BOTTOM_BAND_Y: tuple[float, float] = (0.80, 0.93)
TITLE_MODES = frozenset({"depth_title_behind_subject", "depth_kinetic_split_callout"})
LOWER_THIRD_STYLES = frozenset({"kinetic_karaoke", "subtitle_pill"})
MIN_TITLE_CONTRAST_FRACTION = 0.0010
MIN_MODES_FOR_LONG_PLAN = 3
LONG_PLAN_CLIPS = 20

PENALTY_BADGE_VFX_COLLISION = 0.8
PENALTY_LOWER_THIRD_CLUTTER = 0.8
PENALTY_LOW_TITLE_CONTRAST = 0.6
PENALTY_NO_VFX_VARIETY = 0.4


def _normalize_stem(stem: str) -> str:
    """Filename stem without a trailing `_stab` marker (stabilized and raw flat streams share one identity)."""
    return stem[: -len("_stab")] if stem.endswith("_stab") else stem


def title_band_contrast_fraction(frame_bgr: np.ndarray) -> float:
    """Fraction of the upper-middle title band (`y=0.18..0.48`) made of crisp, high-contrast glyph-like pixels.

    White top-hat (bright thin strokes on darker surround) + black-hat (dark strokes on bright surround), so a title erased by
    a bad matte, or white text over white sky, measures ~0.
    """
    h, w = frame_bgr.shape[:2]
    band = frame_bgr[int(h * TITLE_BAND_Y[0]) : max(int(h * TITLE_BAND_Y[0]) + 8, int(h * TITLE_BAND_Y[1])), :]
    gray = cv2.cvtColor(band, cv2.COLOR_BGR2GRAY)
    k = max(7, int(round(w / 1920.0 * 25.0))) | 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
    mask = ((tophat >= 70) & (gray >= 190)) | ((blackhat >= 70) & (gray <= 70))
    return float(mask.mean())


def bottom_band_clutter(frame_bgr: np.ndarray) -> dict[str, Any]:
    """Detect bright non-caption clutter (chart axes/panels/gridlines) in the lower-third band `y=0.80..0.93`.

    Captions are compact and centered (~6% bright pixels in this band). Clutter = bright pixels in the outer side margins
    (captions never reach them) or a band that is overall far brighter than caption text could explain.
    """
    h, w = frame_bgr.shape[:2]
    band = frame_bgr[int(h * BOTTOM_BAND_Y[0]) : max(int(h * BOTTOM_BAND_Y[0]) + 4, int(h * BOTTOM_BAND_Y[1])), :]
    gray = cv2.cvtColor(band, cv2.COLOR_BGR2GRAY)
    bright = gray >= 185
    margin_cols = np.zeros(w, dtype=bool)
    margin_cols[: int(w * 0.12)] = True
    margin_cols[int(w * 0.88) :] = True
    margin_bright = float(bright[:, margin_cols].mean()) if margin_cols.any() else 0.0
    band_bright = float(bright.mean())
    return {
        "margin_bright": round(margin_bright, 4),
        "band_bright": round(band_bright, 4),
        "clutter": bool(margin_bright >= 0.05 or band_bright >= 0.22),
    }


def evaluate_edit_and_render_quality(
    plan: EditPlan,
    flat_manifest: FlatManifest,
    rendered_mp4: Optional[Path] = None,
    out_json_path: Optional[Path] = None,
) -> dict[str, Any]:
    """Run deterministic + pixel-level 6-rubric audit over `plan` and `rendered_mp4`."""
    asset_by_id = {a.asset_id: a for a in flat_manifest.parent_assets}
    stream_by_id = {s.stream_id: s for s in flat_manifest.flat_streams}
    stream_by_stem = {_normalize_stem(Path(s.flat_video_path).stem): s for s in flat_manifest.flat_streams}
    stream_by_norm_id = {_normalize_stem(s.stream_id): s for s in flat_manifest.flat_streams}
    asset_by_stem: dict[str, Any] = {}
    for a in flat_manifest.parent_assets:
        for nm in (a.local_path, a.filename):
            if nm:
                asset_by_stem.setdefault(_normalize_stem(Path(nm).stem), a)

    clarity_issues: list[dict[str, Any]] = []
    color_issues: list[dict[str, Any]] = []
    continuity_issues: list[dict[str, Any]] = []
    pacing_issues: list[dict[str, Any]] = []
    dialogue_issues: list[dict[str, Any]] = []
    vfx_caption_issues: list[dict[str, Any]] = []
    unresolved_lookups: list[str] = []

    angle_use_counter: Counter[tuple[str, str]] = Counter()
    vfx_modes_used: set[str] = set()
    seen_windows: list[tuple[str, float, float, int, str]] = []

    cap = cv2.VideoCapture(str(rendered_mp4)) if (rendered_mp4 and rendered_mp4.exists()) else None
    fps = (cap.get(cv2.CAP_PROP_FPS) or 30.0) if cap is not None else (plan.fps or 30.0)
    frames_sampled = 0
    frames_unreadable = 0

    def read_frame(t_sec: float) -> Optional[np.ndarray]:
        nonlocal frames_sampled, frames_unreadable
        if cap is None:
            return None
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(t_sec * fps)))
        ok, frm = cap.read()
        if ok and frm is not None:
            frames_sampled += 1
            return frm
        frames_unreadable += 1
        return None

    cursor = 0.0
    prev_src = ""
    prev_in = -1.0
    prev_lab_b: Optional[float] = None
    prev_transition = "cut"

    for idx, clip in enumerate(plan.clips):
        spd = max(0.5, min(2.0, float(clip.speed or 1.0)))
        played = (clip.out_sec - clip.in_sec) / spd
        xf = clip.transition_dur_sec if (idx < len(plan.clips) - 1 and clip.transition_out.startswith("xfade_")) else 0.0
        eff = max(0.2, played - xf)

        src_stem = _normalize_stem(Path(clip.source_path).stem)
        fs = (
            stream_by_id.get(clip.stream_id)
            or stream_by_norm_id.get(_normalize_stem(clip.stream_id))
            or stream_by_stem.get(src_stem)
        )
        pa = asset_by_id.get(fs.parent_asset_id) if fs else None
        if pa is None:
            pa = asset_by_stem.get(src_stem)
        if fs is None and pa is None:
            unresolved_lookups.append(clip.segment_id)
        dens = compute_effective_density_ratio(pa, fs, target_render_w=plan.width)
        if dens < 0.45:
            clarity_issues.append(
                {
                    "segment_id": clip.segment_id,
                    "issue": "lrv_low_pixel_density",
                    "density_ratio": dens,
                    "directive": "upgrade_to_57k_insv_or_flowstate",
                }
            )

        # Chronology / backwards jump-cut check within identical source stream
        if idx > 0 and src_stem == prev_src and clip.in_sec < prev_in:
            continuity_issues.append(
                {
                    "segment_id": clip.segment_id,
                    "issue": "backwards_time_jump_same_stream",
                    "prev_in_sec": prev_in,
                    "cur_in_sec": clip.in_sec,
                    "directive": "reorder_chronologically_or_cutaway",
                }
            )
        prev_src = src_stem
        prev_in = clip.in_sec

        # Non-adjacent re-use of the same source window (same file == same lens)
        for o_stem, o_in, o_out, o_idx, o_seg in seen_windows:
            if o_stem != src_stem or idx - o_idx <= 1:
                continue
            overlap = min(clip.out_sec, o_out) - max(clip.in_sec, o_in)
            if overlap >= DUPLICATE_WINDOW_OVERLAP_SEC - 1e-6:
                pacing_issues.append(
                    {
                        "segment_id": clip.segment_id,
                        "issue": "duplicate_clip_window_reuse",
                        "first_segment_id": o_seg,
                        "source": src_stem,
                        "overlap_sec": round(overlap, 2),
                        "directive": "replace_with_unused_window_or_sibling_angle",
                    }
                )
        seen_windows.append((src_stem, clip.in_sec, clip.out_sec, idx, clip.segment_id))

        # Angle repetition & static duration check
        asset_angle_key = (pa.asset_id if pa else src_stem, clip.view_role)
        angle_use_counter[asset_angle_key] += 1
        if angle_use_counter[asset_angle_key] >= 3:
            pacing_issues.append(
                {
                    "segment_id": clip.segment_id,
                    "issue": "excessive_same_angle_reuse",
                    "count": angle_use_counter[asset_angle_key],
                    "directive": "switch_to_unused_sync_angle_or_nearby_clip",
                }
            )
        if eff > MAX_SINGLE_CLIP_NET_SEC:
            pacing_issues.append(
                {
                    "segment_id": clip.segment_id,
                    "issue": "long_static_single_angle_hold",
                    "dur_sec": round(eff, 2),
                    "directive": "split_mid_vo_across_multicam_angle",
                }
            )

        # Dialogue & VO text hygiene
        txt = (clip.voiceover_text or clip.caption_beat or "").strip()
        if txt and is_camera_or_setup_junk(txt):
            dialogue_issues.append({"segment_id": clip.segment_id, "issue": "camera_meta_leak", "text": txt[:80]})

        if clip.visual_effect in DECLARATIVE_VFX_MODES:
            vfx_modes_used.add(clip.visual_effect)
            # Check if a top chapter_stamp collides with a 2.5D VFX hero title in the same window
            colliding_badges = [
                c.cue_id
                for c in plan.captions
                if c.style in {"chapter_stamp", "hook_title"}
                and c.end_sec > cursor + 0.1
                and c.start_sec < cursor + eff - 0.1
            ]
            if colliding_badges:
                vfx_caption_issues.append(
                    {
                        "segment_id": clip.segment_id,
                        "issue": "chapter_badge_collides_with_25d_vfx_title",
                        "cues": colliding_badges,
                    }
                )

        # Sample 2 rendered frames per clip (25% & 70%) for optical clarity, color/exposure, and title-legibility audit
        if cap is not None:
            sampled: list[np.ndarray] = []
            for frac in RENDER_SAMPLE_FRACTIONS:
                frm = read_frame(cursor + eff * frac)
                if frm is not None:
                    sampled.append(frm)

            clarity_hit: Optional[dict[str, Any]] = None
            color_hits: dict[str, dict[str, Any]] = {}
            lab_bs: list[float] = []
            for frm in sampled:
                lap, ten, lit_lap = measure_native_roi_clarity(frm)
                gray = cv2.cvtColor(frm, cv2.COLOR_BGR2GRAY)
                lab = cv2.cvtColor(frm, cv2.COLOR_BGR2LAB).astype(np.float32)
                p02, _, p98 = np.percentile(gray, [2, 50, 98])
                clip_hi = float((gray >= 248).mean() * 100.0)
                lab_bs.append(float(lab[:, :, 2].mean() - 128.0))
                is_night = float(gray.mean()) < 45.0

                if clarity_hit is None and ((not is_night and lap < 75.0) or (is_night and lit_lap < 20.0)):
                    clarity_hit = {
                        "segment_id": clip.segment_id,
                        "issue": "rendered_roi_below_clarity_threshold",
                        "lap": lap,
                        "lit_lap": lit_lap,
                    }
                hsv = cv2.cvtColor(frm, cv2.COLOR_BGR2HSV)
                sat_p98 = float(np.percentile(hsv[:, :, 1], 98))
                sat_mean = float(hsv[:, :, 1].mean())
                if not is_night and float(p02) > 46.0:
                    color_hits.setdefault(
                        "milky_lifted_blacks", {"segment_id": clip.segment_id, "issue": "milky_lifted_blacks", "p02": round(float(p02), 1)}
                    )
                if not is_night and sat_mean > 145.0 and sat_p98 > 242.0:
                    color_hits.setdefault(
                        "artificial_oversaturated_color_grade",
                        {"segment_id": clip.segment_id, "issue": "artificial_oversaturated_color_grade", "sat_mean": round(sat_mean, 1)},
                    )
                if clip_hi > 18.0:
                    color_hits.setdefault(
                        "blown_sky_highlights",
                        {"segment_id": clip.segment_id, "issue": "blown_sky_highlights", "clipped_pct": round(clip_hi, 2)},
                    )
            if clarity_hit is not None:
                clarity_issues.append(clarity_hit)
            color_issues.extend(color_hits.values())
            if lab_bs:
                lab_b = float(np.mean(lab_bs))
                if prev_lab_b is not None and abs(lab_b - prev_lab_b) > 17.5 and prev_transition in {"cut", "hard_cut"}:
                    color_issues.append(
                        {"segment_id": clip.segment_id, "issue": "abrupt_wb_jump", "delta_lab_b": round(lab_b - prev_lab_b, 2)}
                    )
                prev_lab_b = lab_b

            # Depth-title legibility: a title VFX with no crisp high-contrast pixels in the upper-middle band is invisible.
            if clip.visual_effect in TITLE_MODES and sampled:
                best = max(title_band_contrast_fraction(f) for f in sampled)
                if best < MIN_TITLE_CONTRAST_FRACTION:
                    vfx_caption_issues.append(
                        {
                            "segment_id": clip.segment_id,
                            "issue": "low_title_hud_contrast",
                            "vfx": clip.visual_effect,
                            "band_y": list(TITLE_BAND_Y),
                            "contrast_fraction": round(best, 5),
                        }
                    )

            # Lower-third caption vs route-map chart clutter, measured at the middle of each overlapping caption.
            if clip.visual_effect == "route_elevation_map_card":
                w_lo, w_hi = cursor, cursor + eff
                overlapping = sorted(
                    (c for c in plan.captions if c.style in LOWER_THIRD_STYLES and c.end_sec > w_lo + 0.1 and c.start_sec < w_hi - 0.1),
                    key=lambda c: c.start_sec,
                )[:4]
                for c in overlapping:
                    t_mid = 0.5 * (max(c.start_sec, w_lo) + min(c.end_sec, w_hi))
                    frm = read_frame(t_mid)
                    if frm is None:
                        continue
                    m = bottom_band_clutter(frm)
                    if m["clutter"]:
                        vfx_caption_issues.append(
                            {
                                "segment_id": clip.segment_id,
                                "issue": "lower_third_caption_collides_with_route_map_clutter",
                                "cue": c.cue_id,
                                "band_y": list(BOTTOM_BAND_Y),
                                **m,
                            }
                        )
                        break

        prev_transition = clip.transition_out
        cursor += eff

    if cap is not None:
        cap.release()

    for cue in plan.captions:
        if "<" in cue.text or ">" in cue.text:
            dialogue_issues.append({"cue_id": cue.cue_id, "issue": "unstripped_tts_tag_in_caption", "text": cue.text})

    # Variety is only demanded of long documentary plans; short reels may legitimately use 0-2 VFX modes.
    if len(plan.clips) >= LONG_PLAN_CLIPS and len(vfx_modes_used) < MIN_MODES_FOR_LONG_PLAN:
        vfx_caption_issues.append(
            {
                "issue": "insufficient_vfx_variety",
                "distinct_modes": len(vfx_modes_used),
                "required": MIN_MODES_FOR_LONG_PLAN,
                "clips": len(plan.clips),
            }
        )

    craft_penalty_by_issue = {
        "chapter_badge_collides_with_25d_vfx_title": PENALTY_BADGE_VFX_COLLISION,
        "lower_third_caption_collides_with_route_map_clutter": PENALTY_LOWER_THIRD_CLUTTER,
        "low_title_hud_contrast": PENALTY_LOW_TITLE_CONTRAST,
        "insufficient_vfx_variety": PENALTY_NO_VFX_VARIETY,
    }
    craft_penalty = sum(craft_penalty_by_issue.get(i["issue"], 0.5) for i in vfx_caption_issues)

    scores = {
        "visual_clarity_density": round(max(1.0, 5.0 - 0.55 * len(clarity_issues)), 2),
        "color_continuity_and_exposure": round(max(1.0, 5.0 - 0.50 * len(color_issues)), 2),
        "chronology_and_continuity": round(max(1.0, 5.0 - 1.20 * len(continuity_issues)), 2),
        "angle_diversity_and_pacing": round(max(1.0, 5.0 - 0.45 * len(pacing_issues)), 2),
        "story_cohesion_and_dialogue_cleanliness": round(max(1.0, 5.0 - 0.80 * len(dialogue_issues)), 2),
        "caption_and_vfx_craft": round(min(5.0, max(1.0, 5.0 - craft_penalty)), 2),
    }
    overall_score = round(sum(scores.values()) / len(scores), 2)

    report = {
        "plan_id": plan.plan_id,
        "overall_judge_score_out_of_5": overall_score,
        "passed_cinema_bar": bool(
            overall_score >= 4.50 and not continuity_issues and len(pacing_issues) == 0 and len(vfx_caption_issues) == 0
        ),
        "rubric_scores": scores,
        "vfx_modes_active": sorted(vfx_modes_used),
        "pixel_audit_performed": cap is not None,
        "rendered_frames_sampled": frames_sampled,
        "rendered_frames_unreadable": frames_unreadable,
        "unresolved_stream_lookups": unresolved_lookups,
        "issues": {
            "clarity": clarity_issues,
            "color": color_issues,
            "continuity": continuity_issues,
            "pacing": pacing_issues,
            "dialogue": dialogue_issues,
            "vfx_and_captions": vfx_caption_issues,
        },
    }
    if out_json_path is not None:
        out_json_path.parent.mkdir(parents=True, exist_ok=True)
        out_json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
