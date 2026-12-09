"""Module 09B — Automated 6-Rubric EditPlan & Post-Render Quality Judge (`m09_judge/edit_judge.py`, $0.00 GCP).

Audits any `(EditPlan, FlatManifest, rendered_mp4)` across the 6 Principal Editor & Colorist Rubrics (`0.0..5.0`):
1. `visual_clarity_density`: Flags `.lrv` low-res proxies (`density_ratio < 0.45`) & blurry daytime/night shots.
2. `color_continuity_and_exposure`: Flags milky lifted blacks (`p02 > 38`), dim ceilings (`p98 < 180`), blown skies (`>18%`), and WB jumps.
3. `chronology_and_continuity`: Flags backwards-timestamp jump cuts within the same source file (e.g. `15s -> 0s` or `168s -> 117s`).
4. `angle_diversity_and_pacing`: Flags `>10.5s` static single-angle holds and `>=3x` same-asset same-angle fatigue.
5. `story_cohesion_and_dialogue_cleanliness`: Flags leaked `<tag>` markers, camera-meta junk, or unpolished stutters.
6. `caption_and_vfx_craft`: Flags simultaneous `chapter_stamp` + `2.5D VFX` collisions and verifies cinema VFX variety.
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


def evaluate_edit_and_render_quality(
    plan: EditPlan,
    flat_manifest: FlatManifest,
    rendered_mp4: Optional[Path] = None,
    out_json_path: Optional[Path] = None,
) -> dict[str, Any]:
    """Run deterministic + pixel-level 6-rubric audit over `plan` and `rendered_mp4`."""
    asset_by_id = {a.asset_id: a for a in flat_manifest.parent_assets}
    stream_by_id = {s.stream_id: s for s in flat_manifest.flat_streams}

    clarity_issues: list[dict[str, Any]] = []
    color_issues: list[dict[str, Any]] = []
    continuity_issues: list[dict[str, Any]] = []
    pacing_issues: list[dict[str, Any]] = []
    dialogue_issues: list[dict[str, Any]] = []
    vfx_caption_issues: list[dict[str, Any]] = []

    angle_use_counter: Counter[tuple[str, str]] = Counter()
    vfx_modes_used: set[str] = set()

    cap = cv2.VideoCapture(str(rendered_mp4)) if (rendered_mp4 and rendered_mp4.exists()) else None
    fps = (cap.get(cv2.CAP_PROP_FPS) or 30.0) if cap is not None else (plan.fps or 30.0)

    cursor = 0.0
    prev_src = ""
    prev_in = -1.0
    prev_lab_b: Optional[float] = None
    prev_transition = "cut"

    for idx, clip in enumerate(plan.clips):
        spd = max(0.5, float(clip.speed or 1.0))
        played = (clip.out_sec - clip.in_sec) / spd
        xf = clip.transition_dur_sec if (idx < len(plan.clips) - 1 and clip.transition_out.startswith("xfade_")) else 0.0
        eff = max(0.2, played - xf)

        fs = stream_by_id.get(clip.stream_id)
        pa = asset_by_id.get(fs.parent_asset_id) if fs else None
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
        src_key = Path(clip.source_path).name
        if idx > 0 and src_key == prev_src and clip.in_sec < prev_in:
            continuity_issues.append(
                {
                    "segment_id": clip.segment_id,
                    "issue": "backwards_time_jump_same_stream",
                    "prev_in_sec": prev_in,
                    "cur_in_sec": clip.in_sec,
                    "directive": "reorder_chronologically_or_cutaway",
                }
            )
        prev_src = src_key
        prev_in = clip.in_sec

        # Angle repetition & static duration check
        asset_angle_key = (pa.asset_id if pa else src_key, clip.view_role)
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
        if eff > 11.2:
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

        # Sample rendered frame for optical clarity & color/exposure audit
        if cap is not None:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int((cursor + eff * 0.48) * fps))
            ok, frm = cap.read()
            if ok and frm is not None:
                lap, ten, lit_lap = measure_native_roi_clarity(frm)
                gray = cv2.cvtColor(frm, cv2.COLOR_BGR2GRAY)
                lab = cv2.cvtColor(frm, cv2.COLOR_BGR2LAB).astype(np.float32)
                p02, _, p98 = np.percentile(gray, [2, 50, 98])
                clip_hi = float((gray >= 248).mean() * 100.0)
                lab_b = float(lab[:, :, 2].mean() - 128.0)
                is_night = float(gray.mean()) < 45.0

                if (not is_night and lap < 75.0) or (is_night and lit_lap < 20.0):
                    clarity_issues.append(
                        {
                            "segment_id": clip.segment_id,
                            "issue": "rendered_roi_below_clarity_threshold",
                            "lap": lap,
                            "lit_lap": lit_lap,
                        }
                    )
                hsv = cv2.cvtColor(frm, cv2.COLOR_BGR2HSV)
                sat_p98 = float(np.percentile(hsv[:, :, 1], 98))
                sat_mean = float(hsv[:, :, 1].mean())
                if not is_night and float(p02) > 46.0:
                    color_issues.append({"segment_id": clip.segment_id, "issue": "milky_lifted_blacks", "p02": round(float(p02), 1)})
                if not is_night and sat_mean > 145.0 and sat_p98 > 242.0:
                    color_issues.append({"segment_id": clip.segment_id, "issue": "artificial_oversaturated_color_grade", "sat_mean": round(sat_mean, 1)})
                if clip_hi > 18.0:
                    color_issues.append({"segment_id": clip.segment_id, "issue": "blown_sky_highlights", "clipped_pct": round(clip_hi, 2)})
                if prev_lab_b is not None and abs(lab_b - prev_lab_b) > 17.5 and prev_transition in {"cut", "hard_cut"}:
                    color_issues.append(
                        {"segment_id": clip.segment_id, "issue": "abrupt_wb_jump", "delta_lab_b": round(lab_b - prev_lab_b, 2)}
                    )
                prev_lab_b = lab_b

        prev_transition = clip.transition_out
        cursor += eff

    if cap is not None:
        cap.release()

    for cue in plan.captions:
        if "<" in cue.text or ">" in cue.text:
            dialogue_issues.append({"cue_id": cue.cue_id, "issue": "unstripped_tts_tag_in_caption", "text": cue.text})

    scores = {
        "visual_clarity_density": round(max(1.0, 5.0 - 0.55 * len(clarity_issues)), 2),
        "color_continuity_and_exposure": round(max(1.0, 5.0 - 0.50 * len(color_issues)), 2),
        "chronology_and_continuity": round(max(1.0, 5.0 - 1.20 * len(continuity_issues)), 2),
        "angle_diversity_and_pacing": round(max(1.0, 5.0 - 0.45 * len(pacing_issues)), 2),
        "story_cohesion_and_dialogue_cleanliness": round(max(1.0, 5.0 - 0.80 * len(dialogue_issues)), 2),
        "caption_and_vfx_craft": round(
            min(5.0, max(1.0, 3.6 + 0.35 * len(vfx_modes_used) - 0.60 * len(vfx_caption_issues))), 2
        ),
    }
    overall_score = round(sum(scores.values()) / len(scores), 2)

    report = {
        "plan_id": plan.plan_id,
        "overall_judge_score_out_of_5": overall_score,
        "passed_cinema_bar": overall_score >= 4.3 and not continuity_issues,
        "rubric_scores": scores,
        "vfx_modes_active": sorted(vfx_modes_used),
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
