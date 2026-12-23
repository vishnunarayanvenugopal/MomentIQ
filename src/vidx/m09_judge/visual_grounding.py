"""Module 09C — VLM Visual Grounding, Upright Horizon & Subject-Presence Evaluator (`m09_judge/visual_grounding.py`, $0.00 GCP).

Solves two critical real-world 360° editing failure modes:
1. Sideways / 90°-rolled ("vertical inside 16:9") or pillarboxed frames when an Insta360 stick is held horizontally.
2. Script-to-angle semantic mismatch (e.g., narrating "a flock of mountain sheep" while showing `front_pov` empty road
   instead of `rear_selfie` where the sheep are actually grazing).
"""

from __future__ import annotations

import gc
import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np

from vidx.core.schemas import EditPlan

DEFAULT_VLM_REPO = "mlx-community/Qwen3-VL-4B-Instruct-4bit"


def check_geometric_16x9_integrity(frame_bgr: np.ndarray) -> dict[str, Any]:
    """Fast deterministic check for pillarboxed vertical video inside 16:9 or extreme dark obstruction."""
    h, w = frame_bgr.shape[:2]
    left_strip = frame_bgr[:, : max(1, int(w * 0.15))]
    right_strip = frame_bgr[:, min(w - 1, int(w * 0.85)) :]
    center_strip = frame_bgr[:, int(w * 0.32) : int(w * 0.68)]

    left_m, right_m, mid_m = float(left_strip.mean()), float(right_strip.mean()), float(center_strip.mean())
    left_s, right_s = float(left_strip.std()), float(right_strip.std())
    is_pillarboxed = (
        w > h
        and mid_m > 24.0
        and ((left_m < 11.0 and right_m < 11.0) or (left_s < 3.2 and right_s < 3.2 and abs(left_m - right_m) < 4.0 and mid_m > left_m + 25.0))
    )
    return {
        "is_pillarboxed_vertical": bool(is_pillarboxed),
        "width": w,
        "height": h,
    }


def _extract_midpoint_jpg(video_path: Path, in_sec: float, out_sec: float, out_jpg: Path) -> Optional[np.ndarray]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n_frames = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 30))
    mid_t = (in_sec + out_sec) * 0.5
    idx = max(0, min(n_frames - 1, int(mid_t * fps)))
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, frm = cap.read()
    cap.release()
    if not ok or frm is None:
        return None
    small = cv2.resize(frm, (768, 432), interpolation=cv2.INTER_AREA) if frm.shape[1] >= frm.shape[0] else cv2.resize(frm, (432, 768))
    cv2.imwrite(str(out_jpg), small, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    return frm


def _parse_vlm_json(raw_txt: str) -> dict[str, Any]:
    m = re.search(r"\{.*\}", raw_txt, re.DOTALL)
    if m:
        try:
            return json.loads(m.group(0))
        except Exception:  # noqa: BLE001
            pass
    low = raw_txt.lower()
    return {
        "upright": "sideways" not in low and "rotated 90" not in low and "upside down" not in low and '"upright": false' not in low,
        "good_framing": '"good_framing": false' not in low,
        "subjects_found": '"subjects_found": false' not in low,
        "scene": raw_txt.strip()[:120],
    }


def audit_and_ground_edit_plan_visuals(
    plan: EditPlan,
    *,
    use_vlm: bool = True,
    auto_fix_sibling_angles: bool = True,
    out_json_path: Optional[Path] = None,
) -> dict[str, Any]:
    """Audit every beat in `plan` via geometric + Qwen3-VL-4B checks; auto-flip 360° sibling angles when subject/uprightness is better."""
    run_vlm = use_vlm and not os.environ.get("PYTEST_CURRENT_TEST") and os.environ.get("VIDX_DISABLE_VLM") != "1"
    vlm_model = None
    vlm_proc = None
    vlm_cfg = None
    vlm_generate = None
    apply_tmpl = None

    if run_vlm:
        try:
            from mlx_vlm import generate as _gen, load as _load  # type: ignore[import-not-found]
            from mlx_vlm.prompt_utils import apply_chat_template as _tmpl  # type: ignore[import-not-found]
            from mlx_vlm.utils import load_config as _lcfg  # type: ignore[import-not-found]

            vlm_model, vlm_proc = _load(DEFAULT_VLM_REPO)
            vlm_cfg = _lcfg(DEFAULT_VLM_REPO)
            vlm_generate = _gen
            apply_tmpl = _tmpl
        except Exception:  # noqa: BLE001
            run_vlm = False

    def score_single_frame(jpg_path: Path, req_subjects: list[str]) -> dict[str, Any]:
        if not run_vlm or vlm_model is None:
            return {"upright": True, "good_framing": True, "subjects_found": True, "scene": "geometric_only"}
        subj_clause = (
            f"Check carefully if ALL of these required subjects are clearly visible in the image: {req_subjects}. Set \"subjects_found\" to true ONLY if visible, else false."
            if req_subjects
            else "Set \"subjects_found\" to true."
        )
        prompt = (
            "Inspect this 16:9 travel documentary video frame strictly. "
            "1) Set \"upright\" to false if the camera is rotated sideways/vertically by ~60-90 degrees (horizon/road/trees/faces tilted sideways) or upside-down; true ONLY if horizon and people are upright. "
            "2) Set \"good_framing\" to false if the camera accidentally points only at empty ground/shoes, an empty wire fence with no people, or an extreme blurry face blocking the lens. "
            f"3) {subj_clause} "
            "Reply ONLY with compact JSON: {\"upright\": true/false, \"good_framing\": true/false, \"subjects_found\": true/false, \"scene\": \"short 8-word description\"}"
        )
        formatted = apply_tmpl(vlm_proc, vlm_cfg, prompt, num_images=1)
        out = vlm_generate(vlm_model, vlm_proc, formatted, [str(jpg_path)], max_tokens=95, temp=0.0, verbose=False)
        txt = out.text if hasattr(out, "text") else str(out)
        return _parse_vlm_json(txt)

    beat_audits: list[dict[str, Any]] = []
    auto_swaps: list[dict[str, Any]] = []
    orientation_failures: list[dict[str, Any]] = []
    subject_failures: list[dict[str, Any]] = []

    is_16x9 = plan.width >= plan.height

    with tempfile.TemporaryDirectory(prefix="vidx_vlm_audit_") as td:
        tmp_dir = Path(td)
        for idx, clip in enumerate(plan.clips):
            src_p = Path(clip.source_path)
            jpg_p = tmp_dir / f"{clip.segment_id}.jpg"
            frm = _extract_midpoint_jpg(src_p, clip.in_sec, clip.out_sec, jpg_p)
            if frm is None:
                continue

            geom = check_geometric_16x9_integrity(frm) if is_16x9 else {"is_pillarboxed_vertical": False}
            req_subjs = list(getattr(clip, "expected_visual_subjects", []) or [])
            vlm_res = score_single_frame(jpg_p, req_subjs)

            upright_ok = bool(vlm_res.get("upright", True)) and not geom.get("is_pillarboxed_vertical", False)
            subj_ok = True if not req_subjs else bool(vlm_res.get("subjects_found", True))
            framing_ok = bool(vlm_res.get("good_framing", True))

            # If current angle fails uprightness or required subject presence, probe sibling 360° angles automatically!
            if auto_fix_sibling_angles and (not upright_ok or not subj_ok):
                cur_role = clip.view_role
                for cand_role in ("rear_selfie", "front_pov", "front_right", "front_left", "rear_right"):
                    if cand_role == cur_role:
                        continue
                    alt_name = src_p.name.replace(f"_{cur_role}_", f"_{cand_role}_")
                    alt_p = src_p.parent / alt_name
                    if alt_name == src_p.name or not alt_p.exists():
                        continue
                    alt_jpg = tmp_dir / f"{clip.segment_id}_{cand_role}.jpg"
                    alt_frm = _extract_midpoint_jpg(alt_p, clip.in_sec, clip.out_sec, alt_jpg)
                    if alt_frm is None:
                        continue
                    alt_geom = check_geometric_16x9_integrity(alt_frm) if is_16x9 else {"is_pillarboxed_vertical": False}
                    alt_vlm = score_single_frame(alt_jpg, req_subjs)
                    alt_up = bool(alt_vlm.get("upright", True)) and not alt_geom.get("is_pillarboxed_vertical", False)
                    alt_sub = True if not req_subjs else bool(alt_vlm.get("subjects_found", True))
                    alt_fr = bool(alt_vlm.get("good_framing", True))
                    if alt_up and alt_sub and (alt_fr or not framing_ok):
                        auto_swaps.append(
                            {
                                "segment_id": clip.segment_id,
                                "old_file": src_p.name,
                                "new_file": alt_p.name,
                                "reason": f"up={upright_ok}->True, subj={subj_ok}->True ({req_subjs}), scene={alt_vlm.get('scene')}",
                            }
                        )
                        clip.source_path = str(alt_p.resolve())
                        clip.stream_id = alt_p.stem
                        clip.view_role = cand_role
                        upright_ok, subj_ok, framing_ok, vlm_res = alt_up, alt_sub, alt_fr, alt_vlm
                        break

            rec = {
                "segment_id": clip.segment_id,
                "file": Path(clip.source_path).name,
                "required_subjects": req_subjs,
                "upright_ok": upright_ok,
                "subjects_ok": subj_ok,
                "framing_ok": framing_ok,
                "vlm_scene": vlm_res.get("scene", ""),
            }
            beat_audits.append(rec)
            if not upright_ok:
                orientation_failures.append(rec)
            if not subj_ok:
                subject_failures.append(rec)

    if vlm_model is not None:
        del vlm_model, vlm_proc
        gc.collect()
        try:
            import mlx.core as mx  # type: ignore[import-not-found]

            mx.clear_cache()
        except Exception:  # noqa: BLE001
            pass

    report = {
        "plan_id": plan.plan_id,
        "vlm_enabled": run_vlm,
        "beats_audited": len(beat_audits),
        "auto_angle_swaps": auto_swaps,
        "orientation_failures": orientation_failures,
        "subject_grounding_failures": subject_failures,
        "passed_visual_grounding": len(orientation_failures) == 0 and len(subject_failures) == 0,
        "beats": beat_audits,
    }
    if out_json_path is not None:
        out_json_path.parent.mkdir(parents=True, exist_ok=True)
        out_json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
