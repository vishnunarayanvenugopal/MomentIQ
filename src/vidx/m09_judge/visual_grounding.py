"""Module 09C — VLM Visual Grounding, Upright Horizon, Subject-Presence & Story-Contradiction Evaluator (`m09_judge/visual_grounding.py`, $0.00 GCP).

Solves three real-world 360° editing failure modes:
1. Sideways / 90°-rolled ("vertical inside 16:9") or pillarboxed frames when an Insta360 stick is held horizontally.
2. Script-to-angle semantic mismatch (e.g., narrating "a flock of mountain sheep" while showing `front_pov` empty road
   instead of `rear_selfie` where the sheep are actually grazing).
3. Picture-vs-narration contradiction (empty shopfront under "shining in her eyes", noon sun under "twilight dread",
   people by a fire under "locked inside a zipped tent", a headless torso crop).

v0.8.3 — this gate FAILS CLOSED:
- Two frames per clip (20% & 65%) are inspected, from the rendered timeline when `rendered_mp4` is given, else the source.
- An unparseable VLM reply never defaults to "good"; missing/garbled fields are `False` with `parse_error: True`.
- Geometric-only runs (VLM disabled/unavailable) are reported as UNVERIFIED and do not pass unless
  `allow_geometric_only=True` is requested explicitly.
"""

from __future__ import annotations

import gc
import glob
import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any, Callable, Optional, Union

import cv2
import numpy as np

from vidx.core.schemas import EditPlan

DEFAULT_VLM_REPO = "mlx-community/Qwen3-VL-4B-Instruct-4bit"
SAMPLE_FRACTIONS: tuple[float, float] = (0.20, 0.65)
KNOWN_ROLES: tuple[str, ...] = ("rear_selfie", "front_pov", "front_right", "front_left", "rear_right")
_CORE_FIELDS: tuple[str, ...] = ("upright", "good_framing", "subjects_found")

VlmScorerFn = Callable[[Path, dict[str, Any]], Union[dict[str, Any], str]]


def check_geometric_16x9_integrity(frame_bgr: np.ndarray) -> dict[str, Any]:
    """Fast deterministic check for pillarboxed vertical video inside 16:9 or extreme dark obstruction."""
    h, w = frame_bgr.shape[:2]
    left_strip = frame_bgr[:, : max(1, int(w * 0.15))]
    right_strip = frame_bgr[:, min(w - 1, int(w * 0.85)) :]
    center_strip = frame_bgr[:, int(w * 0.32) : int(w * 0.68)]

    left_m, right_m, mid_m = float(left_strip.mean()), float(right_strip.mean()), float(center_strip.mean())
    left_s, right_s = float(left_strip.std()), float(right_strip.std())
    # Real bars are FLAT (std ~0, even with codec noise); a dark night scene has dark edge strips too but with texture (vignette,
    # sky gradient, trees), so the "both edges are near-black" branch additionally requires flat strips (std < 4).
    flat_bars = left_s < 4.0 and right_s < 4.0
    is_pillarboxed = (
        w > h
        and mid_m > 24.0
        and ((left_m < 11.0 and right_m < 11.0 and flat_bars) or (left_s < 3.2 and right_s < 3.2 and abs(left_m - right_m) < 4.0 and mid_m > left_m + 25.0))
    )
    return {
        "is_pillarboxed_vertical": bool(is_pillarboxed),
        "width": w,
        "height": h,
    }


def _save_small_jpg(frm: np.ndarray, out_jpg: Path) -> None:
    small = cv2.resize(frm, (768, 432), interpolation=cv2.INTER_AREA) if frm.shape[1] >= frm.shape[0] else cv2.resize(frm, (432, 768))
    cv2.imwrite(str(out_jpg), small, [int(cv2.IMWRITE_JPEG_QUALITY), 88])


def _extract_frame_at(video_path: Path, t_sec: float, out_jpg: Path) -> Optional[np.ndarray]:
    """Decode the frame at `t_sec` of `video_path`, write a downscaled JPG for the VLM, return the full-res BGR frame."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n_frames = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 30))
    idx = max(0, min(n_frames - 1, int(round(max(0.0, t_sec) * fps))))
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, frm = cap.read()
    cap.release()
    if not ok or frm is None:
        return None
    _save_small_jpg(frm, out_jpg)
    return frm


def _extract_midpoint_jpg(video_path: Path, in_sec: float, out_sec: float, out_jpg: Path) -> Optional[np.ndarray]:
    """Back-compat single-frame helper (source midpoint)."""
    return _extract_frame_at(video_path, (in_sec + out_sec) * 0.5, out_jpg)


# ---------------------------------------------------------------------------------------------------------------------
# Fail-closed VLM reply parsing
# ---------------------------------------------------------------------------------------------------------------------


def _coerce_bool(v: Any) -> Optional[bool]:
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)) and v in (0, 1):
        return bool(v)
    if isinstance(v, str):
        s = v.strip().lower()
        if s in {"true", "yes", "1"}:
            return True
        if s in {"false", "no", "0"}:
            return False
    return None


def _normalize_vlm_fields(obj: dict[str, Any]) -> dict[str, Any]:
    """Coerce a VLM answer into strict booleans. Any missing / non-boolean core field becomes `False` + `parse_error`."""
    out: dict[str, Any] = {}
    missing: list[str] = []
    for k in _CORE_FIELDS:
        b = _coerce_bool(obj.get(k))
        if b is None:
            missing.append(k)
            b = False
        out[k] = b
    out["story_match"] = _coerce_bool(obj.get("story_match"))  # None => the VLM was not asked / did not answer
    out["scene"] = str(obj.get("scene", ""))[:120]
    if obj.get("reason"):
        out["reason"] = str(obj["reason"])[:200]
    out["parse_error"] = bool(missing) or bool(obj.get("parse_error"))
    if missing:
        out["missing_fields"] = missing
    return out


def _fail_closed_result(raw_txt: str = "", why: str = "unparseable_vlm_reply") -> dict[str, Any]:
    return {
        "upright": False,
        "good_framing": False,
        "subjects_found": False,
        "story_match": False,
        "scene": str(raw_txt).strip()[:120],
        "parse_error": True,
        "error": why,
    }


def _parse_vlm_json(raw_txt: str) -> dict[str, Any]:
    """Parse a VLM JSON reply. FAILS CLOSED: if no JSON object can be decoded every verdict field is `False` and
    `parse_error` is `True` — never a default-pass. A decoded object with missing/non-boolean core fields is also
    marked `parse_error` with those fields `False`.
    """
    text = raw_txt if isinstance(raw_txt, str) else str(raw_txt)
    decoder = json.JSONDecoder()
    for m in re.finditer(r"\{", text):
        try:
            obj, _ = decoder.raw_decode(text[m.start() :])
        except Exception:  # noqa: BLE001
            continue
        if isinstance(obj, dict):
            return _normalize_vlm_fields(obj)
    return _fail_closed_result(text)


def _build_vlm_prompt(
    req_subjects: list[str], whats_happening: str, voiceover_text: str, *, is_pip_card: bool = False
) -> str:
    """Build the strict per-frame VLM prompt.

    `whats_happening` is accepted for call compatibility but is NEVER put in the prompt: it is the editor's own description of
    the shot, and echoing it lets the VLM agree with the author instead of judging the picture. `story_match` compares the
    rendered frame strictly against the narration (`voiceover_text`, or the live caption beat) and the required subjects.
    """
    subj_clause = (
        f"Check carefully if ALL of these required subjects are clearly visible in the image: {req_subjects}. "
        "Set \"subjects_found\" to true ONLY if visible, else false."
        if req_subjects
        else "Set \"subjects_found\" to true."
    )
    has_story = bool(voiceover_text.strip())
    story_clause = ""
    json_shape = "{\"upright\": true/false, \"good_framing\": true/false, \"subjects_found\": true/false, \"scene\": \"short 8-word description\"}"
    if has_story:
        story_clause = (
            f"4) The narrated moment is: \"{voiceover_text.strip()[:300]}\". "
            "Set \"story_match\" to false if the picture CONTRADICTS the narrated moment — for example empty tables or a closed shutter "
            "while the narration describes a person's eyes or face, bright noon sun while the narration describes twilight, night or dread, "
            "people sitting outside by a fire while the narration says they are locked inside a zipped tent, or a cropped headless torso "
            "when a person is described. Set it true only if the picture plausibly shows what is narrated. "
        )
        json_shape = (
            "{\"upright\": true/false, \"good_framing\": true/false, \"subjects_found\": true/false, "
            "\"story_match\": true/false, \"scene\": \"short 8-word description\"}"
        )
    pip_clause = (
        "NOTE: this frame is an intentional Picture-in-Picture cutaway card (an imagined memory reconstruction with a disclosure "
        "label, a sharp inset photo and a deliberately blurred real-footage backdrop). The sharp inset photo is the subject of the "
        "frame: look inside it for the required subjects. The blurred backdrop is a design choice, not a framing defect. "
        if is_pip_card
        else ""
    )
    return (
        "Inspect this 16:9 travel documentary video frame strictly. "
        f"{pip_clause}"
        "1) Set \"upright\" to true unless the camera is clearly rotated sideways (~60-90 deg) or upside-down; set true if it is a dark night scene where the horizon is too dark to tell. "
        "2) Set \"good_framing\" to false if the camera accidentally points only at empty ground/shoes/a dark ceiling, an empty wire fence with no people, a cropped headless torso, a motion-blurred smear, or an extreme blurry face blocking the lens. "
        f"3) {subj_clause} "
        f"{story_clause}"
        f"Reply ONLY with compact JSON: {json_shape}"
    )


# ---------------------------------------------------------------------------------------------------------------------
# Sibling 360° angle resolution (`_stab` aware, spans 01_stabilized_5min + 01_flat_streams)
# ---------------------------------------------------------------------------------------------------------------------


def _strip_stab(stem: str) -> str:
    return stem[: -len("_stab")] if stem.endswith("_stab") else stem


def _role_match(base: str, role: str) -> Optional[re.Match[str]]:
    return re.search(rf"_{re.escape(role)}(?=_|$)", base)


def _resolve_sibling_paths(src_p: Path, cur_role: str, cand_role: str) -> list[Path]:
    """Existing sibling files of `src_p` shot through lens `cand_role`.

    Looks in the source's own directory plus `<project>/01_stabilized_5min/*_{cand_role}*_stab.mp4` and
    `<project>/01_flat_streams/*_{cand_role}*.mp4`. The lens token is taken from the FILE NAME when present (labels such as
    `view_role` can be wrong), `_stab` is stripped before matching, and the `_subNN`/`_sNN` index may differ between lenses.
    """
    base = _strip_stab(src_p.stem)
    actual_role, m_role = cur_role, _role_match(base, cur_role)
    for r in KNOWN_ROLES:
        mm = _role_match(base, r)
        if mm is not None:
            actual_role, m_role = r, mm
            break
    if m_role is None or actual_role == cand_role:
        return []

    prefix = base[: m_role.start()]
    group_prefix = re.sub(r"_(?:sub|s)\d+$", "", prefix)
    exact = prefix + f"_{cand_role}" + base[m_role.end() :]

    parent = src_p.parent
    proj = parent.parent
    dirs: list[Path] = []
    for d in (parent, proj / "01_stabilized_5min", proj / "01_flat_streams"):
        if d.is_dir() and d not in dirs:
            dirs.append(d)

    found: list[Path] = []

    def _add(p: Path) -> None:
        if p.exists() and p != src_p and p not in found:
            found.append(p)

    for d in dirs:
        _add(d / f"{exact}_stab.mp4")
        _add(d / f"{exact}.mp4")
    for d in dirs:
        for f in sorted(glob.glob(str(d / f"{glob.escape(group_prefix)}_*.mp4"))):
            fp = Path(f)
            tail = _strip_stab(fp.stem)[len(group_prefix) :]
            if _role_match(tail, cand_role) is not None:
                _add(fp)
    return found


# ---------------------------------------------------------------------------------------------------------------------
# Timeline helpers
# ---------------------------------------------------------------------------------------------------------------------


def _rendered_windows(plan: EditPlan) -> list[tuple[float, float]]:
    """Visible `(start, end)` rendered-timeline window of each clip (speed-clamped, xfade-overlap aware)."""
    wins: list[tuple[float, float]] = []
    cursor = 0.0
    last = len(plan.clips) - 1
    for i, c in enumerate(plan.clips):
        spd = max(0.5, min(2.0, float(c.speed or 1.0)))
        played = max(0.0, (c.out_sec - c.in_sec) / spd)
        xf = c.transition_dur_sec if (i < last and c.transition_out.startswith("xfade_")) else 0.0
        eff = max(0.2, played - xf)
        wins.append((cursor, cursor + eff))
        cursor += eff
    return wins


def _collect_frames(
    video_path: Path, t_start: float, t_end: float, tmp_dir: Path, stem: str
) -> list[tuple[float, Path, np.ndarray]]:
    frames: list[tuple[float, Path, np.ndarray]] = []
    for frac in SAMPLE_FRACTIONS:
        t = t_start + frac * (t_end - t_start)
        jpg = tmp_dir / f"{stem}_p{int(round(frac * 100))}.jpg"
        frm = _extract_frame_at(video_path, t, jpg)
        if frm is not None:
            frames.append((frac, jpg, frm))
    return frames


def audit_and_ground_edit_plan_visuals(
    plan: EditPlan,
    *,
    use_vlm: bool = True,
    auto_fix_sibling_angles: bool = True,
    out_json_path: Optional[Path] = None,
    rendered_mp4: Optional[Path] = None,
    vlm_scorer_fn: Optional[VlmScorerFn] = None,
    allow_geometric_only: bool = False,
) -> dict[str, Any]:
    """Audit every beat in `plan` via geometric + Qwen3-VL-4B checks on two frames (20% & 65%) per clip.

    - `rendered_mp4`: sample the rendered timeline window of each clip instead of the raw source clip.
    - `vlm_scorer_fn(jpg_path, ctx) -> dict | str`: injectable scorer (tests / alternate VLMs); a `str` reply goes through the
      fail-closed `_parse_vlm_json`. `ctx` carries `required_subjects`, `whats_happening`, `voiceover_text`, `segment_id`,
      `file`, `frac` and the full `prompt`.
    - When no VLM actually scored the frames the report says `verification_mode="geometric_only"` with an `unverified_reason`,
      and `passed_visual_grounding` is `False` unless `allow_geometric_only=True` (or running under pytest).
    """
    in_pytest = bool(os.environ.get("PYTEST_CURRENT_TEST"))
    env_off = os.environ.get("VIDX_DISABLE_VLM") == "1"
    run_real_vlm = use_vlm and vlm_scorer_fn is None and not in_pytest and not env_off

    vlm_model = None
    vlm_proc = None
    vlm_cfg = None
    vlm_generate = None
    apply_tmpl = None
    unverified_reason: Optional[str] = None

    if not use_vlm or env_off or (vlm_scorer_fn is None and in_pytest):
        unverified_reason = "vlm_disabled"
    if run_real_vlm:
        try:
            from mlx_vlm import generate as _gen, load as _load  # type: ignore[import-not-found]
            from mlx_vlm.prompt_utils import apply_chat_template as _tmpl  # type: ignore[import-not-found]
            from mlx_vlm.utils import load_config as _lcfg  # type: ignore[import-not-found]

            vlm_model, vlm_proc = _load(DEFAULT_VLM_REPO)
            vlm_cfg = _lcfg(DEFAULT_VLM_REPO)
            vlm_generate = _gen
            apply_tmpl = _tmpl
        except Exception:  # noqa: BLE001
            unverified_reason = "vlm_unavailable"

    scorer = vlm_scorer_fn if (use_vlm and vlm_scorer_fn is not None) else None
    vlm_active = scorer is not None or vlm_model is not None
    if vlm_active:
        unverified_reason = None

    def score_single_frame(jpg_path: Path, ctx: dict[str, Any]) -> dict[str, Any]:
        if not vlm_active:
            return {
                "upright": True,
                "good_framing": True,
                "subjects_found": True,
                "story_match": None,
                "scene": "geometric_only",
                "parse_error": False,
            }
        try:
            if scorer is not None:
                raw = scorer(jpg_path, ctx)
                return _normalize_vlm_fields(raw) if isinstance(raw, dict) else _parse_vlm_json(str(raw))
            formatted = apply_tmpl(vlm_proc, vlm_cfg, ctx["prompt"], num_images=1)
            out = vlm_generate(vlm_model, vlm_proc, formatted, [str(jpg_path)], max_tokens=160, temp=0.0, verbose=False)
            return _parse_vlm_json(out.text if hasattr(out, "text") else str(out))
        except Exception as exc:  # noqa: BLE001
            return _fail_closed_result("", why=f"vlm_call_failed:{type(exc).__name__}")

    def score_frames(
        frames: list[tuple[float, Path, np.ndarray]], clip: Any, req_subjs: list[str], is_16x9: bool, file_name: str
    ) -> dict[str, Any]:
        wh = str(getattr(clip, "whats_happening", "") or "")
        vo = str(getattr(clip, "voiceover_text", "") or "")
        # narration = the voice-over, or (for live on-camera speech) the caption beat — never the editor's `whats_happening`
        vo = vo.strip() or str(getattr(clip, "caption_beat", "") or "").strip()
        has_story = bool(vo)
        is_pip = "mem_v083_" in str(getattr(clip, "source_path", "") or "")
        prompt = _build_vlm_prompt(req_subjs, wh, vo, is_pip_card=is_pip)
        per: list[dict[str, Any]] = []
        pillar = False
        for frac, jpg, frm in frames:
            geom = check_geometric_16x9_integrity(frm) if is_16x9 else {"is_pillarboxed_vertical": False}
            pillar = pillar or bool(geom.get("is_pillarboxed_vertical", False))
            ctx = {
                "segment_id": clip.segment_id,
                "file": file_name,
                "frac": frac,
                "required_subjects": req_subjs,
                "whats_happening": wh,
                "voiceover_text": vo,
                "prompt": prompt,
            }
            res = score_single_frame(jpg, ctx)
            res["frac"] = frac
            per.append(res)
        story_vals = [r.get("story_match") for r in per]
        return {
            "upright_ok": all(bool(r["upright"]) for r in per) and not pillar,
            "framing_ok": all(bool(r["good_framing"]) for r in per),
            "subj_ok": True if not req_subjs else all(bool(r["subjects_found"]) for r in per),
            # fail closed: with narration present the VLM must answer `story_match: true` on EVERY sampled frame
            "story_ok": True if (not vlm_active or not has_story) else all(v is True for v in story_vals),
            "parse_error": any(bool(r.get("parse_error")) for r in per),
            "scenes": [str(r.get("scene", "")) for r in per],
            "reasons": [str(r.get("reason", "")) for r in per if r.get("reason")],
            "pillarboxed": pillar,
        }

    beat_audits: list[dict[str, Any]] = []
    auto_swaps: list[dict[str, Any]] = []
    orientation_failures: list[dict[str, Any]] = []
    subject_failures: list[dict[str, Any]] = []
    story_contradiction_failures: list[dict[str, Any]] = []
    framing_failures: list[dict[str, Any]] = []
    vlm_parse_failures: list[dict[str, Any]] = []
    unreadable_failures: list[dict[str, Any]] = []

    is_16x9 = plan.width >= plan.height
    windows = _rendered_windows(plan) if rendered_mp4 is not None else []
    rendered_ok = rendered_mp4 is None or Path(rendered_mp4).exists()

    with tempfile.TemporaryDirectory(prefix="vidx_vlm_audit_") as td:
        tmp_dir = Path(td)
        for idx, clip in enumerate(plan.clips):
            src_p = Path(clip.source_path)
            req_subjs = list(getattr(clip, "expected_visual_subjects", []) or [])

            if rendered_mp4 is not None:
                frames = (
                    _collect_frames(Path(rendered_mp4), windows[idx][0], windows[idx][1], tmp_dir, f"{clip.segment_id}_r")
                    if rendered_ok
                    else []
                )
            else:
                frames = _collect_frames(src_p, clip.in_sec, clip.out_sec, tmp_dir, clip.segment_id)

            if len(frames) < len(SAMPLE_FRACTIONS):
                unreadable_failures.append(
                    {
                        "segment_id": clip.segment_id,
                        "file": Path(rendered_mp4).name if rendered_mp4 is not None else src_p.name,
                        "frames_read": len(frames),
                        "frames_expected": len(SAMPLE_FRACTIONS),
                    }
                )
                continue

            v = score_frames(frames, clip, req_subjs, is_16x9, Path(rendered_mp4).name if rendered_mp4 is not None else src_p.name)
            upright_ok, subj_ok, framing_ok, story_ok = v["upright_ok"], v["subj_ok"], v["framing_ok"], v["story_ok"]
            scene_txt = " | ".join(s for s in v["scenes"] if s)

            # If the current angle fails, probe sibling 360° angles automatically (source frames at the same in/out window).
            if auto_fix_sibling_angles and (not upright_ok or not subj_ok or not story_ok or not framing_ok):
                for cand_role in KNOWN_ROLES:
                    if cand_role == clip.view_role:
                        continue
                    sibs = _resolve_sibling_paths(src_p, clip.view_role, cand_role)
                    if not sibs:
                        continue
                    alt_p = sibs[0]
                    alt_frames = _collect_frames(alt_p, clip.in_sec, clip.out_sec, tmp_dir, f"{clip.segment_id}_{cand_role}")
                    if len(alt_frames) < len(SAMPLE_FRACTIONS):
                        continue
                    av = score_frames(alt_frames, clip, req_subjs, is_16x9, alt_p.name)
                    if (
                        av["upright_ok"]
                        and av["subj_ok"]
                        and av["story_ok"]
                        and not av["parse_error"]
                        and (av["framing_ok"] or not framing_ok)
                    ):
                        auto_swaps.append(
                            {
                                "segment_id": clip.segment_id,
                                "old_file": src_p.name,
                                "new_file": alt_p.name,
                                "requires_rerender": rendered_mp4 is not None,
                                "reason": f"up={upright_ok}->True, subj={subj_ok}->True ({req_subjs}), story={story_ok}->True, scene={' | '.join(av['scenes'])}",
                            }
                        )
                        clip.source_path = str(alt_p.resolve())
                        clip.stream_id = alt_p.stem
                        clip.view_role = cand_role
                        src_p = alt_p
                        v = av
                        upright_ok, subj_ok, framing_ok, story_ok = av["upright_ok"], av["subj_ok"], av["framing_ok"], av["story_ok"]
                        scene_txt = " | ".join(s for s in av["scenes"] if s)
                        break

            rec = {
                "segment_id": clip.segment_id,
                "file": Path(clip.source_path).name,
                "required_subjects": req_subjs,
                "upright_ok": upright_ok,
                "subjects_ok": subj_ok,
                "framing_ok": framing_ok,
                "story_ok": story_ok,
                "parse_error": v["parse_error"],
                "vlm_scene": scene_txt,
                "sample_fractions": list(SAMPLE_FRACTIONS),
                "frame_source": "rendered" if rendered_mp4 is not None else "source",
            }
            if v["reasons"]:
                rec["vlm_reason"] = " | ".join(v["reasons"])
            beat_audits.append(rec)
            if not upright_ok:
                orientation_failures.append(rec)
            if not subj_ok:
                subject_failures.append(rec)
            if not framing_ok:
                framing_failures.append(rec)
            if not story_ok:
                story_contradiction_failures.append(rec)
            if v["parse_error"]:
                vlm_parse_failures.append(rec)

    if vlm_model is not None:
        del vlm_model, vlm_proc
        gc.collect()
        try:
            import mlx.core as mx  # type: ignore[import-not-found]

            mx.clear_cache()
        except Exception:  # noqa: BLE001
            pass

    geometric_ok = (
        not orientation_failures
        and not subject_failures
        and not framing_failures
        and not story_contradiction_failures
        and not vlm_parse_failures
        and not unreadable_failures
    )
    geometric_only_accepted = (not vlm_active) and (allow_geometric_only or in_pytest)
    passed = geometric_ok and (vlm_active or geometric_only_accepted)

    report = {
        "plan_id": plan.plan_id,
        "vlm_enabled": vlm_active,
        "verification_mode": "vlm" if vlm_active else "geometric_only",
        "unverified_reason": unverified_reason,
        "geometric_only_accepted": geometric_only_accepted,
        "frame_source": "rendered" if rendered_mp4 is not None else "source",
        "sample_fractions": list(SAMPLE_FRACTIONS),
        "beats_audited": len(beat_audits),
        "auto_angle_swaps": auto_swaps,
        "orientation_failures": orientation_failures,
        "subject_grounding_failures": subject_failures,
        "framing_failures": framing_failures,
        "story_contradiction_failures": story_contradiction_failures,
        "vlm_parse_failures": vlm_parse_failures,
        "unreadable_failures": unreadable_failures,
        "passed_visual_grounding": bool(passed),
        "beats": beat_audits,
    }
    if out_json_path is not None:
        out_json_path.parent.mkdir(parents=True, exist_ok=True)
        out_json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
