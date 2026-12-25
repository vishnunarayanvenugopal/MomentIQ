"""v0.8.3 first-5-minute demo builder: compile -> master audio -> 1080p render -> fail-closed gates -> judge packet.

Run from anywhere (the repo root is resolved from this file)::

    uv run python -m vidx.m04_director.build_v083_demo                 # every stage
    uv run python -m vidx.m04_director.build_v083_demo --stages gates  # re-run only the gates on the existing render

Stages (each one re-loads the plan JSON written by the previous stage, so they can be run independently):

* ``memory``  - ensure the two disclosed memory cutaways exist, cover ``memory_cutaways.render_sec`` and carry the
  ``IMAGINED FLASH`` / ``MEMORY RECONSTRUCTION`` badges (checked against the spec the cutaways are rendered from).
* ``compile`` - `compile_declarative_story_plan` with real Qwen3 pre-synthesis into a fresh ``_vo_cache_v083`` cache.
* ``audio``   - `run_audio_pipeline` replaying that exact cache (``VIDX_TTS_CACHE_DIR``) -> ``-14 LUFS`` master + Whisper captions.
* ``render``  - `run_render_pipeline` with the master audio.
* ``gates``   - m07 verify, m09 edit judge and m09 visual grounding (Qwen3-VL on the *rendered* frames); fail-closed.
* ``packet``  - per-beat pitch/pace telemetry JSON + 4x4 (2560x1440) 16-frame storyboard.

Frozen baselines (``06_render/v08_baseline_backup``, ``plan_v081_*``, ``plan_v082_*``) are never touched: every output
name carries the ``plan_v083_`` prefix.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Optional

REPO_ROOT = Path(__file__).resolve().parents[3]
PROJECT_DIR = REPO_ROOT / "projects" / "full_bike_trip_film"
STORY_YAML = REPO_ROOT / "configs" / "story_v083_first_5min.yaml"
PLAN_ID = "plan_v083_first_5min_demo_1_1x_16x9"
VO_CACHE_DIR = PROJECT_DIR / "05_audio" / "_vo_cache_v083"
PLAN_JSON = PROJECT_DIR / "04_plan" / f"{PLAN_ID}.json"
PACKET_COPY_DIR = Path("/Users/vishnunarayanvenugopal/.gemini/antigravity/brain/f941d749-6962-4201-92f4-a667eb5ba12a")

JUDGE_MIN_SCORE = 4.70
STAGES = ("memory", "compile", "audio", "render", "gates", "packet")

# 16 key moments of the storyboard: (label, segment_id, fraction of the clip's rendered window).
PACKET_MOMENTS: list[tuple[str, str, float]] = [
    ("Cold open #209", "cold_01_only_me", 0.50),
    ("Rear-lens railing (seg_002)", "cold_02_whip_trim", 0.85),
    ("Police PiP disclosure", "cold_03_police_memory", 0.55),
    ("Wild elephant (042)", "cold_05_wild_elephant", 0.50),
    ("Chechi: Ente Kada", "cold_06_chechi_tease", 0.50),
    ("FIVE SUMMITS 2.5D title", "cold_09_hero_title", 0.60),
    ("Topo route map + safe zone", "ch1_10_topo_route_card", 0.55),
    ("6:57 AM launch", "ch1_11_dawn_launch", 0.50),
    ("6:57 AM axe reconstruction", "ch1_12_axe_memory", 0.55),
    ("Full riders (043)", "ch1_13_real_riders_wide", 0.50),
    ("5:15 PM dusk locked-house trail", "act2_27_locked_house_trail_a", 0.50),
    ("SEA OF STARS sparkle", "act2_34_sea_of_stars", 0.60),
    ("Nylon tent midnight wind", "act2_38_tent_wall_wind", 0.50),
    ("6:45 AM golden sunrise", "ch2_40_golden_sunrise", 0.50),
    ("Chechi's eyes (ch2_47)", "ch2_47_unspoken_dreams", 0.50),
    ("Chechi's farewell embrace (ch2_48)", "ch2_48_teary_farewell_a", 0.50),
]


class GateFailure(RuntimeError):
    """A fail-closed quality gate did not pass."""


def _log(msg: str) -> None:
    print(f"[build_v083] {msg}", flush=True)


def _load_plan() -> Any:
    from vidx.core.schemas import EditPlan

    return EditPlan.model_validate_json(PLAN_JSON.read_text(encoding="utf-8"))


def _save_plan(plan: Any) -> None:
    PLAN_JSON.parent.mkdir(parents=True, exist_ok=True)
    PLAN_JSON.write_text(plan.model_dump_json(indent=2), encoding="utf-8")


def _probe_duration(path: Path) -> float:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
        check=True, capture_output=True, text=True,
    ).stdout.strip()
    return float(out)


# ----------------------------------------------------------------------------------------------------------------------
# Stage: memory cutaways
# ----------------------------------------------------------------------------------------------------------------------
def stage_memory() -> dict[str, Any]:
    from vidx.m04_director.v083_declarative_compiler import _load_spec, ensure_v083_memory_cutaways

    paths = ensure_v083_memory_cutaways(PROJECT_DIR, yaml_path=STORY_YAML, repo_root=REPO_ROOT)
    spec = _load_spec(STORY_YAML)
    mem = spec["memory_cutaways"]
    need = float(mem.get("render_sec", 9.0))
    badge_text = " ".join(
        str(mem[k][f]) for k in ("police_pip", "real_riders_axe") for f in mem[k] if f in {"header_label", "header_sublabel", "stamp_label", "stamp_sublabel"}
    ).upper()
    for word in ("IMAGINED FLASH", "MEMORY RECONSTRUCTION"):
        if word not in badge_text:
            raise GateFailure(f"memory cutaway badges are missing the {word!r} disclosure")
    report: dict[str, Any] = {}
    for key, p in paths.items():
        if not p.exists():
            raise GateFailure(f"memory cutaway missing: {p}")
        dur = _probe_duration(p)
        if dur < need - 0.25:
            raise GateFailure(f"{p.name} is {dur:.2f}s, needs >= {need - 0.25:.2f}s")
        report[key] = {"path": str(p), "duration_sec": round(dur, 3)}
    _log(f"memory cutaways OK: {json.dumps(report)}")
    return report


# ----------------------------------------------------------------------------------------------------------------------
# Stage: compile
# ----------------------------------------------------------------------------------------------------------------------
def stage_compile() -> Any:
    from vidx.m04_director.v083_declarative_compiler import compile_declarative_story_plan, make_pre_synthesize_vo_fn
    from vidx.m05_audio.storyteller_tts import release_storyteller_tts_cache

    VO_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    plan = compile_declarative_story_plan(
        STORY_YAML, PROJECT_DIR, pre_synthesize_vo_fn=make_pre_synthesize_vo_fn(VO_CACHE_DIR), repo_root=REPO_ROOT
    )
    release_storyteller_tts_cache()
    _save_plan(plan)
    total = sum((c.out_sec - c.in_sec) / max(0.5, c.speed or 1.0) for c in plan.clips)
    _log(f"compiled {len(plan.clips)} clips (~{total:.1f}s raw) -> {PLAN_JSON}")
    return plan


# ----------------------------------------------------------------------------------------------------------------------
# Stage: audio
# ----------------------------------------------------------------------------------------------------------------------
def stage_audio(plan: Any) -> Any:
    from vidx.m05_audio.audio import run_audio_pipeline

    os.environ["VIDX_TTS_CACHE_DIR"] = str(VO_CACHE_DIR)  # replay the compile-time synthesis, never duplicate it
    rep = run_audio_pipeline(plan, PROJECT_DIR)
    _save_plan(plan)  # captions are now Whisper word-aligned; the render must use exactly these
    (PROJECT_DIR / "05_audio" / f"{PLAN_ID}_audio_report.json").write_text(rep.model_dump_json(indent=2), encoding="utf-8")
    _log(f"master audio {rep.master_audio_path}: {rep.integrated_lufs} LUFS, {rep.true_peak_dbtp} dBTP, {rep.duration_sec}s, engine={rep.tts_engine}")
    return rep


# ----------------------------------------------------------------------------------------------------------------------
# Stage: render
# ----------------------------------------------------------------------------------------------------------------------
def stage_render(plan: Any) -> Any:
    from vidx.m06_render.render import run_render_pipeline

    master = PROJECT_DIR / "05_audio" / f"{PLAN_ID}_master.wav"
    if not master.exists():
        raise GateFailure(f"master audio missing: {master} (run the audio stage first)")
    out = run_render_pipeline(plan, PROJECT_DIR, master_audio_path=master)
    (PROJECT_DIR / "06_render" / f"{PLAN_ID}_render_output.json").write_text(out.model_dump_json(indent=2), encoding="utf-8")
    _log(f"rendered {out.video_path}: {out.duration_sec}s {out.width}x{out.height} in {out.wall_sec:.0f}s")
    return out


def _load_render_output() -> Any:
    from vidx.core.schemas import RenderOutput

    return RenderOutput.model_validate_json((PROJECT_DIR / "06_render" / f"{PLAN_ID}_render_output.json").read_text(encoding="utf-8"))


# ----------------------------------------------------------------------------------------------------------------------
# Stage: gates
# ----------------------------------------------------------------------------------------------------------------------
def stage_gates(plan: Any, render_out: Any) -> dict[str, Any]:
    from vidx.core.schemas import FlatManifest
    from vidx.m07_verify.verify import run_verify_pipeline
    from vidx.m09_judge.edit_judge import evaluate_edit_and_render_quality
    from vidx.m09_judge.visual_grounding import audit_and_ground_edit_plan_visuals

    verify_dir = PROJECT_DIR / "07_verify"
    verify_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = {}
    failures: list[str] = []

    # Gate 1 - m07 verify
    vrep = run_verify_pipeline(plan, render_out, PROJECT_DIR)
    (verify_dir / "v083_5min_verify_report.json").write_text(vrep.model_dump_json(indent=2), encoding="utf-8")
    results["verify"] = {
        "passed": vrep.passed, "defects": vrep.defects, "duration_delta_sec": vrep.duration_delta_sec,
        "black_frame_events": vrep.black_frame_events, "silence_events": vrep.silence_events,
        "integrated_lufs": vrep.integrated_lufs, "true_peak_dbtp": vrep.true_peak_dbtp,
    }
    _log(f"GATE 1 verify: {json.dumps(results['verify'])}")
    if not vrep.passed or vrep.defects:
        failures.append(f"verify: passed={vrep.passed} defects={vrep.defects}")

    # Gate 2 - edit judge
    flat = FlatManifest.model_validate_json((PROJECT_DIR / "01_flat_streams" / "flat_manifest.json").read_text(encoding="utf-8"))
    jrep = evaluate_edit_and_render_quality(
        plan, flat, rendered_mp4=Path(render_out.video_path), out_json_path=verify_dir / "v083_5min_1_1x_judge_report.json"
    )
    results["judge"] = {
        "passed_cinema_bar": jrep["passed_cinema_bar"], "overall": jrep["overall_judge_score_out_of_5"],
        "rubric_scores": jrep["rubric_scores"], "vfx_modes_active": jrep["vfx_modes_active"],
    }
    _log(f"GATE 2 judge: {json.dumps(results['judge'])}")
    if not jrep["passed_cinema_bar"] or jrep["overall_judge_score_out_of_5"] < JUDGE_MIN_SCORE:
        failures.append(f"judge: bar={jrep['passed_cinema_bar']} score={jrep['overall_judge_score_out_of_5']} (need >= {JUDGE_MIN_SCORE})")

    # Gate 3 - Qwen3-VL visual grounding on the RENDERED frames
    grep = audit_and_ground_edit_plan_visuals(
        plan, use_vlm=True, auto_fix_sibling_angles=False, rendered_mp4=Path(render_out.video_path),
        out_json_path=verify_dir / "v083_5min_visual_grounding.json",
    )
    results["visual_grounding"] = {
        "passed": grep["passed_visual_grounding"], "mode": grep["verification_mode"], "beats_audited": grep["beats_audited"],
        "unverified_reason": grep.get("unverified_reason"),
        **{k: len(grep[k]) for k in (
            "orientation_failures", "subject_grounding_failures", "framing_failures", "story_contradiction_failures",
            "vlm_parse_failures", "unreadable_failures")},
    }
    _log(f"GATE 3 visual grounding: {json.dumps(results['visual_grounding'])}")
    if not grep["passed_visual_grounding"] or grep["verification_mode"] != "vlm":
        failures.append(f"visual_grounding: {json.dumps(results['visual_grounding'])}")

    (verify_dir / "v083_5min_gate_summary.json").write_text(json.dumps({"results": results, "failures": failures}, indent=2), encoding="utf-8")
    if failures:
        raise GateFailure("; ".join(failures))
    return results


# ----------------------------------------------------------------------------------------------------------------------
# Stage: packet (telemetry + 16-frame storyboard)
# ----------------------------------------------------------------------------------------------------------------------
def _clip_windows(plan: Any) -> list[tuple[float, float]]:
    """`(start, end)` on the rendered timeline per clip, with the same xfade-overlap rule the audio/render stages use."""
    n = len(plan.clips)
    out: list[tuple[float, float]] = []
    cur = 0.0
    for i, c in enumerate(plan.clips):
        spd = max(0.5, min(2.0, float(c.speed or 1.0)))
        played = (c.out_sec - c.in_sec) / spd
        has_xf = i < n - 1 and c.transition_out.startswith("xfade_")
        d = max(0.2, played - (c.transition_dur_sec if has_xf else 0.0))
        out.append((cur, cur + d))
        cur += d
    return out


def stage_packet(plan: Any, render_out: Optional[Any]) -> dict[str, Path]:
    import cv2
    import numpy as np

    from vidx.m05_audio.storyteller_tts import _read_tts_meta, pre_synthesize_calm_narration

    verify_dir = PROJECT_DIR / "07_verify"
    verify_dir.mkdir(parents=True, exist_ok=True)
    windows = _clip_windows(plan)
    rows: list[dict[str, Any]] = []
    for i, clip in enumerate(plan.clips):
        start, end = windows[i]
        row: dict[str, Any] = {
            "segment_id": clip.segment_id, "start_sec": round(start, 3), "end_sec": round(end, 3), "dur_sec": round(end - start, 3),
            "scene_emotion": clip.scene_emotion, "music_cue": clip.music_cue, "color_grade_preset": clip.color_grade_preset,
            "visual_effect": clip.visual_effect, "vo_text": clip.voiceover_text, "vo_dur_sec": None, "f0_median_hz": None,
            "pitch_span_st": None, "wpm": None, "post_vo_breath_gap_sec": None,
        }
        if clip.voiceover_text:
            wav, dur, _eng = pre_synthesize_calm_narration(clip.voiceover_text, VO_CACHE_DIR, scene_emotion=clip.scene_emotion)  # cache hit
            meta = _read_tts_meta(wav) if wav is not None else {}
            span = max(1, int(clip.vo_span_clips or 1))
            span_dur = sum(w[1] - w[0] for w in windows[i : i + span])
            lead = 0.36 if i == 0 else 0.32
            if i > 0 and plan.clips[i - 1].transition_out == "breath_silence_cut":
                lead = 0.62
            row.update(
                vo_dur_sec=round(float(dur), 3), f0_median_hz=meta.get("f0_med_hz"), pitch_span_st=meta.get("span_st"), wpm=meta.get("wpm"),
                post_vo_breath_gap_sec=round(span_dur - lead - float(dur), 3),
                vo_engine=meta.get("engine"), vo_qlora_alpha=meta.get("qlora_alpha"), vo_ref_set=meta.get("ref_set"),
            )
        rows.append(row)
    tele_path = verify_dir / "v083_beat_pitch_story_telemetry.json"
    tele_path.write_text(json.dumps({"plan_id": plan.plan_id, "beats": rows}, indent=2), encoding="utf-8")
    _log(f"telemetry -> {tele_path} ({sum(1 for r in rows if r['vo_text'])} VO beats of {len(rows)})")

    # ---- 4x4 storyboard (16 x 640x360 = 2560x1440) -------------------------------------------------------------
    video = Path(render_out.video_path) if render_out is not None else PROJECT_DIR / "06_render" / f"{PLAN_ID}.mp4"
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise GateFailure(f"cannot open rendered video for the storyboard: {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    # Plan segment ids are `seg_NNN`; the storyboard is keyed by YAML beat ids, which compile 1:1 and in order into clips.
    from vidx.m04_director.v083_declarative_compiler import _load_spec

    beat_ids = [str(b.get("id")) for b in _load_spec(STORY_YAML)["beats"]]
    if len(beat_ids) != len(plan.clips):
        raise GateFailure(f"plan has {len(plan.clips)} clips but the story declares {len(beat_ids)} beats")
    idx_of = {bid: i for i, bid in enumerate(beat_ids)}
    cell_w, cell_h = 640, 360
    sheet = np.zeros((cell_h * 4, cell_w * 4, 3), dtype=np.uint8)
    for k, (label, seg, frac) in enumerate(PACKET_MOMENTS):
        if seg not in idx_of:
            raise GateFailure(f"storyboard moment {label!r}: beat {seg!r} not in the story spec")
        s, e = windows[idx_of[seg]]
        t = s + (e - s) * frac
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t * fps)))
        ok, frame = cap.read()
        if not ok or frame is None:
            raise GateFailure(f"could not decode frame at {t:.2f}s for {label!r}")
        cell = cv2.resize(frame, (cell_w, cell_h), interpolation=cv2.INTER_AREA)
        tag = f"{k + 1:02d} {label}  [{int(t // 60)}:{t % 60:05.2f}]"
        cv2.rectangle(cell, (0, cell_h - 26), (cell_w, cell_h), (0, 0, 0), -1)
        cv2.putText(cell, tag, (8, cell_h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
        r, c_ = divmod(k, 4)
        sheet[r * cell_h : (r + 1) * cell_h, c_ * cell_w : (c_ + 1) * cell_w] = cell
    cap.release()
    packet = verify_dir / "v083_16frame_judge_packet.jpg"
    cv2.imwrite(str(packet), sheet, [cv2.IMWRITE_JPEG_QUALITY, 95])
    copies = [packet]
    if PACKET_COPY_DIR.is_dir():
        dst = PACKET_COPY_DIR / packet.name
        shutil.copyfile(packet, dst)
        copies.append(dst)
    _log(f"16-frame packet -> {', '.join(map(str, copies))}")
    return {"telemetry": tele_path, "packet": packet}


# ----------------------------------------------------------------------------------------------------------------------
def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stages", default="all", help=f"comma list of {','.join(STAGES)} or 'all' (default)")
    args = ap.parse_args(argv)
    wanted = list(STAGES) if args.stages == "all" else [s.strip() for s in args.stages.split(",") if s.strip()]
    bad = [s for s in wanted if s not in STAGES]
    if bad:
        ap.error(f"unknown stage(s): {bad}")

    os.chdir(REPO_ROOT)  # the story YAML uses repo-relative roots
    plan: Any = None
    render_out: Any = None
    try:
        if "memory" in wanted:
            stage_memory()
        if "compile" in wanted:
            plan = stage_compile()
        if "audio" in wanted:
            plan = plan or _load_plan()
            stage_audio(plan)
        if "render" in wanted:
            plan = plan or _load_plan()
            render_out = stage_render(plan)
        if "gates" in wanted:
            plan = plan or _load_plan()
            stage_gates(plan, render_out or _load_render_output())
        if "packet" in wanted:
            plan = plan or _load_plan()
            if render_out is None and (PROJECT_DIR / "06_render" / f"{PLAN_ID}_render_output.json").exists():
                render_out = _load_render_output()
            stage_packet(plan, render_out)
    except GateFailure as exc:
        _log(f"FAIL-CLOSED: {exc}")
        return 2
    _log("done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
