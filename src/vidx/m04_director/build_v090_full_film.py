"""v0.9.0 full-length 6-chapter documentary builder: compile -> master audio -> chunked VideoToolbox render -> fail-closed gates -> packet.

Run from anywhere (the repo root is resolved from this file)::

    uv run python -m vidx.m04_director.build_v090_full_film --stages compile            # fast WPM estimate + plan-level judge
    uv run python -m vidx.m04_director.build_v090_full_film --stages compile,audio      # real Qwen3-TTS sizing (Ch.1-2 = cache hits)
    uv run python -m vidx.m04_director.build_v090_full_film --stages render,gates,packet

Stages (each one re-loads the plan JSON written by the previous stage, so they can be run independently):

* ``compile`` - `compile_declarative_story_plan` on ``configs/story_v090_full_6ch_film.yaml`` + a **preflight** (every source exists, is
  landscape/upright, decodes at both window edges, no clip > 9.8 s) + the plan-level `evaluate_edit_and_render_quality`
  (no rendered video) which must report ``passed_cinema_bar`` with zero pacing issues (>=3x same-asset-angle reuse, long holds, ...).
  ``--vo estimate|synth|auto``: ``estimate`` uses the WPM estimator (seconds, no GPU); ``synth`` pre-synthesises every line through
  Qwen3-TTS into ``05_audio/_vo_cache_v083`` (the 23 Ch.1-2 lines are instant cache hits); ``auto`` (default) means ``synth`` when
  any of audio/render/gates/packet is also requested, else ``estimate``.  An estimate-sized plan is refused by the ``audio`` stage.
* ``audio``   - `run_audio_pipeline` replaying that exact cache (``VIDX_TTS_CACHE_DIR``) -> ``-14 LUFS`` master + Whisper captions.
* ``render``  - `run_render_pipeline` (cut-aligned chunked ``h264_videotoolbox`` rendering) with the master audio.
* ``gates``   - m07 verify, m09 edit judge and m09 Qwen3-VL visual grounding on the *rendered* frames; fail-closed.
* ``packet``  - per-beat pitch/pace telemetry JSON + 4x4 (2560x1440) 16-frame storyboard (moments come from the YAML ``packet_moments``).

Frozen baselines (``plan_v083_*`` etc.) are never touched: every output carries the plan's own ``plan_vNNN_`` prefix.

``--story-yaml configs/story_v091_feelgood_6ch_film.yaml`` re-targets the whole runner at another story spec (the ``plan_id`` in the YAML
names every output, the ``v0NN`` in it tags the verify reports) - the v0.9.1 feel-good cut is built exactly this way.  The extra ``orient``
stage runs the visual orientation audit (see ``orientation_audit``) on every clip window and fails closed on any sideways / upside-down clip.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any, Optional

from vidx.m04_director.build_v083_demo import GateFailure, _clip_windows, _probe_duration

REPO_ROOT = Path(__file__).resolve().parents[3]
PROJECT_DIR = REPO_ROOT / "projects" / "full_bike_trip_film"
STORY_YAML = REPO_ROOT / "configs" / "story_v090_full_6ch_film.yaml"
PLAN_ID = "plan_v090_full_6ch_film_1_1x_16x9"
TAG = "v090"  # prefix of every report written to 07_verify (re-derived from the plan id by `configure_story`)
PACKET_FILE = "v090_16frame_judge_packet.jpg"
FULL_SHEET_FILE: Optional[str] = None  # when set (YAML `outputs.full_film_sheet`) the packet stage also writes a full-film contact sheet
VO_CACHE_DIR = PROJECT_DIR / "05_audio" / "_vo_cache_v083"  # shared with v0.8.3: all Ch.1-2 narration is an instant cache hit
PLAN_JSON = PROJECT_DIR / "04_plan" / f"{PLAN_ID}.json"
COMPILE_META_JSON = PROJECT_DIR / "04_plan" / f"{PLAN_ID}_compile_meta.json"
VERIFY_DIR = PROJECT_DIR / "07_verify"
PACKET_COPY_DIR = Path("/Users/vishnunarayanvenugopal/.gemini/antigravity/brain/f941d749-6962-4201-92f4-a667eb5ba12a")

MAX_CLIP_SEC = 9.8
JUDGE_MIN_SCORE = 4.70
MIN_FREE_GIB_FOR_RENDER = 10.0  # the master plan's hard SSD floor
STAGES = ("compile", "orient", "audio", "render", "gates", "packet")
VO_MODES = ("auto", "estimate", "synth")


def _log(msg: str) -> None:
    print(f"[build_v090] {msg}", flush=True)


def free_gib(path: Path = PROJECT_DIR) -> float:
    return shutil.disk_usage(path).free / 2**30


def _reviewed_upright_files() -> set[str]:
    """Source file names a human has looked at on the orientation contact sheet and confirmed upright (the Qwen3-VL probe is known to
    mis-vote on dark night scenes). Declared in the story YAML as `orientation_reviewed_upright: [file.mp4, ...]`; never applies to clips
    that carry container rotation or a heuristic (sky-position) verdict."""
    import yaml

    try:
        doc = yaml.safe_load(STORY_YAML.read_text(encoding="utf-8")) or {}
    except Exception:  # noqa: BLE001
        return set()
    return {str(x) for x in (doc.get("orientation_reviewed_upright") or [])}


def configure_story(story_yaml: Path) -> str:
    """Re-target every module-level path at `story_yaml` (plan id, verify-report tag and packet names come from the YAML)."""
    import re

    import yaml

    global STORY_YAML, PLAN_ID, PLAN_JSON, COMPILE_META_JSON, TAG, PACKET_FILE, FULL_SHEET_FILE, VO_CACHE_DIR
    story_yaml = Path(story_yaml)
    story_yaml = story_yaml if story_yaml.is_absolute() else REPO_ROOT / story_yaml
    if not story_yaml.exists():
        raise GateFailure(f"story YAML not found: {story_yaml}")
    doc = yaml.safe_load(story_yaml.read_text(encoding="utf-8")) or {}
    plan_id = str((doc.get("plan") or {}).get("plan_id") or "")
    if not plan_id:
        raise GateFailure(f"{story_yaml.name} declares no plan.plan_id")
    m = re.search(r"plan_(v\d+)", plan_id)
    out = doc.get("outputs") or {}
    STORY_YAML, PLAN_ID = story_yaml, plan_id
    TAG = str(out.get("tag") or (m.group(1) if m else "vnext"))
    PLAN_JSON = PROJECT_DIR / "04_plan" / f"{PLAN_ID}.json"
    COMPILE_META_JSON = PROJECT_DIR / "04_plan" / f"{PLAN_ID}_compile_meta.json"
    PACKET_FILE = str(out.get("packet_16_frame") or f"{TAG}_16frame_judge_packet.jpg")
    FULL_SHEET_FILE = str(out["full_film_sheet"]) if out.get("full_film_sheet") else None
    if out.get("vo_cache_dir"):  # v0.9.2: narration cache is per-engine (e.g. Chatterbox-Turbo), declared in the story YAML
        VO_CACHE_DIR = PROJECT_DIR / str(out["vo_cache_dir"])
    return PLAN_ID


def _load_plan() -> Any:
    from vidx.core.schemas import EditPlan

    if not PLAN_JSON.exists():
        raise GateFailure(f"plan JSON missing: {PLAN_JSON} (run the compile stage first)")
    return EditPlan.model_validate_json(PLAN_JSON.read_text(encoding="utf-8"))


def _save_plan(plan: Any) -> None:
    PLAN_JSON.parent.mkdir(parents=True, exist_ok=True)
    PLAN_JSON.write_text(plan.model_dump_json(indent=2), encoding="utf-8")


def _load_render_output() -> Any:
    from vidx.core.schemas import RenderOutput

    p = PROJECT_DIR / "06_render" / f"{PLAN_ID}_render_output.json"
    if not p.exists():
        raise GateFailure(f"render output missing: {p} (run the render stage first)")
    return RenderOutput.model_validate_json(p.read_text(encoding="utf-8"))


# ----------------------------------------------------------------------------------------------------------------------
# Preflight (pure plan/disk checks, no GPU)
# ----------------------------------------------------------------------------------------------------------------------
def preflight_plan(plan: Any, repo_root: Path = REPO_ROOT, *, decode_check: bool = True) -> dict[str, Any]:
    """Disk-truth audit of a compiled plan: missing files, non-landscape sources, undecodable edges, > 9.8 s holds."""
    import cv2

    from vidx.m04_director.v083_declarative_compiler import _is_upright_landscape

    missing: list[str] = []
    not_upright: list[str] = []
    undecodable: list[str] = []
    long_holds: list[str] = []
    seen: dict[str, bool] = {}
    for c in plan.clips:
        p = Path(c.source_path)
        p = p if p.is_absolute() else repo_root / p
        spd = max(0.5, min(2.0, float(c.speed or 1.0)))
        if (c.out_sec - c.in_sec) / spd > MAX_CLIP_SEC + 1e-6:
            long_holds.append(f"{c.segment_id}:{(c.out_sec - c.in_sec) / spd:.2f}s")
        if not p.exists():
            missing.append(f"{c.segment_id}:{p}")
            continue
        key = str(p)
        if key not in seen:
            seen[key] = _is_upright_landscape(p)
        if not seen[key]:
            not_upright.append(f"{c.segment_id}:{p.name}")
        if decode_check:
            cap = cv2.VideoCapture(str(p))
            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            for t in (c.in_sec + 0.05, max(c.in_sec + 0.05, c.out_sec - 0.12)):
                cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(t * fps)))
                ok, frm = cap.read()
                if not ok or frm is None or frm.size == 0:
                    undecodable.append(f"{c.segment_id}:{p.name}@{t:.2f}s")
                    break
            cap.release()
    return {
        "clips": len(plan.clips), "unique_sources": len(seen), "missing_files": missing, "not_upright_or_landscape": not_upright,
        "undecodable_edges": undecodable, "holds_over_9_8s": long_holds,
        "passed": not (missing or not_upright or undecodable or long_holds),
    }


def poondi_jeep_dance_clips(plan: Any) -> list[dict[str, Any]]:
    """Clips of the plan that come from the Phase-2A `01_flat_streams_v2` Poondi crawl (Jeep dance / Christmas / horse meadow)."""
    out = []
    for c in plan.clips:
        if "01_flat_streams_v2" in c.source_path:
            out.append({"segment_id": c.segment_id, "file": Path(c.source_path).name, "in_sec": c.in_sec, "out_sec": c.out_sec, "whats": c.whats_happening})
    return out


# ----------------------------------------------------------------------------------------------------------------------
# Disclosed AI-plate cutaways (gaur flash, waterfall walk): the raw plates carry no "imagined" disclosure, so the film
# only ever uses the badged `mem_v090_*` copies produced here.
# ----------------------------------------------------------------------------------------------------------------------
DISCLOSED_CUTAWAYS: dict[str, dict[str, str]] = {
    "mem_v090_01_black_gaur_flash.mp4": {
        "src": "mem_04_black_indian_gaur_roadside.mp4",
        "label": "IMAGINED FLASH · MEMORY RECONSTRUCTION",
        "sublabel": "NOT FOOTAGE · BLACK GAUR AT THE ROADSIDE, AS REMEMBERED",
    },
    "mem_v090_02_waterfall_walk.mp4": {
        "src": "mem_05_poondi_morning_waterfall_walk.mp4",
        "label": "IMAGINED FLASH · MEMORY RECONSTRUCTION",
        "sublabel": "NOT FOOTAGE · THE UNRECORDED POONDI WATERFALL WALK",
    },
}


def _badge_png(path: Path, label: str, sublabel: str, width: int = 1920, height: int = 1080) -> Path:
    from PIL import Image, ImageDraw

    from vidx.m06_render.vfx import _load_bold_title_font, _load_clean_ui_font, _sanitize_vfx_text

    ov = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    big, small = _load_bold_title_font(30, condensed=True), _load_clean_ui_font(19)
    d.rectangle([0, 0, width, 74], fill=(8, 10, 16, 190))
    d.rectangle([0, 72, width, 74], fill=(255, 206, 88, 220))
    d.text((36, 20), _sanitize_vfx_text(label).upper(), font=big, fill=(255, 226, 150, 250))
    sub = _sanitize_vfx_text(sublabel).upper()
    d.text((width - 36 - d.textlength(sub, font=small), 28), sub, font=small, fill=(235, 150, 140, 245))
    ov.save(path)
    return path


def ensure_disclosed_cutaways(project_dir: Path = PROJECT_DIR, *, force: bool = False) -> dict[str, Path]:
    """Idempotently render the badged copies of the AI plates (`01_memory_cinema/mem_v090_*.mp4`)."""
    import subprocess
    import tempfile

    mem = project_dir / "01_memory_cinema"
    out: dict[str, Path] = {}
    for name, spec in DISCLOSED_CUTAWAYS.items():
        dst, src = mem / name, mem / spec["src"]
        out[name] = dst
        if dst.exists() and not force:
            continue
        if not src.exists():
            raise GateFailure(f"AI plate missing: {src}")
        with tempfile.TemporaryDirectory(prefix="vidx_badge_") as tmp:
            png = _badge_png(Path(tmp) / "badge.png", spec["label"], spec["sublabel"])
            subprocess.run(
                ["ffmpeg", "-y", "-i", str(src), "-i", str(png), "-filter_complex", "[0:v][1:v]overlay=0:0,format=yuv420p[v]",
                 "-map", "[v]", "-map", "0:a:0?", "-r", "30", "-c:v", "libx264", "-crf", "17", "-preset", "veryfast", "-c:a", "aac", "-b:a", "128k", str(dst)],
                check=True, capture_output=True,
            )
        _log(f"disclosed cutaway -> {dst.name} ({_probe_duration(dst):.2f}s)")
    return out


def make_cached_or_estimated_vo_fn(cache_dir: Path, wpm: float = 140.0) -> Any:
    """Fast sizing without a GPU: the *measured* length of an already-synthesised line (cache hit), else the WPM estimate."""
    from vidx.m04_director.v083_declarative_compiler import estimate_vo_duration_sec
    from vidx.m05_audio.storyteller_tts import pre_synthesize_calm_narration

    stats = {"cache_hits": 0, "estimated": 0}

    def _fn(text: str, scene_emotion: Optional[str] = None) -> float:
        wav, dur, _eng = pre_synthesize_calm_narration(text, cache_dir, scene_emotion=scene_emotion, cache_only=True)
        if wav is not None and dur > 0.2:
            stats["cache_hits"] += 1
            return float(dur)
        stats["estimated"] += 1
        return estimate_vo_duration_sec(text, wpm)

    _fn.stats = stats  # type: ignore[attr-defined]
    return _fn


# ----------------------------------------------------------------------------------------------------------------------
# Stage: compile
# ----------------------------------------------------------------------------------------------------------------------
def stage_compile(vo_mode: str) -> Any:
    from vidx.core.schemas import FlatManifest
    from vidx.m04_director.v083_declarative_compiler import compile_declarative_story_plan_with_report, make_pre_synthesize_vo_fn
    from vidx.m09_judge.edit_judge import evaluate_edit_and_render_quality

    ensure_disclosed_cutaways()
    synth = vo_mode == "synth"
    if synth:
        VO_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        fn = make_pre_synthesize_vo_fn(VO_CACHE_DIR)
    else:
        fn = make_cached_or_estimated_vo_fn(VO_CACHE_DIR)
    plan, report = compile_declarative_story_plan_with_report(STORY_YAML, PROJECT_DIR, pre_synthesize_vo_fn=fn, repo_root=REPO_ROOT)
    if synth:
        from vidx.m05_audio.storyteller_tts import release_storyteller_tts_cache

        release_storyteller_tts_cache()
    _save_plan(plan)

    pre = preflight_plan(plan)
    flat = FlatManifest.model_validate_json((PROJECT_DIR / "01_flat_streams" / "flat_manifest.json").read_text(encoding="utf-8"))
    VERIFY_DIR.mkdir(parents=True, exist_ok=True)
    jrep = evaluate_edit_and_render_quality(plan, flat, rendered_mp4=None, out_json_path=VERIFY_DIR / f"{TAG}_plan_level_judge_report.json")
    pacing = jrep["issues"]["pacing"]
    reuse3 = [i for i in pacing if i["issue"] == "excessive_same_angle_reuse"]
    summary = {
        "plan_id": plan.plan_id, "vo_mode": vo_mode,
        "vo_duration_source": "synthesized" if synth else f"cache_hits={fn.stats['cache_hits']} + wpm_estimates={fn.stats['estimated']}",  # type: ignore[attr-defined]
        "beats": len(plan.clips),
        "est_runtime_sec": report.est_runtime_sec, "est_runtime": f"{int(report.est_runtime_sec // 60)}m{report.est_runtime_sec % 60:04.1f}s",
        "vo_beats": sum(1 for c in plan.clips if c.voiceover_text), "captions": len(plan.captions),
        "preflight": {k: (v if not isinstance(v, list) else len(v)) for k, v in pre.items()},
        "judge": {
            "passed_cinema_bar": jrep["passed_cinema_bar"], "overall": jrep["overall_judge_score_out_of_5"], "rubric": jrep["rubric_scores"],
            "pacing_issues": len(pacing), "same_angle_reuse_ge3": len(reuse3), "continuity_issues": len(jrep["issues"]["continuity"]),
            "vfx_issues": len(jrep["issues"]["vfx_and_captions"]), "vfx_modes": jrep["vfx_modes_active"],
            "unresolved_stream_lookups": len(jrep["unresolved_stream_lookups"]),
        },
        "compile_warnings": len(report.warnings), "poondi_v2_clips": poondi_jeep_dance_clips(plan), "free_gib": round(free_gib(), 2),
    }
    COMPILE_META_JSON.write_text(json.dumps({"vo_mode": vo_mode, "summary": summary}, indent=2), encoding="utf-8")
    _log(f"compiled {len(plan.clips)} beats, est. {summary['est_runtime']} ({summary['vo_duration_source']}) -> {PLAN_JSON}")
    _log("PREFLIGHT " + json.dumps(summary["preflight"]))
    _log("PLAN-LEVEL JUDGE " + json.dumps(summary["judge"]))
    for w in report.warnings[:12]:
        _log(f"warning: {w}")
    fails: list[str] = []
    if not pre["passed"]:
        fails.append("preflight: " + json.dumps({k: v for k, v in pre.items() if isinstance(v, list) and v}))
    if not jrep["passed_cinema_bar"]:
        fails.append(f"plan-level judge: passed_cinema_bar=False pacing={pacing[:6]} vfx={jrep['issues']['vfx_and_captions'][:4]}")
    if fails:
        raise GateFailure("; ".join(fails))
    return plan


# ----------------------------------------------------------------------------------------------------------------------
# Stage: orient (v0.9.1) - zero sideways / upside-down clips
# ----------------------------------------------------------------------------------------------------------------------
def stage_orient(plan: Any, *, use_vlm: bool = True) -> dict[str, Any]:
    """Orientation audit over 100% of the plan's clip windows: ffprobe metadata (width/height/rotation side-data/`tags.rotate`),
    pixel heuristics (sky side, horizon tilt) and the local Qwen3-VL "which edge is up?" probe. Fails closed on any clip that is
    portrait, carries container rotation, or whose pixels are turned a quarter-turn without a matching `rotate_deg`."""
    from vidx.m04_director.orientation_audit import audit_plan_orientation, contact_sheet

    rep = audit_plan_orientation(plan, REPO_ROOT, samples=3, use_vlm=use_vlm)
    reviewed = _reviewed_upright_files()
    waived = [q for q in rep["quarter_turn_suspects"] if q["file"] in reviewed and q.get("via") == "vlm"]
    if waived:
        rep["quarter_turn_suspects"] = [q for q in rep["quarter_turn_suspects"] if q not in waived]
        rep["human_reviewed_upright"] = [{"segment_id": q["segment_id"], "file": q["file"], "vlm_votes": q.get("vlm_votes")} for q in waived]
        rep["passed"] = not (rep["metadata_failures"] or rep["quarter_turn_suspects"])
    VERIFY_DIR.mkdir(parents=True, exist_ok=True)
    (VERIFY_DIR / f"{TAG}_orientation_audit_sources.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    by_id = {c.segment_id: c for c in plan.clips}
    sus = rep["quarter_turn_suspects"] + [t for t in rep["tilt_suspects"] if t["segment_id"] not in {q["segment_id"] for q in rep["quarter_turn_suspects"]}]
    items = []
    for r in sus:
        c = by_id[r["segment_id"]]
        pth = Path(c.source_path)
        items.append((f"{r['segment_id']} {r['file'][:30]} fix={r.get('fix_rotate_deg', 0)} tilt={r['tilt_deg']}", pth if pth.is_absolute() else REPO_ROOT / pth, (c.in_sec + c.out_sec) / 2))
    sheet = contact_sheet(items, VERIFY_DIR / f"{TAG}_orientation_suspects.jpg")
    _log(
        f"ORIENTATION clips={rep['clips']} sources={rep['unique_sources']} metadata_failures={len(rep['metadata_failures'])} "
        f"quarter_turn_suspects={len(rep['quarter_turn_suspects'])} vlm_uncertain={len(rep['vlm_uncertain'])} tilt_suspects(>=12deg)={len(rep['tilt_suspects'])} vlm={rep['vlm_used']}"
        + (f" sheet={sheet}" if sheet else "")
    )
    for q in rep["quarter_turn_suspects"]:
        _log(f"  SIDEWAYS? {q['segment_id']} {q['file']} fix_rotate_deg={q['fix_rotate_deg']} applied={q['already_applied_deg']} via={q['via']} vlm={q.get('vlm_status')}{q.get('vlm_votes')}")
    if not rep["passed"]:
        raise GateFailure(
            f"orientation: {len(rep['metadata_failures'])} metadata failures, {len(rep['quarter_turn_suspects'])} sideways/upside-down clips "
            f"({[q['segment_id'] for q in rep['quarter_turn_suspects']][:12]}) - see {VERIFY_DIR / (TAG + '_orientation_audit_sources.json')}"
        )
    return rep


# ----------------------------------------------------------------------------------------------------------------------
# Stage: audio
# ----------------------------------------------------------------------------------------------------------------------
def stage_audio(plan: Any) -> Any:
    from vidx.m05_audio.audio import run_audio_pipeline

    meta = json.loads(COMPILE_META_JSON.read_text(encoding="utf-8")) if COMPILE_META_JSON.exists() else {}
    if meta.get("vo_mode") != "synth":
        raise GateFailure("plan was sized with the WPM estimator; recompile with `--stages compile --vo synth` (real Qwen3-TTS durations) before the audio stage")
    os.environ["VIDX_TTS_CACHE_DIR"] = str(VO_CACHE_DIR)  # replay the compile-time synthesis, never duplicate it
    rep = run_audio_pipeline(plan, PROJECT_DIR)
    _save_plan(plan)  # captions are now Whisper word-aligned; the render must use exactly these
    (PROJECT_DIR / "05_audio" / f"{PLAN_ID}_audio_report.json").write_text(rep.model_dump_json(indent=2), encoding="utf-8")
    _log(f"master audio {rep.master_audio_path}: {rep.integrated_lufs} LUFS, {rep.true_peak_dbtp} dBTP, {rep.duration_sec}s, engine={rep.tts_engine}")
    return rep


# ----------------------------------------------------------------------------------------------------------------------
# Stage: render (cut-aligned chunked VideoToolbox, see m06_render.render.run_render_pipeline)
# ----------------------------------------------------------------------------------------------------------------------
def stage_render(plan: Any) -> Any:
    from vidx.m06_render.render import run_render_pipeline

    master = PROJECT_DIR / "05_audio" / f"{PLAN_ID}_master.wav"
    if not master.exists():
        raise GateFailure(f"master audio missing: {master} (run the audio stage first)")
    if free_gib() < MIN_FREE_GIB_FOR_RENDER:
        raise GateFailure(f"only {free_gib():.1f} GiB free; the render needs >= {MIN_FREE_GIB_FOR_RENDER:.0f} GiB headroom")
    out = run_render_pipeline(plan, PROJECT_DIR, master_audio_path=master)
    (PROJECT_DIR / "06_render" / f"{PLAN_ID}_render_output.json").write_text(out.model_dump_json(indent=2), encoding="utf-8")
    _log(f"rendered {out.video_path}: {out.duration_sec}s {out.width}x{out.height} in {out.wall_sec:.0f}s")
    return out


# ----------------------------------------------------------------------------------------------------------------------
# Stage: gates
# ----------------------------------------------------------------------------------------------------------------------
def stage_gates(plan: Any, render_out: Any) -> dict[str, Any]:
    from vidx.core.schemas import FlatManifest
    from vidx.m07_verify.verify import run_verify_pipeline
    from vidx.m09_judge.edit_judge import evaluate_edit_and_render_quality
    from vidx.m09_judge.visual_grounding import audit_and_ground_edit_plan_visuals

    VERIFY_DIR.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = {}
    failures: list[str] = []

    vrep = run_verify_pipeline(plan, render_out, PROJECT_DIR)
    (VERIFY_DIR / f"{TAG}_full_film_verify_report.json").write_text(vrep.model_dump_json(indent=2), encoding="utf-8")
    results["verify"] = {
        "passed": vrep.passed, "defects": vrep.defects, "duration_delta_sec": vrep.duration_delta_sec,
        "black_frame_events": vrep.black_frame_events, "silence_events": vrep.silence_events,
        "integrated_lufs": vrep.integrated_lufs, "true_peak_dbtp": vrep.true_peak_dbtp,
    }
    _log(f"GATE 1 verify: {json.dumps(results['verify'])}")
    if not vrep.passed or vrep.defects:
        failures.append(f"verify: passed={vrep.passed} defects={vrep.defects}")

    flat = FlatManifest.model_validate_json((PROJECT_DIR / "01_flat_streams" / "flat_manifest.json").read_text(encoding="utf-8"))
    jrep = evaluate_edit_and_render_quality(
        plan, flat, rendered_mp4=Path(render_out.video_path), out_json_path=VERIFY_DIR / f"{TAG}_full_film_judge_report.json"
    )
    results["judge"] = {
        "passed_cinema_bar": jrep["passed_cinema_bar"], "overall": jrep["overall_judge_score_out_of_5"],
        "rubric_scores": jrep["rubric_scores"], "vfx_modes_active": jrep["vfx_modes_active"],
    }
    _log(f"GATE 2 judge: {json.dumps(results['judge'])}")
    if not jrep["passed_cinema_bar"] or jrep["overall_judge_score_out_of_5"] < JUDGE_MIN_SCORE:
        failures.append(f"judge: bar={jrep['passed_cinema_bar']} score={jrep['overall_judge_score_out_of_5']} (need >= {JUDGE_MIN_SCORE})")

    grep = audit_and_ground_edit_plan_visuals(
        plan, use_vlm=True, auto_fix_sibling_angles=False, rendered_mp4=Path(render_out.video_path),
        out_json_path=VERIFY_DIR / f"{TAG}_full_film_visual_grounding.json",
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

    # GATE 4 (v0.9.1): orientation of the RENDERED frames - heuristics on 3 frames per beat + the VLM up-probe on the middle frame.
    from vidx.m04_director.orientation_audit import audit_window, vlm_upright_rotations, _read_frame

    import cv2

    rendered = Path(render_out.video_path)
    wins = _clip_windows(plan)
    cap = cv2.VideoCapture(str(rendered))
    mids: list[Any] = []
    for (a, b) in wins:
        mids.append(_read_frame(cap, (a + b) / 2.0))
    cap.release()
    ok_idx = [i for i, f in enumerate(mids) if f is not None]
    verdicts = vlm_upright_rotations([mids[i] for i in ok_idx])
    bad_orient: list[dict[str, Any]] = []
    reviewed_ok = _reviewed_upright_files()
    vfx_skipped: list[str] = []
    uncertain: list[str] = []
    for i, (vfix, vstatus, votes) in zip(ok_idx, verdicts):
        a, b = wins[i]
        h = audit_window(rendered, a, b, samples=3)
        fix = h["quarter_fix"] or vfix
        if vstatus == "uncertain":
            uncertain.append(plan.clips[i].segment_id)
        if fix and not h["quarter_fix"] and Path(plan.clips[i].source_path).name in reviewed_ok:
            continue  # VLM-only verdict on a dark clip a human confirmed upright on the contact sheet
        if fix and not h["quarter_fix"] and getattr(plan.clips[i], "visual_effect", None):
            # the VLM up-probe cannot read frames dominated by a map / title / HUD card (it votes "90" on upright cards); the pixel
            # heuristics above plus the source-level orient stage still guard these beats.
            vfx_skipped.append(plan.clips[i].segment_id)
            continue
        if fix:
            bad_orient.append({"segment_id": plan.clips[i].segment_id, "file": Path(plan.clips[i].source_path).name, "vlm": vstatus, "vlm_votes": votes, "heuristic_fix": h["quarter_fix"], "t": round((a + b) / 2, 2)})
    # Second opinion on every VLM-only verdict: probe two other frames of the same beat. A genuinely sideways clip stays sideways in
    # all of them; the 4B model's night-scene mis-votes do not repeat on different frames.
    cap2 = cv2.VideoCapture(str(rendered))
    confirmed_orient: list[dict[str, Any]] = []
    refuted: list[str] = []
    seg_to_idx = {c.segment_id: k for k, c in enumerate(plan.clips)}
    for rec in bad_orient:
        if rec.get("heuristic_fix"):
            confirmed_orient.append(rec)
            continue
        a, b = wins[seg_to_idx[rec["segment_id"]]]
        extra = [f for f in (_read_frame(cap2, a + (b - a) * q) for q in (0.2, 0.8)) if f is not None]
        again = vlm_upright_rotations(extra) if extra else []
        if again and all(st == "confirmed" and fx for fx, st, _v in again):
            rec["second_opinion"] = [fx for fx, _st, _v in again]
            confirmed_orient.append(rec)
        else:
            refuted.append(rec["segment_id"])
    cap2.release()
    bad_orient = confirmed_orient
    portrait = (render_out.width or 0) < (render_out.height or 0)
    results["orientation"] = {"beats_checked": len(ok_idx), "unreadable": len(mids) - len(ok_idx), "sideways_or_upside_down": bad_orient, "vlm_uncertain_for_human_review": uncertain, "vlm_skipped_on_vfx_cards": vfx_skipped, "vlm_refuted_by_second_opinion": refuted, "portrait_output": portrait}
    _log(f"GATE 4 rendered orientation: {json.dumps({k: (v if not isinstance(v, list) else len(v)) for k, v in results['orientation'].items()})}")
    if bad_orient or portrait:
        failures.append(f"orientation(rendered): {bad_orient[:8]} portrait_output={portrait}")

    (VERIFY_DIR / f"{TAG}_full_film_gate_summary.json").write_text(json.dumps({"results": results, "failures": failures}, indent=2), encoding="utf-8")
    if failures:
        raise GateFailure("; ".join(failures))
    return results


# ----------------------------------------------------------------------------------------------------------------------
# Stage: packet (telemetry + 16-frame storyboard)
# ----------------------------------------------------------------------------------------------------------------------
def stage_packet(plan: Any, render_out: Optional[Any]) -> dict[str, Path]:
    import cv2
    import numpy as np

    from vidx.m04_director.v083_declarative_compiler import _load_spec
    from vidx.m05_audio.storyteller_tts import _read_tts_meta, pre_synthesize_calm_narration

    VERIFY_DIR.mkdir(parents=True, exist_ok=True)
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
    tele_path = VERIFY_DIR / f"{TAG}_beat_pitch_story_telemetry.json"
    tele_path.write_text(json.dumps({"plan_id": plan.plan_id, "beats": rows}, indent=2), encoding="utf-8")
    _log(f"telemetry -> {tele_path} ({sum(1 for r in rows if r['vo_text'])} VO beats of {len(rows)})")

    video = Path(render_out.video_path) if render_out is not None else PROJECT_DIR / "06_render" / f"{PLAN_ID}.mp4"
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise GateFailure(f"cannot open rendered video for the storyboard: {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    spec = _load_spec(STORY_YAML)
    beat_ids = [str(b.get("id")) for b in spec["beats"]]
    if len(beat_ids) != len(plan.clips):
        raise GateFailure(f"plan has {len(plan.clips)} clips but the story declares {len(beat_ids)} beats")
    idx_of = {bid: i for i, bid in enumerate(beat_ids)}
    moments = [(str(m[0]), str(m[1]), float(m[2])) for m in (spec.get("packet_moments") or [])]
    if len(moments) != 16:
        raise GateFailure(f"the story YAML must declare exactly 16 `packet_moments` (found {len(moments)})")
    cell_w, cell_h = 640, 360
    sheet = np.zeros((cell_h * 4, cell_w * 4, 3), dtype=np.uint8)
    for k, (label, seg, frac) in enumerate(moments):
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
    packet = VERIFY_DIR / PACKET_FILE
    cv2.imwrite(str(packet), sheet, [cv2.IMWRITE_JPEG_QUALITY, 95])
    if PACKET_COPY_DIR.is_dir():
        shutil.copyfile(packet, PACKET_COPY_DIR / packet.name)
    _log(f"16-frame packet -> {packet}")
    out: dict[str, Path] = {"telemetry": tele_path, "packet": packet}
    if FULL_SHEET_FILE:  # full-film storyboard: one labelled tile per beat (also the human orientation check of the final render)
        cols, cw2, ch2 = 12, 320, 180
        rows_n = (len(plan.clips) + cols - 1) // cols
        big = np.zeros((ch2 * rows_n, cw2 * cols, 3), dtype=np.uint8)
        cap2 = cv2.VideoCapture(str(video))
        for i in range(len(plan.clips)):
            s_t, e_t = windows[i]
            cap2.set(cv2.CAP_PROP_POS_FRAMES, int(round((s_t + (e_t - s_t) * 0.5) * fps)))
            ok2, fr2 = cap2.read()
            if not ok2 or fr2 is None:
                continue
            tile = cv2.resize(fr2, (cw2, ch2), interpolation=cv2.INTER_AREA)
            cv2.rectangle(tile, (0, ch2 - 17), (cw2, ch2), (0, 0, 0), -1)
            cv2.putText(tile, f"{i + 1:03d} {beat_ids[i][:26]}", (4, ch2 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
            r2, c2 = divmod(i, cols)
            big[r2 * ch2 : (r2 + 1) * ch2, c2 * cw2 : (c2 + 1) * cw2] = tile
        cap2.release()
        full = VERIFY_DIR / FULL_SHEET_FILE
        cv2.imwrite(str(full), big, [cv2.IMWRITE_JPEG_QUALITY, 92])
        if PACKET_COPY_DIR.is_dir():
            shutil.copyfile(full, PACKET_COPY_DIR / full.name)
        _log(f"full-film storyboard ({len(plan.clips)} beats) -> {full}" + (f" and {PACKET_COPY_DIR / full.name}" if PACKET_COPY_DIR.is_dir() else ""))
        out["full_film_sheet"] = full
    return out


# ----------------------------------------------------------------------------------------------------------------------
def parse_stages(spec: str) -> list[str]:
    wanted = list(STAGES) if spec == "all" else [s.strip() for s in spec.split(",") if s.strip()]
    bad = [s for s in wanted if s not in STAGES]
    if bad:
        raise ValueError(f"unknown stage(s): {bad}")
    return wanted


def resolve_vo_mode(vo: str, wanted: list[str]) -> str:
    if vo != "auto":
        return vo
    return "synth" if any(s in wanted for s in ("audio", "render", "gates", "packet")) else "estimate"


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stages", default="all", help=f"comma list of {','.join(STAGES)} or 'all' (default)")
    ap.add_argument("--vo", default="auto", choices=VO_MODES, help="narration sizing for the compile stage (default: auto)")
    ap.add_argument("--story-yaml", default=None, help="story spec to build (default: configs/story_v090_full_6ch_film.yaml); e.g. configs/story_v091_feelgood_6ch_film.yaml")
    ap.add_argument("--no-vlm", action="store_true", help="orient stage: heuristics only (skip the Qwen3-VL up-probe)")
    args = ap.parse_args(argv)
    try:
        wanted = parse_stages(args.stages)
    except ValueError as exc:
        ap.error(str(exc))
    vo_mode = resolve_vo_mode(args.vo, wanted)

    os.chdir(REPO_ROOT)  # the story YAML uses repo-relative roots
    plan: Any = None
    render_out: Any = None
    try:
        if args.story_yaml:
            _log(f"story spec: {configure_story(Path(args.story_yaml))} ({STORY_YAML.name})")
        if "compile" in wanted:
            plan = stage_compile(vo_mode)
        if "orient" in wanted:
            plan = plan or _load_plan()
            stage_orient(plan, use_vlm=not args.no_vlm)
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
