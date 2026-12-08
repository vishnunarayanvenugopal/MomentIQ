"""Module 07: Post-Render Visual/Audio QA, Cut Verification Contact Sheet & End-to-End Evaluation Report."""

from __future__ import annotations

import json
import re
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from vidx.core.cost_ledger import log_cost
from vidx.core.schemas import EditPlan, RenderOutput, VerificationReport
from vidx.m01_ingest.ingest import probe_media
from vidx.m05_audio.audio import measure_loudness


def _expected_plan_duration(plan: EditPlan) -> float:
    total = 0.0
    for i, c in enumerate(plan.clips):
        spd = max(0.5, min(2.0, float(c.speed or 1.0)))
        total += max(0.0, (c.out_sec - c.in_sec) / spd)
        if i < len(plan.clips) - 1 and c.transition_out.startswith("xfade_"):
            total -= c.transition_dur_sec
    return round(total, 3)


def _run_blackdetect(video_path: Path) -> int:
    # Use pic_th=0.998:pix_th=0.04 so genuine pitch-dark night-sky / starry-valley scenes aren't false-flagged as dead frames
    cmd = ["ffmpeg", "-i", str(video_path), "-vf", "blackdetect=d=0.20:pic_th=0.998:pix_th=0.04", "-an", "-f", "null", "-"]
    res = subprocess.run(cmd, capture_output=True, text=True)
    return len(re.findall(r"black_start:", res.stderr))


def _run_silencedetect(video_path: Path) -> int:
    cmd = ["ffmpeg", "-i", str(video_path), "-af", "silencedetect=n=-55dB:d=1.0", "-vn", "-f", "null", "-"]
    res = subprocess.run(cmd, capture_output=True, text=True)
    return len(re.findall(r"silence_start:", res.stderr))


def _build_cut_verify_sheet(video_path: Path, plan: EditPlan, out_path: Path) -> Path:
    """Extract [pre-cut | at-cut | post-cut] triplets for every edit point into ONE debug JPEG."""
    cap = cv2.VideoCapture(str(video_path))
    cut_times: list[float] = []
    cum = 0.0
    for i, c in enumerate(plan.clips[:-1]):
        spd = max(0.5, min(2.0, float(c.speed or 1.0)))
        cum += ((c.out_sec - c.in_sec) / spd) - (c.transition_dur_sec if c.transition_out.startswith("xfade_") else 0.0)
        cut_times.append(round(cum, 3))

    if not cut_times:
        cut_times = [0.5]

    is_vertical = plan.height > plan.width
    tile_w, tile_h = (180, 320) if is_vertical else (280, 160)
    pad, header_h = 8, 24
    canvas = Image.new("RGB", (3 * (tile_w + pad) + pad, len(cut_times) * (tile_h + header_h + pad) + pad), (18, 20, 24))
    draw = ImageDraw.Draw(canvas)

    offsets = [(-0.25, "PRE-CUT"), (0.0, "AT-CUT"), (0.25, "POST-CUT")]
    for r, ct in enumerate(cut_times):
        y0 = pad + r * (tile_h + header_h + pad)
        for c_idx, (dt, label) in enumerate(offsets):
            x0 = pad + c_idx * (tile_w + pad)
            t_sample = max(0.0, ct + dt)
            cap.set(cv2.CAP_PROP_POS_MSEC, t_sample * 1000.0)
            ok, fr = cap.read()
            if not ok or fr is None:
                fr = np.zeros((tile_h, tile_w, 3), dtype=np.uint8)
            rgb = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
            canvas.paste(Image.fromarray(rgb).resize((tile_w, tile_h)), (x0, y0 + header_h))
            draw.rectangle([x0, y0 + header_h, x0 + tile_w - 1, y0 + header_h + tile_h - 1], outline=(70, 160, 255), width=2)
            draw.text((x0 + 4, y0 + 5), f"Cut #{r+1} {label} @ {t_sample:.2f}s", fill=(180, 220, 255))

    cap.release()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(str(out_path), quality=88)
    return out_path


def _build_timeline_ascii(plan: EditPlan, out_path: Path) -> Path:
    lines = [f"Timeline ASCII — {plan.title} ({plan.format_preset}, {plan.width}x{plan.height})", ""]
    t = 0.0
    for c in plan.clips:
        dur = c.out_sec - c.in_sec
        bar = "#" * max(4, int(round(dur * 4)))
        lines.append(
            f"[{t:05.2f}s -> {t+dur:05.2f}s] {c.segment_id} | {c.shot_id} | {c.view_role:15s} | {bar} ({dur:.1f}s) -> {c.transition_out}"
        )
        t += dur - (c.transition_dur_sec if c.transition_out.startswith("xfade_") else 0.0)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def run_verify_pipeline(
    plan: EditPlan,
    render_out: RenderOutput,
    project_dir: Path,
) -> VerificationReport:
    """Run automated post-render QA and emit cut_verify_sheet.jpg + render_metrics.json."""
    t0 = time.perf_counter()
    verify_dir = project_dir / "07_verify"
    verify_dir.mkdir(parents=True, exist_ok=True)

    vpath = Path(render_out.video_path)
    expected_dur = _expected_plan_duration(plan)
    info = probe_media(vpath)
    actual_dur = round(float(info.get("format", {}).get("duration", 0.0) or 0.0), 3)
    delta = round(abs(actual_dur - expected_dur), 3)

    black_events = _run_blackdetect(vpath)
    silence_events = _run_silencedetect(vpath)
    loud = measure_loudness(vpath, target_lufs=plan.target_lufs)
    lufs = round(loud["input_i"], 2)
    peak = round(loud["input_tp"], 2)

    sheet_path = _build_cut_verify_sheet(vpath, plan, verify_dir / f"{plan.plan_id}_cut_verify_sheet.jpg")
    ascii_path = _build_timeline_ascii(plan, verify_dir / f"{plan.plan_id}_timeline_ascii.txt")

    defects: list[str] = []
    if delta > 0.6:
        defects.append(f"Duration drift {delta:.2f}s (expected {expected_dur}s, got {actual_dur}s)")
    if black_events > 0:
        defects.append(f"Detected {black_events} black frame event(s)")
    if lufs > -60.0 and abs(lufs - plan.target_lufs) > 1.5:
        defects.append(f"Loudness {lufs} LUFS outside target {plan.target_lufs} +/- 1.5 LUFS")
    if peak > -1.0:
        defects.append(f"True peak {peak} dBTP exceeds -1.0 dBTP ceiling")

    report = VerificationReport(
        plan_id=plan.plan_id,
        video_path=str(vpath.resolve()),
        cut_verify_sheet_path=str(sheet_path.resolve()),
        timeline_ascii_path=str(ascii_path.resolve()),
        expected_duration_sec=expected_dur,
        actual_duration_sec=actual_dur,
        duration_delta_sec=delta,
        black_frame_events=black_events,
        silence_events=silence_events,
        integrated_lufs=lufs,
        true_peak_dbtp=peak,
        passed=len(defects) == 0,
        defects=defects,
    )
    (verify_dir / f"{plan.plan_id}_verify_report.json").write_text(report.model_dump_json(indent=2), encoding="utf-8")

    log_cost(
        project_dir / "cost_ledger.jsonl",
        stage="m07_verify",
        provider="local_ffmpeg_qa",
        operation=f"verify_{plan.plan_id}",
        wall_sec=time.perf_counter() - t0,
        metadata={"passed": report.passed, "defects": len(defects)},
    )
    return report


def write_end_to_end_evaluation_report(
    project_dir: Path,
    reports: list[VerificationReport],
) -> Path:
    """Aggregate cost_ledger.jsonl + all phase verification reports into final_ai_evaluation.md."""
    ledger_path = project_dir / "cost_ledger.jsonl"
    entries = []
    if ledger_path.exists():
        for line in ledger_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                entries.append(json.loads(line))

    total_wall = sum(float(e.get("wall_sec", 0.0)) for e in entries)
    total_usd = sum(float(e.get("estimated_usd", 0.0)) for e in entries)
    total_in_tok = sum(int(e.get("input_tokens", 0)) for e in entries)
    total_out_tok = sum(int(e.get("output_tokens", 0)) for e in entries)

    lines = [
        f"# VidX End-to-End Evaluation Report — `{project_dir.name}`",
        "",
        "## 1. Pipeline Cost & Performance Summary",
        f"- **Total Wall-Clock Time (All Phases)**: `{total_wall:.2f}s`",
        f"- **Total Cloud Tokens**: `{total_in_tok}` in / `{total_out_tok}` out",
        f"- **Total External API Cost**: `\\${total_usd:.4f}`",
        "",
        "## 2. Final Rendered Outputs QA Scorecard",
        "| Plan ID | Expected Dur | Actual Dur | Delta | Black Frames | Loudness (LUFS) | True Peak (dBTP) | Status |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ]
    for r in reports:
        status = "PASS" if r.passed else f"FAIL ({'; '.join(r.defects)})"
        lines.append(
            f"| `{r.plan_id}` | {r.expected_duration_sec:.2f}s | {r.actual_duration_sec:.2f}s | "
            f"{r.duration_delta_sec:.2f}s | {r.black_frame_events} | {r.integrated_lufs:.2f} | "
            f"{r.true_peak_dbtp:.2f} | **{status}** |"
        )

    out_md = project_dir / "07_verify" / "final_ai_evaluation.md"
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_md
