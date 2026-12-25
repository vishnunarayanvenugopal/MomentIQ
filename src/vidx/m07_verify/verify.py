"""Module 07: Post-Render Visual/Audio QA, Cut Verification Contact Sheet & End-to-End Evaluation Report."""

from __future__ import annotations

import json
import re
import subprocess
import time
from pathlib import Path
from typing import Optional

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


# --- v0.8.3 fail-closed gate constants -------------------------------------------------------------------------
DURATION_DRIFT_TOL_SEC = 0.20
SILENCE_MIN_SEC = 1.1
SILENCE_WINDOW_TOL_SEC = 0.15
INTENTIONAL_SILENCE_CUES = frozenset({"off", "none", "silence", "diegetic_only"})
CAPTION_OVERLAP_TOL_SEC = 0.04
CAPTION_TAIL_TOL_SEC = 0.15
VO_OVERFLOW_TOL_SEC = 0.12
AUDIO_VIDEO_LEN_TOL_SEC = 0.35

_NUM = r"(-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)"
_SIL_START_RE = re.compile(r"silence_start:\s*" + _NUM)
_SIL_END_RE = re.compile(r"silence_end:\s*" + _NUM)


def _parse_silence_intervals(stderr: str, total_dur: Optional[float] = None) -> list[tuple[float, float]]:
    """Parse `(silence_start, silence_end)` pairs from ffmpeg `silencedetect` stderr.

    A trailing `silence_start` with no matching `silence_end` (silence runs to EOF) is closed at `total_dur` when known.
    """
    intervals: list[tuple[float, float]] = []
    open_start: Optional[float] = None
    for line in stderr.splitlines():
        ms = _SIL_START_RE.search(line)
        if ms:
            open_start = max(0.0, float(ms.group(1)))
        me = _SIL_END_RE.search(line)
        if me and open_start is not None:
            intervals.append((open_start, float(me.group(1))))
            open_start = None
    if open_start is not None and total_dur is not None and total_dur > open_start:
        intervals.append((open_start, float(total_dur)))
    return intervals


def _run_silencedetect_intervals(video_path: Path, total_dur: Optional[float] = None) -> list[tuple[float, float]]:
    cmd = ["ffmpeg", "-i", str(video_path), "-af", f"silencedetect=n=-55dB:d={SILENCE_MIN_SEC}", "-vn", "-f", "null", "-"]
    res = subprocess.run(cmd, capture_output=True, text=True)
    return _parse_silence_intervals(res.stderr, total_dur)


def _run_silencedetect(video_path: Path) -> int:
    return len(_run_silencedetect_intervals(video_path))


def _clip_timeline_windows(plan: EditPlan) -> list[tuple[float, float]]:
    """Rendered-timeline `(start, end)` for every clip (speed-clamped, xfade overlap aware)."""
    windows: list[tuple[float, float]] = []
    cursor = 0.0
    last = len(plan.clips) - 1
    for i, c in enumerate(plan.clips):
        spd = max(0.5, min(2.0, float(c.speed or 1.0)))
        dur = max(0.0, (c.out_sec - c.in_sec) / spd)
        xf = c.transition_dur_sec if (i < last and c.transition_out.startswith("xfade_")) else 0.0
        windows.append((round(cursor, 3), round(cursor + dur, 3)))
        cursor += dur - xf
    return windows


def _intentional_silence_windows(plan: EditPlan) -> list[tuple[float, float]]:
    """Merged timeline windows of beats whose `music_cue` explicitly asks for silence / diegetic-only sound."""
    wins = [
        w
        for c, w in zip(plan.clips, _clip_timeline_windows(plan))
        if str(c.music_cue or "").strip().lower() in INTENTIONAL_SILENCE_CUES
    ]
    merged: list[tuple[float, float]] = []
    for s, e in sorted(wins):
        if merged and s <= merged[-1][1] + 0.05:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    return merged


def _unexpected_silence_defects(plan: EditPlan, intervals: list[tuple[float, float]]) -> list[str]:
    """Dead-silence intervals >= 1.1s that are NOT fully inside an intentional silent/diegetic beat become defects."""
    allowed = _intentional_silence_windows(plan)
    defects: list[str] = []
    for s, e in intervals:
        if e - s < SILENCE_MIN_SEC - 1e-6:
            continue
        inside = any(s >= ws - SILENCE_WINDOW_TOL_SEC and e <= we + SILENCE_WINDOW_TOL_SEC for ws, we in allowed)
        if not inside:
            defects.append(f"Unexpected dead silence {e - s:.2f}s at {s:.2f}s-{e:.2f}s (no music_cue off/silence/diegetic_only beat)")
    return defects


def _caption_hygiene_defects(plan: EditPlan, expected_dur: float) -> list[str]:
    """Same-style caption overlap, cues running past the timeline end, and leaked `<tag>` markers."""
    defects: list[str] = []
    by_style: dict[str, list] = {}
    for cue in plan.captions:
        by_style.setdefault(cue.style, []).append(cue)
        if cue.end_sec <= cue.start_sec:
            defects.append(f"Caption cue {cue.cue_id} has non-positive span ({cue.start_sec:.2f}s-{cue.end_sec:.2f}s)")
        if cue.end_sec > expected_dur + CAPTION_TAIL_TOL_SEC:
            defects.append(
                f"Caption cue {cue.cue_id} ends at {cue.end_sec:.2f}s past timeline end {expected_dur:.2f}s (+{CAPTION_TAIL_TOL_SEC}s tolerance)"
            )
        if "<" in cue.text or ">" in cue.text:
            defects.append(f"Caption cue {cue.cue_id} leaks a '<' or '>' tag marker: {cue.text[:60]!r}")
    for style, cues in by_style.items():
        ordered = sorted(cues, key=lambda c: (c.start_sec, c.end_sec))
        prev = None
        for cur in ordered:
            if prev is not None and prev.end_sec > cur.start_sec + CAPTION_OVERLAP_TOL_SEC:
                defects.append(
                    f"Caption overlap ({style}): {prev.cue_id} ends {prev.end_sec:.2f}s but {cur.cue_id} starts {cur.start_sec:.2f}s"
                )
            if prev is None or cur.end_sec > prev.end_sec:
                prev = cur
    return defects


def _vo_spans(plan: EditPlan) -> list[tuple[int, int]]:
    """`(first_clip_idx, last_clip_idx)` of every VO beat, mirroring audio.py's effective `vo_span_clips` logic."""
    spans: list[tuple[int, int]] = []
    skip_until = -1
    for i, clip in enumerate(plan.clips):
        if i <= skip_until or not clip.voiceover_text:
            continue
        span_n = max(1, int(getattr(clip, "vo_span_clips", 1) or 1))
        eff = 1
        for k in range(1, span_n):
            if i + k < len(plan.clips) and not plan.clips[i + k].has_original_speech and not plan.clips[i + k].voiceover_text:
                eff += 1
            else:
                break
        spans.append((i, i + eff - 1))
        skip_until = i + eff - 1
    return spans


def _vo_overflow_defects(plan: EditPlan) -> list[str]:
    """Flag narration caption cues that spill past the end of their assigned VO clip span (VO crossing a cut)."""
    windows = _clip_timeline_windows(plan)
    storyteller = [c for c in plan.captions if c.speaker == "storyteller"]
    spans = _vo_spans(plan)
    span_segs = [plan.clips[first].segment_id for first, _ in spans]
    defects: list[str] = []
    for (first, last), seg in zip(spans, span_segs):
        span_start, span_end = windows[first][0], windows[last][1]
        # A span that ends in an xfade overlaps the NEXT clip by the fade length, so the next VO beat's first cue can start
        # inside this span's window. Those cues belong to that beat (checked in its own iteration), never to this one.
        foreign = tuple(f"cue_{other}_" for other in span_segs if other != seg)
        mine = [
            c
            for c in storyteller
            if c.cue_id.startswith(f"cue_{seg}_")
            or (span_start - 0.05 <= c.start_sec < span_end and not c.cue_id.startswith(foreign))
        ]
        if not mine:
            continue
        worst = max(mine, key=lambda c: c.end_sec)
        overflow = worst.end_sec - span_end
        if overflow > VO_OVERFLOW_TOL_SEC:
            defects.append(
                f"VO overflow across cut: {seg} narration cue {worst.cue_id} ends {worst.end_sec:.2f}s, "
                f"{overflow:.2f}s past its {last - first + 1}-clip span end {span_end:.2f}s"
            )
    return defects


def _audio_report_defects(project_dir: Path, plan: EditPlan, expected_dur: float) -> list[str]:
    """Cross-check `05_audio/<plan_id>_audio_report.json` master length against the timeline (VO truncation / padding)."""
    rp = project_dir / "05_audio" / f"{plan.plan_id}_audio_report.json"
    if not rp.exists():
        return []
    try:
        data = json.loads(rp.read_text(encoding="utf-8"))
        a_dur = float(data["duration_sec"])
    except Exception as exc:  # noqa: BLE001
        return [f"Audio report {rp.name} unreadable ({type(exc).__name__}); cannot confirm VO fit"]
    if abs(a_dur - expected_dur) > AUDIO_VIDEO_LEN_TOL_SEC:
        return [f"Audio master {a_dur:.2f}s vs timeline {expected_dur:.2f}s differ by >{AUDIO_VIDEO_LEN_TOL_SEC}s (VO truncated or A/V drift)"]
    return []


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
    silence_intervals = _run_silencedetect_intervals(vpath, total_dur=actual_dur)
    silence_events = len(silence_intervals)
    loud = measure_loudness(vpath, target_lufs=plan.target_lufs)
    lufs = round(loud["input_i"], 2)
    peak = round(loud["input_tp"], 2)

    sheet_path = _build_cut_verify_sheet(vpath, plan, verify_dir / f"{plan.plan_id}_cut_verify_sheet.jpg")
    ascii_path = _build_timeline_ascii(plan, verify_dir / f"{plan.plan_id}_timeline_ascii.txt")

    defects: list[str] = []
    if delta > DURATION_DRIFT_TOL_SEC:
        defects.append(f"Duration drift {delta:.2f}s (expected {expected_dur}s, got {actual_dur}s)")
    defects.extend(_unexpected_silence_defects(plan, silence_intervals))
    defects.extend(_caption_hygiene_defects(plan, expected_dur))
    defects.extend(_vo_overflow_defects(plan))
    defects.extend(_audio_report_defects(project_dir, plan, expected_dur))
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
