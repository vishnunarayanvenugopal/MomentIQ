"""Module 02: Generic Shot Segmentation, Technical VQA Gate, and AI-Debuggable Contact Sheets.

Operates strictly on FlatManifest (clean rectilinear flat streams from Phase 1).
- Splits continuous takes into atomic Shot IDs (adaptive HSV cut detector + max_shot_sec subdivision).
- Scores each shot locally ($0 cost) for black/obstruction, blur/sharpness, exposure, and motion.
- Quarantines junk before any downstream AI spends tokens.
- Emits 4x4 kept contact sheets + quarantine_sheet.jpg with burned-in [shot_id | time | vqa].
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import yaml
from PIL import Image, ImageDraw

from vidx.core.cost_ledger import log_cost
from vidx.core.schemas import AspectPreset, FlatManifest, FlatStream, ShotRecord, ShotVQA, TriageManifest

DEFAULT_TRIAGE_CONFIG = Path(__file__).resolve().parents[3] / "configs" / "triage_calibration.yaml"


def load_triage_config(config_path: Optional[Path] = None) -> dict:
    path = config_path or DEFAULT_TRIAGE_CONFIG
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _hsv_histogram(frame_bgr: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256])
    cv2.normalize(hist, hist, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX)
    return hist


def detect_shot_boundaries(
    video_path: Path,
    *,
    scan_fps: float = 2.0,
    cut_threshold: float = 0.42,
    min_shot_sec: float = 1.5,
    max_shot_sec: float = 15.0,
) -> list[tuple[float, float]]:
    """Detect scene cuts via HSV histogram distance and subdivide long takes <= max_shot_sec."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return []

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration = total_frames / fps if total_frames > 0 else 0.0
    if duration <= 0.1:
        cap.release()
        return []

    step = max(1, int(round(fps / max(scan_fps, 0.5))))
    cuts: list[float] = [0.0]
    prev_hist: Optional[np.ndarray] = None

    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx % step == 0:
            small = cv2.resize(frame, (160, 90))
            hist = _hsv_histogram(small)
            t_sec = frame_idx / fps
            if prev_hist is not None and (t_sec - cuts[-1]) >= min_shot_sec:
                dist = float(cv2.compareHist(prev_hist, hist, cv2.HISTCMP_BHATTACHARYYA))
                if dist >= cut_threshold:
                    cuts.append(round(t_sec, 3))
            prev_hist = hist
        frame_idx += 1

    cap.release()
    if duration - cuts[-1] < 0.3 and len(cuts) > 1:
        cuts[-1] = round(duration, 3)
    else:
        cuts.append(round(duration, 3))

    # Subdivide any unbroken take longer than max_shot_sec
    atomic_spans: list[tuple[float, float]] = []
    for start, end in zip(cuts[:-1], cuts[1:]):
        span_dur = end - start
        if span_dur <= 0.2:
            continue
        if span_dur <= max_shot_sec:
            atomic_spans.append((round(start, 3), round(end, 3)))
        else:
            n_parts = int(math.ceil(span_dur / max_shot_sec))
            part_dur = span_dur / n_parts
            for i in range(n_parts):
                s = round(start + i * part_dur, 3)
                e = round(min(end, start + (i + 1) * part_dur), 3)
                if e - s >= 0.3:
                    atomic_spans.append((s, e))
    return atomic_spans


def evaluate_shot_vqa(
    video_path: Path,
    start_sec: float,
    end_sec: float,
    keyframe_out: Path,
) -> ShotVQA:
    """Sample 3 frames inside [start_sec, end_sec] to compute VQA metrics and save midpoint keyframe."""
    cap = cv2.VideoCapture(str(video_path))
    dur = max(0.1, end_sec - start_sec)
    sample_times = [
        start_sec + dur * 0.25,
        start_sec + dur * 0.50,
        start_sec + dur * 0.75,
    ]

    frames: list[np.ndarray] = []
    for t in sample_times:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
        ok, fr = cap.read()
        if ok and fr is not None:
            frames.append(fr)
    cap.release()

    if not frames:
        black = np.zeros((180, 320, 3), dtype=np.uint8)
        keyframe_out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(keyframe_out), black)
        return ShotVQA(sharpness=0.0, exposure=0.0, black_ratio=1.0, motion_score=0.0, overall_vqa=0.0)

    mid_frame = frames[len(frames) // 2]
    keyframe_out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(keyframe_out), cv2.resize(mid_frame, (320, 180)))

    sharpness_vals: list[float] = []
    exposure_vals: list[float] = []
    black_ratios: list[float] = []
    grays: list[np.ndarray] = []

    for fr in frames:
        small = cv2.resize(fr, (320, 180))
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        grays.append(gray)
        black_ratios.append(float(np.mean(gray < 16)))
        valid_exp = float(np.mean((gray > 20) & (gray < 245)))
        exposure_vals.append(valid_exp)
        lap = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        sharpness_vals.append(float(np.clip(lap / 220.0, 0.0, 1.0)))

    # Motion energy between sampled frames (normalized frame diff)
    motion_vals: list[float] = []
    for g1, g2 in zip(grays[:-1], grays[1:]):
        diff = float(np.mean(cv2.absdiff(g1, g2))) / 64.0
        motion_vals.append(float(np.clip(diff, 0.0, 1.0)))

    sharpness = round(float(np.mean(sharpness_vals)), 4)
    exposure = round(float(np.mean(exposure_vals)), 4)
    black_ratio = round(float(np.mean(black_ratios)), 4)
    motion_score = round(float(np.mean(motion_vals)) if motion_vals else 0.0, 4)

    overall = round(
        float(np.clip(0.45 * sharpness + 0.35 * exposure + 0.20 * (1.0 - black_ratio), 0.0, 1.0)),
        4,
    )
    return ShotVQA(
        sharpness=sharpness,
        exposure=exposure,
        black_ratio=black_ratio,
        motion_score=motion_score,
        overall_vqa=overall,
    )


def render_shot_contact_sheet(
    shots: list[ShotRecord],
    output_path: Path,
    *,
    cols: int = 4,
    tile_w: int = 320,
    tile_h: int = 180,
) -> Optional[Path]:
    """Render a compact visual contact sheet with burned-in [shot_id | role | time | vqa]."""
    if not shots:
        return None

    rows = int(math.ceil(len(shots) / cols))
    pad = 8
    header_h = 26
    canvas_w = cols * (tile_w + pad) + pad
    canvas_h = rows * (tile_h + header_h + pad) + pad
    canvas = Image.new("RGB", (canvas_w, canvas_h), (18, 20, 24))
    draw = ImageDraw.Draw(canvas)

    for idx, s in enumerate(shots):
        r, c = divmod(idx, cols)
        x0 = pad + c * (tile_w + pad)
        y0 = pad + r * (tile_h + header_h + pad)

        img = Image.open(s.keyframe_path).convert("RGB").resize((tile_w, tile_h))
        if s.status == "quarantined":
            img = Image.eval(img, lambda px: int(px * 0.55))

        canvas.paste(img, (x0, y0 + header_h))
        border_col = (46, 204, 113) if s.status == "kept" else (231, 76, 60)
        draw.rectangle(
            [x0, y0 + header_h, x0 + tile_w - 1, y0 + header_h + tile_h - 1],
            outline=border_col,
            width=3,
        )
        tag = f"{s.shot_id} | {s.view_role[:10]} | {s.start_sec:.1f}-{s.end_sec:.1f}s | q={s.vqa.overall_vqa:.2f}"
        if s.quarantine_reason:
            tag += f" [{s.quarantine_reason}]"
        text_col = (130, 255, 170) if s.status == "kept" else (255, 130, 120)
        draw.text((x0 + 4, y0 + 6), tag[:48], fill=text_col)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(str(output_path), quality=88)
    return output_path


def run_triage_pipeline(
    flat_manifest: FlatManifest,
    project_dir: Path,
    *,
    aspect_filter: Optional[AspectPreset] = AspectPreset.LANDSCAPE_16_9,
    config_path: Optional[Path] = None,
) -> TriageManifest:
    """Run Phase 2 across FlatStreams, outputting 02_triage/shots.json + contact sheets."""
    t0 = time.perf_counter()
    cfg = load_triage_config(config_path)
    seg_cfg = cfg["segmentation"]
    vqa_cfg = cfg["vqa"]
    sheet_cfg = cfg["contact_sheet"]

    triage_dir = project_dir / "02_triage"
    kf_dir = triage_dir / "keyframes"
    sheets_dir = triage_dir / "contact_sheets"
    kf_dir.mkdir(parents=True, exist_ok=True)
    sheets_dir.mkdir(parents=True, exist_ok=True)

    # Filter to one canonical aspect (e.g. 16:9) during triage so we don't double-index 16:9 & 9:16 duplicates
    streams: list[FlatStream] = [
        fs for fs in flat_manifest.flat_streams if (aspect_filter is None or fs.aspect == aspect_filter)
    ]

    shots: list[ShotRecord] = []
    shot_counter = 1

    for fs in streams:
        vpath = Path(fs.flat_video_path)
        if not vpath.exists():
            continue

        spans = detect_shot_boundaries(
            vpath,
            scan_fps=float(seg_cfg["scan_fps"]),
            cut_threshold=float(seg_cfg["cut_threshold"]),
            min_shot_sec=float(seg_cfg["min_shot_sec"]),
            max_shot_sec=float(seg_cfg["max_shot_sec"]),
        )
        for s_start, s_end in spans:
            shot_id = f"s_{shot_counter:04d}"
            shot_counter += 1
            kf_path = kf_dir / f"{shot_id}.jpg"
            vqa = evaluate_shot_vqa(vpath, s_start, s_end, kf_path)

            status = "kept"
            q_reason: Optional[str] = None
            if vqa.black_ratio >= float(vqa_cfg["black_ratio_max"]):
                status, q_reason = "quarantined", "black_or_obstructed"
            elif vqa.sharpness < float(vqa_cfg["min_sharpness"]):
                status, q_reason = "quarantined", "blurry"
            elif vqa.exposure < float(vqa_cfg["min_exposure"]):
                status, q_reason = "quarantined", "bad_exposure"
            elif vqa.overall_vqa < float(vqa_cfg["min_overall_vqa"]):
                status, q_reason = "quarantined", "low_vqa"

            shots.append(
                ShotRecord(
                    shot_id=shot_id,
                    stream_id=fs.stream_id,
                    parent_asset_id=fs.parent_asset_id,
                    sync_group_id=fs.sync_group_id,
                    view_role=fs.view_role,
                    aspect=fs.aspect,
                    start_sec=s_start,
                    end_sec=s_end,
                    duration_sec=round(s_end - s_start, 3),
                    keyframe_path=str(kf_path.resolve()),
                    vqa=vqa,
                    status=status,  # type: ignore[arg-type]
                    quarantine_reason=q_reason,
                )
            )

    kept_shots = [s for s in shots if s.status == "kept"]
    quarantined_shots = [s for s in shots if s.status == "quarantined"]

    cols = int(sheet_cfg["cols"])
    per_sheet = cols * int(sheet_cfg["rows"])
    kept_sheet_paths: list[str] = []
    for page_idx in range(0, len(kept_shots), per_sheet):
        chunk = kept_shots[page_idx : page_idx + per_sheet]
        out_p = sheets_dir / f"kept_sheet_{page_idx // per_sheet + 1:02d}.jpg"
        if render_shot_contact_sheet(chunk, out_p, cols=cols):
            kept_sheet_paths.append(str(out_p.resolve()))

    q_sheet_path: Optional[str] = None
    if quarantined_shots:
        q_out = sheets_dir / "quarantine_sheet.jpg"
        if render_shot_contact_sheet(quarantined_shots, q_out, cols=cols):
            q_sheet_path = str(q_out.resolve())

    manifest = TriageManifest(
        project=flat_manifest.project,
        shots=shots,
        kept_contact_sheets=kept_sheet_paths,
        quarantine_contact_sheet=q_sheet_path,
    )
    (triage_dir / "shots.json").write_text(manifest.model_dump_json(indent=2), encoding="utf-8")

    log_cost(
        project_dir / "cost_ledger.jsonl",
        stage="m02_triage",
        provider="local_opencv",
        operation="run_triage_pipeline",
        wall_sec=time.perf_counter() - t0,
        metadata={
            "total_shots": len(shots),
            "kept_shots": len(kept_shots),
            "quarantined_shots": len(quarantined_shots),
        },
    )
    return manifest
