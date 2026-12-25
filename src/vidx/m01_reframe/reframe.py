"""Module 01B: Generic 360 / Multi-View Discovery & Flat Rectilinear Stream Extraction.

- Standard flat videos pass straight through as 1:1 FlatStreams.
- 360 / dual-fisheye videos (.insv, .lrv, 360 MP4) run a windowed compass sweep
  (default 5s windows) to discover 1 or MULTIPLE simultaneous good viewing directions
  in the same time window, generate a visual compass_audit_sheet.jpg, and extract
  clean rectilinear flat MP4s (16:9 and/or native spherical 9:16) with shared sync_group_id.
"""

from __future__ import annotations

import math
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import yaml
from PIL import Image, ImageDraw

from vidx.core.cost_ledger import log_cost
from vidx.core.schemas import (
    AspectPreset,
    CandidateViewScore,
    FlatManifest,
    FlatStream,
    IngestManifest,
    ProjectionType,
    ReframeKeyframe,
    ReframeRecipe,
    SourceAsset,
)
from vidx.m01_reframe.stabilize import measure_stream_shake_jerk, stabilize_flat_stream_inplace
from vidx.m01_reframe.vlm_selector import refine_selection_with_gemini_flash

DEFAULT_PRESET_PATH = Path(__file__).resolve().parents[3] / "configs" / "reframe_presets.yaml"


def load_reframe_presets(preset_path: Optional[Path] = None) -> dict:
    path = preset_path or DEFAULT_PRESET_PATH
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def circular_yaw_distance(yaw_a: float, yaw_b: float) -> float:
    """Shortest angular distance in degrees between two yaw angles in [-180, 180]."""
    diff = abs(yaw_a - yaw_b) % 360.0
    return min(diff, 360.0 - diff)


def estimate_horizon_roll_deg(frame_bgr: np.ndarray) -> float:
    """Estimate dominant horizon/structural roll tilt (degrees in `[-45, 45]`) via Hough line orientation histogram."""
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 45, 135)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180.0, threshold=42, minLineLength=40, maxLineGap=10)
    if lines is None or len(lines) == 0:
        return 0.0
    angles: list[float] = []
    weights: list[float] = []
    for ln in np.asarray(lines).reshape(-1, 4):
        dx = float(ln[2] - ln[0])
        dy = float(ln[3] - ln[1])
        length = math.hypot(dx, dy)
        if length < 35.0:
            continue
        ang = math.degrees(math.atan2(dy, dx))
        if -42.0 <= ang <= 42.0:
            angles.append(ang)
            weights.append(length)
    if not angles:
        return 0.0
    order = np.argsort(angles)
    sorted_a = np.array(angles)[order]
    sorted_w = np.array(weights)[order]
    cum = np.cumsum(sorted_w) / max(1e-6, float(np.sum(sorted_w)))
    med = float(sorted_a[min(len(sorted_a) - 1, int(np.searchsorted(cum, 0.5)))])
    return round(med, 2)


def score_frame_bgr(
    frame_bgr: np.ndarray,
    seam_penalty: float = 0.0,
    role_prior: float = 0.0,
) -> dict[str, float]:
    """Semantic-aware local CV quality & salience scorer ($0 token cost).

    v0.8 Upgrade:
    - Penalizes close gravel/wall/wire-mesh high-Laplacian false positives (high uniform edge density with zero sky/faces)
      that previously beat open Bali terraces (`#182`) or campfire people (`#201`).
    - Rewards visible human skin/faces & open sky-to-landscape depth gradient so lens-flipped Insta360 clips
      (`#083` Chechi on 0° lens, `#182` terraces on 180° lens) rank the true subject angle #1!
    """
    h, w = frame_bgr.shape[:2]
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)

    # 1. Obstruction / darkness check
    valid_luma = np.mean((gray > 18) & (gray < 248))
    std_luma = float(np.std(gray))
    contrast_factor = min(std_luma / 32.0, 1.0)
    unobstructed = float(np.clip(0.55 * valid_luma + 0.45 * contrast_factor, 0.0, 1.0))

    # 2. Sharpness via Laplacian variance — capped smoothly so close gravel/wire mesh (`lap > 3000`) doesn't dominate!
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    sharpness = float(np.clip(lap_var / 250.0, 0.0, 1.0))
    upper_gray = gray[: max(8, int(h * 0.36)), :]
    lower_gray = gray[int(h * 0.52) :, :]
    has_sky_horizon_depth = float(upper_gray.mean()) > float(lower_gray.mean()) * 1.15 and float(upper_gray.std()) < 58.0

    # Detect human face/warm-subject presence (YCrCb skin clusters in upper/mid frame)
    ycrcb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2YCrCb)
    skin_mid = ycrcb[int(h * 0.08) : int(h * 0.82), int(w * 0.12) : int(w * 0.88)]
    skin_frac = float(
        ((skin_mid[:, :, 1] >= 135) & (skin_mid[:, :, 1] <= 177) & (skin_mid[:, :, 2] >= 86) & (skin_mid[:, :, 2] <= 127)).mean()
    )
    human_or_horizon_bonus = 0.0
    if valid_luma >= 0.48:
        if 0.015 <= skin_frac <= 0.38:
            human_or_horizon_bonus += 0.10
        if has_sky_horizon_depth:
            human_or_horizon_bonus += 0.06
    # Close flat wall / gravel / wire-mesh penalty: extreme high-frequency texture across top+bottom with no horizon or faces
    if lap_var > 1800.0 and not has_sky_horizon_depth and skin_frac < 0.012:
        human_or_horizon_bonus -= 0.11

    # 3. Visual richness / color & luminance entropy
    hist_h = cv2.calcHist([hsv], [0], None, [18], [0, 180]).flatten()
    hist_v = cv2.calcHist([gray], [0], None, [16], [0, 256]).flatten()
    hist_h = hist_h / (hist_h.sum() + 1e-6)
    hist_v = hist_v / (hist_v.sum() + 1e-6)
    ent_h = -float(np.sum(hist_h * np.log2(hist_h + 1e-9))) / math.log2(18)
    ent_v = -float(np.sum(hist_v * np.log2(hist_v + 1e-9))) / math.log2(16)
    sat_mean = float(np.mean(hsv[:, :, 1])) / 255.0
    color_entropy = float(np.clip(0.45 * ent_v + 0.35 * ent_h + 0.20 * min(sat_mean * 2.0, 1.0), 0.0, 1.0))

    seam_clean = float(np.clip(1.0 - seam_penalty, 0.0, 1.0))

    composite = float(
        np.clip(
            0.34 * unobstructed
            + 0.22 * sharpness
            + 0.30 * color_entropy
            + 0.10 * seam_clean
            + role_prior
            + human_or_horizon_bonus,
            0.0,
            1.0,
        )
    )
    return {
        "unobstructed_score": round(unobstructed, 4),
        "sharpness_score": round(sharpness, 4),
        "color_entropy_score": round(color_entropy, 4),
        "seam_cleanliness": round(seam_clean, 4),
        "composite_score": round(composite, 4),
    }


def _v360_input_prefix(projection: ProjectionType, ih_fov: float, iv_fov: float) -> tuple[str, str]:
    """Return (pre_filter, v360_in_args) for a given 360 projection type."""
    if projection == ProjectionType.DFISHEYE_DUAL_STREAM:
        return "[0:v:0][0:v:1]hstack[in360];[in360]", f"input=dfisheye:ih_fov={ih_fov}:iv_fov={iv_fov}"
    if projection == ProjectionType.DFISHEYE_SINGLE_STREAM:
        return "[0:v:0]", f"input=dfisheye:ih_fov={ih_fov}:iv_fov={iv_fov}"
    # Equirectangular 360
    return "[0:v:0]", "input=e"


def probe_compass_window(
    video_path: Path,
    projection: ProjectionType,
    time_sec: float,
    directions: list[dict],
    ih_fov: float,
    iv_fov: float,
    probe_w: int = 320,
    probe_h: int = 180,
) -> list[tuple[dict, np.ndarray]]:
    """Extract all compass candidate views at time_sec in ONE single FFmpeg decode pass."""
    pre_filter, v360_in = _v360_input_prefix(projection, ih_fov, iv_fov)
    n = len(directions)

    with tempfile.TemporaryDirectory(prefix="vidx_compass_") as tmpdir:
        tmp = Path(tmpdir)
        split_labels = "".join(f"[s{i}]" for i in range(n))
        filter_parts = [f"{pre_filter}split={n}{split_labels}"]
        cmd = ["ffmpeg", "-y", "-ss", f"{time_sec:.3f}", "-i", str(video_path)]

        out_paths: list[Path] = []
        for i, d in enumerate(directions):
            yaw = float(d["yaw"])
            pitch = float(d.get("pitch", 0.0))
            roll = float(d.get("roll", 0.0))
            filter_parts.append(
                f"[s{i}]v360={v360_in}:output=flat:h_fov=82:yaw={yaw}:pitch={pitch}:roll={roll}:w={probe_w}:h={probe_h}[v{i}]"
            )
            out_paths.append(tmp / f"dir_{i}.jpg")

        cmd += ["-filter_complex", ";".join(filter_parts)]
        for i, out_p in enumerate(out_paths):
            cmd += ["-map", f"[v{i}]", "-frames:v", "1", "-q:v", "4", str(out_p)]

        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"FFmpeg compass probe failed at t={time_sec}s: {res.stderr[-400:]}")

        results: list[tuple[dict, np.ndarray]] = []
        for d, out_p in zip(directions, out_paths):
            img = cv2.imread(str(out_p))
            if img is None:
                img = np.zeros((probe_h, probe_w, 3), dtype=np.uint8)
            results.append((d, img))
        return results


def select_best_views_for_window(
    scored_views: list[CandidateViewScore],
    *,
    min_unobstructed: float,
    min_secondary_score: float,
    max_views: int,
    min_yaw_sep: float,
) -> list[CandidateViewScore]:
    """Pick 1 or MULTIPLE simultaneous distinct good views within the same time window."""
    eligible: list[CandidateViewScore] = []
    for v in scored_views:
        if v.unobstructed_score < min_unobstructed:
            v.selected = False
            v.drop_reason = f"obstructed({v.unobstructed_score:.2f})"
        else:
            eligible.append(v)

    eligible.sort(key=lambda x: x.composite_score, reverse=True)
    chosen: list[CandidateViewScore] = []

    for cand in eligible:
        if len(chosen) >= max_views:
            cand.selected = False
            cand.drop_reason = "max_views_reached"
            continue

        if not chosen:
            # Always keep the best unobstructed angle as primary
            cand.selected = True
            cand.drop_reason = None
            chosen.append(cand)
            continue

        # Secondary/tertiary simultaneous view checks
        if cand.composite_score < min_secondary_score:
            cand.selected = False
            cand.drop_reason = f"below_secondary({cand.composite_score:.2f})"
            continue

        too_close = any(circular_yaw_distance(cand.yaw, c.yaw) < min_yaw_sep for c in chosen)
        if too_close:
            cand.selected = False
            cand.drop_reason = "angle_overlap"
            continue

        cand.selected = True
        cand.drop_reason = None
        chosen.append(cand)

    return scored_views


def build_compass_audit_sheet(
    rows: list[tuple[float, list[tuple[CandidateViewScore, np.ndarray]]]],
    output_path: Path,
) -> Path:
    """Render an AI- & human-debuggable compass_audit_sheet.jpg highlighting selected vs dropped views."""
    if not rows:
        return output_path

    tile_w, tile_h = 320, 180
    pad = 8
    header_h = 26
    n_cols = len(rows[0][1])
    n_rows = len(rows)

    canvas_w = n_cols * (tile_w + pad) + pad
    canvas_h = n_rows * (tile_h + header_h + pad) + pad
    canvas = Image.new("RGB", (canvas_w, canvas_h), (20, 22, 26))
    draw = ImageDraw.Draw(canvas)

    for r_idx, (t_sec, items) in enumerate(rows):
        y0 = pad + r_idx * (tile_h + header_h + pad)
        for c_idx, (score, frame_bgr) in enumerate(items):
            x0 = pad + c_idx * (tile_w + pad)
            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb).resize((tile_w, tile_h))

            if not score.selected:
                # Dim dropped views so selected views pop visually
                pil_img = Image.eval(pil_img, lambda px: int(px * 0.45))

            canvas.paste(pil_img, (x0, y0 + header_h))
            border_color = (46, 204, 113) if score.selected else (90, 95, 105)
            border_w = 4 if score.selected else 1
            draw.rectangle(
                [x0, y0 + header_h, x0 + tile_w - 1, y0 + header_h + tile_h - 1],
                outline=border_color,
                width=border_w,
            )

            status = "KEEP" if score.selected else f"DROP:{score.drop_reason or ''}"
            label = f"t={t_sec:05.1f}s | {score.direction_name} ({score.yaw:+.0f}d) | {score.composite_score:.2f} [{status}]"
            text_color = (120, 255, 160) if score.selected else (175, 180, 190)
            draw.text((x0 + 4, y0 + 6), label[:46], fill=text_color)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(str(output_path), quality=88)
    return output_path


def _merge_selected_windows(
    window_spans: list[tuple[float, float, list[CandidateViewScore]]],
) -> dict[str, list[tuple[float, float, CandidateViewScore]]]:
    """Merge consecutive time windows where the same viewing direction is selected."""
    by_dir: dict[str, list[tuple[float, float, CandidateViewScore]]] = {}
    for t_start, t_end, views in window_spans:
        for v in views:
            if not v.selected:
                continue
            spans = by_dir.setdefault(v.direction_name, [])
            if spans and abs(spans[-1][1] - t_start) < 0.05:
                prev_start, _, prev_v = spans[-1]
                # Keep running average composite score
                avg_v = prev_v.model_copy(
                    update={"composite_score": round((prev_v.composite_score + v.composite_score) / 2.0, 4)}
                )
                spans[-1] = (prev_start, t_end, avg_v)
            else:
                spans.append((t_start, t_end, v))
    return by_dir


def _extract_flat_clip(
    input_path: Path,
    output_path: Path,
    projection: ProjectionType,
    start_sec: float,
    end_sec: float,
    recipe: ReframeRecipe,
    width: int,
    height: int,
    has_audio: bool,
) -> None:
    """Render a clean rectilinear flat MP4 using FFmpeg v360 + Apple VideoToolbox (with libx264 fallback)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    duration = max(0.2, end_sec - start_sec)

    if recipe.mode == "passthrough_flat":
        vf = f"scale={width}:{height}:force_original_aspect_ratio=decrease,pad={width}:{height}:(ow-iw)/2:(oh-ih)/2"
        filter_args = ["-vf", vf]
    else:
        kf = recipe.keyframes[0] if recipe.keyframes else ReframeKeyframe(t=0.0, yaw=0.0, pitch=0.0)
        pre_filter, v360_in = _v360_input_prefix(projection, recipe.ih_fov, recipe.iv_fov)
        fov_part = f"h_fov={recipe.h_fov}"
        if recipe.v_fov:
            fov_part += f":v_fov={recipe.v_fov}"
        v360_expr = (
            f"{pre_filter}v360={v360_in}:output=flat:{fov_part}:"
            f"yaw={kf.yaw}:pitch={kf.pitch}:roll={kf.roll}:w={width}:h={height}:interp=lanczos[vout]"
        )
        filter_args = ["-filter_complex", v360_expr, "-map", "[vout]"]
        if has_audio:
            filter_args += ["-map", "0:a:0?"]

    target_br = "12000k" if max(width, height) >= 1920 else "7500k"
    # Prefer Apple Silicon hardware encoder; fall back cleanly to libx264 if unavailable
    for vcodec_args in (
        ["-c:v", "h264_videotoolbox", "-b:v", target_br, "-pix_fmt", "yuv420p"],
        ["-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-pix_fmt", "yuv420p"],
    ):
        cmd = [
            "ffmpeg",
            "-y",
            "-ss",
            f"{start_sec:.3f}",
            "-t",
            f"{duration:.3f}",
            "-i",
            str(input_path),
            *filter_args,
            *vcodec_args,
            *(["-c:a", "aac", "-b:a", "128k"] if has_audio else ["-an"]),
            "-movflags",
            "+faststart",
            str(output_path),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode == 0:
            return
    raise RuntimeError(f"Flat extraction failed for {output_path.name}: {res.stderr[-400:]}")


def run_reframe_pipeline(
    ingest_manifest: IngestManifest,
    project_dir: Path,
    aspects: Optional[list[AspectPreset]] = None,
    preset_path: Optional[Path] = None,
) -> FlatManifest:
    """Run Phase 1B across all ingested assets, producing 01_flat_streams/flat_manifest.json."""
    t0 = time.perf_counter()
    presets = load_reframe_presets(preset_path)
    target_aspects = aspects or [AspectPreset.LANDSCAPE_16_9]

    flat_dir = project_dir / "01_flat_streams"
    audit_dir = flat_dir / "compass_audits"
    flat_dir.mkdir(parents=True, exist_ok=True)
    audit_dir.mkdir(parents=True, exist_ok=True)

    sel_cfg = presets["selection"]
    window_sec = float(sel_cfg["window_sec"])
    directions = presets["compass_directions"]
    ih_fov = float(presets["default_ih_fov"])
    iv_fov = float(presets["default_iv_fov"])

    flat_streams: list[FlatStream] = []
    audit_sheets: dict[str, str] = {}

    for asset in ingest_manifest.assets:
        if asset.projection_type in {ProjectionType.CORRUPT, ProjectionType.AUDIO_ONLY}:
            continue

        # Use lightweight proxy (.lrv) ONLY for fast compass window probing; ALWAYS extract master FlatStreams
        # from the full-resolution .insv (`asset.local_path`) when available so 1080p renders never upscale 350px LRV crops!
        local_master = Path(asset.local_path)
        has_hires_master = local_master.exists() and not local_master.name.lower().endswith(".lrv")
        probe_src_path = Path(asset.proxy_local_path) if (asset.proxy_local_path and Path(asset.proxy_local_path).exists()) else local_master
        src_path = local_master if has_hires_master else probe_src_path
        probe_projection = (
            ProjectionType.DFISHEYE_SINGLE_STREAM
            if probe_src_path.name.lower().endswith(".lrv") and asset.projection_type == ProjectionType.DFISHEYE_DUAL_STREAM
            else asset.projection_type
        )
        sync_group_id = f"sg_{asset.asset_id}"

        # Case 1: Standard flat video -> 1:1 clean passthrough
        if asset.projection_type == ProjectionType.STANDARD_RECTILINEAR:
            out_aspect = AspectPreset.VERTICAL_9_16 if asset.height > asset.width else AspectPreset.LANDSCAPE_16_9
            aspect_cfg = presets["aspects"][out_aspect.value]
            w = min(asset.width or aspect_cfg["width"], aspect_cfg["width"])
            h = min(asset.height or aspect_cfg["height"], aspect_cfg["height"])
            # Ensure even dimensions for H.264
            w -= w % 2
            h -= h % 2
            out_mp4 = flat_dir / f"{asset.asset_id}_passthrough.mp4"
            recipe = ReframeRecipe(mode="passthrough_flat")
            _extract_flat_clip(
                src_path,
                out_mp4,
                asset.projection_type,
                0.0,
                asset.duration_sec,
                recipe,
                w,
                h,
                has_audio=asset.audio_streams > 0,
            )
            flat_streams.append(
                FlatStream(
                    stream_id=f"fs_{asset.asset_id}_flat",
                    parent_asset_id=asset.asset_id,
                    sync_group_id=sync_group_id,
                    time_window=(0.0, asset.duration_sec),
                    view_role="passthrough_flat",
                    aspect=out_aspect,
                    width=w,
                    height=h,
                    fps=asset.fps or 30.0,
                    flat_video_path=str(out_mp4.resolve()),
                    reframe_recipe=recipe,
                    quality_scores={"passthrough": 1.0},
                )
            )
            continue

        # Case 2: 360 / Dual-Fisheye -> Windowed Compass Sweep + Multi-Directional Best-View Extraction
        dur = max(asset.duration_sec, 0.5)
        n_windows = max(1, int(math.ceil(dur / window_sec)))
        window_spans: list[tuple[float, float, list[CandidateViewScore]]] = []
        audit_rows: list[tuple[float, list[tuple[CandidateViewScore, np.ndarray]]]] = []

        for w_idx in range(n_windows):
            w_start = round(w_idx * window_sec, 3)
            w_end = round(min((w_idx + 1) * window_sec, dur), 3)
            t_mid = round((w_start + w_end) / 2.0, 3)

            probed = probe_compass_window(
                probe_src_path,
                probe_projection,
                t_mid,
                directions,
                ih_fov=ih_fov,
                iv_fov=iv_fov,
            )

            scored_list: list[CandidateViewScore] = []
            frames_by_name: dict[str, np.ndarray] = {}
            for d, frame_bgr in probed:
                metrics = score_frame_bgr(
                    frame_bgr,
                    seam_penalty=float(d.get("seam_penalty", 0.0)),
                    role_prior=float(d.get("role_prior", 0.0)),
                )
                cv_score = CandidateViewScore(
                    direction_name=d["name"],
                    yaw=float(d["yaw"]),
                    pitch=float(d.get("pitch", 0.0)),
                    time_sec=t_mid,
                    **metrics,
                )
                scored_list.append(cv_score)
                frames_by_name[d["name"]] = frame_bgr

            select_best_views_for_window(
                scored_list,
                min_unobstructed=float(sel_cfg["min_unobstructed_score"]),
                min_secondary_score=float(sel_cfg["min_secondary_view_score"]),
                max_views=int(sel_cfg["max_views_per_window"]),
                min_yaw_sep=float(sel_cfg["min_yaw_separation_deg"]),
            )
            window_spans.append((w_start, w_end, scored_list))
            audit_rows.append((t_mid, [(s, frames_by_name[s.direction_name]) for s in scored_list]))

        # Save initial compass audit sheet
        audit_path = audit_dir / f"{asset.asset_id}_compass_audit.jpg"
        build_compass_audit_sheet(audit_rows, audit_path)

        # Optional 1-image VLM refinement pass (~300 tokens for the entire clip)
        if sel_cfg.get("selector_backend") == "gemini_flash":
            window_spans, vlm_meta = refine_selection_with_gemini_flash(audit_path, window_spans)
            if vlm_meta.get("used_vlm"):
                build_compass_audit_sheet(audit_rows, audit_path)
                log_cost(
                    project_dir / "cost_ledger.jsonl",
                    stage="m01b_reframe_vlm",
                    provider="gemini_flash",
                    operation="compass_sheet_selection",
                    wall_sec=0.0,
                    input_tokens=int(vlm_meta.get("input_tokens", 0)),
                    output_tokens=int(vlm_meta.get("output_tokens", 0)),
                )

        audit_sheets[asset.asset_id] = str(audit_path.resolve())
        dir_roll_map = {d["name"]: float(d.get("roll", 0.0)) for d in directions}

        # Merge consecutive windows per direction and extract flat MP4s
        merged_by_dir = _merge_selected_windows(window_spans)
        for dir_name, spans in merged_by_dir.items():
            for seg_idx, (t_start, t_end, score_obj) in enumerate(spans):
                for aspect in target_aspects:
                    acfg = presets["aspects"][aspect.value]
                    w, h = int(acfg["width"]), int(acfg["height"])
                    aspect_tag = aspect.value.replace(":", "x")
                    stream_id = f"fs_{asset.asset_id}_{dir_name}_s{seg_idx:02d}_{aspect_tag}"
                    out_mp4 = flat_dir / f"{stream_id}.mp4"

                    recipe = ReframeRecipe(
                        mode="locked_angle",
                        ih_fov=ih_fov,
                        iv_fov=iv_fov,
                        h_fov=float(acfg["h_fov"]),
                        v_fov=float(acfg["v_fov"]),
                        horizon_lock=True,
                        keyframes=[
                            ReframeKeyframe(
                                t=t_start,
                                yaw=score_obj.yaw,
                                pitch=score_obj.pitch,
                                roll=dir_roll_map.get(dir_name, 0.0),
                            )
                        ],
                    )
                    _extract_flat_clip(
                        src_path,
                        out_mp4,
                        asset.projection_type,
                        t_start,
                        t_end,
                        recipe,
                        w,
                        h,
                        has_audio=asset.audio_streams > 0,
                    )
                    # Auto-stabilize once during Phase 1 extraction if raw 360 projection exhibits handheld/trail shake
                    # so saved `01_flat_streams/*.mp4` are permanently smooth and we NEVER go back to raw `.insv`/`.lrv`!
                    if sel_cfg.get("auto_stabilize_shaky_streams", True):
                        _, jerk = measure_stream_shake_jerk(out_mp4)
                        if jerk > 0.72:
                            stabilize_flat_stream_inplace(out_mp4)
                    flat_streams.append(
                        FlatStream(
                            stream_id=stream_id,
                            parent_asset_id=asset.asset_id,
                            sync_group_id=sync_group_id,
                            time_window=(t_start, t_end),
                            view_role=dir_name,
                            aspect=aspect,
                            width=w,
                            height=h,
                            fps=asset.fps or 30.0,
                            flat_video_path=str(out_mp4.resolve()),
                            reframe_recipe=recipe,
                            quality_scores={
                                "unobstructed": score_obj.unobstructed_score,
                                "sharpness": score_obj.sharpness_score,
                                "color_entropy": score_obj.color_entropy_score,
                                "seam_cleanliness": score_obj.seam_cleanliness,
                                "composite": score_obj.composite_score,
                            },
                        )
                    )

    manifest = FlatManifest(
        project=ingest_manifest.project,
        parent_assets=ingest_manifest.assets,
        flat_streams=flat_streams,
        compass_audit_sheets=audit_sheets,
    )
    manifest_path = flat_dir / "flat_manifest.json"
    manifest_path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")

    log_cost(
        project_dir / "cost_ledger.jsonl",
        stage="m01b_reframe",
        provider="local_ffmpeg_v360_cv",
        operation="run_reframe_pipeline",
        wall_sec=time.perf_counter() - t0,
        metadata={
            "parent_assets": len(ingest_manifest.assets),
            "flat_streams_extracted": len(flat_streams),
            "aspects": [a.value for a in target_aspects],
        },
    )
    return manifest
