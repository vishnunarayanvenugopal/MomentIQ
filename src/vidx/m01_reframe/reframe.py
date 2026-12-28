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
from typing import Callable, Optional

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
from vidx.m01_reframe.imu_gyro import (
    DEFAULT_STEP_SEC,
    clamp_roll_deg,
    has_imu,
    write_gyro_roll_sendcmd,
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


# Canonical Insta360 dual-lens order (v0.9.0): `.insv` stream 1 is the LEFT half and stream 0 the RIGHT half so that
# yaw=0 on a dual-stream `.insv` looks at the same hemisphere as yaw=0 on the single-stream `.lrv` proxy
# (verified 101/101 local pairs, NCC 0.96-0.99; the old `[0:v:0][0:v:1]` order was inverted by 180 deg).
INSV_CANONICAL_HSTACK = "[0:v:1][0:v:0]hstack[in360]"
VIDEOTOOLBOX_HWACCEL_ARGS = ["-hwaccel", "videotoolbox"]
V360_LEVEL_INSTANCE = "v360@lvl"


def _v360_input_prefix(projection: ProjectionType, ih_fov: float, iv_fov: float) -> tuple[str, str]:
    """Return (pre_filter, v360_in_args) for a given 360 projection type."""
    if projection == ProjectionType.DFISHEYE_DUAL_STREAM:
        return f"{INSV_CANONICAL_HSTACK};[in360]", f"input=dfisheye:ih_fov={ih_fov}:iv_fov={iv_fov}"
    if projection == ProjectionType.DFISHEYE_SINGLE_STREAM:
        return "[0:v:0]", f"input=dfisheye:ih_fov={ih_fov}:iv_fov={iv_fov}"
    # Equirectangular 360
    return "[0:v:0]", "input=e"


def _run_ffmpeg_hwaccel_fallback(
    build_cmd: Callable[[list[str]], list[str]],
    *,
    use_hwaccel: bool = True,
) -> subprocess.CompletedProcess:
    """Run FFmpeg with `-hwaccel videotoolbox` placed before `-i`; on non-zero exit retry once with software decode.

    `build_cmd(hw_args)` must splice `hw_args` before the `-i` input and return the full command.
    """
    attempts = [VIDEOTOOLBOX_HWACCEL_ARGS, []] if use_hwaccel else [[]]
    res = None
    for hw_args in attempts:
        # -nostdin + stdin=DEVNULL: an ffmpeg that reads the terminal stops with SIGTTIN (macOS STAT=T freeze).
        res = subprocess.run(build_cmd(list(hw_args)), capture_output=True, text=True, stdin=subprocess.DEVNULL)
        if res.returncode == 0:
            return res
    assert res is not None
    return res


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
        out_paths: list[Path] = []
        for i, d in enumerate(directions):
            yaw = float(d["yaw"])
            pitch = float(d.get("pitch", 0.0))
            roll = float(d.get("roll", 0.0))
            filter_parts.append(
                f"[s{i}]v360={v360_in}:output=flat:h_fov=82:yaw={yaw}:pitch={pitch}:roll={roll}:w={probe_w}:h={probe_h}[v{i}]"
            )
            out_paths.append(tmp / f"dir_{i}.jpg")

        tail_args = ["-filter_complex", ";".join(filter_parts)]
        for i, out_p in enumerate(out_paths):
            tail_args += ["-map", f"[v{i}]", "-frames:v", "1", "-q:v", "4", str(out_p)]

        res = _run_ffmpeg_hwaccel_fallback(
            lambda hw: ["ffmpeg", "-nostdin", "-y", *hw, "-ss", f"{time_sec:.3f}", "-i", str(video_path), *tail_args]
        )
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


def _ff_escape_path(path: Path | str) -> str:
    """Quote a filesystem path as a single filter-option value.

    Inside FFmpeg's single quotes only `\\`, `:` (option separator) and `'` itself need handling; commas, spaces and
    brackets are protected by the quotes.
    """
    out = str(path).replace("\\", "\\\\").replace(":", "\\:").replace("'", "'\\''")
    return f"'{out}'"


def _probe_video_stream_count(media_path: Path) -> int:
    res = subprocess.run(
        ["ffprobe", "-v", "quiet", "-select_streams", "v", "-show_entries", "stream=index", "-of", "csv=p=0", str(media_path)],
        capture_output=True,
        text=True,
        stdin=subprocess.DEVNULL,
    )
    return len([ln for ln in res.stdout.splitlines() if ln.strip()])


def _detect_projection_from_streams(media_path: Path) -> ProjectionType:
    """Dual-stream `.insv` (2 HEVC lens streams) vs single-stream side-by-side `.lrv` proxy."""
    return ProjectionType.DFISHEYE_DUAL_STREAM if _probe_video_stream_count(media_path) >= 2 else ProjectionType.DFISHEYE_SINGLE_STREAM


def estimate_horizon_roll_series(
    source_path: Path,
    duration_sec: float,
    step_sec: float = DEFAULT_STEP_SEC,
    *,
    projection: Optional[ProjectionType] = None,
    ih_fov: float = 193.0,
    iv_fov: float = 193.0,
    start_sec: float = 0.0,
    max_samples: int = 24,
    max_abs_deg: float = 20.0,
) -> list[tuple[float, float]]:
    """IMU-less fallback (e.g. clip `#070`): sample the yaw=0 flat view and run `estimate_horizon_roll_deg` on each frame.

    Returns `[(t, tilt_deg), ...]` on a `step_sec` grid (linearly interpolated, median-smoothed) in the SAME sign
    convention as `imu_gyro.compute_roll_series` (a positive value means the same direction of camera tilt).
    """
    duration_sec = max(0.5, float(duration_sec or 0.0))
    projection = projection or _detect_projection_from_streams(source_path)
    pre_filter, v360_in = _v360_input_prefix(projection, ih_fov, iv_fov)
    interval = max(step_sec, duration_sec / max(1, max_samples))
    with tempfile.TemporaryDirectory(prefix="vidx_horizon_") as tmpdir:
        pattern = Path(tmpdir) / "h_%04d.jpg"
        fg = (
            f"{pre_filter}v360={v360_in}:output=flat:h_fov=82:yaw=0:pitch=0:w=640:h=360,"
            f"fps=1/{interval:.4f}[o]"
        )
        res = _run_ffmpeg_hwaccel_fallback(
            lambda hw: [
                "ffmpeg", "-nostdin", "-y", *hw, "-ss", f"{start_sec:.3f}", "-t", f"{duration_sec:.3f}", "-i", str(source_path),
                "-filter_complex", fg, "-map", "[o]", "-q:v", "4", str(pattern),
            ]
        )
        if res.returncode != 0:
            return []
        frames = sorted(Path(tmpdir).glob("h_*.jpg"))
        samples: list[tuple[float, float]] = []
        for i, fp in enumerate(frames):
            img = cv2.imread(str(fp))
            if img is None:
                continue
            # image-line angle is measured with y pointing down; negate so + means the same tilt direction as IMU roll
            samples.append((i * interval, -estimate_horizon_roll_deg(img)))
    if not samples:
        return []
    ts = np.array([t for t, _ in samples])
    vals = np.array([v for _, v in samples])
    if len(vals) >= 3:  # 3-tap median to reject Hough outliers
        pad = np.pad(vals, 1, mode="edge")
        vals = np.median(np.stack([pad[:-2], pad[1:-1], pad[2:]]), axis=0)
    grid = np.arange(0.0, duration_sec + 1e-9, step_sec)
    interp = np.interp(grid, ts, vals)
    return [(round(float(start_sec + t), 3), clamp_roll_deg(float(v), max_abs_deg)) for t, v in zip(grid, interp)]


def build_roll_sendcmd(
    source_path: Path,
    out_cmd_path: Path,
    projection: ProjectionType,
    start_sec: float,
    duration_sec: float,
    *,
    ih_fov: float,
    iv_fov: float,
    gyro_cfg: Optional[dict] = None,
) -> dict:
    """IMU roll -> `sendcmd` file; falls back to `estimate_horizon_roll_deg` frames when the clip has no readable IMU."""
    gyro_cfg = gyro_cfg or {}
    step = float(gyro_cfg.get("step_sec", DEFAULT_STEP_SEC))
    sign = float(gyro_cfg.get("roll_sign", -1.0))
    limit = float(gyro_cfg.get("max_abs_deg", 45.0))

    def _fallback(src: Path, dur: float, st: float) -> list[tuple[float, float]]:
        return estimate_horizon_roll_series(
            src, duration_sec, st, projection=projection, ih_fov=ih_fov, iv_fov=iv_fov, start_sec=start_sec
        )

    meta = write_gyro_roll_sendcmd(
        source_path,
        out_cmd_path,
        duration_sec=start_sec + duration_sec,
        step_sec=step,
        start_sec=start_sec,
        roll_sign=sign,
        bias_deg=float(gyro_cfg.get("roll_bias_deg", 0.0)),
        target=V360_LEVEL_INSTANCE,
        fallback_roll_fn=_fallback,
    )
    meta["max_abs_deg"] = limit
    return meta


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
    gyro_cfg: Optional[dict] = None,
    use_hwaccel: bool = True,
) -> None:
    """Render a clean rectilinear flat MP4 using FFmpeg v360 + VideoToolbox decode/encode (with software fallback).

    When `gyro_cfg` is set (and the recipe is a horizon-locked 360 angle), IMU `0x0300` roll (or the horizon-estimate
    fallback for IMU-less clips) is injected via `sendcmd` -> `v360@lvl roll` with `rorder=rpy` so the roll is applied
    about the camera lens axis before the yaw, leveling side views too.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    duration = max(0.2, end_sec - start_sec)

    with tempfile.TemporaryDirectory(prefix="vidx_gyro_") as gyro_tmp:
        if recipe.mode == "passthrough_flat":
            vf = f"scale={width}:{height}:force_original_aspect_ratio=decrease,pad={width}:{height}:(ow-iw)/2:(oh-ih)/2"
            filter_args = ["-vf", vf]
        else:
            kf = recipe.keyframes[0] if recipe.keyframes else ReframeKeyframe(t=0.0, yaw=0.0, pitch=0.0)
            pre_filter, v360_in = _v360_input_prefix(projection, recipe.ih_fov, recipe.iv_fov)
            fov_part = f"h_fov={recipe.h_fov}"
            if recipe.v_fov:
                fov_part += f":v_fov={recipe.v_fov}"
            sendcmd_part = ""
            v360_name = "v360"
            rorder_part = ""
            if gyro_cfg and gyro_cfg.get("enabled", True) and recipe.horizon_lock:
                cmd_path = Path(gyro_tmp) / "gyro_roll.cmd"
                build_roll_sendcmd(
                    input_path, cmd_path, projection, start_sec, duration,
                    ih_fov=recipe.ih_fov, iv_fov=recipe.iv_fov, gyro_cfg=gyro_cfg,
                )
                sendcmd_part = f"sendcmd=f={_ff_escape_path(cmd_path)},"
                v360_name = V360_LEVEL_INSTANCE
                rorder_part = ":rorder=rpy"
            v360_expr = (
                f"{pre_filter}{sendcmd_part}{v360_name}={v360_in}:output=flat:{fov_part}:"
                f"yaw={kf.yaw}:pitch={kf.pitch}:roll={kf.roll}:w={width}:h={height}:interp=lanczos{rorder_part}[vout]"
            )
            filter_args = ["-filter_complex", v360_expr, "-map", "[vout]"]
            if has_audio:
                filter_args += ["-map", "0:a:0?"]

        target_br = "12000k" if max(width, height) >= 1920 else "7500k"
        # Prefer Apple Silicon hardware encoder; fall back cleanly to libx264 if unavailable
        res = None
        for vcodec_args in (
            ["-c:v", "h264_videotoolbox", "-b:v", target_br, "-pix_fmt", "yuv420p"],
            ["-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-pix_fmt", "yuv420p"],
        ):
            res = _run_ffmpeg_hwaccel_fallback(
                lambda hw, vc=vcodec_args: [
                    "ffmpeg", "-nostdin", "-y", *hw,
                    "-ss", f"{start_sec:.3f}",
                    "-t", f"{duration:.3f}",
                    "-i", str(input_path),
                    *filter_args,
                    *vc,
                    *(["-c:a", "aac", "-b:a", "128k"] if has_audio else ["-an"]),
                    "-movflags", "+faststart",
                    str(output_path),
                ],
                use_hwaccel=use_hwaccel,
            )
            if res.returncode == 0:
                return
    raise RuntimeError(f"Flat extraction failed for {output_path.name}: {res.stderr[-400:] if res else ''}")


def extract_4dir_index_frames_and_flac(
    source_path: Path,
    out_frames_dir: Path,
    out_flac_path: Path,
    *,
    fps: float = 0.5,
    width: int = 640,
    height: int = 360,
    h_fov: float = 100.0,
    gyro_cmd_path: Optional[Path] = None,
    duration_sec: Optional[float] = None,
    start_sec: float = 0.0,
    ih_fov: float = 193.0,
    iv_fov: float = 193.0,
    projection: Optional[ProjectionType] = None,
    yaws: tuple[float, ...] = (0.0, 90.0, 180.0, 270.0),
) -> dict:
    """Single-pass 4-direction index decode + 48 kHz FLAC (`-hwaccel videotoolbox`, measured ~0.18 s per second of footage).

    One FFmpeg process: `[0:v:1][0:v:0]hstack` -> optional `sendcmd=f=gyro_cmd_path` -> `fps` -> `split=4` -> four
    `v360` flat views (yaw 0/90/180/270, `h_fov=100` so neighbours overlap) -> JPEG frames; audio -> 48 kHz FLAC.
    All four `v360` instances share the name `v360@lvl` so one `sendcmd` roll keyframe levels every view
    (`rorder=rpy`: roll about the camera lens axis first, then yaw).

    Returns `{"frames": {yaw: [Path, ...]}, "flac": Path | None, "n_frames_per_dir": int, "projection": ...}`.
    """
    source_path = Path(source_path)
    out_frames_dir = Path(out_frames_dir)
    out_flac_path = Path(out_flac_path)
    out_frames_dir.mkdir(parents=True, exist_ok=True)
    out_flac_path.parent.mkdir(parents=True, exist_ok=True)

    projection = projection or _detect_projection_from_streams(source_path)
    pre_filter, v360_in = _v360_input_prefix(projection, ih_fov, iv_fov)
    n = len(yaws)
    sendcmd_part = f"sendcmd=f={_ff_escape_path(gyro_cmd_path)}," if gyro_cmd_path else ""
    rorder = ":rorder=rpy" if gyro_cmd_path else ""
    split_labels = "".join(f"[s{i}]" for i in range(n))
    parts = [f"{pre_filter}{sendcmd_part}fps={fps},split={n}{split_labels}"]
    out_args: list[str] = []
    pattern_by_yaw: dict[float, str] = {}
    for i, yaw in enumerate(yaws):
        v_yaw = yaw if -180.0 <= yaw <= 180.0 else (yaw + 180.0) % 360.0 - 180.0  # v360 accepts only [-180, 180]
        parts.append(
            f"[s{i}]v360@lvl={v360_in}:output=flat:h_fov={h_fov}:yaw={v_yaw}:pitch=0:w={width}:h={height}:interp=lanczos{rorder}[o{i}]"
        )
        pat = str(out_frames_dir / f"yaw{int(round(yaw)) % 360:03d}_%05d.jpg")
        pattern_by_yaw[yaw] = pat
        out_args += ["-map", f"[o{i}]", "-q:v", "3", pat]
    out_args += ["-map", "0:a:0?", "-vn", "-ar", "48000", "-c:a", "flac", str(out_flac_path)]

    time_args: list[str] = ["-ss", f"{start_sec:.3f}"] if start_sec > 0 else []
    if duration_sec:
        time_args += ["-t", f"{duration_sec:.3f}"]

    # stale outputs would be mixed into the glob below
    for old in out_frames_dir.glob("yaw*_*.jpg"):
        old.unlink()
    if out_flac_path.exists():
        out_flac_path.unlink()

    res = _run_ffmpeg_hwaccel_fallback(
        lambda hw: ["ffmpeg", "-nostdin", "-y", *hw, *time_args, "-i", str(source_path), "-filter_complex", ";".join(parts), *out_args]
    )
    if res.returncode != 0:
        raise RuntimeError(f"4-direction index pass failed for {source_path.name}: {res.stderr[-400:]}")

    frames = {
        yaw: sorted(out_frames_dir.glob(f"yaw{int(round(yaw)) % 360:03d}_*.jpg")) for yaw in yaws
    }
    return {
        "frames": frames,
        "flac": out_flac_path if out_flac_path.exists() else None,
        "n_frames_per_dir": min((len(v) for v in frames.values()), default=0),
        "projection": projection.value,
    }


def _ncc(a_gray: np.ndarray, b_gray: np.ndarray) -> float:
    a = a_gray.astype(np.float64).ravel()
    b = b_gray.astype(np.float64).ravel()
    a -= a.mean()
    b -= b.mean()
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / denom) if denom > 1e-9 else 0.0


def _grab_flat_gray(
    media_path: Path,
    projection: ProjectionType,
    time_sec: float,
    yaw: float,
    ih_fov: float,
    iv_fov: float,
    *,
    legacy_order: bool = False,
    size: tuple[int, int] = (320, 180),
) -> Optional[np.ndarray]:
    pre_filter, v360_in = _v360_input_prefix(projection, ih_fov, iv_fov)
    if legacy_order and projection == ProjectionType.DFISHEYE_DUAL_STREAM:
        pre_filter = "[0:v:0][0:v:1]hstack[in360];[in360]"
    with tempfile.TemporaryDirectory(prefix="vidx_lens_ncc_") as tmpdir:
        out = Path(tmpdir) / "f.png"
        fg = f"{pre_filter}v360={v360_in}:output=flat:h_fov=82:yaw={yaw}:pitch=0:w={size[0]}:h={size[1]}[o]"
        res = _run_ffmpeg_hwaccel_fallback(
            lambda hw: ["ffmpeg", "-nostdin", "-y", *hw, "-ss", f"{time_sec:.3f}", "-i", str(media_path), "-filter_complex", fg,
                        "-map", "[o]", "-frames:v", "1", str(out)]
        )
        if res.returncode != 0:
            return None
        img = cv2.imread(str(out))
    if img is None:
        return None
    return cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (5, 5), 0)


def verify_insv_lrv_lens_alignment(
    insv_path: Path,
    lrv_path: Path,
    *,
    time_sec: float = 3.0,
    ih_fov: float = 193.0,
    iv_fov: float = 193.0,
    min_ncc: float = 0.90,
) -> dict:
    """Per-camera-model lens-order calibration: canonical `.insv` yaw=0 must match `.lrv` yaw=0 (NCC >= `min_ncc`).

    Reports the NCC of LRV yaw0 vs INSV yaw0 (canonical `[0:v:1][0:v:0]` order), vs INSV yaw180 (the opposite hemisphere),
    and vs the LEGACY pre-v0.9 `[0:v:0][0:v:1]` order for evidence. `aligned` is True when canonical yaw0 NCC >= `min_ncc`
    and it beats the opposite hemisphere.
    """
    insv_path, lrv_path = Path(insv_path), Path(lrv_path)
    lrv = _grab_flat_gray(lrv_path, ProjectionType.DFISHEYE_SINGLE_STREAM, time_sec, 0.0, ih_fov, iv_fov)
    ins0 = _grab_flat_gray(insv_path, ProjectionType.DFISHEYE_DUAL_STREAM, time_sec, 0.0, ih_fov, iv_fov)
    ins180 = _grab_flat_gray(insv_path, ProjectionType.DFISHEYE_DUAL_STREAM, time_sec, 180.0, ih_fov, iv_fov)
    legacy0 = _grab_flat_gray(insv_path, ProjectionType.DFISHEYE_DUAL_STREAM, time_sec, 0.0, ih_fov, iv_fov, legacy_order=True)
    if lrv is None or ins0 is None or ins180 is None:
        return {"aligned": False, "error": "frame_extraction_failed", "ncc_yaw0": 0.0, "ncc_yaw180": 0.0, "margin": 0.0}
    ncc0, ncc180 = _ncc(lrv, ins0), _ncc(lrv, ins180)
    return {
        "aligned": bool(ncc0 >= min_ncc and ncc0 > ncc180),
        "ncc_yaw0": round(ncc0, 4),
        "ncc_yaw180": round(ncc180, 4),
        "ncc_legacy_order_yaw0": round(_ncc(lrv, legacy0), 4) if legacy0 is not None else None,
        "margin": round(ncc0 - ncc180, 4),
        "time_sec": time_sec,
    }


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
                        gyro_cfg=presets.get("gyro_roll"),
                        use_hwaccel=bool(presets.get("hwaccel", "videotoolbox")),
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
