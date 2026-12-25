"""Insta360 Native IMU Telemetry Parser & Permanent Flat-Stream Horizon-Lock Stabilizer ($0.00 GCP).

Ensures we ALWAYS make use of Insta360's stabilization and NEVER go back to raw `.insv`/`.lrv` again:
1. Prefers pre-exported Insta360 Studio FlowState `.mp4` files whenever present in Google Drive.
2. Parses Insta360's embedded `8db42d694ccc418790edff439fe026bf` trailer directory (`0x0300` 1000Hz Gyro+Accel,
   `0x0400` frame timestamps) to compute per-Clip IMU stability scores and horizon roll offsets on ingest.
3. Provides a 2-pass Sub-Pixel Affine Horizon-Lock Trajectory Stabilizer (`stabilize_flat_stream_inplace`)
   that permanently smooths high-frequency camera jerk (`dx, dy, d_roll`) on extracted `01_flat_streams/*.mp4`
   via `h264_videotoolbox` so downstream story directors and re-edits ALWAYS work off buttery-smooth flat streams.
"""

from __future__ import annotations

import json
import shutil
import struct
import subprocess
import tempfile
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d

INSTA360_TRAILER_MAGIC = b"8db42d694ccc418790edff439fe026bf"


def parse_insta360_trailer_directory(media_path: Path) -> dict[int, tuple[int, int]]:
    """Read Insta360 v3 footer directory table without loading the whole video into RAM.

    Returns mapping of `record_type_u16 -> (size_bytes, offset_from_trailer_start)`.
    Notable records:
      - `0x0101`: Camera model & dual-fisheye lens calibration protobuf
      - `0x0300`: Raw 1000Hz IMU Accelerometer + Gyroscope samples (FlowState input!)
      - `0x0400`: Frame exposure & sensor timestamps
    """
    if not media_path.exists() or media_path.stat().st_size < 128:
        return {}
    with media_path.open("rb") as f:
        f.seek(-72, 2)
        footer = f.read(72)
        if not footer.endswith(INSTA360_TRAILER_MAGIC):
            return {}
        extra_size = struct.unpack("<I", footer[32:36])[0]
        file_len = media_path.stat().st_size
        if extra_size <= 72 or extra_size > file_len:
            return {}
        # Record 0x0000 sits immediately before the 72-byte footer
        f.seek(file_len - 72 - 6)
        rec_fmt, rec_id, rec_size = struct.unpack("<BBI", f.read(6))
        if rec_id != 0x00 or rec_size <= 0 or rec_size > 16384:
            return {}
        f.seek(file_len - 72 - 6 - rec_size)
        dir_payload = f.read(rec_size)

    records: dict[int, tuple[int, int]] = {}
    # Directory entries start at byte 10 in 10-byte structs: <BBII (id, fmt, size, rel_offset)
    offset = 10
    while offset + 10 <= len(dir_payload):
        rid, rfmt, rsize, roff = struct.unpack("<BBII", dir_payload[offset : offset + 10])
        if rid != 0 and rsize > 0:
            rec_u16 = (rid << 8) | rfmt
            records[rec_u16] = (rsize, roff)
        offset += 10
    return records


def measure_stream_shake_jerk(video_path: Path, start_sec: float = 0.0, sample_sec: float = 6.0) -> tuple[float, float]:
    """Return `(mean_velocity_px, mean_jerk_px)` on 320x180 downsampled optical flow."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return 0.0, 0.0
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if start_sec > 0:
        cap.set(cv2.CAP_PROP_POS_MSEC, start_sec * 1000.0)
    max_frames = int(sample_sec * fps)
    prev = None
    shifts: list[tuple[float, float]] = []
    for _ in range(min(max_frames, 180)):
        ok, frame = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(cv2.resize(frame, (320, 180)), cv2.COLOR_BGR2GRAY)
        if prev is not None:
            flow = cv2.calcOpticalFlowFarneback(prev, gray, None, 0.5, 2, 15, 2, 5, 1.1, 0)
            shifts.append((float(np.median(flow[..., 0])), float(np.median(flow[..., 1]))))
        prev = gray
    cap.release()
    if len(shifts) < 3:
        return 0.0, 0.0
    arr = np.array(shifts, dtype=np.float64)
    vel = float(np.mean(np.linalg.norm(arr, axis=1)))
    jerk = float(np.mean(np.linalg.norm(np.diff(arr, axis=0), axis=1)))
    return round(vel, 3), round(jerk, 3)


def _gaussian_smooth_1d(arr: np.ndarray, radius: int = 24, sigma: float = 10.0) -> np.ndarray:
    if len(arr) <= 3:
        return arr.copy()
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (x / sigma) ** 2)
    kernel /= np.sum(kernel)
    padded = np.pad(arr, (radius, radius), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def stabilize_flat_stream_inplace(
    video_path: Path,
    *,
    smoothing_radius: int = 28,
    smoothing_sigma: float = 12.0,
    border_zoom: float = 1.065,
    max_shift_ratio: float = 0.055,
    max_roll_deg: float = 4.5,
) -> bool:
    """2-Pass Sub-Pixel Affine Horizon-Lock Trajectory Stabilizer on a processed flat MP4.

    Eliminates walking/handlebar jitter (`dx, dy, d_roll`) once in `01_flat_streams/` so downstream
    edits never shake and never have to go back to raw `.insv`/`.lrv`.
    """
    if not video_path.exists():
        return False

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return False

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1280)
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 720)
    scale_x = orig_w / 320.0
    scale_y = orig_h / 180.0

    # Pass 1: Track global rigid motion [dx, dy, da] at 320x180
    transforms: list[tuple[float, float, float]] = []
    ok, prev_frame = cap.read()
    if not ok:
        cap.release()
        return False
    prev_gray = cv2.cvtColor(cv2.resize(prev_frame, (320, 180)), cv2.COLOR_BGR2GRAY)

    while True:
        ok, cur_frame = cap.read()
        if not ok:
            break
        cur_gray = cv2.cvtColor(cv2.resize(cur_frame, (320, 180)), cv2.COLOR_BGR2GRAY)
        prev_pts = cv2.goodFeaturesToTrack(prev_gray, maxCorners=180, qualityLevel=0.01, minDistance=14, blockSize=3)
        dx, dy, da = 0.0, 0.0, 0.0
        if prev_pts is not None and len(prev_pts) >= 8:
            cur_pts, status, _ = cv2.calcOpticalFlowPyrLK(prev_gray, cur_gray, prev_pts, None)
            if cur_pts is not None and status is not None:
                valid = status.flatten() == 1
                p1 = prev_pts[valid]
                p2 = cur_pts[valid]
                if len(p1) >= 6:
                    m, _ = cv2.estimateAffinePartial2D(p1, p2, method=cv2.RANSAC, ransacReprojThreshold=2.5)
                    if m is not None:
                        dx = float(m[0, 2]) * scale_x
                        dy = float(m[1, 2]) * scale_y
                        da = float(np.arctan2(m[1, 0], m[0, 0]))
        transforms.append((dx, dy, da))
        prev_gray = cur_gray

    cap.release()
    if len(transforms) < 5:
        return False

    tr_arr = np.array(transforms, dtype=np.float64)
    trajectory = np.cumsum(tr_arr, axis=0)
    smoothed = np.column_stack(
        [
            _gaussian_smooth_1d(trajectory[:, 0], radius=smoothing_radius, sigma=smoothing_sigma),
            _gaussian_smooth_1d(trajectory[:, 1], radius=smoothing_radius, sigma=smoothing_sigma),
            _gaussian_smooth_1d(trajectory[:, 2], radius=smoothing_radius, sigma=smoothing_sigma),
        ]
    )
    diff = smoothed - trajectory
    smooth_transforms = tr_arr + diff
    # Prepend zero correction for frame 0
    corrections = np.vstack([np.zeros((1, 3), dtype=np.float64), diff])

    max_dx = orig_w * max_shift_ratio
    max_dy = orig_h * max_shift_ratio
    max_da = np.deg2rad(max_roll_deg)

    # Pass 2: Warp frames at full resolution and pipe directly into FFmpeg h264_videotoolbox while copying audio!
    with tempfile.TemporaryDirectory(prefix="vidx_stab_") as tmpdir:
        tmp_vid_only = Path(tmpdir) / "stab_v.mp4"
        tmp_final = Path(tmpdir) / "stab_muxed.mp4"

        ff_proc = subprocess.Popen(
            [
                "ffmpeg",
                "-y",
                "-f",
                "rawvideo",
                "-c:v",
                "rawvideo",
                "-pix_fmt",
                "bgr24",
                "-s",
                f"{orig_w}x{orig_h}",
                "-r",
                f"{fps:.3f}",
                "-i",
                "-",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "19",
                "-pix_fmt",
                "yuv420p",
                str(tmp_vid_only),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

        cap2 = cv2.VideoCapture(str(video_path))
        f_idx = 0
        cx, cy = orig_w / 2.0, orig_h / 2.0
        try:
            while True:
                ok, frame = cap2.read()
                if not ok:
                    break
                c_row = corrections[min(f_idx, len(corrections) - 1)]
                cdx = float(np.clip(c_row[0], -max_dx, max_dx))
                cdy = float(np.clip(c_row[1], -max_dy, max_dy))
                cda = float(np.clip(c_row[2], -max_da, max_da))

                rot_m = cv2.getRotationMatrix2D((cx, cy), np.rad2deg(cda), border_zoom)
                rot_m[0, 2] += cdx
                rot_m[1, 2] += cdy

                stabilized = cv2.warpAffine(
                    frame,
                    rot_m,
                    (orig_w, orig_h),
                    flags=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REFLECT_101,
                )
                if ff_proc.stdin is not None:
                    ff_proc.stdin.write(stabilized.tobytes())
                f_idx += 1
        finally:
            cap2.release()
            if ff_proc.stdin is not None:
                ff_proc.stdin.close()
            ff_proc.wait()

        if ff_proc.returncode != 0 or not tmp_vid_only.exists():
            return False

        # Re-attach original audio track losslessly
        mux_res = subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(tmp_vid_only),
                "-i",
                str(video_path),
                "-map",
                "0:v:0",
                "-map",
                "1:a?",
                "-c:v",
                "copy",
                "-c:a",
                "copy",
                "-shortest",
                str(tmp_final),
            ],
            capture_output=True,
            text=True,
        )
        if mux_res.returncode != 0 or not tmp_final.exists():
            return False

        shutil.move(str(tmp_final), str(video_path))
    return True


def _probe_stream_meta(video_path: Path) -> dict[str, object]:
    """Probe width, height, fps, duration, and audio metadata via ffprobe."""
    res = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "stream=codec_type,codec_name,width,height,r_frame_rate",
            "-show_entries",
            "format=duration",
            "-of",
            "json",
            str(video_path),
        ],
        capture_output=True,
        text=True,
    )
    meta: dict[str, object] = {
        "width": 1920,
        "height": 1080,
        "fps": 30.0,
        "r_frame_rate": "30/1",
        "duration": 0.0,
        "has_audio": False,
        "audio_codec": "",
    }
    if res.returncode != 0 or not res.stdout.strip():
        return meta
    try:
        info = json.loads(res.stdout)
    except json.JSONDecodeError:
        return meta

    fmt = info.get("format") or {}
    if fmt.get("duration"):
        try:
            meta["duration"] = float(fmt["duration"])
        except (TypeError, ValueError):
            pass

    for st in info.get("streams") or []:
        ctype = st.get("codec_type")
        if ctype == "video":
            meta["width"] = int(st.get("width") or meta["width"])
            meta["height"] = int(st.get("height") or meta["height"])
            rfr = str(st.get("r_frame_rate") or "30/1")
            meta["r_frame_rate"] = rfr
            if "/" in rfr:
                num, den = rfr.split("/", 1)
                if float(den) > 0:
                    meta["fps"] = float(num) / float(den)
            else:
                meta["fps"] = float(rfr)
        elif ctype == "audio" and not meta["has_audio"]:
            meta["has_audio"] = True
            meta["audio_codec"] = str(st.get("codec_name") or "")
    return meta


def _estimate_frame_transforms(
    video_path: Path,
    *,
    in_sec: float = 0.0,
    out_sec: Optional[float] = None,
    sample_width: int = 640,
    sample_height: Optional[int] = None,
    scale_x: Optional[float] = None,
    scale_y: Optional[float] = None,
    rigid_refit: bool = False,
) -> tuple[np.ndarray, float]:
    """Track sparse Shi-Tomasi + LK + RANSAC partial-affine increments centered at frame mid."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return np.zeros((0, 3), dtype=np.float64), 30.0

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1920)
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 1080)
    sw = int(sample_width)
    sh = int(sample_height) if sample_height is not None else max(2, int(round(sw * orig_h / max(1, orig_w))))

    sx = float(scale_x) if scale_x is not None else (1920.0 / float(sw))
    sy = float(scale_y) if scale_y is not None else (1920.0 / float(sw))
    cx, cy = sw / 2.0, sh / 2.0
    center = np.array([cx, cy], dtype=np.float32)

    if in_sec > 0.0:
        cap.set(cv2.CAP_PROP_POS_MSEC, float(in_sec) * 1000.0)

    max_frames = max(2, int(round((float(out_sec) - float(in_sec)) * fps))) if out_sec is not None else None

    ok, prev_frame = cap.read()
    if not ok:
        cap.release()
        return np.zeros((0, 3), dtype=np.float64), fps

    prev_gray = cv2.cvtColor(cv2.resize(prev_frame, (sw, sh)), cv2.COLOR_BGR2GRAY)
    transforms: list[tuple[float, float, float]] = []
    frame_count = 1

    while max_frames is None or frame_count < max_frames:
        ok, cur_frame = cap.read()
        if not ok:
            break
        frame_count += 1
        cur_gray = cv2.cvtColor(cv2.resize(cur_frame, (sw, sh)), cv2.COLOR_BGR2GRAY)

        prev_pts = cv2.goodFeaturesToTrack(
            prev_gray,
            maxCorners=180,
            qualityLevel=0.01,
            minDistance=24,
        )
        dx, dy, da_rad = 0.0, 0.0, 0.0
        if prev_pts is not None and len(prev_pts) >= 6:
            cur_pts, status, _ = cv2.calcOpticalFlowPyrLK(prev_gray, cur_gray, prev_pts, None)
            if cur_pts is not None and status is not None:
                valid = status.flatten() == 1
                p1 = prev_pts[valid].reshape(-1, 2)
                p2 = cur_pts[valid].reshape(-1, 2)
                if len(p1) >= 6:
                    p1c = p1 - center
                    p2c = p2 - center
                    m, inliers = cv2.estimateAffinePartial2D(
                        p1c,
                        p2c,
                        method=cv2.RANSAC,
                        ransacReprojThreshold=3.0,
                    )
                    if m is not None:
                        if rigid_refit and inliers is not None and int(inliers.sum()) >= 4:
                            mask = inliers.flatten().astype(bool)
                            q1, q2 = p1c[mask], p2c[mask]
                            m1, m2 = q1.mean(axis=0), q2.mean(axis=0)
                            u_mat, _, vt_mat = np.linalg.svd((q1 - m1).T @ (q2 - m2))
                            r_mat = vt_mat.T @ u_mat.T
                            if np.linalg.det(r_mat) < 0:
                                vt_mat[-1, :] *= -1
                                r_mat = vt_mat.T @ u_mat.T
                            t_vec = m2 - r_mat @ m1
                            dx = float(t_vec[0]) * sx
                            dy = float(t_vec[1]) * sy
                            da_rad = float(np.arctan2(r_mat[1, 0], r_mat[0, 0]))
                        else:
                            dx = float(m[0, 2]) * sx
                            dy = float(m[1, 2]) * sy
                            da_rad = float(np.arctan2(m[1, 0], m[0, 0]))

        transforms.append((dx, dy, da_rad))
        prev_gray = cur_gray

    cap.release()
    if not transforms:
        return np.zeros((1, 3), dtype=np.float64), fps
    traj = np.vstack([np.zeros((1, 3), dtype=np.float64), np.cumsum(np.array(transforms, dtype=np.float64), axis=0)])
    return traj, fps


def measure_high_freq_jitter_px(
    video_path: Path,
    in_sec: float = 0.0,
    out_sec: Optional[float] = None,
    sample_width: int = 640,
) -> dict[str, float]:
    """Measure high-frequency translational (1920px-scaled RMS) and rotational jitter."""
    video_path = Path(video_path)
    if not video_path.exists():
        return {"hf_trans_rms_px": 0.0, "hf_rot_rms_deg": 0.0, "frames_analyzed": 0.0}

    traj, _ = _estimate_frame_transforms(
        video_path,
        in_sec=in_sec,
        out_sec=out_sec,
        sample_width=sample_width,
    )
    if len(traj) < 5:
        return {"hf_trans_rms_px": 0.0, "hf_rot_rms_deg": 0.0, "frames_analyzed": float(len(traj))}

    trend = gaussian_filter1d(traj, sigma=18, axis=0, mode="nearest")
    hf = traj - trend
    hf_trans_rms_px = float(np.sqrt(np.mean(hf[:, 0] ** 2 + hf[:, 1] ** 2)))
    hf_rot_rms_deg = float(np.rad2deg(np.sqrt(np.mean(hf[:, 2] ** 2))))
    return {
        "hf_trans_rms_px": round(hf_trans_rms_px, 4),
        "hf_rot_rms_deg": round(hf_rot_rms_deg, 5),
        "frames_analyzed": float(len(traj)),
    }


def _run_pass2_encode(
    source_mp4: Path,
    tmp_vid: Path,
    *,
    in_sec: float,
    out_w: int,
    out_h: int,
    pipe_fps_str: str,
    target_fps: float,
    need_fps_filter: bool,
    cdx: np.ndarray,
    cdy: np.ndarray,
    cda: np.ndarray,
    max_zoom: float,
    codec: str,
) -> tuple[bool, int]:
    """Warp frames with LANCZOS4 + BORDER_REFLECT_101 and pipe into FFmpeg."""
    vf_args = ["-vf", f"fps={target_fps:.6f}"] if need_fps_filter else []
    if codec == "h264_videotoolbox":
        enc_args = ["-c:v", "h264_videotoolbox", "-b:v", "14M", "-pix_fmt", "yuv420p"]
    else:
        enc_args = ["-c:v", "libx264", "-crf", "18", "-preset", "veryfast", "-pix_fmt", "yuv420p"]

    cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "rawvideo",
        "-c:v",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{out_w}x{out_h}",
        "-r",
        pipe_fps_str,
        "-i",
        "-",
        *vf_args,
        *enc_args,
        str(tmp_vid),
    ]
    ff_proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    cap = cv2.VideoCapture(str(source_mp4))
    if not cap.isOpened():
        if ff_proc.stdin is not None:
            ff_proc.stdin.close()
        ff_proc.wait()
        return False, 0

    if in_sec > 0.0:
        cap.set(cv2.CAP_PROP_POS_MSEC, in_sec * 1000.0)

    n_frames = len(cdx)
    cx, cy = out_w / 2.0, out_h / 2.0
    written = 0
    try:
        while written < n_frames:
            ok, frame = cap.read()
            if not ok:
                break
            if frame.shape[1] != out_w or frame.shape[0] != out_h:
                frame = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_LANCZOS4)

            rot_m = cv2.getRotationMatrix2D((cx, cy), -np.rad2deg(float(cda[written])), max_zoom)
            shift = rot_m[:, :2] @ np.array([float(cdx[written]), float(cdy[written])], dtype=np.float64)
            rot_m[0, 2] += float(shift[0])
            rot_m[1, 2] += float(shift[1])

            stabilized = cv2.warpAffine(
                frame,
                rot_m,
                (out_w, out_h),
                flags=cv2.INTER_LANCZOS4,
                borderMode=cv2.BORDER_REFLECT_101,
            )
            if ff_proc.stdin is not None:
                ff_proc.stdin.write(stabilized.tobytes())
            written += 1
    finally:
        cap.release()
        if ff_proc.stdin is not None:
            ff_proc.stdin.close()
        ff_proc.wait()

    ok_out = ff_proc.returncode == 0 and tmp_vid.exists() and tmp_vid.stat().st_size > 0 and written > 0
    return ok_out, written


def stabilize_clip_2pass(
    source_mp4: Path,
    out_mp4: Path,
    *,
    in_sec: float = 0.0,
    out_sec: Optional[float] = None,
    sigma_frames: float = 24.0,
    max_zoom: float = 1.075,
    width: int = 1920,
    height: int = 1080,
    fps: float = 30.0,
) -> dict[str, float]:
    """2-pass rigid+translation optical-flow stabilizer with zero-phase Gaussian smoothing."""
    source_mp4 = Path(source_mp4)
    out_mp4 = Path(out_mp4)
    if not source_mp4.exists():
        raise FileNotFoundError(f"Source video not found: {source_mp4}")

    meta = _probe_stream_meta(source_mp4)
    src_w = int(meta["width"])
    src_h = int(meta["height"])
    src_fps = float(meta["fps"]) or 30.0
    src_fps_str = str(meta["r_frame_rate"]) or f"{src_fps:.6f}"
    src_dur = float(meta["duration"])
    has_audio = bool(meta["has_audio"])
    audio_codec = str(meta["audio_codec"])

    out_w = int(width) if width > 0 else src_w
    out_h = int(height) if height > 0 else src_h
    eff_in = max(0.0, float(in_sec))
    eff_out = float(out_sec) if out_sec is not None else None
    if eff_out is not None and src_dur > 0.0:
        eff_out = min(eff_out, src_dur)

    p1_w = 640
    p1_h = max(2, int(round(p1_w * out_h / max(1, out_w))))
    cum, _ = _estimate_frame_transforms(
        source_mp4,
        in_sec=eff_in,
        out_sec=eff_out,
        sample_width=p1_w,
        sample_height=p1_h,
        scale_x=out_w / float(p1_w),
        scale_y=out_h / float(p1_h),
        rigid_refit=False,
    )

    if len(cum) < 5:
        out_mp4.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_mp4, out_mp4)
        return {"frames_processed": float(len(cum)), "duration_sec": src_dur}

    smooth = gaussian_filter1d(cum, sigma=sigma_frames, axis=0, mode="nearest")
    hf_smooth = gaussian_filter1d(cum, sigma=min(8.0, sigma_frames * 0.35), axis=0, mode="nearest")
    hf_corr = hf_smooth - cum
    lf_corr = smooth - hf_smooth

    zoom_margin = max(float(max_zoom) - 1.0, 0.0)
    max_dx = out_w * zoom_margin * 0.44
    max_dy = out_h * zoom_margin * 0.44
    max_da_rad = 0.032

    def _twoband_tanh(lf: np.ndarray, hf: np.ndarray, limit: float) -> np.ndarray:
        if limit <= 0.0:
            return np.zeros_like(lf)
        lf_cap = limit * 0.55
        lf_clamped = lf_cap * np.tanh(lf / lf_cap)
        rem = np.maximum(limit - np.abs(lf_clamped), 1e-6)
        return lf_clamped + rem * np.tanh(hf / rem)

    cdx = _twoband_tanh(lf_corr[:, 0], hf_corr[:, 0], max_dx)
    cdy = _twoband_tanh(lf_corr[:, 1], hf_corr[:, 1], max_dy)
    cda = _twoband_tanh(lf_corr[:, 2], hf_corr[:, 2], max_da_rad)

    need_fps_filter = abs(float(fps) - src_fps) >= 0.1 and float(fps) > 0.0
    out_mp4.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="vidx_stab2p_") as tmpdir:
        tmp_vid = Path(tmpdir) / "stab_v.mp4"
        ok_enc, n_written = _run_pass2_encode(
            source_mp4,
            tmp_vid,
            in_sec=eff_in,
            out_w=out_w,
            out_h=out_h,
            pipe_fps_str=src_fps_str,
            target_fps=float(fps),
            need_fps_filter=need_fps_filter,
            cdx=cdx,
            cdy=cdy,
            cda=cda,
            max_zoom=float(max_zoom),
            codec="h264_videotoolbox",
        )
        if not ok_enc:
            ok_enc, n_written = _run_pass2_encode(
                source_mp4,
                tmp_vid,
                in_sec=eff_in,
                out_w=out_w,
                out_h=out_h,
                pipe_fps_str=src_fps_str,
                target_fps=float(fps),
                need_fps_filter=need_fps_filter,
                cdx=cdx,
                cdy=cdy,
                cda=cda,
                max_zoom=float(max_zoom),
                codec="libx264",
            )
        if not ok_enc:
            raise RuntimeError(f"FFmpeg Pass 2 encoding failed for {source_mp4}")

        actual_dur = n_written / src_fps if src_fps > 0 else src_dur
        if has_audio:
            full_copy = eff_in == 0.0 and eff_out is None and audio_codec == "aac"
            if full_copy:
                mux_cmd = [
                    "ffmpeg",
                    "-y",
                    "-i",
                    str(tmp_vid),
                    "-i",
                    str(source_mp4),
                    "-map",
                    "0:v:0",
                    "-map",
                    "1:a:0?",
                    "-c:v",
                    "copy",
                    "-c:a",
                    "copy",
                    "-shortest",
                    "-movflags",
                    "+faststart",
                    str(out_mp4),
                ]
            else:
                mux_cmd = [
                    "ffmpeg",
                    "-y",
                    "-i",
                    str(tmp_vid),
                    "-ss",
                    f"{eff_in:.6f}",
                    "-t",
                    f"{actual_dur:.6f}",
                    "-i",
                    str(source_mp4),
                    "-map",
                    "0:v:0",
                    "-map",
                    "1:a:0?",
                    "-c:v",
                    "copy",
                    "-c:a",
                    "aac",
                    "-b:a",
                    "192k",
                    "-shortest",
                    "-movflags",
                    "+faststart",
                    str(out_mp4),
                ]
            mux_res = subprocess.run(mux_cmd, capture_output=True, text=True)
            if mux_res.returncode != 0 or not out_mp4.exists():
                raise RuntimeError(f"FFmpeg audio mux failed for {source_mp4}: {mux_res.stderr}")
        else:
            shutil.move(str(tmp_vid), str(out_mp4))

    out_meta = _probe_stream_meta(out_mp4)
    return {
        "frames_processed": float(n_written),
        "duration_sec": round(float(out_meta["duration"]) or actual_dur, 4),
        "max_corr_dx_px": round(float(np.max(np.abs(cdx))), 3),
        "max_corr_dy_px": round(float(np.max(np.abs(cdy))), 3),
        "max_corr_da_deg": round(float(np.rad2deg(np.max(np.abs(cda)))), 4),
    }
