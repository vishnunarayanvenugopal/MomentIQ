"""Insta360 `0x0300` IMU trailer decoder -> gravity-derived horizon roll -> FFmpeg `sendcmd` keyframes ($0.00).

Pipeline role (Phase 1B, "gyro roll"):
1. `read_imu_samples()` decodes trailer record `0x0300` (located via `parse_insta360_trailer_directory`).
   Two on-disk layouts are supported and auto-detected:
     * COMPACT (measured on Insta360 X-series `.insv`, 1 kHz): 20-byte sample =
       `u64 timestamp_us` + `6 x u16` offset-binary (`raw - 32768`): `ax, ay, az, gx, gy, gz`.
       1 g is about 1020 LSB; accelerometer axis 0 is the camera's long (vertical) axis when mounted upright.
     * LEGACY (older firmware / third-party dumps): 56-byte sample = `u64 timestamp` + `6 x f64`.
2. `compute_roll_series()` low-pass filters the accelerometer gravity vector and converts it to a roll angle
   about the lens axis (degrees, clamped to +-45).
3. `write_gyro_roll_sendcmd()` emits an FFmpeg 8.1 `sendcmd` script (`{t:.3f} v360@lvl roll {deg:.2f};`) every 0.5 s.
   FFmpeg 8.1's `v360` has no `eval=frame`, but `yaw`/`pitch`/`roll` are runtime-commandable, so keyframes go
   through `sendcmd`.
4. Clips with no IMU (e.g. `#070`) or an unreadable trailer fall back to an image-based horizon roll series
   (`estimate_horizon_roll_deg` in `reframe.py`, injected via `fallback_roll_fn` to avoid a circular import).
5. `write_v360_pan_sendcmd()` emits eased (smoothstep) virtual-camera pan keyframes for hero moments.
"""

from __future__ import annotations

import math
import struct
from pathlib import Path
from typing import Callable, Optional, Sequence

import numpy as np

from vidx.m01_reframe.stabilize import INSTA360_TRAILER_MAGIC, parse_insta360_trailer_directory

IMU_RECORD_ID = 0x0300
MAX_ROLL_DEG = 45.0
DEFAULT_STEP_SEC = 0.5
DEFAULT_TARGET = "v360@lvl"

COMPACT_SAMPLE_BYTES = 20
LEGACY_SAMPLE_BYTES = 56

_COMPACT_DTYPE = np.dtype([("t", "<u8"), ("v", "<u2", (6,))])
_LEGACY_DTYPE = np.dtype([("t", "<u8"), ("v", "<f8", (6,))])


def clamp_roll_deg(value: float, limit: float = MAX_ROLL_DEG) -> float:
    if not math.isfinite(value):
        return 0.0
    return float(max(-limit, min(limit, value)))


# --------------------------------------------------------------------------------------------------
# 1. Trailer record decoding
# --------------------------------------------------------------------------------------------------
def _trailer_start(media_path: Path) -> Optional[int]:
    size = media_path.stat().st_size
    with media_path.open("rb") as f:
        f.seek(-72, 2)
        footer = f.read(72)
    if not footer.endswith(INSTA360_TRAILER_MAGIC):
        return None
    extra = struct.unpack("<I", footer[32:36])[0]
    if extra <= 72 or extra > size:
        return None
    return size - extra


def _timestamps_to_sec(t: np.ndarray) -> np.ndarray:
    """Timestamps are microseconds (1 kHz => median delta 1000). Normalize to seconds from first sample."""
    t = t.astype(np.float64)
    if len(t) < 2:
        return t * 0.0
    med = float(np.median(np.diff(t)))
    scale = 1e-6 if med > 50.0 else 1e-3  # ms-stamped dumps have median delta ~1
    return (t - t[0]) * scale


def _plausible(t: np.ndarray, accel: np.ndarray) -> bool:
    if len(t) < 8 or not np.all(np.isfinite(accel)):
        return False
    dt = np.diff(t.astype(np.float64))
    if np.median(dt) <= 0 or np.mean(dt > 0) < 0.99:
        return False
    mag = np.linalg.norm(accel, axis=1)
    med_mag = float(np.median(mag))
    return med_mag > 0.0 and float(np.median(np.abs(mag - med_mag)) / med_mag) < 0.6


def decode_imu_record(buf: bytes) -> Optional[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Decode raw `0x0300` bytes -> `(t_sec[N], accel[N,3], gyro[N,3])` in raw sensor units, or None."""
    candidates: list[tuple[int, np.dtype, bool]] = []
    if len(buf) % LEGACY_SAMPLE_BYTES == 0:
        candidates.append((LEGACY_SAMPLE_BYTES, _LEGACY_DTYPE, False))
    if len(buf) % COMPACT_SAMPLE_BYTES == 0:
        candidates.append((COMPACT_SAMPLE_BYTES, _COMPACT_DTYPE, True))
    for sample_bytes, dtype, offset_binary in candidates:
        n = len(buf) // sample_bytes
        if n < 8:
            continue
        arr = np.frombuffer(buf[: n * sample_bytes], dtype=dtype)
        v = arr["v"].astype(np.float64)
        if offset_binary:
            v = v - 32768.0
        if not _plausible(arr["t"], v[:, :3]):
            continue
        return _timestamps_to_sec(arr["t"]), v[:, :3], v[:, 3:6]
    return None


def read_imu_samples(media_path: Path | str) -> Optional[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Read + decode the `0x0300` IMU record from an `.insv` trailer. Returns None if absent/unreadable."""
    media_path = Path(media_path)
    try:
        records = parse_insta360_trailer_directory(media_path)
        entry = records.get(IMU_RECORD_ID)
        if not entry:
            return None
        size, rel_off = entry
        base = _trailer_start(media_path)
        if base is None or size <= 0 or size > 512 * 1024 * 1024:
            return None
        with media_path.open("rb") as f:
            f.seek(base + rel_off)
            buf = f.read(size)
        if len(buf) != size:
            return None
        return decode_imu_record(buf)
    except (OSError, struct.error, ValueError):
        return None


def has_imu(media_path: Path | str) -> bool:
    """Cheap directory-only check (no payload read)."""
    try:
        return IMU_RECORD_ID in parse_insta360_trailer_directory(Path(media_path))
    except OSError:
        return False


# --------------------------------------------------------------------------------------------------
# 2. Gravity vector -> smoothed roll
# --------------------------------------------------------------------------------------------------
def accel_to_roll_deg(accel: np.ndarray, lens_axis: int = 2) -> np.ndarray:
    """Convert accelerometer rows to roll about the lens axis (deg).

    The gravity-dominant axis (camera's long axis when upright, axis 0 on X-series) is auto-detected from the mean
    vector, sign-normalized so an upright camera gives roll 0, and roll = `atan2(lateral, vertical)` where
    `lateral` is the remaining axis that is not the lens axis.
    """
    accel = np.asarray(accel, dtype=np.float64)
    mean = accel.mean(axis=0)
    candidates = [i for i in range(3) if i != lens_axis]
    vert = max(candidates, key=lambda i: abs(mean[i]))
    lat = [i for i in candidates if i != vert][0]
    sign = -1.0 if mean[vert] < 0 else 1.0  # normalize so the gravity-axis reading is positive
    return np.degrees(np.arctan2(sign * accel[:, lat], sign * accel[:, vert]))


def compute_roll_series(
    t_sec: np.ndarray,
    accel: np.ndarray,
    *,
    step_sec: float = DEFAULT_STEP_SEC,
    lowpass_sec: float = 1.0,
    duration_sec: Optional[float] = None,
    bias_deg: float = 0.0,
) -> list[tuple[float, float]]:
    """Low-pass smoothed roll (deg, clamped +-45) sampled every `step_sec`. Returns `[(t, roll_deg), ...]`.

    `bias_deg` is a per-camera/mount static offset subtracted from the measured roll (default 0: full gravity leveling).
    """
    t_sec = np.asarray(t_sec, dtype=np.float64)
    if len(t_sec) < 2:
        return []
    # Low-pass the gravity vector (Gaussian, sigma = lowpass_sec / 2) BEFORE angle conversion: rejects vibration
    from scipy.ndimage import gaussian_filter1d

    rate = (len(t_sec) - 1) / max(1e-6, float(t_sec[-1] - t_sec[0]))
    sigma = max(1.0, 0.5 * lowpass_sec * rate)
    smooth = np.stack([gaussian_filter1d(accel[:, i], sigma=sigma, mode="nearest") for i in range(3)], axis=1)
    roll = accel_to_roll_deg(smooth) - float(bias_deg)
    end = float(t_sec[-1]) if duration_sec is None else float(duration_sec)
    grid = np.arange(0.0, end + 1e-9, step_sec)
    vals = np.interp(grid, t_sec, roll)
    return [(round(float(t), 3), clamp_roll_deg(float(v))) for t, v in zip(grid, vals)]


# --------------------------------------------------------------------------------------------------
# 3. sendcmd writers
# --------------------------------------------------------------------------------------------------
def format_roll_sendcmd(
    series: Sequence[tuple[float, float]],
    *,
    target: str = DEFAULT_TARGET,
    roll_sign: float = 1.0,
    start_sec: float = 0.0,
    duration_sec: Optional[float] = None,
) -> str:
    """Render `{t:.3f} v360@lvl roll {deg:.2f};` lines.

    `start_sec` re-bases times for clips cut with `-ss start_sec` (FFmpeg input seeking resets graph time to 0).
    `roll_sign` flips the correction direction (roll applied to v360 should cancel the measured tilt).
    """
    lines: list[str] = []
    for t, r in series:
        rel = t - start_sec
        if rel < 0:
            # keep the last pre-start value as the t=0 command so the clip starts already leveled
            continue
        if duration_sec is not None and rel > duration_sec:
            break
        lines.append(f"{rel:.3f} {target} roll {clamp_roll_deg(roll_sign * r):.2f};")
    if not lines and series:
        pre = [r for t, r in series if t - start_sec <= 0]
        r0 = pre[-1] if pre else series[0][1]
        lines.append(f"0.000 {target} roll {clamp_roll_deg(roll_sign * r0):.2f};")
    elif lines and start_sec > 0 and not lines[0].startswith("0.000"):
        pre = [r for t, r in series if t - start_sec < 0]
        if pre:
            lines.insert(0, f"0.000 {target} roll {clamp_roll_deg(roll_sign * pre[-1]):.2f};")
    return "\n".join(lines) + ("\n" if lines else "")


def write_gyro_roll_sendcmd(
    source_path: Path | str,
    out_cmd_path: Path | str,
    *,
    duration_sec: Optional[float] = None,
    step_sec: float = DEFAULT_STEP_SEC,
    start_sec: float = 0.0,
    target: str = DEFAULT_TARGET,
    roll_sign: float = 1.0,
    bias_deg: float = 0.0,
    fallback_roll_fn: Optional[Callable[[Path, float, float], list[tuple[float, float]]]] = None,
) -> dict:
    """Decode IMU roll from `source_path` and write a `sendcmd` file.

    Fallback chain: IMU (`0x0300`) -> `fallback_roll_fn(source, duration, step)` (horizon-estimate series) -> level (0 deg).
    Returns metadata `{"cmd_path", "source": "imu"|"horizon_estimate"|"level", "n_keyframes", "roll_range_deg"}`.
    """
    source_path = Path(source_path)
    out_cmd_path = Path(out_cmd_path)
    out_cmd_path.parent.mkdir(parents=True, exist_ok=True)

    series: list[tuple[float, float]] = []
    origin = "level"
    decoded = read_imu_samples(source_path)
    if decoded is not None:
        t_sec, accel, _gyro = decoded
        series = compute_roll_series(t_sec, accel, step_sec=step_sec, duration_sec=duration_sec, bias_deg=bias_deg)
        if series:
            origin = "imu"
    if not series and fallback_roll_fn is not None:
        try:
            series = [(float(t), clamp_roll_deg(float(r))) for t, r in fallback_roll_fn(source_path, float(duration_sec or 0.0), step_sec)]
        except Exception:  # noqa: BLE001 - fallback must never break extraction
            series = []
        if series:
            origin = "horizon_estimate"
    if not series:
        end = float(duration_sec or 0.0)
        series = [(round(float(t), 3), 0.0) for t in np.arange(0.0, end + 1e-9, step_sec)] or [(0.0, 0.0)]

    text = format_roll_sendcmd(series, target=target, roll_sign=roll_sign, start_sec=start_sec, duration_sec=duration_sec)
    out_cmd_path.write_text(text, encoding="utf-8")
    rolls = [r for _, r in series]
    return {
        "cmd_path": str(out_cmd_path),
        "source": origin,
        "n_keyframes": len(text.splitlines()),
        "roll_range_deg": (round(min(rolls), 2), round(max(rolls), 2)),
    }


def _smoothstep(u: float) -> float:
    u = max(0.0, min(1.0, u))
    return u * u * (3.0 - 2.0 * u)


def _shortest_delta(a: float, b: float) -> float:
    return (b - a + 180.0) % 360.0 - 180.0


def write_v360_pan_sendcmd(
    keyframes: Sequence,
    out_cmd_path: Path | str,
    step_sec: float = 0.1,
    *,
    target: str = DEFAULT_TARGET,
    roll_fn: Optional[Callable[[float], float]] = None,
) -> Path:
    """Write eased (smoothstep) virtual-camera pan keyframes as a `sendcmd` file.

    `keyframes`: items with `.t/.yaw/.pitch/.roll` attributes (`ReframeKeyframe`) or dicts with those keys.
    Yaw is interpolated along the shortest arc. Each step emits one `yaw`, `pitch`, `roll` command group
    (comma-separated inside one interval). `roll_fn(t)` optionally overrides the roll channel (e.g. gyro series).
    """

    def _get(k, name: str, default: float = 0.0) -> float:
        return float(k.get(name, default) if isinstance(k, dict) else getattr(k, name, default))

    kfs = sorted(((_get(k, "t"), _get(k, "yaw"), _get(k, "pitch"), _get(k, "roll")) for k in keyframes), key=lambda x: x[0])
    out_cmd_path = Path(out_cmd_path)
    out_cmd_path.parent.mkdir(parents=True, exist_ok=True)
    if not kfs:
        out_cmd_path.write_text("", encoding="utf-8")
        return out_cmd_path
    step_sec = max(0.01, float(step_sec))

    def _pose(t: float) -> tuple[float, float, float]:
        if t <= kfs[0][0]:
            return kfs[0][1:]
        if t >= kfs[-1][0]:
            return kfs[-1][1:]
        for (t0, y0, p0, r0), (t1, y1, p1, r1) in zip(kfs, kfs[1:]):
            if t0 <= t <= t1:
                e = _smoothstep((t - t0) / max(1e-9, t1 - t0))
                yaw = y0 + _shortest_delta(y0, y1) * e
                yaw = (yaw + 180.0) % 360.0 - 180.0
                return yaw, p0 + (p1 - p0) * e, r0 + (r1 - r0) * e
        return kfs[-1][1:]

    t_end = kfs[-1][0]
    n_steps = int(math.ceil((t_end - kfs[0][0]) / step_sec)) + 1
    lines: list[str] = []
    for i in range(n_steps):
        t = min(kfs[0][0] + i * step_sec, t_end)
        yaw, pitch, roll = _pose(t)
        if roll_fn is not None:
            roll = float(roll_fn(t))
        lines.append(
            f"{t:.3f} {target} yaw {yaw:.3f}, {target} pitch {max(-90.0, min(90.0, pitch)):.3f}, "
            f"{target} roll {clamp_roll_deg(roll):.3f};"
        )
        if t >= t_end:
            break
    out_cmd_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_cmd_path
