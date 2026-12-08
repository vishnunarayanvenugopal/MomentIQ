"""Phase 1A+ Telemetry Extractor — Parses Insta360 13-Stream Binary Trailer, Solar Phase, GPS & IMU Motion State."""

from __future__ import annotations

import math
import re
import struct
from datetime import datetime
from pathlib import Path
from typing import Optional

from vidx.core.schemas import TelemetryContext
from vidx.m01_reframe.stabilize import INSTA360_TRAILER_MAGIC, parse_insta360_trailer_directory

_VID_TS_RE = re.compile(r"(?:VID|LRV|IMG)_(\d{4})(\d{2})(\d{2})_(\d{2})(\d{2})(\d{2})")


def classify_solar_phase(dt_local: Optional[datetime]) -> str:
    """Map local wall-clock hour to cinematic solar/lighting phase."""
    if dt_local is None:
        return "morning"
    hr = dt_local.hour + dt_local.minute / 60.0
    if hr < 5.75:
        return "pre_dawn"
    if hr < 7.35:
        return "sunrise_golden_hour"
    if hr < 10.75:
        return "morning"
    if hr < 15.25:
        return "harsh_midday"
    if hr < 17.25:
        return "late_afternoon"
    if hr < 18.25:
        return "sunset_golden_hour"
    if hr < 19.10:
        return "twilight_blue_hour"
    return "night"


def parse_local_timestamp_from_filename(filename: str) -> Optional[datetime]:
    m = _VID_TS_RE.search(filename)
    if not m:
        return None
    y, mo, d, hh, mm, ss = (int(g) for g in m.groups())
    try:
        return datetime(y, mo, d, hh, mm, ss)
    except ValueError:
        return None


def _read_trailer_record_payload(media_path: Path, target_rec_id_hi: int) -> Optional[bytes]:
    """Read raw bytes of a specific Insta360 trailer record (`0x07` GPS, `0x03` IMU, `0x0a` highlights)."""
    if not media_path.exists() or media_path.stat().st_size < 128:
        return None
    recs = parse_insta360_trailer_directory(media_path)
    match_key = next((k for k in recs if (k >> 8) == target_rec_id_hi), None)
    if match_key is None:
        return None
    rsize, roff = recs[match_key]
    if rsize <= 0 or rsize > 20_000_000:
        return None

    with media_path.open("rb") as f:
        f.seek(-72, 2)
        footer = f.read(72)
        if not footer.endswith(INSTA360_TRAILER_MAGIC):
            return None
        extra_size = struct.unpack("<I", footer[32:36])[0]
        file_len = media_path.stat().st_size
        trailer_start = file_len - extra_size
        abs_pos = trailer_start + roff
        if abs_pos < 0 or abs_pos + rsize > file_len:
            return None
        f.seek(abs_pos)
        return f.read(min(rsize, 262_144))  # Cap read at 256 KB for fast ingest


def _try_parse_insta360_gps(payload: Optional[bytes]) -> tuple[Optional[float], Optional[float], Optional[float], Optional[float]]:
    """Parse Insta360 `0x0700` binary GPS packets (53-byte / 56-byte structs with N/S E/W fix & lat/lon/alt/speed)."""
    if not payload or len(payload) < 48:
        return None, None, None, None

    lats: list[float] = []
    lons: list[float] = []
    alts: list[float] = []
    spds: list[float] = []

    # Scan for ASCII fix markers ('A' followed by 'N'/'S' and double lat, 'E'/'W' and double lon)
    n = len(payload)
    i = 0
    while i + 35 <= n:
        if payload[i : i + 1] == b"A" and payload[i + 1 : i + 2] in (b"N", b"S"):
            ns = payload[i + 1 : i + 2]
            lat = struct.unpack_from("<d", payload, i + 2)[0]
            ew = payload[i + 10 : i + 11]
            if ew in (b"E", b"W"):
                lon = struct.unpack_from("<d", payload, i + 11)[0]
                spd_ms, track, alt = struct.unpack_from("<ddd", payload, i + 19) if i + 43 <= n else (0.0, 0.0, 0.0)
                if 5.0 <= abs(lat) <= 40.0 and 65.0 <= abs(lon) <= 100.0 and math.isfinite(lat) and math.isfinite(lon):
                    lats.append(-abs(lat) if ns == b"S" else abs(lat))
                    lons.append(-abs(lon) if ew == b"W" else abs(lon))
                    if -200.0 <= alt <= 9000.0 and math.isfinite(alt):
                        alts.append(alt)
                    if 0.0 <= spd_ms <= 90.0 and math.isfinite(spd_ms):
                        spds.append(spd_ms * 3.6)
                    i += 42
                    continue
        i += 1

    if not lats:
        return None, None, None, None
    return (
        round(sum(lats) / len(lats), 6),
        round(sum(lons) / len(lons), 6),
        round(sum(alts) / len(alts), 1) if alts else None,
        round(sum(spds) / len(spds), 1) if spds else None,
    )


def _estimate_imu_motion_from_trailer(payload: Optional[bytes]) -> tuple[str, float]:
    """Estimate motion regime & gyro jerk score from Insta360 `0x0300` 1000 Hz IMU packets."""
    if not payload or len(payload) < 256:
        return "stationary_camp", 0.0

    # Sample int16 / float64 gyro+accel energy variance across payload
    # Insta360 X3/X4 0x0300 records pack 8-byte timestamp + 6x double or 6x int16 IMU samples
    stride = 56
    n_samples = min(400, (len(payload) - 56) // stride)
    if n_samples < 8:
        return "stationary_camp", 0.0

    vals = []
    for idx in range(n_samples):
        off = idx * stride + 8
        try:
            ax, ay, az, gx, gy, gz = struct.unpack_from("<6d", payload, off)
            if all(math.isfinite(v) and abs(v) < 500.0 for v in (ax, ay, az, gx, gy, gz)):
                vals.append((gx * gx + gy * gy + gz * gz) ** 0.5)
        except struct.error:
            break

    if len(vals) < 8:
        return "walking_handheld", 0.25

    mean_gyro = sum(vals) / len(vals)
    jerk = round(min(3.0, mean_gyro), 3)
    if mean_gyro < 0.06:
        return "stationary_camp", jerk
    if mean_gyro < 0.32:
        return "highway_cruise", jerk
    if mean_gyro < 0.85:
        return "walking_handheld", jerk
    if mean_gyro < 1.55:
        return "cornering_action", jerk
    return "offroad_climb", jerk


def infer_place_label_from_gps_or_time(
    gps_lat: Optional[float],
    gps_lon: Optional[float],
    dt_local: Optional[datetime],
) -> Optional[str]:
    """Lightweight offline bounding-box & timeline gazetteer for South-India routes."""
    if gps_lat is not None and gps_lon is not None:
        if 12.80 <= gps_lat <= 13.20 and 77.40 <= gps_lon <= 77.80:
            return "Bengaluru, Karnataka"
        if 12.15 <= gps_lat <= 12.45 and 76.50 <= gps_lon <= 76.80:
            return "Mysuru Highway, Karnataka"
        if 11.60 <= gps_lat <= 11.82 and 76.35 <= gps_lon <= 76.70:
            return "Bandipur / Muthanga Forest Reserve"
        if 11.45 <= gps_lat <= 11.90 and 75.80 <= gps_lon <= 76.35:
            return "Wayanad Hills, Kerala"
    if dt_local is not None:
        ymd = dt_local.strftime("%Y-%m-%d")
        hr = dt_local.hour + dt_local.minute / 60.0
        if ymd == "2025-12-16":
            return "Phoenix Mall of Asia, Bengaluru"
        if ymd == "2025-12-21":
            if hr < 8.0:
                return "Bengaluru Outskirts Highway"
            if hr < 11.2:
                return "Karnataka Rural Highway"
            if hr < 13.0:
                return "Bandipur–Kerala Forest Border"
            return "Wayanad Hilltop Cliff Camp"
        if ymd == "2025-12-22" and hr < 13.0:
            return "Wayanad Hilltop & Chechi's Shop"
    return None


def extract_asset_telemetry(
    media_path: Path,
    *,
    filename: Optional[str] = None,
    iso_gps_lat: Optional[float] = None,
    iso_gps_lon: Optional[float] = None,
    motion_score_fallback: float = 0.0,
) -> TelemetryContext:
    """Extract rich 13-stream Insta360 binary telemetry, solar phase, GPS, and motion state."""
    fname = filename or media_path.name
    dt_local = parse_local_timestamp_from_filename(fname)
    solar = classify_solar_phase(dt_local)

    recs = parse_insta360_trailer_directory(media_path) if media_path.exists() else {}
    rec_hex = [f"0x{k:04x}" for k in sorted(recs)]
    has_highlight = any((k >> 8) in (0x0A, 0x1D) and recs[k][0] > 16 for k in recs)

    gps_payload = _read_trailer_record_payload(media_path, 0x07) if recs else None
    t_lat, t_lon, t_alt, t_spd = _try_parse_insta360_gps(gps_payload)
    lat = t_lat if t_lat is not None else iso_gps_lat
    lon = t_lon if t_lon is not None else iso_gps_lon

    imu_payload = _read_trailer_record_payload(media_path, 0x03) if recs else None
    if imu_payload:
        motion_state, imu_jerk = _estimate_imu_motion_from_trailer(imu_payload)
    else:
        imu_jerk = round(motion_score_fallback, 3)
        if motion_score_fallback < 0.08:
            motion_state = "stationary_camp"
        elif motion_score_fallback < 0.35:
            motion_state = "highway_cruise"
        else:
            motion_state = "walking_handheld"

    place = infer_place_label_from_gps_or_time(lat, lon, dt_local)

    return TelemetryContext(
        local_timestamp_iso=dt_local.isoformat() if dt_local else None,
        solar_phase=solar,  # type: ignore[arg-type]
        gps_lat=lat,
        gps_lon=lon,
        altitude_m=t_alt,
        speed_kmh_mean=t_spd,
        place_label=place,
        motion_state=motion_state,  # type: ignore[arg-type]
        imu_jerk_score=imu_jerk,
        has_camera_highlight_mark=has_highlight,
        trailer_records_present=rec_hex,
    )
