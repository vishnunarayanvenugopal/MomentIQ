"""Module 01A: Generic media ingestion, projection auto-detection, and metadata extraction."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import time
from pathlib import Path
from typing import Iterable, Optional

from vidx.core.cost_ledger import log_cost
from vidx.core.schemas import IngestManifest, ProjectionType, SourceAsset
from vidx.m01_ingest.telemetry import extract_asset_telemetry

VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".insv", ".lrv", ".m4v", ".avi", ".webm"}
AUDIO_EXTENSIONS = {".wav", ".mp3", ".m4a", ".aac", ".flac"}


def compute_asset_id(file_path: Path) -> str:
    """Fast deterministic content fingerprint (size + first/last 1MB SHA-256)."""
    stat = file_path.stat()
    h = hashlib.sha256()
    h.update(str(stat.st_size).encode("utf-8"))
    chunk_size = 1024 * 1024
    with file_path.open("rb") as f:
        h.update(f.read(chunk_size))
        if stat.st_size > chunk_size * 2:
            f.seek(stat.st_size - chunk_size)
            h.update(f.read(chunk_size))
    return f"a_{h.hexdigest()[:10]}"


def _parse_fps(rate_str: str) -> float:
    if not rate_str or rate_str == "0/0":
        return 0.0
    if "/" in rate_str:
        num, den = rate_str.split("/", 1)
        den_f = float(den)
        return round(float(num) / den_f, 3) if den_f else 0.0
    return round(float(rate_str), 3)


def _parse_iso6709(location_str: str) -> tuple[Optional[float], Optional[float]]:
    """Parse QuickTime ISO6709 location string like +37.3346-122.0090+004.35/."""
    match = re.match(r"([+-]\d+(?:\.\d+)?)([+-]\d+(?:\.\d+)?)", location_str.strip())
    if not match:
        return None, None
    try:
        return float(match.group(1)), float(match.group(2))
    except ValueError:
        return None, None


def probe_media(file_path: Path) -> dict:
    """Run ffprobe and return parsed JSON metadata."""
    cmd = [
        "ffprobe",
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(file_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0 or not res.stdout.strip():
        return {}
    try:
        return json.loads(res.stdout)
    except json.JSONDecodeError:
        return {}


def detect_projection_type(file_path: Path, probe_data: dict) -> ProjectionType:
    """Generic container & spherical/dual-fisheye projection auto-detector."""
    if not probe_data:
        return ProjectionType.CORRUPT

    streams = probe_data.get("streams", [])
    video_streams = [s for s in streams if s.get("codec_type") == "video"]
    audio_streams = [s for s in streams if s.get("codec_type") == "audio"]

    if not video_streams:
        return ProjectionType.AUDIO_ONLY if audio_streams else ProjectionType.CORRUPT

    suffix = file_path.suffix.lower()
    v0 = video_streams[0]
    w = int(v0.get("width", 0) or 0)
    h = int(v0.get("height", 0) or 0)

    # Check spherical side_data or metadata tags (standard 360 MP4 / YouTube 360 / equirectangular)
    for s in video_streams:
        for sd in s.get("side_data_list", []):
            sd_type = str(sd.get("side_data_type", "")).lower()
            if "spherical" in sd_type:
                return ProjectionType.EQUIRECTANGULAR_360

    # Insta360 .insv / .lrv detection
    if suffix in {".insv", ".lrv"}:
        if len(video_streams) >= 2:
            return ProjectionType.DFISHEYE_DUAL_STREAM
        # Single-stream dual-fisheye (side-by-side 2:1)
        if w > 0 and h > 0 and abs((w / h) - 2.0) < 0.15:
            return ProjectionType.DFISHEYE_SINGLE_STREAM
        return ProjectionType.DFISHEYE_SINGLE_STREAM

    # Equirectangular 360 heuristic via filename or explicit 2:1 spherical tag
    tags = {k.lower(): str(v).lower() for k, v in (probe_data.get("format", {}).get("tags", {}) or {}).items()}
    if "360" in file_path.stem.lower() and w > 0 and h > 0 and abs((w / h) - 2.0) < 0.1:
        return ProjectionType.EQUIRECTANGULAR_360
    if "insta360" in tags.get("make", "") or "insta360" in tags.get("encoder", ""):
        if w > 0 and h > 0 and abs((w / h) - 2.0) < 0.1:
            return ProjectionType.EQUIRECTANGULAR_360

    return ProjectionType.STANDARD_RECTILINEAR


def _pair_insta360_key(file_path: Path) -> Optional[str]:
    """Extract canonical pairing key for Insta360 {VID,LRV}_YYYYMMDD_HHMMSS_XX_NNN.{insv,lrv}."""
    m = re.match(r"^(?:VID|LRV)_(\d{8}_\d{6})_\d{2}_(\d+)$", file_path.stem, re.IGNORECASE)
    if m:
        return f"{m.group(1)}_{m.group(2)}".lower()
    return None


def discover_local_assets(input_dir: Path) -> list[tuple[Path, Optional[Path]]]:
    """Discover media files and automatically pair Insta360 .insv masters with .lrv proxies.

    Returns list of (primary_path, optional_proxy_path).
    """
    all_files = sorted(
        p for p in input_dir.rglob("*") if p.is_file() and p.suffix.lower() in (VIDEO_EXTENSIONS | AUDIO_EXTENSIONS)
    )

    lrv_by_key: dict[str, Path] = {}
    insv_by_key: dict[str, list[Path]] = {}
    others: list[Path] = []

    for p in all_files:
        key = _pair_insta360_key(p)
        if p.suffix.lower() == ".lrv" and key:
            lrv_by_key[key] = p
        elif p.suffix.lower() == ".insv" and key:
            insv_by_key.setdefault(key, []).append(p)
        else:
            others.append(p)

    paired: list[tuple[Path, Optional[Path]]] = []
    used_lrv_keys: set[str] = set()

    for key, insv_list in sorted(insv_by_key.items()):
        # Pick the primary lens/master file (_00_) if both _00_ and _10_ exist
        insv_list.sort(key=lambda x: x.name)
        primary = insv_list[0]
        proxy = lrv_by_key.get(key)
        if proxy:
            used_lrv_keys.add(key)
        paired.append((primary, proxy))

    # Standalone .lrv files (e.g. proxy-only download from Google Drive!)
    for key, lrv_path in sorted(lrv_by_key.items()):
        if key not in used_lrv_keys:
            paired.append((lrv_path, lrv_path))

    for p in others:
        paired.append((p, None))

    return paired


def ingest_directory(
    input_dir: Path,
    project_dir: Path,
    project_name: str,
) -> IngestManifest:
    """Ingest all media in a local directory into 00_ingest/manifest.json."""
    t0 = time.perf_counter()
    ingest_dir = project_dir / "00_ingest"
    ingest_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = ingest_dir / "manifest.json"
    ledger_path = project_dir / "cost_ledger.jsonl"

    # Load existing manifest for idempotent caching by asset_id
    existing_by_id: dict[str, SourceAsset] = {}
    if manifest_path.exists():
        prev = IngestManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
        existing_by_id = {a.asset_id: a for a in prev.assets}

    discovered = discover_local_assets(input_dir)
    assets: list[SourceAsset] = []

    for primary_path, proxy_path in discovered:
        asset_id = compute_asset_id(primary_path)
        if asset_id in existing_by_id:
            assets.append(existing_by_id[asset_id])
            continue

        # Probe proxy if available and primary is huge, else probe primary
        probe_target = proxy_path if (proxy_path and proxy_path.exists() and primary_path == proxy_path) else primary_path
        probe_data = probe_media(probe_target)
        proj = detect_projection_type(probe_target, probe_data)

        streams = probe_data.get("streams", [])
        v_streams = [s for s in streams if s.get("codec_type") == "video"]
        a_streams = [s for s in streams if s.get("codec_type") == "audio"]
        fmt = probe_data.get("format", {})
        tags = fmt.get("tags", {}) or {}

        w = int(v_streams[0].get("width", 0) or 0) if v_streams else 0
        h = int(v_streams[0].get("height", 0) or 0) if v_streams else 0
        fps = _parse_fps(v_streams[0].get("r_frame_rate", "0/0")) if v_streams else 0.0
        duration = float(fmt.get("duration", 0.0) or 0.0)

        loc_str = tags.get("com.apple.quicktime.location.ISO6709") or tags.get("location") or ""
        gps_lat, gps_lon = _parse_iso6709(loc_str) if loc_str else (None, None)
        telem = extract_asset_telemetry(
            probe_target,
            filename=primary_path.name,
            iso_gps_lat=gps_lat,
            iso_gps_lon=gps_lon,
        )
        if gps_lat is None and telem.gps_lat is not None:
            gps_lat, gps_lon = telem.gps_lat, telem.gps_lon

        asset = SourceAsset(
            asset_id=asset_id,
            source_uri=f"local://{primary_path.resolve()}",
            local_path=str(primary_path.resolve()),
            proxy_source_uri=f"local://{proxy_path.resolve()}" if proxy_path else None,
            proxy_local_path=str(proxy_path.resolve()) if proxy_path else None,
            filename=primary_path.name,
            file_size_bytes=primary_path.stat().st_size,
            projection_type=proj,
            width=w,
            height=h,
            fps=fps,
            duration_sec=round(duration, 3),
            video_streams=len(v_streams),
            audio_streams=len(a_streams),
            creation_time=tags.get("creation_time"),
            gps_lat=gps_lat,
            gps_lon=gps_lon,
            has_imu_telemetry=bool(telem.trailer_records_present) or proj in {ProjectionType.DFISHEYE_DUAL_STREAM, ProjectionType.DFISHEYE_SINGLE_STREAM},
            device_make=tags.get("com.apple.quicktime.make") or tags.get("make"),
            device_model=tags.get("com.apple.quicktime.model") or tags.get("model"),
            error="Corrupt or unreadable media container" if proj == ProjectionType.CORRUPT else None,
            telemetry=telem,
        )
        assets.append(asset)

    manifest = IngestManifest(project=project_name, assets=assets)
    manifest_path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")

    log_cost(
        ledger_path,
        stage="m01a_ingest",
        provider="local_ffprobe",
        operation="ingest_directory",
        wall_sec=time.perf_counter() - t0,
        metadata={"asset_count": len(assets)},
    )
    return manifest
