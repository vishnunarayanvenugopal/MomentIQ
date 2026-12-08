"""Phase 1 Automated Test Suite: Generic Ingest + 360 Multi-View Flat Extraction.

Runs 100% offline ($0 cost) using synthetic 360 equirectangular & standard flat fixtures.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import cv2
import numpy as np
import pytest

from vidx.core.schemas import AspectPreset, ProjectionType
from vidx.m01_ingest.ingest import discover_local_assets, ingest_directory, probe_media
from vidx.m01_reframe.reframe import circular_yaw_distance, run_reframe_pipeline


def _create_synthetic_360_equirect_video(out_path: Path, duration_sec: float = 6.0, fps: int = 10) -> None:
    """Create a 1280x640 equirectangular 360 MP4 with:
    - Rich colorful checkerboard/text at yaw=0 (center x=640) -> Front POV
    - Rich colorful pattern at yaw=180 (edges x=0 & x=1280) -> Rear Selfie
    - Solid black 'blocked mount' at yaw=+55..+125 (right hemisphere)
    """
    w, h = 1280, 640
    img = np.zeros((h, w, 3), dtype=np.uint8)

    # Helper to paint a rich high-entropy colorful patch at equirect x-range
    def paint_rich_zone(x_start: int, x_end: int, label: str, base_bgr: tuple[int, int, int]) -> None:
        for y in range(40, h - 40, 32):
            for x in range(x_start, x_end, 32):
                color = (
                    (base_bgr[0] + (x * 7) % 120) % 255,
                    (base_bgr[1] + (y * 11) % 120) % 255,
                    (base_bgr[2] + ((x + y) * 5) % 120) % 255,
                )
                cv2.rectangle(img, (x, y), (min(x + 28, x_end), min(y + 28, h - 40)), color, -1)
        cv2.putText(img, label, (x_start + 20, h // 2), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 3)

    # Equirectangular x mapping: x=640 is yaw=0 (Front), x=0/1280 is yaw=+/-180 (Rear)
    paint_rich_zone(590, 690, "FRONT_POV", (40, 160, 220))
    paint_rich_zone(0, 80, "REAR_A", (200, 80, 180))
    paint_rich_zone(1200, 1280, "REAR_B", (200, 80, 180))
    # Leave x=690..1200 (yaw +14..+157, front_right & rear_right) solid black = blocked mount!

    png_path = out_path.with_suffix(".png")
    cv2.imwrite(str(png_path), img)

    cmd = [
        "ffmpeg",
        "-y",
        "-loop",
        "1",
        "-i",
        str(png_path),
        "-t",
        f"{duration_sec}",
        "-r",
        str(fps),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        str(out_path),
    ]
    subprocess.run(cmd, check=True, capture_output=True)
    png_path.unlink(missing_ok=True)


def _create_synthetic_flat_video(out_path: Path, duration_sec: float = 4.0) -> None:
    cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"testsrc=duration={duration_sec}:size=1280x720:rate=24",
        "-f",
        "lavfi",
        "-i",
        f"sine=frequency=440:duration={duration_sec}",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        str(out_path),
    ]
    subprocess.run(cmd, check=True, capture_output=True)


def test_circular_yaw_distance() -> None:
    assert circular_yaw_distance(0.0, 180.0) == 180.0
    assert circular_yaw_distance(-170.0, 170.0) == 20.0
    assert circular_yaw_distance(-55.0, 55.0) == 110.0


def test_insta360_insv_lrv_pairing(tmp_path: Path) -> None:
    insv = tmp_path / "VID_20261201_071500_00_004.insv"
    lrv = tmp_path / "VID_20261201_071500_10_004.lrv"
    flat = tmp_path / "phone_clip.mp4"
    insv.write_bytes(b"fake_insv")
    lrv.write_bytes(b"fake_lrv")
    flat.write_bytes(b"fake_flat")

    paired = discover_local_assets(tmp_path)
    assert len(paired) == 2
    by_name = {p.name: proxy for p, proxy in paired}
    assert by_name[insv.name] == lrv
    assert by_name[flat.name] is None


def test_phase1_multiview_360_and_flat_passthrough(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    proj_dir = tmp_path / "project"

    # 1. Synthetic 360 equirectangular clip (named with _360 so projection auto-detects)
    clip_360 = raw_dir / "bike_ride_360.mp4"
    _create_synthetic_360_equirect_video(clip_360, duration_sec=6.0)

    # 2. Synthetic standard flat clip (proving generic passthrough)
    clip_flat = raw_dir / "phone_talk.mp4"
    _create_synthetic_flat_video(clip_flat, duration_sec=4.0)

    # Run Phase 1A Ingest twice to verify idempotency
    m1 = ingest_directory(raw_dir, proj_dir, "test_trip")
    m2 = ingest_directory(raw_dir, proj_dir, "test_trip")
    assert len(m1.assets) == 2
    assert [a.asset_id for a in m1.assets] == [a.asset_id for a in m2.assets]

    by_name = {a.filename: a for a in m1.assets}
    assert by_name["bike_ride_360.mp4"].projection_type == ProjectionType.EQUIRECTANGULAR_360
    assert by_name["phone_talk.mp4"].projection_type == ProjectionType.STANDARD_RECTILINEAR

    # Run Phase 1B Reframe in BOTH 16:9 and native spherical 9:16
    flat_manifest = run_reframe_pipeline(
        m1,
        proj_dir,
        aspects=[AspectPreset.LANDSCAPE_16_9, AspectPreset.VERTICAL_9_16],
    )

    # Verify flat passthrough emitted 1 stream
    flat_asset_id = by_name["phone_talk.mp4"].asset_id
    passthrough_streams = [s for s in flat_manifest.flat_streams if s.parent_asset_id == flat_asset_id]
    assert len(passthrough_streams) == 1
    assert passthrough_streams[0].view_role == "passthrough_flat"
    assert Path(passthrough_streams[0].flat_video_path).exists()

    # Verify 360 clip discovered MULTIPLE simultaneous good views (front_pov AND rear_selfie)
    # while rejecting the solid black blocked mount angles (front_right / rear_right)
    asset_360_id = by_name["bike_ride_360.mp4"].asset_id
    streams_360 = [s for s in flat_manifest.flat_streams if s.parent_asset_id == asset_360_id]
    roles_360 = {s.view_role for s in streams_360}
    assert "front_pov" in roles_360
    assert "rear_selfie" in roles_360
    assert "front_right" not in roles_360
    assert "rear_right" not in roles_360

    # All sibling views share the exact same sync_group_id
    assert len({s.sync_group_id for s in streams_360}) == 1

    # Both 16:9 and native 9:16 extracted & readable by ffprobe
    aspects_360 = {s.aspect for s in streams_360}
    assert aspects_360 == {AspectPreset.LANDSCAPE_16_9, AspectPreset.VERTICAL_9_16}
    for s in streams_360:
        p = Path(s.flat_video_path)
        assert p.exists() and p.stat().st_size > 1000
        info = probe_media(p)
        v0 = [st for st in info["streams"] if st["codec_type"] == "video"][0]
        assert int(v0["width"]) == s.width
        assert int(v0["height"]) == s.height

    # Compass audit sheet generated
    assert asset_360_id in flat_manifest.compass_audit_sheets
    assert Path(flat_manifest.compass_audit_sheets[asset_360_id]).exists()
