"""Unit tests for v0.8 Story Essence Anomaly Detection, 2.5D Living Memory Cinema, and Route Elevation Topo Map VFX."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import cv2
import numpy as np

from vidx.m01_reframe.reframe import estimate_horizon_roll_deg
from vidx.m03_intel.story_essence import (
    ChapterEssenceArc,
    CreatorStoryBible,
    UnrecordedMemoryBeat,
    detect_episode_anomalies_from_dossier,
    save_creator_story_bible,
)
from vidx.m06_render.memory_cinema import render_living_memory_cutaway_mp4
from vidx.m06_render.vfx import ensure_rendered_vfx_clip


def _make_synthetic_clip_with_audio(mp4_path: Path, width: int = 320, height: int = 180, dur: float = 1.6) -> Path:
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"testsrc=size={width}x{height}:rate=15",
            "-f",
            "lavfi",
            "-i",
            "anullsrc=r=48000:cl=stereo",
            "-t",
            f"{dur:.2f}",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            str(mp4_path),
        ],
        check=True,
        capture_output=True,
    )
    return mp4_path


def test_detect_episode_anomalies_and_story_bible_roundtrip(tmp_path: Path) -> None:
    dossier = {
        "clip_afternoon": {
            "date": "20251221",
            "time": "143000",
            "duration_sec": 30.0,
            "nuggets": [{"english_text": "Looking for an empty place along the road"}],
        },
        "clip_twilight_tent": {
            "date": "20251221",
            "time": "175000",
            "duration_sec": 45.0,
            "nuggets": [{"english_text": "We were stuck and scared after tiger stories near the temple"}],
        },
        "clip_midnight_drama": {
            "date": "20251226",
            "time": "001522",
            "duration_sec": 95.0,
            "nuggets": [{"english_text": f"RIP tomorrow! Record it! line {i}"} for i in range(18)],
        },
    }
    anomalies = detect_episode_anomalies_from_dossier(dossier)
    types = {a["type"] for a in anomalies}
    assert "TWILIGHT_SEARCH_OR_STRANDED_GAP" in types
    assert "HIGH_AROUSAL_DRAMA_OR_MIDNIGHT_CLIMAX" in types

    bible = CreatorStoryBible(
        project="full_bike_trip_film",
        title="Five Summits Unplanned",
        unifying_theme="Overpacked expectations giving way to human warmth and mountain peace",
        youtube_safe_community_mode=True,
        chapters=[
            ChapterEssenceArc(
                chapter_id="ch01",
                title="Overpacked Into Wayanad",
                location_span="Bengaluru -> Wayanad",
                emotional_progression="Excitement -> Panic -> Awe",
                lived_truths=["Carried an axe for Maggi"],
                anchor_clip_keys=["clip_twilight_tent"],
            )
        ],
        unrecorded_memories=[
            UnrecordedMemoryBeat(
                memory_id="mem_01",
                chapter_id="ch05",
                placement_hint="Cold open",
                tone="dark_comedy",
                visual_brief="Insta360 in police station evidence cover",
                narrator_essence="Imagined my camera in a police station cover",
            )
        ],
        detected_episode_anomalies=anomalies,
    )
    out_p = save_creator_story_bible(bible, tmp_path / "bible.json")
    loaded = CreatorStoryBible.model_validate(json.loads(out_p.read_text(encoding="utf-8")))
    assert loaded.youtube_safe_community_mode is True
    assert len(loaded.unrecorded_memories) == 1
    assert len(loaded.detected_episode_anomalies) >= 2


def test_route_elevation_map_vfx_and_living_memory_cutaway(tmp_path: Path) -> None:
    src_mp4 = _make_synthetic_clip_with_audio(tmp_path / "src.mp4", width=640, height=360, dur=1.5)
    res = ensure_rendered_vfx_clip(
        str(src_mp4),
        0.0,
        1.2,
        "route_elevation_map_card",
        {
            "chapter": "CHAPTER 1 | INTO WAYANAD",
            "subtitle": "BENGALURU -> WAYANAD",
            "stat_note": "ZERO (1 AXE)",
        },
        tmp_path / "vfx_cache",
        width=640,
        height=360,
        fps=15.0,
    )
    assert res is not None and res.exists() and res.stat().st_size > 1000

    plate = np.full((360, 640, 3), (45, 70, 95), dtype=np.uint8)
    cv2.circle(plate, (320, 180), 75, (210, 190, 140), -1)
    plate_jpg = tmp_path / "plate.jpg"
    cv2.imwrite(str(plate_jpg), plate)

    mem_mp4 = render_living_memory_cutaway_mp4(
        plate_jpg,
        tmp_path / "mem_cutaway.mp4",
        duration_sec=1.2,
        tone="eerie_suspense",
        stamp_label="OFF-CAMERA MEMORY",
        stamp_sublabel="5:15 PM TEMPLE TRAIL",
        width=640,
        height=360,
        fps=15.0,
    )
    assert mem_mp4.exists() and mem_mp4.stat().st_size > 1000


def test_estimate_horizon_roll_deg_stays_bounded() -> None:
    img = np.zeros((180, 320, 3), dtype=np.uint8)
    img[:90, :] = (230, 180, 130)
    img[90:, :] = (50, 85, 60)
    roll = estimate_horizon_roll_deg(img)
    assert abs(roll) <= 3.5
