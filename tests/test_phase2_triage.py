"""Phase 2 Automated Test Suite: Shot Segmentation, VQA Quarantine & Contact Sheets."""

from __future__ import annotations

import subprocess
from pathlib import Path

from vidx.core.schemas import AspectPreset, FlatManifest, FlatStream, ReframeRecipe
from vidx.m02_triage.triage import detect_shot_boundaries, run_triage_pipeline


def _create_multi_scene_video(out_path: Path) -> None:
    """Create a 9s video with 3 distinct 3s segments:
    - 0-3s: sharp colorful testsrc (KEEP)
    - 3-6s: pure black obstructed frames (QUARANTINE: black_or_obstructed)
    - 6-9s: sharp colorful smptebars (KEEP)
    """
    cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "lavfi",
        "-i",
        "testsrc=duration=3:size=640x360:rate=24",
        "-f",
        "lavfi",
        "-i",
        "color=c=black:s=640x360:d=3:r=24",
        "-f",
        "lavfi",
        "-i",
        "smptebars=duration=3:size=640x360:rate=24",
        "-filter_complex",
        "[0:v][1:v][2:v]concat=n=3:v=1:a=0[v]",
        "-map",
        "[v]",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        str(out_path),
    ]
    subprocess.run(cmd, check=True, capture_output=True)


def test_phase2_cut_detection_and_quarantine(tmp_path: Path) -> None:
    clip = tmp_path / "multi_scene.mp4"
    _create_multi_scene_video(clip)

    # Verify cut boundaries detect ~3s and ~6s cuts
    spans = detect_shot_boundaries(clip, scan_fps=4.0, cut_threshold=0.35, min_shot_sec=1.5, max_shot_sec=10.0)
    assert len(spans) == 3
    assert abs(spans[0][1] - 3.0) <= 0.5
    assert abs(spans[1][1] - 6.0) <= 0.5

    # Run full Phase 2 triage pipeline
    flat_manifest = FlatManifest(
        project="triage_test",
        flat_streams=[
            FlatStream(
                stream_id="fs_test_01",
                parent_asset_id="a_test",
                sync_group_id="sg_test",
                time_window=(0.0, 9.0),
                view_role="front_pov",
                aspect=AspectPreset.LANDSCAPE_16_9,
                width=640,
                height=360,
                fps=24.0,
                flat_video_path=str(clip),
                reframe_recipe=ReframeRecipe(mode="passthrough_flat"),
            )
        ],
    )

    triage_manifest = run_triage_pipeline(flat_manifest, tmp_path / "proj")
    kept = [s for s in triage_manifest.shots if s.status == "kept"]
    quar = [s for s in triage_manifest.shots if s.status == "quarantined"]

    assert len(kept) == 2
    assert len(quar) == 1
    assert quar[0].quarantine_reason == "black_or_obstructed"
    assert len(triage_manifest.kept_contact_sheets) == 1
    assert Path(triage_manifest.kept_contact_sheets[0]).exists()
    assert triage_manifest.quarantine_contact_sheet is not None
    assert Path(triage_manifest.quarantine_contact_sheet).exists()
