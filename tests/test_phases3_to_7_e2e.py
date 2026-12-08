"""End-to-End Automated Test Suite for Phases 3 -> 4 -> 5 -> 6 -> 7."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from vidx.core.schemas import AspectPreset, EditPlan, FlatManifest, FlatStream, ReframeRecipe, TimelineClip
from vidx.m02_triage.triage import run_triage_pipeline
from vidx.m03_intel.intel import run_intel_pipeline
from vidx.m04_director.director import compile_edit_plan, generate_story_deck, validate_edit_plan
from vidx.m05_audio.audio import run_audio_pipeline
from vidx.m06_render.render import run_render_pipeline
from vidx.m07_verify.verify import run_verify_pipeline, write_end_to_end_evaluation_report


def _make_clip(path: Path, src: str, dur: float = 6.0) -> None:
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"{src}=duration={dur}:size=640x360:rate=30",
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency=330:duration={dur}",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            str(path),
        ],
        check=True,
        capture_output=True,
    )


def test_director_validator_catches_bad_plan() -> None:
    bad_plan = EditPlan(
        project="bad",
        plan_id="bad_01",
        story_id="s1",
        title="Bad",
        format_preset="insta_reel_9x16",
        width=720,
        height=1280,
        clips=[
            TimelineClip(
                segment_id="seg_01",
                shot_id="s_9999",
                stream_id="fs_1",
                sync_group_id="sg_1",
                view_role="front_pov",
                source_path="/nonexistent/file.mp4",
                in_sec=5.0,
                out_sec=4.0,
                transition_out="xfade_fade",
                transition_dur_sec=0.5,
            )
        ],
    )
    errs = validate_edit_plan(bad_plan)
    assert len(errs) >= 2


def test_phases_3_to_7_full_e2e(tmp_path: Path) -> None:
    c1 = tmp_path / "front.mp4"
    c2 = tmp_path / "rider.mp4"
    _make_clip(c1, "testsrc", dur=6.0)
    _make_clip(c2, "smptebars", dur=6.0)

    proj = tmp_path / "e2e_proj"
    flat_manifest = FlatManifest(
        project="e2e_proj",
        flat_streams=[
            FlatStream(
                stream_id="fs_front",
                parent_asset_id="a_1",
                sync_group_id="sg_1",
                time_window=(0.0, 6.0),
                view_role="front_pov",
                aspect=AspectPreset.LANDSCAPE_16_9,
                width=640,
                height=360,
                fps=30.0,
                flat_video_path=str(c1),
                reframe_recipe=ReframeRecipe(mode="passthrough_flat"),
            ),
            FlatStream(
                stream_id="fs_rider",
                parent_asset_id="a_1",
                sync_group_id="sg_1",
                time_window=(0.0, 6.0),
                view_role="rear_selfie",
                aspect=AspectPreset.LANDSCAPE_16_9,
                width=640,
                height=360,
                fps=30.0,
                flat_video_path=str(c2),
                reframe_recipe=ReframeRecipe(mode="passthrough_flat"),
            ),
        ],
    )

    triage = run_triage_pipeline(flat_manifest, proj)
    intel = run_intel_pipeline(flat_manifest, triage, proj)
    assert len(intel.shots) >= 2

    deck = generate_story_deck(intel, "Test E2E ride story", proj)
    assert len(deck.cards) == 2

    # Compile, master audio, render, and verify the 16:9 Vlog card
    plan = compile_edit_plan(flat_manifest, intel, deck.cards[1], proj)
    audio_rep = run_audio_pipeline(plan, proj)
    assert Path(audio_rep.master_audio_path).exists()
    assert -15.5 <= audio_rep.integrated_lufs <= -12.5

    render_out = run_render_pipeline(plan, proj, master_audio_path=Path(audio_rep.master_audio_path))
    assert Path(render_out.video_path).exists()
    otio_data = json.loads(Path(render_out.otio_path).read_text(encoding="utf-8"))
    assert otio_data["OTIO_SCHEMA"] == "Timeline.1"

    vrep = run_verify_pipeline(plan, render_out, proj)
    assert vrep.passed, f"Unexpected QA defects: {vrep.defects}"
    assert Path(vrep.cut_verify_sheet_path).exists()

    eval_md = write_end_to_end_evaluation_report(proj, [vrep])
    assert eval_md.exists()


def test_voice_priority_skips_auto_vo_and_ducks_music(tmp_path: Path) -> None:
    """When original speech is present, preserve original voice (0 auto-VO) and sidechain-duck music."""
    from vidx.m05_audio.music_gen import ensure_default_music_track

    spoken_clip = tmp_path / "spoken.mp4"
    _make_clip(spoken_clip, "testsrc", dur=4.0)
    music_wav = ensure_default_music_track(tmp_path / "music.wav", duration_sec=10.0, bpm=108.0)

    plan = EditPlan(
        project="vox_prio",
        plan_id="plan_vox_prio",
        story_id="s_vox",
        title="Voice Priority Test",
        format_preset="youtube_vlog_16x9",
        width=640,
        height=360,
        music_track_path=str(music_wav),
        enable_auto_vo_when_silent=True,
        clips=[
            TimelineClip(
                segment_id="seg_01",
                shot_id="s_0001",
                stream_id="fs_1",
                sync_group_id="sg_1",
                view_role="front_pov",
                source_path=str(spoken_clip),
                in_sec=0.0,
                out_sec=3.5,
                has_original_speech=True,
                voiceover_text="Should NEVER be synthesized when has_original_speech is True",
                audio_mode="dialogue",
                transition_out="cut",
                transition_dur_sec=0.0,
            )
        ],
    )
    rep = run_audio_pipeline(plan, tmp_path / "proj")
    assert rep.dialogue_segments == 1
    assert rep.auto_vo_segments == 0
    assert rep.music_ducked is True
    assert -15.5 <= rep.integrated_lufs <= -12.5
