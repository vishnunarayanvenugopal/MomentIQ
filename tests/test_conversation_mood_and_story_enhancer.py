"""Tests for Real Conversation Captions, Mood-Matched Background Music, and User Story Outline Enhancer."""

from __future__ import annotations

import subprocess
from pathlib import Path

from vidx.core.schemas import (
    AspectPreset,
    AudioProfile,
    ConversationPhrase,
    EnrichedShot,
    FlatManifest,
    FlatStream,
    MediaIndex,
    ReframeRecipe,
)
from vidx.m03_intel.asr_local import is_genuine_conversation_segment
from vidx.m04_director.director import _is_internal_debug_label, compile_edit_plan
from vidx.m04_director.story_enhancer import enhance_user_story_outline, variant_to_story_card
from vidx.m05_audio.audio import build_kinetic_karaoke_cues, run_audio_pipeline
from vidx.m05_audio.music_gen import select_matching_music_mood
from vidx.m06_render.render import run_render_pipeline


def _make_spoken_test_video(out_mp4: Path, dur: float = 6.0) -> None:
    """Create a deterministic test video carrying a valid AAC audio track (sandbox-safe)."""
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"testsrc=duration={dur}:size=640x360:rate=30",
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency=280:duration={dur}",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            str(out_mp4),
        ],
        check=True,
        capture_output=True,
    )


def test_mood_music_selection_matches_context() -> None:
    mood1, bpm1 = select_matching_music_mood(has_conversation=True, environment_tags=["highway"])
    assert mood1 == "conversational_lofi" and bpm1 == 86.0

    mood2, bpm2 = select_matching_music_mood(has_conversation=False, environment_tags=["christmas_mall_night"])
    assert mood2 == "festive_warm_chill" and bpm2 == 96.0

    mood3, bpm3 = select_matching_music_mood(has_conversation=False, environment_tags=["motorcycle_road"])
    assert mood3 == "highway_ride_pulse" and bpm3 == 108.0


def test_story_enhancer_and_conversation_captions_e2e(tmp_path: Path) -> None:
    vid = tmp_path / "conv_clip.mp4"
    _make_spoken_test_video(vid, dur=6.0)

    proj = tmp_path / "story_proj"
    flat_m = FlatManifest(
        project="story_proj",
        flat_streams=[
            FlatStream(
                stream_id="fs_conv",
                parent_asset_id="a_conv",
                sync_group_id="sg_conv",
                time_window=(0.0, 6.0),
                view_role="front_pov",
                aspect=AspectPreset.LANDSCAPE_16_9,
                width=640,
                height=360,
                fps=30.0,
                flat_video_path=str(vid),
                reframe_recipe=ReframeRecipe(mode="passthrough_flat"),
            )
        ],
    )
    media_idx = MediaIndex(
        project="story_proj",
        shots=[
            EnrichedShot(
                shot_id="s_0001",
                stream_id="fs_conv",
                parent_asset_id="a_conv",
                sync_group_id="sg_conv",
                view_role="front_pov",
                aspect=AspectPreset.LANDSCAPE_16_9,
                start_sec=0.0,
                end_sec=5.5,
                duration_sec=5.5,
                keyframe_path="",
                vqa_overall=0.95,
                motion_score=0.35,
                audio=AudioProfile(
                    regime="SPEECH_PRIMARY",
                    rms_db=-18.0,
                    peak_db=-3.0,
                    speech_ratio=0.85,
                    transcript="Look at those Christmas lights ahead! Let us ride out early tomorrow morning.",
                    phrases=[
                        ConversationPhrase(start_sec=0.2, end_sec=2.4, text="Look at those Christmas lights ahead!"),
                        ConversationPhrase(start_sec=2.5, end_sec=5.0, text="Let us ride out early tomorrow morning."),
                    ],
                ),
                visual_summary="Friends talking under Christmas plaza lights",
                narrative_role="a_roll",
                interest_score=0.96,
            )
        ],
        scene_clusters={"scene_01": ["s_0001"]},
    )

    # 1. Enhance user's rough story outline into 3 distinct options
    rep = enhance_user_story_outline(
        media_idx,
        "Planning our morning motorcycle ride while hanging out with friends under Christmas lights",
        proj,
    )
    assert len(rep.variants) == 3
    assert rep.conversations_found == 1
    assert rep.variants[0].matched_music_mood == "conversational_lofi"

    # 2. Compile Option 1 -> verify kinetic phrase-timed conversation captions + conversational_lofi mood + 0 Auto-VO!
    card = variant_to_story_card(rep.variants[0])
    plan = compile_edit_plan(flat_m, media_idx, card, proj)
    assert plan.music_mood == "conversational_lofi"
    joined_conv_captions = " ".join(c.text for c in plan.captions if c.speaker == "conversation")
    assert "Christmas lights ahead!" in joined_conv_captions
    assert "tomorrow morning." in joined_conv_captions
    assert all(len(c.text.split()) <= 5 for c in plan.captions if c.speaker == "conversation")
    assert all(c.voiceover_text is None for c in plan.clips if c.has_original_speech)

    audio_rep = run_audio_pipeline(plan, proj)
    assert audio_rep.dialogue_segments >= 1
    assert audio_rep.auto_vo_segments == 0
    assert audio_rep.music_ducked is True

    render_out = run_render_pipeline(plan, proj, master_audio_path=Path(audio_rep.master_audio_path))
    assert Path(render_out.video_path).exists()


def test_wind_noise_one_word_rejected_while_real_speech_kept() -> None:
    assert is_genuine_conversation_segment("Oh", no_speech_prob=0.37, avg_logprob=-0.6, duration_sec=2.0) is False
    assert is_genuine_conversation_segment("Uh", no_speech_prob=0.15, avg_logprob=-0.3, duration_sec=0.9) is False
    assert (
        is_genuine_conversation_segment(
            "Look at those Christmas lights ahead!",
            no_speech_prob=0.08,
            avg_logprob=-0.28,
            duration_sec=2.2,
        )
        is True
    )


def test_kinetic_karaoke_caption_chunking_and_zero_debug_labels(tmp_path: Path) -> None:
    cues = build_kinetic_karaoke_cues(
        "The night before the ride, Christmas lights lit up the plaza around us.",
        seg_id="seg_01",
        window_start_sec=0.15,
        spoken_dur_sec=3.8,
        speaker="storyteller",
    )
    assert len(cues) >= 3
    for c in cues:
        assert c.style == "kinetic_karaoke"
        assert 2 <= len(c.text.split()) <= 5
        assert c.highlight_word is not None
        assert not _is_internal_debug_label(c.text)

    # Also verify silent clip plans NEVER leak internal camera role labels into captions
    vid = tmp_path / "silent_clip.mp4"
    _make_spoken_test_video(vid, dur=7.0)
    proj = tmp_path / "silent_proj"
    flat_m = FlatManifest(
        project="silent_proj",
        flat_streams=[
            FlatStream(
                stream_id="fs_sil",
                parent_asset_id="a_sil",
                sync_group_id="sg_sil",
                time_window=(0.0, 7.0),
                view_role="rear_selfie",
                aspect=AspectPreset.LANDSCAPE_16_9,
                width=640,
                height=360,
                fps=30.0,
                flat_video_path=str(vid),
                reframe_recipe=ReframeRecipe(mode="passthrough_flat"),
            )
        ],
    )
    media_idx = MediaIndex(
        project="silent_proj",
        shots=[
            EnrichedShot(
                shot_id="s_0001",
                stream_id="fs_sil",
                parent_asset_id="a_sil",
                sync_group_id="sg_sil",
                view_role="rear_selfie",
                aspect=AspectPreset.LANDSCAPE_16_9,
                start_sec=0.0,
                end_sec=6.5,
                duration_sec=6.5,
                keyframe_path="",
                vqa_overall=0.95,
                motion_score=0.40,
                audio=AudioProfile(regime="SILENT_AMBIENT", rms_db=-24.0, peak_db=-10.0),
                visual_summary="Subject/rider reaction close-up angle",
                narrative_role="reaction",
                interest_score=0.85,
            )
        ],
        scene_clusters={"scene_01": ["s_0001"]},
    )
    rep = enhance_user_story_outline(media_idx, "Early morning highway motorcycle trip", proj)
    plan = compile_edit_plan(flat_m, media_idx, variant_to_story_card(rep.variants[0]), proj)
    assert all(not _is_internal_debug_label(c.text) for c in plan.captions)
    assert any(clip.voiceover_text for clip in plan.clips)
