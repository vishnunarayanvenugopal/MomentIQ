import subprocess
from pathlib import Path

from vidx.m03_intel.asr_local import (
    TranscriptPhrase,
    deduplicate_repetition_loops,
    is_genuine_conversation_segment,
    normalize_indian_camp_transcript,
)
from vidx.m06_render.vfx import render_depth_title_behind_subject_clip


def test_bilingual_camp_transcript_filters_and_normalization() -> None:
    assert normalize_indian_camp_transcript("This is 3 meg, not 1 meg at Chachi shop") == "This is 3 Maggi, not 1 Maggi at Chechi shop"
    assert normalize_indian_camp_transcript("See now it's not seenable") == "See now it's not visible"

    # Reject gibberish consonant clusters from regional syllables
    assert not is_genuine_conversation_segment("I have a sphemedl, the nefhrln.", no_speech_prob=0.2)
    # Keep real camp dialogue
    assert is_genuine_conversation_segment("Maybe we need more water. This is 3 Maggi, not 1 Maggi.", no_speech_prob=0.25)

    # Collapse 3+ consecutive hallucination stutter loops while keeping genuine 1-2 utterances
    looped = [
        TranscriptPhrase(start_sec=0.0, end_sec=2.0, text="Give me salt"),
        TranscriptPhrase(start_sec=2.0, end_sec=4.0, text="Salt is good"),
        TranscriptPhrase(start_sec=9.0, end_sec=10.0, text="Give me hand."),
        TranscriptPhrase(start_sec=10.0, end_sec=11.0, text="Give me hand."),
        TranscriptPhrase(start_sec=11.0, end_sec=12.0, text="Give me hand."),
        TranscriptPhrase(start_sec=12.0, end_sec=13.0, text="Give me hand."),
    ]
    cleaned = deduplicate_repetition_loops(looped)
    assert [p.text for p in cleaned] == ["Give me salt", "Salt is good"]


def test_depth_title_behind_subject_vfx_renders_cleanly(tmp_path: Path) -> None:
    src = tmp_path / "sky_and_fg.mp4"
    # Top half bright sky (235, 210, 240), bottom/center dark silhouette block
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=0xF0D8F5:s=640x360:d=1.5:r=15,drawbox=x=240:y=90:w=160:h=270:color=0x181A20@1:t=fill",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=220:duration=1.5",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            str(src),
        ],
        check=True,
        capture_output=True,
    )
    out = tmp_path / "wayanad_depth.mp4"
    res = render_depth_title_behind_subject_clip(
        src,
        out,
        in_sec=0.0,
        duration_sec=1.4,
        title_text="WAYANAD",
        width=640,
        height=360,
        fps=15.0,
    )
    assert res.exists()
    assert res.stat().st_size > 10_000
