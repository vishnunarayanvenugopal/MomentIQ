import subprocess
from pathlib import Path

from vidx.m05_audio.audio import build_kinetic_karaoke_cues
from vidx.m05_audio.storyteller_tts import (
    _prepare_svara_male_prompt,
    infer_rumik_delivery_description,
    infer_svara_emotion_tag,
    strip_vocalization_tags_for_captions,
)
from vidx.m06_render.color import build_clip_color_grade_filter, ensure_cinema_cube_luts


def test_rumik_delivery_conditioning_and_tag_stripping() -> None:
    assert infer_svara_emotion_tag("We had heavy bags and nowhere to sleep.") == "<sad>"
    assert infer_svara_emotion_tag("Sharing hot Maggi and tea felt like pure relief!") == "<happy>"
    svara_p = _prepare_svara_male_prompt("Six fifty-seven. <sigh> Heavy bags.")
    assert "<sigh>" not in svara_p and "..." in svara_p
    svara_clear = _prepare_svara_male_prompt("Six fifty-seven. Heavy bags.", "<clear>")
    assert svara_clear.endswith("<clear>")

    desc_sad = infer_rumik_delivery_description("We had heavy bags and nowhere to sleep.")
    assert "sad" in desc_sad and "Indian English accent" in desc_sad

    desc_happy = infer_rumik_delivery_description("Sharing hot Maggi and tea felt like pure relief!")
    assert "happy" in desc_happy and "Indian English accent" in desc_happy

    raw = "We didn't book a single hotel. <chuckle> Our big plan was to camp anywhere. <happy>"
    assert "<chuckle>" not in strip_vocalization_tags_for_captions(raw)
    assert "<happy>" not in strip_vocalization_tags_for_captions(raw)
    cues = build_kinetic_karaoke_cues(raw, seg_id="seg_03", window_start_sec=0.0, spoken_dur_sec=4.5)
    assert all("<" not in c.text and ">" not in c.text for c in cues)


def test_four_stage_color_grader_and_cube_luts(tmp_path: Path) -> None:
    luts = ensure_cinema_cube_luts(tmp_path / "luts")
    assert set(luts.keys()) == {
        "dawn_highway_gold",
        "forest_reserve_emerald",
        "twilight_astro_indigo",
        "morning_kodak_warmth",
    }
    for p in luts.values():
        assert p.exists() and p.stat().st_size > 10_000

    # Create a synthetic blown-out sky + icy-cyan lower frame clip
    clip_p = tmp_path / "overexp_cyan.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=0x55B8F0:s=320x180:d=1.0:r=15,drawbox=x=0:y=0:w=320:h=75:color=0xFFFFFF@1:t=fill",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(clip_p),
        ],
        check=True,
        capture_output=True,
    )
    vf = build_clip_color_grade_filter(
        str(clip_p),
        0.0,
        1.0,
        preset_name="morning_kodak_warmth",
        lut_dir=tmp_path / "luts",
    )
    assert "curves=" in vf
    assert "colorbalance=" in vf
    assert "lut3d=" in vf
