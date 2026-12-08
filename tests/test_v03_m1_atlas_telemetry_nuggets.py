import numpy as np

from vidx.core.schemas import ConversationPhrase
from vidx.m01_ingest.telemetry import classify_solar_phase, parse_local_timestamp_from_filename
from vidx.m03_intel.nuggets_and_stills import build_conversation_nuggets, polish_spoken_caption_text
from vidx.m03_intel.spatial_atlas import analyze_single_angle_frame


def test_solar_phase_and_timestamp_telemetry() -> None:
    dt_dawn = parse_local_timestamp_from_filename("VID_20251221_065700_00_019.insv")
    assert dt_dawn is not None
    assert classify_solar_phase(dt_dawn) == "sunrise_golden_hour"

    dt_twilight = parse_local_timestamp_from_filename("VID_20251221_181830_00_058.insv")
    assert classify_solar_phase(dt_twilight) == "twilight_blue_hour"

    dt_night = parse_local_timestamp_from_filename("VID_20251221_200229_00_065.insv")
    assert classify_solar_phase(dt_night) == "night"


def test_spatial_atlas_rescues_starry_sky_and_flags_headless_torso() -> None:
    # 1. Pitch dark starry sky with pinpoint town stars -> must NOT be pitch_dark_empty!
    starry = np.zeros((180, 320, 3), dtype=np.uint8)
    rng = np.random.default_rng(42)
    ys = rng.integers(75, 130, size=140)
    xs = rng.integers(10, 310, size=140)
    starry[ys, xs] = (230, 240, 255)
    obs_star = analyze_single_angle_frame(starry, direction_name="rear_selfie", yaw=180.0, deictic_topic="stars_or_lights")
    assert obs_star.actual_semantic_role == "landscape_vista"
    assert "starry_town_lights" in obs_star.subjects_visible
    assert obs_star.has_deictic_target is True
    assert obs_star.composition_quality >= 0.75

    # 2. Dark upper sky + bright high-variance lower-center torso without face -> occluded_torso_or_mount!
    torso = np.full((180, 320, 3), 8, dtype=np.uint8)
    torso[85:180, 75:245] = np.where((np.arange(95)[:, None] % 6) < 3, 220, 45)[..., None]
    obs_torso = analyze_single_angle_frame(torso, direction_name="front_pov", yaw=0.0)
    assert obs_torso.actual_semantic_role == "occluded_torso_or_mount"
    assert obs_torso.composition_quality < 0.30


def test_conversation_nuggetizer_quarantines_camera_meta_and_polishes_banter() -> None:
    phrases = [
        ConversationPhrase(start_sec=114.8, end_sec=121.8, text="This tent is opening in the middle to get inside."),
        ConversationPhrase(start_sec=121.8, end_sec=128.8, text="These don't have other pre-tent now."),
        ConversationPhrase(start_sec=130.5, end_sec=134.0, text="Fire is a little less right?"),
        ConversationPhrase(start_sec=134.2, end_sec=139.0, text="No, but not more. Enough. Enough. Yeah."),
    ]
    nugs = build_conversation_nuggets("s_0226", phrases)
    usable = [n for n in nugs if n.usable_as_dialogue]
    junk = [n for n in nugs if n.nugget_type == "camera_meta_junk"]

    assert len(junk) >= 1
    assert len(usable) == 1
    assert "stove flame is a little low" in usable[0].cleaned_caption_text
    assert usable[0].t_out - usable[0].t_in <= 9.0

    assert "Chechi has a passion" in polish_spoken_caption_text(
        "Chechi and Chechi have a different kind of difference. Chechi has a passion for food."
    )
