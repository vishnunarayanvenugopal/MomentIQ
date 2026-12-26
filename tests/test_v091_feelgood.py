"""v0.9.1 feel-good cut tests: new beat keys (native_music / thrill / rotate_deg), the heartbeat synth, the native-music score
envelope, the orientation vote logic, the runner's `--story-yaml` retargeting and structural guarantees of the v091 story YAML."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import numpy as np
import pytest
import yaml

from test_v083_declarative_compiler import Env, _beat  # reuse the synthetic compiler harness
from vidx.core.schemas import EditPlan, TimelineClip
from vidx.m04_director import build_v090_full_film as B
from vidx.m04_director.orientation_audit import combine_montage_votes
from vidx.m04_director.v083_declarative_compiler import DeclarativeStoryError
from vidx.m05_audio import audio as A
from vidx.m05_audio.storyteller_tts import canonical_mood

REPO = Path(__file__).resolve().parents[1]
V091_YAML = REPO / "configs" / "story_v091_feelgood_6ch_film.yaml"


@pytest.fixture()
def env(tmp_path, monkeypatch):
    return Env(tmp_path, monkeypatch)


# ------------------------------------------------------------------------------------------------ compiler keys
def test_new_keys_flow_into_timeline_clips(env):
    s = env.video("s.mp4", 30.0)
    plan, _ = env.compile(
        [
            _beat("a", s, 1, 4, native_music=True, native_music_fade_sec=9.0),
            _beat("b", s, 10, 13, thrill="heartbeat_swell", rotate_deg=90),
        ]
    )
    a, b = plan.clips
    assert a.native_music is True and a.native_music_fade_sec == 3.0  # clamped to the 3 s ceiling
    assert b.thrill_sfx == "heartbeat_swell" and b.rotate_deg == 90 and b.native_music is False


def test_new_key_validation(env):
    s = env.video("s.mp4", 30.0)
    with pytest.raises(DeclarativeStoryError):
        env.compile([_beat("a", s, 1, 4, thrill="screaming")])
    with pytest.raises(DeclarativeStoryError):
        env.compile([_beat("a", s, 1, 4, rotate_deg=45)])
    with pytest.raises(DeclarativeStoryError):
        env.compile([_beat("a", s, 1, 4, native_music=True, vo="no voice over native music")])
    with pytest.raises(DeclarativeStoryError):
        env.compile([_beat("a", s, 1, 4, native_music=True, audio_mode="dialogue", orig=True)])


# ------------------------------------------------------------------------------------------------ TTS alias
def test_thrilled_mood_aliases_to_the_brightest_reference():
    assert canonical_mood("thrilled_wide_eyed") == "open_road_euphoria"


# ------------------------------------------------------------------------------------------------ audio helpers
def _plan_of(clips: list[TimelineClip]) -> EditPlan:
    return EditPlan(project="t", plan_id="p", story_id="s", title="t", format_preset="youtube_vlog_16x9", width=1920, height=1080, clips=clips)


def _c(i: int, dur: float, **kw) -> TimelineClip:
    base = dict(
        segment_id=f"seg_{i}", shot_id=f"sh_{i}", stream_id="s", sync_group_id="g", view_role="front_pov",
        source_path="/tmp/x.mp4", in_sec=0.0, out_sec=dur, audio_mode="cinematic_ambient",
    )
    base.update(kw)
    return TimelineClip(**base)


def test_native_music_windows_merge_adjacent_clips():
    plan = _plan_of([_c(0, 4.0), _c(1, 6.0, native_music=True, native_music_fade_sec=1.0), _c(2, 6.0, native_music=True, native_music_fade_sec=1.0), _c(3, 4.0)])
    wins = A.native_music_windows(plan)
    assert len(wins) == 1
    t0, t1, f = wins[0]
    assert t0 == pytest.approx(4.0, abs=0.1) and t1 == pytest.approx(16.0, abs=0.1) and f == pytest.approx(1.0)


def test_score_gain_crossfades_out_silent_inside_and_back_in():
    n = int(A.SR * 20)
    g = A.native_music_score_gain(n, [(6.0, 14.0, 1.6)])
    at = lambda s: float(g[int(s * A.SR)])
    assert at(1.0) == pytest.approx(1.0) and at(19.0) == pytest.approx(1.0)
    assert at(10.0) == pytest.approx(0.0, abs=1e-6)  # native music alone
    assert 0.0 < at(6.0) < 1.0 and 0.0 < at(14.0) < 1.0  # mid-crossfade
    assert at(5.0) > at(6.0) > at(6.8)  # monotone fade out
    assert at(13.2) < at(14.0) < at(14.8)  # monotone fade in
    assert float(g.min()) >= 0.0 and float(g.max()) <= 1.0


def test_heartbeat_swell_is_deterministic_stereo_and_crescendos():
    a = A.synth_heartbeat_swell(6.0, seed=3)
    b = A.synth_heartbeat_swell(6.0, seed=3)
    assert a.shape == (int(round(6.0 * A.SR)), 2) and a.dtype == np.float32
    assert np.array_equal(a, b)
    assert float(np.abs(a).max()) <= 1.0
    rms = lambda x: float(np.sqrt(np.mean(x.astype(np.float64) ** 2)))
    first, last = a[: A.SR * 2], a[A.SR * 3 : A.SR * 5]
    assert rms(last) > rms(first) > 0.0  # builds up
    assert float(np.abs(a[-int(0.05 * A.SR) :]).max()) < 0.05  # released at the end
    assert not np.any(A.synth_heartbeat_swell(0.3))  # too short to carry a heartbeat


# ------------------------------------------------------------------------------------------------ orientation
def test_montage_votes_need_agreement():
    assert combine_montage_votes((90, 90)) == (90, "confirmed")
    assert combine_montage_votes((90, 270)) == (0, "uncertain")
    assert combine_montage_votes((90, 0)) == (0, "uncertain")
    assert combine_montage_votes((0, 0)) == (0, "upright")


def test_rotate_deg_adds_the_exact_transpose_filter():
    from vidx.m06_render import render as R

    assert R._ROTATE_PREFIX[90] == "transpose=1,"
    assert R._ROTATE_PREFIX[270] == "transpose=2,"
    assert R._ROTATE_PREFIX[180] == "hflip,vflip,"


def test_rotate_deg_really_uprights_pixels(tmp_path):
    """A landscape clip with a bright top band, rotated by 180: the band must end up at the bottom."""
    src, out = tmp_path / "s.mp4", tmp_path / "o.mp4"
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "color=c=black:s=320x180:d=1:r=10,drawbox=x=0:y=0:w=320:h=40:color=white:t=fill",
         "-pix_fmt", "yuv420p", str(src)], check=True)
    from vidx.m06_render import render as R

    vf = f"{R._ROTATE_PREFIX[180]}null"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(src), "-vf", vf, str(out)], check=True)
    raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", str(out), "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "gray", "-"], capture_output=True, check=True).stdout
    img = np.frombuffer(raw, np.uint8).reshape(180, 320)
    assert img[:30].mean() < 40 and img[-30:].mean() > 200


# ------------------------------------------------------------------------------------------------ runner retargeting
def test_configure_story_retargets_and_restores(monkeypatch):
    saved = (B.STORY_YAML, B.PLAN_ID, B.PLAN_JSON, B.COMPILE_META_JSON, B.TAG, B.PACKET_FILE, B.FULL_SHEET_FILE)
    try:
        pid = B.configure_story(V091_YAML)
        assert pid == "plan_v091_feelgood_6ch_film_1_1x_16x9" == B.PLAN_ID
        assert B.TAG == "v091" and B.PLAN_JSON.name == f"{pid}.json"
        assert B.FULL_SHEET_FILE == "v091_feelgood_storyboard_packet.jpg"
    finally:
        (B.STORY_YAML, B.PLAN_ID, B.PLAN_JSON, B.COMPILE_META_JSON, B.TAG, B.PACKET_FILE, B.FULL_SHEET_FILE) = saved
    assert "orient" in B.STAGES


# ------------------------------------------------------------------------------------------------ the v091 story itself
@pytest.fixture(scope="module")
def spec():
    return yaml.safe_load(V091_YAML.read_text(encoding="utf-8"))


def _narration(spec) -> list[str]:
    return [str(b.get("vo") or "") for b in spec["beats"]] + [str(b.get("caption") or "") for b in spec["beats"]]


def test_v091_identity_and_structure(spec):
    assert spec["version"] == "0.9.1"
    assert spec["plan"]["plan_id"] == "plan_v091_feelgood_6ch_film_1_1x_16x9"
    ids = [b["id"] for b in spec["beats"]]
    assert len(ids) == len(set(ids)) and 120 <= len(ids) <= 185
    assert len(spec["packet_moments"]) == 16
    for _label, bid, frac in spec["packet_moments"]:
        assert bid in ids and 0.0 < frac < 1.0
    for prefix in ("cold_", "ch1_", "act2_", "ch2_", "ch3_", "ch4_", "ch5_", "ch6_"):
        assert any(i.startswith(prefix) for i in ids), prefix


def test_v091_has_no_banned_story_beats(spec):
    text = V091_YAML.read_text(encoding="utf-8").lower()
    body = "\n".join(_narration(spec)).lower()
    for banned in ("stranger", "no plan to", "nowhere to sleep", "stuck", "police", "insta360", "suicide", "burnout"):
        assert banned not in body, banned
    assert "police_pip" not in text and "police desk" not in text.replace("# ", "")
    # the overpacked-beginner confession (cooking Maggi out of guilt) is told exactly once
    assert len(re.findall(r"out of guilt", body)) == 1


def test_v091_has_no_dark_music_or_dread_grades(spec):
    cues = " ".join(str(b.get("music") or "") for b in spec["beats"])
    for dark in ("distant_cinematic_drone", "undertow", "signal_to_noise"):
        assert dark not in cues, dark
    assert "twilight_dusk_dread" not in {b.get("grade") for b in spec["beats"]}


def test_v091_thrill_and_native_music_contract(spec):
    beats = spec["beats"]
    by_id = {b["id"]: b for b in beats}
    thrill = [b for b in beats if b.get("thrill")]
    assert len(thrill) >= 8
    # the tiger/boar walk and the Ooty-Kodai elephant-dung + gaur beats all carry the heartbeat bed and the excited delivery
    for bid in ("act2_27_tiger_walk_a", "ch4_08_dung_hairpins", "ch4_11_gaur_flash", "ch1_18_bandipur_silent_approach"):
        assert by_id[bid]["thrill"] == "heartbeat_swell" and by_id[bid]["emotion"] == "thrilled_wide_eyed" and by_id[bid]["music"] == "off"
    native = [b for b in beats if b.get("native_music")]
    assert {"ch5_09_santa_party_front", "ch5_13_fairy_ridge_party_music"} <= {b["id"] for b in native}
    assert all("vo" not in b and not b.get("orig") for b in native)


def test_v091_real_conversations_are_kept_as_live_dialogue(spec):
    by_id = {b["id"]: b for b in spec["beats"]}
    for bid in ("ch2_46a_chechi_live_praise", "ch2_46b_chechi_live_tease", "ch3_17_elder_invites", "ch3_18_elder_tea_promise", "ch5_17_fireside_local_chat", "ch6_09_hut_locals_chat"):
        assert by_id[bid]["audio_mode"] == "dialogue" and by_id[bid]["orig"] is True and "vo" not in by_id[bid]


def test_v091_sideways_master_is_gone_and_tumbling_clips_are_avoided(spec):
    for b in spec["beats"]:
        src = str(b.get("src"))
        assert "trip_20251224_142_" not in src, b["id"]  # whole master recorded rolled ~90 degrees
        assert "20251226_209_w" not in src or "_y180" not in src, b["id"]  # hand-tumbled selfie camera: spins upside-down mid-clip
        if b.get("rotate_deg"):
            assert b["rotate_deg"] in (90, 180, 270)
    # human-reviewed waivers only name dark clips that exist in the story
    srcs = " ".join(str(b.get("src")) for b in spec["beats"])
    for f in spec.get("orientation_reviewed_upright", []):
        assert f in srcs


def test_reviewed_upright_waiver_reads_yaml_names(monkeypatch):
    saved = B.STORY_YAML
    try:
        B.STORY_YAML = V091_YAML
        names = B._reviewed_upright_files()
    finally:
        B.STORY_YAML = saved
    assert "trip_20251225_188_sub00_front_pov_16x9.mp4" in names
