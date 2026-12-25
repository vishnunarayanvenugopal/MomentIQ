"""Tests for the v0.8.3 declarative story compiler (`configs/story_v083_first_5min.yaml`).

Two layers:
* **Real-project checks** compile the shipped YAML against `projects/full_bike_trip_film` (skipped when the
  footage / rendered memory cutaways are not on this machine).
* **Synthetic checks** drive the compiler with fake files + a stubbed ffprobe so sizing, error paths, stabilised
  substitution and the frame grid are tested deterministically and fast.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

import pytest
import yaml

from vidx.core.schemas import EditPlan, FlatManifest
from vidx.m04_director import v083_declarative_compiler as comp
from vidx.m04_director.v083_declarative_compiler import (
    DeclarativeStoryError,
    MissingSourceError,
    VoSpanOverflowError,
    compile_declarative_story_plan,
    compile_declarative_story_plan_with_report,
    estimate_vo_duration_sec,
    snap_to_frame_grid,
)

REPO = Path(__file__).resolve().parents[1]
STORY_YAML = REPO / "configs" / "story_v083_first_5min.yaml"
PROJECT = REPO / "projects" / "full_bike_trip_film"
MEM_DIR = PROJECT / "01_memory_cinema"
GRID = 1.0 / 30.0


# ======================================================================================================
# Real-project integration
# ======================================================================================================
def _real_project_ready() -> bool:
    return (
        STORY_YAML.exists()
        and (PROJECT / "01_flat_streams").exists()
        and (MEM_DIR / "mem_v083_01_police_pip.mp4").exists()
        and (MEM_DIR / "mem_v083_02_real_riders_axe.mp4").exists()
    )


real_only = pytest.mark.skipif(not _real_project_ready(), reason="full_bike_trip_film footage / v083 memory cutaways not available")


@pytest.fixture(scope="module")
def real():
    plan, report = compile_declarative_story_plan_with_report(STORY_YAML, PROJECT, ensure_memory=False)
    spec = yaml.safe_load(STORY_YAML.read_text(encoding="utf-8"))
    return plan, report, spec


def _orig_name(source_path: str) -> str:
    return re.sub(r"_stab(?=\.mp4$)", "", Path(source_path).name)


def _by_beat(plan: EditPlan, spec: dict[str, Any]) -> dict[str, Any]:
    return {b["id"]: c for b, c in zip(spec["beats"], plan.clips)}


@real_only
def test_plan_identity_and_schema_roundtrip(real):
    plan, _report, _spec = real
    assert plan.plan_id == "plan_v083_first_5min_demo_1_1x_16x9"
    assert (plan.width, plan.height, plan.fps) == (1920, 1080, 30.0)
    assert plan.music_bpm == pytest.approx(93.8)
    assert EditPlan.model_validate_json(plan.model_dump_json()) == plan
    assert len(plan.clips) == len(set(c.segment_id for c in plan.clips))


@real_only
def test_every_referenced_file_exists_and_window_fits_inside_it(real):
    plan, _r, _s = real
    for c in plan.clips:
        p = REPO / c.source_path if not Path(c.source_path).is_absolute() else Path(c.source_path)
        assert p.exists(), f"{c.segment_id}: missing {p}"
        dur = comp._probe_duration(p)
        assert 0.0 <= c.in_sec < c.out_sec <= dur + 1e-3, f"{c.segment_id}: [{c.in_sec},{c.out_sec}] outside {dur:.3f}s"


@real_only
def test_no_empty_blue_shutter_082_rear_selfie_clips(real):
    plan, _r, _s = real
    assert not [c.segment_id for c in plan.clips if re.search(r"082_.*rear_selfie", Path(c.source_path).name)]


@real_only
def test_no_clip_holds_longer_than_the_ceiling(real):
    plan, _r, _s = real
    durs = [c.out_sec - c.in_sec for c in plan.clips]
    assert max(durs) <= 9.8 + 1e-6
    assert not [d for d in durs if d > 10.0]


@real_only
def test_only_declared_tease_payoff_reuse_overlaps(real):
    """Zero non-adjacent duplicate (file, overlapping window) reuse — except the YAML-declared elephant tease/payoff."""
    plan, _r, spec = real
    ids = [b["id"] for b in spec["beats"]]
    declared = {(b["reuse_of"], b["id"]) for b in spec["beats"] if b.get("reuse_of")}
    assert declared == set()  # tease/payoff elephant windows are now fully disjoint (0.0 s overlap)
    found: set[tuple[str, str]] = set()
    for i, a in enumerate(plan.clips):
        for j in range(i + 1, len(plan.clips)):
            b = plan.clips[j]
            if _orig_name(a.source_path) == _orig_name(b.source_path) and a.in_sec < b.out_sec and b.in_sec < a.out_sec:
                found.add((ids[i], ids[j]))
    assert found == declared
    # and nothing else reuses a window of the same file, adjacent or not
    per_file = Counter(_orig_name(c.source_path) for c in plan.clips)
    assert per_file["flowstate_055_16x9.mp4"] == 1  # climax no longer reuses flowstate_055


@real_only
def test_everything_is_on_the_30fps_grid(real):
    plan, _r, _s = real
    for c in plan.clips:
        for t in (c.in_sec, c.out_sec, c.transition_dur_sec):
            assert abs(t * 30.0 - round(t * 30.0)) < 0.005, f"{c.segment_id}: {t} is off the 30 fps grid"
            assert t == snap_to_frame_grid(t)


@real_only
def test_two_highway_cuts_are_exactly_one_bar_77_frames(real):
    plan, _r, spec = real
    clips = _by_beat(plan, spec)
    for bid in ("ch1_14_highway_bar_1", "ch1_15_highway_bar_2"):
        c = clips[bid]
        assert round((c.out_sec - c.in_sec) * 30.0) == 77
        assert c.in_sec == 2.0


@real_only
def test_voice_first_sizing_never_truncates_and_cushions_vary_by_mood(real):
    plan, report, spec = real
    assert report.vo_duration_source == "estimated_wpm"
    assert report.span_fits, "expected VO groups"
    lead = spec["defaults"]["vo_lead_in_sec"]
    for s in report.span_fits:
        assert s["final_sec"] >= s["vo_sec"] + 0.25, s  # hard floor: zero VO truncation
        if not s.get("reduced_cushion"):
            assert s["final_sec"] + 1e-6 >= s["vo_sec"] + lead + s["cushion_sec"] + s["xfade_loss_sec"] - 0.04, s
    cushions = {s["cushion_sec"] for s in report.span_fits}
    assert {0.38, 0.55, 0.95} <= cushions  # banter / narrative / awe — never one uniform gap
    assert 1.20 not in cushions and len(cushions) >= 4  # incl. the explicit +1.35 s farewell breath


@real_only
def test_vo_groups_are_structurally_sound(real):
    plan, _r, _s = real
    i = 0
    while i < len(plan.clips):
        c = plan.clips[i]
        if c.voiceover_text:
            span = c.vo_span_clips
            assert i + span <= len(plan.clips)
            for k in range(1, span):
                nxt = plan.clips[i + k]
                assert nxt.voiceover_text is None and not nxt.has_original_speech
            i += span
        else:
            assert c.vo_span_clips == 1
            i += 1
    assert not [c for c in plan.clips if c.audio_mode == "muted"]
    assert all(c.audio_mode == "dialogue" for c in plan.clips if c.has_original_speech)


@real_only
def test_stream_ids_resolve_in_the_flat_manifest_for_the_judge(real):
    plan, _r, _s = real
    man = FlatManifest.model_validate_json((PROJECT / "01_flat_streams" / "flat_manifest.json").read_text(encoding="utf-8"))
    known = {s.stream_id for s in man.flat_streams}
    generated = [c for c in plan.clips if Path(c.source_path).name.startswith("mem_v083_")]
    assert len(generated) == 2
    for c in plan.clips:
        if c in generated:
            continue
        assert c.stream_id in known, f"{c.segment_id}: stream_id {c.stream_id} not in FlatManifest"


@real_only
def test_stabilised_substitution_obeys_audit_coverage_and_blacklist(real):
    plan, report, _s = real
    audit = {Path(k).name: v for k, v in json.loads((PROJECT / "01_stabilized_5min" / "stabilization_audit.json").read_text()).items()}
    assert report.stabilized_segments
    for c in plan.clips:
        if not Path(c.source_path).name.endswith("_stab.mp4"):
            continue
        orig = _orig_name(c.source_path)
        assert audit[orig]["reduction_pct"] >= 8.0
        p = REPO / c.source_path if not Path(c.source_path).is_absolute() else Path(c.source_path)
        assert p.parent.name == "01_stabilized_5min"
        assert comp._probe_duration(p) + 1e-3 >= c.out_sec + 0.12
    for c in plan.clips:
        assert not Path(c.source_path).name.startswith(("flowstate_022", "flowstate_034_", "flowstate_043")) or "_stab" not in c.source_path


@real_only
def test_cold_open_contract(real):
    plan, _r, spec = real
    c = _by_beat(plan, spec)
    b1, b2, b3, b4, b5, b6 = (c[k] for k in ("cold_01_only_me", "cold_02_whip_trim", "cold_03_police_memory", "cold_04_checkpost", "cold_05_wild_elephant", "cold_06_chechi_tease"))
    assert _orig_name(b1.source_path) == "trip_20251226_209_front_pov_16x9.mp4"
    assert (b1.in_sec, b1.out_sec) == (snap_to_frame_grid(0.76), snap_to_frame_grid(5.98))
    assert b1.has_original_speech and b1.audio_mode == "dialogue" and b1.music_cue == "infraction_distant_cinematic_drone"
    assert (b1.scene_emotion, b1.color_grade_preset) == ("hushed_wonder_tension", "twilight_astro_indigo")
    # Beat 2: never muted, wry disbelief, VO spans onto the disclosed memory cutaway. The 6.1 s front-lens window swings through
    # hut/sky (rendered gate: tilted + blurred, no person), so it plays the SAME recording's rear lens from 8.0 s (upright camp, people).
    assert _orig_name(b2.source_path) == "trip_20251226_209_rear_selfie_16x9.mp4"
    assert b2.in_sec == 8.0 and b2.audio_mode == "cinematic_ambient"
    # OpenCV-checked: a person is only in frame until ~10.4 s; the empty-railing tail must never be played
    assert b2.out_sec <= 10.4 + 1e-6
    assert b3.out_sec >= 5.0  # the police cutaway carries the second half of the narration
    assert b2.scene_emotion == "gritty_tired_honesty" and b2.scene_emotion != "open_road_euphoria"
    assert b2.vo_span_clips == 2 and b2.voiceover_text.startswith("Wait... this drunk stranger")
    assert Path(b3.source_path).name == "mem_v083_01_police_pip.mp4" and b3.in_sec == 0.0
    # Cause -> effect: officer first (J-cut), then the ACTUAL elephant
    assert _orig_name(b4.source_path) == "trip_20251223_129_sub02_front_pov_16x9.mp4"
    assert b4.has_original_speech and 0.0 < b4.audio_pre_lap_sec <= b4.in_sec
    assert b4.in_sec == snap_to_frame_grid(0.36) and b4.audio_pre_lap_sec == 0.33
    assert Path(b5.source_path).name == "flowstate_042_16x9.mp4" and b5.visual_effect == "horizon_tracked_pin_callout"
    assert b5.vfx_params == {"label": "WILD ELEPHANT | ROADSIDE", "sublabel": "BANDIPUR TIGER RESERVE", "anchor_xy": [0.61, 0.52]}
    assert b5.expected_visual_subjects == ["elephant", "road"] and b5.color_grade_preset == "forest_reserve_emerald"
    assert b5.transition_out == "xfade_fade" and b5.transition_dur_sec == snap_to_frame_grid(0.35)
    # Chechi tease never re-uses the final hug window
    assert _orig_name(b6.source_path) == "fs_a_33e0007cec_rear_selfie_s00_16x9.mp4"
    assert b6.scene_emotion == "warm_smiling_gratitude" and b6.color_grade_preset == "morning_kodak_warmth"
    hero = c["cold_09_hero_title"]
    assert hero.visual_effect == "depth_title_behind_subject" and hero.vfx_params["title"] == "FIVE SUMMITS"
    assert hero.music_cue == "swell:infraction_never_alone_indie_folk" and hero.transition_out == "xfade_fade"
    # Poondi terraces: rear selfie + a verified upright second angle
    assert c["cold_07_poondi_terraces"].vo_span_clips == 2
    assert Path(c["cold_08_poondi_village"].source_path).name == "trip_20251225_181_rear_selfie_16x9.mp4"


@real_only
def test_chapter1_and_act2_contract(real):
    plan, _r, spec = real
    c = _by_beat(plan, spec)
    assert c["ch1_11_dawn_launch"].vfx_params == {"eyebrow": "6:57 AM", "headline": "BENGALURU DAWN LAUNCH"}
    assert c["ch1_13_real_riders_wide"].in_sec == 39.5 and Path(c["ch1_13_real_riders_wide"].source_path).name == "flowstate_043_16x9.mp4"
    assert c["ch1_17_bandipur_dossier"].transition_out == "breath_silence_cut"
    assert c["ch1_18_bandipur_silent_approach"].music_cue == "off" and c["ch1_19_bandipur_elephant_payoff"].music_cue == "off"
    assert c["ch1_19_bandipur_elephant_payoff"].expected_visual_subjects == ["elephant", "road"]
    assert c["ch1_19_bandipur_elephant_payoff"].in_sec == 12.6
    assert c["ch1_21_bus_stop_recap"].audio_pre_lap_sec == pytest.approx(0.3, abs=0.06) or c["ch1_21_bus_stop_recap"].audio_pre_lap_sec == 0.35
    for bid in ("act2_25_lone_temple_a", "act2_27_locked_house_trail_a", "act2_29_stranded_a"):
        assert c[bid].color_grade_preset == "twilight_dusk_dread"
    assert c["act2_25_lone_temple_a"].music_cue == "infraction_distant_cinematic_drone"
    assert c["act2_27_locked_house_trail_a"].music_cue == "off"
    assert c["act2_29_stranded_a"].music_cue == "scott_buckley_signal_to_noise_nomelody"
    assert Path(c["act2_29_stranded_a"].source_path).name == "flowstate_057_16x9.mp4"
    assert _orig_name(c["act2_30_stranded_b"].source_path) == "trip_20251221_056_sub00_front_pov_16x9.mp4"
    assert c["act2_32_rs500_cliff_compound"].vfx_params["history"] == "RS. 500 LAST-MINUTE TENT LIFELINE"
    gem = c["act2_33_tent_staking_gem"]
    # Live dialogue ends ~0.5 s into the next clip's window: a fade would overlap the narrator's first caption cue (verify: caption
    # overlap), so the live-speech beat hard-cuts into the VO beat.
    assert gem.has_original_speech and gem.transition_out == "cut" and gem.transition_dur_sec == 0.0
    assert gem.audio_pre_lap_sec == pytest.approx(0.30)
    assert c["act2_34_sea_of_stars"].vfx_params == {"title": "SEA OF STARS", "eyebrow": "10°C NIGHT | WAYANAD CLIFF EDGE"}
    assert _orig_name(c["act2_35_firelit_face_stars"].source_path) == "trip_20251221_065_sub00_front_pov_16x9.mp4"
    assert c["act2_37_campfire_riders"].transition_out == "breath_silence_cut"
    assert c["act2_38_tent_wall_wind"].music_cue == "off"
    # zipped tent wall / inside-the-tent footage only (OpenCV-checked: no distant campfire people, no tilted 064_sub01 window)
    tent_a, tent_b = c["act2_38_tent_wall_wind"], c["act2_38b_inside_tent_lamp"]
    assert tent_a.vo_span_clips == 3 and tent_a.out_sec <= 6.2 + 1e-6 and tent_b.out_sec <= 16.0 + 1e-6
    assert _orig_name(tent_a.source_path) == "fs_a_6032a4e619_rear_selfie_s00_16x9.mp4"
    assert _orig_name(tent_b.source_path) == "fs_a_6032a4e619_rear_right_s00_16x9.mp4"
    assert "064_sub01" not in tent_a.source_path + tent_b.source_path
    assert c["act2_39_dark_windy_valley"].transition_out == "xfade_fade"
    assert c["act2_39_dark_windy_valley"].transition_dur_sec == snap_to_frame_grid(0.85)


@real_only
def test_chapter2_chechi_and_cliffhanger_contract(real):
    plan, _r, spec = real
    c = _by_beat(plan, spec)
    assert Path(c["ch2_40_golden_sunrise"].source_path).name.startswith("fs_a_781ddde5ef_rear_selfie")
    assert c["ch2_40_golden_sunrise"].expected_visual_subjects == ["sky", "tent"]
    thank = c["ch2_45_thanking_chechi"]
    assert thank.vfx_params["freeze_at_frac"] == 0.35 and thank.vfx_params["hold_sec"] == 1.15
    assert _orig_name(thank.source_path) == "fs_a_beab9e062c_front_pov_s00_16x9.mp4"
    assert _orig_name(c["ch2_46_breakfast_table"].source_path) == "trip_20251222_082_sub01_front_pov_16x9.mp4"
    dreams = c["ch2_47_unspoken_dreams"]
    # Chechi's REAL face and eyes (use #1 of 8928) under "her unspoken dreams shone in her eyes", in the soulful chest register
    assert _orig_name(dreams.source_path) == "fs_a_8928943247_front_pov_s00_16x9.mp4"
    assert dreams.expected_visual_subjects == ["woman", "person"] and dreams.music_cue == "swell:scott_buckley_the_distant_sun"
    assert dreams.scene_emotion == "hushed_wonder_tension" and dreams.in_sec <= 18.5 + 1e-6
    farewell_a, farewell_b = c["ch2_48_teary_farewell_a"], c["ch2_49_teary_farewell_b"]
    # the real embrace (use #2 of 8928) carries the farewell VO; the riders gearing up outside her shop follow
    assert _orig_name(farewell_a.source_path) == "fs_a_8928943247_front_pov_s00_16x9.mp4"
    assert farewell_a.vo_span_clips == 2 and farewell_a.voiceover_text.startswith("When we geared up to leave, Chechi's eyes")
    assert farewell_a.in_sec == snap_to_frame_grid(34.5) and farewell_a.expected_visual_subjects == ["woman", "person"]
    assert _orig_name(farewell_b.source_path) == "fs_a_33e0007cec_front_pov_s00_16x9.mp4"
    assert farewell_b.in_sec == 1.0 and farewell_b.transition_out == "xfade_fade" and farewell_b.transition_dur_sec == snap_to_frame_grid(0.75)
    # 8928 is used exactly twice and never by the shop tease (which stays on 33e0007cec rear selfie) -> no >=3x same-angle repeat
    assert sum("8928943247" in c[k].source_path for k in c) == 2
    montage = [c[k] for k in sorted(k for k in c if k.startswith("ch2_5"))]
    assert len(montage) == 5 and montage[0].vo_span_clips == 5
    assert [Path(m.source_path).name for m in montage] == [
        "trip_20251222_085_front_pov_16x9.mp4",
        "trip_20251223_126_front_pov_16x9.mp4",
        "trip_20251223_125_sub00_front_pov_16x9.mp4",
        "trip_20251223_127_front_pov_16x9.mp4",
        "trip_20251223_128_sub00_front_pov_16x9.mp4",
    ]
    assert all(m.music_cue == "scott_buckley_undertow" for m in montage)
    assert not any("flowstate_" in Path(m.source_path).name for m in montage)


@real_only
def test_j_cuts_are_actually_playable_by_the_audio_engine(real):
    plan, report, _s = real
    for c in plan.clips:
        if c.audio_pre_lap_sec:
            assert c.audio_pre_lap_sec >= 0.15 and c.in_sec + 1e-6 >= c.audio_pre_lap_sec, f"{c.segment_id}: J-cut would be skipped"
    assert not any(a["beat"] == "cold_04_checkpost" for a in report.prelap_adjustments)  # 0.33 s lead-in fits un-clamped


@real_only
def test_memory_cutaways_are_disclosed_and_times_are_consistent():
    spec = yaml.safe_load(STORY_YAML.read_text(encoding="utf-8"))
    mem = spec["memory_cutaways"]
    assert mem["police_pip"]["header_label"] == "IMAGINED FLASH · MEMORY RECONSTRUCTION"
    assert mem["police_pip"]["header_sublabel"] == "EXHIBIT #360 · POLICE DESK"
    assert mem["real_riders_axe"]["stamp_label"] == "6:57 AM · MEMORY RECONSTRUCTION"
    assert mem["real_riders_axe"]["stamp_sublabel"] == "IMAGINED FLASH · STOVE, TORCHES & ONE AXE"
    assert "6:52" not in STORY_YAML.read_text(encoding="utf-8")


# ======================================================================================================
# Synthetic unit tests (fake files + stubbed ffprobe)
# ======================================================================================================
class Env:
    def __init__(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        self.tmp = tmp_path
        self.repo = tmp_path / "repo"
        self.project = self.repo / "projects" / "proj"
        self.src = self.repo / "srcs"
        self.src.mkdir(parents=True)
        self.project.mkdir(parents=True)
        self.durs: dict[str, float] = {}
        self.upright: dict[str, bool] = {}
        monkeypatch.setattr(comp, "_probe_duration", lambda p: self.durs[Path(p).name])
        monkeypatch.setattr(comp, "_is_upright_landscape", lambda p: self.upright.get(Path(p).name, True))

    def video(self, name: str, dur: float, *, upright: bool = True) -> str:
        (self.src / name).write_bytes(b"x")
        self.durs[name] = dur
        self.upright[name] = upright
        return f"a:{name}"

    def stab(self, orig_name: str, dur: float, reduction: float | None, *, has_audio: bool = True) -> None:
        d = self.project / "01_stabilized_5min"
        d.mkdir(exist_ok=True)
        stem = Path(orig_name).stem
        (d / f"{stem}_stab.mp4").write_bytes(b"x")
        self.durs[f"{stem}_stab.mp4"] = dur
        audit_p = d / "stabilization_audit.json"
        audit = json.loads(audit_p.read_text()) if audit_p.exists() else {}
        if reduction is not None:
            audit[f"projects/proj/01_flat_streams/{orig_name}"] = {"reduction_pct": reduction, "has_audio": has_audio}
        audit_p.write_text(json.dumps(audit))

    def compile(self, beats: list[dict[str, Any]], *, defaults: dict[str, Any] | None = None, vo_fn=None):
        spec = {
            "version": "t",
            "plan": {"project": "proj", "plan_id": "p", "story_id": "s", "title": "t"},
            "roots": {"a": str(self.src)},
            "defaults": defaults or {},
            "beats": beats,
        }
        y = self.tmp / "story.yaml"
        y.write_text(yaml.safe_dump(spec), encoding="utf-8")
        return compile_declarative_story_plan_with_report(y, self.project, pre_synthesize_vo_fn=vo_fn, repo_root=self.repo, ensure_memory=False)


@pytest.fixture()
def env(tmp_path, monkeypatch):
    return Env(tmp_path, monkeypatch)


def _beat(bid: str, src: str, i: float, o: float, **kw: Any) -> dict[str, Any]:
    return {"id": bid, "src": src, "in_sec": i, "out_sec": o, "role": "front_pov", **kw}


def test_snap_to_frame_grid_values():
    assert snap_to_frame_grid(2.567) == 2.5667
    assert snap_to_frame_grid(4.567) == 4.5667
    assert snap_to_frame_grid(0.76) == snap_to_frame_grid(0.7667) == 0.7667
    assert snap_to_frame_grid(6.10) == 6.1
    assert snap_to_frame_grid(0.0) == 0.0
    for t in (0.1, 1.234, 7.77, 13.999):
        assert abs(snap_to_frame_grid(t) * 30 - round(snap_to_frame_grid(t) * 30)) < 0.002


def test_vo_estimator_scales_with_words_and_pauses():
    short = estimate_vo_duration_sec("Hello there friend.")
    long = estimate_vo_duration_sec("Hello there friend. " * 6)
    assert 0.5 < short < long
    assert estimate_vo_duration_sec("one two three... four five six") > estimate_vo_duration_sec("one two three four five six")


def test_missing_files_are_all_reported_at_once(env):
    ok = env.video("ok.mp4", 20.0)
    with pytest.raises(MissingSourceError) as ei:
        env.compile([_beat("b1", ok, 0, 3), _beat("b2", "a:gone1.mp4", 0, 3), _beat("b3", "a:gone2.mp4", 0, 3)])
    assert "b2" in str(ei.value) and "b3" in str(ei.value) and "gone1" in str(ei.value)


def test_src_candidates_fall_back_when_first_missing_or_sideways(env):
    env.video("rot.mp4", 12.0, upright=False)
    env.video("vista.mp4", 12.0)
    beat = {"id": "b", "role": "front_pov", "src_candidates": [
        {"src": "a:rot.mp4", "require_upright": True, "in_sec": 1.0, "out_sec": 4.0},
        {"src": "a:vista.mp4", "require_upright": True, "in_sec": 2.0, "out_sec": 5.0},
    ]}
    plan, rep = env.compile([beat])
    assert Path(plan.clips[0].source_path).name == "vista.mp4" and (plan.clips[0].in_sec, plan.clips[0].out_sec) == (2.0, 5.0)
    assert rep.fallbacks and rep.fallbacks[0]["beat"] == "b"


def test_out_of_range_and_reversed_windows_are_rejected(env):
    s = env.video("s.mp4", 5.0)
    with pytest.raises(DeclarativeStoryError):
        env.compile([_beat("b", s, 1.0, 9.0)])
    with pytest.raises(DeclarativeStoryError):
        env.compile([_beat("b", s, 3.0, 2.0)])


def test_muted_audio_and_orig_mismatch_rejected(env):
    s = env.video("s.mp4", 20.0)
    with pytest.raises(DeclarativeStoryError, match="muted"):
        env.compile([_beat("b", s, 1, 4, audio_mode="muted")])
    with pytest.raises(DeclarativeStoryError, match="orig"):
        env.compile([_beat("b", s, 1, 4, audio_mode="dialogue")])
    with pytest.raises(DeclarativeStoryError):
        env.compile([_beat("b", s, 1, 4, unknown_key=True)])


def test_voice_first_expands_spanned_clips_forward_with_variable_cushion(env):
    a, b = env.video("a.mp4", 30.0), env.video("b.mp4", 30.0)
    vo = "word " * 20
    beats = [
        _beat("x1", a, 2.0, 5.0, vo=vo.strip(), vo_span=2, breath="banter"),
        _beat("x2", b, 2.0, 5.0),
    ]
    for breath, cushion in (("banter", 0.38), ("narrative", 0.55), ("awe", 0.95)):
        beats[0]["breath"] = breath
        plan, rep = env.compile(beats, vo_fn=lambda t, e: 10.0)
        fit = rep.span_fits[0]
        assert fit["cushion_sec"] == cushion
        need = 10.0 + 0.36 + cushion
        total = sum(c.out_sec - c.in_sec for c in plan.clips)
        assert need - 0.04 <= total <= need + 0.1
        assert all(c.in_sec == 2.0 for c in plan.clips)  # forward growth only; in-points untouched


def test_breath_defaults_follow_emotion_and_explicit_seconds_win(env):
    a = env.video("a.mp4", 60.0)
    b1 = _beat("e", a, 1, 3, vo="x " * 5, emotion="midnight_campfire_intimacy")
    _, rep = env.compile([b1], defaults={}, vo_fn=lambda t, e: 3.0)
    assert rep.span_fits[0]["cushion_sec"] == 0.55  # no emotion map in this mini spec -> narrative
    b2 = _beat("e", a, 1, 3, vo="x " * 5, breath_sec=1.35)
    _, rep = env.compile([b2], vo_fn=lambda t, e: 3.0)
    assert rep.span_fits[0]["cushion_sec"] == 1.35


def test_vo_callable_return_shapes_and_emotion_argument(env):
    a = env.video("a.mp4", 60.0)
    seen = []

    def fn(text, emotion):
        seen.append(emotion)
        return ("/tmp/x.wav", 4.0, "qwen3")  # same shape as pre_synthesize_calm_narration

    beats = [_beat("b", a, 1, 3, vo="hello world again", emotion="dawn_anticipation")]
    plan, rep = env.compile(beats, vo_fn=fn)
    assert seen == ["dawn_anticipation"] and rep.vo_duration_source == "synthesized"
    assert rep.span_fits[0]["vo_sec"] == 4.0
    _, rep = env.compile(beats, vo_fn=lambda text: 2.5)  # single-argument callables work too
    assert rep.span_fits[0]["vo_sec"] == 2.5


def test_span_overflow_is_a_hard_error_not_silent_truncation(env):
    a = env.video("a.mp4", 6.0)
    b = env.video("b.mp4", 6.0)
    beats = [_beat("x1", a, 1.0, 5.0, vo="long", vo_span=2), _beat("x2", b, 1.0, 5.0)]
    with pytest.raises(VoSpanOverflowError):
        env.compile(beats, vo_fn=lambda t, e: 30.0)


def test_reduced_cushion_is_accepted_with_warning_when_vo_still_fits(env):
    a = env.video("a.mp4", 8.0)
    beats = [_beat("x1", a, 1.0, 6.0, vo="hi", breath="awe", expand="forward_only")]
    # forward room ends at 7.94 s (6.94 s of picture); VO 6.4 + 0.36 lead + 0.95 breath = 7.71 s -> cushion shrinks, VO still fits
    plan, rep = env.compile(beats, vo_fn=lambda t, e: 6.4)
    assert rep.span_fits[0].get("reduced_cushion") is True
    assert rep.warnings and (plan.clips[0].out_sec - plan.clips[0].in_sec) >= 6.4 + 0.25


def test_expansion_respects_source_end_guard_and_hold_ceiling(env):
    a = env.video("a.mp4", 12.0)
    beats = [_beat("x1", a, 1.0, 5.0, vo="v")]
    with pytest.raises(VoSpanOverflowError):
        env.compile(beats, vo_fn=lambda t, e: 15.0)  # a single clip can never hold more than 9.8 s
    plan, _ = env.compile(beats, vo_fn=lambda t, e: 8.3)
    c = plan.clips[0]
    assert c.out_sec - c.in_sec <= 9.8 + 1e-6 and c.out_sec <= 12.0 - 0.06 + 1e-3


def test_expansion_never_runs_into_another_window_of_the_same_file(env):
    a = env.video("a.mp4", 60.0)
    beats = [
        _beat("w1", a, 10.0, 14.0, vo="v", expand="forward"),
        _beat("w2", a, 15.0, 20.0),
    ]
    with pytest.raises(VoSpanOverflowError):
        env.compile(beats, vo_fn=lambda t, e: 8.0)  # only ~0.93 s of forward room before w2 (+ 1 s backward fallback)
    plan, _ = env.compile(beats, vo_fn=lambda t, e: 4.9)
    c1, c2 = plan.clips
    assert c1.out_sec < c2.in_sec  # still a gap


def test_forward_only_never_slides_the_in_point_but_default_may_slide_a_little(env):
    a = env.video("a.mp4", 60.0)
    other = env.video("o.mp4", 60.0)
    blocker = _beat("blk", a, 10.0, 12.5)
    forward_only = _beat("w", a, 12.5 + 0.0667, 14.0, vo="v", expand="forward_only")
    plan, _ = env.compile([blocker, forward_only], vo_fn=lambda t, e: 1.2)
    assert plan.clips[1].in_sec == snap_to_frame_grid(12.5667)
    default = _beat("w", a, 12.5 + 0.0667, 14.0, vo="v")
    plan2, _ = env.compile([blocker, default], vo_fn=lambda t, e: 1.2)
    assert plan2.clips[1].in_sec >= plan2.clips[0].out_sec  # never overlaps the neighbour
    _ = other


def test_backward_expansion_is_used_when_requested_and_capped_by_window_limits(env):
    a = env.video("a.mp4", 60.0)
    beat = _beat("w", a, 10.0, 12.0, vo="v", expand="backward", window_limits=[8.0, 12.0])
    plan, _ = env.compile([beat], vo_fn=lambda t, e: 3.0)
    c = plan.clips[0]
    assert c.in_sec >= 8.0 - 1e-6 and c.in_sec < 10.0 and c.out_sec == 12.0
    beat2 = _beat("w", a, 10.0, 12.0, vo="v", expand="backward", window_limits=[9.0, 12.0])
    with pytest.raises(VoSpanOverflowError):
        env.compile([beat2], vo_fn=lambda t, e: 6.0)


def test_locked_clips_are_never_resized(env):
    a, b = env.video("a.mp4", 60.0), env.video("b.mp4", 60.0)
    beats = [_beat("l", a, 2.0, 4.567, vo="v", vo_span=2, lock_duration=True), _beat("m", b, 2.0, 4.0)]
    plan, _ = env.compile(beats, vo_fn=lambda t, e: 4.0)
    lock, other = plan.clips
    assert round((lock.out_sec - lock.in_sec) * 30) == 77
    assert (other.out_sec - other.in_sec) > 2.0


def test_voice_over_cannot_span_live_dialogue_or_runoff_end(env):
    a = env.video("a.mp4", 60.0)
    with pytest.raises(DeclarativeStoryError):
        env.compile([_beat("v", a, 1, 3, vo="x", vo_span=2), _beat("d", a, 10, 13, audio_mode="dialogue", orig=True)], vo_fn=lambda t, e: 2.0)
    with pytest.raises(DeclarativeStoryError):
        env.compile([_beat("v", a, 1, 3, vo="x", vo_span=3)], vo_fn=lambda t, e: 2.0)


def test_xfade_losses_are_added_to_needed_span_duration(env):
    a, b = env.video("a.mp4", 60.0), env.video("b.mp4", 60.0)
    beats = [
        _beat("x1", a, 1.0, 3.0, vo="v", vo_span=2, breath="narrative", transition_out="xfade_fade", transition_dur_sec=0.4),
        _beat("x2", b, 1.0, 3.0, transition_out="xfade_fade", transition_dur_sec=0.45),
    ]
    _, rep = env.compile(beats, vo_fn=lambda t, e: 8.0)
    assert rep.span_fits[0]["xfade_loss_sec"] == pytest.approx(snap_to_frame_grid(0.4) + snap_to_frame_grid(0.45), abs=1e-3)
    assert rep.span_fits[0]["needed_sec"] == pytest.approx(8.0 + 0.36 + 0.55 + rep.span_fits[0]["xfade_loss_sec"], abs=1e-3)


def test_breath_silence_cut_lead_in_matches_the_audio_engine(env):
    """After a `breath_silence_cut` `audio.py` enters the voice 0.62 s late, so the span must be sized with that lead-in."""
    a, b, c = env.video("a.mp4", 60.0), env.video("b.mp4", 60.0), env.video("c.mp4", 60.0)
    beats = [
        _beat("pre", c, 1.0, 3.0, transition_out="breath_silence_cut"),
        _beat("x1", a, 1.0, 3.0, vo="v", vo_span=2, breath="narrative"),
        _beat("x2", b, 1.0, 3.0),
    ]
    _, rep = env.compile(beats, vo_fn=lambda t, e: 8.0)
    fit = next(f for f in rep.span_fits if f["beat"] == "x1")
    assert fit["needed_sec"] == pytest.approx(8.0 + 0.62 + 0.55, abs=1e-3)
    beats[0]["transition_out"] = "cut"
    _, rep = env.compile(beats, vo_fn=lambda t, e: 8.0)
    fit = next(f for f in rep.span_fits if f["beat"] == "x1")
    assert fit["needed_sec"] == pytest.approx(8.0 + 0.36 + 0.55, abs=1e-3)


def test_live_dialogue_caption_becomes_the_caption_beat(env):
    a = env.video("a.mp4", 30.0)
    plan, _ = env.compile([_beat("d", a, 1.0, 4.0, audio_mode="dialogue", orig=True, caption="Only me!"), _beat("p", a, 6.0, 8.0)])
    assert plan.clips[0].caption_beat == "Only me!" and plan.clips[1].caption_beat is None


def test_transition_longer_than_half_a_clip_is_rejected(env):
    a = env.video("a.mp4", 60.0)
    with pytest.raises(DeclarativeStoryError):
        env.compile([_beat("t", a, 1.0, 2.0, transition_out="xfade_fade", transition_dur_sec=0.9)])


def test_undeclared_reuse_fails_and_declared_reuse_passes(env):
    a = env.video("a.mp4", 60.0)
    first, second = _beat("first", a, 5.0, 9.0), _beat("second", a, 8.0, 12.0)
    with pytest.raises(DeclarativeStoryError, match="Undeclared source reuse"):
        env.compile([first, _beat("mid", env.video("m.mp4", 9.0), 1, 3), second])
    second_ok = dict(second, reuse_of="first")
    plan, _ = env.compile([first, _beat("mid", "a:m.mp4", 1, 3), second_ok])
    assert len(plan.clips) == 3
    with pytest.raises(DeclarativeStoryError, match="no longer overlap"):
        env.compile([first, dict(_beat("late", a, 20.0, 24.0), reuse_of="first")])
    with pytest.raises(DeclarativeStoryError, match="EARLIER"):
        env.compile([dict(first, reuse_of="second"), second])


def test_adjacent_non_overlapping_windows_of_one_file_are_fine(env):
    a = env.video("a.mp4", 60.0)
    plan, _ = env.compile([_beat("p", a, 3.0, 9.0), _beat("q", a, 13.0, 20.0)])
    assert len(plan.clips) == 2


def test_hold_ceiling_rejects_overlong_declared_clip(env):
    a = env.video("a.mp4", 60.0)
    with pytest.raises(DeclarativeStoryError, match="hold ceiling"):
        env.compile([_beat("long", a, 1.0, 11.5)])


def test_stabilised_substitution_rules(env):
    good = env.video("good.mp4", 30.0)
    weak = env.video("weak.mp4", 30.0)
    short = env.video("short.mp4", 30.0)
    black = env.video("flowstate_043_16x9.mp4", 30.0)
    noaudit = env.video("noaudit.mp4", 30.0)
    env.stab("good.mp4", 20.0, 25.0)
    env.stab("weak.mp4", 20.0, 3.0)  # below 8 %
    env.stab("short.mp4", 5.0, 40.0)  # does not cover out + 0.12
    env.stab("flowstate_043_16x9.mp4", 30.0, 90.0)  # blacklisted
    env.stab("noaudit.mp4", 30.0, None)  # no audit record at all
    beats = [_beat(n, s, 1.0, 5.0) for n, s in (("good", good), ("weak", weak), ("short", short), ("black", black), ("noaudit", noaudit))]
    plan, rep = env.compile(beats)
    names = [Path(c.source_path).name for c in plan.clips]
    assert names == ["good_stab.mp4", "weak.mp4", "short.mp4", "flowstate_043_16x9.mp4", "noaudit.mp4"]
    assert rep.stabilized_segments == ["seg_001"]


def test_stab_covers_exactly_out_plus_margin(env):
    s = env.video("edge.mp4", 30.0)
    env.stab("edge.mp4", 5.12, 30.0)
    plan, _ = env.compile([_beat("e", s, 1.0, 5.0)])
    assert Path(plan.clips[0].source_path).name == "edge_stab.mp4"  # 5.12 >= 5.0 + 0.12
    s2 = env.video("edge2.mp4", 30.0)
    env.stab("edge2.mp4", 5.0, 30.0)
    plan, _ = env.compile([_beat("e", s2, 1.0, 5.0)])
    assert Path(plan.clips[0].source_path).name == "edge2.mp4"


def test_sizing_prefers_staying_inside_the_stabilised_file(env):
    s = env.video("p.mp4", 60.0)
    env.stab("p.mp4", 9.0, 50.0)  # stab only reaches ~8.88 s
    plan, _ = env.compile([_beat("p", s, 1.0, 5.0, vo="v")], vo_fn=lambda t, e: 5.0)
    c = plan.clips[0]
    assert Path(c.source_path).name == "p_stab.mp4" and c.out_sec <= 9.0 - 0.12 + 1e-3
    plan, _ = env.compile([_beat("p", s, 1.0, 5.0, vo="v", expand="forward_only")], vo_fn=lambda t, e: 7.8)
    c = plan.clips[0]  # needs ~8.7 s of picture: stab would be exceeded -> falls back to the full original
    assert c.out_sec > 8.88 or Path(c.source_path).name == "p_stab.mp4"


def test_dialogue_clips_are_never_slid_and_prelap_is_clamped_to_available_lead_in(env):
    d = env.video("d.mp4", 30.0)
    s = env.video("s.mp4", 30.0)
    beats = [
        _beat("prev", s, 1.0, 6.0),
        _beat("d", d, 0.30, 5.40, audio_mode="dialogue", orig=True, audio_pre_lap_sec=0.38, caption="Go slow on this road wild elephants cross"),
    ]
    plan, rep = env.compile(beats)
    c = plan.clips[1]
    assert c.audio_pre_lap_sec == pytest.approx(0.3) and c.in_sec == 0.3
    assert rep.prelap_adjustments[0]["requested"] == 0.38
    assert [cap.speaker for cap in plan.captions] == ["conversation", "conversation"]
    assert plan.captions[0].start_sec == pytest.approx(5.0 + 0.18)  # caption follows the previous clip on the timeline
    # lots of lead-in keeps the requested value untouched
    plan, rep = env.compile([beats[0], dict(beats[1], in_sec=2.0, out_sec=6.0)])
    assert plan.clips[1].audio_pre_lap_sec == 0.38 and not rep.prelap_adjustments


def test_stream_ids_come_from_the_flat_manifest(env):
    s = env.video("clip_front_pov_16x9.mp4", 30.0)
    man = {
        "project": "proj",
        "flat_streams": [{
            "stream_id": "clip_front_pov_16x9", "parent_asset_id": "asset_1", "sync_group_id": "sg_clip", "time_window": [0.0, 30.0],
            "view_role": "front_pov", "width": 1920, "height": 1080, "fps": 30.0,
            "flat_video_path": str(env.src / "clip_front_pov_16x9.mp4"), "reframe_recipe": {"mode": "passthrough_flat"},
        }],
    }
    fm = env.project / "01_flat_streams"
    fm.mkdir()
    (fm / "flat_manifest.json").write_text(json.dumps(man))
    FlatManifest.model_validate(man)
    other = env.video("unlisted.mp4", 30.0)
    plan, _ = env.compile([_beat("a", s, 1, 4), _beat("b", other, 1, 4)])
    assert (plan.clips[0].stream_id, plan.clips[0].sync_group_id) == ("clip_front_pov_16x9", "sg_clip")
    assert plan.clips[1].stream_id == "stream_seg_002"


def test_music_off_survives_yaml_boolean_and_source_paths_are_repo_relative(env):
    s = env.video("s.mp4", 30.0)
    beat = _beat("m", s, 1, 4)
    beat["music"] = False  # what an unquoted YAML `off` becomes
    plan, _ = env.compile([beat])
    assert plan.clips[0].music_cue == "off"
    assert plan.clips[0].source_path == "srcs/s.mp4"


def test_compile_is_deterministic(env):
    a, b = env.video("a.mp4", 40.0), env.video("b.mp4", 40.0)
    beats = [_beat("x1", a, 2.0, 5.0, vo="hello there everyone", vo_span=2), _beat("x2", b, 2.0, 5.0)]
    p1, _ = env.compile(beats)
    p2, _ = env.compile(beats)
    assert p1.model_dump() == p2.model_dump()


def test_public_entrypoint_returns_just_the_plan(env):
    a = env.video("a.mp4", 40.0)
    spec = {"plan": {"plan_id": "p", "story_id": "s", "title": "t"}, "roots": {"a": str(env.src)}, "beats": [_beat("only", a, 1, 4)]}
    y = env.tmp / "y.yaml"
    y.write_text(yaml.safe_dump(spec))
    plan = compile_declarative_story_plan(y, env.project, repo_root=env.repo, ensure_memory=False)
    assert isinstance(plan, EditPlan) and plan.plan_id == "p" and len(plan.clips) == 1
