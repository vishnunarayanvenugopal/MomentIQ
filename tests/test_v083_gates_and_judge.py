"""v0.8.3 fail-closed gates: m07 verify hygiene checks, m09 VLM visual grounding, m09 edit judge.

No test instantiates `mlx_vlm`: the VLM is replaced by injectable `vlm_scorer_fn` callables / pure parsers.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from vidx.core.schemas import (
    CaptionCue,
    EditPlan,
    FlatManifest,
    FlatStream,
    ProjectionType,
    ReframeRecipe,
    RenderOutput,
    SourceAsset,
    TimelineClip,
)
import vidx.m07_verify.verify as verify
from vidx.m09_judge import visual_grounding as vg
from vidx.m09_judge.edit_judge import (
    bottom_band_clutter,
    evaluate_edit_and_render_quality,
    title_band_contrast_fraction,
)

# ---------------------------------------------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------------------------------------------


def _clip(seg: str, src: str, in_s: float, out_s: float, **kw: Any) -> TimelineClip:
    base: dict[str, Any] = dict(
        segment_id=seg,
        shot_id=f"shot_{seg}",
        stream_id=f"stream_{seg}",
        sync_group_id="sg",
        view_role="front_pov",
        source_path=src,
        in_sec=in_s,
        out_sec=out_s,
    )
    base.update(kw)
    return TimelineClip(**base)


def _plan(clips: list[TimelineClip], captions: list[CaptionCue] | None = None, w: int = 1920, h: int = 1080) -> EditPlan:
    return EditPlan(
        project="t",
        plan_id="p_t",
        story_id="s",
        title="T",
        format_preset="youtube_vlog_16x9",
        width=w,
        height=h,
        clips=clips,
        captions=captions or [],
    )


def _cue(cid: str, a: float, b: float, text: str = "hello there", style: str = "kinetic_karaoke", speaker: str = "storyteller") -> CaptionCue:
    return CaptionCue(cue_id=cid, start_sec=a, end_sec=b, text=text, style=style, speaker=speaker)  # type: ignore[arg-type]


def _write_video(path: Path, frame_fn, n_frames: int = 45, size: tuple[int, int] = (640, 360), fps: float = 15.0) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    assert vw.isOpened()
    for i in range(n_frames):
        vw.write(frame_fn(i))
    vw.release()
    return path


def _textured_frame(i: int = 0, size: tuple[int, int] = (640, 360)) -> np.ndarray:
    rng = np.random.default_rng(i)
    return np.clip(rng.normal(110, 30, (size[1], size[0], 3)), 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------------------------------------------------
# m07 verify.py
# ---------------------------------------------------------------------------------------------------------------------

SILENCE_STDERR = """
[silencedetect @ 0x1] silence_start: -0.0007
[silencedetect @ 0x1] silence_end: 1.4 | silence_duration: 1.4007
[silencedetect @ 0x1] silence_start: 7.25
"""


def test_parse_silence_intervals_handles_negative_start_and_trailing_open_interval() -> None:
    iv = verify._parse_silence_intervals(SILENCE_STDERR, total_dur=9.0)
    assert iv == [(0.0, 1.4), (7.25, 9.0)]
    assert verify._parse_silence_intervals(SILENCE_STDERR) == [(0.0, 1.4)]


def _three_beat_plan(**kw: Any) -> EditPlan:
    # beats occupy [0,4) [4,8) [8,12)
    return _plan(
        [
            _clip("a", "/x/a.mp4", 0, 4, **kw),
            _clip("b", "/x/b.mp4", 0, 4, music_cue="Diegetic_Only"),
            _clip("c", "/x/c.mp4", 0, 4),
        ]
    )


def test_unexpected_silence_becomes_defect_but_intentional_beat_silence_is_allowed() -> None:
    plan = _three_beat_plan()
    # fully inside the diegetic_only beat (4..8) -> allowed
    assert verify._unexpected_silence_defects(plan, [(4.5, 6.0)]) == []
    # inside a normal music beat -> defect
    d = verify._unexpected_silence_defects(plan, [(1.0, 2.5)])
    assert len(d) == 1 and "Unexpected dead silence" in d[0]
    # straddles out of the silent beat into the next -> not "inside", defect
    assert len(verify._unexpected_silence_defects(plan, [(7.0, 9.0)])) == 1
    # shorter than 1.1s is ignored
    assert verify._unexpected_silence_defects(plan, [(1.0, 2.0)]) == []


def test_adjacent_intentional_silent_beats_merge() -> None:
    plan = _plan(
        [
            _clip("a", "/x/a.mp4", 0, 4, music_cue="off"),
            _clip("b", "/x/b.mp4", 0, 4, music_cue="silence"),
        ]
    )
    assert verify._unexpected_silence_defects(plan, [(3.0, 5.5)]) == []


def test_caption_hygiene_overlap_tail_and_leaked_tags() -> None:
    caps = [
        _cue("c1", 0.0, 2.0),
        _cue("c2", 1.90, 3.0),  # overlaps c1 by 0.10 > 0.04 -> defect
        _cue("c3", 3.0, 3.5, text="ok <laugh> text"),  # leaked tag
        _cue("c4", 9.0, 10.5, style="hook_title"),  # past expected_dur(10.0) + 0.15
        _cue("c5", 0.5, 2.5, style="chapter_stamp"),  # other style: may overlap kinetic cues
    ]
    d = verify._caption_hygiene_defects(_plan([_clip("a", "/x/a.mp4", 0, 10)], caps), expected_dur=10.0)
    joined = "\n".join(d)
    assert "Caption overlap (kinetic_karaoke): c1" in joined
    assert "c3 leaks" in joined
    assert "c4 ends at 10.50s past timeline end" in joined
    assert "c5" not in joined


def test_caption_hygiene_tolerates_tiny_overlap_and_clean_plans() -> None:
    caps = [_cue("c1", 0.0, 2.0), _cue("c2", 2.0 - 0.03, 4.0), _cue("c3", 4.0, 4.0 + 0.15 + 5.9 - 0.15)]
    assert verify._caption_hygiene_defects(_plan([_clip("a", "/x/a.mp4", 0, 10)], caps), expected_dur=10.0) == []


def test_vo_overflow_across_cut_detected_and_span_clips_respected() -> None:
    # two 4s beats; beat 1 has VO spanning only itself
    clips = [
        _clip("seg1", "/x/a.mp4", 0, 4, voiceover_text="one two three", vo_span_clips=1),
        _clip("seg2", "/x/b.mp4", 0, 4),
    ]
    spill = _plan(clips, [_cue("cue_seg1_k0", 0.4, 4.5)])
    d = verify._vo_overflow_defects(spill)
    assert len(d) == 1 and "VO overflow across cut" in d[0] and "seg1" in d[0]

    # a 0.10s spill is inside the 0.12s tolerance
    assert verify._vo_overflow_defects(_plan(clips, [_cue("cue_seg1_k0", 0.4, 4.10)])) == []

    # the same cue is legal when VO spans both clips
    spanned = [
        _clip("seg1", "/x/a.mp4", 0, 4, voiceover_text="one two three", vo_span_clips=2),
        _clip("seg2", "/x/b.mp4", 0, 4),
    ]
    assert verify._vo_overflow_defects(_plan(spanned, [_cue("cue_seg1_k0", 0.4, 4.5)])) == []
    # ...but not if the span's second clip has its own VO (span collapses to 1 clip)
    own = [spanned[0], _clip("seg2", "/x/b.mp4", 0, 4, voiceover_text="own vo")]
    assert len(verify._vo_overflow_defects(_plan(own, [_cue("cue_seg1_k0", 0.4, 4.5)]))) == 1


def test_vo_overflow_ignores_next_beats_cue_inside_an_xfade_overlap() -> None:
    # beat 1 (4s, 1s xfade) ends at 4.0 but the next clip starts at 3.0; beat 2's own VO cue starts at 3.1 and runs to 6.5.
    a = _clip("seg1", "/x/a.mp4", 0, 4, voiceover_text="one two", vo_span_clips=1)
    a.transition_out = "xfade_fade"
    a.transition_dur_sec = 1.0
    b = _clip("seg2", "/x/b.mp4", 0, 4, voiceover_text="three four", vo_span_clips=1)
    cues = [_cue("cue_seg1_k0", 0.4, 2.6), _cue("cue_seg2_k0", 3.1, 6.5)]
    assert verify._vo_overflow_defects(_plan([a, b], cues)) == []
    # ...while beat 1's OWN cue spilling into the fade is still caught
    leaky = [_cue("cue_seg1_k0", 0.4, 4.6), _cue("cue_seg2_k0", 3.1, 6.5)]
    d = verify._vo_overflow_defects(_plan([a, b], leaky))
    assert len(d) == 1 and "seg1" in d[0]


def test_audio_report_length_mismatch_is_defect(tmp_path: Path) -> None:
    plan = _plan([_clip("a", "/x/a.mp4", 0, 10)])
    assert verify._audio_report_defects(tmp_path, plan, 10.0) == []  # no report: nothing to cross-check
    ad = tmp_path / "05_audio"
    ad.mkdir()
    rp = ad / "p_t_audio_report.json"
    rp.write_text(json.dumps({"duration_sec": 10.1}))
    assert verify._audio_report_defects(tmp_path, plan, 10.0) == []
    rp.write_text(json.dumps({"duration_sec": 9.3}))
    assert "VO truncated or A/V drift" in verify._audio_report_defects(tmp_path, plan, 10.0)[0]
    rp.write_text("not json")
    assert "unreadable" in verify._audio_report_defects(tmp_path, plan, 10.0)[0]


def _run_verify(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, plan: EditPlan, actual_dur: float, silences: list[tuple[float, float]]):
    monkeypatch.setattr(verify, "probe_media", lambda p: {"format": {"duration": str(actual_dur)}})
    monkeypatch.setattr(verify, "_run_blackdetect", lambda p: 0)
    monkeypatch.setattr(verify, "_run_silencedetect_intervals", lambda p, total_dur=None: silences)
    monkeypatch.setattr(verify, "measure_loudness", lambda p, target_lufs=-14.0: {"input_i": -14.0, "input_tp": -2.0})
    monkeypatch.setattr(verify, "_build_cut_verify_sheet", lambda v, pl, out: out)
    video = tmp_path / "v.mp4"
    video.write_bytes(b"")
    ro = RenderOutput(
        plan_id=plan.plan_id, format_preset=plan.format_preset, video_path=str(video), otio_path="", filter_graph_path="",
        render_command_path="", duration_sec=actual_dur, width=plan.width, height=plan.height, wall_sec=0.0,
    )
    return verify.run_verify_pipeline(plan, ro, tmp_path / "proj")


def test_run_verify_pipeline_duration_threshold_is_020_and_silence_is_a_defect(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    plan = _three_beat_plan()  # expected 12.0s
    ok = _run_verify(tmp_path, monkeypatch, plan, 12.15, [(4.5, 6.0)])
    assert ok.passed, ok.defects
    assert ok.silence_events == 1

    bad_dur = _run_verify(tmp_path, monkeypatch, plan, 12.30, [])
    assert not bad_dur.passed and any(d.startswith("Duration drift") for d in bad_dur.defects)

    bad_sil = _run_verify(tmp_path, monkeypatch, plan, 12.0, [(0.5, 2.0)])
    assert not bad_sil.passed and any("Unexpected dead silence" in d for d in bad_sil.defects)


def test_run_verify_pipeline_reports_caption_and_vo_defects(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    clips = [_clip("seg1", "/x/a.mp4", 0, 4, voiceover_text="a b c"), _clip("seg2", "/x/b.mp4", 0, 4)]
    plan = _plan(clips, [_cue("cue_seg1_k0", 0.3, 4.6, text="bad <tag>")])
    rep = _run_verify(tmp_path, monkeypatch, plan, 8.0, [])
    assert not rep.passed
    text = "\n".join(rep.defects)
    assert "VO overflow across cut" in text and "leaks" in text


# ---------------------------------------------------------------------------------------------------------------------
# m09 visual_grounding: fail-closed JSON
# ---------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw",
    [
        "",
        "I think the frame looks fine and upright!",
        '{"upright": true, "good_framing": true, "subjects_found": true',  # truncated at max_tokens
        "{not json}",
        "```\nnothing\n```",
    ],
)
def test_parse_vlm_json_fails_closed_on_garbage(raw: str) -> None:
    r = vg._parse_vlm_json(raw)
    assert r["parse_error"] is True
    assert r["upright"] is False and r["good_framing"] is False and r["subjects_found"] is False
    assert r["story_match"] is False


def test_parse_vlm_json_valid_fenced_and_string_bools() -> None:
    r = vg._parse_vlm_json('Sure!\n```json\n{"upright": true, "good_framing": "true", "subjects_found": false, "story_match": true, "scene": "dusty road"}\n```')
    assert r["parse_error"] is False
    assert (r["upright"], r["good_framing"], r["subjects_found"], r["story_match"]) == (True, True, False, True)
    assert r["scene"] == "dusty road"


def test_parse_vlm_json_missing_core_field_fails_closed_for_that_field() -> None:
    r = vg._parse_vlm_json('{"upright": true, "scene": "x"}')
    assert r["parse_error"] is True
    assert r["upright"] is True and r["good_framing"] is False and r["subjects_found"] is False
    assert set(r["missing_fields"]) == {"good_framing", "subjects_found"}
    assert r["story_match"] is None  # was never answered


def test_prompt_carries_story_and_subject_context() -> None:
    p = vg._build_vlm_prompt(["her eyes"], "closing shot of the shop", "shining in her eyes")
    assert "story_match" in p and "shining in her eyes" in p and "her eyes" in p
    # honest gate: the editor's own description of the shot must never be echoed into the VLM prompt
    assert "closing shot of the shop" not in p and "editor's description" not in p
    assert "clearly rotated sideways" in p and "too dark to tell" in p
    assert "Picture-in-Picture" not in p and "Picture-in-Picture" in vg._build_vlm_prompt([], "", "x", is_pip_card=True)
    # no narration -> no story clause, even when an editor description exists
    assert "story_match" not in vg._build_vlm_prompt([], "closing shot of the shop", "")
    assert "zipped tent" in p and "twilight" in p and "headless" in p
    assert "story_match" not in vg._build_vlm_prompt([], "", "")


# ---------------------------------------------------------------------------------------------------------------------
# m09 visual_grounding: audit behaviour (injected scorer, no mlx)
# ---------------------------------------------------------------------------------------------------------------------

GOOD = {"upright": True, "good_framing": True, "subjects_found": True, "story_match": True, "scene": "ok"}


def _src_video(tmp_path: Path, name: str = "trip_x_sub00_front_pov_16x9_stab.mp4", sub: str = "01_stabilized_5min") -> Path:
    return _write_video(tmp_path / "proj" / sub / name, lambda i: _textured_frame(i), n_frames=60)  # 4s @ 15fps


def test_samples_two_frames_per_clip_and_passes_story_context(tmp_path: Path) -> None:
    src = _src_video(tmp_path)
    plan = _plan(
        [_clip("seg1", str(src), 0.0, 4.0, voiceover_text="shining in her eyes", whats_happening="close on her face", expected_visual_subjects=["woman"])]
    )
    calls: list[dict[str, Any]] = []

    def scorer(jpg: Path, ctx: dict[str, Any]) -> dict[str, Any]:
        assert jpg.exists()
        calls.append(ctx)
        return dict(GOOD)

    rep = vg.audit_and_ground_edit_plan_visuals(plan, vlm_scorer_fn=scorer)
    assert [round(c["frac"], 2) for c in calls] == [0.2, 0.65]
    assert "shining in her eyes" in calls[0]["prompt"] and calls[0]["voiceover_text"] == "shining in her eyes"
    assert calls[0]["required_subjects"] == ["woman"]
    assert rep["passed_visual_grounding"] is True
    assert rep["verification_mode"] == "vlm" and rep["unverified_reason"] is None
    assert rep["story_contradiction_failures"] == [] and rep["beats_audited"] == 1


def test_transient_failure_on_second_frame_is_caught(tmp_path: Path) -> None:
    src = _src_video(tmp_path)
    plan = _plan([_clip("seg1", str(src), 0.0, 4.0, voiceover_text="v", whats_happening="w")])

    def scorer(jpg: Path, ctx: dict[str, Any]) -> dict[str, Any]:
        r = dict(GOOD)
        if ctx["frac"] > 0.5:  # whip-pan to a dark ceiling at 65%
            r["good_framing"] = False
        return r

    rep = vg.audit_and_ground_edit_plan_visuals(plan, vlm_scorer_fn=scorer, auto_fix_sibling_angles=False)
    assert rep["passed_visual_grounding"] is False
    assert len(rep["framing_failures"]) == 1


def test_story_contradiction_blocks_pass(tmp_path: Path) -> None:
    src = _src_video(tmp_path)
    plan = _plan([_clip("seg1", str(src), 0.0, 4.0, voiceover_text="locked inside a zipped tent", whats_happening="fear")])

    def scorer(jpg: Path, ctx: dict[str, Any]) -> dict[str, Any]:
        r = dict(GOOD)
        r["story_match"] = ctx["frac"] < 0.5
        return r

    rep = vg.audit_and_ground_edit_plan_visuals(plan, vlm_scorer_fn=scorer, auto_fix_sibling_angles=False)
    assert len(rep["story_contradiction_failures"]) == 1
    assert rep["story_contradiction_failures"][0]["segment_id"] == "seg1"
    assert rep["passed_visual_grounding"] is False


def test_missing_story_match_answer_fails_closed_when_narration_present(tmp_path: Path) -> None:
    src = _src_video(tmp_path)
    plan = _plan([_clip("seg1", str(src), 0.0, 4.0, voiceover_text="narration")])
    no_story = {k: v for k, v in GOOD.items() if k != "story_match"}
    rep = vg.audit_and_ground_edit_plan_visuals(plan, vlm_scorer_fn=lambda j, c: dict(no_story), auto_fix_sibling_angles=False)
    assert rep["passed_visual_grounding"] is False and len(rep["story_contradiction_failures"]) == 1

    # no narration/description -> story_match is not required
    plan2 = _plan([_clip("seg1", str(src), 0.0, 4.0)])
    assert vg.audit_and_ground_edit_plan_visuals(plan2, vlm_scorer_fn=lambda j, c: dict(no_story))["passed_visual_grounding"] is True


def test_unparseable_scorer_reply_fails_closed(tmp_path: Path) -> None:
    src = _src_video(tmp_path)
    plan = _plan([_clip("seg1", str(src), 0.0, 4.0)])
    rep = vg.audit_and_ground_edit_plan_visuals(plan, vlm_scorer_fn=lambda j, c: "total nonsense, no json", auto_fix_sibling_angles=False)
    assert rep["passed_visual_grounding"] is False
    assert len(rep["vlm_parse_failures"]) == 1 and rep["beats"][0]["parse_error"] is True
    assert len(rep["orientation_failures"]) == 1  # upright defaulted to False, not True


def test_scorer_exception_fails_closed(tmp_path: Path) -> None:
    src = _src_video(tmp_path)
    plan = _plan([_clip("seg1", str(src), 0.0, 4.0)])

    def boom(jpg: Path, ctx: dict[str, Any]) -> dict[str, Any]:
        raise RuntimeError("gpu busy")

    rep = vg.audit_and_ground_edit_plan_visuals(plan, vlm_scorer_fn=boom, auto_fix_sibling_angles=False)
    assert rep["passed_visual_grounding"] is False and len(rep["vlm_parse_failures"]) == 1


def test_unreadable_source_fails_closed(tmp_path: Path) -> None:
    plan = _plan([_clip("seg1", str(tmp_path / "missing.mp4"), 0.0, 4.0)])
    rep = vg.audit_and_ground_edit_plan_visuals(plan, vlm_scorer_fn=lambda j, c: dict(GOOD))
    assert rep["passed_visual_grounding"] is False and len(rep["unreadable_failures"]) == 1


def test_vlm_disabled_outside_pytest_is_unverified_unless_geometric_only_allowed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    src = _src_video(tmp_path)
    plan = _plan([_clip("seg1", str(src), 0.0, 4.0)])
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)

    rep = vg.audit_and_ground_edit_plan_visuals(plan, use_vlm=False)
    assert rep["passed_visual_grounding"] is False
    assert rep["unverified_reason"] == "vlm_disabled" and rep["verification_mode"] == "geometric_only"

    ok = vg.audit_and_ground_edit_plan_visuals(plan, use_vlm=False, allow_geometric_only=True)
    assert ok["passed_visual_grounding"] is True
    assert ok["unverified_reason"] == "vlm_disabled" and ok["geometric_only_accepted"] is True


def test_vlm_load_failure_is_unverified_not_silent_pass(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    src = _src_video(tmp_path)
    plan = _plan([_clip("seg1", str(src), 0.0, 4.0)])
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    monkeypatch.delenv("VIDX_DISABLE_VLM", raising=False)
    monkeypatch.setitem(sys.modules, "mlx_vlm", None)  # forces ImportError; never touches the GPU
    rep = vg.audit_and_ground_edit_plan_visuals(plan, use_vlm=True)
    assert rep["passed_visual_grounding"] is False and rep["unverified_reason"] == "vlm_unavailable"


def test_pillarboxed_frame_fails_geometric_check(tmp_path: Path) -> None:
    def pillar(i: int) -> np.ndarray:
        f = np.zeros((360, 640, 3), np.uint8)
        f[:, 220:420] = _textured_frame(i, (200, 360))
        return f

    src = _write_video(tmp_path / "p" / "pillar.mp4", pillar, n_frames=30)
    plan = _plan([_clip("seg1", str(src), 0.0, 2.0)])
    rep = vg.audit_and_ground_edit_plan_visuals(plan, vlm_scorer_fn=lambda j, c: dict(GOOD), auto_fix_sibling_angles=False)
    assert rep["passed_visual_grounding"] is False and len(rep["orientation_failures"]) == 1


def test_geometric_check_flags_flat_bars_but_not_dark_textured_night_edges() -> None:
    rng = np.random.default_rng(7)
    mid = rng.integers(60, 200, (360, 200, 3), dtype=np.uint8)
    bars = np.zeros((360, 640, 3), np.uint8)
    bars[:, 220:420] = mid
    assert vg.check_geometric_16x9_integrity(bars)["is_pillarboxed_vertical"] is True
    noisy = bars.copy()
    noisy[:, :220] = rng.integers(0, 3, (360, 220, 3), dtype=np.uint8)  # codec noise on a real black bar
    noisy[:, 420:] = rng.integers(0, 3, (360, 220, 3), dtype=np.uint8)
    assert vg.check_geometric_16x9_integrity(noisy)["is_pillarboxed_vertical"] is True
    # night selfie: dark, textured edges (mean < 11, std well above codec noise) around a lit face -> NOT a pillarbox
    night = rng.integers(0, 24, (360, 640, 3), dtype=np.uint8)
    night[:, 220:420] = rng.integers(40, 80, (360, 200, 3), dtype=np.uint8)
    night[:, :96] = (rng.random((360, 96, 1)) ** 6 * 70).astype(np.uint8)  # vignette ramp: mean ~10, std ~17
    night[:, -96:] = (rng.random((360, 96, 1)) ** 6 * 70).astype(np.uint8)
    assert vg.check_geometric_16x9_integrity(night)["is_pillarboxed_vertical"] is False


def test_rendered_mp4_mode_samples_rendered_timeline_window(tmp_path: Path) -> None:
    src = _src_video(tmp_path)  # source is irrelevant in rendered mode
    # render: first 2s dark-gray "A" frames then 2s light "B" frames; two 2s clips
    def render_frame(i: int) -> np.ndarray:
        return np.full((360, 640, 3), 90 if i < 30 else 160, np.uint8) + (_textured_frame(i)[:, :, :] // 8)

    rendered = _write_video(tmp_path / "r.mp4", render_frame, n_frames=60)
    plan = _plan([_clip("seg1", str(src), 0.0, 2.0), _clip("seg2", str(src), 2.0, 4.0)])
    seen: list[tuple[str, str, float]] = []

    def scorer(jpg: Path, ctx: dict[str, Any]) -> dict[str, Any]:
        img = cv2.imread(str(jpg))
        seen.append((ctx["segment_id"], ctx["file"], float(img.mean())))
        return dict(GOOD)

    rep = vg.audit_and_ground_edit_plan_visuals(plan, vlm_scorer_fn=scorer, rendered_mp4=rendered)
    assert rep["frame_source"] == "rendered" and rep["passed_visual_grounding"] is True
    assert {s[1] for s in seen} == {"r.mp4"}
    seg1 = [m for s, _, m in seen if s == "seg1"]
    seg2 = [m for s, _, m in seen if s == "seg2"]
    assert len(seg1) == len(seg2) == 2 and max(seg1) < min(seg2)  # seg1 window is dark, seg2 window is light

    missing = vg.audit_and_ground_edit_plan_visuals(plan, vlm_scorer_fn=scorer, rendered_mp4=tmp_path / "nope.mp4")
    assert missing["passed_visual_grounding"] is False and len(missing["unreadable_failures"]) == 2


# --- sibling resolution ---------------------------------------------------------------------------------------------


def test_sibling_resolution_spans_stab_and_flat_dirs_and_strips_stab(tmp_path: Path) -> None:
    proj = tmp_path / "proj"
    stab = proj / "01_stabilized_5min"
    flat = proj / "01_flat_streams"
    stab.mkdir(parents=True)
    flat.mkdir(parents=True)
    src = stab / "trip_20251221_019_sub01_rear_selfie_16x9_stab.mp4"
    for p in (src, stab / "trip_20251221_019_sub00_front_pov_16x9_stab.mp4", flat / "trip_20251221_019_sub00_front_right_16x9.mp4",
              flat / "trip_20251221_0190_sub00_front_left_16x9.mp4"):
        p.write_bytes(b"x")

    # differing sub-index, stabilized sibling
    assert vg._resolve_sibling_paths(src, "rear_selfie", "front_pov") == [stab / "trip_20251221_019_sub00_front_pov_16x9_stab.mp4"]
    # sibling exists only as a raw flat stream (no `_stab`)
    assert vg._resolve_sibling_paths(src, "rear_selfie", "front_right") == [flat / "trip_20251221_019_sub00_front_right_16x9.mp4"]
    # a different recording that merely shares a numeric prefix must not match
    assert vg._resolve_sibling_paths(src, "rear_selfie", "front_left") == []
    # mislabelled view_role: lens is taken from the filename
    assert vg._resolve_sibling_paths(src, "front_pov", "front_right") == [flat / "trip_20251221_019_sub00_front_right_16x9.mp4"]
    assert vg._resolve_sibling_paths(src, "front_pov", "rear_selfie") == []  # file already IS rear_selfie


def test_auto_swap_to_flat_stream_sibling_when_stab_angle_fails(tmp_path: Path) -> None:
    proj = tmp_path / "proj"
    bad = _write_video(proj / "01_stabilized_5min" / "trip_a_sub01_rear_selfie_16x9_stab.mp4", lambda i: _textured_frame(i), n_frames=60)
    good = _write_video(proj / "01_flat_streams" / "trip_a_sub00_front_pov_16x9.mp4", lambda i: _textured_frame(i + 1), n_frames=60)
    plan = _plan([_clip("seg1", str(bad), 0.0, 4.0, view_role="rear_selfie", expected_visual_subjects=["sheep"])])

    def scorer(jpg: Path, ctx: dict[str, Any]) -> dict[str, Any]:
        r = dict(GOOD)
        if ctx["file"] == bad.name:
            r["subjects_found"] = False
        return r

    rep = vg.audit_and_ground_edit_plan_visuals(plan, vlm_scorer_fn=scorer)
    assert rep["passed_visual_grounding"] is True
    assert rep["auto_angle_swaps"][0]["new_file"] == good.name
    assert plan.clips[0].view_role == "front_pov" and Path(plan.clips[0].source_path).name == good.name


# ---------------------------------------------------------------------------------------------------------------------
# m09 edit_judge
# ---------------------------------------------------------------------------------------------------------------------


def _manifest_for(flat_path: Path, stream_id: str = "fs_real", lrv: bool = True) -> FlatManifest:
    pa = SourceAsset(
        asset_id="a_lrv",
        source_uri="file:///tmp/x.lrv",
        local_path=str(flat_path),
        filename="x.lrv",
        file_size_bytes=1,
        projection_type=ProjectionType.DFISHEYE_SINGLE_STREAM if lrv else ProjectionType.STANDARD_RECTILINEAR,
        width=640 if lrv else 1920,
        height=360 if lrv else 1080,
    )
    fs = FlatStream(
        stream_id=stream_id,
        parent_asset_id="a_lrv",
        sync_group_id="sg",
        time_window=(0.0, 60.0),
        view_role="front_pov",
        width=1920,
        height=1080,
        fps=30.0,
        flat_video_path=str(flat_path),
        reframe_recipe=ReframeRecipe(mode="locked_angle"),
    )
    return FlatManifest(project="t", parent_assets=[pa], flat_streams=[fs])


def test_flat_stream_lookup_falls_back_to_normalized_filename_stem() -> None:
    flat = Path("/p/01_flat_streams/trip_x_front_pov_16x9.mp4")
    fm = _manifest_for(flat)
    plan = _plan([_clip("seg_001", "/p/01_stabilized_5min/trip_x_front_pov_16x9_stab.mp4", 0, 5, stream_id="stream_seg_001")])
    rep = evaluate_edit_and_render_quality(plan, fm)
    assert [i["issue"] for i in rep["issues"]["clarity"]] == ["lrv_low_pixel_density"]
    assert rep["unresolved_stream_lookups"] == []

    # a source that is in no manifest is reported as unresolved instead of silently skipping the check
    orphan = _plan([_clip("seg_002", "/p/elsewhere/unknown.mp4", 0, 5, stream_id="stream_seg_002")])
    assert evaluate_edit_and_render_quality(orphan, fm)["unresolved_stream_lookups"] == ["seg_002"]


def _fm_std() -> FlatManifest:
    return _manifest_for(Path("/p/std.mp4"), lrv=False)


def test_non_adjacent_window_reuse_is_flagged() -> None:
    plan = _plan(
        [
            _clip("s1", "/p/a_front_pov_16x9.mp4", 10, 16),
            _clip("s2", "/p/b_front_pov_16x9.mp4", 0, 6),
            _clip("s3", "/p/a_front_pov_16x9_stab.mp4", 14, 20, view_role="rear_selfie"),  # overlaps s1 by 2s, `_stab` normalized
        ]
    )
    pacing = evaluate_edit_and_render_quality(plan, _fm_std())["issues"]["pacing"]
    dup = [i for i in pacing if i["issue"] == "duplicate_clip_window_reuse"]
    assert len(dup) == 1 and dup[0]["segment_id"] == "s3" and dup[0]["first_segment_id"] == "s1" and dup[0]["overlap_sec"] == 2.0


def test_window_reuse_below_threshold_or_adjacent_or_other_file_is_not_flagged() -> None:
    def dups(clips: list[TimelineClip]) -> int:
        pacing = evaluate_edit_and_render_quality(_plan(clips), _fm_std())["issues"]["pacing"]
        return sum(i["issue"] == "duplicate_clip_window_reuse" for i in pacing)

    mid = _clip("s2", "/p/b.mp4", 0, 6)
    assert dups([_clip("s1", "/p/a.mp4", 10, 16), mid, _clip("s3", "/p/a.mp4", 15, 20)]) == 0  # 1.0s overlap < 1.5s
    assert dups([_clip("s1", "/p/a.mp4", 10, 16), _clip("s3", "/p/a.mp4", 12, 18)]) == 0  # adjacent
    assert dups([_clip("s1", "/p/a.mp4", 10, 16), mid, _clip("s3", "/p/c.mp4", 10, 16)]) == 0  # different file
    assert dups([_clip("s1", "/p/a.mp4", 10, 16), mid, _clip("s3", "/p/a.mp4", 14.5, 20)]) == 1  # exactly 1.5s


def test_long_static_hold_threshold_is_10_2_net_seconds() -> None:
    def holds(clip: TimelineClip, nxt: bool = False) -> list[dict[str, Any]]:
        clips = [clip] + ([_clip("tail", "/p/z.mp4", 0, 3)] if nxt else [])
        pacing = evaluate_edit_and_render_quality(_plan(clips), _fm_std())["issues"]["pacing"]
        return [i for i in pacing if i["issue"] == "long_static_single_angle_hold"]

    assert holds(_clip("s1", "/p/a.mp4", 0, 10.2)) == []
    h = holds(_clip("s1", "/p/a.mp4", 0, 10.5))
    assert len(h) == 1 and h[0]["dur_sec"] == 10.5
    # crossfade overlap is subtracted: 10.6 - 0.5 = 10.1 net
    assert holds(_clip("s1", "/p/a.mp4", 0, 10.6, transition_out="xfade_fade", transition_dur_sec=0.5), nxt=True) == []


def test_craft_score_is_not_vanity_and_bar_is_tightened() -> None:
    # Many VFX modes used, no defects -> exactly 5.0 baseline; modes are no longer a bonus and nothing is capped by them.
    modes = ["depth_title_behind_subject", "location_dossier_hud_card", "horizon_tracked_pin_callout"]
    clips = [_clip(f"s{i}", f"/p/f{i}.mp4", 0, 4, visual_effect=m) for i, m in enumerate(modes)]
    rep = evaluate_edit_and_render_quality(_plan(clips), _fm_std())
    assert rep["rubric_scores"]["caption_and_vfx_craft"] == 5.0 and rep["passed_cinema_bar"] is True

    # one clip using a single mode also scores 5.0 (the old formula gave 3.95 here)
    one = evaluate_edit_and_render_quality(_plan([_clip("s0", "/p/f.mp4", 0, 4, visual_effect=modes[0])]), _fm_std())
    assert one["rubric_scores"]["caption_and_vfx_craft"] == 5.0

    # measured collision costs 0.8 and blocks the bar
    caps = [_cue("ch", 0.0, 3.0, text="CHAPTER 1", style="chapter_stamp", speaker="title")]
    bad = evaluate_edit_and_render_quality(_plan(clips, caps), _fm_std())
    assert bad["rubric_scores"]["caption_and_vfx_craft"] == 4.2
    assert bad["passed_cinema_bar"] is False and len(bad["issues"]["vfx_and_captions"]) == 1


def test_variety_deduction_only_for_long_plans() -> None:
    def long_plan(n: int, modes: int) -> EditPlan:
        cl = []
        for i in range(n):
            vfx = ["depth_title_behind_subject", "location_dossier_hud_card", "horizon_tracked_pin_callout"][i % 3] if i < modes else None
            cl.append(_clip(f"s{i}", f"/p/f{i}.mp4", 0, 4, visual_effect=vfx))
        return _plan(cl)

    short = evaluate_edit_and_render_quality(long_plan(19, 0), _fm_std())
    assert short["rubric_scores"]["caption_and_vfx_craft"] == 5.0 and short["passed_cinema_bar"] is True

    flat20 = evaluate_edit_and_render_quality(long_plan(20, 2), _fm_std())
    assert flat20["rubric_scores"]["caption_and_vfx_craft"] == 4.6
    assert flat20["passed_cinema_bar"] is False
    assert flat20["issues"]["vfx_and_captions"][0]["issue"] == "insufficient_vfx_variety"

    varied = evaluate_edit_and_render_quality(long_plan(20, 3), _fm_std())
    assert varied["rubric_scores"]["caption_and_vfx_craft"] == 5.0 and varied["passed_cinema_bar"] is True


def test_cinema_bar_requires_score_450_and_no_pacing_issues() -> None:
    plan = _plan([_clip("s1", "/p/a.mp4", 0, 11.0)])  # one 11s hold -> pacing issue only
    rep = evaluate_edit_and_render_quality(plan, _fm_std())
    assert rep["overall_judge_score_out_of_5"] >= 4.5  # score alone would have passed the old bar
    assert rep["passed_cinema_bar"] is False


# --- pixel-level helpers --------------------------------------------------------------------------------------------


def _with_title(frame: np.ndarray) -> np.ndarray:
    out = frame.copy()
    cv2.putText(out, "WAYANAD", (60, 130), cv2.FONT_HERSHEY_DUPLEX, 3.0, (255, 255, 255), 6, cv2.LINE_AA)
    return out


def test_title_band_contrast_detects_erased_and_washed_out_titles() -> None:
    dark = np.full((360, 640, 3), 40, np.uint8)
    assert title_band_contrast_fraction(_with_title(dark)) > 0.004
    assert title_band_contrast_fraction(dark) < 0.0005  # title erased by matte
    white_sky = np.full((360, 640, 3), 245, np.uint8)
    assert title_band_contrast_fraction(_with_title(white_sky)) < 0.0010  # white-on-white: illegible


def test_bottom_band_clutter_distinguishes_caption_from_chart() -> None:
    base = np.full((360, 640, 3), 30, np.uint8)
    caption = base.copy()
    cv2.putText(caption, "ON THE ROAD AGAIN", (150, 322), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
    assert bottom_band_clutter(caption)["clutter"] is False
    chart = caption.copy()
    chart[290:335, 10:70] = 230  # elevation-chart panel reaching the side margins
    chart[290:335, 580:630] = 230
    assert bottom_band_clutter(chart)["clutter"] is True


def test_rendered_pass_samples_two_frames_per_clip_and_scores_measured_layout_defects(tmp_path: Path) -> None:
    dark = np.full((360, 640, 3), 40, np.uint8)
    clutter = dark.copy()
    clutter[290:335, 10:90] = 230
    clutter[290:335, 560:630] = 230

    plan_clips = [
        _clip("s1", "/p/a.mp4", 0, 2, visual_effect="depth_title_behind_subject"),
        _clip("s2", "/p/b.mp4", 0, 2, visual_effect="route_elevation_map_card"),
    ]
    caps = [_cue("cap_route", 2.2, 3.8)]
    plan = _plan(plan_clips, caps)

    def frames(i: int) -> np.ndarray:
        t = i / 15.0
        base = _textured_frame(i) // 4  # textured but dark; no glyph-like bright strokes
        if t < 2.0:
            return base  # clip 1: depth title never rendered -> illegible
        return np.maximum(base, clutter)  # clip 2: chart clutter across the lower third

    video = _write_video(tmp_path / "render.mp4", frames, n_frames=60)
    rep = evaluate_edit_and_render_quality(plan, _fm_std(), rendered_mp4=video)
    assert rep["pixel_audit_performed"] is True
    # 2 frames per clip + 1 caption-midpoint frame for the route-map clip
    assert rep["rendered_frames_sampled"] == 5 and rep["rendered_frames_unreadable"] == 0
    kinds = sorted(i["issue"] for i in rep["issues"]["vfx_and_captions"])
    assert kinds == ["low_title_hud_contrast", "lower_third_caption_collides_with_route_map_clutter"]
    assert rep["rubric_scores"]["caption_and_vfx_craft"] == round(5.0 - 0.6 - 0.8, 2)
    assert rep["passed_cinema_bar"] is False

    # legible title + clean lower third -> no measured defects
    def clean(i: int) -> np.ndarray:
        t = i / 15.0
        base = np.full((360, 640, 3), 40, np.uint8)
        return _with_title(base) if t < 2.0 else base

    video2 = _write_video(tmp_path / "render_clean.mp4", clean, n_frames=60)
    rep2 = evaluate_edit_and_render_quality(plan, _fm_std(), rendered_mp4=video2)
    assert rep2["issues"]["vfx_and_captions"] == []
    assert rep2["rubric_scores"]["caption_and_vfx_craft"] == 5.0


def test_rendered_pass_dedupes_color_issue_across_two_frames(tmp_path: Path) -> None:
    # blown-out frames in both samples must count once per clip, not once per frame
    video = _write_video(tmp_path / "blown.mp4", lambda i: np.full((360, 640, 3), 255, np.uint8) - (_textured_frame(i) // 64), n_frames=45)
    plan = _plan([_clip("s1", "/p/a.mp4", 0, 3)])
    rep = evaluate_edit_and_render_quality(plan, _fm_std(), rendered_mp4=video)
    assert rep["rendered_frames_sampled"] == 2
    assert sum(i["issue"] == "blown_sky_highlights" for i in rep["issues"]["color"]) == 1
