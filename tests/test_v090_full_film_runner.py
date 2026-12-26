"""v0.9.0 full-film runner tests: stage parsing, VO mode resolution, plan preflight on synthetic media, cache-only VO lookup,
and structural checks of the 6-chapter story YAML (the real-footage compile is skipped when the project media is absent)."""

from __future__ import annotations

import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from vidx.m04_director import build_v090_full_film as B

YAML_PATH = Path(__file__).resolve().parents[1] / "configs" / "story_v090_full_6ch_film.yaml"


def test_parse_stages():
    assert B.parse_stages("compile") == ["compile"]
    assert B.parse_stages("compile, audio") == ["compile", "audio"]
    assert B.parse_stages("all") == list(B.STAGES)
    with pytest.raises(ValueError):
        B.parse_stages("compile,bogus")


def test_resolve_vo_mode():
    assert B.resolve_vo_mode("auto", ["compile"]) == "estimate"
    assert B.resolve_vo_mode("auto", ["compile", "audio"]) == "synth"
    assert B.resolve_vo_mode("auto", ["render"]) == "synth"
    assert B.resolve_vo_mode("estimate", ["render"]) == "estimate"


def test_cache_only_miss_returns_none(tmp_path):
    from vidx.m05_audio.storyteller_tts import pre_synthesize_calm_narration

    wav, dur, tag = pre_synthesize_calm_narration("never synthesised line", tmp_path, cache_only=True)
    assert wav is None and dur == 0.0 and tag == "cache_miss"


def test_cached_or_estimated_vo_fn_falls_back_to_wpm(tmp_path):
    fn = B.make_cached_or_estimated_vo_fn(tmp_path)
    d = fn("one two three four five six seven eight nine ten", None)
    assert d > 1.0
    assert fn.stats == {"cache_hits": 0, "estimated": 1}


def _make_mp4(path: Path, w: int, h: int, secs: float = 3.0) -> None:
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", f"testsrc=size={w}x{h}:rate=30:duration={secs}", "-pix_fmt", "yuv420p", str(path)],
        check=True,
    )


def _plan(paths, windows):
    clips = [SimpleNamespace(source_path=str(p), in_sec=i, out_sec=o, segment_id=f"c{n}", whats_happening="x", speed=1.0) for n, (p, (i, o)) in enumerate(zip(paths, windows))]
    return SimpleNamespace(clips=clips)


def test_preflight_flags_missing_portrait_and_long_hold(tmp_path):
    good = tmp_path / "good.mp4"
    portrait = tmp_path / "portrait.mp4"
    _make_mp4(good, 320, 180)
    _make_mp4(portrait, 180, 320)
    plan = _plan([good, portrait, tmp_path / "missing.mp4", good], [(0.2, 2.5), (0.2, 2.5), (0.0, 2.0), (0.0, 11.0)])
    rep = B.preflight_plan(plan, repo_root=tmp_path)
    assert rep["passed"] is False
    assert len(rep["missing_files"]) == 1
    assert len(rep["not_upright_or_landscape"]) == 1
    assert len(rep["holds_over_9_8s"]) == 1


def test_preflight_passes_clean_plan(tmp_path):
    good = tmp_path / "good.mp4"
    _make_mp4(good, 320, 180)
    rep = B.preflight_plan(_plan([good, good], [(0.1, 1.2), (1.5, 2.8)]), repo_root=tmp_path)
    assert rep["passed"] is True and not rep["missing_files"]


def test_poondi_clip_selection():
    plan = _plan(["a/01_flat_streams_v2/x.mp4", "a/01_flat_streams/y.mp4"], [(0, 1), (0, 1)])
    got = B.poondi_jeep_dance_clips(plan)
    assert [g["file"] for g in got] == ["x.mp4"]


def test_story_yaml_structure():
    doc = yaml.safe_load(YAML_PATH.read_text())
    assert doc["version"] == "0.9.0"
    assert {"full", "way", "mem", "v2"} <= set(doc["roots"])
    assert doc["roots"]["v2"].endswith("01_flat_streams_v2")
    beats = doc["beats"]
    ids = [b["id"] for b in beats]
    assert len(ids) == len(set(ids))
    assert 150 <= len(beats) <= 185
    pm = doc["packet_moments"]
    assert len(pm) == 16
    assert all(m[1] in ids for m in pm)
    # all six chapters present, and the v0.8.3 cliffhanger trailer is gone
    for prefix in ("cold_", "ch1_", "ch2_", "ch3_", "ch4_", "ch5_", "ch6_"):
        assert any(i.startswith(prefix) for i in ids), prefix
    assert not any(i.startswith("ch2_5") for i in ids)


@pytest.mark.skipif(not (B.PROJECT_DIR / "01_flat_streams_v2").exists(), reason="project media not present")
def test_real_project_compiles_clean():
    from vidx.m04_director.v083_declarative_compiler import compile_declarative_story_plan_with_report

    fn = B.make_cached_or_estimated_vo_fn(B.VO_CACHE_DIR)
    plan, _ = compile_declarative_story_plan_with_report(B.STORY_YAML, B.PROJECT_DIR, pre_synthesize_vo_fn=fn, repo_root=B.REPO_ROOT)
    rep = B.preflight_plan(plan, decode_check=False)
    assert not rep["missing_files"] and not rep["holds_over_9_8s"]
    total = sum(c.out_sec - c.in_sec for c in plan.clips)
    assert total > 17 * 60
