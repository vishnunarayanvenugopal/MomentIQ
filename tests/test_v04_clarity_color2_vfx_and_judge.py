import subprocess
from pathlib import Path

from vidx.core.schemas import (
    AspectPreset,
    EditPlan,
    FlatManifest,
    FlatStream,
    ProjectionType,
    ReframeRecipe,
    SourceAsset,
    TimelineClip,
)
from vidx.m02_triage.triage import compute_effective_density_ratio, evaluate_shot_vqa
from vidx.m06_render.color import build_clip_color_grade_filter, ensure_cinema_cube_luts
from vidx.m06_render.vfx import ensure_rendered_vfx_clip
from vidx.m09_judge.edit_judge import evaluate_edit_and_render_quality


def _make_test_clip(path: Path, dur: float = 1.6) -> Path:
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"testsrc2=s=640x360:r=15:d={dur}",
            "-f",
            "lavfi",
            "-i",
            f"sine=f=320:d={dur}",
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
    return path


def test_clarity_density_gate_flags_lrv_proxy_vs_insv(tmp_path: Path) -> None:
    lrv_asset = SourceAsset(
        asset_id="a_lrv",
        source_uri="file:///tmp/test.lrv",
        local_path="/tmp/test.lrv",
        filename="LRV_20251222_074653_01_077.lrv",
        file_size_bytes=1000,
        projection_type=ProjectionType.DFISHEYE_SINGLE_STREAM,
        width=1664,
        height=832,
    )
    insv_asset = SourceAsset(
        asset_id="a_insv",
        source_uri="file:///tmp/test.insv",
        local_path="/tmp/test.insv",
        filename="VID_20251222_074653_00_077.insv",
        file_size_bytes=5000,
        projection_type=ProjectionType.DFISHEYE_DUAL_STREAM,
        width=2880,
        height=2880,
    )
    stream = FlatStream(
        stream_id="fs_1",
        parent_asset_id="a_lrv",
        sync_group_id="sg_1",
        time_window=(0.0, 2.0),
        view_role="front_pov",
        aspect=AspectPreset.LANDSCAPE_16_9,
        width=1920,
        height=1080,
        fps=30.0,
        flat_video_path=str(_make_test_clip(tmp_path / "src.mp4")),
        reframe_recipe=ReframeRecipe(mode="locked_angle", h_fov=82.0, ih_fov=196.0),
    )

    d_lrv = compute_effective_density_ratio(lrv_asset, stream, target_render_w=1920)
    d_insv = compute_effective_density_ratio(insv_asset, stream, target_render_w=1920)
    assert d_lrv < 0.25
    assert d_insv > 0.60

    vqa_lrv = evaluate_shot_vqa(Path(stream.flat_video_path), 0.0, 1.2, tmp_path / "kf.jpg", density_ratio=d_lrv)
    assert vqa_lrv.clarity_tier == "PROXY_LOW_RES"


def test_color_grading_v2_black_anchored_33_luts_and_cas(tmp_path: Path) -> None:
    luts = ensure_cinema_cube_luts(tmp_path / "luts_v2", size=33)
    for name, p in luts.items():
        txt = p.read_text(encoding="utf-8").splitlines()
        assert "LUT_3D_SIZE 33" in txt[1]
        # Pure black entry (first RGB triplet after 4 header lines) must stay anchored at 0.00000!
        r0, g0, b0 = (float(x) for x in txt[4].split())
        assert r0 <= 0.001 and g0 <= 0.001 and b0 <= 0.001, f"{name} lifted pure black: {(r0, g0, b0)}"
        # Pure white entry (last RGB triplet) & mid-grey neutral diagonal must stay untinted (Color Grading 3.0 naturalism!)
        rw, gw, bw = (float(x) for x in txt[-1].split())
        assert rw >= 0.995 and gw >= 0.995 and bw >= 0.995, f"{name} dulled pure white: {(rw, gw, bw)}"
        mid_idx = 4 + 16 * (33 * 33 + 33 + 1)
        rm, gm, bm = (float(x) for x in txt[mid_idx].split())
        assert max(rm, gm, bm) - min(rm, gm, bm) <= 0.003, f"{name} tinted neutral mid-grey: {(rm, gm, bm)}"

    vid = _make_test_clip(tmp_path / "grade_src.mp4")
    vf = build_clip_color_grade_filter(str(vid), 0.0, 1.2, preset_name="forest_reserve_emerald", lut_dir=tmp_path / "luts_v2")
    assert "lut3d=" in vf and "cas=strength=" in vf


def test_declarative_5_mode_vfx_and_6_rubric_edit_judge(tmp_path: Path) -> None:
    src = _make_test_clip(tmp_path / "vfx_in.mp4", dur=1.8)
    cache_d = tmp_path / "vfx_cache"

    for mode, params in [
        ("depth_kinetic_split_callout", {"headline": "RS. 500", "eyebrow": "LIFELINE"}),
        ("horizon_tracked_pin_callout", {"label": "WILD ELEPHANT", "sublabel": "10 FT", "anchor_xy": [0.55, 0.48]}),
        ("starlight_bokeh_parallax_title", {"title": "SEA OF STARS", "eyebrow": "WAYANAD"}),
        ("subject_pop_freeze_cutout", {"title": "CHECHI'S KITCHEN", "hold_sec": 0.45}),
    ]:
        out = ensure_rendered_vfx_clip(str(src), 0.0, 1.2, mode, params, cache_d, width=320, height=180, fps=15.0)
        assert out is not None and out.exists() and out.stat().st_size > 4_000

    pa = SourceAsset(
        asset_id="a_hi",
        source_uri="file:///tmp/hi.mp4",
        local_path=str(src),
        filename="flowstate_019.mp4",
        file_size_bytes=2000,
        projection_type=ProjectionType.STANDARD_RECTILINEAR,
        width=1920,
        height=1080,
    )
    fs = FlatStream(
        stream_id="fs_hi",
        parent_asset_id="a_hi",
        sync_group_id="sg_hi",
        time_window=(0.0, 1.8),
        view_role="passthrough_flat",
        aspect=AspectPreset.LANDSCAPE_16_9,
        width=1920,
        height=1080,
        fps=30.0,
        flat_video_path=str(src),
        reframe_recipe=ReframeRecipe(mode="passthrough_flat"),
    )
    fm = FlatManifest(project="test", parent_assets=[pa], flat_streams=[fs])
    plan = EditPlan(
        project="test",
        plan_id="p_test",
        story_id="s_test",
        title="Test",
        format_preset="youtube_vlog_16x9",
        width=1920,
        height=1080,
        clips=[
            TimelineClip(
                segment_id="seg_01",
                shot_id="s_01",
                stream_id="fs_hi",
                sync_group_id="sg_hi",
                view_role="passthrough_flat",
                source_path=str(src),
                in_sec=0.0,
                out_sec=1.5,
                visual_effect="depth_kinetic_split_callout",
                vfx_params={"headline": "RS. 500"},
            )
        ],
    )
    rep = evaluate_edit_and_render_quality(plan, fm)
    assert rep["overall_judge_score_out_of_5"] >= 4.5
    assert rep["passed_cinema_bar"] is True
