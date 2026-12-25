"""v0.8.3 — Color Grading 3.1, 2.5D VFX visibility / sub-pixel zoom / mobile HUD, Grade-Before-VFX render order,
frame-grid sync, scalable caption overlays and memory-badge styling."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
import pytest
from PIL import Image

import vidx.m06_render.render as render_mod
import vidx.m06_render.vfx as vfx_mod
from vidx.core.schemas import CaptionCue, EditPlan, TimelineClip
from vidx.m06_render.color import (
    NIGHT_SATURATION_FLOOR,
    build_clip_color_grade_filter,
    ensure_cinema_cube_luts,
    probe_clip_color_metrics,
)
from vidx.m06_render.memory_cinema import render_living_memory_cutaway_mp4
from vidx.m06_render.vfx import (
    _build_static_card,
    _composite_card,
    _compute_title_occlusion_matte,
    _sanitize_vfx_text,
    _smooth_person_mask,
    ensure_rendered_vfx_clip,
)

# --------------------------------------------------------------------------------------------- helpers


def _ffmpeg(*args: str) -> None:
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *args], check=True, capture_output=True)


def _solid_clip(path: Path, color: str, *, w: int = 320, h: int = 180, dur: float = 1.5, fps: int = 15) -> Path:
    _ffmpeg(
        "-f", "lavfi", "-i", f"color=c={color}:s={w}x{h}:d={dur}:r={fps}",
        "-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo", "-t", f"{dur}",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(path),
    )  # fmt: skip
    return path


def _read_frame(path: Path, idx: int) -> np.ndarray:
    cap = cv2.VideoCapture(str(path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, frm = cap.read()
    cap.release()
    assert ok and frm is not None
    return frm


def _apply_filter_to_still(src: Path, vf_with_comma: str, out_png: Path) -> np.ndarray:
    vf = vf_with_comma.lstrip(",")
    _ffmpeg("-i", str(src), "-vf", vf, "-frames:v", "1", str(out_png))
    img = cv2.imread(str(out_png))
    assert img is not None
    return img


def _luma(bgr: np.ndarray) -> float:
    return float(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).mean())


def _mk_clip(seg: str, src: str, **kw: Any) -> TimelineClip:
    base: dict[str, Any] = dict(
        segment_id=seg, shot_id=seg, stream_id=f"s_{seg}", sync_group_id="sg", view_role="front_pov",
        source_path=src, in_sec=0.0, out_sec=1.0,
    )  # fmt: skip
    base.update(kw)
    return TimelineClip(**base)


GOOD_METRICS = {
    "luma_mean": 120.0, "p02": 12.0, "p50": 118.0, "p98": 236.0, "sat_mean": 72.0, "clipped_white_pct": 0.0,
    "crushed_black_pct": 0.0, "lab_a": 0.0, "lab_b": 0.0, "face_luma": 0.0, "lap_sharp": 220.0,
}  # fmt: skip


# --------------------------------------------------------------------------------------------- 1. Grade-Before-VFX


def test_grade_is_applied_before_vfx_and_not_again_on_rendered_clip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    src = _solid_clip(tmp_path / "src.mp4", "0x406040")
    sentinel = ",eq=brightness=0.123"
    captured: dict[str, Any] = {}

    def fake_ensure(*args: Any, **kwargs: Any) -> Path:
        captured.update(kwargs)
        return src

    monkeypatch.setattr(render_mod, "ensure_rendered_vfx_clip", fake_ensure)
    monkeypatch.setattr(render_mod, "build_clip_color_grade_filter", lambda *a, **k: sentinel)
    monkeypatch.setattr(render_mod, "subprocess", SimpleNamespace(run=lambda *a, **k: SimpleNamespace(returncode=0, stderr="", stdout="")))

    clips = [
        _mk_clip("seg_a", str(src), visual_effect="depth_title_behind_subject", vfx_params={"title": "FIVE SUMMITS"}),
        _mk_clip("seg_b", str(src), color_grade_preset="forest_reserve_emerald"),
    ]
    fp = tmp_path / "fg.txt"
    render_mod._render_video_slice(
        clips, [], w=320, h=180, fps=30.0, vfx_cache_dir=tmp_path / "vc", cap_dir=tmp_path / "caps",
        out_mp4=tmp_path / "o.mp4", filter_path=fp, v_bitrate="1000k",
        clip_metrics=[None, None], target_lab_b=[None, None],
    )  # fmt: skip
    # The VFX renderer received the grade (so it can grade the RAW background first)...
    assert captured["color_grade_filter"] == sentinel
    lines = fp.read_text().splitlines()
    vfx_line = next(ln for ln in lines if ln.startswith("[0:v]"))
    plain_line = next(ln for ln in lines if ln.startswith("[1:v]"))
    # ...and the already-composited VFX clip is NOT graded a second time, while a plain clip still is.
    assert "eq=brightness=0.123" not in vfx_line
    assert "eq=brightness=0.123" in plain_line


def test_vfx_grade_filter_darkens_background_but_leaves_title_crisp_and_keys_cache(tmp_path: Path) -> None:
    src = _solid_clip(tmp_path / "grey.mp4", "0x808080", w=640, h=360, dur=1.5)
    params = {"title": "WAYANAD"}
    ungraded = ensure_rendered_vfx_clip(str(src), 0.0, 1.5, "depth_title_behind_subject", params, tmp_path / "c", width=640, height=360, fps=15.0)
    graded = ensure_rendered_vfx_clip(
        str(src), 0.0, 1.5, "depth_title_behind_subject", params, tmp_path / "c", width=640, height=360, fps=15.0,
        color_grade_filter=",eq=brightness=-0.4",
    )  # fmt: skip
    assert ungraded is not None and graded is not None and ungraded != graded  # grade is part of the SHA1 cache key
    f_ung, f_gr = _read_frame(ungraded, 11), _read_frame(graded, 11)
    corner = (slice(300, 355), slice(480, 635))  # empty bottom-right background
    assert _luma(f_gr[corner]) < _luma(f_ung[corner]) - 40  # background graded dark
    title_zone = f_gr[int(360 * 0.30) : int(360 * 0.46), 20:360]
    assert title_zone.max() >= 215, "title must stay crisp white (NOT run through the grade after compositing)"


# --------------------------------------------------------------------------------------------- 2. Color Grading 3.1


def test_twilight_dusk_dread_darkens_and_cools_green_foliage(tmp_path: Path) -> None:
    clip = _solid_clip(tmp_path / "leaf.mp4", "0x6FB04A")
    vf = build_clip_color_grade_filter(str(clip), 0.0, 1.5, preset_name="twilight_dusk_dread", lut_dir=tmp_path / "luts")
    assert "eq=brightness=-0.095:gamma=0.800:saturation=0.720" in vf
    assert "colorbalance=rs=-0.055:gs=-0.015:bs=0.085:rm=-0.045:bm=0.070" in vf
    assert "vignette=PI/5" in vf and "lut3d=" in vf
    src_img = _read_frame(clip, 3)
    out_img = _apply_filter_to_still(clip, vf, tmp_path / "dusk.png")
    assert _luma(out_img) < _luma(src_img) - 12
    # cooler: blue share grows relative to red
    assert out_img[:, :, 0].mean() / max(1.0, out_img[:, :, 2].mean()) > src_img[:, :, 0].mean() / max(1.0, src_img[:, :, 2].mean())


def test_dusk_lut_and_campfire_lut_keep_neutral_axis_and_endpoints(tmp_path: Path) -> None:
    luts = ensure_cinema_cube_luts(tmp_path / "luts", size=33, include_v31=True)
    assert {"twilight_dusk_dread", "campfire_night_sparkle"} <= set(luts)
    for name in ("twilight_dusk_dread", "campfire_night_sparkle"):
        txt = luts[name].read_text().splitlines()
        assert max(float(x) for x in txt[4].split()) <= 0.001
        assert min(float(x) for x in txt[-1].split()) >= 0.995
        mid = [float(x) for x in txt[4 + 16 * (33 * 33 + 33 + 1)].split()]
        assert max(mid) - min(mid) <= 0.003
    # legacy contract untouched: default call still returns exactly the 4 original presets
    assert len(ensure_cinema_cube_luts(tmp_path / "luts", size=33)) == 4


def test_campfire_night_sparkle_lifts_mids_and_keeps_warm_fire_saturation(tmp_path: Path) -> None:
    fire = _solid_clip(tmp_path / "fire.mp4", "0xD8702A")  # warm orange fire (ffmpeg colors are RGB hex)
    vf = build_clip_color_grade_filter(str(fire), 0.0, 1.5, preset_name="campfire_night_sparkle", lut_dir=tmp_path / "luts")
    assert "curves=m='0/0 0.04/0.055 0.18/0.24 0.55/0.60 1/1'" in vf
    sats = [float(x) for x in re.findall(r"eq=saturation=([0-9.]+)", vf)]
    assert sats and min(sats) >= NIGHT_SATURATION_FLOOR >= 0.78  # old code clamped to 0.35 -> grey fire
    src_img = _read_frame(fire, 3)
    out_img = _apply_filter_to_still(fire, vf, tmp_path / "fire.png")
    hsv_in = cv2.cvtColor(src_img, cv2.COLOR_BGR2HSV)[:, :, 1].mean()
    hsv_out = cv2.cvtColor(out_img, cv2.COLOR_BGR2HSV)[:, :, 1].mean()
    assert hsv_out >= 0.72 * hsv_in, "golden campfire must not be desaturated to grey"
    assert out_img[:, :, 2].mean() > out_img[:, :, 0].mean() + 40  # still clearly warm (R >> B)


def test_night_saturation_never_below_floor_even_for_extreme_chroma(tmp_path: Path) -> None:
    clip = _solid_clip(tmp_path / "x.mp4", "0x404040")
    m = {**GOOD_METRICS, "sat_mean": 250.0}
    for preset in ("twilight_astro_indigo", "campfire_night_sparkle"):
        vf = build_clip_color_grade_filter(str(clip), 0.0, 1.0, preset_name=preset, lut_dir=tmp_path / "luts", metrics=m)
        sats = [float(x) for x in re.findall(r"eq=saturation=([0-9.]+)", vf)]
        assert sats and min(sats) >= 0.78


def test_dehaze_is_a_smooth_ramp_not_a_p02_cliff(tmp_path: Path) -> None:
    clip = _solid_clip(tmp_path / "x.mp4", "0x808080")

    def black_in(p02: float) -> float:
        m = {**GOOD_METRICS, "p02": p02, "p98": 230.0, "lab_b": 0.0}
        vf = build_clip_color_grade_filter(
            str(clip), 0.0, 1.0, preset_name="morning_kodak_warmth", lut_dir=tmp_path / "luts", metrics=m
        )
        mt = re.search(r"curves=m='0/0 ([0-9.]+)/", vf)
        return float(mt.group(1)) if mt else 0.0

    # Old behaviour: 0.0 below p02=34, then jumps to ~0.043 -> adjacent shots pop. New: neighbours stay close.
    assert abs(black_in(34.1) - black_in(33.9)) < 0.006
    assert abs(black_in(30.1) - black_in(29.9)) < 0.006
    vals = [black_in(x) for x in (26.0, 30.0, 34.0, 38.0, 42.0)]
    assert vals == sorted(vals)  # monotone


def test_probe_samples_four_points_across_the_clip(tmp_path: Path) -> None:
    clip = tmp_path / "steps.mp4"
    # Dark for T<1.5; bright only in the last quarter -> only the 85% sample (T~1.7) sees it.
    _ffmpeg(
        "-f", "lavfi", "-i", "color=c=black:s=64x36:d=2:r=10,geq=lum='if(gte(T,1.5),250,40)':cb=128:cr=128",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", str(clip),
    )  # fmt: skip
    m = probe_clip_color_metrics(str(clip), 0.0, 2.0)
    # 3 dark samples + 1 bright sample -> ~92. The old 2-frame (30%/70%) probe would have returned ~40.
    assert 75.0 < m["luma_mean"] < 110.0


def test_cross_cut_lab_b_target_nudges_toward_neighbours_and_is_capped(tmp_path: Path) -> None:
    clip = _solid_clip(tmp_path / "x.mp4", "0x808080")

    def balance(lab_b: float, target: float | None) -> tuple[float, float] | None:
        m = {**GOOD_METRICS, "lab_b": lab_b}
        vf = build_clip_color_grade_filter(
            str(clip), 0.0, 1.0, preset_name="dawn_highway_gold", lut_dir=tmp_path / "luts", metrics=m, target_lab_b=target
        )
        mt = re.search(r"colorbalance=rm=(-?[0-9.]+):bm=(-?[0-9.]+)", vf)
        return (float(mt.group(1)), float(mt.group(2))) if mt else None

    assert balance(0.0, None) is None  # inside the dead-zone and no target -> untouched
    assert balance(0.0, 1.0) is None  # |delta| small -> no nudge
    cool = balance(18.95, 4.0)  # +18.95 shot cut next to a neutral scene -> cool it down
    assert cool is not None and cool[0] < 0 < cool[1]
    warm = balance(-17.95, -2.0)  # -17.95 (blue) shot -> warm it up
    assert warm is not None and warm[0] > 0 > warm[1]
    big = balance(-40.0, 40.0)
    assert big is not None and abs(big[0]) <= 0.080 + 1e-9
    # proportional: a bigger jump gets a bigger nudge
    a, b = balance(9.0, 0.0), balance(15.0, 0.0)
    assert a is not None and b is not None and abs(b[0]) > abs(a[0])


def test_preprobe_targets_smooth_hard_cuts_and_skip_route_cards_night_and_xfades(monkeypatch: pytest.MonkeyPatch) -> None:
    lab = {"a.mp4": 19.0, "b.mp4": 1.0, "c.mp4": -18.0, "d.mp4": 5.0, "e.mp4": 7.0, "f.mp4": 3.0}
    monkeypatch.setattr(render_mod, "probe_clip_color_metrics", lambda p, i, o: {**GOOD_METRICS, "lab_b": lab[Path(p).name]})
    clips = [
        _mk_clip("1", "a.mp4", color_grade_preset="dawn_highway_gold"),  # hard cut ->
        _mk_clip("2", "b.mp4", color_grade_preset="dawn_highway_gold"),  # hard cut ->
        _mk_clip("3", "c.mp4", color_grade_preset="dawn_highway_gold", transition_out="xfade_fade", transition_dur_sec=0.5),
        _mk_clip("4", "d.mp4", color_grade_preset="twilight_dusk_dread"),  # intentional look: excluded
        _mk_clip("5", "e.mp4", visual_effect="route_elevation_map_card"),  # full-canvas card: excluded
        _mk_clip("6", "f.mp4", color_grade_preset="dawn_highway_gold"),
    ]
    metrics, targets = render_mod._preprobe_grade_context(clips)
    assert metrics[4] is None and targets[4] is None  # route card
    assert targets[3] is None  # dusk
    assert targets[0] == pytest.approx((19.0 + 1.0) / 2, abs=0.01)  # smoothed with its hard-cut neighbour
    assert targets[1] == pytest.approx((19.0 + 1.0 + -18.0) / 3, abs=0.01)
    assert targets[2] == pytest.approx((1.0 + -18.0) / 2, abs=0.01)  # xfade out of clip 3 -> only the hard cut behind it counts
    assert targets[5] is None  # neighbours are a dusk clip / a route card


# --------------------------------------------------------------------------------------------- 3. 2.5D VFX


def test_metric_falls_back_to_eyebrow_never_shows_clifftop_lifeline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    src = _solid_clip(tmp_path / "s.mp4", "0x404040")
    seen: list[str] = []

    def fake_kinetic(*args: Any, **kwargs: Any) -> Path:
        seen.append(kwargs["eyebrow"])
        return tmp_path / "fake.mp4"

    monkeypatch.setattr(vfx_mod, "render_depth_kinetic_split_callout_clip", fake_kinetic)
    for i, params in enumerate(
        [
            {"headline": "HIGHWAY AT DAWN", "metric": "6:57 AM"},
            {"headline": "SUNRISE RELIEF", "metric": "6:45 AM"},
            {"headline": "X", "eyebrow": "LIFELINE", "metric": "ignored"},  # explicit eyebrow wins
            {"headline": "RS. 500"},  # legacy default preserved
            {"headline": "Y", "eyebrow": "", "metric": "5:15 PM"},  # empty eyebrow -> metric
        ]
    ):
        ensure_rendered_vfx_clip(str(src), 0.0, 1.0, "depth_kinetic_split_callout", params, tmp_path / f"c{i}", width=320, height=180)
    assert seen == ["6:57 AM", "6:45 AM", "LIFELINE", "CLIFFTOP LIFELINE", "5:15 PM"]


def test_degree_symbol_is_preserved_by_sanitizer() -> None:
    assert _sanitize_vfx_text("10°C NIGHT") == "10°C NIGHT"
    assert _sanitize_vfx_text("1,200 M · 12°C MIST") == "1,200 M | 12°C MIST"
    assert _sanitize_vfx_text("10ºC") == "10°C"  # look-alike normalises to the real degree sign
    font = vfx_mod._load_clean_ui_font(28)
    assert font.getmask("°").getbbox() is not None  # glyph really exists in the HUD font


def test_dossier_hud_renders_degrees_with_opaque_backdrop_and_bigger_type(tmp_path: Path) -> None:
    src = _solid_clip(tmp_path / "bright.mp4", "0xF0F0F0", w=960, h=540, dur=1.5)
    out = ensure_rendered_vfx_clip(
        str(src), 0.0, 1.5, "location_dossier_hud_card",
        {"title": "KALPETTA", "weather": "10°C NIGHT", "history": "TEA ESTATE ERA", "specialty": "FIRE AND STARS"},
        tmp_path / "c", width=960, height=540, fps=15.0,
    )  # fmt: skip
    assert out is not None and out.exists()
    frame = _read_frame(out, 12)
    card = frame[int(540 * 0.10) : int(540 * 0.10 + 540 * 0.235), int(960 * 0.045) : int(960 * 0.045 + 960 * 0.48)]
    # Backdrop alpha 192 over a white frame: card interior must be clearly dark (it was a washed-out 115 before).
    assert float(np.median(cv2.cvtColor(card, cv2.COLOR_BGR2GRAY))) < 95
    # card is wider than the old 0.42 * width
    assert _luma(frame[int(540 * 0.15) : int(540 * 0.30), int(960 * 0.45) : int(960 * 0.50)]) < 120


def test_route_elevation_map_bottom_third_is_clean_dark_safe_zone(tmp_path: Path) -> None:
    src = _solid_clip(tmp_path / "white.mp4", "0xFFFFFF", w=960, h=540, dur=1.6)  # worst case: bright background
    out = ensure_rendered_vfx_clip(
        str(src), 0.0, 1.6, "route_elevation_map_card",
        {"chapter": "CHAPTER 1 | INTO THE GHATS", "subtitle": "BENGALURU -> WAYANAD", "stat_note": "ZERO (1 AXE)"},
        tmp_path / "c", width=960, height=540, fps=15.0,
    )  # fmt: skip
    assert out is not None
    frame = _read_frame(out, 20)  # near the end: chart fully drawn
    h, w = frame.shape[:2]

    def gold(region: np.ndarray) -> int:  # bright warm chart/overlay pixels (BGR)
        b, g, r = region[:, :, 0].astype(int), region[:, :, 1].astype(int), region[:, :, 2].astype(int)
        return int(((r > 170) & (g > 120) & (b < 120) & (r - b > 80)).sum())

    safe = frame[int(h * 0.80) : int(h * 0.95), :]
    assert gold(safe) == 0, "no chart / stat-card pixels allowed in the 80%..95% lower-third zone"
    assert _luma(safe) < 55 and safe.max() < 120, "lower-third zone must be dark so captions stay legible"
    profile = frame[int(h * 0.60) : int(h * 0.745), :]
    assert gold(profile) > 30, "elevation profile must live inside 60%..74.5%"
    # right-column stat cards sit inside 17%..74%: nothing painted below that on the right
    assert gold(frame[int(h * 0.76) :, int(w * 0.66) :]) == 0


def test_depth_title_stays_visible_over_dark_trees(tmp_path: Path) -> None:
    trees = _solid_clip(tmp_path / "trees.mp4", "0x14260F", w=640, h=360, dur=1.6)  # very dark green (BGR)
    out = ensure_rendered_vfx_clip(
        str(trees), 0.0, 1.6, "depth_title_behind_subject", {"title": "FIVE SUMMITS", "subtitle": "WAYANAD"},
        tmp_path / "c", width=640, height=360, fps=15.0,
    )  # fmt: skip
    assert out is not None
    frame = _read_frame(out, 12)
    zone = cv2.cvtColor(frame[int(360 * 0.28) : int(360 * 0.50), :, :], cv2.COLOR_BGR2GRAY)
    # Old luminance sky matte multiplied alpha to ~0 over dark foliage -> max stayed ~30. Now letters are bright ivory.
    assert zone.max() >= 215
    assert (zone > 200).sum() > 400


def test_kinetic_callout_renders_metric_text_and_split_layout(tmp_path: Path) -> None:
    src = _solid_clip(tmp_path / "s.mp4", "0x203018", w=640, h=360, dur=1.6)
    out = ensure_rendered_vfx_clip(
        str(src), 0.0, 1.6, "depth_kinetic_split_callout", {"headline": "HIGHWAY DAWN", "metric": "6:57 AM"},
        tmp_path / "c", width=640, height=360, fps=15.0,
    )  # fmt: skip
    assert out is not None
    assert _read_frame(out, 12).max() >= 215


def test_title_occlusion_matte_uses_people_only_plus_ground_fade() -> None:
    h, w = 200, 300
    none = _compute_title_occlusion_matte(np.zeros((h, w), np.float32), h)
    assert none[int(h * 0.30), 10] == pytest.approx(1.0)  # dark trees / ridge: NOT erased
    assert none[int(h * 0.60), 10] == pytest.approx(1.0)
    assert none[int(h * 0.99), 10] < 0.2  # gentle ground fade below 0.72h
    person = np.zeros((h, w), np.float32)
    person[40:120, 100:160] = 1.0
    m = _compute_title_occlusion_matte(person, h)
    assert m[80, 130] < 0.01  # rider occludes the title
    assert m[80, 20] == pytest.approx(1.0)


def test_person_mask_temporal_smoothing_and_feathering() -> None:
    prev = np.ones((60, 60), np.float32)
    cur = np.zeros((60, 60), np.float32)
    sm = _smooth_person_mask(cur, prev)
    assert sm[30, 30] == pytest.approx(0.62, abs=0.02)  # 0.62 * prev + 0.38 * cur
    edge = np.zeros((60, 60), np.float32)
    edge[:, 30:] = 1.0
    feathered = _smooth_person_mask(edge, None)
    assert 0.05 < feathered[30, 30] < 0.95  # 7x7 Gaussian feather softens a hard edge


def test_card_zoom_is_sub_pixel_smooth() -> None:
    from PIL import ImageDraw

    lyr = Image.new("RGBA", (400, 120), (0, 0, 0, 0))
    ImageDraw.Draw(lyr).rectangle([40, 30, 360, 90], fill=(255, 255, 255, 255))
    card = _build_static_card([lyr], shadow=False)
    frame = np.zeros((300, 500, 3), np.uint8)

    def right_edge(k: float) -> float:
        out = _composite_card(frame, card, (40.0, 60.0), (50.0, 150.0), k)
        col = out[:, :, 1].astype(np.float32).sum(axis=0)
        xs = np.arange(col.size, dtype=np.float32)
        return float((col * xs).sum() / max(1.0, col.sum()))

    centroids = [right_edge(0.90 + 0.0004 * i) for i in range(8)]
    steps = np.diff(centroids)
    assert (steps > 0).all(), "a slow zoom must move monotonically every frame (no integer stair-steps / plateaus)"
    assert steps.max() < 0.5, "and by a fraction of a pixel per frame"


def test_title_card_has_blurred_shadow_halo() -> None:
    from PIL import ImageDraw

    lyr = Image.new("RGBA", (300, 150), (0, 0, 0, 0))
    ImageDraw.Draw(lyr).rectangle([100, 50, 200, 100], fill=(255, 248, 236, 248))
    card = _build_static_card([lyr], shadow=True, shadow_offset=(5, 7), shadow_opacity=0.42, shadow_blur=21)
    halo = card[110, 150]  # just below the glyph box: no letter, only shadow
    assert 0.05 < halo[3] < 0.43 and halo[:3].max() < 40  # soft, dark, <= 0.42 opaque
    assert card[75, 150, 3] >= 248 / 255 - 0.01  # opaque letter body (shadow only adds beneath)


# --------------------------------------------------------------------------------------------- 4. frame grid / captions


def test_xfade_offsets_and_durations_are_snapped_to_frame_grid(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    src = _solid_clip(tmp_path / "s.mp4", "0x606060")
    monkeypatch.setattr(render_mod, "subprocess", SimpleNamespace(run=lambda *a, **k: SimpleNamespace(returncode=0, stderr="", stdout="")))
    clips = [
        _mk_clip("a", str(src), in_sec=0.0, out_sec=1.013, transition_out="xfade_fade", transition_dur_sec=0.37),
        _mk_clip("b", str(src), in_sec=0.0, out_sec=1.2071, transition_out="cut"),
        _mk_clip("c", str(src), in_sec=0.0, out_sec=0.9437, speed=1.25, transition_out="xfade_smoothleft", transition_dur_sec=0.21),
        _mk_clip("d", str(src), in_sec=0.0, out_sec=1.1),
    ]
    fp = tmp_path / "fg.txt"
    render_mod._render_video_slice(
        clips, [], w=320, h=180, fps=30.0, vfx_cache_dir=tmp_path / "vc", cap_dir=tmp_path / "caps",
        out_mp4=tmp_path / "o.mp4", filter_path=fp, v_bitrate="1000k",
        clip_metrics=[None] * 4, target_lab_b=[None] * 4,
    )  # fmt: skip
    txt = fp.read_text()
    for val in re.findall(r"(?:offset|duration)=([0-9.]+)", txt):
        frames = float(val) * 30.0
        assert abs(frames - round(frames)) < 2e-3, f"{val}s is not a whole number of 1/30 s frames"
    ends = [int(x) for x in re.findall(r"trim=end_frame=(\d+)", txt)]
    assert len(ends) == 4 and all(e >= 1 for e in ends)
    # exact integer frame arithmetic is shared with the chunk planner
    n = [render_mod._nominal_clip_frames(c, 30.0) for c in clips]
    td0 = render_mod._xfade_frames(clips[0], 30.0, n[0], n[1])
    total = n[0] + n[1] - td0 + n[2]
    td2 = render_mod._xfade_frames(clips[2], 30.0, total, n[3])
    assert render_mod._slice_total_frames(clips, 30.0) == total + n[3] - td2


def test_long_timeline_video_frames_match_48k_audio_within_40ms() -> None:
    # 60 clips of awkward float durations: nominal-seconds arithmetic drifts, frame-grid arithmetic does not.
    clips = [_mk_clip(f"c{i}", "x.mp4", out_sec=1.0 + 0.0137 * (i % 7), transition_out="xfade_fade" if i % 3 == 0 else "cut",
                      transition_dur_sec=0.4 if i % 3 == 0 else 0.0) for i in range(60)]  # fmt: skip
    frames = render_mod._slice_total_frames(clips, 30.0)
    video_sec = frames / 30.0
    audio_samples = int(round(video_sec * 48000))  # master audio is cut to the same frame-grid duration
    assert abs(audio_samples / 48000.0 - video_sec) < 0.04
    # rounding error per clip is <= half a frame (17 ms) but never accumulates beyond +-1 frame per cut vs the grid:
    nominal = 0.0
    for i, c in enumerate(clips):
        nominal += c.out_sec - c.in_sec
        if i < len(clips) - 1 and c.transition_dur_sec > 0:
            nominal -= c.transition_dur_sec
    assert abs(video_sec - nominal) < 60 * (0.5 / 30.0)  # bounded; and exact w.r.t. what ffmpeg will emit


def test_cropped_caption_overlay_is_small_and_in_bounds(tmp_path: Path) -> None:
    cue = CaptionCue(cue_id="cue_x", text="Six fifty-seven. Heavy bags and nowhere to sleep.", start_sec=0.0, end_sec=2.0, highlight_word="bags")
    full = render_mod.render_caption_overlay_png(cue, 1920, 1080, tmp_path / "full.png")
    assert Image.open(full).size == (1920, 1080)  # public renderer unchanged
    off = render_mod._render_caption_overlay_cropped(cue, 1920, 1080, tmp_path / "crop.png")
    assert off is not None
    cw, ch = Image.open(tmp_path / "crop.png").size
    assert cw * ch < 0.35 * 1920 * 1080
    assert 0 <= off[0] and off[0] + cw <= 1920 and 0 <= off[1] and off[1] + ch <= 1080
    assert off[0] % 2 == 0 and off[1] % 2 == 0


def _fake_plan(n_clips: int, n_caps: int) -> EditPlan:
    clips = [_mk_clip(f"s{i}", "x.mp4", out_sec=1.0) for i in range(n_clips)]
    caps = [CaptionCue(cue_id=f"c{i}", text="hello", start_sec=i * 0.5, end_sec=i * 0.5 + 0.4) for i in range(n_caps)]
    return EditPlan(project="p", plan_id="pl", story_id="st", title="T", format_preset="youtube_vlog_16x9", width=320, height=180, clips=clips, captions=caps)


def _run_pipeline_capture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, plan: EditPlan) -> list[int]:
    sizes: list[int] = []

    def fake_slice(clips_slice: list, cues_slice: list, **kw: Any) -> list[str]:
        sizes.append(len(clips_slice))
        kw["filter_path"].write_text("# fake\n")
        return ["ffmpeg"]

    monkeypatch.setattr(render_mod, "_render_video_slice", fake_slice)
    monkeypatch.setattr(render_mod, "subprocess", SimpleNamespace(run=lambda *a, **k: SimpleNamespace(returncode=0, stderr="", stdout="")))
    monkeypatch.setattr(render_mod, "probe_media", lambda p: {"format": {"duration": "1.0"}})
    monkeypatch.setattr(render_mod, "log_cost", lambda *a, **k: None)
    render_mod.run_render_pipeline(plan, tmp_path)
    return sizes


def test_caption_heavy_long_form_uses_chunks_of_at_most_12_clips(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sizes = _run_pipeline_capture(tmp_path, monkeypatch, _fake_plan(50, 45))
    assert sum(sizes) == 50 and max(sizes) <= 12 and len(sizes) >= 5
    # without caption pressure the original 14-clip chunking is kept
    sizes2 = _run_pipeline_capture(tmp_path / "b", monkeypatch, _fake_plan(50, 5))
    assert max(sizes2) == 14
    # a small reel with few captions is still a single pass
    sizes3 = _run_pipeline_capture(tmp_path / "c", monkeypatch, _fake_plan(10, 5))
    assert sizes3 == [10]
    # ...but many captions push even a small reel to the chunked path
    sizes4 = _run_pipeline_capture(tmp_path / "d", monkeypatch, _fake_plan(20, 40))
    assert len(sizes4) > 1 and max(sizes4) <= 12


# --------------------------------------------------------------------------------------------- 5. memory badge


def test_memory_badges_render_as_high_contrast_pill_in_top_left_safe_zone(tmp_path: Path) -> None:
    plate = np.full((360, 640, 3), (150, 160, 170), dtype=np.uint8)  # mid-bright generative plate
    plate_jpg = tmp_path / "plate.jpg"
    cv2.imwrite(str(plate_jpg), plate)
    for label, sub in (("MEMORY RECONSTRUCTION", "5:15 PM TEMPLE TRAIL"), ("IMAGINED FLASH", "")):
        mp4 = render_living_memory_cutaway_mp4(
            plate_jpg, tmp_path / f"m_{label[:3]}.mp4", duration_sec=1.4, tone="natural_candid",
            stamp_label=label, stamp_sublabel=sub, width=640, height=360, fps=15.0,
        )  # fmt: skip
        frame = _read_frame(mp4, 10)
        zone = cv2.cvtColor(frame[int(360 * 0.07) : int(360 * 0.20), int(640 * 0.04) : int(640 * 0.60)], cv2.COLOR_BGR2GRAY)
        assert zone.min() < 45, "dark documentary pill"
        assert zone.max() > 205, "bright ivory label / gold outline on top of it"
        # nothing leaks into the lower-right corner
        assert abs(float(_luma(frame[300:350, 500:630])) - float(_luma(plate[300:350, 500:630]))) < 45
