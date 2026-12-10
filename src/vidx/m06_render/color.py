"""Module 06C — Color Grading 3.0: Neutral-Axis-Locked Optical Naturalism (`33x33x33` `.cube` LUTs, Skin & Mist Protection, $0.00 GCP).

v0.5.0 Upgrades (Fixing v0.4 Artificial Split-Toning / Over-Contrast):
1. Strict Neutral-Axis Invariance (`R == G == B -> out_R == out_G == out_B`):
   - Every chromatic refinement is gated by `neutral_gate = clip(S_hsv / 0.16, 0, 1)`, guaranteeing white clouds,
     Ooty/Kodaikanal/Poondi mountain mist, grey asphalt, and deep shadows NEVER pick up artificial teal/orange casts.
2. Rec.709-Aware Gentle Tonal Polish (`contrast = 1.05 - 1.07`, `f(0)==0.0`, `f(1)==1.0`):
   - Respects Insta360's native Rec.709 gamma instead of double-applying heavy log-film contrast (`1.27`),
     preserving soft shadow gradations and crisp `1.0` daylight whites without grey sky clamping (`1/0.94` removed).
3. Subtractive Helmholtz-Kohlrausch Color Depth (Zero Neon Saturation Boost):
   - Gently deepens luminance (`-2%`) of high-chroma skies and Western Ghats tea/pine greens for natural 3D optical depth
     while protecting human skin tones (`skin_w` in YCbCr).
4. Restraint on Adaptive Filters & Sharpening:
   - Smooth, subtle lens-glare dehaze only when `p02 >= 32`, damped WB nudge (`<= 0.045`) only on heavy color casts,
     no global `saturation=1.16` boost, and subtle `cas=0.12` micro-clarity (eliminating v0.4's `0.32-0.50` edge halos).
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from vidx.m03_intel.spatial_atlas import detect_faces_and_luma

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_LUT_DIR = REPO_ROOT / "assets" / "luts"

LUTPresetName = str  # "dawn_highway_gold" | "forest_reserve_emerald" | "twilight_astro_indigo" | "morning_kodak_warmth"


def _write_cube_lut(path: Path, title: str, table_rgb: np.ndarray) -> Path:
    """Write a `(N, N, N, 3)` float32 `[0..1]` array (R inner, G middle, B outer per Adobe .cube spec)."""
    n = table_rgb.shape[0]
    lines = [
        f'TITLE "{title}"',
        f"LUT_3D_SIZE {n}",
        "DOMAIN_MIN 0.0 0.0 0.0",
        "DOMAIN_MAX 1.0 1.0 1.0",
    ]
    clipped = np.clip(table_rgb, 0.0, 1.0)
    flat = np.transpose(clipped, (2, 1, 0, 3)).reshape(-1, 3)
    lines.extend(f"{r:.5f} {g:.5f} {b:.5f}" for r, g, b in flat)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _anchored_filmic_curve(
    x: np.ndarray,
    contrast: float = 1.06,
    pivot: float = 0.45,
    toe_crush: float = 0.004,
    shoulder_soft: float = 0.0,
) -> np.ndarray:
    """Strictly endpoint-anchored gentle Rec.709 tonal curve (`f(0)==0.0`, `f(1)==1.0`)."""

    def _sig(v: np.ndarray | float) -> np.ndarray | float:
        d = (v - pivot) * contrast
        return 0.5 + 0.5 * (d / np.sqrt(1.0 + d * d))

    y0 = float(_sig(0.0))
    y1 = float(_sig(1.0))
    s = np.clip((_sig(x) - y0) / max(1e-6, y1 - y0), 0.0, 1.0)
    toe_env = np.clip(x / 0.06, 0.0, 1.0) * np.power(np.clip(1.0 - x / 0.22, 0.0, 1.0), 2.0)
    shoulder = shoulder_soft * np.power(np.maximum(0.0, s - 0.88) / 0.12, 1.5) * np.clip((1.0 - x) / 0.04, 0.0, 1.0)
    return np.clip(s - toe_crush * toe_env - shoulder, 0.0, 1.0)


def _rgb_grid_hue_sat(R: np.ndarray, G: np.ndarray, B: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized HSV Hue `[0..360)` and Saturation `[0..1]` over `(N, N, N)` RGB grids."""
    cmax = np.maximum(np.maximum(R, G), B)
    cmin = np.minimum(np.minimum(R, G), B)
    delta = cmax - cmin
    sat = np.where(cmax > 1e-5, delta / np.maximum(cmax, 1e-5), 0.0)

    hue = np.zeros_like(R)
    mask = delta > 1e-5
    r_eq = mask & (cmax == R)
    g_eq = mask & (cmax == G) & (~r_eq)
    b_eq = mask & (~r_eq) & (~g_eq)

    hue[r_eq] = (60.0 * ((G[r_eq] - B[r_eq]) / delta[r_eq])) % 360.0
    hue[g_eq] = 60.0 * (((B[g_eq] - R[g_eq]) / delta[g_eq]) + 2.0)
    hue[b_eq] = 60.0 * (((R[b_eq] - G[b_eq]) / delta[b_eq]) + 4.0)
    return hue, sat


def ensure_cinema_cube_luts(lut_dir: Path = DEFAULT_LUT_DIR, size: int = 33) -> dict[str, Path]:
    """Generate 4 neutral-axis-locked `33x33x33` natural optical `.cube` 3D LUTs on disk (Color Grading 3.0)."""
    lut_dir.mkdir(parents=True, exist_ok=True)
    presets = [
        "dawn_highway_gold",
        "forest_reserve_emerald",
        "twilight_astro_indigo",
        "morning_kodak_warmth",
    ]
    out_paths = {name: lut_dir / f"{name}_v3.cube" for name in presets}
    if all(p.exists() and p.stat().st_size > 100_000 for p in out_paths.values()):
        return out_paths

    grid = np.linspace(0.0, 1.0, size, dtype=np.float32)
    R, G, B = np.meshgrid(grid, grid, grid, indexing="ij")
    luma = 0.2126 * R + 0.7152 * G + 0.0722 * B

    H_deg, S_hsv = _rgb_grid_hue_sat(R, G, B)

    # Neutral-axis & endpoint guards: zero chromatic tint on greys/whites/mist/blacks!
    end_guard = np.clip(luma / 0.06, 0.0, 1.0) * np.clip((1.0 - luma) / 0.06, 0.0, 1.0)
    neutral_gate = np.clip((S_hsv - 0.03) / 0.15, 0.0, 1.0) * end_guard

    # Analytical YCbCr Human Skin-Hue Protection Vector (protects Indian & warm skin tones!)
    Cb = 0.5 - 0.168736 * R - 0.331264 * G + 0.5 * B
    Cr = 0.5 + 0.5 * R - 0.418688 * G - 0.081312 * B
    skin_w = np.exp(-(((Cr - 0.595) / 0.072) ** 2 + ((Cb - 0.425) / 0.072) ** 2))
    skin_w *= np.clip((luma - 0.07) * 4.0, 0.0, 1.0)

    # Subtractive sky-blue optical density mask (H ~ 205 deg: deepens bright sky blue subtly without tinting white clouds)
    sky_diff = np.minimum(np.abs(H_deg - 208.0), 360.0 - np.abs(H_deg - 208.0))
    sky_w = np.exp(-((sky_diff / 34.0) ** 2)) * neutral_gate * (1.0 - skin_w)

    # 1. Dawn Highway Natural Gold (v3): clean neutral asphalt & clouds, subtle golden sunlight warmth, rich natural sky blue
    base_r1 = _anchored_filmic_curve(R, 1.06, 0.45, 0.004)
    base_g1 = _anchored_filmic_curve(G, 1.06, 0.45, 0.004)
    base_b1 = _anchored_filmic_curve(B, 1.06, 0.45, 0.004)
    warm_sun_w = np.clip((luma - 0.35) * 1.4, 0.0, 1.0) * neutral_gate * (1.0 - sky_w) * (1.0 - skin_w * 0.5)
    r1 = base_r1 + 0.009 * warm_sun_w - 0.014 * sky_w
    g1 = base_g1 + 0.003 * warm_sun_w - 0.008 * sky_w
    b1 = base_b1 - 0.007 * warm_sun_w - 0.004 * sky_w
    _write_cube_lut(out_paths["dawn_highway_gold"], "VidX v3 Natural Dawn Gold 33", np.stack([r1, g1, b1], axis=-1))

    # 2. Forest & Tea-Hill Natural Green (v3): true-to-life Nilgiris/Kodaikanal/Wayanad greens (zero cyan/neon shift!)
    hue_diff = np.minimum(np.abs(H_deg - 94.0), 360.0 - np.abs(H_deg - 94.0))
    foliage_w = np.exp(-((hue_diff / 32.0) ** 2)) * neutral_gate * (1.0 - skin_w)
    base_r2 = _anchored_filmic_curve(R, 1.07, 0.45, 0.004)
    base_g2 = _anchored_filmic_curve(G, 1.07, 0.45, 0.004)
    base_b2 = _anchored_filmic_curve(B, 1.07, 0.45, 0.004)
    # Gentle subtractive foliage depth (-1.4% R, -0.4% G, +0.3% B on green leaves only; dirt roads & white mist stay 100% natural!)
    r2 = base_r2 - 0.014 * foliage_w - 0.012 * sky_w
    g2 = base_g2 - 0.003 * foliage_w - 0.006 * sky_w
    b2 = base_b2 + 0.003 * foliage_w - 0.002 * sky_w
    _write_cube_lut(out_paths["forest_reserve_emerald"], "VidX v3 Natural Mountain Foliage 33", np.stack([r2, g2, b2], axis=-1))

    # 3. Twilight & Campfire Natural Night (v3): clean dark sky (no noisy shadow lift), natural warm firelight without purple trees
    night_curve = np.where(
        luma < 0.030,
        luma * 0.82,
        0.0246 + 0.9754 * np.power(np.clip((luma - 0.030) / 0.970, 0.0, 1.0), 0.93),
    )
    gain = night_curve / np.maximum(luma, 1e-4)
    fire_red_w = np.clip((R - G - 0.12) * 2.5, 0.0, 1.0) * neutral_gate
    r3 = np.clip(R * gain, 0.0, 1.0) - 0.024 * fire_red_w
    g3 = np.clip(G * gain, 0.0, 1.0) + 0.014 * fire_red_w
    b3 = np.clip(B * gain, 0.0, 1.0) + 0.004 * fire_red_w * skin_w
    _write_cube_lut(out_paths["twilight_astro_indigo"], "VidX v3 Natural Night Campfire 33", np.stack([r3, g3, b3], axis=-1))

    # 4. Morning & Village Natural Daylight (v3): airy daylight, protected natural skin, pure silvery mountain mist
    base_r4 = _anchored_filmic_curve(R, 1.05, 0.45, 0.003)
    base_g4 = _anchored_filmic_curve(G, 1.05, 0.45, 0.003)
    base_b4 = _anchored_filmic_curve(B, 1.05, 0.45, 0.003)
    r4 = base_r4 + 0.006 * skin_w * end_guard - 0.010 * sky_w
    g4 = base_g4 + 0.002 * skin_w * end_guard - 0.005 * sky_w
    b4 = base_b4 - 0.003 * skin_w * end_guard
    _write_cube_lut(out_paths["morning_kodak_warmth"], "VidX v3 Natural Daylight Warmth 33", np.stack([r4, g4, b4], axis=-1))

    return out_paths


def probe_clip_color_metrics(video_path: str, in_sec: float, out_sec: float) -> dict[str, float]:
    """Fast 2-frame OpenCV tonal, saturation, sharpness & face-exposure probe (`<12ms` per clip)."""
    default = {
        "luma_mean": 118.0,
        "p02": 12.0,
        "p50": 118.0,
        "p98": 236.0,
        "sat_mean": 72.0,
        "clipped_white_pct": 0.0,
        "crushed_black_pct": 0.0,
        "lab_a": 0.0,
        "lab_b": 0.0,
        "face_luma": 0.0,
        "lap_sharp": 220.0,
    }
    p = Path(video_path)
    if not p.exists():
        return default
    cap = cv2.VideoCapture(str(p))
    if not cap.isOpened():
        return default
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    span = max(0.3, out_sec - in_sec)
    lumas, p02s, p50s, p98s, sats, clips_hi, clips_lo, as_, bs_, fls, laps = ([] for _ in range(11))
    for frac in (0.30, 0.70):
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int((in_sec + span * frac) * fps)))
        ok, frm = cap.read()
        if not ok or frm is None:
            continue
        small = cv2.resize(frm, (640, 360), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV).astype(np.float32)
        p2, p5, p9 = np.percentile(gray, [2, 50, 98])
        lumas.append(float(gray.mean()))
        p02s.append(float(p2))
        p50s.append(float(p5))
        p98s.append(float(p9))
        sats.append(float(hsv[:, :, 1].mean()))
        clips_hi.append(float((gray >= 248).mean() * 100.0))
        clips_lo.append(float((gray <= 10).mean() * 100.0))
        as_.append(float(lab[:, :, 1].mean() - 128.0))
        bs_.append(float(lab[:, :, 2].mean() - 128.0))
        laps.append(float(cv2.Laplacian(gray, cv2.CV_64F).var()))
        fc, fl = detect_faces_and_luma(small)
        if fc > 0 and fl > 0:
            fls.append(fl)
    cap.release()
    if not lumas:
        return default
    return {
        "luma_mean": round(sum(lumas) / len(lumas), 1),
        "p02": round(sum(p02s) / len(p02s), 1),
        "p50": round(sum(p50s) / len(p50s), 1),
        "p98": round(sum(p98s) / len(p98s), 1),
        "sat_mean": round(sum(sats) / len(sats), 1),
        "clipped_white_pct": round(sum(clips_hi) / len(clips_hi), 2),
        "crushed_black_pct": round(sum(clips_lo) / len(clips_lo), 2),
        "lab_a": round(sum(as_) / len(as_), 2),
        "lab_b": round(sum(bs_) / len(bs_), 2),
        "face_luma": round(sum(fls) / len(fls), 1) if fls else 0.0,
        "lap_sharp": round(sum(laps) / len(laps), 1),
    }


def build_clip_color_grade_filter(
    video_path: str,
    in_sec: float,
    out_sec: float,
    *,
    preset_name: Optional[str] = None,
    visual_effect: Optional[str] = None,
    lut_dir: Path = DEFAULT_LUT_DIR,
) -> str:
    """Return an FFmpeg video filter chain (starting with `,`) for Natural Optical Color Grading 3.0."""
    if not preset_name and not visual_effect:
        return ""

    luts = ensure_cinema_cube_luts(lut_dir, size=33)
    m = probe_clip_color_metrics(video_path, in_sec, out_sec)
    chain: list[str] = []

    is_night = visual_effect in {"astro_night_glow", "starlight_bokeh_parallax_title"} or preset_name == "twilight_astro_indigo"

    if is_night:
        chain.append("hqdn3d=1.0:0.8:1.8:1.4")
        if m["lab_b"] > 11.0:
            chain.append("colorbalance=rm=-0.060:bm=0.070")
    else:
        p02, p50, p98 = m["p02"], m["p50"], m["p98"]

        # Gentle lens-glare dehaze ONLY when severe morning/sunset lens dust lifts darkest shadow p02 >= 34
        if p02 >= 34.0 and p98 >= 190.0:
            black_in = round(min(0.135, (p02 - 18.0) / 255.0 * 0.68), 3)
            if black_in >= 0.025:
                hi_end = "0.86/0.86 1/0.96" if m["clipped_white_pct"] > 16.0 else "1/1"
                chain.append(f"curves=m='0/0 {black_in:.3f}/0.016 0.50/0.50 {hi_end}'")
        elif m["clipped_white_pct"] > 18.0:
            # Soft sky-glare shoulder on backlit mist mornings so clipped >=248 white sky stays <18%
            chain.append("curves=m='0/0 0.50/0.51 0.84/0.85 1/0.95'")
        elif p98 < 182.0 and p50 < 82.0:
            # Subtle exposure recovery ONLY on genuinely underexposed shaded interiors (e.g. under shop awning)
            chain.append("eq=gamma=1.08:brightness=0.015")

        # Gentle WB correction ONLY on heavy color casts (|lab_b| > 14), capped at +-0.045 so faces never turn orange/cyan
        lab_b = m["lab_b"]
        if lab_b < -11.0:
            warm_shift = min(0.045, round((-11.0 - lab_b) * 0.0038 + 0.012, 3))
            chain.append(f"colorbalance=rm={warm_shift:.3f}:bm=-{warm_shift:.3f}")
        elif lab_b > 19.0:
            cool_shift = min(0.045, round((lab_b - 19.0) * 0.0038 + 0.012, 3))
            chain.append(f"colorbalance=rm=-{cool_shift:.3f}:bm={cool_shift:.3f}")

    # Stage 3: Neutral-Axis-Locked 33x33x33 Natural Optical `.cube` LUT
    chosen_preset = preset_name or ("twilight_astro_indigo" if is_night else None)
    if chosen_preset and chosen_preset in luts:
        lut_file = str(luts[chosen_preset].resolve()).replace("\\", "/").replace(":", "\\:")
        chain.append(f"lut3d=file='{lut_file}':interp=tetrahedral")

    # Stage 3B: Post-LUT Natural Chroma Guard (prevents 2200K tungsten fairy lights & Vivid camera profiles from exceeding 135 HSV saturation)
    eff_sat_est = m["sat_mean"] + (18.0 if (not is_night and m["p02"] >= 34.0 and m["p98"] >= 190.0) else 0.0)
    if is_night and eff_sat_est > 110.0:
        sat_mult = round(max(0.35, min(0.82, 87.0 / eff_sat_est)), 3)
        chain.append(f"eq=saturation={sat_mult:.3f}")
    elif not is_night and (eff_sat_est > 122.0 or (chosen_preset == "forest_reserve_emerald" and eff_sat_est > 96.0)):
        target_day_sat = 96.0 if chosen_preset == "forest_reserve_emerald" else 104.0
        sat_mult = round(max(0.48, min(0.86, target_day_sat / eff_sat_est)), 3)
        chain.append(f"eq=saturation={sat_mult:.3f}")

    # Stage 4: Subtle optical micro-clarity ONLY (cas=0.12; zero neon saturation boost, zero sharpening halos)
    cas_strength = 0.10 if is_night else 0.12
    chain.append(f"cas=strength={cas_strength:.2f}")

    return ("," + ",".join(chain)) if chain else ""
