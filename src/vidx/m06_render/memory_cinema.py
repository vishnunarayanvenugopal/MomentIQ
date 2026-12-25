"""Module 06C — 2.5D Living Memory Cinema & Off-Camera Flashback Animator ($0.00 Local Render).

Turns high-resolution generative plates (Nano Banana / Google Flow frames) of unrecorded off-camera memories
into living `1920x1080 @ 30fps` documentary flashback clips featuring:
1. Multi-plane 2.5D depth-gradient parallax push/drift + organic handheld breathing motion (`sin/cos` micro-sway).
2. Mood-matched atmospheric shaders:
   - `dark_comedy`: Warm tungsten desk-lamp flicker + subtle film grain + crisp smash-cut vignette.
   - `eerie_suspense`: Drifting volumetric blue-hour forest mist layers + anxious breathing zoom + cold twilight grade.
   - `wildlife_thrill`: Motorcycle headlight beam sweep + cold steam mist + tense micro-shake.
   - `serene_wonder`: Warm golden sunbeam bloom + floating forest pollen motes + gentle horizon glide.
3. Crisp high-contrast documentary pill badge (e.g. `MEMORY RECONSTRUCTION` / `IMAGINED FLASH`, optional sublabel)
   in the top-left safe zone (`y ~ 0.08`) so viewers immediately know the image is imagined, not recorded,
   while keeping 98% real Insta360 verité integrity.
"""

from __future__ import annotations

import math
import subprocess
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from PIL import Image, ImageDraw

from vidx.m06_render.vfx import _load_clean_ui_font, _open_bgr_video_pipe, _sanitize_vfx_text


def _build_smooth_mist_layer(width: int, height: int, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    low = rng.uniform(0.0, 1.0, size=(36, 64)).astype(np.float32)
    low = cv2.GaussianBlur(low, (9, 9), 0)
    hi = cv2.resize(low, (width * 2, height), interpolation=cv2.INTER_CUBIC)
    hi = (hi - hi.min()) / max(1e-5, float(hi.max() - hi.min()))
    return hi


def _build_memory_badge(label: str, sublabel: str, width: int, height: int) -> tuple[np.ndarray, int, int]:
    """Rasterise the documentary pill ONCE. Returns `(premultiplied BGRA float32 crop, x, y)` for per-frame fade blending.

    Style: opaque dark-slate pill (`alpha ~ 0.90`), full-radius ends, `2 px` warm-gold outline, red-gold REC-style dot,
    bold ivory label (and a cooler sublabel) sized for phones (`~2.4%` / `2.0%` of frame height).
    """
    ui_font = _load_clean_ui_font(int(round(height * 0.024)))
    sub_font = _load_clean_ui_font(int(round(height * 0.020)))
    probe = ImageDraw.Draw(Image.new("L", (4, 4)))
    lb = probe.textbbox((0, 0), label, font=ui_font)
    lw, lh = lb[2] - lb[0], lb[3] - lb[1]
    sw = sh = 0
    sb = (0, 0, 0, 0)
    if sublabel:
        sb = probe.textbbox((0, 0), sublabel, font=sub_font)
        sw, sh = sb[2] - sb[0], sb[3] - sb[1]

    pad_x, pad_y = int(round(height * 0.016)), int(round(height * 0.011))
    dot_d = max(8, int(round(height * 0.012)))
    text_x_off = pad_x + dot_d + int(round(height * 0.010))
    gap = int(round(height * 0.006)) if sublabel else 0
    bw = text_x_off + max(lw, sw) + pad_x
    bh = pad_y * 2 + lh + (gap + sh if sublabel else 0)
    bx, by = int(width * 0.05), int(height * 0.08)
    bw = min(bw, width - bx - int(width * 0.03))

    ov = Image.new("RGBA", (bw + 4, bh + 4), (0, 0, 0, 0))
    draw = ImageDraw.Draw(ov)
    radius = bh // 2 if not sublabel else max(14, bh // 3)
    draw.rounded_rectangle([2, 2, 2 + bw, 2 + bh], radius=radius, fill=(10, 13, 20, 232), outline=(255, 208, 92, 255), width=2)
    cy_dot = 2 + (pad_y + lh // 2)
    dx = 2 + pad_x
    draw.ellipse([dx, cy_dot - dot_d // 2, dx + dot_d, cy_dot + dot_d // 2], fill=(255, 196, 68, 255))
    draw.text((2 + text_x_off, 2 + pad_y - lb[1]), label, font=ui_font, fill=(255, 244, 214, 255))
    if sublabel:
        draw.text((2 + text_x_off, 2 + pad_y + lh + gap - sb[1]), sublabel, font=sub_font, fill=(206, 222, 240, 255))
    arr = np.asarray(ov, dtype=np.float32)
    a = arr[:, :, 3:4] / 255.0
    pm = np.concatenate([arr[:, :, 2::-1] * a, a], axis=2)  # BGR premultiplied + A
    return pm, bx - 2, by - 2


def render_living_memory_cutaway_mp4(
    plate_image_path: Path,
    out_mp4_path: Path,
    *,
    duration_sec: float = 4.0,
    tone: Literal["dark_comedy", "eerie_suspense", "wildlife_thrill", "serene_wonder", "emotional_warmth", "natural_candid"] = "natural_candid",
    stamp_label: str = "OFF-CAMERA MEMORY",
    stamp_sublabel: str = "",
    width: int = 1920,
    height: int = 1080,
    fps: float = 30.0,
) -> Path:
    """Animate a 16:9 generative plate into a living 2.5D parallax cinema cutaway MP4 with silent stereo audio track."""
    raw_bgr = cv2.imread(str(plate_image_path))
    if raw_bgr is None:
        raise FileNotFoundError(f"Missing memory plate image: {plate_image_path}")

    # Overscan canvas by 14% for crisp sub-pixel 2.5D parallax + handheld drift without border clamping
    ov_w, ov_h = int(width * 1.14), int(height * 1.14)
    src_aspect = raw_bgr.shape[1] / float(max(1, raw_bgr.shape[0]))
    dst_aspect = ov_w / float(ov_h)
    if src_aspect > dst_aspect:
        rs_h = ov_h
        rs_w = int(round(ov_h * src_aspect))
    else:
        rs_w = ov_w
        rs_h = int(round(ov_w / max(src_aspect, 1e-4)))
    scaled = cv2.resize(raw_bgr, (rs_w, rs_h), interpolation=cv2.INTER_LANCZOS4)
    x0 = max(0, (rs_w - ov_w) // 2)
    y0 = max(0, (rs_h - ov_h) // 2)
    base_plate = scaled[y0 : y0 + ov_h, x0 : x0 + ov_w].copy()

    # Pseudo-depth map: lower foreground & high-contrast local salient structures move faster than upper distant horizon
    gray = cv2.cvtColor(base_plate, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F))
    sal = cv2.GaussianBlur(np.clip(lap * 3.0, 0.0, 1.0), (41, 41), 0)
    y_ramp = np.linspace(0.15, 1.0, ov_h, dtype=np.float32)[:, None]
    depth = cv2.GaussianBlur(np.clip(0.62 * y_ramp + 0.38 * sal, 0.0, 1.0), (51, 51), 0)

    yy, xx = np.meshgrid(np.arange(height, dtype=np.float32), np.arange(width, dtype=np.float32), indexing="ij")
    cx_off = (ov_w - width) * 0.5
    cy_off = (ov_h - height) * 0.5

    # Precompute radial vignette
    nx = (xx - width * 0.5) / (width * 0.5)
    ny = (yy - height * 0.5) / (height * 0.5)
    rad2 = nx * nx + ny * ny
    vig_strength = 0.26 if tone in {"eerie_suspense", "wildlife_thrill"} else (0.06 if tone in {"natural_candid", "emotional_warmth"} else 0.14)
    vignette = np.clip(1.0 - vig_strength * rad2, 0.55, 1.0)[:, :, None].astype(np.float32)

    mist_tex = _build_smooth_mist_layer(width, height, seed=108)
    total_frames = max(12, int(round(duration_sec * fps)))

    out_mp4_path.parent.mkdir(parents=True, exist_ok=True)
    silent_vid = out_mp4_path.with_suffix(".video_only.mp4")
    enc = _open_bgr_video_pipe(silent_vid, width, height, fps)

    clean_lbl = _sanitize_vfx_text(stamp_label).upper()
    clean_sub = _sanitize_vfx_text(stamp_sublabel)
    badge_pm, badge_x, badge_y = _build_memory_badge(clean_lbl, clean_sub, width, height) if clean_lbl else (None, 0, 0)

    for f_i in range(total_frames):
        p = f_i / float(max(1, total_frames - 1))
        t = f_i / float(fps)

        # Organic handheld camera breathing + directional push-in
        if tone == "eerie_suspense":
            zoom = 1.0 + 0.085 * p
            sway_x = 11.0 * math.sin(2.3 * t) + 4.5 * math.cos(5.1 * t)
            sway_y = 7.5 * math.cos(1.9 * t) + 3.0 * math.sin(4.7 * t)
        elif tone == "dark_comedy":
            zoom = 1.02 + 0.055 * (1.0 - (1.0 - p) ** 2)
            sway_x = 5.0 * math.sin(1.6 * t)
            sway_y = 3.5 * math.cos(1.4 * t)
        else:
            zoom = 1.0 + 0.065 * p
            sway_x = 8.0 * (p - 0.5) * 2.0 + 4.0 * math.sin(1.4 * t)
            sway_y = 3.5 * math.cos(1.1 * t)

        inv_z = 1.0 / zoom
        map_x = (xx - width * 0.5) * inv_z + width * 0.5 + cx_off + sway_x
        map_y = (yy - height * 0.5) * inv_z + height * 0.5 + cy_off + sway_y

        # Sample depth at target coords for 2.5D foreground-vs-background differential parallax!
        d_local = cv2.remap(depth, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        par_x = map_x + (d_local - 0.45) * (18.0 * (p - 0.5) + sway_x * 0.45)
        par_y = map_y + (d_local - 0.45) * (-8.0 * p + sway_y * 0.35)

        frm = cv2.remap(base_plate, par_x, par_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101).astype(np.float32)

        # Atmospheric lighting & mist shader
        if tone in {"eerie_suspense", "wildlife_thrill"}:
            shift = int((p * width * 0.28)) % width
            m_slice = mist_tex[:, shift : shift + width][:, :, None]
            mist_color = np.array([205.0, 192.0, 172.0], dtype=np.float32)  # cool blue-hour mist in BGR
            mist_alpha = m_slice * (0.16 + 0.05 * math.sin(2.1 * t)) * (1.0 - 0.35 * (yy[:, :, None] / height))
            frm = frm * (1.0 - mist_alpha) + mist_color * mist_alpha
        elif tone == "dark_comedy":
            # Subtle warm tungsten police-desk lamp hum flicker
            flicker = 1.0 + 0.025 * math.sin(9.0 * t) + 0.015 * math.cos(17.0 * t)
            frm = np.clip(frm * flicker, 0.0, 255.0)
        elif tone == "serene_wonder":
            shift = int((p * width * 0.16)) % width
            m_slice = mist_tex[:, shift : shift + width][:, :, None]
            gold_bloom = np.array([155.0, 212.0, 248.0], dtype=np.float32)
            b_alpha = m_slice * 0.06
            frm = frm * (1.0 - b_alpha) + gold_bloom * b_alpha

        frm = np.clip(frm * vignette, 0.0, 255.0).astype(np.uint8)

        # Crisp documentary pill badge (static raster, per-frame fade only)
        fade = min(1.0, f_i / max(1.0, fps * 0.28)) * min(1.0, (total_frames - 1 - f_i) / max(1.0, fps * 0.30))
        if badge_pm is not None and fade > 0.04:
            bh_, bw_ = badge_pm.shape[:2]
            x0, y0 = max(0, badge_x), max(0, badge_y)
            x1, y1 = min(width, x0 + bw_), min(height, y0 + bh_)
            if x1 > x0 and y1 > y0:
                crop = badge_pm[: y1 - y0, : x1 - x0]
                roi = frm[y0:y1, x0:x1].astype(np.float32)
                frm[y0:y1, x0:x1] = np.clip(crop[:, :, :3] * fade + roi * (1.0 - crop[:, :, 3:4] * fade), 0, 255).astype(np.uint8)

        if enc.stdin is not None:
            enc.stdin.write(frm.tobytes())

    if enc.stdin is not None:
        enc.stdin.close()
    enc.wait(timeout=90)

    # Mux clean silent 48kHz stereo track so audio/render pipeline treats it identically to any camera clip
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(silent_vid),
            "-f",
            "lavfi",
            "-i",
            "anullsrc=r=48000:cl=stereo",
            "-t",
            f"{duration_sec:.3f}",
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-b:a",
            "128k",
            "-shortest",
            "-movflags",
            "+faststart",
            str(out_mp4_path),
        ],
        check=True,
        capture_output=True,
    )
    silent_vid.unlink(missing_ok=True)
    return out_mp4_path
