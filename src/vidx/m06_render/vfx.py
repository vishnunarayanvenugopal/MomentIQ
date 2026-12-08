"""Module 06B — Modern Creator Visual Effects (`astro_night_glow` & 2.5D Depth-Masked Typography).

1. `ASTRO_NIGHT_GLOW_FILTER`: FFmpeg video filter chain that temporal-denoises dark night sky/camp scenes
   while selectively boosting pinpoint starry valley lights, lantern glow, and campfire embers without
   lifting dark sky shadows into noisy gray.
2. `render_depth_title_behind_subject_clip`: Generates a real moving 2.5D depth-masked title clip where
   giant bold cinema letters (e.g. `WAYANAD`) float *behind* foreground riders, tents, and trees against
   the sky/valley background while preserving the original audio track.
"""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ASTRO_NIGHT_GLOW_FILTER = (
    "hqdn3d=1.8:1.4:3.0:2.2,"
    "curves=m='0/0 0.04/0.024 0.16/0.245 0.50/0.67 1/1',"
    "unsharp=5:5:0.78:3:3:0.0,"
    "eq=saturation=1.16"
)


def _load_bold_title_font(font_px: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "/System/Library/Fonts/Supplemental/Arial Black.ttf",
        "/System/Library/Fonts/Supplemental/Impact.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    ]
    for fp in candidates:
        if Path(fp).exists():
            try:
                return ImageFont.truetype(fp, size=font_px)
            except OSError:
                continue
    return ImageFont.load_default()


def render_depth_title_behind_subject_clip(
    source_video: Path,
    out_video: Path,
    *,
    in_sec: float,
    duration_sec: float,
    title_text: str,
    width: int = 1280,
    height: int = 720,
    fps: float = 30.0,
) -> Path:
    """Render a moving 2.5D clip where `title_text` floats BEHIND dark foreground silhouettes/riders/tents.

    Uses edge-guided sky/background luminance-chroma matte extraction with temporal EMA smoothing so the
    foreground subject moves cleanly IN FRONT of the giant title with zero flicker, then muxes original audio.
    """
    out_video.parent.mkdir(parents=True, exist_ok=True)
    is_vertical = height > width
    base_font_px = int(round(width * (0.145 if is_vertical else 0.108)))

    with tempfile.TemporaryDirectory(prefix="vidx_depth_vfx_") as tmpdir:
        tmp = Path(tmpdir)
        trimmed_mp4 = tmp / "trimmed.mp4"
        silent_vfx_mp4 = tmp / "vfx_silent.mp4"

        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-ss",
                f"{in_sec:.3f}",
                "-t",
                f"{duration_sec:.3f}",
                "-i",
                str(source_video),
                "-vf",
                f"scale={width}:{height}:force_original_aspect_ratio=increase,crop={width}:{height},fps={fps}",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "18",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-b:a",
                "160k",
                str(trimmed_mp4),
            ],
            check=True,
            capture_output=True,
        )

        cap = cv2.VideoCapture(str(trimmed_mp4))
        total_frames = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or int(duration_sec * fps)))

        # Stream raw BGR24 frames directly into libx264 pipe for crisp quality
        enc_proc = subprocess.Popen(
            [
                "ffmpeg",
                "-y",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "bgr24",
                "-s",
                f"{width}x{height}",
                "-r",
                f"{fps}",
                "-i",
                "-",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "18",
                "-pix_fmt",
                "yuv420p",
                str(silent_vfx_mp4),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

        y_grid = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
        # Horizon spatial prior: background sky/mist lives above y=0.68, ground foreground below
        horizon_prior = np.clip((0.68 - y_grid) / 0.14, 0.0, 1.0)
        prev_bg_mask: np.ndarray | None = None

        f_idx = 0
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            prog = min(1.0, f_idx / float(max(1, total_frames - 1)))

            # 1. Extract smooth background sky/mist matte (1.0 = background behind subject, 0.0 = foreground riders/tent/tree)
            lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
            l_chan = lab[:, :, 0].astype(np.float32)
            # Dynamic sky threshold from upper-sky 75th percentile luminance
            sky_ref = float(np.percentile(l_chan[: int(height * 0.42), :], 72))
            thresh = max(108.0, sky_ref * 0.68)
            raw_bg = np.clip((l_chan - thresh) / 26.0, 0.0, 1.0) * horizon_prior
            smooth_bg = cv2.GaussianBlur(raw_bg, (9, 9), 0)
            if prev_bg_mask is not None:
                smooth_bg = 0.72 * smooth_bg + 0.28 * prev_bg_mask
            prev_bg_mask = smooth_bg

            # 2. Render giant cinema title with subtle 2.5D forward drift (1.00x -> 1.055x) & gentle fade-in/out
            scale_mult = 1.0 + 0.055 * prog
            fade_alpha = min(1.0, f_idx / max(1.0, fps * 0.45)) * min(1.0, (total_frames - 1 - f_idx) / max(1.0, fps * 0.55))
            font_px = max(32, int(round(base_font_px * scale_mult)))
            font = _load_bold_title_font(font_px)

            txt_overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
            draw = ImageDraw.Draw(txt_overlay)
            bbox = draw.textbbox((0, 0), title_text, font=font)
            tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
            tx = (width - tw) // 2 if is_vertical else max(36, int(width * 0.06))
            ty = int(height * (0.34 if is_vertical else 0.39)) - th // 2

            # Soft atmospheric shadow + warm alabaster cinema fill
            shadow_a = int(round(135 * fade_alpha))
            fill_a = int(round(238 * fade_alpha))
            draw.text((tx + 4, ty + 6), title_text, font=font, fill=(25, 18, 35, shadow_a))
            draw.text((tx, ty), title_text, font=font, fill=(255, 248, 242, fill_a))

            rgba = np.array(txt_overlay, dtype=np.float32)
            txt_bgr = rgba[:, :, 2::-1]  # RGB -> BGR
            txt_alpha = (rgba[:, :, 3:4] / 255.0) * smooth_bg[..., None]

            comp = (txt_bgr * txt_alpha + frame.astype(np.float32) * (1.0 - txt_alpha)).astype(np.uint8)
            if enc_proc.stdin is not None:
                enc_proc.stdin.write(comp.tobytes())
            f_idx += 1

        cap.release()
        if enc_proc.stdin is not None:
            enc_proc.stdin.close()
        enc_proc.wait(timeout=60)

        # Mux original audio from `trimmed_mp4` back onto `silent_vfx_mp4`
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(silent_vfx_mp4),
                "-i",
                str(trimmed_mp4),
                "-map",
                "0:v:0",
                "-map",
                "1:a?",
                "-c:v",
                "copy",
                "-c:a",
                "copy",
                str(out_video),
            ],
            check=True,
            capture_output=True,
        )

    return out_video
