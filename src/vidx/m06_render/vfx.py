"""Module 06B — 5-Feature Cinema 2.5D Text & Spatial VFX Engine (Apple Neural Engine + Optical Flow, $0.00 GCP).

Supported Declarative `TimelineClip.visual_effect` VFX Modes:
1. `depth_title_behind_subject`: Giant bold 2.5D cinema title (e.g. `WAYANAD`) floating BEHIND foreground people,
   riders, and tents (fusing Apple Vision `VNGeneratePersonSegmentationRequest` + edge-guided sky/horizon matte).
2. `depth_kinetic_split_callout`: Two-tier 2.5D depth-occluded split headline + animated numeric counter roll-up
   (e.g. `RS. 500` + `CLIFFTOP CAMP LIFELINE` or `1,150 M` + `WAYANAD GHAT CLIMB`) occluded behind subjects/trees.
3. `horizon_tracked_pin_callout`: Optical-flow (`cv2.calcOpticalFlowPyrLK`) motion-tracked `2px` gold elbow leader
   + dark frosted-glass telemetry HUD badge tracking moving landmarks/wildlife (`WILD ELEPHANT · 10 FT AWAY`).
4. `starlight_bokeh_parallax_title`: Wide-tracked luxury cinema typography (`SEA OF STARS`, `6:47 AM · FIRST LIGHT`)
   occluded behind foreground person silhouettes & roaring campfire flames with warm ember bokeh bloom.
5. `subject_pop_freeze_cutout`: 2.5D neural cutout freeze-frame documentary stamp — background dims & blurs while
   sharp Apple-Vision-segmented subjects pop `1.05x` in front of a sliding editorial title card (`CHECHI'S KITCHEN`).
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ASTRO_NIGHT_GLOW_FILTER = (
    "hqdn3d=1.1:0.9:2.0:1.5,"
    "unsharp=5:5:0.55:3:3:0.0"
)

DECLARATIVE_VFX_MODES = {
    "depth_title_behind_subject",
    "depth_kinetic_split_callout",
    "horizon_tracked_pin_callout",
    "starlight_bokeh_parallax_title",
    "subject_pop_freeze_cutout",
    "location_dossier_hud_card",
}


def _load_bold_title_font(font_px: int, *, condensed: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        [
            "/System/Library/Fonts/Supplemental/DIN Condensed Bold.ttf",
            "/System/Library/Fonts/Supplemental/Impact.ttf",
            "/System/Library/Fonts/Supplemental/Arial Black.ttf",
        ]
        if condensed
        else [
            "/System/Library/Fonts/Supplemental/Arial Black.ttf",
            "/System/Library/Fonts/Supplemental/Impact.ttf",
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        ]
    )
    for fp in candidates:
        if Path(fp).exists():
            try:
                return ImageFont.truetype(fp, size=max(14, font_px))
            except OSError:
                continue
    return ImageFont.load_default()


def _sanitize_vfx_text(text: str) -> str:
    """Replace middle-dots and em/en-dashes unsupported by DIN Alternate Bold with crisp ASCII pipes/hyphens."""
    return text.replace("·", "|").replace("–", "-").replace("—", "-")


def _load_clean_ui_font(font_px: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for fp in (
        "/System/Library/Fonts/Supplemental/DIN Alternate Bold.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/System/Library/Fonts/HelveticaNeue.ttc",
    ):
        if Path(fp).exists():
            try:
                return ImageFont.truetype(fp, size=max(12, font_px))
            except OSError:
                continue
    return ImageFont.load_default()


def extract_neural_person_mask(frame_bgr: np.ndarray) -> np.ndarray:
    """Run Apple Neural Engine `VNGeneratePersonSegmentationRequest` (`float32` `[0..1]` foreground person mask)."""
    h, w = frame_bgr.shape[:2]
    try:
        import objc  # type: ignore[import-not-found]
        import Quartz  # type: ignore[import-not-found]
        import Vision  # type: ignore[import-not-found]

        with objc.autorelease_pool():
            rgba = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGBA)
            raw_bytes = rgba.tobytes()
            provider = Quartz.CGDataProviderCreateWithData(None, raw_bytes, h * w * 4, None)
            cg = Quartz.CGImageCreate(
                w,
                h,
                8,
                32,
                w * 4,
                Quartz.CGColorSpaceCreateDeviceRGB(),
                Quartz.kCGImageAlphaNoneSkipLast,
                provider,
                None,
                False,
                Quartz.kCGRenderingIntentDefault,
            )
            req = Vision.VNGeneratePersonSegmentationRequest.alloc().initWithCompletionHandler_(None)
            req.setQualityLevel_(1)  # Balanced (384x512 Neural Engine pass, ~10ms/frame)
            handler = Vision.VNImageRequestHandler.alloc().initWithCGImage_options_(cg, None)
            ok, _ = handler.performRequests_error_([req], None)
            if not ok or not req.results():
                return np.zeros((h, w), dtype=np.float32)
            pb = req.results()[0].pixelBuffer()
            Quartz.CVPixelBufferLockBaseAddress(pb, 1)
            mw, mh = Quartz.CVPixelBufferGetWidth(pb), Quartz.CVPixelBufferGetHeight(pb)
            bpr = Quartz.CVPixelBufferGetBytesPerRow(pb)
            buf = Quartz.CVPixelBufferGetBaseAddress(pb)
            mask_u8 = np.frombuffer(buf.as_buffer(mh * bpr), dtype=np.uint8).reshape((mh, bpr))[:, :mw].copy()
            Quartz.CVPixelBufferUnlockBaseAddress(pb, 1)

        resized = cv2.resize(mask_u8, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
        return cv2.GaussianBlur(resized, (7, 7), 0)
    except Exception:  # noqa: BLE001
        return np.zeros((h, w), dtype=np.float32)


def _compute_background_sky_visibility_matte(
    frame_bgr: np.ndarray,
    horizon_y: float = 0.68,
) -> np.ndarray:
    """Return `bg_vis` `[0..1]` where `1.0` = distant sky/valley behind subject and `0.0` = foreground person/tent/tree."""
    h, _ = frame_bgr.shape[:2]
    y_grid = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    horizon_prior = np.clip((horizon_y - y_grid) / 0.14, 0.0, 1.0)

    lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
    l_chan = lab[:, :, 0].astype(np.float32)
    sky_ref = float(np.percentile(l_chan[: max(8, int(h * 0.42)), :], 72))
    thresh = max(96.0, sky_ref * 0.66)
    sky_bg = np.clip((l_chan - thresh) / 26.0, 0.0, 1.0) * horizon_prior

    # Fuse Apple Neural Engine person mask so bright helmets/jackets NEVER let background text bleed through!
    person_fg = extract_neural_person_mask(frame_bgr)
    combined_bg = sky_bg * (1.0 - np.clip(person_fg * 1.25, 0.0, 1.0))
    return cv2.GaussianBlur(combined_bg, (9, 9), 0)


def _trim_source_segment(
    source_video: Path,
    trimmed_mp4: Path,
    in_sec: float,
    duration_sec: float,
    width: int,
    height: int,
    fps: float,
) -> None:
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
            f"scale={width}:{height}:force_original_aspect_ratio=increase:flags=lanczos,crop={width}:{height},fps={fps}",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "17",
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


def _open_bgr_video_pipe(out_silent_mp4: Path, width: int, height: int, fps: float) -> subprocess.Popen:
    return subprocess.Popen(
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
            "17",
            "-pix_fmt",
            "yuv420p",
            str(out_silent_mp4),
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def _mux_audio_from_trimmed(silent_mp4: Path, trimmed_mp4: Path, out_video: Path) -> Path:
    out_video.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(silent_mp4),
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
            "-movflags",
            "+faststart",
            str(out_video),
        ],
        check=True,
        capture_output=True,
    )
    return out_video


def render_depth_title_behind_subject_clip(
    source_video: Path,
    out_video: Path,
    *,
    in_sec: float,
    duration_sec: float,
    title_text: str,
    subtitle_text: str = "",
    width: int = 1920,
    height: int = 1080,
    fps: float = 30.0,
) -> Path:
    """VFX #1: Giant 2.5D cinema title (`WAYANAD`) occluded behind Apple-Vision-segmented people, riders & tents."""
    is_vertical = height > width
    base_font_px = int(round(width * (0.145 if is_vertical else 0.112)))

    with tempfile.TemporaryDirectory(prefix="vidx_depth_vfx_") as tmpdir:
        tmp = Path(tmpdir)
        trimmed_mp4 = tmp / "trimmed.mp4"
        silent_mp4 = tmp / "silent.mp4"
        _trim_source_segment(source_video, trimmed_mp4, in_sec, duration_sec, width, height, fps)

        cap = cv2.VideoCapture(str(trimmed_mp4))
        total_frames = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or int(duration_sec * fps)))
        enc = _open_bgr_video_pipe(silent_mp4, width, height, fps)

        prev_bg: Optional[np.ndarray] = None
        f_idx = 0
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            prog = min(1.0, f_idx / float(max(1, total_frames - 1)))
            bg_vis = _compute_background_sky_visibility_matte(frame, horizon_y=0.70)
            if prev_bg is not None:
                bg_vis = 0.72 * bg_vis + 0.28 * prev_bg
            prev_bg = bg_vis

            scale_mult = 1.0 + 0.052 * prog
            fade_a = min(1.0, f_idx / max(1.0, fps * 0.42)) * min(1.0, (total_frames - 1 - f_idx) / max(1.0, fps * 0.50))
            font = _load_bold_title_font(int(round(base_font_px * scale_mult)))

            ov = Image.new("RGBA", (width, height), (0, 0, 0, 0))
            draw = ImageDraw.Draw(ov)
            bbox = draw.textbbox((0, 0), title_text, font=font)
            tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
            tx = (width - tw) // 2 if is_vertical else max(48, int(width * 0.065))
            ty = int(height * (0.33 if is_vertical else 0.37)) - th // 2

            if subtitle_text:
                sub_font = _load_clean_ui_font(int(round(height * 0.026)))
                spaced_sub = "  ".join(_sanitize_vfx_text(subtitle_text).upper())
                draw.text((tx + 4, ty - int(height * 0.042)), spaced_sub, font=sub_font, fill=(255, 214, 78, int(235 * fade_a)))

            draw.text((tx + 5, ty + 7), title_text, font=font, fill=(18, 14, 28, int(145 * fade_a)))
            draw.text((tx, ty), title_text, font=font, fill=(255, 248, 240, int(242 * fade_a)))

            rgba = np.array(ov, dtype=np.float32)
            txt_bgr = rgba[:, :, 2::-1]
            txt_alpha = (rgba[:, :, 3:4] / 255.0) * bg_vis[..., None]
            comp = (txt_bgr * txt_alpha + frame.astype(np.float32) * (1.0 - txt_alpha)).astype(np.uint8)
            if enc.stdin is not None:
                enc.stdin.write(comp.tobytes())
            f_idx += 1

        cap.release()
        if enc.stdin is not None:
            enc.stdin.close()
        enc.wait(timeout=90)
        return _mux_audio_from_trimmed(silent_mp4, trimmed_mp4, out_video)


def _format_rolling_headline(headline: str, prog: float) -> str:
    """Animate leading numbers smoothly during the first 0.75s (e.g. `RS. 500` -> rolls `0 -> 500`)."""
    roll_p = min(1.0, prog / 0.24)
    if roll_p >= 0.99:
        return headline
    m = re.search(r"(\d[\d,]*)", headline)
    if not m:
        return headline
    raw_num = int(m.group(1).replace(",", ""))
    eased = 1.0 - (1.0 - roll_p) ** 3
    cur_val = max(1, int(round(raw_num * eased)))
    formatted = f"{cur_val:,}" if "," in m.group(1) else str(cur_val)
    return headline[: m.start(1)] + formatted + headline[m.end(1) :]


def render_depth_kinetic_split_callout_clip(
    source_video: Path,
    out_video: Path,
    *,
    in_sec: float,
    duration_sec: float,
    headline: str,
    eyebrow: str,
    width: int = 1920,
    height: int = 1080,
    fps: float = 30.0,
) -> Path:
    """VFX #2: Two-tier 2.5D depth-occluded split cinema headline + animated numeric telemetry counter."""
    is_vertical = height > width
    hero_px = int(round(width * (0.125 if is_vertical else 0.088)))
    eye_px = int(round(width * (0.036 if is_vertical else 0.022)))

    with tempfile.TemporaryDirectory(prefix="vidx_split_vfx_") as tmpdir:
        tmp = Path(tmpdir)
        trimmed_mp4 = tmp / "trimmed.mp4"
        silent_mp4 = tmp / "silent.mp4"
        _trim_source_segment(source_video, trimmed_mp4, in_sec, duration_sec, width, height, fps)

        cap = cv2.VideoCapture(str(trimmed_mp4))
        total_frames = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or int(duration_sec * fps)))
        enc = _open_bgr_video_pipe(silent_mp4, width, height, fps)

        prev_fg: Optional[np.ndarray] = None
        f_idx = 0
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            prog = min(1.0, f_idx / float(max(1, total_frames - 1)))
            # Foreground person/rider mask occludes the giant callout!
            person_fg = extract_neural_person_mask(frame)
            if prev_fg is not None:
                person_fg = 0.72 * person_fg + 0.28 * prev_fg
            prev_fg = person_fg
            bg_allow = 1.0 - np.clip(person_fg * 1.18, 0.0, 1.0)

            fade_a = min(1.0, f_idx / max(1.0, fps * 0.35)) * min(1.0, (total_frames - 1 - f_idx) / max(1.0, fps * 0.45))
            slide_y = int(round((1.0 - min(1.0, f_idx / max(1.0, fps * 0.40))) * 22))
            scale_mult = 0.985 + 0.045 * prog

            h_font = _load_bold_title_font(int(round(hero_px * scale_mult)), condensed=True)
            e_font = _load_clean_ui_font(eye_px)
            live_head = _format_rolling_headline(_sanitize_vfx_text(headline).upper(), prog)
            clean_eye = _sanitize_vfx_text(eyebrow).upper()

            ov = Image.new("RGBA", (width, height), (0, 0, 0, 0))
            draw = ImageDraw.Draw(ov)

            hb = draw.textbbox((0, 0), live_head, font=h_font)
            hw, hh = hb[2] - hb[0], hb[3] - hb[1]
            eb = draw.textbbox((0, 0), clean_eye, font=e_font)
            ew, eh = eb[2] - eb[0], eb[3] - eb[1]

            x0 = (width - max(hw, ew + 28)) // 2 if is_vertical else int(width * 0.07)
            y0 = int(height * (0.22 if is_vertical else 0.23)) + slide_y

            # Gold accent eyebrow pill
            pill_a = int(round(220 * fade_a))
            draw.rounded_rectangle([x0, y0, x0 + ew + 28, y0 + eh + 14], radius=7, fill=(18, 20, 26, pill_a), outline=(255, 212, 68, pill_a), width=2)
            draw.text((x0 + 14, y0 + 6 - eb[1]), clean_eye, font=e_font, fill=(255, 218, 82, int(248 * fade_a)))

            hy = y0 + eh + 22
            draw.text((x0 + 4, hy + 6 - hb[1]), live_head, font=h_font, fill=(12, 14, 20, int(165 * fade_a)))
            draw.text((x0, hy - hb[1]), live_head, font=h_font, fill=(255, 249, 242, int(244 * fade_a)))

            rgba = np.array(ov, dtype=np.float32)
            txt_bgr = rgba[:, :, 2::-1]
            txt_alpha = (rgba[:, :, 3:4] / 255.0) * bg_allow[..., None]
            comp = (txt_bgr * txt_alpha + frame.astype(np.float32) * (1.0 - txt_alpha)).astype(np.uint8)
            if enc.stdin is not None:
                enc.stdin.write(comp.tobytes())
            f_idx += 1

        cap.release()
        if enc.stdin is not None:
            enc.stdin.close()
        enc.wait(timeout=90)
        return _mux_audio_from_trimmed(silent_mp4, trimmed_mp4, out_video)


def render_horizon_tracked_pin_callout_clip(
    source_video: Path,
    out_video: Path,
    *,
    in_sec: float,
    duration_sec: float,
    label: str,
    sublabel: str = "",
    anchor_xy: tuple[float, float] = (0.62, 0.48),
    width: int = 1920,
    height: int = 1080,
    fps: float = 30.0,
) -> Path:
    """VFX #3: Optical-Flow (`calcOpticalFlowPyrLK`) motion-tracked gold leader line & frosted-glass HUD callout."""
    is_vertical = height > width
    lbl_font = _load_clean_ui_font(int(round(width * (0.036 if is_vertical else 0.020))))
    sub_font = _load_clean_ui_font(int(round(width * (0.026 if is_vertical else 0.0145))))

    with tempfile.TemporaryDirectory(prefix="vidx_pin_vfx_") as tmpdir:
        tmp = Path(tmpdir)
        trimmed_mp4 = tmp / "trimmed.mp4"
        silent_mp4 = tmp / "silent.mp4"
        _trim_source_segment(source_video, trimmed_mp4, in_sec, duration_sec, width, height, fps)

        cap = cv2.VideoCapture(str(trimmed_mp4))
        total_frames = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or int(duration_sec * fps)))
        enc = _open_bgr_video_pipe(silent_mp4, width, height, fps)

        prev_gray: Optional[np.ndarray] = None
        track_pts: Optional[np.ndarray] = None
        ema_xy = np.array([anchor_xy[0] * width, anchor_xy[1] * height], dtype=np.float32)

        f_idx = 0
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            if prev_gray is None or track_pts is None or len(track_pts) < 3:
                rx, ry = int(ema_xy[0]), int(ema_xy[1])
                patch_mask = np.zeros_like(gray)
                rad = int(min(width, height) * 0.11)
                cv2.circle(patch_mask, (np.clip(rx, rad, width - rad), np.clip(ry, rad, height - rad)), rad, 255, -1)
                corners = cv2.goodFeaturesToTrack(gray, maxCorners=16, qualityLevel=0.04, minDistance=7, mask=patch_mask)
                track_pts = corners if corners is not None else np.array([[[ema_xy[0], ema_xy[1]]]], dtype=np.float32)
            else:
                nxt, st, _ = cv2.calcOpticalFlowPyrLK(prev_gray, gray, track_pts, None, winSize=(21, 21), maxLevel=3)
                if nxt is not None and st is not None and np.any(st == 1):
                    good = nxt[st == 1]
                    med = np.median(good, axis=0)
                    ema_xy = 0.68 * ema_xy + 0.32 * med
                    ema_xy[0] = np.clip(ema_xy[0], width * 0.14, width * 0.86)
                    ema_xy[1] = np.clip(ema_xy[1], height * 0.18, height * 0.80)
                    track_pts = good.reshape(-1, 1, 2)
            prev_gray = gray

            fade_a = min(1.0, max(0.0, (f_idx - fps * 0.15) / max(1.0, fps * 0.35))) * min(
                1.0, (total_frames - 1 - f_idx) / max(1.0, fps * 0.45)
            )
            if fade_a > 0.02:
                ov = Image.new("RGBA", (width, height), (0, 0, 0, 0))
                draw = ImageDraw.Draw(ov)
                px, py = int(round(ema_xy[0])), int(round(ema_xy[1]))
                dir_x = -1 if px > width * 0.54 else 1
                elbow_x = px + dir_x * int(width * (0.08 if is_vertical else 0.055))
                elbow_y = max(int(height * 0.16), py - int(height * 0.085))

                clean_lbl = _sanitize_vfx_text(label).upper()
                clean_sub = _sanitize_vfx_text(sublabel).upper()
                tb = draw.textbbox((0, 0), clean_lbl, font=lbl_font)
                tw, th = tb[2] - tb[0], tb[3] - tb[1]
                sw, sh = 0, 0
                if clean_sub:
                    sb = draw.textbbox((0, 0), clean_sub, font=sub_font)
                    sw, sh = sb[2] - sb[0], sb[3] - sb[1]

                box_w = max(tw, sw) + 34
                box_h = th + (sh + 10 if clean_sub else 0) + 22
                bx0 = max(24, min(width - box_w - 24, elbow_x if dir_x > 0 else elbow_x - box_w))
                by0 = max(24, elbow_y - box_h // 2)
                line_end_x = bx0 if dir_x > 0 else bx0 + box_w

                gold_a = int(round(240 * fade_a))
                # Pulsing target ring + elbow leader line
                pulse_r = 7 + int(3 * np.sin(f_idx * 0.22))
                draw.ellipse([px - pulse_r, py - pulse_r, px + pulse_r, py + pulse_r], outline=(255, 214, 68, gold_a), width=2)
                draw.ellipse([px - 4, py - 4, px + 4, py + 4], fill=(255, 224, 96, gold_a))
                draw.line([(px, py), (elbow_x, elbow_y), (line_end_x, elbow_y)], fill=(255, 214, 68, gold_a), width=3)

                # Frosted dark cinema HUD card
                draw.rounded_rectangle(
                    [bx0, by0, bx0 + box_w, by0 + box_h],
                    radius=11,
                    fill=(12, 15, 22, int(round(205 * fade_a))),
                    outline=(255, 214, 68, int(round(225 * fade_a))),
                    width=2,
                )
                draw.text((bx0 + 17, by0 + 10 - tb[1]), clean_lbl, font=lbl_font, fill=(255, 248, 236, int(248 * fade_a)))
                if clean_sub:
                    draw.text(
                        (bx0 + 17, by0 + 14 + th),
                        clean_sub,
                        font=sub_font,
                        fill=(255, 214, 78, int(235 * fade_a)),
                    )

                rgba = np.array(ov, dtype=np.float32)
                a_ch = rgba[:, :, 3:4] / 255.0
                frame = (rgba[:, :, 2::-1] * a_ch + frame.astype(np.float32) * (1.0 - a_ch)).astype(np.uint8)

            if enc.stdin is not None:
                enc.stdin.write(frame.tobytes())
            f_idx += 1

        cap.release()
        if enc.stdin is not None:
            enc.stdin.close()
        enc.wait(timeout=90)
        return _mux_audio_from_trimmed(silent_mp4, trimmed_mp4, out_video)


def render_starlight_bokeh_parallax_title_clip(
    source_video: Path,
    out_video: Path,
    *,
    in_sec: float,
    duration_sec: float,
    title_text: str,
    eyebrow_text: str = "",
    width: int = 1920,
    height: int = 1080,
    fps: float = 30.0,
) -> Path:
    """VFX #4: Luxury wide-tracked night/sunrise title occluded behind foreground people & bright campfire flames."""
    is_vertical = height > width
    base_px = int(round(width * (0.095 if is_vertical else 0.068)))
    eye_px = int(round(width * (0.030 if is_vertical else 0.018)))

    with tempfile.TemporaryDirectory(prefix="vidx_star_vfx_") as tmpdir:
        tmp = Path(tmpdir)
        trimmed_mp4 = tmp / "trimmed.mp4"
        silent_mp4 = tmp / "silent.mp4"
        _trim_source_segment(source_video, trimmed_mp4, in_sec, duration_sec, width, height, fps)

        cap = cv2.VideoCapture(str(trimmed_mp4))
        total_frames = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or int(duration_sec * fps)))
        enc = _open_bgr_video_pipe(silent_mp4, width, height, fps)

        prev_fg: Optional[np.ndarray] = None
        f_idx = 0
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            prog = min(1.0, f_idx / float(max(1, total_frames - 1)))

            # Occlude behind foreground people AND bright campfire flames / rising sparks!
            person_fg = extract_neural_person_mask(frame)
            b_ch, g_ch, r_ch = cv2.split(frame.astype(np.float32))
            flame_fg = np.clip((r_ch - 185.0) / 55.0, 0.0, 1.0) * np.clip((r_ch - b_ch - 45.0) / 60.0, 0.0, 1.0)
            fg_mask = np.maximum(person_fg, cv2.GaussianBlur(flame_fg, (9, 9), 0))
            if prev_fg is not None:
                fg_mask = 0.72 * fg_mask + 0.28 * prev_fg
            prev_fg = fg_mask
            bg_allow = 1.0 - np.clip(fg_mask * 1.15, 0.0, 1.0)

            fade_a = min(1.0, f_idx / max(1.0, fps * 0.55)) * min(1.0, (total_frames - 1 - f_idx) / max(1.0, fps * 0.60))
            t_font = _load_bold_title_font(int(round(base_px * (1.0 + 0.04 * prog))), condensed=True)
            e_font = _load_clean_ui_font(eye_px)

            spaced_title = " ".join(title_text.upper())
            ov = Image.new("RGBA", (width, height), (0, 0, 0, 0))
            draw = ImageDraw.Draw(ov)

            tb = draw.textbbox((0, 0), spaced_title, font=t_font)
            tw, th = tb[2] - tb[0], tb[3] - tb[1]
            tx = (width - tw) // 2
            ty = int(height * (0.25 if is_vertical else 0.24)) - th // 2

            if eyebrow_text:
                spaced_eye = "  ".join(_sanitize_vfx_text(eyebrow_text).upper())
                eb = draw.textbbox((0, 0), spaced_eye, font=e_font)
                ew = eb[2] - eb[0]
                draw.text(((width - ew) // 2, ty - int(height * 0.048)), spaced_eye, font=e_font, fill=(255, 214, 88, int(228 * fade_a)))

            # Warm golden halo + crisp ivory cinema letters
            draw.text((tx, ty + 3), spaced_title, font=t_font, fill=(255, 165, 52, int(90 * fade_a)))
            draw.text((tx, ty), spaced_title, font=t_font, fill=(255, 248, 236, int(238 * fade_a)))

            rgba = np.array(ov, dtype=np.float32)
            glow_rgb = cv2.GaussianBlur(rgba[:, :, 2::-1], (25, 25), 0)
            glow_a = (cv2.GaussianBlur(rgba[:, :, 3], (25, 25), 0)[..., None] / 255.0) * 0.35 * bg_allow[..., None]
            txt_a = (rgba[:, :, 3:4] / 255.0) * bg_allow[..., None]

            base_f = np.clip(frame.astype(np.float32) + glow_rgb * glow_a, 0.0, 255.0)
            comp = (rgba[:, :, 2::-1] * txt_a + base_f * (1.0 - txt_a)).astype(np.uint8)
            if enc.stdin is not None:
                enc.stdin.write(comp.tobytes())
            f_idx += 1

        cap.release()
        if enc.stdin is not None:
            enc.stdin.close()
        enc.wait(timeout=90)
        return _mux_audio_from_trimmed(silent_mp4, trimmed_mp4, out_video)


def render_subject_pop_freeze_cutout_clip(
    source_video: Path,
    out_video: Path,
    *,
    in_sec: float,
    duration_sec: float,
    stamp_title: str,
    stamp_subtitle: str = "",
    freeze_at_frac: float = 0.32,
    hold_sec: float = 1.35,
    width: int = 1920,
    height: int = 1080,
    fps: float = 30.0,
) -> Path:
    """VFX #5: 2.5D Neural Person-Cutout Freeze-Frame Pop — background dims/blurs, title slides behind sharp people!"""
    is_vertical = height > width
    title_px = int(round(width * (0.115 if is_vertical else 0.082)))
    sub_px = int(round(width * (0.032 if is_vertical else 0.020)))

    with tempfile.TemporaryDirectory(prefix="vidx_pop_vfx_") as tmpdir:
        tmp = Path(tmpdir)
        raw_dur = max(0.5, duration_sec - hold_sec)
        trimmed_mp4 = tmp / "trimmed.mp4"
        silent_mp4 = tmp / "silent.mp4"
        _trim_source_segment(source_video, trimmed_mp4, in_sec, duration_sec, width, height, fps)

        cap = cv2.VideoCapture(str(trimmed_mp4))
        src_frames: list[np.ndarray] = []
        max_read = max(1, int(round(raw_dur * fps)))
        while len(src_frames) < max_read:
            ok, fr = cap.read()
            if not ok or fr is None:
                break
            src_frames.append(fr)
        cap.release()
        if not src_frames:
            return source_video

        freeze_idx = max(0, min(len(src_frames) - 1, int(round(len(src_frames) * freeze_at_frac))))
        freeze_frame = src_frames[freeze_idx]
        person_mask = extract_neural_person_mask(freeze_frame)
        # Fallback center-subject vignette only if no person detected
        if float(person_mask.max()) < 0.25:
            yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
            person_mask = np.exp(-(((xx - width * 0.5) / (width * 0.28)) ** 2 + ((yy - height * 0.58) / (height * 0.34)) ** 2))

        blurred_bg = cv2.GaussianBlur(freeze_frame, (21, 21), 0).astype(np.float32) * 0.56
        hold_frames = max(1, int(round(hold_sec * fps)))

        enc = _open_bgr_video_pipe(silent_mp4, width, height, fps)

        # 1. Pre-freeze live frames
        for fr in src_frames[:freeze_idx]:
            if enc.stdin is not None:
                enc.stdin.write(fr.tobytes())

        # 2. Freeze-frame 2.5D neural subject pop + behind-subject title card!
        t_font = _load_bold_title_font(title_px, condensed=True)
        s_font = _load_clean_ui_font(sub_px)
        for h_i in range(hold_frames):
            hp = h_i / float(max(1, hold_frames - 1))
            env = min(1.0, h_i / max(1.0, fps * 0.18)) * min(1.0, (hold_frames - 1 - h_i) / max(1.0, fps * 0.20))

            bg_layer = blurred_bg * env + freeze_frame.astype(np.float32) * (1.0 - env)

            # Title card rendered ON TOP of dimmed blurred background, BEHIND sharp popped people!
            ov = Image.new("RGBA", (width, height), (0, 0, 0, 0))
            draw = ImageDraw.Draw(ov)
            tb = draw.textbbox((0, 0), stamp_title.upper(), font=t_font)
            tw, th = tb[2] - tb[0], tb[3] - tb[1]
            slide_x = int(round((1.0 - env) * -40))
            tx = ((width - tw) // 2 if is_vertical else int(width * 0.07)) + slide_x
            ty = int(height * (0.24 if is_vertical else 0.25))

            if stamp_subtitle:
                draw.text((tx + 2, ty - int(height * 0.044)), _sanitize_vfx_text(stamp_subtitle).upper(), font=s_font, fill=(255, 214, 72, int(245 * env)))
            draw.text((tx + 5, ty + 6 - tb[1]), stamp_title.upper(), font=t_font, fill=(10, 12, 18, int(175 * env)))
            draw.text((tx, ty - tb[1]), stamp_title.upper(), font=t_font, fill=(255, 248, 238, int(246 * env)))

            rgba = np.array(ov, dtype=np.float32)
            t_a = rgba[:, :, 3:4] / 255.0
            mid_comp = rgba[:, :, 2::-1] * t_a + bg_layer * (1.0 - t_a)

            # Subtle 1.00 -> 1.045x zoom pop on sharp foreground person cutout!
            pop_scale = 1.0 + 0.045 * env * (0.65 + 0.35 * hp)
            m_mat = cv2.getRotationMatrix2D((width * 0.5, height * 0.58), 0.0, pop_scale)
            fg_popped = cv2.warpAffine(freeze_frame, m_mat, (width, height), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            mask_popped = cv2.warpAffine(person_mask, m_mat, (width, height), flags=cv2.INTER_LINEAR)[..., None]

            # Crisp white/gold rim highlight around popped subject
            rim = np.clip(cv2.dilate(mask_popped[:, :, 0], np.ones((7, 7), np.uint8)) - mask_popped[:, :, 0], 0.0, 1.0)[..., None] * env * 0.65
            with_rim = np.clip(mid_comp * (1.0 - rim) + np.array([120.0, 220.0, 255.0], dtype=np.float32) * rim, 0.0, 255.0)
            final_f = (fg_popped.astype(np.float32) * mask_popped + with_rim * (1.0 - mask_popped)).astype(np.uint8)
            if enc.stdin is not None:
                enc.stdin.write(final_f.tobytes())

        # 3. Post-freeze live continuation
        for fr in src_frames[freeze_idx:]:
            if enc.stdin is not None:
                enc.stdin.write(fr.tobytes())

        if enc.stdin is not None:
            enc.stdin.close()
        enc.wait(timeout=90)
        return _mux_audio_from_trimmed(silent_mp4, trimmed_mp4, out_video)


def ensure_rendered_vfx_clip(
    source_path: str,
    in_sec: float,
    out_sec: float,
    visual_effect: str,
    vfx_params: dict[str, Any],
    cache_dir: Path,
    *,
    width: int = 1920,
    height: int = 1080,
    fps: float = 30.0,
) -> Optional[Path]:
    """Declaratively render and cache any of the 5 Cinema 2.5D VFX modes into `cache_dir`."""
    if visual_effect not in DECLARATIVE_VFX_MODES:
        return None
    src = Path(source_path)
    if not src.exists():
        return None

    dur = round(max(0.5, out_sec - in_sec), 3)
    sig_payload = json.dumps(
        {
            "src": str(src.resolve()),
            "mtime": round(src.stat().st_mtime, 1),
            "in": round(in_sec, 3),
            "dur": dur,
            "vfx": visual_effect,
            "params": vfx_params,
            "w": width,
            "h": height,
            "fps": fps,
        },
        sort_keys=True,
    )
    digest = hashlib.sha1(sig_payload.encode("utf-8")).hexdigest()[:12]
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_mp4 = cache_dir / f"vfx_{visual_effect}_{width}x{height}_{digest}.mp4"
    if out_mp4.exists() and out_mp4.stat().st_size > 10_000:
        return out_mp4

    if visual_effect == "depth_title_behind_subject":
        return render_depth_title_behind_subject_clip(
            src,
            out_mp4,
            in_sec=in_sec,
            duration_sec=dur,
            title_text=str(vfx_params.get("title", "WAYANAD")),
            subtitle_text=str(vfx_params.get("subtitle", "")),
            width=width,
            height=height,
            fps=fps,
        )
    if visual_effect == "depth_kinetic_split_callout":
        return render_depth_kinetic_split_callout_clip(
            src,
            out_mp4,
            in_sec=in_sec,
            duration_sec=dur,
            headline=str(vfx_params.get("headline", "RS. 500")),
            eyebrow=str(vfx_params.get("eyebrow", "CLIFFTOP LIFELINE")),
            width=width,
            height=height,
            fps=fps,
        )
    if visual_effect == "horizon_tracked_pin_callout":
        axy = vfx_params.get("anchor_xy", [0.62, 0.48])
        return render_horizon_tracked_pin_callout_clip(
            src,
            out_mp4,
            in_sec=in_sec,
            duration_sec=dur,
            label=str(vfx_params.get("label", "WILD ELEPHANT")),
            sublabel=str(vfx_params.get("sublabel", "10 FT FROM TARMAC")),
            anchor_xy=(float(axy[0]), float(axy[1])),
            width=width,
            height=height,
            fps=fps,
        )
    if visual_effect == "starlight_bokeh_parallax_title":
        return render_starlight_bokeh_parallax_title_clip(
            src,
            out_mp4,
            in_sec=in_sec,
            duration_sec=dur,
            title_text=str(vfx_params.get("title", "SEA OF STARS")),
            eyebrow_text=str(vfx_params.get("eyebrow", "WAYANAD VALLEY")),
            width=width,
            height=height,
            fps=fps,
        )
    if visual_effect == "subject_pop_freeze_cutout":
        return render_subject_pop_freeze_cutout_clip(
            src,
            out_mp4,
            in_sec=in_sec,
            duration_sec=dur,
            stamp_title=str(vfx_params.get("title", "CHECHI'S KITCHEN")),
            stamp_subtitle=str(vfx_params.get("subtitle", "HOMELY KERALA FOOD")),
            freeze_at_frac=float(vfx_params.get("freeze_at_frac", 0.32)),
            hold_sec=float(vfx_params.get("hold_sec", 1.35)),
            width=width,
            height=height,
            fps=fps,
        )
    if visual_effect == "location_dossier_hud_card":
        return render_location_dossier_hud_card_clip(
            src,
            out_mp4,
            in_sec=in_sec,
            duration_sec=dur,
            place_title=str(vfx_params.get("title", "EDAKKAL & SULTAN BATHERY")),
            elevation_weather=str(vfx_params.get("weather", "1,200 M | DEC 12C MIST")),
            history_line=str(vfx_params.get("history", "6,000 BCE NEOLITHIC ROCK SHELTER")),
            specialty_line=str(vfx_params.get("specialty", "MALABAR PEPPER & ROBUSTA COFFEE")),
            width=width,
            height=height,
            fps=fps,
        )
    return None


def render_location_dossier_hud_card_clip(
    source_video: Path,
    out_video: Path,
    *,
    in_sec: float,
    duration_sec: float,
    place_title: str,
    elevation_weather: str,
    history_line: str,
    specialty_line: str = "",
    width: int = 1920,
    height: int = 1080,
    fps: float = 30.0,
) -> Path:
    """VFX #6: Frosted-glass Expedition Location Dossier HUD Card (Elevation, Dec Weather, Historic Event, Specialty)."""
    is_vertical = height > width
    t_font = _load_bold_title_font(int(round(height * (0.028 if is_vertical else 0.036))), condensed=True)
    w_font = _load_clean_ui_font(int(round(height * (0.017 if is_vertical else 0.021))))
    b_font = _load_clean_ui_font(int(round(height * (0.016 if is_vertical else 0.020))))

    p_clean = _sanitize_vfx_text(place_title).upper()
    w_clean = _sanitize_vfx_text(elevation_weather).upper()
    h_clean = _sanitize_vfx_text(history_line)
    s_clean = _sanitize_vfx_text(specialty_line)

    with tempfile.TemporaryDirectory(prefix="vidx_dossier_vfx_") as tmpdir:
        tmp = Path(tmpdir)
        trimmed_mp4 = tmp / "trimmed.mp4"
        silent_mp4 = tmp / "silent.mp4"
        _trim_source_segment(source_video, trimmed_mp4, in_sec, duration_sec, width, height, fps)

        cap = cv2.VideoCapture(str(trimmed_mp4))
        total_frames = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or int(duration_sec * fps)))
        enc = _open_bgr_video_pipe(silent_mp4, width, height, fps)

        card_w = int(width * (0.84 if is_vertical else 0.42))
        card_h = int(height * (0.165 if is_vertical else 0.215))
        base_x = int(width * (0.06 if is_vertical else 0.045))
        base_y = int(height * (0.11 if is_vertical else 0.10))

        f_idx = 0
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            enter = min(1.0, f_idx / max(1.0, fps * 0.42))
            exit_a = min(1.0, (total_frames - 1 - f_idx) / max(1.0, fps * 0.45))
            alpha = float((1.0 - (1.0 - enter) ** 3) * exit_a)
            slide_dx = int(round((1.0 - alpha) * -36))
            cx = max(12, base_x + slide_dx)
            cy = base_y

            # Frosted-glass blur inside HUD rectangle
            comp = frame.copy()
            roi = comp[cy : min(height, cy + card_h), cx : min(width, cx + card_w)]
            if roi.size > 0 and alpha > 0.02:
                blurred_roi = cv2.GaussianBlur(roi, (25, 25), 0).astype(np.float32) * 0.42
                comp[cy : min(height, cy + card_h), cx : min(width, cx + card_w)] = (
                    blurred_roi * (0.82 * alpha) + roi.astype(np.float32) * (1.0 - 0.82 * alpha)
                ).astype(np.uint8)

            ov = Image.new("RGBA", (width, height), (0, 0, 0, 0))
            draw = ImageDraw.Draw(ov)
            # Subtle border + warm gold expedition accent bar
            draw.rounded_rectangle(
                [cx, cy, cx + card_w, cy + card_h],
                radius=12,
                fill=(10, 14, 20, int(115 * alpha)),
                outline=(255, 215, 110, int(130 * alpha)),
                width=2,
            )
            draw.rounded_rectangle(
                [cx, cy + 10, cx + 6, cy + card_h - 10],
                radius=3,
                fill=(255, 204, 72, int(245 * alpha)),
            )

            pad_x = cx + 22
            draw.text((pad_x, cy + int(card_h * 0.10)), w_clean, font=w_font, fill=(255, 208, 84, int(245 * alpha)))
            draw.text((pad_x, cy + int(card_h * 0.26)), p_clean, font=t_font, fill=(255, 250, 242, int(250 * alpha)))
            draw.text((pad_x, cy + int(card_h * 0.57)), f"HISTORY: {h_clean}", font=b_font, fill=(220, 232, 245, int(238 * alpha)))
            if s_clean:
                draw.text((pad_x, cy + int(card_h * 0.76)), f"SPECIALTY: {s_clean}", font=b_font, fill=(178, 232, 198, int(238 * alpha)))

            rgba = np.array(ov, dtype=np.float32)
            a_ch = rgba[:, :, 3:4] / 255.0
            out_f = (rgba[:, :, 2::-1] * a_ch + comp.astype(np.float32) * (1.0 - a_ch)).astype(np.uint8)
            if enc.stdin is not None:
                enc.stdin.write(out_f.tobytes())
            f_idx += 1

        cap.release()
        if enc.stdin is not None:
            enc.stdin.close()
        enc.wait(timeout=90)
        return _mux_audio_from_trimmed(silent_mp4, trimmed_mp4, out_video)
