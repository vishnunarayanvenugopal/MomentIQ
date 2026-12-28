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

import contextlib
import hashlib
import json
import os
import re
import subprocess
import tempfile
import threading
import uuid
from pathlib import Path
from typing import Any, Callable, Optional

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
    "route_elevation_map_card",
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
    """Replace middle-dots and em/en-dashes unsupported by DIN Alternate Bold with crisp ASCII pipes/hyphens.

    The degree sign is PRESERVED (`10°C NIGHT`, `12°C MIST`); look-alikes (`º`, `˚`, `∘`) normalise to `°`.
    """
    return (
        text.replace("·", "|")
        .replace("–", "-")
        .replace("—", "-")
        .replace("º", "°")
        .replace("˚", "°")
        .replace("∘", "°")
    )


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
    color_grade_filter: str = "",
) -> None:
    """Trim + scale/crop the raw segment. `color_grade_filter` (`",lut3d=...,cas=..."`) grades the RAW video background
    FIRST so the crisp 2.5D titles / HUDs / map cards composited afterwards are never run through LUT, denoise or sharpen."""
    base_vf = f"scale={width}:{height}:force_original_aspect_ratio=increase:flags=lanczos,crop={width}:{height},fps={fps}"

    def _run(vf: str) -> None:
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
                vf,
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

    grade = (color_grade_filter or "").strip()
    if grade and not grade.startswith(","):
        grade = "," + grade
    if grade:
        try:
            _run(base_vf + grade)
            return
        except subprocess.CalledProcessError:
            pass  # a grade filter this FFmpeg build rejects must never kill the VFX clip: fall back to ungraded
    _run(base_vf)


CARD_SUPERSAMPLE = 1.08  # static title cards are rasterised ONCE at 1.08x; per-frame zoom is a sub-pixel affine warp


def _build_static_card(
    layers: list[Image.Image],
    *,
    shadow: bool = True,
    shadow_offset: tuple[int, int] = (5, 7),
    shadow_opacity: float = 0.42,
    shadow_blur: int = 21,
    shadow_rgb: tuple[int, int, int] = (12, 14, 20),
) -> np.ndarray:
    """Composite RGBA `layers` (same size, drawn bottom -> top) into a premultiplied float32 `(H, W, 4)` card.

    Channels are `B, G, R` premultiplied (`0..255 * alpha`) + `A` in `0..1`, ready for `_composite_card`.
    With `shadow=True` a `21x21` Gaussian-blurred dark drop-shadow halo (`0.42` opacity) is put behind the letters so
    they stay 100% legible against both bright sky and dark foliage.
    """
    base = layers[0]
    for lyr in layers[1:]:
        base = Image.alpha_composite(base, lyr)
    arr = np.asarray(base, dtype=np.float32)
    a = arr[:, :, 3] / 255.0
    rgb = arr[:, :, :3]  # RGB straight alpha
    out_rgb = rgb * a[..., None]
    out_a = a.copy()
    if shadow:
        dx, dy = shadow_offset
        shifted = np.roll(np.roll(a, dy, axis=0), dx, axis=1)
        k = shadow_blur | 1
        sa = cv2.GaussianBlur(shifted, (k, k), 0) * shadow_opacity
        keep = sa * (1.0 - a)
        out_rgb = out_rgb + keep[..., None] * np.asarray(shadow_rgb, dtype=np.float32)
        out_a = a + keep
    card = np.empty(a.shape + (4,), dtype=np.float32)
    card[:, :, 0] = out_rgb[:, :, 2]
    card[:, :, 1] = out_rgb[:, :, 1]
    card[:, :, 2] = out_rgb[:, :, 0]
    card[:, :, 3] = out_a
    return card


def _composite_card(
    frame_bgr: np.ndarray,
    card_pm: np.ndarray,
    card_anchor: tuple[float, float],
    out_anchor: tuple[float, float],
    scale: float,
    gain: float = 1.0,
    matte: Optional[np.ndarray] = None,
    additive: bool = False,
) -> np.ndarray:
    """Sub-pixel scale `card_pm` about `card_anchor`, landing the anchor at `out_anchor`, and blend onto `frame_bgr`.

    Uses `cv2.warpAffine(..., INTER_LINEAR)` with a float translation, so slow zooms / slides are silky at 30-60 Hz
    with zero integer pixel stair-stepping (the old per-frame `int(round(font_px * scale))` re-instantiation).
    `matte` (`H x W`, `0..1`) multiplies the card's visibility (foreground occlusion). Returns a new uint8 frame.
    """
    h, w = frame_bgr.shape[:2]
    ch, cw = card_pm.shape[:2]
    ox = out_anchor[0] - scale * card_anchor[0]
    oy = out_anchor[1] - scale * card_anchor[1]
    x0 = max(0, int(np.floor(ox)))
    y0 = max(0, int(np.floor(oy)))
    x1 = min(w, int(np.ceil(ox + scale * cw)) + 1)
    y1 = min(h, int(np.ceil(oy + scale * ch)) + 1)
    if x1 <= x0 or y1 <= y0 or gain <= 0.003:
        return frame_bgr
    m_aff = np.array([[scale, 0.0, ox - x0], [0.0, scale, oy - y0]], dtype=np.float32)
    warped = cv2.warpAffine(
        card_pm, m_aff, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0)
    )
    vis = gain if matte is None else gain * matte[y0:y1, x0:x1]
    vis = np.asarray(vis, dtype=np.float32)
    if vis.ndim == 2:
        vis = vis[..., None]
    roi = frame_bgr[y0:y1, x0:x1].astype(np.float32)
    if additive:
        blended = roi + warped[:, :, :3] * vis
    else:
        blended = warped[:, :, :3] * vis + roi * (1.0 - warped[:, :, 3:4] * vis)
    out = frame_bgr.copy()
    out[y0:y1, x0:x1] = np.clip(blended, 0.0, 255.0).astype(np.uint8)
    return out


def _smooth_person_mask(person_fg: np.ndarray, prev: Optional[np.ndarray]) -> np.ndarray:
    """Temporal `0.62 * prev + 0.38 * cur` + `7x7` Gaussian feathering: kills foreground-mask edge flicker."""
    cur = person_fg if prev is None else 0.62 * prev + 0.38 * person_fg
    return cv2.GaussianBlur(cur.astype(np.float32), (7, 7), 0)


def _compute_title_occlusion_matte(person_fg: np.ndarray, height: int) -> np.ndarray:
    """`1.0` = title fully visible. Only real foreground people/riders occlude it (NO luminance sky matte, which used
    to erase letters over dark trees), plus a gentle bottom-ground horizon fade below `y > 0.72 * height`."""
    y = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
    ground = 1.0 - np.clip((y - 0.72) / 0.26, 0.0, 1.0)
    return (1.0 - np.clip(person_fg * 1.25, 0.0, 1.0)) * ground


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


def _text_layer(
    size: tuple[int, int],
    xy: tuple[float, float],
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    fill: tuple[int, int, int, int],
    bbox_y0: int = 0,
) -> Image.Image:
    lyr = Image.new("RGBA", size, (0, 0, 0, 0))
    ImageDraw.Draw(lyr).text((xy[0], xy[1] - bbox_y0), text, font=font, fill=fill)
    return lyr


def _measure(text: str, font: ImageFont.FreeTypeFont | ImageFont.ImageFont) -> tuple[int, int, int]:
    """`(width, height, bbox_top_offset)` of `text` in `font`."""
    bb = ImageDraw.Draw(Image.new("L", (4, 4))).textbbox((0, 0), text, font=font)
    return bb[2] - bb[0], bb[3] - bb[1], bb[1]


def _fit_title_font(text: str, font_px: int, max_w: float, *, condensed: bool = False) -> tuple[Any, int]:
    """Shrink `font_px` (4% steps) until `text` fits `max_w` pixels; returns `(font, font_px)`."""
    px = max(14, font_px)
    font = _load_bold_title_font(px, condensed=condensed)
    for _ in range(24):
        tw, _, _ = _measure(text, font)
        if tw <= max_w or px <= 20:
            break
        px = max(20, int(px * 0.96))
        font = _load_bold_title_font(px, condensed=condensed)
    return font, px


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
    color_grade_filter: str = "",
) -> Path:
    """VFX #1: Giant 2.5D cinema title (`WAYANAD`) occluded ONLY by real foreground people/riders.

    v0.8.3: the luminance sky matte (which erased letters over dark trees/ridges) is gone. The title is rasterised ONCE at
    `1.08x` with a `21x21` blurred dark drop-shadow halo (`0.42`) for legibility over both bright sky and dark foliage,
    then zoomed per frame with a sub-pixel `cv2.warpAffine` (no integer font stair-stepping).
    """
    is_vertical = height > width
    base_font_px = int(round(width * (0.145 if is_vertical else 0.112)))
    sup = CARD_SUPERSAMPLE
    tx_out = max(48, int(width * 0.065))
    max_zoom = 1.052
    max_w = (0.92 * width if is_vertical else (width - tx_out - 0.04 * width)) * sup / max_zoom
    font, _ = _fit_title_font(title_text, int(round(base_font_px * sup)), max_w)

    tw, th, tb_y = _measure(title_text, font)
    pad = 56
    sub_gap = int(round(height * 0.042 * sup)) if subtitle_text else 0
    layers_w = max(tw, 0) + 2 * pad
    sub_layer = None
    if subtitle_text:
        sub_font = _load_clean_ui_font(int(round(height * 0.026 * sup)))
        spaced_sub = "  ".join(_sanitize_vfx_text(subtitle_text).upper())
        sw, sh, sb_y = _measure(spaced_sub, sub_font)
        layers_w = max(layers_w, sw + 2 * pad + 8)
    layers_h = sub_gap + th + 2 * pad
    csize = (layers_w, layers_h)
    card_layers: list[Image.Image] = []
    if subtitle_text:
        card_layers.append(_text_layer(csize, (pad + 4, pad), spaced_sub, sub_font, (255, 214, 78, 235), sb_y))
    card_layers.append(
        _text_layer(csize, (pad, pad + sub_gap), title_text, font, (255, 248, 236, 248), tb_y)
    )
    base_layer = Image.new("RGBA", csize, (0, 0, 0, 0))
    card = _build_static_card([base_layer, *card_layers], shadow=True, shadow_offset=(5, 7), shadow_opacity=0.42, shadow_blur=21)
    ty_center = int(height * (0.33 if is_vertical else 0.37))
    if is_vertical:
        card_anchor = (pad + tw / 2.0, pad + sub_gap + th / 2.0)
        out_anchor = (width / 2.0, float(ty_center))
    else:
        card_anchor = (float(pad), pad + sub_gap + th / 2.0)
        out_anchor = (float(tx_out), float(ty_center))

    with tempfile.TemporaryDirectory(prefix="vidx_depth_vfx_") as tmpdir:
        tmp = Path(tmpdir)
        trimmed_mp4 = tmp / "trimmed.mp4"
        silent_mp4 = tmp / "silent.mp4"
        _trim_source_segment(source_video, trimmed_mp4, in_sec, duration_sec, width, height, fps, color_grade_filter)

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
            prev_fg = _smooth_person_mask(extract_neural_person_mask(frame), prev_fg)
            matte = _compute_title_occlusion_matte(prev_fg, height)

            scale_mult = 1.0 + (max_zoom - 1.0) * prog
            fade_a = min(1.0, f_idx / max(1.0, fps * 0.42)) * min(1.0, (total_frames - 1 - f_idx) / max(1.0, fps * 0.50))
            comp = _composite_card(frame, card, card_anchor, out_anchor, scale_mult / sup, gain=fade_a, matte=matte)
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
    color_grade_filter: str = "",
) -> Path:
    """VFX #2: Two-tier 2.5D depth-occluded split cinema headline + animated numeric telemetry counter.

    Cards are rasterised at `1.08x` and zoomed/slid with sub-pixel `cv2.warpAffine` (no integer jitter). The rolling
    counter re-renders a card only while the digits change (cached by text); layout is fixed to the FINAL headline width.
    """
    is_vertical = height > width
    sup = CARD_SUPERSAMPLE
    hero_px = int(round(width * (0.125 if is_vertical else 0.088)))
    eye_px = int(round(width * (0.036 if is_vertical else 0.022)))
    final_head = _sanitize_vfx_text(headline).upper()
    clean_eye = _sanitize_vfx_text(eyebrow).upper()
    max_zoom = 1.03
    h_font, _ = _fit_title_font(
        final_head, int(round(hero_px * sup)), 0.88 * width * sup / max_zoom, condensed=True
    )
    e_font = _load_clean_ui_font(int(round(eye_px * sup)))

    hw, hh, hb_y = _measure(final_head, h_font)
    ew, eh, eb_y = _measure(clean_eye, e_font)
    pill_w, pill_h = ew + int(28 * sup), eh + int(14 * sup)
    pad = 56
    max_w = max(hw, pill_w)
    head_top = pad + pill_h + int(round(22 * sup))
    csize = (max_w + 2 * pad, head_top + hh + pad)

    pill_layer = Image.new("RGBA", csize, (0, 0, 0, 0))
    ImageDraw.Draw(pill_layer).rounded_rectangle(
        [pad, pad, pad + pill_w, pad + pill_h], radius=8, fill=(18, 20, 26, 220), outline=(255, 212, 68, 220), width=2
    )
    eye_layer = _text_layer(csize, (pad + int(14 * sup), pad + int(6 * sup)), clean_eye, e_font, (255, 218, 82, 248), eb_y)

    card_cache: dict[str, np.ndarray] = {}

    def _card_for(live_head: str) -> np.ndarray:
        if live_head not in card_cache:
            head_layer = _text_layer(csize, (pad, head_top), live_head, h_font, (255, 249, 242, 248), hb_y)
            card_cache[live_head] = _build_static_card(
                [Image.new("RGBA", csize, (0, 0, 0, 0)), pill_layer, eye_layer, head_layer],
                shadow=True,
                shadow_offset=(4, 6),
                shadow_opacity=0.42,
                shadow_blur=21,
            )
        return card_cache[live_head]

    y0_out = height * (0.22 if is_vertical else 0.23)
    if is_vertical:
        card_anchor = (pad + max_w / 2.0, float(pad))
        out_x = width / 2.0
    else:
        card_anchor = (float(pad), float(pad))
        out_x = width * 0.07

    with tempfile.TemporaryDirectory(prefix="vidx_split_vfx_") as tmpdir:
        tmp = Path(tmpdir)
        trimmed_mp4 = tmp / "trimmed.mp4"
        silent_mp4 = tmp / "silent.mp4"
        _trim_source_segment(source_video, trimmed_mp4, in_sec, duration_sec, width, height, fps, color_grade_filter)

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
            # Foreground person/rider mask occludes the giant callout (temporal 0.62/0.38 + 7x7 feather)
            prev_fg = _smooth_person_mask(extract_neural_person_mask(frame), prev_fg)
            bg_allow = 1.0 - np.clip(prev_fg * 1.18, 0.0, 1.0)

            fade_a = min(1.0, f_idx / max(1.0, fps * 0.35)) * min(1.0, (total_frames - 1 - f_idx) / max(1.0, fps * 0.45))
            slide_y = (1.0 - min(1.0, f_idx / max(1.0, fps * 0.40))) * 22.0  # float: sub-pixel slide
            scale_mult = 0.985 + (max_zoom - 0.985) * prog

            live_head = _format_rolling_headline(final_head, prog)
            comp = _composite_card(
                frame,
                _card_for(live_head),
                card_anchor,
                (out_x, y0_out + slide_y),
                scale_mult / sup,
                gain=fade_a,
                matte=bg_allow,
            )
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
    color_grade_filter: str = "",
) -> Path:
    """VFX #3: Optical-Flow (`calcOpticalFlowPyrLK`) motion-tracked gold leader line & frosted-glass HUD callout."""
    is_vertical = height > width
    lbl_font = _load_clean_ui_font(int(round(width * (0.036 if is_vertical else 0.020))))
    sub_font = _load_clean_ui_font(int(round(width * (0.026 if is_vertical else 0.0145))))

    with tempfile.TemporaryDirectory(prefix="vidx_pin_vfx_") as tmpdir:
        tmp = Path(tmpdir)
        trimmed_mp4 = tmp / "trimmed.mp4"
        silent_mp4 = tmp / "silent.mp4"
        _trim_source_segment(source_video, trimmed_mp4, in_sec, duration_sec, width, height, fps, color_grade_filter)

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
    color_grade_filter: str = "",
) -> Path:
    """VFX #4: Luxury wide-tracked night/sunrise title occluded behind foreground people & bright campfire flames.

    Title + eyebrow + warm halo are rasterised ONCE at `1.08x`; the slow zoom is a sub-pixel `cv2.warpAffine`.
    """
    is_vertical = height > width
    sup = CARD_SUPERSAMPLE
    base_px = int(round(width * (0.095 if is_vertical else 0.068)))
    eye_px = int(round(width * (0.030 if is_vertical else 0.018)))
    max_zoom = 1.04

    spaced_title = " ".join(title_text.upper())
    t_font, _ = _fit_title_font(spaced_title, int(round(base_px * sup)), 0.90 * width * sup / max_zoom, condensed=True)
    tw, th, tb_y = _measure(spaced_title, t_font)
    pad = 64
    eye_gap = int(round(height * 0.048 * sup)) if eyebrow_text else 0
    layers_w = tw + 2 * pad
    eye_layer_spec = None
    if eyebrow_text:
        e_font = _load_clean_ui_font(int(round(eye_px * sup)))
        spaced_eye = "  ".join(_sanitize_vfx_text(eyebrow_text).upper())
        ew, eh, eb_y = _measure(spaced_eye, e_font)
        layers_w = max(layers_w, ew + 2 * pad)
        eye_layer_spec = (spaced_eye, e_font, ew, eb_y)
    csize = (layers_w, eye_gap + th + 2 * pad)
    blank = Image.new("RGBA", csize, (0, 0, 0, 0))
    tx_c = (layers_w - tw) // 2
    layers = [blank]
    if eye_layer_spec is not None:
        spaced_eye, e_font, ew, eb_y = eye_layer_spec
        layers.append(_text_layer(csize, ((layers_w - ew) // 2, pad), spaced_eye, e_font, (255, 214, 88, 228), eb_y))
    # Warm golden halo + crisp ivory cinema letters
    layers.append(_text_layer(csize, (tx_c, pad + eye_gap + 3), spaced_title, t_font, (255, 165, 52, 90), tb_y))
    layers.append(_text_layer(csize, (tx_c, pad + eye_gap), spaced_title, t_font, (255, 248, 236, 238), tb_y))
    card = _build_static_card(layers, shadow=False)
    glow_card = cv2.GaussianBlur(card, (25, 25), 0)
    card_anchor = (layers_w / 2.0, pad + eye_gap + th / 2.0)
    out_anchor = (width / 2.0, height * (0.25 if is_vertical else 0.24))

    with tempfile.TemporaryDirectory(prefix="vidx_star_vfx_") as tmpdir:
        tmp = Path(tmpdir)
        trimmed_mp4 = tmp / "trimmed.mp4"
        silent_mp4 = tmp / "silent.mp4"
        _trim_source_segment(source_video, trimmed_mp4, in_sec, duration_sec, width, height, fps, color_grade_filter)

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
            prev_fg = _smooth_person_mask(fg_mask, prev_fg)
            bg_allow = 1.0 - np.clip(prev_fg * 1.15, 0.0, 1.0)

            fade_a = min(1.0, f_idx / max(1.0, fps * 0.55)) * min(1.0, (total_frames - 1 - f_idx) / max(1.0, fps * 0.60))
            k = (1.0 + (max_zoom - 1.0) * prog) / sup
            lit = _composite_card(frame, glow_card, card_anchor, out_anchor, k, gain=0.35 * fade_a, matte=bg_allow, additive=True)
            comp = _composite_card(lit, card, card_anchor, out_anchor, k, gain=fade_a, matte=bg_allow)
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
    color_grade_filter: str = "",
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
        _trim_source_segment(source_video, trimmed_mp4, in_sec, duration_sec, width, height, fps, color_grade_filter)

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


_VFX_LOCKS: dict[str, threading.Lock] = {}
_VFX_LOCKS_GUARD = threading.Lock()


def _vfx_cache_lock(path: Path) -> threading.Lock:
    """One lock per cache file, so two threads never render the same VFX digest at once."""
    key = str(path)
    with _VFX_LOCKS_GUARD:
        lock = _VFX_LOCKS.get(key)
        if lock is None:
            lock = _VFX_LOCKS[key] = threading.Lock()
        return lock


def _render_vfx_atomically(final_mp4: Path, render: Callable[[Path], Optional[Path]]) -> Optional[Path]:
    """Render into a hidden temp file in the same directory, then `os.replace` it onto `final_mp4` (atomic on POSIX/NTFS)."""
    tmp = final_mp4.with_name(f".{final_mp4.stem}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp.mp4")
    try:
        rendered = render(tmp)
    except BaseException:
        _unlink_quiet(tmp)
        raise
    if rendered is None or not Path(rendered).exists():
        _unlink_quiet(tmp)
        return None
    os.replace(Path(rendered), final_mp4)
    _unlink_quiet(tmp)
    return final_mp4


def _unlink_quiet(path: Path) -> None:
    with contextlib.suppress(OSError):
        path.unlink()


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
    color_grade_filter: str = "",
) -> Optional[Path]:
    """Declaratively render and cache any of the Cinema 2.5D VFX modes into `cache_dir`.

    `color_grade_filter` (`",lut3d=...,cas=..."`) is applied to the RAW background while the segment is trimmed, BEFORE
    titles / HUDs / map cards are composited (Grade-Before-VFX), and is part of the SHA1 cache key.
    """
    if visual_effect not in DECLARATIVE_VFX_MODES:
        return None
    src = Path(source_path)
    if not src.exists():
        return None

    dur = round(max(0.5, out_sec - in_sec), 3)
    sig_dict: dict[str, Any] = {
        "src": str(src.resolve()),
        "mtime": round(src.stat().st_mtime, 1),
        "in": round(in_sec, 3),
        "dur": dur,
        "vfx": visual_effect,
        "params": vfx_params,
        "w": width,
        "h": height,
        "fps": fps,
    }
    if color_grade_filter:
        sig_dict["grade"] = color_grade_filter
    sig_payload = json.dumps(sig_dict, sort_keys=True)
    digest = hashlib.sha1(sig_payload.encode("utf-8")).hexdigest()[:12]
    cache_dir.mkdir(parents=True, exist_ok=True)
    final_mp4 = cache_dir / f"vfx_{visual_effect}_{width}x{height}_{digest}.mp4"
    # v1.0: concurrent chunk workers may ask for the same digest. The per-key lock makes the second caller wait and then
    # hit the cache; the temp-file + os.replace write means no reader ever sees a partly written clip.
    with _vfx_cache_lock(final_mp4):
        if final_mp4.exists() and final_mp4.stat().st_size > 10_000:
            return final_mp4
        return _render_vfx_atomically(
            final_mp4,
            lambda tmp: _dispatch_vfx_render(visual_effect, src, tmp, in_sec, dur, vfx_params, width, height, fps,
                                             color_grade_filter),
        )


def _dispatch_vfx_render(
    visual_effect: str,
    src: Path,
    out_mp4: Path,
    in_sec: float,
    dur: float,
    vfx_params: dict[str, Any],
    width: int,
    height: int,
    fps: float,
    color_grade_filter: str,
) -> Optional[Path]:
    """Render one declarative VFX mode into `out_mp4` (always called with a temp path by `ensure_rendered_vfx_clip`)."""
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
            color_grade_filter=color_grade_filter,
        )
    if visual_effect == "depth_kinetic_split_callout":
        return render_depth_kinetic_split_callout_clip(
            src,
            out_mp4,
            in_sec=in_sec,
            duration_sec=dur,
            headline=str(vfx_params.get("headline", "RS. 500")),
            eyebrow=str(vfx_params.get("eyebrow") or vfx_params.get("metric") or "CLIFFTOP LIFELINE"),
            width=width,
            height=height,
            fps=fps,
            color_grade_filter=color_grade_filter,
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
            color_grade_filter=color_grade_filter,
        )
    if visual_effect == "starlight_bokeh_parallax_title":
        return render_starlight_bokeh_parallax_title_clip(
            src,
            out_mp4,
            in_sec=in_sec,
            duration_sec=dur,
            title_text=str(vfx_params.get("title", "SEA OF STARS")),
            eyebrow_text=str(vfx_params.get("eyebrow") or vfx_params.get("metric") or "WAYANAD VALLEY"),
            width=width,
            height=height,
            fps=fps,
            color_grade_filter=color_grade_filter,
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
            color_grade_filter=color_grade_filter,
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
            color_grade_filter=color_grade_filter,
        )
    if visual_effect == "route_elevation_map_card":
        return render_route_elevation_map_card_clip(
            src,
            out_mp4,
            in_sec=in_sec,
            duration_sec=dur,
            chapter_title=str(vfx_params.get("chapter", "CHAPTER 1 | INTO THE WESTERN GHATS")),
            route_subtitle=str(vfx_params.get("subtitle", "BENGALURU -> BANDIPUR -> WAYANAD CLIFF")),
            waypoints=vfx_params.get("waypoints") or [
                {"name": "BENGALURU", "elev_m": 920, "km": 0, "xy": [0.78, 0.24]},
                {"name": "MYSORE", "elev_m": 763, "km": 145, "xy": [0.54, 0.44]},
                {"name": "BANDIPUR", "elev_m": 950, "km": 225, "xy": [0.43, 0.62]},
                {"name": "WAYANAD CLIFF", "elev_m": 1200, "km": 285, "xy": [0.25, 0.72]},
            ],
            active_leg_end_idx=int(vfx_params.get("active_end_idx", 3)),
            stat_note=str(vfx_params.get("stat_note", "ZERO (1 AXE)")),
            width=width,
            height=height,
            fps=fps,
            color_grade_filter=color_grade_filter,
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
    color_grade_filter: str = "",
) -> Path:
    """VFX #6: Frosted-glass Expedition Location Dossier HUD Card (Elevation, Dec Weather, Historic Event, Specialty)."""
    is_vertical = height > width
    t_font = _load_bold_title_font(int(round(height * (0.028 if is_vertical else 0.036))), condensed=True)
    # Mobile-legible HUD type: ~26-28 px at 1080p landscape (was 19-21 px)
    w_font = _load_clean_ui_font(int(round(height * (0.0185 if is_vertical else 0.025))))
    b_font = _load_clean_ui_font(int(round(height * (0.0175 if is_vertical else 0.0235))))

    p_clean = _sanitize_vfx_text(place_title).upper()
    w_clean = _sanitize_vfx_text(elevation_weather).upper()
    h_clean = _sanitize_vfx_text(history_line)
    s_clean = _sanitize_vfx_text(specialty_line)

    with tempfile.TemporaryDirectory(prefix="vidx_dossier_vfx_") as tmpdir:
        tmp = Path(tmpdir)
        trimmed_mp4 = tmp / "trimmed.mp4"
        silent_mp4 = tmp / "silent.mp4"
        _trim_source_segment(source_video, trimmed_mp4, in_sec, duration_sec, width, height, fps, color_grade_filter)

        cap = cv2.VideoCapture(str(trimmed_mp4))
        total_frames = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or int(duration_sec * fps)))
        enc = _open_bgr_video_pipe(silent_mp4, width, height, fps)

        card_w = int(width * (0.88 if is_vertical else 0.48))
        card_h = int(height * (0.17 if is_vertical else 0.235))
        base_x = int(width * (0.06 if is_vertical else 0.045))
        base_y = int(height * (0.11 if is_vertical else 0.10))

        def _fit_line(txt: str, font: Any) -> str:
            """Ellipsise a HUD line that would overflow the card (bigger mobile type must never clip)."""
            max_px = card_w - 44
            mdraw = ImageDraw.Draw(Image.new("L", (4, 4)))
            out = txt
            while len(out) > 6 and mdraw.textlength(out, font=font) > max_px:
                out = out[:-4].rstrip(". ") + "..."
            return out

        w_fit = _fit_line(w_clean, w_font)
        p_fit = _fit_line(p_clean, t_font)
        h_fit = _fit_line(f"HISTORY: {h_clean}", b_font)
        s_fit = _fit_line(f"SPECIALTY: {s_clean}", b_font) if s_clean else ""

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
                fill=(10, 14, 20, int(192 * alpha)),
                outline=(255, 215, 110, int(150 * alpha)),
                width=2,
            )
            draw.rounded_rectangle(
                [cx, cy + 10, cx + 6, cy + card_h - 10],
                radius=3,
                fill=(255, 204, 72, int(245 * alpha)),
            )

            pad_x = cx + 22
            draw.text((pad_x, cy + int(card_h * 0.08)), w_fit, font=w_font, fill=(255, 208, 84, int(245 * alpha)))
            draw.text((pad_x, cy + int(card_h * 0.25)), p_fit, font=t_font, fill=(255, 250, 242, int(250 * alpha)))
            draw.text((pad_x, cy + int(card_h * 0.56)), h_fit, font=b_font, fill=(220, 232, 245, int(238 * alpha)))
            if s_fit:
                draw.text((pad_x, cy + int(card_h * 0.77)), s_fit, font=b_font, fill=(178, 232, 198, int(238 * alpha)))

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


def render_route_elevation_map_card_clip(
    source_video: Path,
    out_video: Path,
    *,
    in_sec: float,
    duration_sec: float,
    chapter_title: str,
    route_subtitle: str,
    waypoints: list[dict[str, Any]],
    active_leg_end_idx: int = 3,
    stat_note: str = "ZERO (1 AXE)",
    width: int = 1920,
    height: int = 1080,
    fps: float = 30.0,
    color_grade_filter: str = "",
) -> Path:
    """VFX #7: Animated Dark-Topographic Expedition Route & Live Elevation Profile Overlay Card."""
    ch_clean = _sanitize_vfx_text(chapter_title).upper()
    sub_clean = _sanitize_vfx_text(route_subtitle).upper()
    note_clean = _sanitize_vfx_text(stat_note).upper()
    h_font = _load_bold_title_font(int(round(height * 0.040)), condensed=True)
    s_font = _load_clean_ui_font(int(round(height * 0.021)))
    lbl_font = _load_clean_ui_font(int(round(height * 0.022)))
    stat_font = _load_bold_title_font(int(round(height * 0.033)), condensed=True)

    topo_bg = np.zeros((height, width, 3), dtype=np.uint8)
    topo_bg[:, :] = (18, 15, 11)
    yy, xx = np.meshgrid(np.linspace(-1.0, 1.0, height), np.linspace(-1.0, 1.0, width), indexing="ij")
    terrain_field = (
        np.exp(-((xx - 0.35) ** 2 + (yy + 0.25) ** 2) / 0.35) * 0.8
        + np.exp(-((xx + 0.32) ** 2 + (yy - 0.32) ** 2) / 0.22) * 1.15
        + np.exp(-((xx + 0.05) ** 2 + (yy - 0.12) ** 2) / 0.18) * 0.9
    )
    contours = (np.abs(np.sin(terrain_field * 24.0)) < 0.085).astype(np.uint8)
    topo_bg[contours == 1] = (46, 40, 28)
    for gx in range(120, width, 160):
        cv2.line(topo_bg, (gx, 0), (gx, height), (28, 25, 19), 1)
    for gy in range(90, height, 135):
        cv2.line(topo_bg, (0, gy), (width, gy), (28, 25, 19), 1)

    pts_norm = [wp.get("xy", [0.2 + 0.2 * i, 0.3 + 0.15 * i]) for i, wp in enumerate(waypoints)]
    elevs = [float(wp.get("elev_m", 900)) for wp in waypoints]
    kms = [float(wp.get("km", i * 80)) for i, wp in enumerate(waypoints)]
    names = [_sanitize_vfx_text(str(wp.get("name", f"WP{i}"))).upper() for i, wp in enumerate(waypoints)]

    end_idx = max(1, min(len(waypoints) - 1, active_leg_end_idx))
    dense_xy: list[tuple[float, float]] = []
    dense_elev: list[float] = []
    dense_km: list[float] = []
    steps_per_seg = 60
    for seg_i in range(end_idx):
        p0, p1 = pts_norm[seg_i], pts_norm[seg_i + 1]
        e0, e1 = elevs[seg_i], elevs[seg_i + 1]
        k0, k1 = kms[seg_i], kms[seg_i + 1]
        for s in range(steps_per_seg + (1 if seg_i == end_idx - 1 else 0)):
            u = s / float(steps_per_seg)
            arc = 0.035 * np.sin(np.pi * u) * (1.0 if seg_i % 2 == 0 else -1.0)
            dense_xy.append((p0[0] + (p1[0] - p0[0]) * u + arc, p0[1] + (p1[1] - p0[1]) * u - arc * 0.6))
            dense_elev.append(e0 + (e1 - e0) * (0.5 - 0.5 * np.cos(np.pi * u)))
            dense_km.append(k0 + (k1 - k0) * u)

    with tempfile.TemporaryDirectory(prefix="vidx_topomap_vfx_") as tmpdir:
        tmp = Path(tmpdir)
        trimmed_mp4 = tmp / "trimmed.mp4"
        silent_mp4 = tmp / "silent.mp4"
        _trim_source_segment(source_video, trimmed_mp4, in_sec, duration_sec, width, height, fps, color_grade_filter)

        cap = cv2.VideoCapture(str(trimmed_mp4))
        total_frames = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or int(duration_sec * fps)))
        enc = _open_bgr_video_pipe(silent_mp4, width, height, fps)

        # Layout budget: map 16%..57%, elevation profile 60%..74.5%, stat cards inside 17%..74%.
        # The bottom 77%..98% is a 100% clean dark topographic safe-zone for lower-third captions.
        map_x0, map_y0 = int(width * 0.06), int(height * 0.16)
        map_w, map_h = int(width * 0.56), int(height * 0.41)
        prof_x0, prof_y0 = int(width * 0.06), int(height * 0.60)
        prof_w, prof_h = int(width * 0.88), int(height * 0.145)
        y_ramp = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
        safe_zone_dim = (1.0 - 0.38 * np.clip((y_ramp - 0.755) / 0.07, 0.0, 1.0))[..., None]

        f_idx = 0
        while True:
            ok, bg_frame = cap.read()
            if not ok or bg_frame is None:
                break
            blurred_bg = cv2.GaussianBlur(bg_frame, (31, 31), 0).astype(np.float32) * 0.28
            canvas_bgr = np.clip((blurred_bg + topo_bg.astype(np.float32) * 0.78) * safe_zone_dim, 0, 255).astype(np.uint8)

            prog = min(1.0, max(0.0, (f_idx - fps * 0.18) / max(1.0, total_frames - fps * 0.65)))
            ease = 1.0 - (1.0 - prog) ** 2.4
            cur_n = max(2, int(round(ease * len(dense_xy))))
            cur_elev = int(round(dense_elev[min(cur_n - 1, len(dense_elev) - 1)]))
            cur_km = int(round(dense_km[min(cur_n - 1, len(dense_km) - 1)]))

            ov = Image.new("RGBA", (width, height), (0, 0, 0, 0))
            draw = ImageDraw.Draw(ov)

            draw.text((int(width * 0.06), int(height * 0.055)), sub_clean, font=s_font, fill=(255, 206, 84, 240))
            draw.text((int(width * 0.06), int(height * 0.090)), ch_clean, font=h_font, fill=(248, 250, 252, 252))

            rx = int(width * 0.66)
            for c_i, (st_lbl, st_val) in enumerate(
                [
                    ("LIVE ALTITUDE", f"{cur_elev:,} M"),
                    ("DISTANCE RIDDEN", f"{cur_km} KM"),
                    ("BOOKINGS / PLAN", note_clean),
                ]
            ):
                ry = int(height * (0.17 + c_i * 0.145))
                draw.rounded_rectangle(
                    [rx, ry, int(width * 0.94), ry + int(height * 0.125)],
                    radius=12,
                    fill=(15, 21, 32, 178),
                    outline=(255, 206, 84, 110 if c_i == 0 else 65),
                    width=2 if c_i == 0 else 1,
                )
                draw.text((rx + 24, ry + int(height * 0.012)), st_lbl, font=lbl_font, fill=(160, 178, 200, 230))
                draw.text((rx + 24, ry + int(height * 0.050)), st_val, font=stat_font, fill=(255, 214, 96, 250) if c_i == 0 else (245, 248, 252, 248))

            px_all = [(int(map_x0 + wp_xy[0] * map_w), int(map_y0 + wp_xy[1] * map_h)) for wp_xy in pts_norm]
            for seg_i in range(len(px_all) - 1):
                draw.line([px_all[seg_i], px_all[seg_i + 1]], fill=(120, 136, 158, 95), width=3)

            trace_px = [(int(map_x0 + x * map_w), int(map_y0 + y * map_h)) for x, y in dense_xy[:cur_n]]
            if len(trace_px) >= 2:
                draw.line(trace_px, fill=(255, 184, 48, 85), width=11)
                draw.line(trace_px, fill=(255, 216, 92, 250), width=4)

            for w_i, (wx, wy) in enumerate(px_all):
                reached = w_i <= end_idx and (ease >= (w_i / float(max(1, end_idx))) - 0.05)
                col = (255, 212, 84, 255) if reached else (148, 163, 184, 170)
                r_pin = 8 if reached else 5
                if reached:
                    draw.ellipse([wx - 15, wy - 15, wx + 15, wy + 15], fill=(255, 200, 64, 58))
                draw.ellipse([wx - r_pin, wy - r_pin, wx + r_pin, wy + r_pin], fill=col)
                lbl_txt = f"{names[w_i]} ({int(elevs[w_i])}M)"
                off_y = -28 if w_i % 2 == 0 else 14
                draw.text((wx - 36, wy + off_y), lbl_txt, font=lbl_font, fill=(248, 250, 252, 245 if reached else 155))

            hx, hy = trace_px[-1]
            pulse = 12 + int(5 * np.sin(f_idx * 0.35))
            draw.ellipse([hx - pulse, hy - pulse, hx + pulse, hy + pulse], fill=(56, 189, 248, 90))
            draw.ellipse([hx - 6, hy - 6, hx + 6, hy + 6], fill=(255, 255, 255, 255))

            draw.rounded_rectangle(
                [prof_x0, prof_y0, prof_x0 + prof_w, prof_y0 + prof_h],
                radius=10,
                fill=(12, 17, 26, 185),
                outline=(71, 85, 105, 120),
                width=1,
            )
            draw.text((prof_x0 + 18, prof_y0 + 10), "ELEVATION PROFILE (METERS ASL)", font=lbl_font, fill=(160, 178, 200, 215))
            e_min, e_max = min(elevs) - 140.0, max(elevs) + 180.0
            prof_pts = []
            for d_i in range(cur_n):
                u_x = d_i / float(max(1, len(dense_elev) - 1))
                px = int(prof_x0 + 24 + u_x * (prof_w - 48))
                u_y = (dense_elev[d_i] - e_min) / max(50.0, e_max - e_min)
                py = int(prof_y0 + prof_h - 18 - u_y * (prof_h - 54))
                prof_pts.append((px, py))
            if len(prof_pts) >= 2:
                poly = [(prof_pts[0][0], prof_y0 + prof_h - 16)] + prof_pts + [(prof_pts[-1][0], prof_y0 + prof_h - 16)]
                draw.polygon(poly, fill=(255, 196, 68, 52))
                draw.line(prof_pts, fill=(255, 214, 92, 245), width=3)

            rgba = np.array(ov, dtype=np.float32)
            a_ch = rgba[:, :, 3:4] / 255.0
            out_f = (rgba[:, :, 2::-1] * a_ch + canvas_bgr.astype(np.float32) * (1.0 - a_ch)).astype(np.uint8)
            if enc.stdin is not None:
                enc.stdin.write(out_f.tobytes())
            f_idx += 1

        cap.release()
        if enc.stdin is not None:
            enc.stdin.close()
        enc.wait(timeout=90)
        return _mux_audio_from_trimmed(silent_mp4, trimmed_mp4, out_video)
