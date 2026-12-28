"""Module 06 (v2): Generic Declarative Video Edit Engine
(FFmpeg + VideoToolbox + Motivated xfade Transitions + Burned-In Pill Captions + OpenTimelineIO .otio).
"""

from __future__ import annotations

import json
import math
import os
import shlex
import shutil
import subprocess
import tempfile
import textwrap
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Optional

from PIL import Image, ImageDraw, ImageFont

from vidx.core.cost_ledger import log_cost
from vidx.core.hardware_profile import HardwareProfile
from vidx.core.schemas import CaptionCue, EditPlan, RenderOutput
from vidx.m06_render.color import NIGHT_PRESETS, build_clip_color_grade_filter, probe_clip_color_metrics
from vidx.m06_render.vfx import DECLARATIVE_VFX_MODES, ensure_rendered_vfx_clip
from vidx.m01_ingest.ingest import probe_media

# v0.9.2 4K YouTube master: `VIDX_VIDEO_CODEC=hevc` + `VIDX_VIDEO_BITRATE=40M` select HEVC (VideoToolbox, hvc1 tag, explicit bt709).
# Unset, the bitrate and encoder attempts are exactly the v0.9.x defaults (h264_videotoolbox, then libx264).
_BT709_TAGS = ["-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", "-color_range", "tv"]


def video_bitrate_for(w: int, h: int) -> str:
    env = os.environ.get("VIDX_VIDEO_BITRATE", "").strip()
    return env or ("12500k" if max(w, h) >= 1920 else "6500k")


def video_encoder_attempts(v_bitrate: str) -> list[list[str]]:
    """Encoder argument sets tried in order until one succeeds."""
    if os.environ.get("VIDX_VIDEO_CODEC", "h264").strip().lower() == "hevc":
        return [
            ["-c:v", "hevc_videotoolbox", "-profile:v", "main", "-b:v", v_bitrate, "-maxrate", "55M", "-bufsize", "80M",
             "-tag:v", "hvc1", "-pix_fmt", "yuv420p", *_BT709_TAGS],
            ["-c:v", "h264_videotoolbox", "-profile:v", "high", "-b:v", "50M", "-pix_fmt", "yuv420p", *_BT709_TAGS],
            ["-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-pix_fmt", "yuv420p", *_BT709_TAGS],
        ]
    return [
        ["-c:v", "h264_videotoolbox", "-b:v", v_bitrate, "-pix_fmt", "yuv420p"],
        ["-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-pix_fmt", "yuv420p"],
    ]


XFADE_MAP = {
    "xfade_fade": "fade",
    "xfade_smoothleft": "smoothleft",
    "xfade_smoothright": "smoothright",
    "xfade_wipeleft": "wipeleft",
    "xfade_circleopen": "circleopen",
}

MACOS_HEAVY_FONTS = [
    "/System/Library/Fonts/Supplemental/Arial Black.ttf",
    "/System/Library/Fonts/Supplemental/Impact.ttf",
    "/System/Library/Fonts/Supplemental/DIN Condensed Bold.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/System/Library/Fonts/HelveticaNeue.ttc",
]

MACOS_BADGE_FONTS = [
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/System/Library/Fonts/HelveticaNeue.ttc",
    "/System/Library/Fonts/Supplemental/DIN Alternate Bold.ttf",
]


def _load_font(size: int, *, badge: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = MACOS_BADGE_FONTS if badge else MACOS_HEAVY_FONTS
    for fp in candidates:
        if Path(fp).exists():
            try:
                return ImageFont.truetype(fp, size=size)
            except Exception:  # noqa: BLE001
                continue
    return ImageFont.load_default()


def _clean_token(tok: str) -> str:
    return tok.lower().strip(".,!?\"'“”‘’—-:;()[]")


def render_caption_overlay_png(cue: CaptionCue, width: int, height: int, out_png: Path) -> Path:
    """Render creator-grade kinetic karaoke captions & title badges via Pillow RGBA PNG (zero libass needed)."""
    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    is_vertical = height > width
    is_hook = cue.style in {"hook_title", "chapter_stamp"}

    if is_hook:
        font_size = int(width * 0.048) if is_vertical else int(height * 0.050)
        font = _load_font(max(22, font_size), badge=True)
        label = cue.text.replace("₹", "RS. ").strip().upper()
        max_chars = 26 if is_vertical else 38
        wrapped = "\n".join(textwrap.wrap(label, width=max_chars))

        bbox = draw.multiline_textbbox((0, 0), wrapped, font=font, align="center", spacing=6)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        pad_x, pad_y = 26, 13
        center_y = int(height * (0.15 if is_vertical else 0.13))
        x0 = (width - tw) // 2 - pad_x
        y0 = center_y - th // 2 - pad_y
        x1, y1 = x0 + tw + pad_x * 2, y0 + th + pad_y * 2

        # Soft drop shadow + sleek dark glass badge with warm gold accent border
        draw.rounded_rectangle([x0 + 3, y0 + 4, x1 + 3, y1 + 4], radius=14, fill=(0, 0, 0, 120))
        draw.rounded_rectangle(
            [x0, y0, x1, y1],
            radius=14,
            fill=(14, 16, 22, 215),
            outline=(255, 206, 68, 245),
            width=2,
        )
        draw.multiline_text(
            ((width - tw) // 2, center_y - th // 2 - bbox[1]),
            wrapped,
            font=font,
            fill=(255, 222, 92, 255),
            align="center",
            spacing=6,
        )
    else:
        # Creator-style kinetic karaoke caption: bold heavy display typography, crisp black stroke + drop shadow,
        # and warm gold keyword emphasis (or cyan-mint highlight for live real-person conversation!)
        is_live_dialogue = cue.speaker == "conversation"
        font_size = (
            (int(width * 0.062) if is_vertical else int(height * 0.062))
            if is_live_dialogue
            else (int(width * 0.052) if is_vertical else int(height * 0.050))
        )
        font = _load_font(max(24, font_size), badge=not is_live_dialogue)
        stroke_w = max(3, round(font_size * 0.11))
        shadow_off = max(2, round(font_size * 0.065))

        words = [w for w in cue.text.strip().split() if w]
        max_line_px = int(width * (0.84 if is_vertical else 0.78))

        # Greedy pixel-width line wrapper (max 2 short punchy lines)
        lines: list[list[str]] = []
        cur_line: list[str] = []
        space_w = draw.textlength(" ", font=font)
        for w_tok in words:
            test_str = " ".join([*cur_line, w_tok])
            if cur_line and draw.textlength(test_str, font=font) > max_line_px:
                lines.append(cur_line)
                cur_line = [w_tok]
            else:
                cur_line.append(w_tok)
        if cur_line:
            lines.append(cur_line)

        line_h = int(font_size * 1.24)
        total_h = line_h * len(lines)
        center_y = int(height * ((0.77 if is_live_dialogue else 0.82) if is_vertical else (0.83 if is_live_dialogue else 0.87)))
        start_y = center_y - total_h // 2

        target_hl = _clean_token(cue.highlight_word or "")
        accent_color = (110, 242, 255, 255) if is_live_dialogue else (255, 218, 82, 255)
        highlighted_once = False

        # Keep dark frosted glass scrim ONLY for live on-camera human conversation;
        # Narrator VO renders as a sleek boxless cinema lower-third so handlebars, fire, and scenery stay unobstructed!
        if is_live_dialogue:
            max_lw = max((int(draw.textlength(" ".join(ln), font=font)) for ln in lines), default=0)
            scrim_pad_x, scrim_pad_y = 24, 10
            sx0 = (width - max_lw) // 2 - scrim_pad_x
            sy0 = start_y - scrim_pad_y
            sx1 = (width + max_lw) // 2 + scrim_pad_x
            sy1 = start_y + total_h + scrim_pad_y
            draw.rounded_rectangle([sx0, sy0, sx1, sy1], radius=18, fill=(8, 10, 14, 128))

        for l_idx, ln_words in enumerate(lines):
            line_str = " ".join(ln_words)
            line_w = draw.textlength(line_str, font=font)
            cur_x = (width - line_w) / 2.0
            cur_y = start_y + l_idx * line_h

            for w_tok in ln_words:
                is_accent = (not highlighted_once) and bool(target_hl) and (_clean_token(w_tok) == target_hl)
                if is_accent:
                    highlighted_once = True
                fill_col = accent_color if is_accent else (255, 255, 255, 255)

                # Soft drop shadow
                draw.text(
                    (cur_x + shadow_off, cur_y + shadow_off),
                    w_tok,
                    font=font,
                    fill=(0, 0, 0, 185),
                    stroke_width=stroke_w,
                    stroke_fill=(0, 0, 0, 185),
                )
                # Main crisp stroked word
                draw.text(
                    (cur_x, cur_y),
                    w_tok,
                    font=font,
                    fill=fill_col,
                    stroke_width=stroke_w,
                    stroke_fill=(10, 12, 16, 248),
                )
                cur_x += draw.textlength(w_tok, font=font) + space_w

    out_png.parent.mkdir(parents=True, exist_ok=True)
    img.save(str(out_png), "PNG")
    return out_png


def export_otio_json(plan: EditPlan, output_path: Path) -> Path:
    """Emit a standards-compliant OpenTimelineIO (.otio) JSON file."""
    fps = plan.fps or 30.0
    children = []
    for clip in plan.clips:
        dur = max(0.1, clip.out_sec - clip.in_sec)
        children.append(
            {
                "OTIO_SCHEMA": "Clip.2",
                "name": f"{clip.segment_id}_{clip.view_role}",
                "media_reference": {
                    "OTIO_SCHEMA": "ExternalReference.1",
                    "target_url": Path(clip.source_path).resolve().as_uri(),
                },
                "source_range": {
                    "OTIO_SCHEMA": "TimeRange.1",
                    "start_time": {"OTIO_SCHEMA": "RationalTime.1", "rate": fps, "value": round(clip.in_sec * fps, 2)},
                    "duration": {"OTIO_SCHEMA": "RationalTime.1", "rate": fps, "value": round(dur * fps, 2)},
                },
                "metadata": {
                    "vidx_shot_id": clip.shot_id,
                    "sync_group_id": clip.sync_group_id,
                    "transition_out": clip.transition_out,
                    "voiceover_text": clip.voiceover_text or "",
                },
            }
        )

    otio_doc = {
        "OTIO_SCHEMA": "Timeline.1",
        "name": plan.title,
        "tracks": {
            "OTIO_SCHEMA": "Stack.1",
            "name": "tracks",
            "children": [{"OTIO_SCHEMA": "Track.1", "name": "V1_Main", "kind": "Video", "children": children}],
        },
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(otio_doc, indent=2), encoding="utf-8")
    return output_path


def _clip_speed(clip) -> float:
    return max(0.5, min(2.0, float(clip.speed or 1.0)))


def _snap_frames(seconds: float, fps: float) -> int:
    """Nearest whole number of frames (`>= 1`) for `seconds` on the `1/fps` grid."""
    return max(1, int(math.floor(seconds * fps + 0.5)))


def _nominal_clip_frames(clip, fps: float) -> int:
    return _snap_frames(max(0.2, (clip.out_sec - clip.in_sec) / _clip_speed(clip)), fps)


def _is_xfade(clip) -> bool:
    return clip.transition_out in XFADE_MAP and clip.transition_dur_sec > 0.0


def _xfade_frames(clip, fps: float, cum_frames: int, next_frames: int) -> int:
    """Frame-snapped crossfade length, clamped so it never exceeds either neighbour."""
    return max(1, min(_snap_frames(clip.transition_dur_sec, fps), cum_frames - 1, next_frames - 1))


def _slice_total_frames(clips: list, fps: float) -> int:
    """Exact output frame count of a `concat`/`xfade` chained slice (frame-grid arithmetic, zero float drift)."""
    total = _nominal_clip_frames(clips[0], fps)
    for i in range(1, len(clips)):
        nxt = _nominal_clip_frames(clips[i], fps)
        td = _xfade_frames(clips[i - 1], fps, total, nxt) if _is_xfade(clips[i - 1]) else 0
        total += nxt - td
    return total


def _is_graded_clip(clip) -> bool:
    return bool(getattr(clip, "color_grade_preset", None) or clip.visual_effect)


def _is_night_or_dusk(clip) -> bool:
    preset = getattr(clip, "color_grade_preset", None)
    return (
        preset in NIGHT_PRESETS
        or preset == "twilight_dusk_dread"
        or clip.visual_effect in {"astro_night_glow", "starlight_bokeh_parallax_title"}
    )


def _preprobe_grade_context(clips: list) -> tuple[list[Optional[dict]], list[Optional[float]]]:
    """Pre-probe Lab-b across `clips` and derive a smoothed scene-neighbourhood `target_lab_b` for hard cuts.

    `route_elevation_map_card` full-canvas cards (and intentional night/dusk looks) neither contribute to nor receive a
    target. Clips joined only by xfades are left alone (the dissolve already hides the white-balance step).
    """
    n = len(clips)
    metrics: list[Optional[dict]] = [None] * n
    for i, c in enumerate(clips):
        if not _is_graded_clip(c) or c.visual_effect == "route_elevation_map_card":
            continue
        try:
            metrics[i] = probe_clip_color_metrics(c.source_path, c.in_sec, c.out_sec)
        except Exception:  # noqa: BLE001 - a probe failure must never abort a render
            metrics[i] = None

    def _usable(j: int) -> bool:
        return 0 <= j < n and metrics[j] is not None and not _is_night_or_dusk(clips[j])

    targets: list[Optional[float]] = [None] * n
    for i in range(n):
        if not _usable(i):
            continue
        vals = [float(metrics[i]["lab_b"])]  # type: ignore[index]
        if i > 0 and not _is_xfade(clips[i - 1]) and _usable(i - 1):
            vals.append(float(metrics[i - 1]["lab_b"]))  # type: ignore[index]
        if i < n - 1 and not _is_xfade(clips[i]) and _usable(i + 1):
            vals.append(float(metrics[i + 1]["lab_b"]))  # type: ignore[index]
        if len(vals) > 1:
            targets[i] = round(sum(vals) / len(vals), 2)
    return metrics, targets


def _render_caption_overlay_cropped(cue: CaptionCue, width: int, height: int, out_png: Path) -> Optional[tuple[int, int]]:
    """Render the full-frame caption PNG, then crop it to its alpha bounding box.

    Returns the `(x, y)` overlay offset (or `None` for an empty caption). Overlaying a ~900x150 crop instead of a
    1920x1080 canvas per cue keeps 50+ caption filtergraphs fast on `h264_videotoolbox`.
    """
    render_caption_overlay_png(cue, width, height, out_png)
    img = Image.open(out_png).convert("RGBA")
    bbox = img.getchannel("A").getbbox()
    if bbox is None:
        return None
    pad = 6
    x0 = max(0, bbox[0] - pad)
    y0 = max(0, bbox[1] - pad)
    x0 -= x0 % 2
    y0 -= y0 % 2
    x1 = min(width, bbox[2] + pad)
    y1 = min(height, bbox[3] + pad)
    img.crop((x0, y0, x1, y1)).save(str(out_png), "PNG")
    return x0, y0


# Exact quarter-turn corrections (v0.9.1) for footage whose *pixels* are rotated (no container rotation tag to honour).
# 180 is lossless; 90/270 swap the axes and are cover-cropped by the scale+crop that follows (a last resort: prefer another angle).
_ROTATE_PREFIX = {90: "transpose=1,", 180: "hflip,vflip,", 270: "transpose=2,"}


def _render_video_slice(
    clips_slice: list,
    cues_slice: list[tuple[CaptionCue, float, float]],
    *,
    w: int,
    h: int,
    fps: float,
    vfx_cache_dir: Path,
    cap_dir: Path,
    out_mp4: Path,
    filter_path: Path,
    v_bitrate: str,
    master_audio_path: Optional[Path] = None,
    clip_metrics: Optional[list[Optional[dict]]] = None,
    target_lab_b: Optional[list[Optional[float]]] = None,
) -> list[str]:
    """Render a slice of `TimelineClip`s + time-local `(cue, local_start, local_end)` captions into `out_mp4`.

    `clip_metrics` / `target_lab_b` (aligned with `clips_slice`) carry the pre-probed cross-cut white-balance context;
    when omitted they are probed for this slice. Per-clip durations and `xfade` offsets are snapped to exact `1/fps`
    frame multiples so the video timeline matches the 48 kHz master audio to well under 40 ms across 50+ clips.
    """
    inputs: list[str] = []
    filter_lines: list[str] = []
    if clip_metrics is None or target_lab_b is None:
        clip_metrics, target_lab_b = _preprobe_grade_context(clips_slice)
    clip_frames: list[int] = []

    for i, clip in enumerate(clips_slice):
        raw_dur = max(0.2, clip.out_sec - clip.in_sec)
        spd = _clip_speed(clip)
        pts_expr = "PTS-STARTPTS" if abs(spd - 1.0) < 1e-3 else f"(PTS-STARTPTS)/{spd:.4f}"

        eff_src = clip.source_path
        eff_in = clip.in_sec
        eff_out = clip.out_sec
        grade_kwargs = dict(
            preset_name=getattr(clip, "color_grade_preset", None),
            visual_effect=clip.visual_effect,
            metrics=clip_metrics[i],
            target_lab_b=target_lab_b[i],
        )
        graded_inside_vfx = False
        if clip.visual_effect in DECLARATIVE_VFX_MODES:
            # GRADE BEFORE VFX: the raw background is graded while the segment is trimmed, so the crisp 2.5D titles,
            # frosted HUDs and dark topographic map cards composited afterwards never see LUT / denoise / sharpen.
            vfx_grade = ""
            if clip.visual_effect != "route_elevation_map_card":
                vfx_grade = build_clip_color_grade_filter(clip.source_path, clip.in_sec, clip.out_sec, **grade_kwargs)
            rendered_vfx = ensure_rendered_vfx_clip(
                clip.source_path,
                clip.in_sec,
                clip.out_sec,
                clip.visual_effect,
                getattr(clip, "vfx_params", {}) or {},
                vfx_cache_dir,
                width=w,
                height=h,
                fps=fps,
                color_grade_filter=vfx_grade,
            )
            if rendered_vfx is not None and rendered_vfx.exists():
                eff_src = str(rendered_vfx)
                eff_in = 0.0
                eff_out = round(float(probe_media(rendered_vfx).get("format", {}).get("duration", raw_dur) or raw_dur), 3)
                raw_dur = max(0.2, eff_out)
                graded_inside_vfx = True

        n_frames = _snap_frames(raw_dur / spd, fps)
        clip_frames.append(n_frames)
        # `-t` carries 2 spare source frames; `trim=end_frame` below cuts to the exact frame count.
        inputs += ["-ss", f"{eff_in:.3f}", "-t", f"{n_frames / fps * spd + 2.0 / fps:.4f}", "-i", eff_src]
        if graded_inside_vfx:
            color_vfx = ""  # background already graded BEFORE the VFX layer was composited
        else:
            color_vfx = build_clip_color_grade_filter(
                eff_src,
                eff_in,
                eff_out,
                **{**grade_kwargs, "metrics": clip_metrics[i] if eff_src == clip.source_path else None},
            )
        smooth_slowmo = f",minterpolate=fps={fps}:mi_mode=blend" if spd < 0.88 else ""
        regrid = f",fps={fps}" if (abs(spd - 1.0) >= 1e-3 or smooth_slowmo) else ""
        rot = _ROTATE_PREFIX.get(int(getattr(clip, "rotate_deg", 0) or 0), "") if not graded_inside_vfx else ""
        filter_lines.append(
            f"[{i}:v]{rot}scale={w}:{h}:force_original_aspect_ratio=increase:flags=lanczos+accurate_rnd+full_chroma_inp,"
            f"crop={w}:{h},setsar=1,fps={fps}{color_vfx},format=yuv420p,setpts={pts_expr}{smooth_slowmo}{regrid},"
            f"tpad=stop_mode=clone:stop_duration=0.2,trim=end_frame={n_frames},setpts=PTS-STARTPTS,settb=1/15360[v{i}]"
        )

    if len(clips_slice) == 1:
        cur_label = "[v0]"
    else:
        cur_label = "[v0]"
        cum_frames = clip_frames[0]
        for i in range(1, len(clips_slice)):
            prev_clip = clips_slice[i - 1]
            cur_frames = clip_frames[i]
            out_label = f"[vx{i}]"

            xf_name = XFADE_MAP.get(prev_clip.transition_out)
            if xf_name and prev_clip.transition_dur_sec > 0.0:
                td_f = _xfade_frames(prev_clip, fps, cum_frames, cur_frames)
                filter_lines.append(
                    f"{cur_label}[v{i}]xfade=transition={xf_name}:duration={td_f / fps:.6f}:"
                    f"offset={(cum_frames - td_f) / fps:.6f},settb=1/15360{out_label}"
                )
                cum_frames = cum_frames + cur_frames - td_f
            else:
                filter_lines.append(f"{cur_label}[v{i}]concat=n=2:v=1:a=0,settb=1/15360{out_label}")
                cum_frames = cum_frames + cur_frames
            cur_label = out_label

    next_input_idx = len(clips_slice)
    for c_idx, (cue, loc_s, loc_e) in enumerate(cues_slice):
        png_path = cap_dir / f"{cue.cue_id}.png"
        offset_xy = _render_caption_overlay_cropped(cue, w, h, png_path)
        if offset_xy is None:
            continue
        inputs += ["-i", str(png_path)]
        out_lbl = f"[vcap{c_idx}]"
        filter_lines.append(
            f"{cur_label}[{next_input_idx}:v]overlay={offset_xy[0]}:{offset_xy[1]}:"
            f"enable='between(t,{loc_s:.3f},{loc_e:.3f})',format=yuv420p{out_lbl}"
        )
        cur_label = out_lbl
        next_input_idx += 1

    final_v_label = cur_label
    filter_graph = ";\n".join(filter_lines)
    filter_path.write_text(filter_graph + "\n", encoding="utf-8")

    audio_idx = next_input_idx
    has_master_audio = master_audio_path is not None and master_audio_path.exists()
    if has_master_audio:
        inputs += ["-i", str(master_audio_path)]

    last_err = ""
    used_cmd: list[str] = []
    for vcodec_args in video_encoder_attempts(v_bitrate):
        cmd = [
            "ffmpeg",
            "-nostdin",
            "-y",
            *inputs,
            "-filter_complex_script",
            str(filter_path),
            "-map",
            final_v_label,
            *(["-map", f"{audio_idx}:a:0", "-c:a", "aac", "-b:a", "256k", "-shortest"] if has_master_audio else ["-an"]),
            *vcodec_args,
            "-movflags",
            "+faststart",
            str(out_mp4),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode == 0:
            used_cmd = cmd
            break
        last_err = res.stderr[-500:]
    if not used_cmd:
        raise RuntimeError(f"FFmpeg render failed for {out_mp4.name}: {last_err}")
    return used_cmd


def resolve_render_workers(render_workers: Optional[int] = None, profile: Optional[HardwareProfile] = None) -> int:
    """Chunks encoded at once. Precedence: explicit argument > VIDX_RENDER_WORKERS > profile.render_chunks > 1.

    Defaults to 1 (sequential, the v0.9 behaviour) unless a caller passes a hardware profile or sets the env var.
    """
    if render_workers is not None:
        return max(1, int(render_workers))
    raw = os.environ.get("VIDX_RENDER_WORKERS", "").strip()
    if raw:
        try:
            return max(1, int(raw))
        except ValueError as exc:
            raise ValueError(f"VIDX_RENDER_WORKERS must be an integer, got {raw!r}") from exc
    if profile is not None:
        return max(1, int(profile.render_chunks))
    return 1


def run_render_pipeline(
    plan: EditPlan,
    project_dir: Path,
    master_audio_path: Optional[Path] = None,
    *,
    profile: Optional[HardwareProfile] = None,
    render_workers: Optional[int] = None,
) -> RenderOutput:
    """Compile EditPlan into a rendered MP4 (scaling cleanly from 5-clip reels to 160-clip 24m documentaries) + .otio.

    v1.0: long-form chunks encode on `resolve_render_workers(...)` threads. Chunk boundaries, filtergraphs and the concat
    order are identical for any worker count; only the wall time changes.
    """
    t0 = time.perf_counter()
    workers = resolve_render_workers(render_workers, profile)
    render_dir = project_dir / "06_render"
    cap_dir = render_dir / f"{plan.plan_id}_captions"
    render_dir.mkdir(parents=True, exist_ok=True)
    shutil.rmtree(cap_dir, ignore_errors=True)
    cap_dir.mkdir(parents=True, exist_ok=True)

    out_mp4 = render_dir / f"{plan.plan_id}.mp4"
    filter_path = render_dir / f"{plan.plan_id}_filter_graph.txt"
    cmd_path = render_dir / f"{plan.plan_id}_render_command.sh"
    otio_path = render_dir / f"{plan.plan_id}.otio"

    w, h, fps = plan.width, plan.height, plan.fps
    vfx_cache_dir = render_dir / "_vfx_cache"
    v_bitrate = video_bitrate_for(w, h)

    # Caption-heavy long-form (>30 cues) renders in cut-aligned chunks of <=12 clips so each FFmpeg filtergraph stays small.
    heavy_captions = len(plan.captions) > 30
    max_chunk_clips = 12 if heavy_captions else 14

    if len(plan.clips) <= 24 and not heavy_captions:
        local_cues = [(cue, cue.start_sec, cue.end_sec) for cue in plan.captions]
        used_cmd = _render_video_slice(
            plan.clips,
            local_cues,
            w=w,
            h=h,
            fps=fps,
            vfx_cache_dir=vfx_cache_dir,
            cap_dir=cap_dir,
            out_mp4=out_mp4,
            filter_path=filter_path,
            v_bitrate=v_bitrate,
            master_audio_path=master_audio_path,
        )
    else:
        # Cut-aligned chunked VideoToolbox rendering for long-form 15-24m films (avoids >256 file-descriptor & O(N*M) overlay bottlenecks!)
        chunk_ranges: list[tuple[int, int]] = []
        c_start = 0
        for idx_c in range(len(plan.clips)):
            is_end = idx_c == len(plan.clips) - 1
            prev_is_cut = plan.clips[idx_c].transition_out not in XFADE_MAP or plan.clips[idx_c].transition_dur_sec <= 0.0
            if is_end or ((idx_c - c_start + 1) >= max_chunk_clips and prev_is_cut):
                chunk_ranges.append((c_start, idx_c + 1))
                c_start = idx_c + 1

        # One global pre-probe so cross-cut white-balance targets see neighbours across chunk boundaries too.
        all_metrics, all_targets = _preprobe_grade_context(plan.clips)

        # Prepare (serial): the timeline and caption windows are computed exactly as in v0.9, so output frames are unchanged.
        specs: list[dict[str, Any]] = []
        t_cursor = 0.0
        for ch_i, (s_i, e_i) in enumerate(chunk_ranges):
            sub_clips = plan.clips[s_i:e_i]
            ch_dur = _slice_total_frames(sub_clips, fps) / fps  # frame-grid exact

            t_ch_start = t_cursor
            t_ch_end = t_cursor + ch_dur
            t_cursor = t_ch_end

            ch_cues: list[tuple[CaptionCue, float, float]] = []
            for cue in plan.captions:
                if cue.end_sec > t_ch_start + 0.01 and cue.start_sec < t_ch_end - 0.01:
                    ch_cues.append(
                        (
                            cue,
                            round(max(0.0, cue.start_sec - t_ch_start), 3),
                            round(min(ch_dur, cue.end_sec - t_ch_start), 3),
                        )
                    )
            specs.append({
                "idx": ch_i, "s": s_i, "e": e_i, "clips": sub_clips, "cues": ch_cues,
                "t0": t_ch_start, "t1": t_ch_end,
                # Chunk-safe caption naming: a cue that straddles a boundary is rendered by two chunks, so each chunk gets
                # its own PNG directory and the two renders can never write the same file.
                "cap_dir": cap_dir / f"ch{ch_i:03d}",
            })

        with tempfile.TemporaryDirectory(prefix="vidx_vchunks_") as tmp_chunks_str:
            tmp_chunks = Path(tmp_chunks_str)

            def encode(spec: dict[str, Any]) -> tuple[Path, Path]:
                ch_i = int(spec["idx"])
                ch_mp4 = tmp_chunks / f"chunk_{ch_i:03d}.mp4"
                ch_fg = tmp_chunks / f"chunk_{ch_i:03d}_fg.txt"
                spec["cap_dir"].mkdir(parents=True, exist_ok=True)
                try:
                    _render_video_slice(
                        spec["clips"],
                        spec["cues"],
                        w=w,
                        h=h,
                        fps=fps,
                        vfx_cache_dir=vfx_cache_dir,
                        cap_dir=spec["cap_dir"],
                        out_mp4=ch_mp4,
                        filter_path=ch_fg,
                        v_bitrate=v_bitrate,
                        master_audio_path=None,
                        clip_metrics=all_metrics[spec["s"]:spec["e"]],
                        target_lab_b=all_targets[spec["s"]:spec["e"]],
                    )
                except Exception as exc:
                    raise RuntimeError(f"chunk {ch_i:03d} [{spec['s']}..{spec['e']}) failed: {exc}") from exc
                return ch_mp4, ch_fg

            # Encode (parallel when render_workers > 1). Results are gathered in chunk order, so the concat list is the same.
            if workers <= 1 or len(specs) <= 1:
                encoded = [encode(sp) for sp in specs]
            else:
                with ThreadPoolExecutor(max_workers=min(workers, len(specs)), thread_name_prefix="vidx-render") as pool:
                    futures = [pool.submit(encode, sp) for sp in specs]
                    try:
                        encoded = [f.result() for f in futures]
                    except BaseException:
                        for f in futures:
                            f.cancel()
                        raise
            chunk_mp4s: list[Path] = [mp4 for mp4, _ in encoded]
            all_fg_sections: list[str] = [
                f"# --- CHUNK {sp['idx']:03d} [{sp['s']}..{sp['e']}) t={sp['t0']:.2f}..{sp['t1']:.2f}s ---\n"
                + fg.read_text(encoding="utf-8")
                for sp, (_, fg) in zip(specs, encoded)
            ]

            filter_path.write_text("\n".join(all_fg_sections), encoding="utf-8")
            concat_txt = tmp_chunks / "video_chunks.txt"
            concat_txt.write_text("\n".join(f"file '{p.resolve()}'" for p in chunk_mp4s) + "\n", encoding="utf-8")

            has_master_audio = master_audio_path is not None and master_audio_path.exists()
            used_cmd = [
                "ffmpeg",
                "-nostdin",
                "-y",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(concat_txt),
                *(["-i", str(master_audio_path), "-map", "0:v:0", "-map", "1:a:0", "-c:a", "aac", "-b:a", "256k", "-shortest"] if has_master_audio else ["-map", "0:v:0", "-an"]),
                "-c:v",
                "copy",
                "-movflags",
                "+faststart",
                str(out_mp4),
            ]
            res_mux = subprocess.run(used_cmd, capture_output=True, text=True)
            if res_mux.returncode != 0:
                raise RuntimeError(f"Chunked concat mux failed for {plan.plan_id}: {res_mux.stderr[-500:]}")

    cmd_path.write_text("#!/usr/bin/env bash\n" + " ".join(shlex.quote(c) for c in used_cmd) + "\n", encoding="utf-8")
    export_otio_json(plan, otio_path)

    info = probe_media(out_mp4)
    actual_dur = float(info.get("format", {}).get("duration", 0.0) or 0.0)
    wall = round(time.perf_counter() - t0, 3)

    out = RenderOutput(
        plan_id=plan.plan_id,
        format_preset=plan.format_preset,
        video_path=str(out_mp4.resolve()),
        otio_path=str(otio_path.resolve()),
        filter_graph_path=str(filter_path.resolve()),
        render_command_path=str(cmd_path.resolve()),
        duration_sec=round(actual_dur, 3),
        width=w,
        height=h,
        wall_sec=wall,
    )
    (render_dir / f"{plan.plan_id}_render_output.json").write_text(out.model_dump_json(indent=2), encoding="utf-8")

    log_cost(
        project_dir / "cost_ledger.jsonl",
        stage="m06_render",
        provider="local_ffmpeg_videotoolbox",
        operation=f"render_{plan.plan_id}",
        wall_sec=wall,
        metadata={"duration_sec": out.duration_sec, "aspect": f"{w}x{h}", "captions": len(plan.captions)},
    )
    return out
