"""Module 06 (v2): Generic Declarative Video Edit Engine
(FFmpeg + VideoToolbox + Motivated xfade Transitions + Burned-In Pill Captions + OpenTimelineIO .otio).
"""

from __future__ import annotations

import json
import shlex
import subprocess
import textwrap
import time
from pathlib import Path
from typing import Optional

from PIL import Image, ImageDraw, ImageFont

from vidx.core.cost_ledger import log_cost
from vidx.core.schemas import CaptionCue, EditPlan, RenderOutput
from vidx.m06_render.color import build_clip_color_grade_filter
from vidx.m06_render.vfx import DECLARATIVE_VFX_MODES, ensure_rendered_vfx_clip
from vidx.m01_ingest.ingest import probe_media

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


def run_render_pipeline(
    plan: EditPlan,
    project_dir: Path,
    master_audio_path: Optional[Path] = None,
) -> RenderOutput:
    """Compile EditPlan into a rendered MP4 (with motivated xfades + burned-in PNG captions) + .otio."""
    t0 = time.perf_counter()
    render_dir = project_dir / "06_render"
    cap_dir = render_dir / f"{plan.plan_id}_captions"
    render_dir.mkdir(parents=True, exist_ok=True)

    out_mp4 = render_dir / f"{plan.plan_id}.mp4"
    filter_path = render_dir / f"{plan.plan_id}_filter_graph.txt"
    cmd_path = render_dir / f"{plan.plan_id}_render_command.sh"
    otio_path = render_dir / f"{plan.plan_id}.otio"

    w, h, fps = plan.width, plan.height, plan.fps
    inputs: list[str] = []
    filter_lines: list[str] = []

    vfx_cache_dir = render_dir / "_vfx_cache"
    for i, clip in enumerate(plan.clips):
        raw_dur = max(0.2, clip.out_sec - clip.in_sec)
        spd = max(0.5, min(2.0, float(clip.speed or 1.0)))
        pts_expr = "PTS-STARTPTS" if abs(spd - 1.0) < 1e-3 else f"(PTS-STARTPTS)/{spd:.4f}"

        eff_src = clip.source_path
        eff_in = clip.in_sec
        eff_out = clip.out_sec
        if clip.visual_effect in DECLARATIVE_VFX_MODES:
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
            )
            if rendered_vfx is not None and rendered_vfx.exists():
                eff_src = str(rendered_vfx)
                eff_in = 0.0
                eff_out = round(_probe_vfx_dur := float(probe_media(rendered_vfx).get("format", {}).get("duration", raw_dur) or raw_dur), 3)
                raw_dur = max(0.2, eff_out)

        inputs += ["-ss", f"{eff_in:.3f}", "-t", f"{raw_dur:.3f}", "-i", eff_src]
        color_vfx = build_clip_color_grade_filter(
            eff_src,
            eff_in,
            eff_out,
            preset_name=getattr(clip, "color_grade_preset", None),
            visual_effect=clip.visual_effect,
        )
        smooth_slowmo = f",minterpolate=fps={fps}:mi_mode=blend" if spd < 0.88 else ""
        filter_lines.append(
            f"[{i}:v]scale={w}:{h}:force_original_aspect_ratio=increase:flags=lanczos+accurate_rnd+full_chroma_inp,"
            f"crop={w}:{h},setsar=1,fps={fps}{color_vfx},format=yuv420p,setpts={pts_expr}{smooth_slowmo},settb=1/15360[v{i}]"
        )

    # Chain clips with motivated xfade transitions & exact cumulative offsets
    if len(plan.clips) == 1:
        cur_label = "[v0]"
    else:
        cur_label = "[v0]"
        spd0 = max(0.5, min(2.0, float(plan.clips[0].speed or 1.0)))
        cum_dur = max(0.2, (plan.clips[0].out_sec - plan.clips[0].in_sec) / spd0)
        for i in range(1, len(plan.clips)):
            prev_clip = plan.clips[i - 1]
            cur_clip = plan.clips[i]
            cur_spd = max(0.5, min(2.0, float(cur_clip.speed or 1.0)))
            cur_dur = max(0.2, (cur_clip.out_sec - cur_clip.in_sec) / cur_spd)
            out_label = f"[vx{i}]"

            xf_name = XFADE_MAP.get(prev_clip.transition_out)
            if xf_name and prev_clip.transition_dur_sec > 0.0:
                td = prev_clip.transition_dur_sec
                offset = max(0.0, round(cum_dur - td, 3))
                filter_lines.append(
                    f"{cur_label}[v{i}]xfade=transition={xf_name}:duration={td:.3f}:offset={offset:.3f},settb=1/15360{out_label}"
                )
                cum_dur = cum_dur + cur_dur - td
            else:
                filter_lines.append(f"{cur_label}[v{i}]concat=n=2:v=1:a=0,settb=1/15360{out_label}")
                cum_dur = cum_dur + cur_dur
            cur_label = out_label

    # Burn in transparent PNG caption cues over exact [start_sec, end_sec] windows
    next_input_idx = len(plan.clips)
    for c_idx, cue in enumerate(plan.captions):
        png_path = render_caption_overlay_png(cue, w, h, cap_dir / f"{cue.cue_id}.png")
        inputs += ["-i", str(png_path)]
        out_lbl = f"[vcap{c_idx}]"
        filter_lines.append(
            f"{cur_label}[{next_input_idx}:v]overlay=0:0:enable='between(t,{cue.start_sec:.3f},{cue.end_sec:.3f})',format=yuv420p{out_lbl}"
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

    v_bitrate = "12000k" if max(w, h) >= 1920 else "6500k"
    last_err = ""
    used_cmd: list[str] = []
    for vcodec_args in (
        ["-c:v", "h264_videotoolbox", "-b:v", v_bitrate, "-pix_fmt", "yuv420p"],
        ["-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-pix_fmt", "yuv420p"],
    ):
        cmd = [
            "ffmpeg",
            "-y",
            *inputs,
            "-filter_complex_script",
            str(filter_path),
            "-map",
            final_v_label,
            *(["-map", f"{audio_idx}:a:0", "-c:a", "aac", "-b:a", "192k", "-shortest"] if has_master_audio else ["-an"]),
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
        raise RuntimeError(f"FFmpeg render failed for {plan.plan_id}: {last_err}")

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
