#!/usr/bin/env python3
"""MomentIQ / VidX technical explainer stitcher: narration -> animated scenes -> mastered audio -> 1080p MP4 ($0.00).

Everything is driven by ``explainer_plan.yaml`` in this folder (narration, overlay copy, Veo prompts, settings).

    uv run python projects/momentiq_tech_explainer/assemble_explainer.py --export-prompts  # veo_prompts.md for Google Flow
    uv run python projects/momentiq_tech_explainer/assemble_explainer.py --plan-only       # timing table, nothing rendered
    uv run python projects/momentiq_tech_explainer/assemble_explainer.py --vo draft        # stitcher test, macOS `say` voice
    uv run python projects/momentiq_tech_explainer/assemble_explainer.py                   # real build, 1.10x Vishnu voice
    uv run python projects/momentiq_tech_explainer/assemble_explainer.py --require-veo     # refuse fallback cards

Pipeline
--------
1. **Narration**  the 10 lines go through the repo's local Qwen3-TTS (``vidx.m05_audio.storyteller_tts``) with the
   1.10x Vishnu references / QLoRA.  Paid API keys are removed from the environment first.  A final build fails
   closed if any line came from a different engine.  ``--vo draft`` uses macOS ``say`` and writes ``*_DRAFT.mp4``.
2. **Timeline**   each scene lasts ``lead_in + narration + tail``; scenes overlap by the crossfade.
3. **Scenes**     ``veo_clips/scene_NN.mp4`` is the picture plate (ping-pong looped, or last frame held, to cover the
   scene).  A missing clip is replaced by an animated fallback card, so the stitcher works before Veo is run.
   Pillow draws the HUD, phase badge, headline, stat counter and architecture callouts; FFmpeg animates them.
4. **Audio**      narration + looped BGM ducked by a sidechain compressor + transition whooshes, then two-pass
   EBU R128 ``loudnorm`` to -14.0 LUFS.
5. **Final**      ``xfade`` dissolves, ``h264_videotoolbox`` encode, sidecar ``.srt``, QA gates, ``build_report.json``.

Only files inside this folder are written.  Scene renders are cached in ``work/`` and rebuilt only when their inputs
change (drop in one new Veo clip and only that scene re-renders).
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFilter, ImageFont

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
PLAN_YAML = HERE / "explainer_plan.yaml"
VEO_DIR = HERE / "veo_clips"
BGM_DIR = HERE / "bgm"
NARRATION_DIR = HERE / "narration"
WORK = HERE / "work"
REPORT_JSON = HERE / "build_report.json"
VERSION = "explainer-1.0"

MIN_FREE_GIB = 10.0  # same SSD floor the film pipeline enforces
PAID_ENV_KEYS = (
    "GEMINI_API_KEY", "GOOGLE_API_KEY", "GOOGLE_GENAI_USE_VERTEXAI", "GOOGLE_CLOUD_PROJECT", "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY", "ELEVENLABS_API_KEY", "ELEVEN_API_KEY",
)
CANONICAL_MOODS = {
    "hushed_wonder_tension", "gritty_tired_honesty", "midnight_campfire_intimacy", "warm_smiling_gratitude",
    "dawn_anticipation", "open_road_euphoria",
}
ACCENTS: dict[str, tuple[int, int, int]] = {
    "cyan": (79, 216, 255), "amber": (255, 198, 90), "violet": (167, 139, 250), "mint": (94, 234, 212),
    "coral": (255, 122, 144),
}
WHITE = (245, 247, 252)
CARD_PAD = 28          # transparent margin around every card, room for the drop shadow
LEFT_X = 64
CALLOUT_W = 680
CALLOUT_TOP = 128
CALLOUT_GAP = 14
MAX_REVERSE_SEC = 16.0  # `reverse` buffers every frame in RAM; longer plates are held instead of ping-ponged


class BuildError(RuntimeError):
    """A fail-closed stop: the message says what to fix."""


def log(msg: str) -> None:
    print(f"[explainer] {msg}", flush=True)


def run(cmd: list[Any], what: str) -> subprocess.CompletedProcess:
    res = subprocess.run([str(c) for c in cmd], capture_output=True, text=True)
    if res.returncode != 0:
        tail = "\n".join(res.stderr.strip().splitlines()[-14:])
        raise BuildError(f"{what} failed (exit {res.returncode}):\n{tail}")
    return res


def ffmpeg(args: list[Any], what: str) -> subprocess.CompletedProcess:
    return run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-nostdin", *args], what)


def probe(path: Path) -> dict[str, Any]:
    res = run(["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams", path], f"ffprobe {path.name}")
    return json.loads(res.stdout)


def media_duration(path: Path) -> float:
    return float(probe(path)["format"]["duration"])


def sha(*parts: Any) -> str:
    return hashlib.sha1(json.dumps(parts, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:16]


def free_gib() -> float:
    return shutil.disk_usage(HERE).free / 2**30


# ----------------------------------------------------------------------------------------------------------------------
# Plan
# ----------------------------------------------------------------------------------------------------------------------
def load_plan(path: Path = PLAN_YAML) -> dict[str, Any]:
    if not path.exists():
        raise BuildError(f"plan missing: {path}")
    plan = yaml.safe_load(path.read_text(encoding="utf-8"))
    scenes = plan.get("scenes") or []
    problems: list[str] = []
    if len(scenes) != 10:
        problems.append(f"expected exactly 10 scenes, found {len(scenes)}")
    seen: set[str] = set()
    for sc in scenes:
        sid = str(sc.get("id", "?"))
        if sid in seen:
            problems.append(f"{sid}: duplicate id")
        seen.add(sid)
        for key in ("narration", "tts_text", "mood", "headline", "kicker", "badge", "accent", "veo"):
            if not sc.get(key):
                problems.append(f"{sid}: missing `{key}`")
        if sc.get("mood") not in CANONICAL_MOODS:
            problems.append(f"{sid}: mood {sc.get('mood')!r} is not one of the 6 voice registers")
        if sc.get("accent") not in ACCENTS:
            problems.append(f"{sid}: unknown accent {sc.get('accent')!r}")
        timed = list(sc.get("callouts") or []) + ([sc["stat"]] if sc.get("stat") else [])
        for item in timed:
            if not 0.0 <= float(item.get("at", -1)) <= 1.0:
                problems.append(f"{sid}: every callout/stat needs `at` between 0 and 1")
        if not (sc.get("veo") or {}).get("prompt"):
            problems.append(f"{sid}: missing veo.prompt")
    if len(plan.get("rail_labels") or []) != len(scenes):
        problems.append("rail_labels must have one label per scene")
    if problems:
        raise BuildError("explainer_plan.yaml is invalid:\n  - " + "\n  - ".join(problems))
    return plan


def full_veo_prompt(plan: dict[str, Any], scene: dict[str, Any]) -> str:
    veo = plan["veo"]
    return " ".join(str(part).strip() for part in (scene["veo"]["prompt"], veo["composition"], veo["style"], veo["negative"]))


def export_prompts(plan: dict[str, Any]) -> Path:
    out = HERE / "veo_prompts.md"
    lines = [
        f"# Google Flow (Veo) prompts: {plan['title']}", "",
        f"Settings: {plan['veo']['model']}.", "",
        "Paste each prompt as-is, generate once, download as 1080p and save under the file name shown.",
        "The stitcher discards Veo's audio. Typography is added later by the stitcher, so reject any take that shows text.", "",
    ]
    for sc in plan["scenes"]:
        lines += [
            f"## {sc['id']}: {sc['arc']}", "",
            f"Save as `veo_clips/{sc['id']}.mp4` (extend mode: `{sc['veo'].get('extend', 'pingpong')}`).", "",
            "```text", full_veo_prompt(plan, sc), "```", "",
        ]
    out.write_text("\n".join(lines), encoding="utf-8")
    return out


# ----------------------------------------------------------------------------------------------------------------------
# Narration
# ----------------------------------------------------------------------------------------------------------------------
def zero_cost_env(plan: dict[str, Any]) -> list[str]:
    """Remove paid API keys and pin the local 1.10x Vishnu Qwen3-TTS engine. Returns the keys that were removed."""
    removed = [k for k in PAID_ENV_KEYS if os.environ.pop(k, None) is not None]
    voice = plan.get("voice", {})
    os.environ["VIDX_TTS_ENGINE"] = str(voice.get("engine", "qwen3_creator"))
    os.environ["VIDX_CREATOR_SPEED"] = str(voice.get("speed", "1.1x"))
    hub = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"
    if (hub / "models--mlx-community--Qwen3-TTS-12Hz-1.7B-Base-8bit").exists():
        os.environ.setdefault("HF_HUB_OFFLINE", "1")  # weights are already cached: no network at all
    return removed


def _import_tts() -> Any:
    try:
        from vidx.m05_audio import storyteller_tts
    except ImportError:
        sys.path.insert(0, str(REPO_ROOT / "src"))
        try:
            from vidx.m05_audio import storyteller_tts
        except Exception as exc:  # noqa: BLE001
            raise BuildError(
                f"cannot import vidx.m05_audio.storyteller_tts ({type(exc).__name__}: {exc}). "
                "Run through `uv run python ...` from the repo root."
            ) from exc
    return storyteller_tts


def _estimate_vo_sec(text: str, wpm: float) -> float:
    words = len(text.split())
    sentences = max(1, len(re.findall(r"[.!?]+(?:\s|$)", text)))
    return round(words / wpm * 60.0 + 0.42 * (sentences - 1), 3)


def _draft_voice(text: str, out_wav: Path, wpm: float) -> str:
    """Placeholder narration for stitcher tests: macOS `say`, else silence of the estimated length."""
    aiff = out_wav.with_suffix(".aiff")
    for voice_args in (["-v", "Rishi"], []):
        res = subprocess.run(["say", *voice_args, "-r", "172", "-o", str(aiff), text], capture_output=True, text=True)
        if res.returncode == 0 and aiff.exists() and aiff.stat().st_size > 1000:
            ffmpeg(["-i", aiff, "-ar", "24000", "-ac", "1", "-c:a", "pcm_s16le", out_wav], "draft voice transcode")
            aiff.unlink(missing_ok=True)
            return "draft_macos_say"
    aiff.unlink(missing_ok=True)
    dur = _estimate_vo_sec(text, wpm)
    ffmpeg(["-f", "lavfi", "-i", "anullsrc=r=24000:cl=mono", "-t", f"{dur:.3f}", "-c:a", "pcm_s16le", out_wav], "draft silence")
    return "draft_silence"


def narrate(plan: dict[str, Any], mode: str, *, allow_fallback_voice: bool = False) -> list[dict[str, Any]]:
    """`mode`: synth (real voice) | draft (`say`) | plan (cache hits or WPM estimates, never synthesizes)."""
    voice = plan.get("voice", {})
    wpm = float(voice.get("draft_wpm", 150))
    prefix = str(voice.get("required_engine_prefix", "qwen3_1.7b_vishnu_1.1x"))
    cache = WORK / "vo_cache"
    rows: list[dict[str, Any]] = []
    tts = None if mode == "draft" else _import_tts()
    if mode != "plan":
        NARRATION_DIR.mkdir(parents=True, exist_ok=True)
    for sc in plan["scenes"]:
        text = " ".join(str(sc["tts_text"]).split())
        row: dict[str, Any] = {"id": sc["id"], "mood": sc["mood"], "words": len(text.split())}
        if mode == "draft":
            wav = WORK / "vo_draft" / f"{sc['id']}_{sha(text)}.wav"
            wav.parent.mkdir(parents=True, exist_ok=True)
            engine = "draft_macos_say" if wav.exists() else _draft_voice(text, wav, wpm)
            row.update(wav=wav, dur=media_duration(wav), engine=engine)
        else:
            wav, dur, engine = tts.pre_synthesize_calm_narration(text, cache, scene_emotion=sc["mood"], cache_only=(mode == "plan"))
            if wav is None:
                if mode == "plan":
                    row.update(wav=None, dur=_estimate_vo_sec(text, wpm), engine="estimate")
                    rows.append(row)
                    continue
                raise BuildError(f"{sc['id']}: narration synthesis produced no audio")
            meta_path = Path(wav).with_suffix(".meta.json")
            meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
            row.update(
                wav=Path(wav), dur=float(dur), engine=engine, wpm=meta.get("wpm"), qlora_alpha=meta.get("qlora_alpha"),
                ref_set=meta.get("ref_set"), clarity_ratio=meta.get("clarity_ratio"), clarity_pass=meta.get("clarity_pass"),
            )
            if mode == "synth":
                log(f"{sc['id']}: {dur:5.2f}s  {engine}  clarity={meta.get('clarity_ratio')}")
                if not str(engine).startswith(prefix) and not allow_fallback_voice:
                    raise BuildError(
                        f"{sc['id']}: narration came from `{engine}`, not the local 1.10x Vishnu voice (`{prefix}*`). "
                        "Qwen3-TTS did not load or failed; fix that, or pass --allow-fallback-voice to accept it."
                    )
                shutil.copyfile(wav, NARRATION_DIR / f"{sc['id']}.wav")
        rows.append(row)
    if mode == "synth" and tts is not None:
        tts.release_storyteller_tts_cache()  # free the 1.7B model before FFmpeg takes over
    return rows


# ----------------------------------------------------------------------------------------------------------------------
# Timeline
# ----------------------------------------------------------------------------------------------------------------------
@dataclass
class Slot:
    idx: int
    scene: dict[str, Any]
    vo: dict[str, Any]
    lead: float
    dur: float      # full scene length, including the crossfade overlap into the next scene
    start: float    # where the scene begins on the final timeline

    @property
    def vo_start(self) -> float:
        return self.start + self.lead

    def at(self, frac: float) -> float:
        """Scene-local time for a fraction of the narration."""
        return self.lead + float(frac) * float(self.vo["dur"])


def build_timeline(plan: dict[str, Any], vo_rows: list[dict[str, Any]]) -> tuple[list[Slot], float]:
    r = plan["render"]
    fps, xf = float(r["fps"]), float(r["crossfade_sec"])
    slots: list[Slot] = []
    cursor = 0.0
    for i, (sc, vo) in enumerate(zip(plan["scenes"], vo_rows)):
        lead = float(sc.get("lead_in_sec", r["lead_in_sec"]))
        tail = float(sc.get("tail_sec", r["tail_sec"]))
        dur = round(round((lead + float(vo["dur"]) + tail) * fps) / fps, 4)
        slots.append(Slot(i, sc, vo, lead, dur, round(cursor, 4)))
        cursor += dur - xf
    return slots, round(cursor + xf, 4)


def print_timeline(slots: list[Slot], total: float) -> None:
    log(f"{'scene':9} {'start':>7} {'dur':>6} {'voice':>6}  {'engine':34} arc")
    for s in slots:
        log(f"{s.scene['id']:9} {s.start:7.2f} {s.dur:6.2f} {s.vo['dur']:6.2f}  {str(s.vo['engine'])[:34]:34} {s.scene['arc']}")
    log(f"total runtime {total:.2f}s = {int(total // 60)}:{total % 60:05.2f}")


# ----------------------------------------------------------------------------------------------------------------------
# Overlay art (Pillow)
# ----------------------------------------------------------------------------------------------------------------------
@functools.lru_cache(maxsize=None)
def font(px: int, weight: str = "Regular", mono: bool = False) -> Any:
    bold = weight in {"Semibold", "Bold", "Heavy", "Black"}
    specs: list[tuple[str, Optional[str], int]] = [
        ("/System/Library/Fonts/SFNSMono.ttf" if mono else "/System/Library/Fonts/SFNS.ttf", weight, 0),
    ]
    if mono:
        specs.append(("/System/Library/Fonts/Menlo.ttc", None, 1 if bold else 0))
    specs += [
        ("/System/Library/Fonts/HelveticaNeue.ttc", None, 1 if bold else 0),
        ("/System/Library/Fonts/Supplemental/Arial Bold.ttf" if bold else "/System/Library/Fonts/Supplemental/Arial.ttf", None, 0),
    ]
    for path, variation, index in specs:
        try:
            f = ImageFont.truetype(path, px, index=index)
        except OSError:
            continue
        if variation:
            try:
                f.set_variation_by_name(variation)
            except Exception:  # noqa: BLE001  (static font or unknown instance: keep the default weight)
                pass
        return f
    return ImageFont.load_default()


def wrap(text: str, f: Any, max_w: float) -> list[str]:
    lines: list[str] = []
    cur = ""
    for word in str(text).split():
        trial = f"{cur} {word}".strip()
        if cur and f.getlength(trial) > max_w:
            lines.append(cur)
            cur = word
        else:
            cur = trial
    if cur:
        lines.append(cur)
    return lines


def rrect_layer(size: tuple[int, int], box: list[float], radius: int, fill: tuple[int, ...],
                outline: Optional[tuple[int, ...]] = None, blur: float = 0.0) -> Image.Image:
    layer = Image.new("RGBA", size, (0, 0, 0, 0))
    ImageDraw.Draw(layer).rounded_rectangle(box, radius, fill=fill, outline=outline, width=1)
    return layer.filter(ImageFilter.GaussianBlur(blur)) if blur else layer


def glass_card(w: int, h: int, accent: tuple[int, int, int], *, bar: bool = True, radius: int = 22) -> Image.Image:
    """Dark frosted panel with a soft shadow, hairline border and an accent bar. Canvas is (w, h) + CARD_PAD margins."""
    p = CARD_PAD
    size = (w + 2 * p, h + 2 * p)
    img = rrect_layer(size, [p, p + 10, p + w, p + h + 10], radius, (0, 0, 0, 150), blur=14)
    img = Image.alpha_composite(img, rrect_layer(size, [p, p, p + w, p + h], radius, (12, 17, 29, 208), outline=(255, 255, 255, 48)))
    # Soft top-lit sheen: white that fades to nothing by mid-height, clipped to the card shape.
    mask = np.asarray(rrect_layer(size, [p + 1, p + 1, p + w - 1, p + h - 1], radius, (255, 255, 255, 255)).getchannel("A"), dtype=np.float32)
    ys = (np.arange(size[1], dtype=np.float32)[:, None] - p) / max(1.0, h * 0.55)
    sheen = (mask / 255.0 * 16.0 * np.clip(1.0 - ys, 0.0, 1.0) ** 2).astype(np.uint8)
    img = Image.alpha_composite(img, Image.merge("RGBA", (*[Image.new("L", size, 255)] * 3, Image.fromarray(sheen))))
    if bar:
        img = Image.alpha_composite(img, rrect_layer(size, [p, p + 20, p + 5, p + h - 20], 3, (*accent, 255)))
    return img


def shadowed_text_block(size: tuple[int, int], draw_fn: Any) -> Image.Image:
    """Run `draw_fn(draw, colour_override)` twice: once blurred in black as a legibility shadow, once for real."""
    shadow = Image.new("RGBA", size, (0, 0, 0, 0))
    draw_fn(ImageDraw.Draw(shadow), (0, 0, 0, 215))
    out = shadow.filter(ImageFilter.GaussianBlur(9))
    out = Image.alpha_composite(out, shadow.filter(ImageFilter.GaussianBlur(3)))
    top = Image.new("RGBA", size, (0, 0, 0, 0))
    draw_fn(ImageDraw.Draw(top), None)
    return Image.alpha_composite(out, top)


def draw_chrome(plan: dict[str, Any], slot: Slot, w: int, h: int) -> Image.Image:
    """Full-frame HUD: legibility gradients, brand mark, scene counter and the 10-step pipeline rail."""
    accent = ACCENTS[slot.scene["accent"]]
    ys = np.arange(h, dtype=np.float32)[:, None]
    top = 150.0 * np.clip(1.0 - ys / 230.0, 0.0, 1.0) ** 1.5
    bottom = 222.0 * np.clip((ys - 610.0) / (h - 610.0), 0.0, 1.0) ** 1.25
    alpha = np.repeat(np.clip(top + bottom, 0, 255).astype(np.uint8), w, axis=1)
    img = Image.merge("RGBA", (*[Image.new("L", (w, h), v) for v in (4, 6, 12)], Image.fromarray(alpha)))
    d = ImageDraw.Draw(img)

    d.rounded_rectangle([LEFT_X, 46, LEFT_X + 34, 80], 9, fill=(*accent, 255))
    d.ellipse([LEFT_X + 11, 57, LEFT_X + 23, 69], fill=(8, 11, 20, 255))
    brand_f = font(30, "Semibold")
    d.text((LEFT_X + 48, 44), "MomentIQ", font=brand_f, fill=(*WHITE, 255))
    d.text((LEFT_X + 48 + brand_f.getlength("MomentIQ") + 14, 49), "how it works", font=font(24, "Regular"), fill=(*WHITE, 150))
    counter = f"{slot.idx + 1:02d} / {len(plan['scenes']):02d}"
    cf = font(22, "Medium", mono=True)
    d.text((w - LEFT_X - cf.getlength(counter), 52), counter, font=cf, fill=(*WHITE, 150))

    labels = [str(x) for x in plan["rail_labels"]]
    x0, x1, y = 112, w - 112, 1008
    xs = [x0 + (x1 - x0) * i / (len(labels) - 1) for i in range(len(labels))]
    active = int(slot.scene.get("rail", slot.idx))
    d.line([x0, y, x1, y], fill=(255, 255, 255, 46), width=2)
    d.line([x0, y, xs[active], y], fill=(*accent, 210), width=3)
    lf, lf_on = font(17, "Medium"), font(17, "Bold")
    for i, (x, label) in enumerate(zip(xs, labels)):
        if i == active:
            glow = Image.new("RGBA", (w, h), (0, 0, 0, 0))
            ImageDraw.Draw(glow).ellipse([x - 20, y - 20, x + 20, y + 20], fill=(*accent, 120))
            img.alpha_composite(glow.filter(ImageFilter.GaussianBlur(9)))
            d = ImageDraw.Draw(img)
            d.ellipse([x - 9, y - 9, x + 9, y + 9], fill=(*accent, 255))
            d.ellipse([x - 3, y - 3, x + 3, y + 3], fill=(8, 11, 20, 255))
        elif i < active:
            d.ellipse([x - 6, y - 6, x + 6, y + 6], fill=(*accent, 220))
        else:
            d.ellipse([x - 6, y - 6, x + 6, y + 6], fill=(10, 14, 24, 255), outline=(255, 255, 255, 110), width=2)
        f_use = lf_on if i == active else lf
        colour = (*WHITE, 255) if i == active else (*WHITE, 150 if i < active else 105)
        d.text((x - f_use.getlength(label) / 2, y + 18), label, font=f_use, fill=colour)
    return img


def draw_scrim(w: int, h: int) -> Image.Image:
    """Full-frame dim that deepens under the right-hand callout column."""
    xs = np.arange(w, dtype=np.float32)[None, :]
    ramp = np.clip((xs - 900.0) / 420.0, 0.0, 1.0)
    alpha = 44.0 + 150.0 * (ramp * ramp * (3.0 - 2.0 * ramp))
    a = np.repeat(alpha.astype(np.uint8), h, axis=0)
    return Image.merge("RGBA", (*[Image.new("L", (w, h), v) for v in (4, 6, 12)], Image.fromarray(a)))


def draw_badge(scene: dict[str, Any]) -> Image.Image:
    accent = ACCENTS[scene["accent"]]
    kf, bf = font(21, "Bold"), font(21, "Semibold")
    kicker, badge = str(scene["kicker"]), str(scene["badge"])
    kw, bw = kf.getlength(kicker), bf.getlength(badge)
    h = 44
    w = int(18 + kw + 18 + 16 + bw + 22)
    img = glass_card(w, h, accent, bar=False, radius=22)
    p = CARD_PAD
    img = Image.alpha_composite(img, rrect_layer(img.size, [p + 4, p + 4, p + 18 + kw + 18 - 4, p + h - 4], 18, (*accent, 255)))
    d = ImageDraw.Draw(img)
    d.text((p + 18, p + 9), kicker, font=kf, fill=(8, 11, 20, 255))
    d.text((p + 18 + kw + 18 + 12, p + 9), badge, font=bf, fill=(*WHITE, 240))
    return img


def draw_headline(scene: dict[str, Any], max_w: int = 1060) -> Image.Image:
    accent = ACCENTS[scene["accent"]]
    hf, sf = font(62, "Bold"), font(30, "Regular")
    h_lines = wrap(scene["headline"], hf, max_w)
    s_lines = wrap(scene.get("subline", ""), sf, max_w)
    pad = 30
    height = pad * 2 + len(h_lines) * 74 + (16 + len(s_lines) * 40 if s_lines else 0)

    def paint(d: ImageDraw.ImageDraw, override: Optional[tuple[int, ...]]) -> None:
        y = pad
        for line in h_lines:
            d.text((pad, y), line, font=hf, fill=override or (*WHITE, 255))
            y += 74
        if s_lines:
            y += 16
            if override is None:
                d.rounded_rectangle([pad, y + 6, pad + 4, y + len(s_lines) * 40 - 8], 2, fill=(*accent, 255))
            for line in s_lines:
                d.text((pad + 18, y), line, font=sf, fill=override or (*WHITE, 225))
                y += 40

    return shadowed_text_block((max_w + pad * 2, height), paint)


def draw_callout(co: dict[str, Any], accent: tuple[int, int, int], w: int = CALLOUT_W) -> Image.Image:
    tag_f, title_f, det_f = font(20, "Medium", mono=True), font(31, "Semibold"), font(23, "Regular")
    inner = w - 30 - 26
    title_lines = wrap(co["title"], title_f, inner)
    det_lines = wrap(co.get("detail", ""), det_f, inner)
    tag = str(co.get("tag", ""))
    h = 18 + (32 + 10 if tag else 0) + len(title_lines) * 40 + (4 + len(det_lines) * 31 if det_lines else 0) + 18
    img = glass_card(w, h, accent)
    p = CARD_PAD
    x, y = p + 30, p + 18
    if tag:
        tw = tag_f.getlength(tag)
        img = Image.alpha_composite(img, rrect_layer(img.size, [x, y, x + tw + 24, y + 32], 10, (*accent, 40)))
        ImageDraw.Draw(img).text((x + 12, y + 4), tag, font=tag_f, fill=(*accent, 255))
        y += 42
    d = ImageDraw.Draw(img)
    for line in title_lines:
        d.text((x, y), line, font=title_f, fill=(*WHITE, 255))
        y += 40
    y += 4
    for line in det_lines:
        d.text((x, y), line, font=det_f, fill=(*WHITE, 190))
        y += 31
    return img


def _stat_text(stat: dict[str, Any], value: float) -> str:
    kind = stat.get("kind", "number")
    if kind == "static":
        return str(stat["text"])
    if kind == "mmss":
        return f"{int(value // 60)}:{int(value % 60):02d}"
    return f"{value:.{int(stat.get('decimals', 0))}f}"


def draw_stat_frames(stat: dict[str, Any], accent: tuple[int, int, int], out_dir: Path, fps: int) -> tuple[Path, bool]:
    """Big-number card. Count-up kinds return a printf pattern (image sequence); `static` returns one PNG."""
    out_dir.mkdir(parents=True, exist_ok=True)
    w, h = 700, 232
    num_f, unit_f, lab_f = font(128, "Heavy"), font(48, "Semibold"), font(25, "Regular")
    final = _stat_text(stat, float(stat.get("to", 0.0)))
    unit_x = CARD_PAD + 38 + num_f.getlength(final) + 20

    def frame(text: str, opacity: float) -> Image.Image:
        img = glass_card(w, h, accent)
        d = ImageDraw.Draw(img)
        d.text((CARD_PAD + 38, CARD_PAD + 16), text, font=num_f, fill=(*WHITE, 255))
        if stat.get("unit"):
            d.text((unit_x, CARD_PAD + 92), str(stat["unit"]), font=unit_f, fill=(*accent, 255))
        d.text((CARD_PAD + 40, CARD_PAD + 174), str(stat.get("label", "")), font=lab_f, fill=(*WHITE, 190))
        if opacity < 1.0:
            img.putalpha(img.getchannel("A").point(lambda a: int(a * opacity)))
        return img

    if stat.get("kind", "number") == "static":
        path = out_dir / "stat.png"
        frame(final, 1.0).save(path)
        return path, False
    n = int(round(1.3 * fps))
    lo, hi = float(stat.get("from", 0.0)), float(stat["to"])
    for i in range(n):
        prog = 1.0 - (1.0 - i / (n - 1)) ** 3  # ease-out cubic
        frame(_stat_text(stat, lo + (hi - lo) * prog), min(1.0, (i + 1) / 8.0)).save(out_dir / f"stat_{i:03d}.png")
    return out_dir / "stat_%03d.png", True


def draw_fallback_panel(scene: dict[str, Any], w: int = 1010) -> Image.Image:
    accent = ACCENTS[scene["accent"]]
    tag_f, body_f = font(19, "Medium", mono=True), font(24, "Regular")
    lines = wrap(scene["veo"].get("visual_intent", ""), body_f, w - 64)[:3]
    h = 18 + 30 + len(lines) * 32 + 18
    img = glass_card(w, h, accent)
    d = ImageDraw.Draw(img)
    d.text((CARD_PAD + 30, CARD_PAD + 16), f"ANIMATIC PLATE · veo_clips/{scene['id']}.mp4 not generated yet", font=tag_f, fill=(*accent, 255))
    y = CARD_PAD + 50
    for line in lines:
        d.text((CARD_PAD + 30, y), line, font=body_f, fill=(*WHITE, 200))
        y += 32
    return img


def draw_orb(accent: tuple[int, int, int], size: int = 1200) -> Image.Image:
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    r = np.hypot(xx - size / 2, yy - size / 2) / (size / 2)
    alpha = (72.0 * np.clip(1.0 - r, 0.0, 1.0) ** 2.2).astype(np.uint8)
    return Image.merge("RGBA", (*[Image.new("L", (size, size), v) for v in accent], Image.fromarray(alpha)))


# ----------------------------------------------------------------------------------------------------------------------
# Scene rendering (FFmpeg)
# ----------------------------------------------------------------------------------------------------------------------
@dataclass
class Element:
    path: Path
    x: float
    y: float
    t_in: float = 0.0
    slide: str = "none"          # up | left | none
    fade: float = 0.4            # 0 = present from the first frame
    sequence: bool = False       # image sequence (stat count-up): starts at t_in, holds its last frame
    x_expr: Optional[str] = None
    y_expr: Optional[str] = None

    def position(self) -> tuple[str, str]:
        ease = f"pow(1-clip((t-{self.t_in:.3f})/0.55,0,1),3)"
        x = self.x_expr or (f"{self.x:.1f}-40*{ease}" if self.slide == "left" else f"{self.x:.1f}")
        y = self.y_expr or (f"{self.y:.1f}+26*{ease}" if self.slide == "up" else f"{self.y:.1f}")
        return x, y


@dataclass
class Plate:
    input_args: list[str]
    chain: str
    source: str                  # veo | fallback
    detail: str
    key: str = ""
    extra: list[Element] = field(default_factory=list)


@functools.lru_cache(maxsize=1)
def video_encoder() -> str:
    listing = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True).stdout
    if "h264_videotoolbox" in listing:
        return "h264_videotoolbox"
    log("WARNING: h264_videotoolbox is unavailable; falling back to libx264")
    return "libx264"


def encode_args(bitrate: str) -> list[str]:
    if video_encoder() == "h264_videotoolbox":
        return ["-c:v", "h264_videotoolbox", "-b:v", bitrate, "-profile:v", "high", "-allow_sw", "1", "-pix_fmt", "yuv420p"]
    return ["-c:v", "libx264", "-preset", "medium", "-b:v", bitrate, "-pix_fmt", "yuv420p"]


def prepare_plate(slot: Slot, plan: dict[str, Any]) -> Plate:
    r = plan["render"]
    w, h, fps = int(r["width"]), int(r["height"]), int(r["fps"])
    scene, dur = slot.scene, slot.dur
    clip = VEO_DIR / f"{scene['id']}.mp4"
    accent = ACCENTS[scene["accent"]]
    if not clip.exists():
        dark = "0x%02X%02X%02X" % tuple(int(c * 0.20) for c in accent)
        src = (
            f"gradients=s={w}x{h}:r={fps}:d={dur:.3f}:c0=0x05070D:c1={dark}:c2=0x0A1226:c3=0x140C2B:"
            f"n=4:speed=0.006:type=linear:seed={slot.idx + 7}"
        )
        chain = "drawgrid=w=120:h=120:t=1:c=white@0.035,noise=alls=3:allf=t,format=yuv420p"
        art = WORK / "art" / scene["id"]
        art.mkdir(parents=True, exist_ok=True)
        orb = art / "orb.png"
        draw_orb(accent).save(orb)
        extra = [Element(orb, 0, 0, fade=0.0, x_expr=f"-120+180*sin(t/3.1+{slot.idx})", y_expr=f"-160+110*cos(t/4.3+{slot.idx})")]
        if r.get("fallback_show_pending_tag", True):
            panel = art / "fallback_panel.png"
            draw_fallback_panel(scene).save(panel)
            extra.append(Element(panel, LEFT_X - CARD_PAD, 590 - CARD_PAD, t_in=0.9, slide="up"))
        return Plate(["-f", "lavfi", "-i", src], chain, "fallback", "animated fallback card", key="fallback", extra=extra)

    speed = float(r.get("veo_speed", 1.0))
    info = probe(clip)
    clip_len = float(info["format"]["duration"]) / speed
    mode = str(scene["veo"].get("extend", "pingpong"))
    if clip_len >= dur:
        mode = "trim"
    elif mode == "pingpong" and clip_len > MAX_REVERSE_SEC:
        mode = "hold"
    st = clip.stat()
    key = sha(str(clip), st.st_size, int(st.st_mtime), speed, bool(r.get("motion_interpolation")), mode, w, h, fps, VERSION)
    norm = WORK / "plates" / f"{scene['id']}_{mode}_{key}.mp4"
    if not norm.exists():
        norm.parent.mkdir(parents=True, exist_ok=True)
        for stale in norm.parent.glob(f"{scene['id']}_*.mp4"):
            stale.unlink()
        to_fps = f"minterpolate=fps={fps}:mi_mode=mci:mc_mode=aobmc:vsbmf=1" if r.get("motion_interpolation") else f"fps={fps}"
        base = (
            f"[0:v]setpts=PTS/{speed},{to_fps},scale={w}:{h}:force_original_aspect_ratio=increase:flags=lanczos,"
            f"crop={w}:{h},setsar=1,format=yuv420p"
        )
        graph = f"{base},split[f][r0];[r0]reverse[r];[f][r]concat=n=2:v=1:a=0[v]" if mode == "pingpong" else f"{base}[v]"
        ffmpeg(["-i", clip, "-an", "-filter_complex", graph, "-map", "[v]", "-r", fps, *encode_args("30M"), norm], f"normalize {clip.name}")
    if mode == "pingpong":
        return Plate(["-stream_loop", "-1", "-i", str(norm)], f"setpts=PTS-STARTPTS,fps={fps},format=yuv420p", "veo", "ping-pong loop", key)
    if mode == "hold":
        return Plate(["-i", str(norm)], f"tpad=stop_mode=clone:stop_duration={dur:.3f},fps={fps},format=yuv420p", "veo", "play once, hold last frame", key)
    return Plate(["-i", str(norm)], f"fps={fps},format=yuv420p", "veo", "trimmed to scene length", key)


def build_elements(slot: Slot, plan: dict[str, Any], plate: Plate) -> list[Element]:
    r = plan["render"]
    w, h, fps = int(r["width"]), int(r["height"]), int(r["fps"])
    scene = slot.scene
    accent = ACCENTS[scene["accent"]]
    art = WORK / "art" / scene["id"]
    art.mkdir(parents=True, exist_ok=True)

    def save(img: Image.Image, name: str) -> Path:
        path = art / name
        img.save(path)
        return path

    callouts = list(scene.get("callouts") or [])
    els: list[Element] = list(plate.extra[:1])  # the fallback glow sits under everything
    if callouts:
        first = min(slot.at(c["at"]) for c in callouts)
        els.append(Element(save(draw_scrim(w, h), "scrim.png"), 0, 0, t_in=max(0.0, first - 0.3), fade=0.6))
    els.append(Element(save(draw_chrome(plan, slot, w, h), "chrome.png"), 0, 0, fade=0.0))
    els += plate.extra[1:]
    els.append(Element(save(draw_badge(scene), "badge.png"), LEFT_X - CARD_PAD, 112 - CARD_PAD, t_in=0.25, slide="left"))

    headline = draw_headline(scene)
    head_t = slot.at(scene["headline_at"]) if "headline_at" in scene else 0.55
    els.append(Element(save(headline, "headline.png"), LEFT_X - 30, 968 - headline.height, t_in=head_t, slide="up", fade=0.5))

    if scene.get("stat"):
        path, is_seq = draw_stat_frames(scene["stat"], accent, art / "stat", fps)
        els.append(Element(path, LEFT_X - CARD_PAD, 286 - CARD_PAD, t_in=slot.at(scene["stat"]["at"]), slide="up", sequence=is_seq))

    y = CALLOUT_TOP
    for i, co in enumerate(sorted(callouts, key=lambda c: float(c["at"]))):
        card = draw_callout(co, accent)
        els.append(Element(save(card, f"callout_{i}.png"), w - LEFT_X - CALLOUT_W - CARD_PAD, y - CARD_PAD, t_in=slot.at(co["at"]), slide="up"))
        y += card.height - 2 * CARD_PAD + CALLOUT_GAP
    if y - CALLOUT_GAP > 968:
        log(f"WARNING {scene['id']}: callout column is {y - CALLOUT_GAP:.0f}px tall and overlaps the pipeline rail; shorten the copy")
    return els


def render_scene(slot: Slot, plan: dict[str, Any], *, force: bool = False) -> tuple[Path, Plate]:
    r = plan["render"]
    fps = int(r["fps"])
    plate = prepare_plate(slot, plan)
    out = WORK / "scenes" / f"{slot.scene['id']}.mp4"
    key_file = out.with_suffix(".key")
    key = sha(VERSION, slot.scene, round(slot.dur, 4), round(slot.lead, 4), round(float(slot.vo["dur"]), 3), plate.source, plate.key,
              plan["render"], plan["rail_labels"], video_encoder())
    if not force and out.exists() and key_file.exists() and key_file.read_text() == key:
        log(f"{slot.scene['id']}: cached ({plate.source}: {plate.detail})")
        return out, plate

    elements = build_elements(slot, plan, plate)
    args: list[Any] = [*plate.input_args]
    graph = [f"[0:v]{plate.chain}[bg0]"]
    for k, el in enumerate(elements, start=1):
        if el.sequence:
            args += ["-framerate", fps, "-i", el.path]
            chain = f"format=rgba,setpts=PTS+{el.t_in:.3f}/TB"
        else:
            args += ["-loop", "1", "-framerate", fps, "-t", f"{slot.dur:.3f}", "-i", el.path]
            chain = "format=rgba" + (f",fade=t=in:st={el.t_in:.3f}:d={el.fade}:alpha=1" if el.fade > 0 else "")
        x, y = el.position()
        graph.append(f"[{k}:v]{chain}[e{k}]")
        graph.append(f"[bg{k - 1}][e{k}]overlay=x='{x}':y='{y}':eval=frame:eof_action=repeat:format=auto[bg{k}]")
    graph.append(f"[bg{len(elements)}]format=yuv420p[v]")
    out.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg(
        [*args, "-filter_complex", ";".join(graph), "-map", "[v]", "-t", f"{slot.dur:.3f}", "-r", fps, "-an",
         *encode_args(str(r["scene_bitrate"])), out],
        f"render {slot.scene['id']}",
    )
    key_file.write_text(key)
    log(f"{slot.scene['id']}: rendered {slot.dur:.2f}s ({plate.source}: {plate.detail})")
    return out, plate


# ----------------------------------------------------------------------------------------------------------------------
# Audio
# ----------------------------------------------------------------------------------------------------------------------
def synth_bgm(path: Path, dur: float, bpm: float = 112.0, sr: int = 48000) -> Path:
    """Procedural upbeat bed (pad + plucked arpeggio + soft kick + hat) used only when no BGM file exists."""
    n = int((dur + 2.0) * sr)
    out = np.zeros(n, dtype=np.float32)
    beat = 60.0 / bpm
    chords = [(57, 60, 64), (53, 57, 60), (48, 52, 55), (55, 59, 62)]  # Am F C G

    def hz(midi: float) -> float:
        return 440.0 * 2.0 ** ((midi - 69) / 12.0)

    def add(start: float, sig: np.ndarray) -> None:
        i = int(start * sr)
        if i < n:
            out[i:i + len(sig)] += sig[: n - i]

    rng = np.random.default_rng(7)
    for b in range(int(dur / (4 * beat)) + 2):
        chord = chords[b % 4]
        t = np.arange(int(4 * beat * sr)) / sr
        env = np.sin(np.pi * t / t[-1]) ** 0.6
        add(b * 4 * beat, sum(0.035 * np.sin(2 * np.pi * hz(m - 12) * t) for m in chord).astype(np.float32) * env)
        for step in range(8):
            tt = np.arange(int(0.42 * sr)) / sr
            f0 = hz(chord[step % 3] + (12 if step % 4 != 3 else 19))
            pluck = (np.sin(2 * np.pi * f0 * tt) + 0.3 * np.sin(4 * np.pi * f0 * tt)) * np.exp(-tt / 0.14) * 0.085
            add(b * 4 * beat + step * beat / 2, pluck.astype(np.float32))
        for k in range(4):
            tk = np.arange(int(0.28 * sr)) / sr
            kick = np.sin(2 * np.pi * (46 * tk + 5.5 * (1 - np.exp(-tk / 0.035)))) * np.exp(-tk / 0.11) * 0.30
            add(b * 4 * beat + k * beat, kick.astype(np.float32))
            th = np.arange(int(0.05 * sr)) / sr
            add(b * 4 * beat + k * beat + beat / 2, (rng.standard_normal(len(th)) * np.exp(-th / 0.012) * 0.03).astype(np.float32))
    pcm = (np.clip(out / max(1e-6, float(np.max(np.abs(out)))) * 0.7, -1, 1) * 32767).astype(np.int16)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(np.repeat(pcm[:, None], 2, axis=1).tobytes())
    return path


def resolve_bgm(plan: dict[str, Any], total: float) -> tuple[Path, str]:
    if BGM_DIR.is_dir():
        for p in sorted(BGM_DIR.iterdir()):
            if p.suffix.lower() in {".wav", ".mp3", ".m4a", ".flac", ".aif", ".aiff", ".ogg", ".opus"}:
                return p, f"user override: bgm/{p.name}"
    for cand in plan["audio"]["bgm"].get("candidates") or []:
        p = Path(cand)
        p = p if p.is_absolute() else REPO_ROOT / p
        if p.exists():
            return p, f"library: {cand}"
    return synth_bgm(WORK / "audio" / "procedural_bgm.wav", total), "procedural 112 BPM bed (no BGM file found)"


def measure_loudness(path: Path, *, start: float = 0.0, dur: Optional[float] = None, target: float = -14.0, tp: float = -1.5) -> dict[str, float]:
    """EBU R128 measurement via `loudnorm` (pass 1). Keys: input_i, input_tp, input_lra, input_thresh, target_offset."""
    args: list[Any] = ["ffmpeg", "-hide_banner", "-nostdin", "-ss", f"{start:.3f}"]
    if dur:
        args += ["-t", f"{dur:.3f}"]
    args += ["-i", path, "-vn", "-af", f"loudnorm=I={target}:TP={tp}:LRA=11:print_format=json", "-f", "null", "-"]
    res = run(args, f"loudness measurement of {path.name}")
    blocks = re.findall(r"\{[^{}]*\"input_i\"[^{}]*\}", res.stderr)
    if not blocks:
        raise BuildError(f"could not parse loudnorm output for {path.name}")
    return {k: float(v) for k, v in json.loads(blocks[-1]).items() if k != "normalization_type"}


def build_audio(slots: list[Slot], total: float, plan: dict[str, Any]) -> tuple[Path, dict[str, Any]]:
    a = plan["audio"]
    bgm_cfg = a["bgm"]
    target, tp = float(a["target_lufs"]), float(a["true_peak_dbtp"])
    out_dir = WORK / "audio"
    out_dir.mkdir(parents=True, exist_ok=True)
    bgm, bgm_desc = resolve_bgm(plan, total)
    entry = float(bgm_cfg.get("entry_sec", 0.0))
    bgm_lufs = measure_loudness(bgm, start=entry, dur=min(90.0, media_duration(bgm) - entry))["input_i"]
    bgm_gain = float(bgm_cfg["bed_lufs"]) - bgm_lufs
    fmt = "aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo"

    args: list[Any] = []
    graph: list[str] = []
    for i, s in enumerate(slots):
        args += ["-i", s.vo["wav"]]
        ms = int(round(s.vo_start * 1000))
        graph.append(
            f"[{i}:a]{fmt},highpass=f=70,acompressor=threshold=-20dB:ratio=2:attack=20:release=250:makeup=1.4,"
            f"afade=t=in:d=0.04,adelay={ms}|{ms}[v{i}]"
        )
    n = len(slots)
    graph.append(
        "".join(f"[v{i}]" for i in range(n))
        + f"amix=inputs={n}:normalize=0:dropout_transition=0,apad=whole_dur={total:.3f},atrim=0:{total:.3f},asplit=2[vox][sc]"
    )
    args += ["-stream_loop", "-1", "-i", bgm]
    graph.append(
        f"[{n}:a]atrim=start={entry:.3f},asetpts=PTS-STARTPTS,{fmt},volume={bgm_gain:.2f}dB,atrim=0:{total:.3f},"
        f"afade=t=in:d=1.0,afade=t=out:st={max(0.0, total - 2.4):.3f}:d=2.4[m]"
    )
    # Guard order matters: music first, sidechain key second (same convention as vidx.m05_audio.audio).
    graph.append(
        f"[m][sc]sidechaincompress=threshold={bgm_cfg['duck_threshold']}:ratio={bgm_cfg['duck_ratio']}:"
        f"attack={bgm_cfg['duck_attack_ms']}:release={bgm_cfg['duck_release_ms']}[md]"
    )
    mix_inputs = "[vox][md]"
    cuts = [s.start for s in slots[1:]]
    if a.get("whoosh", True) and cuts:
        args += ["-f", "lavfi", "-i", "anoisesrc=d=0.7:c=pink:a=0.6:r=48000"]
        graph.append(
            f"[{n + 1}:a]{fmt},highpass=f=400,lowpass=f=6000,afade=t=in:d=0.38:curve=qua,afade=t=out:st=0.38:d=0.32,"
            f"volume=-21dB,asplit={len(cuts)}" + "".join(f"[w{j}]" for j in range(len(cuts)))
        )
        for j, t in enumerate(cuts):
            ms = max(0, int(round((t - 0.15) * 1000)))
            graph.append(f"[w{j}]adelay={ms}|{ms}[wd{j}]")
        graph.append("".join(f"[wd{j}]" for j in range(len(cuts))) + f"amix=inputs={len(cuts)}:normalize=0:dropout_transition=0[sfx]")
        mix_inputs += "[sfx]"
    graph.append(f"{mix_inputs}amix=inputs={mix_inputs.count('[')}:normalize=0:dropout_transition=0,atrim=0:{total:.3f}[mix]")

    premaster = out_dir / "premaster.wav"
    ffmpeg([*args, "-filter_complex", ";".join(graph), "-map", "[mix]", "-ar", "48000", "-c:a", "pcm_s24le", premaster], "audio mix")

    m1 = measure_loudness(premaster, target=target, tp=tp)
    master = out_dir / "master.wav"
    ffmpeg(
        ["-i", premaster, "-af",
         f"loudnorm=I={target}:TP={tp}:LRA=11:measured_I={m1['input_i']}:measured_TP={m1['input_tp']}:"
         f"measured_LRA={m1['input_lra']}:measured_thresh={m1['input_thresh']}:offset={m1['target_offset']}:linear=true",
         "-ar", "48000", "-c:a", "pcm_s24le", master],
        "loudnorm pass 2",
    )
    m2 = measure_loudness(master, target=target, tp=tp)
    trim = target - m2["input_i"]
    if abs(trim) > 0.2 and m2["input_tp"] + trim <= tp + 0.3:  # small static correction when pass 2 lands off target
        trimmed = out_dir / "master_trimmed.wav"
        ffmpeg(["-i", master, "-af", f"volume={trim:.2f}dB", "-ar", "48000", "-c:a", "pcm_s24le", trimmed], "loudness trim")
        trimmed.replace(master)
        m2 = measure_loudness(master, target=target, tp=tp)
    log(f"audio master: {m2['input_i']:.2f} LUFS, {m2['input_tp']:.2f} dBTP (BGM {bgm_desc}, gain {bgm_gain:+.1f} dB)")
    return master, {"bgm": bgm_desc, "bgm_gain_db": round(bgm_gain, 2), "premaster_lufs": m1["input_i"],
                    "master_lufs": m2["input_i"], "master_true_peak_dbtp": m2["input_tp"]}


# ----------------------------------------------------------------------------------------------------------------------
# Final assembly, captions, QA
# ----------------------------------------------------------------------------------------------------------------------
def assemble_final(scene_files: list[Path], slots: list[Slot], total: float, master: Path, plan: dict[str, Any], out: Path) -> None:
    r = plan["render"]
    fps, xf = int(r["fps"]), float(r["crossfade_sec"])
    args: list[Any] = []
    graph: list[str] = []
    for i, f in enumerate(scene_files):
        args += ["-i", f]
        graph.append(f"[{i}:v]settb=AVTB,fps={fps},format=yuv420p,setsar=1[s{i}]")
    prev = "s0"
    for k in range(1, len(scene_files)):
        graph.append(f"[{prev}][s{k}]xfade=transition=fade:duration={xf}:offset={slots[k].start:.4f}[x{k}]")
        prev = f"x{k}"
    graph.append(f"[{prev}]fade=t=in:st=0:d=0.5,fade=t=out:st={total - 0.9:.3f}:d=0.9[v]")
    args += ["-i", master]
    ffmpeg(
        [*args, "-filter_complex", ";".join(graph), "-map", "[v]", "-map", f"{len(scene_files)}:a", "-t", f"{total:.3f}", "-r", fps,
         *encode_args(str(r["final_bitrate"])), "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
         "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-movflags", "+faststart", out],
        "final assembly",
    )


def _srt_time(t: float) -> str:
    ms = int(round(t * 1000))
    return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"


def write_srt(slots: list[Slot], out: Path) -> None:
    """Sentence-level captions; each sentence gets a share of its scene's narration proportional to its word count."""
    cues: list[str] = []
    for s in slots:
        sentences = [x.strip() for x in re.split(r"(?<=[.!?])\s+", " ".join(str(s.scene["narration"]).split())) if x.strip()]
        weights = [max(1, len(x.split())) for x in sentences]
        t = s.vo_start
        for sent, wgt in zip(sentences, weights):
            span = float(s.vo["dur"]) * wgt / sum(weights)
            cues.append(f"{len(cues) + 1}\n{_srt_time(t)} --> {_srt_time(t + span - 0.04)}\n{sent}\n")
            t += span
    out.write_text("\n".join(cues), encoding="utf-8")


def run_qa(out: Path, total: float, plan: dict[str, Any], vo_rows: list[dict[str, Any]], plates: list[Plate], *,
           final: bool, require_veo: bool, allow_fallback_voice: bool) -> tuple[dict[str, Any], list[str]]:
    r, a = plan["render"], plan["audio"]
    info = probe(out)
    v = next(s for s in info["streams"] if s["codec_type"] == "video")
    au = next((s for s in info["streams"] if s["codec_type"] == "audio"), None)
    dur = float(info["format"]["duration"])
    loud = measure_loudness(out, target=float(a["target_lufs"]), tp=float(a["true_peak_dbtp"]))
    lo, hi = (float(x) for x in plan["runtime_window_sec"])
    prefix = str(plan.get("voice", {}).get("required_engine_prefix", ""))
    fallback_scenes = [row["id"] for row, p in zip(vo_rows, plates) if p.source != "veo"]
    off_voice = [row["id"] for row in vo_rows if not str(row["engine"]).startswith(prefix)]
    num, den = (int(x) for x in v["r_frame_rate"].split("/"))
    failures: list[str] = []
    if (v["codec_name"], int(v["width"]), int(v["height"])) != ("h264", int(r["width"]), int(r["height"])):
        failures.append(f"video is {v['codec_name']} {v['width']}x{v['height']}, expected h264 {r['width']}x{r['height']}")
    if abs(num / den - float(r["fps"])) > 0.01:
        failures.append(f"frame rate {num}/{den}, expected {r['fps']}")
    if au is None:
        failures.append("no audio stream")
    if abs(dur - total) > 0.25:
        failures.append(f"duration {dur:.2f}s differs from the timeline {total:.2f}s")
    if abs(loud["input_i"] - float(a["target_lufs"])) > float(a["lufs_tolerance"]):
        failures.append(f"loudness {loud['input_i']:.2f} LUFS is outside {a['target_lufs']} +/- {a['lufs_tolerance']}")
    if loud["input_tp"] > -0.5:
        failures.append(f"true peak {loud['input_tp']:.2f} dBTP is above -0.5")
    if final and not lo <= dur <= hi:
        failures.append(f"runtime {dur:.1f}s is outside the {lo:.0f}-{hi:.0f}s window")
    if final and off_voice and not allow_fallback_voice:
        failures.append(f"narration not in the 1.10x Vishnu voice for: {', '.join(off_voice)}")
    if require_veo and fallback_scenes:
        failures.append(f"--require-veo: fallback cards used for {', '.join(fallback_scenes)}")
    report = {
        "output": str(out), "final": final, "version": VERSION, "duration_sec": round(dur, 3), "runtime": f"{int(dur // 60)}:{dur % 60:04.1f}",
        "video": {"codec": v["codec_name"], "width": v["width"], "height": v["height"], "fps": f"{num}/{den}", "encoder": video_encoder()},
        "integrated_lufs": loud["input_i"], "true_peak_dbtp": loud["input_tp"], "size_mb": round(out.stat().st_size / 1e6, 1),
        "veo_scenes": [row["id"] for row, p in zip(vo_rows, plates) if p.source == "veo"], "fallback_scenes": fallback_scenes,
        "narration": [{k: (str(val) if isinstance(val, Path) else val) for k, val in row.items()} for row in vo_rows],
        "gates_passed": not failures, "failures": failures,
    }
    return report, failures


# ----------------------------------------------------------------------------------------------------------------------
def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--vo", choices=("synth", "draft"), default="synth", help="synth = local 1.10x Vishnu Qwen3-TTS (default); draft = macOS `say`")
    ap.add_argument("--plan-only", action="store_true", help="print the timeline from cached narration or WPM estimates; render nothing")
    ap.add_argument("--export-prompts", action="store_true", help="write veo_prompts.md (the 10 full Google Flow prompts) and exit")
    ap.add_argument("--require-veo", action="store_true", help="fail if any scene would use a fallback card")
    ap.add_argument("--allow-fallback-voice", action="store_true", help="accept narration from a non-Vishnu fallback engine")
    ap.add_argument("--force", action="store_true", help="re-render every scene even if its cache key matches")
    args = ap.parse_args(argv)

    try:
        plan = load_plan()
        if args.export_prompts:
            log(f"wrote {export_prompts(plan)}")
            return 0
        removed = zero_cost_env(plan)
        log(f"zero-cost environment: removed {removed or 'no'} paid API key(s); engine={os.environ['VIDX_TTS_ENGINE']} {os.environ['VIDX_CREATOR_SPEED']}")
        missing = [sc["id"] for sc in plan["scenes"] if not (VEO_DIR / f"{sc['id']}.mp4").exists()]
        if args.require_veo and missing:
            raise BuildError(f"--require-veo: missing veo_clips for {', '.join(missing)}")

        vo_rows = narrate(plan, "plan" if args.plan_only else args.vo, allow_fallback_voice=args.allow_fallback_voice)
        slots, total = build_timeline(plan, vo_rows)
        print_timeline(slots, total)
        if args.plan_only:
            log(f"Veo plates present: {len(plan['scenes']) - len(missing)}/10" + (f" (fallback cards for {', '.join(missing)})" if missing else ""))
            return 0

        if free_gib() < MIN_FREE_GIB:
            raise BuildError(f"only {free_gib():.1f} GiB free; the build keeps the {MIN_FREE_GIB:.0f} GiB SSD floor")
        final_build = args.vo == "synth"
        stem = Path(plan["output"]).stem
        out = HERE / (plan["output"] if final_build else f"{stem}_DRAFT.mp4")

        rendered = [render_scene(s, plan, force=args.force) for s in slots]
        scene_files, plates = [x[0] for x in rendered], [x[1] for x in rendered]
        master, audio_report = build_audio(slots, total, plan)
        assemble_final(scene_files, slots, total, master, plan, out)
        write_srt(slots, out.with_suffix(".srt"))
        report, failures = run_qa(out, total, plan, vo_rows, plates, final=final_build, require_veo=args.require_veo,
                                  allow_fallback_voice=args.allow_fallback_voice)
        report["audio"] = audio_report
        (REPORT_JSON if final_build else HERE / "build_report_DRAFT.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        log(f"{out.name}: {report['runtime']} · {report['integrated_lufs']:.2f} LUFS · {report['size_mb']} MB · "
            f"Veo plates {len(report['veo_scenes'])}/10")
        if report["fallback_scenes"]:
            log(f"NOTE: fallback cards still used for {', '.join(report['fallback_scenes'])}")
        if failures:
            raise BuildError("QA gates failed:\n  - " + "\n  - ".join(failures))
    except BuildError as exc:
        log(f"FAIL-CLOSED: {exc}")
        return 2
    log("done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
