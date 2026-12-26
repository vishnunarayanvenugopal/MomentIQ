#!/usr/bin/env python3
"""MomentIQ technical explainer v2 stitcher: narration -> metaphor-then-proof scenes -> presenter layer -> 1080p MP4 ($0.00).

Everything is driven by ``explainer_plan.yaml`` in this folder (narration, overlay copy, Veo prompts, proof inserts,
presenter choreography, settings).  Run it with the repo interpreter (no `uv run`):

    PY="env PYTHONDONTWRITEBYTECODE=1 .venv/bin/python"
    $PY projects/momentiq_tech_explainer/assemble_explainer.py --lint                 # schema + layout + brand lint
    $PY projects/momentiq_tech_explainer/assemble_explainer.py --plan-only            # frozen timeline table
    $PY projects/momentiq_tech_explainer/assemble_explainer.py --layout-debug         # work/layout_debug/scene_NN.png
    $PY projects/momentiq_tech_explainer/assemble_explainer.py --export-prompts       # veo_prompts.md (tiered)
    $PY projects/momentiq_tech_explainer/assemble_explainer.py --status               # which Track A/B inputs are ready
    $PY projects/momentiq_tech_explainer/assemble_explainer.py --vo draft --allow-stubs   # stub smoke build -> *_DRAFT.mp4
    $PY projects/momentiq_tech_explainer/assemble_explainer.py --integrate            # real presenter + inserts, final

Pipeline
--------
1. **Narration**  FROZEN.  ``narration/scene_NN.wav`` (sha256-checked against the v1 table) is the only voice track; the
   local Qwen3-TTS is imported only if those files are missing, and any hash drift stops the build, because the presenter
   lip-sync was computed from exactly these bytes.  ``--vo draft`` uses macOS ``say`` and writes ``*_DRAFT.mp4``.
2. **Timeline**   each scene lasts ``lead_in + narration + tail``; scenes overlap by the crossfade (checked against the
   frozen 186.9332 s table).
3. **Scenes**     metaphor, then proof: the Veo plate plays sharp for Act A (>= 3 s), then blurs and dims while rounded
   proof windows play the diagrams / real footage / real pipeline output from ``inserts/out``.  Pillow draws the HUD,
   badge, headline, stat counter, callouts and window chrome; FFmpeg animates them (this FFmpeg has no `drawtext`).
4. **Audio**      narration + looped BGM ducked by a sidechain compressor + whooshes, two-pass EBU R128 to -14.0 LUFS.
5. **Final**      ``xfade`` dissolves, then ONE continuous circular presenter layer on top of the whole chain (never baked
   into a scene, so no double exposure in the dissolves), ``h264_videotoolbox`` encode, SRT, QA gates, build_report.json.

Only files inside this folder are written; ``presenter/``, ``inserts/``, ``narration/`` and ``veo_clips/`` are read-only.
Scene renders are cached in ``work/`` and rebuilt only when their inputs change (one new insert -> one scene re-renders).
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
STUB_DIR = WORK / "stubs"
ARCHIVE_V1 = HERE / "archive" / "v1"
VERSION = "explainer-2.0"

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
TIERS = ("P0", "P1", "P2")
WIN_PAD = 36            # transparent margin around a proof window for its drop shadow
FADE_OUT = 0.3
CHIP_H = 24

# Frozen v1 timeline (30 fps, 0.5 s dissolves): scene, start, dur, lead, voice, tail, voice_start, voice_end, sha256 prefix.
# The presenter lip-sync was computed from exactly these narration bytes: any drift fails the build closed.
FROZEN_TIMELINE: list[tuple[str, float, float, float, float, float, float, float, str]] = [
    ("scene_01", 0.0000, 19.3000, 1.2, 17.002, 1.1, 1.200, 18.202, "ce280d2e472c"),
    ("scene_02", 18.8000, 18.2333, 0.6, 16.530, 1.1, 19.400, 35.930, "4b697bc35cad"),
    ("scene_03", 36.5333, 18.7333, 0.6, 17.044, 1.1, 37.133, 54.177, "86a1181ae77c"),
    ("scene_04", 54.7666, 17.1000, 0.6, 15.388, 1.1, 55.367, 70.755, "c33ca65e93f8"),
    ("scene_05", 71.3666, 19.9333, 0.6, 18.239, 1.1, 71.967, 90.206, "e42e39522709"),
    ("scene_06", 90.7999, 19.0000, 0.6, 17.287, 1.1, 91.400, 108.687, "1bd9a74f772e"),
    ("scene_07", 109.2999, 17.7000, 0.6, 15.999, 1.1, 109.900, 125.899, "40da9c83c371"),
    ("scene_08", 126.4999, 23.4000, 0.6, 21.704, 1.1, 127.100, 148.804, "b1a99f528818"),
    ("scene_09", 149.3999, 15.6333, 0.6, 13.946, 1.1, 150.000, 163.946, "c82b13d3ea2a"),
    ("scene_10", 164.5332, 22.4000, 0.6, 18.815, 3.0, 165.133, 183.948, "33b255d16a27"),
]
FROZEN_TOTAL_SEC = 186.9332
FROZEN_FRAMES = 5608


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


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def free_gib() -> float:
    return shutil.disk_usage(HERE).free / 2**30


# ----------------------------------------------------------------------------------------------------------------------
# Plan
# ----------------------------------------------------------------------------------------------------------------------
def tier_rank(tier: str) -> int:
    return TIERS.index(tier)


def load_plan(path: Path = PLAN_YAML) -> dict[str, Any]:
    if not path.exists():
        raise BuildError(f"plan missing: {path}")
    plan = yaml.safe_load(path.read_text(encoding="utf-8"))
    scenes = plan.get("scenes") or []
    problems: list[str] = []
    if plan.get("version") != 2:
        problems.append("`version: 2` is required (this stitcher reads the v2 schema; the v1 plan lives in archive/v1/)")
    for block, keys in (("layout", ("stage", "pip", "callouts", "act_a_min_sec")),
                        ("presenter", ("manifest", "dock", "hero", "chip", "keys")),
                        ("inserts", ("manifest", "required_tier"))):
        if not isinstance(plan.get(block), dict):
            problems.append(f"missing top-level `{block}:` block")
            continue
        for k in keys:
            if k not in plan[block]:
                problems.append(f"{block}.{k} is missing")
    if len(scenes) != 10:
        problems.append(f"expected exactly 10 scenes, found {len(scenes)}")
    seen: set[str] = set()
    insert_ids: set[str] = set()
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
        if sc.get("callout_style", "full") not in ("full", "compact"):
            problems.append(f"{sid}: callout_style must be full|compact")
        for row in sc.get("inserts") or []:
            iid = str(row.get("id", "?"))
            if iid in insert_ids:
                problems.append(f"{sid}: duplicate insert id {iid}")
            insert_ids.add(iid)
            if row.get("slot", "stage") not in ("stage", "pip"):
                problems.append(f"{sid}/{iid}: slot must be stage|pip")
            if row.get("tier") not in TIERS:
                problems.append(f"{sid}/{iid}: tier must be one of {TIERS}")
            if not 0.0 <= float(row.get("from", -1)) < float(row.get("to", -1)) <= 1.0:
                problems.append(f"{sid}/{iid}: need 0 <= from < to <= 1")
    if len(plan.get("rail_labels") or []) != len(scenes):
        problems.append("rail_labels must have one label per scene")
    tiers = (plan.get("veo") or {}).get("tiers") or {}
    listed = [x for t in TIERS for x in (tiers.get(t) or [])]
    if sorted(listed) != sorted(str(sc.get("id")) for sc in scenes):
        problems.append("veo.tiers must list every scene exactly once across P0/P1/P2")
    if problems:
        raise BuildError("explainer_plan.yaml is invalid:\n  - " + "\n  - ".join(problems))
    return plan


def scene_veo_tier(plan: dict[str, Any], scene_id: str) -> str:
    for tier in TIERS:
        if scene_id in (plan["veo"]["tiers"].get(tier) or []):
            return tier
    return "P2"


def full_veo_prompt(plan: dict[str, Any], scene: dict[str, Any]) -> str:
    veo = plan["veo"]
    return " ".join(str(part).strip() for part in (scene["veo"]["prompt"], veo["composition"], veo["style"], veo["negative"]))


def export_prompts(plan: dict[str, Any]) -> Path:
    """veo_prompts.md: the three P0 scenes first (they are on screen longest as clean plates), then P1, then P2."""
    out = HERE / "veo_prompts.md"
    slots, _ = build_timeline(plan, frozen_vo_rows(plan))
    by_id = {s.scene["id"]: s for s in slots}
    ordered = [sc for tier in TIERS for sid in plan["veo"]["tiers"].get(tier, []) for sc in plan["scenes"] if sc["id"] == sid]
    lines = [
        f"# Google Flow (Veo) prompts: {plan['title']}", "",
        f"Settings: {plan['veo']['model']}.", "",
        "Paste each prompt as-is, generate once, download as 1080p and save under the file name shown.",
        "The stitcher discards Veo's audio. Typography is added later by the stitcher, so reject any take that shows text.", "",
        "Order matters if Flow credits are limited: **P0** plates stay sharp on screen longest, P1 next, P2 last. A scene without a plate",
        "falls back to an animated card; the proof windows (diagrams, real footage) are unaffected.", "",
        "Each plate plays sharp for its **Act A** (clean metaphor), then the stitcher blurs and dims it behind the proof window.",
        "So the main action must land inside the first four to five seconds of the 8 s clip.", "",
    ]
    for sc in ordered:
        slot = by_id[sc["id"]]
        rows = sorted(sc.get("inserts") or [], key=lambda r: float(r["from"]))
        act_a = slot.at(rows[0]["from"]) if rows else slot.dur
        lines += [
            f"## {sc['id']}: {sc['arc']}", "",
            f"- Tier: **{scene_veo_tier(plan, sc['id'])}** · Act A (clean plate): **{act_a:.1f} s** · scene length {slot.dur:.1f} s",
            f"- Followed by: {', '.join(r['id'] for r in rows) if rows else '(nothing: plate stays sharp)'}",
            f"- Save as `veo_clips/{sc['id']}.mp4` (extend mode: `{sc['veo'].get('extend', 'ambient')}`).", "",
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


FROZEN_BY_ID = {row[0]: row for row in FROZEN_TIMELINE}


def frozen_vo_rows(plan: dict[str, Any]) -> list[dict[str, Any]]:
    """Voice rows straight from the frozen table (no audio files needed): lint, layout-debug and prompt export use these."""
    return [{"id": sc["id"], "mood": sc["mood"], "words": len(str(sc["tts_text"]).split()), "wav": None,
             "dur": FROZEN_BY_ID[sc["id"]][4], "engine": "frozen_table"} for sc in plan["scenes"]]


def frozen_narration_rows(plan: dict[str, Any]) -> Optional[list[dict[str, Any]]]:
    """Use narration/scene_NN.wav directly when every file is present; hash drift against the v1 table is fatal.

    Returns None when a file is missing (the caller then falls back to the TTS cache).  The engine string comes from the
    vo_cache meta whose wav has the same sha256, so the Vishnu-voice gate still sees the real engine name.
    """
    paths = {sc["id"]: NARRATION_DIR / f"{sc['id']}.wav" for sc in plan["scenes"]}
    if not all(p.exists() for p in paths.values()):
        return None
    by_sha: dict[str, Path] = {}
    for cached in (WORK / "vo_cache").glob("*.wav"):
        by_sha[file_sha256(cached)] = cached
    rows: list[dict[str, Any]] = []
    drift: list[str] = []
    for sc in plan["scenes"]:
        wav = paths[sc["id"]]
        digest = file_sha256(wav)
        if not digest.startswith(FROZEN_BY_ID[sc["id"]][8]):
            drift.append(f"{sc['id']}: sha256 {digest[:12]} != frozen {FROZEN_BY_ID[sc['id']][8]}")
            continue
        meta: dict[str, Any] = {}
        if digest in by_sha and by_sha[digest].with_suffix(".meta.json").exists():
            meta = json.loads(by_sha[digest].with_suffix(".meta.json").read_text(encoding="utf-8"))
        rows.append({
            "id": sc["id"], "mood": sc["mood"], "words": len(" ".join(str(sc["tts_text"]).split()).split()), "wav": wav,
            "dur": media_duration(wav), "engine": meta.get("engine", "frozen_narration_file_unmatched_in_cache"),
            "wpm": meta.get("wpm"), "qlora_alpha": meta.get("qlora_alpha"), "ref_set": meta.get("ref_set"),
            "clarity_ratio": meta.get("clarity_ratio"), "clarity_pass": meta.get("clarity_pass"), "sha256": digest,
        })
    if drift:
        raise BuildError("narration drift: the presenter lip-sync was built from different audio, stop and re-run Track A.\n  - "
                         + "\n  - ".join(drift))
    return rows


def _enforce_frozen(scene_id: str, wav: Path) -> None:
    digest = file_sha256(wav)
    if not digest.startswith(FROZEN_BY_ID[scene_id][8]):
        raise BuildError(f"{scene_id}: freshly synthesised narration {digest[:12]} != frozen {FROZEN_BY_ID[scene_id][8]}; "
                         "the presenter would be out of sync. Restore the v1 vo_cache instead of re-synthesising.")


def narrate(plan: dict[str, Any], mode: str, *, allow_fallback_voice: bool = False, use_frozen: bool = True) -> list[dict[str, Any]]:
    """`mode`: synth (real voice) | draft (`say`) | plan (cache hits or WPM estimates, never synthesizes)."""
    voice = plan.get("voice", {})
    wpm = float(voice.get("draft_wpm", 150))
    prefix = str(voice.get("required_engine_prefix", "qwen3_1.7b_vishnu_1.1x"))
    cache = WORK / "vo_cache"
    if use_frozen and mode in ("synth", "plan"):
        frozen = frozen_narration_rows(plan)
        if frozen is not None:
            if mode == "synth":
                prefix_ok = [r["id"] for r in frozen if str(r["engine"]).startswith(prefix)]
                log(f"narration: 10 frozen narration/*.wav files verified by sha256 ({len(prefix_ok)}/10 matched to the local 1.10x Vishnu engine); no synthesis")
            return frozen
    rows: list[dict[str, Any]] = []
    tts = None if mode == "draft" else _import_tts()
    if mode == "synth":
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
                target = NARRATION_DIR / f"{sc['id']}.wav"
                if not target.exists():
                    shutil.copyfile(wav, target)
                _enforce_frozen(sc["id"], target)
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


def timeline_guard(slots: list[Slot], total: float) -> list[str]:
    """Compare the timeline with the frozen v1 table; returns one message per drift larger than one frame."""
    frame = 1.0 / 30.0
    bad: list[str] = []
    for s in slots:
        sid, start, dur, lead, voice, _tail, _vs, _ve, _sha = FROZEN_BY_ID[s.scene["id"]]
        for name, got, want in (("start", s.start, start), ("dur", s.dur, dur), ("lead", s.lead, lead), ("voice", float(s.vo["dur"]), voice)):
            if abs(got - want) > frame + 1e-6:
                bad.append(f"{sid}: {name} {got:.4f} vs frozen {want:.4f} (drift {got - want:+.4f} s)")
    if abs(total - FROZEN_TOTAL_SEC) > frame + 1e-6:
        bad.append(f"total {total:.4f} vs frozen {FROZEN_TOTAL_SEC:.4f}")
    return bad


def print_timeline(slots: list[Slot], total: float, *, guard: bool = False) -> None:
    log(f"{'scene':9} {'start':>9} {'dur':>8} {'lead':>5} {'voice':>7} {'v.start':>8} {'v.end':>8}  {'engine':30} arc")
    for s in slots:
        log(f"{s.scene['id']:9} {s.start:9.4f} {s.dur:8.4f} {s.lead:5.1f} {s.vo['dur']:7.3f} {s.vo_start:8.3f} "
            f"{s.vo_start + float(s.vo['dur']):8.3f}  {str(s.vo['engine'])[:30]:30} {s.scene['arc']}")
    frames = int(round(total * 30))
    log(f"total runtime {total:.4f}s = {int(total // 60)}:{total % 60:05.2f} · {frames} frames at 30 fps"
        + (f" · matches the frozen table ({FROZEN_TOTAL_SEC}s / {FROZEN_FRAMES} frames)" if guard and not timeline_guard(slots, total) else ""))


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


def draw_callout(co: dict[str, Any], accent: tuple[int, int, int], w: int = CALLOUT_W, compact: bool = False) -> Image.Image:
    """Callout card.  `compact` (4-callout scenes) drops the detail line: tag + title only."""
    tag_f, title_f, det_f = font(20, "Medium", mono=True), font(31, "Semibold"), font(23, "Regular")
    inner = w - 30 - 26
    title_lines = wrap(co["title"], title_f, inner)
    det_lines = [] if compact else wrap(co.get("detail", ""), det_f, inner)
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


def stat_size(stat: dict[str, Any]) -> tuple[int, int]:
    """Card size without margins: the classic 700x232 card, or a 680x150 card that sits in the callout column."""
    return (CALLOUT_W, 150) if stat.get("slot") == "column" else (700, 232)


def draw_stat_frames(stat: dict[str, Any], accent: tuple[int, int, int], out_dir: Path, fps: int) -> tuple[Path, bool]:
    """Big-number card. Count-up kinds return a printf pattern (image sequence); `static` returns one PNG."""
    out_dir.mkdir(parents=True, exist_ok=True)
    w, h = stat_size(stat)
    col = stat.get("slot") == "column"
    num_f, unit_f, lab_f = font(88 if col else 128, "Heavy"), font(40 if col else 48, "Semibold"), font(23 if col else 25, "Regular")
    final = _stat_text(stat, float(stat.get("to", 0.0)))
    unit_x = CARD_PAD + 38 + num_f.getlength(final) + 20
    num_y, unit_y, lab_y = (CARD_PAD + 8, CARD_PAD + 40, CARD_PAD + 112) if col else (CARD_PAD + 16, CARD_PAD + 92, CARD_PAD + 174)

    def frame(text: str, opacity: float) -> Image.Image:
        img = glass_card(w, h, accent)
        d = ImageDraw.Draw(img)
        d.text((CARD_PAD + 38, num_y), text, font=num_f, fill=(*WHITE, 255))
        if stat.get("unit"):
            d.text((unit_x, unit_y), str(stat["unit"]), font=unit_f, fill=(*accent, 255))
        d.text((CARD_PAD + 40, lab_y), str(stat.get("label", "")), font=lab_f, fill=(*WHITE, 190))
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


# ---- v2 art: proof window chrome, presenter labels, presenter ring / mask / chip, stub cards ------------------------------
def _round_mask(w: int, h: int, radius: int, scale: int = 4) -> Image.Image:
    big = Image.new("L", (w * scale, h * scale), 0)
    ImageDraw.Draw(big).rounded_rectangle([0, 0, w * scale - 1, h * scale - 1], radius * scale, fill=255)
    return big.resize((w, h), Image.LANCZOS)


def _fit_text(text: str, f: Any, max_w: float) -> str:
    if f.getlength(text) <= max_w:
        return text
    while text and f.getlength(text + "…") > max_w:
        text = text[:-1]
    return text.rstrip() + "…"


def draw_window_art(rect: Rect, radius: int, accent: tuple[int, int, int], tag: str, out_dir: Path, name: str) -> dict[str, Path]:
    """Rounded alpha mask (w x h), shadow layer (under) and accent edge + provenance strip (over), both (w+2P) x (h+2P)."""
    w, h, P = int(rect[2]), int(rect[3]), WIN_PAD
    out_dir.mkdir(parents=True, exist_ok=True)
    mask = _round_mask(w, h, radius)
    size = (w + 2 * P, h + 2 * P)
    under = rrect_layer(size, [P, P + 14, P + w, P + h + 14], radius, (0, 0, 0, 205), blur=18)
    under = Image.alpha_composite(under, rrect_layer(size, [P - 3, P - 3, P + w + 3, P + h + 3], radius + 3, (*accent, 34), blur=9))
    # accent edge + strip, drawn 3x for clean anti-aliasing then reduced
    k = 3
    big = Image.new("RGBA", (size[0] * k, size[1] * k), (0, 0, 0, 0))
    ImageDraw.Draw(big).rounded_rectangle([P * k, P * k, (P + w) * k - 1, (P + h) * k - 1], radius * k, outline=(*accent, 225), width=2 * k)
    over = big.resize(size, Image.LANCZOS)
    small = h < 300
    strip_h, tf = (24, font(13, "Medium", mono=True)) if small else (34, font(17, "Medium", mono=True))
    strip = Image.new("RGBA", size, (0, 0, 0, 0))
    ImageDraw.Draw(strip).rectangle([P, P, P + w, P + strip_h], fill=(5, 7, 13, 196))
    full_mask = Image.new("L", size, 0)
    full_mask.paste(mask, (P, P))
    strip.putalpha(Image.fromarray((np.asarray(strip.getchannel("A"), dtype=np.float32) * np.asarray(full_mask, dtype=np.float32) / 255.0).astype(np.uint8)))
    over = Image.alpha_composite(strip, over)
    d = ImageDraw.Draw(over)
    dot = 5 if small else 6
    cy = P + strip_h / 2
    d.ellipse([P + 16, cy - dot, P + 16 + 2 * dot, cy + dot], fill=(*accent, 255))
    d.text((P + 16 + 2 * dot + 10, cy - tf.size * 0.62), _fit_text(tag, tf, w - 60 - 2 * dot), font=tf, fill=(*WHITE, 235))
    paths = {"mask": out_dir / f"{name}_mask.png", "under": out_dir / f"{name}_under.png", "over": out_dir / f"{name}_over.png"}
    mask.save(paths["mask"])
    under.save(paths["under"])
    over.save(paths["over"])
    return paths


def draw_label_card(tag: str, text: str, accent: tuple[int, int, int]) -> Image.Image:
    tf, bf = font(18, "Medium", mono=True), font(30, "Semibold")
    w = int(max(360, 40 + tf.getlength(tag) + 20 + bf.getlength(text) + 30))
    w = min(w, 550)
    img = glass_card(w, 76, accent)
    d = ImageDraw.Draw(img)
    x, p = CARD_PAD + 28, CARD_PAD
    tw = tf.getlength(tag)
    img = Image.alpha_composite(img, rrect_layer(img.size, [x, p + 22, x + tw + 20, p + 54], 9, (*accent, 48)))
    d = ImageDraw.Draw(img)
    d.text((x + 10, p + 26), tag, font=tf, fill=(*accent, 255))
    d.text((x + tw + 34, p + 20), _fit_text(text, bf, w - (tw + 34 + 40)), font=bf, fill=(*WHITE, 255))
    return img


PRES_MARGIN = 44


def draw_presenter_mask(size: int, mask: dict[str, float]) -> Image.Image:
    cx, cy, r, feather = float(mask["cx"]), float(mask["cy"]), float(mask["r"]), max(0.5, float(mask.get("feather_px", 2)))
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    dist = np.hypot(xx + 0.5 - cx, yy + 0.5 - cy)
    a = np.clip((r - dist) / feather + 0.5, 0.0, 1.0)
    return Image.fromarray((a * 255).astype(np.uint8), "L")


def draw_presenter_ring(size: int, mask: dict[str, float], accent: tuple[int, int, int] = ACCENTS["cyan"]) -> Image.Image:
    """(size + 2M)^2 RGBA: a 4 px accent ring just outside the face circle plus a soft outer glow (never over the face)."""
    M = PRES_MARGIN
    C = size + 2 * M
    cx, cy, r = float(mask["cx"]) + M, float(mask["cy"]) + M, float(mask["r"])
    yy, xx = np.mgrid[0:C, 0:C].astype(np.float32)
    dist = np.hypot(xx + 0.5 - cx, yy + 0.5 - cy)
    ring = np.clip(1.0 - np.abs(dist - (r + 1.5)) / 2.0 + 0.5, 0.0, 1.0)            # 4 px band centred at r + 1.5
    glow = np.exp(-((dist - (r + 3)) / 11.0) ** 2) * (dist > r)                     # outside only
    alpha = np.clip(ring + 0.42 * glow * (1 - ring), 0, 1)
    rgba = np.zeros((C, C, 4), dtype=np.uint8)
    rgba[..., 0:3] = accent
    rgba[..., 3] = (alpha * 255).astype(np.uint8)
    return Image.fromarray(rgba, "RGBA")


def draw_chip(text: str, accent: tuple[int, int, int] = ACCENTS["cyan"]) -> Image.Image:
    f = font(15, "Semibold", mono=True)
    w, h = int(f.getlength(text) + 44), CHIP_H
    img = rrect_layer((w, h), [0, 0, w - 1, h - 1], h // 2, (6, 9, 18, 214), outline=(*accent, 150))
    d = ImageDraw.Draw(img)
    d.ellipse([12, h / 2 - 4, 20, h / 2 + 4], fill=(*accent, 255))
    d.text((28, h / 2 - 9), text, font=f, fill=(*WHITE, 240))
    return img


def draw_stub_card(path: Path, size: tuple[int, int], title: str, lines: list[str], accent: tuple[int, int, int]) -> Path:
    w, h = size
    img = Image.new("RGB", size, (10, 18, 38))
    d = ImageDraw.Draw(img)
    for gx in range(0, w, 80):
        d.line([gx, 0, gx, h], fill=(18, 30, 58), width=1)
    for gy in range(0, h, 80):
        d.line([0, gy, w, gy], fill=(18, 30, 58), width=1)
    d.rectangle([6, 6, w - 7, h - 7], outline=accent, width=3)
    tf = font(max(18, int(w / 22)), "Bold")
    d.text((w * 0.06, h * 0.30), _fit_text(title, tf, w * 0.88), font=tf, fill=WHITE)
    sf = font(max(13, int(w / 40)), "Regular", mono=True)
    y = h * 0.30 + tf.size * 1.5
    for line in lines:
        d.text((w * 0.06, y), _fit_text(line, sf, w * 0.88), font=sf, fill=(*accent,))
        y += sf.size * 1.5
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)
    return path


def make_stub_insert(res: InsertRes, accent: tuple[int, int, int]) -> Path:
    """Flat-colour 1280x720 placeholder with a Pillow label (id, size, duration) and a moving bar so it is not a frozen frame."""
    dur = round(res.shown + 0.6, 2)
    out = STUB_DIR / f"{res.id}_{dur:.2f}.mp4"
    if out.exists():
        return out
    png = draw_stub_card(STUB_DIR / f"{res.id}_label.png", (1280, 720), f"STUB · {res.id}",
                         [f"1280x720 · 30 fps · {dur:.2f} s · tier {res.tier} · slot {res.slot}", "Track B has not delivered this insert yet"], accent)
    ffmpeg(["-loop", "1", "-framerate", "30", "-t", f"{dur:.3f}", "-i", png, "-vf",
            "drawbox=x='mod(t*260,1180)':y=640:w=100:h=14:color=0x4FD8FF@1:t=fill,format=yuv420p", "-an",
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "30", "-r", "30", out], f"stub insert {res.id}")
    return out


def make_stub_presenter(total: float) -> PresenterLayer:
    size = 380
    mask = {"cx": size / 2, "cy": size / 2, "r": size / 2 - 8, "feather_px": 2.0}
    frames = int(round(total * 30))
    out = STUB_DIR / f"presenter_stub_{frames}.mp4"
    if not out.exists():
        png = draw_stub_card(STUB_DIR / "presenter_stub_label.png", (size, size), "PRESENTER", ["STUB · Track A", f"{frames} frames"], ACCENTS["cyan"])
        ffmpeg(["-loop", "1", "-framerate", "30", "-i", png, "-vf",
                "drawbox=x='mod(t*90,300)':y=330:w=60:h=10:color=0x4FD8FF@1:t=fill,format=yuv420p", "-frames:v", frames, "-an",
                "-c:v", "libx264", "-preset", "ultrafast", "-crf", "32", "-r", "30", out], "stub presenter")
    return PresenterLayer("stub", out, size, mask, engine="stub", checks=["stub"])


# ----------------------------------------------------------------------------------------------------------------------
# v2 geometry: layout zones, callout stack, presenter choreography, proof inserts, lint
# ----------------------------------------------------------------------------------------------------------------------
Rect = tuple[float, float, float, float]  # x, y, w, h


def zone(plan: dict[str, Any], name: str) -> Rect:
    z = plan["layout"][name]
    return float(z["x"]), float(z["y"]), float(z["w"]), float(z["h"])


def rects_overlap(a: Rect, b: Rect, margin: float = 0.0) -> bool:
    return a[0] < b[0] + b[2] + margin and b[0] < a[0] + a[2] + margin and a[1] < b[1] + b[3] + margin and b[1] < a[1] + a[3] + margin


def rect_hits_circle(r: Rect, cx: float, cy: float, rad: float) -> bool:
    nx = min(max(cx, r[0]), r[0] + r[2])
    ny = min(max(cy, r[1]), r[1] + r[3])
    return (nx - cx) ** 2 + (ny - cy) ** 2 < rad * rad


@dataclass
class CalloutPlace:
    co: dict[str, Any]
    img: Image.Image
    slot_idx: int
    y: float
    frac_in: float
    frac_out: Optional[float]   # fraction at which the next callout takes this slot (rolling stack)

    @property
    def rect_h(self) -> float:
        return float(self.img.height - 2 * CARD_PAD)


def callout_layout(scene: dict[str, Any], plan: dict[str, Any]) -> tuple[list[CalloutPlace], float]:
    """Rolling stack: at most `max_visible` cards (a column stat takes one slot); the Nth+1 card replaces the oldest in place."""
    lay = plan["layout"]["callouts"]
    top, gap = float(lay["top"]), float(CALLOUT_GAP)
    stat = scene.get("stat")
    col_stat = bool(stat and stat.get("slot") == "column")
    accent = ACCENTS[scene["accent"]]
    compact = scene.get("callout_style", "full") == "compact"
    cards = [(co, draw_callout(co, accent, int(lay["w"]), compact)) for co in sorted(scene.get("callouts") or [], key=lambda c: float(c["at"]))]
    y0 = top + (stat_size(stat)[1] + gap if col_stat else 0.0)
    n = len(cards)
    cap = min(max(1, int(lay["max_visible"]) - (1 if col_stat else 0)), n)
    if not n:
        return [], y0 - gap if col_stat else top
    heights = [max(c[1].height - 2 * CARD_PAD for k, c in enumerate(cards) if k % cap == s) for s in range(cap)]
    slot_y = [y0 + sum(heights[:s]) + gap * s for s in range(cap)]
    places = [CalloutPlace(co, img, k % cap, slot_y[k % cap], float(co["at"]), float(cards[k + cap][0]["at"]) if k + cap < n else None)
              for k, (co, img) in enumerate(cards)]
    return places, y0 + sum(heights) + gap * (cap - 1)


def headline_geometry(scene: dict[str, Any], max_w: int = 1060) -> tuple[float, float, Rect]:
    """(png top y, png height, rect of the real text) of the bottom-left headline block."""
    hf, sf = font(62, "Bold"), font(30, "Regular")
    h_lines = wrap(scene["headline"], hf, max_w)
    s_lines = wrap(scene.get("subline", ""), sf, max_w)
    pad = 30
    height = pad * 2 + len(h_lines) * 74 + (16 + len(s_lines) * 40 if s_lines else 0)
    text_w = max([hf.getlength(x) for x in h_lines] + [sf.getlength(x) + 18 for x in s_lines] + [1.0])
    top = 968 - height
    return float(top), float(height), (float(LEFT_X), float(top + pad), float(text_w), float(height - 2 * pad))


# ---- presenter choreography -------------------------------------------------------------------------------------------
def _smooth(x: float) -> float:
    x = min(1.0, max(0.0, x))
    return x * x * (3.0 - 2.0 * x)


def presenter_keyframes(plan: dict[str, Any], slots: list[Slot]) -> list[tuple[float, str]]:
    """Global (time, state) keys.  `at` is a fraction of the scene's narration; -1.0 means the scene start."""
    by_id = {s.scene["id"]: s for s in slots}
    keys: list[tuple[float, str]] = []
    for k in plan["presenter"]["keys"]:
        slot = by_id[str(k["scene"])]
        at = float(k["at"])
        keys.append((slot.start if at < 0 else slot.start + slot.at(at), str(k["state"])))
    return sorted(keys)


def presenter_values(plan: dict[str, Any], keys: list[tuple[float, str]], field_name: str) -> list[tuple[float, float]]:
    return [(t, float(plan["presenter"][state][field_name])) for t, state in keys]


def ease_expr(t0: float, ease: float) -> str:
    x = f"clip((t-{t0:.4f})/{ease:.4f},0,1)"
    return f"pow({x},2)*(3-2*{x})"


def piecewise_expr(points: list[tuple[float, float]], ease: float) -> str:
    """FFmpeg expression of `t`: starts at the first value, then eases (smoothstep, `ease` s) to each later key."""
    terms = [f"{points[0][1]:.3f}"]
    for (t_i, v_i), (_t_prev, v_prev) in zip(points[1:], points[:-1]):
        if abs(v_i - v_prev) > 1e-9:
            terms.append(f"({v_i - v_prev:.3f})*{ease_expr(t_i, ease)}")
    return "+".join(terms)


def piecewise_value(points: list[tuple[float, float]], ease: float, t: float) -> float:
    """Python mirror of `piecewise_expr` (used by lint and tests)."""
    v = points[0][1]
    for (t_i, v_i), (_t_prev, v_prev) in zip(points[1:], points[:-1]):
        v += (v_i - v_prev) * _smooth((t - t_i) / ease)
    return v


def presenter_geometry(plan: dict[str, Any], keys: list[tuple[float, str]], t: float) -> tuple[float, float, float]:
    ease = float(plan["presenter"].get("ease_sec", 0.6))
    return tuple(piecewise_value(presenter_values(plan, keys, f), ease, t) for f in ("cx", "cy", "d"))  # type: ignore[return-value]


def presenter_visible_from(plan: dict[str, Any]) -> float:
    return float(plan["presenter"].get("fade_in", {}).get("at_sec", 0.3))


# ---- proof inserts ---------------------------------------------------------------------------------------------------
@dataclass
class InsertRes:
    scene_id: str
    id: str
    tier: str
    slot: str
    frm: float
    to: float
    t_in: float                  # scene-local seconds
    t_out: float
    status: str                  # real | stub | absent
    path: Optional[Path] = None
    sha256: str = ""
    kind: str = "diagram"
    tag: str = ""
    provenance: list[Any] = field(default_factory=list)
    duration: float = 0.0

    @property
    def shown(self) -> float:
        return self.t_out - self.t_in


def planned_inserts(scene: dict[str, Any], slot: Slot) -> list[InsertRes]:
    return [InsertRes(scene["id"], str(r["id"]), str(r["tier"]), str(r.get("slot", "stage")), float(r["from"]), float(r["to"]),
                      slot.at(r["from"]), slot.at(r["to"]), "absent") for r in (scene.get("inserts") or [])]


def default_tag(kind: str, iid: str) -> str:
    return {"diagram": "DIAGRAM · MomentIQ pipeline", "real": "REAL FOOTAGE", "screen": "REAL PIPELINE OUTPUT"}.get(kind, iid)


def load_inserts_manifest(plan: dict[str, Any]) -> dict[str, dict[str, Any]]:
    path = HERE / plan["inserts"]["manifest"]
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise BuildError(f"{path}: not valid JSON ({exc})") from exc
    if data.get("version") != "inserts-1.0":
        raise BuildError(f"{path}: version {data.get('version')!r}, expected 'inserts-1.0'")
    return {str(e["id"]): e for e in data.get("inserts", [])}


def cached_sha256(path: Path) -> str:
    cache_path = WORK / "insert_sha_cache.json"
    cache: dict[str, list[Any]] = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    st = path.stat()
    hit = cache.get(str(path))
    if hit and hit[0] == st.st_size and hit[1] == int(st.st_mtime):
        return str(hit[2])
    digest = file_sha256(path)
    cache[str(path)] = [st.st_size, int(st.st_mtime), digest]
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(cache))
    return digest


def resolve_inserts(plan: dict[str, Any], slots: list[Slot], *, require_tier: str, allow_stubs: bool,
                    stub_all: bool = False) -> tuple[dict[str, list[InsertRes]], list[str]]:
    """Real insert if the manifest says `final`, the file exists and its sha256 matches; otherwise a stub (--allow-stubs),
    an error (tier is required) or simply absent (the slice stays on the Veo plate).  Returns (by scene id, errors)."""
    manifest = {} if stub_all else load_inserts_manifest(plan)
    need = tier_rank(require_tier) if require_tier in TIERS else -1
    errors: list[str] = []
    out: dict[str, list[InsertRes]] = {}
    for slot in slots:
        rows = planned_inserts(slot.scene, slot)
        for res in rows:
            entry = manifest.get(res.id)
            required = tier_rank(res.tier) <= need
            problem = ""
            if entry is None:
                problem = "--stub-all" if stub_all else "not in inserts manifest"
            elif entry.get("status") != "final":
                problem = f"manifest status is {entry.get('status')!r}, not 'final'"
            else:
                path = HERE / "inserts" / "out" / str(entry["file"])
                if not path.exists():
                    problem = f"file {path.name} is missing"
                else:
                    digest = cached_sha256(path)
                    if digest != entry.get("sha256"):
                        problem = f"sha256 mismatch (file {digest[:12]} vs manifest {str(entry.get('sha256'))[:12]})"
                    else:
                        info = probe(path)
                        v = next((s for s in info["streams"] if s["codec_type"] == "video"), None)
                        if v is None or (int(v["width"]), int(v["height"])) != (1280, 720):
                            problem = f"must be 1280x720, found {v and (v['width'], v['height'])}"
                        elif any(s["codec_type"] == "audio" for s in info["streams"]):
                            problem = "insert carries an audio stream (must be silent)"
                        elif entry.get("kind") in ("real", "screen") and not entry.get("provenance"):
                            problem = "real/screen insert without provenance"
                        else:
                            res.status, res.path, res.sha256 = "real", path, digest
                            res.kind, res.tag = str(entry.get("kind", "diagram")), str(entry.get("tag") or default_tag(str(entry.get("kind")), res.id))
                            res.provenance, res.duration = list(entry.get("provenance") or []), float(info["format"]["duration"])
            if res.status == "real":
                continue
            if allow_stubs:
                res.status = "stub"
                res.kind, res.tag = "diagram", f"STUB · {res.id} · replaced by Track B"
                log(f"{res.id}: STUB ({problem})")
            elif required:
                errors.append(f"insert {res.id} ({res.tier}, required): {problem}")
            elif problem and entry is not None and "mismatch" in problem:
                errors.append(f"insert {res.id}: {problem}")
            else:
                log(f"{res.id}: absent ({problem}); that slice stays on the Veo plate")
        out[slot.scene["id"]] = rows
    return out, errors


def live_inserts(rows: list[InsertRes]) -> list[InsertRes]:
    return [r for r in rows if r.status != "absent"]


# ---- presenter layer -------------------------------------------------------------------------------------------------
@dataclass
class PresenterLayer:
    mode: str                     # lipsync | still | stub
    video: Path                   # presenter_full.mp4, poster.png (still) or the stub clip
    size: int
    mask: dict[str, float]
    engine: str = ""
    qc: dict[str, Any] = field(default_factory=dict)
    manifest_sha: str = ""
    checks: list[str] = field(default_factory=list)

    @property
    def is_still(self) -> bool:
        return self.mode == "still"


def timeline_hash_variants(slots: list[Slot]) -> list[str]:
    """The manifest hashes 'the 10 lines `scene_id start dur lead voice` at 4 decimals'; accept the common spellings."""
    out = []
    # (voice pre-rounding, voice print precision): the manifest's timeline_format rounds voice to 3 dp FIRST, then prints at 4 dp
    for pre, vdec in ((None, 4), (None, 3), (3, 4)):
        lines = [f"{s.scene['id']} {s.start:.4f} {s.dur:.4f} {s.lead:.4f} "
                 f"{(round(float(s.vo['dur']), pre) if pre is not None else float(s.vo['dur'])):.{vdec}f}" for s in slots]
        for tail in ("", "\n"):
            out.append(hashlib.sha256(("\n".join(lines) + tail).encode()).hexdigest())
    return out


def load_presenter(plan: dict[str, Any], slots: list[Slot], total: float, *, require: str, allow_stubs: bool,
                   draft_voice: bool, stub_all: bool = False) -> tuple[Optional[PresenterLayer], list[str], bool]:
    """(layer, errors, want_stub): `want_stub` asks the caller to generate the stub presenter (only with --allow-stubs)."""
    errors: list[str] = []
    path = HERE / plan["presenter"]["manifest"]
    layer: Optional[PresenterLayer] = None
    problem = "--stub-all" if stub_all else "presenter manifest not found (Track A has not finished)"
    if path.exists() and not stub_all:
        problem = ""
        man = json.loads(path.read_text(encoding="utf-8"))
        mode = str(man.get("mode", "none"))
        base = path.parent
        if man.get("version") != "presenter-1.0":
            problem = f"manifest version {man.get('version')!r}, expected presenter-1.0"
        elif mode == "none":
            problem = "manifest mode is `none`"
        elif mode not in ("lipsync", "still"):
            problem = f"unknown mode {mode!r}"
        else:
            vid = base / (man["file"] if mode == "lipsync" else man["poster"])
            if not vid.exists():
                problem = f"{vid.name} is missing"
            else:
                size = int(man["size"])
                checks: list[str] = []
                if mode == "lipsync":
                    info = probe(vid)
                    v = next(s for s in info["streams"] if s["codec_type"] == "video")
                    if (int(v["width"]), int(v["height"])) != (size, size) or v["r_frame_rate"] != "30/1":
                        problem = f"video is {v['width']}x{v['height']} {v['r_frame_rate']}, manifest says {size}x{size} 30/1"
                    elif any(s["codec_type"] == "audio" for s in info["streams"]):
                        problem = "presenter video must have no audio stream"
                    else:
                        pk = run(["ffprobe", "-v", "error", "-count_packets", "-select_streams", "v:0", "-show_entries",
                                  "stream=nb_read_packets", "-of", "csv=p=0", vid], "count presenter packets").stdout.strip()
                        want = int(round(total * 30))
                        if int(pk) != int(man.get("frames", FROZEN_FRAMES)) or (not draft_voice and int(pk) != want):
                            problem = f"{pk} frames, manifest {man.get('frames')}, timeline needs {want}"
                        checks.append(f"{pk} frames")
                if not problem:
                    # narration hashes: the lip-sync was driven by exactly these bytes
                    for sid, digest in (man.get("narration_sha256") or {}).items():
                        f = NARRATION_DIR / f"{sid}.wav"
                        if not f.exists() or file_sha256(f) != digest:
                            problem = f"narration hash mismatch for {sid}"
                            break
                    else:
                        checks.append("narration sha256 x%d match" % len(man.get("narration_sha256") or {}))
                if not problem:
                    if timeline_hash_variants(slots).count(str(man.get("timeline_sha256"))) == 0:
                        msg = "timeline_sha256 does not match the timeline this build computed"
                        if draft_voice:
                            log(f"WARNING presenter: {msg} (tolerated: draft voice changes the timeline)")
                        else:
                            problem = msg
                    else:
                        checks.append("timeline sha256 matches")
                if not problem and mode == "lipsync" and not (man.get("qc") or {}).get("passed", False):
                    problem = "Track A QC did not pass"
                if not problem:
                    layer = PresenterLayer(mode, vid, size, dict(man.get("mask") or {"cx": size / 2, "cy": size / 2, "r": size / 2 - 4, "feather_px": 2}),
                                           str(man.get("engine", "")), dict(man.get("qc") or {}), file_sha256(path), checks)
    if layer is not None and presenter_meets(layer, require):
        return layer, [], False
    if allow_stubs:
        log(f"presenter: STUB ({problem or 'mode ' + str(layer and layer.mode) + ' is below --require-presenter ' + require})")
        return None, [], True
    if require == "none":
        return None, ([f"presenter: {problem}"] if path.exists() and problem else []), False   # a present-but-broken manifest is never ignored
    return None, [f"presenter ({require} required): {problem or 'mode ' + str(layer and layer.mode) + ' is below the requirement'}"], False


def presenter_meets(layer: Optional[PresenterLayer], require: str) -> bool:
    if require == "none":
        return True
    if layer is None:
        return False
    return {"any": True, "still": layer.mode in ("still", "lipsync"), "lipsync": layer.mode == "lipsync"}[require]


# ---- lint ------------------------------------------------------------------------------------------------------------
VIDX_RE = re.compile(r"vidx", re.IGNORECASE)
PATH_RE = re.compile(r"[\\/]|\.(py|yaml|yml|json|sqlite|mp4|md|wav|cube)\b", re.IGNORECASE)


def drawn_strings(plan: dict[str, Any]) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = [("title", str(plan.get("title", ""))), ("presenter.chip", str(plan["presenter"]["chip"]))]
    out += [(f"rail[{i}]", str(x)) for i, x in enumerate(plan["rail_labels"])]
    for sc in plan["scenes"]:
        sid = sc["id"]
        for key in ("kicker", "badge", "headline", "subline"):
            out.append((f"{sid}.{key}", str(sc.get(key, ""))))
        for i, co in enumerate(sc.get("callouts") or []):
            out += [(f"{sid}.callout[{i}].{k}", str(co.get(k, ""))) for k in ("tag", "title", "detail")]
        for k in ("text", "unit", "label"):
            if sc.get("stat"):
                out.append((f"{sid}.stat.{k}", str(sc["stat"].get(k, ""))))
        for i, pl in enumerate(sc.get("presenter_labels") or []):
            out += [(f"{sid}.presenter_label[{i}].{k}", str(pl.get(k, ""))) for k in ("tag", "text")]
    return out


def brand_problems(strings: list[tuple[str, str]]) -> list[str]:
    return [f"{where}: on-screen text {text!r} says VidX (only a verbatim file path may); use MomentIQ"
            for where, text in strings if VIDX_RE.search(text) and not PATH_RE.search(text)]


def lint_plan(plan: dict[str, Any], slots: list[Slot]) -> tuple[list[str], list[str]]:
    """Layout / schema lint on the plan and the timeline.  Returns (errors, warnings)."""
    errors: list[str] = []
    warns: list[str] = []
    lay = plan["layout"]
    stage, pip = zone(plan, "stage"), zone(plan, "pip")
    act_a = float(lay["act_a_min_sec"])
    max_bottom = float(lay["callouts"]["max_bottom"])
    cx0, cw = float(lay["callouts"]["x"]), float(lay["callouts"]["w"])
    errors += brand_problems(drawn_strings(plan))
    keys = presenter_keyframes(plan, slots)
    if not keys:
        errors.append("presenter.keys is empty")
    for k in plan["presenter"]["keys"]:
        if k["state"] not in ("hero", "dock"):
            errors.append(f"presenter key {k}: state must be hero|dock")
    pr_from = presenter_visible_from(plan)
    total_ins = 0
    for slot in slots:
        sc = slot.scene
        sid = sc["id"]
        rows = planned_inserts(sc, slot)
        total_ins += len(rows)
        if rows:
            first = min(r.t_in for r in rows)
            if first < act_a - 1e-6:
                errors.append(f"{sid}: Act A is {first:.2f}s, needs >= {act_a:.1f}s of clean plate before the first proof window")
        for slot_name in ("stage", "pip"):
            same = sorted((r for r in rows if r.slot == slot_name), key=lambda r: r.t_in)
            for a, b in zip(same, same[1:]):
                if b.t_in < a.t_out - 1e-6:
                    errors.append(f"{sid}: inserts {a.id} and {b.id} overlap in the {slot_name} slot")
        places, bottom = callout_layout(sc, plan)
        if bottom > max_bottom + 1e-6:
            errors.append(f"{sid}: callout column ends at y={bottom:.0f}, above the max_bottom {max_bottom:.0f}")
        # fixed items on the scene timeline: (name, rect, t0, t1)
        items: list[tuple[str, Rect, float, float]] = []
        h_top, h_h, h_rect = headline_geometry(sc)
        items.append(("headline", h_rect, float(slot.at(sc["headline_at"])) if "headline_at" in sc else 0.55, slot.dur))
        st = sc.get("stat")
        if st:
            sw, sh = stat_size(st)
            if st.get("slot") == "column":
                srect: Rect = (cx0, float(lay["callouts"]["top"]), float(sw), float(sh))
            else:
                srect = (float(LEFT_X), 286.0, float(sw), float(sh))
            until = slot.at(st["until"]) if "until" in st else slot.dur
            items.append(("stat", srect, slot.at(st["at"]), until))
        for r in rows:
            items.append((f"{r.slot}:{r.id}", stage if r.slot == "stage" else pip, r.t_in, r.t_out))
        for p in places:
            t1 = slot.at(p.frac_out) if p.frac_out is not None else slot.dur
            items.append((f"callout:{p.co['title'][:24]}", (cx0, p.y, cw, p.rect_h), slot.at(p.frac_in), t1))
        for i, pl in enumerate(sc.get("presenter_labels") or []):
            items.append((f"label:{pl['tag']}", (700.0, 300.0 + 92 * i, 550.0, 76.0), slot.at(pl["at"]), slot.at(pl["until"])))
        for i, (na, ra, a0, a1) in enumerate(items):
            for nb, rb, b0, b1 in items[i + 1:]:
                if min(a1, b1) - max(a0, b0) <= 1e-6 or {na.split(":")[0], nb.split(":")[0]} == {"stage", "pip"}:
                    continue
                if rects_overlap(ra, rb):
                    errors.append(f"{sid}: {na} and {nb} overlap on screen between {max(a0, b0):.2f}s and {min(a1, b1):.2f}s")
            # presenter circle vs every fixed item, sampled on the real choreography
            t = a0
            while t < a1 and keys:
                cxp, cyp, dd = presenter_geometry(plan, keys, slot.start + t)
                if slot.start + t >= pr_from and rect_hits_circle(ra, cxp, cyp, dd / 2 + 4):
                    errors.append(f"{sid}: {na} runs into the presenter circle at {t:.2f}s (circle d={dd:.0f} at {cxp:.0f},{cyp:.0f})")
                    break
                t += 0.05
    if total_ins != 27:
        warns.append(f"plan has {total_ins} proof inserts (the v2 design has 27)")
    return errors, warns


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
    t_out: Optional[float] = None  # fade out so that the element is fully gone at t_out (rolling callouts, stat hand-over)

    def position(self) -> tuple[str, str]:
        ease = f"pow(1-clip((t-{self.t_in:.3f})/0.55,0,1),3)"
        x = self.x_expr or (f"{self.x:.1f}-40*{ease}" if self.slide == "left" else f"{self.x:.1f}")
        y = self.y_expr or (f"{self.y:.1f}+26*{ease}" if self.slide == "up" else f"{self.y:.1f}")
        return x, y


@dataclass
class WindowEl:
    """A proof window: insert video -> rounded alpha -> shadow under / accent edge + provenance strip over -> fade + rise."""
    res: InsertRes
    rect: Rect
    art: dict[str, Path]


@dataclass
class Plate:
    input_args: list[str]
    graph: str                   # filter fragments that end in [bg0]
    source: str                  # veo | fallback
    detail: str
    key: str = ""
    n_inputs: int = 1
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


def normalized_plate(scene: dict[str, Any], clip: Path, plan: dict[str, Any], *, pingpong: bool) -> Path:
    r = plan["render"]
    w, h, fps = int(r["width"]), int(r["height"]), int(r["fps"])
    speed = float(r.get("veo_speed", 1.0))
    st = clip.stat()
    variant = "pp" if pingpong else "plain"
    key = sha(str(clip), st.st_size, int(st.st_mtime), speed, bool(r.get("motion_interpolation")), variant, w, h, fps, VERSION)
    norm = WORK / "plates" / f"{scene['id']}_{variant}_{key}.mp4"
    if not norm.exists():
        norm.parent.mkdir(parents=True, exist_ok=True)
        for stale in norm.parent.glob(f"{scene['id']}_{variant}_*.mp4"):
            stale.unlink()
        to_fps = f"minterpolate=fps={fps}:mi_mode=mci:mc_mode=aobmc:vsbmf=1" if r.get("motion_interpolation") else f"fps={fps}"
        base = (
            f"[0:v]setpts=PTS/{speed},{to_fps},scale={w}:{h}:force_original_aspect_ratio=increase:flags=lanczos,"
            f"crop={w}:{h},setsar=1,format=yuv420p"
        )
        graph = f"{base},split[f][r0];[r0]reverse[r];[f][r]concat=n=2:v=1:a=0[v]" if pingpong else f"{base}[v]"
        ffmpeg(["-i", clip, "-an", "-filter_complex", graph, "-map", "[v]", "-r", fps, *encode_args("30M"), norm], f"normalize {clip.name} ({variant})")
    return norm


def prepare_plate(slot: Slot, plan: dict[str, Any], windows: Optional[list[InsertRes]] = None) -> Plate:
    """The picture plate.  `ambient` (default): the Veo clip plays once, sharp, for Act A; when the first proof window arrives it
    cross-fades over 0.4 s to a blurred, 55 %-brightness ambience (ping-pong) behind the window.  A scene with no live window
    keeps the v1 behaviour (sharp ping-pong / hold)."""
    r = plan["render"]
    w, h, fps = int(r["width"]), int(r["height"]), int(r["fps"])
    scene, dur = slot.scene, slot.dur
    clip = VEO_DIR / f"{scene['id']}.mp4"
    accent = ACCENTS[scene["accent"]]
    windows = windows or []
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
            extra.append(Element(panel, LEFT_X - CARD_PAD, 590 - CARD_PAD, t_in=0.9, slide="up",
                                 t_out=min((x.t_in for x in windows), default=None)))
        return Plate(["-f", "lavfi", "-i", src], f"[0:v]{chain}[bg0]", "fallback", "animated fallback card", key="fallback", extra=extra)

    speed = float(r.get("veo_speed", 1.0))
    clip_len = float(probe(clip)["format"]["duration"]) / speed
    mode = str(scene["veo"].get("extend", "ambient"))
    fps_tail = f"fps={fps},format=yuv420p"
    if windows and mode in ("ambient", "pingpong", "hold"):
        k0 = min(x.t_in for x in windows)
        plain = normalized_plate(scene, clip, plan, pingpong=False)
        sharp = f"[0:v]setpts=PTS-STARTPTS,{fps_tail},tpad=stop_mode=clone:stop_duration={dur:.3f},trim=duration={dur:.3f},setpts=PTS-STARTPTS[sharp]"
        if clip_len >= dur or mode == "hold" or clip_len > MAX_REVERSE_SEC or clip_len < k0 + 1.0:
            amb_in, amb_src, detail = ["-i", str(plain)], f"[1:v]setpts=PTS-STARTPTS,{fps_tail},tpad=stop_mode=clone:stop_duration={dur:.3f}", "play once sharp, blurred hold behind the window"
            key = sha(str(plain), "hold", round(k0, 3))
        else:
            pp = normalized_plate(scene, clip, plan, pingpong=True)
            amb_in, amb_src, detail = ["-stream_loop", "-1", "-i", str(pp)], f"[1:v]setpts=PTS-STARTPTS,{fps_tail}", "play once sharp, blurred ping-pong ambience behind the window"
            key = sha(str(plain), str(pp), "pp", round(k0, 3))
        blur = (f"{amb_src},scale={w // 2}:{h // 2}:flags=bilinear,gblur=sigma=6:steps=2,scale={w}:{h}:flags=bicubic,"
                f"lutyuv=y='val*0.55':u='(val-128)*0.85+128':v='(val-128)*0.85+128',format=yuv420p[amb]")
        graph = f"{sharp};{blur};[sharp][amb]blend=all_expr='A+(B-A)*clip((T-{k0:.3f})/0.4,0,1)':shortest=1[bg0]"
        return Plate(["-i", str(plain), *amb_in], graph, "veo", detail, key, n_inputs=2)

    if mode in ("ambient", "pingpong"):
        mode = "pingpong"
    if clip_len >= dur:
        mode = "trim"
    elif mode == "pingpong" and clip_len > MAX_REVERSE_SEC:
        mode = "hold"
    if mode == "pingpong":
        norm = normalized_plate(scene, clip, plan, pingpong=True)
        return Plate(["-stream_loop", "-1", "-i", str(norm)], f"[0:v]setpts=PTS-STARTPTS,{fps_tail}[bg0]", "veo", "ping-pong loop", sha(str(norm), mode))
    norm = normalized_plate(scene, clip, plan, pingpong=False)
    if mode == "hold":
        return Plate(["-i", str(norm)], f"[0:v]tpad=stop_mode=clone:stop_duration={dur:.3f},{fps_tail}[bg0]", "veo", "play once, hold last frame", sha(str(norm), mode))
    return Plate(["-i", str(norm)], f"[0:v]{fps_tail}[bg0]", "veo", "trimmed to scene length", sha(str(norm), mode))


def window_elements(slot: Slot, plan: dict[str, Any], rows: list[InsertRes], art: Path) -> list[WindowEl]:
    accent = ACCENTS[slot.scene["accent"]]
    out: list[WindowEl] = []
    for res in live_inserts(rows):
        rect = zone(plan, res.slot)
        radius = int(plan["layout"][res.slot].get("radius", 24))
        paths = draw_window_art(rect, radius, accent, res.tag, art / "windows", res.id)
        out.append(WindowEl(res, rect, paths))
    return out


def build_elements(slot: Slot, plan: dict[str, Any], plate: Plate, rows: list[InsertRes]) -> list[Any]:
    r = plan["render"]
    w, h, fps = int(r["width"]), int(r["height"]), int(r["fps"])
    scene = slot.scene
    accent = ACCENTS[scene["accent"]]
    art = WORK / "art" / scene["id"]
    art.mkdir(parents=True, exist_ok=True)
    lay = plan["layout"]

    def save(img: Image.Image, name: str) -> Path:
        path = art / name
        img.save(path)
        return path

    places, bottom = callout_layout(scene, plan)
    if bottom > float(lay["callouts"]["max_bottom"]) + 1e-6:
        raise BuildError(f"{scene['id']}: callout column ends at y={bottom:.0f} (> {lay['callouts']['max_bottom']}); run --lint")
    els: list[Any] = list(plate.extra[:1])  # the fallback glow sits under everything
    if places:
        first = min(slot.at(p.frac_in) for p in places)
        els.append(Element(save(draw_scrim(w, h), "scrim.png"), 0, 0, t_in=max(0.0, first - 0.3), fade=0.6))
    els.append(Element(save(draw_chrome(plan, slot, w, h), "chrome.png"), 0, 0, fade=0.0))
    els += plate.extra[1:]
    els.append(Element(save(draw_badge(scene), "badge.png"), LEFT_X - CARD_PAD, 112 - CARD_PAD, t_in=0.25, slide="left"))

    headline = draw_headline(scene)
    head_t = slot.at(scene["headline_at"]) if "headline_at" in scene else 0.55
    els.append(Element(save(headline, "headline.png"), LEFT_X - 30, 968 - headline.height, t_in=head_t, slide="up", fade=0.5))

    if scene.get("stat"):
        st = scene["stat"]
        path, is_seq = draw_stat_frames(st, accent, art / "stat", fps)
        t_out = slot.at(st["until"]) if "until" in st else None
        if st.get("slot") == "column":
            sx, sy = float(lay["callouts"]["x"]) - CARD_PAD, float(lay["callouts"]["top"]) - CARD_PAD
        else:
            sx, sy = LEFT_X - CARD_PAD, 286 - CARD_PAD
        els.append(Element(path, sx, sy, t_in=slot.at(st["at"]), slide="up", sequence=is_seq, t_out=t_out))

    els += window_elements(slot, plan, rows, art)

    cx = float(lay["callouts"]["x"]) - CARD_PAD
    for i, p in enumerate(places):
        t_out = slot.at(p.frac_out) - 0.1 if p.frac_out is not None else None
        els.append(Element(save(p.img, f"callout_{i}.png"), cx, p.y - CARD_PAD, t_in=slot.at(p.frac_in), slide="up", t_out=t_out))

    for i, pl in enumerate(scene.get("presenter_labels") or []):
        card = draw_label_card(str(pl["tag"]), str(pl["text"]), accent)
        els.append(Element(save(card, f"plabel_{i}.png"), 1250 - (card.width - CARD_PAD) - 0.0 - CARD_PAD + CARD_PAD, 300 + 92 * i - CARD_PAD,
                           t_in=slot.at(pl["at"]), slide="up", t_out=slot.at(pl["until"])))
    return els


def window_filters(el: WindowEl, first_input: int, fps: int, bg_in: str, bg_out: str) -> tuple[list[Any], list[str]]:
    """Inputs and filter lines of one proof window.  The insert is scaled to its slot, trimmed to the shown span (the looped
    mask / shadow / edge inputs carry `-t shown`, so the output ends there) or, when it is shorter, its last frame is held
    (`tpad=clone`); it is masked to rounded corners, composited between a shadow and the accent edge + provenance strip, then
    fades in with a 26 px rise and fades out so it is gone at `t_out`."""
    res, (rx, ry, rw, rh) = el.res, el.rect
    assert res.path is not None
    shown, P = res.shown, WIN_PAD
    args: list[Any] = ["-i", res.path]
    for key_name in ("mask", "under", "over"):
        args += ["-loop", "1", "-framerate", fps, "-t", f"{shown:.3f}", "-i", el.art[key_name]]
    iv, im, iu, io = first_input, first_input + 1, first_input + 2, first_input + 3
    t_in, t_out = res.t_in, res.t_out
    ease = f"pow(1-clip((t-{t_in:.3f})/0.55,0,1),3)"
    graph = [
        f"[{iv}:v]fps={fps},setpts=PTS-STARTPTS,scale={int(rw)}:{int(rh)}:flags=lanczos,tpad=stop_mode=clone:stop_duration={shown + 1.0:.3f},format=rgba[wv{iv}]",
        f"[{im}:v]format=gray[wm{iv}]",
        f"[wv{iv}][wm{iv}]alphamerge[wa{iv}]",
        f"[{iu}:v]format=rgba[wu{iv}]",
        f"[wu{iv}][wa{iv}]overlay=x={P}:y={P}:format=auto:eof_action=repeat,format=rgba[wc{iv}]",
        f"[wc{iv}][{io}:v]overlay=x=0:y=0:format=auto:eof_action=repeat,format=rgba,setpts=PTS-STARTPTS+{t_in:.3f}/TB,"
        f"fade=t=in:st={t_in:.3f}:d=0.35:alpha=1,fade=t=out:st={t_out - FADE_OUT:.3f}:d={FADE_OUT}:alpha=1[we{iv}]",
        f"[{bg_in}][we{iv}]overlay=x={rx - P:.1f}:y='{ry - P:.1f}+26*{ease}':eval=frame:eof_action=pass:format=auto[{bg_out}]",
    ]
    return args, graph


def render_scene(slot: Slot, plan: dict[str, Any], rows: list[InsertRes], *, force: bool = False) -> tuple[Path, Plate]:
    r = plan["render"]
    fps = int(r["fps"])
    plate = prepare_plate(slot, plan, live_inserts(rows))
    out = WORK / "scenes" / f"{slot.scene['id']}.mp4"
    key_file = out.with_suffix(".key")
    key = sha(VERSION, slot.scene, round(slot.dur, 4), round(slot.lead, 4), round(float(slot.vo["dur"]), 3), plate.source, plate.key,
              plan["render"], plan["layout"], plan["rail_labels"], video_encoder(),
              [(x.id, x.status, x.sha256, x.tag, round(x.t_in, 3), round(x.t_out, 3), x.slot) for x in live_inserts(rows)])
    if not force and out.exists() and key_file.exists() and key_file.read_text() == key:
        log(f"{slot.scene['id']}: cached ({plate.source}: {plate.detail}; {len(live_inserts(rows))} proof windows)")
        return out, plate

    elements = build_elements(slot, plan, plate, rows)
    args: list[Any] = [*plate.input_args]
    graph = [plate.graph]
    n_in = plate.n_inputs
    cur = 0
    for el in elements:
        nxt = f"bg{cur + 1}"
        if isinstance(el, WindowEl):
            if el.res.path is None:
                el.res.path = make_stub_insert(el.res, ACCENTS[slot.scene["accent"]])
            w_args, w_graph = window_filters(el, n_in, fps, f"bg{cur}", nxt)
            args += w_args
            graph += w_graph
            n_in += 4
        else:
            k = n_in
            n_in += 1
            if el.sequence:
                args += ["-framerate", fps, "-i", el.path]
                chain = f"format=rgba,setpts=PTS+{el.t_in:.3f}/TB"
                if el.t_out is not None:
                    chain += f",tpad=stop_mode=clone:stop_duration={slot.dur:.3f}"
            else:
                args += ["-loop", "1", "-framerate", fps, "-t", f"{slot.dur:.3f}", "-i", el.path]
                chain = "format=rgba" + (f",fade=t=in:st={el.t_in:.3f}:d={el.fade}:alpha=1" if el.fade > 0 else "")
            if el.t_out is not None:
                chain += f",fade=t=out:st={max(el.t_in, el.t_out - FADE_OUT):.3f}:d={FADE_OUT}:alpha=1"
            x, y = el.position()
            enable = f":enable='lt(t,{el.t_out:.3f})'" if el.t_out is not None else ""
            graph.append(f"[{k}:v]{chain}[e{k}]")
            graph.append(f"[bg{cur}][e{k}]overlay=x='{x}':y='{y}':eval=frame:eof_action=repeat:format=auto{enable}[{nxt}]")
        cur += 1
    graph.append(f"[bg{cur}]format=yuv420p[v]")
    out.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg(
        [*args, "-filter_complex", ";".join(graph), "-map", "[v]", "-t", f"{slot.dur:.3f}", "-r", fps, "-an",
         *encode_args(str(r["scene_bitrate"])), out],
        f"render {slot.scene['id']}",
    )
    key_file.write_text(key)
    log(f"{slot.scene['id']}: rendered {slot.dur:.2f}s ({plate.source}: {plate.detail}; {len(live_inserts(rows))} proof windows)")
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
def build_voice_stem(slots: list[Slot], total: float) -> Path:
    """Narration only, placed on the global timeline (drives the presenter's live waveform strip)."""
    out = WORK / "audio" / "voice_stem.wav"
    key = sha([str(s.vo["wav"]) for s in slots], [round(s.vo_start, 3) for s in slots], round(total, 3), VERSION)
    key_file = out.with_suffix(".key")
    if out.exists() and key_file.exists() and key_file.read_text() == key:
        return out
    args: list[Any] = []
    graph: list[str] = []
    for i, s in enumerate(slots):
        args += ["-i", s.vo["wav"]]
        ms = int(round(s.vo_start * 1000))
        graph.append(f"[{i}:a]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=mono,adelay={ms}|{ms}[d{i}]")
    graph.append("".join(f"[d{i}]" for i in range(len(slots))) + f"amix=inputs={len(slots)}:normalize=0:dropout_transition=0,apad=whole_dur={total:.3f},atrim=0:{total:.3f}[stem]")
    out.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg([*args, "-filter_complex", ";".join(graph), "-map", "[stem]", "-ar", "48000", "-c:a", "pcm_s16le", out], "voice stem")
    key_file.write_text(key)
    return out


def presenter_overlay(plan: dict[str, Any], layer: PresenterLayer, slots: list[Slot], total: float, stem: Path,
                      first_input: int, src_label: str) -> tuple[list[Any], list[str], str]:
    """Filter fragments that lay the circular presenter (+ ring, chip, live waveform) over `src_label` as one continuous layer."""
    pcfg = plan["presenter"]
    keys = presenter_keyframes(plan, slots)
    ease = float(pcfg.get("ease_sec", 0.6))
    S, M = layer.size, PRES_MARGIN
    C = S + 2 * M
    r_px = float(layer.mask["r"])
    art = WORK / "art" / "presenter"
    art.mkdir(parents=True, exist_ok=True)
    draw_presenter_mask(S, layer.mask).save(art / "mask.png")
    draw_presenter_ring(S, layer.mask).save(art / "ring.png")
    chip_img = draw_chip(str(pcfg["chip"]))
    chip_img.save(art / "chip.png")
    dd = piecewise_expr(presenter_values(plan, keys, "d"), ease)
    cx = piecewise_expr(presenter_values(plan, keys, "cx"), ease)
    cy = piecewise_expr(presenter_values(plan, keys, "cy"), ease)
    fi = pcfg.get("fade_in", {})
    fi_at, fi_d = float(fi.get("at_sec", 0.3)), float(fi.get("dur_sec", 0.4))
    fo = float(pcfg.get("fade_out_before_end_sec", 1.2))
    fo_d = min(0.6, fo)
    fade = f"fade=t=in:st={fi_at:.3f}:d={fi_d:.3f}:alpha=1,fade=t=out:st={total - fo:.3f}:d={fo_d:.3f}:alpha=1"
    wave_w = 112
    i_v, i_m, i_r, i_c, i_s = (first_input + k for k in range(5))
    args: list[Any] = []
    if layer.is_still:
        args += ["-loop", "1", "-framerate", 30, "-t", f"{total:.3f}", "-i", layer.video]
    else:
        args += ["-i", layer.video]
    for p in (art / "mask.png", art / "ring.png", art / "chip.png"):
        args += ["-loop", "1", "-framerate", 30, "-t", f"{total:.3f}", "-i", p]
    args += ["-i", stem]
    k_expr = f"({dd})/{2 * r_px:.3f}"
    scale_expr = f"trunc({C}*{k_expr}/2)*2"
    g = [
        f"[{i_v}:v]fps=30,setpts=PTS-STARTPTS,scale={S}:{S}:flags=lanczos,format=rgba[pv0]",
        f"[{i_m}:v]format=gray[pm0]",
        "[pv0][pm0]alphamerge[pv1]",
        f"[pv1]pad={C}:{C}:{M}:{M}:color=black@0,format=rgba[pv2]",
        f"[{i_r}:v]format=rgba[ring]",
        "[pv2][ring]overlay=x=0:y=0:format=auto:shortest=1,format=rgba[pv3]",
        f"[pv3]{fade},scale=w='{scale_expr}':h='{scale_expr}':eval=frame:flags=lanczos[pv4]",
        f"[{src_label}][pv4]overlay=x='({cx})-w*{M + float(layer.mask['cx']):.3f}/{C}':y='({cy})-h*{M + float(layer.mask['cy']):.3f}/{C}'"
        f":eval=frame:format=auto:eof_action=pass[pa]",
        f"[{i_c}:v]format=rgba,{fade}[chip]",
        f"[pa][chip]overlay=x='({cx})-w/2':y='({cy})+({dd})/2+7':eval=frame:format=auto:eof_action=pass[pb]",
        f"[{i_s}:a]aformat=channel_layouts=mono,showwaves=s={wave_w}x{CHIP_H}:mode=cline:rate=30:colors=0x4FD8FF:draw=full:scale=sqrt,"
        f"format=rgba,{fade}[wave]",
        f"[pb][wave]overlay=x='({cx})-{chip_img.width / 2:.1f}-{wave_w + 12}':y='({cy})+({dd})/2+7':eval=frame:format=auto:eof_action=pass[pc]",
    ]
    return args, g, "pc"


def assemble_final(scene_files: list[Path], slots: list[Slot], total: float, master: Path, plan: dict[str, Any], out: Path,
                   presenter: Optional[PresenterLayer] = None, stem: Optional[Path] = None) -> None:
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
    args += ["-i", master]
    n_in = len(scene_files) + 1
    if presenter is not None and stem is not None:
        p_args, p_graph, prev = presenter_overlay(plan, presenter, slots, total, stem, n_in, prev)
        args += p_args
        graph += p_graph
    graph.append(f"[{prev}]fade=t=in:st=0:d=0.5,fade=t=out:st={total - 0.9:.3f}:d=0.9[v]")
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


# ----------------------------------------------------------------------------------------------------------------------
# QA frame probes
# ----------------------------------------------------------------------------------------------------------------------
def grab_frame(path: Path, t: float, *, scale: Optional[tuple[int, int]] = None, w: int = 1920, h: int = 1080) -> np.ndarray:
    """One RGB frame at time t as (h, w, 3) uint8."""
    vf = f"scale={scale[0]}:{scale[1]}:flags=lanczos" if scale else "null"
    ow, oh = scale if scale else (w, h)
    res = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-ss", f"{max(0.0, t):.3f}", "-i", str(path),
                          "-frames:v", "1", "-vf", vf, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True)
    if res.returncode != 0 or len(res.stdout) < ow * oh * 3:
        raise BuildError(f"could not grab a frame at {t:.2f}s from {path.name}")
    return np.frombuffer(res.stdout[: ow * oh * 3], dtype=np.uint8).reshape(oh, ow, 3)


def _gray(a: np.ndarray) -> np.ndarray:
    return a[..., 0] * 0.299 + a[..., 1] * 0.587 + a[..., 2] * 0.114


def _corr(a: np.ndarray, b: np.ndarray, mask: Optional[np.ndarray] = None) -> float:
    x, y = (a[mask], b[mask]) if mask is not None else (a.ravel(), b.ravel())
    x, y = x.astype(np.float64), y.astype(np.float64)
    if x.std() < 1.0 or y.std() < 1.0:
        return 1.0 if abs(x.mean() - y.mean()) < 20 else 0.0
    return float(np.corrcoef(x, y)[0, 1])


def check_insert_composited(out: Path, slot: Slot, res: InsertRes, plan: dict[str, Any]) -> dict[str, Any]:
    """The insert's own mid-frame, scaled to its slot, must reappear (luma correlation) inside the finished frame: proves the
    window really plays the insert and that the area is not black.  Stronger than diffing against a no-insert render.
    The final frame is compared with the insert frame at the same instant and one frame either side (frame-timing slack); if the
    midpoint lands on a dissolve inside the insert, two more instants half a second either side are tried."""
    x, y, w, h = (int(v) for v in zone(plan, res.slot))
    strip = 34 if res.slot == "stage" else 24
    box = (slice(y + strip + 10, y + h - 10), slice(x + 14, x + w - 14))
    mid = res.shown / 2.0
    best_corr, best_luma = -1.0, 0.0
    for off in (0.0, -0.5, 0.5):
        local = min(max(mid + off, 0.3), res.shown - 0.3)
        final = grab_frame(out, slot.start + res.t_in + local)
        luma = float(_gray(final[box]).mean())
        corr = max((_corr(_gray(final[box]), _gray(grab_frame(res.path, max(0.0, local + d), scale=(w, h), w=w, h=h)[strip + 10:h - 10, 14:w - 14]))
                    if res.path else 0.0) for d in (0.0, -1 / 30, 1 / 30))
        if corr > best_corr:
            best_corr, best_luma = corr, luma
        if best_corr >= 0.75 and best_luma > 10.0:
            break
    return {"id": res.id, "status": res.status, "mean_luma": round(best_luma, 1), "corr_with_insert": round(best_corr, 3),
            "passed": best_luma > 10.0 and best_corr >= 0.75}


def check_presenter_frame(out: Path, layer: PresenterLayer, plan: dict[str, Any], keys: list[tuple[float, str]], t: float) -> dict[str, Any]:
    """Presenter pixels inside the circle at global time t must match the presenter source frame (single sharp face)."""
    cxp, cyp, dd = presenter_geometry(plan, keys, t)
    half = int(round(0.80 * dd / 2))
    x0, y0 = int(round(cxp)) - half, int(round(cyp)) - half
    final = grab_frame(out, t)[y0:y0 + 2 * half, x0:x0 + 2 * half]
    if layer.is_still:
        src_full = np.asarray(Image.open(layer.video).convert("RGB").resize((layer.size, layer.size), Image.LANCZOS))
    else:
        src_full = grab_frame(layer.video, t, scale=(layer.size, layer.size), w=layer.size, h=layer.size)
    sh = 0.80 * float(layer.mask["r"])
    sx, sy = float(layer.mask["cx"]), float(layer.mask["cy"])
    crop = Image.fromarray(src_full).crop((sx - sh, sy - sh, sx + sh, sy + sh)).resize((2 * half, 2 * half), Image.LANCZOS)
    yy, xx = np.mgrid[0:2 * half, 0:2 * half]
    inside = np.hypot(xx - half + 0.5, yy - half + 0.5) <= half * 0.95
    luma = float(_gray(final)[inside].mean())
    corr = _corr(_gray(final), _gray(np.asarray(crop)), inside)
    return {"t": round(t, 3), "circle_d": round(dd, 1), "mean_luma": round(luma, 1), "corr_with_source": round(corr, 3),
            "passed": luma > 8.0 and corr >= 0.80}


def run_qa(out: Path, total: float, plan: dict[str, Any], vo_rows: list[dict[str, Any]], plates: list[Plate], *,
           final: bool, require_veo_ids: list[str], allow_fallback_voice: bool, slots: list[Slot],
           inserts: dict[str, list[InsertRes]], presenter: Optional[PresenterLayer], stubs_used: bool,
           guard_applies: bool) -> tuple[dict[str, Any], list[str]]:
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
    if guard_applies and abs(dur - FROZEN_TOTAL_SEC) > 0.25:
        failures.append(f"duration {dur:.2f}s differs from the frozen {FROZEN_TOTAL_SEC}s")
    if abs(loud["input_i"] - float(a["target_lufs"])) > float(a["lufs_tolerance"]):
        failures.append(f"loudness {loud['input_i']:.2f} LUFS is outside {a['target_lufs']} +/- {a['lufs_tolerance']}")
    if loud["input_tp"] > -0.5:
        failures.append(f"true peak {loud['input_tp']:.2f} dBTP is above -0.5")
    if final and not lo <= dur <= hi:
        failures.append(f"runtime {dur:.1f}s is outside the {lo:.0f}-{hi:.0f}s window")
    if final and off_voice and not allow_fallback_voice:
        failures.append(f"narration not in the 1.10x Vishnu voice for: {', '.join(off_voice)}")
    missing_required = [i for i in require_veo_ids if i in fallback_scenes]
    if missing_required:
        failures.append(f"--require-veo: fallback cards used for {', '.join(missing_required)}")
    if final and stubs_used:
        failures.append("a stub (insert or presenter) is present in a final build")
    if free_gib() < MIN_FREE_GIB:
        failures.append(f"free disk {free_gib():.1f} GiB is below the {MIN_FREE_GIB:.0f} GiB floor")

    by_slot = {s.scene["id"]: s for s in slots}
    insert_checks: list[dict[str, Any]] = []
    for sid, rows in inserts.items():
        for res in live_inserts(rows):
            chk = check_insert_composited(out, by_slot[sid], res, plan)
            insert_checks.append(chk)
            if not chk["passed"]:
                failures.append(f"insert {res.id}: frame at its midpoint does not show the insert (luma {chk['mean_luma']}, corr {chk['corr_with_insert']})")
    pres_checks: list[dict[str, Any]] = []
    if presenter is not None:
        keys = presenter_keyframes(plan, slots)
        times = [2.0, 115.0] + [s.start + float(r["crossfade_sec"]) / 2 for s in slots[1:]]
        for t in times:
            if t >= total - 1.4:
                continue
            chk = check_presenter_frame(out, presenter, plan, keys, t)
            pres_checks.append(chk)
            if not chk["passed"]:
                failures.append(f"presenter missing or doubled at t={t:.2f}s (luma {chk['mean_luma']}, corr {chk['corr_with_source']})")
    report = {
        "output": str(out), "final": final, "version": VERSION, "duration_sec": round(dur, 3), "runtime": f"{int(dur // 60)}:{dur % 60:04.1f}",
        "video": {"codec": v["codec_name"], "width": v["width"], "height": v["height"], "fps": f"{num}/{den}", "encoder": video_encoder()},
        "integrated_lufs": loud["input_i"], "true_peak_dbtp": loud["input_tp"], "size_mb": round(out.stat().st_size / 1e6, 1),
        "veo_scenes": [row["id"] for row, p in zip(vo_rows, plates) if p.source == "veo"], "fallback_scenes": fallback_scenes,
        "veo_tiers_present": {t: [i for i in plan["veo"]["tiers"].get(t, []) if i not in fallback_scenes] for t in TIERS},
        "narration": [{k: (str(val) if isinstance(val, Path) else val) for k, val in row.items()} for row in vo_rows],
        "presenter": None if presenter is None else {"mode": presenter.mode, "engine": presenter.engine, "qc": presenter.qc, "checks": presenter.checks,
                                                      "frame_checks": pres_checks},
        "inserts": [{"id": x.id, "scene": x.scene_id, "tier": x.tier, "kind": x.kind, "status": x.status, "slot": x.slot,
                     "provenance_count": len(x.provenance), "sha256": x.sha256[:16]} for rows in inserts.values() for x in live_inserts(rows)],
        "inserts_absent": [x.id for rows in inserts.values() for x in rows if x.status == "absent"],
        "insert_frame_checks": insert_checks,
        "stubs_used": stubs_used,
        "layout_lint": "passed",
        "gates_passed": not failures, "failures": failures,
    }
    return report, failures


# ----------------------------------------------------------------------------------------------------------------------
# Layout debug, status
# ----------------------------------------------------------------------------------------------------------------------
def layout_debug(plan: dict[str, Any], slots: list[Slot]) -> list[Path]:
    """work/layout_debug/scene_NN.png: the real art in its final positions with every zone box and presenter circle drawn."""
    out_dir = WORK / "layout_debug"
    out_dir.mkdir(parents=True, exist_ok=True)
    w, h = int(plan["render"]["width"]), int(plan["render"]["height"])
    lay = plan["layout"]
    errors, _ = lint_plan(plan, slots)
    written: list[Path] = []
    for slot in slots:
        sc = slot.scene
        accent = ACCENTS[sc["accent"]]
        img = Image.new("RGBA", (w, h), (10, 16, 32, 255))
        img.alpha_composite(draw_chrome(plan, slot, w, h))
        img.alpha_composite(draw_badge(sc), (LEFT_X - CARD_PAD, 112 - CARD_PAD))
        hl = draw_headline(sc)
        img.alpha_composite(hl, (LEFT_X - 30, 968 - hl.height))
        if sc.get("stat"):
            st = sc["stat"]
            sx, sy = (int(lay["callouts"]["x"]) - CARD_PAD, int(lay["callouts"]["top"]) - CARD_PAD) if st.get("slot") == "column" else (LEFT_X - CARD_PAD, 286 - CARD_PAD)
            path, is_seq = draw_stat_frames(st, accent, WORK / "art" / sc["id"] / "stat_dbg", int(plan["render"]["fps"]))
            last = sorted(path.parent.glob("stat_*.png"))[-1] if is_seq else path
            img.alpha_composite(Image.open(last).convert("RGBA"), (sx, sy))
        places, bottom = callout_layout(sc, plan)
        for p in places:
            img.alpha_composite(p.img, (int(lay["callouts"]["x"]) - CARD_PAD, int(p.y) - CARD_PAD))
        for i, pl in enumerate(sc.get("presenter_labels") or []):
            card = draw_label_card(str(pl["tag"]), str(pl["text"]), accent)
            img.alpha_composite(card, (1250 - card.width + CARD_PAD, 300 + 92 * i - CARD_PAD))
        d = ImageDraw.Draw(img)
        lf = font(18, "Medium", mono=True)

        def box(rect: Rect, colour: tuple[int, int, int], label: str) -> None:
            d.rectangle([rect[0], rect[1], rect[0] + rect[2], rect[1] + rect[3]], outline=(*colour, 255), width=3)
            d.text((rect[0] + 8, rect[1] + 6), label, font=lf, fill=(*colour, 255))

        has_stage = any(r.get("slot", "stage") == "stage" for r in sc.get("inserts") or [])
        has_pip = any(r.get("slot") == "pip" for r in sc.get("inserts") or [])
        if has_stage:
            box(zone(plan, "stage"), ACCENTS["cyan"], "STAGE 1040x585 " + ", ".join(r["id"] for r in sc["inserts"] if r.get("slot", "stage") == "stage")[:60])
        if has_pip:
            box(zone(plan, "pip"), ACCENTS["violet"], "PIP 432x243")
        cb = (float(lay["callouts"]["x"]), float(lay["callouts"]["top"]), float(lay["callouts"]["w"]), float(lay["callouts"]["max_bottom"]) - float(lay["callouts"]["top"]))
        box(cb, ACCENTS["amber"], f"CALLOUT COLUMN (bottom {bottom:.0f} <= {lay['callouts']['max_bottom']})")
        _top, _hh, hr = headline_geometry(sc)
        box(hr, ACCENTS["mint"], "HEADLINE")
        for state, colour in (("dock", ACCENTS["coral"]), ("hero", ACCENTS["coral"])):
            if state == "hero" and not any(k["state"] == "hero" and k["scene"] == sc["id"] for k in plan["presenter"]["keys"]):
                continue
            used = True
            g = plan["presenter"][state]
            r = g["d"] / 2
            d.ellipse([g["cx"] - r, g["cy"] - r, g["cx"] + r, g["cy"] + r], outline=(*colour, 255 if used else 90), width=3)
            d.text((g["cx"] - 60, g["cy"] - 10), f"PRESENTER {state.upper()}", font=lf, fill=(*colour, 255 if used else 90))
        d.text((70, 20), f"{sc['id']} · {slot.dur:.2f}s · lint: {'FAIL' if any(e.startswith(sc['id']) for e in errors) else 'OK'}", font=lf, fill=(*WHITE, 255))
        path = out_dir / f"{sc['id']}.png"
        img.convert("RGB").save(path)
        written.append(path)
    return written


def print_status(plan: dict[str, Any], slots: list[Slot], total: float) -> None:
    manifest = load_inserts_manifest(plan)
    log(f"inserts manifest: {'found' if manifest else 'NOT found'} ({len(manifest)} entries)")
    by_tier: dict[str, list[str]] = {t: [] for t in TIERS}
    for slot in slots:
        for row in slot.scene.get("inserts") or []:
            e = manifest.get(str(row["id"]))
            ok = bool(e and e.get("status") == "final" and (HERE / "inserts" / "out" / str(e.get("file", "_"))).exists())
            by_tier[str(row["tier"])].append(f"{row['id']}={'final' if ok else ('stub' if e else 'missing')}")
    for t in TIERS:
        n_ok = sum(x.endswith("final") for x in by_tier[t])
        log(f"  {t}: {n_ok}/{len(by_tier[t])} final" + ("" if n_ok == len(by_tier[t]) else "  missing/stub: " + ", ".join(x for x in by_tier[t] if not x.endswith("final"))))
    layer, errs, _ = load_presenter(plan, slots, total, require="none", allow_stubs=False, draft_voice=False)
    log("presenter: " + (f"{layer.mode} · engine {layer.engine} · {', '.join(layer.checks)}" if layer else "NOT ready" + (f" ({'; '.join(errs)})" if errs else " (no manifest)")))
    clips = [sc["id"] for sc in plan["scenes"] if (VEO_DIR / f"{sc['id']}.mp4").exists()]
    log(f"Veo plates present: {len(clips)}/10 {clips}")


# ----------------------------------------------------------------------------------------------------------------------
def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--vo", choices=("synth", "draft"), default="synth",
                    help="synth = the frozen narration/*.wav (local 1.10x Vishnu voice, default); draft = macOS `say` (writes *_DRAFT.mp4)")
    ap.add_argument("--plan-only", action="store_true", help="print the timeline from the frozen narration files; render nothing")
    ap.add_argument("--lint", action="store_true", help="schema, layout, timeline-table and brand lint, then exit")
    ap.add_argument("--layout-debug", action="store_true", help="write work/layout_debug/scene_NN.png with every zone box and presenter circle")
    ap.add_argument("--export-prompts", action="store_true", help="write veo_prompts.md (tiered, Act A lengths, follow-up inserts) and exit")
    ap.add_argument("--status", action="store_true", help="report which Track A / Track B inputs are ready, then exit")
    ap.add_argument("--integrate", action="store_true",
                    help="final integration build from the real Track A presenter + Track B inserts (no stubs; fails closed with a readiness report)")
    ap.add_argument("--allow-stubs", action="store_true", help="replace any missing insert / presenter by a labelled stub; output is *_DRAFT.mp4 only")
    ap.add_argument("--stub-all", action="store_true", help="with --allow-stubs: ignore Track A/B outputs on disk and stub every insert and the presenter (C-only smoke test)")
    ap.add_argument("--require-inserts", choices=("none", *TIERS), default=None,
                    help="fail unless every insert of this tier or better is final (default: plan inserts.required_tier = P0)")
    ap.add_argument("--require-presenter", choices=("none", "any", "still", "lipsync"), default="any",
                    help="fail unless the presenter layer is at least this good (lipsync > still > any; default any)")
    ap.add_argument("--require-veo", nargs="?", const="all", default="none", choices=("none", *TIERS[:2], "all"),
                    help="fail if Veo plates of that tier (P0, P1 = P0+P1) are missing; bare flag = all (default none)")
    ap.add_argument("--allow-fallback-voice", action="store_true", help="accept narration from a non-Vishnu fallback engine")
    ap.add_argument("--force", action="store_true", help="re-render every scene even if its cache key matches")
    args = ap.parse_args(argv)

    try:
        plan = load_plan()
        if args.export_prompts:
            log(f"wrote {export_prompts(plan)}")
            return 0
        frozen_slots, frozen_total = build_timeline(plan, frozen_vo_rows(plan))
        if args.lint or args.layout_debug:
            drift = timeline_guard(frozen_slots, frozen_total)
            errors, warns = lint_plan(plan, frozen_slots)
            for w_ in warns:
                log(f"lint warning: {w_}")
            if drift:
                errors = [f"frozen table is inconsistent with the lead+voice+tail formula: {d}" for d in drift] + errors
            if args.layout_debug:
                paths = layout_debug(plan, frozen_slots)
                log(f"layout debug: {len(paths)} PNGs in {paths[0].parent}")
            if errors:
                raise BuildError("lint failed:\n  - " + "\n  - ".join(errors))
            log(f"lint passed: schema v2, {sum(len(sc.get('inserts') or []) for sc in plan['scenes'])} inserts, no zone/time overlaps, "
                f"callouts <= y{plan['layout']['callouts']['max_bottom']}, Act A >= {plan['layout']['act_a_min_sec']}s, brand text clean, "
                f"frozen table {frozen_total}s consistent")
            return 0

        removed = zero_cost_env(plan)
        log(f"zero-cost environment: removed {removed or 'no'} paid API key(s); engine={os.environ['VIDX_TTS_ENGINE']} {os.environ['VIDX_CREATOR_SPEED']}")
        draft_voice = args.vo == "draft"
        vo_rows = narrate(plan, "plan" if args.plan_only else args.vo, allow_fallback_voice=args.allow_fallback_voice)
        slots, total = build_timeline(plan, vo_rows)
        guard_applies = not draft_voice and all(str(r["engine"]) != "estimate" for r in vo_rows)
        print_timeline(slots, total, guard=guard_applies)
        if guard_applies:
            drift = timeline_guard(slots, total)
            if drift:
                raise BuildError("timeline drift vs the frozen v1 table (presenter would be out of sync):\n  - " + "\n  - ".join(drift))
            log("timeline guard: all 10 scenes and the total match the frozen table within one frame")
        if args.status:
            print_status(plan, slots, total)
            return 0
        if args.plan_only:
            missing = [sc["id"] for sc in plan["scenes"] if not (VEO_DIR / f"{sc['id']}.mp4").exists()]
            log(f"Veo plates present: {len(plan['scenes']) - len(missing)}/10" + (f" (fallback cards for {', '.join(missing)})" if missing else ""))
            return 0

        errors, warns = lint_plan(plan, slots)
        for w_ in warns:
            log(f"lint warning: {w_}")
        if errors:
            raise BuildError("layout lint failed:\n  - " + "\n  - ".join(errors))
        if free_gib() < MIN_FREE_GIB:
            raise BuildError(f"only {free_gib():.1f} GiB free; the build keeps the {MIN_FREE_GIB:.0f} GiB SSD floor")

        if args.stub_all:
            args.allow_stubs = True
        if args.integrate and args.allow_stubs:
            raise BuildError("--integrate builds from real inputs only; drop --allow-stubs")
        req_inserts = args.require_inserts or str(plan["inserts"]["required_tier"])
        req_presenter = args.require_presenter
        need_veo = {"none": [], "P0": plan["veo"]["tiers"]["P0"], "P1": plan["veo"]["tiers"]["P0"] + plan["veo"]["tiers"]["P1"],
                    "all": [sc["id"] for sc in plan["scenes"]]}[args.require_veo]
        missing_veo = [i for i in need_veo if not (VEO_DIR / f"{i}.mp4").exists()]
        problems: list[str] = []
        if missing_veo:
            problems.append(f"--require-veo {args.require_veo}: missing veo_clips for {', '.join(missing_veo)}")
        inserts, ins_errors = resolve_inserts(plan, slots, require_tier=req_inserts, allow_stubs=args.allow_stubs, stub_all=args.stub_all)
        problems += ins_errors
        presenter, pres_errors, want_stub = load_presenter(plan, slots, total, require=req_presenter, allow_stubs=args.allow_stubs, draft_voice=draft_voice, stub_all=args.stub_all)
        problems += pres_errors
        if problems:
            raise BuildError("inputs are not ready:\n  - " + "\n  - ".join(problems) + "\n  (run with --status for the full readiness table)")
        if want_stub:
            presenter = make_stub_presenter(total)
        for sc_rows in inserts.values():
            for res in sc_rows:
                if res.status == "stub" and res.path is None:
                    res.path = make_stub_insert(res, ACCENTS[next(s.scene["accent"] for s in slots if s.scene["id"] == res.scene_id)])
                    res.sha256 = f"stub-{res.shown:.2f}"
        stubs_used = want_stub or any(x.status == "stub" for rows in inserts.values() for x in rows)
        final_build = (not draft_voice) and not stubs_used
        stem_name = Path(plan["output"]).stem
        out = HERE / (plan["output"] if final_build else f"{stem_name}_DRAFT.mp4")
        if stubs_used:
            log("STUBS in this build: output is DRAFT only")

        rendered = [render_scene(s, plan, inserts[s.scene["id"]], force=args.force) for s in slots]
        scene_files, plates = [x[0] for x in rendered], [x[1] for x in rendered]
        master, audio_report = build_audio(slots, total, plan)
        v1_master = ARCHIVE_V1 / "master_v1.wav"
        audio_report["master_sha256"] = file_sha256(master)
        audio_report["master_equals_v1"] = bool(v1_master.exists() and file_sha256(v1_master) == audio_report["master_sha256"])
        log(f"audio master sha256 {'EQUALS' if audio_report['master_equals_v1'] else 'differs from'} archive/v1/master_v1.wav")
        stem = build_voice_stem(slots, total) if presenter is not None else None
        assemble_final(scene_files, slots, total, master, plan, out, presenter, stem)
        write_srt(slots, out.with_suffix(".srt"))
        report, failures = run_qa(out, total, plan, vo_rows, plates, final=final_build, require_veo_ids=need_veo,
                                  allow_fallback_voice=args.allow_fallback_voice, slots=slots, inserts=inserts, presenter=presenter,
                                  stubs_used=stubs_used, guard_applies=guard_applies)
        report["audio"] = audio_report
        report["require"] = {"inserts": req_inserts, "presenter": req_presenter, "veo": args.require_veo}
        (REPORT_JSON if final_build else HERE / "build_report_DRAFT.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        log(f"{out.name}: {report['runtime']} · {report['integrated_lufs']:.2f} LUFS · {report['size_mb']} MB · "
            f"Veo plates {len(report['veo_scenes'])}/10 · proof windows {len(report['inserts'])}/27 · presenter {presenter.mode if presenter else 'none'}")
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
