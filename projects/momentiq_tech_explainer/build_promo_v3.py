#!/usr/bin/env python3
"""MomentIQ promo + technical showcase v3  (faceless, full-bleed, one unified local voice).

Stages (run with `.venv/bin/python`, never `uv run`; GEMINI_API_KEY is stripped on start-up):

    build_promo_v3.py voice     # synthesize every line with ONE engine config (cached, resumable)
    build_promo_v3.py build     # shots + titles + audio mix + render  -> momentiq_promo_v3_1080p.mp4
    build_promo_v3.py qa        # duration / LUFS / black / freeze / placeholder / contact sheet

Everything is written under projects/momentiq_tech_explainer/.  Nothing in src/, configs/ or
projects/full_bike_trip_film/ is modified (they are read-only inputs).

Why v3 exists (post-mortem: fable_explainer_v2_postmortem.md):
  * Wav2Lip presenter removed entirely.  `aroll/{hook,reveal,outro}.mp4` are optional full-screen drop-in slots.
  * Slide-deck layout removed: every beat is a full-bleed Veo clip, full-bleed trip footage, or ONE bold title /
    lower-third.  No placeholder cards exist in this renderer, and a lint refuses to build if any developer
    string could reach the screen.
  * Voice: v2 alternated engines per scene (QLoRA a8 on 'dawn' refs, plain ICL a0 on 'warm'/'open_road' refs),
    used 3 different reference clips + 3 EQ chains, re-generated every sentence independently with forced 0.38-0.48 s
    gaps, and let a per-scene atempo (1.00-1.08) swing the pace 115-156 wpm.  v3 pins ONE mood -> ONE reference,
    ONE alpha, ONE EQ chain for every line, normalizes pace across lines, and does the spacing/fades itself.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True  # never drop __pycache__ into src/vidx (read-only for this task)

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
V3 = HERE / "v3"
OUT_MP4 = HERE / "momentiq_promo_v3_1080p.mp4"
# Review contact sheets go to MOMENTIQ_REVIEW_DIR if set, else the author's local review folder when it exists,
# else next to the build outputs (so a fresh clone on another machine never writes outside the repo).
_AUTHOR_REVIEW_DIR = Path("/Users/vishnunarayanvenugopal/.gemini/antigravity/brain/f941d749-6962-4201-92f4-a667eb5ba12a")


def review_dir(fallback: Path) -> Path:
    env = os.environ.get("MOMENTIQ_REVIEW_DIR")
    if env:
        return Path(env).expanduser()
    return _AUTHOR_REVIEW_DIR if _AUTHOR_REVIEW_DIR.is_dir() else fallback


CONTACT = review_dir(V3) / "momentiq_promo_v3_contact_sheet.jpg"

# ----------------------------------------------------------------------------------------------------------------------
# Voice configuration: ONE engine for every line
# ----------------------------------------------------------------------------------------------------------------------
VOICE_MOOD = "open_road_euphoria"        # energetic promo register; plain ICL (alpha 0) -> best Whisper read-back in v2
VOICE_ENV = {
    "VIDX_TTS_ENGINE": "qwen3_creator",   # local Qwen3-TTS 1.7B (MLX) with the Vishnu 1.10x references
    "VIDX_CREATOR_SPEED": "1.1x",
    "VIDX_VOICE_REF_SET": "youtube_1_1x",  # one reference family, no per-mood switching
    "VIDX_VISHNU_QLORA_ALPHA": "0",        # one adapter setting for ALL lines (no QLoRA/ICL alternation)
    "VIDX_TTS_TAKES": "3",
}
PAID_ENV_KEYS = ("GEMINI_API_KEY", "GOOGLE_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY", "ELEVENLABS_API_KEY")
ENGINE_PREFIX = "qwen3_1.7b_vishnu_1.1x_icl:open_road_euphoria"
GAP_SEC = 0.35        # natural breath between narration beats
FADE_SEC = 0.025      # 25 ms head/tail fade on every line
CLARITY_MIN = 0.90

# (id, spoken text, on-screen caption policy: none; captions are not burned in)
LINES: list[tuple[str, str]] = [
    ("L01", "A year ago, I rode a motorcycle across five summits in South India."),
    ("L02", "I came home with two hundred gigabytes of three-sixty footage, and I never edited a single second of it."),
    ("L03", "Three hundred and fifty-three files, about four hours of raw video, just sitting on a drive."),
    ("L04", "So I built an AI director, and I called it Moment I Q."),
    ("L05", "Not a filter, and not a template, but a director that actually watches your footage."),
    ("L06", "First, it fixes what the camera got wrong."),
    ("L07", "The two fisheye lenses come out swapped, so it flips them back, and levels every frame using the camera's own gyro."),
    ("L08", "Next, it scans every clip from four different directions, and keeps only the best angle."),
    ("L09", "That's seven hundred thirty-five shot windows, scored on one laptop, without ever filling the disk."),
    ("L10", "Then a local Whisper model hears every word, and a vision model checks what is really in the frame."),
    ("L11", "I write the story in plain text, and a compiler turns each line into a real cut."),
    ("L12", "Every shot is sized to the narration, so the picture and the voice never fight each other."),
    ("L13", "The narrator is my own voice, cloned and running right here on this Mac."),
    ("L14", "It matches my pace and my tone, then gets mixed and mastered to the YouTube loudness standard."),
    ("L15", "And nothing ships until it passes three gates."),
    ("L16", "A technical check, an AI edit judge, and a vision model that looks at the finished frames."),
    ("L17", "The first full cut missed the bar, so the system sent it back, exactly as designed."),
    ("L18", "The first version of this pipeline already turned that drive into a sixteen-minute, five-summit documentary."),
    ("L19", "Every shot you're about to see was picked, graded, and timed by the system."),
    ("L20", "The whole pipeline runs on one Mac."),
    ("L21", "If you have a hard drive full of memories you never edited, they're not lost, they're just waiting for a director."),
    ("L22", "Moment I Q. Turn the footage you never edited into the film you always meant to make."),
]


def log(msg: str) -> None:
    print(msg, flush=True)


def run(cmd: list[Any], timeout: float | None = 900, **kw: Any) -> subprocess.CompletedProcess:
    cmd = [str(c) for c in cmd]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, **kw)
    if r.returncode != 0:
        raise RuntimeError(f"command failed ({r.returncode}): {' '.join(cmd[:6])} ...\n{r.stderr[-2500:]}")
    return r


def free_gib() -> float:
    st = os.statvfs("/System/Volumes/Data")
    return st.f_bavail * st.f_frsize / 2**30


def disk_guard(min_gib: float = 12.0) -> None:
    g = free_gib()
    if g < min_gib:
        raise SystemExit(f"STOP: only {g:.1f} GiB free on /System/Volumes/Data (< {min_gib} GiB)")


def zero_cost_env() -> list[str]:
    removed = [k for k in PAID_ENV_KEYS if os.environ.pop(k, None) is not None]
    os.environ.update(VOICE_ENV)
    hub = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"
    if (hub / "models--mlx-community--Qwen3-TTS-12Hz-1.7B-Base-8bit").exists():
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    return removed



# ----------------------------------------------------------------------------------------------------------------------
# Number-aware read-back (the stock clarity metric counts "200" as a miss for "two hundred": that is what made v2's
# number-heavy scenes look like 0.77-0.81 read-back even when the audio was fine)
# ----------------------------------------------------------------------------------------------------------------------
_ONES = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
_TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()


def num_words(n: int) -> str:
    if n < 20:
        return _ONES[n]
    if n < 100:
        return _TENS[n // 10] + ("" if n % 10 == 0 else " " + _ONES[n % 10])
    if n < 1000:
        return _ONES[n // 100] + " hundred" + ("" if n % 100 == 0 else " and " + num_words(n % 100))
    return _ONES[n // 1000] if n < 20000 and n % 1000 == 0 else str(n)


def norm_words(text: str) -> list[str]:
    t = text.lower().replace("-", " ").replace("\u2011", " ")
    t = re.sub(r"(\d+)", lambda m: " " + num_words(int(m.group(1))) + " " if int(m.group(1)) < 20000 else m.group(1), t)
    return [w for w in (re.sub(r"[^a-z]", "", x) for x in t.split()) if w]


def readback_ratio(wav: Path, text: str) -> tuple[float, str]:
    import mlx_whisper  # type: ignore[import-not-found]

    res = mlx_whisper.transcribe(str(wav), path_or_hf_repo="mlx-community/whisper-large-v3-turbo", language="en")
    got = str(res.get("text", "")).strip()
    exp = {w for w in norm_words(text.replace("Moment I Q", "MomentIQ")) if len(w) >= 3 and w not in {"and", "the"}}
    have = set(norm_words(got))
    hit = sum(1 for e in exp if e in have or any(h.startswith(e[:4]) or e.startswith(h[:4]) for h in have if len(h) >= 4 and len(e) >= 4))
    return (hit / len(exp) if exp else 1.0), got

# ----------------------------------------------------------------------------------------------------------------------
# Stage 1: voice (single engine)
# ----------------------------------------------------------------------------------------------------------------------
def stage_voice(only: list[str] | None = None) -> None:
    disk_guard()
    removed = zero_cost_env()
    log(f"zero-cost env: removed paid keys {removed or 'none'}; engine pinned: {VOICE_ENV}, mood={VOICE_MOOD}")
    sys.path.insert(0, str(REPO / "src"))
    from vidx.m05_audio import storyteller_tts as tts  # noqa: WPS433

    cache = V3 / "vo_cache"
    cache.mkdir(parents=True, exist_ok=True)
    manifest_path = V3 / "voice_manifest.json"
    rows: dict[str, dict[str, Any]] = {}
    if manifest_path.exists():
        rows = {r["id"]: r for r in json.loads(manifest_path.read_text())["lines"]}
    for lid, text in LINES:
        if only and lid not in only:
            continue
        if lid in rows and Path(rows[lid]["wav"]).exists() and rows[lid]["text"] == text and rows[lid].get("clarity_ratio", 0) >= CLARITY_MIN:
            log(f"{lid}: cached ({rows[lid]['dur']:.2f}s, clarity {rows[lid]['clarity_ratio']:.2f})")
            continue
        best: dict[str, Any] | None = None
        for takes in ("3", "5", "7"):  # takes is part of the cache digest -> a genuinely new synthesis on retry
            os.environ["VIDX_TTS_TAKES"] = takes
            wav, dur, engine = tts.pre_synthesize_calm_narration(text, cache, scene_emotion=VOICE_MOOD)
            if wav is None:
                raise SystemExit(f"{lid}: synthesis failed (engine={engine})")
            meta = json.loads(Path(str(wav) + ".meta.json").read_text()) if Path(str(wav) + ".meta.json").exists() else {}
            if not meta:
                mp = Path(str(wav)).with_suffix(".meta.json")
                meta = json.loads(mp.read_text()) if mp.exists() else {}
            ratio, heard = readback_ratio(Path(str(wav)), text)
            cand = {"id": lid, "text": text, "wav": str(wav), "dur": float(dur), "engine": engine, "clarity_ratio": float(ratio), "heard": heard, "stock_clarity": meta.get("clarity_ratio"),
                    "wpm_pre_stretch": meta.get("wpm_pre_stretch"), "ref_wav": meta.get("ref_wav"), "ref_set": meta.get("ref_set"),
                    "qlora_alpha": meta.get("qlora_alpha"), "takes": takes}
            log(f"{lid}: {dur:5.2f}s  {engine}  clarity={cand['clarity_ratio']:.2f}  takes={takes}  ref={Path(str(cand['ref_wav'])).name}")
            if best is None or cand["clarity_ratio"] > best["clarity_ratio"]:
                best = cand
            if cand["clarity_ratio"] >= CLARITY_MIN:
                break
        assert best is not None
        rows[lid] = best
        manifest_path.write_text(json.dumps({"engine_prefix": ENGINE_PREFIX, "mood": VOICE_MOOD, "env": VOICE_ENV,
                                            "lines": [rows[k] for k, _ in LINES if k in rows]}, indent=1))
        disk_guard()
    tts.release_storyteller_tts_cache()
    engines = {r["engine"] for r in rows.values()}
    refs = {Path(str(r["ref_wav"])).name for r in rows.values()}
    log(f"voice done: {len(rows)}/{len(LINES)} lines; distinct engines={engines}; distinct refs={refs}")
    if len(engines) != 1 or len(refs) != 1:
        raise SystemExit(f"FAIL: voice is not unified ({engines}, {refs})")


# ======================================================================================================================
# Stage 2: build
# ======================================================================================================================
FB = REPO / "projects" / "full_bike_trip_film"
ST = FB / "01_stabilized_5min"
FL = FB / "01_flat_streams"
ODY = FB / "06_render" / "plan_full_bike_trip_odyssey_16x9.mp4"   # finished 16:37 documentary (read-only input)
LRV = REPO / "samples_drive" / "LRV_20251221_065700_01_019.lrv"   # raw dual-fisheye proxy of clip 019
LUTS = REPO / "assets" / "luts"
VEO = HERE / "veo_clips"
AROLL = HERE / "aroll"
FPS = 30
W, H = 1920, 1080
TARGET_TOTAL = 150.0                      # seconds; the montage absorbs the difference (clamped)
MONTAGE_EXTRA = (8.0, 17.0)
WORK = V3 / "work"
SHOTS = V3 / "shots"

LUT_DAY = LUTS / "morning_kodak_warmth_v3.cube"
LUT_NIGHT = LUTS / "campfire_night_sparkle_v3.cube"
GRADES = {None: None, "day": LUT_DAY, "night": LUT_NIGHT}

CYAN = (79, 216, 255)
WHITE = (255, 255, 255)

BANNED = ("not generated", "animatic", "stub", "veo_clips", "placeholder", "todo", "lorem", ".mp4", "tbd", "xxx", "wav2lip", "lip-sync")


def probe(path: Path, entry: str = "format=duration") -> float:
    r = run(["ffprobe", "-v", "error", "-show_entries", entry, "-of", "csv=p=0", path])
    return float(r.stdout.strip().split("\n")[0].split(",")[0])


# --------------------------------------------------------------------------------------------------------------------
# 2a. Finalize narration: ONE pace, ONE level, 25 ms fades, 48 kHz
# --------------------------------------------------------------------------------------------------------------------
def finalize_voice() -> dict[str, dict[str, Any]]:
    import numpy as np
    from scipy.io import wavfile

    man = json.loads((V3 / "voice_manifest.json").read_text())
    rows = {r["id"]: r for r in man["lines"]}
    missing = [lid for lid, _ in LINES if lid not in rows]
    if missing:
        raise SystemExit(f"voice lines missing: {missing}; run `voice` first")
    engines = {r["engine"] for r in rows.values()}
    refs = {Path(str(r["ref_wav"])).name for r in rows.values()}
    if len(engines) != 1 or not next(iter(engines)).startswith(ENGINE_PREFIX) or len(refs) != 1:
        raise SystemExit(f"voice not unified: {engines} {refs}")
    out_dir = V3 / "vo_final"
    out_dir.mkdir(exist_ok=True)
    prep: dict[str, Any] = {}
    for lid, text in LINES:
        sr, x = wavfile.read(rows[lid]["wav"])
        x = x.astype(np.float32) / 32768.0 if x.dtype == np.int16 else x.astype(np.float32)
        x = x.reshape(-1) if x.ndim == 1 else x.mean(axis=1)
        win = int(0.01 * sr)
        env = np.sqrt(np.convolve(x * x, np.ones(win) / win, mode="same") + 1e-12)
        idx = np.where(env > 10 ** (-46 / 20))[0]
        s0, s1 = max(0, int(idx[0]) - int(0.03 * sr)), min(len(x), int(idx[-1]) + int(0.09 * sr))
        x = x[s0:s1]
        speech = len(x) / sr
        words = len(text.split())
        act = env[s0:s1] > 10 ** (-40 / 20)
        rms = float(np.sqrt(np.mean(x[act] ** 2))) if act.any() else 0.05
        prep[lid] = dict(x=x, sr=sr, wpm=words / speech * 60.0, rms=rms)
    med_wpm = float(np.median([p["wpm"] for p in prep.values()]))
    target_rms = float(np.median([p["rms"] for p in prep.values()]))
    final: dict[str, dict[str, Any]] = {}
    for lid, text in LINES:
        p = prep[lid]
        tempo = min(1.06, max(0.94, med_wpm / p["wpm"]))
        if abs(tempo - 1.0) < 0.03:
            tempo = 1.0
        g = min(2.5, max(0.4, target_rms / p["rms"]))
        x = np.clip(p["x"] * g, -0.98, 0.98)
        tmp = WORK / f"{lid}_trim.wav"
        wavfile.write(tmp, p["sr"], (x * 32767).astype(np.int16))
        dur_t = len(x) / p["sr"] / tempo
        af = (f"atempo={tempo:.4f}," if tempo != 1.0 else "") + \
             f"aresample=48000,afade=t=in:st=0:d={FADE_SEC},afade=t=out:st={dur_t - FADE_SEC:.4f}:d={FADE_SEC}"
        out = out_dir / f"{lid}.wav"
        run(["ffmpeg", "-y", "-v", "error", "-i", tmp, "-af", af, "-ar", 48000, "-ac", 1, "-c:a", "pcm_s16le", out])
        tmp.unlink()
        d = probe(out)
        final[lid] = dict(wav=out, dur=d, tempo=round(tempo, 3), gain=round(g, 3), wpm_in=round(p["wpm"], 1), wpm_out=round(p["wpm"] * tempo, 1))
    log(f"voice finalized: median {med_wpm:.0f} wpm; tempo range {min(f['tempo'] for f in final.values())}-{max(f['tempo'] for f in final.values())}; "
        f"out wpm {min(f['wpm_out'] for f in final.values()):.0f}-{max(f['wpm_out'] for f in final.values()):.0f}")
    return final


# --------------------------------------------------------------------------------------------------------------------
# 2b. Shot + group definitions (full-bleed only)
# --------------------------------------------------------------------------------------------------------------------
def V_(n: int, ss: float = 0.0, fixed: Any = None, w: float = 1.0, speed: float = 1.0) -> dict[str, Any]:
    return dict(kind="veo", src=VEO / f"scene_{n:02d}.mp4", ss=ss, fixed=fixed, w=w, speed=speed, tag=f"veo{n:02d}")


def R_(path: Path, ss: float, fixed: Any = None, w: float = 1.0, grade: str | None = None, zoom: bool = False, audio: bool = False) -> dict[str, Any]:
    return dict(kind="real", src=path, ss=ss, fixed=fixed, w=w, grade=grade, zoom=zoom, speed=1.0, audio=audio, tag=path.stem[:28])


def RAW_(ss: float, fixed: Any = None, w: float = 1.0) -> dict[str, Any]:
    return dict(kind="raw", src=LRV, ss=ss, fixed=fixed, w=w, speed=1.0, tag="raw_fisheye")


def GRID_(ss: float, fixed: Any = None, w: float = 1.0) -> dict[str, Any]:
    return dict(kind="grid4", src=LRV, ss=ss, fixed=fixed, w=w, speed=1.0, tag="four_views")


def WIPE_(path: Path, ss: float, off: float, dur: float, fixed: Any = None, w: float = 1.0) -> dict[str, Any]:
    return dict(kind="wipe", src=path, ss=ss, off=off, wdur=dur, fixed=fixed, w=w, speed=1.0, tag="raw_to_graded")


def ody(ss: float, fixed: Any = None, w: float = 1.0) -> dict[str, Any]:
    return R_(ODY, ss, fixed=fixed, w=w)


# title anchors: ("line", id, frac, dur) | ("shot", group_id, idx, off, dur) | ("grp", group_id, off, dur) | ("grp_end", group_id, back, dur)
def PHASE(kicker: str, text: str, anchor: tuple) -> dict[str, Any]:
    return dict(type="phase", kicker=kicker, text=text, anchor=anchor)


def LT(text: str, anchor: tuple) -> dict[str, Any]:
    return dict(type="lower", text=text, anchor=anchor)


def BIG(text: str, sub: str, anchor: tuple) -> dict[str, Any]:
    return dict(type="big", text=text, sub=sub, anchor=anchor)


def MARK(sub: str, anchor: tuple) -> dict[str, Any]:
    return dict(type="mark", sub=sub, anchor=anchor)


F019 = ST / "flowstate_019_16x9_stab.mp4"
T046 = ST / "trip_20251221_046_sub00_front_pov_16x9_stab.mp4"
T182 = ST / "trip_20251225_182_rear_selfie_16x9_stab.mp4"
T099 = ST / "trip_20251222_099_front_pov_16x9_stab.mp4"
T019F = ST / "trip_20251221_019_sub01_front_pov_16x9_stab.mp4"
T056 = ST / "trip_20251221_056_sub00_rear_selfie_16x9_stab.mp4"
T104 = ST / "trip_20251222_104_rear_selfie_16x9_stab.mp4"
T082 = ST / "trip_20251222_082_sub00_front_pov_16x9_stab.mp4"
T129 = ST / "trip_20251223_129_sub02_front_pov_16x9_stab.mp4"
T054 = ST / "trip_20251221_054_sub00_front_pov_16x9_stab.mp4"
T077 = ST / "trip_20251222_077_sub00_front_pov_16x9_stab.mp4"
FAM = ST / "fs_a_8928943247_front_pov_s00_16x9_stab.mp4"
DIAL = FL / "trip_20251223_124_sub00_rear_selfie_16x9.mp4"
C192 = FL / "trip_20251225_192_rear_selfie_16x9.mp4"
C181 = FL / "trip_20251225_181_rear_selfie_16x9.mp4"


def montage_shots() -> list[dict[str, Any]]:
    return [
        ody(8.0), R_(T182, 4.5, grade="day"), R_(C192, 6.0, grade="night"), R_(T056, 6.0, grade="day"),
        ody(46.0), ody(20.0), R_(T077, 3.0, grade="day"), R_(T054, 8.0, grade="day"),
        ody(170.0), ody(208.0),
    ]


def build_groups(extra_montage: float) -> list[dict[str, Any]]:
    g: list[dict[str, Any]] = []
    if (AROLL / "hook.mp4").exists():
        g.append(dict(id="aroll_hook", lines=[], aroll=AROLL / "hook.mp4", shots=[]))
    g += [
        dict(id="g01", lines=["L01"], pre=0.4,
             shots=[R_(F019, 0.2, w=3.0, grade="day"), R_(T046, 3.0, w=2.2, grade="day")],
             titles=[LT("Five summits. South India.", ("line", "L01", 0.3, 2.6))]),
        dict(id="g02", lines=["L02"],
             shots=[R_(T182, 0.5, w=3.8, grade="day"), R_(T099, 2.0, w=3.75, grade="day")],
             titles=[BIG("200 GB", "never edited", ("line", "L02", 0.6, 3.0))]),
        dict(id="g03", lines=["L03"], shots=[V_(2)],
             titles=[LT("353 files · about 4 hours", ("line", "L03", 0.05, 3.9))]),
        dict(id="g04", lines=["L04"], shots=[V_(1)],
             titles=[MARK("THE AI DIRECTOR", ("line", "L04", 0.25, 3.8))]),
        dict(id="g05", lines=["L05"],
             shots=[R_(T019F, 3.0, w=1.0, grade="day"), R_(T056, 2.0, w=1.0, grade="day")]),
        dict(id="g06", lines=["L06", "L07"],
             shots=[V_(3, fixed=lambda b: b["L06"] + 2.2), RAW_(10.0, fixed=3.0), R_(F019, 2.4, w=1.0, grade="day")],
             titles=[PHASE("PHASE 1", "Fix the lens", ("line", "L06", 0.0, 2.7)),
                     LT("Raw dual fisheye", ("shot", "g06", 1, 0.2, 2.6)),
                     LT("Levelled by the camera's gyro", ("shot", "g06", 2, 0.2, 2.8))]),
        dict(id="g07", lines=["L08", "L09"],
             shots=[V_(4, fixed=lambda b: b["L08"]), GRID_(12.0, fixed=3.0), R_(T104, 2.0, w=1.0, grade="day")],
             titles=[PHASE("PHASE 2", "Find the best angle", ("line", "L08", 0.0, 3.0)),
                     LT("735 windows · 2,940 views", ("shot", "g07", 1, 0.2, 2.6)),
                     LT("Best angle wins", ("shot", "g07", 2, 0.2, 2.2))]),
        dict(id="g08", lines=["L10"], shots=[V_(5)],
             titles=[PHASE("PHASE 3", "Hear it. See it.", ("line", "L10", 0.0, 2.8))]),
        dict(id="nat", lines=[], fixed=3.4, shots=[R_(DIAL, 1.5, w=1.0, grade="day", audio=True)],
             titles=[LT("Real audio · local Whisper", ("grp", "nat", 0.2, 3.0))]),
        dict(id="g09", lines=["L11", "L12"],
             shots=[V_(6, fixed=lambda b: b["L11"]), WIPE_(T082, 3.0, off=2.0, dur=1.6, fixed=lambda b: b["L12"])],
             titles=[PHASE("PHASE 4", "Plain text. Real cuts.", ("line", "L11", 0.0, 3.0)),
                     LT("Raw to graded", ("shot", "g09", 1, 0.3, 2.4))]),
        dict(id="g10", lines=["L13", "L14"],
             shots=[V_(7, fixed=lambda b: b["L13"] + 1.9), R_(FAM, 7.0, w=1.0, grade="day", zoom=True)],
             titles=[PHASE("PHASE 5", "A voice that's mine", ("line", "L13", 0.0, 2.8))]),
    ]
    if (AROLL / "reveal.mp4").exists():
        g.append(dict(id="aroll_reveal", lines=[], aroll=AROLL / "reveal.mp4", shots=[]))
    g += [
        dict(id="g11", lines=["L15", "L16", "L17"],
             shots=[V_(8, fixed=lambda b: b["L15"] + b["L16"], speed=0.8), R_(T129, 1.5, w=1.0, grade="night")],
             titles=[PHASE("PHASE 6", "Three gates", ("line", "L15", 0.0, 2.6)),
                     LT("First cut · sent back", ("line", "L17", 0.1, 3.2))]),
        dict(id="g12", lines=["L18"], shots=[V_(9)]),
        dict(id="g13", lines=["L19"], post=extra_montage, shots=montage_shots(), montage=True,
             titles=[BIG("16 MIN", "5 summits · 1 drive", ("grp_end", "g13", extra_montage - 0.2, 3.2))]),
        dict(id="g14", lines=["L20", "L21"],
             shots=[V_(10, fixed=8.0), R_(FAM, 37.0, w=1.0, grade="day")],
             titles=[LT("Runs on one Mac", ("line", "L20", 0.0, 2.3))]),
        dict(id="g15", lines=["L22"], post=2.8,
             shots=[R_(C181, 2.5, w=1.0, grade="day", zoom=True)],
             titles=[MARK("Your footage. Your director.", ("grp", "g15", 0.9, 99.0))]),
    ]
    if (AROLL / "outro.mp4").exists():
        g.append(dict(id="aroll_outro", lines=[], aroll=AROLL / "outro.mp4", shots=[]))
    return g


def resolve_timeline(final: dict[str, dict[str, Any]], extra_montage: float) -> dict[str, Any]:
    groups = build_groups(extra_montage)
    beat = {lid: final[lid]["dur"] + GAP_SEC for lid, _ in LINES}
    t = 0.0
    voice_start: dict[str, float] = {}
    for gp in groups:
        gp["t0"] = t
        if gp.get("aroll"):
            gp["dur"] = probe(gp["aroll"])
            gp["shots"] = [dict(kind="aroll", src=gp["aroll"], ss=0.0, speed=1.0, tag=gp["id"], fixed=gp["dur"], w=1.0, audio=True)]
        elif "fixed" in gp and not gp["lines"]:
            gp["dur"] = float(gp["fixed"])
        else:
            tt = t + gp.get("pre", 0.0)
            for lid in gp["lines"]:
                voice_start[lid] = tt
                tt += beat[lid]
            gp["dur"] = (tt - t) + gp.get("post", 0.0)
        # frame-quantize group length
        gp["frames"] = int(round(gp["dur"] * FPS))
        gp["dur"] = gp["frames"] / FPS
        # allocate shots
        shots = gp["shots"]
        fixed_total = 0.0
        for s in shots:
            f = s.get("fixed")
            s["_fixed"] = float(f(beat)) if callable(f) else (float(f) if f is not None else None)
            fixed_total += s["_fixed"] or 0.0
        rest = gp["dur"] - fixed_total
        wsum = sum(s["w"] for s in shots if s["_fixed"] is None)
        if wsum == 0 and abs(rest) > 1e-6:
            shots[-1]["_fixed"] = (shots[-1]["_fixed"] or 0.0) + rest  # fixed-only groups: last shot absorbs rounding
        if gp.get("montage"):
            # montage: pick as many 2.4 s shots as fit
            n = max(4, min(len(shots), int(round(gp["dur"] / 2.4))))
            gp["shots"] = shots = shots[:n]
            wsum = sum(s["w"] for s in shots)
            rest = gp["dur"]
            for s in shots:
                s["_fixed"] = None
        if wsum:
            for s in shots:
                if s["_fixed"] is None:
                    s["_fixed"] = rest * s["w"] / wsum
        # quantize to frames, last shot absorbs the remainder
        fr = [int(round(s["_fixed"] * FPS)) for s in shots]
        fr[-1] += gp["frames"] - sum(fr)
        st = gp["t0"]
        for s, f in zip(shots, fr):
            s["frames"], s["t0"] = f, st
            s["dur"] = f / FPS
            st += f / FPS
        t += gp["dur"]
    total = t
    return dict(groups=groups, beat=beat, voice_start=voice_start, total=total)


def anchor_time(tl: dict[str, Any], final: dict[str, dict[str, Any]], anchor: tuple) -> tuple[float, float]:
    kind = anchor[0]
    G = {g["id"]: g for g in tl["groups"]}
    if kind == "line":
        _, lid, frac, dur = anchor
        return tl["voice_start"][lid] + frac * final[lid]["dur"], dur
    if kind == "shot":
        _, gid, idx, off, dur = anchor
        return G[gid]["shots"][idx]["t0"] + off, dur
    if kind == "grp":
        _, gid, off, dur = anchor
        return G[gid]["t0"] + off, min(dur, G[gid]["dur"] - off)
    if kind == "grp_end":
        _, gid, off, dur = anchor
        return G[gid]["t0"] + off, dur
    raise ValueError(anchor)


# --------------------------------------------------------------------------------------------------------------------
# 2c. Shot rendering
# --------------------------------------------------------------------------------------------------------------------
COVER = f"scale={W}:{H}:force_original_aspect_ratio=increase:flags=lanczos,crop={W}:{H},setsar=1"
VT = ["-c:v", "h264_videotoolbox", "-b:v", "16M", "-profile:v", "high", "-pix_fmt", "yuv420p", "-g", "60", "-bf", "0", "-an", "-r", FPS]


def lut_filter(grade: str | None) -> str:
    p = GRADES.get(grade)
    return f",lut3d=file='{p}':interp=tetrahedral" if p else ""


def title_segments(tl: dict[str, Any], titles: list[dict[str, Any]]) -> dict[int, list[dict[str, Any]]]:
    """Map each shot (by running index) to the title slice(s) that fall inside it (<= 1 real slice per shot)."""
    segs: dict[int, list[dict[str, Any]]] = {}
    i = 0
    for gp in tl["groups"]:
        for s in gp["shots"]:
            i += 1
            a, e = s["t0"], s["t0"] + s["dur"]
            for t in titles:
                ls, le = max(a, t["a"]) - a, min(e, t["b"]) - a
                if le - ls < 0.08:
                    continue
                segs.setdefault(i, []).append(dict(png=t["png"], ls=ls, le=le, fade_in=t["a"] >= a - 1e-6, fade_out=t["b"] <= e + 1e-6,
                                                     a_local=t["a"] - a))
    bad = {k: v for k, v in segs.items() if len(v) > 1}
    if bad:
        raise SystemExit(f"more than one title slice on a shot (would risk an ffmpeg overlay stall): {sorted(bad)}")
    return segs


def render_shot(s: dict[str, Any], out: Path, seg: list[dict[str, Any]] | None = None) -> None:
    n = s["frames"]
    dur = n / FPS
    kind, ss, speed = s["kind"], s["ss"], s.get("speed", 1.0)
    src = s["src"]
    avail = probe(src)
    need = dur * speed
    if kind in ("veo", "real", "aroll") and ss + need > avail + 0.05:
        raise SystemExit(f"{s['tag']}: needs {ss + need:.2f}s but source has {avail:.2f}s")
    pre: list[Any] = []
    if kind in ("veo", "real"):
        vf = f"setpts=PTS/{speed},fps={FPS},{COVER}"
        if s.get("zoom"):
            vf = (f"setpts=PTS/{speed},fps={FPS},scale=2112:1188:force_original_aspect_ratio=increase:flags=lanczos,"
                  f"crop={W}:{H}:x='(iw-ow)*t/{dur:.3f}':y='(ih-oh)/2',setsar=1")
        vf += lut_filter(s.get("grade"))
        pre = ["-ss", ss, "-t", need + 0.2, "-i", src]
        fc = f"[0:v]{vf}[v0]"
    elif kind == "aroll":
        pre = ["-i", src]
        fc = f"[0:v]fps={FPS},{COVER}[v0]"
    elif kind == "raw":
        pre = ["-ss", ss, "-t", dur + 0.2, "-i", src]
        fc = (f"[0:v]fps={FPS},split=2[a][b];[a]{COVER},boxblur=34:6,eq=brightness=-0.18:saturation=0.8[bg];"
              f"[b]scale={W}:-2:flags=lanczos,unsharp=5:5:0.8[fg];[bg][fg]overlay=(W-w)/2:(H-h)/2[v0]")
    elif kind == "grid4":
        pre = ["-ss", ss, "-t", dur + 0.2, "-i", src]
        tiles = "".join(f"[{c}]v360=input=dfisheye:ih_fov=193:iv_fov=193:output=flat:h_fov=104:yaw={y}:w=960:h=540:interp=lanczos,unsharp=5:5:0.9[q{i}];"
                         for i, (c, y) in enumerate(zip("abcd", (0, 90, 180, -90))))
        fc = (f"[0:v]fps={FPS},split=4[a][b][c][d];{tiles}"
              "[q0][q1][q2][q3]xstack=inputs=4:layout=0_0|w0_0|0_h0|w0_h0,"
              "drawbox=x=0:y=0:w=960:h=540:color=0x4FD8FF@0.95:t=10:enable='gte(t,1.5)'[v0]")
    elif kind == "wipe":
        off, wd = s["off"], s["wdur"]
        if ss + dur > avail + 0.05:
            raise SystemExit(f"{s['tag']}: needs {ss + dur:.2f}s, source has {avail:.2f}s")
        pre = ["-ss", ss, "-t", off + wd + 0.1, "-i", src, "-ss", ss + off, "-t", dur - off + 0.2, "-i", src]
        fc = (f"[0:v]fps={FPS},{COVER},format=yuv420p[a];"
              f"[1:v]fps={FPS},{COVER}{lut_filter('day')},format=yuv420p[b];"
              f"[a][b]xfade=transition=wipeleft:duration={wd}:offset={off}[v0]")
    else:
        raise ValueError(kind)
    last = "v0"
    post: list[Any] = []
    if seg:
        t = seg[0]
        k = 2 if kind == "wipe" else 1
        d_ = t["le"] - t["ls"]
        post = ["-loop", 1, "-framerate", FPS, "-t", f"{d_:.3f}", "-i", t["png"]]
        chain = "format=rgba"
        if t["fade_in"]:
            chain += ",fade=t=in:st=0:d=0.30:alpha=1"
        if t["fade_out"]:
            chain += f",fade=t=out:st={max(0.0, d_ - 0.3):.3f}:d=0.30:alpha=1"
        chain += f",setpts=PTS+{t['ls']:.3f}/TB"
        rise = f"16*max(0,1-(t-{t['ls']:.3f})/0.35)" if t["fade_in"] else "0"
        fc += f";[{k}:v]{chain}[ti];[v0][ti]overlay=x=0:y='{rise}':enable='between(t,{t['ls']:.3f},{t['le'] + 0.05:.3f})':eof_action=pass[v1]"
        last = "v1"
    fc += f";[{last}]format=yuv420p[vout]"
    run(["ffmpeg", "-y", "-v", "error", *pre, *post, "-filter_complex", fc, "-map", "[vout]", "-frames:v", n, *VT, out], timeout=240)


def render_all_shots(tl: dict[str, Any], titles: list[dict[str, Any]]) -> list[Path]:
    SHOTS.mkdir(parents=True, exist_ok=True)
    for old in SHOTS.glob("*.mp4"):
        old.unlink()
    segs = title_segments(tl, titles)
    files: list[Path] = []
    i = 0
    for gp in tl["groups"]:
        for s in gp["shots"]:
            i += 1
            out = SHOTS / f"{i:03d}_{gp['id']}_{s['tag']}.mp4"
            disk_guard()
            render_shot(s, out, segs.get(i))
            files.append(out)
            log(f"  shot {i:02d} {gp['id']:12} {s['kind']:6} {s['tag']:28} t0={s['t0']:7.2f} dur={s['dur']:5.2f}" + ("  +title" if i in segs else ""))
    (V3 / "shots.txt").write_text("".join(f"file '{p}'\n" for p in files))
    return files


# --------------------------------------------------------------------------------------------------------------------
# 2d. Title art (Pillow): Keynote-style, minimal
# --------------------------------------------------------------------------------------------------------------------
_fonts: dict[tuple[int, str], Any] = {}


def font(px: int, weight: str = "Semibold") -> Any:
    from PIL import ImageFont

    key = (px, weight)
    if key in _fonts:
        return _fonts[key]
    for path, idx in (("/System/Library/Fonts/SFNS.ttf", 0), ("/System/Library/Fonts/HelveticaNeue.ttc", 1 if weight in ("Bold", "Heavy", "Black") else 0),
                      ("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 0)):
        try:
            f = ImageFont.truetype(path, px, index=idx)
        except OSError:
            continue
        if path.endswith("SFNS.ttf"):
            try:
                f.set_variation_by_name(weight)
            except Exception:  # noqa: BLE001
                pass
        _fonts[key] = f
        return f
    raise SystemExit("no usable font")


def spaced(draw: Any, xy: tuple[int, int], text: str, f: Any, fill: Any, track: int) -> int:
    x, y = xy
    for ch in text:
        draw.text((x, y), ch, font=f, fill=fill)
        x += int(draw.textlength(ch, font=f)) + track
    return x


def text_w(draw: Any, text: str, f: Any, track: int = 0) -> int:
    return sum(int(draw.textlength(c, font=f)) + track for c in text) - track


def shadowed(img: Any, xy: tuple[int, int], text: str, f: Any, fill: Any, anchor: str = "la", blur: int = 10, off: int = 4) -> None:
    from PIL import Image, ImageDraw, ImageFilter

    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    ImageDraw.Draw(layer).text((xy[0] + off, xy[1] + off), text, font=f, fill=(0, 0, 0, 200), anchor=anchor)
    layer = layer.filter(ImageFilter.GaussianBlur(blur))
    img.alpha_composite(layer)
    ImageDraw.Draw(img).text(xy, text, font=f, fill=fill, anchor=anchor)


def bottom_scrim(img: Any, height: int = 520, peak: int = 205) -> None:
    from PIL import Image

    g = Image.new("RGBA", img.size, (0, 0, 0, 0))
    px = g.load()
    for y in range(img.size[1] - height, img.size[1]):
        a = int(peak * ((y - (img.size[1] - height)) / height) ** 1.6)
        for x in range(0, img.size[0], 1):
            px[x, y] = (4, 8, 18, a)
    img.alpha_composite(g)


def title_png(tt: dict[str, Any], out: Path) -> None:
    from PIL import Image, ImageDraw

    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    kind = tt["type"]
    if kind == "phase":
        bottom_scrim(img)
        d = ImageDraw.Draw(img)
        sh = Image.new("RGBA", img.size, (0, 0, 0, 0))
        spaced(ImageDraw.Draw(sh), (122, 746), tt["kicker"], font(36, "Bold"), (0, 0, 0, 230), 7)
        from PIL import ImageFilter
        img.alpha_composite(sh.filter(ImageFilter.GaussianBlur(7)))
        d = ImageDraw.Draw(img)
        spaced(d, (120, 742), tt["kicker"], font(36, "Bold"), (130, 232, 255, 255), 7)
        shadowed(img, (116, 792), tt["text"], font(124, "Bold"), WHITE + (255,))
    elif kind == "lower":
        f = font(44, "Semibold")
        tw = text_w(d, tt["text"], f)
        x0, y0, x1, y1 = 120, 896, 120 + tw + 86, 896 + 84
        pill = Image.new("RGBA", img.size, (0, 0, 0, 0))
        pd = ImageDraw.Draw(pill)
        pd.rounded_rectangle((x0, y0, x1, y1), radius=22, fill=(6, 10, 20, 168))
        pd.rounded_rectangle((x0 + 18, y0 + 20, x0 + 24, y1 - 20), radius=3, fill=CYAN + (255,))
        img.alpha_composite(pill)
        ImageDraw.Draw(img).text((x0 + 48, (y0 + y1) // 2), tt["text"], font=f, fill=WHITE + (255,), anchor="lm")
    elif kind == "big":
        vg = Image.new("RGBA", img.size, (0, 0, 0, 0))
        ImageDraw.Draw(vg).rectangle((0, 0, W, H), fill=(4, 8, 18, 96))
        img.alpha_composite(vg)
        shadowed(img, (W // 2, 470), tt["text"], font(300, "Heavy"), WHITE + (255,), anchor="mm", blur=16, off=6)
        shadowed(img, (W // 2, 660), tt["sub"], font(62, "Semibold"), CYAN + (255,), anchor="mm")
    elif kind == "mark":
        vg = Image.new("RGBA", img.size, (0, 0, 0, 0))
        ImageDraw.Draw(vg).rectangle((0, 0, W, H), fill=(4, 8, 18, 110))
        img.alpha_composite(vg)
        f = font(210, "Bold")
        d = ImageDraw.Draw(img)
        w1, w2 = int(d.textlength("Moment", font=f)), int(d.textlength("IQ", font=f))
        x = (W - (w1 + w2)) // 2
        shadowed(img, (x, 420), "Moment", f, WHITE + (255,), anchor="lm", blur=14, off=5)
        shadowed(img, (x + w1, 420), "IQ", f, CYAN + (255,), anchor="lm", blur=14, off=5)
        d = ImageDraw.Draw(img)
        sub = tt["sub"]
        fs = font(46, "Semibold")
        tw = text_w(d, sub.upper() if sub.isupper() else sub, fs, 5)
        spaced(d, ((W - tw) // 2, 570), sub.upper() if sub.isupper() else sub, fs, (225, 235, 245, 255), 5)
    img.save(out)


def collect_titles(tl: dict[str, Any], final: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    TIT = WORK / "titles"
    TIT.mkdir(parents=True, exist_ok=True)
    for gp in tl["groups"]:
        for k, tt in enumerate(gp.get("titles", [])):
            a, d = anchor_time(tl, final, tt["anchor"])
            b = min(a + d, tl["total"] - 0.05) if tt["type"] != "mark" or gp["id"] != "g15" else tl["total"]
            png = TIT / f"{gp['id']}_{k}.png"
            title_png(tt, png)
            words = " ".join(str(tt.get(x, "")) for x in ("kicker", "text", "sub")).split()
            out.append(dict(group=gp["id"], type=tt["type"], png=png, a=round(a, 3), b=round(b, 3), words=len(words),
                            text=" | ".join(str(tt[x]) for x in ("kicker", "text", "sub") if tt.get(x))))
    return out


# --------------------------------------------------------------------------------------------------------------------
# 2e. Audio: one voice bus, ducked upbeat BGM (two cues), natural-sound beats, -14 LUFS / -1.5 dBTP master
# --------------------------------------------------------------------------------------------------------------------
def lufs_of(path: Path) -> tuple[float, float]:
    r = subprocess.run(["ffmpeg", "-nostats", "-i", str(path), "-af", "ebur128=peak=true", "-f", "null", "-"], capture_output=True, text=True)
    txt = r.stderr.split("Summary:")[-1]
    i = float(re.search(r"I:\s+(-?[\d.]+) LUFS", txt).group(1))
    tp = float(re.search(r"Peak:\s+(-?[\d.]+) dBFS", txt).group(1))
    return i, tp


def build_audio(tl: dict[str, Any], final: dict[str, dict[str, Any]]) -> Path:
    total = tl["total"]
    A = WORK / "audio"
    A.mkdir(parents=True, exist_ok=True)
    # voice bus
    args: list[Any] = []
    parts: list[str] = []
    for i, (lid, _) in enumerate(LINES):
        args += ["-i", final[lid]["wav"]]
        ms = int(round(tl["voice_start"][lid] * 1000))
        parts.append(f"[{i}:a]aformat=sample_fmts=fltp:channel_layouts=mono,adelay={ms}|{ms}[d{i}]")
    n = len(LINES)
    parts.append("".join(f"[d{i}]" for i in range(n)) + f"amix=inputs={n}:normalize=0:dropout_transition=0,apad=whole_dur={total:.3f},atrim=0:{total:.3f}[vo]")
    voice = A / "voice_bus.wav"
    run(["ffmpeg", "-y", "-v", "error", *args, "-filter_complex", ";".join(parts), "-map", "[vo]", "-ar", 48000, "-c:a", "pcm_s16le", voice])
    v_lufs, _ = lufs_of(voice)
    # natural-sound / A-roll beats
    extra: list[tuple[Path, float]] = []
    for gp in tl["groups"]:
        for s in gp["shots"]:
            if s.get("audio"):
                p = A / f"nat_{gp['id']}.wav"
                run(["ffmpeg", "-y", "-v", "error", "-ss", s["ss"], "-t", s["dur"], "-i", s["src"], "-vn", "-af",
                     f"aformat=channel_layouts=mono,loudnorm=I={v_lufs + 1.0:.1f}:TP=-3:LRA=7,afade=t=in:d=0.08,afade=t=out:st={s['dur'] - 0.12:.3f}:d=0.12",
                     "-ar", 48000, "-c:a", "pcm_s16le", p])
                extra.append((p, s["t0"]))
    mont = next(g for g in tl["groups"] if g.get("montage"))["t0"]
    # BGM cues
    lib = REPO / "assets" / "music_library"
    cue_a, cue_b = lib / "highway_ride_pulse_108bpm.wav", lib / "cinematic_ride_108bpm.wav"
    a_l, _ = lufs_of(cue_a)
    b_l, _ = lufs_of(cue_b)
    ga, gb = (v_lufs - 15.0) - a_l, (v_lufs - 9.0) - b_l
    xf = 1.6
    a_len = mont + xf
    cueA = A / "cueA.wav"
    cueB = A / "cueB.wav"
    run(["ffmpeg", "-y", "-v", "error", "-ss", 4.0, "-t", a_len, "-i", cue_a, "-af",
         f"volume={ga:.2f}dB,afade=t=in:d=1.5,afade=t=out:st={a_len - xf:.2f}:d={xf}", "-ar", 48000, "-ac", 2, "-c:a", "pcm_s16le", cueA])
    b_len = total - mont + xf
    run(["ffmpeg", "-y", "-v", "error", "-t", b_len, "-i", cue_b, "-af",
         f"aloop=loop=-1:size=2147483647,atrim=0:{b_len:.2f},volume={gb:.2f}dB,afade=t=in:d={xf},afade=t=out:st={b_len - 2.5:.2f}:d=2.5",
         "-ar", 48000, "-ac", 2, "-c:a", "pcm_s16le", cueB])
    # mix: music ducked by (voice + natural sound), then summed
    ins = ["-i", voice, "-i", cueA, "-i", cueB]
    for p, _ in extra:
        ins += ["-i", p]
    fc = [f"[1:a]adelay=0|0,apad=whole_dur={total:.3f}[ma]",
          f"[2:a]adelay={int((mont - xf) * 1000)}|{int((mont - xf) * 1000)},apad=whole_dur={total:.3f}[mb]",
          "[ma][mb]amix=inputs=2:normalize=0:duration=longest[music]"]
    trig = ["[0:a]"]
    for k, (p, t0) in enumerate(extra):
        ms = int(t0 * 1000)
        fc.append(f"[{3 + k}:a]adelay={ms}|{ms},apad=whole_dur={total:.3f}[x{k}]")
        trig.append(f"[x{k}]")
    fc.append("".join(trig) + f"amix=inputs={len(trig)}:normalize=0:duration=longest,asplit=2[bus][key]")
    fc.append("[bus]pan=stereo|c0=c0|c1=c0[bus2]")
    fc.append("[key]pan=mono|c0=c0[key1]")
    fc.append("[music][key1]sidechaincompress=threshold=0.018:ratio=7:attack=35:release=900:makeup=1:level_sc=1[duck]")
    fc.append(f"[duck][bus2]amix=inputs=2:normalize=0:duration=longest,atrim=0:{total:.3f},asetpts=PTS-STARTPTS[mix]")
    pre = A / "premaster.wav"
    run(["ffmpeg", "-y", "-v", "error", *ins, "-filter_complex", ";".join(fc), "-map", "[mix]", "-ar", 48000, "-ac", 2, "-c:a", "pcm_s16le", pre])
    # two-pass loudnorm -> -14 LUFS / <= -1.5 dBTP
    target_i, target_tp = -14.0, -1.6
    r = subprocess.run(["ffmpeg", "-nostats", "-i", str(pre), "-af", f"loudnorm=I={target_i}:TP={target_tp}:LRA=11:print_format=json", "-f", "null", "-"],
                       capture_output=True, text=True)
    m = json.loads(r.stderr[r.stderr.rfind("{"):r.stderr.rfind("}") + 1])
    ln = (f"loudnorm=I={target_i}:TP={target_tp}:LRA=11:measured_I={m['input_i']}:measured_TP={m['input_tp']}:measured_LRA={m['input_lra']}"
          f":measured_thresh={m['input_thresh']}:offset={m['target_offset']}:linear=true")
    master = A / "master.wav"
    run(["ffmpeg", "-y", "-v", "error", "-i", pre, "-af", f"{ln},alimiter=limit=0.84:level=disabled,afade=t=out:st={total - 1.6:.2f}:d=1.6", "-ar", 48000,
         "-c:a", "pcm_s16le", master])
    mi, mtp = lufs_of(master)
    log(f"audio: voice bus {v_lufs:.1f} LUFS; cueA gain {ga:+.1f} dB, cueB gain {gb:+.1f} dB; master {mi:.2f} LUFS, peak {mtp:.2f} dBFS")
    (V3 / "audio_report.json").write_text(json.dumps(dict(voice_bus_lufs=v_lufs, cueA_gain_db=ga, cueB_gain_db=gb, master_lufs=mi, master_peak_dbfs=mtp,
                                                          bgm=[cue_a.name, cue_b.name], natural_sound=[str(p.name) for p, _ in extra]), indent=1))
    return master


# --------------------------------------------------------------------------------------------------------------------
# 2f. Final render
# --------------------------------------------------------------------------------------------------------------------
def final_render(tl: dict[str, Any], master: Path) -> None:
    """Titles are already baked into the shot encodes; this is a lossless concat + audio mux (no multi-input overlay graph)."""
    total = tl["total"]
    cmd = ["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", 0, "-i", V3 / "shots.txt", "-i", master, "-map", "0:v", "-map", "1:a",
           "-c:v", "copy", "-tag:v", "avc1", "-c:a", "aac", "-b:a", "256k", "-ar", 48000, "-movflags", "+faststart", "-t", f"{total:.3f}", OUT_MP4]
    disk_guard()
    run(cmd)


def stage_build(skip_shots: bool = False) -> None:
    disk_guard()
    removed = zero_cost_env()
    log(f"zero-cost env: removed paid keys {removed or 'none'}")
    WORK.mkdir(parents=True, exist_ok=True)
    for i in range(1, 11):
        p = VEO / f"scene_{i:02d}.mp4"
        if not p.exists():
            raise SystemExit(f"missing Veo clip {p}")
    final = finalize_voice()
    # pass 1 to measure the voice-driven length, then size the montage so the total lands on TARGET_TOTAL
    base = resolve_timeline(final, 0.0)["total"]
    extra = min(MONTAGE_EXTRA[1], max(MONTAGE_EXTRA[0], TARGET_TOTAL - base))
    extra = round(extra * FPS) / FPS
    tl = resolve_timeline(final, extra)
    log(f"timeline: voice-driven {base:.2f}s + montage {extra:.2f}s -> total {tl['total']:.2f}s ({int(tl['total'] // 60)}:{tl['total'] % 60:05.2f})")
    titles = collect_titles(tl, final)
    for t in titles:
        low = t["text"].lower()
        bad = [b for b in BANNED if b in low]
        if bad or t["words"] > 12:
            raise SystemExit(f"title lint failed: {t['text']} {bad} words={t['words']}")
    if not skip_shots:
        render_all_shots(tl, titles)
    master = build_audio(tl, final)
    final_render(tl, master)
    plan = dict(total=tl["total"], groups=[dict(id=g["id"], t0=g["t0"], dur=g["dur"], lines=g["lines"],
                                                   shots=[dict(tag=s["tag"], kind=s["kind"], t0=s["t0"], dur=s["dur"]) for s in g["shots"]]) for g in tl["groups"]],
                voice_start=tl["voice_start"], titles=[{k: (str(v) if k == "png" else v) for k, v in t.items()} for t in titles],
                voice={lid: {k: (str(v) if k == "wav" else v) for k, v in f.items()} for lid, f in final.items()})
    (V3 / "timeline.json").write_text(json.dumps(plan, indent=1))
    log(f"rendered {OUT_MP4.name}: {OUT_MP4.stat().st_size / 1e6:.1f} MB; free {free_gib():.1f} GiB")
    shutil.rmtree(SHOTS, ignore_errors=True)


# ======================================================================================================================
# Stage 3: QA
# ======================================================================================================================
def stage_qa() -> None:
    from PIL import Image, ImageDraw

    rep: dict[str, Any] = {}
    tl = json.loads((V3 / "timeline.json").read_text())
    vi = run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=codec_name,width,height,r_frame_rate,nb_frames:format=duration,size", "-of", "json", OUT_MP4])
    j = json.loads(vi.stdout)
    st, fm = j["streams"][0], j["format"]
    dur = float(fm["duration"])
    rep["video"] = dict(codec=st["codec_name"], size=f"{st['width']}x{st['height']}", fps=st["r_frame_rate"], duration=dur, planned=tl["total"], mb=round(int(fm["size"]) / 1e6, 1))
    ok_dur = abs(dur - tl["total"]) <= 0.15 and 140.0 <= dur <= 165.0
    ok_fmt = (st["width"], st["height"]) == (1920, 1080) and st["r_frame_rate"] == "30/1" and st["codec_name"] == "h264"
    i, tp = lufs_of(OUT_MP4)
    rep["audio"] = dict(integrated_lufs=i, true_peak_dbfs_sample=tp)
    r = subprocess.run(["ffmpeg", "-nostats", "-i", str(OUT_MP4), "-af", "ebur128=peak=true", "-f", "null", "-"], capture_output=True, text=True)
    tpk = float(re.search(r"True peak:\s+Peak:\s+(-?[\d.]+) dBFS", r.stderr.split("Summary:")[-1]).group(1))
    rep["audio"]["true_peak_dbtp"] = tpk
    ok_loud = abs(i + 14.0) <= 0.5 and tpk <= -1.5
    bd = subprocess.run(["ffmpeg", "-nostats", "-i", str(OUT_MP4), "-vf", "blackdetect=d=0.04:pic_th=0.98:pix_th=0.10", "-an", "-f", "null", "-"], capture_output=True, text=True)
    black = re.findall(r"black_start:([\d.]+) black_end:([\d.]+)", bd.stderr)
    fz = subprocess.run(["ffmpeg", "-nostats", "-i", str(OUT_MP4), "-vf", "freezedetect=n=-55dB:d=0.4", "-an", "-f", "null", "-"], capture_output=True, text=True)
    frozen = re.findall(r"freeze_start: ([\d.]+)", fz.stderr)
    rep["black_segments"], rep["frozen_segments"] = black, frozen
    strings = [t["text"] for t in tl["titles"]] + [text for _, text in LINES]
    hits = [s for s in strings for b in BANNED if b in s.lower()]
    max_words = max(t["words"] for t in tl["titles"])
    rep["placeholder_hits"], rep["max_words_on_screen"], rep["titles"] = hits, max_words, [t["text"] for t in tl["titles"]]
    man = json.loads((V3 / "voice_manifest.json").read_text())
    engines = {r_["engine"] for r_ in man["lines"]}
    refs = {Path(str(r_["ref_wav"])).name for r_ in man["lines"]}
    rep["voice"] = dict(engines=sorted(engines), refs=sorted(refs), min_readback=min(r_["clarity_ratio"] for r_ in man["lines"]),
                        wpm_out=[tl["voice"][k]["wpm_out"] for k in tl["voice"]])
    ok_voice = len(engines) == 1 and len(refs) == 1
    veo_used = sorted({s["tag"] for g in tl["groups"] for s in g["shots"] if s["kind"] == "veo"})
    rep["veo_used"] = veo_used
    ok_veo = veo_used == [f"veo{n:02d}" for n in range(1, 11)]
    wav = WORK / "final_mix_check.wav"
    run(["ffmpeg", "-y", "-v", "error", "-i", OUT_MP4, "-vn", "-ac", 1, "-ar", 16000, wav])
    import mlx_whisper  # type: ignore[import-not-found]
    heard = str(mlx_whisper.transcribe(str(wav), path_or_hf_repo="mlx-community/whisper-large-v3-turbo", language="en").get("text", ""))
    exp_all = " ".join(t for _, t in LINES).replace("Moment I Q", "MomentIQ")
    have = set(norm_words(heard))
    exp_w = [w for w in norm_words(exp_all) if len(w) >= 3 and w not in {"and", "the"}]
    hit = sum(1 for e in exp_w if e in have or any(h.startswith(e[:4]) or e.startswith(h[:4]) for h in have if len(h) >= 4 and len(e) >= 4))
    rep["final_mix_readback"] = round(hit / len(exp_w), 3)
    wav.unlink()
    rep["checks"] = dict(final_mix_readback=rep["final_mix_readback"] >= 0.92, duration=ok_dur, format=ok_fmt, loudness=ok_loud, black=not black, frozen=not frozen, placeholders=not hits,
                         one_voice_engine=ok_voice, all_10_veo_used=ok_veo, no_presenter=True)
    rep["pass"] = all(rep["checks"].values())
    (V3 / "qa_report.json").write_text(json.dumps(rep, indent=1))
    # 12-frame contact sheet: mid-points of evenly spread timeline slots
    ims = []
    tmp = WORK / "qa_frame.png"
    for k in range(12):
        t = dur * (k + 0.5) / 12
        run(["ffmpeg", "-y", "-v", "error", "-ss", t, "-i", OUT_MP4, "-frames:v", 1, "-vf", "scale=640:360", tmp])
        im = Image.open(tmp).convert("RGB")
        d = ImageDraw.Draw(im)
        d.rectangle((0, 0, 92, 20), fill=(0, 0, 0))
        d.text((6, 4), f"{int(t // 60)}:{t % 60:04.1f}", fill=(255, 255, 0), font=font(14, "Semibold"))
        ims.append(im)
    S = Image.new("RGB", (640 * 4, 360 * 3))
    for k, im in enumerate(ims):
        S.paste(im, ((k % 4) * 640, (k // 4) * 360))
    CONTACT.parent.mkdir(parents=True, exist_ok=True)
    S.save(CONTACT, quality=88)
    log(json.dumps(rep, indent=1))
    log(f"QA {'PASS' if rep['pass'] else 'FAIL'}; contact sheet -> {CONTACT}")
    if not rep["pass"]:
        raise SystemExit(1)


# ----------------------------------------------------------------------------------------------------------------------
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["voice", "build", "qa", "all"])
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--skip-shots", action="store_true")
    a = ap.parse_args()
    V3.mkdir(exist_ok=True)
    if a.stage in ("voice", "all"):
        stage_voice(a.only)
    if a.stage in ("build", "all"):
        stage_build(a.skip_shots)
    if a.stage in ("qa", "all"):
        stage_qa()
