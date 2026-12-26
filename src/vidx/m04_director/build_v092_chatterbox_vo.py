"""v0.9.2 narration: pre-synthesize every VO line with Chatterbox-Turbo (neutral, ONE fixed reference) into the v092 VO cache.

Why this module exists
* The compile and audio stages of `build_v090_full_film` replay narration from a content-addressed cache
  (`storyteller_tts.pre_synthesize_calm_narration`). The file name is `vo_v083_<spd>_<sha1[:12]>.wav`, where the digest covers the
  engine, voice profile, mood, reference set and the cleaned text. This module reproduces that digest exactly, so the pipeline
  treats each file as a cache hit and never re-synthesizes it.
* The pipeline's own Chatterbox path picks a different reference per mood. v0.9.2 asks for a single fixed neutral reference
  (`exp_ref_open_road_euphoria_1_1x.wav`, the user-approved clip) with a fixed seed, so the timbre is identical on every line.
* Each line is loudness-normalized to -18 LUFS (EBU R128 integrated, via the pipeline's `measure_loudness`) with 25 ms raised-cosine
  head and tail fades. The pipeline then applies its own 55 ms / 140 ms edge fades and the -14 LUFS master pass.

Run (repo root, repo venv, no cloud keys)::

    env -u GEMINI_API_KEY PYTHONPATH=src .venv/bin/python -m vidx.m04_director.build_v092_chatterbox_vo
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
PROJECT_DIR = REPO_ROOT / "projects" / "full_bike_trip_film"
STORY_YAML = REPO_ROOT / "configs" / "story_v092_final_4k_youtube.yaml"
CACHE_DIR = PROJECT_DIR / "05_audio" / "_vo_cache_v092_chatterbox_turbo"
REF_WAV = REPO_ROOT / "assets" / "voice_refs" / "creator_youtube_1_1x" / "exp_ref_open_road_euphoria_1_1x.wav"
TTS_REPO = "mlx-community/chatterbox-turbo-8bit"
# Must equal VIDX_TTS_ENGINE in the compile and audio stages: the engine name is part of the cache digest.
ENGINE = "chatterbox_turbo_creator"
ENGINE_LABEL = "chatterbox_turbo_neutral_single_ref_open_road_euphoria_1_1x"
REF_SET_LABEL = "v092_neutral_single_ref"
TARGET_LUFS = -18.0
FADE_SEC = 0.025
SEED = 108


def _log(msg: str) -> None:
    print(f"[v092_vo] {msg}", flush=True)


def _digest_for(text: str, emotion: Optional[str]) -> dict[str, Any]:
    """Mirror `storyteller_tts.pre_synthesize_calm_narration` digest + file naming, byte for byte."""
    from vidx.m05_audio import storyteller_tts as T

    clean = " ".join(text.strip().split())
    mood = T.infer_creator_mood(clean, explicit_emotion=emotion)
    spd_tag, _, _, _ = T._active_yt_voice_profile()
    ref_set, qlora_alpha = T._resolve_voice_plan(mood)
    cb_exag_env = os.environ.get("VIDX_CHATTERBOX_EXAGGERATION", "")
    voice_profile = os.environ.get("VIDX_VOICE_PROFILE", "v083_mood_target").lower()
    key = (
        f"{ENGINE}|{spd_tag}|{voice_profile}|qlora{qlora_alpha:g}|{ref_set}|{mood}|{T.DEFAULT_SVARA_VOICE}|"
        f"takes{os.environ.get('VIDX_TTS_TAKES', '')}|cbx{cb_exag_env}|{clean}"
    )
    digest = hashlib.sha1(key.encode("utf-8")).hexdigest()[:12]
    wav = CACHE_DIR / f"vo_v083_{spd_tag.replace('.', '')}_{digest}.wav"
    return {"clean": clean, "mood": mood, "digest": digest, "wav": wav, "emotion": emotion}


def _collect_vo_pairs() -> list[tuple[str, Optional[str]]]:
    """Dry compile of the v0.9.2 story: records every (narration text, beat emotion) the compiler will ask the TTS for."""
    from vidx.m04_director import v083_declarative_compiler as C

    pairs: list[tuple[str, Optional[str]]] = []

    def _rec(text: str, scene_emotion: Optional[str] = None) -> float:
        pairs.append((text, scene_emotion))
        return float(C.estimate_vo_duration_sec(text, 140.0))

    C.compile_declarative_story_plan_with_report(STORY_YAML, PROJECT_DIR, pre_synthesize_vo_fn=_rec, repo_root=REPO_ROOT)
    return pairs


def _fade(x: np.ndarray, sr: int) -> np.ndarray:
    n = min(x.size // 4, max(16, int(round(sr * FADE_SEC))))
    ramp = (0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, n, dtype=np.float32))).astype(np.float32)
    y = x.copy()
    y[:n] *= ramp
    y[-n:] *= ramp[::-1]
    return y


def _limit_peaks(x: np.ndarray, sr: int, ceil: float = 0.97) -> np.ndarray:
    """Smooth look-ahead peak limiter: trims only the samples over `ceil` (5 ms look-ahead/behind), so loudness stays on target."""
    from scipy.ndimage import minimum_filter1d, uniform_filter1d

    a = np.abs(x)
    if float(a.max()) <= ceil:
        return x
    need = np.minimum(1.0, ceil / np.maximum(a, 1e-9)).astype(np.float32)
    w = max(3, int(round(0.005 * sr)) | 1)
    env = np.minimum(uniform_filter1d(minimum_filter1d(need, size=w), size=w, mode="nearest"), 1.0)
    return np.clip(x * env, -0.99, 0.99).astype(np.float32)


def _synthesize(todo: list[dict[str, Any]]) -> list[dict[str, Any]]:
    import mlx.core as mx
    from scipy.io import wavfile as _wavfile
    from mlx_audio.tts.utils import load_model

    from vidx.m05_audio.audio import measure_loudness
    from vidx.m05_audio.storyteller_tts import _prepare_spoken_indian_english_text, _write_tts_meta

    model = load_model(TTS_REPO)
    sr = int(getattr(model, "sample_rate", 24000))
    _log(f"loaded {TTS_REPO} (sr={sr}); ref={REF_WAV.name}; lines to synthesize={len(todo)}")
    rows: list[dict[str, Any]] = []
    for i, item in enumerate(todo, 1):
        spoken = _prepare_spoken_indian_english_text(item["clean"])
        t0 = time.time()
        mx.random.seed(SEED)  # one fixed seed for every line: same timbre, reproducible takes
        chunks = [
            np.array(r.audio, dtype=np.float32).reshape(-1)
            for r in model.generate(text=spoken, ref_audio=str(REF_WAV))
            if getattr(r, "audio", None) is not None
        ]
        if not chunks:
            raise RuntimeError(f"Chatterbox-Turbo returned no audio for {item['clean'][:60]!r}")
        raw = np.concatenate(chunks).astype(np.float32)
        gen_s = time.time() - t0
        tmp = item["wav"].with_suffix(".raw.wav")
        base = _fade(raw, sr)
        _wavfile.write(str(tmp), sr, base.astype(np.float32))
        measured = measure_loudness(tmp, target_lufs=TARGET_LUFS)["input_i"]
        if not np.isfinite(measured) or measured <= -69.0:
            raise RuntimeError(f"line too quiet to measure: {item['clean'][:60]!r} ({measured} LUFS)")
        out = _limit_peaks(base * np.float32(10.0 ** ((TARGET_LUFS - measured) / 20.0)), sr)
        # pass 2: the limiter trims a little loudness on peaky lines, so re-measure and re-trim to land on target
        _wavfile.write(str(tmp), sr, out.astype(np.float32))
        m2 = measure_loudness(tmp, target_lufs=TARGET_LUFS)["input_i"]
        if np.isfinite(m2) and m2 > -69.0:
            out = _limit_peaks(out * np.float32(10.0 ** ((TARGET_LUFS - m2) / 20.0)), sr)
        peak = float(np.max(np.abs(out)))
        _wavfile.write(str(item["wav"]), sr, out.astype(np.float32))
        tmp.unlink(missing_ok=True)
        dur = out.size / sr
        _write_tts_meta(
            item["wav"], ENGINE_LABEL,
            qlora_loaded=False, qlora_alpha=0.0, ref_wav=str(REF_WAV), ref_set=REF_SET_LABEL, mood=item["mood"],
            takes=1, word_count=len(spoken.split()), wpm=round(len(spoken.split()) / max(dur / 60.0, 1e-4), 1),
            chatterbox_model=TTS_REPO, seed=SEED, target_lufs=TARGET_LUFS, measured_lufs_before_norm=round(float(measured), 2),
        )
        row = {
            "digest": item["digest"], "file": item["wav"].name, "emotion": item["emotion"], "mood": item["mood"],
            "text": item["clean"], "dur_sec": round(dur, 3), "gen_sec": round(gen_s, 1), "peak": round(peak, 4),
            "measured_lufs_before_norm": round(float(measured), 2),
        }
        rows.append(row)
        _log(f"[{i}/{len(todo)}] {item['wav'].name} dur={dur:.2f}s gen={gen_s:.1f}s peak={peak:.3f} pre={measured:.1f} LUFS")
    return rows


def main() -> int:
    os.environ["VIDX_TTS_ENGINE"] = ENGINE
    os.environ.pop("GEMINI_API_KEY", None)  # $0 cloud spend: never reach a paid API
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    pairs = _collect_vo_pairs()
    uniq: dict[str, dict[str, Any]] = {}
    for text, emo in pairs:
        item = _digest_for(text, emo)
        uniq.setdefault(item["digest"], item)
    _log(f"compiler asked for {len(pairs)} narration calls -> {len(uniq)} unique lines")

    cached = [v for v in uniq.values() if v["wav"].exists() and v["wav"].stat().st_size > 400]
    todo = [v for v in uniq.values() if v not in cached]
    _log(f"already cached={len(cached)} to synthesize={len(todo)}")
    new_rows = _synthesize(todo) if todo else []

    manifest = {
        "engine": ENGINE_LABEL, "model": TTS_REPO, "reference": str(REF_WAV.relative_to(REPO_ROOT)), "seed": SEED,
        "target_lufs": TARGET_LUFS, "fade_sec": FADE_SEC, "lines": len(uniq),
        "rows": sorted(new_rows, key=lambda r: r["file"]),
        "cache_hits_not_resynthesized": sorted(v["wav"].name for v in cached),
    }
    (CACHE_DIR / "manifest_v092_chatterbox_turbo.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    missing = [v["wav"].name for v in uniq.values() if not v["wav"].exists()]
    _log(f"done: {len(uniq)} lines in {CACHE_DIR.relative_to(REPO_ROOT)}; missing={len(missing)}")
    return 0 if not missing else 1


if __name__ == "__main__":
    raise SystemExit(main())
