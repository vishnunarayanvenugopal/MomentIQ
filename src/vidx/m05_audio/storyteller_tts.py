"""Local Neural AI Storyteller TTS Engine (`mlx_audio` Kokoro-82M on Apple Silicon Metal, $0.00 GCP Cost).

- Uses Kokoro-82M's native Indian speaker blend (`hm_psi,hm_omega`) WITH its native Indian G2P phonemizer
  (`lang_code='h'` -> `EspeakG2P(language='hi')`) at a calm, unhurried `0.88x` documentary cadence (~132 WPM).
- Supports audio-first elastic timeline planning (`synthesize_calm_indian_narration_raw`) so the Director
  sizes each video clip around the natural calm speech duration + a visual payoff hold (ZERO rushed `atempo`!).
- Cleanly falls back to macOS Indian English `Rishi` inside sandboxed CPU unit tests (`pytest`).
"""

from __future__ import annotations

import gc
import hashlib
import os
import re
import subprocess
from pathlib import Path
from typing import Any, Optional

_CACHED_KOKORO_MODEL: Optional[Any] = None
_CACHED_KOKORO_REPO: Optional[str] = None
_KOKORO_LOAD_FAILED: bool = False

DEFAULT_STORYTELLER_MODEL = "mlx-community/Kokoro-82M-bf16"
# Blended warm Indian male voices (`hm_psi,hm_omega`) running on native `lang_code='h'` Indian G2P!
DEFAULT_STORYTELLER_VOICE = "hm_psi,hm_omega"
DEFAULT_CALM_SPEED = 0.88


def _probe_wav_duration(media_path: Path) -> float:
    cmd = [
        "ffprobe",
        "-v",
        "quiet",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(media_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    try:
        return float(res.stdout.strip())
    except ValueError:
        return 0.0


def _get_kokoro_model(model_repo: str = DEFAULT_STORYTELLER_MODEL) -> Optional[Any]:
    global _CACHED_KOKORO_MODEL, _CACHED_KOKORO_REPO, _KOKORO_LOAD_FAILED
    if os.environ.get("PYTEST_CURRENT_TEST") or os.environ.get("VIDX_DISABLE_NEURAL_TTS") == "1":
        return None
    if _KOKORO_LOAD_FAILED:
        return None
    if _CACHED_KOKORO_MODEL is not None and _CACHED_KOKORO_REPO == model_repo:
        return _CACHED_KOKORO_MODEL
    try:
        from mlx_audio.tts.utils import load_model  # type: ignore[import-not-found]

        _CACHED_KOKORO_MODEL = load_model(model_repo)
        _CACHED_KOKORO_REPO = model_repo
        return _CACHED_KOKORO_MODEL
    except Exception:  # noqa: BLE001
        _KOKORO_LOAD_FAILED = True
        return None


def release_storyteller_tts_cache() -> None:
    """Free Metal GPU memory after audio mastering completes."""
    global _CACHED_KOKORO_MODEL, _CACHED_KOKORO_REPO
    _CACHED_KOKORO_MODEL = None
    _CACHED_KOKORO_REPO = None
    gc.collect()


def _prepare_indian_storyteller_text(clean_text: str) -> str:
    """Format pauses and Indian place/food names for calm, natural Indian-English G2P (`lang_code='h'`)."""
    txt = (
        clean_text.replace("500rs", "five hundred rupees")
        .replace("500 rs", "five hundred rupees")
        .replace("Rs. 500", "five hundred rupees")
        .replace("Rs.", "rupees")
        .replace("₹500", "five hundred rupees")
        .replace("A.M.", "A M")
        .replace("P.M.", "P M")
    )
    # Split long em-dash / semicolon / period clauses onto newline boundaries so EspeakG2P('hi')
    # never truncates and adds a gentle, natural storyteller breath pause between clauses!
    txt = re.sub(r"\s*—\s*", ",\n", txt)
    txt = re.sub(r";\s+", ";\n", txt)
    txt = re.sub(r"([.!?])\s+", r"\1\n", txt)
    return txt.strip()


def _resolve_lang_code_for_voice(voice: str) -> str:
    first_v = voice.split(",")[0].strip()
    if first_v.startswith("h"):
        return "h"  # Native Indian G2P (`EspeakG2P(language='hi')`) — authentic Indian accent!
    if first_v.startswith("b"):
        return "b"
    return "a"


def pre_synthesize_calm_narration(
    text: str,
    cache_dir: Path,
    *,
    voice: str = DEFAULT_STORYTELLER_VOICE,
    speed: float = DEFAULT_CALM_SPEED,
    model_repo: str = DEFAULT_STORYTELLER_MODEL,
) -> tuple[Optional[Path], float, str]:
    """Synthesize calm Indian-accented speech ONCE into `cache_dir` and return `(wav_path, natural_dur_sec, engine)`.

    Allows Phase 4 (Director) to know the EXACT calm spoken duration before choosing `out_sec`
    so clips NEVER feel rushed and NEVER cut away before the visual payoff hold!
    """
    clean_text = " ".join(text.strip().split())
    if not clean_text:
        return None, 0.0, "none"

    cache_dir.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha1(f"{voice}|{speed:.2f}|{clean_text}".encode("utf-8")).hexdigest()[:12]
    cached_wav = cache_dir / f"vo_{digest}.wav"
    if cached_wav.exists() and cached_wav.stat().st_size > 400:
        dur = _probe_wav_duration(cached_wav)
        if dur > 0.2:
            return cached_wav, round(dur, 3), f"kokoro_indian_neural:{voice}"

    model = _get_kokoro_model(model_repo=model_repo)
    if model is not None:
        try:
            import mlx.core as mx  # type: ignore[import-not-found]
            from mlx_audio.audio_io import write as audio_write  # type: ignore[import-not-found]

            lang_code = _resolve_lang_code_for_voice(voice)
            formatted_txt = _prepare_indian_storyteller_text(clean_text)
            pause_samples = int(model.sample_rate * 0.24)  # Calm 240ms breath between clauses
            silence_gap = mx.zeros((pause_samples,), dtype=mx.float32)

            raw_chunks = [
                r.audio
                for r in model.generate(
                    formatted_txt,
                    voice=voice,
                    speed=speed,
                    lang_code=lang_code,
                )
                if getattr(r, "audio", None) is not None
            ]
            if raw_chunks:
                spaced: list[Any] = []
                for idx, ch in enumerate(raw_chunks):
                    if idx > 0:
                        spaced.append(silence_gap)
                    spaced.append(ch)
                audio = mx.concatenate(spaced, axis=0) if len(spaced) > 1 else spaced[0]
                audio_write(str(cached_wav), audio, model.sample_rate)
                if cached_wav.exists() and cached_wav.stat().st_size > 400:
                    return cached_wav, round(_probe_wav_duration(cached_wav), 3), f"kokoro_indian_neural:{voice}"
        except Exception:  # noqa: BLE001
            cached_wav.unlink(missing_ok=True)

    # Fallback for sandboxed pytest unit tests
    aiff_tmp = cache_dir / f"vo_{digest}.aiff"
    res = subprocess.run(["say", "-v", "Rishi", "-r", "158", "-o", str(aiff_tmp), clean_text], capture_output=True, text=True)
    if res.returncode != 0:
        res = subprocess.run(["say", "-r", "158", "-o", str(aiff_tmp), clean_text], capture_output=True, text=True)
    if res.returncode == 0 and aiff_tmp.exists() and aiff_tmp.stat().st_size > 100:
        subprocess.run(["ffmpeg", "-y", "-i", str(aiff_tmp), "-c:a", "pcm_s16le", str(cached_wav)], check=True, capture_output=True)
        aiff_tmp.unlink(missing_ok=True)
        return cached_wav, round(_probe_wav_duration(cached_wav), 3), "macos_rishi_indian_fallback"

    aiff_tmp.unlink(missing_ok=True)
    # Deterministic duration estimate when running inside audio-less sandboxed pytest
    est_words = len(clean_text.split())
    return None, round(max(1.2, est_words * 0.44), 3), "estimated"


def synthesize_storyteller_narration(
    text: str,
    out_wav: Path,
    target_dur: float,
    *,
    lead_in_sec: float = 0.32,
    voice: str = DEFAULT_STORYTELLER_VOICE,
    speed: float = DEFAULT_CALM_SPEED,
    model_repo: str = DEFAULT_STORYTELLER_MODEL,
    cache_dir: Optional[Path] = None,
) -> tuple[bool, float, str]:
    """Synthesize calm Indian-accented narration fitted cleanly into `target_dur` (avoiding rushed speed-ups)."""
    clean_text = " ".join(text.strip().split())
    if not clean_text or target_dur <= 0.35:
        return False, 0.0, "none"

    c_dir = cache_dir or (out_wav.parent / "_vo_cache")
    raw_speech_path, raw_dur, engine_used = pre_synthesize_calm_narration(
        clean_text,
        c_dir,
        voice=voice,
        speed=speed,
        model_repo=model_repo,
    )
    if raw_speech_path is None or not raw_speech_path.exists() or raw_dur <= 0.05:
        return False, 0.0, "none"

    avail_speech_window = max(0.40, target_dur - lead_in_sec - 0.18)
    tempo = 1.0
    atempo_filter = ""
    # Only apply a tiny, imperceptible nudge (<= 1.08x) if ever slightly over; elastic timeline avoids this completely!
    if raw_dur > avail_speech_window * 1.02:
        tempo = min(1.10, raw_dur / max(0.35, avail_speech_window * 0.98))
        atempo_filter = f"atempo={tempo:.3f},"

    actual_spoken_dur = round(min(avail_speech_window, raw_dur / tempo), 3)
    delay_ms = max(0, int(round(lead_in_sec * 1000)))

    # Warm, calm Indian documentary vocal chain: gentle low warmth + smooth de-harshness above 6.5kHz
    af = (
        f"{atempo_filter}"
        "highpass=f=75,"
        "lowpass=f=7800,"
        "equalizer=f=195:t=q:w=1.0:g=2.0,"
        "equalizer=f=3100:t=q:w=1.2:g=1.0,"
        "acompressor=threshold=-20dB:ratio=2.4:attack=18:release=220:makeup=1.6,"
        "aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo,"
        f"adelay={delay_ms}|{delay_ms},"
        f"apad=whole_dur={target_dur:.3f}"
    )
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(raw_speech_path),
            "-af",
            af,
            "-t",
            f"{target_dur:.3f}",
            "-c:a",
            "pcm_s16le",
            str(out_wav),
        ],
        check=True,
        capture_output=True,
    )
    return out_wav.exists(), actual_spoken_dur, engine_used
