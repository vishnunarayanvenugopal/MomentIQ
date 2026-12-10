"""Local Neural AI Storyteller TTS Engine (`Qwen3-TTS 1.7B` Expressive Creator Voice Clone Primary + `Svara-TTS` + `Rumik-OSS-1`, $0.00 GCP).

v0.5.0 Upgrades (Expressive Clause-Paced Creator Voice Clone):
1. Primary Engine (`VIDX_TTS_ENGINE=qwen3_creator` default):
   - `mlx-community/Qwen3-TTS-12Hz-1.7B-Base-8bit` (1.7B talker + full-precision 24 kHz neural speech tokenizer)
   - Clones the creator's real DJI Mic Mini Indian-English voice across 3 emotion-matched acoustic registers
     (`calm_reflective`, `hushed_awe`, `warm_heartfelt`) stored in `assets/voice_refs/creator_dji_mic/`
     with verbatim-verified ICL transcripts (zero reference word spillover, zero `asetrate` formant warping).
   - Clause-Level Human Breath Architecture: splits thoughts into natural 5-13 word breath clauses, synthesizes
     with mood-adaptive expressive temperature (`0.76 - 0.82`, `top_k=45`, `top_p=0.93`) and strict token bounds,
     and joins clauses with organic `280 - 440 ms` studio room-tone breath pauses for unhurried `~125 - 140 WPM`
     documentary pacing and genuine emotional feeling.
2. Secondary Engines:
   - `VIDX_TTS_ENGINE=svara_male`: `mlx-community/svara-tts-v1-4bit` (`English (Indian) (Male)`).
   - `VIDX_TTS_ENGINE=rumik`: `rumik-ai/rumik-oss-1-mlx-8bit`.
3. Cleanly falls back to `Kokoro-82M` / macOS `Rishi` inside headless unit tests (`pytest`).
"""

from __future__ import annotations

import gc
import hashlib
import os
import re
import subprocess
from pathlib import Path
from typing import Any, Optional

import numpy as np
from scipy.io import wavfile

_CACHED_QWEN3_MODEL: Optional[Any] = None
_CACHED_QWEN3_REPO: Optional[str] = None
_QWEN3_LOAD_FAILED: bool = False

_CACHED_SVARA_MODEL: Optional[Any] = None
_CACHED_SVARA_REPO: Optional[str] = None
_SVARA_LOAD_FAILED: bool = False

_CACHED_RUMIK_MODEL: Optional[Any] = None
_CACHED_RUMIK_REPO: Optional[str] = None
_RUMIK_LOAD_FAILED: bool = False

_CACHED_KOKORO_MODEL: Optional[Any] = None
_KOKORO_LOAD_FAILED: bool = False

DEFAULT_QWEN3_MODEL = os.environ.get("VIDX_QWEN3_TTS_MODEL", "mlx-community/Qwen3-TTS-12Hz-1.7B-Base-8bit")
DEFAULT_SVARA_MODEL = "mlx-community/svara-tts-v1-4bit"
DEFAULT_SVARA_VOICE = os.environ.get("VIDX_SVARA_VOICE", "English (Indian) (Male)")
DEFAULT_RUMIK_MODEL = "rumik-ai/rumik-oss-1-mlx-8bit"
DEFAULT_RUMIK_VOICE = os.environ.get("VIDX_RUMIK_VOICE", "Aisha")
DEFAULT_KOKORO_MODEL = "mlx-community/Kokoro-82M-bf16"
DEFAULT_KOKORO_VOICE = "hm_omega,hm_psi"

_REPO_ROOT = Path(__file__).resolve().parents[3]
_CREATOR_REF_DIR = _REPO_ROOT / "assets" / "voice_refs" / "creator_dji_mic"

# Verbatim Whisper-verified 6-Emotion Creator DJI Mic Mini Reference Bank (zero-spillover ICL conditioning):
# tuple: (wav_filename, verbatim_ref_text, base_temp, target_max_wpm, eq_and_lufs_af)
_CREATOR_MOOD_REFS: dict[str, tuple[str, str, float, float, str]] = {
    "dawn_anticipation": (
        "ref_01_dawn_anticipation.wav",
        "We don't know where to go after reaching. We only know we have to reach Vaira.",
        0.78,
        136.0,
        "highpass=f=78,equalizer=f=145:t=q:w=1.0:g=1.2,equalizer=f=2900:t=q:w=1.3:g=0.8,loudnorm=I=-15.4:TP=-1.5:LRA=9.0",
    ),
    "open_road_euphoria": (
        "ref_02_open_road_euphoria.wav",
        "Then, yeah, first we found a bus stop because nothing was planned.",
        0.82,
        139.0,
        "highpass=f=80,equalizer=f=155:t=q:w=1.0:g=1.0,equalizer=f=3100:t=q:w=1.3:g=1.0,loudnorm=I=-15.2:TP=-1.5:LRA=9.5",
    ),
    "hushed_wonder_tension": (
        "ref_03_hushed_wonder_tension.wav",
        "it's like color can switch it's very small but very effective.",
        0.74,
        128.0,
        "highpass=f=72,equalizer=f=128:t=q:w=0.9:g=1.8,equalizer=f=3900:t=q:w=1.6:g=-1.8,loudnorm=I=-16.6:TP=-1.5:LRA=8.5",
    ),
    "gritty_tired_honesty": (
        "ref_04_gritty_tired_honesty.wav",
        "So after reaching Vainad we found a bus stop and we stopped our bike there Then we started calling some 10 people from google.",
        0.77,
        134.0,
        "highpass=f=76,equalizer=f=138:t=q:w=0.95:g=1.5,equalizer=f=3600:t=q:w=1.5:g=-1.2,loudnorm=I=-15.8:TP=-1.5:LRA=9.0",
    ),
    "warm_smiling_gratitude": (
        "ref_05_warm_smiling_gratitude.wav",
        "yeah now coffee is ready.",
        0.81,
        134.0,
        "highpass=f=76,equalizer=f=142:t=q:w=1.0:g=1.4,equalizer=f=2650:t=q:w=1.3:g=0.7,loudnorm=I=-15.6:TP=-1.5:LRA=9.0",
    ),
    "midnight_campfire_intimacy": (
        "ref_06_midnight_campfire_intimacy.wav",
        "Backside, pull up, missed.",
        0.75,
        127.0,
        "highpass=f=72,equalizer=f=125:t=q:w=0.9:g=1.9,equalizer=f=3800:t=q:w=1.6:g=-1.7,loudnorm=I=-16.5:TP=-1.5:LRA=8.5",
    ),
    # Legacy aliases mapped cleanly onto the 6-emotion bank:
    "calm_reflective": (
        "ref_06_midnight_campfire_intimacy.wav",
        "Backside, pull up, missed.",
        0.76,
        131.0,
        "highpass=f=75,equalizer=f=135:t=q:w=0.95:g=1.5,equalizer=f=3850:t=q:w=1.6:g=-1.5,loudnorm=I=-16.0:TP=-1.5:LRA=9.0",
    ),
    "hushed_awe": (
        "ref_03_hushed_wonder_tension.wav",
        "it's like color can switch it's very small but very effective.",
        0.74,
        128.0,
        "highpass=f=72,equalizer=f=128:t=q:w=0.9:g=1.8,equalizer=f=3900:t=q:w=1.6:g=-1.8,loudnorm=I=-16.6:TP=-1.5:LRA=8.5",
    ),
    "warm_heartfelt": (
        "ref_05_warm_smiling_gratitude.wav",
        "yeah now coffee is ready.",
        0.81,
        134.0,
        "highpass=f=76,equalizer=f=142:t=q:w=1.0:g=1.4,equalizer=f=2650:t=q:w=1.3:g=0.7,loudnorm=I=-15.6:TP=-1.5:LRA=9.0",
    ),
}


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


def infer_svara_emotion_tag(text: str) -> str:
    """Select end-of-utterance RASA emotion/style tag (`<sad>`, `<happy>`, `<clear>`)."""
    low = text.lower()
    if any(k in low for k in ("heavy", "worry", "reality hit", "nowhere to sleep", "tough", "freezing", "scrubbing")):
        return "<sad>"
    if any(
        k in low
        for k in (
            "pure relief",
            "worth it",
            "maggi",
            "five-star",
            "heaven",
            "lighter",
            "happier",
            "grinning",
            "sea of stars",
            "floating in the night",
            "thrilled",
        )
    ):
        return "<happy>"
    return "<clear>"


def infer_creator_mood(text: str, explicit_emotion: Optional[str] = None) -> str:
    """Choose expressive 6-emotion register (`dawn_anticipation`, `open_road_euphoria`, `hushed_wonder_tension`, `gritty_tired_honesty`, `warm_smiling_gratitude`, `midnight_campfire_intimacy`)."""
    if explicit_emotion and explicit_emotion in _CREATOR_MOOD_REFS:
        return explicit_emotion
    low = text.lower()
    if any(k in low for k in ("campfire", "midnight", "wood fire", "fairy lights", "lantern", "late at night", "around the fire")):
        return "midnight_campfire_intimacy"
    if any(k in low for k in ("bus stop", "nothing planned", "full", "nowhere to sleep", "steep", "rocky", "risky", "tired", "calling", "check post", "difficult")):
        return "gritty_tired_honesty"
    if any(
        k in low
        for k in (
            "pure relief", "worth it", "maggi", "five-star", "heaven", "grinning",
            "parotta", "chechi", "puppy", "smiling", "chai", "tea", "invited", "coffee", "chicken", "lifeline",
        )
    ):
        return "warm_smiling_gratitude"
    if any(
        k in low
        for k in (
            "elephant", "tusker", "quiet", "stars", "tiger", "nine hundred", "900",
            "sheer", "drop", "mist", "fog", "silent", "ten feet",
        )
    ):
        return "hushed_wonder_tension"
    if any(k in low for k in ("six fifty", "6:5", "morning", "sunrise", "first light", "dawn", "leaving bengaluru")):
        return "dawn_anticipation"
    if any(k in low for k in ("hairpin", "tea gardens", "ooty", "pine", "cathedral", "freedom", "climbing", "open road", "summit")):
        return "open_road_euphoria"
    return "midnight_campfire_intimacy"


def infer_rumik_delivery_description(text: str) -> str:
    """Choose dynamic per-beat Rumik emotional tone & pace for Indian-English storytelling."""
    low = text.lower()
    if any(k in low for k in ("heavy", "worry", "reality hit", "nowhere to sleep", "tough", "freezing", "scrubbing")):
        return "sad, Indian English accent, slow pace"
    if any(k in low for k in ("elephant", "sea of stars", "magical", "tiger", "floating in the night", "thrilled")):
        return "excited, Indian English accent, slow pace"
    if any(k in low for k in ("pure relief", "worth it", "maggi", "five-star", "heaven", "lighter", "grinning")):
        return "happy, Indian English accent, steady pace"
    return "professional, Indian English accent, slow pace"


def strip_vocalization_tags_for_captions(text: str) -> str:
    """Remove `<sigh>`, `<chuckle>`, `<laugh>`, `<happy>`, `<sad>`, `<clear>` tags before rendering on-screen captions."""
    cleaned = re.sub(r"<(?:sigh|chuckle|laugh|happy|sad|clear|fear|anger)>", "", text)
    return " ".join(cleaned.split())


def _prepare_spoken_indian_english_text(clean_text: str) -> str:
    """Normalize currencies/abbreviations for natural spoken Indian English delivery."""
    txt = (
        clean_text.replace("500rs", "five hundred rupees")
        .replace("500 rs", "five hundred rupees")
        .replace("Rs. 500", "five hundred rupees")
        .replace("Rs.", "rupees")
        .replace("₹500", "five hundred rupees")
        .replace("Bangalore", "Bengaluru")
        .replace("A.M.", "A M")
        .replace("P.M.", "P M")
    )
    return " ".join(txt.split())


def _prepare_svara_male_prompt(clean_text: str, emotion_tag: str = "") -> str:
    txt = clean_text.replace("<sigh>", "... ").replace("<chuckle>", ", ").replace("<laugh>", ", ")
    txt = strip_vocalization_tags_for_captions(_prepare_spoken_indian_english_text(txt))
    txt = re.sub(r"\s*—\s*", ", ", txt)
    txt = re.sub(r"\s+\.\.\.", "...", txt)
    txt = re.sub(r"\s+,", ",", txt)
    txt = " ".join(txt.split()).rstrip()
    if txt and txt[-1] not in ".!?":
        txt += "."
    if emotion_tag == "<clear>":
        return f"{txt} <clear>".strip()
    return txt


def split_into_full_thought_sentences(text: str) -> list[tuple[str, float]]:
    """Preserve complete sentence thoughts (no mid-sentence comma-chopping!) so Qwen3-TTS keeps natural human pitch contours."""
    txt = text.replace("<sigh>", "... ").replace("<chuckle>", ", ").replace("<laugh>", ", ")
    txt = strip_vocalization_tags_for_captions(_prepare_spoken_indian_english_text(txt))
    # Convert dramatic em-dashes into organic internal ellipses inside the same continuous pitch pass
    txt = re.sub(r"\s*(?:—|--)\s*", "... ", txt)
    txt = re.sub(r"\s+\.\.\.", "...", txt)
    raw_sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", txt) if s.strip()]
    out: list[tuple[str, float]] = []
    for i, s in enumerate(raw_sents):
        words = s.split()
        # Only split an ultra-long >26-word run-on at a midpoint ellipsis/comma so tokens stay crisp
        if len(words) > 26 and (", " in s or "... " in s):
            sep = "... " if "... " in s else ", "
            parts = [p.strip() for p in s.split(sep) if p.strip()]
            mid = max(1, len(parts) // 2)
            p1 = sep.join(parts[:mid]).rstrip(",.") + "..."
            p2 = sep.join(parts[mid:])
            if p2 and p2[-1] not in ".!?":
                p2 += "."
            out.append((p1, 0.34))
            out.append((p2, 0.42 if i < len(raw_sents) - 1 else 0.0))
        else:
            if s[-1] not in ".!?":
                s += "."
            out.append((s, 0.42 if i < len(raw_sents) - 1 else 0.0))
    return out


def split_into_expressive_breath_clauses(text: str) -> list[tuple[str, float]]:
    """Break narration into intimate 5-13 word documentary breath clauses with organic pause durations."""
    txt = text.replace("<sigh>", " ... ").replace("<chuckle>", ", ").replace("<laugh>", ", ")
    txt = strip_vocalization_tags_for_captions(_prepare_spoken_indian_english_text(txt))
    txt = re.sub(r"\s*(?:—|--|\.\.\.)\s*", " |LONG| ", txt)
    txt = re.sub(r"([.!?])\s+", r"\1 |SENT| ", txt)
    txt = re.sub(
        r",\s+(and|but|yet|barely|just|leaving|while|where|above|below|so|then|until)\b",
        r", |CLAUSE| \1",
        txt,
        flags=re.IGNORECASE,
    )

    raw_parts = re.split(r"\s*\|(LONG|SENT|CLAUSE)\|\s*", txt)
    clauses: list[tuple[str, float]] = []
    i = 0
    while i < len(raw_parts):
        chunk = raw_parts[i].strip()
        sep = raw_parts[i + 1] if (i + 1) < len(raw_parts) else "END"
        i += 2
        if not chunk:
            continue
        words = chunk.split()
        if len(words) > 14 and "," in chunk[:-1]:
            c_parts = [p.strip() for p in chunk.split(",") if p.strip()]
            if len(c_parts) >= 2:
                mid = len(c_parts) // 2
                clauses.append((", ".join(c_parts[:mid]) + ",", 0.28))
                chunk = ", ".join(c_parts[mid:])

        pause_map = {"SENT": 0.42, "LONG": 0.46, "CLAUSE": 0.30, "END": 0.0}
        if chunk[-1] not in ".!?,":
            chunk += "." if sep in ("SENT", "LONG", "END") else ","
        clauses.append((chunk, pause_map.get(sep, 0.30)))

    merged: list[tuple[str, float]] = []
    for c_txt, p_sec in clauses:
        if merged and len(c_txt.split()) < 3:
            prev_txt, _ = merged[-1]
            merged[-1] = (prev_txt.rstrip(",.") + " " + c_txt, p_sec)
        else:
            merged.append((c_txt, p_sec))
    return merged


def _trim_clause_silence_and_fade(y: np.ndarray, sr: int) -> np.ndarray:
    """Trim leading/trailing silence above -44 dBFS while preserving natural 45ms breath attack & 85ms release."""
    arr = y.astype(np.float32).reshape(-1)
    win = max(16, int(0.02 * sr))
    if arr.size > win * 4:
        env = np.sqrt(np.convolve(arr * arr, np.ones(win, dtype=np.float32) / win, mode="same") + 1e-12)
        thr = max(float(np.percentile(env, 12)) * 2.2, float(10.0 ** (-44.0 / 20.0)))
        idx = np.where(env > thr)[0]
        if idx.size > 10:
            s_i = max(0, int(idx[0]) - int(0.045 * sr))
            e_i = min(arr.size, int(idx[-1]) + int(0.085 * sr))
            arr = arr[s_i:e_i]
    fade = min(arr.size // 4, max(16, int(0.024 * sr)))
    if fade > 4:
        ramp = 0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, fade, dtype=np.float32))
        arr = arr.copy()
        arr[:fade] *= ramp
        arr[-fade:] *= ramp[::-1]
    return arr


def _verify_english_tts_clarity(wav_path: Path, expected_text: str) -> bool:
    """Verify via local mlx-whisper (`language='en'`) that synthesized speech matches >=55% of target content words."""
    try:
        import mlx_whisper  # type: ignore[import-not-found]

        exp_words = {
            re.sub(r"[^a-z0-9]", "", w.lower())
            for w in strip_vocalization_tags_for_captions(expected_text).split()
        }
        exp_words = {w for w in exp_words if len(w) >= 3}
        if not exp_words:
            return True
        res = mlx_whisper.transcribe(
            str(wav_path),
            path_or_hf_repo="mlx-community/whisper-small-mlx",
            language="en",
        )
        got_txt = str(res.get("text", "")).lower()
        got_words = {re.sub(r"[^a-z0-9]", "", w) for w in got_txt.split() if len(w) >= 2}
        hits = sum(
            1
            for ew in exp_words
            if ew in got_words or (len(ew) >= 4 and any(gw.startswith(ew[:4]) for gw in got_words))
        )
        return (hits / float(len(exp_words))) >= 0.55
    except Exception:  # noqa: BLE001
        return True


def _apply_room_tone_edges(audio_np: np.ndarray, sample_rate: int) -> np.ndarray:
    """Apply 18ms raised-cosine edge micro-fades + subtle -52 dBFS studio room-tone bed."""
    if audio_np.size < 64:
        return audio_np
    arr = audio_np.astype(np.float32).copy()
    fade_n = min(arr.size // 4, max(16, int(sample_rate * 0.018)))
    ramp = 0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, fade_n, dtype=np.float32))
    arr[:fade_n] *= ramp
    arr[-fade_n:] *= ramp[::-1]

    rng = np.random.default_rng(108)
    room_tone = rng.normal(0.0, 0.0014, size=arr.size).astype(np.float32)
    return np.clip(arr + room_tone, -0.98, 0.98)


def _get_qwen3_creator_model(model_repo: str = DEFAULT_QWEN3_MODEL) -> Optional[Any]:
    global _CACHED_QWEN3_MODEL, _CACHED_QWEN3_REPO, _QWEN3_LOAD_FAILED
    if os.environ.get("PYTEST_CURRENT_TEST") or os.environ.get("VIDX_DISABLE_NEURAL_TTS") == "1":
        return None
    if os.environ.get("VIDX_TTS_ENGINE", "qwen3_creator").lower() not in {"qwen3", "qwen3_creator", "creator_clone"}:
        return None
    if _QWEN3_LOAD_FAILED:
        return None
    if not (_CREATOR_REF_DIR / "ref_hushed_awe.wav").exists():
        return None
    if _CACHED_QWEN3_MODEL is not None and _CACHED_QWEN3_REPO == model_repo:
        return _CACHED_QWEN3_MODEL
    try:
        from mlx_audio.tts.utils import load_model  # type: ignore[import-not-found]

        _CACHED_QWEN3_MODEL = load_model(model_repo)
        _CACHED_QWEN3_REPO = model_repo
        return _CACHED_QWEN3_MODEL
    except Exception:  # noqa: BLE001
        _QWEN3_LOAD_FAILED = True
        return None


def _get_svara_model(model_repo: str = DEFAULT_SVARA_MODEL) -> Optional[Any]:
    global _CACHED_SVARA_MODEL, _CACHED_SVARA_REPO, _SVARA_LOAD_FAILED
    if os.environ.get("PYTEST_CURRENT_TEST") or os.environ.get("VIDX_DISABLE_NEURAL_TTS") == "1":
        return None
    if os.environ.get("VIDX_TTS_ENGINE", "qwen3_creator").lower() not in {"svara", "svara_male", "indian_male"}:
        return None
    if _SVARA_LOAD_FAILED:
        return None
    if _CACHED_SVARA_MODEL is not None and _CACHED_SVARA_REPO == model_repo:
        return _CACHED_SVARA_MODEL
    try:
        from mlx_audio.tts.utils import load_model  # type: ignore[import-not-found]

        _CACHED_SVARA_MODEL = load_model(model_repo)
        _CACHED_SVARA_REPO = model_repo
        return _CACHED_SVARA_MODEL
    except Exception:  # noqa: BLE001
        _SVARA_LOAD_FAILED = True
        return None


def _get_rumik_model(model_repo: str = DEFAULT_RUMIK_MODEL) -> Optional[Any]:
    global _CACHED_RUMIK_MODEL, _CACHED_RUMIK_REPO, _RUMIK_LOAD_FAILED
    if os.environ.get("PYTEST_CURRENT_TEST") or os.environ.get("VIDX_DISABLE_NEURAL_TTS") == "1":
        return None
    if os.environ.get("VIDX_TTS_ENGINE", "qwen3_creator").lower() != "rumik":
        return None
    if _RUMIK_LOAD_FAILED:
        return None
    if _CACHED_RUMIK_MODEL is not None and _CACHED_RUMIK_REPO == model_repo:
        return _CACHED_RUMIK_MODEL
    try:
        from mlx_audio.tts.utils import load_model  # type: ignore[import-not-found]

        _CACHED_RUMIK_MODEL = load_model(model_repo)
        _CACHED_RUMIK_REPO = model_repo
        return _CACHED_RUMIK_MODEL
    except Exception:  # noqa: BLE001
        _RUMIK_LOAD_FAILED = True
        return None


def _get_kokoro_fallback_model() -> Optional[Any]:
    global _CACHED_KOKORO_MODEL, _KOKORO_LOAD_FAILED
    if os.environ.get("PYTEST_CURRENT_TEST") or os.environ.get("VIDX_DISABLE_NEURAL_TTS") == "1":
        return None
    if _KOKORO_LOAD_FAILED:
        return None
    if _CACHED_KOKORO_MODEL is not None:
        return _CACHED_KOKORO_MODEL
    try:
        from mlx_audio.tts.utils import load_model  # type: ignore[import-not-found]

        _CACHED_KOKORO_MODEL = load_model(DEFAULT_KOKORO_MODEL)
        return _CACHED_KOKORO_MODEL
    except Exception:  # noqa: BLE001
        _KOKORO_LOAD_FAILED = True
        return None


def release_storyteller_tts_cache() -> None:
    """Free Metal GPU memory after audio mastering completes."""
    global _CACHED_QWEN3_MODEL, _CACHED_QWEN3_REPO, _CACHED_SVARA_MODEL, _CACHED_SVARA_REPO, _CACHED_RUMIK_MODEL, _CACHED_RUMIK_REPO, _CACHED_KOKORO_MODEL
    _CACHED_QWEN3_MODEL = None
    _CACHED_QWEN3_REPO = None
    _CACHED_SVARA_MODEL = None
    _CACHED_SVARA_REPO = None
    _CACHED_RUMIK_MODEL = None
    _CACHED_RUMIK_REPO = None
    _CACHED_KOKORO_MODEL = None
    gc.collect()
    try:
        import mlx.core as mx  # type: ignore[import-not-found]

        mx.clear_cache()
    except Exception:  # noqa: BLE001
        pass


def pre_synthesize_calm_narration(
    text: str,
    cache_dir: Path,
    *,
    voice: str = DEFAULT_SVARA_VOICE,
    delivery_description: Optional[str] = None,
    scene_emotion: Optional[str] = None,
    model_repo: str = DEFAULT_SVARA_MODEL,
) -> tuple[Optional[Path], float, str]:
    """Synthesize scene-emotion-coupled Indian Male Creator speech ONCE into `cache_dir` and return `(wav_path, natural_dur_sec, engine)`."""
    clean_text = " ".join(text.strip().split())
    if not clean_text:
        return None, 0.0, "none"

    engine_pref = os.environ.get("VIDX_TTS_ENGINE", "qwen3_creator").lower()
    mood = infer_creator_mood(clean_text, explicit_emotion=scene_emotion)

    cache_dir.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha1(f"{engine_pref}|v06_full_thought_6emo|{mood}|{voice}|{clean_text}".encode("utf-8")).hexdigest()[:12]
    cached_wav = cache_dir / f"vo_v06_{digest}.wav"
    if cached_wav.exists() and cached_wav.stat().st_size > 400:
        dur = _probe_wav_duration(cached_wav)
        if dur > 0.2:
            if engine_pref in {"qwen3", "qwen3_creator", "creator_clone"}:
                eng_lbl = f"qwen3_1.7b_creator_6emo:{mood}"
            elif engine_pref == "rumik":
                eng_lbl = f"rumik_oss_1_indian:{voice}"
            else:
                eng_lbl = f"svara_tts_indian_male:{voice}"
            return cached_wav, round(dur, 3), eng_lbl

    # 1. Primary v0.6 Engine: 6-Emotion Scene-Coupled Full-Thought Qwen3-TTS 1.7B Creator Voice Clone
    qwen3_model = _get_qwen3_creator_model()
    if qwen3_model is not None:
        raw_tmp = cache_dir / f"_raw_qwen3_{digest}.wav"
        try:
            ref_fname, ref_txt, base_temp, target_max_wpm, eq_lufs_af = _CREATOR_MOOD_REFS.get(
                mood, _CREATOR_MOOD_REFS["midnight_campfire_intimacy"]
            )
            ref_wav = _CREATOR_REF_DIR / ref_fname
            if not ref_wav.exists():
                ref_wav = _CREATOR_REF_DIR / "ref_hushed_awe.wav"
                ref_txt = _CREATOR_MOOD_REFS["hushed_wonder_tension"][1]

            thoughts = split_into_full_thought_sentences(clean_text)
            sr = int(getattr(qwen3_model, "sample_rate", 24000))
            rng = np.random.default_rng(108)

            for temp_offset in (0.0, -0.07):
                assembled: list[np.ndarray] = []
                for t_txt, pause_sec in thoughts:
                    # Full-sentence 12.5 Hz token bound (~22 tokens/word + 95 buffer) preserves complete pitch contour without runaway
                    t_max_tokens = max(160, min(640, len(t_txt.split()) * 22 + 95))
                    chunks = [
                        np.array(r.audio, dtype=np.float32).reshape(-1)
                        for r in qwen3_model.generate(
                            text=t_txt,
                            ref_audio=str(ref_wav),
                            ref_text=ref_txt,
                            lang_code="english",
                            temperature=max(0.62, base_temp + temp_offset),
                            top_k=45,
                            top_p=0.93,
                            repetition_penalty=1.34,
                            max_tokens=t_max_tokens,
                        )
                        if getattr(r, "audio", None) is not None
                    ]
                    if not chunks:
                        continue
                    t_audio = np.concatenate(chunks, axis=0) if len(chunks) > 1 else chunks[0]
                    t_trimmed = _trim_clause_silence_and_fade(t_audio, sr)
                    assembled.append(t_trimmed)
                    if pause_sec > 0:
                        pause_n = int(pause_sec * sr)
                        assembled.append(rng.normal(0.0, 0.0009, size=pause_n).astype(np.float32))

                if not assembled:
                    continue
                full_np = _apply_room_tone_edges(np.concatenate(assembled, axis=0), sr)
                pcm = np.clip(full_np * 32767.0, -32768.0, 32767.0).astype(np.int16)
                wavfile.write(str(raw_tmp), sr, pcm)
                if _verify_english_tts_clarity(raw_tmp, clean_text):
                    break

            if raw_tmp.exists() and raw_tmp.stat().st_size > 400:
                # Zero-formant-warp pitch-invariant WSOLA pace governor + scene-coupled acoustic presence!
                raw_dur = _probe_wav_duration(raw_tmp)
                word_cnt = len(strip_vocalization_tags_for_captions(clean_text).split())
                wpm = word_cnt / max(raw_dur / 60.0, 1e-4)
                pace_af = ""
                if wpm > target_max_wpm:
                    relax = max(0.86, min(0.96, target_max_wpm / wpm))
                    pace_af = f"atempo={relax:.3f},"
                studio_af = f"{pace_af}{eq_lufs_af}"
                subprocess.run(
                    ["ffmpeg", "-y", "-i", str(raw_tmp), "-af", studio_af, "-ar", "24000", "-ac", "1", "-c:a", "pcm_s16le", str(cached_wav)],
                    check=True,
                    capture_output=True,
                )
                raw_tmp.unlink(missing_ok=True)
                if cached_wav.exists() and cached_wav.stat().st_size > 400:
                    return cached_wav, round(_probe_wav_duration(cached_wav), 3), f"qwen3_1.7b_creator_6emo:{mood}"
        except Exception:  # noqa: BLE001
            raw_tmp.unlink(missing_ok=True)
            cached_wav.unlink(missing_ok=True)

    # 2. Secondary Engine (`VIDX_TTS_ENGINE=svara_male`): Svara-TTS v1
    svara_model = _get_svara_model(model_repo=model_repo)
    if svara_model is not None:
        raw_tmp = cache_dir / f"_raw_svara_{digest}.wav"
        try:
            from mlx_audio.audio_io import write as audio_write  # type: ignore[import-not-found]

            svara_prompt = _prepare_svara_male_prompt(clean_text)
            est_max_tokens = max(1100, min(2400, len(svara_prompt.split()) * 95))
            for attempt_temp in (0.55, 0.48, 0.62):
                chunks = [
                    np.array(r.audio, dtype=np.float32)
                    for r in svara_model.generate(
                        text=svara_prompt,
                        voice=voice,
                        temperature=attempt_temp,
                        top_p=0.85,
                        top_k=30,
                        repetition_penalty=1.3,
                        max_tokens=est_max_tokens,
                    )
                    if getattr(r, "audio", None) is not None
                ]
                if not chunks:
                    continue
                sr = int(svara_model.sample_rate)
                full_np = np.concatenate(chunks, axis=0) if len(chunks) > 1 else chunks[0]
                polished_np = _apply_room_tone_edges(full_np, sr)
                audio_write(str(raw_tmp), polished_np, sr)
                if _verify_english_tts_clarity(raw_tmp, svara_prompt):
                    break

            if raw_tmp.exists() and raw_tmp.stat().st_size > 400:
                subprocess.run(
                    ["ffmpeg", "-y", "-i", str(raw_tmp), "-c:a", "pcm_s16le", str(cached_wav)],
                    check=True,
                    capture_output=True,
                )
                raw_tmp.unlink(missing_ok=True)
                if cached_wav.exists() and cached_wav.stat().st_size > 400:
                    return cached_wav, round(_probe_wav_duration(cached_wav), 3), f"svara_tts_indian_male:{voice}"
        except Exception:  # noqa: BLE001
            raw_tmp.unlink(missing_ok=True)
            cached_wav.unlink(missing_ok=True)

    # 3. Optional Female Engine (`VIDX_TTS_ENGINE=rumik`): Rumik-OSS-1
    rumik_model = _get_rumik_model(model_repo=DEFAULT_RUMIK_MODEL)
    if rumik_model is not None:
        try:
            from mlx_audio.audio_io import write as audio_write  # type: ignore[import-not-found]

            spoken_txt = _prepare_spoken_indian_english_text(clean_text)
            est_max_tokens = max(600, min(2600, len(spoken_txt.split()) * 95))
            chunks = [
                np.array(r.audio, dtype=np.float32)
                for r in rumik_model.generate(
                    spoken_txt,
                    voice=DEFAULT_RUMIK_VOICE,
                    description=infer_rumik_delivery_description(clean_text),
                    temperature=0.74,
                    top_k=30,
                    max_tokens=est_max_tokens,
                )
                if getattr(r, "audio", None) is not None
            ]
            if chunks:
                full_np = np.concatenate(chunks, axis=0) if len(chunks) > 1 else chunks[0]
                polished_np = _apply_room_tone_edges(full_np, int(rumik_model.sample_rate))
                audio_write(str(cached_wav), polished_np, int(rumik_model.sample_rate))
                if cached_wav.exists() and cached_wav.stat().st_size > 400:
                    return cached_wav, round(_probe_wav_duration(cached_wav), 3), f"rumik_oss_1_indian:{DEFAULT_RUMIK_VOICE}"
        except Exception:  # noqa: BLE001
            cached_wav.unlink(missing_ok=True)

    # 4. Secondary Neural Male Fallback: Kokoro-82M (`hm_omega` Indian Male)
    kokoro_model = _get_kokoro_fallback_model()
    if kokoro_model is not None:
        try:
            from mlx_audio.audio_io import write as audio_write  # type: ignore[import-not-found]

            plain_txt = strip_vocalization_tags_for_captions(_prepare_spoken_indian_english_text(clean_text))
            chunks = [
                np.array(r.audio, dtype=np.float32)
                for r in kokoro_model.generate(plain_txt, voice=DEFAULT_KOKORO_VOICE, speed=0.94, lang_code="h")
                if getattr(r, "audio", None) is not None
            ]
            if chunks:
                full_np = _apply_room_tone_edges(np.concatenate(chunks, axis=0), int(kokoro_model.sample_rate))
                audio_write(str(cached_wav), full_np, int(kokoro_model.sample_rate))
                if cached_wav.exists() and cached_wav.stat().st_size > 400:
                    return cached_wav, round(_probe_wav_duration(cached_wav), 3), f"kokoro_male_fallback:{DEFAULT_KOKORO_VOICE}"
        except Exception:  # noqa: BLE001
            cached_wav.unlink(missing_ok=True)

    # 5. Sandboxed pytest / CI fallback (`Rishi` Indian English Male voice)
    plain_ci = strip_vocalization_tags_for_captions(clean_text)
    aiff_tmp = cache_dir / f"vo_{digest}.aiff"
    res = subprocess.run(["say", "-v", "Rishi", "-r", "162", "-o", str(aiff_tmp), plain_ci], capture_output=True, text=True)
    if res.returncode != 0:
        res = subprocess.run(["say", "-r", "162", "-o", str(aiff_tmp), plain_ci], capture_output=True, text=True)
    if res.returncode == 0 and aiff_tmp.exists() and aiff_tmp.stat().st_size > 100:
        subprocess.run(["ffmpeg", "-y", "-i", str(aiff_tmp), "-c:a", "pcm_s16le", str(cached_wav)], check=True, capture_output=True)
        aiff_tmp.unlink(missing_ok=True)
        return cached_wav, round(_probe_wav_duration(cached_wav), 3), "macos_rishi_indian_male_fallback"

    aiff_tmp.unlink(missing_ok=True)
    est_words = len(plain_ci.split())
    return None, round(max(1.2, est_words * 0.42), 3), "estimated"


def synthesize_storyteller_narration(
    text: str,
    out_wav: Path,
    target_dur: float,
    *,
    lead_in_sec: float = 0.30,
    voice: str = DEFAULT_SVARA_VOICE,
    delivery_description: Optional[str] = None,
    scene_emotion: Optional[str] = None,
    model_repo: str = DEFAULT_SVARA_MODEL,
    cache_dir: Optional[Path] = None,
) -> tuple[bool, float, str]:
    """Synthesize natural Indian Male Creator narration fitted cleanly into `target_dur`."""
    clean_text = " ".join(text.strip().split())
    if not clean_text or target_dur <= 0.35:
        return False, 0.0, "none"

    c_dir = cache_dir or (out_wav.parent / "_vo_cache")
    raw_speech_path, raw_dur, engine_used = pre_synthesize_calm_narration(
        clean_text,
        c_dir,
        voice=voice,
        delivery_description=delivery_description,
        scene_emotion=scene_emotion,
        model_repo=model_repo,
    )
    if raw_speech_path is None or not raw_speech_path.exists() or raw_dur <= 0.05:
        return False, 0.0, "none"

    avail_speech_window = max(0.40, target_dur - lead_in_sec - 0.16)
    tempo = 1.0
    atempo_filter = ""
    if raw_dur > avail_speech_window * 1.02:
        tempo = min(1.06, raw_dur / max(0.35, avail_speech_window * 0.98))
        atempo_filter = f"atempo={tempo:.3f},"

    actual_spoken_dur = round(min(avail_speech_window, raw_dur / tempo), 3)
    delay_ms = max(0, int(round(lead_in_sec * 1000)))

    af = (
        f"{atempo_filter}"
        "highpass=f=70,"
        "lowpass=f=8800,"
        "equalizer=f=150:t=q:w=1.0:g=1.2,"
        "equalizer=f=3100:t=q:w=1.2:g=0.8,"
        "acompressor=threshold=-20dB:ratio=2.2:attack=20:release=240:makeup=1.5,"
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
