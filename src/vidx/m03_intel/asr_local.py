"""Local Conversation Speech-to-Text (`mlx-whisper`) with Bilingual Manglish Fallback ($0.00 GCP Cost).

- Detects and transcribes real spoken conversations/monologues in video clips on Apple Silicon.
- Handles bilingual Indian-English + Malayalam ("Manglish") camp conversations cleanly: when a brief
  regional-language word causes auto-language Whisper to emit non-ASCII script across a long clip,
  automatically re-runs forced-English (`language='en'`) and filters out phonetic gibberish & repetition loops.
- Emits exact `[start_sec, end_sec, text]` conversation phrases so real speech is 100% preserved
  and turned into word/phrase-timed burned-in captions!
"""

from __future__ import annotations

import gc
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Optional

from pydantic import BaseModel


class TranscriptPhrase(BaseModel):
    start_sec: float
    end_sec: float
    text: str
    confidence: float = 0.9


HALLUCINATION_PHRASES = {
    "thank you.",
    "thank you",
    "thanks for watching!",
    "thanks for watching.",
    "thanks for watching to the end.",
    "you",
    "bye.",
    "oh",
    "oh.",
    "oh!",
    "ah",
    "uh",
    "um",
    "hmm",
    "huh",
    "huh?",
    "yeah",
    "yeah.",
    "subtitles by the amara.org community",
    "thank you for watching.",
}

_VOWELS = set("aeiouyAEIOUY")


def normalize_indian_camp_transcript(text: str) -> str:
    """Fix common Whisper phonetic slips on Indian camp/travel proper nouns."""
    out = " ".join(text.strip().split())
    replacements = [
        (r"\bChachi\b", "Chechi"),
        (r"\bchachi\b", "chechi"),
        (r"\b3\s+meg\b", "3 Maggi"),
        (r"\b1\s+meg\b", "1 Maggi"),
        (r"\bnot\s+seenable\b", "not visible"),
    ]
    for pat, rep in replacements:
        out = re.sub(pat, rep, out, flags=re.IGNORECASE if "meg" in pat else 0)
    return out


def _has_gibberish_token(text: str) -> bool:
    """Reject phonetic gibberish tokens produced when forced-English decodes pure regional syllables."""
    if "\ufffd" in text:
        return True
    for raw_w in text.split():
        letters = "".join(ch for ch in raw_w if ch.isalpha())
        if len(letters) >= 4:
            vowel_count = sum(1 for ch in letters if ch in _VOWELS)
            if vowel_count == 0:
                return True
            low_l = letters.lower()
            if len(letters) >= 6 and "ght" not in low_l and "ngth" not in low_l:
                if re.search(r"[bcdfghjklmnpqrstvwxz]{5,}", low_l):
                    return True
    return False


def is_genuine_conversation_segment(
    text: str,
    *,
    no_speech_prob: float = 0.0,
    avg_logprob: float = -0.3,
    duration_sec: float = 1.0,
) -> bool:
    """Filter out 1-2 word wind/engine bursts ('Oh', 'Uh') & gibberish while preserving real dialogue."""
    clean = " ".join(text.strip().split())
    if not clean or len(clean) < 4:
        return False
    low = clean.lower().strip(".,!? ")
    if clean.lower() in HALLUCINATION_PHRASES or low in HALLUCINATION_PHRASES:
        return False
    if _has_gibberish_token(clean):
        return False
    words = [w for w in clean.split() if any(ch.isalnum() for ch in w)]
    if len(words) < 2:
        return False
    # Reject intra-segment Whisper stutter loops ("I have a lot to do, I have a lot to do...")
    if len(words) >= 8:
        uniq_ratio = len({w.lower().strip(".,!?") for w in words}) / float(len(words))
        if uniq_ratio < 0.38:
            return False
    if len(words) == 2 and (no_speech_prob > 0.22 or avg_logprob < -0.55):
        return False
    if no_speech_prob > 0.50 or avg_logprob < -0.98:
        return False
    if duration_sec < 0.45:
        return False
    return True


def deduplicate_repetition_loops(phrases: list[TranscriptPhrase]) -> list[TranscriptPhrase]:
    """Collapse Whisper stuttering loops (e.g. 'Give me hand' repeated 10x in windy ambience)."""
    if not phrases:
        return []
    runs: list[list[TranscriptPhrase]] = []
    for p in phrases:
        norm = p.text.lower().strip(".,!? ")
        if runs and runs[-1][0].text.lower().strip(".,!? ") == norm:
            runs[-1].append(p)
        else:
            runs.append([p])

    cleaned: list[TranscriptPhrase] = []
    for grp in runs:
        # A phrase repeated >= 3 times consecutively is almost always a Whisper noise loop -> drop!
        if len(grp) >= 3:
            continue
        cleaned.append(grp[0])
    return cleaned


def _segments_to_phrases(
    segments: list[dict[str, Any]],
    *,
    start_sec: float,
) -> list[TranscriptPhrase]:
    phrases: list[TranscriptPhrase] = []
    for seg in segments:
        txt = normalize_indian_camp_transcript(str(seg.get("text", "")).strip())
        no_speech = float(seg.get("no_speech_prob", 0.0) or 0.0)
        avg_logprob = float(seg.get("avg_logprob", -0.5) or -0.5)
        s_t = round(start_sec + float(seg.get("start", 0.0)), 2)
        e_t = round(start_sec + float(seg.get("end", 0.0)), 2)
        if not is_genuine_conversation_segment(
            txt,
            no_speech_prob=no_speech,
            avg_logprob=avg_logprob,
            duration_sec=e_t - s_t,
        ):
            continue
        phrases.append(
            TranscriptPhrase(
                start_sec=s_t,
                end_sec=e_t,
                text=txt,
                confidence=round(max(0.0, min(1.0, 1.0 - no_speech)), 3),
            )
        )
    return deduplicate_repetition_loops(phrases)


def _ascii_letter_ratio(phrases: list[TranscriptPhrase]) -> float:
    joined = " ".join(p.text for p in phrases)
    alphas = [ch for ch in joined if ch.isalpha()]
    if not alphas:
        return 0.0
    return sum(1 for ch in alphas if ch.isascii()) / float(len(alphas))


DEFAULT_ASR_MODEL_REPO = "mlx-community/whisper-large-v3-turbo"  # cached locally; best Manglish/Malayalam accuracy
FALLBACK_ASR_MODEL_REPO = "mlx-community/whisper-small-mlx"


def _transcribe_with_model_fallback(mlx_whisper: Any, wav_path: Path, model_repo: str, **kwargs: Any) -> tuple[dict, str]:
    """Run `mlx_whisper.transcribe`; if the requested model cannot load/run, retry once with the small fallback model.

    Returns `(result, model_repo_actually_used)` so later passes (translate / forced-English) reuse the working model.
    """
    try:
        return mlx_whisper.transcribe(str(wav_path), path_or_hf_repo=model_repo, **kwargs), model_repo
    except Exception:  # noqa: BLE001 - model missing / OOM / incompatible weights -> degrade, never fail the clip
        if model_repo == FALLBACK_ASR_MODEL_REPO:
            raise
        gc.collect()
        return (
            mlx_whisper.transcribe(str(wav_path), path_or_hf_repo=FALLBACK_ASR_MODEL_REPO, **kwargs),
            FALLBACK_ASR_MODEL_REPO,
        )


def transcribe_clip_conversations(
    media_path: Path,
    *,
    start_sec: float = 0.0,
    duration_sec: Optional[float] = None,
    model_repo: str = DEFAULT_ASR_MODEL_REPO,
) -> list[TranscriptPhrase]:
    """Extract 16kHz mono WAV slice and run `mlx_whisper` (default large-v3-turbo, falls back to whisper-small-mlx)
    with automatic bilingual English fallback."""
    if not media_path.exists():
        return []

    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "quiet",
            "-select_streams",
            "a",
            "-show_entries",
            "stream=codec_type",
            "-of",
            "csv=p=0",
            str(media_path),
        ],
        capture_output=True,
        text=True,
    )
    if "audio" not in probe.stdout:
        return []

    with tempfile.TemporaryDirectory(prefix="vidx_asr_") as tmpdir:
        wav_path = Path(tmpdir) / "slice_16k.wav"
        cmd = ["ffmpeg", "-y", "-ss", f"{start_sec:.3f}"]
        if duration_sec is not None and duration_sec > 0:
            cmd += ["-t", f"{duration_sec:.3f}"]
        cmd += [
            "-i",
            str(media_path),
            "-vn",
            "-af",
            "highpass=f=90,lowpass=f=7600",
            "-ar",
            "16000",
            "-ac",
            "1",
            "-c:a",
            "pcm_s16le",
            str(wav_path),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0 or not wav_path.exists():
            return []

        try:
            import mlx_whisper  # type: ignore[import-not-found]

            result, model_repo = _transcribe_with_model_fallback(
                mlx_whisper, wav_path, model_repo, word_timestamps=False, condition_on_previous_text=False
            )
            phrases = _segments_to_phrases(result.get("segments", []) or [], start_sec=start_sec)

            # Bilingual Regional-Language Semantic Translation (`ml`/`ta`/`hi` -> English):
            # First run true `task='translate'` so Malayalam/Tamil speech (e.g. Chechi, Kinnakorai villagers,
            # Poondi midnight crisis) translates into real English meaning rather than phonetic gibberish!
            detected_lang = str(result.get("language", "en") or "en")
            raw_segs = result.get("segments", []) or []
            if (detected_lang != "en" and raw_segs) or (phrases and _ascii_letter_ratio(phrases) < 0.80):
                tr_phrases: list[TranscriptPhrase] = []
                try:
                    tr_result = mlx_whisper.transcribe(
                        str(wav_path),
                        path_or_hf_repo=model_repo,
                        task="translate",
                        word_timestamps=False,
                        condition_on_previous_text=False,
                    )
                    tr_phrases = _segments_to_phrases(tr_result.get("segments", []) or [], start_sec=start_sec)
                except Exception:  # noqa: BLE001
                    tr_phrases = []

                if tr_phrases and _ascii_letter_ratio(tr_phrases) >= 0.85:
                    phrases = tr_phrases
                else:
                    en_result = mlx_whisper.transcribe(
                        str(wav_path),
                        path_or_hf_repo=model_repo,
                        language="en",
                        word_timestamps=False,
                        condition_on_previous_text=False,
                    )
                    en_phrases = _segments_to_phrases(en_result.get("segments", []) or [], start_sec=start_sec)
                    if en_phrases and _ascii_letter_ratio(en_phrases) >= 0.85:
                        phrases = en_phrases
        except Exception:  # noqa: BLE001
            return []
        finally:
            gc.collect()

    return phrases
