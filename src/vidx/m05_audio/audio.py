"""Module 05 (v2): Voice-Priority / Auto-Voiceover + Beat-Synced Music + 4-Guard Sidechain Ducking.

Audio Hierarchy:
1. If original speech is present on a clip (`clip.has_original_speech == True` or `audio_mode == "dialogue"`):
   - PRESERVE 100% of original recorded voice (never replace with AI voiceover!).
   - Clean with highpass=80Hz and route onto the Voice Spine (`vox_track`).
2. If NO original speech is present (`has_original_speech == False`):
   - Keep natural road/ambient sound subtly underneath (`-15 dB`).
   - If `plan.enable_auto_vo_when_silent` and `clip.voiceover_text` is set, synthesize clean
     local voiceover (`say` TTS, pluggable for Kokoro/ElevenLabs) onto the Voice Spine (`vox_track`).
3. Background Music Ducking:
   - Mix background music bed with all 4 mandatory FFmpeg `sidechaincompress` safety guards:
     (a) `[vox]asplit=2[sc][vox_clean]`
     (b) `aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo` on both branches
     (c) Strict input order `[music][sc]sidechaincompress`
     (d) Calibrated threshold + smooth `900ms` release so music ducks ~12-14 dB under voice/VO
         and swells cleanly back up during silent visual beats!
4. Final Two-Pass Linear EBU R128 `loudnorm` (`-14.0 LUFS`, `-1.5 dBTP`, `48kHz`).

v0.8.3 additions:
- Continuous sample-accurate 48 kHz ambience bed with 0.32s equal-power crossfades across every cut (no pumping), and a
  decorrelated -34 dB room-air bridge under live dialogue (no self-copy comb filtering).
- Wind-aware dialogue chain (`afftdn`), `breath_silence_cut` / hero-swell VO lead-ins, J-cut pre-lap on the voice spine.
- Static-gain music leveling (preserves `swell:*` dynamics), continuous `X` <-> `swell:X` playback, `acrossover`
  (Linkwitz-Riley 4th order) vocal-pocket ducking with gated sidechain keys and a ducked ambience bus.
- Whisper word-timestamp caption alignment; the audio pass never rewrites `04_plan/*.json`.
"""

from __future__ import annotations

import hashlib
import difflib
import json
import os
import re
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Optional

import numpy as np
from scipy.fft import irfft, next_fast_len, rfft, rfftfreq
from scipy.io import wavfile as _wavfile

from vidx.core.cost_ledger import log_cost
from vidx.core.schemas import AudioReport, CaptionCue, EditPlan
from vidx.m05_audio.music_gen import ensure_default_music_track
from vidx.m05_audio.storyteller_tts import (
    release_storyteller_tts_cache,
    strip_vocalization_tags_for_captions,
    synthesize_storyteller_narration,
)

DEFAULT_MUSIC_PATH = Path(__file__).resolve().parents[3] / "assets" / "music_library" / "cinematic_ride_108bpm.wav"


def _probe_has_audio(video_path: str) -> bool:
    cmd = [
        "ffprobe",
        "-v",
        "quiet",
        "-select_streams",
        "a",
        "-show_entries",
        "stream=codec_type",
        "-of",
        "csv=p=0",
        video_path,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    return "audio" in res.stdout


def _probe_duration(media_path: Path) -> float:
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


def _pick_accent_word(words: list[str]) -> Optional[str]:
    """Choose a high-impact semantic content/place/emotion word (never filler adverbs or hyphenated numbers)."""
    stop = {
        "the", "and", "for", "with", "into", "from", "that", "this", "when", "then",
        "under", "over", "before", "after", "while", "where", "our", "your", "their",
        "was", "were", "are", "is", "as", "to", "of", "in", "on", "at", "by", "we", "it",
        "honestly", "seriously", "looking", "suddenly", "everything", "wherever", "anywhere",
        "single", "pretty", "really", "finally", "fifty-seven", "hundred", "little", "around",
        "behind", "outside", "inside", "started", "didn't", "could", "would", "simply", "cannot",
    }
    hero_keywords = {
        "bengaluru", "bandipur", "wayanad", "kalpetta", "kerala", "ooty", "nilgiris",
        "kinnakorai", "kodaikanal", "poondi", "elephants", "elephant", "tiger", "stars", "sunrise",
        "maggi", "chechi", "chechi's", "parotta", "campfire", "tent", "cliff", "lifeline",
        "rupees", "relief", "heaven", "lighter", "happier", "mist", "clouds", "pines",
        "terraces", "valley", "puppy", "mountains", "odyssey",
    }
    for w in words:
        if w.lower().strip(".,!?—-:\"'") in hero_keywords:
            return w
    candidates = [w for w in words if w.lower().strip(".,!?—-:\"'") not in stop and len(w.strip(".,!?—-:\"'")) >= 4]
    pool = candidates if candidates else [w for w in words if len(w.strip(".,!?—-:\"'")) >= 3]
    if not pool:
        return None
    return max(pool, key=lambda x: len(x.strip(".,!?—-:\"'")))


def build_kinetic_karaoke_cues(
    text: str,
    *,
    seg_id: str,
    window_start_sec: float,
    spoken_dur_sec: float,
    speaker: str = "storyteller",
    max_words_per_cue: int = 5,
    word_times: Optional[list[dict]] = None,
    word_times_offset_sec: float = 0.0,
    min_align_coverage: float = 0.6,
) -> list[CaptionCue]:
    """Split a spoken sentence into short 3-5 word timed kinetic cues tightly synced to speech cadence.

    Cues are first timed by character weight. When `word_times` (Whisper-style `{"word","start","end"}` dicts, seconds
    relative to the audio they were measured on) are supplied, cues are re-timed to the matched word timestamps
    (shifted by `word_times_offset_sec`), falling back to the character-weighted timing if < `min_align_coverage` of
    the words could be matched."""
    clean = strip_vocalization_tags_for_captions(text)
    words = [w for w in clean.split() if w]
    if not words or spoken_dur_sec <= 0.25:
        return []

    chunks: list[list[str]] = []
    idx = 0
    while idx < len(words):
        rem = len(words) - idx
        if rem <= max_words_per_cue:
            chunks.append(words[idx:])
            break
        if rem == max_words_per_cue + 1:
            # Avoid leaving a lonely 1-word orphan tail (e.g. 5 words -> 3 + 2)
            half = max(2, rem // 2)
            chunks.append(words[idx : idx + half])
            idx += half
        else:
            take = max_words_per_cue
            # Respect natural clause punctuation inside 2..max_words_per_cue
            for j in range(2, max_words_per_cue + 1):
                if words[idx + j - 1].endswith((",", ".", "!", "?", "—", ";", ":")):
                    take = j
                    break
            chunks.append(words[idx : idx + take])
            idx += take

    weights = [max(2, sum(len(w) for w in ch)) for ch in chunks]
    total_w = float(sum(weights))
    cues: list[CaptionCue] = []
    t_cur = window_start_sec
    for c_i, (ch, wt) in enumerate(zip(chunks, weights)):
        dur = max(0.32, spoken_dur_sec * (wt / total_w))
        end_t = min(window_start_sec + spoken_dur_sec + 0.08, t_cur + dur)
        if end_t - t_cur >= 0.22:
            cues.append(
                CaptionCue(
                    cue_id=f"cue_{seg_id}_k{c_i}",
                    start_sec=round(t_cur, 3),
                    end_sec=round(max(t_cur + 0.25, end_t - 0.03), 3),
                    text=" ".join(ch),
                    highlight_word=_pick_accent_word(ch),
                    speaker=speaker,  # type: ignore[arg-type]
                    style="kinetic_karaoke",
                )
            )
        t_cur = end_t
    if word_times and cues:
        aligned, cov = _retime_cues_from_words(cues, word_times, time_offset_sec=word_times_offset_sec)
        if cov >= min_align_coverage:
            return aligned
    return cues


# ---------------------------------------------------------------------------------------------------------------------
# Whisper word-timestamp caption alignment
# ---------------------------------------------------------------------------------------------------------------------

WHISPER_ALIGN_REPO = "mlx-community/whisper-small-mlx"


def _whisper_align_enabled() -> bool:
    return not os.environ.get("PYTEST_CURRENT_TEST") and os.environ.get("VIDX_DISABLE_WHISPER_ALIGN") != "1"


def _norm_tok(word: str) -> str:
    return re.sub(r"[^a-z0-9']+", "", word.lower().replace("\u2019", "'"))


def _retime_cues_from_words(
    cues: list[CaptionCue],
    words: list[dict],
    *,
    time_offset_sec: float = 0.0,
) -> tuple[list[CaptionCue], float]:
    """Pure helper: map cue words onto Whisper word timestamps. Returns (retimed cues, matched-word coverage 0..1).

    Unmatched words are interpolated between their matched neighbours so a cue is only as good as its anchors; the
    caller decides (via coverage) whether to trust the result."""
    cue_toks: list[tuple[int, str]] = []
    for ci, cue in enumerate(cues):
        for w in cue.text.split():
            t = _norm_tok(w)
            if t:
                cue_toks.append((ci, t))
    w_toks: list[tuple[str, float, float]] = []
    for w in words:
        t = _norm_tok(str(w.get("word", "")))
        try:
            st, en = float(w["start"]), float(w["end"])
        except (KeyError, TypeError, ValueError):
            continue
        if t:
            w_toks.append((t, st, max(en, st)))
    if not cue_toks or not w_toks:
        return list(cues), 0.0

    sm = difflib.SequenceMatcher(None, [t for _, t in cue_toks], [t for t, _, _ in w_toks], autojunk=False)
    K = len(cue_toks)
    t_start: list[Optional[float]] = [None] * K
    t_end: list[Optional[float]] = [None] * K
    matched = 0
    for blk in sm.get_matching_blocks():
        for d in range(blk.size):
            t_start[blk.a + d] = w_toks[blk.b + d][1]
            t_end[blk.a + d] = w_toks[blk.b + d][2]
            matched += 1
    coverage = matched / float(K)
    if matched == 0:
        return list(cues), 0.0

    anchors = [k for k in range(K) if t_start[k] is not None]
    avg_w = 0.28
    for k in range(K):
        if t_start[k] is not None:
            continue
        prev = max((a for a in anchors if a < k), default=None)
        nxt = min((a for a in anchors if a > k), default=None)
        if prev is not None and nxt is not None:
            ts, te = float(t_end[prev]), float(t_start[nxt])  # type: ignore[arg-type]
            gap = max(0.0, te - ts)
            cnt = nxt - prev - 1
            j = k - prev - 1
            t_start[k] = ts + gap * j / cnt
            t_end[k] = ts + gap * (j + 1) / cnt
        elif prev is not None:
            t_start[k] = float(t_end[prev]) + avg_w * (k - prev - 1)  # type: ignore[arg-type]
            t_end[k] = t_start[k] + avg_w  # type: ignore[operator]
        else:
            t_end[k] = float(t_start[nxt]) - avg_w * (nxt - k - 1)  # type: ignore[arg-type,index]
            t_start[k] = t_end[k] - avg_w  # type: ignore[operator]

    per_cue: dict[int, list[int]] = {}
    for k, (ci, _) in enumerate(cue_toks):
        per_cue.setdefault(ci, []).append(k)

    out: list[CaptionCue] = list(cues)
    spans: dict[int, tuple[float, float]] = {}
    for ci, ks in per_cue.items():
        st = float(t_start[ks[0]])  # type: ignore[arg-type]
        en = float(t_end[ks[-1]])  # type: ignore[arg-type]
        spans[ci] = (st + time_offset_sec, max(st + 0.25, en + 0.05) + time_offset_sec)
    order = sorted(spans)
    for pos, ci in enumerate(order):
        st, en = spans[ci]
        st = max(0.0, st)
        if pos + 1 < len(order):
            nxt_st = spans[order[pos + 1]][0]
            if nxt_st - 0.01 >= st + 0.2:
                en = min(en, nxt_st - 0.01)
        out[ci] = cues[ci].model_copy(update={"start_sec": round(st, 3), "end_sec": round(max(st + 0.2, en), 3)})
    return out, coverage


def _align_cache_key(wav_path: Path, text: str) -> str:
    p = Path(wav_path)
    try:
        mtime = p.stat().st_mtime_ns
    except OSError:
        mtime = 0
    return hashlib.sha1(f"{p.resolve()}|{mtime}|{text}".encode("utf-8")).hexdigest()


def _whisper_word_times(wav_path: Path, *, audio_dir: Path, text: str = "") -> list[dict]:
    """Local mlx-whisper word timestamps for one WAV (cached under `audio_dir/_align_cache`). [] on any failure."""
    cache_dir = audio_dir / "_align_cache"
    cache_p = cache_dir / f"{_align_cache_key(wav_path, text)}.json"
    if cache_p.exists():
        try:
            return list(json.loads(cache_p.read_text(encoding="utf-8")))
        except Exception:  # noqa: BLE001
            pass
    try:
        import mlx_whisper  # type: ignore[import-not-found]

        res = mlx_whisper.transcribe(
            str(wav_path),
            path_or_hf_repo=WHISPER_ALIGN_REPO,
            language="en",
            word_timestamps=True,
        )
    except Exception:  # noqa: BLE001
        return []
    words: list[dict] = []
    for seg in res.get("segments", []) or []:
        for w in seg.get("words", []) or []:
            try:
                words.append({"word": str(w.get("word", "")).strip(), "start": float(w["start"]), "end": float(w["end"])})
            except (KeyError, TypeError, ValueError):
                continue
    if words:
        try:
            cache_dir.mkdir(parents=True, exist_ok=True)
            cache_p.write_text(json.dumps(words), encoding="utf-8")
        except OSError:
            pass
    return words


def align_cues_with_whisper_words(
    cues: list[CaptionCue],
    wav_path: Path,
    *,
    audio_dir: Path,
    time_offset_sec: float = 0.0,
    text: Optional[str] = None,
    min_coverage: float = 0.6,
    words: Optional[list[dict]] = None,
) -> list[CaptionCue]:
    """Re-time grouped caption cues to Whisper word start/end timestamps measured on `wav_path`.

    `time_offset_sec` is the timeline position of the WAV's sample 0. Returns the original cues untouched when Whisper
    alignment is disabled (pytest / `VIDX_DISABLE_WHISPER_ALIGN=1`), Whisper fails, or word coverage < `min_coverage`.
    Pass `words` to inject pre-computed timestamps (bypasses the disable gate; used by tests)."""
    if not cues:
        return cues
    if words is None:
        if not _whisper_align_enabled():
            return cues
        words = _whisper_word_times(
            wav_path, audio_dir=audio_dir, text=text if text is not None else " ".join(c.text for c in cues)
        )
    if not words:
        return cues
    aligned, coverage = _retime_cues_from_words(cues, words, time_offset_sec=time_offset_sec)
    return aligned if coverage >= min_coverage else cues


def measure_loudness(audio_path: Path, target_lufs: float = -14.0) -> dict[str, float]:
    """Pass 1 of EBU R128 loudnorm: measure integrated LUFS, true peak, LRA, and threshold."""
    cmd = [
        "ffmpeg",
        "-i",
        str(audio_path),
        "-af",
        f"loudnorm=I={target_lufs}:TP=-3.0:LRA=11:print_format=json",
        "-f",
        "null",
        "-",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    m = re.search(r"\{[^{}]*\"input_i\"[^{}]*\}", res.stderr, re.DOTALL)
    if not m:
        return {"input_i": -70.0, "input_tp": -70.0, "input_lra": 0.0, "input_thresh": -70.0, "target_offset": 0.0}
    data = json.loads(m.group(0))
    return {
        "input_i": float(data.get("input_i", -70.0)),
        "input_tp": float(data.get("input_tp", -70.0)),
        "input_lra": float(data.get("input_lra", 0.0)),
        "input_thresh": float(data.get("input_thresh", -70.0)),
        "target_offset": float(data.get("target_offset", 0.0)),
    }


def _make_silence(out_wav: Path, dur: float) -> None:
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "anullsrc=r=48000:cl=stereo",
            "-t",
            f"{dur:.3f}",
            "-c:a",
            "pcm_s16le",
            str(out_wav),
        ],
        check=True,
        capture_output=True,
    )


SR = 48000
AMB_XFADE_SEC = 0.32
AMB_DIALOGUE_BRIDGE_DB = -34.0
AMB_FLOOR_DB = -46.0
_MUSIC_OFF = {"off", "none", "silence", "diegetic_only"}

DIALOGUE_FILTER_CHAIN = (
    "highpass=f=90,lowpass=f=7800,"
    "afftdn=nr=10:nf=-28:tn=1,"
    "acompressor=threshold=-21dB:ratio=2.4:attack=18:release=260:makeup=1.5,"
    "loudnorm=I=-16.0:TP=-2.0:LRA=9.5,"
    "aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo"
)


def _decode_pcm_f32(input_args: list[str], af: Optional[str] = None, *, check: bool = False) -> np.ndarray:
    """Decode media through ffmpeg to a float32 (n, 2) 48 kHz stereo array (empty array on failure unless `check`)."""
    cmd = ["ffmpeg", "-v", "error", "-nostdin", *input_args, "-vn"]
    if af:
        cmd += ["-af", af]
    cmd += ["-ar", str(SR), "-ac", "2", "-f", "f32le", "-"]
    res = subprocess.run(cmd, capture_output=True)
    if res.returncode != 0:
        if check:
            raise subprocess.CalledProcessError(res.returncode, cmd, res.stdout, res.stderr)
        return np.zeros((0, 2), dtype=np.float32)
    arr = np.frombuffer(res.stdout, dtype="<f4")
    arr = arr[: (arr.size // 2) * 2].reshape(-1, 2)
    return arr.astype(np.float32, copy=True)


def _sin_ramp(n: int) -> np.ndarray:
    return np.sin(np.linspace(0.0, np.pi / 2.0, n, dtype=np.float64)).astype(np.float32)


def _warm_air(n: int, level_dbfs: float, seed: int, lo_hz: float = 110.0, hi_hz: float = 3000.0) -> np.ndarray:
    """Decorrelated stereo pink-ish mountain/room air, band-limited and normalised to `level_dbfs` RMS."""
    out = np.zeros((max(0, n), 2), dtype=np.float32)
    if n <= 0:
        return out
    rng = np.random.default_rng(seed)
    n_fft = next_fast_len(n)
    f = rfftfreq(n_fft, 1.0 / SR)
    mask = (1.0 / np.sqrt(np.maximum(f, 20.0))) / (1.0 + (lo_hz / np.maximum(f, 1e-3)) ** 4) / (1.0 + (f / hi_hz) ** 4)
    target = 10.0 ** (level_dbfs / 20.0)
    for ch in range(2):
        x = irfft(rfft(rng.standard_normal(n_fft)) * mask, n_fft)[:n]
        rms = float(np.sqrt(np.mean(x * x))) or 1.0
        out[:, ch] = (x * (target / rms)).astype(np.float32)
    return out


def _build_continuous_ambience_bed(
    clips: list,
    clip_starts: list[float],
    clip_durs: list[float],
    kinds: list[str],
    vols_db: list[float],
    total_dur: float,
) -> np.ndarray:
    """Sample-accurate continuous 48 kHz stereo ambience bed (float32, length round(total_dur*48000)).

    Every clip boundary is bridged by an equal-power (sin/cos) 0.32s crossfade: each side's source extraction is
    extended by 0.16s past the cut when the source file has it. `kinds[i]`:
      - "source": band-limited native ambience (`vols_db[i]` dB) over a -46 dBFS warm-air floor
      - "dialogue_bridge": decorrelated -34 dB room/mountain-air bed (NEVER a copy of the live dialogue -> no comb filter)
      - "floor": -46 dBFS low-passed warm mountain air (no audio / muted)"""
    n_clips = len(clips)
    n_total = max(480, int(round(total_dur * SR)))
    bed = np.zeros((n_total, 2), dtype=np.float32)
    if n_clips == 0:
        return bed
    bs = [min(n_total, int(round(s * SR))) for s in clip_starts] + [n_total]
    hs = [0] * (n_clips + 1)
    for b in range(1, n_clips):
        hs[b] = int(round(min(AMB_XFADE_SEC / 2.0, clip_durs[b - 1] / 2.0, clip_durs[b] / 2.0) * SR))

    for i, clip in enumerate(clips):
        a = max(0, bs[i] - hs[i])
        b = min(n_total, bs[i + 1] + hs[i + 1])
        n = b - a
        if n <= 0:
            continue
        kind = kinds[i]
        if kind == "dialogue_bridge":
            sig = _warm_air(n, AMB_DIALOGUE_BRIDGE_DB, seed=1000 + i)
        else:
            sig = _warm_air(n, AMB_FLOOR_DB, seed=i)
            if kind == "source":
                h_in = hs[i] / SR
                want_start = float(clip.in_sec) - h_in
                missing_head = max(0.0, -want_start)
                off = int(round(missing_head * SR))
                ext = _decode_pcm_f32(
                    ["-ss", f"{max(0.0, want_start):.3f}", "-t", f"{max(0.05, (n - off) / SR):.3f}", "-i", clip.source_path],
                    f"highpass=f=150,lowpass=f=4400,volume={vols_db[i]:.2f}dB,"
                    "aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo",
                )
                m = min(ext.shape[0], max(0, n - off))
                if m > 0:
                    ext = ext[:m]
                    ramp = min(m // 2, int(0.03 * SR))
                    if ramp > 0 and off > 0:  # source began later than the region -> soften the seam
                        ext[:ramp] *= _sin_ramp(ramp)[:, None]
                    if ramp > 0 and off + m < n:  # source ended early -> soften the seam
                        ext[-ramp:] *= _sin_ramp(ramp)[::-1][:, None]
                    sig[off : off + m] += ext
        w = np.ones(n, dtype=np.float32)
        l_in = min(n, 2 * hs[i])
        if l_in > 0:
            w[:l_in] *= _sin_ramp(l_in)
        l_out = min(n, 2 * hs[i + 1])
        if l_out > 0:
            w[n - l_out :] *= _sin_ramp(l_out)[::-1]
        bed[a:b] += sig * w[:, None]

    fi = min(n_total // 4, int(0.25 * SR))
    fo = min(n_total // 4, int(0.5 * SR))
    if fi > 0:
        bed[:fi] *= _sin_ramp(fi)[:, None]
    if fo > 0:
        bed[-fo:] *= _sin_ramp(fo)[::-1][:, None]
    return bed



# ----------------------------------------------------------------------------------------------------------------------
# v0.9.1: featured on-location music + synthesized adventure-thriller bed
# ----------------------------------------------------------------------------------------------------------------------
NATIVE_MUSIC_CHAIN = (
    "highpass=f=45,lowpass=f=15000,aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo"
)  # no denoise / speech compressor: it is MUSIC, keep it musical
NATIVE_MUSIC_TARGET_LUFS = -20.5  # static gain; the vox spine then carries it at the same footing as the narration
NATIVE_JOIN_FADE_SEC = 0.04  # equal-power micro-fade where one native-music clip hands over to another


def _clip_timeline(plan: EditPlan) -> tuple[list[float], list[float]]:
    """`(clip_starts, clip_durs)` on the net timeline (xfade overlap removed) - identical to the maths in `run_audio_pipeline`."""
    n = len(plan.clips)
    starts: list[float] = []
    durs: list[float] = []
    cur = 0.0
    for i, c in enumerate(plan.clips):
        has_xf = i < n - 1 and c.transition_out.startswith("xfade_")
        spd = max(0.5, min(2.0, float(c.speed or 1.0)))
        d = max(0.2, (c.out_sec - c.in_sec) / spd - (c.transition_dur_sec if has_xf else 0.0))
        starts.append(cur)
        durs.append(d)
        cur += d
    return starts, durs


def native_music_windows(plan: EditPlan) -> list[tuple[float, float, float]]:
    """Timeline `(start, end, fade_sec)` windows during which the clip's own on-location music is the featured audio.

    Adjacent native-music clips are merged into one window (the score stays out for the whole run)."""
    starts, durs = _clip_timeline(plan)
    wins: list[list[float]] = []
    for i, c in enumerate(plan.clips):
        if not getattr(c, "native_music", False):
            continue
        f = float(getattr(c, "native_music_fade_sec", 1.2) or 1.2)
        t0, t1 = starts[i], starts[i] + durs[i]
        f = max(0.2, min(f, (t1 - t0) / 2.0))
        if wins and t0 - wins[-1][1] < 0.05:
            wins[-1][1] = t1
            wins[-1][2] = max(wins[-1][2], f)
        else:
            wins.append([t0, t1, f])
    return [(a, b, f) for a, b, f in wins]


def native_music_score_gain(n: int, windows: list[tuple[float, float, float]]) -> np.ndarray:
    """Per-sample linear gain for the score bed: equal-power fade OUT over `[t0-f/2, t0+f/2]`, silent while the native music
    plays, equal-power fade back IN over `[t1-f/2, t1+f/2]`. (Native audio meanwhile fades in over the same `f` and out over the
    last `f` seconds of the window, so the two are always crossfading rather than dipping.)"""
    g = np.ones(n, dtype=np.float64)
    t = np.arange(n, dtype=np.float64) / SR
    for t0, t1, f in windows:
        h = f / 2.0
        down = np.cos(np.clip((t - (t0 - h)) / max(f, 1e-3), 0.0, 1.0) * np.pi / 2.0)
        up = np.sin(np.clip((t - (t1 - h)) / max(f, 1e-3), 0.0, 1.0) * np.pi / 2.0)
        env = np.where(t < (t0 + t1) / 2.0, down, up)
        g = np.minimum(g, env)
    return g.astype(np.float32)


def synth_heartbeat_swell(dur_sec: float, *, seed: int = 0, peak_dbfs: float = -19.0) -> np.ndarray:
    """Adventure-thriller bed for "whoa, what if a tiger / elephant is right there?!" beats: a lub-dub heartbeat that quickens
    from ~70 to ~112 BPM, a low sub-bass tension swell and a faint high shimmer riser, all crescendoing across the clip and
    released in the last 0.3 s. Deterministic (`seed`), stereo float32, heartbeat peaks at `peak_dbfs`."""
    n = max(1, int(round(dur_sec * SR)))
    out = np.zeros((n, 2), dtype=np.float64)
    if dur_sec < 0.6:
        return out.astype(np.float32)
    t = np.arange(n, dtype=np.float64) / SR
    swell = np.clip(t / max(dur_sec - 0.3, 0.1), 0.0, 1.0) ** 1.6  # 0 -> 1 crescendo
    gate = np.clip(t / 0.35, 0.0, 1.0) * np.clip((dur_sec - t) / 0.30, 0.0, 1.0)  # soft in, soft release

    def thump(t0: float, amp: float) -> None:
        a = int(t0 * SR)
        m = int(0.32 * SR)
        if a >= n:
            return
        m = min(m, n - a)
        tt = np.arange(m, dtype=np.float64) / SR
        freq = 42.0 + 30.0 * np.exp(-tt / 0.035)  # pitch drop 72 -> 42 Hz = the "thud"
        phase = 2.0 * np.pi * np.cumsum(freq) / SR
        env = (1.0 - np.exp(-tt / 0.004)) * np.exp(-tt / 0.085)
        body = np.sin(phase) * env
        click = np.random.default_rng(int(t0 * 1000) + seed).standard_normal(m) * np.exp(-tt / 0.006) * 0.10  # soft chest "tick"
        sig = (body + click) * amp
        out[a : a + m, 0] += sig
        out[a : a + m, 1] += sig

    tb = 0.25
    while tb < dur_sec - 0.15:
        frac = min(1.0, tb / max(dur_sec, 0.1))
        bpm = 70.0 + 42.0 * frac
        period = 60.0 / bpm
        amp = (0.30 + 0.70 * frac) * float(gate[min(n - 1, int(tb * SR))])
        thump(tb, amp)  # "lub"
        thump(tb + 0.17 + 0.03 * (1.0 - frac), amp * 0.72)  # "dub"
        tb += period
    hb_peak = float(np.max(np.abs(out))) or 1.0
    out *= (10.0 ** (peak_dbfs / 20.0)) / hb_peak

    rng = np.random.default_rng(7919 + seed)
    # sub-bass tension swell: two slightly detuned low sines (slow beating) + band-limited rumble, rising with the crescendo
    sub = (np.sin(2 * np.pi * 55.0 * t) + np.sin(2 * np.pi * 57.3 * t)) * 0.5
    n_fft = next_fast_len(n)
    f = rfftfreq(n_fft, 1.0 / SR)
    rumble_mask = 1.0 / (1.0 + (f / 90.0) ** 4) / (1.0 + (35.0 / np.maximum(f, 1e-3)) ** 4)
    rumble = irfft(rfft(rng.standard_normal(n_fft)) * rumble_mask, n_fft)[:n]
    rumble /= float(np.max(np.abs(rumble))) or 1.0
    low = (0.7 * sub + 0.3 * rumble) * swell * gate * (10.0 ** ((peak_dbfs - 7.0) / 20.0))
    # faint high shimmer riser (4-7 kHz noise) for "something is out there" tension
    sh_mask = (1.0 / (1.0 + (3500.0 / np.maximum(f, 1e-3)) ** 4)) / (1.0 + (f / 7500.0) ** 4)
    shimmer = irfft(rfft(rng.standard_normal(n_fft)) * sh_mask, n_fft)[:n]
    shimmer /= float(np.max(np.abs(shimmer))) or 1.0
    high = shimmer * (swell ** 2.2) * gate * (10.0 ** ((peak_dbfs - 21.0) / 20.0))
    out[:, 0] += low + high
    out[:, 1] += low + 0.9 * np.roll(high, 37)  # tiny stereo decorrelation on the shimmer
    return out.astype(np.float32)


def _plan_music_runs(movements: list[tuple[str, float]]) -> list[dict]:
    """Group movements into continuous playback runs. `X` and `swell:X` neighbours become ONE run of track X (the track
    keeps playing from its cursor; swell portions get a gentle gain envelope) instead of restarting X and crossfading
    the track against itself."""
    runs: list[dict] = []
    for cue, dur in movements:
        if cue in _MUSIC_OFF:
            runs.append({"off": True, "tid": None, "dur": dur, "swells": [], "starts_swell": False})
            continue
        swell = cue.startswith("swell:")
        tid = cue.split(":", 1)[1] if swell else cue
        if runs and not runs[-1]["off"] and runs[-1]["tid"] == tid:
            r = runs[-1]
            a = r["dur"]
            r["dur"] += dur
            if swell:
                r["swells"].append((a, a + dur))
            continue
        runs.append({"off": False, "tid": tid, "dur": dur, "swells": [(0.0, dur)] if swell else [], "starts_swell": swell})
    return runs


def _swell_gain(n: int, swells: list[tuple[float, float]], run_dur: float, offset_sec: float, peak_db: float = 2.0, ramp_sec: float = 1.5) -> np.ndarray:
    """Per-sample linear gain: smooth +`peak_db` bump over each swell window (ramps only on interior edges)."""
    env_db = np.zeros(n, dtype=np.float64)
    t = np.arange(n, dtype=np.float64) / SR - offset_sec
    for a, b in swells:
        r = max(0.05, min(ramp_sec, (b - a) / 2.0))
        up = np.ones(n) if a <= 0.01 else np.clip((t - a) / r, 0.0, 1.0)
        dn = np.ones(n) if b >= run_dur - 0.01 else np.clip((b - t) / r, 0.0, 1.0)
        up, dn = up * up * (3 - 2 * up), dn * dn * (3 - 2 * dn)
        inside = ((t >= a) & (t <= b)).astype(np.float64)
        env_db = np.maximum(env_db, peak_db * up * dn * inside)
    return (10.0 ** (env_db / 20.0)).astype(np.float32)


def _static_music_gain_db(raw_wav: Path, samples: np.ndarray, target_lufs: float = -18.5) -> float:
    """Static linear gain (clamped [-14, +10] dB) that brings the excerpt's average level to `target_lufs`."""
    try:
        cur = measure_loudness(raw_wav, target_lufs=target_lufs)["input_i"]
    except Exception:  # noqa: BLE001
        cur = -70.0
    if cur <= -60.0:  # too short/quiet for BS.1770 gating -> RMS fallback
        rms = float(np.sqrt(np.mean(samples.astype(np.float64) ** 2))) if samples.size else 0.0
        if rms < 1e-5:
            return 0.0
        cur = 20.0 * np.log10(rms) - 0.7
    return float(max(-14.0, min(10.0, target_lufs - cur)))


def _build_dynamic_vault_music_bed(plan: EditPlan, total_dur: float, tmp: Path) -> Optional[Path]:
    """Assemble a multi-movement studio soundtrack with per-movement STATIC-gain leveling (to -18.5 LUFS, preserving each
    movement's internal `swell:*` dynamics), slow sinusoidal fades and overlapping equal-power crossfades between
    movements so background music NEVER jumps or cuts abruptly. `X`/`swell:X` neighbours play as one continuous run."""
    if not any(getattr(c, "music_cue", None) for c in plan.clips):
        return None

    vault_dir = Path("assets/music_vault")
    cat_p = vault_dir / "music_catalog.json"
    catalog: dict[str, dict] = {}
    if cat_p.exists():
        try:
            for tr in json.loads(cat_p.read_text(encoding="utf-8")).get("tracks", []):
                catalog[tr["track_id"]] = tr
        except Exception:  # noqa: BLE001
            catalog = {}

    movements: list[tuple[str, float]] = []
    cur_cue = "infraction_never_alone_indie_folk"
    cur_dur = 0.0
    for i, clip in enumerate(plan.clips):
        cue = getattr(clip, "music_cue", None)
        if cue:
            if cur_dur > 0.05 and cue != cur_cue:
                movements.append((cur_cue, cur_dur))
                cur_dur = 0.0
            cur_cue = cue
        has_xfade = i < len(plan.clips) - 1 and clip.transition_out.startswith("xfade_")
        spd = max(0.5, min(2.0, float(clip.speed or 1.0)))
        played = (clip.out_sec - clip.in_sec) / spd
        dur = max(0.2, played - (clip.transition_dur_sec if has_xfade else 0.0))
        cur_dur += dur
    if cur_dur > 0.05:
        movements.append((cur_cue, cur_dur))

    runs = _plan_music_runs(movements)

    # Sample-accurate continuous timeline buffer at 48kHz stereo with overlapping 2.6s equal-power crossfades.
    sr_m = SR
    n_total = max(480, int(round(total_dur * sr_m)))
    bed = np.zeros((n_total, 2), dtype=np.float32)

    t_cursor = 0.0
    for idx, run in enumerate(runs):
        m_dur = float(run["dur"])
        if run["off"]:
            t_cursor += m_dur
            continue

        tid = run["tid"]
        tr_meta = catalog.get(tid, {})
        wav_p = Path(tr_meta.get("wav_path", str(vault_dir / f"{tid}.wav")))
        if not wav_p.exists() and plan.music_track_path and Path(plan.music_track_path).exists():
            wav_p = Path(plan.music_track_path)
        if not wav_p.exists():
            t_cursor += m_dur
            continue

        prev_is_music = idx > 0 and not runs[idx - 1]["off"]
        next_is_music = idx + 1 < len(runs) and not runs[idx + 1]["off"]

        pre_ov = 1.30 if (prev_is_music and t_cursor >= 1.35) else 0.0
        post_ov = 1.30 if (next_is_music and (t_cursor + m_dur + 1.35) <= total_dur) else 0.0
        seg_start_t = max(0.0, t_cursor - pre_ov)
        seg_end_t = min(total_dur, t_cursor + m_dur + post_ov)
        render_dur = max(0.4, seg_end_t - seg_start_t)

        tr_dur = float(tr_meta.get("duration_sec", 140.0) or 140.0)
        if run["starts_swell"]:
            s0, s1 = run["swells"][0]
            entry = max(0.0, float(tr_meta.get("peak_swell_sec", 60.0)) - min(9.0, (s1 - s0) * 0.28 + pre_ov))
        else:
            entry = float(tr_meta.get("best_entry_sec", 4.0) or 4.0)
        if entry + 8.0 >= tr_dur:
            entry = 0.0

        fi = 2.60 if prev_is_music else min(2.40, render_dur * 0.36)
        fo = 2.60 if next_is_music else min(2.50, render_dur * 0.38)

        raw_p = tmp / f"mus_raw_{idx:03d}.wav"
        subprocess.run(
            [
                "ffmpeg", "-y", "-stream_loop", "-1",
                "-ss", f"{entry:.3f}", "-t", f"{render_dur:.3f}",
                "-i", str(wav_p),
                "-af", "aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo",
                "-ar", "48000", "-ac", "2", "-c:a", "pcm_f32le", str(raw_p),
            ],
            check=True,
            capture_output=True,
        )
        arr = _decode_pcm_f32(["-i", str(raw_p)])
        if arr.shape[0] == 0:
            t_cursor += m_dur
            continue

        # Static linear gain to -18.5 LUFS: preserves the movement's internal dynamics (no loudnorm flattening).
        gain_db = _static_music_gain_db(raw_p, arr, -18.5)
        arr = arr * np.float32(10.0 ** (gain_db / 20.0))
        if run["swells"]:
            arr = arr * _swell_gain(arr.shape[0], run["swells"], m_dur, pre_ov)[:, None]
        n_a = arr.shape[0]
        fi_n = min(n_a // 2, int(round(fi * sr_m)))
        fo_n = min(n_a // 2, int(round(fo * sr_m)))
        if fi_n > 0:
            ramp = _sin_ramp(fi_n)
            arr[:fi_n] *= (ramp if prev_is_music else ramp * ramp)[:, None]
        if fo_n > 0:
            ramp = _sin_ramp(fo_n)[::-1]
            arr[-fo_n:] *= (ramp if next_is_music else ramp * ramp)[:, None]

        s_i = min(n_total, max(0, int(round(seg_start_t * sr_m))))
        e_i = min(n_total, s_i + arr.shape[0])
        if e_i > s_i:
            bed[s_i:e_i] += arr[: e_i - s_i]

        t_cursor += m_dur

    nm_wins = native_music_windows(plan)
    if nm_wins:  # the score fades out into the clip's own on-location music, then crossfades back in as the scene leaves
        bed *= native_music_score_gain(bed.shape[0], nm_wins)[:, None]

    dyn_wav = tmp / "dynamic_vault_music.wav"
    _wavfile.write(str(dyn_wav), sr_m, np.clip(bed, -1.0, 1.0).astype(np.float32))
    return dyn_wav if dyn_wav.exists() else None


def _build_ducking_filter_complex(fade_out_start: float) -> str:
    """Voice-present final mix graph. Inputs: 0=vox spine, 1=music, 2=ambience bed.

    - `acrossover` (Linkwitz-Riley 4th order) splits music into low / vocal-pocket / air without phase smear.
    - Sidechain keys are gated (`agate`) so wind/room noise on the voice bus never holds the music down.
    - The ambience bus is also gently ducked (~3-4 dB) under voice."""
    return (
        "[0:a]aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo,volume=1.32,"
        "asplit=4[sc_mid_raw][sc_body_raw][sc_amb_raw][vox_clean];"
        "[sc_mid_raw]agate=threshold=0.015:range=0.01[sc_mid];"
        "[sc_body_raw]agate=threshold=0.015:range=0.01[sc_body];"
        "[sc_amb_raw]agate=threshold=0.015:range=0.01[sc_amb];"
        f"[1:a]aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo,volume=0.58,"
        f"afade=t=in:st=0:d=0.6,afade=t=out:st={fade_out_start:.3f}:d=1.8,"
        "acrossover=split='240 4500':order=4th[m_low][m_mid][m_air];"
        "[m_low][m_air]amix=inputs=2:duration=first:dropout_transition=0:normalize=0[body_raw];"
        "[m_mid][sc_mid]sidechaincompress=threshold=0.018:ratio=9:attack=22:release=820[mid_ducked];"
        "[body_raw][sc_body]sidechaincompress=threshold=0.025:ratio=2.8:attack=30:release=860[body_grooving];"
        "[2:a]aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo[amb_raw];"
        "[amb_raw][sc_amb]sidechaincompress=threshold=0.025:ratio=2.2:attack=25:release=650[amb];"
        "[vox_clean][mid_ducked][body_grooving][amb]amix=inputs=4:duration=first:dropout_transition=0:normalize=0[outa]"
    )


def _fade_edges(x: np.ndarray, fade_in_n: int, fade_out_n: int) -> np.ndarray:
    n = x.shape[0]
    fade_in_n = min(max(0, fade_in_n), n)
    fade_out_n = min(max(0, fade_out_n), n)
    if fade_in_n > 0:
        x[:fade_in_n] *= _sin_ramp(fade_in_n)[:, None]
    if fade_out_n > 0:
        x[n - fade_out_n :] *= _sin_ramp(fade_out_n)[::-1][:, None]
    return x


def _fit_len(x: np.ndarray, n: int) -> np.ndarray:
    if x.shape[0] >= n:
        return x[:n].copy()
    return np.concatenate([x, np.zeros((n - x.shape[0], 2), dtype=np.float32)], axis=0)


def _write_f32_wav(path: Path, x: np.ndarray) -> None:
    _wavfile.write(str(path), SR, np.ascontiguousarray(x, dtype=np.float32))


def run_audio_pipeline(plan: EditPlan, project_dir: Path) -> AudioReport:
    """Build mastered 48kHz stereo WAV with Voice-Priority / Auto-VO + Sidechain Music Ducking + 2-Pass -14 LUFS."""
    t0 = time.perf_counter()
    audio_dir = project_dir / "05_audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    master_wav = audio_dir / f"{plan.plan_id}_master.wav"

    dialogue_count = 0
    auto_vo_count = 0
    cinematic_count = 0
    native_music_count = 0
    tts_engine_used = "none"
    n_clips = len(plan.clips)

    with tempfile.TemporaryDirectory(prefix="vidx_audio_") as tmpdir:
        tmp = Path(tmpdir)
        re_synced_storyteller_cues: dict[str, list[CaptionCue]] = {}

        # Precompute exact net timeline duration & start cursor of every clip so multi-clip L-cut VO spans work sample-accurately!
        clip_durs: list[float] = []
        clip_starts: list[float] = []
        cur_t = 0.0
        for idx_c, c_item in enumerate(plan.clips):
            has_xf = idx_c < n_clips - 1 and c_item.transition_out.startswith("xfade_")
            spd_c = max(0.5, min(2.0, float(c_item.speed or 1.0)))
            pl_c = (c_item.out_sec - c_item.in_sec) / spd_c
            d_c = max(0.2, pl_c - (c_item.transition_dur_sec if has_xf else 0.0))
            clip_starts.append(cur_t)
            clip_durs.append(d_c)
            cur_t += d_c
        total_dur = cur_t

        n_total = max(480, int(round(total_dur * SR)))
        bs = [min(n_total, int(round(s * SR))) for s in clip_starts] + [n_total]
        vox_bed = np.zeros((n_total, 2), dtype=np.float32)  # Voice Spine (live dialogue + J-cut pre-lap + storyteller VO)
        amb_kinds: list[str] = []
        amb_vols: list[float] = []
        align_jobs: list[dict] = []
        do_align = _whisper_align_enabled()

        active_music_cue = "default"
        for i, clip in enumerate(plan.clips):
            if getattr(clip, "music_cue", None):
                active_music_cue = str(clip.music_cue)
            seg_start = clip_starts[i]
            dur = clip_durs[i]
            s_i, e_i = bs[i], bs[i + 1]
            main_n = e_i - s_i
            src_has_aud = _probe_has_audio(clip.source_path)

            # Branch 1: Original recorded speech/conversation exists -> preserve live voice (wind-aware denoise, -16 LUFS).
            if (clip.has_original_speech or clip.audio_mode == "dialogue") and src_has_aud:
                dialogue_count += 1
                # Live dialogue never feeds the ambience bus (a band-passed self-copy only creates comb filtering);
                # the bed bridges this window with a decorrelated -34 dB room/mountain-air tone instead.
                amb_kinds.append("dialogue_bridge")
                amb_vols.append(0.0)

                # Optional Cinema J-Cut Pre-Lap: upcoming dialogue fades in (-3.5 dB -> 0 dB) over the tail of clip i-1.
                req_pre = round(min(0.65, max(0.0, float(getattr(clip, "audio_pre_lap_sec", 0.0) or 0.0))), 3)
                pre = 0.0
                if req_pre >= 0.15 and i > 0:
                    pre = min(req_pre, float(clip.in_sec), seg_start, clip_durs[i - 1] - 0.35)
                    pre_n_probe = int(round(pre * SR))
                    if pre < 0.15:
                        pre = 0.0
                    elif pre_n_probe > 0 and float(np.max(np.abs(vox_bed[max(0, s_i - pre_n_probe) : s_i]), initial=0.0)) > 0.01:
                        pre = 0.0  # previous clip's voice still sounding -> never talk over it
                pre_n = min(int(round(pre * SR)), s_i) if pre > 0 else 0

                x = _decode_pcm_f32(
                    ["-ss", f"{max(0.0, clip.in_sec - pre):.3f}", "-t", f"{dur + pre:.3f}", "-i", clip.source_path],
                    DIALOGUE_FILTER_CHAIN,
                    check=True,
                )
                x = _fit_len(x, pre_n + main_n)
                main = x[pre_n:]
                fi_d = 0.012 if pre_n else min(0.22, dur * 0.15)
                fo_d = min(0.28, dur * 0.18)
                _fade_edges(main, int(round(fi_d * SR)), int(round(fo_d * SR)))
                if pre_n:
                    pre_seg = x[:pre_n]
                    pre_seg *= (10.0 ** (np.linspace(-3.5, 0.0, pre_n) / 20.0)).astype(np.float32)[:, None]
                    _fade_edges(pre_seg, min(pre_n, int(0.04 * SR)), 0)
                placed = np.concatenate([x[:pre_n], main], axis=0) if pre_n else main
                vox_bed[s_i - pre_n : s_i + main_n] += placed

                if do_align and any(
                    c.speaker == "conversation" and seg_start - 0.05 <= c.start_sec < seg_start + dur for c in plan.captions
                ):
                    dlg_wav = tmp / f"dlg_{i:02d}.wav"
                    _write_f32_wav(dlg_wav, main)
                    align_jobs.append({"kind": "dialogue", "wav": dlg_wav, "offset": seg_start, "lo": seg_start - 0.05, "hi": seg_start + dur})
            elif getattr(clip, "native_music", False) and src_has_aud:
                # Branch 1b (v0.9.1): the clip's own on-location music is the featured audio. The score is faded out around it
                # (`native_music_score_gain`), the music itself is decoded WITHOUT speech denoise/compression, level-matched
                # to the narration footing and crossfaded in (J-cut pre-lap) / out. No VO ever lands on it (compiler-enforced).
                cinematic_count += 1
                native_music_count += 1
                amb_kinds.append("floor")  # the music is the bed; a -46 dBFS air floor keeps the room alive
                amb_vols.append(0.0)
                f_n = min(float(getattr(clip, "native_music_fade_sec", 1.2) or 1.2), dur / 2.0)
                prev_native = i > 0 and bool(getattr(plan.clips[i - 1], "native_music", False))
                next_native = i + 1 < n_clips and bool(getattr(plan.clips[i + 1], "native_music", False))
                pre = 0.0
                if not prev_native and i > 0:
                    pre = min(f_n / 2.0, float(clip.in_sec), seg_start, clip_durs[i - 1] - 0.35)
                    pre_probe = int(round(pre * SR))
                    if pre < 0.15:
                        pre = 0.0
                    elif pre_probe > 0 and float(np.max(np.abs(vox_bed[max(0, s_i - pre_probe) : s_i]), initial=0.0)) > 0.01:
                        pre = 0.0  # previous clip's voice still sounding -> never overlap speech with the incoming music
                pre_n = min(int(round(pre * SR)), s_i) if pre > 0 else 0
                x = _decode_pcm_f32(
                    ["-ss", f"{max(0.0, clip.in_sec - pre):.3f}", "-t", f"{dur + pre:.3f}", "-i", clip.source_path],
                    NATIVE_MUSIC_CHAIN,
                    check=True,
                )
                x = _fit_len(x, pre_n + main_n)
                probe_wav = tmp / f"native_probe_{i:02d}.wav"
                _write_f32_wav(probe_wav, x)
                x *= np.float32(10.0 ** (_static_music_gain_db(probe_wav, x, NATIVE_MUSIC_TARGET_LUFS) / 20.0))
                fade_in_n = int(round((f_n if not prev_native else NATIVE_JOIN_FADE_SEC) * SR))
                fade_out_n = int(round((f_n if not next_native else NATIVE_JOIN_FADE_SEC) * SR))
                # one `f`-second equal-power ramp starting at the head of the pre-lap = exactly the score's fade-out window
                _fade_edges(x, fade_in_n, fade_out_n)
                vox_bed[s_i - pre_n : s_i + main_n] += x
            else:
                # Branch 2: No recorded voice -> keep wind-tamed native ambience (continuous bed) + synthesize single or multi-clip L-cut VO!
                cinematic_count += 1
                if src_has_aud and clip.audio_mode != "muted":
                    amb_kinds.append("source")
                    amb_vols.append(-12.5 if active_music_cue in _MUSIC_OFF else -15.5)
                else:
                    amb_kinds.append("floor")  # -46 dBFS low-passed warm mountain air (never digital silence)
                    amb_vols.append(0.0)

                if plan.enable_auto_vo_when_silent and clip.voiceover_text:
                    span_n = max(1, int(getattr(clip, "vo_span_clips", 1) or 1))
                    # Only span across subsequent clips that do not have original speech or their own VO
                    eff_span = 1
                    for k in range(1, span_n):
                        if i + k < n_clips and not plan.clips[i + k].has_original_speech and not plan.clips[i + k].voiceover_text:
                            eff_span += 1
                        else:
                            break
                    span_total_dur = sum(clip_durs[i : i + eff_span])
                    lead_in = 0.36 if i == 0 else 0.32
                    if i > 0 and plan.clips[i - 1].transition_out == "breath_silence_cut":
                        lead_in = max(lead_in, 0.62)  # let the audience hear raw forest/mountain wind before the hushed voice
                    is_hero = getattr(clip, "visual_effect", None) == "starlight_bokeh_parallax_title" or str(
                        getattr(clip, "music_cue", None) or ""
                    ).startswith("swell:")
                    span_wav = tmp / f"vox_span_{i:02d}.wav"
                    tts_kwargs = dict(
                        scene_emotion=getattr(clip, "scene_emotion", None),
                        # `VIDX_TTS_CACHE_DIR` lets a compile-time pre-synthesis cache (e.g. `_vo_cache_v083`) be replayed verbatim.
                        cache_dir=Path(os.environ["VIDX_TTS_CACHE_DIR"]) if os.environ.get("VIDX_TTS_CACHE_DIR") else audio_dir / "_vo_cache",
                    )
                    ok, spoken_dur, eng = synthesize_storyteller_narration(
                        clip.voiceover_text, span_wav, span_total_dur, lead_in_sec=lead_in, **tts_kwargs
                    )
                    if ok and is_hero and lead_in < 0.68 and span_total_dur >= spoken_dur + 1.0:
                        # Hero moment has room to breathe: let the visual/music swell land before speech.
                        ok2, spoken2, eng2 = synthesize_storyteller_narration(
                            clip.voiceover_text, span_wav, span_total_dur, lead_in_sec=0.68, **tts_kwargs
                        )
                        if ok2:
                            lead_in, spoken_dur, eng = 0.68, spoken2, eng2
                    if ok:
                        auto_vo_count += 1
                        tts_engine_used = eng
                        # The voice spine is truncated at the span end, so captions may never outlast what is audible
                        # (a TTS fallback can report a longer raw duration than the window it was asked to fit).
                        audible_dur = max(0.3, min(spoken_dur, span_total_dur - lead_in - 0.05))
                        vo_cues = build_kinetic_karaoke_cues(
                            clip.voiceover_text,
                            seg_id=clip.segment_id,
                            window_start_sec=seg_start + lead_in,
                            spoken_dur_sec=audible_dur,
                            speaker="storyteller",
                        )
                        re_synced_storyteller_cues[clip.segment_id] = vo_cues
                        # Place the continuous L-cut speech on the Voice Spine (spans several visual clips, ZERO mid-sentence cut).
                        vo = _decode_pcm_f32(["-i", str(span_wav)])
                        span_samples = bs[min(i + eff_span, n_clips)] - s_i
                        if vo.shape[0] > span_samples:
                            vo = _fade_edges(vo[:span_samples].copy(), 0, int(0.03 * SR))
                        vo = vo[: n_total - s_i]
                        if vo.shape[0] > 0:
                            vox_bed[s_i : s_i + vo.shape[0]] += vo
                        if do_align and vo_cues:
                            align_jobs.append({"kind": "vo", "wav": span_wav, "offset": seg_start, "seg_id": clip.segment_id, "text": clip.voiceover_text})

        release_storyteller_tts_cache()

        # Whisper word-timestamp alignment (after the TTS model is released so two models never share memory).
        dialogue_replacements: dict[int, CaptionCue] = {}
        for job in align_jobs:
            if job["kind"] == "vo":
                sid = job["seg_id"]
                re_synced_storyteller_cues[sid] = align_cues_with_whisper_words(
                    re_synced_storyteller_cues[sid],
                    job["wav"],
                    audio_dir=audio_dir,
                    time_offset_sec=job["offset"],
                    text=job["text"],
                )
            else:
                idxs = [
                    ci
                    for ci, c in enumerate(plan.captions)
                    if c.speaker == "conversation" and job["lo"] <= c.start_sec < job["hi"] and ci not in dialogue_replacements
                ]
                if not idxs:
                    continue
                old = [plan.captions[ci] for ci in idxs]
                new = align_cues_with_whisper_words(old, job["wav"], audio_dir=audio_dir, time_offset_sec=job["offset"])
                for ci, nc in zip(idxs, new):
                    dialogue_replacements[ci] = nc

        # Re-align captions IN MEMORY for downstream renderers; never rewrite `04_plan/*.json` (idempotent reruns).
        if re_synced_storyteller_cues or dialogue_replacements:
            caps = [dialogue_replacements.get(ci, c) for ci, c in enumerate(plan.captions)]
            kept_cues = [
                cue
                for cue in caps
                if not (
                    cue.speaker == "storyteller"
                    and any(cue.cue_id.startswith(f"cue_{seg_id}_") for seg_id in re_synced_storyteller_cues)
                )
            ]
            for seg_cues in re_synced_storyteller_cues.values():
                kept_cues.extend(seg_cues)
            plan.captions = sorted(kept_cues, key=lambda c: (c.start_sec, c.end_sec))
        (audio_dir / f"{plan.plan_id}_aligned_captions.json").write_text(
            json.dumps(
                {"plan_id": plan.plan_id, "captions": [c.model_dump() for c in plan.captions]},
                indent=2,
            ),
            encoding="utf-8",
        )

        # Continuous crossfaded ambience bed + Voice Spine
        amb_bed = _build_continuous_ambience_bed(plan.clips, clip_starts, clip_durs, amb_kinds, amb_vols, total_dur)
        # v0.9.1 adventure-thriller bed: consecutive `thrill_sfx` clips form ONE crescendo (heartbeat + low swell + shimmer)
        thrill_runs: list[tuple[int, int]] = []
        for i, clip in enumerate(plan.clips):
            if getattr(clip, "thrill_sfx", None):
                if thrill_runs and thrill_runs[-1][1] == i:
                    thrill_runs[-1] = (thrill_runs[-1][0], i + 1)
                else:
                    thrill_runs.append((i, i + 1))
        for ri, (a_i, b_i) in enumerate(thrill_runs):
            a_n, b_n = bs[a_i], bs[b_i]
            if b_n - a_n < int(0.6 * SR):
                continue
            tb = synth_heartbeat_swell((b_n - a_n) / SR, seed=ri)
            amb_bed[a_n : a_n + tb.shape[0]] += tb[: amb_bed.shape[0] - a_n]
        vox_full = tmp / "vox_full.wav"
        amb_full = tmp / "amb_full.wav"
        _write_f32_wav(vox_full, vox_bed)
        _write_f32_wav(amb_full, amb_bed)

        # Prepare background music bed (multi-movement studio vault score when `music_cue` is used, else single track)
        music_src: Optional[Path] = _build_dynamic_vault_music_bed(plan, total_dur, tmp)
        if music_src is None and plan.music_track_path:
            mp = Path(plan.music_track_path)
            music_src = mp if mp.exists() else ensure_default_music_track(DEFAULT_MUSIC_PATH, duration_sec=max(60.0, total_dur + 5.0), bpm=plan.music_bpm)

        raw_mix = tmp / "raw_mix.wav"
        has_any_voice = (dialogue_count + auto_vo_count) > 0
        music_ducked = False

        if music_src is not None and music_src.exists():
            fade_out_start = max(0.0, total_dur - 1.8)
            if has_any_voice:
                # 3-BAND VOCAL-POCKET GROOVE DUCKING (phase-coherent LR4 `acrossover`, gated sidechain keys, ducked ambience).
                music_ducked = True
                fc = _build_ducking_filter_complex(fade_out_start)
                subprocess.run(
                    [
                        "ffmpeg", "-y",
                        "-i", str(vox_full),
                        "-stream_loop", "-1", "-t", f"{total_dur:.3f}", "-i", str(music_src),
                        "-i", str(amb_full),
                        "-filter_complex", fc,
                        "-map", "[outa]",
                        "-c:a", "pcm_s16le", str(raw_mix),
                    ],
                    check=True,
                    capture_output=True,
                )
            else:
                # Pure cinematic music + subtle native ambience
                fc = (
                    f"[0:a]aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo,volume=0.65,"
                    f"afade=t=in:st=0:d=0.6,afade=t=out:st={fade_out_start:.3f}:d=1.8[mus];"
                    "[1:a]aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo[amb];"
                    "[mus][amb]amix=inputs=2:duration=first:dropout_transition=0:normalize=0[outa]"
                )
                subprocess.run(
                    [
                        "ffmpeg", "-y",
                        "-stream_loop", "-1", "-t", f"{total_dur:.3f}", "-i", str(music_src),
                        "-i", str(amb_full),
                        "-filter_complex", fc,
                        "-map", "[outa]",
                        "-c:a", "pcm_s16le", str(raw_mix),
                    ],
                    check=True,
                    capture_output=True,
                )
        else:
            # No external music track -> mix voice + ambience directly
            fc = (
                "[0:a]aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo[v];"
                "[1:a]aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo,volume=14dB[a];"
                "[v][a]amix=inputs=2:duration=first:normalize=0[outa]"
            )
            subprocess.run(
                [
                    "ffmpeg", "-y",
                    "-i", str(vox_full),
                    "-i", str(amb_full),
                    "-filter_complex", fc,
                    "-map", "[outa]",
                    "-c:a", "pcm_s16le", str(raw_mix),
                ],
                check=True,
                capture_output=True,
            )

        # Two-pass EBU R128 loudnorm (-14.0 LUFS, -1.5 dBTP, linear=true)
        stats = measure_loudness(raw_mix, target_lufs=plan.target_lufs)
        if stats["input_i"] <= -60.0:
            subprocess.run(
                ["ffmpeg", "-y", "-i", str(raw_mix), "-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le", str(master_wav)],
                check=True,
                capture_output=True,
            )
        else:
            ln_filter = (
                f"loudnorm=I={plan.target_lufs}:TP=-3.0:LRA=11:"
                f"measured_I={stats['input_i']}:measured_TP={stats['input_tp']}:"
                f"measured_LRA={stats['input_lra']}:measured_thresh={stats['input_thresh']}:"
                f"offset={stats['target_offset']}:linear=true,"
                "alimiter=limit=0.78:level=false:asc=true"
            )
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-i",
                    str(raw_mix),
                    "-af",
                    ln_filter,
                    "-ar",
                    "48000",
                    "-ac",
                    "2",
                    "-c:a",
                    "pcm_s16le",
                    str(master_wav),
                ],
                check=True,
                capture_output=True,
            )

    final_stats = measure_loudness(master_wav, target_lufs=plan.target_lufs)
    report = AudioReport(
        plan_id=plan.plan_id,
        master_audio_path=str(master_wav.resolve()),
        integrated_lufs=round(final_stats["input_i"], 2),
        true_peak_dbtp=round(final_stats["input_tp"], 2),
        duration_sec=round(total_dur, 3),
        dialogue_segments=dialogue_count,
        auto_vo_segments=auto_vo_count,
        tts_engine=tts_engine_used,
        music_ducked=music_ducked,
        cinematic_segments=cinematic_count,
        native_music_segments=native_music_count,
        thrill_segments=sum(b - a for a, b in thrill_runs),
    )
    (audio_dir / f"{plan.plan_id}_audio_report.json").write_text(report.model_dump_json(indent=2), encoding="utf-8")

    log_cost(
        project_dir / "cost_ledger.jsonl",
        stage="m05_audio",
        provider="local_ffmpeg_sidechain_loudnorm",
        operation=f"master_audio_{plan.plan_id}",
        wall_sec=time.perf_counter() - t0,
        metadata={
            "lufs": report.integrated_lufs,
            "peak": report.true_peak_dbtp,
            "dialogue_segs": dialogue_count,
            "auto_vo_segs": auto_vo_count,
            "music_ducked": music_ducked,
            "native_music_segs": native_music_count,
            "thrill_segs": sum(b - a for a, b in thrill_runs),
        },
    )
    return report
