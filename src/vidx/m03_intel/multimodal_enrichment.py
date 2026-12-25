"""Phase 3D — Deterministic Local Multimodal Enrichment Pipeline ($0.00 GCP Cost).

Extracts high-signal acoustic, kinematic, color/warmth, face/reaction, and multi-angle 360°
metadata from Insta360 flat streams & DJI Mic / camera audio so downstream story directors,
TTS prosody planners, and audio mixers make dramatically smarter decisions:

1. `analyze_audio_forensics(media_path, in_sec=0.0, out_sec=None)`:
   - Speech-band SNR `[300..3400 Hz]`
   - Wind buffeting / rumble ratio `[20..180 Hz]`
   - Pre-baked background music contamination detector (spectral flatness, chroma concentration,
     temporal chord persistence, non-speech harmonicity, and beat-envelope periodicity —
     empirically catches synth-music clips like `fs_a_cd53eb3cc2` and `trip_20251221_066_sub00`!)
   - Laughter / gasp / exclamation burst peaks
   - Conversational turn valleys & clean breath cut points for J/L-cuts

2. `extract_visual_excitement_and_warmth_curve(video_path, in_sec=0.0, out_sec=None, step_sec=1.0)`:
   - Per-step Farneback optical-flow forward speed proxy (`motion_speed_energy`)
   - Lateral yaw/cornering rate (`turn_yaw_rate`, signed & absolute)
   - Golden-hour / campfire warmth index (`golden_warmth_index`) + flicker energy
   - Visual novelty (HSV Bhattacharyya distance) & sky/horizon openness vs close clutter
   - Apple Vision Neural Engine face presence, smile/expression proxy, and eye-contact framing
   - Actionable `best_peak_window_sec`, `recommended_pacing_tier`, `recommended_vocal_register`,
     and `dynamic_pan_opportunity`

3. `discover_360_action_reaction_pairs(flat_streams_dir, clip_prefix)`:
   - Scans all cardinal & diagonal sibling streams (`front_pov`, `rear_selfie`, `left_side`,
     `right_side`, `front_left`, `front_right`, `rear_left`, `rear_right`) for a 360° recording
   - Pairs external scenic/action peaks with human rider-reaction/face-contact windows on
     complementary yaw angles (`>= 50°` apart) across `[-1.5s, +3.5s]` cut offsets
   - Emits dynamic pan hints and cinema-grade Action -> Reaction edit plans

4. `audit_edit_plan_enrichment(plan_path, flat_streams_dir, out_json_path=None)`:
   - Runs all three extractors across an EditPlan JSON + sibling 360° streams to surface
     concrete audio hazards, pacing/register upgrades, peak window shifts, and missed angle swaps.
"""

from __future__ import annotations

import json
import math
import re
import subprocess
from pathlib import Path
from typing import Any, Literal, Optional

import cv2
import numpy as np
from scipy import signal

ROLE_YAW_DEGREES: dict[str, float] = {
    "front_pov": 0.0,
    "front_right": 55.0,
    "right_side": 85.0,
    "rear_right": 125.0,
    "rear_selfie": 180.0,
    "rear_left": -125.0,
    "left_side": -85.0,
    "front_left": -55.0,
    "passthrough_flat": 0.0,
}

COMPASS_ROLE_ORDER: tuple[str, ...] = (
    "front_pov",
    "rear_selfie",
    "left_side",
    "right_side",
    "front_left",
    "front_right",
    "rear_left",
    "rear_right",
)

_ROLE_REGEX = re.compile(
    r"_(front_pov|rear_selfie|left_side|right_side|front_left|front_right|rear_left|rear_right)"
    r"(?:_s(\d+))?(?:_(16x9|9x16))?(?:_stab)?$",
    re.IGNORECASE,
)

PacingTier = Literal["rapid_montage", "narrative_cruise", "serene_linger"]


def _circular_yaw_distance(yaw_a: float, yaw_b: float) -> float:
    diff = abs(yaw_a - yaw_b) % 360.0
    return min(diff, 360.0 - diff)


def _probe_media_info(media_path: Path) -> dict[str, Any]:
    """Probe duration and stream availability via ffprobe."""
    res = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "stream=codec_type,sample_rate,channels,width,height,r_frame_rate",
            "-show_entries",
            "format=duration",
            "-of",
            "json",
            str(media_path),
        ],
        capture_output=True,
        text=True,
    )
    info: dict[str, Any] = {
        "duration_sec": 0.0,
        "has_audio": False,
        "has_video": False,
        "width": 0,
        "height": 0,
        "fps": 30.0,
        "sample_rate": 0,
        "channels": 0,
    }
    if res.returncode != 0 or not res.stdout.strip():
        return info
    try:
        parsed = json.loads(res.stdout)
    except json.JSONDecodeError:
        return info
    dur = parsed.get("format", {}).get("duration")
    if dur is not None:
        try:
            info["duration_sec"] = float(dur)
        except (TypeError, ValueError):
            pass
    for st in parsed.get("streams", []) or []:
        ctype = st.get("codec_type")
        if ctype == "audio" and not info["has_audio"]:
            info["has_audio"] = True
            info["sample_rate"] = int(st.get("sample_rate") or 0)
            info["channels"] = int(st.get("channels") or 0)
        elif ctype == "video" and not info["has_video"]:
            info["has_video"] = True
            info["width"] = int(st.get("width") or 0)
            info["height"] = int(st.get("height") or 0)
            rfr = str(st.get("r_frame_rate") or "30/1")
            if "/" in rfr:
                n, d = rfr.split("/", 1)
                if float(d) > 0:
                    info["fps"] = float(n) / float(d)
            else:
                info["fps"] = float(rfr)
    return info


def _decode_mono_pcm_f32(
    media_path: Path,
    in_sec: float,
    out_sec: Optional[float],
    target_sr: int = 16000,
) -> np.ndarray:
    """Decode an audio slice to mono float32 PCM via FFmpeg stdout pipe (no temp files)."""
    cmd = ["ffmpeg", "-v", "error", "-ss", f"{max(0.0, in_sec):.3f}"]
    if out_sec is not None:
        dur = max(0.05, out_sec - max(0.0, in_sec))
        cmd += ["-t", f"{dur:.3f}"]
    cmd += [
        "-i",
        str(media_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(target_sr),
        "-f",
        "f32le",
        "-",
    ]
    res = subprocess.run(cmd, capture_output=True)
    if res.returncode != 0 or not res.stdout:
        return np.zeros(0, dtype=np.float32)
    return np.frombuffer(res.stdout, dtype=np.float32).copy()


def _detect_prebaked_music_score(
    freqs: np.ndarray,
    power_spec: np.ndarray,
    sr: int,
    hop_len: int,
) -> tuple[float, dict[str, Any]]:
    """Quantify pre-baked harmonic music contamination in [0.0, 1.0].

    Distinguishes three classes robustly on real bike-trip audio:
    - Broadband wind/engine/road noise: low tonal frame ratio (`~0.01-0.30`), uniform chroma (`ent ~0.95+`)
    - Human speech / dialogue: tonal (`~0.60-0.95`) but fast-moving formants -> low chord persistence (`~0.40-0.65`)
    - Pre-baked synth/chord/beat music: high tonal ratio (`>0.85`), concentrated pitch classes,
      high chord persistence (`>0.75`), non-speech harmonicity, and rhythmic envelope modulation.
    """
    eps = 1e-14
    mask = (freqs >= 180.0) & (freqs <= 4500.0)
    pm = power_spec[mask, :]
    fm = freqs[mask]
    if pm.shape[0] < 8 or pm.shape[1] < 4:
        return 0.0, {
            "tonal_frame_ratio": 0.0,
            "chroma_concentration": 0.0,
            "chroma_persistence": 0.0,
            "nonspeech_tonality": 0.0,
            "beat_periodicity_score": 0.0,
            "dominant_peak_count": 0,
            "dominant_freqs_hz": [],
        }

    # 1. Tonal frame ratio via Wiener spectral flatness (geometric mean / arithmetic mean)
    sfm_frames = np.exp(np.mean(np.log(pm + eps), axis=0)) / (np.mean(pm + eps, axis=0) + eps)
    tonal_frame_ratio = float(np.mean(sfm_frames < 0.14))

    # 2. 12-bin chroma pitch-class concentration & temporal chord persistence
    midi = np.round(69.0 + 12.0 * np.log2(np.maximum(fm, 1.0) / 440.0)).astype(int) % 12
    chroma = np.zeros((12, pm.shape[1]), dtype=np.float64)
    for pitch_cls in range(12):
        cls_mask = midi == pitch_cls
        if np.any(cls_mask):
            chroma[pitch_cls] = pm[cls_mask].sum(axis=0)
    chroma_sum = chroma.sum(axis=0, keepdims=True) + eps
    chroma_norm = chroma / chroma_sum
    chroma_ent = float(np.median(-np.sum(chroma_norm * np.log(chroma_norm + 1e-12), axis=0) / math.log(12.0)))
    chroma_concentration = float(np.clip((1.0 - chroma_ent) / 0.45, 0.0, 1.0))

    # Lag ~0.19s (3 frames at 16 kHz / 1024 hop) catches held chords while rejecting gliding speech formants
    fps_stft = float(sr) / float(max(1, hop_len))
    lag = max(1, min(pm.shape[1] - 1, int(round(0.19 * fps_stft))))
    if pm.shape[1] > lag:
        c_a = chroma_norm[:, lag:]
        c_b = chroma_norm[:, :-lag]
        dots = np.sum(c_a * c_b, axis=0)
        norms = np.linalg.norm(c_a, axis=0) * np.linalg.norm(c_b, axis=0) + 1e-12
        chroma_persistence = float(np.median(dots / norms))
    else:
        chroma_persistence = 0.0

    # 3. Non-speech harmonicity in [180..300 Hz] U [3400..7500 Hz]
    ns_mask = ((freqs >= 180.0) & (freqs < 300.0)) | ((freqs > 3400.0) & (freqs <= 7500.0))
    p_ns = power_spec[ns_mask, :]
    if p_ns.shape[0] >= 4:
        sfm_ns = np.exp(np.mean(np.log(p_ns + eps), axis=0)) / (np.mean(p_ns + eps, axis=0) + eps)
        nonspeech_tonality = float(np.clip(1.0 - float(np.median(sfm_ns)) / 0.45, 0.0, 1.0))
    else:
        nonspeech_tonality = 0.0

    # 4. Prominent harmonic peak stack on median log-power spectrum
    med_log_spec = np.median(np.log10(pm + eps), axis=1)
    peaks, props = signal.find_peaks(med_log_spec, prominence=0.35, distance=4)
    prominences = props.get("prominences", np.zeros(0))
    top_order = np.argsort(prominences)[::-1][:6]
    dom_freqs = [round(float(fm[peaks[i]]), 1) for i in top_order]
    peak_stack_score = float(np.clip(len(peaks) / 18.0, 0.0, 1.0))

    # 5. Rhythmic beat-envelope periodicity in [1.0..3.5 Hz] (60..210 BPM)
    env = np.sqrt(np.mean(pm, axis=0))
    env = env - float(np.mean(env))
    beat_score = 0.0
    if env.size >= 24:
        ef = np.abs(np.fft.rfft(env * np.hanning(env.size)))
        efreqs = np.fft.rfftfreq(env.size, d=1.0 / max(1e-6, fps_stft))
        bpm_mask = (efreqs >= 1.0) & (efreqs <= 3.5)
        ref_mask = efreqs >= 0.4
        if np.any(bpm_mask) and np.any(ref_mask):
            bp_ratio = float(np.max(ef[bpm_mask]) / (float(np.median(ef[ref_mask])) + 1e-12))
            beat_score = float(np.clip((bp_ratio - 2.5) / 4.0, 0.0, 1.0))

    # Core harmonic-music discriminator: requires BOTH tonal frames AND concentrated + persistent chords!
    chord_hold = tonal_frame_ratio * chroma_concentration * chroma_persistence
    chord_hold_norm = float(np.clip(chord_hold / 0.58, 0.0, 1.0))

    # Also detect ultra-pure sustained synth pads / drones (even without strong beat, >= 2 steady harmonic lines)
    p20_log = np.percentile(np.log10(pm + eps), 20, axis=1)
    steady_peaks, _ = signal.find_peaks(p20_log, prominence=0.45, distance=5)
    steady_harmonic_score = float(np.clip(len(steady_peaks) / 8.0, 0.0, 1.0)) * float(
        np.clip((chroma_persistence - 0.55) / 0.35, 0.0, 1.0)
    )

    # Gate broadband wind/road noise and rapid non-musical pitch glides cleanly
    tonal_gate = float(np.clip(tonal_frame_ratio / 0.42, 0.0, 1.0))
    persistence_gate = float(np.clip((chroma_persistence - 0.35) / 0.42, 0.0, 1.0))
    raw_score = (
        0.46 * chord_hold_norm
        + 0.18 * steady_harmonic_score
        + 0.16 * beat_score
        + 0.12 * peak_stack_score
        + 0.08 * nonspeech_tonality
    )
    score = float(np.clip(raw_score * tonal_gate * (0.35 + 0.65 * persistence_gate), 0.0, 1.0))

    return round(score, 4), {
        "tonal_frame_ratio": round(tonal_frame_ratio, 3),
        "chroma_concentration": round(chroma_concentration, 3),
        "chroma_persistence": round(chroma_persistence, 3),
        "nonspeech_tonality": round(nonspeech_tonality, 3),
        "beat_periodicity_score": round(beat_score, 3),
        "chord_hold_index": round(chord_hold, 3),
        "steady_harmonic_peak_count": int(len(steady_peaks)),
        "dominant_peak_count": int(len(peaks)),
        "dominant_freqs_hz": dom_freqs,
    }


def _find_peaks_and_valleys(
    times_abs: np.ndarray,
    speech_rms: np.ndarray,
    high_exclaim_rms: np.ndarray,
    in_sec: float,
    out_sec: float,
) -> tuple[list[dict[str, Any]], list[float], list[float]]:
    """Detect laughter/exclamation peaks, conversational turn valleys, and clean breath cut points."""
    eps = 1e-9
    speech_db = 20.0 * np.log10(np.maximum(speech_rms, eps))
    exclaim_db = 20.0 * np.log10(np.maximum(high_exclaim_rms, eps))
    frame_dt = float(times_abs[1] - times_abs[0]) if times_abs.size > 1 else 0.064

    # Smooth curves slightly (~0.18s) for robust valley/burst detection
    win = max(1, int(round(0.18 / max(0.01, frame_dt))))
    if win > 1 and speech_db.size >= win:
        kernel = np.ones(win, dtype=np.float64) / float(win)
        sp_smooth = np.convolve(np.pad(speech_db, (win // 2, win - 1 - win // 2), mode="edge"), kernel, mode="valid")
        ex_smooth = np.convolve(np.pad(exclaim_db, (win // 2, win - 1 - win // 2), mode="edge"), kernel, mode="valid")
    else:
        sp_smooth = speech_db
        ex_smooth = exclaim_db

    med_sp = float(np.median(sp_smooth))
    mad_sp = float(np.median(np.abs(sp_smooth - med_sp))) * 1.4826
    med_ex = float(np.median(ex_smooth))
    mad_ex = float(np.median(np.abs(ex_smooth - med_ex))) * 1.4826

    # 1. Laughter / exclamation / gasp peaks: measure prominence above ACTIVE speech baseline
    # (so silent pauses don't blow up MAD!) and require meaningful real energy (>= -38 dBFS).
    active_ex = ex_smooth[ex_smooth > (float(np.percentile(ex_smooth, 90)) - 26.0)]
    base_ex = float(np.median(active_ex)) if active_ex.size >= 4 else med_ex
    mad_active = float(np.median(np.abs(active_ex - base_ex))) * 1.4826 if active_ex.size >= 4 else min(mad_ex, 6.0)
    thresh_db = max(-38.0, base_ex + min(11.0, max(5.5, 1.8 * mad_active)))
    min_dist = max(1, int(round(0.65 / max(0.01, frame_dt))))
    peak_idxs, _ = signal.find_peaks(ex_smooth, height=thresh_db, prominence=4.5, distance=min_dist)

    peaks_out: list[dict[str, Any]] = []
    for p_idx in peak_idxs:
        t_pk = float(times_abs[p_idx])
        pk_db = float(ex_smooth[p_idx])
        prom_db = pk_db - base_ex
        # Inspect ±0.6s window for rhythmic 2.5..8 Hz laughter amplitude modulation
        half_w = max(4, int(round(0.6 / max(0.01, frame_dt))))
        lo = max(0, p_idx - half_w)
        hi = min(exclaim_db.size, p_idx + half_w + 1)
        seg_env = high_exclaim_rms[lo:hi]
        seg_env_c = seg_env - float(np.mean(seg_env))
        is_laughter = False
        if seg_env_c.size >= 8:
            sub_peaks, _ = signal.find_peaks(seg_env, distance=max(1, int(round(0.11 / max(0.01, frame_dt)))))
            # Multiple closely spaced energy syllables (3+) indicate rhythmic laughter/cheering
            if len(sub_peaks) >= 3 and float(np.std(seg_env)) > float(np.mean(seg_env)) * 0.25:
                is_laughter = True
        kind = "laughter_or_cheering" if is_laughter else "exclamation_or_gasp"
        end_pk = min(out_sec, t_pk + 0.45)
        peaks_out.append(
            {
                "t_sec": round(t_pk, 2),
                "end_sec": round(end_pk, 2),
                "peak_db": round(pk_db, 1),
                "prominence_db": round(prom_db, 1),
                "kind": kind,
                "score": round(float(np.clip(prom_db / 18.0, 0.2, 1.0)), 3),
            }
        )

    # 2. Conversational turn-taking valleys (deep drops in smoothed speech energy)
    valley_dist = max(1, int(round(0.75 / max(0.01, frame_dt))))
    valley_idxs, _ = signal.find_peaks(-sp_smooth, prominence=4.0, distance=valley_dist)
    turn_valleys: list[float] = []
    breath_cuts: list[float] = []
    edge_margin = 0.20

    for v_idx in valley_idxs:
        t_v = float(times_abs[v_idx])
        if t_v <= in_sec + edge_margin or t_v >= out_sec - edge_margin:
            continue
        v_db = float(sp_smooth[v_idx])
        if v_db <= med_sp + 1.5:
            turn_valleys.append(round(t_v, 2))
        if v_db <= med_sp - 4.0 or v_db <= -38.0:
            breath_cuts.append(round(t_v, 2))

    # Guarantee at least the quietest non-edge dip if dynamic range >= 6 dB
    if not breath_cuts and sp_smooth.size >= 8 and (float(np.percentile(sp_smooth, 90)) - float(np.percentile(sp_smooth, 10))) >= 6.0:
        inner_mask = (times_abs > in_sec + edge_margin) & (times_abs < out_sec - edge_margin)
        if np.any(inner_mask):
            inner_idxs = np.where(inner_mask)[0]
            min_i = int(inner_idxs[int(np.argmin(sp_smooth[inner_idxs]))])
            breath_cuts.append(round(float(times_abs[min_i]), 2))

    return peaks_out[:12], turn_valleys[:20], breath_cuts[:16]


def analyze_audio_forensics(
    media_path: Path,
    in_sec: float = 0.0,
    out_sec: Optional[float] = None,
) -> dict[str, Any]:
    """Run deterministic $0.00 spectral & temporal audio forensics on any video/audio slice.

    Returns dict with:
      - `speech_band_snr_db`: SNR inside [300..3400 Hz] (speech vs p20 noise floor)
      - `wind_rumble_ratio`: Energy share in [20..180 Hz]
      - `prebaked_music_tonality_score`: [0..1] harmonic/chord persistence music score
      - `has_prebaked_music`: bool (`score >= 0.48`)
      - `laughter_or_exclamation_peaks`: list of peak dicts
      - `conversational_turn_valleys_sec`: list of turn-taking valley timestamps
      - `clean_breath_cut_points_sec`: list of clean cut timestamps for J/L-cuts
      - `recommended_audio_action`: actionable mixer directive
    """
    media_path = Path(media_path)
    if not media_path.exists():
        raise FileNotFoundError(f"Media file not found: {media_path}")

    info = _probe_media_info(media_path)
    total_dur = float(info["duration_sec"] or 0.0)
    eff_in = max(0.0, float(in_sec))
    eff_out = float(out_sec) if out_sec is not None else total_dur
    if total_dur > 0.0:
        eff_out = min(eff_out, total_dur)
    eff_dur = max(0.0, eff_out - eff_in)

    if not info["has_audio"] or eff_dur < 0.15:
        return {
            "media_path": str(media_path),
            "in_sec": round(eff_in, 3),
            "out_sec": round(eff_out, 3),
            "duration_sec": round(eff_dur, 3),
            "has_audio": False,
            "rms_db": -90.0,
            "peak_db": -90.0,
            "speech_band_snr_db": 0.0,
            "wind_rumble_ratio": 0.0,
            "wind_buffeting_detected": False,
            "prebaked_music_tonality_score": 0.0,
            "has_prebaked_music": False,
            "music_diagnostics": {},
            "laughter_or_exclamation_peaks": [],
            "conversational_turn_valleys_sec": [],
            "clean_breath_cut_points_sec": [],
            "recommended_audio_action": "silent_or_no_audio_track",
        }

    sr = 16000
    y = _decode_mono_pcm_f32(media_path, eff_in, eff_out, target_sr=sr)
    if y.size < 512:
        return {
            "media_path": str(media_path),
            "in_sec": round(eff_in, 3),
            "out_sec": round(eff_out, 3),
            "duration_sec": round(eff_dur, 3),
            "has_audio": False,
            "rms_db": -90.0,
            "peak_db": -90.0,
            "speech_band_snr_db": 0.0,
            "wind_rumble_ratio": 0.0,
            "wind_buffeting_detected": False,
            "prebaked_music_tonality_score": 0.0,
            "has_prebaked_music": False,
            "music_diagnostics": {},
            "laughter_or_exclamation_peaks": [],
            "conversational_turn_valleys_sec": [],
            "clean_breath_cut_points_sec": [],
            "recommended_audio_action": "silent_or_no_audio_track",
        }

    actual_dur = float(y.size) / float(sr)
    rms = float(np.sqrt(np.mean(y.astype(np.float64) ** 2) + 1e-12))
    peak = float(np.max(np.abs(y)) + 1e-12)
    rms_db = round(20.0 * math.log10(rms), 2)
    peak_db = round(20.0 * math.log10(peak), 2)

    if rms_db <= -62.0:
        return {
            "media_path": str(media_path),
            "in_sec": round(eff_in, 3),
            "out_sec": round(eff_in + actual_dur, 3),
            "duration_sec": round(actual_dur, 3),
            "has_audio": True,
            "rms_db": rms_db,
            "peak_db": peak_db,
            "speech_band_snr_db": 0.0,
            "wind_rumble_ratio": 0.0,
            "wind_buffeting_detected": False,
            "prebaked_music_tonality_score": 0.0,
            "has_prebaked_music": False,
            "music_diagnostics": {},
            "laughter_or_exclamation_peaks": [],
            "conversational_turn_valleys_sec": [],
            "clean_breath_cut_points_sec": [],
            "recommended_audio_action": "muted_or_near_silent_use_vo_or_music",
        }

    nperseg = min(2048, max(512, 1 << int(math.floor(math.log2(max(512, y.size // 4))))))
    noverlap = nperseg // 2
    hop_len = nperseg - noverlap
    freqs, times_rel, zxx = signal.stft(y, fs=sr, nperseg=nperseg, noverlap=noverlap)
    power = (np.abs(zxx) ** 2).astype(np.float64) + 1e-14
    times_abs = eff_in + times_rel

    total_e = float(np.sum(power))
    wind_mask = (freqs >= 20.0) & (freqs < 180.0)
    speech_mask = (freqs >= 300.0) & (freqs <= 3400.0)
    exclaim_mask = (freqs >= 450.0) & (freqs <= 3200.0)

    wind_e = float(np.sum(power[wind_mask, :]))
    wind_rumble_ratio = round(float(np.clip(wind_e / max(1e-12, total_e), 0.0, 1.0)), 4)

    # Frame-level speech-band RMS & robust speech-band SNR (90th pct active speech vs 15th pct noise floor)
    # scipy.signal.stft defaults to scaling='spectrum' with Hann window (ENBW=1.5), so sum(P)/0.75 matches true dBFS.
    speech_frame_power = np.sum(power[speech_mask, :], axis=0) * (4.0 / 3.0)
    speech_rms = np.sqrt(speech_frame_power)
    p90_sp = float(np.percentile(speech_frame_power, 90))
    p15_sp = float(np.percentile(speech_frame_power, 15))
    # Compare active speech-band bursts against quiet floor inside [300..3400 Hz] + penalize heavy sub-180 wind rumble
    dynamic_snr = 10.0 * math.log10(max(p90_sp, 1e-14) / max(p15_sp, 1e-14))
    in_band_share = float(np.sum(power[speech_mask, :])) / max(1e-12, total_e)
    # Blend in-band dynamic SNR with band-dominance adjustment
    band_adjust = 6.0 * math.log10(max(in_band_share, 0.02) / 0.25)
    speech_band_snr_db = round(float(np.clip(dynamic_snr + band_adjust, -20.0, 50.0)), 2)

    music_score, music_diag = _detect_prebaked_music_score(freqs, power, sr=sr, hop_len=hop_len)
    has_prebaked_music = bool(music_score >= 0.48)

    exclaim_rms = np.sqrt(np.sum(power[exclaim_mask, :], axis=0) * (4.0 / 3.0))
    peaks, turn_valleys, breath_cuts = _find_peaks_and_valleys(
        times_abs, speech_rms, exclaim_rms, eff_in, eff_in + actual_dur
    )

    wind_buffeting = bool(wind_rumble_ratio >= 0.35 or (wind_rumble_ratio >= 0.26 and rms_db >= -20.0))

    if has_prebaked_music:
        rec_action = "mute_source_music_or_drop_score_to_avoid_clash"
    elif wind_buffeting and speech_band_snr_db >= 12.0:
        rec_action = "apply_highpass_180hz_and_rnnoise_then_preserve_speech"
    elif wind_buffeting:
        rec_action = "heavy_wind_duck_or_highpass_180hz_ambient_only"
    elif peaks:
        rec_action = "preserve_human_reaction_peaks_and_duck_score"
    elif speech_band_snr_db >= 14.0 and in_band_share >= 0.25:
        rec_action = "preserve_clean_dialogue_snap_l_cut_to_breath_valleys"
    else:
        rec_action = "ambient_bed_only"

    return {
        "media_path": str(media_path),
        "in_sec": round(eff_in, 3),
        "out_sec": round(eff_in + actual_dur, 3),
        "duration_sec": round(actual_dur, 3),
        "has_audio": True,
        "rms_db": rms_db,
        "peak_db": peak_db,
        "speech_band_energy_ratio": round(in_band_share, 4),
        "speech_band_snr_db": speech_band_snr_db,
        "wind_rumble_ratio": wind_rumble_ratio,
        "wind_buffeting_detected": wind_buffeting,
        "prebaked_music_tonality_score": music_score,
        "has_prebaked_music": has_prebaked_music,
        "music_diagnostics": music_diag,
        "laughter_or_exclamation_peaks": peaks,
        "conversational_turn_valleys_sec": turn_valleys,
        "clean_breath_cut_points_sec": breath_cuts,
        "recommended_audio_action": rec_action,
    }


def _detect_faces_and_smile_proxy(frame_bgr: np.ndarray) -> tuple[int, float, float, float]:
    """Detect faces + `(mean_face_luma_0_1, eye_contact_center_score, smile_energy_proxy)`.

    Uses macOS Apple Vision Neural Engine when available (~11 ms/frame) with pure-OpenCV fallback.
    """
    h, w = frame_bgr.shape[:2]
    if h < 16 or w < 16:
        return 0, 0.0, 0.0, 0.0
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)

    boxes: list[tuple[int, int, int, int]] = []
    try:
        import Quartz  # type: ignore[import-not-found]
        import Vision  # type: ignore[import-not-found]

        ok_enc, buf = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
        if ok_enc:
            ns_data = Quartz.CFDataCreate(None, buf.tobytes(), len(buf))
            handler = Vision.VNImageRequestHandler.alloc().initWithData_options_(ns_data, None)
            req = Vision.VNDetectFaceRectanglesRequest.alloc().init()
            ok_req, _ = handler.performRequests_error_([req], None)
            if ok_req and req.results():
                for obs in req.results():
                    bb = obs.boundingBox()
                    x0 = max(0, int(bb.origin.x * w))
                    x1 = min(w, int((bb.origin.x + bb.size.width) * w))
                    y0 = max(0, int((1.0 - bb.origin.y - bb.size.height) * h))
                    y1 = min(h, int((1.0 - bb.origin.y) * h))
                    if x1 > x0 + 6 and y1 > y0 + 6:
                        boxes.append((x0, y0, x1, y1))
    except Exception:
        ycrcb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2YCrCb)
        skin = (
            (ycrcb[:, :, 1] >= 135)
            & (ycrcb[:, :, 1] <= 178)
            & (ycrcb[:, :, 2] >= 85)
            & (ycrcb[:, :, 2] <= 128)
        ).astype(np.uint8)
        n_lbl, _, stats, _ = cv2.connectedComponentsWithStats(skin)
        min_area = max(140, int(h * w * 0.012))
        max_area = int(h * w * 0.35)
        for i in range(1, n_lbl):
            area = int(stats[i, cv2.CC_STAT_AREA])
            if min_area <= area <= max_area:
                x0 = int(stats[i, cv2.CC_STAT_LEFT])
                y0 = int(stats[i, cv2.CC_STAT_TOP])
                x1 = x0 + int(stats[i, cv2.CC_STAT_WIDTH])
                y1 = y0 + int(stats[i, cv2.CC_STAT_HEIGHT])
                boxes.append((x0, y0, x1, y1))

    if not boxes:
        return 0, 0.0, 0.0, 0.0

    lumas: list[float] = []
    center_scores: list[float] = []
    smile_scores: list[float] = []
    for x0, y0, x1, y1 in boxes[:4]:
        face_roi = gray[y0:y1, x0:x1]
        lumas.append(float(face_roi.mean()) / 255.0)
        fcx = 0.5 * (x0 + x1) / float(w)
        fcy = 0.5 * (y0 + y1) / float(h)
        # Rule-of-thirds / central gaze prominence
        dist_center = math.hypot((fcx - 0.5) * 1.4, (fcy - 0.42) * 1.6)
        center_scores.append(float(np.clip(1.0 - dist_center, 0.0, 1.0)))

        # Smile/expression proxy: horizontal Sobel edge + bright-teeth contrast in lower 40% of face bbox
        fh = y1 - y0
        mouth_y0 = y0 + int(fh * 0.58)
        mouth_roi = gray[mouth_y0:y1, x0:x1]
        if mouth_roi.shape[0] >= 4 and mouth_roi.shape[1] >= 4:
            sobel_x = np.abs(cv2.Sobel(mouth_roi, cv2.CV_32F, 0, 1, ksize=3))
            edge_energy = float(np.mean(sobel_x)) / 48.0
            bright_teeth = float(np.mean(mouth_roi > min(240.0, float(face_roi.mean()) + 35.0))) * 4.5
            smile_scores.append(float(np.clip(0.55 * edge_energy + 0.45 * bright_teeth, 0.0, 1.0)))
        else:
            smile_scores.append(0.0)

    return (
        len(boxes),
        round(sum(lumas) / len(lumas), 3),
        round(max(center_scores), 3),
        round(max(smile_scores), 3),
    )


def _compute_warmth_and_sky_metrics(frame_bgr: np.ndarray) -> tuple[float, float, float]:
    """Return `(golden_warmth_index, sky_horizon_openness, warm_fire_fraction)` in `[0.0, 1.0]`."""
    h, _w = frame_bgr.shape[:2]
    lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)

    # Golden warmth: positive LAB b* (yellow-amber), mild positive a* (orange-red), warm saturation,
    # and explicit campfire flame pixel boost (orange-amber hues [0..28] with high S & V).
    lab_b = float(np.mean(lab[:, :, 2]) - 128.0)
    lab_a = float(np.mean(lab[:, :, 1]) - 128.0)
    warm_mask = ((hsv[:, :, 0] <= 32.0) | (hsv[:, :, 0] >= 165.0)) & (hsv[:, :, 1] >= 75.0) & (hsv[:, :, 2] >= 70.0)
    fire_mask = (hsv[:, :, 0] <= 26.0) & (hsv[:, :, 1] >= 135.0) & (hsv[:, :, 2] >= 165.0)
    warm_frac = float(np.mean(warm_mask))
    fire_frac = float(np.mean(fire_mask))

    b_norm = float(np.clip((lab_b + 8.0) / 38.0, 0.0, 1.0))
    a_norm = float(np.clip((lab_a + 4.0) / 28.0, 0.0, 1.0))
    golden_warmth = float(np.clip(0.45 * b_norm + 0.20 * a_norm + 0.25 * min(1.0, warm_frac * 2.2) + 0.10 * min(1.0, fire_frac * 15.0), 0.0, 1.0))

    # Sky/horizon openness vs dense close clutter (smooth bright upper frame above textured ground)
    upper = gray[: max(8, int(h * 0.38)), :]
    lower = gray[int(h * 0.52) :, :]
    upper_mean = float(np.mean(upper))
    lower_mean = float(np.mean(lower))
    upper_smooth = float(np.clip(1.0 - float(np.std(upper)) / 68.0, 0.0, 1.0))
    sky_ratio = float(np.clip((upper_mean - lower_mean * 0.85) / 110.0, 0.0, 1.0))
    edge_density = float(np.mean(cv2.Canny(frame_bgr, 50, 140) > 0))
    clutter_penalty = float(np.clip((edge_density - 0.16) / 0.25, 0.0, 0.55))
    sky_openness = float(np.clip(0.55 * sky_ratio + 0.45 * upper_smooth - 0.40 * clutter_penalty, 0.0, 1.0))

    return round(golden_warmth, 4), round(sky_openness, 4), round(fire_frac, 5)


def _classify_pacing_and_vocal_register(
    mean_speed: float,
    peak_speed: float,
    mean_turn: float,
    mean_warmth: float,
    mean_sky: float,
    face_ratio: float,
    mean_luma: float,
    mean_flicker: float,
) -> tuple[PacingTier, str, float]:
    """Map visual excitement & warmth profile to pacing tier, vocal register, and ideal cut length."""
    if mean_speed >= 0.42 or peak_speed >= 0.65 or mean_turn >= 0.45:
        tier: PacingTier = "rapid_montage"
        cut_len = 2.6 if peak_speed >= 0.72 else 3.4
        vocal = "bright_energetic_upbeat"
    elif mean_speed <= 0.16 and (mean_sky >= 0.42 or mean_warmth >= 0.55 or mean_luma < 52.0 or mean_flicker >= 0.18):
        tier = "serene_linger"
        cut_len = 7.5 if mean_sky >= 0.50 else 6.2
        if mean_luma < 52.0 and mean_flicker >= 0.12:
            vocal = "hushed_intimate_campfire"
        elif mean_luma < 52.0:
            vocal = "hushed_tense_whisper"
        elif mean_warmth >= 0.58:
            vocal = "warm_awed_measured"
        else:
            vocal = "awed_slow_measured"
    else:
        tier = "narrative_cruise"
        cut_len = 4.8 if face_ratio >= 0.35 else 4.5
        if face_ratio >= 0.40 and mean_warmth >= 0.48:
            vocal = "warm_conversational_smiling"
        elif mean_luma < 58.0:
            vocal = "grounded_low_reflective"
        else:
            vocal = "warm_conversational_steady"
    return tier, vocal, cut_len


def extract_visual_excitement_and_warmth_curve(
    video_path: Path,
    in_sec: float = 0.0,
    out_sec: Optional[float] = None,
    step_sec: float = 1.0,
    *,
    detect_faces: bool = True,
) -> dict[str, Any]:
    """Compute per-step motion speed, turn/yaw rate, golden warmth, flicker, novelty & pacing curve."""
    video_path = Path(video_path)
    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return {
            "video_path": str(video_path),
            "in_sec": round(in_sec, 3),
            "out_sec": round(out_sec or in_sec, 3),
            "step_sec": round(step_sec, 3),
            "frames_sampled": 0,
            "motion_speed_energy": 0.0,
            "turn_yaw_rate": 0.0,
            "turn_yaw_rate_signed_mean": 0.0,
            "golden_warmth_index": 0.0,
            "flicker_energy": 0.0,
            "sky_horizon_openness": 0.0,
            "visual_novelty_mean": 0.0,
            "face_presence_ratio": 0.0,
            "mean_smile_energy": 0.0,
            "best_peak_window_sec": [round(in_sec, 2), round(out_sec or in_sec, 2)],
            "recommended_pacing_tier": "narrative_cruise",
            "recommended_cut_duration_sec": 4.5,
            "recommended_vocal_register": "warm_conversational_steady",
            "dynamic_pan_opportunity": {"recommended": False, "direction": "none", "strength": 0.0},
            "curve": [],
        }

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    vid_dur = total_frames / fps if (total_frames > 0 and fps > 0) else 0.0

    eff_in = max(0.0, float(in_sec))
    eff_out = float(out_sec) if out_sec is not None else vid_dur
    if vid_dur > 0.0:
        eff_out = min(eff_out, vid_dur)
    eff_dur = max(0.0, eff_out - eff_in)
    step = max(0.25, float(step_sec))

    if eff_dur < 0.08:
        cap.release()
        return {
            "video_path": str(video_path),
            "in_sec": round(eff_in, 3),
            "out_sec": round(eff_out, 3),
            "step_sec": round(step, 3),
            "frames_sampled": 0,
            "motion_speed_energy": 0.0,
            "turn_yaw_rate": 0.0,
            "turn_yaw_rate_signed_mean": 0.0,
            "golden_warmth_index": 0.0,
            "flicker_energy": 0.0,
            "sky_horizon_openness": 0.0,
            "visual_novelty_mean": 0.0,
            "face_presence_ratio": 0.0,
            "mean_smile_energy": 0.0,
            "best_peak_window_sec": [round(eff_in, 2), round(eff_out, 2)],
            "recommended_pacing_tier": "narrative_cruise",
            "recommended_cut_duration_sec": 4.5,
            "recommended_vocal_register": "warm_conversational_steady",
            "dynamic_pan_opportunity": {"recommended": False, "direction": "none", "strength": 0.0},
            "curve": [],
        }

    # Build optical-flow center frame pairs spaced by step_sec and decode ONCE sequentially
    # (avoids costly H.264 GOP re-seeks on 1080p footage — 5-15x faster than random CAP_PROP_POS_MSEC!).
    n_steps = max(1, int(math.ceil(eff_dur / step)))
    delta_t = min(0.24, max(1.0 / max(1.0, fps), eff_dur * 0.25))
    flow_w, flow_h = 256, 144

    start_frame = max(0, int(round(eff_in * fps)))
    max_frame_idx = max(start_frame + 1, (total_frames - 1) if total_frames > 0 else int(round(eff_out * fps)))

    targets: list[tuple[float, int, int]] = []
    for i in range(n_steps):
        t0 = eff_in + i * step
        t_mid = min(eff_out - 0.02, t0 + 0.5 * min(step, eff_out - t0))
        t_a = max(eff_in, t_mid - 0.5 * delta_t)
        t_b = min(eff_out - 0.01, t_a + delta_t)
        if t_b <= t_a + 0.02:
            t_a = max(eff_in, eff_out - max(0.08, delta_t))
            t_b = max(t_a + 0.03, eff_out - 0.01)
        idx_a = int(np.clip(round(t_a * fps), start_frame, max_frame_idx))
        idx_b = int(np.clip(round(t_b * fps), idx_a, max_frame_idx))
        targets.append((t_mid, idx_a, idx_b))

    needed_indices = sorted({idx for _, ia, ib in targets for idx in (ia, ib)})
    decoded: dict[int, np.ndarray] = {}
    if needed_indices:
        first_idx = needed_indices[0]
        last_idx = needed_indices[-1]
        if first_idx > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, first_idx)
        needed_set = set(needed_indices)
        cur_idx = first_idx
        while cur_idx <= last_idx:
            if cur_idx in needed_set:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                # Downsample immediately so memory stays tiny even on long 1080p clips
                decoded[cur_idx] = cv2.resize(frame, (320, 180), interpolation=cv2.INTER_AREA)
            else:
                if not cap.grab():
                    break
            cur_idx += 1
    cap.release()

    yy, xx = np.mgrid[0:flow_h, 0:flow_w].astype(np.float32)
    rx = xx - flow_w * 0.5
    ry = yy - flow_h * 0.5
    r_norm = np.sqrt(rx * rx + ry * ry) + 1e-4
    ux = rx / r_norm
    uy = ry / r_norm

    curve: list[dict[str, Any]] = []
    prev_hist: Optional[np.ndarray] = None
    prev_fire_frac: Optional[float] = None
    luma_vals: list[float] = []

    for t_mid, idx_a, idx_b in targets:
        frame_a = decoded.get(idx_a)
        if frame_a is None:
            continue
        frame_b = decoded.get(idx_b)
        if frame_b is None:
            frame_b = frame_a

        small_a = cv2.resize(frame_a, (flow_w, flow_h), interpolation=cv2.INTER_AREA)
        small_b = cv2.resize(frame_b, (flow_w, flow_h), interpolation=cv2.INTER_AREA)
        gray_a = cv2.cvtColor(small_a, cv2.COLOR_BGR2GRAY)
        gray_b = cv2.cvtColor(small_b, cv2.COLOR_BGR2GRAY)
        luma_vals.append(float(np.mean(gray_a)))

        flow = cv2.calcOpticalFlowFarneback(gray_a, gray_b, None, 0.5, 2, 13, 2, 5, 1.1, 0)
        fx = flow[..., 0]
        fy = flow[..., 1]
        mag = np.sqrt(fx * fx + fy * fy)

        # Normalize flow by elapsed dt so speed is invariant to clip FPS
        dt_eff = max(0.04, (idx_b - idx_a) / max(1.0, fps))
        mean_mag_px_s = float(np.percentile(mag, 70)) / dt_eff
        radial_out = float(np.mean(fx * ux + fy * uy)) / dt_eff
        # Forward speed proxy combines radial optical expansion + overall flow magnitude
        speed_energy = float(np.clip((0.65 * mean_mag_px_s + 0.55 * max(0.0, radial_out)) / 52.0, 0.0, 1.0))

        # Signed lateral yaw/pan flow (median horizontal sweep normalized to [-1, 1])
        med_fx_s = float(np.median(fx)) / dt_eff
        turn_signed = float(np.clip(med_fx_s / 38.0, -1.0, 1.0))
        turn_abs = abs(turn_signed)

        # Warmth, campfire flicker, and horizon openness
        warmth, sky_open, fire_frac = _compute_warmth_and_sky_metrics(small_a)
        warm_delta = abs(fire_frac - prev_fire_frac) * 18.0 if prev_fire_frac is not None else 0.0
        # Also include local warm-luma temporal change between frame_a and frame_b
        flicker_ab = float(np.mean(np.abs(small_b[:, :, 2].astype(np.float32) - small_a[:, :, 2].astype(np.float32)))) / 26.0
        flicker_e = float(np.clip(0.65 * warm_delta + (0.35 * flicker_ab if fire_frac > 0.004 else 0.0), 0.0, 1.0))
        prev_fire_frac = fire_frac

        # Visual novelty via HSV histogram Bhattacharyya distance vs previous slice
        hsv_a = cv2.cvtColor(small_a, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv_a], [0, 1], None, [16, 8], [0, 180, 0, 256])
        cv2.normalize(hist, hist, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX)
        novelty = float(cv2.compareHist(prev_hist, hist, cv2.HISTCMP_BHATTACHARYYA)) if prev_hist is not None else 0.35
        novelty = float(np.clip(novelty, 0.0, 1.0))
        prev_hist = hist

        face_count, face_luma, eye_center, smile_e = (
            _detect_faces_and_smile_proxy(frame_a) if detect_faces else (0, 0.0, 0.0, 0.0)
        )

        # Per-slice composite visual excitement score
        exc = float(
            np.clip(
                0.34 * speed_energy
                + 0.16 * turn_abs
                + 0.16 * novelty
                + 0.12 * warmth
                + 0.10 * sky_open
                + 0.12 * (min(1.0, face_count * 0.65) + 0.35 * smile_e if face_count > 0 else 0.0),
                0.0,
                1.0,
            )
        )

        curve.append(
            {
                "t_sec": round(t_mid, 2),
                "motion_speed_energy": round(speed_energy, 3),
                "turn_yaw_rate": round(turn_abs, 3),
                "turn_yaw_rate_signed": round(turn_signed, 3),
                "golden_warmth_index": round(warmth, 3),
                "flicker_energy": round(flicker_e, 3),
                "visual_novelty_score": round(novelty, 3),
                "sky_horizon_openness": round(sky_open, 3),
                "face_count": int(face_count),
                "face_luma": round(face_luma, 3),
                "eye_contact_center_score": round(eye_center, 3),
                "smile_energy_proxy": round(smile_e, 3),
                "excitement_score": round(exc, 3),
            }
        )
    if not curve:
        return {
            "video_path": str(video_path),
            "in_sec": round(eff_in, 3),
            "out_sec": round(eff_out, 3),
            "step_sec": round(step, 3),
            "frames_sampled": 0,
            "motion_speed_energy": 0.0,
            "turn_yaw_rate": 0.0,
            "turn_yaw_rate_signed_mean": 0.0,
            "golden_warmth_index": 0.0,
            "flicker_energy": 0.0,
            "sky_horizon_openness": 0.0,
            "visual_novelty_mean": 0.0,
            "face_presence_ratio": 0.0,
            "mean_smile_energy": 0.0,
            "best_peak_window_sec": [round(eff_in, 2), round(eff_out, 2)],
            "recommended_pacing_tier": "narrative_cruise",
            "recommended_cut_duration_sec": 4.5,
            "recommended_vocal_register": "warm_conversational_steady",
            "dynamic_pan_opportunity": {"recommended": False, "direction": "none", "strength": 0.0},
            "curve": [],
        }

    speeds = [c["motion_speed_energy"] for c in curve]
    turns = [c["turn_yaw_rate"] for c in curve]
    turns_s = [c["turn_yaw_rate_signed"] for c in curve]
    warmths = [c["golden_warmth_index"] for c in curve]
    flickers = [c["flicker_energy"] for c in curve]
    skies = [c["sky_horizon_openness"] for c in curve]
    novelties = [c["visual_novelty_score"] for c in curve]
    face_ratio = float(np.mean([1.0 if c["face_count"] >= 1 else 0.0 for c in curve]))
    smile_vals = [c["smile_energy_proxy"] for c in curve if c["face_count"] >= 1]
    mean_smile = float(np.mean(smile_vals)) if smile_vals else 0.0

    mean_speed = float(np.mean(speeds))
    peak_speed = float(np.max(speeds))
    mean_turn = float(np.mean(turns))
    mean_turn_s = float(np.mean(turns_s))
    mean_warmth = float(np.mean(warmths))
    mean_flicker = float(np.mean(flickers))
    mean_sky = float(np.mean(skies))
    mean_luma = float(np.mean(luma_vals)) if luma_vals else 110.0

    tier, vocal_reg, rec_cut_dur = _classify_pacing_and_vocal_register(
        mean_speed=mean_speed,
        peak_speed=peak_speed,
        mean_turn=mean_turn,
        mean_warmth=mean_warmth,
        mean_sky=mean_sky,
        face_ratio=face_ratio,
        mean_luma=mean_luma,
        mean_flicker=mean_flicker,
    )

    # Optimal peak sub-window inside [eff_in, eff_out]
    target_bins = max(1, min(len(curve), int(round(min(4.0, max(2.0, eff_dur)) / step))))
    exc_arr = np.array([c["excitement_score"] for c in curve], dtype=np.float64)
    best_i = 0
    best_avg = -1.0
    for i in range(0, len(exc_arr) - target_bins + 1):
        avg = float(np.mean(exc_arr[i : i + target_bins]))
        if avg > best_avg:
            best_avg = avg
            best_i = i
    pk_start = max(eff_in, curve[best_i]["t_sec"] - 0.5 * step)
    pk_end = min(eff_out, curve[best_i + target_bins - 1]["t_sec"] + 0.5 * step)
    if pk_end - pk_start < min(0.8, eff_dur):
        pk_start, pk_end = eff_in, eff_out

    # Dynamic virtual pan opportunity (strong consistent turn/sweep or wide scenic vista)
    pan_recommended = bool(mean_turn >= 0.30 or (mean_sky >= 0.55 and mean_speed <= 0.22 and eff_dur >= 3.5))
    if mean_turn >= 0.30:
        pan_dir = "pan_right_follow" if mean_turn_s < 0.0 else "pan_left_follow"
        pan_strength = round(min(1.0, mean_turn), 3)
    elif mean_sky >= 0.55 and mean_speed <= 0.22:
        pan_dir = "slow_horizon_drift_reveal"
        pan_strength = round(min(1.0, mean_sky * 0.65), 3)
    else:
        pan_dir = "none"
        pan_strength = 0.0

    return {
        "video_path": str(video_path),
        "in_sec": round(eff_in, 3),
        "out_sec": round(eff_out, 3),
        "step_sec": round(step, 3),
        "frames_sampled": len(curve),
        "motion_speed_energy": round(mean_speed, 4),
        "peak_motion_speed_energy": round(peak_speed, 4),
        "turn_yaw_rate": round(mean_turn, 4),
        "turn_yaw_rate_signed_mean": round(mean_turn_s, 4),
        "golden_warmth_index": round(mean_warmth, 4),
        "flicker_energy": round(mean_flicker, 4),
        "sky_horizon_openness": round(mean_sky, 4),
        "visual_novelty_mean": round(float(np.mean(novelties)), 4),
        "face_presence_ratio": round(face_ratio, 4),
        "mean_smile_energy": round(mean_smile, 4),
        "mean_luma": round(mean_luma, 1),
        "best_peak_window_sec": [round(pk_start, 2), round(pk_end, 2)],
        "recommended_pacing_tier": tier,
        "recommended_cut_duration_sec": round(rec_cut_dur, 2),
        "recommended_vocal_register": vocal_reg,
        "dynamic_pan_opportunity": {
            "recommended": pan_recommended,
            "direction": pan_dir,
            "strength": pan_strength,
        },
        "curve": curve,
    }


def _find_sibling_streams(flat_streams_dir: Path, clip_prefix: str) -> list[dict[str, Any]]:
    """Locate sibling cardinal/diagonal 360° streams for `clip_prefix` inside `flat_streams_dir`."""
    clean_pref = clip_prefix.rstrip("_")
    candidates: dict[tuple[str, str], dict[str, Any]] = {}

    for mp4 in sorted(flat_streams_dir.glob(f"{clean_pref}_*.mp4")):
        name = mp4.name
        if not name.startswith(f"{clean_pref}_"):
            continue
        stem = mp4.stem
        m = _ROLE_REGEX.search(stem)
        if not m:
            continue
        role = m.group(1).lower()
        seg_tag = m.group(2) or "00"
        aspect = (m.group(3) or "16x9").lower()
        sub_prefix = stem[: m.start()]
        # Skip deeper _subXX_ streams when caller requested base clip_prefix unless clip_prefix itself includes _subXX
        if sub_prefix != clean_pref:
            continue
        key = (role, seg_tag)
        is_stab = stem.lower().endswith("_stab")
        prev = candidates.get(key)
        # Prefer 16x9 over 9x16, and stabilized over unstabilized when matching
        score_pref = (2 if aspect == "16x9" else 1, 1 if is_stab else 0)
        if prev is None or score_pref > prev["_pref"]:
            candidates[key] = {
                "path": mp4,
                "role": role,
                "yaw": ROLE_YAW_DEGREES.get(role, 0.0),
                "seg_tag": seg_tag,
                "aspect": aspect,
                "_pref": score_pref,
            }

    out = list(candidates.values())
    out.sort(key=lambda item: (COMPASS_ROLE_ORDER.index(item["role"]) if item["role"] in COMPASS_ROLE_ORDER else 99, item["seg_tag"]))
    return out


def discover_360_action_reaction_pairs(
    flat_streams_dir: Path,
    clip_prefix: str,
    *,
    step_sec: float = 1.0,
    max_pairs: int = 6,
    min_yaw_separation_deg: float = 50.0,
    detect_faces: bool = True,
) -> list[dict[str, Any]]:
    """Scan all sibling cardinal/diagonal 360° streams and discover Action -> Reaction pairs.

    Pairs external scenic/motion/action peaks on one angle (e.g., `front_pov`, `rear_right`,
    `left_side`, `right_side`) with human rider-reaction/smile/eye-contact windows on a
    complementary angle (`>= min_yaw_separation_deg` apart) within a `[-1.5s, +3.5s]` cut window.
    When no faces are present on sibling angles, surfaces high-contrast multi-angle vista switches.
    """
    flat_streams_dir = Path(flat_streams_dir)
    if not flat_streams_dir.exists():
        return []

    siblings = _find_sibling_streams(flat_streams_dir, clip_prefix)
    if len(siblings) < 2:
        return []

    analyzed: list[dict[str, Any]] = []
    for sib in siblings:
        # Cap scan duration per sibling to 60s for snappy deterministic indexing
        info = _probe_media_info(sib["path"])
        dur = float(info["duration_sec"] or 0.0)
        if dur < 0.8:
            continue
        scan_out = min(dur, 60.0)
        vis = extract_visual_excitement_and_warmth_curve(
            sib["path"],
            in_sec=0.0,
            out_sec=scan_out,
            step_sec=step_sec,
            detect_faces=detect_faces,
        )
        if not vis["curve"]:
            continue
        analyzed.append({**sib, "duration_sec": dur, "visual": vis})

    if len(analyzed) < 2:
        return []

    pairs: list[dict[str, Any]] = []
    seen_buckets: set[tuple[str, str, int, int]] = set()

    for act_stream in analyzed:
        for react_stream in analyzed:
            if act_stream["path"] == react_stream["path"]:
                continue
            yaw_sep = _circular_yaw_distance(float(act_stream["yaw"]), float(react_stream["yaw"]))
            if yaw_sep < min_yaw_separation_deg:
                continue

            act_curve = act_stream["visual"]["curve"]
            react_curve = react_stream["visual"]["curve"]

            # Score each timestamp slice on action_stream (external motion / scenic beauty)
            # and react_stream (rider face / smile / eye-contact OR complementary vista).
            best_for_angle: list[dict[str, Any]] = []
            for a_pt in act_curve:
                a_t = float(a_pt["t_sec"])
                action_val = (
                    0.42 * float(a_pt["motion_speed_energy"])
                    + 0.22 * float(a_pt["visual_novelty_score"])
                    + 0.20 * float(a_pt["sky_horizon_openness"])
                    + 0.16 * float(a_pt["golden_warmth_index"])
                )
                is_action_peak = float(a_pt["motion_speed_energy"]) >= 0.30 or float(a_pt["visual_novelty_score"]) >= 0.35

                for r_pt in react_curve:
                    r_t = float(r_pt["t_sec"])
                    lag = r_t - a_t
                    # Classic edit reaction timing: simultaneous (-1.5s) up to +3.5s after action
                    if lag < -1.5 or lag > 3.5:
                        continue

                    r_faces = int(r_pt["face_count"])
                    r_smile = float(r_pt["smile_energy_proxy"])
                    r_eye = float(r_pt["eye_contact_center_score"])
                    r_scenic = 0.55 * float(r_pt["sky_horizon_openness"]) + 0.45 * float(r_pt["golden_warmth_index"])

                    if r_faces >= 1:
                        # Strong bonus for rider reaction shots on complementary lens!
                        reaction_val = 0.50 + 0.22 * r_smile + 0.18 * r_eye + 0.10 * float(r_pt["golden_warmth_index"])
                        if lag < -0.2:
                            pair_type = "reaction_to_action_reveal"
                        elif is_action_peak:
                            pair_type = "action_to_reaction"
                        else:
                            pair_type = "scenic_to_reaction"
                    else:
                        # Skip redundant flat-on-flat pairs unless complementary angle offers distinct vista/motion
                        if act_stream["role"] == "rear_selfie":
                            continue
                        reaction_val = 0.45 * r_scenic + 0.30 * float(r_pt["visual_novelty_score"]) + 0.25 * float(r_pt["motion_speed_energy"])
                        pair_type = "multi_angle_vista_switch"

                    # Favor classic +0.5s .. +2.0s lead-lag cut rhythm
                    timing_bonus = 0.08 if (0.0 <= lag <= 2.2) else 0.0
                    # Small boost when pairing forward external angle with rear_selfie
                    role_bonus = 0.07 if (act_stream["role"] != "rear_selfie" and react_stream["role"] == "rear_selfie") else 0.0
                    pair_score = float(np.clip(0.45 * action_val + 0.45 * reaction_val + timing_bonus + role_bonus, 0.0, 1.0))

                    if pair_score < 0.38:
                        continue

                    best_for_angle.append(
                        {
                            "clip_prefix": clip_prefix,
                            "pair_type": pair_type,
                            "pair_score": round(pair_score, 3),
                            "yaw_separation_deg": round(yaw_sep, 1),
                            "action_stream": str(act_stream["path"]),
                            "action_role": act_stream["role"],
                            "action_yaw": act_stream["yaw"],
                            "action_window_sec": [
                                round(max(0.0, a_t - 1.2), 2),
                                round(min(float(act_stream["duration_sec"]), a_t + 1.8), 2),
                            ],
                            "action_metrics": {
                                "motion_speed_energy": a_pt["motion_speed_energy"],
                                "sky_horizon_openness": a_pt["sky_horizon_openness"],
                                "golden_warmth_index": a_pt["golden_warmth_index"],
                                "visual_novelty_score": a_pt["visual_novelty_score"],
                            },
                            "reaction_stream": str(react_stream["path"]),
                            "reaction_role": react_stream["role"],
                            "reaction_yaw": react_stream["yaw"],
                            "reaction_window_sec": [
                                round(max(0.0, r_t - 1.0), 2),
                                round(min(float(react_stream["duration_sec"]), r_t + 1.8), 2),
                            ],
                            "reaction_metrics": {
                                "face_count": r_faces,
                                "smile_energy_proxy": r_pt["smile_energy_proxy"],
                                "eye_contact_center_score": r_pt["eye_contact_center_score"],
                                "golden_warmth_index": r_pt["golden_warmth_index"],
                            },
                            "lead_lag_sec": round(lag, 2),
                            "suggested_cut_plan": (
                                f"Cut {act_stream['role']} [{max(0.0, a_t - 1.2):.1f}-{min(float(act_stream['duration_sec']), a_t + 1.8):.1f}s] "
                                f"-> {react_stream['role']} [{max(0.0, r_t - 1.0):.1f}-{min(float(react_stream['duration_sec']), r_t + 1.8):.1f}s] "
                                f"({pair_type}, yaw delta {yaw_sep:.0f} deg, lag {lag:+.1f}s)"
                            ),
                            "dynamic_pan_hint": act_stream["visual"]["dynamic_pan_opportunity"],
                        }
                    )

            best_for_angle.sort(key=lambda p: p["pair_score"], reverse=True)
            for cand in best_for_angle[:2]:
                bkey = (
                    cand["action_role"],
                    cand["reaction_role"],
                    int(cand["action_window_sec"][0] // 3.0),
                    int(cand["reaction_window_sec"][0] // 3.0),
                )
                if bkey not in seen_buckets:
                    seen_buckets.add(bkey)
                    pairs.append(cand)

    pairs.sort(key=lambda p: (p["pair_type"] in {"action_to_reaction", "scenic_to_reaction"}, p["pair_score"]), reverse=True)
    return pairs[:max_pairs]


def _extract_clip_prefix_from_source(source_path: str) -> Optional[str]:
    """Infer sibling clip prefix from stabilized or flat stream filename."""
    stem = Path(source_path).stem
    stem = re.sub(r"_stab$", "", stem, flags=re.IGNORECASE)
    m = _ROLE_REGEX.search(stem)
    if not m:
        return None
    return stem[: m.start()]


def audit_edit_plan_enrichment(
    plan_path: Path,
    flat_streams_dir: Path,
    out_json_path: Optional[Path] = None,
    *,
    repo_root: Optional[Path] = None,
    extra_probe_clips: Optional[list[Path]] = None,
) -> dict[str, Any]:
    """Audit all segments in an EditPlan JSON + sibling 360° streams and emit upgrade recommendations."""
    plan_path = Path(plan_path)
    flat_streams_dir = Path(flat_streams_dir)
    root = repo_root or plan_path.resolve().parents[3]
    plan = json.loads(plan_path.read_text(encoding="utf-8"))

    segment_reports: list[dict[str, Any]] = []
    prebaked_music_hits: list[dict[str, Any]] = []
    wind_hazard_hits: list[dict[str, Any]] = []
    laughter_peak_hits: list[dict[str, Any]] = []
    pacing_mismatches: list[dict[str, Any]] = []
    action_reaction_by_prefix: dict[str, list[dict[str, Any]]] = {}
    scanned_prefixes: set[str] = set()

    for clip in plan.get("clips", []):
        seg_id = clip["segment_id"]
        src_rel = clip["source_path"]
        src_path = Path(src_rel) if Path(src_rel).is_absolute() else (root / src_rel)
        in_s = float(clip.get("in_sec", 0.0))
        out_s = float(clip.get("out_sec", in_s + 5.0))
        cur_dur = round(out_s - in_s, 3)

        if not src_path.exists():
            segment_reports.append({"segment_id": seg_id, "source_path": src_rel, "error": "missing_file"})
            continue

        aud = analyze_audio_forensics(src_path, in_sec=in_s, out_sec=out_s)
        vis = extract_visual_excitement_and_warmth_curve(src_path, in_sec=in_s, out_sec=out_s, step_sec=1.0)
        # Compact curve summary for JSON readability while retaining full aggregate + per-second peaks
        vis_compact = {k: v for k, v in vis.items() if k != "curve"}
        vis_compact["peak_second"] = max(vis["curve"], key=lambda x: x["excitement_score"]) if vis["curve"] else None

        prefix = _extract_clip_prefix_from_source(src_rel)
        sib_pairs: list[dict[str, Any]] = []
        if prefix and prefix not in scanned_prefixes:
            scanned_prefixes.add(prefix)
            sib_pairs = discover_360_action_reaction_pairs(flat_streams_dir, prefix, step_sec=1.0, max_pairs=4)
            if sib_pairs:
                action_reaction_by_prefix[prefix] = sib_pairs

        if aud["has_prebaked_music"]:
            prebaked_music_hits.append(
                {
                    "segment_id": seg_id,
                    "source_path": src_rel,
                    "current_music_cue": clip.get("music_cue"),
                    "score": aud["prebaked_music_tonality_score"],
                    "diagnostics": aud["music_diagnostics"],
                    "action": "Mute source audio bed OR drop film music_cue to eliminate double-music harmonic clash",
                }
            )
        if aud["wind_buffeting_detected"]:
            wind_hazard_hits.append(
                {
                    "segment_id": seg_id,
                    "source_path": src_rel,
                    "wind_rumble_ratio": aud["wind_rumble_ratio"],
                    "speech_band_snr_db": aud["speech_band_snr_db"],
                    "has_original_speech": bool(clip.get("has_original_speech")),
                    "action": aud["recommended_audio_action"],
                }
            )
        if aud["laughter_or_exclamation_peaks"]:
            laughter_peak_hits.append(
                {
                    "segment_id": seg_id,
                    "source_path": src_rel,
                    "peaks": aud["laughter_or_exclamation_peaks"],
                }
            )

        rec_dur = float(vis["recommended_cut_duration_sec"])
        if (vis["recommended_pacing_tier"] == "rapid_montage" and cur_dur >= 5.5) or (
            vis["recommended_pacing_tier"] == "serene_linger" and cur_dur <= 3.8
        ):
            pacing_mismatches.append(
                {
                    "segment_id": seg_id,
                    "source_path": src_rel,
                    "current_dur_sec": cur_dur,
                    "recommended_cut_duration_sec": rec_dur,
                    "recommended_pacing_tier": vis["recommended_pacing_tier"],
                    "recommended_vocal_register": vis["recommended_vocal_register"],
                    "best_peak_window_sec": vis["best_peak_window_sec"],
                }
            )

        segment_reports.append(
            {
                "segment_id": seg_id,
                "view_role": clip.get("view_role"),
                "source_path": src_rel,
                "in_sec": in_s,
                "out_sec": out_s,
                "current_duration_sec": cur_dur,
                "current_music_cue": clip.get("music_cue"),
                "current_has_original_speech": bool(clip.get("has_original_speech")),
                "current_scene_emotion": clip.get("scene_emotion"),
                "audio_forensics": aud,
                "visual_excitement": vis_compact,
                "sibling_prefix": prefix,
            }
        )

    extra_checks: list[dict[str, Any]] = []
    for p in extra_probe_clips or []:
        if p.exists():
            extra_checks.append(
                {
                    "clip": str(p),
                    "audio_forensics": analyze_audio_forensics(p),
                }
            )

    summary = {
        "schema_version": "1.0",
        "plan_path": str(plan_path),
        "total_segments_audited": len(segment_reports),
        "prebaked_music_contaminated_segments": prebaked_music_hits,
        "wind_buffeting_segments": wind_hazard_hits,
        "laughter_or_exclamation_segments": laughter_peak_hits,
        "pacing_mismatch_segments": pacing_mismatches,
        "sibling_prefixes_scanned": sorted(scanned_prefixes),
        "action_reaction_pairs_discovered": action_reaction_by_prefix,
        "extra_reference_checks": extra_checks,
        "segments": segment_reports,
    }

    if out_json_path is not None:
        out_json_path = Path(out_json_path)
        out_json_path.parent.mkdir(parents=True, exist_ok=True)
        out_json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return summary
