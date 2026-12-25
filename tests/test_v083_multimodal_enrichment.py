"""Unit tests for Phase 3D deterministic multimodal enrichment pipeline (v0.8.3)."""

from __future__ import annotations

import math
import subprocess
import wave
from pathlib import Path

import cv2
import numpy as np
import pytest

from vidx.m03_intel.multimodal_enrichment import (
    analyze_audio_forensics,
    discover_360_action_reaction_pairs,
    extract_visual_excitement_and_warmth_curve,
)


def _write_wav(path: Path, samples: np.ndarray, sr: int = 16000) -> Path:
    clipped = np.clip(samples, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return path


def _write_synthetic_video(path: Path, frames_bgr: list[np.ndarray], fps: float = 15.0) -> Path:
    h, w = frames_bgr[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (w, h))
    for fr in frames_bgr:
        writer.write(fr)
    writer.release()
    return path


def test_audio_forensics_detects_prebaked_synth_music(tmp_path: Path) -> None:
    sr = 16000
    dur = 8.0
    t = np.linspace(0.0, dur, int(sr * dur), endpoint=False)
    # Sustained C-major + G harmonic synth pad with gentle 120 BPM (2 Hz) pulse
    chord = (
        0.22 * np.sin(2 * math.pi * 261.63 * t)
        + 0.20 * np.sin(2 * math.pi * 329.63 * t)
        + 0.18 * np.sin(2 * math.pi * 392.00 * t)
        + 0.14 * np.sin(2 * math.pi * 523.25 * t)
        + 0.10 * np.sin(2 * math.pi * 783.99 * t)
    )
    pulse = 0.72 + 0.28 * np.sin(2 * math.pi * 2.0 * t)
    wav = _write_wav(tmp_path / "synth_music.wav", chord * pulse, sr=sr)

    res = analyze_audio_forensics(wav)
    assert res["has_audio"] is True
    assert res["has_prebaked_music"] is True
    assert res["prebaked_music_tonality_score"] >= 0.48
    assert res["wind_buffeting_detected"] is False
    assert "clash" in res["recommended_audio_action"]


def test_audio_forensics_detects_wind_buffeting_not_music(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    sr = 16000
    dur = 6.0
    # Low-frequency <160 Hz wind rumble + gentle broadband hiss
    raw = rng.normal(0.0, 1.0, int(sr * dur))
    t = np.linspace(0.0, dur, int(sr * dur), endpoint=False)
    kernel = np.hanning(321)
    kernel /= kernel.sum()
    low_rumble = np.convolve(raw, kernel, mode="same") * 3.8
    wind = low_rumble + 0.04 * raw
    wav = _write_wav(tmp_path / "wind.wav", wind / (np.max(np.abs(wind)) + 1e-6) * 0.65, sr=sr)

    res = analyze_audio_forensics(wav)
    assert res["has_audio"] is True
    assert res["wind_rumble_ratio"] >= 0.35
    assert res["wind_buffeting_detected"] is True
    assert res["has_prebaked_music"] is False


def test_audio_forensics_speech_valleys_and_laughter_peaks(tmp_path: Path) -> None:
    sr = 16000
    dur = 7.0
    t = np.linspace(0.0, dur, int(sr * dur), endpoint=False)
    y = np.random.default_rng(7).normal(0.0, 0.004, t.size)

    def _add_speech_glide(s: float, e: float, f0_start: float, f0_end: float, amp: float = 0.22) -> None:
        mask = (t >= s) & (t < e)
        tt = t[mask] - s
        d = max(1e-3, e - s)
        f_inst = f0_start + (f0_end - f0_start) * (tt / d)
        phase = 2 * math.pi * np.cumsum(f_inst) / sr
        env = np.sin(math.pi * tt / d) ** 0.5
        y[mask] += amp * env * (0.6 * np.sin(phase) + 0.35 * np.sin(2.5 * phase) + 0.2 * np.sin(4.1 * phase))

    # Conversational utterances separated by clear breath pauses
    _add_speech_glide(0.3, 1.5, 130, 220, 0.16)
    # Pause at ~1.5 - 2.4s
    _add_speech_glide(2.4, 3.6, 210, 145, 0.15)
    # Pause at ~3.6 - 4.4s
    # Rhythmic high-energy laughter burst around 4.5 - 5.6s
    for k in range(5):
        _add_speech_glide(4.5 + k * 0.20, 4.65 + k * 0.20, 380 + k * 25, 290, 0.55)
    _add_speech_glide(6.0, 6.7, 150, 185, 0.14)

    wav = _write_wav(tmp_path / "speech_laugh.wav", y, sr=sr)
    res = analyze_audio_forensics(wav)
    assert res["has_prebaked_music"] is False
    assert res["speech_band_snr_db"] >= 14.0
    assert len(res["clean_breath_cut_points_sec"]) >= 1
    assert len(res["laughter_or_exclamation_peaks"]) >= 1
    assert any(4.2 <= p["t_sec"] <= 5.9 for p in res["laughter_or_exclamation_peaks"])


def test_audio_forensics_missing_and_silent_video(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        analyze_audio_forensics(tmp_path / "does_not_exist.wav")

    # Create silent video (no audio track)
    frames = [np.full((120, 160, 3), 80, dtype=np.uint8) for _ in range(15)]
    vid = _write_synthetic_video(tmp_path / "silent.mp4", frames, fps=15.0)
    res = analyze_audio_forensics(vid)
    assert res["has_audio"] is False
    assert res["has_prebaked_music"] is False


def test_audio_forensics_catches_real_cd53eb3cc2_if_present() -> None:
    clip = Path("projects/full_bike_trip_film/01_flat_streams/fs_a_cd53eb3cc2_front_right_s00_16x9.mp4")
    if not clip.exists():
        pytest.skip("Real trip fixture not available")
    res = analyze_audio_forensics(clip)
    assert res["has_prebaked_music"] is True
    assert res["prebaked_music_tonality_score"] >= 0.55


def test_visual_excitement_rapid_vs_serene_and_turn_rate(tmp_path: Path) -> None:
    w, h, fps = 320, 180, 15.0
    n_frames = 60  # 4 seconds

    # 1. Fast radial-expanding high-contrast stripes -> rapid_montage
    rapid_frames: list[np.ndarray] = []
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx, cy = w * 0.5, h * 0.5
    rr = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    for i in range(n_frames):
        pat = (np.sin((rr - i * 3.5) * 0.22) * 120.0 + 128.0).astype(np.uint8)
        fr = np.stack([pat, pat, pat], axis=-1)
        rapid_frames.append(fr)
    rapid_vid = _write_synthetic_video(tmp_path / "rapid.mp4", rapid_frames, fps=fps)

    # 2. Static warm golden-hour horizon -> serene_linger & high warmth
    serene_frames: list[np.ndarray] = []
    base = np.zeros((h, w, 3), dtype=np.uint8)
    # Bright smooth golden-amber upper sky (BGR)
    base[: h // 2, :] = (70, 180, 245)
    # Darker warm earth lower half
    base[h // 2 :, :] = (25, 65, 95)
    for _ in range(n_frames):
        serene_frames.append(base.copy())
    serene_vid = _write_synthetic_video(tmp_path / "serene.mp4", serene_frames, fps=fps)

    # 3. Horizontal panning textured stripes -> elevated turn_yaw_rate
    pan_frames: list[np.ndarray] = []
    for i in range(n_frames):
        pat = (np.sin((xx - i * 7.0) * 0.16) * 110.0 + 128.0).astype(np.uint8)
        # Add subtle vertical texture for clean optical flow aperture
        pat_y = (np.cos(yy * 0.11) * 40.0).astype(np.float32)
        val = np.clip(pat.astype(np.float32) + pat_y, 0, 255).astype(np.uint8)
        pan_frames.append(np.stack([val, val, val], axis=-1))
    pan_vid = _write_synthetic_video(tmp_path / "pan.mp4", pan_frames, fps=fps)

    r_res = extract_visual_excitement_and_warmth_curve(rapid_vid, in_sec=0.5, out_sec=3.5, step_sec=1.0, detect_faces=False)
    s_res = extract_visual_excitement_and_warmth_curve(serene_vid, in_sec=0.0, out_sec=4.0, step_sec=1.0, detect_faces=False)
    p_res = extract_visual_excitement_and_warmth_curve(pan_vid, in_sec=0.0, out_sec=4.0, step_sec=1.0, detect_faces=False)

    assert r_res["motion_speed_energy"] > s_res["motion_speed_energy"] + 0.30
    assert r_res["recommended_pacing_tier"] == "rapid_montage"
    assert 0.5 <= r_res["best_peak_window_sec"][0] < r_res["best_peak_window_sec"][1] <= 3.5

    assert s_res["golden_warmth_index"] > 0.55
    assert s_res["recommended_pacing_tier"] == "serene_linger"
    assert p_res["turn_yaw_rate"] >= 0.35
    assert p_res["dynamic_pan_opportunity"]["recommended"] is True


def test_discover_360_action_reaction_pairs_synthetic(tmp_path: Path) -> None:
    w, h, fps = 320, 180, 10.0
    n_frames = 60  # 6 seconds

    # Action front_pov: energetic radial motion burst during t=1.5..3.5s
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    rr = np.sqrt((xx - w / 2) ** 2 + (yy - h / 2) ** 2)
    front_frames: list[np.ndarray] = []
    for i in range(n_frames):
        t = i / fps
        if 1.5 <= t <= 3.5:
            pat = (np.sin((rr - i * 9.0) * 0.25) * 115.0 + 128.0).astype(np.uint8)
            fr = np.stack([pat, np.clip(pat + 20, 0, 255).astype(np.uint8), pat], axis=-1)
        else:
            fr = np.full((h, w, 3), (120, 150, 180), dtype=np.uint8)
            fr[: h // 2, :] = (220, 210, 180)
        front_frames.append(fr)
    _write_synthetic_video(tmp_path / "trip_test_001_front_pov_16x9.mp4", front_frames, fps=fps)

    # Complementary right_side: warm golden-hour open vista
    side_frames: list[np.ndarray] = []
    for i in range(n_frames):
        fr = np.zeros((h, w, 3), dtype=np.uint8)
        fr[: h // 2, :] = (65, 195, 250)
        fr[h // 2 :, :] = (40, 105, 60)
        # Gentle horizon shift
        shift = int(i * 1.2) % 40
        cv2.circle(fr, (80 + shift, 50), 18, (180, 240, 255), -1)
        side_frames.append(fr)
    _write_synthetic_video(tmp_path / "trip_test_001_right_side_16x9.mp4", side_frames, fps=fps)

    # Complementary rear_selfie: warm face-colored oval visible (exercises fallback/Vision face path cleanly)
    rear_frames: list[np.ndarray] = []
    for i in range(n_frames):
        fr = np.full((h, w, 3), (60, 75, 95), dtype=np.uint8)
        # Skin-toned oval in BGR (Y~150, Cr~152, Cb~105)
        cv2.ellipse(fr, (w // 2, int(h * 0.45)), (34, 44), 0, 0, 360, (125, 158, 210), -1)
        rear_frames.append(fr)
    _write_synthetic_video(tmp_path / "trip_test_001_rear_selfie_16x9.mp4", rear_frames, fps=fps)

    pairs = discover_360_action_reaction_pairs(tmp_path, "trip_test_001", step_sec=1.0, max_pairs=5, detect_faces=True)
    assert len(pairs) >= 1
    assert all(p["yaw_separation_deg"] >= 50.0 for p in pairs)
    assert all(-1.5 <= p["lead_lag_sec"] <= 3.5 for p in pairs)
    assert all(p["action_role"] != p["reaction_role"] for p in pairs)

    # Missing or single-angle prefix returns empty list
    assert discover_360_action_reaction_pairs(tmp_path, "nonexistent_prefix") == []
