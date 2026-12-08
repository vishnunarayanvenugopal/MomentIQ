"""Mood-Matched Copyright-Free Background Audio Engine + Beat Grid Extractor.

Automatically selects and synthesizes (or loads from `assets/music_library/<mood>.*`)
the right background music texture and tempo for the scene & audio context:
- `conversational_lofi` (86 BPM): Warm soft rhodes/sub groove with scooped vocal midrange
  (400Hz-3kHz clear) so real human conversations sit crisp and intelligible on top!
- `festive_warm_chill` (96 BPM): Bright warm harmonic chimes/chords for night plazas, malls, food, & friends.
- `highway_ride_pulse` (108 BPM): Driving synthwave/indie kick & bass pulse for riding & action Reels.
- `cinematic_vista_pad` (76 BPM): Deep atmospheric strings/pad for dawn, mountains, & emotional reveals.
"""

from __future__ import annotations

import wave
from pathlib import Path
from typing import Literal

import numpy as np

MusicMood = Literal[
    "conversational_lofi",
    "festive_warm_chill",
    "highway_ride_pulse",
    "cinematic_vista_pad",
]

MOOD_BPM: dict[str, float] = {
    "conversational_lofi": 86.0,
    "festive_warm_chill": 96.0,
    "highway_ride_pulse": 108.0,
    "cinematic_vista_pad": 76.0,
}


def select_matching_music_mood(
    *,
    has_conversation: bool,
    environment_tags: list[str],
    storyline_text: str = "",
) -> tuple[MusicMood, float]:
    """Pick the best-matching background music mood & BPM from visual/audio context."""
    joined = (" ".join(environment_tags) + " " + storyline_text).lower()
    if has_conversation:
        return "conversational_lofi", MOOD_BPM["conversational_lofi"]
    if any(k in joined for k in ("christmas", "mall", "festiv", "market", "plaza", "cafe", "night", "friend")):
        return "festive_warm_chill", MOOD_BPM["festive_warm_chill"]
    if any(k in joined for k in ("mountain", "sunset", "sunrise", "calm", "peaceful", "scenic")):
        return "cinematic_vista_pad", MOOD_BPM["cinematic_vista_pad"]
    return "highway_ride_pulse", MOOD_BPM["highway_ride_pulse"]


def ensure_mood_music_track(
    music_dir: Path,
    mood: MusicMood = "highway_ride_pulse",
    duration_sec: float = 60.0,
) -> tuple[Path, float]:
    """Load user's custom `<mood>.mp3/.wav` if present in music_dir; else synthesize matching mood WAV."""
    music_dir.mkdir(parents=True, exist_ok=True)
    bpm = MOOD_BPM.get(mood, 108.0)

    # Prefer user-provided custom licensed track matching this mood if dropped into assets/music_library/
    for ext in (".mp3", ".wav", ".m4a"):
        custom = music_dir / f"custom_{mood}{ext}"
        if custom.exists() and custom.stat().st_size > 50_000:
            return custom, bpm

    out_wav = music_dir / f"{mood}_{int(bpm)}bpm.wav"
    if out_wav.exists() and out_wav.stat().st_size > 100_000:
        with wave.open(str(out_wav), "rb") as wf:
            existing_dur = wf.getnframes() / float(wf.getframerate() or 48000)
        if existing_dur >= duration_sec - 0.5:
            return out_wav, bpm

    sr = 48000
    n_samples = int(duration_sec * sr)
    t = np.linspace(0.0, duration_sec, n_samples, endpoint=False)
    beat_period = 60.0 / bpm
    bar_period = beat_period * 4.0

    if mood == "conversational_lofi":
        # Warm low-mid mellow jazz/lofi chords (Dm7 -> G7 -> Cmaj7 -> Am7), keeping 1-3kHz vocal band super clean
        chords = [
            (73.42, 146.83, 174.61, 220.00),
            (98.00, 146.83, 196.00, 246.94),
            (65.41, 130.81, 164.81, 196.00),
            (110.00, 164.81, 196.00, 261.63),
        ]
        kick_gain, hat_gain, chime_gain = 0.24, 0.018, 0.0
    elif mood == "festive_warm_chill":
        # Uplifting major/warm festive progression (C -> G -> Am -> F) + gentle bell shimmer
        chords = [
            (130.81, 261.63, 329.63, 392.00),
            (98.00, 196.00, 246.94, 392.00),
            (110.00, 220.00, 261.63, 329.63),
            (87.31, 174.61, 220.00, 349.23),
        ]
        kick_gain, hat_gain, chime_gain = 0.26, 0.022, 0.10
    elif mood == "cinematic_vista_pad":
        chords = [
            (65.41, 130.81, 196.00, 293.66),
            (87.31, 174.61, 261.63, 329.63),
            (110.00, 220.00, 329.63, 392.00),
            (98.00, 196.00, 293.66, 392.00),
        ]
        kick_gain, hat_gain, chime_gain = 0.14, 0.008, 0.04
    else:  # highway_ride_pulse
        chords = [
            (110.00, 220.00, 261.63, 329.63),
            (87.31, 174.61, 220.00, 261.63),
            (130.81, 261.63, 329.63, 392.00),
            (98.00, 196.00, 246.94, 293.66),
        ]
        kick_gain, hat_gain, chime_gain = 0.42, 0.035, 0.03

    pad_l = np.zeros(n_samples, dtype=np.float64)
    pad_r = np.zeros(n_samples, dtype=np.float64)
    bar_idx = (t // bar_period).astype(int) % 4
    bar_phase = (t % bar_period) / bar_period
    env_bar = np.sin(np.pi * np.clip(bar_phase, 0.0, 1.0)) ** 0.35

    beat_phase = t % beat_period
    chime_env = np.exp(-beat_phase * 7.5)

    for idx, freqs in enumerate(chords):
        mask = bar_idx == idx
        tm = t[mask]
        em = env_bar[mask]
        ce = chime_env[mask]
        bass, f1, f2, f3 = freqs
        chime = chime_gain * ce * np.sin(2 * np.pi * (f3 * 2.0) * tm)
        pad_l[mask] = (
            0.30 * np.sin(2 * np.pi * bass * tm)
            + 0.18 * np.sin(2 * np.pi * (f1 * 0.998) * tm)
            + 0.14 * np.sin(2 * np.pi * f2 * tm)
            + 0.10 * np.sin(2 * np.pi * (f3 * 1.002) * tm)
        ) * em + chime
        pad_r[mask] = (
            0.30 * np.sin(2 * np.pi * bass * tm)
            + 0.18 * np.sin(2 * np.pi * (f1 * 1.002) * tm)
            + 0.14 * np.sin(2 * np.pi * f2 * tm)
            + 0.10 * np.sin(2 * np.pi * (f3 * 0.998) * tm)
        ) * em + chime * 0.85

    kick_env = np.exp(-beat_phase * 16.0)
    kick_freq = 50.0 + 70.0 * np.exp(-beat_phase * 28.0)
    kick = kick_gain * kick_env * np.sin(2 * np.pi * kick_freq * beat_phase)

    eighth_phase = t % (beat_period / 2.0)
    hat_noise = np.random.default_rng(42).normal(0.0, 1.0, n_samples)
    hat = hat_gain * np.exp(-eighth_phase * 45.0) * hat_noise

    left = np.clip((pad_l + kick + hat) * 0.55, -0.95, 0.95)
    right = np.clip((pad_r + kick + hat * 0.85) * 0.55, -0.95, 0.95)

    stereo = np.empty((n_samples, 2), dtype=np.int16)
    stereo[:, 0] = (left * 32767).astype(np.int16)
    stereo[:, 1] = (right * 32767).astype(np.int16)

    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(stereo.tobytes())
    return out_wav, bpm


def ensure_default_music_track(output_wav: Path, duration_sec: float = 60.0, bpm: float = 108.0) -> Path:
    """Backward-compatible wrapper."""
    track, _ = ensure_mood_music_track(output_wav.parent, mood="highway_ride_pulse", duration_sec=duration_sec)
    if track != output_wav and not output_wav.exists():
        output_wav.write_bytes(track.read_bytes())
        return output_wav
    return track


def compute_beat_grid(bpm: float = 108.0, max_sec: float = 120.0) -> dict[str, list[float]]:
    beat_dur = 60.0 / bpm
    beats = [round(i * beat_dur, 3) for i in range(int(max_sec / beat_dur) + 1)]
    downbeats = [round(i * beat_dur * 4, 3) for i in range(int(max_sec / (beat_dur * 4)) + 1)]
    half_bars = [round(i * beat_dur * 2, 3) for i in range(int(max_sec / (beat_dur * 2)) + 1)]
    return {"beats": beats, "half_bars": half_bars, "downbeats": downbeats}
