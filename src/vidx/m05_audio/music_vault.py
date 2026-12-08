"""Phase 5B — Real Royalty-Free Studio Music Vault, Beat/Downbeat Indexing & Multi-Movement Scoring.

Indexes real studio recordings in `assets/music_vault/` (plus any custom `.mp3`/`.wav`/`.m4a`/`.opus` files
dropped in by the creator), computes tempo (BPM), bar-1 downbeat grids, and best entry timestamps via `scipy.signal`,
and composes multi-movement crossfaded film scores with automatic fallback for headless unit tests.
"""

from __future__ import annotations

import json
import subprocess
import tempfile
import wave
from pathlib import Path
from typing import Any, Optional

import numpy as np
from pydantic import BaseModel, Field
from scipy import signal

from vidx.m05_audio.music_gen import ensure_mood_music_track

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_VAULT_DIR = REPO_ROOT / "assets" / "music_vault"
FALLBACK_LIBRARY_DIR = REPO_ROOT / "assets" / "music_library"


class VaultTrackMeta(BaseModel):
    track_id: str
    title: str
    artist: str = "Creator Vault"
    license: str = "Royalty-Free / CC"
    wav_path: str
    duration_sec: float
    bpm: float = 100.0
    best_entry_sec: float = 0.0
    peak_swell_sec: float = 15.0
    moods: list[str] = Field(default_factory=list)
    downbeats_sec: list[float] = Field(default_factory=list)


class MusicVaultCatalog(BaseModel):
    vault_dir: str
    tracks: list[VaultTrackMeta] = Field(default_factory=list)


MOOD_SYNONYMS: dict[str, list[str]] = {
    "highway_ride_pulse": ["highway_ride_pulse", "road_adventure_folk", "highway_folk_chill", "cinematic_drone_travel"],
    "forest_reality_tension": ["forest_reality_tension", "cinematic_drone_travel", "emotional_reflection", "twilight_cliff_camp"],
    "twilight_cliff_camp": ["twilight_cliff_camp", "cinematic_vista_pad", "emotional_journey", "emotional_reflection"],
    "starry_night_wonder": ["starry_night_wonder", "campfire_stories_mystery", "cinematic_vista_pad", "voiceover_bed"],
    "cinematic_vista_pad": ["cinematic_vista_pad", "starry_night_wonder", "twilight_cliff_camp", "emotional_journey"],
    "sunrise_warm_acoustic": ["sunrise_warm_acoustic", "sunrise_horizon", "highway_folk_chill", "festive_warm_chill"],
    "morning_camp_banter": ["morning_camp_banter", "sunrise_warm_acoustic", "road_adventure_folk", "festive_warm_chill"],
    "festive_warm_chill": ["festive_warm_chill", "sunrise_warm_acoustic", "morning_camp_banter", "highway_folk_chill"],
}


def _read_mono_downsampled(wav_path: Path, target_sr: int = 2400) -> tuple[np.ndarray, int, float]:
    """Fast pure-Python WAV reader + decimation to `target_sr` Hz mono float32."""
    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        n_ch = wf.getnchannels()
        n_frames = wf.getnframes()
        sampwidth = wf.getsampwidth()
        raw = wf.readframes(n_frames)

    dur = n_frames / float(max(1, sr))
    if sampwidth == 2:
        arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sampwidth == 4:
        arr = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        arr = np.frombuffer(raw, dtype=np.uint8).astype(np.float32) / 128.0 - 1.0

    if n_ch > 1:
        arr = arr.reshape(-1, n_ch).mean(axis=1)

    step = max(1, int(round(sr / float(target_sr))))
    mono = arr[::step]
    eff_sr = int(round(sr / float(step)))
    return mono, eff_sr, round(dur, 3)


def analyze_wav_beats_and_energy(wav_path: Path) -> tuple[float, float, float, float, list[float]]:
    """Return `(duration_sec, bpm, best_entry_sec, peak_swell_sec, downbeats_sec)`."""
    mono, sr, dur = _read_mono_downsampled(wav_path, target_sr=2400)
    if dur <= 1.5 or mono.size < sr:
        return dur, 100.0, 0.0, 0.0, [0.0]

    # Compute 50 Hz onset strength envelope combining bass punch (<180 Hz) and mid attack (180-1000 Hz)
    hop = max(1, sr // 50)
    env_fps = sr / float(hop)
    b_low, a_low = signal.butter(2, min(0.95, 180.0 / (sr * 0.5)), btype="low")
    low_sig = signal.lfilter(b_low, a_low, mono)

    n_env = mono.size // hop
    trimmed_full = np.abs(mono[: n_env * hop]).reshape(n_env, hop).mean(axis=1)
    trimmed_low = np.abs(low_sig[: n_env * hop]).reshape(n_env, hop).mean(axis=1)

    onset_full = np.maximum(0.0, np.diff(trimmed_full, prepend=trimmed_full[0]))
    onset_low = np.maximum(0.0, np.diff(trimmed_low, prepend=trimmed_low[0]))
    onset = onset_full * 0.55 + onset_low * 1.15

    # Autocorrelation over 72..148 BPM
    min_lag = max(2, int(round(env_fps * 60.0 / 148.0)))
    max_lag = min(onset.size // 2, int(round(env_fps * 60.0 / 72.0)))
    bpm = 100.0
    best_lag = int(round(env_fps * 0.6))
    if max_lag > min_lag + 2:
        centered = onset - onset.mean()
        ac = signal.correlate(centered, centered, mode="full")[centered.size - 1 :]
        window = ac[min_lag : max_lag + 1]
        best_lag = min_lag + int(np.argmax(window))
        bpm = round(float(60.0 * env_fps / max(1, best_lag)), 1)

    # Bar-1 downbeat grid (4-beat bars phased to strongest low-kick accent)
    beat_period_sec = 60.0 / max(40.0, bpm)
    bar_period_sec = beat_period_sec * 4.0
    n_phase_steps = 16
    best_phase = 0.0
    best_score = -1.0
    for p_idx in range(n_phase_steps):
        cand_phase = (p_idx / float(n_phase_steps)) * bar_period_sec
        times = np.arange(cand_phase, dur - 0.1, bar_period_sec)
        idxs = np.clip((times * env_fps).astype(int), 0, onset.size - 1)
        score = float(onset[idxs].mean()) if idxs.size else 0.0
        if score > best_score:
            best_score = score
            best_phase = cand_phase

    downbeats = [round(float(t), 3) for t in np.arange(best_phase, dur - 0.05, bar_period_sec)]
    if not downbeats:
        downbeats = [0.0]

    # 1-second RMS energy curve to skip dead intros and locate climax swell
    sec_hop = max(1, int(round(env_fps)))
    n_sec = max(1, trimmed_full.size // sec_hop)
    rms_1s = trimmed_full[: n_sec * sec_hop].reshape(n_sec, sec_hop).mean(axis=1)
    peak_rms = float(rms_1s.max()) if rms_1s.size else 0.01
    peak_swell_sec = round(float(int(np.argmax(rms_1s))), 2)

    # Best entry: first downbeat at or after audio reaches >=22% of peak RMS (within first 18s)
    active_secs = np.where(rms_1s >= peak_rms * 0.22)[0]
    raw_entry = float(active_secs[0]) if active_secs.size else 0.0
    raw_entry = min(raw_entry, min(14.0, dur * 0.2))
    snapped_candidates = [d for d in downbeats if d >= max(0.0, raw_entry - 0.5)]
    best_entry_sec = round(snapped_candidates[0] if snapped_candidates else 0.0, 3)

    return dur, bpm, best_entry_sec, peak_swell_sec, downbeats


def index_music_vault(vault_dir: Path = DEFAULT_VAULT_DIR, *, force_reindex: bool = False) -> MusicVaultCatalog:
    """Scan and index all royalty-free tracks in `vault_dir` (transcoding new `.mp3`/`.opus`/`.m4a` drops automatically)."""
    vault_dir.mkdir(parents=True, exist_ok=True)
    catalog_json = vault_dir / "music_catalog.json"

    # Auto-ingest any user-dropped compressed audio files into 48 kHz WAVs
    for ext in ("*.mp3", "*.m4a", "*.opus", "*.oga", "*.ogg", "*.flac"):
        for src_audio in sorted(vault_dir.glob(ext)):
            target_wav = vault_dir / f"{src_audio.stem}.wav"
            if not target_wav.exists():
                subprocess.run(
                    ["ffmpeg", "-y", "-i", str(src_audio), "-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le", str(target_wav)],
                    check=True,
                    capture_output=True,
                )

    wav_files = sorted(vault_dir.glob("*.wav"))
    if catalog_json.exists() and not force_reindex:
        try:
            existing = MusicVaultCatalog.model_validate_json(catalog_json.read_text(encoding="utf-8"))
            indexed_names = {Path(t.wav_path).name for t in existing.tracks if Path(t.wav_path).exists()}
            if indexed_names == {w.name for w in wav_files} and existing.tracks:
                return existing
        except Exception:
            pass

    license_map: dict[str, dict[str, Any]] = {}
    lic_path = vault_dir / "LICENSES.json"
    if lic_path.exists():
        try:
            for item in json.loads(lic_path.read_text(encoding="utf-8")):
                license_map[item.get("track_id", "")] = item
        except Exception:
            pass

    tracks: list[VaultTrackMeta] = []
    for wav_p in wav_files:
        tid = wav_p.stem
        info = license_map.get(tid, {})
        dur, bpm, entry_s, swell_s, dbeats = analyze_wav_beats_and_energy(wav_p)
        moods = list(info.get("moods") or [])
        if not moods:
            low = tid.lower()
            if any(k in low for k in ("folk", "acoustic", "morning", "chill", "guitar")):
                moods = ["sunrise_warm_acoustic", "morning_camp_banter", "festive_warm_chill"]
            elif any(k in low for k in ("star", "ambient", "night", "piano", "cello", "sun")):
                moods = ["starry_night_wonder", "cinematic_vista_pad", "twilight_cliff_camp"]
            else:
                moods = ["highway_ride_pulse", "road_adventure_folk"]

        tracks.append(
            VaultTrackMeta(
                track_id=tid,
                title=info.get("title", tid.replace("_", " ").title()),
                artist=info.get("artist", "Creator Vault"),
                license=info.get("license", "Royalty-Free / CC"),
                wav_path=str(wav_p.resolve()),
                duration_sec=dur,
                bpm=bpm,
                best_entry_sec=entry_s,
                peak_swell_sec=swell_s,
                moods=moods,
                downbeats_sec=dbeats,
            )
        )

    cat = MusicVaultCatalog(vault_dir=str(vault_dir.resolve()), tracks=tracks)
    if tracks:
        catalog_json.write_text(cat.model_dump_json(indent=2), encoding="utf-8")
    return cat


def select_track_for_mood(
    mood: str,
    catalog: MusicVaultCatalog,
    *,
    exclude_ids: Optional[set[str]] = None,
) -> Optional[VaultTrackMeta]:
    """Select the strongest real studio track matching `mood`, avoiding duplicates across adjacent movements."""
    if not catalog.tracks:
        return None
    avoid = exclude_ids or set()
    targets = MOOD_SYNONYMS.get(mood, [mood])

    scored: list[tuple[int, float, VaultTrackMeta]] = []
    for tr in catalog.tracks:
        if not Path(tr.wav_path).exists():
            continue
        penalty = -50 if tr.track_id in avoid else 0
        match_score = 0
        for rank, tag in enumerate(targets):
            if tag in tr.moods:
                match_score += max(4, 18 - rank * 4)
        scored.append((match_score + penalty, tr.duration_sec, tr))

    if not scored:
        return None
    scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
    return scored[0][2]


def snap_to_nearest_downbeat(t_sec: float, downbeats_sec: list[float], *, max_shift_sec: float = 0.30) -> float:
    """Snap a cut/transition timestamp to the closest bar-1 downbeat if within `max_shift_sec`."""
    if not downbeats_sec:
        return round(t_sec, 3)
    nearest = min(downbeats_sec, key=lambda d: abs(d - t_sec))
    if abs(nearest - t_sec) <= max_shift_sec:
        return round(nearest, 3)
    return round(t_sec, 3)


def _prepare_movement_segment(
    track: VaultTrackMeta,
    target_dur_sec: float,
    out_seg_wav: Path,
) -> None:
    """Extract `target_dur_sec` starting from `track.best_entry_sec`, looping seamlessly with crossfades if needed."""
    src_wav = Path(track.wav_path)
    usable_single = max(4.0, track.duration_sec - track.best_entry_sec - 1.0)
    if usable_single >= target_dur_sec:
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-ss",
                f"{track.best_entry_sec:.3f}",
                "-t",
                f"{target_dur_sec:.3f}",
                "-i",
                str(src_wav),
                "-af",
                "aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo,loudnorm=I=-16.0:TP=-2.0:LRA=11.0",
                "-ar",
                "48000",
                "-ac",
                "2",
                "-c:a",
                "pcm_s16le",
                str(out_seg_wav),
            ],
            check=True,
            capture_output=True,
        )
        return

    # Loop cleanly via 2.0s acrossfade if a movement exceeds single track length
    xf = 2.0
    n_loops = int(target_dur_sec // max(5.0, usable_single - xf)) + 2
    with tempfile.TemporaryDirectory() as tmpdir:
        chunk_wav = Path(tmpdir) / "chunk.wav"
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-ss",
                f"{track.best_entry_sec:.3f}",
                "-t",
                f"{usable_single:.3f}",
                "-i",
                str(src_wav),
                "-ar",
                "48000",
                "-ac",
                "2",
                "-c:a",
                "pcm_s16le",
                str(chunk_wav),
            ],
            check=True,
            capture_output=True,
        )
        inputs: list[str] = []
        for _ in range(n_loops):
            inputs.extend(["-i", str(chunk_wav)])
        cur_lbl = "[0:a]"
        fc_parts: list[str] = []
        for idx in range(1, n_loops):
            nxt = f"[lp{idx}]"
            fc_parts.append(f"{cur_lbl}[{idx}:a]acrossfade=d={xf:.2f}:c1=qsin:c2=qsin{nxt}")
            cur_lbl = nxt
        fc_parts.append(
            f"{cur_lbl}atrim=0:{target_dur_sec:.3f},asetpts=PTS-STARTPTS,"
            "loudnorm=I=-16.0:TP=-2.0:LRA=11.0[outa]"
        )
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                *inputs,
                "-filter_complex",
                ";".join(fc_parts),
                "-map",
                "[outa]",
                "-ar",
                "48000",
                "-ac",
                "2",
                "-c:a",
                "pcm_s16le",
                str(out_seg_wav),
            ],
            check=True,
            capture_output=True,
        )


def build_real_multi_movement_score(
    out_wav: Path,
    movements: list[tuple[str, float]],
    *,
    vault_dir: Path = DEFAULT_VAULT_DIR,
    crossfade_sec: float = 2.8,
) -> tuple[Path, list[dict[str, Any]]]:
    """Compose a multi-movement studio soundtrack across `(mood, duration_sec)` chapters.

    Returns `(out_wav, movement_manifest)` detailing exact artist, track, BPM, and timeline range.
    Automatically falls back to procedural `ensure_mood_music_track` if `vault_dir` has no tracks (e.g. CI).
    """
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    catalog = index_music_vault(vault_dir)
    active_movements = [(m, max(8.0, float(d))) for m, d in movements if d > 0.5]
    if not active_movements:
        active_movements = [("highway_ride_pulse", 60.0)]

    used_ids: set[str] = set()
    manifest: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        seg_paths: list[Path] = []
        cursor = 0.0

        for idx, (mood, dur) in enumerate(active_movements):
            pad_extra = crossfade_sec if idx < len(active_movements) - 1 else 4.0
            seg_len = dur + pad_extra
            seg_out = tmp / f"mov_{idx:02d}.wav"

            chosen = select_track_for_mood(mood, catalog, exclude_ids=used_ids)
            if chosen is not None:
                used_ids.add(chosen.track_id)
                _prepare_movement_segment(chosen, seg_len, seg_out)
                manifest.append(
                    {
                        "movement": idx + 1,
                        "mood": mood,
                        "start_sec": round(cursor, 2),
                        "end_sec": round(cursor + dur, 2),
                        "track_id": chosen.track_id,
                        "title": chosen.title,
                        "artist": chosen.artist,
                        "license": chosen.license,
                        "bpm": chosen.bpm,
                    }
                )
            else:
                fb_wav, fb_bpm = ensure_mood_music_track(FALLBACK_LIBRARY_DIR, mood=mood, duration_sec=seg_len)
                subprocess.run(
                    ["ffmpeg", "-y", "-t", f"{seg_len:.3f}", "-i", str(fb_wav), "-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le", str(seg_out)],
                    check=True,
                    capture_output=True,
                )
                manifest.append(
                    {
                        "movement": idx + 1,
                        "mood": mood,
                        "start_sec": round(cursor, 2),
                        "end_sec": round(cursor + dur, 2),
                        "track_id": f"procedural_{mood}",
                        "title": mood,
                        "artist": "VidX Synth Fallback",
                        "license": "CC0",
                        "bpm": fb_bpm,
                    }
                )

            seg_paths.append(seg_out)
            cursor += dur

        if len(seg_paths) == 1:
            subprocess.run(["ffmpeg", "-y", "-i", str(seg_paths[0]), "-c:a", "pcm_s16le", str(out_wav)], check=True, capture_output=True)
        else:
            inputs: list[str] = []
            for p in seg_paths:
                inputs.extend(["-i", str(p)])
            cur_lbl = "[0:a]"
            fc_parts: list[str] = []
            for idx in range(1, len(seg_paths)):
                nxt = f"[mx{idx}]" if idx < len(seg_paths) - 1 else "[outa]"
                fc_parts.append(f"{cur_lbl}[{idx}:a]acrossfade=d={crossfade_sec:.2f}:c1=qsin:c2=qsin{nxt}")
                cur_lbl = nxt
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    *inputs,
                    "-filter_complex",
                    ";".join(fc_parts),
                    "-map",
                    "[outa]",
                    "-ar",
                    "48000",
                    "-ac",
                    "2",
                    "-c:a",
                    "pcm_s16le",
                    str(out_wav),
                ],
                check=True,
                capture_output=True,
            )

    return out_wav, manifest
