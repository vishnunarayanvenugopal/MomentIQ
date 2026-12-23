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
"""

from __future__ import annotations

import json
import re
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Optional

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
) -> list[CaptionCue]:
    """Split a spoken sentence into short 3-5 word timed kinetic cues tightly synced to speech cadence."""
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
    return cues


def measure_loudness(audio_path: Path, target_lufs: float = -14.0) -> dict[str, float]:
    """Pass 1 of EBU R128 loudnorm: measure integrated LUFS, true peak, LRA, and threshold."""
    cmd = [
        "ffmpeg",
        "-i",
        str(audio_path),
        "-af",
        f"loudnorm=I={target_lufs}:TP=-2.2:LRA=11:print_format=json",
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


def _build_dynamic_vault_music_bed(plan: EditPlan, total_dur: float, tmp: Path) -> Optional[Path]:
    """Assemble a multi-movement studio soundtrack from `assets/music_vault/` + `off` diegetic tension pockets."""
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

    seg_paths: list[Path] = []
    for idx, (cue_raw, m_dur) in enumerate(movements):
        seg_out = tmp / f"mus_mov_{idx:03d}.wav"
        if cue_raw in {"off", "none", "silence", "diegetic_only"}:
            _make_silence(seg_out, m_dur)
            seg_paths.append(seg_out)
            continue

        use_swell = cue_raw.startswith("swell:")
        tid = cue_raw.split(":", 1)[1] if use_swell else cue_raw
        tr_meta = catalog.get(tid, {})
        wav_p = Path(tr_meta.get("wav_path", str(vault_dir / f"{tid}.wav")))
        if not wav_p.exists() and plan.music_track_path and Path(plan.music_track_path).exists():
            wav_p = Path(plan.music_track_path)
        if not wav_p.exists():
            _make_silence(seg_out, m_dur)
            seg_paths.append(seg_out)
            continue

        tr_dur = float(tr_meta.get("duration_sec", 140.0) or 140.0)
        if use_swell:
            entry = max(0.0, float(tr_meta.get("peak_swell_sec", 60.0)) - min(8.0, m_dur * 0.25))
        else:
            entry = float(tr_meta.get("best_entry_sec", 4.0) or 4.0)
        if entry + 8.0 >= tr_dur:
            entry = 0.0

        fi = min(0.85, m_dur * 0.22)
        fo = min(1.05, m_dur * 0.25)
        fo_st = max(0.0, m_dur - fo)
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-stream_loop",
                "-1",
                "-ss",
                f"{entry:.3f}",
                "-t",
                f"{m_dur:.3f}",
                "-i",
                str(wav_p),
                "-af",
                f"aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo,"
                f"afade=t=in:st=0:d={fi:.3f},afade=t=out:st={fo_st:.3f}:d={fo:.3f}",
                "-ar",
                "48000",
                "-ac",
                "2",
                "-c:a",
                "pcm_s16le",
                str(seg_out),
            ],
            check=True,
            capture_output=True,
        )
        seg_paths.append(seg_out)

    if not seg_paths:
        return None
    mlist = tmp / "mus_mov_concat.txt"
    mlist.write_text("\n".join(f"file '{p.resolve()}'" for p in seg_paths) + "\n", encoding="utf-8")
    dyn_wav = tmp / "dynamic_vault_music.wav"
    subprocess.run(
        ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(mlist), "-t", f"{total_dur:.3f}", "-c:a", "pcm_s16le", str(dyn_wav)],
        check=True,
        capture_output=True,
    )
    return dyn_wav if dyn_wav.exists() else None


def run_audio_pipeline(plan: EditPlan, project_dir: Path) -> AudioReport:
    """Build mastered 48kHz stereo WAV with Voice-Priority / Auto-VO + Sidechain Music Ducking + 2-Pass -14 LUFS."""
    t0 = time.perf_counter()
    audio_dir = project_dir / "05_audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    master_wav = audio_dir / f"{plan.plan_id}_master.wav"

    dialogue_count = 0
    auto_vo_count = 0
    cinematic_count = 0
    tts_engine_used = "none"

    with tempfile.TemporaryDirectory(prefix="vidx_audio_") as tmpdir:
        tmp = Path(tmpdir)
        vox_segs: list[Path] = []
        amb_segs: list[Path] = []
        total_dur = 0.0
        re_synced_storyteller_cues: dict[str, list[CaptionCue]] = {}

        active_music_cue = "default"
        for i, clip in enumerate(plan.clips):
            if getattr(clip, "music_cue", None):
                active_music_cue = str(clip.music_cue)
            seg_start = total_dur
            has_xfade = i < len(plan.clips) - 1 and clip.transition_out.startswith("xfade_")
            spd = max(0.5, min(2.0, float(clip.speed or 1.0)))
            played_clip_dur = (clip.out_sec - clip.in_sec) / spd
            dur = max(0.2, played_clip_dur - (clip.transition_dur_sec if has_xfade else 0.0))
            total_dur += dur

            vox_out = tmp / f"vox_{i:02d}.wav"
            amb_out = tmp / f"amb_{i:02d}.wav"
            src_has_aud = _probe_has_audio(clip.source_path)

            # Branch 1: Original recorded speech/conversation exists -> ALWAYS prefer original voice & clean clarity!
            if (clip.has_original_speech or clip.audio_mode == "dialogue") and src_has_aud:
                dialogue_count += 1
                subprocess.run(
                    [
                        "ffmpeg",
                        "-y",
                        "-ss",
                        f"{clip.in_sec:.3f}",
                        "-t",
                        f"{dur:.3f}",
                        "-i",
                        clip.source_path,
                        "-vn",
                        "-af",
                        "highpass=f=95,lowpass=f=7600,acompressor=threshold=-22dB:ratio=3:attack=15:release=250:makeup=2,"
                        "aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo",
                        "-c:a",
                        "pcm_s16le",
                        str(vox_out),
                    ],
                    check=True,
                    capture_output=True,
                )
                # Optional Cinema J-Cut Pre-Lap: blend incoming speech/ambience smoothly onto the tail of segment i-1!
                pre_lap = round(min(0.65, max(0.0, float(getattr(clip, "audio_pre_lap_sec", 0.0) or 0.0))), 3)
                if pre_lap >= 0.15 and i > 0 and clip.in_sec >= pre_lap and amb_segs:
                    prev_amb = amb_segs[-1]
                    prev_dur = _probe_duration(prev_amb)
                    if prev_dur > pre_lap + 0.35:
                        j_slice = tmp / f"jlap_{i:02d}.wav"
                        j_merged = tmp / f"amb_j_{i - 1:02d}.wav"
                        subprocess.run(
                            [
                                "ffmpeg", "-y",
                                "-ss", f"{clip.in_sec - pre_lap:.3f}",
                                "-t", f"{pre_lap:.3f}",
                                "-i", clip.source_path,
                                "-vn",
                                "-af", f"highpass=f=95,lowpass=f=7600,volume=-4dB,afade=t=in:st=0:d={pre_lap*0.65:.3f},aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo",
                                "-c:a", "pcm_s16le", str(j_slice),
                            ],
                            check=True,
                            capture_output=True,
                        )
                        delay_j_ms = max(0, int(round((prev_dur - pre_lap) * 1000)))
                        subprocess.run(
                            [
                                "ffmpeg", "-y",
                                "-i", str(prev_amb),
                                "-i", str(j_slice),
                                "-filter_complex",
                                f"[1:a]adelay={delay_j_ms}|{delay_j_ms},apad=whole_dur={prev_dur:.3f}[jl];"
                                f"[0:a][jl]amix=inputs=2:duration=first:dropout_transition=0:normalize=0[outa]",
                                "-map", "[outa]", "-t", f"{prev_dur:.3f}", "-c:a", "pcm_s16le", str(j_merged),
                            ],
                            check=True,
                            capture_output=True,
                        )
                        amb_segs[-1] = j_merged
                _make_silence(amb_out, dur)
            else:
                # Branch 2: No recorded voice -> keep subtle native ambience + synthesize Auto-VO if scripted!
                cinematic_count += 1
                if src_has_aud and clip.audio_mode != "muted":
                    raw_amb_slice = min(dur, max(0.2, clip.out_sec - clip.in_sec))
                    amb_vol = "-6.5dB" if active_music_cue in {"off", "none", "silence", "diegetic_only"} else "-11dB"
                    subprocess.run(
                        [
                            "ffmpeg",
                            "-y",
                            "-ss",
                            f"{clip.in_sec:.3f}",
                            "-t",
                            f"{raw_amb_slice:.3f}",
                            "-i",
                            clip.source_path,
                            "-vn",
                            "-af",
                            f"highpass=f=120,lowpass=f=7200,volume={amb_vol},aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo,apad=whole_dur={dur:.3f}",
                            "-t",
                            f"{dur:.3f}",
                            "-c:a",
                            "pcm_s16le",
                            str(amb_out),
                        ],
                        check=True,
                        capture_output=True,
                    )
                else:
                    _make_silence(amb_out, dur)

                if plan.enable_auto_vo_when_silent and clip.voiceover_text:
                    lead_in = 0.36 if i == 0 else 0.32
                    ok, spoken_dur, eng = synthesize_storyteller_narration(
                        clip.voiceover_text,
                        vox_out,
                        dur,
                        lead_in_sec=lead_in,
                        scene_emotion=getattr(clip, "scene_emotion", None),
                        cache_dir=audio_dir / "_vo_cache",
                    )
                    if ok:
                        auto_vo_count += 1
                        tts_engine_used = eng
                        re_synced_storyteller_cues[clip.segment_id] = build_kinetic_karaoke_cues(
                            clip.voiceover_text,
                            seg_id=clip.segment_id,
                            window_start_sec=seg_start + lead_in,
                            spoken_dur_sec=spoken_dur,
                            speaker="storyteller",
                        )
                    else:
                        _make_silence(vox_out, dur)
                else:
                    _make_silence(vox_out, dur)

            vox_segs.append(vox_out)
            amb_segs.append(amb_out)

        release_storyteller_tts_cache()

        # Re-align storyteller kinetic captions in `plan` to exact synthesized neural speech timing!
        if re_synced_storyteller_cues:
            kept_cues = [
                cue
                for cue in plan.captions
                if not any(
                    cue.speaker == "storyteller" and cue.cue_id.startswith(f"cue_{seg_id}")
                    for seg_id in re_synced_storyteller_cues
                )
            ]
            for seg_cues in re_synced_storyteller_cues.values():
                kept_cues.extend(seg_cues)
            plan.captions = sorted(kept_cues, key=lambda c: (c.start_sec, c.end_sec))
            plan_json_path = project_dir / "04_plan" / f"{plan.plan_id}.json"
            if plan_json_path.parent.exists():
                plan_json_path.write_text(plan.model_dump_json(indent=2), encoding="utf-8")

        # Concatenate Voice Spine and Ambience Spine
        vox_list = tmp / "vox_concat.txt"
        amb_list = tmp / "amb_concat.txt"
        vox_list.write_text("\n".join(f"file '{p.resolve()}'" for p in vox_segs) + "\n", encoding="utf-8")
        amb_list.write_text("\n".join(f"file '{p.resolve()}'" for p in amb_segs) + "\n", encoding="utf-8")

        vox_full = tmp / "vox_full.wav"
        amb_full = tmp / "amb_full.wav"
        subprocess.run(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(vox_list), "-c:a", "pcm_s16le", str(vox_full)], check=True, capture_output=True)
        subprocess.run(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(amb_list), "-c:a", "pcm_s16le", str(amb_full)], check=True, capture_output=True)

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
                # 3-BAND VOCAL-POCKET GROOVE DUCKING:
                # Carves a deep -14 dB pocket in the vocal midrange (240 Hz - 4.5 kHz) when speech/VO plays,
                # while keeping warm bass/kick groove (<240 Hz) and acoustic air (>4.5 kHz) alive underneath!
                music_ducked = True
                fc = (
                    "[0:a]aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo,volume=1.32,"
                    "asplit=3[sc_mid][sc_body][vox_clean];"
                    f"[1:a]aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo,volume=0.58,"
                    f"afade=t=in:st=0:d=0.6,afade=t=out:st={fade_out_start:.3f}:d=1.8,asplit=3[m_low][m_mid][m_air];"
                    "[m_low]lowpass=f=240[mus_bass];"
                    "[m_mid]highpass=f=240,lowpass=f=4500[mus_vocal_pocket];"
                    "[m_air]highpass=f=4500[mus_shimmer];"
                    "[mus_bass][mus_shimmer]amix=inputs=2:duration=first:dropout_transition=0:normalize=0[body_raw];"
                    "[mus_vocal_pocket][sc_mid]sidechaincompress=threshold=0.018:ratio=9:attack=22:release=820[mid_ducked];"
                    "[body_raw][sc_body]sidechaincompress=threshold=0.025:ratio=2.8:attack=30:release=860[body_grooving];"
                    "[2:a]aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo[amb];"
                    "[vox_clean][mid_ducked][body_grooving][amb]amix=inputs=4:duration=first:dropout_transition=0:normalize=0[outa]"
                )
                subprocess.run(
                    [
                        "ffmpeg",
                        "-y",
                        "-i",
                        str(vox_full),
                        "-stream_loop",
                        "-1",
                        "-t",
                        f"{total_dur:.3f}",
                        "-i",
                        str(music_src),
                        "-i",
                        str(amb_full),
                        "-filter_complex",
                        fc,
                        "-map",
                        "[outa]",
                        "-c:a",
                        "pcm_s16le",
                        str(raw_mix),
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
                        "ffmpeg",
                        "-y",
                        "-stream_loop",
                        "-1",
                        "-t",
                        f"{total_dur:.3f}",
                        "-i",
                        str(music_src),
                        "-i",
                        str(amb_full),
                        "-filter_complex",
                        fc,
                        "-map",
                        "[outa]",
                        "-c:a",
                        "pcm_s16le",
                        str(raw_mix),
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
                    "ffmpeg",
                    "-y",
                    "-i",
                    str(vox_full),
                    "-i",
                    str(amb_full),
                    "-filter_complex",
                    fc,
                    "-map",
                    "[outa]",
                    "-c:a",
                    "pcm_s16le",
                    str(raw_mix),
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
                f"loudnorm=I={plan.target_lufs}:TP=-2.2:LRA=11:"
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
        },
    )
    return report
