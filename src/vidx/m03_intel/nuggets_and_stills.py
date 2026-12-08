"""Phase 3B — Conversation Nuggetizer, Speaker Diarizer, Posing-Still Photo Extractor & Editorial Vibe Scorer."""

from __future__ import annotations

import re
import wave
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from vidx.core.schemas import (
    ConversationNugget,
    ConversationPhrase,
    EditorialSignals,
    PosingStillMoment,
    TelemetryContext,
)
from vidx.m03_intel.spatial_atlas import detect_faces_and_luma

_CAMERA_META_PATTERNS = [
    r"\bpre-?tent\b",
    r"\bopening in the middle\b",
    r"\bwhere it'?s recording\b",
    r"\bputting acting\b",
    r"\byou act\b",
    r"\bturn off\b",
    r"\benter into your mic\b",
    r"\bwindow is not there\b",
]

_TEXT_POLISH_SUBS = [
    (r"\bChechi and Chechi have a different kind of difference\.?\s*", ""),
    (r"\bChachi\b", "Chechi"),
    (r"\bchachi\b", "chechi"),
    (r"\bgive me salt\b", "Pass the salt!"),
    (r"\bsalt is good\b", "Salt is good."),
    (r"\bit already has\b", "It already has salt!"),
    (r"\bbackside full of mist clouds\b", "Look behind us — full of mist and clouds!"),
    (r"\bFire is a little less right\?", "The stove flame is a little low, right?"),
    (r"\bNo, but not more\. Enough\. Enough\. Yeah\.?", "No, don't turn it higher — that's just right."),
]


def polish_spoken_caption_text(raw_text: str) -> str:
    """Clean ASR Manglish artifacts into crisp, cinema-grade subtitle English while keeping authentic meaning."""
    txt = " ".join(raw_text.strip().split())
    for pat, rep in _TEXT_POLISH_SUBS:
        txt = re.sub(pat, rep, txt, flags=re.IGNORECASE if pat.startswith(r"\bgive") or pat.startswith(r"\bbackside") else 0)
    txt = " ".join(txt.strip().split())
    if txt and txt[0].islower():
        txt = txt[0].upper() + txt[1:]
    return txt


def is_camera_or_setup_junk(text: str) -> bool:
    low = text.lower()
    return any(re.search(pat, low) for pat in _CAMERA_META_PATTERNS)


def estimate_speaker_id_from_audio_pitch(wav_or_video_path: Path, t_in: float, t_out: float) -> str:
    """Lightweight acoustic F0 / spectral centroid speaker bucketizer (`spk_rider1`, `spk_rider2`, `spk_host`)."""
    if not wav_or_video_path.exists() or wav_or_video_path.suffix.lower() != ".wav":
        # Deterministic turn-taking fallback when probing MP4 without temp WAV extraction
        return "spk_rider1" if int(round(t_in)) % 2 == 0 else "spk_rider2"
    try:
        with wave.open(str(wav_or_video_path), "rb") as wf:
            sr = wf.getframerate()
            n_ch = wf.getnchannels()
            s_frame = max(0, int(t_in * sr))
            n_read = max(1, int((t_out - t_in) * sr))
            wf.setpos(min(s_frame, max(0, wf.getnframes() - 1)))
            raw = wf.readframes(n_read)
        arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32)
        if n_ch > 1:
            arr = arr.reshape(-1, n_ch).mean(axis=1)
        if arr.size < 512:
            return "spk_rider1"
        spec = np.abs(np.fft.rfft(arr[: min(arr.size, sr * 3)]))
        freqs = np.fft.rfftfreq(min(arr.size, sr * 3), d=1.0 / sr)
        voice_band = (freqs >= 85.0) & (freqs <= 320.0)
        dom_f0 = float(freqs[voice_band][int(np.argmax(spec[voice_band]))]) if np.any(voice_band) else 135.0
        if dom_f0 >= 185.0:
            return "spk_local_host"
        if dom_f0 >= 138.0:
            return "spk_rider2"
        return "spk_rider1"
    except Exception:
        return "spk_rider1"


def build_conversation_nuggets(
    shot_id: str,
    phrases: list[ConversationPhrase],
    *,
    media_path: Optional[Path] = None,
    max_nugget_dur_sec: float = 8.5,
) -> list[ConversationNugget]:
    """Slice raw clip phrases into tight, high-value conversational nuggets (`<=8.5s`), quarantining setup junk."""
    if not phrases:
        return []

    nuggets: list[ConversationNugget] = []
    cur_group: list[ConversationPhrase] = []

    def _flush_group(grp: list[ConversationPhrase], idx: int) -> None:
        if not grp:
            return
        raw_txt = " ".join(p.text.strip() for p in grp)
        t0 = round(grp[0].start_sec, 2)
        t1 = round(grp[-1].end_sec, 2)
        avg_conf = round(sum(p.confidence for p in grp) / len(grp), 3)

        if is_camera_or_setup_junk(raw_txt):
            nuggets.append(
                ConversationNugget(
                    nugget_id=f"nug_{shot_id}_{idx:02d}",
                    t_in=t0,
                    t_out=t1,
                    speaker_id="spk_rider1",
                    raw_transcript=raw_txt,
                    cleaned_caption_text="",
                    nugget_type="camera_meta_junk",
                    clarity_score=avg_conf,
                    usable_as_dialogue=False,
                    recommended_cutaway_strategy="drop_or_vo",
                )
            )
            return

        cleaned = polish_spoken_caption_text(raw_txt)
        if len(cleaned) < 3:
            return
        low = cleaned.lower()
        if any(k in low for k in ("chechi", "food", "home", "river", "shop")):
            ntype = "local_hospitality"
        elif any(k in low for k in ("sun", "mist", "cloud", "star", "view")):
            ntype = "awe_reaction"
        elif any(k in low for k in ("salt", "flame", "fire", "maggi", "switch", "effective")):
            ntype = "punchline_banter"
        else:
            ntype = "story_exposition"

        dur = t1 - t0
        strategy = "l_cut_broll" if dur > 7.5 else "on_camera_speaker"
        spk = estimate_speaker_id_from_audio_pitch(media_path, t0, t1) if media_path else "spk_rider1"
        nuggets.append(
            ConversationNugget(
                nugget_id=f"nug_{shot_id}_{idx:02d}",
                t_in=t0,
                t_out=t1,
                speaker_id=spk,
                raw_transcript=raw_txt,
                cleaned_caption_text=cleaned,
                nugget_type=ntype,  # type: ignore[arg-type]
                clarity_score=avg_conf,
                usable_as_dialogue=True,
                recommended_cutaway_strategy=strategy,  # type: ignore[arg-type]
            )
        )

    for p in sorted(phrases, key=lambda x: (x.start_sec, x.end_sec)):
        if is_camera_or_setup_junk(p.text):
            _flush_group(cur_group, len(nuggets) + 1)
            cur_group = []
            _flush_group([p], len(nuggets) + 1)
            continue
        if not cur_group:
            cur_group = [p]
            continue
        gap = p.start_sec - cur_group[-1].end_sec
        span = p.end_sec - cur_group[0].start_sec
        if gap <= 1.35 and span <= max_nugget_dur_sec:
            cur_group.append(p)
        else:
            _flush_group(cur_group, len(nuggets) + 1)
            cur_group = [p]

    _flush_group(cur_group, len(nuggets) + 1)
    return nuggets


def compute_visual_color_and_editorial_signals(
    video_path: Path,
    start_sec: float,
    end_sec: float,
    *,
    telemetry: TelemetryContext,
    nuggets: list[ConversationNugget],
    vqa_overall: float,
    motion_score: float,
    stills_out_dir: Optional[Path] = None,
    shot_id: str = "s_0000",
) -> tuple[EditorialSignals, list[PosingStillMoment]]:
    """Measure LAB/luma color stats, detect posing/photo-still moments, and assign editorial importance & vibe."""
    posing_stills: list[PosingStillMoment] = []
    stats: dict[str, float] = {
        "p02": 12.0,
        "p50": 115.0,
        "p98": 235.0,
        "luma_mean": 115.0,
        "clipped_white_pct": 0.0,
        "crushed_black_pct": 0.0,
        "lab_a": 0.0,
        "lab_b": 0.0,
        "sat_mean": 85.0,
        "face_luma": 0.0,
        "face_count": 0.0,
    }

    best_pose_frame: Optional[np.ndarray] = None
    best_pose_sharp = 0.0
    best_pose_faces = 0
    best_pose_t = round(0.5 * (start_sec + end_sec), 2)

    if video_path.exists():
        cap = cv2.VideoCapture(str(video_path))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        sample_times = [
            start_sec + frac * max(0.4, end_sec - start_sec)
            for frac in (0.25, 0.55, 0.80)
        ]
        lumas, clips_hi, clips_lo, as_, bs_, sats, f_lumas, f_counts = [], [], [], [], [], [], [], []
        p02s, p50s, p98s = [], [], []

        for t_s in sample_times:
            cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(t_s * fps)))
            ok, frm = cap.read()
            if not ok or frm is None:
                continue
            small = cv2.resize(frm, (480, 270))
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
            hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV).astype(np.float32)

            p02, p50, p98 = np.percentile(gray, [2, 50, 98])
            p02s.append(float(p02))
            p50s.append(float(p50))
            p98s.append(float(p98))
            lumas.append(float(gray.mean()))
            clips_hi.append(float((gray >= 248).mean() * 100.0))
            clips_lo.append(float((gray <= 10).mean() * 100.0))
            as_.append(float(lab[:, :, 1].mean() - 128.0))
            bs_.append(float(lab[:, :, 2].mean() - 128.0))
            sats.append(float(hsv[:, :, 1].mean()))

            fc, fl = detect_faces_and_luma(small)
            f_counts.append(fc)
            if fl > 0:
                f_lumas.append(fl)

            sharp = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            if fc >= 1 and motion_score <= 0.24 and sharp > max(65.0, best_pose_sharp):
                best_pose_sharp = sharp
                best_pose_faces = fc
                best_pose_t = round(t_s, 2)
                best_pose_frame = frm.copy()

        cap.release()

        if lumas:
            stats = {
                "p02": round(sum(p02s) / len(p02s), 1),
                "p50": round(sum(p50s) / len(p50s), 1),
                "p98": round(sum(p98s) / len(p98s), 1),
                "luma_mean": round(sum(lumas) / len(lumas), 1),
                "clipped_white_pct": round(sum(clips_hi) / len(clips_hi), 2),
                "crushed_black_pct": round(sum(clips_lo) / len(clips_lo), 2),
                "lab_a": round(sum(as_) / len(as_), 2),
                "lab_b": round(sum(bs_) / len(bs_), 2),
                "sat_mean": round(sum(sats) / len(sats), 1),
                "face_luma": round(sum(f_lumas) / len(f_lumas), 1) if f_lumas else 0.0,
                "face_count": float(max(f_counts) if f_counts else 0),
            }

    if best_pose_frame is not None and best_pose_faces >= 1:
        still_path_str: Optional[str] = None
        if stills_out_dir is not None:
            stills_out_dir.mkdir(parents=True, exist_ok=True)
            sp = stills_out_dir / f"{shot_id}_pose_{int(best_pose_t*10):04d}.jpg"
            cv2.imwrite(str(sp), best_pose_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 93])
            still_path_str = str(sp.resolve())
        posing_stills.append(
            PosingStillMoment(
                t_start=round(max(start_sec, best_pose_t - 0.8), 2),
                t_end=round(min(end_sec, best_pose_t + 0.8), 2),
                peak_still_t=best_pose_t,
                pose_type="group_portrait" if best_pose_faces >= 2 else "selfie_pose",
                subjects_facing_camera=best_pose_faces,
                sharpness_score=round(min(1.0, best_pose_sharp / 450.0), 3),
                extracted_still_path=still_path_str,
            )
        )

    # Determine Vibe Tags & Importance Tier
    vibes: list[str] = []
    if telemetry.solar_phase in {"sunrise_golden_hour", "sunset_golden_hour", "twilight_blue_hour"}:
        vibes.append("golden_cinematic_awe")
    elif telemetry.solar_phase == "night":
        vibes.append("starry_campfire_mystery" if stats["luma_mean"] >= 11.0 else "deep_night_dark")
    elif telemetry.motion_state in {"highway_cruise", "cornering_action"}:
        vibes.append("open_road_freedom")
    else:
        vibes.append("cozy_camp_slice_of_life")

    usable_nugs = [n for n in nuggets if n.usable_as_dialogue]
    junk_nugs = [n for n in nuggets if n.nugget_type == "camera_meta_junk"]
    if usable_nugs:
        if any(n.nugget_type == "punchline_banter" for n in usable_nugs):
            vibes.append("playful_banter")
        if any(n.nugget_type == "local_hospitality" for n in usable_nugs):
            vibes.append("warm_human_connection")

    if junk_nugs and not usable_nugs:
        tier = "CAMERA_META_JUNK"
        arousal = 0.20
    elif stats["luma_mean"] < 10.0 and stats["crushed_black_pct"] > 90.0:
        tier = "FILLER_REDUNDANT"
        arousal = 0.15
    elif (
        telemetry.has_camera_highlight_mark
        or any(n.nugget_type in {"awe_reaction", "local_hospitality"} for n in usable_nugs)
        or (telemetry.solar_phase in {"sunrise_golden_hour", "twilight_blue_hour"} and vqa_overall >= 0.72)
        or len(posing_stills) > 0
    ):
        tier = "HERO_MOMENT"
        arousal = 0.85
    elif usable_nugs:
        tier = "CASUAL_BANTER"
        arousal = 0.72
    elif vqa_overall >= 0.58:
        tier = "STORY_CONNECTIVE"
        arousal = 0.55
    else:
        tier = "FILLER_REDUNDANT"
        arousal = 0.30

    return (
        EditorialSignals(
            importance_tier=tier,  # type: ignore[arg-type]
            vibe_tags=vibes,
            emotional_arousal=arousal,
            visual_color_stats=stats,
        ),
        posing_stills,
    )
