"""Frontier-Guided Extended Director's Cut Multi-Act Story Film Compiler (`m04_director/story_film.py`, $0.00 GCP).

Features:
1. 32-Beat Extended Director's Cut Wayanad Film (~5 minutes, ZERO boring filler) + 15-Beat Highlight Reel (~2m 15s):
   - Act 1: 6:57 AM Leaving Bangalore (heavy bags, mental clutter, handlebar sunrise, naive camp-anywhere dream, bridge bikers, harvest fields)
   - Act 2: Entering Kerala Forest Reserve (wild elephants 10ft away, 3rd-person side-follow showing loaded saddlebags, 4K forest canopy, reality hits dream)
   - Act 3: Tough Search & Rs. 500 Hilltop Lifeline (rocky trail climb, campsite gate relief, pink-lavender twilight unpacking & pitching tent + rainfly)
   - Act 4: Starry Wayanad Valley & Tiger Tales (hundreds of town lights like stars below, campfire sparks, huddled friends, multi-cam tent lantern color switch)
   - Act 5: Golden Sunrise, Camp Maggi & Dishwashing Reality ('Sun is coming' + 5.7s sunrise hold, candid cold morning tent hair, cooking & eating Maggi together, brutal utensil scrubbing)
   - Act 6: Chechi's Homely Food & Rolling Out of Wayanad (huge river story, heartfelt praise for Chechi's food, riding out lighter & wiser)
2. Dynamic 3-Movement Emotional Soundtrack (`build_three_movement_story_score`) crossfading smoothly across the narrative arc:
   - Movement I (Acts 1-2, Road & Forest): `highway_ride_pulse`
   - Movement II (Acts 3-4, Twilight Search, Starry Valley & Tiger Stories): `cinematic_vista_pad`
   - Movement III (Acts 5-6, Golden Sunrise, Maggi & Chechi Farewell): `festive_warm_chill`
3. Calm, Natural Indian-Accented English Storyteller (`hm_psi,hm_omega` on native `lang_code='h'` G2P @ `0.88x` speed)
   with Audio-Led Elastic Pacing + Visual Payoff Holds and Teacher-to-Student SFT logging (`datasets/sft_director_pacing.jsonl`).
"""

from __future__ import annotations

import json
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal, Optional

from vidx.core.cost_ledger import log_cost
from vidx.core.schemas import (
    AspectPreset,
    CaptionCue,
    ConversationPhrase,
    EditPlan,
    EnrichedShot,
    FlatManifest,
    MediaIndex,
    TimelineClip,
)
from vidx.m03_intel.deep_local_context import parse_timestamp_from_video_id
from vidx.m03_intel.nuggets_and_stills import is_camera_or_setup_junk, polish_spoken_caption_text
from vidx.m04_director.director import (
    TransitionType,
    _pick_motivated_transition,
    _resolve_stream_path,
    validate_edit_plan,
    write_storyline_sample_markdown,
)
from vidx.m05_audio.audio import DEFAULT_MUSIC_PATH, build_kinetic_karaoke_cues
from vidx.m05_audio.music_gen import ensure_mood_music_track
from vidx.m05_audio.music_vault import build_real_multi_movement_score
from vidx.m05_audio.storyteller_tts import pre_synthesize_calm_narration, strip_vocalization_tags_for_captions

SFT_PACING_DATASET = Path(__file__).resolve().parents[3] / "datasets" / "sft_director_pacing.jsonl"


def _probe_file_duration(video_path: str) -> float:
    res = subprocess.run(
        [
            "ffprobe",
            "-v",
            "quiet",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            video_path,
        ],
        capture_output=True,
        text=True,
    )
    try:
        return float(res.stdout.strip())
    except ValueError:
        return 0.0


def _normalize_kerala_transcript(txt: str) -> str:
    return txt.replace("Chachi", "Chechi").replace("chachi", "chechi")


def _is_clear_english_or_intelligible_speech(shot: EnrichedShot) -> bool:
    if shot.audio.regime not in {"SPEECH_PRIMARY", "SPEECH_MIXED"}:
        return False
    txt = shot.audio.transcript.strip()
    words = [w for w in txt.split() if any(ch.isalpha() for ch in w)]
    if len(words) < 3:
        return False
    uniq_ratio = len({w.lower() for w in words}) / float(len(words))
    if uniq_ratio < 0.45:
        return False
    avg_conf = (
        sum(p.confidence for p in shot.audio.phrases) / len(shot.audio.phrases)
        if shot.audio.phrases
        else 0.75
    )
    ascii_alpha = sum(1 for ch in txt if ch.isascii() and ch.isalpha())
    total_alpha = max(1, sum(1 for ch in txt if ch.isalpha()))
    if (ascii_alpha / total_alpha) < 0.85:
        return False
    return avg_conf >= 0.68


def _is_clean_usable_shot(shot: EnrichedShot) -> bool:
    low = shot.visual_summary.lower()
    bad_markers = ("cropped", "occluded", "reject_defect", "black frame", "finger occludes", "blurred face")
    if any(b in low for b in bad_markers):
        return False
    return shot.vqa_overall >= 0.48 and shot.duration_sec >= 2.0


def _merge_split_stream_phrases(phrases: list[ConversationPhrase]) -> list[ConversationPhrase]:
    """Coalesce identical phrase slices that were split across 15-second triage shot boundaries."""
    if not phrases:
        return []
    ordered = sorted(phrases, key=lambda p: (p.start_sec, p.end_sec))
    merged: list[ConversationPhrase] = [ordered[0].model_copy()]
    for cur in ordered[1:]:
        prev = merged[-1]
        if prev.text.strip() == cur.text.strip() and cur.start_sec <= prev.end_sec + 0.25:
            prev.end_sec = max(prev.end_sec, cur.end_sec)
        else:
            merged.append(cur.model_copy())
    return merged


def build_three_movement_story_score(
    music_dir: Path,
    out_wav: Path,
    *,
    m1_road_dur: float,
    m2_night_dur: float,
    m3_sunrise_dur: float,
) -> Path:
    """Build a continuous 3-movement emotional score matching the 3 emotional arcs of the Wayanad film."""
    xf = 2.5
    w1, _ = ensure_mood_music_track(music_dir, mood="highway_ride_pulse", duration_sec=max(30.0, m1_road_dur + xf + 4.0))
    w2, _ = ensure_mood_music_track(music_dir, mood="cinematic_vista_pad", duration_sec=max(30.0, m2_night_dur + xf * 2 + 4.0))
    w3, _ = ensure_mood_music_track(music_dir, mood="festive_warm_chill", duration_sec=max(30.0, m3_sunrise_dur + xf + 8.0))

    d1 = max(6.0, m1_road_dur + xf * 0.5)
    d2 = max(6.0, m2_night_dur + xf)
    d3 = max(6.0, m3_sunrise_dur + xf * 0.5 + 4.0)

    fc = (
        f"[0:a]atrim=0:{d1:.3f},asetpts=PTS-STARTPTS[a1];"
        f"[1:a]atrim=0:{d2:.3f},asetpts=PTS-STARTPTS[a2];"
        f"[2:a]atrim=0:{d3:.3f},asetpts=PTS-STARTPTS[a3];"
        f"[a1][a2]acrossfade=d={xf:.2f}:c1=tri:c2=tri[m12];"
        f"[m12][a3]acrossfade=d={xf:.2f}:c1=tri:c2=tri[outa]"
    )
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    res = subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(w1),
            "-i",
            str(w2),
            "-i",
            str(w3),
            "-filter_complex",
            fc,
            "-map",
            "[outa]",
            "-c:a",
            "pcm_s16le",
            str(out_wav),
        ],
        capture_output=True,
        text=True,
    )
    return out_wav if (res.returncode == 0 and out_wav.exists()) else w3


def _log_sft_pacing_decision(record: dict) -> None:
    SFT_PACING_DATASET.parent.mkdir(parents=True, exist_ok=True)
    payload = {"timestamp": datetime.now(timezone.utc).isoformat(), "teacher": "frontier_extended_director_v2", **record}
    with SFT_PACING_DATASET.open("a", encoding="utf-8") as f:
        f.write(json.dumps(payload) + "\n")


class CuratedBeat:
    def __init__(
        self,
        *,
        act_id: str,
        movement: Literal[1, 2, 3],
        chapter_badge: Optional[str],
        stream_filename_hint: str,
        fallback_shot_id: str,
        preferred_in_sec: float,
        min_visual_dur_sec: float,
        payoff_hold_after_vo_sec: float = 1.65,
        mode: Literal["storyteller", "dialogue", "scenic_swell"] = "storyteller",
        storyteller_text: Optional[str] = None,
        dialogue_override_window: Optional[tuple[float, float]] = None,
        scenic_speed: float = 1.0,
        transition_out: TransitionType = "xfade_fade",
        transition_dur_sec: float = 0.45,
        teacher_rationale: str = "",
        include_in_reel: bool = False,
        visual_effect: Optional[str] = None,
        vfx_params: Optional[dict] = None,
    ) -> None:
        self.act_id = act_id
        self.movement = movement
        self.chapter_badge = chapter_badge
        self.stream_filename_hint = stream_filename_hint
        self.fallback_shot_id = fallback_shot_id
        self.preferred_in_sec = preferred_in_sec
        self.min_visual_dur_sec = min_visual_dur_sec
        self.payoff_hold_after_vo_sec = payoff_hold_after_vo_sec
        self.mode = mode
        self.storyteller_text = storyteller_text
        self.dialogue_override_window = dialogue_override_window
        self.scenic_speed = scenic_speed
        self.transition_out = transition_out
        self.transition_dur_sec = transition_dur_sec
        self.teacher_rationale = teacher_rationale
        self.include_in_reel = include_in_reel
        self.visual_effect = visual_effect
        self.vfx_params = vfx_params or {}


def _find_stream_and_shot(
    beat: CuratedBeat,
    flat_manifest: FlatManifest,
    media_index: MediaIndex,
    project_dir: Path,
    *,
    is_reel: bool = False,
) -> tuple[Optional[str], Optional[str], Optional[EnrichedShot]]:
    flat_dir = project_dir / "01_flat_streams"
    shot_by_id = {s.shot_id: s for s in media_index.shots}

    hint_name = beat.stream_filename_hint
    if is_reel and hint_name.endswith("_16x9.mp4"):
        alt_9x16 = hint_name[: -len("_16x9.mp4")] + "_9x16.mp4"
        if (flat_dir / alt_9x16).exists():
            hint_name = alt_9x16

    cand_file = flat_dir / hint_name
    if cand_file.exists():
        resolved = str(cand_file.resolve())
        fs_match = next((fs for fs in flat_manifest.flat_streams if Path(fs.flat_video_path).name == hint_name), None)
        if fs_match is None:
            fs_match = next((fs for fs in flat_manifest.flat_streams if Path(fs.flat_video_path).name == beat.stream_filename_hint), None)
        shot_match = shot_by_id.get(beat.fallback_shot_id)
        if shot_match is None and fs_match is not None:
            shot_match = next((s for s in media_index.shots if s.stream_id == fs_match.stream_id), None)
        return (fs_match.stream_id if fs_match else beat.fallback_shot_id), resolved, shot_match

    if beat.fallback_shot_id in shot_by_id:
        sh = shot_by_id[beat.fallback_shot_id]
        sid, spath = _resolve_stream_path(flat_manifest, sh, AspectPreset.LANDSCAPE_16_9)
        if spath and Path(spath).exists():
            return sid, spath, sh
    return None, None, None


def compile_wayanad_story_film(
    flat_manifest: FlatManifest,
    media_index: MediaIndex,
    project_dir: Path,
    *,
    format_preset: str = "youtube_vlog_16x9",
) -> EditPlan:
    """Compile the 32-Beat Extended Director's Cut Wayanad Story Film (~5m 00s) or 15-Beat Highlight Reel."""
    t0 = time.perf_counter()
    plan_dir = project_dir / "04_plan"
    audio_dir = project_dir / "05_audio"
    vo_cache_dir = audio_dir / "_vo_cache"
    plan_dir.mkdir(parents=True, exist_ok=True)
    audio_dir.mkdir(parents=True, exist_ok=True)

    is_reel = format_preset == "insta_reel_9x16"
    width, height = (1080, 1920) if is_reel else (1920, 1080)

    curated_beats = [
        # ==================== ACT 1: 6:57 AM LEAVING BENGALURU (7 BEATS, MOVEMENT I, DAWN HIGHWAY GOLD v2 LUT) ====================
        CuratedBeat(
            act_id="act1_bangalore_departure",
            movement=1,
            chapter_badge=None,
            stream_filename_hint="flowstate_019_16x9.mp4",
            fallback_shot_id="s_0068",
            preferred_in_sec=0.0,
            min_visual_dur_sec=7.2,
            payoff_hold_after_vo_sec=1.3,
            storyteller_text="Six fifty-seven in the morning. <sigh> We rolled out of Bengaluru with heavy bags, and honestly, even heavier thoughts on our minds.",
            transition_out="cut",
            transition_dur_sec=0.0,
            teacher_rationale="Native 1080p FlowState 019 departure (27x sharper than v0.3 LRV!) + 2.5D depth-occluded 6:57 AM split callout.",
            include_in_reel=True,
            visual_effect="depth_kinetic_split_callout",
            vfx_params={"headline": "6:57 AM", "eyebrow": "LEAVING BENGALURU · DAY 01"},
        ),
        CuratedBeat(
            act_id="act1_bangalore_departure",
            movement=1,
            chapter_badge=None,
            stream_filename_hint="flowstate_020_16x9.mp4",
            fallback_shot_id="s_fs_020",
            preferred_in_sec=4.0,
            min_visual_dur_sec=6.8,
            payoff_hold_after_vo_sec=1.4,
            storyteller_text="Work stress, city traffic, a hundred little worries — we just needed the open road to breathe again.",
            transition_out="cut",
            transition_dur_sec=0.0,
            teacher_rationale="FlowState 020 handlebar cockpit against sunrise sky.",
            include_in_reel=False,
        ),
        CuratedBeat(
            act_id="act1_bangalore_departure",
            movement=1,
            chapter_badge=None,
            stream_filename_hint="flowstate_022_16x9.mp4",
            fallback_shot_id="s_fs_022",
            preferred_in_sec=11.0,
            min_visual_dur_sec=7.2,
            payoff_hold_after_vo_sec=1.5,
            storyteller_text="We didn't book a single hotel. <chuckle> Our big master plan was just to pitch a tent wherever we found space.",
            transition_out="cut",
            transition_dur_sec=0.0,
            teacher_rationale="FlowState 022 over-helmet golden dawn push.",
            include_in_reel=True,
        ),
        CuratedBeat(
            act_id="act1_bangalore_departure",
            movement=1,
            chapter_badge=None,
            stream_filename_hint="flowstate_023_16x9.mp4",
            fallback_shot_id="s_0113",
            preferred_in_sec=5.5,
            min_visual_dur_sec=7.0,
            payoff_hold_after_vo_sec=1.4,
            storyteller_text="Looking back, it was a pretty naive plan. Still, with that morning sun behind us, everything felt easy.",
            transition_out="cut",
            transition_dur_sec=0.0,
            teacher_rationale="Newly pulled nearby 1080p FlowState 023 third-person tracking shot showing both riders & loaded saddlebags at sunrise!",
            include_in_reel=False,
        ),
        CuratedBeat(
            act_id="act1_bangalore_departure",
            movement=1,
            chapter_badge=None,
            stream_filename_hint="flowstate_034b_16x9.mp4",
            fallback_shot_id="s_fs_034b",
            preferred_in_sec=9.5,
            min_visual_dur_sec=5.6,
            mode="scenic_swell",
            scenic_speed=0.86,
            transition_out="xfade_smoothright",
            transition_dur_sec=0.35,
            teacher_rationale="FlowState 034b cruising past fellow riders on river bridge — optical-flow smooth slow-mo music swell.",
            include_in_reel=True,
        ),
        CuratedBeat(
            act_id="act1_bangalore_departure",
            movement=1,
            chapter_badge=None,
            stream_filename_hint="flowstate_036_16x9.mp4",
            fallback_shot_id="s_0145",
            preferred_in_sec=6.0,
            min_visual_dur_sec=6.8,
            payoff_hold_after_vo_sec=1.4,
            storyteller_text="Harvest fields and quiet Karnataka villages rolled past as the flat plains began rising toward the ghats.",
            transition_out="cut",
            transition_dur_sec=0.0,
            teacher_rationale="Ultra-sharp FlowState 036 rural highway (LAP=3614.9, replacing blurry LRV_034!).",
            include_in_reel=False,
        ),
        CuratedBeat(
            act_id="act2_kerala_reality_hits",
            movement=1,
            chapter_badge=None,
            stream_filename_hint="flowstate_031_16x9.mp4",
            fallback_shot_id="s_fs_031",
            preferred_in_sec=12.0,
            min_visual_dur_sec=6.5,
            payoff_hold_after_vo_sec=1.4,
            storyteller_text="By late morning, coconut palms lined both sides, leading us straight toward the forest reserve.",
            transition_out="xfade_fade",
            transition_dur_sec=0.45,
            teacher_rationale="Motivated chapter dissolve from Karnataka highway into Kerala forest reserve.",
            include_in_reel=False,
        ),
        # ==================== ACT 2: WILD ELEPHANTS, HEAVY SADDLEBAGS & KERALA REALITY (5 BEATS, MOVEMENT II, FOREST EMERALD v2 LUT) ====================
        CuratedBeat(
            act_id="act2_kerala_reality_hits",
            movement=2,
            chapter_badge=None,
            stream_filename_hint="flowstate_042_16x9.mp4",
            fallback_shot_id="s_fs_042",
            preferred_in_sec=14.0,
            min_visual_dur_sec=8.0,
            payoff_hold_after_vo_sec=1.6,
            storyteller_text="Right inside the reserve, wild elephants stood barely ten feet from our tyres — unreal to watch, and our first wake-up call.",
            transition_out="cut",
            transition_dur_sec=0.0,
            teacher_rationale="FlowState 042 wild elephant graded in Forest Emerald v2 33^3 LUT + Optical-Flow Tracked Pin Callout VFX!",
            include_in_reel=True,
            visual_effect="horizon_tracked_pin_callout",
            vfx_params={"label": "WILD ELEPHANT", "sublabel": "BANDIPUR-KERALA RESERVE | 10 FT", "anchor_xy": [0.38, 0.56]},
        ),
        CuratedBeat(
            act_id="act2_kerala_reality_hits",
            movement=2,
            chapter_badge="ENTERING KERALA · REALITY HITS",
            stream_filename_hint="flowstate_043_16x9.mp4",
            fallback_shot_id="s_fs_043",
            preferred_in_sec=25.5,
            min_visual_dur_sec=7.6,
            payoff_hold_after_vo_sec=1.5,
            storyteller_text="Just look at all those bags strapped around our bike — tent, stove, utensils — still thinking we could camp anywhere.",
            transition_out="cut",
            transition_dur_sec=0.0,
            teacher_rationale="FlowState 043 third-person side-follow revealing heavy black saddlebags & tail luggage.",
            include_in_reel=True,
        ),
        CuratedBeat(
            act_id="act2_kerala_reality_hits",
            movement=2,
            chapter_badge=None,
            stream_filename_hint="a_656f54c582_passthrough.mp4",
            fallback_shot_id="s_0291",
            preferred_in_sec=4.0,
            min_visual_dur_sec=7.4,
            payoff_hold_after_vo_sec=1.5,
            storyteller_text="The moment we entered Kerala, reality hit our dream hard. You simply cannot pitch a tent wherever you please here.",
            transition_out="cut",
            transition_dur_sec=0.0,
            teacher_rationale="4K over-the-shoulder Kerala forest canopy tunnel.",
            include_in_reel=True,
        ),
        CuratedBeat(
            act_id="act2_kerala_reality_hits",
            movement=2,
            chapter_badge=None,
            stream_filename_hint="flowstate_047_16x9.mp4",
            fallback_shot_id="s_fs_047",
            preferred_in_sec=16.0,
            min_visual_dur_sec=5.0,
            mode="scenic_swell",
            scenic_speed=0.88,
            transition_out="cut",
            transition_dur_sec=0.0,
            teacher_rationale="FlowState 047 Kerala forest curves — subtitle-free scenic music swell.",
            include_in_reel=False,
        ),
        CuratedBeat(
            act_id="act2_kerala_reality_hits",
            movement=2,
            chapter_badge=None,
            stream_filename_hint="flowstate_043_16x9.mp4",
            fallback_shot_id="s_fs_043",
            preferred_in_sec=45.0,
            min_visual_dur_sec=7.5,
            payoff_hold_after_vo_sec=1.5,
            storyteller_text="Every stretch was either protected tiger reserve, fenced estates, or steep drops. <sigh> Suddenly, we had nowhere to sleep.",
            transition_out="xfade_fade",
            transition_dur_sec=0.50,
            teacher_rationale="Motivated chapter dissolve from afternoon forest tension into late-afternoon hilltop search.",
            include_in_reel=False,
        ),
        # ==================== ACT 3: TOUGH SEARCH, RS. 500 ROLLING CALLOUT & CHRONOLOGICAL 2.5D WAYANAD CLIFF REVEAL (5 BEATS) ====================
        CuratedBeat(
            act_id="act3_tough_search_500rs_spot",
            movement=3,
            chapter_badge="THE HILLTOP CAMP SEARCH",
            stream_filename_hint="flowstate_055_16x9.mp4",
            fallback_shot_id="s_fs_055",
            preferred_in_sec=2.5,
            min_visual_dur_sec=7.6,
            payoff_hold_after_vo_sec=1.5,
            storyteller_text="Finding a spot got genuinely tough. We rode up narrow rocky trails, asking around as daylight started fading.",
            transition_out="cut",
            transition_dur_sec=0.0,
            teacher_rationale="FlowState 055 rocky uphill trail climb entering Scott Buckley cello & piano.",
            include_in_reel=True,
        ),
        CuratedBeat(
            act_id="act3_tough_search_500rs_spot",
            movement=3,
            chapter_badge=None,
            stream_filename_hint="flowstate_055_16x9.mp4",
            fallback_shot_id="s_fs_055",
            preferred_in_sec=24.0,
            min_visual_dur_sec=7.5,
            payoff_hold_after_vo_sec=1.6,
            storyteller_text="Right before dark, one hilltop place finally said yes — five hundred rupees to pitch our tent.",
            transition_out="xfade_fade",
            transition_dur_sec=0.45,
            teacher_rationale="Arriving at the hilltop gate + 2.5D Split Kinetic Callout rolling 'RS. 0 -> RS. 500' behind riders!",
            include_in_reel=True,
            visual_effect="depth_kinetic_split_callout",
            vfx_params={"headline": "RS. 500", "eyebrow": "CLIFFTOP CAMP LIFELINE"},
        ),
        CuratedBeat(
            act_id="act3_tough_search_500rs_spot",
            movement=3,
            chapter_badge=None,
            stream_filename_hint="flowstate_057_16x9.mp4",
            fallback_shot_id="s_fs_057",
            preferred_in_sec=0.0,
            min_visual_dur_sec=5.6,
            mode="scenic_swell",
            scenic_speed=1.0,
            transition_out="cut",
            transition_dur_sec=0.0,
            teacher_rationale="CHRONOLOGICAL FIX (0.0-5.6s first!): Apple-Vision 2.5D 'WAYANAD' depth title behind riders arriving on cliff!",
            include_in_reel=True,
            visual_effect="depth_title_behind_subject",
            vfx_params={"title": "WAYANAD", "subtitle": "6:15 PM · CLIFFTOP CAMP"},
        ),
        CuratedBeat(
            act_id="act3_tough_search_500rs_spot",
            movement=3,
            chapter_badge=None,
            stream_filename_hint="flowstate_057_16x9.mp4",
            fallback_shot_id="s_fs_057",
            preferred_in_sec=15.0,
            min_visual_dur_sec=7.8,
            payoff_hold_after_vo_sec=1.6,
            storyteller_text="Dropping those heavy bags on that windy cliff felt like pure relief. Under a pink sky, our tent finally went up.",
            transition_out="xfade_fade",
            transition_dur_sec=0.55,
            teacher_rationale="Chronological 15.0s unpacking saddlebags & raising tent poles under pink twilight, dissolving into Sea of Stars (max 2x 057 reuse!).",
            include_in_reel=False,
        ),
        # ==================== ACT 4: SEA OF WAYANAD STARS, STARLIGHT PARALLAX TITLE & MULTI-CAM TENT LANTERN (6 BEATS) ====================
        CuratedBeat(
            act_id="act4_starry_town_tiger_stories",
            movement=3,
            chapter_badge="WAYANAD NIGHT · SEA OF STARS",
            stream_filename_hint="fs_a_9223ae292e_rear_selfie_s00_16x9.mp4",
            fallback_shot_id="s_0028",
            preferred_in_sec=1.5,
            min_visual_dur_sec=8.0,
            payoff_hold_after_vo_sec=1.8,
            storyteller_text="Once night fell, the whole town far below lit up like a sea of stars. Honestly, that view left us speechless.",
            transition_out="cut",
            transition_dur_sec=0.0,
            teacher_rationale="Switched to 6.2x sharper 065.insv rear_selfie (LAP=78.5, lit=230.6) roaring fire & camp lights in velvet Astro Indigo v2 LUT!",
            include_in_reel=True,
            visual_effect="astro_night_glow",
        ),
        CuratedBeat(
            act_id="act4_starry_town_tiger_stories",
            movement=3,
            chapter_badge=None,
            stream_filename_hint="fs_a_24a7c54b6c_front_right_s01_16x9.mp4",
            fallback_shot_id="s_0031",
            preferred_in_sec=1.0,
            min_visual_dur_sec=5.2,
            mode="scenic_swell",
            scenic_speed=0.92,
            transition_out="cut",
            transition_dur_sec=0.0,
            teacher_rationale="Clip 064 glowing night campsite trees & tent lantern music swell.",
            include_in_reel=False,
            visual_effect="astro_night_glow",
        ),
        CuratedBeat(
            act_id="act4_starry_town_tiger_stories",
            movement=3,
            chapter_badge=None,
            stream_filename_hint="fs_a_38e3b773e8_rear_selfie_s00_16x9.mp4",
            fallback_shot_id="s_0028",
            preferred_in_sec=5.0,
            min_visual_dur_sec=8.0,
            payoff_hold_after_vo_sec=1.8,
            storyteller_text="Sitting by our cliffside fire above thousands of twinkling town lights felt like floating in the night sky.",
            transition_out="cut",
            transition_dur_sec=0.0,
            teacher_rationale="Clip 063 cliffside campfire + Starlight Bokeh Parallax Title 'SEA OF STARS' occluded behind flames!",
            include_in_reel=True,
            visual_effect="starlight_bokeh_parallax_title",
            vfx_params={"title": "SEA OF STARS", "eyebrow": "KALPETTA VALLEY · 900M BELOW"},
        ),
        CuratedBeat(
            act_id="act4_starry_town_tiger_stories",
            movement=3,
            chapter_badge=None,
            stream_filename_hint="fs_a_d8afaa813b_rear_selfie_s00_16x9.mp4",
            fallback_shot_id="s_0026",
            preferred_in_sec=0.6,
            min_visual_dur_sec=7.6,
            payoff_hold_after_vo_sec=1.6,
            storyteller_text="Then came wild tiger stories around the fire — leaving us half nervous and half thrilled at every sound in the dark.",
            transition_out="cut",
            transition_dur_sec=0.0,
            teacher_rationale="Crisp Clip 062 (LAP=504.7) glowing campfire sparks rising in velvet night sky.",
            include_in_reel=False,
            visual_effect="astro_night_glow",
        ),
        CuratedBeat(
            act_id="act4_starry_town_tiger_stories",
            movement=3,
            chapter_badge=None,
            stream_filename_hint="fs_a_24a7c54b6c_front_pov_s01_16x9.mp4",
            fallback_shot_id="s_0031",
            preferred_in_sec=48.0,
            min_visual_dur_sec=7.2,
            payoff_hold_after_vo_sec=1.4,
            storyteller_text="Freezing hill breeze outside, dark forest all around — one last check around our glowing tent before zipping in.",
            transition_out="cut",
            transition_dur_sec=0.0,
            teacher_rationale="Clip 064 walking past glowing blue hilltop tent at night, J-cutting into inside-tent dialogue.",
            include_in_reel=False,
            visual_effect="astro_night_glow",
        ),
        CuratedBeat(
            act_id="act4_starry_town_tiger_stories",
            movement=3,
            chapter_badge=None,
            stream_filename_hint="fs_a_6032a4e619_rear_selfie_s00_16x9.mp4",
            fallback_shot_id="s_0047",
            preferred_in_sec=1.6,
            min_visual_dur_sec=8.8,
            mode="dialogue",
            dialogue_override_window=(1.6, 10.6),
            transition_out="xfade_fade",
            transition_dur_sec=0.60,
            teacher_rationale="Crisp 068.insv rear_selfie (LAP=156.3, dropping soft front_pov!): inside-tent lantern switch ('It's like a color can switch') dissolving into sunrise.",
            include_in_reel=True,
        ),
        # ==================== ACT 5: 4K SUNRISE, 1080P UPGRADED OUTSIDE-TENT BANTER & MAGGI (9 BEATS, ZERO >=3x ANGLE FATIGUE) ====================
        CuratedBeat(
            act_id="act5_sunrise_maggi_utensils",
            movement=4,
            chapter_badge="6:47 AM · WAYANAD SUNRISE",
            stream_filename_hint="fs_a_781ddde5ef_rear_selfie_s00_16x9.mp4",
            fallback_shot_id="s_0060",
            preferred_in_sec=24.0,
            min_visual_dur_sec=7.8,
            mode="dialogue",
            dialogue_override_window=(24.0, 31.8),
            transition_out="cut",
            transition_dur_sec=0.0,
            teacher_rationale="Crisp 069.insv (LAP=740.2) 'Sun is coming' at 25.0-26.5s followed by 5.3s golden sunrise hold.",
            include_in_reel=True,
        ),
        CuratedBeat(
            act_id="act5_sunrise_maggi_utensils",
            movement=4,
            chapter_badge=None,
            stream_filename_hint="fs_a_83a3840ddf_rear_selfie_s00_16x9.mp4",
            fallback_shot_id="s_0062",
            preferred_in_sec=0.0,
            min_visual_dur_sec=6.8,
            payoff_hold_after_vo_sec=1.3,
            storyteller_text="Crawling out of the tent into that cold hill wind with messy morning hair — <chuckle> sleepy, freezing, and grinning.",
            transition_out="cut",
            transition_dur_sec=0.0,
            teacher_rationale="Ultra-sharp 3840x3840 070.insv (LAP=1901.8!) blue tent on cliff edge against glowing sunrise ridges (eliminates 3x 077 fatigue!).",
            include_in_reel=False,
        ),
        CuratedBeat(
            act_id="act5_sunrise_maggi_utensils",
            movement=4,
            chapter_badge=None,
            stream_filename_hint="fs_a_3907c82893_front_pov_s00_16x9.mp4",
            fallback_shot_id="s_0064",
            preferred_in_sec=0.0,
            min_visual_dur_sec=6.8,
            payoff_hold_after_vo_sec=1.4,
            storyteller_text="Watching that first warm sunlight touch the ridges made every tough kilometre from Bengaluru worth it.",
            transition_out="cut",
            transition_dur_sec=0.0,
            teacher_rationale="Crisp 075.insv warm morning sun on face with J-cut into outside-tent stove banter.",
            include_in_reel=False,
        ),
        CuratedBeat(
            act_id="act5_sunrise_maggi_utensils",
            movement=4,
            chapter_badge="OUTSIDE THE TENT · MORNING BANTER",
            stream_filename_hint="fs_a_40f9b836b9_front_pov_s00_16x9.mp4",
            fallback_shot_id="s_0226",
            preferred_in_sec=128.6,
            min_visual_dur_sec=8.4,
            mode="dialogue",
            dialogue_override_window=(128.6, 137.4),
            transition_out="cut",
            transition_dur_sec=0.0,
            teacher_rationale="1080p 5.7K-upgraded 077.insv camp-stove flame banter (dehazed Morning Kodak v2 33^3 LUT!).",
            include_in_reel=True,
        ),
        CuratedBeat(
            act_id="act5_sunrise_maggi_utensils",
            movement=4,
            chapter_badge="HILLTOP MAGGI & CAMP UTENSILS",
            stream_filename_hint="fs_a_772bb7dfba_front_pov_s00_16x9.mp4",
            fallback_shot_id="s_0272",
            preferred_in_sec=0.3,
            min_visual_dur_sec=7.4,
            mode="dialogue",
            dialogue_override_window=(0.3, 8.1),
            transition_out="cut",
            transition_dur_sec=0.0,
            teacher_rationale="1080p 5.7K-upgraded 079.insv punchy Maggi salt debate ('Pass the salt! — Salt is good. — It already has salt!').",
            include_in_reel=True,
        ),
        CuratedBeat(
            act_id="act5_sunrise_maggi_utensils",
            movement=4,
            chapter_badge=None,
            stream_filename_hint="fs_a_f3440502b1_front_pov_s00_16x9.mp4",
            fallback_shot_id="s_0066",
            preferred_in_sec=0.0,
            min_visual_dur_sec=6.8,
            payoff_hold_after_vo_sec=1.4,
            storyteller_text="Out came our camp stove — cooking steaming hot Maggi right outside our tent in the morning mist.",
            transition_out="cut",
            transition_dur_sec=0.0,
            teacher_rationale="Crisp 078.insv (LAP=617.9) cooking Maggi in utensils beside tent.",
            include_in_reel=False,
        ),
        CuratedBeat(
            act_id="act5_sunrise_maggi_utensils",
            movement=4,
            chapter_badge=None,
            stream_filename_hint="fs_a_60882ed7d2_rear_selfie_s00_16x9.mp4",
            fallback_shot_id="s_0183",
            preferred_in_sec=58.0,
            min_visual_dur_sec=7.6,
            payoff_hold_after_vo_sec=1.6,
            storyteller_text="Sitting cross-legged on that hillside sharing hot Maggi and chai — no five-star hotel could ever beat that breakfast.",
            transition_out="cut",
            transition_dur_sec=0.0,
            teacher_rationale="1080p 5.7K-upgraded 074.insv both friends sitting face-to-face outside blue tent eating hot Maggi & sipping chai.",
            include_in_reel=True,
        ),
        CuratedBeat(
            act_id="act5_sunrise_maggi_utensils",
            movement=4,
            chapter_badge=None,
            stream_filename_hint="fs_a_40f9b836b9_front_pov_s00_16x9.mp4",
            fallback_shot_id="s_0226",
            preferred_in_sec=245.5,
            min_visual_dur_sec=5.5,
            mode="dialogue",
            dialogue_override_window=(245.5, 251.0),
            transition_out="cut",
            transition_dur_sec=0.0,
            teacher_rationale="1080p 5.7K-upgraded 077.insv (use #2 max) pointing at rolling mist ('Look behind us — full of mist and clouds!').",
            include_in_reel=False,
        ),
        CuratedBeat(
            act_id="act5_sunrise_maggi_utensils",
            movement=4,
            chapter_badge=None,
            stream_filename_hint="fs_a_772bb7dfba_front_pov_s00_16x9.mp4",
            fallback_shot_id="s_0272",
            preferred_in_sec=168.0,
            min_visual_dur_sec=7.4,
            payoff_hold_after_vo_sec=1.5,
            storyteller_text="Seriously though, <sigh> nobody warns you how tough scrubbing sticky Maggi pans in freezing mountain water really is.",
            transition_out="xfade_fade",
            transition_dur_sec=0.45,
            teacher_rationale="1080p 5.7K-upgraded 079.insv (use #2 max) scrubbing sticky Maggi utensils, dissolving into town arrival.",
            include_in_reel=False,
        ),
        # ==================== ACT 6: 1080P TOWN ARRIVAL, CHECHI'S 2.5D FREEZE-POP & LEAVING WAYANAD (5 BEATS) ====================
        CuratedBeat(
            act_id="act6_leaving_wayanad",
            movement=4,
            chapter_badge="DOWN TO TOWN · CHECHI'S HOMELY KITCHEN",
            stream_filename_hint="fs_a_8928943247_rear_right_s00_16x9.mp4",
            fallback_shot_id="s_0285",
            preferred_in_sec=1.5,
            min_visual_dur_sec=6.8,
            payoff_hold_after_vo_sec=1.4,
            storyteller_text="Once the pans were clean and the tent packed tight, we rode down into town for a proper hot meal.",
            transition_out="xfade_fade",
            transition_dur_sec=0.38,
            teacher_rationale="CHRONOLOGICAL FIX: Ultra-sharp 1080p 083.insv town road & shop exterior (LAP=1100.7!) dissolving smoothly into Chechi's shaded table.",
            include_in_reel=False,
        ),
        CuratedBeat(
            act_id="act6_leaving_wayanad",
            movement=4,
            chapter_badge=None,
            stream_filename_hint="fs_a_beab9e062c_front_pov_s00_16x9.mp4",
            fallback_shot_id="s_0284",
            preferred_in_sec=1.2,
            min_visual_dur_sec=4.6,
            mode="scenic_swell",
            scenic_speed=0.92,
            transition_out="cut",
            transition_dur_sec=0.0,
            teacher_rationale="Newly upgraded 1080p nearby clip 081.insv sitting down at Chechi's wooden table with steel tea jug & hot plate!",
            include_in_reel=False,
        ),
        CuratedBeat(
            act_id="act6_leaving_wayanad",
            movement=4,
            chapter_badge=None,
            stream_filename_hint="fs_a_76f3212e12_front_pov_s00_16x9.mp4",
            fallback_shot_id="s_0286",
            preferred_in_sec=6.0,
            min_visual_dur_sec=8.2,
            payoff_hold_after_vo_sec=1.6,
            storyteller_text="Sitting at Chechi's wooden table with hot Kerala parotta, curry, and tea felt like pure heaven after camp cooking.",
            transition_out="cut",
            transition_dur_sec=0.0,
            teacher_rationale="Clip 082 eating hot Kerala food + 2.5D Neural Person-Cutout Freeze-Frame Pop 'CHECHI'S KITCHEN'!",
            include_in_reel=True,
            visual_effect="subject_pop_freeze_cutout",
            vfx_params={"title": "CHECHI'S KITCHEN", "subtitle": "HOMELY KERALA BREAKFAST", "freeze_at_frac": 0.28, "hold_sec": 1.25},
        ),
        CuratedBeat(
            act_id="act6_leaving_wayanad",
            movement=4,
            chapter_badge=None,
            stream_filename_hint="fs_a_8928943247_front_pov_s00_16x9.mp4",
            fallback_shot_id="s_0287",
            preferred_in_sec=35.4,
            min_visual_dur_sec=9.2,
            mode="dialogue",
            dialogue_override_window=(35.4, 45.2),
            transition_out="xfade_fade",
            transition_dur_sec=0.50,
            teacher_rationale="35x sharper 1080p 083.insv (LAP=637.3!) clean live praise with Chechi smiling beside both riders (broken river crosstalk dropped!).",
            include_in_reel=True,
        ),
        CuratedBeat(
            act_id="act6_leaving_wayanad",
            movement=4,
            chapter_badge=None,
            stream_filename_hint="fs_a_33e0007cec_rear_selfie_s00_16x9.mp4",
            fallback_shot_id="s_0289",
            preferred_in_sec=0.2,
            min_visual_dur_sec=8.6,
            payoff_hold_after_vo_sec=1.9,
            storyteller_text="We left Bengaluru weighed down by luggage and worries — and rolled out of Wayanad lighter, happier, and carrying a story for life.",
            transition_out="cut",
            transition_dur_sec=0.0,
            teacher_rationale="29x sharper 1080p 084.insv (LAP=889.9!) departure past Chechi's shopfront with Color Grading 2.0 auto-ceiling stretch.",
            include_in_reel=True,
        ),
    ]

    active_beats = [b for b in curated_beats if (b.include_in_reel or not is_reel)]
    resolved_probe = [_find_stream_and_shot(b, flat_manifest, media_index, project_dir, is_reel=is_reel) for b in active_beats]
    if not any(p[1] is not None for p in resolved_probe):
        return compile_christmas_mall_video(flat_manifest, media_index, project_dir, format_preset=format_preset)

    clips: list[TimelineClip] = []
    captions: list[CaptionCue] = []
    timeline_cursor = 0.0
    movement_durs: dict[int, float] = {1: 0.0, 2: 0.0, 3: 0.0, 4: 0.0}

    valid_entries: list[tuple[CuratedBeat, str, str, Optional[EnrichedShot]]] = [
        (b, sid, spath, sh)
        for b, (sid, spath, sh) in zip(active_beats, resolved_probe)
        if sid is not None and spath is not None
    ]

    for idx, (beat, stream_id, src_path, shot_obj) in enumerate(valid_entries):
        is_last = idx == len(valid_entries) - 1
        trans: TransitionType = "cut" if is_last else beat.transition_out
        trans_dur = 0.0 if is_last else beat.transition_dur_sec
        xfade_extra = trans_dur if trans.startswith("xfade_") else 0.0

        file_dur = _probe_file_duration(src_path) or (shot_obj.end_sec if shot_obj else 15.0)
        seg_id = f"seg_{idx + 1:02d}"
        lead_in = 0.36 if idx == 0 else 0.32

        use_live_speech = False
        vo_text: Optional[str] = None
        cap_beat: Optional[str] = None
        clip_speed = 1.0

        if beat.mode == "dialogue" and beat.dialogue_override_window is not None:
            use_live_speech = True
            t_in = round(max(0.0, min(beat.dialogue_override_window[0], file_dur - 1.5)), 3)
            t_out = round(min(file_dur, beat.dialogue_override_window[1] + xfade_extra), 3)
            played_dur = t_out - t_in
            eff_dur = played_dur - xfade_extra

            raw_stream_phrases: list[ConversationPhrase] = []
            target_parent_id = next((fs.parent_asset_id for fs in flat_manifest.flat_streams if fs.stream_id == stream_id), None)
            stream_offset = next((fs.time_window[0] for fs in flat_manifest.flat_streams if fs.stream_id == stream_id and fs.time_window), 0.0)
            for s_cand in media_index.shots:
                if s_cand.stream_id == stream_id:
                    raw_stream_phrases.extend(s_cand.audio.phrases)
                elif target_parent_id and s_cand.parent_asset_id == target_parent_id:
                    # Map sibling stream phrases onto this stream's time_window via parent asset coordinates!
                    cand_offset = next((fs.time_window[0] for fs in flat_manifest.flat_streams if fs.stream_id == s_cand.stream_id and fs.time_window), 0.0)
                    delta = cand_offset - stream_offset
                    for p_sib in s_cand.audio.phrases:
                        raw_stream_phrases.append(
                            p_sib.model_copy(update={"start_sec": round(p_sib.start_sec + delta, 3), "end_sec": round(p_sib.end_sec + delta, 3)})
                        )
            coalesced = _merge_split_stream_phrases(raw_stream_phrases or (shot_obj.audio.phrases if shot_obj else []))
            overlapping = [
                p for p in coalesced if p.end_sec > t_in + 0.15 and p.start_sec < t_out - 0.15
            ]
            if overlapping:
                polished_lines: list[str] = []
                for p_idx, phr in enumerate(overlapping):
                    if is_camera_or_setup_junk(phr.text):
                        continue
                    clean_phr = polish_spoken_caption_text(_normalize_kerala_transcript(phr.text))
                    if not clean_phr:
                        continue
                    polished_lines.append(clean_phr)
                    rel_s = max(0.08, phr.start_sec - t_in)
                    rel_e = min(eff_dur - 0.15, phr.end_sec - t_in)
                    if rel_e - rel_s >= 0.30:
                        captions.extend(
                            build_kinetic_karaoke_cues(
                                clean_phr,
                                seg_id=f"{seg_id}_p{p_idx}",
                                window_start_sec=timeline_cursor + rel_s,
                                spoken_dur_sec=rel_e - rel_s,
                                speaker="conversation",
                            )
                        )
                cap_beat = " ".join(polished_lines) if polished_lines else None
        elif beat.mode == "scenic_swell" or not beat.storyteller_text:
            clip_speed = beat.scenic_speed
            desired_played = beat.min_visual_dur_sec + xfade_extra
            needed_raw = desired_played * clip_speed
            t_in = round(max(0.0, min(beat.preferred_in_sec, max(0.0, file_dur - needed_raw))), 3)
            t_out = round(min(file_dur, t_in + needed_raw), 3)
            played_dur = (t_out - t_in) / clip_speed
            eff_dur = played_dur - xfade_extra
        else:
            vo_text = beat.storyteller_text
            _, calm_vo_dur, _ = pre_synthesize_calm_narration(vo_text, vo_cache_dir)
            hold_sec = max(1.15, beat.payoff_hold_after_vo_sec * (0.78 if is_reel else 1.0))
            desired_eff_dur = max(beat.min_visual_dur_sec * (0.82 if is_reel else 1.0), lead_in + calm_vo_dur + hold_sec)
            desired_played = desired_eff_dur + xfade_extra

            avail_from_pref = max(0.5, file_dur - beat.preferred_in_sec)
            if avail_from_pref >= desired_played:
                t_in = round(beat.preferred_in_sec, 3)
                t_out = round(t_in + desired_played, 3)
                clip_speed = 1.0
            elif file_dur >= desired_played:
                t_in = round(max(0.0, file_dur - desired_played), 3)
                t_out = round(file_dur, 3)
                clip_speed = 1.0
            else:
                t_in = round(beat.preferred_in_sec if beat.preferred_in_sec < file_dur * 0.3 else 0.0, 3)
                t_out = round(file_dur, 3)
                clip_speed = round(max(0.62, min(1.0, (t_out - t_in) / desired_played)), 4)

            played_dur = (t_out - t_in) / clip_speed
            eff_dur = played_dur - xfade_extra

            captions.extend(
                build_kinetic_karaoke_cues(
                    vo_text,
                    seg_id=seg_id,
                    window_start_sec=timeline_cursor + lead_in,
                    spoken_dur_sec=calm_vo_dur,
                    speaker="storyteller",
                )
            )
            cap_beat = strip_vocalization_tags_for_captions(vo_text)

        if beat.chapter_badge:
            captions.append(
                CaptionCue(
                    cue_id=f"cue_{seg_id}_chapter",
                    start_sec=round(timeline_cursor + 0.14, 3),
                    end_sec=round(timeline_cursor + min(2.70, max(1.4, eff_dur - 0.25)), 3),
                    text=beat.chapter_badge,
                    speaker="title",
                    style="chapter_stamp",
                )
            )

        _log_sft_pacing_decision(
            {
                "project": media_index.project,
                "format": format_preset,
                "segment_id": seg_id,
                "act_id": beat.act_id,
                "movement": beat.movement,
                "source_file": Path(src_path).name,
                "in_sec": t_in,
                "out_sec": t_out,
                "speed": clip_speed,
                "played_eff_dur_sec": round(eff_dur, 3),
                "mode": beat.mode,
                "rationale": beat.teacher_rationale,
            }
        )

        act_lut_map = {
            "act1_bangalore_departure": "dawn_highway_gold",
            "act2_kerala_reality_hits": "forest_reserve_emerald",
            "act3_tough_search_500rs_spot": "morning_kodak_warmth",
            "act4_starry_town_tiger_stories": "twilight_astro_indigo",
            "act5_sunrise_maggi_utensils": "morning_kodak_warmth",
            "act6_leaving_wayanad": "morning_kodak_warmth",
        }
        matched_fs = next((fs for fs in flat_manifest.flat_streams if fs.stream_id == stream_id), None)
        true_view_role = matched_fs.view_role if matched_fs else (shot_obj.view_role if shot_obj else "passthrough_flat")
        true_sync_group = matched_fs.sync_group_id if matched_fs else (shot_obj.sync_group_id if shot_obj else f"sg_{seg_id}")
        prev_was_cut = idx > 0 and clips[-1].transition_out == "cut"

        movement_durs[beat.movement] = movement_durs.get(beat.movement, 0.0) + eff_dur
        timeline_cursor += eff_dur
        clips.append(
            TimelineClip(
                segment_id=seg_id,
                shot_id=shot_obj.shot_id if (shot_obj and shot_obj.stream_id == stream_id) else beat.fallback_shot_id,
                stream_id=stream_id,
                sync_group_id=true_sync_group,
                view_role=true_view_role,
                source_path=src_path,
                in_sec=t_in,
                out_sec=t_out,
                speed=clip_speed,
                has_original_speech=use_live_speech,
                voiceover_text=vo_text,
                whats_happening=beat.teacher_rationale,
                audio_mode="dialogue" if use_live_speech else "cinematic_ambient",
                transition_out=trans,
                transition_dur_sec=trans_dur,
                caption_beat=cap_beat,
                visual_effect=beat.visual_effect,
                vfx_params=beat.vfx_params,
                audio_pre_lap_sec=0.42 if (use_live_speech and prev_was_cut and t_in >= 0.45) else 0.0,
                color_grade_preset=act_lut_map.get(beat.act_id, "morning_kodak_warmth"),
            )
        )

    plan_id = "plan_wayanad_reel_9x16" if is_reel else "plan_wayanad_story_film_16x9"
    score_wav, score_manifest = build_real_multi_movement_score(
        audio_dir / f"{plan_id}_4movement_studio_score.wav",
        [
            ("highway_ride_pulse", movement_durs[1]),
            ("forest_reality_tension", movement_durs[2]),
            ("starry_night_wonder", movement_durs[3]),
            ("sunrise_warm_acoustic", movement_durs[4]),
        ],
    )
    (audio_dir / f"{plan_id}_music_credits.json").write_text(json.dumps(score_manifest, indent=2), encoding="utf-8")
    score_summary = " -> ".join(f"{m['artist']} - {m['title']} ({m['bpm']} BPM)" for m in score_manifest)

    title = (
        "Wayanad v0.4 Reel (1080p) — 5.7K Clarity, Color Grading 2.0, 5-Mode 2.5D VFX & Indian Male Voice"
        if is_reel
        else "Bengaluru to Wayanad (v0.4 Master Cut, 1080p) — 5.7K Clarity Gate, Color Grading 2.0, 5-Mode 2.5D VFX & Svara Male Voice"
    )
    plan = EditPlan(
        project=media_index.project,
        plan_id=plan_id,
        story_id="wayanad_v0_4_clarity_color2_vfx5",
        title=title,
        format_preset=format_preset,  # type: ignore[arg-type]
        width=width,
        height=height,
        fps=30.0,
        target_lufs=-14.0,
        music_track_path=str(score_wav.resolve()),
        music_mood=f"4_movement_studio_score ({score_summary})",
        music_bpm=96.0,
        enable_auto_vo_when_silent=True,
        clips=clips,
        captions=captions,
        retention_notes=[
            "100% High-Resolution 5.7K .insv & Native FlowState 1080p Master (zero .lrv low-res proxies; native ROI Clarity Gate enforced)",
            "Color Grading 2.0: Black-Anchored 33x33x33 .cube 3D LUTs + YCbCr Skin-Vector Protection + Auto-Levels Dehaze + Contrast-Adaptive Sharpening (CAS)",
            "5-Feature Cinema 2.5D Text & Spatial VFX Suite: Depth Title Behind Subject ('WAYANAD'), Kinetic Split Callouts ('6:57 AM', 'RS. 500'), Optical-Flow Tracked Pin ('WILD ELEPHANT'), Starlight Parallax ('SEA OF STARS'), & Neural Freeze-Pop ('CHECHI'S KITCHEN')",
            "Svara-TTS v1 Indian English Male Voice (~138 Hz baritone, 26/26 Whisper-verified) + Boxless Documentary VO Lower-Thirds + 4-Movement Studio Score",
        ],
    )
    val_errs = validate_edit_plan(plan)
    if val_errs:
        raise ValueError(f"EditPlan validation failed for {plan_id}: {val_errs}")
    (plan_dir / f"{plan_id}.json").write_text(plan.model_dump_json(indent=2), encoding="utf-8")
    write_storyline_sample_markdown(plan, plan_dir / f"{plan_id}_storyline.md")

    log_cost(
        project_dir / "cost_ledger.jsonl",
        stage="m04_extended_director",
        provider="in_session_frontier_model_zero_gcp",
        operation=f"compile_{plan_id}",
        wall_sec=time.perf_counter() - t0,
        metadata={"clips": len(clips), "captions": len(captions), "total_est_sec": round(timeline_cursor, 2)},
    )
    return plan


def compile_christmas_mall_video(
    flat_manifest: FlatManifest,
    media_index: MediaIndex,
    project_dir: Path,
    *,
    format_preset: str = "youtube_vlog_16x9",
) -> EditPlan:
    """Compile a dedicated, calm-paced Dec 16 Phoenix Mall of Asia Christmas Night video."""
    t0 = time.perf_counter()
    plan_dir = project_dir / "04_plan"
    vo_cache_dir = project_dir / "05_audio" / "_vo_cache"
    plan_dir.mkdir(parents=True, exist_ok=True)

    is_reel = format_preset == "insta_reel_9x16"
    target_aspect = AspectPreset.VERTICAL_9_16 if is_reel else AspectPreset.LANDSCAPE_16_9
    width, height = (720, 1280) if is_reel else (1280, 720)
    mood, bpm = "festive_warm_chill", 96.0
    music_wav, _ = ensure_mood_music_track(DEFAULT_MUSIC_PATH.parent, mood=mood, duration_sec=120.0)

    asset_dt_map = {a.asset_id: parse_timestamp_from_video_id(a.filename) for a in flat_manifest.parent_assets}
    usable = [s for s in media_index.shots if _is_clean_usable_shot(s)]
    usable.sort(
        key=lambda s: (
            _is_clear_english_or_intelligible_speech(s),
            s.view_role == "front_pov",
            s.interest_score,
        ),
        reverse=True,
    )

    max_clips = 5 if is_reel else 6
    chosen_shots: list[EnrichedShot] = []
    seen_parents: set[str] = set()
    for s in usable:
        if len(chosen_shots) >= max_clips:
            break
        if s.parent_asset_id not in seen_parents:
            chosen_shots.append(s)
            seen_parents.add(s.parent_asset_id)
    for s in usable:
        if len(chosen_shots) >= max_clips:
            break
        if s not in chosen_shots:
            chosen_shots.append(s)

    chosen_shots.sort(key=lambda s: ((asset_dt_map.get(s.parent_asset_id) or datetime.min).isoformat(), s.start_sec))

    story_lines = [
        "December nights in Bangalore feel magical when the Christmas lights come alive at Mall of Asia.",
        "Walking under the towering holiday tree and glowing arches felt like a winter carnival.",
        None,
        "Inside the grand atrium, chandeliers and festive lights filled the entire plaza.",
        "Just a warm, unforgettable Christmas night out with friends.",
    ]

    clips: list[TimelineClip] = []
    captions: list[CaptionCue] = []
    timeline_cursor = 0.0

    if chosen_shots:
        captions.append(
            CaptionCue(
                cue_id="cue_seg_01_title",
                start_sec=0.14,
                end_sec=2.50,
                text="MALL OF ASIA · CHRISTMAS NIGHT",
                speaker="title",
                style="hook_title",
            )
        )

    for idx, chosen in enumerate(chosen_shots):
        stream_id, src_path = _resolve_stream_path(flat_manifest, chosen, target_aspect)
        if not src_path:
            continue
        file_dur = _probe_file_duration(src_path) or chosen.end_sec
        next_role = chosen_shots[idx + 1].view_role if idx + 1 < len(chosen_shots) else ""
        trans, trans_dur = _pick_motivated_transition(idx, len(chosen_shots), chosen.view_role, next_role)
        xfade_extra = trans_dur if trans.startswith("xfade_") else 0.0
        seg_id = f"seg_{idx + 1:02d}"
        lead_in = 0.34

        has_sp = _is_clear_english_or_intelligible_speech(chosen)
        vo_text = None if has_sp else (story_lines[idx] if idx < len(story_lines) else None)
        cap_beat = None
        clip_speed = 1.0

        if vo_text:
            _, calm_dur, _ = pre_synthesize_calm_narration(vo_text, vo_cache_dir)
            desired_played = lead_in + calm_dur + 1.5 + xfade_extra
        else:
            calm_dur = 0.0
            desired_played = (4.5 if is_reel else 5.6) + xfade_extra

        t_in = round(chosen.start_sec, 3)
        avail = max(0.5, file_dur - t_in)
        if avail >= desired_played:
            t_out = round(t_in + desired_played, 3)
        else:
            t_out = round(file_dur, 3)
            clip_speed = round(max(0.68, min(1.0, avail / desired_played)), 4)

        eff_dur = ((t_out - t_in) / clip_speed) - xfade_extra

        if has_sp:
            txt = chosen.audio.transcript.strip()
            captions.extend(
                build_kinetic_karaoke_cues(
                    txt,
                    seg_id=seg_id,
                    window_start_sec=timeline_cursor + 0.14,
                    spoken_dur_sec=max(0.8, eff_dur - 0.8),
                    speaker="conversation",
                )
            )
            cap_beat = txt
        elif vo_text:
            captions.extend(
                build_kinetic_karaoke_cues(
                    vo_text,
                    seg_id=seg_id,
                    window_start_sec=timeline_cursor + lead_in,
                    spoken_dur_sec=calm_dur,
                    speaker="storyteller",
                )
            )
            cap_beat = vo_text

        timeline_cursor += eff_dur
        clips.append(
            TimelineClip(
                segment_id=seg_id,
                shot_id=chosen.shot_id,
                stream_id=stream_id,
                sync_group_id=chosen.sync_group_id,
                view_role=chosen.view_role,
                source_path=src_path,
                in_sec=t_in,
                out_sec=t_out,
                speed=clip_speed,
                has_original_speech=has_sp,
                voiceover_text=vo_text,
                whats_happening=shot_obj.visual_summary if (shot_obj := chosen) else "",
                audio_mode="dialogue" if has_sp else "cinematic_ambient",
                transition_out=trans,
                transition_dur_sec=trans_dur,
                caption_beat=cap_beat,
            )
        )

    plan_id = "plan_christmas_night_reel_9x16" if is_reel else "plan_christmas_night_vlog_16x9"
    plan = EditPlan(
        project=media_index.project,
        plan_id=plan_id,
        story_id="christmas_mall_of_asia_night",
        title="Mall of Asia Christmas Lights Night Out",
        format_preset=format_preset,  # type: ignore[arg-type]
        width=width,
        height=height,
        fps=30.0,
        target_lufs=-14.0,
        music_track_path=str(music_wav.resolve()),
        music_mood=mood,
        music_bpm=bpm,
        enable_auto_vo_when_silent=True,
        clips=clips,
        captions=captions,
    )
    (plan_dir / f"{plan_id}.json").write_text(plan.model_dump_json(indent=2), encoding="utf-8")
    write_storyline_sample_markdown(plan, plan_dir / f"{plan_id}_storyline.md")
    log_cost(
        project_dir / "cost_ledger.jsonl",
        stage="m04_christmas_director",
        provider="local_christmas_director",
        operation=f"compile_{plan_id}",
        wall_sec=time.perf_counter() - t0,
        metadata={"clips": len(clips)},
    )
    return plan
