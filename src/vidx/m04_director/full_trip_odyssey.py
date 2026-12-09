"""Module 04B — 5-Chapter South India Mountain Bike Trip Odyssey Director (`Wayanad -> Ooty -> Kinnakorai -> Kodaikanal -> Poondi`).

Compiles the complete multi-day expedition (`2025-12-21 .. 2025-12-28`, strictly excluding `2025-12-16` Christmas files)
into both:
- `plan_full_bike_trip_odyssey_16x9` (`1920x1080` 5-Chapter Master Documentary Film, ~47 beats)
- `plan_full_bike_trip_reel_9x16` (`1080x1920` Native-Vertical 5-Summit Highlight Reel, ~22 beats)

Every beat is tailored to the natural breath-paced duration of the upgraded `Qwen3-TTS 1.7B` expressive creator voice clone,
graded with Neutral-Axis-Locked Color Grading 3.0, and accented with 5-mode 2.5D spatial cinema VFX.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any, Optional

from vidx.core.schemas import (
    AspectPreset,
    CaptionCue,
    EditPlan,
    FlatManifest,
    FlatStream,
    ProjectionType,
    ReframeRecipe,
    SourceAsset,
    TimelineClip,
)
from vidx.m04_director.director import validate_edit_plan
from vidx.m05_audio.audio import DEFAULT_MUSIC_PATH, build_kinetic_karaoke_cues
from vidx.m05_audio.music_gen import ensure_default_music_track
from vidx.m05_audio.storyteller_tts import pre_synthesize_calm_narration


def _probe_video_meta(path: Path) -> tuple[float, int, int, float]:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height,r_frame_rate:format=duration",
        "-of",
        "default=noprint_wrappers=1",
        str(path),
    ]
    p = subprocess.run(cmd, capture_output=True, text=True)
    w, h, dur, fps = 1920, 1080, 10.0, 30.0
    for line in p.stdout.splitlines():
        if line.startswith("width="):
            w = int(line.split("=")[1])
        elif line.startswith("height="):
            h = int(line.split("=")[1])
        elif line.startswith("duration="):
            try:
                dur = float(line.split("=")[1])
            except ValueError:
                pass
        elif line.startswith("r_frame_rate="):
            num_den = line.split("=")[1].split("/")
            try:
                fps = round(float(num_den[0]) / max(1.0, float(num_den[1])), 2) if len(num_den) == 2 else float(num_den[0])
            except ValueError:
                fps = 30.0
    return dur, w, h, fps


def build_full_trip_flat_manifest(project_dir: Path) -> FlatManifest:
    """Build a complete `FlatManifest` for `projects/full_bike_trip_film/01_flat_streams`."""
    flat_dir = project_dir / "01_flat_streams"
    parent_assets: dict[str, SourceAsset] = {}
    flat_streams: list[FlatStream] = []

    for mp4 in sorted(flat_dir.glob("*.mp4")):
        if mp4.name.startswith("vfx_"):
            continue
        dur, w, h, fps = _probe_video_meta(mp4)
        is_9x16 = mp4.name.endswith("_9x16.mp4")
        aspect = AspectPreset.VERTICAL_9_16 if is_9x16 else AspectPreset.LANDSCAPE_16_9

        base_stem = mp4.stem.replace("_16x9", "").replace("_9x16", "")
        if "front_pov" in base_stem:
            role = "front_pov"
        elif "rear_selfie" in base_stem:
            role = "rear_selfie"
        elif "rear_right" in base_stem:
            role = "rear_right"
        elif "vista" in base_stem:
            role = "front_pov"
        else:
            role = "front_pov"

        parent_key = (
            base_stem.replace("_front_pov", "")
            .replace("_rear_selfie", "")
            .replace("_rear_right", "")
            .replace("_s00", "")
            .replace("_s01", "")
        )
        aid = f"asset_{parent_key}"
        if aid not in parent_assets:
            is_360_insv = mp4.name.startswith(("trip_", "fs_a_"))
            parent_assets[aid] = SourceAsset(
                asset_id=aid,
                source_uri=f"file://{mp4.resolve()}",
                local_path=str(mp4.resolve()),
                filename=f"{parent_key}.insv" if is_360_insv else mp4.name,
                file_size_bytes=mp4.stat().st_size,
                duration_sec=dur,
                projection_type=ProjectionType.DFISHEYE_DUAL_STREAM if is_360_insv else ProjectionType.STANDARD_RECTILINEAR,
                width=2880 if is_360_insv else w,
                height=2880 if is_360_insv else h,
                fps=fps,
            )

        sid = mp4.stem
        flat_streams.append(
            FlatStream(
                stream_id=sid,
                parent_asset_id=aid,
                sync_group_id=f"sg_{parent_key}",
                time_window=(0.0, dur),
                view_role=role,
                aspect=aspect,
                width=w,
                height=h,
                fps=fps,
                flat_video_path=str(mp4.resolve()),
                reframe_recipe=ReframeRecipe(
                    mode="locked_angle" if mp4.name.startswith(("trip_", "fs_a_")) else "passthrough_flat",
                    h_fov=56.0 if is_9x16 else 82.0,
                    v_fov=84.0 if is_9x16 else 52.0,
                    ih_fov=193.0,
                    iv_fov=193.0,
                ),
            )
        )

    fm = FlatManifest(
        project=project_dir.name,
        parent_assets=list(parent_assets.values()),
        flat_streams=flat_streams,
    )
    out_p = flat_dir / "flat_manifest.json"
    out_p.write_text(fm.model_dump_json(indent=2), encoding="utf-8")
    return fm


def _odyssey_beats_spec() -> list[dict[str, Any]]:
    """47-beat 5-Chapter Mountain Odyssey specification (`Wayanad -> Ooty -> Kinnakorai -> Kodaikanal -> Poondi`)."""
    return [
        # ==================== CHAPTER I: BENGALURU -> BANDIPUR -> WAYANAD ====================
        {
            "chapter": "CH I | BENGALURU TO WAYANAD",
            "file": "flowstate_019_16x9.mp4",
            "in_hint": 0.0,
            "max_dur": 6.1,
            "role": "front_pov",
            "grade": "dawn_highway_gold",
            "vfx": "depth_kinetic_split_callout",
            "vfx_params": {"headline": "6:57 AM", "eyebrow": "5 SUMMITS | SOUTH INDIA ODYSSEY"},
            "vo": "Six fifty-seven in the morning... leaving Bengaluru behind, with five mountain summits waiting ahead.",
            "in_reel": True,
        },
        {
            "chapter": None,
            "file": "flowstate_023_16x9.mp4",
            "in_hint": 4.5,
            "max_dur": 9.8,
            "role": "front_pov",
            "grade": "dawn_highway_gold",
            "vo": "Two motorcycles, cold dawn air, and hundreds of kilometres of open road pulling us south.",
            "in_reel": True,
        },
        {
            "chapter": None,
            "file": "flowstate_042_16x9.mp4",
            "in_hint": 14.0,
            "max_dur": 10.2,
            "role": "front_pov",
            "grade": "forest_reserve_emerald",
            "vfx": "horizon_tracked_pin_callout",
            "vfx_params": {"label": "WILD ELEPHANT", "sublabel": "BANDIPUR RESERVE | 10 FT", "anchor_xy": [0.38, 0.56]},
            "vo": "Deep inside Bandipur forest reserve, barely ten feet from our tyres... a wild elephant stepped quietly out of the trees.",
            "in_reel": False,  # legacy 720p horizontal export skipped on 9:16 so 9:16 keeps 100% native 1080p vertical density!
        },
        {
            "chapter": None,
            "file": "flowstate_055_16x9.mp4",
            "in_hint": 2.5,
            "max_dur": 9.2,
            "role": "front_pov",
            "grade": "morning_kodak_warmth",
            "vo": "By evening in Wayanad, every campsite was full, and the steep rocky climb tested our nerves.",
            "in_reel": False,
        },
        {
            "chapter": None,
            "file": "flowstate_055_16x9.mp4",
            "in_hint": 24.0,
            "max_dur": 9.4,
            "role": "front_pov",
            "grade": "morning_kodak_warmth",
            "vfx": "depth_kinetic_split_callout",
            "vfx_params": {"headline": "RS. 500", "eyebrow": "CLIFFTOP CAMP LIFELINE", "count_from": 0, "count_to": 500, "prefix": "RS. "},
            "vo": "Then one remote clifftop camp finally opened its gate — five hundred rupees for a patch of earth above the clouds.",
            "in_reel": False,
        },
        {
            "chapter": None,
            "file": "flowstate_057_16x9.mp4",
            "in_hint": 0.0,
            "max_dur": 5.6,
            "role": "front_pov",
            "grade": "morning_kodak_warmth",
            "vfx": "depth_title_behind_subject",
            "vfx_params": {"title": "WAYANAD", "eyebrow": "SUMMIT 01 | CLIFFTOP CAMP"},
            "vo": "Pitching our tent on that windy Wayanad cliff felt like pure relief.",
            "in_reel": False,
        },
        {
            "chapter": None,
            "file": "fs_a_38e3b773e8_rear_selfie_s00_16x9.mp4",
            "in_hint": 4.8,
            "max_dur": 9.8,
            "role": "rear_selfie",
            "grade": "twilight_astro_indigo",
            "vfx": "starlight_bokeh_parallax_title",
            "vfx_params": {"title": "SEA OF STARS", "eyebrow": "WAYANAD | 900M ABOVE KALPETTA"},
            "vo": "Nine hundred metres below our campfire, Kalpetta valley shimmered like a quiet sea of stars.",
            "in_reel": True,
        },
        {
            "chapter": None,
            "file": "fs_a_6032a4e619_rear_selfie_s00_16x9.mp4",
            "in_hint": 1.6,
            "max_dur": 8.6,
            "role": "rear_selfie",
            "grade": "twilight_astro_indigo",
            "dialogue": "It's like a color can switch — very small, but very effective.",
            "transition_out": "xfade_fade",
            "transition_dur": 0.38,
            "in_reel": False,
        },
        {
            "chapter": None,
            "file": "fs_a_38e3b773e8_front_pov_s00_16x9.mp4",
            "in_hint": 2.0,
            "max_dur": 6.8,
            "role": "front_pov",
            "grade": "dawn_highway_gold",
            "vo": "First light broke gold across our hilltop tent.",
            "in_reel": False,
        },
        {
            "chapter": None,
            "file": "fs_a_40f9b836b9_front_pov_s00_16x9.mp4",
            "in_hint": 128.6,
            "max_dur": 8.4,
            "role": "front_pov",
            "grade": "morning_kodak_warmth",
            "dialogue": "The stove flame is a little low, right?",
            "in_reel": True,
        },
        {
            "chapter": None,
            "file": "fs_a_772bb7dfba_front_pov_s00_16x9.mp4",
            "in_hint": 0.3,
            "max_dur": 7.6,
            "role": "front_pov",
            "grade": "morning_kodak_warmth",
            "dialogue": "Pass the salt! Yeah, it already has salt!",
            "in_reel": True,
        },
        {
            "chapter": None,
            "file": "fs_a_40f9b836b9_rear_selfie_s00_16x9.mp4",
            "in_hint": 64.0,
            "max_dur": 8.8,
            "role": "rear_selfie",
            "grade": "morning_kodak_warmth",
            "vo": "Nothing tastes quite like hot hilltop Maggi after a cold night in the mist.",
            "in_reel": False,
        },
        {
            "chapter": None,
            "file": "fs_a_76f3212e12_front_pov_s00_16x9.mp4",
            "in_hint": 6.0,
            "max_dur": 9.8,
            "role": "front_pov",
            "grade": "morning_kodak_warmth",
            "vfx": "subject_pop_freeze_cutout",
            "vfx_params": {"title": "CHECHI'S KITCHEN", "subtitle": "HOMELY KERALA BREAKFAST", "freeze_at_frac": 0.28, "hold_sec": 1.2},
            "vo": "Down in town, Chechi welcomed us with hot flaky Kerala parotta and rich curry.",
            "in_reel": True,
        },
        {
            "chapter": None,
            "file": "fs_a_8928943247_front_pov_s00_16x9.mp4",
            "in_hint": 35.4,
            "max_dur": 9.8,
            "role": "front_pov",
            "grade": "morning_kodak_warmth",
            "dialogue": "Chechi has a real passion for food — if you ride this way, stop at Chechi's shop!",
            "in_reel": True,
        },
        {
            "chapter": None,
            "file": "fs_a_33e0007cec_rear_selfie_s00_16x9.mp4",
            "in_hint": 0.2,
            "max_dur": 7.8,
            "role": "rear_selfie",
            "grade": "morning_kodak_warmth",
            "vo": "Hearts full, we pointed our front wheels higher — toward the blue mountains of Ooty.",
            "transition_out": "xfade_fade",
            "transition_dur": 0.40,
            "in_reel": False,
        },

        # ==================== CHAPTER II: OOTY & THE NILGIRIS ====================
        {
            "chapter": "CH II | OOTY & THE NILGIRIS",
            "file": "trip_20251222_085_front_pov_16x9.mp4",
            "in_hint": 2.0,
            "max_dur": 9.2,
            "role": "front_pov",
            "grade": "forest_reserve_emerald",
            "vo": "Crossing out of Wayanad, the air turned crisp and cool as we climbed into the Nilgiri hills.",
            "transition_out": "xfade_fade",
            "transition_dur": 0.35,
            "in_reel": True,
        },
        {
            "chapter": None,
            "file": "trip_20251222_091_rear_selfie_16x9.mp4",
            "in_hint": 0.5,
            "max_dur": 9.2,
            "role": "rear_selfie",
            "grade": "morning_kodak_warmth",
            "vo": "Every hairpin carried us higher above the plains, weaving through bustling hillside towns.",
            "in_reel": False,
        },
        {
            "chapter": None,
            "file": "trip_20251222_097_rear_selfie_16x9.mp4",
            "in_hint": 2.5,
            "max_dur": 9.5,
            "role": "rear_selfie",
            "grade": "forest_reserve_emerald",
            "vfx": "depth_kinetic_split_callout",
            "vfx_params": {"headline": "OOTY", "eyebrow": "SUMMIT 02 | NILGIRI TEA HILLS"},
            "vo": "And then Ooty opened up around us — endless green tea gardens rolling into the sky.",
            "in_reel": True,
        },
        {
            "chapter": None,
            "file": "trip_20251222_099_rear_selfie_16x9.mp4",
            "in_hint": 3.0,
            "max_dur": 9.2,
            "role": "rear_selfie",
            "grade": "forest_reserve_emerald",
            "vo": "Tiny painted cottages clung to the terraced slopes far below our tyres.",
            "in_reel": False,
        },
        {
            "chapter": None,
            "file": "trip_20251222_104_rear_selfie_16x9.mp4",
            "in_hint": 2.0,
            "max_dur": 9.4,
            "role": "rear_selfie",
            "grade": "morning_kodak_warmth",
            "vo": "Out on the high plateau, a flock of mountain sheep grazed calmly beside a misty stream.",
            "in_reel": True,
        },
        {
            "chapter": None,
            "file": "trip_20251222_109_rear_selfie_16x9.mp4",
            "in_hint": 1.0,
            "max_dur": 9.5,
            "role": "rear_selfie",
            "grade": "dawn_highway_gold",
            "vo": "Golden late-afternoon light spilled across the Nilgiri grasslands, pulling us toward the wildest edge of the range.",
            "transition_out": "xfade_fade",
            "transition_dur": 0.40,
            "in_reel": False,
        },

        # ==================== CHAPTER III: KINNAKORAI — EDGE OF THE NILGIRIS ====================
        {
            "chapter": "CH III | KINNAKORAI RIDGE",
            "file": "trip_20251223_119_front_pov_16x9.mp4",
            "in_hint": 2.0,
            "max_dur": 9.4,
            "role": "front_pov",
            "grade": "forest_reserve_emerald",
            "vo": "Day three took us off the tourist map completely, down a narrow forest lane where traffic vanished.",
            "in_reel": False,
        },
        {
            "chapter": None,
            "file": "trip_20251223_121_front_pov_16x9.mp4",
            "in_hint": 2.0,
            "max_dur": 9.5,
            "role": "front_pov",
            "grade": "forest_reserve_emerald",
            "vfx": "depth_kinetic_split_callout",
            "vfx_params": {"headline": "KINNAKORAI", "eyebrow": "SUMMIT 03 | LAST ROAD OF THE NILGIRIS"},
            "vo": "This is the road to Kinnakorai — a single ribbon of tarmac carving through untouched tea ridges.",
            "in_reel": True,
        },
        {
            "chapter": None,
            "file": "trip_20251223_121_rear_selfie_16x9.mp4",
            "in_hint": 8.0,
            "max_dur": 8.8,
            "role": "rear_selfie",
            "grade": "forest_reserve_emerald",
            "vo": "No crowds and no noise — just cold wind, tea leaves, and the steady hum of our engines.",
            "in_reel": False,
        },
        {
            "chapter": None,
            "file": "trip_20251223_123_rear_selfie_16x9.mp4",
            "in_hint": 0.4,
            "max_dur": 7.6,
            "role": "rear_selfie",
            "grade": "morning_kodak_warmth",
            "vo": "At the very end of the road sat quiet Kinnakorai hamlet, resting in warm afternoon sun.",
            "in_reel": False,
        },
        {
            "chapter": None,
            "file": "trip_20251223_126_front_pov_16x9.mp4",
            "in_hint": 1.5,
            "max_dur": 9.0,
            "role": "front_pov",
            "grade": "forest_reserve_emerald",
            "vo": "Beyond the village, the Nilgiris dropped sheer into silent thousand-metre valleys.",
            "in_reel": True,
        },
        {
            "chapter": None,
            "file": "trip_20251223_127_rear_selfie_16x9.mp4",
            "in_hint": 3.0,
            "max_dur": 9.2,
            "role": "rear_selfie",
            "grade": "dawn_highway_gold",
            "vo": "We paused on the cliff road, watching layers of blue ridges fade gently into dusk.",
            "transition_out": "xfade_fade",
            "transition_dur": 0.38,
            "in_reel": True,
        },
        {
            "chapter": None,
            "file": "trip_20251223_139_rear_selfie_16x9.mp4",
            "in_hint": 3.0,
            "max_dur": 8.8,
            "role": "rear_selfie",
            "grade": "twilight_astro_indigo",
            "vo": "Long after dark, our headlights carved the lonely mountain hairpins down toward our next climb.",
            "transition_out": "xfade_fade",
            "transition_dur": 0.40,
            "in_reel": False,
        },

        # ==================== CHAPTER IV: KODAIKANAL PINE CATHEDRAL & FAIRY-LIT CAMP ====================
        {
            "chapter": "CH IV | KODAIKANAL PINES & CAMP",
            "file": "trip_20251224_147_front_pov_16x9.mp4",
            "in_hint": 1.0,
            "max_dur": 8.6,
            "role": "front_pov",
            "grade": "morning_kodak_warmth",
            "vo": "Crossing the warm palm-lined plains below, the next wall of mountains rose ahead of us.",
            "in_reel": False,
        },
        {
            "chapter": None,
            "file": "trip_20251224_148_front_pov_16x9.mp4",
            "in_hint": 3.0,
            "max_dur": 9.2,
            "role": "front_pov",
            "grade": "forest_reserve_emerald",
            "vo": "Soon we were leaning back into cool forest switchbacks, climbing two thousand metres toward Kodaikanal.",
            "in_reel": False,
        },
        {
            "chapter": None,
            "file": "trip_20251224_168_rear_selfie_16x9.mp4",
            "in_hint": 3.0,
            "max_dur": 8.8,
            "role": "rear_selfie",
            "grade": "twilight_astro_indigo",
            "vo": "As twilight fell, thick silver mist rolled right across the Kodaikanal ghat road.",
            "transition_out": "xfade_fade",
            "transition_dur": 0.38,
            "in_reel": False,
        },
        {
            "chapter": None,
            "file": "trip_20251225_170_rear_selfie_16x9.mp4",
            "in_hint": 3.0,
            "max_dur": 9.0,
            "role": "rear_selfie",
            "grade": "morning_kodak_warmth",
            "vo": "Morning greeted us with crisp mountain sunshine pouring through tall forest trunks.",
            "in_reel": False,
        },
        {
            "chapter": None,
            "file": "trip_20251225_172_rear_selfie_16x9.mp4",
            "in_hint": 2.0,
            "max_dur": 9.6,
            "role": "rear_selfie",
            "grade": "forest_reserve_emerald",
            "vfx": "depth_title_behind_subject",
            "vfx_params": {"title": "KODAIKANAL", "eyebrow": "SUMMIT 04 | PINE FOREST HIGHWAY"},
            "vo": "Riding beneath Kodaikanal's towering pine and eucalyptus canopy felt like gliding through a living cathedral.",
            "in_reel": True,
        },
        {
            "chapter": None,
            "file": "trip_20251225_174_rear_selfie_16x9.mp4",
            "in_hint": 3.0,
            "max_dur": 8.8,
            "role": "rear_selfie",
            "grade": "forest_reserve_emerald",
            "vo": "Every curve smelled of pine needles, cold highland air, and pure freedom.",
            "in_reel": False,
        },
        {
            "chapter": None,
            "file": "trip_20251225_181_front_pov_16x9.mp4",
            "in_hint": 1.5,
            "max_dur": 8.6,
            "role": "front_pov",
            "grade": "morning_kodak_warmth",
            "vo": "Up on the upper Kodaikanal ridge, you couldn't wipe the smile off our faces.",
            "in_reel": True,
        },
        {
            "chapter": None,
            "file": "trip_20251225_182_rear_selfie_16x9.mp4",
            "in_hint": 0.6,
            "max_dur": 8.8,
            "role": "rear_selfie",
            "grade": "forest_reserve_emerald",
            "vo": "Far below us, sculpted emerald terraces stepped all the way down into the valley.",
            "transition_out": "xfade_fade",
            "transition_dur": 0.38,
            "in_reel": True,
        },
        {
            "chapter": None,
            "file": "trip_20251225_192_rear_selfie_16x9.mp4",
            "in_hint": 1.5,
            "max_dur": 9.6,
            "role": "rear_selfie",
            "grade": "twilight_astro_indigo",
            "vfx": "starlight_bokeh_parallax_title",
            "vfx_params": {"title": "HIGHLAND CAMP", "eyebrow": "KODAIKANAL | UNDER FAIRY LIGHTS"},
            "vo": "That night, warm fairy lights and pitched tents glowed softly against the cold mountain dark.",
            "transition_out": "xfade_fade",
            "transition_dur": 0.35,
            "in_reel": True,
        },
        {
            "chapter": None,
            "file": "trip_20251225_194_vista_16x9.mp4",
            "in_hint": 0.0,
            "max_dur": 7.4,
            "role": "front_pov",
            "grade": "twilight_astro_indigo",
            "vo": "Riders and friends gathered around wooden benches, trading stories around the fire.",
            "transition_out": "xfade_fade",
            "transition_dur": 0.38,
            "in_reel": False,
        },
        {
            "chapter": None,
            "file": "trip_20251225_202_rear_selfie_16x9.mp4",
            "in_hint": 0.0,
            "max_dur": 4.3,
            "role": "rear_selfie",
            "grade": "twilight_astro_indigo",
            "vo": "Up in the cold hills, a simple campfire feels like heaven.",
            "transition_out": "xfade_fade",
            "transition_dur": 0.38,
            "in_reel": False,
        },

        # ==================== CHAPTER V: POONDI — MISTY VILLAGE, PUPPY & TERRACED VALLEY ====================
        {
            "chapter": "CH V | POONDI TERRACED HIGHLANDS",
            "file": "trip_20251225_184_front_pov_16x9.mp4",
            "in_hint": 2.0,
            "max_dur": 9.2,
            "role": "front_pov",
            "grade": "morning_kodak_warmth",
            "vo": "Beyond Kodaikanal lay our fifth and final frontier — the high misty road into Poondi.",
            "in_reel": True,
        },
        {
            "chapter": None,
            "file": "trip_20251225_185_front_pov_16x9.mp4",
            "in_hint": 0.5,
            "max_dur": 8.6,
            "role": "front_pov",
            "grade": "morning_kodak_warmth",
            "vo": "Cold clouds drifting across our shoulders, red mountain earth underfoot, grinning ear to ear.",
            "in_reel": False,
        },
        {
            "chapter": None,
            "file": "trip_20251226_213_vista_16x9.mp4",
            "in_hint": 0.0,
            "max_dur": 7.4,
            "role": "front_pov",
            "grade": "morning_kodak_warmth",
            "vo": "In a tiny mist-wrapped hamlet near Poondi, a brightly painted hillside tea shop gave us shelter.",
            "in_reel": True,
        },
        {
            "chapter": None,
            "file": "trip_20251226_212_vista_16x9.mp4",
            "in_hint": 0.0,
            "max_dur": 7.4,
            "role": "front_pov",
            "grade": "morning_kodak_warmth",
            "vfx": "horizon_tracked_pin_callout",
            "vfx_params": {"label": "MOUNTAIN PUPPY", "sublabel": "POONDI HAMLET | NEW FRIEND", "anchor_xy": [0.63, 0.62]},
            "vo": "And right outside the door, a playful little mountain puppy ran over to say hello.",
            "transition_out": "xfade_fade",
            "transition_dur": 0.38,
            "in_reel": True,
        },
        {
            "chapter": None,
            "file": "trip_20251227_217_rear_selfie_16x9.mp4",
            "in_hint": 3.0,
            "max_dur": 8.8,
            "role": "rear_selfie",
            "grade": "forest_reserve_emerald",
            "vo": "One last quiet eucalyptus lane carried us slowly toward the upper Poondi valley.",
            "in_reel": False,
        },
        {
            "chapter": None,
            "file": "trip_20251227_217_front_pov_16x9.mp4",
            "in_hint": 4.0,
            "max_dur": 8.8,
            "role": "front_pov",
            "grade": "morning_kodak_warmth",
            "vo": "After days in the mountains, every bit of city rush simply melts away.",
            "transition_out": "xfade_fade",
            "transition_dur": 0.38,
            "in_reel": False,
        },
        {
            "chapter": None,
            "file": "trip_20251228_219_vista_16x9.mp4",
            "in_hint": 0.0,
            "max_dur": 7.4,
            "role": "front_pov",
            "grade": "morning_kodak_warmth",
            "vfx": "depth_kinetic_split_callout",
            "vfx_params": {"headline": "POONDI VALLEY", "eyebrow": "SUMMIT 05 | TERRACED HIGHLANDS"},
            "vo": "Then the clouds parted over Poondi — revealing sunlit terraced hills carved into the mountains.",
            "in_reel": True,
        },
        {
            "chapter": None,
            "file": "trip_20251228_220_vista_16x9.mp4",
            "in_hint": 0.0,
            "max_dur": 7.4,
            "role": "front_pov",
            "grade": "dawn_highway_gold",
            "vo": "Wayanad, Ooty, Kinnakorai, Kodaikanal, and Poondi — five mountain worlds, and a journey we will never forget.",
            "in_reel": True,
        },
    ]


def compile_full_bike_trip_odyssey(
    flat_manifest: FlatManifest,
    project_dir: Path,
    *,
    format_preset: str = "youtube_vlog_16x9",
) -> EditPlan:
    """Compile the 5-Chapter South India Mountain Bike Trip Odyssey (`16:9` or `9:16`)."""
    is_reel = format_preset == "insta_reel_9x16"
    target_w, target_h = (1080, 1920) if is_reel else (1920, 1080)
    target_aspect = AspectPreset.VERTICAL_9_16 if is_reel else AspectPreset.LANDSCAPE_16_9

    flat_dir = project_dir / "01_flat_streams"
    vo_cache = project_dir / "05_audio" / "_vo_cache"
    vo_cache.mkdir(parents=True, exist_ok=True)
    stream_by_path = {Path(s.flat_video_path).name: s for s in flat_manifest.flat_streams}

    beats = [b for b in _odyssey_beats_spec() if (not is_reel or b.get("in_reel"))]

    clips: list[TimelineClip] = []
    captions: list[CaptionCue] = []
    cursor = 0.0

    for idx, b in enumerate(beats):
        seg_id = f"seg_{idx + 1:02d}"
        fname = b["file"]
        if is_reel and fname.endswith("_16x9.mp4"):
            alt_9 = fname[: -len("_16x9.mp4")] + "_9x16.mp4"
            if (flat_dir / alt_9).exists():
                fname = alt_9

        src_p = (flat_dir / fname).resolve()
        total_dur, _, _, _ = _probe_video_meta(src_p)
        fs = stream_by_path.get(fname)
        stream_id = fs.stream_id if fs else src_p.stem
        sync_gid = fs.sync_group_id if fs else f"sg_{src_p.stem}"

        dialogue_txt: Optional[str] = b.get("dialogue")
        vo_txt: Optional[str] = b.get("vo")
        has_speech = bool(dialogue_txt)

        in_s = min(float(b["in_hint"]), max(0.0, total_dur - 2.0))
        avail_from_in = max(1.5, total_dur - in_s)
        cap_dur = min(float(b["max_dur"]), avail_from_in, 10.6)

        if has_speech:
            target_dur = cap_dur
            spoken_dur = max(1.5, target_dur - 0.35)
        elif vo_txt:
            _, nat_dur, _ = pre_synthesize_calm_narration(vo_txt, vo_cache)
            desired = nat_dur + 0.62
            if desired <= avail_from_in and desired <= 10.8:
                target_dur = max(min(float(b["max_dur"]), 4.2), round(desired, 2))
            elif desired <= total_dur and desired <= 10.8:
                # Shift in_s slightly earlier if needed so full natural VO breathes without clipping!
                in_s = max(0.0, round(total_dur - desired - 0.05, 2))
                target_dur = round(min(10.8, total_dur - in_s), 2)
            else:
                target_dur = round(min(10.8, avail_from_in), 2)
            spoken_dur = min(nat_dur, max(1.2, target_dur - 0.42))
        else:
            target_dur = cap_dur
            spoken_dur = 0.0

        out_s = round(min(total_dur, in_s + target_dur), 3)
        played_dur = max(0.5, out_s - in_s)

        is_last = idx == len(beats) - 1
        tr_out = "cut" if is_last else str(b.get("transition_out") or "cut")
        tr_dur = 0.0 if (is_last or tr_out == "cut") else min(float(b.get("transition_dur") or 0.38), round(played_dur * 0.25, 2))

        vfx_mode = b.get("vfx")
        vfx_params = dict(b.get("vfx_params") or {})

        clips.append(
            TimelineClip(
                segment_id=seg_id,
                shot_id=f"shot_{seg_id}",
                stream_id=stream_id,
                sync_group_id=sync_gid,
                view_role=b["role"],
                source_path=str(src_p),
                in_sec=round(in_s, 3),
                out_sec=out_s,
                speed=1.0,
                has_original_speech=has_speech,
                voiceover_text=None if has_speech else vo_txt,
                whats_happening=b.get("chapter") or (dialogue_txt or vo_txt or "")[:90],
                audio_mode="dialogue" if has_speech else "cinematic_ambient",
                transition_out=tr_out,  # type: ignore[arg-type]
                transition_dur_sec=tr_dur,
                caption_beat=dialogue_txt if has_speech else vo_txt,
                visual_effect=vfx_mode,
                vfx_params=vfx_params,
                color_grade_preset=b.get("grade", "morning_kodak_warmth"),
            )
        )

        # Top chapter badge ONLY when clip has no 2.5D VFX title (zero collision!)
        ch_title = b.get("chapter")
        if ch_title and not vfx_mode:
            captions.append(
                CaptionCue(
                    cue_id=f"chap_{seg_id}",
                    start_sec=round(cursor + 0.18, 3),
                    end_sec=round(cursor + min(3.4, played_dur - 0.25), 3),
                    text=ch_title,
                    style="chapter_stamp",
                    speaker="title",
                )
            )

        if has_speech and dialogue_txt:
            captions.extend(
                build_kinetic_karaoke_cues(
                    dialogue_txt,
                    seg_id=seg_id,
                    window_start_sec=round(cursor + 0.14, 3),
                    spoken_dur_sec=round(min(played_dur - 0.25, spoken_dur), 3),
                    speaker="conversation",
                )
            )
        elif vo_txt:
            captions.extend(
                build_kinetic_karaoke_cues(
                    vo_txt,
                    seg_id=seg_id,
                    window_start_sec=round(cursor + 0.28, 3),
                    spoken_dur_sec=round(min(played_dur - 0.35, spoken_dur), 3),
                    speaker="storyteller",
                )
            )

        eff = played_dur - (tr_dur if tr_out.startswith("xfade_") else 0.0)
        cursor += max(0.2, eff)

    ensure_default_music_track(DEFAULT_MUSIC_PATH, duration_sec=max(420.0, cursor + 30.0))

    plan_id = "plan_full_bike_trip_reel_9x16" if is_reel else "plan_full_bike_trip_odyssey_16x9"
    plan = EditPlan(
        plan_id=plan_id,
        story_id="story_five_summit_odyssey",
        title="Five Summits: Wayanad to Ooty, Kinnakorai, Kodaikanal & Poondi",
        project=project_dir.name,
        format_preset=format_preset,  # type: ignore[arg-type]
        width=target_w,
        height=target_h,
        fps=30.0,
        music_track_path=str(DEFAULT_MUSIC_PATH.resolve()),
        music_mood="cinematic_vista_pad",
        music_bpm=108.0,
        enable_auto_vo_when_silent=True,
        retention_notes=[
            "5-Chapter South India Mountain Motorcycle Odyssey: Bengaluru -> Bandipur & Wayanad -> "
            "Ooty & The Nilgiris -> Kinnakorai Ridge -> Kodaikanal Pine Forests & Highland Camp -> Poondi Terraced Valley."
        ],
        clips=clips,
        captions=captions,
    )

    errs = validate_edit_plan(plan)
    if errs:
        raise ValueError(f"EditPlan validation failed for {plan_id}: {errs}")

    plan_dir = project_dir / "04_plan"
    plan_dir.mkdir(parents=True, exist_ok=True)
    (plan_dir / f"{plan_id}.json").write_text(plan.model_dump_json(indent=2), encoding="utf-8")
    return plan
