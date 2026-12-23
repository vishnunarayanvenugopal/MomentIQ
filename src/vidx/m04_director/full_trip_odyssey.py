"""Module 04B — v0.6 Long-Form 5-Chapter South India Mountain Bike Trip Documentary Director
(`Bengaluru -> Bandipur -> Wayanad -> Ooty -> Kinnakorai -> Kodaikanal -> Poondi`).

Built from the 100% full-duration multimodal analysis of all 200 bike trip recordings (`Dec 21 - Dec 28`,
strictly excluding `Dec 16` Christmas & `Jan 24` unrelated files):
- `plan_full_bike_trip_odyssey_16x9`: `1920x1080` Long-Form YouTube Travel Documentary (`~18-21 minutes`, ~140 beats)
  weaving 6-Emotion Scene-Coupled `Qwen3-TTS 1.7B` Creator Narration (~52%), 30+ Authentic Live On-Location
  DJI Mic Mini Conversations (~24%), and Pure Atmospheric Breathing Swells (~24%).
- `plan_full_bike_trip_reel_9x16`: `1080x1920` Native-Vertical 5-Summit Highlight Reel (`~3.5 minutes`, ~28 beats).
"""

from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import subprocess
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np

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
from vidx.m02_triage.triage import measure_native_roi_clarity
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
    """Build a complete, high-density `FlatManifest` for `projects/full_bike_trip_film/01_flat_streams`."""
    flat_dir = project_dir / "01_flat_streams"
    cache_p = flat_dir / "_probe_meta_cache.json"
    meta_cache: dict[str, list[Any]] = {}
    if cache_p.exists():
        try:
            meta_cache = json.loads(cache_p.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            meta_cache = {}

    mp4s = [
        p for p in sorted(flat_dir.glob("*.mp4"))
        if not p.name.startswith("vfx_") and "_lrv_" not in p.name
    ]

    to_probe: list[Path] = []
    for mp4 in mp4s:
        st = mp4.stat()
        cached = meta_cache.get(mp4.name)
        if not cached or cached[0] != st.st_size:
            to_probe.append(mp4)

    if to_probe:
        with ThreadPoolExecutor(max_workers=8) as ex:
            results = list(ex.map(_probe_video_meta, to_probe))
        for mp4, (dur, w, h, fps) in zip(to_probe, results):
            meta_cache[mp4.name] = [mp4.stat().st_size, dur, w, h, fps]
        cache_p.write_text(json.dumps(meta_cache), encoding="utf-8")

    parent_assets: dict[str, SourceAsset] = {}
    flat_streams: list[FlatStream] = []

    for mp4 in mp4s:
        _, dur, w, h, fps = meta_cache[mp4.name]
        is_9x16 = mp4.name.endswith("_9x16.mp4")
        aspect = AspectPreset.VERTICAL_9_16 if is_9x16 else AspectPreset.LANDSCAPE_16_9

        base_stem = mp4.stem.replace("_16x9", "").replace("_9x16", "")
        if "front_pov" in base_stem:
            role = "front_pov"
        elif "rear_selfie" in base_stem:
            role = "rear_selfie"
        elif "rear_right" in base_stem:
            role = "rear_right"
        elif "front_right" in base_stem:
            role = "front_right"
        elif "front_left" in base_stem:
            role = "front_left"
        else:
            role = "front_pov"

        parent_key = (
            base_stem.replace("_front_pov", "")
            .replace("_rear_selfie", "")
            .replace("_rear_right", "")
            .replace("_front_right", "")
            .replace("_front_left", "")
            .replace("_s00", "")
            .replace("_s01", "")
        )
        aid = f"asset_{parent_key}"
        is_360_insv = mp4.name.startswith(("trip_", "fs_a_")) and ("flowstate" not in mp4.name)
        if aid not in parent_assets:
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
                    mode="locked_angle" if is_360_insv else "passthrough_flat",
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


def _measure_frame_clarity_and_wb(video_path: Path, t_sec: float) -> tuple[bool, float, float, float]:
    """Check ROI clarity (`passes_judge`) and `lab_b` white balance at `t_sec`."""
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n_frames = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 30))
    idx = max(0, min(n_frames - 1, int(t_sec * fps)))
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, frm = cap.read()
    cap.release()
    if not ok or frm is None:
        return False, 0.0, 0.0, 0.0
    lap, _, lit_lap = measure_native_roi_clarity(frm)
    gray = cv2.cvtColor(frm, cv2.COLOR_BGR2GRAY)
    lab = cv2.cvtColor(frm, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab_b = float(lab[:, :, 2].mean() - 128.0)
    is_night = float(gray.mean()) < 45.0
    passes = (not is_night and lap >= 78.0) or (is_night and lit_lap >= 21.5)
    return passes, lap, lit_lap, lab_b


def _odyssey_beats_spec() -> list[dict[str, Any]]:
    """140-beat Long-Form 5-Summit Documentary Specification (`~18-21 mins`, covering all 200 analyzed Drive clips)."""
    return [
        # ==============================================================================================
        # CHAPTER I: BENGALURU DAWN, BANDIPUR WILD TUSKER & WAYANAD CLIFFTOP LIFELINE (#019 .. #084)
        # ==============================================================================================
        {
            "chapter": "CH I | BENGALURU TO WAYANAD",
            "file": "flowstate_019_16x9.mp4",
            "in_hint": 0.0,
            "max_dur": 6.1,
            "role": "front_pov",
            "grade": "dawn_highway_gold",
            "emotion": "dawn_anticipation",
            "vfx": "depth_kinetic_split_callout",
            "vfx_params": {"headline": "6:57 AM", "eyebrow": "5 SUMMITS | SOUTH INDIA ODYSSEY"},
            "vo": "Six fifty-seven in the morning out of Bengaluru... cold winter air in our helmets, zero hotel bookings, and five mountain summits ahead.",
            "in_reel": True,
        },
        {
            "file": "trip_20251221_019_sub00_rear_selfie_16x9.mp4",
            "in_hint": 2.0,
            "max_dur": 5.2,
            "role": "rear_selfie",
            "grade": "dawn_highway_gold",
            # Pure atmospheric breathing beat: engine & morning air
        },
        {
            "file": "flowstate_020_16x9.mp4",
            "in_hint": 3.0,
            "max_dur": 7.8,
            "role": "front_pov",
            "grade": "dawn_highway_gold",
            "emotion": "dawn_anticipation",
            "vo": "All we packed was a tent, a small camp stove, two jackets, and one rough route scribbled in our heads.",
        },
        {
            "file": "flowstate_022_16x9.mp4",
            "in_hint": 6.0,
            "max_dur": 5.0,
            "role": "front_pov",
            "grade": "dawn_highway_gold",
        },
        {
            "file": "flowstate_023_16x9.mp4",
            "in_hint": 4.0,
            "max_dur": 8.6,
            "role": "front_pov",
            "grade": "dawn_highway_gold",
            "emotion": "open_road_euphoria",
            "vo": "Once city traffic faded behind the mirrors, the Mysore highway opened up under a soft pink December sky.",
            "in_reel": True,
        },
        {
            "file": "flowstate_024_16x9.mp4",
            "in_hint": 2.0,
            "max_dur": 5.0,
            "role": "front_pov",
            "grade": "dawn_highway_gold",
        },
        {
            "file": "trip_20251221_026_sub00_rear_selfie_16x9.mp4",
            "in_hint": 2.0,
            "max_dur": 7.8,
            "role": "rear_selfie",
            "grade": "morning_kodak_warmth",
            "emotion": "dawn_anticipation",
            "vo": "Thirty minutes in, a weird little rattle from the luggage strap made us pull over on the shoulder.",
        },
        {
            "file": "trip_20251221_026_sub01_front_pov_16x9.mp4",
            "in_hint": 1.0,
            "max_dur": 5.2,
            "role": "front_pov",
            "grade": "morning_kodak_warmth",
        },
        {
            "file": "fs_a_37a05b49cb_front_pov_s00_16x9.mp4",
            "in_hint": 12.0,
            "max_dur": 5.2,
            "role": "front_pov",
            "grade": "morning_kodak_warmth",
        },
        {
            "file": "trip_20251221_029_sub00_front_pov_16x9.mp4",
            "in_hint": 2.0,
            "max_dur": 8.2,
            "role": "front_pov",
            "grade": "morning_kodak_warmth",
            "emotion": "open_road_euphoria",
            "vo": "By eight fifteen, golden sunlight warmed the tarmac across rural Karnataka's palm-fringed fields.",
        },
        {
            "file": "trip_20251221_031_sub01_rear_selfie_16x9.mp4",
            "in_hint": 1.5,
            "max_dur": 5.0,
            "role": "rear_selfie",
            "grade": "morning_kodak_warmth",
        },
        {
            "file": "trip_20251221_033_sub00_front_pov_16x9.mp4",
            "in_hint": 2.0,
            "max_dur": 7.8,
            "role": "front_pov",
            "grade": "morning_kodak_warmth",
            "emotion": "open_road_euphoria",
            "vo": "Long river bridges and quiet country towns rolled past as the first outline of the Western Ghats appeared.",
        },
        {
            "file": "flowstate_034_16x9.mp4",
            "in_hint": 1.0,
            "max_dur": 5.2,
            "role": "front_pov",
            "grade": "morning_kodak_warmth",
        },
        {
            "file": "flowstate_036_16x9.mp4",
            "in_hint": 4.0,
            "max_dur": 7.6,
            "role": "front_pov",
            "grade": "morning_kodak_warmth",
            "emotion": "dawn_anticipation",
            "vo": "Past Gundlupet, dry scrubland gave way to tall teak trees marking the gates of Bandipur Tiger Reserve.",
        },
        {
            "file": "trip_20251221_040_sub00_front_pov_16x9.mp4",
            "in_hint": 1.0,
            "max_dur": 5.0,
            "role": "front_pov",
            "grade": "forest_reserve_emerald",
        },
        {
            "file": "flowstate_042_16x9.mp4",
            "in_hint": 14.0,
            "max_dur": 9.8,
            "role": "front_pov",
            "grade": "forest_reserve_emerald",
            "emotion": "hushed_wonder_tension",
            "vfx": "horizon_tracked_pin_callout",
            "vfx_params": {"label": "WILD ELEPHANT", "sublabel": "BANDIPUR RESERVE | 10 FT", "anchor_xy": [0.38, 0.56]},
            "vo": "And right there in Bandipur, barely ten feet from our tyres... a wild elephant stepped quietly out of the bamboo.",
        },
        {
            "file": "flowstate_043_16x9.mp4",
            "in_hint": 8.0,
            "max_dur": 8.0,
            "role": "front_pov",
            "grade": "forest_reserve_emerald",
            "emotion": "hushed_wonder_tension",
            "vo": "Nobody honked, nobody revved... for a few seconds the forest reminded us whose home we were passing through.",
        },
        {
            "file": "trip_20251221_045_sub01_front_pov_16x9.mp4",
            "in_hint": 2.0,
            "max_dur": 5.4,
            "role": "front_pov",
            "grade": "forest_reserve_emerald",
        },
        {
            "file": "trip_20251221_046_sub01_front_pov_16x9.mp4",
            "in_hint": 1.5,
            "max_dur": 7.8,
            "role": "front_pov",
            "grade": "forest_reserve_emerald",
            "emotion": "open_road_euphoria",
            "vo": "Ten uninterrupted minutes under that green forest tunnel carried us across the Kerala border into Wayanad.",
        },
        {
            "file": "flowstate_047_16x9.mp4",
            "in_hint": 5.0,
            "max_dur": 4.8,
            "role": "front_pov",
            "grade": "forest_reserve_emerald",
        },
        {
            "file": "fs_a_231ee9f8cd_front_pov_s00_16x9.mp4",
            "in_hint": 2.0,
            "max_dur": 8.6,
            "role": "front_pov",
            "grade": "morning_kodak_warmth",
            "emotion": "gritty_tired_honesty",
            "vo": "We rolled into Wayanad around two thirty in the afternoon, parked by a bus stop, and realized we had nowhere to sleep.",
        },
        {
            "file": "trip_20251221_051_sub00_front_pov_16x9.mp4",
            "in_hint": 1.5,
            "max_dur": 8.8,
            "role": "front_pov",
            "grade": "morning_kodak_warmth",
            "emotion": "gritty_tired_honesty",
            "vo": "Every resort wanted full package rates, so we asked locals near Sultan Bathery and even checked ChatGPT for legal tent spots.",
        },
        {
            "file": "trip_20251221_054_sub00_front_pov_16x9.mp4",
            "in_hint": 2.0,
            "max_dur": 8.4,
            "role": "front_pov",
            "grade": "morning_kodak_warmth",
            "emotion": "gritty_tired_honesty",
            "vo": "At five in the evening, one last lead sent us climbing a steep, rutted forest track above Ambalavayal.",
        },
        {
            "file": "flowstate_055_16x9.mp4",
            "in_hint": 24.0,
            "max_dur": 9.4,
            "role": "front_pov",
            "grade": "morning_kodak_warmth",
            "emotion": "warm_smiling_gratitude",
            "vfx": "depth_kinetic_split_callout",
            "vfx_params": {"headline": "RS. 500", "eyebrow": "CLIFFTOP CAMP LIFELINE", "count_from": 0, "count_to": 500, "prefix": "RS. "},
            "vo": "Right at the top, Edakkal's clifftop camp opened its gate... five hundred rupees to pitch our own tent above the clouds.",
            "in_reel": True,
        },
        {
            "file": "trip_20251221_056_sub00_front_pov_16x9.mp4",
            "in_hint": 2.0,
            "max_dur": 5.2,
            "role": "front_pov",
            "grade": "dawn_highway_gold",
        },
        {
            "file": "flowstate_057_16x9.mp4",
            "in_hint": 42.5,
            "max_dur": 7.6,
            "role": "front_pov",
            "grade": "morning_kodak_warmth",
            "dialogue": "This corner, not that one — this spot is flat and will be cozy!",
        },
        {
            "file": "flowstate_057_16x9.mp4",
            "in_hint": 0.0,
            "max_dur": 6.4,
            "role": "front_pov",
            "grade": "morning_kodak_warmth",
            "emotion": "warm_smiling_gratitude",
            "vfx": "depth_title_behind_subject",
            "vfx_params": {"title": "WAYANAD", "eyebrow": "SUMMIT 01 | CLIFFTOP CAMP"},
            "vo": "Watching our little black tent go up as the sky turned pink felt like pure relief.",
        },
        {
            "file": "trip_20251221_058_sub00_rear_selfie_16x9.mp4",
            "in_hint": 1.2,
            "max_dur": 5.2,
            "role": "rear_selfie",
            "grade": "twilight_astro_indigo",
            "dialogue": "See this way — yeah, zip the tent flap right along that side!",
        },
        {
            "file": "trip_20251221_058_sub01_front_pov_16x9.mp4",
            "in_hint": 1.0,
            "max_dur": 6.6,
            "role": "front_pov",
            "grade": "twilight_astro_indigo",
            "dialogue": "Before the wind picks up, let's stake every corner secure right now.",
            "transition_out": "xfade_fade",
            "transition_dur": 0.38,
        },
        {
            "file": "fs_a_1350a65872_front_right_s00_16x9.mp4",
            "in_hint": 2.0,
            "max_dur": 5.2,
            "role": "front_right",
            "grade": "twilight_astro_indigo",
        },
        {
            "file": "fs_a_38e3b773e8_rear_selfie_s00_16x9.mp4",
            "in_hint": 4.8,
            "max_dur": 9.6,
            "role": "rear_selfie",
            "grade": "twilight_astro_indigo",
            "emotion": "hushed_wonder_tension",
            "vfx": "starlight_bokeh_parallax_title",
            "vfx_params": {"title": "SEA OF STARS", "eyebrow": "WAYANAD | 900M ABOVE KALPETTA"},
            "vo": "Nine hundred metres below our campfire, Kalpetta valley glittered through the dark like a quiet sea of stars.",
            "in_reel": True,
        },
        {
            "file": "trip_20251221_064_sub02_rear_selfie_16x9.mp4",
            "in_hint": 0.5,
            "max_dur": 5.2,
            "role": "rear_selfie",
            "grade": "twilight_astro_indigo",
        },
        {
            "file": "fs_a_6032a4e619_rear_selfie_s00_16x9.mp4",
            "in_hint": 1.6,
            "max_dur": 8.4,
            "role": "rear_selfie",
            "grade": "twilight_astro_indigo",
            "dialogue": "It's like a color can switch — very small, but very effective.",
            "transition_out": "xfade_fade",
            "transition_dur": 0.40,
        },
        {
            "file": "fs_a_781ddde5ef_front_pov_s00_16x9.mp4",
            "in_hint": 2.0,
            "max_dur": 7.6,
            "role": "front_pov",
            "grade": "dawn_highway_gold",
            "emotion": "dawn_anticipation",
            "vo": "At six forty-five next morning, first gold light spilled right across the mist below our tent.",
        },
        {
            "file": "fs_a_781ddde5ef_rear_selfie_s00_16x9.mp4",
            "in_hint": 20.8,
            "max_dur": 7.4,
            "role": "rear_selfie",
            "grade": "dawn_highway_gold",
            "dialogue": "The sun is coming up — let's start cooking Maggi right here!",
        },
        {
            "file": "trip_20251222_071_sub00_busstop_flowstate_16x9.mp4",
            "in_hint": 10.5,
            "max_dur": 9.8,
            "role": "front_pov",
            "grade": "morning_kodak_warmth",
            "dialogue": "After reaching Wayanad we stopped at a bus stop because nothing was planned — we only knew we had to reach Wayanad!",
        },
        {
            "file": "trip_20251222_071_sub01_chatgpt_flowstate_16x9.mp4",
            "in_hint": 1.2,
            "max_dur": 9.6,
            "role": "front_pov",
            "grade": "morning_kodak_warmth",
            "dialogue": "So we started checking on ChatGPT where legal tent camping was possible without going deep into tiger forest.",
        },
        {
            "file": "trip_20251222_073_sub00_front_pov_16x9.mp4",
            "in_hint": 0.5,
            "max_dur": 5.2,
            "role": "front_pov",
            "grade": "morning_kodak_warmth",
        },
        {
            "file": "fs_a_3907c82893_rear_selfie_s00_16x9.mp4",
            "in_hint": 0.0,
            "max_dur": 5.6,
            "role": "rear_selfie",
            "grade": "morning_kodak_warmth",
            "dialogue": "Yeah, now hot camp coffee is ready!",
        },
        {
            "file": "trip_20251222_077_sub00_rear_selfie_16x9.mp4",
            "in_hint": 1.0,
            "max_dur": 7.8,
            "role": "rear_selfie",
            "grade": "morning_kodak_warmth",
            "emotion": "warm_smiling_gratitude",
            "vo": "Next came the real hilltop feast... three packs of Maggi bubbling on a tiny camp stove in the cold breeze.",
        },
        {
            "file": "fs_a_40f9b836b9_front_pov_s00_16x9.mp4",
            "in_hint": 34.5,
            "max_dur": 6.4,
            "role": "front_pov",
            "grade": "morning_kodak_warmth",
            "dialogue": "We need more water — this is three Maggi, not one Maggi!",
            "in_reel": True,
        },
        {
            "file": "fs_a_772bb7dfba_front_pov_s00_16x9.mp4",
            "in_hint": 0.3,
            "max_dur": 7.2,
            "role": "front_pov",
            "grade": "morning_kodak_warmth",
            "dialogue": "Pass the salt! Yeah, it already has salt!",
        },
        {
            "file": "fs_a_76f3212e12_front_pov_s00_16x9.mp4",
            "in_hint": 6.0,
            "max_dur": 9.4,
            "role": "front_pov",
            "grade": "morning_kodak_warmth",
            "emotion": "warm_smiling_gratitude",
            "vfx": "subject_pop_freeze_cutout",
            "vfx_params": {"title": "CHECHI'S KITCHEN", "subtitle": "HOMELY KERALA BREAKFAST", "freeze_at_frac": 0.28, "hold_sec": 1.2},
            "vo": "Packed up and rolling down into town, Chechi's small roadside kitchen welcomed us with flaky hot Kerala parotta.",
            "in_reel": True,
        },
        {
            "file": "fs_a_8928943247_rear_selfie_s00_16x9.mp4",
            "in_hint": 29.5,
            "max_dur": 9.2,
            "role": "rear_selfie",
            "grade": "morning_kodak_warmth",
            "dialogue": "Chechi has a real passion for food — if you ever ride this route, stop at Chechi's shop!",
            "in_reel": True,
        },
        {
            "file": "fs_a_33e0007cec_rear_selfie_s00_16x9.mp4",
            "in_hint": 0.2,
            "max_dur": 7.6,
            "role": "rear_selfie",
            "grade": "morning_kodak_warmth",
            "emotion": "open_road_euphoria",
            "vo": "Stomachs full and spirits high, we pointed our front wheels east toward the blue Nilgiri mountains.",
            "transition_out": "xfade_fade",
            "transition_dur": 0.40,
            "in_reel": True,
        },

        # ==============================================================================================
        # CHAPTER II: CLIMBING INTO OOTY & THE HIGH NILGIRI PLATEAU (#085 .. #110)
        # ==============================================================================================
        {
            "chapter": "CH II | OOTY & THE NILGIRIS",
            "file": "trip_20251222_085_front_pov_16x9.mp4",
            "in_hint": 2.0,
            "max_dur": 8.6,
            "role": "front_pov",
            "grade": "forest_reserve_emerald",
            "emotion": "open_road_euphoria",
            "vo": "Crossing out of Wayanad into Tamil Nadu, the road narrowed and started climbing fast through green foothills.",
            "in_reel": True,
        },
        {
            "file": "trip_20251222_086_sub00_front_pov_16x9.mp4",
            "in_hint": 2.0,
            "max_dur": 5.0,
            "role": "front_pov",
            "grade": "morning_kodak_warmth",
        },
        {
            "file": "trip_20251222_087_sub00_front_pov_16x9.mp4",
            "in_hint": 2.0,
            "max_dur": 8.0,
            "role": "front_pov",
            "grade": "forest_reserve_emerald",
            "emotion": "open_road_euphoria",
            "vo": "Every corner brought cooler mountain air and terraced slopes stacked high above the border towns.",
        },
        {
            "file": "trip_20251222_089_sub00_rear_selfie_16x9.mp4",
            "in_hint": 3.0,
            "max_dur": 5.0,
            "role": "rear_selfie",
            "grade": "morning_kodak_warmth",
        },
        {
            "file": "trip_20251222_090_sub02_front_pov_16x9.mp4",
            "in_hint": 2.0,
            "max_dur": 7.8,
            "role": "front_pov",
            "grade": "morning_kodak_warmth",
            "emotion": "dawn_anticipation",
            "vo": "We threaded through lively hillside bazaars packed with tea stalls, school buses, and bright painted shopfronts.",
        },
        {
            "file": "trip_20251222_091_rear_selfie_16x9.mp4",
            "in_hint": 0.5,
            "max_dur": 5.2,
            "role": "rear_selfie",
            "grade": "morning_kodak_warmth",
        },
        {
            "file": "trip_20251222_093_sub00_front_pov_16x9.mp4",
            "in_hint": 3.0,
            "max_dur": 7.6,
            "role": "front_pov",
            "grade": "morning_kodak_warmth",
            "emotion": "gritty_tired_honesty",
            "vo": "Hill-town traffic kept our hands busy on the clutch until the town suddenly dropped away behind us.",
        },
        {
            "file": "trip_20251222_095_sub00_rear_selfie_16x9.mp4",
            "in_hint": 2.0,
            "max_dur": 5.2,
            "role": "rear_selfie",
            "grade": "forest_reserve_emerald",
        },
        {
            "file": "trip_20251222_096_sub00_front_pov_16x9.mp4",
            "in_hint": 3.0,
            "max_dur": 8.4,
            "role": "front_pov",
            "grade": "forest_reserve_emerald",
            "emotion": "open_road_euphoria",
            "vo": "Tall eucalyptus and pine trunks closed overhead, filling our helmets with that unmistakable sharp Nilgiri scent.",
        },
        {
            "file": "trip_20251222_097_front_pov_16x9.mp4",
            "in_hint": 2.5,
            "max_dur": 9.2,
            "role": "front_pov",
            "grade": "forest_reserve_emerald",
            "emotion": "open_road_euphoria",
            "vfx": "depth_kinetic_split_callout",
            "vfx_params": {"headline": "OOTY", "eyebrow": "SUMMIT 02 | 2,240M NILGIRI HILLS"},
            "vo": "And then Ooty opened wide around us... two thousand two hundred metres up, wrapped in emerald tea estates.",
            "in_reel": True,
        },
        {
            "file": "trip_20251222_098_rear_selfie_16x9.mp4",
            "in_hint": 0.0,
            "max_dur": 7.4,
            "role": "rear_selfie",
            "grade": "forest_reserve_emerald",
            "dialogue": "Let's park right here — look how far the valley drops below!",
        },
        {
            "file": "trip_20251222_099_rear_selfie_16x9.mp4",
            "in_hint": 3.0,
            "max_dur": 8.2,
            "role": "rear_selfie",
            "grade": "forest_reserve_emerald",
            "emotion": "warm_smiling_gratitude",
            "vo": "Tiny pastel cottages clung like toy houses to the terraced hillsides below our viewpoint.",
        },
        {
            "file": "trip_20251222_100_sub00_front_pov_16x9.mp4",
            "in_hint": 2.0,
            "max_dur": 5.2,
            "role": "front_pov",
            "grade": "forest_reserve_emerald",
        },
        {
            "file": "trip_20251222_101_sub00_front_pov_16x9.mp4",
            "in_hint": 2.5,
            "max_dur": 7.8,
            "role": "front_pov",
            "grade": "morning_kodak_warmth",
            "emotion": "open_road_euphoria",
            "vo": "Beyond Ooty town, the crowds vanished and the high Nilgiri plateau stretched out clean and quiet.",
        },
        {
            "file": "trip_20251222_102_sub00_front_pov_16x9.mp4",
            "in_hint": 2.0,
            "max_dur": 5.0,
            "role": "front_pov",
            "grade": "morning_kodak_warmth",
        },
        {
            "file": "trip_20251222_103_rear_selfie_16x9.mp4",
            "in_hint": 3.0,
            "max_dur": 7.6,
            "role": "rear_selfie",
            "grade": "morning_kodak_warmth",
            "emotion": "midnight_campfire_intimacy",
            "vo": "Up here on the roof of South India, even the afternoon sun feels crisp against your jacket.",
        },
        {
            "file": "trip_20251222_104_rear_selfie_16x9.mp4",
            "in_hint": 1.5,
            "max_dur": 8.6,
            "role": "rear_selfie",
            "grade": "morning_kodak_warmth",
            "emotion": "warm_smiling_gratitude",
            "expected_subjects": ["sheep"],
            "vo": "Beside a clear highland stream, a flock of mountain sheep grazed unbothered along the stone embankment.",
            "in_reel": True,
        },
        {
            "file": "trip_20251222_105_rear_selfie_16x9.mp4",
            "in_hint": 2.5,
            "max_dur": 5.0,
            "role": "rear_selfie",
            "grade": "dawn_highway_gold",
        },
        {
            "file": "trip_20251222_109_rear_selfie_16x9.mp4",
            "in_hint": 1.0,
            "max_dur": 8.4,
            "role": "rear_selfie",
            "grade": "dawn_highway_gold",
            "emotion": "midnight_campfire_intimacy",
            "vo": "A still mountain lake mirrored the late-afternoon gold as we rested up for the wildest ridge of the Nilgiris.",
        },
        {
            "file": "trip_20251222_110_sub01_front_pov_16x9.mp4",
            "in_hint": 0.5,
            "max_dur": 5.4,
            "role": "front_pov",
            "grade": "dawn_highway_gold",
            "transition_out": "xfade_fade",
            "transition_dur": 0.40,
        },

        # ==============================================================================================
        # CHAPTER III: KINNAKORAI — LAST ROAD, VILLAGER CHAI & NIGHT CHECK-POST (#112 .. #139)
        # ==============================================================================================
        {
            "chapter": "CH III | KINNAKORAI RIDGE",
            "file": "trip_20251223_112_sub01_front_pov_16x9.mp4",
            "in_hint": 2.0,
            "max_dur": 8.4,
            "role": "front_pov",
            "grade": "forest_reserve_emerald",
            "emotion": "dawn_anticipation",
            "vo": "Day three took us completely off the tourist map... southwest toward Kinnakorai, where the Nilgiri road literally ends.",
        },
        {
            "file": "trip_20251223_113_sub01_rear_selfie_16x9.mp4",
            "in_hint": 2.0,
            "max_dur": 5.0,
            "role": "rear_selfie",
            "grade": "forest_reserve_emerald",
        },
        {
            "file": "trip_20251223_115_sub00_front_pov_16x9.mp4",
            "in_hint": 2.0,
            "max_dur": 8.0,
            "role": "front_pov",
            "grade": "forest_reserve_emerald",
            "emotion": "open_road_euphoria",
            "vo": "For kilometres at a stretch we didn't pass a single car... only mossy stone walls, wild ferns, and dappled sun.",
        },
        {
            "file": "trip_20251223_116_sub00_rear_selfie_16x9.mp4",
            "in_hint": 3.0,
            "max_dur": 5.2,
            "role": "rear_selfie",
            "grade": "forest_reserve_emerald",
        },
        {
            "file": "trip_20251223_117_sub01_front_pov_16x9.mp4",
            "in_hint": 2.0,
            "max_dur": 7.8,
            "role": "front_pov",
            "grade": "forest_reserve_emerald",
            "emotion": "hushed_wonder_tension",
            "vo": "Patches of old cobblestone and forest shade made every bend feel like a forgotten mountain trail.",
        },
        {
            "file": "trip_20251223_118_front_pov_16x9.mp4",
            "in_hint": 3.0,
            "max_dur": 4.8,
            "role": "front_pov",
            "grade": "forest_reserve_emerald",
        },
        {
            "file": "trip_20251223_120_sub01_front_pov_16x9.mp4",
            "in_hint": 2.0,
            "max_dur": 7.8,
            "role": "front_pov",
            "grade": "forest_reserve_emerald",
            "emotion": "open_road_euphoria",
            "vo": "Then the canopy broke open, revealing ridge after ridge of untouched Nilgiri tea rolling to the Kerala border.",
        },
        {
            "file": "trip_20251223_121_rear_selfie_16x9.mp4",
            "in_hint": 2.0,
            "max_dur": 9.2,
            "role": "rear_selfie",
            "grade": "forest_reserve_emerald",
            "emotion": "open_road_euphoria",
            "vfx": "depth_kinetic_split_callout",
            "vfx_params": {"headline": "KINNAKORAI", "eyebrow": "SUMMIT 03 | LAST ROAD OF THE NILGIRIS"},
            "vo": "This is Kinnakorai... one ribbon of tarmac balanced between sky and deep silent valleys.",
            "in_reel": True,
        },
        {
            "file": "trip_20251223_121_sub01_rear_selfie_16x9.mp4",
            "in_hint": 2.0,
            "max_dur": 5.2,
            "role": "rear_selfie",
            "grade": "forest_reserve_emerald",
        },
        {
            "file": "trip_20251223_122_sub00_front_pov_16x9.mp4",
            "in_hint": 1.0,
            "max_dur": 8.0,
            "role": "front_pov",
            "grade": "morning_kodak_warmth",
            "emotion": "warm_smiling_gratitude",
            "vo": "We stopped in the quiet village at three in the afternoon to catch our breath and drink cold spring water.",
        },
        {
            "file": "trip_20251223_123_rear_selfie_16x9.mp4",
            "in_hint": 0.0,
            "max_dur": 7.8,
            "role": "rear_selfie",
            "grade": "morning_kodak_warmth",
            "dialogue": "Now we've reached Kinnakorai hamlet — let's head right up to the top!",
            "in_reel": True,
        },
        {
            "file": "trip_20251223_124_sub00_rear_selfie_16x9.mp4",
            "in_hint": 1.2,
            "max_dur": 8.2,
            "role": "rear_selfie",
            "grade": "morning_kodak_warmth",
            "dialogue": "If you want, come straight to our house — you are always welcome home!",
        },
        {
            "file": "trip_20251223_124_sub01_rear_selfie_16x9.mp4",
            "in_hint": 1.2,
            "max_dur": 8.6,
            "role": "rear_selfie",
            "grade": "morning_kodak_warmth",
            "dialogue": "Your name is Vishnu — next time you ride here, we will share tea and fresh homemade chai powder!",
        },
        {
            "file": "trip_20251223_124_sub02_rear_selfie_16x9.mp4",
            "in_hint": 1.5,
            "max_dur": 7.8,
            "role": "rear_selfie",
            "grade": "morning_kodak_warmth",
            "emotion": "warm_smiling_gratitude",
            "vo": "Moments like that stay with you forever... complete strangers in a tiny border village treating riders like family.",
        },
        {
            "file": "trip_20251223_125_sub02_front_pov_16x9.mp4",
            "in_hint": 1.0,
            "max_dur": 8.4,
            "role": "front_pov",
            "grade": "forest_reserve_emerald",
            "dialogue": "This trail looks too steep — should we turn back? No, keep going!",
        },
        {
            "file": "trip_20251223_126_front_pov_16x9.mp4",
            "in_hint": 1.5,
            "max_dur": 8.4,
            "role": "front_pov",
            "grade": "forest_reserve_emerald",
            "emotion": "hushed_wonder_tension",
            "vo": "Beyond the last tea rows, the plateau dropped sheer into silent thousand-metre gorges.",
            "in_reel": True,
        },
        {
            "file": "trip_20251223_127_front_pov_16x9.mp4",
            "in_hint": 3.0,
            "max_dur": 8.6,
            "role": "front_pov",
            "grade": "dawn_highway_gold",
            "emotion": "midnight_campfire_intimacy",
            "vo": "We switched our engines off on the cliff edge and watched blue layers of the Western Ghats melt into golden dusk.",
            "in_reel": True,
        },
        {
            "file": "trip_20251223_128_sub00_front_pov_16x9.mp4",
            "in_hint": 2.0,
            "max_dur": 5.2,
            "role": "front_pov",
            "grade": "dawn_highway_gold",
            "transition_out": "xfade_fade",
            "transition_dur": 0.38,
        },
        {
            "file": "trip_20251223_129_sub01_rear_selfie_16x9.mp4",
            "in_hint": 1.2,
            "max_dur": 9.2,
            "role": "rear_selfie",
            "grade": "twilight_astro_indigo",
            "dialogue": "Bengaluru, Wayanad, Kinnakorai — and tomorrow we climb Kodaikanal!",
        },
        {
            "file": "trip_20251223_129_sub02_rear_selfie_16x9.mp4",
            "in_hint": 0.8,
            "max_dur": 6.6,
            "role": "rear_selfie",
            "grade": "twilight_astro_indigo",
            "dialogue": "Ride carefully down this stretch — wild elephants cross this road at night.",
        },
        {
            "file": "trip_20251223_135_sub00_rear_selfie_16x9.mp4",
            "in_hint": 2.0,
            "max_dur": 5.2,
            "role": "rear_selfie",
            "grade": "twilight_astro_indigo",
        },
        {
            "file": "trip_20251223_139_sub02_rear_selfie_16x9.mp4",
            "in_hint": 1.5,
            "max_dur": 8.4,
            "role": "rear_selfie",
            "grade": "twilight_astro_indigo",
            "emotion": "gritty_tired_honesty",
            "vo": "Heeding the check-post officer's warning, we rode tight together down wet dark hairpins toward the plains.",
            "transition_out": "xfade_fade",
            "transition_dur": 0.42,
        },

        # ==============================================================================================
        # CHAPTER IV: WINDMILL PLAINS, KODAIKANAL GHATS, PINE CATHEDRAL & CAMPFIRE (#140 .. #208)
        # ==============================================================================================
        {
            "chapter": "CH IV | KODAIKANAL PINES & CAMP",
            "file": "trip_20251224_140_sub00_front_pov_16x9.mp4",
            "in_hint": 2.0,
            "max_dur": 8.2,
            "role": "front_pov",
            "grade": "morning_kodak_warmth",
            "emotion": "dawn_anticipation",
            "vo": "December twenty-fourth dropped us out of the cold Nilgiris onto warm Tamil Nadu plains lined with coconut palms.",
        },
        {
            "file": "trip_20251224_141_sub00_front_pov_16x9.mp4",
            "in_hint": 1.5,
            "max_dur": 5.0,
            "role": "front_pov",
            "grade": "morning_kodak_warmth",
        },
        {
            "file": "trip_20251224_143_sub00_front_pov_16x9.mp4",
            "in_hint": 2.0,
            "max_dur": 8.2,
            "role": "front_pov",
            "grade": "morning_kodak_warmth",
            "emotion": "open_road_euphoria",
            "vo": "Hundreds of giant white wind turbines spun lazily across the Palani corridor as the next mountain wall rose ahead.",
        },
        {
            "file": "trip_20251224_144_sub00_front_pov_16x9.mp4",
            "in_hint": 2.0,
            "max_dur": 4.8,
            "role": "front_pov",
            "grade": "morning_kodak_warmth",
        },
        {
            "file": "trip_20251224_145_sub01_rear_selfie_16x9.mp4",
            "in_hint": 1.0,
            "max_dur": 7.8,
            "role": "rear_selfie",
            "grade": "morning_kodak_warmth",
            "emotion": "warm_smiling_gratitude",
            "vo": "Before hitting the ghats, we pulled over under highway palms for fresh sliced green mangoes with chili and salt.",
        },
        {
            "file": "trip_20251224_147_front_pov_16x9.mp4",
            "in_hint": 0.5,
            "max_dur": 5.2,
            "role": "front_pov",
            "grade": "morning_kodak_warmth",
        },
        {
            "file": "trip_20251224_148_front_pov_16x9.mp4",
            "in_hint": 3.0,
            "max_dur": 8.4,
            "role": "front_pov",
            "grade": "forest_reserve_emerald",
            "emotion": "open_road_euphoria",
            "vo": "Tanks topped up at four forty, we leaned back into sweeping forest switchbacks climbing two thousand metres to Kodaikanal.",
        },
        {
            "file": "trip_20251224_150_sub00_front_pov_16x9.mp4",
            "in_hint": 2.0,
            "max_dur": 5.2,
            "role": "front_pov",
            "grade": "forest_reserve_emerald",
        },
        {
            "file": "trip_20251224_152_sub01_front_pov_16x9.mp4",
            "in_hint": 2.0,
            "max_dur": 8.0,
            "role": "front_pov",
            "grade": "forest_reserve_emerald",
            "emotion": "open_road_euphoria",
            "vo": "With every hundred metres of altitude, tropical heat vanished and silver clouds began drifting across the stone walls.",
        },
        {
            "file": "trip_20251224_156_sub00_front_pov_16x9.mp4",
            "in_hint": 2.0,
            "max_dur": 5.2,
            "role": "front_pov",
            "grade": "forest_reserve_emerald",
        },
        {
            "file": "trip_20251224_158_sub02_front_pov_16x9.mp4",
            "in_hint": 2.0,
            "max_dur": 8.0,
            "role": "front_pov",
            "grade": "forest_reserve_emerald",
            "emotion": "hushed_wonder_tension",
            "vo": "By five forty-five, thick mountain fog swallowed the upper Kodaikanal cliffs ahead of our headlights.",
        },
        {
            "file": "trip_20251224_161_sub00_front_pov_16x9.mp4",
            "in_hint": 2.0,
            "max_dur": 5.0,
            "role": "front_pov",
            "grade": "forest_reserve_emerald",
        },
        {
            "file": "trip_20251224_164_sub02_front_pov_16x9.mp4",
            "in_hint": 2.0,
            "max_dur": 7.6,
            "role": "front_pov",
            "grade": "morning_kodak_warmth",
            "emotion": "gritty_tired_honesty",
            "vo": "Passing a white cascade tumbling down the rock face at dusk, we rolled into Kodaikanal town to rest for the night.",
            "transition_out": "xfade_fade",
            "transition_dur": 0.38,
        },
        {
            "file": "trip_20251224_168_sub01_rear_selfie_16x9.mp4",
            "in_hint": 2.0,
            "max_dur": 5.4,
            "role": "rear_selfie",
            "grade": "twilight_astro_indigo",
            "transition_out": "xfade_fade",
            "transition_dur": 0.40,
        },
        {
            "file": "trip_20251225_170_sub00_rear_selfie_16x9.mp4",
            "in_hint": 2.0,
            "max_dur": 8.4,
            "role": "rear_selfie",
            "grade": "morning_kodak_warmth",
            "emotion": "dawn_anticipation",
            "vo": "Christmas morning greeted us with crisp highland sunshine pouring straight through Kodaikanal's tall forest canopy.",
        },
        {
            "file": "trip_20251225_171_sub00_front_pov_16x9.mp4",
            "in_hint": 2.0,
            "max_dur": 5.2,
            "role": "front_pov",
            "grade": "forest_reserve_emerald",
        },
        {
            "file": "trip_20251225_172_front_pov_16x9.mp4",
            "in_hint": 2.0,
            "max_dur": 9.4,
            "role": "front_pov",
            "grade": "forest_reserve_emerald",
            "emotion": "open_road_euphoria",
            "vfx": "depth_title_behind_subject",
            "vfx_params": {"title": "KODAIKANAL", "eyebrow": "SUMMIT 04 | PINE FOREST HIGHWAY"},
            "vo": "Gliding beneath towering Kodaikanal pines felt like riding through a quiet sunlit cathedral.",
            "in_reel": True,
        },
        {
            "file": "trip_20251225_173_front_pov_16x9.mp4",
            "in_hint": 0.0,
            "max_dur": 5.8,
            "role": "front_pov",
            "grade": "forest_reserve_emerald",
            "dialogue": "Wait, what fell down back there? Nothing dropped — keep rolling!",
            "in_reel": True,
        },
        {
            "file": "trip_20251225_174_rear_selfie_16x9.mp4",
            "in_hint": 3.0,
            "max_dur": 7.8,
            "role": "rear_selfie",
            "grade": "forest_reserve_emerald",
            "emotion": "open_road_euphoria",
            "vo": "Every sweeping bend smelled of warm pine needles, eucalyptus oil, and cold two-thousand-metre air.",
        },
        {
            "file": "trip_20251225_175_rear_selfie_16x9.mp4",
            "in_hint": 2.0,
            "max_dur": 5.0,
            "role": "rear_selfie",
            "grade": "forest_reserve_emerald",
        },
        {
            "file": "trip_20251225_177_sub01_front_pov_16x9.mp4",
            "in_hint": 2.0,
            "max_dur": 7.8,
            "role": "front_pov",
            "grade": "morning_kodak_warmth",
            "emotion": "gritty_tired_honesty",
            "vo": "Town viewpoints were packed with holiday vans, so we decided to leave the crowds behind and ride out toward Poondi.",
        },
        {
            "file": "trip_20251225_180_sub01_front_pov_16x9.mp4",
            "in_hint": 2.0,
            "max_dur": 5.0,
            "role": "front_pov",
            "grade": "morning_kodak_warmth",
        },
        {
            "file": "trip_20251225_181_front_pov_16x9.mp4",
            "in_hint": 1.5,
            "max_dur": 8.0,
            "role": "front_pov",
            "grade": "morning_kodak_warmth",
            "emotion": "open_road_euphoria",
            "vo": "Out on the upper ridge road, terraced farms stepped down like giant green staircases into the valley.",
            "in_reel": True,
        },
        {
            "file": "trip_20251225_182_front_pov_16x9.mp4",
            "in_hint": 0.5,
            "max_dur": 5.2,
            "role": "front_pov",
            "grade": "forest_reserve_emerald",
        },
        {
            "file": "trip_20251225_184_sub00_rear_selfie_16x9.mp4",
            "in_hint": 2.0,
            "max_dur": 8.4,
            "role": "rear_selfie",
            "grade": "morning_kodak_warmth",
            "emotion": "gritty_tired_honesty",
            "vo": "By late afternoon thick fog rolled over the dirt lanes, and Forest Department guards warned us wild camping wasn't allowed.",
        },
        {
            "file": "trip_20251225_187_front_pov_16x9.mp4",
            "in_hint": 1.5,
            "max_dur": 5.2,
            "role": "front_pov",
            "grade": "morning_kodak_warmth",
            "transition_out": "xfade_fade",
            "transition_dur": 0.38,
        },
        {
            "file": "trip_20251225_188_sub01_front_pov_16x9.mp4",
            "in_hint": 0.5,
            "max_dur": 7.0,
            "role": "front_pov",
            "grade": "twilight_astro_indigo",
            "emotion": "warm_smiling_gratitude",
            "vo": "Just after dark, a rustic village camp near the forest river took us in under warm strings of lights.",
        },
        {
            "file": "trip_20251225_189_sub00_rear_selfie_16x9.mp4",
            "in_hint": 1.2,
            "max_dur": 8.4,
            "role": "rear_selfie",
            "grade": "twilight_astro_indigo",
            "dialogue": "No, we'll make coffee in the morning — boiling hot water is plenty for tonight!",
        },
        {
            "file": "trip_20251225_190_sub00_rear_selfie_16x9.mp4",
            "in_hint": 2.0,
            "max_dur": 5.0,
            "role": "rear_selfie",
            "grade": "twilight_astro_indigo",
        },
        {
            "file": "trip_20251225_192_rear_selfie_16x9.mp4",
            "in_hint": 1.5,
            "max_dur": 9.4,
            "role": "rear_selfie",
            "grade": "twilight_astro_indigo",
            "emotion": "midnight_campfire_intimacy",
            "vfx": "starlight_bokeh_parallax_title",
            "vfx_params": {"title": "HIGHLAND CAMP", "eyebrow": "KODAIKANAL | UNDER FAIRY LIGHTS"},
            "vo": "Pitched tents and amber fairy lights glowed softly against the freezing highland dark while wood smoke drifted up.",
            "in_reel": True,
        },
        {
            "file": "trip_20251225_194_vista_16x9.mp4",
            "in_hint": 0.0,
            "max_dur": 5.4,
            "role": "front_pov",
            "grade": "twilight_astro_indigo",
        },
        {
            "file": "trip_20251225_197_sub00_rear_selfie_16x9.mp4",
            "in_hint": 2.0,
            "max_dur": 8.0,
            "role": "rear_selfie",
            "grade": "twilight_astro_indigo",
            "emotion": "midnight_campfire_intimacy",
            "vo": "Around the crackling wood fire, travelers from completely different paths pulled up benches together.",
        },
        {
            "file": "trip_20251225_199_sub01_front_pov_16x9.mp4",
            "in_hint": 1.2,
            "max_dur": 8.4,
            "role": "front_pov",
            "grade": "twilight_astro_indigo",
            "dialogue": "Come here, Leo! Look at the camp dog's little mustache!",
        },
        {
            "file": "trip_20251225_200_sub00_front_pov_16x9.mp4",
            "in_hint": 1.0,
            "max_dur": 8.2,
            "role": "front_pov",
            "grade": "twilight_astro_indigo",
            "emotion": "warm_smiling_gratitude",
            "vo": "Our camp host told us his family cooked on open wood fires right here until gas stoves finally arrived in two thousand fourteen.",
        },
        {
            "file": "trip_20251225_201_sub01_front_pov_16x9.mp4",
            "in_hint": 1.0,
            "max_dur": 5.0,
            "role": "front_pov",
            "grade": "twilight_astro_indigo",
        },
        {
            "file": "trip_20251225_204_sub00_rear_selfie_16x9.mp4",
            "in_hint": 1.2,
            "max_dur": 8.8,
            "role": "rear_selfie",
            "grade": "twilight_astro_indigo",
            "dialogue": "That's the specialty of carbon fiber — woven thin like thread, yet fire-resistant!",
        },
        {
            "file": "trip_20251225_204_sub01_rear_selfie_16x9.mp4",
            "in_hint": 4.2,
            "max_dur": 9.2,
            "role": "rear_selfie",
            "grade": "twilight_astro_indigo",
            "dialogue": "It's a synthetic composite material — lightweight, and five times stronger than steel!",
        },
        {
            "file": "trip_20251225_205_sub02_front_pov_16x9.mp4",
            "in_hint": 1.2,
            "max_dur": 9.0,
            "role": "front_pov",
            "grade": "twilight_astro_indigo",
            "dialogue": "How many hours did your climb take from morning? Eight full hours — reached here at six!",
        },
        {
            "file": "trip_20251225_206_sub00_front_pov_16x9.mp4",
            "in_hint": 1.5,
            "max_dur": 8.2,
            "role": "front_pov",
            "grade": "twilight_astro_indigo",
            "emotion": "midnight_campfire_intimacy",
            "vo": "Listening to a solo cyclist from Chennai geek out over his Master's research around a mountain fire... that's why you travel.",
        },
        {
            "file": "trip_20251225_207_sub01_front_pov_16x9.mp4",
            "in_hint": 1.0,
            "max_dur": 5.2,
            "role": "front_pov",
            "grade": "twilight_astro_indigo",
            "dialogue": "Honestly, nights like this up in the hills are so much fun!",
        },
        {
            "file": "trip_20251225_202_rear_selfie_16x9.mp4",
            "in_hint": 0.0,
            "max_dur": 4.3,
            "role": "rear_selfie",
            "grade": "twilight_astro_indigo",
        },

        # ==============================================================================================
        # CHAPTER V: POST-MIDNIGHT LAUGHS, POONDI HAMLET, WOODEN CABIN & TERRACED FINALE (#209 .. #220)
        # ==============================================================================================
        {
            "chapter": "CH V | POONDI TERRACED HIGHLANDS",
            "file": "trip_20251226_209_sub03_rear_selfie_16x9.mp4",
            "in_hint": 0.0,
            "max_dur": 6.2,
            "role": "rear_selfie",
            "grade": "twilight_astro_indigo",
            "dialogue": "Are you serious right now? It is freezing past midnight out here!",
        },
        {
            "file": "trip_20251226_209_rear_selfie_16x9.mp4",
            "in_hint": 2.0,
            "max_dur": 7.6,
            "role": "rear_selfie",
            "grade": "twilight_astro_indigo",
            "emotion": "midnight_campfire_intimacy",
            "vo": "Past twelve fifteen at night, we finally zipped up our tents while cold mist settled over the upper valley.",
            "transition_out": "xfade_fade",
            "transition_dur": 0.42,
        },
        {
            "file": "trip_20251225_184_front_pov_16x9.mp4",
            "in_hint": 2.5,
            "max_dur": 8.6,
            "role": "front_pov",
            "grade": "morning_kodak_warmth",
            "emotion": "dawn_anticipation",
            "vo": "Next afternoon we pushed deeper up muddy red-earth tracks into our fifth and final frontier... Poondi.",
            "in_reel": True,
        },
        {
            "file": "trip_20251226_214_front_pov_16x9.mp4",
            "in_hint": 0.5,
            "max_dur": 6.4,
            "role": "front_pov",
            "grade": "morning_kodak_warmth",
            "emotion": "gritty_tired_honesty",
            "vo": "Clouds drifted right across our handlebars as the steep rocky village lane climbed above the terraced farms.",
            "in_reel": True,
        },
        {
            "file": "trip_20251225_185_front_pov_16x9.mp4",
            "in_hint": 0.5,
            "max_dur": 5.2,
            "role": "front_pov",
            "grade": "morning_kodak_warmth",
        },
        {
            "file": "trip_20251226_213_vista_16x9.mp4",
            "in_hint": 0.0,
            "max_dur": 7.4,
            "role": "front_pov",
            "grade": "morning_kodak_warmth",
            "emotion": "warm_smiling_gratitude",
            "vo": "In a tiny mist-wrapped Poondi hamlet, we parked beside a weathered painted tea shed under a flowering tree.",
            "in_reel": True,
        },
        {
            "file": "trip_20251226_212_vista_16x9.mp4",
            "in_hint": 0.0,
            "max_dur": 7.4,
            "role": "front_pov",
            "grade": "morning_kodak_warmth",
            "emotion": "warm_smiling_gratitude",
            "vfx": "horizon_tracked_pin_callout",
            "vfx_params": {"label": "MOUNTAIN PUPPY", "sublabel": "POONDI HAMLET | NEW FRIEND", "anchor_xy": [0.63, 0.62]},
            "vo": "And right outside the door, a playful little mountain puppy trotted over through the dust to greet us.",
            "in_reel": True,
        },
        {
            "file": "trip_20251226_215_sub00_rear_selfie_16x9.mp4",
            "in_hint": 1.0,
            "max_dur": 8.4,
            "role": "rear_selfie",
            "grade": "morning_kodak_warmth",
            "emotion": "warm_smiling_gratitude",
            "vo": "Inside a warm wooden homestay cabin lined with red woven mats, we kicked off our muddy boots and thawed out.",
        },
        {
            "file": "trip_20251226_215_sub02_rear_selfie_16x9.mp4",
            "in_hint": 1.0,
            "max_dur": 5.2,
            "role": "rear_selfie",
            "grade": "morning_kodak_warmth",
        },
        {
            "file": "trip_20251226_216_sub00_rear_selfie_16x9.mp4",
            "in_hint": 1.2,
            "max_dur": 8.6,
            "role": "rear_selfie",
            "grade": "morning_kodak_warmth",
            "dialogue": "Why are you craving chicken curry right now? Honestly, anything hot on a plate is fine!",
        },
        {
            "file": "trip_20251226_216_sub03_rear_selfie_16x9.mp4",
            "in_hint": 1.0,
            "max_dur": 7.8,
            "role": "rear_selfie",
            "grade": "morning_kodak_warmth",
            "emotion": "midnight_campfire_intimacy",
            "vo": "Ten unhurried minutes trading jokes inside that wooden Poondi cabin felt like time had slowed to a standstill.",
        },
        {
            "file": "trip_20251227_217_sub00_rear_selfie_16x9.mp4",
            "in_hint": 1.5,
            "max_dur": 8.4,
            "role": "rear_selfie",
            "grade": "forest_reserve_emerald",
            "emotion": "open_road_euphoria",
            "vo": "One last sun-dappled eucalyptus forest lane carried us quietly across the upper Poondi ridge.",
        },
        {
            "file": "trip_20251227_217_rear_selfie_16x9.mp4",
            "in_hint": 10.0,
            "max_dur": 5.2,
            "role": "rear_selfie",
            "grade": "forest_reserve_emerald",
        },
        {
            "file": "trip_20251228_218_vista_16x9.mp4",
            "in_hint": 0.0,
            "max_dur": 7.4,
            "role": "front_pov",
            "grade": "morning_kodak_warmth",
            "emotion": "hushed_wonder_tension",
            "vo": "On our final morning, every shred of fog lifted... unveiling clear blue skies across the upper mountains.",
        },
        {
            "file": "trip_20251228_219_vista_16x9.mp4",
            "in_hint": 0.0,
            "max_dur": 7.4,
            "role": "front_pov",
            "grade": "morning_kodak_warmth",
            "emotion": "open_road_euphoria",
            "vfx": "depth_kinetic_split_callout",
            "vfx_params": {"headline": "POONDI VALLEY", "eyebrow": "SUMMIT 05 | TERRACED HIGHLANDS"},
            "vo": "Sunlit emerald terraces and red-roofed farmhouses stepped all the way across Poondi's sculpted hills.",
            "in_reel": True,
        },
        {
            "file": "trip_20251228_220_vista_16x9.mp4",
            "in_hint": 0.0,
            "max_dur": 7.4,
            "role": "front_pov",
            "grade": "dawn_highway_gold",
            "emotion": "warm_smiling_gratitude",
            "vo": "Wayanad, Ooty, Kinnakorai, Kodaikanal, and Poondi... five summits, zero plans, and one ride we will carry for life.",
            "in_reel": True,
        },
    ]


def compile_full_bike_trip_odyssey(
    flat_manifest: FlatManifest,
    project_dir: Path,
    *,
    format_preset: str = "youtube_vlog_16x9",
    custom_beats_spec: Optional[list[dict[str, Any]]] = None,
    custom_plan_id: Optional[str] = None,
    custom_title: Optional[str] = None,
) -> EditPlan:
    """Compile the Long-Form 5-Chapter South India Mountain Bike Trip Documentary (`16:9`, `9:16`, or `3m` confirmation preview)."""
    is_reel = format_preset == "insta_reel_9x16"
    target_w, target_h = (1080, 1920) if is_reel else (1920, 1080)

    flat_dir = project_dir / "01_flat_streams"
    vo_cache = project_dir / "05_audio" / "_vo_cache"
    vo_cache.mkdir(parents=True, exist_ok=True)
    stream_by_path = {Path(s.flat_video_path).name: s for s in flat_manifest.flat_streams}
    asset_by_id = {a.asset_id: a for a in flat_manifest.parent_assets}

    raw_spec = custom_beats_spec if custom_beats_spec is not None else _odyssey_beats_spec()
    beats = [b for b in raw_spec if (not is_reel or b.get("in_reel"))]

    clips: list[TimelineClip] = []
    captions: list[CaptionCue] = []
    angle_use_counter: Counter[tuple[str, str]] = Counter()
    cursor = 0.0
    prev_src_name = ""
    prev_in_sec = -1.0
    prev_lab_b: Optional[float] = None

    for idx, b in enumerate(beats):
        seg_id = f"seg_{idx + 1:03d}"
        fname = b["file"]
        role = str(b.get("role") or "front_pov")

        if is_reel and fname.endswith("_16x9.mp4"):
            alt_9 = fname[: -len("_16x9.mp4")] + "_9x16.mp4"
            if (flat_dir / alt_9).exists():
                fname = alt_9

        src_p = (flat_dir / fname).resolve()
        if not src_p.exists():
            raise FileNotFoundError(f"Missing beat stream {src_p} on {seg_id}")

        fs = stream_by_path.get(fname)
        pa = asset_by_id.get(fs.parent_asset_id) if fs else None
        asset_angle_key = (pa.asset_id if pa else fname, role)

        # Prevent >=3x same-(asset, role) repetition automatically by flipping angle if paired stream exists
        if angle_use_counter[asset_angle_key] >= 2 and not b.get("vfx"):
            alt_role = "rear_selfie" if role == "front_pov" else "front_pov"
            alt_fname = fname.replace(f"_{role}_", f"_{alt_role}_")
            if alt_fname != fname and (flat_dir / alt_fname).exists():
                fname = alt_fname
                role = alt_role
                src_p = (flat_dir / fname).resolve()
                fs = stream_by_path.get(fname)
                pa = asset_by_id.get(fs.parent_asset_id) if fs else None
                asset_angle_key = (pa.asset_id if pa else fname, role)

        angle_use_counter[asset_angle_key] += 1
        total_dur, _, _, _ = _probe_video_meta(src_p)
        stream_id = fs.stream_id if fs else src_p.stem
        sync_gid = fs.sync_group_id if fs else f"sg_{src_p.stem}"

        dialogue_txt: Optional[str] = b.get("dialogue")
        vo_txt: Optional[str] = b.get("vo")
        scene_emotion: Optional[str] = b.get("emotion")
        has_speech = bool(dialogue_txt)

        in_s = min(float(b["in_hint"]), max(0.0, total_dur - 2.0))
        if fname == prev_src_name and in_s < prev_in_sec:
            in_s = min(max(0.0, total_dur - 3.0), prev_in_sec + 0.5)

        avail_from_in = max(1.5, total_dur - in_s)
        max_allowed = 6.2 if (is_reel and not has_speech and not vo_txt) else 10.6
        cap_dur = min(float(b["max_dur"]), avail_from_in, max_allowed)

        if has_speech:
            target_dur = cap_dur
            spoken_dur = max(1.5, target_dur - 0.35)
        elif vo_txt:
            _, nat_dur, _ = pre_synthesize_calm_narration(vo_txt, vo_cache, scene_emotion=scene_emotion)
            desired = nat_dur + 0.64
            if desired <= avail_from_in and desired <= 10.8:
                target_dur = max(min(float(b["max_dur"]), 4.4), round(desired, 2))
            elif desired <= total_dur and desired <= 10.8 and fname != prev_src_name:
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

        # Pre-flight midpoint optical clarity check & micro-offset rescue (for non-dialogue VO/ambient shots)
        mid_t = in_s + played_dur * 0.48
        ok_clar, _, _, lab_b = _measure_frame_clarity_and_wb(src_p, mid_t)
        if not ok_clar and not has_speech and total_dur > played_dur + 1.5:
            best_cand_in = in_s
            best_lap = -1.0
            for cand_in in np.linspace(0.0, max(0.1, total_dur - played_dur - 0.1), 5):
                if fname == prev_src_name and float(cand_in) < prev_in_sec:
                    continue
                ok_c, lp_c, llp_c, lb_c = _measure_frame_clarity_and_wb(src_p, float(cand_in) + played_dur * 0.48)
                score_c = lp_c + llp_c * 2.0 + (500.0 if ok_c else 0.0)
                if score_c > best_lap:
                    best_lap = score_c
                    best_cand_in = round(float(cand_in), 2)
                    lab_b = lb_c
            in_s = best_cand_in
            out_s = round(min(total_dur, in_s + target_dur), 3)
            played_dur = max(0.5, out_s - in_s)

        # Auto-insert smooth dissolve on the preceding beat whenever crossing large daylight <-> night WB jumps
        if prev_lab_b is not None and clips and abs(lab_b - prev_lab_b) > 15.5:
            prev_cl = clips[-1]
            prev_len = prev_cl.out_sec - prev_cl.in_sec
            if prev_cl.transition_out == "cut" and prev_len >= 2.2:
                xf_auto = round(min(0.38, prev_len * 0.22), 2)
                prev_cl.transition_out = "xfade_fade"
                prev_cl.transition_dur_sec = xf_auto
                cursor = max(0.2, cursor - xf_auto)

        prev_lab_b = lab_b
        prev_src_name = fname
        prev_in_sec = in_s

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
                view_role=role,
                source_path=str(src_p),
                in_sec=round(in_s, 3),
                out_sec=out_s,
                speed=1.0,
                has_original_speech=has_speech,
                voiceover_text=None if has_speech else vo_txt,
                whats_happening=b.get("chapter") or (dialogue_txt or vo_txt or "Atmospheric mountain breathing moment")[:90],
                audio_mode="dialogue" if has_speech else "cinematic_ambient",
                transition_out=tr_out,  # type: ignore[arg-type]
                transition_dur_sec=tr_dur,
                caption_beat=dialogue_txt if has_speech else vo_txt,
                visual_effect=vfx_mode,
                vfx_params=vfx_params,
                color_grade_preset=b.get("grade", "morning_kodak_warmth"),
                scene_emotion=scene_emotion,
                music_cue=b.get("music_cue"),
                expected_visual_subjects=list(b.get("expected_subjects") or []),
            )
        )

        # Top chapter stamp ONLY when clip has no 2.5D VFX title (zero badge collision!)
        ch_title = b.get("chapter")
        if ch_title and not vfx_mode:
            captions.append(
                CaptionCue(
                    cue_id=f"chap_{seg_id}",
                    start_sec=round(cursor + 0.18, 3),
                    end_sec=round(cursor + min(3.5, played_dur - 0.25), 3),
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

    # Bar-aligned loopable music bed (audio.py loops seamlessly with `-stream_loop -1`)
    ensure_default_music_track(DEFAULT_MUSIC_PATH, duration_sec=180.0)

    plan_id = custom_plan_id or ("plan_full_bike_trip_reel_9x16" if is_reel else "plan_full_bike_trip_odyssey_16x9")
    plan = EditPlan(
        plan_id=plan_id,
        story_id="story_five_summit_odyssey_v07",
        title=custom_title or "Five Summits Unplanned: Bengaluru to Wayanad, Ooty, Kinnakorai, Kodaikanal & Poondi",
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
            "v0.6 Long-Form 5-Chapter Documentary (~15-21m) compiled from 100% full-duration analysis of all 200 Drive recordings: "
            "6-Emotion Scene-Coupled Qwen3-TTS 1.7B Creator Voice + 28 Live DJI Mic Mini Trip Conversations + Atmospheric Breathing Swells."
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


def _three_minute_preview_beats_spec() -> list[dict[str, Any]]:
    """29-beat (~3m 04s) Dynamic-Rhythm 5-Summit Proof-of-Concept Master Preview:
    - 100% Upright 16:9 verified frames + Qwen3-VL-4B subject grounding (including grazing Nilgiri sheep in `104_rear_selfie`!)
    - 5 Distinct Licensed Studio Music Movements + 2 Raw No-Music Diegetic Tension Pockets (zero repetitive loop!)
    - 100% Pure Single-Speaker Vishnu Voice (`v07_pure_vishnu_xvec`) + Fast Beat Montages + Uninterrupted Live Conversations
    - Verified Geo-Historical, Weather & Specialty Location Dossier HUD Cards across the 5 Summits
    """
    return [
        # --- COLD-OPEN HOOK (0:00 - 0:12): High-stakes flash cuts on atmospheric tension drone ---
        {
            "chapter": "COLD OPEN | 5 SUMMITS UNPLANNED",
            "file": "flowstate_042_16x9.mp4",
            "in_hint": 15.2,
            "max_dur": 2.6,
            "role": "front_pov",
            "grade": "forest_reserve_emerald",
            "music_cue": "infraction_distant_cinematic_drone",
            "expected_subjects": ["elephant"],
        },
        {
            "file": "trip_20251223_129_sub02_rear_selfie_16x9.mp4",
            "in_hint": 0.8,
            "max_dur": 4.8,
            "role": "rear_selfie",
            "grade": "twilight_astro_indigo",
            "dialogue": "Ride carefully down this stretch — wild elephants cross this road at night!",
        },
        {
            "file": "trip_20251226_216_sub00_rear_selfie_16x9.mp4",
            "in_hint": 1.2,
            "max_dur": 4.8,
            "role": "rear_selfie",
            "grade": "morning_kodak_warmth",
            "dialogue": "Why are you craving chicken curry right now? Anything hot on a plate is fine!",
            "transition_out": "xfade_fade",
            "transition_dur": 0.35,
        },
        # --- MOVEMENT 1: BENGALURU DAWN LAUNCH & FAST BEAT-CUT HIGHWAY MONTAGE (Indie Folk) ---
        {
            "file": "flowstate_019_16x9.mp4",
            "in_hint": 0.0,
            "max_dur": 6.4,
            "role": "front_pov",
            "grade": "dawn_highway_gold",
            "emotion": "dawn_anticipation",
            "music_cue": "infraction_never_alone_indie_folk",
            "vfx": "depth_kinetic_split_callout",
            "vfx_params": {"headline": "6:57 AM", "eyebrow": "BENGALURU | 5 SUMMITS · ZERO BOOKINGS"},
            "vo": "Six fifty-seven out of Bengaluru... five mountain summits ahead, one tent strapped behind us, and zero hotel bookings.",
        },
        {
            "file": "flowstate_022_16x9.mp4",
            "in_hint": 6.0,
            "max_dur": 2.0,
            "role": "front_pov",
            "grade": "dawn_highway_gold",
        },
        {
            "file": "flowstate_023_16x9.mp4",
            "in_hint": 5.0,
            "max_dur": 2.1,
            "role": "front_pov",
            "grade": "dawn_highway_gold",
        },
        {
            "file": "flowstate_024_16x9.mp4",
            "in_hint": 2.0,
            "max_dur": 2.1,
            "role": "front_pov",
            "grade": "dawn_highway_gold",
        },
        # --- DIEGETIC TENSION POCKET: BANDIPUR 1931 ROYAL RESERVE (MUSIC CUTS OUT COMPLETELY!) ---
        {
            "file": "trip_20251221_040_sub00_front_pov_16x9.mp4",
            "in_hint": 2.0,
            "max_dur": 7.0,
            "role": "front_pov",
            "grade": "forest_reserve_emerald",
            "emotion": "hushed_wonder_tension",
            "music_cue": "off",
            "vfx": "location_dossier_hud_card",
            "vfx_params": {
                "title": "BANDIPUR TIGER RESERVE",
                "weather": "950 M | DEC 21C DRY CANOPY",
                "history": "1931 MYSORE ROYAL PRESERVE & UNESCO BIOSPHERE",
                "specialty": "ASIA'S LARGEST WILD ELEPHANT CORRIDOR",
            },
            "vo": "Entering Bandipur's nineteen thirty-one wildlife sanctuary, everything went dead quiet... because this road cuts through Asia's largest elephant corridor.",
        },
        {
            "file": "flowstate_042_16x9.mp4",
            "in_hint": 14.0,
            "max_dur": 7.6,
            "role": "front_pov",
            "grade": "forest_reserve_emerald",
            "emotion": "hushed_wonder_tension",
            "expected_subjects": ["elephant"],
            "vfx": "horizon_tracked_pin_callout",
            "vfx_params": {"label": "WILD TUSKER", "sublabel": "10 FT FROM FRONT WHEEL", "anchor_xy": [0.58, 0.45]},
            "vo": "Barely ten feet from our front tyre... a wild tusker stepped calmly out of the bamboo.",
        },
        # --- MOVEMENT 2: WAYANAD 6,000 BCE EDAKKAL CLIFF, CHATGPT SCRAMBLE & CHECHI'S KITCHEN (Acoustic Folk) ---
        {
            "file": "trip_20251222_071_sub01_chatgpt_flowstate_16x9.mp4",
            "in_hint": 1.2,
            "max_dur": 8.0,
            "role": "front_pov",
            "grade": "morning_kodak_warmth",
            "music_cue": "infraction_the_farmer_acoustic_folk",
            "dialogue": "So we started checking on ChatGPT where legal tent camping was possible without going deep into tiger forest!",
        },
        {
            "file": "flowstate_055_16x9.mp4",
            "in_hint": 24.0,
            "max_dur": 8.6,
            "role": "front_pov",
            "grade": "morning_kodak_warmth",
            "emotion": "warm_smiling_gratitude",
            "vfx": "location_dossier_hud_card",
            "vfx_params": {
                "title": "EDAKKAL & SULTAN BATHERY",
                "weather": "1,200 M | DEC 12C NIGHT MIST",
                "history": "6,000 BCE STONE AGE PETROGLYPHS & TIPU'S BATTERY",
                "specialty": "MALABAR PEPPER & ROBUSTA COFFEE ESTATES",
            },
            "vo": "Past Sultan Bathery, right below Edakkal's eight-thousand-year-old Stone Age rock carvings, a five-hundred-rupee clifftop camp saved our night.",
        },
        {
            "file": "flowstate_057_16x9.mp4",
            "in_hint": 42.5,
            "max_dur": 5.6,
            "role": "front_pov",
            "grade": "morning_kodak_warmth",
            "vfx": "depth_title_behind_subject",
            "vfx_params": {"title": "WAYANAD", "subtitle": "SUMMIT 01 | 1,200M CLIFFTOP CAMP"},
            "dialogue": "This corner, not that one — this spot is flat and will be cozy!",
            "transition_out": "xfade_fade",
            "transition_dur": 0.36,
        },
        {
            "file": "fs_a_38e3b773e8_rear_selfie_s00_16x9.mp4",
            "in_hint": 4.8,
            "max_dur": 6.8,
            "role": "rear_selfie",
            "grade": "twilight_astro_indigo",
            "emotion": "midnight_campfire_intimacy",
            "vfx": "starlight_bokeh_parallax_title",
            "vfx_params": {"title": "SEA OF STARS", "eyebrow": "10C NIGHT | 900M ABOVE KALPETTA"},
            "vo": "Ten degrees outside our tent... while Kalpetta valley glittered nine hundred metres below.",
            "transition_out": "xfade_fade",
            "transition_dur": 0.38,
        },
        {
            "file": "fs_a_40f9b836b9_front_pov_s00_16x9.mp4",
            "in_hint": 34.5,
            "max_dur": 5.8,
            "role": "front_pov",
            "grade": "morning_kodak_warmth",
            "dialogue": "We need more water — this is three Maggi, not one Maggi!",
        },
        {
            "file": "fs_a_76f3212e12_front_pov_s00_16x9.mp4",
            "in_hint": 6.0,
            "max_dur": 7.8,
            "role": "front_pov",
            "grade": "morning_kodak_warmth",
            "emotion": "warm_smiling_gratitude",
            "vfx": "subject_pop_freeze_cutout",
            "vfx_params": {"title": "CHECHI'S KITCHEN", "subtitle": "HOMELY MALABAR PAROTTA", "freeze_at_frac": 0.28, "hold_sec": 1.15},
            "vo": "Hot Kerala parotta at Chechi's roadside kitchen fueled our big climb into the Nilgiris.",
        },
        # --- MOVEMENT 3: OOTY 2,240M HAIRPINS, GRAZING MOUNTAIN SHEEP & KINNAKORAI 5C CHAI (Landforms Documentary) ---
        {
            "file": "trip_20251222_095_sub00_front_pov_16x9.mp4",
            "in_hint": 2.0,
            "max_dur": 2.0,
            "role": "front_pov",
            "grade": "forest_reserve_emerald",
            "music_cue": "infraction_landforms_documentary",
        },
        {
            "file": "trip_20251222_096_sub00_front_pov_16x9.mp4",
            "in_hint": 2.0,
            "max_dur": 2.1,
            "role": "front_pov",
            "grade": "forest_reserve_emerald",
        },
        {
            "file": "trip_20251222_097_front_pov_16x9.mp4",
            "in_hint": 2.0,
            "max_dur": 7.4,
            "role": "front_pov",
            "grade": "forest_reserve_emerald",
            "emotion": "open_road_euphoria",
            "vfx": "depth_kinetic_split_callout",
            "vfx_params": {"headline": "2,240 M", "eyebrow": "SUMMIT 02 | OOTY & TODA HIGHLANDS"},
            "vo": "Thirty-six hairpins launched us two thousand two hundred metres up into Ooty's ancestral Toda hills and winter tea terraces!",
        },
        {
            "file": "trip_20251222_104_rear_selfie_16x9.mp4",
            "in_hint": 1.0,
            "max_dur": 8.0,
            "role": "rear_selfie",
            "grade": "morning_kodak_warmth",
            "emotion": "warm_smiling_gratitude",
            "expected_subjects": ["sheep"],
            "vo": "Look right along that highland stream embankment... an entire flock of mountain sheep grazing peacefully in the crisp Nilgiri sun.",
        },
        {
            "file": "trip_20251223_121_rear_selfie_16x9.mp4",
            "in_hint": 2.0,
            "max_dur": 8.6,
            "role": "rear_selfie",
            "grade": "forest_reserve_emerald",
            "emotion": "open_road_euphoria",
            "vfx": "location_dossier_hud_card",
            "vfx_params": {
                "title": "KINNAKORAI | SUMMIT 03",
                "weather": "2,050 M | DEC 5C FROST MORNINGS",
                "history": "BADAGA END-OF-ROAD KUNDAH BORDER HAMLET",
                "specialty": "SLOW-GROWN HIGH-ALTITUDE ORTHODOX CHAI",
            },
            "vo": "Then we reached Kinnakorai — the literal end of the motorable road in Kundah, where five-degree frost concentrates pure Nilgiri tea aroma.",
        },
        {
            "file": "trip_20251223_124_sub00_rear_selfie_16x9.mp4",
            "in_hint": 1.2,
            "max_dur": 6.4,
            "role": "rear_selfie",
            "grade": "morning_kodak_warmth",
            "dialogue": "If you want, come straight to our house — you are always welcome home!",
        },
        {
            "file": "trip_20251223_124_sub01_rear_selfie_16x9.mp4",
            "in_hint": 1.2,
            "max_dur": 7.2,
            "role": "rear_selfie",
            "grade": "morning_kodak_warmth",
            "dialogue": "Your name is Vishnu — next time you ride here, we will share tea and fresh homemade chai powder!",
        },
        # --- MOVEMENT 4: PALANI 400M WIND GAP -> KODAIKANAL 1906 PINE CATHEDRAL & CAMPFIRE (Scott Buckley Undertow) ---
        {
            "file": "trip_20251224_143_sub00_front_pov_16x9.mp4",
            "in_hint": 2.0,
            "max_dur": 7.2,
            "role": "front_pov",
            "grade": "morning_kodak_warmth",
            "emotion": "open_road_euphoria",
            "music_cue": "scott_buckley_undertow",
            "expected_subjects": ["wind turbines"],
            "vo": "Dropping into Palani's thirty-degree wind-funnel plains, giant turbines spun across the horizon before our climb to Kodaikanal.",
        },
        {
            "file": "trip_20251225_172_front_pov_16x9.mp4",
            "in_hint": 2.0,
            "max_dur": 8.6,
            "role": "front_pov",
            "grade": "forest_reserve_emerald",
            "emotion": "hushed_wonder_tension",
            "vfx": "depth_title_behind_subject",
            "vfx_params": {"title": "KODAIKANAL", "subtitle": "SUMMIT 04 | 1906 H.D. BRYANT PINE FOREST"},
            "vo": "Two thousand one hundred metres up, Christmas sunlight poured through Kodaikanal's tall pine forest, planted in nineteen oh six by H. D. Bryant.",
            "transition_out": "xfade_fade",
            "transition_dur": 0.38,
        },
        {
            "file": "trip_20251225_192_rear_selfie_16x9.mp4",
            "in_hint": 1.5,
            "max_dur": 6.8,
            "role": "rear_selfie",
            "grade": "twilight_astro_indigo",
            "emotion": "midnight_campfire_intimacy",
            "vfx": "starlight_bokeh_parallax_title",
            "vfx_params": {"title": "HIGHLAND CAMP", "eyebrow": "7C NIGHT | KODAIKANAL RIVER VALLEY"},
            "vo": "Turned back from wild forest zones at dusk, we pitched under warm fairy lights in a seven-degree mountain camp.",
        },
        {
            "file": "trip_20251225_204_sub01_rear_selfie_16x9.mp4",
            "in_hint": 4.2,
            "max_dur": 7.0,
            "role": "rear_selfie",
            "grade": "twilight_astro_indigo",
            "expected_subjects": ["people"],
            "dialogue": "It's a synthetic composite material — lightweight, and five times stronger than steel!",
            "transition_out": "xfade_fade",
            "transition_dur": 0.40,
        },
        # --- MOVEMENT 5: POONDI 2,000M HILL-GARLIC TERRACED FRONTIER FINALE (Scott Buckley Distant Sun Peak Swell) ---
        {
            "file": "trip_20251226_212_vista_16x9.mp4",
            "in_hint": 0.0,
            "max_dur": 6.6,
            "role": "front_pov",
            "grade": "morning_kodak_warmth",
            "emotion": "warm_smiling_gratitude",
            "music_cue": "swell:scott_buckley_the_distant_sun",
            "vfx": "horizon_tracked_pin_callout",
            "vfx_params": {"label": "POONDI HAMLET", "sublabel": "SUMMIT 05 | MOUNTAIN PUPPY WELCOME", "anchor_xy": [0.63, 0.62]},
            "vo": "Pushing past Mannavanur into Poondi hamlet, a playful mountain puppy trotted out through the mist to welcome us.",
        },
        {
            "file": "trip_20251228_219_vista_16x9.mp4",
            "in_hint": 0.0,
            "max_dur": 7.8,
            "role": "front_pov",
            "grade": "morning_kodak_warmth",
            "emotion": "open_road_euphoria",
            "vfx": "location_dossier_hud_card",
            "vfx_params": {
                "title": "POONDI TERRACED VALLEY",
                "weather": "2,000 M | DEC 8C BLUE-SKY WINTER",
                "history": "UPPER PALANI HILLS AGRARIAN FRONTIER",
                "specialty": "MEDICINAL HILL GARLIC & TERRACED CARROTS",
            },
            "vo": "When the clouds parted, Poondi's two-thousand-metre amphitheatre of medicinal hill-garlic and carrot terraces glowed under clear December skies.",
        },
        {
            "file": "trip_20251228_220_vista_16x9.mp4",
            "in_hint": 0.0,
            "max_dur": 7.8,
            "role": "front_pov",
            "grade": "dawn_highway_gold",
            "emotion": "warm_smiling_gratitude",
            "vfx": "depth_kinetic_split_callout",
            "vfx_params": {"headline": "5 SUMMITS", "eyebrow": "WAYANAD · OOTY · KINNAKORAI · KODAI · POONDI"},
            "vo": "Wayanad, Ooty, Kinnakorai, Kodaikanal, and Poondi... five summits, zero plans, and one ride etched in us forever.",
        },
    ]


def compile_three_minute_confirmation_preview(
    flat_manifest: FlatManifest,
    project_dir: Path,
) -> EditPlan:
    """Compile the ~3-minute 16:9 dynamic-rhythm confirmation master for rapid creator review."""
    return compile_full_bike_trip_odyssey(
        flat_manifest,
        project_dir,
        format_preset="youtube_vlog_16x9",
        custom_beats_spec=_three_minute_preview_beats_spec(),
        custom_plan_id="plan_full_bike_trip_preview_3m_16x9",
        custom_title="Five Summits Unplanned (3-Minute Confirmation Master Preview)",
    )
