"""Phase 3A — Insta360 All-Angle Spatial Scene Atlas (`SpatialSceneAtlas`, $0.00 GCP).

Documents ALL compass angles (`0°`, `+55°`, `+125°`, `180°`, `-125°`, `-55°`) across time windows
so the AI Story Director knows WHO and WHAT is visible in every direction:
- Detects faces & face luminance (`YuNet` / OpenCV Haar cascade) to identify `active_speaker_visible`
  and never mistake a headless white T-shirt (`occluded_torso_or_mount`) for a good shot.
- Detects pinpoint night-sky / valley starlight clusters (`landscape_vista`) so dark starry vistas
  are never discarded by brightness thresholds.
- Links deictic spoken cues ("look", "backside", "mist", "river", "stars", "elephant") to the
  compass yaw showing the referenced target (`deictic_cue` + `recommended_cutaway_yaws`).
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from vidx.core.schemas import (
    AngleObservation,
    ConversationPhrase,
    FlatManifest,
    ProjectionType,
    SpatialSceneAtlas,
    SpatialWindowRecord,
)
from vidx.m01_reframe.reframe import load_reframe_presets, probe_compass_window

ROLE_YAW_MAP: dict[str, float] = {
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

_DEICTIC_KEYWORDS: dict[str, list[str]] = {
    "mist_or_clouds": ["mist", "cloud", "backside", "fog"],
    "river_or_water": ["river", "water", "stream"],
    "stars_or_lights": ["star", "lights", "town", "valley"],
    "wildlife": ["elephant", "tiger", "deer", "animal"],
    "campfire_or_stove": ["fire", "flame", "maggi", "boil", "salt", "lantern", "switch"],
}

def detect_faces_and_luma(frame_bgr: np.ndarray) -> tuple[int, float]:
    """Return `(face_count, mean_face_luma_0_255)` using macOS Apple Vision Neural Engine face detection."""
    h, w = frame_bgr.shape[:2]
    if h < 16 or w < 16:
        return 0, 0.0
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)

    try:
        import Quartz  # type: ignore[import-not-found]
        import Vision  # type: ignore[import-not-found]

        ok_enc, buf = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        if ok_enc:
            ns_data = Quartz.CFDataCreate(None, buf.tobytes(), len(buf))
            handler = Vision.VNImageRequestHandler.alloc().initWithData_options_(ns_data, None)
            req = Vision.VNDetectFaceRectanglesRequest.alloc().init()
            success, _ = handler.performRequests_error_([req], None)
            if success and req.results():
                lumas: list[float] = []
                for obs in req.results():
                    bb = obs.boundingBox()
                    # Vision normalized coords have origin at bottom-left
                    x0 = max(0, int(bb.origin.x * w))
                    x1 = min(w, int((bb.origin.x + bb.size.width) * w))
                    y0 = max(0, int((1.0 - bb.origin.y - bb.size.height) * h))
                    y1 = min(h, int((1.0 - bb.origin.y) * h))
                    if x1 > x0 + 4 and y1 > y0 + 4:
                        lumas.append(float(gray[y0:y1, x0:x1].mean()))
                if lumas:
                    return len(lumas), round(sum(lumas) / len(lumas), 1)
        return 0, 0.0
    except Exception:
        # Pure-NumPy YCrCb skin-oval connected-components fallback for non-macOS CI
        ycrcb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2YCrCb)
        skin = ((ycrcb[:, :, 1] >= 135) & (ycrcb[:, :, 1] <= 178) & (ycrcb[:, :, 2] >= 85) & (ycrcb[:, :, 2] <= 128)).astype(np.uint8)
        n_lbl, _, stats, _ = cv2.connectedComponentsWithStats(skin)
        min_area = max(120, int(h * w * 0.008))
        max_area = int(h * w * 0.35)
        boxes = [stats[i] for i in range(1, n_lbl) if min_area <= stats[i, cv2.CC_STAT_AREA] <= max_area]
        if not boxes:
            return 0, 0.0
        lumas = [
            float(gray[b[cv2.CC_STAT_TOP] : b[cv2.CC_STAT_TOP] + b[cv2.CC_STAT_HEIGHT], b[cv2.CC_STAT_LEFT] : b[cv2.CC_STAT_LEFT] + b[cv2.CC_STAT_WIDTH]].mean())
            for b in boxes[:4]
        ]
        return len(lumas), round(sum(lumas) / len(lumas), 1)


def analyze_single_angle_frame(
    frame_bgr: np.ndarray,
    *,
    direction_name: str,
    yaw: float,
    pitch: float = 0.0,
    has_active_speech: bool = False,
    deictic_topic: Optional[str] = None,
) -> AngleObservation:
    """Classify semantic role, visible subjects, active speaker visibility, and quality for 1 compass tile."""
    h, w = frame_bgr.shape[:2]
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)

    face_count, face_luma = detect_faces_and_luma(frame_bgr)
    mean_luma = float(gray.mean())
    upper_luma = float(gray[: int(h * 0.48), :].mean())
    lower_center = gray[int(h * 0.45) :, int(w * 0.22) : int(w * 0.78)]
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    # Pinpoint night stars / town valley lights detector: dark background + crisp bright point speckles!
    dark_frac = float((gray < 28).mean())
    pinpoint_stars = float((gray > 115).mean())
    is_starry_night_vista = dark_frac > 0.72 and 0.0006 <= pinpoint_stars <= 0.08

    # Warm campfire flame detector (high V, high S, orange-red hue 0..26)
    fire_mask = (hsv[:, :, 0] <= 26) & (hsv[:, :, 1] >= 135) & (hsv[:, :, 2] >= 175)
    fire_frac = float(fire_mask.mean())

    # Green forest / foliage fraction
    green_mask = (hsv[:, :, 0] >= 32) & (hsv[:, :, 0] <= 88) & (hsv[:, :, 1] >= 45) & (hsv[:, :, 2] >= 40)
    green_frac = float(green_mask.mean())

    # Headless torso / close mount obstruction detector (e.g., white t-shirt filling lower-center without a face!)
    lower_fill_std = float(lower_center.std())
    lower_bright = float(lower_center.mean())
    is_headless_obstruction = (
        face_count == 0
        and not is_starry_night_vista
        and lower_bright > upper_luma * 1.45
        and lower_fill_std > 28.0
        and upper_luma < 45.0
    )

    subjects: list[str] = []
    if is_headless_obstruction:
        role = "occluded_torso_or_mount"
        desc = "Close torso or camera mount obstructing lens without visible face"
        comp_q = 0.18
    elif mean_luma < 9.0 and not is_starry_night_vista and fire_frac < 0.003:
        role = "pitch_dark_empty"
        desc = "Unlit pitch-dark direction with no discernible subject"
        comp_q = 0.08
    elif face_count >= 2:
        role = "companion_or_group"
        subjects.extend(["multiple_people", "group_interaction"])
        desc = f"{face_count} people visible facing camera in conversation or camp activity"
        comp_q = min(0.95, 0.72 + min(0.20, sharpness / 600.0))
    elif face_count == 1:
        role = "rider_selfie"
        subjects.append("speaker_face")
        if fire_frac > 0.004 or mean_luma < 55.0:
            subjects.append("firelit_night_portrait")
        if is_starry_night_vista:
            subjects.append("starry_valley_background")
        desc = "Primary person face clearly visible in frame" + (" with starry valley behind" if is_starry_night_vista else "")
        comp_q = min(0.94, 0.74 + min(0.18, sharpness / 600.0))
    elif fire_frac >= 0.008:
        role = "campfire_or_activity"
        subjects.append("campfire_flames")
        if is_starry_night_vista:
            subjects.append("starry_town_lights")
        desc = "Glowing campfire flames" + (" above sparkling valley lights" if is_starry_night_vista else " at night campsite")
        comp_q = 0.84
    elif is_starry_night_vista:
        role = "landscape_vista"
        subjects.append("starry_town_lights")
        desc = "Dark night horizon dotted with pinpoint starry valley and town lights"
        comp_q = 0.82
    elif abs(yaw) <= 30.0 and upper_luma > 95.0:
        role = "road_ahead" if green_frac < 0.35 else "landscape_vista"
        subjects.append("open_horizon" if green_frac < 0.35 else "forest_canopy_vista")
        desc = "Forward road and open sky horizon" if role == "road_ahead" else "Lush forest canopy and misty hillside vista"
        comp_q = min(0.88, 0.60 + min(0.24, sharpness / 700.0))
    else:
        role = "landscape_vista"
        if green_frac > 0.25:
            subjects.append("forest_foliage")
        if upper_luma > 175.0:
            subjects.append("mist_or_bright_sky")
        desc = f"Wide surrounding {direction_name} vista ({'forest & hills' if green_frac > 0.25 else 'open sky & terrain'})"
        comp_q = min(0.82, 0.54 + min(0.22, sharpness / 700.0))

    active_spk = bool(has_active_speech and face_count >= 1)
    has_deictic = False
    if deictic_topic == "mist_or_clouds" and "mist_or_bright_sky" in subjects:
        has_deictic = True
    elif deictic_topic == "stars_or_lights" and ("starry_town_lights" in subjects or is_starry_night_vista):
        has_deictic = True
    elif deictic_topic == "campfire_or_stove" and role in {"campfire_or_activity", "companion_or_group"}:
        has_deictic = True

    rec_fov = 76.0 if role in {"rider_selfie", "companion_or_group"} else (90.0 if role == "landscape_vista" else 82.0)

    return AngleObservation(
        direction_name=direction_name,
        yaw=yaw,
        pitch=pitch,
        actual_semantic_role=role,  # type: ignore[arg-type]
        visual_description=desc,
        subjects_visible=subjects,
        face_count=face_count,
        face_luma=face_luma,
        active_speaker_visible=active_spk,
        composition_quality=round(comp_q, 3),
        has_deictic_target=has_deictic,
        recommended_h_fov=rec_fov,
    )


def _detect_deictic_topic(transcript_window: str) -> Optional[str]:
    low = transcript_window.lower()
    for topic, kws in _DEICTIC_KEYWORDS.items():
        if any(k in low for k in kws):
            return topic
    return None


def build_spatial_scene_atlas(
    flat_manifest: FlatManifest,
    parent_phrases_map: dict[str, list[ConversationPhrase]],
    project_dir: Path,
    *,
    sample_interval_sec: float = 12.0,
) -> SpatialSceneAtlas:
    """Build `03_intel/spatial_scene_atlas.json` documenting all available 360° angles per sync group."""
    presets = load_reframe_presets()
    directions = presets.get("compass_directions", [])
    ih_fov = float(presets.get("fisheye_calibration", {}).get("ih_fov", 196.0))
    iv_fov = float(presets.get("fisheye_calibration", {}).get("iv_fov", 196.0))

    streams_by_parent: dict[str, list] = {}
    for fs in flat_manifest.flat_streams:
        if fs.aspect.value == "16:9":
            streams_by_parent.setdefault(fs.parent_asset_id, []).append(fs)

    windows: list[SpatialWindowRecord] = []

    for asset in flat_manifest.parent_assets:
        pid = asset.asset_id
        phrases = parent_phrases_map.get(pid, [])
        src_360 = Path(asset.proxy_local_path or asset.local_path)
        is_360 = asset.projection_type in {
            ProjectionType.DFISHEYE_DUAL_STREAM,
            ProjectionType.DFISHEYE_SINGLE_STREAM,
            ProjectionType.EQUIRECTANGULAR_360,
        }

        dur = max(1.0, asset.duration_sec or 10.0)
        step = max(6.0, min(sample_interval_sec, dur))
        t_cursor = 0.0

        while t_cursor < dur - 0.5:
            t_end = round(min(dur, t_cursor + step), 2)
            t_mid = round(0.5 * (t_cursor + t_end), 2)
            win_phrases = [p for p in phrases if p.end_sec > t_cursor and p.start_sec < t_end]
            win_text = " ".join(p.text for p in win_phrases)
            has_speech = len(win_phrases) > 0
            deictic = _detect_deictic_topic(win_text) if win_text else None

            angle_obs: list[AngleObservation] = []

            if is_360 and src_360.exists() and directions:
                # Direct 6-angle single-pass 360° probe (documents ALL 6 directions before any pruning!)
                probed = probe_compass_window(src_360, asset.projection_type, t_mid, directions, ih_fov, iv_fov)
                for d_cfg, tile_bgr in probed:
                    angle_obs.append(
                        analyze_single_angle_frame(
                            tile_bgr,
                            direction_name=d_cfg["name"],
                            yaw=float(d_cfg["yaw"]),
                            pitch=float(d_cfg.get("pitch", 0.0)),
                            has_active_speech=has_speech,
                            deictic_topic=deictic,
                        )
                    )
            else:
                # Document all extracted sibling flat streams for this parent asset at `t_mid`
                for fs in streams_by_parent.get(pid, []):
                    s_w0, s_w1 = fs.time_window
                    if not (s_w0 <= t_mid <= s_w1 + 0.5):
                        continue
                    mp4 = Path(fs.flat_video_path)
                    if not mp4.exists():
                        continue
                    cap = cv2.VideoCapture(str(mp4))
                    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
                    local_t = max(0.0, t_mid - s_w0)
                    cap.set(cv2.CAP_PROP_POS_FRAMES, int(local_t * fps))
                    ok, frm = cap.read()
                    cap.release()
                    if not ok or frm is None:
                        continue
                    small = cv2.resize(frm, (320, 180))
                    angle_obs.append(
                        analyze_single_angle_frame(
                            small,
                            direction_name=fs.view_role,
                            yaw=ROLE_YAW_MAP.get(fs.view_role, 0.0),
                            has_active_speech=has_speech,
                            deictic_topic=deictic,
                        )
                    )

            if angle_obs:
                # Rank primary yaw: prefer active speaker during speech, else highest composition quality!
                ranked = sorted(
                    angle_obs,
                    key=lambda a: (a.active_speaker_visible, a.composition_quality),
                    reverse=True,
                )
                prim_yaw = ranked[0].yaw
                cutaways = [
                    a.yaw
                    for a in ranked[1:]
                    if a.composition_quality >= 0.45
                    and a.actual_semantic_role not in {"occluded_torso_or_mount", "pitch_dark_empty"}
                ]
                deictic_targets = [a for a in angle_obs if a.has_deictic_target and a.yaw != prim_yaw]
                cue_str = None
                if deictic_targets and deictic:
                    tgt = deictic_targets[0]
                    cue_str = f"Deictic '{deictic}' -> cutaway to {tgt.direction_name} (yaw={tgt.yaw})"
                    if tgt.yaw not in cutaways:
                        cutaways.insert(0, tgt.yaw)

                windows.append(
                    SpatialWindowRecord(
                        parent_asset_id=pid,
                        sync_group_id=f"sg_{pid}",
                        t_start=round(t_cursor, 2),
                        t_end=t_end,
                        angles=angle_obs,
                        recommended_primary_yaw=prim_yaw,
                        recommended_cutaway_yaws=cutaways[:3],
                        deictic_cue=cue_str,
                    )
                )

            t_cursor = t_end

    atlas = SpatialSceneAtlas(project=flat_manifest.project, windows=windows)
    out_path = project_dir / "03_intel" / "spatial_scene_atlas.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(atlas.model_dump_json(indent=2), encoding="utf-8")
    return atlas
