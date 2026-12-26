"""Core Pydantic contracts shared across all VidX phases.

All modules communicate exclusively via versioned JSON files adhering to these schemas.
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field


class ProjectionType(str, Enum):
    STANDARD_RECTILINEAR = "standard_rectilinear"
    DFISHEYE_DUAL_STREAM = "dfisheye_dual_stream"
    DFISHEYE_SINGLE_STREAM = "dfisheye_single_stream"
    EQUIRECTANGULAR_360 = "equirectangular_360"
    AUDIO_ONLY = "audio_only"
    CORRUPT = "corrupt"


class AspectPreset(str, Enum):
    LANDSCAPE_16_9 = "16:9"
    VERTICAL_9_16 = "9:16"
    SQUARE_1_1 = "1:1"


class SourceAsset(BaseModel):
    """Canonical record for a single ingested raw media file (or paired .insv + .lrv)."""

    asset_id: str = Field(..., description="Deterministic content hash ID, e.g. a_91c04f")
    source_uri: str
    local_path: str
    proxy_source_uri: Optional[str] = None
    proxy_local_path: Optional[str] = None
    filename: str
    file_size_bytes: int
    projection_type: ProjectionType
    width: int = 0
    height: int = 0
    fps: float = 0.0
    duration_sec: float = 0.0
    video_streams: int = 0
    audio_streams: int = 0
    creation_time: Optional[str] = None
    gps_lat: Optional[float] = None
    gps_lon: Optional[float] = None
    has_imu_telemetry: bool = False
    device_make: Optional[str] = None
    device_model: Optional[str] = None
    error: Optional[str] = None
    telemetry: Optional["TelemetryContext"] = None


class IngestManifest(BaseModel):
    schema_version: str = "1.0"
    project: str
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    assets: list[SourceAsset] = Field(default_factory=list)


class ReframeKeyframe(BaseModel):
    """Virtual camera orientation at timestamp t (seconds)."""

    t: float
    yaw: float = Field(..., ge=-180.0, le=180.0)
    pitch: float = Field(0.0, ge=-90.0, le=90.0)
    roll: float = Field(0.0, ge=-180.0, le=180.0)


class ReframeRecipe(BaseModel):
    """Parametric recipe to project a 360/wide source into a flat rectilinear stream."""

    mode: Literal["passthrough_flat", "locked_angle", "keyframed_pan"]
    ih_fov: float = 196.0
    iv_fov: float = 196.0
    h_fov: float = 82.0
    v_fov: Optional[float] = None
    horizon_lock: bool = True
    keyframes: list[ReframeKeyframe] = Field(default_factory=list)


class CandidateViewScore(BaseModel):
    """Per-direction quality & interest score computed during the 360 compass sweep."""

    direction_name: str
    yaw: float
    pitch: float
    time_sec: float
    unobstructed_score: float = Field(..., ge=0.0, le=1.0)
    sharpness_score: float = Field(..., ge=0.0, le=1.0)
    color_entropy_score: float = Field(..., ge=0.0, le=1.0)
    seam_cleanliness: float = Field(..., ge=0.0, le=1.0)
    motion_salience: float = Field(0.5, ge=0.0, le=1.0)
    composite_score: float = Field(..., ge=0.0, le=1.0)
    selected: bool = False
    drop_reason: Optional[str] = None


class FlatStream(BaseModel):
    """A clean, rectilinear flat video stream ready for all downstream generic stages."""

    stream_id: str
    parent_asset_id: str
    sync_group_id: str = Field(
        ...,
        description="Sibling flat streams extracted from the same source share sync_group_id for multi-cam cutting.",
    )
    time_window: tuple[float, float]
    view_role: str = Field(..., description="e.g. passthrough_flat, primary_pov, rider_reaction, scenic_left")
    aspect: AspectPreset = AspectPreset.LANDSCAPE_16_9
    width: int
    height: int
    fps: float
    flat_video_path: str
    audio_wav_path: Optional[str] = None
    reframe_recipe: ReframeRecipe
    quality_scores: dict[str, float] = Field(default_factory=dict)


class FlatManifest(BaseModel):
    """Canonical output of Phase 1 (vidx-ingest-reframe). Every downstream phase consumes this."""

    schema_version: str = "1.0"
    project: str
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    parent_assets: list[SourceAsset] = Field(default_factory=list)
    flat_streams: list[FlatStream] = Field(default_factory=list)
    compass_audit_sheets: dict[str, str] = Field(default_factory=dict)


class ReframeFeedbackEntry(BaseModel):
    """Human feedback captured during Phase 1 evaluation to calibrate future runs & SFT datasets."""

    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    project: str
    asset_id: str
    action: Literal["adjust_fov", "adjust_pitch", "add_angle", "drop_angle", "save_mount_profile"]
    direction_name: Optional[str] = None
    yaw: Optional[float] = None
    pitch_delta: Optional[float] = None
    h_fov: Optional[float] = None
    mount_name: Optional[str] = None
    note: str = ""


# --- Phase 2: Shot Triage & Contact Sheets ---


class ShotVQA(BaseModel):
    sharpness: float = Field(..., ge=0.0, le=1.0)
    exposure: float = Field(..., ge=0.0, le=1.0)
    black_ratio: float = Field(..., ge=0.0, le=1.0)
    motion_score: float = Field(..., ge=0.0, le=1.0)
    overall_vqa: float = Field(..., ge=0.0, le=1.0)
    raw_laplacian: float = Field(0.0, ge=0.0)
    raw_tenengrad: float = Field(0.0, ge=0.0)
    density_ratio: float = Field(1.0, ge=0.0)
    clarity_score: float = Field(0.5, ge=0.0, le=1.0)
    clarity_tier: Literal["PASS_CRISP", "SOFT_CAS_BOOST", "PROXY_LOW_RES", "REJECT_BLUR"] = "PASS_CRISP"


class ShotRecord(BaseModel):
    """Atomic, immutable Shot ID referencing a clean time slice inside a FlatStream."""

    shot_id: str
    stream_id: str
    parent_asset_id: str
    sync_group_id: str
    view_role: str
    aspect: AspectPreset
    start_sec: float
    end_sec: float
    duration_sec: float
    keyframe_path: str
    vqa: ShotVQA
    status: Literal["kept", "quarantined"] = "kept"
    quarantine_reason: Optional[str] = None


class TriageManifest(BaseModel):
    schema_version: str = "1.0"
    project: str
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    shots: list[ShotRecord] = Field(default_factory=list)
    kept_contact_sheets: list[str] = Field(default_factory=list)
    quarantine_contact_sheet: Optional[str] = None


class TriageFeedbackEntry(BaseModel):
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    project: str
    shot_id: str
    action: Literal["rescue", "drop"]
    reason: str = ""


# --- Phase 3: Multimodal Media Intelligence ---


class ConversationPhrase(BaseModel):
    start_sec: float
    end_sec: float
    text: str
    confidence: float = 0.9


class AudioProfile(BaseModel):
    regime: Literal["SPEECH_PRIMARY", "SPEECH_MIXED", "SILENT_AMBIENT", "SPEECH_UNCLEAR"]
    rms_db: float
    peak_db: float
    speech_ratio: float = Field(0.0, ge=0.0, le=1.0)
    transcript: str = ""
    phrases: list[ConversationPhrase] = Field(default_factory=list)
    ambient_tags: list[str] = Field(default_factory=list)


class LocationEvidence(BaseModel):
    name: Optional[str] = None
    confidence: float = Field(0.0, ge=0.0, le=1.0)
    evidence_type: Literal["none", "gps", "ocr", "transcript", "time_proximity"] = "none"


class TelemetryContext(BaseModel):
    local_timestamp_iso: Optional[str] = None
    solar_phase: Literal[
        "pre_dawn",
        "sunrise_golden_hour",
        "morning",
        "harsh_midday",
        "late_afternoon",
        "sunset_golden_hour",
        "twilight_blue_hour",
        "night",
    ] = "morning"
    gps_lat: Optional[float] = None
    gps_lon: Optional[float] = None
    altitude_m: Optional[float] = None
    speed_kmh_mean: Optional[float] = None
    place_label: Optional[str] = None
    motion_state: Literal[
        "stationary_camp",
        "walking_handheld",
        "offroad_climb",
        "highway_cruise",
        "cornering_action",
    ] = "stationary_camp"
    imu_jerk_score: float = 0.0
    has_camera_highlight_mark: bool = False
    trailer_records_present: list[str] = Field(default_factory=list)


class AngleObservation(BaseModel):
    direction_name: str
    yaw: float
    pitch: float = 0.0
    actual_semantic_role: Literal[
        "road_ahead",
        "rider_selfie",
        "companion_or_group",
        "campfire_or_activity",
        "landscape_vista",
        "wildlife_or_landmark",
        "bike_or_gear",
        "occluded_torso_or_mount",
        "pitch_dark_empty",
    ] = "landscape_vista"
    visual_description: str = ""
    subjects_visible: list[str] = Field(default_factory=list)
    face_count: int = 0
    face_luma: float = 0.0
    active_speaker_visible: bool = False
    composition_quality: float = Field(0.5, ge=0.0, le=1.0)
    has_deictic_target: bool = False
    recommended_h_fov: float = 82.0


class SpatialWindowRecord(BaseModel):
    parent_asset_id: str
    sync_group_id: str
    t_start: float
    t_end: float
    angles: list[AngleObservation] = Field(default_factory=list)
    recommended_primary_yaw: float = 0.0
    recommended_cutaway_yaws: list[float] = Field(default_factory=list)
    deictic_cue: Optional[str] = None


class SpatialSceneAtlas(BaseModel):
    schema_version: str = "1.0"
    project: str
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    windows: list[SpatialWindowRecord] = Field(default_factory=list)


class PosingStillMoment(BaseModel):
    t_start: float
    t_end: float
    peak_still_t: float
    pose_type: Literal["group_portrait", "selfie_pose", "scenic_gaze", "food_toast", "candid_laugh"] = "group_portrait"
    subjects_facing_camera: int = 1
    sharpness_score: float = 0.8
    extracted_still_path: Optional[str] = None


class ConversationNugget(BaseModel):
    nugget_id: str
    t_in: float
    t_out: float
    speaker_id: str = "spk_rider1"
    raw_transcript: str
    cleaned_caption_text: str
    nugget_type: Literal[
        "punchline_banter",
        "awe_reaction",
        "local_hospitality",
        "story_exposition",
        "camera_meta_junk",
        "unclear_ramble",
    ] = "story_exposition"
    clarity_score: float = 0.85
    usable_as_dialogue: bool = True
    recommended_cutaway_strategy: Literal["on_camera_speaker", "l_cut_broll", "drop_or_vo"] = "on_camera_speaker"


class EditorialSignals(BaseModel):
    importance_tier: Literal[
        "HERO_MOMENT",
        "STORY_CONNECTIVE",
        "CASUAL_BANTER",
        "FILLER_REDUNDANT",
        "CAMERA_META_JUNK",
    ] = "STORY_CONNECTIVE"
    vibe_tags: list[str] = Field(default_factory=list)
    emotional_arousal: float = Field(0.5, ge=0.0, le=1.0)
    visual_color_stats: dict[str, float] = Field(default_factory=dict)


class EnrichedShot(BaseModel):
    shot_id: str
    stream_id: str
    parent_asset_id: str
    sync_group_id: str
    view_role: str
    aspect: AspectPreset
    start_sec: float
    end_sec: float
    duration_sec: float
    keyframe_path: str
    vqa_overall: float
    motion_score: float
    audio: AudioProfile
    location: LocationEvidence = Field(default_factory=LocationEvidence)
    visual_summary: str = ""
    narrative_role: Literal[
        "hook_candidate", "a_roll", "b_roll_scenic", "b_roll_action", "reaction", "transition_bridge"
    ] = "b_roll_scenic"
    interest_score: float = Field(0.5, ge=0.0, le=1.0)
    scene_cluster_id: str = "scene_01"
    telemetry: TelemetryContext = Field(default_factory=TelemetryContext)
    editorial: EditorialSignals = Field(default_factory=EditorialSignals)
    posing_stills: list[PosingStillMoment] = Field(default_factory=list)
    conversation_nuggets: list[ConversationNugget] = Field(default_factory=list)


class MediaIndex(BaseModel):
    schema_version: str = "1.1"
    project: str
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    shots: list[EnrichedShot] = Field(default_factory=list)
    scene_clusters: dict[str, list[str]] = Field(default_factory=dict)
    spatial_atlas_path: Optional[str] = None


# --- Phase 4: Story Discovery & Generic Edit Plan (Timeline IR) ---


class StoryCard(BaseModel):
    story_id: str
    title: str
    format_preset: Literal["insta_reel_9x16", "youtube_vlog_16x9"]
    creative_identity: str
    premise: str
    opening_hook: str
    target_duration_sec: float
    weighted_score: float = Field(..., ge=0.0, le=1.0)
    selected_shot_ids: list[str] = Field(default_factory=list)
    missing_gaps: list[str] = Field(default_factory=list)


class StoryDeck(BaseModel):
    schema_version: str = "1.0"
    project: str
    user_storyline: str
    cards: list[StoryCard] = Field(default_factory=list)


class CaptionCue(BaseModel):
    cue_id: str
    start_sec: float
    end_sec: float
    text: str
    highlight_word: Optional[str] = None
    speaker: Literal["title", "storyteller", "conversation"] = "storyteller"
    style: Literal["hook_title", "subtitle_pill", "chapter_stamp", "kinetic_karaoke"] = "kinetic_karaoke"


class TimelineClip(BaseModel):
    segment_id: str
    shot_id: str
    stream_id: str
    sync_group_id: str
    view_role: str
    source_path: str
    in_sec: float
    out_sec: float
    speed: float = 1.0
    has_original_speech: bool = False
    voiceover_text: Optional[str] = None
    whats_happening: str = ""
    audio_mode: Literal["dialogue", "cinematic_ambient", "muted"] = "cinematic_ambient"
    transition_out: Literal[
        "cut",
        "xfade_fade",
        "xfade_smoothleft",
        "xfade_smoothright",
        "xfade_wipeleft",
        "xfade_circleopen",
        "breath_silence_cut",
    ] = "cut"
    transition_dur_sec: float = 0.0
    caption_beat: Optional[str] = None
    visual_effect: Optional[str] = None
    vfx_params: dict[str, Any] = Field(default_factory=dict)
    audio_pre_lap_sec: float = 0.0
    audio_tail_overlap_sec: float = 0.0
    color_grade_preset: Optional[str] = None
    scene_emotion: Optional[str] = None
    music_cue: Optional[str] = None
    vo_span_clips: int = 1
    expected_visual_subjects: list[str] = Field(default_factory=list)
    # v0.9.1: on-location music is the featured audio of this clip (score crossfades out and back in around it).
    native_music: bool = False
    native_music_fade_sec: float = 1.2
    # v0.9.1: synthesized adventure-thriller bed (heartbeat pulse + low tension swell) layered under the clip's ambience.
    thrill_sfx: Optional[Literal["heartbeat_swell"]] = None
    # v0.9.1: exact quarter-turn correction for footage whose pixels are rotated (never needed for metadata rotation).
    rotate_deg: Literal[0, 90, 180, 270] = 0


class EditPlan(BaseModel):
    schema_version: str = "1.1"
    project: str
    plan_id: str
    story_id: str
    title: str
    format_preset: Literal["insta_reel_9x16", "youtube_vlog_16x9"]
    width: int
    height: int
    fps: float = 30.0
    target_lufs: float = -14.0
    music_track_path: Optional[str] = None
    music_mood: str = "highway_ride_pulse"
    music_bpm: float = 108.0
    enable_auto_vo_when_silent: bool = True
    clips: list[TimelineClip] = Field(default_factory=list)
    captions: list[CaptionCue] = Field(default_factory=list)
    retention_notes: list[str] = Field(default_factory=list)


# --- Phase 5, 6, 7: Audio, Render & Verification ---


class AudioReport(BaseModel):
    plan_id: str
    master_audio_path: str
    integrated_lufs: float
    true_peak_dbtp: float
    duration_sec: float
    dialogue_segments: int
    auto_vo_segments: int = 0
    tts_engine: str = "none"
    music_ducked: bool = False
    cinematic_segments: int
    native_music_segments: int = 0
    thrill_segments: int = 0


class RenderOutput(BaseModel):
    plan_id: str
    format_preset: str
    video_path: str
    otio_path: str
    filter_graph_path: str
    render_command_path: str
    duration_sec: float
    width: int
    height: int
    wall_sec: float


class VerificationReport(BaseModel):
    plan_id: str
    video_path: str
    cut_verify_sheet_path: str
    timeline_ascii_path: str
    expected_duration_sec: float
    actual_duration_sec: float
    duration_delta_sec: float
    black_frame_events: int
    silence_events: int
    integrated_lufs: float
    true_peak_dbtp: float
    passed: bool
    defects: list[str] = Field(default_factory=list)
