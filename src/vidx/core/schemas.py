"""Core Pydantic contracts shared across all VidX phases.

All modules communicate exclusively via versioned JSON files adhering to these schemas.
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Literal, Optional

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


class MediaIndex(BaseModel):
    schema_version: str = "1.0"
    project: str
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    shots: list[EnrichedShot] = Field(default_factory=list)
    scene_clusters: dict[str, list[str]] = Field(default_factory=dict)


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
