"""Phase 3C — Story Essence Extractor, Cross-Clip Gap/Conflict Anomaly Detector & CreatorStoryBible Fusion.

Solves the 3 higher-order narrative intelligence gaps identified during the v0.8 audit:
1. Cross-Clip Temporal Gap & Dusk-Stranded Crisis Detection:
   - Connects multi-hour search gaps + uphill trail reversals + twilight (`17:00 - 18:30`) stalls before tent setup.
2. High-Arousal Midnight / Conflict / Drama Detection:
   - Flags emotional distress, high dialogue density past midnight, and physical camera-grab anomalies (e.g. `#209` `00:15 AM`).
3. First-Class `CreatorStoryBible` Fusion:
   - Fuses post-trip creator lived memories, inner emotional shifts, and unrecorded off-camera moments
     (mapped cleanly to `memory_cinema` visual cutaways) directly with 4-cardinal 360° visual + bilingual ASR evidence.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field


class UnrecordedMemoryBeat(BaseModel):
    """An unforgettable lived moment when the physical camera wasn't rolling (rendered via Flow / Nano Banana 2.5D)."""

    memory_id: str
    chapter_id: str
    placement_hint: str
    tone: Literal["dark_comedy", "eerie_suspense", "wildlife_thrill", "serene_wonder", "emotional_warmth"]
    visual_brief: str
    narrator_essence: str
    duration_sec: float = 4.0
    plate_image_path: Optional[str] = None
    rendered_clip_path: Optional[str] = None


class ChapterEssenceArc(BaseModel):
    chapter_id: str
    title: str
    location_span: str
    emotional_progression: str
    lived_truths: list[str] = Field(default_factory=list)
    anchor_clip_keys: list[str] = Field(default_factory=list)
    chapter_cliffhanger: str = ""


class CreatorStoryBible(BaseModel):
    """Canonical post-trip Creator Memory & Essence Dossier fused with raw 360° media intelligence."""

    schema_version: str = "1.0"
    project: str
    title: str
    unifying_theme: str
    youtube_safe_community_mode: bool = True
    chapters: list[ChapterEssenceArc] = Field(default_factory=list)
    unrecorded_memories: list[UnrecordedMemoryBeat] = Field(default_factory=list)
    detected_episode_anomalies: list[dict[str, Any]] = Field(default_factory=list)


_CONFLICT_OR_DRAMA_KEYWORDS = {
    "die",
    "dead",
    "rip",
    "suicide",
    "jump",
    "care",
    "record it",
    "tiger",
    "elephant",
    "afraid",
    "scared",
    "police",
    "stuck",
}


def _hhmmss_to_minutes(hhmmss: str) -> Optional[float]:
    s = re.sub(r"[^0-9]", "", str(hhmmss))
    if len(s) < 4:
        return None
    hh = int(s[:2])
    mm = int(s[2:4])
    ss = int(s[4:6]) if len(s) >= 6 else 0
    return hh * 60.0 + mm + ss / 60.0


def detect_episode_anomalies_from_dossier(dossier: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """Scan chronological clip metadata & dialogue nuggets to surface dramatic gaps, dusk crises & midnight climaxes."""
    ordered = sorted(dossier.items(), key=lambda kv: (str(kv[1].get("date", "")), str(kv[1].get("time", "")), kv[0]))
    anomalies: list[dict[str, Any]] = []

    prev_date: Optional[str] = None
    prev_min: Optional[float] = None
    prev_key: Optional[str] = None

    for key, rec in ordered:
        dt = str(rec.get("date", ""))
        tm = str(rec.get("time", ""))
        cur_min = _hhmmss_to_minutes(tm)
        dur = float(rec.get("duration_sec", 0.0) or 0.0)
        nugs = rec.get("nuggets") or []

        # 1. Multi-hour search / twilight stall gap on the same day ending in dusk (16:45 .. 19:15)
        if prev_date == dt and prev_min is not None and cur_min is not None:
            gap_min = cur_min - prev_min
            if gap_min >= 45.0 and 16 * 60 + 30 <= cur_min <= 19 * 60 + 30:
                anomalies.append(
                    {
                        "type": "TWILIGHT_SEARCH_OR_STRANDED_GAP",
                        "from_clip": prev_key,
                        "to_clip": key,
                        "date": dt,
                        "gap_minutes": round(gap_min, 1),
                        "dusk_arrival_time": tm,
                        "editorial_note": "Large pre-dusk recording gap followed by twilight activity — likely route/shelter struggle.",
                    }
                )

        # 2. High-arousal conflict / midnight crisis detector
        joined_txt = " ".join(str(n.get("english_text") or n.get("original_text") or "") for n in nugs).lower()
        matched_kws = sorted({kw for kw in _CONFLICT_OR_DRAMA_KEYWORDS if kw in joined_txt})
        is_post_midnight = cur_min is not None and cur_min <= 4 * 60 + 15
        if (is_post_midnight and len(nugs) >= 15) or len(matched_kws) >= 2:
            anomalies.append(
                {
                    "type": "HIGH_AROUSAL_DRAMA_OR_MIDNIGHT_CLIMAX",
                    "clip_key": key,
                    "date": dt,
                    "time": tm,
                    "duration_sec": round(dur, 1),
                    "nugget_count": len(nugs),
                    "matched_signals": matched_kws,
                    "editorial_note": "High-intensity dramatic dialogue / post-midnight confrontation — prime cold-open & climax anchor.",
                }
            )

        if cur_min is not None:
            prev_date = dt
            prev_min = cur_min + dur / 60.0
            prev_key = key

    return anomalies


def save_creator_story_bible(bible: CreatorStoryBible, out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(bible.model_dump(), indent=2), encoding="utf-8")
    return out_path
