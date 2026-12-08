"""CSV / Google Sheet Storyline Review & Human Feedback Fine-Tuning Loop."""

from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path


CSV_COLUMNS = [
    "story_id",
    "order",
    "video_id",
    "shot_id",
    "view_role",
    "start_sec",
    "end_sec",
    "whats_happening",
    "interest_score",
    "keep_or_drop",
    "user_rating_1_5",
    "adjusted_in_sec",
    "adjusted_out_sec",
    "user_feedback_note",
]


def export_storyline_review_csv(master_index_path: Path, output_csv: Path, max_rows: int = 24) -> Path:
    """Export top candidate moments across ALL cataloged videos into an editable storyline_review.csv."""
    master = json.loads(master_index_path.read_text(encoding="utf-8"))
    candidates: list[dict] = []

    for vid in master.get("videos", []):
        vid_id = vid["metadata"]["video_id"]
        for ev in vid["timeline"].get("events", []):
            candidates.append(
                {
                    "video_id": vid_id,
                    "shot_id": ev["shot_id"],
                    "view_role": ev["view_role"],
                    "start_sec": ev["start_sec"],
                    "end_sec": ev["end_sec"],
                    "whats_happening": ev["whats_happening"],
                    "interest_score": ev["interest_score"],
                }
            )

    # Sort by interest_score descending then video_id/start_sec
    candidates.sort(key=lambda x: (-float(x["interest_score"]), x["video_id"], float(x["start_sec"])))
    selected = candidates[:max_rows]

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for idx, c in enumerate(selected, start=1):
            writer.writerow(
                {
                    "story_id": "story_trip_draft_v1",
                    "order": idx,
                    "video_id": c["video_id"],
                    "shot_id": c["shot_id"],
                    "view_role": c["view_role"],
                    "start_sec": c["start_sec"],
                    "end_sec": c["end_sec"],
                    "whats_happening": c["whats_happening"],
                    "interest_score": c["interest_score"],
                    "keep_or_drop": "keep",
                    "user_rating_1_5": "",
                    "adjusted_in_sec": "",
                    "adjusted_out_sec": "",
                    "user_feedback_note": "",
                }
            )
    return output_csv


def export_video_understanding_csv(master_index_path: Path, output_csv: Path) -> Path:
    """Export a 1-row-per-video rich editorial understanding CSV for human review and feedback."""
    master = json.loads(master_index_path.read_text(encoding="utf-8"))
    catalog_root = master_index_path.parent
    cols = [
        "episode_label",
        "video_id",
        "recorded_timestamp",
        "drive_source_filename",
        "duration_sec",
        "ocr_detected_texts",
        "venue_or_location_guess",
        "environment_setting",
        "lighting_and_mood",
        "camera_mount_style",
        "people_and_cast",
        "whats_happening_narrative",
        "best_hero_shots",
        "defect_or_occluded_shots",
        "story_hook_idea",
        "views_extracted",
        "total_shots",
        "audio_regime",
        "local_confidence",
        "judge_score_0_5",
        "judge_notes",
        "contact_sheet_path",
        "user_rating_1_5",
        "user_feedback_note",
    ]

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        for vid in master.get("videos", []):
            meta = vid["metadata"]
            tl = vid["timeline"]
            vid_id = meta["video_id"]
            events = tl.get("events", [])
            views = sorted({e["view_role"] for e in events})

            # Load deep_context.json if available
            dc = vid.get("deep_context") or {}
            dc_file = catalog_root / vid_id / "deep_context.json"
            if not dc and dc_file.exists():
                dc = json.loads(dc_file.read_text(encoding="utf-8"))

            tr_path = catalog_root / vid_id / "transcript.json"
            audio_regime = "SILENT_AMBIENT"
            if tr_path.exists():
                tr = json.loads(tr_path.read_text(encoding="utf-8"))
                segs = tr.get("segments", [])
                if segs:
                    audio_regime = segs[0].get("audio_regime", "SILENT_AMBIENT")

            sheet_p = catalog_root / vid_id / "contact_sheet.jpg"
            fallback_summary = " | ".join(sorted({e["whats_happening"] for e in events if e.get("whats_happening")}))

            writer.writerow(
                {
                    "episode_label": dc.get("episode_label", ""),
                    "video_id": vid_id,
                    "recorded_timestamp": dc.get("recorded_timestamp", ""),
                    "drive_source_filename": meta.get("drive_source_filename", ""),
                    "duration_sec": meta.get("duration_sec", 0.0),
                    "ocr_detected_texts": ", ".join(dc.get("ocr_detected_texts") or []),
                    "venue_or_location_guess": dc.get("venue_or_location_guess") or "",
                    "environment_setting": dc.get("environment_setting", ""),
                    "lighting_and_mood": dc.get("lighting_and_mood", ""),
                    "camera_mount_style": dc.get("camera_mount_style", ""),
                    "people_and_cast": dc.get("people_and_cast", ""),
                    "whats_happening_narrative": dc.get("whats_happening_narrative") or fallback_summary,
                    "best_hero_shots": ", ".join(dc.get("best_hero_shots") or []),
                    "defect_or_occluded_shots": ", ".join(dc.get("defect_or_occluded_shots") or []),
                    "story_hook_idea": dc.get("story_hook_idea", ""),
                    "views_extracted": ", ".join(views),
                    "total_shots": len(events),
                    "audio_regime": audio_regime,
                    "local_confidence": dc.get("local_confidence", ""),
                    "judge_score_0_5": dc.get("judge_score_0_5") if dc.get("judge_score_0_5") is not None else "",
                    "judge_notes": dc.get("judge_notes", ""),
                    "contact_sheet_path": str(sheet_p.resolve()) if sheet_p.exists() else "",
                    "user_rating_1_5": "",
                    "user_feedback_note": "",
                }
            )
    return output_csv


def export_shot_timeline_catalog_csv(master_index_path: Path, output_csv: Path) -> Path:
    """Export the granular, timestamped Shot-by-Shot Timeline CSV used directly by Story Planner & Human Review.

    Every row specifies exact [shot_start_sec, shot_end_sec] AND [recommended_in_sec, recommended_out_sec]
    so the Story Planner knows precisely WHICH video, WHICH angle, and WHICH timestamps to cut!
    """
    master = json.loads(master_index_path.read_text(encoding="utf-8"))
    catalog_root = master_index_path.parent
    cols = [
        "episode_label",
        "video_id",
        "recorded_timestamp",
        "drive_source_filename",
        "shot_id",
        "view_role",
        "shot_start_sec",
        "shot_end_sec",
        "recommended_in_sec",
        "recommended_out_sec",
        "cut_duration_sec",
        "usable",
        "editorial_role",
        "story_score",
        "whats_happening",
        "defect_reason",
        "venue_or_location_guess",
        "environment_setting",
        "lighting_and_mood",
        "camera_mount_style",
        "ocr_detected_texts",
        "audio_regime",
        "contact_sheet_path",
        "user_keep_or_drop",
        "user_adjusted_in_sec",
        "user_adjusted_out_sec",
        "user_rating_1_5",
        "user_feedback_note",
    ]

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()

        for vid in master.get("videos", []):
            meta = vid["metadata"]
            vid_id = meta["video_id"]
            dc = vid.get("deep_context") or {}
            dc_file = catalog_root / vid_id / "deep_context.json"
            if not dc and dc_file.exists():
                dc = json.loads(dc_file.read_text(encoding="utf-8"))

            tr_path = catalog_root / vid_id / "transcript.json"
            audio_regime = "SILENT_AMBIENT"
            if tr_path.exists():
                tr = json.loads(tr_path.read_text(encoding="utf-8"))
                segs = tr.get("segments", [])
                if segs:
                    audio_regime = segs[0].get("audio_regime", "SILENT_AMBIENT")

            sheet_p = catalog_root / vid_id / "contact_sheet.jpg"
            sheet_str = str(sheet_p.resolve()) if sheet_p.exists() else ""

            shot_rows = dc.get("shot_timelines") or vid.get("timeline", {}).get("events", [])
            for s in shot_rows:
                s_start = float(s.get("start_sec", 0.0))
                s_end = float(s.get("end_sec", 0.0))
                r_in = float(s.get("recommended_in_sec", s_start))
                r_out = float(s.get("recommended_out_sec", s_end))
                usable = bool(s.get("usable", True))

                writer.writerow(
                    {
                        "episode_label": dc.get("episode_label", ""),
                        "video_id": vid_id,
                        "recorded_timestamp": dc.get("recorded_timestamp", ""),
                        "drive_source_filename": meta.get("drive_source_filename", ""),
                        "shot_id": s.get("shot_id", ""),
                        "view_role": s.get("view_role", ""),
                        "shot_start_sec": round(s_start, 2),
                        "shot_end_sec": round(s_end, 2),
                        "recommended_in_sec": round(r_in, 2),
                        "recommended_out_sec": round(r_out, 2),
                        "cut_duration_sec": round(max(0.0, r_out - r_in), 2),
                        "usable": usable,
                        "editorial_role": s.get("editorial_role") or s.get("narrative_role", "b_roll"),
                        "story_score": s.get("story_score", s.get("interest_score", 0.7)),
                        "whats_happening": s.get("whats_happening", ""),
                        "defect_reason": s.get("defect_reason", ""),
                        "venue_or_location_guess": dc.get("venue_or_location_guess") or "",
                        "environment_setting": dc.get("environment_setting", ""),
                        "lighting_and_mood": dc.get("lighting_and_mood", ""),
                        "camera_mount_style": dc.get("camera_mount_style", ""),
                        "ocr_detected_texts": ", ".join(dc.get("ocr_detected_texts") or []),
                        "audio_regime": audio_regime,
                        "contact_sheet_path": sheet_str,
                        "user_keep_or_drop": "keep" if usable else "drop",
                        "user_adjusted_in_sec": "",
                        "user_adjusted_out_sec": "",
                        "user_rating_1_5": "",
                        "user_feedback_note": "",
                    }
                )
    return output_csv


def import_storyline_feedback_csv(csv_path: Path, sft_output_jsonl: Path) -> dict:
    """Parse human-edited storyline_review.csv, return approved sequence & append SFT feedback pairs."""
    approved: list[dict] = []
    dropped: list[dict] = []

    with csv_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            decision = (row.get("keep_or_drop") or "keep").strip().lower()
            entry = {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "story_id": row.get("story_id", ""),
                "video_id": row.get("video_id", ""),
                "shot_id": row.get("shot_id", ""),
                "view_role": row.get("view_role", ""),
                "in_sec": float(row["adjusted_in_sec"]) if row.get("adjusted_in_sec") else float(row["start_sec"]),
                "out_sec": float(row["adjusted_out_sec"]) if row.get("adjusted_out_sec") else float(row["end_sec"]),
                "decision": decision,
                "user_rating": int(row["user_rating_1_5"]) if row.get("user_rating_1_5") else None,
                "note": (row.get("user_feedback_note") or "").strip(),
            }
            if decision == "drop":
                dropped.append(entry)
            else:
                approved.append(entry)

    sft_output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with sft_output_jsonl.open("a", encoding="utf-8") as out:
        for item in approved + dropped:
            out.write(json.dumps(item) + "\n")

    return {"approved_count": len(approved), "dropped_count": len(dropped), "approved": approved}
