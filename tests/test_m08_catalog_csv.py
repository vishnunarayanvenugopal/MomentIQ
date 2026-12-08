"""Tests for CSV storyline review export & human feedback import loop."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from vidx.m08_catalog.csv_feedback import (
    export_shot_timeline_catalog_csv,
    export_storyline_review_csv,
    import_storyline_feedback_csv,
)


def test_csv_export_and_human_feedback_roundtrip(tmp_path: Path) -> None:
    master = tmp_path / "master_index.json"
    master.write_text(
        json.dumps(
            {
                "project": "trip",
                "videos": [
                    {
                        "metadata": {"video_id": "vid_001"},
                        "timeline": {
                            "events": [
                                {
                                    "shot_id": "s_0001",
                                    "view_role": "front_pov",
                                    "start_sec": 0.0,
                                    "end_sec": 10.0,
                                    "whats_happening": "Highway sunrise",
                                    "interest_score": 0.92,
                                },
                                {
                                    "shot_id": "s_0002",
                                    "view_role": "rear_selfie",
                                    "start_sec": 10.0,
                                    "end_sec": 20.0,
                                    "whats_happening": "Rider smiling",
                                    "interest_score": 0.85,
                                },
                            ]
                        },
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    csv_out = export_storyline_review_csv(master, tmp_path / "storyline_review.csv")
    assert csv_out.exists()

    # Simulate user editing CSV: drop s_0002 and trim s_0001 to 2.0-8.0s with rating 5
    rows = list(csv.DictReader(csv_out.open("r", encoding="utf-8")))
    assert len(rows) == 2
    rows[0]["user_rating_1_5"] = "5"
    rows[0]["adjusted_in_sec"] = "2.0"
    rows[0]["adjusted_out_sec"] = "8.0"
    rows[0]["user_feedback_note"] = "Great hook!"
    rows[1]["keep_or_drop"] = "drop"
    rows[1]["user_feedback_note"] = "Too windy"

    with csv_out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    sft_jsonl = tmp_path / "sft.jsonl"
    res = import_storyline_feedback_csv(csv_out, sft_jsonl)
    assert res["approved_count"] == 1
    assert res["dropped_count"] == 1
    assert res["approved"][0]["in_sec"] == 2.0
    assert res["approved"][0]["out_sec"] == 8.0
    assert len(sft_jsonl.read_text(encoding="utf-8").splitlines()) == 2

    shot_csv = export_shot_timeline_catalog_csv(master, tmp_path / "shot_timeline_catalog.csv")
    shot_rows = list(csv.DictReader(shot_csv.open("r", encoding="utf-8")))
    assert len(shot_rows) == 2
    assert shot_rows[0]["shot_start_sec"] == "0.0"
    assert shot_rows[0]["shot_end_sec"] == "10.0"
    assert shot_rows[0]["recommended_in_sec"] == "0.0"
    assert shot_rows[0]["recommended_out_sec"] == "10.0"
