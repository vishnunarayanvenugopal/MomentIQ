"""Module 09: Higher-Model Judge Scorecard & Teacher-to-Student Few-Shot Distillation.

Applies 6-rubric (0-5) Frontier Judge evaluations to local VLM outputs:
1. Environment & Venue Fidelity
2. Action & Motion Accuracy
3. Defect & Occlusion Detection
4. Evidence-Grounded Location
5. Editorial Role & Hero Shot Selection
6. Episode Grouping Consistency

Whenever a video's average Judge score < 4.0:
- Auto-patches `deep_context.json` and `master_index.json` with the Teacher's gold fields.
- Appends a reusable `teacher_rule` to `datasets/teacher_few_shots.jsonl` so future local
  `mlx-vlm` runs immediately improve via dynamic few-shot injection (and accumulate LoRA SFT data).
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from pydantic import BaseModel, Field

from vidx.m03_intel.deep_local_context import TEACHER_FEW_SHOTS_PATH
from vidx.m08_catalog.csv_feedback import export_video_understanding_csv


class RubricScores(BaseModel):
    environment_fidelity: float = Field(..., ge=0.0, le=5.0)
    action_accuracy: float = Field(..., ge=0.0, le=5.0)
    defect_detection: float = Field(..., ge=0.0, le=5.0)
    location_grounding: float = Field(..., ge=0.0, le=5.0)
    editorial_utility: float = Field(..., ge=0.0, le=5.0)
    episode_consistency: float = Field(..., ge=0.0, le=5.0)

    @property
    def average(self) -> float:
        vals = [
            self.environment_fidelity,
            self.action_accuracy,
            self.defect_detection,
            self.location_grounding,
            self.editorial_utility,
            self.episode_consistency,
        ]
        return round(sum(vals) / len(vals), 2)


class JudgeAuditRecord(BaseModel):
    video_id: str
    rubrics: RubricScores
    judge_notes: str
    patched_fields: dict[str, Any] = Field(default_factory=dict)
    teacher_rule: Optional[str] = None


def apply_judge_audits(
    project_dir: Path,
    audits: list[JudgeAuditRecord],
    few_shots_path: Path = TEACHER_FEW_SHOTS_PATH,
) -> Path:
    """Apply Frontier Judge scores, patch <4.0 entries, record teacher rules, and write judge_scorecard.md."""
    catalog_root = project_dir / "catalog"
    master_path = catalog_root / "master_index.json"
    master = json.loads(master_path.read_text(encoding="utf-8")) if master_path.exists() else {"videos": []}

    few_shots_path.parent.mkdir(parents=True, exist_ok=True)
    patched_count = 0

    for audit in audits:
        avg = audit.rubrics.average
        dc_path = catalog_root / audit.video_id / "deep_context.json"
        if dc_path.exists():
            dc = json.loads(dc_path.read_text(encoding="utf-8"))
            dc["judge_score_0_5"] = avg
            dc["judge_notes"] = audit.judge_notes
            if avg < 4.0 and audit.patched_fields:
                dc.update(audit.patched_fields)
                patched_count += 1
            dc_path.write_text(json.dumps(dc, indent=2), encoding="utf-8")

            for v in master.get("videos", []):
                if v["metadata"]["video_id"] == audit.video_id:
                    v["deep_context"] = dc

        if audit.teacher_rule:
            with few_shots_path.open("a", encoding="utf-8") as f:
                f.write(
                    json.dumps(
                        {
                            "timestamp": datetime.now(timezone.utc).isoformat(),
                            "video_id": audit.video_id,
                            "judge_score": avg,
                            "teacher_rule": audit.teacher_rule,
                            "patched_fields": audit.patched_fields,
                        }
                    )
                    + "\n"
                )

    if master_path.exists():
        master_path.write_text(json.dumps(master, indent=2), encoding="utf-8")
        export_video_understanding_csv(master_path, project_dir / "video_understanding_summary.csv")

    overall_avg = round(sum(a.rubrics.average for a in audits) / max(1, len(audits)), 2)
    lines = [
        f"# Higher-Model Frontier Judge Scorecard — `{project_dir.name}`",
        "",
        f"- **Audited Videos**: `{len(audits)}`",
        f"- **Mean Local-Model Agreement Score**: **`{overall_avg:.2f} / 5.00`**",
        f"- **Auto-Patched Entries (`< 4.0`)**: `{patched_count}`",
        f"- **GCP API Cost**: `\\$0.0000` *(Evaluated via zero-GCP Frontier Judge session)*",
        "",
        "| Video ID | Env | Action | Defects | Geo/OCR | Edit Role | Episode | **Avg (/5)** | Judge Critique & Action |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]
    for a in audits:
        r = a.rubrics
        lines.append(
            f"| `{a.video_id}` | {r.environment_fidelity:.1f} | {r.action_accuracy:.1f} | "
            f"{r.defect_detection:.1f} | {r.location_grounding:.1f} | {r.editorial_utility:.1f} | "
            f"{r.episode_consistency:.1f} | **{r.average:.2f}** | {a.judge_notes} |"
        )

    scorecard_path = project_dir / "judge_scorecard.md"
    scorecard_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return scorecard_path
