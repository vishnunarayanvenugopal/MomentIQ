"""Tests for strict GCP Cost Guard, Episode Clustering, and JSON extraction."""

from __future__ import annotations

from pathlib import Path

import pytest

from vidx.core.cost_guard import (
    GCPApprovalRequiredError,
    GCPBudgetExceededError,
    GCPLiveBudgetSession,
    estimate_gcp_contact_sheet_cost,
)
from vidx.m03_intel.deep_local_context import _extract_json_object, assign_episodes


def test_gcp_cost_guard_blocks_unapproved(tmp_path: Path) -> None:
    est = estimate_gcp_contact_sheet_cost(10, model="gemini-pro")
    assert est.est_usd == pytest.approx(0.158, rel=1e-3)

    unapproved = GCPLiveBudgetSession(
        model="gemini-pro",
        approved=False,
        max_budget_usd=0.20,
        ledger_path=tmp_path / "ledger.jsonl",
        est_usd=est.est_usd,
    )
    with pytest.raises(GCPApprovalRequiredError):
        unapproved.check_can_proceed(0.01)


def test_gcp_cost_guard_enforces_hard_cap_and_receipt(tmp_path: Path) -> None:
    logs: list[str] = []
    sess = GCPLiveBudgetSession(
        model="gemini-pro",
        approved=True,
        max_budget_usd=0.025,
        ledger_path=tmp_path / "ledger.jsonl",
        est_usd=0.020,
        on_progress=logs.append,
    )
    sess.check_can_proceed(0.016)
    sess.record_call(stage="judge", operation="vid_001", in_tokens=2500, out_tokens=900, wall_sec=1.2)

    # Next 0.016 call would push total to 0.0316 > 0.025 cap -> must halt BEFORE making the call!
    with pytest.raises(GCPBudgetExceededError):
        sess.check_can_proceed(0.016)

    receipt = sess.finish_receipt()
    assert receipt["completed_items"] == 1
    assert receipt["actual_usd_spent"] == pytest.approx(0.0158, rel=1e-3)
    assert any("[GCP Live Spend]" in line for line in logs)
    assert any("[GCP Final Receipt]" in line for line in logs)


def test_episode_clustering_separates_mall_night_and_bike_morning() -> None:
    vids = [
        "vid_20251216_214902_00_004",
        "vid_20251216_215024_00_006",
        "vid_20251216_220704_00_012",
        "vid_20251221_065700_00_019",
    ]
    ep_map = assign_episodes(vids, gap_hours=3.0)
    assert ep_map["vid_20251216_214902_00_004"][0] == "ep_01"
    assert ep_map["vid_20251216_220704_00_012"][0] == "ep_01"
    assert ep_map["vid_20251221_065700_00_019"][0] == "ep_02"
    assert "Night" in ep_map["vid_20251216_214902_00_004"][1]
    assert "Morning" in ep_map["vid_20251221_065700_00_019"][1]


def test_extract_json_object_handles_fences() -> None:
    obj = _extract_json_object('Here is result:\n```json\n{"environment_setting": "mall"}\n```')
    assert obj["environment_setting"] == "mall"
