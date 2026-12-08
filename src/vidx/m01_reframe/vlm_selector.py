"""Pluggable 1-Image VLM View Selector for Phase 1 Compass Audit Sheets.

Sends ONE compact compass_audit.jpg (~300 tokens for an entire 60s clip!) to a VLM
to pick only genuinely story-worthy angles per 5s window (e.g. road ahead, rider reaction,
overtaking bikes, scenic reveals) while dropping noisy roadside bushes or mirror clutter.
"""

from __future__ import annotations

import base64
import json
import os
import urllib.request
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field

from vidx.core.schemas import CandidateViewScore


class WindowSelection(BaseModel):
    time_sec: float
    keep_directions: list[str] = Field(default_factory=list)
    reason: str = ""


class VLMCompassDecision(BaseModel):
    windows: list[WindowSelection] = Field(default_factory=list)


def refine_selection_with_gemini_flash(
    audit_sheet_path: Path,
    window_spans: list[tuple[float, float, list[CandidateViewScore]]],
    model: str = "gemini-2.5-flash",
) -> tuple[list[tuple[float, float, list[CandidateViewScore]]], dict]:
    """Optional Gemini Flash 1-image selector. Falls back gracefully if GEMINI_API_KEY is unset."""
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key or not audit_sheet_path.exists():
        return window_spans, {"used_vlm": False, "reason": "GEMINI_API_KEY not set"}

    img_b64 = base64.b64encode(audit_sheet_path.read_bytes()).decode("ascii")
    times = [round((s + e) / 2.0, 1) for s, e, _ in window_spans]
    dir_names = [v.direction_name for v in window_spans[0][2]] if window_spans else []

    prompt = (
        "You are a video director reviewing a 360-camera compass contact sheet. "
        f"Rows correspond to timestamps {times} seconds. Columns are directions {dir_names}. "
        "For EACH row timestamp, pick 1 to 3 directions that contain genuinely compelling, clean visuals "
        "(e.g., open road/scenery ahead, clear person/rider reaction, overtaking vehicles, landmarks). "
        "REJECT directions dominated by messy roadside bushes, empty walls, camera mounts, or sleeves. "
        'Return ONLY valid JSON: {"windows": [{"time_sec": 2.5, "keep_directions": ["front_pov", "rear_selfie"], "reason": "..."}]}'
    )

    payload = {
        "contents": [
            {
                "parts": [
                    {"text": prompt},
                    {"inline_data": {"mime_type": "image/jpeg", "data": img_b64}},
                ]
            }
        ],
        "generationConfig": {"responseMimeType": "application/json", "temperature": 0.1},
    }

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=45) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        text = body["candidates"][0]["content"]["parts"][0]["text"]
        decision = VLMCompassDecision.model_validate_json(text)
    except Exception as exc:  # noqa: BLE001
        return window_spans, {"used_vlm": False, "reason": f"VLM call failed: {exc}"}

    # Apply VLM decisions back onto window_spans
    by_t = {round(w.time_sec, 1): set(w.keep_directions) for w in decision.windows}
    for t_start, t_end, views in window_spans:
        t_mid = round((t_start + t_end) / 2.0, 1)
        if t_mid not in by_t:
            continue
        keep_set = by_t[t_mid]
        for v in views:
            if v.direction_name in keep_set:
                v.selected = True
                v.drop_reason = None
            else:
                v.selected = False
                v.drop_reason = "vlm_pruned"

    usage = body.get("usageMetadata", {})
    return window_spans, {
        "used_vlm": True,
        "model": model,
        "input_tokens": usage.get("promptTokenCount", 0),
        "output_tokens": usage.get("candidatesTokenCount", 0),
    }
