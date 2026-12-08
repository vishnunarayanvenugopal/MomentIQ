"""Append-only cost and runtime ledger for full AI-debuggability and token accounting."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional


def log_cost(
    ledger_path: Path,
    *,
    stage: str,
    provider: str,
    operation: str,
    wall_sec: float,
    input_tokens: int = 0,
    output_tokens: int = 0,
    cached_tokens: int = 0,
    estimated_usd: float = 0.0,
    metadata: Optional[dict] = None,
) -> None:
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "stage": stage,
        "provider": provider,
        "operation": operation,
        "wall_sec": round(wall_sec, 3),
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cached_tokens": cached_tokens,
        "estimated_usd": round(estimated_usd, 6),
        "metadata": metadata or {},
    }
    with ledger_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
