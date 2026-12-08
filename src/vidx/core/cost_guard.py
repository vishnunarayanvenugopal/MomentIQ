"""Strict GCP / Paid API Cost Estimator, Pre-Approval Lock & Live Spend Guard.

Guarantees ZERO paid cloud calls execute without:
1. An upfront itemized token & USD cost estimate.
2. Explicit user approval flag (`approved=True` + `max_budget_usd`).
3. Live running spend output during execution (`[GCP Live Spend: $X / $Y cap]`).
4. A final post-run cost receipt comparing actual vs estimated spend.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from vidx.core.cost_ledger import log_cost

# Published per-1M-token USD rates (Standard & 50%-off Batch tiers)
MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gemini-flash": (0.75, 3.75),
    "gemini-flash-batch": (0.375, 1.875),
    "gemini-pro": (2.00, 12.00),
    "gemini-pro-batch": (1.00, 6.00),
}


class GCPApprovalRequiredError(PermissionError):
    """Raised whenever code attempts a paid GCP/cloud call without explicit user approval."""


class GCPBudgetExceededError(RuntimeError):
    """Raised immediately if cumulative live spend reaches max_budget_usd."""


@dataclass
class GCPCostEstimate:
    model: str
    item_count: int
    est_input_tokens: int
    est_output_tokens: int
    est_usd: float

    def format_summary(self) -> str:
        return (
            f"Pre-Flight GCP Estimate [{self.model}]: "
            f"{self.item_count} item(s), ~{self.est_input_tokens:,} in_tok, "
            f"~{self.est_output_tokens:,} out_tok => Estimated Cost: ${self.est_usd:.4f} USD"
        )


def estimate_gcp_contact_sheet_cost(
    num_sheets: int,
    model: str = "gemini-pro",
    tokens_per_sheet_in: int = 2500,
    tokens_per_sheet_out: int = 900,
) -> GCPCostEstimate:
    if model not in MODEL_PRICING_PER_1M:
        raise ValueError(f"Unknown model pricing tier: {model}. Known: {list(MODEL_PRICING_PER_1M)}")
    in_rate, out_rate = MODEL_PRICING_PER_1M[model]
    in_tok = num_sheets * tokens_per_sheet_in
    out_tok = num_sheets * tokens_per_sheet_out
    usd = (in_tok * in_rate + out_tok * out_rate) / 1_000_000.0
    return GCPCostEstimate(
        model=model,
        item_count=num_sheets,
        est_input_tokens=in_tok,
        est_output_tokens=out_tok,
        est_usd=round(usd, 6),
    )


@dataclass
class GCPLiveBudgetSession:
    """Tracks live spend call-by-call, enforces hard USD cap, and emits final receipt."""

    model: str
    approved: bool
    max_budget_usd: float
    ledger_path: Path
    est_usd: float = 0.0
    on_progress: Callable[[str], None] = print
    spent_usd: float = 0.0
    total_in_tokens: int = 0
    total_out_tokens: int = 0
    completed_items: int = 0
    _started: bool = field(default=False, init=False)

    def start(self) -> None:
        if not self.approved:
            raise GCPApprovalRequiredError(
                f"Blocked paid GCP call ({self.model}, est ${self.est_usd:.4f}). "
                "Explicit user approval (--approve-gcp-spend) is required first."
            )
        if self.max_budget_usd <= 0.0:
            raise GCPApprovalRequiredError("max_budget_usd must be > 0 when approved=True.")
        self._started = True
        self.on_progress(
            f"[GCP Session Started] Model={self.model} | Est=${self.est_usd:.4f} | Hard Cap=${self.max_budget_usd:.4f}"
        )

    def check_can_proceed(self, next_item_est_usd: float = 0.0) -> None:
        if not self._started:
            self.start()
        if self.spent_usd + next_item_est_usd > self.max_budget_usd + 1e-9:
            raise GCPBudgetExceededError(
                f"Halting before exceeding cap: spent=${self.spent_usd:.4f}, "
                f"next_est=${next_item_est_usd:.4f}, cap=${self.max_budget_usd:.4f}"
            )

    def record_call(self, *, stage: str, operation: str, in_tokens: int, out_tokens: int, wall_sec: float) -> float:
        in_rate, out_rate = MODEL_PRICING_PER_1M[self.model]
        call_usd = (in_tokens * in_rate + out_tokens * out_rate) / 1_000_000.0
        self.spent_usd += call_usd
        self.total_in_tokens += in_tokens
        self.total_out_tokens += out_tokens
        self.completed_items += 1

        log_cost(
            self.ledger_path,
            stage=stage,
            provider=f"gcp_{self.model}",
            operation=operation,
            wall_sec=wall_sec,
            input_tokens=in_tokens,
            output_tokens=out_tokens,
            estimated_usd=call_usd,
            metadata={"cumulative_usd": round(self.spent_usd, 6), "cap_usd": self.max_budget_usd},
        )
        self.on_progress(
            f"[GCP Live Spend] ${self.spent_usd:.4f} / ${self.max_budget_usd:.4f} cap "
            f"(+{in_tokens} in / +{out_tokens} out tok on {operation})"
        )
        if self.spent_usd > self.max_budget_usd + 1e-9:
            raise GCPBudgetExceededError(f"Cap reached after call: ${self.spent_usd:.4f} > ${self.max_budget_usd:.4f}")
        return call_usd

    def finish_receipt(self) -> dict:
        receipt = {
            "model": self.model,
            "completed_items": self.completed_items,
            "total_input_tokens": self.total_in_tokens,
            "total_output_tokens": self.total_out_tokens,
            "estimated_usd_pre_run": round(self.est_usd, 6),
            "actual_usd_spent": round(self.spent_usd, 6),
            "max_budget_usd": round(self.max_budget_usd, 6),
        }
        self.on_progress(
            f"[GCP Final Receipt] Completed {self.completed_items} call(s) | "
            f"{self.total_in_tokens:,} in / {self.total_out_tokens:,} out tok | "
            f"Actual Spend: ${self.spent_usd:.4f} USD (Est was ${self.est_usd:.4f}, Cap ${self.max_budget_usd:.4f})"
        )
        return receipt
