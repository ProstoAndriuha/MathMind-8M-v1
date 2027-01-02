"""In-backbone Self-PRM, Conformal Risk Control (CRC), and ACT Halting Router for MathMind-8M-v1.5.

Standalone modular components ready to attach to `MathTransformer` hidden states without
modifying any active training scripts.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F


class SelfPRMHead(nn.Module):
    """Lightweight Process Reward Model head predicting `P(step_ok | h_step)`."""

    def __init__(self, d_model: int, hidden_dim: int | None = None) -> None:
        super().__init__()
        h = hidden_dim or (d_model // 2)
        self.net = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, h),
            nn.SiLU(),
            nn.Linear(h, 1),
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Return step validity logits `[B, T]` (or `[B]` if input is pooled `[B, D]`)."""
        return self.net(hidden_states).squeeze(-1)

    @staticmethod
    def loss(
        step_logits: torch.Tensor,
        step_labels: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Binary cross-entropy loss with optional boolean mask over `<step>` end positions."""
        if mask is not None:
            step_logits = step_logits[mask]
            step_labels = step_labels[mask]
        if step_logits.numel() == 0:
            return step_logits.sum() * 0.0
        return F.binary_cross_entropy_with_logits(step_logits.float(), step_labels.float())


@dataclass
class ConformalRiskGate:
    """Calibrated `System 1 -> System 2 -> <uncertain>` router using empirical quantile bounds.

    Given validation `(prob, is_correct)` pairs from `SelfPRMHead`, `calibrate()` computes:
    - `tau_high`: lowest confidence threshold where empirical error rate <= `alpha_fast`.
    - `tau_low`: threshold below which the query should escalate to `<uncertain>`.
    """

    alpha_fast: float = 0.05
    alpha_abstain: float = 0.50
    tau_high: float = 0.85
    tau_low: float = 0.35

    def calibrate(self, probs: list[float], corrects: list[bool]) -> None:
        if not probs or len(probs) != len(corrects):
            return
        pairs = sorted(zip(probs, corrects), key=lambda x: x[0], reverse=True)
        # Largest prefix (lowest tau_high) keeping error rate <= alpha_fast
        best_tau = 1.0
        n_err = 0
        for idx, (p, ok) in enumerate(pairs, start=1):
            if not ok:
                n_err += 1
            err_rate = n_err / idx
            if err_rate <= self.alpha_fast:
                best_tau = p
        self.tau_high = float(best_tau)

        # Threshold below which predicted correctness drops below alpha_abstain
        wrong_probs = [p for p, ok in pairs if not ok]
        if wrong_probs:
            wrong_probs_sorted = sorted(wrong_probs)
            q_idx = min(len(wrong_probs_sorted) - 1, int(self.alpha_abstain * len(wrong_probs_sorted)))
            self.tau_low = min(self.tau_high, float(wrong_probs_sorted[q_idx]))

    def route(self, min_step_prob: float) -> Literal["greedy", "sc_check", "uncertain"]:
        if min_step_prob >= self.tau_high:
            return "greedy"
        if min_step_prob >= self.tau_low:
            return "sc_check"
        return "uncertain"


class ACTHaltingRouter(nn.Module):
    """Adaptive Computation Time halting gate for looped Transformer inference (`early-exit`)."""

    def __init__(self, d_model: int, halt_bias_init: float = -2.0) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.proj = nn.Linear(d_model, 1)
        nn.init.constant_(self.proj.bias, halt_bias_init)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """Compute per-sequence halting probability `[B]` from pooled hidden state `[B, T, D]`."""
        pooled = h[:, -1, :] if h.ndim == 3 else h
        return torch.sigmoid(self.proj(self.norm(pooled)).squeeze(-1))

    @staticmethod
    def should_halt(halt_probs: torch.Tensor, cum_halt: torch.Tensor, threshold: float = 0.90) -> tuple[torch.Tensor, torch.Tensor]:
        """Update cumulative halting mass and return `(new_cum_halt, halt_mask)`."""
        new_cum = (cum_halt + halt_probs).clamp(max=1.0)
        return new_cum, new_cum >= threshold
