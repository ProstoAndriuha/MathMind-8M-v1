"""MathMind-8M-v1.5 Wave 5 & Post-MVP Components (isolated from active training).

Includes:
1. Extra algorithmic domains (`lcm`, `comb`/binomial `C(n,k)`, `poly_deriv` power rule) + verifier.
2. `PLRCurriculum`: Online Learning Progress curriculum allocating probability mass to the
   30-80% accuracy frontier (with exploration floor so no bucket ever starves).
3. `SAMOptimizer`: Lightweight Sharpness-Aware Minimization (Foret et al., 2021) wrapper
   compatible with AdamW / Muon parameter groups.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any

import torch

from src.v15_ssa import SSATrace


# ---------------------------------------------------------------------------
# 1. Extra Math Domains (`lcm`, `C(n,k)`, `diff` polynomial power rule)
# ---------------------------------------------------------------------------

def gen_lcm_trace(rng: random.Random) -> SSATrace:
    """Exact `lcm(a,b)` via `gcd(a,b)` and `(a // g) * b`."""
    g = rng.randint(2, 20)
    m1 = rng.randint(2, 18)
    m2 = rng.randint(2, 18)
    while math.gcd(m1, m2) != 1:
        m2 = rng.randint(2, 18)
    a, b = g * m1, g * m2
    q = a // g
    ans = q * b
    steps = [
        f"t0=gcd({a},{b})={g}",
        f"t1={a}/t0={q}",
        f"t2=t1*{b}={ans}",
    ]
    return SSATrace(expr=f"lcm({a},{b})", steps=steps, answer=ans, num_regs=3)


def gen_comb_trace(rng: random.Random) -> SSATrace:
    """Exact binomial coefficient `C(n,k)` via multiplicative numerator/denominator cancellation."""
    n = rng.randint(4, 15)
    k = rng.randint(1, min(4, n - 1))
    k_eff = min(k, n - k)
    num = 1
    den = 1
    steps: list[str] = []
    reg = 0
    for i in range(k_eff):
        factor = n - i
        prev_num = num
        num *= factor
        if i == 0:
            steps.append(f"t{reg}={factor}={num}")
        else:
            steps.append(f"t{reg}=t{reg-1}*{factor}={num}")
        reg += 1
    r_num = f"t{reg-1}"
    for i in range(2, k_eff + 1):
        prev_den = den
        den *= i
        if i == 2:
            steps.append(f"t{reg}={i}={den}")
        else:
            steps.append(f"t{reg}=t{reg-1}*{i}={den}")
        reg += 1
    ans = math.comb(n, k)
    if k_eff == 1:
        steps.append(f"t{reg}={r_num}/1={ans}")
    else:
        steps.append(f"t{reg}={r_num}/t{reg-1}={ans}")
    return SSATrace(expr=f"comb({n},{k})", steps=steps, answer=ans, num_regs=reg + 1)


def gen_poly_deriv_eval_trace(rng: random.Random) -> SSATrace:
    """Exact symbolic derivative evaluated at `x=x0`: `diff(a*x^p+b*x+c,x)@x0`."""
    a = rng.choice([i for i in range(-9, 10) if i != 0])
    p = rng.randint(2, 4)
    b = rng.randint(-12, 12)
    c = rng.randint(-20, 20)
    x0 = rng.randint(-5, 6)

    d_coef = a * p
    d_pow = p - 1
    xp = x0 ** d_pow
    term = d_coef * xp
    ans = term + b

    b_s = f"+{b}*x" if b >= 0 else f"{b}*x"
    c_s = f"+{c}" if c >= 0 else str(c)
    expr = f"diff({a}*x^{p}{b_s}{c_s},x)@{x0}"
    steps = [
        f"t0={a}*{p}={d_coef}",
        f"t1={x0}^{d_pow}={xp}",
        f"t2=t0*t1={term}",
        f"t3=t2+{b}={ans}",
    ]
    return SSATrace(expr=expr, steps=steps, answer=ans, num_regs=4)


# ---------------------------------------------------------------------------
# 2. Online Learning Progress / PLR Curriculum
# ---------------------------------------------------------------------------

@dataclass
class PLRCurriculum:
    """Allocate sampling probability toward buckets in the 30-80% accuracy frontier."""

    buckets: list[str]
    base_weights: dict[str, float]
    ema_alpha: float = 0.2
    frontier_boost: float = 2.5
    min_floor: float = 0.015
    acc_ema: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for b in self.buckets:
            self.acc_ema.setdefault(b, 0.5)

    def update(self, bucket: str, acc: float) -> None:
        acc_c = max(0.0, min(1.0, float(acc)))
        prev = self.acc_ema.get(bucket, 0.5)
        self.acc_ema[bucket] = (1.0 - self.ema_alpha) * prev + self.ema_alpha * acc_c

    def weights(self) -> list[float]:
        raw: list[float] = []
        for b in self.buckets:
            base = max(0.0, float(self.base_weights.get(b, 1.0 / len(self.buckets))))
            a = self.acc_ema.get(b, 0.5)
            # Peak boost at a=0.55 inside [0.30, 0.80]; gentle decay outside
            if 0.30 <= a <= 0.80:
                factor = 1.0 + self.frontier_boost * (1.0 - abs(a - 0.55) / 0.25)
            elif a < 0.30:
                factor = 1.0 + 0.8 * (a / 0.30)
            else:
                factor = max(0.35, 1.0 - (a - 0.80) / 0.30)
            raw.append(max(self.min_floor, base * factor))
        total = sum(raw)
        return [w / total for w in raw]

    def sample(self, rng: random.Random) -> str:
        return rng.choices(self.buckets, weights=self.weights(), k=1)[0]


# ---------------------------------------------------------------------------
# 3. Sharpness-Aware Minimization (SAM) Wrapper
# ---------------------------------------------------------------------------

class SAMOptimizer:
    """Two-step SAM wrapper encouraging flat minima for grokking algorithmic circuits."""

    def __init__(self, base_optimizer: Any, rho: float = 0.05) -> None:
        if rho < 0.0:
            raise ValueError(f"rho must be >= 0, got {rho}")
        self.base_optimizer = base_optimizer
        self.rho = rho
        self._saved_params: dict[torch.nn.Parameter, torch.Tensor] = {}

    def _iter_params(self) -> list[torch.nn.Parameter]:
        params: list[torch.nn.Parameter] = []
        for g in self.base_optimizer.param_groups:
            for p in g["params"]:
                if isinstance(p, torch.nn.Parameter) and p.grad is not None:
                    params.append(p)
        return params

    @torch.no_grad()
    def first_step(self, zero_grad: bool = True) -> float:
        params = self._iter_params()
        if not params:
            return 0.0
        grad_norm = torch.norm(
            torch.stack([p.grad.detach().float().norm(p=2) for p in params]),
            p=2,
        )
        scale = self.rho / (grad_norm + 1e-12)
        self._saved_params.clear()
        for p in params:
            self._saved_params[p] = p.data.clone()
            e_w = p.grad * scale.to(p.dtype)
            p.add_(e_w)
        if zero_grad:
            self.base_optimizer.zero_grad(set_to_none=True)
        return float(grad_norm.item())

    @torch.no_grad()
    def second_step(self, zero_grad: bool = True) -> None:
        for p, orig in self._saved_params.items():
            p.data.copy_(orig)
        self._saved_params.clear()
        self.base_optimizer.step()
        if zero_grad:
            self.base_optimizer.zero_grad(set_to_none=True)
