"""Online synthetic arithmetic generator with exact integer division and dynamic curriculum."""

from __future__ import annotations

import ast
import random
from dataclasses import dataclass

from src.ast_math import (
    InvalidExpressionError,
    eval_exact,
    format_ast,
    generate_trace,
    make_literal,
)


@dataclass(frozen=True)
class DifficultySpec:
    name: str
    min_ops: int
    max_ops: int
    min_digits: int
    max_digits: int
    allow_negative: bool = True
    neg_prob: float = 0.3
    ops: tuple[str, ...] = ("+", "-", "*", "/")
    max_abs_result: int = 10_000_000


ID_SPEC = DifficultySpec("id", min_ops=2, max_ops=3, min_digits=1, max_digits=3, allow_negative=True)
OOD_DIGITS_SPEC = DifficultySpec("ood_digits", min_ops=2, max_ops=3, min_digits=4, max_digits=5, allow_negative=True)
OOD_OPS_SPEC = DifficultySpec("ood_ops", min_ops=4, max_ops=6, min_digits=1, max_digits=3, allow_negative=True)
OOD_BOTH_SPEC = DifficultySpec("ood_both", min_ops=4, max_ops=5, min_digits=4, max_digits=5, allow_negative=True)
OOD_LONG_SPEC = DifficultySpec("ood_long", min_ops=7, max_ops=9, min_digits=1, max_digits=3, allow_negative=True)

# True v2/v3 OOD & targeted stress splits.
STRESS_SIGNS_SPEC = DifficultySpec(
    "stress_signs", min_ops=3, max_ops=5, min_digits=1, max_digits=3, allow_negative=True, neg_prob=0.85
)
HARD_DIGITS_SPEC = DifficultySpec(
    "hard_digits", min_ops=1, max_ops=3, min_digits=5, max_digits=6, allow_negative=True, max_abs_result=1_000_000_000
)
HARD_OPS_SPEC = DifficultySpec(
    "hard_ops", min_ops=8, max_ops=10, min_digits=1, max_digits=3, allow_negative=True
)

# RL curriculum targets slightly harder zone where SFT starts making mistakes.
RL_HARD_SPEC = DifficultySpec("rl_hard", min_ops=2, max_ops=5, min_digits=2, max_digits=5, allow_negative=True)


def _rand_int_digits(
    rng: random.Random,
    min_digits: int,
    max_digits: int,
    allow_negative: bool,
    nonzero: bool = False,
    neg_prob: float = 0.3,
) -> int:
    d = rng.randint(min_digits, max_digits)
    lo = 1 if d == 1 else 10 ** (d - 1)
    hi = 10**d - 1
    if d == 1 and not nonzero:
        lo = 0
    val = rng.randint(lo, hi)
    if allow_negative and val != 0 and rng.random() < neg_prob:
        val = -val
    return val


def _build_exact_tree(
    rng: random.Random,
    n_ops: int,
    spec: DifficultySpec,
) -> tuple[ast.AST, int]:
    """Recursively build an arithmetic tree guaranteeing exact integer division at every Div node."""
    if n_ops == 0:
        v = _rand_int_digits(rng, spec.min_digits, spec.max_digits, spec.allow_negative, neg_prob=spec.neg_prob)
        return make_literal(v), v

    op = rng.choice(spec.ops)
    left_ops = rng.randint(0, n_ops - 1)
    right_ops = n_ops - 1 - left_ops

    if op == "/":
        # Build right subtree first with small non-zero value so exact multiples stay reasonable.
        if right_ops == 0:
            max_div_digits = min(spec.max_digits, 2) if n_ops >= 3 else min(spec.max_digits, 3)
            r_val = _rand_int_digits(
                rng, 1, max(1, max_div_digits), spec.allow_negative, nonzero=True, neg_prob=spec.neg_prob
            )
            r_node = make_literal(r_val)
        else:
            r_node, r_val = _build_exact_tree(rng, right_ops, spec)
            if r_val == 0:
                return _build_exact_tree(rng, n_ops, spec)

        if left_ops == 0:
            max_q_digits = max(1, spec.max_digits - len(str(abs(r_val))) + 1)
            q_val = _rand_int_digits(
                rng, 1, min(spec.max_digits, max_q_digits), spec.allow_negative, neg_prob=spec.neg_prob
            )
            l_val = r_val * q_val
            l_node = make_literal(l_val)
            return ast.BinOp(left=l_node, op=ast.Div(), right=r_node), q_val

        # If left side is compound, build it as (r_val * q) via a small exact rewrite at top,
        # or try random left subtrees and accept exact multiples (fast for small divisors).
        if abs(r_val) <= 25:
            for _ in range(12):
                l_node, l_val = _build_exact_tree(rng, left_ops, spec)
                if l_val % r_val == 0:
                    return ast.BinOp(left=l_node, op=ast.Div(), right=r_node), l_val // r_val
        # Fallback: replace op with a safe exact op so generation never stalls.
        op = rng.choice(["+", "-", "*"])

    l_node, l_val = _build_exact_tree(rng, left_ops, spec)
    r_node, r_val = _build_exact_tree(rng, right_ops, spec)

    if op == "+":
        return ast.BinOp(left=l_node, op=ast.Add(), right=r_node), l_val + r_val
    if op == "-":
        return ast.BinOp(left=l_node, op=ast.Sub(), right=r_node), l_val - r_val
    # Multiplication: avoid giant integers exploding beyond spec guard.
    if abs(l_val * r_val) > spec.max_abs_result:
        if rng.random() < 0.5:
            return ast.BinOp(left=l_node, op=ast.Add(), right=r_node), l_val + r_val
        return ast.BinOp(left=l_node, op=ast.Sub(), right=r_node), l_val - r_val
    return ast.BinOp(left=l_node, op=ast.Mult(), right=r_node), l_val * r_val


def generate_problem(
    rng: random.Random,
    spec: DifficultySpec,
    *,
    exact_ops: int | None = None,
    scratchpad_mul: bool = False,
    scratchpad_div: bool = False,
    scratchpad_addsub: bool = False,
) -> tuple[str, list[str], int]:
    """Generate (canonical_expr, canonical_steps, answer_int)."""
    n_ops = exact_ops if exact_ops is not None else rng.randint(spec.min_ops, spec.max_ops)
    for _ in range(64):
        try:
            tree, val = _build_exact_tree(rng, n_ops, spec)
            if abs(val) > spec.max_abs_result:
                continue
            expr = format_ast(tree)
            # Re-verify round-trip through parser so every sample is 100% canonical.
            steps, check_val = generate_trace(
                expr,
                scratchpad_mul=scratchpad_mul,
                scratchpad_div=scratchpad_div,
                scratchpad_addsub=scratchpad_addsub,
            )
            if check_val != val:
                continue
            if abs(eval_exact(tree)) > spec.max_abs_result:
                continue
            return expr, steps, val
        except (InvalidExpressionError, OverflowError):
            continue
    raise RuntimeError(f"Failed to generate valid problem for spec={spec}")


def build_eval_suite(
    n_per_split: int = 200,
    seed: int = 42,
    *,
    include_v3_ood: bool = False,
    scratchpad_mul: bool = False,
    scratchpad_div: bool = False,
    scratchpad_addsub: bool = False,
) -> dict[str, list[tuple[str, list[str], int]]]:
    """Create fixed reproducible benchmark matrix: ID / OOD-digits / OOD-ops / OOD-both / OOD-long (+ optional v3 OOD)."""
    rng = random.Random(seed)
    base_specs: tuple[DifficultySpec, ...] = (
        ID_SPEC,
        OOD_DIGITS_SPEC,
        OOD_OPS_SPEC,
        OOD_BOTH_SPEC,
        OOD_LONG_SPEC,
    )
    specs = base_specs + (STRESS_SIGNS_SPEC, HARD_DIGITS_SPEC, HARD_OPS_SPEC) if include_v3_ood else base_specs
    suite: dict[str, list[tuple[str, list[str], int]]] = {}
    for spec in specs:
        seen: set[str] = set()
        items: list[tuple[str, list[str], int]] = []
        while len(items) < n_per_split:
            expr, steps, val = generate_problem(
                rng,
                spec,
                scratchpad_mul=scratchpad_mul,
                scratchpad_div=scratchpad_div,
                scratchpad_addsub=scratchpad_addsub,
            )
            if expr in seen:
                continue
            seen.add(expr)
            items.append((expr, steps, val))
        suite[spec.name] = items
    return suite


class DynamicCurriculum:
    """Adaptive bucket sampler that focuses training on the 30-70% accuracy sweet spot."""

    def __init__(self, buckets: list[DifficultySpec], rng: random.Random) -> None:
        self.buckets = buckets
        self.rng = rng
        # Exponential moving average of accuracy per bucket, initialized to 0.5 (neutral).
        self.ema_acc = [0.5 for _ in buckets]
        self.counts = [0 for _ in buckets]

    def update(self, bucket_idx: int, acc: float, alpha: float = 0.2) -> None:
        self.ema_acc[bucket_idx] = (1.0 - alpha) * self.ema_acc[bucket_idx] + alpha * acc
        self.counts[bucket_idx] += 1

    def sample_bucket_idx(self) -> int:
        # Weight peaks around 0.5 accuracy (maximum gradient / DAPO information gain),
        # with floor so solved buckets stay refreshed (prevents forgetting).
        weights = [max(0.15, 1.0 - 1.6 * abs(a - 0.5)) for a in self.ema_acc]
        total = sum(weights)
        r = self.rng.random() * total
        acc_w = 0.0
        for i, w in enumerate(weights):
            acc_w += w
            if r <= acc_w:
                return i
        return len(self.buckets) - 1

    def sample_problem(self) -> tuple[int, str, list[str], int]:
        idx = self.sample_bucket_idx()
        expr, steps, val = generate_problem(self.rng, self.buckets[idx])
        return idx, expr, steps, val
