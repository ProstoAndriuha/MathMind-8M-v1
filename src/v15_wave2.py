"""MathMind-8M-v1.5 Wave 2: Expanded Domains, Rewrite-before-Compute, <check>/<retry>, and <div0>.

Extends `VOCAB_V15` (73 tokens) to `VOCAB_V15_W2` (78 tokens, exact prefix match on IDs 0..72)
with atomic symbolic tokens (`sqrt`, `eq`, `solve`, `abs`, `gcd`) matching `IR v0.1` syntax.

Domains & capabilities:
- Powers (`^`, right-associative, `-2^2 == -4` matching `IR v0.1`)
- Exact modulo (`%`, via Euclidean division scratchpad)
- Exact integer square roots (`sqrt(...)` + composed expressions)
- Linear equations (`eq: ... = ...; solve(x)`, 1-sided, 2-sided, parenthesized, exact `Fraction` roots)
- Algebraic Rewrite-before-Compute (cancellation, zero annihilation, factoring / Intermediate Blowup)
- Honest Refusal (`<div0>` on direct/hidden zero division and inconsistent `0*x = c` equations)
- Error-Injection CoT (`<check>` / `<retry>` self-verification & recovery)
- Unified node-level verifier `verify_v15_w2_trace` for Dr. GRPO + eval suites
"""

from __future__ import annotations

import ast
from fractions import Fraction
import math
import random
import re
from typing import Any

from src.v15_ssa import (
    DIGIT_TOKENS_V15,
    REG_TOKENS_V15,
    SPECIAL_TOKENS_V15,
    VOCAB_V15,
    MathTokenizerV15,
    SSATrace,
    _fmt_frac,
    _parse_canonical_fraction,
    div_scratchpad_steps,
    expr_to_rational_ssa_trace,
    expr_to_ssa_trace,
    mul_scratchpad_steps,
    reverse_digits_ssa,
    sample_v15_b_trace,
    unreverse_digits_ssa,
)

W2_EXTRA_TOKENS: tuple[str, ...] = ("sqrt", "eq", "solve", "abs", "gcd")
VOCAB_V15_W2: tuple[str, ...] = VOCAB_V15 + W2_EXTRA_TOKENS


class MathTokenizerV15W2(MathTokenizerV15):
    """78-token Wave 2 symbolic tokenizer (strict prefix superset of 73-token `MathTokenizerV15`)."""

    def __init__(self) -> None:
        self.tokens = list(VOCAB_V15_W2)
        self.stoi = {tok: i for i, tok in enumerate(self.tokens)}
        self.itos = {i: tok for i, tok in enumerate(self.tokens)}

        self.pad_id = self.stoi["<pad>"]
        self.bos_id = self.stoi["<bos>"]
        self.eos_id = self.stoi["<eos>"]
        self.think_id = self.stoi["<think>"]
        self.end_think_id = self.stoi["</think>"]
        self.step_id = self.stoi["<step>"]
        self.ans_id = self.stoi["<ans>"]
        self.div0_id = self.stoi["<div0>"]
        self.uncertain_id = self.stoi["<uncertain>"]
        self.check_id = self.stoi["<check>"]
        self.retry_id = self.stoi["<retry>"]
        self.pause_id = self.stoi["<pause>"]

        self.digit_ids = frozenset(self.stoi[d] for d in DIGIT_TOKENS_V15)
        self.reg_ids = frozenset(self.stoi[r] for r in REG_TOKENS_V15)

        multi_tokens = [
            *SPECIAL_TOKENS_V15,
            *REG_TOKENS_V15,
            *W2_EXTRA_TOKENS,
            "->",
        ]
        self._multi_sorted = sorted(multi_tokens, key=len, reverse=True)
        self._multi_re = re.compile(
            "|".join(re.escape(s) for s in self._multi_sorted)
        )

    def extract_w2_answer(self, decoded: str, *, reverse_cot_digits: bool = True) -> str | None:
        """Extract canonical answer string (integer, reduced `p/q`, or `<div0>`)."""
        text = unreverse_digits_ssa(decoded) if reverse_cot_digits else decoded
        if "<ans>" not in text:
            return None
        after = text.split("<ans>", 1)[1].strip()
        if after.startswith("<div0>"):
            return "<div0>"
        if after.startswith("<uncertain>"):
            return "<uncertain>"
        m = re.match(r"^(-?\d+(?:/\d+)?)", after)
        if not m:
            return None
        raw = m.group(1)
        is_canon, q = _parse_canonical_fraction(raw)
        if not is_canon or q is None:
            return None
        return _fmt_frac(q)

    def format_sample(
        self,
        expr: str,
        steps: list[str],
        answer: int | str,
        *,
        reverse_cot_digits: bool = True,
    ) -> str:
        ans_str = str(answer)
        if ans_str in ("<div0>", "<uncertain>"):
            parts = [f"<bos>{expr}<think>"]
            for st in steps:
                st_enc = reverse_digits_ssa(st) if reverse_cot_digits else st
                parts.append(f"<step>{st_enc}")
            parts.append(f"</think><ans>{ans_str}<eos>")
            return "".join(parts)
        return super().format_sample(expr, steps, answer, reverse_cot_digits=reverse_cot_digits)


# ---------------------------------------------------------------------------
# 1. Powers (`^`) & Modulo (`%`)
# ---------------------------------------------------------------------------


def _emit_pow_steps(
    base: int,
    exp: int,
    steps: list[str],
    next_reg: list[int],
) -> tuple[str, int]:
    """Emit SSA steps for `base^exp` (`exp >= 0`) using repeated squaring / multiplication."""
    if exp == 0:
        r = f"t{next_reg[0]}"
        next_reg[0] += 1
        steps.append(f"{r}={base}^0=1")
        return r, 1
    if exp == 1:
        r = f"t{next_reg[0]}"
        next_reg[0] += 1
        steps.append(f"{r}={base}^1={base}")
        return r, base

    # Binary exponentiation for exp >= 2
    acc_ref: str | None = None
    acc_val = 1
    cur_ref = f"({base})" if base < 0 else str(base)
    cur_val = base
    e = exp
    while e > 0:
        if e & 1:
            if acc_ref is None:
                acc_ref = cur_ref
                acc_val = cur_val
            else:
                r = f"t{next_reg[0]}"
                next_reg[0] += 1
                new_val = acc_val * cur_val
                steps.append(f"{r}={acc_ref}*{cur_ref}={new_val}")
                acc_ref = r
                acc_val = new_val
        e >>= 1
        if e > 0:
            r = f"t{next_reg[0]}"
            next_reg[0] += 1
            sq_val = cur_val * cur_val
            steps.append(f"{r}={cur_ref}*{cur_ref}={sq_val}")
            cur_ref = r
            cur_val = sq_val
    assert acc_ref is not None
    return acc_ref, acc_val


def gen_power_trace(rng: random.Random) -> SSATrace:
    """Generate exact power expression traces (`a^b`, `-a^b`, `(-a)^b`, `a^b + c*d`)."""
    mode = rng.choice(["simple", "neg_prec", "neg_base", "composed"])
    steps: list[str] = []
    next_reg = [0]

    if mode == "simple":
        base = rng.randint(2, 15)
        max_exp = 6 if base <= 5 else (4 if base <= 10 else 3)
        exp = rng.randint(0, max_exp)
        expr = f"{base}^{exp}"
        _, val = _emit_pow_steps(base, exp, steps, next_reg)
        return SSATrace(expr=expr, steps=steps, answer=val, num_regs=next_reg[0])

    if mode == "neg_prec":
        # IR v0.1 contract: -a^b == -(a^b)
        base = rng.randint(2, 12)
        exp = rng.randint(2, 4 if base <= 8 else 3)
        expr = f"-{base}^{exp}"
        ref, pval = _emit_pow_steps(base, exp, steps, next_reg)
        r = f"t{next_reg[0]}"
        next_reg[0] += 1
        steps.append(f"{r}=0-{ref}={-pval}")
        return SSATrace(expr=expr, steps=steps, answer=-pval, num_regs=next_reg[0])

    if mode == "neg_base":
        base = -rng.randint(2, 12)
        exp = rng.randint(2, 4 if abs(base) <= 8 else 3)
        expr = f"({base})^{exp}"
        _, val = _emit_pow_steps(base, exp, steps, next_reg)
        return SSATrace(expr=expr, steps=steps, answer=val, num_regs=next_reg[0])

    # Composed: a^b +/- c^d or a^b +/- c*d
    b1 = rng.randint(2, 11)
    e1 = rng.randint(2, 4 if b1 <= 6 else 3)
    ref1, v1 = _emit_pow_steps(b1, e1, steps, next_reg)
    op = rng.choice(["+", "-"])
    if rng.random() < 0.5:
        b2 = rng.randint(2, 9)
        e2 = rng.randint(2, 3)
        ref2, v2 = _emit_pow_steps(b2, e2, steps, next_reg)
        expr = f"{b1}^{e1}{op}{b2}^{e2}"
    else:
        c = rng.randint(2, 40)
        d = rng.randint(2, 30)
        r2 = f"t{next_reg[0]}"
        next_reg[0] += 1
        v2 = c * d
        steps.append(f"{r2}={c}*{d}={v2}")
        ref2 = r2
        expr = f"{b1}^{e1}{op}{c}*{d}"
    r_fin = f"t{next_reg[0]}"
    next_reg[0] += 1
    ans = v1 + v2 if op == "+" else v1 - v2
    steps.append(f"{r_fin}={ref1}{op}{ref2}={ans}")
    return SSATrace(expr=expr, steps=steps, answer=ans, num_regs=next_reg[0])


def _euclid_div_scratchpad_steps(dividend: int, divisor: int) -> list[str]:
    """Emit long-division scratchpad steps for arbitrary non-negative integer division with remainder."""
    if divisor <= 0 or dividend < 0:
        return []
    steps: list[str] = []
    cur = 0
    started = False
    for ch in str(dividend):
        cur = cur * 10 + int(ch)
        if cur < divisor:
            if started:
                steps.append(f"{cur}<{divisor}->0")
            continue
        started = True
        q, r = divmod(cur, divisor)
        steps.append(f"{cur}/{divisor}={q};{r}")
        cur = r
    return steps


def gen_modulo_trace(rng: random.Random) -> SSATrace:
    """Generate exact Euclidean modulo traces (`a%b`, `(a+b)%c`, `(a*b)%c`)."""
    mode = rng.choice(["direct", "add_mod", "mul_mod", "pow_mod"])
    steps: list[str] = []
    next_reg = [0]

    def _emit_mod(val: int, val_ref: str, mod: int) -> tuple[str, int]:
        q, rem = divmod(val, mod)
        if val >= 0 and mod >= 2 and val >= mod:
            steps.extend(_euclid_div_scratchpad_steps(val, mod))
        r_q = f"t{next_reg[0]}"
        next_reg[0] += 1
        steps.append(f"{r_q}={val_ref}/{mod}={q};{rem}")
        r_rem = f"t{next_reg[0]}"
        next_reg[0] += 1
        steps.append(f"{r_rem}={val_ref}%{mod}={rem}")
        return r_rem, rem

    if mode == "direct":
        mod = rng.randint(2, 97)
        a = rng.randint(mod, mod * rng.randint(2, 450))
        expr = f"{a}%{mod}"
        _, rem = _emit_mod(a, str(a), mod)
        return SSATrace(expr=expr, steps=steps, answer=rem, num_regs=next_reg[0])

    if mode == "add_mod":
        a = rng.randint(10, 5000)
        b = rng.randint(10, 5000)
        mod = rng.randint(3, 50)
        r0 = f"t{next_reg[0]}"
        next_reg[0] += 1
        s = a + b
        steps.append(f"{r0}={a}+{b}={s}")
        _, rem = _emit_mod(s, r0, mod)
        return SSATrace(expr=f"({a}+{b})%{mod}", steps=steps, answer=rem, num_regs=next_reg[0])

    if mode == "mul_mod":
        a = rng.randint(11, 250)
        b = rng.randint(11, 250)
        mod = rng.randint(3, 47)
        r0 = f"t{next_reg[0]}"
        next_reg[0] += 1
        p = a * b
        steps.append(f"{r0}={a}*{b}={p}")
        _, rem = _emit_mod(p, r0, mod)
        return SSATrace(expr=f"({a}*{b})%{mod}", steps=steps, answer=rem, num_regs=next_reg[0])

    # pow_mod: (base^exp) % mod
    base = rng.randint(2, 11)
    exp = rng.randint(2, 4 if base <= 7 else 3)
    mod = rng.randint(3, 31)
    ref_p, pval = _emit_pow_steps(base, exp, steps, next_reg)
    _, rem = _emit_mod(pval, ref_p, mod)
    return SSATrace(expr=f"({base}^{exp})%{mod}", steps=steps, answer=rem, num_regs=next_reg[0])


# ---------------------------------------------------------------------------
# 2. Exact Square Roots (`sqrt`)
# ---------------------------------------------------------------------------


def gen_sqrt_trace(rng: random.Random) -> SSATrace:
    """Generate exact integer square-root traces (`sqrt(n)`, `sqrt(a)+sqrt(b)`, `sqrt(a+b)`)."""
    mode = rng.choice(["single", "sum_diff", "scaled", "inner_expr"])
    steps: list[str] = []
    next_reg = [0]

    def _emit_sqrt(n: int, root: int, arg_ref: str) -> str:
        r = f"t{next_reg[0]}"
        next_reg[0] += 1
        steps.append(f"{r}=sqrt({arg_ref})={root}")
        steps.append(f"<check>{root}*{root}={n}")
        return r

    if mode == "single":
        root = rng.randint(0, 500)
        n = root * root
        _emit_sqrt(n, root, str(n))
        return SSATrace(expr=f"sqrt({n})", steps=steps, answer=root, num_regs=next_reg[0])

    if mode == "sum_diff":
        r1 = rng.randint(1, 150)
        r2 = rng.randint(1, 150)
        op = rng.choice(["+", "-"])
        ref1 = _emit_sqrt(r1 * r1, r1, str(r1 * r1))
        ref2 = _emit_sqrt(r2 * r2, r2, str(r2 * r2))
        rf = f"t{next_reg[0]}"
        next_reg[0] += 1
        ans = r1 + r2 if op == "+" else r1 - r2
        steps.append(f"{rf}={ref1}{op}{ref2}={ans}")
        return SSATrace(expr=f"sqrt({r1*r1}){op}sqrt({r2*r2})", steps=steps, answer=ans, num_regs=next_reg[0])

    if mode == "scaled":
        k = rng.randint(2, 25)
        rt = rng.randint(2, 120)
        b = rng.randint(1, 200)
        op = rng.choice(["+", "-"])
        ref1 = _emit_sqrt(rt * rt, rt, str(rt * rt))
        r_mul = f"t{next_reg[0]}"
        next_reg[0] += 1
        mv = k * rt
        steps.append(f"{r_mul}={k}*{ref1}={mv}")
        rf = f"t{next_reg[0]}"
        next_reg[0] += 1
        ans = mv + b if op == "+" else mv - b
        steps.append(f"{rf}={r_mul}{op}{b}={ans}")
        return SSATrace(expr=f"{k}*sqrt({rt*rt}){op}{b}", steps=steps, answer=ans, num_regs=next_reg[0])

    # inner_expr: sqrt(a + b) or sqrt(a * b)
    root = rng.randint(2, 120)
    n = root * root
    a = rng.randint(1, n - 1)
    b = n - a
    r0 = f"t{next_reg[0]}"
    next_reg[0] += 1
    steps.append(f"{r0}={a}+{b}={n}")
    _emit_sqrt(n, root, r0)
    return SSATrace(expr=f"sqrt({a}+{b})", steps=steps, answer=root, num_regs=next_reg[0])


# ---------------------------------------------------------------------------
# 3. Linear Equations (`eq:...;solve(x)`)
# ---------------------------------------------------------------------------


def _fmt_signed_term(b: int) -> str:
    return f"+{b}" if b >= 0 else f"-{abs(b)}"


def gen_linear_eq_trace(rng: random.Random) -> SSATrace:
    """Generate exact linear equation SSA traces (`eq:...=..., solve(x)`) with int or Fraction roots."""
    mode = rng.choice(["one_sided", "two_sided", "paren", "rational_root"])
    steps: list[str] = []
    next_reg = [0]

    def _emit_div_exact(num: int, den: int, num_ref: str, den_ref: str) -> tuple[str, Fraction]:
        q = Fraction(num, den)
        r = f"t{next_reg[0]}"
        next_reg[0] += 1
        if q.denominator == 1 and abs(den) > 1 and abs(num) >= abs(den) and num >= 0 and den > 0:
            steps.extend(div_scratchpad_steps(num, den))
        steps.append(f"{r}={num_ref}/{den_ref}={_fmt_frac(q)}")
        return r, q

    if mode == "one_sided":
        # eq: a*x + b = c; solve(x)
        a = rng.choice([i for i in range(-25, 26) if i not in (0, 1, -1)])
        x_val = rng.randint(-60, 60)
        b = rng.randint(-200, 200)
        c = a * x_val + b
        expr = f"eq:{a}*x{_fmt_signed_term(b)}={c};solve(x)"
        r0 = f"t{next_reg[0]}"
        next_reg[0] += 1
        rhs_shifted = c - b
        b_ref = f"({b})" if b < 0 else str(b)
        steps.append(f"{r0}={c}-{b_ref}={rhs_shifted}")
        a_ref = f"({a})" if a < 0 else str(a)
        _emit_div_exact(rhs_shifted, a, r0, a_ref)
        return SSATrace(expr=expr, steps=steps, answer=x_val, num_regs=next_reg[0])

    if mode == "two_sided":
        # eq: a*x + b = c*x + d; solve(x)
        a = rng.choice([i for i in range(-20, 26) if i != 0])
        c = rng.choice([i for i in range(-20, 26) if i != 0 and i != a])
        x_val = rng.randint(-40, 40)
        b = rng.randint(-150, 150)
        d = (a - c) * x_val + b
        expr = f"eq:{a}*x{_fmt_signed_term(b)}={c}*x{_fmt_signed_term(d)};solve(x)"
        r_coef = f"t{next_reg[0]}"
        next_reg[0] += 1
        coef = a - c
        c_ref = f"({c})" if c < 0 else str(c)
        steps.append(f"{r_coef}={a}-{c_ref}={coef}")
        r_rhs = f"t{next_reg[0]}"
        next_reg[0] += 1
        rhs = d - b
        b_ref = f"({b})" if b < 0 else str(b)
        steps.append(f"{r_rhs}={d}-{b_ref}={rhs}")
        _emit_div_exact(rhs, coef, r_rhs, r_coef)
        return SSATrace(expr=expr, steps=steps, answer=x_val, num_regs=next_reg[0])

    if mode == "paren":
        # eq: a*(x + b) = c; solve(x)
        a = rng.choice([i for i in range(-15, 16) if i not in (0, 1, -1)])
        b = rng.randint(-30, 30)
        x_val = rng.randint(-40, 40)
        c = a * (x_val + b)
        expr = f"eq:{a}*(x{_fmt_signed_term(b)})={c};solve(x)"
        r0 = f"t{next_reg[0]}"
        next_reg[0] += 1
        ab = a * b
        b_ref = f"({b})" if b < 0 else str(b)
        steps.append(f"{r0}={a}*{b_ref}={ab}")
        r1 = f"t{next_reg[0]}"
        next_reg[0] += 1
        rhs = c - ab
        steps.append(f"{r1}={c}-{r0}={rhs}")
        a_ref = f"({a})" if a < 0 else str(a)
        _emit_div_exact(rhs, a, r1, a_ref)
        return SSATrace(expr=expr, steps=steps, answer=x_val, num_regs=next_reg[0])

    # rational_root: eq: a*x + b = c; solve(x) where root is a reduced Fraction p/q
    a = rng.randint(2, 24)
    b = rng.randint(-120, 120)
    c = rng.randint(-120, 120)
    while (c - b) % a == 0:
        c += 1
    q_ans = Fraction(c - b, a)
    expr = f"eq:{a}*x{_fmt_signed_term(b)}={c};solve(x)"
    r0 = f"t{next_reg[0]}"
    next_reg[0] += 1
    rhs = c - b
    b_ref = f"({b})" if b < 0 else str(b)
    steps.append(f"{r0}={c}-{b_ref}={rhs}")
    r1 = f"t{next_reg[0]}"
    next_reg[0] += 1
    g = math.gcd(abs(rhs), a)
    if g > 1:
        steps.append(f"{rhs}/{a}:{g}->{_fmt_frac(q_ans)}")
    steps.append(f"{r1}={r0}/{a}={_fmt_frac(q_ans)}")
    return SSATrace(expr=expr, steps=steps, answer=_fmt_frac(q_ans), num_regs=next_reg[0])


# ---------------------------------------------------------------------------
# 4. Algebraic Rewrite-before-Compute & Intermediate Blowup
# ---------------------------------------------------------------------------


def gen_rewrite_blowup_trace(rng: random.Random) -> SSATrace:
    """Generate algebraic rewrite / Intermediate Blowup traces that avoid giant products."""
    mode = rng.choice(["factor_diff", "factor_sum", "cancel_prod", "zero_annihilate", "near_ten_pow"])
    steps: list[str] = []

    if mode == "factor_diff":
        # a*b - a*c -> a*(b - c) (classic Intermediate Blowup: 99999*99998 - 99999*99997)
        a = rng.randint(1000, 999999)
        c = rng.randint(1000, 999999)
        diff = rng.randint(1, 25)
        b = c + diff
        expr = f"{a}*{b}-{a}*{c}"
        ans = a * diff
        steps.append(f"t0={b}-{c}={diff}")
        steps.append(f"t1={a}*t0={ans}")
        return SSATrace(expr=expr, steps=steps, answer=ans, num_regs=2)

    if mode == "factor_sum":
        # a*b + a*c where b + c is a clean power of 10 (e.g. 100, 1000, 10000)
        a = rng.randint(100, 99999)
        target = rng.choice([100, 1000, 10000])
        b = rng.randint(1, target - 1)
        c = target - b
        expr = f"{a}*{b}+{a}*{c}"
        ans = a * target
        steps.append(f"t0={b}+{c}={target}")
        steps.append(f"t1={a}*t0={ans}")
        return SSATrace(expr=expr, steps=steps, answer=ans, num_regs=2)

    if mode == "cancel_prod":
        # (a*b) - (a*b) + c -> c
        a = rng.randint(1000, 999999)
        b = rng.randint(1000, 999999)
        c = rng.randint(-5000, 5000)
        op = "+" if c >= 0 else "-"
        expr = f"({a}*{b})-({a}*{b}){op}{abs(c)}"
        steps.append(f"t0=0{op}{abs(c)}={c}")
        return SSATrace(expr=expr, steps=steps, answer=c, num_regs=1)

    if mode == "zero_annihilate":
        # (a*b + c)*0 + d -> d
        a = rng.randint(100, 99999)
        b = rng.randint(100, 99999)
        c = rng.randint(1, 9999)
        d = rng.randint(-5000, 5000)
        op = "+" if d >= 0 else "-"
        expr = f"({a}*{b}+{c})*0{op}{abs(d)}"
        steps.append(f"t0=0{op}{abs(d)}={d}")
        return SSATrace(expr=expr, steps=steps, answer=d, num_regs=1)

    # near_ten_pow: (10^k - 1) * m -> 10^k * m - m
    p10 = rng.choice([100, 1000, 10000, 100000])
    m = rng.randint(2, 999)
    expr = f"{p10 - 1}*{m}"
    t0_val = p10 * m
    ans = t0_val - m
    steps.append(f"t0={p10}*{m}={t0_val}")
    steps.append(f"t1=t0-{m}={ans}")
    return SSATrace(expr=expr, steps=steps, answer=ans, num_regs=2)


# ---------------------------------------------------------------------------
# 5. Honest Refusal (`<div0>`)
# ---------------------------------------------------------------------------


def gen_div0_trace(rng: random.Random) -> SSATrace:
    """Generate direct and hidden zero-division / inconsistent linear eq traces -> `<div0>`."""
    mode = rng.choice(["direct", "hidden_sub", "hidden_mul_sub", "inconsistent_eq"])
    steps: list[str] = []

    if mode == "direct":
        a = rng.randint(-500, 500)
        steps.append(f"t0={a}/0=<div0>")
        return SSATrace(expr=f"{a}/0", steps=steps, answer="<div0>", num_regs=1)

    if mode == "hidden_sub":
        a = rng.randint(1, 999)
        b = rng.randint(2, 500)
        expr = f"{a}/({b}-{b})"
        steps.append(f"t0={b}-{b}=0")
        steps.append(f"t1={a}/t0=<div0>")
        return SSATrace(expr=expr, steps=steps, answer="<div0>", num_regs=2)

    if mode == "hidden_mul_sub":
        a = rng.randint(1, 999)
        m = rng.randint(2, 40)
        n = rng.randint(2, 40)
        k = m * n
        expr = f"{a}/({k}-{m}*{n})"
        steps.append(f"t0={m}*{n}={k}")
        steps.append(f"t1={k}-t0=0")
        steps.append(f"t2={a}/t1=<div0>")
        return SSATrace(expr=expr, steps=steps, answer="<div0>", num_regs=3)

    # inconsistent_eq: eq: a*x + b = a*x + d; solve(x) with b != d -> 0*x = d - b -> <div0>
    a = rng.randint(2, 20)
    b = rng.randint(-50, 50)
    d = b + rng.choice([-1, 1]) * rng.randint(1, 40)
    expr = f"eq:{a}*x{_fmt_signed_term(b)}={a}*x{_fmt_signed_term(d)};solve(x)"
    steps.append(f"t0={a}-{a}=0")
    b_ref = f"({b})" if b < 0 else str(b)
    steps.append(f"t1={d}-{b_ref}={d - b}")
    steps.append("t2=t1/t0=<div0>")
    return SSATrace(expr=expr, steps=steps, answer="<div0>", num_regs=3)


# ---------------------------------------------------------------------------
# 6. Error-Injection CoT (`<check>` / `<retry>`)
# ---------------------------------------------------------------------------

_SSA_INT_ASSIGN_RE = re.compile(r"^(t\d+)=(.+?)=(-?\d+)$")


def _perturb_int(rng: random.Random, val: int) -> int:
    """Create a realistic arithmetic slip (off-by-1, off-by-10 carry error, or sign flip)."""
    choice = rng.choice(["carry_10", "off_1", "sign"])
    if choice == "carry_10":
        delta = rng.choice([-10, 10, -100, 100])
        return val + delta
    if choice == "sign" and val != 0:
        return -val
    return val + rng.choice([-1, 1, -2, 2])


def inject_check_retry_trace(rng: random.Random, trace: SSATrace, *, inject_error: bool = True) -> SSATrace:
    """Augment an `SSATrace` with `<check>` (casting-out-nines / verify) and optional `<retry>` recovery."""
    if trace.answer in ("<div0>", "<uncertain>") or not trace.steps:
        return trace

    # Find candidate integer SSA assignment steps
    cand_indices: list[tuple[int, re.Match[str]]] = []
    for idx, st in enumerate(trace.steps):
        if "<check>" in st or "<retry>" in st:
            continue
        m = _SSA_INT_ASSIGN_RE.fullmatch(st.replace(" ", ""))
        if m is not None:
            cand_indices.append((idx, m))

    if not cand_indices:
        return trace

    pick_idx, m = rng.choice(cand_indices)
    rname, rhs, true_s = m.group(1), m.group(2), m.group(3)
    true_val = int(true_s)

    new_steps: list[str] = []
    for idx, st in enumerate(trace.steps):
        if idx != pick_idx:
            new_steps.append(st)
            continue
        if inject_error:
            wrong_val = _perturb_int(rng, true_val)
            if wrong_val == true_val:
                wrong_val = true_val + 1
            new_steps.append(f"{rname}={rhs}={wrong_val}")
            new_steps.append(f"<check>{wrong_val}%9={wrong_val % 9}")
            new_steps.append(f"<retry>{rname}={rhs}={true_val}")
        else:
            new_steps.append(st)
            new_steps.append(f"<check>{true_val}%9={true_val % 9}")

    return SSATrace(
        expr=trace.expr,
        steps=new_steps,
        answer=trace.answer,
        num_regs=trace.num_regs,
    )


def gen_gcd_trace(rng: random.Random) -> SSATrace:
    """Wave 4: Euclidean algorithm `gcd(a,b)` via exact `%` SSA steps."""
    g = rng.randint(2, 45)
    m1 = rng.randint(2, 35)
    m2 = rng.randint(2, 35)
    while math.gcd(m1, m2) != 1:
        m2 = rng.randint(2, 35)
    a, b = g * m1, g * m2
    if a < b:
        a, b = b, a
    expr = f"gcd({a},{b})"
    steps: list[str] = []
    reg_idx = 0
    x, y = a, b
    while y != 0:
        r = x % y
        steps.append(f"t{reg_idx}={x}%{y}={r}")
        reg_idx += 1
        x, y = y, r
    steps.append(f"t{reg_idx}=gcd({a},{b})={x}")
    return SSATrace(expr=expr, steps=steps, answer=x, num_regs=reg_idx + 1)


def gen_abs_trace(rng: random.Random) -> SSATrace:
    """Wave 4: Absolute value `abs(...)` composed with arithmetic."""
    a = rng.randint(5, 250)
    b = rng.randint(5, 250)
    c = rng.randint(2, 50)
    op = rng.choice(["+", "*"])
    t0 = a - b
    t1 = abs(t0)
    if op == "+":
        ans = t1 + c
        expr = f"abs({a}-{b})+{c}"
        steps = [f"t0={a}-{b}={t0}", f"t1=abs(t0)={t1}", f"t2=t1+{c}={ans}"]
    else:
        ans = t1 * c
        expr = f"abs({a}-{b})*{c}"
        steps = [f"t0={a}-{b}={t0}", f"t1=abs(t0)={t1}", f"t2=t1*{c}={ans}"]
    return SSATrace(expr=expr, steps=steps, answer=ans, num_regs=3)


def _fmt_var_term(coef: int, var: str) -> str:
    if not var:
        return f"+{coef}" if coef >= 0 else str(coef)
    return f"+{coef}*{var}" if coef >= 0 else f"{coef}*{var}"


def gen_quadratic_eq_trace(rng: random.Random) -> SSATrace:
    """Wave 4: Quadratic `eq:a*x^2+b*x+c=0;solve(x)` returning larger exact root via discriminant."""
    a = rng.choice([1, 1, 2, 3])
    r1 = rng.randint(-12, 15)
    r2 = rng.randint(-12, 15)
    if r1 < r2:
        r1, r2 = r2, r1
    # a*(x - r1)*(x - r2) = a*x^2 - a*(r1+r2)*x + a*r1*r2
    b = -a * (r1 + r2)
    c = a * r1 * r2
    b_str = _fmt_var_term(b, "x")
    c_str = _fmt_var_term(c, "")
    a_prefix = "" if a == 1 else f"{a}*"
    expr = f"eq:{a_prefix}x^2{b_str}{c_str}=0;solve(x)"

    b2 = b * b
    four_ac = 4 * a * c
    disc = b2 - four_ac
    s = math.isqrt(disc)
    num = -b + s
    den = 2 * a
    ans = Fraction(num, den)
    steps = [
        f"t0={b}*{b}={b2}",
        f"t1=4*{a}*{c}={four_ac}",
        f"t2=t0-t1={disc}",
        f"t3=sqrt(t2)={s}",
        f"t4={-b}+t3={num}",
        f"t5=2*{a}={den}",
        f"t6=t4/t5={_fmt_frac(ans)}",
    ]
    return SSATrace(expr=expr, steps=steps, answer=_fmt_frac(ans), num_regs=7)


def gen_system2x2_trace(rng: random.Random) -> SSATrace:
    """Wave 4: 2x2 linear system `eq:a1*x+b1*y=c1;eq:a2*x+b2*y=c2;solve(x)` via Cramer's rule."""
    while True:
        a1 = rng.randint(-9, 9)
        b1 = rng.randint(-9, 9)
        a2 = rng.randint(-9, 9)
        b2 = rng.randint(-9, 9)
        det = a1 * b2 - a2 * b1
        if a1 != 0 and b1 != 0 and a2 != 0 and b2 != 0 and det != 0:
            break
    x_true = rng.randint(-15, 15)
    y_true = rng.randint(-15, 15)
    c1 = a1 * x_true + b1 * y_true
    c2 = a2 * x_true + b2 * y_true
    expr = (
        f"eq:{a1}*x{_fmt_var_term(b1, 'y')}={c1};"
        f"eq:{a2}*x{_fmt_var_term(b2, 'y')}={c2};solve(x)"
    )
    p1 = a1 * b2
    p2 = a2 * b1
    q1 = c1 * b2
    q2 = c2 * b1
    dx = q1 - q2
    steps = [
        f"t0={a1}*{b2}={p1}",
        f"t1={a2}*{b1}={p2}",
        f"t2=t0-t1={det}",
        f"t3={c1}*{b2}={q1}",
        f"t4={c2}*{b1}={q2}",
        f"t5=t3-t4={dx}",
        f"t6=t5/t2={x_true}",
    ]
    return SSATrace(expr=expr, steps=steps, answer=x_true, num_regs=7)


def gen_extreme_anchor_trace(rng: random.Random) -> SSATrace:
    """Train-Set Priming: 10-12 digit anchor arithmetic so Abacus/NoPE heads generalize across all lengths."""
    d_len = rng.randint(10, 12)
    lo = 10 ** (d_len - 1)
    hi = 10**d_len - 1
    a = rng.randint(lo, hi)
    b = rng.randint(lo, hi)
    op = rng.choice(["+", "-"])
    if op == "+":
        ans = a + b
        steps = [f"t0={a}+{b}={ans}"]
    else:
        ans = a - b
        steps = [f"t0={a}-{b}={ans}"]
    return SSATrace(expr=f"{a}{op}{b}", steps=steps, answer=ans, num_regs=1)


def gen_dirty_syntax_trace(rng: random.Random) -> SSATrace:
    """Input robustness: implicit mul `2(3+4)`, double negation `--5`, redundant parens `(((a+b)))`."""
    kind = rng.choice(["implicit_mul", "double_neg", "extra_parens"])
    if kind == "implicit_mul":
        a = rng.randint(2, 25)
        b = rng.randint(3, 50)
        c = rng.randint(3, 50)
        t0 = b + c
        t1 = a * t0
        return SSATrace(expr=f"{a}({b}+{c})", steps=[f"t0={b}+{c}={t0}", f"t1={a}*t0={t1}"], answer=t1, num_regs=2)
    if kind == "double_neg":
        a = rng.randint(10, 200)
        b = rng.randint(5, 150)
        ans = a + b
        return SSATrace(expr=f"{a}--{b}", steps=[f"t0={a}+{b}={ans}"], answer=ans, num_regs=1)
    a = rng.randint(10, 300)
    b = rng.randint(10, 300)
    c = rng.randint(2, 15)
    t0 = a + b
    t1 = t0 * c
    return SSATrace(expr=f"((({a}+{b})))*{c}", steps=[f"t0={a}+{b}={t0}", f"t1=t0*{c}={t1}"], answer=t1, num_regs=2)


# ---------------------------------------------------------------------------
# 7. Wave 2 Curriculum & Evaluation Suites
# ---------------------------------------------------------------------------

BUCKET_QUOTAS_W2: list[tuple[str, float]] = [
    # Wave 1 / Stage B+ core (53% — preserve 99% 5-split & 80%+ IQ)
    ("gsm8k_core_fix", 0.11),
    ("ast_general", 0.08),
    ("rational_fractions", 0.09),
    ("ast_hard_long_b", 0.07),
    ("leading_zero_ghosting", 0.06),
    ("ast_hard_digits", 0.05),
    ("round_hundreds_percent", 0.04),
    ("ast_stress_signs", 0.03),
    # Wave 2 + Wave 4 expanded domains & reasoning skills (47%)
    ("w2_power", 0.06),
    ("w2_modulo", 0.06),
    ("w2_sqrt", 0.06),
    ("w2_linear_eq", 0.07),
    ("w2_rewrite_blowup", 0.05),
    ("w2_div0", 0.03),
    ("w2_check_retry", 0.03),
    ("w2_extreme_anchor", 0.01),
    ("w2_dirty_syntax", 0.02),
    ("w4_gcd", 0.02),
    ("w4_abs", 0.02),
    ("w4_quadratic", 0.02),
    ("w4_system2x2", 0.02),
]


def sample_v15_w2_trace(rng: random.Random, bucket: str) -> SSATrace:
    """Sample a single Wave 2 + Wave 4 training trace (covers all Stage B+ + Wave 2/4 buckets)."""
    if bucket == "w2_power":
        return gen_power_trace(rng)
    if bucket == "w2_modulo":
        return gen_modulo_trace(rng)
    if bucket == "w2_sqrt":
        return gen_sqrt_trace(rng)
    if bucket == "w2_linear_eq":
        return gen_linear_eq_trace(rng)
    if bucket == "w2_rewrite_blowup":
        return gen_rewrite_blowup_trace(rng)
    if bucket == "w2_div0":
        return gen_div0_trace(rng)
    if bucket == "w2_extreme_anchor":
        return gen_extreme_anchor_trace(rng)
    if bucket == "w2_dirty_syntax":
        return gen_dirty_syntax_trace(rng)
    if bucket == "w4_gcd":
        return gen_gcd_trace(rng)
    if bucket == "w4_abs":
        return gen_abs_trace(rng)
    if bucket == "w4_quadratic":
        return gen_quadratic_eq_trace(rng)
    if bucket == "w4_system2x2":
        return gen_system2x2_trace(rng)
    if bucket == "w2_check_retry":
        base_bucket = rng.choice(["ast_general", "ast_hard_digits", "gsm8k_core_fix", "w2_power"])
        base_tr = sample_v15_w2_trace(rng, base_bucket) if base_bucket.startswith("w2_") else sample_v15_b_trace(rng, base_bucket)
        return inject_check_retry_trace(rng, base_tr, inject_error=(rng.random() < 0.70))
    return sample_v15_b_trace(rng, bucket)


def build_v15_w2_eval_suite(n_per_bucket: int = 50, seed: int = 202602) -> dict[str, list[SSATrace]]:
    """Build deterministic Wave 2 + Wave 4 benchmark suite (Table 1 new capabilities)."""
    rng = random.Random(seed)
    return {
        "w2_power": [gen_power_trace(rng) for _ in range(n_per_bucket)],
        "w2_modulo": [gen_modulo_trace(rng) for _ in range(n_per_bucket)],
        "w2_sqrt": [gen_sqrt_trace(rng) for _ in range(n_per_bucket)],
        "w2_linear_eq": [gen_linear_eq_trace(rng) for _ in range(n_per_bucket)],
        "w2_rewrite_blowup": [gen_rewrite_blowup_trace(rng) for _ in range(n_per_bucket)],
        "w2_div0": [gen_div0_trace(rng) for _ in range(n_per_bucket)],
        "w4_gcd": [gen_gcd_trace(rng) for _ in range(n_per_bucket)],
        "w4_abs": [gen_abs_trace(rng) for _ in range(n_per_bucket)],
        "w4_quadratic": [gen_quadratic_eq_trace(rng) for _ in range(n_per_bucket)],
        "w4_system2x2": [gen_system2x2_trace(rng) for _ in range(n_per_bucket)],
    }


def build_counterfactual_cases(n_cases: int = 50, seed: int = 202603) -> list[dict[str, Any]]:
    """Build Counterfactual Trace Intervention test cases.

    Each case has `(expr, prefix_steps_perturbed, original_answer, counterfactual_answer)` where
    `t0` is perturbed by `+delta` and the remaining expression uses `t0`, so a faithful model
    MUST shift its final answer to `counterfactual_answer` instead of memorizing `original_answer`.
    """
    rng = random.Random(seed)
    cases: list[dict[str, Any]] = []
    for _ in range(n_cases):
        a = rng.randint(12, 99)
        b = rng.randint(12, 99)
        c = rng.randint(5, 80)
        delta = rng.choice([-7, -3, 3, 7, 11])
        t0_true = a * b
        t0_cf = t0_true + delta
        expr = f"{a}*{b}+{c}"
        cases.append({
            "expr": expr,
            "perturbed_prefix": f"<step>t0={a}*{b}={t0_cf}",
            "original_answer": t0_true + c,
            "counterfactual_answer": t0_cf + c,
        })
    return cases


# ---------------------------------------------------------------------------
# 8. Wave 2 Unified Node-Level Verifier (`verify_v15_w2_trace`)
# ---------------------------------------------------------------------------

_SSA_ASSIGN_W2_RE = re.compile(r"^(t\d+)=(.+)=(-?\d+(?:/\d+)?|<div0>)$")
_MOD_DIV_STEP_RE = re.compile(r"^(t\d+)=(.+)/(\d+)=(-?\d+);(\d+)$")
_SQRT_STEP_RE = re.compile(r"^(t\d+)=sqrt\((.+)\)=(\d+)$")
_ABS_STEP_RE = re.compile(r"^(t\d+)=abs\((.+)\)=(\d+)$")
_GCD_FN_STEP_RE = re.compile(r"^(t\d+)=gcd\((.+),(.+)\)=(\d+)$")
_DIV_STEP_RE = re.compile(r"^(\d+)/(\d+)=(\d+);(\d+)$")
_ZQD_STEP_RE = re.compile(r"^(\d+)<(\d+)->0$")
_GCD_STEP_RE = re.compile(r"^(-?\d+)/(\d+):(\d+)->(-?\d+(?:/\d+)?)$")
_BIN_STEP_RE = re.compile(r"^(-?\d+)([+\-*])(\(?-?\d+\)?)=(-?\d+)$")
_CHECK_MOD9_RE = re.compile(r"^<check>(-?\d+)%9=(\d)$")
_CHECK_SQ_RE = re.compile(r"^<check>(\d+)\*(\d+)=(\d+)$")


def _eval_w2_rhs(rhs: str, env: dict[str, Fraction]) -> Fraction | str | None:
    """Evaluate a Wave 2 SSA RHS (`+ - * / % ^`, `t0..t31`) in exact `Fraction` (or `<div0>`)."""
    def _rep(m: re.Match[str]) -> str:
        r = m.group(1)
        if r not in env:
            raise KeyError(r)
        v = env[r]
        if v.denominator == 1:
            return f"({v.numerator})" if v.numerator < 0 else str(v.numerator)
        return f"({v.numerator}/{v.denominator})"

    try:
        sub = re.sub(r"\b(t\d+)\b", _rep, rhs)
        # Convert `^` to `**` for Python AST (matches IR v0.1 `-2^2 == -(2**2) == -4`)
        sub = sub.replace("^", "**")
        tree = ast.parse(sub, mode="eval").body
    except Exception:
        return None

    def _ev(node: ast.AST) -> Fraction:
        if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
            return Fraction(node.value, 1)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -_ev(node.operand)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.UAdd):
            return _ev(node.operand)
        if isinstance(node, ast.BinOp):
            lv, rv = _ev(node.left), _ev(node.right)
            if isinstance(node.op, ast.Add):
                return lv + rv
            if isinstance(node.op, ast.Sub):
                return lv - rv
            if isinstance(node.op, ast.Mult):
                return lv * rv
            if isinstance(node.op, ast.Div):
                if rv == 0:
                    raise ZeroDivisionError()
                return lv / rv
            if isinstance(node.op, ast.Mod):
                if rv == 0 or lv.denominator != 1 or rv.denominator != 1:
                    raise ValueError("bad mod")
                return Fraction(lv.numerator % rv.numerator, 1)
            if isinstance(node.op, ast.Pow):
                if rv.denominator != 1 or abs(rv.numerator) > 64:
                    raise ValueError("bad pow")
                if lv == 0 and rv.numerator < 0:
                    raise ZeroDivisionError()
                return lv ** rv.numerator
        raise ValueError("bad node")

    try:
        return _ev(tree)
    except ZeroDivisionError:
        return "<div0>"
    except Exception:
        return None


def verify_v15_w2_trace(
    decoded: str,
    gold: int | str | Fraction,
    *,
    reverse_cot_digits: bool = True,
) -> dict[str, Any]:
    """Verify Wave 2 `<step>` trace and `<ans>` (supports `^`, `%`, `sqrt`, `eq:`, `<check>/<retry>`, `<div0>`)."""
    text = unreverse_digits_ssa(decoded) if reverse_cot_digits else decoded
    gold_is_div0 = str(gold) == "<div0>"
    gold_q = None if gold_is_div0 else (gold if isinstance(gold, Fraction) else Fraction(gold))

    # 1. Verify <ans>
    m_ans = re.search(r"<ans>(<div0>|<uncertain>|[^<]+)", text)
    ans_ok = False
    if m_ans:
        raw_ans = m_ans.group(1).strip()
        if gold_is_div0:
            ans_ok = raw_ans == "<div0>"
        else:
            is_canon, pred_q = _parse_canonical_fraction(raw_ans)
            if is_canon and pred_q is not None and pred_q == gold_q:
                ans_ok = True

    # 2. Verify every <step>
    think_body = text.split("</think>")[0]
    raw_steps = [s.strip() for s in think_body.split("<step>")[1:]] if "<step>" in think_body else []
    env: dict[str, Fraction] = {}
    step_results: list[bool] = []
    retry_recovered = 0

    for i, st in enumerate(raw_steps):
        st_clean = st.replace(" ", "")
        ok = False
        is_retry = st_clean.startswith("<retry>")
        if is_retry:
            st_clean = st_clean[len("<retry>") :]

        if (m_c9 := _CHECK_MOD9_RE.fullmatch(st_clean)) is not None:
            v, r9 = int(m_c9.group(1)), int(m_c9.group(2))
            ok = (v % 9) == r9
        elif (m_csq := _CHECK_SQ_RE.fullmatch(st_clean)) is not None:
            a, b, c = int(m_csq.group(1)), int(m_csq.group(2)), int(m_csq.group(3))
            ok = (a == b) and (a * b == c)
        elif (m_sq := _SQRT_STEP_RE.fullmatch(st_clean)) is not None:
            rname, arg_s, root_s = m_sq.group(1), m_sq.group(2), m_sq.group(3)
            arg_val = _eval_w2_rhs(arg_s, env)
            root = int(root_s)
            if isinstance(arg_val, Fraction) and arg_val.denominator == 1 and arg_val.numerator >= 0:
                if root * root == arg_val.numerator:
                    ok = True
                    env[rname] = Fraction(root, 1)
        elif (m_abs := _ABS_STEP_RE.fullmatch(st_clean)) is not None:
            rname, arg_s, val_s = m_abs.group(1), m_abs.group(2), m_abs.group(3)
            arg_val = _eval_w2_rhs(arg_s, env)
            if isinstance(arg_val, Fraction) and abs(arg_val) == Fraction(int(val_s), 1):
                ok = True
                env[rname] = abs(arg_val)
        elif (m_gcdf := _GCD_FN_STEP_RE.fullmatch(st_clean)) is not None:
            rname, a_s, b_s, g_s = m_gcdf.group(1), m_gcdf.group(2), m_gcdf.group(3), m_gcdf.group(4)
            av = _eval_w2_rhs(a_s, env)
            bv = _eval_w2_rhs(b_s, env)
            if (
                isinstance(av, Fraction)
                and isinstance(bv, Fraction)
                and av.denominator == 1
                and bv.denominator == 1
                and math.gcd(av.numerator, bv.numerator) == int(g_s)
            ):
                ok = True
                env[rname] = Fraction(int(g_s), 1)
        elif (m_md := _MOD_DIV_STEP_RE.fullmatch(st_clean)) is not None:
            rname, lhs_s, d_s, q_s, rem_s = m_md.group(1), m_md.group(2), m_md.group(3), m_md.group(4), m_md.group(5)
            lv = _eval_w2_rhs(lhs_s, env)
            d, q, rem = int(d_s), int(q_s), int(rem_s)
            if isinstance(lv, Fraction) and lv.denominator == 1 and d > 0:
                aq, arem = divmod(lv.numerator, d)
                if aq == q and arem == rem:
                    ok = True
                    env[rname] = Fraction(q, 1)
        elif (m_ssa := _SSA_ASSIGN_W2_RE.fullmatch(st_clean)) is not None:
            rname, rhs, claimed_s = m_ssa.group(1), m_ssa.group(2), m_ssa.group(3)
            actual = _eval_w2_rhs(rhs, env)
            if claimed_s == "<div0>":
                ok = actual == "<div0>"
            else:
                is_canon, claimed_q = _parse_canonical_fraction(claimed_s)
                if is_canon and claimed_q is not None and isinstance(actual, Fraction) and claimed_q == actual:
                    ok = True
                    env[rname] = actual
                    if is_retry:
                        retry_recovered += 1
                elif claimed_q is not None:
                    env[rname] = claimed_q
        elif (m_div := _DIV_STEP_RE.fullmatch(st_clean)) is not None:
            cur, d, q, rem = int(m_div.group(1)), int(m_div.group(2)), int(m_div.group(3)), int(m_div.group(4))
            ok = d > 0 and cur // d == q and cur % d == rem
        elif (m_zqd := _ZQD_STEP_RE.fullmatch(st_clean)) is not None:
            cur, d = int(m_zqd.group(1)), int(m_zqd.group(2))
            ok = d > 0 and cur < d
        elif (m_gcd := _GCD_STEP_RE.fullmatch(st_clean)) is not None:
            num, den, g, red_s = int(m_gcd.group(1)), int(m_gcd.group(2)), int(m_gcd.group(3)), m_gcd.group(4)
            is_canon, red_q = _parse_canonical_fraction(red_s)
            ok = (
                den > 0
                and g > 1
                and num % g == 0
                and den % g == 0
                and is_canon
                and red_q is not None
                and Fraction(num, den) == red_q
            )
        elif (m_bin := _BIN_STEP_RE.fullmatch(st_clean)) is not None:
            a = int(m_bin.group(1))
            op = m_bin.group(2)
            b = int(m_bin.group(3).strip("()"))
            c_s = m_bin.group(4)
            is_canon, c_q = _parse_canonical_fraction(c_s)
            if is_canon and c_q is not None:
                if op == "+":
                    ok = Fraction(a + b, 1) == c_q
                elif op == "-":
                    ok = Fraction(a - b, 1) == c_q
                elif op == "*":
                    ok = Fraction(a * b, 1) == c_q
        step_results.append(ok)

    # Credit valid <retry> recovery: an intentionally-injected bad step immediately recovered by a valid <retry>
    # does not penalize the final trace quality when the retry succeeded.
    effective_valid = sum(1 for x in step_results if x) + retry_recovered
    n_steps = len(step_results)
    step_ratio = min(1.0, effective_valid / n_steps) if n_steps > 0 else 0.0
    all_clean = ans_ok and n_steps > 0 and step_ratio >= 1.0
    unfaithful = ans_ok and n_steps > 0 and step_ratio < 1.0
    noop_steps = sum(
        1
        for st in raw_steps
        if re.fullmatch(r"t\d+=t\d+[+\-]0=-?\d+(?:/\d+)?", st.replace(" ", ""))
        or re.fullmatch(r"t\d+=t\d+\*1=-?\d+(?:/\d+)?", st.replace(" ", ""))
    )
    reward = (0.50 if ans_ok else 0.0) + 0.35 * step_ratio + (0.15 if all_clean else 0.0)
    return {
        "ans_ok": ans_ok,
        "all_steps_valid": all_clean,
        "unfaithful": unfaithful,
        "noop_steps": noop_steps,
        "n_steps": n_steps,
        "step_results": step_results,
        "retry_recovered": retry_recovered,
        "step_valid_ratio": round(step_ratio, 4),
        "reward": round(reward, 4),
    }
