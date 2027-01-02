"""MathMind-8M-v1.5 Stage A: Compact SSA Tokenizer, r < d -> 0 traces, and 4 edge-case buckets.

Key invariants:
- Single-digit tokens (`0`..`9`) and single-token SSA registers (`t0`..`t31`).
- `reverse_digits_ssa` reverses ONLY standalone numeric literals, NEVER register indices (`t12` stays `t12`).
- `Abacus` position IDs assign `pos_id > 0` ONLY to digits `0`..`9`, and `0` to `t0..t31` and all operators/tags.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from fractions import Fraction
import math
import random
import re
from typing import Any

import torch

from src.model import compute_abacus_positions


SPECIAL_TOKENS_V15: tuple[str, ...] = (
    "<pad>",
    "<bos>",
    "<eos>",
    "<think>",
    "</think>",
    "<step>",
    "<ans>",
    "<div0>",
    "<uncertain>",
    "<check>",
    "<retry>",
    "<pause>",
)

DIGIT_TOKENS_V15: tuple[str, ...] = tuple(str(d) for d in range(10))
REG_TOKENS_V15: tuple[str, ...] = tuple(f"t{i}" for i in range(32))
VAR_TOKENS_V15: tuple[str, ...] = ("x", "y", "z")
OP_TOKENS_V15: tuple[str, ...] = (
    "+",
    "-",
    "*",
    "/",
    "%",
    "^",
    "=",
    "(",
    ")",
    ",",
    ":",
    ";",
    ".",
    "<",
    ">",
    "->",
)

VOCAB_V15: tuple[str, ...] = (
    SPECIAL_TOKENS_V15
    + DIGIT_TOKENS_V15
    + REG_TOKENS_V15
    + VAR_TOKENS_V15
    + OP_TOKENS_V15
)

# Match standalone integer digit runs, NOT register indices like t12.
_STANDALONE_DIGIT_RE = re.compile(r"(?<![A-Za-z_])\d+")


def reverse_digits_ssa(text: str) -> str:
    """Reverse standalone numeric literals (LSB-first) without touching SSA registers `t0..t31`."""
    return _STANDALONE_DIGIT_RE.sub(lambda m: m.group(0)[::-1], text)


def unreverse_digits_ssa(text: str) -> str:
    """Inverse of `reverse_digits_ssa` (involution)."""
    return reverse_digits_ssa(text)


class MathTokenizerV15:
    """Compact 73-token symbolic tokenizer for MathMind v1.5 (single-digit + atomic `t0..t31`)."""

    def __init__(self) -> None:
        self.tokens = list(VOCAB_V15)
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

        self.digit_ids = frozenset(self.stoi[d] for d in DIGIT_TOKENS_V15)
        self.reg_ids = frozenset(self.stoi[r] for r in REG_TOKENS_V15)

        multi_tokens = [
            *SPECIAL_TOKENS_V15,
            *REG_TOKENS_V15,
            "->",
        ]
        # Longest-first ensures `t12` matches before `t1`, `<think>` before `<`
        self._multi_sorted = sorted(multi_tokens, key=len, reverse=True)
        self._multi_re = re.compile(
            "|".join(re.escape(s) for s in self._multi_sorted)
        )

    @property
    def vocab_size(self) -> int:
        return len(self.tokens)

    def digit_mask_lut(self) -> torch.Tensor:
        lut = torch.zeros(self.vocab_size, dtype=torch.bool)
        for did in self.digit_ids:
            lut[did] = True
        return lut

    def encode(self, text: str) -> list[int]:
        ids: list[int] = []
        pos = 0
        n = len(text)
        while pos < n:
            m = self._multi_re.match(text, pos)
            if m is not None:
                ids.append(self.stoi[m.group(0)])
                pos = m.end()
                continue
            ch = text[pos]
            if ch in (" ", "\t", "\n", "\r"):
                pos += 1
                continue
            if ch not in self.stoi:
                raise ValueError(f"Unknown character {ch!r} in text: {text!r}")
            ids.append(self.stoi[ch])
            pos += 1
        return ids

    def decode(self, ids: list[int], skip_special: bool = False) -> str:
        special = set(SPECIAL_TOKENS_V15)
        out: list[str] = []
        for idx in ids:
            tok = self.itos.get(int(idx))
            if tok is None:
                raise ValueError(f"Invalid token id: {idx}")
            if skip_special and tok in special:
                continue
            out.append(tok)
        return "".join(out)

    def token_pos_pairs(
        self,
        text: str,
        *,
        max_pos: int = 128,
        offset: int = 0,
    ) -> list[tuple[str, int]]:
        """Return exact `(token_str, abacus_pos_id)` pairs for unit-testing positional alignment."""
        ids = self.encode(text)
        inp = torch.tensor([ids], dtype=torch.long)
        fixed_off = torch.tensor([offset], dtype=torch.long)
        abacus_pos, _ = compute_abacus_positions(
            inp,
            self.digit_mask_lut(),
            max_pos=max_pos,
            max_offset=0,
            training=False,
            fixed_offsets=fixed_off,
        )
        return [(self.itos[i], int(p)) for i, p in zip(ids, abacus_pos[0].tolist())]

    def format_prompt(self, expr: str) -> str:
        clean_expr = expr.replace(" ", "")
        return f"<bos>{clean_expr}<think>"

    def extract_answer(self, decoded: str, *, reverse_cot_digits: bool = True) -> int | None:
        m = re.search(r"<ans>([^<]+)", decoded)
        if not m:
            return None
        raw = m.group(1).strip()
        if reverse_cot_digits:
            raw = unreverse_digits_ssa(raw)
        try:
            return int(raw)
        except ValueError:
            return None

    def extract_rational_answer(self, decoded: str, *, reverse_cot_digits: bool = True) -> Fraction | None:
        """Extract exact integer or reduced rational `p/q` answer from `<ans>...`."""
        m = re.search(r"<ans>([^<]+)", decoded)
        if not m:
            return None
        raw = m.group(1).strip()
        if reverse_cot_digits:
            raw = unreverse_digits_ssa(raw)
        if re.fullmatch(r"-?\d+", raw):
            return Fraction(int(raw), 1)
        m_frac = re.fullmatch(r"(-?\d+)/(\d+)", raw)
        if m_frac:
            num, den = int(m_frac.group(1)), int(m_frac.group(2))
            if den != 0:
                return Fraction(num, den)
        return None

    def format_sample(
        self,
        expr: str,
        steps: list[str],
        answer: int | str,
        *,
        reverse_cot_digits: bool = True,
    ) -> str:
        clean_expr = expr.replace(" ", "")
        ans_str = str(answer)
        if reverse_cot_digits:
            proc_steps = [reverse_digits_ssa(s.replace(" ", "")) for s in steps]
            proc_ans = reverse_digits_ssa(ans_str)
        else:
            proc_steps = [s.replace(" ", "") for s in steps]
            proc_ans = ans_str
        step_block = "".join(f"<step>{s}" for s in proc_steps)
        return f"<bos>{clean_expr}<think>{step_block}</think><ans>{proc_ans}<eos>"


def div_scratchpad_steps(dividend: int, divisor: int) -> list[str]:
    """Emit explicit long-division steps including `r<d->0` for zero quotient digits.

    Works on exact integer division (`dividend % divisor == 0`, `divisor != 0`).
    """
    if divisor == 0:
        raise ZeroDivisionError("division by zero")
    if dividend % divisor != 0:
        raise ValueError(f"Non-exact division: {dividend} / {divisor}")

    a = abs(dividend)
    d = abs(divisor)
    if a == 0:
        return ["0/d->0"]

    digits = [int(ch) for ch in str(a)]
    steps: list[str] = []
    rem = 0
    started = False
    for dig in digits:
        cur = rem * 10 + dig
        if cur < d:
            if started:
                # Explicit quotient-zero rule: fixes v1's zero_quotient_div=10%
                steps.append(f"{cur}<{d}->0")
            rem = cur
        else:
            q = cur // d
            rem = cur % d
            steps.append(f"{cur}/{d}={q};{rem}")
            started = True
    return steps


def mul_scratchpad_steps(a: int, b: int) -> list[str]:
    """Emit schoolbook partial-product steps for multi-digit exact integer multiplication."""
    x = abs(a)
    y = abs(b)
    if x < 10 or y < 10:
        return []
    # Put the number with fewer digits as the multiplier for shorter traces.
    if len(str(x)) < len(str(y)):
        x, y = y, x
    steps: list[str] = []
    acc = 0
    place = 1
    rem = y
    while rem > 0:
        d = rem % 10
        rem //= 10
        if d != 0:
            term = d * place
            prod = x * term
            steps.append(f"{x}*{term}={prod}")
            if acc > 0:
                steps.append(f"{acc}+{prod}={acc + prod}")
            acc += prod
        place *= 10
    return steps


@dataclass
class SSATrace:
    expr: str
    steps: list[str]
    answer: int | str
    num_regs: int
    has_zero_quotient_step: bool = False


def expr_to_ssa_trace(
    expr: str,
    *,
    include_div_scratch: bool = True,
    include_mul_scratch: bool = True,
) -> SSATrace:
    """Compile an exact integer arithmetic expression into an SSA trace with `r<d->0` steps."""
    tree = ast.parse(expr, mode="eval").body
    steps: list[str] = []
    reg_idx = 0
    has_zqd = False

    def _emit(node: ast.AST) -> tuple[str, int]:
        nonlocal reg_idx, has_zqd
        if isinstance(node, ast.Constant) and isinstance(node.value, int):
            return str(node.value), int(node.value)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            sub_tok, sub_val = _emit(node.operand)
            val = -sub_val
            if sub_tok.startswith("t"):
                rname = f"t{reg_idx}"
                reg_idx += 1
                steps.append(f"{rname}=-{sub_tok}={val}")
                return rname, val
            return str(val), val
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.UAdd):
            return _emit(node.operand)
        if isinstance(node, ast.BinOp):
            ltok, lval = _emit(node.left)
            rtok, rval = _emit(node.right)
            if isinstance(node.op, ast.Add):
                op_s, val = "+", lval + rval
            elif isinstance(node.op, ast.Sub):
                op_s, val = "-", lval - rval
            elif isinstance(node.op, ast.Mult):
                op_s, val = "*", lval * rval
                if include_mul_scratch and abs(lval) >= 10 and abs(rval) >= 10:
                    steps.extend(mul_scratchpad_steps(lval, rval))
            elif isinstance(node.op, ast.Div):
                if rval == 0:
                    raise ZeroDivisionError("division by zero")
                if lval % rval != 0:
                    raise ValueError(f"Non-exact division {lval}/{rval}")
                op_s, val = "/", lval // rval
                if include_div_scratch and abs(lval) >= abs(rval) * 10:
                    d_steps = div_scratchpad_steps(lval, rval)
                    if any("->0" in ds for ds in d_steps):
                        has_zqd = True
                    steps.extend(d_steps)
            else:
                raise ValueError(f"Unsupported op: {type(node.op).__name__}")

            if reg_idx >= 32:
                raise ValueError("Exceeded 32 SSA registers")
            rname = f"t{reg_idx}"
            reg_idx += 1
            rhs_r = f"({rtok})" if rtok.startswith("-") else rtok
            steps.append(f"{rname}={ltok}{op_s}{rhs_r}={val}")
            return rname, val
        raise ValueError(f"Unsupported AST node: {type(node).__name__}")

    _, final_val = _emit(tree)
    return SSATrace(
        expr=expr,
        steps=steps,
        answer=final_val,
        num_regs=reg_idx,
        has_zero_quotient_step=has_zqd,
    )


def build_v15_edge_suite(n_per_bucket: int = 50, seed: int = 2026) -> dict[str, list[SSATrace]]:
    """Generate the 4 Stage-A SSA/LSB-first edge-case buckets + zero_quotient_div."""
    rng = random.Random(seed)
    buckets: dict[str, list[SSATrace]] = {
        "sign_binding": [],
        "high_live_range": [],
        "asymmetric_alignment": [],
        "leading_zero_ghosting": [],
        "zero_quotient_div": [],
    }

    # 1. Sign-Binding: negative intermediate registers used in subtraction/multiplication
    for _ in range(n_per_bucket):
        a = rng.randint(5, 40)
        b = a + rng.randint(10, 90)  # a - b < 0
        c = rng.randint(10, 120)
        k = rng.randint(2, 9)
        expr = f"({c} - ({a} - {b})) + (({a} - {b}) * {k})"
        buckets["sign_binding"].append(expr_to_ssa_trace(expr))

    # 2. High Live-Range: t0 defined first, referenced after 8-10 unrelated ops
    for _ in range(n_per_bucket):
        a0, b0 = rng.randint(10, 99), rng.randint(10, 99)
        # Right-heavy chain forces t0 to stay live across many intermediate registers
        chain = f"({rng.randint(2, 9)} * {rng.randint(2, 9)})"
        for _step in range(8):
            op = rng.choice(("+", "-"))
            chain = f"({chain} {op} {rng.randint(10, 99)})"
        expr = f"({a0} + {b0}) + {chain}"
        buckets["high_live_range"].append(expr_to_ssa_trace(expr))

    # 3. Asymmetric Alignment: 6-digit +/- 1-digit crossing 10^k carry/borrow boundary
    for _ in range(n_per_bucket):
        k_pow = rng.choice((100000, 200000, 500000, 900000, 1000000))
        small = rng.randint(1, 9)
        if rng.random() < 0.5:
            big = k_pow - rng.randint(1, small)
            expr = f"{big} + {small}"
        else:
            big = k_pow + rng.randint(0, small - 1)
            expr = f"{big} - {small}"
        buckets["asymmetric_alignment"].append(expr_to_ssa_trace(expr))

    # 4. Leading-Zero Ghosting: 5-6 digit near-equal subtraction cancelling top digits
    for _ in range(n_per_bucket):
        base = rng.randint(10000, 999990)
        delta = rng.randint(1, 9)
        expr = f"{base + delta} - {base}"
        buckets["leading_zero_ghosting"].append(expr_to_ssa_trace(expr))

    # 5. Zero-Quotient Division: exact divisions with internal 0s in quotient (r < d -> 0)
    for _ in range(n_per_bucket):
        d = rng.randint(2, 19)
        # Construct quotient guaranteed to contain internal zeros, e.g. 30405 or 1002
        q_digits = [
            str(rng.randint(1, 9)),
            "0",
            str(rng.choice((0, rng.randint(1, 9)))),
            str(rng.randint(1, 9)),
        ]
        q = int("".join(q_digits))
        expr = f"{q * d} / {d}"
        buckets["zero_quotient_div"].append(expr_to_ssa_trace(expr))

    return buckets


def _gen_standard_expr(rng: random.Random) -> str:
    """Generate a varied exact integer arithmetic expression for Stage-A training/eval."""
    kind = rng.random()
    if kind < 0.22:
        # 2-4 digit add/sub
        a = rng.randint(10, 9999)
        b = rng.randint(10, 9999)
        op = rng.choice(("+", "-"))
        return f"{a} {op} {b}"
    if kind < 0.42:
        # 1-3 digit mul
        a = rng.randint(2, 999)
        b = rng.randint(2, 99) if a > 99 else rng.randint(2, 999)
        return f"{a} * {b}"
    if kind < 0.60:
        # exact division
        d = rng.randint(2, 25)
        q = rng.randint(2, 999)
        return f"{q * d} / {d}"
    if kind < 0.80:
        # 2-op mixed precedence
        a = rng.randint(2, 99)
        b = rng.randint(2, 50)
        c = rng.randint(2, 99)
        op1 = rng.choice(("+", "-", "*"))
        op2 = rng.choice(("+", "-"))
        return f"({a} {op1} {b}) {op2} {c}"
    # 3-op chain including exact div or mul
    d = rng.randint(2, 12)
    q = rng.randint(2, 120)
    a = rng.randint(2, 60)
    b = rng.randint(2, 40)
    op = rng.choice(("+", "-"))
    return f"({q * d} / {d}) {op} ({a} * {b})"


def sample_v15_train_trace(rng: random.Random, bucket: str) -> SSATrace:
    """Sample a single SSA trace for the specified training bucket."""
    if bucket == "standard":
        return expr_to_ssa_trace(_gen_standard_expr(rng))
    if bucket == "sign_binding":
        a = rng.randint(3, 80)
        b = a + rng.randint(5, 150)
        c = rng.randint(5, 200)
        k = rng.randint(2, 12)
        if rng.random() < 0.5:
            expr = f"({c} - ({a} - {b})) + (({a} - {b}) * {k})"
        else:
            expr = f"({a} - {b}) * {k} - ({a} - {b})"
        return expr_to_ssa_trace(expr)
    if bucket == "high_live_range":
        a0, b0 = rng.randint(5, 199), rng.randint(5, 199)
        n_mid = rng.randint(6, 10)
        chain = f"({rng.randint(2, 9)} * {rng.randint(2, 9)})"
        for _ in range(n_mid):
            op = rng.choice(("+", "-"))
            chain = f"({chain} {op} {rng.randint(5, 99)})"
        expr = f"({a0} + {b0}) + {chain}"
        return expr_to_ssa_trace(expr)
    if bucket == "asymmetric_alignment":
        k_pow = rng.choice((1000, 10000, 100000, 200000, 500000, 900000, 1000000))
        small = rng.randint(1, 9)
        if rng.random() < 0.5:
            big = k_pow - rng.randint(1, small)
            expr = f"{big} + {small}"
        else:
            big = k_pow + rng.randint(0, small - 1)
            expr = f"{big} - {small}"
        return expr_to_ssa_trace(expr)
    if bucket == "leading_zero_ghosting":
        base = rng.randint(1000, 999990)
        delta = rng.randint(1, 99)
        if rng.random() < 0.5:
            expr = f"{base + delta} - {base}"
        else:
            expr = f"{base} - {base + delta}"
        return expr_to_ssa_trace(expr)
    if bucket == "zero_quotient_div":
        d = rng.randint(2, 25)
        n_dig = rng.choice((3, 4, 5))
        q_digits = [str(rng.randint(1, 9))]
        # Guarantee at least one internal zero
        zero_pos = rng.randint(1, n_dig - 2)
        for i in range(1, n_dig):
            if i == zero_pos:
                q_digits.append("0")
            else:
                q_digits.append(str(rng.choice((0, rng.randint(1, 9)))) if i < n_dig - 1 else str(rng.randint(1, 9)))
        q = int("".join(q_digits))
        expr = f"{q * d} / {d}"
        return expr_to_ssa_trace(expr)
    raise ValueError(f"Unknown v15 bucket: {bucket}")


def build_v15_standard_suite(n: int = 100, seed: int = 2027) -> list[SSATrace]:
    """Generate a deterministic standard multi-step arithmetic evaluation suite."""
    rng = random.Random(seed)
    return [expr_to_ssa_trace(_gen_standard_expr(rng)) for _ in range(n)]


def _gen_logic_law_expr(rng: random.Random) -> str:
    """Phase 1 Logic-First Laws & Invariants (zero-collapse, sign laws, cancellation, carry dominoes)."""
    kind = rng.random()
    if kind < 0.20:
        # Zero-collapse: (a * b) * 0, (a - a) * b, 0 / d
        a, b = rng.randint(10, 9999), rng.randint(10, 999)
        sub = rng.random()
        if sub < 0.4:
            return f"({a} * {b}) * 0"
        if sub < 0.75:
            return f"({a} - {a}) * {b}"
        d = rng.randint(2, 99)
        return f"0 / {d}"
    if kind < 0.45:
        # Sign laws: -(-a), a - (-b), (-a) * (-b), a + (-a)
        a, b = rng.randint(1, 9999), rng.randint(1, 9999)
        sub = rng.random()
        if sub < 0.25:
            return f"-(-{a})"
        if sub < 0.55:
            return f"{a} - (-{b})"
        if sub < 0.80:
            x, y = rng.randint(2, 99), rng.randint(2, 99)
            return f"(-{x}) * (-{y})"
        return f"{a} + (-{a})"
    if kind < 0.75:
        # Cancellation invariants: (a * b) - (a * b) + c, (a + b) - a
        a, b, c = rng.randint(10, 999), rng.randint(2, 99), rng.randint(-999, 999)
        if rng.random() < 0.5:
            return f"({a} * {b}) - ({a} * {b}) + ({c})"
        return f"({a} + {b}) - {a}"
    # Carry dominoes: 999999 + k, 1000000 - k, (10^k - 1) + 1
    k_pow = rng.choice((1000, 10000, 100000, 1000000))
    if rng.random() < 0.5:
        return f"{k_pow - 1} + {rng.randint(1, 9)}"
    return f"{k_pow} - {rng.randint(1, 9)}"


def sample_v15_a2_trace(rng: random.Random, bucket: str) -> SSATrace:
    """Full Stage-A2 curriculum: arbitrary AST trees + logic laws + all 5 edge-case buckets."""
    from src.data import DifficultySpec, STRESS_SIGNS_SPEC, generate_problem

    if bucket == "ast_general":
        spec = DifficultySpec(
            name="a2_general",
            min_ops=1,
            max_ops=6,
            min_digits=1,
            max_digits=4,
            allow_negative=True,
            neg_prob=0.35,
        )
        expr, _, _ = generate_problem(rng, spec)
        return expr_to_ssa_trace(expr)
    if bucket == "ast_stress_signs":
        expr, _, _ = generate_problem(rng, STRESS_SIGNS_SPEC)
        return expr_to_ssa_trace(expr)
    if bucket == "ast_hard_long":
        spec = DifficultySpec(
            name="a2_hard_long",
            min_ops=5,
            max_ops=10,
            min_digits=1,
            max_digits=4,
            allow_negative=True,
            neg_prob=0.35,
        )
        expr, _, _ = generate_problem(rng, spec)
        return expr_to_ssa_trace(expr)
    if bucket == "ast_hard_digits":
        spec = DifficultySpec(
            name="a2_hard_digits",
            min_ops=1,
            max_ops=4,
            min_digits=4,
            max_digits=6,
            allow_negative=True,
            neg_prob=0.30,
            max_abs_result=1_000_000_000,
        )
        expr, _, _ = generate_problem(rng, spec)
        return expr_to_ssa_trace(expr)
    if bucket == "logic_laws":
        return expr_to_ssa_trace(_gen_logic_law_expr(rng))
    return sample_v15_train_trace(rng, bucket)


def _fmt_frac(v: Fraction) -> str:
    return str(v.numerator) if v.denominator == 1 else f"{v.numerator}/{v.denominator}"


def expr_to_rational_ssa_trace(
    expr: str,
    *,
    include_div_scratch: bool = True,
    include_mul_scratch: bool = True,
) -> SSATrace:
    """Compile an exact integer OR rational (`p/q`) arithmetic expression into a Stage-B SSA trace.

    For pure-integer expressions with exact divisions, emits identical steps to `expr_to_ssa_trace`.
    For non-exact divisions or fraction operations, emits compact cross-multiply and `:gcd->` reduction steps
    using strictly existing `VOCAB_V15` tokens.
    """
    tree = ast.parse(expr, mode="eval").body
    steps: list[str] = []
    reg_idx = 0
    has_zqd = False

    def _emit_mul_if_needed(a: int, b: int) -> None:
        if include_mul_scratch and abs(a) >= 10 and abs(b) >= 10:
            steps.extend(mul_scratchpad_steps(a, b))

    def _emit(node: ast.AST) -> tuple[str, Fraction]:
        nonlocal reg_idx, has_zqd
        if isinstance(node, ast.Constant) and isinstance(node.value, int):
            v = Fraction(int(node.value), 1)
            return str(node.value), v
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            sub_tok, sub_val = _emit(node.operand)
            val = -sub_val
            if sub_tok.startswith("t"):
                if reg_idx >= 32:
                    raise ValueError("Exceeded 32 SSA registers")
                rname = f"t{reg_idx}"
                reg_idx += 1
                steps.append(f"{rname}=-{sub_tok}={_fmt_frac(val)}")
                return rname, val
            return _fmt_frac(val), val
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.UAdd):
            return _emit(node.operand)
        if isinstance(node, ast.BinOp):
            ltok, lval = _emit(node.left)
            rtok, rval = _emit(node.right)
            both_int = lval.denominator == 1 and rval.denominator == 1

            if isinstance(node.op, ast.Add):
                op_s = "+"
                val = lval + rval
                if not both_int:
                    n1, d1 = lval.numerator, lval.denominator
                    n2, d2 = rval.numerator, rval.denominator
                    if d1 == d2:
                        raw_num, raw_den = n1 + n2, d1
                    else:
                        p1, p2, raw_den = n1 * d2, n2 * d1, d1 * d2
                        _emit_mul_if_needed(n1, d2)
                        steps.append(f"{n1}*{d2}={p1}")
                        _emit_mul_if_needed(n2, d1)
                        steps.append(f"{n2}*{d1}={p2}")
                        _emit_mul_if_needed(d1, d2)
                        steps.append(f"{d1}*{d2}={raw_den}")
                        raw_num = p1 + p2
                    g = math.gcd(abs(raw_num), raw_den)
                    if g > 1:
                        steps.append(f"{raw_num}/{raw_den}:{g}->{_fmt_frac(val)}")
            elif isinstance(node.op, ast.Sub):
                op_s = "-"
                val = lval - rval
                if not both_int:
                    n1, d1 = lval.numerator, lval.denominator
                    n2, d2 = rval.numerator, rval.denominator
                    if d1 == d2:
                        raw_num, raw_den = n1 - n2, d1
                    else:
                        p1, p2, raw_den = n1 * d2, n2 * d1, d1 * d2
                        _emit_mul_if_needed(n1, d2)
                        steps.append(f"{n1}*{d2}={p1}")
                        _emit_mul_if_needed(n2, d1)
                        steps.append(f"{n2}*{d1}={p2}")
                        _emit_mul_if_needed(d1, d2)
                        steps.append(f"{d1}*{d2}={raw_den}")
                        raw_num = p1 - p2
                    g = math.gcd(abs(raw_num), raw_den)
                    if g > 1:
                        steps.append(f"{raw_num}/{raw_den}:{g}->{_fmt_frac(val)}")
            elif isinstance(node.op, ast.Mult):
                op_s = "*"
                val = lval * rval
                if both_int:
                    _emit_mul_if_needed(lval.numerator, rval.numerator)
                else:
                    n1, d1 = lval.numerator, lval.denominator
                    n2, d2 = rval.numerator, rval.denominator
                    raw_num, raw_den = n1 * n2, d1 * d2
                    _emit_mul_if_needed(n1, n2)
                    steps.append(f"{n1}*{n2}={raw_num}")
                    _emit_mul_if_needed(d1, d2)
                    steps.append(f"{d1}*{d2}={raw_den}")
                    g = math.gcd(abs(raw_num), raw_den)
                    if g > 1:
                        steps.append(f"{raw_num}/{raw_den}:{g}->{_fmt_frac(val)}")
            elif isinstance(node.op, ast.Div):
                if rval == 0:
                    raise ZeroDivisionError("division by zero")
                op_s = "/"
                val = lval / rval
                if both_int and lval.numerator % rval.numerator == 0:
                    li, ri = lval.numerator, rval.numerator
                    if include_div_scratch and abs(li) >= abs(ri) * 10:
                        d_steps = div_scratchpad_steps(li, ri)
                        if any("->0" in ds for ds in d_steps):
                            has_zqd = True
                        steps.extend(d_steps)
                elif both_int:
                    li, ri = lval.numerator, rval.numerator
                    if ri < 0:
                        li, ri = -li, -ri
                    g = math.gcd(abs(li), ri)
                    if g > 1:
                        steps.append(f"{li}/{ri}:{g}->{_fmt_frac(val)}")
                else:
                    n1, d1 = lval.numerator, lval.denominator
                    n2, d2 = rval.numerator, rval.denominator
                    raw_num, raw_den = n1 * d2, d1 * n2
                    if raw_den < 0:
                        raw_num, raw_den = -raw_num, -raw_den
                    _emit_mul_if_needed(n1, d2)
                    steps.append(f"{n1}*{d2}={n1 * d2}")
                    _emit_mul_if_needed(d1, n2)
                    steps.append(f"{d1}*{n2}={d1 * n2}")
                    g = math.gcd(abs(raw_num), raw_den)
                    if g > 1:
                        steps.append(f"{raw_num}/{raw_den}:{g}->{_fmt_frac(val)}")
            else:
                raise ValueError(f"Unsupported op: {type(node.op).__name__}")

            if reg_idx >= 32:
                raise ValueError("Exceeded 32 SSA registers")
            rname = f"t{reg_idx}"
            reg_idx += 1
            rhs_r = f"({rtok})" if rtok.startswith("-") else rtok
            steps.append(f"{rname}={ltok}{op_s}{rhs_r}={_fmt_frac(val)}")
            return rname, val
        raise ValueError(f"Unsupported AST node: {type(node.op).__name__ if hasattr(node, 'op') else type(node).__name__}")

    _, final_val = _emit(tree)
    ans: int | str = final_val.numerator if final_val.denominator == 1 else f"{final_val.numerator}/{final_val.denominator}"
    return SSATrace(
        expr=expr,
        steps=steps,
        answer=ans,
        num_regs=reg_idx,
        has_zero_quotient_step=has_zqd,
    )


def _gen_round_hundreds_percent_expr(rng: random.Random) -> str:
    """Generate round-hundreds, powers-of-10, and `A * P / 100` expressions (targets Step-6 CORE_ERR)."""
    kind = rng.random()
    if kind < 0.35:
        base = rng.choice((10, 20, 25, 40, 50, 80, 90, 100, 120, 150, 200, 250, 300, 400, 500, 1000, 2000, 5000, 10000, 30000))
        pct = rng.choice((5, 10, 12, 15, 20, 25, 30, 35, 40, 50, 60, 70, 75, 80))
        if rng.random() < 0.5:
            return f"{base} * {pct} / 100"
        op = rng.choice(("+", "-"))
        return f"{base} {op} ({base} * {pct} / 100)"
    if kind < 0.65:
        # Close subtraction across round hundreds/thousands (e.g. 1200 - 1000, 114 - 110, 171 - 164)
        if rng.random() < 0.5:
            hi = rng.choice((100, 200, 500, 1000, 2000, 5000, 10000))
            delta = rng.randint(1, min(400, hi - 1))
            return f"{hi + delta} - {hi}"
        b = rng.randint(100, 9999)
        diff = rng.randint(1, 19)
        return f"{b + diff} - {b}"
    if kind < 0.85:
        # Power-of-10 multiplications (e.g. 10 * 100 * 4, 20 * 500)
        p1 = rng.choice((10, 20, 30, 50, 100, 200, 500, 1000))
        p2 = rng.choice((10, 100, 1000))
        k = rng.randint(2, 9)
        return f"{p1} * {p2} * {k}"
    # Remainder from round total (e.g. 1000 - (300 + 150 + 250))
    total = rng.choice((100, 200, 500, 1000, 2000, 5000))
    p1 = rng.randint(1, total // 4)
    p2 = rng.randint(1, total // 4)
    p3 = rng.randint(1, total // 4)
    return f"{total} - ({p1} + {p2} + {p3})"


def _gen_rational_fraction_expr(rng: random.Random) -> str:
    """Generate 1-4 op exact rational fraction expressions (targets non_exact_div UNSUPPORTED_STAGE_A)."""
    def _atom() -> str:
        if rng.random() < 0.65:
            d = rng.choice((2, 3, 4, 5, 6, 8, 9, 10, 12, 15, 20, 25, 100))
            n = rng.randint(1, d * 3)
            if rng.random() < 0.2:
                return f"(-{n}/{d})"
            return f"({n}/{d})"
        v = rng.randint(1, 50)
        return f"(-{v})" if rng.random() < 0.2 else str(v)

    kind = rng.random()
    if kind < 0.25:
        # Single non-exact division or reduction
        d = rng.randint(2, 60)
        n = rng.randint(1, 500)
        if rng.random() < 0.2:
            n = -n
        return f"{n} / {d}"
    if kind < 0.65:
        op = rng.choice(("+", "-", "*", "/"))
        a, b = _atom(), _atom()
        return f"{a} {op} {b}"
    # 3-atom chain
    op1 = rng.choice(("+", "-", "*"))
    op2 = rng.choice(("+", "-", "*", "/"))
    return f"({_atom()} {op1} {_atom()}) {op2} {_atom()}"


def build_v15_stage_b_suite(n_per_bucket: int = 50, seed: int = 9001) -> dict[str, list[SSATrace]]:
    """Held-out Stage-B evaluation suite (rational fractions + round-hundreds/percent)."""
    rng = random.Random(seed)
    suite: dict[str, list[SSATrace]] = {
        "rational_fractions": [],
        "round_hundreds_percent": [],
    }
    for bname, gen_fn in (
        ("rational_fractions", _gen_rational_fraction_expr),
        ("round_hundreds_percent", _gen_round_hundreds_percent_expr),
    ):
        while len(suite[bname]) < n_per_bucket:
            try:
                tr = expr_to_rational_ssa_trace(gen_fn(rng))
                if tr.num_regs <= 24:
                    suite[bname].append(tr)
            except Exception:
                continue
    return suite


def _gen_gsm8k_core_fix_expr(rng: random.Random) -> str:
    """Target the 3 empirical E2E CORE_ERR families:
    1) 2-3 digit exact division `ab / d` (e.g. `38 / 2`, `56 / 2`) where first digit leaves remainder.
    2) Percent/fraction multipliers `N * (1 ± p/100)`, `N / (1 ± p/100)`, `N * (1 - p/q)`.
    3) Large-integer division/multiplication by fractions `N / (p/q)`, `N * (p/q)` and weighted sums.
    """
    kind = rng.random()
    if kind < 0.35:
        # 2-3 digit exact division (single op or 2-step `(a - b) / d`)
        d = rng.randint(2, 12)
        q = rng.randint(10, 99)
        a = q * d
        if rng.random() < 0.55:
            return f"{a} / {d}"
        b = rng.randint(5, 80)
        if rng.random() < 0.5:
            return f"({a + b} - {b}) / {d}"
        return f"({a - b} + {b}) / {d}"
    if kind < 0.70:
        # Percent & fraction complement multipliers: N * (1 ± p/100), N / (1 ± p/100), N * (1 - p/q)
        base = rng.choice((20, 24, 25, 40, 48, 50, 60, 80, 90, 100, 120, 150, 160, 192, 200, 240, 250, 300, 360, 400, 450, 500, 600, 800, 1000, 1200))
        if rng.random() < 0.65:
            pct = rng.choice((5, 10, 15, 20, 25, 30, 40, 50, 60, 75, 80))
            sign = rng.choice(("+", "-"))
            op = rng.choice(("*", "/"))
            return f"{base} {op} (1 {sign} {pct} / 100)"
        den = rng.choice((3, 4, 5, 6, 8, 10))
        num = rng.randint(1, den - 1)
        sign = rng.choice(("+", "-"))
        return f"{base} * (1 {sign} {num} / {den})"
    # Large-integer division/multiplication by fractions: N / (p/q), N * (p/q), or 2-term sum
    def _frac() -> str:
        den = rng.choice((2, 3, 4, 5, 6, 8, 10, 12, 20, 25))
        num = rng.randint(1, den * 2)
        return f"({num}/{den})"

    if rng.random() < 0.6:
        n = rng.choice((10, 12, 20, 24, 30, 40, 50, 60, 80, 100, 120, 150, 200, 240, 300, 400, 500, 600, 1000, 1200))
        op = rng.choice(("/", "*"))
        return f"{n} {op} {_frac()}"
    a = rng.randint(2, 50)
    b = rng.randint(2, 50)
    op = rng.choice(("+", "-"))
    return f"({a} * {_frac()}) {op} ({b} * {_frac()})"


def sample_v15_b_trace(rng: random.Random, bucket: str) -> SSATrace:
    """Full Stage-B curriculum: Stage A2 + restored leading_zero_ghosting + fractions + ops up to 16."""
    from src.data import DifficultySpec, generate_problem

    if bucket == "gsm8k_core_fix":
        return expr_to_rational_ssa_trace(_gen_gsm8k_core_fix_expr(rng))
    if bucket == "rational_fractions":
        return expr_to_rational_ssa_trace(_gen_rational_fraction_expr(rng))
    if bucket == "round_hundreds_percent":
        return expr_to_rational_ssa_trace(_gen_round_hundreds_percent_expr(rng))
    if bucket == "ast_hard_long_b":
        spec = DifficultySpec(
            name="b_hard_long",
            min_ops=6,
            max_ops=16,
            min_digits=1,
            max_digits=4,
            allow_negative=True,
            neg_prob=0.35,
        )
        expr, _, _ = generate_problem(rng, spec)
        return expr_to_ssa_trace(expr)
    return sample_v15_a2_trace(rng, bucket)


_CANON_INT_RE = re.compile(r"^-?(?:0|[1-9]\d*)$")
_CANON_FRAC_RE = re.compile(r"^(-?(?:0|[1-9]\d*))/([1-9]\d*)$")
_SSA_ASSIGN_RE = re.compile(r"^(t\d+)=(.+)=(-?\d+(?:/\d+)?)$")
_DIV_STEP_RE = re.compile(r"^(\d+)/(\d+)=(\d+);(\d+)$")
_ZQD_STEP_RE = re.compile(r"^(\d+)<(\d+)->0$")
_GCD_STEP_RE = re.compile(r"^(-?\d+)/(\d+):(\d+)->(-?\d+(?:/\d+)?)$")
_BIN_STEP_RE = re.compile(r"^(-?\d+)([+\-*])(\(?-?\d+\)?)=(-?\d+)$")


def _parse_canonical_fraction(s: str) -> tuple[bool, Fraction | None]:
    """Parse `s` into a Fraction and report whether `s` is strictly canonical (no leading zeros, no `/1`, reduced)."""
    s = s.strip()
    if _CANON_INT_RE.fullmatch(s):
        return True, Fraction(int(s), 1)
    m_f = _CANON_FRAC_RE.fullmatch(s)
    if m_f:
        num, den = int(m_f.group(1)), int(m_f.group(2))
        if den > 1 and math.gcd(abs(num), den) == 1:
            return True, Fraction(num, den)
        return False, Fraction(num, den)
    # Non-canonical numeric (e.g. `-00000`, `04`, `5/1`, `40/5`)
    if re.fullmatch(r"-?\d+", s):
        return False, Fraction(int(s), 1)
    m_raw = re.fullmatch(r"(-?\d+)/(\d+)", s)
    if m_raw and int(m_raw.group(2)) != 0:
        return False, Fraction(int(m_raw.group(1)), int(m_raw.group(2)))
    return False, None


def _eval_ssa_rhs(rhs: str, env: dict[str, Fraction]) -> Fraction | None:
    """Evaluate an SSA step RHS with `t0..t31` register substitution in exact `Fraction`."""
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
        raise ValueError("bad node")

    try:
        return _ev(tree)
    except Exception:
        return None


def verify_v15_ssa_trace(
    decoded: str,
    gold: int | str | Fraction,
    *,
    reverse_cot_digits: bool = True,
) -> dict[str, Any]:
    """Verify every `<step>` and `<ans>` of a MathMind-v1.5 rollout for dense node-level Dr. GRPO reward.

    Returns:
      - `ans_ok`: exact match to `gold` AND strictly canonical (no leading zeros, no `/1`, reduced)
      - `step_results`: list[bool] for each `<step>` segment in `<think>`
      - `step_valid_ratio`: fraction of valid steps in `[0.0, 1.0]`
      - `reward`: dense scalar in `[0.0, 1.0]` (`0.50*ans_ok + 0.35*step_valid_ratio + 0.15*em`)
    """
    gold_q = gold if isinstance(gold, Fraction) else Fraction(gold)
    text = unreverse_digits_ssa(decoded) if reverse_cot_digits else decoded

    # 1. Check <ans> with strict canonicality
    m_ans = re.search(r"<ans>([^<]+)", text)
    ans_ok = False
    if m_ans:
        raw_ans = m_ans.group(1).strip()
        is_canon, pred_q = _parse_canonical_fraction(raw_ans)
        if is_canon and pred_q is not None and pred_q == gold_q:
            ans_ok = True

    # 2. Extract <step> segments inside think block
    think_body = text.split("</think>")[0]
    raw_steps = [s.strip() for s in think_body.split("<step>")[1:]] if "<step>" in think_body else []
    env: dict[str, Fraction] = {}
    step_results: list[bool] = []

    for st in raw_steps:
        st_clean = st.replace(" ", "")
        ok = False
        m_ssa = _SSA_ASSIGN_RE.fullmatch(st_clean)
        if m_ssa:
            rname, rhs, claimed_s = m_ssa.group(1), m_ssa.group(2), m_ssa.group(3)
            is_canon, claimed_q = _parse_canonical_fraction(claimed_s)
            actual_q = _eval_ssa_rhs(rhs, env)
            if is_canon and claimed_q is not None and actual_q is not None and claimed_q == actual_q:
                ok = True
                env[rname] = actual_q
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

    n_steps = len(step_results)
    n_valid = sum(1 for x in step_results if x)
    step_ratio = (n_valid / n_steps) if n_steps > 0 else 0.0
    all_clean = ans_ok and n_steps > 0 and n_valid == n_steps
    reward = (0.50 if ans_ok else 0.0) + 0.35 * step_ratio + (0.15 if all_clean else 0.0)
    return {
        "ans_ok": ans_ok,
        "all_steps_valid": all_clean,
        "step_results": step_results,
        "step_valid_ratio": round(step_ratio, 4),
        "reward": round(reward, 4),
    }
