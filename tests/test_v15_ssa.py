"""Unit tests for MathMind-8M-v1.5 Stage A (`src/v15_ssa.py`):
- Atomic `t0..t31` tokenization & LSB-first `reverse_digits_ssa`
- Exact `(token, pos_id)` Abacus positional alignment
- `r < d -> 0` zero-quotient division scratchpads
- All 4 Stage-A edge-case buckets + zero_quotient_div
"""

from __future__ import annotations

from src.v15_ssa import (
    MathTokenizerV15,
    build_v15_edge_suite,
    div_scratchpad_steps,
    expr_to_ssa_trace,
    reverse_digits_ssa,
    unreverse_digits_ssa,
)


def test_reverse_digits_ssa_preserves_registers():
    s = "t12=t0+12345-t31"
    rev = reverse_digits_ssa(s)
    assert rev == "t12=t0+54321-t31"
    assert unreverse_digits_ssa(rev) == s


def test_token_pos_pairs_exact_abacus_alignment():
    tok = MathTokenizerV15()
    assert 64 <= tok.vocab_size <= 96

    # Encode an SSA step with LSB-first digits and multi-digit register t12
    sample = "<step>t12=4321+t0=987"
    pairs = tok.token_pos_pairs(sample, offset=0)

    expected = [
        ("<step>", 0),
        ("t12", 0),  # Atomic register MUST NOT receive Abacus digit pos_id!
        ("=", 0),
        ("4", 1),
        ("3", 2),
        ("2", 3),
        ("1", 4),
        ("+", 0),
        ("t0", 0),
        ("=", 0),
        ("9", 1),
        ("8", 2),
        ("7", 3),
    ]
    assert pairs == expected

    # With Abacus offset=10, digits shift by +10 while t12/ops stay at 0
    pairs_off = tok.token_pos_pairs(sample, offset=10)
    assert pairs_off[1] == ("t12", 0)
    assert pairs_off[3:7] == [("4", 11), ("3", 12), ("2", 13), ("1", 14)]
    assert pairs_off[8] == ("t0", 0)
    assert pairs_off[10:13] == [("9", 11), ("8", 12), ("7", 13)]


def test_div_scratchpad_emits_zero_quotient_rule():
    # 4008 / 4 = 1002 -> two internal r < d -> 0 steps
    steps = div_scratchpad_steps(4008, 4)
    assert "0<4->0" in steps
    assert steps.count("0<4->0") == 2

    # 10203 / 3 = 3401 -> one internal 0<3->0 step
    trace = expr_to_ssa_trace("10203 / 3")
    assert trace.answer == 3401
    assert trace.has_zero_quotient_step is True
    assert any("->0" in s for s in trace.steps)


def test_v15_edge_buckets_validity_and_tokenization():
    tok = MathTokenizerV15()
    suite = build_v15_edge_suite(n_per_bucket=20, seed=2026)
    assert set(suite.keys()) == {
        "sign_binding",
        "high_live_range",
        "asymmetric_alignment",
        "leading_zero_ghosting",
        "zero_quotient_div",
    }

    for bname, traces in suite.items():
        assert len(traces) == 20
        for tr in traces:
            # Verify exact Python integer evaluation matches trace.answer
            py_val = eval(tr.expr.replace("/", "//"))
            assert tr.answer == py_val, f"{bname}: {tr.expr}"
            # Verify full round-trip tokenization with LSB-first digits
            formatted = tok.format_sample(tr.expr, tr.steps, tr.answer, reverse_cot_digits=True)
            ids = tok.encode(formatted)
            assert tok.decode(ids) == formatted
            # Leading-zero ghosting answers must have no leading zeros
            if bname == "leading_zero_ghosting":
                assert 1 <= tr.answer <= 9
                assert not str(tr.answer).startswith("0")
            if bname == "zero_quotient_div":
                assert tr.has_zero_quotient_step is True
            if bname == "high_live_range":
                assert tr.num_regs >= 10


def test_mul_scratchpad_steps_exact():
    tr = expr_to_ssa_trace("345 * 27")
    assert tr.answer == 345 * 27
    assert "345*7=2415" in tr.steps
    assert "345*20=6900" in tr.steps
    assert "2415+6900=9315" in tr.steps
    tok = MathTokenizerV15()
    formatted = tok.format_sample(tr.expr, tr.steps, tr.answer, reverse_cot_digits=True)
    assert tok.decode(tok.encode(formatted)) == formatted


def test_stage_b_rational_ssa_and_suite():
    from fractions import Fraction
    from src.v15_ssa import build_v15_stage_b_suite, expr_to_rational_ssa_trace

    tok = MathTokenizerV15()

    # Exact integer equivalence with Stage A
    tr_int = expr_to_rational_ssa_trace("1000 * 30 / 100")
    assert tr_int.answer == 300
    assert tok.extract_rational_answer(
        tok.format_sample(tr_int.expr, tr_int.steps, tr_int.answer, reverse_cot_digits=True)
    ) == Fraction(300, 1)

    # Non-exact division & fraction addition with gcd reduction
    tr_frac = expr_to_rational_ssa_trace("(1/2) + (1/6)")
    assert tr_frac.answer == "2/3"
    fmt_f = tok.format_sample(tr_frac.expr, tr_frac.steps, tr_frac.answer, reverse_cot_digits=True)
    assert tok.decode(tok.encode(fmt_f)) == fmt_f
    assert tok.extract_rational_answer(fmt_f, reverse_cot_digits=True) == Fraction(2, 3)

    # Held-out Stage B suite: 100% round-trip tokenization and exact Fraction parity
    suite = build_v15_stage_b_suite(n_per_bucket=25, seed=9001)
    assert set(suite.keys()) == {"rational_fractions", "round_hundreds_percent"}
    for bname, traces in suite.items():
        assert len(traces) == 25
        for tr in traces:
            fmt = tok.format_sample(tr.expr, tr.steps, tr.answer, reverse_cot_digits=True)
            assert tok.decode(tok.encode(fmt)) == fmt, f"{bname}: {tr.expr}"
            parsed = tok.extract_rational_answer(fmt, reverse_cot_digits=True)
            assert parsed == Fraction(tr.answer), f"{bname}: {tr.expr} -> {parsed} != {tr.answer}"


def test_verify_v15_ssa_trace_node_level():
    from fractions import Fraction
    from src.v15_ssa import expr_to_rational_ssa_trace, verify_v15_ssa_trace

    tok = MathTokenizerV15()

    # Clean rational trace -> full reward 1.0
    tr = expr_to_rational_ssa_trace("(1/2) + (1/6)")
    fmt = tok.format_sample(tr.expr, tr.steps, tr.answer, reverse_cot_digits=True)
    body = fmt.split("<think>", 1)[1].replace("<eos>", "")
    v = verify_v15_ssa_trace(body, Fraction(2, 3), reverse_cot_digits=True)
    assert v["ans_ok"] is True
    assert v["all_steps_valid"] is True
    assert v["reward"] == 1.0

    # Non-canonical leading-zero ghosting `-00000` or unreduced `5/1` MUST be rejected
    bad_ghost = "<step>t0=114-110=-00000</think><ans>-00000"
    v_bad = verify_v15_ssa_trace(bad_ghost, 0, reverse_cot_digits=False)
    assert v_bad["ans_ok"] is False
    assert v_bad["step_results"] == [False]
    assert v_bad["reward"] == 0.0

    bad_unreduced = "<step>t0=20/4=5/1</think><ans>5/1"
    v_unred = verify_v15_ssa_trace(bad_unreduced, 5, reverse_cot_digits=False)
    assert v_unred["ans_ok"] is False
    assert v_unred["step_results"] == [False]
