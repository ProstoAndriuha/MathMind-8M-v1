"""Unit tests for MathMind-8M-v1.5 Wave 2 domains (`src/v15_wave2.py`) and Wave 3 TTC (`src/v15_ttc.py`)."""

from __future__ import annotations

from fractions import Fraction
import random

import torch

from src.model import MathTransformer, ModelConfig
from src.v15_ssa import VOCAB_V15, MathTokenizerV15, expr_to_ssa_trace
from src.v15_ttc import generate_pure_sc, generate_with_entropy_guard, pure_sc_vote, token_entropy
from src.v15_wave2 import (
    BUCKET_QUOTAS_W2,
    VOCAB_V15_W2,
    MathTokenizerV15W2,
    build_counterfactual_cases,
    build_v15_w2_eval_suite,
    gen_div0_trace,
    gen_linear_eq_trace,
    gen_modulo_trace,
    gen_power_trace,
    gen_rewrite_blowup_trace,
    gen_sqrt_trace,
    inject_check_retry_trace,
    sample_v15_w2_trace,
    verify_v15_w2_trace,
)


def test_w2_tokenizer_is_strict_prefix_superset() -> None:
    tok1 = MathTokenizerV15()
    tok2 = MathTokenizerV15W2()
    assert tok2.vocab_size == len(VOCAB_V15_W2) == 78
    assert 64 <= tok2.vocab_size <= 96
    assert tuple(tok2.tokens[: len(VOCAB_V15)]) == VOCAB_V15
    for i, t in enumerate(tok1.tokens):
        assert tok2.stoi[t] == i

    sample = "<bos>eq:3*x+5=20;solve(x)<think><step>t0=sqrt(144)=12<step><check>12*12=144</think><ans>5<eos>"
    ids = tok2.encode(sample)
    assert tok2.decode(ids, skip_special=False) == sample
    assert tok2.stoi["sqrt"] in ids
    assert tok2.stoi["eq"] in ids
    assert tok2.stoi["solve"] in ids


def test_w2_domains_verify_100_percent() -> None:
    tok = MathTokenizerV15W2()
    suite = build_v15_w2_eval_suite(n_per_bucket=25, seed=12345)
    for bname, traces in suite.items():
        assert len(traces) == 25
        for tr in traces:
            formatted = tok.format_sample(tr.expr, tr.steps, tr.answer, reverse_cot_digits=True)
            ids = tok.encode(formatted)
            dec = tok.decode(ids, skip_special=False)
            assert tok.extract_w2_answer(dec, reverse_cot_digits=True) == str(tr.answer), f"{bname}: {tr.expr}"
            ver = verify_v15_w2_trace(dec, tr.answer, reverse_cot_digits=True)
            assert ver["ans_ok"], f"{bname} ans_ok failed: {tr.expr} -> {dec}"
            assert ver["all_steps_valid"], f"{bname} step failed: {tr.expr} -> {ver}"
            assert ver["reward"] == 1.0, f"{bname} reward={ver['reward']}"


def test_power_neg_precedence_matches_ir_v01() -> None:
    # -2^2 must equal -4 (IR v0.1 contract)
    rng = random.Random(7)
    found_neg_prec = False
    for _ in range(40):
        tr = gen_power_trace(rng)
        if tr.expr.startswith("-") and not tr.expr.startswith("(-"):
            found_neg_prec = True
            assert int(tr.answer) < 0, f"Expected negative result for {tr.expr}, got {tr.answer}"
    assert found_neg_prec


def test_check_retry_injection_recovers_to_full_reward() -> None:
    tok = MathTokenizerV15W2()
    rng = random.Random(99)
    base = expr_to_ssa_trace("(47*23)+19*11-5")
    injected = inject_check_retry_trace(rng, base, inject_error=True)
    assert any("<check>" in s for s in injected.steps)
    assert any("<retry>" in s for s in injected.steps)

    formatted = tok.format_sample(injected.expr, injected.steps, injected.answer, reverse_cot_digits=True)
    dec = tok.decode(tok.encode(formatted), skip_special=False)
    ver = verify_v15_w2_trace(dec, injected.answer, reverse_cot_digits=True)
    assert ver["ans_ok"] is True
    assert ver["retry_recovered"] == 1
    assert ver["all_steps_valid"] is True
    assert ver["reward"] == 1.0


def test_w2_curriculum_quotas_and_sampling() -> None:
    assert abs(sum(frac for _, frac in BUCKET_QUOTAS_W2) - 1.0) < 1e-6
    tok = MathTokenizerV15W2()
    rng = random.Random(2026)
    for bucket, _ in BUCKET_QUOTAS_W2:
        tr = sample_v15_w2_trace(rng, bucket)
        formatted = tok.format_sample(tr.expr, tr.steps, tr.answer, reverse_cot_digits=True)
        ids = tok.encode(formatted)
        assert len(ids) > 5


def test_counterfactual_cases_and_div0_extraction() -> None:
    cases = build_counterfactual_cases(n_cases=10, seed=42)
    assert len(cases) == 10
    for c in cases:
        assert c["original_answer"] != c["counterfactual_answer"]

    tok = MathTokenizerV15W2()
    rng = random.Random(11)
    tr = gen_div0_trace(rng)
    formatted = tok.format_sample(tr.expr, tr.steps, tr.answer, reverse_cot_digits=True)
    assert tok.extract_w2_answer(formatted, reverse_cot_digits=True) == "<div0>"


def test_wave3_ttc_pure_sc_and_entropy_guard() -> None:
    best, counts = pure_sc_vote([None, "42", "17", "42", "17", "42"])
    assert best == "42"
    assert counts == {"42": 3, "17": 2}

    logits = torch.tensor([[10.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    ent = token_entropy(logits)
    assert ent[0].item() < 0.01
    assert abs(ent[1].item() - torch.log(torch.tensor(3.0)).item()) < 1e-4

    # Smoke test on tiny random MathTransformer
    tok = MathTokenizerV15W2()
    cfg = ModelConfig(
        vocab_size=tok.vocab_size,
        d_model=64,
        n_layers=2,
        n_heads=2,
        max_seq_len=128,
        num_loops=2,
        use_nope=True,
        use_abacus=True,
        use_pos_coupling=True,
        use_paren_depth=True,
        use_resformer=True,
        digit_token_ids=tuple(tok.digit_ids),
        pad_id=tok.pad_id,
        eos_id=tok.eos_id,
    )
    model = MathTransformer(cfg)
    p_ids = tok.encode(tok.format_prompt("12+34"))
    res = generate_pure_sc(model, tok, p_ids, k=3, max_new_tokens=16)
    assert len(res["candidates"]) == 3
    gen_ids, stats = generate_with_entropy_guard(model, tok, p_ids, max_new_tokens=16, entropy_threshold=0.5, max_rollbacks=2)
    assert len(gen_ids) <= 16
    assert stats.n_rollbacks <= 2


def test_super_combo_onnx_parity(tmp_path) -> None:
    import numpy as np
    import onnxruntime as ort
    from src.export_onnx import compute_abacus_np, compute_paren_depth_np, compute_role_pos_np, export_checkpoint
    from src.train_sft import save_checkpoint
    from src.train_v15_super import build_super_combo_config

    tok = MathTokenizerV15W2()
    cfg = build_super_combo_config(tok, d_model=64, n_layers=2, n_heads=2, num_loops=2)
    model = MathTransformer(cfg).eval()
    ckpt = tmp_path / "super_tiny.pt"
    save_checkpoint(ckpt, model, cfg, {"stage": "test"})
    info = export_checkpoint(ckpt, tmp_path / "onnx", quantize_int8=True)
    sess = ort.InferenceSession(info["fp32_onnx"], providers=["CPUExecutionProvider"])

    ids = tok.encode(tok.format_prompt("(12+3)*4"))
    with torch.no_grad():
        pt_logits, _, _ = model(torch.tensor([ids], dtype=torch.long))

    ab, _ = compute_abacus_np(ids, set(cfg.digit_token_ids), cfg.abacus_max_pos)
    pd, _ = compute_paren_depth_np(ids, cfg.lparen_id, cfg.rparen_id)
    rp, _ = compute_role_pos_np(ids, cfg.step_id, cfg.eq_id)
    n_eff = cfg.n_layers * cfg.num_loops
    empty = np.zeros((n_eff, 1, cfg.n_heads, 0, cfg.d_model // cfg.n_heads), dtype=np.float32)
    ort_logits, _, _ = sess.run(
        None,
        {
            "input_ids": np.array([ids], dtype=np.int64),
            "abacus_pos": ab,
            "past_k": empty,
            "past_v": empty,
            "paren_depth": pd,
            "role_pos": rp,
        },
    )
    assert float(np.max(np.abs(pt_logits.numpy() - ort_logits))) < 1e-4


def test_wave4_domains_100pct_verified() -> None:
    from src.v15_wave2 import gen_abs_trace, gen_gcd_trace, gen_quadratic_eq_trace, gen_system2x2_trace

    tok = MathTokenizerV15W2()
    rng = random.Random(4242)
    for gen_fn in (gen_gcd_trace, gen_abs_trace, gen_quadratic_eq_trace, gen_system2x2_trace):
        for _ in range(25):
            tr = gen_fn(rng)
            sample = tok.format_sample(tr.expr, tr.steps, tr.answer, reverse_cot_digits=True)
            ids = tok.encode(sample)
            dec = tok.decode(ids, skip_special=False)
            ver = verify_v15_w2_trace(dec, tr.answer, reverse_cot_digits=True)
            assert ver["ans_ok"], f"Failed ans on {gen_fn.__name__}: {tr.expr} -> {ver}"
            assert ver["all_steps_valid"], f"Failed steps on {gen_fn.__name__}: {tr.expr} -> {ver}"
