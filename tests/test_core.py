"""Unit tests for MathMind core components."""

from __future__ import annotations

import random

import pytest
import torch

from src.ast_math import (
    InvalidExpressionError,
    eval_exact,
    evaluate_trace,
    explain_trace_ru,
    generate_trace,
    parse_expr,
    verify_step,
)
from src.data import (
    ID_SPEC,
    OOD_BOTH_SPEC,
    OOD_DIGITS_SPEC,
    OOD_OPS_SPEC,
    DynamicCurriculum,
    build_eval_suite,
    generate_problem,
)
from src.model import MathTransformer, ModelConfig, compute_abacus_positions
from src.optim import build_optimizer
from src.tokenizer import MathTokenizer, reverse_digits, unreverse_digits
from src.train_rl import compute_advantages, compute_rl_loss, left_pad_batch, token_logprobs_for_gen


def test_tokenizer_roundtrip_and_reverse() -> None:
    tok = MathTokenizer()
    assert tok.vocab_size == 23
    expr = "(12+8)*3-10/2"
    steps, ans = generate_trace(expr)
    assert ans == 55
    for rev in (False, True):
        sample = tok.format_sample(expr, steps, ans, reverse_cot_digits=rev)
        ids = tok.encode(sample)
        decoded = tok.decode(ids)
        assert decoded == sample
        p_steps, p_ans, ok = tok.parse_completion(decoded, reverse_cot_digits=rev)
        assert ok is True
        assert p_steps == steps
        assert p_ans == "55"
    assert reverse_digits("120+345") == "021+543"
    assert unreverse_digits(reverse_digits("-908*12")) == "-908*12"


def test_ast_math_trace_and_verbalizer() -> None:
    expr = "(12 + 8) * 3 - 10 / 2"
    steps, val = generate_trace(expr)
    assert val == 55
    assert steps == ["20*3-10/2", "60-10/2", "60-5", "55"]
    v = evaluate_trace(expr, steps, "55", True)
    assert v.exact_match is True
    assert v.all_steps_valid is True
    assert v.reward > 1.8

    ru = explain_trace_ru(expr, steps)
    assert len(ru) == 4
    assert "Складываем" in ru[0]
    assert "Умножаем" in ru[1]
    assert "Делим" in ru[2]
    assert "Вычитаем" in ru[3]


def test_verifier_blocks_reward_hacking() -> None:
    # No-op copy.
    assert verify_step("20*3-5", "20*3-5").valid is False
    assert verify_step("20*3-5", "20*3-5").reason == "noop"
    # Step skip (2 ops reduced at once).
    assert verify_step("(12+8)*3-10/2", "60-5").valid is False
    assert verify_step("(12+8)*3-10/2", "60-5").reason == "step_skip"
    # Arithmetic error.
    assert verify_step("20*3-5", "50-5").valid is False
    assert verify_step("20*3-5", "50-5").reason == "value_mismatch"
    # Non-exact division / forbidden syntax.
    assert verify_step("5/2", "2").valid is False
    with pytest.raises(InvalidExpressionError):
        parse_expr("__import__('os').system('ls')")
    with pytest.raises(InvalidExpressionError):
        eval_exact(parse_expr("7/3"))
    # Lucky answer with broken middle gets penalized below clean trace.
    clean = evaluate_trace("(12+8)*3-10/2", ["20*3-10/2", "60-10/2", "60-5", "55"], "55", True)
    hacked = evaluate_trace("(12+8)*3-10/2", ["55"], "55", True)
    looped = evaluate_trace("(12+8)*3-10/2", ["20*3-10/2", "20*3-10/2", "60-10/2", "60-5", "55"], "55", True)
    assert hacked.exact_match is False
    assert hacked.reward < clean.reward
    assert looped.exact_match is False
    assert looped.reward < clean.reward


def test_generator_and_curriculum() -> None:
    rng = random.Random(7)
    for spec in (ID_SPEC, OOD_DIGITS_SPEC, OOD_OPS_SPEC, OOD_BOTH_SPEC):
        for _ in range(30):
            expr, steps, val = generate_problem(rng, spec)
            verdict = evaluate_trace(expr, steps, str(val), True)
            assert verdict.exact_match is True, f"Failed on {expr}: {steps} -> {val}"

    cur = DynamicCurriculum([ID_SPEC, OOD_DIGITS_SPEC], rng)
    cur.update(0, 1.0, alpha=1.0)  # Solved bucket should get lower weight
    cur.update(1, 0.5, alpha=1.0)  # Sweet spot
    picks = [cur.sample_bucket_idx() for _ in range(200)]
    assert picks.count(1) > picks.count(0)


def test_abacus_positions_and_offset_alignment() -> None:
    tok = MathTokenizer()
    ids = torch.tensor([tok.encode("<bos>123+456<eos>")], dtype=torch.long)
    lut = torch.zeros(tok.vocab_size, dtype=torch.bool)
    for tid in tok.digit_ids:
        lut[tid] = True
    pos, last_run = compute_abacus_positions(ids, lut, max_pos=64, max_offset=0, training=False)
    # <bos>=0, 1=1, 2=2, 3=3, +=0, 4=1, 5=2, 6=3, <eos>=0
    assert pos[0].tolist() == [0, 1, 2, 3, 0, 1, 2, 3, 0]
    assert last_run[0].item() == 0

    off = torch.tensor([10], dtype=torch.long)
    pos_off, _ = compute_abacus_positions(ids, lut, max_pos=64, max_offset=32, training=True, fixed_offsets=off)
    assert pos_off[0].tolist() == [0, 11, 12, 13, 0, 11, 12, 13, 0]


def test_model_generate_and_rl_logprob_exact_match() -> None:
    torch.manual_seed(0)
    tok = MathTokenizer()
    cfg = ModelConfig(
        vocab_size=tok.vocab_size,
        d_model=64,
        n_layers=2,
        n_heads=4,
        num_loops=2,
        max_seq_len=64,
        use_abacus=True,
        digit_token_ids=tuple(sorted(tok.digit_ids)),
        pad_id=tok.pad_id,
        eos_id=tok.eos_id,
    )
    model = MathTransformer(cfg).eval()
    prompts = [tok.encode(tok.format_prompt("12+3")), tok.encode(tok.format_prompt("1234+56"))]
    prompt_t = left_pad_batch(prompts, tok.pad_id, torch.device("cpu"))
    full_ids, gen_mask, old_lp = model.generate(prompt_t, max_new_tokens=12, temperature=0.8, return_logprobs=True)
    assert old_lp is not None
    pol_lp = token_logprobs_for_gen(model, full_ids, prompt_t.shape[1], tok.pad_id)
    # On identical policy & eval mode, ratio must be ~1.0 (logprobs match!).
    diff = (pol_lp - old_lp).masked_fill(~gen_mask, 0.0).abs().max().item()
    assert diff < 1e-4, f"KV-cache vs full-forward logprob mismatch: {diff}"

    # Verify all RL losses backward cleanly (including post-EOS padded positions -> no NaN!).
    rewards = torch.tensor([[0.0, 1.0, 0.5, 1.8]])
    padded_full = full_ids.clone()
    padded_full[0, -3:] = tok.pad_id
    padded_mask = gen_mask.clone()
    padded_mask[0, -3:] = False
    padded_pol = token_logprobs_for_gen(model, padded_full, prompt_t.shape[1], tok.pad_id)
    for algo in ("drgrpo", "cispo", "gspo", "rloo"):
        adv = compute_advantages(rewards, algo).squeeze(0)
        loss, kl = compute_rl_loss(padded_pol, old_lp.detach(), adv[:2], padded_mask, algo=algo, ref_lp=old_lp.detach())
        assert torch.isfinite(loss)
        assert kl >= -1e-6
        loss.backward(retain_graph=True)
        model.zero_grad()


def test_muon_and_adamw_steps() -> None:
    torch.manual_seed(0)
    cfg = ModelConfig(d_model=64, n_layers=2, n_heads=4, max_seq_len=32)
    for kind in ("muon", "adamw"):
        model = MathTransformer(cfg)
        opt = build_optimizer(model, kind=kind, lr=1e-3, muon_lr=0.02)
        x = torch.randint(0, cfg.vocab_size, (4, 16))
        logits, _, _ = model(x)
        loss = logits.sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
        assert torch.isfinite(model.tok_emb.weight).all()


def test_scratchpad_mul_trace_and_verifier() -> None:
    expr = "123 * 45 + 7"
    steps, val = generate_trace(expr, scratchpad_mul=True)
    assert val == 123 * 45 + 7
    assert any("123*5" in s and "123*40" in s for s in steps)
    verdict = evaluate_trace(expr, steps, str(val), True, scratchpad_mul=True)
    assert verdict.exact_match and verdict.all_steps_valid

    neg_expr = "(-23) * (-14)"
    neg_steps, neg_val = generate_trace(neg_expr, scratchpad_mul=True)
    assert neg_val == 322
    neg_v = evaluate_trace(neg_expr, neg_steps, "322", True, scratchpad_mul=True)
    assert neg_v.exact_match

    bad = verify_step("10+20", "10+10+10", allow_mul_expand=True)
    assert not bad.valid

    ru = explain_trace_ru(expr, steps, scratchpad_mul=True)
    assert any("разрядам" in line for line in ru)


def test_stress_signs_and_v3_ood_suite() -> None:
    suite = build_eval_suite(n_per_split=4, seed=99, include_v3_ood=True, scratchpad_mul=True)
    for k in ("id", "ood_digits", "ood_ops", "ood_both", "ood_long", "stress_signs", "hard_digits", "hard_ops"):
        assert k in suite and len(suite[k]) == 4


def test_scratchpad_div_and_rope_offset() -> None:
    expr = "156 / 12 + 5"
    steps, val = generate_trace(expr, scratchpad_mul=True, scratchpad_div=True)
    assert val == 18
    assert any("10+36/12" in s for s in steps)
    verdict = evaluate_trace(expr, steps, "18", True, scratchpad_mul=True, scratchpad_div=True)
    assert verdict.exact_match and verdict.all_steps_valid

    neg_expr = "(-156) / 12"
    neg_steps, neg_val = generate_trace(neg_expr, scratchpad_div=True)
    assert neg_val == -13
    neg_v = evaluate_trace(neg_expr, neg_steps, "-13", True, scratchpad_div=True)
    assert neg_v.exact_match

    # Anti-hack: non-canonical division rewrite must fail.
    bad = verify_step("156/12", "5+96/12", allow_div_expand=True)
    assert not bad.valid

    # Random RoPE offset in training forward pass keeps output finite and shape intact.
    torch.manual_seed(0)
    cfg = ModelConfig(d_model=64, n_layers=2, n_heads=4, max_seq_len=32, rope_max_offset=16, num_loops=2)
    model = MathTransformer(cfg).train()
    x = torch.randint(0, cfg.vocab_size, (2, 16))
    logits, _, _ = model(x)
    assert logits.shape == (2, 16, cfg.vocab_size)
    assert torch.isfinite(logits).all()


def test_scratchpad_addsub_nope_and_yarn() -> None:
    expr = "123456 + 789012"
    steps, val = generate_trace(expr, scratchpad_addsub=True)
    assert val == 123456 + 789012
    assert any("123000+789000" in s and "456+12" in s for s in steps)
    verdict = evaluate_trace(expr, steps, str(val), True, scratchpad_addsub=True)
    assert verdict.exact_match and verdict.all_steps_valid

    neg_expr = "123456 - 789012"
    neg_steps, neg_val = generate_trace(neg_expr, scratchpad_addsub=True)
    assert neg_val == 123456 - 789012
    neg_v = evaluate_trace(neg_expr, neg_steps, str(neg_val), True, scratchpad_addsub=True)
    assert neg_v.exact_match and neg_v.all_steps_valid

    # NoPE + YaRN forward pass checks.
    torch.manual_seed(0)
    x = torch.randint(0, 23, (2, 16))
    for kw in ({"use_nope": True, "num_loops": 2}, {"yarn_scale": 2.0, "num_loops": 2}):
        cfg = ModelConfig(d_model=64, n_layers=2, n_heads=4, max_seq_len=32, **kw)
        model = MathTransformer(cfg).eval()
        logits, _, _ = model(x)
        assert logits.shape == (2, 16, cfg.vocab_size)
        assert torch.isfinite(logits).all()


def test_step_credit_assignment() -> None:
    from src.train_rl import build_token_advantages

    tok = MathTokenizer()
    # Simulate 3 steps: valid, invalid, corrupted downstream + </think><ans>5<eos>
    gen_ids = (
        [tok.step_id, 7, tok.step_id, 8, tok.step_id, 9, tok.end_think_id, tok.ans_id, 12, tok.eos_id]
    )
    adv = build_token_advantages(gen_ids, len(gen_ids), -0.2, (True, False, False), tok.step_id, tok.end_think_id)
    assert adv[0].item() == 0.0 and adv[1].item() == 0.0  # valid prefix not blamed
    assert adv[2].item() == -0.5 and adv[3].item() == -0.5  # first invalid step penalized
    assert adv[4].item() == 0.0 and adv[5].item() == 0.0  # downstream masked
    assert adv[6].item() == 0.0 and adv[-1].item() == 0.0  # ans masked


def test_static_cache_and_pld_exact_match() -> None:
    for use_nope in (True, False):
        torch.manual_seed(7)
        cfg = ModelConfig(
            d_model=64,
            n_layers=2,
            n_heads=4,
            max_seq_len=64,
            num_loops=2,
            use_nope=use_nope,
            use_abacus=True,
        )
        model = MathTransformer(cfg).eval()
        # Prompt containing repeated digit/operator n-grams to exercise PLD + Abacus continuation across non-digits.
        prompt = torch.tensor([[1, 7, 8, 9, 17, 7, 8, 9, 17, 7, 8, 9, 3]], dtype=torch.long)
        leg_ids, leg_mask, _ = model.generate(
            prompt, max_new_tokens=32, temperature=0.0, use_static_cache=False, use_pld=False
        )
        stat_ids, stat_mask, _ = model.generate(
            prompt, max_new_tokens=32, temperature=0.0, use_static_cache=True, use_pld=False
        )
        pld_ids, pld_mask, _ = model.generate(
            prompt, max_new_tokens=32, temperature=0.0, use_static_cache=True, use_pld=True, pld_ngram=2, pld_draft_k=4
        )
        assert torch.equal(leg_ids, stat_ids) and torch.equal(leg_mask, stat_mask)
        assert torch.equal(leg_ids, pld_ids) and torch.equal(leg_mask, pld_mask)


def test_pure_sc_string_gt_match() -> None:
    votes_all: dict[str, int] = {"42": 5, "43": 3}
    gt_val = 42
    pure_ans = max(votes_all.items(), key=lambda kv: kv[1])[0]
    assert str(pure_ans) == str(gt_val)


def test_math_iq_suite_and_answer_extraction() -> None:
    from src.bench_compare import extract_answer_int, is_repetition_loop
    from src.bench_math_iq import build_math_iq_suite

    suite, triplets = build_math_iq_suite(n_per_split=4, n_triplets=3, seed=99)
    assert set(suite.keys()) == {
        "carry_domino",
        "deep_nesting",
        "zero_quotient_div",
        "precedence_chains",
        "cancellation_invariants",
        "equiv_consistency",
    }
    assert len(triplets) == 3
    eq_items = suite["equiv_consistency"]
    for i1, i2, i3 in triplets:
        assert eq_items[i1][2] == eq_items[i2][2] == eq_items[i3][2]
        assert len({eq_items[i1][0], eq_items[i2][0], eq_items[i3][0]}) == 3

    assert extract_answer_int("<think>10 + 20 = 999</think>\nFinal: \\boxed{-1,234}") == -1234
    assert extract_answer_int("<think>wrong = 5</think>\n#### 42") == 42
    assert extract_answer_int("(16 / 4) + 44 = 48\nuser\n...", mode="arith_slm") == 48
    assert is_repetition_loop("Wait, no! Wait, 5*8 is 40? " * 25)
    assert not is_repetition_loop("Step 1: 12 + 34 = 46. Step 2: 46 * 2 = 92.")
