"""OOD evaluation suite: ID / OOD-digits / OOD-ops / OOD-both + step validity metrics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from src.ast_math import (
    InvalidExpressionError,
    eval_exact,
    evaluate_trace,
    format_ast,
    is_int_literal,
    parse_expr,
    verify_step,
)
from src.data import build_eval_suite
from src.model import MathTransformer
from src.tokenizer import MathTokenizer, unreverse_digits


@torch.no_grad()
def evaluate_suite(
    model: MathTransformer,
    tok: MathTokenizer,
    suite: dict[str, list[tuple[str, list[str], int]]],
    *,
    device: torch.device,
    reverse_cot_digits: bool = False,
    scratchpad_mul: bool = False,
    scratchpad_div: bool = False,
    scratchpad_addsub: bool = False,
    max_new_tokens: int = 160,
    batch_size: int = 64,
) -> dict[str, dict[str, float]]:
    """Run greedy batched evaluation across all difficulty splits."""
    was_training = model.training
    model.eval()
    results: dict[str, dict[str, float]] = {}

    for split_name, items in suite.items():
        n = len(items)
        n_fmt = 0
        n_ans = 0
        n_em = 0
        n_steps_all_ok = 0
        valid_steps_sum = 0
        total_steps_sum = 0
        opt_steps_sum = 0

        for start in range(0, n, batch_size):
            chunk = items[start : start + batch_size]
            prompt_seqs = [tok.encode(tok.format_prompt(expr)) for expr, _, _ in chunk]
            max_p = max(len(s) for s in prompt_seqs)
            prompt_t = torch.full((len(chunk), max_p), tok.pad_id, dtype=torch.long, device=device)
            for i, s in enumerate(prompt_seqs):
                prompt_t[i, max_p - len(s) :] = torch.tensor(s, dtype=torch.long, device=device)

            use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                full_ids, gen_mask, _ = model.generate(
                    prompt_t,
                    max_new_tokens=max_new_tokens,
                    temperature=0.0,
                    return_logprobs=False,
                    use_static_cache=True,
                    use_cuda_graph=(device.type == "cuda"),
                )

            for i, (expr, _, _) in enumerate(chunk):
                gen_ids = full_ids[i, max_p:].tolist()
                valid_ids = [tid for tid, m in zip(gen_ids, gen_mask[i].tolist()) if m]
                text = tok.decode(valid_ids)
                steps, ans, fmt_ok = tok.parse_completion(text, reverse_cot_digits=reverse_cot_digits)
                verdict = evaluate_trace(
                    expr,
                    steps,
                    ans,
                    fmt_ok,
                    scratchpad_mul=scratchpad_mul,
                    scratchpad_div=scratchpad_div,
                    scratchpad_addsub=scratchpad_addsub,
                )
                n_fmt += int(verdict.format_ok)
                n_ans += int(verdict.answer_correct)
                n_em += int(verdict.exact_match)
                n_steps_all_ok += int(verdict.all_steps_valid)
                valid_steps_sum += verdict.valid_steps
                total_steps_sum += verdict.total_steps
                opt_steps_sum += verdict.optimal_steps

        results[split_name] = {
            "n": float(n),
            "format_ok": n_fmt / max(1, n),
            "answer_acc": n_ans / max(1, n),
            "all_steps_valid": n_steps_all_ok / max(1, n),
            "exact_match": n_em / max(1, n),
            "step_valid": valid_steps_sum / max(1, total_steps_sum),
            "step_ratio": total_steps_sum / max(1, opt_steps_sum),
        }

    if was_training:
        model.train()
    return results


@torch.no_grad()
def evaluate_best_of_k(
    model: MathTransformer,
    tok: MathTokenizer,
    suite: dict[str, list[tuple[str, list[str], int]]],
    *,
    device: torch.device,
    k: int = 8,
    temperature: float = 0.6,
    reverse_cot_digits: bool = False,
    scratchpad_mul: bool = False,
    scratchpad_div: bool = False,
    scratchpad_addsub: bool = False,
    max_new_tokens: int = 384,
    batch_size: int = 16,
    majority_vote: bool = False,
) -> dict[str, dict[str, float]]:
    """Test-Time Compute: sample K traces per problem and pick the best AST-verified one (optionally via majority vote)."""
    was_training = model.training
    model.eval()
    results: dict[str, dict[str, float]] = {}

    for split_name, items in suite.items():
        n = len(items)
        n_fmt = 0
        n_ans = 0
        n_em = 0
        n_pure_sc_ans = 0
        n_pass_k_ans = 0
        n_steps_all_ok = 0
        valid_steps_sum = 0
        total_steps_sum = 0
        opt_steps_sum = 0

        for start in range(0, n, batch_size):
            chunk = items[start : start + batch_size]
            rep_seqs = [tok.encode(tok.format_prompt(expr)) for expr, _, _ in chunk for _ in range(k)]
            max_p = max(len(s) for s in rep_seqs)
            prompt_t = torch.full((len(rep_seqs), max_p), tok.pad_id, dtype=torch.long, device=device)
            for i, s in enumerate(rep_seqs):
                prompt_t[i, max_p - len(s) :] = torch.tensor(s, dtype=torch.long, device=device)

            use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                full_ids, gen_mask, _ = model.generate(
                    prompt_t,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    return_logprobs=False,
                    use_static_cache=True,
                    use_cuda_graph=(device.type == "cuda"),
                )

            for idx, (expr, _, gt_val) in enumerate(chunk):
                s = idx * k
                e = s + k
                cands: list[tuple[int, int | None, float, object]] = []
                votes_verified: dict[int, int] = {}
                votes_all: dict[int, int] = {}
                any_correct = False
                for j in range(s, e):
                    gen_ids = full_ids[j, max_p:].tolist()
                    valid_ids = [tid for tid, m in zip(gen_ids, gen_mask[j].tolist()) if m]
                    text = tok.decode(valid_ids)
                    steps, ans, fmt_ok = tok.parse_completion(text, reverse_cot_digits=reverse_cot_digits)
                    v = evaluate_trace(
                        expr,
                        steps,
                        ans,
                        fmt_ok,
                        scratchpad_mul=scratchpad_mul,
                        scratchpad_div=scratchpad_div,
                        scratchpad_addsub=scratchpad_addsub,
                    )
                    if v.answer_correct:
                        any_correct = True
                    # Self-check ranking WITHOUT looking at ground truth: valid steps + format + compactness.
                    step_valid_frac = v.valid_steps / max(1, v.total_steps)
                    self_ok = int(v.format_ok and v.total_steps > 0 and v.valid_steps == v.total_steps)
                    compact = step_valid_frac - 0.01 * max(0, v.total_steps - v.optimal_steps)
                    cands.append((self_ok, ans, compact, v))
                    if fmt_ok and ans is not None:
                        votes_all[ans] = votes_all.get(ans, 0) + 1
                        if self_ok:
                            votes_verified[ans] = votes_verified.get(ans, 0) + 1

                # Pure model self-consistency (zero AST verifier: majority vote over parsed answers only).
                if votes_all:
                    pure_ans = max(votes_all.items(), key=lambda kv: kv[1])[0]
                    n_pure_sc_ans += int(str(pure_ans) == str(gt_val))
                n_pass_k_ans += int(any_correct)

                best_verdict = None
                best_key: tuple[int, int, float] = (-1, -1, -1e9)
                for self_ok, ans, compact, v in cands:
                    if majority_vote and ans is not None:
                        vote = votes_verified.get(ans, 0) if self_ok else votes_all.get(ans, 0)
                    else:
                        vote = 0
                    key = (self_ok, vote, compact)
                    if key > best_key:
                        best_key = key
                        best_verdict = v
                assert best_verdict is not None
                n_fmt += int(best_verdict.format_ok)
                n_ans += int(best_verdict.answer_correct)
                n_em += int(best_verdict.exact_match)
                n_steps_all_ok += int(best_verdict.all_steps_valid)
                valid_steps_sum += best_verdict.valid_steps
                total_steps_sum += best_verdict.total_steps
                opt_steps_sum += best_verdict.optimal_steps

        results[split_name] = {
            "n": float(n),
            "format_ok": n_fmt / max(1, n),
            "answer_acc": n_ans / max(1, n),
            "pure_sc_ans": n_pure_sc_ans / max(1, n),
            "pass_at_k_ans": n_pass_k_ans / max(1, n),
            "all_steps_valid": n_steps_all_ok / max(1, n),
            "exact_match": n_em / max(1, n),
            "step_valid": valid_steps_sum / max(1, total_steps_sum),
            "step_ratio": total_steps_sum / max(1, opt_steps_sum),
        }

    if was_training:
        model.train()
    return results


@torch.no_grad()
def evaluate_step_search(
    model: MathTransformer,
    tok: MathTokenizer,
    suite: dict[str, list[tuple[str, list[str], int]]],
    *,
    device: torch.device,
    retries: int = 4,
    temperature: float = 0.7,
    reverse_cot_digits: bool = False,
    scratchpad_mul: bool = False,
    scratchpad_div: bool = False,
    scratchpad_addsub: bool = False,
    max_step_tokens: int = 96,
    max_steps: int = 48,
) -> dict[str, dict[str, float]]:
    """Step-level AST backtracking search: verify every <step> live and resample only bad steps."""
    was_training = model.training
    model.eval()
    results: dict[str, dict[str, float]] = {}
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    for split_name, items in suite.items():
        n = len(items)
        n_fmt = 0
        n_ans = 0
        n_em = 0
        n_steps_all_ok = 0
        valid_steps_sum = 0
        total_steps_sum = 0
        opt_steps_sum = 0

        for expr, _, _ in items:
            prev = format_ast(parse_expr(expr))
            prefix_ids = tok.encode(tok.format_prompt(expr))
            accepted_steps: list[str] = []
            ans_str: str | None = None
            fmt_ok = False

            for _ in range(max_steps):
                # Force generation to begin with <step> so each rollout proposes exactly one step.
                cur_prefix = prefix_ids + [tok.step_id]
                p_t = torch.tensor([cur_prefix], dtype=torch.long, device=device)
                found_step: str | None = None
                found_raw_ids: list[int] | None = None

                # Attempt 0: greedy single step (stop immediately on <step> token).
                for attempt_mode in ("greedy", "retries"):
                    if attempt_mode == "greedy":
                        p_batch = p_t
                        temp = 0.0
                    else:
                        if retries <= 0:
                            break
                        p_batch = p_t.expand(retries, -1)
                        temp = temperature
                    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                        full_ids, gen_mask, _ = model.generate(
                            p_batch,
                            max_new_tokens=max_step_tokens,
                            temperature=temp,
                            eos_id=tok.step_id,
                            return_logprobs=False,
                        )
                    for row in range(full_ids.shape[0]):
                        gen_ids = full_ids[row, p_batch.shape[1] :].tolist()
                        valid_ids = [tid for tid, m in zip(gen_ids, gen_mask[row].tolist()) if m]
                        # Slice up to the next delimiter (<step>, </think>, or <eos>).
                        step_ids: list[int] = []
                        for tid in valid_ids:
                            if tid in (tok.step_id, tok.end_think_id, tok.eos_id):
                                break
                            step_ids.append(tid)
                        if not step_ids:
                            continue
                        raw_text = tok.decode(step_ids, skip_special=True).replace(" ", "")
                        cand = unreverse_digits(raw_text) if reverse_cot_digits else raw_text
                        sv = verify_step(
                            prev,
                            cand,
                            allow_mul_expand=scratchpad_mul,
                            allow_div_expand=scratchpad_div,
                            allow_addsub_expand=scratchpad_addsub,
                        )
                        if sv.valid:
                            found_step = cand
                            found_raw_ids = step_ids
                            break
                    if found_step is not None:
                        break

                if found_step is None or found_raw_ids is None:
                    break

                accepted_steps.append(found_step)
                prefix_ids = cur_prefix + found_raw_ids
                prev = found_step
                try:
                    p_ast = parse_expr(prev)
                    if is_int_literal(p_ast):
                        ans_str = str(eval_exact(p_ast))
                        fmt_ok = True
                        break
                except InvalidExpressionError:
                    break

            v = evaluate_trace(
                expr,
                accepted_steps if accepted_steps else None,
                ans_str,
                fmt_ok,
                scratchpad_mul=scratchpad_mul,
                scratchpad_div=scratchpad_div,
                scratchpad_addsub=scratchpad_addsub,
            )
            n_fmt += int(v.format_ok)
            n_ans += int(v.answer_correct)
            n_em += int(v.exact_match)
            n_steps_all_ok += int(v.all_steps_valid)
            valid_steps_sum += v.valid_steps
            total_steps_sum += v.total_steps
            opt_steps_sum += v.optimal_steps

        print(
            f"  [step-search] {split_name}: ans={n_ans/max(1,n)*100:.1f}% em={n_em/max(1,n)*100:.1f}%",
            flush=True,
        )
        results[split_name] = {
            "n": float(n),
            "format_ok": n_fmt / max(1, n),
            "answer_acc": n_ans / max(1, n),
            "all_steps_valid": n_steps_all_ok / max(1, n),
            "exact_match": n_em / max(1, n),
            "step_valid": valid_steps_sum / max(1, total_steps_sum),
            "step_ratio": total_steps_sum / max(1, opt_steps_sum),
        }

    if was_training:
        model.train()
    return results


def main() -> None:
    from src.train_sft import load_checkpoint

    p = argparse.ArgumentParser(description="Evaluate MathMind checkpoint on ID + OOD matrix")
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--n", type=int, default=200)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--max-new-tokens", type=int, default=320)
    p.add_argument("--best-of-k", type=int, default=1, help="Test-time compute: AST-verified Best-of-K sampling")
    p.add_argument("--self-consistency", action="store_true", help="Majority vote by parsed answer within Best-of-K")
    p.add_argument("--step-search", action="store_true", help="Step-level AST backtracking search")
    p.add_argument("--step-retries", type=int, default=4, help="Resample attempts per invalid step")
    p.add_argument("--temperature", type=float, default=0.6)
    p.add_argument("--include-v3-ood", action="store_true")
    p.add_argument("--json-out", type=str, default="")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = MathTokenizer()
    model, cfg, meta = load_checkpoint(Path(args.ckpt), device)
    rev = bool(meta.get("reverse_cot_digits", False))
    scratchpad_mul = bool(meta.get("scratchpad_mul", False))
    scratchpad_div = bool(meta.get("scratchpad_div", False))
    scratchpad_addsub = bool(meta.get("scratchpad_addsub", False))
    suite = build_eval_suite(
        n_per_split=args.n,
        seed=args.seed,
        include_v3_ood=args.include_v3_ood,
        scratchpad_mul=scratchpad_mul,
        scratchpad_div=scratchpad_div,
        scratchpad_addsub=scratchpad_addsub,
    )
    if args.step_search:
        metrics = evaluate_step_search(
            model,
            tok,
            suite,
            device=device,
            retries=args.step_retries,
            temperature=args.temperature,
            reverse_cot_digits=rev,
            scratchpad_mul=scratchpad_mul,
            scratchpad_div=scratchpad_div,
            scratchpad_addsub=scratchpad_addsub,
        )
    elif args.best_of_k > 1:
        metrics = evaluate_best_of_k(
            model,
            tok,
            suite,
            device=device,
            k=args.best_of_k,
            temperature=args.temperature,
            reverse_cot_digits=rev,
            scratchpad_mul=scratchpad_mul,
            scratchpad_div=scratchpad_div,
            scratchpad_addsub=scratchpad_addsub,
            max_new_tokens=args.max_new_tokens,
            majority_vote=args.self_consistency,
        )
    else:
        metrics = evaluate_suite(
            model,
            tok,
            suite,
            device=device,
            reverse_cot_digits=rev,
            scratchpad_mul=scratchpad_mul,
            scratchpad_div=scratchpad_div,
            scratchpad_addsub=scratchpad_addsub,
            max_new_tokens=args.max_new_tokens,
        )

    print(
        f"Checkpoint: {args.ckpt} (params={model.num_parameters():,}, "
        f"rev_digits={rev}, abacus={cfg.use_abacus}, mul={scratchpad_mul}, div={scratchpad_div}, addsub={scratchpad_addsub}, "
        f"nope={cfg.use_nope}, yarn={cfg.yarn_scale}, loops={cfg.num_loops}, best_of_k={args.best_of_k}, self_cons={args.self_consistency})"
    )
    print(f"{'split':<12} {'fmt':>7} {'ans':>7} {'steps':>7} {'em':>7} {'s_ratio':>8}")
    print("-" * 54)
    for split, m in metrics.items():
        print(
            f"{split:<12} {m['format_ok']*100:6.1f}% {m['answer_acc']*100:6.1f}% "
            f"{m['step_valid']*100:6.1f}% {m['exact_match']*100:6.1f}% {m['step_ratio']:8.2f}"
        )

    if args.json_out:
        Path(args.json_out).write_text(json.dumps(metrics, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
