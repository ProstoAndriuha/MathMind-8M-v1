"""Strict unseen OOD / stress-test ('IQ') benchmark suite for MathMind publication."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch

from src.data import DifficultySpec, generate_problem
from src.eval_ood import evaluate_best_of_k, evaluate_step_search, evaluate_suite
from src.tokenizer import MathTokenizer
from src.train_sft import load_checkpoint


def build_iq_suite(
    n_per_split: int = 50,
    seed: int = 2026,
    *,
    scratchpad_mul: bool = False,
    scratchpad_div: bool = False,
    scratchpad_addsub: bool = False,
    include_extra_ood: bool = False,
) -> dict[str, list[tuple[str, list[str], int]]]:
    """Build strictly harder OOD splits beyond standard v2/v3 training ranges."""
    rng = random.Random(seed)
    specs = (
        DifficultySpec(
            "digits_6_8",
            min_ops=1,
            max_ops=2,
            min_digits=6,
            max_digits=8,
            allow_negative=True,
            max_abs_result=10**14,
        ),
        DifficultySpec(
            "ops_10_14",
            min_ops=10,
            max_ops=14,
            min_digits=1,
            max_digits=3,
            allow_negative=True,
            max_abs_result=10**10,
        ),
        DifficultySpec(
            "stress_all_neg",
            min_ops=4,
            max_ops=6,
            min_digits=2,
            max_digits=4,
            allow_negative=True,
            neg_prob=0.95,
            max_abs_result=10**10,
        ),
        DifficultySpec(
            "hard_div_only",
            min_ops=1,
            max_ops=2,
            min_digits=3,
            max_digits=5,
            allow_negative=True,
            ops=("/",),
            max_abs_result=10**10,
        ),
        DifficultySpec(
            "extreme_mix",
            min_ops=6,
            max_ops=8,
            min_digits=4,
            max_digits=5,
            allow_negative=True,
            max_abs_result=10**12,
        ),
    )
    if include_extra_ood:
        specs = specs + (
            DifficultySpec(
                "digits_9_10",
                min_ops=1,
                max_ops=2,
                min_digits=9,
                max_digits=10,
                allow_negative=True,
                max_abs_result=10**18,
            ),
            DifficultySpec(
                "ops_15_20",
                min_ops=15,
                max_ops=20,
                min_digits=1,
                max_digits=3,
                allow_negative=True,
                max_abs_result=10**12,
            ),
        )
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


def main() -> None:
    p = argparse.ArgumentParser(description="Run strict unseen OOD stress benchmark on MathMind checkpoints")
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--n", type=int, default=50)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--max-new-tokens", type=int, default=640)
    p.add_argument("--best-of-k", type=int, default=1)
    p.add_argument("--self-consistency", action="store_true", help="Majority vote by parsed answer within Best-of-K")
    p.add_argument("--step-search", action="store_true", help="Enable live step-level AST backtracking search")
    p.add_argument("--step-retries", type=int, default=4)
    p.add_argument("--temperature", type=float, default=0.6)
    p.add_argument("--extra-ood", action="store_true", help="Include strictly unseen digits_9_10 and ops_15_20 splits")
    p.add_argument("--json-out", type=str, default="")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = MathTokenizer()
    model, cfg, meta = load_checkpoint(Path(args.ckpt), device)
    rev = bool(meta.get("reverse_cot_digits", False))
    mul_sp = bool(meta.get("scratchpad_mul", False))
    div_sp = bool(meta.get("scratchpad_div", False))
    addsub_sp = bool(meta.get("scratchpad_addsub", False))

    suite = build_iq_suite(
        n_per_split=args.n,
        seed=args.seed,
        scratchpad_mul=mul_sp,
        scratchpad_div=div_sp,
        scratchpad_addsub=addsub_sp,
        include_extra_ood=args.extra_ood,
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
            scratchpad_mul=mul_sp,
            scratchpad_div=div_sp,
            scratchpad_addsub=addsub_sp,
        )
    elif args.best_of_k > 1:
        bok_bs = 4 if args.max_new_tokens > 1024 else 8 if args.max_new_tokens > 640 else 16
        metrics = evaluate_best_of_k(
            model,
            tok,
            suite,
            device=device,
            k=args.best_of_k,
            temperature=args.temperature,
            reverse_cot_digits=rev,
            scratchpad_mul=mul_sp,
            scratchpad_div=div_sp,
            scratchpad_addsub=addsub_sp,
            max_new_tokens=args.max_new_tokens,
            batch_size=bok_bs,
            majority_vote=args.self_consistency,
        )
    else:
        metrics = evaluate_suite(
            model,
            tok,
            suite,
            device=device,
            reverse_cot_digits=rev,
            scratchpad_mul=mul_sp,
            scratchpad_div=div_sp,
            scratchpad_addsub=addsub_sp,
            max_new_tokens=args.max_new_tokens,
        )

    print(
        f"IQ Stress Suite: {args.ckpt} (params={model.num_parameters():,}, "
        f"rev={rev}, mul={mul_sp}, div={div_sp}, addsub={addsub_sp}, "
        f"nope={cfg.use_nope}, yarn={cfg.yarn_scale}, loops={cfg.num_loops}, best_of_k={args.best_of_k}, self_cons={args.self_consistency})"
    )
    has_sc = args.best_of_k > 1 and not args.step_search
    if has_sc:
        print(f"{'split':<16} {'fmt':>7} {'ans':>7} {'pureSC':>7} {'pass@K':>7} {'steps':>7} {'em':>7} {'s_ratio':>8}")
        print("-" * 74)
        for k, m in metrics.items():
            print(
                f"{k:<16} {m['format_ok']*100:6.1f}% {m['answer_acc']*100:6.1f}% "
                f"{m.get('pure_sc_ans', 0.0)*100:6.1f}% {m.get('pass_at_k_ans', 0.0)*100:6.1f}% "
                f"{m['step_valid']*100:6.1f}% {m['exact_match']*100:6.1f}% {m['step_ratio']:8.2f}"
            )
    else:
        print(f"{'split':<16} {'fmt':>7} {'ans':>7} {'steps':>7} {'em':>7} {'s_ratio':>8}")
        print("-" * 58)
        for k, m in metrics.items():
            print(
                f"{k:<16} {m['format_ok']*100:6.1f}% {m['answer_acc']*100:6.1f}% "
                f"{m['step_valid']*100:6.1f}% {m['exact_match']*100:6.1f}% {m['step_ratio']:8.2f}"
            )
    mean_ans = sum(m["answer_acc"] for m in metrics.values()) / max(1, len(metrics))
    mean_em = sum(m["exact_match"] for m in metrics.values()) / max(1, len(metrics))
    if has_sc:
        mean_pure_sc = sum(m.get("pure_sc_ans", 0.0) for m in metrics.values()) / max(1, len(metrics))
        mean_pass_k = sum(m.get("pass_at_k_ans", 0.0) for m in metrics.values()) / max(1, len(metrics))
        print("-" * 74)
        print(f"{'MEAN':<16} {'':>7} {mean_ans*100:6.1f}% {mean_pure_sc*100:6.1f}% {mean_pass_k*100:6.1f}% {'':>7} {mean_em*100:6.1f}%")
    else:
        mean_pure_sc = None
        mean_pass_k = None
        print("-" * 58)
        print(f"{'MEAN':<16} {'':>7} {mean_ans*100:6.1f}% {'':>7} {mean_em*100:6.1f}%")

    if args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "ckpt": args.ckpt,
            "best_of_k": args.best_of_k,
            "self_consistency": args.self_consistency,
            "n_per_split": args.n,
            "seed": args.seed,
            "mean_ans": mean_ans,
            "mean_em": mean_em,
            "splits": metrics,
        }
        if mean_pure_sc is not None:
            payload["mean_pure_sc_ans"] = mean_pure_sc
            payload["mean_pass_at_k_ans"] = mean_pass_k
        out.write_text(json.dumps(payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
