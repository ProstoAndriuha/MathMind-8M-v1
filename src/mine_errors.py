"""Error mining & failure bank builder for self-improving MathMind training."""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

import torch

from src.ast_math import (
    InvalidExpressionError,
    evaluate_trace,
    format_ast,
    generate_trace,
    next_canonical_step,
    parse_expr,
)
from src.data import (
    HARD_DIGITS_SPEC,
    HARD_OPS_SPEC,
    ID_SPEC,
    OOD_BOTH_SPEC,
    OOD_DIGITS_SPEC,
    OOD_LONG_SPEC,
    OOD_OPS_SPEC,
    STRESS_SIGNS_SPEC,
    DifficultySpec,
    generate_problem,
)
from src.tokenizer import MathTokenizer
from src.train_sft import load_checkpoint


def classify_failure(
    expr: str,
    steps: list[str] | None,
    verdict_reasons: list[str],
    fmt_ok: bool,
    *,
    scratchpad_mul: bool,
    scratchpad_div: bool = False,
    scratchpad_addsub: bool = False,
) -> tuple[str, str]:
    """Classify the primary failure mode of a wrong completion."""
    if not fmt_ok or steps is None:
        return "format", "bad_format"

    prev = format_ast(parse_expr(expr))
    for st, reason in zip(steps, verdict_reasons):
        if reason.startswith("ok"):
            prev = st
            continue
        if reason in ("step_skip", "noop", "expanded"):
            return reason, reason
        try:
            _, info = next_canonical_step(
                prev,
                scratchpad_mul=scratchpad_mul,
                scratchpad_div=scratchpad_div,
                scratchpad_addsub=scratchpad_addsub,
            )
            op = str(info.get("op", ""))
            left = info.get("left", 0)
            right = info.get("right", 0)
            if op == "*":
                return "mul", reason
            if op == "/":
                return "div", reason
            if op == "+" and (int(left) < 0 or int(right) < 0):
                return "neg_add", reason
            if op == "+":
                return "add", reason
            if op == "-":
                return "sub", reason
            return "unary", reason
        except (InvalidExpressionError, ValueError, TypeError):
            return "syntax", reason
    return "answer_mismatch", "answer_mismatch"


@torch.no_grad()
def mine_errors(
    ckpt_path: Path,
    *,
    n_per_bucket: int = 200,
    seed: int = 777,
    max_new_tokens: int = 768,
    batch_size: int = 64,
    target_scratchpad_mul: bool = False,
    target_scratchpad_div: bool = False,
    target_scratchpad_addsub: bool = False,
    hard_buckets: bool = False,
) -> dict[str, object]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = MathTokenizer()
    model, _, meta = load_checkpoint(ckpt_path, device)
    model.eval()

    rev = bool(meta.get("reverse_cot_digits", False))
    model_mul = bool(meta.get("scratchpad_mul", False))
    model_div = bool(meta.get("scratchpad_div", False))
    model_addsub = bool(meta.get("scratchpad_addsub", False))
    rng = random.Random(seed)

    specs: tuple[DifficultySpec, ...] = (
        ID_SPEC,
        OOD_DIGITS_SPEC,
        OOD_OPS_SPEC,
        OOD_BOTH_SPEC,
        OOD_LONG_SPEC,
        STRESS_SIGNS_SPEC,
        HARD_DIGITS_SPEC,
    )
    if hard_buckets:
        specs = specs + (
            HARD_OPS_SPEC,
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
        )

    items_out: list[dict[str, object]] = []
    cat_counts: Counter[str] = Counter()
    bucket_errors: Counter[str] = Counter()
    bucket_totals: Counter[str] = Counter()
    total_eval = 0

    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    for spec in specs:
        seen: set[str] = set()
        probs: list[tuple[str, int]] = []
        while len(probs) < n_per_bucket:
            expr, _, val = generate_problem(rng, spec, scratchpad_mul=False)
            if expr in seen:
                continue
            seen.add(expr)
            probs.append((expr, val))

        bucket_totals[spec.name] = len(probs)
        total_eval += len(probs)

        for start in range(0, len(probs), batch_size):
            chunk = probs[start : start + batch_size]
            prompt_seqs = [tok.encode(tok.format_prompt(expr)) for expr, _ in chunk]
            max_p = max(len(s) for s in prompt_seqs)
            prompt_t = torch.full((len(chunk), max_p), tok.pad_id, dtype=torch.long, device=device)
            for i, s in enumerate(prompt_seqs):
                prompt_t[i, max_p - len(s) :] = torch.tensor(s, dtype=torch.long, device=device)

            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                full_ids, gen_mask, _ = model.generate(
                    prompt_t,
                    max_new_tokens=max_new_tokens,
                    temperature=0.0,
                    return_logprobs=False,
                )

            for i, (expr, gt) in enumerate(chunk):
                gen_ids = full_ids[i, max_p:].tolist()
                valid_ids = [tid for tid, m in zip(gen_ids, gen_mask[i].tolist()) if m]
                text = tok.decode(valid_ids)
                steps, ans, fmt_ok = tok.parse_completion(text, reverse_cot_digits=rev)
                verdict = evaluate_trace(
                    expr,
                    steps,
                    ans,
                    fmt_ok,
                    scratchpad_mul=model_mul,
                    scratchpad_div=model_div,
                    scratchpad_addsub=model_addsub,
                )
                if verdict.exact_match:
                    continue

                reasons = [sv.reason for sv in verdict.step_verdicts]
                cat, first_reason = classify_failure(
                    expr,
                    steps,
                    reasons,
                    fmt_ok,
                    scratchpad_mul=model_mul,
                    scratchpad_div=model_div,
                    scratchpad_addsub=model_addsub,
                )
                target_steps, check_val = generate_trace(
                    expr,
                    scratchpad_mul=target_scratchpad_mul,
                    scratchpad_div=target_scratchpad_div,
                    scratchpad_addsub=target_scratchpad_addsub,
                )
                if check_val != gt:
                    continue

                cat_counts[cat] += 1
                bucket_errors[spec.name] += 1
                items_out.append(
                    {
                        "expr": expr,
                        "steps": target_steps,
                        "answer": gt,
                        "bucket": spec.name,
                        "category": cat,
                        "reason": first_reason,
                    }
                )

    return {
        "source_ckpt": str(ckpt_path),
        "target_scratchpad_mul": target_scratchpad_mul,
        "target_scratchpad_div": target_scratchpad_div,
        "target_scratchpad_addsub": target_scratchpad_addsub,
        "hard_buckets": hard_buckets,
        "total_evaluated": total_eval,
        "total_errors": len(items_out),
        "error_rate": round(len(items_out) / max(1, total_eval), 4),
        "categories": dict(cat_counts.most_common()),
        "by_bucket": {
            k: {
                "errors": bucket_errors[k],
                "total": bucket_totals[k],
                "acc": round(1.0 - bucket_errors[k] / max(1, bucket_totals[k]), 4),
            }
            for k in bucket_totals
        },
        "items": items_out,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Mine failed problems from a MathMind checkpoint")
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--out", type=str, required=True)
    p.add_argument("--n-per-bucket", type=int, default=200)
    p.add_argument("--seed", type=int, default=777)
    p.add_argument("--max-new-tokens", type=int, default=768)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--target-scratchpad-mul", action="store_true")
    p.add_argument("--target-scratchpad-div", action="store_true")
    p.add_argument("--target-scratchpad-addsub", action="store_true")
    p.add_argument("--hard-buckets", action="store_true")
    args = p.parse_args()

    report = mine_errors(
        Path(args.ckpt),
        n_per_bucket=args.n_per_bucket,
        seed=args.seed,
        max_new_tokens=args.max_new_tokens,
        batch_size=args.batch_size,
        target_scratchpad_mul=args.target_scratchpad_mul,
        target_scratchpad_div=args.target_scratchpad_div,
        target_scratchpad_addsub=args.target_scratchpad_addsub,
        hard_buckets=args.hard_buckets,
    )
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(
        f"Mined {report['total_errors']}/{report['total_evaluated']} failures "
        f"(err_rate={float(report['error_rate'])*100:.1f}%) -> {out_path}"
    )
    print("Categories:", report["categories"])
    for b, stats in dict(report["by_bucket"]).items():  # type: ignore[arg-type]
        print(f"  {b:<14} acc={stats['acc']*100:5.1f}%  errors={stats['errors']}/{stats['total']}")


if __name__ == "__main__":
    main()
