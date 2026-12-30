"""MathIQ-Bench: Structural & Algorithmic Mathematical Intelligence Benchmark.

Unlike random scale-extrapolation tests (more digits / more ops), MathIQ-Bench probes
6 distinct cognitive & algorithmic dimensions of mathematical reasoning within exact
integer arithmetic (apples-to-apples across MathMind-8M-v1 and external 32M-3B LLMs):

  1. carry_domino            — 4-7 digit cascading carry/borrow chains (99999 + k, 100000 - k, 9999 * k)
  2. deep_nesting            — Deeply nested parentheses (depth 4-6) testing recursive stack tracking
  3. zero_quotient_div       — Exact divisions with >=2 internal zeros in the quotient (e.g. 20081, -40005)
  4. precedence_chains       — Flat PEMDAS, left-associative subtraction/division, & multi-negation traps
  5. cancellation_invariants — Algebraic cancellation & zero-collapse ((A*B) - (A*B) + C, (A*B)*0 + C)
  6. equiv_consistency       — 25 base problems x 3 isomorphic rewrites (75 exprs); measures BOTH exact
                               accuracy AND 3/3 Structural Invariance (all 3 forms solved identically).
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch

from src.ast_math import eval_exact, format_ast, generate_trace, parse_expr
from src.eval_ood import evaluate_suite
from src.tokenizer import MathTokenizer
from src.train_sft import load_checkpoint


def _canon_item(
    raw_expr: str,
    *,
    scratchpad_mul: bool = False,
    scratchpad_div: bool = False,
    scratchpad_addsub: bool = False,
) -> tuple[str, list[str], int]:
    tree = parse_expr(raw_expr)
    expr = format_ast(tree)
    val = eval_exact(tree)
    steps, check_val = generate_trace(
        expr,
        scratchpad_mul=scratchpad_mul,
        scratchpad_div=scratchpad_div,
        scratchpad_addsub=scratchpad_addsub,
    )
    if check_val != val:
        raise RuntimeError(f"Trace mismatch on {expr}: {check_val} != {val}")
    return expr, steps, val


def _gen_carry_domino(rng: random.Random, n: int) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    while len(out) < n:
        kind = rng.choice(["add_9s", "sub_pow10", "sub_near", "mul_9s", "neg_domino"])
        k = rng.randint(4, 7)
        p10 = 10**k
        if kind == "add_9s":
            a = p10 - rng.randint(1, 9)
            b = rng.randint(10, 999) if rng.random() < 0.7 else rng.randint(1, 9)
            if rng.random() < 0.4:
                c = rng.randint(1, 99)
                raw = f"{a} + {b} - {c}"
            else:
                raw = f"{a} + {b}"
        elif kind == "sub_pow10":
            a = p10 + rng.randint(0, 9)
            b = rng.randint(10, 9999)
            raw = f"{a} - {b}"
        elif kind == "sub_near":
            a = p10 + rng.randint(1, 50)
            b = p10 - rng.randint(1, 50)
            raw = f"{a} - {b}" if rng.random() < 0.5 else f"{b} - {a}"
        elif kind == "mul_9s":
            d = rng.randint(3, 5)
            a = 10**d - rng.randint(1, 3)
            b = rng.randint(11, 999)
            raw = f"{a} * {b}"
        else:
            a = -(p10 - rng.randint(1, 9))
            b = -rng.randint(10, 999)
            c = rng.randint(1, 50)
            raw = f"{a} + {b} + {c}"
        expr = format_ast(parse_expr(raw))
        if expr not in seen:
            seen.add(expr)
            out.append(expr)
    return out


def _gen_deep_nesting(rng: random.Random, n: int) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    while len(out) < n:
        depth = rng.randint(4, 6)
        a = rng.randint(-40, 60)
        b = rng.randint(1, 40)
        op0 = rng.choice(["+", "-"])
        raw = f"({a} {op0} {b})"
        for lvl in range(1, depth):
            c = rng.randint(2, 9) if lvl % 2 == 1 else rng.randint(5, 80)
            if lvl % 2 == 1:
                op = rng.choice(["*", "+", "-"])
                raw = f"({raw} {op} {c})" if rng.random() < 0.5 else f"({c} {op} {raw})"
            else:
                op = rng.choice(["+", "-"])
                if rng.random() < 0.5:
                    raw = f"({c} {op} {raw})"
                else:
                    raw = f"({raw} {op} {c})"
        # Add one outer non-trivial step to keep depth >= 4 after canonical formatting.
        tail = rng.randint(1, 50)
        raw = f"{raw} - {tail}" if rng.random() < 0.5 else f"{tail} - {raw}"
        tree = parse_expr(raw)
        val = eval_exact(tree)
        if abs(val) > 10**9:
            continue
        expr = format_ast(tree)
        # Verify genuine parenthesis nesting depth >= 3.
        cur = mx = 0
        for ch in expr:
            if ch == "(":
                cur += 1
                mx = max(mx, cur)
            elif ch == ")":
                cur -= 1
        if mx < 3 or expr in seen:
            continue
        seen.add(expr)
        out.append(expr)
    return out


def _gen_zero_quotient_div(rng: random.Random, n: int) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    while len(out) < n:
        # Construct quotient with >= 2 internal zeros, e.g. 20081, 10405, 30007.
        d1 = rng.randint(1, 9)
        d_last = rng.randint(1, 9)
        pattern = rng.choice(["d00d", "d00dd", "d0d0d", "d000d"])
        if pattern == "d00d":
            q = d1 * 1000 + d_last
        elif pattern == "d00dd":
            q = d1 * 10000 + rng.randint(10, 99)
        elif pattern == "d0d0d":
            q = d1 * 10000 + rng.randint(1, 9) * 100 + d_last
        else:
            q = d1 * 10000 + d_last
        if rng.random() < 0.4:
            q = -q
        divisor = rng.randint(3, 39)
        if rng.random() < 0.35:
            divisor = -divisor
        dividend = q * divisor
        if abs(dividend) > 10**8:
            continue
        if rng.random() < 0.55:
            raw = f"{dividend} / {divisor}"
        else:
            extra = rng.randint(-500, 500)
            op = rng.choice(["+", "-"])
            raw = f"{dividend} / {divisor} {op} {extra}"
        expr = format_ast(parse_expr(raw))
        if expr not in seen:
            seen.add(expr)
            out.append(expr)
    return out


def _gen_precedence_chains(rng: random.Random, n: int) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    while len(out) < n:
        kind = rng.choice(["left_sub", "left_div", "pemdas_mix", "sign_maze"])
        if kind == "left_sub":
            nums = [rng.randint(10, 300) for _ in range(rng.randint(5, 7))]
            raw = " - ".join(str(x) for x in nums)
        elif kind == "left_div":
            c = rng.randint(2, 12)
            b = rng.randint(2, 12)
            q = rng.randint(2, 40) * (1 if rng.random() < 0.6 else -1)
            a = q * b * c
            d = rng.randint(10, 200)
            op = rng.choice(["+", "-"])
            raw = f"{a} / {b} / {c} {op} {d}"
        elif kind == "pemdas_mix":
            a = rng.randint(20, 200)
            b = rng.randint(3, 40)
            c = rng.randint(3, 40)
            e = rng.randint(2, 15)
            d = e * rng.randint(3, 50)
            f = rng.randint(10, 200)
            raw = f"{a} - {b} * {c} - {d} / {e} + {f}"
        else:
            a = rng.randint(-150, 150)
            b = -rng.randint(10, 150)
            c = -rng.randint(3, 35)
            d = -rng.randint(3, 35)
            e = -rng.randint(10, 150)
            raw = f"{a} - {b} - {c} * {d} - {e}"
        expr = format_ast(parse_expr(raw))
        if expr not in seen:
            seen.add(expr)
            out.append(expr)
    return out


def _gen_cancellation_invariants(rng: random.Random, n: int) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    while len(out) < n:
        kind = rng.choice(["mul_cancel", "add_cancel", "zero_mul", "diff_zero_mul"])
        if kind == "mul_cancel":
            a = rng.randint(120, 9999)
            b = rng.randint(12, 999)
            c = rng.randint(-999, 999)
            raw = f"({a} * {b}) - ({a} * {b}) + {c}"
        elif kind == "add_cancel":
            a = rng.randint(10000, 99999)
            b = rng.randint(10000, 99999)
            c = rng.randint(-500, 500)
            raw = f"(({a} + {b}) - {a}) - {b} + {c}"
        elif kind == "zero_mul":
            a = rng.randint(1000, 99999)
            b = rng.randint(100, 9999)
            c = rng.randint(-999, 999)
            raw = f"({a} * {b}) * 0 + {c}"
        else:
            a = rng.randint(1000, 9999)
            b = rng.randint(1000, 9999)
            c = rng.randint(100, 999)
            d = rng.randint(-999, 999)
            raw = f"({a} - {a}) * ({b} + {c}) + {d}"
        expr = format_ast(parse_expr(raw))
        if expr not in seen:
            seen.add(expr)
            out.append(expr)
    return out


def _gen_equiv_triplets(rng: random.Random, n_triplets: int) -> list[tuple[str, str, str]]:
    triplets: list[tuple[str, str, str]] = []
    seen: set[tuple[str, str, str]] = set()
    while len(triplets) < n_triplets:
        kind = rng.choice(["distrib", "assoc_comm", "neg_distrib"])
        if kind == "distrib":
            a = rng.randint(12, 99)
            b = rng.randint(20, 400)
            c = rng.randint(20, 400)
            d = rng.randint(10, 500)
            f1 = f"{a} * ({b} + {c}) - {d}"
            f2 = f"({c} + {b}) * {a} - {d}"
            f3 = f"{a} * {b} + {a} * {c} - {d}"
        elif kind == "assoc_comm":
            a = rng.randint(100, 2500)
            b = rng.randint(100, 2500)
            c = rng.randint(100, 2500)
            d = rng.randint(10, 99)
            f1 = f"({a} + {b}) - {c} + {d}"
            f2 = f"{b} - {c} + ({d} + {a})"
            f3 = f"{d} + {a} - {c} + {b}"
        else:
            a = rng.randint(11, 89)
            b = rng.randint(30, 350)
            c = rng.randint(30, 350)
            d = rng.randint(10, 400)
            f1 = f"{d} - {a} * ({b} - {c})"
            f2 = f"{d} + {a} * ({c} - {b})"
            f3 = f"{d} - {a} * {b} + {a} * {c}"

        e1 = format_ast(parse_expr(f1))
        e2 = format_ast(parse_expr(f2))
        e3 = format_ast(parse_expr(f3))
        if len({e1, e2, e3}) != 3:
            continue
        v1 = eval_exact(parse_expr(e1))
        v2 = eval_exact(parse_expr(e2))
        v3 = eval_exact(parse_expr(e3))
        if not (v1 == v2 == v3):
            continue
        key = (e1, e2, e3)
        if key not in seen:
            seen.add(key)
            triplets.append(key)
    return triplets


def build_math_iq_suite(
    n_per_split: int = 30,
    n_triplets: int = 25,
    seed: int = 2027,
    *,
    scratchpad_mul: bool = False,
    scratchpad_div: bool = False,
    scratchpad_addsub: bool = False,
) -> tuple[dict[str, list[tuple[str, list[str], int]]], list[tuple[int, int, int]]]:
    """Return (suite_dict, triplet_index_groups_in_equiv_consistency)."""
    rng = random.Random(seed)
    raw_splits = {
        "carry_domino": _gen_carry_domino(rng, n_per_split),
        "deep_nesting": _gen_deep_nesting(rng, n_per_split),
        "zero_quotient_div": _gen_zero_quotient_div(rng, n_per_split),
        "precedence_chains": _gen_precedence_chains(rng, n_per_split),
        "cancellation_invariants": _gen_cancellation_invariants(rng, n_per_split),
    }
    triplets = _gen_equiv_triplets(rng, n_triplets)
    equiv_exprs: list[str] = []
    triplet_groups: list[tuple[int, int, int]] = []
    for e1, e2, e3 in triplets:
        idx = len(equiv_exprs)
        equiv_exprs.extend([e1, e2, e3])
        triplet_groups.append((idx, idx + 1, idx + 2))
    raw_splits["equiv_consistency"] = equiv_exprs

    suite: dict[str, list[tuple[str, list[str], int]]] = {}
    for split_name, exprs in raw_splits.items():
        suite[split_name] = [
            _canon_item(
                e,
                scratchpad_mul=scratchpad_mul,
                scratchpad_div=scratchpad_div,
                scratchpad_addsub=scratchpad_addsub,
            )
            for e in exprs
        ]
    return suite, triplet_groups


@torch.no_grad()
def evaluate_mathmind_iq(
    ckpt_path: Path,
    device: torch.device,
    *,
    n_per_split: int = 30,
    n_triplets: int = 25,
    seed: int = 2027,
    max_new_tokens: int = 2048,
    batch_size: int = 32,
) -> dict[str, object]:
    tok = MathTokenizer()
    model, cfg, meta = load_checkpoint(ckpt_path, device)
    model.eval()
    rev = bool(meta.get("reverse_cot_digits", False))
    mul_sp = bool(meta.get("scratchpad_mul", False))
    div_sp = bool(meta.get("scratchpad_div", False))
    addsub_sp = bool(meta.get("scratchpad_addsub", False))

    suite, triplet_groups = build_math_iq_suite(
        n_per_split=n_per_split,
        n_triplets=n_triplets,
        seed=seed,
        scratchpad_mul=mul_sp,
        scratchpad_div=div_sp,
        scratchpad_addsub=addsub_sp,
    )

    # Evaluate per-item predictions so we can also compute exact 3/3 invariance on equiv_consistency.
    split_acc: dict[str, float] = {}
    split_fmt: dict[str, float] = {}
    equiv_preds: list[tuple[int | None, int]] = []

    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    for split_name, items in suite.items():
        correct = 0
        fmt_ok_n = 0
        for start in range(0, len(items), batch_size):
            chunk = items[start : start + batch_size]
            prompt_ids = [tok.encode(tok.format_prompt(expr)) for expr, _, _ in chunk]
            max_p = max(len(p) for p in prompt_ids)
            batch_t = torch.full((len(chunk), max_p), tok.pad_id, dtype=torch.long, device=device)
            for i, p in enumerate(prompt_ids):
                batch_t[i, max_p - len(p) :] = torch.tensor(p, dtype=torch.long, device=device)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                full_ids, _, _ = model.generate(
                    batch_t,
                    max_new_tokens=max_new_tokens,
                    temperature=0.0,
                    eos_id=tok.eos_id,
                    pad_id=tok.pad_id,
                    use_static_cache=True,
                    use_cuda_graph=(device.type == "cuda"),
                )
            for i, (_, _, gt) in enumerate(chunk):
                gen_ids = full_ids[i, max_p:].tolist()
                raw = tok.decode(gen_ids)
                _, ans_str, fmt_ok = tok.parse_completion(raw, reverse_cot_digits=rev)
                if fmt_ok:
                    fmt_ok_n += 1
                pred_int: int | None = None
                if ans_str is not None:
                    try:
                        pred_int = int(ans_str)
                    except ValueError:
                        pred_int = None
                if pred_int == gt:
                    correct += 1
                if split_name == "equiv_consistency":
                    equiv_preds.append((pred_int, gt))
        split_acc[split_name] = correct / max(1, len(items))
        split_fmt[split_name] = fmt_ok_n / max(1, len(items))

    # Compute 3/3 structural invariance on equiv_consistency.
    inv_correct = 0
    inv_self_consistent = 0
    for i1, i2, i3 in triplet_groups:
        p1, g1 = equiv_preds[i1]
        p2, g2 = equiv_preds[i2]
        p3, g3 = equiv_preds[i3]
        if p1 is not None and p1 == p2 == p3:
            inv_self_consistent += 1
            if p1 == g1 == g2 == g3:
                inv_correct += 1
    invariance_acc = inv_correct / max(1, len(triplet_groups))
    self_consistency_rate = inv_self_consistent / max(1, len(triplet_groups))
    mean_acc = sum(split_acc.values()) / max(1, len(split_acc))

    return {
        "name": f"MathMind-8M-v1 ({ckpt_path.stem})",
        "params": model.num_parameters(),
        "splits": split_acc,
        "format_ok": split_fmt,
        "equiv_invariance_3of3": invariance_acc,
        "equiv_self_consistent_3of3": self_consistency_rate,
        "mean_acc": mean_acc,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Run MathIQ-Bench cognitive arithmetic intelligence suite")
    p.add_argument("--ckpt", type=str, default="runs/soup_v5.pt")
    p.add_argument("--n", type=int, default=30)
    p.add_argument("--n-triplets", type=int, default=25)
    p.add_argument("--seed", type=int, default=2027)
    p.add_argument("--max-new-tokens", type=int, default=2048)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--json-out", type=str, default="runs/math_iq_soup_v5.json")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    res = evaluate_mathmind_iq(
        Path(args.ckpt),
        device,
        n_per_split=args.n,
        n_triplets=args.n_triplets,
        seed=args.seed,
        max_new_tokens=args.max_new_tokens,
        batch_size=args.batch_size,
    )
    print(f"\n=== MathIQ-Bench: {res['name']} ===")
    for k, v in res["splits"].items():  # type: ignore[union-attr]
        fmt = res["format_ok"][k]  # type: ignore[index]
        print(f"  {k:<24} acc={v*100:5.1f}%  fmt={fmt*100:5.1f}%")
    print(f"  {'equiv_invariance (3/3)':<24} {float(res['equiv_invariance_3of3'])*100:5.1f}%  (self-consistent: {float(res['equiv_self_consistent_3of3'])*100:5.1f}%)")
    print(f"  {'MEAN (6 cognitive splits)':<24} {float(res['mean_acc'])*100:5.1f}%")

    if args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(f"Saved: {out}")


if __name__ == "__main__":
    main()
