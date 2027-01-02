"""Unified Step 7 & Step 8 Benchmark Runner for MathMind-8M-v1.5 (Greedy + Wave 3 TTC).

Evaluates any MathMind-8M-v1.5 checkpoint (73-token Stage B or 78-token Super-Combo Wave 2) across:
- Table 3 (v1 -> v1.5): `v1_5split` (200), `7-split IQ` (350), `MathIQ-Bench 225` (+ `equiv_invariance 3/3`)
- Table 1 (v1.5 new capabilities): `edge350`, `stage_b100`, `w2` (if 78-tok), `counterfactual`
- Wave 3 TTC (`--ttc-k 8`): `pureSC@K` + `Token-Level Entropy Spikes` on hard splits.
"""

from __future__ import annotations

import argparse
import json
import time
from fractions import Fraction
from pathlib import Path
from typing import Any

import torch

from src.bench_iq import build_iq_suite
from src.bench_math_iq import build_math_iq_suite
from src.data import build_eval_suite
from src.model import MathTransformer, ModelConfig
from src.v15_ssa import MathTokenizerV15, build_v15_edge_suite, build_v15_stage_b_suite
from src.v15_ttc import _extract_any_answer, generate_pure_sc, generate_with_entropy_guard
from src.v15_wave2 import (
    MathTokenizerV15W2,
    build_counterfactual_cases,
    build_v15_w2_eval_suite,
)


def _load_v15_model(ckpt_path: Path, device: torch.device) -> tuple[MathTransformer, Any, ModelConfig, dict[str, Any]]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ModelConfig.from_dict(ckpt["model_config"])
    model = MathTransformer(cfg).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    tok = MathTokenizerV15W2() if cfg.vocab_size >= 78 else MathTokenizerV15()
    return model, tok, cfg, ckpt.get("meta", {})


def _amp_ctx(device: torch.device):
    if device.type != "cuda":
        return torch.amp.autocast("cpu", enabled=False)
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(device)[0] >= 8 else torch.float16
    return torch.amp.autocast("cuda", dtype=dtype)


def _unpack_item(it: Any) -> tuple[str, str]:
    if isinstance(it, (tuple, list)):
        if len(it) == 3:
            return str(it[0]), str(it[2])
        return str(it[0]), str(it[1])
    if isinstance(it, dict):
        return str(it["expr"]), str(it["answer"])
    return str(it.expr), str(it.answer)


def _match_answer(pred_s: str | None, gold_s: str) -> bool:
    if pred_s is None:
        return False
    if gold_s == "<div0>":
        return pred_s == "<div0>"
    try:
        return Fraction(pred_s) == Fraction(gold_s)
    except Exception:
        return pred_s.strip() == gold_s.strip()


@torch.no_grad()
def eval_suite_greedy(
    model: MathTransformer,
    tok: Any,
    suite: dict[str, list[Any]],
    device: torch.device,
    *,
    max_new_tokens: int = 512,
    batch_size: int = 32,
) -> tuple[dict[str, Any], dict[str, list[bool]]]:
    results: dict[str, Any] = {}
    per_item_ok: dict[str, list[bool]] = {}
    tot_ok = 0
    tot_n = 0
    t0 = time.perf_counter()

    for bname, items in suite.items():
        ok_flags: list[bool] = []
        for i in range(0, len(items), batch_size):
            chunk = [_unpack_item(it) for it in items[i : i + batch_size]]
            p_lists = [tok.encode(tok.format_prompt(expr)) for expr, _ in chunk]
            max_p = max(len(p) for p in p_lists)
            inp = torch.full((len(chunk), max_p), tok.pad_id, dtype=torch.long, device=device)
            for j, p in enumerate(p_lists):
                inp[j, max_p - len(p) :] = torch.tensor(p, dtype=torch.long, device=device)
            with _amp_ctx(device):
                gen, _, _ = model.generate(
                    inp,
                    max_new_tokens=max_new_tokens,
                    temperature=0.0,
                    eos_id=tok.eos_id,
                    pad_id=tok.pad_id,
                )
            for j, (_expr, gold_s) in enumerate(chunk):
                new_ids = gen[j, max_p:].tolist()
                if tok.eos_id in new_ids:
                    new_ids = new_ids[: new_ids.index(tok.eos_id)]
                dec = tok.decode(new_ids, skip_special=False)
                pred_s = _extract_any_answer(tok, dec, reverse_cot_digits=True)
                ok_flags.append(_match_answer(pred_s, gold_s))
        ok = sum(ok_flags)
        n = len(items)
        results[bname] = {"ok": ok, "n": n, "acc": round(ok / max(1, n), 4)}
        per_item_ok[bname] = ok_flags
        tot_ok += ok
        tot_n += n

    results["overall"] = {
        "ok": tot_ok,
        "n": tot_n,
        "acc": round(tot_ok / max(1, tot_n), 4),
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    return results, per_item_ok


@torch.no_grad()
def eval_suite_ttc(
    model: MathTransformer,
    tok: Any,
    items: list[Any],
    device: torch.device,
    *,
    k: int = 8,
    max_new_tokens: int = 512,
    run_entropy_guard: bool = True,
    entropy_threshold: float = 1.35,
) -> dict[str, Any]:
    """Compare greedy vs `pureSC@K` vs `Entropy Spikes` on a list of items."""
    t0 = time.perf_counter()
    greedy_ok = 0
    sc_ok = 0
    eg_ok = 0
    total_rollbacks = 0
    total_spikes = 0

    for it in items:
        expr, gold_s = _unpack_item(it)
        p_ids = tok.encode(tok.format_prompt(expr))
        with _amp_ctx(device):
            sc_res = generate_pure_sc(
                model,
                tok,
                p_ids,
                k=k,
                max_new_tokens=max_new_tokens,
                device=device,
            )
        if _match_answer(sc_res["greedy_answer"], gold_s):
            greedy_ok += 1
        if _match_answer(sc_res["answer"], gold_s):
            sc_ok += 1

        if run_entropy_guard:
            with _amp_ctx(device):
                eg_ids, stats = generate_with_entropy_guard(
                    model,
                    tok,
                    p_ids,
                    max_new_tokens=max_new_tokens,
                    entropy_threshold=entropy_threshold,
                    device=device,
                )
            if tok.eos_id in eg_ids:
                eg_ids = eg_ids[: eg_ids.index(tok.eos_id)]
            dec_eg = tok.decode(eg_ids, skip_special=False)
            pred_eg = _extract_any_answer(tok, dec_eg, reverse_cot_digits=True)
            if _match_answer(pred_eg, gold_s):
                eg_ok += 1
            total_rollbacks += stats.n_rollbacks
            total_spikes += stats.n_spikes

    n = max(1, len(items))
    out: dict[str, Any] = {
        "n": len(items),
        "greedy_ok": greedy_ok,
        "greedy_acc": round(greedy_ok / n, 4),
        f"pure_sc_{k}_ok": sc_ok,
        f"pure_sc_{k}_acc": round(sc_ok / n, 4),
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    if run_entropy_guard:
        out["entropy_guard_ok"] = eg_ok
        out["entropy_guard_acc"] = round(eg_ok / n, 4)
        out["total_spikes"] = total_spikes
        out["total_rollbacks"] = total_rollbacks
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="MathMind-8M-v1.5 Step 7 & Step 8 Unified Benchmark")
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--out", type=str, required=True)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--iq-n", type=int, default=50, help="Items per split for 7-split IQ (default 50 -> 350 total)")
    p.add_argument("--edge-n", type=int, default=50, help="Items per bucket for edge350")
    p.add_argument("--w2-n", type=int, default=50, help="Items per bucket for Wave 2 suite")
    p.add_argument("--ttc-k", type=int, default=8, help="K for pureSC@K on hard splits (0 to skip TTC)")
    p.add_argument("--ttc-n", type=int, default=30, help="Max items per hard split for TTC comparison")
    p.add_argument("--skip-entropy-guard", action="store_true")
    args = p.parse_args()

    device = torch.device(args.device)
    ckpt_path = Path(args.ckpt)
    model, tok, cfg, meta = _load_v15_model(ckpt_path, device)
    n_params = sum(p_.numel() for p_ in model.parameters())
    print(f"Loaded {ckpt_path} | params={n_params:,} | vocab={cfg.vocab_size} | device={device}", flush=True)

    report: dict[str, Any] = {
        "ckpt": str(ckpt_path),
        "params": n_params,
        "vocab_size": cfg.vocab_size,
        "config": cfg.to_dict(),
    }

    # 1. Table 3: v1_5split (200)
    v1_suite = build_eval_suite(n_per_split=40, seed=1337)
    v1_res, _ = eval_suite_greedy(model, tok, v1_suite, device, max_new_tokens=args.max_new_tokens, batch_size=args.batch_size)
    report["v1_5split"] = v1_res
    print(f"[v1_5split] overall={v1_res['overall']['acc']*100:.2f}% ({v1_res['overall']['ok']}/{v1_res['overall']['n']})", flush=True)

    # 2. Table 3: 7-split IQ (350)
    iq_suite = build_iq_suite(n_per_split=args.iq_n, seed=4242)
    iq_res, _ = eval_suite_greedy(model, tok, iq_suite, device, max_new_tokens=args.max_new_tokens, batch_size=args.batch_size)
    report["iq_7split"] = iq_res
    print(f"[7-split IQ] overall={iq_res['overall']['acc']*100:.2f}% ({iq_res['overall']['ok']}/{iq_res['overall']['n']})", flush=True)

    # 3. Table 3: MathIQ-Bench 225 (+ equiv_invariance 3/3)
    miq_suite, triplets = build_math_iq_suite(n_per_split=30, n_triplets=25, seed=2027)
    miq_res, miq_flags = eval_suite_greedy(model, tok, miq_suite, device, max_new_tokens=args.max_new_tokens, batch_size=args.batch_size)
    eq_flags = miq_flags["equiv_consistency"]
    trip_ok = sum(1 for i1, i2, i3 in triplets if eq_flags[i1] and eq_flags[i2] and eq_flags[i3])
    miq_res["equiv_invariance_3of3"] = {"ok": trip_ok, "n": len(triplets), "acc": round(trip_ok / max(1, len(triplets)), 4)}
    report["math_iq_225"] = miq_res
    print(
        f"[MathIQ-225] overall={miq_res['overall']['acc']*100:.2f}% ({miq_res['overall']['ok']}/{miq_res['overall']['n']}) | "
        f"equiv_3of3={miq_res['equiv_invariance_3of3']['acc']*100:.1f}%",
        flush=True,
    )

    # 4. Table 1: edge350 + stage_b100
    edge_suite = build_v15_edge_suite(n_per_bucket=args.edge_n, seed=9999)
    edge_res, _ = eval_suite_greedy(model, tok, edge_suite, device, max_new_tokens=args.max_new_tokens, batch_size=args.batch_size)
    report["edge350"] = edge_res
    print(f"[edge350] overall={edge_res['overall']['acc']*100:.2f}% ({edge_res['overall']['ok']}/{edge_res['overall']['n']})", flush=True)

    sb_suite = build_v15_stage_b_suite(n_per_bucket=20, seed=7777)
    sb_res, _ = eval_suite_greedy(model, tok, sb_suite, device, max_new_tokens=args.max_new_tokens, batch_size=args.batch_size)
    report["stage_b100"] = sb_res
    print(f"[stage_b100] overall={sb_res['overall']['acc']*100:.2f}% ({sb_res['overall']['ok']}/{sb_res['overall']['n']})", flush=True)

    # 5. Table 1: Wave 2 + Counterfactual (if 78-token tokenizer)
    if cfg.vocab_size >= 78:
        from src.train_v15_super import eval_counterfactual

        w2_suite = build_v15_w2_eval_suite(n_per_bucket=args.w2_n, seed=202602)
        w2_res, _ = eval_suite_greedy(model, tok, w2_suite, device, max_new_tokens=args.max_new_tokens, batch_size=args.batch_size)
        report["w2_300"] = w2_res
        print(f"[Wave 2] overall={w2_res['overall']['acc']*100:.2f}% ({w2_res['overall']['ok']}/{w2_res['overall']['n']})", flush=True)

        cf_cases = build_counterfactual_cases(n_cases=50, seed=202603)
        amp_dt = (
            (torch.bfloat16 if torch.cuda.get_device_capability(device)[0] >= 8 else torch.float16)
            if device.type == "cuda"
            else None
        )
        cf_res = eval_counterfactual(model, tok, cf_cases, device, batch_size=args.batch_size, amp_dtype=amp_dt)
        report["counterfactual"] = cf_res
        print(f"[Counterfactual] faithfulness={cf_res['faithfulness']*100:.1f}% ({cf_res['followed']}/{cf_res['n']})", flush=True)

    # 6. Wave 3 TTC on hardest splits (`digits_6_8`, `zero_quotient_div`, `deep_nesting`)
    if args.ttc_k > 0:
        ttc_report: dict[str, Any] = {}
        hard_targets: list[tuple[str, list[Any]]] = [
            ("iq_digits_6_8", iq_suite["digits_6_8"][: args.ttc_n]),
            ("miq_zero_quotient_div", miq_suite["zero_quotient_div"][: args.ttc_n]),
            ("miq_deep_nesting", miq_suite["deep_nesting"][: args.ttc_n]),
        ]
        for hname, hitems in hard_targets:
            tres = eval_suite_ttc(
                model,
                tok,
                hitems,
                device,
                k=args.ttc_k,
                max_new_tokens=args.max_new_tokens,
                run_entropy_guard=not args.skip_entropy_guard,
            )
            ttc_report[hname] = tres
            eg_str = f" | ent_guard={tres['entropy_guard_acc']*100:.1f}%" if "entropy_guard_acc" in tres else ""
            print(
                f"[TTC {hname}] greedy={tres['greedy_acc']*100:.1f}% -> "
                f"pureSC@{args.ttc_k}={tres[f'pure_sc_{args.ttc_k}_acc']*100:.1f}%{eg_str}",
                flush=True,
            )
        report["ttc_wave3"] = ttc_report

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved report -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
