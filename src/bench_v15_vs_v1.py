"""Run v1 benchmark suites (5-split standard + 7-split IQ stress) on MathMind-8M-v1.5."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import torch

from src.bench_iq import build_iq_suite
from src.data import build_eval_suite
from src.train_sft import load_checkpoint
from src.v15_ssa import MathTokenizerV15


@torch.no_grad()
def eval_v15_on_items(
    model: torch.nn.Module,
    tok: MathTokenizerV15,
    items: list[tuple[str, list[str], int]],
    device: torch.device,
    *,
    max_new_tokens: int = 1024,
    batch_size: int = 40,
) -> dict[str, float]:
    ok = 0
    fmt_ok = 0
    n = len(items)
    for i in range(0, n, batch_size):
        chunk = items[i : i + batch_size]
        p_lists = [tok.encode(tok.format_prompt(expr)) for expr, _, _ in chunk]
        max_p = max(len(p) for p in p_lists)
        inp = torch.full((len(chunk), max_p), tok.pad_id, dtype=torch.long, device=device)
        for j, p in enumerate(p_lists):
            inp[j, max_p - len(p) :] = torch.tensor(p, dtype=torch.long, device=device)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            gen, _, _ = model.generate(
                inp,
                max_new_tokens=max_new_tokens,
                temperature=0.0,
                eos_id=tok.eos_id,
                pad_id=tok.pad_id,
            )

        for j, (_expr, _steps, ans) in enumerate(chunk):
            new_ids = gen[j, max_p:].tolist()
            has_eos = tok.eos_id in new_ids
            if has_eos:
                new_ids = new_ids[: new_ids.index(tok.eos_id)]
            decoded = tok.decode(new_ids, skip_special=False)
            pred = tok.extract_answer(decoded, reverse_cot_digits=True)
            if pred is not None and has_eos:
                fmt_ok += 1
            if pred == ans:
                ok += 1

    return {
        "n": n,
        "format_ok": round(fmt_ok / max(1, n), 4),
        "answer_acc": round(ok / max(1, n), 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, default="runs/mathmind_8m_v15_stage_a_plus.pt")
    ap.add_argument("--out-json", type=str, default="runs/bench_v15_vs_v1.json")
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--batch-size", type=int, default=10)
    ap.add_argument("--device", type=str, default="auto")
    args = ap.parse_args()

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    model, _cfg, _meta = load_checkpoint(Path(args.ckpt), device)
    model.eval()
    tok = MathTokenizerV15()
    t0 = time.perf_counter()

    # 1. Standard 5-split matrix (exact same seed=1234, n=40 as compare_v5_soup.json)
    std_suite = build_eval_suite(n_per_split=40, seed=1234)
    std_res: dict[str, dict[str, float]] = {}
    print("=== 5-Split Standard Matrix (n=40/split, seed=1234) ===")
    for name, items in std_suite.items():
        r = eval_v15_on_items(model, tok, items, device, max_new_tokens=args.max_new_tokens, batch_size=args.batch_size)
        std_res[name] = r
        print(f"  {name:14s}: ans={r['answer_acc']*100:5.1f}% | fmt={r['format_ok']*100:5.1f}%")
    std_mean = round(sum(v["answer_acc"] for v in std_res.values()) / len(std_res), 4)
    print(f"  MEAN (5-split): {std_mean*100:.1f}%\n")

    # 2. 7-Split Unseen IQ Stress Suite (exact same seed=2026, n=50 as iq_soup_v5_2048.json)
    iq_suite = build_iq_suite(n_per_split=50, seed=2026, include_extra_ood=True)
    iq_res: dict[str, dict[str, float]] = {}
    print("=== 7-Split Unseen IQ Stress Suite (n=50/split, seed=2026) ===")
    for name, items in iq_suite.items():
        r = eval_v15_on_items(model, tok, items, device, max_new_tokens=args.max_new_tokens, batch_size=args.batch_size)
        iq_res[name] = r
        print(f"  {name:16s}: ans={r['answer_acc']*100:5.1f}% | fmt={r['format_ok']*100:5.1f}%")
    base5_keys = ["digits_6_8", "ops_10_14", "stress_all_neg", "hard_div_only", "extreme_mix"]
    iq_base5 = round(sum(iq_res[k]["answer_acc"] for k in base5_keys) / len(base5_keys), 4)
    iq_all7 = round(sum(v["answer_acc"] for v in iq_res.values()) / len(iq_res), 4)
    print(f"  MEAN base-5: {iq_base5*100:.1f}% | all-7: {iq_all7*100:.1f}%")

    out = {
        "ckpt": args.ckpt,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "standard_5split": {"mean_ans": std_mean, "splits": std_res},
        "iq_7split": {"mean_base5": iq_base5, "mean_all7": iq_all7, "splits": iq_res},
    }
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved -> {out_p} ({out['elapsed_s']}s)")


if __name__ == "__main__":
    main()
