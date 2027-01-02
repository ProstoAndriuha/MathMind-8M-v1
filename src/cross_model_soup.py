"""Cross-Model Soup with automatic `mtp_*` key stripping and grid-search evaluation.

Supports averaging checkpoints where one model was trained with `--use-mtp` (auxiliary
`mtp_proj` / `mtp_head` keys) and another without it, by stripping `mtp_*` keys and
setting `use_mtp=False` in the merged `ModelConfig`.
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path
from typing import Any

import torch

from src.bench_math_iq import build_math_iq_suite
from src.bench_v15_final import eval_suite_greedy
from src.data import build_eval_suite
from src.model import MathTransformer, ModelConfig
from src.train_sft import save_checkpoint
from src.v15_ssa import MathTokenizerV15, build_v15_edge_suite
from src.v15_wave2 import MathTokenizerV15W2, build_v15_w2_eval_suite


def _strip_mtp_keys(state: dict[str, torch.Tensor]) -> tuple[dict[str, torch.Tensor], list[str]]:
    dropped = [k for k in state if k.startswith("mtp_")]
    clean = {k: v for k, v in state.items() if not k.startswith("mtp_")}
    return clean, dropped


def merge_cross_model_soup(
    ckpts: list[Path],
    weights: list[float],
    out_path: Path,
    *,
    strip_mtp: bool = True,
) -> tuple[Path, dict[str, Any]]:
    if len(ckpts) < 2:
        raise ValueError("Provide at least 2 checkpoints to average.")
    if len(weights) != len(ckpts):
        raise ValueError(f"weights length ({len(weights)}) != ckpts length ({len(ckpts)}).")
    total_w = sum(weights)
    if total_w <= 0:
        raise ValueError("weights must sum to a positive value.")
    norm_w = [w / total_w for w in weights]

    loaded = [torch.load(p, map_location="cpu", weights_only=False) for p in ckpts]
    states: list[dict[str, torch.Tensor]] = []
    dropped_per_ckpt: list[list[str]] = []

    any_no_mtp = any(not bool(item["model_config"].get("use_mtp", False)) for item in loaded)
    do_strip = strip_mtp or any_no_mtp

    for item in loaded:
        st = dict(item["model_state"])
        if do_strip:
            st, dropped = _strip_mtp_keys(st)
        else:
            dropped = []
        states.append(st)
        dropped_per_ckpt.append(dropped)

    base_keys = set(states[0].keys())
    for idx, st in enumerate(states[1:], start=1):
        diff_a = base_keys - set(st.keys())
        diff_b = set(st.keys()) - base_keys
        if diff_a or diff_b:
            raise ValueError(
                f"Key mismatch between ckpt[0] and ckpt[{idx}]: "
                f"only_in_0={sorted(diff_a)[:8]}, only_in_{idx}={sorted(diff_b)[:8]}"
            )
        for k in base_keys:
            if states[0][k].shape != st[k].shape:
                raise ValueError(f"Shape mismatch on {k}: {states[0][k].shape} vs {st[k].shape}")

    cfg_dict = dict(loaded[0]["model_config"])
    if do_strip:
        cfg_dict["use_mtp"] = False
    base_cfg = ModelConfig.from_dict(cfg_dict)

    avg_state: dict[str, torch.Tensor] = {}
    for k, t0 in states[0].items():
        if t0.is_floating_point():
            acc = torch.zeros_like(t0, dtype=torch.float32)
            for st, w in zip(states, norm_w):
                acc += w * st[k].float()
            avg_state[k] = acc.to(t0.dtype)
        else:
            avg_state[k] = t0.clone()

    model = MathTransformer(base_cfg)
    model.load_state_dict(avg_state, strict=True)

    base_meta = dict(loaded[0].get("meta", {}))
    soup_meta = {
        **base_meta,
        "stage": "cross_model_soup",
        "sources": [str(p) for p in ckpts],
        "weights": norm_w,
        "stripped_mtp_keys": dropped_per_ckpt,
        "use_mtp": bool(base_cfg.use_mtp),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_checkpoint(out_path, model, base_cfg, soup_meta)
    out_path.with_suffix(".json").write_text(json.dumps(soup_meta, indent=2), encoding="utf-8")
    return out_path, soup_meta


def _quick_eval_ckpt(ckpt_path: Path, device: torch.device, batch_size: int = 32) -> dict[str, Any]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ModelConfig.from_dict(ckpt["model_config"])
    model = MathTransformer(cfg).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    tok = MathTokenizerV15W2() if cfg.vocab_size >= 78 else MathTokenizerV15()

    v1_suite = build_eval_suite(n_per_split=40, seed=1337)
    v1_res, _ = eval_suite_greedy(model, tok, v1_suite, device, batch_size=batch_size)

    miq_suite, _triplets = build_math_iq_suite(n_per_split=30, n_triplets=25, seed=2027)
    miq_res, _ = eval_suite_greedy(model, tok, miq_suite, device, batch_size=batch_size)

    edge_suite = build_v15_edge_suite(n_per_bucket=50, seed=9999)
    edge_res, _ = eval_suite_greedy(model, tok, edge_suite, device, batch_size=batch_size)

    w2_suite = build_v15_w2_eval_suite(n_per_bucket=50, seed=202602)
    w2_res, _ = eval_suite_greedy(model, tok, w2_suite, device, batch_size=batch_size)

    v1_acc = v1_res["overall"]["acc"]
    miq_acc = miq_res["overall"]["acc"]
    edge_acc = edge_res["overall"]["acc"]
    w2_acc = w2_res["overall"]["acc"]
    score = 0.35 * v1_acc + 0.35 * miq_acc + 0.15 * edge_acc + 0.15 * w2_acc

    return {
        "ckpt": str(ckpt_path),
        "v1_5split": v1_acc,
        "v1_ok": f"{v1_res['overall']['ok']}/{v1_res['overall']['n']}",
        "mathiq_225": miq_acc,
        "mathiq_ok": f"{miq_res['overall']['ok']}/{miq_res['overall']['n']}",
        "edge350": edge_acc,
        "lzg": edge_res.get("leading_zero_ghosting", {}).get("acc", 0.0),
        "w2_4": w2_acc,
        "composite": round(score, 5),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Cross-Model Soup with mtp_* stripping and grid search")
    p.add_argument("--ckpt-a", type=str, required=True, help="Primary checkpoint (e.g. local polished)")
    p.add_argument("--ckpt-b", type=str, required=True, help="Secondary checkpoint (e.g. Kaggle v2 MTP)")
    p.add_argument("--grid", type=str, default="0.5,0.65,0.75,0.85", help="Comma-separated weights for ckpt-a")
    p.add_argument("--out-dir", type=str, default="runs/v15_cross_soup")
    p.add_argument("--keep-mtp", action="store_true", help="Do not strip mtp_* keys (requires both to have MTP)")
    p.add_argument("--eval", action="store_true", help="Run fast 4-suite eval on each grid point")
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--batch-size", type=int, default=32)
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_a = Path(args.ckpt_a)
    ckpt_b = Path(args.ckpt_b)
    alphas = [float(x.strip()) for x in args.grid.split(",") if x.strip()]
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    t0 = time.perf_counter()
    results: list[dict[str, Any]] = []
    for a in alphas:
        b = round(1.0 - a, 4)
        tag = f"soup_a{int(round(a * 100)):02d}_b{int(round(b * 100)):02d}"
        out_path = out_dir / f"{tag}.pt"
        _, meta = merge_cross_model_soup([ckpt_a, ckpt_b], [a, b], out_path, strip_mtp=not args.keep_mtp)
        dropped_n = [len(d) for d in meta["stripped_mtp_keys"]]
        print(f"[SOUP] {tag} ({a:.2f}/{b:.2f}) | stripped_mtp={dropped_n} -> {out_path}", flush=True)
        if args.eval:
            ev = _quick_eval_ckpt(out_path, device, batch_size=args.batch_size)
            ev["alpha_a"] = a
            ev["alpha_b"] = b
            results.append(ev)
            print(
                f"  -> v1={ev['v1_5split']*100:.2f}% ({ev['v1_ok']}) | "
                f"MathIQ={ev['mathiq_225']*100:.2f}% ({ev['mathiq_ok']}) | "
                f"edge={ev['edge350']*100:.2f}% (lzg={ev['lzg']*100:.1f}%) | "
                f"w2+4={ev['w2_4']*100:.2f}% | score={ev['composite']:.5f}",
                flush=True,
            )

    if args.eval and results:
        results.sort(key=lambda r: (r["v1_5split"] + r["mathiq_225"], r["composite"]), reverse=True)
        best = results[0]
        best_dst = out_dir / "best_cross_soup.pt"
        shutil.copy2(best["ckpt"], best_dst)
        summary = {
            "ckpt_a": str(ckpt_a),
            "ckpt_b": str(ckpt_b),
            "best": best,
            "best_copied_to": str(best_dst),
            "ranked": results,
            "elapsed_s": round(time.perf_counter() - t0, 1),
        }
        (out_dir / "soup_grid_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(
            f"[SOUP BEST] alpha={best['alpha_a']:.2f}/{best['alpha_b']:.2f} | "
            f"v1={best['v1_5split']*100:.2f}% | MathIQ={best['mathiq_225']*100:.2f}% | "
            f"edge={best['edge350']*100:.2f}% -> {best_dst}",
            flush=True,
        )


if __name__ == "__main__":
    main()
