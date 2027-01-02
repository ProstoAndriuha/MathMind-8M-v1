"""Parallel 8-way architectural ablation for MathMind-8M-v1.5 on Modal H100.

Tests 1 feature at a time from scratch on identical `b_plus` batches (`steps=2500`, `seed=42`):
  1. baseline      : 10L x 2, d=256, 4H, NoPE + Abacus + QK-Norm
  2. +pos_coupling : Cross-Operand Position Coupling role embeddings
  3. +paren_depth  : Paren-Depth embedding (0..16)
  4. +deep_sup     : Deep Supervision on all recurrent loops (0.3*L1 + 0.7*L2)
  5. +diff_attn    : Differential Attention (Diff Transformer)
  6. +resformer    : Value Residual (ResFormer)
  7. +mtp          : Multi-Token Prediction (t+2 head)
  8. +hrm_4x5      : HRM weight sharing (4L x 5 loops, d=384, 6H, ~8.1M params)

All 8 run in parallel via Modal `.map()` (~6-8 min wall-clock total).
"""

from __future__ import annotations

import json
from pathlib import Path
import random
import time
from typing import Any

import modal


app = modal.App("mathmind-v15-arch-ablation")
vol = modal.Volume.from_name("mathmind-translator-vol", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch>=2.5.0")
    .add_local_python_source("src")
)

ABLATION_CONFIGS: list[dict[str, Any]] = [
    {"name": "baseline", "overrides": {}},
    {"name": "+pos_coupling", "overrides": {"use_pos_coupling": True}},
    {"name": "+paren_depth", "overrides": {"use_paren_depth": True}},
    {"name": "+deep_sup", "overrides": {"use_deep_sup": True}},
    {"name": "+diff_attn", "overrides": {"use_diff_attn": True}},
    {"name": "+resformer", "overrides": {"use_resformer": True}},
    {"name": "+mtp", "overrides": {"use_mtp": True}},
    {"name": "+hrm_4x5", "overrides": {"n_layers": 4, "num_loops": 5, "d_model": 384, "n_heads": 6}},
    {"name": "+combo_pc_pd", "overrides": {"use_pos_coupling": True, "use_paren_depth": True}},
    {
        "name": "+combo_hrm_all",
        "overrides": {
            "n_layers": 4,
            "num_loops": 5,
            "d_model": 384,
            "n_heads": 6,
            "use_pos_coupling": True,
            "use_paren_depth": True,
            "use_deep_sup": True,
        },
    },
]


@app.function(image=image, gpu="H100", timeout=2400, volumes={"/vol": vol})
def run_one_ablation(
    spec: dict[str, Any],
    *,
    steps: int = 2500,
    batch_size: int = 128,
    lr: float = 8e-4,
    max_seq_len: int = 768,
    seed: int = 42,
) -> dict[str, Any]:
    import torch

    from src.bench_iq import build_iq_suite
    from src.data import build_eval_suite
    from src.modal_v15_train import _cosine_lr_scale, _eval_suite, _make_batch
    from src.model import MathTransformer, ModelConfig
    from src.v15_ssa import (
        MathTokenizerV15,
        SSATrace,
        build_v15_edge_suite,
        build_v15_stage_b_suite,
    )

    name = spec["name"]
    overrides = spec["overrides"]

    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")

    tok = MathTokenizerV15()
    cfg_kwargs: dict[str, Any] = dict(
        vocab_size=tok.vocab_size,
        d_model=256,
        n_layers=10,
        n_heads=4,
        max_seq_len=1024,
        dropout=0.0,
        use_nope=True,
        use_abacus=True,
        abacus_max_pos=128,
        abacus_max_offset=32,
        num_loops=2,
        qk_norm=True,
        digit_token_ids=tuple(tok.digit_ids),
        pad_id=tok.pad_id,
        eos_id=tok.eos_id,
    )
    cfg_kwargs.update(overrides)
    cfg = ModelConfig(**cfg_kwargs)
    model = MathTransformer(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[{name}] START | params={n_params:,} | overrides={overrides}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.01, fused=True)
    warmup_steps = min(200, steps // 10)
    rng = random.Random(seed)

    t0 = time.perf_counter()
    model.train()
    running_loss = 0.0
    for step in range(1, steps + 1):
        scale = _cosine_lr_scale(step - 1, steps, warmup_steps)
        for pg in opt.param_groups:
            pg["lr"] = lr * scale

        inp, tgt = _make_batch(rng, tok, batch_size, max_seq_len, device, curriculum="b_plus")
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss = model.compute_loss(inp, tgt)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        running_loss += float(loss.item())
        if step % 500 == 0 or step == 1:
            avg = running_loss / (500 if step % 500 == 0 else 1)
            print(f"[{name}] step {step:4d}/{steps} | loss={avg:.4f} | {time.perf_counter()-t0:.1f}s", flush=True)
            if step % 500 == 0:
                running_loss = 0.0

    train_s = round(time.perf_counter() - t0, 1)

    # Full unified evaluation
    edge_suite = build_v15_edge_suite(n_per_bucket=50, seed=9999)
    edge_res = _eval_suite(model, tok, edge_suite, device, max_new_tokens=512, batch_size=50)

    v1_raw = build_eval_suite(n_per_split=40, seed=1234)
    v1_suite = {f"v1_{k}": [SSATrace(expr=e, steps=[], answer=a, num_regs=0) for e, _, a in v] for k, v in v1_raw.items()}
    v1_res = _eval_suite(model, tok, v1_suite, device, max_new_tokens=640, batch_size=40)

    sb_suite = build_v15_stage_b_suite(n_per_bucket=50, seed=9001)
    sb_res = _eval_suite(model, tok, sb_suite, device, max_new_tokens=640, batch_size=50)

    iq_raw = build_iq_suite(n_per_split=50, seed=2026, include_extra_ood=True)
    iq_suite = {k: [SSATrace(expr=e, steps=[], answer=a, num_regs=0) for e, _, a in v] for k, v in iq_raw.items()}
    iq_res = _eval_suite(model, tok, iq_suite, device, max_new_tokens=1024, batch_size=25)

    base5_keys = ["digits_6_8", "ops_10_14", "stress_all_neg", "hard_div_only", "extreme_mix"]
    iq_base5 = round(sum(iq_res[k]["acc"] for k in base5_keys) / len(base5_keys), 4)
    iq_all7 = round(sum(iq_res[k]["acc"] for k in iq_raw.keys()) / len(iq_raw), 4)

    composite = round(
        0.25 * edge_res["overall"]["acc"]
        + 0.25 * v1_res["overall"]["acc"]
        + 0.20 * sb_res["overall"]["acc"]
        + 0.30 * iq_all7,
        4,
    )

    out = {
        "name": name,
        "params": n_params,
        "overrides": overrides,
        "train_s": train_s,
        "total_s": round(time.perf_counter() - t0, 1),
        "composite": composite,
        "edge350": edge_res["overall"]["acc"],
        "v1_5split": v1_res["overall"]["acc"],
        "stage_b100": sb_res["overall"]["acc"],
        "iq_base5": iq_base5,
        "iq_all7": iq_all7,
        "iq_splits": {k: iq_res[k]["acc"] for k in iq_raw.keys()},
        "edge_splits": {k: edge_res[k]["acc"] for k in edge_suite.keys()},
        "sb_splits": {k: sb_res[k]["acc"] for k in sb_suite.keys()},
    }
    print(
        f"[{name}] DONE ({out['total_s']}s) | comp={composite*100:.2f}% | "
        f"edge={out['edge350']*100:.1f}% | v1={out['v1_5split']*100:.1f}% | "
        f"sb100={out['stage_b100']*100:.1f}% | iq_b5={iq_base5*100:.1f}% | iq_7={iq_all7*100:.1f}%",
        flush=True,
    )
    return out


@app.local_entrypoint()
def main(
    steps: int = 2500,
    batch_size: int = 128,
    lr: float = 8e-4,
    out_json: str = "runs/v15_arch_ablation_8way.json",
) -> None:
    results = list(
        run_one_ablation.map(
            ABLATION_CONFIGS,
            kwargs={"steps": steps, "batch_size": batch_size, "lr": lr},
        )
    )
    results_sorted = sorted(results, key=lambda r: r["composite"], reverse=True)
    out_p = Path(out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(results_sorted, indent=2) + "\n", encoding="utf-8")

    print("\n=== 8-WAY ARCHITECTURE ABLATION LEADERBOARD ===")
    for r in results_sorted:
        print(
            f"  {r['name']:15s} | params={r['params']:9,} | comp={r['composite']*100:5.2f}% | "
            f"edge={r['edge350']*100:5.1f}% | v1={r['v1_5split']*100:5.1f}% | "
            f"sb100={r['stage_b100']*100:5.1f}% | iq_b5={r['iq_base5']*100:5.1f}% | "
            f"iq_7={r['iq_all7']*100:5.1f}% | d68={r['iq_splits']['digits_6_8']*100:4.1f}% | "
            f"o15={r['iq_splits']['ops_15_20']*100:4.1f}%"
        )
    print(f"Saved -> {out_p}")
