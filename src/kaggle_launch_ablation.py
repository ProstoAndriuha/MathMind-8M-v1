"""Package `src/` as a private Kaggle dataset and launch 2 parallel GPU kernels for the 10-way MathMind-8M-v1.5 ablation."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import sys


USERNAME = "prostoandriuha"
DATASET_SLUG = "mathmind-v15-src"
DATASET_REF = f"{USERNAME}/{DATASET_SLUG}"

SRC_FILES = [
    "__init__.py",
    "ast_math.py",
    "bench_iq.py",
    "data.py",
    "eval_ood.py",
    "model.py",
    "optim.py",
    "tokenizer.py",
    "train_sft.py",
    "v15_ssa.py",
]

KERNEL_SCRIPT = '''"""Kaggle GPU runner for MathMind-8M-v1.5 10-way architectural ablation (supports 1 or 2 GPUs)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

# Add uploaded src dataset to sys.path
SRC_CANDIDATES = [
    Path("/kaggle/input/mathmind-v15-src"),
    Path("/kaggle/input/datasets/prostoandriuha/mathmind-v15-src"),
]
for cand in SRC_CANDIDATES:
    if cand.exists():
        # Copy into working/src so `import src.*` works cleanly
        dst = Path("/kaggle/working/src")
        if not dst.exists():
            dst.mkdir(parents=True, exist_ok=True)
            for p in cand.glob("*.py"):
                (dst / p.name).write_bytes(p.read_bytes())
        break

sys.path.insert(0, "/kaggle/working")

import math
import torch

from src.bench_iq import build_iq_suite
from src.data import build_eval_suite
from src.model import MathTransformer, ModelConfig
from src.v15_ssa import (
    MathTokenizerV15,
    SSATrace,
    build_v15_edge_suite,
    build_v15_stage_b_suite,
    sample_v15_b_trace,
)

BUCKET_QUOTAS_B_PLUS: list[tuple[str, float]] = [
    ("gsm8k_core_fix", 0.22),
    ("ast_general", 0.16),
    ("rational_fractions", 0.15),
    ("ast_hard_long_b", 0.12),
    ("leading_zero_ghosting", 0.10),
    ("ast_hard_digits", 0.08),
    ("round_hundreds_percent", 0.06),
    ("ast_stress_signs", 0.05),
    ("logic_laws", 0.02),
    ("sign_binding", 0.01),
    ("high_live_range", 0.01),
    ("asymmetric_alignment", 0.01),
    ("zero_quotient_div", 0.01),
]


def _cosine_lr_scale(step: int, total_steps: int, warmup_steps: int, min_ratio: float = 0.05) -> float:
    if step < warmup_steps:
        return (step + 1) / max(1, warmup_steps)
    progress = min(max((step - warmup_steps) / max(1, total_steps - warmup_steps), 0.0), 1.0)
    return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * progress))


def _make_batch(rng: random.Random, tok: Any, batch_size: int, max_seq_len: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    counts: list[tuple[str, int]] = []
    assigned = 0
    for name, frac in BUCKET_QUOTAS_B_PLUS:
        c = max(1, int(round(batch_size * frac)))
        counts.append((name, c))
        assigned += c
    counts[0] = (counts[0][0], max(1, counts[0][1] + (batch_size - assigned)))

    seqs: list[list[int]] = []
    targets: list[list[int]] = []
    for bucket, n_items in counts:
        got = 0
        tries = 0
        while got < n_items:
            tries += 1
            if tries > n_items * 20:
                tr = sample_v15_b_trace(rng, "ast_general")
            else:
                try:
                    tr = sample_v15_b_trace(rng, bucket)
                except Exception:
                    continue
            prompt_ids = tok.encode(tok.format_prompt(tr.expr))
            full_ids = tok.encode(tok.format_sample(tr.expr, tr.steps, tr.answer, reverse_cot_digits=True))
            if len(full_ids) > max_seq_len:
                continue
            inp = full_ids[:-1]
            tgt = full_ids[1:]
            prompt_mask_len = max(0, len(prompt_ids) - 1)
            tgt = [-100] * prompt_mask_len + tgt[prompt_mask_len:]
            seqs.append(inp)
            targets.append(tgt)
            got += 1

    max_len = max(len(s) for s in seqs)
    inp_t = torch.full((len(seqs), max_len), tok.pad_id, dtype=torch.long)
    tgt_t = torch.full((len(seqs), max_len), -100, dtype=torch.long)
    for i, (s, t) in enumerate(zip(seqs, targets)):
        inp_t[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        tgt_t[i, : len(t)] = torch.tensor(t, dtype=torch.long)
    return inp_t.to(device), tgt_t.to(device)


@torch.no_grad()
def _eval_suite(
    model: Any,
    tok: Any,
    suite: dict[str, list[Any]],
    device: torch.device,
    *,
    max_new_tokens: int = 512,
    batch_size: int = 25,
    amp_dtype: torch.dtype = torch.float16,
) -> dict[str, Any]:
    from fractions import Fraction
    was_training = model.training
    model.eval()
    results: dict[str, Any] = {}
    total_ok = 0
    total_n = 0
    for bname, traces in suite.items():
        ok = 0
        for i in range(0, len(traces), batch_size):
            chunk = traces[i : i + batch_size]
            p_lists = [tok.encode(tok.format_prompt(tr.expr)) for tr in chunk]
            max_p = max(len(p) for p in p_lists)
            inp = torch.full((len(chunk), max_p), tok.pad_id, dtype=torch.long, device=device)
            for j, p in enumerate(p_lists):
                inp[j, max_p - len(p) :] = torch.tensor(p, dtype=torch.long, device=device)
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                gen, _, _ = model.generate(
                    inp, max_new_tokens=max_new_tokens, temperature=0.0, eos_id=tok.eos_id, pad_id=tok.pad_id
                )
            for j, tr in enumerate(chunk):
                new_ids = gen[j, max_p:].tolist()
                if tok.eos_id in new_ids:
                    new_ids = new_ids[: new_ids.index(tok.eos_id)]
                dec = tok.decode(new_ids, skip_special=False)
                if isinstance(tr.answer, str) and "/" in tr.answer:
                    pred_q = tok.extract_rational_answer(dec, reverse_cot_digits=True)
                    if pred_q is not None and pred_q == Fraction(tr.answer):
                        ok += 1
                else:
                    pred = tok.extract_answer(dec, reverse_cot_digits=True)
                    if pred == int(tr.answer):
                        ok += 1
        results[bname] = {"ok": ok, "n": len(traces), "acc": round(ok / max(1, len(traces)), 4)}
        total_ok += ok
        total_n += len(traces)
    results["overall"] = {"ok": total_ok, "n": total_n, "acc": round(total_ok / max(1, total_n), 4)}
    if was_training:
        model.train()
    return results

SPECS: list[dict[str, Any]] = json.loads(r"""__SPECS_JSON__""")
PART_NAME: str = "__PART_NAME__"
STEPS: int = __STEPS__


def run_one(spec: dict[str, Any], gpu_idx: int) -> dict[str, Any]:
    name = spec["name"]
    overrides = spec["overrides"]
    seed = 42
    eff_bs = 128
    micro_bs = 16
    grad_accum = eff_bs // micro_bs
    lr = 8e-4
    max_seq_len = 768

    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    device = torch.device(f"cuda:{gpu_idx}")
    torch.cuda.set_device(device)

    use_bf16 = torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(not use_bf16))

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
    print(f"[GPU {gpu_idx} | {name}] START | params={n_params:,} | amp={amp_dtype} | overrides={overrides}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.01)
    warmup_steps = min(200, STEPS // 10)
    rng = random.Random(seed)

    t0 = time.perf_counter()
    model.train()
    running_loss = 0.0
    for step in range(1, STEPS + 1):
        scale = _cosine_lr_scale(step - 1, STEPS, warmup_steps)
        for pg in opt.param_groups:
            pg["lr"] = lr * scale

        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ga in range(grad_accum):
            inp, tgt = _make_batch(rng, tok, micro_bs, max_seq_len, device)
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                loss = model.compute_loss(inp, tgt) / grad_accum
            scaler.scale(loss).backward()
            step_loss += float(loss.item())

        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()

        running_loss += step_loss
        if step % 500 == 0 or step == 1:
            avg = running_loss / (500 if step % 500 == 0 else 1)
            print(f"[GPU {gpu_idx} | {name}] step {step:4d}/{STEPS} | loss={avg:.4f} | {time.perf_counter()-t0:.1f}s", flush=True)
            if step % 500 == 0:
                running_loss = 0.0

    train_s = round(time.perf_counter() - t0, 1)

    # Full unified evaluation
    edge_suite = build_v15_edge_suite(n_per_bucket=50, seed=9999)
    edge_res = _eval_suite(model, tok, edge_suite, device, max_new_tokens=512, batch_size=25, amp_dtype=amp_dtype)

    v1_raw = build_eval_suite(n_per_split=40, seed=1234)
    v1_suite = {f"v1_{k}": [SSATrace(expr=e, steps=[], answer=a, num_regs=0) for e, _, a in v] for k, v in v1_raw.items()}
    v1_res = _eval_suite(model, tok, v1_suite, device, max_new_tokens=640, batch_size=20, amp_dtype=amp_dtype)

    sb_suite = build_v15_stage_b_suite(n_per_bucket=50, seed=9001)
    sb_res = _eval_suite(model, tok, sb_suite, device, max_new_tokens=640, batch_size=25, amp_dtype=amp_dtype)

    iq_raw = build_iq_suite(n_per_split=50, seed=2026, include_extra_ood=True)
    iq_suite = {k: [SSATrace(expr=e, steps=[], answer=a, num_regs=0) for e, _, a in v] for k, v in iq_raw.items()}
    iq_res = _eval_suite(model, tok, iq_suite, device, max_new_tokens=1024, batch_size=10, amp_dtype=amp_dtype)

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
    # Save incremental per-model JSON
    safe_nm = name.replace("+", "plus_")
    Path(f"/kaggle/working/ablation_{safe_nm}.json").write_text(json.dumps(out, indent=2) + "\\n", encoding="utf-8")
    del model, opt
    torch.cuda.empty_cache()
    return out


def main() -> None:
    n_gpus = torch.cuda.device_count()
    print(f"=== Kaggle {PART_NAME}: {len(SPECS)} configs on {n_gpus} GPU(s) ===", flush=True)
    if n_gpus == 0:
        raise RuntimeError("NO_GPU_AVAILABLE: Kaggle assigned CPU instead of GPU (check phone verification / GPU quota).")
    for i in range(n_gpus):
        print(f"  GPU {i}: {torch.cuda.get_device_name(i)}", flush=True)

    results: list[dict[str, Any]] = []
    if n_gpus >= 2:
        # Split across 2 GPUs in parallel
        q0 = SPECS[0::2]
        q1 = SPECS[1::2]
        def _worker(items: list[dict[str, Any]], gid: int) -> list[dict[str, Any]]:
            return [run_one(s, gid) for s in items]
        with ThreadPoolExecutor(max_workers=2) as ex:
            f0 = ex.submit(_worker, q0, 0)
            f1 = ex.submit(_worker, q1, 1)
            results = f0.result() + f1.result()
    else:
        for s in SPECS:
            results.append(run_one(s, 0))

    results_sorted = sorted(results, key=lambda r: r["composite"], reverse=True)
    out_p = Path(f"/kaggle/working/ablation_{PART_NAME}.json")
    out_p.write_text(json.dumps(results_sorted, indent=2) + "\\n", encoding="utf-8")
    print(f"\\n=== {PART_NAME} DONE -> {out_p} ===", flush=True)
    for r in results_sorted:
        print(
            f"  {r['name']:18s} | comp={r['composite']*100:5.2f}% | edge={r['edge350']*100:5.1f}% | "
            f"v1={r['v1_5split']*100:5.1f}% | sb100={r['stage_b100']*100:5.1f}% | "
            f"iq_b5={r['iq_base5']*100:5.1f}% | iq_7={r['iq_all7']*100:5.1f}%",
            flush=True,
        )


if __name__ == "__main__":
    main()
'''

PART1_SPECS = [
    {"name": "baseline", "overrides": {}},
    {"name": "+pos_coupling", "overrides": {"use_pos_coupling": True}},
    {"name": "+paren_depth", "overrides": {"use_paren_depth": True}},
    {"name": "+resformer", "overrides": {"use_resformer": True}},
    {"name": "+mtp", "overrides": {"use_mtp": True}},
]

PART2_SPECS = [
    {"name": "+deep_sup", "overrides": {"use_deep_sup": True}},
    {"name": "+diff_attn", "overrides": {"use_diff_attn": True}},
    {"name": "+hrm_4x5", "overrides": {"n_layers": 4, "num_loops": 5, "d_model": 384, "n_heads": 6}},
    {"name": "+combo_pc_pd", "overrides": {"use_pos_coupling": True, "use_paren_depth": True}},
    {
        "name": "+combo_hrm_pc_pd_rf",
        "overrides": {
            "n_layers": 4,
            "num_loops": 5,
            "d_model": 384,
            "n_heads": 6,
            "use_pos_coupling": True,
            "use_paren_depth": True,
            "use_resformer": True,
        },
    },
]


def _run(cmd: list[str]) -> str:
    print("+", " ".join(cmd), flush=True)
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.stdout:
        print(res.stdout.strip())
    if res.stderr:
        print(res.stderr.strip(), file=sys.stderr)
    if res.returncode != 0:
        raise RuntimeError(f"Command failed ({res.returncode}): {' '.join(cmd)}")
    return res.stdout


def main() -> None:
    kaggle_bin = str(Path(".venv/bin/kaggle").resolve())
    work = Path("runs/kaggle_pkg")
    ds_dir = work / "dataset"
    if ds_dir.exists():
        shutil.rmtree(ds_dir)
    ds_dir.mkdir(parents=True, exist_ok=True)

    for fn in SRC_FILES:
        shutil.copy2(Path("src") / fn, ds_dir / fn)

    (ds_dir / "dataset-metadata.json").write_text(
        json.dumps(
            {
                "title": "MathMind v1.5 Src",
                "id": DATASET_REF,
                "licenses": [{"name": "CC0-1.0"}],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    # Create or update dataset
    chk = subprocess.run([kaggle_bin, "datasets", "status", DATASET_REF], capture_output=True, text=True)
    if chk.returncode == 0:
        _run([kaggle_bin, "datasets", "version", "-p", str(ds_dir), "-m", "Update MathMind v1.5 src"])
    else:
        _run([kaggle_bin, "datasets", "create", "-p", str(ds_dir)])

    # Push 1 combined GPU kernel (Kaggle free tier allows 1 batch session at a time)
    all_specs = [
        {"name": "baseline", "overrides": {}},
        {"name": "+pos_coupling", "overrides": {"use_pos_coupling": True}},
        {"name": "+paren_depth", "overrides": {"use_paren_depth": True}},
        {"name": "+hrm_4x5", "overrides": {"n_layers": 4, "num_loops": 5, "d_model": 384, "n_heads": 6}},
        {"name": "+combo_pc_pd", "overrides": {"use_pos_coupling": True, "use_paren_depth": True}},
        {
            "name": "+combo_hrm_pc_pd_rf",
            "overrides": {
                "n_layers": 4,
                "num_loops": 5,
                "d_model": 384,
                "n_heads": 6,
                "use_pos_coupling": True,
                "use_paren_depth": True,
                "use_resformer": True,
            },
        },
        {"name": "+resformer", "overrides": {"use_resformer": True}},
        {"name": "+mtp", "overrides": {"use_mtp": True}},
        {"name": "+deep_sup", "overrides": {"use_deep_sup": True}},
        {"name": "+diff_attn", "overrides": {"use_diff_attn": True}},
    ]
    kdir = work / "kernel_part1"
    if kdir.exists():
        shutil.rmtree(kdir)
    kdir.mkdir(parents=True, exist_ok=True)

    script_text = (
        KERNEL_SCRIPT.replace("__SPECS_JSON__", json.dumps(all_specs, indent=2))
        .replace("__PART_NAME__", "all10")
        .replace("__STEPS__", "2500")
    )
    (kdir / "run_ablation.py").write_text(script_text, encoding="utf-8")
    (kdir / "kernel-metadata.json").write_text(
        json.dumps(
            {
                "id": f"{USERNAME}/mathmind-v1-5-ablation-part1",
                "title": "MathMind v1.5 Ablation part1",
                "code_file": "run_ablation.py",
                "language": "python",
                "kernel_type": "script",
                "is_private": True,
                "enable_gpu": True,
                "enable_tpu": False,
                "enable_internet": False,
                "dataset_sources": [DATASET_REF],
                "competition_sources": [],
                "kernel_sources": [],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    _run([kaggle_bin, "kernels", "push", "-p", str(kdir)])


if __name__ == "__main__":
    main()
