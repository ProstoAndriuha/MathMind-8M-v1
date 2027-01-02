"""Modal H100/A100 runner for MathMind-8M-v1.5 Super-Combo + Wave 2/4 + QAT INT8.

Usage:
  .venv/bin/modal run src/modal_v15_super.py --sft-steps 15000 --grpo-steps 300 --qat-steps 200
  .venv/bin/modal run src/modal_v15_super.py --seed 1337 --resume
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import modal

app = modal.App("mathmind-v15-super-combo")
vol = modal.Volume.from_name("mathmind-v15-super-vol", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch>=2.5.0", "onnx>=1.16.0", "onnxruntime>=1.19.0")
    .env({"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    .add_local_python_source("src")
)


@app.function(
    gpu="H100",
    image=image,
    volumes={"/vol": vol},
    timeout=60 * 60 * 4,
)
def train_super_remote(
    seed: int = 42,
    sft_steps: int = 15000,
    eff_bs: int = 128,
    micro_bs: int = 32,
    lr: float = 8e-4,
    optim: str = "muon",
    ema_decay: float = 0.995,
    ans_weight: float = 2.5,
    grpo_steps: int = 300,
    grpo_lr: float = 5e-5,
    grpo_group_size: int = 4,
    grpo_prompts_per_step: int = 4,
    grpo_ref_reset_every: int = 150,
    qat_steps: int = 200,
    soup_k: int = 3,
    resume: bool = False,
    use_deep_sup: bool = False,
    use_mtp: bool = False,
) -> dict[str, Any]:
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    out_dir = f"/vol/super_seed{seed}"
    Path(out_dir).mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable,
        "-u",
        "-m",
        "src.train_v15_super",
        "--stage",
        "all",
        "--out-dir",
        out_dir,
        "--seed",
        str(seed),
        "--device",
        "cuda",
        "--optim",
        optim,
        "--ema-decay",
        str(ema_decay),
        "--ans-weight",
        str(ans_weight),
        "--sft-steps",
        str(sft_steps),
        "--eff-bs",
        str(eff_bs),
        "--micro-bs",
        str(micro_bs),
        "--lr",
        str(lr),
        "--log-every",
        "250",
        "--save-every",
        "1000",
        "--eval-every",
        "2000",
        "--eval-n",
        "25",
        "--eval-bs",
        "25",
        "--grpo-steps",
        str(grpo_steps),
        "--grpo-lr",
        str(grpo_lr),
        "--grpo-group-size",
        str(grpo_group_size),
        "--grpo-prompts-per-step",
        str(grpo_prompts_per_step),
        "--grpo-ref-reset-every",
        str(grpo_ref_reset_every),
        "--grpo-log-every",
        "20",
        "--grpo-save-every",
        "100",
        "--grpo-eval-every",
        "100",
        "--soup-k",
        str(soup_k),
        "--qat-steps",
        str(qat_steps),
    ]
    if resume:
        cmd.append("--resume")
    if use_deep_sup:
        cmd.append("--use-deep-sup")
    if use_mtp:
        cmd.append("--use-mtp")

    t0 = time.perf_counter()
    print("Running on Modal:", " ".join(cmd), flush=True)
    proc = subprocess.run(cmd, env={**os.environ, "PYTHONPATH": "/root"})
    vol.commit()
    if proc.returncode != 0:
        raise RuntimeError(f"train_v15_super failed with exit code {proc.returncode}")

    # Run full unified benchmark on best checkpoint (QAT -> Soup -> GRPO -> SFT)
    best_ckpt = None
    for name in ("super_combo_qat_int8.pt", "super_combo_soup.pt", "grpo_best.pt", "sft_best.pt"):
        p = Path(out_dir) / name
        if p.exists():
            best_ckpt = p
            break

    bench_report: dict[str, Any] = {}
    if best_ckpt is not None:
        bench_out = Path(out_dir) / "bench_v15_super_full.json"
        bcmd = [
            sys.executable,
            "-u",
            "-m",
            "src.bench_v15_final",
            "--ckpt",
            str(best_ckpt),
            "--out",
            str(bench_out),
            "--device",
            "cuda",
            "--batch-size",
            "32",
            "--iq-n",
            "50",
            "--edge-n",
            "50",
            "--w2-n",
            "50",
            "--ttc-k",
            "0",
        ]
        subprocess.run(bcmd, env={**os.environ, "PYTHONPATH": "/root"}, check=False)
        if bench_out.exists():
            bench_report = json.loads(bench_out.read_text(encoding="utf-8"))

        # Export ONNX FP32 + INT8
        from src.export_onnx import export_checkpoint

        onnx_info = export_checkpoint(best_ckpt, Path(out_dir) / "onnx", quantize_int8=True)
        bench_report["onnx_export"] = onnx_info

    vol.commit()
    return {
        "seed": seed,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "best_ckpt": str(best_ckpt) if best_ckpt else None,
        "out_dir": out_dir,
        "bench": bench_report,
    }


@app.local_entrypoint()
def main(
    seed: int = 42,
    sft_steps: int = 15000,
    eff_bs: int = 128,
    micro_bs: int = 32,
    lr: float = 8e-4,
    optim: str = "muon",
    grpo_steps: int = 300,
    qat_steps: int = 200,
    resume: bool = False,
    use_deep_sup: bool = False,
    use_mtp: bool = False,
) -> None:
    res = train_super_remote.remote(
        seed=seed,
        sft_steps=sft_steps,
        eff_bs=eff_bs,
        micro_bs=micro_bs,
        lr=lr,
        optim=optim,
        grpo_steps=grpo_steps,
        qat_steps=qat_steps,
        resume=resume,
        use_deep_sup=use_deep_sup,
        use_mtp=use_mtp,
    )
    out_path = Path(f"runs/modal_super_seed{seed}_report.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved Modal report -> {out_path}")
