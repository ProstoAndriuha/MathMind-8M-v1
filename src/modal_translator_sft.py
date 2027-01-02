"""Fast Full FT bf16 SFT for MathMind Translator (Qwen3-0.6B) on Modal A100-80GB.

- Uses fused AdamW (fp32 states) + bf16 + bs=16 (grad_accum=2 -> eff_bs=32), NO grad checkpointing
- Evaluates on all 300 `dev` problems after every epoch, saves best checkpoint to Modal Volume
- Evaluates best checkpoint once on 200 `sealed_test` problems for exact Translator -> SymPy ceiling
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import random
import time
from typing import Any

import modal


app = modal.App("mathmind-translator-sft")
vol = modal.Volume.from_name("mathmind-translator-vol", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch>=2.5.0",
        "transformers>=4.51.0",
        "huggingface_hub>=0.29.0",
        "sympy>=1.13.0",
        "accelerate>=1.0.0",
    )
    .env({
        "HF_HUB_ENABLE_HF_TRANSFER": "0",
        "TOKENIZERS_PARALLELISM": "false",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    })
    .add_local_python_source("src")
)


@app.function(
    image=image,
    gpu="H100",
    timeout=3600,
    volumes={"/vol": vol},
)
def train_and_eval_remote(
    train_rows: list[dict[str, Any]],
    dev_rows: list[dict[str, Any]],
    sealed_test_rows: list[dict[str, Any]],
    *,
    model_name: str = "Qwen/Qwen3-0.6B",
    epochs: int = 3,
    batch_size: int = 16,
    grad_accum: int = 2,
    lr: float = 3e-5,
    max_seq_len: int = 768,
    seed: int = 42,
    save_subdir: str = "translator_qwen3_06b_sft_best",
) -> dict[str, Any]:
    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from src.translator_eval import evaluate_model
    from src.translator_sft import TranslatorSFTDataset, make_collate_fn

    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32 = True

    print(f"GPU: {torch.cuda.get_device_name(0)} | train={len(train_rows)} | dev={len(dev_rows)}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(
        model_name, dtype=torch.bfloat16, device_map="cuda"
    )
    model.config.use_cache = False

    ds = TranslatorSFTDataset(train_rows, tokenizer, max_seq_len=max_seq_len)
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=True,
        collate_fn=make_collate_fn(tokenizer.pad_token_id),
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        betas=(0.9, 0.95),
        weight_decay=0.01,
        fused=True,
    )

    total_opt_steps = max(1, math.ceil(len(loader) * epochs / grad_accum))
    warmup_steps = max(1, int(0.05 * total_opt_steps))

    def _lr_mult(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = (step - warmup_steps) / max(1, total_opt_steps - warmup_steps)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))

    save_dir = Path("/vol") / save_subdir
    t0 = time.perf_counter()
    opt_step = 0
    history: list[dict[str, Any]] = []
    best_acc = -1.0
    best_dev_eval: dict[str, Any] | None = None

    optimizer.zero_grad(set_to_none=True)
    for epoch in range(1, epochs + 1):
        model.train()
        model.config.use_cache = False
        ep_loss = 0.0
        ep_batches = 0

        for step_idx, batch in enumerate(loader, start=1):
            batch = {k: v.to("cuda", non_blocking=True) for k, v in batch.items()}
            out = model(**batch)
            loss = out.loss / grad_accum
            loss.backward()
            ep_loss += float(out.loss.detach().item())
            ep_batches += 1

            if step_idx % grad_accum == 0 or step_idx == len(loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                cur_lr = lr * _lr_mult(opt_step)
                for pg in optimizer.param_groups:
                    pg["lr"] = cur_lr
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1
                if opt_step % 100 == 0 or opt_step == total_opt_steps:
                    print(
                        f"  step {opt_step}/{total_opt_steps} | loss={ep_loss/ep_batches:.4f} | "
                        f"lr={cur_lr:.2e} | {(time.perf_counter()-t0)/60:.1f}m",
                        flush=True,
                    )

        avg_loss = ep_loss / max(1, ep_batches)
        vram_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)

        model.config.use_cache = True
        dev_ev = evaluate_model(model, tokenizer, dev_rows, few_shot=False, batch_size=32)
        en_acc = dev_ev["by_lang"].get("en", {}).get("sympy_acc", 0.0)
        ru_acc = dev_ev["by_lang"].get("ru", {}).get("sympy_acc", 0.0)
        print(
            f"[EPOCH {epoch}/{epochs}] loss={avg_loss:.4f} | dev parse={dev_ev['parse_rate']*100:.1f}% | "
            f"sympy_acc={dev_ev['sympy_acc']*100:.1f}% (EN {en_acc*100:.1f}%, RU {ru_acc*100:.1f}%) | "
            f"vram={vram_mb:.0f} MB | {(time.perf_counter()-t0)/60:.1f}m",
            flush=True,
        )

        history.append(
            {
                "epoch": epoch,
                "loss": round(avg_loss, 5),
                "opt_step": opt_step,
                "vram_mb": round(vram_mb, 1),
                "dev_parse": dev_ev["parse_rate"],
                "dev_sympy_acc": dev_ev["sympy_acc"],
                "dev_en": en_acc,
                "dev_ru": ru_acc,
            }
        )

        if dev_ev["sympy_acc"] >= best_acc:
            best_acc = dev_ev["sympy_acc"]
            best_dev_eval = dev_ev
            save_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(save_dir)
            tokenizer.save_pretrained(save_dir)
            vol.commit()
            print(f"  -> saved best checkpoint to {save_dir}", flush=True)

    train_s = time.perf_counter() - t0

    # Reload best checkpoint and evaluate once on sealed_test
    best_model = AutoModelForCausalLM.from_pretrained(
        save_dir, dtype=torch.bfloat16, device_map="cuda"
    )
    sealed_ev = evaluate_model(best_model, tokenizer, sealed_test_rows, few_shot=False, batch_size=32)
    sealed_ev.pop("samples", None)
    print(
        f"[SEALED TEST] n={sealed_ev['total']} | parse={sealed_ev['parse_rate']*100:.1f}% | "
        f"sympy_acc={sealed_ev['sympy_acc']*100:.1f}% | "
        f"EN={sealed_ev['by_lang'].get('en', {}).get('sympy_acc', 0)*100:.1f}% | "
        f"RU={sealed_ev['by_lang'].get('ru', {}).get('sympy_acc', 0)*100:.1f}%",
        flush=True,
    )

    return {
        "model": model_name,
        "gpu": torch.cuda.get_device_name(0),
        "train_samples": len(ds),
        "epochs": epochs,
        "batch_size": batch_size,
        "grad_accum": grad_accum,
        "lr": lr,
        "train_elapsed_s": round(train_s, 2),
        "peak_vram_mb": round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1),
        "volume_checkpoint": f"mathmind-translator-vol:/{save_subdir}",
        "history": history,
        "best_dev": best_dev_eval,
        "sealed_test": sealed_ev,
    }


@app.local_entrypoint()
def main(
    train_jsonl: str = "data/hf_ir_v02/train.jsonl",
    dev_jsonl: str = "data/pilot/gsm8k_pilot_dev.jsonl",
    sealed_test_jsonl: str = "data/pilot/gsm8k_pilot_sealed_test.jsonl",
    epochs: int = 3,
    lr: float = 3e-5,
    report_out: str = "runs/translator_sft_modal_report.json",
) -> None:
    def _load(p: str) -> list[dict[str, Any]]:
        with Path(p).open(encoding="utf-8") as f:
            return [json.loads(ln) for ln in f if ln.strip()]

    train_rows = _load(train_jsonl)
    dev_rows = _load(dev_jsonl)
    sealed_test_rows = _load(sealed_test_jsonl)

    rep = train_and_eval_remote.remote(
        train_rows,
        dev_rows,
        sealed_test_rows,
        epochs=epochs,
        lr=lr,
    )
    out_p = Path(report_out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(rep, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Saved report to {out_p}")
