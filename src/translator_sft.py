"""Full FT bf16 SFT trainer for MathMind Translator (Qwen3-0.6B) on 8 GB VRAM.

Features:
- Completion-only cross-entropy loss (prompt tokens masked with -100)
- Memory-efficient Adafactor (fixed lr, bf16 model, gradient checkpointing -> ~4.5 GB VRAM)
- 100-sample overfit smoke test (`--overfit-smoke`) + full SFT mode
- Post-train SymPy evaluation on dev/train subset
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import time
from typing import Any

import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.optimization import Adafactor

from src.translator_eval import SYSTEM_PROMPT, evaluate_model


def build_target_text(row: dict[str, Any]) -> str:
    plan = (row.get("plan_text") or "").strip()
    ir = (row.get("ir_text") or "").strip()
    return f"{plan}\n{ir}" if plan else ir


class TranslatorSFTDataset(Dataset):
    def __init__(
        self,
        rows: list[dict[str, Any]],
        tokenizer: Any,
        *,
        max_seq_len: int = 1024,
    ) -> None:
        self.samples: list[dict[str, list[int]]] = []
        eos_id = tokenizer.eos_token_id

        for r in rows:
            target = build_target_text(r)
            if not target:
                continue
            msgs = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": r["question"]},
            ]
            try:
                prompt_str = tokenizer.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
                )
            except TypeError:
                prompt_str = tokenizer.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=True
                )

            prompt_ids = tokenizer.encode(prompt_str, add_special_tokens=False)
            target_ids = tokenizer.encode(target, add_special_tokens=False)
            if eos_id is not None and (not target_ids or target_ids[-1] != eos_id):
                target_ids = [*target_ids, eos_id]

            input_ids = (prompt_ids + target_ids)[:max_seq_len]
            labels = ([-100] * len(prompt_ids) + target_ids)[:max_seq_len]
            # Skip if target got completely truncated
            if all(x == -100 for x in labels):
                continue
            self.samples.append({"input_ids": input_ids, "labels": labels})

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, list[int]]:
        return self.samples[idx]


def make_collate_fn(pad_id: int):
    def _collate(batch: list[dict[str, list[int]]]) -> dict[str, torch.Tensor]:
        max_len = max(len(x["input_ids"]) for x in batch)
        input_ids = []
        attention_mask = []
        labels = []
        for x in batch:
            pad_n = max_len - len(x["input_ids"])
            input_ids.append(x["input_ids"] + [pad_id] * pad_n)
            attention_mask.append([1] * len(x["input_ids"]) + [0] * pad_n)
            labels.append(x["labels"] + [-100] * pad_n)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }

    return _collate


def train_sft(
    *,
    model_name: str,
    train_rows: list[dict[str, Any]],
    eval_rows: list[dict[str, Any]] | None,
    save_dir: Path | None,
    epochs: int = 3,
    batch_size: int = 2,
    grad_accum: int = 8,
    lr: float = 3e-5,
    max_seq_len: int = 768,
    seed: int = 42,
    eval_batch_size: int = 8,
) -> dict[str, Any]:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32 = True

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(
        model_name, dtype=torch.bfloat16, device_map="cuda"
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable()

    ds = TranslatorSFTDataset(train_rows, tokenizer, max_seq_len=max_seq_len)
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=make_collate_fn(tokenizer.pad_token_id),
    )

    optimizer = Adafactor(
        model.parameters(),
        lr=lr,
        scale_parameter=False,
        relative_step=False,
        warmup_init=False,
        weight_decay=0.01,
    )

    total_opt_steps = max(1, math.ceil(len(loader) * epochs / grad_accum))
    warmup_steps = max(1, int(0.05 * total_opt_steps))

    def _lr_mult(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = (step - warmup_steps) / max(1, total_opt_steps - warmup_steps)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))

    t0 = time.perf_counter()
    opt_step = 0
    history: list[dict[str, Any]] = []
    best_acc = -1.0
    best_eval: dict[str, Any] | None = None
    model.train()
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
                if opt_step % 50 == 0:
                    elapsed_min = (time.perf_counter() - t0) / 60.0
                    print(
                        f"  step {opt_step}/{total_opt_steps} | loss={ep_loss/ep_batches:.4f} | "
                        f"lr={cur_lr:.2e} | {elapsed_min:.1f}m",
                        flush=True,
                    )

        avg_loss = ep_loss / max(1, ep_batches)
        vram_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
        ep_rec: dict[str, Any] = {
            "epoch": epoch,
            "loss": round(avg_loss, 5),
            "opt_step": opt_step,
            "vram_mb": round(vram_mb, 1),
        }
        print(
            f"epoch {epoch}/{epochs} | loss={avg_loss:.4f} | step={opt_step} | peak_vram={vram_mb:.0f} MB",
            flush=True,
        )

        if eval_rows and (epochs <= 3 or epoch == epochs):
            model.config.use_cache = True
            ev = evaluate_model(
                model, tokenizer, eval_rows, few_shot=False, batch_size=eval_batch_size
            )
            ep_rec["eval_parse"] = ev["parse_rate"]
            ep_rec["eval_sympy_acc"] = ev["sympy_acc"]
            ep_rec["eval_en"] = ev["by_lang"].get("en", {}).get("sympy_acc", 0.0)
            ep_rec["eval_ru"] = ev["by_lang"].get("ru", {}).get("sympy_acc", 0.0)
            print(
                f"[EVAL ep{epoch}] n={ev['total']} | parse={ev['parse_rate']*100:.1f}% | "
                f"sympy_acc={ev['sympy_acc']*100:.1f}% | EN={ep_rec['eval_en']*100:.1f}% | "
                f"RU={ep_rec['eval_ru']*100:.1f}%",
                flush=True,
            )
            if ev["sympy_acc"] >= best_acc:
                best_acc = ev["sympy_acc"]
                best_eval = ev
                if save_dir is not None:
                    save_dir.mkdir(parents=True, exist_ok=True)
                    model.save_pretrained(save_dir)
                    tokenizer.save_pretrained(save_dir)
                    print(f"  -> saved best checkpoint to {save_dir} (sympy_acc={best_acc*100:.1f}%)", flush=True)

        history.append(ep_rec)

    train_s = time.perf_counter() - t0
    if save_dir is not None and best_eval is None:
        save_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(save_dir)
        tokenizer.save_pretrained(save_dir)

    return {
        "model": model_name,
        "train_samples": len(ds),
        "epochs": epochs,
        "lr": lr,
        "train_elapsed_s": round(train_s, 2),
        "peak_vram_mb": round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1),
        "history": history,
        "eval": best_eval,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Full FT bf16 SFT for MathMind Translator")
    parser.add_argument("--model", type=str, default="Qwen/Qwen3-0.6B")
    parser.add_argument("--train-jsonl", type=Path, default=Path("data/pilot/gsm8k_pilot_dev.jsonl"))
    parser.add_argument("--eval-jsonl", type=Path, default=None)
    parser.add_argument("--overfit-smoke", type=int, default=0, help="Overfit on N valid rows as smoke test")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--max-seq-len", type=int, default=768)
    parser.add_argument("--save-dir", type=Path, default=None)
    parser.add_argument("--report", type=Path, default=None)
    args = parser.parse_args()

    with args.train_jsonl.open(encoding="utf-8") as f:
        raw_train = [json.loads(ln) for ln in f if ln.strip()]
    valid_train = [r for r in raw_train if r.get("ir_text")]

    if args.overfit_smoke > 0:
        en = [r for r in valid_train if r.get("lang") == "en"]
        ru = [r for r in valid_train if r.get("lang") == "ru"]
        half = args.overfit_smoke // 2
        train_rows = en[:half] + ru[: args.overfit_smoke - half]
        eval_rows = train_rows
    else:
        train_rows = valid_train
        if args.eval_jsonl:
            with args.eval_jsonl.open(encoding="utf-8") as f:
                eval_rows = [json.loads(ln) for ln in f if ln.strip()]
        else:
            eval_rows = None

    rep = train_sft(
        model_name=args.model,
        train_rows=train_rows,
        eval_rows=eval_rows,
        save_dir=args.save_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        lr=args.lr,
        max_seq_len=args.max_seq_len,
    )
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(rep, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
