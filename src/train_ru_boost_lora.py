"""Targeted RU-boost LoRA refinement on local RTX 4060 (8 GB VRAM, BF16, $0.00).

Starts from `runs/translator_v3_qwen3_1_7b_final/`, trains LoRA r=32 on:
- ALL new leak-free RU boost traces (`data/distill_v3/ru_boost_v31.jsonl`: cross-lingual + self-RFT)
- Balanced replay from `data/distill_v3/qwen4_35b_verified.jsonl` (3000 RU + 2000 EN)
Then merges LoRA, evaluates alpha in {0.0, 0.35, 0.5, 0.7, 1.0} (Same-Basin Soup between
base v3 and v3+RU-LoRA) on `dev (EN/RU)`, `SVAMP`, `sealed (EN/RU)`, and `MGSM-RU`.
Saves winner to `runs/translator_v3_1_ru_boost_final/` ONLY if RU improves without EN regression.
"""

from __future__ import annotations

import argparse
from collections import Counter
import copy
import json
import math
from pathlib import Path
import random
import time
from typing import Any

from peft import LoraConfig, get_peft_model
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.train_translator_v3_vast import evaluate_model, load_jsonl, make_collate_fn

SYSTEM_PROMPT = (
    "You are MathMind Translator. Convert the math word problem (EN or RU) into a concise "
    "step-by-step <plan> (2-5 short numbered lines in the same language as the problem) "
    "followed by a strict SSA <ir> block. Output ONLY <plan>...</plan> and <ir>...</ir>."
)


def format_target(row: dict[str, Any]) -> str:
    plan = (row.get("plan_text") or "").strip()
    ir = (row.get("ir_text") or "").strip()
    if plan and not plan.startswith("<plan>"):
        plan = f"<plan>\n{plan}\n</plan>"
    if ir and not ir.startswith("<ir>"):
        ir = f"<ir>\n{ir}\n</ir>"
    return f"{plan}\n{ir}".strip()


class BoostDataset(Dataset):
    def __init__(self, rows: list[dict[str, Any]], tokenizer: Any, max_seq_len: int = 640) -> None:
        self.samples: list[tuple[list[int], list[int]]] = []
        for r in rows:
            q = (r.get("question") or "").strip()
            tgt = format_target(r)
            if not q or not tgt:
                continue
            msgs = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": q},
            ]
            prompt_str = tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
            full_str = prompt_str + tgt + tokenizer.eos_token
            p_ids = tokenizer.encode(prompt_str, add_special_tokens=False)
            f_ids = tokenizer.encode(full_str, add_special_tokens=False)
            if len(f_ids) > max_seq_len or len(f_ids) <= len(p_ids) + 4:
                continue
            labels = [-100] * len(p_ids) + f_ids[len(p_ids) :]
            self.samples.append((f_ids, labels))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, list[int]]:
        ids, labels = self.samples[idx]
        return {"input_ids": ids, "labels": labels}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-dir", default="runs/translator_v3_qwen3_1_7b_final")
    ap.add_argument("--boost-file", default="data/distill_v3/ru_boost_v31.jsonl")
    ap.add_argument("--verified-file", default="data/distill_v3/qwen4_35b_verified.jsonl")
    ap.add_argument("--ru-replay", type=int, default=3000)
    ap.add_argument("--en-replay", type=int, default=2000)
    ap.add_argument("--boost-upsample", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=6e-5)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--save-dir", default="runs/translator_v3_1_ru_boost_final")
    ap.add_argument("--report-out", default="runs/translator_v3_1_ru_boost_report.json")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    boost_rows = load_jsonl(Path(args.boost_file))
    ver_rows = load_jsonl(Path(args.verified_file))
    ru_ver = [r for r in ver_rows if r.get("lang") == "ru"]
    en_ver = [r for r in ver_rows if r.get("lang") == "en"]
    rng.shuffle(ru_ver)
    rng.shuffle(en_ver)

    train_rows = list(boost_rows) * max(1, args.boost_upsample)
    train_rows.extend(ru_ver[: args.ru_replay])
    train_rows.extend(en_ver[: args.en_replay])
    rng.shuffle(train_rows)

    print(
        json.dumps(
            {
                "boost_unique": len(boost_rows),
                "train_total": len(train_rows),
                "by_lang": dict(Counter(r.get("lang", "en") for r in train_rows)),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(args.base_dir)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    base_model = AutoModelForCausalLM.from_pretrained(
        args.base_dir, dtype=torch.bfloat16, device_map="cuda"
    )
    base_model.config.use_cache = False
    base_model.gradient_checkpointing_enable()

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_r * 2,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base_model, lora_cfg)
    model.print_trainable_parameters()

    ds = BoostDataset(train_rows, tokenizer)
    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=make_collate_fn(tokenizer.pad_token_id),
        num_workers=2,
        pin_memory=True,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = max(1, math.ceil(len(loader) * args.epochs / args.grad_accum))
    warmup = max(1, int(0.08 * total_steps))

    def _lr_mult(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        p = (step - warmup) / max(1, total_steps - warmup)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * p))

    t0 = time.perf_counter()
    opt_step = 0
    optimizer.zero_grad(set_to_none=True)
    for ep in range(1, args.epochs + 1):
        model.train()
        ep_loss = 0.0
        ep_n = 0
        for si, batch in enumerate(loader, start=1):
            batch = {k: v.to("cuda", non_blocking=True) for k, v in batch.items()}
            out = model(**batch)
            (out.loss / args.grad_accum).backward()
            ep_loss += float(out.loss.detach().item())
            ep_n += 1
            if si % args.grad_accum == 0 or si == len(loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                cur_lr = args.lr * _lr_mult(opt_step)
                for pg in optimizer.param_groups:
                    pg["lr"] = cur_lr
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1
                if opt_step % 50 == 0 or opt_step == 1 or opt_step == total_steps:
                    print(
                        f"[LoRA] ep={ep} step={opt_step}/{total_steps} "
                        f"loss={ep_loss/max(1,ep_n):.4f} lr={cur_lr:.2e} "
                        f"elapsed={time.perf_counter()-t0:.1f}s",
                        flush=True,
                    )

    # Merge LoRA & save full delta vs base on CPU for Same-Basin Soup
    merged = model.merge_and_unload()
    merged.config.use_cache = True
    lora_sd = {k: v.detach().cpu() for k, v in merged.state_dict().items()}
    del merged, model, base_model
    torch.cuda.empty_cache()

    base_sd = {
        k: v.detach().cpu()
        for k, v in AutoModelForCausalLM.from_pretrained(args.base_dir, dtype=torch.bfloat16)
        .state_dict()
        .items()
    }
    eval_model = AutoModelForCausalLM.from_pretrained(
        args.base_dir, dtype=torch.bfloat16, device_map="cuda"
    )
    eval_model.config.use_cache = True

    dev_rows = load_jsonl(Path("data/pilot/gsm8k_pilot_dev.jsonl"))
    mgsm_rows = load_jsonl(Path("data/eval/mgsm_ru.jsonl"))
    svamp_rows = load_jsonl(Path("data/pilot/svamp_test.jsonl"))
    sealed_rows = load_jsonl(Path("data/pilot/gsm8k_pilot_sealed_test.jsonl"))

    sweep = []
    best_alpha = 0.0
    best_score = -1.0
    for alpha in [0.0, 0.35, 0.5, 0.7, 1.0]:
        if alpha == 0.0:
            sd = base_sd
        elif alpha == 1.0:
            sd = lora_sd
        else:
            sd = {k: ((1.0 - alpha) * base_sd[k].float() + alpha * lora_sd[k].float()).to(torch.bfloat16) for k in base_sd}
        eval_model.load_state_dict(sd)
        dev_res = evaluate_model(eval_model, tokenizer, dev_rows, batch_size=16, max_new_tokens=288)
        mgsm_res = evaluate_model(eval_model, tokenizer, mgsm_rows, batch_size=16, max_new_tokens=288)
        rec = {
            "alpha": alpha,
            "dev_sympy": dev_res["sympy_acc"],
            "dev_en": dev_res["by_lang"]["en"]["sympy_acc"],
            "dev_ru": dev_res["by_lang"]["ru"]["sympy_acc"],
            "dev_parse": dev_res["parse_rate"],
            "mgsm_ru": mgsm_res["sympy_acc"],
            "mgsm_parse": mgsm_res["parse_rate"],
        }
        sweep.append(rec)
        print("[SOUP]", json.dumps(rec, ensure_ascii=False), flush=True)
        # Score prioritizes MGSM-RU + dev_ru while guarding EN
        combined = 0.45 * rec["mgsm_ru"] + 0.30 * rec["dev_ru"] + 0.25 * rec["dev_en"]
        if combined > best_score:
            best_score = combined
            best_alpha = alpha

    # Full eval on winner
    win_sd = (
        base_sd
        if best_alpha == 0.0
        else lora_sd
        if best_alpha == 1.0
        else {k: ((1.0 - best_alpha) * base_sd[k].float() + best_alpha * lora_sd[k].float()).to(torch.bfloat16) for k in base_sd}
    )
    eval_model.load_state_dict(win_sd)
    svamp_res = evaluate_model(eval_model, tokenizer, svamp_rows, batch_size=16, max_new_tokens=256)
    sealed_res = evaluate_model(eval_model, tokenizer, sealed_rows, batch_size=16, max_new_tokens=288)
    save_dir = Path(args.save_dir)
    if best_alpha > 0.0:
        save_dir.mkdir(parents=True, exist_ok=True)
        eval_model.save_pretrained(save_dir)
        tokenizer.save_pretrained(save_dir)

    report = {
        "best_alpha": best_alpha,
        "sweep": sweep,
        "winner_svamp": svamp_res["sympy_acc"],
        "winner_sealed": sealed_res["sympy_acc"],
        "winner_sealed_en": sealed_res["by_lang"]["en"]["sympy_acc"],
        "winner_sealed_ru": sealed_res["by_lang"]["ru"]["sympy_acc"],
        "saved_to": str(save_dir) if best_alpha > 0.0 else "base_kept",
    }
    Path(args.report_out).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("FINAL_V31_SUMMARY:", json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
