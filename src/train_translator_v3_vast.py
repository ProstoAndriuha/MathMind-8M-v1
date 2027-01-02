"""Full-FT BF16 trainer + full benchmark suite for `Translator v3` (`Qwen3-1.7B`) on Vast.ai `L40S 45GB`.

- Trains `Qwen/Qwen3-1.7B` on SymPy-verified `data/distill_v3/qwen4_35b_verified.jsonl`
  + clean synthetic `data/hf_ir_v02/train.jsonl` (EN+RU, `GSM-NoOp`, refusals, `eq:/solve(x)`).
- Evaluates greedy on `dev` (300) after every epoch and keeps the best checkpoint.
- Runs final evaluation on `dev` (300), `SVAMP` (300), `sealed_test` (200) greedy+SC@4,
  and `MGSM-RU` (250) greedy+SC@4, saving predictions for E2E `MathMind-7M-v1.5` testing.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import random
import time
from typing import Any

import sympy as sp
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.ir_v01 import IRParseError, canonicalize_ir, equiv_sympy, execute_ir, extract_ir_block
from src.translator_eval import evaluate_model, format_prompt
from src.translator_sft import TranslatorSFTDataset, make_collate_fn


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    with path.open(encoding="utf-8") as f:
        for ln in f:
            if ln.strip():
                rows.append(json.loads(ln))
    return rows


def eval_sympy_sc(
    model: Any,
    tokenizer: Any,
    rows: list[dict[str, Any]],
    *,
    k: int = 4,
    batch_size: int = 16,
    max_new_tokens: int = 320,
    save_preds_path: Path | None = None,
) -> dict[str, Any]:
    model.eval()
    tokenizer.padding_side = "left"
    prompts = [format_prompt(tokenizer, r["question"], few_shot=False) for r in rows]
    device = next(model.parameters()).device

    correct = 0
    parsed = 0
    by_lang: dict[str, dict[str, int]] = {"en": {"total": 0, "correct": 0}, "ru": {"total": 0, "correct": 0}}
    saved_rows: list[dict[str, Any]] = []

    with torch.inference_mode():
        for start in range(0, len(prompts), batch_size):
            b_rows = rows[start : start + batch_size]
            b_prompts = prompts[start : start + batch_size]
            enc = tokenizer(
                b_prompts, return_tensors="pt", padding=True, truncation=True, max_length=1024
            ).to(device)
            plen = enc["input_ids"].shape[1]
            rep_ids = enc["input_ids"].repeat_interleave(k, dim=0)
            rep_mask = enc["attention_mask"].repeat_interleave(k, dim=0)
            gen = model.generate(
                input_ids=rep_ids,
                attention_mask=rep_mask,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=0.6,
                top_p=0.95,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
            texts = [tokenizer.decode(seq[plen:], skip_special_tokens=True).strip() for seq in gen]

            for i, r in enumerate(b_rows):
                lang = r.get("lang", "en")
                by_lang.setdefault(lang, {"total": 0, "correct": 0})
                by_lang[lang]["total"] += 1

                cands = texts[i * k : (i + 1) * k]
                vals: list[tuple[Any, str, str]] = []
                for txt in cands:
                    try:
                        ir_body = extract_ir_block(txt)
                        canon = canonicalize_ir(f"<ir>\n{ir_body}\n</ir>")
                        res = execute_ir(canon, timeout_s=0.15)
                        if res.status == "OK":
                            vals.append((res.value, canon, txt))
                    except (IRParseError, Exception):
                        continue

                if not vals:
                    saved_rows.append(
                        {"id": r.get("id"), "lang": lang, "gold_answer": r.get("gold_answer"), "ir_text": "", "raw": cands[0]}
                    )
                    continue
                parsed += 1
                votes = Counter(str(v[0]) for v in vals)
                top_str = votes.most_common(1)[0][0]
                chosen_val, chosen_ir, chosen_txt = next(v for v in vals if str(v[0]) == top_str)
                saved_rows.append(
                    {
                        "id": r.get("id"),
                        "lang": lang,
                        "gold_answer": r.get("gold_answer"),
                        "ir_text": chosen_ir,
                        "pred_val": str(chosen_val),
                        "raw": chosen_txt,
                    }
                )

                gold_raw = r.get("gold_answer")
                gold_val = (
                    sp.Rational(gold_raw)
                    if gold_raw and ("." in str(gold_raw) or "/" in str(gold_raw))
                    else (sp.Integer(gold_raw) if gold_raw is not None else None)
                )
                if equiv_sympy(chosen_val, gold_val, timeout_s=0.15):
                    correct += 1
                    by_lang[lang]["correct"] += 1

    if save_preds_path is not None:
        save_preds_path.parent.mkdir(parents=True, exist_ok=True)
        save_preds_path.write_text(
            "\n".join(json.dumps(x, ensure_ascii=False) for x in saved_rows) + "\n",
            encoding="utf-8",
        )

    n = len(rows)
    return {
        "k": k,
        "total": n,
        "parse_rate": round(parsed / n, 4) if n else 0.0,
        "sympy_acc": round(correct / n, 4) if n else 0.0,
        "by_lang": {
            lang: {**d, "sympy_acc": round(d["correct"] / d["total"], 4) if d["total"] else 0.0}
            for lang, d in by_lang.items()
            if d["total"] > 0
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-name", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--distill-file", default="data/distill_v3/qwen4_35b_verified.jsonl")
    ap.add_argument("--synth-file", default="data/hf_ir_v02/train.jsonl")
    ap.add_argument("--synth-max", type=int, default=4000)
    ap.add_argument("--ru-upsample", type=float, default=1.5)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--max-seq-len", type=int, default=768)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--save-dir", default="runs/translator_v3_qwen3_1_7b_best")
    ap.add_argument("--report-out", default="runs/translator_v3_vast_report.json")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True

    distill_rows = load_jsonl(Path(args.distill_file))
    train_rows: list[dict[str, Any]] = []
    for r in distill_rows:
        train_rows.append(r)
        if r.get("lang") == "ru" and args.ru_upsample > 1.0:
            extra = args.ru_upsample - 1.0
            if extra >= 1.0 or rng.random() < extra:
                train_rows.append(r)

    synth_rows = load_jsonl(Path(args.synth_file))
    if synth_rows and args.synth_max > 0:
        rng.shuffle(synth_rows)
        train_rows.extend(synth_rows[: args.synth_max])
    rng.shuffle(train_rows)

    dev_rows = load_jsonl(Path("data/pilot/gsm8k_pilot_dev.jsonl"))
    svamp_rows = load_jsonl(Path("data/pilot/svamp_test.jsonl"))
    sealed_rows = load_jsonl(Path("data/pilot/gsm8k_pilot_sealed_test.jsonl"))
    mgsm_ru_rows = load_jsonl(Path("data/eval/mgsm_ru.jsonl"))

    print(
        json.dumps(
            {
                "distill_raw": len(distill_rows),
                "train_total": len(train_rows),
                "by_lang": dict(Counter(r.get("lang", "en") for r in train_rows)),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(
        args.model_name, torch_dtype=torch.bfloat16, device_map="cuda"
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable()

    ds = TranslatorSFTDataset(train_rows, tokenizer, max_seq_len=args.max_seq_len)
    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=make_collate_fn(tokenizer.pad_token_id),
        num_workers=4,
        pin_memory=True,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=0.01, fused=True
    )
    total_opt_steps = max(1, math.ceil(len(loader) * args.epochs / args.grad_accum))
    warmup_steps = max(1, int(0.05 * total_opt_steps))

    def _lr_mult(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = (step - warmup_steps) / max(1, total_opt_steps - warmup_steps)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    opt_step = 0
    best_acc = -1.0
    best_dev: dict[str, Any] = {}
    history: list[dict[str, Any]] = []

    optimizer.zero_grad(set_to_none=True)
    for epoch in range(1, args.epochs + 1):
        model.train()
        model.config.use_cache = False
        ep_loss = 0.0
        ep_batches = 0

        for step_idx, batch in enumerate(loader, start=1):
            batch = {k: v.to("cuda", non_blocking=True) for k, v in batch.items()}
            out = model(**batch)
            loss = out.loss / args.grad_accum
            loss.backward()
            ep_loss += float(out.loss.detach().item())
            ep_batches += 1

            if step_idx % args.grad_accum == 0 or step_idx == len(loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                cur_lr = args.lr * _lr_mult(opt_step)
                for pg in optimizer.param_groups:
                    pg["lr"] = cur_lr
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1
                if opt_step % 100 == 0 or opt_step == 1:
                    print(
                        f"ep={epoch}/{args.epochs} step={opt_step}/{total_opt_steps} "
                        f"loss={ep_loss / max(1, ep_batches):.4f} lr={cur_lr:.2e} "
                        f"elapsed={time.perf_counter() - t0:.1f}s",
                        flush=True,
                    )

        model.config.use_cache = True
        dev_res = evaluate_model(model, tokenizer, dev_rows, batch_size=16, max_new_tokens=320)
        mean_loss = ep_loss / max(1, ep_batches)
        rec = {
            "epoch": epoch,
            "loss": round(mean_loss, 5),
            "dev_parse": dev_res["parse_rate"],
            "dev_sympy_acc": dev_res["sympy_acc"],
            "dev_en": dev_res["by_lang"]["en"]["sympy_acc"],
            "dev_ru": dev_res["by_lang"]["ru"]["sympy_acc"],
            "elapsed_s": round(time.perf_counter() - t0, 1),
        }
        history.append(rec)
        print(f"[Epoch {epoch}] {json.dumps(rec, ensure_ascii=False)}", flush=True)

        if dev_res["sympy_acc"] > best_acc:
            best_acc = dev_res["sympy_acc"]
            best_dev = dev_res
            model.save_pretrained(save_dir, safe_serialization=True)
            tokenizer.save_pretrained(save_dir)
            print(f"[Saved BEST] acc={best_acc:.4f} -> {save_dir}", flush=True)

    # Reload best checkpoint for full final benchmark suite
    del model
    torch.cuda.empty_cache()
    best_model = AutoModelForCausalLM.from_pretrained(
        save_dir, torch_dtype=torch.bfloat16, device_map="cuda"
    )
    best_model.eval()

    preds_dir = Path("runs/translator_v3_preds")
    preds_dir.mkdir(parents=True, exist_ok=True)

    svamp_res = evaluate_model(best_model, tokenizer, svamp_rows, batch_size=16, max_new_tokens=256)
    sealed_greedy = evaluate_model(best_model, tokenizer, sealed_rows, batch_size=16, max_new_tokens=320)
    sealed_sc4 = eval_sympy_sc(
        best_model, tokenizer, sealed_rows, k=4, batch_size=16, save_preds_path=preds_dir / "sealed_sc4.jsonl"
    )
    mgsm_greedy = evaluate_model(best_model, tokenizer, mgsm_ru_rows, batch_size=16, max_new_tokens=320)
    mgsm_sc4 = eval_sympy_sc(
        best_model, tokenizer, mgsm_ru_rows, k=4, batch_size=16, save_preds_path=preds_dir / "mgsm_ru_sc4.jsonl"
    )
    dev_sc4 = eval_sympy_sc(
        best_model, tokenizer, dev_rows, k=4, batch_size=16, save_preds_path=preds_dir / "dev_sc4.jsonl"
    )

    report = {
        "model": args.model_name,
        "distill_raw": len(distill_rows),
        "train_total": len(train_rows),
        "epochs": args.epochs,
        "lr": args.lr,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "save_dir": str(save_dir),
        "history": history,
        "best_dev_greedy": best_dev,
        "dev_sc4": dev_sc4,
        "svamp_test": svamp_res,
        "sealed_greedy": sealed_greedy,
        "sealed_sc4": sealed_sc4,
        "mgsm_ru_greedy": mgsm_greedy,
        "mgsm_ru_sc4": mgsm_sc4,
    }
    report_path = Path(args.report_out)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("FINAL_SUMMARY:", json.dumps(
        {
            "dev_greedy": best_dev.get("sympy_acc"),
            "dev_en": best_dev.get("by_lang", {}).get("en", {}).get("sympy_acc"),
            "dev_ru": best_dev.get("by_lang", {}).get("ru", {}).get("sympy_acc"),
            "dev_sc4": dev_sc4["sympy_acc"],
            "svamp": svamp_res["sympy_acc"],
            "sealed_greedy": sealed_greedy["sympy_acc"],
            "sealed_sc4": sealed_sc4["sympy_acc"],
            "mgsm_ru_greedy": mgsm_greedy["sympy_acc"],
            "mgsm_ru_sc4": mgsm_sc4["sympy_acc"],
            "elapsed_s": report["elapsed_s"],
        },
        ensure_ascii=False,
    ), flush=True)


if __name__ == "__main__":
    main()
