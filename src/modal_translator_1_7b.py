"""Train Qwen3-1.7B (Apache 2.0) on `/vol/distilled_qwen3_4b.jsonl` + synthetic IR on Modal H100.

- Reuses the 19,645 SymPy-verified step-by-step `<plan>+<ir>` traces already on Modal Volume
- Full FT bf16 (`bs=8, grad_accum=4 -> eff_bs=32`, `lr=2e-5`, gradient checkpointing, fused AdamW)
- Evaluates greedy on `dev` (300) after every epoch, saves best to `/vol/translator_qwen3_1_7b_distill_best`
- Final eval on `dev` (300), `SVAMP` (300), and `sealed_test` (200) — both greedy and SymPy SC@4!
"""

from __future__ import annotations

from collections import Counter
import json
import math
from pathlib import Path
import random
import re
import time
from typing import Any

import modal


app = modal.App("mathmind-translator-1-7b")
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
    .env(
        {
            "HF_HUB_ENABLE_HF_TRANSFER": "0",
            "TOKENIZERS_PARALLELISM": "false",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        }
    )
    .add_local_python_source("src")
)


def eval_sympy_sc(
    model: Any,
    tokenizer: Any,
    rows: list[dict[str, Any]],
    *,
    k: int = 4,
    batch_size: int = 16,
    max_new_tokens: int = 320,
) -> dict[str, Any]:
    """SymPy-clustered majority voting (k samples, temp=0.6) from PLAN_MATH_TRANSLATOR §3.7."""
    import sympy as sp
    import torch
    from src.ir_v01 import IRParseError, canonicalize_ir, equiv_sympy, execute_ir, extract_ir_block
    from src.translator_eval import format_prompt

    model.eval()
    tokenizer.padding_side = "left"
    prompts = [format_prompt(tokenizer, r["question"], few_shot=False) for r in rows]
    device = next(model.parameters()).device

    correct = 0
    parsed = 0
    by_lang: dict[str, dict[str, int]] = {"en": {"total": 0, "correct": 0}, "ru": {"total": 0, "correct": 0}}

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
            texts = [
                tokenizer.decode(seq[plen:], skip_special_tokens=True).strip()
                for seq in gen
            ]

            for i, r in enumerate(b_rows):
                lang = r.get("lang", "en")
                by_lang.setdefault(lang, {"total": 0, "correct": 0})
                by_lang[lang]["total"] += 1

                cands = texts[i * k : (i + 1) * k]
                vals: list[Any] = []
                for txt in cands:
                    try:
                        ir_body = extract_ir_block(txt)
                        canon = canonicalize_ir(f"<ir>\n{ir_body}\n</ir>")
                        res = execute_ir(canon, timeout_s=0.15)
                        if res.status == "OK":
                            vals.append(res.value)
                    except (IRParseError, Exception):
                        continue

                if not vals:
                    continue
                parsed += 1
                # Cluster by canonical string representation of simplified SymPy value
                votes = Counter(str(v) for v in vals)
                top_str = votes.most_common(1)[0][0]
                chosen = next(v for v in vals if str(v) == top_str)

                gold_raw = r.get("gold_answer")
                gold_val = (
                    sp.Rational(gold_raw)
                    if gold_raw and ("." in str(gold_raw) or "/" in str(gold_raw))
                    else (sp.Integer(gold_raw) if gold_raw is not None else None)
                )
                if equiv_sympy(chosen, gold_val, timeout_s=0.15):
                    correct += 1
                    by_lang[lang]["correct"] += 1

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


@app.function(
    image=image,
    gpu="H100",
    timeout=3600,
    volumes={"/vol": vol},
)
def train_1_7b_remote(
    dev_rows: list[dict[str, Any]],
    svamp_rows: list[dict[str, Any]],
    sealed_test_rows: list[dict[str, Any]],
    mgsm_ru_rows: list[dict[str, Any]] | None = None,
    *,
    model_name: str = "Qwen/Qwen3-1.7B",
    distill_file: str = "distilled_qwen3_4b.jsonl",
    ru_distill_file: str = "",
    extra_distill_files: str = "",
    replace_ru: bool = True,
    ru_oversample: int = 1,
    save_subdir: str = "translator_qwen3_1_7b_distill_best",
    synth_mix: int = 4000,
    epochs: int = 2,
    batch_size: int = 8,
    grad_accum: int = 4,
    lr: float = 2e-5,
    max_seq_len: int = 896,
    seed: int = 2026,
) -> dict[str, Any]:
    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from src.translator_data import generate_synthetic_examples
    from src.translator_eval import evaluate_model
    from src.translator_sft import TranslatorSFTDataset, make_collate_fn

    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32 = True

    def _hydrate_plan(row: dict[str, Any]) -> dict[str, Any]:
        if not row.get("plan_text") and isinstance(row.get("target"), str) and "<plan>" in row["target"]:
            m = re.search(r"<plan>.*?</plan>", row["target"], flags=re.DOTALL)
            if m:
                row = {**row, "plan_text": m.group(0).strip()}
        return row

    vol.reload()
    distill_path = Path("/vol") / distill_file
    with distill_path.open(encoding="utf-8") as f:
        distilled_rows = [_hydrate_plan(json.loads(ln)) for ln in f if ln.strip()]

    ru_added = 0
    if ru_distill_file:
        ru_path = Path("/vol") / ru_distill_file
        with ru_path.open(encoding="utf-8") as f:
            ru_rows = [_hydrate_plan(json.loads(ln)) for ln in f if ln.strip()]
        if replace_ru:
            distilled_rows = [r for r in distilled_rows if r.get("lang") != "ru"]
        else:
            seen_q = {r.get("question", "") for r in ru_rows}
            distilled_rows = [r for r in distilled_rows if r.get("question", "") not in seen_q]
        ru_expanded = ru_rows * max(1, ru_oversample)
        ru_added = len(ru_expanded)
        distilled_rows = distilled_rows + ru_expanded

    extra_added = 0
    if extra_distill_files:
        for fname in [x.strip() for x in extra_distill_files.split(",") if x.strip()]:
            ep = Path("/vol") / fname
            with ep.open(encoding="utf-8") as f:
                erows = [_hydrate_plan(json.loads(ln)) for ln in f if ln.strip()]
            distilled_rows = distilled_rows + erows
            extra_added += len(erows)

    synth_rows = generate_synthetic_examples(synth_mix, seed=seed + 21)
    train_rows = distilled_rows + synth_rows
    random.shuffle(train_rows)

    n_en = sum(1 for r in train_rows if r.get("lang") == "en")
    n_ru = sum(1 for r in train_rows if r.get("lang") == "ru")
    print(
        f"[1.7B] Loaded {len(distilled_rows)} distilled (ru_32b={ru_added}, extra={extra_added}) + {len(synth_rows)} synth "
        f"= {len(train_rows)} rows (en={n_en}, ru={n_ru})",
        flush=True,
    )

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
        num_workers=2,
        pin_memory=True,
        collate_fn=make_collate_fn(tokenizer.pad_token_id),
    )

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.01, fused=True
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
    best_dev: dict[str, Any] | None = None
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
                if opt_step % 150 == 0 or opt_step == total_opt_steps:
                    print(
                        f"  step {opt_step}/{total_opt_steps} | loss={ep_loss/ep_batches:.4f} | "
                        f"lr={cur_lr:.2e} | {(time.perf_counter()-t0)/60:.1f}m",
                        flush=True,
                    )

        avg_loss = ep_loss / max(1, ep_batches)
        vram_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
        model.config.use_cache = True
        dev_ev = evaluate_model(
            model, tokenizer, dev_rows, few_shot=False, batch_size=32, max_new_tokens=320
        )
        en_acc = dev_ev["by_lang"].get("en", {}).get("sympy_acc", 0.0)
        ru_acc = dev_ev["by_lang"].get("ru", {}).get("sympy_acc", 0.0)
        print(
            f"[1.7B EPOCH {epoch}/{epochs}] loss={avg_loss:.4f} | dev parse={dev_ev['parse_rate']*100:.1f}% | "
            f"sympy_acc={dev_ev['sympy_acc']*100:.1f}% (EN {en_acc*100:.1f}%, RU {ru_acc*100:.1f}%) | "
            f"toks={dev_ev['avg_gen_tokens']} | vram={vram_mb:.0f} MB | {(time.perf_counter()-t0)/60:.1f}m",
            flush=True,
        )
        history.append(
            {
                "epoch": epoch,
                "loss": round(avg_loss, 5),
                "vram_mb": round(vram_mb, 1),
                "dev_parse": dev_ev["parse_rate"],
                "dev_sympy_acc": dev_ev["sympy_acc"],
                "dev_en": en_acc,
                "dev_ru": ru_acc,
                "avg_gen_tokens": dev_ev["avg_gen_tokens"],
            }
        )
        if dev_ev["sympy_acc"] >= best_acc:
            best_acc = dev_ev["sympy_acc"]
            best_dev = dev_ev
            save_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(save_dir)
            tokenizer.save_pretrained(save_dir)
            vol.commit()
            print(f"  -> saved best 1.7B checkpoint to {save_dir}", flush=True)

    # Final eval of best checkpoint: greedy + SymPy SC@4
    del model
    torch.cuda.empty_cache()
    best_model = AutoModelForCausalLM.from_pretrained(save_dir, dtype=torch.bfloat16, device_map="cuda")
    svamp_ev = evaluate_model(
        best_model, tokenizer, svamp_rows, few_shot=False, batch_size=32, max_new_tokens=320
    )
    sealed_ev = evaluate_model(
        best_model, tokenizer, sealed_test_rows, few_shot=False, batch_size=32, max_new_tokens=320
    )
    sealed_sc4 = eval_sympy_sc(best_model, tokenizer, sealed_test_rows, k=4, batch_size=16)

    mgsm_ev = None
    mgsm_sc4 = None
    if mgsm_ru_rows:
        mgsm_ev = evaluate_model(
            best_model, tokenizer, mgsm_ru_rows, few_shot=False, batch_size=32, max_new_tokens=320
        )
        mgsm_ev.pop("samples", None)
        mgsm_sc4 = eval_sympy_sc(best_model, tokenizer, mgsm_ru_rows, k=4, batch_size=16)
        print(
            f"[1.7B MGSM-RU n={mgsm_ev['total']}] greedy={mgsm_ev['sympy_acc']*100:.1f}% "
            f"(parse={mgsm_ev['parse_rate']*100:.1f}%) | SC@4={mgsm_sc4['sympy_acc']*100:.1f}%",
            flush=True,
        )

    svamp_ev.pop("samples", None)
    sealed_ev.pop("samples", None)
    print(
        f"[1.7B SVAMP n={svamp_ev['total']}] parse={svamp_ev['parse_rate']*100:.1f}% | sympy_acc={svamp_ev['sympy_acc']*100:.1f}%",
        flush=True,
    )
    print(
        f"[1.7B SEALED GREEDY n={sealed_ev['total']}] parse={sealed_ev['parse_rate']*100:.1f}% | "
        f"sympy_acc={sealed_ev['sympy_acc']*100:.1f}% | "
        f"EN={sealed_ev['by_lang'].get('en', {}).get('sympy_acc', 0)*100:.1f}% | "
        f"RU={sealed_ev['by_lang'].get('ru', {}).get('sympy_acc', 0)*100:.1f}%",
        flush=True,
    )
    print(
        f"[1.7B SEALED SC@4 n={sealed_sc4['total']}] parse={sealed_sc4['parse_rate']*100:.1f}% | "
        f"sympy_acc={sealed_sc4['sympy_acc']*100:.1f}% | "
        f"EN={sealed_sc4['by_lang'].get('en', {}).get('sympy_acc', 0)*100:.1f}% | "
        f"RU={sealed_sc4['by_lang'].get('ru', {}).get('sympy_acc', 0)*100:.1f}%",
        flush=True,
    )

    return {
        "model": model_name,
        "train_total": len(train_rows),
        "epochs": epochs,
        "lr": lr,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "volume_checkpoint": f"mathmind-translator-vol:/{save_subdir}",
        "history": history,
        "best_dev": best_dev,
        "svamp_test": svamp_ev,
        "sealed_test_greedy": sealed_ev,
        "sealed_test_sc4": sealed_sc4,
        "mgsm_ru_greedy": mgsm_ev,
        "mgsm_ru_sc4": mgsm_sc4,
    }


@app.local_entrypoint()
def main(
    dev_jsonl: str = "data/pilot/gsm8k_pilot_dev.jsonl",
    svamp_jsonl: str = "data/pilot/svamp_test.jsonl",
    sealed_test_jsonl: str = "data/pilot/gsm8k_pilot_sealed_test.jsonl",
    mgsm_ru_jsonl: str = "",
    ru_distill_file: str = "",
    extra_distill_files: str = "",
    replace_ru: bool = True,
    ru_oversample: int = 1,
    save_subdir: str = "translator_qwen3_1_7b_distill_best",
    epochs: int = 2,
    lr: float = 2e-5,
    report_out: str = "runs/translator_1_7b_modal_report.json",
) -> None:
    def _load(p: str) -> list[dict[str, Any]]:
        with Path(p).open(encoding="utf-8") as f:
            return [json.loads(ln) for ln in f if ln.strip()]

    mgsm_rows = _load(mgsm_ru_jsonl) if mgsm_ru_jsonl else None
    rep = train_1_7b_remote.remote(
        _load(dev_jsonl),
        _load(svamp_jsonl),
        _load(sealed_test_jsonl),
        mgsm_rows,
        ru_distill_file=ru_distill_file,
        extra_distill_files=extra_distill_files,
        replace_ru=replace_ru,
        ru_oversample=ru_oversample,
        save_subdir=save_subdir,
        epochs=epochs,
        lr=lr,
    )
    out_p = Path(report_out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(rep, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Saved 1.7B report to {out_p}")
