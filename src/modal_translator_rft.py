"""Stage 2 RFT (STaR) for MathMind Translator (Qwen3-0.6B) on Modal H100.

Pipeline:
1. Load Stage 1 SFT checkpoint from `/vol/translator_qwen3_06b_sft_best`
2. Run fast vLLM sampling (`k=8`, `temp=0.7`) across ~24k EN+RU real word problems
3. Verify every candidate with `canonicalize_ir` + `execute_ir` + `equiv_sympy`
   - Keep up to 2 shortest distinct verified traces per problem
   - Save hard-frontier prompts (`1 <= hits <= 6`) to `/vol/grpo_frontier.jsonl` for Stage 3 Dr. GRPO!
4. Mix verified RFT traces with 4,000 synthetic IR v0.1 primitives + refusal/FaithEval pairs
5. Run 2 epochs of Full FT bf16 SFT (`lr=1.5e-5`, `bs=16`, `grad_accum=2`, `fused AdamW`)
6. Evaluate on `dev` (300), `SVAMP` (300), and `sealed_test` (200); save best to `/vol/translator_qwen3_06b_rft_best`
"""

from __future__ import annotations

import gc
import json
import math
from pathlib import Path
import random
import time
from typing import Any

import modal


app = modal.App("mathmind-translator-rft")
vol = modal.Volume.from_name("mathmind-translator-vol", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "vllm>=0.8.0",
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


@app.function(
    image=image,
    gpu="H100",
    timeout=3600,
    volumes={"/vol": vol},
)
def run_rft_remote(
    prompt_pool: list[dict[str, Any]],
    dev_rows: list[dict[str, Any]],
    svamp_rows: list[dict[str, Any]],
    sealed_test_rows: list[dict[str, Any]],
    *,
    init_subdir: str = "translator_qwen3_06b_sft_best",
    save_subdir: str = "translator_qwen3_06b_rft_best",
    k_samples: int = 8,
    max_keep_per_problem: int = 2,
    synth_mix: int = 4000,
    epochs: int = 2,
    lr: float = 1.5e-5,
    batch_size: int = 16,
    grad_accum: int = 2,
    seed: int = 2026,
) -> dict[str, Any]:
    import sympy as sp
    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from vllm import LLM, SamplingParams

    from src.ir_v01 import IRParseError, canonicalize_ir, equiv_sympy, execute_ir, extract_ir_block
    from src.translator_data import generate_synthetic_examples
    from src.translator_eval import evaluate_model, format_prompt
    from src.translator_sft import TranslatorSFTDataset, make_collate_fn

    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32 = True

    init_dir = Path("/vol") / init_subdir
    save_dir = Path("/vol") / save_subdir
    frontier_path = Path("/vol") / "grpo_frontier.jsonl"

    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(init_dir)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    print(f"[RFT] Phase 1: vLLM k={k_samples} rollouts on {len(prompt_pool)} problems...", flush=True)
    prompts = [format_prompt(tokenizer, r["question"], few_shot=False) for r in prompt_pool]

    llm = LLM(
        model=str(init_dir),
        dtype="bfloat16",
        max_model_len=1024,
        gpu_memory_utilization=0.88,
    )
    sp_params = SamplingParams(
        n=k_samples,
        temperature=0.7,
        top_p=0.95,
        max_tokens=256,
        seed=seed,
    )
    vllm_outs = llm.generate(prompts, sp_params)
    t_gen = time.perf_counter() - t0
    print(f"[RFT] vLLM generation done in {t_gen/60:.1f}m. Verifying with SymPy...", flush=True)

    # Free vLLM GPU memory cleanly before PyTorch training
    del llm
    gc.collect()
    torch.cuda.empty_cache()

    t_ver = time.perf_counter()
    rft_rows: list[dict[str, Any]] = []
    frontier_rows: list[dict[str, Any]] = []
    solved_problems = 0
    solved_by_lang = {"en": 0, "ru": 0}
    total_by_lang = {"en": 0, "ru": 0}

    for row, out in zip(prompt_pool, vllm_outs):
        lang = row.get("lang", "en")
        total_by_lang[lang] = total_by_lang.get(lang, 0) + 1
        gold_raw = row["gold_answer"]
        gold_val = (
            sp.Rational(gold_raw)
            if ("." in str(gold_raw) or "/" in str(gold_raw))
            else sp.Integer(gold_raw)
        )

        valid_candidates: list[tuple[int, str, str]] = []
        seen_ir: set[str] = set()
        hits = 0

        for cand in out.outputs:
            text = cand.text.strip()
            try:
                ir_body = extract_ir_block(text)
            except IRParseError:
                continue
            canon_ir = canonicalize_ir(f"<ir>\n{ir_body}\n</ir>")
            res = execute_ir(canon_ir, timeout_s=0.15)
            if res.status == "OK" and equiv_sympy(res.value, gold_val, timeout_s=0.15):
                hits += 1
                if canon_ir not in seen_ir:
                    seen_ir.add(canon_ir)
                    plan_part = text.split("<ir>", 1)[0].strip()
                    valid_candidates.append((len(canon_ir), plan_part, canon_ir))

        if hits > 0:
            solved_problems += 1
            solved_by_lang[lang] = solved_by_lang.get(lang, 0) + 1
            # Prefer shortest distinct verified IR traces
            valid_candidates.sort(key=lambda x: x[0])
            for j, (_l, plan_part, canon_ir) in enumerate(valid_candidates[:max_keep_per_problem]):
                rft_rows.append(
                    {
                        "id": f"rft_{row['id']}_{j}",
                        "lang": lang,
                        "question": row["question"],
                        "gold_answer": gold_raw,
                        "plan_text": plan_part,
                        "ir_text": canon_ir,
                    }
                )
        # Hard frontier for Stage 3 Dr. GRPO: solved 1..6 out of 8 (learnable non-zero advantage!)
        if 1 <= hits <= k_samples - 2:
            frontier_rows.append({**row, "rft_hits": hits})

    # Save hard frontier to Modal Volume for Stage 3 Dr. GRPO
    frontier_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in frontier_rows) + "\n",
        encoding="utf-8",
    )
    vol.commit()

    print(
        f"[RFT] Verified in {time.perf_counter()-t_ver:.1f}s | pass@{k_samples}: "
        f"{solved_problems}/{len(prompt_pool)} ({solved_problems/len(prompt_pool)*100:.1f}%) | "
        f"EN {solved_by_lang.get('en',0)}/{total_by_lang.get('en',1)} | "
        f"RU {solved_by_lang.get('ru',0)}/{total_by_lang.get('ru',1)} | "
        f"kept traces={len(rft_rows)} | GRPO frontier={len(frontier_rows)}",
        flush=True,
    )

    # Mix with synthetic IR v0.1 primitives + refusals + FaithEval
    synth_rows = generate_synthetic_examples(synth_mix, seed=seed + 7)
    train_rows = rft_rows + synth_rows
    random.shuffle(train_rows)

    print(f"[RFT] Phase 2: Full FT bf16 SFT on {len(train_rows)} verified traces ({epochs} epochs)...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        init_dir, dtype=torch.bfloat16, device_map="cuda"
    )
    model.config.use_cache = False

    ds = TranslatorSFTDataset(train_rows, tokenizer, max_seq_len=768)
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

    t_train = time.perf_counter()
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
                        f"lr={cur_lr:.2e} | {(time.perf_counter()-t_train)/60:.1f}m",
                        flush=True,
                    )

        avg_loss = ep_loss / max(1, ep_batches)
        model.config.use_cache = True
        dev_ev = evaluate_model(model, tokenizer, dev_rows, few_shot=False, batch_size=32)
        en_acc = dev_ev["by_lang"].get("en", {}).get("sympy_acc", 0.0)
        ru_acc = dev_ev["by_lang"].get("ru", {}).get("sympy_acc", 0.0)
        print(
            f"[RFT EPOCH {epoch}/{epochs}] loss={avg_loss:.4f} | dev parse={dev_ev['parse_rate']*100:.1f}% | "
            f"sympy_acc={dev_ev['sympy_acc']*100:.1f}% (EN {en_acc*100:.1f}%, RU {ru_acc*100:.1f}%)",
            flush=True,
        )
        history.append(
            {
                "epoch": epoch,
                "loss": round(avg_loss, 5),
                "dev_parse": dev_ev["parse_rate"],
                "dev_sympy_acc": dev_ev["sympy_acc"],
                "dev_en": en_acc,
                "dev_ru": ru_acc,
            }
        )
        if dev_ev["sympy_acc"] >= best_acc:
            best_acc = dev_ev["sympy_acc"]
            best_dev = dev_ev
            save_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(save_dir)
            tokenizer.save_pretrained(save_dir)
            vol.commit()
            print(f"  -> saved best RFT checkpoint to {save_dir}", flush=True)

    # Evaluate best RFT checkpoint on SVAMP + sealed_test
    best_model = AutoModelForCausalLM.from_pretrained(save_dir, dtype=torch.bfloat16, device_map="cuda")
    svamp_ev = evaluate_model(best_model, tokenizer, svamp_rows, few_shot=False, batch_size=32)
    sealed_ev = evaluate_model(best_model, tokenizer, sealed_test_rows, few_shot=False, batch_size=32)
    svamp_ev.pop("samples", None)
    sealed_ev.pop("samples", None)
    print(
        f"[SVAMP n={svamp_ev['total']}] parse={svamp_ev['parse_rate']*100:.1f}% | sympy_acc={svamp_ev['sympy_acc']*100:.1f}%",
        flush=True,
    )
    print(
        f"[SEALED TEST n={sealed_ev['total']}] parse={sealed_ev['parse_rate']*100:.1f}% | "
        f"sympy_acc={sealed_ev['sympy_acc']*100:.1f}% | "
        f"EN={sealed_ev['by_lang'].get('en', {}).get('sympy_acc', 0)*100:.1f}% | "
        f"RU={sealed_ev['by_lang'].get('ru', {}).get('sympy_acc', 0)*100:.1f}%",
        flush=True,
    )

    return {
        "rft_pool_size": len(prompt_pool),
        "pass_at_k": round(solved_problems / len(prompt_pool), 4),
        "rft_kept_traces": len(rft_rows),
        "grpo_frontier_size": len(frontier_rows),
        "train_total": len(train_rows),
        "elapsed_total_s": round(time.perf_counter() - t0, 2),
        "volume_checkpoint": f"mathmind-translator-vol:/{save_subdir}",
        "history": history,
        "best_dev": best_dev,
        "svamp_test": svamp_ev,
        "sealed_test": sealed_ev,
    }


@app.local_entrypoint()
def main(
    pool_jsonl: str = "data/translator_rft_prompts.jsonl",
    dev_jsonl: str = "data/pilot/gsm8k_pilot_dev.jsonl",
    svamp_jsonl: str = "data/pilot/svamp_test.jsonl",
    sealed_test_jsonl: str = "data/pilot/gsm8k_pilot_sealed_test.jsonl",
    epochs: int = 2,
    lr: float = 1.5e-5,
    report_out: str = "runs/translator_rft_modal_report.json",
) -> None:
    def _load(p: str) -> list[dict[str, Any]]:
        with Path(p).open(encoding="utf-8") as f:
            return [json.loads(ln) for ln in f if ln.strip()]

    rep = run_rft_remote.remote(
        _load(pool_jsonl),
        _load(dev_jsonl),
        _load(svamp_jsonl),
        _load(sealed_test_jsonl),
        epochs=epochs,
        lr=lr,
    )
    out_p = Path(report_out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(rep, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Saved RFT report to {out_p}")
