"""Teacher-distilled reasoning `<plan>` + `<ir>` (`Qwen3-4B` -> `Qwen3-0.6B`) on Modal H100.

Why this breaks the ~55% no-think ceiling:
- Teacher (`Qwen/Qwen3-4B` via vLLM) generates 2-4 concise step-by-step reasoning lines
  inside `<plan>` BEFORE emitting strict SSA `<ir>` (CRANE ICML 2025 pattern).
- Adds native Russian school/EGE math (`Vikhrmodels/sdamgia`) to close the EN/RU gap.
- Filters 100% of teacher traces with `canonicalize_ir` + `execute_ir` + `equiv_sympy`.
- Trains fresh `Qwen/Qwen3-0.6B` (Full FT bf16, 3 epochs, fused AdamW) on distilled traces
  + synthetic IR v0.1 primitives & refusal pairs.
"""

from __future__ import annotations

import gc
import json
import math
from pathlib import Path
import random
import re
import time
from typing import Any

import modal


app = modal.App("mathmind-translator-distill")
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

TEACHER_SYSTEM_PROMPT = (
    "You are MathMind Translator. Convert the math word problem (EN or RU) into a concise "
    "step-by-step <plan> (2-4 short numbered lines explaining each calculation in the problem's language) "
    "followed by a strict SSA <ir> block.\n"
    "Rules:\n"
    "- Inside <ir>, use only: let t0..t31 = <expr>, eq: <expr> = <expr>, ineq: <expr> <op> <expr>, "
    "and a final query: eval(<expr>) or solve(x).\n"
    "- Allowed ops: + - * / % ^, functions: sqrt, abs, fact, comb, perm, log.\n"
    "- Never use commas in numbers; use decimals or fractions (e.g. 20/100).\n"
    "- Output ONLY <plan>...</plan> and <ir>...</ir>. No extra text."
)

TEACHER_FEW_SHOT: list[dict[str, str]] = [
    {
        "role": "user",
        "content": (
            "Natalia sold clips to 48 of her friends in April, and then she sold half "
            "as many clips in May. How many clips did Natalia sell altogether in April and May?"
        ),
    },
    {
        "role": "assistant",
        "content": (
            "<plan>\n"
            "1) May clips = half of April = 48 / 2\n"
            "2) Total clips = April + May\n"
            "</plan>\n"
            "<ir>\nlet t0 = 48/2\nlet t1 = 48+t0\neval(t1)\n</ir>"
        ),
    },
    {
        "role": "user",
        "content": (
            "В магазине 90 кг винограда каждые 6 месяцев. Производство выросло на 20%. "
            "Сколько кг винограда потребуется за год?"
        ),
    },
    {
        "role": "assistant",
        "content": (
            "<plan>\n"
            "1) За год (2 полугодия): 90 * 2\n"
            "2) Прирост 20%: годовой объём * (20 / 100)\n"
            "3) Итого: годовой объём + прирост\n"
            "</plan>\n"
            "<ir>\nlet t0 = 90*2\nlet t1 = t0*(20/100)\nlet t2 = t0+t1\neval(t2)\n</ir>"
        ),
    },
]

_PLAN_RE = re.compile(r"<plan>\s*(.*?)\s*</plan>", re.DOTALL)


@app.function(
    image=image,
    gpu="H100",
    timeout=3600,
    volumes={"/vol": vol},
)
def run_distill_and_train(
    prompt_pool: list[dict[str, Any]],
    dev_rows: list[dict[str, Any]],
    svamp_rows: list[dict[str, Any]],
    sealed_test_rows: list[dict[str, Any]],
    *,
    teacher_model: str = "Qwen/Qwen3-4B",
    student_model: str = "Qwen/Qwen3-0.6B",
    save_subdir: str = "translator_qwen3_06b_v2_distill_best",
    k_samples: int = 2,
    max_keep_per_problem: int = 2,
    synth_mix: int = 4000,
    epochs: int = 3,
    lr: float = 3e-5,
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
    from src.translator_eval import evaluate_model
    from src.translator_sft import TranslatorSFTDataset, make_collate_fn

    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32 = True

    save_dir = Path("/vol") / save_subdir
    distill_path = Path("/vol") / "distilled_qwen3_4b.jsonl"

    t0 = time.perf_counter()
    print(f"[DISTILL] Phase 1: Teacher {teacher_model} k={k_samples} on {len(prompt_pool)} EN+RU problems...", flush=True)
    t_tok = AutoTokenizer.from_pretrained(teacher_model)

    def _teacher_prompt(q: str) -> str:
        msgs = [{"role": "system", "content": TEACHER_SYSTEM_PROMPT}, *TEACHER_FEW_SHOT, {"role": "user", "content": q}]
        try:
            return t_tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            return t_tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    prompts = [_teacher_prompt(r["question"]) for r in prompt_pool]
    llm = LLM(
        model=teacher_model,
        dtype="bfloat16",
        max_model_len=1536,
        gpu_memory_utilization=0.90,
    )
    sp_params = SamplingParams(
        n=k_samples,
        temperature=0.6,
        top_p=0.95,
        max_tokens=320,
        seed=seed,
    )
    vllm_outs = llm.generate(prompts, sp_params)
    t_gen = time.perf_counter() - t0
    print(f"[DISTILL] Teacher generation done in {t_gen/60:.1f}m. Filtering with SymPy...", flush=True)

    del llm
    gc.collect()
    torch.cuda.empty_cache()

    distilled_rows: list[dict[str, Any]] = []
    solved_total = 0
    solved_by_lang = {"en": 0, "ru": 0}
    total_by_lang = {"en": 0, "ru": 0}
    solved_by_source: dict[str, int] = {}
    total_by_source: dict[str, int] = {}

    for row, out in zip(prompt_pool, vllm_outs):
        lang = row.get("lang", "en")
        src_name = row.get("source", "unknown")
        total_by_lang[lang] = total_by_lang.get(lang, 0) + 1
        total_by_source[src_name] = total_by_source.get(src_name, 0) + 1

        gold_raw = row["gold_answer"]
        gold_val = (
            sp.Rational(gold_raw)
            if ("." in str(gold_raw) or "/" in str(gold_raw))
            else sp.Integer(gold_raw)
        )

        valid_cands: list[tuple[int, str, str]] = []
        seen_ir: set[str] = set()

        for cand in out.outputs:
            text = cand.text.strip()
            pm = _PLAN_RE.search(text)
            if not pm:
                continue
            plan_body = pm.group(1).strip()
            if len(plan_body) < 10 or len(plan_body) > 500:
                continue
            try:
                ir_body = extract_ir_block(text)
            except IRParseError:
                continue
            try:
                canon_ir = canonicalize_ir(f"<ir>\n{ir_body}\n</ir>")
                res = execute_ir(canon_ir, timeout_s=0.15)
            except Exception:
                continue
            if res.status == "OK" and equiv_sympy(res.value, gold_val, timeout_s=0.15):
                if canon_ir not in seen_ir:
                    seen_ir.add(canon_ir)
                    plan_block = f"<plan>\n{plan_body}\n</plan>"
                    valid_cands.append((len(plan_block) + len(canon_ir), plan_block, canon_ir))

        if valid_cands:
            solved_total += 1
            solved_by_lang[lang] = solved_by_lang.get(lang, 0) + 1
            solved_by_source[src_name] = solved_by_source.get(src_name, 0) + 1
            valid_cands.sort(key=lambda x: x[0])
            for j, (_l, plan_block, canon_ir) in enumerate(valid_cands[:max_keep_per_problem]):
                distilled_rows.append(
                    {
                        "id": f"distill_{row['id']}_{j}",
                        "lang": lang,
                        "source": src_name,
                        "question": row["question"],
                        "gold_answer": gold_raw,
                        "plan_text": plan_block,
                        "ir_text": canon_ir,
                    }
                )

    distill_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in distilled_rows) + "\n",
        encoding="utf-8",
    )
    vol.commit()

    print(
        f"[DISTILL] Teacher pass@{k_samples}: {solved_total}/{len(prompt_pool)} ({solved_total/len(prompt_pool)*100:.1f}%) | "
        f"EN {solved_by_lang.get('en',0)}/{total_by_lang.get('en',1)} ({solved_by_lang.get('en',0)/max(1,total_by_lang.get('en',1))*100:.1f}%) | "
        f"RU {solved_by_lang.get('ru',0)}/{total_by_lang.get('ru',1)} ({solved_by_lang.get('ru',0)/max(1,total_by_lang.get('ru',1))*100:.1f}%) | "
        f"kept traces={len(distilled_rows)}",
        flush=True,
    )
    print("[DISTILL] By source:", json.dumps({k: f"{solved_by_source.get(k,0)}/{v}" for k, v in total_by_source.items()}), flush=True)

    # Phase 2: Fresh Qwen3-0.6B Full FT bf16 on distilled reasoning traces + synthetic primitives
    synth_rows = generate_synthetic_examples(synth_mix, seed=seed + 13)
    train_rows = distilled_rows + synth_rows
    random.shuffle(train_rows)

    print(f"[DISTILL] Phase 2: Training fresh {student_model} on {len(train_rows)} traces ({epochs} epochs)...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(student_model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(student_model, dtype=torch.bfloat16, device_map="cuda")
    model.config.use_cache = False

    ds = TranslatorSFTDataset(train_rows, tokenizer, max_seq_len=896)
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
                if opt_step % 200 == 0 or opt_step == total_opt_steps:
                    print(
                        f"  step {opt_step}/{total_opt_steps} | loss={ep_loss/ep_batches:.4f} | "
                        f"lr={cur_lr:.2e} | {(time.perf_counter()-t_train)/60:.1f}m",
                        flush=True,
                    )

        avg_loss = ep_loss / max(1, ep_batches)
        model.config.use_cache = True
        dev_ev = evaluate_model(
            model, tokenizer, dev_rows, few_shot=False, batch_size=32, max_new_tokens=320
        )
        en_acc = dev_ev["by_lang"].get("en", {}).get("sympy_acc", 0.0)
        ru_acc = dev_ev["by_lang"].get("ru", {}).get("sympy_acc", 0.0)
        print(
            f"[DISTILL EPOCH {epoch}/{epochs}] loss={avg_loss:.4f} | dev parse={dev_ev['parse_rate']*100:.1f}% | "
            f"sympy_acc={dev_ev['sympy_acc']*100:.1f}% (EN {en_acc*100:.1f}%, RU {ru_acc*100:.1f}%) | "
            f"toks={dev_ev['avg_gen_tokens']}",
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
            print(f"  -> saved best distilled checkpoint to {save_dir}", flush=True)

    # Evaluate best distilled checkpoint on SVAMP + sealed_test
    best_model = AutoModelForCausalLM.from_pretrained(save_dir, dtype=torch.bfloat16, device_map="cuda")
    svamp_ev = evaluate_model(
        best_model, tokenizer, svamp_rows, few_shot=False, batch_size=32, max_new_tokens=320
    )
    sealed_ev = evaluate_model(
        best_model, tokenizer, sealed_test_rows, few_shot=False, batch_size=32, max_new_tokens=320
    )
    svamp_ev.pop("samples", None)
    sealed_ev.pop("samples", None)
    print(
        f"[DISTILL SVAMP n={svamp_ev['total']}] parse={svamp_ev['parse_rate']*100:.1f}% | sympy_acc={svamp_ev['sympy_acc']*100:.1f}%",
        flush=True,
    )
    print(
        f"[DISTILL SEALED TEST n={sealed_ev['total']}] parse={sealed_ev['parse_rate']*100:.1f}% | "
        f"sympy_acc={sealed_ev['sympy_acc']*100:.1f}% | "
        f"EN={sealed_ev['by_lang'].get('en', {}).get('sympy_acc', 0)*100:.1f}% | "
        f"RU={sealed_ev['by_lang'].get('ru', {}).get('sympy_acc', 0)*100:.1f}%",
        flush=True,
    )

    return {
        "teacher": teacher_model,
        "student": student_model,
        "pool_size": len(prompt_pool),
        "teacher_pass_at_k": round(solved_total / len(prompt_pool), 4),
        "teacher_by_source": {k: f"{solved_by_source.get(k,0)}/{v}" for k, v in total_by_source.items()},
        "distilled_traces": len(distilled_rows),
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
    pool_jsonl: str = "data/translator_distill_pool.jsonl",
    dev_jsonl: str = "data/pilot/gsm8k_pilot_dev.jsonl",
    svamp_jsonl: str = "data/pilot/svamp_test.jsonl",
    sealed_test_jsonl: str = "data/pilot/gsm8k_pilot_sealed_test.jsonl",
    epochs: int = 3,
    lr: float = 3e-5,
    report_out: str = "runs/translator_distill_modal_report.json",
) -> None:
    def _load(p: str) -> list[dict[str, Any]]:
        with Path(p).open(encoding="utf-8") as f:
            return [json.loads(ln) for ln in f if ln.strip()]

    rep = run_distill_and_train.remote(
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
    print(f"Saved distill report to {out_p}")
