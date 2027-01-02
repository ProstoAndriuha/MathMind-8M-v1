"""Stage 3 Dr. GRPO (arXiv:2503.20783) with SymPy oracle for MathMind Translator on Modal H100.

Features:
- Starts from Stage 2 RFT checkpoint `/vol/translator_qwen3_06b_rft_best`
- Samples hard-frontier EN+RU problems from `/vol/grpo_frontier.jsonl` (6,789 problems)
  mixed with 10% refusal/abstention prompts (`MISSING_DATA`, `CONFLICT_DATA`, `UNSUPPORTED`)
- Dr. GRPO advantage (`r - mean(r)`, NO std division) + DAPO Clip-Higher (`0.2 / 0.28`)
  + DAPO Dynamic Sampling (skip zero-variance groups) + Asymmetric Abstention Reward
- Evaluates every 50 steps on `dev` (300), saves best to `/vol/translator_qwen3_06b_grpo_best`
- Final eval on `dev` (300), `SVAMP` (300), and `sealed_test` (200)
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import random
import time
from typing import Any

import modal


app = modal.App("mathmind-translator-grpo")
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


def score_rollout(pred_text: str, gold_answer: str, gen_len: int) -> tuple[float, str]:
    """Compute SymPy oracle + Asymmetric Abstention reward for a single completion."""
    import sympy as sp
    from src.ir_v01 import IRParseError, canonicalize_ir, equiv_sympy, execute_ir, extract_ir_block

    is_refusal = gold_answer in ("MISSING_DATA", "CONFLICT_DATA", "UNSUPPORTED")
    try:
        ir_body = extract_ir_block(pred_text)
    except IRParseError:
        return -0.5, "NO_IR"

    canon = canonicalize_ir(f"<ir>\n{ir_body}\n</ir>")
    res = execute_ir(canon, timeout_s=0.15)

    if is_refusal:
        if res.status == gold_answer:
            return 0.8, "REFUSAL_OK"
        if res.status == "OK":
            return -2.0, "HALLUCINATED_FORMULA"
        return -0.5, "REFUSAL_WRONG"

    if res.status != "OK":
        return -0.5, res.status

    gold_val = (
        sp.Rational(gold_answer)
        if ("." in str(gold_answer) or "/" in str(gold_answer))
        else sp.Integer(gold_answer)
    )
    if equiv_sympy(res.value, gold_val, timeout_s=0.15):
        bonus = 0.05 if gen_len <= 110 else 0.0
        return 1.0 + bonus, "CORRECT"
    return 0.05, "WRONG_ANSWER"


@app.function(
    image=image,
    gpu="H100",
    timeout=3600,
    volumes={"/vol": vol},
)
def run_grpo_remote(
    dev_rows: list[dict[str, Any]],
    svamp_rows: list[dict[str, Any]],
    sealed_test_rows: list[dict[str, Any]],
    *,
    init_subdir: str = "translator_qwen3_06b_rft_best",
    save_subdir: str = "translator_qwen3_06b_grpo_best",
    total_steps: int = 240,
    prompts_per_step: int = 8,
    group_size: int = 8,
    max_new_tokens: int = 200,
    lr: float = 4e-6,
    kl_coef: float = 0.005,
    eps_low: float = 0.2,
    eps_high: float = 0.28,
    eval_every: int = 60,
    mb: int = 16,
    grad_ckpt: bool = False,
    ru_oversample: int = 1,
    run_sc4: bool = False,
    seed: int = 2026,
) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from src.translator_data import generate_synthetic_examples
    from src.translator_eval import evaluate_model, format_prompt

    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32 = True

    init_dir = Path("/vol") / init_subdir
    save_dir = Path("/vol") / save_subdir
    frontier_path = Path("/vol") / "grpo_frontier.jsonl"

    with frontier_path.open(encoding="utf-8") as f:
        frontier_raw = [json.loads(ln) for ln in f if ln.strip()]

    frontier = list(frontier_raw)
    if ru_oversample > 1:
        ru_items = [r for r in frontier_raw if r.get("lang") == "ru"]
        frontier.extend(ru_items * (ru_oversample - 1))
        print(f"[GRPO] RU oversample x{ru_oversample}: +{len(ru_items)*(ru_oversample-1)} RU items", flush=True)

    # Mix 10% refusal prompts for Asymmetric Abstention Reward
    synth = generate_synthetic_examples(2000, seed=seed + 99)
    refusals = [r for r in synth if r["category"] == "refusal"]
    pool = frontier + refusals[: max(200, len(frontier) // 10)]
    random.shuffle(pool)
    print(f"[GRPO] Pool={len(pool)} (frontier={len(frontier)}, refusals={len(pool)-len(frontier)})", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(init_dir)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id
    eos_id = tokenizer.eos_token_id

    policy = AutoModelForCausalLM.from_pretrained(init_dir, dtype=torch.bfloat16, device_map="cuda")
    if grad_ckpt:
        policy.gradient_checkpointing_enable()
    ref_model = AutoModelForCausalLM.from_pretrained(init_dir, dtype=torch.bfloat16, device_map="cuda")
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    optimizer = torch.optim.AdamW(
        policy.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.01, fused=True
    )

    def _compute_token_logps(
        mdl: Any, full_ids: torch.Tensor, attn_mask: torch.Tensor, prompt_len: int
    ) -> torch.Tensor:
        logits = mdl(input_ids=full_ids, attention_mask=attn_mask).logits
        # Predict tokens at positions prompt_len .. L-1 using logits at prompt_len-1 .. L-2
        shift_logits = logits[:, prompt_len - 1 : -1, :]
        shift_targets = full_ids[:, prompt_len:]
        log_probs = F.log_softmax(shift_logits.float(), dim=-1)
        return log_probs.gather(dim=-1, index=shift_targets.unsqueeze(-1)).squeeze(-1)

    t0 = time.perf_counter()
    history: list[dict[str, Any]] = []
    # Baseline eval of init checkpoint on dev
    policy.eval()
    init_dev = evaluate_model(policy, tokenizer, dev_rows, few_shot=False, batch_size=32)
    best_acc = init_dev["sympy_acc"]
    best_dev = init_dev
    save_dir.mkdir(parents=True, exist_ok=True)
    policy.save_pretrained(save_dir)
    tokenizer.save_pretrained(save_dir)
    vol.commit()
    print(
        f"[GRPO INIT] dev parse={init_dev['parse_rate']*100:.1f}% | sympy_acc={best_acc*100:.1f}% "
        f"(EN {init_dev['by_lang'].get('en',{}).get('sympy_acc',0)*100:.1f}%, "
        f"RU {init_dev['by_lang'].get('ru',{}).get('sympy_acc',0)*100:.1f}%)",
        flush=True,
    )

    pool_idx = 0
    running_rew = 0.0
    running_acc = 0.0
    running_kept = 0
    running_n = 0

    for step in range(1, total_steps + 1):
        # Sample batch of prompts
        batch_rows = []
        for _ in range(prompts_per_step):
            if pool_idx >= len(pool):
                random.shuffle(pool)
                pool_idx = 0
            batch_rows.append(pool[pool_idx])
            pool_idx += 1

        prompts_str = [format_prompt(tokenizer, r["question"], few_shot=False) for r in batch_rows]
        enc = tokenizer(
            prompts_str, return_tensors="pt", padding=True, truncation=True, max_length=640
        ).to("cuda")
        prompt_len = enc["input_ids"].shape[1]

        # Repeat each prompt group_size times for parallel generation
        rep_ids = enc["input_ids"].repeat_interleave(group_size, dim=0)
        rep_mask = enc["attention_mask"].repeat_interleave(group_size, dim=0)

        policy.eval()
        policy.config.use_cache = True
        with torch.inference_mode():
            gen_ids = policy.generate(
                input_ids=rep_ids,
                attention_mask=rep_mask,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=0.8,
                top_p=0.95,
                pad_token_id=pad_id,
                eos_token_id=eos_id,
            )

        comp_ids = gen_ids[:, prompt_len:]
        # Build completion mask (1 up to and including first eos_id, 0 after)
        is_eos = comp_ids == eos_id
        eos_cumsum = is_eos.cumsum(dim=1)
        comp_mask = ((eos_cumsum == 0) | ((eos_cumsum == 1) & is_eos)) & (comp_ids != pad_id)
        comp_lens = comp_mask.sum(dim=1).tolist()
        comp_texts = [
            tokenizer.decode(seq[: max(1, int(l))], skip_special_tokens=True).strip()
            for seq, l in zip(comp_ids, comp_lens)
        ]

        # Score with SymPy oracle
        rewards_list: list[float] = []
        correct_cnt = 0
        for i, (txt, clen) in enumerate(zip(comp_texts, comp_lens)):
            row = batch_rows[i // group_size]
            rew, tag = score_rollout(txt, str(row["gold_answer"]), int(clen))
            rewards_list.append(rew)
            if tag in ("CORRECT", "REFUSAL_OK"):
                correct_cnt += 1

        rewards = torch.tensor(rewards_list, dtype=torch.float32, device="cuda").view(
            prompts_per_step, group_size
        )
        # Dr. GRPO: center by group mean ONLY (no std division)
        adv = rewards - rewards.mean(dim=1, keepdim=True)
        # DAPO Dynamic Sampling: keep only groups with non-zero variance
        active_groups = rewards.std(dim=1) > 1e-4
        n_active = int(active_groups.sum().item())

        running_rew += float(rewards.mean().item())
        running_acc += correct_cnt / len(rewards_list)
        running_kept += n_active
        running_n += 1

        if n_active == 0:
            continue

        # Filter to active rollouts only
        active_mask = active_groups.repeat_interleave(group_size)
        sel_ids = gen_ids[active_mask]
        sel_comp_mask = comp_mask[active_mask].float()
        sel_adv = adv.view(-1)[active_mask]
        sel_attn = torch.cat(
            [rep_mask[active_mask], (sel_ids[:, prompt_len:] != pad_id).long()], dim=1
        )

        # Compute old & ref logprobs without grad
        with torch.inference_mode():
            old_logps = _compute_token_logps(policy, sel_ids, sel_attn, prompt_len)
            ref_logps = _compute_token_logps(ref_model, sel_ids, sel_attn, prompt_len)

        # Policy update (1 on-policy step, micro-batched to keep VRAM bounded)
        policy.train()
        policy.config.use_cache = False
        optimizer.zero_grad(set_to_none=True)

        n_sel = sel_ids.shape[0]
        total_loss_val = 0.0
        for s in range(0, n_sel, mb):
            e = min(n_sel, s + mb)
            cur_logps = _compute_token_logps(policy, sel_ids[s:e], sel_attn[s:e], prompt_len)
            ratio = torch.exp(cur_logps - old_logps[s:e])
            adv_mb = sel_adv[s:e].unsqueeze(1)
            surr1 = ratio * adv_mb
            surr2 = torch.clamp(ratio, 1.0 - eps_low, 1.0 + eps_high) * adv_mb
            pg_loss = -torch.min(surr1, surr2)

            # Schulman k3 KL estimator
            log_r = ref_logps[s:e] - cur_logps
            kl = torch.exp(log_r) - log_r - 1.0

            # Dr. GRPO: normalize by fixed constant max_new_tokens (no length bias)
            mb_mask = sel_comp_mask[s:e]
            loss_mb = ((pg_loss + kl_coef * kl) * mb_mask).sum() / (n_sel * max_new_tokens)
            loss_mb.backward()
            total_loss_val += float(loss_mb.detach().item())

        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        # Cosine LR
        progress = step / max(1, total_steps)
        cur_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress)))
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        if step % 20 == 0:
            print(
                f"  step {step}/{total_steps} | rew={running_rew/running_n:.3f} | "
                f"rollout_acc={running_acc/running_n*100:.1f}% | active={running_kept/running_n:.1f}/{prompts_per_step} | "
                f"loss={total_loss_val:.4f} | {(time.perf_counter()-t0)/60:.1f}m",
                flush=True,
            )
            running_rew = 0.0
            running_acc = 0.0
            running_kept = 0
            running_n = 0

        if step % eval_every == 0 or step == total_steps:
            policy.eval()
            policy.config.use_cache = True
            dev_ev = evaluate_model(policy, tokenizer, dev_rows, few_shot=False, batch_size=32)
            en_acc = dev_ev["by_lang"].get("en", {}).get("sympy_acc", 0.0)
            ru_acc = dev_ev["by_lang"].get("ru", {}).get("sympy_acc", 0.0)
            print(
                f"[GRPO EVAL step {step}] dev parse={dev_ev['parse_rate']*100:.1f}% | "
                f"sympy_acc={dev_ev['sympy_acc']*100:.1f}% (EN {en_acc*100:.1f}%, RU {ru_acc*100:.1f}%) | "
                f"{(time.perf_counter()-t0)/60:.1f}m",
                flush=True,
            )
            history.append(
                {
                    "step": step,
                    "dev_parse": dev_ev["parse_rate"],
                    "dev_sympy_acc": dev_ev["sympy_acc"],
                    "dev_en": en_acc,
                    "dev_ru": ru_acc,
                }
            )
            if dev_ev["sympy_acc"] >= best_acc:
                best_acc = dev_ev["sympy_acc"]
                best_dev = dev_ev
                policy.save_pretrained(save_dir)
                tokenizer.save_pretrained(save_dir)
                vol.commit()
                print(f"  -> saved best GRPO checkpoint to {save_dir} ({best_acc*100:.1f}%)", flush=True)

    # Final eval of best GRPO checkpoint on SVAMP & sealed_test
    del policy, ref_model
    torch.cuda.empty_cache()
    best_model = AutoModelForCausalLM.from_pretrained(save_dir, dtype=torch.bfloat16, device_map="cuda")
    svamp_ev = evaluate_model(best_model, tokenizer, svamp_rows, few_shot=False, batch_size=32)
    sealed_ev = evaluate_model(best_model, tokenizer, sealed_test_rows, few_shot=False, batch_size=32)
    svamp_ev.pop("samples", None)
    sealed_ev.pop("samples", None)
    print(
        f"[GRPO SVAMP n={svamp_ev['total']}] parse={svamp_ev['parse_rate']*100:.1f}% | sympy_acc={svamp_ev['sympy_acc']*100:.1f}%",
        flush=True,
    )
    print(
        f"[GRPO SEALED TEST n={sealed_ev['total']}] parse={sealed_ev['parse_rate']*100:.1f}% | "
        f"sympy_acc={sealed_ev['sympy_acc']*100:.1f}% | "
        f"EN={sealed_ev['by_lang'].get('en', {}).get('sympy_acc', 0)*100:.1f}% | "
        f"RU={sealed_ev['by_lang'].get('ru', {}).get('sympy_acc', 0)*100:.1f}%",
        flush=True,
    )

    sealed_sc4 = None
    if run_sc4:
        from src.modal_translator_1_7b import eval_sympy_sc
        sealed_sc4 = eval_sympy_sc(best_model, tokenizer, sealed_test_rows, k=4, max_new_tokens=max_new_tokens)
        print(
            f"[GRPO SEALED SC@4 n={sealed_sc4['total']}] parse={sealed_sc4['parse_rate']*100:.1f}% | "
            f"sympy_acc={sealed_sc4['sympy_acc']*100:.1f}% | "
            f"EN={sealed_sc4['by_lang'].get('en', {}).get('sympy_acc', 0)*100:.1f}% | "
            f"RU={sealed_sc4['by_lang'].get('ru', {}).get('sympy_acc', 0)*100:.1f}%",
            flush=True,
        )

    out_rep = {
        "init_subdir": init_subdir,
        "total_steps": total_steps,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "volume_checkpoint": f"mathmind-translator-vol:/{save_subdir}",
        "history": history,
        "best_dev": best_dev,
        "svamp_test": svamp_ev,
        "sealed_test": sealed_ev,
    }
    if sealed_sc4 is not None:
        out_rep["sealed_test_sc4"] = sealed_sc4
    return out_rep


@app.local_entrypoint()
def main(
    dev_jsonl: str = "data/pilot/gsm8k_pilot_dev.jsonl",
    svamp_jsonl: str = "data/pilot/svamp_test.jsonl",
    sealed_test_jsonl: str = "data/pilot/gsm8k_pilot_sealed_test.jsonl",
    init_subdir: str = "translator_qwen3_06b_rft_best",
    save_subdir: str = "translator_qwen3_06b_grpo_best",
    steps: int = 240,
    lr: float = 4e-6,
    max_new_tokens: int = 200,
    mb: int = 16,
    grad_ckpt: bool = False,
    ru_oversample: int = 1,
    run_sc4: bool = False,
    eval_every: int = 60,
    report_out: str = "runs/translator_grpo_modal_report.json",
) -> None:
    def _load(p: str) -> list[dict[str, Any]]:
        with Path(p).open(encoding="utf-8") as f:
            return [json.loads(ln) for ln in f if ln.strip()]

    rep = run_grpo_remote.remote(
        _load(dev_jsonl),
        _load(svamp_jsonl),
        _load(sealed_test_jsonl),
        init_subdir=init_subdir,
        save_subdir=save_subdir,
        total_steps=steps,
        lr=lr,
        max_new_tokens=max_new_tokens,
        mb=mb,
        grad_ckpt=grad_ckpt,
        ru_oversample=ru_oversample,
        run_sc4=run_sc4,
        eval_every=eval_every,
    )
    out_p = Path(report_out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(rep, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Saved GRPO report to {out_p}")
