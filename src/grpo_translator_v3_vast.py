"""Stage 3 Dr. GRPO (arXiv:2503.20783) + Same-Basin Soup for `Translator v3` (`Qwen3-1.7B`) on Vast.ai L40S.

- Starts from SFT best checkpoint (`runs/translator_v3_qwen3_1_7b_best`).
- Online SymPy oracle + Asymmetric Abstention reward (`MISSING_DATA`, `CONFLICT_DATA`, `UNSUPPORTED`).
- Dr. GRPO (`r - mean(r)`, fixed length norm) + DAPO Clip-Higher (`0.2/0.28`) + DAPO Dynamic Sampling.
- Evaluates every 50 steps on `dev` (300), then runs Same-Basin Soup (`SFT + GRPO`) grid search on `dev`,
  saves ultimate winner to `runs/translator_v3_qwen3_1_7b_final`, and runs full eval (`dev`, `SVAMP`,
  `sealed`, `MGSM-RU`, greedy + SymPy SC@4).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import time
from typing import Any

import sympy as sp
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.ir_v01 import IRParseError, canonicalize_ir, equiv_sympy, execute_ir, extract_ir_block
from src.train_translator_v3_vast import eval_sympy_sc, load_jsonl
from src.translator_eval import evaluate_model, format_prompt


def score_rollout(pred_text: str, gold_answer: str, gen_len: int) -> tuple[float, str]:
    is_refusal = gold_answer in ("MISSING_DATA", "CONFLICT_DATA", "UNSUPPORTED")
    try:
        ir_body = extract_ir_block(pred_text)
    except IRParseError:
        return -0.5, "NO_IR"

    try:
        canon = canonicalize_ir(f"<ir>\n{ir_body}\n</ir>")
    except IRParseError:
        return -0.5, "PARSE_ERR"

    res = execute_ir(canon, timeout_s=0.15)
    if is_refusal:
        if res.status == gold_answer:
            return 0.8, "REFUSAL_OK"
        if res.status == "OK":
            return -2.0, "HALLUCINATED_FORMULA"
        return -0.5, "REFUSAL_WRONG"

    if res.status != "OK":
        return -0.5, res.status

    try:
        gs = str(gold_answer).strip().replace(",", "")
        gold_val = sp.Rational(gs) if ("." in gs or "/" in gs) else sp.Integer(gs)
    except Exception:
        return 0.0, "BAD_GOLD"

    if equiv_sympy(res.value, gold_val, timeout_s=0.15):
        bonus = 0.05 if gen_len <= 130 else 0.0
        return 1.0 + bonus, "CORRECT"
    return 0.05, "WRONG_ANSWER"


def _compute_token_logps(
    mdl: Any, full_ids: torch.Tensor, attn_mask: torch.Tensor, prompt_len: int
) -> torch.Tensor:
    logits = mdl(input_ids=full_ids, attention_mask=attn_mask).logits
    shift_logits = logits[:, prompt_len - 1 : -1, :]
    shift_targets = full_ids[:, prompt_len:]
    log_probs = F.log_softmax(shift_logits.float(), dim=-1)
    return log_probs.gather(dim=-1, index=shift_targets.unsqueeze(-1)).squeeze(-1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-dir", default="runs/translator_v3_qwen3_1_7b_best")
    ap.add_argument("--grpo-dir", default="runs/translator_v3_qwen3_1_7b_grpo_best")
    ap.add_argument("--final-dir", default="runs/translator_v3_qwen3_1_7b_final")
    ap.add_argument("--report-out", default="runs/translator_v3_final_report.json")
    ap.add_argument("--total-steps", type=int, default=200)
    ap.add_argument("--prompts-per-step", type=int, default=8)
    ap.add_argument("--group-size", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=224)
    ap.add_argument("--lr", type=float, default=4e-6)
    ap.add_argument("--kl-coef", type=float, default=0.005)
    ap.add_argument("--eps-low", type=float, default=0.2)
    ap.add_argument("--eps-high", type=float, default=0.28)
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--mb", type=int, default=8)
    ap.add_argument("--ru-oversample", type=int, default=2)
    ap.add_argument("--seed", type=int, default=2027)
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True

    dev_rows = load_jsonl(Path("data/pilot/gsm8k_pilot_dev.jsonl"))
    svamp_rows = load_jsonl(Path("data/pilot/svamp_test.jsonl"))
    sealed_rows = load_jsonl(Path("data/pilot/gsm8k_pilot_sealed_test.jsonl"))
    mgsm_ru_rows = load_jsonl(Path("data/eval/mgsm_ru.jsonl"))

    # Build GRPO prompt pool: real EN/RU problems (RU oversampled) + 10% refusals from hf_ir_v02
    allowed_src = {"d0rj/gsm8k-ru", "Vikhrmodels/sdamgia:math", "Vikhrmodels/sdamgia:mathb", "openai/gsm8k"}
    raw_pool = [r for r in load_jsonl(Path("data/translator_distill_pool.jsonl")) if r.get("source") in allowed_src]
    pool = list(raw_pool)
    if args.ru_oversample > 1:
        ru_items = [r for r in raw_pool if r.get("lang") == "ru"]
        pool.extend(ru_items * (args.ru_oversample - 1))

    synth_rows = load_jsonl(Path("data/hf_ir_v02/train.jsonl"))
    refusals = [r for r in synth_rows if r.get("category") == "refusal"]
    random.shuffle(refusals)
    pool.extend(refusals[: max(300, len(pool) // 12)])
    random.shuffle(pool)
    print(f"[GRPO] Pool={len(pool)} (refusals_added={min(len(refusals), max(300, len(raw_pool) // 12))})", flush=True)

    init_dir = Path(args.init_dir)
    grpo_dir = Path(args.grpo_dir)
    final_dir = Path(args.final_dir)
    grpo_dir.mkdir(parents=True, exist_ok=True)
    final_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(init_dir)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id
    eos_id = tokenizer.eos_token_id

    policy = AutoModelForCausalLM.from_pretrained(init_dir, torch_dtype=torch.bfloat16, device_map="cuda")
    policy.gradient_checkpointing_enable()
    ref_model = AutoModelForCausalLM.from_pretrained(init_dir, torch_dtype=torch.bfloat16, device_map="cuda")
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    optimizer = torch.optim.AdamW(
        policy.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01, fused=True
    )

    t0 = time.perf_counter()
    policy.eval()
    init_dev = evaluate_model(policy, tokenizer, dev_rows, batch_size=16, max_new_tokens=320)
    best_acc = init_dev["sympy_acc"]
    policy.save_pretrained(grpo_dir, safe_serialization=True)
    tokenizer.save_pretrained(grpo_dir)
    print(
        f"[GRPO INIT] dev={best_acc*100:.2f}% (EN {init_dev['by_lang']['en']['sympy_acc']*100:.1f}%, "
        f"RU {init_dev['by_lang']['ru']['sympy_acc']*100:.1f}%, parse {init_dev['parse_rate']*100:.1f}%)",
        flush=True,
    )

    history: list[dict[str, Any]] = []
    pool_idx = 0
    running_rew = 0.0
    running_acc = 0.0
    running_kept = 0
    running_n = 0

    for step in range(1, args.total_steps + 1):
        batch_rows = []
        for _ in range(args.prompts_per_step):
            if pool_idx >= len(pool):
                random.shuffle(pool)
                pool_idx = 0
            batch_rows.append(pool[pool_idx])
            pool_idx += 1

        prompts_str = [format_prompt(tokenizer, r["question"], few_shot=False) for r in batch_rows]
        enc = tokenizer(prompts_str, return_tensors="pt", padding=True, truncation=True, max_length=640).to("cuda")
        prompt_len = enc["input_ids"].shape[1]
        rep_ids = enc["input_ids"].repeat_interleave(args.group_size, dim=0)
        rep_mask = enc["attention_mask"].repeat_interleave(args.group_size, dim=0)

        policy.eval()
        policy.config.use_cache = True
        with torch.inference_mode():
            gen_ids = policy.generate(
                input_ids=rep_ids,
                attention_mask=rep_mask,
                max_new_tokens=args.max_new_tokens,
                do_sample=True,
                temperature=0.8,
                top_p=0.95,
                pad_token_id=pad_id,
                eos_token_id=eos_id,
            )

        comp_ids = gen_ids[:, prompt_len:]
        is_eos = comp_ids == eos_id
        eos_cumsum = is_eos.cumsum(dim=1)
        comp_mask = ((eos_cumsum == 0) | ((eos_cumsum == 1) & is_eos)) & (comp_ids != pad_id)
        comp_lens = comp_mask.sum(dim=1).tolist()
        comp_texts = [
            tokenizer.decode(seq[: max(1, int(l))], skip_special_tokens=True).strip()
            for seq, l in zip(comp_ids, comp_lens)
        ]

        rewards_list: list[float] = []
        correct_cnt = 0
        for i, (txt, clen) in enumerate(zip(comp_texts, comp_lens)):
            row = batch_rows[i // args.group_size]
            rew, tag = score_rollout(txt, str(row["gold_answer"]), int(clen))
            rewards_list.append(rew)
            if tag in ("CORRECT", "REFUSAL_OK"):
                correct_cnt += 1

        rewards = torch.tensor(rewards_list, dtype=torch.float32, device="cuda").view(
            args.prompts_per_step, args.group_size
        )
        adv = rewards - rewards.mean(dim=1, keepdim=True)
        active_groups = rewards.std(dim=1) > 1e-4
        n_active = int(active_groups.sum().item())

        running_rew += float(rewards.mean().item())
        running_acc += correct_cnt / len(rewards_list)
        running_kept += n_active
        running_n += 1

        if n_active > 0:
            active_mask = active_groups.repeat_interleave(args.group_size)
            sel_ids = gen_ids[active_mask]
            sel_comp_mask = comp_mask[active_mask].float()
            sel_adv = adv.view(-1)[active_mask]
            sel_attn = torch.cat(
                [rep_mask[active_mask], (sel_ids[:, prompt_len:] != pad_id).long()], dim=1
            )

            with torch.inference_mode():
                old_logps = _compute_token_logps(policy, sel_ids, sel_attn, prompt_len)
                ref_logps = _compute_token_logps(ref_model, sel_ids, sel_attn, prompt_len)

            policy.train()
            policy.config.use_cache = False
            optimizer.zero_grad(set_to_none=True)

            n_sel = sel_ids.shape[0]
            for s in range(0, n_sel, args.mb):
                e = min(n_sel, s + args.mb)
                cur_logps = _compute_token_logps(policy, sel_ids[s:e], sel_attn[s:e], prompt_len)
                ratio = torch.exp(cur_logps - old_logps[s:e])
                adv_mb = sel_adv[s:e].unsqueeze(1)
                surr1 = ratio * adv_mb
                surr2 = torch.clamp(ratio, 1.0 - args.eps_low, 1.0 + args.eps_high) * adv_mb
                pg_loss = -torch.min(surr1, surr2)

                log_r = ref_logps[s:e] - cur_logps
                kl = torch.exp(log_r) - log_r - 1.0
                mb_mask = sel_comp_mask[s:e]
                loss_mb = ((pg_loss + args.kl_coef * kl) * mb_mask).sum() / (n_sel * args.max_new_tokens)
                loss_mb.backward()

            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            progress = step / max(1, args.total_steps)
            cur_lr = args.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress)))
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr
            optimizer.step()

        if step % 10 == 0:
            print(
                f"step={step}/{args.total_steps} rew={running_rew/running_n:.3f} "
                f"rollout_acc={running_acc/running_n*100:.1f}% active={running_kept/running_n:.1f}/{args.prompts_per_step} "
                f"elapsed={time.perf_counter()-t0:.1f}s",
                flush=True,
            )
            running_rew = running_acc = running_kept = running_n = 0

        if step % args.eval_every == 0 or step == args.total_steps:
            policy.eval()
            policy.config.use_cache = True
            dev_res = evaluate_model(policy, tokenizer, dev_rows, batch_size=16, max_new_tokens=320)
            rec = {
                "step": step,
                "dev_parse": dev_res["parse_rate"],
                "dev_sympy_acc": dev_res["sympy_acc"],
                "dev_en": dev_res["by_lang"]["en"]["sympy_acc"],
                "dev_ru": dev_res["by_lang"]["ru"]["sympy_acc"],
                "elapsed_s": round(time.perf_counter() - t0, 1),
            }
            history.append(rec)
            print(f"[GRPO EVAL] {json.dumps(rec, ensure_ascii=False)}", flush=True)
            if dev_res["sympy_acc"] >= best_acc:
                best_acc = dev_res["sympy_acc"]
                policy.save_pretrained(grpo_dir, safe_serialization=True)
                tokenizer.save_pretrained(grpo_dir)
                print(f"[GRPO BEST SAVED] dev={best_acc*100:.2f}% -> {grpo_dir}", flush=True)

    # Free policy & ref_model before Same-Basin Soup
    del policy, ref_model, optimizer
    torch.cuda.empty_cache()

    # Same-Basin Soup grid search: alpha * GRPO + (1 - alpha) * SFT
    print("[SOUP] Loading SFT and GRPO checkpoints for Same-Basin Soup...", flush=True)
    sd_sft = AutoModelForCausalLM.from_pretrained(init_dir, torch_dtype=torch.bfloat16, device_map="cpu").state_dict()
    sd_grpo = AutoModelForCausalLM.from_pretrained(grpo_dir, torch_dtype=torch.bfloat16, device_map="cpu").state_dict()
    soup_model = AutoModelForCausalLM.from_pretrained(grpo_dir, torch_dtype=torch.bfloat16, device_map="cuda")
    soup_model.eval()

    soup_results: list[dict[str, Any]] = []
    best_alpha = 1.0
    best_soup_acc = -1.0
    best_dev_res: dict[str, Any] = {}

    for alpha in (0.0, 0.35, 0.5, 0.65, 1.0):
        blended = {
            k: ((1.0 - alpha) * sd_sft[k].float() + alpha * sd_grpo[k].float()).to(torch.bfloat16)
            for k in sd_sft
        }
        soup_model.load_state_dict(blended, strict=True)
        dev_res = evaluate_model(soup_model, tokenizer, dev_rows, batch_size=16, max_new_tokens=320)
        srec = {
            "alpha_grpo": alpha,
            "dev_sympy_acc": dev_res["sympy_acc"],
            "dev_en": dev_res["by_lang"]["en"]["sympy_acc"],
            "dev_ru": dev_res["by_lang"]["ru"]["sympy_acc"],
            "dev_parse": dev_res["parse_rate"],
        }
        soup_results.append(srec)
        print(f"[SOUP] {json.dumps(srec, ensure_ascii=False)}", flush=True)
        if dev_res["sympy_acc"] > best_soup_acc:
            best_soup_acc = dev_res["sympy_acc"]
            best_alpha = alpha
            best_dev_res = dev_res

    # Apply winning alpha & save final model
    final_sd = {
        k: ((1.0 - best_alpha) * sd_sft[k].float() + best_alpha * sd_grpo[k].float()).to(torch.bfloat16)
        for k in sd_sft
    }
    soup_model.load_state_dict(final_sd, strict=True)
    soup_model.save_pretrained(final_dir, safe_serialization=True)
    tokenizer.save_pretrained(final_dir)
    print(f"[FINAL WINNER] alpha_grpo={best_alpha} dev={best_soup_acc*100:.2f}% -> {final_dir}", flush=True)

    # Full final eval suite
    preds_dir = Path("runs/translator_v3_final_preds")
    preds_dir.mkdir(parents=True, exist_ok=True)
    dev_sc4 = eval_sympy_sc(soup_model, tokenizer, dev_rows, k=4, batch_size=16, save_preds_path=preds_dir / "dev_sc4.jsonl")
    svamp_res = evaluate_model(soup_model, tokenizer, svamp_rows, batch_size=16, max_new_tokens=256)
    sealed_greedy = evaluate_model(soup_model, tokenizer, sealed_rows, batch_size=16, max_new_tokens=320)
    sealed_sc4 = eval_sympy_sc(soup_model, tokenizer, sealed_rows, k=4, batch_size=16, save_preds_path=preds_dir / "sealed_sc4.jsonl")
    mgsm_greedy = evaluate_model(soup_model, tokenizer, mgsm_ru_rows, batch_size=16, max_new_tokens=320)
    mgsm_sc4 = eval_sympy_sc(soup_model, tokenizer, mgsm_ru_rows, k=4, batch_size=16, save_preds_path=preds_dir / "mgsm_ru_sc4.jsonl")

    report = {
        "best_alpha_grpo": best_alpha,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "grpo_history": history,
        "soup_grid": soup_results,
        "best_dev_greedy": best_dev_res,
        "dev_sc4": dev_sc4,
        "svamp_test": svamp_res,
        "sealed_greedy": sealed_greedy,
        "sealed_sc4": sealed_sc4,
        "mgsm_ru_greedy": mgsm_greedy,
        "mgsm_ru_sc4": mgsm_sc4,
    }
    Path(args.report_out).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("FINAL_V3_SUMMARY:", json.dumps(
        {
            "alpha_grpo": best_alpha,
            "dev_greedy": best_dev_res["sympy_acc"],
            "dev_en": best_dev_res["by_lang"]["en"]["sympy_acc"],
            "dev_ru": best_dev_res["by_lang"]["ru"]["sympy_acc"],
            "dev_sc4": dev_sc4["sympy_acc"],
            "svamp": svamp_res["sympy_acc"],
            "sealed_greedy": sealed_greedy["sympy_acc"],
            "sealed_sc4": sealed_sc4["sympy_acc"],
            "mgsm_ru_greedy": mgsm_greedy["sympy_acc"],
            "mgsm_ru_sc4": mgsm_sc4["sympy_acc"],
        },
        ensure_ascii=False,
    ), flush=True)


if __name__ == "__main__":
    main()
