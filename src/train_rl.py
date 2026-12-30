"""RLVR post-training: Dr. GRPO / CISPO / GSPO / RLOO + DAPO Dynamic Sampling + AST Process Reward.

Key 2025-2026 fixes implemented:
  - Dr. GRPO (arXiv:2503.20783): center advantage (r - mean(r)) without /std bias,
    normalize loss by constant max_gen_len (no per-response length bias).
  - DAPO Dynamic Sampling (arXiv:2503.14476): filter out 0-variance groups (all right / all wrong).
  - CISPO (arXiv:2506.13585): clip detached importance-sampling weight instead of token update.
  - GSPO (arXiv:2507.18071): sequence-level geometric-mean importance ratio clipping.
  - RLOO: variance-reduced leave-one-out baseline.
  - Strict AST process verifier: defeats no-op, skip, cycle, and lucky-answer reward hacking.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from src.ast_math import evaluate_trace
from src.data import (
    HARD_DIGITS_SPEC,
    HARD_OPS_SPEC,
    STRESS_SIGNS_SPEC,
    DifficultySpec,
    DynamicCurriculum,
    build_eval_suite,
)
from src.eval_ood import evaluate_suite
from src.model import MathTransformer
from src.optim import build_optimizer
from src.tokenizer import MathTokenizer
from src.train_sft import load_checkpoint, save_checkpoint


def compute_advantages(rewards: torch.Tensor, algo: str) -> torch.Tensor:
    """Compute group-relative advantages for rewards [num_groups, G].

    Dr. GRPO / CISPO / GSPO omit std division (prevents blowing up easy/hard prompts).
    RLOO uses leave-one-out mean baseline.
    """
    if algo == "rloo":
        g = rewards.shape[1]
        sum_r = rewards.sum(dim=1, keepdim=True)
        baseline = (sum_r - rewards) / max(1, g - 1)
        return rewards - baseline
    # Unbiased centered advantage (Dr. GRPO fix).
    return rewards - rewards.mean(dim=1, keepdim=True)


def compute_rl_loss(
    policy_lp: torch.Tensor,
    old_lp: torch.Tensor,
    advantages: torch.Tensor,
    mask: torch.Tensor,
    *,
    algo: str = "drgrpo",
    clip_low: float = 0.2,
    clip_high: float = 0.28,
    cispo_high: float = 5.0,
    max_gen_len: int = 128,
    kl_coef: float = 0.01,
    ref_lp: torch.Tensor | None = None,
) -> tuple[torch.Tensor, float]:
    """Compute critic-free RLVR surrogate loss over generated tokens.

    Args:
        policy_lp: [N, T] log pi_theta(a_t | s_t)
        old_lp:    [N, T] detached log pi_old(a_t | s_t)
        advantages:[N]    per-sequence advantage
        mask:      [N, T] bool (True on generated response tokens only)
    """
    m = mask.float()
    adv = advantages if advantages.ndim == 2 else advantages.unsqueeze(1)  # [N, T] or [N, 1]
    # Zero out inactive (post-EOS pad) slots BEFORE arithmetic so -inf * 0 never yields NaN.
    safe_pol = torch.where(mask, policy_lp, torch.zeros_like(policy_lp))
    safe_old = torch.where(mask, old_lp, torch.zeros_like(old_lp))
    log_ratio = (safe_pol - safe_old).clamp(-20.0, 20.0)
    ratio = torch.exp(log_ratio)

    if algo == "drgrpo":
        # Clipped surrogate with decoupled clip (DAPO Clip-Higher).
        clipped = torch.clamp(ratio, 1.0 - clip_low, 1.0 + clip_high)
        pg = -torch.minimum(ratio * adv, clipped * adv)
        loss = (pg * m).sum() / (policy_lp.shape[0] * max_gen_len)
    elif algo == "cispo":
        # Clip detached IS weight directly; every token keeps its gradient alive.
        is_w = torch.clamp(ratio.detach(), 0.0, cispo_high)
        pg = -(is_w * adv * safe_pol)
        loss = (pg * m).sum() / (policy_lp.shape[0] * max_gen_len)
    elif algo == "gspo":
        # Sequence-level geometric-mean importance ratio.
        seq_len = m.sum(dim=1).clamp(min=1.0)
        seq_log_ratio = ((safe_pol - safe_old) * m).sum(dim=1) / seq_len
        seq_ratio = torch.exp(seq_log_ratio.clamp(-20.0, 20.0))
        seq_clipped = torch.clamp(seq_ratio, 1.0 - clip_low, 1.0 + clip_high)
        seq_adv = (adv * m).sum(dim=1) / seq_len if advantages.ndim == 2 else advantages
        pg_seq = -torch.minimum(seq_ratio * seq_adv, seq_clipped * seq_adv)
        loss = pg_seq.mean()
    elif algo == "rloo":
        pg = -(adv * safe_pol)
        loss = (pg * m).sum() / (policy_lp.shape[0] * max_gen_len)
    else:
        raise ValueError(f"Unknown RL algo: {algo!r}")

    kl_val = 0.0
    if ref_lp is not None and kl_coef > 0.0:
        # Unbiased Schulman k3 KL estimator: exp(ref - pi) - (ref - pi) - 1 >= 0.
        safe_ref = torch.where(mask, ref_lp, torch.zeros_like(ref_lp))
        diff = (safe_ref - safe_pol).clamp(-20.0, 20.0)
        kl_tok = torch.exp(diff) - diff - 1.0
        kl_mean = (kl_tok * m).sum() / m.sum().clamp(min=1.0)
        loss = loss + kl_coef * kl_mean
        kl_val = float(kl_mean.item())

    return loss, kl_val


def left_pad_batch(seqs: list[list[int]], pad_id: int, device: torch.device) -> torch.Tensor:
    max_len = max(len(s) for s in seqs)
    out = torch.full((len(seqs), max_len), pad_id, dtype=torch.long, device=device)
    for i, s in enumerate(seqs):
        out[i, max_len - len(s) :] = torch.tensor(s, dtype=torch.long, device=device)
    return out


def token_logprobs_for_gen(
    model: MathTransformer,
    full_ids: torch.Tensor,
    prompt_len: int,
    pad_id: int,
) -> torch.Tensor:
    """Compute log-probabilities of generated slice full_ids[:, prompt_len:]."""
    # Build causal + key-pad mask for left-padded prompt prefix.
    seq_len = full_ids.shape[1]
    inp = full_ids[:, :-1]
    tgt = full_ids[:, prompt_len:]
    has_prompt_pad = bool((inp[:, :prompt_len] == pad_id).any().item())
    attn_mask = None
    if has_prompt_pad:
        # Only mask left-padded prompt slots; generated tokens are handled via gen_mask.
        valid_k = torch.ones_like(inp, dtype=torch.bool)
        valid_k[:, :prompt_len] = inp[:, :prompt_len] != pad_id
        causal = torch.tril(torch.ones((seq_len - 1, seq_len - 1), dtype=torch.bool, device=full_ids.device))
        eye = torch.eye(seq_len - 1, dtype=torch.bool, device=full_ids.device).unsqueeze(0)
        attn_mask = ((causal.unsqueeze(0) & valid_k.unsqueeze(1)) | eye).unsqueeze(1)

    logits, _, _ = model(inp, attn_mask=attn_mask, abacus_offsets=torch.zeros(inp.shape[0], device=inp.device, dtype=torch.long))
    gen_logits = logits[:, prompt_len - 1 :, :].float()
    if 0 <= pad_id < gen_logits.shape[-1]:
        gen_logits = gen_logits.clone()
        gen_logits[..., pad_id] = float("-inf")
    logp = F.log_softmax(gen_logits, dim=-1)
    # Replace post-EOS pad_id with valid dummy id before gather so -inf never enters backward.
    fallback_id = 1 if pad_id == 0 else 0
    safe_tgt = torch.where(tgt == pad_id, torch.full_like(tgt, fallback_id), tgt)
    gathered = logp.gather(-1, safe_tgt.unsqueeze(-1)).squeeze(-1)
    return torch.where(tgt == pad_id, torch.zeros_like(gathered), gathered)


def default_rl_buckets(hard: bool = False) -> list[DifficultySpec]:
    buckets = [
        DifficultySpec("ops2_3_d4_5", min_ops=2, max_ops=3, min_digits=4, max_digits=5, allow_negative=True),
        DifficultySpec("ops4_6_d1_3", min_ops=4, max_ops=6, min_digits=1, max_digits=3, allow_negative=True),
        DifficultySpec("ops7_9_d1_3", min_ops=7, max_ops=9, min_digits=1, max_digits=3, allow_negative=True),
        DifficultySpec("ops4_5_d4_5", min_ops=4, max_ops=5, min_digits=4, max_digits=5, allow_negative=True),
        STRESS_SIGNS_SPEC,
    ]
    if hard:
        buckets.extend([
            HARD_DIGITS_SPEC,
            HARD_OPS_SPEC,
            DifficultySpec(
                "hard_div",
                min_ops=1,
                max_ops=2,
                min_digits=3,
                max_digits=5,
                allow_negative=True,
                ops=("/",),
                max_abs_result=10**10,
            ),
        ])
    return buckets


def build_token_advantages(
    gen_ids: list[int],
    gen_len: int,
    seq_adv: float,
    step_valid_flags: tuple[bool, ...],
    step_id: int,
    end_think_id: int,
) -> torch.Tensor:
    """First-error per-step credit assignment over generated tokens.

    - Valid prefix steps are NOT penalized when a later step fails.
    - The FIRST invalid step receives a strong targeted penalty.
    - Steps after the first error are masked to 0 (corrupted downstream state).
    """
    out = torch.full((gen_len,), seq_adv, dtype=torch.float32)
    if not step_valid_flags or all(step_valid_flags):
        return out

    # Locate [start, end) spans for each <step> token before </think>.
    step_starts: list[int] = []
    end_think_pos = gen_len
    for i, tid in enumerate(gen_ids[:gen_len]):
        if tid == end_think_id:
            end_think_pos = i
            break
        if tid == step_id:
            step_starts.append(i)

    if len(step_starts) != len(step_valid_flags):
        return out

    first_bad = next((idx for idx, ok in enumerate(step_valid_flags) if not ok), -1)
    if first_bad < 0:
        return out

    bad_adv = min(seq_adv, -0.5)
    for idx, start in enumerate(step_starts):
        end = step_starts[idx + 1] if idx + 1 < len(step_starts) else end_think_pos
        if idx < first_bad:
            out[start:end] = max(0.0, seq_adv)
        elif idx == first_bad:
            out[start:end] = bad_adv
        else:
            out[start:end] = 0.0
    # Do not blame final <ans> tokens for an earlier invalid reasoning step.
    if end_think_pos < gen_len:
        out[end_think_pos:gen_len] = 0.0
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Train MathMind with RLVR (Dr. GRPO / CISPO / GSPO / RLOO)")
    p.add_argument("--sft", type=str, required=True, help="Path to SFT checkpoint")
    p.add_argument("--out", type=str, default="runs/rl_best.pt")
    p.add_argument("--replay-file", type=str, default="", help="Optional mined errors JSON for targeted RL")
    p.add_argument("--replay-ratio", type=float, default=0.35, help="Fraction of RL prompts from replay bank")
    p.add_argument("--max-split-drop", type=float, default=0.06, help="Max allowed EM drop vs baseline on any split")
    p.add_argument("--algo", choices=["drgrpo", "cispo", "gspo", "rloo"], default="drgrpo")
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--groups-per-step", type=int, default=8)
    p.add_argument("--group-size", type=int, default=8)
    p.add_argument("--max-gen-len", type=int, default=320)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--kl-coef", type=float, default=0.01)
    p.add_argument("--clip-low", type=float, default=0.2)
    p.add_argument("--clip-high", type=float, default=0.28)
    p.add_argument("--no-dynamic-sampling", action="store_true")
    p.add_argument("--hard-buckets", action="store_true", help="Add hard_digits, hard_ops, and hard_div to RL curriculum")
    p.add_argument("--step-credit", action="store_true", help="Per-step first-error credit assignment via AST verifier")
    p.add_argument("--max-sample-rounds", type=int, default=4)
    p.add_argument("--eval-every", type=int, default=50)
    p.add_argument("--eval-n", type=int, default=100)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    tok = MathTokenizer()
    model, cfg, sft_meta = load_checkpoint(Path(args.sft), device)
    reverse_cot_digits = bool(sft_meta.get("reverse_cot_digits", False))
    scratchpad_mul = bool(sft_meta.get("scratchpad_mul", False))
    scratchpad_div = bool(sft_meta.get("scratchpad_div", False))
    scratchpad_addsub = bool(sft_meta.get("scratchpad_addsub", False))
    # RLVR requires deterministic logprobs between rollout, policy, and ref_model:
    # disable stochastic dropout and random RoPE offsets during RL updates.
    orig_rope_offset = cfg.rope_max_offset
    orig_dropout = cfg.dropout
    cfg.rope_max_offset = 0
    cfg.dropout = 0.0
    for mod in model.modules():
        if hasattr(mod, "dropout") and isinstance(mod.dropout, float):
            mod.dropout = 0.0
        elif isinstance(mod, torch.nn.Dropout):
            mod.p = 0.0
    ref_model = copy.deepcopy(model).eval()
    for param in ref_model.parameters():
        param.requires_grad_(False)

    replay_exprs: list[str] = []
    if args.replay_file:
        raw_replay = json.loads(Path(args.replay_file).read_text(encoding="utf-8"))
        replay_exprs = [str(it["expr"]) for it in raw_replay.get("items", [])]
        print(f"Loaded {len(replay_exprs)} mined error prompts from {args.replay_file}", flush=True)

    opt = build_optimizer(model, kind="adamw", lr=args.lr, weight_decay=0.01)
    rng = random.Random(args.seed)
    curriculum = DynamicCurriculum(default_rl_buckets(hard=args.hard_buckets), rng)
    eval_suite = build_eval_suite(
        n_per_split=args.eval_n,
        seed=1234,
        scratchpad_mul=scratchpad_mul,
        scratchpad_div=scratchpad_div,
        scratchpad_addsub=scratchpad_addsub,
    )
    out_path = Path(args.out)

    print(
        f"RLVR start: algo={args.algo} sft={args.sft} rev_digits={reverse_cot_digits} "
        f"scratchpad_mul={scratchpad_mul} scratchpad_div={scratchpad_div} "
        f"scratchpad_addsub={scratchpad_addsub} "
        f"G={args.group_size} groups={args.groups_per_step} "
        f"dyn_sample={not args.no_dynamic_sampling} hard_buckets={args.hard_buckets} "
        f"replay={len(replay_exprs)}",
        flush=True,
    )

    # Evaluate baseline before RL for anti-regression gating.
    base_metrics = evaluate_suite(
        model,
        tok,
        eval_suite,
        device=device,
        reverse_cot_digits=reverse_cot_digits,
        scratchpad_mul=scratchpad_mul,
        scratchpad_div=scratchpad_div,
        scratchpad_addsub=scratchpad_addsub,
        max_new_tokens=args.max_gen_len,
        batch_size=64,
    )
    base_em = {k: v["exact_match"] for k, v in base_metrics.items()}
    ood_keys = tuple(k for k in ("ood_digits", "ood_ops", "ood_both", "ood_long") if k in base_metrics)
    best_score = 0.2 * base_em["id"] + 0.8 * (sum(base_em[k] for k in ood_keys) / max(1, len(ood_keys)))
    base_summary = " | ".join(
        f"{k}: ans={v['answer_acc']*100:.1f}% em={v['exact_match']*100:.1f}%"
        for k, v in base_metrics.items()
    )
    print(f"  BASE {base_summary} (score={best_score:.4f})", flush=True)
    t0 = time.perf_counter()

    for step in range(1, args.steps + 1):
        active_full: list[torch.Tensor] = []
        active_mask: list[torch.Tensor] = []
        active_old_lp: list[torch.Tensor] = []
        active_adv: list[torch.Tensor] = []
        prompt_lens: list[int] = []

        total_groups_tried = 0
        sum_reward = 0.0
        sum_em = 0.0
        sum_ans = 0.0
        sum_step_ok = 0.0
        n_rollouts = 0

        # Collect active groups (DAPO Dynamic Sampling skips all-right / all-wrong groups).
        model.eval()
        for _ in range(args.max_sample_rounds):
            need = args.groups_per_step - len(active_full)
            if need <= 0:
                break
            batch_prompts: list[str] = []
            batch_exprs: list[str] = []
            batch_buckets: list[int] = []
            for _ in range(need):
                if replay_exprs and args.replay_ratio > 0.0 and rng.random() < args.replay_ratio:
                    b_idx = -1
                    expr = rng.choice(replay_exprs)
                else:
                    b_idx, expr, _, _ = curriculum.sample_problem()
                batch_buckets.append(b_idx)
                batch_exprs.append(expr)
                batch_prompts.append(tok.format_prompt(expr))

            # Repeat each prompt group_size times.
            rep_seqs = [tok.encode(pr) for pr in batch_prompts for _ in range(args.group_size)]
            prompt_t = left_pad_batch(rep_seqs, tok.pad_id, device)
            p_len = prompt_t.shape[1]

            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                full_ids, gen_mask, old_lp = model.generate(
                    prompt_t,
                    max_new_tokens=args.max_gen_len,
                    temperature=args.temperature,
                    return_logprobs=True,
                )
            assert old_lp is not None

            for g_idx, (expr, b_idx) in enumerate(zip(batch_exprs, batch_buckets)):
                total_groups_tried += 1
                s = g_idx * args.group_size
                e = s + args.group_size
                g_rewards: list[float] = []
                g_verdicts = []
                g_gen_ids: list[list[int]] = []
                g_em = 0
                for j in range(s, e):
                    gen_ids = full_ids[j, p_len:].tolist()
                    valid_ids = [tid for tid, m in zip(gen_ids, gen_mask[j].tolist()) if m]
                    text = tok.decode(valid_ids)
                    steps, ans, fmt_ok = tok.parse_completion(text, reverse_cot_digits=reverse_cot_digits)
                    verdict = evaluate_trace(
                        expr,
                        steps,
                        ans,
                        fmt_ok,
                        scratchpad_mul=scratchpad_mul,
                        scratchpad_div=scratchpad_div,
                        scratchpad_addsub=scratchpad_addsub,
                    )
                    g_rewards.append(verdict.reward)
                    g_verdicts.append(verdict)
                    g_gen_ids.append(gen_ids)
                    sum_reward += verdict.reward
                    sum_em += float(verdict.exact_match)
                    sum_ans += float(verdict.answer_correct)
                    sum_step_ok += float(verdict.all_steps_valid)
                    g_em += int(verdict.exact_match)
                    n_rollouts += 1

                if b_idx >= 0:
                    curriculum.update(b_idx, g_em / args.group_size)
                r_t = torch.tensor(g_rewards, dtype=torch.float32, device=device)
                is_mixed = float((r_t.max() - r_t.min()).item()) > 1e-4
                if is_mixed or args.no_dynamic_sampling:
                    adv = compute_advantages(r_t.unsqueeze(0), args.algo).squeeze(0)
                    if args.step_credit:
                        t_len = gen_mask.shape[1]
                        tok_adv_rows = [
                            build_token_advantages(
                                g_gen_ids[k],
                                t_len,
                                float(adv[k].item()),
                                tuple(sv.valid for sv in g_verdicts[k].step_verdicts),
                                tok.step_id,
                                tok.end_think_id,
                            )
                            for k in range(args.group_size)
                        ]
                        adv = torch.stack(tok_adv_rows, dim=0).to(device)
                    active_full.append(full_ids[s:e])
                    active_mask.append(gen_mask[s:e])
                    active_old_lp.append(old_lp[s:e].detach())
                    active_adv.append(adv)
                    prompt_lens.append(p_len)

        if not active_full:
            print(f"[rl {step:4d}/{args.steps}] skipped (0 mixed groups in {total_groups_tried} tried)", flush=True)
            continue

        model.train()
        opt.zero_grad(set_to_none=True)
        total_loss = 0.0
        total_kl = 0.0
        n_active = len(active_full)

        # Accumulate per-group to support variable prompt_len across refill rounds cleanly.
        for g_full, g_mask, g_old, g_adv, p_len in zip(active_full, active_mask, active_old_lp, active_adv, prompt_lens):
            if g_mask.shape[1] == 0:
                continue
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                pol_lp = token_logprobs_for_gen(model, g_full, p_len, tok.pad_id)
                with torch.no_grad():
                    ref_lp = token_logprobs_for_gen(ref_model, g_full, p_len, tok.pad_id) if args.kl_coef > 0 else None
                loss, kl_val = compute_rl_loss(
                    pol_lp,
                    g_old,
                    g_adv,
                    g_mask,
                    algo=args.algo,
                    clip_low=args.clip_low,
                    clip_high=args.clip_high,
                    max_gen_len=args.max_gen_len,
                    kl_coef=args.kl_coef,
                    ref_lp=ref_lp,
                )
                (loss / n_active).backward()
            total_loss += float(loss.item()) / n_active
            total_kl += kl_val / n_active

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % 10 == 0 or step == 1:
            dt = time.perf_counter() - t0
            print(
                f"[rl {step:4d}/{args.steps}] loss={total_loss:+.4f} kl={total_kl:.4f} "
                f"rew={sum_reward/max(1,n_rollouts):.3f} em={sum_em/max(1,n_rollouts)*100:.1f}% "
                f"ans={sum_ans/max(1,n_rollouts)*100:.1f}% active={n_active}/{total_groups_tried} "
                f"t={dt:.1f}s",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.steps:
            metrics = evaluate_suite(
                model,
                tok,
                eval_suite,
                device=device,
                reverse_cot_digits=reverse_cot_digits,
                scratchpad_mul=scratchpad_mul,
                scratchpad_div=scratchpad_div,
                scratchpad_addsub=scratchpad_addsub,
                max_new_tokens=args.max_gen_len,
                batch_size=64,
            )
            id_em = metrics["id"]["exact_match"]
            ood_mean = sum(metrics[k]["exact_match"] for k in ood_keys) / max(1, len(ood_keys))
            score = 0.2 * id_em + 0.8 * ood_mean
            summary = " | ".join(
                f"{k}: ans={v['answer_acc']*100:.1f}% em={v['exact_match']*100:.1f}%"
                for k, v in metrics.items()
            )
            print(f"  EVAL {summary} (score={score:.4f})", flush=True)
            meta = {
                "stage": "rl",
                "algo": args.algo,
                "step": step,
                "reverse_cot_digits": reverse_cot_digits,
                "scratchpad_mul": scratchpad_mul,
                "scratchpad_div": scratchpad_div,
                "scratchpad_addsub": scratchpad_addsub,
                "metrics": metrics,
                "score": score,
                "sft_source": args.sft,
                "replay_file": args.replay_file,
                "orig_rope_offset": orig_rope_offset,
                "orig_dropout": orig_dropout,
            }
            save_checkpoint(out_path.with_name(out_path.stem + "_last.pt"), model, cfg, meta)
            regressed = [
                f"{k}({metrics[k]['exact_match']*100:.1f}%<{base_em[k]*100:.1f}%)"
                for k in base_em
                if metrics[k]["exact_match"] < base_em[k] - args.max_split_drop
            ]
            if regressed:
                print(f"  [anti-regression] skipped best save: {', '.join(regressed)}", flush=True)
            elif score > best_score:
                best_score = score
                save_checkpoint(out_path, model, cfg, meta)
                out_path.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
                print(f"  -> saved best RL checkpoint to {out_path} (score={score:.4f})", flush=True)


if __name__ == "__main__":
    main()
