"""Train MathMind-8M-v1.5 Stage B + Dr. GRPO with dense node-level SSA step-credit on Modal H100.

Key design:
  - Starts from `/vol/mathmind_8m_v15_stage_b.pt` (8.09M, vocab=73, 10L x 2 loops, NoPE, Abacus)
  - Dr. GRPO (unbiased centered advantage) + DAPO Clip-Higher (`0.2 / 0.28`) + DAPO Dynamic Sampling
  - Dense node-level SSA step-credit (`verify_v15_ssa_trace`):
      * Rewards every valid `<step>` (`t_k = ...`, scratchpad mul/div/zqd/gcd)
      * Strictly penalizes non-canonical outputs (`-00000`, `5/1`, `40/5`, leading zeros)
      * Assigns surgical negative token advantages to invalid `<step>` spans
  - Targeted hard RL curriculum (disjoint seed `77777`):
      * `digits_6_8` (20%), `rational_fractions` (20%), `leading_zero_ghosting` (15%),
        `ops_10_16` (15%), `bare_exact_div_and_hundreds` (15%), `ast_general_and_signs` (15%)
  - Multi-suite checkpoint selection: `edge350` + `v1_5split` + `stage_b100` + `iq_hard_dev`
"""

from __future__ import annotations

from fractions import Fraction
import json
import math
from pathlib import Path
import random
import time
from typing import Any

import modal


app = modal.App("mathmind-v15-stage-b-grpo")
vol = modal.Volume.from_name("mathmind-translator-vol", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch>=2.5.0")
    .env({"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    .add_local_python_source("src")
)


def _sample_rl_prompt(rng: random.Random) -> tuple[str, Fraction]:
    """Sample a targeted hard prompt + exact Fraction gold answer (disjoint from eval seeds)."""
    from src.data import DifficultySpec, STRESS_SIGNS_SPEC, generate_problem
    from src.v15_ssa import (
        _gen_rational_fraction_expr,
        _gen_round_hundreds_percent_expr,
        expr_to_rational_ssa_trace,
        sample_v15_train_trace,
    )

    u = rng.random()
    if u < 0.20:
        # digits_6_8 (target: beat v1's 60% -> 70%+)
        spec = DifficultySpec(
            name="rl_digits_6_8",
            min_ops=1,
            max_ops=3,
            min_digits=6,
            max_digits=8,
            allow_negative=True,
            neg_prob=0.30,
            max_abs_result=10**12,
        )
        expr, _, ans = generate_problem(rng, spec)
        return expr, Fraction(ans, 1)

    if u < 0.40:
        # rational_fractions (target: 86% -> 95%+)
        for _ in range(15):
            try:
                tr = expr_to_rational_ssa_trace(_gen_rational_fraction_expr(rng))
                return tr.expr, Fraction(tr.answer)
            except Exception:
                continue

    if u < 0.55:
        # leading_zero_ghosting (target: 90% -> 99%+, including a - a = 0 and close 3-6 digit diffs)
        if rng.random() < 0.30:
            a = rng.randint(100, 999999)
            return f"{a} - {a}", Fraction(0, 1)
        tr = sample_v15_train_trace(rng, "leading_zero_ghosting")
        return tr.expr, Fraction(tr.answer)

    if u < 0.70:
        # ops_10_16 (target: ops_10_14 68% -> 78%+, ops_15_20 16% -> 25%+)
        spec = DifficultySpec(
            name="rl_ops_10_16",
            min_ops=9,
            max_ops=15,
            min_digits=1,
            max_digits=4,
            allow_negative=True,
            neg_prob=0.35,
        )
        expr, _, ans = generate_problem(rng, spec)
        return expr, Fraction(ans, 1)

    if u < 0.85:
        # Bare exact divisions (fixes 20/4 -> 5/1 habit!) + 3-4 digit divisors + round hundreds/percent
        if rng.random() < 0.55:
            if rng.random() < 0.5:
                d = rng.randint(2, 99)
                q = rng.randint(2, 500)
            else:
                # 3-4 digit divisor with zero-quotient digits (e.g. 2469234 / 1234 = 2001)
                d = rng.randint(100, 2500)
                q = rng.choice((101, 201, 1001, 2001, 3001, 1005, 2004))
            return f"{d * q} / {d}", Fraction(q, 1)
        tr = expr_to_rational_ssa_trace(_gen_round_hundreds_percent_expr(rng))
        return tr.expr, Fraction(tr.answer)

    # Anchor general AST + all-negative signs
    if rng.random() < 0.4:
        expr, _, ans = generate_problem(rng, STRESS_SIGNS_SPEC)
        return expr, Fraction(ans, 1)
    spec = DifficultySpec(
        name="rl_general",
        min_ops=1,
        max_ops=6,
        min_digits=1,
        max_digits=4,
        allow_negative=True,
        neg_prob=0.35,
    )
    expr, _, ans = generate_problem(rng, spec)
    return expr, Fraction(ans, 1)


def _build_step_token_advantages(
    gen_ids: list[int],
    step_id: int,
    end_think_id: int,
    step_results: list[bool],
    seq_adv: float,
    ans_ok: bool,
) -> list[float]:
    """Assign surgical token-level advantages per `<step>` span (dense node-level credit)."""
    n = len(gen_ids)
    advs = [seq_adv] * n
    if not step_results:
        return advs

    # Locate each `<step>` span inside `<think>...</think>`
    end_think_pos = gen_ids.index(end_think_id) if end_think_id in gen_ids else n
    step_starts = [i for i, tid in enumerate(gen_ids[:end_think_pos]) if tid == step_id]
    spans: list[tuple[int, int]] = []
    for idx, s in enumerate(step_starts):
        e = step_starts[idx + 1] if idx + 1 < len(step_starts) else end_think_pos
        spans.append((s, e))

    good_adv = max(0.0, seq_adv)
    bad_adv = min(0.0, seq_adv)
    seen_bad = False
    for (s, e), is_ok in zip(spans, step_results):
        if is_ok and not seen_bad:
            # Never punish valid steps before the first error
            val = good_adv
        elif not is_ok:
            seen_bad = True
            # Never reward an invalid step; apply only natural centered negative advantage
            val = bad_adv
        else:
            val = bad_adv if not ans_ok else 0.0
        for pos in range(s, e):
            advs[pos] = val
    return advs


@app.function(
    image=image,
    gpu="H100",
    timeout=3600,
    volumes={"/vol": vol},
)
def train_v15_grpo_remote(
    init_from: str = "/vol/mathmind_8m_v15_stage_b.pt",
    save_name: str = "mathmind_8m_v15_stage_b_grpo.pt",
    steps: int = 300,
    groups_per_step: int = 16,
    group_size: int = 8,
    lr: float = 5e-5,
    kl_coef: float = 0.005,
    clip_low: float = 0.2,
    clip_high: float = 0.28,
    temperature: float = 0.7,
    max_new_tokens: int = 640,
    eval_every: int = 50,
    seed: int = 77777,
) -> dict[str, Any]:
    import copy
    import torch
    from src.data import DifficultySpec, build_eval_suite, generate_problem
    from src.modal_v15_train import _eval_suite
    from src.model import MathTransformer, ModelConfig
    from src.train_rl import compute_advantages, compute_rl_loss
    from src.v15_ssa import (
        MathTokenizerV15,
        SSATrace,
        build_v15_edge_suite,
        build_v15_stage_b_suite,
        build_v15_standard_suite,
        verify_v15_ssa_trace,
    )

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    rng = random.Random(seed)
    device = torch.device("cuda")
    vol.reload()

    tok = MathTokenizerV15()
    ckpt = torch.load(Path(init_from), map_location=device, weights_only=True)
    cfg = ModelConfig(**ckpt["model_config"])
    model = MathTransformer(cfg).to(device)
    model.load_state_dict(ckpt["model_state"])
    # Disable random Abacus offset during RL so pol_lp, old_lp, and ref_lp share identical positions!
    model.cfg.abacus_max_offset = 0

    ref_model = copy.deepcopy(model).eval()
    ref_model.cfg.abacus_max_offset = 0
    for p in ref_model.parameters():
        p.requires_grad_(False)

    n_params = model.num_parameters()
    print(
        f"[V15-GRPO] Loaded {init_from} | params={n_params:,} | steps={steps} | "
        f"groups={groups_per_step}x{group_size} | lr={lr} | kl={kl_coef}",
        flush=True,
    )

    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.01, fused=True)

    # Held-out evaluation suites (disjoint from RL seed 77777 and IQ test seed 2026!)
    edge_suite = build_v15_edge_suite(n_per_bucket=50, seed=9999)
    edge_suite["standard"] = build_v15_standard_suite(n=100, seed=9999)
    v1_suite: dict[str, list[Any]] = {}
    for sname, items in build_eval_suite(n_per_split=40, seed=1234).items():
        v1_suite[f"v1_{sname}"] = [SSATrace(expr=e, steps=[], answer=a, num_regs=0) for e, _, a in items]
    sb_suite = build_v15_stage_b_suite(n_per_bucket=50, seed=9001)

    # Hard dev suite (digits_6_8 + ops_10_14 + bare_exact_div, seed=8888)
    dev_rng = random.Random(8888)
    hard_dev_suite: dict[str, list[Any]] = {"dev_digits_6_8": [], "dev_ops_10_14": [], "dev_bare_div": []}
    for _ in range(40):
        e, _, a = generate_problem(
            dev_rng,
            DifficultySpec("d68", 1, 3, 6, 8, allow_negative=True, neg_prob=0.3, max_abs_result=10**12),
        )
        hard_dev_suite["dev_digits_6_8"].append(SSATrace(expr=e, steps=[], answer=a, num_regs=0))
        e2, _, a2 = generate_problem(
            dev_rng,
            DifficultySpec("o1014", 10, 14, 1, 4, allow_negative=True, neg_prob=0.35),
        )
        hard_dev_suite["dev_ops_10_14"].append(SSATrace(expr=e2, steps=[], answer=a2, num_regs=0))
        d = dev_rng.randint(2, 99)
        q = dev_rng.randint(2, 300)
        hard_dev_suite["dev_bare_div"].append(SSATrace(expr=f"{d * q} / {d}", steps=[], answer=q, num_regs=0))

    def _run_all_evals(step_num: int) -> tuple[float, dict[str, Any]]:
        e_res = _eval_suite(model, tok, edge_suite, device, max_new_tokens=512, batch_size=50)
        v_res = _eval_suite(model, tok, v1_suite, device, max_new_tokens=640, batch_size=40)
        s_res = _eval_suite(model, tok, sb_suite, device, max_new_tokens=640, batch_size=50)
        h_res = _eval_suite(model, tok, hard_dev_suite, device, max_new_tokens=768, batch_size=40)
        score = (
            0.25 * e_res["overall"]["acc"]
            + 0.25 * v_res["overall"]["acc"]
            + 0.25 * s_res["overall"]["acc"]
            + 0.25 * h_res["overall"]["acc"]
        )
        print(
            f"[EVAL step {step_num:3d}] score={score*100:.2f}% | "
            f"edge350={e_res['overall']['acc']*100:.1f}% (lzg={e_res['leading_zero_ghosting']['acc']*100:.0f}%) | "
            f"v1={v_res['overall']['acc']*100:.1f}% | "
            f"sb100={s_res['overall']['acc']*100:.1f}% (frac={s_res['rational_fractions']['acc']*100:.0f}%) | "
            f"hard_dev={h_res['overall']['acc']*100:.1f}% "
            f"(d68={h_res['dev_digits_6_8']['acc']*100:.0f}%, o1014={h_res['dev_ops_10_14']['acc']*100:.0f}%, "
            f"bdiv={h_res['dev_bare_div']['acc']*100:.0f}%)",
            flush=True,
        )
        return score, {
            "step": step_num,
            "score": round(score, 4),
            "edge350": e_res,
            "v1_5split": v_res,
            "stage_b100": s_res,
            "hard_dev": h_res,
        }

    save_path = Path("/vol") / save_name
    t0 = time.perf_counter()
    best_score, best_eval = _run_all_evals(0)
    history: list[dict[str, Any]] = [best_eval]

    # Save initial baseline so save_path always exists
    torch.save(
        {
            "model_state": model.state_dict(),
            "model_config": cfg.to_dict(),
            "meta": {"stage": "v1.5_stage_b_grpo", "step": 0, "params": n_params, "best_eval": best_eval},
        },
        save_path,
    )
    vol.commit()

    for step in range(1, steps + 1):
        # 20-step warmup + cosine decay to prevent early KL spikes
        warmup = min(20, max(1, steps // 10))
        if step <= warmup:
            cur_lr = lr * (step / warmup)
        else:
            prog = (step - warmup) / max(1, steps - warmup)
            cur_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        prompts_and_golds = [_sample_rl_prompt(rng) for _ in range(groups_per_step)]
        p_id_lists = [tok.encode(tok.format_prompt(expr)) for expr, _ in prompts_and_golds]
        rep_p_ids = [p for p in p_id_lists for _ in range(group_size)]
        max_p = max(len(p) for p in rep_p_ids)
        inp = torch.full((len(rep_p_ids), max_p), tok.pad_id, dtype=torch.long, device=device)
        for j, p in enumerate(rep_p_ids):
            inp[j, max_p - len(p) :] = torch.tensor(p, dtype=torch.long, device=device)

        model.eval()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            gen, _, _ = model.generate(
                inp,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                eos_id=tok.eos_id,
                pad_id=tok.pad_id,
            )

        # Score all rollouts with dense node-level SSA verifier
        rewards_flat: list[float] = []
        ans_ok_flat: list[bool] = []
        step_res_flat: list[list[bool]] = []
        gen_trimmed: list[list[int]] = []

        for idx in range(len(rep_p_ids)):
            g_idx = idx // group_size
            gold_q = prompts_and_golds[g_idx][1]
            new_ids = gen[idx, max_p:].tolist()
            if tok.eos_id in new_ids:
                eos_pos = new_ids.index(tok.eos_id)
                seq_ids = new_ids[: eos_pos + 1]
                dec_ids = new_ids[:eos_pos]
            else:
                seq_ids = new_ids
                dec_ids = new_ids
            gen_trimmed.append(seq_ids)
            decoded = tok.decode(dec_ids, skip_special=False)
            ver = verify_v15_ssa_trace(decoded, gold_q, reverse_cot_digits=True)
            rewards_flat.append(ver["reward"])
            ans_ok_flat.append(ver["ans_ok"])
            step_res_flat.append(ver["step_results"])

        rew_t = torch.tensor(rewards_flat, dtype=torch.float32).view(groups_per_step, group_size)
        adv_t = compute_advantages(rew_t, algo="drgrpo")  # [G_num, G]

        # DAPO Dynamic Sampling: keep only groups with non-zero reward variance
        active_seqs: list[list[int]] = []
        active_p_lens: list[int] = []
        active_tok_advs: list[list[float]] = []
        active_groups = 0

        for g_idx in range(groups_per_step):
            if float(rew_t[g_idx].std().item()) < 1e-4:
                continue
            active_groups += 1
            p_ids = p_id_lists[g_idx]
            for k in range(group_size):
                flat_i = g_idx * group_size + k
                seq_adv = float(adv_t[g_idx, k].item())
                g_ids = gen_trimmed[flat_i]
                if not g_ids:
                    continue
                tok_adv = _build_step_token_advantages(
                    g_ids,
                    tok.step_id,
                    tok.end_think_id,
                    step_res_flat[flat_i],
                    seq_adv,
                    ans_ok_flat[flat_i],
                )
                active_seqs.append(p_ids + g_ids)
                active_p_lens.append(len(p_ids))
                active_tok_advs.append(tok_adv)

        if not active_seqs:
            continue

        # Pad active batch and compute old/ref logprobs
        max_len = min(cfg.max_seq_len, max(len(s) for s in active_seqs))
        n_act = len(active_seqs)
        full_ids = torch.full((n_act, max_len), tok.pad_id, dtype=torch.long, device=device)
        gen_mask = torch.zeros((n_act, max_len - 1), dtype=torch.bool, device=device)
        adv_mat = torch.zeros((n_act, max_len - 1), dtype=torch.float32, device=device)

        for i, (s, plen, tadv) in enumerate(zip(active_seqs, active_p_lens, active_tok_advs)):
            s_trunc = s[:max_len]
            full_ids[i, : len(s_trunc)] = torch.tensor(s_trunc, dtype=torch.long, device=device)
            start = max(0, plen - 1)
            end = len(s_trunc) - 1
            if end > start:
                gen_mask[i, start:end] = True
                span = end - start
                adv_mat[i, start:end] = torch.tensor(tadv[:span], dtype=torch.float32, device=device)

        def _seq_lp(m: Any, ids: torch.Tensor) -> torch.Tensor:
            logits, _, _ = m(ids[:, :-1])
            lp = torch.log_softmax(logits.float(), dim=-1)
            return lp.gather(-1, ids[:, 1:].unsqueeze(-1)).squeeze(-1)

        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            old_lp = _seq_lp(model, full_ids)
            ref_lp = _seq_lp(ref_model, full_ids)

        model.train()
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            pol_lp = _seq_lp(model, full_ids)
            loss, kl_val = compute_rl_loss(
                pol_lp,
                old_lp,
                adv_mat,
                gen_mask,
                algo="drgrpo",
                clip_low=clip_low,
                clip_high=clip_high,
                max_gen_len=max_new_tokens,
                ref_lp=ref_lp,
                kl_coef=kl_coef,
            )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % 20 == 0 or step == 1:
            mean_rew = float(rew_t.mean().item())
            mean_acc = sum(1 for x in ans_ok_flat if x) / max(1, len(ans_ok_flat))
            elapsed_m = (time.perf_counter() - t0) / 60.0
            print(
                f"  step {step:3d}/{steps} | rew={mean_rew:.3f} | acc={mean_acc*100:.1f}% | "
                f"active={active_groups}/{groups_per_step} | kl={kl_val:.4f} | "
                f"lr={cur_lr:.2e} | {elapsed_m:.1f}m",
                flush=True,
            )

        if step % eval_every == 0 or step == steps:
            sc, ev = _run_all_evals(step)
            history.append(ev)
            if sc >= best_score:
                best_score = sc
                best_eval = ev
                torch.save(
                    {
                        "model_state": model.state_dict(),
                        "model_config": cfg.to_dict(),
                        "meta": {
                            "stage": "v1.5_stage_b_grpo",
                            "step": step,
                            "params": n_params,
                            "best_eval": best_eval,
                        },
                    },
                    save_path,
                )
                vol.commit()
                print(f"  -> Saved NEW BEST GRPO checkpoint to {save_path} ({sc*100:.2f}%)", flush=True)

    return {
        "init_from": init_from,
        "save_path": str(save_path),
        "params": n_params,
        "steps": steps,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "best_eval": best_eval,
        "history_scores": [{"step": h["step"], "score": h["score"]} for h in history],
    }


@app.local_entrypoint()
def main(
    init_from: str = "/vol/mathmind_8m_v15_stage_b.pt",
    save_name: str = "mathmind_8m_v15_stage_b_grpo.pt",
    steps: int = 300,
    groups_per_step: int = 16,
    group_size: int = 8,
    lr: float = 5e-5,
    kl_coef: float = 0.005,
    eval_every: int = 50,
    out_json: str = "runs/v15_stage_b_grpo_eval.json",
) -> None:
    res = train_v15_grpo_remote.remote(
        init_from=init_from,
        save_name=save_name,
        steps=steps,
        groups_per_step=groups_per_step,
        group_size=group_size,
        lr=lr,
        kl_coef=kl_coef,
        eval_every=eval_every,
    )
    out_p = Path(out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(f"Saved Stage B GRPO report -> {out_p}")
