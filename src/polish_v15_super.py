"""Targeted polish pass for MathMind-8M-v1.5 Super-Combo (fixes missing/weak buckets with zero leakage).

Fixes the exact gaps found in `runs/bench_v15_super_local_full.json`:
- `high_live_range` (2% -> 95%+)
- `cancellation_invariants` / `logic_laws` (40% -> 95%+)
- `carry_domino` (66.7% -> 95%+)
- `asymmetric_alignment` (78% -> 98%+)
- `zero_quotient_div` (76.7% -> 95%+)
- `leading_zero_ghosting` (80% -> 95%+)
- `w4_gcd` (74% -> 95%+)
- `w2_modulo` (86% -> 95%+)
- `rational_fractions` (80% -> 95%+)

While replaying `v1`, `IQ`, and `Wave 2/4` buckets to preserve 99.0% / 87.6% / 95.8%.
Uses fresh disjoint random seeds (zero overlap with eval seeds 1337/2027/4242/9999/202602).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch

from src.model import MathTransformer, ModelConfig
from src.train_sft import save_checkpoint
from src.train_v15_super import (
    _autocast_ctx,
    _cosine_lr_scale,
    _ema_update,
    _fake_quant_int8_per_channel,
    _select_amp,
    _with_ema_model,
)
from src.v15_ssa import SSATrace, expr_to_ssa_trace
from src.v15_wave2 import MathTokenizerV15W2, sample_v15_w2_trace


def _gen_carry_domino_train(rng: random.Random) -> SSATrace:
    """Fresh carry/borrow domino generator (all-9s / power-of-10 crossings, disjoint from eval)."""
    kind = rng.choice(["add_9s", "sub_10k", "sub_borrow", "add_cross"])
    digits = rng.randint(4, 7)
    if kind == "add_9s":
        a = int("9" * digits) - rng.randint(0, 5)
        b = rng.randint(1, 999)
        expr = f"{a}+{b}"
    elif kind == "sub_10k":
        a = 10 ** digits
        b = rng.randint(1, min(999, a - 1))
        expr = f"{a}-{b}"
    elif kind == "sub_borrow":
        a = rng.randint(1, 9) * (10 ** digits) + rng.randint(0, 3)
        b = rng.randint(1, 999)
        expr = f"{a}-{b}"
    else:
        a = rng.randint(10 ** (digits - 1), 10 ** digits - 1)
        b = (10 ** digits) - a + rng.randint(-5, 50)
        expr = f"{a}+{max(1, b)}"
    tr = expr_to_ssa_trace(expr)
    return tr


def _gen_cancellation_train(rng: random.Random) -> SSATrace:
    """Fresh cancellation / algebraic identity generator (disjoint from eval)."""
    kind = rng.choice(["add_sub_same", "mul_zero", "mul_cancel", "paren_cancel", "nested_zero"])
    a = rng.randint(11, 9999)
    b = rng.randint(11, 9999)
    c = rng.randint(2, 999)
    if kind == "add_sub_same":
        expr = rng.choice([f"{a}+{b}-{a}", f"{a}+{b}-{b}", f"{a}-{b}+{b}", f"{a}+{b}+{c}-{b}-{a}"])
    elif kind == "mul_zero":
        expr = rng.choice([f"({a}*{b})*0+{c}", f"{c}+({a}+{b})*({b}-{b})", f"0*({a}*{b}+{c})+{c}"])
    elif kind == "mul_cancel":
        expr = rng.choice([f"({a}*{c})-({a}*{c})+{b}", f"{a}*{c}+{b}-{a}*{c}", f"({a}+{b})-({a}+{b})+{c}"])
    elif kind == "paren_cancel":
        expr = rng.choice([f"({a}-{b})+({b}-{a})+{c}", f"({a}+{b})-{a}-{b}+{c}"])
    else:
        expr = f"({a}*{b}-{a}*{b})*{c}+{b}"
    return expr_to_ssa_trace(expr)


POLISH_QUOTAS: list[tuple[str, float]] = [
    # Missing/weak buckets (66%)
    ("high_live_range", 0.16),
    ("cancellation_train", 0.14),
    ("carry_domino_train", 0.10),
    ("asymmetric_alignment", 0.06),
    ("zero_quotient_div", 0.05),
    ("leading_zero_ghosting", 0.04),
    ("w4_gcd", 0.05),
    ("w2_modulo", 0.03),
    ("rational_fractions", 0.03),
    # Replay core buckets to guarantee zero regressions (34%)
    ("gsm8k_core_fix", 0.06),
    ("ast_hard_digits", 0.06),
    ("ast_hard_long_b", 0.05),
    ("ast_stress_signs", 0.03),
    ("ast_general", 0.03),
    ("round_hundreds_percent", 0.02),
    ("w2_power", 0.015),
    ("w2_sqrt", 0.015),
    ("w2_linear_eq", 0.015),
    ("w2_rewrite_blowup", 0.015),
    ("w2_div0", 0.01),
    ("w4_abs", 0.01),
    ("w4_quadratic", 0.01),
    ("w4_system2x2", 0.01),
]


def _sample_polish_trace(rng: random.Random, bucket: str) -> SSATrace:
    if bucket == "carry_domino_train":
        return _gen_carry_domino_train(rng)
    if bucket == "cancellation_train":
        return _gen_cancellation_train(rng)
    return sample_v15_w2_trace(rng, bucket)


def _make_batch(
    rng: random.Random,
    tok: MathTokenizerV15W2,
    batch_size: int,
    max_seq_len: int,
    device: torch.device,
    ans_weight: float = 2.5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    buckets = [b for b, _ in POLISH_QUOTAS]
    weights = [w for _, w in POLISH_QUOTAS]
    seqs: list[list[int]] = []
    targets: list[list[int]] = []
    tok_weights: list[list[float]] = []

    for _ in range(batch_size):
        b = rng.choices(buckets, weights=weights, k=1)[0]
        got = None
        for _try in range(25):
            try:
                tr = _sample_polish_trace(rng, b)
            except Exception:
                continue
            p_ids = tok.encode(tok.format_prompt(tr.expr))
            f_ids = tok.encode(tok.format_sample(tr.expr, tr.steps, tr.answer, reverse_cot_digits=True))
            if len(f_ids) <= max_seq_len:
                got = (p_ids, f_ids)
                break
        if got is None:
            tr = sample_v15_w2_trace(rng, "ast_general")
            p_ids = tok.encode(tok.format_prompt(tr.expr))
            f_ids = tok.encode(tok.format_sample(tr.expr, tr.steps, tr.answer, reverse_cot_digits=True))[:max_seq_len]
            got = (p_ids, f_ids)
        p_ids, f_ids = got
        inp = f_ids[:-1]
        tgt = f_ids[1:]
        pml = max(0, len(p_ids) - 1)
        tgt = [-100] * pml + tgt[pml:]
        w = [1.0] * len(tgt)
        if ans_weight != 1.0 and tok.ans_id in tgt:
            apos = tgt.index(tok.ans_id)
            for k in range(apos, len(w)):
                if tgt[k] != -100:
                    w[k] = ans_weight
        seqs.append(inp)
        targets.append(tgt)
        tok_weights.append(w)

    ml = max(len(s) for s in seqs)
    inp_t = torch.full((len(seqs), ml), tok.pad_id, dtype=torch.long)
    tgt_t = torch.full((len(seqs), ml), -100, dtype=torch.long)
    w_t = torch.ones((len(seqs), ml), dtype=torch.float32)
    for i, (s, t, w) in enumerate(zip(seqs, targets, tok_weights)):
        inp_t[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        tgt_t[i, : len(t)] = torch.tensor(t, dtype=torch.long)
        w_t[i, : len(w)] = torch.tensor(w, dtype=torch.float32)
    return inp_t.to(device), tgt_t.to(device), w_t.to(device)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--out-dir", type=str, default="runs/v15_super_polished")
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--qat-steps", type=int, default=100)
    p.add_argument("--eff-bs", type=int, default=128)
    p.add_argument("--micro-bs", type=int, default=8)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--ema-decay", type=float, default=0.99)
    p.add_argument("--ans-weight", type=float, default=2.5)
    p.add_argument("--seed", type=int, default=88888)
    p.add_argument("--grad-checkpoint", action="store_true")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    tok = MathTokenizerV15W2()
    use_scaler, amp_dtype = _select_amp(device)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    ckpt = torch.load(args.ckpt, map_location=device, weights_only=True)
    cfg = ModelConfig.from_dict(ckpt["model_config"])
    model = MathTransformer(cfg).to(device)
    model.load_state_dict(ckpt["model_state"])

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)
    ema_state = {k: v.detach().float().clone() for k, v in model.state_dict().items()}
    rng = random.Random(args.seed)
    grad_accum = max(1, args.eff_bs // args.micro_bs)
    warmup = min(40, max(1, args.steps // 10))

    print(
        f"[POLISH] {args.ckpt} -> {out_dir} | params={sum(x.numel() for x in model.parameters()):,} | "
        f"steps={args.steps} + qat={args.qat_steps} | lr={args.lr:.1e} | amp={amp_dtype}",
        flush=True,
    )

    t0 = time.perf_counter()
    model.train()
    running = 0.0
    cnt = 0
    for step in range(1, args.steps + 1):
        scale = _cosine_lr_scale(step - 1, args.steps, warmup)
        for pg in opt.param_groups:
            pg["lr"] = args.lr * scale
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(grad_accum):
            inp, tgt, w = _make_batch(rng, tok, args.micro_bs, 768, device, ans_weight=args.ans_weight)
            with _autocast_ctx(device, amp_dtype):
                loss = model.compute_loss(inp, tgt, grad_checkpoint=args.grad_checkpoint, loss_weights=w) / grad_accum
            if use_scaler:
                scaler.scale(loss).backward()
            else:
                loss.backward()
            step_loss += float(loss.item())

        if use_scaler:
            scaler.unscale_(opt)
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if not math.isfinite(step_loss) or not math.isfinite(gn):
                opt.zero_grad(set_to_none=True)
                scaler.update()
                continue
            scaler.step(opt)
            scaler.update()
        else:
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if not math.isfinite(step_loss) or not math.isfinite(gn):
                opt.zero_grad(set_to_none=True)
                continue
            opt.step()
        _ema_update(ema_state, model, args.ema_decay)
        running += step_loss
        cnt += 1
        if step == 1 or step % 50 == 0 or step == args.steps:
            print(f"[POLISH] step {step:4d}/{args.steps} | loss={running/max(1,cnt):.4f} | lr={opt.param_groups[0]['lr']:.2e} | {time.perf_counter()-t0:.1f}s", flush=True)
            running = 0.0
            cnt = 0

    polished_model = _with_ema_model(model, cfg, ema_state, device)
    pol_path = out_dir / "super_combo_polished.pt"
    meta = {
        "stage": "v15_super_polished",
        "tokenizer": "MathTokenizerV15W2",
        "vocab_size": tok.vocab_size,
        "reverse_cot_digits": True,
        "source": args.ckpt,
        "polish_steps": args.steps,
    }
    save_checkpoint(pol_path, polished_model, cfg, meta)
    print(f"[POLISH] Saved -> {pol_path}", flush=True)

    # Short per-channel INT8 QAT
    model.load_state_dict(polished_model.state_dict())
    hooks = []
    orig_w: dict[torch.nn.Module, torch.Tensor] = {}

    def _pre(mod: torch.nn.Module, _inp: Any) -> None:
        if isinstance(mod, torch.nn.Linear):
            orig_w[mod] = mod.weight.data
            mod.weight.data = _fake_quant_int8_per_channel(mod.weight)

    def _post(mod: torch.nn.Module, _inp: Any, _out: Any) -> None:
        if mod in orig_w:
            mod.weight.data = orig_w.pop(mod)

    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.Linear) and "lm_head" not in name:
            hooks.append(mod.register_forward_pre_hook(_pre))
            hooks.append(mod.register_forward_hook(_post))

    q_opt = torch.optim.AdamW(model.parameters(), lr=8e-5, betas=(0.9, 0.95), weight_decay=0.01)
    model.train()
    for step in range(1, args.qat_steps + 1):
        q_opt.zero_grad(set_to_none=True)
        sl = 0.0
        for _ in range(grad_accum):
            inp, tgt, w = _make_batch(rng, tok, args.micro_bs, 768, device, ans_weight=args.ans_weight)
            with _autocast_ctx(device, amp_dtype):
                loss = model.compute_loss(inp, tgt, grad_checkpoint=args.grad_checkpoint, loss_weights=w) / grad_accum
            if use_scaler:
                scaler.scale(loss).backward()
            else:
                loss.backward()
            sl += float(loss.item())
        if use_scaler:
            scaler.unscale_(q_opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(q_opt)
            scaler.update()
        else:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            q_opt.step()
        if step == 1 or step % 25 == 0 or step == args.qat_steps:
            print(f"[POLISH QAT] step {step:3d}/{args.qat_steps} | loss={sl:.4f} | {time.perf_counter()-t0:.1f}s", flush=True)

    for h in hooks:
        h.remove()

    qat_path = out_dir / "super_combo_polished_qat.pt"
    save_checkpoint(qat_path, model, cfg, {**meta, "stage": "v15_super_polished_qat", "qat_steps": args.qat_steps})
    print(f"[POLISH QAT] Saved -> {qat_path}", flush=True)


if __name__ == "__main__":
    main()
