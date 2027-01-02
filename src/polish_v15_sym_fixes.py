"""Targeted polish pass fixing 3 exact synthetic gaps in MathMind-8M-v1.5:
1. Symmetric linear equations: `eq: c = a*x + b; solve(x)` (int and Fraction roots).
2. Modulo with dividend < divisor: `a % b` where `a < b` (`a % b = a`).
3. Unsorted `gcd(a, b)` where `a < b` (explicit first step `t0 = a % b = a`, then Euclidean loop).

Replays `POLISH_QUOTAS` to prevent regressions on `v1_5split`, `MathIQ-225`, `edge350`, `Wave 2+4`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from fractions import Fraction
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch

from src.bench_v15_final import _amp_ctx, _match_answer
from src.model import MathTransformer, ModelConfig
from src.polish_v15_super import POLISH_QUOTAS, _sample_polish_trace
from src.train_sft import save_checkpoint
from src.train_v15_super import _autocast_ctx, _cosine_lr_scale, _ema_update, _select_amp, _with_ema_model
from src.v15_ssa import SSATrace, _fmt_frac, div_scratchpad_steps
from src.v15_ttc import _extract_any_answer
from src.v15_wave2 import MathTokenizerV15W2, _fmt_signed_term, sample_v15_w2_trace


def gen_eq_rhs_trace(rng: random.Random) -> SSATrace:
    """Symmetric linear equation: `eq: c = a*x + b; solve(x)` (both int and Fraction roots)."""
    a = rng.choice([i for i in range(-25, 26) if i not in (0, 1, -1)])
    b = rng.randint(-200, 200)
    is_frac = rng.random() < 0.35
    steps: list[str] = []
    if is_frac:
        num = rng.randint(-250, 250)
        if num == 0:
            num = 7
        c = num + b
        q = Fraction(num, a)
        ans_obj: int | Fraction = q
        rhs_shifted = num
    else:
        x_val = rng.randint(-60, 60)
        c = a * x_val + b
        q = Fraction(x_val, 1)
        ans_obj = x_val
        rhs_shifted = c - b

    expr = f"eq:{c}={a}*x{_fmt_signed_term(b)};solve(x)"
    b_ref = f"({b})" if b < 0 else str(b)
    a_ref = f"({a})" if a < 0 else str(a)
    steps.append(f"t0={c}-{b_ref}={rhs_shifted}")
    if q.denominator == 1 and abs(a) > 1 and abs(rhs_shifted) >= abs(a) and rhs_shifted >= 0 and a > 0:
        steps.extend(div_scratchpad_steps(rhs_shifted, a))
    steps.append(f"t1=t0/{a_ref}={_fmt_frac(q)}")
    return SSATrace(expr=expr, steps=steps, answer=ans_obj, num_regs=2)


def gen_mod_small_trace(rng: random.Random) -> SSATrace:
    """Exact modulo where dividend < divisor: `a % b = a`."""
    mod = rng.randint(3, 999)
    a = rng.randint(0, mod - 1)
    expr = f"{a}%{mod}"
    steps = [f"t0={a}/{mod}=0;{a}", f"t1={a}%{mod}={a}"]
    return SSATrace(expr=expr, steps=steps, answer=a, num_regs=2)


def gen_gcd_unsorted_trace(rng: random.Random) -> SSATrace:
    """Unsorted `gcd(a, b)` where `a < b` (explicit `t0=a%b=a` step)."""
    g = rng.randint(2, 45)
    m1 = rng.randint(2, 35)
    m2 = rng.randint(2, 35)
    while math.gcd(m1, m2) != 1 or m1 == m2:
        m2 = rng.randint(2, 35)
    a, b = g * m1, g * m2
    if a > b:
        a, b = b, a
    expr = f"gcd({a},{b})"
    steps: list[str] = []
    reg_idx = 0
    x, y = a, b
    while y != 0:
        r = x % y
        steps.append(f"t{reg_idx}={x}%{y}={r}")
        reg_idx += 1
        x, y = y, r
    steps.append(f"t{reg_idx}=gcd({a},{b})={x}")
    return SSATrace(expr=expr, steps=steps, answer=x, num_regs=reg_idx + 1)


def _encode_batch(
    traces: list[SSATrace],
    tok: MathTokenizerV15W2,
    device: torch.device,
    max_seq_len: int = 768,
    ans_weight: float = 2.5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    seqs, targets, tok_weights = [], [], []
    for tr in traces:
        p_ids = tok.encode(tok.format_prompt(tr.expr))
        f_ids = tok.encode(tok.format_sample(tr.expr, tr.steps, tr.answer, reverse_cot_digits=True))
        if len(f_ids) > max_seq_len:
            f_ids = f_ids[:max_seq_len]
        inp = f_ids[:-1]
        tgt = f_ids[1:]
        ans_start = max(0, len(f_ids) - 1 - 12)
        for idx, tid in enumerate(f_ids):
            if tid == tok.ans_id:
                ans_start = idx
                break
        plen = max(0, len(p_ids) - 1)
        t_masked = [-100 if j < plen else tgt[j] for j in range(len(tgt))]
        w = [0.0 if j < plen else (ans_weight if j + 1 >= ans_start else 1.0) for j in range(len(tgt))]
        seqs.append(inp)
        targets.append(t_masked)
        tok_weights.append(w)
    ml = max(len(s) for s in seqs)
    inp_t = torch.full((len(seqs), ml), tok.pad_id, dtype=torch.long)
    tgt_t = torch.full((len(seqs), ml), -100, dtype=torch.long)
    w_t = torch.zeros((len(seqs), ml), dtype=torch.float32)
    for i, (s, t, w) in enumerate(zip(seqs, targets, tok_weights)):
        inp_t[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        tgt_t[i, : len(t)] = torch.tensor(t, dtype=torch.long)
        w_t[i, : len(w)] = torch.tensor(w, dtype=torch.float32)
    return inp_t.to(device), tgt_t.to(device), w_t.to(device)


@torch.no_grad()
def _eval_targets(model: MathTransformer, tok: MathTokenizerV15W2, device: torch.device) -> dict[str, object]:
    model.eval()
    rng = random.Random(54321)
    exact_cases = [
        ("eq_25_rhs", "eq:25=3*x+4;solve(x)", "7"),
        ("gcd_84_126", "gcd(84,126)", "42"),
        ("mod_84_126", "84%126", "84"),
        ("eq_3x5_20", "eq:3*x+5=20;solve(x)", "5"),
        ("eq_4x8_12", "eq:4*x-8=12;solve(x)", "5"),
    ]
    exact_res = {}
    for name, expr, gold in exact_cases:
        p_ids = tok.encode(tok.format_prompt(expr))
        inp = torch.tensor([p_ids], dtype=torch.long, device=device)
        with _amp_ctx(device):
            gen, _, _ = model.generate(inp, max_new_tokens=512, temperature=0.0, eos_id=tok.eos_id, pad_id=tok.pad_id)
        new_ids = gen[0, len(p_ids) :].tolist()
        if tok.eos_id in new_ids:
            new_ids = new_ids[: new_ids.index(tok.eos_id)]
        pred = _extract_any_answer(tok, tok.decode(new_ids, skip_special=False), reverse_cot_digits=True)
        exact_res[name] = {"gold": gold, "pred": pred, "ok": _match_answer(pred, gold)}

    suite_accs = {}
    for label, gen_fn in [
        ("eq_rhs_20", gen_eq_rhs_trace),
        ("mod_small_20", gen_mod_small_trace),
        ("gcd_unsorted_20", gen_gcd_unsorted_trace),
    ]:
        ok = 0
        for _ in range(20):
            tr = gen_fn(rng)
            p_ids = tok.encode(tok.format_prompt(tr.expr))
            inp = torch.tensor([p_ids], dtype=torch.long, device=device)
            with _amp_ctx(device):
                gen, _, _ = model.generate(inp, max_new_tokens=512, temperature=0.0, eos_id=tok.eos_id, pad_id=tok.pad_id)
            new_ids = gen[0, len(p_ids) :].tolist()
            if tok.eos_id in new_ids:
                new_ids = new_ids[: new_ids.index(tok.eos_id)]
            pred = _extract_any_answer(tok, tok.decode(new_ids, skip_special=False), reverse_cot_digits=True)
            gold_s = _fmt_frac(tr.answer) if isinstance(tr.answer, Fraction) else str(tr.answer)
            ok += int(_match_answer(pred, gold_s))
        suite_accs[label] = f"{ok}/20 ({ok*5}%)"
    return {"exact_cases": exact_res, "random_20": suite_accs}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=str, default="runs/mathmind_8m_v15_final/mathmind_8m_v15.pt")
    p.add_argument("--out-dir", type=str, default="runs/v15_sym_fixed")
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--lr", type=float, default=1.0e-4)
    p.add_argument("--eff-bs", type=int, default=64)
    p.add_argument("--micro-bs", type=int, default=8)
    p.add_argument("--device", type=str, default="cuda")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    tok = MathTokenizerV15W2()
    use_scaler, amp_dtype = _select_amp(device)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    cfg = ModelConfig.from_dict(ckpt["model_config"])
    model = MathTransformer(cfg).to(device)
    model.load_state_dict(ckpt["model_state"])

    print("[BEFORE]", json.dumps(_eval_targets(model, tok, device)), flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)
    ema_state = {k: v.detach().float().clone() for k, v in model.state_dict().items()}
    rng = random.Random(202705)
    grad_accum = max(1, args.eff_bs // args.micro_bs)
    warmup = max(1, args.steps // 10)
    replay_buckets = [b for b, _ in POLISH_QUOTAS]
    replay_weights = [w for _, w in POLISH_QUOTAS]

    t0 = time.perf_counter()
    model.train()
    for step in range(1, args.steps + 1):
        scale = _cosine_lr_scale(step - 1, args.steps, warmup)
        for pg in opt.param_groups:
            pg["lr"] = args.lr * scale
        opt.zero_grad(set_to_none=True)
        sl = 0.0
        for _ in range(grad_accum):
            traces: list[SSATrace] = []
            for _ in range(args.micro_bs):
                u = rng.random()
                if u < 0.16:
                    traces.append(gen_eq_rhs_trace(rng))
                elif u < 0.30:
                    traces.append(gen_mod_small_trace(rng))
                elif u < 0.44:
                    traces.append(gen_gcd_unsorted_trace(rng))
                else:
                    b = rng.choices(replay_buckets, weights=replay_weights, k=1)[0]
                    try:
                        traces.append(_sample_polish_trace(rng, b))
                    except Exception:
                        traces.append(sample_v15_w2_trace(rng, "ast_general"))
            inp, tgt, w = _encode_batch(traces, tok, device)
            with _autocast_ctx(device, amp_dtype):
                loss = model.compute_loss(inp, tgt, loss_weights=w) / grad_accum
            if use_scaler:
                scaler.scale(loss).backward()
            else:
                loss.backward()
            sl += float(loss.item())
        if use_scaler:
            scaler.unscale_(opt)
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if math.isfinite(sl) and math.isfinite(gn):
                scaler.step(opt)
                _ema_update(ema_state, model, 0.985)
            scaler.update()
        else:
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if math.isfinite(sl) and math.isfinite(gn):
                opt.step()
                _ema_update(ema_state, model, 0.985)
        if step == 1 or step % 40 == 0 or step == args.steps:
            print(f"[SYM POLISH] step {step:3d}/{args.steps} | loss={sl:.4f} | {time.perf_counter()-t0:.1f}s", flush=True)

    ema_model = _with_ema_model(model, cfg, ema_state, device)
    out_pt = out_dir / "mathmind_8m_v15_sym_fixed.pt"
    save_checkpoint(out_pt, ema_model, cfg, {"stage": "v15_sym_fixed", "source": args.ckpt, "steps": args.steps})
    after = _eval_targets(ema_model, tok, device)
    print("[AFTER]", json.dumps(after), flush=True)
    (out_dir / "sym_eval.json").write_text(json.dumps(after, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
