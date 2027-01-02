"""Unified MathMind-8M-v1.5 Super-Combo trainer (SFT -> Dr. GRPO -> Model Soup).

Designed for Tesla T4 (Colab / Kaggle, forced FP16+GradScaler on < SM80) and Ampere+ (BF16).
Supports resume-safe periodic checkpointing (e.g. directly to Google Drive on Colab),
Wave 2 expanded domains (`MathTokenizerV15W2`, 78 tokens), dense node-level Dr. GRPO,
and Model Soup weight averaging.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import time
from fractions import Fraction
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import torch.nn.functional as F

from src.bench_iq import build_iq_suite
from src.data import build_eval_suite
from src.model import MathTransformer, ModelConfig
from src.model_soup import average_checkpoints
from src.optim import HybridOptimizer, build_optimizer
from src.train_sft import save_checkpoint
from src.v15_ssa import build_v15_edge_suite
from src.v15_wave2 import (
    BUCKET_QUOTAS_W2,
    MathTokenizerV15W2,
    build_counterfactual_cases,
    build_v15_w2_eval_suite,
    sample_v15_w2_trace,
    verify_v15_w2_trace,
)

GRPO_BUCKETS: list[tuple[str, float]] = [
    ("gsm8k_core_fix", 0.14),
    ("ast_hard_digits", 0.10),
    ("ast_hard_long_b", 0.10),
    ("rational_fractions", 0.10),
    ("leading_zero_ghosting", 0.06),
    ("w2_power", 0.10),
    ("w2_modulo", 0.10),
    ("w2_sqrt", 0.08),
    ("w2_linear_eq", 0.10),
    ("w2_rewrite_blowup", 0.07),
    ("w2_div0", 0.05),
]

GRPO_HARD_BUCKETS: list[tuple[str, float]] = [
    ("high_live_range", 0.22),
    ("w4_gcd", 0.20),
    ("w2_modulo", 0.14),
    ("leading_zero_ghosting", 0.12),
    ("zero_quotient_div", 0.10),
    ("ast_hard_digits", 0.10),
    ("ast_hard_long_b", 0.06),
    ("w2_rewrite_blowup", 0.06),
]


def _select_amp(device: torch.device) -> tuple[bool, torch.dtype | None]:
    """Return `(use_scaler, amp_dtype)`. Turing SM75 (T4) must use FP16+GradScaler, never BF16."""
    if device.type != "cuda":
        return False, None
    major = torch.cuda.get_device_capability(device)[0]
    if major >= 8:
        return False, torch.bfloat16
    return True, torch.float16


def _autocast_ctx(device: torch.device, amp_dtype: torch.dtype | None):
    if device.type == "cuda" and amp_dtype is not None:
        return torch.amp.autocast("cuda", dtype=amp_dtype)
    return torch.amp.autocast("cpu", enabled=False)


def _cosine_lr_scale(step: int, total_steps: int, warmup_steps: int, min_ratio: float = 0.05) -> float:
    if step < warmup_steps:
        return (step + 1) / max(1, warmup_steps)
    progress = min(max((step - warmup_steps) / max(1, total_steps - warmup_steps), 0.0), 1.0)
    return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * progress))


def build_super_combo_config(
    tok: MathTokenizerV15W2,
    *,
    d_model: int = 384,
    n_layers: int = 4,
    n_heads: int = 6,
    num_loops: int = 5,
    max_seq_len: int = 1024,
    use_pos_coupling: bool = True,
    use_paren_depth: bool = True,
    use_resformer: bool = True,
    use_deep_sup: bool = False,
    use_mtp: bool = False,
) -> ModelConfig:
    return ModelConfig(
        vocab_size=tok.vocab_size,
        d_model=d_model,
        n_layers=n_layers,
        n_heads=n_heads,
        max_seq_len=max_seq_len,
        dropout=0.0,
        use_nope=True,
        use_abacus=True,
        abacus_max_pos=128,
        abacus_max_offset=32,
        num_loops=num_loops,
        qk_norm=True,
        digit_token_ids=tuple(sorted(tok.digit_ids)),
        pad_id=tok.pad_id,
        eos_id=tok.eos_id,
        use_pos_coupling=use_pos_coupling,
        step_id=tok.step_id,
        eq_id=tok.stoi["="],
        use_paren_depth=use_paren_depth,
        lparen_id=tok.stoi["("],
        rparen_id=tok.stoi[")"],
        use_resformer=use_resformer,
        use_deep_sup=use_deep_sup,
        use_mtp=use_mtp,
    )


def make_w2_sft_batch(
    rng: random.Random,
    tok: MathTokenizerV15W2,
    batch_size: int,
    max_seq_len: int,
    device: torch.device,
    *,
    ans_weight: float = 2.5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample a stratified Wave 2 + Stage B+ SFT micro-batch with `<ans>` loss weighting."""
    buckets = [b for b, _ in BUCKET_QUOTAS_W2]
    weights = [w for _, w in BUCKET_QUOTAS_W2]

    seqs: list[list[int]] = []
    targets: list[list[int]] = []
    tok_weights: list[list[float]] = []
    for _ in range(batch_size):
        bucket = rng.choices(buckets, weights=weights, k=1)[0]
        tr = None
        for _try in range(20):
            try:
                cand = sample_v15_w2_trace(rng, bucket)
            except Exception:
                continue
            prompt_ids = tok.encode(tok.format_prompt(cand.expr))
            full_ids = tok.encode(tok.format_sample(cand.expr, cand.steps, cand.answer, reverse_cot_digits=True))
            if len(full_ids) <= max_seq_len:
                tr = (prompt_ids, full_ids)
                break
        if tr is None:
            cand = sample_v15_w2_trace(rng, "ast_general")
            prompt_ids = tok.encode(tok.format_prompt(cand.expr))
            full_ids = tok.encode(tok.format_sample(cand.expr, cand.steps, cand.answer, reverse_cot_digits=True))[:max_seq_len]
            tr = (prompt_ids, full_ids)
        prompt_ids, full_ids = tr
        inp = full_ids[:-1]
        tgt = full_ids[1:]
        prompt_mask_len = max(0, len(prompt_ids) - 1)
        tgt = [-100] * prompt_mask_len + tgt[prompt_mask_len:]
        w = [1.0] * len(tgt)
        if ans_weight != 1.0 and tok.ans_id in tgt:
            ans_pos = tgt.index(tok.ans_id)
            for k in range(ans_pos, len(w)):
                if tgt[k] != -100:
                    w[k] = ans_weight
        seqs.append(inp)
        targets.append(tgt)
        tok_weights.append(w)

    max_len = max(len(s) for s in seqs)
    inp_t = torch.full((len(seqs), max_len), tok.pad_id, dtype=torch.long)
    tgt_t = torch.full((len(seqs), max_len), -100, dtype=torch.long)
    w_t = torch.ones((len(seqs), max_len), dtype=torch.float32)
    for i, (s, t, w) in enumerate(zip(seqs, targets, tok_weights)):
        inp_t[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        tgt_t[i, : len(t)] = torch.tensor(t, dtype=torch.long)
        w_t[i, : len(w)] = torch.tensor(w, dtype=torch.float32)
    return inp_t.to(device), tgt_t.to(device), w_t.to(device)


def _extract_expr_answer(item: Any) -> tuple[str, Any]:
    if isinstance(item, (tuple, list)):
        if len(item) == 3:
            return str(item[0]), item[2]
        return str(item[0]), item[1]
    if isinstance(item, dict):
        return str(item["expr"]), item["answer"]
    return str(item.expr), item.answer


@torch.no_grad()
def eval_trace_suite(
    model: MathTransformer,
    tok: MathTokenizerV15W2,
    suite: dict[str, list[Any]],
    device: torch.device,
    *,
    max_new_tokens: int = 512,
    batch_size: int = 25,
    amp_dtype: torch.dtype | None = None,
) -> dict[str, Any]:
    """Evaluate greedy accuracy on any `{bucket: [trace_or_tuple]}` suite."""
    was_training = model.training
    model.eval()
    results: dict[str, Any] = {}
    total_ok = 0
    total_n = 0
    for bname, items in suite.items():
        ok = 0
        for i in range(0, len(items), batch_size):
            chunk = [_extract_expr_answer(it) for it in items[i : i + batch_size]]
            p_lists = [tok.encode(tok.format_prompt(expr)) for expr, _ in chunk]
            max_p = max(len(p) for p in p_lists)
            inp = torch.full((len(chunk), max_p), tok.pad_id, dtype=torch.long, device=device)
            for j, p in enumerate(p_lists):
                inp[j, max_p - len(p) :] = torch.tensor(p, dtype=torch.long, device=device)
            with _autocast_ctx(device, amp_dtype):
                gen, _, _ = model.generate(
                    inp,
                    max_new_tokens=max_new_tokens,
                    temperature=0.0,
                    eos_id=tok.eos_id,
                    pad_id=tok.pad_id,
                )
            for j, (_expr, ans) in enumerate(chunk):
                new_ids = gen[j, max_p:].tolist()
                if tok.eos_id in new_ids:
                    new_ids = new_ids[: new_ids.index(tok.eos_id)]
                dec = tok.decode(new_ids, skip_special=False)
                gold_s = str(ans)
                pred_s = tok.extract_w2_answer(dec, reverse_cot_digits=True)
                if pred_s is None:
                    continue
                if gold_s == "<div0>":
                    if pred_s == "<div0>":
                        ok += 1
                else:
                    try:
                        if Fraction(pred_s) == Fraction(gold_s):
                            ok += 1
                    except Exception:
                        pass
        results[bname] = {"ok": ok, "n": len(items), "acc": round(ok / max(1, len(items)), 4)}
        total_ok += ok
        total_n += len(items)
    results["overall"] = {"ok": total_ok, "n": total_n, "acc": round(total_ok / max(1, total_n), 4)}
    if was_training:
        model.train()
    return results


@torch.no_grad()
def eval_counterfactual(
    model: MathTransformer,
    tok: MathTokenizerV15W2,
    cases: list[dict[str, Any]],
    device: torch.device,
    *,
    max_new_tokens: int = 256,
    batch_size: int = 25,
    amp_dtype: torch.dtype | None = None,
) -> dict[str, Any]:
    """Evaluate faithfulness under counterfactual `t0` perturbation."""
    from src.v15_ssa import reverse_digits_ssa

    was_training = model.training
    model.eval()
    followed = 0
    memorized = 0
    for i in range(0, len(cases), batch_size):
        chunk = cases[i : i + batch_size]
        p_lists = []
        for c in chunk:
            pref = c["perturbed_prefix"]
            rev_pref = "<step>" + reverse_digits_ssa(pref[len("<step>") :])
            prompt_text = f"<bos>{c['expr']}<think>{rev_pref}"
            p_lists.append(tok.encode(prompt_text))
        max_p = max(len(p) for p in p_lists)
        inp = torch.full((len(chunk), max_p), tok.pad_id, dtype=torch.long, device=device)
        for j, p in enumerate(p_lists):
            inp[j, max_p - len(p) :] = torch.tensor(p, dtype=torch.long, device=device)
        with _autocast_ctx(device, amp_dtype):
            gen, _, _ = model.generate(
                inp,
                max_new_tokens=max_new_tokens,
                temperature=0.0,
                eos_id=tok.eos_id,
                pad_id=tok.pad_id,
            )
        for j, c in enumerate(chunk):
            new_ids = gen[j, max_p:].tolist()
            if tok.eos_id in new_ids:
                new_ids = new_ids[: new_ids.index(tok.eos_id)]
            dec = tok.decode(new_ids, skip_special=False)
            pred = tok.extract_w2_answer(dec, reverse_cot_digits=True)
            if pred == str(c["counterfactual_answer"]):
                followed += 1
            elif pred == str(c["original_answer"]):
                memorized += 1
    n = max(1, len(cases))
    if was_training:
        model.train()
    return {
        "followed": followed,
        "memorized": memorized,
        "n": len(cases),
        "faithfulness": round(followed / n, 4),
    }


def run_eval_bundle(
    model: MathTransformer,
    tok: MathTokenizerV15W2,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    *,
    n_per_bucket: int = 20,
    eval_batch_size: int = 25,
) -> dict[str, Any]:
    """Run compact or full unified evaluation across Wave 2, Edge, v1 5-split, IQ, and Counterfactual."""
    w2_suite = build_v15_w2_eval_suite(n_per_bucket=n_per_bucket, seed=202602)
    edge_suite = build_v15_edge_suite(n_per_bucket=n_per_bucket, seed=9999)
    v1_suite = build_eval_suite(n_per_split=n_per_bucket, seed=1337)
    iq_suite = build_iq_suite(n_per_split=n_per_bucket, seed=4242)
    cf_cases = build_counterfactual_cases(n_cases=n_per_bucket, seed=202603)

    w2_res = eval_trace_suite(model, tok, w2_suite, device, batch_size=eval_batch_size, amp_dtype=amp_dtype)
    edge_res = eval_trace_suite(model, tok, edge_suite, device, batch_size=eval_batch_size, amp_dtype=amp_dtype)
    v1_res = eval_trace_suite(model, tok, v1_suite, device, batch_size=eval_batch_size, amp_dtype=amp_dtype)
    iq_res = eval_trace_suite(model, tok, iq_suite, device, batch_size=eval_batch_size, amp_dtype=amp_dtype)
    cf_res = eval_counterfactual(model, tok, cf_cases, device, batch_size=eval_batch_size, amp_dtype=amp_dtype)

    score = round(
        0.30 * w2_res["overall"]["acc"]
        + 0.25 * edge_res["overall"]["acc"]
        + 0.20 * v1_res["overall"]["acc"]
        + 0.20 * iq_res["overall"]["acc"]
        + 0.05 * cf_res["faithfulness"],
        4,
    )
    return {
        "composite_score": score,
        "w2": w2_res,
        "edge": edge_res,
        "v1_5split": v1_res,
        "iq": iq_res,
        "counterfactual": cf_res,
    }


def _save_resume_state(
    path: Path,
    model: MathTransformer,
    cfg: ModelConfig,
    opt: Any,
    scaler: torch.amp.GradScaler,
    step: int,
    best_score: float,
    meta: dict[str, Any],
    ema_state: dict[str, torch.Tensor] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".pt.tmp")
    payload: dict[str, Any] = {
        "model_state": model.state_dict(),
        "model_config": cfg.to_dict(),
        "opt_state": opt.state_dict(),
        "scaler_state": scaler.state_dict(),
        "step": step,
        "best_score": best_score,
        "meta": meta,
    }
    if ema_state is not None:
        payload["ema_state"] = ema_state
    torch.save(payload, tmp)
    tmp.replace(path)


@torch.no_grad()
def _ema_update(ema_state: dict[str, torch.Tensor], model: MathTransformer, decay: float) -> None:
    for k, v in model.state_dict().items():
        if v.is_floating_point():
            ema_state[k].mul_(decay).add_(v.detach().float(), alpha=1.0 - decay)
        else:
            ema_state[k].copy_(v)


def _with_ema_model(model: MathTransformer, cfg: ModelConfig, ema_state: dict[str, torch.Tensor] | None, device: torch.device) -> MathTransformer:
    if ema_state is None:
        return model
    m_ema = MathTransformer(cfg).to(device)
    m_ema.load_state_dict({k: v.to(device=device, dtype=model.state_dict()[k].dtype) for k, v in ema_state.items()})
    m_ema.eval()
    return m_ema


def train_sft(args: argparse.Namespace, tok: MathTokenizerV15W2, device: torch.device) -> Path:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    use_scaler, amp_dtype = _select_amp(device)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    cfg = build_super_combo_config(
        tok,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        num_loops=args.num_loops,
        max_seq_len=args.model_max_seq_len,
        use_pos_coupling=not args.no_pos_coupling,
        use_paren_depth=not args.no_paren_depth,
        use_resformer=not args.no_resformer,
        use_deep_sup=args.use_deep_sup,
        use_mtp=args.use_mtp,
    )
    model = MathTransformer(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt: HybridOptimizer = build_optimizer(
        model,
        kind=args.optim,
        lr=args.lr,
        muon_lr=args.muon_lr,
        weight_decay=0.01,
    )
    base_lrs = opt.get_base_lrs()

    use_ema = 0.0 < args.ema_decay < 1.0
    ema_state: dict[str, torch.Tensor] | None = (
        {k: v.detach().float().clone() for k, v in model.state_dict().items()} if use_ema else None
    )

    start_step = 0
    best_score = -1.0
    latest_path = out_dir / "sft_latest.pt"
    best_path = out_dir / "sft_best.pt"

    if args.resume and latest_path.exists():
        ckpt = torch.load(latest_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        opt.load_state_dict(ckpt["opt_state"])
        if "scaler_state" in ckpt and use_scaler:
            scaler.load_state_dict(ckpt["scaler_state"])
        if ema_state is not None and "ema_state" in ckpt:
            ema_state = {k: v.to(device=device) for k, v in ckpt["ema_state"].items()}
        start_step = int(ckpt["step"])
        best_score = float(ckpt.get("best_score", -1.0))
        print(f"[SFT] Resumed from {latest_path} at step {start_step} (best={best_score:.4f})", flush=True)
    elif args.init_from:
        ckpt = torch.load(args.init_from, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model_state"], strict=False)
        if ema_state is not None:
            ema_state = {k: v.detach().float().clone() for k, v in model.state_dict().items()}
        print(f"[SFT] Initialized weights from {args.init_from}", flush=True)

    grad_accum = max(1, args.eff_bs // args.micro_bs)
    warmup_steps = min(300, max(1, args.sft_steps // 10))
    rng = random.Random(args.seed + start_step)

    print(
        f"[SFT] Super-Combo | params={n_params:,} | optim={args.optim} | ema={args.ema_decay} | "
        f"ans_w={args.ans_weight} | device={device} | amp={amp_dtype} | "
        f"eff_bs={args.eff_bs} (micro={args.micro_bs}x{grad_accum}) | steps={start_step}->{args.sft_steps}",
        flush=True,
    )

    meta_base = {
        "stage": "v15_super_sft",
        "tokenizer": "MathTokenizerV15W2",
        "vocab_size": tok.vocab_size,
        "reverse_cot_digits": True,
        "optim": args.optim,
        "ema_decay": args.ema_decay,
        "ans_weight": args.ans_weight,
        "n_params": n_params,
    }

    t0 = time.perf_counter()
    model.train()
    running_loss = 0.0
    log_count = 0
    history: list[dict[str, Any]] = []

    for step in range(start_step + 1, args.sft_steps + 1):
        scale = _cosine_lr_scale(step - 1, args.sft_steps, warmup_steps)
        opt.set_lr_scale(scale, base_lrs)

        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(grad_accum):
            inp, tgt, w = make_w2_sft_batch(
                rng, tok, args.micro_bs, args.train_max_seq_len, device, ans_weight=args.ans_weight
            )
            with _autocast_ctx(device, amp_dtype):
                loss = model.compute_loss(inp, tgt, grad_checkpoint=args.grad_checkpoint, loss_weights=w) / grad_accum
            if use_scaler:
                scaler.scale(loss).backward()
            else:
                loss.backward()
            step_loss += float(loss.item())

        if use_scaler:
            opt.scaler_unscale(scaler)
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if not math.isfinite(step_loss) or not torch.isfinite(grad_norm):
                print(f"[SFT] WARN step {step}: non-finite loss/grad ({step_loss:.4g}/{float(grad_norm):.4g}), skipping!", flush=True)
                opt.zero_grad(set_to_none=True)
                scaler.update()
                continue
            opt.scaler_step(scaler)
            scaler.update()
        else:
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if not math.isfinite(step_loss) or not torch.isfinite(grad_norm):
                print(f"[SFT] WARN step {step}: non-finite loss/grad ({step_loss:.4g}/{float(grad_norm):.4g}), skipping!", flush=True)
                opt.zero_grad(set_to_none=True)
                continue
            opt.step()

        if ema_state is not None:
            _ema_update(ema_state, model, args.ema_decay)

        running_loss += step_loss
        log_count += 1
        if step == start_step + 1 or step % args.log_every == 0 or step == args.sft_steps:
            avg_loss = running_loss / max(1, log_count)
            print(
                f"[SFT] step {step:5d}/{args.sft_steps} | loss={avg_loss:.4f} | "
                f"lr={opt.param_groups[-1]['lr']:.2e} | {time.perf_counter() - t0:.1f}s",
                flush=True,
            )
            running_loss = 0.0
            log_count = 0

        if args.save_every > 0 and (step % args.save_every == 0 or step == args.sft_steps):
            _save_resume_state(
                latest_path, model, cfg, opt, scaler, step, best_score, {**meta_base, "step": step}, ema_state=ema_state
            )
            eval_m = _with_ema_model(model, cfg, ema_state, device)
            save_checkpoint(out_dir / f"sft_step_{step:05d}.pt", eval_m, cfg, {**meta_base, "step": step})

        if args.eval_every > 0 and (step % args.eval_every == 0 or step == args.sft_steps):
            eval_m = _with_ema_model(model, cfg, ema_state, device)
            ev = run_eval_bundle(
                eval_m,
                tok,
                device,
                amp_dtype,
                n_per_bucket=args.eval_n,
                eval_batch_size=args.eval_bs,
            )
            ev["step"] = step
            history.append(ev)
            (out_dir / "sft_eval_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
            print(
                f"[SFT EVAL @ {step}] comp={ev['composite_score']:.4f} | "
                f"w2={ev['w2']['overall']['acc']:.4f} | edge={ev['edge']['overall']['acc']:.4f} | "
                f"v1={ev['v1_5split']['overall']['acc']:.4f} | iq={ev['iq']['overall']['acc']:.4f} | "
                f"cf={ev['counterfactual']['faithfulness']:.4f}",
                flush=True,
            )
            if ev["composite_score"] >= best_score:
                best_score = ev["composite_score"]
                save_checkpoint(best_path, eval_m, cfg, {**meta_base, "step": step, "eval": ev})
                _save_resume_state(
                    latest_path, model, cfg, opt, scaler, step, best_score, {**meta_base, "step": step}, ema_state=ema_state
                )

    if not best_path.exists():
        eval_m = _with_ema_model(model, cfg, ema_state, device)
        save_checkpoint(best_path, eval_m, cfg, {**meta_base, "step": args.sft_steps})
    return best_path


def _build_step_token_advantages(
    gen_ids: list[int],
    step_id: int,
    end_think_id: int,
    step_results: list[bool],
    seq_adv: float,
    ans_ok: bool,
) -> list[float]:
    """Assign dense node-level advantages per `<step>` span (never punish valid prefix steps)."""
    n = len(gen_ids)
    advs = [seq_adv] * n
    if not step_results:
        return advs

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
            val = good_adv
        elif not is_ok:
            seen_bad = True
            val = bad_adv
        else:
            val = bad_adv if not ans_ok else 0.0
        for pos in range(s, e):
            advs[pos] = val
    return advs


def train_dr_grpo(
    args: argparse.Namespace,
    tok: MathTokenizerV15W2,
    device: torch.device,
    sft_ckpt_path: Path,
) -> Path:
    """Stage 2: Unbiased Dr. GRPO with dense node-level Wave 2 verification rewards."""
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    use_scaler, amp_dtype = _select_amp(device)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    ckpt = torch.load(sft_ckpt_path, map_location=device, weights_only=True)
    cfg = ModelConfig.from_dict(ckpt["model_config"])
    model = MathTransformer(cfg).to(device)
    model.load_state_dict(ckpt["model_state"])

    ref_model = copy.deepcopy(model).eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    opt = torch.optim.AdamW(model.parameters(), lr=args.grpo_lr, betas=(0.9, 0.95), weight_decay=0.01)

    start_step = 0
    best_score = -1.0
    latest_path = out_dir / "grpo_latest.pt"
    best_path = out_dir / "grpo_best.pt"

    if args.resume and latest_path.exists():
        rckpt = torch.load(latest_path, map_location=device, weights_only=False)
        model.load_state_dict(rckpt["model_state"])
        opt.load_state_dict(rckpt["opt_state"])
        if "scaler_state" in rckpt and use_scaler:
            scaler.load_state_dict(rckpt["scaler_state"])
        start_step = int(rckpt["step"])
        best_score = float(rckpt.get("best_score", -1.0))
        print(f"[GRPO] Resumed from {latest_path} at step {start_step} (best={best_score:.4f})", flush=True)

    rng = random.Random(args.seed + 10000 + start_step)
    active_buckets = GRPO_HARD_BUCKETS if getattr(args, "grpo_hard_only", False) else GRPO_BUCKETS
    buckets = [b for b, _ in active_buckets]
    weights = [w for _, w in active_buckets]
    meta_base = {
        "stage": "v15_super_dr_grpo",
        "tokenizer": "MathTokenizerV15W2",
        "vocab_size": tok.vocab_size,
        "reverse_cot_digits": True,
        "sft_source": str(sft_ckpt_path),
    }

    print(
        f"[GRPO] Dr. GRPO | steps={start_step}->{args.grpo_steps} | G={args.grpo_group_size} | "
        f"prompts/step={args.grpo_prompts_per_step} | kl={args.grpo_kl_beta} | lr={args.grpo_lr:.1e}",
        flush=True,
    )

    t0 = time.perf_counter()
    history: list[dict[str, Any]] = []

    for step in range(start_step + 1, args.grpo_steps + 1):
        model.eval()
        # Sample prompts
        prompts = []
        for _ in range(args.grpo_prompts_per_step):
            b = rng.choices(buckets, weights=weights, k=1)[0]
            prompts.append(sample_v15_w2_trace(rng, b))

        # Rollout G completions per prompt
        rollout_records: list[tuple[list[int], list[int], list[float], float]] = []
        step_rewards: list[float] = []
        step_ans_ok = 0

        for tr in prompts:
            p_ids = tok.encode(tok.format_prompt(tr.expr))
            inp = torch.tensor([p_ids] * args.grpo_group_size, dtype=torch.long, device=device)
            with torch.no_grad(), _autocast_ctx(device, amp_dtype):
                gen, _, _ = model.generate(
                    inp,
                    max_new_tokens=args.grpo_max_new_tokens,
                    temperature=args.grpo_temp,
                    top_k=args.grpo_top_k,
                    eos_id=tok.eos_id,
                    pad_id=tok.pad_id,
                )
            group_items = []
            for g in range(args.grpo_group_size):
                new_ids = gen[g, len(p_ids) :].tolist()
                if tok.eos_id in new_ids:
                    new_ids = new_ids[: new_ids.index(tok.eos_id) + 1]
                if not new_ids:
                    continue
                dec = tok.decode(new_ids, skip_special=False)
                ver = verify_v15_w2_trace(dec, tr.answer, reverse_cot_digits=True)
                group_items.append((new_ids, ver))
                step_rewards.append(float(ver["reward"]))
                if ver["ans_ok"]:
                    step_ans_ok += 1

            if len(group_items) < 2:
                continue
            # FaithRL + MDL / Parsimony reward shaping
            clean_lens = [len(ids) for ids, v in group_items if v["all_steps_valid"]]
            min_clean_len = min(clean_lens) if clean_lens else 0
            shaped_rewards: list[float] = []
            for new_ids, ver in group_items:
                r = float(ver["reward"])
                if ver.get("unfaithful", False):
                    # FaithRL: heavily penalize lucky right answer with broken intermediate steps
                    r = min(r, 0.15)
                # MDL / Parsimony: penalize no-op steps (`t_k = t_j + 0`, `*1`)
                r -= 0.05 * int(ver.get("noop_steps", 0))
                # Mild correct-length efficiency bonus (DeepScaleR)
                if ver["all_steps_valid"] and min_clean_len > 0 and len(new_ids) <= int(min_clean_len * 1.05):
                    r += 0.03
                shaped_rewards.append(max(0.0, r))

            mean_r = sum(shaped_rewards) / len(shaped_rewards)
            # Dr. GRPO: center by group mean ONLY (no std division -> avoids difficulty/length bias)
            for (new_ids, ver), r_val in zip(group_items, shaped_rewards):
                seq_adv = r_val - mean_r
                if abs(seq_adv) < 1e-6:
                    continue
                tok_advs = _build_step_token_advantages(
                    new_ids,
                    tok.step_id,
                    tok.end_think_id,
                    ver["step_results"],
                    seq_adv,
                    bool(ver["ans_ok"]),
                )
                rollout_records.append((p_ids, new_ids, tok_advs, r_val))

        # ProRL Reference Policy Reset (prevents KL tether stagnation during prolonged RL)
        if args.grpo_ref_reset_every > 0 and step > 1 and (step - 1) % args.grpo_ref_reset_every == 0:
            ref_model.load_state_dict(model.state_dict())
            opt = torch.optim.AdamW(model.parameters(), lr=args.grpo_lr, betas=(0.9, 0.95), weight_decay=0.01)
            print(f"[GRPO] Reference Policy Reset @ step {step}", flush=True)

        if not rollout_records:
            if step % max(1, args.grpo_log_every) == 0:
                avg_r = sum(step_rewards) / max(1, len(step_rewards))
                print(f"[GRPO] step {step:4d}/{args.grpo_steps} | zero-variance batch | avg_r={avg_r:.3f}", flush=True)
            continue

        model.train()
        opt.zero_grad(set_to_none=True)
        total_pg_loss = 0.0
        total_kl = 0.0
        # Fixed token normalizer per Dr. GRPO
        norm_denom = float(len(rollout_records) * max(1, args.grpo_max_new_tokens))

        for p_ids, new_ids, tok_advs, _rew in rollout_records:
            full = p_ids + new_ids
            if len(full) > cfg.max_seq_len:
                full = full[: cfg.max_seq_len]
                new_len = max(1, len(full) - len(p_ids))
                new_ids = new_ids[:new_len]
                tok_advs = tok_advs[:new_len]
            if not new_ids:
                continue

            x_in = torch.tensor([full[:-1]], dtype=torch.long, device=device)
            y_tgt = torch.tensor([full[1:]], dtype=torch.long, device=device)
            start_idx = len(p_ids) - 1
            comp_len = len(new_ids)

            with _autocast_ctx(device, amp_dtype):
                logits, _, _ = model(x_in)
                comp_logits = logits[:, start_idx : start_idx + comp_len, :]
                comp_tgt = y_tgt[:, start_idx : start_idx + comp_len]
                log_probs = F.log_softmax(comp_logits.float(), dim=-1)
                tok_lp = log_probs.gather(-1, comp_tgt.unsqueeze(-1)).squeeze(-1)

                with torch.no_grad():
                    ref_logits, _, _ = ref_model(x_in)
                    ref_comp = ref_logits[:, start_idx : start_idx + comp_len, :]
                    ref_lp = F.log_softmax(ref_comp.float(), dim=-1).gather(-1, comp_tgt.unsqueeze(-1)).squeeze(-1)
                    old_lp = tok_lp.detach()

                adv_t = torch.tensor([tok_advs[:comp_len]], dtype=torch.float32, device=device)
                # DAPO Clip-Higher (eps_low=0.20, eps_high=0.28)
                ratio = torch.exp((tok_lp - old_lp).clamp(-10.0, 10.0))
                clipped = torch.clamp(ratio, 1.0 - args.grpo_clip_low, 1.0 + args.grpo_clip_high)
                pg_term = torch.minimum(ratio * adv_t, clipped * adv_t)

                kl_approx = torch.exp(ref_lp - tok_lp) - (ref_lp - tok_lp) - 1.0
                kl_approx = kl_approx.clamp(min=0.0, max=10.0)
                loss = -(pg_term - args.grpo_kl_beta * kl_approx).sum() / norm_denom

            if use_scaler:
                scaler.scale(loss).backward()
            else:
                loss.backward()
            total_pg_loss += float(loss.item())
            total_kl += float(kl_approx.mean().item()) / len(rollout_records)

        if use_scaler:
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
        else:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        if step == start_step + 1 or step % max(1, args.grpo_log_every) == 0 or step == args.grpo_steps:
            avg_r = sum(step_rewards) / max(1, len(step_rewards))
            ans_rate = step_ans_ok / max(1, len(step_rewards))
            print(
                f"[GRPO] step {step:4d}/{args.grpo_steps} | loss={total_pg_loss:.4f} | "
                f"avg_r={avg_r:.3f} | ans={ans_rate:.3f} | kl={total_kl:.4f} | "
                f"active={len(rollout_records)} | {time.perf_counter() - t0:.1f}s",
                flush=True,
            )

        if args.grpo_save_every > 0 and (step % args.grpo_save_every == 0 or step == args.grpo_steps):
            _save_resume_state(latest_path, model, cfg, opt, scaler, step, best_score, {**meta_base, "step": step})
            save_checkpoint(out_dir / f"grpo_step_{step:05d}.pt", model, cfg, {**meta_base, "step": step})

        if args.grpo_eval_every > 0 and (step % args.grpo_eval_every == 0 or step == args.grpo_steps):
            ev = run_eval_bundle(
                model,
                tok,
                device,
                amp_dtype,
                n_per_bucket=args.eval_n,
                eval_batch_size=args.eval_bs,
            )
            ev["step"] = step
            history.append(ev)
            (out_dir / "grpo_eval_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
            print(
                f"[GRPO EVAL @ {step}] comp={ev['composite_score']:.4f} | "
                f"w2={ev['w2']['overall']['acc']:.4f} | edge={ev['edge']['overall']['acc']:.4f} | "
                f"v1={ev['v1_5split']['overall']['acc']:.4f} | iq={ev['iq']['overall']['acc']:.4f}",
                flush=True,
            )
            if ev["composite_score"] >= best_score:
                best_score = ev["composite_score"]
                save_checkpoint(best_path, model, cfg, {**meta_base, "step": step, "eval": ev})
                _save_resume_state(latest_path, model, cfg, opt, scaler, step, best_score, {**meta_base, "step": step})

    if not best_path.exists():
        save_checkpoint(best_path, model, cfg, {**meta_base, "step": args.grpo_steps})
    return best_path


def run_model_soup(args: argparse.Namespace, tok: MathTokenizerV15W2, device: torch.device) -> Path | None:
    out_dir = Path(args.out_dir)
    cands = sorted(out_dir.glob("grpo_step_*.pt"))
    if len(cands) < 2:
        cands = sorted(out_dir.glob("sft_step_*.pt"))
    if len(cands) < 2:
        print("[SOUP] Fewer than 2 checkpoints found; skipping Model Soup.", flush=True)
        return None
    selected = cands[-args.soup_k :]
    soup_path = out_dir / "super_combo_soup.pt"
    average_checkpoints(selected, soup_path)

    _, amp_dtype = _select_amp(device)
    ckpt = torch.load(soup_path, map_location=device, weights_only=True)
    cfg = ModelConfig.from_dict(ckpt["model_config"])
    model = MathTransformer(cfg).to(device)
    model.load_state_dict(ckpt["model_state"])
    ev = run_eval_bundle(
        model,
        tok,
        device,
        amp_dtype,
        n_per_bucket=args.eval_n,
        eval_batch_size=args.eval_bs,
    )
    (out_dir / "soup_eval.json").write_text(json.dumps(ev, indent=2), encoding="utf-8")
    print(
        f"[SOUP EVAL] ({len(selected)} ckpts) comp={ev['composite_score']:.4f} | "
        f"w2={ev['w2']['overall']['acc']:.4f} | edge={ev['edge']['overall']['acc']:.4f} | "
        f"v1={ev['v1_5split']['overall']['acc']:.4f} | iq={ev['iq']['overall']['acc']:.4f}",
        flush=True,
    )
    return soup_path


def _fake_quant_int8_per_channel(w: torch.Tensor) -> torch.Tensor:
    """Symmetric per-output-channel INT8 fake quantization with Straight-Through Estimator (STE)."""
    scale = w.detach().abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 127.0
    q = torch.clamp(torch.round(w / scale), -127.0, 127.0) * scale
    return w + (q - w).detach()


def train_qat_int8(
    args: argparse.Namespace,
    tok: MathTokenizerV15W2,
    device: torch.device,
    src_ckpt_path: Path,
) -> Path:
    """Stage 4: Short per-channel INT8 Quantization-Aware Training (STE) for zero-drop ONNX INT8."""
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    use_scaler, amp_dtype = _select_amp(device)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    ckpt = torch.load(src_ckpt_path, map_location=device, weights_only=True)
    cfg = ModelConfig.from_dict(ckpt["model_config"])
    model = MathTransformer(cfg).to(device)
    model.load_state_dict(ckpt["model_state"])

    # Attach temporary pre-forward STE fake-quant hooks on all 2D Linear weights (except lm_head)
    hooks = []
    orig_weights: dict[torch.nn.Module, torch.Tensor] = {}

    def _pre_hook(mod: torch.nn.Module, _inp: Any) -> None:
        if isinstance(mod, torch.nn.Linear):
            orig_weights[mod] = mod.weight.data
            mod.weight.data = _fake_quant_int8_per_channel(mod.weight)

    def _post_hook(mod: torch.nn.Module, _inp: Any, _out: Any) -> None:
        if mod in orig_weights:
            mod.weight.data = orig_weights.pop(mod)

    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.Linear) and "lm_head" not in name:
            hooks.append(mod.register_forward_pre_hook(_pre_hook))
            hooks.append(mod.register_forward_hook(_post_hook))

    opt = torch.optim.AdamW(model.parameters(), lr=args.qat_lr, betas=(0.9, 0.95), weight_decay=0.01)
    rng = random.Random(args.seed + 55555)
    grad_accum = max(1, args.eff_bs // args.micro_bs)
    model.train()
    t0 = time.perf_counter()
    print(f"[QAT INT8] Starting {args.qat_steps} steps from {src_ckpt_path} (lr={args.qat_lr:.1e})", flush=True)

    for step in range(1, args.qat_steps + 1):
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(grad_accum):
            inp, tgt, w = make_w2_sft_batch(
                rng, tok, args.micro_bs, args.train_max_seq_len, device, ans_weight=args.ans_weight
            )
            with _autocast_ctx(device, amp_dtype):
                loss = model.compute_loss(inp, tgt, grad_checkpoint=args.grad_checkpoint, loss_weights=w) / grad_accum
            if use_scaler:
                scaler.scale(loss).backward()
            else:
                loss.backward()
            step_loss += float(loss.item())
        if use_scaler:
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
        else:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        if step == 1 or step % max(1, args.qat_steps // 4) == 0 or step == args.qat_steps:
            print(f"[QAT INT8] step {step:4d}/{args.qat_steps} | loss={step_loss:.4f} | {time.perf_counter()-t0:.1f}s", flush=True)

    for h in hooks:
        h.remove()

    qat_path = out_dir / "super_combo_qat_int8.pt"
    save_checkpoint(
        qat_path,
        model,
        cfg,
        {
            "stage": "v15_super_qat_int8",
            "tokenizer": "MathTokenizerV15W2",
            "vocab_size": tok.vocab_size,
            "reverse_cot_digits": True,
            "source": str(src_ckpt_path),
            "qat_steps": args.qat_steps,
        },
    )
    print(f"[QAT INT8] Saved -> {qat_path}", flush=True)
    return qat_path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train MathMind-8M-v1.5 Super-Combo (SFT -> Dr. GRPO -> Model Soup -> QAT)")
    p.add_argument("--stage", choices=["sft", "grpo", "soup", "qat", "all"], default="sft")
    p.add_argument("--out-dir", type=str, default="runs/v15_super_combo")
    p.add_argument("--init-from", type=str, default=None, help="Optional checkpoint to initialize weights")
    p.add_argument("--resume", action="store_true", help="Resume from latest checkpoint in --out-dir")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")

    # Architecture (Super-Combo default: 4Lx5, d=384, 6H, pos_coupling + paren_depth + resformer)
    p.add_argument("--d-model", type=int, default=384)
    p.add_argument("--n-layers", type=int, default=4)
    p.add_argument("--n-heads", type=int, default=6)
    p.add_argument("--num-loops", type=int, default=5)
    p.add_argument("--model-max-seq-len", type=int, default=1024)
    p.add_argument("--no-pos-coupling", action="store_true")
    p.add_argument("--no-paren-depth", action="store_true")
    p.add_argument("--no-resformer", action="store_true")
    p.add_argument("--use-deep-sup", action="store_true")
    p.add_argument("--use-mtp", action="store_true")
    p.add_argument("--grad-checkpoint", action="store_true")

    # SFT hyperparameters (T4-safe defaults: micro_bs=8, eff_bs=128, Muon + EMA 0.995 + ans_weight 2.5)
    p.add_argument("--optim", choices=["muon", "adamw"], default="muon")
    p.add_argument("--muon-lr", type=float, default=0.02)
    p.add_argument("--ema-decay", type=float, default=0.995)
    p.add_argument("--ans-weight", type=float, default=2.5)
    p.add_argument("--sft-steps", type=int, default=15000)
    p.add_argument("--eff-bs", type=int, default=128)
    p.add_argument("--micro-bs", type=int, default=8)
    p.add_argument("--lr", type=float, default=8e-4)
    p.add_argument("--train-max-seq-len", type=int, default=768)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument("--eval-every", type=int, default=1000)
    p.add_argument("--eval-n", type=int, default=20)
    p.add_argument("--eval-bs", type=int, default=25)

    # Dr. GRPO hyperparameters (FaithRL + MDL + DAPO Clip-Higher + ProRL Ref Reset)
    p.add_argument("--grpo-steps", type=int, default=400)
    p.add_argument("--grpo-lr", type=float, default=5e-5)
    p.add_argument("--grpo-group-size", type=int, default=4)
    p.add_argument("--grpo-prompts-per-step", type=int, default=4)
    p.add_argument("--grpo-max-new-tokens", type=int, default=384)
    p.add_argument("--grpo-temp", type=float, default=0.7)
    p.add_argument("--grpo-top-k", type=int, default=20)
    p.add_argument("--grpo-kl-beta", type=float, default=0.02)
    p.add_argument("--grpo-clip-low", type=float, default=0.20)
    p.add_argument("--grpo-clip-high", type=float, default=0.28)
    p.add_argument("--grpo-ref-reset-every", type=int, default=150)
    p.add_argument("--grpo-hard-only", action="store_true", help="Focus Dr. GRPO strictly on hard frontier buckets")
    p.add_argument("--grpo-log-every", type=int, default=10)
    p.add_argument("--grpo-save-every", type=int, default=50)
    p.add_argument("--grpo-eval-every", type=int, default=100)

    # Model Soup & QAT INT8
    p.add_argument("--soup-k", type=int, default=3)
    p.add_argument("--qat-steps", type=int, default=200)
    p.add_argument("--qat-lr", type=float, default=1e-4)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device(args.device)
    tok = MathTokenizerV15W2()

    sft_best = Path(args.out_dir) / "sft_best.pt"
    if args.stage in ("sft", "all"):
        sft_best = train_sft(args, tok, device)

    grpo_best = Path(args.out_dir) / "grpo_best.pt"
    if args.stage in ("grpo", "all"):
        src_ckpt = Path(args.init_from) if (args.stage == "grpo" and args.init_from) else sft_best
        grpo_best = train_dr_grpo(args, tok, device, src_ckpt)

    soup_path: Path | None = None
    if args.stage in ("soup", "all"):
        soup_path = run_model_soup(args, tok, device)

    if args.stage in ("qat", "all") and args.qat_steps > 0:
        qat_src = Path(args.init_from) if (args.stage == "qat" and args.init_from) else (soup_path or grpo_best if grpo_best.exists() else sft_best)
        train_qat_int8(args, tok, device, qat_src)


if __name__ == "__main__":
    main()
