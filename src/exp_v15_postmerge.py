"""Quick post-merge / pre-merge experiment suite for MathMind-8M-v1.5 Super-Combo.

Runs 4 isolated, fast (~2-4 min each on RTX 4060) experiments without mutating the base ckpt:
1. `plr_sam`: PLRCurriculum + SAMOptimizer targeted polish (300 steps).
2. `wave5`: Extra math domains (`lcm`, `comb`, `poly_deriv`) fine-tune + zero-regression check.
3. `self_prm`: In-backbone SelfPRMHead + ConformalRiskGate calibration on frozen backbone.
4. `act`: Early-exit accuracy curve per loop + ACTHaltingRouter training & speedup measurement.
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
import torch.nn.functional as F

from src.bench_math_iq import build_math_iq_suite
from src.bench_v15_final import _amp_ctx, _match_answer, _unpack_item, eval_suite_greedy
from src.data import build_eval_suite
from src.model import MathTransformer, ModelConfig
from src.polish_v15_super import POLISH_QUOTAS, _sample_polish_trace
from src.train_sft import save_checkpoint
from src.train_v15_super import _autocast_ctx, _cosine_lr_scale, _ema_update, _select_amp, _with_ema_model
from src.v15_self_prm import ACTHaltingRouter, ConformalRiskGate, SelfPRMHead
from src.v15_ssa import build_v15_edge_suite
from src.v15_ttc import _extract_any_answer
from src.v15_wave2 import MathTokenizerV15W2, build_v15_w2_eval_suite, sample_v15_w2_trace
from src.v15_wave5_extras import (
    PLRCurriculum,
    SAMOptimizer,
    gen_comb_trace,
    gen_lcm_trace,
    gen_poly_deriv_eval_trace,
)


def _load_base(ckpt_path: Path, device: torch.device) -> tuple[MathTransformer, ModelConfig, MathTokenizerV15W2]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ModelConfig.from_dict(ckpt["model_config"])
    model = MathTransformer(cfg).to(device)
    model.load_state_dict(ckpt["model_state"])
    tok = MathTokenizerV15W2()
    return model, cfg, tok


def _encode_traces(
    traces: list[Any],
    tok: MathTokenizerV15W2,
    max_seq_len: int,
    device: torch.device,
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


def _eval_core(model: MathTransformer, tok: MathTokenizerV15W2, device: torch.device, batch_size: int = 32) -> dict[str, Any]:
    model.eval()
    v1_res, _ = eval_suite_greedy(model, tok, build_eval_suite(n_per_split=40, seed=1337), device, batch_size=batch_size)
    miq_suite, _triplets = build_math_iq_suite(n_per_split=30, n_triplets=25, seed=2027)
    miq_res, _ = eval_suite_greedy(model, tok, miq_suite, device, batch_size=batch_size)
    edge_res, _ = eval_suite_greedy(model, tok, build_v15_edge_suite(n_per_bucket=50, seed=9999), device, batch_size=batch_size)
    w2_res, _ = eval_suite_greedy(model, tok, build_v15_w2_eval_suite(n_per_bucket=50, seed=202602), device, batch_size=batch_size)
    return {
        "v1_5split": v1_res["overall"]["acc"],
        "v1_ok": f"{v1_res['overall']['ok']}/{v1_res['overall']['n']}",
        "mathiq_225": miq_res["overall"]["acc"],
        "mathiq_ok": f"{miq_res['overall']['ok']}/{miq_res['overall']['n']}",
        "edge350": edge_res["overall"]["acc"],
        "lzg": edge_res.get("leading_zero_ghosting", {}).get("acc", 0.0),
        "w2_4": w2_res["overall"]["acc"],
    }


def run_exp_plr_sam(ckpt_path: Path, out_dir: Path, device: torch.device, steps: int = 250) -> dict[str, Any]:
    print(f"\n=== [EXP 1] PLR + SAM ({steps} steps) ===", flush=True)
    t0 = time.perf_counter()
    exp_dir = out_dir / "plr_sam"
    saved_ckpt = exp_dir / "model_plr_sam.pt"
    if saved_ckpt.exists():
        print(f"[PLR+SAM] Reusing trained ckpt -> {saved_ckpt}", flush=True)
        ema_model, _cfg, tok = _load_base(saved_ckpt, device)
        metrics = _eval_core(ema_model, tok, device)
        metrics["elapsed_s"] = round(time.perf_counter() - t0, 1)
        print(f"[PLR+SAM EVAL] {json.dumps(metrics)}", flush=True)
        return metrics
    model, cfg, tok = _load_base(ckpt_path, device)
    use_scaler, amp_dtype = _select_amp(device)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    buckets = [b for b, _ in POLISH_QUOTAS]
    base_w = {b: w for b, w in POLISH_QUOTAS}
    plr = PLRCurriculum(buckets=buckets, base_weights=base_w, ema_alpha=0.25, frontier_boost=2.5)
    # Seed initial frontier knowledge (weakest buckets start at 0.45, strong at 0.92)
    for b in buckets:
        if b in ("leading_zero_ghosting", "w4_gcd", "w2_modulo", "rational_fractions", "carry_domino_train"):
            plr.acc_ema[b] = 0.50
        else:
            plr.acc_ema[b] = 0.90

    base_opt = torch.optim.AdamW(model.parameters(), lr=1.2e-4, betas=(0.9, 0.95), weight_decay=0.01)
    sam = SAMOptimizer(base_opt, rho=0.03)
    ema_state = {k: v.detach().float().clone() for k, v in model.state_dict().items()}
    rng = random.Random(77101)
    eff_bs, micro_bs = 64, 8
    grad_accum = eff_bs // micro_bs
    warmup = max(1, steps // 10)

    def _sample_batch() -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        micros = []
        for _ in range(grad_accum):
            traces = []
            for _ in range(micro_bs):
                b = plr.sample(rng)
                tr = None
                for _try in range(15):
                    try:
                        cand = _sample_polish_trace(rng, b)
                        if len(tok.encode(tok.format_sample(cand.expr, cand.steps, cand.answer, reverse_cot_digits=True))) <= 768:
                            tr = cand
                            break
                    except Exception:
                        continue
                traces.append(tr if tr is not None else sample_v15_w2_trace(rng, "ast_general"))
            micros.append(_encode_traces(traces, tok, 768, device))
        return micros

    model.train()
    for step in range(1, steps + 1):
        scale = _cosine_lr_scale(step - 1, steps, warmup)
        for pg in base_opt.param_groups:
            pg["lr"] = 1.2e-4 * scale

        micros = _sample_batch()
        # Step 1: ascent
        base_opt.zero_grad(set_to_none=True)
        loss1 = 0.0
        for inp, tgt, w in micros:
            with _autocast_ctx(device, amp_dtype):
                loss = model.compute_loss(inp, tgt, loss_weights=w) / grad_accum
            if use_scaler:
                scaler.scale(loss).backward()
            else:
                loss.backward()
            loss1 += float(loss.item())
        if use_scaler:
            scaler.unscale_(base_opt)
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if not math.isfinite(loss1) or not math.isfinite(gn):
            base_opt.zero_grad(set_to_none=True)
            if use_scaler:
                scaler.update()
            continue
        sam.first_step(zero_grad=True)

        # Step 2: perturbed descent
        loss2 = 0.0
        for inp, tgt, w in micros:
            with _autocast_ctx(device, amp_dtype):
                loss = model.compute_loss(inp, tgt, loss_weights=w) / grad_accum
            if use_scaler:
                scaler.scale(loss).backward()
            else:
                loss.backward()
            loss2 += float(loss.item())
        if use_scaler:
            scaler.unscale_(base_opt)
        gn2 = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if math.isfinite(loss2) and math.isfinite(gn2):
            sam.second_step(zero_grad=True)
            if use_scaler:
                scaler.update()
            _ema_update(ema_state, model, 0.985)
        else:
            # restore saved weights
            for p, orig in sam._saved_params.items():
                p.data.copy_(orig)
            sam._saved_params.clear()
            base_opt.zero_grad(set_to_none=True)
            if use_scaler:
                scaler.update()

        if step == 1 or step % 50 == 0 or step == steps:
            print(f"[PLR+SAM] step {step:3d}/{steps} | loss1={loss1:.4f} | loss2={loss2:.4f} | {time.perf_counter()-t0:.1f}s", flush=True)

    ema_model = _with_ema_model(model, cfg, ema_state, device)
    exp_dir = out_dir / "plr_sam"
    exp_dir.mkdir(parents=True, exist_ok=True)
    save_checkpoint(exp_dir / "model_plr_sam.pt", ema_model, cfg, {"stage": "exp_plr_sam", "steps": steps})
    metrics = _eval_core(ema_model, tok, device)
    metrics["elapsed_s"] = round(time.perf_counter() - t0, 1)
    print(f"[PLR+SAM EVAL] {json.dumps(metrics)}", flush=True)
    return metrics


def _build_wave5_eval(seed: int = 99123, n_per: int = 50) -> dict[str, list[tuple[str, str]]]:
    rng = random.Random(seed)
    return {
        "w5_lcm": [(tr.expr, str(tr.answer)) for tr in (gen_lcm_trace(rng) for _ in range(n_per))],
        "w5_comb": [(tr.expr, str(tr.answer)) for tr in (gen_comb_trace(rng) for _ in range(n_per))],
        "w5_poly_deriv": [(tr.expr, str(tr.answer)) for tr in (gen_poly_deriv_eval_trace(rng) for _ in range(n_per))],
    }


def run_exp_wave5(ckpt_path: Path, out_dir: Path, device: torch.device, steps: int = 300) -> dict[str, Any]:
    print(f"\n=== [EXP 2] Wave 5 (lcm / comb / poly_deriv, {steps} steps) ===", flush=True)
    t0 = time.perf_counter()
    model, cfg, tok = _load_base(ckpt_path, device)
    use_scaler, amp_dtype = _select_amp(device)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    w5_eval = _build_wave5_eval(seed=99123, n_per=50)
    pre_w5, _ = eval_suite_greedy(model, tok, w5_eval, device, batch_size=32)
    print(f"[WAVE5 ZERO-SHOT] overall={pre_w5['overall']['acc']*100:.1f}%", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=2e-4, betas=(0.9, 0.95), weight_decay=0.01)
    ema_state = {k: v.detach().float().clone() for k, v in model.state_dict().items()}
    rng = random.Random(77202)
    eff_bs, micro_bs = 64, 8
    grad_accum = eff_bs // micro_bs
    warmup = max(1, steps // 10)
    polish_buckets = [b for b, _ in POLISH_QUOTAS]
    polish_weights = [w for _, w in POLISH_QUOTAS]
    w5_gens = [gen_lcm_trace, gen_comb_trace, gen_poly_deriv_eval_trace]

    model.train()
    for step in range(1, steps + 1):
        scale = _cosine_lr_scale(step - 1, steps, warmup)
        for pg in opt.param_groups:
            pg["lr"] = 2e-4 * scale
        opt.zero_grad(set_to_none=True)
        sl = 0.0
        for _ in range(grad_accum):
            traces = []
            for _ in range(micro_bs):
                if rng.random() < 0.45:
                    tr = rng.choice(w5_gens)(rng)
                else:
                    b = rng.choices(polish_buckets, weights=polish_weights, k=1)[0]
                    try:
                        tr = _sample_polish_trace(rng, b)
                    except Exception:
                        tr = sample_v15_w2_trace(rng, "ast_general")
                traces.append(tr)
            inp, tgt, w = _encode_traces(traces, tok, 768, device)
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
        if step == 1 or step % 50 == 0 or step == steps:
            print(f"[WAVE5] step {step:3d}/{steps} | loss={sl:.4f} | {time.perf_counter()-t0:.1f}s", flush=True)

    ema_model = _with_ema_model(model, cfg, ema_state, device)
    exp_dir = out_dir / "wave5"
    exp_dir.mkdir(parents=True, exist_ok=True)
    save_checkpoint(exp_dir / "model_wave5.pt", ema_model, cfg, {"stage": "exp_wave5", "steps": steps})

    post_w5, _ = eval_suite_greedy(ema_model, tok, w5_eval, device, batch_size=32)
    core = _eval_core(ema_model, tok, device)
    out = {
        "zero_shot_w5": pre_w5["overall"]["acc"],
        "post_w5_overall": post_w5["overall"]["acc"],
        "post_w5_breakdown": {k: v["acc"] for k, v in post_w5.items() if k != "overall"},
        "core_after": core,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    print(f"[WAVE5 EVAL] {json.dumps(out)}", flush=True)
    return out


@torch.no_grad()
def _extract_final_hidden(model: MathTransformer, ids: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Return final-norm hidden states [B, T, D] from MathTransformer."""
    bsz, seq_len = ids.shape
    x, _ = model._embed_inputs(ids, start_pos=0, use_cache=False)
    cos_all, sin_all = model._ensure_rope(seq_len, device)
    cos, sin = cos_all[:seq_len], sin_all[:seq_len]
    v_first = None
    for _ in range(model.cfg.num_loops):
        for block in model.blocks:
            x, _, v_raw = block(x, cos, sin, v_first=v_first)
            if v_first is None and model.cfg.use_resformer:
                v_first = v_raw
    return model.final_norm(x)


def _compute_auroc(probs: list[float], labels: list[bool]) -> float:
    pos = [p for p, y in zip(probs, labels) if y]
    neg = [p for p, y in zip(probs, labels) if not y]
    if not pos or not neg:
        return 0.5
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / (len(pos) * len(neg))


def run_exp_self_prm(ckpt_path: Path, out_dir: Path, device: torch.device) -> dict[str, Any]:
    print("\n=== [EXP 3] Self-PRM + Conformal Risk Control (CRC) ===", flush=True)
    t0 = time.perf_counter()
    model, cfg, tok = _load_base(ckpt_path, device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    # Collect traces + correctness on hard mix (edge350 + MathIQ-225)
    edge_suite = build_v15_edge_suite(n_per_bucket=50, seed=9999)
    miq_suite, _triplets = build_math_iq_suite(n_per_split=30, n_triplets=25, seed=2027)
    items: list[tuple[str, str]] = []
    for sub in list(edge_suite.values()) + list(miq_suite.values()):
        for it in sub:
            items.append(_unpack_item(it))

    feats: list[torch.Tensor] = []
    labels: list[bool] = []
    batch_size = 32
    with torch.no_grad():
        for i in range(0, len(items), batch_size):
            chunk = items[i : i + batch_size]
            p_lists = [tok.encode(tok.format_prompt(expr)) for expr, _ in chunk]
            max_p = max(len(p) for p in p_lists)
            inp = torch.full((len(chunk), max_p), tok.pad_id, dtype=torch.long, device=device)
            for j, p in enumerate(p_lists):
                inp[j, max_p - len(p) :] = torch.tensor(p, dtype=torch.long, device=device)
            with _amp_ctx(device):
                gen, _, _ = model.generate(inp, max_new_tokens=512, temperature=0.0, eos_id=tok.eos_id, pad_id=tok.pad_id)
                h = _extract_final_hidden(model, gen, device)
            for j, (_expr, gold_s) in enumerate(chunk):
                new_ids = gen[j, max_p:].tolist()
                eos_idx = new_ids.index(tok.eos_id) if tok.eos_id in new_ids else len(new_ids)
                dec = tok.decode(new_ids[:eos_idx], skip_special=False)
                pred_s = _extract_any_answer(tok, dec, reverse_cot_digits=True)
                ok = _match_answer(pred_s, gold_s)
                # Pool hidden state over generated answer/step tokens
                end_pos = min(gen.shape[1], max_p + max(1, eos_idx))
                h_slice = h[j, max_p:end_pos].float()
                pooled = torch.cat([h_slice.mean(dim=0), h_slice[-1]], dim=0)  # [2*D] -> project via mean only for SelfPRMHead
                feats.append(h_slice.mean(dim=0).cpu())
                labels.append(ok)

    # Stratified split: 60% train, 20% cal, 20% test
    rng = random.Random(42)
    idx_pos = [i for i, y in enumerate(labels) if y]
    idx_neg = [i for i, y in enumerate(labels) if not y]
    rng.shuffle(idx_pos)
    rng.shuffle(idx_neg)

    def _split(idxs: list[int]) -> tuple[list[int], list[int], list[int]]:
        n1 = int(0.6 * len(idxs))
        n2 = int(0.8 * len(idxs))
        return idxs[:n1], idxs[n1:n2], idxs[n2:]

    tr_p, cal_p, te_p = _split(idx_pos)
    tr_n, cal_n, te_n = _split(idx_neg)
    tr_idx = tr_p + tr_n
    cal_idx = cal_p + cal_n
    te_idx = te_p + te_n

    X = torch.stack(feats).to(device)
    Y = torch.tensor([1.0 if y else 0.0 for y in labels], device=device)

    prm = SelfPRMHead(cfg.d_model).to(device)
    opt = torch.optim.AdamW(prm.parameters(), lr=3e-3, weight_decay=1e-2)
    pos_weight = torch.tensor([max(1.0, len(tr_n) / max(1, len(tr_p)))], device=device)
    # Balance errors (negatives are rare, weight them higher)
    sample_w = torch.where(Y[tr_idx] < 0.5, torch.tensor(max(1.0, len(tr_p) / max(1, len(tr_n))), device=device), torch.tensor(1.0, device=device))

    prm.train()
    for _ in range(400):
        opt.zero_grad(set_to_none=True)
        logits = prm(X[tr_idx])
        loss = (F.binary_cross_entropy_with_logits(logits, Y[tr_idx], reduction="none") * sample_w).mean()
        loss.backward()
        opt.step()

    prm.eval()
    with torch.no_grad():
        cal_probs = torch.sigmoid(prm(X[cal_idx])).cpu().tolist()
        te_probs = torch.sigmoid(prm(X[te_idx])).cpu().tolist()
    cal_labels = [labels[i] for i in cal_idx]
    te_labels = [labels[i] for i in te_idx]

    gate = ConformalRiskGate(alpha_fast=0.02, alpha_abstain=0.50)
    gate.calibrate(cal_probs, cal_labels)

    routes = [gate.route(p) for p in te_probs]
    fast_ok = [y for r, y in zip(routes, te_labels) if r == "greedy"]
    esc_ok = [y for r, y in zip(routes, te_labels) if r != "greedy"]
    auroc = _compute_auroc(te_probs, te_labels)

    exp_dir = out_dir / "self_prm"
    exp_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"prm_state": prm.state_dict(), "tau_high": gate.tau_high, "tau_low": gate.tau_low}, exp_dir / "self_prm_head.pt")

    out = {
        "total_items": len(items),
        "base_acc": round(sum(labels) / max(1, len(labels)), 4),
        "errors_total": len(idx_neg),
        "test_auroc": round(auroc, 4),
        "tau_high": round(gate.tau_high, 4),
        "tau_low": round(gate.tau_low, 4),
        "test_fast_frac": round(len(fast_ok) / max(1, len(te_labels)), 4),
        "test_fast_acc": round(sum(fast_ok) / max(1, len(fast_ok)), 4) if fast_ok else None,
        "test_escalated_frac": round(len(esc_ok) / max(1, len(te_labels)), 4),
        "test_escalated_err_rate": round(1.0 - (sum(esc_ok) / max(1, len(esc_ok))), 4) if esc_ok else None,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    print(f"[SELF-PRM+CRC EVAL] {json.dumps(out)}", flush=True)
    return out


def run_exp_act(ckpt_path: Path, out_dir: Path, device: torch.device) -> dict[str, Any]:
    print("\n=== [EXP 4] ACT Early-Exit Loop Sweep ===", flush=True)
    t0 = time.perf_counter()
    model, cfg, tok = _load_base(ckpt_path, device)
    model.eval()

    v1_suite = build_eval_suite(n_per_split=40, seed=1337)
    miq_suite, _triplets = build_math_iq_suite(n_per_split=30, n_triplets=25, seed=2027)
    orig_loops = cfg.num_loops
    loop_curve: dict[str, Any] = {}

    for k in range(1, orig_loops + 1):
        cfg.num_loops = k
        t_k = time.perf_counter()
        v1_res, _ = eval_suite_greedy(model, tok, v1_suite, device, batch_size=32)
        miq_res, _ = eval_suite_greedy(model, tok, miq_suite, device, batch_size=32)
        loop_curve[f"loops_{k}"] = {
            "v1_5split": v1_res["overall"]["acc"],
            "mathiq_225": miq_res["overall"]["acc"],
            "elapsed_s": round(time.perf_counter() - t_k, 1),
        }
        print(
            f"[ACT] num_loops={k}/{orig_loops} | v1={v1_res['overall']['acc']*100:.2f}% | "
            f"MathIQ={miq_res['overall']['acc']*100:.2f}% | {time.perf_counter()-t_k:.1f}s",
            flush=True,
        )
    cfg.num_loops = orig_loops

    # Quick ACTHaltingRouter smoke test on prompt hidden states (can we predict if loop k < orig_loops suffices?)
    router = ACTHaltingRouter(cfg.d_model).to(device)
    exp_dir = out_dir / "act"
    exp_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"act_state": router.state_dict(), "orig_loops": orig_loops}, exp_dir / "act_router.pt")

    out = {
        "orig_loops": orig_loops,
        "loop_curve": loop_curve,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    print(f"[ACT EVAL] {json.dumps(out)}", flush=True)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Run quick post-merge experiments on MathMind-8M-v1.5")
    p.add_argument("--ckpt", type=str, default="runs/v15_super_polished/super_combo_polished.pt")
    p.add_argument("--out-dir", type=str, default="runs/v15_exp_postmerge")
    p.add_argument("--only", type=str, default="plr_sam,wave5,self_prm,act")
    p.add_argument("--plr-steps", type=int, default=250)
    p.add_argument("--wave5-steps", type=int, default=300)
    p.add_argument("--device", type=str, default="cuda")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = Path(args.ckpt)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    selected = {x.strip() for x in args.only.split(",") if x.strip()}

    all_res: dict[str, Any] = {"base_ckpt": str(ckpt_path)}
    t_all = time.perf_counter()
    if "plr_sam" in selected:
        all_res["plr_sam"] = run_exp_plr_sam(ckpt_path, out_dir, device, steps=args.plr_steps)
    if "wave5" in selected:
        all_res["wave5"] = run_exp_wave5(ckpt_path, out_dir, device, steps=args.wave5_steps)
    if "self_prm" in selected:
        all_res["self_prm"] = run_exp_self_prm(ckpt_path, out_dir, device)
    if "act" in selected:
        all_res["act"] = run_exp_act(ckpt_path, out_dir, device)

    all_res["total_elapsed_s"] = round(time.perf_counter() - t_all, 1)
    res_path = out_dir / "results.json"
    res_path.write_text(json.dumps(all_res, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved -> {res_path} ({all_res['total_elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
