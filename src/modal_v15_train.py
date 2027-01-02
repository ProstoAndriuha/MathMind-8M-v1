"""Train MathMind-8M-v1.5 MVP Stage A on Modal H100.

Architecture:
  - MathTransformer (10L x 2 loops, d=256, 4H, NoPE, Abacus, QK-Norm, weight tying)
  - MathTokenizerV15 (73 tokens, atomic t0..t31, single-digit LSB-first)
  - Explicit r < d -> 0 long-division scratchpad
  - Guaranteed batch quotas across standard + 4 edge-case buckets + zero_quotient_div

Outputs:
  - Saves best checkpoint to `/vol/mathmind_8m_v15_stage_a.pt` on Modal Volume `mathmind-translator-vol`
  - Prints per-bucket accuracy on 250 edge-case + 100 standard = 350 held-out problems
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import random
import time
from typing import Any

import modal


app = modal.App("mathmind-v15-stage-a")
vol = modal.Volume.from_name("mathmind-translator-vol", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch>=2.5.0")
    .env({"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    .add_local_python_source("src")
)

BUCKET_QUOTAS_A1: list[tuple[str, float]] = [
    ("standard", 0.42),
    ("leading_zero_ghosting", 0.18),
    ("sign_binding", 0.10),
    ("high_live_range", 0.10),
    ("asymmetric_alignment", 0.10),
    ("zero_quotient_div", 0.10),
]

BUCKET_QUOTAS_A2: list[tuple[str, float]] = [
    ("ast_general", 0.36),
    ("ast_stress_signs", 0.12),
    ("ast_hard_long", 0.12),
    ("ast_hard_digits", 0.12),
    ("logic_laws", 0.08),
    ("sign_binding", 0.04),
    ("high_live_range", 0.04),
    ("asymmetric_alignment", 0.04),
    ("leading_zero_ghosting", 0.04),
    ("zero_quotient_div", 0.04),
]

BUCKET_QUOTAS_B: list[tuple[str, float]] = [
    ("ast_general", 0.22),
    ("rational_fractions", 0.20),
    ("ast_hard_long_b", 0.14),
    ("leading_zero_ghosting", 0.12),
    ("round_hundreds_percent", 0.08),
    ("ast_hard_digits", 0.08),
    ("ast_stress_signs", 0.06),
    ("logic_laws", 0.04),
    ("sign_binding", 0.02),
    ("high_live_range", 0.02),
    ("asymmetric_alignment", 0.01),
    ("zero_quotient_div", 0.01),
]

BUCKET_QUOTAS_B_PLUS: list[tuple[str, float]] = [
    ("gsm8k_core_fix", 0.22),
    ("ast_general", 0.16),
    ("rational_fractions", 0.15),
    ("ast_hard_long_b", 0.12),
    ("leading_zero_ghosting", 0.10),
    ("ast_hard_digits", 0.08),
    ("round_hundreds_percent", 0.06),
    ("ast_stress_signs", 0.05),
    ("logic_laws", 0.02),
    ("sign_binding", 0.01),
    ("high_live_range", 0.01),
    ("asymmetric_alignment", 0.01),
    ("zero_quotient_div", 0.01),
]


def _cosine_lr_scale(step: int, total_steps: int, warmup_steps: int, min_ratio: float = 0.05) -> float:
    if step < warmup_steps:
        return (step + 1) / max(1, warmup_steps)
    progress = min(max((step - warmup_steps) / max(1, total_steps - warmup_steps), 0.0), 1.0)
    return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * progress))


def _make_batch(
    rng: random.Random,
    tok: Any,
    batch_size: int,
    max_seq_len: int,
    device: Any,
    *,
    curriculum: str = "a1",
) -> tuple[Any, Any]:
    import torch
    from src.v15_ssa import sample_v15_a2_trace, sample_v15_b_trace, sample_v15_train_trace

    if curriculum == "b_plus":
        quotas = BUCKET_QUOTAS_B_PLUS
        sampler = sample_v15_b_trace
    elif curriculum == "b":
        quotas = BUCKET_QUOTAS_B
        sampler = sample_v15_b_trace
    elif curriculum == "a2":
        quotas = BUCKET_QUOTAS_A2
        sampler = sample_v15_a2_trace
    else:
        quotas = BUCKET_QUOTAS_A1
        sampler = sample_v15_train_trace

    # Guaranteed integer quotas per batch.
    counts: list[tuple[str, int]] = []
    assigned = 0
    for name, frac in quotas:
        c = max(1, int(round(batch_size * frac)))
        counts.append((name, c))
        assigned += c
    # Adjust first bucket so total equals batch_size exactly.
    counts[0] = (counts[0][0], max(1, counts[0][1] + (batch_size - assigned)))

    seqs: list[list[int]] = []
    targets: list[list[int]] = []
    for bucket, n_items in counts:
        got = 0
        tries = 0
        while got < n_items:
            tries += 1
            if tries > n_items * 20:
                bucket = "ast_general" if curriculum in ("a2", "b") else "standard"
            try:
                trace = sampler(rng, bucket)
            except Exception:
                continue
            prompt = tok.format_prompt(trace.expr)
            full = tok.format_sample(trace.expr, trace.steps, trace.answer, reverse_cot_digits=True)
            prompt_ids = tok.encode(prompt)
            full_ids = tok.encode(full)
            if len(full_ids) > max_seq_len or len(full_ids) <= len(prompt_ids):
                continue
            x = full_ids[:-1]
            y = full_ids[1:]
            mask_len = len(prompt_ids) - 1
            y_masked = [-100] * mask_len + y[mask_len:]
            seqs.append(x)
            targets.append(y_masked)
            got += 1

    raw_max = max(len(s) for s in seqs)
    max_len = min(max_seq_len, ((raw_max + 31) // 32) * 32)
    inp = torch.full((len(seqs), max_len), tok.pad_id, dtype=torch.long)
    tgt = torch.full((len(seqs), max_len), -100, dtype=torch.long)
    for i, (x, y) in enumerate(zip(seqs, targets)):
        inp[i, : len(x)] = torch.tensor(x, dtype=torch.long)
        tgt[i, : len(y)] = torch.tensor(y, dtype=torch.long)
    return inp.to(device, non_blocking=True), tgt.to(device, non_blocking=True)


def _eval_suite(
    model: Any,
    tok: Any,
    suite: dict[str, list[Any]],
    device: Any,
    *,
    max_new_tokens: int = 384,
    batch_size: int = 50,
) -> dict[str, Any]:
    import torch

    model.eval()
    results: dict[str, Any] = {}
    total_ok = 0
    total_n = 0

    with torch.no_grad():
        for bucket, traces in suite.items():
            ok = 0
            n = len(traces)
            for i in range(0, n, batch_size):
                chunk = traces[i : i + batch_size]
                prompt_id_lists = [tok.encode(tok.format_prompt(t.expr)) for t in chunk]
                max_p = max(len(p) for p in prompt_id_lists)
                inp = torch.full((len(chunk), max_p), tok.pad_id, dtype=torch.long, device=device)
                # Left-pad for batched greedy generation
                for j, p in enumerate(prompt_id_lists):
                    inp[j, max_p - len(p) :] = torch.tensor(p, dtype=torch.long, device=device)

                gen, _, _ = model.generate(
                    inp,
                    max_new_tokens=max_new_tokens,
                    temperature=0.0,
                    eos_id=tok.eos_id,
                    pad_id=tok.pad_id,
                )
                for j, t in enumerate(chunk):
                    new_ids = gen[j, max_p:].tolist()
                    if tok.eos_id in new_ids:
                        new_ids = new_ids[: new_ids.index(tok.eos_id)]
                    decoded = tok.decode(new_ids, skip_special=False)
                    if isinstance(t.answer, str):
                        from fractions import Fraction

                        pred_q = tok.extract_rational_answer(decoded, reverse_cot_digits=True)
                        if pred_q is not None and pred_q == Fraction(t.answer):
                            ok += 1
                    else:
                        pred = tok.extract_answer(decoded, reverse_cot_digits=True)
                        if pred == t.answer:
                            ok += 1
            acc = ok / max(1, n)
            results[bucket] = {"ok": ok, "n": n, "acc": round(acc, 4)}
            total_ok += ok
            total_n += n

    results["overall"] = {"ok": total_ok, "n": total_n, "acc": round(total_ok / max(1, total_n), 4)}
    model.train()
    return results


@app.function(
    image=image,
    gpu="H100",
    timeout=3600,
    volumes={"/vol": vol},
)
def train_v15_remote(
    steps: int = 3500,
    batch_size: int = 128,
    lr: float = 8e-4,
    warmup_steps: int = 150,
    eval_every: int = 500,
    max_seq_len: int = 512,
    seed: int = 42,
    curriculum: str = "a1",
    init_from: str = "",
    save_name: str = "mathmind_8m_v15_stage_a.pt",
) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F
    from src.data import build_eval_suite
    from src.model import MathTransformer, ModelConfig
    from src.v15_ssa import (
        MathTokenizerV15,
        SSATrace,
        build_v15_edge_suite,
        build_v15_stage_b_suite,
        build_v15_standard_suite,
    )

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    rng = random.Random(seed)
    device = torch.device("cuda")

    tok = MathTokenizerV15()
    cfg = ModelConfig(
        vocab_size=tok.vocab_size,
        d_model=256,
        n_layers=10,
        n_heads=4,
        num_loops=2,
        max_seq_len=max_seq_len,
        dropout=0.0,
        use_nope=True,
        use_abacus=True,
        abacus_max_pos=128,
        abacus_max_offset=32,
        qk_norm=True,
        digit_token_ids=tuple(sorted(tok.digit_ids)),
        pad_id=tok.pad_id,
        eos_id=tok.eos_id,
    )

    model = MathTransformer(cfg).to(device)
    if init_from:
        init_path = Path(init_from)
        ckpt = torch.load(init_path, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model_state"])
        print(f"Loaded initial weights from {init_path}", flush=True)
    n_params = model.num_parameters()
    print(f"MathMind-8M-v1.5 Stage A | params={n_params:,} | vocab={tok.vocab_size} | loops={cfg.num_loops}")

    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.05, fused=True)

    # Held-out suites (distinct seed from training)
    eval_suite = build_v15_edge_suite(n_per_bucket=50, seed=9999)
    eval_suite["standard"] = build_v15_standard_suite(n=100, seed=9999)
    v1_eval_suite: dict[str, list[Any]] = {}
    stage_b_suite: dict[str, list[Any]] = {}
    if curriculum in ("a2", "b", "b_plus"):
        raw_v1 = build_eval_suite(n_per_split=40, seed=1234)
        for sname, items in raw_v1.items():
            v1_eval_suite[f"v1_{sname}"] = [
                SSATrace(expr=e, steps=[], answer=a, num_regs=0) for e, _, a in items
            ]
    if curriculum in ("b", "b_plus"):
        stage_b_suite = build_v15_stage_b_suite(n_per_bucket=50, seed=9001)

    save_path = Path("/vol") / save_name
    best_acc = -1.0
    best_eval: dict[str, Any] = {}
    t0 = time.perf_counter()

    model.train()
    running_loss = 0.0
    log_every = 100

    for step in range(1, steps + 1):
        scale = _cosine_lr_scale(step - 1, steps, warmup_steps)
        for pg in opt.param_groups:
            pg["lr"] = lr * scale

        inp, tgt = _make_batch(rng, tok, batch_size, max_seq_len, device, curriculum=curriculum)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits, _, _ = model(inp)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), tgt.view(-1), ignore_index=-100)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        running_loss += float(loss.item())
        if step % log_every == 0 or step == 1:
            avg_loss = running_loss / (log_every if step % log_every == 0 else 1)
            elapsed = time.perf_counter() - t0
            print(f"[step {step:4d}/{steps}] loss={avg_loss:.4f} lr={lr * scale:.2e} elapsed={elapsed:.1f}s")
            if step % log_every == 0:
                running_loss = 0.0

        if step % eval_every == 0 or step == steps:
            res = _eval_suite(model, tok, eval_suite, device, max_new_tokens=512, batch_size=50)
            ov = res["overall"]["acc"]
            parts = " | ".join(f"{k}={v['acc']*100:.1f}%" for k, v in res.items() if k != "overall")
            print(f"[EVAL step {step}] edge350={ov*100:.1f}% ({res['overall']['ok']}/{res['overall']['n']}) | {parts}")
            score = ov
            if v1_eval_suite:
                v1_res = _eval_suite(model, tok, v1_eval_suite, device, max_new_tokens=640, batch_size=40)
                v1_ov = v1_res["overall"]["acc"]
                v1_parts = " | ".join(f"{k}={v['acc']*100:.1f}%" for k, v in v1_res.items() if k != "overall")
                print(f"[EVAL-V1 step {step}] v1_5split={v1_ov*100:.1f}% ({v1_res['overall']['ok']}/{v1_res['overall']['n']}) | {v1_parts}")
                res["v1_5split"] = v1_res
                score = 0.5 * ov + 0.5 * v1_ov
            if stage_b_suite:
                sb_res = _eval_suite(model, tok, stage_b_suite, device, max_new_tokens=640, batch_size=50)
                sb_ov = sb_res["overall"]["acc"]
                sb_parts = " | ".join(f"{k}={v['acc']*100:.1f}%" for k, v in sb_res.items() if k != "overall")
                print(f"[EVAL-SB step {step}] stage_b100={sb_ov*100:.1f}% ({sb_res['overall']['ok']}/{sb_res['overall']['n']}) | {sb_parts}")
                res["stage_b100"] = sb_res
                score = (ov + res["v1_5split"]["overall"]["acc"] + sb_ov) / 3.0
            if score >= best_acc:
                best_acc = score
                best_eval = {"step": step, "score": round(score, 4), **res}
                torch.save(
                    {
                        "model_state": model.state_dict(),
                        "model_config": cfg.to_dict(),
                        "meta": {
                            "stage": f"v1.5_{curriculum}",
                            "step": step,
                            "params": n_params,
                            "best_eval": best_eval,
                        },
                    },
                    save_path,
                )
                vol.commit()
                print(f"  -> Saved best checkpoint to {save_path} (score={score*100:.1f}%)")

    summary = {
        "params": n_params,
        "steps": steps,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "save_path": str(save_path),
        "best_eval": best_eval,
    }
    Path("/vol/mathmind_8m_v15_stage_a_eval.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    vol.commit()
    return summary


@app.local_entrypoint()
def main(
    steps: int = 3500,
    batch_size: int = 128,
    lr: float = 8e-4,
    eval_every: int = 500,
    max_seq_len: int = 512,
    curriculum: str = "a1",
    init_from: str = "",
    save_name: str = "mathmind_8m_v15_stage_a.pt",
    seed: int = 42,
    out_json: str = "runs/v15_stage_a_eval.json",
) -> None:
    res = train_v15_remote.remote(
        steps=steps,
        batch_size=batch_size,
        lr=lr,
        eval_every=eval_every,
        max_seq_len=max_seq_len,
        curriculum=curriculum,
        init_from=init_from,
        save_name=save_name,
        seed=seed,
    )
    out_path = Path(out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))
