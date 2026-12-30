"""Supervised Fine-Tuning (SFT) trainer for MathMind from scratch on RTX 4060 (8 GB)."""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from src.data import (
    ID_SPEC,
    STRESS_SIGNS_SPEC,
    DifficultySpec,
    build_eval_suite,
    generate_problem,
)
from src.eval_ood import evaluate_suite
from src.model import MathTransformer, ModelConfig
from src.optim import build_optimizer
from src.tokenizer import MathTokenizer


def make_sft_batch(
    rng: random.Random,
    tok: MathTokenizer,
    spec: DifficultySpec,
    batch_size: int,
    *,
    reverse_cot_digits: bool,
    scratchpad_mul: bool = False,
    scratchpad_div: bool = False,
    scratchpad_addsub: bool = False,
    replay_items: list[tuple[str, list[str], int]] | None = None,
    replay_ratio: float = 0.0,
    mix_stress_signs: float = 0.0,
    max_seq_len: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate an online batch with loss masked strictly to <step>...</eos> tokens."""
    seqs: list[list[int]] = []
    targets: list[list[int]] = []

    while len(seqs) < batch_size:
        if replay_items and replay_ratio > 0.0 and rng.random() < replay_ratio:
            expr, steps, val = rng.choice(replay_items)
        elif mix_stress_signs > 0.0 and rng.random() < mix_stress_signs:
            expr, steps, val = generate_problem(
                rng,
                STRESS_SIGNS_SPEC,
                scratchpad_mul=scratchpad_mul,
                scratchpad_div=scratchpad_div,
                scratchpad_addsub=scratchpad_addsub,
            )
        else:
            expr, steps, val = generate_problem(
                rng,
                spec,
                scratchpad_mul=scratchpad_mul,
                scratchpad_div=scratchpad_div,
                scratchpad_addsub=scratchpad_addsub,
            )
        prompt = tok.format_prompt(expr)
        full = tok.format_sample(expr, steps, val, reverse_cot_digits=reverse_cot_digits)
        prompt_ids = tok.encode(prompt)
        full_ids = tok.encode(full)
        if len(full_ids) > max_seq_len or len(full_ids) <= len(prompt_ids):
            continue

        x = full_ids[:-1]
        y = full_ids[1:]
        # Mask prompt tokens so model focuses 100% capacity on solving steps + answer.
        mask_len = len(prompt_ids) - 1
        y_masked = [-100] * mask_len + y[mask_len:]
        seqs.append(x)
        targets.append(y_masked)

    raw_max = max(len(s) for s in seqs)
    # Pad to multiple of 32 for Tensor Core alignment and zero torch.compile recompilations.
    max_len = min(max_seq_len, ((raw_max + 31) // 32) * 32)
    inp = torch.full((batch_size, max_len), tok.pad_id, dtype=torch.long)
    tgt = torch.full((batch_size, max_len), -100, dtype=torch.long)
    for i, (x, y) in enumerate(zip(seqs, targets)):
        inp[i, : len(x)] = torch.tensor(x, dtype=torch.long)
        tgt[i, : len(y)] = torch.tensor(y, dtype=torch.long)
    return inp.to(device, non_blocking=True), tgt.to(device, non_blocking=True)


def cosine_lr_scale(step: int, total_steps: int, warmup_steps: int, min_ratio: float = 0.05) -> float:
    if step < warmup_steps:
        return (step + 1) / max(1, warmup_steps)
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    progress = min(max(progress, 0.0), 1.0)
    return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * progress))


def save_checkpoint(
    path: Path,
    model: MathTransformer,
    cfg: ModelConfig,
    meta: dict[str, object],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Handle torch.compile wrapper transparently.
    raw = getattr(model, "_orig_mod", model)
    torch.save(
        {
            "model_state": raw.state_dict(),
            "model_config": cfg.to_dict(),
            "meta": meta,
        },
        path,
    )


def load_checkpoint(path: Path, device: torch.device) -> tuple[MathTransformer, ModelConfig, dict[str, object]]:
    ckpt = torch.load(path, map_location=device, weights_only=True)
    cfg = ModelConfig.from_dict(ckpt["model_config"])
    model = MathTransformer(cfg).to(device)
    model.load_state_dict(ckpt["model_state"])
    return model, cfg, dict(ckpt.get("meta", {}))


def main() -> None:
    p = argparse.ArgumentParser(description="Train MathMind SFT from scratch")
    p.add_argument("--out", type=str, default="runs/sft_best.pt")
    p.add_argument("--init-from", type=str, default="", help="Optional checkpoint path for continual SFT")
    p.add_argument("--replay-file", type=str, default="", help="Optional mined errors JSON from src.mine_errors")
    p.add_argument("--replay-ratio", type=float, default=0.35, help="Fraction of batch drawn from replay bank")
    p.add_argument("--mix-stress-signs", type=float, default=0.0, help="Fraction of online batch using stress_signs")
    p.add_argument("--scratchpad-mul", action="store_true", help="Enable canonical schoolbook mul expansion")
    p.add_argument("--scratchpad-div", action="store_true", help="Enable canonical schoolbook long-division expansion")
    p.add_argument("--scratchpad-addsub", action="store_true", help="Enable canonical carry/borrow +/- split")
    p.add_argument("--nope", action="store_true", help="Disable RoPE (NoPE + Abacus for length extrapolation)")
    p.add_argument("--yarn-scale", type=float, default=1.0, help="NTK-aware YaRN RoPE scaling factor (>1.0)")
    p.add_argument("--ema-decay", type=float, default=0.0, help="Online EMA weight decay (e.g. 0.995; 0 disables)")
    p.add_argument("--dropout", type=float, default=0.0, help="Dropout rate inside attention/MLP/residual")
    p.add_argument("--rope-max-offset", type=int, default=0, help="Random RoPE start offset during training")
    p.add_argument("--kl-coef", type=float, default=0.0, help="KL regularization to --init-from reference model")
    p.add_argument("--ans-weight", type=float, default=1.0, help="Extra CE loss weight on <ans>...<eos> tokens")
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--grad-accum", type=int, default=1, help="Gradient accumulation micro-steps per optimizer step")
    p.add_argument("--d-model", type=int, default=256)
    p.add_argument("--n-layers", type=int, default=8)
    p.add_argument("--n-heads", type=int, default=4)
    p.add_argument("--num-loops", type=int, default=1)
    p.add_argument("--max-seq-len", type=int, default=384)
    p.add_argument("--optim", choices=["muon", "adamw"], default="muon")
    p.add_argument("--lr", type=float, default=1.5e-3)
    p.add_argument("--muon-lr", type=float, default=0.02)
    p.add_argument("--wd", type=float, default=0.01)
    p.add_argument("--warmup", type=int, default=150)
    p.add_argument("--min-ops", type=int, default=ID_SPEC.min_ops)
    p.add_argument("--max-ops", type=int, default=ID_SPEC.max_ops)
    p.add_argument("--min-digits", type=int, default=ID_SPEC.min_digits)
    p.add_argument("--max-digits", type=int, default=ID_SPEC.max_digits)
    p.add_argument("--no-negative", action="store_true")
    p.add_argument("--reverse-digits", action="store_true", help="Reverse digits LSB-first inside <think> and <ans>")
    p.add_argument("--no-abacus", action="store_true")
    p.add_argument("--abacus-max-offset", type=int, default=16)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--eval-n", type=int, default=100)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--compile", action="store_true")
    args = p.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")

    tok = MathTokenizer()
    spec = DifficultySpec(
        "sft_train",
        min_ops=args.min_ops,
        max_ops=args.max_ops,
        min_digits=args.min_digits,
        max_digits=args.max_digits,
        allow_negative=not args.no_negative,
    )
    ref_model: MathTransformer | None = None
    if args.init_from:
        model, cfg, init_meta = load_checkpoint(Path(args.init_from), device)
        reverse_digits = bool(args.reverse_digits or init_meta.get("reverse_cot_digits", False))
        # Allow expanding context window and enabling dropout / random RoPE offset safely.
        if args.max_seq_len > cfg.max_seq_len:
            cfg.max_seq_len = args.max_seq_len
        if args.dropout > 0.0:
            cfg.dropout = args.dropout
            for mod in model.modules():
                if hasattr(mod, "dropout") and isinstance(mod.dropout, float):
                    mod.dropout = args.dropout
                elif isinstance(mod, torch.nn.Dropout):
                    mod.p = args.dropout
        if args.rope_max_offset > 0:
            cfg.rope_max_offset = args.rope_max_offset
        if args.kl_coef > 0.0:
            import copy

            ref_model = copy.deepcopy(model).eval()
            for param in ref_model.parameters():
                param.requires_grad_(False)
        print(
            f"Continual SFT initialized from {args.init_from} "
            f"(max_seq_len={cfg.max_seq_len}, dropout={cfg.dropout}, "
            f"rope_offset={cfg.rope_max_offset}, kl_coef={args.kl_coef})",
            flush=True,
        )
    else:
        reverse_digits = bool(args.reverse_digits)
        cfg = ModelConfig(
            vocab_size=tok.vocab_size,
            d_model=args.d_model,
            n_layers=args.n_layers,
            n_heads=args.n_heads,
            num_loops=args.num_loops,
            max_seq_len=args.max_seq_len,
            dropout=args.dropout,
            rope_max_offset=args.rope_max_offset,
            use_nope=args.nope,
            yarn_scale=args.yarn_scale,
            use_abacus=not args.no_abacus,
            abacus_max_offset=args.abacus_max_offset,
            digit_token_ids=tuple(sorted(tok.digit_ids)),
            pad_id=tok.pad_id,
            eos_id=tok.eos_id,
        )
        model = MathTransformer(cfg).to(device)

    replay_items: list[tuple[str, list[str], int]] = []
    if args.replay_file:
        raw_replay = json.loads(Path(args.replay_file).read_text(encoding="utf-8"))
        for it in raw_replay.get("items", []):
            replay_items.append((str(it["expr"]), list(it["steps"]), int(it["answer"])))
        print(f"Loaded {len(replay_items)} mined error examples from {args.replay_file}", flush=True)

    print(
        f"device={device} bf16={use_bf16} params={model.num_parameters():,} "
        f"(non_emb={model.num_parameters(non_embedding=True):,}) "
        f"abacus={cfg.use_abacus} rev_digits={reverse_digits} "
        f"mul={args.scratchpad_mul} div={args.scratchpad_div} addsub={args.scratchpad_addsub} "
        f"nope={cfg.use_nope} yarn={cfg.yarn_scale} ema={args.ema_decay} "
        f"optim={args.optim} loops={cfg.num_loops}"
    )

    train_model = torch.compile(model, dynamic=True) if args.compile else model
    opt = build_optimizer(model, kind=args.optim, lr=args.lr, muon_lr=args.muon_lr, weight_decay=args.wd)
    base_lrs = opt.get_base_lrs()

    ema_shadow: dict[str, torch.Tensor] | None = None
    if args.ema_decay > 0.0:
        ema_shadow = {
            k: v.detach().float().clone()
            for k, v in model.state_dict().items()
            if v.is_floating_point()
        }

    eval_suite = build_eval_suite(
        n_per_split=args.eval_n,
        seed=1234,
        scratchpad_mul=args.scratchpad_mul,
        scratchpad_div=args.scratchpad_div,
        scratchpad_addsub=args.scratchpad_addsub,
    )
    rng = random.Random(args.seed)
    out_path = Path(args.out)
    best_score = -1.0
    t0 = time.perf_counter()
    loss_acc = 0.0

    for step in range(1, args.steps + 1):
        scale = cosine_lr_scale(step - 1, args.steps, args.warmup)
        opt.set_lr_scale(scale, base_lrs)

        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(max(1, args.grad_accum)):
            x, y = make_sft_batch(
                rng,
                tok,
                spec,
                args.batch_size,
                reverse_cot_digits=reverse_digits,
                scratchpad_mul=args.scratchpad_mul,
                scratchpad_div=args.scratchpad_div,
                scratchpad_addsub=args.scratchpad_addsub,
                replay_items=replay_items,
                replay_ratio=args.replay_ratio if replay_items else 0.0,
                mix_stress_signs=args.mix_stress_signs,
                max_seq_len=cfg.max_seq_len,
                device=device,
            )

            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                logits, _, _ = train_model(x)
                if args.ans_weight != 1.0:
                    per_tok = F.cross_entropy(
                        logits.reshape(-1, logits.shape[-1]),
                        y.reshape(-1),
                        ignore_index=-100,
                        reduction="none",
                    ).view_as(y)
                    # Upweight tokens strictly from </think> onward (covers <ans> and final digits + <eos>).
                    after_think = (torch.cumsum((x == tok.end_think_id).long(), dim=1) > 0)
                    w = torch.where(after_think, torch.full_like(per_tok, args.ans_weight), torch.ones_like(per_tok))
                    valid = (y != -100).to(per_tok.dtype)
                    ce_loss = (per_tok * w * valid).sum() / (w * valid).sum().clamp_min(1.0)
                else:
                    ce_loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1), ignore_index=-100)
                loss = ce_loss
                if ref_model is not None and args.kl_coef > 0.0:
                    with torch.no_grad():
                        ref_logits, _, _ = ref_model(x)
                    mask = y != -100
                    if mask.any():
                        log_p = F.log_softmax(logits[mask].float(), dim=-1)
                        ref_p = F.softmax(ref_logits[mask].float(), dim=-1)
                        kl = F.kl_div(log_p, ref_p, reduction="batchmean")
                        loss = ce_loss + args.kl_coef * kl
            (loss / max(1, args.grad_accum)).backward()
            step_loss += float(loss.item()) / max(1, args.grad_accum)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if ema_shadow is not None:
            decay = args.ema_decay
            with torch.no_grad():
                for k, v in model.state_dict().items():
                    if k in ema_shadow:
                        ema_shadow[k].lerp_(v.detach().float(), 1.0 - decay)

        loss_acc += step_loss
        if step % args.log_every == 0 or step == 1:
            dt = time.perf_counter() - t0
            denom = 1 if step == 1 else args.log_every
            avg_loss = loss_acc / denom
            loss_acc = 0.0
            print(f"[step {step:5d}/{args.steps}] loss={avg_loss:.4f} lr_scale={scale:.3f} elapsed={dt:.1f}s", flush=True)

        if step % args.eval_every == 0 or step == args.steps:
            eval_max_tok = 768 if (args.scratchpad_mul or args.scratchpad_div or args.scratchpad_addsub) else 320
            raw_backup: dict[str, torch.Tensor] | None = None
            if ema_shadow is not None:
                raw_backup = {k: v.detach().clone() for k, v in model.state_dict().items() if k in ema_shadow}
                with torch.no_grad():
                    cur_sd = model.state_dict()
                    for k, ema_t in ema_shadow.items():
                        cur_sd[k].copy_(ema_t.to(cur_sd[k].dtype))
            metrics = evaluate_suite(
                model,
                tok,
                eval_suite,
                device=device,
                reverse_cot_digits=reverse_digits,
                scratchpad_mul=args.scratchpad_mul,
                scratchpad_div=args.scratchpad_div,
                scratchpad_addsub=args.scratchpad_addsub,
                max_new_tokens=eval_max_tok,
                batch_size=64,
            )
            id_em = metrics["id"]["exact_match"]
            ood_keys = tuple(k for k in ("ood_digits", "ood_ops", "ood_both", "ood_long") if k in metrics)
            ood_mean = sum(metrics[k]["exact_match"] for k in ood_keys) / max(1, len(ood_keys))
            score = 0.25 * id_em + 0.75 * ood_mean
            summary = " | ".join(
                f"{k}: ans={v['answer_acc']*100:.1f}% em={v['exact_match']*100:.1f}% step={v['step_valid']*100:.1f}%"
                for k, v in metrics.items()
            )
            tag = " [EMA]" if ema_shadow is not None else ""
            print(f"  EVAL{tag} {summary}", flush=True)
            meta = {
                "stage": "sft",
                "step": step,
                "reverse_cot_digits": reverse_digits,
                "scratchpad_mul": args.scratchpad_mul,
                "scratchpad_div": args.scratchpad_div,
                "scratchpad_addsub": args.scratchpad_addsub,
                "use_nope": cfg.use_nope,
                "yarn_scale": cfg.yarn_scale,
                "ema_decay": args.ema_decay,
                "init_from": args.init_from,
                "replay_file": args.replay_file,
                "optim": args.optim,
                "metrics": metrics,
                "score": score,
            }
            save_checkpoint(out_path.with_name(out_path.stem + "_last.pt"), model, cfg, meta)
            if score > best_score:
                best_score = score
                save_checkpoint(out_path, model, cfg, meta)
                (out_path.with_suffix(".json")).write_text(json.dumps(meta, indent=2), encoding="utf-8")
                print(f"  -> saved best checkpoint to {out_path} (score={score:.4f})", flush=True)
            if raw_backup is not None:
                with torch.no_grad():
                    cur_sd = model.state_dict()
                    for k, orig_t in raw_backup.items():
                        cur_sd[k].copy_(orig_t)


if __name__ == "__main__":
    main()
