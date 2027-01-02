"""Full-FT BF16 + Fixed-Length Sequence Packing trainer for `Translator v3` (`Qwen3-1.7B`) on Kaggle `TPU v5e-8`.

Why this works cleanly on Kaggle `TPU v5e-8` (8x 16 GB HBM = 128 GB total):
- Fixed `seq_len=1024` sequence packing + `drop_last=True` -> static XLA graph, compiles ONCE.
- `Adafactor` (factored moments, ~0.3 GB state) + BF16 weights (`3.4 GB`) + gradient checkpointing
  -> fits comfortably inside each v5e chip's 16 GB HBM (~6.5 GB used, zero OOM, no fragile FSDP).
- `xmp.spawn` across all 8 TPU cores (`per_core_bs=4`, `grad_accum=1` -> `32,768` packed tokens/step).
- Also supports `--backend cuda` for local smoke tests on RTX 4060.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import random
import time
from typing import Any

import torch
from torch.utils.data import DataLoader, Dataset, DistributedSampler
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.optimization import Adafactor

from src.translator_eval import SYSTEM_PROMPT


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for ln in f:
            if ln.strip():
                rows.append(json.loads(ln))
    return rows


def build_target_text(row: dict[str, Any]) -> str:
    plan = (row.get("plan_text") or "").strip()
    ir = (row.get("ir_text") or "").strip()
    return f"{plan}\n{ir}" if plan else ir


def pack_samples(
    rows: list[dict[str, Any]],
    tokenizer: Any,
    *,
    seq_len: int = 1024,
    seed: int = 42,
) -> list[dict[str, list[int]]]:
    """Tokenize with completion-only labels (-100 on prompt) and greedily pack into fixed `seq_len` blocks."""
    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_id

    tokenized: list[tuple[list[int], list[int]]] = []
    for r in rows:
        target = build_target_text(r)
        if not target:
            continue
        msgs = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": r["question"]},
        ]
        try:
            prompt_str = tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            prompt_str = tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True
            )
        p_ids = tokenizer.encode(prompt_str, add_special_tokens=False)
        t_ids = tokenizer.encode(target, add_special_tokens=False)
        if eos_id is not None and (not t_ids or t_ids[-1] != eos_id):
            t_ids = [*t_ids, eos_id]

        full_ids = (p_ids + t_ids)[:seq_len]
        full_labels = ([-100] * len(p_ids) + t_ids)[:seq_len]
        if all(x == -100 for x in full_labels):
            continue
        tokenized.append((full_ids, full_labels))

    rng = random.Random(seed)
    rng.shuffle(tokenized)

    packed: list[dict[str, list[int]]] = []
    cur_ids: list[int] = []
    cur_labels: list[int] = []
    cur_pos: list[int] = []

    def _flush() -> None:
        nonlocal cur_ids, cur_labels, cur_pos
        if not cur_ids:
            return
        pad_n = seq_len - len(cur_ids)
        packed.append(
            {
                "input_ids": cur_ids + [pad_id] * pad_n,
                "attention_mask": [1] * len(cur_ids) + [0] * pad_n,
                "labels": cur_labels + [-100] * pad_n,
                "position_ids": cur_pos + [0] * pad_n,
            }
        )
        cur_ids, cur_labels, cur_pos = [], [], []

    for ids, labels in tokenized:
        if len(cur_ids) + len(ids) > seq_len:
            _flush()
        cur_ids.extend(ids)
        cur_labels.extend(labels)
        cur_pos.extend(range(len(ids)))
        if len(cur_ids) == seq_len:
            _flush()
    _flush()
    return packed


class PackedSFTDataset(Dataset):
    def __init__(self, blocks: list[dict[str, list[int]]]) -> None:
        self.blocks = blocks

    def __len__(self) -> int:
        return len(self.blocks)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        b = self.blocks[idx]
        return {
            "input_ids": torch.tensor(b["input_ids"], dtype=torch.long),
            "attention_mask": torch.tensor(b["attention_mask"], dtype=torch.long),
            "labels": torch.tensor(b["labels"], dtype=torch.long),
            "position_ids": torch.tensor(b["position_ids"], dtype=torch.long),
        }


def build_training_rows(
    distill_paths: list[Path],
    synth_path: Path | None,
    *,
    ru_upsample: int = 2,
    synth_max: int = 6000,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []
    by_source: Counter[str] = Counter()
    by_lang: Counter[str] = Counter()

    for p in distill_paths:
        if not p.exists():
            continue
        for r in load_jsonl(p):
            lang = r.get("lang", "en")
            reps = ru_upsample if lang == "ru" else 1
            for _ in range(reps):
                rows.append(r)
                by_source[str(r.get("source", p.name))] += 1
                by_lang[str(lang)] += 1

    if synth_path and synth_path.exists() and synth_max > 0:
        synth_rows = load_jsonl(synth_path)
        rng.shuffle(synth_rows)
        for r in synth_rows[:synth_max]:
            rows.append(r)
            by_source["hf_ir_v02_synth"] += 1
            by_lang[str(r.get("lang", "en"))] += 1

    rng.shuffle(rows)
    stats = {
        "total_rows": len(rows),
        "by_lang": dict(by_lang),
        "by_source": dict(by_source),
    }
    return rows, stats


def _train_worker(index: int, args: argparse.Namespace, packed_blocks: list[dict[str, list[int]]]) -> None:
    is_tpu = args.backend == "tpu"
    if is_tpu:
        import torch_xla.core.xla_model as xm
        import torch_xla.distributed.parallel_loader as pl
        import torch_xla.runtime as xr

        device = xm.xla_device()
        rank = xr.global_ordinal()
        world_size = xr.world_size()
        is_master = xm.is_master_ordinal()
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        rank = 0
        world_size = 1
        is_master = True

    torch.manual_seed(args.seed + rank)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        torch_dtype=torch.bfloat16,
    ).to(device)
    model.config.use_cache = False
    model.gradient_checkpointing_enable()

    ds = PackedSFTDataset(packed_blocks)
    sampler = (
        DistributedSampler(ds, num_replicas=world_size, rank=rank, shuffle=True, seed=args.seed)
        if world_size > 1
        else None
    )
    loader = DataLoader(
        ds,
        batch_size=args.per_core_bs,
        sampler=sampler,
        shuffle=(sampler is None),
        drop_last=True,
        num_workers=2,
    )

    optimizer = Adafactor(
        model.parameters(),
        lr=args.lr,
        scale_parameter=False,
        relative_step=False,
        warmup_init=False,
        weight_decay=0.01,
    )

    steps_per_epoch = max(1, len(loader) // args.grad_accum)
    total_opt_steps = max(1, steps_per_epoch * args.epochs)
    warmup_steps = max(1, int(0.05 * total_opt_steps))

    def _lr_mult(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = (step - warmup_steps) / max(1, total_opt_steps - warmup_steps)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))

    if is_master:
        print(
            f"[Translator v3 {args.backend.upper()}] world={world_size} blocks={len(ds)} "
            f"per_core_bs={args.per_core_bs} grad_accum={args.grad_accum} "
            f"total_opt_steps={total_opt_steps} seq_len={args.seq_len}",
            flush=True,
        )

    opt_step = 0
    t0 = time.perf_counter()
    model.train()
    optimizer.zero_grad(set_to_none=True)

    for epoch in range(1, args.epochs + 1):
        if sampler is not None:
            sampler.set_epoch(epoch)
        ep_loss = 0.0
        ep_steps = 0

        iter_loader = pl.MpDeviceLoader(loader, device) if is_tpu else loader
        for step_idx, batch in enumerate(iter_loader, start=1):
            if not is_tpu:
                batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            out = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                position_ids=batch["position_ids"],
                labels=batch["labels"],
            )
            loss = out.loss / args.grad_accum
            loss.backward()
            ep_loss += float(out.loss.detach().cpu().item())
            ep_steps += 1

            if step_idx % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                cur_lr = args.lr * _lr_mult(opt_step)
                for pg in optimizer.param_groups:
                    pg["lr"] = cur_lr
                if is_tpu:
                    xm.optimizer_step(optimizer)
                else:
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1

                if is_master and (opt_step % args.log_every == 0 or opt_step == 1):
                    dt = time.perf_counter() - t0
                    print(
                        f"ep={epoch}/{args.epochs} step={opt_step}/{total_opt_steps} "
                        f"loss={ep_loss / max(1, ep_steps):.4f} lr={cur_lr:.2e} elapsed={dt:.1f}s",
                        flush=True,
                    )

        if is_master:
            print(
                f"[Epoch {epoch} done] mean_loss={ep_loss / max(1, ep_steps):.4f} "
                f"elapsed={time.perf_counter() - t0:.1f}s",
                flush=True,
            )

    save_dir = Path(args.save_dir)
    if is_tpu:
        xm.rendezvous("before_save")
        if is_master:
            save_dir.mkdir(parents=True, exist_ok=True)
            model_cpu = model.to("cpu")
            model_cpu.save_pretrained(save_dir, safe_serialization=True)
            tokenizer.save_pretrained(save_dir)
            print(f"[Saved TPU checkpoint] {save_dir}", flush=True)
        xm.rendezvous("after_save")
    else:
        save_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(save_dir, safe_serialization=True)
        tokenizer.save_pretrained(save_dir)
        print(f"[Saved {args.backend} checkpoint] {save_dir}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["tpu", "cuda"], default="tpu")
    ap.add_argument("--model-name", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--distill-files", nargs="+", required=True)
    ap.add_argument("--synth-file", default="")
    ap.add_argument("--ru-upsample", type=int, default=2)
    ap.add_argument("--synth-max", type=int, default=6000)
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--per-core-bs", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--save-dir", default="/kaggle/working/translator_v3_qwen3_1_7b")
    args = ap.parse_args()

    rows, stats = build_training_rows(
        [Path(p) for p in args.distill_files],
        Path(args.synth_file) if args.synth_file else None,
        ru_upsample=args.ru_upsample,
        synth_max=args.synth_max,
        seed=args.seed,
    )
    print(f"[Data] {json.dumps(stats, ensure_ascii=False)}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    packed_blocks = pack_samples(rows, tokenizer, seq_len=args.seq_len, seed=args.seed)
    print(
        f"[Packing] {len(rows)} samples -> {len(packed_blocks)} fixed blocks of seq_len={args.seq_len}",
        flush=True,
    )

    if args.backend == "tpu":
        import torch_xla.distributed.xla_multiprocessing as xmp

        os.environ.setdefault("XLA_USE_BF16", "1")
        xmp.spawn(_train_worker, args=(args, packed_blocks))
    else:
        _train_worker(0, args, packed_blocks)


if __name__ == "__main__":
    main()
