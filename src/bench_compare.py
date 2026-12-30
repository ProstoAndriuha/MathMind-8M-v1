"""Unified fair benchmark: MathMind-8M-v1 vs open-weight math & reasoning SLMs/LLMs.

Supports two suites:
  1. standard — 5-split arithmetic generalization (id / ood_digits / ood_ops / ood_both / ood_long, n=40/split)
  2. math_iq  — 6-split cognitive MathIQ-Bench (carry_domino / deep_nesting / zero_quotient_div /
                precedence_chains / cancellation_invariants / equiv_consistency + 3/3 structural invariance)

Fairness guarantees:
  - Reasoning/thinking models use recommended sampling (temp=0.6, top_p=0.95, top_k=20, fixed seed)
    to avoid greedy infinite repetition loops, with two-pass adaptive budget (2048 -> 8192 tokens).
  - Non-thinking math/instruct models get 1024 -> 2048 tokens (never choked at 256).
  - Arithmetic-SLM-32M meta-device non-persistent buffer bug (transformers 5.x) is patched cleanly
    and evaluated with its official '/no think' prompt format.
  - Answer extraction parses post-</think> output first to avoid picking scratch numbers from thinking.
"""

from __future__ import annotations

import argparse
import gc
import json
import re
import time
from dataclasses import dataclass
from pathlib import Path

import torch

from src.bench_math_iq import build_math_iq_suite
from src.data import build_eval_suite
from src.tokenizer import MathTokenizer
from src.train_sft import load_checkpoint

_BOXED_RE = re.compile(r"\\boxed\{\s*(?:\\text\{)?\s*([+-]?\d[\d,]*)\s*\}?\s*\}")
_HASH_RE = re.compile(r"####\s*([+-]?\d[\d,]*)")
_INT_RE = re.compile(r"(?<![A-Za-z0-9_])(-?\d[\d,]*)(?![A-Za-z0-9_])")
_EQ_RE = re.compile(r"=\s*([+-]?\d[\d,]*)")


def _parse_int_token(s: str) -> int | None:
    cleaned = s.replace(",", "").strip()
    try:
        return int(cleaned)
    except ValueError:
        return None


def _extract_from_segment(seg: str) -> int | None:
    if not seg:
        return None
    for pat in (_BOXED_RE, _HASH_RE):
        matches = pat.findall(seg)
        if matches:
            val = _parse_int_token(matches[-1])
            if val is not None:
                return val
    eq_matches = _EQ_RE.findall(seg)
    if eq_matches:
        val = _parse_int_token(eq_matches[-1])
        if val is not None:
            return val
    ints = _INT_RE.findall(seg)
    if ints:
        return _parse_int_token(ints[-1])
    return None


def extract_answer_int(text: str, *, mode: str = "chat") -> int | None:
    """Extract final integer prediction robustly, prioritizing post-</think> final response."""
    if not text:
        return None
    if mode == "arith_slm":
        # Official /no think output: '<expr> = <ans>' on first line.
        first_line = text.strip().splitlines()[0] if text.strip() else ""
        if "=" in first_line:
            rhs = first_line.rsplit("=", 1)[-1]
            m = _INT_RE.search(rhs)
            if m:
                return _parse_int_token(m.group(1))
        m = _INT_RE.search(first_line)
        return _parse_int_token(m.group(1)) if m else None

    if "</think>" in text:
        after_think = text.rsplit("</think>", 1)[-1].strip()
        ans = _extract_from_segment(after_think)
        if ans is not None:
            return ans

    return _extract_from_segment(text)


def is_repetition_loop(text: str) -> bool:
    """Detect degenerate tail repetition loops so Pass 2 does not waste tokens repeating garbage."""
    tail = text[-800:]
    if len(tail) < 160:
        return False
    for unit_len in (12, 18, 28, 44, 64):
        unit = tail[-unit_len:]
        if len(unit.strip()) >= 5 and tail.count(unit) >= 4:
            return True
    return False


def _token_ids_in_loop(row: list[int], eos_ids: set[int]) -> bool:
    """Fast token-level cycle detector used inside StoppingCriteria."""
    if any(t in eos_ids for t in row):
        return True
    n = len(row)
    if n < 192:
        return False
    tail = row[-192:]
    for period in (8, 12, 16, 24, 32, 48):
        pat = tail[-period:]
        if tail[-2 * period : -period] == pat and tail[-3 * period : -2 * period] == pat:
            return True
    return False


def dir_weights_mb(path: Path) -> float:
    if path.is_file():
        return path.stat().st_size / (1024 * 1024)
    total = 0
    for f in path.rglob("*"):
        if f.is_file() and f.suffix in (".safetensors", ".bin", ".pt"):
            total += f.stat().st_size
    return total / (1024 * 1024)


def _patch_tiny_gpt_buffers(model: torch.nn.Module, device: torch.device) -> None:
    """Fix transformers 5.x meta-device loading leaving non-persistent RoPE/mask buffers uninitialized."""
    tiny = getattr(model, "tiny_gpt", None)
    if tiny is None or not hasattr(tiny, "blocks"):
        return
    ctx_len = int(getattr(model.config, "ctx_len", 2048))
    causal_mask = torch.tril(torch.ones(ctx_len, ctx_len, dtype=torch.bool, device=device)).view(
        1, 1, ctx_len, ctx_len
    )
    for blk in tiny.blocks:
        r = blk.attn.rope
        inv_freq = 1.0 / (r.base ** (torch.arange(0, r.dim, 2, dtype=torch.float32, device=device) / r.dim))
        r.inv_freq = inv_freq
        r._cos_cached = None
        r._sin_cached = None
        r._seq_len_cached = 0
        blk.attn.mask = causal_mask


@dataclass(frozen=True)
class ModelSpec:
    name: str
    path: Path
    kind: str  # "mathmind" | "arith_slm" | "instruct" | "reasoning"
    pass1_tokens: int
    pass2_tokens: int
    batch_size: int


def _score_suite_predictions(
    suite: dict[str, list[tuple[str, list[str], int]]],
    preds_by_split: dict[str, list[int | None]],
    triplet_groups: list[tuple[int, int, int]] | None = None,
) -> tuple[dict[str, float], float, dict[str, float]]:
    splits: dict[str, float] = {}
    for split_name, items in suite.items():
        preds = preds_by_split[split_name]
        correct = sum(1 for pred, (_, _, gt) in zip(preds, items) if pred == gt)
        splits[split_name] = correct / max(1, len(items))
    mean_acc = sum(splits.values()) / max(1, len(splits))
    extra: dict[str, float] = {}
    if triplet_groups is not None and "equiv_consistency" in suite:
        eq_items = suite["equiv_consistency"]
        eq_preds = preds_by_split["equiv_consistency"]
        inv_ok = 0
        inv_self = 0
        for i1, i2, i3 in triplet_groups:
            p1, p2, p3 = eq_preds[i1], eq_preds[i2], eq_preds[i3]
            g1, g2, g3 = eq_items[i1][2], eq_items[i2][2], eq_items[i3][2]
            if p1 is not None and p1 == p2 == p3:
                inv_self += 1
                if p1 == g1 == g2 == g3:
                    inv_ok += 1
        extra["equiv_invariance_3of3"] = inv_ok / max(1, len(triplet_groups))
        extra["equiv_self_consistent_3of3"] = inv_self / max(1, len(triplet_groups))
    return splits, mean_acc, extra


@torch.no_grad()
def bench_mathmind(
    spec: ModelSpec,
    suite: dict[str, list[tuple[str, list[str], int]]],
    device: torch.device,
    triplet_groups: list[tuple[int, int, int]] | None = None,
) -> dict[str, object]:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    tok = MathTokenizer()
    model, cfg, meta = load_checkpoint(spec.path, device)
    model.eval()
    rev = bool(meta.get("reverse_cot_digits", False))
    n_params = model.num_parameters()
    disk_mb = dir_weights_mb(spec.path)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    preds_by_split: dict[str, list[int | None]] = {}
    total_probs = 0
    total_gen_tokens = 0
    total_truncated = 0
    t0 = time.perf_counter()

    for split_name, items in suite.items():
        split_preds: list[int | None] = []
        for start in range(0, len(items), spec.batch_size):
            chunk = items[start : start + spec.batch_size]
            prompt_ids = [tok.encode(tok.format_prompt(expr)) for expr, _, _ in chunk]
            max_p = max(len(p) for p in prompt_ids)
            batch_t = torch.full((len(chunk), max_p), tok.pad_id, dtype=torch.long, device=device)
            for i, p in enumerate(prompt_ids):
                batch_t[i, max_p - len(p) :] = torch.tensor(p, dtype=torch.long, device=device)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                full_ids, _, _ = model.generate(
                    batch_t,
                    max_new_tokens=spec.pass1_tokens,
                    temperature=0.0,
                    eos_id=tok.eos_id,
                    pad_id=tok.pad_id,
                    use_static_cache=True,
                    use_cuda_graph=(device.type == "cuda"),
                )
            for i in range(len(chunk)):
                gen_ids = full_ids[i, max_p:].tolist()
                # Count non-pad generated tokens.
                n_tok = sum(1 for x in gen_ids if x != tok.pad_id)
                total_gen_tokens += n_tok
                if tok.eos_id not in gen_ids and len(gen_ids) >= spec.pass1_tokens:
                    total_truncated += 1
                raw = tok.decode(gen_ids)
                _, ans_str, _ = tok.parse_completion(raw, reverse_cot_digits=rev)
                pred_int: int | None = None
                if ans_str is not None:
                    try:
                        pred_int = int(ans_str)
                    except ValueError:
                        pred_int = None
                split_preds.append(pred_int)
            total_probs += len(chunk)
        preds_by_split[split_name] = split_preds

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    dt = time.perf_counter() - t0
    vram_mb = (torch.cuda.max_memory_allocated(device) / (1024 * 1024)) if device.type == "cuda" else 0.0

    splits, mean_acc, extra = _score_suite_predictions(suite, preds_by_split, triplet_groups)
    res: dict[str, object] = {
        "name": spec.name,
        "kind": spec.kind,
        "params": n_params,
        "disk_mb": round(disk_mb, 1),
        "vram_mb": round(vram_mb, 0),
        "ms_per_prob": round((dt / max(1, total_probs)) * 1000.0, 1),
        "avg_gen_tokens": round(total_gen_tokens / max(1, total_probs), 1),
        "tok_per_s": round(total_gen_tokens / max(1e-6, dt), 0),
        "max_new_tokens": spec.pass1_tokens,
        "truncated": total_truncated,
        "truncated_rate": round(total_truncated / max(1, total_probs), 3),
        "loop_rate": 0.0,
        "splits": splits,
        "mean_acc": mean_acc,
        **extra,
    }
    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return res


@torch.no_grad()
def bench_hf_model(
    spec: ModelSpec,
    suite: dict[str, list[tuple[str, list[str], int]]],
    device: torch.device,
    *,
    seed: int = 42,
    triplet_groups: list[tuple[int, int, int]] | None = None,
) -> dict[str, object]:
    from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList

    class _BatchLoopStop(StoppingCriteria):
        def __init__(self, prompt_len: int, stop_eos_ids: set[int], check_every: int = 64) -> None:
            self.prompt_len = prompt_len
            self.stop_eos_ids = stop_eos_ids
            self.check_every = check_every

        def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs: object) -> bool:
            gen_len = int(input_ids.shape[1]) - self.prompt_len
            if gen_len < 192 or (gen_len % self.check_every != 0):
                return False
            gen_rows = input_ids[:, self.prompt_len :].tolist()
            return all(_token_ids_in_loop(r, self.stop_eos_ids) for r in gen_rows)

    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    tokenizer = AutoTokenizer.from_pretrained(str(spec.path), trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    load_kwargs: dict[str, object] = {"dtype": dtype, "trust_remote_code": True}
    if spec.kind != "arith_slm":
        load_kwargs["attn_implementation"] = "sdpa"
    try:
        model = AutoModelForCausalLM.from_pretrained(str(spec.path), **load_kwargs).to(device)
    except Exception:
        load_kwargs.pop("attn_implementation", None)
        model = AutoModelForCausalLM.from_pretrained(str(spec.path), **load_kwargs).to(device)
    if spec.kind == "arith_slm":
        _patch_tiny_gpt_buffers(model, device)
    model.eval()

    n_params = sum(p.numel() for p in model.parameters())
    disk_mb = dir_weights_mb(spec.path)
    use_chat = (spec.kind != "arith_slm") and getattr(tokenizer, "chat_template", None) is not None

    def make_prompt(expr: str) -> str:
        if spec.kind == "arith_slm":
            return f"[IM_START]user\n{expr} = /no think[IM_END]\n[IM_START]assistant\n<think>\n</think>\n"
        msg = (
            "Compute the exact integer value of this arithmetic expression. "
            "Show your steps carefully, and write the final exact integer inside \\boxed{}.\n"
            f"{expr}"
        )
        if use_chat:
            kwargs: dict[str, object] = {"tokenize": False, "add_generation_prompt": True}
            # Explicitly enable thinking for Qwen3/SmolLM3 reasoning specs.
            if spec.kind == "reasoning" and "enable_thinking" in (tokenizer.chat_template or ""):
                kwargs["enable_thinking"] = True
            return tokenizer.apply_chat_template([{"role": "user", "content": msg}], **kwargs)
        return msg + "\nAnswer:"

    eos_ids: set[int] = set()
    raw_eos = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    if isinstance(raw_eos, int):
        eos_ids.add(raw_eos)
    elif isinstance(raw_eos, (list, tuple)):
        eos_ids.update(int(x) for x in raw_eos)
    if tokenizer.eos_token_id is not None:
        eos_ids.add(int(tokenizer.eos_token_id))
    eos_arg: int | list[int] | None = sorted(eos_ids) if len(eos_ids) > 1 else (next(iter(eos_ids)) if eos_ids else None)

    gen_kwargs: dict[str, object] = {
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": eos_arg,
    }
    if spec.kind == "reasoning":
        # Official recommended thinking-model decoding to prevent greedy repetition loops.
        gen_kwargs.update({"do_sample": True, "temperature": 0.6, "top_p": 0.95, "top_k": 20})
    else:
        gen_kwargs.update({"do_sample": False})

    def _run_batch(prompts: list[str], max_tok: int) -> tuple[list[str], list[bool], list[int]]:
        oom = False
        try:
            enc = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=1024).to(device)
            p_len = enc["input_ids"].shape[1]
            stop_list = StoppingCriteriaList([_BatchLoopStop(p_len, eos_ids, check_every=64)])
            out = model.generate(**enc, max_new_tokens=max_tok, stopping_criteria=stop_list, **gen_kwargs)
            gen_ids = out[:, p_len:]
            texts = tokenizer.batch_decode(gen_ids, skip_special_tokens=True)
            trunc_flags: list[bool] = []
            tok_counts: list[int] = []
            pad_id = tokenizer.pad_token_id
            for row, txt in zip(gen_ids.tolist(), texts):
                stopped = False
                cnt = 0
                for tid in row:
                    if tid == pad_id and stopped:
                        break
                    cnt += 1
                    if tid in eos_ids:
                        stopped = True
                        break
                tok_counts.append(cnt)
                trunc_flags.append(
                    (not stopped) and (len(row) >= max_tok or _token_ids_in_loop(row, eos_ids) or is_repetition_loop(txt))
                )
            return texts, trunc_flags, tok_counts
        except torch.cuda.OutOfMemoryError:
            oom = True
        if oom:
            if len(prompts) <= 1:
                raise RuntimeError("CUDA OOM even at batch_size=1")
            gc.collect()
            torch.cuda.empty_cache()
            mid = len(prompts) // 2
            t1, tr1, c1 = _run_batch(prompts[:mid], max_tok)
            t2, tr2, c2 = _run_batch(prompts[mid:], max_tok)
            return t1 + t2, tr1 + tr2, c1 + c2
        raise RuntimeError("Unreachable")

    preds_by_split: dict[str, list[int | None]] = {}
    total_probs = 0
    total_gen_tokens = 0
    total_truncated = 0
    total_loops = 0
    total_pass2 = 0
    t0 = time.perf_counter()

    extract_mode = "arith_slm" if spec.kind == "arith_slm" else "chat"
    for split_name, items in suite.items():
        st0 = time.perf_counter()
        all_prompts = [make_prompt(expr) for expr, _, _ in items]
        split_texts: list[str] = [""] * len(items)
        split_trunc: list[bool] = [False] * len(items)
        split_toks = 0

        # Pass 1: fast batched generation.
        for start in range(0, len(items), spec.batch_size):
            chunk_p = all_prompts[start : start + spec.batch_size]
            texts, truncs, counts = _run_batch(chunk_p, spec.pass1_tokens)
            for j, (txt, tr, cnt) in enumerate(zip(texts, truncs, counts)):
                split_texts[start + j] = txt
                split_trunc[start + j] = tr
                total_gen_tokens += cnt
                split_toks += cnt

        # Pass 2: adaptive extended thinking budget for any non-looping truncated item.
        retry_count = 0
        if spec.pass2_tokens > spec.pass1_tokens:
            retry_indices = [
                idx
                for idx, (txt, tr) in enumerate(zip(split_texts, split_trunc))
                if tr and not is_repetition_loop(txt)
            ]
            retry_count = len(retry_indices)
            p2_bs = 4 if spec.batch_size <= 20 else 16
            for start in range(0, len(retry_indices), p2_bs):
                sub_idx = retry_indices[start : start + p2_bs]
                sub_p = [all_prompts[i] for i in sub_idx]
                texts, truncs, counts = _run_batch(sub_p, spec.pass2_tokens)
                total_pass2 += len(sub_idx)
                for idx, txt, tr, cnt in zip(sub_idx, texts, truncs, counts):
                    split_texts[idx] = txt
                    split_trunc[idx] = tr
                    total_gen_tokens += cnt
                    split_toks += cnt

        split_preds: list[int | None] = []
        split_tr_n = 0
        split_lp_n = 0
        for txt, tr in zip(split_texts, split_trunc):
            if tr:
                total_truncated += 1
                split_tr_n += 1
                if is_repetition_loop(txt):
                    total_loops += 1
                    split_lp_n += 1
            split_preds.append(extract_answer_int(txt, mode=extract_mode))
        preds_by_split[split_name] = split_preds
        total_probs += len(items)
        split_ok = sum(1 for pr, (_, _, gt) in zip(split_preds, items) if pr == gt)
        print(
            f"  [{split_name:<23}] acc={split_ok/max(1,len(items))*100:5.1f}% "
            f"avgTok={split_toks/max(1,len(items)):5.0f} trunc={split_tr_n} loop={split_lp_n} "
            f"p2={retry_count} ({time.perf_counter()-st0:.1f}s)",
            flush=True,
        )

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    dt = time.perf_counter() - t0
    vram_mb = (torch.cuda.max_memory_allocated(device) / (1024 * 1024)) if device.type == "cuda" else 0.0

    splits, mean_acc, extra = _score_suite_predictions(suite, preds_by_split, triplet_groups)
    res: dict[str, object] = {
        "name": spec.name,
        "kind": spec.kind,
        "params": n_params,
        "disk_mb": round(disk_mb, 1),
        "vram_mb": round(vram_mb, 0),
        "ms_per_prob": round((dt / max(1, total_probs)) * 1000.0, 1),
        "avg_gen_tokens": round(total_gen_tokens / max(1, total_probs), 1),
        "tok_per_s": round(total_gen_tokens / max(1e-6, dt), 0),
        "max_new_tokens": spec.pass2_tokens,
        "pass2_retries": total_pass2,
        "truncated": total_truncated,
        "truncated_rate": round(total_truncated / max(1, total_probs), 3),
        "loop_rate": round(total_loops / max(1, total_probs), 3),
        "splits": splits,
        "mean_acc": mean_acc,
        **extra,
    }
    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return res


def print_table(results: list[dict[str, object]], suite_name: str) -> None:
    if not results:
        return
    split_keys = list(results[0]["splits"].keys())  # type: ignore[union-attr]
    short_names = {
        "id": "id",
        "ood_digits": "ood_d",
        "ood_ops": "ood_o",
        "ood_both": "ood_b",
        "ood_long": "ood_l",
        "carry_domino": "carry",
        "deep_nesting": "nest",
        "zero_quotient_div": "zdiv",
        "precedence_chains": "prec",
        "cancellation_invariants": "canc",
        "equiv_consistency": "eqAcc",
    }
    cols = " ".join(f"{short_names.get(k, k[:5]):>6}" for k in split_keys)
    inv_hdr = "  inv3" if suite_name == "math_iq" else ""
    hdr = f"{'model':<24} {'params':>7} {'avgTok':>6} {'trunc':>6} {cols}{inv_hdr} {'mean':>6}"
    print(f"\n=== Suite: {suite_name} ===")
    print(hdr)
    print("-" * len(hdr))
    for r in sorted(results, key=lambda x: float(x["mean_acc"]), reverse=True):
        s = r["splits"]  # type: ignore[assignment]
        params_m = float(r["params"]) / 1e6
        trunc_str = f"{float(r.get('truncated_rate', 0.0))*100:5.1f}%"
        avg_tok = float(r.get("avg_gen_tokens", 0.0))
        vals = " ".join(f"{float(s.get(k, 0.0))*100:5.1f}%" for k in split_keys)
        inv_col = f" {float(r.get('equiv_invariance_3of3', 0.0))*100:5.1f}%" if suite_name == "math_iq" else ""
        print(
            f"{str(r['name']):<24} {params_m:6.1f}M {avg_tok:6.0f} {trunc_str} "
            f"{vals}{inv_col} {float(r['mean_acc'])*100:5.1f}%"
        )


def build_default_roster(args: argparse.Namespace) -> list[ModelSpec]:
    r_p1 = args.reasoning_pass1
    r_p2 = args.reasoning_pass2
    i_p1 = args.instruct_pass1
    i_p2 = args.instruct_pass2
    return [
        ModelSpec("MathMind-8M-v1", Path("runs/soup_v5.pt"), "mathmind", 2048, 2048, 40),
        ModelSpec("Arithmetic-SLM-32M", Path("bench_models/arithmetic-slm-32m"), "arith_slm", 64, 64, 40),
        ModelSpec("Qwen2.5-Math-1.5B", Path("bench_models/qwen2.5-math-1.5b"), "instruct", i_p1, i_p2, args.hf_batch),
        ModelSpec("AceMath-1.5B", Path("bench_models/acemath-1.5b"), "instruct", i_p1, i_p2, args.hf_batch),
        ModelSpec("Qwen2.5-1.5B", Path("bench_models/qwen2.5-1.5b"), "instruct", i_p1, i_p2, args.hf_batch),
        ModelSpec("Qwen3-0.6B", Path("bench_models/qwen3-0.6b"), "reasoning", r_p1, r_p2, min(args.hf_batch, 16)),
        ModelSpec("Qwen3-1.7B", Path("bench_models/qwen3-1.7b"), "reasoning", r_p1, r_p2, min(args.hf_batch, 8)),
        ModelSpec("DeepSeek-R1-1.5B", Path("bench_models/deepseek-r1-1.5b"), "reasoning", r_p1, r_p2, args.hf_batch),
        ModelSpec("DeepScaleR-1.5B", Path("bench_models/deepscaler-1.5b"), "reasoning", r_p1, r_p2, args.hf_batch),
        ModelSpec("Nemotron-Reas-1.5B", Path("bench_models/nemotron-reasoning-1.5b"), "reasoning", r_p1, r_p2, args.hf_batch),
        ModelSpec("VibeThinker-1.5B", Path("bench_models/vibethinker-1.5b"), "reasoning", r_p1, r_p2, args.hf_batch),
        ModelSpec("SmolLM3-3B", Path("bench_models/smollm3-3b"), "reasoning", r_p1, r_p2, min(args.hf_batch, 4)),
    ]


def main() -> None:
    p = argparse.ArgumentParser(description="Fair unified benchmark: MathMind-8M-v1 vs open-weight math/reasoning LLMs")
    p.add_argument("--suite", choices=["standard", "math_iq", "both"], default="both")
    p.add_argument("--n", type=int, default=40, help="Problems/split for standard suite (default 40)")
    p.add_argument("--iq-n", type=int, default=30, help="Problems/split for MathIQ-Bench (default 30)")
    p.add_argument("--iq-triplets", type=int, default=25, help="Equivalence triplets for MathIQ-Bench (default 25)")
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--iq-seed", type=int, default=2027)
    p.add_argument("--instruct-pass1", type=int, default=1024)
    p.add_argument("--instruct-pass2", type=int, default=2048)
    p.add_argument("--reasoning-pass1", type=int, default=2048)
    p.add_argument("--reasoning-pass2", type=int, default=6144)
    p.add_argument("--hf-batch", type=int, default=40)
    p.add_argument("--models", type=str, default="", help="Comma-separated substring filter (empty = all available)")
    p.add_argument("--out-standard", type=str, default="runs/bench_fair_standard.json")
    p.add_argument("--out-iq", type=str, default="runs/bench_fair_math_iq.json")
    p.add_argument("--resume", action="store_true", help="Skip models already present in output JSON")
    args = p.parse_args()

    wanted = [m.strip().lower() for m in args.models.split(",") if m.strip()]

    def is_selected(name: str) -> bool:
        return (not wanted) or any(w in name.lower() for w in wanted)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    roster = build_default_roster(args)

    suites_to_run: list[tuple[str, dict[str, list[tuple[str, list[str], int]]], list[tuple[int, int, int]] | None, Path]] = []
    if args.suite in ("standard", "both"):
        std_suite = build_eval_suite(n_per_split=args.n, seed=args.seed)
        suites_to_run.append(("standard", std_suite, None, Path(args.out_standard)))
    if args.suite in ("math_iq", "both"):
        iq_suite, triplets = build_math_iq_suite(n_per_split=args.iq_n, n_triplets=args.iq_triplets, seed=args.iq_seed)
        suites_to_run.append(("math_iq", iq_suite, triplets, Path(args.out_iq)))

    for suite_name, suite, triplets, out_path in suites_to_run:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        results: list[dict[str, object]] = []
        done_names: set[str] = set()
        if args.resume and out_path.exists():
            results = json.loads(out_path.read_text(encoding="utf-8"))
            done_names = {str(r["name"]) for r in results}

        for spec in roster:
            if not is_selected(spec.name):
                continue
            if spec.name in done_names:
                print(f"=== Skipping already done ({suite_name}): {spec.name} ===", flush=True)
                continue
            if spec.kind == "mathmind":
                if not spec.path.exists():
                    continue
            else:
                if not (spec.path.exists() and any(spec.path.glob("config.json"))):
                    print(f"=== Missing weights, skipping: {spec.name} ({spec.path}) ===", flush=True)
                    continue
            print(f"=== [{suite_name}] Benchmarking {spec.name} ({spec.kind}, budget={spec.pass1_tokens}->{spec.pass2_tokens}) ===", flush=True)
            try:
                if spec.kind == "mathmind":
                    res = bench_mathmind(spec, suite, device, triplet_groups=triplets)
                else:
                    res = bench_hf_model(spec, suite, device, seed=42, triplet_groups=triplets)
                # Replace existing entry with same name if present.
                results = [r for r in results if str(r["name"]) != spec.name]
                results.append(res)
                print_table([res], suite_name)
                out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
            except Exception as exc:
                print(f"ERROR {spec.name}: {type(exc).__name__}: {exc}", flush=True)

        print_table(results, suite_name)
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"Saved {suite_name} JSON report to {out_path}", flush=True)


if __name__ == "__main__":
    main()
