"""Fast parallel vLLM benchmark on Modal (L40S) for remaining standard models & full MathIQ-Bench.

Generates the exact same deterministic problem suites locally (standard seed=1234, math_iq seed=2027)
and runs vLLM in parallel on Modal L40S GPUs — ~10-30x faster than local HF generate on RTX 4060 Laptop.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

import modal

app = modal.App("mathmind-fair-bench")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "vllm>=0.8.0",
        "transformers>=4.49.0",
        "huggingface_hub>=0.29.0",
    )
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "0", "TOKENIZERS_PARALLELISM": "false"})
)

_BOXED_RE = re.compile(r"\\boxed\{\s*(?:\\text\{)?\s*([+-]?\d[\d,]*)\s*\}?\s*\}")
_HASH_RE = re.compile(r"####\s*([+-]?\d[\d,]*)")
_INT_RE = re.compile(r"(?<![A-Za-z0-9_])(-?\d[\d,]*)(?![A-Za-z0-9_])")
_EQ_RE = re.compile(r"=\s*([+-]?\d[\d,]*)")


def _parse_int_token(s: str) -> int | None:
    try:
        return int(s.replace(",", "").strip())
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
    return _parse_int_token(ints[-1]) if ints else None


def extract_answer_int(text: str) -> int | None:
    if not text:
        return None
    if "</think>" in text:
        ans = _extract_from_segment(text.rsplit("</think>", 1)[-1].strip())
        if ans is not None:
            return ans
    return _extract_from_segment(text)


def is_repetition_loop(text: str) -> bool:
    tail = text[-800:]
    if len(tail) < 160:
        return False
    for unit_len in (12, 18, 28, 44, 64):
        unit = tail[-unit_len:]
        if len(unit.strip()) >= 5 and tail.count(unit) >= 4:
            return True
    return False


@app.function(
    image=image,
    gpu="L40S",
    timeout=1800,
    max_containers=4,
)
def run_model_on_suites(
    name: str,
    repo_id: str,
    kind: str,
    max_tokens: int,
    suites_payload: dict[str, list[tuple[str, int]]],
    triplet_groups: list[list[int]] | None = None,
    seed: int = 42,
) -> dict[str, dict[str, object]]:
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    t_load = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(repo_id, trust_remote_code=True)
    ct = getattr(tokenizer, "chat_template", None) or ""

    def make_prompt(expr: str) -> str:
        msg = (
            "Compute the exact integer value of this arithmetic expression. "
            "Show your steps carefully, and write the final exact integer inside \\boxed{}.\n"
            f"{expr}"
        )
        if ct:
            kwargs: dict[str, object] = {"tokenize": False, "add_generation_prompt": True}
            if kind == "reasoning" and "enable_thinking" in ct:
                kwargs["enable_thinking"] = True
            return tokenizer.apply_chat_template([{"role": "user", "content": msg}], **kwargs)
        return msg + "\nAnswer:"

    llm = LLM(
        model=repo_id,
        dtype="bfloat16",
        max_model_len=min(max(max_tokens + 1024, 4096), 16384),
        gpu_memory_utilization=0.90,
        trust_remote_code=True,
    )
    if kind == "reasoning":
        sp = SamplingParams(
            temperature=0.6,
            top_p=0.95,
            top_k=20,
            max_tokens=max_tokens,
            seed=seed,
        )
    else:
        sp = SamplingParams(
            temperature=0.0,
            max_tokens=max_tokens,
        )
    load_sec = time.perf_counter() - t_load
    print(f"[{name}] Loaded in {load_sec:.1f}s on L40S, running suites={list(suites_payload.keys())}", flush=True)

    out_by_suite: dict[str, dict[str, object]] = {}
    for suite_name, splits_items in suites_payload.items():
        # Flatten all splits of this suite into ONE vLLM batch for max throughput!
        flat_prompts: list[str] = []
        flat_meta: list[tuple[str, int]] = []
        for split_name, items in splits_items.items():  # type: ignore[union-attr]
            for expr, gt in items:
                flat_prompts.append(make_prompt(expr))
                flat_meta.append((split_name, int(gt)))

        t0 = time.perf_counter()
        outputs = llm.generate(flat_prompts, sp, use_tqdm=False)
        dt = time.perf_counter() - t0

        preds_by_split: dict[str, list[int | None]] = {k: [] for k in splits_items}  # type: ignore[union-attr]
        gts_by_split: dict[str, list[int]] = {k: [] for k in splits_items}  # type: ignore[union-attr]
        total_toks = 0
        total_trunc = 0
        total_loops = 0

        for (split_name, gt), req_out in zip(flat_meta, outputs):
            comp = req_out.outputs[0]
            txt = comp.text
            n_tok = len(comp.token_ids)
            total_toks += n_tok
            is_trunc = (comp.finish_reason == "length")
            if is_trunc:
                total_trunc += 1
                if is_repetition_loop(txt):
                    total_loops += 1
            preds_by_split[split_name].append(extract_answer_int(txt))
            gts_by_split[split_name].append(gt)

        split_acc: dict[str, float] = {}
        for split_name in splits_items:  # type: ignore[union-attr]
            ok = sum(1 for p, g in zip(preds_by_split[split_name], gts_by_split[split_name]) if p == g)
            split_acc[split_name] = ok / max(1, len(gts_by_split[split_name]))
        mean_acc = sum(split_acc.values()) / max(1, len(split_acc))

        extra: dict[str, float] = {}
        if suite_name == "math_iq" and triplet_groups and "equiv_consistency" in preds_by_split:
            eq_p = preds_by_split["equiv_consistency"]
            eq_g = gts_by_split["equiv_consistency"]
            inv_ok = 0
            inv_self = 0
            for i1, i2, i3 in triplet_groups:
                if eq_p[i1] is not None and eq_p[i1] == eq_p[i2] == eq_p[i3]:
                    inv_self += 1
                    if eq_p[i1] == eq_g[i1] == eq_g[i2] == eq_g[i3]:
                        inv_ok += 1
            extra["equiv_invariance_3of3"] = inv_ok / max(1, len(triplet_groups))
            extra["equiv_self_consistent_3of3"] = inv_self / max(1, len(triplet_groups))

        total_probs = len(flat_prompts)
        out_by_suite[suite_name] = {
            "name": name,
            "repo_id": repo_id,
            "kind": kind,
            "backend": "modal_l40s_vllm",
            "avg_gen_tokens": round(total_toks / max(1, total_probs), 1),
            "tok_per_s": round(total_toks / max(1e-6, dt), 0),
            "ms_per_prob": round((dt / max(1, total_probs)) * 1000.0, 1),
            "max_new_tokens": max_tokens,
            "truncated": total_trunc,
            "truncated_rate": round(total_trunc / max(1, total_probs), 3),
            "loop_rate": round(total_loops / max(1, total_probs), 3),
            "splits": split_acc,
            "mean_acc": mean_acc,
            **extra,
        }
        print(
            f"[{name}] {suite_name}: mean={mean_acc*100:5.1f}% avgTok={total_toks/max(1,total_probs):5.0f} "
            f"trunc={total_trunc} ({dt:.1f}s, {total_toks/max(1e-6,dt):.0f} tok/s)",
            flush=True,
        )
    return out_by_suite


@app.local_entrypoint()
def main() -> None:
    from src.bench_math_iq import build_math_iq_suite
    from src.data import build_eval_suite

    std_raw = build_eval_suite(n_per_split=40, seed=1234)
    iq_raw, triplets = build_math_iq_suite(n_per_split=30, n_triplets=25, seed=2027)
    std_payload = {k: [(e, int(gt)) for e, _, gt in v] for k, v in std_raw.items()}
    iq_payload = {k: [(e, int(gt)) for e, _, gt in v] for k, v in iq_raw.items()}
    triplet_lists = [list(t) for t in triplets]

    # (name, repo_id, kind, max_tokens, suites_to_run)
    jobs = [
        ("SmolLM3-3B", "HuggingFaceTB/SmolLM3-3B", "reasoning", 6144, {"standard": std_payload, "math_iq": iq_payload}),
        ("Qwen3-0.6B", "Qwen/Qwen3-0.6B", "reasoning", 6144, {"standard": std_payload, "math_iq": iq_payload}),
        ("Qwen3-1.7B", "Qwen/Qwen3-1.7B", "reasoning", 6144, {"standard": std_payload, "math_iq": iq_payload}),
        ("Nemotron-Reas-1.5B", "nvidia/Nemotron-Research-Reasoning-Qwen-1.5B", "reasoning", 6144, {"math_iq": iq_payload}),
        ("VibeThinker-1.5B", "WeiboAI/VibeThinker-1.5B", "reasoning", 6144, {"math_iq": iq_payload}),
        ("DeepScaleR-1.5B", "agentica-org/DeepScaleR-1.5B-Preview", "reasoning", 6144, {"math_iq": iq_payload}),
        ("DeepSeek-R1-1.5B", "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B", "reasoning", 6144, {"math_iq": iq_payload}),
        ("Qwen2.5-Math-1.5B", "Qwen/Qwen2.5-Math-1.5B-Instruct", "instruct", 2048, {"math_iq": iq_payload}),
        ("AceMath-1.5B", "nvidia/AceMath-1.5B-Instruct", "instruct", 2048, {"math_iq": iq_payload}),
    ]

    handles = [
        (name, run_model_on_suites.spawn(name, repo, kind, max_tok, suites, triplet_lists, 42))
        for name, repo, kind, max_tok, suites in jobs
    ]
    print(f"Spawned {len(handles)} parallel Modal L40S jobs (up to 4 concurrent)...", flush=True)

    std_path = Path("runs/bench_fair_standard.json")
    iq_path = Path("runs/bench_fair_math_iq.json")
    std_results: list[dict[str, object]] = json.loads(std_path.read_text(encoding="utf-8")) if std_path.exists() else []
    iq_results: list[dict[str, object]] = []
    if Path("runs/math_iq_soup_v5.json").exists():
        mm = json.loads(Path("runs/math_iq_soup_v5.json").read_text(encoding="utf-8"))
        iq_results.append(mm)

    for name, h in handles:
        try:
            res_map = h.get()
        except Exception as exc:
            print(f"ERROR {name}: {exc}", flush=True)
            continue
        if "standard" in res_map:
            std_results = [r for r in std_results if str(r["name"]) != name]
            std_results.append(res_map["standard"])
            std_path.write_text(json.dumps(std_results, indent=2), encoding="utf-8")
        if "math_iq" in res_map:
            iq_results = [r for r in iq_results if str(r["name"]) != name]
            iq_results.append(res_map["math_iq"])
            iq_path.write_text(json.dumps(iq_results, indent=2), encoding="utf-8")

    # Print final summary tables
    print("\n=== FINAL standard (fair) ===")
    for r in sorted(std_results, key=lambda x: float(x["mean_acc"]), reverse=True):
        s = r["splits"]  # type: ignore[assignment]
        print(
            f"{str(r['name']):<22} mean={float(r['mean_acc'])*100:5.1f}% avgTok={float(r.get('avg_gen_tokens', 0)):5.0f} "
            f"trunc={float(r.get('truncated_rate', 0))*100:4.1f}% "
            f"[id={float(s['id'])*100:5.1f} d={float(s['ood_digits'])*100:5.1f} o={float(s['ood_ops'])*100:5.1f} "
            f"b={float(s['ood_both'])*100:5.1f} l={float(s['ood_long'])*100:5.1f}]"
        )

    print("\n=== FINAL MathIQ-Bench (6 cognitive splits + 3/3 invariance) ===")
    for r in sorted(iq_results, key=lambda x: float(x["mean_acc"]), reverse=True):
        s = r["splits"]  # type: ignore[assignment]
        print(
            f"{str(r['name']):<26} mean={float(r['mean_acc'])*100:5.1f}% inv3={float(r.get('equiv_invariance_3of3', 0))*100:5.1f}% "
            f"avgTok={float(r.get('avg_gen_tokens', 0)):5.0f} trunc={float(r.get('truncated_rate', 0))*100:4.1f}% "
            f"[carry={float(s['carry_domino'])*100:5.1f} nest={float(s['deep_nesting'])*100:5.1f} "
            f"zdiv={float(s['zero_quotient_div'])*100:5.1f} prec={float(s['precedence_chains'])*100:5.1f} "
            f"canc={float(s['cancellation_invariants'])*100:5.1f} eq={float(s['equiv_consistency'])*100:5.1f}]"
        )
    print(f"Saved: {std_path} and {iq_path}", flush=True)
