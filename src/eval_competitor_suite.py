"""Evaluate Translator v3 (Qwen3-1.7B) + runtime tech on ALL downloaded competitor benchmarks:
- AIME 2024 (30)
- AIME 2025 (30: I + II)
- AMC 2023 (83)
- MATH-500 EN (500)
- MATH-500 RU (500)
- Minerva Math (272)

Uses `src/translator_runtime.py`:
- Bypass check on pure math expressions
- 1-shot Logic-LM retry on parse/exec errors
- Strict SymPy oracle grading (`src/ir_v01.py`)
Saves `runs/bench_competitor_suite_v3.json`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any

import pyarrow.parquet as pq
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.distill_translator_v3_local import strip_thinking
from src.ir_v01 import IRParseError, canonicalize_ir, equiv_sympy, execute_ir, extract_ir_block
from src.translator_eval import SYSTEM_PROMPT, format_prompt
from src.translator_runtime import build_retry_prompt, try_bypass


def _norm_ans(a: Any) -> str:
    s = str(a).strip()
    if s.endswith(".0") and s[:-2].lstrip("-").isdigit():
        s = s[:-2]
    return s


def load_benchmarks(base: Path) -> dict[str, list[dict[str, str]]]:
    comp = base / "data/eval/competitor"
    out: dict[str, list[dict[str, str]]] = {}

    t24 = pq.read_table(comp / "aime_2024.parquet").to_pylist()
    out["aime_2024"] = [
        {"id": str(r["ID"]), "question": str(r["Problem"]), "gold": _norm_ans(r["Answer"])}
        for r in t24
    ]

    a25 = []
    for fn, tag in [("aime_2025_I.jsonl", "I"), ("aime_2025_II.jsonl", "II")]:
        for i, ln in enumerate((comp / fn).read_text(encoding="utf-8").splitlines()):
            if ln.strip():
                r = json.loads(ln)
                a25.append({"id": f"2025-{tag}-{i+1}", "question": str(r["question"]), "gold": _norm_ans(r["answer"])})
    out["aime_2025"] = a25

    tamc = pq.read_table(comp / "amc_2023.parquet").to_pylist()
    out["amc_2023"] = [
        {"id": f"amc_{r['id']}", "question": str(r["problem"]), "gold": _norm_ans(r["answer"])}
        for r in tamc
    ]

    out["math500_en"] = [
        {
            "id": str(r.get("unique_id", i)),
            "question": str(r["problem"]),
            "gold": _norm_ans(r["answer"]),
            "level": str(r.get("level", "")),
        }
        for i, r in enumerate(json.loads(ln) for ln in (comp / "math500_en.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip())
    ]

    out["math500_ru"] = [
        {
            "id": str(r.get("id", i)),
            "question": str(r["question"]),
            "gold": _norm_ans(r["gold_answer"]),
            "level": str(r.get("level", "")),
        }
        for i, r in enumerate(json.loads(ln) for ln in (base / "data/eval/math500_ru.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip())
    ]

    out["minervamath"] = [
        {"id": f"minerva_{i}", "question": str(r["question"]), "gold": _norm_ans(r["answer"])}
        for i, r in enumerate(json.loads(ln) for ln in (comp / "minervamath.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip())
    ]
    return out


def eval_one_text(raw: str, gold: str) -> tuple[bool, bool, str | None, str]:
    """Return (parsed_ok, correct, pred_val, err_msg)."""
    try:
        ir_body = extract_ir_block(raw)
        canon = canonicalize_ir(f"<ir>\n{ir_body}\n</ir>")
        res = execute_ir(canon, timeout_s=0.15)
        if res.status != "OK" or res.value is None:
            return False, False, None, f"{res.status}: {res.error}"
        pred = str(res.value)
        try:
            ok = equiv_sympy(pred, gold)
        except Exception:
            ok = pred.strip() == gold.strip()
        return True, ok, pred, "OK"
    except (IRParseError, Exception) as e:
        return False, False, None, str(e)[:120]


def run_suite(
    model_dir: str,
    names: list[str],
    batch_size: int,
    max_new_tokens: int,
    enable_retry: bool,
    limit_large: int,
) -> dict[str, Any]:
    base = Path(".")
    benches = load_benchmarks(base)
    tok = AutoTokenizer.from_pretrained(model_dir)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16, device_map="cuda")
    model.eval()

    def build_prompt(user_msg: str) -> str:
        return format_prompt(tok, user_msg, few_shot=False)

    def gen_batch(user_msgs: list[str]) -> list[str]:
        prompts = [build_prompt(m) for m in user_msgs]
        enc = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=1024).to("cuda")
        in_len = enc["input_ids"].shape[1]
        with torch.inference_mode():
            out = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
            )
        return [strip_thinking(tok.decode(seq[in_len:], skip_special_tokens=True)) for seq in out]

    summary: dict[str, Any] = {}
    for name in names:
        rows = benches[name]
        if limit_large > 0 and len(rows) > limit_large:
            rows = rows[:limit_large]
        t0 = time.perf_counter()
        parsed_n = 0
        correct_n = 0
        bypass_n = 0
        retry_rec = 0
        by_level: dict[str, list[int]] = {}
        preds_to_retry: list[tuple[int, dict[str, str], str, str]] = []
        results: list[tuple[bool, bool, dict[str, str]]] = []

        for s in range(0, len(rows), batch_size):
            chunk = rows[s : s + batch_size]
            llm_idx = []
            llm_msgs = []
            raw_out = [""] * len(chunk)
            for j, r in enumerate(chunk):
                bp = try_bypass(r["question"])
                if bp is not None:
                    raw_out[j] = bp
                    bypass_n += 1
                else:
                    llm_idx.append(j)
                    llm_msgs.append(r["question"])
            if llm_msgs:
                gens = gen_batch(llm_msgs)
                for j, g in zip(llm_idx, gens):
                    raw_out[j] = g
            for j, (r, txt) in enumerate(zip(chunk, raw_out)):
                p_ok, ok, _, err = eval_one_text(txt, r["gold"])
                idx_global = s + j
                results.append((p_ok, ok, r))
                if not p_ok and enable_retry:
                    preds_to_retry.append((idx_global, r, txt, err))

        # 1-shot Logic-LM retry on parse/exec failures
        if preds_to_retry:
            for s in range(0, len(preds_to_retry), batch_size):
                chunk = preds_to_retry[s : s + batch_size]
                retry_msgs = [build_retry_prompt(r["question"], bad, err) for _, r, bad, err in chunk]
                gens = gen_batch(retry_msgs)
                for (idx_g, r, _, _), txt in zip(chunk, gens):
                    p_ok, ok, _, _ = eval_one_text(txt, r["gold"])
                    if p_ok:
                        retry_rec += 1
                        results[idx_g] = (p_ok, ok, r)

        for p_ok, ok, r in results:
            if p_ok:
                parsed_n += 1
            if ok:
                correct_n += 1
            lv = r.get("level", "")
            if lv:
                st = by_level.setdefault(lv, [0, 0])
                st[1] += 1
                if ok:
                    st[0] += 1

        dt = time.perf_counter() - t0
        rec: dict[str, Any] = {
            "total": len(rows),
            "parsed": parsed_n,
            "parse_rate": round(parsed_n / max(1, len(rows)), 4),
            "correct": correct_n,
            "sympy_acc": round(correct_n / max(1, len(rows)), 4),
            "bypass_used": bypass_n,
            "retry_recovered": retry_rec,
            "elapsed_s": round(dt, 1),
            "ms_per_prob": round(1000.0 * dt / max(1, len(rows)), 1),
        }
        if by_level:
            rec["by_level"] = {
                k: f"{v[0]}/{v[1]} ({100.0*v[0]/max(1,v[1]):.1f}%)" for k, v in sorted(by_level.items())
            }
        summary[name] = rec
        print(f"[{name}] {json.dumps(rec, ensure_ascii=False)}", flush=True)

    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="runs/translator_v3_qwen3_1_7b_final")
    ap.add_argument("--names", nargs="+", default=["aime_2024", "aime_2025", "amc_2023", "math500_en", "math500_ru", "minervamath"])
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-new-tokens", type=int, default=320)
    ap.add_argument("--no-retry", action="store_true")
    ap.add_argument("--limit-large", type=int, default=0)
    ap.add_argument("--out", default="runs/bench_competitor_suite_v3.json")
    args = ap.parse_args()

    res = run_suite(
        args.model_dir,
        args.names,
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
        enable_retry=not args.no_retry,
        limit_large=args.limit_large,
    )
    Path(args.out).write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"SAVED -> {args.out}")


if __name__ == "__main__":
    main()
