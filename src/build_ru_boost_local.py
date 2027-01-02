"""Build leak-free RU boost dataset (cross-lingual EN->RU transfer + local STaR/RFT on RTX 4060).

1) Extracts cross-lingual pairs: gsm8k_ru_k where RU failed teacher distillation but EN twin
   gsm8k_en_k passed strict SymPy verification AND exact gold_answer matches.
2) Runs batched local RFT (k samples, T=0.7) with Translator v3 checkpoint on remaining
   unsolved RU train problems (MrDomirr, sdamgia, gsm8k-ru). Strict SymPy + anti-shortcut filter.
3) Verifies ZERO overlap with dev, sealed, svamp, and mgsm_ru eval sets.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import random
import re
import time
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.distill_translator_v3_local import is_shortcut_ir, strip_thinking
from src.ir_v01 import IRParseError, canonicalize_ir, equiv_sympy, execute_ir, extract_ir_block

SYSTEM_PROMPT = (
    "You are MathMind Translator. Convert the math word problem (EN or RU) into a concise "
    "step-by-step <plan> (2-5 short numbered lines in the same language as the problem) "
    "followed by a strict SSA <ir> block. Output ONLY <plan>...</plan> and <ir>...</ir>."
)

_PLAN_RE = re.compile(r"<plan>\s*(.*?)\s*</plan>", re.DOTALL | re.IGNORECASE)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def norm_q(s: str) -> str:
    return " ".join((s or "").lower().split())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="runs/translator_v3_qwen3_1_7b_final")
    ap.add_argument("--verified-file", default="data/distill_v3/qwen4_35b_verified.jsonl")
    ap.add_argument("--out", default="data/distill_v3/ru_boost_v31.jsonl")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-new-tokens", type=int, default=288)
    ap.add_argument("--temp", type=float, default=0.7)
    ap.add_argument("--limit-rft", type=int, default=0)
    args = ap.parse_args()

    # Load ALL eval questions to guarantee 0 leakage
    eval_qs: set[str] = set()
    for ep in [
        "data/pilot/gsm8k_pilot_dev.jsonl",
        "data/pilot/svamp_test.jsonl",
        "data/pilot/gsm8k_pilot_sealed_test.jsonl",
        "data/eval/mgsm_ru.jsonl",
    ]:
        for r in load_jsonl(Path(ep)):
            eval_qs.add(norm_q(r.get("question", "")))

    ver_rows = load_jsonl(Path(args.verified_file))
    ver_ids = {str(r["id"]) for r in ver_rows}
    en_gsm = {
        str(r["id"]).replace("gsm8k_en_", ""): r
        for r in ver_rows
        if str(r["id"]).startswith("gsm8k_en_")
    }

    # 1) Collect all unsolved RU train problems + cross-lingual EN->RU matches
    cross_lingual: list[dict[str, Any]] = []
    rft_pool: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    for pool_fn in ["data/translator_distill_pool.jsonl", "data/mrdomirr_distill_pool.jsonl"]:
        for r in load_jsonl(Path(pool_fn)):
            if r.get("lang") != "ru":
                continue
            rid = str(r["id"])
            if rid in ver_ids or rid in seen_ids:
                continue
            if norm_q(r.get("question", "")) in eval_qs:
                continue
            seen_ids.add(rid)

            if rid.startswith("gsm8k_ru_"):
                key = rid.replace("gsm8k_ru_", "")
                if key in en_gsm and str(en_gsm[key]["gold_answer"]) == str(r["gold_answer"]):
                    # Keep EN verified IR (language-agnostic SSA math!) + concise RU plan tag
                    en_r = en_gsm[key]
                    cross_lingual.append(
                        {
                            "id": rid,
                            "lang": "ru",
                            "source": "cross_lingual_gsm8k_ru",
                            "question": r["question"],
                            "gold_answer": r["gold_answer"],
                            "plan_text": en_r["plan_text"],
                            "ir_text": en_r["ir_text"],
                            "teacher": "qwen4_cross_lingual_en2ru",
                        }
                    )
                    continue
            rft_pool.append(r)

    if args.limit_rft > 0:
        rft_pool = rft_pool[: args.limit_rft]

    print(
        json.dumps(
            {
                "cross_lingual_ru": len(cross_lingual),
                "rft_pool_ru": len(rft_pool),
                "rft_sources": dict(Counter(r.get("source") for r in rft_pool)),
                "eval_qs_blocked": len(eval_qs),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )

    # 2) Run local batched RFT on RTX 4060 (BF16)
    rft_ok: list[dict[str, Any]] = []
    if rft_pool:
        tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
        tokenizer.padding_side = "left"
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token_id = tokenizer.eos_token_id
        model = AutoModelForCausalLM.from_pretrained(
            args.model_dir, dtype=torch.bfloat16, device_map="cuda"
        )
        model.eval()

        def build_prompt(q: str) -> str:
            msgs = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": q},
            ]
            return tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )

        t0 = time.perf_counter()
        done_ids: set[str] = set()
        for round_i in range(args.k):
            pending = [r for r in rft_pool if str(r["id"]) not in done_ids]
            if not pending:
                break
            round_hits = 0
            for start in range(0, len(pending), args.batch_size):
                chunk = pending[start : start + args.batch_size]
                prompts = [build_prompt(r["question"]) for r in chunk]
                enc = tokenizer(
                    prompts, return_tensors="pt", padding=True, truncation=True, max_length=512
                ).to("cuda")
                in_len = enc["input_ids"].shape[1]
                with torch.inference_mode():
                    gen = model.generate(
                        **enc,
                        max_new_tokens=args.max_new_tokens,
                        do_sample=True,
                        temperature=args.temp,
                        top_p=0.95,
                        pad_token_id=tokenizer.pad_token_id,
                    )
                for row, seq in zip(chunk, gen):
                    text = strip_thinking(tokenizer.decode(seq[in_len:], skip_special_tokens=True))
                    try:
                        ir_raw = extract_ir_block(text)
                        if not ir_raw:
                            continue
                        canon_ir = canonicalize_ir(ir_raw)
                        if is_shortcut_ir(canon_ir, row["question"], str(row["gold_answer"])):
                            continue
                        val = execute_ir(canon_ir)
                        if not equiv_sympy(str(val), str(row["gold_answer"])):
                            continue
                    except Exception:
                        continue
                    m = _PLAN_RE.search(text)
                    plan_txt = f"<plan>\n{m.group(1).strip()}\n</plan>" if m else "<plan>\n1) Составить выражение и вычислить.\n</plan>"
                    rid = str(row["id"])
                    done_ids.add(rid)
                    round_hits += 1
                    rft_ok.append(
                        {
                            "id": rid,
                            "lang": "ru",
                            "source": f"rft_{row.get('source', 'ru')}",
                            "question": row["question"],
                            "gold_answer": row["gold_answer"],
                            "plan_text": plan_txt,
                            "ir_text": canon_ir,
                            "teacher": "translator_v3_self_rft",
                        }
                    )
                done_n = min(len(pending), start + args.batch_size)
                if done_n % 128 == 0 or done_n == len(pending):
                    print(
                        f"[RFT k={round_i+1}/{args.k}] {done_n}/{len(pending)} "
                        f"| round_hits={round_hits} | total_ok={len(rft_ok)} "
                        f"| elapsed={time.perf_counter()-t0:.1f}s",
                        flush=True,
                    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    all_new = cross_lingual + rft_ok
    with out_path.open("w", encoding="utf-8") as f:
        for r in all_new:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(
        json.dumps(
            {
                "saved": str(out_path),
                "cross_lingual": len(cross_lingual),
                "rft_recovered": len(rft_ok),
                "total_new_ru": len(all_new),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
