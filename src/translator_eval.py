"""Evaluate Translator (Qwen3-0.6B or fine-tuned checkpoint) -> SymPy on IR v0.1."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import time
from typing import Any

import sympy as sp
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.ir_v01 import IRParseError, canonicalize_ir, equiv_sympy, execute_ir, extract_ir_block


SYSTEM_PROMPT = (
    "You are MathMind Translator. Convert the math word problem (EN or RU) into a short "
    "<plan> block followed by a strict SSA <ir> block.\n"
    "Rules:\n"
    "- Inside <ir>, use only: let t0..t31 = <expr>, eq: <expr> = <expr>, ineq: <expr> <op> <expr>, "
    "and a final query: eval(<expr>) or solve(x).\n"
    "- Allowed ops: + - * / % ^, functions: sqrt, abs, fact, comb, perm, log.\n"
    "- If data is missing or contradictory, output <ir>\\nMISSING_DATA: <slot>\\n</ir> or "
    "<ir>\\nCONFLICT_DATA: <slot>\\n</ir>.\n"
    "- Output ONLY <plan>...</plan> and <ir>...</ir>. No extra text."
)

FEW_SHOT_MESSAGES: list[dict[str, str]] = [
    {
        "role": "user",
        "content": (
            "Natalia sold clips to 48 of her friends in April, and then she sold half "
            "as many clips in May. How many clips did Natalia sell altogether in April and May?"
        ),
    },
    {
        "role": "assistant",
        "content": (
            "<plan>\nnums: 48\nask: How many clips did Natalia sell altogether in April and May?\n</plan>\n"
            "<ir>\nlet t0 = 48/2\nlet t1 = 48+t0\neval(t1)\n</ir>"
        ),
    },
    {
        "role": "user",
        "content": (
            "В магазине 90 кг винограда каждые 6 месяцев. Производство выросло на 20%. "
            "Сколько кг винограда потребуется за год?"
        ),
    },
    {
        "role": "assistant",
        "content": (
            "<plan>\nnums: 90, 6, 20%\nask: Сколько кг винограда потребуется за год?\n</plan>\n"
            "<ir>\nlet t0 = 90*2\nlet t1 = t0*(1/5)\nlet t2 = t0+t1\neval(t2)\n</ir>"
        ),
    },
]


def build_chat_messages(question: str, *, few_shot: bool = False) -> list[dict[str, str]]:
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
    if few_shot:
        msgs.extend(FEW_SHOT_MESSAGES)
    msgs.append({"role": "user", "content": question})
    return msgs


def format_prompt(tokenizer: Any, question: str, *, few_shot: bool = False) -> str:
    msgs = build_chat_messages(question, few_shot=few_shot)
    try:
        return tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True
        )


def evaluate_model(
    model: Any,
    tokenizer: Any,
    rows: list[dict[str, Any]],
    *,
    few_shot: bool = False,
    batch_size: int = 8,
    max_new_tokens: int = 256,
) -> dict[str, Any]:
    """Run greedy generation and score Translator -> SymPy accuracy."""
    model.eval()
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    prompts = [format_prompt(tokenizer, r["question"], few_shot=few_shot) for r in rows]
    device = next(model.parameters()).device

    t0 = time.perf_counter()
    outputs_text: list[str] = []
    gen_tokens_total = 0

    with torch.inference_mode():
        for start in range(0, len(prompts), batch_size):
            batch_prompts = prompts[start : start + batch_size]
            enc = tokenizer(
                batch_prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=1024,
            ).to(device)
            prompt_len = enc["input_ids"].shape[1]
            gen = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
            new_ids = gen[:, prompt_len:]
            for seq in new_ids:
                # Count non-pad tokens
                gen_tokens_total += int((seq != tokenizer.pad_token_id).sum().item())
                outputs_text.append(tokenizer.decode(seq, skip_special_tokens=True).strip())

    elapsed = time.perf_counter() - t0

    status_counts: Counter[str] = Counter()
    lang_stats: dict[str, dict[str, int]] = {
        "en": {"total": 0, "parsed": 0, "correct": 0},
        "ru": {"total": 0, "parsed": 0, "correct": 0},
    }
    parsed_ok = 0
    correct = 0
    samples: list[dict[str, Any]] = []

    for r, pred_text in zip(rows, outputs_text):
        lang = r.get("lang", "en")
        if lang not in lang_stats:
            lang_stats[lang] = {"total": 0, "parsed": 0, "correct": 0}
        lang_stats[lang]["total"] += 1

        try:
            ir_body = extract_ir_block(pred_text)
        except IRParseError:
            ir_body = None
        if ir_body is None:
            outcome = "NO_IR_BLOCK"
            pred_val = None
        else:
            canon = canonicalize_ir(f"<ir>\n{ir_body}\n</ir>")
            res = execute_ir(canon)
            if res.status != "OK":
                outcome = res.status
                pred_val = None
            else:
                parsed_ok += 1
                lang_stats[lang]["parsed"] += 1
                gold_raw = r.get("gold_answer")
                gold_val = (
                    sp.Rational(gold_raw)
                    if gold_raw and ("." in str(gold_raw) or "/" in str(gold_raw))
                    else (sp.Integer(gold_raw) if gold_raw is not None else None)
                )
                pred_val = str(res.value)
                if equiv_sympy(res.value, gold_val):
                    outcome = "CORRECT"
                    correct += 1
                    lang_stats[lang]["correct"] += 1
                else:
                    outcome = "WRONG_ANSWER"
        status_counts[outcome] += 1
        if len(samples) < 5:
            samples.append(
                {
                    "id": r.get("id"),
                    "lang": lang,
                    "gold": r.get("gold_answer"),
                    "pred_val": pred_val,
                    "outcome": outcome,
                    "output_preview": pred_text[:260],
                }
            )

    n = len(rows)
    return {
        "total": n,
        "parsed_ok": parsed_ok,
        "parse_rate": round(parsed_ok / n, 4) if n else 0.0,
        "correct": correct,
        "sympy_acc": round(correct / n, 4) if n else 0.0,
        "by_lang": {
            k: {
                **v,
                "parse_rate": round(v["parsed"] / v["total"], 4) if v["total"] else 0.0,
                "sympy_acc": round(v["correct"] / v["total"], 4) if v["total"] else 0.0,
            }
            for k, v in lang_stats.items()
            if v["total"] > 0
        },
        "outcomes": dict(status_counts),
        "avg_gen_tokens": round(gen_tokens_total / n, 1) if n else 0.0,
        "elapsed_s": round(elapsed, 2),
        "ms_per_prob": round((elapsed / n) * 1000, 1) if n else 0.0,
        "samples": samples,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Translator -> SymPy on IR v0.1")
    parser.add_argument("--model", type=str, default="Qwen/Qwen3-0.6B")
    parser.add_argument("--data", type=Path, default=Path("data/pilot/gsm8k_pilot_dev.jsonl"))
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--few-shot", action="store_true")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    with args.data.open(encoding="utf-8") as f:
        rows = [json.loads(ln) for ln in f if ln.strip()]
    if args.limit > 0:
        # Take balanced EN/RU slice if available
        en = [r for r in rows if r.get("lang") == "en"]
        ru = [r for r in rows if r.get("lang") == "ru"]
        if en and ru:
            half = args.limit // 2
            rows = en[:half] + ru[: args.limit - half]
        else:
            rows = rows[: args.limit]

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map="cuda"
    )
    report = evaluate_model(
        model,
        tokenizer,
        rows,
        few_shot=args.few_shot,
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
    )
    report["model"] = args.model
    report["data"] = str(args.data)
    report["few_shot"] = args.few_shot

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(
        f"[{args.model}] n={report['total']} | parse={report['parse_rate']*100:.1f}% | "
        f"sympy_acc={report['sympy_acc']*100:.1f}% | "
        f"EN={report['by_lang'].get('en', {}).get('sympy_acc', 0)*100:.1f}% | "
        f"RU={report['by_lang'].get('ru', {}).get('sympy_acc', 0)*100:.1f}% | "
        f"toks={report['avg_gen_tokens']} | {report['ms_per_prob']} ms/prob"
    )
    print("Outcomes:", json.dumps(report["outcomes"], ensure_ascii=False))


if __name__ == "__main__":
    main()
