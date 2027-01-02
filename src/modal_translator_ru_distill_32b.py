"""Distill Russian math `<plan>+<ir>` traces using `Qwen/Qwen3-32B-FP8` via `vLLM` on Modal H100.

- Runs over all 8,560 Russian problems (`d0rj/gsm8k-ru` + `Vikhrmodels/sdamgia`)
- Pass 1: greedy (`temperature=0.0`) via vLLM FP8 Tensor Cores
- Pass 2: `n=2` sampled retry (`temperature=0.7, top_p=0.95`) on unsolved RU problems
- Strict SymPy oracle verification + canonicalization (`src/ir_v01.py`)
- Saves verified traces to `/vol/distilled_ru_qwen3_32b.jsonl` on Modal Volume `mathmind-translator-vol`
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import time
from typing import Any

import modal


app = modal.App("mathmind-translator-ru-distill-32b")
vol = modal.Volume.from_name("mathmind-translator-vol", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "vllm>=0.8.5",
        "sympy>=1.13.0",
        "huggingface_hub>=0.29.0",
    )
    .env(
        {
            "HF_HUB_ENABLE_HF_TRANSFER": "0",
            "TOKENIZERS_PARALLELISM": "false",
            "VLLM_USE_V1": "0",
        }
    )
    .add_local_python_source("src")
)

TEACHER_SYSTEM_PROMPT = (
    "You are MathMind Translator. Convert the math word problem (RU or EN) into a concise "
    "step-by-step <plan> (2-4 short numbered lines in the same language as the problem) "
    "followed by a strict SSA <ir> block.\n"
    "Rules:\n"
    "- Inside <ir>, use only: let t0..t31 = <expr>, eq: <expr> = <expr>, ineq: <expr> <op> <expr>, "
    "and a final query: eval(<expr>) or solve(x).\n"
    "- Allowed ops: + - * / % ^, functions: sqrt, abs, fact, comb, perm, log.\n"
    "- Never use commas in numbers; use decimals or fractions (e.g. 20/100).\n"
    "- Output ONLY <plan>...</plan> and <ir>...</ir>. No extra text."
)

TEACHER_FEW_SHOT: list[dict[str, str]] = [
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
            "<plan>\n"
            "1) За год (2 полугодия): 90 * 2\n"
            "2) Прирост 20%: годовой объём * (20 / 100)\n"
            "3) Итого: годовой объём + прирост\n"
            "</plan>\n"
            "<ir>\nlet t0 = 90*2\nlet t1 = t0*(20/100)\nlet t2 = t0+t1\neval(t2)\n</ir>"
        ),
    },
    {
        "role": "user",
        "content": (
            "У Пети было 48 наклеек. Половину он отдал другу, а потом купил ещё 15. "
            "Сколько наклеек стало у Пети?"
        ),
    },
    {
        "role": "assistant",
        "content": (
            "<plan>\n"
            "1) Осталось после того как отдал половину: 48 / 2\n"
            "2) Стало после покупки: остаток + 15\n"
            "</plan>\n"
            "<ir>\nlet t0 = 48/2\nlet t1 = t0+15\neval(t1)\n</ir>"
        ),
    },
]

_PLAN_RE = re.compile(r"<plan>\s*(.*?)\s*</plan>", re.DOTALL)


def _verify_candidate(text: str, gold_answer: str) -> tuple[str, str] | None:
    import sympy as sp
    from src.ir_v01 import IRParseError, canonicalize_ir, equiv_sympy, execute_ir, extract_ir_block

    m_plan = _PLAN_RE.search(text)
    if not m_plan:
        return None
    plan_body = m_plan.group(1).strip()
    if not plan_body or len(plan_body) > 900:
        return None

    try:
        ir_body = extract_ir_block(text)
    except IRParseError:
        return None

    canon_ir = canonicalize_ir(f"<ir>\n{ir_body}\n</ir>")
    res = execute_ir(canon_ir, timeout_s=0.25)
    if res.status != "OK":
        return None

    try:
        gold_val = (
            sp.Rational(gold_answer)
            if ("." in str(gold_answer) or "/" in str(gold_answer))
            else sp.Integer(gold_answer)
        )
    except Exception:
        return None

    if not equiv_sympy(res.value, gold_val, timeout_s=0.25):
        return None

    target = f"<plan>\n{plan_body}\n</plan>\n{canon_ir}"
    return target, canon_ir


@app.function(
    image=image,
    gpu="H100",
    timeout=3600,
    volumes={"/vol": vol},
)
def distill_ru_32b_remote(
    ru_rows: list[dict[str, Any]],
    *,
    model_name: str = "Qwen/Qwen3-32B-FP8",
    out_filename: str = "distilled_ru_qwen3_32b.jsonl",
    retry_n: int = 2,
) -> dict[str, Any]:
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    t0 = time.perf_counter()
    print(f"[RU-32B] Starting vLLM distillation on {len(ru_rows)} RU problems with {model_name}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    llm = LLM(
        model=model_name,
        dtype="bfloat16",
        max_model_len=2048,
        gpu_memory_utilization=0.90,
        trust_remote_code=False,
    )

    def _build_prompt(question: str) -> str:
        msgs = [
            {"role": "system", "content": TEACHER_SYSTEM_PROMPT},
            *TEACHER_FEW_SHOT,
            {"role": "user", "content": question},
        ]
        try:
            return tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    prompts = [_build_prompt(r["question"]) for r in ru_rows]

    # Pass 1: Greedy
    sp_greedy = SamplingParams(temperature=0.0, max_tokens=384)
    outputs_p1 = llm.generate(prompts, sp_greedy)

    verified: list[dict[str, Any]] = []
    unsolved_idx: list[int] = []

    for idx, (row, out) in enumerate(zip(ru_rows, outputs_p1)):
        txt = out.outputs[0].text.strip()
        chk = _verify_candidate(txt, str(row["gold_answer"]))
        if chk is not None:
            target, canon_ir = chk
            verified.append(
                {
                    "id": row.get("id"),
                    "lang": row.get("lang", "ru"),
                    "source": row.get("source", "ru"),
                    "question": row["question"],
                    "gold_answer": str(row["gold_answer"]),
                    "target": target,
                    "ir_text": canon_ir,
                    "teacher": model_name,
                    "pass": 1,
                }
            )
        else:
            unsolved_idx.append(idx)

    p1_ok = len(verified)
    print(
        f"[RU-32B Pass 1] verified={p1_ok}/{len(ru_rows)} ({p1_ok/max(1,len(ru_rows))*100:.1f}%) "
        f"| remaining={len(unsolved_idx)} | {(time.perf_counter()-t0)/60:.1f}m",
        flush=True,
    )

    # Pass 2: Sampled retry on remaining unsolved problems
    p2_ok = 0
    if unsolved_idx and retry_n > 0:
        retry_prompts = [prompts[i] for i in unsolved_idx]
        sp_retry = SamplingParams(temperature=0.7, top_p=0.95, n=retry_n, max_tokens=384)
        outputs_p2 = llm.generate(retry_prompts, sp_retry)
        for idx, out in zip(unsolved_idx, outputs_p2):
            row = ru_rows[idx]
            for cand in out.outputs:
                chk = _verify_candidate(cand.text.strip(), str(row["gold_answer"]))
                if chk is not None:
                    target, canon_ir = chk
                    verified.append(
                        {
                            "id": row.get("id"),
                            "lang": row.get("lang", "ru"),
                            "source": row.get("source", "ru"),
                            "question": row["question"],
                            "gold_answer": str(row["gold_answer"]),
                            "target": target,
                            "ir_text": canon_ir,
                            "teacher": model_name,
                            "pass": 2,
                        }
                    )
                    p2_ok += 1
                    break

    out_path = Path("/vol") / out_filename
    out_path.write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in verified) + "\n",
        encoding="utf-8",
    )
    vol.commit()

    elapsed_s = round(time.perf_counter() - t0, 1)
    summary = {
        "teacher": model_name,
        "total_ru_prompts": len(ru_rows),
        "pass1_verified": p1_ok,
        "pass2_verified": p2_ok,
        "total_verified": len(verified),
        "pass_rate": round(len(verified) / max(1, len(ru_rows)), 4),
        "volume_path": f"mathmind-translator-vol:/{out_filename}",
        "elapsed_s": elapsed_s,
    }
    print(f"[RU-32B DONE] {json.dumps(summary)}", flush=True)
    return summary


@app.local_entrypoint()
def main(
    pool_jsonl: str = "data/translator_distill_pool.jsonl",
    out_json: str = "runs/translator_ru_distill_32b_report.json",
    out_filename: str = "distilled_ru_qwen3_32b.jsonl",
    lang_filter: str = "ru",
    retry_n: int = 2,
) -> None:
    with Path(pool_jsonl).open(encoding="utf-8") as f:
        rows = [json.loads(ln) for ln in f if ln.strip()]
    if lang_filter != "all":
        rows = [r for r in rows if r.get("lang") == lang_filter]
    print(f"Loaded {len(rows)} prompts (lang_filter={lang_filter}) from {pool_jsonl}")
    res = distill_ru_32b_remote.remote(rows, out_filename=out_filename, retry_n=retry_n)
    out_p = Path(out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2))
