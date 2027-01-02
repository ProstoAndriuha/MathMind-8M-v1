"""Local high-accuracy `<plan>+<ir>` distillation using Strata `Qwen4-35B-A3B` (OpenAI-compatible API).

Features:
- Connects to local OpenAI-compatible server (default `http://127.0.0.1:11438/v1` — `strata-qwen4.service`).
- Strips any `<think>...</think>` chain-of-thought so the 1.7B student learns concise `<plan>+<ir>` traces.
- Strict SymPy oracle verification (`src/ir_v01.py`) + anti-shortcut filter (rejects constant-only `eval(ans)`
  when the teacher solved mentally instead of writing SSA steps).
- Resumable append-only JSONL output (`--out`) + failure log (`--failed-out`) + automatic Pass 2 retry.
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import re
import time
from typing import Any
import urllib.error
import urllib.request

import sympy as sp

from src.ir_v01 import IRParseError, canonicalize_ir, equiv_sympy, execute_ir, extract_ir_block


TEACHER_SYSTEM_PROMPT = (
    "You are MathMind Translator. Convert the math word problem (EN or RU) into a concise "
    "step-by-step <plan> (2-5 short numbered lines in the same language as the problem) "
    "followed by a strict SSA <ir> block.\n"
    "Rules:\n"
    "- Inside <ir>, use ONLY: let t0..t31 = <expr>, eq: <expr> = <expr>, ineq: <expr> <op> <expr>, "
    "and a final query: eval(<expr>) or solve(x).\n"
    "- Allowed ops: + - * / % ^, functions: sqrt, abs, fact, comb, perm, log.\n"
    "- NEVER compute the final answer mentally and write eval(<answer>). Always express every "
    "calculation step explicitly from the problem's input numbers in <ir>.\n"
    "- Never use commas in numbers; use decimals or exact fractions (e.g. 20/100).\n"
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
            "Rachel is 4 years older than Leah. If the sum of their ages is 34, how old is Rachel?"
        ),
    },
    {
        "role": "assistant",
        "content": (
            "<plan>\n"
            "1) Let x be Rachel's age; then Leah's age is x - 4\n"
            "2) Sum of ages: x + (x - 4) = 34\n"
            "3) Solve for x\n"
            "</plan>\n"
            "<ir>\neq: x + (x - 4) = 34\nsolve(x)\n</ir>"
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

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_PLAN_RE = re.compile(r"<plan>\s*(.*?)\s*</plan>", re.DOTALL | re.IGNORECASE)
_OP_OR_SOLVE_RE = re.compile(r"[+\-*/%^]|solve\s*\(|eq:|ineq:|sqrt\(|abs\(|fact\(|comb\(|perm\(|log\(")
_NUM_TOKEN_RE = re.compile(r"-?\d+(?:\.\d+)?")


def strip_thinking(text: str) -> str:
    """Remove any <think>...</think> blocks or unclosed leading think preamble."""
    cleaned = _THINK_RE.sub("", text).strip()
    if "</think>" in cleaned:
        cleaned = cleaned.split("</think>", 1)[1].strip()
    return cleaned


def is_shortcut_ir(canon_ir: str, question: str, gold_answer: str) -> bool:
    """Reject IR that outputs a bare constant answer without computing it from problem inputs."""
    body_lines = [
        ln.strip()
        for ln in canon_ir.splitlines()
        if ln.strip() and not ln.strip().startswith("<")
    ]
    # Check if any line contains an operator, equation, or function call
    has_compute = any(_OP_OR_SOLVE_RE.search(ln) for ln in body_lines)
    if has_compute:
        return False
    # Allow constant-only IR only if the exact gold number already appears verbatim in the question
    q_nums = set(_NUM_TOKEN_RE.findall(question.replace(",", "")))
    return str(gold_answer).strip() not in q_nums


def verify_candidate(
    raw_text: str,
    question: str,
    gold_answer: str,
) -> tuple[str, str, str] | tuple[None, None, str]:
    """Return (plan_block, canon_ir, 'OK') or (None, None, reason)."""
    text = strip_thinking(raw_text)
    m_plan = _PLAN_RE.search(text)
    if not m_plan:
        return None, None, "NO_PLAN"
    plan_body = m_plan.group(1).strip()
    if not plan_body or len(plan_body) > 1000:
        return None, None, "BAD_PLAN_LEN"

    try:
        ir_body = extract_ir_block(text)
    except IRParseError:
        return None, None, "NO_IR"

    try:
        canon_ir = canonicalize_ir(f"<ir>\n{ir_body}\n</ir>")
    except IRParseError:
        return None, None, "PARSE_ERR"

    if is_shortcut_ir(canon_ir, question, gold_answer):
        return None, None, "SHORTCUT_CONST"

    res = execute_ir(canon_ir, timeout_s=0.25)
    if res.status != "OK":
        return None, None, f"EXEC_{res.status}"

    try:
        gold_str = str(gold_answer).strip().replace(",", "")
        gold_val = (
            sp.Rational(gold_str)
            if ("." in gold_str or "/" in gold_str)
            else sp.Integer(gold_str)
        )
    except Exception:
        return None, None, "BAD_GOLD"

    if not equiv_sympy(res.value, gold_val, timeout_s=0.25):
        return None, None, "WRONG_ANSWER"

    plan_block = f"<plan>\n{plan_body}\n</plan>"
    return plan_block, canon_ir, "OK"


def detect_model_id(base_url: str) -> str:
    url = f"{base_url.rstrip('/')}/models"
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=10) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    models = data.get("data") or []
    if not models:
        raise RuntimeError(f"No models returned from {url}: {data}")
    return str(models[0]["id"])


def call_chat_completion(
    *,
    base_url: str,
    model_id: str,
    question: str,
    temperature: float,
    max_tokens: int,
    timeout_s: float = 120.0,
    enable_thinking: bool | None = None,
    reasoning_effort: str | None = None,
) -> tuple[str, int]:
    url = f"{base_url.rstrip('/')}/chat/completions"
    messages = [
        {"role": "system", "content": TEACHER_SYSTEM_PROMPT},
        *TEACHER_FEW_SHOT,
        {"role": "user", "content": question},
    ]
    payload: dict[str, Any] = {
        "model": model_id,
        "messages": messages,
        "temperature": temperature,
        "top_p": 0.95 if temperature > 0 else 1.0,
        "max_tokens": max_tokens,
        "stream": False,
    }
    if enable_thinking is not None:
        payload["chat_template_kwargs"] = {"enable_thinking": enable_thinking}
    if reasoning_effort is not None:
        payload["reasoning_effort"] = reasoning_effort

    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    choice = data["choices"][0]
    msg = choice.get("message", {})
    content = str(msg.get("content") or "")
    usage = data.get("usage") or {}
    comp_tokens = int(usage.get("completion_tokens") or 0)
    return content, comp_tokens


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    with path.open(encoding="utf-8") as f:
        for ln in f:
            if ln.strip():
                rows.append(json.loads(ln))
    return rows


def process_one(
    row: dict[str, Any],
    *,
    base_url: str,
    model_id: str,
    max_tokens: int,
    retry_n: int,
    thinking_mode: str,
) -> tuple[dict[str, Any] | None, str, int]:
    q = row["question"]
    gold = str(row["gold_answer"])
    total_tokens = 0
    last_reason = "ERR"

    # (temp, max_tokens, enable_thinking, reasoning_effort)
    attempts: list[tuple[float, int, bool | None, str | None]] = []
    if thinking_mode == "adaptive":
        attempts.append((0.0, min(384, max_tokens), False, "none"))
        for r_idx in range(max(1, retry_n)):
            attempts.append((0.4 if r_idx == 0 else 0.7, max(1024, max_tokens), True, "low"))
    else:
        et = None if thinking_mode == "auto" else (thinking_mode == "on")
        eff = "none" if thinking_mode == "off" else ("low" if thinking_mode == "on" else None)
        attempts.append((0.0, max_tokens, et, eff))
        for _ in range(retry_n):
            attempts.append((0.6, max_tokens, et, eff))

    for attempt_idx, (temp, mt, et, eff) in enumerate(attempts):
        try:
            text, toks = call_chat_completion(
                base_url=base_url,
                model_id=model_id,
                question=q,
                temperature=temp,
                max_tokens=mt,
                enable_thinking=et,
                reasoning_effort=eff,
            )
            total_tokens += toks
        except (urllib.error.URLError, TimeoutError, OSError, KeyError, json.JSONDecodeError) as exc:
            last_reason = f"HTTP_{type(exc).__name__}"
            return None, last_reason, total_tokens

        plan_block, canon_ir, reason = verify_candidate(text, q, gold)
        if reason == "OK" and plan_block and canon_ir:
            out_row = {
                "id": row["id"],
                "lang": row.get("lang", "en"),
                "source": row.get("source", "unknown"),
                "question": q,
                "gold_answer": gold,
                "plan_text": plan_block,
                "ir_text": canon_ir,
                "teacher": model_id,
                "attempt": attempt_idx + 1,
            }
            return out_row, "OK", total_tokens
        last_reason = reason

    return None, last_reason, total_tokens


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:11438/v1")
    ap.add_argument("--model", default="")
    ap.add_argument("--inputs", nargs="+", default=["data/translator_distill_pool.jsonl"])
    ap.add_argument("--langs", nargs="*", default=[])
    ap.add_argument("--sources", nargs="*", default=[])
    ap.add_argument("--out", default="data/distill_v3/qwen4_35b_verified.jsonl")
    ap.add_argument("--failed-out", default="data/distill_v3/qwen4_35b_failed.jsonl")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--retry-n", type=int, default=1)
    ap.add_argument("--thinking", choices=["adaptive", "auto", "on", "off"], default="adaptive")
    ap.add_argument("--log-every", type=int, default=20)
    args = ap.parse_args()

    model_id = args.model or detect_model_id(args.base_url)

    out_path = Path(args.out)
    failed_path = Path(args.failed_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    failed_path.parent.mkdir(parents=True, exist_ok=True)

    done_ids: set[str] = set()
    for p in (out_path, failed_path):
        for r in load_jsonl(p):
            done_ids.add(str(r["id"]))

    pool: list[dict[str, Any]] = []
    seen_in: set[str] = set()
    lang_set = set(args.langs)
    src_set = set(args.sources)
    for inp in args.inputs:
        for r in load_jsonl(Path(inp)):
            rid = str(r["id"])
            if rid in done_ids or rid in seen_in:
                continue
            if lang_set and r.get("lang") not in lang_set:
                continue
            if src_set and r.get("source") not in src_set:
                continue
            seen_in.add(rid)
            pool.append(r)

    if args.limit > 0:
        pool = pool[: args.limit]

    print(
        json.dumps(
            {
                "base_url": args.base_url,
                "model_id": model_id,
                "thinking": args.thinking,
                "concurrency": args.concurrency,
                "already_done": len(done_ids),
                "to_process": len(pool),
                "out": str(out_path),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    if not pool:
        return

    t0 = time.perf_counter()
    ok_n = 0
    fail_n = 0
    http_err_streak = 0
    total_toks = 0
    reasons: Counter[str] = Counter()
    by_lang: dict[str, Counter[str]] = {}

    with out_path.open("a", encoding="utf-8") as f_ok, failed_path.open("a", encoding="utf-8") as f_fail:
        with ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as ex:
            futs = {
                ex.submit(
                    process_one,
                    row,
                    base_url=args.base_url,
                    model_id=model_id,
                    max_tokens=args.max_tokens,
                    retry_n=args.retry_n,
                    thinking_mode=args.thinking,
                ): row
                for row in pool
            }
            for done_i, fut in enumerate(as_completed(futs), start=1):
                row = futs[fut]
                lang = str(row.get("lang", "en"))
                by_lang.setdefault(lang, Counter())
                out_row, reason, toks = fut.result()
                total_toks += toks
                reasons[reason] += 1
                if out_row is not None:
                    ok_n += 1
                    http_err_streak = 0
                    by_lang[lang]["ok"] += 1
                    f_ok.write(json.dumps(out_row, ensure_ascii=False) + "\n")
                    f_ok.flush()
                elif reason.startswith("HTTP_"):
                    fail_n += 1
                    http_err_streak += 1
                    by_lang[lang]["fail"] += 1
                    if http_err_streak >= 5:
                        print("[ABORT] 5 consecutive HTTP errors — server stopped. Resume later.", flush=True)
                        for pending in futs:
                            pending.cancel()
                        break
                else:
                    fail_n += 1
                    http_err_streak = 0
                    by_lang[lang]["fail"] += 1
                    f_fail.write(
                        json.dumps(
                            {"id": row["id"], "lang": lang, "source": row.get("source"), "reason": reason},
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                    f_fail.flush()

                if done_i % args.log_every == 0 or done_i == len(pool):
                    dt = max(1e-6, time.perf_counter() - t0)
                    rate = done_i / dt
                    tok_s = total_toks / dt
                    eta_m = (len(pool) - done_i) / max(1e-6, rate) / 60.0
                    lang_summary = {
                        k: f"{v['ok']}/{v['ok'] + v['fail']} ({100.0 * v['ok'] / max(1, v['ok'] + v['fail']):.1f}%)"
                        for k, v in sorted(by_lang.items())
                    }
                    print(
                        f"[{done_i}/{len(pool)}] pass={ok_n}/{done_i} ({100.0 * ok_n / done_i:.1f}%) "
                        f"| {rate:.2f} prob/s | {tok_s:.1f} tok/s | ETA {eta_m:.1f}m "
                        f"| {lang_summary} | top_fail={reasons.most_common(4)}",
                        flush=True,
                    )

    dt = time.perf_counter() - t0
    print(
        json.dumps(
            {
                "processed": len(pool),
                "verified_ok": ok_n,
                "failed": fail_n,
                "pass_rate": round(ok_n / max(1, len(pool)), 4),
                "elapsed_s": round(dt, 1),
                "tok_per_s": round(total_toks / max(1e-6, dt), 1),
                "reasons": dict(reasons),
            },
            ensure_ascii=False,
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
