"""Translator Pilot: GSM8K (EN + RU) calculator-annotations -> IR v0.1 SSA converter.

Implements Step 3 of the MathMind 1.5 Execution Bar:
- Fetches a 200-300+ sample of real GSM8K EN + RU problems (disjoint indices)
- Converts GSM8K `<<expr=val>>` calculator annotations into strict SSA `IR v0.1`
- Verifies every converted program with `src.ir_v01` (`parse_ir`, `canonicalize_ir`,
  `execute_ir`, `equiv_sympy`)
- Measures real DSL coverage, fraction/percentage behavior, and failure taxonomy
- Produces separate `dev` and SHA-256 `sealed_test` splits with decontamination checks
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, dataclass, field
import hashlib
import json
from pathlib import Path
import re
import time
from typing import Any
import urllib.parse
import urllib.request

import sympy as sp

from src.ir_v01 import (
    IRParseError,
    canonicalize_ir,
    equiv_sympy,
    execute_ir,
    parse_ir,
)


_GOLD_RE = re.compile(r"####\s*([^\n]+)")
_CALC_RE = re.compile(r"<<([^<>]+)>>")
_NUM_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9_.])(\d+(?:\.\d+)?)(?![A-Za-z0-9_.])")
_QUESTION_NUM_RE = re.compile(r"\d+(?:,\d{3})*(?:\.\d+)?%?")
_PERCENT_TEXT_RE = re.compile(
    r"(%|percent|percentage|процент|процентов|процента)", re.IGNORECASE
)
_FRACTION_TEXT_RE = re.compile(
    r"(\b\d+\s*/\s*\d+\b|\bhalf\b|\bthird\b|\bthirds\b|\bquarter\b|\bquarters\b|"
    r"\bfourth\b|\bfifth\b|\btwice\b|\bполов\w*|\bтрет\w*|\bчетверт\w*|\bдроб\w*)",
    re.IGNORECASE,
)
_DECIMAL_RE = re.compile(r"\b\d+\.\d+\b")


@dataclass
class ConversionOutcome:
    ok: bool
    reason: str
    gold_raw: str | None = None
    gold_norm: str | None = None
    num_annotations: int = 0
    num_regs: int = 0
    ir_text: str | None = None
    plan_text: str | None = None
    exec_value: str | None = None
    used_non_final_reg: bool = False
    features: dict[str, bool] = field(default_factory=dict)
    raw_annotations: list[str] = field(default_factory=list)


def extract_gold_answer(answer_text: str) -> tuple[str | None, str | None]:
    """Extract raw and normalized final gold number after `####`."""
    m = _GOLD_RE.search(answer_text)
    if not m:
        return None, None
    raw = m.group(1).strip()
    cleaned = raw.replace(",", "").replace("$", "").replace("₽", "").replace("€", "")
    cleaned = cleaned.replace(" ", "").rstrip(".")
    if cleaned.startswith("."):
        cleaned = "0" + cleaned
    elif cleaned.startswith("-."):
        cleaned = "-0" + cleaned[1:]
    if cleaned.endswith("%"):
        cleaned = cleaned[:-1]
    if not re.fullmatch(r"-?\d+(?:\.\d+)?(?:/\d+)?", cleaned):
        return raw, None
    return raw, cleaned


def extract_calc_annotations(answer_text: str) -> list[tuple[str, str]]:
    """Extract `(lhs, rhs)` pairs from GSM8K `<<lhs=rhs>>` annotations."""
    pairs: list[tuple[str, str]] = []
    for raw in _CALC_RE.findall(answer_text):
        if "=" not in raw:
            pairs.append((raw.strip(), ""))
            continue
        parts = [p.strip() for p in raw.split("=")]
        lhs = parts[0]
        rhs = parts[-1]
        pairs.append((lhs, rhs))
    return pairs


def normalize_calc_expr(expr: str) -> str:
    """Normalize a GSM8K calculator LHS expression into IR v0.1 syntax."""
    # Strip invisible unicode chars (zero-width spaces from RU MT) and normalize NBSP
    s = re.sub(r"[\u200b\u200c\u200d\ufeff]", "", expr).replace("\u00a0", " ").strip()
    # Replace unicode math operators and currency symbols
    s = (
        s.replace("×", "*")
        .replace("·", "*")
        .replace("÷", "/")
        .replace("−", "-")
        .replace("–", "-")
        .replace("—", "-")
        .replace("**", "^")
        .replace("$", "")
        .replace("€", "")
        .replace("£", "")
        .replace("₽", "")
    )
    # Collapse space thousand separators from RU translations: 30 000 -> 30000
    while True:
        new_s = re.sub(r"(\d) (\d{3})(?!\d)", r"\1\2", s)
        if new_s == s:
            break
        s = new_s
    # RU decimal commas: 0,25 / 0,125 -> 0.25 / 0.125 and 2,5 / 1,25 -> 2.5 / 1.25
    s = re.sub(r"(?<!\d)0,(\d+)", r"0.\1", s)
    s = re.sub(r"(\d+),(\d{1,2})(?!\d)", r"\1.\2", s)
    # EN thousand separators inside digits: 1,200 -> 1200
    while True:
        new_s = re.sub(r"([1-9]\d*),(\d{3})(?!\d)", r"\1\2", s)
        if new_s == s:
            break
        s = new_s
    # Leading-dot decimals: .5 -> 0.5, (.25 -> (0.25
    s = re.sub(r"(?<![0-9.])\.(\d+)", r"0.\1", s)
    # Trailing dot on integer: 12. -> 12
    s = re.sub(r"(\d+)\.(?!\d)", r"\1", s)
    # Percentages inside calculator expression: 20% -> (20 / 100)
    s = re.sub(r"(\d+(?:\.\d+)?)\s*%", r"(\1 / 100)", s)
    # Implicit multiplication: 2(3+4) -> 2 * (3+4), (2)(3) -> (2) * (3), (2)3 -> (2) * 3
    s = re.sub(r"(\d)\s*\(", r"\1 * (", s)
    s = re.sub(r"\)\s*\(", r") * (", s)
    s = re.sub(r"\)\s*(\d)", r") * \1", s)
    return s.strip()


def _eval_ir_expr(expr: str, env_lines: list[str]) -> tuple[sp.Expr | None, str | None]:
    """Safely evaluate `expr` under existing SSA `let` bindings via `ir_v01`."""
    lines = ["<ir>", *env_lines, f"eval({expr})", "</ir>"]
    res = execute_ir("\n".join(lines))
    if res.status != "OK":
        return None, f"{res.status}: {res.error}"
    return res.value, None


def _link_ssa_registers(
    norm_lhs: str,
    expected_val: sp.Expr,
    reg_order: list[tuple[str, sp.Expr]],
    env_lines: list[str],
) -> str:
    """Replace literal numbers in `norm_lhs` with matching prior SSA registers.

    Prefers the most recently defined register whose exact SymPy value matches the
    literal. Skips trivial constants `0` and `1` to avoid spurious aliasing, and
    verifies every substitution preserves the exact SymPy value.
    """
    if not reg_order:
        return norm_lhs

    # Build lookup from exact SymPy value -> most recent register name
    val_to_reg: dict[sp.Expr, str] = {}
    for reg, val in reg_order:
        if val in (sp.Integer(0), sp.Integer(1)):
            continue
        val_to_reg[val] = reg

    if not val_to_reg:
        return norm_lhs

    # Replace non-overlapping numeric tokens from left to right, checking exact value
    current = norm_lhs
    matches = list(_NUM_TOKEN_RE.finditer(current))
    if not matches:
        return current

    # Try replacing each matching token one at a time (right-to-left keeps offsets valid)
    for m in reversed(matches):
        tok = m.group(1)
        try:
            tok_val = sp.Rational(tok) if "." in tok else sp.Integer(tok)
        except Exception:
            continue
        reg = val_to_reg.get(tok_val)
        if reg is None:
            continue
        candidate = current[: m.start(1)] + reg + current[m.end(1) :]
        cand_val, err = _eval_ir_expr(candidate, env_lines)
        if err is None and cand_val is not None and equiv_sympy(cand_val, expected_val):
            current = candidate
    return current


def build_plan_block(question: str) -> str:
    """Build a compact CRANE `<plan>` block (numbers + target question)."""
    nums = _QUESTION_NUM_RE.findall(question)
    nums_str = ", ".join(nums) if nums else "none"
    # Take the last sentence as concise `ask`
    parts = [p.strip() for p in re.split(r"(?<=[.?!])\s+", question.strip()) if p.strip()]
    ask = parts[-1] if parts else question.strip()
    if len(ask) > 160:
        ask = ask[:157] + "..."
    return f"<plan>\nnums: {nums_str}\nask: {ask}\n</plan>"


def classify_math_features(
    question: str,
    answer: str,
    ir_text: str | None,
    step_values: list[sp.Expr],
) -> dict[str, bool]:
    """Tag fraction, percentage, decimal, and division usage for coverage analysis."""
    has_non_int_step = any(
        isinstance(v, sp.Rational) and not v.is_integer for v in step_values
    )
    ir_body = ""
    if ir_text:
        ir_body = ir_text.replace("<ir>", "").replace("</ir>", "")
    return {
        "has_percent": bool(_PERCENT_TEXT_RE.search(question) or "%" in answer),
        "has_fraction_text": bool(_FRACTION_TEXT_RE.search(question)),
        "has_decimal": bool(
            _DECIMAL_RE.search(question) or (ir_body and _DECIMAL_RE.search(ir_body))
        ),
        "has_division": bool(ir_body and "/" in ir_body),
        "has_non_int_intermediate": has_non_int_step,
    }


def convert_gsm8k_to_ir(
    question: str,
    answer: str,
    *,
    link_ssa: bool = True,
    include_plan: bool = True,
) -> ConversionOutcome:
    """Convert a single GSM8K (EN or RU) problem into verified SSA IR v0.1."""
    gold_raw, gold_norm = extract_gold_answer(answer)
    annotations = extract_calc_annotations(answer)
    raw_ann_strs = [f"{l}={r}" if r else l for l, r in annotations]

    if gold_norm is None:
        return ConversionOutcome(
            ok=False,
            reason="NO_GOLD_ANSWER",
            gold_raw=gold_raw,
            num_annotations=len(annotations),
            features=classify_math_features(question, answer, None, []),
            raw_annotations=raw_ann_strs,
        )

    gold_val = sp.Rational(gold_norm) if ("." in gold_norm or "/" in gold_norm) else sp.Integer(gold_norm)

    if not annotations:
        return ConversionOutcome(
            ok=False,
            reason="NO_ANNOTATIONS",
            gold_raw=gold_raw,
            gold_norm=gold_norm,
            num_annotations=0,
            features=classify_math_features(question, answer, None, []),
            raw_annotations=raw_ann_strs,
        )

    env_lines: list[str] = []
    reg_order: list[tuple[str, sp.Expr]] = []
    step_values: list[sp.Expr] = []
    reg_idx = 0

    for raw_lhs, _raw_rhs in annotations:
        if not raw_lhs:
            return ConversionOutcome(
                ok=False,
                reason="EMPTY_ANNOTATION",
                gold_raw=gold_raw,
                gold_norm=gold_norm,
                num_annotations=len(annotations),
                features=classify_math_features(question, answer, None, step_values),
                raw_annotations=raw_ann_strs,
            )

        norm_lhs = normalize_calc_expr(raw_lhs)

        # Reject annotations containing alphabetic words (corrupted RU/EN calc tags)
        if re.search(r"[A-Za-zА-Яа-яЁё]", norm_lhs):
            return ConversionOutcome(
                ok=False,
                reason="NON_ARITH_ANNOTATION",
                gold_raw=gold_raw,
                gold_norm=gold_norm,
                num_annotations=len(annotations),
                features=classify_math_features(question, answer, None, step_values),
                raw_annotations=raw_ann_strs,
            )

        val, err = _eval_ir_expr(norm_lhs, [])
        if err is not None or val is None:
            reason = "DIV_BY_ZERO" if (err and "DIV_BY_ZERO" in err) else "PARSE_ERROR"
            return ConversionOutcome(
                ok=False,
                reason=reason,
                gold_raw=gold_raw,
                gold_norm=gold_norm,
                num_annotations=len(annotations),
                features=classify_math_features(question, answer, None, step_values),
                raw_annotations=raw_ann_strs,
            )

        # Skip pure constant no-op annotations (e.g., <<24=24>>) if we already have steps
        if re.fullmatch(r"-?\d+(?:\.\d+)?", norm_lhs) and reg_order:
            continue

        if reg_idx >= 32:
            return ConversionOutcome(
                ok=False,
                reason="EXCEEDS_32_REGS",
                gold_raw=gold_raw,
                gold_norm=gold_norm,
                num_annotations=len(annotations),
                num_regs=reg_idx,
                features=classify_math_features(question, answer, None, step_values),
                raw_annotations=raw_ann_strs,
            )

        linked_lhs = (
            _link_ssa_registers(norm_lhs, val, reg_order, env_lines)
            if link_ssa
            else norm_lhs
        )
        reg_name = f"t{reg_idx}"
        env_lines.append(f"let {reg_name} = {linked_lhs}")
        reg_order.append((reg_name, val))
        step_values.append(val)
        reg_idx += 1

    if not reg_order:
        return ConversionOutcome(
            ok=False,
            reason="NO_VALID_STEPS",
            gold_raw=gold_raw,
            gold_norm=gold_norm,
            num_annotations=len(annotations),
            features=classify_math_features(question, answer, None, step_values),
            raw_annotations=raw_ann_strs,
        )

    # Pick final register: prefer the last computed register; fallback to latest matching reg
    target_reg = reg_order[-1][0]
    used_non_final_reg = False
    if not equiv_sympy(reg_order[-1][1], gold_val):
        matched_reg = None
        for rname, rval in reversed(reg_order[:-1]):
            if equiv_sympy(rval, gold_val):
                matched_reg = rname
                break
        if matched_reg is not None:
            target_reg = matched_reg
            used_non_final_reg = True
        else:
            # Check if it's a close rounding mismatch (e.g. 1/3 vs 0.33)
            try:
                diff = abs(float(reg_order[-1][1]) - float(gold_val))
                reason = "ROUNDING_MISMATCH" if diff < 1.0 else "LAST_STEP_MISMATCH_GOLD"
            except Exception:
                reason = "LAST_STEP_MISMATCH_GOLD"
            return ConversionOutcome(
                ok=False,
                reason=reason,
                gold_raw=gold_raw,
                gold_norm=gold_norm,
                num_annotations=len(annotations),
                num_regs=len(reg_order),
                exec_value=str(reg_order[-1][1]),
                features=classify_math_features(question, answer, None, step_values),
                raw_annotations=raw_ann_strs,
            )

    raw_ir = "\n".join(["<ir>", *env_lines, f"eval({target_reg})", "</ir>"])
    try:
        canon_ir = canonicalize_ir(raw_ir)
        # Double-check full parse + SymPy execution on canonical IR
        parse_ir(canon_ir)
        res = execute_ir(canon_ir)
    except (IRParseError, Exception) as exc:
        return ConversionOutcome(
            ok=False,
            reason=f"CANON_ERROR:{type(exc).__name__}",
            gold_raw=gold_raw,
            gold_norm=gold_norm,
            num_annotations=len(annotations),
            num_regs=len(reg_order),
            features=classify_math_features(question, answer, raw_ir, step_values),
            raw_annotations=raw_ann_strs,
        )

    if res.status != "OK" or not equiv_sympy(res.value, gold_val):
        return ConversionOutcome(
            ok=False,
            reason=f"VERIFY_FAILED:{res.status}",
            gold_raw=gold_raw,
            gold_norm=gold_norm,
            num_annotations=len(annotations),
            num_regs=len(reg_order),
            ir_text=canon_ir,
            exec_value=str(res.value),
            features=classify_math_features(question, answer, canon_ir, step_values),
            raw_annotations=raw_ann_strs,
        )

    plan_text = build_plan_block(question) if include_plan else None
    return ConversionOutcome(
        ok=True,
        reason="OK",
        gold_raw=gold_raw,
        gold_norm=gold_norm,
        num_annotations=len(annotations),
        num_regs=len(reg_order),
        ir_text=canon_ir,
        plan_text=plan_text,
        exec_value=str(res.value),
        used_non_final_reg=used_non_final_reg,
        features=classify_math_features(question, answer, canon_ir, step_values),
        raw_annotations=raw_ann_strs,
    )


def _norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", s.lower())).strip()


def _word_ngrams(s: str, n: int = 8) -> set[tuple[str, ...]]:
    words = _norm_text(s).split()
    if len(words) < n:
        return {tuple(words)} if words else set()
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def _ir_hash(ir_text: str | None) -> str | None:
    if not ir_text:
        return None
    return hashlib.sha256(ir_text.encode("utf-8")).hexdigest()[:16]


def decontamination_report(
    dev_rows: list[dict[str, Any]],
    test_rows: list[dict[str, Any]],
    *,
    ngram_n: int = 8,
) -> dict[str, Any]:
    """Check dev vs sealed_test for exact question, n-gram, and IR hash overlap."""
    dev_q = {_norm_text(r["question"]) for r in dev_rows}
    test_q = {_norm_text(r["question"]) for r in test_rows}
    exact_q_overlap = len(dev_q & test_q)

    dev_ngrams: set[tuple[str, ...]] = set()
    for r in dev_rows:
        dev_ngrams |= _word_ngrams(r["question"], ngram_n)

    ngram_hit_rows = 0
    for r in test_rows:
        if _word_ngrams(r["question"], ngram_n) & dev_ngrams:
            ngram_hit_rows += 1

    dev_ir_hashes = {
        h for r in dev_rows if (h := _ir_hash(r.get("ir_text"))) is not None
    }
    test_ir_hashes = {
        h for r in test_rows if (h := _ir_hash(r.get("ir_text"))) is not None
    }
    ir_hash_overlap = len(dev_ir_hashes & test_ir_hashes)

    return {
        "dev_count": len(dev_rows),
        "sealed_test_count": len(test_rows),
        "exact_question_overlap": exact_q_overlap,
        f"word_{ngram_n}gram_overlap_rows": ngram_hit_rows,
        "canonical_ir_hash_overlap": ir_hash_overlap,
        "clean": exact_q_overlap == 0 and ngram_hit_rows == 0,
    }


def fetch_gsm8k_rows(
    dataset: str,
    config: str,
    split: str,
    offset: int,
    count: int,
) -> list[dict[str, Any]]:
    """Fetch rows from Hugging Face datasets-server API (batches of 100)."""
    rows: list[dict[str, Any]] = []
    remaining = count
    cur = offset
    while remaining > 0:
        batch = min(100, remaining)
        qs = urllib.parse.urlencode(
            {
                "dataset": dataset,
                "config": config,
                "split": split,
                "offset": cur,
                "length": batch,
            }
        )
        url = f"https://datasets-server.huggingface.co/rows?{qs}"
        last_err: Exception | None = None
        for attempt in range(3):
            try:
                with urllib.request.urlopen(url, timeout=20) as resp:
                    payload = json.loads(resp.read().decode("utf-8"))
                for item in payload.get("rows", []):
                    row = item["row"]
                    rows.append(
                        {
                            "dataset": dataset,
                            "split": split,
                            "row_idx": item["row_idx"],
                            "question": row["question"],
                            "answer": row["answer"],
                        }
                    )
                last_err = None
                break
            except Exception as exc:
                last_err = exc
                time.sleep(1.0 * (attempt + 1))
        if last_err is not None:
            raise RuntimeError(f"Failed fetching {url}: {last_err}") from last_err
        cur += batch
        remaining -= batch
    return rows


def summarize_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute coverage, fraction/percent breakdown, and failure taxonomy."""
    total = len(records)
    ok_rows = [r for r in records if r["conversion"]["ok"]]
    reasons = Counter(r["conversion"]["reason"] for r in records)

    def _subset_stats(sub: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(sub)
        n_ok = sum(1 for r in sub if r["conversion"]["ok"])
        return {
            "total": n,
            "ok": n_ok,
            "rate": round(n_ok / n, 4) if n else 0.0,
        }

    by_lang = {
        lang: _subset_stats([r for r in records if r["lang"] == lang])
        for lang in ("en", "ru")
    }
    by_feature = {}
    for feat in (
        "has_percent",
        "has_fraction_text",
        "has_decimal",
        "has_division",
        "has_non_int_intermediate",
    ):
        sub = [r for r in records if r["conversion"]["features"].get(feat)]
        by_feature[feat] = _subset_stats(sub)

    regs = [r["conversion"]["num_regs"] for r in ok_rows]
    non_final = sum(1 for r in ok_rows if r["conversion"]["used_non_final_reg"])
    ir_lens = [len(r["conversion"]["ir_text"]) for r in ok_rows if r["conversion"]["ir_text"]]
    plan_lens = [
        len(r["conversion"]["plan_text"]) for r in ok_rows if r["conversion"]["plan_text"]
    ]

    sample_failures: dict[str, list[dict[str, Any]]] = {}
    for r in records:
        if r["conversion"]["ok"]:
            continue
        reason = r["conversion"]["reason"]
        bucket = sample_failures.setdefault(reason, [])
        if len(bucket) < 3:
            bucket.append(
                {
                    "id": r["id"],
                    "lang": r["lang"],
                    "gold": r["conversion"]["gold_norm"],
                    "exec_value": r["conversion"]["exec_value"],
                    "annotations": r["conversion"]["raw_annotations"][:6],
                    "question_preview": r["question"][:140],
                }
            )

    return {
        "total": total,
        "ok": len(ok_rows),
        "coverage_rate": round(len(ok_rows) / total, 4) if total else 0.0,
        "used_non_final_reg": non_final,
        "by_lang": by_lang,
        "by_feature": by_feature,
        "failure_taxonomy": dict(reasons),
        "ir_stats": {
            "avg_regs": round(sum(regs) / len(regs), 2) if regs else 0.0,
            "max_regs": max(regs) if regs else 0,
            "avg_ir_chars": round(sum(ir_lens) / len(ir_lens), 1) if ir_lens else 0.0,
            "avg_plan_chars": round(sum(plan_lens) / len(plan_lens), 1) if plan_lens else 0.0,
        },
        "sample_failures": sample_failures,
    }


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n"
    path.write_text(text, encoding="utf-8")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def run_pilot(
    *,
    dev_per_lang: int = 150,
    test_per_lang: int = 100,
    out_dir: Path = Path("data/pilot"),
    report_path: Path = Path("runs/translator_pilot_report.json"),
) -> dict[str, Any]:
    """Run the GSM8K EN+RU pilot, save dev/sealed_test splits, and write report."""
    # Disjoint index ranges so EN and RU do not duplicate the same underlying problem
    dev_en_raw = fetch_gsm8k_rows("openai/gsm8k", "main", "train", 0, dev_per_lang)
    dev_ru_raw = fetch_gsm8k_rows("d0rj/gsm8k-ru", "default", "train", dev_per_lang, dev_per_lang)

    test_en_raw = fetch_gsm8k_rows("openai/gsm8k", "main", "test", 0, test_per_lang)
    test_ru_raw = fetch_gsm8k_rows("d0rj/gsm8k-ru", "default", "test", test_per_lang, test_per_lang)

    def _process(raw_rows: list[dict[str, Any]], lang: str, split_tag: str) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for r in raw_rows:
            conv = convert_gsm8k_to_ir(r["question"], r["answer"])
            out.append(
                {
                    "id": f"gsm8k_{split_tag}_{lang}_{r['row_idx']}",
                    "lang": lang,
                    "source_dataset": r["dataset"],
                    "source_split": r["split"],
                    "source_idx": r["row_idx"],
                    "question": r["question"],
                    "gold_answer": conv.gold_norm,
                    "ir_text": conv.ir_text,
                    "plan_text": conv.plan_text,
                    "conversion": asdict(conv),
                }
            )
        return out

    dev_records = _process(dev_en_raw, "en", "dev") + _process(dev_ru_raw, "ru", "dev")
    test_records = _process(test_en_raw, "en", "test") + _process(test_ru_raw, "ru", "test")

    dev_path = out_dir / "gsm8k_pilot_dev.jsonl"
    test_path = out_dir / "gsm8k_pilot_sealed_test.jsonl"
    sha_path = out_dir / "sealed_test.sha256"

    dev_sha = _write_jsonl(dev_path, dev_records)
    # Strip raw answers / conversion debug from sealed test file? Keep gold_answer + ir_text for eval,
    # and seal with SHA-256 checksum so it is never accidentally mutated during dev tuning.
    sealed_test_payload = [
        {
            "id": r["id"],
            "lang": r["lang"],
            "source_dataset": r["source_dataset"],
            "source_split": r["source_split"],
            "source_idx": r["source_idx"],
            "question": r["question"],
            "gold_answer": r["gold_answer"],
            "ir_text": r["ir_text"],
            "ir_valid": r["conversion"]["ok"],
        }
        for r in test_records
    ]
    test_sha = _write_jsonl(test_path, sealed_test_payload)
    sha_path.write_text(f"{test_sha}  {test_path.name}\n", encoding="utf-8")

    decontam = decontamination_report(dev_records, test_records)
    dev_summary = summarize_records(dev_records)
    test_summary = summarize_records(test_records)
    # Do not dump sealed_test sample failures into the dev-visible report
    test_summary.pop("sample_failures", None)

    report = {
        "dev_file": str(dev_path),
        "dev_sha256": dev_sha,
        "sealed_test_file": str(test_path),
        "sealed_test_sha256": test_sha,
        "decontamination": decontam,
        "dev": dev_summary,
        "sealed_test_summary": test_summary,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run GSM8K EN+RU -> IR v0.1 Translator pilot")
    parser.add_argument("--dev-per-lang", type=int, default=150)
    parser.add_argument("--test-per-lang", type=int, default=100)
    parser.add_argument("--out-dir", type=Path, default=Path("data/pilot"))
    parser.add_argument("--report", type=Path, default=Path("runs/translator_pilot_report.json"))
    args = parser.parse_args()

    report = run_pilot(
        dev_per_lang=args.dev_per_lang,
        test_per_lang=args.test_per_lang,
        out_dir=args.out_dir,
        report_path=args.report,
    )
    dev = report["dev"]
    tst = report["sealed_test_summary"]
    dec = report["decontamination"]
    print(
        f"DEV ({dev['total']}): {dev['ok']}/{dev['total']} ({dev['coverage_rate']*100:.1f}%) | "
        f"EN {dev['by_lang']['en']['rate']*100:.1f}% | RU {dev['by_lang']['ru']['rate']*100:.1f}%"
    )
    print(
        f"SEALED TEST ({tst['total']}): {tst['ok']}/{tst['total']} ({tst['coverage_rate']*100:.1f}%) | "
        f"EN {tst['by_lang']['en']['rate']*100:.1f}% | RU {tst['by_lang']['ru']['rate']*100:.1f}%"
    )
    print("DEV features:", json.dumps(dev["by_feature"], ensure_ascii=False))
    print("DEV failure taxonomy:", json.dumps(dev["failure_taxonomy"], ensure_ascii=False))
    print("DEV IR stats:", json.dumps(dev["ir_stats"], ensure_ascii=False))
    print("Decontamination:", json.dumps(dec, ensure_ascii=False))


if __name__ == "__main__":
    main()
