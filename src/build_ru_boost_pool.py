"""Build decontaminated RU math pools from data/ru_boost/ parquet files.

Outputs:
  - data/ru_boost/reasoning_001_ru_pool.jsonl (apache-2.0, safe for public/commercial release)
  - data/ru_boost/sdamgia_local_pool.jsonl (license unspecified, local research only)
"""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import random
import re
from typing import Any

import pyarrow.parquet as pq

from src.build_ru_v3_pool import extract_mrdomirr_answer
from src.translator_pilot import _norm_text, _word_ngrams


_WS_RE = re.compile(r"\s+")
_TRAIL_NOISE_RE = re.compile(r"\s+(?:Нет|Да)\s*$")
_NUM_ONLY_RE = re.compile(r"^-?\d+(?:[.,]\d+)?(?:/\d+)?$")
_MATH_KW_RE = re.compile(
    r"(вычисл|найдит|решит|сколько|процент|уравнени|вероятност|треугольн|площад|"
    r"скорост|сумм|произведен|разност|частн|дроб|периметр|объем|объём|радиус|"
    r"диаметр|возраст|цен[аыу]|стоимост|рубл|доллар|километр|метр|час|минут|"
    r"\d+\s*[+\-*/=]\s*\d+)",
    re.IGNORECASE,
)


def _clean_text(s: str | None) -> str:
    if not s:
        return ""
    s = s.replace("\xad", "").replace("\u202f", " ").replace("\xa0", " ").replace("\u2212", "-")
    return _WS_RE.sub(" ", s).strip()


def _load_decontam_index() -> tuple[set[str], set[tuple[str, ...]]]:
    holdout_exact: set[str] = set()
    holdout_8grams: set[tuple[str, ...]] = set()
    eval_files = (
        Path("data/pilot/gsm8k_pilot_dev.jsonl"),
        Path("data/pilot/gsm8k_pilot_sealed_test.jsonl"),
        Path("data/pilot/svamp_test.jsonl"),
        Path("data/eval/mgsm_ru.jsonl"),
        Path("data/eval/math500_ru.jsonl"),
    )
    for fp in eval_files:
        if not fp.exists():
            continue
        with fp.open(encoding="utf-8") as f:
            for ln in f:
                if not ln.strip():
                    continue
                q = json.loads(ln).get("question", "")
                if q:
                    holdout_exact.add(_norm_text(q))
                    holdout_8grams |= _word_ngrams(q, 8)
    return holdout_exact, holdout_8grams


def _load_existing_train_norm() -> set[str]:
    seen: set[str] = set()
    for fp in (Path("data/distill_v3/qwen4_35b_verified.jsonl"),):
        if not fp.exists():
            continue
        with fp.open(encoding="utf-8") as f:
            for ln in f:
                if not ln.strip():
                    continue
                q = json.loads(ln).get("question", "")
                if q:
                    seen.add(_norm_text(q))
    return seen


def _is_clean_gold(ans: str | None) -> str | None:
    if not ans:
        return None
    s = ans.strip().replace(",", ".")
    if not _NUM_ONLY_RE.match(s):
        return None
    if "/" in s:
        p = s.split("/")
        if len(p) != 2 or not p[1] or int(p[1]) == 0:
            return None
    if len(s.replace("-", "").replace(".", "").replace("/", "")) > 11:
        return None
    return s


def build_reasoning_001_pool(
    parquet_path: Path,
    holdout_exact: set[str],
    holdout_8grams: set[tuple[str, ...]],
    seen: set[str],
) -> tuple[list[dict[str, Any]], Counter[str]]:
    stats: Counter[str] = Counter()
    rows: list[dict[str, Any]] = []
    tbl = pq.read_table(parquet_path, columns=["instruction", "reasoning", "output"])
    for i, r in enumerate(tbl.to_pylist()):
        q = _TRAIL_NOISE_RE.sub("", _clean_text(r.get("instruction")))
        out = _clean_text(r.get("output"))
        if len(q) < 15 or len(q) > 700:
            stats["skip_len"] += 1
            continue
        if not _MATH_KW_RE.search(q):
            stats["skip_non_math"] += 1
            continue
        gold = _is_clean_gold(extract_mrdomirr_answer(out))
        if not gold:
            stats["skip_no_ans"] += 1
            continue
        nq = _norm_text(q)
        if nq in seen or nq in holdout_exact or (_word_ngrams(q, 8) & holdout_8grams):
            stats["skip_dup_or_leak"] += 1
            continue
        seen.add(nq)
        rows.append(
            {
                "id": f"r001_ru_{i}",
                "lang": "ru",
                "source": "Vikhrmodels/reasoning-0.01-ru",
                "license": "apache-2.0",
                "question": q,
                "gold_answer": gold,
            }
        )
    return rows, stats


def build_sdamgia_pool(
    paths: list[tuple[str, Path]],
    holdout_exact: set[str],
    holdout_8grams: set[tuple[str, ...]],
    seen: set[str],
) -> tuple[list[dict[str, Any]], Counter[str]]:
    stats: Counter[str] = Counter()
    rows: list[dict[str, Any]] = []
    for tag, p in paths:
        if not p.exists():
            continue
        tbl = pq.read_table(p, columns=["id", "condition", "answer"])
        for r in tbl.to_pylist():
            cond = r.get("condition") or ""
            if "<img" in cond:
                stats["skip_img"] += 1
                continue
            q = _clean_text(cond)
            if len(q) < 15 or len(q) > 750:
                stats["skip_len"] += 1
                continue
            # Skip heavily verbalized formula noise ("дробь: числитель...")
            if q.count("дробь:") >= 2 or "корень из" in q and q.count("скобка") >= 3:
                stats["skip_verbal_formula"] += 1
                continue
            gold = _is_clean_gold(_clean_text(r.get("answer")))
            if not gold:
                stats["skip_no_ans"] += 1
                continue
            nq = _norm_text(q)
            if nq in seen or nq in holdout_exact or (_word_ngrams(q, 8) & holdout_8grams):
                stats["skip_dup_or_leak"] += 1
                continue
            seen.add(nq)
            rows.append(
                {
                    "id": f"sdamgia_{tag}_{r.get('id')}",
                    "lang": "ru",
                    "source": f"Vikhrmodels/sdamgia:{tag}",
                    "license": "unspecified_local_only",
                    "question": q,
                    "gold_answer": gold,
                }
            )
    return rows, stats


def main() -> None:
    base = Path("data/ru_boost")
    holdout_exact, holdout_8grams = _load_decontam_index()
    seen = _load_existing_train_norm()
    rng = random.Random(2027)

    r_rows, r_stats = build_reasoning_001_pool(
        base / "reasoning_001_ru.parquet", holdout_exact, holdout_8grams, seen
    )
    rng.shuffle(r_rows)
    r_out = base / "reasoning_001_ru_pool.jsonl"
    r_out.write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in r_rows) + "\n", encoding="utf-8"
    )

    s_rows, s_stats = build_sdamgia_pool(
        [("mathb", base / "sdamgia_mathb.parquet"), ("math", base / "sdamgia_math.parquet")],
        holdout_exact,
        holdout_8grams,
        seen,
    )
    rng.shuffle(s_rows)
    s_out = base / "sdamgia_local_pool.jsonl"
    s_out.write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in s_rows) + "\n", encoding="utf-8"
    )

    print(
        json.dumps(
            {
                "reasoning_001_ru": {"kept": len(r_rows), "skips": dict(r_stats), "out": str(r_out)},
                "sdamgia_local": {"kept": len(s_rows), "skips": dict(s_stats), "out": str(s_out)},
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
