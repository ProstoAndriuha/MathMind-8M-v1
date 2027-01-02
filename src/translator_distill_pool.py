"""Build decontaminated EN+RU distillation prompt pool (GSM8K EN+RU + sdamgia RU + Orca-Math)."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import random
import re
from typing import Any

from huggingface_hub import hf_hub_download
import pyarrow.parquet as pq

from src.translator_pilot import _norm_text, _word_ngrams


def clean_sdamgia_text(s: str) -> str:
    s = s.replace("\xad", "").replace("\u202f", " ").replace("\u00a0", " ")
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def norm_sdamgia_answer(ans: str | None) -> str | None:
    if not ans:
        return None
    s = ans.strip().replace("\u202f", "").replace("\u00a0", "").replace(" ", "")
    s = s.replace(",", ".")
    if not re.fullmatch(r"-?\d+(?:\.\d+)?", s):
        return None
    if len(s.replace("-", "").replace(".", "")) > 9:
        return None
    return s


def load_sdamgia_text_problems(
    holdout_exact: set[str],
    holdout_8grams: set[tuple[str, ...]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    seen_q: set[str] = set()
    for fname, tag in (
        ("data/mathb-00000-of-00001-3bcc89d85ad107dd.parquet", "mathb"),
        ("data/math-00000-of-00001-59d98740c151a11d.parquet", "math"),
    ):
        p = hf_hub_download("Vikhrmodels/sdamgia", fname, repo_type="dataset")
        tbl = pq.read_table(p, columns=["id", "condition", "answer"])
        for qid, cond, ans in zip(
            tbl["id"].to_pylist(),
            tbl["condition"].to_pylist(),
            tbl["answer"].to_pylist(),
        ):
            if not cond or "<img_" in cond or "рисунк" in cond.lower() or "график" in cond.lower():
                continue
            q = clean_sdamgia_text(cond)
            if len(q) < 20 or len(q) > 650:
                continue
            gold = norm_sdamgia_answer(ans)
            if not gold:
                continue
            nq = _norm_text(q)
            if nq in seen_q or nq in holdout_exact or (_word_ngrams(q, 8) & holdout_8grams):
                continue
            seen_q.add(nq)
            rows.append(
                {
                    "id": f"sdamgia_{tag}_{qid}",
                    "lang": "ru",
                    "source": f"Vikhrmodels/sdamgia:{tag}",
                    "question": q,
                    "gold_answer": gold,
                }
            )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-pool", type=Path, default=Path("data/translator_rft_prompts.jsonl"))
    parser.add_argument("--orca-cap", type=int, default=8000)
    parser.add_argument("--out", type=Path, default=Path("data/translator_distill_pool.jsonl"))
    args = parser.parse_args()

    holdout_exact: set[str] = set()
    holdout_8grams: set[tuple[str, ...]] = set()
    for hf in (
        Path("data/pilot/gsm8k_pilot_dev.jsonl"),
        Path("data/pilot/gsm8k_pilot_sealed_test.jsonl"),
        Path("data/pilot/svamp_test.jsonl"),
    ):
        if not hf.exists():
            continue
        with hf.open(encoding="utf-8") as f:
            for ln in f:
                if not ln.strip():
                    continue
                row = json.loads(ln)
                holdout_exact.add(_norm_text(row["question"]))
                holdout_8grams |= _word_ngrams(row["question"], 8)

    with args.base_pool.open(encoding="utf-8") as f:
        base = [json.loads(ln) for ln in f if ln.strip()]

    # Keep all GSM8K EN+RU and cap Orca-Math so EN/RU stay well-balanced
    gsm_rows = [r for r in base if "gsm8k" in r.get("source", "")]
    orca_rows = [r for r in base if "orca" in r.get("source", "")][: args.orca_cap]
    sdamgia_rows = load_sdamgia_text_problems(holdout_exact, holdout_8grams)

    pool = gsm_rows + orca_rows + sdamgia_rows
    rng = random.Random(2026)
    rng.shuffle(pool)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in pool) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "out": str(args.out),
                "total": len(pool),
                "by_lang": dict(Counter(r["lang"] for r in pool)),
                "by_source": dict(Counter(r["source"] for r in pool)),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
