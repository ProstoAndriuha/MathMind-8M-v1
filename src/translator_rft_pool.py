"""Build decontaminated EN+RU prompt pool for Stage 2 RFT & Stage 3 Dr. GRPO + SVAMP holdout."""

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

from src.translator_data import load_hf_split_parquet
from src.translator_pilot import _norm_text, _word_ngrams, extract_gold_answer


_ORCA_ANS_RE = re.compile(
    r"(?:answer is|final answer is|result is|total is|equals?|=|is)\s*\$?\s*(-?\d+(?:,\d{3})*(?:\.\d+)?)\b",
    re.IGNORECASE,
)
_LAST_NUM_RE = re.compile(r"(?<![A-Za-z0-9_.])(-?\d+(?:,\d{3})*(?:\.\d+)?)(?![A-Za-z0-9_.])")


def extract_orca_numeric_answer(ans_text: str) -> str | None:
    """Extract clean final numeric answer from Orca-Math solution text."""
    # Prefer the last sentence / line
    lines = [ln.strip() for ln in ans_text.strip().splitlines() if ln.strip()]
    tail = "\n".join(lines[-3:]) if lines else ans_text
    m = list(_ORCA_ANS_RE.finditer(tail))
    raw = m[-1].group(1) if m else None
    if raw is None:
        nums = _LAST_NUM_RE.findall(lines[-1] if lines else tail)
        raw = nums[-1] if len(nums) == 1 else None
    if raw is None:
        return None
    cleaned = raw.replace(",", "").strip()
    if not re.fullmatch(r"-?\d+(?:\.\d+)?", cleaned):
        return None
    # Skip absurdly huge or tiny floats
    if len(cleaned.replace("-", "").replace(".", "")) > 10:
        return None
    return cleaned


def build_svamp_holdout(out_path: Path) -> list[dict[str, Any]]:
    """Save ChilleD/SVAMP test (300 EN problems) in standard eval JSONL format."""
    p = hf_hub_download("ChilleD/SVAMP", "data/test-00000-of-00001.parquet", repo_type="dataset")
    tbl = pq.read_table(p)
    rows: list[dict[str, Any]] = []
    for i, (qid, q, ans) in enumerate(
        zip(
            tbl["ID"].to_pylist(),
            tbl["question_concat"].to_pylist(),
            tbl["Answer"].to_pylist(),
        )
    ):
        ans_s = str(ans).strip()
        if ans_s.endswith(".0"):
            ans_s = ans_s[:-2]
        rows.append(
            {
                "id": f"svamp_test_{qid or i}",
                "lang": "en",
                "source_dataset": "ChilleD/SVAMP",
                "question": q.strip(),
                "gold_answer": ans_s,
            }
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8"
    )
    return rows


def build_rft_pool(
    *,
    orca_limit: int = 10000,
    gsm8k_start_offset: int = 300,
    holdout_files: list[Path],
    out_path: Path,
    seed: int = 2026,
) -> dict[str, Any]:
    holdout_exact: set[str] = set()
    holdout_8grams: set[tuple[str, ...]] = set()
    for hf in holdout_files:
        if not hf.exists():
            continue
        with hf.open(encoding="utf-8") as f:
            for ln in f:
                if not ln.strip():
                    continue
                row = json.loads(ln)
                holdout_exact.add(_norm_text(row["question"]))
                holdout_8grams |= _word_ngrams(row["question"], 8)

    def _contaminated(q: str) -> bool:
        return _norm_text(q) in holdout_exact or bool(_word_ngrams(q, 8) & holdout_8grams)

    pool: list[dict[str, Any]] = []
    skipped_decontam = 0

    # 1. ALL remaining GSM8K EN + RU train (including prose-algebra ones without <<...>>!)
    for lang, ds, cfg in (("en", "openai/gsm8k", "main"), ("ru", "d0rj/gsm8k-ru", "default")):
        raw = load_hf_split_parquet(ds, cfg, "train", gsm8k_start_offset, 7500)
        for r in raw:
            if _contaminated(r["question"]):
                skipped_decontam += 1
                continue
            _, gold = extract_gold_answer(r["answer"])
            if not gold:
                continue
            pool.append(
                {
                    "id": f"gsm8k_{lang}_{r['row_idx']}",
                    "lang": lang,
                    "source": ds,
                    "question": r["question"].strip(),
                    "gold_answer": gold,
                }
            )

    # 2. Orca-Math-200k clean numeric word problems
    orca_p = hf_hub_download(
        "microsoft/orca-math-word-problems-200k",
        "data/train-00000-of-00001.parquet",
        repo_type="dataset",
    )
    tbl = pq.read_table(orca_p, columns=["question", "answer"])
    qs = tbl["question"].to_pylist()
    anss = tbl["answer"].to_pylist()
    indices = list(range(len(qs)))
    rng = random.Random(seed)
    rng.shuffle(indices)

    orca_added = 0
    for idx in indices:
        if orca_added >= orca_limit:
            break
        q = (qs[idx] or "").strip()
        a = (anss[idx] or "").strip()
        if not q or len(q) > 600 or _contaminated(q):
            continue
        gold = extract_orca_numeric_answer(a)
        if not gold:
            continue
        pool.append(
            {
                "id": f"orca_en_{idx}",
                "lang": "en",
                "source": "microsoft/orca-math-word-problems-200k",
                "question": q,
                "gold_answer": gold,
            }
        )
        orca_added += 1

    rng.shuffle(pool)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in pool) + "\n", encoding="utf-8"
    )
    return {
        "out_path": str(out_path),
        "total": len(pool),
        "by_lang": dict(Counter(r["lang"] for r in pool)),
        "by_source": dict(Counter(r["source"] for r in pool)),
        "skipped_decontam": skipped_decontam,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--orca-limit", type=int, default=10000)
    parser.add_argument("--out", type=Path, default=Path("data/translator_rft_prompts.jsonl"))
    parser.add_argument("--svamp-out", type=Path, default=Path("data/pilot/svamp_test.jsonl"))
    args = parser.parse_args()

    svamp = build_svamp_holdout(args.svamp_out)
    print(f"SVAMP holdout saved: {len(svamp)} rows -> {args.svamp_out}")
    summary = build_rft_pool(
        orca_limit=args.orca_limit,
        holdout_files=[
            Path("data/pilot/gsm8k_pilot_dev.jsonl"),
            Path("data/pilot/gsm8k_pilot_sealed_test.jsonl"),
            args.svamp_out,
        ],
        out_path=args.out,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
