"""Build Step 7.2 RU/EN eval benchmarks (`MGSM-RU`, `MATH-500-RU`) and decontaminated `MrDomirr` distill pool."""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import random
import re
from typing import Any

from huggingface_hub import hf_hub_download
import pyarrow.parquet as pq

from src.translator_pilot import _norm_text, _word_ngrams


_UNIT_POW_RE = re.compile(
    r"(?:cm|mm|km|dm|m|ft|in|yd|см|мм|км|дм|м|кв\.?\s*м|кв\.?\s*см|куб\.?\s*м)\s*\^\s*\d+",
    re.IGNORECASE,
)
_NUM_RE = re.compile(r"(?<![a-zA-Zа-яА-Я0-9_^])-?\d+(?:[.,]\d+)?(?:/\d+)?")
_ANS_PREFIX_RE = re.compile(
    r"(?:ответ[:\s—-]*|равен\s+|равно\s+|равна\s+|значение\s*[—:-]\s*|результат\s*[—:-]\s*|answer is\s+|result is\s+|equals\s+)"
    r"(?:≈\s*)?(-?\d+(?:[.,]\d+)?(?:/\d+)?)",
    re.IGNORECASE,
)


def extract_mrdomirr_answer(assistant_text: str) -> str | None:
    lines = [ln.strip() for ln in assistant_text.strip().splitlines() if ln.strip()]
    if not lines:
        return None
    last = lines[-1].replace("\u2212", "-").replace("\u202f", "").replace("\u00a0", " ")
    last = _UNIT_POW_RE.sub("", last)
    m_pref = _ANS_PREFIX_RE.search(last)
    if m_pref:
        cand = m_pref.group(1)
    else:
        nums = _NUM_RE.findall(last)
        if not nums:
            return None
        cand = nums[-1]
    s = cand.replace(",", ".")
    if "/" in s:
        parts = s.split("/")
        if len(parts) != 2 or not parts[1] or int(parts[1]) == 0:
            return None
    if len(s.replace("-", "").replace(".", "").replace("/", "")) > 11:
        return None
    return s


def build_eval_datasets(eval_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    eval_dir.mkdir(parents=True, exist_ok=True)

    # 1. MGSM-RU (250 problems)
    p_mgsm = hf_hub_download("juletxara/mgsm", "ru/test-00000-of-00001.parquet", repo_type="dataset")
    t_mgsm = pq.read_table(p_mgsm)
    mgsm_rows: list[dict[str, Any]] = []
    for i, (q, ans_num) in enumerate(zip(t_mgsm["question"].to_pylist(), t_mgsm["answer_number"].to_pylist())):
        mgsm_rows.append(
            {
                "id": f"mgsm_ru_{i}",
                "lang": "ru",
                "source": "juletxara/mgsm:ru",
                "question": str(q).strip(),
                "gold_answer": str(ans_num).strip(),
            }
        )
    (eval_dir / "mgsm_ru.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in mgsm_rows) + "\n", encoding="utf-8"
    )

    # 2. MATH-500-Russian (500 problems)
    p_m500 = hf_hub_download("evilfreelancer/MATH-500-Russian", "test.jsonl", repo_type="dataset")
    m500_rows: list[dict[str, Any]] = []
    with Path(p_m500).open(encoding="utf-8") as f:
        for i, ln in enumerate(f):
            if not ln.strip():
                continue
            d = json.loads(ln)
            m500_rows.append(
                {
                    "id": f"math500_ru_{i}",
                    "unique_id": d.get("unique_id"),
                    "lang": "ru",
                    "source": "evilfreelancer/MATH-500-Russian",
                    "subject": d.get("subject"),
                    "level": d.get("level"),
                    "question": str(d["problem"]).strip(),
                    "gold_answer": str(d["answer"]).strip(),
                }
            )
    (eval_dir / "math500_ru.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in m500_rows) + "\n", encoding="utf-8"
    )
    return mgsm_rows, m500_rows


def main() -> None:
    eval_dir = Path("data/eval")
    mgsm_rows, m500_rows = build_eval_datasets(eval_dir)

    # Build strict holdout decontamination index across ALL eval suites
    holdout_exact: set[str] = set()
    holdout_8grams: set[tuple[str, ...]] = set()
    for hf in (
        Path("data/pilot/gsm8k_pilot_dev.jsonl"),
        Path("data/pilot/gsm8k_pilot_sealed_test.jsonl"),
        Path("data/pilot/svamp_test.jsonl"),
        eval_dir / "mgsm_ru.jsonl",
        eval_dir / "math500_ru.jsonl",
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

    # Extract decontaminated MrDomirr/math-reasoning-ru-en (RU + EN)
    pool: list[dict[str, Any]] = []
    seen_q: set[str] = set()
    stats: Counter[str] = Counter()

    for fname, lang in (("dataset_ru.jsonl", "ru"), ("dataset_en.jsonl", "en")):
        p = hf_hub_download("MrDomirr/math-reasoning-ru-en", fname, repo_type="dataset")
        with Path(p).open(encoding="utf-8") as f:
            for i, ln in enumerate(f):
                if not ln.strip():
                    continue
                d = json.loads(ln)
                msgs = d.get("messages", [])
                u = next((m["content"] for m in msgs if m.get("role") == "user"), "")
                a = next((m["content"] for m in msgs if m.get("role") == "assistant"), "")
                q = u.strip()
                if len(q) < 10 or len(q) > 700:
                    stats["skip_len"] += 1
                    continue
                gold = extract_mrdomirr_answer(a)
                if not gold:
                    stats["skip_no_ans"] += 1
                    continue
                nq = _norm_text(q)
                if nq in seen_q or nq in holdout_exact or (_word_ngrams(q, 8) & holdout_8grams):
                    stats["skip_dup_or_leak"] += 1
                    continue
                seen_q.add(nq)
                pool.append(
                    {
                        "id": f"mrdomirr_{lang}_{i}",
                        "lang": lang,
                        "source": f"MrDomirr/math-reasoning-ru-en:{lang}",
                        "question": q,
                        "gold_answer": gold,
                    }
                )

    rng = random.Random(2026)
    rng.shuffle(pool)
    out_p = Path("data/mrdomirr_distill_pool.jsonl")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in pool) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "eval_mgsm_ru": len(mgsm_rows),
                "eval_math500_ru": len(m500_rows),
                "mrdomirr_pool_total": len(pool),
                "by_lang": dict(Counter(r["lang"] for r in pool)),
                "skips": dict(stats),
                "out": str(out_p),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
