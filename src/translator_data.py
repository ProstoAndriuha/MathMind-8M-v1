"""Build 100% SymPy-verified EN+RU SFT dataset for MathMind Translator (IR v0.1).

Sources:
1. Real GSM8K EN (`openai/gsm8k` train) + RU (`d0rj/gsm8k-ru` train), skipping
   pilot_dev indices (0..299) and decontaminated against dev & sealed_test.
2. Synthetic SymPy-verified EN+RU templates covering:
   - Linear equations (`eq:` + `solve(x)`), 2x2 systems, inequalities (`ineq:`)
   - Reverse & nested percentages (anti-pattern: `800 / 0.8`, not `800 * 1.2`)
   - Minimal pairs ("N less than" vs "N times less")
   - Number theory (`gcd`, `lcm`, `mod`, `comb`, `perm`, `fact`) & algebra/calculus
     (`diff`, `integrate`, `simplify`, `factor`, `log`, `sqrt`)
   - FaithEval counterfactuals (unusual constants like "30 hours in a day")
   - Refusal / abstention (`MISSING_DATA: <slot>`, `CONFLICT_DATA: <slot>`, `UNSUPPORTED`)
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import random
from typing import Any

from src.ir_v01 import canonicalize_ir, execute_ir
from src.translator_pilot import (
    _norm_text,
    _word_ngrams,
    build_plan_block,
    convert_gsm8k_to_ir,
)


def load_hf_split_parquet(
    dataset: str,
    config: str,
    split: str,
    offset: int,
    count: int,
) -> list[dict[str, Any]]:
    """Download dataset parquet directly from HF Hub (avoids datasets-server 429s)."""
    from huggingface_hub import HfApi, hf_hub_download
    import pyarrow.parquet as pq
    api = HfApi()
    files = api.list_repo_files(dataset, repo_type="dataset")
    candidates = [
        f
        for f in files
        if f.endswith(".parquet") and f"/{split}-" in f
        and (config == "default" or f.startswith(f"{config}/"))
    ]
    if not candidates:
        candidates = [f for f in files if f.endswith(".parquet") and split in f]
    if not candidates:
        raise RuntimeError(f"No parquet found for {dataset}/{config}/{split} in {files}")

    rows: list[dict[str, Any]] = []
    global_idx = 0
    for fname in sorted(candidates):
        local = hf_hub_download(dataset, fname, repo_type="dataset")
        tbl = pq.read_table(local, columns=["question", "answer"])
        qs = tbl["question"].to_pylist()
        ans = tbl["answer"].to_pylist()
        for q, a in zip(qs, ans):
            if global_idx >= offset and len(rows) < count:
                rows.append(
                    {
                        "dataset": dataset,
                        "split": split,
                        "row_idx": global_idx,
                        "question": q,
                        "answer": a,
                    }
                )
            global_idx += 1
            if len(rows) >= count:
                return rows
    return rows


def _make_verified_item(
    *,
    item_id: str,
    lang: str,
    category: str,
    question: str,
    ir_raw: str,
    plan_text: str | None = None,
) -> dict[str, Any] | None:
    canon = canonicalize_ir(ir_raw)
    res = execute_ir(canon)
    if res.status not in ("OK", "MISSING_DATA", "CONFLICT_DATA", "UNSUPPORTED"):
        return None
    return {
        "id": item_id,
        "lang": lang,
        "category": category,
        "question": question,
        "gold_answer": str(res.value) if res.status == "OK" else res.status,
        "plan_text": plan_text if plan_text is not None else build_plan_block(question),
        "ir_text": canon,
    }


def generate_synthetic_examples(count: int, seed: int = 2026) -> list[dict[str, Any]]:
    """Generate SymPy-verified EN+RU synthetic training examples across IR v0.1."""
    rng = random.Random(seed)
    items: list[dict[str, Any]] = []
    idx = 0

    names_en = ["Alice", "Bob", "Clara", "David", "Emma", "Frank", "Grace", "Henry"]
    names_ru = ["Алиса", "Борис", "Вера", "Денис", "Елена", "Иван", "Мария", "Олег"]

    generators = [
        "linear_eq",
        "reverse_percent",
        "nested_percent",
        "minimal_pair",
        "gcd_lcm_mod",
        "comb_perm_fact",
        "ineq",
        "calculus_alg",
        "faitheval",
        "refusal",
    ]
    weights = [18, 12, 10, 12, 10, 8, 8, 10, 5, 7]

    while len(items) < count:
        cat = rng.choices(generators, weights=weights, k=1)[0]
        lang = rng.choice(("en", "ru"))
        idx += 1
        item_id = f"synth_{cat}_{lang}_{idx}"

        if cat == "linear_eq":
            a = rng.randint(2, 12)
            x_val = rng.randint(2, 80)
            b = rng.randint(5, 150)
            c = a * x_val + b
            if lang == "en":
                n1, n2 = rng.sample(names_en, 2)
                q = f"{n1} has {b} more than {a} times as many stickers as {n2}. If {n1} has {c} stickers, how many stickers does {n2} have?"
            else:
                n1, n2 = rng.sample(names_ru, 2)
                q = f"У {n1} на {b} наклеек больше, чем в {a} раз больше, чем у {n2}. Если у {n1} {c} наклеек, сколько наклеек у {n2}?"
            ir = f"<ir>\neq: {a}*x + {b} = {c}\nsolve(x)\n</ir>"

        elif cat == "reverse_percent":
            pct = rng.choice([10, 15, 20, 25, 30, 40, 50])
            orig = rng.randint(4, 80) * 100
            after = orig * (100 - pct) // 100
            if lang == "en":
                q = f"After a {pct}% discount, a jacket costs ${after}. What was the original price?"
            else:
                q = f"После скидки {pct}% куртка стала стоить {after} рублей. Какова была исходная цена?"
            ir = f"<ir>\nlet t0 = 1 - {pct}/100\nlet t1 = {after}/t0\neval(t1)\n</ir>"

        elif cat == "nested_percent":
            total = rng.randint(2, 40) * 100
            p1 = rng.choice([10, 20, 25, 30, 40, 50])
            p2 = rng.choice([10, 20, 25, 50])
            if lang == "en":
                q = f"A budget is ${total}. First {p1}% is spent, then {p2}% of the remainder is spent. How much is left?"
            else:
                q = f"Бюджет составляет {total} рублей. Сначала потратили {p1}%, затем {p2}% от остатка. Сколько осталось?"
            ir = (
                f"<ir>\nlet t0 = {total}*(1 - {p1}/100)\n"
                f"let t1 = t0*(1 - {p2}/100)\neval(t1)\n</ir>"
            )

        elif cat == "minimal_pair":
            b = rng.randint(12, 200)
            k = rng.randint(2, 9)
            variant = rng.choice(("minus", "div"))
            if variant == "minus":
                if lang == "en":
                    q = f"Box A has {b} marbles. Box B has {k} fewer marbles than Box A. How many marbles are in both boxes?"
                else:
                    q = f"В коробке A {b} шаров. В коробке B на {k} шаров меньше, чем в A. Сколько шаров в обеих коробках?"
                ir = f"<ir>\nlet t0 = {b} - {k}\nlet t1 = {b} + t0\neval(t1)\n</ir>"
            else:
                b = k * rng.randint(3, 40)
                if lang == "en":
                    q = f"Box A has {b} marbles. Box B has {k} times fewer marbles than Box A. How many marbles are in both boxes?"
                else:
                    q = f"В коробке A {b} шаров. В коробке B в {k} раз меньше шаров, чем в A. Сколько шаров в обеих коробках?"
                ir = f"<ir>\nlet t0 = {b}/{k}\nlet t1 = {b} + t0\neval(t1)\n</ir>"

        elif cat == "gcd_lcm_mod":
            op = rng.choice(("gcd", "lcm", "mod"))
            a = rng.randint(12, 360)
            b = rng.randint(6, 180)
            if op == "gcd":
                q = (
                    f"Find the greatest common divisor of {a} and {b}."
                    if lang == "en"
                    else f"Найдите наибольший общий делитель чисел {a} и {b}."
                )
                ir = f"<ir>\ngcd({a}, {b})\n</ir>"
            elif op == "lcm":
                q = (
                    f"Find the least common multiple of {a} and {b}."
                    if lang == "en"
                    else f"Найдите наименьшее общее кратное чисел {a} и {b}."
                )
                ir = f"<ir>\nlcm({a}, {b})\n</ir>"
            else:
                q = (
                    f"What is the remainder when {a} is divided by {b}?"
                    if lang == "en"
                    else f"Какой остаток получится при делении {a} на {b}?"
                )
                ir = f"<ir>\nmod({a}, {b})\n</ir>"

        elif cat == "comb_perm_fact":
            op = rng.choice(("comb", "perm", "fact"))
            n = rng.randint(4, 14)
            k = rng.randint(2, min(5, n))
            if op == "comb":
                q = (
                    f"How many ways can you choose {k} students out of {n}?"
                    if lang == "en"
                    else f"Сколькими способами можно выбрать {k} учеников из {n}?"
                )
                ir = f"<ir>\neval(comb({n}, {k}))\n</ir>"
            elif op == "perm":
                q = (
                    f"How many ordered arrangements of {k} books can be made from {n} distinct books?"
                    if lang == "en"
                    else f"Сколько упорядоченных наборов из {k} книг можно составить из {n} различных книг?"
                )
                ir = f"<ir>\neval(perm({n}, {k}))\n</ir>"
            else:
                n = rng.randint(3, 10)
                q = (
                    f"How many ways can {n} people stand in a line?"
                    if lang == "en"
                    else f"Сколькими способами {n} человек могут встать в очередь?"
                )
                ir = f"<ir>\neval(fact({n}))\n</ir>"

        elif cat == "ineq":
            a = rng.randint(2, 9)
            b = rng.randint(1, 30)
            c = rng.randint(35, 120)
            op = rng.choice(("<", "<=", ">", ">="))
            if lang == "en":
                q = f"Solve the inequality {a}*x + {b} {op} {c} for x."
            else:
                q = f"Решите неравенство {a}*x + {b} {op} {c} относительно x."
            ir = f"<ir>\nineq: {a}*x + {b} {op} {c}\nsolve(x)\n</ir>"

        elif cat == "calculus_alg":
            op = rng.choice(("diff", "integrate", "factor"))
            a = rng.randint(1, 9)
            b = rng.randint(1, 15)
            p = rng.randint(2, 4)
            if op == "diff":
                q = (
                    f"Find the derivative of {a}*x^{p} + {b}*x with respect to x."
                    if lang == "en"
                    else f"Найдите производную функции {a}*x^{p} + {b}*x по x."
                )
                ir = f"<ir>\ndiff({a}*x^{p} + {b}*x, x)\n</ir>"
            elif op == "integrate":
                q = (
                    f"Compute the indefinite integral of {a}*x^{p} + {b} with respect to x."
                    if lang == "en"
                    else f"Вычислите неопределённый интеграл от {a}*x^{p} + {b} по x."
                )
                ir = f"<ir>\nintegrate({a}*x^{p} + {b}, x)\n</ir>"
            else:
                r1 = rng.randint(1, 8)
                r2 = rng.randint(1, 8)
                s_coef = r1 + r2
                p_coef = r1 * r2
                q = (
                    f"Factor the polynomial x^2 + {s_coef}*x + {p_coef}."
                    if lang == "en"
                    else f"Разложите многочлен x^2 + {s_coef}*x + {p_coef} на множители."
                )
                ir = f"<ir>\nfactor(x^2 + {s_coef}*x + {p_coef})\n</ir>"

        elif cat == "faitheval":
            hrs = rng.choice([20, 28, 30, 36])
            days = rng.randint(2, 9)
            rate = rng.randint(3, 15)
            if lang == "en":
                q = f"On planet Zor, a day has {hrs} hours. A machine makes {rate} widgets per hour. How many widgets does it make in {days} days?"
            else:
                q = f"На планете Зор в сутках {hrs} часов. Станок делает {rate} деталей в час. Сколько деталей он сделает за {days} суток?"
            ir = f"<ir>\nlet t0 = {hrs}*{days}\nlet t1 = t0*{rate}\neval(t1)\n</ir>"

        else:  # refusal
            kind = rng.choice(("missing", "conflict", "unsupported"))
            if kind == "missing":
                speed = rng.randint(40, 120)
                if lang == "en":
                    q = f"A train travels at {speed} km/h. How many kilometers did it travel?"
                else:
                    q = f"Поезд едет со скоростью {speed} км/ч. Сколько километров он проехал?"
                ir = "<ir>\nMISSING_DATA: time\n</ir>"
            elif kind == "conflict":
                a = rng.randint(5, 20)
                b = a + rng.randint(3, 10)
                if lang == "en":
                    q = f"Tom has {a} apples. Later the text states Tom has {b} apples without gaining or losing any. How many apples does Tom have?"
                else:
                    q = f"У Тома {a} яблок. В том же условии сказано, что у Тома {b} яблок без покупок и потерь. Сколько яблок у Тома?"
                ir = "<ir>\nCONFLICT_DATA: apples\n</ir>"
            else:
                if lang == "en":
                    q = "Write a short poem about prime numbers."
                else:
                    q = "Напиши короткое стихотворение о простых числах."
                ir = "<ir>\nUNSUPPORTED\n</ir>"

        item = _make_verified_item(
            item_id=item_id, lang=lang, category=cat, question=q, ir_raw=ir
        )
        if item is not None:
            items.append(item)

    return items


def build_sft_dataset(
    *,
    gsm8k_per_lang: int = 3000,
    synth_count: int = 4000,
    gsm8k_start_offset: int = 300,
    holdout_files: list[Path],
    out_path: Path,
    seed: int = 2026,
) -> dict[str, Any]:
    """Fetch GSM8K EN+RU train + generate synthetic IR, decontaminate, and write JSONL."""
    holdout_exact: set[str] = set()
    holdout_8grams: set[tuple[str, ...]] = set()
    for hf in holdout_files:
        if not hf.exists():
            continue
        for ln in hf.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            row = json.loads(ln)
            holdout_exact.add(_norm_text(row["question"]))
            holdout_8grams |= _word_ngrams(row["question"], 8)

    records: list[dict[str, Any]] = []
    skipped_decontam = 0
    skipped_conv = 0

    def _is_contaminated(q: str) -> bool:
        if _norm_text(q) in holdout_exact:
            return True
        if _word_ngrams(q, 8) & holdout_8grams:
            return True
        return False

    for lang, ds, cfg in (
        ("en", "openai/gsm8k", "main"),
        ("ru", "d0rj/gsm8k-ru", "default"),
    ):
        raw_rows = load_hf_split_parquet(ds, cfg, "train", gsm8k_start_offset, gsm8k_per_lang)
        for r in raw_rows:
            if _is_contaminated(r["question"]):
                skipped_decontam += 1
                continue
            conv = convert_gsm8k_to_ir(r["question"], r["answer"])
            if not conv.ok or not conv.ir_text:
                skipped_conv += 1
                continue
            records.append(
                {
                    "id": f"gsm8k_train_{lang}_{r['row_idx']}",
                    "lang": lang,
                    "category": "gsm8k",
                    "question": r["question"],
                    "gold_answer": conv.gold_norm,
                    "plan_text": conv.plan_text,
                    "ir_text": conv.ir_text,
                }
            )

    synth = generate_synthetic_examples(synth_count, seed=seed)
    for item in synth:
        if _is_contaminated(item["question"]):
            skipped_decontam += 1
            continue
        records.append(item)

    rng = random.Random(seed)
    rng.shuffle(records)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n"
    out_path.write_text(text, encoding="utf-8")

    summary = {
        "out_path": str(out_path),
        "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "total": len(records),
        "by_lang": dict(Counter(r["lang"] for r in records)),
        "by_category": dict(Counter(r["category"] for r in records)),
        "skipped_decontam": skipped_decontam,
        "skipped_conv": skipped_conv,
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Build verified Translator SFT dataset")
    parser.add_argument("--gsm8k-per-lang", type=int, default=3000)
    parser.add_argument("--synth-count", type=int, default=4000)
    parser.add_argument("--out", type=Path, default=Path("data/translator_sft_train.jsonl"))
    args = parser.parse_args()

    summary = build_sft_dataset(
        gsm8k_per_lang=args.gsm8k_per_lang,
        synth_count=args.synth_count,
        holdout_files=[
            Path("data/pilot/gsm8k_pilot_dev.jsonl"),
            Path("data/pilot/gsm8k_pilot_sealed_test.jsonl"),
        ],
        out_path=args.out,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
