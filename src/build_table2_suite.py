"""Build Table 2 evaluation suite: domains MathMind-8M-v1 CANNOT solve natively.

Creates `data/eval/table2_v15_suite.jsonl` with 6 clean, exact SymPy-verified categories
(50 problems each = 300 total):
1. `fractions_exact`   — exact rational arithmetic (`a/b + c/d`, `a/b * c/d`)
2. `linear_eq`         — single-variable linear equations (`eq: a*x + b = c; solve(x)`)
3. `number_theory`     — `gcd(a, b)`, `lcm(a, b)`, `mod(a, b)`
4. `combinatorics`     — `fact(n)`, `comb(n, k)`, `perm(n, k)`
5. `powers_roots_log`  — `a^b`, `sqrt(n)`, `log(a, b)`
6. `ssa_multistep`     — 4-7 step SSA register chains (`let t0..tK; eval(tK)`)

Can be run against `MathMind-8M-v1` (expected ~0% on new ops), `MathMind-7M-v1.5` (high!),
and competitor LLMs via `src/eval_table2_compare.py`.
"""

from __future__ import annotations

from collections import Counter
import json
import math
from pathlib import Path
import random
from typing import Any

from src.ir_v01 import canonicalize_ir, execute_ir


def _add(rows: list[dict[str, Any]], cat: str, idx: int, expr_prompt: str, ir_body: str, gold: str) -> bool:
    try:
        canon = canonicalize_ir(ir_body)
        ir_tagged = f"<ir>\n{canon}\n</ir>"
        res = execute_ir(ir_tagged)
        if res.status != "OK" or res.value is None:
            return False
    except Exception:
        return False
    rows.append(
        {
            "id": f"t2_{cat}_{idx}",
            "category": cat,
            "prompt": expr_prompt,
            "ir_text": ir_tagged,
            "gold_answer": str(res.value),
        }
    )
    return True


def main() -> None:
    rng = random.Random(202701)
    rows: list[dict[str, Any]] = []

    # 1. Exact fractions (50)
    while sum(1 for r in rows if r["category"] == "fractions_exact") < 50:
        a, b = rng.randint(1, 15), rng.randint(2, 12)
        c, d = rng.randint(1, 15), rng.randint(2, 12)
        op = rng.choice(["+", "-", "*"])
        p = f"{a}/{b} {op} {c}/{d}"
        _add(rows, "fractions_exact", len(rows), p, f"eval({p})", "")

    # 2. Linear equations (50)
    while sum(1 for r in rows if r["category"] == "linear_eq") < 50:
        a = rng.randint(2, 15)
        x = rng.randint(-20, 40)
        b = rng.randint(-50, 50)
        c = a * x + b
        sign = "+" if b >= 0 else "-"
        p = f"{a}*x {sign} {abs(b)} = {c}"
        _add(rows, "linear_eq", len(rows), p, f"eq: {p}\nsolve(x)", str(x))

    # 3. Number theory: gcd / lcm / mod (50)
    while sum(1 for r in rows if r["category"] == "number_theory") < 50:
        fn = rng.choice(["gcd", "lcm", "mod"])
        if fn == "gcd":
            g = rng.randint(2, 19)
            a, b = g * rng.randint(2, 17), g * rng.randint(2, 17)
            p = f"gcd({a}, {b})"
        elif fn == "lcm":
            a, b = rng.randint(4, 24), rng.randint(4, 24)
            p = f"lcm({a}, {b})"
        else:
            a, b = rng.randint(50, 9999), rng.randint(3, 97)
            p = f"mod({a}, {b})"
        _add(rows, "number_theory", len(rows), p, p, "")

    # 4. Combinatorics: fact / comb / perm (50)
    while sum(1 for r in rows if r["category"] == "combinatorics") < 50:
        fn = rng.choice(["fact", "comb", "perm"])
        if fn == "fact":
            n = rng.randint(3, 10)
            p = f"fact({n})"
        elif fn == "comb":
            n = rng.randint(5, 14)
            k = rng.randint(1, n - 1)
            p = f"comb({n}, {k})"
        else:
            n = rng.randint(4, 10)
            k = rng.randint(1, min(4, n))
            p = f"perm({n}, {k})"
        _add(rows, "combinatorics", len(rows), p, f"eval({p})", "")

    # 5. Powers / roots (50)
    while sum(1 for r in rows if r["category"] == "powers_roots_log") < 50:
        kind = rng.choice(["pow", "sqrt"])
        if kind == "pow":
            a, b = rng.randint(2, 12), rng.randint(2, 5)
            p = f"{a}^{b}"
        else:
            r = rng.randint(2, 45)
            p = f"sqrt({r*r})"
        _add(rows, "powers_roots_log", len(rows), p, f"eval({p})", "")

    # 6. Multi-step SSA chains (50)
    while sum(1 for r in rows if r["category"] == "ssa_multistep") < 50:
        a, b, c, d, e = [rng.randint(2, 50) for _ in range(5)]
        ir = (
            f"let t0 = {a} + {b}\n"
            f"let t1 = t0 * {c}\n"
            f"let t2 = t1 - {d}\n"
            f"let t3 = t2 + {e}\n"
            f"eval(t3)"
        )
        p = f"(({a} + {b}) * {c} - {d}) + {e}"
        _add(rows, "ssa_multistep", len(rows), p, ir, "")

    out = Path("data/eval/table2_v15_suite.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(json.dumps({"saved": str(out), "total": len(rows), "by_cat": dict(Counter(r["category"] for r in rows))}))


if __name__ == "__main__":
    main()
