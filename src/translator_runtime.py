"""Unified Translator v3 runtime implementing PLAN_MATH_TRANSLATOR.md technologies:

1) Pure-expression Bypass (skips LLM completely on direct arithmetic/equations/gcd/lcm/mod/sqrt)
2) Number Masking / De-lexicalization (protects multi-digit numbers from copying errors)
3) GBNF grammar export (`ir_v01.gbnf`) for `llama.cpp` / `llguidance` constrained decoding
4) Jump-Forward deterministic tag/prefix helpers
5) 1-shot Logic-LM / MathForm retry prompt builder on parse/solver errors
6) SymPy Cluster Entropy (`k=4..8`) symbolic equivalence voting & abstention detector
7) Vocabulary Trimming audit (counts used token IDs in the 151k Qwen3 vocabulary)
"""

from __future__ import annotations

from collections import Counter
import json
import math
from pathlib import Path
import re
from typing import Any

from src.ir_v01 import IRParseError, canonicalize_ir, equiv_sympy, execute_ir, extract_ir_block

# ---------------------------------------------------------------------------
# 1. Bypass (pure math expressions / equations skip LLM entirely)
# ---------------------------------------------------------------------------
_PURE_EXPR_RE = re.compile(r"^\s*[\d\s+\-*/%^().,xXyYzZ=]+\s*$")
_PURE_FUNC_RE = re.compile(
    r"^\s*(?:gcd|lcm|mod|sqrt|abs|fact|comb|perm|log|solve|eval|diff|integrate|simplify|factor)\s*\([^;]+\)\s*$",
    re.IGNORECASE,
)
_CYR_OR_ALPHA_WORD_RE = re.compile(r"[а-яА-ЯёЁa-zA-Z]{2,}")


def try_bypass(text: str) -> str | None:
    """Return canonical `<ir>...</ir>` if input is a pure math expression/equation, else None."""
    s = (text or "").strip().replace(",", ".")
    if not s:
        return None
    if _PURE_FUNC_RE.match(s):
        if s.lower().startswith(("eval(", "solve(", "diff(", "gcd(", "lcm(", "mod(", "integrate(", "simplify(", "factor(")):
            return f"<ir>\n{s}\n</ir>"
        return f"<ir>\neval({s})\n</ir>"
    # Equation like `3x + 5 = 20` or `2*x - 7 = 15`
    if "=" in s and s.count("=") == 1 and _PURE_EXPR_RE.match(s):
        # Insert implicit multiplication `3x -> 3*x`
        eq = re.sub(r"(\d)\s*([xXyYzZ])", r"\1*\2", s)
        lhs, rhs = [p.strip() for p in eq.split("=", 1)]
        if lhs and rhs:
            var = "x"
            for v in ("x", "y", "z"):
                if v in eq.lower():
                    var = v
                    break
            return f"<ir>\neq: {lhs} = {rhs}\nsolve({var})\n</ir>"
    # Pure arithmetic expression with digits and at least one operator
    if _PURE_EXPR_RE.match(s) and re.search(r"[+\-*/%^]", s) and not re.search(r"[xXyYzZ]", s):
        return f"<ir>\neval({s})\n</ir>"
    return None


# ---------------------------------------------------------------------------
# 2. Number Masking / De-lexicalization (anchors multi-digit numbers)
# ---------------------------------------------------------------------------
_NUM_RE = re.compile(r"(?<![a-zA-Z_])(\d{3,}(?:\.\d+)?|\d+\.\d+)(?![a-zA-Z_])")
_IMPLICIT_SAFE = {"100", "1000", "360", "365"}


def mask_numbers(text: str) -> tuple[str, dict[str, str]]:
    """Replace 3+ digit or decimal numbers with `@N0`, `@N1`, ... (keeps 100/1000/360/365)."""
    mapping: dict[str, str] = {}
    rev: dict[str, str] = {}

    def _repl(m: re.Match[str]) -> str:
        val = m.group(1)
        if val in _IMPLICIT_SAFE:
            return val
        if val in rev:
            return rev[val]
        key = f"@N{len(mapping)}"
        mapping[key] = val
        rev[val] = key
        return key

    return _NUM_RE.sub(_repl, text), mapping


def unmask_numbers(text: str, mapping: dict[str, str]) -> str:
    """Restore `@N0`, `@N1`, ... back to original numeric strings."""
    out = text
    for key in sorted(mapping.keys(), key=len, reverse=True):
        out = out.replace(key, mapping[key])
    return out


# ---------------------------------------------------------------------------
# 3. GBNF Grammar for llama.cpp / llguidance constrained decoding
# ---------------------------------------------------------------------------
IR_V01_GBNF = r'''root ::= plan? ws "<ir>" nl (status | stmt+) "</ir>" ws
plan ::= "<plan>" [^<]* "</plan>"
status ::= ("UNSUPPORTED" | "MISSING_DATA" (":" [^\n]+)?) nl
stmt ::= (assign | eq | ineq | query) nl
assign ::= "let" ws reg ws "=" ws expr
eq ::= "eq:" ws expr ws "=" ws expr
ineq ::= "ineq:" ws expr ws ("<=" | ">=" | "<" | ">") ws expr
query ::= ("eval(" expr ")" | "solve(" var ")" | "gcd(" expr "," expr ")" | "lcm(" expr "," expr ")" | "mod(" expr "," expr ")")
reg ::= "t" ([0-9] | [12][0-9] | "30" | "31")
var ::= "x" | "y" | "z"
expr ::= term (ws ("+" | "-") ws term)*
term ::= factor (ws ("*" | "/" | "%") ws factor)*
factor ::= unary (ws "^" ws factor)?
unary ::= ("-" | "+")? atom
atom ::= number | reg | var | "(" ws expr ws ")" | func
func ::= ("sqrt" | "abs" | "fact" | "comb" | "perm" | "log") "(" ws expr (ws "," ws expr)* ws ")"
number ::= [0-9]+ ("." [0-9]+)?
ws ::= [ \t]*
nl ::= "\n"
'''


def export_gbnf(out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(IR_V01_GBNF, encoding="utf-8")
    return out_path


# ---------------------------------------------------------------------------
# 4. Jump-Forward Deterministic Prefixes
# ---------------------------------------------------------------------------
JUMP_FORWARD_TAGS = (
    "<plan>\n",
    "</plan>\n<ir>\n",
    "</ir>",
)


# ---------------------------------------------------------------------------
# 5. 1-shot Logic-LM / MathForm Retry Prompt
# ---------------------------------------------------------------------------
def build_retry_prompt(question: str, bad_output: str, error_msg: str) -> str:
    return (
        f"Original problem:\n{question}\n\n"
        f"Your previous output failed verification ({error_msg}):\n{bad_output[:400]}\n\n"
        "Fix the mistake and output ONLY a valid <plan>...</plan> and strict SSA <ir>...</ir>."
    )


# ---------------------------------------------------------------------------
# 6. SymPy Cluster Entropy Voting (k=4..8)
# ---------------------------------------------------------------------------
def sympy_cluster_vote(raw_candidates: list[str], entropy_threshold: float = 0.85) -> dict[str, Any]:
    """Cluster candidate outputs by SymPy equivalence and compute Shannon entropy.

    Returns winning IR/value, cluster counts, normalized entropy [0, 1], and `needs_clarification`.
    """
    clusters: list[dict[str, Any]] = []
    parsed_n = 0
    for raw in raw_candidates:
        try:
            ir_raw = extract_ir_block(raw)
            canon = canonicalize_ir(ir_raw)
            res = execute_ir(f"<ir>\n{canon}\n</ir>")
            if res.status != "OK" or res.value is None:
                continue
            val = str(res.value)
        except Exception:
            continue
        parsed_n += 1
        matched = False
        for cl in clusters:
            try:
                if equiv_sympy(val, cl["value"]):
                    cl["count"] += 1
                    cl["irs"].append(f"<ir>\n{canon}\n</ir>")
                    matched = True
                    break
            except Exception:
                if val == cl["value"]:
                    cl["count"] += 1
                    cl["irs"].append(f"<ir>\n{canon}\n</ir>")
                    matched = True
                    break
        if not matched:
            clusters.append({"value": val, "count": 1, "irs": [f"<ir>\n{canon}\n</ir>"]})

    if not clusters:
        return {
            "status": "NO_VALID_CANDIDATE",
            "value": None,
            "ir_text": None,
            "parsed": 0,
            "total": len(raw_candidates),
            "entropy_norm": 1.0,
            "needs_clarification": True,
            "clusters": [],
        }

    clusters.sort(key=lambda c: c["count"], reverse=True)
    total = sum(c["count"] for c in clusters)
    if len(clusters) == 1:
        h_norm = 0.0
    else:
        h = -sum((c["count"] / total) * math.log2(c["count"] / total) for c in clusters)
        h_norm = h / math.log2(len(clusters))

    win = clusters[0]
    return {
        "status": "OK",
        "value": win["value"],
        "ir_text": win["irs"][0],
        "parsed": parsed_n,
        "total": len(raw_candidates),
        "winner_share": round(win["count"] / total, 4),
        "entropy_norm": round(h_norm, 4),
        "needs_clarification": h_norm >= entropy_threshold and win["count"] / total < 0.6,
        "clusters": [{"value": c["value"], "count": c["count"]} for c in clusters],
    }


# ---------------------------------------------------------------------------
# 7. Vocabulary Trimming Audit (non-destructive measurement on 151k Qwen3 vocab)
# ---------------------------------------------------------------------------
def audit_vocab_usage(tokenizer: Any, jsonl_paths: list[Path], max_rows_per_file: int = 10000) -> dict[str, Any]:
    used: Counter[int] = Counter()
    total_rows = 0
    for p in jsonl_paths:
        if not p.exists():
            continue
        with p.open(encoding="utf-8") as f:
            for i, ln in enumerate(f):
                if i >= max_rows_per_file:
                    break
                if not ln.strip():
                    continue
                r = json.loads(ln)
                txt = " ".join(str(r.get(k, "")) for k in ("question", "plan_text", "ir_text"))
                for tid in tokenizer.encode(txt, add_special_tokens=False):
                    used[tid] += 1
                total_rows += 1
    vocab_size = len(tokenizer)
    unique_used = len(used)
    return {
        "vocab_size": vocab_size,
        "rows_scanned": total_rows,
        "unique_tokens_used": unique_used,
        "unused_tokens": vocab_size - unique_used,
        "trim_ratio_pct": round(100.0 * (vocab_size - unique_used) / max(1, vocab_size), 2),
        "est_lm_head_saving_mb_fp16": round((vocab_size - unique_used) * 2048 * 2 / (1024 * 1024), 1),
    }


def main() -> None:
    from transformers import AutoTokenizer

    # Self-test bypass, number masking, GBNF export, cluster entropy, vocab audit
    assert try_bypass("25 + 3*(7-2)") == "<ir>\neval(25 + 3*(7-2))\n</ir>"
    assert try_bypass("3x + 5 = 20") == "<ir>\neq: 3*x + 5 = 20\nsolve(x)\n</ir>"
    assert try_bypass("Сколько яблок у Пети?") is None

    masked, mp = mask_numbers("У Ани 48392 рубля и 100 копеек, цена 12.5")
    assert unmask_numbers(masked, mp) == "У Ани 48392 рубля и 100 копеек, цена 12.5"

    gbnf_path = export_gbnf(Path("runs/translator_v3_qwen3_1_7b_final/ir_v01.gbnf"))

    vote = sympy_cluster_vote(
        [
            "<ir>\nlet t0 = 6*7\neval(t0)\n</ir>",
            "<ir>\nlet t0 = 40+2\neval(t0)\n</ir>",
            "<ir>\nlet t0 = 6*8\neval(t0)\n</ir>",
        ]
    )
    assert vote["value"] == "42" and vote["clusters"][0]["count"] == 2

    tok = AutoTokenizer.from_pretrained("runs/translator_v3_qwen3_1_7b_final")
    vocab_report = audit_vocab_usage(
        tok,
        [
            Path("data/distill_v3/qwen4_35b_verified.jsonl"),
            Path("data/eval/mgsm_ru.jsonl"),
            Path("data/pilot/gsm8k_pilot_dev.jsonl"),
        ],
    )
    out = {
        "bypass_selftest": "OK",
        "number_masking_selftest": "OK",
        "gbnf_exported": str(gbnf_path),
        "cluster_entropy_selftest": vote,
        "vocab_trim_audit": vocab_report,
    }
    Path("runs/translator_v3_runtime_audit.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
