"""Step 6: End-to-end `IR v0.1 executor -> MathMind-8M-v1.5 INT8 ONNX` + Error Attribution.

Supports:
- Executing any `IR v0.1` program (`let t0 = ...; eval(tK)`) step-by-step on CPU via
  `MathMind-8M-v1.5 INT8 ONNX` (`runs/onnx/mathmind_8m_v15_stage_a_plus_int8.onnx`).
- Clean separation of:
    - `OK_MATHMIND` (pure-integer IR solved correctly by MathMind-8M-v1.5)
    - `CORE_ERR` (pure-integer IR valid & SymPy-correct, but MathMind-8M-v1.5 erred)
    - `UNSUPPORTED_STAGE_A` (SymPy-correct, but uses fractions/decimals/equations/powers)
    - `TRANSLATION_ERR` (IR parse error or SymPy disagrees with gold answer)
- Real CPU wall-clock latency per problem.
"""

from __future__ import annotations

import argparse
import ast
from collections import Counter
from fractions import Fraction
import json
from pathlib import Path
import re
import time
from typing import Any

import onnxruntime as ort
import sympy as sp

from src.export_onnx import generate_onnx
from src.ir_v01 import IRParseError, canonicalize_ir, equiv_sympy, execute_ir, extract_ir_block
from src.v15_ssa import MathTokenizerV15
from src.v15_wave2 import MathTokenizerV15W2


_LET_RE = re.compile(r"^\s*let\s+(t\d+)\s*=\s*(.+?)\s*$")
_EVAL_RE = re.compile(r"^\s*eval\(\s*(.+?)\s*\)\s*$")
_REG_RE = re.compile(r"\b(t\d+)\b")


def _check_pure_int_expr(expr: str) -> tuple[bool, int | None, str]:
    """Verify `expr` uses only exact integer `+ - * /` (no floats, symbols, powers, or non-exact div)."""
    try:
        tree = ast.parse(expr, mode="eval").body
    except SyntaxError:
        return False, None, "syntax"

    def _eval(node: ast.AST) -> tuple[bool, int | None, str]:
        if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
            return True, int(node.value), "ok"
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            ok, v, reason = _eval(node.operand)
            if not ok or v is None:
                return False, None, reason
            return True, (-v if isinstance(node.op, ast.USub) else v), "ok"
        if isinstance(node, ast.BinOp):
            ok_l, lv, rl = _eval(node.left)
            if not ok_l or lv is None:
                return False, None, rl
            ok_r, rv, rr = _eval(node.right)
            if not ok_r or rv is None:
                return False, None, rr
            if isinstance(node.op, ast.Add):
                return True, lv + rv, "ok"
            if isinstance(node.op, ast.Sub):
                return True, lv - rv, "ok"
            if isinstance(node.op, ast.Mult):
                return True, lv * rv, "ok"
            if isinstance(node.op, ast.Div):
                if rv == 0:
                    return False, None, "div0"
                if lv % rv != 0:
                    return False, None, "non_exact_div"
                return True, lv // rv, "ok"
            return False, None, f"op_{type(node.op).__name__}"
        return False, None, f"node_{type(node).__name__}"

    return _eval(tree)


def _check_rational_expr(expr: str) -> tuple[bool, Fraction | None, str]:
    """Verify `expr` uses only exact rational `+ - * /` (ints, floats as exact fractions, non-exact div)."""
    try:
        tree = ast.parse(expr, mode="eval").body
    except SyntaxError:
        return False, None, "syntax"

    def _eval(node: ast.AST) -> tuple[bool, Fraction | None, str]:
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return True, Fraction(str(node.value)), "ok"
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            ok, v, reason = _eval(node.operand)
            if not ok or v is None:
                return False, None, reason
            return True, (-v if isinstance(node.op, ast.USub) else v), "ok"
        if isinstance(node, ast.BinOp):
            ok_l, lv, rl = _eval(node.left)
            if not ok_l or lv is None:
                return False, None, rl
            ok_r, rv, rr = _eval(node.right)
            if not ok_r or rv is None:
                return False, None, rr
            if isinstance(node.op, ast.Add):
                return True, lv + rv, "ok"
            if isinstance(node.op, ast.Sub):
                return True, lv - rv, "ok"
            if isinstance(node.op, ast.Mult):
                return True, lv * rv, "ok"
            if isinstance(node.op, ast.Div):
                if rv == 0:
                    return False, None, "div0"
                return True, lv / rv, "ok"
            return False, None, f"op_{type(node.op).__name__}"
        return False, None, f"node_{type(node).__name__}"

    return _eval(tree)


def _normalize_decimals_to_fracs(expr: str) -> str:
    """Rewrite decimal literals (e.g. `0.25`, `1.5`) as exact rational `(1/4)`, `(3/2)` for MathMind."""
    def _rep(m: re.Match[str]) -> str:
        f = Fraction(m.group(0))
        return str(f.numerator) if f.denominator == 1 else f"({f.numerator}/{f.denominator})"

    return re.sub(r"(?<![A-Za-z0-9_])\d+\.\d+", _rep, expr)


class MathMindV15Executor:
    """CPU INT8 ONNX executor for pure-integer or Stage-B rational `IR v0.1` programs."""

    def __init__(
        self,
        onnx_path: Path,
        meta_path: Path,
        *,
        max_new_tokens: int = 384,
        allow_rational: bool = False,
    ) -> None:
        info = json.loads(meta_path.read_text(encoding="utf-8"))
        cfg = info["config"]
        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess_opts.intra_op_num_threads = 2
        sess_opts.inter_op_num_threads = 1
        sess_opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        self.session = ort.InferenceSession(str(onnx_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])
        meta = info.get("meta", {})
        use_w2 = int(cfg.get("vocab_size", 0)) >= 78 or meta.get("tokenizer") == "MathTokenizerV15W2"
        self.tok: MathTokenizerV15 = MathTokenizerV15W2() if use_w2 else MathTokenizerV15()
        self.n_eff_layers = int(cfg["n_layers"]) * int(cfg["num_loops"])
        self.n_heads = int(cfg["n_heads"])
        self.head_dim = int(cfg["d_model"]) // self.n_heads
        self.digit_token_ids = tuple(int(x) for x in cfg["digit_token_ids"])
        self.abacus_max_pos = int(cfg["abacus_max_pos"])
        self.lparen_id = int(cfg.get("lparen_id", 64))
        self.rparen_id = int(cfg.get("rparen_id", 65))
        self.step_id = int(cfg.get("step_id", 5))
        self.eq_id = int(cfg.get("eq_id", 63))
        self.max_new_tokens = max_new_tokens
        self.allow_rational = allow_rational

    def solve_expr(self, expr: str) -> tuple[int | None, float]:
        out_ids, dt = generate_onnx(
            self.session,
            self.tok,  # type: ignore[arg-type]
            expr,
            n_eff_layers=self.n_eff_layers,
            n_heads=self.n_heads,
            head_dim=self.head_dim,
            digit_token_ids=self.digit_token_ids,
            abacus_max_pos=self.abacus_max_pos,
            lparen_id=self.lparen_id,
            rparen_id=self.rparen_id,
            step_id=self.step_id,
            eq_id=self.eq_id,
            max_new_tokens=self.max_new_tokens,
        )
        if self.tok.eos_id in out_ids:
            out_ids = out_ids[: out_ids.index(self.tok.eos_id)]
        decoded = self.tok.decode(out_ids, skip_special=False)
        pred = self.tok.extract_answer(decoded, reverse_cot_digits=True)
        return pred, dt

    def solve_expr_rational(self, expr: str) -> tuple[Fraction | None, float]:
        out_ids, dt = generate_onnx(
            self.session,
            self.tok,  # type: ignore[arg-type]
            expr,
            n_eff_layers=self.n_eff_layers,
            n_heads=self.n_heads,
            head_dim=self.head_dim,
            digit_token_ids=self.digit_token_ids,
            abacus_max_pos=self.abacus_max_pos,
            lparen_id=self.lparen_id,
            rparen_id=self.rparen_id,
            step_id=self.step_id,
            eq_id=self.eq_id,
            max_new_tokens=self.max_new_tokens,
        )
        if self.tok.eos_id in out_ids:
            out_ids = out_ids[: out_ids.index(self.tok.eos_id)]
        decoded = self.tok.decode(out_ids, skip_special=False)
        pred = self.tok.extract_rational_answer(decoded, reverse_cot_digits=True)
        return pred, dt

    def execute_ir_mathmind(self, ir_text: str) -> tuple[str, int | Fraction | None, float, str]:
        """Execute an `IR v0.1` block using MathMind-8M-v1.5 for every arithmetic step.

        Returns `(status, value, total_cpu_s, detail)` where `status` is one of:
          - `"OK"`
          - `"UNSUPPORTED_STAGE_A"`
          - `"CORE_EXEC_FAIL"`
        """
        try:
            body = extract_ir_block(ir_text)
        except IRParseError as e:
            return "PARSE_ERROR", None, 0.0, str(e)

        lines = [ln.strip() for ln in body.splitlines() if ln.strip()]
        regs: dict[str, int | Fraction] = {}
        total_dt = 0.0

        def _fmt_reg(v: int | Fraction) -> str:
            if isinstance(v, Fraction):
                if v.denominator == 1:
                    return f"({v.numerator})" if v.numerator < 0 else str(v.numerator)
                return f"({v.numerator}/{v.denominator})"
            return f"({v})" if v < 0 else str(v)

        def _subst(expr: str) -> str:
            def _rep(m: re.Match[str]) -> str:
                r = m.group(1)
                if r not in regs:
                    return r
                return _fmt_reg(regs[r])

            out = _REG_RE.sub(_rep, expr)
            return _normalize_decimals_to_fracs(out) if self.allow_rational else out

        def _eval_rhs(sub_rhs: str) -> tuple[str, int | Fraction | None, float, str]:
            if self.allow_rational:
                ok, expected_q, reason = _check_rational_expr(sub_rhs)
                if not ok or expected_q is None:
                    return "UNSUPPORTED_STAGE_A", None, 0.0, reason
                if re.fullmatch(r"-?\d+", sub_rhs.replace(" ", "").strip("()")):
                    return "OK", expected_q, 0.0, "ok"
                pred_q, dt = self.solve_expr_rational(sub_rhs)
                if pred_q is None:
                    return "CORE_EXEC_FAIL", None, dt, f"no_ans on {sub_rhs}"
                return "OK", pred_q, dt, "ok"
            is_int, expected_int, reason = _check_pure_int_expr(sub_rhs)
            if not is_int:
                return "UNSUPPORTED_STAGE_A", None, 0.0, reason
            if re.fullmatch(r"-?\d+", sub_rhs.replace(" ", "").strip("()")):
                return "OK", int(expected_int), 0.0, "ok"  # type: ignore[arg-type]
            pred, dt = self.solve_expr(sub_rhs)
            if pred is None:
                return "CORE_EXEC_FAIL", None, dt, f"no_ans on {sub_rhs}"
            return "OK", pred, dt, "ok"

        final_expr: str | None = None
        for ln in lines:
            m_let = _LET_RE.match(ln)
            if m_let:
                rname, rhs = m_let.group(1), m_let.group(2)
                sub_rhs = _subst(rhs)
                st, val, dt, reason = _eval_rhs(sub_rhs)
                total_dt += dt
                if st != "OK" or val is None:
                    return st, None, total_dt, reason
                regs[rname] = val
                continue

            m_eval = _EVAL_RE.match(ln)
            if m_eval:
                final_expr = m_eval.group(1).strip()
                continue

            # Equations, inequalities, solve(), status lines -> not Stage A/B arithmetic
            return "UNSUPPORTED_STAGE_A", None, total_dt, f"stmt:{ln[:24]}"

        if final_expr is None:
            return "UNSUPPORTED_STAGE_A", None, total_dt, "no_eval"

        if final_expr in regs:
            return "OK", regs[final_expr], total_dt, "ok"

        sub_final = _subst(final_expr)
        st, val, dt, reason = _eval_rhs(sub_final)
        total_dt += dt
        return st, val, total_dt, reason


def evaluate_ir_dataset(
    rows: list[dict[str, Any]],
    executor: MathMindV15Executor,
    *,
    ir_field: str = "ir_text",
) -> dict[str, Any]:
    counts: Counter[str] = Counter()
    lang_counts: dict[str, Counter[str]] = {}
    unsupported_reasons: Counter[str] = Counter()
    core_errors: list[dict[str, Any]] = []
    cpu_times_ms: list[float] = []
    t0 = time.perf_counter()

    for row in rows:
        lang = str(row.get("lang", "en"))
        lc = lang_counts.setdefault(lang, Counter())
        lc["total"] += 1
        gold_str = str(row["gold_answer"])
        gold_val = (
            sp.Rational(gold_str)
            if ("." in gold_str or "/" in gold_str)
            else sp.Integer(gold_str)
        )
        ir_raw = row.get(ir_field)
        if not ir_raw:
            counts["NO_IR"] += 1
            lc["NO_IR"] += 1
            continue

        # 1. SymPy oracle on IR
        try:
            canon = canonicalize_ir(f"<ir>\n{extract_ir_block(ir_raw)}\n</ir>")
            sym_res = execute_ir(canon, timeout_s=0.25)
            sym_ok = sym_res.status == "OK" and equiv_sympy(sym_res.value, gold_val, timeout_s=0.25)
        except Exception:
            sym_ok = False

        if not sym_ok:
            counts["TRANSLATION_ERR"] += 1
            lc["TRANSLATION_ERR"] += 1
            continue

        counts["SYMPY_OK"] += 1
        lc["SYMPY_OK"] += 1

        # 2. MathMind-8M-v1.5 INT8 ONNX on IR
        mm_status, mm_val, dt_s, detail = executor.execute_ir_mathmind(canon)
        if mm_status == "UNSUPPORTED_STAGE_A":
            counts["UNSUPPORTED_STAGE_A"] += 1
            lc["UNSUPPORTED_STAGE_A"] += 1
            unsupported_reasons[detail] += 1
            continue

        cpu_times_ms.append(dt_s * 1000.0)
        counts["STAGE_A_ELIGIBLE"] += 1
        lc["STAGE_A_ELIGIBLE"] += 1
        mm_sym = (
            sp.Rational(mm_val.numerator, mm_val.denominator)
            if isinstance(mm_val, Fraction)
            else (sp.Integer(mm_val) if mm_val is not None else None)
        )
        if mm_status == "OK" and mm_sym is not None and equiv_sympy(mm_sym, gold_val, timeout_s=0.15):
            counts["OK_MATHMIND"] += 1
            lc["OK_MATHMIND"] += 1
        else:
            counts["CORE_ERR"] += 1
            lc["CORE_ERR"] += 1
            core_errors.append(
                {
                    "id": row.get("id"),
                    "lang": row.get("lang"),
                    "gold": gold_str,
                    "pred": str(mm_val) if isinstance(mm_val, Fraction) else mm_val,
                    "status": mm_status,
                    "detail": detail,
                    "ir": canon,
                }
            )

    eligible = counts["STAGE_A_ELIGIBLE"]
    mm_ok = counts["OK_MATHMIND"]
    sym_ok_n = counts["SYMPY_OK"]
    n_total = len(rows)

    by_lang: dict[str, dict[str, Any]] = {}
    for lang, lc in sorted(lang_counts.items()):
        lt = lc["total"]
        le = lc["STAGE_A_ELIGIBLE"]
        lm = lc["OK_MATHMIND"]
        ls = lc["SYMPY_OK"]
        lu = lc["UNSUPPORTED_STAGE_A"]
        by_lang[lang] = {
            "total": lt,
            "sympy_ok": ls,
            "sympy_acc": round(ls / max(1, lt), 4),
            "stage_a_eligible": le,
            "mathmind_ok": lm,
            "mathmind_acc_on_eligible": round(lm / max(1, le), 4),
            "e2e_mathmind_acc_all": round(lm / max(1, lt), 4),
            "e2e_hybrid_acc_all": round((lm + lu) / max(1, lt), 4),
            "core_err": lc["CORE_ERR"],
        }

    return {
        "total": n_total,
        "ir_field": ir_field,
        "sympy_ok": sym_ok_n,
        "sympy_acc": round(sym_ok_n / max(1, n_total), 4),
        "stage_a_eligible": eligible,
        "stage_a_coverage_of_sympy_ok": round(eligible / max(1, sym_ok_n), 4),
        "mathmind_ok": mm_ok,
        "mathmind_acc_on_eligible": round(mm_ok / max(1, eligible), 4),
        "e2e_mathmind_acc_all": round(mm_ok / max(1, n_total), 4),
        "e2e_hybrid_acc_all": round((mm_ok + counts["UNSUPPORTED_STAGE_A"]) / max(1, n_total), 4),
        "by_lang": by_lang,
        "error_attribution": {
            "TRANSLATION_ERR": counts["TRANSLATION_ERR"] + counts["NO_IR"],
            "CORE_ERR": counts["CORE_ERR"],
            "UNSUPPORTED_STAGE_A": counts["UNSUPPORTED_STAGE_A"],
        },
        "unsupported_reasons": dict(unsupported_reasons.most_common(10)),
        "avg_mathmind_cpu_ms": round(sum(cpu_times_ms) / max(1, len(cpu_times_ms)), 1),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "core_error_samples": core_errors[:15],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jsonl", type=str, default="data/pilot/gsm8k_pilot_dev.jsonl")
    ap.add_argument("--ir-field", type=str, default="ir_text")
    ap.add_argument("--onnx", type=str, default="runs/onnx/mathmind_8m_v15_stage_a_plus_int8.onnx")
    ap.add_argument("--meta", type=str, default="runs/onnx/mathmind_8m_v15_stage_a_plus_onnx_meta.json")
    ap.add_argument("--out-json", type=str, default="runs/e2e_v15_gold_ir_dev.json")
    ap.add_argument("--allow-rational", action="store_true")
    args = ap.parse_args()

    with Path(args.jsonl).open(encoding="utf-8") as f:
        rows = [json.loads(ln) for ln in f if ln.strip()]

    ex = MathMindV15Executor(Path(args.onnx), Path(args.meta), allow_rational=args.allow_rational)
    rep = evaluate_ir_dataset(rows, ex, ir_field=args.ir_field)

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(rep, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in rep.items() if k != "core_error_samples"}, ensure_ascii=False, indent=2))
    if rep["core_error_samples"]:
        print(f"\nFirst {min(5, len(rep['core_error_samples']))} CORE_ERR samples:")
        for err in rep["core_error_samples"][:5]:
            print(f"  - {err['id']}: gold={err['gold']} pred={err['pred']} ({err['detail']})")


if __name__ == "__main__":
    main()
