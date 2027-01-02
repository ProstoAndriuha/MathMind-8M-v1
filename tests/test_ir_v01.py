"""Unit tests for the unified symbolic IR v0.1 parser and SymPy executor."""

import pytest
import sympy as sp

from src.ir_v01 import (
    IR_GBNF,
    IR_LARK,
    IRParseError,
    canonicalize_ir,
    equiv_sympy,
    execute_ir,
    parse_ir,
)


def test_crane_plan_and_ssa_eval():
    text = """
<plan>
nums: 12, 3, 5
ask: total cost
</plan>
<ir>
let t0 = 12 * 3
let t1 = t0 + 5
eval(t1)
</ir>
"""
    res = execute_ir(text)
    assert res.status == "OK"
    assert equiv_sympy(res.value, 41)


def test_solve_linear_equation():
    text = """
<ir>
eq: 2 * x + x = 30
solve(x)
</ir>
"""
    res = execute_ir(text)
    assert res.status == "OK"
    assert equiv_sympy(res.value, 10)


def test_solve_system_two_equations():
    text = """
<ir>
eq: x + y = 10
eq: x - y = 2
solve(x)
</ir>
"""
    res = execute_ir(text)
    assert res.status == "OK"
    assert equiv_sympy(res.value, 6)


def test_diff_gcd_lcm_mod_and_funcs():
    assert equiv_sympy(execute_ir("<ir>\ndiff(x^3 + 2*x, x)\n</ir>").value, sp.sympify("3*x**2 + 2"))
    assert equiv_sympy(execute_ir("<ir>\ngcd(24, 36)\n</ir>").value, 12)
    assert equiv_sympy(execute_ir("<ir>\nlcm(12, 18)\n</ir>").value, 36)
    assert equiv_sympy(execute_ir("<ir>\nmod(17, 5)\n</ir>").value, 2)
    assert equiv_sympy(execute_ir("<ir>\neval(sqrt(72) + abs(-3))\n</ir>").value, sp.sympify("6*sqrt(2) + 3"))
    assert equiv_sympy(execute_ir("<ir>\neval(fact(5) + comb(5, 2) + perm(4, 2))\n</ir>").value, 142)


def test_decimal_rational_exactness():
    res = execute_ir("<ir>\neval(0.1 + 0.2)\n</ir>")
    assert res.status == "OK"
    assert equiv_sympy(res.value, sp.Rational(3, 10))


def test_status_tokens():
    assert execute_ir("<ir>\nUNSUPPORTED\n</ir>").status == "UNSUPPORTED"
    assert execute_ir("<ir>\nMISSING_DATA\n</ir>").status == "MISSING_DATA"
    r_miss = execute_ir("<ir>\nMISSING_DATA: time\n</ir>")
    assert r_miss.status == "MISSING_DATA" and r_miss.slot == "time"
    r_conf = execute_ir("<ir>\nCONFLICT_DATA: apples\n</ir>")
    assert r_conf.status == "CONFLICT_DATA" and r_conf.slot == "apples"


def test_new_primitives_ineq_log_integrate_simplify_factor():
    # ineq + solve
    r_ineq = execute_ir("<ir>\nineq: 2 * x + 1 >= 7\nsolve(x)\n</ir>")
    assert r_ineq.status == "OK"
    assert str(r_ineq.value) == "(3 <= x) & (x < oo)"

    # log (natural and base)
    assert equiv_sympy(execute_ir("<ir>\neval(log(8, 2))\n</ir>").value, 3)
    assert equiv_sympy(execute_ir("<ir>\neval(log(1))\n</ir>").value, 0)

    # integrate, simplify, factor
    assert equiv_sympy(
        execute_ir("<ir>\nintegrate(3 * x ^ 2, x)\n</ir>").value,
        sp.sympify("x**3"),
    )
    assert equiv_sympy(
        execute_ir("<ir>\nsimplify((x ^ 2 - 1) / (x - 1))\n</ir>").value,
        sp.sympify("x + 1"),
    )
    r_fac = execute_ir("<ir>\nfactor(x ^ 2 - 9)\n</ir>")
    assert r_fac.status == "OK"
    assert equiv_sympy(r_fac.value, sp.sympify("(x - 3)*(x + 3)"))


def test_canonicalize_ir_num_masking_and_hygiene():
    raw = "<ir>\nlet t0 = num_0 - num_1\neval(t0 + +007)\n</ir>"
    norm = canonicalize_ir(raw, num_map={"num_0": "2.5", "num_1": -15})
    assert "num_" not in norm
    assert "5/2" in norm
    assert "(-15)" in norm
    assert "+007" not in norm and "7" in norm
    res = execute_ir(norm)
    assert res.status == "OK"
    assert equiv_sympy(res.value, sp.Rational(49, 2))


def test_canonicalize_ir_double_minus():
    norm = canonicalize_ir("<ir>\neval(10 - -15)\n</ir>")
    assert "(-15)" in norm
    assert equiv_sympy(execute_ir(norm).value, 25)


def test_unary_minus_power_precedence_and_exponent_limit():
    # Standard math / SymPy precedence: -2^2 == -(2^2) == -4, while (-2)^2 == 4.
    assert equiv_sympy(execute_ir("<ir>\neval(-2 ^ 2)\n</ir>").value, -4)
    assert equiv_sympy(execute_ir("<ir>\neval((-2) ^ 2)\n</ir>").value, 4)
    assert equiv_sympy(execute_ir("<ir>\neval(2 ^ -3)\n</ir>").value, sp.Rational(1, 8))
    # Guard against huge power towers like 9^9^9 hanging SymPy.
    assert execute_ir("<ir>\neval(9 ^ (9 ^ 9))\n</ir>").status == "PARSE_ERROR"


def test_ssa_violations_rejected():
    with pytest.raises(IRParseError, match="assigned twice"):
        parse_ir("<ir>\nlet t0 = 1\nlet t0 = 2\neval(t0)\n</ir>")
    with pytest.raises(IRParseError, match="used before assignment"):
        parse_ir("<ir>\neval(t1)\n</ir>")
    with pytest.raises(IRParseError, match="invalid SSA register"):
        parse_ir("<ir>\nlet t32 = 1\neval(t32)\n</ir>")


def test_div_by_zero_and_missing_query():
    assert execute_ir("<ir>\neval(1 / (15 - 3 * 5))\n</ir>").status == "DIV_BY_ZERO"
    assert execute_ir("<ir>\nmod(10, 0)\n</ir>").status == "DIV_BY_ZERO"
    assert execute_ir("<ir>\nlet t0 = 1 + 2\n</ir>").status == "PARSE_ERROR"
    assert execute_ir("<ir>\nsolve(x)\n</ir>").status == "PARSE_ERROR"


def test_missing_tags_and_grammars_present():
    assert execute_ir("eval(2 + 2)").status == "PARSE_ERROR"
    assert execute_ir("eval(2 + 2)", require_tags=False).value == 4
    assert "UNSUPPORTED" in IR_GBNF and "CONFLICT_DATA" in IR_GBNF and "integrate(" in IR_GBNF
    assert "UNSUPPORTED" in IR_LARK and "CONFLICT_DATA" in IR_LARK and "ineq:" in IR_LARK
