"""Safe AST arithmetic engine, exact single-step reducer, anti-hack verifier, and RU verbalizer.

No eval(), no SymPy overhead in v1: pure stdlib ast is ~100x faster during RLVR rollouts.
"""

from __future__ import annotations

import ast
import copy
from dataclasses import dataclass

_BIN_OPS = {
    ast.Add: ("+", lambda a, b: a + b),
    ast.Sub: ("-", lambda a, b: a - b),
    ast.Mult: ("*", lambda a, b: a * b),
    ast.Div: ("/", None),  # Exact integer division only.
}

_PREC = {
    ast.Add: 1,
    ast.Sub: 1,
    ast.Mult: 2,
    ast.Div: 2,
}

_OP_VERBS_RU = {
    "+": "Складываем",
    "-": "Вычитаем",
    "*": "Умножаем",
    "/": "Делим",
}


class InvalidExpressionError(ValueError):
    """Raised when an arithmetic expression is malformed or uses forbidden syntax/division."""


def parse_expr(expr: str) -> ast.AST:
    """Safely parse integer arithmetic expression into validated AST node."""
    s = expr.replace(" ", "")
    if not s:
        raise InvalidExpressionError("Empty expression")
    try:
        tree = ast.parse(s, mode="eval")
    except SyntaxError as exc:
        raise InvalidExpressionError(f"Syntax error in {expr!r}") from exc

    _validate_node(tree.body)
    return tree.body


def _validate_node(node: ast.AST) -> None:
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, int):
            raise InvalidExpressionError(f"Non-integer constant: {node.value!r}")
        if node.value < 0:
            raise InvalidExpressionError("Negative literal node not expected")
        return
    if isinstance(node, ast.UnaryOp):
        if not isinstance(node.op, (ast.USub, ast.UAdd)):
            raise InvalidExpressionError(f"Unsupported unary op: {type(node.op).__name__}")
        _validate_node(node.operand)
        return
    if isinstance(node, ast.BinOp):
        if type(node.op) not in _BIN_OPS:
            raise InvalidExpressionError(f"Unsupported binary op: {type(node.op).__name__}")
        _validate_node(node.left)
        _validate_node(node.right)
        return
    raise InvalidExpressionError(f"Forbidden AST node: {type(node).__name__}")


def is_int_literal(node: ast.AST) -> bool:
    """Return True if node represents a single integer literal (possibly negated once)."""
    if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
        return True
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        return isinstance(node.operand, ast.Constant) and isinstance(node.operand.value, int) and not isinstance(node.operand.value, bool)
    return False


def literal_value(node: ast.AST) -> int:
    if isinstance(node, ast.Constant) and isinstance(node.value, int):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.operand, ast.Constant) and isinstance(node.operand.value, int):
        return -node.operand.value if isinstance(node.op, ast.USub) else node.operand.value
    raise InvalidExpressionError("Node is not an integer literal")


def make_literal(val: int) -> ast.AST:
    if val < 0:
        return ast.UnaryOp(op=ast.USub(), operand=ast.Constant(value=-val))
    return ast.Constant(value=val)


def eval_exact(node: ast.AST) -> int:
    """Evaluate validated AST strictly over exact integers (rejects non-exact division)."""
    if is_int_literal(node):
        return literal_value(node)
    if isinstance(node, ast.UnaryOp):
        v = eval_exact(node.operand)
        return -v if isinstance(node.op, ast.USub) else v
    if isinstance(node, ast.BinOp):
        left = eval_exact(node.left)
        right = eval_exact(node.right)
        op_type = type(node.op)
        if op_type is ast.Div:
            if right == 0:
                raise InvalidExpressionError("Division by zero")
            if left % right != 0:
                raise InvalidExpressionError(f"Non-exact division: {left}/{right}")
            return left // right
        return _BIN_OPS[op_type][1](left, right)
    raise InvalidExpressionError(f"Cannot evaluate node: {type(node).__name__}")


def count_ops(node: ast.AST) -> int:
    """Count binary operations (plus non-literal unary ops) in AST."""
    if is_int_literal(node):
        return 0
    if isinstance(node, ast.UnaryOp):
        return 1 + count_ops(node.operand)
    if isinstance(node, ast.BinOp):
        return 1 + count_ops(node.left) + count_ops(node.right)
    raise InvalidExpressionError(f"Unexpected node: {type(node).__name__}")


def format_ast(node: ast.AST, parent_prec: int = 0, is_right: bool = False, parent_op: type | None = None) -> str:
    """Canonical unambiguous pretty-printer without whitespace."""
    if isinstance(node, ast.Constant):
        return str(node.value)
    if isinstance(node, ast.UnaryOp):
        sign = "-" if isinstance(node.op, ast.USub) else "+"
        inner = node.operand
        if isinstance(inner, ast.Constant):
            text = f"{sign}{inner.value}"
        else:
            inner_str = format_ast(inner, parent_prec=3)
            text = f"{sign}({inner_str})" if isinstance(inner, (ast.BinOp, ast.UnaryOp)) else f"{sign}{inner_str}"
        # Wrap negative literal in parens when inside binary op where needed: (-3)*2 or 5-(-3).
        if parent_op is not None and (is_right or parent_prec >= 2):
            return f"({text})"
        return text
    if isinstance(node, ast.BinOp):
        op_type = type(node.op)
        sym = _BIN_OPS[op_type][0]
        prec = _PREC[op_type]
        left_s = format_ast(node.left, parent_prec=prec, is_right=False, parent_op=op_type)
        right_s = format_ast(node.right, parent_prec=prec, is_right=True, parent_op=op_type)
        text = f"{left_s}{sym}{right_s}"
        need_parens = False
        if prec < parent_prec:
            need_parens = True
        elif prec == parent_prec and is_right and parent_op in (ast.Sub, ast.Div):
            need_parens = True
        elif prec == parent_prec and is_right and parent_op is ast.Mult and op_type is ast.Div:
            need_parens = True
        return f"({text})" if need_parens else text
    raise InvalidExpressionError(f"Cannot format node: {type(node).__name__}")


def _ast_equal(a: ast.AST, b: ast.AST) -> bool:
    """Structural equality between validated arithmetic ASTs."""
    if type(a) is not type(b):
        return False
    if isinstance(a, ast.Constant):
        return a.value == b.value  # type: ignore[attr-defined]
    if isinstance(a, ast.UnaryOp):
        return type(a.op) is type(b.op) and _ast_equal(a.operand, b.operand)  # type: ignore[attr-defined]
    if isinstance(a, ast.BinOp):
        return (
            type(a.op) is type(b.op)
            and _ast_equal(a.left, b.left)  # type: ignore[attr-defined]
            and _ast_equal(a.right, b.right)  # type: ignore[attr-defined]
        )
    return False


def _find_reducible_paths(node: ast.AST, path: tuple[str, ...] = ()) -> list[tuple[tuple[str, ...], ast.AST]]:
    """Collect all leaf reducible operations (BinOp of two literals or UnaryOp of non-literal)."""
    if is_int_literal(node):
        return []
    if isinstance(node, ast.UnaryOp):
        if is_int_literal(node.operand):
            return [(path, node)]
        return _find_reducible_paths(node.operand, path + ("operand",))
    if isinstance(node, ast.BinOp):
        if is_int_literal(node.left) and is_int_literal(node.right):
            return [(path, node)]
        out: list[tuple[tuple[str, ...], ast.AST]] = []
        out.extend(_find_reducible_paths(node.left, path + ("left",)))
        out.extend(_find_reducible_paths(node.right, path + ("right",)))
        return out
    return []


def _replace_at_path(root: ast.AST, path: tuple[str, ...], replacement: ast.AST) -> ast.AST:
    """Return a copy of root with node at path replaced by replacement."""
    if not path:
        return replacement
    cloned = copy.deepcopy(root)
    curr = cloned
    for attr in path[:-1]:
        curr = getattr(curr, attr)
    setattr(curr, path[-1], replacement)
    return cloned


def _nonzero_digit_terms(val: int) -> list[int]:
    """Decompose |val| into non-zero place-value terms LSB-first (e.g. 506 -> [6, 500])."""
    terms: list[int] = []
    for i, ch in enumerate(reversed(str(abs(val)))):
        if ch != "0":
            terms.append(int(ch) * (10**i))
    return terms


def _expand_mul_node(left_val: int, right_val: int) -> ast.AST | None:
    """Canonical schoolbook expansion for multi-digit * multi-digit multiplication.

    Returns an equivalent sum of single-significant-digit products (e.g. 123*45 -> 123*5+123*40),
    or None if at least one operand already has <= 1 non-zero digit.
    """
    if abs(left_val) < 10 or abs(right_val) < 10:
        return None
    terms_l = _nonzero_digit_terms(left_val)
    terms_r = _nonzero_digit_terms(right_val)
    if len(terms_l) < 2 or len(terms_r) < 2:
        return None

    # Expand the operand with fewer non-zero digits (prefer right on ties).
    if len(terms_l) < len(terms_r):
        base, decomp, terms = right_val, left_val, terms_l
    else:
        base, decomp, terms = left_val, right_val, terms_r

    if decomp < 0:
        base = -base

    products: list[ast.AST] = [
        ast.BinOp(left=make_literal(base), op=ast.Mult(), right=make_literal(t))
        for t in terms
    ]
    node = products[0]
    for prod in products[1:]:
        node = ast.BinOp(left=node, op=ast.Add(), right=prod)
    return node


def _expand_div_node(left_val: int, right_val: int) -> ast.AST | None:
    """Canonical schoolbook long-division step for multi-digit quotients.

    Decomposes a / b into q_hi + rem / b where q_hi is the highest place-value
    term of the exact quotient (e.g. 156/12 -> 10 + 36/12), or None if |q| < 10
    or the remainder is 0 (exact single-term quotient).
    """
    if right_val == 0 or abs(right_val) < 2:
        return None
    if left_val % right_val != 0:
        return None
    q = left_val // right_val
    aq = abs(q)
    if aq < 10:
        return None
    q_str = str(aq)
    lead = int(q_str[0]) * (10 ** (len(q_str) - 1))
    q_hi = lead if q > 0 else -lead
    rem = left_val - q_hi * right_val
    if rem == 0:
        return None
    return ast.BinOp(
        left=make_literal(q_hi),
        op=ast.Add(),
        right=ast.BinOp(left=make_literal(rem), op=ast.Div(), right=make_literal(right_val)),
    )


def _signed_divmod_base(val: int, base: int) -> tuple[int, int]:
    """Split val into (hi, lo) with |lo| < base, matching the sign of val."""
    if val >= 0:
        lo = val % base
        return val - lo, lo
    lo = (-val) % base
    return val + lo, -lo


def _expand_addsub_node(left_val: int, right_val: int, op_char: str) -> ast.AST | None:
    """Canonical multi-digit carry/borrow split for + and - using existing AST ops.

    Splits operands at base 10**k (k = 3 for 4-6 digits, up to half-width for larger)
    so each sub-problem stays small and carry/borrow combines explicitly on the next step.
    Example: 123456 + 789012 -> (123000 + 789000) + (456 + 12).
    """
    a = left_val
    b = right_val if op_char == "+" else -right_val
    if abs(a) < 1000 or abs(b) < 1000:
        return None
    max_d = max(len(str(abs(a))), len(str(abs(b))))
    k = max(3, (max_d + 1) // 2)
    base = 10**k
    a_hi, a_lo = _signed_divmod_base(a, base)
    b_hi, b_lo = _signed_divmod_base(b, base)
    if a_hi == 0 or b_hi == 0:
        return None
    if a_lo == 0 and b_lo == 0:
        return None
    # Build strictly left-associative AST so format_ast round-trips through parse_expr identically.
    node: ast.AST = ast.BinOp(left=make_literal(a_hi), op=ast.Add(), right=make_literal(b_hi))
    if a_lo != 0:
        node = ast.BinOp(left=node, op=ast.Add(), right=make_literal(a_lo))
    if b_lo != 0:
        node = ast.BinOp(left=node, op=ast.Add(), right=make_literal(b_lo))
    return node


def next_canonical_step(
    expr: str,
    *,
    scratchpad_mul: bool = False,
    scratchpad_div: bool = False,
    scratchpad_addsub: bool = False,
) -> tuple[str, dict[str, object]]:
    """Apply exactly one canonical reduction (or schoolbook mul/div expansion): deepest-leftmost leaf."""
    root = parse_expr(expr)
    reducible = _find_reducible_paths(root)
    if not reducible:
        raise InvalidExpressionError(f"Expression already reduced: {expr!r}")

    # Deepest first (respects nested parens), leftmost on ties (standard left-to-right).
    max_depth = max(len(p) for p, _ in reducible)
    best_path, best_node = next((p, n) for p, n in reducible if len(p) == max_depth)

    val = eval_exact(best_node)
    if scratchpad_mul and isinstance(best_node, ast.BinOp) and isinstance(best_node.op, ast.Mult):
        l_val = literal_value(best_node.left)
        r_val = literal_value(best_node.right)
        expanded = _expand_mul_node(l_val, r_val)
        if expanded is not None:
            new_root = _replace_at_path(root, best_path, expanded)
            info: dict[str, object] = {
                "kind": "mul_expand",
                "op": "*",
                "left": l_val,
                "right": r_val,
                "result": val,
            }
            return format_ast(new_root), info

    if scratchpad_div and isinstance(best_node, ast.BinOp) and isinstance(best_node.op, ast.Div):
        l_val = literal_value(best_node.left)
        r_val = literal_value(best_node.right)
        expanded = _expand_div_node(l_val, r_val)
        if expanded is not None:
            new_root = _replace_at_path(root, best_path, expanded)
            info = {
                "kind": "div_expand",
                "op": "/",
                "left": l_val,
                "right": r_val,
                "result": val,
            }
            return format_ast(new_root), info

    if scratchpad_addsub and isinstance(best_node, ast.BinOp) and isinstance(best_node.op, (ast.Add, ast.Sub)):
        l_val = literal_value(best_node.left)
        r_val = literal_value(best_node.right)
        op_char = "+" if isinstance(best_node.op, ast.Add) else "-"
        expanded = _expand_addsub_node(l_val, r_val, op_char)
        if expanded is not None:
            new_root = _replace_at_path(root, best_path, expanded)
            info = {
                "kind": "addsub_expand",
                "op": op_char,
                "left": l_val,
                "right": r_val,
                "result": val,
            }
            return format_ast(new_root), info

    new_root = _replace_at_path(root, best_path, make_literal(val))
    info: dict[str, object]
    if isinstance(best_node, ast.BinOp):
        info = {
            "kind": "binop",
            "op": _BIN_OPS[type(best_node.op)][0],
            "left": literal_value(best_node.left),
            "right": literal_value(best_node.right),
            "result": val,
        }
    else:
        assert isinstance(best_node, ast.UnaryOp)
        info = {
            "kind": "unary",
            "op": "-" if isinstance(best_node.op, ast.USub) else "+",
            "operand": eval_exact(best_node.operand),
            "result": val,
        }
    return format_ast(new_root), info


def generate_trace(
    expr: str,
    *,
    scratchpad_mul: bool = False,
    scratchpad_div: bool = False,
    scratchpad_addsub: bool = False,
) -> tuple[list[str], int]:
    """Generate canonical step-by-step trace ending in the final integer string."""
    curr = format_ast(parse_expr(expr))
    steps: list[str] = []
    while count_ops(parse_expr(curr)) > 0:
        curr, _ = next_canonical_step(
            curr,
            scratchpad_mul=scratchpad_mul,
            scratchpad_div=scratchpad_div,
            scratchpad_addsub=scratchpad_addsub,
        )
        steps.append(curr)
    val = eval_exact(parse_expr(curr))
    if not steps:
        steps.append(str(val))
    return steps, val


@dataclass(frozen=True)
class StepVerdict:
    valid: bool
    reason: str
    op_info: dict[str, object] | None = None


def verify_step(
    prev_expr: str,
    curr_expr: str,
    *,
    allow_mul_expand: bool = False,
    allow_div_expand: bool = False,
    allow_addsub_expand: bool = False,
) -> StepVerdict:
    """Strictly verify that curr_expr is obtained by EXACTLY ONE exact reduction from prev_expr
    (or one canonical schoolbook multiplication expansion when allow_mul_expand=True).

    Rejects:
      - syntax errors / non-exact division / div by zero
      - no-op copies (op count unchanged)
      - step skips (more than one op reduced)
      - wrong arithmetic values
      - arbitrary equivalent rewrites that don't reduce a leaf operation
    """
    try:
        prev_ast = parse_expr(prev_expr)
        prev_val = eval_exact(prev_ast)
    except InvalidExpressionError as exc:
        return StepVerdict(False, f"invalid_prev:{exc}")

    try:
        curr_ast = parse_expr(curr_expr)
        curr_val = eval_exact(curr_ast)
    except InvalidExpressionError as exc:
        return StepVerdict(False, f"invalid_curr:{exc}")

    if prev_val != curr_val:
        return StepVerdict(False, "value_mismatch")

    prev_ops = count_ops(prev_ast)
    curr_ops = count_ops(curr_ast)
    if prev_ops == curr_ops:
        return StepVerdict(False, "noop")
    if prev_ops - curr_ops != 1:
        if (allow_mul_expand or allow_div_expand or allow_addsub_expand) and curr_ops > prev_ops:
            for path, node in _find_reducible_paths(prev_ast):
                if allow_mul_expand and isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
                    l_val = literal_value(node.left)
                    r_val = literal_value(node.right)
                    expanded = _expand_mul_node(l_val, r_val)
                    if expanded is not None:
                        candidate = _replace_at_path(prev_ast, path, expanded)
                        if _ast_equal(candidate, curr_ast):
                            return StepVerdict(
                                True,
                                "ok_mul_expand",
                                op_info={
                                    "kind": "mul_expand",
                                    "op": "*",
                                    "left": l_val,
                                    "right": r_val,
                                    "result": eval_exact(node),
                                },
                            )
                if allow_div_expand and isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
                    l_val = literal_value(node.left)
                    r_val = literal_value(node.right)
                    expanded = _expand_div_node(l_val, r_val)
                    if expanded is not None:
                        candidate = _replace_at_path(prev_ast, path, expanded)
                        if _ast_equal(candidate, curr_ast):
                            return StepVerdict(
                                True,
                                "ok_div_expand",
                                op_info={
                                    "kind": "div_expand",
                                    "op": "/",
                                    "left": l_val,
                                    "right": r_val,
                                    "result": eval_exact(node),
                                },
                            )
                if allow_addsub_expand and isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub)):
                    l_val = literal_value(node.left)
                    r_val = literal_value(node.right)
                    op_char = "+" if isinstance(node.op, ast.Add) else "-"
                    expanded = _expand_addsub_node(l_val, r_val, op_char)
                    if expanded is not None:
                        candidate = _replace_at_path(prev_ast, path, expanded)
                        if _ast_equal(candidate, curr_ast):
                            return StepVerdict(
                                True,
                                "ok_addsub_expand",
                                op_info={
                                    "kind": "addsub_expand",
                                    "op": op_char,
                                    "left": l_val,
                                    "right": r_val,
                                    "result": eval_exact(node),
                                },
                            )
        return StepVerdict(False, "step_skip" if prev_ops - curr_ops > 1 else "expanded")

    for path, node in _find_reducible_paths(prev_ast):
        try:
            node_val = eval_exact(node)
        except InvalidExpressionError:
            continue
        candidate = _replace_at_path(prev_ast, path, make_literal(node_val))
        if _ast_equal(candidate, curr_ast):
            if isinstance(node, ast.BinOp):
                info: dict[str, object] = {
                    "kind": "binop",
                    "op": _BIN_OPS[type(node.op)][0],
                    "left": literal_value(node.left),
                    "right": literal_value(node.right),
                    "result": node_val,
                }
            else:
                assert isinstance(node, ast.UnaryOp)
                info = {
                    "kind": "unary",
                    "op": "-" if isinstance(node.op, ast.USub) else "+",
                    "operand": eval_exact(node.operand),
                    "result": node_val,
                }
            return StepVerdict(True, "ok", op_info=info)

    return StepVerdict(False, "not_single_reduction")


@dataclass(frozen=True)
class TraceVerdict:
    format_ok: bool
    answer_correct: bool
    all_steps_valid: bool
    valid_steps: int
    total_steps: int
    optimal_steps: int
    exact_match: bool
    step_verdicts: tuple[StepVerdict, ...]
    reward: float


def evaluate_trace(
    problem: str,
    steps: list[str] | None,
    answer_str: str | None,
    format_ok: bool,
    *,
    strict_single_step: bool = True,
    scratchpad_mul: bool = False,
    scratchpad_div: bool = False,
    scratchpad_addsub: bool = False,
) -> TraceVerdict:
    """Compute anti-hacking process + outcome reward for a generated completion."""
    prob_ast = parse_expr(problem)
    gt_val = eval_exact(prob_ast)
    if scratchpad_mul or scratchpad_div or scratchpad_addsub:
        opt_steps = len(
            generate_trace(
                problem,
                scratchpad_mul=scratchpad_mul,
                scratchpad_div=scratchpad_div,
                scratchpad_addsub=scratchpad_addsub,
            )[0]
        )
    else:
        opt_steps = max(1, count_ops(prob_ast))

    if steps is None or answer_str is None:
        return TraceVerdict(
            format_ok=False,
            answer_correct=False,
            all_steps_valid=False,
            valid_steps=0,
            total_steps=0,
            optimal_steps=opt_steps,
            exact_match=False,
            step_verdicts=(),
            reward=-0.5,
        )

    # Check final answer integer match.
    try:
        pred_val = eval_exact(parse_expr(answer_str))
        ans_is_literal = is_int_literal(parse_expr(answer_str))
        answer_correct = ans_is_literal and (pred_val == gt_val)
    except InvalidExpressionError:
        answer_correct = False

    # Special case: already reduced literal problem (0 ops).
    if count_ops(prob_ast) == 0:
        step_ok = len(steps) == 1 and verify_answer_only(steps[0], gt_val)
        verdicts = (StepVerdict(step_ok, "ok" if step_ok else "bad_literal"),)
        valid_steps = int(step_ok)
        reward = (0.2 if format_ok else 0.0) + (0.8 if answer_correct else 0.0) + (0.2 if step_ok else -0.3)
        return TraceVerdict(
            format_ok=format_ok,
            answer_correct=answer_correct,
            all_steps_valid=step_ok,
            valid_steps=valid_steps,
            total_steps=len(steps),
            optimal_steps=opt_steps,
            exact_match=format_ok and answer_correct and step_ok,
            step_verdicts=verdicts,
            reward=reward,
        )

    verdicts_list: list[StepVerdict] = []
    prev = format_ast(prob_ast)
    seen: set[str] = {prev}
    valid_steps = 0
    dup_penalty = 0.0

    for st in steps:
        v = verify_step(
            prev,
            st,
            allow_mul_expand=scratchpad_mul,
            allow_div_expand=scratchpad_div,
            allow_addsub_expand=scratchpad_addsub,
        )
        if v.valid:
            valid_steps += 1
        elif st.replace(" ", "") in seen:
            dup_penalty += 0.2
        verdicts_list.append(v)
        seen.add(st.replace(" ", ""))
        prev = st

    # Last step must be fully reduced to the answer literal.
    ends_reduced = False
    if steps:
        try:
            last_ast = parse_expr(steps[-1])
            ends_reduced = is_int_literal(last_ast) and eval_exact(last_ast) == gt_val
        except InvalidExpressionError:
            ends_reduced = False

    if scratchpad_mul or scratchpad_div or scratchpad_addsub:
        all_steps_valid = (
            0 < len(steps) <= opt_steps
            and valid_steps == len(steps)
            and ends_reduced
        )
    else:
        all_steps_valid = (
            len(steps) == opt_steps
            and valid_steps == len(steps)
            and ends_reduced
        )

    # Bounded process reward (cannot grow by looping because denominator is max(total, opt)).
    step_frac = 1.0 if all_steps_valid else (valid_steps / max(len(steps), opt_steps))
    extra_steps = max(0, len(steps) - opt_steps)

    reward = 0.0
    if format_ok:
        reward += 0.15
    if answer_correct:
        reward += 1.0
    if strict_single_step:
        reward += 0.5 * step_frac
        if all_steps_valid:
            reward += 0.25
        reward -= 0.15 * extra_steps
        reward -= dup_penalty
        # Anti-hack: right answer with broken middle chain loses bonus and gets penalty.
        if answer_correct and not all_steps_valid:
            reward -= 0.25

    exact_match = format_ok and answer_correct and all_steps_valid
    return TraceVerdict(
        format_ok=format_ok,
        answer_correct=answer_correct,
        all_steps_valid=all_steps_valid,
        valid_steps=valid_steps,
        total_steps=len(steps),
        optimal_steps=opt_steps,
        exact_match=exact_match,
        step_verdicts=tuple(verdicts_list),
        reward=float(reward),
    )


def verify_answer_only(expr: str, target: int) -> bool:
    try:
        node = parse_expr(expr)
        return is_int_literal(node) and eval_exact(node) == target
    except InvalidExpressionError:
        return False


def explain_trace_ru(
    problem: str,
    steps: list[str],
    *,
    scratchpad_mul: bool = False,
    scratchpad_div: bool = False,
    scratchpad_addsub: bool = False,
) -> list[str]:
    """Deterministic Russian step-by-step explanation built from AST diffs."""
    lines: list[str] = []
    prev = format_ast(parse_expr(problem))
    for i, st in enumerate(steps, start=1):
        verdict = verify_step(
            prev,
            st,
            allow_mul_expand=scratchpad_mul,
            allow_div_expand=scratchpad_div,
            allow_addsub_expand=scratchpad_addsub,
        )
        if not verdict.valid or verdict.op_info is None:
            lines.append(f"{i}. [ОШИБКА: {verdict.reason}] {prev} -> {st}")
            prev = st
            continue
        info = verdict.op_info
        if info["kind"] == "mul_expand":
            a, b = info["left"], info["right"]
            lines.append(f"{i}. Разложим умножение по разрядам: {a} * {b}  =>  {st}")
        elif info["kind"] == "div_expand":
            a, b = info["left"], info["right"]
            lines.append(f"{i}. Разложим деление по разрядам (в столбик): {a} / {b}  =>  {st}")
        elif info["kind"] == "addsub_expand":
            a, b, op = info["left"], info["right"], info["op"]
            lines.append(f"{i}. Разложим по разрядам: {a} {op} {b}  =>  {st}")
        elif info["kind"] == "binop":
            verb = _OP_VERBS_RU[str(info["op"])]
            a, b, op, res = info["left"], info["right"], info["op"], info["result"]
            lines.append(f"{i}. {verb}: {a} {op} {b} = {res}  =>  {st}")
        else:
            op, operand, res = info["op"], info["operand"], info["result"]
            lines.append(f"{i}. Унарный знак {op}({operand}) = {res}  =>  {st}")
        prev = st
    return lines
