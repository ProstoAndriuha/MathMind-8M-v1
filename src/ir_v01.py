"""Unified symbolic IR (v0.1) for Translator (Qwen3-0.6B) and MathMind v1.5.

Safety contract:
- Pure recursive-descent parser; never calls Python eval(), exec(), or sympy.sympify() on raw text.
- Strict SSA: registers are restricted to t0..t31, single-assignment, must be defined before use.
- Equation variables are restricted to x, y, z.
- Division by zero is explicitly reported with status="DIV_BY_ZERO".
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
import signal
from typing import Any

import sympy as sp


REGS = frozenset(f"t{i}" for i in range(32))
VARS = frozenset({"x", "y", "z"})
STATUS_VALUES = frozenset({"UNSUPPORTED", "MISSING_DATA", "CONFLICT_DATA"})
SLOT_STATUS_VALUES = frozenset({"MISSING_DATA", "CONFLICT_DATA"})
FUNCS = frozenset({"sqrt", "abs", "fact", "comb", "perm", "log"})
INEQ_OPS = frozenset({"<", "<=", ">", ">="})
MAX_FACTORIAL_N = 1000
MAX_EXPONENT_ABS = 1000
DEFAULT_SYMPY_TIMEOUT_S = 0.25

_IR_BLOCK_RE = re.compile(r"<ir>\s*(.*?)\s*</ir>", re.DOTALL)
_SLOT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,31}$")
_TOKEN_RE = re.compile(
    r"""
    (?P<WS>[ \t]+)
    | (?P<NUM>\d+(?:\.\d+)?)
    | (?P<IDENT>[A-Za-z_][A-Za-z0-9_]*)
    | (?P<OP><=|>=|[+\-*/^%=(),:<>])
    """,
    re.VERBOSE,
)

# Grammar definitions shared by llama.cpp (GBNF) and llguidance (Lark).
IR_GBNF = r"""
root       ::= "<ir>\n" (status "\n" | stmt+) "</ir>"
status     ::= "UNSUPPORTED" | "MISSING_DATA" (": " slot)? | "CONFLICT_DATA" (": " slot)?
slot       ::= [a-zA-Z_] [a-zA-Z0-9_]*
ws         ::= [ ]?
stmt       ::= (assign | eq | ineq | query) "\n"
assign     ::= "let " reg ws "=" ws expr
eq         ::= "eq: " expr ws "=" ws expr
ineq       ::= "ineq: " expr ws ("<" | "<=" | ">" | ">=") ws expr
query      ::= "eval(" expr ")"
             | "solve(" var ")"
             | "diff(" expr "," ws var ")"
             | "integrate(" expr "," ws var ")"
             | "simplify(" expr ")"
             | "factor(" expr ")"
             | "gcd(" expr "," ws expr ")"
             | "lcm(" expr "," ws expr ")"
             | "mod(" expr "," ws expr ")"
reg        ::= "t" ([0-9] | [12][0-9] | "30" | "31")
var        ::= "x" | "y" | "z"
expr       ::= term (ws ("+" | "-") ws term)*
term       ::= factor (ws ("*" | "/" | "%") ws factor)*
factor     ::= unary
unary      ::= ("-" | "+") unary | power
power      ::= atom (ws "^" ws unary)?
atom       ::= number | reg | var | "(" expr ")" | func_call
func_call  ::= ("sqrt" | "abs" | "fact" | "comb" | "perm" | "log") "(" expr ("," ws expr)* ")"
number     ::= [0-9]+ ("." [0-9]+)?
""".strip()

IR_LARK = r"""
start: "<ir>" "\n" (status "\n" | stmt+) "</ir>"
status: "UNSUPPORTED" | ("MISSING_DATA" | "CONFLICT_DATA") (": " SLOT)?
SLOT: /[a-zA-Z_][a-zA-Z0-9_]*/
WS: / ?/
stmt: (assign | eq | ineq | query) "\n"
assign: "let " REG WS "=" WS expr
eq: "eq: " expr WS "=" WS expr
ineq: "ineq: " expr WS ("<" | "<=" | ">" | ">=") WS expr
query: "eval(" expr ")"
     | "solve(" VAR ")"
     | "diff(" expr "," WS VAR ")"
     | "integrate(" expr "," WS VAR ")"
     | "simplify(" expr ")"
     | "factor(" expr ")"
     | "gcd(" expr "," WS expr ")"
     | "lcm(" expr "," WS expr ")"
     | "mod(" expr "," WS expr ")"
REG: /t([0-9]|[12][0-9]|3[01])/
VAR: /[xyz]/
expr: term (WS ("+" | "-") WS term)*
term: factor (WS ("*" | "/" | "%") WS factor)*
factor: unary
unary: ("-" | "+") unary | power
power: atom (WS "^" WS unary)?
atom: NUMBER | REG | VAR | "(" expr ")" | func_call
func_call: FUNC "(" expr ("," WS expr)* ")"
FUNC: "sqrt" | "abs" | "fact" | "comb" | "perm" | "log"
NUMBER: /[0-9]+(\.[0-9]+)?/
""".strip()


class _SymPyTimeout(TimeoutError):
    """Raised when a SymPy evaluation exceeds timeout_s."""


class _timeout_guard:
    """Best-effort SIGALRM timeout guard (POSIX main thread only)."""

    def __init__(self, seconds: float | None):
        self.seconds = seconds
        self._active = False
        self._old_handler: Any = None

    def __enter__(self) -> None:
        if not self.seconds or self.seconds <= 0 or not hasattr(signal, "setitimer"):
            return
        try:
            def _handler(_signum: int, _frame: Any) -> None:
                raise _SymPyTimeout(f"SymPy exceeded {self.seconds}s timeout")

            self._old_handler = signal.signal(signal.SIGALRM, _handler)
            signal.setitimer(signal.ITIMER_REAL, self.seconds)
            self._active = True
        except ValueError:
            # Non-main thread: skip signal timer cleanly.
            self._active = False

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        if self._active:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, self._old_handler)
            self._active = False


class IRParseError(ValueError):
    """Raised when an IR program violates syntax or SSA invariants."""


@dataclass(frozen=True)
class Token:
    kind: str
    value: str
    pos: int


@dataclass
class IRProgram:
    status: str | None = None  # "UNSUPPORTED" | "MISSING_DATA" | "CONFLICT_DATA" | None
    slot: str | None = None
    assignments: list[tuple[str, sp.Expr]] = field(default_factory=list)
    equations: list[sp.Eq] = field(default_factory=list)
    inequalities: list[sp.Relational] = field(default_factory=list)
    queries: list[tuple[str, tuple[Any, ...]]] = field(default_factory=list)
    regs: dict[str, sp.Expr] = field(default_factory=dict)


@dataclass
class IRResult:
    status: str  # "OK" | "UNSUPPORTED" | "MISSING_DATA" | "CONFLICT_DATA" | "DIV_BY_ZERO" | "PARSE_ERROR" | "EXEC_ERROR" | "TIMEOUT"
    value: Any = None
    slot: str | None = None
    error: str | None = None


def extract_ir_block(text: str) -> str:
    """Extract content inside <ir>...</ir>. Supports CRANE <plan>...</plan><ir>...</ir>."""
    m = _IR_BLOCK_RE.search(text)
    if not m:
        raise IRParseError("missing <ir>...</ir> block")
    return m.group(1).strip()


def _tokenize_line(line: str) -> list[Token]:
    tokens: list[Token] = []
    pos = 0
    n = len(line)
    while pos < n:
        m = _TOKEN_RE.match(line, pos)
        if not m:
            raise IRParseError(f"unexpected character {line[pos]!r} at col {pos + 1}")
        kind = m.lastgroup
        val = m.group()
        if kind and kind != "WS":
            tokens.append(Token(kind, val, pos))
        pos = m.end()
    return tokens


def _to_number(raw: str) -> sp.Expr:
    if "." in raw:
        return sp.Rational(raw)
    return sp.Integer(int(raw))


class _LineParser:
    def __init__(self, tokens: list[Token], regs: dict[str, sp.Expr], symbols: dict[str, sp.Symbol]):
        self.tokens = tokens
        self.pos = 0
        self.regs = regs
        self.symbols = symbols

    def peek(self) -> Token | None:
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def pop(self) -> Token:
        tok = self.peek()
        if tok is None:
            raise IRParseError("unexpected end of line")
        self.pos += 1
        return tok

    def expect(self, kind: str, value: str | None = None) -> Token:
        tok = self.pop()
        if tok.kind != kind or (value is not None and tok.value != value):
            want = value if value is not None else kind
            raise IRParseError(f"expected {want!r}, got {tok.value!r}")
        return tok

    def ensure_end(self) -> None:
        tok = self.peek()
        if tok is not None:
            raise IRParseError(f"unexpected trailing token {tok.value!r}")

    def parse_expr(self) -> sp.Expr:
        node = self.parse_term()
        while True:
            tok = self.peek()
            if tok and tok.kind == "OP" and tok.value in {"+", "-"}:
                self.pop()
                rhs = self.parse_term()
                node = node + rhs if tok.value == "+" else node - rhs
            else:
                break
        return node

    def parse_term(self) -> sp.Expr:
        node = self.parse_factor()
        while True:
            tok = self.peek()
            if tok and tok.kind == "OP" and tok.value in {"*", "/", "%"}:
                self.pop()
                rhs = self.parse_factor()
                if tok.value == "*":
                    node = node * rhs
                elif tok.value == "/":
                    if rhs.is_zero:
                        raise ZeroDivisionError("division by zero")
                    node = node / rhs
                else:
                    if rhs.is_zero:
                        raise ZeroDivisionError("modulo by zero")
                    node = sp.Mod(node, rhs)
            else:
                break
        return node

    def parse_factor(self) -> sp.Expr:
        return self.parse_unary()

    def parse_unary(self) -> sp.Expr:
        tok = self.peek()
        if tok and tok.kind == "OP" and tok.value in {"+", "-"}:
            self.pop()
            val = self.parse_unary()
            return val if tok.value == "+" else -val
        return self.parse_power()

    def parse_power(self) -> sp.Expr:
        base = self.parse_atom()
        tok = self.peek()
        if tok and tok.kind == "OP" and tok.value == "^":
            self.pop()
            exp = self.parse_unary()  # right-associative; -2^2 == -(2^2) == -4
            if exp.is_number and exp.is_real and not exp.free_symbols:
                try:
                    if abs(float(exp.evalf())) > MAX_EXPONENT_ABS:
                        raise IRParseError(f"exponent out of bounds: {exp}")
                except (TypeError, ValueError, OverflowError):
                    raise IRParseError(f"exponent out of bounds: {exp}")
            return base ** exp
        return base

    def parse_atom(self) -> sp.Expr:
        tok = self.pop()
        if tok.kind == "NUM":
            return _to_number(tok.value)
        if tok.kind == "OP" and tok.value == "(":
            val = self.parse_expr()
            self.expect("OP", ")")
            return val
        if tok.kind == "IDENT":
            name = tok.value
            if name in FUNCS:
                return self._parse_func(name)
            if name in REGS:
                if name not in self.regs:
                    raise IRParseError(f"register {name!r} used before assignment")
                return self.regs[name]
            if name in VARS:
                return self.symbols[name]
            raise IRParseError(f"unknown identifier {name!r}")
        raise IRParseError(f"unexpected token {tok.value!r}")

    def _parse_func(self, name: str) -> sp.Expr:
        self.expect("OP", "(")
        args: list[sp.Expr] = [self.parse_expr()]
        while True:
            tok = self.peek()
            if tok and tok.kind == "OP" and tok.value == ",":
                self.pop()
                args.append(self.parse_expr())
            else:
                break
        self.expect("OP", ")")
        if name in {"sqrt", "abs", "fact"} and len(args) != 1:
            raise IRParseError(f"{name}() expects 1 argument, got {len(args)}")
        if name in {"comb", "perm"} and len(args) != 2:
            raise IRParseError(f"{name}() expects 2 arguments, got {len(args)}")
        if name == "log" and len(args) not in {1, 2}:
            raise IRParseError(f"log() expects 1 or 2 arguments, got {len(args)}")
        if name == "sqrt":
            return sp.sqrt(args[0])
        if name == "abs":
            return sp.Abs(args[0])
        if name == "log":
            return sp.log(args[0]) if len(args) == 1 else sp.log(args[0], args[1])
        if name == "fact":
            n = sp.simplify(args[0])
            if n.is_integer and n.is_number:
                n_int = int(n)
                if n_int < 0 or n_int > MAX_FACTORIAL_N:
                    raise IRParseError(f"fact() argument out of bounds: {n_int}")
            return sp.factorial(args[0])
        if name == "comb":
            return sp.binomial(args[0], args[1])
        return sp.ff(args[0], args[1])  # falling factorial = P(n, k)


def _parse_status_line(line: str) -> tuple[str, str | None] | None:
    if line in STATUS_VALUES:
        return line, None
    if ":" in line:
        head, tail = line.split(":", 1)
        head = head.strip()
        tail = tail.strip()
        if head in SLOT_STATUS_VALUES and _SLOT_RE.match(tail):
            return head, tail
    return None


def canonicalize_ir(text: str, *, num_map: dict[str, str | int | float] | None = None) -> str:
    """Normalize an IR string before passing from Translator to MathMind v1.5.

    - Substitutes optional Number Masking anchors (num_0 -> value) safely.
    - Converts decimal literals (2.5 -> 5/2) to exact reduced rationals.
    - Strips leading zeros on integers (007 -> 7) and drops redundant unary '+'.
    - Wraps negative substituted values / double-minus sequences in parentheses (10 - (-15)).
    """
    out = text
    if num_map:
        # Replace longer keys first (e.g. num_10 before num_1).
        for key in sorted(num_map, key=len, reverse=True):
            raw_val = num_map[key]
            s_val = str(raw_val).strip()
            if "." in s_val:
                r = sp.Rational(s_val)
                s_val = f"({r.p}/{r.q})" if r.p < 0 else f"{r.p}/{r.q}"
            elif s_val.startswith("-"):
                s_val = f"({s_val})"
            out = re.sub(rf"\b{re.escape(key)}\b", s_val, out)

    def _norm_num(m: re.Match[str]) -> str:
        raw = m.group(0)
        if "." in raw:
            r = sp.Rational(raw)
            return str(r.p) if r.q == 1 else f"({r.p}/{r.q})"
        return str(int(raw))

    out = re.sub(r"\b\d+(?:\.\d+)?\b", _norm_num, out)
    # Collapse "- -15" or "--15" inside expressions into "- (-15)"
    out = re.sub(r"-\s*-\s*(\d+(?:/\d+)?)", r"- (-\1)", out)
    # Remove redundant leading unary '+' after =, :, (, comma, or binary operators
    out = re.sub(r"([=:(,\+\-\*/^%]\s*)\+(\s*(?:\d|t\d|[xyz]\b|\())", r"\1\2", out)
    return out


def parse_ir(text: str, *, require_tags: bool = True) -> IRProgram:
    """Parse IR text (with or without <ir>...</ir> tags) into a validated IRProgram."""
    body = extract_ir_block(text) if require_tags else text.strip()
    if not body:
        raise IRParseError("empty IR body")

    lines = [ln.strip() for ln in body.splitlines() if ln.strip()]
    if not lines:
        raise IRParseError("empty IR body")

    if len(lines) == 1:
        parsed_status = _parse_status_line(lines[0])
        if parsed_status is not None:
            return IRProgram(status=parsed_status[0], slot=parsed_status[1])
    if any(_parse_status_line(ln) is not None for ln in lines):
        raise IRParseError("status token must be the sole line in <ir>")

    symbols = {v: sp.Symbol(v) for v in VARS}
    regs: dict[str, sp.Expr] = {}
    program = IRProgram(regs=regs)

    for line in lines:
        tokens = _tokenize_line(line)
        p = _LineParser(tokens, regs, symbols)
        first = p.peek()
        if first is None or first.kind != "IDENT":
            raise IRParseError(f"invalid statement start: {line!r}")

        if first.value == "let":
            p.pop()
            reg_tok = p.expect("IDENT")
            if reg_tok.value not in REGS:
                raise IRParseError(f"invalid SSA register {reg_tok.value!r} (allowed: t0..t31)")
            if reg_tok.value in regs:
                raise IRParseError(f"SSA violation: register {reg_tok.value!r} assigned twice")
            p.expect("OP", "=")
            val = p.parse_expr()
            p.ensure_end()
            regs[reg_tok.value] = val
            program.assignments.append((reg_tok.value, val))
        elif first.value == "eq":
            p.pop()
            p.expect("OP", ":")
            lhs = p.parse_expr()
            p.expect("OP", "=")
            rhs = p.parse_expr()
            p.ensure_end()
            program.equations.append(sp.Eq(lhs, rhs))
        elif first.value == "ineq":
            p.pop()
            p.expect("OP", ":")
            lhs = p.parse_expr()
            op_tok = p.expect("OP")
            if op_tok.value not in INEQ_OPS:
                raise IRParseError(f"invalid inequality operator {op_tok.value!r}")
            rhs = p.parse_expr()
            p.ensure_end()
            rel_map = {"<": sp.Lt, "<=": sp.Le, ">": sp.Gt, ">=": sp.Ge}
            program.inequalities.append(rel_map[op_tok.value](lhs, rhs))
        elif first.value in {"eval", "solve", "diff", "integrate", "simplify", "factor", "gcd", "lcm", "mod"}:
            cmd = p.pop().value
            p.expect("OP", "(")
            if cmd in {"eval", "simplify", "factor"}:
                expr = p.parse_expr()
                p.expect("OP", ")")
                p.ensure_end()
                program.queries.append((cmd, (expr,)))
            elif cmd == "solve":
                var_tok = p.expect("IDENT")
                if var_tok.value not in VARS:
                    raise IRParseError(f"invalid variable {var_tok.value!r} (allowed: x, y, z)")
                p.expect("OP", ")")
                p.ensure_end()
                program.queries.append(("solve", (symbols[var_tok.value],)))
            elif cmd in {"diff", "integrate"}:
                expr = p.parse_expr()
                p.expect("OP", ",")
                var_tok = p.expect("IDENT")
                if var_tok.value not in VARS:
                    raise IRParseError(f"invalid variable {var_tok.value!r} (allowed: x, y, z)")
                p.expect("OP", ")")
                p.ensure_end()
                program.queries.append((cmd, (expr, symbols[var_tok.value])))
            else:  # gcd, lcm, mod
                a = p.parse_expr()
                p.expect("OP", ",")
                b = p.parse_expr()
                p.expect("OP", ")")
                p.ensure_end()
                program.queries.append((cmd, (a, b)))
        else:
            raise IRParseError(f"unknown statement keyword {first.value!r}")

    return program


def execute_ir(
    text: str,
    *,
    require_tags: bool = True,
    timeout_s: float | None = DEFAULT_SYMPY_TIMEOUT_S,
) -> IRResult:
    """Parse and evaluate an IR program with SymPy under an optional timeout."""
    try:
        prog = parse_ir(text, require_tags=require_tags)
    except ZeroDivisionError as exc:
        return IRResult(status="DIV_BY_ZERO", error=str(exc))
    except (IRParseError, TypeError, ValueError) as exc:
        return IRResult(status="PARSE_ERROR", error=str(exc))

    if prog.status is not None:
        return IRResult(status=prog.status, slot=prog.slot)

    if not prog.queries:
        return IRResult(status="PARSE_ERROR", error="IR program must contain at least one query")

    try:
        with _timeout_guard(timeout_s):
            results: list[Any] = []
            for cmd, args in prog.queries:
                if cmd == "eval":
                    val = sp.simplify(args[0])
                    if val in (sp.zoo, sp.oo, -sp.oo, sp.nan):
                        return IRResult(status="DIV_BY_ZERO", error="undefined or infinite result")
                    results.append(val)
                elif cmd == "simplify":
                    results.append(sp.simplify(args[0]))
                elif cmd == "factor":
                    results.append(sp.factor(args[0]))
                elif cmd == "solve":
                    target = args[0]
                    constraints = [*prog.equations, *prog.inequalities]
                    if not constraints:
                        return IRResult(status="PARSE_ERROR", error="solve() requires at least one eq: or ineq: statement")
                    if prog.inequalities and not prog.equations:
                        results.append(sp.reduce_inequalities(prog.inequalities, target))
                    else:
                        free_syms = sorted(
                            set().union(*(c.free_symbols for c in constraints)),
                            key=lambda s: s.name,
                        )
                        solve_vars = free_syms if target in free_syms and len(prog.equations) > 1 else [target]
                        sol = sp.solve(prog.equations, solve_vars, dict=True)
                        vals = [entry[target] for entry in sol if target in entry]
                        if len(vals) == 1:
                            val = vals[0]
                        elif vals:
                            val = vals
                        else:
                            raw_sol = sp.solve(prog.equations, target, dict=False)
                            val = raw_sol.get(target) if isinstance(raw_sol, dict) else raw_sol
                        results.append(val)
                elif cmd == "diff":
                    results.append(sp.diff(args[0], args[1]))
                elif cmd == "integrate":
                    results.append(sp.integrate(args[0], args[1]))
                elif cmd == "gcd":
                    results.append(sp.gcd(args[0], args[1]))
                elif cmd == "lcm":
                    results.append(sp.lcm(args[0], args[1]))
                elif cmd == "mod":
                    if sp.simplify(args[1]).is_zero:
                        return IRResult(status="DIV_BY_ZERO", error="modulo by zero")
                    results.append(sp.Mod(args[0], args[1]))
            value = results[0] if len(results) == 1 else results
            return IRResult(status="OK", value=value)
    except _SymPyTimeout as exc:
        return IRResult(status="TIMEOUT", error=str(exc))
    except ZeroDivisionError as exc:
        return IRResult(status="DIV_BY_ZERO", error=str(exc))
    except Exception as exc:  # pragma: no cover - safety net for unexpected SymPy errors
        return IRResult(status="EXEC_ERROR", error=str(exc))


def equiv_sympy(pred: Any, gold: Any, *, timeout_s: float | None = DEFAULT_SYMPY_TIMEOUT_S) -> bool:
    """Return True if pred and gold are mathematically equivalent."""
    if pred is None or gold is None:
        return False
    if isinstance(pred, list) and isinstance(gold, list):
        if len(pred) != len(gold):
            return False
        return all(equiv_sympy(a, b, timeout_s=timeout_s) for a, b in zip(pred, gold))
    if isinstance(pred, list):
        if len(pred) == 1:
            return equiv_sympy(pred[0], gold, timeout_s=timeout_s)
        return False
    if isinstance(gold, list):
        if len(gold) == 1:
            return equiv_sympy(pred, gold[0], timeout_s=timeout_s)
        return False
    try:
        with _timeout_guard(timeout_s):
            p_expr = sp.sympify(pred)
            g_expr = sp.sympify(gold)
            diff = sp.simplify(p_expr - g_expr)
            return bool(diff == 0)
    except Exception:
        return False
