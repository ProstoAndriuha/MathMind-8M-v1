"""Interactive CLI for MathMind with AST verification and Russian step explanations."""

from __future__ import annotations

import argparse
from fractions import Fraction
from pathlib import Path
import re

import torch

from src.ast_math import InvalidExpressionError, eval_exact, evaluate_trace, explain_trace_ru, parse_expr
from src.model import MathTransformer, ModelConfig
from src.tokenizer import MathTokenizer
from src.train_sft import load_checkpoint
from src.v15_ssa import MathTokenizerV15, unreverse_digits_ssa
from src.v15_ttc import _extract_any_answer
from src.v15_wave2 import MathTokenizerV15W2


def _normalize_v15_input(expr: str) -> str:
    """Convert human linear equations like `3x + 5 = 20` into Wave 2 `eq:3*x+5=20;solve(x)`."""
    s = expr.strip()
    if "=" in s and not s.startswith("eq:") and re.search(r"[xyz]", s):
        s = re.sub(r"(\d)\s*([xyz])", r"\1*\2", s)
        s = re.sub(r"\s+", "", s)
        var = re.search(r"[xyz]", s).group(0)
        return f"eq:{s};solve({var})"
    return s


def _extract_v15_display_answer(tok: MathTokenizerV15, raw: str) -> str | None:
    ans = _extract_any_answer(tok, raw, reverse_cot_digits=True)
    if ans is not None:
        return ans
    # Fallback: reduce unreduced fractions like 15/3 -> 5
    text = unreverse_digits_ssa(raw)
    if "<ans>" in text:
        after = text.split("<ans>", 1)[1].strip()
        m = re.match(r"^(-?\d+)/(\d+)", after)
        if m and int(m.group(2)) != 0:
            q = Fraction(int(m.group(1)), int(m.group(2)))
            return str(q.numerator) if q.denominator == 1 else f"{q.numerator}/{q.denominator}"
    return None


@torch.no_grad()
def solve_one_v15(
    model: MathTransformer,
    tok: MathTokenizerV15,
    expr: str,
    device: torch.device,
    *,
    max_new_tokens: int = 512,
) -> None:
    norm_expr = _normalize_v15_input(expr)
    try:
        p_ids = tok.encode(tok.format_prompt(norm_expr))
    except Exception as exc:
        print(f"Неподдерживаемый ввод: {exc}")
        return
    inp = torch.tensor([p_ids], dtype=torch.long, device=device)
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
        full_ids, _, _ = model.generate(
            inp,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
            eos_id=tok.eos_id,
            pad_id=tok.pad_id,
        )
    new_ids = full_ids[0, len(p_ids) :].tolist()
    if tok.eos_id in new_ids:
        new_ids = new_ids[: new_ids.index(tok.eos_id)]
    raw = tok.decode(new_ids, skip_special=False)
    ans = _extract_v15_display_answer(tok, raw)
    # Try exact reference value for standard arithmetic expressions
    gt_str = ""
    try:
        gt_str = f"  (эталон = {eval_exact(parse_expr(norm_expr))})"
    except Exception:
        pass
    shown = f"{expr} -> {norm_expr}" if norm_expr != expr else expr
    print(f"\nЗадача: {shown}{gt_str}")
    print(f"Сырой вывод SSA: {raw}")
    print(f"Ответ модели: {ans}")


@torch.no_grad()
def solve_one(
    model,
    tok: MathTokenizer,
    expr: str,
    device: torch.device,
    *,
    reverse_cot_digits: bool = False,
    scratchpad_mul: bool = False,
    scratchpad_div: bool = False,
    scratchpad_addsub: bool = False,
    max_new_tokens: int = 1024,
    use_fast_decode: bool = True,
) -> None:
    try:
        gt = eval_exact(parse_expr(expr))
    except InvalidExpressionError as exc:
        print(f"Некорректное выражение: {exc}")
        return

    prompt_ids = torch.tensor([tok.encode(tok.format_prompt(expr))], dtype=torch.long, device=device)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
        full_ids, gen_mask, _ = model.generate(
            prompt_ids,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
            use_static_cache=True,
            use_cuda_graph=(use_fast_decode and device.type == "cuda"),
            use_pld=use_fast_decode,
            pld_ngram=3,
            pld_draft_k=10,
        )
    gen_ids = full_ids[0, prompt_ids.shape[1] :].tolist()
    valid_ids = [tid for tid, m in zip(gen_ids, gen_mask[0].tolist()) if m]
    raw = tok.decode(valid_ids)
    steps, ans, fmt_ok = tok.parse_completion(raw, reverse_cot_digits=reverse_cot_digits)
    verdict = evaluate_trace(
        expr,
        steps,
        ans,
        fmt_ok,
        scratchpad_mul=scratchpad_mul,
        scratchpad_div=scratchpad_div,
        scratchpad_addsub=scratchpad_addsub,
    )

    print(f"\nЗадача: {expr}  (эталон = {gt})")
    if steps is None:
        print(f"Ошибка формата. Сырой вывод: {raw}")
        return

    print("Объяснение по шагам (AST verbalizer):")
    for line in explain_trace_ru(
        expr,
        steps,
        scratchpad_mul=scratchpad_mul,
        scratchpad_div=scratchpad_div,
        scratchpad_addsub=scratchpad_addsub,
    ):
        print(f"  {line}")
    status = "OK" if verdict.exact_match else ("ANSWER_ONLY" if verdict.answer_correct else "WRONG")
    print(f"Ответ модели: {ans} | Вердикт: {status} | Шагов: {verdict.valid_steps}/{verdict.total_steps} (опт. {verdict.optimal_steps})")


def main() -> None:
    p = argparse.ArgumentParser(description="Interactive MathMind solver")
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--expr", type=str, default="", help="Optional single expression")
    p.add_argument("--max-new-tokens", type=int, default=1024)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_raw = torch.load(Path(args.ckpt), map_location=device, weights_only=False)
    cfg = ModelConfig.from_dict(ckpt_raw["model_config"])
    is_v15 = cfg.vocab_size >= 73

    if is_v15:
        tok_v15 = MathTokenizerV15W2() if cfg.vocab_size >= 78 else MathTokenizerV15()
        model = MathTransformer(cfg).to(device)
        model.load_state_dict(ckpt_raw["model_state"])
        model.eval()
        if args.expr:
            solve_one_v15(model, tok_v15, args.expr, device, max_new_tokens=min(args.max_new_tokens, 512))
            return
        print("MathMind-7M-v1.5 CLI (поддерживает +, -, *, /, ^, %, sqrt, gcd, abs, уравнения 3x+5=20 и eq:/solve, дроби). Введи задачу ('q' — выход):")
        while True:
            try:
                line = input("> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not line or line.lower() in ("q", "exit", "quit"):
                break
            solve_one_v15(model, tok_v15, line, device, max_new_tokens=min(args.max_new_tokens, 512))
        return

    tok = MathTokenizer()
    model, _, meta = load_checkpoint(Path(args.ckpt), device)
    model.eval()
    rev = bool(meta.get("reverse_cot_digits", False))
    mul_sp = bool(meta.get("scratchpad_mul", False))
    div_sp = bool(meta.get("scratchpad_div", False))
    addsub_sp = bool(meta.get("scratchpad_addsub", False))

    if args.expr:
        solve_one(
            model,
            tok,
            args.expr,
            device,
            reverse_cot_digits=rev,
            scratchpad_mul=mul_sp,
            scratchpad_div=div_sp,
            scratchpad_addsub=addsub_sp,
            max_new_tokens=args.max_new_tokens,
        )
        return

    print("MathMind CLI. Введи выражение (или 'q' для выхода):")
    while True:
        try:
            line = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not line or line.lower() in ("q", "exit", "quit"):
            break
        solve_one(
            model,
            tok,
            line,
            device,
            reverse_cot_digits=rev,
            scratchpad_mul=mul_sp,
            scratchpad_div=div_sp,
            scratchpad_addsub=addsub_sp,
            max_new_tokens=args.max_new_tokens,
        )


if __name__ == "__main__":
    main()
