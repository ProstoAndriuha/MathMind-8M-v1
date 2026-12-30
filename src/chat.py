"""Interactive CLI for MathMind with AST verification and Russian step explanations."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from src.ast_math import InvalidExpressionError, eval_exact, evaluate_trace, explain_trace_ru, parse_expr
from src.tokenizer import MathTokenizer
from src.train_sft import load_checkpoint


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
