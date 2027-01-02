"""Model Soup (0.5 * distill_best + 0.5 * grpo_best) for Qwen3-1.7B Translator + Step 6 IR dump.

- Averages weights of `/vol/translator_qwen3_1_7b_distill_best` and `/vol/translator_qwen3_1_7b_grpo_best`
- Saves to `/vol/translator_qwen3_1_7b_soup_best`
- Evaluates greedy on `dev` (300), `SVAMP` (300), `sealed_test` (200) + `SymPy SC@4` on `sealed_test` (200)
- Returns full per-problem predicted `<plan>+<ir>` texts for Step 6 (`Translator -> MathMind-8M-v1.5`)
"""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any

import modal


app = modal.App("mathmind-translator-soup")
vol = modal.Volume.from_name("mathmind-translator-vol", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch>=2.5.0",
        "transformers>=4.51.0",
        "huggingface_hub>=0.29.0",
        "sympy>=1.13.0",
        "accelerate>=1.0.0",
    )
    .env(
        {
            "HF_HUB_ENABLE_HF_TRANSFER": "0",
            "TOKENIZERS_PARALLELISM": "false",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        }
    )
    .add_local_python_source("src")
)


def _predict_greedy_all(
    model: Any,
    tokenizer: Any,
    rows: list[dict[str, Any]],
    *,
    batch_size: int = 32,
    max_new_tokens: int = 256,
) -> list[dict[str, Any]]:
    import torch
    from src.translator_eval import format_prompt

    model.eval()
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    out_rows: list[dict[str, Any]] = []
    for i in range(0, len(rows), batch_size):
        chunk = rows[i : i + batch_size]
        prompts = [format_prompt(tokenizer, r["question"], few_shot=False) for r in chunk]
        enc = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=640).to("cuda")
        plen = enc["input_ids"].shape[1]
        with torch.inference_mode():
            gen = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        for j, r in enumerate(chunk):
            txt = tokenizer.decode(gen[j, plen:], skip_special_tokens=True).strip()
            out_rows.append(
                {
                    "id": r.get("id"),
                    "lang": r.get("lang", "en"),
                    "question": r.get("question"),
                    "gold_answer": str(r["gold_answer"]),
                    "pred_text": txt,
                }
            )
    return out_rows


@app.function(
    image=image,
    gpu="H100",
    timeout=1800,
    volumes={"/vol": vol},
)
def run_soup_remote(
    dev_rows: list[dict[str, Any]],
    svamp_rows: list[dict[str, Any]],
    sealed_rows: list[dict[str, Any]],
    *,
    alpha: float = 0.5,
    dir_a: str = "translator_qwen3_1_7b_distill_best",
    dir_b: str = "translator_qwen3_1_7b_grpo_best",
    save_subdir: str = "translator_qwen3_1_7b_soup_best",
) -> dict[str, Any]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from src.modal_translator_1_7b import eval_sympy_sc
    from src.translator_eval import evaluate_model

    t0 = time.perf_counter()
    path_a = Path("/vol") / dir_a
    path_b = Path("/vol") / dir_b
    save_dir = Path("/vol") / save_subdir

    tokenizer = AutoTokenizer.from_pretrained(path_a)
    model_a = AutoModelForCausalLM.from_pretrained(path_a, dtype=torch.bfloat16, device_map="cpu")
    model_b = AutoModelForCausalLM.from_pretrained(path_b, dtype=torch.bfloat16, device_map="cpu")

    sd_a = model_a.state_dict()
    sd_b = model_b.state_dict()
    for k in sd_a:
        if sd_a[k].is_floating_point():
            sd_a[k] = (alpha * sd_a[k].float() + (1.0 - alpha) * sd_b[k].float()).to(torch.bfloat16)
    model_a.load_state_dict(sd_a)
    del model_b, sd_b

    save_dir.mkdir(parents=True, exist_ok=True)
    model_a.save_pretrained(save_dir)
    tokenizer.save_pretrained(save_dir)
    vol.commit()
    print(f"[SOUP] Saved alpha={alpha} ({dir_a} + {dir_b}) -> {save_dir}", flush=True)

    model = model_a.to("cuda")
    model.eval()

    dev_ev = evaluate_model(model, tokenizer, dev_rows, few_shot=False, batch_size=32)
    svamp_ev = evaluate_model(model, tokenizer, svamp_rows, few_shot=False, batch_size=32)
    sealed_ev = evaluate_model(model, tokenizer, sealed_rows, few_shot=False, batch_size=32)
    sealed_sc4 = eval_sympy_sc(model, tokenizer, sealed_rows, k=4, max_new_tokens=256)

    for tag, ev in (("DEV", dev_ev), ("SVAMP", svamp_ev), ("SEALED", sealed_ev), ("SEALED_SC4", sealed_sc4)):
        en = ev.get("by_lang", {}).get("en", {}).get("sympy_acc", 0.0)
        ru = ev.get("by_lang", {}).get("ru", {}).get("sympy_acc", 0.0)
        print(
            f"[SOUP {tag}] parse={ev['parse_rate']*100:.1f}% | sympy_acc={ev['sympy_acc']*100:.1f}% "
            f"(EN {en*100:.1f}%, RU {ru*100:.1f}%)",
            flush=True,
        )

    # Dump full greedy predictions for Step 6 (`Translator -> MathMind-8M-v1.5`)
    dev_preds = _predict_greedy_all(model, tokenizer, dev_rows)
    svamp_preds = _predict_greedy_all(model, tokenizer, svamp_rows)
    sealed_preds = _predict_greedy_all(model, tokenizer, sealed_rows)

    dev_ev.pop("samples", None)
    svamp_ev.pop("samples", None)
    sealed_ev.pop("samples", None)

    return {
        "alpha": alpha,
        "volume_checkpoint": f"mathmind-translator-vol:/{save_subdir}",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "dev": dev_ev,
        "svamp": svamp_ev,
        "sealed_greedy": sealed_ev,
        "sealed_sc4": sealed_sc4,
        "preds": {
            "dev": dev_preds,
            "svamp": svamp_preds,
            "sealed": sealed_preds,
        },
    }


@app.local_entrypoint()
def main(
    dev_jsonl: str = "data/pilot/gsm8k_pilot_dev.jsonl",
    svamp_jsonl: str = "data/pilot/svamp_test.jsonl",
    sealed_jsonl: str = "data/pilot/gsm8k_pilot_sealed_test.jsonl",
    alpha: float = 0.5,
    dir_a: str = "translator_qwen3_1_7b_distill_best",
    dir_b: str = "translator_qwen3_1_7b_grpo_best",
    save_subdir: str = "translator_qwen3_1_7b_soup_best",
    report_out: str = "runs/translator_1_7b_soup_report.json",
    preds_dir: str = "runs/translator_soup_preds",
) -> None:
    def _load(p: str) -> list[dict[str, Any]]:
        with Path(p).open(encoding="utf-8") as f:
            return [json.loads(ln) for ln in f if ln.strip()]

    res = run_soup_remote.remote(
        _load(dev_jsonl),
        _load(svamp_jsonl),
        _load(sealed_jsonl),
        alpha=alpha,
        dir_a=dir_a,
        dir_b=dir_b,
        save_subdir=save_subdir,
    )
    preds = res.pop("preds")

    out_p = Path(report_out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    pdir = Path(preds_dir)
    pdir.mkdir(parents=True, exist_ok=True)
    for split, items in preds.items():
        (pdir / f"{split}.jsonl").write_text(
            "\n".join(json.dumps(x, ensure_ascii=False) for x in items) + "\n",
            encoding="utf-8",
        )
    print(f"Saved Soup report -> {out_p} and Step-6 predictions -> {pdir}/")
