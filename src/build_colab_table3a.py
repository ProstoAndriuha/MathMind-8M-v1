"""Generate a 1-click free Google Colab T4 notebook (`runs/colab_table3a_competitors.ipynb`)
to benchmark key open-weight competitors on Table 3A (`GSM8K dev 300`, `SVAMP 300`, `MGSM-RU 250`).
Saves incremental JSON after every model to `table3a_competitors_colab.json` and auto-downloads it.
"""

from __future__ import annotations

import json
from pathlib import Path

CELL_INSTALL = """# 1. Install deps (runs on free Colab T4)
!pip -q install -U transformers accelerate datasets sympy
import torch
print("CUDA:", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")
"""

CELL_RUN = r'''# 2. Download GSM8K (300), SVAMP (300), MGSM-RU (250) and benchmark competitors
import gc, json, re, time
from fractions import Fraction
from pathlib import Path
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

OUT = Path("table3a_competitors_colab.json")
results = json.loads(OUT.read_text()) if OUT.exists() else {}

def _norm(s):
    return str(s).replace(",", "").replace(" ", "").strip().rstrip(".")

def extract_num(text):
    if not text:
        return None
    seg = text.rsplit("</think>", 1)[-1].strip() if "</think>" in text else text
    for pat in (r"\\boxed\{\s*(?:\\text\{)?\s*([^{}]+?)\s*\}?\s*\}", r"####\s*([+-]?[\d,./]+)"):
        m = re.findall(pat, seg)
        if m:
            return _norm(m[-1])
    m = re.findall(r"(?<![A-Za-z0-9_])(-?\d+(?:\.\d+)?)(?![A-Za-z0-9_])", seg)
    return _norm(m[-1]) if m else None

def is_ok(pred, gold):
    if pred is None:
        return False
    p, g = _norm(pred), _norm(gold)
    if p == g:
        return True
    try:
        return float(p) == float(g) or abs(float(p) - float(g)) < 1e-4
    except Exception:
        return False

def load_suites():
    suites = {}
    g = load_dataset("openai/gsm8k", "main", split="test")
    suites["gsm8k_300"] = [
        {"q": r["question"], "a": _norm(r["answer"].split("####")[-1])}
        for r in list(g)[:300]
    ]
    sv = load_dataset("ChilleD/SVAMP", split="test")
    suites["svamp_300"] = [
        {"q": f"{r['Body'].strip()} {r['Question'].strip()}", "a": _norm(r["Answer"])}
        for r in list(sv)[:300]
    ]
    mg = load_dataset("juletxara/mgsm", "ru", split="test")
    suites["mgsm_ru_250"] = [
        {"q": r["question"], "a": _norm(r["answer_number"])}
        for r in list(mg)[:250]
    ]
    return suites

suites = load_suites()
print({k: len(v) for k, v in suites.items()})

ROSTER = [
    ("SmolLM2-360M", "HuggingFaceTB/SmolLM2-360M-Instruct", "instruct", 512, 24),
    ("Qwen2.5-0.5B", "Qwen/Qwen2.5-0.5B-Instruct", "instruct", 640, 24),
    ("Qwen2.5-1.5B", "Qwen/Qwen2.5-1.5B-Instruct", "instruct", 768, 16),
    ("Qwen2.5-Math-1.5B", "Qwen/Qwen2.5-Math-1.5B-Instruct", "instruct", 768, 16),
    ("AceMath-1.5B", "nvidia/AceMath-1.5B-Instruct", "instruct", 768, 16),
    ("Qwen3-0.6B", "Qwen/Qwen3-0.6B", "reasoning", 1024, 16),
    ("Qwen3-1.7B", "Qwen/Qwen3-1.7B", "reasoning", 1024, 12),
    ("DeepSeek-R1-1.5B", "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B", "reasoning", 1024, 16),
    ("DeepScaleR-1.5B", "agentica-org/DeepScaleR-1.5B-Preview", "reasoning", 1024, 16),
    ("Nemotron-Reas-1.5B", "nvidia/Nemotron-Research-Reasoning-Qwen-1.5B", "reasoning", 1024, 16),
]

for name, hf_id, mode, max_tok, bs in ROSTER:
    if name in results:
        print("[SKIP]", name)
        continue
    print(f"\n=== {name} ({hf_id}) ===", flush=True)
    t0 = time.time()
    try:
        tok = AutoTokenizer.from_pretrained(hf_id, trust_remote_code=True)
        tok.padding_side = "left"
        if tok.pad_token_id is None:
            tok.pad_token_id = tok.eos_token_id or 0
        model = AutoModelForCausalLM.from_pretrained(
            hf_id, dtype=torch.float16, device_map="auto", trust_remote_code=True
        ).eval()
        rec = {"hf_id": hf_id, "mode": mode}
        for sname, rows in suites.items():
            ok_n = 0
            tok_n = 0
            for i in range(0, len(rows), bs):
                ch = rows[i:i+bs]
                prompts = []
                for r in ch:
                    u = f"Solve step by step and put ONLY the final number in \\boxed{{...}}.\n\n{r['q']}"
                    if getattr(tok, "chat_template", None):
                        prompts.append(tok.apply_chat_template([{"role": "user", "content": u}], tokenize=False, add_generation_prompt=True))
                    else:
                        prompts.append(f"User: {u}\nAssistant:")
                enc = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=768).to(model.device)
                in_len = enc["input_ids"].shape[1]
                gk = dict(max_new_tokens=max_tok, pad_token_id=tok.pad_token_id, do_sample=(mode=="reasoning"))
                if mode == "reasoning":
                    gk.update(temperature=0.6, top_p=0.95, top_k=20)
                with torch.inference_mode():
                    out = model.generate(**enc, **gk)
                for j, seq in enumerate(out):
                    gen = seq[in_len:]
                    tok_n += int(gen.shape[0])
                    if is_ok(extract_num(tok.decode(gen, skip_special_tokens=True)), ch[j]["a"]):
                        ok_n += 1
            rec[sname] = {"ok": ok_n, "n": len(rows), "acc": round(ok_n/len(rows), 4), "avg_tok": round(tok_n/len(rows), 1)}
            print(f"  {sname}: {ok_n}/{len(rows)} ({100*ok_n/len(rows):.1f}%)", flush=True)
        rec["sec"] = round(time.time() - t0, 1)
        results[name] = rec
        OUT.write_text(json.dumps(results, indent=2, ensure_ascii=False))
        del model, tok
        gc.collect()
        torch.cuda.empty_cache()
    except Exception as e:
        results[name] = {"error": f"{type(e).__name__}: {e}"}
        OUT.write_text(json.dumps(results, indent=2, ensure_ascii=False))
        print("  [ERR]", name, e)

print("\nDONE! Saved ->", OUT)
try:
    from google.colab import files
    files.download(str(OUT))
except Exception:
    pass
'''

nb = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "accelerator": "GPU",
        "colab": {"gpuType": "T4"},
    },
    "cells": [
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": CELL_INSTALL.splitlines(True)},
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": CELL_RUN.splitlines(True)},
    ],
}

out = Path("runs/colab_table3a_competitors.ipynb")
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(nb, indent=2, ensure_ascii=False), encoding="utf-8")
print("SAVED ->", out)
