---
license: mit
language:
  - en
  - ru
tags:
  - math
  - arithmetic
  - reasoning
  - looped-transformer
  - tiny-llm
  - rlvr
  - grpo
  - onnx
  - int8
  - from-scratch
library_name: pytorch
pipeline_tag: text-generation
---

# MathMind-8M-v1

[![GitHub](https://img.shields.io/badge/GitHub-ProstoAndriuha%2FMathMind--8M--v1-blue)](https://github.com/ProstoAndriuha/MathMind-8M-v1)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**MathMind-8M-v1** (`soup_v5.pt` / `soup_v5_int8.onnx`) is an **8.06M-parameter** from-scratch looped reasoning Transformer trained on a single consumer **RTX 4060 Laptop GPU (8 GB VRAM)** for exact step-by-step integer arithmetic. Full training code, test suite, and benchmark runners are on [GitHub](https://github.com/ProstoAndriuha/MathMind-8M-v1).

On a fair, un-choked **12-model `standard` benchmark** (thinking LLMs given `2048 → 6144` tokens at recommended `temp=0.6`, instruct LLMs `1024 → 2048`), it reaches **`91.5%` greedy accuracy** in only **`294` tokens/problem** — outperforming `DeepScaleR-1.5B` (`86.0%`), `Qwen2.5-Math-1.5B` (`81.5%`), `SmolLM3-3B` (`81.0%`), `Qwen3-0.6B` (`81.0%`), `AceMath-1.5B` (`77.5%`), `DeepSeek-R1-1.5B` (`62.5%`), and `Qwen2.5-1.5B` (`51.5%`) at **`74×–382×` fewer parameters**.

> **Honest Scope:** `MathMind-8M-v1` is a narrow symbolic specialist (`vocab=23`, exact integer `+ - * /` and parentheses). General `1.5B–3B` LLMs handle language, algebra, proofs, and code; top thinking LLMs (`Nemotron-Reas-1.5B` `99.5%`, `Qwen3-1.7B` `95.5%`, `VibeThinker-1.5B` `94.5%`) surpass `v1` on raw accuracy when allowed `3,237–5,051` tokens/problem (`11×–17×` longer).

---

## Model Details

- **Architecture:** Decoder-only Looped Transformer (`MathTransformer`), **`8,057,088` parameters** (`10` physical layers × `2` recurrent loops = `20` effective layers)
- **Width / Heads / FFN:** `d_model=256`, `n_heads=4`, `ffn_dim=704` (SwiGLU), tied `tok_emb`/`lm_head`
- **Positional Encoding:** **NoPE** (causal mask) + **Abacus Embeddings** (`arXiv:2405.17399`) with per-example random digit offset
- **Norms:** Pre-norm `RMSNorm` + `QK-Norm`
- **Vocabulary:** `23` tokens with **LSB-first reversed digits** inside `<think>`
- **Artifacts:**
  - `soup_v5.pt` (`30.8 MB` PyTorch checkpoint — **single release model**)
  - `soup_v5_fp32.onnx` (`30.98 MB` standalone KV-cached ONNX, max prefill diff `2.38e-5`)
  - `soup_v5_int8.onnx` (**`8.04 MB`** deduplicated INT8 ONNX, `342.7 tok/s` avg on 4T CPU)

---

## Evaluation Results

### 1. Fair 12-Model `standard` Leaderboard (`n=40/split`, `seed=1234`)

| Model | Params | Avg Tok | Trunc | `id` | `ood_digits` | `ood_ops` | `ood_both` | `ood_long` | **Mean** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Nemotron-Reas-1.5B | 1,777M | 4,637 | 0.5% | 100.0% | 100.0% | 100.0% | 100.0% | 97.5% | **99.5%** |
| Qwen3-1.7B | 1,721M | 3,237 | 4.5% | 100.0% | 90.0% | 100.0% | 97.5% | 90.0% | **95.5%** |
| VibeThinker-1.5B | 1,544M | 5,051 | 7.5% | 100.0% | 92.5% | 100.0% | 85.0% | 95.0% | **94.5%** |
| **MathMind-8M-v1** | **8.06M** | **294** | **0.0%** | **97.5%** | **87.5%** | **97.5%** | **85.0%** | **90.0%** | **91.5%** |
| DeepScaleR-1.5B | 1,777M | 1,858 | 1.5% | 92.5% | 85.0% | 87.5% | 80.0% | 85.0% | 86.0% |
| Qwen2.5-Math-1.5B | 1,544M | 365 | 1.0% | 95.0% | 92.5% | 77.5% | 87.5% | 55.0% | 81.5% |
| SmolLM3-3B | 3,080M | 2,353 | 11.0% | 95.0% | 70.0% | 95.0% | 75.0% | 70.0% | 81.0% |
| Qwen3-0.6B | 596M | 2,640 | 10.0% | 95.0% | 90.0% | 85.0% | 70.0% | 65.0% | 81.0% |
| AceMath-1.5B | 1,544M | 361 | 0.0% | 97.5% | 75.0% | 77.5% | 80.0% | 57.5% | 77.5% |
| DeepSeek-R1-1.5B | 1,777M | 854 | 2.0% | 85.0% | 70.0% | 72.5% | 52.5% | 32.5% | 62.5% |
| Qwen2.5-1.5B | 1,544M | 350 | 0.0% | 80.0% | 70.0% | 45.0% | 45.0% | 17.5% | 51.5% |
| Arithmetic-SLM-32M | 19.4M | 12 | 0.0% | 2.5% | 0.0% | 0.0% | 2.5% | 0.0% | 1.0% |

### 2. `MathIQ-Bench` Cognitive Suite (`225` Tasks, `seed=2027`)

| Model | Avg Tok | Trunc | `carry` | `nest` | `zdiv` | `prec` | `canc` | `eqAcc` | **`inv3`** | **Mean** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Nemotron-Reas-1.5B | 2,562 | 1.8% | 93.3% | 93.3% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | **97.8%** |
| AceMath-1.5B | 314 | 0.9% | 96.7% | 96.7% | 83.3% | 90.0% | 100.0% | 97.3% | 92.0% | **94.0%** |
| Qwen3-1.7B | 2,902 | 6.7% | 80.0% | 90.0% | 96.7% | 100.0% | 96.7% | 97.3% | 92.0% | **93.4%** |
| VibeThinker-1.5B | 3,291 | 8.0% | 80.0% | 80.0% | 96.7% | 100.0% | 96.7% | 97.3% | 92.0% | 91.8% |
| SmolLM3-3B | 2,020 | 8.0% | 70.0% | 93.3% | 83.3% | 96.7% | 96.7% | 98.7% | 96.0% | 89.8% |
| Qwen2.5-Math-1.5B | 310 | 0.0% | 90.0% | 86.7% | 66.7% | 96.7% | 100.0% | 92.0% | 80.0% | 88.7% |
| Qwen3-0.6B | 2,151 | 6.2% | 63.3% | 63.3% | 90.0% | 93.3% | 100.0% | 100.0% | 100.0% | 85.0% |
| DeepScaleR-1.5B | 483 | 0.0% | 73.3% | 83.3% | 86.7% | 76.7% | 100.0% | 88.0% | 68.0% | 84.7% |
| DeepSeek-R1-1.5B | 414 | 0.4% | 60.0% | 53.3% | 73.3% | 83.3% | 90.0% | 80.0% | 44.0% | 73.3% |
| **MathMind-8M-v1** (`fmt=100%`) | **—** | **0.0%** | **66.7%** | **70.0%** | **10.0%** | **96.7%** | **60.0%** | **89.3%** | **76.0%** | **65.4%** |

### 3. Training Stages / Technology Gains (`8M`)

| Stage | Technique Added | `standard` Mean | IQ Base-5 |
| :--- | :--- | ---: | ---: |
| `v1` (`6.45M`) | `reverse_digits` + `Abacus` + `Muon` + Dr. GRPO | 18.5% | — |
| `v2` (`8.06M`) | `10L` + `Abacus(offset=16)` + Dr. GRPO / DAPO | 67.5% | 24.4% |
| `v3` | `scratchpad_mul` + `errors_v2` replay (`mul: 265 → 4`) | 85.8% | 39.2% |
| `v4 / v4.1` | `scratchpad_div` + `ans_weight=2.5` + `hard-buckets` RL | 87.6% | 50.0% |
| `v5-SFT` | `10L × 2 loops` + `NoPE` + `scratchpad_addsub` + `EMA` | 88.7% | 44.8% |
| `v5.1-SFT` | Error mining replay (`max_seq_len=1280`) | 89.7% | 56.8% |
| **`soup_v5` (v1)** | **Dr. GRPO `--step-credit` + Model Soup (`0.4 / 0.6`)** | **91.5%** | **57.2%** |

### 4. Unseen OOD Stress Suite (`seed=2026`, `n=50/split`, `2048` tok)

Base SFT trained strictly on **`≤5` digits** and **`≤8` ops**. `digits_9_10` and `ops_15_20` were never seen during training, mining, or RL.

| Split | Greedy (Pure) | `BoK8+SC` (AST) | `pass@8` |
| :--- | ---: | ---: | ---: |
| `digits_6_8` | `60.0%` (`50.0%` EM) | `62.0%` (`52.0%` EM) | `62.0%` |
| `ops_10_14` | `54.0%` (`24.0%` EM) | `54.0%` (`26.0%` EM) | `60.0%` |
| `stress_all_neg` | `84.0%` (`46.0%` EM) | `86.0%` (`48.0%` EM) | `88.0%` |
| `hard_div_only` | `68.0%` (`42.0%` EM) | `74.0%` (`42.0%` EM) | `80.0%` |
| `extreme_mix` | `20.0%` (`6.0%` EM) | `28.0%` (`12.0%` EM) | `34.0%` |
| `digits_9_10` *(never seen)* | `6.0%` (`2.0%` EM) | `6.0%` (`2.0%` EM) | `8.0%` |
| `ops_15_20` *(never seen)* | `16.0%` (`4.0%` EM) | `18.0%` (`4.0%` EM) | `18.0%` |
| **Base-5 / All-7 Mean** | **`57.2%` / `44.0%`** | **`60.8%` / `46.9%`** | **`66.4%` / `50.0%`** |

---

## Usage

### PyTorch (GPU CUDA Graph + PLD)

```python
import torch
from pathlib import Path
from src.tokenizer import MathTokenizer
from src.train_sft import load_checkpoint

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tok = MathTokenizer()
model, cfg, meta = load_checkpoint(Path("runs/soup_v5.pt"), device)
model.eval()

expr = "482917 * 6384"
prompt = torch.tensor([tok.encode(tok.format_prompt(expr))], dtype=torch.long, device=device)
with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
    full_ids, _, _ = model.generate(
        prompt, max_new_tokens=1024, temperature=0.0,
        use_static_cache=True, use_cuda_graph=(device.type == "cuda"),
        use_pld=True, pld_ngram=3, pld_draft_k=10,
    )
_, ans, fmt_ok = tok.parse_completion(tok.decode(full_ids[0, prompt.shape[1]:].tolist()), reverse_cot_digits=bool(meta["reverse_cot_digits"]))
print("Answer:", ans, "| Format OK:", fmt_ok)
```

### Standalone CPU (ONNX INT8, `8.04 MB`)

```python
import onnxruntime as ort
from src.export_onnx import generate_onnx
from src.tokenizer import MathTokenizer

tok = MathTokenizer()
sess = ort.InferenceSession("runs/onnx/soup_v5_int8.onnx", providers=["CPUExecutionProvider"])
out_ids, sec = generate_onnx(sess, tok, "482917 * 6384", n_eff_layers=20, n_heads=4, head_dim=64)
_, ans, _ = tok.parse_completion(tok.decode(out_ids), reverse_cot_digits=True)
print(f"Answer: {ans} ({len(out_ids)/sec:.1f} tok/s on CPU)")
```

---

## Limitations

- **Exact integer arithmetic only** (`+ - * /`, parentheses, negatives). No fractions, floats, algebra, or natural-language word problems.
- **Full-expression rewriting bottleneck:** Long-tail copying slips appear on extreme lengths (`15–20` ops, `9–10+` digits). Fixed in planned `MathMind v1.5` via `SSA/DAG`.
- **Internal zeros in division (`zero_quotient_div: 10.0%`):** Fixed in `v1.5` via explicit `r < d -> 0` scratchpad steps.
- **Fixed 2-loop depth:** Always run with `num_loops=2` (`L1 == L2` agreement is `19.7%`).
