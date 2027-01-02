---
license: mit
language:
  - en
  - ru
tags:
  - math
  - arithmetic
  - fractions
  - reasoning
  - looped-transformer
  - tiny-llm
  - neuro-symbolic
  - rlvr
  - grpo
  - onnx
  - int8
  - from-scratch
library_name: pytorch
pipeline_tag: text-generation
---

# MathMind-7M-v1.5

[![GitHub](https://img.shields.io/badge/GitHub-ProstoAndriuha%2FMathMind--8M--v1-blue)](https://github.com/ProstoAndriuha/MathMind-8M-v1)
[![Translator v3](https://img.shields.io/badge/%F0%9F%A4%97%20Companion-MathMind--Translator--v3-yellow)](https://huggingface.co/prostoandriuha/MathMind-Translator-v3)
[![Legacy v1](https://img.shields.io/badge/%F0%9F%A4%97%20Legacy-MathMind--8M--v1-lightgrey)](https://huggingface.co/prostoandriuha/MathMind-8M-v1)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**`MathMind-7M-v1.5`** is a **`7.17M`-parameter (`7.40 MB` INT8 ONNX)** looped Transformer trained **from scratch on a single RTX 4060 (8 GB)** to serve as a fast, verifiable symbolic core for exact multi-step `SSA/DAG` arithmetic and exact rational fractions.

- **Pure arithmetic (`v1_5split`, `n=200`):** **`99.0%`** (**`#2` overall**, `0.5 pp` behind `Nemotron-Reas-1.5B` at **`248×` fewer parameters** and **`~60×` fewer tokens**).
- **`MathIQ-225` (cognitive & structural axes):** **`96.44%`** (`inv3 96.0%`, up from `v1`'s `65.44%` / `76.0%`).
- **`#1` on `fractions_exact` (Table 2, `n=50`):** **`33/50 (66.0%)`** vs `Nemotron-Reas-1.5B` (`12/50`), `DeepScaleR-1.5B` (`4/50`), `VibeThinker-1.5B` (`4/50`), `Qwen2.5-Math-1.5B` / `AceMath-1.5B` (`0/50`).
- **Counterfactual faithfulness:** **`100.0% (50/50)`** followed, `0` memorized.
- **CPU speed (2 threads, INT8 ONNX):** **`111.2 tok/s`** (`690.4 ms` avg latency, `76.8` avg tokens).

For end-to-end **English & Russian word problems** (`MGSM-RU #1: 67.2%`, `SVAMP: 85.33%`, `GSM8K: 72.67%`), pair this engine with **[`prostoandriuha/MathMind-Translator-v3`](https://huggingface.co/prostoandriuha/MathMind-Translator-v3)**.

---

## Architecture & Files

| Property | Value |
| :--- | :--- |
| Parameters | `7,169,028` (`7.17M`) |
| Effective depth | `4` physical layers × `5` recurrent loops = `20` effective layers |
| Dimensions | `d_model=384`, `n_heads=6`, `vocab_size=78`, `max_seq_len=1024` |
| Positional / Structural Encodings | `NoPE` + `Abacus Embeddings` (`max_pos=128, max_offset=32`) + `Paren-Depth` + `Cross-Operand Position Coupling` |
| Stability & Training | `ResFormer` + `QK-Norm` + SFT + RLVR/GRPO + QAT (`super_combo_polished_qat.pt`) |
| License | **MIT** |

Included artifacts:
- `super_combo_polished_qat.pt` — PyTorch checkpoint (`~28 MB`, QAT weights)
- `onnx/` — standalone FP32 & INT8 ONNX exports (**`7.40 MB`** INT8)
- `bench_v15_super_polished_full.json` — full internal evaluation JSON

---

## Benchmarks

### 1. Table 1A — `v1_5split` Pure Arithmetic (`n=200`, 13 models)

| Model | Params | Avg Tok | `id` | `ood_digits` | `ood_ops` | `ood_both` | `ood_long` | **Mean Acc** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Nemotron-Reas-1.5B | 1,777.1M | 4,637.0 | 100.0% | 100.0% | 100.0% | 100.0% | 97.5% | **99.5%** |
| **`MathMind-7M-v1.5` (ours)** | **7.17M** | **~77** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **95.0%** | **99.0%** |
| Qwen3-1.7B | 1,720.6M | 3,236.8 | 100.0% | 90.0% | 100.0% | 97.5% | 90.0% | 95.5% |
| VibeThinker-1.5B | 1,543.7M | 5,050.8 | 100.0% | 92.5% | 100.0% | 85.0% | 95.0% | 94.5% |
| **`MathMind-8M-v1` (`soup_v5`)** | **8.06M** | **293.8** | 97.5% | 87.5% | 97.5% | 85.0% | 90.0% | **91.5%** |
| DeepScaleR-1.5B | 1,777.1M | 1,858.0 | 92.5% | 85.0% | 87.5% | 80.0% | 85.0% | 86.0% |
| Qwen2.5-Math-1.5B | 1,543.7M | 365.0 | 95.0% | 92.5% | 77.5% | 87.5% | 55.0% | 81.5% |
| SmolLM3-3B | 3,075.1M | 2,353.3 | 95.0% | 70.0% | 95.0% | 75.0% | 70.0% | 81.0% |
| Qwen3-0.6B | 596.1M | 2,640.5 | 95.0% | 90.0% | 85.0% | 70.0% | 65.0% | 81.0% |
| AceMath-1.5B | 1,543.7M | 361.2 | 97.5% | 75.0% | 77.5% | 80.0% | 57.5% | 77.5% |
| DeepSeek-R1-1.5B | 1,777.1M | 854.5 | 85.0% | 70.0% | 72.5% | 52.5% | 32.5% | 62.5% |
| Qwen2.5-1.5B | 1,543.7M | 350.5 | 80.0% | 70.0% | 45.0% | 45.0% | 17.5% | 51.5% |
| Arithmetic-SLM-32M | 19.4M | 11.6 | 2.5% | 0.0% | 0.0% | 2.5% | 0.0% | 1.0% |

### 2. Table 1B — `MathIQ-225` Cognitive & Structural Axes (`n=225`, 11 models)

| Model | Params | Avg Tok | **`MathIQ-225` Mean** | `inv3` (3/3 invariance) |
| :--- | ---: | ---: | ---: | ---: |
| Nemotron-Reas-1.5B | 1,777.1M | 2,562.5 | **97.78%** | **100.0%** |
| **`MathMind-7M-v1.5` (ours)** | **7.17M** | **~77** | **96.44%** | **96.0%** |
| AceMath-1.5B | 1,543.7M | 313.5 | 94.00% | 92.0% |
| Qwen3-1.7B | 1,720.6M | 2,901.9 | 93.44% | 92.0% |
| VibeThinker-1.5B | 1,543.7M | 3,291.2 | 91.78% | 92.0% |
| SmolLM3-3B | 3,075.1M | 2,020.2 | 89.78% | 96.0% |
| Qwen2.5-Math-1.5B | 1,543.7M | 310.3 | 88.67% | 80.0% |
| Qwen3-0.6B | 596.1M | 2,151.1 | 85.00% | 100.0% |
| DeepScaleR-1.5B | 1,777.1M | 482.7 | 84.67% | 68.0% |
| DeepSeek-R1-1.5B | 1,777.1M | 414.2 | 73.33% | 44.0% |
| **`MathMind-8M-v1` (`soup_v5`)** | **8.06M** | — | **65.44%** | **76.0%** |

*Axis breakdown (`MathMind-7M-v1.5`): `carry_domino 96.67%`, `deep_nesting 93.33%`, `zero_quotient_div 96.67%`, `precedence_chains 100.0%`, `cancellation_invariants 93.33%`, `equiv_consistency 97.33%`.*

### 3. Extended Internal Stress Suites (`MathMind-7M-v1.5`)

| Suite | `n` | Score | Sub-split Highlights |
| :--- | ---: | ---: | :--- |
| `iq_7split` | 250 | **`86.8%`** | `stress_all_neg 100%`, `hard_div_only 96%`, `ops_10_14 84%`, `extreme_mix 80%`, `digits_6_8 74%` |
| `w2_300` | 500 | **`95.0%`** | `power/sqrt/rewrite_blowup/div0/abs/quadratic 100%`, `system2x2 98%`, `linear_eq 94%`, `modulo 82%`, `gcd 76%` |
| `stage_b100` | 40 | **`92.5%`** | `round_hundreds_percent 100%` (20/20), `rational_fractions 85%` (17/20) |
| `edge350` | 250 | **`87.6%`** | `asymmetric_alignment 100%`, `zero_quotient_div 100%`, `sign_binding 98%`, `high_live_range 98%`, `leading_zero_ghosting 42%` |
| `Counterfactual` | 50 | **`100.0%`** | `50/50` followed, `0` memorized |

### 4. Table 2 — Symbolic Suite Highlights (`n=300`, `6×50`, Kaggle `T4×2`)

`MathMind-7M-v1.5` supports `ssa_multistep` and `fractions_exact` in `IR v0.1` (`100/300` supported; unsupported categories scored `0/50` in raw overall). Full 17-model table is in the [GitHub README](https://github.com/ProstoAndriuha/MathMind-8M-v1#2-table-2--17-model-symbolic-suite-n300-6--50-categories).

| Model | Params | Avg Tok | **`fractions_exact`** | `ssa_multistep` | **Raw Overall** |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `IR v0.1 Oracle` | — | — | 50/50 | 50/50 | 300/300 (100.0%) |
| Qwen2.5-Math-1.5B | 1,543.7M | 435.4 | 0/50 | 50/50 | 247/300 (82.3%) |
| AceMath-1.5B | 1,543.7M | 372.9 | 0/50 | 50/50 | 245/300 (81.7%) |
| DeepScaleR-1.5B | 1,777.1M | 1,349.5 | 4/50 | 49/50 | 244/300 (81.3%) |
| DeepSeek-R1-1.5B | 1,777.1M | 462.1 | 1/50 | 49/50 | 240/300 (80.0%) |
| SmolLM3-3B | 3,075.1M | 1,306.3 | 1/50 | 49/50 | 239/300 (79.7%) |
| Nemotron-Reas-1.5B | 1,777.1M | 1,524.3 | 12/50 | 25/50 | 214/300 (71.3%) |
| **`MathMind-7M-v1.5` (INT8)** | **7.17M** | **76.8** | **`33/50 (66.0%)`** | **`50/50 (100%)`** | **83/300** *(83/100 supp.)* |
| **`MathMind-8M-v1` (`soup_v5`)** | **8.06M** | **83.2** | 0/50 | 50/50 | 50/300 *(50/50 supp.)* |

---

## Limitations

- **Scope (`IR v0.1`):** Covers exact multi-step integer arithmetic (`ssa_multistep`) and exact rational fractions (`fractions_exact`). It does **not** directly accept natural-language text (use `MathMind-Translator-v3`) and does **not** yet cover symbolic combinatorics, number theory, linear equations, or competition proofs.
- **Leading-zero edge case:** On `edge350`, `leading_zero_ghosting` is `42%` (while `asymmetric_alignment` and `zero_quotient_div` are `100%`).
- **Single-model ceiling vs Nemotron:** On raw pure-arithmetic accuracy `Nemotron-Reas-1.5B` is slightly ahead (`99.5%` vs `99.0%`, `MathIQ 97.78%` vs `96.44%`), at `248×` more parameters and `33–60×` more tokens.

---

## Quick Start

```bash
git clone https://github.com/ProstoAndriuha/MathMind-8M-v1.git
cd MathMind-8M-v1
# Run standalone INT8 ONNX or E2E solver with Translator v3
.venv/bin/python -m src.e2e_v15 --help
```

## License

MIT License. Trained completely from scratch without proprietary weights.
