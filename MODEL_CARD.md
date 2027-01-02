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
  - gguf
  - from-scratch
library_name: pytorch
pipeline_tag: text-generation
---

# MathMind-7M-v1.5 + Translator v3

[![GitHub](https://img.shields.io/badge/GitHub-ProstoAndriuha%2FMathMind--8M--v1-blue)](https://github.com/ProstoAndriuha/MathMind-8M-v1)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A compact, verifiable neuro-symbolic math system combining:
- **`MathMind-7M-v1.5`** (`7,169,028` parameters, **`7.40 MB` INT8 ONNX**, trained from scratch on a single RTX 4060 8 GB) — exact multi-step `SSA/DAG` arithmetic & exact fractions engine.
- **`Translator v3`** (`Qwen3-1.7B` fine-tune, `3.3 GB` BF16 / **`1.05 GB` `Q4_K_M` GGUF**, Apache 2.0 base) — EN/RU word-problem → `IR v0.1` compiler with `ir_v01.gbnf` grammar decoding.

---

## Model Details

### `MathMind-7M-v1.5` (Symbolic Core)
- **Architecture:** Decoder-only Looped Transformer (`4` physical layers × `5` recurrent loops = `20` effective layers)
- **Dimensions:** `d_model=384`, `n_heads=6`, `vocab_size=78`
- **Encodings & Innovations:** `NoPE` + `Abacus Embeddings` (`max_pos=128, max_offset=32`) + `Paren-Depth` + `Cross-Operand Position Coupling` + `ResFormer` + `QK-Norm`
- **Checkpoint / Export:** `runs/v15_super_polished/super_combo_polished_qat.pt`, standalone INT8 ONNX (**`7.40 MB`**, `111.2 tok/s` on 2-thread CPU)

### `Translator v3` (EN/RU → `IR v0.1`)
- **Base:** `Qwen/Qwen3-1.7B` (Apache 2.0)
- **Artifacts:** `runs/translator_v3_qwen3_1_7b_final/` (`3.3 GB` BF16), `runs/translator_v3_gguf/translator_v3_q4_k_m.gguf` (**`1.05 GB`**, **`2,060.5 tok/s` prompt / `146.7 tok/s` gen** on CUDA with `--grammar-file ir_v01.gbnf`)
- **Vocab Trim (experimental build):** `151,936 → 18,048` tokens (`88.12%` trimmed, **`-523.0 MB` BF16 saved**; RU `top1_match=true, max_logit_diff=0.0`; EN caught 1 unseen BPE `" clips"` — requires `tokenizer.json` remap/fallback before production use)

---

## Evaluation Results

### 1. Table 1 — Pure Arithmetic & `MathIQ-225` (`MathMind-7M-v1.5` vs `v1` vs Competitors)

| Model | Params | `v1_5split` (200) | `MathIQ-225` (225) | `inv3` | Avg Tok (`std` / `MathIQ`) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Nemotron-Reas-1.5B | 1,777.1M | **99.5%** | **97.78%** | **100.0%** | 4,637 / 2,563 |
| **`MathMind-7M-v1.5` (ours)** | **7.17M** | **99.0%** | **96.44%** | **96.0%** | **~77** |
| Qwen3-1.7B | 1,720.6M | 95.5% | 93.44% | 92.0% | 3,237 / 2,902 |
| VibeThinker-1.5B | 1,543.7M | 94.5% | 91.78% | 92.0% | 5,051 / 3,291 |
| AceMath-1.5B | 1,543.7M | 77.5% | 94.00% | 92.0% | 361 / 314 |
| SmolLM3-3B | 3,075.1M | 81.0% | 89.78% | 96.0% | 2,353 / 2,020 |
| Qwen2.5-Math-1.5B | 1,543.7M | 81.5% | 88.67% | 80.0% | 365 / 310 |
| Qwen3-0.6B | 596.1M | 81.0% | 85.00% | 100.0% | 2,641 / 2,151 |
| DeepScaleR-1.5B | 1,777.1M | 86.0% | 84.67% | 68.0% | 1,858 / 483 |
| **`MathMind-8M-v1` (`soup_v5`)** | **8.06M** | **91.5%** | **65.44%** | **76.0%** | **294 / —** |
| DeepSeek-R1-1.5B | 1,777.1M | 62.5% | 73.33% | 44.0% | 855 / 414 |
| Qwen2.5-1.5B | 1,543.7M | 51.5% | — | — | 351 / — |
| Arithmetic-SLM-32M | 19.4M | 1.0% | — | — | 12 / — |

*Extended `MathMind-7M-v1.5` internal suites (`runs/bench_v15_super_polished_full.json`): `iq_7split 86.8%` (250), `w2_300 95.0%` (500), `stage_b100 92.5%` (40), `edge350 87.6%` (250), `Counterfactual 100.0% (50/50)`.*

### 2. Table 2 — 17-Model Symbolic Suite (`n=300`, `6×50` categories, Kaggle `T4×2`)

| Model | Params | Avg Tok | **`fractions_exact`** | `ssa_multistep` | **Raw Overall** |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `IR v0.1 Oracle` | — | — | 50/50 | 50/50 | 300/300 (100.0%) |
| Qwen2.5-Math-1.5B | 1,543.7M | 435.4 | 0/50 | 50/50 | 247/300 (82.3%) |
| AceMath-1.5B | 1,543.7M | 372.9 | 0/50 | 50/50 | 245/300 (81.7%) |
| DeepScaleR-1.5B | 1,777.1M | 1,349.5 | 4/50 | 49/50 | 244/300 (81.3%) |
| DeepSeek-R1-1.5B | 1,777.1M | 462.1 | 1/50 | 49/50 | 240/300 (80.0%) |
| SmolLM3-3B | 3,075.1M | 1,306.3 | 1/50 | 49/50 | 239/300 (79.7%) |
| Qwen3-0.6B | 596.1M | 1,431.6 | 3/50 | 46/50 | 233/300 (77.7%) |
| VibeThinker-1.5B | 1,543.7M | 1,509.5 | 4/50 | 35/50 | 215/300 (71.7%) |
| Nemotron-Reas-1.5B | 1,777.1M | 1,524.3 | 12/50 | 25/50 | 214/300 (71.3%) |
| Qwen3-1.7B | 1,720.6M | 1,512.7 | 3/50 | 28/50 | 198/300 (66.0%) |
| Qwen2.5-1.5B | 1,543.7M | 156.8 | 0/50 | 27/50 | 188/300 (62.7%) |
| Qwen2.5-0.5B | 494.0M | 306.0 | 0/50 | 38/50 | 171/300 (57.0%) |
| **MathMind-7M-v1.5 (INT8)** | **7.17M** | **76.8** | **33/50 (66.0%)** | **50/50 (100%)** | **83/300** *(83/100 supp.)* |
| **MathMind-8M-v1** | **8.06M** | **83.2** | *0/50 (unsupp.)* | **50/50 (100%)** | **50/300** *(50/50 supp.)* |
| SmolLM2-360M | 361.8M | 163.0 | 1/50 | 0/50 | 13/300 (4.3%) |
| SmolLM2-135M | 134.5M | 364.2 | 1/50 | 0/50 | 11/300 (3.7%) |
| Supra-50M | 51.8M | 128.0 | 0/50 | 0/50 | 2/300 (0.7%) |
| Ant-10M / Ant-5M | 9.9M / 4.7M | 128.0 | 0/50 | 0/50 | 0/300 (0.0%) |

*`Arithmetic-SLM-32M` errored on `tie_weights(recompute_mapping)` in Kaggle `transformers`.*

### 3. Table 3A — Word Problems (Colab `T4`, 10/10 competitors)

| Model | `GSM8K` (300) | `SVAMP` (300) | **`MGSM-RU` (250)** |
| :--- | ---: | ---: | ---: |
| **Translator v3 + MathMind-7M-v1.5 (Hybrid E2E)** | **72.67%** *(EN 81.3 / RU 64.0)* | **85.33%** *(100% core)* | **`67.2%`** *(70.8% Tr.)* |
| AceMath-1.5B | 88.0% | 92.3% | 60.4% |
| Qwen2.5-Math-1.5B | 86.0% | 91.7% | 22.8% |
| DeepSeek-R1-1.5B | 74.7% | 82.3% | 49.2% |
| Qwen2.5-1.5B | 73.0% | 83.0% | 50.4% |
| DeepScaleR-1.5B *(1024t cap)* | 55.0% | 75.3% | 46.8% |
| Qwen3-0.6B | 52.7% | 71.3% | 51.2% |
| Qwen2.5-0.5B | 44.0% | 56.3% | 20.0% |
| Qwen3-1.7B *(1024t cap)* | 36.7% | 59.0% | 45.2% |
| Nemotron-Reas-1.5B *(1024t cap)* | 24.0% | 45.3% | 28.0% |
| SmolLM2-360M | 11.7% | 19.3% | 1.2% |

*Sealed holdout (`n=200`): `62.0%` Hybrid E2E (`EN 65.0% / RU 59.0%`, `94.3%` core accuracy on eligible IR).*

### 4. Table 3B — OOD Competition Math (Equal Fixed Budget vs Official Cards)

**Fixed budget** (`max_new_tokens=1536` reasoning / `1024` instruct on Kaggle `T4×2`):

| Model | Budget | `aime_2024` (30) | `aime_2025` (30) | `amc_2023` (83) | `math500_en` (100) | `math500_ru` (100) | `minervamath` (100) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| AceMath-1.5B | 1,024t | 10.0% (3) | **13.3% (4)** | 39.8% (33) | **66.0%** | **59.0%** | **22.0%** |
| Qwen2.5-Math-1.5B | 1,024t | 10.0% (3) | 6.7% (2) | **43.4% (36)** | 61.0% | 48.0% | 16.0% |
| DeepScaleR-1.5B | 1,536t | 3.3% (1) | 0.0% (0) | 15.7% (13) | 44.0% | 41.0% | 10.0% |
| DeepSeek-R1-1.5B | 1,536t | 3.3% (1) | 0.0% (0) | 10.8% (9) | 37.0% | 42.0% | 11.0% |
| Qwen3-0.6B | 1,536t | 3.3% (1) | 0.0% (0) | 15.7% (13) | 30.0% | 28.0% | 8.0% |
| Qwen3-1.7B | 1,536t | 3.3% (1) | 6.7% (2) | 12.0% (10) | 23.0% | 30.0% | 8.0% |
| VibeThinker-1.5B | 1,536t | 0.0% (0) | 0.0% (0) | 12.0% (10) | 27.0% | 32.0% | 9.0% |
| Nemotron-Reas-1.5B | 1,536t | 0.0% (0) | 0.0% (0) | 10.8% (9) | 27.0% | 29.0% | 9.0% |
| SmolLM3-3B *(12h cap)* | 1,536t | 3.3% (1) | 3.3% (1) | 12.0% (10) | *N/A* | *N/A* | *N/A* |
| **Translator v3 (ours)** | IR v0.1 | 0.0% *(70% parse)* | 0.0% *(63.3%)* | 10.8% *(66.3%)* | **27.0%** *(L1 54.5%)* | 18.0% *(L1 45.5%)* | 6.0% *(46%)* |

*Every reasoning model above averaged exactly `1,536.0` tokens on every Table 3B suite — truncated mid-`<think>`.*

**Official author-reported model-card / paper scores** *(unrestricted / long-context `8k–40k` — NOT directly comparable to fixed `1,024t`/`1,536t` runs; `—` = not reported in primary source)*:

| Model | `GSM8K` | `AIME 2024` | `AIME 2025` | `AMC 2023` | `MATH / MATH-500` | `Minerva` | Protocol / Source |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| VibeThinker-1.5B | — | **80.3%** | **74.4%** | — | — | — | `max_len=40,960`, `HMMT25: 50.4%` (card) |
| Nemotron-Reas-1.5B | — | 48.13% | 33.33% | **79.29%** | **91.89%** | **47.98%** | `pass@1`, long ctx, `Olympiad: 60.22%` (card) |
| DeepScaleR-1.5B | — | 43.1% | 31.46%† | 73.6% | 87.8% | 30.2% | `avg@16`, `8k→24k`, `Olympiad: 50.0%` (card) |
| DeepSeek-R1-1.5B | — | 28.9% | 22.71%† | 62.9% | 83.9% | 26.5%† | `pass@1`, `32k` ctx (card; †peer card) |
| SmolLM3-3B *(think)* | 67.63% *(base)* | — | 36.7% | — | 46.10% *(base)* | — | Extended thinking, `GSM-Plus: 83.4%` (card) |
| Qwen3-1.7B *(think)* | 65.88% *(base)* | — | 30.7% | — | 41.64% *(base)* | — | Extended thinking, `GSM-Plus: 79.4%` (`SmolLM3` card) |
| Qwen3-0.6B | — | — | — | — | — | — | Not tabulated in local card |
| AceMath-1.5B-Instruct | **86.95%** | — | — | — | 76.84% | 41.54% | Greedy `pass@1` (AceMath paper) |
| Qwen2.5-Math-1.5B-Instruct | 84.80% | — | — | — | 75.80% *(~80% TIR)* | 29.40% | Greedy CoT (AceMath / Qwen2.5-Math report) |
| Qwen2.5-1.5B-Instruct | 73.2% | — | — | — | 55.2% | — | Qwen2.5 Technical Report |
| Qwen2.5-0.5B-Instruct | 49.6% | — | — | — | 34.4% | — | Qwen2.5 Technical Report |
| SmolLM2-360M-Instruct | 7.43% | — | — | — | — | — | `5-shot` (card) |
| SmolLM2-135M-Instruct | 1.4% | — | — | — | — | — | `5-shot` (card) |

---

## Limitations & Disclosures

- **Compute & budget limit:** All competitor evaluations were performed on **free-tier `Kaggle T4×2` and `Colab T4` GPUs** with fixed `max_new_tokens=1536/1024`. Reasoning models that require `8k–32k` tokens per problem are truncated mid-thought under this budget.
- **IR v0.1 scope:** `MathMind-7M-v1.5` covers exact `ssa_multistep` and `fractions_exact` arithmetic only. Symbolic combinatorics, linear equations, number theory, powers/roots/logs, and competition proofs are outside `IR v0.1` (handled via hybrid fallback or left for future IR versions).
- **Vocab Trim EN edge case:** `runs/translator_v3_trimmed/` saves `523.0 MB` BF16 with exact RU parity (`max_logit_diff=0.0`), but 1 unseen EN BPE token (`" clips"`) fell back — do not ship trimmed weights without remapping `tokenizer.json`.
- **Legacy model:** `MathMind-8M-v1` (`soup_v5.pt`, `8.04 MB` INT8 ONNX, `91.5%` on fair 12-model `standard` integer arithmetic suite) remains available for pure integer arithmetic.
