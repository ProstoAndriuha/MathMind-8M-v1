# MathMind-7M-v1.5 + Translator v3

[![Hugging Face MathMind-7M-v1.5](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-MathMind--7M--v1.5-green)](https://huggingface.co/prostoandriuha/MathMind-7M-v1.5)
[![Hugging Face Translator v3](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-MathMind--Translator--v3-yellow)](https://huggingface.co/prostoandriuha/MathMind-Translator-v3)
[![Legacy v1](https://img.shields.io/badge/%F0%9F%A4%97%20Legacy-MathMind--8M--v1-lightgrey)](https://huggingface.co/prostoandriuha/MathMind-8M-v1)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A compact, verifiable neuro-symbolic math system combining:
- **`MathMind-7M-v1.5`** (`7,169,028` params, **`7.40 MB` INT8 ONNX**, `4` physical layers × `5` loops = `20` effective layers, `d_model=384`, `NoPE + Abacus + Paren-Depth + Pos-Coupling + ResFormer`, `vocab=78`) — exact multi-step `SSA/DAG` arithmetic & fractions engine.
- **`Translator v3`** (`Qwen3-1.7B` fine-tune, `3.3 GB` BF16 / **`1.05 GB` `Q4_K_M` GGUF**) — EN/RU word-problem → `IR v0.1` compiler (`ir_v01.gbnf` grammar-constrained).

### Headline Results

- **`#1` on `MGSM-RU` (Russian word problems, `n=250`):** **`67.2%`** Hybrid E2E (`70.8%` Translator oracle) vs **`AceMath-1.5B` (`60.4%`)**, `Qwen3-0.6B` (`51.2%`), `Qwen2.5-1.5B` (`50.4%`), `DeepSeek-R1-1.5B` (`49.2%`), `DeepScaleR-1.5B` (`46.8%`), `Qwen3-1.7B` (`45.2%`), `Qwen2.5-Math-1.5B` (`22.8%`).
- **`#1` on `fractions_exact` (Table 2, `n=50`):** **`33/50 (66.0%)`** at **`7.17M` (`7.40 MB`)** vs `Nemotron-Reas-1.5B` (`12/50`, `24.0%`), `DeepScaleR-1.5B` (`4/50`), `VibeThinker-1.5B` (`4/50`), `Qwen3-0.6B/1.7B` (`3/50`), `DeepSeek-R1-1.5B` / `SmolLM3-3B` (`1/50`), and **`0/50`** for `Qwen2.5-Math-1.5B`, `AceMath-1.5B`, `Qwen2.5-1.5B`, `Qwen2.5-0.5B`.
- **Parity with `Qwen2.5-1.5B` on EN word problems:** `GSM8K dev (300)` **`72.67%`** (`EN 81.3% / RU 64.0%`, `95.8%` core accuracy on eligible IR), `SVAMP (300)` **`85.33%`** (**`100.0%`** core accuracy on `232/232` eligible IR).
- **Strong symbolic core (`MathMind-7M-v1.5`):** `v1_5split 99.0%`, `MathIQ-225 96.44%` (`inv3 96%`), `w2_300 95.0%`, `edge350 87.6%`, `stage_b100 92.5%`, `Counterfactual 100% (50/50)`.
- **Fast local inference:** GGUF `Q4_K_M` CUDA (`llama-cli -ngl 99 --grammar-file ir_v01.gbnf`) **`2,060.5 tok/s` prompt / `146.7 tok/s` gen** (`12.9×` vs CPU `11.4 tok/s`); CPU INT8 ONNX (`threads=2`) **`111.2 tok/s`** (`v1`: `149.0 tok/s`).
- **Physical `Vocab Trim` (`src/trim_vocab_v3.py`):** `151,936 → 18,048` tokens (`88.12%` trimmed), `3,281.8 MB → 2,758.8 MB` (**`-523.0 MB` BF16 saved**). RU parity: `top1_match=true, max_logit_diff=0.0`; EN caveat: 1 unseen BPE token (`" clips"`) requires `tokenizer.json` remap/fallback for production.

> **Honest Compute & Budget Disclosure:** All competitor runs below were executed on **free-tier cloud GPUs (`Kaggle T4×2` and `Google Colab T4`)** without budget for `8k–32k`-token multi-sample evaluations. Reasoning models (`<think>...</think>`) were capped at **`max_new_tokens=1536` (Kaggle)** and **`1024` (Colab)**, causing mid-thought truncation (`avg_tok=1349–1524` / `1024.0`). Table 3B therefore includes a **separate reference table of official author-reported model-card scores** so readers can see both (a) **what each model achieves under an equal fixed token budget** (our primary table, including `avg_tok` cost/problem) and (b) **what reasoning models report under unrestricted `8k–32k` context**.

---

## 1. Table 1 — Pure Arithmetic & `MathIQ-225` Leaderboards (`MathMind-7M-v1.5` vs `v1` vs Competitors)

Data: `runs/bench_v15_super_polished_full.json` (`MathMind-7M-v1.5`, `7,169,028` params, `7.40 MB` INT8 ONNX), `runs/bench_fair_standard.json` (12-model fair `standard` 5-split, `n=200`), and `runs/bench_fair_math_iq.json` (`MathIQ-225`, `n=225`).

### Table 1A — `v1_5split` Pure Arithmetic (`n=200`, 13 models)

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

*`MathMind-7M-v1.5` hits **`99.0%`** (**`#2` overall**, `0.5 pp` behind `Nemotron-Reas-1.5B` at **`248×` fewer params** and **`~60×` fewer tokens**).*

### Table 1B — `MathIQ-225` Cognitive & Structural Axes (`n=225`, 11 models)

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

*`MathMind-7M-v1.5` axis breakdown: `carry_domino 96.67%`, `deep_nesting 93.33%`, `zero_quotient_div 96.67%`, `precedence_chains 100.0%`, `cancellation_invariants 93.33%`, `equiv_consistency 97.33%`.*

### Table 1C — Extended `MathMind-7M-v1.5` Internal Stress & Faithfulness Suites

| Suite | `n` | Score | Sub-split Highlights |
| :--- | ---: | ---: | :--- |
| `iq_7split` | 250 | **`86.8%`** | `stress_all_neg 100%`, `hard_div_only 96%`, `ops_10_14 84%`, `extreme_mix 80%`, `digits_6_8 74%` |
| `w2_300` | 500 | **`95.0%`** | `power/sqrt/rewrite_blowup/div0/abs/quadratic 100%`, `system2x2 98%`, `linear_eq 94%`, `modulo 82%`, `gcd 76%` |
| `stage_b100` | 40 | **`92.5%`** | `round_hundreds_percent 100%` (20/20), `rational_fractions 85%` (17/20) |
| `edge350` | 250 | **`87.6%`** | `asymmetric_alignment 100%`, `zero_quotient_div 100%`, `sign_binding 98%`, `high_live_range 98%`, `leading_zero_ghosting 42%` |
| `Counterfactual` | 50 | **`100.0%`** | `50/50` followed, `0` memorized |

---

## 2. Table 2 — 17-Model Symbolic Suite (`n=300`, `6 × 50` categories)

Competitors run on Kaggle `T4×2` (`runs/kaggle_bench_out/bench_all_competitors.json`). Local engines: `runs/table2_mathmind_local.json`.
*Note: `MathMind-7M-v1.5` only supports `ssa_multistep` and `fractions_exact` in IR v0.1 (`100/300` supported); `MathMind-8M-v1` only supports `ssa_multistep` (`50/300` supported). Unsupported categories are scored `0/50` in raw overall.*

| Model | Params | Avg Tok | `comb` | **`frac`** | `lin` | `nt` | `prl` | `ssa` | **Raw Overall** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `IR v0.1 Oracle` | — | — | 50/50 | 50/50 | 50/50 | 50/50 | 50/50 | 50/50 | **300/300 (100.0%)** |
| Qwen2.5-Math-1.5B | 1,543.7M | 435.4 | 48/50 | 0/50 | 50/50 | 49/50 | 50/50 | 50/50 | **247/300 (82.3%)** |
| AceMath-1.5B | 1,543.7M | 372.9 | 47/50 | 0/50 | 48/50 | 50/50 | 50/50 | 50/50 | **245/300 (81.7%)** |
| DeepScaleR-1.5B | 1,777.1M | 1,349.5 | 48/50 | 4/50 | 50/50 | 46/50 | 47/50 | 49/50 | 244/300 (81.3%) |
| DeepSeek-R1-1.5B | 1,777.1M | 462.1 | 47/50 | 1/50 | 49/50 | 46/50 | 48/50 | 49/50 | 240/300 (80.0%) |
| SmolLM3-3B | 3,075.1M | 1,306.3 | 48/50 | 1/50 | 49/50 | 42/50 | 50/50 | 49/50 | 239/300 (79.7%) |
| Qwen3-0.6B | 596.1M | 1,431.6 | 49/50 | 3/50 | 49/50 | 39/50 | 47/50 | 46/50 | 233/300 (77.7%) |
| VibeThinker-1.5B | 1,543.7M | 1,509.5 | 42/50 | 4/50 | 50/50 | 41/50 | 43/50 | 35/50 | 215/300 (71.7%) |
| Nemotron-Reas-1.5B | 1,777.1M | 1,524.3 | 45/50 | 12/50 | 48/50 | 39/50 | 45/50 | 25/50 | 214/300 (71.3%) |
| Qwen3-1.7B | 1,720.6M | 1,512.7 | 40/50 | 3/50 | 50/50 | 34/50 | 43/50 | 28/50 | 198/300 (66.0%) |
| Qwen2.5-1.5B | 1,543.7M | 156.8 | 29/50 | 0/50 | 50/50 | 32/50 | 50/50 | 27/50 | 188/300 (62.7%) |
| Qwen2.5-0.5B | 494.0M | 306.0 | 23/50 | 0/50 | 48/50 | 22/50 | 40/50 | 38/50 | 171/300 (57.0%) |
| **MathMind-7M-v1.5 (INT8)** | **7.17M** | **76.8** | *0/50* | **33/50** | *0/50* | *0/50* | *0/50* | **50/50** | **83/300** *(83/100 supp.)* |
| **MathMind-8M-v1 (`soup_v5`)** | **8.06M** | **83.2** | *0/50* | *0/50* | *0/50* | *0/50* | *0/50* | **50/50** | **50/300** *(50/50 supp.)* |
| SmolLM2-360M | 361.8M | 163.0 | 4/50 | 1/50 | 0/50 | 1/50 | 7/50 | 0/50 | 13/300 (4.3%) |
| SmolLM2-135M | 134.5M | 364.2 | 3/50 | 1/50 | 0/50 | 2/50 | 5/50 | 0/50 | 11/300 (3.7%) |
| Supra-50M | 51.8M | 128.0 | 0/50 | 0/50 | 0/50 | 2/50 | 0/50 | 0/50 | 2/300 (0.7%) |
| Ant-10M | 9.9M | 128.0 | 0/50 | 0/50 | 0/50 | 0/50 | 0/50 | 0/50 | 0/300 (0.0%) |
| Ant-5M | 4.7M | 128.0 | 0/50 | 0/50 | 0/50 | 0/50 | 0/50 | 0/50 | 0/300 (0.0%) |
| Arithmetic-SLM-32M | — | — | — | — | — | — | — | — | *ERR (`tie_weights` API)* |

---

## 3. Table 3A — Word Problems (`GSM8K`, `SVAMP`, `MGSM-RU`)

Competitors run on Google Colab `T4` (`runs/table3a_competitors_colab.json`, 10/10 complete; `max_new_tokens=1024` reasoning / `512–768` instruct).
Our E2E (`Translator v3 + MathMind-7M-v1.5`, `sc=4`): `runs/e2e_v15_final_v3sc4_{dev,svamp,mgsm_ru,sealed}.json`.

| Model | `GSM8K` (300) | `SVAMP` (300) | **`MGSM-RU` (250)** | Avg Tok *(reas.)* |
| :--- | ---: | ---: | ---: | ---: |
| **Translator v3 + MathMind-7M-v1.5 (Hybrid E2E)** | **72.67%** *(EN 81.3 / RU 64.0)* | **85.33%** *(100% core)* | **`67.2%`** *(70.8% Tr.)* | **~77 core** |
| AceMath-1.5B | **88.0%** (264/300) | **92.3%** (277/300) | 60.4% (151/250) | — |
| Qwen2.5-Math-1.5B | 86.0% (258/300) | 91.7% (275/300) | 22.8% (57/250) | — |
| DeepSeek-R1-1.5B | 74.7% (224/300) | 82.3% (247/300) | 49.2% (123/250) | 461–997 |
| Qwen2.5-1.5B | 73.0% (219/300) | 83.0% (249/300) | 50.4% (126/250) | — |
| DeepScaleR-1.5B | 55.0% (165/300) | 75.3% (226/300) | 46.8% (117/250) | 1,024.0 *(cap)* |
| Qwen3-0.6B | 52.7% (158/300) | 71.3% (214/300) | 51.2% (128/250) | — |
| Qwen2.5-0.5B | 44.0% (132/300) | 56.3% (169/300) | 20.0% (50/250) | — |
| Qwen3-1.7B | 36.7% (110/300) | 59.0% (177/300) | 45.2% (113/250) | 1,024.0 *(cap)* |
| Nemotron-Reas-1.5B | 24.0% (72/300) | 45.3% (136/300) | 28.0% (70/250) | 1,024.0 *(cap)* |
| SmolLM2-360M | 11.7% (35/300) | 19.3% (58/300) | 1.2% (3/250) | — |

*Sealed holdout (`runs/e2e_v15_final_v3sc4_sealed.json`, `n=200`): `62.0%` Hybrid E2E (`EN 65.0% / RU 59.0%`, `65.5%` Translator, `94.3%` core accuracy on `123` eligible IR).*

---

## 4. Table 3B — OOD Competition Math (Equal Fixed Token Budget)

Data: `runs/kaggle_bench_out/bench_all_competitors.json` (Kaggle `T4×2`, `max_new_tokens=1536` reasoning / `1024` instruct) & `runs/bench_competitor_suite_v3_fixed.json` (our `Translator v3` fixed `SYSTEM_PROMPT`).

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

### Reference Table: Official Author-Reported Scores (Unrestricted / Long-Context)

Not directly comparable to the fixed-budget tables above (`1,024t`/`1,536t` on free-tier Kaggle/Colab T4 GPUs). Compiled from official model cards (`bench_models/*/README.md`) and primary technical reports (`—` = not reported in primary source):

| Model | `GSM8K` | `AIME 2024` | `AIME 2025` | `AMC 2023` | `MATH / MATH-500` | `Minerva` | Eval Protocol / Source |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **VibeThinker-1.5B** | — | **80.3%** | **74.4%** | — | — | — | `max_len=40,960`, `HMMT25: 50.4%` (model card) |
| **Nemotron-Reas-1.5B** | — | 48.13% | 33.33% | **79.29%** | **91.89%** | **47.98%** | `pass@1` avg, long ctx, `Olympiad: 60.22%` (model card) |
| **DeepScaleR-1.5B** | — | 43.1% | 31.46%† | 73.6% | 87.8% | 30.2% | `avg@16`, `8k→24k` ctx, `Olympiad: 50.0%` (model card) |
| **DeepSeek-R1-1.5B** | — | 28.9% | 22.71%† | 62.9% | 83.9% | 26.5%† | `pass@1`, `max_len=32,768` (model card; †card table of DeepScaleR/Nemotron) |
| **SmolLM3-3B** *(think)* | 67.63% *(base)* | — | 36.7% | — | 46.10% *(base 4-shot)* | — | Extended thinking, `GSM-Plus: 83.4%` (model card) |
| **SmolLM3-3B** *(no-think)* | — | — | 9.3% | — | — | — | No extended thinking, `GSM-Plus: 72.8%` (model card) |
| **Qwen3-1.7B** *(think)* | 65.88% *(base)* | — | 30.7% | — | 41.64% *(base 4-shot)* | — | Extended thinking, `GSM-Plus: 79.4%` (`SmolLM3-3B` card) |
| **Qwen3-1.7B** *(no-think)* | — | — | 8.0% | — | — | — | No extended thinking, `GSM-Plus: 68.3%` (`SmolLM3-3B` card) |
| **Qwen3-0.6B** | — | — | — | — | — | — | Not tabulated in local card (`bench_models/qwen3-0.6b/README.md`) |
| **AceMath-1.5B-Instruct** | **86.95%** | — | — | — | 76.84% | 41.54% | Greedy `pass@1`, `Olympiad: 33.78%` (AceMath paper, arXiv) |
| **Qwen2.5-Math-1.5B-Instruct** | 84.80% | — | — | — | 75.80% *(~80% TIR)* | 29.40% | Greedy CoT `pass@1` (AceMath paper / Qwen2.5-Math report) |
| **Qwen2.5-1.5B-Instruct** | 73.2% | — | — | — | 55.2% | — | Qwen2.5 Technical Report |
| **Qwen2.5-0.5B-Instruct** | 49.6% | — | — | — | 34.4% | — | Qwen2.5 Technical Report |
| **SmolLM2-360M-Instruct** | 7.43% | — | — | — | — | — | `5-shot` (model card; base: `3.2%`) |
| **SmolLM2-135M-Instruct** | 1.4% | — | — | — | — | — | `5-shot` (model card; base: `1.4%`) |

*† Cross-reported from `DeepScaleR-1.5B-Preview` / `Nemotron-Research-Reasoning-Qwen-1.5B` official model-card tables.*
*Micro arithmetic baselines (`Ant-5M`, `Ant-10M`, `Arithmetic-SLM-32M`, `Supra-50M`) do not report standard `GSM8K`/`MATH`/`AIME` scores in their model cards.*
*Note on our `Translator v3 + MathMind-7M-v1.5`: not a long-context `<think>` model; single-pass `IR v0.1` compilation (`GSM8K-300: 72.67%`, `SVAMP-300: 85.33%`, `MGSM-RU-250: 67.2%` Hybrid / `70.8%` Tr.) gives the same score regardless of token budget.*

---

## 5. Speed, Size & Vocab Trim

### CPU INT8 ONNX A/B (`runs/bench_speed_v1_vs_v15_cpu_t2.json`, matched `threads=2`)

| Model | Threads | Throughput | Avg Latency | Avg Tokens |
| :--- | ---: | ---: | ---: | ---: |
| `MathMind-8M-v1 INT8` (`8.04 MB`) | 2 | **`149.0 tok/s`** | **`558.6 ms`** | 83.2 |
| `MathMind-8M-v1 INT8` (`8.04 MB`) | 4 | `105.2 tok/s` | `790.7 ms` | 83.2 |
| `MathMind-7M-v1.5 INT8` (`7.40 MB`) | 2 | `111.2 tok/s` | `690.4 ms` | 76.8 |

### Translator v3 Deployment

- **GGUF `Q4_K_M` CUDA** (`runs/translator_v3_gguf/translator_v3_q4_k_m.gguf`, `1.05 GB`, `llama-cli -ngl 99 --grammar-file ir_v01.gbnf`): **`2,060.5 tok/s` prompt / `146.7 tok/s` gen** (`12.9×` vs CPU `11.4 tok/s`).
- **Vocab Trim** (`src/trim_vocab_v3.py`, `runs/translator_v3_trimmed/`): `151,936 → 18,048` tokens (**`-88.12%`**), `3,281.8 MB → 2,758.8 MB` (**`-523.0 MB` BF16 saved**). RU: `top1_match=true, max_logit_diff=0.0`. EN: 1 unseen BPE token (`" clips"`) caught — requires `tokenizer.json` remap/fallback before shipping trimmed weights.

---

## 6. Legacy `MathMind-8M-v1` (Pure Integer Arithmetic)

For exact `+ - * /` and parentheses without `Translator v3`, `MathMind-8M-v1` (`8.06M`, `soup_v5.pt`, `8.04 MB` INT8 ONNX) remains available on [Hugging Face Hub](https://huggingface.co/prostoandriuha/MathMind-8M-v1):
- Fair 12-model `standard` suite (`runs/bench_fair_standard.json`): **`91.5%`** greedy (`294` avg tok, `0.0%` trunc), beating `DeepScaleR-1.5B` (`86.0%`), `Qwen2.5-Math-1.5B` (`81.5%`), `SmolLM3-3B` (`81.0%`), `Qwen3-0.6B` (`81.0%`), `AceMath-1.5B` (`77.5%`), `DeepSeek-R1-1.5B` (`62.5%`), `Qwen2.5-1.5B` (`51.5%`).
- `MathIQ-Bench` (`225` tasks): `65.4%` (`inv3 76.0%`, `prec 96.7%`, `zdiv 10.0%` — fixed in `v1.5` to `96.44%` / `inv3 96%`).
- GPU RTX 4060 (`CUDA Graph + PLD`): `709.4–1,138.2 tok/s` single-stream, `7,272.1 tok/s` batched (`B=32`).

---

## Quick Start

```bash
# Run unit tests
.venv/bin/pytest -q

# End-to-end word problem solver (Translator v3 + MathMind-7M-v1.5 INT8 ONNX)
.venv/bin/python -m src.e2e_v15 --help

# Interactive integer arithmetic CLI (MathMind-8M-v1)
.venv/bin/python -m src.chat --ckpt runs/soup_v5.pt --expr "482917 * 6384"

# Export FP32 + INT8 ONNX
.venv/bin/python -m src.export_onnx --ckpt runs/soup_v5.pt --out-dir runs/onnx --verify --threads 4
```

## License

- Repository code & `MathMind-7M-v1.5` / `MathMind-8M-v1` weights: **MIT** (`LICENSE`).
- `Translator v3` is fine-tuned from `Qwen/Qwen3-1.7B` (**Apache 2.0**).
