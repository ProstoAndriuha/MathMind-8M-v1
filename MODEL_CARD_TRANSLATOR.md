---
license: apache-2.0
base_model: Qwen/Qwen3-1.7B
language:
  - en
  - ru
tags:
  - math
  - word-problems
  - neuro-symbolic
  - translator
  - semantic-parsing
  - ir
  - gbnf
  - gguf
  - russian
  - gsm8k
  - mgsm
  - qwen3
library_name: transformers
pipeline_tag: text-generation
---

# MathMind-Translator-v3

[![GitHub](https://img.shields.io/badge/GitHub-ProstoAndriuha%2FMathMind--8M--v1-blue)](https://github.com/ProstoAndriuha/MathMind-8M-v1)
[![Symbolic Core](https://img.shields.io/badge/%F0%9F%A4%97%20Symbolic%20Core-MathMind--7M--v1.5-green)](https://huggingface.co/prostoandriuha/MathMind-7M-v1.5)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-orange.svg)](https://www.apache.org/licenses/LICENSE-2.0)

**`MathMind-Translator-v3`** is a fine-tuned **`Qwen/Qwen3-1.7B`** bilingual (`EN` / `RU`) semantic compiler that translates natural-language math word problems into verifiable **`IR v0.1` programs** (grammar-constrained via `ir_v01.gbnf`), designed to be executed by **[`prostoandriuha/MathMind-7M-v1.5`](https://huggingface.co/prostoandriuha/MathMind-7M-v1.5)** (`7.40 MB` INT8 ONNX) or a deterministic IR interpreter.

- **`#1` on `MGSM-RU` (Russian word problems, `n=250`):** **`67.2%`** Hybrid E2E (**`70.8%`** Translator oracle) vs `AceMath-1.5B` (`60.4%`), `Qwen3-0.6B` (`51.2%`), `Qwen2.5-1.5B` (`50.4%`), `DeepSeek-R1-1.5B` (`49.2%`), `DeepScaleR-1.5B` (`46.8%`), `Qwen3-1.7B` (`45.2%`), `Qwen2.5-Math-1.5B` (`22.8%`).
- **`SVAMP` (`n=300`):** **`85.33%`** E2E (**`100.0%`** core accuracy on `232/232` eligible IR).
- **`GSM8K dev` (`n=300`):** **`72.67%`** E2E (`EN 81.3% / RU 64.0%`, `95.8%` core accuracy on eligible IR) — parity with `Qwen2.5-1.5B` (`73.0%`).
- **Fast GGUF inference:** `translator_v3_q4_k_m.gguf` (**`1.05 GB`**) hits **`2,060.5 tok/s` prompt / `146.7 tok/s` gen** on CUDA with `llama-cli -ngl 99 --grammar-file ir_v01.gbnf` (`12.9×` vs CPU `11.4 tok/s`).

---

## Model Details & Files

| Property | Value |
| :--- | :--- |
| Base model | `Qwen/Qwen3-1.7B` (Apache 2.0) |
| Task | Bilingual (`EN` / `RU`) word problem → `IR v0.1` compiler |
| Grammar | `ir_v01.gbnf` (GBNF grammar-constrained decoding for `llama.cpp`) |
| Quantizations | `translator_v3_q4_k_m.gguf` (**`1.05 GB`**), `translator_v3_q8_0.gguf` (**`1.8 GB`**) |
| Full weights | `model.safetensors` (`3.3 GB` BF16) + tokenizer & configs |
| License | **Apache 2.0** (inherited from `Qwen/Qwen3-1.7B`) |

> **Honest Compute & Budget Disclosure:** All competitor Table 3A / 3B runs below were executed on **free-tier cloud GPUs (`Google Colab T4` and `Kaggle T4×2`)** without budget for `8k–32k`-token multi-sample evaluations. Reasoning models (`<think>...</think>`) were capped at **`max_new_tokens=1024` (Colab)** / **`1536` (Kaggle)**, causing truncation mid-thought. A separate **Official Author-Reported Scores** reference table is included below for full transparency.

---

## Benchmarks

### 1. Table 3A — Word Problems (`GSM8K`, `SVAMP`, `MGSM-RU`, Colab `T4`)

`runs/table3a_competitors_colab.json` (10/10 competitors; `max_new_tokens=1024` reasoning / `512–768` instruct).

| Model | `GSM8K` (300) | `SVAMP` (300) | **`MGSM-RU` (250)** |
| :--- | ---: | ---: | ---: |
| **`Translator v3 + MathMind-7M-v1.5` (Hybrid E2E)** | **72.67%** *(EN 81.3 / RU 64.0)* | **85.33%** *(100% core)* | **`67.2%`** *(70.8% Tr.)* |
| AceMath-1.5B | **88.0%** (264/300) | **92.3%** (277/300) | 60.4% (151/250) |
| Qwen2.5-Math-1.5B | 86.0% (258/300) | 91.7% (275/300) | 22.8% (57/250) |
| DeepSeek-R1-1.5B | 74.7% (224/300) | 82.3% (247/300) | 49.2% (123/250) |
| Qwen2.5-1.5B | 73.0% (219/300) | 83.0% (249/300) | 50.4% (126/250) |
| DeepScaleR-1.5B *(1024t cap)* | 55.0% (165/300) | 75.3% (226/300) | 46.8% (117/250) |
| Qwen3-0.6B | 52.7% (158/300) | 71.3% (214/300) | 51.2% (128/250) |
| Qwen2.5-0.5B | 44.0% (132/300) | 56.3% (169/300) | 20.0% (50/250) |
| Qwen3-1.7B *(1024t cap)* | 36.7% (110/300) | 59.0% (177/300) | 45.2% (113/250) |
| Nemotron-Reas-1.5B *(1024t cap)* | 24.0% (72/300) | 45.3% (136/300) | 28.0% (70/250) |
| SmolLM2-360M | 11.7% (35/300) | 19.3% (58/300) | 1.2% (3/250) |

*Sealed holdout (`n=200`): `62.0%` Hybrid E2E (`EN 65.0% / RU 59.0%`, `94.3%` core accuracy on eligible IR).*

### 2. Table 3B — OOD Competition Math (Equal Fixed Token Budget, Kaggle `T4×2`)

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

### 3. Reference Table — Official Author-Reported Competitor Scores (Unrestricted / Long-Context)

Not directly comparable to fixed `1,024t`/`1,536t` runs. Compiled from primary model cards (`bench_models/*/README.md`) and technical reports (`—` = not reported in primary source):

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

*Note: `Translator v3 + MathMind-7M-v1.5` is single-pass `IR v0.1` compilation (not a long-context `<think>` model), so its score does not depend on extended thinking budgets.*

---

## Limitations

- **Main bottleneck is `IR v0.1` scope, not the symbolic core:** While `MathMind-7M-v1.5` achieves `94.3–100%` accuracy on eligible `IR v0.1` programs, `IR v0.1` cannot express geometry, combinatorics, polynomials, modular arithmetic, or olympiad proofs. This is why `Table 3B` (`AIME`, `AMC`, `MATH-500 L4–L5`, `MinervaMath`) is much weaker than grade-school word problems (`SVAMP`, `GSM8K`, `MGSM-RU`).
- **EN vs RU gap on harder problems:** `GSM8K EN 81.3%` vs `RU 64.0%`, `MATH-500 EN 27.0%` vs `RU 18.0%`.
- **Vocab Trim (experimental, NOT shipped here):** A separate trimmed build (`151,936 → 18,048` tokens, `-523.0 MB` BF16) passed exact RU parity (`max_logit_diff=0.0`) but caught 1 unseen EN BPE token (`" clips"`); full untrimmed weights are uploaded here for safety.

---

## Quick Start (`llama.cpp` + GBNF)

```bash
llama-cli \
  -m translator_v3_q4_k_m.gguf \
  -ngl 99 \
  --grammar-file ir_v01.gbnf \
  -p "Маша купила 3 яблока по 15 рублей и заплатила 100 рублей. Сколько сдачи она получила?"
```

Full end-to-end Python pipeline: [GitHub — `ProstoAndriuha/MathMind-8M-v1`](https://github.com/ProstoAndriuha/MathMind-8M-v1).

## License

Apache 2.0 (fine-tuned from `Qwen/Qwen3-1.7B`).
