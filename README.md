# MathMind-8M-v1

[![Hugging Face Model](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-MathMind--8M--v1-yellow)](https://huggingface.co/prostoandriuha/MathMind-8M-v1)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

An **8.06M-parameter** from-scratch looped reasoning Transformer (**`8.04 MB` INT8 ONNX**) trained on a single **RTX 4060 Laptop GPU (8 GB VRAM)** for exact multi-step integer arithmetic. Weights (`soup_v5.pt`, `soup_v5_fp32.onnx`, **`soup_v5_int8.onnx`**) are hosted on [Hugging Face Hub](https://huggingface.co/prostoandriuha/MathMind-8M-v1).

On a completely fair, un-choked **12-model `standard` benchmark** (thinking models given `2048 → 6144` tokens at recommended `temp=0.6`, instruct models `1024 → 2048` tokens), **MathMind-8M-v1** achieves **`91.5%` greedy accuracy** using only **`294` tokens/problem** — beating **`DeepScaleR-1.5B` (`86.0%`)**, **`Qwen2.5-Math-1.5B` (`81.5%`)**, **`SmolLM3-3B` (`81.0%`)**, **`Qwen3-0.6B` (`81.0%`)**, **`AceMath-1.5B` (`77.5%`)**, **`DeepSeek-R1-1.5B` (`62.5%`)**, and **`Qwen2.5-1.5B` (`51.5%`)** at **`74×–382×` fewer parameters**.

> **Honest Scope:** `MathMind-8M-v1` is a **narrow symbolic specialist** (`vocab=23`, exact `+ - * /` and parentheses). General `1.5B–3B` LLMs cover language, algebra, proofs, and code, and top-end reasoning models (`Nemotron-Reas-1.5B` `99.5%`, `Qwen3-1.7B` `95.5%`, `VibeThinker-1.5B` `94.5%`) beat it on raw accuracy when allowed `3,237–5,051` tokens per problem (`11×–17×` longer).

---

## Highlights

- **Single release model:** `runs/soup_v5.pt` (`8,057,088` params, `10` physical layers × `2` recurrent loops = `20` effective layers, `vocab=23`), exported to **`runs/onnx/soup_v5_int8.onnx` (`8.04 MB`)**.
- **Fair 12-model `standard` suite:** **`91.5%`** mean (`id 97.5%`, `ood_digits 87.5%`, `ood_ops 97.5%`, `ood_both 85.0%`, `ood_long 90.0%`, `0.0%` truncated, **`294` avg tokens**).
- **Strong OOD extrapolation past training (`≤5` digits, `≤8` ops):** solves **`60–62%`** on `6–8` digits, **`54%`** on `10–14` ops, **`84–86%`** on all-negative stress, **`16–18%`** on **never-seen `15–20` ops**, and **`6–8%`** on **never-seen `9–10` digits**.
- **Fast everywhere:**
  - **GPU (RTX 4060, `bf16`):** Static KV-cache + CUDA Graph + lossless PLD → **`709–1,138 tok/s`** single-stream (`4.0×–6.7×` speedup) and **`7,272 tok/s`** batched (`B=32`).
  - **CPU (4 threads, zero GPU):** Standalone **`8.04 MB` INT8 ONNX** → **`342.7 tok/s`** avg (up to **`928 tok/s`**).

---

## 1. Main Leaderboard — Fair 12-Model `standard` Benchmark

`n=40/split` (`200` expressions, `seed=1234`). All models evaluated without artificial `256`/`512`-token choking: thinking models run at recommended `temp=0.6, top_p=0.95, top_k=20` with `2048 → 6144` token budget; instruct models run greedy with `1024 → 2048`; `Arithmetic-SLM-32M` uses its official `/no think` format with non-persistent buffer fix for `transformers 5.x`.

| Model | Params | Avg Tok | Trunc | `id` | `ood_digits` | `ood_ops` | `ood_both` | `ood_long` | **Mean** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Nemotron-Reas-1.5B | 1,777M | 4,637 | 0.5% | 100.0% | 100.0% | 100.0% | 100.0% | 97.5% | **99.5%** |
| Qwen3-1.7B | 1,721M | 3,237 | 4.5% | 100.0% | 90.0% | 100.0% | 97.5% | 90.0% | **95.5%** |
| VibeThinker-1.5B | 1,544M | 5,051 | 7.5% | 100.0% | 92.5% | 100.0% | 85.0% | 95.0% | **94.5%** |
| **MathMind-8M-v1** (`soup_v5`, greedy) | **8.06M** | **294** | **0.0%** | **97.5%** | **87.5%** | **97.5%** | **85.0%** | **90.0%** | **91.5%** |
| DeepScaleR-1.5B | 1,777M | 1,858 | 1.5% | 92.5% | 85.0% | 87.5% | 80.0% | 85.0% | 86.0% |
| Qwen2.5-Math-1.5B | 1,544M | 365 | 1.0% | 95.0% | 92.5% | 77.5% | 87.5% | 55.0% | 81.5% |
| SmolLM3-3B | 3,080M | 2,353 | 11.0% | 95.0% | 70.0% | 95.0% | 75.0% | 70.0% | 81.0% |
| Qwen3-0.6B | 596M | 2,640 | 10.0% | 95.0% | 90.0% | 85.0% | 70.0% | 65.0% | 81.0% |
| AceMath-1.5B | 1,544M | 361 | 0.0% | 97.5% | 75.0% | 77.5% | 80.0% | 57.5% | 77.5% |
| DeepSeek-R1-1.5B | 1,777M | 854 | 2.0% | 85.0% | 70.0% | 72.5% | 52.5% | 32.5% | 62.5% |
| Qwen2.5-1.5B | 1,544M | 350 | 0.0% | 80.0% | 70.0% | 45.0% | 45.0% | 17.5% | 51.5% |
| Arithmetic-SLM-32M | 19.4M | 12 | 0.0% | 2.5% | 0.0% | 0.0% | 2.5% | 0.0% | 1.0% |

*Data: [runs/bench_fair_standard.json](runs/bench_fair_standard.json).*

### Sub-100M Baselines (Earlier Reference Runs)

| Model | Params | Disk Size | `standard` Mean |
| :--- | ---: | ---: | ---: |
| **MathMind-8M-v1** (`soup_v5`, INT8 ONNX) | **8.06M** | **8.04 MB** | **91.5%** |
| Supra-50M | 51.8M | 198 MB | 1.5% |
| Arithmetic-SLM-32M *(fixed `/no think`)* | 19.4M | 60.4 MB | 1.0% |
| Ant-10M | 9.9M | 154 MB | 0.0% |
| Ant-5M | 4.7M | 18.0 MB | 0.0% |

---

## 2. `MathIQ-Bench` — Cognitive & Algorithmic Intelligence (`225` Tasks, `seed=2027`)

Six structural axes beyond random length scaling: `carry_domino` (4–7 digit cascading carries), `deep_nesting` (depth 4–6 parentheses), `zero_quotient_div` (≥2 internal zeros in quotient), `precedence_chains` (flat PEMDAS & left-assoc `-`/`/`), `cancellation_invariants` (`(A*B)-(A*B)+C`, `(A*B)*0+C`), and `equiv_consistency` (25 isomorphic triplets → accuracy + strict **`3/3` structural invariance `inv3`**).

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

*Data: [runs/bench_fair_math_iq.json](runs/bench_fair_math_iq.json) & [runs/math_iq_soup_v5.json](runs/math_iq_soup_v5.json). Note: `MathMind-8M-v1` beats `DeepSeek-R1-1.5B` and `DeepScaleR-1.5B` on `inv3` (`76.0%` vs `44.0%`/`68.0%`), `prec` (`96.7%`), and `nest` (`70.0%`), while **`zero_quotient_div` (`10.0%`)** exposes the exact missing rule (`r < d -> 0`) targeted in `v1.5`.*

---

## 3. Evolution & Technology Ablation (How Each Stage Improved `8M`)

Only **`soup_v5.pt`** is released as `MathMind-8M-v1`. This table isolates which technique contributed the biggest gains:

| Stage / Generation | Key Technology Added | `standard` Mean | Unseen IQ (Base-5) | Key Win |
| :--- | :--- | ---: | ---: | :--- |
| `v1` (`6.45M`, 8L) | `reverse_digits` + `Abacus` + `Muon` + Dr. GRPO | 18.5% | — | Strong ID (`82.5%`), fails OOD |
| `v2-SFT` (`8.06M`, 10L) | Scale `10L`, `1–7 ops / 1–4 digits`, `Abacus(offset=16)` | 58.0% | — | `+39.5%` OOD jump |
| `v2-RL` (`8.06M`, 10L) | Dr. GRPO + DAPO Dynamic Sampling + AST reward | 67.5% | 24.4% | `+9.5%` over `v2-SFT` |
| `v3` (`sft_v3` / `rl_v3`) | `scratchpad_mul` + `errors_v2` replay (`0.35`) | 85.8% | 39.2% | `mul` errors `265 → 4` (`+14.8%` IQ) |
| `v4` / `v4.1` (`sft_v4_1`) | `scratchpad_div` + `rope_max_offset=32` + `ans_weight=2.5` | 87.6% | 48.8% | `+9.6%` IQ (`ops_10_14: 24%→56%`) |
| `v4-RL` (`rl_v4_drgrpo`) | Dr. GRPO (`dropout=0, offset=0` KL fix) + `--hard-buckets` | — | 50.0% | Stable KL (`0.000–0.002`) |
| `v5-SFT` (`sft_v5_last`) | `10L × 2 loops` + `NoPE` + `scratchpad_addsub` + `EMA=0.995` | 88.7% | 44.8% *(2048)* | `digits_6_8` `6%→14%` (base), `NoPE` → `2048` |
| `v5.1-SFT` (`sft_v5_1`) | `errors_v5` mining (`replay=0.45`, `max_seq_len=1280`) | 89.7% | 56.8% | `digits_6_8` **`60.0%`** |
| `v5-RL` (`rl_v5_drgrpo`) | Dr. GRPO + PRM `--step-credit` + `--hard-buckets` | 91.0% | 57.2% | `fmt=100%`, `step-search EM=36.0%` |
| **`MathMind-8M-v1` (`soup_v5`)** | **Model Soup (`0.4 × sft_v5_1 + 0.6 × rl_v5`)** | **91.5%** | **57.2%** *(all-7: **44.0%**)* | Best greedy & `BoK8+SC` balance |

---

## 4. Strict Unseen OOD Stress Suite (`seed=2026`, `n=50/split`, `2048` tok)

Base SFT trained strictly on **`≤5` digits** and **`≤8` ops**. `digits_9_10` and `ops_15_20` were **never seen in SFT, error mining, or RL**.

| Unseen Split | Greedy (Pure) | `BoK8+SC` (AST) | `pass@8` | `rl_v5` Step-Search (`EM`) |
| :--- | ---: | ---: | ---: | ---: |
| `digits_6_8` (6–8 digits) | `60.0%` / `50.0%` EM | **`62.0%`** / `52.0%` | `62.0%` | `52.0%` (`100%` valid steps) |
| `ops_10_14` (10–14 ops) | `54.0%` / `24.0%` EM | **`54.0%`** / `26.0%` | `60.0%` | `26.0%` (`100%` valid steps) |
| `stress_all_neg` (95% neg) | `84.0%` / `46.0%` EM | **`86.0%`** / `48.0%` | `88.0%` | `46.0%` (`100%` valid steps) |
| `hard_div_only` (3–5d div) | `68.0%` / `42.0%` EM | **`74.0%`** / `42.0%` | `80.0%` | `46.0%` (`100%` valid steps) |
| `extreme_mix` (6–8 ops × 4–5d) | `20.0%` / `6.0%` EM | **`28.0%`** / `12.0%` | `34.0%` | `10.0%` (`100%` valid steps) |
| **`digits_9_10`** *(never seen)* | `6.0%` / `2.0%` EM | `6.0%` / `2.0%` | `8.0%` | — |
| **`ops_15_20`** *(never seen)* | `16.0%` / `4.0%` EM | **`18.0%`** / `4.0%` | `18.0%` | — |
| **Base-5 Mean** | **`57.2%`** / `33.6%` EM | **`60.8%`** / **`36.0%`** | **`66.4%`** | `36.0%` EM |
| **All-7 Mean** | **`44.0%`** / `24.9%` EM | **`46.9%`** / **`26.6%`** | **`50.0%`** | — |

---

## 5. Inference Speed

| Backend / Mode | Workload | Throughput | Speedup | Parity |
| :--- | :--- | ---: | ---: | :--- |
| PyTorch GPU (legacy `torch.cat`) | `6×4` mul (`557` tok) | `176.9 tok/s` | `1.00×` | Reference |
| PyTorch GPU (Static KV + CUDA Graph) | `6×4` mul (`557` tok) | `295.2 tok/s` | `1.67×` | `100%` exact |
| PyTorch GPU (**CUDA Graph + PLD `n=3, k=10`**) | `6×4` mul (`557` tok) | **`709.4 tok/s`** | **`4.01×`** | **`100%` exact** |
| PyTorch GPU (**CUDA Graph + PLD `n=3, k=10`**) | `ops_15_20` (`1342` tok) | **`949.3 tok/s`** | **`~5.6×`** | **`100%` exact** |
| PyTorch GPU (**CUDA Graph + PLD `n=3, k=10`**) | `ops_10_14` (`1536` tok) | **`1,138.2 tok/s`** | **`~6.7×`** | Lossless greedy |
| PyTorch GPU Batched (`B=32`, CUDA Graph) | `16,384` tokens | **`7,272.1 tok/s`** | **`1.75×`** | `100%` exact |
| PyTorch CPU (4 threads, FP32) | 6-problem suite | `185.6 tok/s` | `1.00×` | `5/6` solved |
| ONNX Runtime CPU FP32 (`30.98 MB`) | 6-problem suite | `266.7 tok/s` | `1.44×` | `6/6` exact (`max diff 2.4e-5`) |
| **ONNX Runtime CPU INT8 (`8.04 MB`)** | 6-problem suite | **`342.7 tok/s`** *(up to `928/s`)* | **`1.85×`** | `5/6` solved (`5/6` token-exact) |

---

## Quick Start

```bash
# Run unit tests (22 tests)
.venv/bin/pytest -q

# Interactive CLI with AST step explanations (auto CUDA Graph + PLD on GPU)
.venv/bin/python -m src.chat --ckpt runs/soup_v5.pt --expr "482917 * 6384"

# Standalone FP32 + INT8 (~8 MB) ONNX export & CPU parity check
.venv/bin/python -m src.export_onnx --ckpt runs/soup_v5.pt --out-dir runs/onnx --verify --threads 4

# Fair multi-model benchmark (local HF or Modal L40S vLLM)
.venv/bin/python -m src.bench_compare --suite both --resume
.venv/bin/modal run src/modal_bench.py
```

---

## Roadmap (`MathMind v1.5` — Feature-Frozen in `PROGRESS.md`)

- **Stage A (Structure):** `SSA/DAG` (`t0..t31` single-token registers) + explicit `r < d -> 0` + Cross-Operand Position Coupling + `Paren-Depth` + `Deep Supervision` + `ACT`.
- **Stage B (IQ & Composition):** 3-phase `Logic-First` curriculum + `Skill Composition` + `Latent Alignment` + inverse problems + `Rewrite-before-Eval` + `Dr. GRPO` (`ProRL` reference reset / `DeepScaleR` iterative context scaling).
- **Stage C (Prod & Speed):** Calibrated `Self-PRM` (`ECE`) + `System 1 → 2` routing + step internalization + `QAT INT8` + `SymPy` domains (fractions, powers, roots, logs, equations, `gcd`/`lcm`/`mod`, symbolic derivatives).
