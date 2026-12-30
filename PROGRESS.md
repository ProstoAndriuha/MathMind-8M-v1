# MathMind — Progress & Handoff

## Environment
- Path: `/home/prostolinux/Проекты/ai`
- Venv: `.venv/bin/python` (`Python 3.12.16`, `torch 2.16.0+cu132`, `triton 3.9.0`, `transformers 5.27.1`, `pytest 9.2.0`)
- GPU: `NVIDIA GeForce RTX 4060 Laptop GPU` (8188 MiB, `bf16` supported)
- Tests: `.venv/bin/pytest -q` → **7 passed**

## Saved Checkpoints (`runs/`)
1. `runs/sft_v1.pt` / `runs/rl_v1_drgrpo.pt` — **6.45M params** (`8L, d=256, 4H, 1-3 ops, 1-3 digits`), `reverse_digits + Abacus + Muon`, SFT 5000 steps (6m) + RLVR `drgrpo` 200 steps (3m).
2. `runs/sft_v2.pt` — **8.06M params** (`10L, d=256, 4H, max_seq_len=512, 1-7 ops, 1-4 digits`), `reverse_digits + Abacus(offset=16) + Muon`, SFT 8000 steps (22m), `loss: 3.3275 -> 0.0313`, `score=0.5271`.
3. `runs/rl_v2_drgrpo.pt` — **BEST**. `sft_v2` + RLVR (`drgrpo` + DAPO Dynamic Sampling + strict AST process reward), 300 steps (17m46s), `lr=1e-4, kl_coef=0.002`, `score: 0.5271 -> 0.7294` (+38%).

## Key Benchmarks (all JSONs in `runs/`)

### 1. 5-Split Matrix (`runs/bench_compare_13.json`, `n=40/split`, `seed=1234`)
| Model | Params | Disk MB | VRAM MB | ms/prob | `id` | `ood_d` | `ood_o` | `ood_b` | `ood_l` | **Mean** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **MathMind-v2-RL** | **8.1M** | **30.8** | **408** | **14.6** | **85.0%** | **70.0%** | **60.0%** | **77.5%** | **45.0%** | **67.5%** |
| MathMind-v2-SFT | 8.1M | 30.8 | 410 | 14.5 | 85.0% | 42.5% | 62.5% | 47.5% | 52.5% | 58.0% |
| DeepSeek-R1-1.5B | 1777.1M | 3389.6 | 3668 | 719.3 | 75.0% | 62.5% | 47.5% | 25.0% | 7.5% | 43.5% |
| Qwen2.5-Math-1.5B | 1543.7M | 2944.4 | 3120 | 367.1 | 70.0% | 62.5% | 25.0% | 10.0% | 2.5% | 34.0% |
| MathMind-v1 | 6.5M | 24.6 | 143 | 6.8 | 82.5% | 5.0% | 2.5% | 0.0% | 2.5% | 18.5% |
| Qwen2.5-1.5B | 1543.7M | 2944.4 | 3139 | 357.8 | 30.0% | 20.0% | 20.0% | 12.5% | 5.0% | 17.5% |
| Nemotron-Reas-1.5B | 1777.1M | 6779.1 | 3671 | 822.2 | 42.5% | 2.5% | 17.5% | 2.5% | 2.5% | 13.5% |
| Qwen3-0.6B | 596.0M | 1433.7 | 1730 | 294.8 | 15.0% | 0.0% | 0.0% | 0.0% | 2.5% | 3.5% |
| SmolLM2-360M | 361.8M | 690.2 | 936 | 249.1 | 10.0% | 0.0% | 0.0% | 0.0% | 2.5% | 2.5% |
| Qwen2.5-0.5B | 494.0M | 942.3 | 1066 | 132.8 | 7.5% | 0.0% | 0.0% | 2.5% | 2.5% | 2.5% |
| Supra-50M | 51.8M | 197.6 | 148 | 15.5 | 5.0% | 0.0% | 0.0% | 0.0% | 2.5% | 1.5% |
| Ant-10M | 9.9M | 154.2 | 36 | 16.4 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| Ant-5M | 4.7M | 18.0 | 23 | 14.2 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| SmolLM2-135M | 134.5M | 256.6 | 395 | 99.5 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |

Notes:
- `Arithmetic-SLM-32M` (patched `tie_weights` in `bench_models/arithmetic-slm-32m/modeling_tiny_gpt.py`): author's own `inference.py` outputs `[PAD][UNK]` in both `bf16` and `fp32` under `transformers 5.27`.
- `facebook/MobileLLM-R1-140M-base`: gated (HTTP 403).
- `DeepSeek-R1-1.5B` / `Nemotron-Reas-1.5B` had 512-token generation cap.

### 2. Card-Style Suite (`runs/bench_card_suite.json`, 1-3 ops, 1-2 digits positive, `n=60/split`)
- `MathMind-v2-RL (8.1M)`: **96.7%** (`1-op 98.3%`, `2-op 98.3%`, `3-op 93.3%`, `2.1 ms/p`)
- `MathMind-v2-SFT (8.1M)`: **96.7%** (`2.0 ms/p`)
- `MathMind-v1 (6.5M)`: **93.3%** (`1.7 ms/p`)
- `Supra-50M`: `2.8%`, `Ant-10M`: `0.0%`

### 3. Extreme Stress Suite (`runs/bench_extreme.json`, `n=50/split`, `ans% / step_valid%`)
- `MathMind-v2-RL`: `bb_1op: 82.0%/82%`, `digits_6_8: 16.0%/33%`, `len_10_15: 16.0%/59%`, `stress_signs: 40.0%/60%`, mean **38.5%**
- `MathMind-v2-SFT`: `bb_1op: 74.0%/74%`, `digits_6_8: 16.0%/32%`, `len_10_15: 18.0%/52%`, `stress_signs: 40.0%/60%`, mean **37.0%**
- `MathMind-v1`: `bb_1op: 40.0%/40%`, `digits_6_8: 12.0%/20%`, `len_10_15: 0.0%/35%`, `stress_signs: 10.0%/45%`, mean **15.5%**

## Error Analysis (v2 step 6000)
- Structure/order almost solved (`step_skip: 1/100`, `format_ok: 100%`).
- Remaining errors: `*` carries (17), `+` with negative signs (15), `/` (9), `-` (5).

## Quick Commands
```bash
# Run interactive chat with best model
.venv/bin/python -m src.chat --ckpt runs/rl_v2_drgrpo.pt

# Run tests
.venv/bin/pytest -q

# Re-run full benchmark
.venv/bin/python -m src.bench_compare --n 40 --seed 1234
```

## Planned Next Steps (`v3`)
1. Add **schoolbook long multiplication / long division scratchpad** inside `<think>` (breaks the 4-6+ digit `*`/`/` mental-math ceiling).
2. Add more **all-negative sign stress** examples `(-a)-(-b)*(-c)` in `src/data.py`.
3. Add `--init-from` flag in `src/train_sft.py` for continual training without restarting from scratch.
4. Expand vocab + `SymPy` verifier for **fractions, powers, roots, logs, equations (`x`, `=`)**.
5. Optional: ONNX + `int8` export (~8 MB for phone), `MathMind-25M/100M` scale-up on Modal/Colab/Kaggle.

---

## Fair Reasoning Re-Benchmark (`runs/bench_reasoning_2048.json`, `n=40/split`, `seed=1234`, `max_new_tokens=2048`)
| Model | Limit | ms/prob | `trunc` | `id` | `ood_d` | `ood_o` | `ood_b` | `ood_l` | **Mean** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| DeepSeek-R1-1.5B | 2048 | 2654.7 | 20.5% | 80.0% | 72.5% | 82.5% | 45.0% | 32.5% | **62.5%** (+19.0 vs 512) |
| Nemotron-Reas-1.5B | 2048 | 3957.2 | 70.5% | 87.5% | 55.0% | 70.0% | 37.5% | 35.0% | **57.0%** (+43.5 vs 512) |

Truncated counts at 2048:
- `DeepSeek-R1-1.5B`: `41/200` (`id:0, ood_d:0, ood_o:7, ood_b:13, ood_l:21`)
- `Nemotron-Reas-1.5B`: `141/200` (`id:14, ood_d:27, ood_o:29, ood_b:35, ood_l:36`)

## v3 / v4 Ablation Checkpoints (`runs/`)
- `runs/errors_v2.json` — mined `554/1400` failures (`39.6%`) from `rl_v2_drgrpo.pt` (`mul:265, div:108, sub:86, neg_add:55, add:38, step_skip:2`).
- `runs/sft_v3.pt` — continual SFT from `rl_v2_drgrpo.pt` (`--scratchpad-mul --replay-file runs/errors_v2.json --replay-ratio 0.35 --mix-stress-signs 0.2`, 3500 steps, 11m13s, `loss=0.0028`, `score=0.8181`, **mean `ans=85.6%`**: `id 98%`, `ood_d 91%`, `ood_o 93%`, `ood_b 84%`, `ood_l 62%`).
- `runs/errors_v3.json` — mined `277/1400` failures (`19.8%`) from `sft_v3.pt` (**2x fewer**; **`mul: 265 → 4`**, `hard_digits: 25.5% → 82.5%`, `stress_signs: 66% → 86%`).
- `runs/rl_v3_drgrpo_last.pt` — Dr.GRPO step 150 (`score=0.8080`, **mean `ans=85.8%`**: `id 98%`, `ood_d 92%`, `ood_o 92%`, `ood_b 85%`, `ood_l 62%`).
- `runs/sft_v4.pt` — continual SFT from `rl_v3_drgrpo_last.pt` (`--scratchpad-mul --scratchpad-div --max-seq-len 768 --rope-max-offset 32 --dropout 0.05 --kl-coef 0.05`, 3500 steps, 30m33s, `loss=0.0271`, `score=0.7094`, **mean `ans=85.8%`**, `ood_long: 62% → 75%` / peak 77%).
- `runs/sft_v4_1.pt` (**BEST v1.x**) — continual SFT from `sft_v4.pt` (`--kl-coef 0.0 --ans-weight 2.5`, 2500 steps, 16m36s, `loss=0.0095`, `score=0.7263`, **mean `ans=87.6%`**: `id 98%`, `ood_d 91%`, `ood_o 93%`, `ood_b 80%`, `ood_l 76%`).
- `runs/soup_v4.pt` — Model Soup (`0.35 * sft_v4 + 0.65 * sft_v4_1`).

## Unseen IQ Stress Suite (`src/bench_iq.py`, `seed=2026`, `n=50/split`)
| Model | Mode | `digits_6_8` | `ops_10_14` | `stress_all_neg` | `hard_div_only` | `extreme_mix` | **Mean `ans`** | `Mean EM` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `rl_v2_drgrpo.pt` | greedy | 6.0% | 6.0% | 30.0% | 72.0% | 8.0% | 24.4% | 22.0% |
| `rl_v3_drgrpo_last.pt` | greedy | **16.0%** | 24.0% | 70.0% | 70.0% | 16.0% | 39.2% | **32.0%** |
| `sft_v4.pt` | greedy | 6.0% | 32.0% | 70.0% | 76.0% | 18.0% | 40.4% | 21.6% |
| `sft_v4_1.pt` | greedy | 6.0% | **46.0%** | **82.0%** | 76.0% | 24.0% | **46.8%** | 24.8% |
| `soup_v4.pt` | greedy | 6.0% | **46.0%** | 78.0% | 74.0% | **30.0%** | **46.8%** | 24.8% |
| `sft_v4.pt` | Best-of-8 | 6.0% | **48.0%** | **86.0%** | 76.0% | **28.0%** | **48.8%** | 26.0% |
| `sft_v4_1.pt` | Best-of-8 | 10.0% | 46.0% | 84.0% | **78.0%** | 26.0% | **48.8%** | 26.4% |

All JSON reports: `runs/iq_v2_rl.json`, `runs/iq_v3_rl.json`, `runs/iq_v4_sft.json`, `runs/iq_v4_sft_bok8.json`, `runs/iq_v4_1.json`, `runs/iq_soup_v4.json`, `runs/iq_v4_1_bok8.json`, `runs/iq_v4_1_1024.json`, `runs/iq_v4_rl_1024.json`, `runs/iq_v4_rl_step_search.json`.

## Latest Progress (2026-12-30) — `rl_v4_drgrpo` & `v5` Prep
- **Tests:** `.venv/bin/pytest -q` → **12 passed**.
- **Bug fixes:**
  - `src/train_rl.py`: wired missing `scratchpad_div` support (`build_eval_suite`, `evaluate_suite`, `evaluate_trace`, `meta`).
  - `src/train_rl.py`: fixed KL explosion (`3.14 -> 39.9` at step 10) caused by active `dropout=0.05` and stochastic `rope_max_offset=32` during RL updates; disabled both during RL and switched `model.eval()` before rollout (`kl` stabilized at `0.0000 - 0.0021`).
  - `src/train_rl.py`: added `--hard-buckets` (`hard_digits`, `hard_ops`, `hard_div`).
- **New `v4.1` → `rl_v4` results (`bench_iq.py`, `seed=2026`, `n=50/split`):**
  - `sft_v4_1.pt` (greedy, `max_new_tokens=1024`, `runs/iq_v4_1_1024.json`): **mean `ans=48.8%`**, `em=25.2%` (`ops_10_14: 46% -> 56%`, `stress_all_neg fmt: 98% -> 100%`, `extreme_mix fmt: 54% -> 68%`).
  - `runs/rl_v4_drgrpo_last.pt` (Dr.GRPO 120 steps from `sft_v4_1.pt`, `lr=5e-5, kl_coef=0.005, max_gen_len=640, --hard-buckets`, 19m58s, `runs/iq_v4_rl_1024.json`):
    - **NEW BEST greedy `ans=50.0%`**, `em=26.4%` (`digits_6_8: 6.0%/4.0%`, `ops_10_14: 58.0%/22.0%`, `stress_all_neg: 80.0%/52.0%`, `hard_div_only: 78.0%/40.0%`, `extreme_mix: 28.0%/14.0%`).
  - `runs/rl_v4_drgrpo_last.pt` (`--step-search --step-retries 4`, `runs/iq_v4_rl_step_search.json`, 6m12s):
    - **NEW BEST `EM=27.6%`**, `steps=100.0%`, `ans=27.6%` (`digits_6_8: 4.0%`, `ops_10_14: 26.0%` vs greedy `em 22.0%`, `stress_all_neg: 54.0%` vs greedy `em 52.0%`, `hard_div_only: 40.0%`, `extreme_mix: 14.0%`).
- **Implemented for `v5` (all tested, zero vocab break, `vocab=23`):**
  - `--scratchpad-addsub` (`src/ast_math.py`, `src/data.py`, `src/eval_ood.py`, `src/bench_iq.py`, `src/train_sft.py`): left-associative carry/borrow split at `10**k` (`k=3` for 4–6 digits, `k=4` for 7–8 digits) for `+`/`-` when `|a|, |b| >= 1000`.
  - `--nope` & `--yarn-scale` (`src/model.py`, `src/train_sft.py`): NoPE (skip RoPE, Abacus + causal mask) and NTK-aware YaRN frequency scaling.
  - `--ema-decay` (`src/train_sft.py`): online EMA shadow weights evaluated and saved as best checkpoint.
  - `--step-credit` (`src/train_rl.py`): PRM-style first-error per-step advantage assignment (valid prefix not blamed, first invalid step penalized `min(seq_adv, -0.5)`, downstream + `<ans>` masked to `0`).
  - `--step-search` / `--step-retries` (`src/eval_ood.py`, `src/bench_iq.py`): live AST-verified step backtracking search with `eos_id=tok.step_id` early stop and batched retries.
- **Queued for `8.1 v2` (from-scratch only):**
  - Adaptive looped depth (ACT router), larger `d_model` (384–512), hybrid Attention + linear memory (DeltaNet/Mamba/RWKV), in-`<think>` self-verification/backtracking. (`MoE` skipped as inefficient for 8.1M.)
- **Completed Run (`sft_v5`, `10L × 2 loops`, `8,057,088` params, `1h5m31s`, `--compile`):**
  - **Code fixes made this session (`pytest -q` → `16 passed`):**
    - `src/train_rl.py`: wired missing `scratchpad_addsub` in 7 places (`sft_meta`, `build_eval_suite`, log, `base_metrics`, `evaluate_trace`, `metrics`, `meta`).
    - `src/train_sft.py`: raised `eval_max_tok` from `512` to `768` for scratchpad runs.
    - `src/mine_errors.py`: full `scratchpad_div` + `scratchpad_addsub` support, `reason.startswith("ok")`, default `max_new_tokens=768`, `--hard-buckets` (`HARD_OPS_SPEC`, `digits_6_8`, `ops_10_14`).
    - `src/eval_ood.py` & `src/bench_iq.py`: added `--self-consistency` (zero-leakage majority voting inside `evaluate_best_of_k`) and `--extra-ood` (`digits_9_10`, `ops_15_20`).
  - **Training:** `runs/sft_v5.pt` (best `score=0.7073`, step `7000`) & **`runs/sft_v5_last.pt`** (step `8000`, `loss=0.0030`, `mean ans=88.7%` vs `sft_v4_1.pt` `87.6%`, `id 98.3%`, `ood_d 91.7%`, `ood_o 91.7%`, `ood_b 80.0%`, `ood_l 81.7%`).
    - Command used: `--n-layers 10 --num-loops 2 --nope --ema-decay 0.995 --reverse-digits --scratchpad-mul --scratchpad-div --scratchpad-addsub --ans-weight 2.5 --max-seq-len 1024 --max-digits 5 --max-ops 8 --mix-stress-signs 0.2 --batch-size 16 --grad-accum 3 --compile --steps 8000 --eval-every 1000 --eval-n 60 --log-every 100`.
    - Speed: eager `~0.80 s/step` → `--compile` `~0.42–0.44 s/step` (`1h5m31s` total).
  - **Unseen IQ Stress Suite (`max_new_tokens=1024`, greedy, `--extra-ood`, `runs/iq_v5_sft_last_1024.json`):**
    - `runs/sft_v5_last.pt` (step `8000`): `MEAN 31.1% ans / 17.1% em` (base 5 mean `42.8%`).
      - `digits_6_8`: **`14.0% ans / 10.0% em`** (`fmt=90.0%`, `steps=61.7%`) — **2.3–2.5× better than `rl_v4` (`6.0% / 4.0%`)**.
      - `ops_10_14`: `48.0% ans / 24.0% em` (`fmt=70.0%`, `steps=93.3%`, `s_ratio=0.53`).
      - `stress_all_neg`: `68.0% ans / 40.0% em` (`fmt=84.0%`, `steps=93.8%`, `s_ratio=0.73`).
      - `hard_div_only`: `70.0% ans / 42.0% em` (`fmt=100.0%`, `steps=60.1%`).
      - `extreme_mix`: `14.0% ans / 2.0% em` (`fmt=18.0%`, `steps=79.3%`, **`s_ratio=0.10`** — truncated at 1024!).
      - `digits_9_10`: `4.0% ans / 2.0% em` (`fmt=86.0%`, `steps=36.5%`).
      - `ops_15_20`: `0.0% ans / 0.0% em` (`fmt=26.0%`, `steps=41.2%`, **`s_ratio=0.12`** — truncated at 1024!).
    - `runs/sft_v5.pt` (step `7000`, `runs/iq_v5_sft_1024.json`): `MEAN 28.9% ans / 16.0% em` (`digits_9_10`: `6.0% ans / 2.0% em`).
  - **Key Finding:** `sft_v5_last` is **heavily truncated at `1024` tokens** on `extreme_mix` (`fmt=18%`), `ops_10_14` (`70%`), and `ops_15_20` (`26%`) because combined `mul+div+addsub` scratchpads are longer, even though `step_valid` is `79–94%`!
  - **Completed Pipeline (`sft_v5` → `mine_errors` → `sft_v5_1` → `rl_v5_drgrpo`):**
    1. **`sft_v5_last.pt` @ `2048` (`runs/iq_v5_sft_last_2048.json`):** `MEAN 33.1% ans / 17.7% em` (base 5: `44.8% / 24.4%`). `NoPE` extrapolated cleanly (`ops_10_14 fmt: 70%→94%`, `stress_all_neg fmt: 84%→100%`, `extreme_mix fmt: 18%→64%`, `ops_15_20 fmt: 26%→88%`).
    2. **`runs/errors_v5.json` (`mine_errors --hard-buckets`, `847/2000`, `42.4%`):** `expanded: 347`, `div: 183`, `sub: 73`, `neg_add: 68`, `mul: 67`, `add: 61`, `format: 38`, `step_skip: 7`, `noop: 3`.
    3. **`runs/sft_v5_1.pt` (continual SFT from `sft_v5_last.pt`, `replay=0.45`, `max_seq_len=1280`, 2000 steps, `19m58s`, `loss=0.0016`, `score=0.7156`, `mean ans=89.7%`):**
       - `iq_v5_1_sft_2048.json` (greedy `2048`): **base 5 `56.8% ans / 32.8% em`**, all 7 **`43.1% ans / 24.3% em`**.
       - `digits_6_8`: **`60.0% / 50.0%`** (`100% fmt`), `stress_all_neg`: **`84.0% / 46.0%`**, `ops_15_20`: **`12.0% / 4.0%`** (`steps: 57.4%`), `digits_9_10`: **`6.0% / 2.0%`** (`steps: 52.7%`).
    4. **`runs/rl_v5_drgrpo.pt` (NEW BEST OVERALL — `Dr. GRPO + --step-credit + --hard-buckets`, 120 steps from `sft_v5_1.pt`, `33m58s`, `kl=0.0000–0.0004`, `score: 0.7000 → 0.7067`):**
       - **`compare_v5_rl.json` (5-split `n=40, seed=1234`, `fmt=100.0%` on all 5):** **`mean ans=91.0% / EM=73.0%`** (**`+28.5%` vs `DeepSeek-R1-1.5B` `62.5%` @ 2048, `+23.5%` vs `MathMind-v2-RL` `67.5%`**; `id 97.5%`, `ood_d 87.5%`, `ood_o 97.5%`, `ood_b 85.0%`, `ood_l 87.5%`).
       - `iq_v5_rl_2048.json` (greedy `2048`): **base 5 `57.2% ans / 34.0% em`** (**`+7.2% ans, +7.6% EM` vs `rl_v4` `50.0% / 26.4%`**), all 7 **`43.1% ans / 25.1% em`**.
       - `iq_v5_rl_bok4_sc_1536.json` (`--best-of-k 4 --self-consistency @ 1536`): **all 7 `43.7% ans / 24.9% em`**, **`ops_15_20: 16.0% ans / 67.3% step_valid`** (vs greedy `10.0% / 54.0%`), `hard_div_only: 70.0%` (`65.7%` steps), `digits_6_8: 60.0% / 50.0%` (`75.6%` steps), `digits_9_10: 6.0% / 2.0%` (`100% fmt`).
       - **`iq_v5_rl_step_search.json` (`--step-search --step-retries 4`, base 5):** **NEW BEST `EM=36.0%` (`step_valid=100.0%`, `+8.4%` vs `rl_v4` `27.6%`)** — `digits_6_8: 52.0%` (`13×` vs `rl_v4` `4.0%`), `ops_10_14: 26.0%`, `stress_all_neg: 46.0%`, `hard_div_only: 46.0%`, `extreme_mix: 10.0%`.
    5. **`runs/soup_v5.pt` (`0.4 × sft_v5_1 + 0.6 × rl_v5`, patched `model_soup.py` to preserve `scratchpad_addsub`, `use_nope`, `yarn_scale`):**
       - `compare_v5_soup.json` (5-split `n=40, seed=1234`, `fmt=100.0%` on all 5): **`mean ans=91.0% / EM=73.0%`** (`ood_long: 90.0%`!).
       - `iq_soup_v5_2048.json` (greedy `2048`): **NEW BEST greedy `all 7`: `44.0% ans / 24.9% em`** (`ops_15_20: 16.0% / 4.0%`, `digits_6_8: 60.0% / 50.0%`, `ops_10_14: 54.0% / 24.0%`, `stress_all_neg: 84.0% / 46.0%`, `hard_div_only: 68.0% / 42.0%`, `extreme_mix: 20.0% / 6.0%`, `digits_9_10: 6.0% / 2.0%`).
    6. **Note:** `digits_6_8`/`ops_10_14` in `errors_v5.json` used `seed=777` (disjoint from `bench_iq` `seed=2026`); `digits_9_10`/`ops_15_20` were never in SFT or error mining. `onnx`/`onnxruntime` not installed in `.venv`.

## Model Families & Roadmap
### Gen 0 — Prototype (archive)
- **`v1` (`6.45M`, 8L, saved):** `sft_v1.pt` / `rl_v1_drgrpo.pt` — throwaway prototype (`reverse_digits + Abacus + Muon`).

### MathMind v1 — Integer Arithmetic (`vocab=23`, `v2–v5`)
1. **`v2` (`8.06M`, 10L, saved):** `sft_v2.pt` / `rl_v2_drgrpo.pt` — `max_seq_len=512`, `1–7 ops`, `1–4 digits`, Dr.GRPO (+38% score).
2. **`v3` (`8.06M`, 10L, saved):** `sft_v3.pt` / `rl_v3_drgrpo_last.pt` — `scratchpad_mul` + `errors_v2` replay (`mul` errors `265 → 4`).
3. **`v4` / `v4.1` (`8.06M`, 10L, saved):** `sft_v4.pt`, `sft_v4_1.pt`, `soup_v4.pt`, `rl_v4_drgrpo_last.pt` (**current best greedy `50.0%` / step-search `EM 27.6%`**) — `scratchpad_div`, `max_seq_len=768`, `rope_max_offset=32`, `ans_weight=2.5`, Model Soup, Dr.GRPO with `dropout`/`rope_offset` fix.
4. **`v5` (`8.06M`, `10L × 2 loops = 20 eff layers`, SFT DONE):** `runs/sft_v5.pt` (step `7000`, `score=0.7073`) / **`runs/sft_v5_last.pt`** (step `8000`, `mean ans=88.7%`, `digits_6_8: 14.0%/10.0%` vs `rl_v4` `6.0%/4.0%`). Full v1 stack (`NoPE + Abacus + reverse_digits + scratchpad_{mul,div,addsub} + EMA 0.995 + ans_weight 2.5 + max_seq_len 1024 + max_digits 5 + max_ops 8`).
   - Next: `2048`-token `NoPE` eval → `mine_errors --hard-buckets` → `rl_v5` (`Dr. GRPO + --step-credit + --hard-buckets`) → `bench_iq --extra-ood` (greedy, `--best-of-k 8 --self-consistency`, `--step-search`) → optional `soup_v5`.

### MathMind v1.5 — Full Symbolic & Algorithmic Math (`~8M`, compact vocab `64–96` + `SymPy`)
- Same proven `v1` base stack (`NoPE + Abacus + reverse_digits + scratchpads + Muon/AdamW + EMA 0.995 + Model Soup + Static KV/CUDA Graph/PLD + ONNX INT8`), **explicit `--n-layers 10`**.
- **New Trace Format & Vocab (requires from-scratch train):**
  - **SSA / DAG step format** (`t1 = a * b`, `t2 = t1 + c`, ...) instead of rewriting the full remaining expression every step (eliminates long-tail copying errors & speeds up decode `2–5×`).
  - **Compact symbolic vocab (`~64–96` tokens, no BPE bloat)** keeping embedding table `<1%` of params so `99%` goes to reasoning.
  - **In-`<think>` self-verification / backtracking (`<check>`, `<retry>`) + `<pause>` tokens** trained with **Error-Injection CoT** (synthetic off-by-1 carry, missing quotient zero, sign flip → detect & fix).
  - **Algebraic Rewrite before Compute:** canonicalize first (`(a*b)-(a*b)+c → c`, `99999*37 → 100000*37 - 37`, `a*0 → 0`).
- **New Architecture Upgrades (requires from-scratch train):**
  - **Differential Attention (`Diff Transformer`)** to suppress distraction from similar digits/positions on long sequences.
  - **Adaptive Computation Time (`ACT` halting router)** + **Deep Supervision on all recurrent loops (`L1, L2, ...`)** (fixes `v1`'s `19.7%` `L1==L2` agreement and enables real iterative refinement & adaptive early-exit).
  - **`Paren-Depth` embedding** (`0..16`, near-zero params) alongside `Abacus` digit position for deep nesting (`depth 4–8+`).
  - **Value Residual (`ResFormer`) + Gated Attention** for stable deep looped computation.
  - **Multi-Token Prediction (`MTP`) / auxiliary carry head** to plan carries/signs ahead.
  - **Built-in `Self-PRM` verifier head** sharing the backbone (`p(step_ok)`) so `BoK`/beam search runs without external AST/`SymPy` at inference.
- **New Curriculum & Post-Training:**
  - **3-Phase Logic-First Curriculum:**
    - *Phase 1 (Math Logic & Laws):* signs (`-(-a)=a`), comparisons (`< <= > >= == !=`), commutativity/associativity/distributivity, zero-collapse (`x*0=0`, `x-x=0`), cancellation invariants.
    - *Phase 2 (Atomic Primitives):* carry/borrow/shift/copy, explicit `r < d -> 0` quotient-zero steps (fixes `v1`'s `zero_quotient_div: 10.0%`).
    - *Phase 3 (Multi-Step Composition):* SSA/DAG traces across all domains + `SymPy` verification.
  - **Online Learning Progress / `PLR` Curriculum:** allocate training steps dynamically to domains/lengths in the `30–80%` accuracy frontier.
  - **Exposure bias fix** (scheduled sampling / DPO pairs: valid step vs own common typo) + **Length-jitter / padding augmentation** for `NoPE + Abacus`.
  - **RLVR with Invariant Rewards:** Dr. GRPO + step-credit over `SymPy`, rewarding `3/3` structural equivalence invariance and algebraic shortcuts.
- **Borrowed Best Practices from SOTA Math Models (adapted to `8M` on 1× RTX 4060):**
  - *From `Nemotron-Reas-1.5B` (NVIDIA ProRL / BroRL):* **Reference Policy Reset** (reset `ref_model` + optimizer moments periodically for prolonged RL), **DAPO Clip-Higher** (`eps_low=0.2, eps_high=0.28`) + **entropy-collapse mitigation**, and wider rollout breadth on hard frontiers.
  - *From `DeepScaleR-1.5B`:* **Iterative RL context scaling** (`max_gen_len: 512 → 1024 → 2048` in stages — faster & stops rambling) + mild **correct-length efficiency shaping** (reward shorter correct traces).
  - *From `DeepSeek-R1` & `Phi-4-mini-reasoning`:* high-density, low-noise curated SFT before RL, plus pure format+outcome RL letting `<check>`/`<retry>` timing emerge naturally.
  - *From `VibeThinker-1.5B` (Spectrum-to-Signal):* two-stage post-training — **diverse multi-strategy SFT** (rewrite shortcuts vs SSA vs schoolbook) first, then strict RLVR to amplify the winning strategies.
  - *From `Qwen2.5-Math` & `AceMath`:* **ORM + PRM synergy** (in-backbone `Self-PRM` + step-credit) and **TIR mindset** (`Translator LLM → MathMind`).
  - *From `HRM` & `TRM` (recursive depth):* two-speed hierarchical loop (`z_L` local digit/carry updates + `z_H` global expression state), persistent latent scratch state `z` with iterative refinement `(x, y, z) → (z', y')`, and ablation of aggressive weight sharing (`4L × 4–6` vs `10L × 2` to free budget for wider `d_model=320–384`).
- **Extra Algorithmic Generalization Tricks (new beyond `v1`):**
  - **Cross-Operand Position Coupling (`ICLR 2025`):** extend `Abacus` so units/tens/hundreds share the same rank ID across both operands *and* the result inside scratchpad steps (already have single-number `Abacus`, `LSB-first`, `Looped depth`, and `Dr.GRPO + step-credit` in `v1`).
  - **Grokking Optimizer Recipe:** ablation with higher `weight_decay` (`0.1–0.5`), no premature early stopping, and **SAM** (Sharpness-Aware Minimization) for flat-minima algorithmic circuits.
  - **Train-Set Priming (`0.5–1%` extreme anchors):** small dose of `10–12` digit / `12–15` op anchor examples in SFT so positional heads generalize across all intermediate lengths *(evaluate strictly on disjoint seeds/splits)*.
  - **Latent CoT (`Coconut` / `LOTUS`) ablation:** pass hidden state directly between steps as an optional experiment alongside explicit `SSA/DAG`.
  - **Orthogonal SFT + Cross-Axis RL (`Skill Composition`):** train isolated axes in SFT (deep nesting w/ small nums, long digits w/ 1–2 ops, pure invariants), then combine axes for the first time in Dr. GRPO RL.
  - **Latent Alignment on Equivalent Expressions:** mild `cosine`/`MSE` pull on pre-`<ans>` hidden states of equivalent pairs (`a*(b+c)` vs `a*b+a*c`) to push `equiv_invariance (3/3)` toward `95%+`.
  - **Inverse / Missing-Operand Synthesis (`10–15%` SFT):** `14 + ? * 3 = 35`, `50 [?] 12 = 38` for reversible operator mastery (bridges straight into linear equations).
  - **Casting-out-nines (`mod 9` checksum) inside `<check>`:** ultra-cheap self-verification catching ~89% of carry/digit typos in `+ - *`.
  - **Calibrated `Self-PRM` (`ECE`) + `System 1 → System 2` Routing:** fast single-pass greedy when confident, auto-trigger `BoK4 + <check>` only when entropy or PRM flags risk.
  - **Honest Refusal (`<div0>` / `<uncertain>`):** detect hidden zero division `1 / (15 - 3*5)` and unsolvable inputs instead of hallucinating.
  - **Input Robustness & Step Internalization:** dirty syntax (`2(3+4)`, `--5`, `× ÷ : ^`, `(((a)))`), self-healing wrong prefixes, and folding trivial 1–2 digit ops while keeping full scratchpad for 4+ digits.
  - **QAT INT8 (`~8 MB`, zero quant drop):** keep `QAT INT8` / optional `INT4` ablation *(skip `1.58-bit` ternary — too brittle for exact carry math)*.
- **Execution Gate (Feature Freeze — build in 3 stages so features don't fight):**
  - *Tokenizer hygiene:* strict single-digit (`0–9`) + single-token SSA registers (`t0..t31`).
  - *Stage A (Structure):* `SSA/DAG` + `r < d -> 0` + `Cross-Operand Position Coupling` + `Paren-Depth` + `Deep Supervision`.
  - *Stage B (IQ & Composition):* `Logic-First` + `Skill Composition` + `Latent Alignment` + inverse problems + `Rewrite-before-Eval` + `Dr. GRPO` (`ProRL`/`DeepScaleR`).
  - *Stage C (Prod & Speed):* `Self-PRM` calibration (`ECE`) + `System 1 → 2` + step internalization + `QAT INT8` + split loop-step ONNX session for `ACT`.
  - *New evals:* `Intermediate Blowup` (`99999*99998 - 99999*99997 = 99999`) in `MathIQ-Bench` + end-to-end `Translator LLM → MathMind` (`GSM8K`/`SVAMP`, reported separately).
- **Expanded Math Domains (all rule-driven & `SymPy`/stdlib-verifiable):**
  - Exact integer arithmetic (`+ - * /`, deep nesting, large digits/ops)
  - Number theory: `gcd` / `lcm` (Euclid), prime factorization, primality/divisibility tests, modular arithmetic (`a mod m`, `a^b mod m`), factorials, `C(n,k)` / `P(n,k)`
  - Algebra: expand/simplify/factor polynomials, linear equations (`ax+b=c`), `2×2` & `3×3` linear systems, quadratic equations (discriminant), inequalities, absolute value equations
  - Fractions (`p/q`), ratios, percentages, powers, roots (`sqrt(72) → 6*sqrt(2)`), logarithms
  - Basic symbolic calculus: exact derivatives (power/product/chain rule) & simple polynomial integrals
  - Sequences & series: arithmetic/geometric progressions (`n`-th term, sum)
  - Base conversions (`bin`/`dec`/`hex`), bitwise ops (`AND`/`OR`/`XOR`/shifts), boolean logic & comparisons
  - *(Explicitly excluded from standalone `8M` weights: natural-language word problems, free-form proofs, heavy non-symbolic geometry.)*
- **Optional Tool-Use Wrapper (`Translator LLM → MathMind v1.5`):**
  - Keep `MathMind v1.5` weights pure symbolic (`~8M`, `~64–96` vocab), and pair with a tiny open LLM (`Qwen2.5-0.5B` / `Qwen3-0.6B` / `SmolLM2-360M`) that translates RU/EN word problems into pure symbolic queries (`expr`, `solve(...)`, `diff(...)`) executed by `MathMind v1.5`.
  - Unlocks recognized benchmarks (`GSM8K`, `MATH-500` subsets, `DeepMind Math`), **always reported separately** from standalone `MathMind v1.5` scores.

### MathMind v2 — Next Architecture & Scale (from scratch)
- Scaled `d_model=384–512` (`25M–100M` on Colab/Modal/Kaggle).
- Hybrid Attention + linear memory (DeltaNet / Mamba / RWKV) for long carry chains.
- (`MoE` skipped — inefficient for tiny 8.1M model.)

### Ready Command (`rl_v5` after `sft_v5.pt` finishes)
```bash
.venv/bin/python -m src.train_rl \
  --sft runs/sft_v5.pt --out runs/rl_v5_drgrpo.pt \
  --algo drgrpo --step-credit --hard-buckets \
  --steps 200 --groups-per-step 6 --group-size 6 \
  --max-gen-len 768 --temperature 0.8 --lr 5e-5 --kl-coef 0.005 \
  --eval-every 50 --eval-n 60 --seed 42
```
*(Before launching `rl_v5`, verify `src/train_rl.py` passes `scratchpad_addsub` if `sft_v5.pt` uses it.)*

## Roadmap (v1.x Finish & v2 From-Scratch)

### Done in `MathMind-8M-v1.x` (`runs/sft_v4_1.pt`, `runs/soup_v4.pt`)
- `reverse_digits` (LSB-first) + `Abacus Embeddings` + `Muon` + `Dr. GRPO` / `DAPO`
- `scratchpad_mul` (schoolbook multiplication) + `scratchpad_div` (schoolbook long division)
- `max_seq_len=768` + `rope_max_offset=32` (zero graph-break GPU `index_select`)
- `Weighted Token Loss` (`--ans-weight 2.5`) + `Model Soup` (`runs/soup_v4.pt`)
- Error mining & failure replay (`src/mine_errors.py`)
- AST-verified Test-Time Compute (`--best-of-k K`) + unseen stress benchmark (`src/bench_iq.py`)
- Fair reasoning re-benchmark (`DeepSeek-R1-1.5B` & `Nemotron-Reas-1.5B` at `max_new_tokens=2048` with `trunc%`)

### Remaining optional experiments for `v1.x` (same 23-token vocab)
1. **Looped depth (`--num-loops=2`)** — already implemented in `src/model.py`, not yet ablated on `v4.1`.
2. **Digit-by-digit `+`/`-` with explicit carry/borrow** — breaks the `digits_6_8` ceiling (`6–10%`).
3. **`NoPE` / `YaRN` scaling** (disable RoPE on a subset of layers) — improves `15+ ops` length generalization.
4. **Online `EMA` weights** during SFT/RL training.

### Deferred to `MathMind v2` (train from scratch)
1. **Adaptive loops (`ACT`)** — needs halting router head & from-scratch training.
2. **Wider `d_model` (`384–512`)** — changes weight shapes (with fewer layers to stay ~8–10M, or scale up to 25M+).
3. **Hybrid Attention + linear memory** — new architecture.
4. **In-`<think>` self-correction (`<check>`, `<retry>`) + `<pause>` tokens** — new trace format and vocab.
5. **Expanded math vocab (`x`, `=`, `^`, fractions) + `SymPy` verifier** — algebra, equations, powers, roots.
6. **`MoE`** — skipped at `8.1M` (router overhead outweighs gain); revisit only at `50M–100M+` multi-domain scale.

## Release Finalization (`MathMind-8M-v1` — `runs/soup_v5.pt`)
- **Tests:** `.venv/bin/pytest -q` → **21 passed** (added static KV-cache + PLD exact parity test for `NoPE` & `RoPE` and `pureSC` string/int parity test).
- **GPU Fast Decode (`src/model.py`):**
  - Implemented preallocated static KV-cache (zero per-token `torch.cat`), explicit `torch.cuda.CUDAGraph` runner (`cache_enabled=False` for `autocast` buffer safety, `0.78s` warmup), and lossless Prompt Lookup / N-gram Speculative Decoding (`use_pld=True, pld_ngram=3, pld_draft_k=10`).
  - Verified on `runs/soup_v5.pt` (RTX 4060 `bf16`): `6×4` mul `176.9 → 709.4 tok/s` (`4.01×`, exact=True), `ops_15_20` `~169 → 949.3 tok/s` (`~5.6×`, exact=True), `ops_10_14` `1,138.2 tok/s`, batched `B=32` `4,148.5 → 7,272.1 tok/s` (`1.75×`).
  - Fixed Abacus `leading_digits` continuation bug across non-digit boundaries for `seq_len > 1`.
- **ONNX FP32 + INT8 Export (`src/export_onnx.py`):**
  - Exported `runs/onnx/soup_v5_fp32.onnx` (`30.98 MB`, max prefill logit diff `2.38e-5`) and shared-weight deduplicated `runs/onnx/soup_v5_int8.onnx` (`8.04 MB`).
  - CPU 4-thread benchmark: PyTorch CPU `185.6 tok/s` (`5/6`) → ONNX FP32 `266.7 tok/s` (`6/6` exact) → **ONNX INT8 `342.7 tok/s`** (up to `928.2 tok/s`, `5/6` solved, `5/6` token-exact).
- **Final Publication Benchmarks (`runs/soup_v5.pt`):**
  - 5-split comparison (`n=40/split, seed=1234`, `runs/compare_v5_soup_sc8.json`): greedy **`91.0%`**, **pure zero-verifier `pureSC@8` `91.5%`** (`id=100.0%`, `ood_digits=90.0%`, `ood_ops=95.0%`, `ood_both=82.5%`, `ood_long=90.0%`), `BoK8+SC` **`92.5%`**, `pass@8` **`93.5%`** (vs `DeepSeek-R1-1.5B` `62.5%`).
  - 7-split unseen OOD stress suite @ `2048` (`n=50/split, seed=2026`, `runs/iq_soup_v5_bok8_sc_2048.json`): greedy `44.0%` all-7 / `57.2%` base-5 → **`BoK8+SC` `46.9%` all-7 / `60.8%` base-5** (`EM=36.0%` base-5), **`pass@8` `50.0%` all-7 / `66.4%` base-5**.
- **Publication Docs:** Updated `README.md` (GitHub) and created `MODEL_CARD.md` (Hugging Face Hub YAML frontmatter + full tables + PyTorch/ONNX snippets). Ready to publish `MathMind-8M-v1` and start `MathMind v1.5`.
