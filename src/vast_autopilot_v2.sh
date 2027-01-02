#!/usr/bin/env bash
# Combined Vast.ai L40S autopilot v2:
# 1) Install sentencepiece/tiktoken/protobuf so Qwen4-35B-A3B-FP8 tokenizer loads cleanly
# 2) Start vLLM Qwen/Qwen4-35B-A3B-FP8 (fallback: Qwen/Qwen3-30B-A3B-Instruct-2507-FP8)
# 3) Pass A: Recover ALL 2,482 Stage 1 failed hard RU+EN problems (adaptive thinking)
# 4) Pass B: Distill extra_distill_pool.jsonl (22,877: MrDomirr RU/EN, Orca EN, ASDiv EN, NuminaMath-TIR EN)
# 5) Clean vLLM cache, run SFT Qwen3-1.7B BF16 (--batch-size 4 --grad-accum 8, zero OOM!)
# 6) Run Dr. GRPO (200 steps) + Same-Basin Soup + Full Eval
# 7) Touch /workspace/mathmind/VAST_ALL_DONE.flag
set -euo pipefail

cd /workspace/mathmind
export PATH="/venv/main/bin:$PATH"
export TOKENIZERS_PARALLELISM=false
export HF_HOME=/workspace/hf_cache

echo "[V2] $(date -u +%FT%TZ) Installing tokenizer deps..."
/venv/main/bin/pip install -q sentencepiece tiktoken protobuf || true

echo "[V2] Initial verified count:"
wc -l data/distill_v3/qwen4_35b_verified.jsonl || true

pkill -f "vllm serve" 2>/dev/null || true
sleep 2

start_vllm() {
  local MODEL="$1"
  local LOG="$2"
  shift 2
  echo "[V2] $(date -u +%FT%TZ) Starting vLLM $MODEL ..."
  nohup /venv/main/bin/vllm serve "$MODEL" \
    --host 127.0.0.1 \
    --port 8000 \
    --max-model-len 2048 \
    --gpu-memory-utilization 0.92 \
    --max-num-seqs 48 \
    "$@" \
    > "$LOG" 2>&1 &
  VLLM_PID=$!
  for i in $(seq 1 480); do
    if curl -fsS http://127.0.0.1:8000/v1/models >/dev/null 2>&1; then
      echo "[V2] $(date -u +%FT%TZ) vLLM $MODEL READY (pid=$VLLM_PID)!"
      return 0
    fi
    if ! kill -0 "$VLLM_PID" 2>/dev/null; then
      echo "[V2] vLLM $MODEL failed to start. Tail:"
      tail -n 25 "$LOG" || true
      return 1
    fi
    sleep 2
  done
  echo "[V2] vLLM $MODEL timed out."
  kill "$VLLM_PID" 2>/dev/null || true
  return 1
}

VLLM_PID=""
ACTIVE_MODEL=""
echo "[V2] Clearing Qwen3-30B cache so Qwen4-35B-A3B-FP8 (60.2 GB) fits cleanly on 80 GB disk..."
rm -rf /workspace/hf_cache/hub/models--Qwen--Qwen3-30B-A3B-Instruct-2507-FP8 /workspace/hf_cache/hub/blobs /workspace/hf_cache/hub/models--Qwen--Qwen4-35B-A3B-FP8 2>/dev/null || true
df -h / | tail -n 1

if start_vllm "Qwen/Qwen4-35B-A3B-FP8" "/workspace/vllm_qwen4_v2.log" --trust-remote-code; then
  ACTIVE_MODEL="Qwen/Qwen4-35B-A3B-FP8"
else
  rm -rf /workspace/hf_cache/hub/models--Qwen--Qwen4-35B-A3B-FP8 /workspace/hf_cache/hub/blobs 2>/dev/null || true
  df -h / | tail -n 1
  if start_vllm "Qwen/Qwen3-30B-A3B-Instruct-2507-FP8" "/workspace/vllm_qwen3_v2.log"; then
    ACTIVE_MODEL="Qwen/Qwen3-30B-A3B-Instruct-2507-FP8"
  fi
fi

if [[ -n "$ACTIVE_MODEL" ]]; then
  if [[ "$ACTIVE_MODEL" == "Qwen/Qwen4-35B-A3B-FP8" ]]; then
    echo "[V2] $(date -u +%FT%TZ) Pass A: Recovering hard RU+EN failed items with $ACTIVE_MODEL..."
    /venv/main/bin/python -m src.distill_translator_v3_local \
      --base-url http://127.0.0.1:8000/v1 \
      --inputs data/translator_distill_pool.jsonl \
      --sources "d0rj/gsm8k-ru" "Vikhrmodels/sdamgia:math" "Vikhrmodels/sdamgia:mathb" "openai/gsm8k" \
      --thinking adaptive \
      --concurrency 24 \
      --retry-n 1 \
      --max-tokens 1024 \
      --log-every 100 \
      --out data/distill_v3/qwen4_35b_verified.jsonl \
      --failed-out data/distill_v3/stage15_failed.jsonl || true
  else
    echo "[V2] $(date -u +%FT%TZ) Skipping Pass A on Qwen3-30B fallback (only ~6% pass on its own failures)."
  fi

  echo "[V2] $(date -u +%FT%TZ) Pass B: Distilling extra_distill_pool.jsonl (22,877 EN+RU) with $ACTIVE_MODEL..."
  /venv/main/bin/python -m src.distill_translator_v3_local \
    --base-url http://127.0.0.1:8000/v1 \
    --inputs data/extra_v3/extra_distill_pool.jsonl \
    --thinking off \
    --concurrency 48 \
    --retry-n 1 \
    --max-tokens 640 \
    --log-every 200 \
    --out data/distill_v3/qwen4_35b_verified.jsonl \
    --failed-out data/distill_v3/extra_failed.jsonl || true
fi

if [[ -n "$VLLM_PID" ]]; then
  kill "$VLLM_PID" 2>/dev/null || true
fi
pkill -f "vllm serve" 2>/dev/null || true
sleep 3
rm -rf /workspace/hf_cache/hub/models--Qwen--Qwen4-35B-A3B-FP8 /workspace/hf_cache/hub/models--Qwen--Qwen3-30B-A3B-Instruct-2507-FP8 2>/dev/null || true

echo "[V2] $(date -u +%FT%TZ) Total verified before SFT:"
wc -l data/distill_v3/qwen4_35b_verified.jsonl || true
df -h / | tail -n 1

echo "[V2] $(date -u +%FT%TZ) Stage 2: SFT Qwen3-1.7B (2 epochs, BF16, bs=4 ga=8)..."
/venv/main/bin/python -m src.train_translator_v3_vast \
  --model-name Qwen/Qwen3-1.7B \
  --distill-file data/distill_v3/qwen4_35b_verified.jsonl \
  --synth-file data/hf_ir_v02/train.jsonl \
  --synth-max 4000 \
  --ru-upsample 1.8 \
  --epochs 2 \
  --batch-size 4 \
  --grad-accum 8 \
  --lr 2e-5 \
  --save-dir runs/translator_v3_qwen3_1_7b_best \
  --report-out runs/translator_v3_vast_sft_report.json

echo "[V2] $(date -u +%FT%TZ) Stage 3: Dr. GRPO (200 steps) + Same-Basin Soup + Full Eval..."
/venv/main/bin/python -m src.grpo_translator_v3_vast \
  --init-dir runs/translator_v3_qwen3_1_7b_best \
  --grpo-dir runs/translator_v3_qwen3_1_7b_grpo_best \
  --final-dir runs/translator_v3_qwen3_1_7b_final \
  --report-out runs/translator_v3_final_report.json \
  --total-steps 200 \
  --prompts-per-step 8 \
  --group-size 8 \
  --max-new-tokens 224 \
  --lr 4e-6 \
  --kl-coef 0.005 \
  --eval-every 50 \
  --mb 8 \
  --ru-oversample 2

echo "DONE $(date -u +%FT%TZ)" > /workspace/mathmind/VAST_ALL_DONE.flag
echo "[V2] $(date -u +%FT%TZ) ALL DONE!"
