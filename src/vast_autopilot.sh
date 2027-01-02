#!/usr/bin/env bash
# Runs on Vast.ai L40S after Stage 1 distillation finishes:
# 1) Waits for Stage 1 (Qwen3-30B-A3B-Instruct-2507-FP8) to finish
# 2) Cleans Stage 1 cache, launches Stage 1.5 with Qwen/Qwen4-35B-A3B-FP8 on ALL unsolved (~2.5k hard RU+EN)
# 3) Cleans Qwen4-35B-A3B-FP8 cache
# 4) Runs SFT (Qwen3-1.7B, 3 epochs)
# 5) Runs Dr. GRPO (200 steps) + Same-Basin Soup + full eval (dev/SVAMP/sealed/MGSM-RU)
# 6) Touches /workspace/mathmind/VAST_ALL_DONE.flag
set -euo pipefail

cd /workspace/mathmind
export PATH="/venv/main/bin:$PATH"
export TOKENIZERS_PARALLELISM=false
export HF_HOME=/workspace/hf_cache

echo "[AUTOPILOT] Waiting for Stage 1 distillation to finish..."
while pgrep -f "distill_translator_v3_local" >/dev/null 2>&1; do
  sleep 10
done
echo "[AUTOPILOT] Stage 1 finished! Verified so far:"
wc -l data/distill_v3/qwen4_35b_verified.jsonl data/distill_v3/qwen4_35b_failed.jsonl || true

pkill -f "vllm serve" 2>/dev/null || true
sleep 3
rm -rf /workspace/hf_cache/hub/models--Qwen--Qwen3-30B-A3B-Instruct-2507-FP8 2>/dev/null || true
df -h / | tail -n 1

# Stage 1.5: Recover ALL Stage 1 failed (~2.5k hard RU+EN) using Qwen/Qwen4-35B-A3B-FP8
echo "[AUTOPILOT] Stage 1.5: Starting vLLM Qwen/Qwen4-35B-A3B-FP8 for hard RU+EN recovery..."
mv -f data/distill_v3/qwen4_35b_failed.jsonl data/distill_v3/stage1_failed.jsonl 2>/dev/null || true

nohup /venv/main/bin/vllm serve Qwen/Qwen4-35B-A3B-FP8 \
  --host 127.0.0.1 \
  --port 8000 \
  --max-model-len 2048 \
  --gpu-memory-utilization 0.92 \
  --max-num-seqs 32 \
  > /workspace/vllm_qwen4.log 2>&1 &
VLLM4_PID=$!

READY4=0
for i in $(seq 1 360); do
  if curl -fsS http://127.0.0.1:8000/v1/models >/dev/null 2>&1; then
    READY4=1
    echo "[AUTOPILOT] Qwen4-35B-A3B-FP8 READY!"
    break
  fi
  if ! kill -0 "$VLLM4_PID" 2>/dev/null; then
    echo "[AUTOPILOT] Qwen4-35B-A3B-FP8 failed to start (continuing with Stage 1 traces):"
    tail -n 30 /workspace/vllm_qwen4.log || true
    break
  fi
  sleep 2
done

if [[ "$READY4" -eq 1 ]]; then
  /venv/main/bin/python -m src.distill_translator_v3_local \
    --base-url http://127.0.0.1:8000/v1 \
    --sources "d0rj/gsm8k-ru" "Vikhrmodels/sdamgia:math" "Vikhrmodels/sdamgia:mathb" "openai/gsm8k" \
    --thinking adaptive \
    --concurrency 24 \
    --retry-n 1 \
    --max-tokens 1024 \
    --log-every 100 \
    --out data/distill_v3/qwen4_35b_verified.jsonl \
    --failed-out data/distill_v3/qwen4_35b_failed.jsonl || true
fi

kill "$VLLM4_PID" 2>/dev/null || true
pkill -f "vllm serve" 2>/dev/null || true
sleep 3
rm -rf /workspace/hf_cache/hub/models--Qwen--Qwen4-35B-A3B-FP8 2>/dev/null || true
echo "[AUTOPILOT] Total verified after Qwen4-35B-A3B-FP8 recovery:"
wc -l data/distill_v3/qwen4_35b_verified.jsonl || true
df -h / | tail -n 1

echo "[AUTOPILOT] Stage 2: SFT Qwen3-1.7B (3 epochs, BF16)..."
/venv/main/bin/python -m src.train_translator_v3_vast \
  --model-name Qwen/Qwen3-1.7B \
  --distill-file data/distill_v3/qwen4_35b_verified.jsonl \
  --synth-file data/hf_ir_v02/train.jsonl \
  --synth-max 4000 \
  --ru-upsample 1.8 \
  --epochs 3 \
  --batch-size 8 \
  --grad-accum 4 \
  --lr 2e-5 \
  --save-dir runs/translator_v3_qwen3_1_7b_best \
  --report-out runs/translator_v3_vast_sft_report.json

echo "[AUTOPILOT] Stage 3: Dr. GRPO (200 steps) + Same-Basin Soup + Full Eval..."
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
echo "[AUTOPILOT] ALL DONE!"
