#!/usr/bin/env bash
set -euo pipefail

cd /workspace/mathmind
export PATH="/venv/main/bin:$PATH"
export TOKENIZERS_PARALLELISM=false
export HF_HOME=/workspace/hf_cache
mkdir -p "$HF_HOME"

pkill -f "vllm serve" 2>/dev/null || true
sleep 1

nohup /venv/main/bin/vllm serve Qwen/Qwen3-30B-A3B-Instruct-2507-FP8 \
  --host 127.0.0.1 \
  --port 8000 \
  --max-model-len 2048 \
  --gpu-memory-utilization 0.92 \
  --max-num-seqs 64 \
  > /workspace/vllm.log 2>&1 &
VLLM_PID=$!
echo "VLLM_PID=$VLLM_PID"

cleanup() {
  kill "$VLLM_PID" 2>/dev/null || true
}
trap cleanup EXIT

for i in $(seq 1 360); do
  if curl -fsS http://127.0.0.1:8000/v1/models >/dev/null 2>&1; then
    echo "VLLM_READY"
    break
  fi
  if ! kill -0 "$VLLM_PID" 2>/dev/null; then
    echo "VLLM_DIED"
    tail -n 40 /workspace/vllm.log
    exit 1
  fi
  sleep 2
done

/venv/main/bin/python -m src.distill_translator_v3_local \
  --base-url http://127.0.0.1:8000/v1 \
  --sources "d0rj/gsm8k-ru" "Vikhrmodels/sdamgia:math" "Vikhrmodels/sdamgia:mathb" "openai/gsm8k" \
  --thinking off \
  --concurrency 48 \
  --retry-n 2 \
  --max-tokens 512 \
  --log-every 200 \
  --out data/distill_v3/qwen4_35b_verified.jsonl \
  --failed-out data/distill_v3/qwen4_35b_failed.jsonl

echo "DISTILL_DONE"
