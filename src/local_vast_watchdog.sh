#!/usr/bin/env bash
# Local watchdog: waits for /workspace/mathmind/VAST_ALL_DONE.flag (or 4.5h budget safety cap ~$2.50),
# downloads dataset + final Translator v3 checkpoint + reports, and destroys Vast.ai instance 69313716.
set -euo pipefail

cd /home/prostolinux/Проекты/ai
SSH_OPTS="-i $HOME/.ssh/vast_ed25519 -o StrictHostKeyChecking=no -o BatchMode=yes -o ConnectTimeout=15"
HOST="root@84.109.43.115"
PORT="42526"
INST_ID="69313716"
API_KEY="$(cat "$HOME/.config/vastai/vast_api_key")"
MAX_SECONDS=$((3 * 3600)) # 3h more from restart (strictly well below $5.00 cap!)
START_TS="$(date +%s)"

echo "[WATCHDOG] Started at $(date). Monitoring Vast.ai instance $INST_ID (cap=${MAX_SECONDS}s)..."

while true; do
  NOW_TS="$(date +%s)"
  ELAPSED=$((NOW_TS - START_TS))
  if ssh $SSH_OPTS -p "$PORT" "$HOST" "test -f /workspace/mathmind/VAST_ALL_DONE.flag" 2>/dev/null; then
    echo "[WATCHDOG] VAST_ALL_DONE.flag detected after ${ELAPSED}s!"
    break
  fi
  if (( ELAPSED >= MAX_SECONDS )); then
    echo "[WATCHDOG] Budget safety cap (${MAX_SECONDS}s) reached! Downloading available artifacts & destroying instance."
    break
  fi
  sleep 60
done

echo "[WATCHDOG] Downloading verified dataset, reports, predictions, and final Translator v3 checkpoint..."
mkdir -p data/distill_v3 runs/translator_v3_final_preds runs/translator_v3_qwen3_1_7b_final
scp $SSH_OPTS -P "$PORT" "$HOST:/workspace/mathmind/data/distill_v3/qwen4_35b_verified.jsonl" data/distill_v3/ || true
scp $SSH_OPTS -P "$PORT" "$HOST:/workspace/mathmind/runs/translator_v3_*.json" runs/ || true
scp $SSH_OPTS -P "$PORT" -r "$HOST:/workspace/mathmind/runs/translator_v3_final_preds/." runs/translator_v3_final_preds/ || true
scp $SSH_OPTS -P "$PORT" -r "$HOST:/workspace/mathmind/runs/translator_v3_qwen3_1_7b_final/." runs/translator_v3_qwen3_1_7b_final/ || true
# Fallback if GRPO didn't finish before cap: grab SFT best
if [[ ! -f runs/translator_v3_qwen3_1_7b_final/config.json ]]; then
  mkdir -p runs/translator_v3_qwen3_1_7b_best
  scp $SSH_OPTS -P "$PORT" -r "$HOST:/workspace/mathmind/runs/translator_v3_qwen3_1_7b_best/." runs/translator_v3_qwen3_1_7b_best/ || true
fi

echo "[WATCHDOG] Destroying Vast.ai instance $INST_ID..."
.venv/bin/vastai destroy instance "$INST_ID" --api-key "$API_KEY" || true
echo "[WATCHDOG] Complete at $(date)!"
