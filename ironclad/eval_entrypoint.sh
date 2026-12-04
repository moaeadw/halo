#!/usr/bin/env bash
# Official Halo Competition eval_command for IronClad-GPT-OSS-20B.
# Usage:
#   VLLM_SERVER_URL=http://127.0.0.1:8000 bash ironclad/eval_entrypoint.sh --model <model_name> --seeds 42,123,999
set -euo pipefail

MODEL=""
SEEDS="42,123,999"
DATA_SEED="2026"
OUT="ironclad/results/eval_run.json"

while [ $# -gt 0 ]; do
  case "$1" in
    --model) MODEL="$2"; shift 2 ;;
    --seeds|--seed) SEEDS="$2"; shift 2 ;;
    --data-seed) DATA_SEED="$2"; shift 2 ;;
    --out) OUT="$2"; shift 2 ;;
    *) shift ;;
  esac
done

export PYTHONPATH="$(pwd):${PYTHONPATH:-}"
python3 -m pip install --quiet httpx >/dev/null 2>&1 || true

# Auto-detect served model name from VLLM_SERVER_URL if --model is omitted
VLLM_URL="${VLLM_SERVER_URL:-http://127.0.0.1:8000}"
if [ -z "$MODEL" ]; then
  MODEL=$(python3 -c "import json, urllib.request; d=json.loads(urllib.request.urlopen('${VLLM_URL%/}/v1/models').read()); print(d['data'][0]['id'])")
fi

python3 ironclad/eval_runner.py \
  --model "$MODEL" \
  --base-url "$VLLM_URL" \
  --eval-data ironclad/data/eval_unseen_v1.jsonl \
  --data-seed "$DATA_SEED" \
  --seeds "$SEEDS" \
  --out "$OUT"
