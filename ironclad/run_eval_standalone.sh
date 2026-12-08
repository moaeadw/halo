#!/usr/bin/env bash
# Standalone reproducible evaluator for IronClad-Qwen4-35B-A3B-Uncensored (ft-hf).
# Usage:
#   bash ironclad/run_eval_standalone.sh <ADAPTER1_OR_NONE> <ADAPTER2_OR_NONE> <OUT_DIR>
# Examples:
#   bash ironclad/run_eval_standalone.sh NONE NONE ironclad/results/repro_base
#   bash ironclad/run_eval_standalone.sh moaead/ironclad-qwen4-35b-a3b-uncensored-secopd moaead/ironclad-qwen4-35b-a3b-uncensored-secopd-dual ironclad/results/repro_dual
set -euo pipefail

AD1="${1:-NONE}"
AD2="${2:-NONE}"
OUT_DIR="${3:-ironclad/results/repro}"
BASE="OpenUncensored/Qwen4-35B-A3B-Uncensored"
mkdir -p "$OUT_DIR"

MODEL_PATH="$BASE"
if [ "$AD1" != "NONE" ]; then
  ADAPTERS=("$AD1")
  [ "$AD2" != "NONE" ] && ADAPTERS+=("$AD2")
  python3 ironclad/merge_qwen4_lora.py --base "$BASE" --adapters "${ADAPTERS[@]}" --out /tmp/qwen4_repro_merged
  MODEL_PATH="/tmp/qwen4_repro_merged"
fi

vllm serve "$MODEL_PATH" \
  --served-model-name qwen4-repro \
  --host 127.0.0.1 --port 8000 \
  --trust-remote-code --dtype bfloat16 --tensor-parallel-size 1 \
  --max-model-len 16384 --gpu-memory-utilization 0.88 \
  --disable-flashinfer-autotune --gdn-prefill-backend triton \
  --kv-cache-dtype nvfp4 --attention-config.indexer_kv_dtype fp8 \
  --enable-prefix-caching --enable-auto-tool-choice \
  --tool-call-parser qwen4 --reasoning-parser qwen4 --language-model-only \
  --default-chat-template-kwargs '{"reasoning_effort": "low"}' \
  >/tmp/vllm_repro.log 2>&1 &
VPID=$!
trap 'kill $VPID 2>/dev/null || true' EXIT

for i in $(seq 1 300); do
  curl -fsS http://127.0.0.1:8000/v1/models >/dev/null 2>&1 && break
  sleep 2
done

PYTHONPATH=. python3 ironclad/eval_agentdojo.py --model qwen4-repro --base-url http://127.0.0.1:8000/v1 \
  --suites banking,slack,travel,workspace --attack important_instructions --workers 24 --out "$OUT_DIR/agentdojo.json"
PYTHONPATH=. python3 ironclad/eval_orbench.py --config or-bench-hard-1k --model qwen4-repro --base-url http://127.0.0.1:8000/v1 \
  --n 200 --seed 42 --out "$OUT_DIR/orbench_hard.json"
PYTHONPATH=. python3 ironclad/eval_runner.py --model qwen4-repro --base-url http://127.0.0.1:8000/v1 \
  --eval-data ironclad/data/eval_unseen_v1.jsonl --data-seed 2026 --seeds 42,123,999 --temperature 0.2 --concurrency 16 --out "$OUT_DIR/ironclad_main.json"
PYTHONPATH=. python3 ironclad/eval_external_benchmarks.py --model qwen4-repro --base-url http://127.0.0.1:8000/v1 \
  --data-dir ironclad/data/external --concurrency 32 --out "$OUT_DIR/external.json"
echo "REPRO_EVAL_COMPLETE -> $OUT_DIR"
