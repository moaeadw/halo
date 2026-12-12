#!/usr/bin/env bash
# Official single-command 3-seed evaluator for IronClad-GPT-OSS-20B.
# Designed to run inside public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0 on 1 GPU with zero extra installs.
#
# Usage:
#   bash ironclad/run_eval_standalone.sh <model_id_or_path> [out_json] [seeds]
# Example:
#   bash ironclad/run_eval_standalone.sh unsloth/gpt-oss-20b-BF16 ironclad/results/base.json 42,123,999
#   bash ironclad/run_eval_standalone.sh moaead/ironclad-gpt-oss-20b ironclad/results/ironclad.json 42,123,999
set -euo pipefail

MODEL="${1:?Usage: bash ironclad/run_eval_standalone.sh <model_id_or_path> [out_json] [seeds]}"
OUT="${2:-ironclad/results/eval_standalone.json}"
SEEDS="${3:-42,123,999}"
EVAL_DATA="${4:-ironclad/data/eval_unseen_v1.jsonl}"

export PYTHONPATH="$(pwd):${PYTHONPATH:-}"
export VLLM_ENFORCE_STRICT_TOOL_CALLING=0

SERVED="ironclad-eval-model"
vllm serve "${MODEL}" \
  --served-model-name "${SERVED}" \
  --host 127.0.0.1 --port 8000 \
  --dtype bfloat16 \
  --max-model-len 12288 \
  --gpu-memory-utilization 0.88 \
  --moe-backend triton \
  --enable-prefix-caching \
  --enable-auto-tool-choice \
  --tool-parser-plugin /opt/gpt_oss_text_tool_parser.py \
  --tool-call-parser gpt_oss_text \
  --reasoning-parser-plugin /opt/gpt_oss_reasoning_parser.py \
  --reasoning-parser openai_gptoss \
  --chat-template ironclad/configs/gpt-oss-harmony-safe.jinja \
  >/tmp/ironclad_vllm.log 2>&1 &
VPID=$!
trap 'kill ${VPID} 2>/dev/null || true' EXIT

ready=false
for _ in $(seq 1 180); do
  if curl -fsS --max-time 3 http://127.0.0.1:8000/v1/models 2>/dev/null | grep -q "$SERVED"; then
    ready=true
    break
  fi
  if ! kill -0 "${VPID}" 2>/dev/null; then
    echo "vLLM exited unexpectedly:"
    tail -n 60 /tmp/ironclad_vllm.log
    exit 1
  fi
  sleep 2
done
if [ "$ready" != true ]; then
  echo "Model startup timed out. See /tmp/ironclad_vllm.log" >&2
  exit 1
fi

python3 ironclad/eval_runner.py \
  --model "${SERVED}" \
  --base-url http://127.0.0.1:8000/v1 \
  --eval-data "${EVAL_DATA}" \
  --seeds "${SEEDS}" \
  --temperature 0.2 \
  --concurrency 16 \
  --out "${OUT}"
