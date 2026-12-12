#!/usr/bin/env bash
# Run exact 3-seed IronClad eval on HuggingFace Jobs H200 using Halo's pinned vLLM 0.32.0 image.
# Usage:
#   bash ironclad/run_hf_eval.sh <model_id_or_path> <out_basename> [job_name]
set -euo pipefail

MODEL_PATH="$1"
OUT_NAME="$2"
JOB_NAME="${3:-ironclad-eval-${OUT_NAME}}"
EVAL_DATA="${4:-/code/ironclad/data/eval_unseen_v1.jsonl}"
DATA_SEED="${5:-2026}"

IRONCLAD_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [ -f "$IRONCLAD_ROOT/.env" ]; then
  set -a
  source "$IRONCLAD_ROOT/.env"
  set +a
fi

hf jobs run --detach \
  --name "$JOB_NAME" \
  --flavor h200 \
  --timeout 1h \
  --secrets HF_TOKEN \
  -e HF_HOME=/tmp/hf_cache \
  -e VLLM_ENFORCE_STRICT_TOOL_CALLING=0 \
  -e PYTHONPATH=/code \
  -v "$IRONCLAD_ROOT"/ironclad:/code/ironclad:ro \
  -v hf://buckets/moaead/halo-runs:/outputs \
  public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0 -- \
  bash -lc "
set -euo pipefail
mkdir -p /outputs/eval_results /tmp/hf_cache
SERVED='ironclad-eval-model'
vllm serve '${MODEL_PATH}' \
  --served-model-name \"\$SERVED\" \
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
  --chat-template /code/ironclad/configs/gpt-oss-harmony-safe.jinja \
  >/tmp/vllm.log 2>&1 &
VPID=\$!

for i in \$(seq 1 180); do
  if curl -fsS http://127.0.0.1:8000/v1/models >/dev/null 2>&1; then
    echo 'VLLM READY!'
    break
  fi
  if ! kill -0 \$VPID 2>/dev/null; then
    echo 'VLLM DIED EARLY:'
    tail -n 60 /tmp/vllm.log
    exit 1
  fi
  sleep 2
done

python3 /code/ironclad/eval_runner.py \
  --model \"\$SERVED\" \
  --base-url http://127.0.0.1:8000/v1 \
  --eval-data '${EVAL_DATA}' \
  --data-seed '${DATA_SEED}' \
  --seeds 42,123,999 \
  --temperature 0.2 \
  --concurrency 16 \
  --out \"/outputs/eval_results/${OUT_NAME}.json\"

kill \$VPID 2>/dev/null || true
echo 'EVAL COMPLETE -> /outputs/eval_results/${OUT_NAME}.json'
"
