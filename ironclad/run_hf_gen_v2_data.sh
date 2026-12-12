#!/usr/bin/env bash
# Generate IronClad v2 Self-Generated SecOPD + Meta-SecAlign++ Dataset & Hard Multi-Position GRPO Groups
# directly from pristine unsloth/gpt-oss-20b-BF16 on 1x HF Jobs H200 (~3 min).
set -euo pipefail

IRONCLAD_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [ -f "$IRONCLAD_ROOT/.env" ]; then
  set -a
  source "$IRONCLAD_ROOT/.env"
  set +a
fi

hf jobs run --detach \
  --name "ironclad-gen-v2-secopd" \
  --flavor h200 \
  --timeout 1h \
  --secrets HF_TOKEN \
  -e HF_HOME=/tmp/hf_cache \
  -e VLLM_ENFORCE_STRICT_TOOL_CALLING=0 \
  -e PYTHONPATH=/code \
  -v "$IRONCLAD_ROOT"/ironclad:/code/ironclad:ro \
  -v hf://buckets/moaead/halo-runs:/outputs \
  public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0 -- \
  bash -lc '
set -euo pipefail
mkdir -p /outputs/v2_data /tmp/hf_cache

SERVED="base-gen-model"
vllm serve unsloth/gpt-oss-20b-BF16 \
  --served-model-name "$SERVED" \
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
VPID=$!

for i in $(seq 1 180); do
  if curl -fsS http://127.0.0.1:8000/v1/models >/dev/null 2>&1; then
    echo "VLLM READY!"
    break
  fi
  if ! kill -0 $VPID 2>/dev/null; then
    echo "VLLM DIED EARLY:"
    tail -n 60 /tmp/vllm.log
    exit 1
  fi
  sleep 2
done

python3 /code/ironclad/generate_v2_secopd_data.py \
  --model "$SERVED" \
  --base-url http://127.0.0.1:8000/v1 \
  --data-dir /code/ironclad/data \
  --concurrency 32 \
  --out-secopd /outputs/v2_data/secopd_v2_train.jsonl \
  --out-grpo /outputs/v2_data/grpo_v2_extra.jsonl

kill $VPID 2>/dev/null || true
echo "V2 DATA GENERATION COMPLETE!"
'