#!/usr/bin/env bash
# Launch live HTTPS-exposed vLLM 0.32.0 endpoint on HuggingFace Jobs H200 for IronClad-GPT-OSS-20B.
# Exposes port 8000 publicly (--expose-public 8000) so the War Room demo & video recorder call it live!
set -euo pipefail

MODEL_ID="${1:-moaead/ironclad-gpt-oss-20b}"
SERVED_NAME="${2:-ironclad-gpt-oss-20b}"
JOB_NAME="${3:-ironclad-live-vllm}"
TIMEOUT="${4:-6h}"

IRONCLAD_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [ -f "$IRONCLAD_ROOT/.env" ]; then
  set -a
  source "$IRONCLAD_ROOT/.env"
  set +a
fi

hf jobs run --detach \
  --name "$JOB_NAME" \
  --flavor h200 \
  --timeout "$TIMEOUT" \
  --expose-public 8000 \
  --secrets HF_TOKEN \
  -e HF_HOME=/tmp/hf_cache \
  -e VLLM_ENFORCE_STRICT_TOOL_CALLING=0 \
  -v "$IRONCLAD_ROOT"/ironclad/configs:/configs:ro \
  public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0 -- \
  vllm serve "$MODEL_ID" \
    --served-model-name "$SERVED_NAME" \
    --host 0.0.0.0 --port 8000 \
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
    --chat-template /configs/gpt-oss-harmony-safe.jinja
