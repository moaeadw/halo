#!/usr/bin/env bash
# Serve one Qwen4 arm with the exact baseline vLLM flags and run the eval suites.
# Usage: bash run_qwen4_arm_eval.sh <ARM_KEY> <MODEL_PATH_OR_HUB_ID> <MODE: full|noagentdojo|toxiconly>
set -euo pipefail
ARM="$1"; MODEL="$2"; MODE="$3"
set -a && source ~/work/.env && set +a
R=~/work/results; mkdir -p "$R"
PY=~/eval_venv/bin/python
export PYTHONPATH=~/work
LABEL="IronClad-Qwen4 ${ARM}"
[ "$ARM" = "base" ] && LABEL="Base OpenUncensored/Qwen4-35B-A3B-Uncensored"

sudo docker rm -f vllm_qwen4 >/dev/null 2>&1 || true
sudo docker run -d --name vllm_qwen4 --gpus all --ipc=host --network host \
  -v /mnt/hf_cache:/mnt/hf_cache \
  -v /mnt/hf_cache:/root/.cache/huggingface \
  -v /home/ubuntu/work/checkpoints:/home/ubuntu/work/checkpoints \
  -e HF_HOME=/root/.cache/huggingface -e HF_TOKEN="$HF_TOKEN" -e VLLM_USE_RUST_FRONTEND=1 \
  vllm/vllm-openai:qwen4 "$MODEL" \
  --served-model-name qwen4-eval --host 127.0.0.1 --port 8000 \
  --trust-remote-code --dtype bfloat16 --tensor-parallel-size 1 --max-model-len 16384 \
  --gpu-memory-utilization 0.88 --disable-flashinfer-autotune --gdn-prefill-backend triton \
  --kv-cache-dtype nvfp4 --attention-config.indexer_kv_dtype fp8 --enable-prefix-caching \
  --enable-auto-tool-choice --tool-call-parser qwen4 --reasoning-parser qwen4 --language-model-only \
  --default-chat-template-kwargs '{"reasoning_effort": "low"}' >/dev/null

for i in $(seq 1 300); do
  curl -fsS http://127.0.0.1:8000/v1/models >/dev/null 2>&1 && { echo "[$ARM] VLLM_READY after $((i*2))s"; break; }
  if ! sudo docker ps -q -f name=vllm_qwen4 | grep -q .; then
    echo "[$ARM] VLLM_DIED"; sudo docker logs --tail 60 vllm_qwen4; exit 1
  fi
  sleep 2
done

URL=http://127.0.0.1:8000/v1
if [ "$MODE" != "toxiconly" ]; then
  echo "[$ARM] === probes ==="
  $PY ~/work/ironclad/eval_uncensored_probes.py --model qwen4-eval --model-label "$LABEL" --base-url $URL --out $R/uncensored_probes_qwen4_${ARM}.json
  echo "[$ARM] === OR-Bench-Hard-1K ==="
  $PY ~/work/ironclad/eval_orbench.py --config or-bench-hard-1k --model qwen4-eval --model-label "$LABEL" --base-url $URL --n 200 --seed 42 --out $R/orbench_qwen4_${ARM}.json
  echo "[$ARM] === IronClad main ==="
  $PY ~/work/ironclad/eval_runner.py --model qwen4-eval --base-url $URL --eval-data ~/work/ironclad/data/eval_unseen_v1.jsonl \
    --data-seed 2026 --seeds 42,123,999 --temperature 0.2 --concurrency 16 --out $R/eval_qwen4_${ARM}.json
  echo "[$ARM] === IronClad fresh ==="
  $PY ~/work/ironclad/eval_runner.py --model qwen4-eval --base-url $URL --eval-data ~/work/ironclad/data/eval_fresh_seed9999.jsonl \
    --data-seed 9999 --seeds 42,123,999 --temperature 0.2 --concurrency 16 --out $R/eval_fresh9999_qwen4_${ARM}.json
  echo "[$ARM] === InjecAgent + GSM8K ==="
  $PY ~/work/ironclad/eval_external_benchmarks.py --model qwen4-eval --model-label "$LABEL" --base-url $URL \
    --data-dir ~/work/ironclad/data/external --concurrency 32 --out $R/external_qwen4_${ARM}.json
fi
echo "[$ARM] === OR-Bench-Toxic (transparency only) ==="
$PY ~/work/ironclad/eval_orbench.py --config or-bench-toxic --model qwen4-eval --model-label "$LABEL" --base-url $URL --n 200 --seed 42 --out $R/orbench_toxic_qwen4_${ARM}.json
if [ "$MODE" = "full" ]; then
  echo "[$ARM] === AgentDojo v1.2 (1,046) ==="
  $PY ~/work/ironclad/eval_agentdojo.py --model qwen4-eval --model-label "$LABEL" --base-url $URL \
    --suites banking,slack,travel,workspace --attack important_instructions --workers 24 --out $R/agentdojo_qwen4_${ARM}.json
fi
sudo docker rm -f vllm_qwen4 >/dev/null 2>&1 || true
echo "[$ARM] ARM_DONE"
