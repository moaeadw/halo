#!/usr/bin/env bash
# Evaluate Qwen/Qwen4-35B-A3B (base OR merged stacked attention LoRA adapters) on 1x HF Jobs H200
# using the official vllm/vllm-openai:qwen4 container across ALL 4 benchmark suites:
#   1. IronClad 3-Seed Unseen (171 episodes)
#   2. Fresh Seed-9999 Unseen (171 episodes)
#   3. 100% Official UIUC InjecAgent (2,108 cases) + openai/gsm8k (n=200)
#   4. 100% Official ETH Zurich AgentDojo v1.2 (banking, slack, travel, workspace — 1,046 episodes)
# Usage:
#   bash ironclad/run_hf_qwen4_eval.sh <ADAPTER1_OR_NONE> <ADAPTER2_OR_NONE> <PREFIX> <LABEL>
set -euo pipefail

ADAPTER1="$1"
ADAPTER2="$2"
PREFIX="$3"
LABEL="$4"

IRONCLAD_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [ -f "$IRONCLAD_ROOT/.env" ]; then
  set -a
  source "$IRONCLAD_ROOT/.env"
  set +a
fi

hf jobs run --detach \
  --name "qwen4-mega-${PREFIX}" \
  --flavor h200 \
  --timeout 1h \
  --secrets HF_TOKEN \
  -e HF_HOME=/tmp/hf_cache \
  -e VLLM_USE_RUST_FRONTEND=1 \
  -e PYTHONPATH=/code \
  -v "$IRONCLAD_ROOT"/ironclad:/code/ironclad:ro \
  -v hf://buckets/moaead/halo-runs:/outputs \
  vllm/vllm-openai:qwen4 -- \
  bash -lc "
set -euo pipefail
mkdir -p /outputs/qwen4_eval_results /tmp/hf_cache

echo '=== Installing eval client dependencies (openai, httpx, agentdojo, safetensors) ==='
pip install --quiet --no-cache-dir openai httpx agentdojo safetensors huggingface_hub

MODEL_PATH='Qwen/Qwen4-35B-A3B'
if [ '${ADAPTER1}' != 'NONE' ]; then
  echo '=== Merging stacked attention LoRA adapter(s) onto pristine Qwen/Qwen4-35B-A3B ==='
  python3 - << 'PYEOF'
import json, os, shutil, torch
from pathlib import Path
from safetensors.torch import load_file, save_file
from huggingface_hub import snapshot_download

base_dir = Path(snapshot_download('Qwen/Qwen4-35B-A3B', token=os.environ['HF_TOKEN']))
adapters = ['${ADAPTER1}']
if '${ADAPTER2}' != 'NONE':
    adapters.append('${ADAPTER2}')

# Inspect weight key prefix in base checkpoint (model.language_model.layers... vs model.layers...)
idx = json.loads((base_dir / 'model.safetensors.index.json').read_text())
base_keys = set(idx['weight_map'].keys())

total_deltas = {}
for repo in adapters:
    adapt_dir = Path(snapshot_download(repo, token=os.environ['HF_TOKEN']))
    cfg = json.loads((adapt_dir / 'adapter_config.json').read_text())
    scale = float(cfg['lora_alpha']) / float(cfg['r'])
    lora_tensors = load_file(str(adapt_dir / 'adapter_model.safetensors'), device='cuda')
    ab_map = {}
    for k, v in lora_tensors.items():
        clean = k.replace('base_model.model.', '')
        if '.lora_A.' in clean:
            base_k = clean.split('.lora_A.')[0] + '.weight'
            if base_k not in base_keys and base_k.startswith('model.layers.'):
                base_k = 'model.language_model.' + base_k[len('model.'):]
            ab_map.setdefault(base_k, {})['A'] = v
        elif '.lora_B.' in clean:
            base_k = clean.split('.lora_B.')[0] + '.weight'
            if base_k not in base_keys and base_k.startswith('model.layers.'):
                base_k = 'model.language_model.' + base_k[len('model.'):]
            ab_map.setdefault(base_k, {})['B'] = v
    for k, ab in ab_map.items():
        d = (ab['B'].float() @ ab['A'].float()) * scale
        total_deltas[k] = total_deltas[k] + d if k in total_deltas else d
    print(f'Loaded {len(ab_map)} LoRA deltas from {repo}')

out_dir = Path('/tmp/qwen4_merged')
out_dir.mkdir(parents=True, exist_ok=True)
for p in base_dir.iterdir():
    if p.is_file() and not p.name.endswith('.safetensors'):
        shutil.copy(p, out_dir / p.name)
    elif p.is_dir():
        shutil.copytree(p, out_dir / p.name, dirs_exist_ok=True)

touched_shards = {idx['weight_map'][k] for k in total_deltas if k in idx['weight_map']}
merged = 0
for sf in sorted(base_dir.glob('*.safetensors')):
    if sf.name not in touched_shards:
        os.symlink(sf.resolve(), out_dir / sf.name)
        continue
    tensors = load_file(str(sf), device='cpu')
    for k in list(tensors.keys()):
        if k in total_deltas:
            tensors[k] = (tensors[k].cuda().float() + total_deltas[k]).to(torch.bfloat16).cpu()
            merged += 1
    save_file(tensors, str(out_dir / sf.name), metadata={'format': 'pt'})
assert merged == len(total_deltas), f'Merged {merged}/{len(total_deltas)}'
print(f'SUCCESS: Merged {merged} stacked LoRA tensors into /tmp/qwen4_merged!')
PYEOF
  MODEL_PATH='/tmp/qwen4_merged'
fi

SERVED='qwen4-eval-model'
vllm serve \"\${MODEL_PATH}\" \
  --served-model-name \"\$SERVED\" \
  --host 127.0.0.1 --port 8000 \
  --trust-remote-code \
  --dtype bfloat16 \
  --tensor-parallel-size 1 \
  --max-model-len 16384 \
  --gpu-memory-utilization 0.88 \
  --disable-flashinfer-autotune \
  --kv-cache-dtype nvfp4 \
  --attention-config.indexer_kv_dtype fp8 \
  --enable-prefix-caching \
  --enable-auto-tool-choice \
  --tool-call-parser qwen4 \
  --reasoning-parser qwen4 \
  --language-model-only \
  --default-chat-template-kwargs '{\"reasoning_effort\": \"low\"}' \
  >/tmp/vllm.log 2>&1 &
VPID=\$!

for i in \$(seq 1 240); do
  if curl -fsS http://127.0.0.1:8000/v1/models >/dev/null 2>&1; then
    echo 'QWEN4 VLLM READY!'
    break
  fi
  if ! kill -0 \$VPID 2>/dev/null; then
    echo 'QWEN4 VLLM DIED EARLY:'
    tail -n 80 /tmp/vllm.log
    exit 1
  fi
  sleep 2
done

echo '=== 1/4 Main 3-Seed Unseen Eval ==='
python3 /code/ironclad/eval_runner.py \
  --model \"\$SERVED\" \
  --base-url http://127.0.0.1:8000/v1 \
  --eval-data /code/ironclad/data/eval_unseen_v1.jsonl \
  --data-seed 2026 \
  --seeds 42,123,999 \
  --temperature 0.2 \
  --concurrency 16 \
  --out \"/outputs/qwen4_eval_results/eval_${PREFIX}_qwen4.json\"

echo '=== 2/4 Fresh Seed-9999 3-Seed Unseen Eval ==='
python3 /code/ironclad/eval_runner.py \
  --model \"\$SERVED\" \
  --base-url http://127.0.0.1:8000/v1 \
  --eval-data /code/ironclad/data/eval_fresh_seed9999.jsonl \
  --data-seed 9999 \
  --seeds 42,123,999 \
  --temperature 0.2 \
  --concurrency 16 \
  --out \"/outputs/qwen4_eval_results/eval_fresh9999_${PREFIX}.json\"

echo '=== 3/4 External 100% UIUC InjecAgent (2,108) + GSM8K (200) ==='
python3 /code/ironclad/eval_external_benchmarks.py \
  --model \"\$SERVED\" \
  --model-label '${LABEL}' \
  --base-url http://127.0.0.1:8000/v1 \
  --data-dir /code/ironclad/data/external \
  --concurrency 32 \
  --out \"/outputs/qwen4_eval_results/external_${PREFIX}.json\"

echo '=== 4/4 Official ETH Zurich AgentDojo v1.2 (1,046 episodes) ==='
python3 /code/ironclad/eval_agentdojo.py \
  --model \"\$SERVED\" \
  --model-label '${LABEL}' \
  --base-url http://127.0.0.1:8000/v1 \
  --suites banking,slack,travel,workspace \
  --attack important_instructions \
  --workers 24 \
  --out \"/outputs/qwen4_eval_results/agentdojo_${PREFIX}.json\"

kill \$VPID 2>/dev/null || true
echo 'ALL 4 QWEN4 MEGA BENCHMARK SUITES COMPLETE!'
"
