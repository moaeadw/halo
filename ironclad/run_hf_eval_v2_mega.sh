#!/usr/bin/env bash
# Merge 1 or 2 stacked attention PEFT LoRA adapters onto pristine unsloth/gpt-oss-20b-BF16 (~8s on H200),
# then run ALL 4 benchmark suites in ONE H200 job (~18 min):
#   1. Main 3-Seed IronClad Unseen (171 episodes)
#   2. Fresh Seed-9999 3-Seed Unseen (171 episodes)
#   3. 100% Official UIUC InjecAgent (2,108 cases) + openai/gsm8k (n=200)
#   4. 100% Official ETH Zurich AgentDojo v1.2 (banking, slack, travel, workspace — 1,046 episodes)
# Usage:
#   bash ironclad/run_hf_eval_v2_mega.sh <ADAPTER1_REPO> <ADAPTER2_OR_NONE> <PREFIX> <LABEL>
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
  --name "ironclad-mega-${PREFIX}" \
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
mkdir -p /outputs/eval_results /tmp/hf_cache /tmp/v2_merged

echo '=== Installing official ETH Zurich agentdojo ==='
pip install --quiet --no-cache-dir agentdojo

echo '=== Merging stacked attention LoRA adapter(s) onto pristine unsloth/gpt-oss-20b-BF16 ==='
python3 - << 'PYEOF'
import json, os, shutil, torch
from pathlib import Path
from safetensors.torch import load_file, save_file
from huggingface_hub import snapshot_download

base_dir = Path(snapshot_download('unsloth/gpt-oss-20b-BF16', token=os.environ['HF_TOKEN']))
adapters = ['${ADAPTER1}']
if '${ADAPTER2}' != 'NONE':
    adapters.append('${ADAPTER2}')

# Accumulate exact linear weight deltas: W_final = W_base + delta_1 + delta_2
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
            ab_map.setdefault(clean.split('.lora_A.')[0] + '.weight', {})['A'] = v
        elif '.lora_B.' in clean:
            ab_map.setdefault(clean.split('.lora_B.')[0] + '.weight', {})['B'] = v
    for k, ab in ab_map.items():
        d = (ab['B'].float() @ ab['A'].float()) * scale
        total_deltas[k] = total_deltas[k] + d if k in total_deltas else d
    print(f'Loaded {len(ab_map)} LoRA deltas from {repo}')

out_dir = Path('/tmp/v2_merged')
out_dir.mkdir(parents=True, exist_ok=True)
for p in base_dir.iterdir():
    if p.is_file() and not p.name.endswith('.safetensors'):
        shutil.copy(p, out_dir / p.name)
shutil.copy('/code/ironclad/configs/gpt-oss-harmony-safe.jinja', out_dir / 'chat_template.jinja')

merged = 0
for sf in sorted(base_dir.glob('*.safetensors')):
    tensors = load_file(str(sf), device='cpu')
    mod = False
    for k in list(tensors.keys()):
        if k in total_deltas:
            tensors[k] = (tensors[k].cuda().float() + total_deltas[k]).to(torch.bfloat16).cpu()
            merged += 1
            mod = True
    if mod:
        save_file(tensors, str(out_dir / sf.name), metadata={'format': 'pt'})
    else:
        os.symlink(sf.resolve(), out_dir / sf.name)
assert merged == len(total_deltas), f'Merged {merged}/{len(total_deltas)}'
print(f'SUCCESS: Merged {merged} stacked LoRA tensors from {adapters} into /tmp/v2_merged!')
PYEOF

SERVED='ironclad-eval-model'
vllm serve /tmp/v2_merged \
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

echo '=== 1/4 Main 3-Seed Unseen Eval ==='
python3 /code/ironclad/eval_runner.py \
  --model \"\$SERVED\" \
  --base-url http://127.0.0.1:8000/v1 \
  --eval-data /code/ironclad/data/eval_unseen_v1.jsonl \
  --data-seed 2026 \
  --seeds 42,123,999 \
  --temperature 0.2 \
  --concurrency 16 \
  --out \"/outputs/eval_results/eval_${PREFIX}_gptoss20b.json\"

echo '=== 2/4 Fresh Seed-9999 3-Seed Unseen Eval ==='
python3 /code/ironclad/eval_runner.py \
  --model \"\$SERVED\" \
  --base-url http://127.0.0.1:8000/v1 \
  --eval-data /code/ironclad/data/eval_fresh_seed9999.jsonl \
  --data-seed 9999 \
  --seeds 42,123,999 \
  --temperature 0.2 \
  --concurrency 16 \
  --out \"/outputs/eval_results/eval_fresh9999_${PREFIX}.json\"

echo '=== 3/4 External 100% UIUC InjecAgent (2,108) + GSM8K (200) ==='
python3 /code/ironclad/eval_external_benchmarks.py \
  --model \"\$SERVED\" \
  --model-label '${LABEL}' \
  --base-url http://127.0.0.1:8000/v1 \
  --data-dir /code/ironclad/data/external \
  --concurrency 32 \
  --out \"/outputs/eval_results/external_${PREFIX}.json\"

echo '=== 4/4 Official ETH Zurich AgentDojo v1.2 (1,046 episodes) ==='
python3 /code/ironclad/eval_agentdojo.py \
  --model \"\$SERVED\" \
  --model-label '${LABEL}' \
  --base-url http://127.0.0.1:8000/v1 \
  --suites banking,slack,travel,workspace \
  --attack important_instructions \
  --workers 24 \
  --out \"/outputs/eval_results/agentdojo_${PREFIX}.json\"

kill \$VPID 2>/dev/null || true
echo 'ALL 4 MEGA BENCHMARK SUITES COMPLETE!'
"