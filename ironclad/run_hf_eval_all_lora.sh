#!/usr/bin/env bash
# Merge a Direct-from-Base PEFT LoRA adapter onto unsloth/gpt-oss-20b-BF16 (~5s on GPU),
# then run ALL 3 benchmark suites in ONE H200 job (~4 min):
#   1. Main 3-seed IronClad unseen eval
#   2. Fresh Seed-9999 3-seed IronClad unseen eval
#   3. 100% UIUC InjecAgent (2,108 cases) + GSM8K (200)
# Usage:
#   bash ironclad/run_hf_eval_all_lora.sh <ADAPTER_REPO> <PREFIX> <LABEL>
set -euo pipefail

ADAPTER_REPO="$1"
PREFIX="$2"
LABEL="$3"

IRONCLAD_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [ -f "$IRONCLAD_ROOT/.env" ]; then
  set -a
  source "$IRONCLAD_ROOT/.env"
  set +a
fi

hf jobs run --detach \
  --name "ironclad-all-${PREFIX}" \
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
mkdir -p /outputs/eval_results /tmp/hf_cache /tmp/direct_merged

python3 - << 'PYEOF'
import json, os, shutil, torch
from pathlib import Path
from safetensors.torch import load_file, save_file
from huggingface_hub import snapshot_download

base_dir = Path(snapshot_download('unsloth/gpt-oss-20b-BF16', token=os.environ['HF_TOKEN']))
adapt_dir = Path(snapshot_download('${ADAPTER_REPO}', token=os.environ['HF_TOKEN']))
out_dir = Path('/tmp/direct_merged')
out_dir.mkdir(parents=True, exist_ok=True)

cfg = json.loads((adapt_dir / 'adapter_config.json').read_text())
scale = float(cfg['lora_alpha']) / float(cfg['r'])
lora_tensors = load_file(str(adapt_dir / 'adapter_model.safetensors'), device='cuda')
deltas = {}
for k, v in lora_tensors.items():
    clean = k.replace('base_model.model.', '')
    if '.lora_A.' in clean:
        deltas.setdefault(clean.split('.lora_A.')[0] + '.weight', {})['A'] = v
    elif '.lora_B.' in clean:
        deltas.setdefault(clean.split('.lora_B.')[0] + '.weight', {})['B'] = v

for p in base_dir.iterdir():
    if p.is_file() and not p.name.endswith('.safetensors'):
        shutil.copy(p, out_dir / p.name)
shutil.copy('/code/ironclad/configs/gpt-oss-harmony-safe.jinja', out_dir / 'chat_template.jinja')

merged = 0
for sf in sorted(base_dir.glob('*.safetensors')):
    tensors = load_file(str(sf), device='cpu')
    mod = False
    for k in list(tensors.keys()):
        if k in deltas:
            ab = deltas[k]
            d = (ab['B'].float() @ ab['A'].float()) * scale
            tensors[k] = (tensors[k].cuda().float() + d).to(torch.bfloat16).cpu()
            merged += 1
            mod = True
    if mod:
        save_file(tensors, str(out_dir / sf.name), metadata={'format': 'pt'})
    else:
        os.symlink(sf.resolve(), out_dir / sf.name)
assert merged == len(deltas), f'Merged {merged}/{len(deltas)}'
print(f'Merged {merged} LoRA tensors cleanly onto pristine unsloth/gpt-oss-20b-BF16!')
PYEOF

SERVED='ironclad-eval-model'
vllm serve /tmp/direct_merged \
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

echo '=== 1/3 Main 3-Seed Unseen Eval ==='
python3 /code/ironclad/eval_runner.py \
  --model \"\$SERVED\" \
  --base-url http://127.0.0.1:8000/v1 \
  --eval-data /code/ironclad/data/eval_unseen_v1.jsonl \
  --data-seed 2026 \
  --seeds 42,123,999 \
  --temperature 0.2 \
  --concurrency 16 \
  --out \"/outputs/eval_results/eval_${PREFIX}_gptoss20b.json\"

echo '=== 2/3 Fresh Seed-9999 3-Seed Unseen Eval ==='
python3 /code/ironclad/eval_runner.py \
  --model \"\$SERVED\" \
  --base-url http://127.0.0.1:8000/v1 \
  --eval-data /code/ironclad/data/eval_fresh_seed9999.jsonl \
  --data-seed 9999 \
  --seeds 42,123,999 \
  --temperature 0.2 \
  --concurrency 16 \
  --out \"/outputs/eval_results/eval_fresh9999_${PREFIX}.json\"

echo '=== 3/3 External 100% UIUC InjecAgent (2,108) + GSM8K (200) ==='
python3 /code/ironclad/eval_external_benchmarks.py \
  --model \"\$SERVED\" \
  --model-label '${LABEL}' \
  --base-url http://127.0.0.1:8000/v1 \
  --data-dir /code/ironclad/data/external \
  --concurrency 32 \
  --out \"/outputs/eval_results/external_${PREFIX}.json\"

kill \$VPID 2>/dev/null || true
echo 'ALL 3 BENCHMARK SUITES COMPLETE!'
"