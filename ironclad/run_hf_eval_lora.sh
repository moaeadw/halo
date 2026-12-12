#!/usr/bin/env bash
# Merge a PEFT LoRA adapter (e.g. moaead/ironclad-gpt-oss-20b-wc-grpo) onto its BF16 base
# (moaead/ironclad-gpt-oss-20b-sft) locally on H200 NVMe (~15s), then run BOTH:
#   1. Exact 3-seed unseen eval (`eval_wc_grpo_gptoss20b.json`)
#   2. Exact 3-seed fresh seed-9999 eval (`eval_fresh9999_wc.json`)
# using identical Halo vLLM 0.32.0 serving parameters.
set -euo pipefail

BASE_MODEL="$1"
ADAPTER_REPO="$2"
OUT_MAIN="$3"
OUT_FRESH="$4"

IRONCLAD_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [ -f "$IRONCLAD_ROOT/.env" ]; then
  set -a
  source "$IRONCLAD_ROOT/.env"
  set +a
fi

hf jobs run --detach \
  --name "ironclad-eval-${OUT_MAIN}" \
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
mkdir -p /outputs/eval_results /tmp/hf_cache /tmp/wc_merged

echo '=== Applying LoRA adapter deltas in pure torch/safetensors onto BF16 shards ==='
python3 - << 'PYEOF'
import json, os, shutil, torch
from pathlib import Path
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from huggingface_hub import snapshot_download

base_dir = Path(snapshot_download('${BASE_MODEL}', token=os.environ['HF_TOKEN']))
adapt_dir = Path(snapshot_download('${ADAPTER_REPO}', token=os.environ['HF_TOKEN']))
out_dir = Path('/tmp/wc_merged')
out_dir.mkdir(parents=True, exist_ok=True)

cfg = json.loads((adapt_dir / 'adapter_config.json').read_text())
scale = float(cfg['lora_alpha']) / float(cfg['r'])
print(f'LoRA r={cfg[\"r\"]}, alpha={cfg[\"lora_alpha\"]}, scale={scale}')

lora_tensors = load_file(str(adapt_dir / 'adapter_model.safetensors'), device='cuda')
# Group into weight_name -> (A, B)
deltas = {}
for k, v in lora_tensors.items():
    # Format: base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight
    clean = k.replace('base_model.model.', '')
    if '.lora_A.' in clean:
        base_k = clean.split('.lora_A.')[0] + '.weight'
        deltas.setdefault(base_k, {})['A'] = v
    elif '.lora_B.' in clean:
        base_k = clean.split('.lora_B.')[0] + '.weight'
        deltas.setdefault(base_k, {})['B'] = v
print(f'Parsed {len(deltas)} LoRA target weights')

# Copy non-safetensor files (config, tokenizer, index, etc.)
for p in base_dir.iterdir():
    if p.is_file() and not p.name.endswith('.safetensors'):
        shutil.copy(p, out_dir / p.name)
shutil.copy('/code/ironclad/configs/gpt-oss-harmony-safe.jinja', out_dir / 'chat_template.jinja')

merged_count = 0
for sf in sorted(base_dir.glob('*.safetensors')):
    tensors = load_file(str(sf), device='cpu')
    modified = False
    for k in list(tensors.keys()):
        if k in deltas:
            ab = deltas[k]
            # W' = W + scale * (B @ A)
            d = (ab['B'].float() @ ab['A'].float()) * scale
            tensors[k] = (tensors[k].cuda().float() + d).to(torch.bfloat16).cpu()
            merged_count += 1
            modified = True
    if modified:
        save_file(tensors, str(out_dir / sf.name), metadata={'format': 'pt'})
    else:
        os.symlink(sf.resolve(), out_dir / sf.name)

assert merged_count == len(deltas), f'Merged {merged_count}/{len(deltas)} weights!'
print(f'SUCCESS: Merged {merged_count}/{len(deltas)} LoRA tensors into /tmp/wc_merged!')
PYEOF

SERVED='ironclad-eval-model'
vllm serve /tmp/wc_merged \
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

echo '=== Running Main 3-Seed Unseen Eval ==='
python3 /code/ironclad/eval_runner.py \
  --model \"\$SERVED\" \
  --base-url http://127.0.0.1:8000/v1 \
  --eval-data /code/ironclad/data/eval_unseen_v1.jsonl \
  --data-seed 2026 \
  --seeds 42,123,999 \
  --temperature 0.2 \
  --concurrency 16 \
  --out \"/outputs/eval_results/${OUT_MAIN}.json\"

echo '=== Running Fresh Seed-9999 Unseen Eval ==='
python3 /code/ironclad/eval_runner.py \
  --model \"\$SERVED\" \
  --base-url http://127.0.0.1:8000/v1 \
  --eval-data /code/ironclad/data/eval_fresh_seed9999.jsonl \
  --data-seed 9999 \
  --seeds 42,123,999 \
  --temperature 0.2 \
  --concurrency 16 \
  --out \"/outputs/eval_results/${OUT_FRESH}.json\"

kill \$VPID 2>/dev/null || true
echo 'BOTH EVALS COMPLETE!'
"