#!/usr/bin/env bash
# Merge 1 or 2 stacked 63.7 MB attention PEFT LoRA adapters onto pristine unsloth/gpt-oss-20b-BF16
# into a standalone drop-in 9-shard BF16 checkpoint, upload to moaead/ironclad-gpt-oss-20b (private),
# and call super_squash_history() so net HF storage stays flat (+0 GB)!
# Usage:
#   bash ironclad/promote_champion_bf16.sh <ADAPTER1_REPO> <ADAPTER2_OR_NONE>
set -euo pipefail

ADAPTER1="$1"
ADAPTER2="$2"

IRONCLAD_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [ -f "$IRONCLAD_ROOT/.env" ]; then
  set -a
  source "$IRONCLAD_ROOT/.env"
  set +a
fi

hf jobs run --detach \
  --name "ironclad-promote-champion-bf16" \
  --flavor h200 \
  --timeout 1h \
  --secrets HF_TOKEN \
  -e HF_HOME=/tmp/hf_cache \
  -v "$IRONCLAD_ROOT"/ironclad/configs:/code/configs:ro \
  public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0 -- \
  bash -lc "
set -euo pipefail
mkdir -p /tmp/hf_cache /tmp/champion_bf16

python3 - << 'PYEOF'
import json, os, shutil, torch
from pathlib import Path
from safetensors.torch import load_file, save_file
from huggingface_hub import HfApi, snapshot_download

token = os.environ['HF_TOKEN']
base_dir = Path(snapshot_download('unsloth/gpt-oss-20b-BF16', token=token))
adapters = ['${ADAPTER1}']
if '${ADAPTER2}' != 'NONE':
    adapters.append('${ADAPTER2}')

total_deltas = {}
for repo in adapters:
    adapt_dir = Path(snapshot_download(repo, token=token))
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
    print(f'Loaded {len(ab_map)} attention LoRA deltas from {repo}')

out_dir = Path('/tmp/champion_bf16')
out_dir.mkdir(parents=True, exist_ok=True)
for p in base_dir.iterdir():
    if p.is_file() and not p.name.endswith('.safetensors') and p.name != 'README.md':
        shutil.copy(p, out_dir / p.name)
shutil.copy('/code/configs/gpt-oss-harmony-safe.jinja', out_dir / 'chat_template.jinja')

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
        shutil.copy(sf.resolve(), out_dir / sf.name)

assert merged == len(total_deltas), f'Merged {merged}/{len(total_deltas)}'
print(f'Merged {merged} stacked LoRA tensors into standalone BF16 checkpoint at {out_dir}')

api = HfApi(token=token)
api.create_repo('moaead/ironclad-gpt-oss-20b', repo_type='model', private=True, exist_ok=True)
api.upload_folder(
    folder_path=str(out_dir),
    repo_id='moaead/ironclad-gpt-oss-20b',
    repo_type='model',
    commit_message=f'Promote IronClad champion BF16 ({adapters})',
)
api.super_squash_history(
    repo_id='moaead/ironclad-gpt-oss-20b',
    repo_type='model',
    commit_message='Squash history to final promoted IronClad BF16 champion',
)
print('PROMOTED & SQUASHED -> moaead/ironclad-gpt-oss-20b (net +0 GB storage!)')
PYEOF
"
