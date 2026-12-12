#!/usr/bin/env bash
# Stage 2 v3 Offline GRPO on top of uploaded moaead/ironclad-gpt-oss-20b-v3-secopd
# Usage: bash ironclad/run_hf_v3_stage2.sh <CONFIG_YAML> <OUT_DIR_IN_CFG> <TARGET_REPO> <SUFFIX>
set -euo pipefail

CONFIG_YAML="$1"
OUT_DIR_IN_CFG="$2"
TARGET_REPO="$3"
SUFFIX="$4"

IRONCLAD_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [ -f "$IRONCLAD_ROOT/.env" ]; then
  set -a
  source "$IRONCLAD_ROOT/.env"
  set +a
fi

hf jobs run --detach \
  --name "ironclad-v3-s2-${SUFFIX}" \
  --flavor h200 \
  --timeout 1h \
  --secrets HF_TOKEN \
  -e HF_HOME=/tmp/hf_cache \
  -v "$IRONCLAD_ROOT"/ironclad/configs:/workspace/ironclad/configs:ro \
  public.ecr.aws/whitecircle/halo:hopper-1.3.0 -- \
  bash -lc "
set -euo pipefail
cd /workspace
mkdir -p /tmp/hf_cache /tmp/work

python3 - << 'PYEOF'
import json, os, shutil, torch
from pathlib import Path
from safetensors.torch import load_file, save_file
from huggingface_hub import snapshot_download

base_dir = Path(snapshot_download('unsloth/gpt-oss-20b-BF16', token=os.environ['HF_TOKEN']))
adapt_dir = Path(snapshot_download('moaead/ironclad-gpt-oss-20b-v3-secopd', token=os.environ['HF_TOKEN']))
out_dir = Path('/tmp/work/secopd_v3_merged')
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
shutil.copy('/workspace/ironclad/configs/gpt-oss-harmony-safe.jinja', out_dir / 'chat_template.jinja')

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
print(f'Merged {merged} Stage 1 v3 SecOPD tensors into /tmp/work/secopd_v3_merged!')
PYEOF

halo launch grpo/offline '${CONFIG_YAML}' -- --report_to=none

python3 - << 'PYEOF'
import json, os, shutil
from pathlib import Path
from transformers import AutoTokenizer
from huggingface_hub import HfApi

out_root = Path('${OUT_DIR_IN_CFG}')
ckpts = sorted(out_root.glob('checkpoint-*'), key=lambda p: int(p.name.split('-')[-1]))
adapter_dir = ckpts[-1] if ckpts else out_root
assert (adapter_dir / 'adapter_config.json').exists()

stage = Path('/tmp/work/upload_s2_v3')
stage.mkdir(parents=True, exist_ok=True)
for fname in ('adapter_config.json', 'adapter_model.safetensors', 'adapter_model.bin'):
    p = adapter_dir / fname
    if p.exists():
        shutil.copy(p, stage / fname)
acfg = json.loads((stage / 'adapter_config.json').read_text())
acfg['base_model_name_or_path'] = 'moaead/ironclad-gpt-oss-20b-v3-secopd'
(stage / 'adapter_config.json').write_text(json.dumps(acfg, indent=2))

tok = AutoTokenizer.from_pretrained('unsloth/gpt-oss-20b-BF16')
tok.save_pretrained(str(stage))
shutil.copy('/workspace/ironclad/configs/gpt-oss-harmony-safe.jinja', stage / 'chat_template.jinja')

api = HfApi(token=os.environ['HF_TOKEN'])
api.create_repo('${TARGET_REPO}', repo_type='model', private=True, exist_ok=True)
api.upload_folder(folder_path=str(stage), repo_id='${TARGET_REPO}', repo_type='model')
print('DONE STAGE 2 v3 UPLOAD -> ${TARGET_REPO}')
PYEOF
"
