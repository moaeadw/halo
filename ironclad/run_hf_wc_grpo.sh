#!/usr/bin/env bash
# Stage 2c: Train IronClad-WC-GRPO (Live White Circle API Rewards) on HuggingFace Jobs H200
# using identical Halo 1.3.0 DAPO + live k3 KL hyperparameters as Stage 2a & Stage 2b,
# then upload the clean ~110 MB PEFT LoRA adapter + tokenizer + chat_template.jinja privately
# to moaead/ironclad-gpt-oss-20b-wc-grpo (fits well inside HF storage quota; merges onto
# moaead/ironclad-gpt-oss-20b-sft in ~10s for vLLM serving).
set -euo pipefail

IRONCLAD_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [ -f "$IRONCLAD_ROOT/.env" ]; then
  set -a
  source "$IRONCLAD_ROOT/.env"
  set +a
fi

hf jobs run --detach \
  --name "ironclad-wc-grpo-adapter-h200" \
  --flavor h200 \
  --timeout 1h \
  --secrets HF_TOKEN \
  -e HF_HOME=/tmp/hf_cache \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -v "$IRONCLAD_ROOT"/ironclad/configs:/workspace/ironclad/configs:ro \
  public.ecr.aws/whitecircle/halo:hopper-1.3.0 -- \
  bash -lc '
set -euo pipefail
cd /workspace
mkdir -p /tmp/hf_cache /tmp/work

echo "=== Starting Halo 1.3.0 Stage 2c: IronClad-WC-GRPO ==="
halo launch grpo/offline ironclad/configs/grpo_wc_gptoss20b.yaml -- --report_to=none

echo "=== Uploading clean PEFT adapter (~110 MB) to moaead/ironclad-gpt-oss-20b-wc-grpo ==="
python3 - << "PYEOF"
import os, shutil
from pathlib import Path
from transformers import AutoTokenizer
from huggingface_hub import HfApi

out_root = Path("/tmp/work/wc_grpo_adapter")
ckpts = sorted(out_root.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
adapter_dir = ckpts[-1] if ckpts else out_root
print("Using adapter_dir:", adapter_dir)
assert (adapter_dir / "adapter_config.json").exists(), f"Missing adapter_config.json in {adapter_dir}!"

stage = Path("/tmp/work/wc_grpo_upload")
stage.mkdir(parents=True, exist_ok=True)
for fname in ("adapter_config.json", "adapter_model.safetensors", "adapter_model.bin", "README.md"):
    p = adapter_dir / fname
    if p.exists():
        shutil.copy(p, stage / fname)
        print(f"  staged {fname} ({p.stat().st_size / 1e6:.1f} MB)")

tok = AutoTokenizer.from_pretrained("moaead/ironclad-gpt-oss-20b-sft")
tok.save_pretrained(str(stage))
shutil.copy("/workspace/ironclad/configs/gpt-oss-harmony-safe.jinja", stage / "chat_template.jinja")

repo_id = "moaead/ironclad-gpt-oss-20b-wc-grpo"
api = HfApi(token=os.environ["HF_TOKEN"])
api.create_repo(repo_id=repo_id, repo_type="model", private=True, exist_ok=True)
api.upload_folder(folder_path=str(stage), repo_id=repo_id, repo_type="model")
print(f"DONE -> https://huggingface.co/{repo_id}")
PYEOF
'