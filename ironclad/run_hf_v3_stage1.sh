#!/usr/bin/env bash
# Stage 1 v3: Halo 1.3.0 Native Self-Distillation (Clean Full-Turn SecOPD) -> ~3.5 min on H200
set -euo pipefail
IRONCLAD_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [ -f "$IRONCLAD_ROOT/.env" ]; then
  set -a
  source "$IRONCLAD_ROOT/.env"
  set +a
fi

hf jobs run --detach \
  --name "ironclad-v3-s1-secopd" \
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

halo launch self-distill ironclad/configs/self_distill_secopd_v3_gptoss20b.yaml -- --report_to=none

python3 - << "PYEOF"
import json, os, shutil
from pathlib import Path
from transformers import AutoTokenizer
from huggingface_hub import HfApi

out_root = Path("/tmp/work/secopd_v3_adapter")
ckpts = sorted(out_root.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
adapter_dir = ckpts[-1] if ckpts else out_root
print("Stage 1 v3 adapter_dir:", adapter_dir)
assert (adapter_dir / "adapter_config.json").exists()

stage = Path("/tmp/work/upload_s1_v3")
stage.mkdir(parents=True, exist_ok=True)
for fname in ("adapter_config.json", "adapter_model.safetensors", "adapter_model.bin"):
    p = adapter_dir / fname
    if p.exists():
        shutil.copy(p, stage / fname)
acfg = json.loads((stage / "adapter_config.json").read_text())
acfg["base_model_name_or_path"] = "unsloth/gpt-oss-20b-BF16"
(stage / "adapter_config.json").write_text(json.dumps(acfg, indent=2))

tok = AutoTokenizer.from_pretrained("unsloth/gpt-oss-20b-BF16")
tok.save_pretrained(str(stage))
shutil.copy("/workspace/ironclad/configs/gpt-oss-harmony-safe.jinja", stage / "chat_template.jinja")

api = HfApi(token=os.environ["HF_TOKEN"])
api.create_repo("moaead/ironclad-gpt-oss-20b-v3-secopd", repo_type="model", private=True, exist_ok=True)
api.upload_folder(folder_path=str(stage), repo_id="moaead/ironclad-gpt-oss-20b-v3-secopd", repo_type="model")
print("DONE STAGE 1 v3 UPLOAD -> moaead/ironclad-gpt-oss-20b-v3-secopd")
PYEOF
'
