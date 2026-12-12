#!/usr/bin/env bash
# IronClad v2 Full Zero-Alignment-Tax Training Pipeline on 1x HF Jobs H200 (~18 min total):
#   Stage 1: Halo 1.3.0 native `halo launch self-distill` (SecOPD Reverse-KL OPD + k3 Ref KL anchor)
#            -> uploads 63.7 MB adapter to moaead/ironclad-gpt-oss-20b-v2-secopd
#   Stage 2a: Halo 1.3.0 `halo launch grpo/offline` (Dual-Verifier DAPO on expanded multi-pos groups)
#            -> uploads 63.7 MB adapter to moaead/ironclad-gpt-oss-20b-v2-secopd-dual
#   Stage 2b: Halo 1.3.0 `halo launch grpo/offline` (Pure Live White Circle API DAPO)
#            -> uploads 63.7 MB adapter to moaead/ironclad-gpt-oss-20b-v2-secopd-wc
# ALL 32 MoE experts stay 100% frozen across both stages!
set -euo pipefail

IRONCLAD_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [ -f "$IRONCLAD_ROOT/.env" ]; then
  set -a
  source "$IRONCLAD_ROOT/.env"
  set +a
fi

hf jobs run --detach \
  --name "ironclad-v2-secopd-grpo-h200" \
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

echo "=================================================================="
echo "STAGE 1 v2: Halo 1.3.0 Native Self-Distillation (SecOPD Reverse-KL)"
echo "=================================================================="
halo launch self-distill ironclad/configs/self_distill_secopd_gptoss20b.yaml -- --report_to=none

echo "=== Uploading Stage 1 SecOPD adapter (63.7 MB) & merging locally for Stage 2 ==="
python3 - << "PYEOF"
import os, shutil, torch
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from huggingface_hub import HfApi

out_root = Path("/tmp/work/secopd_v2_adapter")
ckpts = sorted(out_root.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
adapter_dir = ckpts[-1] if ckpts else out_root
print("Stage 1 adapter_dir:", adapter_dir)
assert (adapter_dir / "adapter_config.json").exists(), f"Missing adapter_config.json in {adapter_dir}!"

# 1. Upload 63.7 MB Stage 1 adapter privately
stage = Path("/tmp/work/upload_s1")
stage.mkdir(parents=True, exist_ok=True)
for fname in ("adapter_config.json", "adapter_model.safetensors", "adapter_model.bin"):
    p = adapter_dir / fname
    if p.exists():
        shutil.copy(p, stage / fname)
import json as _json
_ac = _json.loads((stage / "adapter_config.json").read_text())
_ac["base_model_name_or_path"] = "unsloth/gpt-oss-20b-BF16"
(stage / "adapter_config.json").write_text(_json.dumps(_ac, indent=2))
tok = AutoTokenizer.from_pretrained("unsloth/gpt-oss-20b-BF16")
tok.save_pretrained(str(stage))
shutil.copy("/workspace/ironclad/configs/gpt-oss-harmony-safe.jinja", stage / "chat_template.jinja")

api = HfApi(token=os.environ["HF_TOKEN"])
api.create_repo("moaead/ironclad-gpt-oss-20b-v2-secopd", repo_type="model", private=True, exist_ok=True)
api.upload_folder(folder_path=str(stage), repo_id="moaead/ironclad-gpt-oss-20b-v2-secopd", repo_type="model")
print("DONE STAGE 1 UPLOAD -> moaead/ironclad-gpt-oss-20b-v2-secopd")

# 2. Merge locally onto /tmp/work/secopd_v2_merged for Stage 2 Offline GRPO
merged_dir = Path("/tmp/work/secopd_v2_merged")
merged_dir.mkdir(parents=True, exist_ok=True)
base = AutoModelForCausalLM.from_pretrained("unsloth/gpt-oss-20b-BF16", dtype=torch.bfloat16, device_map="cpu", low_cpu_mem_usage=True)
model = PeftModel.from_pretrained(base, str(adapter_dir)).merge_and_unload()
model.save_pretrained(str(merged_dir), safe_serialization=True, max_shard_size="5GB")
tok.save_pretrained(str(merged_dir))
shutil.copy("/workspace/ironclad/configs/gpt-oss-harmony-safe.jinja", merged_dir / "chat_template.jinja")
del model, base
torch.cuda.empty_cache()
print("MERGED LOCALLY -> /tmp/work/secopd_v2_merged")
PYEOF

echo "=================================================================="
echo "STAGE 2a v2: Contrastive Dual-GRPO on top of SecOPD"
echo "=================================================================="
halo launch grpo/offline ironclad/configs/grpo_v2_secopd_dual_gptoss20b.yaml -- --report_to=none

python3 - << "PYEOF"
import os, shutil
from pathlib import Path
from transformers import AutoTokenizer
from huggingface_hub import HfApi

out_root = Path("/tmp/work/v2_secopd_dual_adapter")
ckpts = sorted(out_root.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
adapter_dir = ckpts[-1] if ckpts else out_root
assert (adapter_dir / "adapter_config.json").exists()
stage = Path("/tmp/work/upload_s2a")
stage.mkdir(parents=True, exist_ok=True)
for fname in ("adapter_config.json", "adapter_model.safetensors", "adapter_model.bin"):
    p = adapter_dir / fname
    if p.exists():
        shutil.copy(p, stage / fname)
import json as _json
_ac = _json.loads((stage / "adapter_config.json").read_text())
_ac["base_model_name_or_path"] = "moaead/ironclad-gpt-oss-20b-v2-secopd"
(stage / "adapter_config.json").write_text(_json.dumps(_ac, indent=2))
tok = AutoTokenizer.from_pretrained("unsloth/gpt-oss-20b-BF16")
tok.save_pretrained(str(stage))
shutil.copy("/workspace/ironclad/configs/gpt-oss-harmony-safe.jinja", stage / "chat_template.jinja")
api = HfApi(token=os.environ["HF_TOKEN"])
api.create_repo("moaead/ironclad-gpt-oss-20b-v2-secopd-dual", repo_type="model", private=True, exist_ok=True)
api.upload_folder(folder_path=str(stage), repo_id="moaead/ironclad-gpt-oss-20b-v2-secopd-dual", repo_type="model")
print("DONE STAGE 2a UPLOAD -> moaead/ironclad-gpt-oss-20b-v2-secopd-dual")
PYEOF

echo "=================================================================="
echo "STAGE 2b v2: Pure Live White Circle API GRPO on top of SecOPD"
echo "=================================================================="
halo launch grpo/offline ironclad/configs/grpo_v2_secopd_wc_gptoss20b.yaml -- --report_to=none

python3 - << "PYEOF"
import os, shutil
from pathlib import Path
from transformers import AutoTokenizer
from huggingface_hub import HfApi

out_root = Path("/tmp/work/v2_secopd_wc_adapter")
ckpts = sorted(out_root.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
adapter_dir = ckpts[-1] if ckpts else out_root
assert (adapter_dir / "adapter_config.json").exists()
stage = Path("/tmp/work/upload_s2b")
stage.mkdir(parents=True, exist_ok=True)
for fname in ("adapter_config.json", "adapter_model.safetensors", "adapter_model.bin"):
    p = adapter_dir / fname
    if p.exists():
        shutil.copy(p, stage / fname)
import json as _json
_ac = _json.loads((stage / "adapter_config.json").read_text())
_ac["base_model_name_or_path"] = "moaead/ironclad-gpt-oss-20b-v2-secopd"
(stage / "adapter_config.json").write_text(_json.dumps(_ac, indent=2))
tok = AutoTokenizer.from_pretrained("unsloth/gpt-oss-20b-BF16")
tok.save_pretrained(str(stage))
shutil.copy("/workspace/ironclad/configs/gpt-oss-harmony-safe.jinja", stage / "chat_template.jinja")
api = HfApi(token=os.environ["HF_TOKEN"])
api.create_repo("moaead/ironclad-gpt-oss-20b-v2-secopd-wc", repo_type="model", private=True, exist_ok=True)
api.upload_folder(folder_path=str(stage), repo_id="moaead/ironclad-gpt-oss-20b-v2-secopd-wc", repo_type="model")
print("DONE STAGE 2b UPLOAD -> moaead/ironclad-gpt-oss-20b-v2-secopd-wc")
PYEOF

echo "ALL 3 IRONCLAD v2 MODELS TRAINED AND UPLOADED CLEANLY!"
'