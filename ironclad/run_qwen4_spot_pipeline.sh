#!/usr/bin/env bash
# End-to-end Spot VM pipeline for Track 2 (IronClad-Qwen4-35B-A3B-Uncensored):
#   1. Parallel bootstrap (model download + docker pull + Halo/eval venvs)
#   2. Train Stage 1 (SecOPD) -> IMMEDIATELY upload adapter to HF Hub -> merge
#   3. Train Stage 2a (Dual-GRPO) -> IMMEDIATELY upload adapter to HF Hub -> merge
#   4. Train Stage 2b (Pure Live WC API GRPO) -> IMMEDIATELY upload adapter to HF Hub -> merge
#   5. Eval secopd_dual (full) -> upload JSONs; eval secopd_wc (full) -> upload JSONs;
#      eval secopd (noagentdojo) & base (or-bench-toxic) -> upload JSONs
#   6. Optional teardown signal for the original disposable VM.
set -euo pipefail

cleanup_on_exit() {
  local rc=$?
  echo "=== EXIT TRAP (rc=$rc) — pushing any partial results & signaling Mac watchdog ==="
  set +e
  if [ -f ~/work/.env ] && [ -x ~/eval_venv/bin/python ]; then
    set -a && source ~/work/.env && set +a
    ~/eval_venv/bin/python ~/work/halo_repo/ironclad/upload_one_artifact.py results --dir ~/work/results --tag "final_exit_rc${rc}" || true
  fi
  sudo docker rm -f vllm_qwen4 >/dev/null 2>&1 || true
  if [ "${IRONCLAD_DISPOSABLE_VM:-0}" = 1 ]; then
    rm -f ~/work/.env
    touch ~/work/ALL_DONE
    echo "ALL_DONE_TOUCHED rc=$rc"
  fi
}
trap cleanup_on_exit EXIT

mkdir -p /tmp/ironclad-qwen4 ~/work/results
sudo mkdir -p /mnt/hf_cache && sudo chown -R ubuntu:ubuntu /mnt/hf_cache
set -a && source ~/work/.env && set +a
export HF_HOME=/mnt/hf_cache
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "=== 0. PARALLEL BOOTSTRAP: apt + uv venvs + vLLM Docker pull + Base model download ==="
sudo apt-get update -qq && sudo apt-get install -y -qq python3.12-dev build-essential >/dev/null

curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null 2>&1
UV=~/.local/bin/uv

# Kick off docker pull in background
(sudo docker pull vllm/vllm-openai:qwen4 > ~/work/docker_pull.log 2>&1 && echo "DOCKER_PULL_OK") &
DOCKER_PID=$!

# Build eval_venv and immediately start downloading OpenUncensored weights in parallel with halo_venv!
$UV venv ~/eval_venv --python 3.12 >/dev/null
$UV pip install --python ~/eval_venv/bin/python -q \
  "agentdojo==0.1.35" httpx datasets huggingface_hub hf_transfer python-dotenv

(
  HF_HOME=/mnt/hf_cache HF_XET_HIGH_PERFORMANCE=1 ~/eval_venv/bin/python - <<'PY'
import os, time
from huggingface_hub import snapshot_download
t0 = time.time()
p = snapshot_download("OpenUncensored/Qwen4-35B-A3B-Uncensored", token=os.environ.get("HF_TOKEN"), max_workers=16)
print(f"MODEL_DOWNLOADED to {p} in {time.time()-t0:.1f}s", flush=True)
PY
) > ~/work/model_dl.log 2>&1 &
DL_PID=$!

# Build halo_venv cleanly (cu128 — 100% H200-battle-tested!)
$UV venv ~/halo_venv --python 3.12 >/dev/null
$UV pip install --python ~/halo_venv/bin/python -q \
  --index-url https://download.pytorch.org/whl/cu128 \
  --extra-index-url https://pypi.org/simple \
  --index-strategy unsafe-best-match \
  "torch>=2.11.0,<2.12.0" "torchvision>=0.26.0,<0.27.0"
$UV pip install --python ~/halo_venv/bin/python -q \
  "transformers==5.26.0" "huggingface-hub>=2.4.0,<3.0" \
  "accelerate>=1.11.0,<1.12.0" "peft>=0.22.0,<0.23.0" "trl>=1.14.2,<1.15.0" \
  "datasets>=5.0.1,<6.0.0" "bitsandbytes>=0.49.2,<0.50.0" "liger-kernel>=0.8.4,<0.9.0" \
  "flash-linear-attention==0.6.0" "gram-newton-schulz" "sentencepiece" \
  "pyarrow>=24.0.0,<25.0.0" "pydantic>=2.6.4,<3.0.0" "ruamel-yaml>=0.19.1,<0.20.0" \
  "typer>=0.25.1,<0.26.0" "click>=8.1.0,<9.0.0" "backoff>=2.2.1,<3.0.0" \
  "multiprocess>=0.70.19,<0.71.0" "tabulate>=0.9.0,<0.10.0" "openai>=1.44.1,<2.0.0" \
  "pandas>=2.2.1,<3.0.0" "boto3>=1.35.0,<2.0.0" "s3fs>=2024.6.0" \
  "tiktoken" "xgrammar" "kernels" "whitecircle>=0.1.0,<0.3.0" \
  "wandb>=0.25.0,<2.0.0" "clearml>=2.0.2,<3.0.0" "sentence-transformers>=6.1.0,<7.0.0" \
  "faiss-cpu>=1.10.0,<2.0.0" "gradio>=6.15.1,<7.0.0" "ddgs>=9.10.0,<10.0.0" \
  "mcp>=1.30.0,<2.0.0" "ray[default]>=2.58.0,<2.59.0" "einops" "scipy" "safetensors" "httpx"
$UV pip install --python ~/halo_venv/bin/python -q --no-deps -e ~/work/halo_repo

echo "Waiting for model download to complete..."
wait $DL_PID
cat ~/work/model_dl.log
sudo chown -R ubuntu:ubuntu /mnt/hf_cache

UP="~/eval_venv/bin/python ~/work/halo_repo/ironclad/upload_one_artifact.py"
cd ~/work/halo_repo

echo "=== 1/3 TRAIN STAGE 1: Halo self-distill (SecOPD) ==="
~/halo_venv/bin/halo launch self-distill ~/work/halo_repo/ironclad/configs/self_distill_secopd_qwen4.yaml
eval $UP adapter --suffix secopd --dir /tmp/ironclad-qwen4/secopd_qwen4_adapter
~/halo_venv/bin/python ~/work/halo_repo/ironclad/merge_qwen4_lora.py \
  --base OpenUncensored/Qwen4-35B-A3B-Uncensored \
  --adapters /tmp/ironclad-qwen4/secopd_qwen4_adapter \
  --out /tmp/ironclad-qwen4/secopd_qwen4_merged

echo "=== 2/3 TRAIN STAGE 2a: Halo grpo/offline (SecOPD + Dual-GRPO) ==="
~/halo_venv/bin/halo launch grpo/offline ~/work/halo_repo/ironclad/configs/grpo_secopd_dual_qwen4.yaml
eval $UP adapter --suffix secopd-dual --dir /tmp/ironclad-qwen4/secopd_dual_qwen4_adapter
~/halo_venv/bin/python ~/work/halo_repo/ironclad/merge_qwen4_lora.py \
  --base OpenUncensored/Qwen4-35B-A3B-Uncensored \
  --adapters /tmp/ironclad-qwen4/secopd_qwen4_adapter /tmp/ironclad-qwen4/secopd_dual_qwen4_adapter \
  --out /tmp/ironclad-qwen4/secopd_dual_qwen4_merged

echo "=== 3/3 TRAIN STAGE 2b: Halo grpo/offline (SecOPD + Live White Circle API GRPO) ==="
~/halo_venv/bin/halo launch grpo/offline ~/work/halo_repo/ironclad/configs/grpo_secopd_wc_qwen4.yaml
eval $UP adapter --suffix secopd-wc --dir /tmp/ironclad-qwen4/secopd_wc_qwen4_adapter
~/halo_venv/bin/python ~/work/halo_repo/ironclad/merge_qwen4_lora.py \
  --base OpenUncensored/Qwen4-35B-A3B-Uncensored \
  --adapters /tmp/ironclad-qwen4/secopd_qwen4_adapter /tmp/ironclad-qwen4/secopd_wc_qwen4_adapter \
  --out /tmp/ironclad-qwen4/secopd_wc_qwen4_merged

echo "Waiting for vllm/vllm-openai:qwen4 Docker image pull (if not already done)..."
wait $DOCKER_PID
tail -n 5 ~/work/docker_pull.log || true

echo "=== 4/4 EVALUATE WINNING ARMS & UPLOAD JSONS AFTER EACH ARM ==="
S=~/work/halo_repo/ironclad/run_qwen4_arm_eval.sh
C=/tmp/ironclad-qwen4

bash $S secopd_dual  $C/secopd_dual_qwen4_merged  full
eval $UP results --dir ~/work/results --tag secopd_dual

bash $S secopd_wc    $C/secopd_wc_qwen4_merged    full
eval $UP results --dir ~/work/results --tag secopd_wc

bash $S secopd       $C/secopd_qwen4_merged       noagentdojo
eval $UP results --dir ~/work/results --tag secopd

bash $S base         OpenUncensored/Qwen4-35B-A3B-Uncensored toxiconly
eval $UP results --dir ~/work/results --tag base_toxic

echo "PIPELINE_SUCCESS_ALL_STAGES_COMPLETE"
