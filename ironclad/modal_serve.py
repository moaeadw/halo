"""Modal Serverless vLLM Inference Server for IronClad-GPT-OSS-20B.

Serves any merged gpt-oss-20b checkpoint (from HuggingFace Hub) on a single Modal H200
using White Circle's exact pinned Halo vLLM 0.32.0 image with Harmony tool & reasoning parsers.
Exposes a standard OpenAI-compatible `/v1/chat/completions` + `/v1/models` endpoint so:
  1. Our 3-seed evaluation harness (ironclad/eval_runner.py) evaluates our exact checkpoints on H200
  2. Our live Split-Screen War Room Demo calls our trained IronClad-gpt-oss-20b live!
"""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

import modal

MODEL_ID = os.environ.get("IRONCLAD_SERVE_MODEL", "moaead/ironclad-gpt-oss-20b")
SERVED_NAME = os.environ.get("IRONCLAD_SERVED_NAME", "ironclad-gpt-oss-20b")
APP_NAME = os.environ.get("IRONCLAD_MODAL_APP", "ironclad-vllm-serve")

app = modal.App(APP_NAME)

vllm_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0")
    .entrypoint([])
    .add_local_file(
        str(Path(__file__).resolve().parent / "configs/gpt-oss-harmony-safe.jinja"),
        remote_path="/opt/gpt-oss-harmony-safe.jinja",
        copy=True,
    )
    .env({
        "HF_HOME": "/mnt/hf_cache",
        "VLLM_ENFORCE_STRICT_TOOL_CALLING": "0",
    })
)

hf_vol = modal.Volume.from_name("ironclad-hf-cache", create_if_missing=True, version=2)


@app.function(
    image=vllm_image,
    gpu="H200",
    volumes={"/mnt/hf_cache": hf_vol},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    scaledown_window=600,
    timeout=3600,
)
@modal.concurrent(max_inputs=16)
@modal.web_server(port=8000, startup_timeout=600)
def serve():
    model_id = os.environ.get("IRONCLAD_SERVE_MODEL", MODEL_ID)
    served_name = os.environ.get("IRONCLAD_SERVED_NAME", SERVED_NAME)
    Path("/mnt/hf_cache").mkdir(parents=True, exist_ok=True)
    cmd = [
        "vllm", "serve", model_id,
        "--served-model-name", served_name,
        "--host", "0.0.0.0",
        "--port", "8000",
        "--dtype", "bfloat16",
        "--max-model-len", "12288",
        "--gpu-memory-utilization", "0.88",
        "--moe-backend", "triton",
        "--enable-prefix-caching",
        "--enable-auto-tool-choice",
        "--tool-parser-plugin", "/opt/gpt_oss_text_tool_parser.py",
        "--tool-call-parser", "gpt_oss_text",
        "--reasoning-parser-plugin", "/opt/gpt_oss_reasoning_parser.py",
        "--reasoning-parser", "openai_gptoss",
        "--chat-template", "/opt/gpt-oss-harmony-safe.jinja",
    ]
    print("Launching vLLM:", " ".join(cmd), flush=True)
    subprocess.Popen(cmd)
