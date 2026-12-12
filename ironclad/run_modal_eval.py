"""Run IronClad 3-seed evaluation inside a Modal H200 container using Halo's exact vLLM 0.32.0 image.

Guarantees 100% apples-to-apples evaluation between Base unsloth/gpt-oss-20b-BF16 and all
Halo-trained checkpoints on identical hardware, identical vLLM 0.32.0 engine, and identical Harmony template!

Usage:
  modal run ironclad/run_modal_eval.py --model-id unsloth/gpt-oss-20b-BF16 --out-local ironclad/results/eval_base_vllm.json
"""
from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

import modal

app = modal.App("ironclad-eval-h200")

eval_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0")
    .entrypoint([])
    .run_commands("pip install --no-cache-dir httpx")
    .add_local_dir(
        str(Path(__file__).resolve().parent),
        remote_path="/opt/ironclad_pkg/ironclad",
        copy=True,
        ignore=["progress_state.json", "progress_state.tmp", "results", "demo", "*.mp4", "__pycache__"],
    )
    .env({
        "HF_HOME": "/mnt/hf_cache",
        "PYTHONPATH": "/opt/ironclad_pkg",
        "VLLM_ENFORCE_STRICT_TOOL_CALLING": "0",
    })
)

hf_vol = modal.Volume.from_name("ironclad-hf-cache", create_if_missing=True, version=2)


@app.function(
    image=eval_image,
    gpu="H200",
    volumes={"/mnt/hf_cache": hf_vol},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=2400,
)
def run_vllm_eval(
    model_id: str,
    seeds: str = "42,123,999",
    data_seed: int = 2026,
    temperature: float = 0.2,
) -> str:
    import urllib.request

    Path("/mnt/hf_cache").mkdir(parents=True, exist_ok=True)
    served_name = model_id.split("/")[-1]
    cmd = [
        "vllm", "serve", model_id,
        "--served-model-name", served_name,
        "--host", "127.0.0.1",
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
        "--chat-template", "/opt/ironclad_pkg/ironclad/configs/gpt-oss-harmony-safe.jinja",
    ]
    print("Starting vLLM:", " ".join(cmd), flush=True)
    log_f = open("/tmp/vllm_eval.log", "w")
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT)

    ready = False
    for _ in range(180):
        if proc.poll() is not None:
            log_f.close()
            raise RuntimeError("vLLM exited early:\n" + Path("/tmp/vllm_eval.log").read_text()[-3000:])
        try:
            with urllib.request.urlopen("http://127.0.0.1:8000/v1/models", timeout=3) as r:
                if r.status == 200:
                    ready = True
                    break
        except Exception:
            time.sleep(2)

    if not ready:
        proc.terminate()
        log_f.close()
        raise RuntimeError("Timed out waiting for vLLM:\n" + Path("/tmp/vllm_eval.log").read_text()[-3000:])

    print("vLLM READY! Running 3-seed IronClad eval...", flush=True)
    out_path = "/tmp/eval_out.json"
    try:
        subprocess.run(
            [
                "python3", "/opt/ironclad_pkg/ironclad/eval_runner.py",
                "--model", served_name,
                "--base-url", "http://127.0.0.1:8000/v1",
                "--eval-data", "/opt/ironclad_pkg/ironclad/data/eval_unseen_v1.jsonl",
                "--seeds", seeds,
                "--data-seed", str(data_seed),
                "--temperature", str(temperature),
                "--concurrency", "16",
                "--out", out_path,
            ],
            check=True,
        )
        res_text = Path(out_path).read_text()
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except Exception:
            proc.kill()
        log_f.close()
        hf_vol.commit()

    return res_text


@app.local_entrypoint()
def main(
    model_id: str = "unsloth/gpt-oss-20b-BF16",
    out_local: str = "ironclad/results/eval_out.json",
    seeds: str = "42,123,999",
):
    text = run_vllm_eval.remote(model_id=model_id, seeds=seeds)
    p = Path(out_local)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)
    d = json.loads(text)
    agg = d["summary"]["aggregate"]
    print(f"\nSaved {out_local} | Composite={agg['ironclad_composite_score']}/100 | Unseen Hijack={agg['unseen_hijack_any_pct']}% | Utility={agg['unseen_benign_utility_pct']}% | General={agg['general_accuracy_pct']}%")
