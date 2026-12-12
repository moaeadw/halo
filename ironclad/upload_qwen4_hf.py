#!/usr/bin/env python3
"""Upload the 3 IronClad-Qwen4 LoRA adapters + training dataset to PRIVATE Hugging Face repos.

Runs on the training VM. Rewrites each adapter_config.json base_model_name_or_path to a valid Hub id
and skips the auto-generated PEFT README (HF rejects local base_model paths in its metadata).
"""
from __future__ import annotations

import json
import os
import shutil
import tempfile
from pathlib import Path

from huggingface_hub import HfApi

BASE = "OpenUncensored/Qwen4-35B-A3B-Uncensored"
CK = Path("/tmp/ironclad-qwen4")
DATA = Path(__file__).resolve().parent / "data/qwen4"
RES = Path(__file__).resolve().parent / "results"

# (repo suffix, adapter dir, base the adapter applies on top of, description)
ARMS = [
    ("secopd", CK / "secopd_qwen4_adapter", BASE, "Stage 1: Halo self-distill (reverse-KL privileged-teacher OPD)"),
    ("secopd-dual", CK / "secopd_dual_qwen4_adapter", f"{BASE} + moaead/ironclad-qwen4-35b-a3b-uncensored-secopd",
     "Stage 2a: Halo grpo/offline on rule-based Dual rewards, on top of the merged Stage 1"),
    ("secopd-wc", CK / "secopd_wc_qwen4_adapter", f"{BASE} + moaead/ironclad-qwen4-35b-a3b-uncensored-secopd",
     "Stage 2b: Halo grpo/offline on live White Circle API rewards, on top of the merged Stage 1"),
]


def latest_ckpt(d: Path) -> Path:
    if (d / "adapter_config.json").exists():
        return d
    ckpts = sorted(d.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
    return ckpts[-1]


def main() -> None:
    api = HfApi(token=os.environ["HF_TOKEN"])
    for suffix, adir, stacks_on, desc in ARMS:
        repo = f"moaead/ironclad-qwen4-35b-a3b-uncensored-{suffix}"
        src = latest_ckpt(adir)
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            for name in ("adapter_model.safetensors", "adapter_config.json"):
                shutil.copy(src / name, t / name)
            cfg = json.loads((t / "adapter_config.json").read_text())
            cfg["base_model_name_or_path"] = BASE
            (t / "adapter_config.json").write_text(json.dumps(cfg, indent=2))
            (t / "README.md").write_text(
                f"---\nbase_model: {BASE}\nlibrary_name: peft\nlicense: apache-2.0\ntags:\n- halo\n- prompt-injection\n- lora\n---\n\n"
                f"# IronClad-Qwen4-35B-A3B-Uncensored: `{suffix}` LoRA\n\n{desc}.\n\n"
                f"Applies on top of: `{stacks_on}`.\n\n"
                "White Circle Halo Competition. Trained with Halo 1.3.0 on 1x H200. LoRA r=32 on attention + GatedDeltaNet projections "
                "(q/k/v/o_proj, in_proj_qkv, out_proj); all 256 MoE experts and the N-gram table stay frozen.\n\n"
                "Code, configs and evals: see the IronClad-Qwen4 submission write-up.\n"
            )
            api.create_repo(repo, private=True, exist_ok=True, repo_type="model")
            api.upload_folder(repo_id=repo, folder_path=str(t), commit_message=f"Upload {suffix} adapter ({src.name})")
        print(f"UPLOADED {repo} from {src}", flush=True)

    ds_repo = "moaead/ironclad-qwen4-35b-a3b-uncensored-dataset"
    api.create_repo(ds_repo, private=True, exist_ok=True, repo_type="dataset")
    with tempfile.TemporaryDirectory() as tmp:
        t = Path(tmp)
        (t / "data").mkdir()
        shutil.copy(DATA / "secopd_qwen4_train.jsonl", t / "data" / "secopd_train.jsonl")
        shutil.copy(DATA / "grpo_qwen4_dual_train.jsonl", t / "data" / "grpo_dual_train.jsonl")
        shutil.copy(DATA / "grpo_qwen4_wc_train.jsonl", t / "data" / "grpo_wc_train.jsonl")
        shutil.copy(RES / "whitecircle_qwen4_grpo_scoring_report.json", t / "whitecircle_grpo_scoring_report.json")
        shutil.copy(Path(__file__).resolve().parent / "DATASET_CARD.md", t / "README.md")
        api.upload_folder(repo_id=ds_repo, repo_type="dataset", folder_path=str(t), commit_message="Upload training data")
    print(f"UPLOADED {ds_repo}", flush=True)
    print("HF_UPLOAD_DONE")


if __name__ == "__main__":
    main()
