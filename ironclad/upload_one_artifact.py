#!/usr/bin/env python3
"""Immediately upload one trained Qwen4 LoRA adapter OR a folder of eval JSONs to private HF Hub.

Called right after EVERY stage finishes on a spot VM so preemption can never lose completed work.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
from pathlib import Path

from huggingface_hub import HfApi

BASE = "OpenUncensored/Qwen4-35B-A3B-Uncensored"
DS_REPO = "moaead/ironclad-qwen4-35b-a3b-uncensored-dataset"

ARM_META = {
    "secopd": (
        BASE,
        "Stage 1: Halo 1.3.0 self-distill (privileged-teacher reverse-KL OPD) on 0.04% Attention+GatedDeltaNet LoRA; all 256 MoE experts frozen.",
    ),
    "secopd-dual": (
        f"{BASE} + moaead/ironclad-qwen4-35b-a3b-uncensored-secopd",
        "Stage 2a: Halo 1.3.0 grpo/offline (DAPO + PEFT disable_adapter KL) on rule-based Dual rewards, stacked on Stage 1 SecOPD.",
    ),
    "secopd-wc": (
        f"{BASE} + moaead/ironclad-qwen4-35b-a3b-uncensored-secopd",
        "Stage 2b: Halo 1.3.0 grpo/offline (DAPO + PEFT disable_adapter KL) on 100% live White Circle API rewards (0 security regexes), stacked on Stage 1 SecOPD.",
    ),
    "direct-dual": (
        BASE,
        "Ablation: Halo 1.3.0 grpo/offline straight on pristine base (no Stage 1 SecOPD).",
    ),
}


def latest_ckpt(d: Path) -> Path:
    if (d / "adapter_config.json").exists():
        return d
    ckpts = sorted(d.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
    return ckpts[-1]


def upload_adapter(api: HfApi, suffix: str, adir: Path) -> None:
    repo = f"moaead/ironclad-qwen4-35b-a3b-uncensored-{suffix}"
    stacks_on, desc = ARM_META[suffix]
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
            f"# IronClad-Qwen4-35B-A3B-Uncensored: `{suffix}` LoRA\n\n{desc}\n\n"
            f"Applies on top of: `{stacks_on}`.\n\n"
            "White Circle Halo Competition. Trained with Halo 1.3.0 (r=32, alpha=64 on q/k/v/o_proj + in_proj_qkv + out_proj; "
            "all 256 MoE experts and the 20B N-gram table stay frozen).\n"
        )
        api.create_repo(repo, private=True, exist_ok=True, repo_type="model")
        api.upload_folder(repo_id=repo, folder_path=str(t), commit_message=f"Upload {suffix} LoRA ({src.name})")
    print(f"UPLOADED_ADAPTER: {repo} ({src.name})", flush=True)


def upload_results(api: HfApi, results_dir: Path, tag: str) -> None:
    files = sorted(results_dir.glob("*.json"))
    if not files:
        return
    api.create_repo(DS_REPO, private=True, exist_ok=True, repo_type="dataset")
    with tempfile.TemporaryDirectory() as tmp:
        t = Path(tmp)
        sub = t / "eval_results"
        sub.mkdir()
        for f in files:
            shutil.copy(f, sub / f.name)
        api.upload_folder(repo_id=DS_REPO, repo_type="dataset", folder_path=str(t), commit_message=f"Upload eval JSONs ({tag})")
    print(f"UPLOADED_RESULTS ({tag}): {len(files)} JSONs -> {DS_REPO}/eval_results", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p1 = sub.add_parser("adapter")
    p1.add_argument("--suffix", required=True, choices=list(ARM_META.keys()))
    p1.add_argument("--dir", required=True)
    p2 = sub.add_parser("results")
    p2.add_argument("--dir", required=True)
    p2.add_argument("--tag", default="update")
    args = ap.parse_args()
    api = HfApi(token=os.environ["HF_TOKEN"])
    if args.cmd == "adapter":
        upload_adapter(api, args.suffix, Path(args.dir))
    else:
        upload_results(api, Path(args.dir), args.tag)


if __name__ == "__main__":
    main()
