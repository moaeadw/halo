#!/usr/bin/env python3
"""Fast zero-copy GPU LoRA merger for Qwen4-35B-A3B-Uncensored.

Merges 1 or 2 stacked PEFT LoRA adapters (trained on Attention + GatedDeltaNet via Qwen4MoeForCausalLM)
onto the pristine cached `OpenUncensored/Qwen4-35B-A3B-Uncensored` safetensors checkpoint,
symlinking all untouched shards (MoE experts, N-gram table, vision tower) for <10s merge time!
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors.torch import load_file, save_file


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="OpenUncensored/Qwen4-35B-A3B-Uncensored")
    ap.add_argument("--adapters", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    t0 = time.perf_counter()
    base_dir = Path(snapshot_download(args.base, token=os.environ.get("HF_TOKEN"), local_files_only=False))
    idx = json.loads((base_dir / "model.safetensors.index.json").read_text())
    base_keys = set(idx["weight_map"].keys())

    total_deltas: dict[str, torch.Tensor] = {}
    for ad_path in args.adapters:
        ad_dir = Path(ad_path)
        if not ad_dir.exists():
            ad_dir = Path(snapshot_download(ad_path, token=os.environ.get("HF_TOKEN")))
        # If Halo saved under checkpoint-*, pick the latest or root adapter_config.json
        if not (ad_dir / "adapter_config.json").exists():
            ckpts = sorted(ad_dir.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
            if ckpts:
                ad_dir = ckpts[-1]
        cfg = json.loads((ad_dir / "adapter_config.json").read_text())
        scale = float(cfg["lora_alpha"]) / float(cfg["r"])
        lora_tensors = load_file(str(ad_dir / "adapter_model.safetensors"), device="cuda")
        ab_map: dict[str, dict[str, torch.Tensor]] = {}
        for k, v in lora_tensors.items():
            clean = k.replace("base_model.model.", "")
            if ".lora_A." in clean:
                base_k = clean.split(".lora_A.")[0] + ".weight"
                if base_k not in base_keys and base_k.startswith("model.layers."):
                    base_k = "model.language_model." + base_k[len("model.") :]
                ab_map.setdefault(base_k, {})["A"] = v
            elif ".lora_B." in clean:
                base_k = clean.split(".lora_B.")[0] + ".weight"
                if base_k not in base_keys and base_k.startswith("model.layers."):
                    base_k = "model.language_model." + base_k[len("model.") :]
                ab_map.setdefault(base_k, {})["B"] = v
        for k, ab in ab_map.items():
            d = (ab["B"].float() @ ab["A"].float()) * scale
            total_deltas[k] = total_deltas[k] + d if k in total_deltas else d
        print(f"Loaded {len(ab_map)} LoRA deltas from {ad_dir} (scale={scale})", flush=True)

    out_dir = Path(args.out)
    if not total_deltas or set(total_deltas) - base_keys:
        raise ValueError("Missing or incompatible LoRA tensors")
    # Preserve existing output and source checkpoints. Use a fresh destination.
    out_dir.mkdir(parents=True, exist_ok=False)
    for p in base_dir.iterdir():
        if p.is_file() and not p.name.endswith(".safetensors"):
            shutil.copy(p, out_dir / p.name)
        elif p.is_dir():
            shutil.copytree(p, out_dir / p.name, dirs_exist_ok=True)

    touched_shards = {idx["weight_map"][k] for k in total_deltas if k in idx["weight_map"]}
    merged = 0
    for sf in sorted(base_dir.glob("*.safetensors")):
        if sf.name not in touched_shards:
            os.symlink(sf.resolve(), out_dir / sf.name)
            continue
        tensors = load_file(str(sf), device="cpu")
        for k in list(tensors.keys()):
            if k in total_deltas:
                tensors[k] = (tensors[k].cuda().float() + total_deltas[k]).to(torch.bfloat16).cpu()
                merged += 1
        save_file(tensors, str(out_dir / sf.name), metadata={"format": "pt"})

    assert merged == len(total_deltas), f"Merged {merged}/{len(total_deltas)} tensors!"
    print(f"SUCCESS: Merged {merged} LoRA tensors ({len(touched_shards)} shards) -> {out_dir} in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
