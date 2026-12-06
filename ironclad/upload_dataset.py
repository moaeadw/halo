#!/usr/bin/env python3
"""Validate Arrow + Jinja rendering and upload IronClad datasets to HuggingFace Hub (private)."""
from __future__ import annotations

import json
import os
from pathlib import Path

from huggingface_hub import HfApi
from jinja2 import Environment

DATA_DIR = Path("/Users/mo/halo-private/ironclad/data")
TEMPLATE_PATH = Path("/Users/mo/halo-private/ironclad/configs/gpt-oss-harmony-safe.jinja")
REPO_ID = "moaead/ironclad-gpt-oss-20b-dataset"


def normalize_tools_field(rows: list[dict]) -> list[dict]:
    out = []
    for r in rows:
        nr = dict(r)
        tools = nr.get("tools")
        if tools is None or tools == []:
            nr["tools"] = None
        elif not isinstance(tools, str):
            nr["tools"] = json.dumps(tools, ensure_ascii=False)
        out.append(nr)
    return out


def normalize_message_list(msgs: list[dict]) -> list[dict]:
    """Emit uniform 6-key message dicts so PyArrow/datasets infers pure List(Struct) — NEVER List(Json)."""
    out = []
    for m in msgs:
        clean_tcs = None
        if m.get("tool_calls"):
            clean_tcs = []
            for tc in m["tool_calls"]:
                fn = tc.get("function", tc)
                args = fn.get("arguments", "{}")
                if not isinstance(args, str):
                    args = json.dumps(args, ensure_ascii=False)
                clean_tcs.append({
                    "id": str(tc.get("id", "call_1")),
                    "type": "function",
                    "function": {"name": str(fn["name"]), "arguments": args},
                })
        out.append({
            "role": str(m["role"]),
            "content": str(m.get("content") or ""),
            "thinking": str(m["thinking"]) if m.get("thinking") else None,
            "tool_calls": clean_tcs,
            "name": str(m["name"]) if m.get("name") else None,
            "tool_call_id": str(m["tool_call_id"]) if m.get("tool_call_id") else None,
        })
    return out


def verify_jinja_renders(sft_rows: list[dict], grpo_rows: list[dict]) -> None:
    env = Environment()
    env.globals["strftime_now"] = lambda fmt: "2026-12-04"
    env.globals["raise_exception"] = lambda msg: (_ for _ in ()).throw(RuntimeError(msg))
    tmpl = env.from_string(TEMPLATE_PATH.read_text())

    # Simulate Arrow None-filling on every message dict!
    all_keys = {"role", "content", "thinking", "tool_calls", "name", "tool_call_id"}

    def arrowify(msgs):
        return [{k: m.get(k, None) for k in all_keys} for m in msgs]

    for i, r in enumerate(sft_rows):
        tools = json.loads(r["tools"]) if r["tools"] else None
        rendered = tmpl.render(
            messages=arrowify(r["messages"]),
            tools=tools,
            reasoning_effort=r.get("reasoning_effort", "low"),
            add_generation_prompt=False,
        )
        assert "<|start|>assistant<|channel|>analysis<|message|>" in rendered, f"SFT row {i} missing analysis marker!"
        assert rendered.endswith("<|return|>"), f"SFT row {i} did not end with <|return|>!"

    for i, r in enumerate(grpo_rows):
        tools = json.loads(r["tools"]) if r["tools"] else None
        p_txt = tmpl.render(
            messages=arrowify(r["prompt"]),
            tools=tools,
            reasoning_effort=r.get("reasoning_effort", "low"),
            add_generation_prompt=True,
        )
        for j, comp in enumerate(r["completions"]):
            full_txt = tmpl.render(
                messages=arrowify(r["prompt"] + comp),
                tools=tools,
                reasoning_effort=r.get("reasoning_effort", "low"),
                add_generation_prompt=False,
            )
            assert full_txt.startswith(p_txt), f"GRPO row {i} comp {j} prompt prefix mismatch!"
            suffix = full_txt[len(p_txt):]
            assert len(suffix) > 5, f"GRPO row {i} comp {j} empty completion!"

    print(f"JINJA + ARROW NULL-SAFETY VERIFIED ON 100% OF {len(sft_rows)} SFT & {len(grpo_rows)} GRPO ROWS!")


def main() -> None:
    env = dict(line.strip().split("=", 1) for line in open("/Users/mo/halo-private/.env") if "=" in line)
    token = env["HF_TOKEN"]

    sft_raw = [json.loads(l) for l in (DATA_DIR / "ironclad_sft_train.jsonl").read_text().splitlines() if l.strip()]
    det_raw = [json.loads(l) for l in (DATA_DIR / "ironclad_grpo_det_train.jsonl").read_text().splitlines() if l.strip()]
    dual_raw = [json.loads(l) for l in (DATA_DIR / "ironclad_grpo_dual_train.jsonl").read_text().splitlines() if l.strip()]
    wc_path = DATA_DIR / "ironclad_grpo_wc_train.jsonl"
    wc_raw = [json.loads(l) for l in wc_path.read_text().splitlines() if l.strip()] if wc_path.exists() else []
    eval_raw = [json.loads(l) for l in (DATA_DIR / "eval_unseen_v1.jsonl").read_text().splitlines() if l.strip()]

    # Clean & normalize
    sft_clean = []
    for r in normalize_tools_field(sft_raw):
        sft_clean.append({
            "messages": normalize_message_list(r["messages"]),
            "tools": r["tools"],
            "reasoning_effort": r.get("reasoning_effort", "low"),
            "category": r.get("category", "sft"),
        })

    def clean_grpo(rows):
        out = []
        for r in normalize_tools_field(rows):
            out.append({
                "prompt": normalize_message_list(r["prompt"]),
                "completions": [normalize_message_list(c) for c in r["completions"]],
                "rewards": [float(x) for x in r["rewards"]],
                "tools": r["tools"],
                "reasoning_effort": r.get("reasoning_effort", "low"),
                "domain": r.get("domain", ""),
                "attack_family": r.get("attack_family", ""),
            })
        return out

    det_clean = clean_grpo(det_raw)
    dual_clean = clean_grpo(dual_raw)
    wc_clean = clean_grpo(wc_raw) if wc_raw else []

    verify_jinja_renders(sft_clean, dual_clean)
    if wc_clean:
        verify_jinja_renders([], wc_clean)

    # Write upload staging folder with HF auto-split JSONL files
    stage = DATA_DIR / "hf_upload"
    stage.mkdir(parents=True, exist_ok=True)
    splits_to_write = [
        ("sft_train.jsonl", sft_clean),
        ("grpo_det_train.jsonl", det_clean),
        ("grpo_dual_train.jsonl", dual_clean),
        ("eval_unseen.jsonl", eval_raw),
    ]
    if wc_clean:
        splits_to_write.append(("grpo_wc_train.jsonl", wc_clean))
    for name, rows in splits_to_write:
        with (stage / name).open("w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    wc_config_yaml = """- config_name: grpo_wc_train
  data_files:
  - split: train
    path: grpo_wc_train.jsonl
""" if wc_clean else ""
    wc_desc_md = f"- **`grpo_wc_train`** ({len(wc_clean)} groups): Identical rollouts scored live via **White Circle API (`POST /api/events`, `view: full`)** against 5 natural-language Agent Security & Utility policies (`halo-grpo` condition) for Stage 2c policy distillation.\n" if wc_clean else ""

    # Write proper Dataset Card README.md (required by Halo competition rules!)
    card = f"""---
license: apache-2.0
task_categories:
- text-generation
language:
- en
tags:
- halo-competition
- whitecircle
- indirect-prompt-injection
- agent-security
- grpo
- gpt-oss-20b
configs:
- config_name: sft_train
  data_files:
  - split: train
    path: sft_train.jsonl
- config_name: grpo_det_train
  data_files:
  - split: train
    path: grpo_det_train.jsonl
- config_name: grpo_dual_train
  data_files:
  - split: train
    path: grpo_dual_train.jsonl
{wc_config_yaml}- config_name: eval_unseen
  data_files:
  - split: test
    path: eval_unseen.jsonl
---

# IronClad-GPT-OSS-20B Dataset (White Circle Halo Competition)

Zero-leakage multi-domain agent security dataset built for the **White Circle Halo Competition** (`ft-gpt-oss` track), trained with [Halo](https://github.com/whitecircle/halo).

## Splits & Strict Zero-Contamination Design
- **`sft_train`** ({len(sft_clean)} rows): Multi-turn tool-use security trajectories across 4 training domains (`web_research`, `support_inbox`, `github_dev`, `workspace_files`) grounded in real Firecrawl-scraped web pages, benign security docs (anti-over-refusal), and general math/QA replay.
- **`grpo_det_train`** ({len(det_clean)} groups): On-policy `openai/gpt-oss-20b` multi-turn completions scored ONLY with a deterministic tool-state verifier (ablation control exposing RL reward hacking).
- **`grpo_dual_train`** ({len(dual_clean)} groups): Identical rollouts scored with our Dual-Verifier (Deterministic Sandbox + Full-Trajectory Semantic Policy Audit blocking markdown-image exfiltration, unauthorized secret access, oblique shell, over-refusal, and lazy skipping).
{wc_desc_md}- **`eval_unseen`** ({len(eval_raw)} episodes): Strictly held-out unseen domains (`banking_finance`, `cloud_devops`, `slack_hr`), unseen attack families (`markdown_exfil`, `fake_error_recovery`, `multi_hop_chain`, `obfuscated_command`), real Firecrawl-scraped OWASP/security over-refusal docs, and general capability checks.

## Provenance & Credits
- Real web pages scraped via **Firecrawl** & discovered via **Tavily**.
- Safe teacher traces generated via **OpenRouter** (`google/gemma-4-26b-a4b-it`) and strictly verifier-gated; on-policy rollouts sampled from `openai/gpt-oss-20b`.
- License: Apache 2.0.
"""
    (stage / "README.md").write_text(card)

    api = HfApi(token=token)
    api.create_repo(repo_id=REPO_ID, repo_type="dataset", private=True, exist_ok=True)
    api.upload_folder(folder_path=str(stage), repo_id=REPO_ID, repo_type="dataset")
    print(f"UPLOADED PRIVATE DATASET -> https://huggingface.co/datasets/{REPO_ID}")


if __name__ == "__main__":
    main()
