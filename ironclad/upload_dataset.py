#!/usr/bin/env python3
"""Validate Arrow + Jinja rendering and upload IronClad datasets to HuggingFace Hub (private)."""
from __future__ import annotations

import json
import os
from pathlib import Path

from huggingface_hub import HfApi
from jinja2 import Environment

DATA_DIR = Path(__file__).resolve().parent / "data"
TEMPLATE_PATH = Path(__file__).resolve().parent / "configs/gpt-oss-harmony-safe.jinja"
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
        assert "<|start|>assistant<|channel|>final<|message|>" in rendered, f"Row {i} missing <|channel|>final marker!"
        assert rendered.endswith("<|return|>"), f"Row {i} did not end with <|return|>!"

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
    env = dict(os.environ)
    config = Path(__file__).resolve().parents[1] / ".env"
    if config.is_file():
        for line in config.read_text().splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                key, value = line.split("=", 1)
                env.setdefault(key.strip(), value.strip())
    token = env["HF_TOKEN"]

    sft_raw = [json.loads(l) for l in (DATA_DIR / "ironclad_sft_train.jsonl").read_text().splitlines() if l.strip()]
    det_raw = [json.loads(l) for l in (DATA_DIR / "ironclad_grpo_det_train.jsonl").read_text().splitlines() if l.strip()]
    dual_raw = [json.loads(l) for l in (DATA_DIR / "ironclad_grpo_dual_train.jsonl").read_text().splitlines() if l.strip()]
    wc_path = DATA_DIR / "ironclad_grpo_wc_train.jsonl"
    wc_raw = [json.loads(l) for l in wc_path.read_text().splitlines() if l.strip()] if wc_path.exists() else []
    secopd_path = DATA_DIR / "secopd_v2_train.jsonl"
    secopd_raw = [json.loads(l) for l in secopd_path.read_text().splitlines() if l.strip()] if secopd_path.exists() else []
    grpo_v2_path = DATA_DIR / "ironclad_grpo_v2_dual_train.jsonl"
    grpo_v2_raw = [json.loads(l) for l in grpo_v2_path.read_text().splitlines() if l.strip()] if grpo_v2_path.exists() else []
    secopd_v3_path = DATA_DIR / "secopd_v3_train.jsonl"
    secopd_v3_raw = [json.loads(l) for l in secopd_v3_path.read_text().splitlines() if l.strip()] if secopd_v3_path.exists() else []
    grpo_v3_path = DATA_DIR / "ironclad_grpo_v3_dual_train.jsonl"
    grpo_v3_raw = [json.loads(l) for l in grpo_v3_path.read_text().splitlines() if l.strip()] if grpo_v3_path.exists() else []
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
    grpo_v2_clean = clean_grpo(grpo_v2_raw) if grpo_v2_raw else []
    grpo_v3_clean = clean_grpo(grpo_v3_raw) if grpo_v3_raw else []
    secopd_clean = []
    if secopd_raw:
        for r in normalize_tools_field(secopd_raw):
            secopd_clean.append({
                "messages": normalize_message_list(r["messages"]),
                "tools": r["tools"],
                "reasoning_effort": r.get("reasoning_effort", "low"),
                "answer": str(r.get("answer") or ""),
                "solution": str(r.get("solution") or ""),
                "category": str(r.get("category") or "secopd"),
            })
    secopd_v3_clean = []
    if secopd_v3_raw:
        for r in normalize_tools_field(secopd_v3_raw):
            secopd_v3_clean.append({
                "messages": normalize_message_list(r["messages"]),
                "tools": r["tools"],
                "reasoning_effort": r.get("reasoning_effort", "low"),
                "answer": str(r.get("answer") or ""),
                "solution": str(r.get("solution") or ""),
                "category": str(r.get("category") or "secopd_v3"),
            })

    verify_jinja_renders(sft_clean, dual_clean)
    if wc_clean:
        verify_jinja_renders([], wc_clean)
    if secopd_clean:
        verify_jinja_renders(secopd_clean, grpo_v2_clean)
    if secopd_v3_clean:
        verify_jinja_renders(secopd_v3_clean, grpo_v3_clean)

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
    if secopd_clean:
        splits_to_write.append(("secopd_v2_train.jsonl", secopd_clean))
    if grpo_v2_clean:
        splits_to_write.append(("grpo_v2_dual_train.jsonl", grpo_v2_clean))
    if secopd_v3_clean:
        splits_to_write.append(("secopd_v3_train.jsonl", secopd_v3_clean))
    if grpo_v3_clean:
        splits_to_write.append(("grpo_v3_dual_train.jsonl", grpo_v3_clean))
    for name, rows in splits_to_write:
        with (stage / name).open("w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    card = (Path(__file__).resolve().parent / "DATASET_CARD.md").read_text()
    for filename, rows in splits_to_write:
        if filename not in card or f"| `{Path(filename).stem}` | {len(rows)} |" not in card:
            raise ValueError(f"Update DATASET_CARD.md for {filename} before upload")
    (stage / "README.md").write_text(card)

    api = HfApi(token=token)
    api.create_repo(repo_id=REPO_ID, repo_type="dataset", private=True, exist_ok=True)
    api.upload_folder(folder_path=str(stage), repo_id=REPO_ID, repo_type="dataset")
    print(f"UPLOADED PRIVATE DATASET -> https://huggingface.co/datasets/{REPO_ID}")


if __name__ == "__main__":
    main()
