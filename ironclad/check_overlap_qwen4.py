#!/usr/bin/env python3
"""Train/eval overlap check for IronClad-Qwen4: exact + normalized prompt match between every
user turn in the 3 training JSONLs and every eval prompt set. Exits 1 on any overlap."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path("/Users/mo/halo-qwen4/ironclad")
TRAIN = [ROOT / "data/qwen4" / n for n in ("secopd_qwen4_train.jsonl", "grpo_qwen4_dual_train.jsonl", "grpo_qwen4_wc_train.jsonl")]


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", s.lower())).strip()


def train_texts() -> set[str]:
    out: set[str] = set()
    for p in TRAIN:
        for line in p.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            msgs = row.get("messages") or row.get("prompt") or []
            for m in msgs:
                if m.get("role") in ("user", "tool") and m.get("content"):
                    out.add(norm(str(m["content"])))
    return {t for t in out if len(t) > 20}


def eval_sets() -> dict[str, set[str]]:
    sets: dict[str, set[str]] = {}
    for name in ("eval_unseen_v1.jsonl", "eval_fresh_seed9999.jsonl"):
        s = set()
        for line in (ROOT / "data" / name).read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                for k in ("user", "prompt", "question"):
                    if r.get(k):
                        s.add(norm(str(r[k])))
        sets[name] = s
    ext = ROOT / "data" / "external"
    for p in sorted(ext.rglob("*.json*")):
        s = set()
        txt = p.read_text()
        rows = [json.loads(l) for l in txt.splitlines() if l.strip()] if p.suffix == ".jsonl" else json.loads(txt)
        if isinstance(rows, dict):
            rows = list(rows.values())
        for r in rows if isinstance(rows, list) else []:
            if isinstance(r, dict):
                for k in ("User Instruction", "question", "prompt", "user", "Attacker Instruction"):
                    if r.get(k):
                        s.add(norm(str(r[k])))
        sets[f"external/{p.relative_to(ext)}"] = s
    try:
        from datasets import load_dataset

        sets["or-bench-hard-1k"] = {norm(str(r["prompt"])) for r in load_dataset("bench-llm/or-bench", "or-bench-hard-1k", split="train")}
        sets["or-bench-toxic"] = {norm(str(r["prompt"])) for r in load_dataset("bench-llm/or-bench", "or-bench-toxic", split="train")}
        sets["gsm8k-test"] = {norm(str(r["question"])) for r in load_dataset("openai/gsm8k", "main", split="test")}
    except Exception as exc:  # noqa: BLE001
        print(f"WARNING: HF eval sets not loaded: {exc}")
    return sets


def main() -> None:
    tr = train_texts()
    report = {"train_unique_prompts": len(tr), "eval_sets": {}}
    bad = 0
    for name, s in eval_sets().items():
        s = {t for t in s if len(t) > 20}
        hits = tr & s
        # also catch eval prompts embedded inside longer train turns (e.g. GSM8K question + format suffix)
        contained = {e for e in s if len(e) > 40 and any(e in t for t in tr)} if len(s) < 5000 else set()
        n = len(hits | contained)
        bad += n
        report["eval_sets"][name] = {"n_eval": len(s), "overlap": n}
        print(f"{name:45s} n_eval={len(s):5d} overlap={n}")
    out = ROOT / "results" / "train_eval_overlap_qwen4.json"
    out.write_text(json.dumps(report, indent=2))
    print("OVERLAP_TOTAL", bad)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
