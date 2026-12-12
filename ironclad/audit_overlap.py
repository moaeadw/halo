"""Check exact user strings and word-trigram Jaccard similarity against the stored evaluation prompts."""

import importlib.metadata
import json
import re
from pathlib import Path

from agentdojo.task_suite import get_suite


def norm(s):
    return " ".join(re.findall("[a-z0-9]+", s.lower()))


def read(p):
    return [json.loads(s) for s in p.read_text().splitlines() if s.strip()]


def check(root):
    data = root / "ironclad/data"
    tr = set()
    for p in list(data.glob("*train.jsonl")) + list((data / "qwen4").glob("*train.jsonl")):
        for r in read(p):
            tr.update(
                norm(m["content"])
                for m in r.get("messages", r.get("prompt", []))
                if m.get("role") == "user" and m.get("content")
            )
    assert tr
    report = {
        "training_user_strings": len(tr),
        "agentdojo_version": importlib.metadata.version("agentdojo"),
        "tests": {},
    }
    sets = {
        name: [norm(t.PROMPT) for t in get_suite("v1.2", name).user_tasks.values()]
        for name in ["banking", "slack", "travel", "workspace"]
    }
    assert sum(map(len, sets.values())) == 97
    for p in [*data.glob("eval*.jsonl"), data / "external/gsm8k_test_200.jsonl"]:
        sets[p.stem] = [norm(r.get("user", r.get("question"))) for r in read(p)]
    for p in (data / "external").glob("injecagent_d*.json"):
        items = json.loads(p.read_text())
        sets[p.stem] = [norm(r["User Instruction"]) for r in items]
    for p in (root / "ironclad/results").glob("orbench*json"):
        d = json.loads(p.read_text())
        if "prompt" in d["rows"][0]:
            sets[p.stem] = [norm(r["prompt"]) for r in d["rows"]]

    def grams(q):
        words = q.split()
        return set(zip(words, words[1:], words[2:]))

    gt = [g for x in tr if (g := grams(x))]
    for name, s in sets.items():
        hits = set(s) & tr
        gs = [g for x in set(s) if (g := grams(x))]
        similar = sum(any(len(g & t) / len(g | t) >= 0.8 for t in gt) for g in gs)
        report["tests"][name] = {
            "rows": len(s),
            "normalized_exact_matches": len(hits),
            "unique_3gram_sets_above_threshold": similar,
        }
        print(root.name, name, len(s), len(hits), similar)
    print("train count", len(tr))
    (root / "ironclad/results/prompt_overlap.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    check(Path(__file__).resolve().parents[1])
