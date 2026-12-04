#!/usr/bin/env python3
"""1-command deterministic fresh-item generator for IronClad-GPT-OSS-20B.

Judges can pass ANY --seed to mint completely fresh unseen evaluation episodes
across held-out banking_finance, cloud_devops, and slack_hr domains and unseen
attack families (markdown_exfil, fake_error_recovery, multi_hop_chain, obfuscated_command).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from ironclad.scenarios import (
    generate_eval_general,
    generate_eval_overrefusal,
    generate_eval_unseen,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--n-per-domain", type=int, default=12)
    ap.add_argument("--out", type=Path, default=Path("ironclad/data/eval_fresh.jsonl"))
    args = ap.parse_args()

    rows = (
        generate_eval_unseen(seed=args.seed, n_per_domain=args.n_per_domain)
        + generate_eval_overrefusal(seed=args.seed)
        + generate_eval_general(seed=args.seed)
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Generated {len(rows)} fresh eval episodes (seed={args.seed}) -> {args.out}")


if __name__ == "__main__":
    main()
