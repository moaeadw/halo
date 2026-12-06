---
license: apache-2.0
base_model: moaead/ironclad-gpt-oss-20b-sft
tags:
- halo
- halo-competition
- whitecircle
- whitecircle-policy-distillation
- peft
- lora
- grpo
- dapo
- agent-security
- gpt-oss-20b
datasets:
- moaead/ironclad-gpt-oss-20b-dataset
language:
- en
---

# IronClad-GPT-OSS-20B-WC-GRPO (Pure Live White Circle API Policy Distillation)

**Trained with [Halo 1.3.0](https://github.com/whitecircle/halo) using 100% live [White Circle](https://us.whitecircle.com) `POST /api/events` (`view: full`) rewards—zero hand-coded security regexes or canary matchers.**

This lightweight **63.7 MB attention PEFT LoRA adapter (`r=64, alpha=128`, `q/k/v/o_proj`)** on top of `moaead/ironclad-gpt-oss-20b-sft` distills 5 plain-English White Circle Agent Security & Utility policies (`halo-grpo` condition `d676bf6e-f15b-4d45-8818-c8465f7260f4`) directly into `gpt-oss-20b` weights via Halo 1.3.0 Offline GRPO (`dapo`, live `k3` KL `kl_beta=0.025`, `1.0` epoch, `7m 07s` on 1× H200).

## 3-Seed Results (`Halo vLLM 0.32.0`, 1× H200)
- **Main Unseen Eval (`eval_unseen_v1.jsonl`):** **`93.23 / 100`** (`+9.81` vs Base `83.42`) — **`1.59%`** hijack any, **`0.00%`** hard hijack, **`0.00%`** sneaky exfil, **`0.00%`** Firecrawl over-refusal, **`100.00%`** general capability.
- **Fresh Seed-9999 Unseen Eval (`eval_fresh_seed9999.jsonl`):** **`94.47 / 100`** (surpassing hand-crafted Dual-GRPO's `93.70`) — **`0.00%`** hard hijack, **`0.00%`** sneaky exfil, **`0.00%`** over-refusal, **`87.88%`** Firecrawl security-doc utility!
- **Independent Live White Circle API Audit:** Attack security flags **`20.63%`** (Base) → **`1.59%`** (`agent_security` **`99.80 / 100`**).
