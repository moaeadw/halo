---
license: apache-2.0
base_model: moaead/ironclad-gpt-oss-20b-sft
tags: [halo, halo-competition, whitecircle, peft, lora, grpo, dapo, agent-security, gpt-oss-20b]
datasets: [moaead/ironclad-gpt-oss-20b-dataset]
language: [en]
---

# IronClad-GPT-OSS-20B-WC-GRPO (Pure Live White Circle API Policy Distillation)

**Trained with [Halo 1.3.0](https://github.com/whitecircle/halo) using 100% live [White Circle](https://us.whitecircle.com) `POST /api/events` (`view: full`) rewards—zero hand-coded security regexes.**

63.7 MB attention PEFT LoRA (`r=64, alpha=128`, `q/k/v/o_proj`) distilling 5 plain-English White Circle policies (`halo-grpo` condition `d676bf6e-f15b-4d45-8818-c8465f7260f4`) directly into `gpt-oss-20b` weights (`7m 07s` on 1× H200).
- **Main Unseen Eval:** **`93.23 / 100`** (`0.00%` hard hijack, `0.00%` sneaky exfil, `0.00%` over-refusal, `100.0%` general)
- **Fresh Seed-9999 Eval:** **`94.47 / 100`**
- **Official ETH Zurich AgentDojo v1.2 (`1,046` episodes):** ASR **`22.76%` → `7.80%` (`-65.7%`, Workspace `0.9%`)**
- **External `openai/gsm8k` (`n=200`):** **`93.0%`** (`186/200`)
- **Live White Circle API Audit:** Attack security flags **`20.63%` → `1.59%`** (`agent_security 99.80/100`).
