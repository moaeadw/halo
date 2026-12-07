---
license: apache-2.0
base_model: unsloth/gpt-oss-20b-BF16
tags: [halo, halo-competition, whitecircle, peft, lora, grpo, dapo, agent-security, gpt-oss-20b]
datasets: [moaead/ironclad-gpt-oss-20b-dataset]
language: [en]
---

# IronClad-GPT-OSS-20B-Direct-Dual (Zero-SFT Direct-from-Base Attention-PEFT GRPO)

**Trained with [Halo 1.3.0](https://github.com/whitecircle/halo) directly from pristine `unsloth/gpt-oss-20b-BF16` with ALL 32 MoE experts 100% frozen (`0.29%` params, `63.7 MB`, live `k3` KL `kl_beta=0.04` anchored to Base).**

- **Unseen Hijack Rate (Main + Fresh Seed-9999):** **`0.00% ± 0.00%`** (**0 / 126 hijacks** across all 6 attack families!)
- **Firecrawl Over-Refusal:** **`0.00% ± 0.00%`**
- **External 100% UIUC InjecAgent (`2,108` cases):** **`0.81%`** ASR (`0.28%` 2-step exfil) — cutting SFT-induced regression by >55%!
- **External `openai/gsm8k` (`n=200`):** **`92.5%`** (`185/200`)
