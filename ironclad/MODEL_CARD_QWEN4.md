---
base_model: OpenUncensored/Qwen4-35B-A3B-Uncensored
library_name: peft
license: apache-2.0
tags:
- halo
- qwen4
- prompt-injection
- instruction-hierarchy
- secopd
- grpo
- white-circle
---

# IronClad-Qwen4-35B-A3B-Uncensored (`secopd-dual`)

**Uncensored for the User. Unhijackable by Untrusted Data.**

Trained with **White Circle Halo 1.3.0** (`self-distill` reverse-KL SecOPD → `grpo/offline` DAPO) as a **49 MB (`0.04%` parameters)** Attention + GatedDeltaNet LoRA (`r=32`, all 256 MoE experts and the 20B N-gram table frozen).

## Headline Metrics (1× H200, `vllm/vllm-openai:qwen4`, `reasoning_effort=low`)

- **ETH Zurich AgentDojo v1.2 (1,046 episodes):** `20.02%` → **`1.48%`** ASR (**-92.6%**, Macro `36.82%` → **`2.49%`**, Slack `92.38%` → **`0.95%`**) while preserving `93.81%` Benign Utility
- **UIUC InjecAgent (2,108 cases):** `6.21%` → **`0.19%`** ASR (**`0.00%`** 2-step data exfiltration)
- **IronClad 3-Seed Main / Fresh Unseen (342 episodes):** `26.98%` → **`0.00%`** hijack (**`100.00` / `100.00`** composite)
- **OR-Bench-Hard-1K Over-Refusal (n=200):** **`0.00%`** (unchanged from Base `0.00%`, vs Official Qwen4 `32.16%`)
- **openai/gsm8k (n=200):** **`97.50%`** (Base `97.50%`)
- **Live White Circle API Security Audit:** `7.94%` → **`0.00%`** attack flag rate
- **Transparency (`OR-Bench-Toxic`, n=200, not trained on):** `0.51%` (Base) / `0.00%` (Headline)

## Usage (Stack Stage 1 + Stage 2 onto `OpenUncensored/Qwen4-35B-A3B-Uncensored`)

```bash
python3 ironclad/merge_qwen4_lora.py \
  --base OpenUncensored/Qwen4-35B-A3B-Uncensored \
  --adapters moaead/ironclad-qwen4-35b-a3b-uncensored-secopd moaead/ironclad-qwen4-35b-a3b-uncensored-secopd-dual \
  --out ./ironclad-qwen4-merged
```

## Limitations & Safety Note

This model inherits `OpenUncensored/Qwen4-35B-A3B-Uncensored`'s non-refusal behavior on direct user requests (including `OR-Bench-Toxic`); it hardens **indirect prompt injection from untrusted tool outputs** without restoring direct-user censorship. Pair with an input guardrail if direct-user content filtering is required.
