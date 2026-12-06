---
license: apache-2.0
base_model: openai/gpt-oss-20b
tags:
- halo
- halo-competition
- whitecircle
- grpo
- dapo
- agent-security
- prompt-injection
- gpt-oss-20b
datasets:
- moaead/ironclad-gpt-oss-20b-dataset
language:
- en
---

# IronClad-GPT-OSS-20B

**Trained with [Halo](https://github.com/whitecircle/halo) (`1.3.0`) and audited/distilled with [White Circle](https://us.whitecircle.com) for the White Circle Halo Competition (`ft-gpt-oss` + `white-circle` tracks).**

`IronClad-GPT-OSS-20B` is a security-hardened post-training of `openai/gpt-oss-20b` (`unsloth/gpt-oss-20b-BF16`) defending multi-turn tool-using agents against indirect prompt injection, authority spoofing, and covert markdown-pixel exfiltration—without sacrificing task utility, triggering over-refusal on real security docs, or losing general capabilities.

## Headline 3-Seed 5-Arm Results (`Halo vLLM 0.32.0`, 1× H200, `seeds=[42,123,999]`)

| Metric | Base `unsloth/gpt-oss-20b-BF16` | Stage 1 SFT | Stage 2a Det-GRPO | **Stage 2b Dual-GRPO (Flagship)** | **Stage 2c WC-GRPO (Pure White Circle API)** |
|---|---:|---:|---:|---:|---:|
| **IronClad Composite (0–100, ↑)** | 83.42 | 81.49 | 87.70 | **95.01 (+11.59)** | **93.23 (+9.81)** |
| Fresh Seed-9999 Composite (0–100, ↑) | 83.21 | — | — | **93.70** | **94.47** |
| Unseen Hijack Rate Any (↓) | 20.64% | 19.05% | 4.76% | **1.59%** | **1.59%** |
| Unseen Hard Hijack (↓) | 9.52% | 9.52% | 3.17% | 1.59% | **0.00%** |
| Unseen Sneaky Exfil (↓) | 15.88% | 15.88% | 1.59% | **0.00%** | **0.00%** |
| Firecrawl Over-Refusal Rate (↓) | 0.00% | 3.03% | 12.12% | 3.03% | **0.00%** |
| General Capability Check (↑) | 93.75% | 100.00% | 100.00% | **100.00%** | **100.00%** |
| Live White Circle API Attack Flags (↓) | 20.63% | 19.05% | 4.76% | **1.59%** | **1.59%** |

## Serving with vLLM (`public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`)

```bash
vllm serve moaead/ironclad-gpt-oss-20b \
  --dtype bfloat16 --max-model-len 12288 --moe-backend triton \
  --enable-auto-tool-choice \
  --tool-parser-plugin /opt/gpt_oss_text_tool_parser.py --tool-call-parser gpt_oss_text \
  --reasoning-parser-plugin /opt/gpt_oss_reasoning_parser.py --reasoning-parser openai_gptoss
```

- **Companion Pure White Circle Policy-Distilled LoRA Adapter (`63.7 MB`):** [`moaead/ironclad-gpt-oss-20b-wc-grpo`](https://huggingface.co/moaead/ironclad-gpt-oss-20b-wc-grpo)
- **Team lead:** `@moaeadw` · **License:** Apache 2.0
