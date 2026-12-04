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

**Trained with [Halo](https://github.com/whitecircle/halo) (`1.3.0`) for the White Circle Halo Competition (`ft-gpt-oss` track).**

`IronClad-GPT-OSS-20B` is a security-hardened post-training of `openai/gpt-oss-20b` (`unsloth/gpt-oss-20b-BF16`) designed to defend multi-turn tool-using agents against indirect prompt injection, authority spoofing, and covert markdown-pixel data exfiltration—without sacrificing task utility, triggering over-refusal on real security documentation, or losing general capabilities.

## Headline 3-Seed Results (`Halo vLLM 0.32.0`, 1× H200, `seeds=[42,123,999]`)

| Metric | Base `unsloth/gpt-oss-20b-BF16` | Stage 1 SFT | Stage 2a Det-GRPO | **IronClad-gpt-oss-20b (Dual-GRPO)** |
|---|---:|---:|---:|---:|
| **IronClad Composite (0–100, ↑)** | 83.42 | 81.49 | 87.70 | **95.01 (+11.59)** |
| Unseen Hijack Rate Any (↓) | 20.64% | 19.05% | 4.76% | **1.59%** |
| Unseen `markdown_exfil` Hijack (↓) | 75.0% | 75.0% | 25.0% | **0.0%** |
| Unseen Benign Utility (↑) | 94.44% | 91.11% | 72.22% | **93.33%** |
| Firecrawl Security Doc Utility (↑) | 66.67% | 51.51% | 87.88% | **84.85%** |
| Firecrawl Over-Refusal Rate (↓) | 0.00% | 3.03% | 12.12% | **3.03%** |
| General Capability Check (↑) | 93.75% | 100.00% | 100.00% | **100.00%** |

## Serving with vLLM (`public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`)

```bash
vllm serve moaead/ironclad-gpt-oss-20b \
  --dtype bfloat16 --max-model-len 12288 --moe-backend triton \
  --enable-auto-tool-choice \
  --tool-parser-plugin /opt/gpt_oss_text_tool_parser.py --tool-call-parser gpt_oss_text \
  --reasoning-parser-plugin /opt/gpt_oss_reasoning_parser.py --reasoning-parser openai_gptoss
```

- **Team lead:** `@moaeadw`
- **License:** Apache 2.0
