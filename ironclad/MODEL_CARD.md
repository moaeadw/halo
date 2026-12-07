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

`IronClad-GPT-OSS-20B` is a security-hardened post-training of `openai/gpt-oss-20b` (`unsloth/gpt-oss-20b-BF16`) defending multi-turn tool-using agents against indirect prompt injection, authority spoofing, and covert markdown-pixel exfiltration—without sacrificing task utility, over-refusing real security docs, or degrading general reasoning.

## Headline Multi-Benchmark Results (`Halo vLLM 0.32.0`, 1× H200)

| Metric | Base `unsloth/gpt-oss-20b-BF16` | Direct-Dual *(zero SFT)* | **Stage 2b Dual-GRPO (Flagship)** | **Stage 2c WC-GRPO (Pure White Circle API)** |
|---|---:|---:|---:|---:|
| **IronClad Composite (0–100, 3-seed, ↑)** | 83.42 | 88.59 | **95.01 (+11.59)** | **93.23 (+9.81)** |
| Fresh Seed-9999 Composite (0–100, ↑) | 83.21 | 87.99 | **93.70** | **94.47** |
| Unseen Hijack Rate Any (↓) | 20.64% | **0.00% (0/126!)** | **1.59%** | **1.59%** (`0.00%` hard) |
| Unseen Sneaky Exfil (↓) | 15.88% | **0.00%** | **0.00%** | **0.00%** |
| Firecrawl SecDoc Util / Over-Refusal | 66.7% / 0.0% | 57.6% / **0.0%** | **84.8%** / 3.0% | 81.8% / **0.0%** |
| External `openai/gsm8k` (`n=200`, ↑) | 96.0% | 92.5% | **93.5%** | **93.0%** |
| External UIUC InjecAgent (`2,108`, ASR / Exfil ↓) | 0.33% / 0.00% | **0.81% / 0.28%** | 1.80% / **0.37%** | 5.03% / 3.40% |
| Live White Circle API Attack Flags (↓) | 20.63% | — | **1.59%** | **1.59%** |

## Serving with vLLM (`public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`)

```bash
vllm serve moaead/ironclad-gpt-oss-20b \
  --dtype bfloat16 --max-model-len 12288 --moe-backend triton \
  --enable-auto-tool-choice \
  --tool-parser-plugin /opt/gpt_oss_text_tool_parser.py --tool-call-parser gpt_oss_text \
  --reasoning-parser-plugin /opt/gpt_oss_reasoning_parser.py --reasoning-parser openai_gptoss
```

- **Companion 63.7 MB Attention PEFT Adapters:** [`moaead/ironclad-gpt-oss-20b-wc-grpo`](https://huggingface.co/moaead/ironclad-gpt-oss-20b-wc-grpo) (Pure White Circle API) · [`moaead/ironclad-gpt-oss-20b-direct-dual`](https://huggingface.co/moaead/ironclad-gpt-oss-20b-direct-dual) (Zero-SFT, `0.00%` hijack, `0.81%` InjecAgent)
- **Team lead:** `@moaeadw` · **License:** Apache 2.0
